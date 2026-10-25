"""Isolated RTC policy using a verified, read-only baseline deployment."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from RTC.chunks import ActionCodec, ChunkState, block_hash, crossfade
from RTC.config import DEFAULT_MODE, MODES
from RTC.sampler import RTCConfig, overlap_weights, sample_actions, sample_original


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_baseline(deployment, source, checkpoint='8k'):
    deployment = Path(deployment).resolve()
    sys.path.insert(0, str(Path(source).resolve()))
    sys.path.insert(0, str(deployment/'scripts'))
    os.environ['EVAL_CONFIG'] = str(deployment/'configs/inference.yaml')
    original = deployment/'scripts/inference_policy.py'
    expected = '74b63e82374751e426cee9b14d82efdc2dda825590408f16600723f92112e418'
    if sha(original) != expected:
        raise ValueError('Baseline deployment wrapper differs from reviewed hash')
    spec = importlib.util.spec_from_file_location('rtc_baseline_policy', original)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # The reviewed wrapper uses a relative robot config at reset. No writes.
    os.chdir(deployment)
    base = module.LingbotVLAv2Server(
        path_to_pi_model=str(deployment/'models'/checkpoint),
        robot_norm_path=str(deployment/'configs/robotwin_norm.json'),
        use_length=50, chunk_ret=True, use_bf16=True, use_fp32=False, use_compile=False)
    base.reset('robotwin')
    base.vla.requires_grad_(False)
    if not (base.config.chunk_size == base.config.n_action_steps == 50 and base.config.num_steps == 10):
        raise ValueError('Unexpected horizon or denoising steps')
    return base


def model_inputs(base, applied):
    dtype, device = torch.bfloat16, torch.device('cuda')
    return dict(images=applied['images'].unsqueeze(0).to(device=device, dtype=dtype),
                img_masks=applied['img_masks'].unsqueeze(0).to(device),
                lang_tokens=applied['lang_tokens'].unsqueeze(0).to(device),
                lang_masks=applied['lang_masks'].unsqueeze(0).to(device),
                state=applied['state'].unsqueeze(0).to(device=device, dtype=dtype),
                image_grid_thw=(applied['image_grid_thw'].to(device=device, dtype=torch.long)
                                if applied.get('image_grid_thw') is not None else None))


class Sessions:
    conditions = MODES

    def __init__(self, base, norm_path, log_dir, config=RTCConfig(), default_condition=DEFAULT_MODE,
                 memory_factory=None):
        if default_condition not in self.conditions:
            raise ValueError('Invalid default inference mode')
        self.base = base
        self.memory_factory = memory_factory
        self.default_condition = default_condition
        self.config = config
        self.codec = ActionCodec(base.vla.feature_transform, sha(norm_path))
        self.sessions = {}
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=False)
        self.log = (self.log_dir/'inferences.jsonl').open('x', buffering=1)

    def infer(self, observation):
        obs = dict(observation)
        sid = obs.pop('_eval_session')
        if obs.pop('_close_session', False):
            self.sessions.pop(sid, None)
            return {'closed': True}
        if obs.pop('reset', False):
            condition = obs.get('condition', self.default_condition)
            if condition not in self.conditions or obs.get('robo_name') != 'robotwin':
                raise ValueError('Invalid condition or robot')
            if 'path_to_pi_model' in obs:
                raise ValueError('Checkpoint reload is not allowed')
            self.sessions[sid] = dict(condition=condition, chunk=ChunkState(self.codec),
                                     generator=torch.Generator(device='cpu').manual_seed(int(obs['policy_seed'])),
                                     fixed_noise=None, calls=0)
            if self.memory_factory is not None:
                if condition != 'combined':
                    raise ValueError('History bridge requires combined inference')
                self.sessions[sid]['memory'] = self.memory_factory(obs)
            return {'action': None}
        if sid not in self.sessions:
            raise ValueError('Session must reset before inference')
        session = self.sessions[sid]
        feedback = obs.pop('_feedback', {})
        target, length = session['chunk'].feedback(**feedback)
        condition = session['condition']
        start = time.perf_counter()
        model_observation = ({key:value for key,value in obs.items()
                              if key.startswith('observation.') or key == 'task'}
                             if 'memory' in session else obs)
        applied = self.base._prepare_model_input(model_observation)
        inputs = model_inputs(self.base, applied)
        memory = session.get('memory')
        history_used = False
        residual_norms = {}
        if memory is not None:
            residual, history_used = memory.prepare(obs)
            if residual is not None:
                if not isinstance(residual, dict):
                    raise ValueError('Expected history v2 state and action residuals')
                for name in ('state', 'action'):
                    value = residual[name]
                    if not torch.isfinite(value).all():
                        raise ValueError('Nonfinite history residual')
                    inputs[name + '_residual'] = value
                    residual_norms[name] = float(value.float().norm())
        if condition == 'combined' and session['fixed_noise'] is not None:
            noise_cpu = session['fixed_noise'].clone()
        else:
            noise_cpu = torch.randn((1, 50, 55), generator=session['generator'], dtype=torch.float32)
            if condition == 'combined':
                session['fixed_noise'] = noise_cpu.clone()
        noise = noise_cpu.to('cuda', dtype=torch.bfloat16)
        records = []
        if target is not None:
            target = target.unsqueeze(0).to('cuda')
        weights = (overlap_weights(50, 50-length, self.codec.active_mask.to('cuda'), self.config)
                   if target is not None else None)
        torch.cuda.synchronize()
        sample_start = time.perf_counter()
        try:
            if condition in ('original', 'combined'):
                z = sample_original(self.base.vla.model, inputs, noise,
                                    self.codec.active_mask, records)
            else:
                z = sample_actions(self.base.vla.model, **inputs, noise=noise,
                                   target=target, weights=weights,
                                   beta=self.config.beta if condition == 'rtc' else 0,
                                   grad_kernel=True,
                                   active_mask=self.codec.active_mask, records=records)
            torch.cuda.synchronize()
        except Exception as exc:
            self.log.write(json.dumps(dict(session=sid, call=session['calls']+1,
                condition=condition, error=repr(exc), failed_step=getattr(exc, 'record', None)))+'\n')
            self.sessions.pop(sid, None)
            raise
        sample_seconds = time.perf_counter()-sample_start
        if condition == 'combined' and length:
            z = crossfade(z, target, length, self.codec.active_mask)
        normalized = z.squeeze(0).float().cpu()
        physical = self.base._unapply_batched_actions([applied], normalized.unsqueeze(0))[self.codec.key][0]
        if physical.shape != (50, 14) or not np.isfinite(physical).all():
            raise ValueError('Invalid final policy action')
        issued = session['chunk'].issue(physical)
        active = self.codec.active_mask
        error = float((session['chunk'].previous[:, active]-normalized[:, active]).abs().max())
        if error > 2e-6:
            raise ValueError(f'Cache round-trip failed: {error}')
        session['calls'] += 1
        timing = dict(sample_seconds=sample_seconds, end_to_end_seconds=time.perf_counter()-start)
        record = dict(session=sid, call=session['calls'], condition=condition,
                      beta=self.config.beta, alpha=self.config.alpha, d=self.config.d,
                      overlap=length, roundtrip_max=error, timing=timing,
                      noise_sha256=block_hash(noise_cpu.numpy()), steps=records)
        history_metrics = memory.acknowledge(history_used) if memory is not None else {}
        record.update(history_metrics, history_residual_norms=residual_norms)
        self.log.write(json.dumps(record)+'\n')
        return {self.codec.key: physical, '_block': issued, **history_metrics,
                '_noise_sha256': record['noise_sha256'], '_normalized_actions': normalized.numpy(),
                '_noise': noise_cpu.numpy(), '_diagnostics': record}
