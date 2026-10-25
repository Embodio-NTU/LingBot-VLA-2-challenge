"""Read-only zero-training ablations of the step-100 LingBot->Star fusion, GT depth.

Answers the four questions in the fusion review with action-deviation only, no
training and no rollouts:

  1. payload subsets  -- which part of the 286-token LingBot prefix is load-bearing
  2. T5 load-bearing  -- empty-prompt umT5 context for depth+action, VLM on and off
  3. depth branch     -- future depth latents zeroed / resampled as pure noise
  4. CLIP             -- inference-time equivalent of the training clip_drop

Everything is driven through two seams in the released code; no PrismWAMPort
source file is patched:

  * `policy.adapter.payload`   -- the returned VLM key mask is narrowed per segment
  * `adapter.predict_noise`    -- S1EvalPolicy.predict imports it inside the call,
                                  so rebinding the module attribute takes effect

The VLM-off reference closes the 40 per-layer gates through the adapter's own
`GateControl` (under `lora_residual_v1` the gated term then vanishes exactly;
under `convex_replace_v2` the port reverts to pure CLIP, which is likewise stock
Star arithmetic) rather than masking the whole payload: an all-false key mask
would make the depth cross-attention soft-max over an empty set. This mirrors
`PrismWAMPort/diagnose_gate_injection.py`.

On a `convex_replace_v2` snapshot one extra condition is available: `vlm_only`
drives the scheduled gain to 1.0, removing the residual CLIP share, which says
whether the deployed gain of 0.9 is still leaning on the old port.

Writes a JSON report. Loads no optimizer state and writes no checkpoint or
shared-filesystem path.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True, help='evaluation bundle root')
p.add_argument('--snapshot', type=Path, required=True)
p.add_argument('--expected-step', type=int, required=True)
p.add_argument('--expected-run-id', required=True)
p.add_argument('--fixtures', type=Path, nargs='+', required=True,
               help='initial_observation.npz files from run_robotwin_c2r.py --prepare-only')
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seeds', type=int, nargs='+', default=[1000000, 1000001])
p.add_argument('--device', default='cuda:0')
a = p.parse_args()

if len(a.seeds) < 2:
    raise SystemExit('Need at least two seeds: the seed-to-seed jitter is the measurement scale')

r = a.root.resolve()
# serve_s1_eval.py's path list, plus the bundle's own GT-depth eval directory so
# this script can run from a staging directory instead of inside the bundle.
sys.path[:0] = [str(Path(__file__).resolve().parent), str(r), str(r / 'runtime-extra'),
                str(r / 'PrismWAMPort/evaluation/c2r500_gt'),
                str(r / 'PrismWAMPort'), str(r / 'PrismWAM/src')]
os.environ.update(PRISMWAM_WEIGHTS_ROOT=str(r / 'weights'), HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                  PYTHONDONTWRITEBYTECODE='1')

import numpy as np
import torch

import adapter as adapter_module
from ablation_logic import (STEP900_SEED_JITTER_MAX_ABS_RAD, STEP900_SEED_JITTER_RMS_RAD,
                            condition_token_count, deviation_stats, kept_positions,
                            load_bearing_verdict, payload_variants, prefix_spans)
from s1_eval_policy import S1EvalPolicy
from verify_snapshot import digest

a.out.mkdir(parents=True, exist_ok=True)
report = {'status': 'LOADING', 'scope': 'zero-training VLM/T5/depth/CLIP ablations on one step-100 adapter',
          'depth_source': 'simulator_ground_truth', 'rollout_success_measured': False,
          'reference_seed_jitter_step900': {'rms_rad': STEP900_SEED_JITTER_RMS_RAD,
                                            'max_abs_rad': STEP900_SEED_JITTER_MAX_ABS_RAD,
                                            'source': 'docs/prismwam_s1_regression_diagnosis.md',
                                            'use': 'reported for comparison only; verdicts use this run\'s measured jitter'},
          'source_sha256': {f.name: digest(f) for f in
                            (Path(__file__), Path(__file__).with_name('ablation_logic.py'))}}


def save():
    tmp = a.out / 'report.tmp'
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(a.out / 'report.json')


save()


# ---- ablation seams ---------------------------------------------------------
class Seams:
    """Installs/removes the two patches and holds the per-condition settings."""

    def __init__(self, policy):
        self.policy = policy
        self.original_payload = policy.adapter.payload
        self.original_predict_noise = adapter_module.predict_noise
        # Topology-agnostic: v1 carries `theta` per layer, v2 carries `gate` plus a
        # scheduled gain. Going through GateControl keeps this harness usable on
        # the checkpoint whose port actually connected.
        self.gates = policy.adapter.gate_state()
        self.keep_positions = None   # None: full 286-token payload
        self.empty_t5 = False
        self.depth_mode = None       # None | 'zero' | 'noise'
        self.clip_off = False
        self.depth_noise_seed = 0
        self._empty_text = None
        self.calls = 0

    # -- payload subset (ablation 1)
    def payload(self, hidden, mask=None):
        context, vlm_mask = self.original_payload(hidden, mask)
        if self.keep_positions is None:
            return context, vlm_mask
        if vlm_mask is None:
            raise ValueError('Payload subsets need the LingBot pad mask to narrow')
        narrowed = torch.zeros_like(vlm_mask)
        narrowed[..., self.keep_positions] = vlm_mask[..., self.keep_positions]
        if not bool(narrowed.any()):
            raise ValueError('Payload subset kept no unmasked key; use the gate-zero reference instead')
        return context, narrowed

    # -- empty-prompt T5 for depth+action only (ablation 2)
    def _empty_context(self, context, context_mask):
        """Replace the umT5 text positions, keep the appended proprio token(s).

        The text block is the leading `n` positions of the depth/action context;
        whatever `_append_proprio_to_context` put after it is carried through
        untouched, so this isolates the language channel alone.
        """
        from prismwam.deployment.policy import PROMPT_TEMPLATE
        n = int(self.policy.context[0].shape[1])
        if context.shape[1] <= n:
            raise ValueError('No proprio tail to preserve in the depth/action context')
        if self._empty_text is None:
            prompt = PROMPT_TEMPLATE.format(task='')
            text, mask = self.policy.model._resolve_inference_language_context(
                prompt=prompt, context=None, context_mask=None)
            if text.shape[1] > n:
                raise ValueError('Empty prompt encodes to more T5 tokens than the real one')
            pad = n - int(text.shape[1])
            if pad:   # pad to the real text length and mark the padding invalid
                text = torch.cat([text, torch.zeros_like(text[:, :1]).expand(-1, pad, -1)], dim=1)
                mask = torch.cat([mask, torch.zeros_like(mask[:, :1]).expand(-1, pad)], dim=1)
            self._empty_text = (text.to(context), mask.to(context_mask))
            report['t5_empty_prompt'] = {
                'prompt': prompt, 'real_text_tokens': n, 'padded_to': int(text.shape[1]),
                'proprio_tokens_preserved': int(context.shape[1] - n),
                'scope': 'depth and action experts only; RGB prefill keeps the real prompt'}
        text, mask = self._empty_text
        return (torch.cat([text, context[:, n:]], dim=1),
                torch.cat([mask, context_mask[:, n:]], dim=1))

    # -- depth branch and CLIP (ablations 3 and 4)
    def predict_noise(self, model, **kwargs):
        self.calls += 1
        if self.empty_t5:
            kwargs['context'], kwargs['context_mask'] = self._empty_context(
                kwargs['context'], kwargs['context_mask'])
        if self.depth_mode == 'zero':
            kwargs['depth'] = torch.zeros_like(kwargs['depth'])
        elif self.depth_mode == 'noise':
            g = torch.Generator(device='cpu').manual_seed(self.depth_noise_seed + self.calls)
            kwargs['depth'] = torch.randn(kwargs['depth'].shape, generator=g).to(kwargs['depth'])
        elif self.depth_mode is not None:
            raise ValueError(f'Unknown depth mode: {self.depth_mode}')
        if self.clip_off:
            kwargs['depth_clip_keep'] = torch.zeros(1, dtype=torch.bool)
        return self.original_predict_noise(model, **kwargs)

    def install(self):
        self.policy.adapter.payload = self.payload
        adapter_module.predict_noise = self.predict_noise

    def remove(self):
        self.policy.adapter.payload = self.original_payload
        adapter_module.predict_noise = self.original_predict_noise

    def set(self, *, keep_positions=None, empty_t5=False, depth_mode=None, clip_off=False,
            vlm_on=True, gain=None):
        self.keep_positions = keep_positions
        self.empty_t5 = empty_t5
        self.depth_mode = depth_mode
        self.clip_off = clip_off
        self.restore_gates()           # every condition starts from the snapshot
        if not vlm_on:
            self.policy.adapter.disable_vlm()
        elif gain is not None:
            self.policy.adapter.set_gain(gain)

    def restore_gates(self):
        self.policy.adapter.apply_gate_state(self.gates)


try:
    t = time.monotonic()
    policy = S1EvalPolicy(r, a.snapshot, device=a.device)
    if policy.receipt['step'] != a.expected_step:
        raise ValueError(f"Wrong checkpoint step: {policy.receipt['step']}")
    if policy.receipt['run_id'] != a.expected_run_id:
        raise ValueError(f"Wrong run identity: {policy.receipt['run_id']}")
    report.update(status='LOADED', load_seconds=time.monotonic() - t, step=policy.receipt['step'],
                  run_id=policy.receipt['run_id'], adapter_sha256=policy.receipt['adapter_sha256'],
                  parameters=policy.receipt['parameters'], gpu=policy.receipt['gpu'])
    save()

    report['topology'] = policy.adapter.topology
    report['scheduled_gain'] = policy.adapter.gain
    report['gate_effective'] = policy.adapter.effective_gains()

    fixtures = []
    for path in a.fixtures:
        x = np.load(path, allow_pickle=False)
        fixtures.append({'path': str(path.resolve()), 'sha256': digest(path),
                         'instruction': str(x['instruction']),
                         'obs': dict(rgb=x['rgb'], intrinsics=x['intrinsics'], state=x['state'],
                                     instruction=str(x['instruction']), step=0, depth_m=x['depth_m'])})
    report['fixtures'] = [{k: v for k, v in f.items() if k != 'obs'} for f in fixtures]

    seams = Seams(policy)

    def run(obs, seed):
        policy.reset()
        policy.observe(**obs)
        seams.calls = 0
        seams.depth_noise_seed = seed
        act, metric = policy.predict(seed=seed)
        act = np.asarray(act, dtype=np.float64)
        if not np.isfinite(act).all():
            raise ValueError('Nonfinite action chunk')
        return act, metric

    # Segment map, read off the frozen policy's own layout helper and live flags
    # rather than restating the review's 198/72/16 split.
    from lingbotvla.models.vla.lingbot_vla.utils import prefix_query_token_spans
    flow = policy.prefix.flow
    inputs = policy._prefix_inputs({'instruction': fixtures[0]['obs']['instruction'],
                                    'state': torch.as_tensor(fixtures[0]['obs']['state']),
                                    'current_rgb': torch.from_numpy(fixtures[0]['obs']['rgb']).permute(0, 3, 1, 2)})
    lang_len = int(inputs['lang_tokens'].shape[1])
    hidden, mask, kv = policy.prefix(**inputs)
    prefix_len = int(hidden.shape[1])
    del hidden, mask, kv, inputs
    layout_flags = {'num_task_tokens': int(flow.num_task_tokens),
                    'use_depth_align': bool(getattr(flow, 'use_depth_align', True)),
                    'use_future_depth': bool(getattr(flow, 'use_future_depth', False)),
                    'use_future_video': bool(getattr(flow, 'use_future_video', False)),
                    'use_future_video_cls': bool(getattr(flow, 'use_future_video_cls', False)),
                    'use_future_video_patch': bool(getattr(flow, 'use_future_video_patch', True)),
                    'future_video_share_future_depth_query':
                        bool(getattr(flow, 'future_video_share_future_depth_query', False))}
    query_spans = prefix_query_token_spans(prefix_len=prefix_len, **layout_flags)
    spans = prefix_spans(prefix_len, lang_len, query_spans)
    variants = payload_variants(spans)
    sizes = {name: condition_token_count(spans, keep) for name, keep in variants.items()}
    report['prefix_layout'] = {
        'prefix_len': prefix_len, 'language_tokens': lang_len, 'flags': layout_flags,
        'spans': {k: list(v) for k, v in spans.items()},
        'payload_subsets': {name: {'segments': keep, 'tokens': sizes[name]}
                            for name, keep in variants.items()},
        'matches_review_286_88_16_72_198': sizes == {'payload_all286': 286, 'payload_lang_query88': 88,
                                                     'payload_query16': 16, 'payload_lang72': 72,
                                                     'payload_patch198': 198}}
    save()

    conditions = {'payload_all286': dict(keep_positions=None)}
    for name, keep in variants.items():
        if name == 'payload_all286':
            continue
        conditions[name] = dict(keep_positions=kept_positions(spans, keep))
    conditions.update({
        'vlm_off': dict(vlm_on=False),
        't5_empty': dict(empty_t5=True),
        't5_empty_vlm_off': dict(empty_t5=True, vlm_on=False),
        'depth_zero': dict(depth_mode='zero'),
        'depth_noise': dict(depth_mode='noise'),
        'clip_off': dict(clip_off=True),
    })
    if policy.adapter.topology != 'lora_residual_v1':
        # Convex port only: drive the replacement to completion. Together with
        # `clip_off` (which zeroes the CLIP share from outside) this separates
        # "the residual 1-g CLIP still matters" from "the VLM carries the port".
        conditions['vlm_only'] = dict(gain=1.)

    results = {}
    for f in fixtures:
        key = f['path']
        results[key] = {'instruction': f['instruction'], 'conditions': {}}

        # Unpatched baseline: the deployed function, no seams installed at all.
        baseline = {s: run(f['obs'], s)[0] for s in a.seeds}
        results[key]['baseline_action_rms'] = float(np.sqrt((baseline[a.seeds[0]] ** 2).mean()))
        jitter = deviation_stats(baseline[a.seeds[0]], baseline[a.seeds[1]])
        results[key]['measured_seed_jitter'] = jitter

        seams.install()
        try:
            for name, settings in conditions.items():
                seams.set(**settings)
                acts = {s: run(f['obs'], s)[0] for s in a.seeds}
                per_seed = [deviation_stats(acts[s], baseline[s]) for s in a.seeds]
                entry = {'settings': {k: (len(v) if k == 'keep_positions' and v is not None else v)
                                      for k, v in settings.items()},
                         'vs_baseline_per_seed': per_seed,
                         'vs_baseline_mean_rms': float(np.mean([x['rms'] for x in per_seed])),
                         'vs_baseline_max_abs': float(max(x['max_abs'] for x in per_seed)),
                         'seed_to_seed_within_condition': deviation_stats(acts[a.seeds[0]], acts[a.seeds[1]])}
                entry.update(load_bearing_verdict(entry['vs_baseline_mean_rms'], jitter['rms']))
                if name == 'payload_all286':
                    # Identity patch: proves the seams themselves are side-effect free.
                    entry['bitwise_identical_to_unpatched'] = all(
                        np.array_equal(acts[s], baseline[s]) for s in a.seeds)
                results[key]['conditions'][name] = entry
                report['results'] = results
                save()
        finally:
            seams.remove()
            seams.restore_gates()

    # Aggregate across fixtures.
    jitters = [v['measured_seed_jitter']['rms'] for v in results.values()]
    pooled = float(np.mean(jitters))
    summary = {'fixtures': len(results), 'seeds': a.seeds,
               'measured_seed_jitter_rms_mean': pooled,
               'measured_seed_jitter_rms_range': [float(min(jitters)), float(max(jitters))]}
    for name in conditions:
        rows = [v['conditions'][name] for v in results.values() if name in v['conditions']]
        if not rows:
            continue
        means = [row['vs_baseline_mean_rms'] for row in rows]
        summary[name] = {'mean_rms_rad': float(np.mean(means)),
                         'rms_range': [float(min(means)), float(max(means))],
                         'max_abs_rad': float(max(row['vs_baseline_max_abs'] for row in rows)),
                         **load_bearing_verdict(float(np.mean(means)), pooled)}
    identity = [v['conditions']['payload_all286'].get('bitwise_identical_to_unpatched')
                for v in results.values() if 'payload_all286' in v['conditions']]
    summary['seam_identity_check_all_bitwise_equal'] = bool(identity) and all(identity)
    report['summary'] = summary
    report['status'] = 'OK'
except BaseException as e:
    import traceback
    report.update(status='FAILED', error=repr(e), traceback=traceback.format_exc())
    raise
finally:
    save()
    print(json.dumps(report.get('summary', {k: v for k, v in report.items()
                                           if k in ('status', 'error')}), indent=2), flush=True)
