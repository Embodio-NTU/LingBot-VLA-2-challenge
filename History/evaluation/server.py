"""Synchronous history/control serving with isolated per-episode flow noise."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import torch
import yaml
from History.evaluation.runtime import SessionMemory
from History.memory import HistoryEncoder
from History.target_memory import target_spec


class Sessions:
    def __init__(self, base, encoder=None):
        self.base, self.encoder = base, encoder
        self.sessions = {}

    def infer(self, observation):
        obs = dict(observation)
        sid = obs.pop('_eval_session')
        if obs.pop('_close_session', False):
            self.sessions.pop(sid, None)
            return {'closed': True}
        if 'path_to_pi_model' in obs:
            raise ValueError('Clients cannot reload model weights')
        if obs.get('reset'):
            if sid in self.sessions:
                raise ValueError('An active episode cannot silently reset')
            seed = int(obs.get('policy_seed', 0))
            if seed != 0:
                raise ValueError('Registered paired evaluation uses policy_seed=0')
            p = copy.copy(self.base)
            p.paired_noise_generator = torch.Generator(device='cpu').manual_seed(seed)
            p.current_history_residual = None
            memory = SessionMemory(self.encoder, obs.get('_history_mode', 'normal'), int(obs['_eval_k']), seed)
            def sample(*args, **kwargs):
                state = args[4] if len(args) > 4 else kwargs['state']
                shape = (state.shape[0], p.vla.model.config.n_action_steps, p.vla.model.config.max_action_dim)
                noise = torch.randn(shape, generator=p.paired_noise_generator, device='cpu', dtype=torch.float32)
                p.noise_sha256 = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
                kwargs['noise'] = noise.to(device=state.device, dtype=state.dtype)
                residual=p.current_history_residual
                kwargs['state_residual'] = residual['state'] if isinstance(residual,dict) else residual
                if isinstance(residual,dict):kwargs['action_residual']=residual['action']
                return p.vla.model.sample_actions(*args, **kwargs)
            p.sample_actions_fn = sample
            p.infer(dict(reset=True, robo_name='robotwin', policy_seed=seed))
            self.sessions[sid] = p, memory
            return dict(action=None, history_kind=self.encoder.kind if self.encoder is not None else None)
        if sid not in self.sessions:
            raise ValueError('A new episode must explicitly reset')
        p, memory = self.sessions[sid]
        residual, used = memory.prepare(obs)
        p.current_history_residual = residual
        inputs = {k:v for k,v in obs.items() if k.startswith('observation.') or k == 'task'}
        result = p.infer(inputs)
        result.update(memory.acknowledge(used))
        result['_noise_sha256'] = p.noise_sha256
        return result


def main(a):
    work = Path(a.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(Path(a.config).read_text())
    (work/'configs/robot_configs').mkdir(parents=True)
    robot = yaml.safe_load(Path(a.robot_config).read_text())
    robot['norm_stats'] = str(Path(a.norm).resolve())
    (work/'configs/robot_configs/robotwin.yaml').write_text(yaml.safe_dump(robot))
    cfg['data']['robot_config_root'] = str(work/'configs/robot_configs')
    (work/'inference.yaml').write_text(yaml.safe_dump(cfg))
    os.environ['EVAL_CONFIG'] = str(work/'inference.yaml')
    os.chdir(work)
    from History.evaluation.inference_policy import LingbotVLAv2Server
    from History.deterministic_moe import install
    from deploy.websocket_policy_server import WebsocketPolicyServer
    install()
    base = LingbotVLAv2Server(path_to_pi_model=a.weights, robot_norm_path=a.norm,
                              use_length=50, chunk_ret=True, use_bf16=True, use_fp32=False, use_compile=False)
    base.reset('robotwin')
    assert base.config.n_action_steps == base.config.chunk_size == 50
    assert base.config.num_steps == 10
    assert base.vla.model.config.vit_attn_implementation == 'flash_attention_2'
    encoder = None
    history_meta = None
    if a.history:
        if Path(a.history).resolve().parent != Path(a.weights).resolve():
            raise ValueError('History and base weights must be exported from the same checkpoint bundle')
        proof=json.loads((Path(a.weights)/'VERIFIED.json').read_text())
        if hashlib.sha256(Path(a.history).read_bytes()).hexdigest()!=proof['history']['sha256']:
            raise ValueError('History export hash mismatch')
        history_meta = torch.load(a.history, map_location='cpu', weights_only=False)
        target_spec(history_meta['kind'])
        if history_meta['updates']!=proof['step']-8000:
            raise ValueError('Wrong history representation')
        encoder = HistoryEncoder(kind=history_meta['kind'],kinematics=history_meta.get('kinematics')).cuda().eval()
        encoder.load_state_dict(history_meta['encoder'], strict=True)
        if not all(torch.isfinite(p).all() for p in encoder.parameters()):
            raise ValueError('Nonfinite history weights')
    meta = dict(model=a.label, precision='bf16', H=50, flow_steps=10, session_isolation=True,
                gpu=torch.cuda.get_device_name(0), tf32=False, exec_steps_on_client=True,
                temporal_ensemble=False, rtc=False, async_inference=False, policy_action_interpolation=False,
                vision_attention=base.vla.model.config.vit_attn_implementation, action_attention='eager',
                moe_backend='robby_fixed_order_v1', history_kind=encoder.kind if encoder is not None else None,
                history_spec=encoder.spec if encoder is not None else None,
                history_updates=history_meta['updates'] if history_meta else None,
                history_norm_sha256=history_meta['normalization_sha256'] if history_meta else None,
                history_weights_sha256=hashlib.sha256(Path(a.history).read_bytes()).hexdigest() if a.history else None)
    (work/'server_metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    print('SESSION_SERVER_READY', json.dumps(meta), flush=True)
    WebsocketPolicyServer(Sessions(base, encoder), host='127.0.0.1', port=a.port, metadata=meta).serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ['work-dir','config','robot-config','norm','weights','label']:
        p.add_argument('--'+key, required=True)
    p.add_argument('--history')
    p.add_argument('--port', type=int, required=True)
    main(p.parse_args())
