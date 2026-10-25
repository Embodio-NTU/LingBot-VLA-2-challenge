"""Synchronous local policy server; one model, isolated per-episode state."""
import argparse
import json
from pathlib import Path

import torch

from RTC.runtime import Sessions, load_baseline, sha
from RTC.sampler import RTCConfig
from RTC.config import CHECKPOINTS, DEFAULT_MODE, DEFAULT_BETA, MODES


def main(a):
    output = Path(a.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = load_baseline(a.deployment, a.source, a.checkpoint)
    from deploy.websocket_policy_server import WebsocketPolicyServer
    code_files = sorted(Path(__file__).resolve().parent.glob('*.py'))
    code_hashes = {p.name: sha(p) for p in code_files}
    checkpoint_dir = Path(a.deployment)/'models'/a.checkpoint
    memory_factory = None
    history_metadata = {}
    if a.checkpoint in ('history_v2_9k', 'history_control_9k') or a.checkpoint.startswith('paired_'):
        from RTC.history_bridge import load_memory
        memory_factory, history_metadata = load_memory(checkpoint_dir,
            a.checkpoint == 'history_v2_9k' or a.checkpoint.startswith(('paired_history_', 'paired_strong_history_')))
    checkpoint_proofs = {p.name: sha(p) for p in checkpoint_dir.glob('*.json')
                         if p.name in ('READY.json', 'VERIFIED.json', 'SOURCE_MATCH.json')}
    metadata = dict(model=a.checkpoint, H=50, flow_steps=10, precision='bf16',
                    vision_attention=base.vla.model.config.vit_attn_implementation,
                    gpu=torch.cuda.get_device_name(0),
                    norm_sha256=sha(Path(a.deployment)/'configs/robotwin_norm.json'),
                    code_sha256=__import__('hashlib').sha256(json.dumps(code_hashes, sort_keys=True).encode()).hexdigest(),
                    code_files_sha256=code_hashes, checkpoint_proofs_sha256=checkpoint_proofs,
                    source='RTC.server', conditions=Sessions.conditions, default_condition=a.mode,
                    beta=a.beta, alpha=a.alpha, d=a.d, async_inference=False,
                    policy_action_interpolation=False, exec_steps_on_client=True,
                    **history_metadata)
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2))
    policy = Sessions(base, Path(a.deployment)/'configs/robotwin_norm.json',
                      output/'inference', RTCConfig(a.beta, a.alpha, a.d), default_condition=a.mode,
                      memory_factory=memory_factory)
    print('RTC_SERVER_READY', json.dumps(metadata), flush=True)
    WebsocketPolicyServer(policy, host='127.0.0.1', port=a.port,
                          metadata=metadata).serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('deployment', 'source', 'output'):
        p.add_argument('--'+k, required=True)
    p.add_argument('--checkpoint', choices=CHECKPOINTS, default='paired_control_16000')
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--mode', choices=MODES, default=DEFAULT_MODE)
    p.add_argument('--beta', type=float, default=DEFAULT_BETA)
    p.add_argument('--alpha', type=float, default=1)
    p.add_argument('--d', type=int, default=0)
    main(p.parse_args())
