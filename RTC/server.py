"""Synchronous local policy server; one model, isolated per-episode state."""
import argparse
import json
from pathlib import Path

import torch

from RTC.runtime import Sessions, load_baseline, sha
from RTC.sampler import RTCConfig


def main(a):
    output = Path(a.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = load_baseline(a.deployment, a.source, a.checkpoint)
    from deploy.websocket_policy_server import WebsocketPolicyServer
    metadata = dict(model=a.checkpoint, H=50, flow_steps=10, precision='bf16',
                    vision_attention=base.vla.model.config.vit_attn_implementation,
                    gpu=torch.cuda.get_device_name(0),
                    norm_sha256=sha(Path(a.deployment)/'configs/robotwin_norm.json'),
                    source='RTC.server', conditions=Sessions.conditions,
                    beta=a.beta, alpha=a.alpha, d=a.d, async_inference=False,
                    policy_action_interpolation=False, exec_steps_on_client=True)
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2))
    policy = Sessions(base, Path(a.deployment)/'configs/robotwin_norm.json',
                      output/'inference', RTCConfig(a.beta, a.alpha, a.d))
    print('RTC_SERVER_READY', json.dumps(metadata), flush=True)
    WebsocketPolicyServer(policy, host='127.0.0.1', port=a.port,
                          metadata=metadata).serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('deployment', 'source', 'output'):
        p.add_argument('--'+k, required=True)
    p.add_argument('--checkpoint', choices=['7k', '8k', '9k'], default='8k')
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--beta', type=float, default=5)
    p.add_argument('--alpha', type=float, default=1)
    p.add_argument('--d', type=int, default=0)
    main(p.parse_args())
