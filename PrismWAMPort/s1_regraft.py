"""Split a v1 `lora_residual_v1` checkpoint and keep only what v2 can reuse.

Of the 202 trainable v1 tensors, exactly two survive the topology change:
`projection.weight` and `projection.bias` (3,278,080 parameters). They transfer
unchanged because `projection` is applied per prefix token with no positional or
per-layer parameters, so it means the same thing under either image port.

The 200 dropped tensors (40 x `theta`, 40 x 4 LoRA factors = 26,214,440
parameters) have NO v2 counterpart: under `convex_replace_v2` both the CLIP and
the VLM context traverse the same frozen `k_img`/`v_img`/`norm_k_img`, so there
is no separate VLM projection to warm-start, and the scalar gate is driven by a
forced schedule rather than by a learned `theta`.

How much function is being discarded is measured, not asserted: the receipt
reports the v1 effective gains |0.5*tanh(theta)| actually present in the
checkpoint. On the step100 ablation the maximum was 0.0012, and `vlm_off` moved
the action by 0.00134 rad = 0.12x the 0.0107 rad seed jitter -- i.e. the dropped
tensors were doing almost nothing. Run this against the real 500-update
checkpoint and read the printed numbers before trusting the warm start.

The FP32 optimizer masters are the source, not the bf16 forward copies: at a
committed update boundary the forward weights are exact casts of the masters, so
the masters are the higher-precision of two equal values.
"""
import argparse
import json
from pathlib import Path
import torch

from s1_elastic import CheckpointStore
from s1_logic import sha256
from s1_port import REGRAFT_FORMAT, TOPOLOGY_V1, projection_parameters, trainable_names

KEEP = ('projection.weight', 'projection.bias')


def effective_gain_stats(master):
    """v1 |0.5*tanh(theta)| across the 40 blocks, as a discard receipt."""
    gains = sorted(float(.5 * master[n].float().tanh())
                   for n in master if n.endswith('.theta'))
    if not gains:
        return None
    return {'layers': len(gains), 'abs_min': min(abs(g) for g in gains),
            'abs_max': max(abs(g) for g in gains),
            'median': gains[len(gains)//2]}


def regraft(checkpoint, store):
    """Verify a committed v1 checkpoint and return the v2 regraft payload."""
    manifest = store.verify(checkpoint)
    base = json.loads((store.root / 'base.json').read_text())
    config = base['provenance']['config']
    if config.get('topology', TOPOLOGY_V1) != TOPOLOGY_V1:
        raise ValueError('Source run is not the LoRA-residual topology')
    # Locally produced, owner-verified training checkpoint with a checked sha256.
    state = torch.load(checkpoint / 'state.pt', map_location='cpu', weights_only=False)
    master = state['optim']['master']
    expected = trainable_names(TOPOLOGY_V1, 40)
    if set(master) != expected:
        raise ValueError('Source masters are not the full v1 trainable set')
    projection = {}
    for name in KEEP:
        value = master[name].detach().float().clone()
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite source projection: ' + name)
        projection[name] = value
    if sum(v.numel() for v in projection.values()) != projection_parameters():
        raise ValueError('Unexpected projection parameter count')
    dropped = sorted(set(master) - set(KEEP))
    payload = {'format': REGRAFT_FORMAT, 'projection': projection,
               'source': {'run_id': store.run_id, 'step': manifest['step'],
                          'world': manifest['world'], 'checkpoint': checkpoint.name,
                          'state_sha256': manifest['files']['state.pt']['sha256'],
                          'base_sha256': manifest['base_sha256'],
                          'config': config},
               'dropped': {'tensors': len(dropped), 'names': dropped,
                           'parameters': sum(master[n].numel() for n in dropped),
                           'reason': 'no counterpart under convex_replace_v2: both '
                                     'image sources share the frozen k_img/v_img'},
               'receipt': {'kept_parameters': projection_parameters(),
                           'source_v1_effective_gain': effective_gain_stats(master),
                           'moments_reset': True, 'sampler_reset': True,
                           'note': 'Warm start of a NEW run. Adam moments, the sampler '
                                   'cursor and the LR schedule all restart at zero.'}}
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='Owned v1 elastic run root')
    p.add_argument('--out', required=True, help='Destination regraft payload (.pt)')
    p.add_argument('--checkpoint', help='Checkpoint directory name; default: latest valid')
    a = p.parse_args()
    store = CheckpointStore(a.run)
    checkpoint = store.root / a.checkpoint if a.checkpoint else store.latest()
    if checkpoint is None:
        raise RuntimeError('No valid checkpoint in the run')
    payload = regraft(Path(checkpoint), store)
    out = Path(a.out)
    with out.open('xb') as f:  # Never overwrite an existing training artifact.
        torch.save(payload, f)
    receipt = {'out': str(out.resolve()), 'out_sha256': sha256(out),
               'source': payload['source'], 'dropped': {k: v for k, v in payload['dropped'].items()
                                                        if k != 'names'},
               'receipt': payload['receipt']}
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
