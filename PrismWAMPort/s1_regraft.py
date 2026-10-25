"""Split a committed checkpoint and keep only what the next topology can reuse.

Two hops are defined, both selected by `--target`:

v1 -> v2 (`convex_replace_v2`). Of the 202 trainable v1 tensors, exactly two
survive: `projection.weight` and `projection.bias` (3,278,080 parameters). They
transfer unchanged because `projection` is applied per prefix token with no
positional or per-layer parameters, so it means the same thing under either
image port. The 200 dropped tensors (40 x `theta`, 40 x 4 LoRA factors =
26,214,440 parameters) have NO v2 counterpart: under `convex_replace_v2` both
the CLIP and the VLM context traverse the same frozen `k_img`/`v_img`/
`norm_k_img`, so there is no separate VLM projection to warm-start, and the
scalar gate is driven by a forced schedule rather than by a learned `theta`.

v2 -> v3 (`segment_residual_v3`). NOTHING is dropped. v3 is v2 plus a
per-segment residual that is exact identity at initialisation, so the whole v2
trainable set -- the projection and all 40 learned gate offsets -- is still
meaningful and transfers verbatim; the residual's parameters are simply new and
start at zero. This hop is a strict extension, which is why its `dropped` block
is empty and its receipt reports the learned gate offsets it is PRESERVING
rather than discarding.

How much function a hop discards is measured, not asserted: the receipt reports
the source run's effective gains actually present in the checkpoint. On the v1
step100 ablation the maximum |0.5*tanh(theta)| was 0.0012, and `vlm_off` moved
the action by 0.00134 rad = 0.12x the 0.0107 rad seed jitter -- i.e. the v1
tensors were doing almost nothing. Read the printed numbers before trusting any
warm start.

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
from s1_port import (REGRAFT_FORMATS, REGRAFT_SOURCE, TOPOLOGY_V1, TOPOLOGY_V2, TOPOLOGY_V3,
                     projection_parameters, trainable_names)

PROJECTION = ('projection.weight', 'projection.bias')
# Tensors each hop carries over. v2 can only reuse the projection; v3 reuses the
# whole v2 set, so its KEEP is resolved from the source's trainable names.
KEEP = {TOPOLOGY_V2: lambda names: set(PROJECTION), TOPOLOGY_V3: set}
DROP_REASON = {TOPOLOGY_V2: 'no counterpart under convex_replace_v2: both image '
                            'sources share the frozen k_img/v_img',
               TOPOLOGY_V3: 'nothing is dropped: segment_residual_v3 is convex_replace_v2 '
                            'plus a residual that starts at exact identity'}


def effective_gain_stats(master, config):
    """The source run's per-layer learned gain, as a transfer/discard receipt.

    v1's gate is `0.5*tanh(theta)` with no schedule behind it, so the number is
    the whole injection the checkpoint had learned. v2's is
    `gate_offset*tanh(gate)`, a bounded deviation AROUND the forced schedule, so
    the schedule's own endpoint is reported next to it -- a near-zero offset
    there means the layers accepted the schedule, not that nothing was learned.
    """
    topology = config.get('topology', TOPOLOGY_V1)
    name = '.theta' if topology == TOPOLOGY_V1 else '.gate'
    bound = .5 if topology == TOPOLOGY_V1 else float(config.get('gate_offset', 0.))
    gains = sorted(float(bound * master[n].float().tanh()) for n in master if n.endswith(name))
    if not gains:
        return None
    stats = {'gate': name.lstrip('.'), 'bound': bound, 'layers': len(gains),
             'abs_min': min(abs(g) for g in gains), 'abs_max': max(abs(g) for g in gains),
             'median': gains[len(gains) // 2]}
    if topology != TOPOLOGY_V1:
        stats['scheduled_gain_target'] = float(config.get('gate_target', 0.))
    return stats


def regraft(checkpoint, store, target=TOPOLOGY_V2):
    """Verify a committed checkpoint and return the warm-start payload for `target`."""
    if target not in REGRAFT_FORMATS:
        raise ValueError('No warm-start hop defined for ' + repr(target))
    source_topology = REGRAFT_SOURCE[target]
    manifest = store.verify(checkpoint)
    base = json.loads((store.root / 'base.json').read_text())
    config = base['provenance']['config']
    if config.get('topology', TOPOLOGY_V1) != source_topology:
        raise ValueError('Source run is not the ' + source_topology + ' topology')
    # Locally produced, owner-verified training checkpoint with a checked sha256.
    state = store.read_state(checkpoint)
    master = state['optim']['master']
    expected = trainable_names(source_topology, 40, config.get('segment_rank', 0))
    if set(master) != expected:
        raise ValueError('Source masters are not the full ' + source_topology + ' trainable set')
    keep = KEEP[target](expected)
    tensors = {}
    for name in sorted(keep):
        value = master[name].detach().float().clone()
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite source tensor: ' + name)
        tensors[name] = value
    if sum(tensors[n].numel() for n in PROJECTION) != projection_parameters():
        raise ValueError('Unexpected projection parameter count')
    dropped = sorted(set(master) - keep)
    # Everything v3 adds is zero-initialised by construction (see
    # s1_port.segment_residual); naming it here is a receipt, while the
    # authoritative list for a given rank comes from the live adapter's
    # `load_projection` return under the key `fresh`.
    introduced = sorted(trainable_names(target, 40, 0) - keep)
    payload = {'format': REGRAFT_FORMATS[target], 'tensors': tensors,
               'source': {'run_id': store.run_id, 'step': manifest['step'],
                          'world': manifest['world'], 'checkpoint': checkpoint.name,
                          'state_sha256': manifest['files'].get('state.pt',manifest['files'].get('adapter.pt'))['sha256'],
                          'checkpoint_manifest_sha256': sha256(checkpoint/'manifest.json'),
                          'base_sha256': manifest['base_sha256'],
                          'topology': source_topology,
                          'config': config},
               'dropped': {'tensors': len(dropped), 'names': dropped,
                           'parameters': sum(master[n].numel() for n in dropped),
                           'reason': DROP_REASON[target]},
               'receipt': {'target': target,
                           'kept_tensors': len(tensors),
                           'kept_parameters': sum(v.numel() for v in tensors.values()),
                           'source_effective_gain': effective_gain_stats(master, config),
                           'introduced_zero_init': introduced,
                           'introduced_note': 'at a nonzero segment rank residual.down/up are '
                                              'added too; up is zero so the delta is still '
                                              'identity at step 0',
                           'moments_reset': True, 'sampler_reset': True,
                           'note': 'Warm start of a NEW run. Adam moments, the sampler '
                                   'cursor and the LR schedule all restart at zero.'}}
    if target == TOPOLOGY_V2:
        # The original v1->v2 key. Kept so payloads already on disk, and the
        # readers that expect them, are unaffected by the v3 generalization.
        payload['projection'] = payload.pop('tensors')
    elif target == TOPOLOGY_V3:
        from s1_split import inference_state
        source_inference=state.get('inference',inference_state(config,manifest['step']))
        if source_inference['gain']!=.9:
            raise ValueError('V3 starts at gain0.9; source checkpoint must have the same saved gain')
        payload['source']['inference']=source_inference
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='Owned source elastic run root')
    p.add_argument('--out', required=True, help='Destination regraft payload (.pt)')
    p.add_argument('--checkpoint', help='Checkpoint directory name; default: latest valid')
    p.add_argument('--target', default=TOPOLOGY_V2, choices=sorted(REGRAFT_FORMATS),
                   help='Topology the warm start is FOR')
    a = p.parse_args()
    store = CheckpointStore(a.run)
    checkpoint = store.root / a.checkpoint if a.checkpoint else store.latest()
    if checkpoint is None:
        raise RuntimeError('No valid checkpoint in the run')
    payload = regraft(Path(checkpoint), store, a.target)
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
