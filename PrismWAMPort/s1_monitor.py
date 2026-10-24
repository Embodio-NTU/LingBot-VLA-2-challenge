"""Fixed held-out task coverage and paired VLM-use diagnostics; no stop heuristic."""
import math
import torch
from s1_logic import capture_rng, restore_rng, generator


def validation_indices(dataset):
    """One fixed middle window from one held-out episode per available task."""
    selected = {}
    for ri, record in enumerate(dataset.records):
        selected.setdefault(record['task'], (ri, record['length']//2))
    wanted = set(selected.values())
    return [i for i, item in enumerate(dataset.index) if item in wanted]


@torch.no_grad()
def evaluate(runtime, dataset, config, indices=None):
    indices = validation_indices(dataset) if indices is None else indices
    rng = capture_rng()
    adapter = runtime.adapter
    gates = adapter.gate_state()
    rows = []
    try:
        for index in indices:
            for clip_drop in (False, True):
                for vlm_on in (True, False):
                    restore_rng(rng)
                    gen = generator(config.seed, 'fixed_validation', index)
                    sample = dataset.get(index, gen, False, False)
                    decisions = {k:torch.zeros(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')}
                    decisions['clip'].fill_(clip_drop)
                    adapter.apply_gate_state(gates) if vlm_on else adapter.disable_vlm()
                    encoded = runtime.encode(sample, gen, decisions, config)
                    loss, parts = runtime.loss(encoded, report_anchor=True)
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite held-out loss')
                    rows.append(dict(identity=sample['identity'], clip_dropped=clip_drop, vlm_on=vlm_on,
                        losses=[float(x.detach()) for x in parts[:2]],
                        star_deviation=[float(x.detach()) for x in parts[2:]]))
                    del sample, encoded, loss, parts
    finally:
        adapter.apply_gate_state(gates)
        restore_rng(rng)
    deltas = []
    for i in range(0,len(rows),2):
        on, off = rows[i:i+2]
        deltas.append(dict(identity=on['identity'],clip_dropped=on['clip_dropped'],
            depth_loss_off_minus_on=off['losses'][0]-on['losses'][0],
            action_loss_off_minus_on=off['losses'][1]-on['losses'][1]))
    effective = adapter.effective_gains()
    assert all(math.isfinite(x) for x in effective)
    # Deployment-like case (VLM on, CLIP kept): how far the adapter has moved the
    # action velocity from original Star. Use it to select checkpoints.
    # Under 'convex_replace_v2' the CLIP-kept case is no longer the deployment
    # case at gain=1 -- both clip_dropped arms then coincide, which is itself the
    # receipt that the replacement is complete.
    deployed = [r for r in rows if r['vlm_on'] and not r['clip_dropped']]
    mean = lambda xs: sum(xs)/max(len(xs),1)
    # Watch the depth stream too. It is the most load-bearing branch measured
    # (depth_zero 16.75x seed jitter) and under these rules it is simultaneously
    # unsupervised (lambda_depth=0, no GT depth) and the one whose image port is
    # being replaced -- so its drift from original Star is the only signal that
    # the world model is still intact. step900 collapsed with this unwatched.
    return dict(cases=rows, paired_vlm_loss_deltas=deltas, heldout_windows=len(indices),
        topology=adapter.topology, scheduled_gain=gates['gain'],
        gate_effective_min_max=[min(effective),max(effective)],
        star_action_deviation_mean=mean([r['star_deviation'][1] for r in deployed]),
        star_depth_deviation_mean=mean([r['star_deviation'][0] for r in deployed]),
        scientific_auto_stop=False, note='Fixed one-window-per-task diagnostic, not rollout success or geometric calibration')
