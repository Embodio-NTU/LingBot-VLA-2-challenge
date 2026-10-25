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


def swapped_instructions(dataset):
    """task -> the NEXT task's instruction, in sorted task order.

    Built from the full split's records rather than from the rank's slice of the
    validation indices, so the pairing is identical at every world size. Under an
    elastic supervisor the world changes mid-run; a pairing that depended on it
    would make the metric below incomparable across exactly the restarts it is
    meant to be read through.
    """
    tasks = sorted({r['task']: r['instruction'] for r in dataset.records}.items())
    if len(tasks) < 2:
        return {}
    return {task: tasks[(i + 1) % len(tasks)][1] for i, (task, _) in enumerate(tasks)}


@torch.no_grad()
def instruction_probe(runtime, sample, swaps, encoded, parts):
    """Re-run ONLY the VLM prefix on another task's instruction.

    This is the tripwire for the failure mode `segment_residual_v3` introduces.
    With the 4.47e9-parameter prefix trainable, the cheapest way to satisfy the
    frozen-Star action anchor is for the VLM to make its 286-token payload behave
    like the CLIP features Star was built on -- which means discarding exactly the
    language grounding the port was opened for, while every loss in the objective
    keeps improving. A collapse is silent in `star_action_deviation_mean` and in
    `paired_vlm_loss_deltas`; it is not silent here.

    Everything except the prefix is held fixed: the same noise, the same
    timesteps, and in particular Star's OWN frozen T5 context still carries the
    TRUE instruction. So the delta is attributable to the VLM payload's language
    content alone, and is not a restatement of the already-known `t5_empty`
    sensitivity (5.38x seed jitter in the step100 ablation).

    A healthy run has a clearly positive `action_loss_delta`; a value decaying
    toward zero while the action loss improves is the anchor winning.
    """
    probe = dict(sample)
    probe['instruction'] = swaps[sample['identity'][0]]
    hidden, mask, _ = runtime.prefix(**runtime.prefix_inputs(probe))
    loss, swapped = runtime.loss((hidden, mask, *encoded[2:]), report_anchor=True)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite swapped-instruction held-out loss')
    return dict(identity=sample['identity'],
                depth_loss_delta=float(swapped[0].detach() - parts[0].detach()),
                action_loss_delta=float(swapped[1].detach() - parts[1].detach()),
                star_action_deviation_delta=float(swapped[3].detach() - parts[3].detach()))


@torch.no_grad()
def evaluate(runtime, dataset, config, indices=None):
    indices = validation_indices(dataset) if indices is None else indices
    rng = capture_rng()
    adapter = runtime.adapter
    gates = adapter.gate_state()
    swaps = swapped_instructions(dataset)
    rows, language = [], []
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
                    if vlm_on and not clip_drop and sample['identity'][0] in swaps:
                        language.append(instruction_probe(runtime, sample, swaps, encoded, parts))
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
        # Language-grounding tripwire; see instruction_probe. Reported as None
        # rather than 0.0 when no probe ran, so "not measured" never reads as
        # "measured and collapsed".
        swapped_instruction_cases=language,
        swapped_instruction_windows=len(language),
        swapped_instruction_action_loss_delta=mean([r['action_loss_delta'] for r in language]) if language else None,
        swapped_instruction_depth_loss_delta=mean([r['depth_loss_delta'] for r in language]) if language else None,
        swapped_instruction_action_deviation_delta=mean([r['star_action_deviation_delta'] for r in language]) if language else None,
        scientific_auto_stop=False, note='Fixed one-window-per-task diagnostic, not rollout success or geometric calibration')
