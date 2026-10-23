#!/usr/bin/env python3
"""Compare resumed smoke metrics, first-batch fingerprints and final rank state."""
import argparse
import json
import math
from pathlib import Path
import re
import sys


def verify(a):
    reference, resumed = Path(a.reference_run), Path(a.resumed_run)
    ref = {x['step']: x for x in map(json.loads, (reference / 'training_metrics.jsonl').read_text().splitlines())}
    got = list(map(json.loads, (resumed / 'training_metrics.jsonl').read_text().splitlines()))
    if not got:
        raise ValueError('No resumed training steps')
    reference_log = Path(a.reference_log).read_text()
    resumed_log = Path(a.resumed_log).read_text()
    for token in ['STRICT_OPTIMIZER_RESTORED', 'STRICT_RESUME_LR_VERIFIED', 'STRICT_RESUME_RNG_VERIFIED', 'STRICT_RESUME_BATCH_VERIFIED']:
        if token not in resumed_log:
            raise ValueError(f'Missing resume evidence: {token}')
    pat = r'FULL_BATCH_FINGERPRINT rank=(\d+) step=(\d+) sha256=([a-f0-9]+) cuda_rng=([a-f0-9]+)'
    first = got[0]['step']
    ref_fp = {(int(r), int(s)): (h, rng) for r, s, h, rng in re.findall(pat, reference_log)}
    got_fp = {(int(r), int(s)): (h, rng) for r, s, h, rng in re.findall(pat, resumed_log)}
    for rank in range(8):
        if ref_fp[(rank, first)] != got_fp[(rank, first)]:
            raise ValueError(f'First batch/CUDA RNG mismatch at rank {rank}')
    keys = ['loss', 'vla_loss', 'depth_loss', 'future_depth_loss', 'future_video_loss', 'grad_norm', 'lr', 'expert_lr']
    for row in got:
        for key in keys:
            value, expected = row[key], ref[row['step']][key]
            if value is None and expected is None:
                continue
            if not math.isfinite(value) or abs(value - expected) > a.atol:
                raise ValueError(f'Step {row["step"]} {key} differs: {value} vs {expected}')
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from History.state_audit import fingerprint
    final = got[-1]['step']
    state_keys = ['global_step', 'data_epoch', 'data_epoch_step', 'lr_scheduler', 'train_dataloader',
                  'torch_rng_state', 'cuda_rng_state', 'python_rng_state', 'numpy_rng_state', 'scheduler_steps', 'history']
    for rank in range(8):
        states = []
        for run in [reference, resumed]:
            cp = run / f'checkpoints/global_step_{final}'
            for sub in ['model/.metadata', 'optimizer/.metadata']:
                if not (cp / sub).is_file():
                    raise FileNotFoundError(cp / sub)
            states.append(torch.load(cp / f'extra_state/extra_state_rank_{rank}.pt', map_location='cpu', weights_only=False))
        for key in state_keys:
            if fingerprint(states[0][key]) != fingerprint(states[1][key]):
                raise ValueError(f'Final {key} mismatch at rank {rank}')
    result = dict(status='passed', resumed_steps=[x['step'] for x in got], ranks=8,
                  first_batch_and_cuda_rng_exact=True, metrics_atol=a.atol, final_extra_state_exact=True,
                  note='Does not compare every model/optimizer tensor; strict load evidence and state/metric comparison.')
    if a.output:
        with Path(a.output).open('x') as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run', required=True)
    p.add_argument('--reference-log', required=True)
    p.add_argument('--resumed-run', required=True)
    p.add_argument('--resumed-log', required=True)
    p.add_argument('--atol', type=float, default=0.)
    p.add_argument('--output')
    verify(p.parse_args())
