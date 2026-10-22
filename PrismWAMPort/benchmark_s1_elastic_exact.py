"""Fork this test's tiny synthetic checkpoint twice and compare NCCL resumes.

Never copies a frozen model or mutates the source run. The forks live in fresh
test-owned directories; checkpoint copies are explicitly test fixtures.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from s1_elastic import CheckpointStore, atomic_json


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def main():
    p = argparse.ArgumentParser()
    for name in ('source', 'out', 'lock-root', 'config'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--gpus', nargs=3, required=True)
    a = p.parse_args()
    source = CheckpointStore(a.source)
    checkpoint = source.latest()
    metadata = source.verify(checkpoint)
    if metadata['step'] != 10 or metadata['world'] != 3:
        raise ValueError('Use the bounded synthetic 1→3 step10 result')
    if json.loads((source.root / 'base.json').read_text())['provenance']['mode'] != 'synthetic-GPU-infrastructure-smoke':
        raise ValueError('Only tiny synthetic checkpoint fixtures may be copied')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for label in ('a', 'b'):
        run = out / label
        run.mkdir()
        for name in ('owner.json', 'base.json'):
            shutil.copy2(source.root / name, run / name)
        shutil.copytree(checkpoint, run / checkpoint.name)
        command = [sys.executable, str(Path(__file__).with_name('s1_supervisor.py')),
                   '--root', 'synthetic', '--manifest', 'synthetic', '--prefix-export', 'synthetic',
                   '--out', str(run), '--lock-root', a.lock_root, '--config', a.config,
                   '--updates', '15', '--max-gpus', '3', '--gpus', *a.gpus,
                   '--poll-seconds', '1', '--debounce-seconds', '1', '--max-seconds', '120',
                   '--max-restarts', '0', '--smoke', '--resume']
        with (out / (label + '.log')).open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=150)
        store = CheckpointStore(run)
        latest = store.latest()
        assert store.verify(latest)['step'] == 15
        results.append(torch.load(latest / 'state.pt', map_location='cpu', weights_only=False))
    assert exact(results[0], results[1])
    atomic_json(out / 'receipt.json', {'status': 'PASS_EXACT_SAME_WORLD_GPU_RESUME',
                'world': 3, 'from_step': 10, 'to_step': 15, 'global_batch': 1024,
                'master_adam_schedule_sampler_exact': True, 'independent_continuations': 2})


if __name__ == '__main__':
    main()
