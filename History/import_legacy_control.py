"""Import immutable TensorBoard scalars for a reused, existing baseline.

This creates an evidence adapter, never a synthetic training attempt. The
checkpoint and original events stay untouched; strict export still audits DCP.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


FIELDS = {k: 'training/'+k for k in (
    'loss', 'vla_loss', 'depth_loss', 'future_depth_loss', 'future_video_loss',
    'grad_norm', 'lr', 'expert_lr')}
FIELDS['step_seconds'] = 'steptime'


def scalar_rows(scalars, first, last):
    rows = {step: dict(step=step, source='legacy_tensorboard')
            for step in range(first, last+1)}
    for field, tag in FIELDS.items():
        seen = set()
        for event in scalars(tag):
            if event.step not in rows:
                continue
            if event.step in seen:
                raise ValueError(f'Duplicate scalar: {tag} step {event.step}')
            if not math.isfinite(event.value):
                raise ValueError(f'Nonfinite scalar: {tag} step {event.step}')
            seen.add(event.step)
            rows[event.step][field] = event.value
            if field == 'loss':
                rows[event.step]['source_wall_time'] = event.wall_time
        if seen != set(rows):
            raise ValueError(f'Missing scalar: {tag}: {sorted(set(rows)-seen)[:10]}')
    return rows


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main(a):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    out = Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows, sources = {}, []
    for spec in a.event_range:
        bounds, directory = spec.split('=', 1)
        first, last = map(int, bounds.split(':'))
        files = sorted(Path(directory).glob('events.out.tfevents*'))
        if not files:
            raise ValueError('No event files: '+directory)
        proof = [dict(path=str(f), sha256=digest(f), bytes=f.stat().st_size) for f in files]
        events = EventAccumulator(directory, size_guidance={'scalars': 0, 'images': 1, 'histograms': 1})
        events.Reload()
        rr = scalar_rows(events.Scalars, first, last)
        if set(rows) & set(rr):
            raise ValueError('Overlapping event ranges')
        if any(digest(f) != p['sha256'] for f, p in zip(files, proof)):
            raise ValueError('Source events changed during import')
        rows.update(rr)
        sources.append(dict(first=first, last=last, files=proof))
    if set(rows) != set(range(8001, 10001)):
        raise ValueError('Require all 2000 actual baseline steps, 8001–10000')
    provenance = dict(kind='reused_existing_baseline10k', checkpoint=a.checkpoint,
        event_sources=sources, scalar_precision='original TensorBoard float32; no text rounding',
        batch_order_equivalence_verified=False, rng_equivalence_verified=False,
        limitation='Same clean data and LR schedule; old continuation has a 9k restart and only CPU Torch RNG saved. Not an exactly paired stochastic continuation.')
    (out/'output').mkdir()
    metrics = out/'output/training_metrics.jsonl'
    metrics.write_text(''.join(json.dumps(rows[k])+'\n' for k in sorted(rows)))
    provenance['metrics_sha256'] = digest(metrics)
    log = out/'PROVENANCE.json'
    log.write_text(json.dumps(provenance, indent=2)+'\n')
    state = dict(arm='control', status='complete', checkpoint=a.checkpoint,
        provenance=provenance,
        attempts=[dict(kind='legacy_event_import', run=str(out), log=str(log),
                       resume_step=8000, checkpoint=a.checkpoint)],
        events=[dict(time=datetime.now(timezone.utc).isoformat(), kind='user_authorized_existing_control_reuse')])
    (out/'status.json').write_text(json.dumps(state, indent=2)+'\n')
    print(json.dumps(dict(status=str(out/'status.json'), steps=len(rows), provenance=provenance)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--event-range', action='append', required=True, help='first:last=/event/directory')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    main(p.parse_args())
