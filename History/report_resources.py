"""Summarize observed GPU process lifetimes without double counting a device.

These are process-residency estimates, including initialization and teardown,
not CUDA compute hours. Read-only observers cannot reconstruct earlier exited
work or processes shorter than their sampling interval.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def union_seconds(intervals):
    """Merge overlapping lifetimes on one physical GPU."""
    total = 0.0
    end = None
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError('Process lifetime ends before it starts')
        if end is None or start > end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = stop if end is None else max(end, stop)
    return total


def snapshot(folder):
    folder = Path(folder)
    status_bytes = (folder / 'status.json').read_bytes()
    event_bytes = (folder / 'events.jsonl').read_bytes()
    status = json.loads(status_bytes)
    cutoff = datetime.fromisoformat(status['time_utc']).timestamp()
    processes = {}
    observed = []
    # Ignore only an unfinished append after the last complete newline. The
    # published status cannot refer to it because the observer writes it last.
    complete_events = event_bytes[:event_bytes.rfind(b'\n') + 1]
    for line in complete_events.splitlines():
        event = json.loads(line)
        # events.jsonl can advance beyond the atomically published status.
        if event['observed_epoch'] > cutoff + 1e-6:
            continue
        observed.append(event['observed_epoch'])
        key = event['key']
        if event['event'] == 'first_seen':
            if key in processes:
                raise ValueError('Duplicate first observation: ' + key)
            processes[key] = dict(event)
        elif event['event'] == 'exit_interval':
            if key not in processes:
                raise ValueError('Exit without first observation: ' + key)
            processes[key].update(event)
        else:
            raise ValueError('Unknown audit event: ' + event['event'])
    for key, active in status['active'].items():
        if key not in processes:
            raise ValueError('Active process missing first observation: ' + key)
        processes[key].update(active)
    rows = []
    for key, p in processes.items():
        active = key in status['active']
        if not active and p['event'] != 'exit_interval':
            raise ValueError('Process neither active nor exited: ' + key)
        lower = p['last_seen_epoch'] if active else p['exit_after_epoch']
        upper = lower if active else p['exit_by_epoch']
        rows.append(dict(hostname=status['hostname'], gpu_uuid=p['gpu_uuid'],
                         pid=p['pid'], kind=p['kind'], start=p['started_epoch'],
                         end_lower=lower, end_upper=upper, active=active))
    provenance = dict(folder=str(folder), hostname=status['hostname'],
                      snapshot_utc=status['time_utc'], sampling_seconds=status['sampling_seconds'],
                      first_event_epoch=min(observed) if observed else None,
                      status_sha256=hashlib.sha256(status_bytes).hexdigest(),
                      events_sha256=hashlib.sha256(event_bytes).hexdigest())
    return rows, provenance


def aggregate(rows):
    devices = sorted({(r['hostname'], r['gpu_uuid']) for r in rows})
    result = {}
    for kind in ['all'] + sorted({r['kind'] for r in rows}):
        selected = rows if kind == 'all' else [r for r in rows if r['kind'] == kind]
        by_device = []
        for host, gpu in devices:
            rr = [r for r in selected if (r['hostname'], r['gpu_uuid']) == (host, gpu)]
            if not rr:
                continue
            bounds = {name: union_seconds((r['start'], r['end_' + name]) for r in rr) / 3600
                      for name in ('lower', 'upper')}
            by_device.append(dict(hostname=host, gpu_uuid=gpu, processes=len(rr),
                                  gpu_hours_lower=bounds['lower'], gpu_hours_upper=bounds['upper']))
        result[kind] = dict(gpu_hours_lower=sum(d['gpu_hours_lower'] for d in by_device),
                            gpu_hours_upper=sum(d['gpu_hours_upper'] for d in by_device),
                            devices=by_device)
    return result


def main(args):
    rows, sources = [], []
    for folder in args.audit:
        rr, source = snapshot(folder)
        rows.extend(rr)
        sources.append(source)
    if len({s['hostname'] for s in sources}) != len(sources):
        raise ValueError('Use one continuous observer per node; do not merge duplicate audits')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(time_utc=datetime.now(timezone.utc).isoformat(),
                  complete_observed_processes=not any(r['active'] for r in rows),
                  sources=sources, usage=aggregate(rows),
                  interpretation='Per-device union of process lifetimes; lower/upper bound only the observed exit interval',
                  limitations=['Includes loading, idle gaps inside persistent services, and teardown; not CUDA compute hours',
                               'Start time is process creation, possibly before its first CUDA allocation',
                               'Earlier exited work (including Stage A) and sub-interval processes are not covered',
                               'Active processes are counted only through the snapshot time',
                               'Category hours may overlap; use the all-category union as the total'])
    with (out / 'processes.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=['hostname', 'gpu_uuid', 'pid', 'kind', 'start',
                                              'end_lower', 'end_upper', 'active'])
        writer.writeheader()
        writer.writerows(rows)
    (out / 'resources.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='append', required=True)
    parser.add_argument('--output', required=True)
    main(parser.parse_args())
