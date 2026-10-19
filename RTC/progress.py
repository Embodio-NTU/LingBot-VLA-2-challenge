"""Monitor only explicitly recorded private runs and preserve every snapshot."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import time

from RTC.collect import collect, validate_plan


def utc():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def health(rows):
    groups = defaultdict(lambda: dict(valid=0, invalid_env=0, runtime_error=0))
    nonfinite = []
    for r in rows:
        # The threshold is per setting/condition. Also report the pooled setting
        # count, but never silently use it to change the registered threshold.
        key = '/'.join((r['checkpoint'], r['group'], r['setting']))
        groups[key][r['status']] += 1
        if r['nonfinite']:
            nonfinite.append(r['source_result'])
    breaches = []
    for k, c in groups.items():
        n = c['valid']+c['runtime_error']
        c.update(denominator=n, rate=c['runtime_error']/n if n else None,
                 evaluable=n >= 200)
        if n >= 200 and c['rate'] > .02:
            breaches.append(k)
    return dict(groups=dict(groups), nonfinite=nonfinite, runtime_breaches=breaches)


def stop(dispatches, reason):
    """No signals: workers finish their current episode then release own server."""
    for dispatch in dispatches:
        data = json.loads((Path(dispatch)/'dispatch.json').read_text())
        for node in data['nodes']:
            p = node['run']+'/STOP'
            script = ('from pathlib import Path;import json;'
                      'p=Path('+repr(p)+');p.touch(exist_ok=True);'
                      'print(str(p))')
            subprocess.run(['ssh', node['host'], 'python3 -c '+shlex.quote(script)], check=True)


def watch(plan_path, dispatches, output, fixed_exports=(), interval=60):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path(plan_path).read_text())
    while True:
        snap = root/utc()
        snap.mkdir()
        paths = list(map(Path, fixed_exports))
        for i, dispatch in enumerate(dispatches):
            paths.extend(collect(dispatch, snap/str(i)))
        rows, missing = validate_plan(plan, paths, require_complete=False)
        status = health(rows)
        status.update(completed=len(rows), expected=len(plan), missing=len(missing),
                      exports=list(map(str, paths)),
                      episode_gpu_hours=sum(r['wall_time_s'] for r in rows)/3600)
        workers = [json.loads(p.read_text()) for p in paths]
        status['disk_free_bytes']={d.get('ssh_host',d['run']):d.get('local_free_bytes') for d in workers
                                   if 'local_free_bytes' in d}
        low_disk=[host for host,n in status['disk_free_bytes'].items() if n<5*1024**3]
        stopped = [d['run'] for d in workers if d.get('stop_requested') or
                   (not d.get('controller_alive', True) and not d['controller_complete']) or
                   (d['controller_complete'] and d['controller_complete']['stopped'])]
        if low_disk:
            stop(dispatches,status)
            status.update(action='LOW_DISK_DRAIN',low_disk=low_disk)
        elif status['nonfinite'] or status['runtime_breaches']:
            stop(dispatches, status)
            status['action'] = 'DRAIN_AND_INSPECT_FRESH_GROUP_RERUN'
        elif stopped:
            status.update(action='STOPPED_WORKER_REQUIRES_INSPECTION', stopped=stopped)
        elif not missing:
            # Wait for model release too; completion is not just all row files.
            status['action'] = ('COMPLETE' if all(d['controller_complete'] for d in workers)
                                else 'WAIT_WORKER_RELEASE')
        else:
            status['action'] = 'RUNNING'
        (snap/'status.json').write_text(json.dumps(status, indent=2))
        print(json.dumps({k:v for k,v in status.items() if k not in ('groups','exports')}), flush=True)
        if status['action'] not in ('RUNNING','WAIT_WORKER_RELEASE'):
            with (root/'terminal.json').open('x') as f:
                json.dump(status, f, indent=2)
            return status
        time.sleep(interval)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--dispatches', nargs='+', required=True)
    p.add_argument('--fixed-exports', nargs='*', default=[])
    p.add_argument('--output', required=True)
    p.add_argument('--interval', type=float, default=60)
    a = p.parse_args()
    watch(a.plan, a.dispatches, a.output, a.fixed_exports, a.interval)
