"""Observe only this route's GPU processes; never control another process.

The persistent model server covers gaps between evaluation episodes. Sampling
provides an exit interval, not an exact exit time. Active processes first seen
late are backdated to their /proc start time; finished earlier work is unknown.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def process(pid, root, boot, ticks):
    folder = Path('/proc') / str(pid)
    try:
        if folder.stat().st_uid != os.getuid():
            return None
        command = folder.joinpath('cmdline').read_bytes().replace(b'\0', b' ').decode()
        if root not in command:
            return None
        fields = folder.joinpath('stat').read_text().rsplit(')', 1)[1].split()
        started = boot + int(fields[19]) / ticks
    except (FileNotFoundError, ProcessLookupError):
        return None
    kind = ('training' if '/stage_b/' in command or '/stage_b_' in command or '_train8000to8050/' in command else
            'evaluation' if '/evaluation/' in command or '/motion_smoke_' in command else 'other_route_work')
    return dict(pid=pid, started_epoch=started, kind=kind)


def main(a):
    if socket.gethostname() != a.hostname:
        raise ValueError('Unexpected node identity')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    boot = next(int(s.split()[1]) for s in Path('/proc/stat').read_text().splitlines()
                if s.startswith('btime '))
    ticks = os.sysconf('SC_CLK_TCK')
    active = {}
    sequence = 0
    while True:
        now = time.time()
        query = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
            text=True, timeout=15)
        observed = {}
        for line in query.splitlines():
            uuid, pid = (s.strip() for s in line.split(','))
            p = process(int(pid), str(Path(a.root).resolve()), boot, ticks)
            if p is None:
                continue
            key = f'{uuid}:{pid}:{p["started_epoch"]}'
            observed[key] = dict(p, gpu_uuid=uuid, last_seen_epoch=now)
        events = []
        for key, p in observed.items():
            if key not in active:
                events.append(dict(event='first_seen', key=key, **p))
        for key, p in active.items():
            if key not in observed:
                events.append(dict(event='exit_interval', key=key, **p,
                                   exit_after_epoch=p['last_seen_epoch'], exit_by_epoch=now))
        with (out / 'events.jsonl').open('a') as f:
            for event in events:
                f.write(json.dumps(dict(observed_epoch=now, **event)) + '\n')
        active = observed
        sequence += 1
        status = dict(hostname=a.hostname, uid=os.getuid(), root=a.root,
                      time_utc=datetime.fromtimestamp(now, timezone.utc).isoformat(),
                      sequence=sequence, active=active, sampling_seconds=a.interval,
                      limitation='Earlier finished work and sub-interval transient processes are not observed')
        temp = out / 'status.tmp'
        temp.write_text(json.dumps(status, indent=2) + '\n')
        temp.replace(out / 'status.json')
        if a.once:
            return
        if a.stop_file and Path(a.stop_file).exists() and not active:
            return
        time.sleep(a.interval)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('root', 'output', 'hostname'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--interval', type=float, default=30)
    p.add_argument('--once', action='store_true')
    p.add_argument('--stop-file')
    args = p.parse_args()
    if not 1 <= args.interval <= 60:
        raise ValueError('Require a sampling interval between 1 and 60 seconds')
    main(args)
