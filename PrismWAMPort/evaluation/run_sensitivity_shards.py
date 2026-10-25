"""Eight locked persistent GPU workers and strict raw-fixture sensitivity merge."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_action_sensitivity import (BASE, RUN, WEIGHTS, CODE_NAMES, atomic_json,
                                    digest, fixtures_from_manifest, checkpoint_identity)
from summarize_action_sensitivity import require, summarize


def merge(root, fixture_path, expected_identity=None):
    manifest = json.loads(fixture_path.read_text())
    expected = manifest['fixtures']
    reports = [json.loads((root / f'shard_{i:02d}/measurements.json').read_text()) for i in range(8)]
    first = reports[0]
    expected_identity = expected_identity or checkpoint_identity()
    require(all(first['identity'].get(k) == v for k, v in expected_identity.items()), 'Wrong checkpoint identity')
    merged = copy.deepcopy(first)
    merged.update(status='COMPLETE', fixtures=[], completed_forwards=0, shard_index=None,
                  fixture_indices=list(range(20)), shard_hardware=[], shard_load_seconds=[])
    seen = set()
    for i, report in enumerate(reports):
        require(report['status'] == 'SHARD_COMPLETE' and not report['policy_errors'] and
                not report['infrastructure_errors'], 'Failed/incomplete shard')
        require(report['shard_index'] == i and report['shard_count'] == 8 and
                report['fixture_indices'] == list(range(20))[i::8], 'Wrong shard assignment')
        for key in ('identity', 'protocol', 'layout', 'code_sha256', 'fixture_manifest_sha256',
                    'depth_mode', 'effective_gates'):
            require(report[key] == first[key], 'Shard mismatch: ' + key)
        require(report['fixture_manifest_sha256'] == digest(fixture_path), 'Wrong frozen fixtures')
        require(report['global_identity_cases_passed'] == 40, 'Global seam barrier did not pass')
        require(report['expert_attempts'] == 0 and report['policy_episodes'] == 0, 'Unexpected episodes')
        require(report['completed_forwards'] == 24 * len(expected[i::8]), 'Missing shard forwards')
        require(len(report['fixtures']) == len(expected[i::8]), 'Missing shard fixtures')
        for row, item in zip(report['fixtures'], expected[i::8]):
            require(row['id'] == item['id'] and row['input_sha256'] == item['sha256'], 'Wrong fixture identity')
            require(row['id'] not in seen, 'Duplicate fixture')
            seen.add(row['id'])
            row = copy.deepcopy(row)
            records = row['baseline'] + [r for values in row['conditions'].values() for r in values]
            for record in records:
                path = Path(record['path'])
                require(not path.is_absolute() and len(path.parts) == 1, 'Unsafe shard array path')
                record['path'] = str(Path(f'shard_{i:02d}') / path)
            merged['fixtures'].append(row)
        merged['completed_forwards'] += report['completed_forwards']
        merged['shard_hardware'].append(report['hardware'])
        merged['shard_load_seconds'].append(report['load_seconds'])
    require(len(seen) == 20 and merged['completed_forwards'] == 480, 'Incomplete global coverage')
    require(len({h['gpu_uuid'] for h in merged['shard_hardware']}) == 8, 'Repeated GPU ownership')
    lookup = {f['id']: f for f in merged['fixtures']}
    merged['fixtures'] = [lookup[item['id']] for item in expected]
    merged.pop('hardware', None)
    merged.pop('load_seconds', None)
    merged.pop('total_seconds', None)
    result = summarize(merged, root.resolve())
    # No averaging of shard summaries: all metrics are recomputed from arrays.
    atomic_json(root / 'measurements.json', merged)
    atomic_json(root / 'summary.json', result)
    atomic_json(root / 'COMPLETE.json', dict(status='PASS_STRICT_MERGE', fixtures=20,
                forwards=480, identity_cases=40, summary_sha256=digest(root / 'summary.json'),
                measurements_sha256=digest(root / 'measurements.json')))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identity-json', type=Path)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--frozen-base', type=Path, required=True)
    parser.add_argument('--code-manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu-uuids', nargs=8, required=True)
    args = parser.parse_args()
    expected_identity = checkpoint_identity(args.identity_json)
    fixtures_from_manifest(args.fixtures)  # CPU preflight before any reservation.
    code = json.loads(args.code_manifest.read_text())
    require(code['files'] == {n: digest(Path(__file__).with_name(n)) for n in CODE_NAMES}, 'Unverified worker/coordinator code')
    require(len(set(args.gpu_uuids)) == 8 and all(x.startswith('GPU-') for x in args.gpu_uuids), 'Eight unique GPU UUIDs required')
    args.out.mkdir(parents=True, exist_ok=False)
    locks, children, logs = [], [], []
    status = dict(status='STARTING', pid=os.getpid(), gpu_uuids=args.gpu_uuids,
                  commit=code['commit'], started_unix=time.time())
    def stop_signal(signum, frame):
        raise KeyboardInterrupt('Coordinator stop requested')
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    try:
        for uuid in args.gpu_uuids:
            lock = open(Path('/data/jiarui/experiments') / (uuid + '.lock'), 'a+')
            locks.append(lock)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
        require(not any(line.split(',')[0].strip() in args.gpu_uuids for line in active.splitlines()),
                'A handed-off GPU is newly occupied; no foreign process will be stopped')
        status['status'] = 'ALL_EIGHT_LOCKS_HELD'
        atomic_json(args.out / 'coordinator.json', status)
        print(json.dumps(status), flush=True)
        for i, (uuid, lock) in enumerate(zip(args.gpu_uuids, locks)):
            output = args.out / f'shard_{i:02d}'
            log = (args.out / f'shard_{i:02d}.log').open('x')
            logs.append(log)
            command = [sys.executable, '-u', str(Path(__file__).with_name('run_action_sensitivity.py')),
                '--fixtures', str(args.fixtures), '--checkpoint', str(args.checkpoint),
                '--frozen-base', str(args.frozen_base), '--code-manifest', str(args.code_manifest),
                '--out', str(output), '--gpu-uuid', uuid, '--lock-fd', str(lock.fileno()),
                '--shard-index', str(i), '--shard-count', '8', '--barrier-root', str(args.out),
                '--action-columns', '0', '1', '2', '3', '4', '5', '7', '8', '9', '10', '11', '12',
                '--count-threshold', 'per_fixture_jitter']
            if args.identity_json:
                command += ['--identity-json', str(args.identity_json)]
            child = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid),
                stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            children.append(child)
        status.update(status='EIGHT_SHARDS_RUNNING', child_pids=[p.pid for p in children])
        atomic_json(args.out / 'coordinator.json', status)
        print(json.dumps(status), flush=True)
        while any(child.poll() is None for child in children):
            require(not any(child.poll() not in (None, 0) for child in children), 'A shard failed; stop remaining owned workers without retry')
            time.sleep(1)
        require(all(child.returncode == 0 for child in children), 'A shard failed')
        merge(args.out, args.fixtures, expected_identity)
        status['status'] = 'COMPLETE'
    except BaseException as error:
        status.update(status='FAILED_NO_RETRY', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        # Kill only children created by this coordinator; keep every lock until
        # all GPU children have exited, even on a partial startup or failure.
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for log in logs:
            log.close()
        status.update(child_exit_codes=[c.returncode for c in children], ended_unix=time.time(),
                      all_children_exited=all(c.poll() is not None for c in children))
        for lock in reversed(locks):
            lock.close()
        status['locks_released'] = True
        atomic_json(args.out / 'coordinator.json', status)
        print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
