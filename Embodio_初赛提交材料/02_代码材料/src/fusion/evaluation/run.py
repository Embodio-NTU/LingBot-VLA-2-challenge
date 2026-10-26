#!/usr/bin/env python3
"""Standalone sequential fusion evaluation; one owned server and simulator."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')


def recorded_seeds(path, tasks, settings, target):
    selected = {(t, s): [] for t in tasks for s in settings}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = row['task'], row['setting']
            if key in selected:
                if row['checkpoint'] != 'fusion_port_v3_step500':
                    raise ValueError('Replay archive contains a different checkpoint')
                selected[key].append(int(row['seed']))
    for key, values in selected.items():
        if len(values) != target or len(set(values)) != target or min(values) < 0:
            raise ValueError('Incomplete/duplicate replay seed list: ' + repr(key))
        values.sort()
    return selected


def summarize(out, tasks, settings, target):
    results = {s: {} for s in settings}
    for s in settings:
        for task in tasks:
            group = out/'groups'/s/task
            completion = json.loads((group/'complete.json').read_text())
            if completion['valid'] != target or completion['runtime_errors']:
                raise ValueError('Incomplete or errored task/setting')
            rows = [json.loads(p.read_text()) for p in sorted(group.glob('[0-9]*.json'))]
            if len(rows) != target or len({r['seed'] for r in rows}) != target:
                raise ValueError('Missing/duplicate episode')
            if any(r['status'] != 'valid' or r['task'] != task or r['setting'] != s or
                   r['checkpoint'] != 'fusion_port_v3_step500' or
                   type(r['success']) is not int or r['success'] not in (0, 1) for r in rows):
                raise ValueError('Episode does not match the selected fusion cell')
            results[s][task] = dict(attempts=target, successes=sum(r['success'] for r in rows))
    return dict(schema_version=1, team_id='1385359', results=results)


def stop(process):
    if process is not None and process.poll() is None:
        # Only the session started by this invocation is signalled.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('runtime', 'checkpoint', 'model-python', 'sim-runtime', 'sim-root', 'output', 'cuda-home'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--gpu', default='0')
    p.add_argument('--port', type=int, default=29102)
    p.add_argument('--target', type=int, default=10)
    p.add_argument('--tasks', nargs='+')
    p.add_argument('--settings', nargs='+', choices=('clean', 'randomized'), default=['clean', 'randomized'])
    p.add_argument('--load-timeout', type=float, default=1800)
    p.add_argument('--episode-timeout', type=float, default=3600)
    p.add_argument('--seed-start', type=int, default=0)
    p.add_argument('--seed-end', type=int, default=100000)
    p.add_argument('--fresh-seeds', action='store_true', help='Use sequential candidate seeds instead of the archived 10/cell seed list')
    a = p.parse_args()
    all_tasks = [l.split()[1] for l in (CODE/'src/Training/data/train_clean.txt').read_text().splitlines() if l.strip()]
    tasks = a.tasks or all_tasks
    if (a.target < 1 or a.seed_start < 0 or a.seed_end <= a.seed_start or
        len(set(tasks)) != len(tasks) or not set(tasks) <= set(all_tasks) or
        len(set(a.settings)) != len(a.settings) or a.load_timeout <= 0 or a.episode_timeout <= 0):
        p.error('Invalid task list, settings, target, timeout or seed range')
    replay = None
    if a.target == 10 and not a.fresh_seeds:
        replay = recorded_seeds(CODE.parent/'04_复现与调优说明/evaluation_prism_fusion/episodes.csv',
                                tasks, a.settings, a.target)
    for key in ('runtime', 'checkpoint', 'model_python', 'sim_runtime', 'sim_root', 'cuda_home'):
        value = getattr(a, key).expanduser().resolve()
        if not value.exists():
            p.error('Missing resource: ' + key)
        setattr(a, key, value)
    a.output = a.output.expanduser().resolve()
    if a.output.is_relative_to(CODE.parent):
        p.error('Evaluation output must be outside the submission')
    if not (a.sim_runtime/'env/bin/python').is_file():
        p.error('Simulator installation must include env/bin/python')
    completion = json.loads((a.checkpoint.parent/'SINGLE_COMPLETE.json').read_text())
    if completion['step'] != 500 or completion['model'] != a.checkpoint.name:
        p.error('Expected the evaluated V3 step-500 single-trained-export format')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', a.port))  # fail before creating output if occupied
    a.output.mkdir(parents=True, exist_ok=False)
    config = dict(sim_root=str(a.sim_root), checkpoint_sha256=completion['sha256'],
                  episode_timeout_s=a.episode_timeout,
                  seed_protocol='archived_accepted_seeds' if replay is not None else 'sequential_candidates')
    write(a.output/'config.json', config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, CUDA_HOME=str(a.cuda_home),
               FUSION_RUNTIME=str(a.runtime), FUSION_SIM_RUNTIME=str(a.sim_runtime),
               FUSION_SIM_ROOT=str(a.sim_root), RTC_JOB=str(a.output),
               FUSION_CONFIG=str(a.output/'config.json'), PYTHONDONTWRITEBYTECODE='1',
               PYTHONNOUSERSITE='1', PRISMWAM_WEIGHTS_ROOT=str(a.runtime/'weights'),
               XDG_CACHE_HOME=str(a.output/'model-cache'), OMP_NUM_THREADS='4')
    server = worker = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Signal ' + str(signum))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    try:
        with (a.output/'server.log').open('x') as log:
            server = subprocess.Popen([str(a.model_python), '-B', '-u', str(HERE/'server.py'),
                '--runtime', str(a.runtime), '--checkpoint', str(a.checkpoint),
                '--output', str(a.output/'server'), '--port', str(a.port)],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic()+a.load_timeout
            while not (a.output/'server/ready.json').exists():
                if server.poll() is not None:
                    raise RuntimeError('Model service exited; inspect server.log')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Model load deadline exceeded')
                time.sleep(1)
            for setting in a.settings:
                for task in tasks:
                    if server.poll() is not None:
                        raise RuntimeError('Model service exited')
                    dest = a.output/'groups'/setting/task
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    cmd = ['bash', str(HERE/'sim_launch.sh'), str(HERE/'group.py'),
                           '--task', task, '--setting', setting, '--output', str(dest),
                           '--port', str(a.port), '--target', str(a.target),
                           '--seed-start', str(a.seed_start), '--seed-end', str(a.seed_end)]
                    if replay is not None:
                        seed_file = dest.with_suffix('.seeds.json')
                        write(seed_file, replay[task, setting])
                        cmd += ['--seed-file', str(seed_file)]
                    with dest.with_suffix('.log').open('x') as group_log:
                        worker = subprocess.Popen(cmd, env=env, stdout=group_log,
                            stderr=subprocess.STDOUT, start_new_session=True)
                        if worker.wait() != 0:
                            raise RuntimeError(f'{task}/{setting} failed; partial records preserved')
            result = summarize(a.output, tasks, a.settings, a.target)
            stats = {s: dict(attempts=sum(c['attempts'] for c in cells.values()),
                             successes=sum(c['successes'] for c in cells.values()))
                     for s, cells in result['results'].items()}
            write(a.output/'summary.json', dict(implementation='prism_fusion', target=a.target,
                  summary=stats, official_100_episode_budget_complete=(len(tasks)==50 and len(a.settings)==2 and a.target==100)))
            if set(tasks) == set(all_tasks) and set(a.settings) == {'clean', 'randomized'}:
                write(a.output/'results.json', result)
            print(json.dumps(stats))
    finally:
        stop(worker)
        stop(server)


if __name__ == '__main__':
    main()
