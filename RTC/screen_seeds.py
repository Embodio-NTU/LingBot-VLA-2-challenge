"""Extend r004 deterministically, publish immutable shared v1 with provenance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import time

TASKS = ['click_bell', 'click_alarmclock', 'lift_pot', 'move_can_pot',
         'place_can_basket', 'hanging_mug', 'press_stapler', 'stamp_seal']
BASE_HASH = 'e94062541d6253dacfa96d9181f1de406d198979f7c71b25777ba2af679a1468'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')

def main(a):
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=False)
    base = Path(a.base)
    assert sha(base) == a.base_hash
    m = json.loads(base.read_text())
    oldcases = Path(a.old_cases)
    seeds = copy.deepcopy(m['seeds'])
    provenance = {}
    pool = queue.Queue()
    for gpu in a.gpus:
        pool.put(gpu)
    def extend(setting, task):
        gpu = pool.get()
        try:
            chosen = list(seeds[setting][task])
            for seed in range(max(chosen) + 1, 400):
                if len(chosen) == a.target_count:
                    break
                j = run / 'screening' / setting / task / f'{seed:03d}'
                j.mkdir(parents=True)
                output = j / 'result.json'
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                           RTC_RUN=str(run), RTC_JOB=str(j),
                           PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='42')
                # Activate the existing simulator without changing it. All newly
                # generated caches go to this run's own directory.
                cmd = ['bash', str(Path(a.episode_shell)), str(j), str(gpu), task, setting, str(seed)]
                with (j / 'episode.log').open('x') as log:
                    p = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=1200)
                if p.returncode or not output.exists():
                    raise RuntimeError(f'Screen infrastructure failure: {j} exit={p.returncode}')
                r = json.loads(output.read_text())
                if r['status'] == 'valid':
                    chosen.append(seed)
                print('SCREEN', gpu, setting, task, seed, r['status'], len(chosen), flush=True)
            if len(chosen) != a.target_count:
                raise RuntimeError(f'Insufficient seeds within frozen cap: {setting}/{task}')
            seeds[setting][task] = chosen
            write(run / 'selected' / setting / (task + '.json'), chosen)
        finally:
            pool.put(gpu)
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as executor:
        futures = [executor.submit(extend, setting, task)
                   for setting in ['clean', 'randomized'] for task in a.tasks]
        for f in futures:
            f.result()
    shared = Path(a.publish)
    shared.mkdir(parents=True, exist_ok=False)
    for setting, tasks in seeds.items():
        for task, raw in tasks.items():
            original = m['seeds'][setting][task]
            assert raw[:len(original)] == original
            for seed in raw:
                src = oldcases / setting / task / f'{seed:03d}.json'
                if seed not in original:
                    src = run / 'screening' / setting / task / f'{seed:03d}' / 'result.json'
                r = json.loads(src.read_text())
                assert r['status'] == 'valid'
                dst = shared / 'cases' / setting / task / f'{seed:03d}.json'
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                provenance[f'{setting}/{task}/{seed}'] = dict(source=str(src), sha256=sha(src),
                    original_r004=seed in original[:10], base_version=seed in original,
                    initial_scene_sha256=hashlib.sha256(json.dumps(r['initial_scene'], sort_keys=True).encode()).hexdigest(),
                    instruction=r['instruction'])
    write(shared / 'valid_seeds.json', dict(revision=a.revision, seeds=seeds,
          original_sha256=BASE_HASH, base_sha256=a.base_hash, seed_cap=400,
          extended_tasks=a.tasks, target_count=a.target_count,
          selection='Preserve complete base prefix; append ascending valid raw seeds; official expert criterion'))
    write(shared / 'provenance.json', dict(created_utc=time.strftime('%FT%TZ', time.gmtime()),
          base=str(base), base_sha256=a.base_hash, original_sha256=BASE_HASH, cases=provenance,
          screening_script_sha256=sha(__file__), episode_script_sha256=sha(Path(__file__).with_name('seed_episode.py'))))
    files = sorted(p for p in shared.rglob('*') if p.is_file())
    with (shared / 'SHA256SUMS').open('x') as f:
        for p in files:
            f.write(f'{sha(p)}  {p.relative_to(shared)}\n')
    for p in shared.rglob('*'):
        if p.is_file():
            p.chmod(0o444)
    # Append only; never rewrite the other route's reservations.
    Path(a.coord).parent.mkdir(parents=True, exist_ok=True)
    coord_line = (f'\nRTC {a.revision} published: `{shared}`; '
                  f'manifest SHA256 `{sha(shared / "valid_seeds.json")}`.\n')
    try:
        with Path(a.coord).open('a') as f:
            f.write(coord_line)
        coord_status = 'appended'
    except PermissionError as exc:
        # The coordination directory may be owned by the scheduler account.
        # Never alter its ownership; preserve a local audit record instead.
        coord_status = f'permission_denied: {exc}'
        write(run / 'coord_append_failed.json', dict(path=str(a.coord), line=coord_line,
                                                       error=repr(exc)))
        print('COORD_APPEND_FAILED', coord_status, flush=True)
    write(run / 'published.json', dict(path=str(shared),
                                       manifest_sha256=sha(shared / 'valid_seeds.json'),
                                       coord_status=coord_status))
    print('PUBLISHED', shared, coord_status, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['run', 'base', 'old-cases', 'publish', 'episode-shell', 'coord']:
        p.add_argument('--' + k, required=True)
    p.add_argument('--gpus', type=int, nargs='+', required=True)
    p.add_argument('--tasks', nargs='+', default=TASKS)
    p.add_argument('--target-count', type=int, default=20)
    p.add_argument('--base-hash', default=BASE_HASH)
    p.add_argument('--revision', default='shared_seeds_v1')
    main(p.parse_args())
