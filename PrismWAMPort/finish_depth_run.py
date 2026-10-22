"""Monitor one existing depth run, verify it, and check cache/trainer compatibility.

Never starts preprocessing or training. The optional model check makes zero
optimizer updates and requires its own idle GPU lock after the run releases.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def atomic_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2))
    os.replace(pending, path)


def main():
    p = argparse.ArgumentParser()
    for name in ('root','run','depth-root','release-manifest','out','lock-root','gpu','prefix-export'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args()
    root, run, depth, out = map(Path, (a.root,a.run,a.depth_root,a.out))
    out.mkdir(parents=True, exist_ok=False)
    launch = json.loads((run/'launch.json').read_text())
    while True:
        rows = [json.loads(f.read_text()) for f in run.glob('worker*.json')]
        elapsed = time.time()-launch['started_unix']
        views = sum(r['views'] for r in rows)
        completed = sum(r['completed'] for r in rows)
        reused = sum(r['skipped_verified'] for r in rows)
        # Receipt count includes only atomically published complete episodes.
        receipts = [json.loads(f.read_text()) for f in depth.glob('*/episode*.json')]
        cached_views = sum(r['views'] for r in receipts)
        progress = dict(timestamp_unix=time.time(), elapsed_s=elapsed, completed_new=completed,
            reused=reused, cached_episodes=len(receipts), cached_views=cached_views,
            views_per_s=views/elapsed, remaining_minutes=(1656861-cached_views)/(views/elapsed)/60 if views else None,
            worker_statuses=[r['status'] for r in rows])
        atomic_json(out/'progress.json', progress)
        print(json.dumps(progress), flush=True)
        if any(r['status']=='FAILED' for r in rows):
            raise RuntimeError('A worker failed; preserve outputs for explicit recovery')
        if (run/'summary.json').exists() and (run/'release.json').exists():
            assert json.loads((run/'summary.json').read_text())['status']=='COMPLETE'
            assert json.loads((run/'release.json').read_text())['locks_released']
            break
        try: os.kill(launch['supervisor_pid'], 0)
        except ProcessLookupError: raise RuntimeError('Supervisor exited without a complete release')
        time.sleep(30)
    here = Path(__file__).parent
    def execute(name, args, env=None):
        with open(out/(name+'.log'), 'x') as log:
            subprocess.run([sys.executable,str(here/(name+'.py')),*args], stdout=log,
                stderr=subprocess.STDOUT, env=env, check=True)
    execute('verify_depth_cache', ['--corpus',str(root/'data/official_clean'),'--depth-root',a.depth_root,
        '--release-manifest',a.release_manifest,'--out',str(out/'cache_verified.json')])
    execute('build_s1_manifest', ['--corpus',str(root/'data/official_clean'),'--depth-root',a.depth_root,
        '--release-manifest',a.release_manifest,'--approved-raw-recipe',str(depth/'recipe.json'),
        '--out',str(out/'s1_manifest.json')])
    lock = open(Path(a.lock_root)/(a.gpu+'.lock'), 'a')
    deadline = time.monotonic()+600
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            rows = list(csv.reader(subprocess.check_output(['nvidia-smi',
                '--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
            apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            if any(u.strip()==a.gpu and int(m)<=8 and int(v)==0 for u,m,v in rows) and a.gpu not in apps:
                break
            fcntl.flock(lock, fcntl.LOCK_UN)
        except BlockingIOError: pass
        if time.monotonic()>deadline: raise RuntimeError('No idle locked GPU for optional compatibility check')
        time.sleep(15)
    try:
        atomic_json(out/'compatibility_launch.json',dict(gpu_uuid=a.gpu,lock_held=True,started_unix=time.time()))
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
        execute('check_generated_cache', ['--root',a.root,'--depth-root',a.depth_root,
            '--out',str(out/'model_compatibility'),'--prefix-export',a.prefix_export], env)
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        atomic_json(out/'compatibility_release.json',dict(lock_released=True,selected_gpu_has_no_process=a.gpu not in apps))
    atomic_json(out/'summary.json',dict(status='PASS_CACHE_MANIFEST_MODEL_COMPATIBILITY',
        completed_unix=time.time(),full_S1_started=False,optimizer_updates=0))


if __name__ == '__main__': main()
