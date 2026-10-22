"""Explicit full-S1 launcher with idle GPU locks; never invoked by preprocessing."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    for key in ('root','manifest','prefix-export','out','lock-root'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--gpus', nargs=4, required=True)
    p.add_argument('--config',default=str(Path(__file__).with_name('s1_config.json')))
    p.add_argument('--updates',type=int,required=True)
    p.add_argument('--validate-every',type=int,default=100)
    p.add_argument('--resume')
    a = p.parse_args()
    if len(set(a.gpus)) != 4: raise ValueError('Four distinct GPU UUIDs required')
    config = json.loads(Path(a.config).read_text())
    if config.get('microbatch',1) not in (1,4,8) or 4*config.get('microbatch',1)*config['accumulation'] not in (64,1024):
        raise ValueError('Require validated microbatch and explicit global64 or1024')
    if not 1 <= a.updates <= config['total_updates']: raise ValueError('Explicit valid stopping update required')
    records = json.loads(Path(a.manifest).read_text())['episodes']
    counts, identities = {}, set()
    for row in records:
        identity = row['task'], row['episode']
        if identity in identities: raise ValueError('Repeated/overlapping episode in development manifest')
        identities.add(identity)
        split = counts.setdefault(row['task'],{'train':0,'val':0})
        split[row['split']] += 1
    if len(counts)!=50 or any(v!={'train':45,'val':5} for v in counts.values()):
        raise ValueError('This launcher requires the full50-task2250/250 development split')
    out = Path(a.out)
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    # Thirty full four-rank FP32 master/Adam checkpoints are about43GB.
    if shutil.disk_usage(out.parent).free < 60*1024**3: raise RuntimeError('Need60GiB available for retained checkpoint/log budget')
    locks = []
    try:
        for uuid in a.gpus:
            lock = open(Path(a.lock_root)/(uuid+'.lock'),'a')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
        rows = list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'],text=True).splitlines()))
        apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if not all(any(u.strip()==gpu and int(m)<=8 and int(v)==0 for u,m,v in rows) and gpu not in apps for gpu in a.gpus):
            raise RuntimeError('A selected GPU is busy or missing')
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(a.gpus),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
        command = [sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',
            str(Path(__file__).with_name('s1_train.py')),'--mode','train','--root',a.root,'--manifest',a.manifest,
            '--prefix-export',a.prefix_export,'--out',a.out,'--config',a.config,'--updates',str(a.updates),
            '--validate-every',str(a.validate_every)]
        if a.resume: command += ['--resume',a.resume]
        with open(out.with_name(out.name+'_launch.json'),'x') as f:
            json.dump(dict(started_unix=time.time(),gpus=a.gpus,all_locks_held=True,command=command,inventory=rows),f,indent=2)
        result = subprocess.run(command,env=env)
    finally:
        for lock in locks: fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    with open(out.with_name(out.name+'_release.json'),'x') as f:
        json.dump(dict(returncode=result.returncode,locks_released=True,completed_unix=time.time()),f,indent=2)
    sys.exit(result.returncode)


if __name__ == '__main__': main()
