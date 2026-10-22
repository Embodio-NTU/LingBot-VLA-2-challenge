"""Bounded production-path acceptance: update, checkpoint, update, replay."""
import argparse, csv, fcntl, json, os, subprocess, sys, time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','prefix-export','out','lock-root','config'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--gpus',nargs=4,required=True)
    a=p.parse_args()
    config=json.loads(Path(a.config).read_text())
    if len(set(a.gpus))!=4 or config.get('microbatch',1) not in (1,4,8) or 4*config.get('microbatch',1)*config['accumulation'] not in (64,1024):
        raise ValueError('Pilot requires four GPUs and explicit global64 or1024')
    out=Path(a.out)
    if out.exists():raise FileExistsError(out)
    handles=[];returncode=None
    try:
        for gpu in a.gpus:
            handle=open(Path(a.lock_root)/(gpu+'.lock'),'a')
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(handle)
        rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if not all(any(u.strip()==gpu and int(m)<=8 and int(v)==0 for u,m,v in rows) and gpu not in apps for gpu in a.gpus):
            raise RuntimeError('Selected GPU occupied')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(a.gpus),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
        command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',
            str(Path(__file__).with_name('s1_train.py')),'--mode','pilot','--updates','3']
        for name in ('root','manifest','prefix-export','out','config'):
            command += ['--'+name,getattr(a,name.replace('-','_'))]
        with open(out.with_name(out.name+'_launch.json'),'x') as f:
            json.dump(dict(pid=os.getpid(),gpus=a.gpus,config=config,started_unix=time.time(),command=command,lock_held=True),f,indent=2)
        returncode=subprocess.run(command,env=env).returncode
    finally:
        for handle in handles:fcntl.flock(handle,fcntl.LOCK_UN);handle.close()
        with open(out.with_name(out.name+'_release.json'),'x') as f:
            json.dump(dict(returncode=returncode,lock_handles_released=len(handles),ended_unix=time.time()),f,indent=2)
    sys.exit(returncode)


if __name__=='__main__':main()
