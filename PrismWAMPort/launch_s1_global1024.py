"""Only the bounded four-GPU, three-update global1024 diagnostic."""
import argparse,csv,fcntl,json,os,subprocess,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','prefix-export','out','lock-root'):p.add_argument('--'+name,required=True)
    p.add_argument('--gpus',nargs=4,required=True)
    p.add_argument('--microbatch',type=int,choices=(4,8,16),required=True)
    p.add_argument('--cpu-prefetch',action='store_true');a=p.parse_args()
    if len(set(a.gpus))!=4:raise ValueError('Exactly four distinct GPUs required')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);handles=[]
    try:
        for gpu in a.gpus:
            handle=open(Path(a.lock_root)/(gpu+'.lock'),'a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(handle)
        rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
        for gpu in a.gpus:
            if not any(u.strip()==gpu and int(m)<=8 and int(v)==0 for u,m,v in rows):raise RuntimeError('Assigned GPU is occupied or unavailable')
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if any(gpu in apps for gpu in a.gpus):raise RuntimeError('Assigned GPU has a compute process')
        full=json.loads(Path(a.manifest).read_text());groups={}
        for record in full['episodes']:
            if record['split']=='train':groups.setdefault(record['task'],[]).append(record)
        if len(groups)!=50 or any(len(group)!=45 for group in groups.values()):raise ValueError('Require the full approved45/5 training manifest')
        for rank in range(4):
            records=[dict(records[rank]) for _,records in sorted(groups.items())]
            manifest=dict(full,episodes=records,development_split='bounded disjoint train episode/task/rank for throughput, not production training')
            (out/f'manifest_rank{rank}.json').write_text(json.dumps(manifest,indent=2))
        (out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),gpus=a.gpus,inventory=rows,lock_held=True,started_unix=time.time(),global_batch=1024,microbatch=a.microbatch,accumulation=256//a.microbatch,updates=3),indent=2))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(a.gpus),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
        result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',str(Path(__file__).with_name('benchmark_s1_global1024.py')),'--root',a.root,'--out',str(out),'--prefix-export',a.prefix_export,'--microbatch',str(a.microbatch)]+(['--cpu-prefetch'] if a.cpu_prefetch else []),env=env)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        (out/'completion.json').write_text(json.dumps(dict(returncode=result.returncode,selected_gpu_processes_absent=not any(gpu in apps for gpu in a.gpus)),indent=2))
        if result.returncode:raise RuntimeError('Bounded benchmark failed; preserve rank logs')
    finally:
        for handle in handles:fcntl.flock(handle,fcntl.LOCK_UN);handle.close()
        (out/'release.json').write_text(json.dumps(dict(lock_handles_released=len(handles),ended_unix=time.time()),indent=2))


if __name__=='__main__':main()
