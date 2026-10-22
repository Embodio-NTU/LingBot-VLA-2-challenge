"""Only bounded four-GPU engineering acceptance, with cooperative locks."""
import csv,fcntl,json,os,subprocess,sys,time
from pathlib import Path
root=Path(os.environ['SIM_ROOT']);uuids=os.environ['SIM_GPU_UUIDS'].split(',');lock_root=Path(os.environ['SIM_LOCK_ROOT'])
if len(set(uuids))!=4:raise ValueError('Exactly four GPUs required')
handles=[]
for uuid in uuids:
    handle=open(lock_root/(uuid+'.lock'),'a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(handle)
rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
for uuid,mem,util in rows:
    if uuid.strip() in uuids and (int(mem)>8 or int(util)>0):raise RuntimeError('Assigned GPU is busy')
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
if any(uuid in apps for uuid in uuids):raise RuntimeError('Assigned GPU has compute process')
out=Path(os.environ['SIM_PILOT_OUT']);inventory=out.with_name(out.name+'_launch.json')
inventory.write_text(json.dumps({'selected':uuids,'inventory':rows,'apps':apps,'all_locks_held':True},indent=2))
env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(uuids),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',str(Path(__file__).with_name('s1_train.py')),
     '--root',str(root),'--manifest',os.environ['SIM_PILOT_MANIFEST'],'--prefix-export',os.environ['SIM_PREFIX_EXPORT'],
     '--out',str(out),'--mode','pilot','--updates','3']
result=subprocess.run(cmd,env=env)
for h in handles:fcntl.flock(h,fcntl.LOCK_UN);h.close()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
out.with_name(out.name+'_release.json').write_text(json.dumps({'selected':uuids,'returncode':result.returncode,
    'locks_released':True,'selected_processes_absent':not any(uuid in apps for uuid in uuids)},indent=2))
sys.exit(result.returncode)
