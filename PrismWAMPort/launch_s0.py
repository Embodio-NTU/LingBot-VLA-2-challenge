"""Cooperative GPU locks plus immediate occupancy check; never stops jobs."""
import csv, fcntl, json, os, subprocess, sys
from pathlib import Path

ROOT=Path(os.environ['SIM_ROOT']).resolve()
GPUS=os.environ['SIM_GPU_UUIDS'].split(',')
LOCK_ROOT=Path(os.environ['SIM_LOCK_ROOT']).resolve()
if len(set(GPUS))!=4 or not all(x.startswith('GPU-') for x in GPUS):
    raise ValueError('Explicitly assign exactly four distinct GPU UUIDs')
locks=[]
for uuid in GPUS:
    handle=open(LOCK_ROOT/(uuid+'.lock'),'a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    locks.append(handle)
rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
for uuid,mem,util in rows:
    # A completed CUDA job can leave a few MiB of driver accounting. Locks are
    # held above and every selected UUID must also have no compute process below.
    if uuid in GPUS and (int(mem)>8 or int(util)>0):
        raise RuntimeError(f'GPU occupied: {uuid}, {mem} MiB, {util}%')
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
if any(uuid in apps for uuid in GPUS):
    raise RuntimeError('A selected GPU has a compute process')
import time
(ROOT/'results'/f'launch_inventory_{time.time_ns()}.json').write_text(json.dumps({'gpus':rows,'selected':GPUS,'apps':apps,'max_idle_driver_mib':8,'all_four_cooperative_locks_held':True},indent=2))
env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(GPUS),PYTHONPATH=str(ROOT/'runtime-extra')+os.pathsep+str(ROOT/'PrismWAM/src'),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
script=sys.argv[1] if len(sys.argv)>1 else 's0_core.py'
if script not in ('s0_core.py','s0_extended.py','s0_integrated.py'):
    raise ValueError('Only bounded S0 scripts are allowed')
cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',str(ROOT/script)]
log_path=ROOT/'results'/(Path(script).stem+'.log')
if log_path.exists():
    import time
    log_path=log_path.with_name(log_path.stem+f'_{time.time_ns()}.log')
with open(log_path,'w') as log:
    result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
sys.exit(result.returncode)
