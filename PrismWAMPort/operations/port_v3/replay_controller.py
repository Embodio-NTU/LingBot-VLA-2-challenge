"""Three idle GPUs, restored checkpoint5, no optimizer updates, bounded lifetime."""
import argparse,fcntl,os,pathlib,signal,subprocess,sys,time,uuid
p=argparse.ArgumentParser()
for name in ('run','code','root','config','manifest','prefix-export','lock-root'):p.add_argument('--'+name,required=True)
a=p.parse_args();CODE=pathlib.Path(a.code);sys.path.insert(0,str(CODE));run=pathlib.Path(a.run)
from s1_supervisor import inventory,idle_devices,acquire_gpus,release,proc_identity,read_json,owned_processes,foreign_devices,request_stop,terminate_attempt,WorkerControl,event
from s1_elastic import CheckpointStore,atomic_json
store=CheckpointStore(run);lock=(run/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cp=store.latest()
if not cp or store.verify(cp)['step']!=5 or read_json(run/'run_policy.json')['purpose']!='validation':raise ValueError('Invalid acceptance resume target')
for old in run.glob('attempt_*/launch.json'):
 record=read_json(old)
 if owned_processes(record['token'],record['session']):raise ValueError('Existing owned workers are live')
stop=[]
for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda s,f:stop.append(s))
handles={};child=None;deadline=time.monotonic()+3600
while time.monotonic()<deadline and not stop:
 first=idle_devices(inventory());time.sleep(15)
 candidates=[u for u in first if u in idle_devices(inventory())]
 handles=acquire_gpus(a.lock_root,candidates,3)
 if len(handles)==3 and set(handles)<=set(idle_devices(inventory())):break
 release(handles);handles={};time.sleep(5)
if len(handles)!=3:raise TimeoutError('Three idle GPUs unavailable for bounded replay')
selected=list(handles);attempt=run/('attempt_'+uuid.uuid4().hex);attempt.mkdir();token=store.run_id+':'+uuid.uuid4().hex
record={'token':token,'gpus':selected,'time':time.time(),'purpose':'split-restored 4-to-3 replay, zero further optimizer updates'}
atomic_json(attempt/'launch.json',record);WorkerControl(attempt).phase('startup',5)
command=[sys.executable,'-m','torch.distributed.run','--standalone','--max-restarts=0','--nproc-per-node=3',str(pathlib.Path(__file__).with_name('resume_probe.py')),
 '--root',a.root,'--manifest',a.manifest,'--prefix-export',a.prefix_export,'--out',str(run),'--attempt',str(attempt),'--config',a.config,'--code',str(CODE),'--updates','5','--validate-every','100','--resume']
env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(selected),S1_ATTEMPT_TOKEN=token,CUBLAS_WORKSPACE_CONFIG=':4096:8',
 OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',TORCH_NCCL_ASYNC_ERROR_HANDLING='1',SPT_NOENV='1')
try:
 with (attempt/'train.log').open('x') as f:
  child=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=tuple(h.fileno() for h in handles.values()))
 record.update(pid=child.pid,session=child.pid,identity=proc_identity(child.pid),command=command)
 atomic_json(attempt/'launch.json',record);event(run,'launched',attempt=attempt.name,gpus=selected,resume=cp.name)
 while child.poll() is None:
  phase=read_json(attempt/'phase.json',{});failed=time.time()-phase.get('time',record['time'])>1200
  foreign=foreign_devices(inventory(),selected,token,child.pid)
  if foreign:
   time.sleep(.2);foreign=foreign_devices(inventory(),selected,token,child.pid)
  if foreign or stop or time.monotonic()>=deadline or failed:
   if request_stop(attempt,'acceptance-collision-stop-or-timeout',failed=failed):terminate_attempt(attempt,record);break
  time.sleep(2)
 child.wait(timeout=20)
 if owned_processes(token,child.pid):terminate_attempt(attempt,record)
 atomic_json(attempt/'exit.json',{'returncode':child.returncode,'purpose':'zero-update nonempty Adam replay'})
 event(run,'worker_exit',returncode=child.returncode)
 if child.returncode:raise RuntimeError('Resume replay failed')
 receipts=list(attempt.glob('resume_acceptance_rank*.json'))
 if len(receipts)!=3 or any(read_json(x)['status']!='PASS_NONEMPTY_ADAM_PORT_V3_RESUME' for x in receipts):raise ValueError('Missing resume receipts')
 if not read_json(attempt/'frozen_invariant.json')['equal']:raise ValueError('Frozen acceptance missing')
 if list(attempt.glob('updates_rank*.jsonl')) or store.verify(store.latest())['step']!=5:raise ValueError('Unexpected optimizer update')
except BaseException:
 if child is not None:
  while owned_processes(token,child.pid):
   phase=read_json(attempt/'phase.json',{});failed=child.poll() is not None or time.time()-phase.get('time',record['time'])>1200
   if request_stop(attempt,'acceptance-controller-exception',failed=failed):terminate_attempt(attempt,record);break
   time.sleep(2)
 raise
finally:release(handles)
