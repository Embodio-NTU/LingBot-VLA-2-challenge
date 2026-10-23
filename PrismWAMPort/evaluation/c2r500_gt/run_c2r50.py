"""Resumable predeclared C2R evaluation. Explicit checkpoint and deadline required.

No allocation, authentication or automatic checkpoint substitution. A process
lock prevents duplicate controllers; completed policy outcomes are immutable.
"""
import argparse,datetime,fcntl,hashlib,json,os,signal,subprocess,time,traceback,tarfile
from pathlib import Path
from reviewed_resume import attempt_sha256, reviewed

def atomic(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def classify(e,code,stage,timed_out=False):
 if timed_out:return 'runtime_error' # A timeout alone does not prove a simulator failure.
 if code==0 and e.get('status')=='EPISODE_COMPLETE':return 'valid'
 if 'Bounded expert precheck found no feasible episode' in e.get('error','') and e.get('actions_executed',0)==0:return 'simulator_rejection'
 if e.get('actions_executed',0)>0 or e.get('causal_review_required'):return 'runtime_error'
 simstages={'simulator_setup','expert_precheck'}
 if e.get('status')=='FAILED' and e.get('failure_stage') in simstages:return 'simulator_rejection'
 if code in (-11,-6) and stage in simstages:return 'simulator_rejection'
 return 'runtime_error'
def stop(proc):
 if proc is not None and proc.poll() is None:
  os.killpg(proc.pid,signal.SIGTERM)
  try:proc.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--expected-step',type=int,required=True);p.add_argument('--deadline-utc',default=None);p.add_argument('--durable-dir',type=Path,required=True);a=p.parse_args()
 r=a.root.resolve();out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
 lock=(out/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 plan=json.loads(a.selection.read_text());assert plan['checkpoint_step']==a.expected_step;assert plan['configuration']=='demo_randomized' and plan.get('total_global_episodes',500)==500
 assert len(plan['episodes'])==10*len(plan['tasks'])
 assert len({(e['task'],e['task_episode']) for e in plan['episodes']})==len(plan['episodes'])
 deadline=datetime.datetime.fromisoformat(a.deadline_utc) if a.deadline_utc else None
 if deadline is not None:assert deadline.tzinfo
 def remaining():return (deadline-datetime.datetime.now(datetime.timezone.utc)).total_seconds() if deadline else float('inf')
 assert remaining()>0
 a.durable_dir.mkdir(parents=True,exist_ok=True)
 planhash=hashlib.sha256(a.selection.read_bytes()).hexdigest();snap=json.loads((r/'snapshot500/provenance.json').read_text());assert snap['optimizer_step']==a.expected_step
 snapshotsha=hashlib.sha256((r/'snapshot500/adapter_model.pt').read_bytes()).hexdigest()
 statepath=out/'summary.json'
 if statepath.exists():
  state=json.loads(statepath.read_text());assert state.get('depth_source')=='simulator_ground_truth';assert state['selection_sha256']==planhash and state['adapter_sha256']==snapshotsha
  assert not state.get('active'), 'Interrupted active trial needs receipt reconciliation before resume'
  reviewpath=out/'causal_review_resolutions.json'
  reviews=json.loads(reviewpath.read_text()) if reviewpath.exists() else {}
  assert all(e['classification']!='runtime_error' or reviewed(e,reviews) for e in state['attempts']), 'Resolve recorded policy/ambiguous errors before resume'
  for review in reviews.values():assert review['fixed_runner_sha256']==hashlib.sha256((r/'run_robotwin_c2r.py').read_bytes()).hexdigest()
  state['runtime_error_reviews']=reviews
 else:state={'depth_source':'simulator_ground_truth','status':'PREPARED','selection_sha256':planhash,'adapter_sha256':snapshotsha,'checkpoint_step':a.expected_step,'requested_episodes':len(plan['episodes']),'shard_id':plan.get('shard_id'),'global_selection_sha256':plan.get('global_selection_sha256'),'attempts':[],'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};(out/'selection.json').write_bytes(a.selection.read_bytes())
 def save():
  valid=[e for e in state['attempts'] if e['classification']=='valid'];assert len({(e['task'],e['task_episode']) for e in valid})==len(valid)
  state.update(completed_valid=len(valid),successes=sum(e['success'] for e in valid),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),deadline_utc=a.deadline_utc)
  state['per_task']={task:{'completed_valid':sum(e['task']==task for e in valid),'successes':sum(e['task']==task and e['success'] for e in valid),'requested':10} for task in plan['tasks']};atomic(statepath,state)
 def preserve(taskdir):
  # Small task-only archives, never model weights/credentials. Writes are atomic
  # in the local export directory; append6 verifies a private Drive backup.
  target=a.durable_dir/(taskdir.name+'.tar.gz');tmp=target.with_suffix('.pending')
  with tarfile.open(tmp,'w:gz') as t:t.add(taskdir,arcname=taskdir.name);t.add(statepath,arcname='summary.json');t.add(out/'selection.json',arcname='selection.json')
  with tmp.open('rb') as f:os.fsync(f.fileno())
  sha=hashlib.sha256(tmp.read_bytes()).hexdigest();tmp.replace(target)
  atomic(a.durable_dir/(taskdir.name+'.sha256.json'),{'bytes':target.stat().st_size,'sha256':sha,'local_write_complete':True,'server_commit_verification':'external owner pending'})
 env=os.environ.copy();env.update(PYTHONPATH=f'{r}/runtime-extra:{r}/PrismWAMPort:{r}/PrismWAM/src:{r}',PRISMWAM_WEIGHTS_ROOT=str(r/'weights'),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
 policy=monitor=episode=None;taskdir=None;handles=[]
 def logfile(path):f=path.open('w');handles.append(f);return f
 try:
  state['status']='RUNNING';save()
  for task in plan['tasks']:
   specs=[x for x in plan['episodes'] if x['task']==task];done={e['task_episode'] for e in state['attempts'] if e['task']==task and e['classification']=='valid'}
   if len(done)==10:continue
   if remaining()<1950:state['status']='PAUSED_DEADLINE';save();break
   taskdir=out/task;taskdir.mkdir(exist_ok=True);runid=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');session=taskdir/('policy_'+runid)
   monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,utilization.gpu','--format=csv','-l','1'],stdout=logfile(taskdir/('gpu_'+runid+'.csv')),stderr=subprocess.STDOUT,start_new_session=True)
   policylog=taskdir/('policy_'+runid+'.log')
   policy=subprocess.Popen([str(r/'env/bin/python'),str(r/'serve_s1_eval.py'),'--root',str(r),'--out',str(session),'--expected-step',str(a.expected_step),'--max-chunks','100000','--max-episodes','1000'],env=env,stdout=logfile(policylog),stderr=subprocess.STDOUT,start_new_session=True)
   start=time.monotonic()
   while 'POLICY_READY' not in policylog.read_text():
    if policy.poll() is not None:raise RuntimeError('Policy load failed')
    if time.monotonic()-start>360:raise TimeoutError('Policy load exceeded six minutes')
    time.sleep(1)
   consecutive=0
   for spec in specs:
    if spec['task_episode'] in done:continue
    prior=[e for e in state['attempts'] if e['task']==task and e['task_episode']==spec['task_episode']]
    replacement=max((e['replacement_index'] for e in prior if e['classification']=='simulator_rejection'),default=-1)+1
    while replacement<plan['max_seeds_per_slot']:
     if remaining()<1860:state['status']='PAUSED_DEADLINE';save();break
     if policy.poll() is not None:raise RuntimeError('Policy server exited')
     seed=spec['seed_base']+replacement;trial=taskdir/f"slot{spec['task_episode']:02d}_seed{seed}_attempt{len(state['attempts']):04d}"
     cmd=[str(r/'sim-env/bin/python'),str(r/'run_robotwin_c2r.py'),'--robotwin',str(r/'robotwin'),'--out',str(trial),'--task',task,'--config','demo_randomized','--seed',str(seed),'--max-expert-attempts','1']
     state['active']={'task':task,'slot':spec['task_episode'],'seed':seed,'receipt':str(trial/'rollout.json')};save()
     episode=subprocess.Popen(cmd,env=env,stdout=logfile(trial.with_suffix('.log')),stderr=subprocess.STDOUT,start_new_session=True);timeout=False
     try:code=episode.wait(timeout=min(1800,remaining()-30))
     except subprocess.TimeoutExpired:timeout=True;stop(episode);code=episode.returncode
     e=json.loads((trial/'rollout.json').read_text()) if (trial/'rollout.json').exists() else {'status':'NO_RECEIPT'}
     stage=json.loads((trial/'stage.json').read_text()).get('stage') if (trial/'stage.json').exists() else None
     classification=classify(e,code,stage,timeout)
     row={k:v for k,v in e.items() if k!='chunks'};row.update(task=task,task_episode=spec['task_episode'],replacement_index=replacement,seed=seed,classification=classification,exit_code=code,timed_out=timeout,receipt=str(trial/'rollout.json'),policy_session=str(session))
     for previous in prior:
      if previous['classification']=='runtime_error' and previous['seed']==seed and reviewed(previous,state.get('runtime_error_reviews',{})):
       row['same_seed_recovery_of_sha256']=attempt_sha256(previous)
     state['attempts'].append(row);state.pop('active',None);save();preserve(taskdir)
     print(json.dumps({'task':task,'slot':spec['task_episode'],'seed':seed,'classification':classification,'success':e.get('success'),'completed':state['completed_valid'],'per_task':state['per_task'][task]}),flush=True)
     if classification=='valid':consecutive=0;break
     if classification=='runtime_error':raise RuntimeError('Non-simulator or ambiguous failure: '+str(trial))
     replacement+=1
     ordinary_infeasible='Bounded expert precheck found no feasible episode' in e.get('error','')
     consecutive=0 if ordinary_infeasible else consecutive+1
     if consecutive>=plan['max_consecutive_simulator_errors']:raise RuntimeError('Repeated simulator failures require diagnosis; raw attempts retained')
    else:raise RuntimeError('Seed bound exhausted')
    if state['status']=='PAUSED_DEADLINE':break
   stop(policy);stop(monitor);policy=monitor=None;preserve(taskdir)
   if state['status']=='PAUSED_DEADLINE':break
  if state['completed_valid']==len(plan['episodes']):state['status']='COMPLETE'
 except BaseException as error:state.update(status='BLOCKED',error=repr(error),traceback=traceback.format_exc());raise
 finally:
  stop(episode);stop(policy);stop(monitor);state['stopped_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
  if taskdir is not None:preserve(taskdir)
  for f in handles:f.close()
if __name__=='__main__':main()
