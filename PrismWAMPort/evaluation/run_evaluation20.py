"""One preselected task, exactly 20 recorded episode slots; persistent policy."""
import argparse,datetime,json,os,signal,subprocess,time,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);a=p.parse_args()
r=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
selection=json.loads(a.selection.read_text());assert len(selection['seeds'])==20 and selection['requested_episodes']==20
(out/'selection.json').write_text(json.dumps(selection,indent=2))
env=os.environ.copy();env.update(PYTHONPATH=f'{r}/runtime-extra:{r}/PrismWAMPort:{r}/PrismWAM/src:{r}',PRISMWAM_WEIGHTS_ROOT=str(r/'weights'),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
report={'status':'STARTING','task':selection['task'],'configuration':selection['configuration'],'instruction_split':'unseen','checkpoint_step':15,'requested_episodes':20,'episodes':[],'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
policy=monitor=None
handles=[]
def log(name):
 f=(out/name).open('w');handles.append(f);return f
def save():
 ep=report['episodes'];report.update(successes=sum(x.get('success') is True for x in ep),completed_valid=sum(x.get('status')=='EPISODE_COMPLETE' for x in ep),attempted=len(ep),invalid_env=sum(x.get('classification')=='invalid_env' for x in ep),runtime_errors=sum(x.get('classification')=='runtime_error' for x in ep));report['success_rate_requested']=report['successes']/20
 tmp=out/'summary.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(out/'summary.json')
try:
 save()
 for name in ('frozen_verified','teacher_sim_verified','cpu_stage_verification'):
  assert json.loads((r/f'{name}.json').read_text())['status']=='PASS',name
 subprocess.run([str(r/'env/bin/python'),'-c','import torch; assert torch.cuda.mem_get_info()[0]>=72*1024**3'],env=env,check=True)
 monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,utilization.gpu','--format=csv','-l','1'],stdout=log('gpu_samples.csv'),stderr=subprocess.STDOUT)
 policy=subprocess.Popen([str(r/'env/bin/python'),str(r/'serve_s1_eval.py'),'--root',str(r),'--out',str(out/'policy'),'--max-chunks','400','--max-episodes','20'],env=env,stdout=log('policy.log'),stderr=subprocess.STDOUT)
 start=time.monotonic()
 while 'POLICY_READY' not in (out/'policy.log').read_text():
  if policy.poll() is not None:raise RuntimeError('Policy exited before ready')
  if time.monotonic()-start>360:raise TimeoutError('Policy load exceeded six minutes')
  time.sleep(1)
 report['status']='RUNNING';save()
 for index,seed in enumerate(selection['seeds']):
  if policy.poll() is not None:raise RuntimeError('Policy exited before all episodes')
  episode_out=out/f'episode_{index+1:02d}';report['active_episode']=index+1;save()
  cmd=[str(r/'sim-env/bin/python'),str(r/'run_robotwin_smoke.py'),'--robotwin',str(r/'robotwin'),'--out',str(episode_out),'--task',selection['task'],'--config',selection['configuration'],'--seed',str(seed),'--max-expert-attempts','3']
  timed_out=False
  try: result=subprocess.run(cmd,env=env,stdout=log(f'episode_{index+1:02d}.log'),stderr=subprocess.STDOUT,timeout=600);code=result.returncode
  except subprocess.TimeoutExpired:code=-1;timed_out=True
  receipt=episode_out/'rollout.json';e=json.loads(receipt.read_text()) if receipt.exists() else {'status':'NO_RECEIPT'}
  e.update(index=index+1,requested_seed=seed,exit_code=code,timed_out=timed_out,receipt=str(receipt))
  if code==0 and e.get('status')=='EPISODE_COMPLETE':e['classification']='valid'
  elif 'Bounded expert precheck found no feasible episode' in e.get('error',''):e['classification']='invalid_env'
  else:e['classification']='runtime_error'
  report['episodes'].append(e);save()
  print(json.dumps({k:report[k] for k in ('task','attempted','successes','completed_valid','invalid_env','runtime_errors')}),flush=True)
 report['status']='COMPLETE';report.pop('active_episode',None);save()
 # If prechecks failed before connecting, the server has unused connection slots.
 if report['completed_valid']==20:policy.wait(timeout=60)
except BaseException as error:
 report.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());save();raise
finally:
 for proc in (policy,monitor):
  if proc is not None and proc.poll() is None:
   proc.terminate()
   try:proc.wait(timeout=30)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
 report['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
 for f in handles:f.close()
