"""Verify ten unique policy trials while retaining the rejected precheck receipt."""
import json,hashlib,statistics,math
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
root=Path('/content/prism_eval_s15/results');out=root/'open_microwave_combined';out.mkdir(exist_ok=True)
runs=[root/'g4_step15_hanging_mug10_open_microwave10_v1',root/'g4_step15_open_microwave_slot09_recovery_v1']
rows=[];rejected=[];chunks=[];videos=[];thumbs=[];arrays=[]
for run in runs:
 s=json.loads((run/'summary.json').read_text());assert s['status']=='COMPLETE' and s.get('finished_utc')
 pr=json.loads((run/'policy/policy_receipt.json').read_text())
 for e in s['episodes']:
  if e['task']!='open_microwave':continue
  if e['classification']!='valid':
   assert e['task_episode']==9 and e['actions_executed']==0 and not e.get('chunks')
   assert 'target_pose cannot be None' in json.dumps(e)
   rejected.append(dict(e,source_run=run.name));continue
  assert e['status']=='EPISODE_COMPLETE'; rows.append(dict(e,source_run=run.name))
  ids={c['episode_index'] for c in e['chunks']}; selected=[(i,c) for i,c in enumerate(pr['chunks']) if c['episode_index'] in ids]
  assert len(selected)==len(e['chunks'])
  for i,c in selected:
   p=run/'policy'/f'actions_{i:04}.npy';x=np.load(p,allow_pickle=False)
   assert x.shape==(32,14) and np.isfinite(x).all() and c['denoise_calls']==10
   chunks.append(c);arrays.append({'source_run':run.name,'file':str(p.relative_to(run)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
  p=run/f"episode_{e['index']:02d}"/'episode.mp4';reader=imageio.get_reader(p);n=0;first=None
  for frame in reader:
   if first is None:first=frame
   last=frame;n+=1
  reader.close();assert n==e['actions_executed']
  videos.append({'task_episode':e['task_episode'],'frames':n,'source_run':run.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
  if e['task_episode'] in (1,5,9,10):thumbs.append(np.concatenate([first,last],axis=1))
assert len(rows)==10 and sorted(e['task_episode'] for e in rows)==list(range(1,11));assert len(rejected)==1
rows.sort(key=lambda e:e['task_episode']);k=sum(e['success'] for e in rows);n=10;z=1.959963984540054;d=1+z*z/n;c=(k/n+z*z/(2*n))/d;h=z*math.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/d;lat=[c['latency_s'] for c in chunks]
report={'status':'VERIFIED_COMPLETED_TASK','task':'open_microwave','checkpoint_step':15,'configuration':'demo_randomized','instruction_split':'unseen','requested_episodes':10,'completed_valid':10,'successes':k,'success_rate':k/n,'wilson_95_percent_interval':[100*(c-h),100*(c+h)],'policy_runtime_errors':0,'prepolicy_native_planner_exceptions':1,'precheck_exception_recovery':'Original slot9 seed400801 asserted before RPC/action; only unexecuted slot resumed at next seed400802 within original ten-seed block. No completed policy failure repeated. Original raw error receipt retained.','expert_rejections_in_completed_receipts':sum(sum(not x['success'] for x in e['expert_attempts']) for e in rows),'action_arrays':len(chunks),'all_predicted_actions_finite':True,'all_replans_have_10_adapted_denoise_calls':True,'peak_torch_allocated_GiB':max(c['peak_allocated_bytes'] for c in chunks)/1024**3,'peak_torch_reserved_GiB':max(c['peak_reserved_bytes'] for c in chunks)/1024**3,'latency_s':{'min':min(lat),'median':statistics.median(lat),'mean':statistics.mean(lat),'max':max(lat)},'native_gripper_saturation_commands':sum(e['native_gripper_saturation_commands'] for e in rows),'videos':videos,'scope':'Early step15 exploratory task result, expert-feasibility screened, no gate-off comparison or quality improvement claim.'}
for name,obj in [('verified_summary',report),('episodes',rows),('precheck_exceptions',rejected),('action_hashes',arrays)]: (out/(name+'.json')).write_text(json.dumps(obj,indent=2))
imageio.imwrite(out/'video_contact_sheet.png',np.concatenate(thumbs,axis=0));print(json.dumps({k:v for k,v in report.items() if k!='videos'},indent=2))
