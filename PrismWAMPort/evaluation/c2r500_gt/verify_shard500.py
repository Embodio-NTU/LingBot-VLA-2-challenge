"""CPU-only audit of a preserved shard: seeds, scoring, strict loads, actions, videos."""
import argparse,hashlib,json,math,statistics,tarfile
from pathlib import Path
from reviewed_resume import attempt_sha256, reviewed
import numpy as np
import imageio.v2 as imageio
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args();b=Path(__file__).resolve().parent;d=a.run_dir/f'results_backups/shard{a.shard}';archive=d/'final_results.tar.gz';receipt=json.loads((d/'final_receipt.json').read_text());h=hashlib.sha256()
with archive.open('rb') as f:
 for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
assert archive.stat().st_size==receipt['bytes'] and h.hexdigest()==receipt['sha256']
r=d/'extracted';r.mkdir(exist_ok=True)
with tarfile.open(archive) as t:
 for m in t.getmembers():
  assert not Path(m.name).is_absolute() and '..' not in Path(m.name).parts and not m.issym() and not m.islnk(),m.name
 t.extractall(r)
out=r/'results/g4_step500_gt_c2r50x10_v1';s=json.loads((out/'summary.json').read_text());assert s['depth_source']=='simulator_ground_truth';plan=json.loads((r/'selection.json').read_text());expected=json.loads((b/f'selection_shard{a.shard}.json').read_text());assert plan==expected
assert s['status']=='COMPLETE' and s['shard_id']==a.shard and s['completed_valid']==len(plan['episodes'])
assert s['adapter_sha256']=='7304d9a5763502ced33698b2307cc5e18f4a48611d4fd4649a1e2d66d8a469a3'
assert hashlib.sha256((r/'s1_eval_policy.py').read_bytes()).hexdigest()=='ec6e42560f221fcd984ecd6ce9179aca89d256f5d4000214fe2214a982d415ad'
specs={(x['task'],x['task_episode']):x for x in plan['episodes']};valid=[];seen=set();rejects=[];videos=[];lat=[];peaks=[];reserves=[];arrays=0
for row in s['attempts']:
 key=(row['task'],row['task_episode']);spec=specs[key];assert row['seed']==spec['seed_base']+row['replacement_index']
 if row['classification']=='runtime_error':
  assert reviewed(row,s.get('runtime_error_reviews',{})), 'Unresolved runtime error'
  recovery=[x for x in s['attempts'] if x.get('same_seed_recovery_of_sha256')==attempt_sha256(row)]
  assert len(recovery)==1 and recovery[0]['seed']==row['seed'], 'Expected exactly one same-seed recovery'
  continue
 assert row['classification'] in ['valid','simulator_rejection']
 if row['classification']=='simulator_rejection':rejects.append(row);continue
 assert key not in seen;seen.add(key);valid.append(row);assert row['status']=='EPISODE_COMPLETE' and row['configuration']=='demo_randomized' and row['instruction_split']=='unseen'
 assert row['depth_source']=='simulator_ground_truth';assert isinstance(row['success'],bool)
 if not row['success']:assert row['actions_executed']>=row['native_step_limit']
 local=out/Path(row['receipt']).relative_to('/content/prism_eval_s15/results/g4_step500_gt_c2r50x10_v1');e=json.loads(local.read_text());assert e['success']==row['success']
 for c in e['chunks']:
  assert c['depth_source']=='simulator_ground_truth';assert c['denoise_calls']==10 and c['finite'] and max(c['history_indices'])<=c['step'];assert len(c['history_indices'])==5
 video=local.parent/'episode.mp4';reader=imageio.get_reader(video);count=0
 for frame in reader:
  assert frame.ndim==3 and frame.shape[2]==3;count+=1
 reader.close();assert count==row['actions_executed'],str(video)
 videos.append({'task':row['task'],'slot':row['task_episode'],'seed':row['seed'],'frames':count,'bytes':video.stat().st_size})
assert set(specs)==seen
loads=[]
for p in out.glob('*/policy_*/policy_receipt.json'):
 pr=json.loads(p.read_text());load=pr['load'];assert load['depth_source']=='simulator_ground_truth';assert load['step']==500 and load['adapter_sha256']==s['adapter_sha256'];assert load['frozen_model_strict_load']=='PASS' and load['adapter_load']['strict_adapter_load'] and load['adapter_load']['parameters_loaded']==202
 files=list(p.parent.glob('actions_*.npy'));assert len(files)==len(pr['chunks'])
 for f in files:
  x=np.load(f,allow_pickle=False);assert x.shape==(32,14) and np.isfinite(x).all();arrays+=1
 for c in pr['chunks']:
  assert c['depth_source']=='simulator_ground_truth';assert c['denoise_calls']==10 and c['finite'];lat.append(c['latency_s']);peaks.append(c['peak_allocated_bytes']);reserves.append(c['peak_reserved_bytes'])
 loads.append({'task':p.parent.parent.name,'load_s':pr['load_s'],'strict_load':True})
per_task={task:{'valid':sum(x['task']==task for x in valid),'successes':sum(x['task']==task and x['success'] for x in valid)} for task in plan['tasks']}
for v in per_task.values():assert v['valid']==10;v['success_rate']=v['successes']/10
result={'depth_source':'simulator_ground_truth','status':'SHARD_AUDIT_PASS','shard':a.shard,'step':500,'adapter_sha256':s['adapter_sha256'],'global_selection_sha256':s['global_selection_sha256'],'archive_sha256':receipt['sha256'],'valid_episodes':len(valid),'successes':sum(x['success'] for x in valid),'reviewed_infrastructure_exceptions':sum(x['classification']=='runtime_error' for x in s['attempts']),'simulator_rejections':len(rejects),'per_task':per_task,'predicted_action_arrays':arrays,'all_actions_finite':True,'all_denoise_calls':10,'all_videos_decoded_and_frame_counts_matched':True,'latency_s':{'median':statistics.median(lat),'mean':statistics.mean(lat),'min':min(lat),'max':max(lat)},'peak_torch_allocated_GiB':max(peaks)/1024**3,'peak_torch_reserved_GiB':max(reserves)/1024**3,'videos':videos,'loads':loads,'started_utc':s['started_utc'],'stopped_utc':s['stopped_utc']}
(d/'verified_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['videos','loads','per_task']}))
