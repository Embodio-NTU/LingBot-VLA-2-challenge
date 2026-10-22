"""Validate saved actions/videos and produce a compact task-specific report."""
import argparse,json,math,statistics
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();r=a.run
s=json.loads((r/'summary.json').read_text());pr=json.loads((r/'policy/policy_receipt.json').read_text())
assert s['status']=='COMPLETE' and len(s['episodes'])==s['requested_episodes']
arrays=list((r/'policy').glob('actions_*.npy'));assert len(arrays)==len(pr['chunks'])
for path in arrays:
 x=np.load(path,allow_pickle=False);assert x.shape==(32,14) and np.isfinite(x).all(),path
videos=[];thumbs=[]
for ep in s['episodes']:
 path=r/f"episode_{ep['index']:02d}"/'episode.mp4'
 if not path.exists():videos.append({'episode':ep['index'],'missing':True});continue
 reader=imageio.get_reader(path);count=0;first=None;last=None
 for frame in reader:
  if first is None:first=frame
  last=frame;count+=1
 reader.close();assert count==ep['actions_executed'],(ep['index'],count,ep['actions_executed'])
 videos.append({'episode':ep['index'],'frames':count,'bytes':path.stat().st_size})
 if ep['index'] in (1,5,10,15,20):thumbs.append(np.concatenate([first,last],axis=1))
if thumbs:imageio.imwrite(r/'video_contact_sheet.png',np.concatenate(thumbs,axis=0))
k=s['successes'];n=s['requested_episodes'];z=1.959963984540054;d=1+z*z/n;c=(k/n+z*z/(2*n))/d;h=z*math.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/d
lat=[x['latency_s'] for x in pr['chunks']]
mem=[]
for line in (r/'gpu_samples.csv').read_text().splitlines()[1:]:
 try:mem.append(float(line.split(',')[1].strip().split()[0]))
 except (ValueError,IndexError):pass
result={k:s[k] for k in ('tasks','per_task','configuration','instruction_split','checkpoint_step','requested_episodes','successes','completed_valid','invalid_env','runtime_errors','started_utc','finished_utc')}
result.update(success_rate=k/n,wilson_95_percent_interval=[100*(c-h),100*(c+h)],action_arrays=len(arrays),action_shape=[32,14],all_predicted_actions_finite=True,policy_episode_statuses=[x['status'] for x in pr['episodes']],latency_s={'min':min(lat),'median':statistics.median(lat),'mean':statistics.mean(lat),'max':max(lat)},peak_torch_allocated_GiB=max(x['peak_allocated_bytes'] for x in pr['chunks'])/1024**3,peak_torch_reserved_GiB=max(x['peak_reserved_bytes'] for x in pr['chunks'])/1024**3,peak_sampled_whole_gpu_GiB=max(mem)/1024,native_gripper_saturation_commands=sum(x.get('native_gripper_saturation_commands',0) for x in s['episodes']),expert_rejections=sum(sum(not y['success'] for y in x.get('expert_attempts',[])) for x in s['episodes']),videos=videos,scope='Early step15, two user-selected tasks, expert-feasibility screened; not an all-task benchmark')
for task,stats in result['per_task'].items():
 k=stats['successes'];n=stats['requested'];d=1+z*z/n;c=(k/n+z*z/(2*n))/d;h=z*math.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/d
 stats.update(success_rate=k/n,wilson_95_percent_interval=[100*(c-h),100*(c+h)])
(r/'verified_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
