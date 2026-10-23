"""Merge only independently audited, disjoint batches of the original500 slots."""
from pathlib import Path
import json,hashlib,datetime,argparse
p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args();b=a.run_dir;registry=json.loads((b/'shard_manifest.json').read_text());rows=[]
for shard in registry['shards']:
 p=b/f"results_backups/shard{shard['shard_id']}/verified_summary.json"
 if not p.exists():print(json.dumps({'status':'WAITING_FOR_REMAINING_SHARDS','verified_shards':len(rows)}));raise SystemExit(0)
 x=json.loads(p.read_text());assert x['depth_source']=='simulator_ground_truth';assert x['status']=='SHARD_AUDIT_PASS' and x['global_selection_sha256']==registry['global_selection_sha256'] and x['adapter_sha256']==registry['adapter_sha256'];rows.append(x)
per={};seen=set()
for x in rows:
 for task,stats in x['per_task'].items():assert task not in per;per[task]=stats
 for v in x['videos']:
  key=(v['task'],v['slot']);assert key not in seen;seen.add(key)
assert len(per)==50 and len(seen)==500 and sum(x['valid_episodes'] for x in rows)==500
master=json.loads((b/'selection.json').read_text());assert seen=={(x['task'],x['task_episode']) for x in master['episodes']}
report={'depth_source':'simulator_ground_truth','status':'ALL500_EPISODES_AUDITED','checkpoint_step':500,'adapter_sha256':registry['adapter_sha256'],'global_selection_sha256':registry['global_selection_sha256'],'valid_episodes':500,'successes':sum(x['successes'] for x in rows),'reviewed_infrastructure_exceptions':sum(x.get('reviewed_infrastructure_exceptions',0) for x in rows),'simulator_rejections':sum(x['simulator_rejections'] for x in rows),'per_task':per,'all_actions_finite':True,'all_videos_decoded':True,'peak_torch_allocated_GiB':max(x['peak_torch_allocated_GiB'] for x in rows),'peak_torch_reserved_GiB':max(x['peak_torch_reserved_GiB'] for x in rows),'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'shard_archive_sha256':{str(x['shard']):x['archive_sha256'] for x in rows}}
report['success_rate']=report['successes']/500;(b/'VERIFIED_RESULTS500.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
