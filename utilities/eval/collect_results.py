"""Create a task-only result/evidence archive, excluding weights and credentials."""
from pathlib import Path
import tarfile,json,hashlib,time,argparse,fcntl
p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);a=p.parse_args();r=Path('/content/prism_eval_s15');out=a.destination;out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists(),'Refusing to overwrite an archive';lock=(r/'team_worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);summary=json.loads((r/'results/g4_step500_gt_c2r50x10_v1/summary.json').read_text());assert summary['status']=='COMPLETE' and not summary.get('active'),'Use incremental backups while running';tmp=out.with_suffix('.pending')
names=['gt_protocol.json','reviewed_resume.py','rollout_review_guard.py','lifecycle_patch.json','review_guard_install.json','results/g4_step500_gt_c2r50x10_v1','logs','selection.json','shard_manifest.json','snapshot500_verified.json','prepare500.json','restore_public_hf500.json','pipeline500gt.json','gpu_preflight500.json','restore500_pids.json','s1_eval_policy.py','serve_s1_eval.py','run_robotwin_c2r.py','run_c2r50.py','eval_rpc.py','strict_text_encoder.py','frozen_assets500.json','materialization_manifest_ready.json']
with tarfile.open(tmp,'w:gz') as t:
 for n in names:
  p=r/n
  if p.exists():t.add(p,arcname=n)
 p=Path('/content/g4_hardware.json')
 if p.exists():t.add(p,arcname='g4_hardware.json')
 for p in (r/'snapshot500').glob('*.json'):t.add(p,arcname='snapshot500_metadata/'+p.name)
tmp.replace(out);h=hashlib.sha256()
with out.open('rb') as f:
 for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
receipt={'path':str(out),'bytes':out.stat().st_size,'sha256':h.hexdigest(),'finished_unix':time.time()};out.with_suffix('.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
