"""Restore this exact reviewed GT shard without rewriting any completed outcome."""
from pathlib import Path
import hashlib,json,tarfile
from reviewed_resume import reviewed
r=Path('/content/prism_eval_s15');bundle=Path('/content/gt_reviewed_resume_results.tar.gz');meta=json.loads(Path('/content/gt_reviewed_resume_results.json').read_text());out=r/'results/g4_step500_gt_c2r50x10_v1'
assert not out.exists(),'Refuse to overwrite results'
assert bundle.stat().st_size==meta['bytes'] and hashlib.sha256(bundle.read_bytes()).hexdigest()==meta['sha256']
with tarfile.open(bundle) as t:
 for m in t.getmembers():assert not m.issym() and not m.islnk() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts and (m.name=='results/g4_step500_gt_c2r50x10_v1' or m.name.startswith('results/g4_step500_gt_c2r50x10_v1/'))
 t.extractall(r)
s=json.loads((out/'summary.json').read_text());reviews=json.loads((out/'causal_review_resolutions.json').read_text());plan=json.loads((r/'selection.json').read_text())
assert s['shard_id']==plan['shard_id']==meta['shard_id']==0 and s['completed_valid']==meta['completed_valid']==10 and s['successes']==meta['successes']==7 and not s.get('active')
assert s['depth_source']=='simulator_ground_truth' and s['selection_sha256']==meta['selection_sha256']==hashlib.sha256((r/'selection.json').read_bytes()).hexdigest()
assert hashlib.sha256((r/'run_robotwin_c2r.py').read_bytes()).hexdigest()==meta['fixed_runner_sha256']
assert all(x['classification']!='runtime_error' or reviewed(x,reviews) for x in s['attempts'])
print('RESTORED_EXACT_10_GT_OUTCOMES_AND_SAME_SEED_WRAPPER_REVIEW')
