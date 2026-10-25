"""Prepare an isolated exact-parent checkpoint branch for bounded acceptance."""
import argparse,json,os,shutil,sys
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('run','checkpoint','code','original-source','sweep','out','pause-receipt'):
 p.add_argument('--'+name,required=True)
a=p.parse_args();sys.path.insert(0,a.code)
from s1_elastic import CheckpointStore,atomic_json
from s1_logic import sha256
from s1_port_policy import make_policy
from s1_execution import load_plan
run=Path(a.run);cp=Path(a.checkpoint);out=Path(a.out)
sweep=json.loads(Path(a.sweep).read_text());pause=json.loads(Path(a.pause_receipt).read_text())
assert sweep['status']=='PASS_SINGLE_GPU_SWEEP' and pause['status']=='STOPPED_NO_OWNED_WORKERS'
assert pause['checkpoint']==str(cp)
store=CheckpointStore(run);manifest=store.verify(cp)
assert manifest['step']==pause['step'] and sweep['checkpoint_manifest_sha256']==sha256(cp/'manifest.json')
code=Path(a.code);original=json.loads((run/'run_policy.json').read_text());base=json.loads((run/'base.json').read_text())['provenance']
policy=make_policy(code/'s1_config_port_v3.json',base['data_manifest']['path'],base['prefix_manifest']['path'],original['calibration_receipt'],'formal',4,600)
assert policy['source_sha256']==sweep['source_sha256']
out.mkdir(parents=True,exist_ok=False)
for name in ('owner.json','base.json','run_policy.json'):shutil.copyfile(run/name,out/name)
parent=out/cp.name;parent.mkdir()
for file in cp.iterdir():
 assert file.is_file() and not file.is_symlink();os.link(file,parent/file.name)
atomic_json(out/'latest.json',{'name':cp.name,'step':manifest['step']})
# Immutable provenance copy survives normal checkpoint retention in the original run.
shutil.copyfile(cp/'manifest.json',out/'parent_manifest.json')
changed=sorted(n for n,h in policy['source_sha256'].items() if original['source_sha256'].get(n)!=h)
plan={'format':'s1_execution_transition_v1','purpose':'validation','run_id':store.run_id,
 'original_run':str(run),'original_source':a.original_source,'base_sha256':sha256(run/'base.json'),
 'policy_sha256':sha256(run/'run_policy.json'),'candidate_source_sha256':policy['source_sha256'],
 'changed_files':changed,'parent_checkpoint':str(cp),'parent_manifest_receipt':str(out/'parent_manifest.json'),
 'parent_manifest_sha256':sha256(cp/'manifest.json'),'start_step':manifest['step'],'stop_step':manifest['step']+5,
 'microbatch':sweep['best_candidate']['batch'],'finite_checks':'all_per_tensor_cuda_flags_one_host_sync_per_microbatch',
 'scientific_config_unchanged':True,'global_batch':1024,'sweep_receipt':a.sweep,'sweep_sha256':sha256(a.sweep)}
atomic_json(out/'execution_plan.json',plan)
load_plan(out/'execution_plan.json',out,policy,world=4)
print(json.dumps({'status':'READY','out':str(out),'plan':str(out/'execution_plan.json'),'microbatch':plan['microbatch']},indent=2))
