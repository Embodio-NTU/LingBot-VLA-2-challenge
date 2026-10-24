"""Create a new immutable SFT deployment policy after parent500 validation."""
import argparse
import json
from pathlib import Path
import subprocess
from s1_logic import sha256
from vft_policy import validate_policy


def main():
    p=argparse.ArgumentParser()
    for name in ('parent-checkpoint','parent-validation','parent-run-id','config','manifest','prefix-export',
                 'upstream-root','frozen-source-root','out'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--purpose',choices=('validation','formal'),required=True)
    p.add_argument('--min-gpus',type=int,required=True);p.add_argument('--max-gpus',type=int,required=True)
    p.add_argument('--acceptance-receipt')
    a=p.parse_args();source=Path(__file__).resolve().parent
    parent=Path(a.parent_checkpoint).resolve()
    old=json.loads((parent.parent/'run_policy.json').read_text())
    paths=[*source.glob('s1_*.py'),*source.glob('vft_*.py'),*source.glob('test_vft_*.py'),source/'adapter.py',source/'prefix.py',source/'prefix_patch.py']
    dependencies=[*Path(a.upstream_root).resolve().joinpath('src/prismwam').rglob('*.py'),
                  *Path(a.frozen_source_root).resolve().rglob('*.py'),source.parent/'Augmentation/V6/augment.py']
    if len(dependencies)<10:raise ValueError('Dependency trees not found')
    commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=all','--',str(source)],text=True)
    if dirty:raise ValueError('Commit the isolated SFT source before preparing a policy')
    upstream_commit=subprocess.check_output(['git','-C',a.upstream_root,'rev-parse','HEAD'],text=True).strip()
    policy={'format':'vlm_full_action_after500_v1','purpose':a.purpose,'min_gpus':a.min_gpus,'max_gpus':a.max_gpus,
            'global_batch':1024,'initialization':'parent500_frozen_bridge_sampler_fresh_vlm_adam',
            'objective':'demonstration_action_flow_only','stop_update':3000,
            'manifest_sha256':sha256(a.manifest),'config_sha256':sha256(a.config),
            'prefix_manifest_sha256':sha256(Path(a.prefix_export)/'manifest.json'),
            'calibration_receipt':old['calibration_receipt'],'calibration_receipt_sha256':old['calibration_receipt_sha256'],
            'parent_checkpoint':str(parent),'parent_run_id':a.parent_run_id,
            'parent_manifest_sha256':sha256(parent/'manifest.json'),
            'parent_validation':str(Path(a.parent_validation).resolve()),'parent_validation_sha256':sha256(a.parent_validation),
            'source_commit':commit,'upstream_commit':upstream_commit,
            'source_sha256':{f.name:sha256(f) for f in sorted(paths)},
            'dependency_sha256':{str(f):sha256(f) for f in sorted(dependencies)}}
    if a.purpose=='formal':
        if not a.acceptance_receipt:p.error('Formal launch requires completed SFT acceptance')
        policy.update(acceptance_receipt=str(Path(a.acceptance_receipt).resolve()),
                      acceptance_receipt_sha256=sha256(a.acceptance_receipt))
    out=Path(a.out)
    with out.open('x') as f:json.dump(policy,f,indent=2,sort_keys=True);f.write('\n')
    validate_policy(out,a.manifest,a.config,a.prefix_export,updates=505 if a.purpose=='validation' else 3000,world=a.max_gpus)
    print(json.dumps({'policy':str(out),'purpose':a.purpose,'source_commit':commit,'parent_step':500,
                      'minimum_gpus':a.min_gpus,'maximum_gpus':a.max_gpus}))


if __name__=='__main__':main()
