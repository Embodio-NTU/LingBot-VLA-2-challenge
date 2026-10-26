"""Audited execution-only transitions; immutable scientific base is never rewritten.

Batch grouping and finite-check synchronization may change only after a bounded
acceptance. Original source, candidate source, config, parent checkpoint and test
receipt are all hash-bound. Optimizer metadata carries this record into every
subsequent local/remote checkpoint. This is not a source-check bypass.
"""
import hashlib,json
from pathlib import Path

FORMAT='s1_execution_transition_v1'
CORE_CHANGES={'s1_batched.py','s1_elastic.py','s1_logic.py','s1_optim.py',
              's1_elastic_train.py','s1_supervisor.py','s1_execution.py'}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def load_plan(path,run,current_policy,*,world):
    plan=json.loads(Path(path).read_text());run=Path(run)
    if plan['format']!=FORMAT or not 1<=plan['microbatch']<=32:
        raise ValueError('Unsupported execution plan')
    if plan['purpose'] not in ('validation','formal') or not 1<=world<=(4 if plan['purpose']=='validation' else 8):
        raise ValueError('Execution GPU limit')
    if digest(run/'base.json')!=plan['base_sha256'] or digest(run/'run_policy.json')!=plan['policy_sha256']:
        raise ValueError('Immutable run base/policy changed')
    owner=json.loads((run/'owner.json').read_text())
    if owner['run_id']!=plan['run_id']:raise ValueError('Execution run identity changed')
    old=json.loads((run/'run_policy.json').read_text())
    if {k:v for k,v in old.items() if k!='source_sha256'}!={k:v for k,v in current_policy.items() if k!='source_sha256'}:
        raise ValueError('Execution transition cannot change scientific configuration')
    if current_policy['source_sha256']!=plan['candidate_source_sha256']:
        raise ValueError('Candidate source differs from tested execution')
    original=Path(plan['original_source'])
    for name,sha in old['source_sha256'].items():
        if digest(original/name)!=sha:raise ValueError('Original source changed: '+name)
    if not set(old['source_sha256'])<=set(current_policy['source_sha256']):
        raise ValueError('Source deletion is not an execution optimization')
    changed={name for name,sha in current_policy['source_sha256'].items() if old['source_sha256'].get(name)!=sha}
    if changed!=set(plan['changed_files']):raise ValueError('Unrecorded source changes')
    if any(n not in CORE_CHANGES and not n.startswith(('test_','benchmark_v3_')) for n in changed):
        raise ValueError('Execution change affects an unapproved module')
    origin=Path(plan['parent_manifest_receipt'])
    # Keep the transition's original checkpoint as provenance; no deletion/move.
    if digest(origin)!=plan['parent_manifest_sha256']:
        raise ValueError('Transition checkpoint changed')
    parent=json.loads(origin.read_text())
    if parent['run_id']!=plan['run_id'] or parent['step']!=plan['start_step'] or parent['base_sha256']!=plan['base_sha256']:
        raise ValueError('Transition parent binding mismatch')
    if plan['purpose']=='validation':
        if run.resolve()==Path(plan['original_run']).resolve() or plan['stop_step']!=plan['start_step']+5:
            raise ValueError('Acceptance must use isolated five-update branch')
    else:
        receipt=Path(plan['acceptance_receipt'])
        if digest(receipt)!=plan['acceptance_sha256']:raise ValueError('Acceptance receipt changed')
        accepted=json.loads(receipt.read_text())
        if (accepted['status']!='PASS_MICROBATCH_GLOBAL1024_RESUME' or accepted['microbatch']!=plan['microbatch']
                or accepted['candidate_source_sha256']!=plan['candidate_source_sha256']
                or accepted['parent_manifest_sha256']!=plan['parent_manifest_sha256']):
            raise ValueError('Missing matching execution acceptance')
    return dict(plan,plan_sha256=digest(path))

def original_provenance(run,actual,plan):
    original=json.loads((Path(run)/'base.json').read_text())['provenance']
    if {k:v for k,v in actual.items() if k!='source'}!={k:v for k,v in original.items() if k!='source'}:
        raise ValueError('Runtime model/data/config/init changed across execution transition')
    expected={k:v for k,v in plan['candidate_source_sha256'].items()
              if k.startswith('s1_') or k in ('adapter.py','prefix.py','prefix_patch.py')}
    if actual['source']!=expected:raise ValueError('Runtime source manifest disagrees')
    return original

def check_resume_execution(saved,plan,step):
    if saved is None:
        if step!=plan['start_step']:raise ValueError('Missing execution provenance after transition')
    elif saved!=plan:
        raise ValueError('Resume execution plan differs from saved state')
