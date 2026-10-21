"""Assemble a full frozen cohort from audited completed rows and a fixed fill.

Source choice is committed before the fill runs and never depends on success.
Symlinks retain the original result bytes, videos, traces and job_dir provenance.
The assembled directory is explicitly an evidence view, not a worker execution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from History.evaluation.health import snapshot


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jobs(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text());out={}
    for worker,spec in plan['workers'].items():
        for job in spec['jobs']:
            if job['id'] in out:raise ValueError('Duplicate planned episode')
            out[job['id']]=dict(job=job,worker=worker,episode=str(root/'workers'/worker/'episodes'/job['id']))
    if len(out)!=plan['total_jobs']:raise ValueError('Incorrect plan denominator')
    return plan,out


def select_sources(full,old,fill):
    """Validate the preregistered partition without reading fill outcomes."""
    if set(old)!=set(full):raise ValueError('Prior plan differs from full cohort')
    selected={};missing=set()
    for key,current in full.items():
        prior=old[key]
        if prior['job']!=current['job']:raise ValueError('Frozen job changed: '+key)
        result=Path(prior['episode'])/'result.json'
        if result.exists() and json.loads(result.read_text())['status']=='valid':
            selected[key]=dict(source='prior_valid',episode=prior['episode'],result_sha256=digest(result))
        else:missing.add(key)
    if set(fill)!=missing:raise ValueError('Fill must contain every and only nonvalid/unexecuted prior seed')
    for key in sorted(missing):
        if fill[key]['job']!=full[key]['job']:raise ValueError('Fill job changed: '+key)
        if (Path(fill[key]['episode'])/'result.json').exists():
            raise ValueError('Freeze source selection before any fill result exists')
        selected[key]=dict(source='fixed_fill',episode=fill[key]['episode'])
    return selected


def freeze(a):
    plan,full=jobs(a.full);prior_plan,old=jobs(a.prior);fill_plan,fill=jobs(a.fill)
    for field in ['manifest_sha256','precision','moe_backend','H','flow_steps','synchronous','temporal_ensemble']:
        if not plan[field]==prior_plan[field]==fill_plan[field]:raise ValueError('Protocol differs: '+field)
    def models(p):return {w['model']['label']:w['model'] for w in p['workers'].values()}
    if not models(plan)==models(prior_plan)==models(fill_plan):raise ValueError('Model bundle differs')
    selected=select_sources(full,old,fill)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    contract=dict(kind='audited_reused_evidence_view',full=a.full,prior=a.prior,fill=a.fill,
        plan_hashes={key:digest(Path(root)/'plan.json') for key,root in [('full',a.full),('prior',a.prior),('fill',a.fill)]},
        protocol_audit=a.audit,protocol_audit_sha256=digest(a.audit),selection=selected,
        source_rule='prior valid regardless of success; fill every prior timeout/unexecuted case; no best-of selection',
        timeout_interpretation='Prior valid rows terminated under 1200s; fill uses 7200s infrastructure ceiling. Official action limit, policy and success rules are unchanged.')
    (out/'REUSE_CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n')
    print(json.dumps(dict(output=str(out),prior_valid=sum(v['source']=='prior_valid' for v in selected.values()),fill=len(fill))))


def finalize(a):
    root=Path(a.root);plan,full=jobs(root);cp=root/'REUSE_CONTRACT.json';contract=json.loads(cp.read_text())
    for key,p in [('full',contract['full']),('prior',contract['prior']),('fill',contract['fill'])]:
        if digest(Path(p)/'plan.json')!=contract['plan_hashes'][key]:raise ValueError('Source plan mutated')
    if digest(contract['protocol_audit'])!=contract['protocol_audit_sha256']:raise ValueError('Protocol audit mutated')
    while True:
        h=snapshot(Path(contract['fill']))
        if any(g['runtime_alarm'] or g['worker_errors'] or g['drain_requested'] for g in h['groups'].values()):
            raise RuntimeError('Fill needs infrastructure diagnosis; do not silently reuse incomplete cohort')
        if h['all_attempted'] and h['all_workers_terminal']:break
        time.sleep(30)
    evidence=[]
    for key,s in contract['selection'].items():
        source=Path(s['episode']);p=source/'result.json';row=json.loads(p.read_text());sha=digest(p)
        if s['source']=='prior_valid' and (row['status']!='valid' or sha!=s['result_sha256']):
            raise ValueError('Prior result changed')
        job=full[key]['job']
        for field in ['group','model','phase','task','setting','seed','episode_index','k','case_sha256','seed_manifest_sha256','history_mode']:
            if row[field]!=job[field]:raise ValueError(f'Incorrect source {key}: {field}')
        if row.get('precision')!='bf16' or row.get('moe_backend')!='robby_fixed_order_v1':raise ValueError('Inference protocol changed')
        destination=Path(full[key]['episode']);destination.parent.mkdir(parents=True,exist_ok=True)
        destination.symlink_to(source,target_is_directory=True)
        evidence.append(dict(id=key,source=s['source'],episode=str(source),result_sha256=sha,status=row['status']))
    for worker,spec in plan['workers'].items():
        state=dict(state='complete',completed=len(spec['jobs']),skipped=0,planned=len(spec['jobs']),
                   evidence_view=True,note='Imported evidence paths, not a running worker; see REUSE_CONTRACT.json')
        (root/'workers'/worker/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    proof=dict(evidence_view=True,contract_sha256=digest(cp),episodes=evidence,fill_health=h)
    (root/'REUSE_VERIFIED.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('REUSE_COMPLETE',len(evidence),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze')
    for key in ['full','prior','fill','audit','output']:f.add_argument('--'+key,required=True)
    f=sub.add_parser('finalize');f.add_argument('--root',required=True)
    a=p.parse_args();{'freeze':freeze,'finalize':finalize}[a.command](a)
