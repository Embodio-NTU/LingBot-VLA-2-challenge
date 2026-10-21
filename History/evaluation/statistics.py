"""Frozen paired exploratory analysis; settings are always analyzed separately."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

BOOTSTRAP_SEED=20261017
C_TASKS=('click_bell','click_alarmclock','lift_pot','move_can_pot','press_stapler','stamp_seal')


def key(row):return row['task'],int(row['seed'])


def unique_valid(rows):
    if len({key(r) for r in rows})!=len(rows):
        raise ValueError('Duplicate task-seed rows; analyze each setting/configuration separately')
    if len({r.get('setting') for r in rows})>1:
        raise ValueError('Clean and randomized must not be pooled')
    return {key(r):r for r in rows if r['status']=='valid'}


def paired(a,b,*,supplemental_kernel_comparison=False):
    """A minus B, with an explicit opt-in for a supplemental kernel comparison.

    Primary comparisons remain strict. The supplemental mode still verifies
    scenes, manifest and all other numerical protocol fields, and discloses the
    two kernels in the returned evidence; callers never relabel original rows.
    """
    left=unique_valid(a)
    right=unique_valid(b)
    shared=sorted(set(left)&set(right))
    if not shared:return dict(n=0,unpaired_a=len(left),unpaired_b=len(right))
    for k in shared:
        for field in ['case_sha256','seed_manifest_sha256','precision','moe_backend','H','flow_steps','policy_seed']:
            if field=='moe_backend' and supplemental_kernel_comparison:continue
            if left[k].get(field)!=right[k].get(field):raise ValueError(f'Unpaired {field}: {k}')
    x=np.array([left[k]['success'] for k in shared],dtype=float)
    y=np.array([right[k]['success'] for k in shared],dtype=float)
    tasks=sorted({k[0] for k in shared});rng=np.random.default_rng(BOOTSTRAP_SEED)
    indices=rng.integers(0,len(shared),(1000,len(shared)))
    boot=np.stack((x[indices].mean(1),y[indices].mean(1)),axis=1)
    diff=(x-y)[indices].mean(1)
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    samples=[]
    for task in tasks:
        indices=np.array([i for i,k in enumerate(shared) if k[0]==task])
        draw=rng.choice(indices,size=(1000,len(indices)),replace=True)
        samples.append(np.stack((x[draw].mean(1),y[draw].mean(1)),axis=1))
    stratified=np.stack(samples,axis=1).mean(1)
    task_means=np.array([[np.mean([left[k]['success'] for k in shared if k[0]==task]),
                          np.mean([right[k]['success'] for k in shared if k[0]==task])] for task in tasks])
    wins=int(((x==1)&(y==0)).sum());losses=int(((x==0)&(y==1)).sum())
    report=dict(n=len(shared),tasks=len(tasks),a_success=float(x.mean()),
                b_success=float(y.mean()),delta=float((x-y).mean()),
                a_ci=np.quantile(boot[:,0],[.025,.975]).tolist(),b_ci=np.quantile(boot[:,1],[.025,.975]).tolist(),
                delta_ci=np.quantile(diff,[.025,.975]).tolist(),wins=wins,losses=losses,
                mcnemar_exact_p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,
                unpaired_a=len(left)-len(shared),unpaired_b=len(right)-len(shared),
                bootstrap_replicates=1000,bootstrap_seed=BOOTSTRAP_SEED,
                bootstrap_unit='pooled paired task-seed, matching legacy k-ablation',
                stratified_delta_ci=np.quantile(stratified[:,0]-stratified[:,1],[.025,.975]).tolist(),
                macro_delta=float(np.mean(task_means[:,0]-task_means[:,1])),
                inference='Exploratory paired estimate; not proof of non-inferiority')
    if supplemental_kernel_comparison:
        report['supplemental_kernel_comparison']=dict(
            a_kernels=sorted({left[k]['moe_backend'] for k in shared}),
            b_kernels=sorted({right[k]['moe_backend'] for k in shared}),
            interpretation='Scene-paired supplemental comparison with differing inference kernels; not an isolated history effect')
    return report


def clean_gate(result):
    return result.get('n',0)>0 and result['delta']>=-.05-1e-12 and result['delta_ci'][1]>=0


def dependency_warning(result):
    return result.get('n',0)>0 and result['delta']<=-.10+1e-12 and result['delta_ci'][1]<0


def compare_gains(history_a,control_a,history_b,control_b):
    """Paired interaction (history-control) at k_a minus that at k_b."""
    maps=[unique_valid(rows) for rows in (history_a,control_a,history_b,control_b)]
    common=sorted(set.intersection(*(set(m) for m in maps)))
    if not common:return dict(n=0)
    for k in common:
        for field in ['case_sha256','seed_manifest_sha256','precision','moe_backend','H','flow_steps','policy_seed']:
            if len({m[k].get(field) for m in maps})!=1:raise ValueError(f'Unpaired interaction {field}: {k}')
    delta=np.array([maps[0][k]['success']-maps[1][k]['success']-maps[2][k]['success']+maps[3][k]['success'] for k in common])
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    boots=delta[rng.integers(0,len(common),(1000,len(common)))].mean(1)
    return dict(n=len(common),delta=float(delta.mean()),ci=np.quantile(boots,[.025,.975]).tolist())


def select_k(rows, history_label, control_label, candidates=(20,35)):
    def subset(model,k,setting):
        return [r for r in rows if r['model']==model and r['k']==k and r['setting']==setting and r['history_mode']=='normal']
    results={}
    planned={}
    for k in candidates:
        for setting in ['clean','randomized']:
            for model in [history_label,control_label]:
                rr=subset(model,k,setting)
                expected={(t,i) for t in C_TASKS for i in range(10,30)}
                observed={(r['task'],r['episode_index']) for r in rr}
                if len(rr)!=120 or observed!=expected:
                    raise ValueError('C selection requires all 120 frozen episodes attempted per setting/configuration')
                if any(r['status'] not in ('valid','invalid_env','runtime_error') for r in rr):
                    raise ValueError('Unknown or unfinished episode status')
                unique_valid(rr)
                identities={key(r) for r in rr}
                if setting in planned and identities!=planned[setting]:
                    raise ValueError('C configurations do not use identical frozen task-seed lists')
                planned[setting]=identities
        results[k]={s:paired(subset(history_label,k,s),subset(control_label,k,s)) for s in ['clean','randomized']}
        results[k]['clean_gate']=clean_gate(results[k]['clean'])
    eligible=[k for k in candidates if results[k]['clean_gate']]
    if not eligible:return dict(k=35,reason='No configuration passes clean gate; automatic risk fallback',risk=True,results=results,append_k10=False)
    best=max(eligible,key=lambda k:results[k]['randomized']['delta'])
    reason='Largest randomized gain among configurations passing the clean gate'
    interaction=None
    if 35 in eligible and best!=35:
        interaction=compare_gains(subset(history_label,best,'randomized'),subset(control_label,best,'randomized'),
                                  subset(history_label,35,'randomized'),subset(control_label,35,'randomized'))
        if not interaction['n'] or interaction['ci'][0]<=0:
            best=35;reason='No significant randomized gain advantage over eligible k35; predefined tie-break'
    return dict(k=best,reason=reason,risk=False,results=results,randomized_gain_interaction=interaction,
                append_k10=best==20)


def select_k10_extension(rows,history_label,control_label,initial):
    if initial['k']!=20:raise ValueError('k10 extension is only enabled after k20 wins')
    extended=select_k(rows,history_label,control_label,candidates=(10,20))
    def subset(model,k):
        return [r for r in rows if r['model']==model and r['k']==k and r['setting']=='randomized' and r['history_mode']=='normal']
    interaction=compare_gains(subset(history_label,10),subset(control_label,10),
                              subset(history_label,20),subset(control_label,20))
    use10=(extended['results'][10]['clean_gate'] and interaction['n']>0 and interaction['ci'][0]>0)
    return dict(k=10 if use10 else 20,reason='k10 has a significant larger randomized gain and passes clean gate' if use10 else
                'k10 did not demonstrate a larger randomized gain with clean gate; retain selected k20',
                risk=False,results=extended['results'],randomized_gain_interaction=interaction,append_k10=False,
                initial_selection=initial)


def setting_summary(rows):
    statuses={k:sum(r['status']==k for r in rows) for k in ('valid','invalid_env','runtime_error')}
    valid=[r for r in rows if r['status']=='valid']
    d=paired(valid,valid)
    denom=statuses['valid']+statuses['runtime_error']
    return dict(**statuses,success_rate=d.get('a_success'),ci=d.get('a_ci'),
                runtime_error_rate=statuses['runtime_error']/denom if denom else None,
                runtime_warning=denom>=200 and statuses['runtime_error']/denom>.02,
                successes=sum(r['success'] for r in valid),
                history_inferences=sum(r.get('history_inferences',0) for r in valid),
                total_inferences=sum(r.get('total_inferences',0) for r in valid))


def main(a):
    root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for p in sorted(root.glob('workers/*/episodes/*/result.json')):
        rows.append(json.loads(p.read_text()))
    unique={(r['group'],r['task'],r['setting'],int(r['seed'])) for r in rows}
    if len(unique)!=len(rows):raise ValueError('Duplicate episode keys; do not merge retry attempts')
    columns=sorted({k for r in rows for k in r})
    with (out/'episodes.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    report=dict(groups={},comparisons=[],complete_rows=len(rows))
    for group in sorted({r['group'] for r in rows}):
        report['groups'][group]={}
        for setting in ['clean','randomized']:
            rr=[r for r in rows if r['group']==group and r['setting']==setting]
            report['groups'][group][setting]=setting_summary(rr)
    groups=sorted({r['group'] for r in rows})
    for i,left in enumerate(groups):
        for right in groups[i+1:]:
            for setting in ['clean','randomized']:
                for exclude in [False,True]:
                    aa=[r for r in rows if r['group']==left and r['setting']==setting and (not exclude or r['task'] not in C_TASKS)]
                    bb=[r for r in rows if r['group']==right and r['setting']==setting and (not exclude or r['task'] not in C_TASKS)]
                    report['comparisons'].append(dict(a=left,b=right,setting=setting,exclude_c_tasks=exclude,**paired(aa,bb)))
    (out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    main(p.parse_args())
