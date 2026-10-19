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


def paired(a,b):
    """A minus B: resample paired seeds within each task, fixed task set."""
    left={key(r):r for r in a if r['status']=='valid'}
    right={key(r):r for r in b if r['status']=='valid'}
    shared=sorted(set(left)&set(right))
    if not shared:return dict(n=0,unpaired_a=len(left),unpaired_b=len(right))
    for k in shared:
        for field in ['case_sha256','seed_manifest_sha256','precision','moe_backend','H','flow_steps','policy_seed']:
            if left[k].get(field)!=right[k].get(field):raise ValueError(f'Unpaired {field}: {k}')
    x=np.array([left[k]['success'] for k in shared],dtype=float)
    y=np.array([right[k]['success'] for k in shared],dtype=float)
    tasks=sorted({k[0] for k in shared});rng=np.random.default_rng(BOOTSTRAP_SEED)
    samples=[]
    for task in tasks:
        indices=np.array([i for i,k in enumerate(shared) if k[0]==task])
        draw=rng.choice(indices,size=(1000,len(indices)),replace=True)
        samples.append(np.stack((x[draw].mean(1),y[draw].mean(1)),axis=1))
    # Official fixed-task macro mean; complete planned data have equal counts.
    boot=np.stack(samples,axis=1).mean(1)
    task_means=np.array([[np.mean([left[k]['success'] for k in shared if k[0]==task]),
                          np.mean([right[k]['success'] for k in shared if k[0]==task])] for task in tasks])
    wins=int(((x==1)&(y==0)).sum());losses=int(((x==0)&(y==1)).sum())
    diff=boot[:,0]-boot[:,1]
    return dict(n=len(shared),tasks=len(tasks),a_success=float(task_means[:,0].mean()),
                b_success=float(task_means[:,1].mean()),delta=float(np.mean(task_means[:,0]-task_means[:,1])),
                a_ci=np.quantile(boot[:,0],[.025,.975]).tolist(),b_ci=np.quantile(boot[:,1],[.025,.975]).tolist(),
                delta_ci=np.quantile(diff,[.025,.975]).tolist(),wins=wins,losses=losses,
                mcnemar_exact_p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,
                unpaired_a=len(left)-len(shared),unpaired_b=len(right)-len(shared),
                bootstrap_replicates=1000,bootstrap_seed=BOOTSTRAP_SEED,
                inference='Fixed-task exploratory paired estimate; not proof of non-inferiority')


def clean_gate(result):
    return result.get('n',0)>0 and result['delta']>=-.05-1e-12 and result['delta_ci'][1]>=0


def dependency_warning(result):
    return result.get('n',0)>0 and result['delta']<=-.10+1e-12 and result['delta_ci'][1]<0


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
