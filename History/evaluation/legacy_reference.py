"""Retain archived original8k k35 evidence as an explicitly different-kernel reference."""
import argparse
import hashlib
import json
from pathlib import Path
from History.evaluation.report import collect,percent,interval
from History.evaluation.statistics import paired,C_TASKS


def join_legacy(archive,current):
    """Attach manifest provenance only after the complete frozen scene join."""
    def identity(r):return r['setting'],r['task'],r['seed']
    canonical={identity(r):r for r in current}
    rows=archive['rows']
    if len(rows)!=1000 or len(canonical)!=1000 or len({identity(r) for r in rows})!=1000:
        raise ValueError('Require complete unique 1000-episode archived and current cohorts')
    if {identity(r) for r in rows}!=set(canonical):raise ValueError('Archived task-seed cohort differs')
    result=[]
    for row in rows:
        matched=canonical[identity(row)]
        for field in ['case_sha256','precision','H','flow_steps','policy_seed','k']:
            if row.get(field)!=matched.get(field):raise ValueError('Archived protocol differs: '+field)
        if row['status']!='valid' or row['ckpt']!='8k' or row['k']!=35 or row['phase']!='fine':
            raise ValueError('Unexpected archived selection')
        result.append(dict(row,moe_backend='robby_atomic_legacy',
                           seed_manifest_sha256=matched['seed_manifest_sha256'],
                           manifest_provenance='verified complete task/seed/case SHA join; original revision retained'))
    return result


def main(a):
    rows,sources,health=collect(a.root,a.group)
    groups=sorted({r['group'] for r in rows})
    reference=[r for r in rows if r['group']==a.current_baseline_group]
    archive=json.loads(Path(a.archive).read_text());legacy=join_legacy(archive,reference)
    comparisons=[]
    for group in groups:
        selected=[r for r in rows if r['group']==group]
        if len(selected)!=1000 or any(r['k']!=35 for r in selected):raise ValueError('Supplement requires full k35 D groups')
        for setting in ['clean','randomized']:
            for exclude in [False,True]:
                aa=[r for r in selected if r['setting']==setting and (not exclude or r['task'] not in C_TASKS)]
                bb=[r for r in legacy if r['setting']==setting and (not exclude or r['task'] not in C_TASKS)]
                comparisons.append(dict(a=group,b='legacy8k-k35-atomic',setting=setting,exclude_c_tasks=exclude,
                                        **paired(aa,bb,supplemental_kernel_comparison=True)))
    report=dict(sources=sources,health=health,archive_path=a.archive,
                archive_sha256=hashlib.sha256(Path(a.archive).read_bytes()).hexdigest(),comparisons=comparisons,
                limitation='Different inference kernels. Use unified fixed-order original8k/control10k/history10k for the primary history comparison.')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    (out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'legacy_joined.json').write_text(json.dumps(legacy,indent=2)+'\n')
    content=['# Supplemental archived original8k comparison','',report['limitation'],'',
             '| Current − legacy8k | Setting | Excluded tasks | Paired n | Difference pp [95% CI] | Exact McNemar p |',
             '| --- | --- | --- | ---: | --- | ---: |']
    for r in comparisons:
        content.append(f"| {r['a']} | {r['setting']} | {'C six' if r['exclude_c_tasks'] else 'none'} | {r['n']} | {100*r['delta']:+.1f} {interval(r['delta_ci'])} | {r['mcnemar_exact_p']:.5g} |")
    (out/'README.md').write_text('\n'.join(content)+'\n')
    print(json.dumps(dict(output=str(out),comparisons=len(comparisons))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',action='append',required=True)
    p.add_argument('--group',action='append');p.add_argument('--current-baseline-group',required=True)
    p.add_argument('--archive',required=True);p.add_argument('--output',required=True)
    main(p.parse_args())
