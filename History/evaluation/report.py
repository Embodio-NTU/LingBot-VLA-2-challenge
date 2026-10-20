"""Collect completed immutable evaluation groups and write auditable reports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from History.evaluation.health import snapshot
from History.evaluation.statistics import paired,setting_summary,C_TASKS,select_k,select_k10_extension,dependency_warning


def reuse_provenance(root):
    """Keep imported evidence distinguishable and reject post-audit mutation."""
    root=Path(root);contract_path=root/'REUSE_CONTRACT.json'
    if not contract_path.exists():return None
    proof_path=root/'REUSE_VERIFIED.json'
    if not proof_path.exists():raise ValueError('Reused cohort is not yet verified')
    contract=json.loads(contract_path.read_text());proof=json.loads(proof_path.read_text())
    sha=hashlib.sha256(contract_path.read_bytes()).hexdigest()
    if proof.get('contract_sha256')!=sha:raise ValueError('Reuse contract changed after verification')
    entries=proof['episodes'];expected=contract['selection']
    if len(entries)!=len(expected) or {e['id'] for e in entries}!=set(expected):
        raise ValueError('Reuse proof does not cover the frozen cohort')
    for entry in entries:
        selected=expected[entry['id']]
        if any(entry[k]!=selected[k] for k in ['source','episode']):raise ValueError('Reuse source changed')
        path=Path(entry['episode'])/'result.json'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['result_sha256']:
            raise ValueError('Reused result changed after verification')
    return dict(kind=contract['kind'],contract_sha256=sha,
                verification_sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest(),
                counts={s:sum(e['source']==s for e in entries) for s in ['prior_valid','fixed_fill']},
                source_rule=contract['source_rule'],timeout_interpretation=contract['timeout_interpretation'],
                protocol_audit=contract['protocol_audit'],protocol_audit_sha256=contract['protocol_audit_sha256'])


def collect(roots,groups=None,require_complete=True):
    rows=[];sources=[];planned={}
    for root in map(Path,roots):
        health=snapshot(root)
        selected=set(health['groups']) if groups is None else set(health['groups'])&set(groups)
        for group in selected:
            if group in planned:raise ValueError('Do not merge duplicate groups across attempts')
            h=health['groups'][group]
            if require_complete and (not h['all_attempted'] or h['runtime_alarm'] or h['worker_errors'] or h['drain_requested']):
                raise ValueError(f'Incomplete or unhealthy group {root}/{group}')
            planned[group]=h
        for path in sorted(root.glob('workers/*/episodes/*/result.json')):
            row=json.loads(path.read_text())
            if row['group'] in selected:rows.append(row)
        source=dict(root=str(root),plan_sha256=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest())
        reuse=reuse_provenance(root)
        if reuse:source['reuse']=reuse
        sources.append(source)
    if groups is not None and set(planned)!=set(groups):raise ValueError('Requested group is absent')
    keys=[(r['group'],r['setting'],r['task'],r['seed']) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate result rows')
    return rows,sources,planned


def analyze(rows):
    report=dict(groups={},comparisons=[],tasks={})
    groups=sorted({r['group'] for r in rows})
    for group in groups:
        report['groups'][group]={};report['tasks'][group]={}
        for setting in ['clean','randomized']:
            rr=[r for r in rows if r['group']==group and r['setting']==setting]
            report['groups'][group][setting]=setting_summary(rr)
            report['tasks'][group][setting]={t:setting_summary([r for r in rr if r['task']==t]) for t in sorted({r['task'] for r in rr})}
    # Compare only groups drawn from the same frozen seed manifest and phase.
    for i,left in enumerate(groups):
        la=[r for r in rows if r['group']==left]
        for right in groups[i+1:]:
            rb=[r for r in rows if r['group']==right]
            if {r['phase'] for r in la}!={r['phase'] for r in rb}:continue
            for setting in ['clean','randomized']:
                for exclude in [False,True]:
                    if exclude and la[0]['phase']!='D':continue
                    aa=[r for r in la if r['setting']==setting and (not exclude or r['task'] not in C_TASKS)]
                    bb=[r for r in rb if r['setting']==setting and (not exclude or r['task'] not in C_TASKS)]
                    report['comparisons'].append(dict(a=left,b=right,setting=setting,exclude_c_tasks=exclude,**paired(aa,bb)))
    return report


def percent(value):return '—' if value is None else f'{100*value:.1f}%'


def interval(ci):return '—' if ci is None else f'[{100*ci[0]:.1f}, {100*ci[1]:.1f}]'


def write_report(out,rows,sources,health,decision=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    with (out/'episodes.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}));writer.writeheader();writer.writerows(rows)
    report=analyze(rows);report.update(sources=sources,health=health,decision=decision,episodes=len(rows))
    (out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    content=['# Paired exploratory evaluation','',
             'Target trajectory memory; BF16 vision FA2 / action eager; fixed-order MoE; H50, flow10; synchronous execution with no smoothing or fusion.',
             'Clean-only training. These paired, expert-prefiltered runs are not the official 10,000-episode evaluation.','',
             '| Group | Setting | Success / valid | Rate [95% CI] | Invalid / runtime error | History inference use |',
             '| --- | --- | ---: | --- | ---: | ---: |']
    for group,settings in report['groups'].items():
        for setting,r in settings.items():
            content.append(f"| {group} | {setting} | {r['successes']}/{r['valid']} | {percent(r['success_rate'])} {interval(r['ci'])} | {r['invalid_env']} / {r['runtime_error']} | {r['history_inferences']}/{r['total_inferences']} |")
    content+=['','| A − B | Setting | Tasks excluded | Paired n | Difference [95% CI], pp | Exact McNemar p |',
              '| --- | --- | --- | ---: | --- | ---: |']
    for r in report['comparisons']:
        if not r['n']:continue
        content.append(f"| {r['a']} − {r['b']} | {r['setting']} | {'C six' if r['exclude_c_tasks'] else 'none'} | {r['n']} | {100*r['delta']:+.1f} {interval(r['delta_ci'])} | {r['mcnemar_exact_p']:.5g} |")
    content+=['','1000 pooled paired task-seed bootstrap draws, seed20261017; task-stratified sensitivity intervals remain in JSON. '+
              'Non-significance means no detected degradation, not proven non-inferiority. All statuses and denominators remain in episodes.csv.']
    for source in sources:
        reuse=source.get('reuse')
        if reuse:
            content+=['',f"Reused evidence: {reuse['counts']['prior_valid']} previously completed valid episodes + "
                      f"{reuse['counts']['fixed_fill']} frozen missing-episode fills. "+reuse['source_rule']+'. '+
                      reuse['timeout_interpretation']+' Original result bytes and paths are retained and reverified.']
    if decision:content+=['','```json',json.dumps(decision,indent=2),'```']
    (out/'README.md').write_text('\n'.join(content)+'\n')
    return report


def dependency(rows,history_label,control_label,k):
    def subset(model,mode,setting):
        return [r for r in rows if r['model']==model and r['k']==k and r['history_mode']==mode and r['setting']==setting]
    report=dict(k=k,comparisons=[],warning=False)
    expected={(task,i) for task in C_TASKS for i in range(10,30)}
    for mode in ['off','shuffle']:
        for setting in ['clean','randomized']:
            aa=subset(history_label,mode,setting);bb=subset(control_label,'normal',setting);hh=subset(history_label,'normal',setting)
            for rr in [aa,bb,hh]:
                if len(rr)!=120 or {(r['task'],r['episode_index']) for r in rr}!=expected:
                    raise ValueError('Dependency diagnostics require all frozen episodes attempted')
            versus_control=paired(aa,bb);versus_history=paired(aa,hh)
            warning=dependency_warning(versus_control)
            report['warning']|=warning
            report['comparisons'].append(dict(mode=mode,setting=setting,versus_control=versus_control,
                                             versus_history=versus_history,warning=warning))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',action='append',required=True)
    p.add_argument('--group',action='append');p.add_argument('--output',required=True)
    p.add_argument('--progress',action='store_true');p.add_argument('--select',action='store_true')
    p.add_argument('--history-label',default='history10k');p.add_argument('--control-label',default='control10k')
    p.add_argument('--initial-selection');p.add_argument('--dependency-k',type=int)
    a=p.parse_args();rows,sources,health=collect(a.root,a.group,not a.progress)
    decision=None
    if a.select:
        if a.initial_selection:
            initial=json.loads(Path(a.initial_selection).read_text())['decision']
            decision=select_k10_extension(rows,a.history_label,a.control_label,initial)
        else:decision=select_k(rows,a.history_label,a.control_label)
    if a.dependency_k:
        if decision:raise ValueError('Select k before dependency evaluation')
        decision=dependency(rows,a.history_label,a.control_label,a.dependency_k)
    report=write_report(a.output,rows,sources,health,decision)
    print(json.dumps(dict(episodes=report['episodes'],groups=report['groups'],decision=decision),indent=2))
