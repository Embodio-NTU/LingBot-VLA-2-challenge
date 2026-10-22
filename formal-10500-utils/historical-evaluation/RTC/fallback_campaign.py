"""Registered combined-baseline fallback: A, inapplicable B, k37 review, C.

This controller neither substitutes seeds nor modifies an existing result. An
infrastructure/coverage stop returns control for diagnosis and a fresh rerun.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess

from RTC.collect import validate_plan
from RTC.dispatch import launch
from RTC.progress import watch
from RTC.report import summarize, label
from RTC.select import choose
from RTC.stages import V1_SHA256, cells
from RTC.statistics import paired_summary


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2)


def frozen(path,value):
    """Resume reuses identical decisions; it never replaces a prior artifact."""
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text())!=value:
            raise ValueError(f'Existing frozen artifact differs: {path}')
    else:write(path,value)


def stage(root,name,plan,nodes,code,fixed=(),attempt=None):
    if attempt is not None and not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*',attempt):
        raise ValueError('Attempt must be a plain directory suffix')
    dispatch=root/(name+'-'+attempt if attempt else name)
    if not (dispatch/'dispatch.json').exists():
        launch(plan,nodes,dispatch,code)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    return watch(plan,[dispatch],root/(name+'-watch-'+stamp),fixed)


def stopped(root,value):
    path=root/'campaign_stopped.json'
    if path.exists():
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        path=root/('campaign_stopped-'+stamp+'.json')
    write(path,value)


def stage_report(exports,root,name):
    # A resumed report uses a fresh directory; original reports remain intact.
    output=root/name
    if output.exists():
        output=root/(name+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    summarize(exports,output)
    return output


def budget(exports,expected):
    rows=[r for p in exports for r in json.loads(Path(p).read_text())['rows']]
    hours=sum(r['wall_time_s'] for r in rows)/3600
    return dict(completed=len(rows),expected=expected,episode_gpu_hours=hours,
        projected_gpu_hours=hours*expected/len(rows) if rows else None,
        note='Episode sums exclude server startup/idle; partial completion can be success-biased.')


def generate_jobs(host, groups, stage, checkpoint, count, all_tasks=False):
    # Only small JSON metadata returns through the development host.
    source = Path(__file__).with_name('stages.py').read_text().split("if __name__=='__main__':")[0]
    source += ('\nprint(json.dumps(jobs('+repr('/mnt/cyh/lingbot-shared-seeds/20261019T194525Z')+
               ','+repr(V1_SHA256)+','+repr(groups)+',stage='+repr(stage)+
               ',checkpoint='+repr(checkpoint)+',count='+repr(count)+
               (',tasks=None' if all_tasks else '')+')))\n')
    return json.loads(subprocess.check_output(['ssh',host,'python3 -'],input=source.encode()))


def registered_review(rows, selected):
    """Apply the predeclared k35→37 rule after checking each candidate's clean gate."""
    at37 = dict(selected, k=37)
    candidates = [selected] if selected['k'] == 37 else [selected, at37]
    evidence = choose(rows, candidates, reference_k=37)
    if evidence['selected'] is None:
        return evidence
    eligible = {e['group']:e for e in evidence['evidence'] if e['clean_pass']}
    if selected['k'] == 35 and label(selected) in eligible and label(at37) in eligible:
        a = [r for r in rows if r['group'] == label(selected) and r['setting'] == 'randomized']
        b = [r for r in rows if r['group'] == label(at37) and r['setting'] == 'randomized']
        diff = paired_summary(a,b)
        evidence['k35_vs_k37'] = diff
        if diff['ci95'][0] <= 0:
            evidence.update(selected=at37, selected_group=label(at37),
                            reason='K35_HAS_NO_SIGNIFICANT_RANDOMIZED_ADVANTAGE_CONVERGE_37')
    return evidence


def run(a):
    root = Path(a.campaign).resolve()
    closed = root/'CAMPAIGN_CLOSED.json'
    if closed.exists():
        print(json.dumps(dict(action='CAMPAIGN_CLOSED', record=str(closed))), flush=True)
        return
    hold = root/'USER_REVIEW_HOLD.json'
    if hold.exists():
        print(json.dumps(dict(action='USER_REVIEW_HOLD', record=str(hold),
                              reason='User owns visual assessment and stage approval; no automatic launch')),
              flush=True)
        return
    nodes = Path(a.nodes).resolve() if a.nodes else root/'nodes.json'
    code = Path(__file__).resolve().parents[1]
    existing = [Path(x).resolve() for x in a.pilot_exports]
    first_plan = json.loads((root/'A-jobs.json').read_text())
    _, missing = validate_plan(first_plan, existing, require_complete=False)
    # Pilot must have drained before this controller owns the same GPUs.
    if any(not json.loads(p.read_text())['controller_complete'] for p in existing):
        raise ValueError('Pilot has not released all workers')
    plan_remaining = root/'A-remaining-dispatched.json'
    frozen(plan_remaining, missing)
    if not (root/'A-main/dispatch.json').exists():
        launch(plan_remaining,nodes,root/'A-main',code)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    status = watch(root/'A-jobs.json', [root/'A-main'], root/('A-watch-'+stamp), existing)
    if status['action'] != 'COMPLETE':
        stopped(root,dict(phase='A',status=status));return
    exports = list(map(Path,status['exports']))
    rows,_ = validate_plan(first_plan,exports)
    stage_report(exports,root,'A-report')
    selected = choose(rows,[c for c in cells('A',rtc=False) if c['condition']=='combined'],
                      reference_k=None,allow_risk=True)
    frozen(root/'A-selection.json',selected)
    frozen(root/'B-report.json',dict(status='NOT_APPLICABLE',reason='RTC failed real-pair hard gate; no guidance hyperparameters in combined condition',selection=selected))
    cfg = selected['selected']
    review_plan = generate_jobs('B1',cells('review',selected=cfg,rtc=False),'review','8k',20)
    frozen(root/'review-jobs.json',review_plan)
    status = stage(root,'review',root/'review-jobs.json',nodes,code,
                   attempt=a.review_attempt)
    if status['action']!='COMPLETE':
        stopped(root,dict(phase='review',status=status));return
    review_exports = list(map(Path,status['exports']))
    review_rows,_ = validate_plan(review_plan,review_exports)
    exports += review_exports
    stage_report(exports,root,'review-report')
    decision = registered_review(rows+review_rows,cfg)
    frozen(root/'review-selection.json',decision)
    if decision['selected'] is None:
        stopped(root,dict(phase='clean_gate',reason='No combined configuration passes registered clean gate; do not start full C',decision=decision));return
    cfg = decision['selected']
    all_c_exports=[]
    # Fallback-specific upper estimates scale only the A budget; B and seed-v2
    # are already inactive. No budget reduction can affect seeds or labels.
    budgets={'A':budget(exports[:len(exports)-len(review_exports)],len(first_plan)),
             'review':budget(review_exports,len(review_plan))}
    prior_over=budgets['A']['episode_gpu_hours']>(115*960/2160)*1.3 or budgets['review']['episode_gpu_hours']>32*1.3
    frozen(root/'pre-C-budget.json',dict(phases=budgets,upper_estimates_gpu_h=dict(A=115*960/2160,review=32,C=300),
        seed_v2='INACTIVE',B_grid='NOT_APPLICABLE',remove_attribution=prior_over))
    for checkpoint in ('8k','7k','9k'):
        groups=cells('C',selected=cfg,rtc=False)
        if prior_over:groups=[g for g in groups if g['condition']=='original' or g['k']==cfg['k']]
        plan=generate_jobs('B1',groups,'C',checkpoint,10,all_tasks=True)
        frozen(root/f'C-{checkpoint}-jobs.json',plan)
        status=stage(root,'C-'+checkpoint,root/f'C-{checkpoint}-jobs.json',nodes,code)
        if status['action']!='COMPLETE':
            stopped(root,dict(phase='C-'+checkpoint,status=status));return
        completed=list(map(Path,status['exports']))
        validate_plan(plan,completed)
        # 8k interim report is written BEFORE any 7k/9k dispatch.
        stage_report(completed,root,f'C-{checkpoint}-report')
        all_c_exports+=completed
        # After 8k all conditions and its interim report, apply the final budget
        # cut if extrapolated full C exceeds the registered upper estimate30%.
        if checkpoint=='8k':
            b=budget(completed,len(plan)*3)
            frozen(root/'C-8k-budget.json',b)
            upper=300+150*max(0,len(groups)-2)
            if b['projected_gpu_hours']>upper*1.3:
                prior_over=True
                main_projection=b['projected_gpu_hours']*2/len(groups)
                only8k=main_projection>300*1.3
                frozen(root/'C-budget-reduction.json',dict(
                    action='C_ONLY_8K' if only8k else 'C_MAIN_COMPARISON_ONLY',evidence=b,
                    projected_main_gpu_hours=main_projection,upper_full_gpu_hours=upper,
                    prior_steps=['seed_v2 inactive','B not applicable','C attribution removed for future dispatch']))
                if only8k:break
    stage_report(all_c_exports,root,'C-all-report')
    write(root/'simulation_complete.json',dict(time=datetime.now(timezone.utc).isoformat(),
        config=cfg,C_reports=[str(p) for p in sorted(root.glob('C-?k-report'))],
        classification='Video review and category report still required; simulation completion is not final task delivery'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--campaign',required=True)
    p.add_argument('--nodes')
    p.add_argument('--review-attempt')
    p.add_argument('--pilot-exports',nargs='+',required=True)
    a=p.parse_args()
    # The lock is local orchestration metadata, never a remote result file.
    with (Path(a.campaign)/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
