"""Registered combined-baseline fallback: A, inapplicable B, k37 review, C.

This controller neither substitutes seeds nor modifies an existing result. An
infrastructure/coverage stop returns control for diagnosis and a fresh rerun.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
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
    nodes = Path(a.nodes).resolve() if a.nodes else root/'nodes.json'
    code = Path(__file__).resolve().parents[1]
    existing = [Path(x).resolve() for x in a.pilot_exports]
    first_plan = json.loads((root/'A-jobs.json').read_text())
    _, missing = validate_plan(first_plan, existing, require_complete=False)
    # Pilot must have drained before this controller owns the same GPUs.
    if any(not json.loads(p.read_text())['controller_complete'] for p in existing):
        raise ValueError('Pilot has not released all workers')
    plan_remaining = root/'A-remaining-dispatched.json'
    write(plan_remaining, missing)
    launch(plan_remaining, nodes, root/'A-main', code)
    status = watch(root/'A-jobs.json', [root/'A-main'], root/'A-watch', existing)
    if status['action'] != 'COMPLETE':
        write(root/'campaign_stopped.json',dict(phase='A',status=status));return
    exports = list(map(Path,status['exports']))
    rows,_ = validate_plan(first_plan,exports)
    summarize(exports, root/'A-report')
    selected = choose(rows,[c for c in cells('A',rtc=False) if c['condition']=='combined'],
                      reference_k=None,allow_risk=True)
    write(root/'A-selection.json',selected)
    write(root/'B-report.json',dict(status='NOT_APPLICABLE',reason='RTC failed real-pair hard gate; no guidance hyperparameters in combined condition',selection=selected))
    cfg = selected['selected']
    review_plan = generate_jobs('B1',cells('review',selected=cfg,rtc=False),'review','8k',20)
    write(root/'review-jobs.json',review_plan)
    launch(root/'review-jobs.json',nodes,root/'review',code)
    status = watch(root/'review-jobs.json',[root/'review'],root/'review-watch')
    if status['action']!='COMPLETE':
        write(root/'campaign_stopped.json',dict(phase='review',status=status));return
    review_exports = list(map(Path,status['exports']))
    review_rows,_ = validate_plan(review_plan,review_exports)
    exports += review_exports
    summarize(exports,root/'review-report')
    decision = registered_review(rows+review_rows,cfg)
    write(root/'review-selection.json',decision)
    if decision['selected'] is None:
        write(root/'campaign_stopped.json',dict(phase='clean_gate',reason='No combined configuration passes registered clean gate; do not start full C',decision=decision));return
    cfg = decision['selected']
    all_c_exports=[]
    for checkpoint in ('8k','7k','9k'):
        plan=generate_jobs('B1',cells('C',selected=cfg,rtc=False),'C',checkpoint,10,all_tasks=True)
        write(root/f'C-{checkpoint}-jobs.json',plan)
        launch(root/f'C-{checkpoint}-jobs.json',nodes,root/f'C-{checkpoint}',code)
        status=watch(root/f'C-{checkpoint}-jobs.json',[root/f'C-{checkpoint}'],root/f'C-{checkpoint}-watch')
        if status['action']!='COMPLETE':
            write(root/'campaign_stopped.json',dict(phase='C-'+checkpoint,status=status));return
        completed=list(map(Path,status['exports']))
        validate_plan(plan,completed)
        # 8k interim report is written BEFORE any 7k/9k dispatch.
        summarize(completed,root/f'C-{checkpoint}-report')
        all_c_exports+=completed
    summarize(all_c_exports,root/'C-all-report')
    write(root/'simulation_complete.json',dict(time=datetime.now(timezone.utc).isoformat(),
        config=cfg,C_reports=[str(root/f'C-{k}-report') for k in ('8k','7k','9k')],
        classification='Video review and category report still required; simulation completion is not final task delivery'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--campaign',required=True)
    p.add_argument('--nodes')
    p.add_argument('--pilot-exports',nargs='+',required=True)
    run(p.parse_args())
