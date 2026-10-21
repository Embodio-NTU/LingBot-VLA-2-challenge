"""Monitor frozen queues without changing seeds, results or running episodes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_if_complete(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):
        return None


def group_health(rows,planned):
    counts=Counter(r['status'] for r in rows)
    if set(counts)-{'valid','invalid_env','runtime_error'}:
        raise ValueError(f'Unknown episode status: {counts}')
    denominator=counts['valid']+counts['runtime_error']
    rate=counts['runtime_error']/denominator if denominator else None
    return dict(planned=planned,attempted=len(rows),statuses=dict(counts),
                runtime_denominator=denominator,runtime_error_rate=rate,
                runtime_alarm=denominator>=200 and rate>.02,
                all_attempted=len(rows)==planned,
                errors=[{k:r.get(k) for k in ['task','setting','seed','status','failure_stage','error','job_dir']}
                        for r in rows if r['status']!='valid'])


def snapshot(root):
    root=Path(root)
    plan=json.loads((root/'plan.json').read_text())
    expected={}
    states={}
    worker_errors={}
    rows=[]
    for name,spec in plan['workers'].items():
        for job in spec['jobs']:
            key=(job['group'],job['task'],job['setting'],job['seed'])
            if key in expected:raise ValueError(f'Duplicate planned episode {key}')
            expected[key]=job
        state=load_if_complete(root/'workers'/name/'status.json')
        states[name]=state
        if state and state['state']=='infrastructure_error':
            for group in {j['group'] for j in spec['jobs']}:
                worker_errors.setdefault(group,[]).append(dict(worker=name,error=state.get('error')))
        for path in sorted((root/'workers'/name/'episodes').glob('*/result.json')):
            row=load_if_complete(path)
            if row is not None:rows.append(row)
    seen=set()
    for row in rows:
        key=(row['group'],row['task'],row['setting'],row['seed'])
        if key not in expected:raise ValueError(f'Unplanned episode {key}')
        if key in seen:raise ValueError(f'Duplicate result {key}')
        seen.add(key)
    groups={}
    for group in sorted({key[0] for key in expected}):
        groups[group]=group_health([r for r in rows if r['group']==group],
                                   sum(key[0]==group for key in expected))
        groups[group]['worker_errors']=worker_errors.get(group,[])
        groups[group]['drain_requested']=(root/'drain_groups'/group).exists()
    return dict(time_utc=utc(),root=str(root),groups=groups,workers=states,
                all_workers_terminal=all(s and s['state'] in ('complete','drained','infrastructure_error') for s in states.values()),
                all_attempted=len(rows)==len(expected))


def main(a):
    root=Path(a.root).resolve();output=Path(a.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    alerted=set()
    while True:
        state=snapshot(root)
        for group,health in state['groups'].items():
            if not (health['runtime_alarm'] or health['worker_errors']):continue
            if group in alerted:continue
            event=dict(time_utc=utc(),group=group,reason='runtime_error_rate_above_2pct' if health['runtime_alarm'] else 'worker_infrastructure_error',
                       health=health,action='drain_after_current_episode; diagnose; rerun_entire_group_in_new_timestamped_directory')
            with (output/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            if a.drain:
                folder=root/'drain_groups';folder.mkdir(exist_ok=True)
                try:
                    with (folder/group).open('x') as f:f.write(json.dumps(event,indent=2)+'\n')
                except FileExistsError:pass
            alerted.add(group)
        temp=output/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(output/'status.json')
        if a.once or state['all_workers_terminal']:break
        time.sleep(a.interval)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--drain',action='store_true');parser.add_argument('--once',action='store_true')
    parser.add_argument('--interval',type=int,default=30)
    main(parser.parse_args())
