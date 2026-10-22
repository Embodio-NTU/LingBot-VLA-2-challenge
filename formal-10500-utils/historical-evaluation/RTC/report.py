"""Export auditable episode rows and preregistered paired stage summaries."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from RTC.statistics import paired_summary, success_summary, clean_gate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label(row):
    name = f'{row["condition"]}_k{row["k"]}'
    if row['condition'] == 'rtc':
        name += f'_b{row["beta"]:g}_a{row["alpha"]:g}_d{row["d"]}'
    return name


def mean(values):
    return float(np.mean(values)) if values else None


def quantiles(values):
    return (dict(n=len(values), median=float(np.median(values)),
                 p95=float(np.quantile(values,.95)), max=float(np.max(values)))
            if values else dict(n=0, median=None, p95=None, max=None))


def export_node(run):
    """Read only; no requirement to rewrite incomplete/error episode artifacts."""
    run = Path(run)
    planned = json.loads((run/'jobs.json').read_text())
    rows, numbers = [], defaultdict(list)
    nonfinite, step_counts = defaultdict(int), defaultdict(int)
    completed_indices = set()
    for result in sorted(run.glob('jobs/*/result.json')):
        r = json.loads(result.read_text())
        i = int(result.parent.name)
        if not 0 <= i < len(planned) or any(r[k] != v for k,v in planned[i].items()):
            raise ValueError('Episode differs from frozen job manifest')
        if i in completed_indices:
            raise ValueError('Duplicate result')
        completed_indices.add(i)
        meta = r.get('metadata', {})
        row = {k:r.get(k) for k in ('stage','checkpoint','condition','k','beta','alpha','d',
            'task','setting','seed','episode_index','status','success','hostname','job_dir',
            'case_sha256','seed_manifest_sha256','episode_steps','num_inference_calls',
            'nonfinite','error','wall_time_s')}
        row.update(group=label(r), source_result=str(result), source_sha256=sha(result),
            boundary_mean=mean(r.get('boundary_rmse', [])),
            overlap_mean=mean(r.get('overlap_rmse', [])),
            inference_mean_s=mean(r.get('inference_seconds', [])),
            inference_total_s=sum(r.get('inference_seconds', [])),
            sample_mean_s=mean(r.get('sample_seconds', [])),
            gripper_switches=sum(r.get('gripper_switches', [])),
            gripper_total_variation=sum(r.get('gripper_total_variation', [])),
            executed_counts=r.get('executed_counts', []),
            code_sha256=meta.get('code_sha256'), norm_sha256=meta.get('norm_sha256'),
            checkpoint_proofs_sha256=meta.get('checkpoint_proofs_sha256'),
            gpu=meta.get('gpu'), precision=meta.get('precision'),
            vision_attention=meta.get('vision_attention'),
            classification_version=None, failure_class=None)
        rows.append(row)
        prefix='/'.join((r['checkpoint'], label(r), r['setting']))
        for p in sorted(result.parent.glob('artifacts/inference/*.json')):
            diagnostic=json.loads(p.read_text())['diagnostics']
            for step in diagnostic['steps']:
                if not np.isfinite(step['ratio']):
                    raise ValueError(f'Nonfinite ratio in {p}')
                for suffix in ('all',str(step['step'])):
                    key=prefix+'/'+suffix
                    numbers[key].append(step['ratio'])
                    nonfinite[key]+=sum(n for counts in step['finite'].values() for n in counts.values())
                    step_counts[key]+=1
    return dict(run=str(run), jobs_sha256=sha(run/'jobs.json'),
                expected=len(planned), completed=len(rows),
                missing_indices=sorted(set(range(len(planned)))-completed_indices),
                controller_complete=json.loads((run/'complete.json').read_text()) if (run/'complete.json').exists() else None,
                rows=rows, numerical_values=numbers, nonfinite_counts=nonfinite)


def summarize(exports, output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    rows=[];numbers=defaultdict(list);nonfinite=defaultdict(int)
    sources=[]
    for f in map(Path,exports):
        data=json.loads(f.read_text());sources.append(dict(path=str(f),sha256=sha(f),
            expected=data['expected'],completed=data['completed'],missing_indices=data['missing_indices']))
        rows.extend(data['rows'])
        for k,v in data['numerical_values'].items():numbers[k].extend(v)
        for k,v in data['nonfinite_counts'].items():nonfinite[k]+=v
    if not rows:raise ValueError('No completed episodes')
    # Duplicate episode/condition results must be handled through explicit
    # whole-group rerun selection, never silently keep-last.
    keys=[(r['checkpoint'],r['group'],r['task'],r['setting'],r['seed']) for r in rows]
    if len(set(keys)) != len(keys):raise ValueError('Duplicate condition episodes across exports')
    with (out/'episodes.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    cells=defaultdict(list)
    for r in rows:
        cells[(r['checkpoint'],r['setting'],r['group'])].append(r)
        cells[('all_checkpoints',r['setting'],r['group'])].append(r)
    summaries={};comparisons={}
    for (ckpt,setting,group),values in sorted(cells.items()):
        key='/'.join((ckpt,setting,group))
        stats=success_summary(values)
        denominator=stats['counts']['valid']+stats['counts']['runtime_error']
        stats.update(runtime_error_rate=stats['counts']['runtime_error']/denominator if denominator else None,
                     runtime_error_threshold_evaluable=ckpt!='all_checkpoints' and denominator>=200,
                     runtime_error_stop=ckpt!='all_checkpoints' and denominator>=200 and stats['counts']['runtime_error']/denominator>.02,
                     gpu_hours=sum(r['wall_time_s'] for r in values)/3600,
                     boundary_mean=mean([r['boundary_mean'] for r in values if r['boundary_mean'] is not None]),
                     inference_mean_s=mean([r['inference_mean_s'] for r in values if r['inference_mean_s'] is not None]),
                     calls_mean=mean([r['num_inference_calls'] for r in values]),
                     gripper_switches_mean=mean([r['gripper_switches'] for r in values]))
        summaries[key]=stats
        for (other_ckpt,other_setting,reference),baseline in sorted(cells.items()):
            if (ckpt,setting)!=(other_ckpt,other_setting) or group==reference:continue
            comparison={m:paired_summary(values,baseline,m) for m in
                ('success','boundary_mean','overlap_mean','gripper_switches','num_inference_calls','inference_total_s')}
            comparison['clean_gate_vs_original37']=(clean_gate(comparison['success'])
                if setting=='clean' and reference=='original_k37' else None)
            comparisons[key+'__vs__'+reference]=comparison
    report=dict(sources=sources, complete=all(not s['missing_indices'] for s in sources),
        summaries=summaries,comparisons=comparisons,
        numerical={k:dict(**quantiles(v),nonfinite_count=nonfinite[k]) for k,v in sorted(numbers.items())},
        bootstrap=1000,rng=20261017,task_weighting='equal',
        note='Exploratory paired seeds. Clean CI overlapping zero means no degradation detected, not noninferiority. GPU hours are episode sums, excluding idle/server startup.')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# RTC progress report','',f'Complete: {report["complete"]}. Episodes: {len(rows)}.','',
           '| Checkpoint / setting / condition | Success | 95% CI | Valid / invalid / runtime |',
           '| --- | ---: | --- | --- |']
    for key,v in summaries.items():
        point='NA' if v['estimate'] is None else f'{100*v["estimate"]:.2f}%'
        ci='NA' if v['ci95'] is None else ' / '.join(f'{100*x:.2f}%' for x in v['ci95'])
        c=v['counts'];lines.append(f'| {key} | {point} | {ci} | {c["valid"]} / {c["invalid_env"]} / {c["runtime_error"]} |')
    lines.extend(['','Paired differences, exact McNemar, exclusions and numerical summaries are in report.json. Each episode appears once in episodes.csv.', '',report['note']])
    (out/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('export');e.add_argument('--run',required=True);e.add_argument('--output',required=True)
    s=sub.add_parser('summarize');s.add_argument('--exports',nargs='+',required=True);s.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='export':
        with Path(a.output).open('x') as f:json.dump(export_node(a.run),f)
    else:summarize(a.exports,a.output)
