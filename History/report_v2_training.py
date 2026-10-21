"""Dual-injection, perturbation and fixed-probe training evidence."""
import json
from pathlib import Path

import numpy as np

from History.quick_report import probe_rows


def effective_history(attempts):
    rows={}
    for attempt in attempts:
        rows={identity:row for identity,row in rows.items() if identity[1]<=attempt['resume_step']}
        for path in (Path(attempt['run'])/'output').glob('history_rank*.jsonl'):
            rank=int(path.stem.removeprefix('history_rank'))
            for line in path.read_text().splitlines():
                row=json.loads(line);rows[rank,row['step']]=row
    return rows


def aggregate(ranks):
    micro=[batch for rank in ranks for batch in rank['micro_batches']]
    result=dict(step=ranks[0]['step'],updates=ranks[0]['updates'],ranks=len(ranks))
    fields=sorted({name for batch in micro for name in batch if name.startswith('history/')})
    for field in fields:
        if any(field not in batch for batch in micro):raise ValueError('Missing microbatch residual metric')
        if field.endswith(('_active_mean','bf16_unchanged_active_fraction')):
            prefix=field.split('residual_',1)[0] if 'residual_' in field else field.split('bf16_',1)[0]
            weights=np.array([batch[prefix+'active_fraction'] for batch in micro])
            result[field]=float(np.average([batch[field] for batch in micro],weights=weights)) if weights.sum() else 0.
        else:result[field]=float(np.mean([batch[field] for batch in micro]))
    for injection in ('state','action'):
        result[injection+'_gate']=float(np.mean([rank['gates'][injection] for rank in ranks]))
    totals={}
    histogram=np.zeros(11,dtype=np.int64)
    for batch in micro:
        values=batch['augmentation']
        for name,value in values.items():
            if isinstance(value,int):totals[name]=totals.get(name,0)+value
        histogram+=np.asarray(values.get('valid_frame_histogram',[0]*11))
    rates={}
    for name,numerator,denominator in (
        ('whole_dropout','whole_dropout_samples','eligible_samples'),('scale','scale_triggered','candidates'),
        ('frame_drop','dropped_slots','valid_slots_before_drop'),('oscillation_requested','oscillation_requested','candidates'),
        ('oscillation_applied','oscillation_applied','candidates'),('pause_requested','pause_requested','candidates'),
        ('pause_applied','pause_applied','candidates')):
        count=totals.get(denominator,0)
        rates[name]=totals.get(numerator,0)/count if count else None
    result.update(augmentation_totals=totals,augmentation_rates=rates,valid_frame_histogram=histogram.tolist())
    return result


def low_residuals(rows,label):
    return [dict(arm=label,step=row['step'],injection=injection,ratio=row[f'history/{injection}_residual_ratio_mean'])
        for row in rows if row['updates']>=300 for injection in ('state','action')
        if row[f'history/{injection}_residual_ratio_mean']<.005]


def write(out,states,metrics):
    import matplotlib.pyplot as plt
    report=dict(arms={},uniform_probes={},probe_errors={},offline_probe_runs={},action_loss_ratios=[],low_residual_after300=[])
    figure,axes=plt.subplots(3,2,figsize=(14,12),constrained_layout=True)
    for label,state in states.items():
        rows=effective_history(state['attempts'])
        steps=sorted({identity[1] for identity in rows})
        aggregated=[]
        for step in steps:
            ranks=[rows[rank,step] for rank in range(8) if (rank,step) in rows]
            if len(ranks)==8 and all('gates' in row for row in ranks):aggregated.append(aggregate(ranks))
        report['arms'][label]=aggregated
        if aggregated:
            for injection,column in (('state',0),('action',1)):
                for suffix,description in (('mean','all'),('active_mean','active')):
                    axes[0,column].plot([row['step'] for row in aggregated],
                        [row[f'history/{injection}_residual_ratio_{suffix}'] for row in aggregated],label=label+' '+description)
                axes[0,column].plot([row['step'] for row in aggregated],
                    [row[f'history/{injection}_residual_centered_ratio_active_mean'] for row in aggregated],label=label+' active centered')
                axes[1,column].plot([row['step'] for row in aggregated],[row[injection+'_gate'] for row in aggregated],label=label+' gate')
                axes[2,column].plot([row['step'] for row in aggregated],
                    [row[f'history/{injection}_bf16_unchanged_active_fraction'] for row in aggregated],label=label+' active')
            report['low_residual_after300'].extend(low_residuals(aggregated,label))
        uniform={}
        report['uniform_probes'][label]=[]
        report['offline_probe_runs'][label]=state.get('offline_probe_index',{}).get('runs',[])
        try:
            for row in probe_rows(state):
                if row['cohort']=='uniform':uniform.setdefault(row['step'],[]).append(row)
            for step,rows in sorted(uniform.items()):
                if len(rows)!=8 or {row['rank'] for row in rows}!=set(range(8)):raise ValueError('Incomplete uniform probe')
                if sum(len(row['action_losses']) for row in rows)!=128:raise ValueError('Uniform probe needs all128 samples')
                report['uniform_probes'][label].append(dict(step=step,n=sum(len(row['action_losses']) for row in rows),
                    mean_action_loss=float(np.mean([value for row in rows for value in row['action_losses']]))))
            expected={step for step in (8500,9000) if step in metrics.get(label,{})}
            if expected-set(uniform):raise ValueError('Uniform checkpoint probes unavailable at '+str(sorted(expected-set(uniform))))
        except Exception as error:
            report['probe_errors'][label]=dict(error=repr(error),index=state.get('offline_probe_index'))
        for attempt_index,attempt in enumerate(state['attempts']):
            path=Path(attempt['run'])/'output/perturbation_examples.json'
            if not path.exists():continue
            example=json.loads(path.read_text());original=np.asarray(example['original'])
            details=example['perturbed'];perturbed=np.asarray(details['raw']);offsets=np.asarray(details['offsets'])
            valid=np.asarray(details['valid'])
            fig,plots=plt.subplots(min(4,len(original)),3,figsize=(14,10),squeeze=False,constrained_layout=True)
            nominal=np.array([0,3,6,9,12,18,24,36,48,72,96])
            for sample,columns in enumerate(plots):
                for axis,dimensions in zip(columns,((0,1,2,3,4,5),(7,8,9,10,11,12),(6,13))):
                    for dimension in dimensions:
                        axis.plot(-nominal,original[sample,:,dimension],alpha=.5,linestyle='--')
                        axis.plot(-np.r_[0,offsets[sample][valid[sample]]],
                            np.r_[perturbed[sample,0,dimension],perturbed[sample,1:,dimension][valid[sample]]],label=str(dimension))
                    axis.set_xlabel('Relative executed step');axis.set_title(f'example{sample}; dashed=original')
                    axis.grid(alpha=.2)
            fig.savefig(out/f'{label}_perturbations_{attempt_index}.png',dpi=140);plt.close(fig)
    for injection,column in (('State',0),('Action',1)):
        axes[0,column].set_title(injection+' residual / original token norm')
        axes[1,column].set_title(injection+' gate')
        axes[2,column].set_title(injection+' BF16 unchanged elements')
    for axis in axes.flat:
        axis.set_xlabel('Global step');axis.grid(alpha=.2)
        if axis.lines:axis.legend(fontsize=8)
    figure.savefig(out/'dual_injection_curves.png',dpi=140);plt.close(figure)
    fig,plots=plt.subplots(1,2,figsize=(13,4),constrained_layout=True)
    for label,rows in report['uniform_probes'].items():
        plots[0].plot([row['step'] for row in rows],[row['mean_action_loss'] for row in rows],label=label)
    plots[0].set_title('Fixed uniform128 action loss')
    if 'history' in metrics and 'control' in metrics:
        for step in sorted(set(metrics['history'])&set(metrics['control'])):
            numerator=metrics['history'][step]['vla_loss'];denominator=metrics['control'][step]['vla_loss']
            report['action_loss_ratios'].append(dict(step=step,ratio=numerator/denominator if denominator>0 else None))
        plots[1].plot([row['step'] for row in report['action_loss_ratios']],[row['ratio'] for row in report['action_loss_ratios']])
    plots[1].set_title('History/control action loss')
    for axis in plots:
        axis.set_xlabel('Global step');axis.grid(alpha=.2)
    if plots[0].lines:plots[0].legend()
    fig.savefig(out/'uniform_probe_curves.png',dpi=140);plt.close(fig)
    (out/'v2_training.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'README.md').open('a') as stream:
        stream.write('\n## Dual injection diagnostics\n\n![Residuals](dual_injection_curves.png)\n\n![Fixed uniform probes](uniform_probe_curves.png)\n\n')
        stream.write('Gates start at0.05; W is normally initialized. Active means exclude strict bypass. Centered ratios measure variation across samples. BF16 equality measures rounding, not action equality.\n\n')
        stream.write(f"Injection-step observations after300 with mean residual ratio below0.5%: {len(report['low_residual_after300'])}. Each injection is checked separately. Threshold is diagnostic, not a target to force.\n")
        stream.write('Fixed probes run offline only at saved8500/9000 checkpoints. Missing or failed diagnostics do not stop training.\n')
        for label,error in report['probe_errors'].items():stream.write(label+' probe unavailable: '+error['error']+'\n')
    return report
