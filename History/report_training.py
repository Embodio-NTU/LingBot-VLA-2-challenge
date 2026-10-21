"""Immutable progress/final training evidence from complete per-step logs."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from History.train_watchdog import effective_metrics,complete_checkpoint,divergent


def jsonl(path):
    if not path.exists():return []
    rows=[]
    for line in path.read_text().splitlines():
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:continue
    return rows


def smooth(values,window=50):
    return np.array([np.mean(values[max(0,i-window+1):i+1]) for i in range(len(values))])


def csv_rows(path,rows):
    fields=sorted({k for row in rows for k in row})
    with path.open('x') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def fingerprints(attempts):
    parsed={}
    for a in attempts:
        parsed={k:v for k,v in parsed.items() if k[1]<=a['resume_step']}
        log=Path(a['log']).read_text(errors='replace')
        for rank,step,digest in re.findall(r'(?<!FULL_)BATCH_FINGERPRINT rank=(\d+) step=(\d+) sha256=([a-f0-9]+)',log):
            parsed[int(rank),int(step)]=digest
    return parsed


def main(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    states={label:json.loads(Path(path).read_text()) for label,path in (v.split('=',1) for v in a.status)}
    if getattr(a,'probe_index',None):
        from History.quick_report import attach_offline_probes
        states={label:attach_offline_probes(state,a.probe_index,label) for label,state in states.items()}
    metrics={label:effective_metrics(s['attempts']) for label,s in states.items()}
    report=dict(time_utc=datetime.now(timezone.utc).isoformat(),arms={},paired={},representation='target trajectory memory',
                clean_training_only=True,final=all(s['status'] in ('complete','history_abandoned') for s in states.values()))
    fig,ax=plt.subplots(3,2,figsize=(14,12),constrained_layout=True)
    for label,state in states.items():
        rr=[metrics[label][k] for k in sorted(metrics[label])];steps=[r['step'] for r in rr]
        csv_rows(out/(label+'_metrics.csv'),rr)
        if not rr:continue
        h=report['arms'][label]=dict(status=state['status'],first_step=min(steps),last_step=max(steps),steps=len(rr),
            finite=all(np.isfinite(r['loss']) for r in rr),
            steady_step_seconds_median=float(np.median([r['step_seconds'] for r in rr[-100:]])),
            final_100_loss=float(np.mean([r['loss'] for r in rr[-100:]])),checkpoints=[],attempts=state['attempts'],events=state['events'],
            provenance=state.get('provenance'))
        if state.get('provenance',{}).get('kind')=='reused_existing_baseline10k':
            cp=Path(state['checkpoint'])
            if complete_checkpoint(cp):
                h['checkpoints'].append(dict(path=str(cp),step=10000,
                    model_shards=len(list((cp/'model').glob('*.distcp'))),
                    optimizer_shards=len(list((cp/'optimizer').glob('*.distcp'))),extra_states=8,reused=True))
        for at in state['attempts']:
            for p in sorted((Path(at['run'])/'output/checkpoints').glob('global_step_*')):
                if complete_checkpoint(p):
                    h['checkpoints'].append(dict(path=str(p),step=int(p.name.split('_')[-1]),
                        model_shards=len(list((p/'model').glob('*.distcp'))),
                        optimizer_shards=len(list((p/'optimizer').glob('*.distcp'))),extra_states=8))
        for plot,field,title in [(ax[0,0],'loss','Total loss (50-step trailing mean)'),
                                 (ax[0,1],'vla_loss','Action loss (50-step trailing mean)'),
                                 (ax[1,0],'grad_norm','Joint gradient norm (50-step trailing mean)')]:
            plot.plot(steps,smooth([r[field] for r in rr]),label=label);plot.set_title(title)
        ax[1,1].plot(steps,[r['lr'] for r in rr],label=label);ax[1,1].set_title('Base learning rate')
        history={}
        for at in state['attempts']:
            history={k:v for k,v in history.items() if k[1]<=at['resume_step']}
            for rank in range(8):
                for row in jsonl(Path(at['run'])/'output'/f'history_rank{rank}.jsonl'):
                    history[rank,row['step']]=row
        if history:
            aggregated=[]
            for step in steps:
                ranks=[history[r,step] for r in range(8) if (r,step) in history]
                if len(ranks)!=8:continue
                micro=[m for r in ranks for m in r['micro_batches']]
                row=dict(step=step,ranks=8,output_weight_norm=ranks[0]['output_weight_norm'],history_lr=ranks[0]['lr'],
                         min_layer_grad_norm=min(v for r in ranks for v in r['grad_norms'].values()),
                         max_layer_grad_norm=max(v for r in ranks for v in r['grad_norms'].values()),
                         residual_ratio_mean=float(np.mean([m['history/residual_ratio_mean'] for m in micro])),
                         residual_ratio_micro_p95_mean=float(np.mean([m['history/residual_ratio_p95'] for m in micro])),
                         residual_ratio_max=max(m['history/residual_ratio_max'] for m in micro),
                         valid_fraction=float(np.mean([m['valid'] for m in micro])),
                         used_fraction=float(np.mean([m['used'] for m in micro])))
                aggregated.append(row)
            csv_rows(out/(label+'_history.csv'),aggregated)
            if aggregated:
                xs=[r['step'] for r in aggregated]
                ax[2,0].plot(xs,[r['residual_ratio_mean'] for r in aggregated],label=label+' mean incl bypass')
                ax[2,0].plot(xs,[r['residual_ratio_micro_p95_mean'] for r in aggregated],label=label+' mean micro P95',alpha=.6)
                ax[2,1].plot(xs,[r['output_weight_norm'] for r in aggregated],label=label)
                h['history_first']=aggregated[0];h['history_last']=aggregated[-1]
                h['gradient50']=[r for r in aggregated if r['step']==8050]
    ax[2,0].set_title('History residual / original state token norm')
    ax[2,1].set_title('History output projection weight norm')
    labels=list(states)
    for left in labels:
        for right in labels:
            if left>=right:continue
            lf=fingerprints(states[left]['attempts']);rf=fingerprints(states[right]['attempts'])
            shared=sorted(set(lf)&set(rf))
            report['paired'][left+'__'+right]=dict(batch_fingerprint_pairs=len(shared),
                batch_mismatches=[dict(rank=k[0],step=k[1]) for k in shared if lf[k]!=rf[k]])
    if 'history' in metrics and 'control' in metrics:
        report['divergent_windows']=divergent(metrics['history'],metrics['control'])
    for plot in ax.flat:
        plot.set_xlabel('Global step');plot.grid(alpha=.2)
        if plot.lines:plot.legend(fontsize=8)
    fig.savefig(out/'training_curves.png',dpi=140);fig.savefig(out/'training_curves.svg');plt.close(fig)
    (out/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'README.md').write_text('# Training '+('final evidence' if report['final'] else 'progress snapshot')+'\n\n'+
        ('Clean-only, target trajectory memory from 8k → 10k versus reused existing baseline10k. '+
         'Legacy control curves come from original TensorBoard events. Matching batch order/RNG is unverified; this is not an exactly paired stochastic continuation. '
         if any(s.get('provenance',{}).get('kind')=='reused_existing_baseline10k' for s in states.values()) else
         'Clean-only, original full 8k checkpoint → '+str(max(r['last_step'] for r in report['arms'].values()))+', target trajectory memory versus matched continuation. ')+
        'This report does not estimate policy success rates.\n\n![Curves](training_curves.png)\n\n'+
        '| Arm | Status | Step | Logged updates | Last ≤100 loss mean |\n| --- | --- | ---: | ---: | ---: |\n'+
        ''.join(f"| {label} | {r['status']} | {r['last_step']} | {r['steps']} | {r['final_100_loss']:.7f} |\n" for label,r in report['arms'].items())+
        '\nMicrobatch P95 values are averaged across ranks; they are not a global sample P95. '+
        'Residual means include strict-bypass examples. Per-step CSV and training.json preserve the evidence.\n')
    if any((Path(attempt['run'])/'output/fixed_probes_rank0.jsonl').exists() or
           any('gates' in row for row in jsonl(Path(attempt['run'])/'output/history_rank0.jsonl'))
           for state in states.values() for attempt in state['attempts']):
        from History.report_v2_training import write
        write(out,states,metrics)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--status',action='append',required=True,help='label=/absolute/status.json')
    p.add_argument('--output',required=True);p.add_argument('--probe-index');main(p.parse_args())
