"""Frozen quick-validation evidence and the conditional 9k-to12k decision."""
import argparse
import json
from pathlib import Path

import numpy as np

from History.evaluation.motion import paired_prefix
from History.evaluation.report import collect,dependency,write_report
from History.evaluation.statistics import BOOTSTRAP_SEED,clean_gate,key,paired,select_k


def clustered_mean(values,clusters):
    values=np.asarray(values,dtype=float)
    if len(values)!=len(clusters) or not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid paired continuous observations')
    identities=sorted(set(clusters))
    grouped=[values[np.array([cluster==identity for cluster in clusters])] for identity in identities]
    totals=np.array([group.sum() for group in grouped]);sizes=np.array([len(group) for group in grouped])
    draws=np.random.default_rng(BOOTSTRAP_SEED).integers(len(grouped),size=(1000,len(grouped)))
    boot=totals[draws].sum(1)/sizes[draws].sum(1)
    return dict(n=len(values),clusters=len(identities),mean=float(values.mean()),
        ci=np.quantile(boot,[.025,.975]).tolist(),bootstrap_replicates=1000,bootstrap_seed=BOOTSTRAP_SEED,
        bootstrap_unit='paired episode cluster')


def probe_rows(status):
    rows={}
    if 'offline_probe_index' in status:
        from History.probe_watchdog import effective_checkpoints
        index=status['offline_probe_index']
        selected=effective_checkpoints(status)
        for run in index.get('runs',[]):
            if run['arm']!=status['probe_arm'] or run['status']!='passed' or selected.get(run['step'])!=run['checkpoint']:
                continue
            output=Path(run['output'])
            if not json.loads((output/'result.json').read_text()).get('passed'):
                raise ValueError('Offline probe missing successful completion evidence')
            for path in sorted(output.glob('fixed_probes_rank*.jsonl')):
                for line in path.read_text().splitlines():
                    row=json.loads(line)
                    if row['step']!=run['step']:raise ValueError('Offline probe checkpoint step mismatch')
                    if not row.get('input_sha256') or row['loss_path']!='full_training_forward' or not row['eval_mode']:
                        raise ValueError('Offline probe violated frozen full-loss contract')
                    identity=(row['step'],row['cohort'],row['condition'],row['rank'])
                    if identity in rows:raise ValueError('Duplicate offline probe evidence')
                    rows[identity]=row
        return list(rows.values())
    for attempt in status['attempts']:
        rows={identity:row for identity,row in rows.items() if identity[0]<=attempt['resume_step']}
        for path in sorted((Path(attempt['run'])/'output').glob('fixed_probes_rank*.jsonl')):
            for line in path.read_text().splitlines():
                row=json.loads(line)
                identity=(row['step'],row['cohort'],row['condition'],row['rank'])
                if identity in rows:raise ValueError('Duplicate fixed probe evidence')
                rows[identity]=row
    return list(rows.values())


def attach_offline_probes(status,path,arm):
    try:
        index=json.loads(Path(path).read_text())
    except Exception as error:
        index=dict(runs=[],errors=[dict(error=repr(error),path=str(path))])
    return dict(status,offline_probe_index=index,probe_arm=arm)


def available_probe_analysis(status):
    try:
        report=probe_analysis(probe_rows(status))
        report['available']=True
    except Exception as error:
        report=dict(available=False,signal=False,steps={},growth={},error=repr(error),
            rule='Unavailable diagnostics cannot trigger the probe continuation signal')
    report['offline_errors']=status.get('offline_probe_index',{}).get('errors',[])
    report['failed_runs']=[run for run in status.get('offline_probe_index',{}).get('runs',[]) if run['status']=='failed']
    return report


def probe_analysis(rows,steps=(8500,9000)):
    report=dict(steps={},growth={},signal=False)
    differences={}
    signatures={}
    for step in steps:
        conditions={condition:{} for condition in ('normal','off','other_episode','oscillation')}
        for condition in conditions:
            selected=[row for row in rows if row['step']==step and row['cohort']=='ambiguous' and row['condition']==condition]
            if len(selected)!=8 or {row['rank'] for row in selected}!=set(range(8)):
                raise ValueError(f'Missing eight-rank fixed probe at {step}/{condition}')
            for row in selected:
                signature=(row['manifest_sha256'],row['noise_sha256'],row['time_sha256'],row.get('input_sha256'))
                rank=row['rank']
                if rank in signatures and signatures[rank]!=signature:
                    raise ValueError('Fixed probe manifest/noise/time changed')
                signatures[rank]=signature
                if len(row['samples'])!=len(row['action_losses']):raise ValueError('Probe loss/sample mismatch')
                for sample,loss in zip(row['samples'],row['action_losses']):
                    identity=(sample['task'],sample['episode'],sample['step'])
                    if identity in conditions[condition]:raise ValueError('Duplicate fixed sample')
                    conditions[condition][identity]=float(loss)
        identities=sorted(conditions['normal'])
        if len(identities)!=96 or any(set(values)!=set(identities) for values in conditions.values()):
            raise ValueError('Need all96 unchanged paired ambiguous samples')
        clusters=[identity[:2] for identity in identities]
        report['steps'][str(step)]={}
        for condition in ('off','other_episode','oscillation'):
            values=np.array([conditions[condition][identity]-conditions['normal'][identity] for identity in identities])
            differences[step,condition]=dict(zip(identities,values.tolist()))
            result=clustered_mean(values,clusters)
            result['normal_loss']=float(np.mean(list(conditions['normal'].values())))
            result['condition_loss']=float(np.mean(list(conditions[condition].values())))
            report['steps'][str(step)][condition]=result
    first,last=steps
    for condition in ('off','other_episode','oscillation'):
        before=differences[first,condition];after=differences[last,condition]
        if set(before)!=set(after):raise ValueError('Changed probe samples across checkpoints')
        identities=sorted(before)
        report['growth'][condition]=clustered_mean([after[identity]-before[identity] for identity in identities],
            [identity[:2] for identity in identities])
    report['signal']=all(report['steps'][str(last)][condition]['ci'][0]>0 and
        report['growth'][condition]['mean']>0 for condition in ('off','other_episode'))
    report['rule']='Both off-normal and other_episode-normal CI lower>0 at9k, with positive paired mean growth from8.5k'
    return report


def trace(row):
    path=Path(row['job_dir'])/'executed_motion.jsonl'
    if not path.exists():return None
    records=[json.loads(line) for line in path.read_text().splitlines()]
    if [record['step'] for record in records]!=list(range(row['episode_steps']+1)):
        raise ValueError('Measured outer-step log has gaps')
    return dict(positions=np.array([record['measured_endpose'] for record in records])[:,:,:3],
        commands=np.array([record['drive_target'] for record in records]))


def motion_comparison(left,right):
    paired(left,right)
    left={key(row):row for row in left if row['status']=='valid'}
    right={key(row):row for row in right if row['status']=='valid'}
    records=[];missing=[]
    for identity in sorted(set(left)&set(right)):
        traces=[trace(values[identity]) for values in (left,right)]
        if any(value is None for value in traces):missing.append(identity);continue
        first,second=paired_prefix(*traces)
        records.append(dict(task=identity[0],seed=identity[1],a=first,b=second,
            success_a=left[identity]['success'],success_b=right[identity]['success']))
    metrics={}
    for metric in ('reversal_count','hover_steps','reversals_per100_steps','hover_fraction'):
        valid=[row for row in records if not row['a']['no_active_arm']]
        if not valid:continue
        first=np.array([row['a'][metric] for row in valid]);second=np.array([row['b'][metric] for row in valid])
        baseline=float(second.mean())
        metrics[metric]=dict(a_mean=float(first.mean()),b_mean=baseline,
            relative_reduction=1-float(first.mean())/baseline if baseline>0 else None,
            difference=clustered_mean(first-second,[(row['task'],row['seed']) for row in valid]))
    strata={}
    for name,predicate in [('both_success',lambda row:row['success_a'] and row['success_b']),
                           ('both_failure',lambda row:not row['success_a'] and not row['success_b']),
                           ('discordant',lambda row:row['success_a']!=row['success_b'])]:
        selected=[row for row in records if predicate(row) and not row['a']['no_active_arm']]
        strata[name]=dict(n=len(selected),means={metric:{arm:float(np.mean([row[arm][metric] for row in selected]))
            for arm in ('a','b')} for metric in metrics} if selected else {})
    signal=not missing and any(metrics.get(metric,{}).get('relative_reduction') is not None and
        metrics[metric]['relative_reduction']>=.2 for metric in ('reversal_count','hover_steps'))
    return dict(n=len(records),missing=missing,metrics=metrics,signal=signal,strata=strata,episodes=records,
        interpretation='Identical task-seed common measured prefix; active-arm union; zero-motion pairs retained separately')


def baseline_analysis(rows,history_label,control_label,baseline_label):
    def subset(label,setting,candidate):
        return [row for row in rows if row['model']==label and row['history_mode']=='normal'
            and row['k']==candidate and row['setting']==setting]
    success=[];motion={}
    for label in (history_label,control_label):
        motion[label]={}
        for setting in ('clean','randomized'):
            for candidate in (20,35):
                reference=subset(baseline_label,setting,candidate)
                if not reference:raise ValueError(f'Missing original8k reference: {setting}/k{candidate}')
                current=subset(label,setting,candidate)
                success.append(dict(model=label,reference=baseline_label,setting=setting,k=candidate,
                    **paired(current,reference)))
                if candidate==20:
                    motion[label][setting]=motion_comparison(current,reference)
    return success,motion


def continuation_decision(selection,probes,motion):
    clean={int(candidate):result['clean_gate'] for candidate,result in selection['results'].items()}
    signals=[]
    for candidate,results in selection['results'].items():
        for setting in ('clean','randomized'):
            result=results[setting]
            if clean[int(candidate)] and result.get('n',0) and result['delta']>=.03-1e-12:
                signals.append(dict(kind='success_rate',k=int(candidate),setting=setting,delta=result['delta']))
    if any(clean.values()) and probes['signal']:
        signals.append(dict(kind='fixed_probe',eligible_ks=[candidate for candidate,passed in clean.items() if passed]))
    if clean.get(20):
        for setting,results in motion.items():
            if results['signal']:signals.append(dict(kind='motion',k=20,setting=setting))
    return dict(extend_to_12000=bool(signals),positive_signals=signals,clean_gates=clean,
        selected_k=selection['k'],reason='Preregistered signal plus clean gate' if signals else
        'No qualifying signal; stop after1000 updates',
        clean_inference='No detected degradation is not proof of non-inferiority',
        no_dropout60_arm=True)


def closure_analysis(rows,reference):
    medians={}
    for record in reference['episodes']:
        if record['first_closure_step'] is not None:
            medians.setdefault((record['task'],record['side']),[]).append(record['first_closure_step'])
    output=[]
    for group in sorted({row['group'] for row in rows}):
        for setting in ('clean','randomized'):
            for task,side in sorted(medians):
                selected=[row for row in rows if row['group']==group and row['setting']==setting and row['task']==task and row['status']=='valid']
                observed=[];censored=0;missing=0
                for row in selected:
                    motion=row.get('motion_metrics')
                    if motion is None:missing+=1;continue
                    value=next(arm['first_closure_step'] for arm in motion['arms'] if arm['side']==side)
                    if value is None:censored+=1
                    else:observed.append(value)
                if not selected:continue
                median=float(np.median(medians[task,side]));deltas=np.array(observed)-median
                output.append(dict(group=group,setting=setting,task=task,side=side,total=len(selected),observed=len(observed),
                    no_closure_censored=censored,missing_trace=missing,demo_median=median,
                    delay_quantiles=None if not observed else dict(zip(('p10','median','p90'),np.quantile(deltas,[.1,.5,.9]).tolist()))))
    return dict(rows=output,interpretation='Task-level clean demonstration timing reference; no matched expert for evaluation seeds; censored rows are not discarded failures')


def main(args):
    rows,sources,health=collect(args.root)
    selection=select_k(rows,args.history_label,args.control_label)
    def subset(label,setting,k=20):
        return [row for row in rows if row['model']==label and row['history_mode']=='normal' and row['k']==k and row['setting']==setting]
    motion={setting:motion_comparison(subset(args.history_label,setting),subset(args.control_label,setting)) for setting in ('clean','randomized')}
    status=json.loads(Path(args.history_status).read_text())
    if getattr(args,'probe_index',None):status=attach_offline_probes(status,args.probe_index,'history')
    probes=available_probe_analysis(status)
    decision=continuation_decision(selection,probes,motion)
    dependencies=dependency(rows,args.history_label,args.control_label,20)
    baseline,baseline_motion=baseline_analysis(rows,args.history_label,args.control_label,args.baseline_label)
    out=Path(args.output)
    write_report(out,rows,sources,health,decision)
    closure=closure_analysis(rows,json.loads(Path(args.closure_reference).read_text()))
    report=dict(decision=decision,k_selection=selection,fixed_probes=probes,motion=motion,dependency=dependencies,
        baseline_comparisons=baseline,baseline_motion=baseline_motion,gripper_closure=closure,
        representation='FK of executed drive targets; target trajectory memory',
        failure_classification='Requires video review; no visual failure categories inferred from success labels')
    (out/'quick_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'README.md').open('a') as stream:
        stream.write('\n## Quick-validation decision\n\n'+decision['reason']+'.\n\n')
        stream.write('Dependency warnings: '+str(dependencies['warning'])+'. Fixed probe signal: '+str(probes['signal'])+'.\n\n')
        if not probes['available']:stream.write('Fixed probes unavailable: '+probes['error']+'. Training and other decision signals are unaffected.\n\n')
        stream.write('| Checkpoint | Condition − normal | Mean | Episode-cluster95%CI |\n| --- | --- | ---: | --- |\n')
        for step,conditions in probes['steps'].items():
            for condition,result in conditions.items():
                stream.write(f"| {step} | {condition} | {result['mean']:.7g} | {result['ci']} |\n")
        stream.write('\n| k20 comparison | Setting | Metric | Model mean | Reference mean | Difference95%CI |\n| --- | --- | --- | ---: | ---: | --- |\n')
        comparisons=[(args.history_label,args.control_label,motion)]+[
            (label,args.baseline_label,settings) for label,settings in baseline_motion.items()]
        for label,reference,settings in comparisons:
            for setting,comparison in settings.items():
                for metric in ('reversal_count','hover_steps'):
                    result=comparison['metrics'].get(metric)
                    if result:
                        stream.write(f"| {label} − {reference} | {setting} | {metric} | {result['a_mean']:.4g} | {result['b_mean']:.4g} | {result['difference']['ci']} |\n")
        stream.write('\nMotion uses the common measured prefix and the union of active arms; raw and per100-step metrics, outcome strata and all exclusions are in quick_validation.json. Gripper delays use task-level demonstration medians, not matched expert rollouts.\n')
    print(json.dumps(decision),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',action='append',required=True)
    for name in ('output','history-status','closure-reference'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--history-label',default='history9k')
    parser.add_argument('--control-label',default='control9k')
    parser.add_argument('--baseline-label',default='baseline8k')
    parser.add_argument('--probe-index')
    main(parser.parse_args())
