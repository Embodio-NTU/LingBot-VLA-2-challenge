"""Freeze explicit cases and per-model/per-GPU queues, never change seed eligibility."""
import argparse
import hashlib
import json
from pathlib import Path
from History.evaluation.statistics import C_TASKS


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def placements(models,placement,gpus):
    """Resolve physical GPU slots before freezing any episode assignment."""
    labels=[m['label'] for m in models]
    if len(labels)!=len(set(labels)):raise ValueError('Duplicate model label')
    if placement is None:
        if gpus<1:raise ValueError('At least one GPU is required')
        return {label:[dict(gpu=i) for i in range(gpus)] for label in labels}
    if set(placement)!=set(labels):raise ValueError('Placement must cover exactly the selected models')
    slots={};occupied=set()
    for label in labels:
        slots[label]=[]
        for node in placement[label]:
            hostname=node['hostname']
            if not hostname:raise ValueError('Placement requires a hostname')
            for gpu in node['gpus']:
                if not isinstance(gpu,int) or isinstance(gpu,bool) or gpu<0:raise ValueError('Invalid physical GPU index')
                key=(hostname,gpu)
                if key in occupied:raise ValueError('A physical GPU cannot serve two frozen workers')
                slot=dict(hostname=hostname,gpu=gpu)
                if node.get('output_base'):
                    base=Path(node['output_base'])
                    if not base.is_absolute():raise ValueError('Worker output base must be absolute')
                    slot['output_base']=str(base)
                occupied.add(key);slots[label].append(slot)
        if not slots[label]:raise ValueError('Every model requires at least one GPU slot')
    return slots


def main(a):
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    manifest=Path(a.manifest).resolve();sha=digest(manifest)
    if sha!=a.sha256:raise ValueError('Manifest SHA256 mismatch')
    seeds=json.loads(manifest.read_text())['seeds']
    tasks=list(C_TASKS) if a.phase in ('C','dependency','A') else sorted(seeds['clean'])
    if a.tasks:tasks=a.tasks.split(',')
    if a.phase=='D' and len(tasks)!=50:raise ValueError('D requires all 50 tasks')
    models=json.loads(Path(a.models).read_text());workers={};cases={};jobs=[]
    placement_path=getattr(a,'placement',None)
    placement=json.loads(Path(placement_path).read_text()) if placement_path else None
    slots=placements(models,placement,a.gpus)
    for model_index,model in enumerate(models):
        for mode in a.modes.split(','):
            if mode!='normal' and not model['has_history']:continue
            for k in [int(v) for v in a.k.split(',')]:
                group=f"{a.phase}-{model['label']}-k{k}-{mode}"
                count=0
                for task in tasks:
                    for setting in ['clean','randomized']:
                        indices=range(a.start_index,a.start_index+a.episodes)
                        if len(seeds[setting][task])<a.start_index+a.episodes:raise ValueError(f'Incomplete shared seed list {task}/{setting}')
                        for index in indices:
                            seed=seeds[setting][task][index]
                            case=Path(a.cases)/setting/task/f'{seed:03d}.json'
                            data=json.loads(case.read_text())
                            if data['status']!='valid' or data['seed']!=seed or data.get('error'):raise ValueError(f'Invalid frozen case {case}')
                            case_sha=digest(case);cases[str(case)]=case_sha
                            identifier=f'{group}-{setting}-{task}-{index:03d}'
                            job=dict(id=identifier,group=group,phase=a.phase,model=model['label'],has_history=model['has_history'],
                                     history_mode=mode,k=k,task=task,setting=setting,seed=seed,episode_index=index,
                                     seed_manifest=str(manifest),seed_manifest_sha256=sha,case_path=str(case),case_sha256=case_sha)
                            slot=slots[model['label']][count%len(slots[model['label']])];count+=1
                            worker=f"{model['label']}-"+(slot['hostname']+'-' if 'hostname' in slot else '')+f"gpu{slot['gpu']}"
                            if worker not in workers:
                                worker_slot={key:value for key,value in slot.items() if key!='output_base'}
                                if 'output_base' in slot:
                                    worker_slot['output_dir']=str(Path(slot['output_base'])/'workers'/worker)
                                workers[worker]=dict(**worker_slot,model=model,jobs=[])
                            workers[worker]['jobs'].append(job);jobs.append(job)
    timeout=getattr(a,'episode_timeout_seconds',7200)
    if timeout<1200:raise ValueError('Episode infrastructure timeout cannot be below 1200 seconds')
    plan=dict(phase=a.phase,manifest=str(manifest),manifest_sha256=sha,cases=cases,workers=workers,total_jobs=len(jobs),
              episode_timeout_seconds=timeout,
              precision='bf16',moe_backend='robby_fixed_order_v1',H=50,flow_steps=10,
              synchronous=True,temporal_ensemble=False,bootstrap_replicates=1000,bootstrap_seed=20261017)
    (root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    for name,spec in workers.items():
        if 'output_dir' not in spec:continue
        destination=Path(spec['output_dir'])
        if destination.exists():raise ValueError('External worker output already exists')
        (root/'workers').mkdir(exist_ok=True)
        (root/'workers'/name).symlink_to(destination,target_is_directory=True)
    print('PLAN_READY',root,len(jobs),len(workers),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['output','manifest','sha256','cases','models','phase','k']:p.add_argument('--'+key,required=True)
    p.add_argument('--episodes',type=int,required=True);p.add_argument('--start-index',type=int,default=0)
    p.add_argument('--gpus',type=int,default=8);p.add_argument('--modes',default='normal');p.add_argument('--tasks')
    p.add_argument('--placement',help='Frozen model-label to hostname/GPU-list JSON mapping')
    p.add_argument('--episode-timeout-seconds',type=int,default=7200)
    main(p.parse_args())
