"""Freeze explicit cases and per-model/per-GPU queues, never change seed eligibility."""
import argparse
import hashlib
import json
from pathlib import Path
from History.evaluation.statistics import C_TASKS


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(a):
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    manifest=Path(a.manifest).resolve();sha=digest(manifest)
    if sha!=a.sha256:raise ValueError('Manifest SHA256 mismatch')
    seeds=json.loads(manifest.read_text())['seeds']
    tasks=list(C_TASKS) if a.phase in ('C','dependency','A') else sorted(seeds['clean'])
    if a.tasks:tasks=a.tasks.split(',')
    if a.phase=='D' and len(tasks)!=50:raise ValueError('D requires all 50 tasks')
    models=json.loads(Path(a.models).read_text());workers={};cases={};jobs=[]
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
                            gpu=count%a.gpus;count+=1
                            worker=f"{model['label']}-gpu{gpu}"
                            if worker not in workers:workers[worker]=dict(gpu=gpu,model=model,jobs=[])
                            workers[worker]['jobs'].append(job);jobs.append(job)
    plan=dict(phase=a.phase,manifest=str(manifest),manifest_sha256=sha,cases=cases,workers=workers,total_jobs=len(jobs),
              precision='bf16',moe_backend='robby_fixed_order_v1',H=50,flow_steps=10,
              synchronous=True,temporal_ensemble=False,bootstrap_replicates=1000,bootstrap_seed=20261017)
    (root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('PLAN_READY',root,len(jobs),len(workers),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['output','manifest','sha256','cases','models','phase','k']:p.add_argument('--'+key,required=True)
    p.add_argument('--episodes',type=int,required=True);p.add_argument('--start-index',type=int,default=0)
    p.add_argument('--gpus',type=int,default=8);p.add_argument('--modes',default='normal');p.add_argument('--tasks')
    main(p.parse_args())
