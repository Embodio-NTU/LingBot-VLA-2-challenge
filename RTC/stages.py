"""Frozen experiment cells and jobs; never substitutes seeds or success labels."""
import argparse
import hashlib
import json
from pathlib import Path
import random

TASKS = ('click_bell','lift_pot','move_can_pot','click_alarmclock',
         'place_can_basket','hanging_mug')
V1_SHA256 = 'cd56ca2ec4038f21d632d539043143636fb5e776fb82194f786c0a485b2e6ae3'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cells(stage, beta=5., alpha=1., selected=None, rtc=True):
    def cell(condition,k,b=beta,a=alpha):
        return dict(condition=condition,k=k,beta=b,alpha=a,d=0)
    if stage=='A':
        conditions=('original','combined','grad_zero','rtc') if rtc else ('original','combined')
        return [cell(c,k) for c in conditions for k in (20,35)]+([cell('rtc',10)] if rtc else [])
    if stage=='B':
        if selected is None:raise ValueError('B requires frozen selected k')
        if not rtc:return []
        strengths=(1.,3.,5.) if beta<=5 else (1.,5.,10.)
        return [cell('rtc',selected['k'],b,a) for b in strengths for a in (.5,1.)]
    if stage=='review':
        if selected is None:raise ValueError('Review requires selected parameters')
        out=[cell('original',37),dict(selected,k=37)]
        if rtc:out.append(cell('grad_zero',37))
        return out
    if stage=='C':
        if selected is None:raise ValueError('C requires frozen selection')
        out=[cell('original',37),dict(selected)]
        if selected['k']!=37:out.append(dict(selected,k=37))
        if rtc:
            out.extend(cell('grad_zero',k) for k in sorted({37,selected['k']}))
        return out
    raise ValueError('Unknown stage')


def jobs(seed_root, manifest_sha256, groups, *, stage, checkpoint='8k',
         tasks=TASKS, count=20):
    root=Path(seed_root);manifest=root/'valid_seeds.json'
    if sha(manifest)!=manifest_sha256:raise ValueError('Seed manifest hash mismatch')
    seeds=json.loads(manifest.read_text())['seeds']
    if tasks is None:tasks=sorted(seeds['clean'])
    result=[]
    for task in tasks:
        for setting in ('clean','randomized'):
            raw=seeds[setting][task]
            if len(raw)<count:raise ValueError(f'Insufficient frozen seeds: {setting}/{task}')
            if len(set(raw))!=len(raw):raise ValueError('Duplicate frozen seeds')
            for index,seed in enumerate(raw[:count]):
                case=root/'cases'/setting/task/f'{seed:03d}.json'
                data=json.loads(case.read_text())
                if data['status']!='valid' or data.get('error'):raise ValueError('Invalid frozen case')
                for group in groups:
                    result.append(dict(group,stage=stage,checkpoint=checkpoint,task=task,
                        setting=setting,seed=seed,episode_index=index,case_path=str(case),
                        case_sha256=sha(case),seed_manifest=str(manifest),
                        seed_manifest_sha256=manifest_sha256,capture_rgb=False))
    identities=[(r['checkpoint'],r['condition'],r['k'],r['beta'],r['alpha'],r['d'],
                 r['task'],r['setting'],r['seed']) for r in result]
    if len(set(identities))!=len(identities):raise ValueError('Duplicate planned cells')
    # Fixed scheduling permutation; model RNG remains per-episode seed0.
    random.Random(20261017).shuffle(result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('A','B','review','C'),required=True)
    p.add_argument('--seed-root',required=True);p.add_argument('--seed-sha256',default=V1_SHA256)
    p.add_argument('--groups',help='Frozen JSON groups, overrides built-in stage cells')
    p.add_argument('--output',required=True);p.add_argument('--selected')
    p.add_argument('--beta',type=float,default=5);p.add_argument('--no-rtc',action='store_true')
    p.add_argument('--checkpoint',default='8k');p.add_argument('--all-tasks',action='store_true')
    p.add_argument('--count',type=int,default=20)
    a=p.parse_args();selected=json.loads(Path(a.selected).read_text()) if a.selected else None
    groups=(json.loads(Path(a.groups).read_text()) if a.groups else
            cells(a.stage,beta=a.beta,selected=selected,rtc=not a.no_rtc))
    result=jobs(a.seed_root,a.seed_sha256,groups,stage=a.stage,checkpoint=a.checkpoint,
                tasks=None if a.all_tasks else TASKS,count=a.count)
    with Path(a.output).open('x') as f:json.dump(result,f,indent=2)
    print('FROZEN_JOBS',len(result),sha(a.output))
