#!/usr/bin/env python3
"""Preregistered replay alignment and normalized actual-input diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from History.memory import OFFSETS, quaternion_matrix, relative_features


def qstats(x):
    a=np.asarray(x)
    return dict(median=float(np.median(a)),p90=float(np.quantile(a,.9)),n=int(a.size)) if a.size else None


def position_error(a,b): return np.linalg.norm(a[...,:3]-b[...,:3],axis=-1)


def interpolated(x,t):
    lo=np.floor(t).astype(int);hi=np.ceil(t).astype(int);w=(t-lo)[:,None,None]
    # Only translation is used for the half-step index test. No interpolation of labels.
    return x[lo]*(1-w)+x[hi]*w


def phases(task, segments, n):
    """Explicit task-script phase intervals, with missing hold reported as missing.

    For lift, dense grip close segments bracket simultaneous arm approach. Move
    has seven ordered dense segments. These are command phases, not tactile truth.
    """
    phase=np.full(n,'other',dtype=object)
    if task=='lift_pot':
        a,b=segments[:2]
        phase[:a['stop']]='prepare'
        phase[a['stop']:b['first']]='approach'
        phase[b['first']:b['stop']]='contact_grasp'
        phase[b['stop']:]='lift'
    elif task=='move_can_pot':
        labels=['approach','approach','contact_grasp','lift','placement','placement','release']
        for seg,label in zip(segments,labels): phase[seg['first']:seg['stop']]=label
    return phase


def main(a):
    old,new=Path(a.original),Path(a.repeats)
    norm=json.loads(Path(a.normalization).read_text());std=np.asarray(norm['std'])
    # Aloha shared fixed base: 90 degrees world yaw, from embodiment config.
    base=quaternion_matrix(torch.tensor([[.707,0.,0.,.707]]*2,dtype=torch.float64))
    reports=[]
    for task,seed in [('lift_pot',1),('lift_pot',2),('move_can_pot',0),('move_can_pot',2)]:
        p=old/f'{task}_seed{seed}';r=json.loads((p/'result.json').read_text());data=np.load(p/'replay_arrays.npz')
        n=r['complete_prefix_frames'];ref=data['recorded'][:n];online=data['online'][:n]
        segments=json.loads((p/'segments.json').read_text());stage=phases(task,segments,n)
        t=np.arange(1,n-1);refmatched=ref[t]
        pe=position_error(ref,online)
        # Common support for all shifts avoids favorable truncation at endpoints.
        shift={str(d):[qstats(position_error(refmatched,interpolated(online,t+d))[:,arm]) for arm in range(2)] for d in [-1,-.5,0,.5,1]}
        speed=np.linalg.norm(np.gradient(ref[...,:3],axis=0),axis=-1)
        per_arm=[]
        for arm in range(2):
            corr=float(np.corrcoef(pe[:,arm],speed[:,arm])[0,1])
            per_arm.append(dict(position_m=qstats(pe[:,arm]),error_speed_pearson=corr,
                phase_p90_m={s:qstats(pe[stage==s,arm]) for s in ['prepare','approach','contact_grasp','lift','hold','placement','release']},
                best_shift=min(shift,key=lambda d:shift[d][arm]['p90']),
                best_shift_improvement=1-min(shift[d][arm]['p90'] for d in shift)/max(shift['0'][arm]['p90'],1e-12)))
        tt=torch.arange(30,n);ri=torch.tensor(ref,dtype=torch.float64);oi=torch.tensor(online,dtype=torch.float64)
        fr=relative_features(ri[tt],ri[tt[:,None]-torch.tensor(OFFSETS)],base).numpy()[...,:18]
        fo=relative_features(oi[tt],oi[tt[:,None]-torch.tensor(OFFSETS)],base).numpy()[...,:18]
        scaled=np.abs(fr-fo)/std
        feature=dict(all=qstats(scaled),per_dimension=[qstats(scaled[...,d]) for d in range(18)],
                     per_frame_rms=qstats(np.sqrt(np.mean(scaled**2,axis=(1,2)))),
                     max_dimension_p90=max(np.quantile(scaled,.9,axis=(0,1))))
        repeats=[]
        for rep in [1,2]:
            pp=new/f'{task}_seed{seed}_repeat{rep}'
            rr=json.loads((pp/'result.json').read_text());aa=np.load(pp/'replay_arrays.npz')
            repeats.append(aa['online'][:rr['complete_prefix_frames']])
        rn=min(map(len,repeats)); repeat_error=position_error(repeats[0][:rn],repeats[1][:rn])
        original_error=position_error(data['recorded'][:rn],repeats[0][:rn])
        replay_metrics=[dict(repeat_p90_m=qstats(repeat_error[:,arm]),vs_recorded=qstats(original_error[:,arm]),
                       ratio=float(np.quantile(repeat_error[:,arm],.9)/max(np.quantile(original_error[:,arm],.9),1e-12))) for arm in range(2)]
        # Low-motion unused arms cannot trigger spurious alignment from micro-noise.
        active=[arm for arm in range(2) if np.quantile(speed[:,arm],.9)>.001]
        lag=any(per_arm[arm]['best_shift_improvement']>=.3 and per_arm[arm]['best_shift']!='0' for arm in active)
        decision='case1_alignment' if lag else 'case2_consistent' if feature['all']['p90']<=.25 else 'case3_review_contact_or_fallback'
        reports.append(dict(task=task,seed=seed,n=n,phase_basis='command-stage script intervals, not tactile labels; hold absent before success',
             per_arm=per_arm,index_shift_online_t_plus_d=shift,features_over_training_std=feature,replay_repeat=replay_metrics,decision=decision))
    with Path(a.output).open('x') as f:json.dump(reports,f,indent=2)
    for r in reports:print(r['task'],r['seed'],r['decision'],'featureP90',r['features_over_training_std']['all']['p90'], 'shift',[(v['best_shift'],v['best_shift_improvement']) for v in r['per_arm']])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',required=True);p.add_argument('--repeats',required=True);p.add_argument('--normalization',required=True);p.add_argument('--output',required=True)
    main(p.parse_args())
