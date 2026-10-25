#!/usr/bin/env python3
"""Test task-independent causal training timestamp fixes before choosing fallback.

Both trials shift the training pose sampling, never action targets, simulator,
real-time observation order, or evaluation success criteria. Fractional poses use
linear xyz and normalized sign-aligned quaternion interpolation.
"""
import argparse,json
from pathlib import Path
import numpy as np


def interpolate_pose(x, t):
    lo=np.floor(t).astype(int);hi=np.ceil(t).astype(int);w=(t-lo)[:,None]
    out=x[lo]*(1-w)+x[hi]*w
    qlo=x[lo,3:]; qhi=x[hi,3:]
    qhi=qhi*np.where(np.sum(qlo*qhi,axis=-1,keepdims=True)<0,-1,1)
    q=qlo*(1-w)+qhi*w
    out[:,3:]=q/np.linalg.norm(q,axis=-1,keepdims=True)
    return out


def main(a):
    root=Path(a.original); rows=[]
    samples=[('click_bell_seed0_replay','click_bell',0),('click_bell_seed1','click_bell',1),('click_bell_seed2','click_bell',2),('lift_pot_seed1','lift_pot',1),('lift_pot_seed2','lift_pot',2),('move_can_pot_seed0','move_can_pot',0),('move_can_pot_seed2','move_can_pot',2)]
    # Trial1: lag seen only in left arm on lift. Trial2: apply the same correction
    # to both arms to test a shared recording-clock mismatch. No task routing.
    for trial, offsets in [(1,[-.5,0]),(2,[-.5,-.5])]:
        for name,task,seed in samples:
            r=json.loads((root/name/'result.json').read_text());arr=np.load(root/name/'replay_arrays.npz');n=r['complete_prefix_frames']
            t=np.arange(2,n-2); ref=arr['recorded'];online=arr['online'];arms=[]
            for arm in range(2):
                target=interpolate_pose(ref[:,arm],t+offsets[arm])
                speed=np.linalg.norm(np.gradient(ref[:n,arm,:3],axis=0),axis=-1)
                active=np.quantile(speed,.9)>.001
                err={str(d):float(np.quantile(np.linalg.norm(target[:,:3]-interpolate_pose(online[:,arm],t+d)[:,:3],axis=-1),.9)) for d in [-1,-.5,0,.5,1]}
                best=min(err,key=err.get); gain=1-err[best]/max(err['0'],1e-12)
                arms.append(dict(arm=arm,active=bool(active),p90_m=err['0'],best_shift=best,improvement=gain,
                     unresolved_alignment=bool(active and best!='0' and gain>=.30)))
            rows.append(dict(trial=trial,training_pose_offsets=offsets,task=task,seed=seed,arms=arms))
    with Path(a.output).open('x') as f:json.dump(rows,f,indent=2)
    for trial in [1,2]:
        bad=[(r['task'],r['seed']) for r in rows if r['trial']==trial and any(x['unresolved_alignment'] for x in r['arms'])]
        print('trial',trial,'unresolved',bad)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',required=True);p.add_argument('--output',required=True);main(p.parse_args())
