"""Preregistered outer-step motion diagnostics, independent of success labels."""
import numpy as np


def runs(mask):
    bounds=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return list(zip(bounds[::2],bounds[1::2]))


def active_arms(positions):
    positions=np.asarray(positions,dtype=np.float64)
    return np.linalg.norm(np.diff(positions,axis=0),axis=-1).sum(0)>.02


def motion_metrics(positions,commands,active=None):
    positions=np.asarray(positions,dtype=np.float64)
    commands=np.asarray(commands,dtype=np.float64)
    if positions.ndim!=3 or positions.shape[1:]!=(2,3) or commands.shape!=(len(positions),14):
        raise ValueError('Motion metrics require measured [T,2,3] and executed targets [T,14]')
    if not np.isfinite(positions).all() or not np.isfinite(commands).all():raise ValueError('Nonfinite measured motion')
    active=active_arms(positions) if active is None else np.asarray(active,dtype=bool)
    delta=np.diff(positions,axis=0)
    result=[]
    for arm in range(2):
        reverse=[]
        for step in range(3,len(delta)-2):
            before=delta[step-3:step,arm].mean(0);after=delta[step:step+3,arm].mean(0)
            speed_before=np.linalg.norm(before);speed_after=np.linalg.norm(after)
            if speed_before>=.0005 and speed_after>=.0005 and np.dot(before,after)<-.5*speed_before*speed_after:
                if not reverse or step-reverse[-1]>=3:reverse.append(step)
        slow=np.linalg.norm(delta[:,arm],axis=-1)<.0005
        hover=[(int(start),int(stop)) for start,stop in runs(slow) if stop-start>=5]
        command=commands[:,6+7*arm]
        closure=(np.flatnonzero((command[:-1]>=.5)&(command[1:]<.5))+1).tolist()
        result.append(dict(side=('left','right')[arm],active=bool(active[arm]),reversal_count=len(reverse),
            reversal_steps=reverse,hover_steps=sum(stop-start for start,stop in hover),hover_segments=hover,
            first_closure_step=closure[0] if closure else None,closure_steps=closure))
    steps=max(0,len(positions)-1)
    reversals=sum(row['reversal_count'] for row in result if row['active'])
    hover=sum(row['hover_steps'] for row in result if row['active'])
    return dict(steps=steps,arms=result,active_arms=active.tolist(),reversal_count=reversals,hover_steps=hover,
        reversals_per100_steps=100*reversals/max(steps,1),hover_fraction=hover/max(steps*int(active.sum()),1),
        no_active_arm=not bool(active.any()),version='outer_measured_v1',
        thresholds=dict(velocity_window=3,min_direction_step_m=.0005,cosine_reversal=-.5,
            reversal_refractory_steps=3,hover_step_m=.0005,hover_min_steps=5,active_travel_m=.02))


def paired_prefix(left,right):
    length=min(len(left['positions']),len(right['positions']))
    if length<2:raise ValueError('Insufficient common measured prefix')
    active=active_arms(left['positions'][:length]) | active_arms(right['positions'][:length])
    return [motion_metrics(value['positions'][:length],value['commands'][:length],active) for value in (left,right)]
