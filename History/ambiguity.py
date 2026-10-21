"""Clean target-only ambiguity markers with fixed, auditable thresholds."""
import numpy as np

PRIMARY_JOINTS = (0,1,2,7,8,9)
ARM_JOINTS = (0,1,2,3,4,5,7,8,9,10,11,12)


def expand_events(events, radius=10):
    expanded=np.zeros(len(events),dtype=bool)
    for index in np.flatnonzero(events):
        expanded[max(0,index-radius):min(len(events),index+radius+1)]=True
    return expanded


def ambiguity_masks(targets):
    targets=np.asarray(targets,dtype=np.float64)
    if targets.ndim!=2 or targets.shape[1]!=14 or not np.isfinite(targets).all():
        raise ValueError('Expected finite [T,14] drive targets')
    difference=np.diff(targets,axis=0,prepend=targets[:1])
    reversal=np.zeros(len(targets),dtype=bool)
    primary=difference[:,PRIMARY_JOINTS]
    for index in range(3,len(targets)-3):
        before=primary[index-2:index+1].mean(0)
        after=primary[index+1:index+4].mean(0)
        reversal[index]=np.any((before*after<0)&(np.abs(before)>=.002)&(np.abs(after)>=.002))
    slow=np.linalg.norm(difference[:,ARM_JOINTS],axis=1)<.002
    pause=np.zeros(len(targets),dtype=bool)
    boundaries=np.flatnonzero(np.diff(np.r_[False,slow,False].astype(np.int8)))
    for start,stop in zip(boundaries[::2],boundaries[1::2]):
        if stop-start>=3:pause[start:stop]=True
    grip=targets[:,[6,13]]
    if grip.min() < -1e-5 or grip.max() > 1+1e-5:
        raise ValueError('Expected normalized gripper commands in [0,1]')
    switched=np.zeros(len(targets),dtype=bool)
    switched[1:]=np.any((grip[1:]>=.5)!=(grip[:-1]>=.5),axis=1)
    masks=dict(reversal=expand_events(reversal),pause=pause,gripper=expand_events(switched))
    masks['any']=masks['reversal']|masks['pause']|masks['gripper']
    return masks
