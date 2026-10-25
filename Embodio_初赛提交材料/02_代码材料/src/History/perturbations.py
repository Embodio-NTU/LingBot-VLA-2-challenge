"""Training-only target-history perturbations, isolated from labels and base RNG."""
import math

import torch

from History.target_memory import ARM_INDICES, SPARSE_OFFSETS, target_features
from History.gripper import augmented_switch_features

STREAMS = ('dropout','scale','jitter','frame_drop','oscillation','pause','noise')
DENSE_LENGTH = 151


def make_generators(device, seed):
    return {name:torch.Generator(device=device).manual_seed(seed+1009*index)
            for index,name in enumerate(STREAMS)}


def interpolate_history(dense, steps, offsets):
    if dense.ndim!=3 or dense.shape[1:]!=(DENSE_LENGTH,14):
        raise ValueError('Expected current-first [B,151,14] target context')
    if steps.shape!=(len(dense),) or offsets.shape!=(len(dense),10):
        raise ValueError('Invalid history time dimensions')
    if not torch.isfinite(dense).all() or not torch.isfinite(offsets).all() or (offsets<=0).any():
        raise ValueError('Invalid target context or age')
    lower=offsets.floor().long()
    upper=offsets.ceil().long()
    if (upper>=DENSE_LENGTH).any():raise ValueError('Temporal perturbation exceeds retained context')
    indices=torch.arange(len(dense),device=dense.device)[:,None]
    fraction=(offsets-lower)[...,None]
    history=dense[indices,lower]*(1-fraction)+dense[indices,upper]*fraction
    valid=offsets<=steps[:,None]
    return history.masked_fill(~valid[...,None],0),valid


def oscillate(history, valid, offsets, generator, probability=.3, strength=1.):
    device=history.device
    batch=len(history)
    requested=torch.rand(batch,device=device,generator=generator)<probability
    amplitudes=(.005+.015*torch.rand(batch,device=device,generator=generator))*strength
    periods=4+8*torch.rand(batch,device=device,generator=generator)
    phases=2*math.pi*torch.rand(batch,device=device,generator=generator)
    count=torch.randint(1,4,(batch,),device=device,generator=generator)
    scores=torch.rand(batch,12,device=device,generator=generator)
    selected=scores.argsort(-1)[:,:3]
    joint_mask=torch.zeros(batch,14,device=device,dtype=torch.bool)
    arms=torch.tensor(ARM_INDICES,device=device)
    for slot in range(3):
        joint_mask[torch.arange(batch,device=device),arms[selected[:,slot]]]=count>slot
    recent=valid & (offsets<=30)
    applied=requested & recent.any(-1) & (valid.sum(-1)>=2)
    signal=amplitudes[:,None]*torch.sin(2*math.pi*offsets/periods[:,None]+phases[:,None])
    change=signal[...,None]*joint_mask[:,None,:]*recent[...,None]*applied[:,None,None]
    return history+change,dict(requested=requested,applied=applied,amplitude=amplitudes,period=periods,joint_mask=joint_mask)


def perturb_history(dense, steps, generators, fk, gripper_sequence, *, strength=1., scale_probability=.5,
                    frame_drop_probability=.15, oscillation_probability=.3, pause_probability=.15):
    device=dense.device
    batch=len(dense)
    nominal=torch.tensor(SPARSE_OFFSETS,device=device,dtype=torch.float32)[None].expand(batch,-1)
    scale_requested=torch.rand(batch,device=device,generator=generators['scale'])<scale_probability
    speed=torch.exp(math.log(.7)+(math.log(1.4)-math.log(.7))*torch.rand(batch,device=device,generator=generators['scale']))
    speed=torch.where(scale_requested,1+(speed-1)*strength,torch.ones_like(speed))
    width=(.15*nominal).round().clamp_min(1)
    jitter=((torch.rand(batch,10,device=device,generator=generators['jitter'])*(2*width+1)).floor()-width)*strength
    source_offsets=nominal*speed[:,None]+jitter
    offsets=source_offsets/speed[:,None]
    past,valid=interpolate_history(dense,steps,source_offsets)
    before_drop=valid.clone()
    frame_drop=torch.rand(batch,10,device=device,generator=generators['frame_drop'])<frame_drop_probability
    valid=valid & ~frame_drop
    past= past.masked_fill(~valid[...,None],0)
    past,oscillation=oscillate(past,valid,offsets,generators['oscillation'],oscillation_probability,strength)
    pause_requested=torch.rand(batch,device=device,generator=generators['pause'])<pause_probability
    pause_length=torch.randint(2,5,(batch,),device=device,generator=generators['pause'])
    pause_applied=torch.zeros(batch,device=device,dtype=torch.bool)
    pause_ranges=torch.full((batch,2),-1.,device=device)
    for index in range(batch):
        if not pause_requested[index] or valid[index].sum()<2:continue
        length=int(pause_length[index])
        candidates=valid[index].unfold(0,length,1).all(-1).nonzero().flatten()
        if not len(candidates):continue
        choice=torch.randint(len(candidates),(1,),device=device,generator=generators['pause'])
        start=int(candidates[choice])
        oldest=start+int(source_offsets[index,start:start+length].argmax())
        past[index,start:start+length]=past[index,oldest].clone()
        pause_ranges[index,0]=source_offsets[index,start:start+length].min()
        pause_ranges[index,1]=source_offsets[index,oldest]
        pause_applied[index]=True
    uniform=torch.rand(past.shape,device=device,generator=generators['noise'])
    bound=torch.erf(torch.tensor(3/math.sqrt(2),device=device))
    noise=math.sqrt(2)*torch.erfinv((2*uniform-1)*bound)*.002*strength
    noise[...,[6,13]]=0
    past=(past+noise).masked_fill(~valid[...,None],0)
    raw=torch.cat((dense[:,:1],past),1)
    features=target_features(raw,valid=valid,kind='target_v2',offsets=offsets,fk=fk)
    enabled=valid.sum(-1)>=2
    global_features=augmented_switch_features(gripper_sequence,steps,speed,pause_ranges)
    details=dict(offsets=offsets,source_offsets=source_offsets,valid=valid,raw=raw,scale_requested=scale_requested,speed=speed,
                 jitter=jitter,frame_drop=frame_drop & before_drop,valid_before_drop=before_drop,
                 oscillation=oscillation,pause_requested=pause_requested,pause_applied=pause_applied,
                 pause_length=pause_length,pause_ranges=pause_ranges,global_features=global_features,
                 noise=noise.masked_fill(~valid[...,None],0))
    metrics=dict(candidates=batch,scale_triggered=int(scale_requested.sum()),jitter_nonzero_slots=int((jitter!=0).sum()),
        valid_slots_before_drop=int(before_drop.sum()),dropped_slots=int((frame_drop & before_drop).sum()),
        oscillation_requested=int(oscillation['requested'].sum()),oscillation_applied=int(oscillation['applied'].sum()),
        pause_requested=int(pause_requested.sum()),pause_applied=int(pause_applied.sum()),
        enabled_after_perturbation=int(enabled.sum()),valid_frame_histogram=torch.bincount(valid.sum(-1),minlength=11).tolist(),
        noise_std_rad=.002*strength,gripper_noise_std_normalized_command=0.)
    return features,enabled,metrics,details
