"""Fallback: relative commanded arm-joint trajectory memory, not measured motion."""
from collections import deque
import torch
from .memory import OFFSETS

ARM_INDICES = (0,1,2,3,4,5,7,8,9,10,11,12)


def target_features(raw, *, generator=None, noise_std=0.):
    """[B,11,12]: current t then t-3...t-30 -> [B,10,19].

    Twelve relative arm targets (radians), six fixed zero slots, signed age.
    Padding preserves the approved Linear(19,32) encoder exactly. Gripper
    normalized commands are omitted; they are not joint angles in radians.
    Noise is applied to historical targets before differencing, never to t.
    """
    if raw.ndim!=3 or raw.shape[1:]!=(11,12) or not torch.isfinite(raw).all():
        raise ValueError('Expected finite [B,11,12] commanded arm targets')
    past=raw[:,1:]
    if noise_std:
        if generator is None: raise ValueError('Independent history RNG required')
        # Rejection sampling is a truncated normal, not clipping with mass at ±3σ.
        u=torch.rand(past.shape,device=past.device,generator=generator,dtype=torch.float32)
        bound=torch.erf(torch.tensor(3./2**.5,device=past.device))
        noise=(2**.5)*torch.erfinv((2*u-1)*bound)*noise_std
        past=past+noise
    relative=past-raw[:,:1]
    padding=torch.zeros(*relative.shape[:-1],6,device=raw.device,dtype=raw.dtype)
    age=-torch.tensor(OFFSETS,device=raw.device,dtype=raw.dtype)/30
    return torch.cat((relative,padding,age[None,:,None].expand(len(raw),-1,-1)),-1)


class TargetEpisodeHistory:
    def __init__(self): self.reset_state()
    def reset_state(self):
        self.values=deque(maxlen=31);self.step=None;self.calls=0;self.used=0
    def reset(self, measured_drive_targets):
        self.reset_state();self.append(0,measured_drive_targets)
    def append(self,step,targets):
        if step != (0 if self.step is None else self.step+1): raise ValueError('Nonconsecutive executed target index')
        x=torch.as_tensor(targets,dtype=torch.float32)
        if x.shape!=(14,) or not torch.isfinite(x).all():raise ValueError('Expected actual current 14D drive targets')
        self.values.append(x[list(ARM_INDICES)].clone());self.step=step
    def request(self):
        if self.step is None: raise ValueError('Episode not initialized')
        r=dict(history_kind='target',history_step=self.step)
        if self.step>=30:
            if len(self.values)!=31:raise ValueError('Missing target history after warmup')
            r['history_raw']=torch.stack([self.values[-1]]+[self.values[-1-i] for i in OFFSETS]).numpy()
            r['history_offsets']=list(OFFSETS)
        return r
    def acknowledge(self,used):self.calls+=1;self.used+=int(used)
    def metrics(self):return dict(history_inferences=self.used,total_inferences=self.calls,history_use_fraction=self.used/self.calls if self.calls else None)


def validate_target_request(request, expected_step, *, mode='normal'):
    if mode not in ('normal','off','shuffle'):raise ValueError('Unknown diagnostic mode')
    if request.get('history_kind')!='target' or request.get('history_step')!=expected_step:raise ValueError('Missing/stale target-memory request')
    if expected_step<30:return None
    if mode=='off':return None
    if tuple(request.get('history_offsets',()))!=OFFSETS:raise ValueError('Missing target offsets after warmup')
    raw=torch.as_tensor(request.get('history_raw',[]),dtype=torch.float32)
    if raw.shape!=(11,12) or not torch.isfinite(raw).all():raise ValueError('Missing/nonfinite target history after warmup')
    return raw
