"""Fallback: relative commanded arm-joint trajectory memory, not measured motion."""
from collections import deque
import torch
from .memory import OFFSETS

ARM_INDICES = (0,1,2,3,4,5,7,8,9,10,11,12)
SPARSE_OFFSETS = (3,6,9,12,18,24,36,48,72,96)


def target_spec(kind='target'):
    if kind == 'target':
        return dict(kind=kind, offsets=OFFSETS, age_scale=30, input_dim=19, min_valid=10,
                    target_dim=12, norm_dim=18, temporal_dim=64, per_frame=False)
    if kind == 'target_sparse96':
        return dict(kind=kind, offsets=SPARSE_OFFSETS, age_scale=96, input_dim=20, min_valid=2,
                    target_dim=12, norm_dim=18, temporal_dim=64, per_frame=True)
    if kind == 'target_v2':
        return dict(kind=kind, offsets=SPARSE_OFFSETS, age_scale=96, input_dim=28, min_valid=2,
                    target_dim=14, norm_dim=26, temporal_dim=128, global_dim=4, per_frame=True,
                    gripper_representation='absolute_and_full_prefix_clock_v1')
    raise ValueError(f'Unknown target memory representation: {kind}')


def target_windows(sequence, steps, kind='target_sparse96'):
    """Use the same t and offset contract for clean sidecars and online buffers."""
    spec = target_spec(kind)
    sequence = torch.as_tensor(sequence, dtype=torch.float32)
    steps = torch.as_tensor(steps, dtype=torch.long, device=sequence.device)
    if sequence.ndim != 2 or sequence.shape[1] != spec['target_dim'] or steps.ndim != 1:
        raise ValueError('Expected matching [T,D] targets and [B] indices')
    if (steps < 0).any() or (steps >= len(sequence)).any() or not torch.isfinite(sequence).all():
        raise ValueError('Invalid current target/index')
    indices = steps[:, None] - torch.tensor(spec['offsets'], device=steps.device)
    valid = indices >= 0
    past = sequence[indices.clamp_min(0)].masked_fill(~valid[..., None], 0)
    return torch.cat((sequence[steps, None], past), 1), valid


def target_features(raw, *, generator=None, noise_std=0., valid=None, kind='target', offsets=None, fk=None):
    """[B,11,12]: current t then t-3...t-30 -> [B,10,19].

    Twelve relative arm targets (radians), six fixed zero slots, signed age.
    Padding preserves the approved Linear(19,32) encoder exactly. Gripper
    normalized commands are omitted; they are not joint angles in radians.
    Noise is applied to historical targets before differencing, never to t.
    """
    spec = target_spec(kind)
    if raw.ndim!=3 or raw.shape[1:]!=(11,spec['target_dim']) or not torch.isfinite(raw).all():
        raise ValueError('Expected finite [B,11,D] commanded targets')
    if spec['per_frame']:
        if valid is None or valid.shape != (len(raw), 10) or valid.dtype != torch.bool:
            raise ValueError('Sparse memory requires a boolean per-frame mask')
        valid = valid.to(raw.device)
    past=raw[:,1:]
    if noise_std:
        if generator is None: raise ValueError('Independent history RNG required')
        # Rejection sampling is a truncated normal, not clipping with mass at ±3σ.
        u=torch.rand(past.shape,device=past.device,generator=generator,dtype=torch.float32)
        bound=torch.erf(torch.tensor(3./2**.5,device=past.device))
        noise=(2**.5)*torch.erfinv((2*u-1)*bound)*noise_std
        if kind=='target_v2':noise[..., [6,13]]=0
        past=past+noise
    relative=past-raw[:,:1]
    if spec['per_frame']:
        relative = relative.masked_fill(~valid[..., None], 0)
    ages=torch.as_tensor(spec['offsets'] if offsets is None else offsets,device=raw.device,dtype=raw.dtype)
    if ages.ndim==1:ages=ages[None].expand(len(raw),-1)
    if ages.shape!=(len(raw),10) or not torch.isfinite(ages).all() or (ages<=0).any():
        raise ValueError('History ages must be positive [B,10] offsets')
    if kind=='target_v2':
        from .kinematics import pose_history_features
        if fk is None:raise ValueError('Target v2 requires the shared URDF FK implementation')
        pose,_=pose_history_features(torch.cat((raw[:,:1],past),1),valid,ages,fk)
        features=torch.cat((pose,-ages[...,None]/spec['age_scale']),-1)
    else:
        padding=torch.zeros(*relative.shape[:-1],spec['norm_dim']-spec['target_dim'],device=raw.device,dtype=raw.dtype)
        features = torch.cat((relative,padding,-ages[...,None]/spec['age_scale']),-1)
    if spec['per_frame']:
        features = torch.cat((features, valid[..., None].to(raw.dtype)), -1)
    return features


class TargetEpisodeHistory:
    def __init__(self, kind='target'):
        self.spec = target_spec(kind)
        self.reset_state()
    def reset_state(self):
        self.values=deque(maxlen=max(self.spec['offsets'])+1);self.step=None;self.calls=0;self.used=0
        self.grippers=[]
    def reset(self, measured_drive_targets):
        self.reset_state();self.append(0,measured_drive_targets)
    def append(self,step,targets):
        if step != (0 if self.step is None else self.step+1): raise ValueError('Nonconsecutive executed target index')
        x=torch.as_tensor(targets,dtype=torch.float32)
        if x.shape!=(14,) or not torch.isfinite(x).all():raise ValueError('Expected actual current 14D drive targets')
        self.values.append((x if self.spec['target_dim']==14 else x[list(ARM_INDICES)]).clone());self.step=step
        if self.spec['kind']=='target_v2':self.grippers.append(x[[6,13]].clone())
    def request(self):
        if self.step is None: raise ValueError('Episode not initialized')
        r=dict(history_kind=self.spec['kind'],history_step=self.step)
        if len(self.values) != min(self.step+1, self.values.maxlen):
            raise ValueError('Missing target history after warmup')
        if self.spec['kind']=='target_v2':
            from .gripper import switch_features
            if len(self.grippers)!=self.step+1:raise ValueError('Incomplete executed gripper prefix')
            r['history_gripper_global']=switch_features(torch.stack(self.grippers)[None])[0].numpy()
        if self.spec['per_frame']:
            valid = [self.step >= offset for offset in self.spec['offsets']]
            past = [self.values[-1-offset] if present else torch.zeros_like(self.values[-1])
                    for offset, present in zip(self.spec['offsets'], valid)]
            r.update(history_raw=torch.stack([self.values[-1]]+past).numpy(),
                     history_valid=valid, history_offsets=list(self.spec['offsets']))
        elif self.step>=30:
            r['history_raw']=torch.stack([self.values[-1]]+[self.values[-1-offset] for offset in OFFSETS]).numpy()
            r['history_offsets']=list(OFFSETS)
        return r
    def eligible(self):
        return sum(self.step >= offset for offset in self.spec['offsets']) >= self.spec['min_valid']
    def acknowledge(self,used):self.calls+=1;self.used+=int(used)
    def metrics(self):return dict(history_inferences=self.used,total_inferences=self.calls,history_use_fraction=self.used/self.calls if self.calls else None)


def validate_target_request(request, expected_step, *, mode='normal', kind='target'):
    if mode not in ('normal','off','shuffle'):raise ValueError('Unknown diagnostic mode')
    spec = target_spec(kind)
    if expected_step < 0 or request.get('history_kind')!=kind or request.get('history_step')!=expected_step:raise ValueError('Missing/stale target-memory request')
    if spec['per_frame']:
        valid = torch.as_tensor(request.get('history_valid', []))
        expected_valid = torch.tensor([expected_step >= offset for offset in spec['offsets']])
        if valid.dtype != torch.bool or valid.shape != (10,) or not torch.equal(valid, expected_valid):
            raise ValueError('Missing/incorrect per-frame target validity')
        if tuple(request.get('history_offsets', ())) != spec['offsets']:
            raise ValueError('Missing/incorrect sparse offsets')
        raw = torch.as_tensor(request.get('history_raw', []), dtype=torch.float32)
        if raw.shape != (11,spec['target_dim']) or not torch.isfinite(raw).all() or (raw[1:][~valid] != 0).any():
            raise ValueError('Missing/nonfinite sparse targets or invalid padding')
        if kind=='target_v2':
            from .gripper import validate_global
            global_features=validate_global(request.get('history_gripper_global',[]),expected_step)
            if global_features.shape!=(4,):raise ValueError('Invalid online gripper clock shape')
        return raw if valid.sum() >= spec['min_valid'] and mode != 'off' else None
    if expected_step<30:return None
    if mode=='off':return None
    if tuple(request.get('history_offsets',()))!=OFFSETS:raise ValueError('Missing target offsets after warmup')
    raw=torch.as_tensor(request.get('history_raw',[]),dtype=torch.float32)
    if raw.shape!=(11,12) or not torch.isfinite(raw).all():raise ValueError('Missing/nonfinite target history after warmup')
    return raw
