"""Current-relative, fixed-base-axis history and strict online episode contract."""
from collections import deque
import torch
from torch import nn

OFFSETS = (3, 6, 9, 12, 15, 18, 21, 24, 27, 30)


def quaternion_matrix(q):
    """wxyz quaternions; sign invariant. Reject invalid measured rotations."""
    norm = q.norm(dim=-1, keepdim=True)
    if not torch.isfinite(q).all() or (norm < 1e-8).any():
        raise ValueError('Invalid measured quaternion')
    w, x, y, z = (q / norm).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def relative_features(current, history, world_from_base):
    """[B,2,7], [B,10,2,7], [2,3,3] -> [B,10,19].

    Positions in metres; base rotations explicitly supplied from embodiment.
    Rotation6D concatenates column0 then column1, never row-major flattening.
    """
    if current.shape[1:] != (2, 7) or history.shape != (len(current), 10, 2, 7):
        raise ValueError('Expected current [B,2,7], history [B,10,2,7]')
    if world_from_base.shape != (2, 3, 3):
        raise ValueError('Explicit world-from-base rotation required for both arms')
    if not torch.isfinite(current).all() or not torch.isfinite(history).all():
        raise ValueError('Nonfinite measured pose')
    delta = history[..., :3] - current[:, None, :, :3]
    translation = torch.einsum('aij,bnai->bnaj', world_from_base, delta)
    ref = quaternion_matrix(current[..., 3:])[:, None]
    rotations = ref.transpose(-1, -2) @ quaternion_matrix(history[..., 3:])
    six = rotations[..., :2].transpose(-1, -2).flatten(-2)
    pose = torch.cat((translation, six), -1).flatten(-2)
    age = -torch.tensor(OFFSETS, device=pose.device, dtype=pose.dtype) / 30
    return torch.cat((pose, age[None, :, None].expand(len(pose), -1, -1)), -1)


class HistoryEncoder(nn.Module):
    def __init__(self, mean=None, std=None, kind='target', kinematics=None, bounded_gates=False):
        super().__init__()
        from .target_memory import target_spec
        self.spec = target_spec(kind)
        self.kind = kind
        self.bounded_gates = bounded_gates
        self.fk=None
        if kind=='target_v2':
            from .kinematics import DualArmFK
            if kinematics is None:raise ValueError('History v2 requires the saved FK contract')
            self.fk=DualArmFK(kinematics)
        self.frame = nn.Linear(self.spec['input_dim'], 32)
        self.temporal = nn.Linear(320+self.spec.get('global_dim',0), self.spec['temporal_dim'])
        self.output = nn.Linear(self.spec['temporal_dim'], 768, bias=False)
        if kind=='target_v2':
            self.latent_norm=nn.LayerNorm(self.spec['temporal_dim'])
            self.action_output=nn.Linear(self.spec['temporal_dim'],768,bias=False)
            initial_gate = torch.atanh(torch.tensor(.04)) if bounded_gates else torch.tensor(.05)
            self.state_gate=nn.Parameter(initial_gate.clone())
            self.action_gate=nn.Parameter(initial_gate.clone())
        else:nn.init.zeros_(self.output.weight)
        dimensions=self.spec['norm_dim']
        shape=(10,dimensions) if kind=='target_v2' else (dimensions,)
        self.register_buffer('mean', torch.zeros(shape) if mean is None else torch.as_tensor(mean).float())
        self.register_buffer('std', torch.ones(shape) if std is None else torch.as_tensor(std).float())
        if self.mean.shape != shape or self.std.shape != shape or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or (self.std < 1e-6).any():
            raise ValueError('Invalid clean history normalization')

    def forward(self, features, enabled, state_token, global_features=None, return_action=False):
        """Only enabled samples enter the encoder; dropout handled explicitly outside.

        Missing features are legal only when every sample is disabled. Returning
        state_token unchanged in that case also prevents NaN padding propagation.
        """
        if enabled.shape != (len(state_token),) or enabled.dtype != torch.bool:
            raise ValueError('Boolean enabled mask must have batch shape')
        if not enabled.any():
            result=(state_token,torch.zeros_like(state_token,dtype=torch.float32))
            return result+(torch.zeros_like(state_token,dtype=torch.float32) if self.kind=='target_v2' else None,) if return_action else result
        if features is None or features.shape != (len(state_token), 10, self.spec['input_dim']):
            raise ValueError('Enabled history has incorrect feature shape')
        index = enabled.nonzero().flatten()
        x = features[index].to(device=self.mean.device, dtype=self.mean.dtype)
        if not torch.isfinite(x).all():
            raise ValueError('Enabled history is nonfinite')
        if self.spec['per_frame']:
            valid = x[..., -1]
            if not ((valid == 0) | (valid == 1)).all() or (valid.sum(-1) < 2).any():
                raise ValueError('Enabled sparse memory needs at least two valid frames')
        from .features import normalize_features
        x = normalize_features(x,self.mean,self.std,self.spec)
        x = torch.nn.functional.silu(self.frame(x.to(self.frame.weight.dtype)))
        encoded_frames=x.flatten(1)
        if self.kind=='target_v2':
            from .gripper import validate_global
            if global_features is None or global_features.shape!=(len(state_token),4):
                raise ValueError('Enabled v2 memory needs full-prefix gripper clocks')
            globals_valid=validate_global(global_features[index]).to(encoded_frames)
            encoded_frames=torch.cat((encoded_frames,globals_valid),-1)
        x = torch.nn.functional.silu(self.temporal(encoded_frames))
        if self.kind=='target_v2':x=self.latent_norm(x)
        encoded = self.output(x).float()
        if self.kind=='target_v2':encoded=encoded*self.effective_gate(self.state_gate)
        residual = torch.zeros_like(state_token,dtype=torch.float32).index_copy(0, index, encoded)
        # Preserve exact bypass for disabled samples, even after training.
        combined = state_token.index_copy(0, index, (state_token[index].float() + encoded).to(state_token.dtype))
        if return_action:
            action_residual=None
            if self.kind=='target_v2':
                action_encoded=self.action_output(x).float()*self.effective_gate(self.action_gate)
                action_residual=torch.zeros_like(state_token,dtype=torch.float32).index_copy(0,index,action_encoded)
            return combined,residual,action_residual
        return combined,residual

    def effective_gate(self, parameter):
        return .5 * parameter.tanh() if self.bounded_gates else parameter


def history_enabled(valid, *, training, generator=None, dropout=0.4):
    if not 0 <= dropout <= 1:
        raise ValueError('Invalid history dropout')
    if not training:
        return valid.clone()
    if generator is None:
        raise ValueError('Training history randomness requires a separate generator')
    keep = torch.rand(valid.shape, device=valid.device, generator=generator) >= dropout
    return valid & keep


class EpisodeHistory:
    """One instance per client/episode, with explicit executed-step indices."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.poses = deque(maxlen=31)
        self.step = None
        self.total_inferences = 0
        self.history_inferences = 0

    def reset(self, measured_pose):
        self.clear()
        self.append(0, measured_pose)

    def append(self, step, measured_pose):
        expected = 0 if self.step is None else self.step + 1
        if step != expected:
            raise ValueError(f'Expected pose at executed step {expected}, got {step}')
        pose = torch.as_tensor(measured_pose, dtype=torch.float32).clone()
        if pose.shape != (2, 7) or not torch.isfinite(pose).all():
            raise ValueError('Invalid measured endpose')
        quaternion_matrix(pose[:, 3:])
        self.poses.append(pose)
        self.step = step

    def request(self):
        if self.step is None:
            raise RuntimeError('Episode must be reset with initial measured pose')
        data = {'history_step': self.step, 'current_pose': self.poses[-1].tolist()}
        if self.step >= 30:
            if len(self.poses) != 31:
                raise RuntimeError('Missing complete executed-state buffer')
            data['history_poses'] = torch.stack([self.poses[-1-o] for o in OFFSETS]).tolist()
            data['history_offsets'] = list(OFFSETS)
        return data

    def acknowledge(self, *, history_used):
        """Call once after a successful server response (not on request retries)."""
        self.total_inferences += 1
        self.history_inferences += int(history_used)

    def metrics(self):
        return dict(history_inferences=self.history_inferences,
                    total_inferences=self.total_inferences,
                    history_use_fraction=self.history_inferences / self.total_inferences if self.total_inferences else None)


def validate_request(request, *, expected_step, mode='normal'):
    """Fail closed for history policies after warmup; explicit diagnostics only."""
    if mode not in ('normal', 'off', 'shuffle'):
        raise ValueError('Unknown history diagnostic mode')
    if request.get('history_step') != expected_step or expected_step < 0:
        raise ValueError('History step missing/stale; cannot infer warmup from absent fields')
    if expected_step < 30:
        return False
    if mode == 'off':
        return False
    if tuple(request.get('history_offsets', ())) != OFFSETS:
        raise ValueError('Missing or incorrect history offsets after warmup')
    current = torch.as_tensor(request.get('current_pose', []))
    history = torch.as_tensor(request.get('history_poses', []))
    if current.shape != (2, 7) or history.shape != (10, 2, 7):
        raise ValueError('Missing history after warmup')
    if not torch.isfinite(current).all() or not torch.isfinite(history).all():
        raise ValueError('Nonfinite evaluation history')
    quaternion_matrix(current[..., 3:])
    quaternion_matrix(history[..., 3:])
    return True
