"""Pure S1 contracts: causal windows, masks, deterministic sampling and schedules.

The objective is reconstructed, not unpublished Star training reproduction.
"""
import hashlib
import math
import random
from dataclasses import dataclass, asdict
import numpy as np
import torch

STATS_SHA256 = '2a4ca0120519bea8d03d5c0495640e40daa40e7dac48e0c00abc8bc074cf0546'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def seed_for(seed, *parts):
    key = repr((seed, *parts)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2**63 - 1)


def generator(seed, *parts):
    return torch.Generator().manual_seed(seed_for(seed, *parts))


def window_indices(length, anchor):
    if length < 1 or not 0 <= anchor < length:
        raise ValueError('Invalid episode length/anchor')
    history = np.maximum(anchor + np.arange(-16, 1, 4), 0)
    depth = anchor + np.arange(0, 33, 4)
    action = anchor + np.arange(1, 33)
    return dict(history=history, depth=np.minimum(depth, length-1),
                action=np.minimum(action, length-1), depth_valid=depth < length,
                action_valid=action < length, state=anchor)


def latent_valid(frame_valid):
    """Causal VAE factor4: first frame, then groups of four.

Conservative policy: a tail latent is supervised only if ALL its input frames
are real. Causal earlier context is also required. Unlike upstream any-valid
policy, mixed real/padded latent groups never become targets.
"""
    if frame_valid.ndim != 2 or frame_valid.shape[1] != 9:
        raise ValueError('Star requires nine frame masks')
    if ((~frame_valid[:, :-1]) & frame_valid[:, 1:]).any():
        raise ValueError('Only right padding is supported')
    tail = frame_valid[:, 1:].reshape(-1, 2, 4).all(-1)
    return torch.cat((frame_valid[:, :1], tail), 1).cumprod(1).bool()


def masked_mse(pred, target, valid, temporal_dim):
    if pred.shape != target.shape or valid.shape != (pred.shape[0], pred.shape[temporal_dim]):
        raise ValueError('Loss/mask shape mismatch')
    shape = [pred.shape[0]] + [1] * (pred.ndim-1)
    shape[temporal_dim] = valid.shape[1]
    mask = valid.to(pred.device).reshape(shape).expand_as(pred)
    error = (pred.float()-target.float()).square()
    # Empty-action terminal examples contribute zero, not NaN or fake targets.
    return torch.where(mask, error, 0.).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)


def depth_text_mask(context_mask, drop, proprio_tokens=1):
    if proprio_tokens < 1 or context_mask.shape[-1] <= proprio_tokens:
        raise ValueError('Text followed by proprio tokens required')
    result = context_mask.clone()
    result[:, :-proprio_tokens] &= ~drop[:, None].to(result.device)
    return result


def depth_rgb_edge_mask(base, batch, rgb_len, depth_len, drop):
    mask = base[None].expand(batch, -1, -1).clone()
    mask[:, rgb_len:rgb_len+depth_len, :rgb_len] &= ~drop.to(mask.device)[:, None, None]
    return mask


@dataclass(frozen=True)
class S1Config:
    seed: int = 20261022
    total_updates: int = 3000
    warmup_updates: int = 200
    lr: float = 1e-4
    min_lr: float = 2e-5
    accumulation: int = 16
    microbatch: int = 1
    cpu_prefetch: bool = False
    vae_channels_last: bool = False
    ramp_updates: int = 300
    clip_drop: float = .5
    text_drop: float = .2
    edge_drop: float = .3
    style_probability: float = .5
    photo_probability: float = 1.
    timestep_coupling: str = 'shared'
    beta1: float = .9
    beta2: float = .95
    weight_decay: float = .01
    max_grad_norm: float = 1.
    # Objective (step900 regression fixes). Defaults reproduce the original S1
    # objective and are left out of as_dict, so legacy provenance is unchanged.
    lambda_depth: float = 1.    # teacher-depth flow term; the teacher is not ground truth
    lambda_action: float = 1.   # action flow term
    anchor_depth: float = 0.    # match original Star's depth prediction on the same inputs
    anchor_action: float = 0.   # match original Star's action prediction on the same inputs
    lora_bound: float | None = None  # per-token VLM LoRA delta cap relative to the frozen projection
    # Depth-expert image-port topology. 'convex_replace_v2' hands the near-idle
    # CLIP port to the VLM on a forced schedule; see s1_port.py for the evidence.
    topology: str = 'lora_residual_v1'
    gate_target: float = 0.      # final scheduled CLIP->VLM replacement fraction
    gate_ramp_updates: int = 1   # updates spent going from 0 to gate_target
    gate_start_updates: int = 0  # updates held at 0 before the ramp begins
    gate_offset: float = 0.      # per-layer learned deviation cap around the schedule

    def __post_init__(self):
        from s1_port import TOPOLOGIES, TOPOLOGY_V2
        weights = (self.lambda_depth, self.lambda_action, self.anchor_depth, self.anchor_action)
        if any(not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError('Objective weights must be finite and nonnegative')
        if self.lambda_action == 0 and self.anchor_action == 0:
            raise ValueError('The action path needs a supervised or anchored term')
        if self.lora_bound is not None and not (math.isfinite(self.lora_bound) and self.lora_bound > 0):
            raise ValueError('LoRA bound must be positive or None')
        if self.topology not in TOPOLOGIES:
            raise ValueError('Unknown adapter topology')
        if not 0. <= self.gate_target <= 1. or self.gate_ramp_updates < 1 or self.gate_start_updates < 0:
            raise ValueError('Invalid gate schedule')
        if not 0. <= self.gate_offset <= .5:
            raise ValueError('Gate offset cap must lie in [0,0.5]')
        if self.gate_target and self.gate_offset and self.gate_target + self.gate_offset > 1.:
            raise ValueError('Schedule plus offset must stay inside the convex range')
        if self.topology == TOPOLOGY_V2:
            if self.lora_bound is not None:
                raise ValueError('The convex replacement port has no LoRA to bound')
            if not self.gate_target > 0:
                raise ValueError('Replacing the CLIP port requires a positive gate target')
            if self.gate_start_updates + self.gate_ramp_updates > self.total_updates:
                raise ValueError('Gate schedule must complete inside the horizon')
        elif self.gate_target or self.gate_offset:
            raise ValueError('The LoRA-residual topology has no scheduled gain')
        if not isinstance(self.vae_channels_last, bool):
            raise TypeError('VAE execution mode must be an explicit bool')
        if self.microbatch not in (1, 4, 8, 16):
            raise ValueError('Unsupported microbatch')
        if not 0 < self.warmup_updates < self.total_updates or self.accumulation < 1:
            raise ValueError('Invalid schedule or accumulation')
        if self.timestep_coupling not in ('shared', 'independent'):
            raise ValueError('Unknown timestep coupling')

    def lr_for_update(self, update):
        """Zero-based next update; first LR=peak/warmup, last LR=floor."""
        if not 0 <= update < self.total_updates:
            raise ValueError('Update outside configured horizon')
        if update < self.warmup_updates:
            return self.lr * (update+1) / self.warmup_updates
        fraction = (update-self.warmup_updates) / max(1, self.total_updates-self.warmup_updates-1)
        return self.min_lr + .5*(self.lr-self.min_lr)*(1+math.cos(math.pi*fraction))

    def ramp(self, update):
        return min(max(update / self.ramp_updates, 0.), 1.)

    def gain_for_update(self, update):
        from s1_port import scheduled_gain
        return scheduled_gain(update, self.gate_start_updates, self.gate_ramp_updates, self.gate_target)

    def decisions(self, update, gen, batch=1):
        ramp = self.ramp(update)
        return {name: torch.rand(batch, generator=gen) < probability*(1. if name == 'photo' else ramp) for name, probability in
                [('clip', self.clip_drop), ('text', self.text_drop), ('edge', self.edge_drop),
                 ('style', self.style_probability), ('photo', self.photo_probability)]}

    def as_dict(self):
        values = asdict(self)
        for name, default in OBJECTIVE_DEFAULTS.items():
            if values[name] == default:
                del values[name]
        return values

    @property
    def uses_star_anchor(self):
        return self.anchor_depth > 0 or self.anchor_action > 0


OBJECTIVE_DEFAULTS = {'lambda_depth': 1., 'lambda_action': 1., 'anchor_depth': 0., 'anchor_action': 0.,
                      'lora_bound': None, 'topology': 'lora_residual_v1', 'gate_target': 0.,
                      'gate_ramp_updates': 1, 'gate_start_updates': 0, 'gate_offset': 0.}


class SampleStream:
    """Synchronous, no-prefetch rank-strided shuffled stream.

Cursor counts consumed local samples. No worker state is hidden from resume.
Each complete global epoch visits every index exactly once; ranks can straddle
an epoch boundary, so a global batch can repeat an index across that boundary.
"""
    def __init__(self, size, seed, rank=0, world=1):
        if size < 1 or not 0 <= rank < world:
            raise ValueError('Invalid sample stream')
        self.size, self.seed, self.rank, self.world = size, seed, rank, world
        self.cursor = 0
        self._epoch, self._order = None, None

    def next(self):
        ordinal = self.cursor*self.world+self.rank
        epoch, position = divmod(ordinal, self.size)
        if epoch != self._epoch:
            self._order = torch.randperm(self.size, generator=generator(self.seed, 'epoch', epoch)).tolist()
            self._epoch = epoch
        self.cursor += 1
        return self._order[position], ordinal

    def state_dict(self):
        return {k: getattr(self, k) for k in ('size', 'seed', 'rank', 'world', 'cursor')}

    def load_state_dict(self, state):
        for k in ('size', 'seed', 'rank', 'world'):
            if state[k] != getattr(self, k):
                raise ValueError('Sampler mismatch: '+k)
        self.cursor = state['cursor']
        self._epoch = self._order = None


def sample_flow(schedulers, clean, gen, coupling='shared'):
    # CPU FP32 RNG is explicit and portable; source shift/weight/target retained.
    u = torch.rand((clean[0].shape[0],), generator=gen)
    ts, noisy, targets = [], [], []
    for i, (scheduler, x) in enumerate(zip(schedulers, clean)):
        if i and coupling == 'independent':
            u = torch.rand((x.shape[0],), generator=gen)
        t = scheduler._phi(u, scheduler.shift)*scheduler.num_train_timesteps
        t = t.to(x.device)
        n = torch.randn(x.shape, generator=gen).to(x)
        ts.append(t); noisy.append(scheduler.add_noise(x, n, t))
        targets.append(scheduler.training_target(x, n, t))
    return ts, noisy, targets


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
