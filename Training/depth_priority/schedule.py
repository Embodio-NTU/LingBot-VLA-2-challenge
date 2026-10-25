"""Step-indexed depth-weight ramp and per-sample RGB-cut ratios.

Everything is a pure function of (seed, step, rank, micro-batch index), so a
strict resume replays the same schedule without extra checkpoint state.
"""
import hashlib

import torch


class DepthPriority:
    def __init__(self, train, seed, rank):
        self.cfg = train.get('depth_priority') or {}
        self.enabled = bool(self.cfg)
        self.cut_enabled = False
        self.seed, self.rank = int(seed), int(rank)
        if not self.enabled:
            return
        align = train['align_params']
        self.base = float(align['depth_loss_weight'])
        self.future_base = float(align.get('future_depth_loss_weight', 1.))
        weights = self.cfg['depth_weight']
        self.target = float(weights['target'])
        self.future_target = float(weights.get('future_target', self.future_base))
        self.cut = self.cfg.get('action_rgb_cut') or {}
        self.cut_enabled = bool(self.cut.get('enabled'))

    def progress(self, step):
        return min(max((step - self.cfg['start_step']) / self.cfg['ramp_steps'], 0.), 1.)

    def weights(self, step):
        """Linearly ramp both depth weights from their saved base values."""
        f = self.progress(step)
        return (self.base + f * (self.target - self.base),
                self.future_base + f * (self.future_target - self.future_base))

    def extra_loss(self, step, depth_loss, future_depth_loss):
        """Top-up on losses already scaled by the base weights inside the model."""
        weight, future = self.weights(step)
        extra = (weight / self.base - 1.) * depth_loss
        if not isinstance(future_depth_loss, (int, float)):
            extra = extra + (future / self.future_base - 1.) * future_depth_loss
        return extra

    def cut_probability(self, step):
        return self.progress(step) * float(self.cut.get('sample_p', 0.)) if self.cut_enabled else 0.

    def cut_ratios(self, step, micro_index, batch_size):
        """[B] float32 cut ratio per sample; zero for samples outside the gate."""
        key = f'{self.seed}:{int(step)}:{self.rank}:{int(micro_index)}:depth-priority-cut'
        generator = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little') >> 1)
        gate, uniform = torch.rand((2, batch_size), generator=generator)
        low, high = self.cut['ratio']
        ratio = low + (high - low) * uniform
        return torch.where(gate < self.cut_probability(step), ratio, torch.zeros_like(ratio))

    def metrics(self, step):
        weight, future = self.weights(step)
        return {'align/depth_priority_depth_weight': weight,
                'align/depth_priority_future_depth_weight': future,
                'align/depth_priority_cut_sample_p': self.cut_probability(step)}
