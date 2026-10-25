"""Training-only perturbations, after normalization / vision token merging.

Mask replacement preserves sequence length, camera masks and mRoPE positions.
DeepStack uses the SAME patch mask so it cannot re-inject masked patch features.
"""
import torch
from torch import nn

from .input_perturbation_config import validate_config


class InputPerturbation(nn.Module):
    def __init__(self, config, state_dim, vision_dim, deepstack_count):
        super().__init__()
        self.config = validate_config(config, state_dim)
        self.require_sample_gates = self.config.get('require_sample_gates', False)
        state = self.config.get('state', {})
        self.state_enabled = state.get('enabled', False)
        self.drop_p = state.get('drop_p', 0.) if self.state_enabled else 0.
        std = [0.] * state_dim
        active = [False] * state_dim
        if self.state_enabled:
            for key, scale in [('joint_indices', 'joint_std'), ('gripper_indices', 'gripper_std')]:
                for i in state.get(key, []):
                    std[i] = state.get(scale, 0.)
                    active[i] = True
        # Python constants avoid uninitialized nonpersistent buffers after meta/to_empty.
        self.state_std, self.state_active = tuple(std), tuple(active)
        self.null_state = nn.Parameter(torch.zeros(state_dim)) if self.drop_p else None
        mask = self.config.get('visual_mask', {})
        self.mask_range = tuple(mask.get('ratio', [0., 0.])) if mask.get('enabled', False) else (0., 0.)
        self.mask_embedding = nn.Parameter(torch.zeros(vision_dim)) if self.mask_range[1] else None
        self.deepstack_masks = nn.ParameterList(
            [nn.Parameter(torch.zeros(vision_dim)) for _ in range(deepstack_count)] if self.mask_range[1] else []
        )
        noise = self.config.get('visual_noise', {})
        self.noise_range = tuple(noise.get('relative_std', [0., 0.])) if noise.get('enabled', False) else (0., 0.)

    def _reset_post_init_parameters(self):
        with torch.no_grad():
            for param in self.parameters():
                param.zero_()

    def _gate(self, gates, column, batch, device):
        if gates is None:
            if self.require_sample_gates:
                raise ValueError('Missing shared clean/augmentation sample gates')
            return torch.ones(batch, dtype=torch.bool, device=device)
        if gates.shape != (batch, 5) or gates.dtype != torch.bool:
            raise ValueError('Expected boolean gates [batch, 5]: branch,V6,A,B,C')
        # Enforce the clean branch even if a caller supplies inconsistent flags.
        return gates[:, 0].to(device) & gates[:, column].to(device)

    def perturb_state(self, state, sample_gates=None, paired_state_noise=None, paired_state_drop=None):
        if not self.training or not self.state_enabled:
            return state
        if paired_state_noise is not None or paired_state_drop is not None:
            if paired_state_noise is None or paired_state_drop is None:
                raise ValueError('Incomplete paired state perturbation plan')
            if paired_state_noise.shape != state.shape or paired_state_drop.shape != (len(state),):
                raise ValueError('Paired state perturbation shape mismatch')
            if self.null_state is None:
                raise ValueError('Paired state dropout requires the restored null embedding')
            active = state.new_tensor(self.state_active, dtype=torch.bool)
            empty = self.null_state.to(state.dtype) * active
            result = (state.float() + paired_state_noise).to(state.dtype)
            return torch.where(paired_state_drop[:, None], empty, result)
        if state.ndim != 2 or state.shape[-1] != len(self.state_std):
            raise ValueError('Expected normalized state [batch, max_state_dim]')
        gate = self._gate(sample_gates, 2, state.shape[0], state.device)[:, None]
        result = state
        if any(self.state_std):
            result = (state.float() + torch.randn_like(state, dtype=torch.float32)
                      * state.new_tensor(self.state_std, dtype=torch.float32)).to(state.dtype)
        if self.drop_p:
            drop = torch.rand((state.shape[0], 1), device=state.device) < self.drop_p
            active = state.new_tensor(self.state_active, dtype=torch.bool)
            empty = self.null_state.to(state.dtype) * active
            result = torch.where(drop, empty, result)
        return torch.where(gate, result, state)

    @staticmethod
    def _sample_range(bounds, batch, device):
        return torch.rand((batch, 1, 1, 1), device=device) * (bounds[1] - bounds[0]) + bounds[0]

    @staticmethod
    def _relative_noise(features, ratio, valid):
        # sigma = r * RMS(x), so E[||noise||^2] = r^2 * ||x||^2.
        # Detach the scale: the model cannot reduce noise through its derivative.
        x = features.float()
        rms = x.detach().square().mean(dim=-1, keepdim=True).sqrt()
        perturbed = (x + torch.randn_like(x) * rms * ratio).to(features.dtype)
        return torch.where(valid, perturbed, features)

    def perturb_visual(self, features, deepstack, image_masks, sample_gates=None):
        if not self.training or not (self.mask_range[1] or self.noise_range[1]):
            return features, deepstack
        if features.ndim != 4:
            raise ValueError('Expected visual features [batch, cameras, patches, channels]')
        batch, cameras, patches, _ = features.shape
        if self.mask_range[1] and len(deepstack) != len(self.deepstack_masks):
            raise ValueError('DeepStack stage count changed')
        valid = image_masks.to(torch.bool).reshape(batch, cameras, 1, 1)
        if self.noise_range[1]:
            noise_valid = valid & self._gate(sample_gates, 4, batch, features.device).reshape(batch, 1, 1, 1)
            ratio = self._sample_range(self.noise_range, batch, features.device)
            features = self._relative_noise(features, ratio, noise_valid)
            deepstack = [self._relative_noise(x, ratio, noise_valid) for x in deepstack]
        if self.mask_range[1]:
            ratio = self._sample_range(self.mask_range, batch, features.device)
            count = (ratio * patches).round().to(torch.long)
            ranks = torch.rand((batch, cameras, patches, 1), device=features.device).argsort(dim=2).argsort(dim=2)
            mask_valid = valid & self._gate(sample_gates, 3, batch, features.device).reshape(batch, 1, 1, 1)
            masked = (ranks < count) & mask_valid
            # Noise precedes masking: all masked inputs become learned constants.
            features = torch.where(masked, self.mask_embedding.to(features.dtype), features)
            deepstack = [torch.where(masked, self.deepstack_masks[i].to(x.dtype), x)
                         for i, x in enumerate(deepstack)]
        return features, deepstack


def parameter_names(model):
    """Exact allowlist for added parameters, including compiled model prefixes."""
    names = set()
    for prefix, module in model.named_modules():
        if isinstance(module, InputPerturbation):
            names.update(f'{prefix}.{name}' if prefix else name for name, _ in module.named_parameters())
    return names
