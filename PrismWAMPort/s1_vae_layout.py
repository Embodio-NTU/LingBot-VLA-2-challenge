"""Opt-in channels-last execution for frozen depth-VAE Conv3d operations.

Architecture, registered tensors, dtype, padding and temporal-cache code stay
unchanged. cuDNN arithmetic can change BF16 outputs; the flag belongs in strict
run/checkpoint provenance. Cached layout copies are unregistered and disposable.
"""
import types
import torch

POLICY_VERSION = 'frozen_conv3d_channels_last_v1'


def _conv_forward(self, x, weight, bias):
    original = self._s1_vae_layout_original
    if (not self._s1_vae_layout_enabled or x.requires_grad or weight.requires_grad
            or (bias is not None and bias.requires_grad)):
        return original(x, weight, bias)
    key = (weight.data_ptr(), weight._version, weight.device, weight.dtype,
           tuple(weight.shape), tuple(weight.stride()))
    if self._s1_vae_layout_cache_key != key:
        self._s1_vae_layout_weight = weight.contiguous(memory_format=torch.channels_last_3d)
        self._s1_vae_layout_cache_key = key
    return original(x.contiguous(memory_format=torch.channels_last_3d),
                    self._s1_vae_layout_weight, bias)


def install_vae_channels_last(vae, enabled=False):
    """Install/toggle only Conv3d dispatch; disabling releases cached copies."""
    if not isinstance(enabled, bool):
        raise TypeError('VAE layout option must be a bool')
    count = 0
    for module in vae.modules():
        if not isinstance(module, torch.nn.Conv3d):
            continue
        count += 1
        if not hasattr(module, '_s1_vae_layout_original'):
            module._s1_vae_layout_original = module._conv_forward
            module._s1_vae_layout_cache_key = None
            module._s1_vae_layout_weight = None
            module._conv_forward = types.MethodType(_conv_forward, module)
        module._s1_vae_layout_enabled = enabled
        if not enabled:
            module._s1_vae_layout_weight = None
            module._s1_vae_layout_cache_key = None
    return {'enabled': enabled, 'policy': POLICY_VERSION, 'conv3d_modules': count,
            'input_gradient_fallback': True, 'registered_weights_changed': False}
