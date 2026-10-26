"""Exact forward batching for frozen non-overlapping Wan patch convolutions.

Only inputs and weights that require no gradients take this path. The released
Conv3d remains the fallback for any differentiable use or disabled experiment.
"""
import types
import torch


def frozen_patch_forward(self, x):
    if (not self._s1_fast_frozen_patch or x.requires_grad or self.weight.requires_grad
            or (self.bias is not None and self.bias.requires_grad)):
        self._s1_patch_fallback_calls += 1
        return self._conv_forward(x, self.weight, self.bias)
    if x.ndim != 5 or x.shape[-2] % 2 or x.shape[-1] % 2:
        return self._conv_forward(x, self.weight, self.bias)
    batch, channels, frames, height, width = x.shape
    cols = x.reshape(batch, channels, frames, height//2, 2, width//2, 2)
    cols = cols.permute(0, 1, 4, 6, 2, 3, 5).reshape(batch, channels*4, -1)
    matrix = self.weight.flatten(1)[None].expand(batch, -1, -1)
    if self.bias is None:
        result = torch.bmm(matrix, cols)
    else:
        bias = self.bias[None, :, None].expand(batch, -1, cols.shape[-1])
        result = torch.baddbmm(bias, matrix, cols)
    self._s1_patch_fast_calls += 1
    return result.reshape(batch, self.out_channels, frames, height//2, width//2)


def install_frozen_wan_patch(model, enabled=True):
    modules = []
    for expert in (model.video_expert, model.rgb_expert):
        module = expert.patch_embedding
        if any(module is prior for prior in modules):
            continue
        if (module.kernel_size != (1, 2, 2) or module.stride != (1, 2, 2)
                or module.padding != (0, 0, 0) or module.dilation != (1, 1, 1)
                or module.groups != 1 or module.padding_mode != 'zeros'):
            raise ValueError('Only the validated Wan non-overlapping patch layout is supported')
        module._s1_fast_frozen_patch = enabled
        module._s1_patch_fast_calls = 0
        module._s1_patch_fallback_calls = 0
        module.forward = types.MethodType(frozen_patch_forward, module)
        modules.append(module)
    return modules
