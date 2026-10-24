"""Keep frozen Star's BF16 linear arithmetic when unfreezing base weights.

PyTorch 2.9 Linear falls back to matmul for a non-contiguous 3D input.
matmul's should_fold switches from BMM to flattened MM when weight requires
grad, even under no_grad. An action slice of joint attention has precisely
this layout. Explicit BMM preserves the original frozen forward and remains
fully differentiable; no parameter or objective is changed.
"""
import os
import types
import torch
from torch import nn
from torch.nn import functional as F


def frozen_linear_forward(module, x):
    if (x.ndim == 3 and not x.is_contiguous()
            and x.stride(0) != x.stride(1) * x.shape[1]):
        out = torch.bmm(x, module.weight.t()[None].expand(x.shape[0], -1, -1))
        if module.bias is not None:
            out.add_(module.bias)
        return out
    return F.linear(x, module.weight, module.bias)


def install_frozen_linear_arithmetic(model, named, groups):
    if os.environ.get('TORCH_LINEAR_FLATTEN_3D', '0') not in ('', '0'):
        raise ValueError('Unsupported TORCH_LINEAR_FLATTEN_3D override')
    base = {id(p) for name,p in named.items() if groups[name] != 'adapter'}
    patched=[]
    for name,module in model.named_modules():
        if isinstance(module,nn.Linear) and id(module.weight) in base:
            module.forward=types.MethodType(frozen_linear_forward,module)
            patched.append(name)
    if not patched:raise ValueError('No trainable base projections found')
    return patched
