"""Batch the original per-patch GEMMs without changing BF16 accumulation.

PyTorch's slow Conv3D initializes every output channel with bias separately.
For one full patch per input, vol2col is identity. A batched add-bias GEMM
preserves that arithmetic and avoids millions of scalar fill/copy operations.
An ordinary F.linear over all patches is NOT numerically equivalent in BF16.
"""
import copy
import types
import torch


def project_flat_patches(self, hidden_states):
    weight=self.proj.weight
    patches=hidden_states.reshape(-1, weight[0].numel()).to(dtype=weight.dtype)
    count=patches.shape[0]
    matrix=weight.flatten(1).T[None].expand(count,-1,-1)
    if self.proj.bias is None:
        return torch.bmm(patches[:,None,:],matrix).squeeze(1)
    bias=self.proj.bias[None,None,:].expand(count,-1,-1)
    return torch.baddbmm(bias,patches[:,None,:],matrix).squeeze(1)


def install_patch_projection(patch_embed):
    proj=patch_embed.proj
    expected=(patch_embed.temporal_patch_size,patch_embed.patch_size,patch_embed.patch_size)
    if (proj.kernel_size!=expected or proj.stride!=expected or proj.padding!=(0,0,0)
            or proj.dilation!=(1,1,1) or proj.groups!=1):
        raise ValueError('Direct projection requires one complete non-overlapping patch per convolution input')
    patch_embed.forward=types.MethodType(project_flat_patches,patch_embed)


def install_frozen_patch_projection(wrapper):
    """Keep reference/inference modules unchanged while sharing frozen tensors."""
    parent=wrapper
    for name in ('qwenvl','model','visual','patch_embed'):
        child=copy.copy(getattr(parent,name))
        child._modules=dict(child._modules)
        setattr(parent,name,child)
        parent=child
    install_patch_projection(parent)
