"""Parent-exact patch projection with bounded, ordinary linear gradients.

The frozen prefix uses one batched GEMM per patch to preserve Conv3D BF16
arithmetic. Its naive backward expands a weight gradient per image patch.
Retain that exact forward and sum weight gradients with a matrix product.
"""
import types
import torch

class PatchProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,patches,weight,bias):
        ctx.save_for_backward(patches,weight);ctx.has_bias=bias is not None
        matrix=weight.flatten(1).T[None].expand(patches.shape[0],-1,-1)
        if bias is None:out=torch.bmm(patches[:,None,:],matrix)
        else:out=torch.baddbmm(bias[None,None,:].expand(patches.shape[0],-1,-1),patches[:,None,:],matrix)
        return out.squeeze(1)
    @staticmethod
    def backward(ctx,grad):
        patches,weight=ctx.saved_tensors
        dx=grad@weight.flatten(1) if ctx.needs_input_grad[0] else None
        dw=(grad.T@patches).reshape_as(weight) if ctx.needs_input_grad[1] else None
        db=grad.sum(0) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return dx,dw,db

def patch_forward(self,hidden_states):
    w=self.proj.weight
    patches=hidden_states.reshape(-1,w[0].numel()).to(w.dtype)
    return PatchProjection.apply(patches,w,self.proj.bias)

def install(prefix):
    module=prefix.flow.qwenvl_with_expert.qwenvl.model.visual.patch_embed
    module.forward=types.MethodType(patch_forward,module)
