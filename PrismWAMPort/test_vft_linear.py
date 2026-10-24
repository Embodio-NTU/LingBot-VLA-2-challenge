"""Frozen-forward equivalence and actual gradient checks for SFT projections."""
import json
import torch
from torch.nn import functional as F
from vft_linear import frozen_linear_forward


def check(device='cpu'):
    torch.manual_seed(302)
    dtype=torch.bfloat16 if str(device).startswith('cuda') else torch.float64
    # An action suffix is a non-contiguous slice of mixed attention.
    width,out_dim=(5120,1024) if str(device).startswith('cuda') else (7,5)
    module=torch.nn.Linear(width,out_dim,device=device,dtype=dtype).requires_grad_(False)
    x=torch.randn(4,69,width,device=device,dtype=dtype)[:,37:]
    assert not x.is_contiguous()
    with torch.no_grad():original=module(x)
    module.requires_grad_(True)
    with torch.no_grad():
        default=module(x);stable=frozen_linear_forward(module,x)
    assert torch.equal(original,stable),'Unfreezing changed frozen-policy forward'
    assert torch.equal(module(x.contiguous()),frozen_linear_forward(module,x.contiguous()))
    # Use the SAME upstream derivative for both paths. Squaring two BF16
    # forwards that differ in arithmetic also changes their loss derivative.
    # Compare against FP32 analytic matrix derivatives, not a second BF16
    # implementation with a different batch-reduction rounding order.
    x=x.detach().requires_grad_();output=frozen_linear_forward(module,x)
    upstream=torch.randn_like(output)/output.numel()
    actual=torch.autograd.grad(output,(x,module.weight,module.bias),upstream)
    oracle_dtype=torch.float32 if dtype==torch.bfloat16 else torch.float64
    xd=x.detach().to(oracle_dtype);wd=module.weight.detach().to(oracle_dtype);dy=upstream.to(oracle_dtype)
    expected=(dy@wd,torch.einsum('bso,bsi->oi',dy,xd),dy.sum((0,1)))
    errors=[]
    assert all(torch.isfinite(g).all() and g.any() for g in actual)
    for a,b in zip(actual,expected):
        relative=float(torch.linalg.vector_norm(a.to(oracle_dtype)-b)/torch.linalg.vector_norm(b))
        if dtype==torch.bfloat16:
            # BF16 BMM and its batch sum each round to the tensor dtype.
            assert relative < 2*torch.finfo(dtype).eps,relative
        else:torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-6)
        errors.append(relative)
    return {'status':'PASS_FROZEN_LINEAR_ARITHMETIC','device':str(device),'dtype':str(dtype),
            'frozen_forward_exact':True,'default_unfreeze_forward_exact':torch.equal(original,default),
            'default_unfreeze_max_abs':float((original.float()-default.float()).abs().max()),
            'gradient_oracle':True,'gradient_relative_l2_errors':errors}


if __name__=='__main__':print(json.dumps(check()))
