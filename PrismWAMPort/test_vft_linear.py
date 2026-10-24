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
    # Compare each gradient against an independent per-batch linear oracle.
    x=x.detach().requires_grad_();loss=frozen_linear_forward(module,x).float().square().mean()
    actual=torch.autograd.grad(loss,(x,module.weight,module.bias))
    oracle=torch.stack([F.linear(row,module.weight,module.bias) for row in x])
    expected=torch.autograd.grad(oracle.float().square().mean(),(x,module.weight,module.bias))
    tol=dict(atol=2e-6,rtol=.03) if dtype==torch.bfloat16 else dict(atol=1e-9,rtol=1e-6)
    assert all(torch.isfinite(g).all() and g.any() for g in actual)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,**tol)
    return {'status':'PASS_FROZEN_LINEAR_ARITHMETIC','device':str(device),'dtype':str(dtype),
            'frozen_forward_exact':True,'default_unfreeze_forward_exact':torch.equal(original,default),
            'default_unfreeze_max_abs':float((original.float()-default.float()).abs().max()),
            'gradient_oracle':True}


if __name__=='__main__':print(json.dumps(check()))
