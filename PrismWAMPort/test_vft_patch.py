import json,torch
from vft_patch import PatchProjection

def check(device='cpu'):
    torch.manual_seed(509)
    dtype=torch.bfloat16 if str(device).startswith('cuda') else torch.float64
    x=torch.randn(13,24,device=device,dtype=dtype,requires_grad=True)
    w=torch.randn(7,3,2,2,2,device=device,dtype=dtype,requires_grad=True)
    b=torch.randn(7,device=device,dtype=dtype,requires_grad=True)
    expected=torch.baddbmm(b[None,None,:].expand(13,-1,-1),x[:,None,:],w.flatten(1).T[None].expand(13,-1,-1)).squeeze(1)
    actual=PatchProjection.apply(x,w,b)
    assert torch.equal(actual,expected)
    if dtype==torch.float64:
        assert torch.autograd.gradcheck(PatchProjection.apply,(x,w,b))
    else:
        grads=torch.autograd.grad(actual.float().square().mean(),(x,w,b))
        assert all(torch.isfinite(g).all() and g.any() for g in grads)
    return {'status':'PASS_PREFIX_PATCH','forward_exact':True,'device':str(device),'gradcheck':dtype==torch.float64}

if __name__=='__main__':print(json.dumps(check()))
