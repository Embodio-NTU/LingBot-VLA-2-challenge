"""Detached residual diagnostics with explicit active-sample denominators."""
import torch


def add_residual_fp32(token,residual):
    if token.shape!=residual.shape:raise ValueError('History injection shape mismatch')
    return (token.float()+residual.float()).to(token.dtype)


@torch.compiler.disable
def bf16_unchanged_elements(token,residual):
    with torch.no_grad():
        return (token.float()+residual.float()).to(torch.bfloat16)==token.to(torch.bfloat16)


def residual_metrics(residual, state_token, active=None):
    with torch.no_grad():
        values=residual.float()
        denominator=state_token.float().norm(dim=-1).clamp_min(1e-12)
        ratio=values.norm(dim=-1)/denominator
        if active is None:active=torch.ones_like(ratio,dtype=torch.bool)
        active=active.to(device=values.device,dtype=torch.bool)
        if active.shape!=ratio.shape:raise ValueError('History metric mask shape mismatch')
        count=active.sum().clamp_min(1)
        centered=(values-values.mean(0,keepdim=True)).norm(dim=-1)/denominator
        active_mean=(values*active[:,None]).sum(0,keepdim=True)/count
        active_centered=(values-active_mean).norm(dim=-1)/denominator
        unchanged=bf16_unchanged_elements(state_token,values)
        return {'history/residual_ratio_mean':ratio.mean(),
                'history/residual_ratio_p95':torch.quantile(ratio,.95),
                'history/residual_ratio_max':ratio.max(),
                'history/residual_ratio_active_mean':(ratio*active).sum()/count,
                'history/residual_centered_ratio_mean':centered.mean(),
                'history/residual_centered_ratio_active_mean':(active_centered*active).sum()/count,
                'history/active_fraction':active.float().mean(),
                'history/bf16_unchanged_fraction':unchanged.float().mean(),
                'history/bf16_unchanged_active_fraction':(unchanged.float()*active[:,None]).sum()/(count*values.shape[-1])}
