"""Bounded RGB-only depth estimation; ground-truth depth is not an input.

Callers must provide calibrated intrinsics from the same camera/frame. This
module does not invent calibration, perform full-dataset processing, or silently
fit scale to rendered depth. Table-plane calibration is not yet implemented.
"""
import torch


@torch.no_grad()
def estimate_depth(rgb_u8, intrinsics_normalized, moge, lingbot_depth):
    if rgb_u8.dtype!=torch.uint8 or rgb_u8.ndim!=4 or rgb_u8.shape[1]!=3:
        raise ValueError('Expected original unaugmented RGB uint8 [B,3,H,W]')
    if tuple(intrinsics_normalized.shape)!=(rgb_u8.shape[0],3,3):
        raise ValueError('Matching true normalized camera intrinsics are required')
    if not torch.isfinite(intrinsics_normalized).all():
        raise ValueError('Non-finite calibration')
    if not (intrinsics_normalized[:,0,0]>0).all() or not (intrinsics_normalized[:,1,1]>0).all():
        raise ValueError('Non-positive focal length')
    image=rgb_u8.float()/255.
    moge.eval().requires_grad_(False);lingbot_depth.eval().requires_grad_(False)
    first=moge.infer(image,resolution_level=3,num_tokens=256,apply_mask=False)['depth']
    if not torch.isfinite(first).all(): raise ValueError('MoGe produced invalid initial depth')
    result=lingbot_depth.infer(image,depth_in=first,intrinsics=intrinsics_normalized,
                             resolution_level=3,num_tokens=256,apply_mask=False,enable_depth_mask=False)
    if not torch.isfinite(result['depth']).all(): raise ValueError('LingBot-Depth produced invalid depth')
    return result


def normalize_intrinsics(pixel_intrinsics,height,width):
    k=pixel_intrinsics.clone()
    k[...,0,:]/=width
    k[...,1,:]/=height
    return k
