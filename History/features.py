"""Identical feature normalization for training, serving and information probes."""
import torch


def normalize_features(features,mean,std,spec):
    dimensions=spec['norm_dim']
    normalized=(features[...,:dimensions]-mean)/std
    if spec['per_frame']:
        valid=features[...,-1]
        if not ((valid==0)|(valid==1)).all():raise ValueError('Invalid frame validity value')
        normalized=normalized.masked_fill(~valid.bool()[...,None],0)
        if spec['kind']=='target_v2':
            ages=-features[...,-2]*spec['age_scale']
            delta=ages-torch.cat((torch.zeros_like(ages[:,:1]),ages[:,:-1]),1)
            previous=torch.cat((torch.ones_like(valid[:,:1]),valid[:,:-1]),1).bool()
            velocity_valid=valid.bool() & previous & (delta.abs()>1e-6)
            normalized[...,18:24]=normalized[...,18:24].masked_fill(~velocity_valid[...,None],0)
    return torch.cat((normalized,features[...,dimensions:]),-1)
