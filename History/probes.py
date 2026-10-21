"""History conditions for independent, frozen checkpoint diagnostics."""
from contextlib import contextmanager
import random

import numpy as np
import torch
from History.perturbations import oscillate
from History.target_memory import ARM_INDICES, target_features, target_spec


@contextmanager
def isolated_rng(seed):
    python_state=random.getstate();numpy_state=np.random.get_state()
    devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            yield
        finally:
            random.setstate(python_state);np.random.set_state(numpy_state)


def history_residual(batch, history, mode, donor=None, seed=190042):
    if not history.enabled or mode=='off':return None,None,None
    kind=history.encoder.kind
    spec=target_spec(kind)
    def inputs(values):
        if kind=='target_v2':
            return values['history_raw'].float(),values['history_valid'].bool(),values['history_gripper_global'].float()
        offsets=torch.tensor(spec['offsets'],device=values['history_dense'].device)
        selected=torch.cat((torch.zeros(1,device=offsets.device,dtype=offsets.dtype),offsets))
        raw=values['history_dense'][:,selected].float()
        valid=values['history_step'][:,None]>=offsets
        return raw,valid,None
    raw,valid,global_features=inputs(batch)
    if mode=='other_episode':
        raw,donor_valid,global_features=inputs(donor)
        valid=valid & donor_valid
    elif mode=='oscillation':
        generator=torch.Generator(device=raw.device).manual_seed(seed)
        offsets=torch.tensor(spec['offsets'],device=raw.device)[None].expand(len(raw),-1)
        past,_=oscillate(raw[:,1:],valid,offsets,generator,probability=1.)
        raw=torch.cat((raw[:,:1],past),1)
    elif mode!='normal':raise ValueError('Unknown frozen probe history mode')
    if spec['target_dim']==12:raw=raw[...,list(ARM_INDICES)]
    features=target_features(raw,valid=valid,kind=kind,fk=history.encoder.fk)
    active=valid.sum(-1)>=spec['min_valid']
    _,residual,action=history.encoder(features,active,torch.zeros(len(raw),768,device=raw.device),global_features,return_action=True)
    return residual,action,active
