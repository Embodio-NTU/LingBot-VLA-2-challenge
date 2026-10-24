"""Fixed action-only diagnostics. No depth or reference loss is computed."""
import torch
from s1_monitor import validation_indices
from s1_logic import capture_rng,restore_rng,generator

@torch.no_grad()
def evaluate(runtime,dataset,config,indices=None):
    indices=validation_indices(dataset) if indices is None else indices
    rng=capture_rng();gates=[layer.theta.detach().clone() for layer in runtime.adapter.layers];rows=[]
    try:
        for index in indices:
            for clip_drop in (False,True):
                for vlm_on in (True,False):
                    restore_rng(rng);gen=generator(config.seed,'fixed_validation',index)
                    sample=dataset.get(index,gen,False,False)
                    decisions={k:torch.zeros(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')}
                    decisions['clip'].fill_(clip_drop)
                    for layer,gate in zip(runtime.adapter.layers,gates):layer.theta.copy_(gate if vlm_on else torch.zeros_like(gate))
                    encoded=runtime.encode(sample,gen,decisions,config);loss,_=runtime.loss(encoded)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite held-out action loss')
                    rows.append({'identity':sample['identity'],'clip_dropped':clip_drop,'vlm_on':vlm_on,
                                 'losses':[0.,float(loss)],'depth_loss_computed':False,'reference_computed':False})
                    del encoded,loss,sample
    finally:
        for layer,gate in zip(runtime.adapter.layers,gates):layer.theta.copy_(gate)
        restore_rng(rng)
    return {'cases':rows,'heldout_windows':len(indices),'reference_computed':False,
            'note':'Fixed action-flow diagnostic; temporary gate ablation restored exactly; not rollout success'}
