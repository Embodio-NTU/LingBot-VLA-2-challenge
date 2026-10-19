"""Persist repeated-kernel and prefix/velocity evidence before failing checks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from RTC.runtime import load_baseline, model_inputs
from RTC.sampler import sample_actions


def main(a):
    out=Path(a.output);out.mkdir(exist_ok=False)
    base=load_baseline(a.deployment,a.source)
    raw={f'observation.images.{k}':np.zeros((256,256,3),np.uint8)
         for k in ('cam_high','cam_left_wrist','cam_right_wrist')}
    raw.update({'observation.state':np.zeros(14,np.float32),'task':'Click the bell.'})
    inputs=model_inputs(base,base._prepare_model_input(raw))
    noise=torch.randn(1,50,55,generator=torch.Generator().manual_seed(0)).cuda().bfloat16()
    model=base.vla.model
    original_velocity=model.predict_velocity
    original_prefix=model.embed_prefix
    traces=[];prefixes=[]
    def velocity(*args,**kwargs):
        v=original_velocity(*args,**kwargs)
        traces[-1].append(dict(x=args[3].detach().float().cpu().clone(),
                               t=args[4].detach().float().cpu().clone(),
                               v=v.detach().float().cpu().clone()))
        return v
    def prefix(*args,**kwargs):
        value=original_prefix(*args,**kwargs)
        prefixes.append(value[0].detach().float().cpu())
        return value
    model.predict_velocity=velocity;model.embed_prefix=prefix
    results=[];labels=['upstream1','upstream2','original1','original2','upstream3','grad1','grad2']
    for label in labels:
        traces.append([])
        with torch.no_grad():
            if label.startswith('upstream'):
                z=model.sample_actions(**inputs,noise=noise.clone())
            else:
                z=sample_actions(model,**inputs,noise=noise.clone(),grad_kernel=label.startswith('grad'))
        results.append(z.cpu().float())
    def diff(a,b):
        d=(a-b).abs()
        return dict(equal=bool(torch.equal(a,b)),max=float(d.max()),mean=float(d.mean()),different=int((d!=0).sum()))
    report={}
    for left,right in ((0,1),(1,2),(2,3),(2,4),(5,6)):
        report[f'{labels[left]}:{labels[right]}']=dict(output=diff(results[left],results[right]),prefix=diff(prefixes[left],prefixes[right]),
             steps=[{k:diff(x[k],y[k]) for k in x} for x,y in zip(traces[left],traces[right])])
    torch.save(dict(labels=labels,results=results,traces=traces,prefixes=prefixes),out/'diagnostics.pt')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','deployment','output'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
