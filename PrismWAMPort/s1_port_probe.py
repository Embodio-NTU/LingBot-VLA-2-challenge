"""One-GPU bounded architecture probe; no warm start and no optimizer updates.

Temporary seeded projection tests interfaces only. It is never an initialization
choice for the formal run. Uses clean training windows, not evaluation fixtures.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from s1_process_title import set_training_title
TITLE = set_training_title()
import torch
from s1_elastic import GlobalSampler, atomic_json, partition_update
from s1_logic import S1Config, generator
from s1_microbatch import encode_microbatch
from s1_optim import checked_trainables, frozen_digest
from s1_supervisor import WorkerControl


def main():
    p=argparse.ArgumentParser()
    for key in ('root','manifest','prefix-export','out','attempt','config'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--updates',type=int,required=True)
    a=p.parse_args()
    if int(os.environ['WORLD_SIZE'])!=1 or not os.environ.get('S1_ATTEMPT_TOKEN'):
        raise ValueError('This zero-update model probe requires one owned GPU')
    config=S1Config(**json.loads(Path(a.config).read_text()))
    policy=json.loads((Path(a.out)/'run_policy.json').read_text())
    from s1_port_policy import make_policy
    if policy['purpose']!='validation' or policy!=make_policy(a.config,a.manifest,a.prefix_export,
            policy['calibration_receipt'],'validation',1,a.updates):
        raise ValueError('Probe policy mismatch')
    torch.cuda.set_device(0);torch.set_num_threads(4);torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    os.environ['PRISMWAM_WEIGHTS_ROOT']=str(Path(a.root)/'weights')
    from s1_data import CleanWindows
    from s1_runtime import S1Runtime
    from adapter import predict_noise
    runtime=S1Runtime(Path(a.root),Path(a.prefix_export),'cuda:0',config=config,
                      optimize_vae_channels_last=config.vae_channels_last)
    named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
    if len(named)!=42 or sum(p.numel() for p in named.values())!=3278120:
        raise ValueError('Reviewed v2 trainables differ')
    before=frozen_digest(runtime.model,runtime.prefix)
    control=WorkerControl(a.attempt)
    if not control.phase('training',0):raise SystemExit(75)
    data=CleanWindows(a.manifest,'train',str(Path(a.root)/'reference/robotwin'),verify_hashes=True)
    positions=GlobalSampler(len(data),config.seed).next_update()
    def encode(batch,augment):
        c=replace(config,microbatch=batch);samples=[];gens=[];decisions=[]
        for index,ordinal in positions[:batch]:
            gen=generator(c.seed,'train',ordinal)
            decision=c.decisions(150,gen) if augment else {k:torch.zeros(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')}
            samples.append(data.get(index,gen,bool(decision['photo']),bool(decision['style'])))
            gens.append(gen);decisions.append(decision)
        return encode_microbatch(runtime,samples,gens,decisions,c)
    encoded=encode(1,False);runtime.adapter.set_gain(0.)
    with torch.no_grad():
        reference=runtime.star_reference(encoded)
        zero=predict_noise(runtime.model,**encoded[2],vlm_payload=runtime.adapter.payload(encoded[0],encoded[1]))
        parity=[torch.equal(x,y) for x,y in zip(reference,zero)]
        maximum=[float((x.float()-y.float()).abs().max()) for x,y in zip(reference,zero)]
    atomic_json(Path(a.attempt)/'zero_gain_parity.json',{'exact':parity,'maximum_abs_error':maximum})
    if not all(parity):raise ValueError('Zero-gain release parity failed')
    runtime.adapter.set_gain(.9)
    teacher=runtime.star_reference(encoded)
    if any(x.requires_grad for x in teacher) or not all(torch.equal(x,y) for x,y in zip(reference,teacher)):
        raise ValueError('Teacher depends on the student gate or has gradients')
    del encoded,reference,teacher,zero
    measurements=[]
    for batch in (1,4,4):
        if not control.phase('training',0):raise SystemExit(75)
        for parameter in named.values():parameter.grad=None
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
        encoded=encode(batch,True);loss,parts=runtime.loss(encoded);loss.backward();torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        gradients={name:float(value.grad.float().norm()) for name,value in named.items()
                   if value.grad is not None and bool(torch.isfinite(value.grad).all())}
        if len(gradients)!=42 or not gradients['projection.weight']>0 or not bool(torch.isfinite(loss)):
            raise ValueError('Missing/nonfinite projection/gate gradient')
        if any(p.grad is not None for module in (runtime.model,runtime.prefix) for p in module.parameters() if not p.requires_grad):
            raise ValueError('Frozen parameter received gradients')
        measured={'microbatch':batch,'seconds_encode_student_teacher_backward':elapsed,
                  'loss':float(loss),'parts':[float(x) for x in parts],
                  'finite_gradient_tensors':len(gradients),'nonzero_gradient_tensors':sum(v>0 for v in gradients.values()),
                  'projection_gradient_norm':gradients['projection.weight'],
                  'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
                  'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30}
        measurements.append(measured);print(json.dumps(measured),flush=True)
        del encoded,loss,parts
    after=frozen_digest(runtime.model,runtime.prefix)
    if before!=after:raise ValueError('Frozen model digest changed')
    report={'status':'PASS_PORT_V2_ZERO_UPDATE_PROBE','initialization':'temporary_seeded_random_projection_NOT_FORMAL',
            'architecture_commit':policy['architecture_commit'],'source_sha256':policy['source_sha256'],
            'optimizer_updates':0,'trainable_tensors':42,'trainable_parameters':3278120,
            'frozen_sha256':before,'frozen_invariant':before==after,'zero_gain_exact':parity,
            'reference_no_grad_gate_independent':True,'measurements':measurements,'process_title':TITLE}
    atomic_json(Path(a.attempt)/'probe_complete.json',report)
    control.phase('finished',0);print(json.dumps({'status':report['status']}),flush=True)


if __name__=='__main__':main()
