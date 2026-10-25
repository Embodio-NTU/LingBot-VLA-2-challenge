"""Bounded one-GPU v3 parity/gradient/memory probe; all probe updates discarded."""
import argparse,json,os,time
from dataclasses import replace
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from s1_elastic import GlobalSampler,atomic_json
from s1_logic import S1Config,generator,sha256
from s1_optim import MasterOptimizer,checked_trainables,frozen_digest
from s1_split import initialize_regrafted_masters
from s1_supervisor import WorkerControl
from s1_process_title import set_training_title
from s1_port import TOPOLOGY_V2,TOPOLOGY_V3


def main():
    p=argparse.ArgumentParser()
    for key in ('root','manifest','prefix-export','out','attempt','config','init-from'):p.add_argument('--'+key,required=True)
    p.add_argument('--updates',type=int,required=True);a=p.parse_args()
    if int(os.environ['WORLD_SIZE'])!=1 or not os.environ.get('S1_ATTEMPT_TOKEN'):
        raise ValueError('Probe requires exactly one owned GPU')
    config=S1Config(**json.loads(Path(a.config).read_text()))
    policy=json.loads((Path(a.out)/'run_policy.json').read_text())
    from s1_port_policy import make_policy
    if policy['purpose']!='validation' or policy!=make_policy(a.config,a.manifest,a.prefix_export,policy['calibration_receipt'],'validation',1,a.updates):
        raise ValueError('Probe policy mismatch')
    title=set_training_title();torch.cuda.set_device(0);torch.set_num_threads(4);torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    os.environ['PRISMWAM_WEIGHTS_ROOT']=str(Path(a.root)/'weights')
    from s1_data import CleanWindows
    from s1_runtime import S1Runtime
    from adapter import predict_noise
    runtime=S1Runtime(Path(a.root),Path(a.prefix_export),'cuda:0',config=config,optimize_vae_channels_last=config.vae_channels_last)
    receipt=runtime.adapter.load_projection(a.init_from)
    named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
    prefix={n:p for n,p in named.items() if n.startswith('prefix.')}
    adapter={n:p for n,p in named.items() if not n.startswith('prefix.')}
    if len(adapter)!=46 or sum(p.numel() for p in adapter.values())!=3370280:
        raise ValueError('V3 adapter inventory differs')
    before=frozen_digest(runtime.model,runtime.prefix)
    control=WorkerControl(a.attempt)
    if not control.phase('training',0):raise SystemExit(75)
    data=CleanWindows(a.manifest,'train',str(Path(a.root)/'reference/robotwin'),verify_hashes=True)
    positions=GlobalSampler(len(data),config.seed).next_update()
    def encode(i,grad=True):
        index,ordinal=positions[i];gen=generator(config.seed,'train',ordinal);decisions=config.decisions(0,gen)
        sample=data.get(index,gen,bool(decisions['photo']),bool(decisions['style']))
        with torch.set_grad_enabled(grad):return runtime.encode(sample,gen,decisions,config)
    runtime.adapter.set_gain(.9);runtime.set_anchor_scale(1.)
    with torch.no_grad():
        encoded=encode(0,False)
        v3_payload=runtime.adapter.payload(encoded[0],encoded[1])
        v3=predict_noise(runtime.model,**encoded[2],vlm_payload=v3_payload)
        runtime.adapter.topology=TOPOLOGY_V2
        try:
            v2_payload=runtime.adapter.payload(encoded[0],encoded[1])
            v2=predict_noise(runtime.model,**encoded[2],vlm_payload=v2_payload)
        finally:runtime.adapter.topology=TOPOLOGY_V3
        parity=[torch.equal(x,y) for x,y in zip(v2,v3)]
        teacher=runtime.star_reference(encoded)
        runtime.adapter.set_gain(.1);teacher2=runtime.star_reference(encoded);runtime.adapter.set_gain(.9)
        teacher_ok=all(torch.equal(x,y) and not x.requires_grad for x,y in zip(teacher,teacher2))
        report={'payload_exact':torch.equal(v2_payload[0],v3_payload[0]),'prediction_exact':parity,
                'max_abs_error':[float((x.float()-y.float()).abs().max()) for x,y in zip(v2,v3)],
                'reference_independent_no_grad':teacher_ok,'comparison':'same inherited projection/gates and original prefix, v2 path bypasses new residual'}
        atomic_json(Path(a.attempt)/'parent_parity.json',report)
        if not report['payload_exact'] or not all(parity) or not teacher_ok:raise ValueError('Parent/reference parity failed')
    del encoded,v2,v3,v2_payload,v3_payload,teacher,teacher2
    # Two single-window probe updates allocate real Adam moments and exercise
    # cross-update graph lifetimes. They are NOT global1024 acceptance updates.
    optim=MasterOptimizer(named,replace(config,accumulation=1))
    payload=torch.load(a.init_from,map_location='cpu',weights_only=True)
    initialize_regrafted_masters(optim,payload['tensors'])
    if not all(torch.equal(optim.master[n].detach().cpu(),v) for n,v in payload['tensors'].items()):
        raise ValueError('FP32 warm-start masters changed')
    del payload
    measures=[];coverage=[]
    for i in range(2):
        if not control.phase('training',i):raise SystemExit(75)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
        encoded=encode(i);loss,parts=runtime.loss(encoded);optim.backward(loss)
        grads={n:float(p.grad.norm()) for n,p in optim.master.items() if p.grad is not None}
        missing=[n for n in named if n not in grads]
        for marker in ('visual.patch_embed','visual.pos_embed','language_model.layers','depth_align_embs','projection.weight','residual.up'):
            matches={n:v for n,v in grads.items() if marker in n}
            if not matches or not any(v>0 for v in matches.values()):raise ValueError('No active gradient: '+marker)
        if i==0 and grads['residual.down']!=0:raise ValueError('Expected zero down gradient at identity init')
        if i==1 and grads['residual.down']<=0:raise ValueError('Residual down branch did not activate')
        if any(p.grad is not None for module in (runtime.model,runtime.prefix) for p in module.parameters() if not p.requires_grad):
            raise ValueError('Frozen parameter received a gradient')
        stats=optim.step();torch.cuda.synchronize()
        m={'probe_update':i+1,'samples':1,'seconds_with_adam_step':time.monotonic()-start,'loss':float(loss),
           'parts':[float(x) for x in parts],'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
           'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30,**stats}
        measures.append(m);coverage.append({'update':i+1,'missing':missing,'norms':grads})
        atomic_json(Path(a.attempt)/f'gradient_coverage_{i+1}.json',coverage[-1]);print(json.dumps(m),flush=True)
        del encoded,loss,parts
    after=frozen_digest(runtime.model,runtime.prefix)
    if before!=after:raise ValueError('Frozen weight digest changed')
    report={'status':'PASS_PORT_V3_TWO_WINDOW_PROBE','optimizer_updates':2,'formal_training':False,
            'architecture_commit':policy['architecture_commit'],'source_sha256':policy['source_sha256'],
            'initialization_sha256':sha256(a.init_from),'regraft':receipt,'parity':report,
            'trainable_tensors':len(named),'prefix_tensors':len(prefix),'adapter_parameters':sum(p.numel() for p in adapter.values()),
            'prefix_parameters':sum(p.numel() for p in prefix.values()),'unused_names':optim.unused,
            'frozen_invariant':True,'frozen_sha256':before,'measurements':measures,'process_title':title}
    atomic_json(Path(a.attempt)/'probe_complete.json',report);control.phase('finished',2)


if __name__=='__main__':main()
