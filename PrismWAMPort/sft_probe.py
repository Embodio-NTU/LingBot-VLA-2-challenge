"""Owned <=4-GPU real-model Plan B gradient/memory probe; no optimizer updates."""
import argparse
import json
import os
from pathlib import Path
import time
from datetime import timedelta
from s1_process_title import set_training_title
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
import torch.distributed as dist
from sft_train import broadcast, load_batch
from sft_config import SFTConfig
from sft_policy import validate_policy
from sft_runtime import SFTRuntime
from sft_optim import ShardedOptimizer
from sft_checkpoint import CheckpointStore, migrate_parent
from s1_elastic import GlobalSampler, partition_update, atomic_json
from sft_supervisor import WorkerControl
from sft_acceptance import tensor_digest
from s1_optim import frozen_digest


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','prefix-export','out','attempt','config'):p.add_argument('--'+name,required=True)
    p.add_argument('--updates',type=int,required=True);p.add_argument('--validate-every',type=int,default=100)
    a=p.parse_args(); rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    if not os.environ.get('S1_ATTEMPT_TOKEN') or not 1<=world<=4:raise ValueError('Owned <=4-GPU validation only')
    torch.cuda.set_device(local);torch.set_num_threads(4)
    if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=30))
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    atomic_json(Path(a.attempt)/f'process_title_rank{rank}.json',set_training_title())
    config=SFTConfig(**json.loads(Path(a.config).read_text()))
    policy=validate_policy(Path(a.out)/'run_policy.json',a.manifest,a.config,a.prefix_export,updates=a.updates,world=world)
    if policy['purpose']!='validation':raise ValueError('Probe cannot use a formal policy')
    root=Path(a.root);os.environ['PRISMWAM_WEIGHTS_ROOT']=str(root/'weights')
    torch.manual_seed(config.seed)
    from s1_data import CleanWindows
    dataset=CleanWindows(a.manifest,'train',str(root/'reference/robotwin'),verify_hashes=rank==0)
    runtime=SFTRuntime(root,Path(a.prefix_export),f'cuda:{local}',config=config,
                       optimize_vae_channels_last=config.vae_channels_last)
    optim=ShardedOptimizer(runtime.named,runtime.groups,config,rank,world)
    sampler=GlobalSampler(len(dataset),config.seed)
    migration=migrate_parent(policy['parent_checkpoint'],runtime,optim,sampler,policy['parent_run_id'])
    # Reserve the steady-state Adam footprint before memory acceptance. New
    # base parameters otherwise allocate moments only at the first update.
    for master in optim.master.values():
        if not optim.optimizer.state[master]:
            optim.optimizer.state[master]={'step':torch.tensor(0.),
                'exp_avg':torch.zeros_like(master),'exp_avg_sq':torch.zeros_like(master)}
    control=WorkerControl(a.attempt) if rank==0 else None
    if not broadcast(control.phase('training',500) if rank==0 else None):raise SystemExit(75)
    before=broadcast(frozen_digest(runtime.model,runtime.prefix,runtime.reference) if rank==0 else None)
    positions=sampler.next_update()
    micro=next(iter(partition_update(positions,rank,world,config.microbatch)))
    samples,gens,decisions=load_batch(dataset,micro,config,500)
    off=[{k:torch.zeros(1,dtype=torch.bool) for k in ('clip','text','edge','photo','style')} for _ in samples]
    # Zero gates should reproduce original Star at the parent boundary, since
    # base weights have not yet changed. Same noisy inputs and timestep tensors.
    with torch.no_grad():
        encoded=runtime.encode_sft(samples,gens,off,config)
        gates=[x.theta.clone() for x in runtime.adapter.layers]
        for layer in runtime.adapter.layers:layer.theta.zero_()
        try:
            teacher=runtime.reference_predictions(encoded)
            student=runtime.student_predictions(encoded)
            zero_exact=[torch.equal(x,y) for x,y in zip(teacher,student)]
            if not all(zero_exact):raise ValueError('Zero-gate original-Star equivalence failed')
        finally:
            for layer,gate in zip(runtime.adapter.layers,gates):layer.theta.copy_(gate)
        reference_hash=tensor_digest({str(i):x for i,x in enumerate(teacher)})
        del teacher,student,encoded
    # Real training objective with the parent's final dropout probabilities.
    samples,gens,decisions=load_batch(dataset,micro,config,500)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    encoded=runtime.encode_sft(samples,gens,decisions,config)
    loss,parts=runtime.loss(encoded);optim.backward_samples(loss,len(micro))
    paths=dict(runtime.gradient_paths)
    if not all(paths.values()):raise ValueError('Detached student path: '+repr(paths))
    norms={g:0. for g in set(runtime.groups.values())}
    for name,value in optim.gradients.items():norms[runtime.groups[name]]+=float(value.float().square().sum())
    if any(v<=0 for v in norms.values()):raise ValueError('An entire planned group has zero gradient')
    if any(p.grad is not None for p in runtime.reference.parameters()):raise ValueError('Reference got gradients')
    if any(p.grad is not None for p in runtime.prefix.parameters()):raise ValueError('Prefix got gradients')
    torch.cuda.synchronize();elapsed=time.monotonic()-start
    report={'rank':rank,'world':world,'microbatch':len(micro),'trainable_parameters':sum(p.numel() for p in runtime.named.values()),
            'zero_gate_exact':zero_exact,'gradient_paths':paths,'group_squared_gradient_norms':norms,
            'loss':float(loss),'parts':[float(x) for x in parts],'seconds':elapsed,
            'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),
            'parent':migration,'reference_hash':reference_hash,'optimizer_updates':0}
    optim.gradients.clear();optim.samples=0;del loss,parts,encoded,samples,gens,decisions
    # Isolate RGB-prefill -> selected shared blocks AND proprio gradients.
    one=[positions[rank]];samples,gens,decisions=load_batch(dataset,one,config,500)
    encoded=runtime.encode_sft(samples,gens,decisions,config)
    _,captured=encoded
    context,mask=runtime.model._append_proprio_to_context(**captured['state'])
    pre,cache=type(runtime.model)._prefill_rgb.__wrapped__(runtime.model,**dict(captured['prefill'],context=context,context_mask=mask))
    rgb_loss=cache[38]['k'].float().square().mean()+cache[38]['v'].float().square().mean()
    selected=[runtime.model.proprio_encoder.weight,
              next(p for n,p in runtime.model.video_expert.blocks[31].named_parameters() if 'vlm_' not in n and p.requires_grad)]
    gradients=torch.autograd.grad(rgb_loss,selected,allow_unused=False)
    report['isolated_rgb_gradient_norms']=[float(g.float().norm()) for g in gradients]
    if any(not torch.isfinite(g).all() or not g.any() for g in gradients):raise ValueError('RGB/proprio gradient is missing/nonfinite/zero')
    del gradients,rgb_loss,pre,cache,context,mask,encoded,captured,samples
    after=broadcast(frozen_digest(runtime.model,runtime.prefix,runtime.reference) if rank==0 else None)
    if after!=before:raise ValueError('Frozen/reference weights changed')
    report.update(status='PASS_SFT_MODEL_PROBE',frozen_reference_unchanged=True)
    atomic_json(Path(a.attempt)/f'probe_rank{rank}.json',report)
    if world>1:dist.barrier()
    if rank==0:atomic_json(Path(a.attempt)/'probe_complete.json',{'status':'PASS_SFT_MODEL_PROBE','world':world,'microbatch':config.microbatch})
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
