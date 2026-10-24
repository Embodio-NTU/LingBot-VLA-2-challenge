"""Bounded real-model full-VLM probe; exact parent500 parity, no updates."""
import argparse,json,os,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
import torch.distributed as dist
from datetime import timedelta
from vft_train import broadcast,load_batch
from vft_config import VFTConfig
from vft_policy import validate_policy
from vft_runtime import VFTRuntime
from vft_optim import ShardedOptimizer
from vft_checkpoint import migrate_parent
from s1_elastic import GlobalSampler,partition_update,atomic_json
from vft_supervisor import WorkerControl
from s1_optim import frozen_digest
from s1_process_title import set_training_title

@torch.no_grad()
def parent_predictions(runtime,samples,gens,decisions,config):
    from prefix import FrozenPrefix
    from prefix_patch import project_flat_patches
    from adapter import predict_noise
    from s1_batched import encode_batch
    import types
    cls=runtime.prefix.__class__;flags={id(p):p.requires_grad for p in runtime.prefix.parameters()}
    bridge_flags={id(p):p.requires_grad for p in runtime.adapter.parameters()}
    modules=dict(runtime.prefix.named_modules());forwards={name:modules[name].forward for name in runtime.linear_arithmetic}
    patch=runtime.prefix.flow.qwenvl_with_expert.qwenvl.model.visual.patch_embed;patch_forward=patch.forward
    try:
        runtime.prefix.__class__=FrozenPrefix;runtime.prefix.requires_grad_(False)
        for name in forwards:modules[name].forward=types.MethodType(torch.nn.Linear.forward,modules[name])
        patch.forward=types.MethodType(project_flat_patches,patch)
        # Parent adapters were trainable; retain even their no_grad dispatch.
        for name,p in runtime.adapter.named_parameters():
            p.requires_grad_(name.startswith('projection.') or '.vlm_' in name or name.endswith('.theta'))
        e=encode_batch(runtime,samples,gens,decisions,config)
        predictions=predict_noise(runtime.model,**e[2],vlm_payload=runtime.adapter.payload(e[0],e[1]))
        return e[0].clone(),tuple(x.clone() for x in predictions)
    finally:
        runtime.prefix.__class__=cls
        for p in runtime.prefix.parameters():p.requires_grad_(flags[id(p)])
        for p in runtime.adapter.parameters():p.requires_grad_(bridge_flags[id(p)])
        for name,method in forwards.items():modules[name].forward=method
        patch.forward=patch_forward

def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','prefix-export','out','attempt','config'):p.add_argument('--'+n,required=True)
    p.add_argument('--updates',type=int,required=True);p.add_argument('--validate-every',type=int,default=100)
    a=p.parse_args();rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    if not os.environ.get('S1_ATTEMPT_TOKEN') or not 1<=world<=4:raise ValueError('Owned bounded probe required')
    torch.cuda.set_device(local);torch.set_num_threads(4)
    if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=30))
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    attempt=Path(a.attempt);atomic_json(attempt/f'process_title_rank{rank}.json',set_training_title())
    from test_vft_linear import check as linear_check
    from test_vft_patch import check as patch_check
    atomic_json(attempt/f'arithmetic_rank{rank}.json',{'linear':linear_check(f'cuda:{local}'),'patch':patch_check(f'cuda:{local}')})
    config=VFTConfig(**json.loads(Path(a.config).read_text()))
    policy=validate_policy(Path(a.out)/'run_policy.json',a.manifest,a.config,a.prefix_export,updates=a.updates,world=world)
    if policy['purpose']!='validation':raise ValueError('Probe is not formal training')
    root=Path(a.root);os.environ['PRISMWAM_WEIGHTS_ROOT']=str(root/'weights');torch.manual_seed(config.seed)
    from s1_data import CleanWindows
    data=CleanWindows(a.manifest,'train',str(root/'reference/robotwin'),verify_hashes=rank==0)
    runtime=VFTRuntime(root,Path(a.prefix_export),f'cuda:{local}',config=config,optimize_vae_channels_last=config.vae_channels_last)
    optim=ShardedOptimizer(runtime.named,runtime.groups,config,rank,world);sampler=GlobalSampler(len(data),config.seed)
    migration=migrate_parent(policy['parent_checkpoint'],runtime,optim,sampler,policy['parent_run_id'])
    for master in optim.master.values():
        optim.optimizer.state[master]={'step':torch.tensor(0.),'exp_avg':torch.zeros_like(master),'exp_avg_sq':torch.zeros_like(master)}
    control=WorkerControl(a.attempt) if rank==0 else None
    if not broadcast(control.phase('training',500) if rank==0 else None):raise SystemExit(75)
    before=broadcast(frozen_digest(runtime.model,runtime.prefix,runtime.adapter) if rank==0 else None)
    positions=sampler.next_update();micro=next(iter(partition_update(positions,rank,world,config.microbatch)))
    samples,gens,decisions=load_batch(data,micro,config,500)
    hidden,old=parent_predictions(runtime,samples,gens,decisions,config)
    samples,gens,decisions=load_batch(data,micro,config,500)
    with torch.no_grad():
        encoded=runtime.encode_vlm(samples,gens,decisions,config);new=runtime.predictions(encoded)
        parity={'prefix_exact':torch.equal(hidden,encoded[0]),'predictions_exact':[torch.equal(x,y) for x,y in zip(old,new)],
                'max_abs':[float((x.float()-y.float()).abs().max()) for x,y in zip(old,new)]}
        atomic_json(attempt/f'parent_parity_rank{rank}.json',parity)
        if not parity['prefix_exact'] or not all(parity['predictions_exact']):raise ValueError('Initial parent500 policy parity failed')
    del hidden,old,new,encoded,samples,gens,decisions
    samples,gens,decisions=load_batch(data,micro,config,500)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    encoded=runtime.encode_vlm(samples,gens,decisions,config);loss,parts=runtime.loss(encoded)
    if not all(runtime.gradient_paths.values()):raise ValueError('VLM/bridge gradient barrier remains')
    optim.backward_samples(loss,len(micro));torch.cuda.synchronize();seconds=time.monotonic()-start
    norms={g:0. for g in set(runtime.groups.values())}
    for name,g in optim.gradients.items():norms[runtime.groups[name]]+=float(g.square().sum())
    if any(not value>0 for value in norms.values()):raise ValueError('Missing active VLM component gradient')
    if any(p.grad is not None for p in runtime.model.parameters()) or any(p.grad is not None for p in runtime.adapter.parameters()):
        raise ValueError('Frozen Star/bridge received parameter gradients')
    if runtime.reference_calls or any(float(parts[i])!=0 for i in (0,2,3)):raise ValueError('Extra objective/reference forward')
    after=broadcast(frozen_digest(runtime.model,runtime.prefix,runtime.adapter) if rank==0 else None)
    if before!=after:raise ValueError('Frozen weights changed')
    report={'status':'PASS_FULL_VLM_MODEL_PROBE','rank':rank,'world':world,'microbatch':len(micro),'optimizer_updates':0,
        'trainable_parameters':sum(p.numel() for p in runtime.named.values()),'inactive':runtime.inactive,
        'parity':parity,'gradient_paths':runtime.gradient_paths,'group_squared_gradient_norms':norms,
        'all_registered_gradients_finite':True,'reference_calls':0,'frozen_unchanged':True,'loss':float(loss),
        'seconds':seconds,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),'parent':migration}
    atomic_json(attempt/f'probe_rank{rank}.json',report)
    if world>1:dist.barrier()
    if rank==0:atomic_json(attempt/'probe_complete.json',{'status':'PASS_FULL_VLM_MODEL_PROBE','world':world})
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
