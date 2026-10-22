"""Four-rank, full released Star core diagnostic with synthetic latent fixtures.

These fixtures test algebra/gradient/runtime, not estimated-depth quality or
LingBot prefix provenance. No synthetic fixture is labelled training data.
"""
import os, json, time, hashlib, socket
from pathlib import Path
import torch
import torch.distributed as dist
from torch import nn
from prismwam.models.prismwam_star.model import PrismWAMStar, read_checkpoint, expand_shared_blocks, ACTION_DIT_CONFIG
from prismwam.models.prismwam_star.dit import I2VExpert
from prismwam.models.wan22.action_dit import ActionDiT
from prismwam.models.wan22.mot import MoT
from prismwam.models.wan22.wan_video_dit import precompute_freqs_cis, precompute_freqs_cis_3d
from adapter import DepthAdapter, predict_noise, flow_loss


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def frozen_hash(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def load_star_core(root, device):
    payload=read_checkpoint(root/'weights/THUSI-Lab/PrismWAM-Star/robotwin/policy.pt')
    with torch.device('meta'):
        rgb=I2VExpert(num_condition_frames=2)
        depth=I2VExpert(num_condition_frames=1)
        action=ActionDiT(**ACTION_DIT_CONFIG)
    depth.blocks=rgb.blocks
    mot=MoT({'rgb':rgb,'video':depth,'action':action},mot_checkpoint_mixed_attn=True)
    mot_result=mot.load_state_dict(expand_shared_blocks(payload['mot']),strict=True,assign=True)
    rgb.freqs=precompute_freqs_cis_3d(rgb.attn_head_dim)
    depth.freqs=precompute_freqs_cis_3d(depth.attn_head_dim)
    action.freqs=precompute_freqs_cis(action.attn_head_dim,end=1024)
    mot.to(dtype=torch.bfloat16)
    model=PrismWAMStar(rgb_expert=rgb,video_expert=depth,action_expert=action,
        mot=mot,vae=nn.Identity(),rgb_vae=nn.Identity(),clip_encoder=nn.Identity(),
        text_dim=4096,proprio_dim=14,device=str(device),torch_dtype=torch.bfloat16)
    proprio_result=model.proprio_encoder.load_state_dict(payload['proprio_encoder'],strict=True)
    model.load_receipt={'mot_missing':mot_result.missing_keys,'mot_unexpected':mot_result.unexpected_keys,
        'proprio_missing':proprio_result.missing_keys,'proprio_unexpected':proprio_result.unexpected_keys,
        'unique_loaded_parameters':sum(p.numel() for p in model.parameters()),
        'policy_payload_keys':sorted(payload.keys()),
        'included':'all policy mot and proprio_encoder tensors; RGB/depth/action experts',
        'excluded':'VAE, CLIP, T5, actual VLM and action denormalization',
        'random_frozen_parameters':False}
    return model.requires_grad_(False).eval()


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    torch.set_num_threads(4)
    torch.manual_seed(20261022)
    device = torch.device('cuda', rank)
    root = Path(os.environ.get('SIM_ROOT', '.')).resolve()
    outdir = root / 'results' / 's0_core'
    outdir.mkdir(parents=True, exist_ok=True)
    report = {'host': socket.gethostname(), 'rank': rank, 'world_size':dist.get_world_size(),
              'microbatch':1,'accumulation':1,'fixture':'synthetic latents/context/prefix; full released Star weights',
              'torch':torch.__version__,'gpu':torch.cuda.get_device_name(rank),
              'gpu_uuid':str(torch.cuda.get_device_properties(rank).uuid)}
    def save():
        (outdir / f'rank{rank}.json').write_text(json.dumps(report, indent=2))
    save()
    print(rank, 'load start', flush=True)
    model=load_star_core(root,device)
    report['load_receipt']=model.load_receipt
    rgb,depth,action=model.rgb_expert,model.video_expert,model.action_expert
    def noise(shape, offset):
        return torch.randn(shape,generator=torch.Generator('cpu').manual_seed(123+offset),
            device='cpu',dtype=torch.float32).to(device,dtype=torch.bfloat16)
    context = noise((1,128,4096),3)
    mask = torch.ones((1,128),device=device,dtype=torch.bool)
    context,mask=model._append_proprio_to_context(context=context,context_mask=mask,proprio=noise((1,14),4))
    clip = noise((1,257,1280),5)
    rgb_noise = noise((1,16,2,48,40),0)
    rgb_pre,rgb_cache=model._prefill_rgb(noise=rgb_noise,condition=noise(rgb_noise.shape,6),clip_fea=clip,context=context,context_mask=mask)
    args=dict(rgb_pre=rgb_pre,rgb_cache=rgb_cache,depth=noise((1,16,3,48,40),1),
        depth_condition=noise((1,16,1,48,40),7),clip_fea=clip,action=noise((1,32,14),2),
        timestep_depth=torch.tensor([625.],device=device),timestep_action=torch.tensor([625.],device=device),
        context=context,context_mask=mask)
    print(rank,'baseline start',flush=True)
    baseline=model._predict_depth_action_noise(**args)
    core=predict_noise(model,**args)
    report['differentiable_core_baseline_exact']=[torch.equal(a,b) for a,b in zip(baseline,core)]
    assert all(report['differentiable_core_baseline_exact'])
    del core
    adapter=DepthAdapter(model)
    depth.use_gradient_checkpointing=True
    action.use_gradient_checkpointing=True
    report['trainable_parameters']=sum(p.numel() for p in adapter.trainable_parameters())
    report['frozen_parameters']=sum(p.numel() for p in model.parameters() if not p.requires_grad)
    report['shared_blocks']=rgb.blocks is depth.blocks
    before=frozen_hash(model) if rank==0 else None
    hidden=noise((1,290,2560),8).detach()
    hidden_mask=torch.ones((1,290),device=device,dtype=torch.bool)
    with torch.no_grad():
        adapted=predict_noise(model,**args,vlm_payload=adapter.payload(hidden,hidden_mask))
    report['zero_gate_inference_exact']=[torch.equal(a,b) for a,b in zip(baseline,adapted)]
    assert all(report['zero_gate_inference_exact'])
    del adapted
    model.train()
    predictions=predict_noise(model,**args,vlm_payload=adapter.payload(hidden,hidden_mask))
    report['zero_gate_training_exact']=[torch.equal(a,b) for a,b in zip(baseline,predictions)]
    assert all(report['zero_gate_training_exact'])
    targets=(noise(args['depth'].shape,9),noise(args['action'].shape,10))
    schedulers=(model.train_video_scheduler,model.train_action_scheduler)
    times=(args['timestep_depth'],args['timestep_action'])
    loss,parts=flow_loss(predictions,targets,times,schedulers)
    loss.backward()
    gate_grads=[float(layer.theta.grad) for layer in adapter.layers]
    report['zero_gate_gradients']=gate_grads
    assert all(torch.isfinite(layer.theta.grad) for layer in adapter.layers)
    assert all(x!=0 for x in gate_grads), 'depth+action loss should reach all gates'
    report['zero_gate_projection_grad_max']=float(adapter.projection.weight.grad.abs().max())
    assert report['zero_gate_projection_grad_max']==0
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    del predictions, loss, parts, baseline
    optimizer=torch.optim.AdamW(adapter.trainable_parameters(),lr=1e-4)
    with torch.no_grad():
        for layer in adapter.layers: layer.theta.fill_(0.1)
    durations=[]
    for step in range(5):
        optimizer.zero_grad(set_to_none=True)
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        start=stamp()
        predictions=predict_noise(model,**args,vlm_payload=adapter.payload(hidden,hidden_mask))
        loss,parts=flow_loss(predictions,targets,times,schedulers)
        fw=stamp()
        loss.backward()
        bw=stamp()
        params=adapter.trainable_parameters()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        flat=torch.cat([p.grad.flatten() for p in params])
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
        offset=0
        for p in params:
            p.grad.copy_(flat[offset:offset+p.numel()].view_as(p)); offset+=p.numel()
        optimizer.step()
        done=stamp()
        durations.append({'step':step,'warmup':step<2,'forward_s':fw-start,'backward_s':bw-fw,
            'allreduce_optimizer_s':done-bw,'total_s':done-start,'loss':float(loss),
            'allocated_peak_bytes':torch.cuda.max_memory_allocated(),'reserved_peak_bytes':torch.cuda.max_memory_reserved()})
        print(rank, durations[-1],flush=True)
        if step==0:
            report['opened_gate_projection_grad_max']=float(adapter.projection.weight.grad.abs().max())
            report['opened_gate_lora_b_grad_max']=max(float(x.vlm_k.b.weight.grad.abs().max()) for x in adapter.layers)
            assert report['opened_gate_projection_grad_max']>0
            assert report['opened_gate_lora_b_grad_max']>0
        if step==1:
            report['staged_lora_a_grad_max']=max(float(x.vlm_k.a.weight.grad.abs().max()) for x in adapter.layers)
            assert report['staged_lora_a_grad_max']>0
        del predictions,loss,parts,flat
        report['timings']=durations; save()
    model.eval()
    with torch.no_grad(): expected=predict_noise(model,**args,vlm_payload=adapter.payload(hidden,hidden_mask))
    checkpoint=outdir/f'adapter_rank{rank}.pt'
    adapter.save(checkpoint,{'star_revision':'4bee934a2e0c3b0244afadf0821e990e738d4c78','fixture':'synthetic S0 only'})
    with torch.no_grad(): adapter.projection.weight.zero_()
    adapter.load(checkpoint)
    with torch.no_grad(): actual=predict_noise(model,**args,vlm_payload=adapter.payload(hidden,hidden_mask))
    report['reload_exact']=[torch.equal(a,b) for a,b in zip(expected,actual)]
    assert all(report['reload_exact'])
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    if rank==0:
        after=frozen_hash(model)
        report['frozen_sha256_before']=before; report['frozen_sha256_after']=after
        assert before==after
    report['status']='PASS_CORE_ONLY'
    report['not_tested']=['actual LingBot prefix','RGB/CLIP/T5/VAE end-to-end','estimated-depth future decode','full inference rollout','batch >1']
    save()
    dist.barrier(); dist.destroy_process_group()


if __name__=='__main__':
    main()
