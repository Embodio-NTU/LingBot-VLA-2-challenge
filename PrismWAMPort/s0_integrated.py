"""Four-rank bounded S0 with actual prefix and all released Star encoders.

Five diagnostic updates on one clean window are not S1 or a trained policy.
Estimated depth is cached from the separately audited RGB-only teachers.
"""
import os,json,time,socket,fcntl,subprocess
from pathlib import Path
root=Path(os.environ['SIM_ROOT']).resolve()
rank=int(os.environ['LOCAL_RANK'])
uuid=os.environ['SIM_GPU_UUIDS'].split(',')[rank]
os.environ['PRISMWAM_WEIGHTS_ROOT']=str(root/'weights')
import numpy as np,torch,h5py
import torch.nn.functional as F
import torch.distributed as dist
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
from prefix import load_reference,FrozenPrefix
from adapter import DepthAdapter,predict_noise,flow_loss,encode_clip_batch,encode_depth_batch
from prismwam.datasets.xpolicylab_images import decode_rgb_frame
from prismwam.models.prismwam_star.model import create_prismwam_star
from prismwam.deployment.policy import ActionStatistics,PROMPT_TEMPLATE
torch.set_num_threads(4);torch.manual_seed(20261022)
prefix_dir=root/'results'/os.environ['SIM_PREFIX_ACCEPTED_RUN']
assert json.loads((prefix_dir/'receipt.json').read_text())['status']=='FROZEN_PREFIX_B1_B2_EXACT_PASS'
out=root/'results'/os.environ.get('SIM_INTEGRATED_RUN_ID','s0_integrated')
if rank==0:out.mkdir(exist_ok=False)
dist.barrier()
report={'status':'RUNNING','host':socket.gethostname(),'gpu_uuid':uuid,'rank':rank,'world_size':dist.get_world_size(),
        'microbatch':1,'accumulation':1,'optimizer_updates':5,
        'scope':'S0 diagnostic only, one official clean window; no S1/S2',
        'table_plane_calibration':'PENDING; same uncalibrated RGB-estimated depth as s0_data_v2',
        'batch':'one clean window replicated across four ranks for bounded diagnostics; effective batch4',
        'timing_includes':'VLM, RGB VAE, CLIP, T5, current/future depth VAE, RGB prefill, P/img_emb, depth/action, loss, backward, gradient all-reduce, AdamW',
        'timing_excludes':'model load, disk IO, JPEG decode, mosaic/FeatureTransform, online depth teachers, simulation'}
def save(): (out/f'rank{rank}.json').write_text(json.dumps(report,indent=2))
def stamp():torch.cuda.synchronize();return time.perf_counter()
save()
reference,_=load_reference(root/'reference/formal-10500-utils',Path(os.environ['SIM_PREFIX_EXPORT']),'cuda')
prefix=FrozenPrefix(reference);del reference
inputs={k:v.cuda() for k,v in torch.load(prefix_dir/'inputs_cpu.pt',weights_only=True).items()}
inputs['images']=inputs['images'].bfloat16()
histories=[]
with h5py.File(root/'data/click_bell_one/episode0.hdf5','r') as h:
    state=torch.from_numpy(h['joint_action/vector'][16].astype(np.float32))
    actions=torch.from_numpy(h['joint_action/vector'][17:49].astype(np.float32))
    for cam in ('head_camera','left_camera','right_camera'):
        frames=np.stack([decode_rgb_frame(h['observation/'+cam+'/rgb'][i],str(root/'reference/robotwin')) for i in (0,4,8,12,16)])
        histories.append(torch.from_numpy(frames).permute(0,3,1,2).float()/127.5-1)
history=torch.cat((F.interpolate(histories[0],(256,320),mode='bilinear',align_corners=False),
    torch.cat([F.interpolate(x,(128,160),mode='bilinear',align_corners=False) for x in histories[1:]],dim=-1)),dim=-2).permute(1,0,2,3)[None]
depth_window=torch.load(root/'results/s0_data_v2/diagnostic.pt',weights_only=True)['estimated_depth']
instruction=json.loads((root/'data/click_bell_one/episode0.json').read_text())['seen'][0]
prompt=PROMPT_TEMPLATE.format(task=instruction)
release=root/'weights/THUSI-Lab/PrismWAM-Star/robotwin'
model=create_prismwam_star(checkpoint_path=str(release/'policy.pt'),rgb_vae_checkpoint_path=str(release/'rgb_vae.pth'),
    depth_vae_checkpoint_path=str(release/'depth_vae.pt'),device=f'cuda:{rank}',model_dtype=torch.bfloat16)
model.eval().requires_grad_(False)
stats=ActionStatistics.load(release/'action_stats.pt',14)
state=stats.normalize_state(state)
actions=((actions-stats.action_mean)/stats.action_std)[None].cuda().bfloat16()
assert torch.allclose(stats.denormalize_action(actions.cpu().float()),
    (actions.cpu().float()*stats.action_std+stats.action_mean))
infer_args=dict(prompt=prompt,input_image=depth_window[:,:,0],rgb_input_image=history[:,:,-1],
    rgb_history_images=history,proprio=state,action_horizon=32,num_video_frames=9,seed=123,num_inference_steps=10)
baseline=model.infer_action(**infer_args)['action']
adapter=DepthAdapter(model)
with torch.no_grad():
    hidden,hidden_mask,_=prefix(**inputs)
    payload=adapter.payload(hidden,hidden_mask)
original=model._predict_depth_action_noise
steps=[]
last={}
def checked(**args):
    expected=original(**args)
    actual=predict_noise(model,**args,vlm_payload=payload)
    equal=[torch.equal(a,b) for a,b in zip(expected,actual)]
    assert all(equal)
    steps.append(equal)
    last['depth']=args['depth'];last['prediction']=actual[0]
    return actual
model._predict_depth_action_noise=checked
adapted=model.infer_action(**infer_args)['action']
report['zero_gate_ten_step_noise_exact']=steps
report['zero_gate_final_action_exact']=torch.equal(baseline,adapted)
assert report['zero_gate_final_action_exact'] and len(steps)==10
with torch.no_grad():
    _,deltas=model.infer_video_scheduler.build_inference_schedule(10,model.device,torch.float32)
    latent=model.infer_video_scheduler.step(last['prediction'],deltas[-1],last['depth'])
    decoded=model.vae.decode(latent,device=model.device,tiled=False).float().cpu()
    assert decoded.shape==(1,1,9,384,320) and torch.isfinite(decoded).all()
    report['integrated_zero_gate_decoded_depth']={'shape':list(decoded.shape),'finite':True}
    if rank==0:torch.save(decoded,out/'integrated_zero_gate_decoded_depth.pt')
del last,latent,decoded
model._predict_depth_action_noise=original
del payload,baseline,adapted
# Distinct examples catch accidental first-example reuse in released wrappers.
with torch.no_grad():
    h2=torch.cat((history,history.flip(2)))
    d2=torch.cat((depth_window[:,:,0],depth_window[:,:,1]))
    clips=encode_clip_batch(model,h2)
    depths=encode_depth_batch(model,d2)
    report['real_encoder_b2']={
        'clip_exact':all(torch.equal(clips[i:i+1],model._encode_clip(h2[i:i+1])) for i in range(2)),
        'depth_exact':all(torch.equal(depths[i:i+1],model._encode_input_image_latents_tensor(d2[i:i+1].cuda().bfloat16())) for i in range(2)),
        'clip_distinct':not torch.equal(clips[0],clips[1]),'depth_distinct':not torch.equal(depths[0],depths[1]),
        'clip_shape':list(clips.shape),'depth_shape':list(depths.shape)}
    assert all(report['real_encoder_b2'][k] for k in ('clip_exact','depth_exact','clip_distinct','depth_distinct'))
del clips,depths,h2,d2
save()
def noise(shape,offset):
    return torch.randn(shape,generator=torch.Generator('cpu').manual_seed(123+offset),dtype=torch.float32).cuda().bfloat16()
@torch.no_grad()
def encode():
    hidden,mask,_=prefix(**inputs)
    rgb=model._encode_rgb_history(history)
    clip=model._encode_clip(history)
    condition=model._encode_input_image_latents_tensor(depth_window[:,:,0].cuda().bfloat16()).bfloat16()
    clean=model._encode_video_latents(depth_window.cuda().bfloat16())
    if isinstance(clean,list):clean=torch.stack(clean)
    clean=clean.bfloat16()
    context,context_mask=model._resolve_inference_language_context(prompt=prompt,context=None,context_mask=None)
    context,context_mask=model._append_proprio_to_context(context=context,context_mask=context_mask,proprio=state[None].cuda().bfloat16())
    pre,cache=model._prefill_rgb(noise=noise(rgb.shape,0),condition=rgb,clip_fea=clip,context=context,context_mask=context_mask)
    t=torch.tensor([625.],device='cuda')
    schedulers=(model.train_video_scheduler,model.train_action_scheduler)
    samples=(clean,actions);noises=(noise(clean.shape,1),noise(actions.shape,2))
    noised=[s.add_noise(x,n,t) for s,x,n in zip(schedulers,samples,noises)]
    targets=[s.training_target(x,n,t) for s,x,n in zip(schedulers,samples,noises)]
    args=dict(rgb_pre=pre,rgb_cache=cache,depth=noised[0],depth_condition=condition,clip_fea=clip,action=noised[1],
        timestep_depth=t,timestep_action=t,context=context,context_mask=context_mask)
    return hidden,mask,args,targets,schedulers,t
model.mot.mot_checkpoint_mixed_attn=True
model.mot.train()
optimizer=torch.optim.AdamW(adapter.trainable_parameters(),lr=1e-4)
times=[]
for step in range(5):
    optimizer.zero_grad(set_to_none=True)
    dist.barrier()
    torch.cuda.reset_peak_memory_stats();start=stamp()
    hidden,mask,args,targets,schedulers,t=encode();encoded=stamp()
    predictions=predict_noise(model,**args,vlm_payload=adapter.payload(hidden,mask))
    loss,parts=flow_loss(predictions,targets,(t,t),schedulers);forward=stamp()
    loss.backward();backward=stamp()
    if step==0:
        report['zero_gate_gradients']=[float(layer.theta.grad) for layer in adapter.layers]
        assert all(x!=0 for x in report['zero_gate_gradients'])
        assert adapter.projection.weight.grad.abs().max()==0
    if step==1:
        report['opened_projection_grad_max']=float(adapter.projection.weight.grad.abs().max())
        report['opened_lora_b_grad_max']=max(float(layer.vlm_k.b.weight.grad.abs().max()) for layer in adapter.layers)
        assert report['opened_projection_grad_max']>0 and report['opened_lora_b_grad_max']>0
    assert all(p.grad is None for p in prefix.parameters())
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.trainable_parameters())
    params=adapter.trainable_parameters()
    flat=torch.cat([p.grad.flatten() for p in params])
    dist.all_reduce(flat);flat.div_(dist.get_world_size())
    offset=0
    for p in params:
        p.grad.copy_(flat[offset:offset+p.numel()].view_as(p));offset+=p.numel()
    optimizer.step();done=stamp()
    times.append({'step':step,'warmup':step<2,'encoders_and_rgb_prefill_s':encoded-start,'forward_loss_s':forward-encoded,
        'backward_s':backward-forward,'allreduce_optimizer_s':done-backward,'total_s':done-start,'loss':float(loss),
        'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()})
    report['timings']=times
    report['actual_prefix_shape']=list(hidden.shape)
    report['actual_context_shape']=list(args['context'].shape)
    report['actual_depth_target_shape']=list(targets[0].shape)
    report['frozen_gradients_absent']=True
    save();print(times[-1],flush=True)
    del predictions,loss,parts,args,targets,hidden,mask,flat
adapter.save(out/f'adapter_s0_only_rank{rank}.pt',{'scope':'five S0 diagnostic updates, not trained/S1','clean_sample':'click_bell episode0 frame16'})
report['status']='PASS_INTEGRATION_CALIBRATION_PENDING';save()
print(json.dumps(report,indent=2),flush=True)
dist.barrier();dist.destroy_process_group()
