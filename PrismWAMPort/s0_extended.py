"""Full-spatial-shape batch-two and ten-step core parity; synthetic inputs only."""
import json, os
from pathlib import Path
import torch
import torch.distributed as dist
from s0_core import load_star_core
from adapter import DepthAdapter,predict_noise

rank=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank); torch.set_num_threads(4)
dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
root=Path(os.environ.get('SIM_ROOT','.')).resolve(); device=torch.device('cuda',rank)
torch.manual_seed(20261022)
model=load_star_core(root,device); adapter=DepthAdapter(model)
model.video_expert.use_gradient_checkpointing=True
model.action_expert.use_gradient_checkpointing=True
report={'rank':rank,'fixture':'synthetic; full 384x320 latent grid','batches':[],
        'load_receipt':model.load_receipt,'precision':'BF16 core; FP32 theta and timestep; source FP32 norms',
        'gpu_uuid':str(torch.cuda.get_device_properties(rank).uuid)}
for batch in [1,2]:
    def noise(shape,offset):
        return torch.randn(shape,generator=torch.Generator('cpu').manual_seed(123+offset),dtype=torch.float32).to(device,dtype=torch.bfloat16)
    context=noise((batch,128,4096),3)
    mask=torch.ones((batch,128),device=device,dtype=torch.bool)
    if batch==2: mask[1,120:]=False
    context,mask=model._append_proprio_to_context(context=context,context_mask=mask,proprio=noise((batch,14),4))
    clip=noise((batch,257,1280),5)
    rgb=noise((batch,16,2,48,40),0)
    pre,cache=model._prefill_rgb(noise=rgb,condition=noise(rgb.shape,6),clip_fea=clip,context=context,context_mask=mask)
    args=dict(rgb_pre=pre,rgb_cache=cache,depth=noise((batch,16,3,48,40),1),
        depth_condition=noise((batch,16,1,48,40),7),clip_fea=clip,action=noise((batch,32,14),2),
        timestep_depth=torch.full((batch,),625.,device=device),timestep_action=torch.full((batch,),625.,device=device),context=context,context_mask=mask)
    hidden=noise((batch,290,2560),8)
    hidden_mask=torch.ones((batch,290),device=device,dtype=torch.bool)
    if batch==2: hidden_mask[1,280:]=False
    baseline=model._predict_depth_action_noise(**args)
    model.train()
    preds=predict_noise(model,**args,vlm_payload=adapter.payload(hidden,hidden_mask))
    parity=[torch.equal(a,b) for a,b in zip(baseline,preds)]
    assert all(parity)
    preds[1].float().square().mean().backward()
    grad=adapter.layers[-1].theta.grad
    final_action_grad=None if grad is None else float(grad)
    assert final_action_grad is None or final_action_grad==0
    adapter.zero_grad(set_to_none=True)
    preds=predict_noise(model,**args,vlm_payload=adapter.payload(hidden,hidden_mask))
    preds[0].float().square().mean().backward()
    final_depth_grad=float(adapter.layers[-1].theta.grad)
    assert final_depth_grad!=0
    adapter.zero_grad(set_to_none=True)
    report['batches'].append({'batch':batch,'zero_gate_train_parity':parity,
        'final_gate_action_only_grad':final_action_grad,'final_gate_depth_only_grad':final_depth_grad,
        'depth_shape':list(args['depth'].shape),'rgb_shape':list(rgb.shape),
        'text_with_proprio_shape':list(context.shape),'clip_shape':list(clip.shape),
        'vlm_shape':list(hidden.shape),'rgb_tokens':pre['tokens'].shape[1],
        'depth_tokens':1440,'action_tokens':32})
    del preds,baseline
    model.eval()
    if batch==1:
        depth_a=args['depth'].clone(); action_a=args['action'].clone()
        depth_b=depth_a.clone(); action_b=action_a.clone(); exact=[]
        times,deltas=model.infer_video_scheduler.build_inference_schedule(10,device,torch.float32)
        with torch.no_grad():
            vlm=adapter.payload(hidden,hidden_mask)
            for i in range(10):
                args.update(depth=depth_a,action=action_a,timestep_depth=times[i:i+1],timestep_action=times[i:i+1])
                pa=model._predict_depth_action_noise(**args)
                args.update(depth=depth_b,action=action_b)
                pb=predict_noise(model,**args,vlm_payload=vlm)
                depth_a=model.infer_video_scheduler.step(pa[0],deltas[i],depth_a)
                action_a=model.infer_action_scheduler.step(pa[1],deltas[i],action_a)
                depth_b=model.infer_video_scheduler.step(pb[0],deltas[i],depth_b)
                action_b=model.infer_action_scheduler.step(pb[1],deltas[i],action_b)
                exact.append(torch.equal(depth_a,depth_b) and torch.equal(action_a,action_b))
        assert all(exact); report['ten_step_elementwise_parity']=exact
    print(rank,report['batches'][-1],flush=True)
    del args,pre,cache,rgb,context,clip,hidden
report['status']='PASS_EXTENDED_CORE_ONLY'
(root/'results'/f's0_extended_rank{rank}.json').write_text(json.dumps(report,indent=2))
dist.barrier();dist.destroy_process_group()
