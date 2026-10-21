#!/usr/bin/env python3
"""Real8k fixed-noise full-action identity against the original embed_suffix."""
import argparse,ast,hashlib,json,os,pickle,types
from pathlib import Path
import numpy as np
import torch
import yaml
from History.memory import HistoryEncoder
from History.target_memory import target_features,target_spec,ARM_INDICES


def main(a):
    a.original_model=str(Path(a.original_model).resolve())
    out=Path(a.output);out.mkdir(exist_ok=False)
    cfg=yaml.safe_load(Path(a.config).read_text());cfg['data']['robot_config_root']=str(out/'configs/robot_configs')
    (out/'configs/robot_configs').mkdir(parents=True)
    robot=yaml.safe_load(Path(a.robot_config).read_text());robot['norm_stats']=a.norm
    (out/'configs/robot_configs/robotwin.yaml').write_text(yaml.safe_dump(robot))
    config=out/'inference.yaml';config.write_text(yaml.safe_dump(cfg));os.environ['EVAL_CONFIG']=str(config)
    os.chdir(out)
    from History.evaluation.inference_policy import LingbotVLAv2Server
    server=LingbotVLAv2Server(path_to_pi_model=a.weights,robot_norm_path=a.norm,use_length=50,chunk_ret=True,use_bf16=a.precision=='bf16',use_fp32=a.precision=='fp32',use_compile=False)
    server.reset('robotwin')
    dtype=torch.bfloat16 if a.precision=='bf16' else torch.float32
    flow=server.vla.model
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe_module
    original_moe=moe_module.robby_moe_forward
    if a.moe_backend=='fixed_order':
        from History.deterministic_moe import install
        install()
    # Execute original pristine method on identical loaded weights for baseline.
    source=Path(a.original_model).read_text();tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='embed_suffix')
    namespace=dict(flow.embed_suffix.__func__.__globals__)
    exec(compile(ast.Module(body=[method],type_ignores=[]),a.original_model,'exec'),namespace)
    original=namespace['embed_suffix'];patched=flow.embed_suffix
    def baseline(self,state,noisy_actions,timestep,state_residual=None,action_residual=None,history_active=None):
        if state_residual is not None or action_residual is not None:raise AssertionError('Baseline must not receive history')
        return original(self,state,noisy_actions,timestep)
    base=types.MethodType(baseline,flow)
    stats=json.loads(Path(a.history_norm).read_text());spec=target_spec(stats['kind'])
    encoder=HistoryEncoder(stats['mean'],stats['std'],kind=stats['kind'],kinematics=stats.get('kinematics')).to('cuda').eval()
    if stats['kind']=='target_v2':
        with torch.no_grad():encoder.state_gate.zero_();encoder.action_gate.zero_()
    records=[]
    for task,cache in [('click_bell',a.bell_cache),('lift_pot',a.lift_cache),('move_can_pot',a.move_cache)]:
        frames=[]
        for frame_step in [60]+[60-offset for offset in spec['offsets']]:
            if frame_step < 0:
                frames.append(None)
            else:
                with (Path(cache)/f'{frame_step}.pkl').open('rb') as stream:frames.append(pickle.load(stream))
        row=frames[0]
        obs={'observation.images.cam_high':row['observation']['head_camera']['rgb'],
             'observation.images.cam_left_wrist':row['observation']['left_camera']['rgb'],
             'observation.images.cam_right_wrist':row['observation']['right_camera']['rgb'],
             'observation.state':row['joint_action']['vector'],'task':task.replace('_',' ')}
        prepared=server._prepare_model_input(obs)
        def batch(k):
            x=prepared[k];return x.unsqueeze(0).cuda()
        args=[batch('images').to(dtype),batch('img_masks'),batch('lang_tokens'),batch('lang_masks'),batch('state').to(dtype)]
        grid=prepared.get('image_grid_thw');grid=None if grid is None else grid.cuda().long()
        selected=list(range(14)) if spec['target_dim']==14 else list(ARM_INDICES)
        raw=torch.tensor(np.stack([frame['joint_action']['vector'][selected] if frame is not None else np.zeros(spec['target_dim']) for frame in frames]),dtype=torch.float32,device='cuda')[None]
        valid=torch.tensor([[frame is not None for frame in frames[1:]]],device='cuda') if spec['per_frame'] else None
        global_features=None
        if stats['kind']=='target_v2':
            from History.gripper import switch_features
            grippers=[]
            for frame_step in range(61):
                with (Path(cache)/f'{frame_step}.pkl').open('rb') as stream:
                    grippers.append(np.asarray(pickle.load(stream)['joint_action']['vector'])[[6,13]])
            global_features=switch_features(torch.tensor(np.stack(grippers),device='cuda')[None])
        token=torch.zeros(1,768,device='cuda',dtype=dtype)
        with torch.inference_mode(): _,residual,action_residual=encoder(target_features(raw,valid=valid,kind=stats['kind'],fk=encoder.fk),torch.ones(1,device='cuda',dtype=torch.bool),token,global_features=global_features,return_action=True)
        noise=torch.randn((1,50,55),generator=torch.Generator().manual_seed(42)).to(device='cuda',dtype=dtype)
        def infer(method,res=None,action_res=None):
            flow.embed_suffix=method
            with torch.inference_mode():return flow.sample_actions(*args,noise=noise.clone(),image_grid_thw=grid,state_residual=res,action_residual=action_res).float().cpu()
        # Capture an actual first-layer input, then isolate the repeated MoE call.
        captured=[]
        first=next(m for m in flow.modules() if isinstance(m,moe_module.Qwen2TokenMoeBlock))
        def capture(module,inputs):
            if not captured:captured.append(inputs[0].detach().clone())
        hook=first.register_forward_pre_hook(capture)
        old=infer(base);repeat=infer(base);new=infer(patched,residual,action_residual)
        hook.remove()
        moe_diagnostic={}
        selected_backend=moe_module.robby_moe_forward
        with torch.inference_mode():
            for label,backend in [('original_atomic',original_moe),('selected',selected_backend)]:
                moe_module.robby_moe_forward=backend
                reference=first(captured[0])[0].clone()
                errors=[float((reference-first(captured[0])[0]).abs().max()) for _ in range(10)]
                moe_diagnostic[label]=dict(repeats=10,max_abs=max(errors),errors=errors)
        moe_module.robby_moe_forward=selected_backend
        with torch.inference_mode():
            t=torch.ones(1,device='cuda',dtype=dtype)
            before=base(args[4],noise,t)
            after=patched(args[4],noise,t,state_residual=residual,action_residual=action_residual)
        # embed_suffix returns (time_embs, suffix_embs, pad_mask, attention_mask).
        suffix_diff=float((before[1]-after[1]).abs().max())
        diff=float((old-new).abs().max());selfdiff=float((old-repeat).abs().max())
        original_actions=server._unapply_batched_actions([prepared],old)['action']
        new_actions=server._unapply_batched_actions([prepared],new)['action']
        physical=float(np.max(np.abs(original_actions-new_actions)))
        threshold=1e-3 if a.precision=='bf16' else 1e-6
        record=dict(task=task,max_abs_normalized=diff,max_abs_physical=physical,baseline_repeat_max=selfdiff,suffix_max_abs=suffix_diff,moe_diagnostic=moe_diagnostic,threshold=threshold,passed=diff<=threshold and physical<=threshold and selfdiff<=threshold and suffix_diff==0)
        records.append(record);print(record,flush=True)
        with (out/(task+'_outputs.npz')).open('xb') as f:np.savez_compressed(f,baseline=old.numpy(),history=new.numpy(),physical_baseline=original_actions,physical_history=new_actions)
    flow.embed_suffix=patched
    report=dict(precision=a.precision,moe_backend=a.moe_backend,weights=a.weights,history_spec=spec,
        gates_forced_zero=stats['kind']=='target_v2',original_embed_sha256=hashlib.sha256(ast.get_source_segment(source,method).encode()).hexdigest(),records=records,passed=all(x['passed'] for x in records))
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise RuntimeError('Real8k zero-initialization identity failed')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['output','config','robot-config','norm','weights','original-model','history-norm','bell-cache','lift-cache','move-cache']:p.add_argument('--'+name,required=True)
    p.add_argument('--moe-backend',choices=['original','fixed_order'],default='original')
    p.add_argument('--precision',choices=['bf16','fp32'],required=True);main(p.parse_args())
