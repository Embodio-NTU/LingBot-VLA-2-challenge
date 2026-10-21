"""Read-only BF16 and action-to-state attention diagnosis of legacy history10k."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle

import numpy as np
import torch
import yaml

from History.memory import HistoryEncoder
from History.target_memory import ARM_INDICES,target_features


def main(args):
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    config=yaml.safe_load(Path(args.config).read_text())
    robot=yaml.safe_load(Path(args.robot_config).read_text());robot['norm_stats']=args.norm
    (output/'configs/robot_configs').mkdir(parents=True)
    (output/'configs/robot_configs/robotwin.yaml').write_text(yaml.safe_dump(robot))
    config['data']['robot_config_root']=str(output/'configs/robot_configs')
    (output/'inference.yaml').write_text(yaml.safe_dump(config))
    os.environ['EVAL_CONFIG']=str(output/'inference.yaml')
    os.chdir(output)
    from History.evaluation.inference_policy import LingbotVLAv2Server
    from History.deterministic_moe import install
    install()
    server=LingbotVLAv2Server(path_to_pi_model=args.weights,robot_norm_path=args.norm,
        use_length=50,chunk_ret=True,use_bf16=True,use_fp32=False,use_compile=False)
    server.reset('robotwin')
    saved=torch.load(Path(args.weights)/'history.pt',map_location='cpu',weights_only=False)
    if saved['kind']!='target' or saved['updates']!=2000:raise ValueError('Diagnostic requires original history10k')
    encoder=HistoryEncoder(kind='target').cuda().eval();encoder.load_state_dict(saved['encoder'],strict=True)
    flow=server.vla.model;attention=flow.qwenvl_with_expert
    if attention.config.attention_implementation!='eager':raise ValueError('Diagnostic requires unchanged eager action attention')
    original_attention=attention.attention_interface
    layer_count=len(attention.qwen_expert.model.layers)
    attention_rows=[];sample_rows=[];context={}
    def capture(query,key,value,mask):
        result=original_attention(query,key,value,mask)
        if query.shape[1]==51 and key.shape[1]>51:
            repeated=key.repeat_interleave(query.shape[2]//key.shape[2],dim=2)
            scores=torch.einsum('bqhd,bkhd->bhqk',query[:,1:].float(),repeated.float())*query.shape[-1]**-.5
            scores=torch.where(mask[:,None,1:,:],scores,-2.3819763e38)
            probability=torch.softmax(scores,dim=-1)
            index=context['calls'];context['calls']+=1
            attention_rows.append(dict(sample=context['sample'],mode=context['mode'],layer=index%layer_count,
                denoise_step=index//layer_count,state_key=key.shape[1]-51,total_keys=key.shape[1],
                mean_state_attention=float(probability[...,key.shape[1]-51].mean()),
                mean_visible_uniform_attention=float((1/mask[:,1:].sum(-1).float()).mean())))
        return result
    attention.attention_interface=capture
    try:
        for cache_argument in args.cache:
            task,directory=cache_argument.split('=',1);cache=Path(directory)
            available=sorted(int(path.stem) for path in cache.glob('*.pkl') if path.stem.isdigit() and int(path.stem)>=30)
            selected=[available[index] for index in np.linspace(0,len(available)-1,8).round().astype(int)]
            for step in selected:
                rows=[]
                for index in [step]+[step-offset for offset in encoder.spec['offsets']]:
                    with (cache/f'{index}.pkl').open('rb') as stream:rows.append(pickle.load(stream))
                row=rows[0]
                observation={'observation.images.cam_high':row['observation']['head_camera']['rgb'],
                    'observation.images.cam_left_wrist':row['observation']['left_camera']['rgb'],
                    'observation.images.cam_right_wrist':row['observation']['right_camera']['rgb'],
                    'observation.state':row['joint_action']['vector'],'task':task.replace('_',' ')}
                prepared=server._prepare_model_input(observation)
                model_args=[prepared[key][None].cuda() for key in ('images','img_masks','lang_tokens','lang_masks','state')]
                model_args[0]=model_args[0].to(torch.bfloat16);model_args[4]=model_args[4].to(torch.bfloat16)
                grid=prepared.get('image_grid_thw');grid=None if grid is None else grid.cuda().long()
                raw=torch.tensor(np.stack([np.asarray(item['joint_action']['vector'])[list(ARM_INDICES)] for item in rows]),device='cuda',dtype=torch.float32)[None]
                with torch.inference_mode():
                    _,residual=encoder(target_features(raw),torch.ones(1,device='cuda',dtype=torch.bool),torch.zeros(1,768,device='cuda'))
                    token=flow.state_proj(model_args[4])
                    legacy_sum=token+residual.to(token.dtype)
                    fp32_sum=(token.float()+residual).to(token.dtype)
                    noise=torch.randn((1,50,55),generator=torch.Generator().manual_seed(42)).cuda().to(torch.bfloat16)
                    actions={}
                    for mode in ('off','normal'):
                        context.update(sample=f'{task}:{step}',mode=mode,calls=0)
                        actions[mode]=flow.sample_actions(*model_args,noise=noise.clone(),image_grid_thw=grid,
                            state_residual=residual if mode=='normal' else None).float().cpu()
                        if context['calls']!=10*layer_count:raise ValueError('Incomplete per-layer attention capture')
                physical={mode:server._unapply_batched_actions([prepared],value)['action'] for mode,value in actions.items()}
                record=dict(task=task,step=step,legacy_bf16_unchanged_fraction=float((legacy_sum==token).float().mean()),
                    fp32_add_bf16_unchanged_fraction=float((fp32_sum==token).float().mean()),
                    residual_state_norm_ratio=float(residual.norm()/token.float().norm()),
                    normalized_actions_exact=torch.equal(actions['off'],actions['normal']),
                    normalized_action_equal_fraction=float((actions['off']==actions['normal']).float().mean()),
                    normalized_action_max_abs=float((actions['off']-actions['normal']).abs().max()),
                    physical_actions_exact=bool(np.array_equal(physical['off'],physical['normal'])),
                    physical_action_max_abs=float(np.abs(physical['off']-physical['normal']).max()))
                sample_rows.append(record)
                with (output/f'{task}_{step}_actions.npz').open('xb') as stream:
                    np.savez_compressed(stream,off=physical['off'],normal=physical['normal'])
                print(json.dumps(record),flush=True)
    finally:attention.attention_interface=original_attention
    by_layer=[]
    for mode in ('off','normal'):
        for layer in range(layer_count):
            records=[row for row in attention_rows if row['mode']==mode and row['layer']==layer]
            by_layer.append(dict(mode=mode,layer=layer,observations=len(records),
                mean_state_attention=float(np.mean([row['mean_state_attention'] for row in records])),
                uniform_attention=float(np.mean([row['mean_visible_uniform_attention'] for row in records]))))
    report=dict(weights=args.weights,history_sha256=hashlib.sha256((Path(args.weights)/'history.pt').read_bytes()).hexdigest(),
        samples=sample_rows,attention=by_layer,attention_per_sample_step=attention_rows,
        scope='legacy10k;24 real cached observations; no training and no executor changes',passed=True)
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('output','weights','config','robot-config','norm'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--cache',action='append',required=True)
    main(parser.parse_args())
