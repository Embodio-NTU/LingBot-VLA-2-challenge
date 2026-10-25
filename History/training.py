"""Small replicated history branch with independent optimizer/RNG and strict resume.

Kept outside the base model FSDP hierarchy to preserve the original8k DCP keys
and Muon optimizer mapping exactly. Complete checkpoints include history.* in
rank extra_state; absence is allowed only at the original8k bootstrap.
"""
import hashlib,json
from pathlib import Path
import torch
import torch.distributed as dist
from .memory import HistoryEncoder, history_enabled
from .target_memory import target_features, target_spec
from .perturbations import make_generators,perturb_history


class HistoryTraining:
    def __init__(self,args):
        self.args=args;self.enabled=bool(args.history_sidecars)
        self.rank=dist.get_rank() if dist.is_initialized() else 0
        self.world=dist.get_world_size() if dist.is_initialized() else 1
        self.encoder=None;self.micro_metrics=[];self.updates=0
        if not self.enabled:return
        content=(Path(args.history_sidecars)/'normalization.json').read_bytes()
        self.norm_hash=hashlib.sha256(content).hexdigest();stats=json.loads(content)
        self.kind=stats['kind'];self.spec=target_spec(self.kind)
        if tuple(stats['offsets'])!=self.spec['offsets']:raise ValueError('Target offsets mismatch')
        if self.spec['per_frame'] and any(stats[key]!=self.spec[key] for key in ('age_scale','input_dim','min_valid')):
            raise ValueError('Sparse target contract mismatch')
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(8042)
            self.encoder=HistoryEncoder(stats['mean'],stats['std'],kind=self.kind,kinematics=stats.get('kinematics'),
                bounded_gates=bool(getattr(args, 'paired10500_arm', ''))).cuda()
        self.generator=torch.Generator(device='cuda').manual_seed(90042+self.rank)
        self.streams=make_generators('cuda',190042+self.rank*10000) if self.kind=='target_v2' else None
        self.optimizer=torch.optim.AdamW(self.encoder.parameters(),lr=args.lr*args.history_lr_multiplier,betas=(.9,.95),eps=1e-8,weight_decay=0)
        self.initial_parameters={name:parameter.detach().clone() for name,parameter in self.encoder.named_parameters()}
        if self.world>1:
            for p in self.encoder.parameters():dist.broadcast(p.data,src=0)
        self.log_path=Path(args.output_dir)/f'history_rank{self.rank}.jsonl'
        self.log_path.parent.mkdir(parents=True,exist_ok=True)

    def prepare(self,batch):
        if not self.enabled:return
        raw=batch.pop('history_raw').float();frame_valid=batch.pop('history_valid').bool()
        if frame_valid.shape != ((len(raw),10) if self.spec['per_frame'] else (len(raw),)):
            raise ValueError('Training validity shape disagrees with history representation')
        valid=frame_valid.sum(-1)>=self.spec['min_valid'] if self.spec['per_frame'] else frame_valid
        generator=self.streams['dropout'] if self.kind=='target_v2' else self.generator
        keep=history_enabled(valid,training=True,generator=generator,dropout=self.args.history_dropout)
        # Dropout samples never pass noise/geometry/encoder, including mixed batches.
        features=torch.zeros(len(raw),10,self.spec['input_dim'],device=raw.device)
        global_features=None
        metrics=dict(eligible_samples=int(valid.sum()),whole_dropout_samples=int((valid & ~keep).sum()),batch_samples=len(raw))
        if self.kind=='target_v2':
            dense=batch.pop('history_dense').float();steps=batch.pop('history_step').long()
            grippers=batch.pop('history_gripper_sequence').float()
            global_features=batch.pop('history_gripper_global').float()
            if keep.any():
                augmented,active,events,details=perturb_history(dense[keep],steps[keep],self.streams,self.encoder.fk,grippers[keep])
                features[keep]=augmented
                global_features[keep]=details['global_features']
                selected=keep.nonzero().flatten()
                keep[selected]=active
                metrics.update(events)
                if self.rank==0 and not (self.log_path.parent/'perturbation_examples.json').exists():
                    def serial(value):
                        if isinstance(value,dict):return {key:serial(item) for key,item in value.items()}
                        return value[:8].detach().cpu().tolist()
                    examples=dict(original=raw[selected][:8].detach().cpu().tolist(),perturbed=serial(details),
                        steps=steps[selected][:8].tolist(),global_update=self.updates+1)
                    with (self.log_path.parent/'perturbation_examples.json').open('x') as stream:json.dump(examples,stream)
        elif keep.any():features[keep]=target_features(raw[keep],generator=self.generator,noise_std=.002,
            kind=self.kind,valid=frame_valid[keep] if self.spec['per_frame'] else None)
        zero=torch.zeros(len(raw),768,device=raw.device)
        _,res,action_residual=self.encoder(features,keep,zero,global_features=global_features,return_action=True)
        batch['state_residual']=res
        if action_residual is not None:batch['action_residual']=action_residual
        batch['history_active']=keep
        self.micro_metrics.append(dict(valid=float(valid.float().mean()),used=float(keep.float().mean()),augmentation=metrics))

    def note_loss(self,loss_log):
        if not self.enabled:return
        m=self.micro_metrics[-1]
        for key,value in loss_log.items():
            if key.startswith('history/'):
                m[key]=float(value.detach())

    def synchronize_and_clip(self,base_clip,max_norm):
        if not self.enabled:return base_clip(max_norm)
        for p in self.encoder.parameters():
            if p.grad is None:p.grad=torch.zeros_like(p)
            if self.world>1:dist.all_reduce(p.grad);p.grad.div_(self.world)
        self.grad_metrics={name:float(p.grad.norm()) for name,p in self.encoder.named_parameters()}
        if not all(torch.isfinite(p.grad).all() for p in self.encoder.parameters()):raise FloatingPointError('Nonfinite history gradients')
        b=base_clip(float('inf'))
        if hasattr(b,'full_tensor'):b=b.full_tensor()
        b=torch.as_tensor(b,device='cuda')
        h=torch.stack([p.grad.float().square().sum() for p in self.encoder.parameters()]).sum().sqrt()
        total=(b.square()+h.square()).sqrt()
        scale=(torch.tensor(max_norm,device='cuda')/(total+1e-6)).clamp(max=1.)
        base_clip(float(b*scale))
        for p in self.encoder.parameters():p.grad.mul_(scale)
        return total

    def step(self,base_lr,global_step):
        if not self.enabled:return
        self.updates+=1
        lr=self.learning_rate(base_lr)
        for group in self.optimizer.param_groups:group['lr']=lr
        self.optimizer.step();self.optimizer.zero_grad(set_to_none=True)
        metrics=dict(step=global_step,updates=self.updates,lr=lr,grad_norms=self.grad_metrics,
              output_weight_norm=float(self.encoder.output.weight.detach().norm()),micro_batches=self.micro_metrics)
        if self.kind=='target_v2':
            metrics['gates']=dict(state=float(self.encoder.effective_gate(self.encoder.state_gate).detach()),
                action=float(self.encoder.effective_gate(self.encoder.action_gate).detach()))
            metrics['parameter_update_norms']={name:float((parameter.detach()-self.initial_parameters[name]).norm())
                for name,parameter in self.encoder.named_parameters()}
        with self.log_path.open('a') as f:f.write(json.dumps(metrics)+'\n')
        if self.updates==50:
            good=metrics['output_weight_norm']>0 and all(v>0 for v in self.grad_metrics.values())
            if self.kind=='target_v2':good=good and all(value>0 for value in metrics['parameter_update_norms'].values())
            if not good:raise RuntimeError('HISTORY_GRADIENT_NOT_STARTED_AT_50')
        self.micro_metrics=[]

    def learning_rate(self, base_lr):
        return base_lr*self.args.history_lr_multiplier*min(self.updates/float(self.args.history_warmup_steps),1.)

    def state_dict(self):
        if not self.enabled:return None
        state=dict(encoder=self.encoder.state_dict(),optimizer=self.optimizer.state_dict(),updates=self.updates,
                    generator=self.generator.get_state(),normalization_sha256=self.norm_hash,
                    dropout=self.args.history_dropout,lr_multiplier=self.args.history_lr_multiplier,kind=self.kind)
        if self.kind=='target_v2':
            state.update(augmentation_rng={name:generator.get_state() for name,generator in self.streams.items()},
                warmup_steps=self.args.history_warmup_steps,perturbation_version=2,injection_version='dual_gated_fp32_v1',kinematics=self.encoder.fk.config)
        return state

    def load(self,extra,step):
        state=extra.get('history')
        if not self.enabled:
            if state is not None:raise ValueError('Control cannot restore a history checkpoint')
            return
        if state is None:
            if step!=getattr(self.args, 'history_bootstrap_step', 8000):raise ValueError('Missing history state outside bootstrap')
            return
        if state['normalization_sha256']!=self.norm_hash or state['kind']!=self.kind:raise ValueError('History representation/statistics mismatch')
        self.encoder.load_state_dict(state['encoder'],strict=True)
        self.optimizer.load_state_dict(state['optimizer']);self.updates=state['updates']
        self.generator.set_state(state['generator'].cpu())
        if self.kind=='target_v2':
            if state['warmup_steps']!=self.args.history_warmup_steps or state['perturbation_version']!=2:
                raise ValueError('History schedule/perturbation resume mismatch')
            if state.get('injection_version')!='dual_gated_fp32_v1':raise ValueError('History injection resume mismatch')
            for name,generator in self.streams.items():generator.set_state(state['augmentation_rng'][name].cpu())
        if state['dropout']!=self.args.history_dropout:raise ValueError('Resume dropout mismatch')
        if self.updates!=step-getattr(self.args, 'history_bootstrap_step', 8000):raise ValueError('History scheduler step mismatch')
        from .state_audit import assert_same
        restored=self.state_dict()
        keys=['encoder','optimizer','generator','updates','normalization_sha256','dropout','kind']
        if self.kind=='target_v2':keys+=['augmentation_rng','warmup_steps','perturbation_version','injection_version','kinematics']
        hashes={key:assert_same(state[key],restored[key],f'history.{key}') for key in keys}
        print(f'STRICT_HISTORY_CONTENT_RESTORED rank={self.rank} '+json.dumps(hashes),flush=True)


def base_clip_function(model,args):
    if args.data_parallel_mode=='fsdp1':return model.clip_grad_norm_
    if hasattr(model,'_ep_param_set'):
        from lingbotvla.distributed.fsdp2.clip_grad_norm import ep_fsdp2_clip_grad_norm
        return lambda maximum:ep_fsdp2_clip_grad_norm(model,maximum)
    return lambda maximum:torch.nn.utils.clip_grad_norm_(model.parameters(),maximum,foreach=True)
