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
        if self.kind=='target_sparse96' and any(stats[key]!=self.spec[key] for key in ('age_scale','input_dim','min_valid')):
            raise ValueError('Sparse target contract mismatch')
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(8042)
            self.encoder=HistoryEncoder(stats['mean'],stats['std'],kind=self.kind).cuda()
        self.generator=torch.Generator(device='cuda').manual_seed(90042+self.rank)
        self.optimizer=torch.optim.AdamW(self.encoder.parameters(),lr=args.lr*args.history_lr_multiplier,betas=(.9,.95),eps=1e-8,weight_decay=0)
        if self.world>1:
            for p in self.encoder.parameters():dist.broadcast(p.data,src=0)
        self.log_path=Path(args.output_dir)/f'history_rank{self.rank}.jsonl'
        self.log_path.parent.mkdir(parents=True,exist_ok=True)

    def prepare(self,batch):
        if not self.enabled:return
        raw=batch.pop('history_raw').float();frame_valid=batch.pop('history_valid').bool()
        if frame_valid.shape != ((len(raw),10) if self.kind=='target_sparse96' else (len(raw),)):
            raise ValueError('Training validity shape disagrees with history representation')
        valid=frame_valid.sum(-1)>=self.spec['min_valid'] if self.kind=='target_sparse96' else frame_valid
        keep=history_enabled(valid,training=True,generator=self.generator,dropout=self.args.history_dropout)
        # Dropout samples never pass noise/geometry/encoder, including mixed batches.
        features=torch.zeros(len(raw),10,self.spec['input_dim'],device=raw.device)
        if keep.any():features[keep]=target_features(raw[keep],generator=self.generator,noise_std=.002,
            kind=self.kind,valid=frame_valid[keep] if self.kind=='target_sparse96' else None)
        zero=torch.zeros(len(raw),768,device=raw.device)
        _,res=self.encoder(features,keep,zero)
        batch['state_residual']=res
        self.micro_metrics.append(dict(valid=float(valid.float().mean()),used=float(keep.float().mean())))

    def note_loss(self,loss_log):
        if not self.enabled:return
        m=self.micro_metrics[-1]
        for k in ['mean','p95','max']:
            key='history/residual_ratio_'+k
            if key in loss_log:m[key]=float(loss_log[key].detach())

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
        lr=base_lr*self.args.history_lr_multiplier*min(self.updates/100.,1.)
        for group in self.optimizer.param_groups:group['lr']=lr
        self.optimizer.step();self.optimizer.zero_grad(set_to_none=True)
        metrics=dict(step=global_step,updates=self.updates,lr=lr,grad_norms=self.grad_metrics,
              output_weight_norm=float(self.encoder.output.weight.detach().norm()),micro_batches=self.micro_metrics)
        with self.log_path.open('a') as f:f.write(json.dumps(metrics)+'\n')
        if self.updates==50:
            good=metrics['output_weight_norm']>0 and all(v>0 for v in self.grad_metrics.values())
            if not good:raise RuntimeError('HISTORY_GRADIENT_NOT_STARTED_AT_50')
        self.micro_metrics=[]

    def state_dict(self):
        if not self.enabled:return None
        return dict(encoder=self.encoder.state_dict(),optimizer=self.optimizer.state_dict(),updates=self.updates,
                    generator=self.generator.get_state(),normalization_sha256=self.norm_hash,
                    dropout=self.args.history_dropout,lr_multiplier=self.args.history_lr_multiplier,kind=self.kind)

    def load(self,extra,step):
        state=extra.get('history')
        if not self.enabled:
            if state is not None:raise ValueError('Control cannot restore a history checkpoint')
            return
        if state is None:
            if step!=8000:raise ValueError('Missing history state outside baseline8k bootstrap')
            return
        if state['normalization_sha256']!=self.norm_hash or state['kind']!=self.kind:raise ValueError('History representation/statistics mismatch')
        self.encoder.load_state_dict(state['encoder'],strict=True)
        self.optimizer.load_state_dict(state['optimizer']);self.updates=state['updates']
        self.generator.set_state(state['generator'].cpu())
        if state['dropout']!=self.args.history_dropout:raise ValueError('Resume dropout mismatch')
        if self.updates!=step-8000:raise ValueError('History scheduler step mismatch')
        from .state_audit import assert_same
        restored=self.state_dict()
        hashes={key:assert_same(state[key],restored[key],f'history.{key}')
                for key in ['encoder','optimizer','generator','updates','normalization_sha256','dropout','kind']}
        print(f'STRICT_HISTORY_CONTENT_RESTORED rank={self.rank} '+json.dumps(hashes),flush=True)


def base_clip_function(model,args):
    if args.data_parallel_mode=='fsdp1':return model.clip_grad_norm_
    if hasattr(model,'_ep_param_set'):
        from lingbotvla.distributed.fsdp2.clip_grad_norm import ep_fsdp2_clip_grad_norm
        return lambda maximum:ep_fsdp2_clip_grad_norm(model,maximum)
    return lambda maximum:torch.nn.utils.clip_grad_norm_(model.parameters(),maximum,foreach=True)
