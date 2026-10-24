"""Replicated BF16 forward, sharded FP32 master/Adam, exact sample-sum reduction.

No collectives inside forwards/backwards: uneven real-sample tails are legal.
Gradient communication uses one parameter at a time, never a 5.5B flat copy.
Named CPU checkpoint shards can be repartitioned at any supported world size.
"""
import torch
import torch.distributed as dist


def ownership(named, world):
    loads = [0]*world
    owners = {}
    for name in sorted(named, key=lambda n: (-named[n].numel(), n)):
        rank = min(range(world), key=lambda r: (loads[r],r))
        owners[name] = rank
        loads[rank] += named[name].numel()
    return owners


class ShardedOptimizer:
    def __init__(self, named, groups, config, rank=0, world=1):
        if not named or set(named) != set(groups) or not 0 <= rank < world <= 8:
            raise ValueError('Invalid named plan/world')
        self.named = dict(sorted(named.items()))
        self.groups, self.config, self.rank, self.world = groups, config, rank, world
        self.owners = ownership(self.named, world)
        self.master = {n: torch.nn.Parameter(p.detach().float().clone())
                       for n,p in self.named.items() if self.owners[n] == rank}
        param_groups = [{'params':[p for n,p in self.master.items() if groups[n] == group], 'name':group}
                        for group in sorted(set(groups.values()))]
        param_groups = [g for g in param_groups if g['params']]
        self.optimizer = torch.optim.AdamW(param_groups, lr=1., betas=(config.beta1,config.beta2),
                                          weight_decay=config.weight_decay, foreach=False) if param_groups else None
        self.gradients = {}
        self.samples = 0
        self.update = config.parent_step

    def backward_samples(self, loss, count):
        if count not in (1,4,8) or not bool(torch.isfinite(loss)):
            raise ValueError('Invalid sample count or nonfinite loss')
        (loss*(count/1024)).backward()
        finite = torch.ones((), dtype=torch.bool, device=loss.device)
        for name,p in self.named.items():
            if p.grad is None:
                raise ValueError('Missing gradient: '+name)
            g = p.grad.detach().float()
            finite.logical_and_(torch.isfinite(g).all())
            if name in self.gradients: self.gradients[name].add_(g)
            else: self.gradients[name] = g.clone() if g.data_ptr() == p.grad.data_ptr() else g
            p.grad = None
        if not bool(finite): raise ValueError('Nonfinite gradient')
        self.samples += count

    @torch.no_grad()
    def step(self):
        if self.samples != len(range(self.rank,1024,self.world)):
            raise ValueError('Incomplete real-sample update')
        if set(self.gradients) != set(self.named): raise ValueError('Missing accumulated gradient')
        device = next(iter(self.named.values())).device
        norm_sq = torch.zeros((),device=device,dtype=torch.float64)
        for name in self.named:
            gradient = self.gradients.pop(name)
            if self.world > 1: dist.reduce(gradient, dst=self.owners[name], op=dist.ReduceOp.SUM)
            if self.owners[name] == self.rank:
                self.master[name].grad = gradient
                norm_sq.add_(torch.linalg.vector_norm(gradient,dtype=torch.float64).square())
        if self.world > 1: dist.all_reduce(norm_sq)
        norm = norm_sq.sqrt()
        if not bool(torch.isfinite(norm)): raise ValueError('Nonfinite global gradient norm')
        factor = (self.config.max_grad_norm/(norm+1e-6)).clamp(max=1).float()
        for p in self.master.values(): p.grad.mul_(factor)
        lrs = {g:self.config.group_lr(g,self.update) for g in set(self.groups.values())}
        if self.optimizer:
            for group in self.optimizer.param_groups: group['lr'] = lrs[group['name']]
            self.optimizer.step()
        for name,p in self.named.items():
            if self.owners[name] == self.rank: p.copy_(self.master[name])
            if self.world > 1: dist.broadcast(p, src=self.owners[name])
        if self.optimizer: self.optimizer.zero_grad(set_to_none=True)
        self.update += 1; self.samples = 0
        return {'lr':lrs.get('language',next(iter(lrs.values()))), 'lr_groups':lrs,
                'grad_norm':float(norm), 'vft_step':self.update-self.config.parent_step}

    def shard_state(self):
        if self.samples or self.gradients: raise ValueError('Checkpoint only at completed updates')
        def cpu(value):
            return value.detach().cpu() if isinstance(value,torch.Tensor) else value
        return {'format':'vlm_named_adam_v1','update':self.update,'rank':self.rank,'world':self.world,
                'config':self.config.as_dict(),
                'master':{n:p.detach().cpu() for n,p in self.master.items()},
                'adam':{n:{k:cpu(v) for k,v in self.optimizer.state[p].items()} for n,p in self.master.items()},
                'groups':{n:self.groups[n] for n in self.master}}

    @torch.no_grad()
    def load_shards(self, shards):
        seen = set(); update = None
        for state in shards:
            if state['format'] != 'vlm_named_adam_v1' or state['config'] != self.config.as_dict():
                raise ValueError('Optimizer format/config mismatch')
            if update is not None and update != state['update']: raise ValueError('Mixed shard steps')
            update = state['update']
            if set(state['master']) != set(state['adam']) or set(state['master']) != set(state['groups']):
                raise ValueError('Incomplete named optimizer shard')
            for name,value in state['master'].items():
                if name in seen or name not in self.named or self.groups[name] != state['groups'][name]:
                    raise ValueError('Foreign/duplicate parameter: '+name)
                self.restore_parameter(name,value,state['adam'][name])
                seen.add(name)
        if seen != set(self.named): raise ValueError('Incomplete sharded parameter inventory')
        self.update = update; self.samples = 0; self.gradients.clear()

    @torch.no_grad()
    def restore_parameter(self, name, value, state):
        p = self.named[name]
        if value.shape != p.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError('Invalid FP32 master: '+name)
        p.copy_(value)
        if name not in self.master: return
        master = self.master[name]; master.copy_(value)
        if state:
            if set(state) != {'step','exp_avg','exp_avg_sq'}: raise ValueError('Invalid Adam fields')
            for key in ('exp_avg','exp_avg_sq'):
                if state[key].shape != master.shape or state[key].dtype != torch.float32 or not torch.isfinite(state[key]).all():
                    raise ValueError('Invalid Adam tensor: '+name)
            if not torch.isfinite(state['step']) or state['step'].numel()!=1 or float(state['step']) < 0:
                raise ValueError('Invalid Adam step')
        self.optimizer.state[master] = {k:v.to(master.device) if k!='step' else v.cpu().clone()
                                       for k,v in state.items()}
        master.grad = None; p.grad = None
