"""FP32 master parameters/accumulation and atomic update-boundary resume."""
import json
import os
from pathlib import Path
import re
import torch
import torch.distributed as dist
from s1_logic import capture_rng, restore_rng

ALLOWED = re.compile(r'projection\.(weight|bias)|layers\.(\d+)\.(theta|gate|vlm_[kv]\.[ab]\.weight)')


def checked_trainables(adapter, backbone=None, prefix=None, expected_layers=40):
    """Exact per-update allowlist, derived from the adapter's declared topology.

    v1 `lora_residual_v1`: 202 tensors / 29,492,520 parameters.
    v2 `convex_replace_v2`:  42 tensors /  3,278,120 parameters (the 26,214,440
    LoRA parameters have no counterpart once both sources share the frozen
    `k_img`/`v_img`).
    """
    from s1_port import TOPOLOGY_V1, trainable_names
    named = {n: p for n, p in adapter.named_parameters() if p.requires_grad}
    expected = trainable_names(getattr(adapter, 'topology', TOPOLOGY_V1), expected_layers)
    if set(named) != expected or not all(ALLOWED.fullmatch(n) for n in named):
        raise ValueError('Trainable adapter allowlist differs')
    allowed_ids = {id(p) for p in named.values()}
    if backbone is not None and any(p.requires_grad and id(p) not in allowed_ids for p in backbone.parameters()):
        raise ValueError('Backbone/proprio unexpectedly trainable')
    if prefix is not None and any(p.requires_grad for p in prefix.parameters()):
        raise ValueError('LingBot prefix unexpectedly trainable')
    return named


def frozen_digest(*modules):
    import hashlib
    h = hashlib.sha256()
    seen = set()
    for module in modules:
        for name, value in module.named_parameters():
            if value.requires_grad or id(value) in seen:
                continue
            seen.add(id(value)); h.update(name.encode())
            # Avoid a full frozen-model host copy.
            for piece in value.detach().reshape(-1).split(4*1024*1024):
                h.update(piece.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class MasterOptimizer:
    def __init__(self, named, config):
        self.named, self.config = named, config
        self.master = {n: torch.nn.Parameter(p.detach().float().clone()) for n, p in named.items()}
        self.optimizer = torch.optim.AdamW(list(self.master.values()), lr=config.lr_for_update(0),
            betas=(config.beta1, config.beta2), weight_decay=config.weight_decay)
        self.update = 0
        self.microstep = 0

    def backward(self, loss):
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        (loss/self.config.accumulation).backward()
        for name, parameter in self.named.items():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError('Missing/nonfinite gradient: '+name)
            master = self.master[name]
            gradient = parameter.grad.detach().float()
            if master.grad is None:
                master.grad = gradient.clone()
            else:
                master.grad.add_(gradient)
            parameter.grad = None
        self.microstep += 1

    def step(self):
        if self.microstep != self.config.accumulation:
            raise ValueError('Must complete exactly configured accumulation')
        if dist.is_initialized():
            flat = torch.cat([p.grad.flatten() for p in self.master.values()])
            dist.all_reduce(flat); flat.div_(dist.get_world_size())
            start = 0
            for p in self.master.values():
                p.grad.copy_(flat[start:start+p.numel()].view_as(p)); start += p.numel()
        norm = torch.nn.utils.clip_grad_norm_(list(self.master.values()), self.config.max_grad_norm,
                                             error_if_nonfinite=True)
        lr = self.config.lr_for_update(self.update)
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        self.optimizer.step()
        with torch.no_grad():
            for name, p in self.named.items():
                p.copy_(self.master[name])
        self.optimizer.zero_grad(set_to_none=True)
        self.update += 1; self.microstep = 0
        return {'lr': lr, 'grad_norm': float(norm)}

    def state_dict(self):
        if self.microstep:
            raise ValueError('Checkpoint only at update boundaries')
        return {'master': {n: p.detach().cpu() for n, p in self.master.items()},
                'optimizer': self.optimizer.state_dict(), 'update': self.update,
                'config': self.config.as_dict(), 'microstep': 0}

    def load_state_dict(self, state):
        if state['config'] != self.config.as_dict() or state['microstep'] != 0:
            raise ValueError('Optimizer/schedule mismatch')
        if self.master.keys() != state['master'].keys():
            raise ValueError('Master parameter keys differ')
        with torch.no_grad():
            for name, p in self.master.items():
                p.copy_(state['master'][name]); self.named[name].copy_(p)
        self.optimizer.load_state_dict(state['optimizer'])
        self.update = state['update']; self.microstep = 0
        self.optimizer.zero_grad(set_to_none=True)
        for p in self.named.values():
            p.grad = None


def save_checkpoint(path, optim, stream, provenance):
    path = Path(path)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    pending = path.with_name(path.name+'.pending')
    if rank == 0:
        if path.exists() or pending.exists():
            raise FileExistsError(path)
        pending.mkdir(parents=True)
    if dist.is_initialized(): dist.barrier()
    payload = {'format': 'star_adapter_s1_resume_v1', 'optim': optim.state_dict(),
               'stream': stream.state_dict(), 'rng': capture_rng(), 'provenance': provenance,
               'rank': rank, 'world': world}
    with open(pending/f'rank{rank}.pt', 'xb') as f:
        torch.save(payload, f); f.flush(); os.fsync(f.fileno())
    if dist.is_initialized(): dist.barrier()
    if rank == 0:
        with open(pending/'complete.json', 'x') as f:
            json.dump({'world': world, 'update': optim.update, 'provenance': provenance}, f)
            f.flush(); os.fsync(f.fileno())
        os.rename(pending, path)
        fd = os.open(path.parent, os.O_DIRECTORY); os.fsync(fd); os.close(fd)
    if dist.is_initialized(): dist.barrier()


def load_checkpoint(path, optim, stream, provenance):
    path = Path(path)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    complete = json.loads((path/'complete.json').read_text())
    if complete['world'] != world or complete['provenance'] != provenance:
        raise ValueError('Checkpoint world/provenance mismatch')
    # Only locally generated, trusted training checkpoints may be passed here.
    state = torch.load(path/f'rank{rank}.pt', map_location='cpu', weights_only=False)
    if (state['format'], state['rank'], state['world'], state['provenance']) != (
            'star_adapter_s1_resume_v1', rank, world, provenance):
        raise ValueError('Checkpoint identity mismatch')
    if complete['update'] != state['optim']['update']:
        raise ValueError('Incomplete checkpoint')
    optim.load_state_dict(state['optim']); stream.load_state_dict(state['stream']); restore_rng(state['rng'])
