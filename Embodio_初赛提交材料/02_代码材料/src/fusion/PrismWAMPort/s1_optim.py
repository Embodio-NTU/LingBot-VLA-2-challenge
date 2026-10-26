"""FP32 master parameters/accumulation and atomic update-boundary resume."""
import json
import os
from pathlib import Path
import re
import torch
import torch.distributed as dist
from s1_logic import capture_rng, restore_rng

ALLOWED = re.compile(r'projection\.(weight|bias)|residual\.(scale|shift|down|up)'
                     r'|layers\.(\d+)\.(theta|gate|vlm_[kv]\.[ab]\.weight)')
# Name prefix separating the LingBot prefix's parameters from the adapter's in the
# single master dict. It is also how MasterOptimizer splits its two param groups,
# so it must not collide with anything ALLOWED matches.
PREFIX_NAMESPACE = 'prefix.'
# One all_reduce per this many FP32 elements (256MiB per collective). At or below
# the bucket size the behaviour is exactly the old single flat `torch.cat`, which
# is why every pre-v3 topology (3.28e6 parameters) keeps its existing arithmetic.
ALL_REDUCE_BUCKET = 64 * 1024 * 1024


def checked_trainables(adapter, backbone=None, prefix=None, expected_layers=40):
    """Exact per-update allowlist, derived from the adapter's declared topology.

    v1 `lora_residual_v1`: 202 tensors / 29,492,520 parameters.
    v2 `convex_replace_v2`:  42 tensors /  3,278,120 parameters (the 26,214,440
    LoRA parameters have no counterpart once both sources share the frozen
    `k_img`/`v_img`).
    v3 `segment_residual_v3`: v2 plus the per-segment residual (46 tensors /
    3,370,280 at rank 8), and -- when `prefix_trainable` -- the LingBot prefix's
    4,466,667,063 parameters under the `prefix.` namespace.

    A trainable prefix is accepted only if the prefix itself declares it, via the
    module set `prefix._unfreeze` already validated. Nothing here infers
    trainability from `requires_grad` alone: that is the flag this function
    exists to police.
    """
    from s1_port import TOPOLOGY_V1, trainable_names
    named = {n: p for n, p in adapter.named_parameters() if p.requires_grad}
    expected = trainable_names(getattr(adapter, 'topology', TOPOLOGY_V1), expected_layers,
                               getattr(adapter, 'segment_rank', 0))
    if set(named) != expected or not all(ALLOWED.fullmatch(n) for n in named):
        raise ValueError('Trainable adapter allowlist differs')
    allowed_ids = {id(p) for p in named.values()}
    if backbone is not None and any(p.requires_grad and id(p) not in allowed_ids for p in backbone.parameters()):
        raise ValueError('Backbone/proprio unexpectedly trainable')
    if prefix is None:
        return named
    declared = prefix.trainable_named() if hasattr(prefix, 'trainable_named') else {}
    if any(p.requires_grad for p in prefix.parameters()) != bool(declared):
        raise ValueError('LingBot prefix trainability disagrees with its declared set')
    if declared and not getattr(adapter, 'prefix_trainable', False):
        raise ValueError('LingBot prefix is trainable but the adapter was not built for it')
    for name, parameter in declared.items():
        if id(parameter) in allowed_ids:
            raise ValueError('Prefix and adapter share a trainable parameter: ' + name)
        named[PREFIX_NAMESPACE + name] = parameter
    return named


def _hash_tensors(h, items):
    for name, value in items:
        h.update(name.encode())
        # Avoid a full host copy of a multi-billion-parameter module.
        for piece in value.detach().reshape(-1).split(4*1024*1024):
            h.update(piece.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h


def frozen_digest(*modules):
    import hashlib
    h = hashlib.sha256()
    seen = set()
    for module in modules:
        items = []
        for name, value in module.named_parameters():
            if value.requires_grad or id(value) in seen:
                continue
            seen.add(id(value)); items.append((name, value))
        _hash_tensors(h, items)
    return h.hexdigest()


def trainable_digest(named):
    """sha256 over a name->tensor map, in sorted name order.

    `frozen_digest` deliberately skips anything trainable, so once the LingBot
    prefix is being finetuned it no longer certifies 4.47e9 of the parameters the
    run starts from. This pins them instead: called once at step 0, it records
    what the run departed from even though it will not end there.
    """
    import hashlib
    return _hash_tensors(hashlib.sha256(), sorted(named.items())).hexdigest()


class MasterOptimizer:
    """FP32 masters for the adapter and, under v3, for the LingBot prefix.

    The two live in ONE master dict but in two AdamW param groups, split on the
    `prefix.` namespace, because they need different learning rates, different
    weight decay, and -- critically -- separate gradient clipping. A single
    global `clip_grad_norm_` over both would compute one norm dominated by the
    prefix's 4.47e9 parameters and rescale the adapter's 3.37e6 by the prefix's
    factor, silently changing the adapter's effective learning rate by a number
    nobody chose. With one group (every pre-v3 run) the construction, the param
    group list and the resulting state_dict are unchanged.
    """
    def __init__(self, named, config):
        self.named, self.config = named, config
        self.master = {n: torch.nn.Parameter(p.detach().float().clone()) for n, p in named.items()}
        adapter = [n for n in self.master if not n.startswith(PREFIX_NAMESPACE)]
        prefix = [n for n in self.master if n.startswith(PREFIX_NAMESPACE)]
        if not adapter:
            raise ValueError('The adapter parameter group must not be empty')
        self.groups = [adapter] + ([prefix] if prefix else [])
        groups = [{'params': [self.master[n] for n in adapter],
                   'lr': config.lr_for_update(0), 'weight_decay': config.weight_decay}]
        if prefix:
            groups.append({'params': [self.master[n] for n in prefix],
                           'lr': config.prefix_lr_for_update(0),
                           'weight_decay': config.prefix_weight_decay})
        self.optimizer = torch.optim.AdamW(groups, lr=config.lr_for_update(0),
            betas=(config.beta1, config.beta2), weight_decay=config.weight_decay)
        self.update = 0
        self.microstep = 0
        # Pinned on the first microstep; see backward().
        self.unused = None

    def group_parameters(self, index):
        return [self.master[n] for n in self.groups[index]]

    def backward(self, loss):
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        (loss/self.config.accumulation).backward()
        missing = []
        finite_checks = []
        for name, parameter in self.named.items():
            if parameter.grad is None:
                # Every adapter parameter is on the gradient path by construction,
                # so a missing one there is a bug. Inside a trainable LingBot
                # prefix a parameter can legitimately be unused by a prefix-only
                # forward -- the policy constructor drops the LM heads and this
                # forward stops after the prefix fill -- so those are pinned and
                # reported rather than fatal. A CHANGE in that set is fatal.
                if not name.startswith(PREFIX_NAMESPACE):
                    raise RuntimeError('Missing gradient: '+name)
                missing.append(name)
                continue
            # Keep every per-tensor finite check, but reduce their CUDA bools
            # before a single host synchronization. No optimizer update occurs
            # until this check succeeds. NaN/Inf remains fail-closed.
            finite_checks.append(torch.isfinite(parameter.grad).all())
            master = self.master[name]
            gradient = parameter.grad.detach().float()
            if master.grad is None:
                master.grad = gradient.clone()
            else:
                master.grad.add_(gradient)
            parameter.grad = None
        if finite_checks and not torch.stack(finite_checks).all():
            raise RuntimeError('Nonfinite gradient in training microbatch; update aborted')
        if self.unused is None:
            self.unused = missing
        elif self.unused != missing:
            raise RuntimeError('Trainable gradient coverage changed between microsteps')
        self.microstep += 1

    def _all_reduce_grads(self):
        """Bucketed gradient mean over ranks.

        A single flat `torch.cat` of every master gradient needs a contiguous
        temporary as large as the whole gradient set -- 17.9GiB once the prefix is
        in the optimizer, on top of masters, their gradients and Adam's two
        moments. Buckets cap that at 256MiB. Iteration order is the master dict's,
        which is identical on every rank.
        """
        world = dist.get_world_size()

        def flush(bucket):
            if not bucket:
                return
            flat = torch.cat([p.grad.flatten() for p in bucket])
            dist.all_reduce(flat); flat.div_(world)
            start = 0
            for p in bucket:
                p.grad.copy_(flat[start:start+p.numel()].view_as(p)); start += p.numel()

        bucket, numel = [], 0
        for p in self.master.values():
            if p.grad is None:  # Unused trainable prefix parameter; see backward().
                continue
            bucket.append(p); numel += p.numel()
            if numel >= ALL_REDUCE_BUCKET:
                flush(bucket); bucket, numel = [], 0
        flush(bucket)

    def step(self):
        if self.microstep != self.config.accumulation:
            raise ValueError('Must complete exactly configured accumulation')
        if dist.is_initialized():
            self._all_reduce_grads()
        # Per GROUP, never globally: see the class docstring.
        norms = [float(torch.nn.utils.clip_grad_norm_(self.group_parameters(i), self.config.max_grad_norm,
                                                      error_if_nonfinite=True))
                 for i in range(len(self.groups))]
        lr = self.config.lr_for_update(self.update)
        self.optimizer.param_groups[0]['lr'] = lr
        prefix_lr = None
        if len(self.groups) > 1:
            prefix_lr = self.config.prefix_lr_for_update(self.update)
            self.optimizer.param_groups[1]['lr'] = prefix_lr
        self.optimizer.step()
        with torch.no_grad():
            for name, p in self.named.items():
                p.copy_(self.master[name])
        self.optimizer.zero_grad(set_to_none=True)
        self.update += 1; self.microstep = 0
        stats = {'lr': lr, 'grad_norm': norms[0]}
        if prefix_lr is not None:
            stats.update(prefix_lr=prefix_lr, prefix_grad_norm=norms[1],
                         unused_prefix_tensors=len(self.unused or ()))
        return stats

    def state_dict(self):
        if self.microstep:
            raise ValueError('Checkpoint only at update boundaries')
        result = {'master': {n: p.detach().cpu() for n, p in self.master.items()},
                'optimizer': self.optimizer.state_dict(), 'update': self.update,
                'config': self.config.as_dict(), 'microstep': 0}
        if self.config.prefix_trainable:result['unused']=self.unused
        if getattr(self,'execution_plan',None) is not None:result['execution_plan']=self.execution_plan
        return result

    def load_state_dict(self, state):
        if getattr(self,'execution_plan',None) is not None:
            from s1_execution import check_resume_execution
            check_resume_execution(state.get('execution_plan'),self.execution_plan,state['update'])
        elif state.get('execution_plan') is not None:
            raise ValueError('Resume requires the saved execution plan')
        if state['config'] != self.config.as_dict() or state['microstep'] != 0:
            raise ValueError('Optimizer/schedule mismatch')
        if self.master.keys() != state['master'].keys():
            raise ValueError('Master parameter keys differ')
        with torch.no_grad():
            for name, p in self.master.items():
                p.copy_(state['master'][name]); self.named[name].copy_(p)
        self.optimizer.load_state_dict(state['optimizer'])
        self.update = state['update']; self.microstep = 0
        if self.config.prefix_trainable:self.unused=state.get('unused')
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
