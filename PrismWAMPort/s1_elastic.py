"""World-independent S1 progress and compact, verified resume transactions.

No frozen model state_dict is ever serialized. Only trusted, run-owned files
are loaded with pickle; checksums detect interrupted/corrupt writes, not malice.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import uuid

import numpy as np
import torch
import torch.distributed as dist

from s1_logic import capture_rng, generator, restore_rng, seed_for, sha256
from s1_optim import MasterOptimizer
from s1_split import FORMAT as SPLIT_FORMAT, STATE_FILES
from s1_split_v3 import FORMAT as SPLIT_V3_FORMAT

GLOBAL_BATCH = 1024
FORMAT = 's1_elastic_v1'
# Multi-node data parallel: every rank still owns >= 8 of the 1024 windows.
MAX_WORLD = 128


def local_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(torch.cuda.current_device()) if torch.cuda.is_available() else None}


def restore_local_rng(state):
    restore_rng(dict(state, cuda=[]))
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], torch.cuda.current_device())


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class GlobalSampler:
    """One committed global cursor; rank partitioning never changes sample order.

    Epoch-boundary overlap is postponed *within the next epoch*, never dropped.
    Every update has 1024 distinct windows and every epoch still visits all
    windows once. This intentionally versions the old strided sampler, which
    could repeat a window across an epoch boundary in the same global batch.
    """
    def __init__(self, size, seed):
        if size < GLOBAL_BATCH:
            raise ValueError('Need at least 1024 distinct training windows')
        self.size, self.seed = size, seed
        self.epoch = self.position = self.cursor = 0
        self.order = self._shuffle(0)

    def _shuffle(self, epoch):
        return torch.randperm(self.size, generator=generator(self.seed, 'epoch', epoch))

    def next_update(self):
        first = self.cursor
        count = min(GLOBAL_BATCH, self.size - self.position)
        indices = self.order[self.position:self.position + count].tolist()
        self.position += count
        if count < GLOBAL_BATCH:
            self.epoch += 1
            order = self._shuffle(self.epoch).tolist()
            previous = set(indices)
            # Stable partition preserves all examples, including postponed ones.
            self.order = torch.tensor([x for x in order if x not in previous] +
                                      [x for x in order if x in previous])
            self.position = GLOBAL_BATCH - count
            indices += self.order[:self.position].tolist()
        self.cursor += GLOBAL_BATCH
        assert len(set(indices)) == GLOBAL_BATCH
        return list(zip(indices, range(first, self.cursor)))

    def state_dict(self):
        return {k: getattr(self, k) for k in ('size', 'seed', 'epoch', 'position', 'cursor', 'order')}

    def load_state_dict(self, state):
        if state['size'] != self.size or state['seed'] != self.seed:
            raise ValueError('Global sampler dataset/seed mismatch')
        if state['cursor'] % GLOBAL_BATCH or state['cursor'] != state['epoch'] * self.size + state['position']:
            raise ValueError('Invalid committed global cursor')
        order = state['order']
        if not torch.equal(order.sort().values, torch.arange(self.size)):
            raise ValueError('Invalid sampler permutation')
        for key in ('epoch', 'position', 'cursor', 'order'):
            setattr(self, key, state[key])


def partition_update(positions, rank, world, microbatch=8):
    if len(positions) != GLOBAL_BATCH or not 1 <= world <= MAX_WORLD or not 0 <= rank < world:
        raise ValueError(f'Require 1024 samples and 1..{MAX_WORLD} ranks')
    if microbatch not in (1, 4, 8):
        raise ValueError('Only validated microbatch sizes 1/4/8')
    local = positions[rank::world]
    # Use validated B8/B4/B1 paths for the uneven tail. No padded examples,
    # no empty forward, and only one gradient collective per optimizer update.
    offset = 0
    while offset < len(local):
        count = next(b for b in (8, 4, 1) if b <= microbatch and b <= len(local) - offset)
        yield local[offset:offset + count]
        offset += count


class ElasticOptimizer(MasterOptimizer):
    """FP32 accumulation of world * local loss SUM / 1024, then rank MEAN."""
    def __init__(self, named, config, rank=0, world=1):
        super().__init__(named, config)
        self.rank, self.world, self.samples = rank, world, 0

    def backward_samples(self, mean_loss, count):
        if count not in (1, 4, 8):
            raise ValueError('Invalid real microbatch size')
        # Cancel the legacy accumulation divisor; schedule/config remain fixed.
        super().backward(mean_loss * (self.config.accumulation * self.world * count / GLOBAL_BATCH))
        self.samples += count

    def step(self):
        expected = len(range(self.rank, GLOBAL_BATCH, self.world))
        if self.samples != expected:
            raise ValueError(f'Incomplete update: {self.samples} != {expected}')
        self.microstep = self.config.accumulation
        result = super().step()
        self.samples = 0
        return result

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.samples = 0


class CheckpointStore:
    """A dedicated run root. Never adopts/prunes unmarked existing experiments."""
    def __init__(self, root, *, create=False, checkpoint_format=FORMAT):
        self.root = Path(root)
        if create:
            self.root.mkdir(parents=True, exist_ok=False)
            if checkpoint_format not in (FORMAT, SPLIT_FORMAT, SPLIT_V3_FORMAT):
                raise ValueError('Unsupported checkpoint format')
            atomic_json(self.root / 'owner.json', {'format': checkpoint_format, 'run_id': uuid.uuid4().hex})
        if self.root.is_symlink():
            raise ValueError('Run root must not be a symlink')
        self.owner = json.loads((self.root / 'owner.json').read_text())
        if self.owner['format'] not in (FORMAT, SPLIT_FORMAT, SPLIT_V3_FORMAT):
            raise ValueError('Unowned run directory')
        self.format = self.owner['format']
        self.run_id = self.owner['run_id']

    def set_base(self, provenance):
        base = {'format': self.format, 'run_id': self.run_id, 'provenance': provenance}
        path = self.root / 'base.json'
        if path.exists():
            if json.loads(path.read_text()) != base:
                raise ValueError('Immutable model/data/config/source reference changed')
        else:
            atomic_json(path, base)
        return sha256(path)

    def begin(self, step, world):
        if step < 0 or (step and step % 5) or not 1 <= world <= MAX_WORLD:
            raise ValueError('Only update0 or five-update checkpoints')
        pending = self.root / f'.pending_{step:08d}_{uuid.uuid4().hex}'
        pending.mkdir()
        atomic_json(pending / 'owner.json', dict(self.owner, step=step, world=world))
        return pending

    def write(self, pending, name, payload):
        if Path(name).name != name:
            raise ValueError('Invalid checkpoint filename')
        with (pending / name).open('xb') as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())

    def write_state(self, pending, state):
        if self.format == SPLIT_V3_FORMAT:
            from s1_split_v3 import write_state
            write_state(self.write, pending, state)
        elif self.format == SPLIT_FORMAT:
            from s1_split import write_state
            write_state(self.write, pending, state)
        else:
            self.write(pending, 'state.pt', state)

    def read_state(self, path):
        if self.format == SPLIT_V3_FORMAT:
            from s1_split_v3 import read_state
            return read_state(path, self.verify(path))
        from s1_split import read_state
        return read_state(path, self.verify(path))

    def state_files(self, path):
        if self.format == SPLIT_V3_FORMAT:
            from s1_split_v3 import required_files
            return required_files(path)
        return list(STATE_FILES if self.format == SPLIT_FORMAT else ('state.pt',))

    def commit(self, pending):
        owner = json.loads((pending / 'owner.json').read_text())
        if owner['run_id'] != self.run_id:
            raise ValueError('Foreign pending checkpoint')
        required = self.state_files(pending) + [f'rng_{r}.pt' for r in range(owner['world'])]
        files = {name: {'bytes': (pending / name).stat().st_size,
                        'sha256': sha256(pending / name)} for name in required}
        manifest = dict(owner, base_sha256=sha256(self.root / 'base.json'), files=files)
        atomic_json(pending / 'manifest.json', manifest)
        atomic_json(pending / 'COMPLETE.json', {'manifest_sha256': sha256(pending / 'manifest.json')})
        self.verify(pending)
        final = self.root / f'checkpoint_{owner["step"]:08d}'
        if final.exists():
            # An invalid checkpoint is evidence, never overwritten or deleted.
            final = self.root / (final.name + '_' + uuid.uuid4().hex)
        os.rename(pending, final)
        fsync_dir(self.root)
        self.verify(final)
        atomic_json(self.root / 'latest.json', {'name': final.name, 'step': owner['step']})
        return final

    def verify(self, path):
        path = Path(path)
        if path.parent != self.root or path.is_symlink() or not path.is_dir():
            raise ValueError('Checkpoint outside owned run')
        for name in ('owner.json', 'manifest.json', 'COMPLETE.json'):
            if (path / name).is_symlink():
                raise ValueError('Symlink metadata')
        manifest = json.loads((path / 'manifest.json').read_text())
        marker = json.loads((path / 'COMPLETE.json').read_text())
        owner = json.loads((path / 'owner.json').read_text())
        if (manifest['format'] != self.format or manifest['run_id'] != self.run_id or
                any(manifest[k] != owner[k] for k in ('format', 'run_id', 'step', 'world')) or
                marker['manifest_sha256'] != sha256(path / 'manifest.json') or
                manifest['base_sha256'] != sha256(self.root / 'base.json')):
            raise ValueError('Checkpoint manifest identity/hash mismatch')
        expected = {*self.state_files(path),
                    *(f'rng_{r}.pt' for r in range(manifest['world']))}
        if set(manifest['files']) != expected:
            raise ValueError('Incomplete checkpoint file inventory')
        for name, info in manifest['files'].items():
            file = path / name
            if file.is_symlink() or file.stat().st_size != info['bytes'] or sha256(file) != info['sha256']:
                raise ValueError('Checkpoint payload checksum mismatch: ' + name)
        return manifest

    def valid(self):
        result = []
        for path in self.root.glob('checkpoint_*'):
            try:
                result.append((self.verify(path)['step'], path))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return sorted(result, key=lambda row: (row[0], row[1].name))

    def latest(self):
        valid = self.valid()
        return valid[-1][1] if valid else None

    def prune(self):
        valid = self.valid()  # Verify payloads before touching ANY checkpoint.
        if not valid:
            return []
        latest_step, latest = valid[-1]
        hundred = max((s for s, _ in valid if s % 100 == 0), default=0)
        removed = []
        for step, path in valid:
            keep = path == latest or step % 100 == 0 or (step % 25 == 0 and step > hundred)
            if not keep:
                # Narrow ownership and path checks immediately before deletion.
                self.verify(latest)
                self.verify(path)
                shutil.rmtree(path)
                removed.append(path.name)
        fsync_dir(self.root)
        return removed


def save_distributed(store, optim, sampler):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    pending = [str(store.begin(optim.update, world)) if rank == 0 else None]
    if dist.is_initialized():
        dist.broadcast_object_list(pending, src=0)
    path = Path(pending[0])
    # At a committed boundary forward weights are exactly casts of FP32 masters.
    # The frozen modules (including adapter's registered frozen cross-attention
    # submodules) must NEVER be passed to torch.save.
    if rank == 0:
        if sampler.cursor != optim.update * GLOBAL_BATCH:
            raise ValueError('Sampler/update disagreement')
        store.write_state(path, {'optim': optim.state_dict(), 'sampler': sampler.state_dict(),
                                'augmentation': 'per-global-ordinal-v1'})
    # Rank0 writes every rank's RNG file: across nodes, ranks can run under
    # different UIDs on the shared run root, so only one writer owns checkpoints.
    rngs = [None] * world
    if dist.is_initialized():
        dist.gather_object(local_rng(), rngs if rank == 0 else None, dst=0)
    else:
        rngs[0] = local_rng()
    if rank == 0:
        for r, rng in enumerate(rngs):
            store.write(path, f'rng_{r}.pt', rng)
    if dist.is_initialized():
        dist.barrier()
    committed = None
    if rank == 0:
        committed = store.commit(path)
        store.prune()
    if dist.is_initialized():
        dist.barrier()
    return committed


def load_distributed(store, optim, sampler):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    # Select once on rank0; every rank must load the same fallback.
    selected = [str(store.latest()) if rank == 0 else None]
    if dist.is_initialized():
        dist.broadcast_object_list(selected, src=0)
    if selected[0] == 'None':
        raise ValueError('No valid committed checkpoint; refusing silent restart')
    path = Path(selected[0])
    metadata = store.verify(path)
    state = store.read_state(path)
    if state['optim']['update'] != metadata['step'] or state['sampler']['cursor'] != metadata['step'] * GLOBAL_BATCH:
        raise ValueError('Checkpoint progress disagreement')
    if state['augmentation'] != 'per-global-ordinal-v1':
        raise ValueError('Unknown augmentation semantics')
    optim.load_state_dict(state['optim'])
    sampler.load_state_dict(state['sampler'])
    if world == metadata['world']:
        rng = torch.load(path / f'rng_{rank}.pt', map_location='cpu', weights_only=False)
        restore_local_rng(rng)
        mode = 'same-world-exact-rng'
    else:
        # Per-example noise/augmentation use global ordinals and are unchanged.
        # Incidental global RNG cannot be mapped bitwise across different ranks.
        seed = seed_for(sampler.seed, 'elastic-restart', optim.update, rank)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        mode = 'cross-world-global-ordinal-rng'
    return {'checkpoint': path.name, 'step': optim.update, 'old_world': metadata['world'], 'rng_mode': mode}
