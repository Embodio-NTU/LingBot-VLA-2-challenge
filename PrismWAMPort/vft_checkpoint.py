"""Separate, atomic, named-shard SFT checkpoints. Never adopt an adapter run."""
import json
import os
from pathlib import Path
import random
import shutil
import uuid
import numpy as np
import torch
import torch.distributed as dist
from s1_elastic import atomic_json, fsync_dir, local_rng, restore_local_rng, GLOBAL_BATCH
from s1_logic import sha256, seed_for
FORMAT = 'vlm_full_action_sharded_v1'
MAX_WORLD = 8

class CheckpointStore:
    """A dedicated run root. Never adopts/prunes unmarked existing experiments."""
    def __init__(self, root, *, create=False):
        self.root = Path(root)
        if create:
            self.root.mkdir(parents=True, exist_ok=False)
            atomic_json(self.root / 'owner.json', {'format': FORMAT, 'run_id': uuid.uuid4().hex})
        if self.root.is_symlink():
            raise ValueError('Run root must not be a symlink')
        self.owner = json.loads((self.root / 'owner.json').read_text())
        if self.owner['format'] != FORMAT:
            raise ValueError('Unowned run directory')
        self.run_id = self.owner['run_id']
        self._verified_files = {}

    def set_base(self, provenance):
        base = {'format': FORMAT, 'run_id': self.run_id, 'provenance': provenance}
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

    def commit(self, pending):
        owner = json.loads((pending / 'owner.json').read_text())
        if owner['run_id'] != self.run_id:
            raise ValueError('Foreign pending checkpoint')
        required = ['state.pt'] + [f'{kind}_{r}.pt' for r in range(owner['world']) for kind in ('rng','optim')]
        files = {name: {'bytes': (pending / name).stat().st_size,
                        'sha256': sha256(pending / name)} for name in required}
        for name,info in files.items():
            st=(pending/name).stat()
            self._verified_files[str(pending/name)] = (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,info['sha256'])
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
        for name in files:
            self._verified_files[str(final/name)] = self._verified_files[str(pending/name)]
        self.verify(final)
        atomic_json(self.root / 'latest.json', {'name': final.name, 'step': owner['step']})
        return final

    def verify(self, path, *, content=True):
        path = Path(path)
        if path.parent != self.root or path.is_symlink() or not path.is_dir():
            raise ValueError('Checkpoint outside owned run')
        for name in ('owner.json', 'manifest.json', 'COMPLETE.json'):
            if (path / name).is_symlink():
                raise ValueError('Symlink metadata')
        manifest = json.loads((path / 'manifest.json').read_text())
        marker = json.loads((path / 'COMPLETE.json').read_text())
        owner = json.loads((path / 'owner.json').read_text())
        if (manifest['format'] != FORMAT or manifest['run_id'] != self.run_id or
                any(manifest[k] != owner[k] for k in ('format', 'run_id', 'step', 'world')) or
                marker['manifest_sha256'] != sha256(path / 'manifest.json') or
                manifest['base_sha256'] != sha256(self.root / 'base.json')):
            raise ValueError('Checkpoint manifest identity/hash mismatch')
        expected = {'state.pt', *(f'{kind}_{r}.pt' for r in range(manifest['world']) for kind in ('rng','optim'))}
        if set(manifest['files']) != expected:
            raise ValueError('Incomplete checkpoint file inventory')
        for name, info in manifest['files'].items():
            file = path / name
            stat = file.stat()
            signature = (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,info['sha256'])
            if file.is_symlink() or stat.st_size != info['bytes']:
                raise ValueError('Checkpoint payload size/symlink mismatch: '+name)
            if content:
                if self._verified_files.get(str(file)) != signature and sha256(file) != info['sha256']:
                    raise ValueError('Checkpoint payload checksum mismatch: ' + name)
                self._verified_files[str(file)] = signature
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
        # Restart must not rehash every permanent 66GB milestone. Cheap metadata
        # discovers candidates; the selected checkpoint is always fully verified.
        for _,path in reversed(self.candidates()):
            try:
                self.verify(path)
                return path
            except (OSError,ValueError,KeyError,TypeError):pass
        return None

    def candidates(self):
        result=[]
        for path in self.root.glob('checkpoint_*'):
            try:result.append((self.verify(path,content=False)['step'],path))
            except (OSError,ValueError,KeyError,TypeError):pass
        return sorted(result,key=lambda row:(row[0],row[1].name))

    def prune(self):
        latest=self.latest()
        if latest is None:return []
        latest_step=self.verify(latest)['step']
        candidates=self.candidates()
        hundred=0
        for step,path in reversed(candidates):
            if step<=latest_step and step%100==0:
                try:self.verify(path)
                except (OSError,ValueError,KeyError,TypeError):continue
                hundred=step;break
        removed = []
        for step, path in candidates:
            if step>latest_step:continue # Invalid later attempts are evidence.
            keep = path == latest or step % 100 == 0 or (step % 25 == 0 and step > hundred)
            if not keep:
                # Narrow ownership and path checks immediately before deletion.
                self.verify(latest)
                try:self.verify(path)
                except (OSError,ValueError,KeyError,TypeError):continue
                shutil.rmtree(path)
                removed.append(path.name)
        fsync_dir(self.root)
        return removed


def save_distributed(store, optim, sampler):
    rank, world = optim.rank, optim.world
    if sampler.cursor != optim.update*GLOBAL_BATCH:
        raise ValueError('Sampler/global step disagreement')
    pending = [str(store.begin(optim.update,world)) if rank == 0 else None]
    if world > 1: dist.broadcast_object_list(pending,src=0)
    path = Path(pending[0])
    store.write(path,f'optim_{rank}.pt',optim.shard_state())
    store.write(path,f'rng_{rank}.pt',local_rng())
    if rank == 0:
        store.write(path,'state.pt',{'step':optim.update,'vft_step':optim.update-optim.config.parent_step,
                    'sampler':sampler.state_dict(),'augmentation':'per-global-ordinal-v1',
                    'registry':{n:{'shape':list(p.shape),'group':optim.groups[n]} for n,p in optim.named.items()}})
    if world > 1: dist.barrier()
    committed = None
    if rank == 0:
        committed = store.commit(path)
        store.prune()
    if world > 1: dist.barrier()
    return committed


def load_distributed(store, optim, sampler):
    selected = [str(store.latest()) if optim.rank == 0 else None]
    if optim.world > 1: dist.broadcast_object_list(selected,src=0)
    if selected[0] == 'None': raise ValueError('No valid SFT checkpoint')
    path = Path(selected[0])
    metadata = [store.verify(path) if optim.rank == 0 else None]
    if optim.world > 1: dist.broadcast_object_list(metadata,src=0)
    meta = metadata[0]
    state = torch.load(path/'state.pt',map_location='cpu',weights_only=False)
    expected = {n:{'shape':list(p.shape),'group':optim.groups[n]} for n,p in optim.named.items()}
    if state['registry'] != expected or state['step'] != meta['step'] or state['vft_step'] != meta['step']-optim.config.parent_step:
        raise ValueError('SFT registry/progress mismatch')
    if state['augmentation'] != 'per-global-ordinal-v1' or state['sampler']['cursor'] != meta['step']*1024:
        raise ValueError('SFT sampler mismatch')
    optim.load_shards(torch.load(path/f'optim_{r}.pt',map_location='cpu',weights_only=False,mmap=True)
                      for r in range(meta['world']))
    if optim.update != meta['step']: raise ValueError('Mixed optimizer/global step')
    sampler.load_state_dict(state['sampler'])
    if optim.world == meta['world']:
        restore_local_rng(torch.load(path/f'rng_{optim.rank}.pt',map_location='cpu',weights_only=False))
        mode = 'same-world-exact-rng'
    else:
        seed = seed_for(sampler.seed,'elastic-restart',optim.update,optim.rank)
        random.seed(seed); np.random.seed(seed%(2**32)); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed(seed)
        mode = 'cross-world-global-ordinal-rng'
    return {'checkpoint':path.name,'step':optim.update,'vft_step':state['vft_step'],
            'old_world':meta['world'],'rng_mode':mode}


@torch.no_grad()
def migrate_parent(parent_path,runtime,optim,sampler,expected_run):
    from s1_elastic import CheckpointStore as ParentStore
    parent_path=Path(parent_path);parent=ParentStore(parent_path.parent)
    if parent.run_id!=expected_run:raise ValueError('Wrong calibrated parent run')
    meta=[parent.verify(parent_path) if optim.rank==0 else None]
    if optim.world>1:dist.broadcast_object_list(meta,src=0)
    if meta[0]['step']!=500:raise ValueError('Require committed parent500')
    state=torch.load(parent_path/'state.pt',map_location='cpu',weights_only=False,mmap=True)
    old=state['optim']
    if old['update']!=500 or old['microstep'] or state['sampler']['cursor']!=512000:raise ValueError('Parent progress differs')
    params=dict(runtime.adapter.named_parameters())
    expected={name for name in params if name=='projection.weight' or name=='projection.bias' or '.vlm_' in name or name.endswith('.theta')}
    if set(old['master'])!=expected:raise ValueError('Parent bridge inventory differs')
    for name,value in old['master'].items():
        if value.shape!=params[name].shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():raise ValueError('Invalid parent bridge')
        params[name].copy_(value)
    if any(p.requires_grad for p in runtime.adapter.parameters()):raise ValueError('Parent bridge must be frozen')
    if optim.optimizer.state:raise ValueError('VLM optimizer must start fresh')
    sampler.load_state_dict(state['sampler']);optim.update=500
    seed=seed_for(sampler.seed,'full-vlm-stage',500,optim.rank)
    random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed(seed)
    return {'run_id':parent.run_id,'checkpoint':parent_path.name,'step':500,'global_cursor':sampler.cursor,
            'base_sha256':meta[0]['base_sha256'],'manifest_sha256':sha256(parent_path/'manifest.json'),
            'bridge':'frozen checkpoint500','vlm_adam':'fresh','stage_scheduler':'fresh warmup'}


def save_bridge(root,runtime,parent_receipt):
    path=Path(root)/'bridge_parent500.pt'
    if not path.exists():
        state={n:p.detach().cpu() for n,p in runtime.adapter.named_parameters()
               if n.startswith('projection.') or '.vlm_' in n or n.endswith('.theta')}
        pending=path.with_name('.bridge_parent500.pending')
        with pending.open('xb') as f:
            torch.save({'format':'frozen_bridge_parent500_v1','state':state,'parent':parent_receipt,'lora_bound':1.},f)
            f.flush();os.fsync(f.fileno())
        os.rename(pending,path);fsync_dir(path.parent)
    return sha256(path)
