"""Stateful, distributed, replacement sampling with exact expected tier budgets."""
import hashlib
import json
import math
from pathlib import Path
import torch
from torch.utils.data import Sampler


def frame_weights(dataset, manifest):
    tasks = manifest['tasks']
    if [Path(p).name for p in dataset.repo_ids] != [t['task'] for t in tasks]:
        raise ValueError('Hard manifest/task ordering mismatch')
    weights = torch.zeros(len(dataset), dtype=torch.float64)
    for child, offset, task in zip(dataset._datasets, dataset.dataset_start_index, tasks):
        if child.dataset.num_frames != task['frames'] or child.dataset.num_episodes != 50:
            raise ValueError('Clean episode/frame count changed: '+task['task'])
        cursor = 0
        for e in task['episodes']:
            if e['from'] != cursor or e['to']-e['from'] != e['length'] or e['length'] <= 0:
                raise ValueError('Invalid episode bounds')
            cursor=e['to']
            weights[offset+e['from']:offset+e['to']] = task['probability']*e['conditional_probability']/e['length']
        if cursor != task['frames']: raise ValueError('Missing episode frames')
    if not torch.isfinite(weights).all() or not (weights>0).all() or abs(weights.sum().item()-1)>1e-9:
        raise ValueError('Invalid sampling weights')
    return weights


class HardTaskSampler(Sampler):
    """One global multinomial stream per epoch, strided across ranks.

    Global draws are with replacement. Rank overlap is therefore intentional.
    Checkpoint state records consumed position, epoch, geometry and manifest hash.
    StatefulDataLoader accounts for worker prefetch when capturing this state.
    """
    def __init__(self, dataset, num_replicas, rank, shuffle=True, seed=0, drop_last=False):
        if not 0 <= rank < num_replicas: raise ValueError('Invalid rank')
        path = Path(dataset.hard_sampling_manifest)
        self.fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        self.weights = frame_weights(dataset, json.loads(path.read_text()))
        self.num_replicas, self.rank, self.seed = num_replicas, rank, seed
        self.num_samples = math.ceil(len(dataset)/num_replicas)
        self.epoch, self.yielded, self.pending = 0, 0, None

    def __len__(self): return self.num_samples

    def __iter__(self):
        self.yielded = 0 if self.pending is None else self.pending
        self.pending = None
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        draws = torch.multinomial(self.weights, self.num_samples*self.num_replicas, replacement=True, generator=generator)
        for i in range(self.yielded,self.num_samples):
            self.yielded = i+1
            yield int(draws[i*self.num_replicas+self.rank])

    def set_epoch(self, epoch): self.epoch = int(epoch)

    def state_dict(self):
        return dict(yielded=self.yielded,epoch=self.epoch,seed=self.seed,rank=self.rank,
                    replicas=self.num_replicas,samples=self.num_samples,fingerprint=self.fingerprint)

    def load_state_dict(self, state):
        expected = dict(seed=self.seed,rank=self.rank,replicas=self.num_replicas,samples=self.num_samples,fingerprint=self.fingerprint)
        if any(state.get(k)!=v for k,v in expected.items()): raise ValueError('Hard sampler resume identity mismatch')
        if not 0 <= state['yielded'] <= self.num_samples: raise ValueError('Invalid sampler position')
        self.pending, self.epoch = state['yielded'], state['epoch']
