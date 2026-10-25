"""Reproducible task-weighted sampling with the original distributed cursor."""
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DistributedSampler


def sampling_contract(dataset, path, seed):
    config = json.loads(Path(path).read_text())
    if config.get('policy') != 'task_uniform_then_frame_uniform' or config.get('version') != 1:
        raise ValueError('Unknown task sampling policy')
    original = dataset.original
    tasks = [Path(task).name for task in original.repo_ids]
    sizes = [len(part) for part in original._datasets]
    if len(set(tasks)) != len(tasks) or any(size <= 0 for size in sizes) or sum(sizes) != len(dataset):
        raise ValueError('Task sampling needs unique, nonempty task datasets')
    if set(config['weights']) - set(tasks):
        raise ValueError('Task weight names do not match clean data')
    weights = [float(config['weights'].get(task, config['default_weight'])) for task in tasks]
    if not torch.isfinite(torch.tensor(weights)).all() or min(weights) <= 0:
        raise ValueError('Sampling weights must be finite and positive')
    value = dict(version=1, policy=config['policy'], tasks=tasks, sizes=sizes, weights=weights, seed=seed)
    value['sha256'] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return value


class TaskWeightedSampler(DistributedSampler):
    def __init__(self, dataset, *, weights_path, allow_legacy_resume=False, **kwargs):
        super().__init__(dataset, **kwargs)
        if not self.shuffle:
            raise ValueError('Task-weighted training requires shuffle')
        self.contract = sampling_contract(dataset, weights_path, self.seed)
        self.allow_legacy_resume = allow_legacy_resume
        self.yielded = 0
        self.next_yielded = None

    def indices(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        weights = torch.tensor(self.contract['weights'], dtype=torch.float64)
        tasks = torch.multinomial(weights, self.total_size, replacement=True, generator=generator)
        sizes = torch.tensor(self.contract['sizes'], dtype=torch.long)
        starts = torch.cat((torch.zeros(1, dtype=torch.long), sizes.cumsum(0)[:-1]))
        within = (torch.rand(self.total_size, generator=generator, dtype=torch.float64) * sizes[tasks]).long()
        return starts[tasks] + within, tasks

    def __iter__(self):
        self.yielded = 0 if self.next_yielded is None else self.next_yielded
        self.next_yielded = None
        indices, tasks = self.indices()
        if self.rank == 0:
            print('TASK_SAMPLING_EPOCH '+json.dumps(dict(epoch=self.epoch, cursor=self.yielded,
                  contract=self.contract, indices_sha256=hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
                  counts=torch.bincount(tasks, minlength=len(self.contract['tasks'])).tolist())), flush=True)
        local = indices[self.rank:self.total_size:self.num_replicas].tolist()
        for index in local[self.yielded:]:
            self.yielded += 1
            yield index

    def state_dict(self):
        return dict(yielded=self.yielded, epoch=self.epoch, task_sampling=self.contract)

    def load_state_dict(self, state):
        if state.get('task_sampling') != self.contract:
            if not (self.allow_legacy_resume and set(state) == {'yielded'}):
                raise ValueError('Task sampling resume contract mismatch')
            print('TASK_SAMPLING_BOOTSTRAP: preserve original8k cursor; apply new task weights', flush=True)
        if 'epoch' in state and state['epoch'] != self.epoch:
            raise ValueError('Task sampling resume epoch mismatch')
        if not isinstance(state.get('yielded'), int) or not 0 <= state['yielded'] <= self.num_samples:
            raise ValueError('Invalid task sampler cursor')
        self.next_yielded = state['yielded']


class AmbiguityWeightedSampler(TaskWeightedSampler):
    def __init__(self,dataset,*,weights_path,allow_legacy_resume=False,**kwargs):
        import numpy as np
        DistributedSampler.__init__(self,dataset,**kwargs)
        config=json.loads(Path(weights_path).read_text())
        if config.get('version')!=2 or config.get('policy')!='ambiguity_frame_weighted':
            raise ValueError('Unknown ambiguity sampling contract')
        tasks=[Path(path).name for path in dataset.original.repo_ids]
        sizes=[len(part) for part in dataset.original._datasets]
        entries={entry['task']:entry for entry in config['tasks']}
        weights=[];hashes=[]
        for task,size in zip(tasks,sizes):
            path=Path(config['sidecars'])/f'{task}.weight.npy'
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            values=np.load(path)
            if values.shape!=(size,) or digest!=entries[task]['weight_sha256'] or not np.isin(values,[1.,2.5]).all():
                raise ValueError('Ambiguity weights/clean frames/hash mismatch')
            weights.append(torch.from_numpy(values.copy()).double());hashes.append(digest)
        self.weights=torch.cat(weights)
        if len(self.weights)!=len(dataset):raise ValueError('Ambiguity dataset length mismatch')
        value=dict(version=2,policy=config['policy'],tasks=tasks,sizes=sizes,seed=self.seed,
            frame_weight_sha256=hashes,manifest_sha256=config['manifest_sha256'])
        value['sha256']=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
        self.contract=value
        self.allow_legacy_resume=allow_legacy_resume
        self.yielded=0;self.next_yielded=None

    def indices(self):
        generator=torch.Generator().manual_seed(self.seed+self.epoch)
        indices=torch.multinomial(self.weights,self.total_size,replacement=True,generator=generator)
        boundaries=torch.tensor(self.contract['sizes']).cumsum(0)
        tasks=torch.searchsorted(boundaries,indices,right=True)
        return indices,tasks


def build_task_weighted_dataloader(*, weights_path, allow_legacy_resume, **kwargs):
    from lingbotvla.data.data_loader import DistributedDataloader
    from lingbotvla.data.data_collator import CollatePipeline, MakeMicroBatchCollator
    from lingbotvla.distributed.parallel_state import get_parallel_state
    parallel = get_parallel_state()
    if hasattr(kwargs['dataset'], 'configure_augmentation_clock'):
        kwargs['dataset'].configure_augmentation_clock(kwargs['seed'])
    if kwargs['rmpad'] or kwargs['rmpad_with_pos_ids'] or parallel.sp_enabled:
        raise ValueError('Task weighting currently supports fixed VLA microbatches only')
    collator = CollatePipeline(kwargs['collate_fn'])
    collator = MakeMicroBatchCollator(
        num_micro_batch=kwargs['global_batch_size']//(kwargs['micro_batch_size']*parallel.dp_size),
        internal_data_collator=collator)
    policy=json.loads(Path(weights_path).read_text())['policy']
    if policy == 'task_tier_then_conditional_frame':
        from History.paired10500.sampling import HierarchicalSampler
        sampler_class = HierarchicalSampler
    else:
        sampler_class=AmbiguityWeightedSampler if policy=='ambiguity_frame_weighted' else TaskWeightedSampler
    sampler = sampler_class(kwargs['dataset'], weights_path=weights_path,
        allow_legacy_resume=allow_legacy_resume, num_replicas=parallel.dp_size,
        rank=parallel.dp_rank, shuffle=True, seed=kwargs['seed'])
    return DistributedDataloader(kwargs['dataset'], sampler=sampler, collate_fn=collator,
        batch_size=kwargs['dataloader_batch_size'], **{key:kwargs[key] for key in
        ('num_workers','drop_last','pin_memory','prefetch_factor')})
