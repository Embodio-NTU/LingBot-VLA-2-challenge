"""Task marginals are fixed before conditional ambiguity sampling."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DistributedSampler

from History.sampling import TaskWeightedSampler

SELECTED_TASKS = ('click_alarmclock', 'click_bell', 'lift_pot', 'move_can_pot',
                  'press_stapler', 'stamp_seal')


def ambiguity_multiplier(probabilities, fractions, cap=.3, requested=2.):
    probabilities = np.asarray(probabilities, dtype=float)
    fractions = np.asarray(fractions, dtype=float)
    def share(multiplier):
        denominator = 1 - fractions + multiplier * fractions
        return float(np.dot(probabilities, np.divide(multiplier * fractions, denominator,
                           out=np.ones_like(fractions), where=denominator > 0)))
    if share(0) > cap:
        raise ValueError('Ambiguity cap conflicts with fixed task marginals')
    if share(requested) <= cap:
        return requested
    lower, upper = 0., requested
    for _ in range(60):
        middle = (lower + upper) / 2
        if share(middle) <= cap:
            lower = middle
        else:
            upper = middle
    return lower


class HierarchicalSampler(TaskWeightedSampler):
    def __init__(self, dataset, *, weights_path, allow_legacy_resume=False, **kwargs):
        DistributedSampler.__init__(self, dataset, **kwargs)
        manifest = json.loads(Path(weights_path).read_text())
        if manifest['policy'] != 'task_tier_then_conditional_frame':
            raise ValueError('Wrong paired10500 sampling manifest')
        entries = {row['task']: row for row in manifest['tasks']}
        tasks = [Path(path).name for path in dataset.original.repo_ids]
        sizes = [len(part) for part in dataset.original._datasets]
        if set(entries) != set(tasks) or len(tasks) != 50:
            raise ValueError('Paired10500 requires all 50 clean tasks')
        self.marked, self.unmarked, hashes = [], [], []
        self.flags = []
        for task, size in zip(tasks, sizes):
            path = dataset.sidecars / f'{task}.ambiguity.npy'
            marks = np.load(path, mmap_mode='r')
            if marks.shape != (size, 4):
                raise ValueError(f'Ambiguity sidecar shape mismatch: {task}')
            flags = np.array(marks, dtype=bool).any(axis=1) if task in SELECTED_TASKS else np.zeros(size, bool)
            self.flags.append(torch.from_numpy(flags))
            self.marked.append(torch.from_numpy(np.flatnonzero(flags)))
            self.unmarked.append(torch.from_numpy(np.flatnonzero(~flags)))
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        probabilities = np.array([entries[task]['weight'] for task in tasks])
        probabilities /= probabilities.sum()
        fractions = np.array([len(marked) / size for marked, size in zip(self.marked, sizes)])
        self.multiplier = ambiguity_multiplier(probabilities, fractions)
        self.mark_probability = self.multiplier * fractions / (1 - fractions + self.multiplier * fractions)
        self.contract = dict(version=3, policy=manifest['policy'], tasks=tasks, sizes=sizes,
            weights=[entries[task]['weight'] for task in tasks], probabilities=probabilities.tolist(),
            seed=self.seed, selected_tasks=list(SELECTED_TASKS), ambiguity_sha256=hashes,
            marked_fractions=fractions.tolist(), marked_multiplier=self.multiplier,
            cap=.3, cap_scope='selected_task_ambiguity',
            manifest_sha256=hashlib.sha256(Path(weights_path).read_bytes()).hexdigest())
        self.contract['sha256'] = hashlib.sha256(json.dumps(self.contract, sort_keys=True).encode()).hexdigest()
        self.yielded = 0
        self.next_yielded = None
        self.allow_legacy_resume = False

    def indices(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        tasks = torch.multinomial(torch.tensor(self.contract['weights'], dtype=torch.float64),
                                  self.total_size, replacement=True, generator=generator)
        counts = torch.bincount(tasks, minlength=len(self.marked))
        shares = counts.numpy() / self.total_size
        multiplier = ambiguity_multiplier(shares, self.contract['marked_fractions'])
        fractions = np.array(self.contract['marked_fractions'])
        probabilities = multiplier * fractions / (1 - fractions + multiplier * fractions)
        indices = torch.empty(self.total_size, dtype=torch.long)
        marked_counts = []
        start = 0
        for task_index, size in enumerate(self.contract['sizes']):
            positions = (tasks == task_index).nonzero().flatten()
            count = len(positions)
            mark_count = int(count * probabilities[task_index])
            marked_counts.append(mark_count)
            positions = positions[torch.randperm(count, generator=generator)]
            for selected, pool in ((positions[:mark_count], self.marked[task_index]),
                                   (positions[mark_count:], self.unmarked[task_index])):
                if len(selected):
                    indices[selected] = start + pool[torch.randint(len(pool), (len(selected),), generator=generator)]
            start += size
        if sum(marked_counts) > int(self.total_size * .3):
            raise RuntimeError('Actual epoch ambiguity cap exceeded')
        if self.rank == 0:
            report = dict(epoch=self.epoch, samples=self.total_size, multiplier=multiplier,
                ambiguity_samples=sum(marked_counts), tasks=[dict(task=task, count=int(count),
                    actual_share=float(count / self.total_size), planned_share=probability,
                    uniform_task_share=.02, uniform_frame_share=size / sum(self.contract['sizes']),
                    ambiguity_count=marked) for task, count, probability, size, marked in zip(
                    self.contract['tasks'], counts, self.contract['probabilities'],
                    self.contract['sizes'], marked_counts)])
            print('PAIRED_SAMPLING_REPORT ' + json.dumps(report), flush=True)
        return indices, tasks
