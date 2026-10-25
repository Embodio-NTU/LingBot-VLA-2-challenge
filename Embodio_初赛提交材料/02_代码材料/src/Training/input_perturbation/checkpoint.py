"""Strict DCP transition: retain old training state and add only new vectors.

This explicit, one-time migration never enables DCP partial loading. Existing
model/optimizer keys must all be present; new vectors and moments start at zero.
Subsequent restarts use the normal strict checkpointer.
"""
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.stateful import Stateful


class LegacyModelState(Stateful):
    def __init__(self, delegate, new_names):
        self.delegate, self.new_names = delegate, set(new_names)

    def state_dict(self):
        state = self.delegate.state_dict()
        return {'model': {k: v for k, v in state['model'].items() if k not in self.new_names}}

    def load_state_dict(self, state):
        complete = self.delegate.state_dict()
        for name in self.new_names:
            complete['model'][name].zero_()
        complete['model'].update(state['model'])
        self.delegate.load_state_dict(complete)


class LegacyOptimizerState(Stateful):
    def __init__(self, delegate, new_names):
        self.delegate, self.new_names = delegate, set(new_names)

    def state_dict(self):
        state = self.delegate.state_dict()['optim']
        if not {'state', 'param_groups'} <= state.keys():
            raise ValueError('Expected unflattened optimizer state for legacy migration')
        self.new_state = {k: v for k, v in state['state'].items() if k in self.new_names}
        # Some PyTorch versions initialize optimizer state via a dummy step at
        # lr=0, leaving step=1. New vectors must begin at step=0 with zero moments.
        for values in self.new_state.values():
            for key, value in values.items():
                if torch.is_tensor(value):
                    value.zero_()
                elif isinstance(value, (int, float)):
                    values[key] = type(value)(0)
                else:
                    raise ValueError(f'Unsupported new optimizer state entry: {key}')
        self.groups = deepcopy(state['param_groups'])
        old_groups = deepcopy(self.groups)
        for group in old_groups:
            group['params'] = [n for n in group['params'] if n not in self.new_names]
            if not group['params']:
                raise ValueError('Legacy migration cannot introduce a new optimizer group')
        self.old_groups = deepcopy(old_groups)
        return {'optim': {'state': {k: v for k, v in state['state'].items() if k not in self.new_names},
                          'param_groups': old_groups}}

    def load_state_dict(self, state):
        optim = state['optim']
        if len(optim['param_groups']) != len(self.groups):
            raise ValueError('Legacy optimizer group count changed')
        for loaded, old, current in zip(optim['param_groups'], self.old_groups, self.groups):
            if loaded['params'] != old['params']:
                raise ValueError('Legacy optimizer parameter ordering changed')
            loaded['params'] = current['params']
        # Restore the explicitly zeroed moments and step for only the new vectors.
        optim['state'].update(self.new_state)
        self.delegate.load_state_dict(state)


def load_legacy_checkpoint(path, state):
    from .checkpointer import ModelState, OptimizerState
    from ..models.vla.lingbot_vla.input_perturbation import parameter_names

    if state.get('ema') is not None:
        raise ValueError('Legacy input perturbation migration does not support EMA')
    path = Path(path)
    model_state = ModelState(state['model'])
    # DCP canonical FQNs omit the torch.compile wrapper.
    names = {n.replace('_orig_mod.', '') for n in parameter_names(state['model'])}
    current = model_state.state_dict()['model']
    if not names or not names <= current.keys():
        raise ValueError('No new input perturbation parameters found')
    reader = FileSystemReader(path / 'model')
    stored = set(reader.read_metadata().state_dict_metadata)
    expected = {f'state.model.{n}' for n in current if n not in names}
    if stored != expected:
        raise ValueError('Legacy model keys differ beyond the new input perturbation vectors; '
                         'use normal strict resume for checkpoints that already contain them')
    dcp.load({'state': LegacyModelState(model_state, names)}, storage_reader=reader)
    dcp.load({'state': LegacyOptimizerState(OptimizerState(state['model'], state['optimizer']), names)},
             storage_reader=FileSystemReader(path / 'optimizer'))
    # Same trusted-local extra_state format as the standard checkpointer.
    rank = dist.get_rank() if dist.is_initialized() else 0
    state['extra_state'] = torch.load(path / 'extra_state' / f'extra_state_rank_{rank}.pt', weights_only=False)
    return state
