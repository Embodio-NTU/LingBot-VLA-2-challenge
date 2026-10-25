"""Shared full-prefix gripper clocks, including training time warp and pauses."""
import math

import torch

GRIPPER_INDICES = (6, 13)
GLOBAL_DIM = 4


def switch_features(commands, valid=None):
    """Chronological [B,T,2] -> left age/seen, right age/seen.

    A valid interval must be contiguous. Equality to 0.5 means open. Age zero
    identifies the first recorded command in the new state, not the next step.
    """
    if commands.ndim != 3 or commands.shape[-1] != 2 or not torch.isfinite(commands).all():
        raise ValueError('Expected finite full-prefix gripper commands [B,T,2]')
    if valid is None:
        valid = torch.ones(commands.shape[:2], device=commands.device, dtype=torch.bool)
    if valid.shape != commands.shape[:2] or valid.dtype != torch.bool or not valid.any(-1).all():
        raise ValueError('Gripper clock needs a nonempty valid prefix')
    indices = torch.arange(commands.shape[1], device=commands.device)[None].expand(len(commands), -1)
    first = indices.masked_fill(~valid, commands.shape[1]).min(-1).values
    last = indices.masked_fill(~valid, -1).max(-1).values
    if not torch.equal(valid.sum(-1), last-first+1):
        raise ValueError('Gripper clocks cannot skip executed commands')
    state = commands >= .5
    switched = (state[:, 1:] != state[:, :-1]) & (valid[:, 1:] & valid[:, :-1])[..., None]
    transitions = torch.zeros_like(state)
    transitions[:, 1:] = switched
    latest = indices[..., None].expand_as(state).masked_fill(~transitions, -1).max(1).values
    seen = latest >= 0
    elapsed = last[:, None] - torch.where(seen, latest, first[:, None])
    return torch.stack((elapsed.clamp_max(200).float()/200, seen.float()), -1).flatten(1)


def sample_grippers(sequence, steps, source_offsets):
    if sequence.ndim != 3 or sequence.shape[-1] != 2 or steps.shape != (len(sequence),):
        raise ValueError('Invalid full gripper sequence')
    source = steps[:, None] - source_offsets
    valid = source >= 0
    source = source.clamp_min(0)
    lower = source.floor().long()
    upper = source.ceil().long()
    if (upper > steps[:, None]).any() or (upper >= sequence.shape[1]).any():
        raise ValueError('Gripper interpolation cannot read future commands')
    batch = torch.arange(len(sequence), device=sequence.device)[:, None]
    fraction = (source-lower)[..., None]
    values = sequence[batch, lower]*(1-fraction) + sequence[batch, upper]*fraction
    return values.masked_fill(~valid[..., None], 0), valid


def augmented_switch_features(sequence, steps, speed, pause_ranges=None):
    """Rebuild every simulated execution step; sparse frame jitter/drop is separate.

    The current command remains at source t. Simulated lag u maps to source
    t-speed*u. Only the contiguous virtual episode prefix at nonnegative source
    indices exists; its length is floor(t/speed)+1. Pauses use source-lag bounds.
    """
    if speed.shape != steps.shape or (speed < .7).any() or (speed > 1.4).any():
        raise ValueError('Unregistered temporal scale')
    length = math.ceil((sequence.shape[1]-1)/.7)+1
    lags = torch.arange(length, device=sequence.device, dtype=torch.float32)[None]*speed[:, None]
    values, valid = sample_grippers(sequence, steps, lags)
    if pause_ranges is not None:
        if pause_ranges.shape != (len(sequence), 2):
            raise ValueError('Expected per-sample recent/old pause bounds')
        recent, old = pause_ranges.unbind(-1)
        selected = (recent >= 0)[:, None] & (lags >= recent[:, None]) & (lags <= old[:, None]) & valid
        origin, _ = sample_grippers(sequence, steps, old.clamp_min(0)[:, None])
        values = torch.where(selected[..., None], origin.expand_as(values), values)
    return switch_features(values.flip(1), valid.flip(1))


def validate_global(features, expected_step=None):
    values = torch.as_tensor(features, dtype=torch.float32)
    if values.shape[-1:] != (GLOBAL_DIM,) or not torch.isfinite(values).all():
        raise ValueError('Missing/invalid full-prefix gripper clock')
    age, seen = values[..., ::2], values[..., 1::2]
    if ((age < 0) | (age > 1)).any() or not ((seen == 0) | (seen == 1)).all():
        raise ValueError('Invalid gripper age or switch flag')
    if expected_step is not None:
        expected = min(expected_step, 200)/200
        if (age > expected+1e-7).any() or ((age-expected).abs()[seen == 0] > 1e-7).any():
            raise ValueError('Gripper clock is inconsistent with episode age')
    return values
