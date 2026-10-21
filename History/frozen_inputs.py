"""Persist complete training-collated batches and isolate visual grid caches."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import MethodType

import torch

from History.input_audit import describe_batch
from History.probes import isolated_rng
from History.state_audit import fingerprint


VISUAL_CACHE_FIELDS = ('pos_embeds', 'position_embeddings', 'cu_seqlens',
                       'visual_split_sizes', 'visual_max_seqlen')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


def move_batch(values, device):
    if isinstance(values, torch.Tensor):
        return values.to(device)
    if isinstance(values, dict):
        return {key: move_batch(value, device) for key, value in values.items()}
    if isinstance(values, list):
        return [move_batch(value, device) for value in values]
    if isinstance(values, tuple):
        return tuple(move_batch(value, device) for value in values)
    return values


def freeze_batches(manifest_path, dataset, collator, output, teacher_targets=None, world=8, provenance=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    index = dict(version=1, manifest_sha256=file_sha256(manifest_path), manifest=manifest,
                 logical_ranks=world, provenance=provenance, batches=[])
    for rank in range(world):
        for cohort in ('uniform', 'ambiguous'):
            if len(manifest[cohort]) % world:
                raise ValueError('Frozen cohort must divide logical rank count')
            records = manifest[cohort][rank::world]
            with isolated_rng(190042 + rank):
                batch = collator([dataset[record['index']] for record in records])
                donor = collator([dataset[record['donor_index']] for record in records]) if cohort == 'ambiguous' else None
            generator = torch.Generator().manual_seed(219042 + rank + (1000 if cohort == 'ambiguous' else 0))
            batch['noise'] = torch.randn(batch['actions'].shape, generator=generator)
            batch['time'] = torch.rand(len(records), generator=generator) * .9 + .05
            targets = teacher_targets(batch) if teacher_targets else {}
            payload = move_batch(dict(batch=batch, donor=donor, targets=targets, samples=records), 'cpu')
            name = f'{cohort}_rank{rank}.pt'
            with (output / name).open('xb') as stream:
                torch.save(payload, stream)
            entry = dict(file=name, rank=rank, cohort=cohort, sha256=file_sha256(output / name),
                         payload_sha256=fingerprint(payload), noise_sha256=fingerprint(batch['noise']),
                         time_sha256=fingerprint(batch['time']), audit=describe_batch(batch),
                         target_shapes={key: list(value.shape) for key, value in targets.items() if isinstance(value, torch.Tensor)})
            index['batches'].append(entry)
            print(f'FROZEN_INPUT_READY {cohort} rank={rank} sha256={entry["sha256"]}', flush=True)
    with (output / 'READY.json').open('x') as stream:
        json.dump(index, stream, indent=2)
    return index


def load_frozen_batch(root, entry):
    path = Path(root) / entry['file']
    if file_sha256(path) != entry['sha256']:
        raise ValueError('Frozen input file checksum mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if fingerprint(payload) != entry['payload_sha256']:
        raise ValueError('Frozen input content checksum mismatch')
    return payload


@contextmanager
def isolated_visual_cache(model):
    snapshots = []
    for module in model.modules():
        if callable(getattr(module, 'get_image_features', None)) and all(hasattr(module, name) for name in VISUAL_CACHE_FIELDS):
            snapshots.append((module, {name: getattr(module, name) for name in VISUAL_CACHE_FIELDS}))
            for name in VISUAL_CACHE_FIELDS:
                setattr(module, name, None)
    if not snapshots:
        raise ValueError('Expected Qwen visual grid cache owner')
    try:
        yield
    finally:
        for module, values in snapshots:
            for name, value in values.items():
                setattr(module, name, value)


@contextmanager
def capture_visual_counts(model):
    owner = model.model.qwenvl_with_expert
    original_image = owner.get_image_features
    original_positions = owner.build_prefix_position_ids
    evidence = {}

    def image_features(instance, pixel_values, image_grid_thw):
        result = original_image(pixel_values, image_grid_thw)
        evidence.update(pixel_values_shape=list(pixel_values.shape), image_grid_thw_shape=list(image_grid_thw.shape),
                        actual_visual_features=result[0].shape[0] * result[0].shape[1])
        return result

    def positions(instance, input_ids, *args, **kwargs):
        evidence['actual_image_placeholder_tokens'] = int((input_ids == instance.qwenvl.config.image_token_id).sum())
        return original_positions(input_ids, *args, **kwargs)

    owner.get_image_features = MethodType(image_features, owner)
    owner.build_prefix_position_ids = MethodType(positions, owner)
    try:
        yield evidence
    finally:
        owner.get_image_features = original_image
        owner.build_prefix_position_ids = original_positions
