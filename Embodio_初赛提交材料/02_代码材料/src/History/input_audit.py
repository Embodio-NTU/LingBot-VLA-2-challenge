"""Read-only batch geometry evidence; failures must never interrupt training."""
import json
from pathlib import Path

import torch


def describe_batch(batch, merge_size=2):
    shapes = {key: list(value.shape) for key, value in batch.items() if isinstance(value, torch.Tensor)}
    grid = batch['image_grid_thw'].detach().cpu().reshape(-1, 3)
    sizes = grid.prod(-1) // merge_size ** 2
    images = batch['images']
    return dict(
        shapes=shapes,
        pixel_values_field='images',
        pixel_values_shape=list(images.shape),
        flattened_pixel_values_shape=list(images.flatten(0, 1).shape),
        image_grid_thw=grid.tolist(),
        spatial_merge_size=merge_size,
        expected_visual_features=int(sizes.sum()),
        expected_image_placeholder_tokens=int(sizes.sum()),
        placeholder_origin='FlowMatchingV2.embed_prefix, excluding vision boundary tokens',
        current_teacher_images='pil_images' in batch,
        future_teacher_images='future_pil_images' in batch,
        future_images_in_policy_prefix=False,
    )


def record_training_batch(batch, output, rank, step):
    try:
        evidence = dict(step=step, rank=rank, **describe_batch(batch))
        with (Path(output) / f'input_audit_rank{rank}.json').open('x') as stream:
            json.dump(evidence, stream, indent=2)
    except Exception as error:
        print(f'INPUT_AUDIT_ERROR rank={rank} step={step}: {error!r}', flush=True)
