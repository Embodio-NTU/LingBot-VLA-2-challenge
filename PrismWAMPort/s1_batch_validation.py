"""Fail closed on semantic mismatches in the bounded batching diagnostic."""
import math


def validate_batch_correctness(result):
    for key in ('timesteps_exact', 'masks_exact',
                'all_adapter_gradients_finite', 'frozen_gradients_absent'):
        if result.get(key) is not True:
            raise ValueError(f'Batch correctness failed: {key}')
    differences = result.get('target_max_abs_difference', [])
    if len(differences) != 2 or any(value != 0 for value in differences):
        raise ValueError('Depth/action targets must exactly match per-example references')
    expected = result['mean_single_loss']
    actual = result['batched_loss']
    # BF16 kernels can differ across batch shapes. This is a numerical smoke
    # bound, not a model-quality or training-convergence acceptance criterion.
    if not (math.isfinite(expected) and math.isfinite(actual)):
        raise ValueError('Nonfinite reference or batched loss')
    tolerance = 0.0 if result['batch'] == 1 else max(1e-6, abs(expected) * .01)
    if abs(actual - expected) > tolerance:
        raise ValueError('Batched loss differs from the mean single-example loss')
