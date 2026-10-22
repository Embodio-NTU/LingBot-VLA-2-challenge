import copy
import unittest

from s1_batch_validation import validate_batch_correctness


class BatchValidationTests(unittest.TestCase):
    def setUp(self):
        self.result = dict(batch=2, timesteps_exact=True, masks_exact=True,
            all_adapter_gradients_finite=True, frozen_gradients_absent=True,
            target_max_abs_difference=[0.0, 0.0],
            mean_single_loss=.4, batched_loss=.4002)

    def test_accepts_small_bfloat16_loss_difference(self):
        validate_batch_correctness(self.result)

    def test_rejects_changed_or_nonfinite_targets(self):
        for branch in (0, 1):
            for value in (1e-8, float('nan'), float('inf')):
                result = copy.deepcopy(self.result)
                result['target_max_abs_difference'][branch] = value
                with self.assertRaises(ValueError):
                    validate_batch_correctness(result)

    def test_rejects_missing_or_failed_semantics(self):
        for key in ('timesteps_exact', 'masks_exact',
                    'all_adapter_gradients_finite', 'frozen_gradients_absent'):
            result = dict(self.result, **{key: False})
            with self.assertRaises(ValueError):
                validate_batch_correctness(result)
            del result[key]
            with self.assertRaises(ValueError):
                validate_batch_correctness(result)

    def test_rejects_large_or_nonfinite_loss_difference(self):
        for value in (.5, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                validate_batch_correctness(dict(self.result, batched_loss=value))

    def test_single_example_requires_exact_loss(self):
        with self.assertRaises(ValueError):
            validate_batch_correctness(dict(self.result, batch=1))
        validate_batch_correctness(dict(self.result, batch=1, batched_loss=.4))


if __name__ == '__main__':
    unittest.main()
