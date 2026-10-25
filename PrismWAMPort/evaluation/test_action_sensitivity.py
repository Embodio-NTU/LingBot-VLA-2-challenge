"""CPU tests for sensitivity reporting; synthetic arrays are not policy results."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from summarize_action_sensitivity import CONDITIONS, rms, summarize


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.a = np.zeros((32, 14), dtype=np.float32)
        self.columns = list(range(6)) + list(range(7, 13))

    def save(self, name, action, seed=1000000):
        path = self.root / name
        np.save(path, action, allow_pickle=False)
        return dict(path=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seed=seed)

    def manifest(self):
        base = self.save('base.npy', self.a)
        repeat = self.save('repeat.npy', self.a + .01, 1000001)
        probe = self.save('probe.npy', self.a + .02)
        probe2 = self.save('probe2.npy', self.a + .03, 1000001)
        fixtures = [dict(id=str(i), input_sha256=f'{i:064x}',
                         baseline=[base, repeat], payload_seam_bitwise_equal=True,
                         conditions={k: [base, repeat] if k == 'payload_all286' else [probe, probe2] for k in CONDITIONS})
                    for i in range(20)]
        return dict(schema='action_sensitivity_measurements_v1', expert_attempts=0,
                    policy_episodes=0, infrastructure_errors=[], policy_errors=[],
                    identity=dict(checkpoint_weights_sha256='b' * 64, frozen_base_manifest_sha256='c' * 64, eval_code_commit='d' * 40),
                    fixtures=fixtures, protocol=dict(
                        units='rad', action_columns=self.columns, action_shape=[32, 14],
                        action_units=['rad'] * 6 + ['gripper'] + ['rad'] * 6 + ['gripper'],
                        comparison='comparable_not_identical', aggregation='mean_fixture_rms',
                        trial_seeds=[1000000, 1000001], count_threshold='per_fixture_jitter',
                        jitter_method='two_seed_action_rms', jitter_definition='two seed difference',
                        fixture_provenance='synthetic unit test', mask_handling='unchanged',
                        noise_seed_handling='same seed', denormalization='already radians',
                        perturbation_definitions={k: 'test only' for k in CONDITIONS}))

    def test_radians_exclude_gripper_columns(self):
        b = self.a.copy()
        b[:, [6, 13]] = 100
        self.assertEqual(rms(self.a, b, self.columns), 0)
        b[:, self.columns] = .25
        self.assertEqual(rms(self.a, b, self.columns), .25)

    def test_complete_table_and_per_fixture_ratios(self):
        result = summarize(self.manifest(), self.root)
        self.assertEqual(len(result['per_fixture']), 220)
        self.assertEqual(result['summary'][0]['at_least_1x_count'], 0)
        self.assertEqual(result['summary'][1]['at_least_1x_count'], 20)
        self.assertAlmostEqual(result['summary'][1]['xjitter_ratio_of_aggregates'], 2)

    def test_convex_conditions_keep_aggregate_denominator(self):
        report = self.manifest()
        report['protocol']['topology'] = 'convex_replace_v2'
        old, new = 'vlm_off(theta=0)', 'vlm_off(gain=0,gates=0)'
        definitions = report['protocol']['perturbation_definitions']
        definitions[new] = definitions.pop(old)
        for row in report['fixtures']:
            row['conditions'][new] = row['conditions'].pop(old)
        result = summarize(report, self.root)
        row = next(r for r in result['summary'] if r['condition'] == new)
        self.assertAlmostEqual(row['xjitter_ratio_of_aggregates'], 2)
        self.assertEqual(row['at_least_1x_count'], 20)

    def test_v3_condition_names_are_not_legacy_theta(self):
        report = self.manifest()
        report['protocol']['topology'] = 'segment_residual_v3'
        old, new = 'vlm_off(theta=0)', 'vlm_off(gain=0,gates=0)'
        definitions = report['protocol']['perturbation_definitions']
        definitions[new] = definitions.pop(old)
        for row in report['fixtures']:
            row['conditions'][new] = row['conditions'].pop(old)
        result = summarize(report, self.root)
        self.assertIn(new, [r['condition'] for r in result['summary']])
        self.assertNotIn(old, [r['condition'] for r in result['summary']])

    def test_zero_jitter_is_undefined(self):
        manifest = self.manifest()
        for f in manifest['fixtures']:
            f['baseline'][1] = self.save('same_seed2.npy', self.a, 1000001)
            f['conditions']['payload_all286'][1] = f['baseline'][1]
        row = summarize(manifest, self.root)['summary'][1]
        self.assertIsNone(row['xjitter_ratio_of_aggregates'])
        self.assertEqual(row['defined_jitter_fixtures'], 0)

    def test_global_denominator_is_not_average_normalized_fixture_ratio(self):
        manifest = copy.deepcopy(self.manifest())
        larger = self.save('larger_jitter.npy', self.a + .1, 1000001)
        paired = self.save('larger_probe.npy', self.a + .12, 1000001)
        for f in manifest['fixtures'][10:]:
            f['baseline'][1] = larger
            f['conditions']['payload_all286'][1] = larger
            for condition in CONDITIONS[1:]:
                f['conditions'][condition][1] = paired
        row = summarize(manifest, self.root)['summary'][1]
        self.assertAlmostEqual(row['jitter_rad'], .055)
        self.assertAlmostEqual(row['xjitter_ratio_of_aggregates'], .02 / .055, places=6)
        self.assertEqual(row['at_least_1x_count'], 10)

    def test_wrong_seed_missing_fixture_and_unverified_seam_refused(self):
        for mutate in (
            lambda m: m['fixtures'].pop(),
            lambda m: m['fixtures'][0].update(payload_seam_bitwise_equal=False),
            lambda m: m['fixtures'][0]['baseline'][0].update(seed=43),
            lambda m: m.update(policy_errors=['failed prediction']),
            lambda m: m['protocol'].update(action_columns=list(range(14))),
        ):
            m = copy.deepcopy(self.manifest())
            mutate(m)
            with self.assertRaises(ValueError):
                summarize(m, self.root)

    def test_signed_zero_seam_is_not_bitwise_equal(self):
        m = self.manifest()
        negative_zero = np.copysign(self.a, -1)
        m['fixtures'][0]['conditions']['payload_all286'][0] = self.save('minuszero.npy', negative_zero)
        with self.assertRaisesRegex(ValueError, 'bitwise'):
            summarize(m, self.root)

    def test_hash_corruption_and_nonfinite_refused(self):
        m = self.manifest()
        (self.root / 'probe.npy').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'hash'):
            summarize(m, self.root)
        m = self.manifest()
        bad = self.a.copy()
        bad[0, 0] = np.nan
        m['fixtures'][0]['conditions']['clip_off'][0] = self.save('nan.npy', bad)
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            summarize(m, self.root)


if __name__ == '__main__':
    unittest.main()
