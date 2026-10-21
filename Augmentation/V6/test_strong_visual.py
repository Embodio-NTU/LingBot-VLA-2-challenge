import copy
from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

from Augmentation.V6.augment import V6Augment
from Augmentation.V6.strong_visual import affine, erase, protect_foreground, rectangles
from Augmentation.V7 import create_context
from Training.input_perturbation.gating import sample_gates, sample_global_clean


class StrongVisualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'V7/config.yaml'
        cls.config = yaml.safe_load(path.read_text())

    def test_v7_context_matches_deployed_dataset_gates(self):
        mixture = self.config['mixture']
        image = torch.arange(3*80*120).reshape(3, 80, 120).remainder(256).byte()
        current = {'camera_top': image}
        covered = set()
        for index in range(100):
            gates = sample_gates(mixture, 42, 0, index)
            clean = sample_global_clean(mixture, 42, 0, index)
            context = create_context(self.config, 42, 0, index)
            self.assertEqual(context is None, clean)
            if context is None:
                covered.add('clean')
                continue
            self.assertEqual(context.config['instruction_swap']['enabled'], gates[1])
            category = 'text_on' if gates[1] else 'text_off'
            if category not in covered:
                expected = V6Augment(self.config, 42, 0, index).apply_pair(current, current)
                actual = context.apply_pair(current, current)
                for before, after in zip(expected, actual):
                    self.assertTrue(torch.equal(before['camera_top'], after['camera_top']))
            covered.add(category)
        self.assertEqual(covered, {'clean', 'text_on', 'text_off'})
        self.assertTrue(self.config['instruction_swap']['enabled'])
        self.assertIsNone(create_context(self.config, 42, 0, 0, policy_eval=True))

    def test_clean_subset_preserves_token_gates(self):
        mixture = self.config['mixture']
        count = 20000
        clean = np.array([sample_global_clean(mixture, 42, 0, index) for index in range(count)])
        gates = np.array([sample_gates(mixture, 42, 0, index) for index in range(count)])
        self.assertAlmostEqual(float(clean.mean()), .1, delta=.01)
        self.assertFalse(gates[clean].any())
        self.assertAlmostEqual(float(gates[:, 3].mean()), .35, delta=.015)
        self.assertAlmostEqual(float(gates[:, 4].mean()), .15, delta=.015)

    def test_foreground_is_untouched_by_rectangles(self):
        image = np.full((160, 240, 3), 210, dtype=np.uint8)
        image[60:100, 100:140] = [255, 0, 0]
        config = dict(self.config['strong_visual']['rectangles'], p=1.)
        protected = protect_foreground(image)
        total = 0
        for seed in range(20):
            plans, metadata = rectangles([image], np.random.default_rng(seed), config)
            total += metadata['applied']
            changed = erase(image, plans)
            np.testing.assert_array_equal(changed[protected], image[protected])
        self.assertGreater(total, 0)

    def test_affine_has_black_border(self):
        image = np.full((80, 120, 3), 255, dtype=np.uint8)
        output = affine(image, .9, [0, 0])
        self.assertFalse(output[0].any())
        self.assertTrue(output[40, 60].all())

    def test_pair_replay_and_camera_aliases(self):
        image = torch.arange(3*80*120).reshape(3, 80, 120).remainder(256).byte()
        current = {'camera_top': image}
        prefixed = {'observation.images.camera_top': image}
        before = image.clone()
        for seed in range(8):
            augment = V6Augment(copy.deepcopy(self.config), seed, 0, 3)
            outputs = augment.apply_pair(current, current)
            repeated = V6Augment(copy.deepcopy(self.config), seed, 0, 3).apply_pair(prefixed, prefixed)
            for index in range(4):
                self.assertTrue(torch.equal(outputs[index]['camera_top'], repeated[index]['observation.images.camera_top']))
            self.assertTrue(torch.equal(outputs[0]['camera_top'], outputs[2]['camera_top']))
            self.assertTrue(torch.equal(outputs[1]['camera_top'], outputs[3]['camera_top']))
        self.assertTrue(torch.equal(before, image))


if __name__ == '__main__':
    unittest.main()
