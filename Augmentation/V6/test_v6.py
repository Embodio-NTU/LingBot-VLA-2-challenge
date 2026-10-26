"""V6 multi-view, temporal and teacher contracts on synthetic images."""
import copy
from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

from . import augment as aug


class V6Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = yaml.safe_load((Path(__file__).parent / 'config.yaml').read_text())
        cls.cameras = (aug.HEAD_CAMERA, *aug.WRIST_CAMERAS.values())

    def frames(self):
        rng = np.random.default_rng(7)
        return {c: torch.from_numpy(rng.integers(0, 256, (3, 80, 112), dtype=np.uint8)) for c in self.cameras}

    def config_with(self, **kwargs):
        config = copy.deepcopy(self.config)
        for key, changes in kwargs.items():
            config[key].update(changes)
        return config

    def test_current_future_and_teacher(self):
        config = self.config_with(overlay_degradation={'p': 1}, geometric={'p': 1}, occlusion={'p': 1})
        frames = self.frames()
        for i in range(6):
            context = aug.V6Augment(config, 42, 0, i)
            context.idle_arm = ('left', 'right', None)[i % 3]
            student, teacher, fs, ft = context.apply_pair(frames, frames)
            for c in self.cameras:
                self.assertTrue(torch.equal(student[c], fs[c]))
                self.assertTrue(torch.equal(teacher[c], ft[c]))
                expected = aug.tensor_image(aug.geometry(aug.uint8_hwc(frames[c]), context.geom), frames[c])
                self.assertTrue(torch.equal(teacher[c], expected))
                self.assertFalse(torch.equal(student[c], teacher[c]))

    def test_qualified_camera_keys_apply_once(self):
        config = self.config_with(overlay_degradation={'p': 1})
        frames = self.frames()
        short = aug.V6Augment(config, 42, 3, 1).apply_pair(frames)
        qualified = aug.V6Augment(config, 42, 3, 1).apply_pair({'observation.images.' + k: v for k, v in frames.items()})
        for a, b in zip(short, qualified):
            for c in a:
                self.assertTrue(torch.equal(a[c], b['observation.images.' + c]))

    def test_camera_order_does_not_change_outputs(self):
        config = self.config_with(overlay_degradation={'p': 1})
        frames = self.frames()
        a = aug.V6Augment(config, 7, 2, 12).apply_pair(frames)[0]
        b = aug.V6Augment(config, 7, 2, 12).apply_pair(dict(reversed(list(frames.items()))))[0]
        for c in self.cameras:
            self.assertTrue(torch.equal(a[c], b[c]))

    def test_gate_and_actions(self):
        self.assertTrue(aug.sample_enabled(self.config, 42, 0, 1))
        self.assertFalse(aug.sample_enabled(self.config, 42, 0, 1, policy_eval=True))
        self.assertFalse(aug.sample_enabled(dict(self.config, sample_p=0), 42, 0, 1))
        context = aug.V6Augment(self.config, 42, 0, 1)
        joints = torch.zeros(4, 12)
        joints[:, 6:] = torch.arange(4)[:, None]
        context.observe_actions({'action.arm.position': joints, 'action.effector.position': torch.zeros(4, 2)})
        self.assertEqual(context.idle_arm, 'left')
        state = torch.ones(4)
        self.assertTrue(torch.equal(state, context.perturb_state(state)))

    def test_disabled_noise_and_invalid_config(self):
        config = self.config_with(overlay_degradation={'p': 0}, geometric={'p': 0}, color={'p': 0}, occlusion={'p': 0})
        config['photometric'] = {}
        frames = self.frames()
        student, teacher, _, _ = aug.V6Augment(config, 42, 0, 1).apply_pair(frames)
        for c in self.cameras:
            self.assertTrue(torch.equal(student[c], frames[c]))
            self.assertTrue(torch.equal(teacher[c], frames[c]))
        for changes in ({'p': -1}, {'p': 2}, {'alpha': [.3, .1]}, {'source': 'files'}, {'mode': 'mask'}):
            with self.assertRaises(ValueError):
                aug.V6Augment(self.config_with(overlay_degradation=changes), 42, 0, 1)


if __name__ == '__main__':
    unittest.main()
