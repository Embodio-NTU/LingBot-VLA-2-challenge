import ast
import contextlib
import copy
import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

import History.tests.test_prepare_profiles as profiles
from Training.prepare import REPO, prepare
from depth_priority.attention import cut_action_to_rgb_
from depth_priority.config import validate
from depth_priority.install import install
from depth_priority.schedule import DepthPriority

PROFILE = 'depth_priority_16000'


def profile_train():
    return yaml.safe_load((REPO / f'Training/configs/{PROFILE}.yaml').read_text())['train']


def layout(batch=2):
    """Prefix: [start, 3 patches, end] x 3 views + 2 language columns; then 4 suffix rows."""
    view = [False, True, True, True, False]
    visual = torch.tensor([view * 3 + [False, False]] * batch)
    total = visual.shape[1] + 4
    return visual, torch.ones(batch, total, total, dtype=torch.bool)


class ConfigTests(unittest.TestCase):
    def test_profile_is_valid_and_rejects_unsafe_variants(self):
        train = profile_train()
        validate(train)
        validate(dict(train, depth_priority={}))
        for path, value, message in (
                (('action_rgb_cut', 'sample_p'), 1., 'below 1'),
                (('action_rgb_cut', 'granularity'), 'image', 'view or token'),
                (('action_rgb_cut', 'ratio'), [.7, .3], r'ratio\[1\]'),
                (('depth_weight', 'target'), .001, 'target'),
                (('start_step',), 16001, 'after the resume step'),
                (('unknown',), 1, 'allows')):
            bad = copy.deepcopy(train)
            parent = bad['depth_priority']
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                validate(bad)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.schedule = DepthPriority(profile_train(), 42, 3)

    def test_linear_weight_ramp_and_loss_top_up(self):
        self.assertEqual(self.schedule.weights(16000), (.004, .004))
        self.assertAlmostEqual(self.schedule.weights(16250)[0], .022)
        self.assertAlmostEqual(self.schedule.weights(16500)[1], .04)
        self.assertAlmostEqual(self.schedule.weights(18000)[0], .04)
        depth, future = torch.tensor(.004 * .3), torch.tensor(.004 * .4)
        total = depth + future + self.schedule.extra_loss(16500, depth, future)
        self.assertAlmostEqual(total.item(), .04 * .7, places=6)

    def test_cut_ratios_are_stateless_ramped_and_bounded(self):
        self.assertFalse(self.schedule.cut_ratios(16000, 0, 64).any())
        first = self.schedule.cut_ratios(16400, 2, 4096)
        self.assertTrue(torch.equal(first, self.schedule.cut_ratios(16400, 2, 4096)))
        self.assertFalse(torch.equal(first, self.schedule.cut_ratios(16400, 3, 4096)))
        self.assertFalse(torch.equal(first, DepthPriority(profile_train(), 42, 4).cut_ratios(16400, 2, 4096)))
        late = self.schedule.cut_ratios(17000, 0, 20000)
        gated = late[late > 0]
        self.assertAlmostEqual(len(gated) / len(late), .5, delta=.02)
        self.assertGreaterEqual(gated.min().item(), .3)
        self.assertLessEqual(gated.max().item(), .7)
        self.assertAlmostEqual((self.schedule.cut_ratios(16250, 0, 20000) > 0).float().mean().item(), .25, delta=.02)


class AttentionTests(unittest.TestCase):
    def test_view_cut_hides_whole_views_from_suffix_rows_only(self):
        torch.manual_seed(0)
        visual, mask = layout(batch=256)
        prefix_len = visual.shape[1]
        ratio = torch.full((256,), .5)
        ratio[0] = 0.
        ratio[1] = 1.
        out, fraction = cut_action_to_rgb_(mask.clone(), prefix_len, visual, ratio, 'view')
        self.assertTrue(out[:, :prefix_len].all())  # prefix rows, incl. depth queries, untouched
        self.assertTrue(out[:, prefix_len:, prefix_len:].all())  # suffix-suffix untouched
        self.assertTrue(out[:, :, :prefix_len][:, :, ~visual[0]].all())  # boundaries and language stay visible
        self.assertTrue(out[0].all())
        self.assertFalse(out[1, prefix_len:, :prefix_len][:, visual[1]].any())
        seen = out[:, prefix_len:, :prefix_len]
        self.assertTrue(torch.equal(seen, seen[:, :1].expand_as(seen)))  # same cut for every suffix row
        for view in range(3):
            columns = seen[:, 0, 5 * view + 1:5 * view + 4]
            self.assertTrue(torch.equal(columns.all(1), columns.any(1)))  # all-or-nothing per view
        self.assertAlmostEqual(fraction.item(), (~seen[:, 0][:, visual[0]]).float().mean().item())
        self.assertAlmostEqual(fraction.item(), (.5 * 254 + 3) / 256 / 1, delta=.08)

    def test_token_cut_and_static_compile(self):
        visual, mask = layout(batch=8)
        ratio = torch.full((8,), .5)
        out, _ = cut_action_to_rgb_(mask.clone(), visual.shape[1], visual, ratio, 'token')
        cut = ~out[:, visual.shape[1], :visual.shape[1]]
        self.assertFalse(cut[~visual].any())
        compiled = torch.compile(cut_action_to_rgb_, backend='aot_eager', fullgraph=True)
        out, fraction = compiled(mask.clone(), visual.shape[1], visual, ratio, 'view')
        self.assertEqual(out.shape, mask.shape)
        self.assertTrue(0 <= fraction.item() <= 1)


class PrepareTests(unittest.TestCase):
    setUp = profiles.PrepareProfilesTest.setUp
    arguments = profiles.PrepareProfilesTest.arguments
    build = profiles.PrepareProfilesTest.build

    def test_profile_installs_cut_and_keeps_v7_control_recipe(self):
        run, config = self.build(PROFILE)
        _, reference = self.build('visual_control_10500')
        train = config['train']
        self.assertEqual((train['expected_resume_step'], train['checkpoint_step_offset'], train['max_steps']),
                         (16000, 16000, 18000))
        self.assertEqual((train['scheduler_steps'], train['paired10500_arm']), (50000, 'control'))
        self.assertFalse(train['resume_dataloader_state'])
        local = lambda data: {k: v for k, v in data.items() if not str(v).startswith(str(self.root))}
        self.assertEqual(local(config['data']), local(reference['data']))
        changed = {'depth_priority', 'paired10500_arm', 'max_steps', 'checkpoint_step_offset',
                   'expected_resume_step', 'output_dir', 'task_weights', 'load_checkpoint_path'}
        self.assertEqual({k: v for k, v in train.items() if k not in changed},
                         {k: v for k, v in reference['train'].items() if k not in changed})
        self.assertEqual((run / 'task_weights.json').read_bytes(),
                         (REPO / 'Training/data/depth_priority16000/task-weights.json').read_bytes())
        package = run / 'source/lingbotvla/models/vla/lingbot_vla'
        model = (package / 'modeling_lingbot_vla_v2.py').read_text()
        tree = ast.parse(model)
        forward = next(node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == 'FlowMatchingV2'
                       for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')
        source = ast.get_source_segment(model, forward)
        self.assertLess(source.index('cut_action_to_rgb_('), source.index('self.qwenvl_with_expert.forward('))
        self.assertIn('action_rgb_cut_ratio is not None and self.training', source)
        predict = model[model.index('    def predict_velocity('):]
        self.assertNotIn('cut_action_to_rgb_', predict[:predict.index('\n    def ', 10)])
        self.assertEqual(model.count('action_rgb_cut_ratio=action_rgb_cut_ratio'), 1)
        self.assertIn('self.depth_priority = kwargs.pop("depth_priority"',
                      (package / 'configuration_lingbot_vla.py').read_text())
        with self.assertRaisesRegex(ValueError, 'fresh source copy'):
            install(run / 'source')

    def test_restarts_require_cursor_resume_and_paired_source(self):
        args = self.arguments(PROFILE)
        args.resume_step = 17000
        with patch.dict(os.environ, self.env), self.assertRaisesRegex(ValueError, 'starts at16000'):
            prepare(args)
        args.resume_dataloader = True
        args.run_dir = str(self.root / 'restart')
        with patch.dict(os.environ, self.env), contextlib.redirect_stdout(io.StringIO()):
            prepare(args)
        self.assertTrue(yaml.safe_load((Path(args.run_dir) / 'config.yaml').read_text())['train']['resume_dataloader_state'])


if __name__ == '__main__':
    unittest.main()
