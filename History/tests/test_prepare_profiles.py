import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from Training.prepare import REPO, prepare


class PrepareProfilesTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = {}
        for name in ('MODEL_PATH', 'TOKENIZER_PATH', 'MOGE_PATH', 'PROCESSED_DATA', 'RAW_DATA',
                     'RESUME_CHECKPOINT', 'HISTORY_SIDECARS'):
            path = self.root / name.lower()
            path.mkdir()
            self.env[name] = str(path)
        checkpoint = Path(self.env['RESUME_CHECKPOINT'])
        for name in ('model', 'optimizer', 'extra_state'):
            (checkpoint / name).mkdir()
        for name in ('model', 'optimizer'):
            (checkpoint / name / '.metadata').touch()
        for line in (REPO / 'Training/data/train_clean.txt').read_text().splitlines():
            task = line.split()[1]
            metadata = Path(self.env['PROCESSED_DATA']) / task / 'meta'
            metadata.mkdir(parents=True)
            (metadata / 'info.json').write_text('{}')
        sidecars = Path(self.env['HISTORY_SIDECARS'])
        (sidecars / 'normalization.json').write_text(json.dumps(dict(
            kind='target_v2', offsets=[3, 6, 9, 12, 18, 24, 36, 48, 72, 96])))
        (sidecars / 'sampling.json').write_text(json.dumps(dict(
            policy='ambiguity_frame_weighted', marked_weight=2.5, sidecars=str(sidecars))))
        (sidecars / 'probes.json').write_text('{}')

    def arguments(self, profile):
        return argparse.Namespace(profile=profile, run_dir=str(self.root / profile), stop_step=None,
            resume_step=None, resume_probe_batches=0, task_weights=None, history_lr_multiplier=None,
            history_dropout=None, history_warmup_steps=None, save_steps=None, fixed_probe_manifest=None)

    def build(self, profile):
        args = self.arguments(profile)
        with patch.dict(os.environ, self.env), contextlib.redirect_stdout(io.StringIO()):
            prepare(args)
        run = Path(args.run_dir)
        return run, yaml.safe_load((run / 'config.yaml').read_text())

    def test_paired_v2_profiles_apply_real_patches_and_preserve_matching_backbone(self):
        configs = {}
        for profile in ('history_v2_8k', 'control_v2_8k'):
            run, config = self.build(profile)
            configs[profile] = config
            self.assertEqual(config['train']['max_steps'], 9000)
            self.assertEqual(config['train']['expected_resume_step'], 8000)
            self.assertEqual(config['train']['scheduler_steps'], 50000)
            self.assertEqual(config['train']['save_steps'], 500)
            self.assertEqual((run / 'task_weights.json').read_bytes(),
                             (Path(self.env['HISTORY_SIDECARS']) / 'sampling.json').read_bytes())
            self.assertEqual(config['train']['task_weights'], str(run / 'task_weights.json'))
            self.assertTrue((run / 'source/History/training.py').is_file())
            model = (run / 'source/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla.py').read_text()
            self.assertIn('action_residual', model)
            self.assertNotIn('aug', config['data'])
        history = configs['history_v2_8k']['train']
        control = configs['control_v2_8k']['train']
        self.assertEqual(history['history_dropout'], .2)
        self.assertEqual(history['history_lr_multiplier'], 20.)
        self.assertEqual(history['history_warmup_steps'], 50)
        self.assertNotIn('history_sidecars', control)
        ignored = {'output_dir', 'task_weights'}
        backbone = lambda values: {key: value for key, value in values.items()
                                   if key not in ignored and not key.startswith('history_')}
        self.assertEqual(backbone(history), backbone(control))

    def test_existing_v6_source_selection_is_preserved(self):
        run, config = self.build('finetune_v6')
        self.assertEqual(config['train']['max_steps'], 9500)
        provenance = json.loads((run / 'provenance.json').read_text())
        self.assertEqual(provenance['augmentation_source'], 'Augmentation/V6/augment.py')
        self.assertEqual((run / 'source/lingbotvla/data/vla_data/augment.py').read_bytes(),
                         (REPO / 'Augmentation/V6/augment.py').read_bytes())

    def test_paired10500_combines_history_and_restored_input_embeddings(self):
        for arm in ('history', 'control'):
            run, config = self.build(arm + '_10500')
            train = config['train']
            self.assertEqual(train['paired10500_arm'], arm)
            self.assertEqual(train['expected_resume_step'], 10500)
            self.assertEqual(train['max_steps'], 13500)
            self.assertEqual(train['checkpoint_step_offset'], 10500)
            self.assertFalse(train['initialize_input_perturbation'])
            previous = yaml.safe_load((REPO / 'Training/configs/finetune_hard_p1p2_v6.yaml').read_text())
            self.assertEqual({key:value for key,value in config['data']['aug'].items() if key != 'paired10500'}, previous['data']['aug'])
            self.assertEqual(train['input_perturbation'], previous['train']['input_perturbation'])
            model = run / 'source/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py'
            compile(model.read_text(), str(model), 'exec')
            self.assertIn('state, input_perturbation_gates, paired_state_noise, paired_state_drop', model.read_text())

    def test_v2_rejects_legacy_sampling_before_creating_run(self):
        path = Path(self.env['HISTORY_SIDECARS']) / 'sampling.json'
        path.write_text(json.dumps(dict(policy='task_weighted', marked_weight=3.)))
        args = self.arguments('control_v2_8k')
        with patch.dict(os.environ, self.env), self.assertRaisesRegex(ValueError, '2.5x ambiguity'):
            prepare(args)
        self.assertFalse(Path(args.run_dir).exists())

    def test_strong_visual_preserves_history_recipe_and_text_gate(self):
        _, reference = self.build('history_10500')
        run, strong = self.build('visual_control_10500')
        excluded = {'paired10500_arm', 'output_dir', 'task_weights', 'load_checkpoint_path'}
        self.assertEqual({key:value for key,value in reference['train'].items() if key not in excluded},
                         {key:value for key,value in strong['train'].items() if key not in excluded})
        self.assertEqual(reference['data']['aug']['mixture'], strong['data']['aug']['mixture'])
        self.assertEqual(strong['data']['aug']['strong_visual']['color']['p'], .8)
        self.assertTrue((run / 'source/lingbotvla/data/vla_data/strong_visual.py').is_file())
        dataset = (run / 'source/lingbotvla/data/vla_data/base_dataset.py').read_text()
        self.assertIn('not gates[1]', dataset)
        self.assertIn('instruction_swap={"enabled": False}', dataset)

    def test_v2_rejects_legacy_normalization_before_creating_run(self):
        path = Path(self.env['HISTORY_SIDECARS']) / 'normalization.json'
        path.write_text(json.dumps(dict(kind='target')))
        args = self.arguments('history_v2_8k')
        with patch.dict(os.environ, self.env), self.assertRaisesRegex(ValueError, 'FK sparse96'):
            prepare(args)
        self.assertFalse(Path(args.run_dir).exists())


if __name__ == '__main__':
    unittest.main()
