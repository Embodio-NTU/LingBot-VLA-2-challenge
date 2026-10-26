"""CPU contracts for the patched dataset's depth and DINO teacher images."""
import ast
import copy
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as functional
import yaml

from Augmentation.V6 import augment
from Augmentation.V6.strong_visual import affine
from Augmentation.V7 import create_context


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'Competition/Code/lingbot-vla-v2'
CAMERAS = tuple('observation.images.' + camera for camera in
                (augment.HEAD_CAMERA, *augment.WRIST_CAMERAS.values()))


def load_functions(path, names, namespace, class_name=None):
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name:
        nodes = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == class_name).body
    selected = [copy.deepcopy(node) for node in nodes if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise AssertionError(f'Missing functions in {path}: {names}')
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)


class TeacherPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        source = Path(cls.temporary.name)
        integration = ROOT / 'Augmentation/integration.patch'
        paths = [line.removeprefix('--- a/') for line in integration.read_text().splitlines()
                 if line.startswith('--- a/')]
        for relative in paths:
            target = source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(VENDOR / relative, target)
        subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(integration)],
                       cwd=source, check=True, capture_output=True, text=True)
        cls.namespace = dict(torch=torch, np=np, Tensor=torch.Tensor, F=functional, IMAGE_KEYS=CAMERAS)
        load_functions(source / 'lingbotvla/data/vla_data/transform.py',
                       ('_visual_hw', 'sample_visual_augmentation_params', 'apply_visual_augmentation',
                        'prepare_images', 'prepare_state', 'prepare_action'), cls.namespace)
        cls.namespace.update(compute_image_token_count=lambda *args, **kwargs: 10,
                             prepare_language=lambda *args: (torch.tensor([1]), torch.tensor([True])))
        load_functions(source / 'lingbotvla/data/vla_data/utils.py', ('apply',), cls.namespace, 'FeatureTransform')

    def frames(self, offset):
        rows, columns = np.mgrid[:80, :112]
        result = {}
        for index, camera in enumerate(CAMERAS):
            image = np.empty((80, 112, 3), dtype=np.uint8)
            image[:] = (180 + offset + 7 * index) % 256
            image[20:60, 30:82, 0] = (rows[20:60, 30:82] * 3 + offset) % 256
            image[20:60, 30:82, 1] = (columns[20:60, 30:82] * 2 + offset) % 256
            image[20:60, 30:82, 2] = (40 + offset + index * 19) % 256
            result[camera] = torch.from_numpy(image.transpose(2, 0, 1).copy())
        return result

    def feature_batch(self, current, future, context=None, image_augment=False):
        recorded = []
        prepare_images = self.namespace['prepare_images']

        def record_images(*args, **kwargs):
            result = prepare_images(*args, **kwargs)
            recorded.append(result)
            return result

        payload = dict(state=torch.ones(2), action=torch.ones(2, 2), image=current,
                       future_image=future, action_is_pad=torch.zeros(2, dtype=torch.bool),
                       state_joint_mask=torch.ones(2), action_joint_mask=torch.ones(2),
                       chunk_joint_mask=torch.ones(2, 2))
        feature = SimpleNamespace(
            org_features={'actions': ['action']}, actions_convert_from_state={}, actions=[],
            chunk_size=2, normalizer=None, return_item_befor_padding=False,
            model_config=SimpleNamespace(max_state_dim=2, max_action_dim=2),
            disabled_image_features=False, image_augment=image_augment,
            use_depth_align=True, use_future_image=True, feature_config=SimpleNamespace(images=CAMERAS),
            tokenizer=None, processor=SimpleNamespace(image_processor=lambda image: {'pixel_values': image.clone()}),
            convert_features=lambda item, w_action: item,
            pad_and_concat=lambda item, w_action: copy.deepcopy(payload))
        with patch.dict(self.namespace, prepare_images=record_images):
            batch = self.namespace['apply'](feature, {'action_is_pad': torch.zeros(2)}, aug_context=context)
        self.assertEqual(len(recorded), 2)
        return batch, recorded

    def assert_pipeline(self, current, future, context, geometry):
        reference = copy.deepcopy(context)
        expected_students = reference.apply_pair(current, future)
        batch, prepared = self.feature_batch(current, future, context)
        for position, originals in enumerate((current, future)):
            field = 'pil_images' if position == 0 else 'future_pil_images'
            for camera_index, camera in enumerate(CAMERAS):
                expected = augment.tensor_image(geometry(augment.uint8_hwc(originals[camera])), originals[camera])
                self.assertTrue(torch.equal(batch[field][camera_index], expected), (field, camera))
                self.assertTrue(torch.equal(prepared[position][0][camera_index], expected_students[position * 2][camera]))
                self.assertFalse(torch.equal(prepared[position][0][camera_index], expected), (field, camera))
        self.assertTrue(torch.equal(batch['images'], prepared[0][0]))
        self.assertFalse(torch.equal(batch['pil_images'], batch['future_pil_images']))

    def test_v6_current_and_future_teachers_preserve_only_geometry(self):
        base = yaml.safe_load((ROOT / 'Augmentation/V6/config.yaml').read_text())
        for geometric in (False, True):
            with self.subTest(geometric=geometric):
                config = copy.deepcopy(base)
                config['instruction_swap']['enabled'] = False
                for key in ('overlay_degradation', 'color', 'occlusion'):
                    config[key]['p'] = 1.
                config['geometric']['p'] = float(geometric)
                for options in config['photometric'].values():
                    options['p'] = 1.
                context = augment.V6Augment(config, 42, 3, 19)
                geometry = (lambda image: augment.geometry(image, context.geom)) if geometric else lambda image: image.copy()
                self.assert_pipeline(self.frames(0), self.frames(37), context, geometry)

    def test_v7_current_and_future_teachers_preserve_only_affine(self):
        base = yaml.safe_load((ROOT / 'Augmentation/V7/config.yaml').read_text())
        for geometric in (False, True):
            with self.subTest(geometric=geometric):
                config = copy.deepcopy(base)
                config['instruction_swap']['enabled'] = False
                config['overlay_degradation']['p'] = 1.
                config['photometric']['jpeg']['p'] = 1.
                strong = config['strong_visual']
                strong['affine']['p'] = float(geometric)
                for key in ('color', 'rectangles', 'gaussian_noise', 'salt_pepper', 'gaussian_blur'):
                    strong[key]['p'] = 1.
                strong['motion_blur']['p'] = 0.
                for sample_index in range(100):
                    context = create_context(config, 42, 3, sample_index)
                    if context is not None:
                        break
                self.assertIsNotNone(context)
                stream = augment.sample_rng(42, 3, sample_index, 'strong:geometry')
                stream.random()
                scale = float(stream.uniform(*strong['affine']['scale']))
                shift = stream.uniform(-strong['affine']['max_shift'], strong['affine']['max_shift'], 2)
                geometry = (lambda image: affine(image, scale, shift)) if geometric else lambda image: image.copy()
                self.assert_pipeline(self.frames(0), self.frames(37), context, geometry)

    def test_clean_branch_preserves_both_frames_and_all_cameras(self):
        current, future = self.frames(0), self.frames(37)
        batch, prepared = self.feature_batch(current, future)
        for position, originals in enumerate((current, future)):
            field = 'pil_images' if position == 0 else 'future_pil_images'
            expected = torch.stack([originals[camera] for camera in CAMERAS])
            self.assertTrue(torch.equal(batch[field], expected))
            self.assertTrue(torch.equal(prepared[position][0], expected))

    def test_legacy_train_augmentation_keeps_current_and_future_teachers_clean(self):
        current, future = self.frames(0), self.frames(37)
        torch.manual_seed(42)
        batch, prepared = self.feature_batch(current, future, image_augment=True)
        for position, originals in enumerate((current, future)):
            field = 'pil_images' if position == 0 else 'future_pil_images'
            expected = torch.stack([originals[camera] for camera in CAMERAS])
            self.assertTrue(torch.equal(batch[field], expected))
            self.assertFalse(torch.equal(prepared[position][0], expected))

    def test_explicit_teacher_shape_mismatch_fails(self):
        camera = CAMERAS[0]
        image = self.frames(0)[camera]
        with self.assertRaisesRegex(ValueError, 'teacher image shape mismatch'):
            self.namespace['prepare_images'](
                None, {'state': torch.ones(2), 'image': {camera: image}}, image_keys=[camera],
                use_depth_align=True, teacher_images={camera: image[:, :-1]})

    def test_inplace_processor_cannot_modify_teacher_snapshot(self):
        camera = CAMERAS[0]
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                image = self.frames(0)[camera]
                expected = image.clone()

                def processor(student):
                    student.fill_(19)
                    return {'pixel_values': student}

                images, _, teachers, _ = self.namespace['prepare_images'](
                    processor, {'state': torch.ones(2), 'image': {camera: image}}, image_keys=[camera],
                    use_depth_align=True, teacher_images={camera: image} if explicit else None)
                self.assertTrue(torch.equal(teachers[0], expected))
                self.assertTrue(torch.equal(images[0], torch.full_like(image, 19)))


if __name__ == '__main__':
    unittest.main()
