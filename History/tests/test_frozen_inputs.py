import json
from pathlib import Path
import tempfile
import unittest

import torch

from History.frozen_inputs import VISUAL_CACHE_FIELDS, freeze_batches, isolated_visual_cache, load_frozen_batch
from History.memory import HistoryEncoder
from History.probes import history_residual
from History.state_audit import fingerprint
from History.target_memory import ARM_INDICES, target_features
from types import SimpleNamespace


class FrozenInputsTests(unittest.TestCase):
    def test_dataset_collator_disk_reuse_preserves_teachers_and_noise(self):
        calls = []

        class Dataset:
            def __getitem__(self, index):
                calls.append(index)
                return dict(images=torch.full((3, 4, 6), float(index)),
                            image_grid_thw=torch.tensor([[1, 2, 2]]).expand(3, 3),
                            pil_images=torch.full((3, 3, 2, 2), index),
                            future_pil_images=torch.full((3, 3, 2, 2), index + 1),
                            actions=torch.ones(50, 55) * index, label=f'frame{index}')

        collated = []

        def collator(items):
            collated.append(len(items))
            return {key: torch.stack([item[key] for item in items]) if isinstance(items[0][key], torch.Tensor)
                    else [item[key] for item in items] for key in items[0]}

        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'manifest.json'
            manifest.write_text(json.dumps(dict(uniform=[dict(index=4)], ambiguous=[dict(index=5, donor_index=9)])))
            output = Path(directory) / 'frozen'
            before = fingerprint(torch.get_rng_state())
            index = freeze_batches(manifest, Dataset(), collator, output, world=1,
                                   teacher_targets=lambda batch: dict(future_depth_targets=batch['future_pil_images'].float()))
            self.assertEqual(before, fingerprint(torch.get_rng_state()))
            self.assertEqual(calls, [4, 5, 9])
            self.assertEqual(collated, [1, 1, 1])
            entry = index['batches'][1]
            first = load_frozen_batch(output, entry)
            second = load_frozen_batch(output, entry)
            self.assertEqual(fingerprint(first), fingerprint(second))
            self.assertEqual(first['batch']['label'], ['frame5'])
            self.assertEqual(first['donor']['label'], ['frame9'])
            self.assertTrue(torch.equal(first['batch']['future_pil_images'].float(), first['targets']['future_depth_targets']))
            self.assertTrue(torch.equal(first['batch']['noise'], second['batch']['noise']))
            with (output / entry['file']).open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_frozen_batch(output, entry)
            with self.assertRaises(FileExistsError):
                freeze_batches(manifest, Dataset(), collator, output, world=1)

    def test_all_five_grid_caches_rebuilt_for_16_then_12_and_restored_on_error(self):
        class Visual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for name in VISUAL_CACHE_FIELDS:
                    setattr(self, name, 16)

            def get_image_features(self, batch):
                if self.position_embeddings is None:
                    for name in VISUAL_CACHE_FIELDS:
                        setattr(self, name, batch)
                self.assert_current(batch)
                return batch * 3 * 64

            def assert_current(self, batch):
                if any(getattr(self, name) != batch for name in VISUAL_CACHE_FIELDS):
                    raise ValueError('Stale grid cache')

        visual = Visual()
        with self.assertRaisesRegex(ValueError, 'Stale'):
            visual.get_image_features(12)
        for batch in (16, 12, 16):
            with isolated_visual_cache(visual):
                self.assertEqual(visual.get_image_features(batch), batch * 192)
            self.assertTrue(all(getattr(visual, name) == 16 for name in VISUAL_CACHE_FIELDS))
        with self.assertRaises(RuntimeError):
            with isolated_visual_cache(visual):
                visual.get_image_features(12)
                raise RuntimeError('Injected forward failure')
        self.assertTrue(all(getattr(visual, name) == 16 for name in VISUAL_CACHE_FIELDS))

    def test_legacy10k_uses_its_uniform30_target_contract(self):
        dense = torch.arange(2 * 151 * 14, dtype=torch.float32).reshape(2, 151, 14) / 1000
        batch = dict(history_dense=dense, history_step=torch.tensor([20, 100]))
        encoder = HistoryEncoder(kind='target')
        with torch.no_grad():
            encoder.output.weight.fill_(.01)
        history = SimpleNamespace(enabled=True, encoder=encoder)
        residual, action, active = history_residual(batch, history, 'normal')
        raw = dense[:, [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]][..., list(ARM_INDICES)]
        expected = encoder(target_features(raw), torch.tensor([False, True]), torch.zeros(2, 768))[1]
        self.assertTrue(torch.equal(expected, residual))
        self.assertIsNone(action)
        self.assertEqual(active.tolist(), [False, True])


if __name__ == '__main__':
    unittest.main()
