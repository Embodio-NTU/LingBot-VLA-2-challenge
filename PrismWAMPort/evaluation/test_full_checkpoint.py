"""CPU contract/corruption tests; no model downloads, CUDA or simulator."""
from collections import OrderedDict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open

from full_checkpoint import (FORMAT, FullCheckpoint, check_space, digest, read_json,
                             relative_file, tensor_spec, write_json, write_weights)
from export_full_checkpoint import verify_checkpoint, vlm_masters
from run_robotwin_full import classify


class FullCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_stream_roundtrip_scalars_bool_and_bf16(self):
        tensors = OrderedDict(a=torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
                              gate=torch.tensor(.25), ready=torch.tensor(True), empty=torch.empty(0))
        specs = {k: tensor_spec(v) for k, v in tensors.items()}
        hashes = write_weights(self.root / 'model.safetensors', specs, tensors.items())
        with safe_open(self.root / 'model.safetensors', framework='pt') as f:
            self.assertEqual(f.metadata(), {'format': FORMAT})
            for name, expected in tensors.items():
                self.assertTrue(torch.equal(f.get_tensor(name), expected))
                self.assertEqual(len(hashes[name]), 64)

    def test_refuse_nonfinite_and_inventory_drift(self):
        for i, tensor in enumerate([torch.tensor(float('nan')), torch.tensor(float('inf'))]):
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                write_weights(self.root / f'{i}.safetensors', {'a': tensor_spec(tensor)}, [('a', tensor)])
        t = torch.ones(2)
        with self.assertRaisesRegex(ValueError, 'inventory changed'):
            write_weights(self.root / 'drift', {'a': tensor_spec(t)}, [('b', t)])

    def test_equal_independent_weights_are_not_deduplicated(self):
        t = torch.ones(2)
        write_weights(self.root / 'equal', {k: tensor_spec(t) for k in ('a', 'b')}, [('a', t), ('b', t.clone())])
        with safe_open(self.root / 'equal', framework='pt') as f:
            a, b = f.get_tensor('a'), f.get_tensor('b')
            self.assertNotEqual(a.data_ptr(), b.data_ptr())

    def test_paths_and_duplicate_json(self):
        with self.assertRaises(ValueError):
            relative_file(self.root, '../escape')
        (self.root / 'link').symlink_to('/tmp')
        with self.assertRaises(ValueError):
            relative_file(self.root, 'link/x')
        (self.root / 'duplicate.json').write_text('{"x": 1, "x": 2}')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            read_json(self.root / 'duplicate.json')

    def test_disk_guard(self):
        with patch('full_checkpoint.shutil.disk_usage', return_value=type('Usage', (), {'free': 10})()):
            with self.assertRaisesRegex(ValueError, 'Insufficient disk'):
                check_space(self.root, 1000, 100)

    def checkpoint(self, schema='s1_elastic_v1'):
        cp = self.root / 'checkpoint_00000500'
        cp.mkdir()
        base = dict(format=schema, run_id='new500')
        owner = dict(base, step=500, world=1)
        write_json(self.root / 'base.json', base)
        write_json(cp / 'owner.json', owner)
        names = ['state.pt', 'rng_0.pt'] + (['optim_0.pt'] if schema != 's1_elastic_v1' else [])
        for name in names:
            (cp / name).write_bytes(b'not unpickled for provenance test')
        manifest = dict(owner, base_sha256=digest(self.root / 'base.json'),
                        files={n: dict(bytes=(cp/n).stat().st_size, sha256=digest(cp/n)) for n in names})
        write_json(cp / 'manifest.json', manifest)
        write_json(cp / 'COMPLETE.json', dict(manifest_sha256=digest(cp / 'manifest.json')))
        return cp

    def test_wrong_run_and_partial_checkpoint_refused(self):
        cp = self.checkpoint()
        verify_checkpoint(self.root, 500, 'new500')
        with self.assertRaisesRegex(ValueError, 'Wrong run'):
            verify_checkpoint(self.root, 500, 'old700')
        (cp / 'rng_0.pt').unlink()
        with self.assertRaises(ValueError):
            verify_checkpoint(self.root, 500, 'new500')

    def test_full_vlm_shard_inventory_required(self):
        cp = self.checkpoint('vlm_full_action_sharded_v1')
        verify_checkpoint(self.root, 500, 'new500')
        (cp / 'optim_0.pt').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'payload mismatch'):
            verify_checkpoint(self.root, 500, 'new500')

    def test_vlm_disjoint_named_shards_and_rejections(self):
        registry = {k: dict(shape=[2], group='vision') for k in ('prefix.flow.a', 'prefix.flow.b')}
        def shard(rank, keys, **changes):
            state = dict(format='vlm_named_adam_v1', update=505, rank=rank, world=2, config={},
                         master={k: torch.ones(2) for k in keys}, adam={k: {} for k in keys},
                         groups={k: 'vision' for k in keys})
            state.update(changes)
            torch.save(state, self.root/f'optim_{rank}.pt')
        shard(0, ['prefix.flow.a'])
        shard(1, ['prefix.flow.b'])
        self.assertEqual(set(dict(vlm_masters(self.root, 2, 505, {}, registry))), set(registry))
        shard(1, ['prefix.flow.a'])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            list(vlm_masters(self.root, 2, 505, {}, registry))
        shard(1, [])
        with self.assertRaisesRegex(ValueError, 'Missing full-VLM'):
            list(vlm_masters(self.root, 2, 505, {}, registry))
        shard(1, ['prefix.flow.b'], update=510)
        with self.assertRaisesRegex(ValueError, 'Wrong VLM'):
            list(vlm_masters(self.root, 2, 505, {}, registry))
        shard(1, ['prefix.flow.b'], master={'prefix.flow.b': torch.ones(3)})
        with self.assertRaisesRegex(ValueError, 'invalid VLM'):
            list(vlm_masters(self.root, 2, 505, {}, registry))
        shard(1, ['prefix.flow.b'], master={'prefix.flow.b': torch.full((2,), float('nan'))})
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            list(vlm_masters(self.root, 2, 505, {}, registry))

    def test_failure_classification(self):
        self.assertEqual(classify('policy_predict'), 'policy_errors')
        self.assertEqual(classify('action_validation'), 'policy_errors')
        self.assertEqual(classify('simulator_action'), 'infrastructure_errors')
        self.assertEqual(classify('simulator_setup'), 'infrastructure_errors')

    def package(self):
        provenance = self.root / 'provenance'
        provenance.mkdir()
        write_json(provenance / 'formal_frozen_files.json', [])
        replacement = patch('full_checkpoint.FORMAL_MANIFEST_HASH', digest(provenance/'formal_frozen_files.json'))
        replacement.start()
        self.addCleanup(replacement.stop)
        calibration = dict(status='PASS_FULL_CALIBRATED_CACHE', ground_truth_used=False,
                           calibration_method='plane_mode_smallest_v1', episodes=2500, manifest_sha256='data')
        write_json(provenance / 'calibration_receipt.json', calibration)
        base = dict(format='s1_elastic_v1', run_id='new500', provenance=dict(run_policy=dict(
                    source_commit='abc', calibration_receipt_sha256=digest(provenance/'calibration_receipt.json'),
                    manifest_sha256='data')))
        write_json(provenance / 'base.json', base)
        write_json(provenance / 'checkpoint_manifest.json', dict(run_id='new500', step=500,
                    base_sha256=digest(provenance/'base.json')))
        write_json(provenance / 'checkpoint_COMPLETE.json', dict(
                    manifest_sha256=digest(provenance/'checkpoint_manifest.json')))
        tensors = {'test.weight': torch.ones(2, 3), 'test.bias': torch.zeros(2)}
        specs = {k: tensor_spec(v) for k, v in tensors.items()}
        hashes = write_weights(self.root/'model.safetensors', specs, tensors.items())
        files = {str(p.relative_to(self.root)): dict(bytes=p.stat().st_size, sha256=digest(p))
                 for p in self.root.rglob('*') if p.is_file()}
        manifest = dict(format=FORMAT, source_schema='s1_elastic_v1', run_id='new500', step=500,
                        training_commit='abc', optimizer_included=False, rng_included=False, depth_modes=['gt'],
                        aliases={'star.mot.mixtures.video.blocks.': 'star.mot.mixtures.rgb.blocks.'},
                        files=files, tensors={k: dict(v, sha256=hashes[k]) for k, v in specs.items()})
        write_json(self.root/'manifest.json', manifest)
        write_json(self.root/'COMPLETE.json', dict(manifest_sha256=digest(self.root/'manifest.json')))

    def test_full_reader_strict_module_and_identity(self):
        self.package()
        bundle = FullCheckpoint(self.root, expected_run_id='new500', expected_step=500)
        with torch.device('meta'):
            model = torch.nn.Linear(3, 2)
        bundle.load_module(model, 'test', dtype=torch.float32)
        self.assertTrue(torch.equal(model(torch.ones(1,3)), torch.full((1,2),3.)))
        with self.assertRaisesRegex(ValueError, 'Wrong run or step'):
            FullCheckpoint(self.root, expected_run_id='old700', expected_step=700)
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            bundle.load_module(torch.nn.Linear(4,2), 'test')
        with self.assertRaisesRegex(ValueError, 'dtype'):
            bundle.load_module(torch.nn.Linear(3,2), 'test', dtype=torch.float16)

    def test_full_reader_corruption(self):
        self.package()
        with (self.root/'model.safetensors').open('r+b') as f:
            f.seek(-1, 2)
            f.write(b'\xff')
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            FullCheckpoint(self.root, expected_run_id='new500', expected_step=500)

    def test_full_reader_extra_file_refused(self):
        self.package()
        (self.root/'optimizer.pt').write_bytes(b'not allowed')
        with self.assertRaisesRegex(ValueError, 'file inventory'):
            FullCheckpoint(self.root, expected_run_id='new500', expected_step=500)


if __name__ == '__main__':
    unittest.main()
