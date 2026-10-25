"""CPU range-copy, substitution, strict hash and forward-dtype regressions."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open

from full_checkpoint import digest, tensor_spec, write_weights
from merge_segment_checkpoint import (FORMAT, Pace, encode_header, stream_weights,
                                     union_inventory, verify_merged_weights, weight_header, merge)


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = {'prefix.flow.active': torch.zeros(4, dtype=torch.bfloat16),
                     'prefix.flow.inactive': torch.ones(2, dtype=torch.bfloat16),
                     'star.weight': torch.tensor([2., 3.]), 'star.same_values': torch.tensor([2., 3.]),
                     'bridge.old_lora': torch.zeros(3, dtype=torch.bfloat16)}
        self.compact = {'prefix.flow.active': torch.arange(4).bfloat16(),
                        'projection.weight': torch.tensor([.3, .6]).bfloat16(),
                        'layers.0.gate': torch.tensor(.123456789)}
        self.roots, self.manifests, self.headers = {}, {}, {}
        for kind, values in [('base', self.base), ('segment', self.compact)]:
            root = self.root / kind; root.mkdir(); self.roots[kind] = root
            specs = {n: tensor_spec(t) for n, t in values.items()}
            hashes = write_weights(root / 'model.safetensors', specs, values.items(), format=kind)
            m = dict(storage_precision='forward', tensors={n: dict(v, sha256=hashes[n]) for n, v in specs.items()},
                     files={'model.safetensors': dict(bytes=(root / 'model.safetensors').stat().st_size,
                                                     sha256=digest(root / 'model.safetensors'))})
            self.manifests[kind] = m
            self.headers[kind] = weight_header(root / 'model.safetensors', m, kind)
        self.bridge = {'projection.weight': (2,), 'layers.0.gate': ()}
        with patch('merge_segment_checkpoint.adapter_shapes', return_value=self.bridge):
            self.specs, self.mapping = union_inventory(self.manifests['base'], self.manifests['segment'])

    def merged(self):
        path = self.root / 'merged.safetensors'
        item = stream_weights(path, self.specs, self.mapping, self.roots, self.headers, Pace(0))
        return path, dict(tensors=self.specs, files={'model.safetensors': item})

    def test_exact_union_and_no_false_deduplication(self):
        path, m = self.merged(); verify_merged_weights(path, m)
        self.assertEqual(path.stat().st_size, len(encode_header(self.specs)) + sum(x['bytes'] for x in self.specs.values()))
        with safe_open(path, framework='pt') as reader:
            self.assertNotIn('bridge.old_lora', reader.keys())
            self.assertIn('star.same_values', reader.keys())
            self.assertTrue(torch.equal(reader.get_tensor('prefix.flow.active'), self.compact['prefix.flow.active']))
            self.assertTrue(torch.equal(reader.get_tensor('prefix.flow.inactive'), self.base['prefix.flow.inactive']))
            self.assertTrue(torch.equal(reader.get_tensor('bridge.layers.0.gate'), self.compact['layers.0.gate']))
            self.assertEqual(reader.metadata(), {'format': FORMAT})

    def test_reject_changed_input_byte(self):
        path = self.roots['base'] / 'model.safetensors'
        offset, header = self.headers['base']
        with path.open('r+b') as f:
            f.seek(offset + header['star.weight']['data_offsets'][0]); f.write(b'\x01')
        with self.assertRaisesRegex(ValueError, 'Source tensor checksum'): self.merged()

    def test_reject_nonfinite_input(self):
        path = self.roots['base'] / 'model.safetensors'; offset, header = self.headers['base']
        with path.open('r+b') as f:
            f.seek(offset + header['star.weight']['data_offsets'][0]); f.write(torch.tensor(float('nan')).numpy().tobytes())
        with self.assertRaisesRegex(ValueError, 'Nonfinite source'): self.merged()

    def test_reject_corrupt_reload(self):
        path, m = self.merged()
        with path.open('r+b') as f:
            f.seek(-1, 2); value = f.read(1); f.seek(-1, 2); f.write(bytes([value[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'checksum'): verify_merged_weights(path, m)

    def test_reject_incomplete_or_foreign_overlay(self):
        for mode in ('bridge', 'prefix', 'dtype', 'masters'):
            m = copy.deepcopy(self.manifests['segment'])
            if mode == 'bridge': del m['tensors']['layers.0.gate']
            if mode == 'prefix': m['tensors']['prefix.flow.foreign'] = m['tensors'].pop('prefix.flow.active')
            if mode == 'dtype': m['tensors']['projection.weight']['dtype'] = 'F32'
            if mode == 'masters': m['storage_precision'] = 'masters'
            with patch('merge_segment_checkpoint.adapter_shapes', return_value=self.bridge), self.assertRaises(ValueError):
                union_inventory(self.manifests['base'], m)

    def test_reject_header_spec_and_truncation(self):
        path, m = self.merged(); changed = copy.deepcopy(m)
        changed['tensors']['star.weight']['shape'] = [1, 2]
        with self.assertRaisesRegex(ValueError, 'spec'): verify_merged_weights(path, changed)
        with path.open('r+b') as f: f.truncate(path.stat().st_size - 1)
        with self.assertRaises(Exception): verify_merged_weights(path, m)

    def test_no_overwrite(self):
        self.merged()
        with self.assertRaises(FileExistsError): self.merged()

    def test_materialization_seals_last_and_returns_receipt(self):
        # Tiny source fixtures exercise the whole writer/receipt path. Production
        # lineage is independently tested on the real immutable V3 package.
        compact = self.manifests['segment']
        compact.update(inference={'gain': .03}, segment_layout=[72, [['current_depth', 8], ['future_depth', 8]]])
        self.manifests['base']['aliases'] = {'video': 'rgb'}
        for kind, root in self.roots.items():
            (root / 'manifest.json').write_text(json.dumps(self.manifests[kind]))
            (root / 'COMPLETE.json').write_text(json.dumps(dict(manifest_sha256=digest(root / 'manifest.json'))))
        view = SimpleNamespace(root=self.roots['base'], manifest=self.manifests['base'])
        out = self.root / 'standalone'
        def strict_reload(path, **kwargs):
            self.assertFalse((path / 'COMPLETE.json').exists())
            verify_merged_weights(path / 'model.safetensors', json.loads((path / 'manifest.json').read_text()))
        with patch('merge_segment_checkpoint.inspect_inputs', return_value=(view, compact, self.specs, self.mapping, self.headers)), \
             patch('merge_segment_checkpoint.StandaloneCheckpoint', side_effect=strict_reload):
            result = merge(self.roots['segment'], self.roots['base'], out, 'run', 5, materialize=True, io_mib_per_second=0)
        self.assertEqual(result['status'], 'PASS_STANDALONE_STRICT_CPU_RELOAD')
        self.assertTrue(result['input_weights_verified'])
        self.assertEqual(json.loads((out / 'COMPLETE.json').read_text())['manifest_sha256'], digest(out / 'manifest.json'))


if __name__ == '__main__': unittest.main()
