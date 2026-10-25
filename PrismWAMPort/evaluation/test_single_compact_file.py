"""Synthetic tensors only. No model payload, network, pickle or GPU."""
import copy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
    from safetensors import safe_open
except ImportError:
    np = safe_open = None

from segment_contract import expected_inference
from single_compact_file import (ASSETS, SOURCE_FORMAT, SOURCE_SCHEMA, encode, export, header,
                                 materialize_assets, parse, sha, single_metadata, verify)


class SingleFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.source = self.root / 'source'; self.source.mkdir()
        self.output = self.root / 'single.safetensors'; self.base_digest = sha(b'{}')
        self.code = Path(__file__).resolve().parents[1]
        self.config = parse((self.code / 's1_config_port_v3.json').read_bytes())
        self.raw = {'prefix.flow.synthetic': struct.pack('<6f', -0., 1.1, -2.5, 0.5, 1e-35, 42.),
                    'layers.0.gate': struct.pack('<f', 0.123456789)}
        self.shapes = {'prefix.flow.synthetic': [2, 3], 'layers.0.gate': []}
        self.make_source()

    def make_source(self, forward=False):
        values = dict(self.raw)
        if forward: values['prefix.flow.synthetic'] = struct.pack('<6H', 0x8000, 0x3f80, 0xc000, 0x3f00, 0, 0x4228)
        tensors = {}; h = {'__metadata__': {'format': SOURCE_FORMAT}}; data = b''
        for name, raw in sorted(values.items()):
            dtype = 'BF16' if forward and not name.endswith('.gate') else 'F32'
            tensors[name] = dict(shape=self.shapes[name], dtype=dtype, bytes=len(raw), sha256=sha(raw))
            h[name] = dict(shape=self.shapes[name], dtype=dtype, data_offsets=[len(data), len(data) + len(raw)]); data += raw
        encoded = encode(h); encoded += b' ' * (-len(encoded) % 8)
        weights = struct.pack('<Q', len(encoded)) + encoded + data
        (self.source / 'model.safetensors').write_bytes(weights)
        assets = {'code/' + name: (self.code / name).read_text() for name in ('adapter.py', 'prefix.py', 's1_port.py')}
        base = dict(format=SOURCE_SCHEMA, run_id='synthetic', provenance=dict(config=self.config))
        index = dict(format=SOURCE_SCHEMA, model=dict(tensors={n: dict(shape=s, dtype='torch.float32') for n, s in self.shapes.items()}))
        assets['provenance/base.json'] = encode(base).decode()
        assets['provenance/state_index.json'] = encode(index).decode()
        checkpoint = dict(format=SOURCE_SCHEMA, run_id='synthetic', step=5,
            base_sha256=sha(assets['provenance/base.json'].encode()),
            files={'state_index.json': {'sha256': sha(assets['provenance/state_index.json'].encode())}})
        assets['provenance/checkpoint_manifest.json'] = encode(checkpoint).decode()
        assets['provenance/checkpoint_COMPLETE.json'] = encode(dict(manifest_sha256=sha(assets['provenance/checkpoint_manifest.json'].encode()))).decode()
        assets['provenance/inference_manifest.json'] = encode(dict(format='port_v3_inference_shards_v1', run_id='synthetic',
            step=5, base_sha256=checkpoint['base_sha256'], all_model_masters_included=True,
            optimizer_included=False, rank_rng_included=False, exact_training_resume=False)).decode()
        assets['provenance/INFERENCE_COMPLETE.json'] = encode(dict(manifest_sha256=sha(assets['provenance/inference_manifest.json'].encode()))).decode()
        m = dict(format=SOURCE_FORMAT, source_schema=SOURCE_SCHEMA, run_id='synthetic', step=5,
            training_commit='1' * 40, architecture_commit='2' * 40, storage_precision='forward' if forward else 'masters',
            frozen_base_manifest_sha256=self.base_digest, source_checkpoint_manifest_sha256=sha(assets['provenance/checkpoint_manifest.json'].encode()),
            optimizer_included=False, rng_included=False, exact_training_resume=False, standalone=False,
            exact_source_cast_verified=True, config=self.config,
            inference=expected_inference(self.config, 5, assets['code/s1_port.py']),
            segment_layout=[72, [['current_depth', 8], ['future_depth', 8]]], tensors=tensors,
            files={n: dict(bytes=len(t.encode()), sha256=sha(t.encode())) for n, t in assets.items()})
        m['files']['model.safetensors'] = dict(bytes=len(weights), sha256=sha(weights))
        assets['manifest.json'] = encode(m).decode(); assets['COMPLETE.json'] = encode(dict(manifest_sha256=sha(assets['manifest.json'].encode()))).decode()
        self.assertEqual(set(assets), ASSETS)
        for name, text in assets.items():
            path = self.source / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(text.encode())
        self.values = values

    def export(self, **kwargs): return export(self.source, self.output, run_id='synthetic', step=5, **kwargs)

    def mutate(self, callback):
        with self.output.open('rb') as f: h, prefix = header(f); data = f.read()
        bundle = parse(h['__metadata__']['bundle_json']); callback(bundle)
        h['__metadata__']['bundle_json'] = encode(bundle).decode()
        text = encode(h); text += b' ' * (-len(text) % 8)
        self.output.write_bytes(struct.pack('<Q', len(text)) + text + data)

    def edit_manifest(self, mutate):
        def change(bundle):
            m = parse(bundle['assets']['manifest.json']); mutate(m)
            bundle['assets']['manifest.json'] = encode(m).decode()
            bundle['assets']['COMPLETE.json'] = encode(dict(manifest_sha256=sha(bundle['assets']['manifest.json'].encode()))).decode()
        self.mutate(change)

    def test_fp32_roundtrip_exact_bytes_values_and_assets(self):
        result = self.export(); self.assertEqual(result['storage_precision'], 'masters')
        self.assertFalse(result['exact_training_resume'])
        m, bundle, h, prefix = single_metadata(self.output, run_id='synthetic', step=5, base_digest=self.base_digest)
        with self.output.open('rb') as f:
            for name, original in self.values.items():
                begin, end = h[name]['data_offsets']; f.seek(len(prefix) + begin); restored = f.read(end - begin)
                self.assertEqual(restored, original)  # includes signed zero and FP32 rounding bits
                self.assertEqual(struct.unpack('<' + 'f' * (len(restored)//4), restored), struct.unpack('<' + 'f' * (len(original)//4), original))
        owner, path = materialize_assets(bundle)
        with owner:
            for name in ASSETS: self.assertEqual((path / name).read_bytes(), (self.source / name).read_bytes())
        self.assertEqual(verify(self.output, run_id='synthetic', step=5)['sha256'], sha(self.output.read_bytes()))

    def test_forward_requires_explicit_opt_in_and_preserves_bytes(self):
        self.make_source(forward=True)
        with self.assertRaisesRegex(ValueError, 'FP32 masters'): self.export()
        self.assertFalse(self.output.exists())
        self.export(preserve_forward=True)
        _, _, h, prefix = single_metadata(self.output, run_id='synthetic', step=5)
        with self.output.open('rb') as f:
            for n, value in self.values.items():
                f.seek(len(prefix) + h[n]['data_offsets'][0]); self.assertEqual(f.read(len(value)), value)

    def test_required_config_gain_layout_and_base_rejected(self):
        self.export(); original = self.output.read_bytes()
        mutations = [lambda m: m.pop('config'), lambda m: m['inference'].update(gain=.2),
                     lambda m: m['inference'].pop('gain'), lambda m: m['inference'].update(gate_offset=-1),
                     lambda m: m.update(segment_layout=[88, []]), lambda m: m.update(frozen_base_manifest_sha256='bad'),
                     lambda m: m.update(exact_training_resume=True)]
        for mutation in mutations:
            self.output.write_bytes(original); self.edit_manifest(mutation)
            with self.assertRaises((ValueError, KeyError)): verify(self.output, run_id='synthetic', step=5)
        self.output.write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'base'): verify(self.output, run_id='synthetic', step=5, base_digest='f' * 64)

    def test_corruption_truncation_and_wrong_identity_rejected(self):
        self.export(); original = self.output.read_bytes()
        for data in (original[:-1], original[:-1] + bytes([original[-1] ^ 1]), original + b'extra'):
            self.output.write_bytes(data)
            with self.assertRaises(ValueError): verify(self.output, run_id='synthetic', step=5)
        self.output.write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'run/step'): verify(self.output, run_id='other', step=5)

    def test_unknown_embedded_code_rejected_before_execution(self):
        self.export()
        def change(bundle):
            text = "raise RuntimeError('must never execute')\n"; bundle['assets']['code/adapter.py'] = text
            m = parse(bundle['assets']['manifest.json']); m['files']['code/adapter.py'] = dict(bytes=len(text), sha256=sha(text.encode()))
            bundle['assets']['manifest.json'] = encode(m).decode()
            bundle['assets']['COMPLETE.json'] = encode(dict(manifest_sha256=sha(bundle['assets']['manifest.json'].encode()))).decode()
        self.mutate(change)
        with self.assertRaisesRegex(ValueError, 'Foreign embedded runtime'): verify(self.output, run_id='synthetic', step=5)

    def test_missing_and_unsafe_assets_rejected(self):
        self.export(); original = self.output.read_bytes()
        for change in (lambda b: b['assets'].pop('provenance/base.json'), lambda b: b['assets'].update({'../outside': 'bad'})):
            self.output.write_bytes(original); self.mutate(change)
            with self.assertRaisesRegex(ValueError, 'assets'): verify(self.output, run_id='synthetic', step=5)

    def test_malformed_json_and_nonfinite_tensors_rejected(self):
        self.export(); raw = b'{"duplicate":1,"duplicate":2}'; raw += b' ' * (-len(raw) % 8)
        self.output.write_bytes(struct.pack('<Q', len(raw)) + raw)
        with self.assertRaisesRegex(ValueError, 'Duplicate'): verify(self.output, run_id='synthetic', step=5)
        self.output.unlink(); self.raw['layers.0.gate'] = struct.pack('<f', float('nan')); self.make_source()
        with self.assertRaisesRegex(ValueError, 'Nonfinite tensor'): self.export()
        self.assertFalse(self.output.exists())

    def test_no_overwrite_and_source_unchanged(self):
        before = {str(p.relative_to(self.source)): p.read_bytes() for p in self.source.rglob('*') if p.is_file()}
        self.export()
        with self.assertRaises(ValueError): self.export()
        after = {str(p.relative_to(self.source)): p.read_bytes() for p in self.source.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    def test_saved_early_gain_not_replaced_with_terminal_gain(self):
        self.config.update(gate_initial=0., gate_ramp_updates=150)
        self.make_source(); self.export()
        m, _, _, _ = single_metadata(self.output, run_id='synthetic', step=5)
        self.assertEqual(m['inference']['gain'], .03)
        self.edit_manifest(lambda m: m['inference'].update(gain=.9))
        with self.assertRaisesRegex(ValueError, 'schedule differs'): verify(self.output, run_id='synthetic', step=5)

    def test_missing_tensor_and_wrong_shape_rejected(self):
        self.export(); original = self.output.read_bytes()
        for mutation in (lambda m: m['tensors'].pop('layers.0.gate'),
                         lambda m: m['tensors']['prefix.flow.synthetic'].update(shape=[6])):
            self.output.write_bytes(original); self.edit_manifest(mutation)
            with self.assertRaises(ValueError): verify(self.output, run_id='synthetic', step=5)

    @unittest.skipUnless(safe_open is not None, 'Optional official safetensors/NumPy reader not installed')
    def test_official_reader_fp32_tensor_equality(self):
        self.export()
        with safe_open(self.output, framework='numpy') as reader:
            self.assertEqual(set(reader.keys()), set(self.values))
            for name, raw in self.values.items():
                expected = np.frombuffer(raw, dtype='<f4').reshape(self.shapes[name])
                actual = reader.get_tensor(name)
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual.tobytes(), raw)

    @unittest.skipUnless(safe_open is not None, 'Optional official safetensors/NumPy reader not installed')
    def test_official_reader_forward_header_and_shapes(self):
        self.make_source(forward=True); self.export(preserve_forward=True)
        with safe_open(self.output, framework='numpy') as reader:
            for name, shape in self.shapes.items(): self.assertEqual(reader.get_slice(name).get_shape(), shape)

    def test_single_file_kit_identity_and_commands(self):
        from segment_eval_kit import create, command
        self.export(); base = self.root / 'base'; base.mkdir(); (base / 'manifest.json').write_bytes(b'{}')
        kit = self.root / 'kit'; m = create(self.output, base, kit, 'synthetic', 5)
        self.assertEqual(m['checkpoint_kind'], 'single_safetensors')
        cmd = command(kit, 'cpu-load', self.output, base, ['--report', 'report.json'])
        self.assertIn(str(self.output), cmd); self.assertEqual(cmd[-2:], ['--report', 'report.json'])
        cmd = command(kit, 'serve', self.output, base, ['--max-chunks', '1'])
        self.assertEqual(cmd[cmd.index('--depth-mode') + 1], 'gt')
        self.output.write_bytes(self.output.read_bytes() + b'bad')
        with self.assertRaisesRegex(ValueError, 'checksum'): command(kit, 'cpu-load', self.output, base, [])

    def test_export_verify_cli_roundtrip(self):
        script = Path(__file__).with_name('single_compact_file.py')
        identity = ['--expected-run-id', 'synthetic', '--expected-step', '5']
        first = subprocess.run([sys.executable, '-B', str(script), 'export', '--source', str(self.source),
                                '--out', str(self.output), *identity], capture_output=True, text=True, check=True)
        second = subprocess.run([sys.executable, '-B', str(script), 'verify', '--checkpoint', str(self.output), *identity],
                                 capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(first.stdout), json.loads(second.stdout))


if __name__ == '__main__': unittest.main()
