"""Small CPU integrity tests; real checkpoint reconstruction is an export gate."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import checkpoint_tearer as tear
from full_checkpoint import digest, tensor_spec, write_json, write_weights


class TearerIntegrity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'provenance').mkdir()
        self.values = {f'prefix.flow.layer_{i}': torch.tensor([i / 7], dtype=torch.bfloat16)
                       for i in range(721)}
        specs = {k: tensor_spec(v) for k, v in self.values.items()}
        hashes = write_weights(self.root / 'model.safetensors', specs, self.values.items(), format=tear.FORMAT)
        prefix = dict(retained=[dict(key='model.' + k.removeprefix('prefix.flow.'), shape=[1]) for k in self.values])
        write_json(self.root / 'provenance/prefix_manifest.json', prefix)
        prefix_hash = digest(self.root / 'provenance/prefix_manifest.json')
        self.patch_hash = patch.object(tear, 'PREFIX_HASH', prefix_hash)
        self.patch_count = patch.object(tear, 'PARAMETERS', 721)
        self.patch_hash.start(); self.patch_count.start()
        parent = dict(run_id=tear.ADAPTER_RUN, step=500, manifest_sha256='parent')
        base = dict(format=tear.VLM_SCHEMA, run_id='test-run', provenance=dict(parent=parent,
                    run_policy=dict(source_commit='test-commit', purpose='formal',
                                    objective='demonstration_action_flow_only',
                                    parent_manifest_sha256='parent', prefix_manifest_sha256=prefix_hash)))
        write_json(self.root / 'provenance/base.json', base)
        source = dict(format=tear.VLM_SCHEMA, run_id='test-run', step=600,
                      base_sha256=digest(self.root / 'provenance/base.json'))
        write_json(self.root / 'provenance/checkpoint_manifest.json', source)
        write_json(self.root / 'provenance/checkpoint_COMPLETE.json',
                   dict(manifest_sha256=digest(self.root / 'provenance/checkpoint_manifest.json')))
        self.manifest = dict(format=tear.FORMAT, source_schema=tear.VLM_SCHEMA, run_id='test-run', step=600,
                             training_commit='test-commit', standalone=False, optimizer_included=False,
                             rng_included=False, parent=parent,
                             tensors={k:dict(v,sha256=hashes[k]) for k,v in specs.items()})
        self.seal()

    def tearDown(self):
        self.patch_hash.stop(); self.patch_count.stop(); self.tmp.cleanup()

    def seal(self):
        self.manifest['files'] = {str(p.relative_to(self.root)):dict(bytes=p.stat().st_size,sha256=digest(p))
                                 for p in self.root.rglob('*') if p.is_file()
                                 and p.name not in ('manifest.json','COMPLETE.json')}
        # Nested provenance manifests are included too.
        for name in ('provenance/checkpoint_manifest.json','provenance/checkpoint_COMPLETE.json'):
            p=self.root/name; self.manifest['files'][name]=dict(bytes=p.stat().st_size,sha256=digest(p))
        (self.root/'manifest.json').write_text(json.dumps(self.manifest))
        (self.root/'COMPLETE.json').write_text(json.dumps(dict(manifest_sha256=digest(self.root/'manifest.json'))))

    def load(self, run='test-run'):
        return tear.TornCheckpoint(self.root, expected_run_id=run, expected_step=600)

    def test_roundtrip_exact_bf16_and_explicit_dependency(self):
        loaded=self.load()
        for name,value in self.values.items():
            self.assertTrue(torch.equal(loaded.tensor(name).view(torch.uint16),value.view(torch.uint16)))
        with self.assertRaisesRegex(ValueError,'explicit --frozen-base'):
            tear.open_inference_checkpoint(self.root,expected_run_id='test-run',expected_step=600)

    def test_wrong_run_and_partial_marker(self):
        with self.assertRaisesRegex(ValueError,'Wrong run'):
            self.load('old-run700')
        (self.root/'COMPLETE.json').write_text('{"manifest_sha256":"wrong"}')
        with self.assertRaisesRegex(ValueError,'Partial'):
            self.load()

    def test_missing_key_and_training_state_file(self):
        self.manifest['tensors'].pop(next(iter(self.values))); self.seal()
        with self.assertRaisesRegex(ValueError,'Incomplete VLM'):
            self.load()
        (self.root/'optim_0.pt').write_bytes(b'unexpected')
        with self.assertRaisesRegex(ValueError,'inventory'):
            self.load()

    def test_corrupt_bytes(self):
        with (self.root/'model.safetensors').open('r+b') as f:
            f.seek(-2,2); f.write(b'xx')
        with self.assertRaisesRegex(ValueError,'file mismatch'):
            self.load()

    def test_existing_adapter_may_reference_frozen_star_parameters(self):
        loaded=self.load()
        prefix=torch.nn.Module(); prefix.flow=torch.nn.Module()
        for key in self.values:
            prefix.flow.register_parameter(key.removeprefix('prefix.flow.'),
                                           torch.nn.Parameter(torch.zeros(1,dtype=torch.bfloat16)))
        adapter=torch.nn.Module(); adapter.lora_bound=1.
        adapter.register_parameter('learned',torch.nn.Parameter(torch.ones(1,dtype=torch.bfloat16)))
        adapter.register_parameter('frozen_star',torch.nn.Parameter(torch.ones(1),requires_grad=False))
        from full_checkpoint import tensor_digest
        value=adapter.learned.detach()
        loaded.manifest['frozen_bridge_tensors']={'learned':dict(tensor_spec(value),sha256=tensor_digest(value))}
        with patch.object(tear,'bridge_shapes',return_value={'learned':[1]}), \
             patch.dict('sys.modules',{'prefix':SimpleNamespace(clear_visual_cache=lambda flow:None)}):
            loaded.load_into_existing(prefix,adapter)
            for key,value in self.values.items():
                self.assertTrue(torch.equal(prefix.state_dict()[key.removeprefix('prefix.')],value))
            with torch.no_grad(): adapter.learned.fill_(2)
            with self.assertRaisesRegex(ValueError,'Wrong frozen parent500 bridge'):
                loaded.load_into_existing(prefix,adapter)

    def test_stream_writer_rejects_nonfinite(self):
        value=torch.tensor([float('nan')],dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            write_weights(self.root/'bad.safetensors',{'x':tensor_spec(value)},[('x',value)],format=tear.FORMAT)


if __name__=='__main__': unittest.main()
