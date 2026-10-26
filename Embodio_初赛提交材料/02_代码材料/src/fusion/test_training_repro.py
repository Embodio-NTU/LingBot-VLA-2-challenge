"""Small CPU contracts only: no real checkpoint, environment or GPU access."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE/'PrismWAMPort'), str(HERE/'PrismWAMPort/evaluation')]
import training_identity as identity
import export_checkpoint
import test_single_compact_file as fixtures


class IdentityTests(unittest.TestCase):
    def payload(self):
        return dict(source=dict(run_id=identity.PROJECTION_RUN, step=500, topology='lora_residual_v1',
            state_sha256=identity.PROJECTION_STATE,
            config={'topology': 'lora_residual_v1'}),
            tensors={'projection.weight': None, 'projection.bias': None})

    def test_original500_and_explicit_method_identity(self):
        p = self.payload()
        self.assertEqual(identity.check_initializer(p, 'v2')['source_step'], 500)
        legacy=copy.deepcopy(p); legacy['projection']=legacy.pop('tensors'); del legacy['source']['topology']
        self.assertEqual(identity.check_initializer(legacy,'v2')['source_step'],500)
        p['source']['step'] = 190
        with self.assertRaisesRegex(ValueError, 'checkpoint500'): identity.check_initializer(p, 'v2')
        p = self.payload(); p['source']['run_id'] = 'new-run'
        with self.assertRaisesRegex(ValueError, 'historical'): identity.check_initializer(p, 'v2')
        with self.assertRaisesRegex(ValueError, 'pinned'):
            identity.check_initializer(p, 'v2', 'method', 'new-run')
        # New V2 runs are accepted for V3 only with explicit identity/config.
        p = dict(source=dict(run_id='new-v2', step=405, topology='convex_replace_v2',
            config=json.loads((identity.CODE/'configs/prism_fusion/v2.json').read_text())),
            tensors={k: None for k in ['projection.weight', 'projection.bias',
                                      *[f'layers.{i}.gate' for i in range(40)]]})
        with self.assertRaisesRegex(ValueError, 'explicit'):
            identity.check_initializer(p, 'v3', 'method')
        identity.check_initializer(p, 'v3', 'method', 'new-v2')
        p['source']['config']['total_updates'] = 500
        with self.assertRaisesRegex(ValueError, 'config'):
            identity.check_initializer(p, 'v3', 'method', 'new-v2')

    def test_historical_file_bytes_are_pinned_before_loading(self):
        import torch
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'projection.pt'
            torch.save(self.payload(), p)
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                identity.check_initializer_file(p, 'v2')
            with patch.object(identity, 'PROJECTION_FILE', identity.digest(p)):
                self.assertEqual(identity.check_initializer_file(p, 'v2')['inherited_tensors'], 2)


    def test_prefix_pin_ignores_paths_but_rejects_tensor_change(self):
        fields = ['key', 'shape', 'source_dtype', 'source_sha256', 'runtime_dtype', 'runtime_sha256']
        row = dict(key='weight', shape=[1], source_dtype='torch.float32', source_sha256='1'*64,
                   runtime_dtype='torch.bfloat16', runtime_sha256='2'*64)
        digest = hashlib.sha256(json.dumps([row], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as d, patch.object(identity, 'CODE', Path(d)):
            p=Path(d)/'assets/prism_fusion';p.mkdir(parents=True)
            (p/'prefix10500.identity.json').write_text(json.dumps(dict(tensor_identity_fields=fields,
                retained_count=1, tensor_identity_sha256=digest)))
            identity.check_prefix(dict(retained=[dict(row, file='moved.safetensors')]))
            with self.assertRaisesRegex(ValueError, '10500'):
                identity.check_prefix(dict(retained=[dict(row, runtime_sha256='3'*64)]))

    def test_explicit_initialization_and_resume_without_training(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'env/bin').mkdir(parents=True)
            executable=root/'env/bin/python'
            executable.write_text('#!'+sys.executable+'\nimport json,os,sys\n'
                'with open(os.environ["CALLS"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n')
            executable.chmod(0o755)
            env={k:v for k,v in os.environ.items() if not k.startswith('FUSION_')}
            env.update(FUSION_ENV=str(root/'env'),FUSION_RUNTIME=str(root/'runtime'),
                FUSION_MANIFEST=str(root/'manifest'),FUSION_CALIBRATION=str(root/'calibration'),
                FUSION_OUT=str(root/'output'),FUSION_LOCK_ROOT=str(root/'locks'),FUSION_MAX_SECONDS='60',
                CALLS=str(root/'calls'))
            def run(args, overrides=None, valid=True):
                (root/'calls').write_text('')
                result=subprocess.run(['bash',str(HERE/'train.sh'),*args],env=dict(env,**(overrides or {})),capture_output=True)
                calls=[json.loads(l) for l in (root/'calls').read_text().splitlines()]
                if valid:self.assertEqual(result.returncode,0,result.stderr.decode())
                else:
                    self.assertNotEqual(result.returncode,0)
                    self.assertEqual(calls,[], 'Invalid combination reached Python')
                return calls
            calls=run(['v2','--init','random'])
            self.assertEqual(len(calls),1)
            self.assertNotIn('--init-from',calls[0])
            self.assertEqual(calls[0][calls[0].index('--updates')+1],'405')
            calls=run(['v2','--init','historical-projection'],{'FUSION_V2_INIT':str(root/'projection.pt')})
            self.assertIn('initializer',calls[0]); self.assertIn('--init-from',calls[-1])
            self.assertEqual(calls[0][calls[0].index('--mode')+1],'historical')
            calls=run(['v3'],{'FUSION_V2_RUN':str(root/'v2'),'FUSION_LINEAGE_MODE':'method','FUSION_INIT_SOURCE_RUN':'new-v2'})
            self.assertIn('checkpoint_00000405',calls[0]); self.assertIn('new-v2',calls[1])
            self.assertEqual(calls[-1][calls[-1].index('--updates')+1],'500')
            calls=run(['v3','--resume'],{'FUSION_EXECUTION_PLAN':str(root/'plan')})
            self.assertIn('--execution-plan',calls[-1]); self.assertNotIn('--init-from',calls[-1])
            run(['v2','--resume'])
            for args,overrides in [
                (['v2'],{}), (['v1'],{}), (['v2','--init','unknown'],{}),
                (['v2','--init','historical-projection'],{}),
                (['v2','--init','historical-projection'],{'FUSION_V2_INIT':'asset','FUSION_LINEAGE_MODE':'method'}),
                (['v2','--init','historical-projection'],{'FUSION_V2_INIT':'asset','FUSION_INIT_SOURCE_RUN':'other'}),
                (['v2','--init','random'],{'FUSION_V2_INIT':'projection.pt'}),
                (['v2','--init','random'],{'FUSION_LINEAGE_MODE':'method'}),
                (['v2','--init','random'],{'FUSION_INIT_SOURCE_RUN':'source'}),
                (['v2','--init','random'],{'FUSION_V2_RUN':'v2'}),
                (['v2','--init','random','--init','random'],{}),
                (['v2','--init','random','--resume'],{}),
                (['v2','--resume'],{'FUSION_V2_INIT':'projection.pt'}),
                (['v3','--init','random'],{'FUSION_V2_RUN':'v2'}),
                (['v3'],{'FUSION_V2_RUN':'v2','FUSION_V2_INIT':'projection.pt'}),
                (['v3'],{'FUSION_V2_RUN':'v2','FUSION_EXECUTION_PLAN':'plan'}),
                (['v3','--resume'],{'FUSION_V2_RUN':'v2'}),
            ]:
                with self.subTest(args=args,env=overrides):run(args,overrides,valid=False)


class ExportDependencyTests(unittest.TestCase):
    def test_retained_architecture_and_frozen_base_checks(self):
        import segment_dependencies as deps
        inventory = deps.active_inventory({'retained': [
            {'key': 'model.weight', 'shape': [2]},
            {'key': 'model.input_perturbation.weight', 'shape': [1]}]})
        self.assertEqual(inventory, {'prefix.flow.weight': [2]})
        self.assertEqual(len(deps.shapes()), 42)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root/'manifest.json').write_text('{}')
            with self.assertRaises(ValueError): deps.frozen_base(root)
            with patch.object(deps, 'BASE_HASH', deps.digest(root/'manifest.json')), \
                    patch.object(deps, 'FullCheckpoint') as loader:
                deps.frozen_base(root)
                loader.assert_called_once_with(root.resolve(), expected_run_id=deps.BASE_RUN, expected_step=500)

    def test_local_transport_binding_and_corruption_rejection(self):
        import s1_v3_transport as transport
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); checkpoint = root/'checkpoint'; checkpoint.mkdir()
            base = root/'base'; base.mkdir()
            def write(path, value): path.write_text(json.dumps(value, sort_keys=True))
            def receipt(path): return dict(bytes=path.stat().st_size, sha256=identity.digest(path))
            write(base/'calibration_completion.json', {'synthetic': True})
            policy = dict(calibration_receipt_sha256=identity.digest(base/'calibration_completion.json'))
            write(base/'run_policy.json', policy)
            write(base/'base.json', dict(run_id='test', provenance=dict(run_policy=policy)))
            write(base/'owner.json', dict(run_id='test', format=transport.FORMAT))
            for name in ('frozen_assets.json', 'recovery_requirements.json'): write(base/name, {})
            transport.seal(base, 'base_manifest.json', 'BASE_COMPLETE.json', dict(
                format='port_v3_shared_base_v1', run_id='test', base_sha256=identity.digest(base/'base.json')))
            write(checkpoint/transport.INDEX, dict(model=dict(files={'model_00000.pt': ['weight']})))
            (checkpoint/'runtime.pt').write_bytes(b'synthetic-runtime')
            (checkpoint/'model_00000.pt').write_bytes(b'synthetic-model')
            manifest = dict(format=transport.FORMAT, run_id='test', step=500,
                base_sha256=identity.digest(base/'base.json'),
                files={p.name: receipt(p) for p in checkpoint.iterdir()})
            write(checkpoint/'manifest.json', manifest)
            write(checkpoint/'COMPLETE.json', dict(manifest_sha256=identity.digest(checkpoint/'manifest.json')))
            with patch.object(transport, 'CheckpointStore') as store:
                store.return_value.format = transport.FORMAT
                store.return_value.run_id = 'test'
                store.return_value.verify.return_value = manifest
                transport.stage(root, checkpoint, root/'shards')
            checked, _ = transport.verify(base, root/'shards')
            self.assertEqual(checked['step'], 500)
            self.assertFalse(checked['optimizer_included'])
            (root/'shards/model_00000.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'mismatch'): transport.verify(base, root/'shards')


class ExportContractTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)
        self.fixture = fixtures.SingleFileTests('runTest'); self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        # Full 721+46 namespace count, deliberately tiny tensor shapes.
        names = [f'prefix.flow.synthetic{i}' for i in range(721)]
        names += ['projection.weight', 'projection.bias'] + [f'layers.{i}.gate' for i in range(40)]
        names += ['residual.scale', 'residual.shift', 'residual.down', 'residual.up']
        import struct
        f.raw = {n: struct.pack('<f', (i-100)/1003) for i,n in enumerate(names)}
        f.shapes = {n: [1] for n in names}; f.make_source()
        from s1_split_v3 import write_shards
        from segment_checkpoint import tensors_from_shards, validate_index, verify_cast_reload, FORMAT
        from full_checkpoint import write_weights, tensor_spec
        self.values = {n: torch.tensor(struct.unpack('<f', raw), dtype=torch.float32) for n,raw in f.raw.items()}
        shards = f.root/'training-shards'; shards.mkdir()
        index = write_shards(lambda p,n,v: torch.save(v,p/n), shards, 'model', self.values, limit=128)
        validate_index(index, f.shapes)
        (f.source/'model.safetensors').unlink()
        write_weights(f.source/'model.safetensors', {n:tensor_spec(self.values[n]) for n in sorted(self.values)},
                      tensors_from_shards(shards,index,sorted(self.values),'masters'), format=FORMAT)
        verify_cast_reload(f.source/'model.safetensors', tensors_from_shards(shards,index,sorted(self.values),'masters'))
        m=json.loads((f.source/'manifest.json').read_text())
        m['forward_precision']='BF16_except_40_FP32_gates'
        data=(f.source/'model.safetensors').read_bytes()
        m['files']['model.safetensors']=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        data=fixtures.encode(m); (f.source/'manifest.json').write_bytes(data)
        (f.source/'COMPLETE.json').write_bytes(fixtures.encode(dict(manifest_sha256=hashlib.sha256(data).hexdigest())))
        self.out=f.root/'published'
        export_checkpoint.publish(f.source,self.out,'synthetic',5)
        spec=importlib.util.spec_from_file_location('submission_snapshot',HERE/'evaluation/verify_snapshot.py')
        self.loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.loader)

    def test_shards_to_single_to_submission_loader_preserves_every_fp32_value(self):
        import torch
        payload, receipt=self.loader.verify_snapshot(self.out/'model.safetensors',HERE/'PrismWAMPort',
                                                     dict(run_id='synthetic',step=5))
        restored={**{'prefix.'+k:v for k,v in payload['prefix'].items()},**payload['adapter']}
        self.assertEqual(receipt['tensors'],767)
        for name,value in self.values.items(): self.assertTrue(torch.equal(value,restored[name]),name)
        class Prefix:
            def trainable_named(self):return {n:torch.nn.Parameter(torch.zeros_like(v)) for n,v in payload['prefix'].items()}
        self.assertEqual(self.loader.load_into_prefix(Prefix(),payload)['tensors_loaded'],721)

    def test_wrong_identity_corruption_and_overwrite_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'run identity'):
            self.loader.verify_snapshot(self.out/'model.safetensors',committed=dict(run_id='wrong'))
        with self.assertRaises(FileExistsError):export_checkpoint.publish(self.fixture.source,self.out,'synthetic',5)
        path=self.out/'model.safetensors'
        with path.open('r+b') as f:
            f.seek(-1,2); b=f.read(1); f.seek(-1,2); f.write(bytes([b[0]^1]))
        with self.assertRaises(ValueError):self.loader.verify_snapshot(path)


if __name__ == '__main__': unittest.main()
