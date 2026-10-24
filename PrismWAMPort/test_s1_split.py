"""CPU roundtrip, corruption, gain and warm-start tests; no training fixtures."""
import copy
import json
import shutil
import torch
from s1_elastic import CheckpointStore, GlobalSampler, atomic_json
from s1_logic import S1Config, sha256
from s1_port_policy import validate_limits
from s1_split import FORMAT, inference_state, restore_initialization
from s1_export_snapshot import export
def config():
    return S1Config(topology='convex_replace_v2', total_updates=600, warmup_updates=50,
                    gate_target=.9, gate_ramp_updates=150, gate_offset=.1,
                    lambda_depth=0., lambda_action=1., anchor_depth=.5, anchor_action=.5)
def sample_state(step):
    c = config().as_dict()
    master = {'projection.weight': torch.full((1280, 2560), .125),
              'projection.bias': torch.zeros(1280)}
    master.update({f'layers.{i}.gate': torch.tensor(i*.001) for i in range(40)})
    optimizer = torch.optim.AdamW([torch.nn.Parameter(v.clone()) for v in master.values()], lr=1e-4)
    adam = optimizer.state_dict()
    if step:
        for i, v in enumerate(master.values()):
            adam['state'][i] = {'step': torch.tensor(float(step)),
                                'exp_avg': torch.full_like(v, .001),
                                'exp_avg_sq': torch.full_like(v, .002)}
    sampler = GlobalSampler(2053, c['seed'])
    for _ in range(step):
        sampler.next_update()
    return {'optim': {'master': master, 'optimizer': adam, 'update': step,
                      'microstep': 0, 'config': c}, 'sampler': sampler.state_dict(),
            'augmentation': 'per-global-ordinal-v1'}
def build(tmp_path, step=5):
    store = CheckpointStore(tmp_path/'run', create=True, checkpoint_format=FORMAT)
    receipt=tmp_path/'calibration.json';receipt.write_text('{"synthetic":true}')
    policy={'calibration_receipt':str(receipt),'calibration_receipt_sha256':sha256(receipt)}
    atomic_json(store.root/'run_policy.json',policy)
    store.set_base({'config': config().as_dict(), 'source': {},'run_policy':policy,
                    'frozen_loaded_weights_sha256':'a'*64,
                    'data_manifest':{'sha256':'b'*64},'prefix_manifest':{'sha256':'c'*64}})
    state = sample_state(step); pending = store.begin(step, 2)
    store.write_state(pending, state)
    for rank in range(2):
        store.write(pending, f'rng_{rank}.pt', {'torch': torch.get_rng_state()})
    return store, store.commit(pending), state
def equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b): equal(x, y)
    else:
        assert a == b

import tempfile
import unittest
from pathlib import Path

class SplitTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.tmp_path=Path(self.temp.name)
    def tearDown(self):
        self.temp.cleanup()

    def test_warm_start_preserves_fp32_source_and_fresh_gates(self):
        from s1_elastic import ElasticOptimizer
        from s1_split import initialize_projection_masters
        named={'projection.weight':torch.nn.Parameter(torch.zeros(2,3,dtype=torch.bfloat16)),
               'projection.bias':torch.nn.Parameter(torch.zeros(2,dtype=torch.bfloat16)),
               'layers.0.gate':torch.nn.Parameter(torch.tensor(0.))}
        optim=ElasticOptimizer(named,config(),0,1)
        source={'projection.weight':torch.full((2,3),.123456789),
                'projection.bias':torch.full((2,),.234567891)}
        initialize_projection_masters(optim,source)
        for name,value in source.items():
            self.assertTrue(torch.equal(optim.master[name],value))
            self.assertTrue(torch.equal(named[name],value.bfloat16()))
            self.assertFalse(torch.equal(value,value.bfloat16().float()))
        self.assertEqual(float(optim.master['layers.0.gate']),0.)
        self.assertFalse(optim.optimizer.state)
        optim.update=5
        with self.assertRaisesRegex(ValueError,'fresh'):
            initialize_projection_masters(optim,source)

    def test_remote_bundle_restore_preserves_bytes_and_next_adam_update(self):
        from s1_split_bundle import create_base,stage_checkpoint,restore
        store,cp,source=build(self.tmp_path)
        base=self.tmp_path/'shared_base';transport=self.tmp_path/'transport'
        create_base(store.root,base,{'synthetic':{'uri':'https://example.invalid/weights','sha256':'a'*64}})
        stage_checkpoint(store.root,cp,transport)
        report=restore(base,transport,self.tmp_path/'restored')
        recovered=CheckpointStore(self.tmp_path/'restored')
        restored=recovered.read_state(recovered.latest())
        self.assertEqual(report['manifest_sha256'],sha256(cp/'manifest.json'))
        self.assertFalse(report['frozen_weights_included'])
        results=[]
        for state in (source,restored):
            parameters=[torch.nn.Parameter(v.clone()) for v in state['optim']['master'].values()]
            adam=torch.optim.AdamW(parameters);adam.load_state_dict(state['optim']['optimizer'])
            for group in adam.param_groups:group['lr']=config().lr_for_update(5)
            for parameter in parameters:parameter.grad=torch.full_like(parameter,.003)
            adam.step();results.append([p.detach() for p in parameters])
        equal(results[0],results[1])
        with self.assertRaises(FileExistsError):restore(base,transport,self.tmp_path/'restored')

    def test_missing_remote_moments_and_missing_marker_fail_closed(self):
        from s1_split_bundle import create_base,stage_checkpoint,restore
        store,cp,_=build(self.tmp_path)
        base=self.tmp_path/'base';out=self.tmp_path/'bundle'
        create_base(store.root,base,{'synthetic':{'uri':'https://example.invalid/w','sha256':'a'*64}})
        stage_checkpoint(store.root,cp,out)
        (out/'COMPLETE.json').unlink()
        with self.assertRaises(FileNotFoundError):restore(base,out,self.tmp_path/'restored')
        self.assertFalse((self.tmp_path/'restored').exists())

    def test_split_exact_master_moments_sampler_roundtrip(self):
        store, cp, source = build(self.tmp_path)
        restored = store.read_state(cp)
        equal(source, {k: v for k, v in restored.items() if k != 'inference'})
        assert restored['inference']['gain'] == .9*(5/150)
        assert not (cp/'state.pt').exists()
        assert (cp/'adapter.pt').stat().st_size < 14_000_000
        assert sum(p.stat().st_size for p in cp.iterdir()) < 41_000_000

    def test_export_preserves_boundary_gain_and_exact_weights(self):
        for step in [0,5,100,150,600]:
            with self.subTest(step=step):
                root=self.tmp_path/str(step);root.mkdir()
                store, cp, source = build(root, step)
                out = root/'snapshot'; export(store, cp, out)
                from evaluation.verify_snapshot import verify_snapshot
                payload, report = verify_snapshot(out, committed=cp)
                equal(payload['adapter'], source['optim']['master'])
                assert payload['gain'] == inference_state(config().as_dict(), step)['gain']
                assert report['exact_source_master_match']
                assert not payload['provenance']['optimizer_included']

    def test_missing_optimizer_is_not_resumable(self):
        store, cp, _ = build(self.tmp_path)
        (cp/'optimizer.pt').unlink()
        with self.assertRaises((ValueError, FileNotFoundError)): store.read_state(cp)

    def test_corrupt_payload_is_rejected(self):
        store, cp, _ = build(self.tmp_path)
        with (cp/'runtime.pt').open('ab') as f: f.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'checksum'): store.read_state(cp)

    def test_resealed_wrong_gain_still_rejected(self):
        store, cp, _ = build(self.tmp_path, 100)
        for name in ('adapter.pt', 'runtime.pt'):
            data = torch.load(cp/name, weights_only=False); data['inference']['gain'] = .9
            torch.save(data, cp/name)
        manifest = json.loads((cp/'manifest.json').read_text())
        for name in ('adapter.pt', 'runtime.pt'):
            manifest['files'][name] = {'bytes': (cp/name).stat().st_size, 'sha256': sha256(cp/name)}
        atomic_json(cp/'manifest.json', manifest)
        atomic_json(cp/'COMPLETE.json', {'manifest_sha256': sha256(cp/'manifest.json')})
        with self.assertRaisesRegex(ValueError, 'gain'): store.read_state(cp)

    def test_named_adam_mapping_cannot_change(self):
        store, cp, _ = build(self.tmp_path)
        data = torch.load(cp/'optimizer.pt', weights_only=True)
        data['parameter_names'].reverse(); torch.save(data, cp/'optimizer.pt')
        manifest = json.loads((cp/'manifest.json').read_text())
        manifest['files']['optimizer.pt'] = {'bytes': (cp/'optimizer.pt').stat().st_size,
                                           'sha256': sha256(cp/'optimizer.pt')}
        atomic_json(cp/'manifest.json', manifest)
        atomic_json(cp/'COMPLETE.json', {'manifest_sha256': sha256(cp/'manifest.json')})
        with self.assertRaisesRegex(ValueError, 'mapping'): store.read_state(cp)

    def test_warm_start_lineage_survives_without_reapplication(self):
        store = CheckpointStore(self.tmp_path/'run', create=True, checkpoint_format=FORMAT)
        initial = {'config': config().as_dict(), 'init_from': {'sha256':'a'*64, 'source': {'step':190}}}
        store.set_base(initial); base = json.loads((store.root/'base.json').read_text())
        resumed = restore_initialization({'config': config().as_dict()}, base, resume=True)
        store.set_base(resumed)
        with self.assertRaisesRegex(ValueError, 'reapply'):
            restore_initialization(initial, base, resume=True)
        altered = copy.deepcopy(resumed); altered['config']['lr'] *= 2
        with self.assertRaisesRegex(ValueError, 'Immutable'): store.set_base(altered)

    def test_resource_limits_and_objective(self):
        validate_limits(config(), 'validation', 4, 5)
        validate_limits(config(), 'formal', 8, 600)
        for purpose, world, updates in [('validation',5,5), ('formal',9,600), ('validation',4,15)]:
            with self.assertRaises(ValueError): validate_limits(config(), purpose, world, updates)
        from dataclasses import replace
        with self.assertRaises(ValueError):
            validate_limits(replace(config(),anchor_depth=0.), 'formal',8,600)

if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
