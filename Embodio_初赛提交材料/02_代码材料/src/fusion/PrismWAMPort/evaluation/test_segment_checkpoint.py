"""CPU streamed slice, precision, segment and schedule rejection tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors import safe_open

from s1_split_v3 import write_shards
from s1_split import inference_state
from s1_logic import S1Config
from s1_port import resolve_segment_bounds, segment_residual
from segment_checkpoint import (FORMAT, adapter_shapes, check_inference, output_dtype,
                                tensors_from_shards, validate_index, verify_cast_reload,
                                check_execution, SOURCE_HASHES)
from full_checkpoint import tensor_spec, write_weights


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.values = {'prefix.flow.test': torch.linspace(-2, 2, 91).reshape(7, 13),
                       'projection.bias': torch.tensor([.123456789, -.400231, .8]),
                       'layers.0.gate': torch.tensor(.123456789)}
        self.index = write_shards(lambda p,n,v:torch.save(v,p/n), self.root, 'model', self.values, limit=40)
        self.expected = {n:list(v.shape) for n,v in self.values.items()}

    def test_streamed_multi_shard_cast_and_exact_reload(self):
        validate_index(self.index, self.expected)
        for precision in ('forward', 'masters'):
            names = sorted(self.expected)
            specs = {n:tensor_spec(self.values[n].to(output_dtype(n, precision))) for n in names}
            path = self.root / (precision + '.safetensors')
            write_weights(path, specs, tensors_from_shards(self.root, self.index, names, precision), format=FORMAT)
            verify_cast_reload(path, tensors_from_shards(self.root, self.index, names, precision))
            with safe_open(path, framework='pt') as reader:
                for name, source in self.values.items():
                    self.assertTrue(torch.equal(reader.get_tensor(name), source.to(output_dtype(name, precision))))
            self.assertEqual(specs['layers.0.gate']['dtype'], 'F32')

    def test_stream_reload_rejects_changed_byte(self):
        names = sorted(self.expected); precision = 'forward'
        specs = {n:tensor_spec(self.values[n].to(output_dtype(n, precision))) for n in names}
        path = self.root/'corrupt.safetensors'
        write_weights(path,specs,tensors_from_shards(self.root,self.index,names,precision),format=FORMAT)
        with path.open('r+b') as f:
            f.seek(-1,2); byte=f.read(1); f.seek(-1,2); f.write(bytes([byte[0]^1]))
        with self.assertRaisesRegex(ValueError,'equivalence'):
            verify_cast_reload(path,tensors_from_shards(self.root,self.index,names,precision))

    def test_missing_overlap_and_alias_rejected(self):
        for change in ('missing', 'overlap', 'alias', 'dtype', 'shape', 'path'):
            index = copy.deepcopy(self.index); item = index['tensors']['prefix.flow.test']
            if change == 'missing': item['pieces'].pop()
            if change == 'overlap': item['pieces'][1]['start'] -= 1
            if change == 'alias': index['tensors']['projection.bias']['pieces'] = item['pieces'][:1]
            if change == 'dtype': item['dtype'] = 'torch.bfloat16'
            if change == 'shape': item['shape'] = [91]
            if change == 'path': item['pieces'][0]['file'] = '../outside.pt'
            with self.assertRaises(ValueError): validate_index(index, self.expected)

    def test_missing_trained_prefix_is_rejected(self):
        index = copy.deepcopy(self.index); del index['tensors']['prefix.flow.test']
        with self.assertRaises(ValueError): validate_index(index, self.expected)

    def test_nonfinite_or_wrong_payload_keys_rejected(self):
        name = next(iter(self.index['files'])); original = torch.load(self.root/name, weights_only=True)
        for mode in ('nan', 'extra'):
            payload = {k:v.clone() for k,v in original.items()}
            if mode == 'nan': payload[next(iter(payload))][0] = float('nan')
            else: payload['foreign'] = torch.zeros(1)
            torch.save(payload, self.root/name)
            with self.assertRaises(ValueError): list(tensors_from_shards(self.root,self.index,sorted(self.expected),'forward'))

    def test_v3_saved_schedule_roundtrip(self):
        cfg = S1Config(**json.loads((Path(__file__).parents[4]/'configs/prism_fusion/v3.json').read_text())).as_dict()
        for step in (0,5,150,300,600):
            saved = inference_state(cfg,step); check_inference(saved,cfg,step)
            self.assertEqual(saved['gain'],.9)
            for key,value in [('gain',0.),('segment_rank',0),('anchor_action_scale',-1.)]:
                with self.assertRaises(ValueError):check_inference(dict(saved,**{key:value}),cfg,step)

    def test_segment_residual_actual_cast_equivalence(self):
        shapes = adapter_shapes(); self.assertEqual(len(shapes),46)
        bounds = resolve_segment_bounds(286,72,[('current_depth',8),('future_depth',8)])
        gen = torch.Generator().manual_seed(19)
        masters = {n:torch.randn(shape,generator=gen)*.01 for n,shape in shapes.items() if n.startswith('residual.')}
        index = write_shards(lambda p,n,v:torch.save(v,p/n), self.root,'model',masters,limit=16384)
        validate_index(index,{n:list(v.shape) for n,v in masters.items()})
        restored = dict(tensors_from_shards(self.root,index,sorted(masters),'forward'))
        x = torch.randn(1,286,1280,generator=gen).bfloat16()
        def apply(values):return segment_residual(x,bounds,*(values['residual.'+k].bfloat16() for k in ('scale','shift','down','up')))
        self.assertTrue(torch.equal(apply(masters),apply(restored)))

    def test_execution_transition_preserves_inference_source(self):
        original = dict(SOURCE_HASHES, **{'s1_optim.py': '0' * 64})
        candidate = dict(original, **{'s1_optim.py': '1' * 64})
        base = dict(run_id='run', provenance=dict(run_policy=dict(source_sha256=original)))
        source = dict(base_sha256='2' * 64, files={'runtime.pt': {'sha256': '3' * 64}})
        record = dict(runtime_sha256='3' * 64, plan=dict(format='s1_execution_transition_v1', purpose='formal',
            run_id='run', base_sha256='2' * 64, start_step=25, microbatch=6,
            candidate_source_sha256=candidate, changed_files=['s1_optim.py'], plan_sha256='4' * 64,
            parent_manifest_sha256='5' * 64, acceptance_sha256='6' * 64))
        check_execution(record, base, source, 30)
        for mode in ('run', 'source', 'runtime', 'missing_acceptance', 'future'):
            bad = copy.deepcopy(record)
            if mode == 'run': bad['plan']['run_id'] = 'other'
            if mode == 'source': bad['plan']['candidate_source_sha256']['adapter.py'] = '7' * 64
            if mode == 'runtime': bad['runtime_sha256'] = '8' * 64
            if mode == 'missing_acceptance': bad['plan']['acceptance_sha256'] = ''
            if mode == 'future': bad['plan']['start_step'] = 31
            with self.assertRaises(ValueError): check_execution(bad, base, source, 30)


if __name__ == '__main__':unittest.main()
