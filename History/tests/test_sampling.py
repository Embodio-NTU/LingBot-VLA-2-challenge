import json
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import numpy as np
from History.sampling import TaskWeightedSampler,AmbiguityWeightedSampler


class LoaderDataset:
    original = SimpleNamespace(repo_ids=['/data/focus','/data/other'],
        _datasets=[range(300),range(1700)])
    def __len__(self):return 2000
    def __getitem__(self,index):return index


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.weights = Path(self.directory.name)/'weights.json'
        self.weights.write_text(json.dumps(dict(version=1,policy='task_uniform_then_frame_uniform',
            default_weight=1, weights={'focus':3})))
        class Dataset:
            original = SimpleNamespace(repo_ids=['/data/focus','/data/other'],
                _datasets=[range(10000),range(90000)])
            def __len__(self):return 100000
        self.dataset = Dataset()

    def sampler(self,rank=0,**kwargs):
        return TaskWeightedSampler(self.dataset,weights_path=self.weights,
            num_replicas=8,rank=rank,seed=42,**kwargs)

    def test_task_weight_does_not_depend_on_trajectory_length(self):
        sampler = self.sampler()
        before = torch.get_rng_state().clone()
        indices,tasks = sampler.indices()
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertLess(abs(float((tasks==0).float().mean())-.75),.01)
        self.assertTrue(torch.equal(indices<10000,tasks==0))
        self.assertLess(int(indices.max()),100000)

    def test_paired_distributed_order_and_epoch_change(self):
        sampler = self.sampler()
        indices,_ = sampler.indices()
        for rank in range(8):
            history = self.sampler(rank)
            control = self.sampler(rank)
            self.assertEqual(list(history),list(control))
            self.assertEqual(list(history),indices[rank::8].tolist())
        sampler.set_epoch(1)
        self.assertFalse(torch.equal(indices,sampler.indices()[0]))

    def test_resume_cursor_contract_and_legacy_bootstrap(self):
        sampler = self.sampler()
        sampler.set_epoch(14)
        iterator = iter(sampler)
        for _ in range(73):next(iterator)
        state = sampler.state_dict()
        remaining = list(iterator)
        resumed = self.sampler()
        resumed.set_epoch(14)
        resumed.load_state_dict(state)
        self.assertEqual(list(resumed),remaining)
        with self.assertRaises(ValueError):
            self.sampler().load_state_dict({'yielded':73})
        bootstrap = self.sampler(allow_legacy_resume=True)
        bootstrap.set_epoch(14)
        bootstrap.load_state_dict({'yielded':73})
        self.assertEqual(list(bootstrap),remaining)
        config = json.loads(self.weights.read_text())
        config['weights']['focus']=2
        self.weights.write_text(json.dumps(config))
        changed=self.sampler();changed.set_epoch(14)
        with self.assertRaises(ValueError):changed.load_state_dict(state)

    def test_ambiguity_weighted_draws_pair_and_restore_without_changing_rng(self):
        sidecars=Path(self.directory.name)
        entries=[]
        for task,size,marked in [('focus',10000,5000),('other',90000,0)]:
            values=np.ones(size);values[:marked]=2.5
            path=sidecars/(task+'.weight.npy');np.save(path,values)
            entries.append(dict(task=task,weight_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        self.weights.write_text(json.dumps(dict(version=2,policy='ambiguity_frame_weighted',sidecars=str(sidecars),
            tasks=entries,manifest_sha256='clean_manifest')))
        def make(rank=0):
            return AmbiguityWeightedSampler(self.dataset,weights_path=self.weights,num_replicas=8,rank=rank,seed=42)
        before=torch.get_rng_state().clone()
        indices,_=make().indices()
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertLess(abs(float((indices<5000).float().mean())-12500/107500),.003)
        for rank in range(8):
            self.assertEqual(list(make(rank)),indices[rank::8].tolist())
        sampler=make(3);iterator=iter(sampler)
        for _ in range(37):next(iterator)
        state=sampler.state_dict();expected=list(iterator)
        resumed=make(3);resumed.load_state_dict(state)
        self.assertEqual(list(resumed),expected)
        values=np.load(sidecars/'focus.weight.npy');values[0]=1
        np.save(sidecars/'focus.weight.npy',values)
        with self.assertRaisesRegex(ValueError,'hash mismatch'):make()

    @unittest.skipUnless(importlib.util.find_spec('torchdata'), 'Requires production torchdata environment')
    def test_actual_stateful_loader_prefetch_restores_identical_batches(self):
        from torchdata.stateful_dataloader import StatefulDataLoader
        dataset = LoaderDataset()
        for workers in (0,2):
            def make_loader():
                sampler=TaskWeightedSampler(dataset,weights_path=self.weights,num_replicas=8,rank=2,seed=42)
                sampler.set_epoch(14)
                return StatefulDataLoader(dataset,batch_size=8,sampler=sampler,num_workers=workers)
            loader=make_loader()
            iterator=iter(loader)
            for _ in range(9):next(iterator)
            state=loader.state_dict()
            expected=torch.cat(list(iterator))
            restored=make_loader()
            restored.load_state_dict(state)
            observed=torch.cat(list(restored))
            self.assertTrue(torch.equal(expected,observed))


if __name__ == '__main__':
    unittest.main()
