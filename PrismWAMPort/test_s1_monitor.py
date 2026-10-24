import unittest
from types import SimpleNamespace
import torch
from s1_cache import TextCache
from s1_logic import S1Config
from s1_monitor import evaluate,validation_indices
from s1_port import TOPOLOGY_V1,GateControl


class MonitorTests(unittest.TestCase):
    def test_nonfinite_loss_rejected_before_accumulation(self):
        from s1_optim import MasterOptimizer
        value=torch.nn.Parameter(torch.ones(1))
        optimizer=MasterOptimizer({'value':value},S1Config())
        with self.assertRaisesRegex(RuntimeError,'Nonfinite training loss'):
            optimizer.backward(value.sum()+float('inf'))
        self.assertEqual(optimizer.microstep,0)
        self.assertIsNone(value.grad)

    def test_cache_byte_limit_lru_detached(self):
        cache=TextCache(24)
        value=torch.ones(2,requires_grad=True)
        cache.put('a',(value,));cache.put('b',(value,));cache.put('c',(value,))
        self.assertIsNotNone(cache.get('a'))
        cache.put('d',(value,))
        self.assertIsNone(cache.get('b'));self.assertEqual(cache.bytes,24)
        self.assertFalse(cache.get('a')[0].requires_grad)
        self.assertEqual(cache.get('a')[0].device.type,'cpu')
        oversized=cache.put('large',(torch.ones(20),))
        self.assertIsNone(cache.get('large'));self.assertEqual(cache.bytes,24)
        self.assertEqual(oversized[0].numel(),20)
        cache.put('a',(torch.ones(1),));self.assertEqual(cache.bytes,20)

    def test_task_balanced_indices(self):
        data=SimpleNamespace(records=[dict(task='a',length=4),dict(task='a',length=3),dict(task='b',length=2)],
            index=[(r,t) for r,n in enumerate((4,3,2)) for t in range(n)])
        self.assertEqual(validation_indices(data),[2,8])

    def test_validation_restores_rng_gates_and_pairs_noise(self):
        class Data:
            records=[dict(task='a',length=1)];index=[(0,0)]
            def get(self,i,gen,photo,style):return dict(identity=['a',0,0])
        class Adapter(GateControl):
            # The real gate surface, not a stub of it: only the 40 prismwam
            # cross-attention blocks are replaced by one fake layer.
            topology=TOPOLOGY_V1;gain=0.
            def __init__(self):
                self.layers=[SimpleNamespace(theta=torch.nn.Parameter(torch.tensor(.2)),
                    effective_gain=lambda:.5*torch.tanh(self.layers[0].theta.float()))]
        class Runtime:
            adapter=Adapter()
            def encode(self,sample,gen,decisions,config):
                return torch.rand((),generator=gen)+torch.rand(()),decisions
            def loss(self,encoded,report_anchor=False):
                x,decisions=encoded
                depth=x-self.adapter.layers[0].theta+decisions['clip'].float().sum()
                # Deviation from original Star grows with the live gate.
                anchor=[self.adapter.layers[0].theta*0,self.adapter.layers[0].theta*3] if report_anchor else []
                return depth+x,[depth,x,*anchor]
        runtime=Runtime();rng=torch.get_rng_state().clone();gate=runtime.adapter.layers[0].theta.clone()
        result=evaluate(runtime,Data(),S1Config())
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(torch.equal(gate,runtime.adapter.layers[0].theta))
        self.assertIsNone(runtime.adapter.layers[0].theta.grad)
        self.assertEqual(len(result['cases']),4)
        for row in result['paired_vlm_loss_deltas']:
            self.assertAlmostEqual(row['depth_loss_off_minus_on'],.2,places=6)
            self.assertEqual(row['action_loss_off_minus_on'],0.)
        self.assertTrue(all(len(c['losses'])==2 and len(c['star_deviation'])==2 for c in result['cases']))
        # Selection metric uses the deployed case only: gate on, CLIP kept.
        self.assertAlmostEqual(result['star_action_deviation_mean'],.6,places=6)
        self.assertFalse(result['scientific_auto_stop'])


if __name__=='__main__':unittest.main()
