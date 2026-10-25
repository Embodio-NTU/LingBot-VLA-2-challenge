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
            # One task, so the instruction probe has nothing to swap with. Real
            # records always carry 'instruction' (s1_data.CleanWindows), and
            # swapped_instructions reads it off every record before pairing.
            records=[dict(task='a',length=1,instruction='pick up the block')];index=[(0,0)]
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
        # A single-task split cannot swap instructions. Reported as None, never
        # as 0.0, so "not measured" does not read as "measured and collapsed".
        self.assertEqual(result['swapped_instruction_windows'],0)
        self.assertIsNone(result['swapped_instruction_action_loss_delta'])
        self.assertIsNone(result['swapped_instruction_depth_loss_delta'])

    def test_instruction_pairing_is_cyclic_and_world_independent(self):
        from s1_monitor import swapped_instructions
        data=SimpleNamespace(records=[dict(task='b',instruction='B'),dict(task='a',instruction='A'),
                                      dict(task='c',instruction='C'),dict(task='a',instruction='A')])
        # Sorted task order, each task paired with the NEXT one's instruction.
        self.assertEqual(swapped_instructions(data),{'a':'B','b':'C','c':'A'})
        # No task is ever paired with its own instruction.
        self.assertFalse(any(swapped_instructions(data)[r['task']]==r['instruction'] for r in data.records))
        self.assertEqual(swapped_instructions(SimpleNamespace(records=data.records[:1])),{})

    def test_instruction_probe_reports_the_language_grounding_delta(self):
        """The v3 tripwire: swap only the VLM payload's instruction, keep everything else.

        The fake `encoded` mirrors the real one -- (hidden, mask, targets) built
        from the TRUE instruction -- so the probe's substitution of hidden/mask
        alone is exactly what instruction_probe does to the live runtime.
        """
        class Data:
            records=[dict(task='a',length=1,instruction='pick the cube'),
                     dict(task='b',length=1,instruction='open the drawer')]
            index=[(0,0),(1,0)]
            def get(self,i,gen,photo,style):
                record=self.records[i];return dict(identity=[record['task'],i,0],instruction=record['instruction'])
        class Adapter(GateControl):
            topology=TOPOLOGY_V1;gain=0.
            def __init__(self):
                self.layers=[SimpleNamespace(theta=torch.nn.Parameter(torch.zeros(())),
                    effective_gain=lambda:torch.zeros(()))]
        class Runtime:
            adapter=Adapter()
            def prefix_inputs(self,sample):return dict(instruction=sample['instruction'])
            def prefix(self,instruction):
                # Stand-in payload whose only varying content is the language.
                return torch.tensor(float(len(instruction))),torch.ones(1),None
            def encode(self,sample,gen,decisions,config):
                hidden,mask,_=self.prefix(sample['instruction'])
                return hidden,mask,hidden.clone()
            def loss(self,encoded,report_anchor=False):
                hidden,_,target=encoded
                error=(hidden-target).abs()
                anchor=[error*0.,error*.02] if report_anchor else []
                return error*.11,[error*.01,error*.1,*anchor]
        result=evaluate(Runtime(),Data(),S1Config())
        self.assertEqual(result['swapped_instruction_windows'],2)
        self.assertEqual([c['identity'][0] for c in result['swapped_instruction_cases']],['a','b'])
        # |len('open the drawer')-len('pick the cube')| == 2 either way round.
        self.assertAlmostEqual(result['swapped_instruction_action_loss_delta'],.2,places=6)
        self.assertAlmostEqual(result['swapped_instruction_depth_loss_delta'],.02,places=6)
        self.assertAlmostEqual(result['swapped_instruction_action_deviation_delta'],.04,places=6)
        # The probe must not leak into the reported held-out cases.
        self.assertEqual(len(result['cases']),8)
        self.assertTrue(all(c['losses']==[0.,0.] for c in result['cases']))


if __name__=='__main__':unittest.main()
