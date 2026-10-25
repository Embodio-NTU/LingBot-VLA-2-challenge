"""CPU correctness for synchronization batching; never allocates a GPU."""
import unittest
import torch
from s1_optim import MasterOptimizer
from s1_logic import S1Config

class FiniteChecks(unittest.TestCase):
    def test_finite_accumulation_matches_explicit_mean(self):
        p=torch.nn.Parameter(torch.tensor([1.,2.]))
        o=MasterOptimizer({'projection.weight':p},S1Config(accumulation=2))
        o.backward(p.square().sum()); o.backward((p*3).sum())
        torch.testing.assert_close(o.master['projection.weight'].grad,torch.tensor([2.5,3.5]))

    def test_execution_metadata_roundtrip_and_fail_closed_resume(self):
        p=torch.nn.Parameter(torch.tensor([1.]))
        c=S1Config(accumulation=1)
        o=MasterOptimizer({'projection.weight':p},c)
        plan={'start_step':0,'plan_sha256':'test-only'}
        original=o.state_dict();o.execution_plan=plan;o.load_state_dict(original)
        o.backward(p.square().sum());o.step();saved=o.state_dict()
        self.assertEqual(saved['execution_plan'],plan)
        other=MasterOptimizer({'projection.weight':torch.nn.Parameter(torch.ones(1))},c)
        with self.assertRaises(ValueError):other.load_state_dict(saved)
        other.execution_plan=plan;other.load_state_dict(saved)
        torch.testing.assert_close(other.master['projection.weight'],o.master['projection.weight'])
        other.execution_plan=dict(plan,plan_sha256='changed')
        with self.assertRaises(ValueError):other.load_state_dict(saved)

    def test_nonfinite_never_reaches_adam(self):
        for invalid in (float('inf'),float('nan')):
            p=torch.nn.Parameter(torch.tensor([1.]))
            o=MasterOptimizer({'projection.weight':p},S1Config(accumulation=1))
            p.register_hook(lambda grad: grad*invalid)
            with self.assertRaisesRegex(RuntimeError,'Nonfinite gradient'):
                o.backward(p.square().sum())
            self.assertEqual(o.update,0)
            self.assertFalse(o.optimizer.state)
            torch.testing.assert_close(p,torch.tensor([1.]))
            with self.assertRaises(ValueError):o.step()

if __name__=='__main__':unittest.main()
