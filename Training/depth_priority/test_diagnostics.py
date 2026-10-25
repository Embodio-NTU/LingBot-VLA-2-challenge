import tempfile
from pathlib import Path
import unittest

import torch
import yaml
from depth_priority.diagnostics import cosine_queries, norm_report, save_probe_inputs
from depth_priority.schedule import DepthPriority


class DiagnosticsTests(unittest.TestCase):
    def test_both_requested_schedules_and_disabled_cut(self):
        root=Path(__file__).resolve().parents[1]/'configs'
        for arm, current, future in [('A',.015,.025),('B',.03,.04)]:
            cfg=yaml.safe_load((root/f'depth_priority_17000_{arm}.yaml').read_text())['train']
            schedule=DepthPriority(cfg,42,0)
            self.assertEqual(schedule.weights(17000),(.004,.004))
            for actual, target in zip(schedule.weights(17250), ((.004+current)/2,(.004+future)/2)):
                self.assertAlmostEqual(actual,target)
            for actual,target in zip(schedule.weights(17500),(current,future)):
                self.assertAlmostEqual(actual,target)
            self.assertFalse(schedule.cut_enabled)
            self.assertEqual((cfg['max_steps'],cfg['save_steps'],cfg['diagnostic_interval']),(19000,500,500))
            self.assertTrue(cfg['resume_dataloader_state'])

    def test_gradient_ratio_and_structural_zero(self):
        result=norm_report([torch.tensor([3.,4.]),None],[torch.tensor([1.5,2.]),None])
        self.assertEqual(result['action_grad_norm'],5.)
        self.assertEqual(result['depth_action_grad_ratio'],.5)
        self.assertIsNone(norm_report([None],[torch.ones(2)])['depth_action_grad_ratio'])
        self.assertAlmostEqual(cosine_queries(torch.tensor([[[1.,0.],[0.,1.]]]),torch.tensor([[[0.,1.],[0.,1.]]])),.5)

    def test_snapshot_is_detached_does_not_consume_rng_or_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source=torch.ones(2,3,requires_grad=True)
            rng=torch.get_rng_state().clone()
            save_probe_inputs(directory,17000,{'state':source},torch.ones(2,3,3,2,2),{'depth_targets':source})
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            saved=torch.load(Path(directory)/'diagnostic_inputs/resume_17000.pt',weights_only=False)
            self.assertFalse(saved['batch']['state'].requires_grad)
            with self.assertRaises(FileExistsError):
                save_probe_inputs(directory,17000,{},None,{})


if __name__=='__main__':
    unittest.main()
