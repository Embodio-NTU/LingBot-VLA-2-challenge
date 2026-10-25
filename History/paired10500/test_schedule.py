import unittest

import numpy as np
import torch

from History.paired10500.sampling import ambiguity_multiplier
from History.paired10500.schedule import SharedSchedule, history_learning_rate


class ScheduleTests(unittest.TestCase):
    def test_visual_gate_preservation_and_paired_rng_restore(self):
        count = 100000
        gates = torch.zeros(count, 5, dtype=torch.bool)
        gates[count // 2:] = True
        original = gates.clone()
        state = torch.zeros(count, 55)
        history = SharedSchedule('cpu', 0)
        control = SharedSchedule('cpu', 0)
        rng = torch.get_rng_state().clone()
        plan = history.sample(gates, state, 300)
        other = control.sample(gates, state, 300)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(gates, original))
        for name in ('clean', 'history_drop', 'noise', 'state_drop'):
            self.assertTrue(torch.equal(plan[name], other[name]))
        self.assertAlmostEqual(float(plan['clean'].float().mean()), .1, delta=.005)
        self.assertFalse((plan['clean'] & gates[:, 0]).any())
        self.assertFalse((plan['state_drop'] & plan['history_drop']).any())
        self.assertFalse(plan['noise'][:, 12:].any())
        self.assertFalse(plan['noise'][plan['clean']].any())
        control.load_state_dict(history.state_dict())
        self.assertTrue(torch.equal(history.sample(gates, state, 301)['noise'],
                                    control.sample(gates, state, 301)['noise']))

    def test_ramp_zero_has_no_new_perturbations(self):
        state = torch.zeros(100, 55)
        plan = SharedSchedule('cpu', 2).sample(torch.ones(100, 5, dtype=torch.bool), state, 0)
        self.assertFalse(plan['history_drop'].any())
        self.assertFalse(plan['state_drop'].any())
        self.assertFalse(plan['noise'].any())

    def test_history_schedule_is_independent_of_backbone(self):
        self.assertAlmostEqual(history_learning_rate(1), 1e-5)
        self.assertAlmostEqual(history_learning_rate(100), 1e-3)
        self.assertAlmostEqual(history_learning_rate(3000), 3e-4)
        self.assertGreater(history_learning_rate(101), history_learning_rate(2000))

    def test_ambiguity_cap_can_lower_below_uniform(self):
        probabilities = np.array([.4, .6])
        fractions = np.array([.8, .6])
        multiplier = ambiguity_multiplier(probabilities, fractions)
        self.assertLess(multiplier, 1.)
        share = np.dot(probabilities, multiplier * fractions / (1 - fractions + multiplier * fractions))
        self.assertAlmostEqual(share, .3)
        self.assertEqual(ambiguity_multiplier([.1, .9], [.5, 0]), 2.)
        with self.assertRaises(ValueError):
            ambiguity_multiplier([.4, .6], [1., 0.])

    def test_rollback_halves_all_groups_and_future_schedule_once(self):
        from History.paired10500.rollback import apply_scale
        parameters = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
        optimizer = torch.optim.AdamW([dict(params=[parameters[0]], lr=1e-4),
                                      dict(params=[parameters[1]], lr=3e-4)])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: .9)
        baseline = scheduler.get_last_lr()
        self.assertEqual(apply_scale(optimizer, scheduler, 1., .5), [value/2 for value in baseline])
        optimizer.step()
        scheduler.step()
        self.assertEqual(scheduler.get_last_lr(), [value/2 for value in baseline])
        self.assertEqual(apply_scale(optimizer, scheduler, .5, .5), [value/2 for value in baseline])
        with self.assertRaises(ValueError):
            apply_scale(optimizer, scheduler, .5, 1.)

    def test_bounded_zero_gates_preserve_tokens_exactly(self):
        from History.memory import HistoryEncoder
        from History.tests.test_v2_memory import fixture_kinematics, sequence
        from History.target_memory import target_windows, target_features
        from History.gripper import switch_features
        encoder = HistoryEncoder(kind='target_v2', kinematics=fixture_kinematics(), bounded_gates=True)
        self.assertAlmostEqual(float(encoder.effective_gate(encoder.state_gate).detach()), .02)
        targets = sequence()
        raw, valid = target_windows(targets, [96, 200], kind='target_v2')
        features = target_features(raw, valid=valid, kind='target_v2', fk=encoder.fk)
        globals_value = torch.cat([switch_features(targets[None, :step+1, [6, 13]]) for step in (96, 200)])
        with torch.no_grad():
            encoder.state_gate.zero_()
            encoder.action_gate.zero_()
        tokens = torch.randn(2, 768).bfloat16()
        observed, residual, action = encoder(features, valid.sum(-1) >= 2, tokens, globals_value, return_action=True)
        self.assertTrue(torch.equal(tokens, observed))
        self.assertFalse(residual.any())
        self.assertFalse(action.any())


if __name__ == '__main__':
    unittest.main()
