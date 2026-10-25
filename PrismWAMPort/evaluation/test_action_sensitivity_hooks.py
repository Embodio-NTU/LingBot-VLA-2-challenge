"""CPU checks of hook isolation/restoration, without model weights or CUDA."""
from types import SimpleNamespace
import unittest

import torch

from action_sensitivity_hooks import SensitivityHooks


class HookTests(unittest.TestCase):
    def setUp(self):
        self.context = torch.arange(286 * 4).reshape(1, 286, 4).float()
        self.mask = torch.ones(1, 1, 1, 286, dtype=torch.bool)
        self.mask[..., 260:270] = False
        self.adapter = SimpleNamespace(payload=lambda hidden, mask: (self.context, self.mask),
            layers=[SimpleNamespace(theta=torch.nn.Parameter(torch.tensor(.02))) for _ in range(40)])
        self.policy = SimpleNamespace(adapter=self.adapter)
        self.module = SimpleNamespace(predict_noise=lambda model, **kw: kw)
        self.layout = dict(patch=[0, 198], language=[198, 270], current_depth=[270, 278], future_depth=[278, 286])
        self.empty = (torch.full((1, 128, 4), -1.), torch.zeros(1, 128, dtype=torch.bool))
        self.kwargs = dict(depth=torch.ones(1, 2, 3, 2, 2), depth_condition=torch.ones(1, 2, 1, 2, 2),
            context=torch.ones(1, 129, 4), context_mask=torch.ones(1, 129, dtype=torch.bool),
            rgb_pre=object(), rgb_cache=object(), clip_fea=torch.ones(1, 2, 4))

    def hooks(self, condition):
        return SensitivityHooks(self.policy, condition, 1000000, self.empty, self.layout, self.module)

    def test_identity_objects_and_restoration_on_exception(self):
        original_payload, original_noise = self.adapter.payload, self.module.predict_noise
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with self.hooks('payload_all286') as hook:
                ctx, mask = self.adapter.payload(None, None)
                self.assertIs(ctx, self.context)
                self.assertIs(mask, self.mask)
                for _ in range(10):
                    result = self.module.predict_noise(None, **self.kwargs)
                    self.assertTrue(all(result[k] is v for k, v in self.kwargs.items()))
                self.assertTrue(hook.receipt()['payload_seam_bitwise_equal'])
                raise RuntimeError('intentional')
        self.assertIs(self.adapter.payload, original_payload)
        self.assertIs(self.module.predict_noise, original_noise)

    def test_keep_masks_preserve_padding(self):
        for condition, valid in [('payload_lang_query88', 78), ('payload_query16', 16),
                                 ('payload_lang72', 62), ('payload_patch198', 198)]:
            with self.hooks(condition):
                ctx, mask = self.adapter.payload(None, None)
                self.assertIs(ctx, self.context)
                self.assertEqual(int(mask.sum()), valid)
                self.assertFalse(bool(mask[..., 260:270].any()))
        self.mask[..., 198:270] = False
        with self.hooks('payload_lang72'):
            with self.assertRaisesRegex(ValueError, 'All-false'):
                self.adapter.payload(None, None)

    def test_t5_preserves_proprio_rgb_and_clip(self):
        with self.hooks('t5_empty'):
            result = self.module.predict_noise(None, **self.kwargs)
            self.assertTrue(torch.equal(result['context'][:, :128], self.empty[0]))
            self.assertTrue(torch.equal(result['context_mask'][:, :128], self.empty[1]))
            self.assertTrue(torch.equal(result['context'][:, 128:], self.kwargs['context'][:, 128:]))
            self.assertTrue(torch.equal(result['context_mask'][:, 128:], self.kwargs['context_mask'][:, 128:]))
            for key in ('rgb_pre', 'rgb_cache', 'clip_fea', 'depth_condition'):
                self.assertIs(result[key], self.kwargs[key])

    def test_gate_disable_restores_exact_values(self):
        values = [layer.theta.detach().clone() for layer in self.adapter.layers]
        with self.hooks('t5_empty_vlm_off'):
            self.assertTrue(all(float(layer.theta.detach()) == 0 for layer in self.adapter.layers))
        self.assertTrue(all(torch.equal(layer.theta, value) for layer, value in zip(self.adapter.layers, values)))

    def test_v3_restores_scheduled_gain_offsets_and_keeps_residual(self):
        from s1_port import GateControl
        class Adapter(GateControl): pass
        adapter = Adapter()
        adapter.topology = 'segment_residual_v3'
        adapter.layers = [SimpleNamespace(gate=torch.nn.Parameter(torch.tensor(.03))) for _ in range(40)]
        adapter.payload = self.adapter.payload
        adapter.residual = torch.tensor([1.234])
        adapter.set_gain(.9)
        self.policy.adapter = adapter
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with self.hooks('vlm_off(gain=0,gates=0)'):
                self.assertEqual(adapter.gain,0.)
                self.assertTrue(all(float(layer.gate.detach()) == 0 for layer in adapter.layers))
                self.assertTrue(torch.equal(adapter.residual,torch.tensor([1.234])))
                raise RuntimeError('intentional')
        self.assertEqual(adapter.gain,.9)
        self.assertTrue(all(layer.gain == .9 and torch.equal(layer.gate,torch.tensor(.03)) for layer in adapter.layers))

    def test_future_depth_noise_replay_and_clip_branch(self):
        with self.hooks('depth_zero'):
            result = self.module.predict_noise(None, **self.kwargs)
            self.assertEqual(int(result['depth'].count_nonzero()), 0)
            self.assertIs(result['depth_condition'], self.kwargs['depth_condition'])
        outputs = []
        for _ in range(2):
            with self.hooks('depth_noise'):
                outputs.append([self.module.predict_noise(None, **self.kwargs)['depth'] for _ in range(2)])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(*outputs)))
        self.assertFalse(torch.equal(*outputs[0]))
        with self.hooks('clip_off'):
            result = self.module.predict_noise(None, **self.kwargs)
            self.assertIs(result['clip_fea'], self.kwargs['clip_fea'])
            self.assertFalse(bool(result['depth_clip_keep'].any()))


if __name__ == '__main__':
    unittest.main()
