"""CPU checks of forward precision, partial checkpoints and v2 gain semantics."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from convex_checkpoint import (checked_state, forward_state, read_resume,
                               validate_inference, verify_resume)
from s1_port import GateControl, effective_gain, mix_image_ports
from s1_split import inference_state
from test_s1_split import build
from action_sensitivity_hooks import SensitivityHooks


class ConvexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store, self.checkpoint, self.state = build(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_master_cast_and_saved_early_gain(self):
        tensors, inference, _, _, _ = read_resume(self.checkpoint, self.store.run_id, 5)
        self.assertEqual(inference['gain'], .03)
        self.assertEqual(len(tensors), 42)
        self.assertEqual(sum(t.numel() * t.element_size() for t in tensors.values()), 6_556_320)
        for name, value in tensors.items():
            dtype = torch.float32 if name.endswith('.gate') else torch.bfloat16
            self.assertTrue(torch.equal(value, self.state['optim']['master'][name].to(dtype)))

    def test_wrong_run_and_step_rejected(self):
        for run, step in [('wrong', 5), (self.store.run_id, 600)]:
            with self.assertRaises(ValueError):
                verify_resume(self.checkpoint, run, step)

    def test_missing_optimizer_is_not_complete(self):
        (self.checkpoint / 'optimizer.pt').unlink()
        with self.assertRaises(ValueError):
            verify_resume(self.checkpoint, self.store.run_id, 5)

    def test_corrupt_rng_rejected_without_unpickling(self):
        file = self.checkpoint / 'rng_0.pt'
        data = bytearray(file.read_bytes()); data[-1] ^= 1; file.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            verify_resume(self.checkpoint, self.store.run_id, 5)

    def test_no_terminal_gain_substitution(self):
        config = self.state['optim']['config']
        for step in (0, 5, 100, 150, 600):
            saved = inference_state(config, step)
            validate_inference(saved, config, step)
            if step < 150:
                wrong = dict(saved, gain=.9)
                with self.assertRaises(ValueError):
                    validate_inference(wrong, config, step)

    def test_dtype_shape_keys_and_finiteness(self):
        original = forward_state(self.state['optim']['master'])
        for kind in ('dtype', 'shape', 'extra', 'nan'):
            values = dict(original)
            if kind == 'dtype': values['layers.0.gate'] = values['layers.0.gate'].bfloat16()
            if kind == 'shape': values['projection.bias'] = values['projection.bias'][:10]
            if kind == 'extra': values['layers.0.theta'] = torch.zeros(())
            if kind == 'nan': values['layers.0.gate'] = torch.tensor(float('nan'))
            with self.assertRaises(ValueError): checked_state(values)

    def test_convex_hook_restores_gain_and_offsets_after_failure(self):
        class Adapter(GateControl): pass
        adapter = Adapter()
        adapter.topology = 'convex_replace_v2'
        adapter.layers = [SimpleNamespace(gate=torch.nn.Parameter(torch.tensor(.02)), gate_offset=.1)
                          for _ in range(40)]
        adapter.set_gain(.03)
        adapter.payload = lambda hidden, mask: (hidden, mask)
        saved = adapter.gate_state()
        module = SimpleNamespace(predict_noise=lambda *a, **kw: kw)
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with SensitivityHooks(SimpleNamespace(adapter=adapter), 'vlm_off(gain=0,gates=0)',
                                  1000000, None, None, module):
                self.assertEqual(adapter.gain, 0.)
                self.assertTrue(all(float(effective_gain(l.gain, l.gate, l.gate_offset).detach()) == 0
                                    for l in adapter.layers))
                raise RuntimeError('intentional')
        self.assertEqual(adapter.gain, saved['gain'])
        self.assertTrue(all(l.gain == saved['gain'] and torch.equal(l.gate, v)
                            for l, v in zip(adapter.layers, saved['gate'])))

    def test_forward_mix_exactly_reconstructed_from_cast_state(self):
        masters = self.state['optim']['master']
        actual = forward_state(masters)
        x = torch.linspace(-1, 1, 2560).bfloat16()[None]
        reference = torch.nn.functional.linear(x, masters['projection.weight'].bfloat16(),
                                               masters['projection.bias'].bfloat16())
        reconstructed = torch.nn.functional.linear(x, actual['projection.weight'], actual['projection.bias'])
        self.assertTrue(torch.equal(reference, reconstructed))
        clip = torch.ones(1, 2, 4, dtype=torch.bfloat16)
        vlm = torch.full_like(clip, 2.)
        for i in range(40):
            key = f'layers.{i}.gate'
            a = mix_image_ports(clip, vlm, effective_gain(.03, masters[key], .1))
            b = mix_image_ports(clip, vlm, effective_gain(.03, actual[key], .1))
            self.assertTrue(torch.equal(a, b))


if __name__ == '__main__':
    unittest.main()
