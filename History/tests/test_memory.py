import unittest
import torch
from History.memory import (HistoryEncoder, EpisodeHistory, relative_features,
                            validate_request, history_enabled)


def poses(batch=2):
    x = torch.zeros(batch, 2, 7)
    x[..., 3] = 1
    return x


class MemoryTests(unittest.TestCase):
    def test_current_reference_and_base_axes(self):
        current = poses()
        current[..., :3] = torch.tensor([1., 2., 3.])
        past = current[:, None].expand(-1, 10, -1, -1).clone()
        past[..., 0] -= .01
        base = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(2, -1, -1)
        f = relative_features(current, past, base)
        torch.testing.assert_close(f[0, 0, :9], torch.tensor([0., .01, 0., 1., 0., 0., 0., 1., 0.]))
        shift = torch.tensor([.1, .2, -.03])
        current[..., :3] += shift
        past[..., :3] += shift
        torch.testing.assert_close(f, relative_features(current, past, base))
        self.assertAlmostEqual(f[0, 0, -1].item(), -.1)
        self.assertEqual(f[0, -1, -1].item(), -1)

    def test_zero_and_strict_bypass_after_learning(self):
        net = HistoryEncoder()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 70336)
        token = torch.randn(2, 768)
        features = torch.randn(2, 10, 19)
        out, residual = net(features, torch.tensor([True, False]), token)
        self.assertTrue(torch.equal(out, token))
        self.assertEqual(torch.count_nonzero(residual).item(), 0)
        with torch.no_grad(): net.output.weight.fill_(.01)
        features[1] = float('nan')
        out, residual = net(features, torch.tensor([True, False]), token)
        self.assertTrue(torch.equal(out[1], token[1]))
        self.assertEqual(torch.count_nonzero(residual[1]).item(), 0)
        hook = net.frame.register_forward_hook(lambda *_: self.fail('Disabled branch executed'))
        out, residual = net(None, torch.tensor([False, False]), token)
        self.assertIs(out, token)
        hook.remove()

    def test_gradient_starts_and_state_dict_restores(self):
        torch.manual_seed(5)
        net = HistoryEncoder()
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=0)
        features, token = torch.randn(2, 10, 19), torch.randn(2, 768)
        target = token + .1
        for step in range(50):
            opt.zero_grad()
            out, _ = net(features, torch.ones(2, dtype=torch.bool), token)
            (out-target).square().mean().backward()
            grads = [p.grad.norm().item() for p in net.parameters()]
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            if step == 0:
                self.assertEqual(net.frame.weight.grad.norm().item(), 0)
                self.assertGreater(net.output.weight.grad.norm().item(), 0)
            if step == 49: self.assertTrue(all(g > 0 for g in grads))
            opt.step()
        restored = HistoryEncoder(); restored.load_state_dict(net.state_dict())
        self.assertTrue(torch.equal(restored(features, torch.ones(2, dtype=torch.bool), token)[0], net(features, torch.ones(2, dtype=torch.bool), token)[0].detach()))

    def test_buffer_indices_reset_and_missing_fields(self):
        buffer = EpisodeHistory(); p = poses(1)[0]
        buffer.reset(p)
        for t in range(1, 31):
            p = p.clone(); p[:, 0] = t
            buffer.append(t, p)
            if t == 29: self.assertFalse(validate_request(buffer.request(), expected_step=29))
        req = buffer.request()
        self.assertTrue(validate_request(req, expected_step=30))
        self.assertEqual(req['current_pose'][0][0], 30)
        self.assertEqual([v[0][0] for v in req['history_poses']], list(range(27, -1, -3)))
        with self.assertRaises(ValueError): buffer.append(30, p)
        with self.assertRaises(ValueError): validate_request({'history_step': 30}, expected_step=30)
        with self.assertRaises(ValueError): validate_request(req, expected_step=31)
        buffer.acknowledge(history_used=True)
        self.assertEqual(buffer.metrics()['history_use_fraction'], 1)
        buffer.reset(p)
        self.assertNotIn('history_poses', buffer.request())
        self.assertEqual(buffer.metrics()['total_inferences'], 0)

    def test_dropout_has_independent_randomness(self):
        torch.manual_seed(1); before = torch.get_rng_state()
        mask = history_enabled(torch.ones(1000, dtype=torch.bool), training=True,
                               generator=torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(.55 < mask.float().mean() < .65)


if __name__ == '__main__': unittest.main()
