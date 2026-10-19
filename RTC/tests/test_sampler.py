import math
import unittest
from types import SimpleNamespace

import torch

from RTC.sampler import (RTCConfig, NonFiniteGuidance, denoise, guidance_scale,
                         overlap_weights, sample_actions, vjp_guidance)


def reference(velocity, noise, steps, grad_kernel=False):
    dt = torch.tensor(-1.0 / steps, dtype=noise.dtype)
    t = torch.tensor(1.0, dtype=noise.dtype)
    x = noise.clone()
    while t >= -dt / 2:
        with torch.set_grad_enabled(grad_kernel):
            z = x.detach().requires_grad_(grad_kernel)
            v = velocity(z, t.expand(x.shape[0]))
        with torch.no_grad():
            x += dt * v
            t += dt
    return x


def make_att_2d_masks(pad, att):
    return pad


class SamplerTests(unittest.TestCase):
    def test_zero_guidance_bitwise_both_kernels_and_dtypes(self):
        for dtype in (torch.float32, torch.bfloat16):
            noise = torch.randn(1, 50, 55, generator=torch.Generator().manual_seed(13)).to(dtype)
            original = noise.clone()
            def velocity(x, t):
                return x.sin() * .3 + t[:, None, None]
            for grad_kernel in (False, True):
                expected = reference(velocity, noise, 10, grad_kernel)
                actual = denoise(velocity, noise, 10, target=torch.ones_like(noise),
                                 weights=torch.ones(50, 55), beta=0,
                                 grad_kernel=grad_kernel)
                self.assertTrue(torch.equal(expected, actual))
            self.assertTrue(torch.equal(original, noise))

    def test_vjp_matches_linear_jacobian_and_finite_difference(self):
        x = torch.tensor([[[.7, -.2]]], dtype=torch.float64, requires_grad=True)
        a = torch.tensor([[.2, .3], [-.4, .6]], dtype=x.dtype)
        t = .4
        y = torch.tensor([[[1.2, -.8]]], dtype=x.dtype)
        w = torch.tensor([[.3, .7]], dtype=x.dtype)
        v = x @ a.T
        f, r, g = vjp_guidance(x, v, t, y, w)
        jac = torch.eye(2, dtype=x.dtype) - t*a
        expected = ((y-f)*w) @ jac
        torch.testing.assert_close(g, expected, atol=1e-12, rtol=1e-12)
        def loss(z):
            return .5 * (w*(y-(z-t*(z @ a.T))).square()).sum()
        fd = []
        for i in range(2):
            delta = torch.zeros_like(x)
            delta[..., i] = 1e-6
            fd.append(float((-(loss(x+delta)-loss(x-delta))/(2e-6)).detach()))
        torch.testing.assert_close(g.flatten(), torch.tensor(fd, dtype=x.dtype), atol=1e-9, rtol=1e-9)
        self.assertFalse(g.requires_grad)
        self.assertFalse(r.requires_grad)
        # The unequal, non-binary weights detect accidental W squared.
        self.assertGreater(float((g-((y-f)*w.square()) @ jac).abs().max()), .01)

    def test_strong_toy_converges_without_overwrite(self):
        noise = torch.full((1, 50, 3), -2.)
        target = torch.ones_like(noise)
        weights = torch.zeros(50, 3)
        weights[:30, :2] = 1
        output = denoise(lambda x, t: x*0, noise, 100, target=target,
                         weights=weights, beta=100)
        self.assertLess(float((output[:, :30, :2]-1).square().mean()), 1e-6)
        self.assertTrue(torch.equal(output[:, 30:], noise[:, 30:]))
        self.assertTrue(torch.equal(output[..., 2], noise[..., 2]))

    def test_negative_time_sign_moves_towards_target(self):
        x = torch.zeros(1, 2, 1)
        y = torch.ones_like(x)
        result = denoise(lambda x, t: x*0, x, 1, target=y,
                         weights=torch.ones(2, 1), beta=.5)
        torch.testing.assert_close(result, y*.5)

    def test_weights_alignment_padding_and_frozen_prefix(self):
        active = torch.tensor([True, False, True])
        for e in (0, 1, 20, 35, 49, 50):
            length = 50-e
            for d in (0, min(3, length), length):
                w = overlap_weights(50, e, active, RTCConfig(d=d))
                self.assertTrue(torch.equal(w[length:], torch.zeros_like(w[length:])))
                self.assertTrue(torch.equal(w[:, 1], torch.zeros(50)))
                self.assertTrue(torch.equal(w[:d, 0], torch.ones(d)))
                self.assertTrue(torch.isfinite(w).all())
                self.assertTrue(((w >= 0) & (w <= 1)).all())
                self.assertTrue((w[1:, 0] <= w[:-1, 0]).all())
        self.assertRaises(ValueError, overlap_weights, 50, 50, active, RTCConfig(d=1))
        self.assertRaises(ValueError, RTCConfig, d=.5)

    def test_lambda_endpoints_and_alpha_limit(self):
        for t in (0., 1e-15, .1, .5, 1-1e-15, 1.):
            self.assertTrue(math.isfinite(guidance_scale(t, 5)))
            self.assertLessEqual(guidance_scale(t, 5), 5)
        a = overlap_weights(50, 20, torch.ones(1, dtype=torch.bool), RTCConfig(alpha=0))
        b = overlap_weights(50, 20, torch.ones(1, dtype=torch.bool), RTCConfig(alpha=1e-8))
        self.assertTrue(torch.equal(a, b))

    def test_nonfinite_stops_and_reports(self):
        rows = []
        with self.assertRaises(NonFiniteGuidance) as ctx:
            denoise(lambda x, t: x*float('nan'), torch.ones(1, 2, 3), 10, records=rows)
        self.assertGreater(ctx.exception.record['finite']['v']['nan'], 0)
        self.assertEqual(rows, [])

    def test_prefix_grad_boundary_even_with_outer_inference_mode(self):
        class Fake:
            config = SimpleNamespace(num_steps=10, use_cache=True)
            def embed_prefix(self, *args, **kwargs):
                self.prefix_grad_enabled = torch.is_grad_enabled()
                self.prefix = torch.ones(1, 2, 2)
                return self.prefix, torch.ones(1, 2, dtype=torch.bool), None, None, None, None
            def forward(self, **kwargs):
                return None, {'kv': self.prefix.clone()}, None
            def predict_velocity(self, state, pad, cache, x, t, **kwargs):
                assert not cache['kv'].requires_grad
                assert not cache['kv'].is_inference()
                return x * self.weight + cache['kv'].sum()*.01
        model = Fake()
        model.weight = torch.nn.Parameter(torch.tensor(.2), requires_grad=False)
        model.qwenvl_with_expert = model
        args = [torch.zeros(1)]*5
        with torch.inference_mode():
            result = sample_actions(model, *args, noise=torch.ones(1, 2, 3),
                                    target=torch.zeros(1, 2, 3), weights=torch.ones(2, 3), beta=5)
        self.assertFalse(model.prefix_grad_enabled)
        self.assertFalse(result.requires_grad)
        self.assertIsNone(model.weight.grad)
        self.assertTrue(torch.isfinite(result).all())


if __name__ == '__main__':
    unittest.main()
