import unittest
from types import SimpleNamespace
import torch
from s1_wan_patch import install_frozen_wan_patch


class FrozenWanPatchTest(unittest.TestCase):
    def setup_patch(self, **kwargs):
        ref=torch.nn.Conv3d(3,5,(1,2,2),stride=(1,2,2),**kwargs).requires_grad_(False)
        expert=SimpleNamespace(patch_embedding=ref)
        modules=install_frozen_wan_patch(SimpleNamespace(video_expert=expert,rgb_expert=expert))
        self.assertEqual(len(modules),1)
        return ref

    def test_frozen_forward(self):
        for bias in (False,True):
            m=self.setup_patch(bias=bias);x=torch.randn(2,3,3,8,6)
            torch.testing.assert_close(m(x),m._conv_forward(x,m.weight,m.bias),rtol=1e-5,atol=1e-6)
            self.assertEqual(m._s1_patch_fast_calls,1)

    def test_input_gradient_uses_reference(self):
        m=self.setup_patch();x=torch.randn(2,3,2,8,6,requires_grad=True)
        y=m(x);ref=m._conv_forward(x,m.weight,m.bias)
        self.assertTrue(torch.equal(y,ref))
        a=torch.autograd.grad(y.sum(),x)[0];b=torch.autograd.grad(ref.sum(),x)[0]
        self.assertTrue(torch.equal(a,b));self.assertEqual(m._s1_patch_fast_calls,0)

    def test_trainable_weight_uses_reference(self):
        m=self.setup_patch();m.weight.requires_grad_();x=torch.randn(2,3,2,8,6)
        y=m(x);y.sum().backward()
        self.assertIsNotNone(m.weight.grad);self.assertEqual(m._s1_patch_fast_calls,0)

    def test_disabled_and_odd_shape_use_reference(self):
        m=self.setup_patch();m._s1_fast_frozen_patch=False;x=torch.randn(2,3,2,8,6)
        self.assertTrue(torch.equal(m(x),m._conv_forward(x,m.weight,m.bias)))
        m._s1_fast_frozen_patch=True;x=torch.randn(2,3,2,9,7)
        self.assertTrue(torch.equal(m(x),m._conv_forward(x,m.weight,m.bias)))
        self.assertEqual(m._s1_patch_fast_calls,0)

    def test_reject_overlapping_convolution(self):
        expert=SimpleNamespace(patch_embedding=torch.nn.Conv3d(3,5,3))
        with self.assertRaises(ValueError):install_frozen_wan_patch(SimpleNamespace(video_expert=expert,rgb_expert=expert))


if __name__=='__main__':unittest.main()
