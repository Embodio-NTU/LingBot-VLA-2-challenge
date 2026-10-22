import unittest
import torch
from s1_vae_layout import install_vae_channels_last


class VAELayoutTests(unittest.TestCase):
    def model(self):return torch.nn.Sequential(torch.nn.Conv3d(3,4,3,padding=1)).requires_grad_(False)

    def test_disabled_exact_and_no_cached_state(self):
        m=self.model();x=torch.randn(2,3,3,6,8);expected=m(x);keys=set(m.state_dict())
        receipt=install_vae_channels_last(m,False)
        self.assertFalse(receipt['enabled']);self.assertTrue(torch.equal(m(x),expected))
        self.assertEqual(keys,set(m.state_dict()));self.assertIsNone(m[0]._s1_vae_layout_weight)

    def test_enabled_layout_and_state_identity(self):
        m=self.model();x=torch.randn(2,3,3,6,8);original=m[0]._conv_forward;seen=[]
        def inspect(x,w,b):
            seen.append((x.is_contiguous(memory_format=torch.channels_last_3d),w.is_contiguous(memory_format=torch.channels_last_3d)))
            return original(x,w,b)
        m[0]._conv_forward=inspect;params={n:(id(v),v.clone()) for n,v in m.named_parameters()};keys=set(m.state_dict())
        expected=m(x);install_vae_channels_last(m,True);actual=m(x)
        self.assertEqual(seen[-1],(True,True));torch.testing.assert_close(actual,expected)
        self.assertEqual(keys,set(m.state_dict()))
        for n,v in m.named_parameters():self.assertEqual(id(v),params[n][0]);self.assertTrue(torch.equal(v,params[n][1]))

    def test_input_gradient_fallback_exact(self):
        m=self.model();x=torch.randn(1,3,3,6,8,requires_grad=True);ref=m(x);g=torch.autograd.grad(ref.sum(),x)[0]
        install_vae_channels_last(m,True);y=m(x);h=torch.autograd.grad(y.sum(),x)[0]
        self.assertTrue(torch.equal(ref,y));self.assertTrue(torch.equal(g,h));self.assertIsNone(m[0]._s1_vae_layout_weight)

    def test_trainable_parameter_fallback(self):
        for name in ('weight','bias'):
            m=self.model();getattr(m[0],name).requires_grad_();x=torch.randn(1,3,3,6,8)
            ref=m(x);install_vae_channels_last(m,True);y=m(x)
            self.assertTrue(torch.equal(ref,y));y.sum().backward();self.assertIsNotNone(getattr(m[0],name).grad)
            self.assertIsNone(m[0]._s1_vae_layout_weight)

    def test_disable_and_reenable(self):
        m=self.model();x=torch.randn(1,3,3,6,8);ref=m(x)
        install_vae_channels_last(m,True);m(x);self.assertIsNotNone(m[0]._s1_vae_layout_weight)
        install_vae_channels_last(m,False);self.assertIsNone(m[0]._s1_vae_layout_weight);self.assertTrue(torch.equal(m(x),ref))
        install_vae_channels_last(m,True);torch.testing.assert_close(m(x),ref)

    def test_modified_weights_refresh_cache(self):
        m=self.model();x=torch.randn(1,3,3,6,8);install_vae_channels_last(m,True);m(x);old=m[0]._s1_vae_layout_weight
        with torch.no_grad():m[0].weight.add_(.1)
        y=m(x);self.assertIsNot(old,m[0]._s1_vae_layout_weight)
        install_vae_channels_last(m,False);torch.testing.assert_close(y,m(x))

    def test_requires_explicit_bool(self):
        with self.assertRaises(TypeError):install_vae_channels_last(self.model(),'false')


if __name__=='__main__':unittest.main()
