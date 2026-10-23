import unittest
import torch
from adapter import GatedCrossAttention, bounded, flow_loss
from prismwam.models.prismwam_star.dit import ImageTextCrossAttention


class CrossAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.base=ImageTextCrossAttention(32,8,4).requires_grad_(False)
        self.adapted=GatedCrossAttention.from_original(self.base)
        self.x=torch.randn(2,7,32)
        self.image=torch.randn(2,257,32)
        self.text=torch.randn(2,9,32)
        self.vlm=torch.randn(2,11,32)
        self.mask=torch.ones(2,1,1,11,dtype=torch.bool)
        self.mask[1,:,:,8:]=False

    def test_zero_gate_exact_and_gradient(self):
        expected=self.base(self.x,(self.image,self.text))
        actual=self.adapted(self.x,(self.image,self.text,self.vlm,self.mask))
        self.assertTrue(torch.equal(expected,actual))
        actual.square().sum().backward()
        self.assertNotEqual(float(self.adapted.theta.grad),0.)
        self.assertTrue(torch.isfinite(self.adapted.theta.grad))
        self.assertEqual(float(self.adapted.vlm_k.b.weight.grad.abs().max()),0.)
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))

    def test_clip_path_unchanged_after_adapter_changes(self):
        expected=self.base(self.x,(self.image,self.text))
        with torch.no_grad():
            self.adapted.theta.fill_(.7)
            self.adapted.vlm_k.b.weight.normal_()
            self.adapted.vlm_v.b.weight.normal_()
        self.assertTrue(torch.equal(expected,self.adapted(self.x,(self.image,self.text))))

    def test_depth_clip_drop_excludes_image_attention_only(self):
        keep=torch.tensor([False,True])
        before=self.adapted(self.x,(self.image,self.text,self.vlm,self.mask,keep))
        changed=self.image.clone();changed[0]=1000
        after=self.adapted(self.x,(changed,self.text,self.vlm,self.mask,keep))
        self.assertTrue(torch.equal(before,after))
        retained=self.adapted(self.x,(changed,self.text,self.vlm,self.mask,torch.ones(2,dtype=torch.bool)))
        self.assertFalse(torch.equal(before[0],retained[0]))
        # Shared RGB call still uses the original two-branch path.
        self.assertTrue(torch.equal(self.base(self.x,(self.image,self.text)),self.adapted(self.x,(self.image,self.text))))

    def test_padding_excluded_from_vlm_softmax(self):
        with torch.no_grad(): self.adapted.theta.fill_(.3)
        before=self.adapted(self.x,(self.image,self.text,self.vlm,self.mask))
        changed=self.vlm.clone();changed[1,8:]=10000
        after=self.adapted(self.x,(self.image,self.text,changed,self.mask))
        self.assertTrue(torch.equal(before,after))

    def test_lora_bound_caps_value_path(self):
        base=ImageTextCrossAttention(32,8,4).requires_grad_(False)
        capped=GatedCrossAttention.from_original(base,lora_bound=1.)
        with torch.no_grad():
            capped.vlm_v.b.weight.normal_(std=100.)  # step900-like runaway value LoRA
        with torch.no_grad():native=capped.v_img(self.vlm);delta=capped.vlm_v(self.vlm)
        self.assertGreater(float((delta.norm(dim=-1)/native.norm(dim=-1)).median()),10.)
        v=bounded(native,delta,capped.lora_bound)
        self.assertTrue(bool(((v-native).norm(dim=-1)<=native.norm(dim=-1)*(1+1e-5)).all()))
        # Under the bound the cap is exactly the identity.
        small=delta*1e-4
        self.assertTrue(torch.equal(bounded(native,small,1.),native+small))
        self.assertTrue(torch.equal(bounded(native,delta,None),native+delta))

    def test_lora_bound_keeps_zero_gate_exact_and_gradients_finite(self):
        base=ImageTextCrossAttention(32,8,4).requires_grad_(False)
        capped=GatedCrossAttention.from_original(base,lora_bound=1.)
        expected=base(self.x,(self.image,self.text))
        actual=capped(self.x,(self.image,self.text,self.vlm,self.mask))
        self.assertTrue(torch.equal(expected,actual))
        with torch.no_grad():capped.theta.fill_(.3)
        capped(self.x,(self.image,self.text,self.vlm,self.mask)).square().sum().backward()
        for p in (capped.theta,capped.vlm_v.b.weight,capped.vlm_k.b.weight):
            self.assertTrue(bool(torch.isfinite(p.grad).all()))
        self.assertGreater(float(capped.vlm_v.b.weight.grad.abs().max()),0.)

    def test_flow_loss_modality_weights(self):
        class Unit:
            def training_weight(self,t):return torch.ones_like(t)
        preds=(torch.ones(2,3),torch.full((2,4),2.));targets=(torch.zeros(2,3),torch.zeros(2,4))
        times=(torch.zeros(2),torch.zeros(2));schedulers=(Unit(),Unit())
        total,parts=flow_loss(preds,targets,times,schedulers)
        self.assertEqual([float(x) for x in parts],[1.,4.]);self.assertEqual(float(total),5.)
        total,parts=flow_loss(preds,targets,times,schedulers,weights=(0.,.5))
        self.assertEqual(float(total),2.);self.assertEqual([float(x) for x in parts],[1.,4.])
        with self.assertRaises(ValueError):flow_loss(preds,targets,times,schedulers,weights=(-1.,1.))


if __name__=='__main__': unittest.main()
