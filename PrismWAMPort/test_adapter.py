import unittest
import torch
from adapter import GatedCrossAttention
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


if __name__=='__main__': unittest.main()
