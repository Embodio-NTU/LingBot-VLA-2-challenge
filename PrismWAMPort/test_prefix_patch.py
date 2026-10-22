import unittest
import torch
from torch import nn
from prefix_patch import install_patch_projection,install_frozen_patch_projection


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_channels=3;self.temporal_patch_size=2;self.patch_size=3;self.embed_dim=7
        self.proj=nn.Conv3d(3,7,(2,3,3),stride=(2,3,3)).double()

    def forward(self,hidden):
        return self.proj(hidden.view(-1,3,2,3,3)).view(-1,7)


class PrefixPatchTests(unittest.TestCase):
    def test_projection_matches_convolution_for_distinct_patches(self):
        torch.manual_seed(14);module=PatchEmbed()
        inputs=torch.randn(2,3,4,54,dtype=torch.float64)
        expected=module(inputs)
        weight=module.proj.weight;bias=module.proj.bias
        install_patch_projection(module)
        torch.testing.assert_close(module(inputs),expected,rtol=1e-12,atol=1e-12)
        self.assertIs(module.proj.weight,weight);self.assertIs(module.proj.bias,bias)
        self.assertEqual(module(inputs).shape,(24,7))

    def test_patch_install_does_not_change_other_instances(self):
        first,second=PatchEmbed(),PatchEmbed()
        original=second.forward.__func__
        install_patch_projection(first)
        self.assertIs(second.forward.__func__,original)
        self.assertIsNot(first.forward.__func__,original)

    def test_rejects_overlapping_padded_or_dilated_convolution(self):
        for field,value in (('stride',(1,1,1)),('padding',(1,1,1)),('dilation',(2,1,1)),('groups',3)):
            module=PatchEmbed();setattr(module.proj,field,value)
            with self.assertRaises(ValueError):install_patch_projection(module)

    def test_shared_reference_modules_remain_unmodified(self):
        import copy
        reference=nn.Module();reference.qwenvl=nn.Module()
        reference.qwenvl.model=nn.Module();reference.qwenvl.model.visual=nn.Module()
        patch=PatchEmbed();reference.qwenvl.model.visual.patch_embed=patch
        wrapper=copy.copy(reference);wrapper._modules=dict(reference._modules)
        install_frozen_patch_projection(wrapper)
        optimized=wrapper.qwenvl.model.visual.patch_embed
        self.assertIs(reference.qwenvl.model.visual.patch_embed,patch)
        self.assertIs(patch.forward.__func__,PatchEmbed.forward)
        self.assertIsNot(optimized,patch)
        self.assertIs(optimized.proj.weight,patch.proj.weight)
        self.assertIs(optimized.proj.bias,patch.proj.bias)


if __name__=='__main__':unittest.main()
