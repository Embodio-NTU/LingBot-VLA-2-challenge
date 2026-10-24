"""Differentiable exact-source prefix, checkpointed by complete transformer layer."""
import torch
from torch.utils.checkpoint import checkpoint
from prefix import FrozenPrefix,clear_visual_cache

class TrainablePrefix(FrozenPrefix):
    def train(self,mode=True):
        # Preserve the parent's disabled input perturbation and all zero-dropout
        # inference semantics. Autograd depends on requires_grad, not train().
        return super().train(False)

    def forward(self,*,images,img_masks,lang_tokens,lang_masks,image_grid_thw):
        from lingbotvla.models.vla.lingbot_vla.utils import make_att_2d_masks
        from lingbotvla.models.vla.lingbot_vla.flex_attention import build_block_mask,flex_attention_with_block_mask
        # Never retain a learned positional/visual tensor across optimizer steps.
        clear_visual_cache(self.flow)
        embs,pad,att,pos,visual,deepstack=self.flow.embed_prefix(images,img_masks,lang_tokens,lang_masks,image_grid_thw=image_grid_thw)
        wrapper=self.flow.qwenvl_with_expert
        model=wrapper.qwenvl.model.language_model
        mask=make_att_2d_masks(pad,att)
        if wrapper.config.attention_implementation!='flex_cached':raise ValueError('Pinned prefix backend changed')
        block_mask=build_block_mask(mask,wrapper.qwenvl.config.text_config.num_attention_heads,embs.shape[1],embs.shape[1])
        hidden=embs
        for i,layer in enumerate(model.layers):
            def block(h,layer=layer,index=i):
                q,k,v=layer(h,compute_kqv=True)
                q,k,v=(torch.cat([x.float()],dim=1) for x in (q,k,v))
                q,k=wrapper.apply_mrope(q,k,pos)
                out=flex_attention_with_block_mask(q,k,v.float(),block_mask,q.shape[1])
                out=layer(h,out,0,h.shape[1],output_atten=True)
                return wrapper._apply_deepstack(out,index,visual,deepstack)
            hidden=checkpoint(block,hidden,use_reentrant=False) if torch.is_grad_enabled() else block(hidden)
        return model.norm(hidden),pad,{} # No inference KV cache is retained.

def checkpoint_vision(prefix):
    # The pinned visual blocks inherit an HF checkpointing mixin, but keep
    # evaluation mode for parity. Wrap the complete block explicitly instead.
    for block in prefix.flow.qwenvl_with_expert.qwenvl.model.visual.blocks:
        original=block.forward
        def forward(*args,_original=original,**kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_original,*args,use_reentrant=False,**kwargs)
            return _original(*args,**kwargs)
        block.forward=forward
