"""S0-only depth-context adapter for the pinned PrismWAM-Star release.

No upstream source is patched. RGB and depth retain their shared block objects.
The additional context is explicit and local to a differentiable depth call.
"""
from pathlib import Path
import torch
from torch import nn
from prismwam.models.prismwam_star.dit import ImageTextCrossAttention
from prismwam.models.wan22.wan_video_dit import flash_attention
from prismwam.models.wan22.rgb_depth_action import build_rgb_depth_action_attention_mask


class BranchLoRA(nn.Module):
    def __init__(self, width, output, rank=32):
        super().__init__()
        self.a = nn.Linear(width, rank, bias=False)
        self.b = nn.Linear(rank, output, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.a(x))  # alpha=rank, hence scale=1


class GatedCrossAttention(ImageTextCrossAttention):
    @classmethod
    def from_original(cls, original, rank=32):
        # Preserve original parameter objects, arithmetic, and dtype.
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        for name, module in original.named_children():
            new.add_module(name, module)
        new.num_heads = original.num_heads
        new.attn_hidden_dim = original.attn_hidden_dim
        weight = original.k_img.weight
        new.theta = nn.Parameter(torch.zeros((), device=weight.device, dtype=torch.float32))
        new.vlm_k = BranchLoRA(weight.shape[1], weight.shape[0], rank).to(weight)
        new.vlm_v = BranchLoRA(weight.shape[1], weight.shape[0], rank).to(weight)
        return new

    def forward(self, x, ctx, ctx_mask=None):
        if len(ctx) == 2:
            return super().forward(x, ctx, ctx_mask)
        image, text, vlm, vlm_mask = ctx[:4]
        q = self.norm_q(self.q(x))
        out = flash_attention(q, self.norm_k(self.k(text)), self.v(text), self.num_heads, ctx_mask)
        clip_out = flash_attention(q, self.norm_k_img(self.k_img(image)), self.v_img(image), self.num_heads)
        if len(ctx) == 5:
            clip_out = clip_out * ctx[4].to(clip_out).reshape(-1, 1, 1)
        out = out + clip_out
        k = self.norm_k_img(self.k_img(vlm) + self.vlm_k(vlm))
        v = self.v_img(vlm) + self.vlm_v(vlm)
        extra = flash_attention(q, k, v, self.num_heads, vlm_mask)
        # Always compute at theta=0: gate derivatives must survive.
        out = out + (0.5 * self.theta.tanh()).to(out.dtype) * extra
        return self.o(out)


class DepthAdapter(nn.Module):
    def __init__(self, model, rank=32):
        super().__init__()
        model.requires_grad_(False)
        if model.rgb_expert.blocks is not model.video_expert.blocks:
            raise ValueError('RGB/depth shared block identity lost')
        if len(model.video_expert.blocks) != 40:
            raise ValueError('Expected the released 40-layer Star backbone')
        weight = model.video_expert.img_emb.proj[1].weight
        self.projection = nn.Linear(2560, 1280).to(weight)
        for block in model.video_expert.blocks:
            if isinstance(block.cross_attn, GatedCrossAttention):
                raise ValueError('Adapter already installed')
            block.cross_attn = GatedCrossAttention.from_original(block.cross_attn, rank)
        # Reference without registering the frozen model as adapter state.
        object.__setattr__(self, '_model', model)
        self.layers = nn.ModuleList([b.cross_attn for b in model.video_expert.blocks])

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def payload(self, hidden, mask=None):
        if hidden.requires_grad:
            raise ValueError('LingBot prefix must be frozen/detached')
        w = self.projection.weight
        projected = self.projection(hidden.to(w))
        context = self._model.video_expert.img_emb(projected)
        if mask is not None:
            mask = mask[:, None, None, :].to(device=w.device, dtype=torch.bool)
        return context, mask

    def save(self, path, provenance):
        state = {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}
        torch.save({'format': 'lingbot_star_depth_adapter_v1', 'state': state, 'provenance': provenance}, path)

    def load(self, path):
        saved = torch.load(Path(path), map_location='cpu', weights_only=True)
        if saved['format'] != 'lingbot_star_depth_adapter_v1':
            raise ValueError('Unexpected adapter format')
        expected = {n: p for n, p in self.named_parameters() if p.requires_grad}
        if expected.keys() != saved['state'].keys():
            raise ValueError('Adapter keys differ')
        with torch.no_grad():
            for n, p in expected.items():
                if p.shape != saved['state'][n].shape:
                    raise ValueError(f'Adapter shape differs: {n}')
                p.copy_(saved['state'][n])
        return saved['provenance']


def predict_noise(model, *, rgb_pre, rgb_cache, depth, depth_condition, clip_fea,
                  action, timestep_depth, timestep_action, context, context_mask,
                  vlm_payload=None, depth_clip_keep=None, depth_context_mask=None,
                  drop_depth_rgb_edge=None):
    """Differentiable release-equivalent core; all three depth positions denoise."""
    depth_pre = model.video_expert.pre_dit(x=depth, timestep=timestep_depth,
        context=context, context_mask=context_mask if depth_context_mask is None else depth_context_mask, clip_fea=clip_fea,
        condition_latents=depth_condition)
    if vlm_payload is not None:
        depth_pre['context'] = (*depth_pre['context'], *vlm_payload)
        if depth_clip_keep is not None:
            depth_pre['context'] = (*depth_pre['context'], depth_clip_keep)
    elif depth_clip_keep is not None:
        raise ValueError('Selective CLIP dropout requires the installed depth adapter payload')
    action_pre = model.action_expert.pre_dit(action_tokens=action,
        timestep=timestep_action, context=context, context_mask=context_mask)
    rgb_len = int(rgb_pre['tokens'].shape[1])
    depth_len = int(depth_pre['tokens'].shape[1])
    mask = build_rgb_depth_action_attention_mask(
        rgb_self_mask=torch.ones((rgb_len, rgb_len), dtype=torch.bool, device=model.device),
        depth_self_mask=torch.ones((depth_len, depth_len), dtype=torch.bool, device=model.device),
        action_seq_len=int(action_pre['tokens'].shape[1]), rgb_condition_seq_len=rgb_len)
    if drop_depth_rgb_edge is not None:
        from s1_logic import depth_rgb_edge_mask
        mask = depth_rgb_edge_mask(mask, depth.shape[0], rgb_len, depth_len, drop_depth_rgb_edge)
    outputs = model.mot.forward_with_prefix_expert_cache(prefix_expert_name='rgb',
        prefix_kv_cache=rgb_cache,
        embeds_all={'video': depth_pre['tokens'], 'action': action_pre['tokens']},
        attention_mask=mask,
        freqs_all={'video': depth_pre['freqs'], 'action': action_pre['freqs']},
        context_all={name: model._text_context_payload(pre['context'], pre['context_mask'])
                     for name, pre in (('video', depth_pre), ('action', action_pre))},
        t_mod_all={'video': depth_pre['t_mod'], 'action': action_pre['t_mod']})
    return model.video_expert.post_dit(outputs['video'], depth_pre), model.action_expert.post_dit(outputs['action'], action_pre)


def flow_loss(predictions, targets, timesteps, schedulers, valid_masks=None):
    """Reconstructed objective, not a claim about unpublished Star training."""
    losses = []
    for i, (pred, target, timestep, scheduler) in enumerate(zip(predictions, targets, timesteps, schedulers)):
        if valid_masks is None:
            per_example = (pred.float() - target.float()).square().flatten(1).mean(1)
        else:
            from s1_logic import masked_mse
            per_example = masked_mse(pred, target, valid_masks[i], 2 if i == 0 else 1)
        losses.append((per_example * scheduler.training_weight(timestep)).mean())
    return sum(losses), losses


@torch.no_grad()
def encode_clip_batch(model, history):
    # Release's single-example encoding retained exactly for each example.
    return torch.cat([model._encode_clip(item[None]) for item in history], dim=0)


@torch.no_grad()
def encode_depth_batch(model, depth):
    return torch.cat([model._encode_input_image_latents_tensor(
        item[None].to(device=model.device,dtype=model.torch_dtype)) for item in depth],dim=0)
