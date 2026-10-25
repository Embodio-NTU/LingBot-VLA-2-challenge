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
from s1_port import (ADAPTER_FORMATS, REGRAFT_FORMATS, TOPOLOGY_V1, TOPOLOGY_V3,
                     GateControl, effective_gain, mix_image_ports, normalized_layout,
                     resolve_segment_bounds, rms_scale, segment_count, segment_residual,
                     trainable_names)


class BranchLoRA(nn.Module):
    def __init__(self, width, output, rank=32):
        super().__init__()
        self.a = nn.Linear(width, rank, bias=False)
        self.b = nn.Linear(rank, output, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.a(x))  # alpha=rank, hence scale=1


def bounded(base, delta, ratio):
    """base+delta with each token's delta capped at ratio*||base|| (None: unbounded legacy).

    The upstream ImageTextCrossAttention RMS-normalizes k but not v, so an
    unbounded v LoRA is free to grow (step900: ||vlm_v||/||v_img|| median 108).
    The cap is a detached per-token factor: at or under the bound it is exactly
    1, and it never introduces norm-at-zero gradients.
    """
    if ratio is None:
        return base + delta
    with torch.no_grad():
        cap = ratio * base.float().norm(dim=-1, keepdim=True)
        scale = (cap / delta.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)
    return base + delta * scale.to(delta.dtype)


class GatedCrossAttention(ImageTextCrossAttention):
    @classmethod
    def from_original(cls, original, rank=32, lora_bound=None):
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
        new.lora_bound = lora_bound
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
        k = self.norm_k_img(bounded(self.k_img(vlm), self.vlm_k(vlm), self.lora_bound))
        v = bounded(self.v_img(vlm), self.vlm_v(vlm), self.lora_bound)
        extra = flash_attention(q, k, v, self.num_heads, vlm_mask)
        # Always compute at theta=0: gate derivatives must survive.
        out = out + (0.5 * self.theta.tanh()).to(out.dtype) * extra
        return self.o(out)

    def effective_gain(self):
        return .5 * self.theta.float().tanh()


class MixedImageCrossAttention(ImageTextCrossAttention):
    """Convex CLIP->VLM replacement of the depth expert's single image port.

    Both sources traverse the SAME frozen `k_img`/`v_img`/`norm_k_img`, so the
    VLM's v is produced by exactly the operator CLIP's v is, and the v1 blowup
    (`||vlm_v||/||v_img||` median 108.6) cannot recur. The scheduled gain lives
    on the adapter; `gate` is a per-layer bounded offset on top of it.
    """
    @classmethod
    def from_original(cls, original, gate_offset=0.):
        # Preserve original parameter objects, arithmetic, and dtype.
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        for name, module in original.named_children():
            new.add_module(name, module)
        new.num_heads = original.num_heads
        new.attn_hidden_dim = original.attn_hidden_dim
        weight = original.k_img.weight
        new.gate = nn.Parameter(torch.zeros((), device=weight.device, dtype=torch.float32))
        new.gain = 0.
        new.gate_offset = float(gate_offset)
        return new

    def effective_gain(self):
        return effective_gain(self.gain, self.gate, self.gate_offset)

    def forward(self, x, ctx, ctx_mask=None):
        if len(ctx) == 2:
            return super().forward(x, ctx, ctx_mask)
        image, text, vlm, vlm_mask = ctx[:4]
        clip_keep = ctx[4] if len(ctx) == 5 else None
        q = self.norm_q(self.q(x))
        out = flash_attention(q, self.norm_k(self.k(text)), self.v(text), self.num_heads, ctx_mask)
        clip_out = flash_attention(q, self.norm_k_img(self.k_img(image)), self.v_img(image), self.num_heads)
        matched = vlm * rms_scale(vlm, image, vlm_mask).to(vlm.dtype)
        # Always compute at gain=0: the gate derivative must survive.
        vlm_out = flash_attention(q, self.norm_k_img(self.k_img(matched)), self.v_img(matched),
                                  self.num_heads, vlm_mask)
        out = out + mix_image_ports(clip_out, vlm_out, self.effective_gain(), clip_keep)
        return self.o(out)


class SegmentResidual(nn.Module):
    """Per-segment correction on the shared projection, identity at init.

    One parameter row per prefix segment, not per token: the language block is
    right-padded to a fixed `tokenizer_max_length`, so the segment boundaries are
    the same on every sample. See s1_port.segment_residual for the arithmetic and
    for why this is per-channel rather than one scale per segment.
    """
    def __init__(self, segments, width, rank, like):
        super().__init__()
        if segments < 2 or width < 1 or rank < 0:
            raise ValueError('Invalid segment residual shape')
        self.segments, self.width, self.rank = int(segments), int(width), int(rank)
        self.scale = nn.Parameter(torch.zeros(segments, width).to(like))
        self.shift = nn.Parameter(torch.zeros(segments, width).to(like))
        if rank:
            # `down` must be nonzero or `up` has no gradient path, exactly as in
            # BranchLoRA; `up` is zero so the delta starts at identity.
            down = torch.empty(segments, width, rank)
            nn.init.kaiming_uniform_(down, a=5**.5)
            self.down = nn.Parameter(down.to(like))
            self.up = nn.Parameter(torch.zeros(segments, rank, width).to(like))

    def forward(self, projected, bounds):
        return segment_residual(projected, bounds, self.scale, self.shift,
                                getattr(self, 'down', None), getattr(self, 'up', None))


class DepthAdapter(GateControl, nn.Module):
    def __init__(self, model, rank=32, lora_bound=None, topology=TOPOLOGY_V1, gate_offset=0.,
                 segment_rank=0, segment_layout=None, prefix_trainable=False):
        super().__init__()
        if topology not in ADAPTER_FORMATS:
            raise ValueError('Unknown adapter topology: ' + repr(topology))
        if topology != TOPOLOGY_V1 and lora_bound is not None:
            raise ValueError('The convex replacement port has no LoRA to bound')
        if lora_bound is not None and not lora_bound > 0:
            raise ValueError('LoRA bound must be positive or None')
        if topology != TOPOLOGY_V3 and (segment_rank or segment_layout is not None):
            raise ValueError('The per-segment residual belongs to the segment_residual_v3 port')
        if topology != TOPOLOGY_V3 and prefix_trainable:
            raise ValueError('Training the LingBot prefix requires the segment_residual_v3 port')
        if topology == TOPOLOGY_V3 and not segment_layout:
            raise ValueError('The per-segment residual needs the frozen prefix layout')
        self.topology = topology
        self.lora_bound = lora_bound
        self.gate_offset = float(gate_offset)
        self.gain = 0.
        # When the prefix is trainable the payload legitimately carries a graph;
        # the frozen-prefix assertion in payload() would otherwise fire on it.
        self.prefix_trainable = bool(prefix_trainable)
        self.segment_layout = normalized_layout(segment_layout)
        self._bounds = None
        model.requires_grad_(False)
        if model.rgb_expert.blocks is not model.video_expert.blocks:
            raise ValueError('RGB/depth shared block identity lost')
        if len(model.video_expert.blocks) != 40:
            raise ValueError('Expected the released 40-layer Star backbone')
        weight = model.video_expert.img_emb.proj[1].weight
        self.projection = nn.Linear(2560, 1280).to(weight)
        self.segment_rank = int(segment_rank)
        if topology == TOPOLOGY_V3:
            self.residual = SegmentResidual(segment_count(self.segment_layout[1]),
                                            self.projection.out_features, self.segment_rank, weight)
        for block in model.video_expert.blocks:
            if isinstance(block.cross_attn, (GatedCrossAttention, MixedImageCrossAttention)):
                raise ValueError('Adapter already installed')
            block.cross_attn = (GatedCrossAttention.from_original(block.cross_attn, rank, lora_bound)
                                if topology == TOPOLOGY_V1 else
                                MixedImageCrossAttention.from_original(block.cross_attn, self.gate_offset))
        # Reference without registering the frozen model as adapter state.
        object.__setattr__(self, '_model', model)
        self.layers = nn.ModuleList([b.cross_attn for b in model.video_expert.blocks])
        expected = trainable_names(topology, len(self.layers), self.segment_rank)
        actual = {n for n, p in self.named_parameters() if p.requires_grad}
        if actual != expected:
            raise ValueError('Installed topology does not match its declared trainable set')

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def segment_bounds(self, prefix_len):
        """Resolve and pin the segment map from the live prefix length.

        Done on first use rather than in __init__ because the prefix length is a
        property of the frozen source's forward, not of its config; the number of
        segments is known up front and is what the parameters are sized by.
        """
        if self._bounds is None:
            lang_len, query_sizes = self.segment_layout
            self._bounds = resolve_segment_bounds(prefix_len, lang_len, query_sizes)
            if len(self._bounds) != self.residual.segments:
                raise ValueError('Resolved prefix segments differ from the installed residual')
        elif self._bounds[-1][2] != prefix_len:
            raise ValueError('LingBot prefix length changed between payloads')
        return self._bounds

    def payload(self, hidden, mask=None):
        if hidden.requires_grad and not self.prefix_trainable:
            raise ValueError('LingBot prefix must be frozen/detached')
        w = self.projection.weight
        projected = self.projection(hidden.to(w))
        if self.topology == TOPOLOGY_V3:
            projected = self.residual(projected, self.segment_bounds(int(hidden.shape[1])))
        context = self._model.video_expert.img_emb(projected)
        if mask is not None:
            mask = mask[:, None, None, :].to(device=w.device, dtype=torch.bool)
        return context, mask

    def save(self, path, provenance):
        state = {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}
        payload = {'format': ADAPTER_FORMATS[self.topology], 'state': state, 'provenance': provenance,
                   'topology': self.topology, 'lora_bound': self.lora_bound,
                   'gate_offset': self.gate_offset, 'gain': self.gain}
        if self.topology == TOPOLOGY_V3:
            # A residual row is bound to the prefix segment it was trained on, so
            # the layout travels with it: a reload under a different split is then
            # refused instead of silently permuting the rows.
            payload.update(segment_rank=self.segment_rank, segment_layout=self.segment_layout,
                           prefix_trainable=self.prefix_trainable)
        torch.save(payload, path)

    def load(self, path):
        saved = torch.load(Path(path), map_location='cpu', weights_only=True)
        if saved['format'] != ADAPTER_FORMATS[self.topology]:
            raise ValueError('Unexpected adapter format')
        if saved.get('topology', TOPOLOGY_V1) != self.topology:
            raise ValueError('Adapter topology differs')
        # Weights trained under one injection bound are not valid under another.
        if saved.get('lora_bound') != self.lora_bound:
            raise ValueError('Adapter LoRA bound differs')
        if self.topology != TOPOLOGY_V1 and saved.get('gate_offset') != self.gate_offset:
            raise ValueError('Adapter gate offset cap differs')
        if self.topology == TOPOLOGY_V3:
            if saved.get('segment_rank') != self.segment_rank:
                raise ValueError('Adapter segment residual rank differs')
            if normalized_layout(saved.get('segment_layout')) != self.segment_layout:
                raise ValueError('Adapter prefix segment layout differs')
        expected = {n: p for n, p in self.named_parameters() if p.requires_grad}
        if expected.keys() != saved['state'].keys():
            raise ValueError('Adapter keys differ')
        with torch.no_grad():
            for n, p in expected.items():
                if p.shape != saved['state'][n].shape:
                    raise ValueError(f'Adapter shape differs: {n}')
                p.copy_(saved['state'][n])
        if self.topology != TOPOLOGY_V1:
            self.set_gain(saved['gain'])
        return saved['provenance']

    def load_projection(self, path):
        """Graft an earlier topology's regrafted tensors into a fresh adapter.

        v1 -> v2: the v1 checkpoint's per-block LoRA and `theta` have no v2
        counterpart and are dropped by `s1_regraft.py`; only the 2560->1280
        projection transfers, and it transfers unchanged because `projection` is
        applied per token with no positional parameters.

        v2 -> v3: the ENTIRE v2 trainable set transfers -- projection and the 40
        per-layer gates -- because v3 is v2 plus a residual that is exact identity
        at initialisation. Whatever is not in the payload is therefore the newly
        introduced surface and is reported as such.

        Call this BEFORE the optimizer is built so the FP32 masters are
        initialised from it; Adam moments and the sampler deliberately start
        empty, so this is a new run's initial condition and not a resume.
        """
        if self.topology not in REGRAFT_FORMATS:
            raise ValueError('The warm start targets the convex replacement ports')
        saved = torch.load(Path(path), map_location='cpu', weights_only=True)
        if saved['format'] != REGRAFT_FORMATS[self.topology]:
            raise ValueError('Unexpected regraft format')
        # 'projection' is the original v1->v2 key; 'tensors' is the general one.
        values = saved['tensors'] if 'tensors' in saved else saved['projection']
        trainable = {n: p for n, p in self.named_parameters() if p.requires_grad}
        live = {n: p for n, p in trainable.items() if n in values}
        if live.keys() != values.keys():
            raise ValueError('Regraft tensor keys differ')
        with torch.no_grad():
            for name, p in live.items():
                value = values[name]
                if p.shape != value.shape:
                    raise ValueError(f'Regraft tensor shape differs: {name}')
                if not torch.isfinite(value).all():
                    raise ValueError(f'Nonfinite regraft tensor: {name}')
                p.copy_(value)
        return {'regrafted': sorted(live), 'parameters': sum(p.numel() for p in live.values()),
                'fresh': sorted(set(trainable) - set(live)),
                'source': saved['source'], 'dropped': saved['dropped']}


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


def flow_loss(predictions, targets, timesteps, schedulers, valid_masks=None, weights=(1., 1.)):
    """Reconstructed objective, not a claim about unpublished Star training.

    `weights` scale the depth (index 0) and action (index 1) terms in the total;
    the returned per-term losses stay unweighted for logging.
    """
    if len(weights) != len(predictions) or any(w < 0 for w in weights):
        raise ValueError('One nonnegative weight per flow term')
    losses = []
    for i, (pred, target, timestep, scheduler) in enumerate(zip(predictions, targets, timesteps, schedulers)):
        if valid_masks is None:
            per_example = (pred.float() - target.float()).square().flatten(1).mean(1)
        else:
            from s1_logic import masked_mse
            per_example = masked_mse(pred, target, valid_masks[i], 2 if i == 0 else 1)
        losses.append((per_example * scheduler.training_weight(timestep)).mean())
    return sum(w * x for w, x in zip(weights, losses)), losses


@torch.no_grad()
def encode_clip_batch(model, history):
    # Release's single-example encoding retained exactly for each example.
    return torch.cat([model._encode_clip(item[None]) for item in history], dim=0)


@torch.no_grad()
def encode_depth_batch(model, depth):
    return torch.cat([model._encode_input_image_latents_tensor(
        item[None].to(device=model.device,dtype=model.torch_dtype)) for item in depth],dim=0)
