"""Temporary inference-only hooks for the supplied teammate sensitivity protocol."""
import importlib
from unittest.mock import patch

import torch


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prefix_layout(flow, inputs, length):
    from lingbotvla.models.vla.lingbot_vla.utils import prefix_query_token_spans
    queries = prefix_query_token_spans(
        prefix_len=length, num_task_tokens=flow.num_task_tokens,
        use_depth_align=flow.use_depth_align, use_future_depth=flow.use_future_depth,
        use_future_video=getattr(flow, 'use_future_video', False),
        use_future_video_cls=getattr(flow, 'use_future_video_cls', False),
        use_future_video_patch=getattr(flow, 'use_future_video_patch', True),
        future_video_share_future_depth_query=getattr(flow, 'future_video_share_future_depth_query', False))
    require(set(queries) == {'current_depth', 'future_depth'}, 'Unexpected query groups')
    grid = inputs['image_grid_thw'].detach().cpu().reshape(-1, 3)
    merge = flow.qwenvl_with_expert.qwenvl.config.vision_config.spatial_merge_size
    patches = [int(row.prod()) // (merge * merge) for row in grid]
    boundaries = bool(getattr(flow.config, 'qwen3vl_use_vision_boundaries', True))
    image_count = sum(patches) + (2 * len(patches) if boundaries else 0)
    language_count = inputs['lang_tokens'].shape[-1]
    result = dict(patch=(0, image_count), language=(image_count, image_count + language_count),
                  **queries)
    ordered = [result[name] for name in ('patch', 'language', 'current_depth', 'future_depth')]
    require(ordered[0][0] == 0 and ordered[-1][1] == length and
            all(a[1] == b[0] for a, b in zip(ordered, ordered[1:])), 'Token spans do not partition prefix')
    require(patches == [64, 64, 64] and boundaries and length == 286 and language_count == 72
            and all(b - a == 8 for a, b in queries.values()), 'Named condition counts do not match live layout')
    return {k: list(v) for k, v in result.items()}


class SensitivityHooks:
    """Both hooks installed even for identity. Restore weights/hooks on all exits.

    RGB prefill stays outside predict_noise and uses the true instruction. Depth
    edits affect its three denoised future latents, never depth_condition.
    """
    def __init__(self, policy, condition, seed, empty_context, layout,
                 adapter_module=None):
        self.policy, self.condition, self.seed = policy, condition, seed
        self.empty_context, self.layout = empty_context, layout
        self.module = adapter_module or importlib.import_module('adapter')
        self.payload_calls = self.noise_calls = 0
        self.seam_equal = False

    def __enter__(self):
        self.original_payload = self.policy.adapter.payload
        self.original_noise = self.module.predict_noise
        self.is_convex = getattr(self.policy.adapter, 'topology', None) in ('convex_replace_v2', 'segment_residual_v3')
        self.gates = [getattr(layer, 'gate' if self.is_convex else 'theta')
                      for layer in self.policy.adapter.layers]
        require(len(self.gates) == 40, 'Expected 40 adapter gates')
        self.saved_gates = [gate.detach().clone() for gate in self.gates]
        self.saved_gain = self.policy.adapter.gain if self.is_convex else None
        self.patches = []
        try:
            if self.condition in ('vlm_off(theta=0)', 'vlm_off(gain=0,gates=0)', 't5_empty_vlm_off'):
                with torch.no_grad():
                    for gate in self.gates:
                        gate.zero_()
                    if self.is_convex:
                        self.policy.adapter.set_gain(0.)
            for obj, name, replacement in ((self.policy.adapter, 'payload', self.payload),
                                            (self.module, 'predict_noise', self.noise)):
                manager = patch.object(obj, name, replacement)
                manager.start()
                self.patches.append(manager)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        for manager in reversed(self.patches):
            manager.stop()
        with torch.no_grad():
            for gate, original in zip(self.gates, self.saved_gates):
                gate.copy_(original)
            if self.is_convex:
                self.policy.adapter.set_gain(self.saved_gain)

    def payload(self, hidden, mask):
        self.payload_calls += 1
        context, padding = self.original_payload(hidden, mask)
        require(context.shape[:2] == (1, 286) and padding.dtype == torch.bool
                and padding.shape == (1, 1, 1, 286), 'Unexpected payload shape/mask')
        groups = {
            'payload_all286': ('patch', 'language', 'current_depth', 'future_depth'),
            'payload_lang_query88': ('language', 'current_depth', 'future_depth'),
            'payload_query16': ('current_depth', 'future_depth'),
            'payload_lang72': ('language',), 'payload_patch198': ('patch',),
        }
        if self.condition == 'payload_all286':
            # Preserve the exact objects and arithmetic for the seam control.
            self.seam_equal = True
        elif self.condition in groups:
            keep = torch.zeros_like(padding)
            for group in groups[self.condition]:
                a, b = self.layout[group]
                keep[..., a:b] = True
            padding = padding & keep
            require(bool(padding.any()), 'All-false VLM mask is forbidden')
        return context, padding

    def noise(self, model, **kwargs):
        call_index = self.noise_calls  # Explicit zero-based index, 0..9.
        self.noise_calls += 1
        require(self.noise_calls <= 10, 'Unexpected denoising step count')
        if self.condition in ('t5_empty', 't5_empty_vlm_off'):
            context, mask = kwargs['context'], kwargs['context_mask']
            empty, empty_mask = self.empty_context
            require(context.shape[:2] == (1, 129) and mask.shape == (1, 129)
                    and empty.shape[:2] == (1, 128) and empty_mask.shape == (1, 128),
                    'Expected 128 T5 positions followed by one proprio token')
            replacement, replacement_mask = context.clone(), mask.clone()
            replacement[:, :128] = empty.to(context)
            replacement_mask[:, :128] = empty_mask.to(mask)
            require(torch.equal(replacement[:, 128:], context[:, 128:]) and
                    torch.equal(replacement_mask[:, 128:], mask[:, 128:]), 'Proprio changed')
            kwargs['context'], kwargs['context_mask'] = replacement, replacement_mask
        if self.condition in ('depth_zero', 'depth_noise'):
            depth = kwargs['depth']
            require(depth.ndim == 5 and depth.shape[2] == 3, 'Expected three future depth latents')
            if self.condition == 'depth_zero':
                kwargs['depth'] = torch.zeros_like(depth)
            else:
                generator = torch.Generator(device=depth.device).manual_seed(self.seed + call_index)
                kwargs['depth'] = torch.randn(depth.shape, device=depth.device, dtype=depth.dtype,
                                              generator=generator)
        if self.condition == 'clip_off':
            kwargs['depth_clip_keep'] = torch.zeros(1, device=kwargs['depth'].device, dtype=torch.bool)
        return self.original_noise(model, **kwargs)

    def receipt(self):
        require(self.payload_calls == 1 and self.noise_calls == 10, 'Hooks did not cover the complete prediction')
        return dict(payload_calls=self.payload_calls, noise_calls=self.noise_calls,
                    payload_seam_bitwise_equal=self.seam_equal, noise_call_index_base=0,
                    vlm_disable_semantics='gain_and_all_gate_offsets_zero' if self.is_convex else 'all_theta_zero')
