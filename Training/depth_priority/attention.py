"""Action-side partial RGB cut; installed as lingbotvla/models/vla/lingbot_vla/depth_priority.py.

Only the suffix (state/action) rows lose attention to a sampled subset of RGB
patch columns. Prefix rows -- language, current/future depth queries and video
queries -- keep full RGB access, so geometry still flows to the action expert
through the depth tokens (PrismWAM: action reads depth, not raw RGB).
"""
import torch


def visual_unit_ids(visual_pos_masks, granularity):
    """Column -> unit index: each patch token, or each contiguous patch run (one camera view)."""
    if granularity == 'token':
        return torch.arange(visual_pos_masks.shape[1], device=visual_pos_masks.device).expand_as(visual_pos_masks)
    # Vision start/end tokens separate views, so each view is one contiguous run.
    starts = visual_pos_masks.clone()
    starts[:, 1:] &= ~visual_pos_masks[:, :-1]
    return torch.cumsum(starts.long(), dim=1).clamp(max=visual_pos_masks.shape[1] - 1)


def cut_action_to_rgb_(att_2d_masks, suffix_row_start, visual_pos_masks, ratio, granularity='view'):
    """Hide each RGB unit from suffix rows with per-sample probability ``ratio`` [B].

    A zero ratio leaves the sample untouched. Shapes stay static, so the cut is
    safe under torch.compile and the BlockMask is still built once per forward.
    """
    prefix_len = visual_pos_masks.shape[1]
    uniform = torch.rand(visual_pos_masks.shape, device=visual_pos_masks.device)
    uniform = torch.gather(uniform, 1, visual_unit_ids(visual_pos_masks, granularity))
    cut = visual_pos_masks & (uniform < ratio.to(uniform.dtype)[:, None])
    att_2d_masks[:, suffix_row_start:, :prefix_len] &= ~cut[:, None, :]
    fraction = cut.sum() / visual_pos_masks.sum().clamp(min=1)
    return att_2d_masks, fraction.detach()
