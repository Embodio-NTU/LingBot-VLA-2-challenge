"""Action-space conversion and episode-local lifecycle, without executor edits."""
import hashlib
import copy
import numpy as np
import torch


def block_hash(block):
    return hashlib.sha256(np.ascontiguousarray(block, dtype=np.float32).tobytes()).hexdigest()


class ActionCodec:
    """Use the checkpoint's actual FeatureTransform, mapping and statistics."""
    def __init__(self, transform, norm_hash):
        self.transform = transform
        self.norm_hash = norm_hash
        self.horizon = transform.chunk_size
        self.dim = transform.model_config.max_action_dim
        if any(transform.action_subtract_state.values()) or transform.actions_convert_from_state:
            raise ValueError('RTC protocol currently requires absolute action targets')
        if len(transform.org_features['actions']) != 1:
            raise ValueError('Expected one concatenated robot action key')
        self.key = transform.org_features['actions'][0]
        # Upstream convert_features expects every string-mapped observation
        # key, even for action-only conversion. Keep its actual mapping code,
        # but restrict this private shallow copy to action keys.
        self.action_transform = copy.copy(transform)
        self.action_transform.key_mapping = {
            key: value for key, value in transform.key_mapping.items()
            if key in transform.actions
        }
        self.slices = []
        self.active_mask = torch.zeros(self.dim, dtype=torch.bool)
        offset = 0
        for joint in transform.feature_config.joints:
            key = 'action.'+joint
            width = transform.feature_config.joints_max_dim[joint]
            if key in transform.actions:
                if transform.normalizer.norm_type[key] != 'bounds_99_woclip':
                    raise ValueError(f'Unexpected normalization for {key}')
                stats = transform.normalizer.norm_stats[key]
                size = stats['mean'].shape[-1]
                if size > width:
                    raise ValueError('invalid action layout')
                # Shifting normalized cached actions assumes position-invariant
                # quantiles. Fail rather than silently use old horizon stats.
                for name in ('q01', 'q99'):
                    s = np.asarray(stats[name])
                    if s.ndim == 2 and not np.array_equal(s, np.broadcast_to(s[0], s.shape)):
                        raise ValueError('Horizon-dependent normalization needs physical realignment')
                self.slices.append((key, offset, size))
                self.active_mask[offset:offset+size] = True
            offset += width
        if offset > self.dim:
            raise ValueError('canonical action dimension is too small')

    def normalize(self, sent_block):
        physical = torch.as_tensor(np.asarray(sent_block), dtype=torch.float32).clone()
        if physical.ndim != 2 or physical.shape[0] != self.horizon or not torch.isfinite(physical).all():
            raise ValueError('Invalid final high-level target block')
        features = self.action_transform.convert_features({self.key: physical}, w_action=True)
        normalized = self.transform.normalizer.normalize(features)
        result = torch.zeros(self.horizon, self.dim, dtype=torch.float32)
        for key, offset, size in self.slices:
            result[:, offset:offset+size] = normalized[key].float()
        return result


def align_remaining(previous, executed):
    horizon = previous.shape[-2]
    if not isinstance(executed, int) or isinstance(executed, bool) or not 1 <= executed <= horizon:
        raise ValueError('actual executed count must be in [1,H]')
    target = torch.zeros_like(previous)
    length = horizon-executed
    if length:
        target[..., :length, :] = previous[..., executed:, :]
    return target, length


def crossfade(new, target, length, active_mask):
    """Linear old -> new blend in normalized space; padding stays unchanged."""
    if length == 0:
        return new.clone()
    if not 0 < length <= new.shape[-2] or target.shape != new.shape:
        raise ValueError('Invalid overlap shape')
    weight = (torch.linspace(1, 0, length, device=new.device, dtype=torch.float32)
              if length > 1 else torch.ones(1, device=new.device))
    out = new.clone()
    mask = active_mask.to(device=new.device)
    blended = weight[:, None]*target[..., :length, mask].float() + (1-weight[:, None])*new[..., :length, mask].float()
    out[..., :length, mask] = blended.to(new.dtype)
    return out


class ChunkState:
    def __init__(self, codec):
        self.codec = codec
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_physical = None
        self.block_id = 0
        self.sent_hash = None
        self.feedback_consumed = True

    def feedback(self, block_id=None, executed=None, sent_sha256=None, norm_sha256=None):
        if self.previous is None:
            if any(v is not None for v in (block_id, executed, sent_sha256, norm_sha256)):
                raise ValueError('First inference must not supply old block feedback')
            return None, 0
        if self.feedback_consumed:
            raise ValueError('Duplicate block feedback')
        if block_id != self.block_id or norm_sha256 != self.codec.norm_hash or sent_sha256 != self.sent_hash:
            raise ValueError('Stale block, normalization or dispatched-action hash')
        target, length = align_remaining(self.previous, executed)
        self.feedback_consumed = True
        return target, length

    def issue(self, final_physical):
        if not self.feedback_consumed:
            raise ValueError('Previous chunk was not acknowledged')
        # Cache the exact post-policy block exposed to the executor. Internal
        # gripper clipping/interpolation remains exclusively inside RoboTwin.
        self.previous_physical = np.array(final_physical, dtype=np.float32, copy=True)
        self.previous = self.codec.normalize(self.previous_physical).detach().clone()
        self.sent_hash = block_hash(self.previous_physical)
        self.block_id += 1
        self.feedback_consumed = False
        return dict(block_id=self.block_id, sent_sha256=self.sent_hash,
                    norm_sha256=self.codec.norm_hash)
