"""Depth-expert image-port arithmetic for the convex CLIP->VLM replacement.

Kept free of any `prismwam` import so the gain schedule, the convex mix and the
RMS match are unit-testable on a machine without the full stack.

Why replace rather than add a parallel residual (v1 `lora_residual_v1`):

* The depth expert's CLIP port is not part of PrismWAM-Star's published design
  (arXiv:2610.26564 describes RGB/depth/action chain attention over a frozen
  T5+proprio context `C`; no CLIP encoder appears in the paper or its Table 3
  ablations). It is inherited Wan 2.2 I2V plumbing.
* Measured: zeroing it moves the action chunk 0.00569 rad = 0.53x this batch's
  seed jitter (0.0107 rad), over the line on 1/20 fixtures -> NOT_LOAD_BEARING
  (Results/evaluation/prismwam-ablation-step100-20261024). So the slot is idle
  and type-correct, and handing it to the VLM costs almost nothing.
* v1 routed the VLM through its own rank-32 k/v LoRA *beside* the frozen
  projection. Upstream `ImageTextCrossAttention` RMS-normalizes k but not v, so
  the delta grew unchecked on the v path: `||vlm_v||/||v_img||` median 108.6
  (docs/prismwam_s1_regression_diagnosis.md). Sending both sources through the
  SAME frozen `k_img`/`v_img`/`norm_k_img` makes that failure impossible by
  construction and deletes 26,214,440 of 29,492,520 trainable parameters.
"""
import math

import torch

TOPOLOGY_V1 = 'lora_residual_v1'
TOPOLOGY_V2 = 'convex_replace_v2'
TOPOLOGY_V3 = 'segment_residual_v3'
TOPOLOGIES = (TOPOLOGY_V1, TOPOLOGY_V2, TOPOLOGY_V3)
# On-disk format tags. They live here rather than in adapter.py so the tools that
# only rearrange payloads (s1_regraft.py, s1_export_snapshot.py and their tests)
# stay importable without the prismwam package.
ADAPTER_FORMATS = {TOPOLOGY_V1: 'lingbot_star_depth_adapter_v1',
                   TOPOLOGY_V2: 'lingbot_star_depth_adapter_v2',
                   TOPOLOGY_V3: 'lingbot_star_depth_adapter_v3'}
REGRAFT_FORMAT = 'lingbot_star_depth_regraft_v2'
REGRAFT_FORMAT_V3 = 'lingbot_star_depth_regraft_v3'
# Keyed by the topology the warm start is FOR, not the one it came from.
REGRAFT_FORMATS = {TOPOLOGY_V2: REGRAFT_FORMAT, TOPOLOGY_V3: REGRAFT_FORMAT_V3}
# v1 -> v2 drops everything but the projection; v2 -> v3 keeps the whole v2
# trainable set, because v3 is v2 plus a residual that starts at identity.
REGRAFT_SOURCE = {TOPOLOGY_V2: TOPOLOGY_V1, TOPOLOGY_V3: TOPOLOGY_V2}
# Prefix segments the per-segment residual is built over. Not a constant list:
# the names and sizes are read off the frozen source's own layout helper (see
# resolve_segment_bounds), which is why only the two derived blocks are named.
DERIVED_SEGMENTS = ('patch', 'language')


def scheduled_gain(update, start_updates, ramp_updates, target, initial=0.):
    """Deterministic replacement fraction for a zero-based optimizer update.

    The schedule is deliberately NOT learned. Under v1 the objective's global
    minimum was "adapter does nothing": `anchor_action` is exactly zero at gate
    zero, so opening the gate could only raise it. The optimizer complied and
    after 100 updates `|0.5*tanh(theta)|` peaked at 0.0012, with the whole
    payload worth 0.00134 rad = 0.12x seed jitter. Forcing the port open removes
    that escape and turns the question into "learn a projection the open port
    can use", which the anchor then supervises.

    `initial` is the gain the ramp departs FROM, and exists for v3. A v3 run
    warm-starts from a v2 checkpoint that already finished its ramp at
    `gate_target`, and its per-segment residual is zero-init precisely so that
    update 0 reproduces that endpoint exactly. Leaving the schedule to restart
    from 0 would spend the first update evaluating pure-CLIP Star instead, which
    is a different function from the one being continued. At the default of 0
    this is the original schedule unchanged, including the `target == 0` arm.
    """
    if target < 0 or start_updates < 0 or ramp_updates < 1:
        raise ValueError('Invalid gate schedule')
    if not 0. <= initial <= max(target, 0.):
        raise ValueError('Initial gain must lie in [0, target]')
    if update < 0:
        raise ValueError('Negative update')
    if target == 0 or update < start_updates:
        return float(initial)
    return float(initial) + (float(target) - float(initial)) * min(1., (update - start_updates) / ramp_updates)


def effective_gain(gain, gate, offset):
    """clamp(scheduled + offset*tanh(gate), 0, 1) as a differentiable tensor.

    `offset` caps how far each layer may deviate from the schedule, so a layer
    the replacement genuinely hurts can back off without any layer being able to
    close the port outright.
    """
    if offset < 0:
        raise ValueError('Gate offset cap must be nonnegative')
    value = gate.float().tanh() * offset + torch.as_tensor(
        float(gain), device=gate.device, dtype=torch.float32)
    return value.clamp(0., 1.)


def token_rms(x, mask=None):
    """Per-example RMS over real tokens only; padded keys never enter the mix.

    The LingBot prefix is padded to a fixed 286 positions and the pad slots still
    carry nonzero decoder activations, so an unmasked mean mixes in keys that
    `flash_attention` is about to discard.
    """
    x = x.float()
    if mask is None:
        return x.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
    keep = mask.reshape(x.shape[0], x.shape[1], 1).to(device=x.device, dtype=x.dtype)
    total = keep.sum(dim=(-2, -1), keepdim=True).clamp_min(1.) * x.shape[-1]
    return (x.pow(2) * keep).sum(dim=(-2, -1), keepdim=True).div(total).sqrt()


def rms_scale(source, reference, mask=None):
    """Detached per-example factor matching `source` token RMS to `reference`.

    This is insurance, not the load-bearing scale fix. Both port contexts are
    produced by the SAME frozen `img_emb`, whose released `MLPProj` both starts
    and ends in a LayerNorm, so the projection's output is renormalised before
    the frozen MLP and the two contexts already leave it at nearly equal token
    RMS; the measured factor should sit near 1 and is logged as such. What it
    actually guards is the case where the projection drives `img_emb` into a
    regime where that no longer holds. Detached, so it never changes the
    gradient direction on `projection`; computed in the same 5120-d space that
    feeds `k_img`/`v_img`. A zero-RMS reference falls back to 1 rather than
    silently muting the port.
    """
    if source.ndim != 3 or reference.ndim != 3 or source.shape[0] != reference.shape[0]:
        raise ValueError('Expected matching-batch [B,N,D] port contexts')
    s = token_rms(source, mask)
    r = token_rms(reference)
    return torch.where(r > 0, r / s.clamp_min(1e-6), torch.ones_like(r)).detach()


def mix_image_ports(clip_out, vlm_out, gain, clip_keep=None):
    """(1-g)*CLIP + g*VLM, with the training-time CLIP-drop applied first.

    At g=0 this is bit-identical to the released `out + clip_out`: the factors
    are exactly 1.0 and 0.0, so `s1_train.py`'s zero-gate exactness assertion
    still holds. At g=1 the port is the VLM alone, which is also what
    `clip_keep=0` already produces, so the existing `clip_drop` dropout becomes
    an exposure schedule for the deployment condition instead of a third
    distribution.
    """
    if clip_out.shape != vlm_out.shape:
        raise ValueError('Port outputs must share shape')
    if clip_keep is not None:
        clip_out = clip_out * clip_keep.to(clip_out).reshape(-1, 1, 1)
    g = gain.to(clip_out.dtype) if torch.is_tensor(gain) else clip_out.new_tensor(float(gain))
    return (1 - g) * clip_out + g * vlm_out


def resolve_segment_bounds(prefix_len, lang_len, query_sizes):
    """Contiguous (name, start, end) bounds for the LingBot prefix segments.

    `query_sizes` is the ordered (name, count) tail layout taken from the frozen
    source's own `lingbotvla...utils.prefix_query_token_spans`, so the review's
    198/72/8/8 split is never restated here. Only two facts are asserted: the
    task queries are the prefix tail, and the image block is whatever precedes
    the language tokens.

    The split is resolvable at all because the language block is right-padded to
    a fixed `tokenizer_max_length` (72 in the pinned config), so the boundaries
    are the same on every sample and the residual below can own one parameter
    row per segment rather than per token.
    """
    query_sizes = tuple((str(name), int(count)) for name, count in query_sizes)
    if not query_sizes or any(count < 1 for _, count in query_sizes) or lang_len < 1:
        raise ValueError('Expected a language block and at least one task query segment')
    if len(set(name for name, _ in query_sizes) | set(DERIVED_SEGMENTS)) != len(query_sizes) + 2:
        raise ValueError('Task query names collide with the derived prefix segments')
    patch_end = int(prefix_len) - sum(count for _, count in query_sizes) - int(lang_len)
    if patch_end <= 0:
        raise ValueError('No image block left before the language tokens')
    bounds = [('patch', 0, patch_end), ('language', patch_end, patch_end + lang_len)]
    cursor = patch_end + lang_len
    for name, count in query_sizes:
        bounds.append((name, cursor, cursor + count))
        cursor += count
    if cursor != int(prefix_len):
        raise ValueError('Prefix segments do not cover the prefix')
    return bounds


def segment_count(query_sizes):
    return len(DERIVED_SEGMENTS) + len(tuple(query_sizes))


def normalized_layout(layout):
    """`(lang_len, ((name,count),...))` in a single canonical form, or None.

    A round trip through `torch.save` turns the inner tuples into whatever the
    writer happened to hold, so comparing a reloaded layout against a live one
    has to normalize both sides; otherwise a list-vs-tuple difference reads as a
    changed prefix split and refuses a checkpoint that is actually compatible.
    """
    if layout is None:
        return None
    lang_len, query_sizes = layout
    return int(lang_len), tuple((str(name), int(count)) for name, count in query_sizes)


def segment_residual(projected, bounds, scale, shift, down=None, up=None):
    """Zero-init per-segment correction on the SHARED projection's output.

    Why this exists: the one 2560->1280 `projection` is applied to all 286 prefix
    positions alike, but they are not one token type. Positions 0..198 are ViT
    patches, 198..270 are instruction tokens, and the 16 tail positions are the
    depth/video task queries -- the only ones carrying the LingBot world model's
    physics summary rather than language or pixels. A single mapping has to spend
    its 3,278,080 parameters serving all four at once.

    The correction is deliberately tiny (per-channel affine, optional per-segment
    rank-r delta; 92,160 parameters at r=8, 1/35 of the projection) and is exact
    identity at initialisation: `scale`/`shift`/`up` are zeros, so this returns
    `projected` BIT-FOR-BIT -- `x*(1+0) == x*1.0 == x` and `x+0.0 == x` in IEEE
    arithmetic, and `(x @ down) @ 0 == 0`. That is what keeps s1_train.py's
    `zero_gate_stochastic_noise_exact` assertion valid at step 0.

    Per-CHANNEL, not per-segment-scalar: the frozen `img_emb` MLPProj opens with
    a LayerNorm, which renormalises away a single scale per segment but not a
    per-channel direction change.
    """
    if projected.ndim != 3:
        raise ValueError('Expected a [B,N,D] projected prefix')
    if len(bounds) != scale.shape[0] or scale.shape != shift.shape:
        raise ValueError('One scale/shift row per prefix segment')
    if projected.shape[-1] != scale.shape[-1]:
        raise ValueError('Residual width differs from the projected width')
    if bounds[0][1] != 0 or bounds[-1][2] != projected.shape[1]:
        raise ValueError('Segment bounds do not cover the projected prefix')
    if (down is None) != (up is None):
        raise ValueError('The low-rank residual needs both factors')
    pieces = []
    for i, (_, start, end) in enumerate(bounds):
        x = projected[:, start:end]
        y = x * (1 + scale[i].to(x.dtype)) + shift[i].to(x.dtype)
        if down is not None:
            y = y + (x @ down[i].to(x.dtype)) @ up[i].to(x.dtype)
        pieces.append(y)
    return torch.cat(pieces, dim=1)


def anchor_action_scale(update, hold_updates, total_updates, start, final):
    """Cosine decay of the frozen-Star ACTION anchor weight; `final` None = constant.

    New in v3, and the one objective change the prefix unfreeze forces.

    With the prefix frozen, "match original Star's action velocity through a
    forced-open VLM port" was an unreachable target for 3.3e6 adapter
    parameters, so the anchor acted purely as a trust region and 0.5 was free.
    With 4.47e9 prefix parameters trainable the target becomes reachable, and the
    cheapest way to reach it is for the VLM to make its 286-token payload behave
    like the CLIP features Star was built on -- i.e. a constant anchor now pays
    the VLM to discard exactly the language grounding the port was opened for.

    So the anchor is held at full weight while the gain ramps (the window where
    the composite most needs a trust region) and then decays to a floor, handing
    the rest of the horizon to `lambda_action`. The DEPTH anchor is deliberately
    not decayed: `lambda_depth` is 0 under the competition rules, so it is the
    only constraint the depth world model has at all.
    """
    if final is None:
        return 1.
    if not 0. <= final <= start or start <= 0:
        raise ValueError('Anchor decay must end at or below its start')
    if hold_updates < 0 or total_updates <= hold_updates:
        raise ValueError('Anchor decay must have a positive horizon')
    if update <= hold_updates:
        return 1.
    fraction = min(1., (update - hold_updates) / max(1, total_updates - hold_updates - 1))
    return (final + .5 * (start - final) * (1 + math.cos(math.pi * fraction))) / start


class GateControl:
    """Topology-aware gate/gain surface shared by the adapter and its diagnostics.

    Defined here, free of `prismwam`, so s1_monitor.py and s1_train.py can be
    tested against the real arithmetic rather than against a stub that drifts
    from it. Requires `topology`, `layers` and `gain` on the instance.
    """
    def set_gain(self, value):
        """Write the scheduled replacement fraction to every block."""
        if self.topology == TOPOLOGY_V1:
            if value:
                raise ValueError('The LoRA-residual topology has no scheduled gain')
            return 0.
        if not 0. <= value <= 1.:
            raise ValueError('Replacement gain must lie in [0,1]')
        self.gain = float(value)
        for layer in self.layers:
            layer.gain = self.gain
        return self.gain

    @property
    def gate_name(self):
        return 'theta' if self.topology == TOPOLOGY_V1 else 'gate'

    def effective_gains(self):
        return [float(layer.effective_gain()) for layer in self.layers]

    def gate_state(self):
        name = self.gate_name
        return {'gain': self.gain, name: [getattr(l, name).detach().clone() for l in self.layers]}

    def apply_gate_state(self, state):
        name = self.gate_name
        with torch.no_grad():
            for layer, value in zip(self.layers, state[name]):
                getattr(layer, name).copy_(value)
        if self.topology != TOPOLOGY_V1:
            self.set_gain(state['gain'])

    def disable_vlm(self):
        """Zero the injection in place. Restore with `apply_gate_state`."""
        with torch.no_grad():
            for layer in self.layers:
                getattr(layer, self.gate_name).zero_()
        if self.topology != TOPOLOGY_V1:
            self.set_gain(0.)


def projection_parameters(width=2560, output=1280):
    return width * output + output


def v2_trainable_names(layers=40):
    names = {'projection.weight', 'projection.bias'}
    names.update(f'layers.{i}.gate' for i in range(layers))
    return names


def v1_trainable_names(layers=40):
    names = {'projection.weight', 'projection.bias'}
    for i in range(layers):
        names.add(f'layers.{i}.theta')
        names.update(f'layers.{i}.vlm_{branch}.{side}.weight'
                     for branch in 'kv' for side in 'ab')
    return names


def v3_trainable_names(layers=40, rank=0):
    """v2's set plus the per-segment residual. The gate surface is unchanged."""
    names = v2_trainable_names(layers) | {'residual.scale', 'residual.shift'}
    if rank:
        names.update(('residual.down', 'residual.up'))
    return names


def residual_parameters(segments, width=1280, rank=0):
    return segments * width * (2 + 2 * rank)


def trainable_names(topology, layers=40, rank=0):
    if topology == TOPOLOGY_V1:
        return v1_trainable_names(layers)
    if topology == TOPOLOGY_V2:
        return v2_trainable_names(layers)
    if topology == TOPOLOGY_V3:
        return v3_trainable_names(layers, rank)
    raise ValueError('Unknown adapter topology: ' + repr(topology))
