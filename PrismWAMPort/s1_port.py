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
import torch

TOPOLOGY_V1 = 'lora_residual_v1'
TOPOLOGY_V2 = 'convex_replace_v2'
TOPOLOGIES = (TOPOLOGY_V1, TOPOLOGY_V2)
# On-disk format tags. They live here rather than in adapter.py so the tools that
# only rearrange payloads (s1_regraft.py, s1_export_snapshot.py and their tests)
# stay importable without the prismwam package.
ADAPTER_FORMATS = {TOPOLOGY_V1: 'lingbot_star_depth_adapter_v1',
                   TOPOLOGY_V2: 'lingbot_star_depth_adapter_v2'}
REGRAFT_FORMAT = 'lingbot_star_depth_regraft_v2'


def scheduled_gain(update, start_updates, ramp_updates, target):
    """Deterministic replacement fraction for a zero-based optimizer update.

    The schedule is deliberately NOT learned. Under v1 the objective's global
    minimum was "adapter does nothing": `anchor_action` is exactly zero at gate
    zero, so opening the gate could only raise it. The optimizer complied and
    after 100 updates `|0.5*tanh(theta)|` peaked at 0.0012, with the whole
    payload worth 0.00134 rad = 0.12x seed jitter. Forcing the port open removes
    that escape and turns the question into "learn a projection the open port
    can use", which the anchor then supervises.
    """
    if target < 0 or start_updates < 0 or ramp_updates < 1:
        raise ValueError('Invalid gate schedule')
    if update < 0:
        raise ValueError('Negative update')
    if target == 0 or update < start_updates:
        return 0.
    return float(target) * min(1., (update - start_updates) / ramp_updates)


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
        if self.topology == TOPOLOGY_V2:
            self.set_gain(state['gain'])

    def disable_vlm(self):
        """Zero the injection in place. Restore with `apply_gate_state`."""
        with torch.no_grad():
            for layer in self.layers:
                getattr(layer, self.gate_name).zero_()
        if self.topology == TOPOLOGY_V2:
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


def trainable_names(topology, layers=40):
    if topology == TOPOLOGY_V1:
        return v1_trainable_names(layers)
    if topology == TOPOLOGY_V2:
        return v2_trainable_names(layers)
    raise ValueError('Unknown adapter topology: ' + repr(topology))
