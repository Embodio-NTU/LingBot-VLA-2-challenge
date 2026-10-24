"""Unit tests for the depth-expert image-port arithmetic and gate schedule.

These run on CPU without prismwam installed: all of the arithmetic that decides
whether the CLIP->VLM replacement is well posed lives in s1_port.py by design.
"""
import math
import pytest
import torch

from s1_logic import OBJECTIVE_DEFAULTS, S1Config
from s1_port import (TOPOLOGY_V1, TOPOLOGY_V2, GateControl, effective_gain, mix_image_ports,
                     projection_parameters, rms_scale, scheduled_gain, trainable_names)


def test_schedule_starts_closed_and_reaches_target_exactly():
    assert scheduled_gain(0, 0, 150, .9) == 0.
    assert scheduled_gain(150, 0, 150, .9) == pytest.approx(.9)
    assert scheduled_gain(599, 0, 150, .9) == pytest.approx(.9)
    assert scheduled_gain(75, 0, 150, .9) == pytest.approx(.45)


def test_schedule_holds_closed_during_the_start_delay():
    assert scheduled_gain(49, 50, 100, .9) == 0.
    assert scheduled_gain(50, 50, 100, .9) == 0.
    assert scheduled_gain(100, 50, 100, .9) == pytest.approx(.45)


def test_schedule_rejects_invalid_arguments():
    for args in [(0, -1, 10, .5), (0, 0, 0, .5), (0, 0, 10, -.1), (-1, 0, 10, .5)]:
        with pytest.raises(ValueError):
            scheduled_gain(*args)


def test_effective_gain_is_differentiable_at_the_closed_gate():
    gate = torch.zeros((), requires_grad=True)
    value = effective_gain(0., gate, .1)
    assert float(value) == 0.
    value.backward()
    # The whole point of the topology: the gate gradient must not be killed by
    # the clamp at the closed end, or the offset can never be learned.
    assert float(gate.grad) == pytest.approx(.1)


def test_effective_gain_stays_inside_the_convex_range():
    gate = torch.full((), 10.)
    assert float(effective_gain(.9, gate, .1)) == pytest.approx(1.)
    assert float(effective_gain(.9, -gate, .1)) == pytest.approx(.8)
    assert float(effective_gain(0., -gate, .5)) == 0.


def test_effective_gain_rejects_negative_offset_cap():
    with pytest.raises(ValueError):
        effective_gain(0., torch.zeros(()), -.1)


def test_zero_gain_mix_is_bitwise_the_original_clip_output():
    clip = torch.randn(2, 7, 5, dtype=torch.float64)
    vlm = torch.randn(2, 7, 5, dtype=torch.float64)
    mixed = mix_image_ports(clip, vlm, torch.zeros(()))
    # s1_train.py asserts the zero-gate forward equals the released core
    # bit-for-bit; a convex mix must not break that acceptance test.
    assert torch.equal(mixed, clip)


def test_full_gain_mix_is_exactly_the_vlm_output_and_ignores_clip_dropout():
    clip = torch.randn(2, 7, 5, dtype=torch.float64)
    vlm = torch.randn(2, 7, 5, dtype=torch.float64)
    keep = torch.tensor([True, False])
    assert torch.equal(mix_image_ports(clip, vlm, torch.ones(())), vlm)
    assert torch.equal(mix_image_ports(clip, vlm, torch.ones(()), keep), vlm)


def test_clip_dropout_zeroes_only_the_dropped_examples_clip_share():
    clip = torch.ones(2, 3, 4, dtype=torch.float64)
    vlm = torch.zeros(2, 3, 4, dtype=torch.float64)
    mixed = mix_image_ports(clip, vlm, .5, torch.tensor([True, False]))
    assert mixed[0].eq(.5).all() and mixed[1].eq(0.).all()


def test_mix_rejects_mismatched_port_shapes():
    with pytest.raises(ValueError):
        mix_image_ports(torch.zeros(1, 2, 3), torch.zeros(1, 2, 4), 0.)


def test_rms_scale_matches_token_energy_and_is_detached():
    reference = torch.randn(3, 11, 6, dtype=torch.float64) * 4.
    source = torch.randn(3, 11, 6, dtype=torch.float64, requires_grad=True) * .01
    factor = rms_scale(source, reference)
    assert not factor.requires_grad
    matched = source * factor
    for i in range(3):
        # The statistic is deliberately accumulated in FP32 (an upcast for the
        # bf16 tensors this actually runs on), so FP32 is the tolerance here.
        assert float(matched[i].pow(2).mean().sqrt()) == pytest.approx(
            float(reference[i].pow(2).mean().sqrt()), rel=1e-6)


def test_rms_scale_is_one_when_the_reference_is_empty():
    source = torch.randn(2, 4, 3, dtype=torch.float64)
    assert torch.equal(rms_scale(source, torch.zeros(2, 4, 3, dtype=torch.float64)),
                       torch.ones(2, 1, 1, dtype=torch.float64))


def test_rms_scale_ignores_the_padded_prefix_positions():
    """The LingBot prefix is padded to 286; pad slots still carry activations.

    They are dropped by the attention mask, so letting them into the statistic
    would match the port's magnitude on keys nothing attends to.
    """
    reference = torch.randn(2, 11, 6, dtype=torch.float64)
    source = torch.randn(2, 11, 6, dtype=torch.float64)
    mask = torch.ones(2, 1, 1, 11, dtype=torch.bool)
    mask[..., 7:] = False
    factor = rms_scale(source, reference, mask)
    source[:, 7:] *= 1000.                                    # pad grows without bound
    assert torch.allclose(rms_scale(source, reference, mask), factor)
    assert not torch.allclose(rms_scale(source, reference), factor)
    for i in range(2):
        assert float((source[i, :7] * factor[i]).pow(2).mean().sqrt()) == pytest.approx(
            float(reference[i].pow(2).mean().sqrt()), rel=1e-6)


def test_rms_scale_without_a_mask_is_the_plain_token_mean():
    source, reference = torch.randn(2, 5, 3), torch.randn(2, 5, 3)
    assert torch.allclose(rms_scale(source, reference, torch.ones(2, 1, 1, 5, dtype=torch.bool)),
                          rms_scale(source, reference), rtol=1e-6)


def test_rms_scale_requires_matching_batch_token_contexts():
    with pytest.raises(ValueError):
        rms_scale(torch.zeros(2, 4, 3), torch.zeros(3, 4, 3))
    with pytest.raises(ValueError):
        rms_scale(torch.zeros(4, 3), torch.zeros(4, 3))


def test_trainable_sets_have_the_documented_sizes():
    v1 = trainable_names(TOPOLOGY_V1)
    v2 = trainable_names(TOPOLOGY_V2)
    assert len(v1) == 202 and len(v2) == 42
    assert projection_parameters() == 3278080
    # 40 scalars on top of the projection; the 26,214,440 LoRA parameters are gone.
    assert projection_parameters() + 40 == 3278120
    assert projection_parameters() + 40 * (1 + 4 * 32 * 5120) == 29492520
    assert v2 < v1 | v2 and not (v2 - {'projection.weight', 'projection.bias'}) & v1


def test_unknown_topology_is_rejected():
    with pytest.raises(ValueError):
        trainable_names('something_else')


class FakeLayer:
    def __init__(self, gate=0., offset=.1):
        self.gate = torch.nn.Parameter(torch.full((), float(gate)))
        self.gain = 0.
        self.gate_offset = offset

    def effective_gain(self):
        return effective_gain(self.gain, self.gate, self.gate_offset)


class FakeAdapter(GateControl):
    def __init__(self, topology=TOPOLOGY_V2, gates=(0., .5, -.5)):
        self.topology = topology
        self.gain = 0.
        self.layers = [FakeLayer(g) for g in gates]


def test_set_gain_reaches_every_block():
    adapter = FakeAdapter()
    assert adapter.set_gain(.9) == .9
    assert [l.gain for l in adapter.layers] == [.9, .9, .9]
    for actual, gate in zip(adapter.effective_gains(), (0., .5, -.5)):
        assert actual == pytest.approx(.9 + .1 * math.tanh(gate))


def test_set_gain_rejects_values_outside_the_convex_range():
    adapter = FakeAdapter()
    for value in (-.1, 1.1):
        with pytest.raises(ValueError):
            adapter.set_gain(value)


def test_v1_gate_surface_refuses_a_nonzero_gain():
    adapter = FakeAdapter(topology=TOPOLOGY_V1)
    assert adapter.set_gain(0.) == 0.
    with pytest.raises(ValueError):
        adapter.set_gain(.5)


def test_disable_then_restore_returns_gates_and_gain_exactly():
    adapter = FakeAdapter()
    adapter.set_gain(.9)
    saved = adapter.gate_state()
    adapter.disable_vlm()
    # Fully closed: this is the `vlm_off` arm the ablation harness measures.
    assert adapter.gain == 0. and adapter.effective_gains() == [0., 0., 0.]
    adapter.apply_gate_state(saved)
    assert adapter.gain == .9
    for layer, value in zip(adapter.layers, saved['gate']):
        assert torch.equal(layer.gate.detach(), value)


def test_gate_state_snapshots_are_not_live_views():
    adapter = FakeAdapter()
    saved = adapter.gate_state()
    with torch.no_grad():
        adapter.layers[0].gate.fill_(3.)
    assert float(saved['gate'][0]) == 0.
    assert not saved['gate'][0].requires_grad


def base_v2(**overrides):
    return {**dict(topology=TOPOLOGY_V2, gate_target=.9, gate_offset=.1, gate_ramp_updates=150,
                   total_updates=600, warmup_updates=50, lambda_depth=0., lambda_action=1.,
                   anchor_action=.5), **overrides}


def test_shipped_v2_config_is_accepted_and_schedules_correctly():
    import json
    from pathlib import Path
    raw = json.loads((Path(__file__).with_name('s1_config_port_v2.json')).read_text())
    config = S1Config(**raw)
    assert config.topology == TOPOLOGY_V2
    assert config.gain_for_update(0) == 0.
    assert config.gain_for_update(config.gate_ramp_updates) == pytest.approx(config.gate_target)
    assert config.gain_for_update(config.total_updates - 1) == pytest.approx(config.gate_target)
    # The action path is supervised, the teacher-depth flow term is off, and the
    # anchor is a distillation target rather than the suppressor it was in v1.
    assert (config.lambda_depth, config.lambda_action) == (0., 1.)
    assert 0 < config.anchor_action < 1 and config.lora_bound is None
    # The depth stream has no loss of its own under these rules, yet its image
    # port is the one being replaced and it is the most load-bearing branch
    # measured (depth_zero 16.75x seed jitter). The depth anchor is the only
    # thing keeping that unsupervised world model near Star, and it costs no
    # extra forward: the teacher pass already runs for the action anchor.
    assert 0 < config.anchor_depth <= config.lambda_action
    assert config.uses_star_anchor


def test_v2_requires_a_positive_target_and_no_lora_bound():
    with pytest.raises(ValueError):
        S1Config(**base_v2(gate_target=0.))
    with pytest.raises(ValueError):
        S1Config(**base_v2(lora_bound=1.))


def test_v2_schedule_must_complete_inside_the_horizon():
    with pytest.raises(ValueError):
        S1Config(**base_v2(gate_ramp_updates=500, gate_start_updates=200))


def test_schedule_plus_offset_cannot_leave_the_convex_range():
    with pytest.raises(ValueError):
        S1Config(**base_v2(gate_target=.95, gate_offset=.1))


def test_offset_cap_is_bounded():
    with pytest.raises(ValueError):
        S1Config(**base_v2(gate_offset=.6))


def test_v1_configs_cannot_carry_a_scheduled_gain():
    with pytest.raises(ValueError):
        S1Config(gate_target=.5)
    with pytest.raises(ValueError):
        S1Config(gate_offset=.1)


def test_legacy_provenance_bytes_are_unchanged_by_the_new_fields():
    import json
    from pathlib import Path
    raw = json.loads((Path(__file__).with_name('s1_config_fix_b1.json')).read_text())
    legacy = S1Config(**raw).as_dict()
    # Every new field defaults to its pre-change value and is stripped from
    # as_dict(), so the running v1 run's provenance -- and therefore its
    # checkpoint identity and resumability -- is untouched.
    for name in ('topology', 'gate_target', 'gate_ramp_updates', 'gate_start_updates', 'gate_offset'):
        assert name in OBJECTIVE_DEFAULTS and name not in legacy
    assert legacy == {k: v for k, v in raw.items() if OBJECTIVE_DEFAULTS.get(k, object()) != v}


def test_v2_config_records_its_topology_in_provenance():
    exported = S1Config(**base_v2()).as_dict()
    assert exported['topology'] == TOPOLOGY_V2 and exported['gate_target'] == .9


def test_gain_for_update_rejects_updates_outside_the_horizon():
    config = S1Config(**base_v2())
    with pytest.raises(ValueError):
        config.gain_for_update(-1)
    assert math.isfinite(config.gain_for_update(config.total_updates - 1))
