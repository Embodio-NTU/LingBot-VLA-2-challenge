"""Unit tests for the segment_residual_v3 arithmetic, schedules and config.

Same contract as test_s1_port.py: CPU only, no prismwam, no GPU. Everything that
decides whether the stage is well posed -- the prefix split, bitwise identity at
initialisation, the parameter budget, the action-anchor decay and the two-group
optimizer namespace -- lives in s1_port.py / s1_logic.py / s1_optim.py for
exactly that reason.

The 286-token layout used here (198 patch + 72 language + 8 + 8) is the pinned
LingBot configuration, but no test asserts it as a constant: the bounds are
always derived, so a configuration change surfaces as a different residual shape
rather than as a silently mismatched segment map.
"""
import pytest
import torch

from s1_logic import OBJECTIVE_DEFAULTS, S1Config
from s1_optim import ALLOWED, PREFIX_NAMESPACE
from s1_port import (TOPOLOGY_V1, TOPOLOGY_V2, TOPOLOGY_V3, anchor_action_scale,
                     normalized_layout, projection_parameters, residual_parameters,
                     resolve_segment_bounds, scheduled_gain, segment_count, segment_residual,
                     trainable_names)

# The pinned frozen source's layout: 72 language tokens, then the task queries.
LAYOUT = (72, (('current_depth', 8), ('future_depth', 8)))
PREFIX_LEN = 286


def bounds(prefix_len=PREFIX_LEN, layout=LAYOUT):
    return resolve_segment_bounds(prefix_len, layout[0], layout[1])


def zero_residual(segments=4, width=1280, rank=8):
    """Parameters exactly as `SegmentResidual` initialises them."""
    return dict(scale=torch.zeros(segments, width), shift=torch.zeros(segments, width),
                down=torch.randn(segments, width, rank) * .02, up=torch.zeros(segments, rank, width))


# --- prefix segmentation ----------------------------------------------------

def test_the_pinned_layout_resolves_to_the_reviewed_286_token_split():
    assert bounds() == [('patch', 0, 198), ('language', 198, 270),
                        ('current_depth', 270, 278), ('future_depth', 278, 286)]


def test_segments_are_contiguous_and_cover_the_whole_prefix():
    resolved = bounds()
    assert resolved[0][1] == 0 and resolved[-1][2] == PREFIX_LEN
    for (_, _, end), (_, start, _) in zip(resolved, resolved[1:]):
        assert end == start


def test_the_patch_block_absorbs_a_different_image_token_count():
    # Only the image block is derived, so a different camera/patch count shifts
    # the boundaries without changing the number of parameter rows.
    resolved = bounds(prefix_len=350)
    assert resolved[0] == ('patch', 0, 262)
    assert [name for name, _, _ in resolved] == [name for name, _, _ in bounds()]
    assert segment_count(LAYOUT[1]) == 4


def test_segment_count_is_the_derived_blocks_plus_the_query_tail():
    assert segment_count(()) == 2
    assert segment_count(LAYOUT[1]) == 4
    assert segment_count((('a', 1), ('b', 2), ('c', 3))) == 5


def test_a_prefix_too_short_for_an_image_block_is_rejected():
    with pytest.raises(ValueError, match='No image block left'):
        bounds(prefix_len=88)


def test_a_query_name_colliding_with_a_derived_segment_is_rejected():
    with pytest.raises(ValueError, match='collide with the derived prefix segments'):
        resolve_segment_bounds(PREFIX_LEN, 72, (('patch', 8), ('future_depth', 8)))


def test_duplicate_query_names_are_rejected():
    with pytest.raises(ValueError, match='collide with the derived prefix segments'):
        resolve_segment_bounds(PREFIX_LEN, 72, (('current_depth', 8), ('current_depth', 8)))


def test_an_empty_or_nonpositive_query_tail_is_rejected():
    for sizes, lang in [((), 72), ((('current_depth', 0),), 72), ((('current_depth', 8),), 0)]:
        with pytest.raises(ValueError, match='at least one task query segment'):
            resolve_segment_bounds(PREFIX_LEN, lang, sizes)


def test_normalized_layout_survives_a_list_round_trip(tmp_path):
    torch.save({'layout': (72, [['current_depth', 8], ['future_depth', 8]])}, tmp_path / 'x.pt')
    reloaded = torch.load(tmp_path / 'x.pt', weights_only=True)['layout']
    # Equal only after normalization; this is the check adapter.load relies on.
    assert reloaded != LAYOUT
    assert normalized_layout(reloaded) == normalized_layout(LAYOUT) == LAYOUT
    assert normalized_layout(None) is None


# --- bitwise identity at initialisation -------------------------------------

@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_zero_init_residual_is_bitwise_the_projection_output(dtype):
    projected = torch.randn(2, PREFIX_LEN, 1280, dtype=dtype)
    out = segment_residual(projected, bounds(), **zero_residual())
    assert out.dtype == projected.dtype
    assert torch.equal(out, projected)


def test_zero_init_identity_holds_without_the_low_rank_factors():
    projected = torch.randn(2, PREFIX_LEN, 1280)
    affine = zero_residual()
    out = segment_residual(projected, bounds(), affine['scale'], affine['shift'])
    assert torch.equal(out, projected)


def test_a_nonzero_row_moves_only_its_own_segment():
    projected = torch.randn(1, PREFIX_LEN, 1280)
    parameters = zero_residual()
    parameters['shift'][2] = 1.
    out = segment_residual(projected, bounds(), **parameters)
    start, end = 270, 278
    assert torch.equal(out[:, :start], projected[:, :start])
    assert torch.equal(out[:, end:], projected[:, end:])
    assert torch.allclose(out[:, start:end], projected[:, start:end] + 1.)


def test_the_residual_is_differentiable_at_its_zero_initialisation():
    """Identity at init must not mean zero gradient: that was the v1 gate failure.

    `scale`, `shift` and `up` all move on the first step. `down` legitimately
    does not -- d/d(down) of (x@down)@up is zero while `up` is zero -- which is
    standard zero-init LoRA and is why `down` is the factor initialised RANDOMLY.
    Once `up` leaves zero on step 1, `down` receives gradient too. A `down`
    initialised to zero as well would be a permanently dead branch.
    """
    projected = torch.randn(1, PREFIX_LEN, 1280)
    parameters = {k: v.requires_grad_(True) for k, v in zero_residual().items()}
    segment_residual(projected, bounds(), **parameters).square().sum().backward()
    for name, value in parameters.items():
        assert value.grad is not None and torch.isfinite(value.grad).all()
    for name in ('scale', 'shift', 'up'):
        assert parameters[name].grad.abs().sum() > 0, name
    assert parameters['down'].grad.abs().sum() == 0
    # One step of `up` is enough to wake it up.
    with torch.no_grad():
        parameters['up'] -= parameters['up'].grad * 1e-3
    for value in parameters.values():
        value.grad = None
    segment_residual(projected, bounds(), **parameters).square().sum().backward()
    assert parameters['down'].grad.abs().sum() > 0


def test_residual_rejects_shapes_that_do_not_match_the_segmentation():
    projected = torch.randn(1, PREFIX_LEN, 1280)
    with pytest.raises(ValueError, match='One scale/shift row per prefix segment'):
        segment_residual(projected, bounds(), torch.zeros(3, 1280), torch.zeros(3, 1280))
    with pytest.raises(ValueError, match='Residual width differs'):
        segment_residual(projected, bounds(), torch.zeros(4, 640), torch.zeros(4, 640))
    with pytest.raises(ValueError, match='do not cover the projected prefix'):
        segment_residual(torch.randn(1, 200, 1280), bounds(), **zero_residual())
    with pytest.raises(ValueError, match='needs both factors'):
        segment_residual(projected, bounds(), torch.zeros(4, 1280), torch.zeros(4, 1280),
                         down=torch.zeros(4, 1280, 8))
    with pytest.raises(ValueError, match=r'\[B,N,D\]'):
        segment_residual(torch.randn(PREFIX_LEN, 1280), bounds(), **zero_residual())


# --- parameter budget -------------------------------------------------------

def test_the_residual_is_an_order_of_magnitude_smaller_than_the_projection():
    assert projection_parameters() == 3278080
    assert residual_parameters(4, 1280, 8) == 92160
    # The user's requirement was "one order of magnitude smaller"; it is 35.6x.
    assert projection_parameters() / residual_parameters(4, 1280, 8) > 10


def test_residual_parameters_counts_the_affine_only_case():
    assert residual_parameters(4, 1280, 0) == 4 * 1280 * 2


def test_v3_trainable_set_is_v2_plus_four_residual_tensors():
    v2, v3 = trainable_names(TOPOLOGY_V2, 40), trainable_names(TOPOLOGY_V3, 40, 8)
    assert v2 < v3
    assert sorted(v3 - v2) == ['residual.down', 'residual.scale', 'residual.shift', 'residual.up']


def test_v3_trainable_set_drops_the_low_rank_tensors_at_rank_zero():
    v3 = trainable_names(TOPOLOGY_V3, 40, 0)
    assert sorted(v3 - trainable_names(TOPOLOGY_V2, 40)) == ['residual.scale', 'residual.shift']


def test_the_v3_adapter_total_is_the_documented_3_370_280():
    # 3,278,120 (v2: projection + 40 gates) + 92,160 (4 segments, rank 8).
    assert projection_parameters() + 40 + residual_parameters(4, 1280, 8) == 3370280


def test_every_v3_tensor_name_passes_the_optimizer_allowlist():
    for name in trainable_names(TOPOLOGY_V3, 40, 8):
        assert ALLOWED.fullmatch(name), name


def test_the_prefix_namespace_does_not_collide_with_any_adapter_name():
    assert not any(n.startswith(PREFIX_NAMESPACE) for n in trainable_names(TOPOLOGY_V3, 40, 8))
    assert not ALLOWED.fullmatch(PREFIX_NAMESPACE + 'qwenvl_with_expert.weight')


# --- the gain schedule continues rather than restarting ---------------------

def test_a_nonzero_initial_gain_holds_a_finished_ramp_open_from_update_zero():
    # The v3 warm start's whole claim: update 0 reproduces the v2 endpoint.
    for update in (0, 1, 150, 599):
        assert scheduled_gain(update, 0, 1, .9, .9) == pytest.approx(.9)


def test_the_default_initial_gain_is_the_original_schedule():
    for update in (0, 75, 150, 599):
        assert scheduled_gain(update, 0, 150, .9, 0.) == scheduled_gain(update, 0, 150, .9)


def test_a_partial_continuation_ramps_between_the_two_endpoints():
    assert scheduled_gain(0, 0, 100, .9, .5) == pytest.approx(.5)
    assert scheduled_gain(50, 0, 100, .9, .5) == pytest.approx(.7)
    assert scheduled_gain(100, 0, 100, .9, .5) == pytest.approx(.9)


def test_an_initial_gain_above_the_target_is_rejected():
    with pytest.raises(ValueError, match=r'\[0, target\]'):
        scheduled_gain(0, 0, 10, .5, .6)
    with pytest.raises(ValueError, match=r'\[0, target\]'):
        scheduled_gain(0, 0, 10, .5, -.1)


# --- the action-anchor decay ------------------------------------------------

def test_a_configless_anchor_is_constant():
    assert anchor_action_scale(0, 0, 600, .5, None) == 1.
    assert anchor_action_scale(599, 150, 600, .5, None) == 1.


def test_the_anchor_holds_at_full_weight_then_decays_to_its_floor():
    assert anchor_action_scale(0, 150, 600, .5, .1) == 1.
    assert anchor_action_scale(150, 150, 600, .5, .1) == 1.
    # Reported as a MULTIPLIER on anchor_action, so the floor is final/start.
    assert anchor_action_scale(599, 150, 600, .5, .1) == pytest.approx(.2)
    # Halfway through the decay window the cosine is at its midpoint, so the
    # multiplier is (final + (start-final)/2)/start = 0.3/0.5.
    assert anchor_action_scale(150 + (600 - 150 - 1) // 2, 150, 600, .5, .1) == pytest.approx(.6, abs=2e-3)


def test_the_anchor_multiplier_is_monotone_and_inside_the_unit_range():
    values = [anchor_action_scale(u, 150, 600, .5, .1) for u in range(600)]
    assert all(.2 - 1e-9 <= v <= 1. for v in values)
    assert all(a >= b - 1e-12 for a, b in zip(values, values[1:]))


def test_a_zero_floor_hands_the_tail_entirely_to_the_supervised_term():
    assert anchor_action_scale(599, 0, 600, .5, 0.) == pytest.approx(0.)


def test_anchor_decay_rejects_an_impossible_or_rising_schedule():
    for args in [(0, 0, 600, .5, .6), (0, 0, 600, 0., 0.), (0, 600, 600, .5, .1),
                 (0, -1, 600, .5, .1)]:
        with pytest.raises(ValueError):
            anchor_action_scale(*args)


# --- the shipped v3 config --------------------------------------------------

def shipped():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).with_name('s1_config_port_v3.json')).read_text())


def test_the_shipped_v3_config_is_accepted():
    config = S1Config(**shipped())
    assert config.topology == TOPOLOGY_V3
    assert config.segment_rank == 8 and config.prefix_trainable is True
    assert config.prefix_weight_decay == 0.
    # VLM peak LR an order of magnitude under the adapter's.
    assert config.lr * config.prefix_lr_scale == pytest.approx(1e-5)


def test_the_shipped_v3_config_opens_at_the_v2_endpoint():
    config = S1Config(**shipped())
    assert config.gate_initial == config.gate_target == .9
    assert config.gain_for_update(0) == pytest.approx(.9)
    assert config.gain_for_update(config.total_updates - 1) == pytest.approx(.9)


def test_the_shipped_v3_config_decays_the_action_anchor_but_not_the_depth_anchor():
    config = S1Config(**shipped())
    assert config.anchor_depth == .5 and config.lambda_depth == 0.
    assert config.anchor_action_for_update(0) == 1.
    assert config.anchor_action_for_update(config.anchor_hold_updates) == 1.
    assert config.anchor_action_for_update(config.total_updates - 1) == pytest.approx(.2)
    # Nothing in the config may decay the depth anchor: with lambda_depth 0 it is
    # the only constraint the unsupervised depth world model has.
    assert 'anchor_depth_final' not in shipped()


def test_the_shipped_v3_cadence_matches_its_54gb_checkpoints():
    config = S1Config(**shipped())
    assert config.checkpoint_every == 25 and config.checkpoint_every % 5 == 0
    assert config.total_updates % config.checkpoint_every == 0


def test_the_shipped_v3_config_records_every_v3_field_in_provenance():
    recorded = S1Config(**shipped()).as_dict()
    for name in ('topology', 'segment_rank', 'prefix_trainable', 'gate_initial',
                 'anchor_action_final', 'anchor_hold_updates', 'checkpoint_every'):
        assert name in recorded, name


def test_the_v3_fields_do_not_change_a_v2_configs_provenance_bytes():
    import json
    from pathlib import Path
    v2 = json.loads((Path(__file__).with_name('s1_config_port_v2.json')).read_text())
    recorded = S1Config(**v2).as_dict()
    for name in ('segment_rank', 'prefix_trainable', 'prefix_lr_scale', 'prefix_weight_decay',
                 'anchor_action_final', 'anchor_hold_updates', 'checkpoint_every', 'gate_initial'):
        assert name in OBJECTIVE_DEFAULTS
        assert name not in recorded, name


def test_the_residual_and_the_prefix_finetune_require_the_v3_topology():
    for overrides in ({'segment_rank': 8}, {'prefix_trainable': True}):
        with pytest.raises(ValueError, match='need segment_residual_v3'):
            S1Config(topology=TOPOLOGY_V2, gate_target=.9, gate_ramp_updates=1,
                     lambda_depth=0., anchor_action=.5, **overrides)
    with pytest.raises(ValueError, match='need segment_residual_v3'):
        S1Config(topology=TOPOLOGY_V1, segment_rank=8)


def test_a_rank_that_is_no_longer_an_order_of_magnitude_smaller_is_rejected():
    with pytest.raises(ValueError, match=r'rank must lie in \[0,64\]'):
        S1Config(**{**shipped(), 'segment_rank': 65})


def test_an_action_anchor_decay_needs_something_to_decay_from():
    with pytest.raises(ValueError, match='needs a positive anchor to decay from'):
        S1Config(**{**shipped(), 'anchor_action': 0., 'lambda_action': 1.})
    with pytest.raises(ValueError, match='may only decay'):
        S1Config(**{**shipped(), 'anchor_action_final': .9})


def test_an_initial_gain_above_the_target_is_rejected_by_the_config():
    with pytest.raises(ValueError, match=r'\[0, gate_target\]'):
        S1Config(**{**shipped(), 'gate_initial': .95})
