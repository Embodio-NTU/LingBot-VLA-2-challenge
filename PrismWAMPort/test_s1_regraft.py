"""Unit tests for both warm-start hops: v1 -> v2 and v2 -> v3.

A synthetic but structurally exact run root is built in a tmpdir: real
CheckpointStore ownership, real manifest hashes, real FP32 master key set. No
prismwam and no GPU are needed, so the regraft arithmetic is testable before any
real checkpoint is touched.

The two hops are deliberately asymmetric and the tests assert that asymmetry:
v1 -> v2 is a topology change that DROPS 200 tensors, while v2 -> v3 is a strict
extension that drops nothing.
"""
import json
import pytest
import torch

from s1_elastic import GLOBAL_BATCH, CheckpointStore
from s1_logic import S1Config
from s1_port import (REGRAFT_FORMAT, REGRAFT_FORMAT_V3, TOPOLOGY_V1, TOPOLOGY_V2, TOPOLOGY_V3,
                     trainable_names)
from s1_regraft import PROJECTION, effective_gain_stats, regraft


def masters(theta=.004):
    state = {'projection.weight': torch.randn(1280, 2560),
             'projection.bias': torch.randn(1280)}
    for i in range(40):
        state[f'layers.{i}.theta'] = torch.full((), float(theta) * (i + 1) / 40)
        for branch in 'kv':
            state[f'layers.{i}.vlm_{branch}.a.weight'] = torch.randn(32, 5120)
            state[f'layers.{i}.vlm_{branch}.b.weight'] = torch.randn(5120, 32)
    assert set(state) == trainable_names(TOPOLOGY_V1, 40)
    return state


def v2_masters(gate=.3):
    state = {'projection.weight': torch.randn(1280, 2560),
             'projection.bias': torch.randn(1280)}
    for i in range(40):
        state[f'layers.{i}.gate'] = torch.full((), float(gate) * (i + 1) / 40)
    assert set(state) == trainable_names(TOPOLOGY_V2, 40)
    return state


def v2_config(**overrides):
    return S1Config(**{'topology': TOPOLOGY_V2, 'gate_target': .9, 'gate_offset': .1,
                       'gate_ramp_updates': 150, 'total_updates': 600, 'warmup_updates': 50,
                       'lambda_depth': 0., 'lambda_action': 1., 'anchor_depth': .5,
                       'anchor_action': .5, **overrides})


def build_run(tmp_path, step=500, config=None, master=None):
    store = CheckpointStore(tmp_path / 'run', create=True)
    config = (config or S1Config(lambda_depth=0., lambda_action=1., anchor_action=1.,
                                 lora_bound=1.)).as_dict()
    store.set_base({'mode': 'S1-full-clean', 'config': config})
    pending = store.begin(step, 1)
    store.write(pending, 'state.pt', {'optim': {'master': master or masters(), 'optimizer': {},
                                                'update': step, 'config': config, 'microstep': 0},
                                      'sampler': {'cursor': step * GLOBAL_BATCH},
                                      'augmentation': 'per-global-ordinal-v1'})
    store.write(pending, 'rng_0.pt', {'torch': torch.get_rng_state()})
    return store, store.commit(pending)


def build_v2_run(tmp_path, step=600, gate=.3, config=None):
    return build_run(tmp_path, step=step, config=config or v2_config(), master=v2_masters(gate))


def test_regraft_keeps_only_the_projection(tmp_path):
    store, checkpoint = build_run(tmp_path)
    payload = regraft(checkpoint, store)
    assert payload['format'] == REGRAFT_FORMAT
    # The v1 -> v2 payload key is unchanged by the v3 generalization: existing
    # payloads on disk and the readers that expect them stay valid.
    assert 'tensors' not in payload
    assert set(payload['projection']) == set(PROJECTION)
    assert payload['receipt']['kept_parameters'] == 3278080
    assert payload['dropped']['tensors'] == 200
    assert payload['dropped']['parameters'] == 26214440
    assert payload['projection']['projection.weight'].dtype == torch.float32


def test_regraft_projection_is_bitwise_the_source_master(tmp_path):
    master = masters()
    store, checkpoint = build_run(tmp_path, master=master)
    payload = regraft(checkpoint, store)
    for name in PROJECTION:
        assert torch.equal(payload['projection'][name], master[name])


def test_regraft_records_source_identity_and_reset_semantics(tmp_path):
    store, checkpoint = build_run(tmp_path, step=500)
    payload = regraft(checkpoint, store)
    manifest = json.loads((checkpoint / 'manifest.json').read_text())
    assert payload['source']['step'] == 500
    assert payload['source']['run_id'] == store.run_id
    assert payload['source']['topology'] == TOPOLOGY_V1
    assert payload['source']['state_sha256'] == manifest['files']['state.pt']['sha256']
    assert payload['source']['base_sha256'] == manifest['base_sha256']
    # A warm start is not a resume: this must be unambiguous in the receipt.
    assert payload['receipt']['moments_reset'] and payload['receipt']['sampler_reset']


def test_regraft_reports_how_much_function_is_discarded(tmp_path):
    store, checkpoint = build_run(tmp_path, master=masters(theta=.004))
    stats = regraft(checkpoint, store)['receipt']['source_effective_gain']
    assert (stats['gate'], stats['bound'], stats['layers']) == ('theta', .5, 40)
    # |0.5*tanh(theta)|: the step100 ablation measured max 0.0012, so a real
    # checkpoint whose maximum is this small is warm-starting almost nothing.
    assert stats['abs_max'] == pytest.approx(.5 * torch.tanh(torch.tensor(.004)).item())
    assert stats['abs_min'] < stats['abs_max']
    assert 'scheduled_gain_target' not in stats


def test_regraft_refuses_a_run_that_is_already_v2(tmp_path):
    store, checkpoint = build_v2_run(tmp_path)
    with pytest.raises(ValueError, match='not the lora_residual_v1 topology'):
        regraft(checkpoint, store)


def test_regraft_refuses_an_incomplete_master_set(tmp_path):
    master = masters()
    del master['layers.7.vlm_k.a.weight']
    store, checkpoint = build_run(tmp_path, master=master)
    with pytest.raises(ValueError, match='full lora_residual_v1 trainable set'):
        regraft(checkpoint, store)


def test_regraft_refuses_a_nonfinite_projection(tmp_path):
    master = masters()
    master['projection.bias'][3] = float('nan')
    store, checkpoint = build_run(tmp_path, master=master)
    with pytest.raises(ValueError, match='Nonfinite source tensor'):
        regraft(checkpoint, store)


def test_regraft_refuses_a_tampered_checkpoint(tmp_path):
    store, checkpoint = build_run(tmp_path)
    with (checkpoint / 'state.pt').open('ab') as f:
        f.write(b'x')
    with pytest.raises(ValueError, match='checksum mismatch'):
        regraft(checkpoint, store)


def test_effective_gain_stats_is_none_without_gates():
    assert effective_gain_stats({'projection.bias': torch.zeros(4)}, {}) is None


# --- v2 -> v3: a strict extension, not a topology change --------------------

def test_v3_regraft_keeps_the_entire_v2_trainable_set(tmp_path):
    master = v2_masters()
    store, checkpoint = build_v2_run(tmp_path)
    payload = regraft(checkpoint, store, TOPOLOGY_V3)
    assert payload['format'] == REGRAFT_FORMAT_V3
    assert set(payload['tensors']) == trainable_names(TOPOLOGY_V2, 40)
    assert payload['receipt']['kept_tensors'] == 42
    assert payload['receipt']['kept_parameters'] == 3278080 + 40
    # Nothing is dropped: that is the whole claim of this hop.
    assert payload['dropped']['tensors'] == 0
    assert payload['dropped']['names'] == [] and payload['dropped']['parameters'] == 0
    assert master.keys() == payload['tensors'].keys()


def test_v3_regraft_transfers_the_learned_gates_bitwise(tmp_path):
    master = v2_masters(gate=.42)
    store, checkpoint = build_run(tmp_path, config=v2_config(), master=master)
    tensors = regraft(checkpoint, store, TOPOLOGY_V3)['tensors']
    for name, value in master.items():
        assert torch.equal(tensors[name], value.float())


def test_v3_regraft_reports_the_gate_offsets_it_preserves(tmp_path):
    store, checkpoint = build_v2_run(tmp_path, gate=.42)
    receipt = regraft(checkpoint, store, TOPOLOGY_V3)['receipt']
    stats = receipt['source_effective_gain']
    # v2's gate is a bounded deviation around the schedule, so the bound is
    # `gate_offset` and the schedule endpoint is reported beside it.
    assert (stats['gate'], stats['bound']) == ('gate', .1)
    assert stats['scheduled_gain_target'] == .9
    assert stats['abs_max'] == pytest.approx(.1 * torch.tanh(torch.tensor(.42)).item())
    assert receipt['target'] == TOPOLOGY_V3
    assert receipt['introduced_zero_init'] == ['residual.scale', 'residual.shift']


def test_v3_regraft_refuses_a_v1_source(tmp_path):
    store, checkpoint = build_run(tmp_path)
    with pytest.raises(ValueError, match='not the convex_replace_v2 topology'):
        regraft(checkpoint, store, TOPOLOGY_V3)


def test_there_is_no_warm_start_hop_into_v1(tmp_path):
    store, checkpoint = build_run(tmp_path)
    with pytest.raises(ValueError, match='No warm-start hop'):
        regraft(checkpoint, store, TOPOLOGY_V1)
