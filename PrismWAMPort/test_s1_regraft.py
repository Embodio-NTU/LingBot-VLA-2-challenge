"""Unit tests for splitting a v1 checkpoint down to what v2 can reuse.

A synthetic but structurally exact v1 run root is built in a tmpdir: real
CheckpointStore ownership, real manifest hashes, real FP32 master key set. No
prismwam and no GPU are needed, so the regraft arithmetic is testable before the
real 500-update checkpoint is touched.
"""
import json
import pytest
import torch

from s1_elastic import GLOBAL_BATCH, CheckpointStore
from s1_logic import S1Config
from s1_port import REGRAFT_FORMAT, TOPOLOGY_V1, TOPOLOGY_V2, trainable_names
from s1_regraft import KEEP, effective_gain_stats, regraft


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


def test_regraft_keeps_only_the_projection(tmp_path):
    store, checkpoint = build_run(tmp_path)
    payload = regraft(checkpoint, store)
    assert payload['format'] == REGRAFT_FORMAT
    assert set(payload['projection']) == set(KEEP)
    assert payload['receipt']['kept_parameters'] == 3278080
    assert payload['dropped']['tensors'] == 200
    assert payload['dropped']['parameters'] == 26214440
    assert payload['projection']['projection.weight'].dtype == torch.float32


def test_regraft_projection_is_bitwise_the_source_master(tmp_path):
    master = masters()
    store, checkpoint = build_run(tmp_path, master=master)
    payload = regraft(checkpoint, store)
    for name in KEEP:
        assert torch.equal(payload['projection'][name], master[name])


def test_regraft_records_source_identity_and_reset_semantics(tmp_path):
    store, checkpoint = build_run(tmp_path, step=500)
    payload = regraft(checkpoint, store)
    manifest = json.loads((checkpoint / 'manifest.json').read_text())
    assert payload['source']['step'] == 500
    assert payload['source']['run_id'] == store.run_id
    assert payload['source']['state_sha256'] == manifest['files']['state.pt']['sha256']
    assert payload['source']['base_sha256'] == manifest['base_sha256']
    # A warm start is not a resume: this must be unambiguous in the receipt.
    assert payload['receipt']['moments_reset'] and payload['receipt']['sampler_reset']


def test_regraft_reports_how_much_function_is_discarded(tmp_path):
    store, checkpoint = build_run(tmp_path, master=masters(theta=.004))
    stats = regraft(checkpoint, store)['receipt']['source_v1_effective_gain']
    assert stats['layers'] == 40
    # |0.5*tanh(theta)|: the step100 ablation measured max 0.0012, so a real
    # checkpoint whose maximum is this small is warm-starting almost nothing.
    assert stats['abs_max'] == pytest.approx(.5 * torch.tanh(torch.tensor(.004)).item())
    assert stats['abs_min'] < stats['abs_max']


def test_regraft_refuses_a_run_that_is_already_v2(tmp_path):
    config = S1Config(topology=TOPOLOGY_V2, gate_target=.9, gate_offset=.1,
                      gate_ramp_updates=150, total_updates=600, warmup_updates=50,
                      lambda_depth=0., lambda_action=1., anchor_action=.5)
    store, checkpoint = build_run(tmp_path, config=config)
    with pytest.raises(ValueError, match='not the LoRA-residual topology'):
        regraft(checkpoint, store)


def test_regraft_refuses_an_incomplete_master_set(tmp_path):
    master = masters()
    del master['layers.7.vlm_k.a.weight']
    store, checkpoint = build_run(tmp_path, master=master)
    with pytest.raises(ValueError, match='full v1 trainable set'):
        regraft(checkpoint, store)


def test_regraft_refuses_a_nonfinite_projection(tmp_path):
    master = masters()
    master['projection.bias'][3] = float('nan')
    store, checkpoint = build_run(tmp_path, master=master)
    with pytest.raises(ValueError, match='Nonfinite source projection'):
        regraft(checkpoint, store)


def test_regraft_refuses_a_tampered_checkpoint(tmp_path):
    store, checkpoint = build_run(tmp_path)
    with (checkpoint / 'state.pt').open('ab') as f:
        f.write(b'x')
    with pytest.raises(ValueError, match='checksum mismatch'):
        regraft(checkpoint, store)


def test_effective_gain_stats_is_none_without_thetas():
    assert effective_gain_stats({'projection.bias': torch.zeros(4)}) is None
