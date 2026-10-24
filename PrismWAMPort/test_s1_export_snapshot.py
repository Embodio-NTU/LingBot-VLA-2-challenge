"""The exported snapshot must satisfy evaluation/verify_snapshot.py exactly.

Both the legacy v1 and the new v2 topologies are exported and then verified
through the real consumer, including the bitwise FP32-master comparison. This is
the check that a new run is actually evaluable before any GPU time is spent.
"""
import json
from pathlib import Path
import sys
import pytest
import torch

from s1_elastic import GLOBAL_BATCH, CheckpointStore
from s1_export_snapshot import EXPORT_FORMAT, export
from s1_logic import S1Config
from s1_port import TOPOLOGY_V1, TOPOLOGY_V2, trainable_names

sys.path.insert(0, str(Path(__file__).parent / 'evaluation'))
from verify_snapshot import verify_snapshot  # noqa: E402

V1 = dict(lambda_depth=0., lambda_action=1., anchor_action=1., lora_bound=1.)
V2 = dict(topology=TOPOLOGY_V2, gate_target=.9, gate_offset=.1, gate_ramp_updates=150,
          total_updates=600, warmup_updates=50, lambda_depth=0., lambda_action=1.,
          anchor_action=.5)


def masters(topology):
    state = {'projection.weight': torch.randn(1280, 2560), 'projection.bias': torch.randn(1280)}
    for i in range(40):
        if topology == TOPOLOGY_V1:
            state[f'layers.{i}.theta'] = torch.full((), .004)
            for branch in 'kv':
                state[f'layers.{i}.vlm_{branch}.a.weight'] = torch.randn(32, 5120)
                state[f'layers.{i}.vlm_{branch}.b.weight'] = torch.randn(5120, 32)
        else:
            state[f'layers.{i}.gate'] = torch.full((), .3)
    assert set(state) == trainable_names(topology, 40)
    return state


def build_run(tmp_path, topology, step=100, master=None):
    config = S1Config(**(V1 if topology == TOPOLOGY_V1 else V2)).as_dict()
    store = CheckpointStore(tmp_path / 'run', create=True)
    store.set_base({'mode': 'S1-full-clean', 'config': config, 'source': {}})
    pending = store.begin(step, 2)
    store.write(pending, 'state.pt', {'optim': {'master': master or masters(topology), 'optimizer': {},
                                                'update': step, 'config': config, 'microstep': 0},
                                      'sampler': {'cursor': step * GLOBAL_BATCH},
                                      'augmentation': 'per-global-ordinal-v1'})
    for rank in range(2):
        store.write(pending, f'rng_{rank}.pt', {'torch': torch.get_rng_state()})
    return store, store.commit(pending)


@pytest.mark.parametrize('topology,tensors,parameters',
                         [(TOPOLOGY_V1, 202, 29492520), (TOPOLOGY_V2, 42, 3278120)])
def test_exported_snapshot_passes_the_real_verifier(tmp_path, topology, tensors, parameters):
    store, checkpoint = build_run(tmp_path, topology)
    out = tmp_path / 'snapshot'
    provenance = export(store, checkpoint, out)
    assert provenance['parameters'] == parameters and provenance['tensors'] == tensors
    payload, report = verify_snapshot(out, committed=checkpoint)
    assert report['topology'] == topology
    assert report['exact_source_master_match'] is True
    assert report['parameters'] == parameters and report['tensor_count'] == tensors
    assert payload['format'] == EXPORT_FORMAT


def test_v2_snapshot_carries_the_scheduled_gain(tmp_path):
    store, checkpoint = build_run(tmp_path, TOPOLOGY_V2)
    out = tmp_path / 'snapshot'
    export(store, checkpoint, out)
    payload = torch.load(out / 'adapter_model.pt', map_location='cpu', weights_only=True)
    # Evaluating a convex-replacement adapter at gain 0 is a different model, so
    # the end-of-schedule gain has to travel with the weights.
    assert payload['gain'] == .9 and payload['gate_offset'] == .1
    assert payload['topology'] == TOPOLOGY_V2


def test_v1_snapshot_omits_gain_fields_and_still_verifies(tmp_path):
    store, checkpoint = build_run(tmp_path, TOPOLOGY_V1)
    out = tmp_path / 'snapshot'
    export(store, checkpoint, out)
    payload = torch.load(out / 'adapter_model.pt', map_location='cpu', weights_only=True)
    assert 'gain' not in payload and 'gate_offset' not in payload
    verify_snapshot(out, committed=checkpoint)


def test_verifier_rejects_a_mislabelled_topology(tmp_path):
    """A consistently re-sealed snapshot still cannot lie about its topology.

    Relabelling the payload alone trips the file hash, so this re-seals the
    manifest and completion marker too -- which is exactly the case the hashes
    cannot catch and the new topology cross-check must.
    """
    from s1_elastic import atomic_json
    from s1_logic import sha256
    store, checkpoint = build_run(tmp_path, TOPOLOGY_V2)
    out = tmp_path / 'snapshot'
    export(store, checkpoint, out)
    payload = torch.load(out / 'adapter_model.pt', map_location='cpu', weights_only=True)
    payload['topology'] = TOPOLOGY_V1
    torch.save(payload, out / 'adapter_model.pt')
    manifest = json.loads((out / 'snapshot_manifest.json').read_text())
    manifest['files']['adapter_model.pt'] = {'bytes': (out / 'adapter_model.pt').stat().st_size,
                                             'sha256': sha256(out / 'adapter_model.pt')}
    atomic_json(out / 'snapshot_manifest.json', manifest)
    atomic_json(out / 'COMPLETE.json', {'snapshot_manifest_sha256': sha256(out / 'snapshot_manifest.json')})
    with pytest.raises(ValueError, match='topology disagrees'):
        verify_snapshot(out)


def test_export_refuses_a_mid_accumulation_checkpoint(tmp_path):
    store = CheckpointStore(tmp_path / 'run', create=True)
    config = S1Config(**V2).as_dict()
    store.set_base({'mode': 'S1-full-clean', 'config': config})
    pending = store.begin(100, 1)
    store.write(pending, 'state.pt', {'optim': {'master': masters(TOPOLOGY_V2), 'optimizer': {},
                                                'update': 100, 'config': config, 'microstep': 7},
                                      'sampler': {'cursor': 100 * GLOBAL_BATCH},
                                      'augmentation': 'per-global-ordinal-v1'})
    store.write(pending, 'rng_0.pt', {'torch': torch.get_rng_state()})
    checkpoint = store.commit(pending)
    with pytest.raises(ValueError, match='committed update boundary'):
        export(store, checkpoint, tmp_path / 'snapshot')


def test_export_never_overwrites_an_existing_snapshot(tmp_path):
    store, checkpoint = build_run(tmp_path, TOPOLOGY_V2)
    out = tmp_path / 'snapshot'
    export(store, checkpoint, out)
    with pytest.raises(FileExistsError):
        export(store, checkpoint, out)


def test_snapshot_manifest_covers_every_written_file(tmp_path):
    store, checkpoint = build_run(tmp_path, TOPOLOGY_V2)
    out = tmp_path / 'snapshot'
    export(store, checkpoint, out)
    manifest = json.loads((out / 'snapshot_manifest.json').read_text())
    on_disk = {p.name for p in out.iterdir()}
    assert on_disk == set(manifest['files']) | {'snapshot_manifest.json', 'COMPLETE.json'}
