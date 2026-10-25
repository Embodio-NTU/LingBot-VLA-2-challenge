"""The exported snapshot must satisfy evaluation/verify_snapshot.py exactly.

The legacy v1, the v2 and the v3 topologies are each exported and then verified
through the real consumer, including the bitwise FP32-master comparison. This is
the check that a new run is actually evaluable before any GPU time is spent.

The v3 cases additionally cover the two-file split: with the LingBot prefix
unfrozen, the masters are no longer the adapter alone, and a snapshot that
dropped or mispaired the prefix half would load cleanly as a different model.
"""
import json
from pathlib import Path
import sys
import pytest
import torch

from s1_elastic import GLOBAL_BATCH, CheckpointStore
from s1_export_snapshot import EXPORT_FORMAT, PREFIX_EXPORT_FORMAT, PREFIX_FILE, export
from s1_logic import S1Config
from s1_optim import PREFIX_NAMESPACE
from s1_port import TOPOLOGY_V1, TOPOLOGY_V2, TOPOLOGY_V3, trainable_names

sys.path.insert(0, str(Path(__file__).parent / 'evaluation'))
from verify_snapshot import verify_snapshot  # noqa: E402

V1 = dict(lambda_depth=0., lambda_action=1., anchor_action=1., lora_bound=1.)
V2 = dict(topology=TOPOLOGY_V2, gate_target=.9, gate_offset=.1, gate_ramp_updates=150,
          total_updates=600, warmup_updates=50, lambda_depth=0., lambda_action=1.,
          anchor_action=.5)
# The shipped stage-3 config itself, so this test fails if that file and the
# exporter ever disagree about what a v3 run produces.
V3 = json.loads((Path(__file__).with_name('s1_config_port_v3.json')).read_text())
SEGMENTS, RANK = 4, V3['segment_rank']
# Two stand-in prefix masters. Only their count, dtype and finiteness are part of
# the contract -- the real set is whatever FrozenPrefix declares trainable, and
# `verify_snapshot` is deliberately importless about it.
PREFIX_MASTERS = {'qwenvl_with_expert.layers.0.weight': (8, 8), 'depth_align_embs': (4, 8)}


def masters(topology, prefix=False):
    state = {'projection.weight': torch.randn(1280, 2560), 'projection.bias': torch.randn(1280)}
    for i in range(40):
        if topology == TOPOLOGY_V1:
            state[f'layers.{i}.theta'] = torch.full((), .004)
            for branch in 'kv':
                state[f'layers.{i}.vlm_{branch}.a.weight'] = torch.randn(32, 5120)
                state[f'layers.{i}.vlm_{branch}.b.weight'] = torch.randn(5120, 32)
        else:
            state[f'layers.{i}.gate'] = torch.full((), .3)
    if topology == TOPOLOGY_V3:
        state['residual.scale'] = torch.randn(SEGMENTS, 1280) * .01
        state['residual.shift'] = torch.randn(SEGMENTS, 1280) * .01
        state['residual.down'] = torch.randn(SEGMENTS, 1280, RANK) * .02
        state['residual.up'] = torch.randn(SEGMENTS, RANK, 1280) * .01
    assert set(state) == trainable_names(topology, 40, RANK if topology == TOPOLOGY_V3 else 0)
    if prefix:
        for name, shape in PREFIX_MASTERS.items():
            state[PREFIX_NAMESPACE + name] = torch.randn(*shape)
    return state


def build_run(tmp_path, topology, step=100, master=None):
    overrides = {TOPOLOGY_V1: V1, TOPOLOGY_V2: V2, TOPOLOGY_V3: V3}[topology]
    config = S1Config(**overrides).as_dict()
    store = CheckpointStore(tmp_path / 'run', create=True)
    store.set_base({'mode': 'S1-full-clean', 'config': config, 'source': {}})
    pending = store.begin(step, 2)
    default = masters(topology, prefix=bool(config.get('prefix_trainable')))
    store.write(pending, 'state.pt', {'optim': {'master': master or default, 'optimizer': {},
                                                'update': step, 'config': config, 'microstep': 0},
                                      'sampler': {'cursor': step * GLOBAL_BATCH},
                                      'augmentation': 'per-global-ordinal-v1'})
    for rank in range(2):
        store.write(pending, f'rng_{rank}.pt', {'torch': torch.get_rng_state()})
    return store, store.commit(pending)


@pytest.mark.parametrize('topology,tensors,parameters',
                         [(TOPOLOGY_V1, 202, 29492520), (TOPOLOGY_V2, 42, 3278120),
                          (TOPOLOGY_V3, 46, 3370280)])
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


def test_v3_snapshot_splits_the_prefix_into_its_own_bound_file(tmp_path):
    """The adapter stays 13MiB; the ~18GiB finetuned prefix is a separate file.

    Both halves are declared in the provenance and the prefix is bound to the
    adapter file's own hash, so a prefix from another update of the same run
    cannot be paired with this adapter.
    """
    store, checkpoint = build_run(tmp_path, TOPOLOGY_V3)
    out = tmp_path / 'snapshot'
    provenance = export(store, checkpoint, out)
    assert provenance['prefix_finetune_included'] is True
    assert provenance['prefix_tensors'] == len(PREFIX_MASTERS)
    assert provenance['prefix_parameters'] == sum(a * b for a, b in PREFIX_MASTERS.values())
    # The adapter half is unaffected by the prefix half's existence.
    assert provenance['parameters'] == 3370280 and provenance['tensors'] == 46
    payload = torch.load(out / PREFIX_FILE, map_location='cpu', weights_only=True)
    assert payload['format'] == PREFIX_EXPORT_FORMAT
    assert set(payload['prefix']) == set(PREFIX_MASTERS)
    # Stored without the optimizer namespace, so the keys load straight into
    # FrozenPrefix.trainable_named().
    assert not any(k.startswith(PREFIX_NAMESPACE) for k in payload['prefix'])
    _, report = verify_snapshot(out, committed=checkpoint)
    assert report['topology'] == TOPOLOGY_V3
    assert report['prefix_finetune_included'] is True
    assert report['prefix_tensor_count'] == len(PREFIX_MASTERS)
    assert report['exact_source_master_match'] is True


def test_v3_verification_exposes_the_prefix_for_the_eval_policy(tmp_path):
    store, checkpoint = build_run(tmp_path, TOPOLOGY_V3)
    out = tmp_path / 'snapshot'
    export(store, checkpoint, out)
    payload, _ = verify_snapshot(out)
    # s1_eval_policy switches on exactly this key to decide whether it is
    # evaluating the released prefix or a finetuned one.
    assert 'prefix' in payload and set(payload['prefix']) == set(PREFIX_MASTERS)
    state = torch.load(checkpoint / 'state.pt', map_location='cpu', weights_only=False)
    source = {k[len(PREFIX_NAMESPACE):]: v for k, v in state['optim']['master'].items()
              if k.startswith(PREFIX_NAMESPACE)}
    assert all(torch.equal(source[k], payload['prefix'][k]) for k in source)


def test_a_v3_checkpoint_without_prefix_masters_is_refused(tmp_path):
    """`prefix_trainable` and the presence of prefix masters must agree.

    A v3 run whose masters carry no prefix would export as adapter-only and then
    evaluate against the RELEASED prefix -- a silently different model, and the
    exact failure the declaration cross-check exists to make impossible.
    """
    with pytest.raises(ValueError, match='Prefix masters disagree with the run config'):
        store, checkpoint = build_run(tmp_path, TOPOLOGY_V3, master=masters(TOPOLOGY_V3))
        export(store, checkpoint, tmp_path / 'snapshot')


def test_a_v2_checkpoint_carrying_prefix_masters_is_refused(tmp_path):
    with pytest.raises(ValueError, match='Prefix masters disagree with the run config'):
        store, checkpoint = build_run(tmp_path, TOPOLOGY_V2,
                                      master=masters(TOPOLOGY_V2, prefix=True))
        export(store, checkpoint, tmp_path / 'snapshot')


def test_a_v3_adapter_alone_does_not_verify_without_its_prefix_file(tmp_path):
    from s1_elastic import atomic_json
    from s1_logic import sha256
    store, checkpoint = build_run(tmp_path, TOPOLOGY_V3)
    out = tmp_path / 'snapshot'
    export(store, checkpoint, out)
    # Remove the prefix half AND re-seal every hash, so this is the case the file
    # digests cannot catch and the declaration cross-check must.
    (out / PREFIX_FILE).unlink()
    manifest = json.loads((out / 'snapshot_manifest.json').read_text())
    del manifest['files'][PREFIX_FILE]
    atomic_json(out / 'snapshot_manifest.json', manifest)
    atomic_json(out / 'COMPLETE.json', {'snapshot_manifest_sha256': sha256(out / 'snapshot_manifest.json')})
    with pytest.raises(ValueError, match='prefix_finetuned.pt is not in the manifest'):
        verify_snapshot(out)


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
