"""Offline verification of an immutable S1 evaluation snapshot.

This verifies the adapter and provenance, not full-model GPU readiness.
The optional committed checkpoint proves the FP32 export exactly matches masters.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files(root, manifest):
    for name, item in manifest['files'].items():
        require(Path(name).name == name, 'Unsafe manifest filename')
        p = root / name
        require(p.is_file() and not p.is_symlink(), f'Missing/symlink file: {name}')
        require(p.stat().st_size == item['bytes'], f'Size mismatch: {name}')
        require(digest(p) == item['sha256'], f'Hash mismatch: {name}')


def verify_snapshot(root, source=None, committed=None):
    root = Path(root)
    marker = json.loads((root / 'COMPLETE.json').read_text())
    require(digest(root / 'snapshot_manifest.json') == marker['snapshot_manifest_sha256'],
            'Snapshot completion marker mismatch')
    manifest = json.loads((root / 'snapshot_manifest.json').read_text())
    verify_files(root, manifest)
    base = json.loads((root / 'base.json').read_text())
    provenance = json.loads((root / 'provenance.json').read_text())
    payload = torch.load(root / 'adapter_model.pt', map_location='cpu', weights_only=True)
    original = json.loads((root / 'source_checkpoint_manifest.json').read_text())
    original_marker = json.loads((root / 'source_checkpoint_COMPLETE.json').read_text())
    require(original_marker['manifest_sha256'] == digest(root / 'source_checkpoint_manifest.json'),
            'Original checkpoint completion marker mismatch')
    require(original['base_sha256'] == digest(root / 'base.json'), 'Original base mismatch')
    require(payload['format'] == 'lingbot_s1_eval_adapter_fp32_v1', 'Wrong export format')
    require(payload['provenance'] == provenance, 'Embedded provenance mismatch')
    require(payload['config'] == base['provenance']['config'] ==
            json.loads((root / 'config_snapshot.json').read_text()), 'Config mismatch')
    require(payload['optimizer_step'] == manifest['optimizer_step'] == original['step'] ==
            provenance['optimizer_step'], 'Step mismatch')
    require(base['run_id'] == manifest['run_id'] == original['run_id'] ==
            provenance['run_id'], 'Run identity mismatch')
    require(provenance['global_cursor'] == original['step'] * 1024, 'Global cursor mismatch')
    require(not provenance['optimizer_included'] and not provenance['frozen_weights_included'],
            'Not an adapter-only snapshot')
    # The image-port topology is part of the trained function. v1 snapshots have
    # no `topology` key at all, so their absence IS the v1 declaration.
    topology = payload.get('topology', 'lora_residual_v1')
    require(topology == base['provenance']['config'].get('topology', 'lora_residual_v1'),
            'Snapshot topology disagrees with the training config')
    expected = {'projection.weight': (1280, 2560), 'projection.bias': (1280,)}
    if topology == 'lora_residual_v1':
        for i in range(40):
            expected[f'layers.{i}.theta'] = ()
            for branch in 'kv':
                expected[f'layers.{i}.vlm_{branch}.a.weight'] = (32, 5120)
                expected[f'layers.{i}.vlm_{branch}.b.weight'] = (5120, 32)
        total = 29492520
    elif topology == 'convex_replace_v2':
        # Both image sources share the frozen k_img/v_img, so the only per-layer
        # trainable left is the scalar offset on the forced replacement schedule.
        for i in range(40):
            expected[f'layers.{i}.gate'] = ()
        total = 3278120
        for key in ('gain', 'gate_offset'):
            require(key in payload, f'Convex-replacement snapshot must record {key}')
        require(isinstance(payload['gain'], float) and 0. <= payload['gain'] <= 1.,
                'Snapshot replacement gain outside [0,1]')
        require(isinstance(payload['gate_offset'], float) and 0. <= payload['gate_offset'] <= .5,
                'Snapshot gate offset cap outside [0,0.5]')
        cfg = base['provenance']['config']
        update = original['step']
        start = cfg.get('gate_start_updates', 0)
        gain = float(cfg['gate_target']) * min(1., max(0., (update-start) / cfg['gate_ramp_updates']))
        require(payload['gain'] == gain and payload.get('schedule_update') == update,
                'Snapshot gain is not the checkpoint schedule position')
        require(payload.get('gain_semantics') == 'checkpoint_boundary_next_update',
                'Snapshot has no exact checkpoint gain semantics')
        require(payload['gate_offset'] == cfg['gate_offset'], 'Gate offset differs from configuration')
    else:
        raise ValueError('Unknown adapter topology: ' + repr(topology))
    state = payload['adapter']
    require(state.keys() == expected.keys(), 'Adapter parameter key mismatch')
    for name, value in state.items():
        require(tuple(value.shape) == expected[name], f'Shape mismatch: {name}')
        require(value.dtype == torch.float32, f'Non-FP32 master: {name}')
        require(bool(torch.isfinite(value).all()), f'Nonfinite parameter: {name}')
    require(sum(v.numel() for v in state.values()) == provenance['parameters'] == total,
            'Parameter count mismatch')
    source_matches = {}
    if source:
        for name, expected_hash in base['provenance']['source'].items():
            source_matches[name] = digest(Path(source) / name) == expected_hash
        require(all(source_matches.values()), f'Deployed source mismatch: {source_matches}')
    exact = None
    if committed:
        committed = Path(committed)
        cm = json.loads((committed / 'manifest.json').read_text())
        require(cm == original, 'Different committed checkpoint')
        verify_files(committed, cm)
        if cm['format'] == 'port_v2_split_resume_v1':
            adapter_state = torch.load(committed / 'adapter.pt', map_location='cpu', weights_only=True)
            runtime = torch.load(committed / 'runtime.pt', map_location='cpu', weights_only=False)
            x = {'optim': dict(runtime['optim_metadata'], master=adapter_state['master']),
                 'sampler': runtime['sampler']}
            require(adapter_state['inference'] == runtime['inference'], 'Split inference state differs')
            require(adapter_state['inference']['gain'] == payload['gain'], 'Export changed saved gain')
        else:
            x = torch.load(committed / 'state.pt', map_location='cpu', weights_only=False)
        require(x['optim']['update'] == original['step'] and x['optim']['microstep'] == 0,
                'Checkpoint is not the committed update boundary')
        require(x['sampler']['cursor'] == provenance['global_cursor'], 'Sampler cursor mismatch')
        masters = x['optim']['master']
        require(masters.keys() == state.keys(), 'Master key mismatch')
        exact = all(torch.equal(masters[k], state[k]) for k in state)
        require(exact, 'Export differs from source FP32 masters')
    report = {
        'status': 'ADAPTER_SNAPSHOT_VERIFIED_FULL_MODEL_NOT_LOADED',
        'step': original['step'], 'run_id': base['run_id'], 'topology': topology,
        'snapshot': str(root.resolve()), 'adapter_sha256': digest(root / 'adapter_model.pt'),
        'source_checkpoint_state_sha256': original['files'].get('state.pt', {}).get('sha256'),
        'source_checkpoint_payload_sha256': {n: v['sha256'] for n, v in original['files'].items()},
        'snapshot_files_verified': len(manifest['files']), 'tensor_count': len(state),
        'parameters': sum(v.numel() for v in state.values()),
        'all_finite': True, 'source_files_verified': len(source_matches),
        'exact_source_master_match': exact, 'frozen_model_strict_load': 'PENDING',
        'pentas_gpu_inference': 'PENDING', 'robotwin_episodes': 0,
    }
    return payload, report


def load_into_adapter(adapter, payload):
    """Strictly copy snapshot masters into a newly installed, unfrozen adapter.

    Call before freezing the adapter for inference. Do not use module state_dict:
    DepthAdapter registers shared frozen cross-attention parameters as children.
    """
    from s1_optim import checked_trainables
    expected = checked_trainables(adapter)
    state = payload['adapter']
    require(expected.keys() == state.keys(), 'Live adapter parameter keys differ')
    for name, p in expected.items():
        require(not p.is_meta, f'Live adapter parameter is meta: {name}')
        require(p.shape == state[name].shape, f'Live adapter shape differs: {name}')
        require(bool(torch.isfinite(state[name]).all()), f'Invalid source tensor: {name}')
    with torch.no_grad():
        for name, p in expected.items():
            p.copy_(state[name])
            require(torch.equal(p.cpu(), state[name].to(dtype=p.dtype)),
                    f'Live parameter failed exact dtype-cast comparison: {name}')
    receipt = {'strict_adapter_load': True, 'parameters_loaded': len(expected),
               'topology': adapter.topology}
    # The replacement fraction is a scheduled, non-learned part of the trained
    # function, so it must be restored from the snapshot, not left at zero.
    if adapter.topology != 'lora_residual_v1':
        require(payload.get('topology') == adapter.topology, 'Snapshot/live topology differ')
        require(payload['gate_offset'] == adapter.gate_offset, 'Snapshot gate offset cap differs')
        receipt['gain'] = adapter.set_gain(payload['gain'])
        receipt['effective_gain_min_max'] = [min(g := adapter.effective_gains()), max(g)]
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--committed', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _, report = verify_snapshot(args.snapshot, args.source, args.committed)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
