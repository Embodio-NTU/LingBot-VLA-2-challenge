"""Offline verification of an immutable S1 evaluation snapshot.

This verifies the trained tensors and provenance, not full-model GPU readiness.
The optional committed checkpoint proves the FP32 export exactly matches masters.

Through `convex_replace_v2` the trained tensors are the adapter alone.
`segment_residual_v3` also finetunes the LingBot prefix, so such a snapshot has a
second file; the declaration is cross-checked against the training config, so a
snapshot cannot quietly omit half of what was trained.

Deliberately importless: no s1_* module is loaded, so the shape and count
expectations here are an independent statement of the contract rather than a
restatement of the trainer's own. Where a quantity is decided by the frozen
LingBot config (the prefix segmentation) it is read from the tensor and checked
for internal consistency instead of being hardcoded.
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
            'Snapshot carries optimizer state or frozen weights')
    # The image-port topology is part of the trained function. v1 snapshots have
    # no `topology` key at all, so their absence IS the v1 declaration.
    topology = payload.get('topology', 'lora_residual_v1')
    config = base['provenance']['config']
    require(topology == config.get('topology', 'lora_residual_v1'),
            'Snapshot topology disagrees with the training config')
    state = payload['adapter']
    expected = {'projection.weight': (1280, 2560), 'projection.bias': (1280,)}
    if topology == 'lora_residual_v1':
        for i in range(40):
            expected[f'layers.{i}.theta'] = ()
            for branch in 'kv':
                expected[f'layers.{i}.vlm_{branch}.a.weight'] = (32, 5120)
                expected[f'layers.{i}.vlm_{branch}.b.weight'] = (5120, 32)
        total = 29492520
    elif topology in ('convex_replace_v2', 'segment_residual_v3'):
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
        initial = float(cfg.get('gate_initial', 0.))
        gain = initial + (float(cfg['gate_target']) - initial) * min(1., max(0., (update-start) / cfg.get('gate_ramp_updates',1)))
        require(payload['gain'] == gain and payload.get('schedule_update') == update,
                'Snapshot gain is not the checkpoint schedule position')
        require(payload.get('gain_semantics') == 'checkpoint_boundary_next_update',
                'Snapshot has no exact checkpoint gain semantics')
        require(payload['gate_offset'] == cfg['gate_offset'], 'Gate offset differs from configuration')
        if topology == 'segment_residual_v3':
            # The residual's row count is the prefix segmentation it was trained
            # on -- four for the 286-token payload: ViT patches, language, current
            # depth queries, future depth queries. It is READ from the tensor and
            # then checked for internal consistency, so this verifier stays
            # importless and does not have to agree in advance with a layout that
            # the frozen LingBot config decides. The total is computed for the
            # same reason: a hardcoded count would be a second, divergent
            # statement of the same arithmetic.
            rank = config.get('segment_rank')
            require(isinstance(rank, int) and 1 <= rank <= 64, 'Segment residual rank outside [1,64]')
            require('residual.scale' in state and state['residual.scale'].dim() == 2,
                    'Segment-residual snapshot is missing a 2-D residual.scale')
            segments = int(state['residual.scale'].shape[0])
            require(2 <= segments <= 16, 'Implausible prefix segment count')
            expected['residual.scale'] = (segments, 1280)
            expected['residual.shift'] = (segments, 1280)
            expected['residual.down'] = (segments, 1280, rank)
            expected['residual.up'] = (segments, rank, 1280)
            total += segments * 1280 * (2 + 2 * rank)
    else:
        raise ValueError('Unknown adapter topology: ' + repr(topology))
    require(state.keys() == expected.keys(), 'Adapter parameter key mismatch')
    for name, value in state.items():
        require(tuple(value.shape) == expected[name], f'Shape mismatch: {name}')
        require(value.dtype == torch.float32, f'Non-FP32 master: {name}')
        require(bool(torch.isfinite(value).all()), f'Nonfinite parameter: {name}')
    require(sum(v.numel() for v in state.values()) == provenance['parameters'] == total,
            'Parameter count mismatch')
    # A `segment_residual_v3` run also finetunes the 4.47e9-parameter LingBot
    # prefix, so its snapshot is not adapter-only and the second file is not
    # optional: evaluating the adapter against the released prefix would be a
    # different model. Reading it costs ~17.9GiB of host RAM and a full-tensor
    # finiteness sweep, which is why it is only done when declared.
    prefix_included = bool(provenance.get('prefix_finetune_included'))
    require(prefix_included == bool(config.get('prefix_trainable')),
            'Snapshot prefix declaration disagrees with the training config')
    prefix = None
    if prefix_included:
        require('prefix_finetuned.pt' in manifest['files'],
                'Prefix finetune declared but prefix_finetuned.pt is not in the manifest')
        prefix_payload = torch.load(root / 'prefix_finetuned.pt', map_location='cpu', weights_only=True)
        require(prefix_payload['format'] == 'lingbot_s1_eval_prefix_fp32_v1',
                'Wrong prefix export format')
        # Binds the two files to each other, so a prefix cannot be paired with an
        # adapter from a different update of the same run.
        require(prefix_payload['adapter_model_sha256'] == digest(root / 'adapter_model.pt'),
                'Prefix payload is not bound to this adapter file')
        require(prefix_payload['provenance'] == provenance and prefix_payload['config'] == config
                and prefix_payload['topology'] == topology
                and prefix_payload['optimizer_step'] == provenance['optimizer_step'],
                'Prefix payload identity mismatch')
        prefix = prefix_payload['prefix']
        require(not any(k.startswith('prefix.') for k in prefix),
                'Prefix keys must be stored without the optimizer namespace')
        for name, value in prefix.items():
            require(value.dtype == torch.float32, f'Non-FP32 prefix master: {name}')
            require(bool(torch.isfinite(value).all()), f'Nonfinite prefix parameter: {name}')
        require(len(prefix) == provenance['prefix_tensors'], 'Prefix tensor count mismatch')
        require(sum(v.numel() for v in prefix.values()) == provenance['prefix_parameters'],
                'Prefix parameter count mismatch')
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
        elif cm['format']=='port_v3_split_resume_v1':
            # Only --committed local audits need the training checkpoint reader.
            # Standalone inference snapshots remain independent of training code.
            from s1_split_v3 import read_state
            x=read_state(committed,cm,model_only=True)
            require(x['inference']['gain']==payload['gain'],'Export changed saved gain')
        else:
            x = torch.load(committed / 'state.pt', map_location='cpu', weights_only=False)
        require(x['optim']['update'] == original['step'] and x['optim']['microstep'] == 0,
                'Checkpoint is not the committed update boundary')
        require(x['sampler']['cursor'] == provenance['global_cursor'], 'Sampler cursor mismatch')
        masters = x['optim']['master']
        # Split on the optimizer namespace rather than compared whole: a v3
        # checkpoint's masters are the adapter PLUS the finetuned prefix, which
        # lives in its own exported file. Both halves are matched, each against
        # the file that carries it.
        adapter_masters = {k: v for k, v in masters.items() if not k.startswith('prefix.')}
        require(adapter_masters.keys() == state.keys(), 'Master key mismatch')
        exact = all(torch.equal(adapter_masters[k], state[k]) for k in state)
        require(exact, 'Export differs from source FP32 masters')
        prefix_masters = {k[len('prefix.'):]: v for k, v in masters.items() if k.startswith('prefix.')}
        if prefix is None:
            require(not prefix_masters, 'Checkpoint has prefix masters the snapshot does not export')
        else:
            require(prefix_masters.keys() == prefix.keys(), 'Prefix master key mismatch')
            prefix_exact = all(torch.equal(prefix_masters[k], prefix[k]) for k in prefix)
            require(prefix_exact, 'Exported prefix differs from source FP32 masters')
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
        'prefix_finetune_included': prefix_included,
        'prefix_tensor_count': 0 if prefix is None else len(prefix),
        'prefix_parameters': 0 if prefix is None else sum(v.numel() for v in prefix.values()),
        'prefix_sha256': digest(root / 'prefix_finetuned.pt') if prefix_included else None,
    }
    if prefix is not None:
        payload['prefix'] = prefix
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
    if adapter.topology == 'segment_residual_v3':
        # The residual is the reason this topology exists; its rows are bound to a
        # specific prefix segmentation, so a silent row permutation would be a
        # wrong model that loads cleanly.
        require(tuple(state['residual.scale'].shape) == (adapter.residual.segments, 1280),
                'Snapshot segment count differs from the live prefix layout')
        receipt['segments'] = adapter.residual.segments
        receipt['segment_rank'] = adapter.segment_rank
        receipt['segment_layout'] = adapter.segment_layout
    return receipt


def load_into_prefix(prefix_module, payload):
    """Strictly copy a finetuned prefix's FP32 masters into the live prefix.

    Only `segment_residual_v3` produces these. The live module declares which of
    its tensors were trainable (`FrozenPrefix.trainable_named()`); that set must
    match the snapshot exactly, so a release prefix and a finetuned one can never
    be mixed by halves. Copied under cast to the module's own dtype -- bf16 at
    inference -- which is what the training forward used too.
    """
    state = payload['prefix']
    expected = prefix_module.trainable_named()
    require(expected.keys() == state.keys(), 'Live prefix parameter keys differ')
    for name, p in expected.items():
        require(not p.is_meta, f'Live prefix parameter is meta: {name}')
        require(p.shape == state[name].shape, f'Live prefix shape differs: {name}')
    with torch.no_grad():
        for name, p in expected.items():
            p.copy_(state[name])
    return {'strict_prefix_load': True, 'tensors_loaded': len(expected),
            'parameters_loaded': sum(p.numel() for p in expected.values())}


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
