"""CPU-only inference VLM export. Requires frozen dependencies; NOT standalone.

Reuse the full exporter checkpoint contract, streaming writer and tensor checks.
No optimizer/RNG payload is written, and source checkpoints are never modified.
"""
import argparse
from collections import OrderedDict
import math
import os
from pathlib import Path
import shutil
import struct
import uuid

import torch
from safetensors import safe_open

from full_checkpoint import (FullCheckpoint, check_space, digest, read_json, relative_file,
                             require, tensor_digest, tensor_spec, verify_tensor_stream,
                             write_json, write_weights)
from export_full_checkpoint import (ADAPTER_RUN, PREFIX_HASH, VLM_SCHEMA, bridge_shapes, safe_load,
                                    verify_checkpoint, verify_training, vlm_masters)

FORMAT = 'lingbot_prism_vlm_inference_v1'
PARAMETERS = 4466656768


def active_inventory(prefix_manifest):
    return {'prefix.flow.' + row['key'].removeprefix('model.'): row['shape']
            for row in prefix_manifest['retained']
            if not row['key'].startswith('model.input_perturbation.')}


class TornCheckpoint:
    def __init__(self, root, *, expected_run_id, expected_step):
        self.root = Path(root).absolute()
        marker = read_json(relative_file(self.root, 'COMPLETE.json'))
        require(marker['manifest_sha256'] == digest(relative_file(self.root, 'manifest.json')),
                'Partial/changed torn checkpoint')
        m = self.manifest = read_json(self.root / 'manifest.json')
        require(m['format'] == FORMAT and m['source_schema'] == VLM_SCHEMA, 'Wrong torn schema')
        require((m['run_id'], m['step']) == (expected_run_id, expected_step), 'Wrong run/step')
        require(not m['standalone'] and not m['optimizer_included'] and not m['rng_included'],
                'Wrong inference-only contract')
        actual = {str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_file()}
        require(actual == set(m['files']) | {'manifest.json', 'COMPLETE.json'}, 'Package inventory differs')
        for name, spec in m['files'].items():
            path = relative_file(self.root, name)
            require(path.stat().st_size == spec['bytes'] and digest(path) == spec['sha256'],
                    'Torn file mismatch: ' + name)
        base = read_json(self.root / 'provenance/base.json')
        source = read_json(self.root / 'provenance/checkpoint_manifest.json')
        complete = read_json(self.root / 'provenance/checkpoint_COMPLETE.json')
        require(digest(self.root / 'provenance/checkpoint_manifest.json') == complete['manifest_sha256']
                and digest(self.root / 'provenance/base.json') == source['base_sha256'], 'Source provenance changed')
        require(base['format'] == source['format'] == VLM_SCHEMA
                and base['run_id'] == source['run_id'] == m['run_id']
                and source['step'] == m['step'], 'Mixed source provenance')
        policy = base['provenance']['run_policy']
        require(policy['source_commit'] == m['training_commit'] and policy['purpose'] == 'formal'
                and policy['objective'] == 'demonstration_action_flow_only', 'Wrong training provenance')
        require(m['parent'] == base['provenance']['parent']
                and m['parent']['run_id'] == ADAPTER_RUN and m['parent']['step'] == 500
                and m['parent']['manifest_sha256'] == policy['parent_manifest_sha256'], 'Wrong frozen parent')
        require(digest(self.root / 'provenance/prefix_manifest.json') == PREFIX_HASH
                and policy['prefix_manifest_sha256'] == PREFIX_HASH, 'Wrong prefix architecture')
        expected = active_inventory(read_json(self.root / 'provenance/prefix_manifest.json'))
        require({k: v['shape'] for k, v in m['tensors'].items()} == expected, 'Incomplete VLM inventory')
        require(len(expected) == 721 and sum(math.prod(s) for s in expected.values()) == PARAMETERS,
                'Unexpected VLM parameter count')
        self.path = self.root / 'model.safetensors'
        with self.path.open('rb') as raw, safe_open(self.path, framework='pt', device='cpu') as weights:
            size = struct.unpack('<Q', raw.read(8))[0]
            import json
            header = json.loads(raw.read(size))
            require(weights.metadata() == {'format': FORMAT}, 'Wrong tensor file schema')
            require(set(weights.keys()) == set(expected), 'Wrong tensor keys')
            for name, spec in m['tensors'].items():
                tensor = weights.get_tensor(name)
                require(tensor.dtype == torch.bfloat16 and tensor_spec(tensor) ==
                        {k: spec[k] for k in ('shape', 'dtype', 'bytes')}, 'Wrong shape/dtype: ' + name)
                offset = 8 + size + header[name]['data_offsets'][0]
                require(verify_tensor_stream(raw, offset, spec['bytes'], tensor.dtype) == spec['sha256'],
                        'Nonfinite/corrupt VLM tensor: ' + name)
        self._reader = safe_open(self.path, framework='pt', device='cpu')

    def tensor(self, name):
        return self._reader.get_tensor(name)

    def load_into_existing(self, prefix, adapter):
        """For an already verified frozen policy: replace only active VLM tensors.

        Caller must verify its Star/encoders/VAEs/configs against frozen_assets.json
        and the supplied provenance. Parent bridge and inactive prefix are checked
        here, preventing accidental use of the teammate's older adapter100/700.
        """
        bridge = dict(adapter.named_parameters())
        expected_bridge = self.manifest['frozen_bridge_tensors']
        require(set(expected_bridge) == set(bridge_shapes()) and set(expected_bridge) <= set(bridge),
                'Frozen parent bridge keys differ')
        require(adapter.lora_bound == 1., 'Wrong parent500 bridge bound')
        # Adapter layers also reference frozen Star cross-attention parameters.
        # Check exactly the 202 learned bridge tensors, not those shared references.
        for name, spec in expected_bridge.items():
            value = bridge[name].detach().cpu().contiguous()
            require(tensor_spec(value) == {k: spec[k] for k in ('shape', 'dtype', 'bytes')}
                    and tensor_digest(value) == spec['sha256'], 'Wrong frozen parent500 bridge: ' + name)
        state = prefix.state_dict()
        original = read_json(self.root / 'provenance/prefix_manifest.json')
        retained = {'flow.' + x['key'].removeprefix('model.'): x for x in original['retained']}
        require(set(state) == set(retained), 'Existing prefix architecture differs')
        for name, target in state.items():
            require(target.dtype == torch.bfloat16 and list(target.shape) == retained[name]['shape'],
                    'Existing prefix shape/dtype differs: ' + name)
            key = 'prefix.' + name
            if key not in self.manifest['tensors']:
                require(tensor_digest(target.detach().cpu().contiguous()) == retained[name]['runtime_sha256'],
                        'Inactive frozen prefix changed: ' + name)
        # All dependency checks precede mutation. No partial strict=False loading.
        with torch.no_grad():
            for name, target in state.items():
                key = 'prefix.' + name
                if key in self.manifest['tensors']:
                    target.copy_(self.tensor(key))
        prefix.eval().requires_grad_(False)
        from prefix import clear_visual_cache
        clear_visual_cache(prefix.flow)
        return dict(run_id=self.manifest['run_id'], step=self.manifest['step'],
                    weights_sha256=self.manifest['files']['model.safetensors']['sha256'],
                    status='VLM_REPLACED_NOT_FORWARD_VERIFIED')


class TornOverlay(FullCheckpoint):
    """Virtual union of immutable full parent500 and trained VLM; writes no copy."""
    def __init__(self, torn, frozen_base):
        self.base = base = FullCheckpoint(frozen_base, expected_run_id=ADAPTER_RUN, expected_step=500)
        self.torn, self.root = torn, base.root
        parent_manifest = digest(base.root / 'provenance/checkpoint_manifest.json')
        require(parent_manifest == torn.manifest['parent']['manifest_sha256'], 'Wrong full parent500 dependency')
        require(digest(base.root / 'provenance/prefix_manifest.json') == PREFIX_HASH, 'Wrong base prefix')
        require(set(torn.manifest['frozen_bridge_tensors']) == base.names('bridge'), 'Incomplete frozen bridge inventory')
        for name, spec in torn.manifest['frozen_bridge_tensors'].items():
            require(base.manifest['tensors'].get('bridge.' + name) == spec, 'Wrong base bridge tensor: ' + name)
        require(set(torn.manifest['tensors']) == set(active_inventory(
            read_json(base.root / 'provenance/prefix_manifest.json'))), 'Overlay inventory differs')
        self.manifest = dict(base.manifest, format=FORMAT, standalone=False,
                             run_id=torn.manifest['run_id'], step=torn.manifest['step'],
                             source_schema=VLM_SCHEMA, training_commit=torn.manifest['training_commit'],
                             frozen_base_manifest_sha256=digest(base.root / 'manifest.json'),
                             tensors={**base.manifest['tensors'], **torn.manifest['tensors']},
                             files=torn.manifest['files'])

    def tensor(self, key):
        return self.torn.tensor(key) if key in self.torn.manifest['tensors'] else self.base.tensor(key)


def open_inference_checkpoint(path, *, expected_run_id, expected_step, frozen_base=None):
    if Path(path).is_file():
        from single_segment_checkpoint import SingleSegmentCheckpoint
        require(frozen_base is not None, 'Single compact checkpoint requires an explicit cached frozen base')
        return SingleSegmentCheckpoint(path, expected_run_id=expected_run_id, expected_step=expected_step,
                                       frozen_base_root=frozen_base)
    fmt = read_json(Path(path) / 'manifest.json')['format']
    if fmt == 'lingbot_prism_segment_standalone_v1':
        from merge_segment_checkpoint import StandaloneCheckpoint
        require(frozen_base is None, 'Standalone V3 must not use an external base')
        return StandaloneCheckpoint(path, expected_run_id=expected_run_id, expected_step=expected_step)
    if fmt == 'lingbot_prism_segment_inference_v1':
        from segment_checkpoint import SegmentCheckpoint
        require(frozen_base is not None, 'V3 checkpoint requires explicit frozen base')
        return SegmentCheckpoint(path, expected_run_id=expected_run_id, expected_step=expected_step,
                                 frozen_base_root=frozen_base)
    if fmt == 'lingbot_prism_convex_inference_v1':
        from convex_checkpoint import ConvexCheckpoint
        require(frozen_base is not None, 'Convex v2 checkpoint requires explicit frozen base')
        return ConvexCheckpoint(path, expected_run_id=expected_run_id, expected_step=expected_step,
                                frozen_base_root=frozen_base)
    if fmt == FORMAT:
        require(frozen_base is not None, 'VLM-only checkpoint requires explicit --frozen-base parent500')
        return TornOverlay(TornCheckpoint(path, expected_run_id=expected_run_id,
                                          expected_step=expected_step), frozen_base)
    require(frozen_base is None, '--frozen-base is only valid for VLM-only exports')
    return FullCheckpoint(path, expected_run_id=expected_run_id, expected_step=expected_step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run-root', 'training-source', 'prefix', 'calibration-receipt', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--expected-run-id', required=True)
    p.add_argument('--expected-training-commit', required=True)
    p.add_argument('--materialize', action='store_true')
    a = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    torch.set_num_threads(2)
    require(not a.out.exists() and a.out.parent.is_dir(), 'Output must be new with existing parent')
    cp, base, source, registry = verify_training(a)
    require(base['format'] == VLM_SCHEMA and registry is not None, 'Tearer requires full-VLM schema')
    prefix = read_json(a.prefix / 'manifest.json')
    require({k: v['shape'] for k, v in registry.items()} == active_inventory(prefix), 'Registry differs from prefix')
    # Match shard iteration order without materializing any model or optimizer tensors.
    order = []
    for rank in range(source['world']):
        payload = safe_load(cp / f'optim_{rank}.pt')
        order.extend(sorted(payload['master']))
        del payload
    require(len(order) == len(set(order)) == 721 and set(order) == set(registry), 'Invalid shard ownership')
    specs = OrderedDict((k, dict(shape=registry[k]['shape'], dtype='BF16',
                                bytes=math.prod(registry[k]['shape']) * 2)) for k in order)
    assets = {'provenance/base.json': a.run_root / 'base.json',
              'provenance/checkpoint_manifest.json': cp / 'manifest.json',
              'provenance/checkpoint_COMPLETE.json': cp / 'COMPLETE.json',
              'provenance/prefix_manifest.json': a.prefix / 'manifest.json',
              'provenance/calibration_receipt.json': a.calibration_receipt,
              'frozen_assets.json': Path(__file__).with_name('frozen_assets.json')}
    for name in base['provenance']['run_policy']['source_sha256']:
        assets['provenance/training_source/' + name] = a.training_source / name
    signatures = {str(path): (path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ctime_ns)
                  for path in assets.values()}
    plan = check_space(a.out.parent, sum(v['bytes'] for v in specs.values()), sum(p.stat().st_size for p in assets.values()))
    import json
    print(json.dumps(dict(plan, status='PLAN_VLM_ONLY_NOT_STANDALONE', tensors=len(specs),
                          run_id=a.expected_run_id, step=a.step, gpu_count=0), indent=2), flush=True)
    if not a.materialize:
        return
    pending = a.out.with_name(a.out.name + '.pending-' + uuid.uuid4().hex)
    pending.mkdir()
    def values():
        for key, master in vlm_masters(cp, source['world'], a.step, base['provenance']['config'], registry):
            yield key, master.to(torch.bfloat16)
    hashes = write_weights(pending / 'model.safetensors', specs, values(), format=FORMAT)
    # Independent exact reconstruction comparison, not just a self-checksum.
    compared = 0
    with safe_open(pending / 'model.safetensors', framework='pt', device='cpu') as exported:
        for key, master in vlm_masters(cp, source['world'], a.step, base['provenance']['config'], registry):
            actual, expected = exported.get_tensor(key).view(torch.uint16), master.to(torch.bfloat16).view(torch.uint16)
            require(torch.equal(actual, expected), 'BF16 reconstruction differs: ' + key)
            compared += actual.numel()
    require(compared == PARAMETERS, 'Reconstruction comparison incomplete')
    require(digest(a.run_root / 'bridge_parent500.pt') == base['provenance']['bridge_parent500_sha256'],
            'Frozen parent bridge changed during export')
    bridge = safe_load(a.run_root / 'bridge_parent500.pt')['state']
    bridge_specs = {k: dict(tensor_spec(t), sha256=tensor_digest(t)) for k, t in bridge.items()}
    for name, path in assets.items():
        require(signatures[str(path)] == (path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ctime_ns),
                'Source changed: ' + str(path))
        target = pending / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        with target.open('rb') as saved: os.fsync(saved.fileno())
    verify_checkpoint(a.run_root, a.step, a.expected_run_id)
    require(digest(a.run_root / 'bridge_parent500.pt') == base['provenance']['bridge_parent500_sha256'],
            'Frozen parent bridge changed during export')
    files = {str(path.relative_to(pending)): dict(bytes=path.stat().st_size, sha256=digest(path))
             for path in sorted(pending.rglob('*')) if path.is_file()}
    manifest = dict(format=FORMAT, source_schema=VLM_SCHEMA, standalone=False,
                    run_id=a.expected_run_id, step=a.step, training_commit=a.expected_training_commit,
                    optimizer_included=False, rng_included=False, precision='BF16 exact FP32 master cast',
                    parent=base['provenance']['parent'], frozen_bridge_tensors=bridge_specs,
                    frozen_dependencies='Parent500 bridge, original inactive prefix, Star/Wan, encoders, VAEs, tokenizers and normalization; see frozen_assets.json and provenance',
                    tensors={k: dict(v, sha256=hashes[k]) for k, v in specs.items()}, files=files,
                    verification=dict(exact_bf16_master_comparison=True, compared_parameters=compared,
                                      gpu_inference=False, policy_episodes=0, expert_attempts=0), size_plan=plan)
    write_json(pending / 'manifest.json', manifest)
    write_json(pending / 'COMPLETE.json', dict(manifest_sha256=digest(pending / 'manifest.json')))
    TornCheckpoint(pending, expected_run_id=a.expected_run_id, expected_step=a.step)
    require(not a.out.exists(), 'Output appeared during export')
    os.rename(pending, a.out)
    fd = os.open(a.out.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    print(json.dumps(dict(status='PASS_EXACT_BF16_VLM_EXPORT_NOT_POLICY_EVALUATION', path=str(a.out),
                          weights=files['model.safetensors'], compared_parameters=compared), indent=2), flush=True)


if __name__ == '__main__':
    main()
