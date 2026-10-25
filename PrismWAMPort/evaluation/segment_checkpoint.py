"""V3 trained VLM + segment bridge export and logical frozen-base merge.

Consumes the published model-only shard transport, not arbitrary torch pickles.
At most one output tensor and one input shard are resident during conversion.
Forward storage is BF16 except the forty FP32 gates; masters storage is optional.
Neither export contains Adam/RNG or constitutes an exact training resume.
"""
import argparse
from collections import OrderedDict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import sys

import torch
from safetensors import safe_open

from full_checkpoint import (check_space, chunks, digest, read_json, relative_file, require,
    tensor_spec, verify_tensor_stream, write_json, write_weights)
from checkpoint_tearer import active_inventory
from convex_checkpoint import BASE_HASH, frozen_base, shapes as convex_shapes

FORMAT = 'lingbot_prism_segment_inference_v1'
SCHEMA = 'port_v3_split_resume_v1'
TRAINING_COMMIT = '6ded3eb1d34eadcf41d822ebccbda815c0639e25'
ARCHITECTURE = 'f93bb658ceb4e342f510e113f382779f0e29918c'
FROZEN_HASH = '6bff6f3960df918c33b2b3980bca9a5c8b5d15436d49bc7a70c807d06958d68a'
PARENT_MANIFEST = 'd85d13a059106de1d342d708230cfd9983a2ffaec868240bc291e5ca7a8b3a63'
INITIALIZER_HASH = '94855d6d285bda9aa740f706cd5e56428e9a7d245f0aca996b0000fe939efe1c'
SOURCE_HASHES = {
    'adapter.py': '364751b29e3c65350ca42de9137ddd9a2e86e77d6b94d3555ffb560bfe02e2f0',
    's1_port.py': 'a49fa35b5e2840dbaa271129ae06628d4760cc0784a926ec7f9045ba70c8fce7',
    'prefix.py': 'e7f896a0114ca4377706d24db273b9e785ac8b28eb5d5bab7768ab45b5a3d257',
}


def adapter_shapes():
    return dict(convex_shapes(), **{'residual.scale': (4, 1280), 'residual.shift': (4, 1280),
        'residual.down': (4, 1280, 8), 'residual.up': (4, 8, 1280)})


def inventory(prefix_manifest):
    result = dict(active_inventory(prefix_manifest), **{k: list(v) for k, v in adapter_shapes().items()})
    require(len(result) == 767 and sum(math.prod(s) for s in result.values()) == 4_470_027_048,
            'Unsupported VLM/bridge architecture')
    return result


def output_dtype(name, precision):
    require(precision in ('forward', 'masters'), 'Unknown storage precision')
    return torch.float32 if precision == 'masters' or name.endswith('.gate') else torch.bfloat16


def validate_index(index, expected):
    """Validate coverage and bijection before allocating or loading any shard."""
    require(set(index) == {'tensors', 'files'} and set(index['tensors']) == set(expected), 'Wrong model inventory')
    seen = {}
    for name, item in index['tensors'].items():
        require(item['shape'] == list(expected[name]) and item['dtype'] == 'torch.float32', 'Wrong master shape/dtype: ' + name)
        offset = 0
        for part in item['pieces']:
            file, key = part['file'], part['key']
            require(Path(file).name == file and file.startswith('model_') and file.endswith('.pt'), 'Unsafe model shard')
            require(type(part['start']) is int and type(part['end']) is int and
                    part['start'] == offset < part['end'] <= math.prod(item['shape']), 'Missing/overlapping tensor piece')
            require((file, key) not in seen, 'Tensor pieces alias the same stored weight')
            seen[file, key] = True
            offset = part['end']
        require(offset == math.prod(item['shape']), 'Incomplete tensor')
    listed = [(f, k) for f, keys in index['files'].items() for k in keys]
    require(len(listed) == len(set(listed)) and set(listed) == set(seen), 'Shard key inventory mismatch')


def tensors_from_shards(root, index, names, precision):
    cached_file, payload = None, None
    for name in names:
        item = index['tensors'][name]
        output = torch.empty(item['shape'], dtype=output_dtype(name, precision))
        flat = output.reshape(-1)
        for part in item['pieces']:
            if cached_file != part['file']:
                payload = None
                cached_file = part['file']
                payload = torch.load(relative_file(root, cached_file), map_location='cpu', weights_only=True, mmap=True)
                require(set(payload) == set(index['files'][cached_file]), 'Unexpected shard contents')
            value = payload[part['key']]
            require(value.dtype == torch.float32 and value.shape == (part['end'] - part['start'],)
                    and bool(torch.isfinite(value).all()), 'Nonfinite/invalid master piece')
            # This is the training master->forward conversion, independently per
            # element. No FP32 concatenation, quantization or delta reconstruction.
            flat[part['start']:part['end']].copy_(value)
        yield name, output


def check_inference(saved, config, step, port_path=None):
    path = Path(port_path) if port_path else Path(__file__).resolve().parents[1] / 's1_port.py'
    require(digest(path) == SOURCE_HASHES['s1_port.py'], 'Changed schedule implementation')
    spec = importlib.util.spec_from_file_location('_segment_schedule_contract', path)
    contract = importlib.util.module_from_spec(spec); spec.loader.exec_module(contract)
    require(config['topology'] == 'segment_residual_v3' and config['prefix_trainable'] is True
            and config['segment_rank'] == 8, 'Wrong v3 topology/segment/prefix contract')
    require(type(step) is int and step >= 0 and config['total_updates'] > 0, 'Invalid update')
    expected = dict(topology=config['topology'], schedule_update=step,
        gain=contract.scheduled_gain(step, config.get('gate_start_updates', 0), config.get('gate_ramp_updates', 1),
                                     config['gate_target'], initial=config.get('gate_initial', 0.)),
        gate_offset=config['gate_offset'], gain_semantics='checkpoint_boundary_next_update', segment_rank=config['segment_rank'],
        anchor_action_scale=contract.anchor_action_scale(min(step, config['total_updates'] - 1),
            config['anchor_hold_updates'], config['total_updates'], config['anchor_action'], config['anchor_action_final']))
    require(saved == expected, 'Saved gain/segment/anchor schedule differs')
    require(math.isfinite(saved['gain']) and 0 <= saved['gain'] <= 1 and
            math.isfinite(saved['gate_offset']) and saved['gate_offset'] >= 0, 'Invalid gain state')


def check_lineage(base, dependency):
    p = base['provenance']; old = read_json(dependency.root / 'provenance/base.json')['provenance']
    policy, init = p['run_policy'], p['init_from']
    require(base['format'] == SCHEMA and policy['architecture_commit'] == ARCHITECTURE and policy['purpose'] == 'formal',
            'Wrong training architecture/purpose')
    require(p['frozen_loaded_weights_sha256'] == FROZEN_HASH and
            init['sha256'] == INITIALIZER_HASH and init['source']['checkpoint_manifest_sha256'] == PARENT_MANIFEST and
            init['source']['run_id'] == '3ce2917da08e4796a0cea9ba693bdb2e' and init['source']['step'] == 405,
            'Wrong frozen assets or v2-final initialization')
    require(set(init['regrafted']) == set(convex_shapes()) and
            set(init['fresh']) == {'residual.scale', 'residual.shift', 'residual.down', 'residual.up'}, 'Wrong regraft mapping')
    for key in ('star_stats',):
        require(p[key] == old[key], 'Frozen action statistics differ')
    for key in ('data_manifest', 'prefix_manifest'):
        require(p[key]['sha256'] == old[key]['sha256'], 'Changed frozen architecture/calibration')
    for name in ('prefix_patch.py', 's1_wan_patch.py', 's1_vae_layout.py'):
        require(p['source'][name] == old['source'][name], 'Changed frozen runtime arithmetic')
    require(policy['calibration_receipt_sha256'] == digest(dependency.root / 'provenance/calibration_receipt.json'),
            'Changed calibration receipt')
    require(all(p['source'][n] == h for n, h in SOURCE_HASHES.items()), 'Unsupported v3 runtime source')


def check_execution(record, base, source, step):
    """Retain execution-only transition provenance without opening audit paths."""
    if record is None: return
    plan = record['plan']
    require(record['runtime_sha256'] == source['files']['runtime.pt']['sha256'], 'Execution runtime binding differs')
    require(plan['format'] == 's1_execution_transition_v1' and plan['purpose'] == 'formal' and
            plan['run_id'] == base['run_id'] and plan['base_sha256'] == source['base_sha256'] and
            0 <= plan['start_step'] <= step and 1 <= plan['microbatch'] <= 32, 'Wrong execution transition')
    candidate = plan['candidate_source_sha256']; original = base['provenance']['run_policy']['source_sha256']
    require(set(original) <= set(candidate) and
            set(plan['changed_files']) == {n for n, h in candidate.items() if original.get(n) != h},
            'Execution source inventory differs')
    allowed = {'s1_batched.py', 's1_elastic.py', 's1_logic.py', 's1_optim.py',
               's1_elastic_train.py', 's1_supervisor.py', 's1_execution.py'}
    require(all(n in allowed or n.startswith(('test_', 'benchmark_v3_')) for n in plan['changed_files']),
            'Execution transition changes inference architecture')
    require(all(candidate[n] == h for n, h in SOURCE_HASHES.items()), 'Execution changed V3 inference source')
    for key in ('plan_sha256', 'parent_manifest_sha256', 'acceptance_sha256'):
        value = plan[key]
        require(isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value),
                'Missing execution provenance digest')


def install_runtime(code, dependency):
    for name in ('s1_port', 'prefix', 'adapter'):
        path = Path(code) / (name + '.py')
        require(digest(path) == SOURCE_HASHES[name + '.py'], 'Unrecognized runtime code')
        old = sys.modules.get(name)
        if old is not None:
            previous = Path(old.__file__).resolve()
            require(previous.is_relative_to(dependency.root) or digest(previous) == SOURCE_HASHES[name + '.py'],
                    'Foreign runtime module: ' + name)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)


def derive_layout(dependency, code):
    from full_policy import bootstrap, prefix_blueprint
    bootstrap(dependency)
    install_runtime(code, dependency)
    reference = prefix_blueprint(dependency, dependency.root / 'assets/formal-10500-utils', 'cpu')
    from prefix import prefix_segment_layout
    layout = prefix_segment_layout(reference)
    del reference
    return json.loads(json.dumps(layout))


def original_prefix_digest(dependency):
    h = hashlib.sha256()
    # Read sequential chunks from known tensor offsets rather than faulting the
    # entire original VLM into the persistent full-base mmap's resident set.
    with (dependency.root / 'model.safetensors').open('rb') as raw:
        size = struct.unpack('<Q', raw.read(8))[0]; header = json.loads(raw.read(size))
        for name in sorted(active_inventory(read_json(dependency.root / 'provenance/prefix_manifest.json'))):
            require(header[name]['dtype'] == 'BF16', 'Original prefix dtype differs')
            h.update(name.removeprefix('prefix.').encode())
            start, end = header[name]['data_offsets']; raw.seek(8 + size + start)
            left = end - start
            while left:
                block = raw.read(min(left, 8 * 1024**2)); require(block, 'Truncated original prefix')
                h.update(block); left -= len(block)
    return h.hexdigest()


def verify_cast_reload(path, tensors):
    """Independent exact comparison without retaining a multi-GB mmap RSS."""
    with Path(path).open('rb') as raw:
        size = struct.unpack('<Q', raw.read(8))[0]; header = json.loads(raw.read(size))
        seen = set()
        for name, value in tensors:
            require(name in header and name not in seen, 'Reload inventory differs')
            seen.add(name)
            start, end = header[name]['data_offsets']; raw.seek(8 + size + start)
            require(end - start == value.numel() * value.element_size(), 'Reload byte count differs')
            for block in chunks(value):
                require(raw.read(len(block)) == block, 'Reload cast equivalence failed: ' + name)
        require(seen == set(header) - {'__metadata__'}, 'Reload omitted tensors')


def export(shared_base, package, out, base_root, source_root, run_id, step, precision='forward'):
    from s1_v3_transport import verify
    manifest, source = verify(shared_base, package)
    package, shared_base, out = Path(package), Path(shared_base), Path(out)
    require((manifest['run_id'], manifest['step']) == (run_id, step), 'Wrong requested run/step')
    base = read_json(shared_base / 'base.json')
    runtime = torch.load(package / 'runtime.pt', map_location='cpu', weights_only=True)
    config = base['provenance']['config']; meta = runtime['optim_metadata']
    require(runtime['format'] == SCHEMA and meta['config'] == config and meta['update'] == step and
            meta['microstep'] == 0 and runtime['sampler']['cursor'] == step * 1024 and
            runtime['augmentation'] == 'per-global-ordinal-v1' and not meta.get('unused'), 'Incomplete update/runtime mismatch')
    check_inference(runtime['inference'], config, step)
    execution = None if meta.get('execution_plan') is None else dict(
        plan=meta['execution_plan'], runtime_sha256=source['files']['runtime.pt']['sha256'])
    check_execution(execution, base, source, step)
    dependency = frozen_base(base_root)
    check_lineage(base, dependency)
    require(original_prefix_digest(dependency) == base['provenance']['initial_prefix_weights_sha256'],
            'Original prefix initialization digest differs')
    prefix_manifest = read_json(dependency.root / 'provenance/prefix_manifest.json')
    expected = inventory(prefix_manifest)
    index = read_json(package / 'state_index.json')
    require(index['format'] == SCHEMA, 'Wrong shard index schema')
    validate_index(index['model'], expected)
    require(len(runtime['parameter_names']) == len(expected) and set(runtime['parameter_names']) == set(expected),
            'Incomplete runtime model names')
    layout = derive_layout(dependency, source_root)
    require(len(layout[1]) + 2 == 4, 'Unsupported residual segment count')
    names = sorted(expected)
    specs = OrderedDict((n, dict(shape=list(expected[n]), dtype='F32' if output_dtype(n, precision) == torch.float32 else 'BF16',
                                bytes=math.prod(expected[n]) * (4 if output_dtype(n, precision) == torch.float32 else 2))) for n in names)
    require(not out.exists(), 'Output exists; never overwrite')
    out.parent.mkdir(parents=True, exist_ok=True)
    plan = check_space(out.parent, sum(v['bytes'] for v in specs.values()), 2_000_000)
    print(json.dumps(dict(stage='MATERIALIZING', precision=precision, size_plan=plan, segment_layout=layout)), flush=True)
    out.mkdir(); (out / 'code').mkdir(); (out / 'provenance').mkdir()
    for name in SOURCE_HASHES:
        shutil.copyfile(Path(source_root) / name, out / 'code' / name)
    assets = {'base.json': shared_base / 'base.json',
              'checkpoint_manifest.json': package / 'source_checkpoint_manifest.json',
              'checkpoint_COMPLETE.json': package / 'source_checkpoint_COMPLETE.json',
              'inference_manifest.json': package / 'inference_manifest.json',
              'INFERENCE_COMPLETE.json': package / 'INFERENCE_COMPLETE.json',
              'state_index.json': package / 'state_index.json'}
    for name, path in assets.items(): shutil.copyfile(path, out / 'provenance' / name)
    hashes = write_weights(out / 'model.safetensors', specs,
                          tensors_from_shards(package, index['model'], names, precision), format=FORMAT)
    # Independent reload checks every element against the source shard masters.
    verify_cast_reload(out / 'model.safetensors', tensors_from_shards(package, index['model'], names, precision))
    m = dict(format=FORMAT, source_schema=SCHEMA, run_id=run_id, step=step,
        training_commit=TRAINING_COMMIT, architecture_commit=ARCHITECTURE,
        storage_precision=precision, forward_precision='BF16_except_40_FP32_gates',
        inference=runtime['inference'], config=config, segment_layout=layout,
        frozen_base_manifest_sha256=BASE_HASH, source_checkpoint_manifest_sha256=digest(assets['checkpoint_manifest.json']),
        optimizer_included=False, rng_included=False, exact_training_resume=False, standalone=False,
        exact_source_cast_verified=True, size_plan=plan,
        tensors={n: dict(specs[n], sha256=hashes[n]) for n in names},
        files={str(p.relative_to(out)): dict(bytes=p.stat().st_size, sha256=digest(p)) for p in out.rglob('*') if p.is_file()})
    if execution is not None:
        m['execution_provenance'] = execution
        m['training_commit_semantics'] = 'immutable_run_origin; later execution source hashes in execution_provenance'
    write_json(out / 'manifest.json', m)
    write_json(out / 'COMPLETE.json', dict(manifest_sha256=digest(out / 'manifest.json')))
    SegmentCheckpoint(out, expected_run_id=run_id, expected_step=step, base=dependency)
    return dict(status='PASS_ALL_767_EXACT_SOURCE_CAST_AND_RELOAD', run_id=run_id, step=step,
        weights_bytes=(out / 'model.safetensors').stat().st_size, tensor_bytes=plan['tensor_bytes'],
        manifest_sha256=digest(out / 'manifest.json'), saved_inference=runtime['inference'],
        segment_layout=layout, gpu_forward_verified=False)


def validate_provenance(root, m, dependency):
    """Shared compact/standalone lineage validation, independent of weight storage."""
    source = read_json(root / 'provenance/checkpoint_manifest.json')
    original = read_json(root / 'provenance/base.json')
    require(digest(root / 'provenance/checkpoint_manifest.json') == m['source_checkpoint_manifest_sha256'] ==
            read_json(root / 'provenance/checkpoint_COMPLETE.json')['manifest_sha256'] and
            digest(root / 'provenance/base.json') == source['base_sha256'] and
            original['run_id'] == source['run_id'] == m['run_id'] and source['step'] == m['step'] and
            source['format'] == original['format'] == SCHEMA, 'Original checkpoint binding differs')
    require(m['config'] == original['provenance']['config'], 'Original configuration changed')
    check_execution(m.get('execution_provenance'), original, source, m['step'])
    check_inference(m['inference'], m['config'], m['step'], root / 'code/s1_port.py')
    transport = read_json(root / 'provenance/inference_manifest.json')
    require(digest(root / 'provenance/inference_manifest.json') ==
            read_json(root / 'provenance/INFERENCE_COMPLETE.json')['manifest_sha256'] and
            (transport['run_id'], transport['step'], transport['base_sha256']) ==
            (m['run_id'], m['step'], source['base_sha256']), 'Transport binding differs')
    require(digest(root / 'provenance/state_index.json') == source['files']['state_index.json']['sha256'], 'Original index differs')
    require(digest(dependency.root / 'manifest.json') == BASE_HASH, 'Wrong frozen dependency')
    check_lineage(original, dependency)
    expected = inventory(read_json(dependency.root / 'provenance/prefix_manifest.json'))
    validate_index(read_json(root / 'provenance/state_index.json')['model'], expected)
    require(set(m['tensors']) == set(expected), 'Missing trained VLM or bridge tensors')
    return expected


def compact_metadata(root, expected_run_id, expected_step, *, embedded=False, verify_weights=True):
    require(not Path(root).is_symlink(), 'Symlink inference root')
    root = Path(root).absolute()
    m = read_json(relative_file(root, 'manifest.json')); marker = read_json(relative_file(root, 'COMPLETE.json'))
    require(marker['manifest_sha256'] == digest(root / 'manifest.json') and m['format'] == FORMAT and
            m['source_schema'] == SCHEMA and (m['run_id'], m['step']) == (expected_run_id, expected_step), 'Wrong/partial inference identity')
    require(m['training_commit'] == TRAINING_COMMIT and m['architecture_commit'] == ARCHITECTURE and
            m['frozen_base_manifest_sha256'] == BASE_HASH and not any(m[k] for k in
            ('optimizer_included', 'rng_included', 'exact_training_resume', 'standalone')), 'Wrong inference contract')
    expected_files = {'model.safetensors', *('code/' + n for n in SOURCE_HASHES),
        *('provenance/' + n for n in ('base.json', 'checkpoint_manifest.json', 'checkpoint_COMPLETE.json',
            'inference_manifest.json', 'INFERENCE_COMPLETE.json', 'state_index.json'))}
    require(set(m['files']) == expected_files and
            {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} == (expected_files if not embedded else expected_files - {'model.safetensors'}) | {'manifest.json', 'COMPLETE.json'},
            'Unexpected/missing package files')
    present = expected_files if not embedded else expected_files - {'model.safetensors'}
    for name, item in m['files'].items():
        if name not in present or (name == 'model.safetensors' and not verify_weights): continue
        p = relative_file(root, name)
        require(p.stat().st_size == item['bytes'] and digest(p) == item['sha256'], 'Corrupt package file: ' + name)
    for name, h in SOURCE_HASHES.items(): require(m['files']['code/' + name]['sha256'] == h, 'Foreign executable source')
    return m


class SegmentCheckpoint:
    def __init__(self, root, *, expected_run_id, expected_step, frozen_base_root=None, base=None):
        self.pack_root = root = Path(root).absolute()
        m = compact_metadata(root, expected_run_id, expected_step)
        self.base = base if base is not None else frozen_base(frozen_base_root)
        expected = validate_provenance(root, m, self.base)
        self.path = root / 'model.safetensors'
        with self.path.open('rb') as raw, safe_open(self.path, framework='pt', device='cpu') as reader:
            size = struct.unpack('<Q', raw.read(8))[0]; header = json.loads(raw.read(size))
            require(reader.metadata() == {'format': FORMAT} and set(reader.keys()) == set(expected), 'Wrong weight format/keys')
            for name, item in m['tensors'].items():
                value = reader.get_tensor(name)
                require(list(value.shape) == list(expected[name]) and value.dtype == output_dtype(name, m['storage_precision']) and
                        tensor_spec(value) == {k: item[k] for k in ('shape', 'dtype', 'bytes')}, 'Wrong tensor shape/dtype')
                require(verify_tensor_stream(raw, 8 + size + header[name]['data_offsets'][0], item['bytes'], value.dtype) == item['sha256'],
                        'Corrupt/nonfinite inference tensor')
        self._reader = safe_open(self.path, framework='pt', device='cpu')
        self.root, self.manifest, self.segment_manifest = self.base.root, m, m

    def names(self, *a, **kw): return self.base.names(*a, **kw)
    def state(self, *a, **kw): return self.base.state(*a, **kw)
    def tensor(self, name):
        if name in self.manifest['tensors']:
            return self._reader.get_tensor(name).to(output_dtype(name, 'forward'))
        return self.base.tensor(name)


def load_bridge(bundle, model, prefix):
    from adapter import DepthAdapter
    from s1_port import normalized_layout
    saved = bundle.manifest['inference']
    require(prefix.segment_layout == normalized_layout(bundle.manifest['segment_layout']), 'Live prefix segment layout differs')
    adapter = DepthAdapter(model, topology='segment_residual_v3', gate_offset=saved['gate_offset'],
        segment_rank=saved['segment_rank'], segment_layout=prefix.segment_layout, prefix_trainable=True)
    live = {k: p for k, p in adapter.named_parameters() if p.requires_grad}
    require(set(live) == set(adapter_shapes()), 'Wrong v3 bridge inventory')
    with torch.no_grad():
        for name, target in live.items():
            value = bundle.tensor(name)
            require(target.dtype == value.dtype and target.shape == value.shape, 'Live v3 dtype/shape differs')
            target.copy_(value)
            require(torch.equal(target.cpu(), value), 'Live v3 tensor reconstruction differs')
    adapter.set_gain(saved['gain'])
    require(all(l.gain == saved['gain'] and l.gate_offset == saved['gate_offset'] for l in adapter.layers), 'Per-layer gain differs')
    # Recreate the training frozen_digest without re-enabling gradients. Training
    # excludes the 721 active VLM parameters and bridge parameters, deduplicates
    # shared objects, then hashes model followed by prefix in registration order.
    active_prefix = {n.removeprefix('prefix.') for n in bundle.segment_manifest['tensors'] if n.startswith('prefix.')}
    exclude = {id(p) for p in live.values()} | {id(p) for n, p in prefix.named_parameters() if n in active_prefix}
    h, seen = hashlib.sha256(), set()
    for module in (model, prefix):
        for name, value in module.named_parameters():
            if id(value) in exclude or id(value) in seen: continue
            seen.add(id(value)); h.update(name.encode())
            for piece in value.detach().reshape(-1).split(4 * 1024 * 1024):
                h.update(piece.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    require(h.hexdigest() == FROZEN_HASH, 'Actual loaded frozen tensor digest differs from v3 training')
    return adapter.eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('shared-base', 'package', 'frozen-base', 'out'): p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--expected-run-id', required=True); p.add_argument('--expected-step', type=int, required=True)
    p.add_argument('--precision', choices=('forward', 'masters'), default='forward')
    p.add_argument('--identity-out', type=Path, help='New sensitivity identity JSON outside the package')
    a = p.parse_args(); sys.path.insert(0, str(Path(__file__).resolve().parents[1])); torch.set_num_threads(2)
    if a.identity_out:
        require(not a.identity_out.exists() and not a.identity_out.resolve().is_relative_to(a.out.resolve()),
                'Identity output must be new and outside the package')
    result = export(a.shared_base, a.package, a.out, a.frozen_base, a.source_root,
                    a.expected_run_id, a.expected_step, a.precision)
    if a.identity_out:
        m = read_json(a.out / 'manifest.json')
        write_json(a.identity_out, dict(run_id=a.expected_run_id, step=a.expected_step, topology='segment_residual_v3',
            checkpoint_manifest_sha256=result['manifest_sha256'], checkpoint_weights_sha256=m['files']['model.safetensors']['sha256'],
            frozen_base_manifest_sha256=BASE_HASH))
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
