"""Strict v2 inference overlay: saved forward state plus one immutable frozen base.

No optimizer/RNG deserialization is needed when loading this inference package.
Export accepts only completed split resume checkpoints; it validates their full
inventory before safely reading the three small state files. Never quantizes,
adds deltas, substitutes the terminal gain, or migrates a legacy bridge.
"""
import argparse
import importlib.util
import math
from pathlib import Path
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open

from full_checkpoint import (FullCheckpoint, digest, read_json, relative_file,
                             require, tensor_digest, tensor_spec, write_json)

FORMAT = 'lingbot_prism_convex_inference_v1'
RESUME_FORMAT = 'port_v2_split_resume_v1'
TRAINING_COMMIT = '499eda35cc059c37112e97ae9b44844d5254fa6d'
SOURCE_HASHES = {
    'adapter.py': 'daade5db1e109c9d7fdb569807cdfee6cb77a82be5fa63eecf09b47b720eda21',
    's1_port.py': '3ce533cfee4d0410ac3a937a4d605b4ef88e6f77f25c32b2d63cf21badffce62',
}
BASE_HASH = 'e7341433e5803024862260a52f072d3ab6af6b0e142bb712ac1bbc9f118b2ea3'
BASE_RUN = 'e75461d2d31c40319099263b3a7d6586'
TENSOR_BYTES = 6_556_320


def shapes():
    return {'projection.weight': (1280, 2560), 'projection.bias': (1280,),
            **{f'layers.{i}.gate': () for i in range(40)}}


def validate_inference(inference, config, step):
    require(type(step) is int and step >= 0, 'Invalid update')
    require(config['topology'] == 'convex_replace_v2', 'Wrong topology')
    start, ramp, target = (config.get('gate_start_updates', 0),
                           config['gate_ramp_updates'], config['gate_target'])
    require(type(start) is int and start >= 0 and type(ramp) is int and ramp > 0,
            'Invalid gain schedule')
    require(math.isfinite(target) and 0 <= target <= 1 and
            math.isfinite(config['gate_offset']) and config['gate_offset'] >= 0,
            'Invalid gain bounds')
    gain = 0. if step < start else float(target) * min(1., (step - start) / ramp)
    expected = dict(topology='convex_replace_v2', schedule_update=step, gain=gain,
                    gate_offset=config['gate_offset'],
                    gain_semantics='checkpoint_boundary_next_update')
    require(inference == expected, 'Saved gain/offset/schedule differs; never substitute terminal gain')


def checked_state(state, *, masters=False):
    require(set(state) == set(shapes()), 'Missing/extra v2 tensor; legacy LoRA is forbidden')
    for name, shape in shapes().items():
        value = state[name]
        dtype = torch.float32 if masters or name.endswith('.gate') else torch.bfloat16
        require(isinstance(value, torch.Tensor) and tuple(value.shape) == shape and
                value.dtype == dtype and value.device.type == 'cpu' and
                bool(torch.isfinite(value).all()), 'Invalid tensor: ' + name)
    return state


def forward_state(masters):
    checked_state(masters, masters=True)
    return checked_state({k: v.to(torch.float32 if k.endswith('.gate') else torch.bfloat16).contiguous()
                          for k, v in masters.items()})


def verify_resume(path, run_id, step):
    require(not Path(path).is_symlink(), 'Symlink checkpoint root')
    path = Path(path).resolve()
    m = read_json(relative_file(path, 'manifest.json'))
    owner = read_json(relative_file(path, 'owner.json'))
    marker = read_json(relative_file(path, 'COMPLETE.json'))
    base = read_json(relative_file(path.parent, 'base.json'))
    run_owner = read_json(relative_file(path.parent, 'owner.json'))
    require(m['format'] == RESUME_FORMAT and m['run_id'] == run_id and m['step'] == step,
            'Wrong checkpoint schema/run/step')
    require(type(m['world']) is int and 1 <= m['world'] <= 8, 'Invalid world size')
    require(all(owner[k] == m[k] for k in ('format', 'run_id', 'step', 'world')) and
            base['format'] == run_owner['format'] == RESUME_FORMAT and
            base['run_id'] == run_owner['run_id'] == run_id, 'Owner/base identity mismatch')
    require(marker['manifest_sha256'] == digest(path / 'manifest.json') and
            m['base_sha256'] == digest(path.parent / 'base.json'), 'Incomplete checkpoint or changed base')
    expected = {'adapter.pt', 'optimizer.pt', 'runtime.pt',
                *(f'rng_{i}.pt' for i in range(m['world']))}
    require(set(m['files']) == expected and
            {p.name for p in path.iterdir()} == expected | {'owner.json', 'manifest.json', 'COMPLETE.json'},
            'Partial/foreign checkpoint inventory')
    for name, info in m['files'].items():
        file = relative_file(path, name)
        require(file.stat().st_size == info['bytes'] and digest(file) == info['sha256'],
                'Checkpoint payload checksum mismatch: ' + name)
    return m, base, marker


def read_resume(path, run_id, step):
    require(not Path(path).is_symlink(), 'Symlink checkpoint root')
    path = Path(path).resolve()
    manifest, base, marker = verify_resume(path, run_id, step)
    adapter, runtime, optimizer = [torch.load(path / name, map_location='cpu', weights_only=True)
                                   for name in ('adapter.pt', 'runtime.pt', 'optimizer.pt')]
    require(adapter['format'] == 'port_v2_adapter_fp32_v1' and runtime['format'] == RESUME_FORMAT and
            optimizer['format'] == 'port_v2_adam_v1', 'Split payload schema mismatch')
    metadata = runtime['optim_metadata']
    config = metadata['config']
    require(metadata['update'] == step and metadata['microstep'] == 0 and
            runtime['sampler']['cursor'] == step * 1024 and
            runtime['augmentation'] == 'per-global-ordinal-v1', 'Not a complete global update')
    require(config == base['provenance']['config'], 'Runtime/base configuration differs')
    require(adapter['inference'] == runtime['inference'], 'Split saved inference differs')
    validate_inference(adapter['inference'], config, step)
    checked_state(adapter['master'], masters=True)
    require(optimizer['parameter_names'] == list(adapter['master']), 'Adam name mapping differs')
    # Reuse the training contract, including complete Adam state/step validation.
    from s1_split import validate_state
    validate_state(dict(optim=dict(metadata, master=adapter['master'], optimizer=optimizer['optimizer']),
                        sampler=runtime['sampler'], augmentation=runtime['augmentation'],
                        inference=adapter['inference']), step)
    require(read_json(path / 'COMPLETE.json') == marker and digest(path / 'manifest.json') == marker['manifest_sha256'],
            'Source checkpoint changed while reading')
    return forward_state(adapter['master']), adapter['inference'], config, manifest, base


def frozen_base(root):
    require(root is not None and not Path(root).is_symlink(), 'Explicit nonsymlink frozen base required')
    root = Path(root).resolve()
    require(digest(relative_file(root, 'manifest.json')) == BASE_HASH,
            'Unsupported frozen base; do not use full-VLM600 or an old-run bridge as v2')
    return FullCheckpoint(root, expected_run_id=BASE_RUN, expected_step=500)


def bind_base(base, provenance):
    old = read_json(base.root / 'provenance/base.json')['provenance']
    for key in ('frozen_loaded_weights_sha256', 'star_stats'):
        require(old[key] == provenance[key], 'Frozen provenance mismatch: ' + key)
    require(old['prefix_manifest']['sha256'] == provenance['prefix_manifest_sha256'], 'Wrong original prefix10500')
    require(old['data_manifest']['sha256'] == provenance['data_manifest_sha256'], 'Calibration dataset differs')
    for name in ('prefix.py', 'prefix_patch.py', 's1_vae_layout.py', 's1_wan_patch.py'):
        require(old['source'][name] == provenance['source'][name], 'Frozen runtime arithmetic differs: ' + name)


def export(checkpoint, out, source_root, base_root, run_id, step):
    state, inference, config, source, base = read_resume(checkpoint, run_id, step)
    provenance = base['provenance']
    init = provenance['init_from']
    require(init['source']['run_id'] == BASE_RUN and init['source']['step'] == 500 and
            init['source']['state_sha256'] == '797ce6f7c19a713cdced2364026c0d57eef0549d6f7773b21150086957a5280d' and
            init['sha256'] == '44ff29e1ef4c6858ef4447cd768b0f9eb0d225e7cd0a73073df4bae59afa117e' and
            init['regrafted'] == ['projection.bias', 'projection.weight'], 'Wrong projection initialization lineage')
    for name, expected in SOURCE_HASHES.items():
        require(provenance['source'][name] == expected and digest(Path(source_root) / name) == expected,
                'Unrecognized training implementation: ' + name)
    lineage = {k: provenance[k] for k in ('frozen_loaded_weights_sha256', 'star_stats', 'source')}
    lineage.update(prefix_manifest_sha256=provenance['prefix_manifest']['sha256'],
                   data_manifest_sha256=provenance['data_manifest']['sha256'],
                   initialization={k: init[k] for k in ('sha256', 'source', 'regrafted', 'parameters')},
                   architecture_commit=provenance['run_policy']['architecture_commit'])
    dependency = frozen_base(base_root)
    bind_base(dependency, lineage)
    require(digest(dependency.root / 'provenance/calibration_receipt.json') ==
            provenance['run_policy']['calibration_receipt_sha256'], 'Training calibration receipt differs')
    out = Path(out).absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists(), 'Output exists; never overwrite')
    needed = TENSOR_BYTES + 1_000_000
    require(shutil.disk_usage(out.parent).free >= needed, 'Insufficient disk for compact inference pack')
    print(f'Estimated tensor bytes={TENSOR_BYTES}; required free disk={needed}', flush=True)
    out.mkdir()
    (out / 'code').mkdir()
    (out / 'provenance').mkdir()
    shutil.copyfile(Path(checkpoint).parent / 'base.json', out / 'provenance/base.json')
    for name in ('manifest.json', 'COMPLETE.json'):
        shutil.copyfile(Path(checkpoint) / name, out / 'provenance' / ('checkpoint_' + name))
    for name in SOURCE_HASHES:
        shutil.copyfile(Path(source_root) / name, out / 'code' / name)
    save_file(state, str(out / 'model.safetensors'), metadata={'format': FORMAT})
    manifest = dict(format=FORMAT, source_schema=RESUME_FORMAT, run_id=run_id, step=step,
        training_commit=TRAINING_COMMIT, inference=inference, config=config, provenance=lineage,
        frozen_base_manifest_sha256=BASE_HASH, source_checkpoint_manifest_sha256=digest(Path(checkpoint) / 'manifest.json'),
        source_base_sha256=source['base_sha256'], source_payloads=source['files'],
        calibration_receipt_sha256=digest(dependency.root / 'provenance/calibration_receipt.json'),
        initialization='projection_only_from_adapter500; original_prefix10500_frozen; no_legacy_KV_LoRA',
        optimizer_included=False, rng_included=False,
        tensors={k: dict(tensor_spec(v), sha256=tensor_digest(v)) for k, v in state.items()},
        files={str(p.relative_to(out)): dict(bytes=p.stat().st_size, sha256=digest(p))
               for p in out.rglob('*') if p.is_file()})
    write_json(out / 'manifest.json', manifest)
    write_json(out / 'COMPLETE.json', dict(manifest_sha256=digest(out / 'manifest.json')))
    verified = ConvexCheckpoint(out, expected_run_id=run_id, expected_step=step, base=dependency)
    require(all(torch.equal(state[k], verified.adapter_state[k]) for k in state), 'Export reload changed forward tensors')
    return dict(status='PASS_EXACT_CPU_FORWARD_STATE_RECONSTRUCTION', run_id=run_id, step=step,
                saved_gain=inference['gain'], tensor_bytes=TENSOR_BYTES,
                weights_bytes=(out / 'model.safetensors').stat().st_size,
                manifest_sha256=digest(out / 'manifest.json'), gpu_forward_verified=False)


class ConvexCheckpoint:
    def __init__(self, root, *, expected_run_id, expected_step, frozen_base_root=None, base=None):
        require(not Path(root).is_symlink(), 'Symlink inference root')
        self.pack_root = Path(root).resolve()
        m = read_json(relative_file(self.pack_root, 'manifest.json'))
        marker = read_json(relative_file(self.pack_root, 'COMPLETE.json'))
        require(marker['manifest_sha256'] == digest(self.pack_root / 'manifest.json'), 'Incomplete inference pack')
        require(m['format'] == FORMAT and m['source_schema'] == RESUME_FORMAT and
                m['run_id'] == expected_run_id and m['step'] == expected_step and
                m['training_commit'] == TRAINING_COMMIT and m['frozen_base_manifest_sha256'] == BASE_HASH,
                'Wrong inference identity/architecture/base')
        require(not m['optimizer_included'] and not m['rng_included'], 'Not an inference-only pack')
        validate_inference(m['inference'], m['config'], expected_step)
        expected_files = {'model.safetensors', 'code/adapter.py', 'code/s1_port.py',
                          'provenance/base.json', 'provenance/checkpoint_manifest.json',
                          'provenance/checkpoint_COMPLETE.json'}
        require(set(m['files']) == expected_files and
                {str(p.relative_to(self.pack_root)) for p in self.pack_root.rglob('*') if p.is_file()} ==
                expected_files | {'manifest.json', 'COMPLETE.json'}, 'Unexpected inference files')
        for name, item in m['files'].items():
            file = relative_file(self.pack_root, name)
            require(file.stat().st_size == item['bytes'] and digest(file) == item['sha256'], 'Corrupt inference file: ' + name)
        for name, expected in SOURCE_HASHES.items():
            require(m['files']['code/' + name]['sha256'] == expected and m['provenance']['source'][name] == expected,
                    'Unrecognized executable runtime source')
        original = read_json(self.pack_root / 'provenance/checkpoint_manifest.json')
        original_marker = read_json(self.pack_root / 'provenance/checkpoint_COMPLETE.json')
        original_base = read_json(self.pack_root / 'provenance/base.json')
        require(digest(self.pack_root / 'provenance/checkpoint_manifest.json') ==
                original_marker['manifest_sha256'] == m['source_checkpoint_manifest_sha256'] and
                digest(self.pack_root / 'provenance/base.json') == original['base_sha256'] == m['source_base_sha256'],
                'Original checkpoint provenance hash differs')
        require(original['run_id'] == original_base['run_id'] == m['run_id'] and original['step'] == m['step'] and
                original['format'] == original_base['format'] == RESUME_FORMAT and
                original['files'] == m['source_payloads'] and original_base['provenance']['config'] == m['config'],
                'Original checkpoint identity/configuration differs')
        for key in ('source', 'frozen_loaded_weights_sha256', 'star_stats'):
            require(original_base['provenance'][key] == m['provenance'][key], 'Original source provenance differs')
        lineage = original_base['provenance']
        require(lineage['run_policy']['calibration_receipt_sha256'] == m['calibration_receipt_sha256'],
                'Original training calibration differs')
        for name in ('prefix_manifest', 'data_manifest'):
            require(lineage[name]['sha256'] == m['provenance'][name + '_sha256'], 'Original asset provenance differs')
        init = lineage['init_from']
        require({k: init[k] for k in ('sha256', 'source', 'regrafted', 'parameters')} ==
                m['provenance']['initialization'] and init['source']['run_id'] == BASE_RUN and
                init['source']['step'] == 500 and
                init['source']['state_sha256'] == '797ce6f7c19a713cdced2364026c0d57eef0549d6f7773b21150086957a5280d' and
                init['sha256'] == '44ff29e1ef4c6858ef4447cd768b0f9eb0d225e7cd0a73073df4bae59afa117e' and
                init['regrafted'] == ['projection.bias', 'projection.weight'], 'Original initialization differs')
        with safe_open(self.pack_root / 'model.safetensors', framework='pt') as reader:
            require(reader.metadata() == {'format': FORMAT}, 'Weights metadata format differs')
        self.adapter_state = checked_state(load_file(str(self.pack_root / 'model.safetensors')))
        require(set(m['tensors']) == set(self.adapter_state), 'Tensor manifest inventory differs')
        for name, value in self.adapter_state.items():
            require(m['tensors'][name] == dict(tensor_spec(value), sha256=tensor_digest(value)), 'Tensor metadata/hash mismatch')
        self.base = base if base is not None else frozen_base(frozen_base_root)
        require(digest(self.base.root / 'manifest.json') == BASE_HASH, 'Wrong supplied frozen base')
        bind_base(self.base, m['provenance'])
        require(digest(self.base.root / 'provenance/calibration_receipt.json') == m['calibration_receipt_sha256'],
                'Calibration provenance mismatch')
        self.root, self.manifest, self.convex_manifest = self.base.root, m, m

    def names(self, *a, **kw):
        return self.base.names(*a, **kw)

    def state(self, *a, **kw):
        return self.base.state(*a, **kw)


def install_runtime(bundle):
    """Only run after the frozen-base bootstrap; execute hash-pinned v2 source."""
    for name in ('s1_port', 'adapter'):
        path = bundle.pack_root / 'code' / (name + '.py')
        old = sys.modules.get(name)
        if old is not None:
            old_path = Path(old.__file__).resolve()
            require(old_path.is_relative_to(bundle.base.root) or digest(old_path) == SOURCE_HASHES[name + '.py'],
                    'Foreign runtime module: ' + name)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)


def load_bridge(bundle, model):
    install_runtime(bundle)
    from adapter import DepthAdapter
    saved = bundle.manifest['inference']
    adapter = DepthAdapter(model, topology='convex_replace_v2', gate_offset=saved['gate_offset'])
    live = {k: p for k, p in adapter.named_parameters() if p.requires_grad}
    require(set(live) == set(bundle.adapter_state), 'Runtime v2 inventory differs')
    with torch.no_grad():
        for name, target in live.items():
            source = bundle.adapter_state[name]
            require(target.dtype == source.dtype and target.shape == source.shape, 'Runtime forward dtype/shape differs')
            target.copy_(source)
            require(torch.equal(target.cpu(), source), 'Runtime tensor reconstruction differs')
    adapter.set_gain(saved['gain'])
    require(all(layer.gain == saved['gain'] and layer.gate_offset == saved['gate_offset']
                for layer in adapter.layers), 'Per-layer gain/offset differs')
    return adapter.eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--frozen-base', type=Path, required=True)
    p.add_argument('--expected-run-id', required=True)
    p.add_argument('--expected-step', type=int, required=True)
    p.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--identity-out', type=Path, help='Write sensitivity identity JSON outside the immutable package')
    a = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    torch.set_num_threads(2)
    import json
    if a.identity_out:
        require(not a.identity_out.resolve().is_relative_to(a.out.resolve()) and not a.identity_out.exists(),
                'Identity output must be a new file outside the package')
    result = export(a.checkpoint, a.out, a.source_root, a.frozen_base, a.expected_run_id, a.expected_step)
    if a.identity_out:
        manifest = read_json(a.out / 'manifest.json')
        write_json(a.identity_out, dict(run_id=a.expected_run_id, step=a.expected_step, topology='convex_replace_v2',
            checkpoint_manifest_sha256=result['manifest_sha256'],
            checkpoint_weights_sha256=manifest['files']['model.safetensors']['sha256'],
            frozen_base_manifest_sha256=BASE_HASH))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
