"""Merge a committed calibrated adapter or full-VLM checkpoint on CPU.

Default is a validated size plan. --materialize writes a new immutable package.
All legacy input loads use weights_only=True and mmap=True; no unsafe fallback.
"""
import argparse
from collections import OrderedDict
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import torch
from safetensors.torch import load_file

from full_checkpoint import (FORMAT, FORMAL_MANIFEST_HASH, FullCheckpoint, check_space, digest, read_json,
                             relative_file, require, tensor_digest, tensor_spec,
                             write_json, write_weights)

ADAPTER_RUN = 'e75461d2d31c40319099263b3a7d6586'
ADAPTER_COMMIT = 'cd2bc12c8a438a9db5781b8f8ed6428619e8e521'
PREFIX_HASH = '16eed99038b4f75bb65f66f7126a9424d53c4721bc07871c6f1f18f001c1bc20'
UPSTREAM_COMMIT = 'db87a67bc0e23c2572224078fdb67daab4a58f3d'
ADAPTER_SCHEMA = 's1_elastic_v1'
VLM_SCHEMA = 'vlm_full_action_sharded_v1'


def safe_load(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def bridge_shapes():
    result = {'projection.weight': [1280, 2560], 'projection.bias': [1280]}
    for i in range(40):
        result[f'layers.{i}.theta'] = []
        for branch in 'kv':
            result[f'layers.{i}.vlm_{branch}.a.weight'] = [32, 5120]
            result[f'layers.{i}.vlm_{branch}.b.weight'] = [5120, 32]
    return result


def vlm_masters(checkpoint, world, step, config, registry):
    """Validate disjoint named shards; never infer ownership from tensor shapes."""
    seen = set()
    for rank in range(world):
        payload = safe_load(checkpoint / f'optim_{rank}.pt')
        require(payload['format'] == 'vlm_named_adam_v1' and payload['update'] == step
                and payload['rank'] == rank and payload['world'] == world
                and payload['config'] == config, 'Wrong VLM optimizer shard')
        require(set(payload['master']) == set(payload['adam']) == set(payload['groups']),
                'Incomplete named VLM optimizer shard')
        for k, t in sorted(payload['master'].items()):
            require(k in registry and k not in seen and list(t.shape) == registry[k]['shape']
                    and t.dtype == torch.float32, 'Missing/duplicate/invalid VLM master: ' + k)
            require(payload['groups'][k] == registry[k]['group'], 'VLM group mismatch')
            tensor_digest(t)
            seen.add(k)
            yield k, t
        del payload
        gc.collect()
    require(seen == set(registry), 'Missing full-VLM shard keys')


def verify_checkpoint(root, step, run_id):
    require(not root.is_symlink(), 'Symlink run root')
    cp = root / f'checkpoint_{step:08d}'
    require(not cp.is_symlink(), 'Symlink checkpoint')
    base = read_json(relative_file(root, 'base.json'))
    owner = read_json(relative_file(cp, 'owner.json'))
    manifest = read_json(relative_file(cp, 'manifest.json'))
    complete = read_json(relative_file(cp, 'COMPLETE.json'))
    require(manifest['format'] in (ADAPTER_SCHEMA, VLM_SCHEMA), 'Unsupported checkpoint schema')
    require(base['format'] == manifest['format'] == owner['format'], 'Mixed checkpoint formats')
    require(base['run_id'] == manifest['run_id'] == owner['run_id'] == run_id, 'Wrong run')
    require(manifest['step'] == owner['step'] == step, 'Wrong step')
    world = manifest['world']
    require(isinstance(world, int) and 1 <= world <= 8 and owner['world'] == world, 'Invalid world')
    require(complete['manifest_sha256'] == digest(cp / 'manifest.json'), 'Partial checkpoint')
    require(manifest['base_sha256'] == digest(root / 'base.json'), 'Wrong base')
    kinds = ('rng',) if base['format'] == ADAPTER_SCHEMA else ('rng', 'optim')
    require(set(manifest['files']) == {'state.pt', *(f'{kind}_{rank}.pt' for kind in kinds for rank in range(world))},
            'Missing/extra checkpoint files')
    for name, item in manifest['files'].items():
        path = relative_file(cp, name)
        require(path.is_file() and path.stat().st_size == item['bytes'] and digest(path) == item['sha256'],
                'Checkpoint payload mismatch: ' + name)
    return cp, base, manifest


def verify_training(args):
    cp, base, manifest = verify_checkpoint(args.run_root, args.step, args.expected_run_id)
    prov = base['provenance']
    policy = prov['run_policy']
    require(policy['source_commit'] == args.expected_training_commit, 'Wrong expected training commit')
    for name, sha in {**prov['source'], **policy['source_sha256']}.items():
        require(Path(name).name == name and digest(args.training_source / name) == sha,
                'Training source mismatch: ' + name)
    require(policy['purpose'] == 'formal', 'Validation/synthetic runs cannot become formal inference artifacts')
    require(prov['global_batch'] == 1024, 'Unexpected global batch')
    calibration = read_json(args.calibration_receipt)
    require(digest(args.calibration_receipt) == policy['calibration_receipt_sha256'], 'Wrong calibration receipt')
    require(calibration['status'] == 'PASS_FULL_CALIBRATED_CACHE' and calibration['ground_truth_used'] is False,
            'Calibration not accepted')
    require(calibration['manifest_sha256'] == policy['manifest_sha256'] and calibration['episodes'] == 2500
            and calibration['calibration_method'] == 'plane_mode_smallest_v1', 'Wrong calibration')
    require(digest(args.prefix / 'manifest.json') == policy['prefix_manifest_sha256'] == PREFIX_HASH, 'Wrong prefix')
    state = safe_load(cp / 'state.pt')
    require(state['sampler']['cursor'] == args.step * 1024 and state['augmentation'] == 'per-global-ordinal-v1',
            'Wrong sampler/augmentation')
    if base['format'] == ADAPTER_SCHEMA:
        require(args.expected_run_id == ADAPTER_RUN and args.expected_training_commit == ADAPTER_COMMIT,
                'Only the new calibrated adapter run is supported')
        require(policy['format'] == 's1_calibrated_fresh_v1'
                and policy['initialization'] == 'fresh_adapters_optimizer_sampler'
                and policy['objective'] == 'action_flow_plus_frozen_star_velocity_mse', 'Wrong adapter policy')
        cfg = prov['config']
        require((cfg.get('lambda_depth'), cfg.get('lambda_action', 1.), cfg.get('anchor_depth', 0.),
                 cfg.get('anchor_action'), cfg.get('lora_bound')) == (0., 1., 0., 1., 1.), 'Wrong adapter objective')
        optim = state['optim']
        require(optim['update'] == args.step and optim['microstep'] == 0 and optim['config'] == cfg,
                'Not committed update boundary')
        bridge = optim['master']
        require(set(bridge) == set(bridge_shapes()), 'Bridge keys differ')
        for k, t in bridge.items():
            require(list(t.shape) == bridge_shapes()[k] and t.dtype == torch.float32, 'Bridge shape/dtype differs')
        registry = None
    else:
        require(policy['format'] == 'vlm_full_action_after500_v1'
                and policy['initialization'] == 'parent500_frozen_bridge_sampler_fresh_vlm_adam'
                and policy['objective'] == 'demonstration_action_flow_only'
                and policy['parent_run_id'] == ADAPTER_RUN, 'Wrong full-VLM integration contract')
        cfg = prov['config']
        require(tuple(cfg[k] for k in ('lambda_depth', 'lambda_action', 'anchor_depth', 'anchor_action',
                                       'parent_step', 'lora_bound')) == (0., 1., 0., 0., 500, 1.),
                'Full-VLM objective/parent/bound config differs')
        require(args.step >= 500 and state['step'] == args.step and state['vft_step'] == args.step - 500,
                'Wrong full-VLM progress')
        require(digest(args.run_root / 'bridge_parent500.pt') == prov['bridge_parent500_sha256'], 'Frozen bridge hash mismatch')
        payload = safe_load(args.run_root / 'bridge_parent500.pt')
        require(payload['format'] == 'frozen_bridge_parent500_v1' and payload['lora_bound'] == 1., 'Wrong frozen bridge')
        require(payload['parent'] == prov['parent'] and payload['parent']['run_id'] == ADAPTER_RUN
                and payload['parent']['step'] == 500
                and payload['parent']['manifest_sha256'] == policy['parent_manifest_sha256'], 'Wrong parent500')
        bridge = payload['state']
        require(set(bridge) == set(bridge_shapes()), 'Frozen bridge inventory differs')
        for k, t in bridge.items():
            dtype = torch.float32 if k.endswith('.theta') else torch.bfloat16
            require(list(t.shape) == bridge_shapes()[k] and t.dtype == dtype, 'Frozen bridge shape/dtype differs')
        registry = state['registry']
        require(prov['trainable_parameters'] == 4466656768, 'Wrong full-VLM parameter count')
        require(sum(__import__('math').prod(v['shape']) for v in registry.values()) == 4466656768,
                'Full-VLM registry parameter count differs')
        require(all(k.startswith('prefix.flow.') and not k.startswith('prefix.flow.input_perturbation.')
                    and v['group'] in ('language', 'vision', 'prefix') for k, v in registry.items()), 'Unsupported VLM names')
    return cp, base, manifest, registry


class Inputs:
    def __init__(self, args, cp, base, manifest, registry):
        self.a, self.cp, self.base, self.manifest, self.registry = args, cp, base, manifest, registry
        self.prefix = read_json(args.prefix / 'manifest.json')
        self.sources = {}
        self.assets = {}
        self.stats_metadata = {}

    def asset(self, src, dest):
        require(Path(src).is_file(), 'Missing non-tensor asset: ' + str(src))
        require(dest not in self.assets, 'Duplicate asset destination: ' + dest)
        self.assets[dest] = Path(src)

    def prepare(self):
        a = self.a
        for group in read_json(Path(__file__).with_name('frozen_assets.json')):
            if group['repo'] not in ('THUSI-Lab/PrismWAM-Star', 'Wan-AI/Wan2.2-TI2V-5B', 'Wan-AI/Wan2.1-I2V-14B-480P'):
                continue
            for entry in group['files']:
                # CLIP's text tower/tokenizer is not used by the image encoder.
                if group['repo'] == 'Wan-AI/Wan2.1-I2V-14B-480P' and not entry['file'].endswith('.pth'):
                    continue
                rel = group['repo'] + '/' + entry['file']
                path = a.assets_root / 'weights' / rel
                require(path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], 'Frozen input mismatch: ' + rel)
                self.sources[rel] = dict(entry, revision=group['revision'])
                if path.suffix not in ('.pt', '.pth'):
                    self.asset(path, 'assets/weights/' + rel)
        upstream = a.assets_root / 'PrismWAM'
        commit = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
        require(commit == UPSTREAM_COMMIT, 'Wrong upstream PrismWAM commit')
        require(not subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain', '--untracked-files=all', '--', 'src'], text=True).strip(),
                'Modified upstream PrismWAM source')
        for path in sorted((upstream / 'src').rglob('*.py')):
            self.asset(path, 'code/PrismWAM/src/' + str(path.relative_to(upstream / 'src')))
        package = a.assets_root / 'reference/formal-10500-utils'
        frozen_manifest = package / 'evidence/frozen-files.json'
        require(digest(frozen_manifest) == FORMAL_MANIFEST_HASH, 'Wrong formal10500 source/asset manifest')
        frozen_index = {row['path']: row for row in read_json(frozen_manifest)}
        for sub in ('training-source', 'model_assets', 'tokenizer'):
            for path in sorted((package / sub).rglob('*')):
                if path.is_file() and path.suffix in ('.py', '.json', '.yaml', '.yml', '.txt', '.model', '.jinja'):
                    self.asset(path, 'assets/formal-10500-utils/' + str(path.relative_to(package)))
        for rel in ('run/lingbotvla_cli.original.yaml', 'run/robot_configs/robotwin.yaml',
                    'training-repo/Training/data/normalization.json'):
            self.asset(package / rel, 'assets/formal-10500-utils/' + rel)
        for dest, source in self.assets.items():
            if dest.startswith('assets/formal-10500-utils/'):
                rel = dest.removeprefix('assets/formal-10500-utils/')
                require(rel in frozen_index and digest(source) == frozen_index[rel]['sha256'],
                        'Unpinned/changed formal10500 runtime asset: ' + rel)
        self.asset(frozen_manifest, 'provenance/formal_frozen_files.json')
        norm = package / 'training-repo/Training/data/normalization.json'
        require(digest(norm) == 'bccf8d00c0bae955802c9d9522383b8f38761e568af6a49852b64184f095a4bc', 'Wrong preprocessing normalization')
        # Ship the inference implementation and exact training sources as hashed
        # companion code; training sources are provenance, never executed by export.
        port = Path(__file__).resolve().parents[1]
        for name in ('adapter.py', 'prefix.py', 'prefix_patch.py', 's1_runtime.py',
                     's1_wan_patch.py', 's1_vae_layout.py'):
            require(digest(port / name) == digest(a.training_source / name), 'Inference/training arithmetic source differs: ' + name)
        for path in sorted(port.glob('*.py')):
            self.asset(path, 'code/PrismWAMPort/' + path.name)
        for path in sorted(Path(__file__).parent.glob('*.py')):
            self.asset(path, 'code/PrismWAMPort/evaluation/' + path.name)
        self.asset(Path(__file__).with_name('FULL_CHECKPOINT.md'), 'README.md')
        for rel in ('c2r500_gt/s1_eval_policy.py', 'c2r500_gt/eval_rpc.py'):
            self.asset(Path(__file__).parent / rel, 'code/PrismWAMPort/evaluation/' + rel)
        for name in self.base['provenance']['run_policy']['source_sha256']:
            self.asset(a.training_source / name, 'provenance/training_source/' + name)
        for name, src in [('base.json', a.run_root / 'base.json'), ('checkpoint_manifest.json', self.cp / 'manifest.json'),
                          ('checkpoint_COMPLETE.json', self.cp / 'COMPLETE.json'),
                          ('calibration_receipt.json', a.calibration_receipt), ('prefix_manifest.json', a.prefix / 'manifest.json')]:
            self.asset(src, 'provenance/' + name)
        # Full-VLM source dependencies are anchored in its immutable run policy.
        if self.registry is not None:
            policy = self.base['provenance']['run_policy']
            for name, sha in policy['dependency_sha256'].items():
                path = Path(name)
                if '/src/prismwam/' in name:
                    candidate = upstream / 'src/prismwam' / name.split('/src/prismwam/', 1)[1]
                elif '/training-source/' in name:
                    candidate = package / 'training-source' / name.split('/training-source/', 1)[1]
                elif name.endswith('/Augmentation/V6/augment.py'):
                    candidate = a.training_source.parent / 'Augmentation/V6/augment.py'
                else:
                    raise ValueError('Unknown dependency mapping: ' + name)
                require(digest(candidate) == sha, 'Training dependency mismatch: ' + name)
        self.source_signatures = {str(p): (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns)
                                  for p in self.assets.values()}

    def tensors(self):
        root = self.a.assets_root / 'weights'
        star = root / 'THUSI-Lab/PrismWAM-Star/robotwin'
        payload = safe_load(star / 'policy.pt')
        require(payload['format'] == 'prismwam_star_v1' and set(payload) == {'format', 'step', 'mot', 'proprio_encoder'}, 'Wrong Star payload')
        require(not any(k.startswith('mixtures.video.blocks.') for k in payload['mot']), 'Shared Star block copies forbidden')
        for component in ('mot', 'proprio_encoder'):
            for k, t in sorted(payload[component].items()):
                require(t.dtype == torch.bfloat16, 'Wrong Star dtype')
                yield 'star.' + component + '.' + k, t
        del payload
        for component, file, key, cast in [
                ('rgb_vae', star / 'rgb_vae.pth', None, torch.float32),
                ('depth_vae', star / 'depth_vae.pt', 'model_state', None),
                ('t5', root / 'Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth', None, None),
                ('clip', root / 'Wan-AI/Wan2.1-I2V-14B-480P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth', None, torch.float16)]:
            payload = safe_load(file)
            state = payload[key] if key else payload
            for k, t in sorted(state.items()):
                if component == 'clip' and not (k.startswith('visual.') or k == 'log_scale'):
                    continue
                if component == 'rgb_vae' and not k.startswith('model.'):
                    k = 'model.' + k
                yield component + '.' + k, t.to(cast) if cast else t
            del state, payload
            gc.collect()
        stats = safe_load(star / 'action_stats.pt')
        self.stats_metadata = {k: v for k, v in stats.items() if not isinstance(v, torch.Tensor)}
        for k, t in sorted(stats.items()):
            if isinstance(t, torch.Tensor):
                yield 'stats.' + k, t
        del stats
        # The prefix manifest is an explicit retained/excluded architecture map.
        retained = {x['key']: x for x in self.prefix['retained']}
        require(len(retained) == 726, 'Wrong retained prefix inventory')
        if self.registry is not None:
            expected = {'prefix.flow.' + key.removeprefix('model.'): item['shape']
                        for key, item in retained.items() if not key.startswith('model.input_perturbation.')}
            require({k: v['shape'] for k, v in self.registry.items()} == expected, 'VLM registry != retained active prefix')
        for key, item in sorted(retained.items()):
            name = 'prefix.flow.' + key.removeprefix('model.')
            if self.registry is not None and name in self.registry:
                continue
            payload = load_file(str(relative_file(self.a.prefix, item['file'])))
            require(set(payload) == {key}, 'Prefix shard inventory differs')
            t = payload[key]
            require(list(t.shape) == item['shape'] and str(t.dtype) == item['runtime_dtype']
                    and tensor_digest(t) == item['runtime_sha256'], 'Prefix tensor mismatch: ' + key)
            yield name, t
            del payload
        if self.registry is not None:
            for k, t in vlm_masters(self.cp, self.manifest['world'], self.a.step,
                                    self.base['provenance']['config'], self.registry):
                # Training forward uses BF16 casts; do not ship FP32 Adam masters.
                yield k, t.to(torch.bfloat16)
            bridge = safe_load(self.a.run_root / 'bridge_parent500.pt')['state']
        else:
            bridge = safe_load(self.cp / 'state.pt')['optim']['master']
        for k, t in sorted(bridge.items()):
            tensor_digest(t)
            dtype = torch.float32 if k.endswith('.theta') else torch.bfloat16
            yield 'bridge.' + k, t.to(dtype)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run-root', 'training-source', 'assets-root', 'prefix', 'calibration-receipt', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--expected-run-id', required=True)
    p.add_argument('--expected-training-commit', required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--materialize', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    require(not a.out.exists(), 'Output exists; refusing overwrite')
    require(a.out.parent.is_dir(), 'Create the intended output parent before exporting')
    cp, base, manifest, registry = verify_training(a)
    inputs = Inputs(a, cp, base, manifest, registry)
    inputs.prepare()
    specs = OrderedDict()
    for name, tensor in inputs.tensors():
        require(name not in specs, 'Duplicate tensor name: ' + name)
        specs[name] = tensor_spec(tensor)
    del tensor
    asset_bytes = sum(path.stat().st_size for path in inputs.assets.values())
    plan = check_space(a.out.parent, sum(x['bytes'] for x in specs.values()), asset_bytes)
    plan.update(status='PLAN_VALIDATED_NOT_MATERIALIZED', source_schema=base['format'],
                run_id=a.expected_run_id, step=a.step, tensor_count=len(specs),
                output=str(a.out), gpu_count=0, expert_attempts=0)
    print(json.dumps(plan, indent=2), flush=True)
    if not a.materialize:
        return
    pending = a.out.with_name(a.out.name + '.pending-' + uuid.uuid4().hex)
    pending.mkdir()
    hashes = write_weights(pending / 'model.safetensors', specs, inputs.tensors())
    for dest, source in inputs.assets.items():
        signature = (source.stat().st_size, source.stat().st_mtime_ns, source.stat().st_ctime_ns)
        require(signature == inputs.source_signatures[str(source)], 'Source changed during export: ' + str(source))
        target = pending / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    write_json(pending / 'runtime.json', dict(lora_bound=1., stats_metadata=inputs.stats_metadata,
                upstream_commit=UPSTREAM_COMMIT, prefix_manifest_sha256=PREFIX_HASH,
                normalization='Star action mean/std; LingBot FeatureTransform normalization.json',
                precision=dict(star='BF16', prefix='BF16', bridge='BF16 except FP32 gates',
                               t5='BF16', clip='FP16', rgb_vae='FP32', depth_vae='BF16')))
    versions = {}
    for package in ('torch', 'transformers', 'torchvision', 'safetensors', 'numpy', 'flash-attn'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    write_json(pending / 'environment.json', dict(python=sys.version, packages=versions,
               scope='export environment; GPU/simulator validation remains separate'))
    # Recheck the selected committed checkpoint after streaming; never chase latest.json.
    verify_checkpoint(a.run_root, a.step, a.expected_run_id)
    files = {}
    for path in sorted(pending.rglob('*')):
        if path.is_file():
            with path.open('rb') as f:
                os.fsync(f.fileno())
            files[str(path.relative_to(pending))] = dict(bytes=path.stat().st_size, sha256=digest(path))
    full = dict(format=FORMAT, source_schema=base['format'], run_id=a.expected_run_id, step=a.step,
                training_commit=a.expected_training_commit, optimizer_included=False, rng_included=False,
                depth_modes=['gt'], predicted_depth_status='BLOCKED_CAMERA_POSE_INTEGRATION',
                aliases={'star.mot.mixtures.video.blocks.': 'star.mot.mixtures.rgb.blocks.'},
                tensors={k: dict(v, sha256=hashes[k]) for k, v in specs.items()},
                files=files, frozen_sources=inputs.sources, size_plan=plan,
                verification='TENSOR_ONLY_PENDING_ARCHITECTURE_RELOAD', policy_episodes=0, expert_attempts=0)
    write_json(pending / 'manifest.json', full)
    write_json(pending / 'COMPLETE.json', dict(manifest_sha256=digest(pending / 'manifest.json')))
    FullCheckpoint(pending, expected_run_id=a.expected_run_id, expected_step=a.step)
    require(not a.out.exists(), 'Output appeared during export')
    os.rename(pending, a.out)
    fd = os.open(a.out.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print(json.dumps(dict(status='EXPORTED_TENSOR_RELOAD_VERIFIED_NOT_POLICY_EVALUATED',
                         path=str(a.out), weights_sha256=files['model.safetensors']['sha256']), indent=2))


if __name__ == '__main__':
    main()
