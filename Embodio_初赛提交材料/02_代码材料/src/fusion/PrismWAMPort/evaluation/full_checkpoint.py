"""Versioned, streaming, pickle-free inference package primitives.

One model.safetensors plus hashed non-tensor assets. No optimizer, RNG, network
resolver, executable pickles, implicit dtype conversion, or machine-path lookup.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys

sys.dont_write_bytecode = True

import torch
from safetensors import safe_open

FORMAT = 'lingbot_prism_full_v1'
DTYPES = {torch.float32: 'F32', torch.bfloat16: 'BF16', torch.float16: 'F16',
          torch.float64: 'F64', torch.int64: 'I64', torch.int32: 'I32',
          torch.int16: 'I16', torch.int8: 'I8', torch.uint8: 'U8', torch.bool: 'BOOL'}
CHUNK = 8 * 1024 * 1024
FORMAL_MANIFEST_HASH = 'c4ddeb42b1e2a8ff1439627632b98dc67b21d529f4c172e5b47ff18963453c8c'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, 'Duplicate JSON key: ' + k)
            result[k] = v
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def relative_file(root, name):
    p = Path(name)
    require(name and not p.is_absolute() and '..' not in p.parts, 'Unsafe relative file: ' + name)
    path = Path(root) / p
    require(not any(q.is_symlink() for q in [path, *path.parents] if q != Path(root).parent),
            'Symlink path: ' + str(path))
    require(path.resolve().is_relative_to(Path(root).resolve()), 'Path escapes package')
    return path


def tensor_spec(tensor):
    require(isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided and not tensor.is_meta,
            'Expected dense, materialized tensor')
    require(tensor.dtype in DTYPES, 'Unsupported tensor dtype')
    return dict(shape=list(tensor.shape), dtype=DTYPES[tensor.dtype],
                bytes=tensor.numel() * tensor.element_size())


def chunks(tensor):
    require(tensor.device.type == 'cpu' and tensor.is_contiguous(), 'Expected contiguous CPU tensor')
    flat = tensor.detach().reshape(-1)
    count = max(1, CHUNK // tensor.element_size())
    for start in range(0, flat.numel(), count):
        chunk = flat[start:start + count]
        require(not chunk.is_floating_point() or bool(torch.isfinite(chunk).all()), 'Nonfinite tensor')
        yield chunk.view(torch.uint8).numpy().tobytes()


def tensor_digest(tensor):
    h = hashlib.sha256()
    for chunk in chunks(tensor):
        h.update(chunk)
    return h.hexdigest()


def verify_tensor_stream(file, offset, size, dtype):
    """Finite/hash scan with bounded RSS, without touching the full-file mmap."""
    file.seek(offset)
    remaining = size
    h = hashlib.sha256()
    while remaining:
        block = bytearray(file.read(min(CHUNK, remaining)))
        require(bool(block), 'Truncated tensor payload')
        h.update(block)
        t = torch.frombuffer(block, dtype=dtype)
        require(not t.is_floating_point() or bool(torch.isfinite(t).all()), 'Nonfinite tensor')
        remaining -= len(block)
    return h.hexdigest()


def write_weights(path, specs, tensors, *, format=FORMAT):
    """Write safetensors in a single sequential pass; at most CHUNK extra bytes.

    The caller supplies one input mmap at a time. Never concatenate state dicts
    or deduplicate equal-valued but semantically independent parameters.
    """
    header = {'__metadata__': {'format': format}}
    offset = 0
    for name, item in specs.items():
        require(name != '__metadata__', 'Reserved tensor name')
        header[name] = dict(dtype=item['dtype'], shape=item['shape'],
                            data_offsets=[offset, offset + item['bytes']])
        offset += item['bytes']
    encoded = json.dumps(header, separators=(',', ':'), allow_nan=False).encode()
    encoded += b' ' * (-len(encoded) % 8)
    hashes = {}
    iterator = iter(tensors)
    with Path(path).open('xb') as f:
        f.write(struct.pack('<Q', len(encoded)))
        f.write(encoded)
        for name, item in specs.items():
            actual_name, tensor = next(iterator)
            require(actual_name == name and tensor_spec(tensor) == item, 'Tensor inventory changed: ' + name)
            h = hashlib.sha256()
            for block in chunks(tensor):
                f.write(block)
                h.update(block)
            hashes[name] = h.hexdigest()
            del tensor
        require(next(iterator, None) is None, 'Unexpected extra tensor')
        f.flush()
        os.fsync(f.fileno())
    return hashes


def check_space(parent, tensor_bytes, asset_bytes):
    free = shutil.disk_usage(parent).free
    required = tensor_bytes + asset_bytes + max(1024**3, tensor_bytes // 20)
    require(free >= required, f'Insufficient disk: need {required}, free {free}')
    return dict(tensor_bytes=tensor_bytes, asset_bytes=asset_bytes,
                required_free_bytes=required, available_bytes=free)


class FullCheckpoint:
    def __init__(self, root, *, expected_run_id, expected_step, verify_tensors=True):
        self.root = Path(root).absolute()
        require(not self.root.is_symlink(), 'Symlink package root')
        marker = read_json(relative_file(self.root, 'COMPLETE.json'))
        manifest_path = relative_file(self.root, 'manifest.json')
        require(marker['manifest_sha256'] == digest(manifest_path), 'Incomplete/full manifest changed')
        self.manifest = m = read_json(manifest_path)
        require(m['format'] == FORMAT, 'Unknown full-checkpoint schema')
        require(m['run_id'] == expected_run_id and m['step'] == expected_step, 'Wrong run or step')
        require(m['optimizer_included'] is False and m['rng_included'] is False, 'Training state forbidden')
        require(m['depth_modes'] == ['gt'], 'Unsupported depth contract')
        require(m['aliases'] == {'star.mot.mixtures.video.blocks.': 'star.mot.mixtures.rgb.blocks.'},
                'Unknown shared-weight alias contract')
        require('model.safetensors' in m['files'], 'Missing actual model weights')
        actual_files = {str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_file()}
        require(actual_files == set(m['files']) | {'manifest.json', 'COMPLETE.json'}, 'Package file inventory differs')
        for name, item in m['files'].items():
            path = relative_file(self.root, name)
            require(path.is_file() and path.stat().st_size == item['bytes'], 'Missing/size mismatch: ' + name)
            require(digest(path) == item['sha256'], 'Checksum mismatch: ' + name)
        self.path = self.root / 'model.safetensors'
        with self.path.open('rb') as raw, safe_open(self.path, framework='pt', device='cpu') as f:
            header_size = struct.unpack('<Q', raw.read(8))[0]
            header = json.loads(raw.read(header_size))
            require(f.metadata() == {'format': FORMAT}, 'Weights format mismatch')
            require(set(f.keys()) == set(m['tensors']), 'Full tensor inventory mismatch')
            for name, item in m['tensors'].items():
                t = f.get_tensor(name)
                require(tensor_spec(t) == {k: item[k] for k in ('shape', 'dtype', 'bytes')},
                        'Shape/dtype mismatch: ' + name)
                if verify_tensors:
                    offset = 8 + header_size + header[name]['data_offsets'][0]
                    require(verify_tensor_stream(raw, offset, item['bytes'], t.dtype) == item['sha256'],
                            'Nonfinite/corrupt tensor: ' + name)
        self._validate_provenance()
        # One shared mapping for all tensors; opening the whole large file once
        # per parameter can exhaust virtual address space despite low RSS.
        self._reader = safe_open(self.path, framework='pt', device='cpu')

    def _validate_provenance(self):
        m = self.manifest
        base = read_json(self.root / 'provenance/base.json')
        original = read_json(self.root / 'provenance/checkpoint_manifest.json')
        marker = read_json(self.root / 'provenance/checkpoint_COMPLETE.json')
        require(digest(self.root / 'provenance/checkpoint_manifest.json') == marker['manifest_sha256'],
                'Original completion mismatch')
        require(digest(self.root / 'provenance/base.json') == original['base_sha256'], 'Original base mismatch')
        require(base['run_id'] == original['run_id'] == m['run_id'] and original['step'] == m['step'],
                'Original run/step mismatch')
        policy = base['provenance']['run_policy']
        require(policy['source_commit'] == m['training_commit'], 'Training commit mismatch')
        receipt = self.root / 'provenance/calibration_receipt.json'
        require(digest(receipt) == policy['calibration_receipt_sha256'], 'Calibration hash mismatch')
        calibration = read_json(receipt)
        require(calibration['status'] == 'PASS_FULL_CALIBRATED_CACHE' and calibration['ground_truth_used'] is False,
                'Unaccepted calibration')
        require(calibration['calibration_method'] == 'plane_mode_smallest_v1' and calibration['episodes'] == 2500,
                'Calibration recipe mismatch')
        require(calibration['manifest_sha256'] == policy['manifest_sha256'], 'Calibration/data mismatch')
        require(m['source_schema'] == base['format'], 'Source schema mismatch')
        formal_manifest = self.root / 'provenance/formal_frozen_files.json'
        require(digest(formal_manifest) == FORMAL_MANIFEST_HASH, 'Wrong formal10500 provenance manifest')
        formal_index = {x['path']: x for x in read_json(formal_manifest)}
        for name, item in m['files'].items():
            if name.startswith('assets/formal-10500-utils/'):
                relative = name.removeprefix('assets/formal-10500-utils/')
                require(relative in formal_index and item['sha256'] == formal_index[relative]['sha256'],
                        'Unpinned formal10500 asset: ' + relative)

    def names(self, component):
        prefix = component + '.'
        return {k[len(prefix):] for k in self.manifest['tensors'] if k.startswith(prefix)}

    def tensor(self, key):
        return self._reader.get_tensor(key)

    def state(self, component):
        return {name: self.tensor(component + '.' + name) for name in sorted(self.names(component))}

    def load_module(self, module, component, *, device='cpu', dtype=None, aliases=None):
        state = self.state(component)
        require(all(dtype is None or t.dtype == dtype for t in state.values()),
                'Unexpected inference dtype: ' + component)
        if str(device) != 'cpu':
            state = {k: v.to(device) for k, v in state.items()}
        if aliases:
            state = aliases(state)
        expected = module.state_dict()
        require(set(expected) == set(state), 'Module key mismatch: ' + component)
        for name in expected:
            require(expected[name].shape == state[name].shape, 'Module shape mismatch: ' + component + '.' + name)
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval().requires_grad_(False)
