"""CPU-only V3 compact + immutable base -> one standalone inference weights file.

Default is a metadata/size plan. --materialize streams only the selected tensor
ranges, validates every source hash, then strictly reloads the result. No tensor
pickle, network resolver, optimizer, RNG, GPU or original-machine-path lookup.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import time

import torch
from safetensors import safe_open

from full_checkpoint import (CHUNK, DTYPES, FullCheckpoint, check_space, digest,
                             read_json, relative_file, require, write_json)
from segment_checkpoint import (BASE_HASH, SegmentCheckpoint,
    adapter_shapes, compact_metadata, output_dtype, validate_provenance)

FORMAT = 'lingbot_prism_segment_standalone_v1'


class Pace:
    """Bound combined read/write bandwidth; zero disables pacing explicitly."""
    def __init__(self, mib_per_second=128):
        require(mib_per_second >= 0, 'Negative I/O limit')
        self.rate = mib_per_second * 1024**2
        self.start, self.total = time.monotonic(), 0

    def add(self, count):
        self.total += count
        if self.rate:
            delay = self.total / self.rate - (time.monotonic() - self.start)
            if delay > 0: time.sleep(delay)


def weight_header(path, manifest, fmt):
    """Validate offsets, keys and specs without faulting tensor pages into RAM."""
    with Path(path).open('rb') as raw:
        data = raw.read(8)
        require(len(data) == 8, 'Truncated safetensors header')
        size = struct.unpack('<Q', data)[0]
        require(0 < size < 64 * 1024**2, 'Invalid header size')
        header = json.loads(raw.read(size))
    with safe_open(path, framework='pt', device='cpu') as reader:
        require(reader.metadata() == {'format': fmt} and set(reader.keys()) == set(manifest['tensors']),
                'Weight format/inventory mismatch')
    for name, item in manifest['tensors'].items():
        entry = header[name]
        require(entry['shape'] == item['shape'] and entry['dtype'] == item['dtype'] and
                entry['data_offsets'][1] - entry['data_offsets'][0] == item['bytes'], 'Weight spec differs: ' + name)
    require(Path(path).stat().st_size == manifest['files']['model.safetensors']['bytes'], 'Weight file size differs')
    return size + 8, header


def base_metadata(root, *, embedded=False):
    root = Path(root).absolute()
    require(not root.is_symlink(), 'Symlink base root')
    require(digest(relative_file(root, 'manifest.json')) == BASE_HASH ==
            read_json(relative_file(root, 'COMPLETE.json'))['manifest_sha256'], 'Wrong immutable frozen base')
    m = read_json(root / 'manifest.json')
    files = set(m['files']) - ({'model.safetensors'} if embedded else set())
    require({str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} == files | {'manifest.json', 'COMPLETE.json'},
            'Missing/unexpected frozen assets')
    for name in files - {'model.safetensors'}:
        path = relative_file(root, name); item = m['files'][name]
        require(path.stat().st_size == item['bytes'] and digest(path) == item['sha256'], 'Changed frozen asset: ' + name)
    view = FullCheckpoint.__new__(FullCheckpoint)
    view.root, view.manifest = root, m
    view._validate_provenance()
    return view


def union_inventory(base, compact):
    """Replace all active prefix weights and the entire legacy bridge, no value dedup."""
    require(compact['storage_precision'] == 'forward', 'Export --precision forward before standalone merge')
    bridge = {n for n in compact['tensors'] if not n.startswith('prefix.')}
    require(bridge == set(adapter_shapes()), 'Incomplete/foreign trained bridge')
    mapping = {}
    specs = {}
    for name, item in base['tensors'].items():
        if name.startswith('bridge.'): continue
        source = 'segment' if name in compact['tensors'] else 'base'
        value = compact['tensors'][name] if source == 'segment' else item
        require(value['shape'] == item['shape'] and value['dtype'] == item['dtype'], 'Changed base tensor spec: ' + name)
        mapping[name] = (source, name); specs[name] = value
    for name, item in compact['tensors'].items():
        if name.startswith('prefix.'):
            require(name in mapping, 'Trained VLM tensor missing in frozen architecture: ' + name)
        else:
            target = 'bridge.' + name
            require(target not in mapping and item['dtype'] == DTYPES[output_dtype(name, 'forward')], 'Wrong bridge dtype')
            mapping[target] = ('segment', name); specs[target] = item
    require(len([v for v in mapping.values() if v[0] == 'segment']) == len(compact['tensors']), 'Incomplete trained coverage')
    return OrderedDict((n, specs[n]) for n in sorted(specs)), mapping


def inspect_inputs(compact_root, base_root, run_id, step):
    compact_root, base_root = Path(compact_root).absolute(), Path(base_root).absolute()
    compact = compact_metadata(compact_root, run_id, step, verify_weights=False)
    base = base_metadata(base_root)
    expected = validate_provenance(compact_root, compact, base)
    require(set(compact['tensors']) == set(expected), 'Incomplete V3 trainable coverage')
    for name, shape in expected.items():
        item = compact['tensors'][name]
        dtype = output_dtype(name, compact['storage_precision'])
        require(item['shape'] == list(shape) and item['dtype'] == DTYPES[dtype] and
                item['bytes'] == torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size(), 'Invalid V3 tensor spec')
    specs, mapping = union_inventory(base.manifest, compact)
    headers = {kind: weight_header(relative_file(root, 'model.safetensors'), m, m['format']) for kind, root, m in
               [('base', base_root, base.manifest), ('segment', compact_root, compact)]}
    return base, compact, specs, mapping, headers


def encode_header(specs):
    header = {'__metadata__': {'format': FORMAT}}
    offset = 0
    for name, item in specs.items():
        header[name] = dict(shape=item['shape'], dtype=item['dtype'], data_offsets=[offset, offset + item['bytes']])
        offset += item['bytes']
    data = json.dumps(header, separators=(',', ':'), allow_nan=False).encode()
    data += b' ' * (-len(data) % 8)
    return struct.pack('<Q', len(data)) + data


def stream_weights(path, specs, mapping, roots, headers, pace):
    """Only 8 MiB chunks are materialized; finite/hash checks precede sealing."""
    files = {kind: (root / 'model.safetensors').open('rb') for kind, root in roots.items()}
    dtype_by_name = {v: k for k, v in DTYPES.items()}
    file_hash = hashlib.sha256()
    try:
        with Path(path).open('xb') as output:
            header = encode_header(specs); output.write(header); file_hash.update(header)
            for index, (name, item) in enumerate(specs.items()):
                kind, source = mapping[name]; start, entries = headers[kind]
                raw = files[kind]; raw.seek(start + entries[source]['data_offsets'][0])
                left = item['bytes']; h = hashlib.sha256()
                while left:
                    block = bytearray(raw.read(min(CHUNK, left)))
                    require(block, 'Truncated source tensor: ' + name)
                    tensor = torch.frombuffer(block, dtype=dtype_by_name[item['dtype']])
                    require(not tensor.is_floating_point() or bool(torch.isfinite(tensor).all()), 'Nonfinite source: ' + name)
                    output.write(block); h.update(block); file_hash.update(block)
                    left -= len(block); pace.add(2 * len(block))
                require(h.hexdigest() == item['sha256'], 'Source tensor checksum differs: ' + name)
                if index % 200 == 0:
                    print(json.dumps(dict(stage='MERGING', tensors=index + 1, total=len(specs), bytes_written=output.tell())), flush=True)
            output.flush(); os.fsync(output.fileno())
    finally:
        for raw in files.values(): raw.close()
    return dict(bytes=Path(path).stat().st_size, sha256=file_hash.hexdigest())


def verify_merged_weights(path, manifest, pace=None):
    """One sequential read verifies full-file hash, every tensor and finiteness."""
    pace = pace or Pace(0)
    start, header = weight_header(path, manifest, FORMAT)
    by_dtype = {v: k for k, v in DTYPES.items()}
    file_hash = hashlib.sha256()
    with Path(path).open('rb') as raw:
        file_hash.update(raw.read(start)); end = 0
        for name, entry in sorted(((n, e) for n, e in header.items() if n != '__metadata__'),
                                  key=lambda pair: pair[1]['data_offsets'][0]):
            require(entry['data_offsets'][0] == end, 'Noncontiguous tensor data')
            item = manifest['tensors'][name]; left = item['bytes']; h = hashlib.sha256()
            while left:
                block = bytearray(raw.read(min(CHUNK, left))); require(block, 'Truncated merged tensor')
                value = torch.frombuffer(block, dtype=by_dtype[item['dtype']])
                require(not value.is_floating_point() or bool(torch.isfinite(value).all()), 'Nonfinite merged tensor')
                file_hash.update(block); h.update(block); left -= len(block); pace.add(len(block))
            require(h.hexdigest() == item['sha256'], 'Merged tensor checksum differs: ' + name)
            end = entry['data_offsets'][1]
        require(raw.read(1) == b'', 'Unexpected trailing weights')
    require(file_hash.hexdigest() == manifest['files']['model.safetensors']['sha256'], 'Merged weights checksum differs')


def merge(compact_root, base_root, out, run_id, step, *, materialize=False, io_mib_per_second=128):
    out = Path(out).absolute()
    require(not out.exists(), 'Output exists; never overwrite')
    base, compact, specs, mapping, headers = inspect_inputs(compact_root, base_root, run_id, step)
    roots = {'base': base.root, 'segment': Path(compact_root).absolute()}
    assets = {}
    for kind, root, m in [('base', base.root, base.manifest), ('segment', roots['segment'], compact)]:
        for name in (set(m['files']) - {'model.safetensors'}) | {'manifest.json', 'COMPLETE.json'}:
            assets[kind + '/' + name] = relative_file(root, name)
    parent = out.parent
    require(parent.is_dir(), 'Output parent must already exist')
    tensor_bytes = sum(x['bytes'] for x in specs.values())
    weights_bytes = tensor_bytes + len(encode_header(specs))
    plan = dict(check_space(parent, weights_bytes, sum(p.stat().st_size for p in assets.values())),
        tensor_bytes=tensor_bytes, weights_bytes=weights_bytes, tensors=len(specs), trained_tensors=len(compact['tensors']),
        source_run=run_id, source_step=step, saved_inference=compact['inference'],
        source_compact_manifest_sha256=digest(roots['segment'] / 'manifest.json'),
        frozen_base_manifest_sha256=BASE_HASH, io_mib_per_second=io_mib_per_second,
        optimizer_included=False, exact_training_resume=False, standalone=True,
        input_weights_verified=False, note='Metadata plan only; materialization verifies selected source tensor bytes')
    print(json.dumps(dict(stage='PLAN', **plan)), flush=True)
    if not materialize: return plan
    out.mkdir()
    files = {}
    for name, source in sorted(assets.items()):
        target = out / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
        files[name] = dict(bytes=target.stat().st_size, sha256=digest(target))
    files['model.safetensors'] = stream_weights(out / 'model.safetensors', specs, mapping, roots, headers, Pace(io_mib_per_second))
    m = dict(format=FORMAT, run_id=run_id, step=step, standalone=True, optimizer_included=False,
        rng_included=False, exact_training_resume=False, depth_modes=['gt'], aliases=base.manifest['aliases'],
        frozen_base_manifest_sha256=BASE_HASH, compact_manifest_sha256=plan['source_compact_manifest_sha256'],
        tensors=specs, files=files, inference=compact['inference'], segment_layout=compact['segment_layout'])
    write_json(out / 'manifest.json', m)
    # Full strict reload before completion marker. No partial package is loadable.
    print(json.dumps(dict(stage='VERIFYING_STANDALONE', weights_bytes=files['model.safetensors']['bytes'])), flush=True)
    StandaloneCheckpoint(out, expected_run_id=run_id, expected_step=step,
                         _unsealed=True, _pace=Pace(io_mib_per_second))
    write_json(out / 'COMPLETE.json', dict(manifest_sha256=digest(out / 'manifest.json')))
    return dict(plan, status='PASS_STANDALONE_STRICT_CPU_RELOAD', input_weights_verified=True,
        note='Every retained/replacement tensor verified; unused old prefix/bridge bytes were not read',
        weights_sha256=files['model.safetensors']['sha256'], manifest_sha256=digest(out / 'manifest.json'),
        gpu_forward_verified=False)


class StandaloneCheckpoint(SegmentCheckpoint):
    """The same V3 policy interfaces, with all tensor reads in one local file."""
    def __init__(self, root, *, expected_run_id, expected_step, _unsealed=False, _pace=None):
        root = Path(root).absolute(); require(not root.is_symlink(), 'Symlink standalone root')
        m = read_json(relative_file(root, 'manifest.json'))
        if not _unsealed:
            require(read_json(relative_file(root, 'COMPLETE.json'))['manifest_sha256'] == digest(root / 'manifest.json'),
                    'Incomplete/changed standalone package')
        require(m['format'] == FORMAT and (m['run_id'], m['step']) == (expected_run_id, expected_step), 'Wrong standalone identity')
        require(m['standalone'] is True and not any(m[k] for k in ('optimizer_included', 'rng_included', 'exact_training_resume')),
                'Wrong standalone inference contract')
        base = base_metadata(root / 'base', embedded=True)
        compact = compact_metadata(root / 'segment', expected_run_id, expected_step, embedded=True)
        require(m['compact_manifest_sha256'] == digest(root / 'segment/manifest.json') and
                m['frozen_base_manifest_sha256'] == BASE_HASH, 'Standalone source binding differs')
        expected = validate_provenance(root / 'segment', compact, base)
        require(set(compact['tensors']) == set(expected), 'Incomplete trained tensor inventory')
        for name, shape in expected.items():
            require(compact['tensors'][name]['shape'] == list(shape), 'Trained tensor shape differs')
        specs, mapping = union_inventory(base.manifest, compact)
        require(m['tensors'] == specs and m['aliases'] == base.manifest['aliases'] and m['depth_modes'] == ['gt'] and
                m['inference'] == compact['inference'] and m['segment_layout'] == compact['segment_layout'], 'Merged contract differs')
        expected_assets = {kind + '/' + n: item for kind, original in [('base', base.manifest), ('segment', compact)]
                           for n, item in original['files'].items() if n != 'model.safetensors'}
        for kind in ('base', 'segment'):
            for name in ('manifest.json', 'COMPLETE.json'):
                path = root / kind / name
                expected_assets[kind + '/' + name] = dict(bytes=path.stat().st_size, sha256=digest(path))
        require({n: i for n, i in m['files'].items() if n != 'model.safetensors'} == expected_assets, 'Changed companion asset inventory')
        actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
        require(actual == set(m['files']) | {'manifest.json'} | (set() if _unsealed else {'COMPLETE.json'}), 'Unexpected/missing standalone file')
        self.path = relative_file(root, 'model.safetensors')
        verify_merged_weights(self.path, m, _pace)
        self._reader = safe_open(self.path, framework='pt', device='cpu')
        base._reader = self._reader
        base.manifest = dict(base.manifest, tensors=specs)
        self.base, self.root, self.pack_root = base, base.root, root / 'segment'
        self.segment_manifest = compact
        self.manifest = self.standalone_manifest = m

    def tensor(self, name):
        key = 'bridge.' + name if name in adapter_shapes() else name
        return self._reader.get_tensor(key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('compact', 'frozen-base', 'out'): p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--expected-run-id', required=True); p.add_argument('--expected-step', type=int, required=True)
    p.add_argument('--materialize', action='store_true')
    p.add_argument('--io-mib-per-second', type=float, default=128)
    a = p.parse_args(); os.environ['CUDA_VISIBLE_DEVICES'] = ''; torch.set_num_threads(2)
    print(json.dumps(merge(a.compact, a.frozen_base, a.out, a.expected_run_id, a.expected_step,
        materialize=a.materialize, io_mib_per_second=a.io_mib_per_second), indent=2))


if __name__ == '__main__': main()
