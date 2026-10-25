"""Single compact safetensors container; opaque tensor copy, embedded text assets.

Standard-library codec. No pickle loading, uploads, model construction or GPU.
FP32 input is required by default. Explicit preserve-forward keeps an existing
forward export unchanged; this tool never casts or reconstructs FP32 masters.
"""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

FORMAT = 'lingbot_prism_single_segment_v1'
SOURCE_FORMAT = 'lingbot_prism_segment_inference_v1'
SOURCE_SCHEMA = 'port_v3_split_resume_v1'
CHUNK = 1024 * 1024
MAX_HEADER = 32 * 1024**2
ASSETS = {'manifest.json', 'COMPLETE.json', 'code/adapter.py', 'code/prefix.py', 'code/s1_port.py',
          *('provenance/' + n for n in ('base.json', 'checkpoint_manifest.json', 'checkpoint_COMPLETE.json',
            'inference_manifest.json', 'INFERENCE_COMPLETE.json', 'state_index.json'))}


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(data): return hashlib.sha256(data).hexdigest()


def parse(data):
    def unique(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate metadata key'); result[key] = value
        return result
    def invalid(value): raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def encode(value): return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def ordinary(path):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'Symlink path rejected')
    return path


def digest_ok(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_contract(m, *, run_id, step, base_digest=None):
    require(m['format'] == SOURCE_FORMAT and m['source_schema'] == SOURCE_SCHEMA, 'Unsupported source schema')
    require(type(m['step']) is int and m['step'] >= 0 and (m['run_id'], m['step']) == (run_id, step), 'Wrong run/step')
    require(all(m[k] is False for k in ('optimizer_included', 'rng_included', 'exact_training_resume', 'standalone')),
            'Not a compact inference-only contract')
    require(m['exact_source_cast_verified'] is True and m['storage_precision'] in ('masters', 'forward'), 'Unknown precision/provenance')
    require(digest_ok(m['frozen_base_manifest_sha256']) and
            (base_digest is None or m['frozen_base_manifest_sha256'] == base_digest), 'Wrong frozen-base digest')
    require(digest_ok(m['source_checkpoint_manifest_sha256']), 'Missing source provenance')
    for key in ('training_commit', 'architecture_commit'):
        require(isinstance(m[key], str) and len(m[key]) == 40 and all(c in '0123456789abcdef' for c in m[key]), 'Missing source commit')
    cfg, saved = m['config'], m['inference']
    require(cfg['topology'] == saved['topology'] == 'segment_residual_v3' and cfg['prefix_trainable'] is True and
            cfg['segment_rank'] == saved['segment_rank'] == 8, 'Wrong config/topology/rank')
    require(saved['schedule_update'] == step and saved['gain_semantics'] == 'checkpoint_boundary_next_update', 'Wrong gain position')
    require(type(saved['anchor_action_scale']) in (int, float) and math.isfinite(saved['anchor_action_scale']) and
            saved['anchor_action_scale'] >= 0, 'Invalid saved anchor scale')
    require(type(saved['gain']) in (int, float) and math.isfinite(saved['gain']) and 0 <= saved['gain'] <= 1 and
            type(saved['gate_offset']) in (int, float) and math.isfinite(saved['gate_offset']) and
            saved['gate_offset'] >= 0 and saved['gate_offset'] == cfg['gate_offset'], 'Invalid saved gains/offset')
    require(m['segment_layout'] == [72, [['current_depth', 8], ['future_depth', 8]]], 'Wrong V3 segment layout')
    require(m['tensors'] and all(isinstance(n, str) and n != '__metadata__' for n in m['tensors']), 'Empty/invalid tensor inventory')


def validate_assets(assets, *, run_id, step, base_digest=None):
    require(set(assets) == ASSETS and all(isinstance(v, str) for v in assets.values()), 'Missing/foreign embedded assets')
    require(sum(len(v.encode('utf-8')) for v in assets.values()) <= 8 * 1024**2, 'Embedded assets too large')
    m = parse(assets['manifest.json'])
    require(parse(assets['COMPLETE.json']) == {'manifest_sha256': sha(assets['manifest.json'].encode())}, 'Source completion mismatch')
    validate_contract(m, run_id=run_id, step=step, base_digest=base_digest)
    require(set(m['files']) == (ASSETS - {'manifest.json', 'COMPLETE.json'}) | {'model.safetensors'}, 'Wrong source asset inventory')
    for name in ASSETS - {'manifest.json', 'COMPLETE.json'}:
        data = assets[name].encode('utf-8'); spec = m['files'][name]
        require(len(data) == spec['bytes'] and sha(data) == spec['sha256'], 'Embedded asset checksum differs: ' + name)
    from segment_contract import SOURCE_HASHES, check_inference
    for name, digest in SOURCE_HASHES.items():
        require(sha(assets['code/' + name].encode()) == digest, 'Foreign embedded runtime source: ' + name)
    check_inference(m['inference'], m['config'], step, assets['code/s1_port.py'])
    source = parse(assets['provenance/checkpoint_manifest.json'])
    require(sha(assets['provenance/checkpoint_manifest.json'].encode()) == m['source_checkpoint_manifest_sha256'] ==
            parse(assets['provenance/checkpoint_COMPLETE.json'])['manifest_sha256'], 'Source checkpoint binding differs')
    require(source['run_id'] == run_id and source['step'] == step and source['format'] == SOURCE_SCHEMA and
            source['base_sha256'] == sha(assets['provenance/base.json'].encode()), 'Source run/base differs')
    base = parse(assets['provenance/base.json'])
    require(base['format'] == SOURCE_SCHEMA and base['run_id'] == run_id and
            base['provenance']['config'] == m['config'], 'Embedded config differs from source')
    transport = parse(assets['provenance/inference_manifest.json'])
    require(sha(assets['provenance/inference_manifest.json'].encode()) ==
            parse(assets['provenance/INFERENCE_COMPLETE.json'])['manifest_sha256'] and
            transport['format'] == 'port_v3_inference_shards_v1' and
            (transport['run_id'], transport['step'], transport['base_sha256']) == (run_id, step, source['base_sha256']) and
            transport['all_model_masters_included'] is True and
            all(transport[k] is False for k in ('optimizer_included', 'rank_rng_included', 'exact_training_resume')),
            'Transport identity/completion differs')
    index = parse(assets['provenance/state_index.json'])
    require(sha(assets['provenance/state_index.json'].encode()) == source['files']['state_index.json']['sha256'] and
            index['format'] == SOURCE_SCHEMA and set(index['model']['tensors']) == set(m['tensors']), 'Missing/mismatched source tensor inventory')
    for name, spec in index['model']['tensors'].items():
        require(spec['dtype'] == 'torch.float32' and spec['shape'] == m['tensors'][name]['shape'], 'Source master shape/dtype differs')
    return m


def header(raw):
    prefix = raw.read(8); require(len(prefix) == 8, 'Truncated safetensors header')
    size = struct.unpack('<Q', prefix)[0]
    require(0 < size <= MAX_HEADER and size % 8 == 0, 'Invalid safetensors header size')
    data = raw.read(size); require(len(data) == size, 'Truncated safetensors metadata')
    parsed = parse(data); require(isinstance(parsed, dict), 'Malformed safetensors header')
    return parsed, prefix + data


def validate_tensor_header(h, m):
    require(set(h) - {'__metadata__'} == set(m['tensors']), 'Tensor key inventory differs')
    for name in m['tensors']:
        entry = h[name]
        require(isinstance(entry, dict) and isinstance(entry.get('data_offsets'), list) and len(entry['data_offsets']) == 2 and
                all(type(x) is int and x >= 0 for x in entry['data_offsets']), 'Malformed tensor offsets')
    end = 0
    for name, item in sorted(m['tensors'].items(), key=lambda pair: h[pair[0]]['data_offsets'][0]):
        entry = h[name]; shape = item['shape']; dtype = item['dtype']
        expected_dtype = 'F32' if m['storage_precision'] == 'masters' or name.endswith('.gate') else 'BF16'
        require(dtype == expected_dtype and isinstance(shape, list) and all(type(x) is int and x >= 0 for x in shape), 'Wrong tensor dtype/shape')
        size = math.prod(shape) * (4 if dtype == 'F32' else 2)
        require(set(entry) == {'dtype', 'shape', 'data_offsets'} and entry['dtype'] == dtype and entry['shape'] == shape and
                entry['data_offsets'] == [end, end + size] and type(item['bytes']) is int and item['bytes'] == size and
                digest_ok(item['sha256']), 'Wrong tensor offsets/spec')
        end += size
    return end


def finite(block, dtype):
    # Bit tests work without tensor libraries and preserve signed zero/subnormals.
    bits = array.array('I' if dtype == 'F32' else 'H'); bits.frombytes(block)
    if sys.byteorder != 'little': bits.byteswap()
    mask = 0x7f800000 if dtype == 'F32' else 0x7f80
    require(all((value & mask) != mask for value in bits), 'Nonfinite tensor payload')


def scan(raw, h, m, hashes, sink=None):
    for name in sorted(m['tensors'], key=lambda n: h[n]['data_offsets'][0]):
        item = m['tensors'][name]; left = item['bytes']; digest = hashlib.sha256()
        while left:
            block = raw.read(min(CHUNK, left)); require(block, 'Truncated tensor payload')
            require(len(block) % (4 if item['dtype'] == 'F32' else 2) == 0, 'Truncated tensor element')
            finite(block, item['dtype']); digest.update(block)
            for value in hashes: value.update(block)
            if sink is not None: sink.write(block)
            left -= len(block)
        require(digest.hexdigest() == item['sha256'], 'Tensor checksum differs: ' + name)
    require(raw.read(1) == b'', 'Trailing tensor data')


def single_metadata(path, *, run_id, step, base_digest=None):
    path = ordinary(path)
    with path.open('rb') as raw: h, prefix = header(raw)
    meta = h.get('__metadata__')
    require(isinstance(meta, dict) and set(meta) == {'format', 'bundle_json'} and meta['format'] == FORMAT and
            isinstance(meta['bundle_json'], str), 'Unknown single-file schema')
    bundle = parse(meta['bundle_json'])
    require(isinstance(bundle, dict) and set(bundle) == {'assets', 'source_header'} and
            isinstance(bundle['assets'], dict) and isinstance(bundle['source_header'], str), 'Malformed embedded bundle')
    m = validate_assets(bundle['assets'], run_id=run_id, step=step, base_digest=base_digest)
    old_data = bundle['source_header'].encode('utf-8'); old = parse(old_data)
    require(old['__metadata__'] == {'format': SOURCE_FORMAT}, 'Wrong source weights schema')
    require(len(old_data) % 8 == 0 and {k: v for k, v in old.items() if k != '__metadata__'} ==
            {k: v for k, v in h.items() if k != '__metadata__'}, 'Source tensor header changed')
    size = validate_tensor_header(h, m)
    require(path.stat().st_size == len(prefix) + size and
            m['files']['model.safetensors']['bytes'] == 8 + len(old_data) + size, 'Single-file size differs')
    return m, bundle, h, prefix


def verify(path, *, run_id, step, base_digest=None):
    m, bundle, h, prefix = single_metadata(path, run_id=run_id, step=step, base_digest=base_digest)
    old = bundle['source_header'].encode('utf-8')
    source_hash = hashlib.sha256(struct.pack('<Q', len(old)) + old); file_hash = hashlib.sha256(prefix)
    with Path(path).open('rb') as raw:
        raw.seek(len(prefix)); scan(raw, h, m, (source_hash, file_hash))
    require(source_hash.hexdigest() == m['files']['model.safetensors']['sha256'], 'Exact source-weight reconstruction differs')
    return dict(format=FORMAT, run_id=run_id, step=step, storage_precision=m['storage_precision'],
                bytes=Path(path).stat().st_size, sha256=file_hash.hexdigest(), tensors=len(m['tensors']),
                source_manifest_sha256=sha(bundle['assets']['manifest.json'].encode()),
                frozen_base_manifest_sha256=m['frozen_base_manifest_sha256'], exact_training_resume=False)


def export(source, output, *, run_id, step, preserve_forward=False):
    source, output = ordinary(source), ordinary(output)
    require(not output.exists() and not output.is_relative_to(source), 'Output must be new and outside source package')
    actual = {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
    require(actual == ASSETS | {'model.safetensors'}, 'Incomplete/extra compact package files')
    assets = {}
    for name in ASSETS:
        path = ordinary(source / name); require(path.stat().st_size <= 8 * 1024**2, 'Oversized source asset')
        assets[name] = path.read_bytes().decode('utf-8')
    m = validate_assets(assets, run_id=run_id, step=step)
    require(m['storage_precision'] == 'masters' or preserve_forward, 'FP32 masters required by default; existing BF16 needs explicit --preserve-forward')
    path = ordinary(source / 'model.safetensors')
    with path.open('rb') as raw:
        h, old_prefix = header(raw); require(h['__metadata__'] == {'format': SOURCE_FORMAT}, 'Wrong source weights format')
        size = validate_tensor_header(h, m)
        require(path.stat().st_size == len(old_prefix) + size == m['files']['model.safetensors']['bytes'], 'Source weights size differs')
        new = dict(h, __metadata__={'format': FORMAT, 'bundle_json': encode(dict(assets=assets,
                                      source_header=old_prefix[8:].decode('utf-8'))).decode('utf-8')})
        encoded = encode(new); encoded += b' ' * (-len(encoded) % 8)
        require(len(encoded) <= MAX_HEADER, 'Single-file metadata too large')
        new_prefix = struct.pack('<Q', len(encoded)) + encoded
        require(shutil.disk_usage(output.parent).free >= len(new_prefix) + size + 1024**2, 'Insufficient export space')
        fd, tmp_name = tempfile.mkstemp(prefix='.single-compact-', dir=output.parent); tmp = Path(tmp_name)
        try:
            source_hash = hashlib.sha256(old_prefix)
            with os.fdopen(fd, 'wb') as dest:
                dest.write(new_prefix); scan(raw, h, m, (source_hash,), dest)
                require(source_hash.hexdigest() == m['files']['model.safetensors']['sha256'], 'Source weights checksum differs')
                dest.flush(); os.fsync(dest.fileno())
            result = verify(tmp, run_id=run_id, step=step)
            os.link(tmp, output)  # no-clobber atomic publication after strict reload
            return result
        finally: tmp.unlink()


def materialize_assets(bundle):
    """Small text assets only; caller must apply production source hash allowlists."""
    require(set(bundle['assets']) == ASSETS, 'Foreign asset path')
    owner = tempfile.TemporaryDirectory(prefix='single-compact-assets-')
    root = Path(owner.name)
    for name, text in bundle['assets'].items():
        path = root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(text.encode('utf-8'))
    return owner, root


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    for mode in ('export', 'verify'):
        a = sub.add_parser(mode); a.add_argument('--expected-run-id', required=True); a.add_argument('--expected-step', type=int, required=True)
        if mode == 'export':
            a.add_argument('--source', type=Path, required=True); a.add_argument('--out', type=Path, required=True)
            a.add_argument('--preserve-forward', action='store_true')
        else: a.add_argument('--checkpoint', type=Path, required=True)
    a = p.parse_args(); identity = dict(run_id=a.expected_run_id, step=a.expected_step)
    result = export(a.source, a.out, preserve_forward=a.preserve_forward, **identity) if a.command == 'export' else verify(a.checkpoint, **identity)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__': main()
