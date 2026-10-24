"""Copy a completed Drive transport package to local disk using only stdlib.

Run on a CPU runtime with Drive already mounted. This requests no authorization,
downloads no dependencies, changes no Drive files and initializes no GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import uuid


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(path.read_text(), object_pairs_hook=unique)


def relative(root, name):
    p = PurePosixPath(name)
    require(bool(p.parts) and not p.is_absolute() and p.as_posix() == name
            and all(x not in ('.', '..') for x in p.parts), 'Unsafe package path')
    target = root.joinpath(*p.parts)
    require(not any(q.is_symlink() for q in (target, *target.parents)), 'Symlink path')
    return target


def digest(path, output=None):
    h = hashlib.sha256()
    size = 0
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(block)
            size += len(block)
            if output:
                output.write(block)
    return dict(bytes=size, sha256=h.hexdigest())


def check_record(path, record):
    got = digest(path)
    require(got['bytes'] == record['bytes'] and got['sha256'] == record['sha256'],
            'Transport file hash/size mismatch: ' + path.name)
    return got


def stage(source, output, expected_weights, expected_manifest):
    source, output = source.absolute(), output.absolute()
    require(not output.exists() and not output.is_symlink(), 'Output already exists')
    require(not output.is_relative_to(source), 'Output must be outside Drive source')
    marker = read_json(relative(source, 'UPLOAD_COMPLETE.json'))
    require(marker['status'] == 'PASS_REMOTE_SIZE_MD5_LOCAL_SHA256', 'Upload incomplete')
    require(marker['package_manifest_sha256'] == expected_manifest, 'Wrong package identity')
    require(set(marker['files']) == {'model.safetensors', 'companion_assets.tar.gz', 'TRANSFER_MANIFEST.json'},
            'Unexpected transport inventory')
    transfer_path = relative(source, 'TRANSFER_MANIFEST.json')
    check_record(transfer_path, marker['files']['TRANSFER_MANIFEST.json'])
    transfer = read_json(transfer_path)
    require(transfer['format'] == 'lingbot_full_transport_v1'
            and transfer['package_manifest_sha256'] == expected_manifest, 'Wrong transport schema')
    require(set(transfer['files']) == {'model.safetensors', 'companion_assets.tar.gz'}, 'Wrong payload inventory')
    for name, record in transfer['files'].items():
        require(record == marker['files'][name], 'Mixed transport manifests')
    weight_record = transfer['files']['model.safetensors']
    require(weight_record['sha256'] == expected_weights, 'Wrong weights identity')
    require(0 < transfer['files']['companion_assets.tar.gz']['bytes'] <= 512 * 1024**2,
            'Unexpected companion archive size')
    output.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(output.parent).free >= int(weight_record['bytes'] * 1.05) + 1024**3,
            'Insufficient local disk space')
    pending = output.with_name(output.name + '.pending-' + uuid.uuid4().hex)
    pending.mkdir()
    archive = pending / 'transport-companions.tar.gz'
    with archive.open('xb') as stream:
        got = digest(relative(source, 'companion_assets.tar.gz'), stream)
    record = transfer['files']['companion_assets.tar.gz']
    require(got['sha256'] == record['sha256'] and got['bytes'] == record['bytes'], 'Companion copy mismatch')
    with tarfile.open(archive, 'r:gz') as tf:
        members = tf.getmembers()
        require(len(members) <= 10000 and sum(m.size for m in members) <= 512 * 1024**2,
                'Companion archive exceeds bounds')
        seen = set()
        for member in members:
            require(member.isfile() and not member.issparse() and member.name not in seen
                    and member.name not in ('model.safetensors', archive.name), 'Unsafe archive member')
            seen.add(member.name)
            target = relative(pending, member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
    archive.unlink()  # Only our newly copied temporary transport archive.
    manifest_path = pending / 'manifest.json'
    require(digest(manifest_path)['sha256'] == expected_manifest, 'Package manifest mismatch')
    require(read_json(pending / 'COMPLETE.json')['manifest_sha256'] == expected_manifest, 'Package incomplete')
    manifest = read_json(manifest_path)
    require(manifest['files']['model.safetensors']['sha256'] == expected_weights
            and manifest['files']['model.safetensors']['bytes'] == weight_record['bytes'], 'Weights record mismatch')
    print('COPYING_WEIGHTS_CPU', weight_record['bytes'], flush=True)
    with (pending / 'model.safetensors').open('xb') as stream:
        got = digest(relative(source, 'model.safetensors'), stream)
    require(got['sha256'] == expected_weights and got['bytes'] == weight_record['bytes'], 'Weights copy mismatch')
    expected = set(manifest['files']) | {'manifest.json', 'COMPLETE.json'}
    require({p.relative_to(pending).as_posix() for p in pending.rglob('*') if p.is_file()} == expected,
            'Extracted package inventory differs')
    for name, record in manifest['files'].items():
        if name != 'model.safetensors':
            check_record(relative(pending, name), record)
    require(not output.exists(), 'Output appeared during staging')
    pending.rename(output)
    return dict(status='PASS_CPU_STAGED_HASHES_NOT_MODEL_RELOAD', checkpoint=str(output),
                weights_sha256=expected_weights, manifest_sha256=expected_manifest,
                gpu_count=0, expert_attempts=0, policy_episodes=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--expected-weights-sha256', required=True)
    p.add_argument('--expected-manifest-sha256', required=True)
    args = p.parse_args()
    print(json.dumps(stage(args.source, args.out, args.expected_weights_sha256,
                           args.expected_manifest_sha256), indent=2))


if __name__ == '__main__':
    main()
