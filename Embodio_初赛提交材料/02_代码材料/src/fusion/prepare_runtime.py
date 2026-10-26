#!/usr/bin/env python3
"""Assemble a new runtime from this submission and explicit external assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import importlib.util

HERE = Path(__file__).resolve().parent
CODE = HERE.parent.parent

spec = importlib.util.spec_from_file_location('fusion_training_identity', HERE/'training_identity.py')
identity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(identity)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(output, weights, prefix, decoder=None, clean=None, verify=False):
    output, weights, prefix = [Path(p).expanduser().resolve() for p in (output, weights, prefix)]
    if output.exists():
        raise FileExistsError('Use a new runtime directory: ' + str(output))
    if output.is_relative_to(CODE.parent):
        raise ValueError('Runtime must be outside the submission package')
    assets = json.loads((CODE/'assets/prism_fusion.manifest.json').read_text())
    for rel, spec in assets['files'].items():
        p = weights/rel
        if not p.is_file() or p.stat().st_size != spec['bytes']:
            raise ValueError('Missing/wrong-size frozen asset: ' + str(p))
        if verify and digest(p) != spec['sha256']:
            raise ValueError('Frozen asset SHA256 mismatch: ' + rel)
    manifest = json.loads((prefix/'manifest.json').read_text())
    identity.check_prefix(manifest)
    if manifest.get('format') != 'lingbot10500_prefix_bf16_v1' or len(manifest['retained']) != 726:
        raise ValueError('Expected the full 726-tensor LingBot step-10500 prefix export')
    for record in manifest['retained']:
        p = Path(record['file'])
        if p.is_absolute() or '..' in p.parts or not (prefix/p).is_file():
            raise ValueError('Missing/invalid prefix tensor file')
    decoder = Path(decoder).expanduser().resolve() if decoder else None
    clean = Path(clean).expanduser().resolve() if clean else None
    if decoder and not (decoder/'XPolicyLab/utils/process_data.py').is_file():
        raise ValueError('Decoder root must contain XPolicyLab/utils/process_data.py')
    if clean and not (clean/'extracted').is_dir():
        raise ValueError('Clean root must contain extracted/<task>/aloha-agilex_clean_50')
    output.mkdir(parents=True, exist_ok=False)
    for name in ('PrismWAMPort', 'PrismWAM', 'reference', 'Augmentation'):
        shutil.copytree(HERE/name, output/name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (output/'weights').symlink_to(weights, target_is_directory=True)
    (output/'prefix10500').symlink_to(prefix, target_is_directory=True)
    if decoder:
        (output/'reference/robotwin').symlink_to(decoder, target_is_directory=True)
    if clean:
        (output/'data').mkdir()
        (output/'data/official_clean').symlink_to(clean, target_is_directory=True)
    receipt = dict(source='submission/src/fusion', frozen_assets_sha256_checked=verify,
                   prefix_manifest_sha256=digest(prefix/'manifest.json'),
                   prefix_tensor_hashes_checked_by_loader=True,
                   training_data_attached=bool(clean), decoder_attached=bool(decoder))
    (output/'runtime.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'weights', 'prefix'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--decoder-root')
    p.add_argument('--clean-root')
    p.add_argument('--verify-assets', action='store_true', help='Stream SHA256 over all frozen assets')
    a = p.parse_args()
    print(json.dumps(prepare(a.output, a.weights, a.prefix, a.decoder_root, a.clean_root, a.verify_assets)))


if __name__ == '__main__':
    main()
