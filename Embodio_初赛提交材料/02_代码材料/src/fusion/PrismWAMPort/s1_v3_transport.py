"""Local V3 model-only staging/verification for the compact exporter.

No network upload or optimizer/RNG copying. The separately supplied shared
run_base and frozen bundle remain required historical export assets.
Helpers are retained from tool commit bd0e958 with their checks unchanged.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
from s1_elastic import CheckpointStore, atomic_json
from s1_logic import sha256
from s1_split import FORMAT as V2_FORMAT
from s1_split_v3 import FORMAT, INDEX
V3_FORMAT = FORMAT
BASE_FILES = {'owner.json', 'base.json', 'run_policy.json', 'frozen_assets.json',
              'recovery_requirements.json', 'calibration_completion.json'}
PACKAGE_FORMAT = 'port_v3_inference_shards_v1'
MARKER = 'INFERENCE_COMPLETE.json'
MAX_MODEL_BYTES = 20 * 1024**3


def read_metadata(root, name):
    path = Path(root)/name
    if path.is_symlink():
        raise ValueError('Symlink metadata: '+name)
    return json.loads(path.read_text())


def copy_file(source, destination):
    with Path(source).open('rb') as src, Path(destination).open('xb') as dst:
        shutil.copyfileobj(src,dst,8*1024*1024);dst.flush();os.fsync(dst.fileno())


def verify_files(root, files):
    for name, item in files.items():
        if Path(name).name != name:
            raise ValueError('Unsafe bundle filename')
        path = root/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError('Bundle payload mismatch: '+name)


def seal(root, manifest_name, marker_name, metadata):
    files = {p.name: {'bytes':p.stat().st_size, 'sha256':sha256(p)}
             for p in sorted(root.iterdir()) if p.is_file()}
    atomic_json(root/manifest_name, dict(metadata, files=files))
    atomic_json(root/marker_name, {'manifest_sha256':sha256(root/manifest_name)})


def verify_base(root):
    root = Path(root)
    manifest = read_metadata(root,'base_manifest.json')
    marker = read_metadata(root,'BASE_COMPLETE.json')
    if (manifest['format'] not in ('port_v2_shared_base_v1','port_v3_shared_base_v1') or set(manifest['files'])!=BASE_FILES or
            marker['manifest_sha256']!=sha256(root/'base_manifest.json')):
        raise ValueError('Incomplete shared base')
    verify_files(root,manifest['files'])
    base = json.loads((root/'base.json').read_text());owner=json.loads((root/'owner.json').read_text())
    if (base['run_id']!=owner['run_id'] or base['run_id']!=manifest['run_id'] or
            owner['format']!=(V2_FORMAT if manifest['format']=='port_v2_shared_base_v1' else V3_FORMAT)
            or sha256(root/'base.json')!=manifest['base_sha256']):
        raise ValueError('Shared base identity mismatch')
    policy=read_metadata(root,'run_policy.json')
    if (policy!=base['provenance']['run_policy'] or
            sha256(root/'calibration_completion.json')!=policy['calibration_receipt_sha256']):
        raise ValueError('Shared calibration provenance mismatch')
    return manifest


def stage(run,checkpoint,out):
    store=CheckpointStore(run);manifest=store.verify(checkpoint)
    if store.format!=FORMAT:raise ValueError('Require full-prefix v3 sharded source')
    checkpoint=Path(checkpoint);out=Path(out)
    index=json.loads((checkpoint/INDEX).read_text())
    out.mkdir(parents=True,exist_ok=False)
    for name in [INDEX,'runtime.pt',*index['model']['files']]:
        # Copy verified immutable bytes; never serialize or quantize model values.
        copy_file(checkpoint/name,out/name)
    copy_file(checkpoint/'manifest.json',out/'source_checkpoint_manifest.json')
    copy_file(checkpoint/'COMPLETE.json',out/'source_checkpoint_COMPLETE.json')
    seal(out,'inference_manifest.json',MARKER,{'format':PACKAGE_FORMAT,'run_id':store.run_id,
        'step':manifest['step'],'source_checkpoint':checkpoint.name,'base_sha256':manifest['base_sha256'],
        'all_model_masters_included':True,'optimizer_included':False,'rank_rng_included':False,
        'exact_training_resume':False,'recovery':'Inference reconstruction only. Exact resume requires local Adam and rank RNG shards.'})
    return json.loads((out/'inference_manifest.json').read_text())


def verify(base,package):
    base=Path(base);package=Path(package);bm=verify_base(base)
    manifest=json.loads((package/'inference_manifest.json').read_text());marker=json.loads((package/MARKER).read_text())
    if (bm['format']!='port_v3_shared_base_v1' or manifest['format']!=PACKAGE_FORMAT
            or manifest['run_id']!=bm['run_id'] or manifest['base_sha256']!=bm['base_sha256']
            or marker['manifest_sha256']!=sha256(package/'inference_manifest.json')
            or manifest['exact_training_resume'] or manifest['optimizer_included'] or manifest['rank_rng_included']
            or not manifest['all_model_masters_included']):
        raise ValueError('Inference package identity/type mismatch')
    verify_files(package,manifest['files'])
    source=json.loads((package/'source_checkpoint_manifest.json').read_text())
    complete=json.loads((package/'source_checkpoint_COMPLETE.json').read_text())
    index=json.loads((package/INDEX).read_text())
    required={INDEX,'runtime.pt','source_checkpoint_manifest.json','source_checkpoint_COMPLETE.json',*index['model']['files']}
    if set(manifest['files'])!=required or set(p.name for p in package.iterdir())!=required|{'inference_manifest.json',MARKER}:
        raise ValueError('Unexpected inference payload; optimizer uploads prohibited')
    if (source['format']!=FORMAT or source['run_id']!=bm['run_id'] or source['step']!=manifest['step']
            or source['base_sha256']!=bm['base_sha256'] or complete['manifest_sha256']!=sha256(package/'source_checkpoint_manifest.json')):
        raise ValueError('Source checkpoint binding mismatch')
    for name in (INDEX,'runtime.pt',*index['model']['files']):
        if manifest['files'][name]!=source['files'][name]:raise ValueError('Model shard changed from local checkpoint')
    if sum(x['bytes'] for x in manifest['files'].values())>MAX_MODEL_BYTES:
        raise ValueError('Unexpected inference size; refuse full resume payload')
    return manifest,source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    stage_parser = sub.add_parser('stage')
    for name in ('run', 'checkpoint', 'out'):
        stage_parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.run, args.checkpoint, args.out), indent=2))


if __name__ == '__main__':
    main()
