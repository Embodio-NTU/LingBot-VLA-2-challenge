"""Transport/restore the canonical split state without resaving tensor payloads.

One immutable run_base plus one complete checkpoint is enough to reconstruct
training state. Frozen weights and the calibrated dataset remain explicit,
hash-pinned external prerequisites. This is not a standalone full-model bundle.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
from s1_elastic import CheckpointStore, atomic_json, fsync_dir
from s1_logic import sha256
from s1_split import FORMAT, STATE_FILES, read_state
from s1_split_v3 import FORMAT as V3_FORMAT

BASE_FILES = {'owner.json','base.json','run_policy.json','frozen_assets.json',
              'recovery_requirements.json','calibration_completion.json'}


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


def create_base(run, out, frozen_assets):
    store = CheckpointStore(run)
    if store.format not in (FORMAT,V3_FORMAT):
        raise ValueError('Only the reviewed split run is transportable here')
    base = json.loads((store.root/'base.json').read_text())
    # URIs are retrieval hints, never authority to weaken the actual loaded
    # tensor/base hashes. Reject credential-bearing URLs before any publication.
    from urllib.parse import urlsplit
    for name, item in frozen_assets.items():
        uri = urlsplit(item['uri'])
        digest = item['sha256']
        if uri.username or uri.password or uri.query or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid/credential-bearing frozen asset reference: '+name)
    if not frozen_assets:
        raise ValueError('Frozen asset references must be explicit')
    out = Path(out);out.mkdir(parents=True,exist_ok=False)
    for name in ('owner.json','base.json','run_policy.json'):
        copy_file(store.root/name,out/name)
    atomic_json(out/'frozen_assets.json', frozen_assets)
    atomic_json(out/'recovery_requirements.json', {
        'format':'port_external_dependencies_v1','frozen_weights_included':False,
        'dataset_included':False,'run_id':store.run_id,
        'frozen_loaded_weights_sha256':base['provenance']['frozen_loaded_weights_sha256'],
        'data_manifest':base['provenance']['data_manifest'],
        'prefix_manifest':base['provenance']['prefix_manifest'],
        'note':'Restore exact frozen assets/data and source before launching. Model-only adapter is not resumable.'})
    policy = base['provenance']['run_policy']
    calibration = Path(policy['calibration_receipt'])
    if sha256(calibration) != policy['calibration_receipt_sha256']:
        raise ValueError('Calibration receipt changed')
    copy_file(calibration,out/'calibration_completion.json')
    seal(out,'base_manifest.json','BASE_COMPLETE.json',
         {'format':'port_v2_shared_base_v1' if store.format==FORMAT else 'port_v3_shared_base_v1',
          'run_id':store.run_id,'base_sha256':sha256(store.root/'base.json')})
    verify_base(out)
    return out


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
            owner['format']!=(FORMAT if manifest['format']=='port_v2_shared_base_v1' else V3_FORMAT)
            or sha256(root/'base.json')!=manifest['base_sha256']):
        raise ValueError('Shared base identity mismatch')
    policy=read_metadata(root,'run_policy.json')
    if (policy!=base['provenance']['run_policy'] or
            sha256(root/'calibration_completion.json')!=policy['calibration_receipt_sha256']):
        raise ValueError('Shared calibration provenance mismatch')
    return manifest


def stage_checkpoint(run, checkpoint, out):
    store=CheckpointStore(run);manifest=store.verify(checkpoint)
    if store.format not in (FORMAT,V3_FORMAT):
        raise ValueError('Refuse legacy monolithic checkpoint transport')
    store.read_state(checkpoint)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    # Copy existing verified bytes. No reserialization changes checkpoint SHA.
    for name in (*manifest['files'], 'owner.json', 'manifest.json'):
        copy_file(Path(checkpoint)/name,out/name)
    copy_file(Path(checkpoint)/'COMPLETE.json',out/'COMPLETE.json')
    fsync_dir(out)
    return manifest


def verify_bundle(base, checkpoint):
    base=Path(base);checkpoint=Path(checkpoint);bm=verify_base(base)
    manifest=read_metadata(checkpoint,'manifest.json');marker=read_metadata(checkpoint,'COMPLETE.json')
    owner=read_metadata(checkpoint,'owner.json')
    expected_format=FORMAT if bm['format']=='port_v2_shared_base_v1' else V3_FORMAT
    if expected_format==V3_FORMAT:
        from s1_split_v3 import required_files
        required={*required_files(checkpoint),*(f'rng_{r}.pt' for r in range(manifest['world']))}
    else:required={*STATE_FILES,*(f'rng_{r}.pt' for r in range(manifest['world']))}
    if (manifest['format']!=expected_format or manifest['run_id']!=bm['run_id'] or
            manifest['base_sha256']!=bm['base_sha256'] or set(manifest['files'])!=required or
            not 1<=manifest['world']<=8 or
            any(manifest[k]!=owner[k] for k in ('format','run_id','step','world')) or
            marker['manifest_sha256']!=sha256(checkpoint/'manifest.json')):
        raise ValueError('Incomplete/incompatible resume bundle')
    verify_files(checkpoint,manifest['files'])
    if expected_format==V3_FORMAT:
        from s1_split_v3 import read_state as read_v3
        state=read_v3(checkpoint,manifest)
    else:state=read_state(checkpoint,manifest)
    return manifest,state


def restore(base, checkpoint, out):
    manifest,state=verify_bundle(base,checkpoint)
    base=Path(base);checkpoint=Path(checkpoint);out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    for name in ('owner.json','base.json','run_policy.json'):
        copy_file(base/name,out/name)
    pending=out/'.restore_pending';pending.mkdir()
    for name in (*manifest['files'],'owner.json','manifest.json','COMPLETE.json'):
        copy_file(checkpoint/name,pending/name)
    store=CheckpointStore(out);store.verify(pending)
    final=out/f"checkpoint_{manifest['step']:08d}"
    os.rename(pending,final);fsync_dir(out)
    atomic_json(out/'latest.json',{'name':final.name,'step':manifest['step']})
    store.read_state(final)
    return {'status':'RESUME_STATE_RESTORED_EXTERNAL_ASSETS_REQUIRED','run_id':store.run_id,
            'step':manifest['step'],'sample_cursor':state['sampler']['cursor'],
            'gain':state['inference']['gain'],'all_resume_state_included':True,
            'frozen_weights_included':False,'dataset_included':False,
            'manifest_sha256':sha256(final/'manifest.json')}


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('base');b.add_argument('--run',required=True);b.add_argument('--out',required=True);b.add_argument('--frozen-assets',required=True)
    s=sub.add_parser('checkpoint');s.add_argument('--run',required=True);s.add_argument('--checkpoint',required=True);s.add_argument('--out',required=True)
    r=sub.add_parser('restore');r.add_argument('--base',required=True);r.add_argument('--checkpoint',required=True);r.add_argument('--out',required=True)
    a=p.parse_args()
    if a.command=='base':result=str(create_base(a.run,a.out,json.loads(Path(a.frozen_assets).read_text())))
    elif a.command=='checkpoint':result=stage_checkpoint(a.run,a.checkpoint,a.out)
    else:result=restore(a.base,a.checkpoint,a.out)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
