#!/usr/bin/env python3
"""CPU staging and explicit launch for the tested checkpoint-500 GT-depth setup.

Never allocates a runtime, mounts Drive, changes credentials, or releases a GPU.
The compiled deployment is deliberately restricted to /content/prism_eval_s15.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMON = REPO / 'PrismWAMPort/evaluation'
GT = COMMON / 'c2r500_gt'
ROOT = Path('/content/prism_eval_s15')
ADAPTER = '7304d9a5763502ced33698b2307cc5e18f4a48611d4fd4649a1e2d66d8a469a3'
ENV_ORDER = ['cpu_environment_bundle.tar.gz', 'eval_wrapper_overlay.tar',
             'evaluation_environment_patch_v1.tar.gz', 'evaluation_wrapper_patch_v2.tar.gz',
             'evaluation_followup_patch_v3.tar.gz', 'prefix10500.tar']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def verify_file(path, item):
    if not path.is_file() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
        raise ValueError(f'Missing or mismatched file: {path}')


def copy_verified(source, destination, item):
    if destination.exists():
        verify_file(destination, item)
        return
    verify_file(source, item)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + '.pending')
    shutil.copyfile(source, tmp)
    verify_file(tmp, item)
    tmp.replace(destination)


def snapshot_files(directory):
    marker = json.loads((directory / 'COMPLETE.json').read_text())
    manifest_path = directory / 'snapshot_manifest.json'
    if digest(manifest_path) != marker['snapshot_manifest_sha256']:
        raise ValueError('Snapshot completion marker mismatch')
    manifest = json.loads(manifest_path.read_text())
    for name, item in manifest['files'].items():
        if Path(name).name != name:
            raise ValueError('Unsafe snapshot path')
        verify_file(directory / name, item)
    if digest(directory / 'adapter_model.pt') != ADAPTER:
        raise ValueError('This package requires the exact step-500 adapter')
    if json.loads((directory / 'provenance.json').read_text())['optimizer_step'] != 500:
        raise ValueError('Wrong checkpoint step')
    return list(manifest['files']) + ['snapshot_manifest.json', 'COMPLETE.json']


def stage_private(a):
    for item in json.loads((HERE / 'private_assets.json').read_text())['files']:
        copy_verified(a.private_dir / item['file'], a.cache / 'private' / item['file'], item)
        print('VERIFIED', item['file'], flush=True)
    names = snapshot_files(a.snapshot_dir)
    target = a.cache / 'snapshot500'
    target.mkdir(parents=True, exist_ok=True)
    for name in set(names):
        source = a.snapshot_dir / name
        copy_verified(source, target / name, {'bytes': source.stat().st_size, 'sha256': digest(source)})
    snapshot_files(target)
    atomic(a.cache / 'private_ready.json', {'status': 'PASS', 'adapter_sha256': ADAPTER})


def stage_public(a):
    # Pinned public inputs; account authentication is neither needed nor copied.
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
    from huggingface_hub import hf_hub_download
    manifest = json.loads((HERE / 'frozen_assets500.json').read_text())
    def download(pair):
        repo, item = pair
        target = a.cache / 'weights' / repo['repo'] / item['file']
        if not target.exists():
            target = Path(hf_hub_download(repo_id=repo['repo'], filename=item['file'],
                revision=repo['revision'], repo_type='dataset' if repo['repo'] == 'TianxingChen/RoboTwin2.0' else 'model',
                local_dir=a.cache / 'weights' / repo['repo'], token=False))
        verify_file(target, item)
        print('VERIFIED', repo['repo'], item['file'], flush=True)
        return {'repo': repo['repo'], 'revision': repo['revision'], **item}
    pairs = [(repo, item) for repo in manifest for item in repo['files']]
    pairs.sort(key=lambda p: p[1]['bytes'], reverse=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(download, pairs))
    atomic(a.cache / 'public_ready.json', {'status': 'PASS', 'files': rows})


def restore(a):
    # Never overlay an active evaluation, baseline environment, or partial attempt.
    if ROOT.exists():
        raise RuntimeError(f'{ROOT} already exists; preserve it and use a fresh runtime')
    private = json.loads((HERE / 'private_assets.json').read_text())['files']
    for item in private:
        verify_file(a.cache / 'private' / item['file'], item)
    snapshot_files(a.cache / 'snapshot500')
    for repo in json.loads((HERE / 'frozen_assets500.json').read_text()):
        for item in repo['files']:
            verify_file(a.cache / 'weights' / repo['repo'] / item['file'], item)
    if shutil.disk_usage(ROOT.parent).free < 45 * 1024**3:
        raise RuntimeError('Need at least 45 GiB free beyond the cached archives/assets')
    ROOT.mkdir()
    (ROOT / 'logs').mkdir(exist_ok=True)
    for name in ENV_ORDER:
        # Only exact, pre-hashed team archives reach extraction. Environments
        # contain interpreter/library links and are tied to this absolute root.
        subprocess.run(['tar', '-xf', str(a.cache / 'private' / name), '-C', str(ROOT)], check=True)
    weights = ROOT / 'weights'
    weights.mkdir(exist_ok=True)
    # Link individual files without overwriting different restored inputs.
    for repo in json.loads((HERE / 'frozen_assets500.json').read_text()):
        for item in repo['files']:
            src = a.cache / 'weights' / repo['repo'] / item['file']
            dst = weights / repo['repo'] / item['file']
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                verify_file(dst, item)
            else:
                dst.symlink_to(src.resolve())
    shutil.copytree(a.cache / 'snapshot500', ROOT / 'snapshot500')
    # Keep checkpoint-pinned source verification; no relaxed/non-strict loading.
    shutil.copytree(REPO / 'PrismWAMPort', ROOT / 'PrismWAMPort', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ['gpu_render_preflight.py', 'verify_snapshot.py']:
        shutil.copy2(COMMON / name, ROOT / name)
    for path in GT.iterdir():
        if path.suffix in ('.py', '.json'):
            shutil.copy2(path, ROOT / path.name)
    shutil.copy2(HERE / 'frozen_assets500.json', ROOT / 'frozen_assets500.json')
    for name in ('embodiments', 'objects', 'background_texture'):
        with zipfile.ZipFile(weights / 'TianxingChen/RoboTwin2.0' / f'{name}.zip') as archive:
            if any(Path(x.filename).is_absolute() or '..' in Path(x.filename).parts for x in archive.infolist()):
                raise ValueError('Unsafe simulator archive member')
            archive.extractall(ROOT / 'robotwin/assets')
    subprocess.run([str(ROOT / 'sim-env/bin/python'), 'script/update_embodiment_config_path.py'],
                   cwd=ROOT / 'robotwin', check=True)
    subprocess.run([str(ROOT / 'env/bin/python'), str(ROOT / 'verify_snapshot.py'), str(ROOT / 'snapshot500'),
                    '--source', str(ROOT / 'PrismWAMPort'), '--output', str(ROOT / 'snapshot500_verified.json')], check=True)
    atomic(ROOT / 'team_prepared.json', {'status': 'PASS', 'depth_source': 'simulator_ground_truth',
           'adapter_sha256': ADAPTER, 'cache': str(a.cache), 'source_commit': subprocess.check_output(
               ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()})
    print('READY_FOR_GPU_PREFLIGHT', ROOT)


def runtime_env():
    return {**os.environ, 'PYTHONPATH': f'{ROOT}/runtime-extra:{ROOT}/PrismWAMPort:{ROOT}/PrismWAM/src:{ROOT}',
            'PRISMWAM_WEIGHTS_ROOT': str(ROOT / 'weights'), 'HF_HUB_OFFLINE': '1',
            'OMP_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false'}


def run(a):
    if json.loads((ROOT / 'team_prepared.json').read_text())['status'] != 'PASS':
        raise RuntimeError('Preparation has not passed')
    # Whole-runtime lock prevents two shard controllers sharing the same RPC port.
    with (ROOT / 'team_worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection = GT / f'selection_shard{a.shard}.json'
        existing = ROOT / 'results/g4_step500_gt_c2r50x10_v1/summary.json'
        if existing.exists():
            state = json.loads(existing.read_text())
            if state.get('selection_sha256') != digest(selection):
                raise RuntimeError('Existing results belong to a different shard; preserve them before switching')
            if state.get('active'):
                raise RuntimeError('Interrupted active attempt needs receipt reconciliation before resume')
        shutil.copy2(selection, ROOT / 'selection.json')
        env = runtime_env()
        subprocess.run([str(ROOT / 'sim-env/bin/python'), str(ROOT / 'gpu_render_preflight.py'),
                        '--out', str(ROOT / 'gpu_preflight500.json')], check=True, env=env)
        out = ROOT / 'results/g4_step500_gt_c2r50x10_v1'
        cmd = [str(ROOT / 'env/bin/python'), str(ROOT / 'run_c2r50.py'), '--root', str(ROOT), '--out', str(out),
               '--selection', str(ROOT / 'selection.json'), '--expected-step', '500',
               '--durable-dir', str(ROOT / 'exports500gt')]
        if a.deadline_utc:
            cmd += ['--deadline-utc', a.deadline_utc]
        subprocess.run(cmd, check=True, env=env)

def doctor(a):
    files = ['env/bin/python', 'sim-env/bin/python', 'PrismWAM/src/prismwam/models/prismwam_star/model.py',
             'reference/formal-10500-utils/model_assets/config.json', 'prefix10500/manifest.json',
             'snapshot500/COMPLETE.json', 'robotwin/envs/_base_task.py', 'team_prepared.json']
    missing = [x for x in files if not (ROOT / x).exists()]
    print(json.dumps({'root': str(ROOT), 'missing': missing, 'status': 'MISSING_INPUTS' if missing else 'FILES_PRESENT',
                      'note': 'GPU preflight and strict model load are still required.'}, indent=2))
    if missing:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for command in ('stage-private', 'stage-public', 'restore'):
        q = sub.add_parser(command); q.add_argument('--cache', type=Path, required=True)
        if command == 'stage-private':
            q.add_argument('--private-dir', type=Path, required=True); q.add_argument('--snapshot-dir', type=Path, required=True)
        if command == 'stage-public':
            q.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    q = sub.add_parser('run'); q.add_argument('--shard', type=int, choices=range(4), required=True)
    q.add_argument('--deadline-utc', help='Optional ISO8601 UTC deadline, e.g. 2026-10-24T00:00:00+00:00')
    sub.add_parser('doctor')
    a = p.parse_args()
    if hasattr(a, 'cache'):
        a.cache = a.cache.expanduser().resolve(); a.cache.mkdir(parents=True, exist_ok=True)
        lock = (a.cache / f'{a.command}.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    {'stage-private': stage_private, 'stage-public': stage_public, 'restore': restore,
     'run': run, 'doctor': doctor}[a.command](a)


if __name__ == '__main__':
    main()
