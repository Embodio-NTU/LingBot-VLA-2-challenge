"""Create a small relocatable V3 loading/evaluation code kit; no model copies.

The kit binds the exact compact checkpoint and cached base manifests. Tensor
validation happens at load time, before any policy action. Nothing is uploaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


CODE_FILES = ('segment_eval_kit.py', 'merge_segment_checkpoint.py', 'full_checkpoint.py',
              'segment_checkpoint.py', 'convex_checkpoint.py', 'checkpoint_tearer.py',
              'export_full_checkpoint.py', 'full_policy.py', 'serve_full_policy.py',
              'run_robotwin_full.py', 'eval_rpc.py')
FORMAT = 'lingbot_prism_segment_eval_kit_v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''): h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok: raise ValueError(message)


def create(compact, frozen_base, out, run_id, step):
    from merge_segment_checkpoint import inspect_inputs
    from full_checkpoint import write_json
    base, m, _, _, _ = inspect_inputs(compact, frozen_base, run_id, step)
    root = Path(__file__).parent; out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    for name in CODE_FILES: shutil.copyfile(root / name, out / name)
    shutil.copyfile(root / 'V3_MERGE_AND_EVAL.md', out / 'README.md')
    files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in out.iterdir()}
    manifest = dict(format=FORMAT, run_id=run_id, step=step, topology='segment_residual_v3',
        checkpoint_manifest_sha256=digest(Path(compact) / 'manifest.json'),
        checkpoint_weights_sha256=m['files']['model.safetensors']['sha256'],
        frozen_base_manifest_sha256=digest(base.root / 'manifest.json'),
        depth_mode='gt', tensor_validation='performed by strict loader, not kit creation',
        weights_included=False, simulator_assets_included=False, optimizer_included=False,
        exact_training_resume=False, files=files)
    write_json(out / 'kit.json', manifest)
    write_json(out / 'COMPLETE.json', dict(manifest_sha256=digest(out / 'kit.json')))
    return manifest


def command(kit_root, mode, checkpoint, frozen_base, extra):
    """Verify the kit/identity before handing off to existing strict entry points."""
    root = Path(kit_root); m = json.loads((root / 'kit.json').read_text())
    require(m['format'] == FORMAT and json.loads((root / 'COMPLETE.json').read_text())['manifest_sha256'] ==
            digest(root / 'kit.json'), 'Incomplete/changed evaluation kit')
    require({str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} == set(m['files']) | {'kit.json', 'COMPLETE.json'},
            'Evaluation kit inventory changed; keep outputs elsewhere')
    for name, item in m['files'].items():
        path = root / name
        require(Path(name).name == name and not path.is_symlink() and
                path.stat().st_size == item['bytes'] and digest(path) == item['sha256'], 'Changed kit code/assets')
    require(digest(Path(checkpoint) / 'manifest.json') == m['checkpoint_manifest_sha256'] and
            digest(Path(frozen_base) / 'manifest.json') == m['frozen_base_manifest_sha256'], 'Wrong compact checkpoint/cache')
    # Identity and depth are fixed by the kit, not replaceable through passthrough.
    forbidden = {'--checkpoint', '--frozen-base', '--expected-run-id', '--expected-step', '--depth-mode'}
    require(not any(x.split('=', 1)[0] in forbidden for x in extra), 'Cannot override kit identity/depth')
    identity = ['--expected-run-id', m['run_id'], '--expected-step', str(m['step']), '--frozen-base', str(frozen_base)]
    if mode == 'cpu-load':
        return [sys.executable, '-B', str(root / 'full_policy.py'), str(checkpoint), *identity, *extra]
    require(mode == 'serve', 'Unknown evaluation mode')
    return [sys.executable, '-B', str(root / 'serve_full_policy.py'), '--checkpoint', str(checkpoint),
            *identity, '--depth-mode', 'gt', *extra]


def main():
    sys.dont_write_bytecode = True
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='mode', required=True)
    build = sub.add_parser('create')
    for name in ('compact', 'frozen-base', 'out'): build.add_argument('--' + name, type=Path, required=True)
    build.add_argument('--expected-run-id', required=True); build.add_argument('--expected-step', type=int, required=True)
    for mode in ('cpu-load', 'serve'):
        launch = sub.add_parser(mode)
        launch.add_argument('--compact', type=Path, required=True)
        launch.add_argument('--frozen-base', type=Path, required=True)
        launch.add_argument('extra', nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.mode == 'create': print(json.dumps(create(a.compact, a.frozen_base, a.out, a.expected_run_id, a.expected_step), indent=2))
    else:
        extra = a.extra[1:] if a.extra[:1] == ['--'] else a.extra
        raise SystemExit(subprocess.run(command(Path(__file__).parent, a.mode, a.compact, a.frozen_base, extra)).returncode)


if __name__ == '__main__': main()
