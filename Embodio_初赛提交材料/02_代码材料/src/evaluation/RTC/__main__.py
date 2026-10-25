"""Explicit, single-host evaluation entry point. No automatic stage transitions."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from RTC.config import CHECKPOINTS, DEFAULT_BETA, DEFAULT_K, DEFAULT_MODE, InferenceOptions, MODES
from RTC.stages import jobs


PATH_KEYS = ('source', 'model_env', 'deployment', 'tokenizer', 'cuda', 'sim_install', 'seed_root')


def prepare(args):
    options = InferenceOptions(args.mode, args.k, args.checkpoint, args.beta, args.alpha, args.d)
    if args.episodes < 1 or args.start_index < 0:
        raise ValueError('episodes must be positive and start-index nonnegative')
    if len(set(args.tasks)) != len(args.tasks):
        raise ValueError('Duplicate task names')
    if not args.gpus or len(set(args.gpus)) != len(args.gpus) or any(gpu not in range(1,8) for gpu in args.gpus):
        raise ValueError('Specify unique idle GPU indices 1–7; GPU0 is excluded')
    if not 1024 <= args.port_base <= 65528:
        raise ValueError('port-base must be in [1024,65528]')
    raw = json.loads(Path(args.paths).read_text())
    paths = {}
    for key in PATH_KEYS:
        path = Path(raw[key]).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ValueError(f'{key} must be an existing absolute directory: {path}')
        paths[key] = str(path.resolve())
    config = {key:value for key,value in paths.items() if key != 'seed_root'}
    if not (Path(config['model_env'])/'bin/python').is_file():
        raise ValueError('model_env/bin/python is missing')
    checksum = raw['seed_manifest_sha256']
    selected = jobs(paths['seed_root'], checksum, [options.cell()], stage='manual',
        checkpoint=options.checkpoint, tasks=args.tasks, count=args.start_index+args.episodes)
    selected = [dict(job, capture_rgb=args.capture_rgb) for job in selected
                if job['episode_index'] >= args.start_index and
                (args.setting == 'both' or job['setting'] == args.setting)]
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(__file__).parent, output/'RTC',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'paths.json'))
    config.update(code=str(output), checkpoint=options.checkpoint, beta=options.beta,
        alpha=options.alpha, d=options.d, gpus=args.gpus, port_base=args.port_base,
        episode_timeout=1800, require_all_valid=False)
    for name, value in [('jobs.json',selected), ('node.json',config)]:
        with (output/name).open('x') as stream:
            json.dump(value, stream, indent=2)
    provenance = dict(options=asdict(options), seed_manifest_sha256=checksum,
        jobs_sha256=hashlib.sha256((output/'jobs.json').read_bytes()).hexdigest(),
        code_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted((output/'RTC').glob('*.py'))},
        automatic_next_stage=False, prepared_only=args.prepare_only)
    (output/'provenance.json').write_text(json.dumps(provenance, indent=2))
    return output, selected


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--paths', default=os.environ.get('LINGBOT_RTC_PATHS', 'RTC/paths.json'))
    result.add_argument('--output', required=True, help='New, never-used private run directory')
    result.add_argument('--tasks', nargs='+', required=True)
    result.add_argument('--mode', choices=MODES, default=DEFAULT_MODE)
    result.add_argument('--checkpoint', choices=CHECKPOINTS, default='paired_control_16000')
    result.add_argument('--k', type=int, default=DEFAULT_K)
    result.add_argument('--beta', type=float, default=DEFAULT_BETA)
    result.add_argument('--alpha', type=float, default=1.)
    result.add_argument('--d', type=int, default=0)
    result.add_argument('--setting', choices=('clean','randomized','both'), default='both')
    result.add_argument('--episodes', type=int, default=20, help='Per task and setting')
    result.add_argument('--start-index', type=int, default=0, help='Index into frozen valid-seed list')
    result.add_argument('--gpus', type=int, nargs='+', required=True)
    result.add_argument('--port-base', type=int, default=29100)
    result.add_argument('--capture-rgb', action='store_true', help='Also save images at inference points')
    result.add_argument('--prepare-only', action='store_true', help='Write plan; do not import torch or start GPU jobs')
    return result


def main():
    args = parser().parse_args()
    output, selected = prepare(args)
    print(json.dumps(dict(run=str(output), mode=args.mode, k=args.k, episodes=len(selected),
                          prepared_only=args.prepare_only)), flush=True)
    if args.prepare_only:
        return
    env = dict(os.environ, PYTHONPATH=str(output), PYTHONDONTWRITEBYTECODE='1')
    with (output/'worker.log').open('x') as log:
        subprocess.run([sys.executable, '-B', '-u', '-m', 'RTC.node_worker', '--run', str(output)],
                       cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    config = json.loads((output/'node.json').read_text())
    python = str(Path(config['model_env'])/'bin/python')
    export = output/'episodes-export.json'
    subprocess.run([python, '-B', '-m', 'RTC.report', 'export', '--run', str(output),
                    '--output', str(export)], cwd=output, env=env, check=True)
    subprocess.run([python, '-B', '-m', 'RTC.report', 'summarize', '--exports', str(export),
                    '--output', str(output/'report')], cwd=output, env=env, check=True)
    print('REPORT', output/'report', flush=True)


if __name__ == '__main__':
    main()
