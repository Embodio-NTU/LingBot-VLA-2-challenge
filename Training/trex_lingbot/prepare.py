#!/usr/bin/env python3
"""Prepare an isolated T-Rex run from tracked source and existing local assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from string import Template
import subprocess
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(args):
    run = Path(args.run_dir).expanduser().resolve()
    if run.exists():
        raise FileExistsError(f'Use a new run directory: {run}')
    env = dict(os.environ, RUN_DIR=str(run))
    required = ['MODEL_PATH', 'TOKENIZER_PATH', 'MOGE_PATH', 'TREX_DATASET']
    for key in required:
        path = Path(env.get(key, ''))
        if not env.get(key) or not path.is_absolute() or not path.exists():
            raise ValueError(f'{key} must be an existing absolute path')
    dataset = Path(env['TREX_DATASET'])
    info = json.loads((dataset / 'train/meta/info.json').read_text())
    features = info['features']
    if features['action']['shape'] != [16, 31] or features['observation.state']['shape'] != [31]:
        raise ValueError('Expected prechunked action[16,31] and state[31]')
    for key in ['camera_top', 'camera_wrist_right']:
        if f'observation.images.{key}' not in features:
            raise ValueError(f'Missing camera {key}')
    stats = dataset / 'norm_stats.json'
    if not stats.is_file():
        raise FileNotFoundError(stats)
    manifest_file = dataset / 'dataset_manifest.json'
    if not args.allow_pilot:
        manifest = json.loads(manifest_file.read_text())
        if manifest.get('kind') != 'trex_source_episode_split_v1':
            raise ValueError('Formal training requires the source-episode split manifest')
        if manifest['norm_stats_sha256'] != digest(stats):
            raise ValueError('Normalization stats differ from the dataset manifest')
        if set(manifest['train_source_ids']) & set(manifest['val_source_ids']):
            raise ValueError('Source episode leakage between train/val')
        if info['total_episodes'] < 2 or manifest['rows']['val'] <= 0:
            raise ValueError('Formal training requires multiple train episodes and held-out validation')
        val_info = json.loads((dataset / 'val/meta/info.json').read_text())
        if info['total_frames'] != manifest['rows']['train'] or val_info['total_frames'] != manifest['rows']['val']:
            raise ValueError('Dataset frame counts differ from the split manifest')
    for rel in ['config.json', 'depth/model.pt', 'dino_video/teacher_step_10000.pth', 'dino_video/config.yaml']:
        if not (Path(env['MODEL_PATH']) / rel).is_file():
            raise FileNotFoundError(Path(env['MODEL_PATH']) / rel)
    cfg = yaml.safe_load(Template((HERE / 'lingbot_trex.yaml').read_text()).substitute(env))
    train = cfg['train']
    if args.stop_step is not None:
        train['max_steps'] = args.stop_step
    if args.save_steps is not None:
        train['save_steps'] = args.save_steps
    if args.allow_pilot and train['max_steps'] > 8:
        raise ValueError('Pilot data is restricted to at most 8 smoke steps')
    if args.resume_checkpoint:
        cp = Path(args.resume_checkpoint).expanduser().resolve()
        if args.resume_step <= 0:
            raise ValueError('Resume requires a positive --resume-step')
        for rel in ['model/.metadata', 'optimizer/.metadata']:
            if not (cp / rel).is_file():
                raise FileNotFoundError(cp / rel)
        for rank in range(8):
            if not (cp / f'extra_state/extra_state_rank_{rank}.pt').is_file():
                raise FileNotFoundError(f'Missing rank {rank} extra_state')
        train.update(load_checkpoint_path=str(cp), expected_resume_step=args.resume_step)
    elif args.resume_step:
        raise ValueError('--resume-step requires --resume-checkpoint')
    if train['max_steps'] <= args.resume_step or train['save_steps'] <= 0:
        raise ValueError('Invalid stop step or checkpoint interval')
    shutil.copytree(REPO / 'Competition/Code/lingbot-vla-v2', run / 'source',
                    ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc'))
    for patch in [HERE / 'loader.patch', REPO / 'Training/checkpoint.patch']:
        subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(patch)], cwd=run / 'source', check=True)
    shutil.copytree(REPO / 'History', run / 'source/History', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (run / 'entry').mkdir()
    shutil.copy2(REPO / 'Training/train.py', run / 'entry/train.py')
    (run / 'robot_configs').mkdir()
    robot = yaml.safe_load((HERE / 'robot_config.yaml').read_text())
    robot['norm_stats'] = str(stats)
    (run / 'robot_configs/trex.yaml').write_text(yaml.safe_dump(robot, sort_keys=False))
    (run / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    if args.allow_pilot:
        (run / 'PILOT_ONLY').write_text('Pipeline verification only; not task performance.\n')
    paths = [REPO / 'Training/train.py', HERE / 'lingbot_trex.yaml', HERE / 'robot_config.yaml', HERE / 'loader.patch', REPO / 'Training/checkpoint.patch']
    files = {str(p.relative_to(REPO)): digest(p) for p in paths}
    provenance = dict(profile='trex_rgb_state_action', pilot=args.allow_pilot,
                      paths={key: env[key] for key in required}, expected_resume_step=args.resume_step,
                      stop_step=train['max_steps'], scheduler_steps=train['scheduler_steps'],
                      config_sha256=digest(run / 'config.yaml'), norm_stats_sha256=digest(stats), files=files)
    provenance['dataset_manifest_sha256'] = digest(manifest_file) if manifest_file.is_file() else None
    provenance['source_files'] = {str(p.relative_to(run / 'source')): digest(p)
                                  for p in sorted((run / 'source').rglob('*')) if p.is_file()}
    (run / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (run / 'NOT_FOR_SIMULATION_SUBMISSION').write_text('UR5e + Sharpa real-robot T-Rex demo data.\n')
    print(f'Prepared {run}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--stop-step', type=int)
    parser.add_argument('--save-steps', type=int)
    parser.add_argument('--resume-checkpoint')
    parser.add_argument('--resume-step', type=int, default=0)
    parser.add_argument('--allow-pilot', action='store_true')
    prepare(parser.parse_args())
