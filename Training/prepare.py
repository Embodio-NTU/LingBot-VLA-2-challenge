#!/usr/bin/env python3
"""Resolve portable profiles and assemble an isolated training source tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from string import Template
import subprocess
import yaml

REPO = Path(__file__).resolve().parent.parent
HISTORY_PROFILES = ('history_8k', 'history_v2_8k')
MEMORY_PROFILES = HISTORY_PROFILES + ('control_8k', 'control_v2_8k')
V2_PROFILES = ('history_v2_8k', 'control_v2_8k')


def prepare(a):
    run = Path(a.run_dir).expanduser().resolve()
    if run.exists():
        raise FileExistsError(f'Use a new run directory: {run}')
    profile = REPO / 'Training/configs' / (a.profile + '.yaml')
    env = dict(os.environ, REPO_ROOT=str(REPO), RUN_DIR=str(run))
    required = ['MODEL_PATH', 'TOKENIZER_PATH', 'MOGE_PATH', 'PROCESSED_DATA', 'RAW_DATA']
    if a.profile == 'finetune_v2b':
        required.append('DISTRACTOR_LIBRARY')
    if a.profile in V2_PROFILES:
        required.append('HISTORY_SIDECARS')
    original = yaml.safe_load(profile.read_text())
    expected = a.resume_step if a.resume_step is not None else original['train']['expected_resume_step']
    if expected:
        required.append('RESUME_CHECKPOINT')
    for key in required:
        if not env.get(key) or not Path(env[key]).is_absolute() or not Path(env[key]).exists():
            raise ValueError(f'{key} must be an existing absolute path')
    if expected:
        cp = Path(env['RESUME_CHECKPOINT'])
        for name in ('model/.metadata', 'optimizer/.metadata', 'extra_state'):
            if not (cp / name).exists():
                raise ValueError(f'Incomplete resume checkpoint: {cp / name}')
    # Override before expansion so --resume-step 0 can initialize a smoke run.
    original['train']['load_checkpoint_path'] = '${RESUME_CHECKPOINT}' if expected else None
    cfg = yaml.safe_load(Template(yaml.safe_dump(original)).substitute(env))
    # Upstream YAML-to-CLI parser treats null as the literal string 'null'
    # and cannot parse empty nargs='+' lists. Omit these default values.
    cfg = {section: {k: v for k, v in values.items() if v is not None and v != []}
           for section, values in cfg.items()}
    cfg['train']['expected_resume_step'] = expected
    if a.stop_step is not None:
        cfg['train']['max_steps'] = a.stop_step
    if a.resume_probe_batches:
        if not expected or not 1 <= a.resume_probe_batches <= 3:
            raise ValueError('Resume-only probe requires a checkpoint and 1–3 batches')
        cfg['train']['resume_probe_batches'] = a.resume_probe_batches
    task_weights = a.task_weights or cfg['train'].get('task_weights')
    if task_weights:
        weights = Path(task_weights).resolve()
        if not weights.is_file() or a.profile not in MEMORY_PROFILES:
            raise ValueError('Task weights require a history/control profile and a JSON file')
        cfg['train']['task_weights'] = str(run/'task_weights.json')
    if a.profile in V2_PROFILES:
        normalization = json.loads((Path(env['HISTORY_SIDECARS']) / 'normalization.json').read_text())
        sampling = json.loads(weights.read_text())
        if normalization.get('kind') != 'target_v2' or normalization.get('offsets') != [3,6,9,12,18,24,36,48,72,96]:
            raise ValueError('History v2 requires the shared FK sparse96 sidecars')
        if sampling.get('policy') != 'ambiguity_frame_weighted' or sampling.get('marked_weight') != 2.5:
            raise ValueError('History v2 requires the paired 2.5x ambiguity sampling manifest')
        if Path(sampling['sidecars']).resolve() != Path(env['HISTORY_SIDECARS']).resolve():
            raise ValueError('History and sampling sidecars must match')
    if a.history_lr_multiplier is not None:
        if a.profile not in HISTORY_PROFILES or a.history_lr_multiplier <= 0:
            raise ValueError('History LR multiplier requires a positive history profile value')
        cfg['train']['history_lr_multiplier'] = a.history_lr_multiplier
    if a.history_dropout is not None:
        if a.profile not in HISTORY_PROFILES or not 0 <= a.history_dropout <= 1:
            raise ValueError('Invalid history dropout override')
        cfg['train']['history_dropout'] = a.history_dropout
    if a.history_warmup_steps is not None:
        if a.history_warmup_steps<=0:raise ValueError('History warmup must be positive')
        cfg['train']['history_warmup_steps']=a.history_warmup_steps
    if a.save_steps is not None:
        if a.save_steps<=0:raise ValueError('Checkpoint interval must be positive')
        cfg['train']['save_steps']=a.save_steps
    if a.fixed_probe_manifest:
        if not Path(a.fixed_probe_manifest).is_file():raise ValueError('Fixed probe manifest missing')
        cfg['train']['fixed_probe_manifest']=str(Path(a.fixed_probe_manifest).resolve())
    if cfg['train']['max_steps'] <= expected:
        raise ValueError('Stop step must exceed resume step')
    run.mkdir(parents=True, exist_ok=False)
    if task_weights:
        shutil.copy2(weights, run/'task_weights.json')
    source = run / 'source'
    shutil.copytree(REPO / 'Competition/Code/lingbot-vla-v2', source, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(REPO / 'Augmentation/integration.patch')], cwd=source, check=True)
    subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(REPO / 'Training/checkpoint.patch')], cwd=source, check=True)
    if a.profile in MEMORY_PROFILES:
        subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(REPO / 'History/integration.patch')], cwd=source, check=True)
    shutil.copytree(REPO / 'History', source / 'History', ignore=shutil.ignore_patterns('__pycache__'))
    aug_source = REPO / ('Augmentation/V6/augment.py' if cfg['data'].get('aug', {}).get('profile') == 'v6' else 'Augmentation/augment.py')
    shutil.copy2(aug_source, source / 'lingbotvla/data/vla_data/augment.py')
    robot = run / 'robot_configs'
    robot.mkdir()
    (robot / 'robotwin.yaml').write_text(Template((REPO / 'Training/data/robotwin.yaml').read_text()).substitute(env))
    rows = []
    for line in (REPO / 'Training/data/train_clean.txt').read_text().splitlines():
        robot_type, task = line.split()
        path = Path(env['PROCESSED_DATA']) / task
        if not (path / 'meta/info.json').is_file():
            raise FileNotFoundError(path / 'meta/info.json')
        rows.append(f'{robot_type} {path}\n')
    train_list = ''.join(rows)
    (run / 'train_clean.txt').write_text(train_list)
    # A generated compatibility view preserves SHA-verified manifest contents.
    view = run / 'data-view'
    (view / 'data/clean_processed').mkdir(parents=True)
    (view / 'data/clean_raw').mkdir()
    (view / 'configs').symlink_to(REPO / 'Training/data', target_is_directory=True)
    (view / 'data/clean_processed/lerobot').symlink_to(env['PROCESSED_DATA'], target_is_directory=True)
    (view / 'data/clean_raw/extracted').symlink_to(env['RAW_DATA'], target_is_directory=True)
    (run / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    hashes = {}
    for base in ('Training', 'Augmentation', 'History'):
        for p in sorted((REPO / base).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                hashes[str(p.relative_to(REPO))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (run / 'provenance.json').write_text(json.dumps(dict(profile=a.profile, expected_resume_step=expected,
        stop_step=cfg['train']['max_steps'], scheduler_steps=cfg['train']['scheduler_steps'],
        paths={k:env[k] for k in required}, train_list_sha256=hashlib.sha256(train_list.encode()).hexdigest(),
        augmentation_source=str(aug_source.relative_to(REPO)),
        augmentation_sha256=hashlib.sha256(aug_source.read_bytes()).hexdigest(),
        repo_files=hashes), indent=2) + '\n')
    if a.profile == 'finetune_v2b':
        shutil.copy2(REPO / 'Training/configs/finetune_v2b.NOT_FOR_SUBMISSION', run / 'NOT_FOR_SUBMISSION')
    print(f'Prepared {run}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['baseline_initial', 'baseline_resume1k', 'baseline_10k', 'finetune_v2b', 'finetune_v6', *MEMORY_PROFILES], required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--stop-step', type=int)
    p.add_argument('--resume-step', type=int)
    p.add_argument('--history-lr-multiplier', type=float)
    p.add_argument('--history-dropout', type=float)
    p.add_argument('--history-warmup-steps',type=int)
    p.add_argument('--save-steps',type=int)
    p.add_argument('--fixed-probe-manifest')
    p.add_argument('--task-weights')
    p.add_argument('--resume-probe-batches',type=int,default=0)
    prepare(p.parse_args())
