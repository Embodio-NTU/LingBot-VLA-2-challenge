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


def prepare(a):
    run = Path(a.run_dir).expanduser().resolve()
    if run.exists():
        raise FileExistsError(f'Use a new run directory: {run}')
    profile = REPO / 'Training/configs' / (a.profile + '.yaml')
    env = dict(os.environ, REPO_ROOT=str(REPO), RUN_DIR=str(run))
    required = ['MODEL_PATH', 'TOKENIZER_PATH', 'MOGE_PATH', 'PROCESSED_DATA', 'RAW_DATA']
    if a.profile in ('finetune_v2b', 'finetune_hard_p1'):
        required.append('DISTRACTOR_LIBRARY')
    original = yaml.safe_load(profile.read_text())
    perturbation_file = getattr(a, 'input_perturbation', None)
    if perturbation_file:
        original['train']['input_perturbation'] = yaml.safe_load(Path(perturbation_file).read_text())
    if getattr(a, 'initialize_input_perturbation', False):
        original['train']['initialize_input_perturbation'] = True
    hard_profile = a.profile == 'finetune_hard_p1p2_v6'
    resume_hard = getattr(a, 'resume_dataloader', False)
    if resume_hard and not hard_profile:
        raise ValueError('--resume-dataloader is only supported for finetune_hard_p1p2_v6')
    if hard_profile and not a.task_list:
        a.task_list = str(REPO / 'Training/data/hard_p1p2_v6/tasks.txt')
    task_list = Path(a.task_list).expanduser().resolve() if a.task_list else REPO / 'Training/data/train_clean.txt'
    task_rows = task_list.read_text().splitlines()
    allowed = set((REPO / 'Training/data/train_clean.txt').read_text().splitlines())
    if not task_rows or len(task_rows) != len(set(task_rows)) or any(row not in allowed for row in task_rows):
        raise ValueError('Task list must contain unique entries from the official clean task list')
    if a.profile == 'finetune_hard_p1' and not a.task_list:
        raise ValueError('finetune_hard_p1 requires an explicit --task-list')
    if a.task_list and original['train'].get('resume_dataloader_state', True) and not hard_profile:
        raise ValueError('Changing the task list requires resume_dataloader_state=false')
    expected = a.resume_step if a.resume_step is not None else original['train']['expected_resume_step']
    if hard_profile:
        if (not resume_hard and expected != 9500) or (resume_hard and expected <= 9500):
            raise ValueError('Hard stage starts at 9500; later restarts require --resume-dataloader and --resume-step >9500')
        original['train']['resume_dataloader_state'] = resume_hard
        # The initial transition adds vectors; later restarts restore them.
        original['train']['initialize_input_perturbation'] = not resume_hard
        if resume_hard and getattr(a, 'initialize_input_perturbation', False):
            raise ValueError('Hard-stage restarts must restore the learned perturbation vectors')
        if task_rows != (REPO / 'Training/data/hard_p1p2_v6/tasks.txt').read_text().splitlines():
            raise ValueError('Hard profile requires the exact manifest task order')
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
    if cfg['train']['max_steps'] <= expected:
        raise ValueError('Stop step must exceed resume step')
    from input_perturbation.config import validate_training_config
    validate_training_config(cfg)
    run.mkdir(parents=True, exist_ok=False)
    source = run / 'source'
    shutil.copytree(REPO / 'Competition/Code/lingbot-vla-v2', source, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(REPO / 'Augmentation/integration.patch')], cwd=source, check=True)
    subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(REPO / 'Training/checkpoint.patch')], cwd=source, check=True)
    from input_perturbation.install import install as install_input_perturbation, install_dataset_gates
    install_input_perturbation(source)
    install_dataset_gates(source)
    aug_source = REPO / ('Augmentation/V6/augment.py' if cfg['data'].get('aug', {}).get('profile') == 'v6' else 'Augmentation/augment.py')
    shutil.copy2(aug_source, source / 'lingbotvla/data/vla_data/augment.py')
    if hard_profile:
        from hard_tasks.install import install
        install(source)
        from hard_tasks.validate import validate
        validate(REPO / 'Training/data/hard_p1p2_v6/manifest.json', Path(env['PROCESSED_DATA']), REPO)
        shutil.copy2(REPO / 'Training/data/hard_p1p2_v6/manifest.json', run / 'sampling-manifest.json')
        cfg['data']['hard_sampling_manifest'] = str(run / 'sampling-manifest.json')
    robot = run / 'robot_configs'
    robot.mkdir()
    (robot / 'robotwin.yaml').write_text(Template((REPO / 'Training/data/robotwin.yaml').read_text()).substitute(env))
    rows = []
    for line in task_rows:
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
    for base in ('Training', 'Augmentation'):
        for p in sorted((REPO / base).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                hashes[str(p.relative_to(REPO))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (run / 'provenance.json').write_text(json.dumps(dict(profile=a.profile, expected_resume_step=expected,
        stop_step=cfg['train']['max_steps'], scheduler_steps=cfg['train']['scheduler_steps'],
        paths={k:env[k] for k in required}, train_list_sha256=hashlib.sha256(train_list.encode()).hexdigest(),
        task_list=str(task_list), task_list_sha256=hashlib.sha256(task_list.read_bytes()).hexdigest(),
        tasks=[row.split()[1] for row in task_rows], resume_dataloader_state=cfg['train'].get('resume_dataloader_state', True),
        augmentation_source=str(aug_source.relative_to(REPO)),
        augmentation_sha256=hashlib.sha256(aug_source.read_bytes()).hexdigest(),
        input_perturbation=cfg['train'].get('input_perturbation', {}),
        initialize_input_perturbation=cfg['train'].get('initialize_input_perturbation', False),
        sampling_manifest_sha256=hashlib.sha256((run / 'sampling-manifest.json').read_bytes()).hexdigest() if hard_profile else None,
        repo_files=hashes), indent=2) + '\n')
    marker = profile.with_suffix('.NOT_FOR_SUBMISSION')
    if marker.is_file():
        shutil.copy2(marker, run / 'NOT_FOR_SUBMISSION')
    print(f'Prepared {run}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['baseline_initial', 'baseline_resume1k', 'baseline_10k', 'finetune_v2b', 'finetune_v2b_no_objects', 'finetune_hard_p1', 'finetune_v6', 'finetune_hard_p1p2_v6'], required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--task-list', help='Explicit subset of Training/data/train_clean.txt; requires a fresh dataloader')
    p.add_argument('--stop-step', type=int)
    p.add_argument('--resume-step', type=int)
    p.add_argument('--input-perturbation', help='YAML options for training-only state / visual perturbations')
    p.add_argument('--initialize-input-perturbation', action='store_true',
                   help='One-time strict migration from DCP without the new learned vectors')
    p.add_argument('--resume-dataloader', action='store_true', help='Resume an existing hard-stage weighted stream; not the initial 9500 transition')
    prepare(p.parse_args())
