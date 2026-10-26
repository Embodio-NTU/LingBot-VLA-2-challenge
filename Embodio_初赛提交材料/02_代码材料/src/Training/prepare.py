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
PAIRED_PROFILES = ('control_10500', 'visual_control_16000', 'depth_d_16250')
# First step of each paired continuation; later restarts must resume the data cursor.
PAIRED_START = {'control_10500': 10500, 'visual_control_16000': 13500, 'depth_d_16250': 16000}
HISTORY_PROFILES = PAIRED_PROFILES
MEMORY_PROFILES = PAIRED_PROFILES
V2_PROFILES = ()


def prepare(a):
    run = Path(a.run_dir).expanduser().resolve()
    if run.exists():
        raise FileExistsError(f'Use a new run directory: {run}')
    a.task_list = getattr(a, "task_list", None)
    config_root = Path(os.environ.get('LINGBOT_SUBMISSION_CONFIG_ROOT', REPO.parent / 'configs')).expanduser().resolve()
    profile = config_root / (a.profile + '.yaml')
    if not profile.is_file():
        raise FileNotFoundError(f'Profile config not found: {profile}')
    env = dict(os.environ, REPO_ROOT=str(REPO), RUN_DIR=str(run))
    required = ['MODEL_PATH', 'TOKENIZER_PATH', 'MOGE_PATH', 'PROCESSED_DATA', 'RAW_DATA']
    if a.profile in PAIRED_PROFILES:
        required.append('HISTORY_SIDECARS')
    original = yaml.safe_load(profile.read_text())
    perturbation_file = getattr(a, 'input_perturbation', None)
    if perturbation_file:
        original['train']['input_perturbation'] = yaml.safe_load(Path(perturbation_file).read_text())
    if getattr(a, 'initialize_input_perturbation', False):
        original['train']['initialize_input_perturbation'] = True
    hard_profile = a.profile == 'finetune_hard_p1p2_v6'
    resume_hard = getattr(a, 'resume_dataloader', False)
    reset_dataloader = getattr(a, 'reset_dataloader', False)
    if resume_hard and reset_dataloader:
        raise ValueError('Choose only one of --resume-dataloader or --reset-dataloader')
    if resume_hard and not hard_profile and a.profile not in PAIRED_PROFILES:
        raise ValueError('--resume-dataloader requires a hard or paired10500 profile')
    if reset_dataloader and a.profile not in PAIRED_PROFILES:
        raise ValueError('--reset-dataloader requires a paired10500 profile')
    if hard_profile and not a.task_list:
        a.task_list = str(REPO / 'Training/data/hard_p1p2_v6/tasks.txt')
    task_list = Path(a.task_list).expanduser().resolve() if a.task_list else REPO / 'Training/data/train_clean.txt'
    task_rows = task_list.read_text().splitlines()
    allowed = set((REPO / 'Training/data/train_clean.txt').read_text().splitlines())
    if not task_rows or len(task_rows) != len(set(task_rows)) or any(row not in allowed for row in task_rows):
        raise ValueError('Task list must contain unique entries from the official clean task list')
    if a.task_list and original['train'].get('resume_dataloader_state', True) and not hard_profile:
        raise ValueError('Changing the task list requires resume_dataloader_state=false')
    expected = a.resume_step if a.resume_step is not None else original['train']['expected_resume_step']
    if a.profile in PAIRED_PROFILES:
        start = PAIRED_START.get(a.profile, 10500)
        initial_depth_pair = False
        if resume_hard:
            if expected <= start and not initial_depth_pair:
                raise ValueError(f'Paired dataloader resume requires a checkpoint after step {start}')
            original['train']['resume_dataloader_state'] = True
        elif reset_dataloader:
            if expected <= start:
                raise ValueError(f'Paired dataloader reset requires a continuation checkpoint after step {start}')
            original['train']['resume_dataloader_state'] = False
        else:
            if expected != start:
                raise ValueError(f'Paired stage starts at {start}; choose --resume-dataloader or --reset-dataloader for a later checkpoint')
            original['train']['resume_dataloader_state'] = initial_depth_pair
        if task_rows != (REPO / 'Training/data/train_clean.txt').read_text().splitlines():
            raise ValueError('Paired stage requires all50 clean tasks in the canonical order')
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
    if getattr(a, 'backbone_lr_scale', None) is not None:
        if a.profile not in PAIRED_PROFILES or a.backbone_lr_scale not in (1., .5):
            raise ValueError('Backbone scale is restricted to the paired10500 rollback')
        cfg['train']['backbone_lr_scale'] = a.backbone_lr_scale
    if a.stop_step is not None:
        cfg['train']['max_steps'] = a.stop_step
    if getattr(a, "resume_probe_batches", 0):
        if not expected or not 1 <= getattr(a, "resume_probe_batches", 0) <= 3:
            raise ValueError('Resume-only probe requires a checkpoint and 1–3 batches')
        cfg['train']['resume_probe_batches'] = getattr(a, "resume_probe_batches", 0)
    task_weights = getattr(a, "task_weights", None) or cfg['train'].get('task_weights')
    if task_weights:
        # Profile manifests may use the same portable ${REPO_ROOT}/${...}
        # placeholders as the rest of the YAML. Resolve them before copying.
        task_weights = Template(str(task_weights)).substitute(env)
        weights = Path(task_weights).expanduser().resolve()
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
    if getattr(a, "history_lr_multiplier", None) is not None:
        if a.profile not in HISTORY_PROFILES or getattr(a, "history_lr_multiplier", None) <= 0:
            raise ValueError('History LR multiplier requires a positive history profile value')
        cfg['train']['history_lr_multiplier'] = getattr(a, "history_lr_multiplier", None)
    if getattr(a, "history_dropout", None) is not None:
        if a.profile not in HISTORY_PROFILES or not 0 <= getattr(a, "history_dropout", None) <= 1:
            raise ValueError('Invalid history dropout override')
        cfg['train']['history_dropout'] = getattr(a, "history_dropout", None)
    if getattr(a, "history_warmup_steps", None) is not None:
        if getattr(a, "history_warmup_steps", None)<=0:raise ValueError('History warmup must be positive')
        cfg['train']['history_warmup_steps']=getattr(a, "history_warmup_steps", None)
    if getattr(a, "save_steps", None) is not None:
        if getattr(a, "save_steps", None)<=0:raise ValueError('Checkpoint interval must be positive')
        cfg['train']['save_steps']=getattr(a, "save_steps", None)
    if getattr(a, "fixed_probe_manifest", None):
        if not Path(getattr(a, "fixed_probe_manifest", None)).is_file():raise ValueError('Fixed probe manifest missing')
        cfg['train']['fixed_probe_manifest']=str(Path(getattr(a, "fixed_probe_manifest", None)).resolve())
    if cfg['train']['max_steps'] <= expected:
        raise ValueError('Stop step must exceed resume step')
    from input_perturbation.config import validate_training_config
    validate_training_config(cfg)
    from depth_priority.config import validate as validate_depth_priority
    validate_depth_priority(cfg['train'])
    run.mkdir(parents=True, exist_ok=False)
    if task_weights:
        shutil.copy2(weights, run/'task_weights.json')
    source = run / 'source'
    shutil.copytree(REPO / 'lingbot-vla-v2', source, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(REPO / 'Augmentation/integration.patch')], cwd=source, check=True)
    subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(REPO / 'Training/checkpoint.patch')], cwd=source, check=True)
    if a.profile in MEMORY_PROFILES:
        subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(REPO / 'History/integration.patch')], cwd=source, check=True)
    shutil.copytree(REPO / 'History', source / 'History', ignore=shutil.ignore_patterns('__pycache__'))
    # Input perturbation is part of the hard-task transition and paired
    # continuations only.  The baseline/V6 stages must preserve the original
    # checkpoint parameter layout and therefore do not install this module.
    if hard_profile or a.profile in PAIRED_PROFILES:
        from input_perturbation.install import install as install_input_perturbation, install_dataset_gates
        install_input_perturbation(source)
        install_dataset_gates(source)
        if cfg['train'].get('depth_priority'):
            from depth_priority.install import install as install_depth_priority
            install_depth_priority(source)
    elif cfg['train'].get('input_perturbation'):
        raise ValueError('Input perturbation requires a hard or paired profile')
    # Keep the baseline implementation bitwise separate from the V6 profile;
    # both are copied into the isolated run source below.
    aug_source = REPO / ('Augmentation/V6/augment.py' if cfg['data'].get('aug', {}).get('profile') == 'v6'
                         else 'Augmentation/augment.py')
    shutil.copy2(aug_source, source / 'lingbotvla/data/vla_data/augment.py')
    if cfg['data'].get('aug', {}).get('strong_visual'):
        shutil.copy2(REPO / 'Augmentation/V6/strong_visual.py', source / 'lingbotvla/data/vla_data/strong_visual.py')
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
    for base in ('Training', 'Augmentation', 'History'):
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
        depth_priority=cfg['train'].get('depth_priority', {}),
        sampling_manifest_sha256=hashlib.sha256((run / 'sampling-manifest.json').read_bytes()).hexdigest() if hard_profile else None,
        repo_files=hashes), indent=2) + '\n')
    marker = profile.with_suffix('.NOT_FOR_SUBMISSION')
    if marker.is_file():
        shutil.copy2(marker, run / 'NOT_FOR_SUBMISSION')
    print(f'Prepared {run}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['baseline_initial', 'baseline_resume1k', 'finetune_v6', 'finetune_hard_p1p2_v6', *MEMORY_PROFILES], required=True)
    p.add_argument('--backbone-lr-scale', type=float, choices=(1., .5))
    p.add_argument('--run-dir', required=True)
    p.add_argument('--task-list', help='Explicit subset of Training/data/train_clean.txt; requires a fresh dataloader')
    p.add_argument('--stop-step', type=int)
    p.add_argument('--resume-step', type=int)
    p.add_argument('--input-perturbation', help='YAML options for training-only state / visual perturbations')
    p.add_argument('--initialize-input-perturbation', action='store_true',
                   help='One-time strict migration from DCP without the new learned vectors')
    p.add_argument('--resume-dataloader', action='store_true', help='Resume an existing hard-stage weighted stream; not the initial 9500 transition')
    p.add_argument('--reset-dataloader', action='store_true', help='Start a new sampling stream from a later paired checkpoint when task weights changed')
    p.add_argument('--history-lr-multiplier', type=float)
    p.add_argument('--history-dropout', type=float)
    p.add_argument('--history-warmup-steps',type=int)
    p.add_argument('--save-steps',type=int)
    p.add_argument('--fixed-probe-manifest')
    p.add_argument('--task-weights')
    p.add_argument('--resume-probe-batches',type=int,default=0)
    prepare(p.parse_args())
