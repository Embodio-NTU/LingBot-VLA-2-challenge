"""Frozen training-loss probes in a process that never owns a training job."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from History.frozen_inputs import (capture_visual_counts, file_sha256, freeze_batches,
                                   isolated_visual_cache, load_frozen_batch, move_batch)
from History.memory import HistoryEncoder
from History.probes import history_residual, isolated_rng


def training_arguments(path):
    from Training.train import Arguments
    from lingbotvla.utils.arguments import parse_args
    previous_arguments = sys.argv
    environment = {key: os.environ.get(key) for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE')}
    try:
        os.environ.update(LOCAL_RANK='0', RANK='0', WORLD_SIZE='8')
        sys.argv = ['offline_probes', str(path)]
        return parse_args(Arguments)
    finally:
        sys.argv = previous_arguments
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def training_config(arguments):
    from lingbotvla.models.config_registry import get_config_registry
    keywords = {**vars(arguments.model), **vars(arguments.train)}
    config_class = get_config_registry().get_config_cls_from_config_key(arguments.model.config_key)
    return config_class(**keywords), keywords


class TeacherTargets:
    def __init__(self, parameters):
        from lingbotvla.models.vla.vision_models.module_utils import build_depth_model, build_video_model
        self.parameters = parameters
        self.depth = build_depth_model(parameters) if parameters else None
        self.video = build_video_model(parameters['video']) if parameters.get('use_future_video') else None

    @torch.no_grad()
    def __call__(self, batch):
        from lingbotvla.models.vla.vision_models.module_utils import get_depth_target, get_video_target
        targets = dict.fromkeys(('depth_targets', 'future_depth_targets', 'future_video_targets',
                                 'future_video_cls_targets', 'future_video_current_patch'))
        if not self.parameters:
            return targets
        current = move_batch(batch['pil_images'], 'cuda')
        future = move_batch(batch.get('future_pil_images'), 'cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            targets['depth_targets'], _ = get_depth_target(self.parameters['depth']['model_type'], self.depth, current)
            if self.parameters['depth'].get('use_future_depth'):
                targets['future_depth_targets'], _ = get_depth_target(self.parameters['depth']['model_type'], self.depth, future)
            if self.video is not None:
                bundle = get_video_target(self.video, current, future, self.parameters['video'],
                                          effective_fps=move_batch(batch.get('future_video_effective_fps'), 'cuda'))
                if isinstance(bundle, dict):
                    targets['future_video_targets'] = bundle['patch']
                    targets['future_video_cls_targets'] = bundle.get('cls')
                    targets['future_video_current_patch'] = bundle.get('current_patch')
                elif isinstance(bundle, tuple):
                    targets['future_video_targets'], targets['future_video_cls_targets'] = bundle
                else:
                    targets['future_video_targets'] = bundle
        return move_batch(targets, 'cpu')


def freeze(args):
    from lingbotvla.data import VLADataCollatorWithPacking, build_vla_dataset
    from lingbotvla.models import build_processor
    from History.dataset import HistoryDataset
    arguments = training_arguments(args.config)
    arguments.data.image_augment = False
    if not arguments.train.paired10500_arm:
        arguments.data.aug = {}
    arguments.data.chunk_size = arguments.train.chunk_size
    config, _ = training_config(arguments)
    processor = build_processor(arguments.model.tokenizer_path)
    original = build_vla_dataset(dataset_config=arguments.data, model_config=arguments.model,
                                config=config, processor=processor, use_depth_align=bool(arguments.train.align_params))
    manifest = json.loads(Path(args.manifest).read_text())
    dataset = HistoryDataset(original, manifest['sidecars'])
    if arguments.train.paired10500_arm:
        dataset.configure_augmentation_clock(arguments.train.seed)
        dataset.augmentation_set_epoch(0)
    teachers = TeacherTargets(arguments.train.align_params)
    provenance = dict(training_config=str(Path(args.config).resolve()), config_sha256=file_sha256(args.config),
                      arguments=asdict(arguments), dataset_class='History.dataset.HistoryDataset',
                      collator_class='lingbotvla.data.VLADataCollatorWithPacking', image_augment=False,
                      augmentation=arguments.data.aug, history_perturbations=False, history_dropout=False,
                      teacher_source='lingbotvla.models.vla.vision_models.module_utils', teacher_autocast='bfloat16')
    with isolated_rng(390042):
        freeze_batches(args.manifest, dataset, VLADataCollatorWithPacking(), args.output,
                       teacher_targets=teachers, provenance=provenance)


def checkpoint_state(path):
    path = Path(path)
    step = int(path.name.removeprefix('global_step_'))
    for part in ('model', 'optimizer'):
        shards = list((path / part).glob('*.distcp'))
        if len(shards) != 128 or not (path / part / '.metadata').is_file() or any(shard.stat().st_size == 0 for shard in shards):
            raise ValueError(f'Incomplete saved checkpoint: {part}')
    extras = sorted((path / 'extra_state').glob('*.pt'))
    if len(extras) != 8:
        raise ValueError('Complete checkpoint needs all eight extra states')
    state = None
    history_signature = None
    from History.state_audit import fingerprint
    for extra in extras:
        saved = torch.load(extra, map_location='cpu', weights_only=False)
        if saved['global_step'] != step or saved['lr_scheduler']['last_epoch'] != step:
            raise ValueError('Checkpoint step/scheduler mismatch')
        saved_history = saved.get('history')
        if saved_history and saved_history.get('policy') == 'visual10500_unramped_global_clean_subset_v1':
            saved_history = saved_history['history']
        signature = fingerprint(saved_history.get('encoder') if saved_history else None)
        if history_signature is not None and signature != history_signature:
            raise ValueError('History weights differ across checkpoint ranks')
        history_signature = signature
        if state is None:
            state = saved_history
    return step, state


def load_model(arguments, checkpoint=None, weights=None, step=None):
    from lingbotvla.models import build_foundation_model
    config, keywords = training_config(arguments)
    model = build_foundation_model(
        config_path=arguments.model.config_path, config_cls=config,
        weights_path=weights or arguments.model.model_path,
        torch_dtype='float32' if arguments.train.enable_mixed_precision else 'bfloat16',
        init_device='cuda', force_use_huggingface=arguments.model.force_use_huggingface,
        config_kwargs=keywords, moe_implementation=arguments.model.moe_implementation)
    if checkpoint:
        step, saved_history = checkpoint_state(checkpoint)
        from lingbotvla.checkpoint.format_utils import dcp_to_torch_state_dict
        state = dcp_to_torch_state_dict(checkpoint)
        model.load_state_dict(state, strict=True)
        del state
    else:
        history_path = Path(weights) / 'history.pt'
        saved_history = torch.load(history_path, map_location='cpu', weights_only=False) if history_path.exists() else None
        proof = Path(weights) / 'VERIFIED.json'
        if proof.exists() and json.loads(proof.read_text())['step'] != step:
            raise ValueError('Export step mismatch')
    model.requires_grad_(False)
    from lingbotvla.distributed.torch_parallelize import build_parallelize_model
    model = build_parallelize_model(
        model, enable_full_shard=arguments.train.enable_full_shard,
        enable_mixed_precision=arguments.train.enable_mixed_precision, enable_fp32=arguments.train.enable_fp32,
        enable_gradient_checkpointing=False, init_device='cuda', enable_fsdp_offload=False, fsdp_kwargs={},
        basic_modules=model._no_split_modules if arguments.train.module_fsdp_enable else None,
        enable_reentrant=arguments.train.enable_reentrant, enable_forward_prefetch=arguments.train.enable_forward_prefetch,
        fsdp_llm_blocks=False, ignore_norm=False, use_depth_align=bool(arguments.train.align_params),
        split_fused_experts_from_decoder_fsdp=arguments.train.split_fused_experts_from_decoder_fsdp,
        vlm_fsdp=arguments.train.vlm_fsdp, use_future_image=arguments.data.use_future_image)
    model.eval()
    history = SimpleNamespace(enabled=saved_history is not None, encoder=None)
    if saved_history:
        encoder = HistoryEncoder(kind=saved_history['kind'], kinematics=saved_history.get('kinematics'),
                                 bounded_gates=saved_history.get('bounded_gates', False))
        encoder.load_state_dict(saved_history['encoder'], strict=True)
        history.encoder = encoder.cuda().eval()
        history.encoder.requires_grad_(False)
    return model, history, step


@contextmanager
def training_moe_path():
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert
    inference_kernel = qwen2_action_expert.robby_moe_forward
    qwen2_action_expert.robby_moe_forward = None
    try:
        yield
    finally:
        qwen2_action_expert.robby_moe_forward = inference_kernel


@contextmanager
def frozen_moe_buffers(model):
    buffers = {name: value.clone() for name, value in model.named_buffers()
               if any(part in name for part in ('tokens_per_expert', 'expert_bias', 'bias_update', 'num_batches_tracked'))}
    try:
        yield
    finally:
        for name, value in model.named_buffers():
            if name in buffers:
                value.copy_(buffers[name])


@torch.no_grad()
def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    index = json.loads((Path(args.inputs) / 'READY.json').read_text())
    source = index['provenance']
    if file_sha256(source['training_config']) != source['config_sha256']:
        raise ValueError('Frozen training config changed')
    arguments = training_arguments(source['training_config'])
    from lingbotvla.distributed.parallel_state import init_parallel_state
    torch.cuda.set_device(0)
    dist.init_process_group('nccl', init_method='file://' + str(output.resolve() / 'distributed_store'), rank=0, world_size=1)
    init_parallel_state(dp_size=1, dp_replicate_size=1, dp_shard_size=1, dp_mode=arguments.train.data_parallel_mode)
    model, history, step = load_model(arguments, args.checkpoint, args.weights, args.step)
    evidence = []
    for entry in index['batches']:
        payload = move_batch(load_frozen_batch(args.inputs, entry), 'cuda')
        batch, donor = payload['batch'], payload['donor']
        conditions = ('normal', 'off', 'other_episode', 'oscillation') if history.enabled and donor is not None else ('normal',)
        for condition in conditions:
            with isolated_rng(390042), training_moe_path(), frozen_moe_buffers(model), isolated_visual_cache(model), capture_visual_counts(model) as visual:
                residual, action, active = history_residual(batch, history, condition, donor, seed=190042 + entry['rank'])
                inputs = {key: value for key, value in batch.items() if not key.startswith('history_') and
                          key not in ('rep_id', 'pil_images', 'future_pil_images', 'future_video_effective_fps')}
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=arguments.train.enable_mixed_precision):
                    result = model(**inputs, **payload['targets'], state_residual=residual,
                                   action_residual=action, history_active=active)
                losses = result[6]['batch_mean_losses'].detach().float().cpu().tolist()
                if not np.isfinite(losses).all() or not torch.isfinite(result[0]).all():
                    raise FloatingPointError('Nonfinite offline probe loss')
                expected = entry['audit']['expected_visual_features']
                if visual['actual_visual_features'] != expected or visual['actual_image_placeholder_tokens'] != expected:
                    raise ValueError('Image placeholders and visual features disagree')
                row = dict(step=step, cohort=entry['cohort'], condition=condition, rank=entry['rank'],
                           manifest_sha256=index['manifest_sha256'], input_sha256=entry['sha256'],
                           samples=payload['samples'], action_losses=losses, mean_action_loss=float(np.mean(losses)),
                           noise_sha256=entry['noise_sha256'], time_sha256=entry['time_sha256'], visual=visual,
                           full_loss=float(result[0]), eval_mode=not model.training, loss_path='full_training_forward',
                           mixed_precision='training_FSDP2_policy_single_rank', moe_path='fused_moe_forward')
                with (output / f'fixed_probes_rank{entry["rank"]}.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                evidence.append(dict(rank=entry['rank'], cohort=entry['cohort'], condition=condition,
                                     mean_action_loss=row['mean_action_loss'], visual=visual))
                print(f'OFFLINE_PROBE step={step} rank={entry["rank"]} cohort={entry["cohort"]} condition={condition} loss={row["mean_action_loss"]}', flush=True)
        del payload, batch, donor, inputs, result
    result = dict(passed=True, step=step, checkpoint=args.checkpoint, weights=args.weights, inputs=args.inputs,
                  inputs_sha256=file_sha256(Path(args.inputs) / 'READY.json'), history=history.enabled,
                  history_kind=history.encoder.kind if history.enabled else None, records=evidence)
    with (output / 'result.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    freezer = subparsers.add_parser('freeze')
    for field in ('config', 'manifest', 'output'):
        freezer.add_argument('--' + field, required=True)
    runner = subparsers.add_parser('run')
    for field in ('inputs', 'output'):
        runner.add_argument('--' + field, required=True)
    model = runner.add_mutually_exclusive_group(required=True)
    model.add_argument('--checkpoint')
    model.add_argument('--weights')
    runner.add_argument('--step', type=int)
    args = parser.parse_args()
    try:
        if args.command == 'freeze':
            freeze(args)
        else:
            if args.weights and args.step is None:
                raise ValueError('Export probes require an explicit checkpoint step')
            run(args)
    except Exception as error:
        traceback.print_exc()
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        error_path = output / 'error.json'
        if not error_path.exists():
            with error_path.open('x') as stream:
                json.dump(dict(passed=False, error=repr(error), traceback=traceback.format_exc(),
                               training_unaffected=True), stream, indent=2)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
