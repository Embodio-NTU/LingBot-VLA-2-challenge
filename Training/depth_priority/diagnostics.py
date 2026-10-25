"""Fixed-input diagnostics; the worker never shares an optimizer or process with training."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import traceback
import types

import torch
import torch.nn.functional as F


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    return value


def save_probe_inputs(output, step, batch, clean_pixels, targets):
    directory = Path(output) / 'diagnostic_inputs'
    directory.mkdir(exist_ok=True)
    path = directory / f'resume_{step}.pt'
    if path.exists():
        raise FileExistsError(path)
    payload = dict(step=step, batch=cpu_tree(batch), clean_pixels=cpu_tree(clean_pixels),
                   targets=cpu_tree(targets), clean_reference='same_geometry_without_appearance_corruption')
    temporary = path.with_suffix('.partial')
    with temporary.open('xb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)
    print(f'DIAGNOSTIC_INPUTS_READY {path}', flush=True)


def parameter_groups(model):
    named = list(model.named_parameters())
    pattern = re.compile(r'language_model\.layers\.(\d+)\.')
    layers = sorted({int(m.group(1)) for name, _ in named if (m := pattern.search(name))})[-4:]
    groups = {f'vlm_layer_{layer}': [(name, p) for name, p in named
              if (m := pattern.search(name)) and int(m.group(1)) == layer] for layer in layers}
    groups['current_query'] = [(n, p) for n, p in named if n.endswith('.depth_align_embs')]
    groups['future_query'] = [(n, p) for n, p in named if n.endswith('.future_depth_align_embs')]
    if len(layers) != 4 or any(not values for values in groups.values()):
        raise ValueError('Expected four VLM tail layers and both depth query embeddings')
    return groups


def norm_report(action, depth):
    a = math.sqrt(sum(float(g.float().square().sum()) for g in action if g is not None))
    d = math.sqrt(sum(float(g.float().square().sum()) for g in depth if g is not None))
    return dict(action_grad_norm=a, depth_grad_norm=d,
                depth_action_grad_ratio=d/a if a > 1e-12 else None,
                action_zero=a <= 1e-12)


def cosine_queries(left, right):
    if left.shape != right.shape:
        raise ValueError('Query positions do not match')
    return float(F.cosine_similarity(left.float(), right.float(), dim=-1).mean())


def evaluate(config_path, checkpoint, inputs_path, output):
    from History.offline_probes import training_arguments, training_config, training_moe_path
    from lingbotvla.models import build_foundation_model, build_processor
    from lingbotvla.checkpoint.format_utils import dcp_to_torch_state_dict
    from lingbotvla.distributed.parallel_state import init_parallel_state
    from depth_priority.schedule import DepthPriority
    import torch.distributed as dist
    import tempfile

    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    rendezvous = tempfile.mktemp(prefix='depth-probe-pg-')
    dist.init_process_group('nccl', init_method='file://' + rendezvous, rank=0, world_size=1)
    init_parallel_state(dp_size=1, dp_replicate_size=1, dp_shard_size=1, tp_size=1,
                        ep_size=1, pp_size=1, cp_size=1, ulysses_size=1, dp_mode='fsdp2')
    args = training_arguments(config_path)
    config, keywords = training_config(args)
    step = int(Path(checkpoint).name.removeprefix('global_step_'))
    print(f'DIAGNOSTIC_LOAD step={step}', flush=True)
    model = build_foundation_model(config_path=args.model.config_path, config_cls=config,
        weights_path=args.model.model_path, torch_dtype='float32', init_device='cuda',
        force_use_huggingface=args.model.force_use_huggingface, config_kwargs=keywords,
        moe_implementation=args.model.moe_implementation)
    state = dcp_to_torch_state_dict(checkpoint)
    model.load_state_dict(state, strict=True)
    del state
    model.eval().requires_grad_(False)
    groups = parameter_groups(model)
    named = [item for values in groups.values() for item in values]
    parameters = [p for _, p in named]
    for p in parameters:
        p.requires_grad_(True)
    captured = {}
    original = model.model.depth_emb_forward

    def capture(self, hidden_states, depth_targets=None, img_masks=None, future_depth_targets=None):
        captured['current'] = self._current_depth_task_tokens(hidden_states, num_images=img_masks.shape[1]).detach().clone()
        captured['future'] = self._future_depth_task_tokens(hidden_states).detach().clone()
        return original(hidden_states, depth_targets, img_masks, future_depth_targets)

    model.model.depth_emb_forward = types.MethodType(capture, model.model)
    processor = build_processor(args.model.tokenizer_path).image_processor
    payload = torch.load(inputs_path, map_location='cpu', weights_only=False)
    batch = payload['batch']
    clean_images = []
    for sample in payload['clean_pixels']:
        clean_images.append(torch.stack([torch.as_tensor(processor(image)['pixel_values']) for image in sample]))
    clean_images = torch.stack(clean_images).to(batch['images'].dtype)
    changed = (batch['images'] != clean_images).flatten(1).any(1)
    indices = changed.nonzero().flatten().tolist()[:8]
    if not indices:
        raise ValueError('Fixed batch has no appearance-augmented pairs')
    schedule = DepthPriority(vars(args.train), args.train.seed, 0)
    current_weight, future_weight = schedule.weights(step)
    action_sum = [None] * len(parameters)
    depth_sum = [None] * len(parameters)
    rows = []
    for index in indices:
        def sample_tree(mapping):
            return {k: v[index:index+1].cuda() if torch.is_tensor(v) else v for k,v in mapping.items()}
        inputs = sample_tree(batch)
        # Isolate image appearance: state/history/token noise is identical and disabled in both passes.
        for key in ('paired_state_noise', 'paired_state_drop'):
            if key in inputs:
                inputs[key] = torch.zeros_like(inputs[key])
        inputs['input_perturbation_gates'] = torch.zeros((1, 5), dtype=torch.bool, device='cuda')
        torch.manual_seed(1700042 + index)
        torch.cuda.manual_seed(1700042 + index)
        inputs['noise'] = torch.randn_like(inputs['actions'])
        inputs['time'] = torch.full((1,), .5, device='cuda')
        targets = sample_tree(payload['targets'])
        with training_moe_path(), torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(**inputs, **targets)
            aug_query = dict(captured)
            depth = result[2] * (current_weight/schedule.base) + result[3] * (future_weight/schedule.future_base)
            action_grads = torch.autograd.grad(result[1], parameters, retain_graph=True, allow_unused=True)
            depth_grads = torch.autograd.grad(depth, parameters, allow_unused=True)
        for destination, gradients in ((action_sum, action_grads), (depth_sum, depth_grads)):
            for i, grad in enumerate(gradients):
                if grad is not None:
                    value = grad.detach().float().cpu() / len(indices)
                    destination[i] = value if destination[i] is None else destination[i] + value
        aug_pred = result[7].detach()
        del action_grads, depth_grads, result, depth
        inputs['images'] = clean_images[index:index+1].cuda()
        with training_moe_path(), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            clean_result = model(**inputs, **targets)
        rows.append(dict(index=index, current_query_cosine=cosine_queries(aug_query['current'], captured['current']),
            future_query_cosine=cosine_queries(aug_query['future'], captured['future']),
            depth_head_cosine=cosine_queries(aug_pred, clean_result[7])))
        print(f'DIAGNOSTIC_SAMPLE {rows[-1]}', flush=True)
        del clean_result, inputs, targets, aug_pred, aug_query
    reports = {}
    cursor = 0
    for name, values in groups.items():
        end = cursor + len(values)
        reports[name] = norm_report(action_sum[cursor:end], depth_sum[cursor:end])
        cursor = end
    tail = sum(len(v) for k,v in groups.items() if k.startswith('vlm_layer_'))
    reports['vlm_tail'] = norm_report(action_sum[:tail], depth_sum[:tail])
    result = dict(step=step, checkpoint=str(checkpoint), input_sha256=hashlib.sha256(Path(inputs_path).read_bytes()).hexdigest(),
        samples=rows, sample_count=len(rows), current_weight=current_weight, future_weight=future_weight,
        depth_query_cosine=sum(r['current_query_cosine'] for r in rows)/len(rows),
        future_depth_query_cosine=sum(r['future_query_cosine'] for r in rows)/len(rows),
        gradients=reports, parameter_names={k:[n for n,_ in v] for k,v in groups.items()},
        protocol='fixed appearance-corrupted pairs; geometry aligned; token/state noise off; weighted current+future depth; norm of mean gradients',
        failed=False)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    from torch.utils.tensorboard import SummaryWriter
    with SummaryWriter(str(output.parent / 'runs')) as writer:
        writer.add_scalar('diagnostics/depth_query_cosine', result['depth_query_cosine'], step)
        writer.add_scalar('diagnostics/future_depth_query_cosine', result['future_depth_query_cosine'], step)
        for group, metrics in reports.items():
            for key, value in metrics.items():
                if value is not None:
                    writer.add_scalar(f'diagnostics/{group}/{key}', value, step)
    print('DIAGNOSTIC_COMPLETE ' + str(output), flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    for name in ('config', 'checkpoint', 'inputs', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    try:
        evaluate(args.config, args.checkpoint, args.inputs, args.output)
    except Exception:
        failure = Path(args.output + '.failed.json')
        failure.parent.mkdir(parents=True, exist_ok=True)
        with failure.open('x') as stream:
            json.dump(dict(failed=True, error=traceback.format_exc()), stream)
        raise


if __name__ == '__main__':
    main()
