"""Full10500 model action equality with absent versus zero-gated history."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from History.frozen_inputs import load_frozen_batch, move_batch, isolated_visual_cache
from History.memory import HistoryEncoder
from History.offline_probes import training_arguments, load_model, training_moe_path
from History.probes import history_residual, isolated_rng
from History.state_audit import fingerprint


@torch.no_grad()
def qualify(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    index = json.loads((Path(args.inputs) / 'READY.json').read_text())
    arguments = training_arguments(index['provenance']['training_config'])
    from lingbotvla.distributed.parallel_state import init_parallel_state
    torch.cuda.set_device(0)
    dist.init_process_group('nccl', init_method='file://' + str(output / 'distributed_store'), rank=0, world_size=1)
    init_parallel_state(dp_size=1, dp_replicate_size=1, dp_shard_size=1, dp_mode=arguments.train.data_parallel_mode)
    model, _, step = load_model(arguments, checkpoint=args.checkpoint)
    stats = json.loads((Path(arguments.train.history_sidecars) / 'normalization.json').read_text())
    with isolated_rng(8042):
        encoder = HistoryEncoder(stats['mean'], stats['std'], kind='target_v2',
            kinematics=stats['kinematics'], bounded_gates=True).cuda().eval()
    initial = dict(state=float(encoder.effective_gate(encoder.state_gate)),
                   action=float(encoder.effective_gate(encoder.action_gate)))
    encoder.state_gate.zero_()
    encoder.action_gate.zero_()
    entry = next(row for row in index['batches'] if row['cohort'] == 'ambiguous')
    payload = move_batch(load_frozen_batch(args.inputs, entry), 'cuda')
    batch = payload['batch']
    residual, action, active = history_residual(batch, SimpleNamespace(enabled=True, encoder=encoder), 'normal')
    if not active.any() or residual.count_nonzero() or action.count_nonzero():
        raise AssertionError('Zero-gate qualification did not exercise valid zero residuals')
    inputs = {key:batch[key] for key in ('images', 'img_masks', 'lang_tokens', 'lang_masks', 'state', 'noise')}
    if 'image_grid_thw' in batch:
        inputs['image_grid_thw'] = batch['image_grid_thw']
    with isolated_rng(42), isolated_visual_cache(model), training_moe_path(), torch.autocast('cuda', dtype=torch.bfloat16):
        reference = model.model.sample_actions(**inputs)
    with isolated_rng(42), isolated_visual_cache(model), training_moe_path(), torch.autocast('cuda', dtype=torch.bfloat16):
        observed = model.model.sample_actions(**inputs, state_residual=residual, action_residual=action)
    if not torch.equal(reference, observed):
        raise AssertionError(f'Zero history changed actions, max_abs={float((reference-observed).abs().max())}')
    result = dict(passed=True, step=step, initial_gates=initial, active=int(active.sum()),
                  action_sha256=fingerprint(reference), elements=reference.numel(), max_abs=0.,
                  contract='same complete10500 tensors, training mixed precision/fused MoE, same RNG, absent history vs gates=0')
    with (output / 'result.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('inputs', 'checkpoint', 'output'):
        parser.add_argument('--' + field, required=True)
    qualify(parser.parse_args())
