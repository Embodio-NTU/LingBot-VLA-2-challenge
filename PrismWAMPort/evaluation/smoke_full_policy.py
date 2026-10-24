"""One deterministic synthetic GPU forward; no simulator or success-rate claim."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--frozen-base', type=Path, help='Full parent500 dependency for VLM-only export')
    parser.add_argument('--expected-run-id', required=True)
    parser.add_argument('--expected-step', type=int, required=True)
    parser.add_argument('--expected-gpu-name', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1701)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    receipt = dict(status='STARTED', input_fixture='synthetic_rgb_and_metric_depth',
                   depth_source='synthetic_metric_depth_for_kernel_smoke',
                   loader_depth_contract='gt', policy_episodes=0, expert_attempts=0,
                   forward_attempts=0, policy_errors=[], infrastructure_errors=[])
    def save():
        tmp = args.out / 'smoke.pending.json'
        tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False))
        tmp.replace(args.out / 'smoke.json')
    stage = 'hardware'
    start = time.monotonic()
    save()
    try:
        import numpy as np
        import torch
        from full_policy import load_policy
        if torch.cuda.device_count() != 1:
            raise RuntimeError('Expose exactly one explicitly authorized GPU')
        name = torch.cuda.get_device_name(0)
        if name != args.expected_gpu_name:
            raise RuntimeError('Unexpected allocated GPU: ' + name)
        free, total = torch.cuda.mem_get_info(0)
        receipt['hardware'] = dict(name=name, capability=torch.cuda.get_device_capability(0),
                                   free_bytes=free, total_bytes=total)
        stage = 'policy_load'
        policy = load_policy(args.checkpoint, expected_run_id=args.expected_run_id,
                             expected_step=args.expected_step, depth_mode='gt', device='cuda:0',
                             frozen_base=args.frozen_base)
        receipt['load_seconds'] = time.monotonic() - start
        receipt['load'] = dict(policy.receipt, depth_source=receipt['depth_source'])
        receipt['load_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
        stage = 'policy_forward'
        # Fixed fixture chosen independently of policy outcomes. It is not a
        # RoboTwin observation and cannot establish rollout quality or parity.
        rng = np.random.default_rng(args.seed)
        rgb = rng.integers(0, 256, size=(3, 240, 320, 3), dtype=np.uint8)
        k = np.repeat(np.array([[250., 0., 160.], [0., 250., 120.], [0., 0., 1.]],
                               dtype=np.float32)[None], 3, axis=0)
        state = np.zeros(14, dtype=np.float32)
        depth = np.ones((3, 240, 320), dtype=np.float32)
        receipt['forward_attempts'] = 1
        save()
        policy.observe(rgb, k, state, 'Adjust the bottle.', 0, depth)
        actions, metric = policy.predict(seed=args.seed)
        if actions.shape != (32, 14) or not np.isfinite(actions).all():
            raise RuntimeError('Invalid synthetic-smoke actions')
        np.save(args.out / 'actions.npy', actions, allow_pickle=False)
        receipt.update(status='PASS_ONE_SYNTHETIC_FORWARD_NOT_ROLLOUT_EVALUATION',
                       metric=dict(metric, depth_source=receipt['depth_source']),
                       elapsed_seconds=time.monotonic() - start)
        save()
        print(json.dumps(receipt, indent=2), flush=True)
    except BaseException as error:
        category = 'infrastructure_errors' if stage == 'hardware' else 'policy_errors'
        receipt[category].append(dict(stage=stage, error=repr(error), traceback=traceback.format_exc()))
        receipt['status'] = 'STOPPED_NO_RETRY'
        receipt['elapsed_seconds'] = time.monotonic() - start
        save()
        raise


if __name__ == '__main__':
    main()
