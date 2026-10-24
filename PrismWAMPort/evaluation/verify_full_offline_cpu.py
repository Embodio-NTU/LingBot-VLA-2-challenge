"""Strict CPU reload using packaged code, with original inputs/network blocked.

Python audit hooks are an additional regression check, not an OS network sandbox.
This executes no model forward and does not test GPU kernels or the simulator.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

sys.dont_write_bytecode = True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--expected-run-id', required=True)
    p.add_argument('--expected-step', type=int, required=True)
    p.add_argument('--expected-weights-sha256', required=True)
    p.add_argument('--deny-input-root', type=Path, action='append', required=True)
    p.add_argument('--empty-hf-home', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    root = a.checkpoint.resolve()
    denied = [path.resolve() for path in a.deny_input_root]
    if a.empty_hf_home.exists():
        raise ValueError('Use a new empty Hugging Face cache directory')
    a.empty_hf_home.mkdir(parents=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HOME=str(a.empty_hf_home.resolve()), TOKENIZERS_PARALLELISM='false')
    counts = dict(network_attempts=0, original_input_open_attempts=0)
    def audit(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo'):
            counts['network_attempts'] += 1
            raise RuntimeError('Network access forbidden in offline CPU validation')
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).absolute()
            if any(path.is_relative_to(prefix) for prefix in denied):
                counts['original_input_open_attempts'] += 1
                raise RuntimeError('Original model input access forbidden: ' + str(path))
    sys.addaudithook(audit)
    sys.path.insert(0, str(root / 'code/PrismWAMPort/evaluation'))
    import torch
    from full_checkpoint import FullCheckpoint, require, write_json
    from full_policy import load_components, preprocessing
    torch.set_num_threads(2)
    start = time.monotonic()
    bundle = FullCheckpoint(root, expected_run_id=a.expected_run_id, expected_step=a.expected_step)
    require(bundle.manifest['files']['model.safetensors']['sha256'] == a.expected_weights_sha256,
            'Unexpected weights identity')
    prefix, model, adapter = load_components(bundle, 'cpu')
    preprocessing(bundle)
    require(not torch.cuda.is_initialized(), 'CPU validation initialized CUDA')
    require(not any(counts.values()), 'Offline audit recorded forbidden access')
    receipt = dict(status='PASS_CPU_STRICT_ARCHITECTURE_PREPROCESSING_OFFLINE_RELOAD',
                   run_id=a.expected_run_id, step=a.expected_step, source_schema=bundle.manifest['source_schema'],
                   weights_sha256=a.expected_weights_sha256, weights_bytes=(root/'model.safetensors').stat().st_size,
                   tensor_count=len(bundle.manifest['tensors']),
                   shared_rgb_depth_blocks=model.rgb_expert.blocks is model.video_expert.blocks,
                   all_finite=True, cuda_initialized=False, gpu_inference=False,
                   policy_episodes=0, expert_attempts=0, infrastructure_errors=0,
                   audit_scope='Python open/socket audit hooks plus HF offline and empty cache; not an OS sandbox',
                   **counts, elapsed_seconds=time.monotonic()-start,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(a.report, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
