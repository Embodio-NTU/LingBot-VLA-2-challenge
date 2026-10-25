"""Offline saved-fixture ablations. No simulator, expert collection, or retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import traceback

import numpy as np

from summarize_action_sensitivity import CONDITIONS, CONVEX_CONDITIONS, require, summarize

RUN = '05b1d7974e7040dbaddcd2f6d424d6fb'
WEIGHTS = '5a49afec050609a61e9bf4c0fc1f6ee770ef6806f7b5c7e89e9da98b3c3f9049'
BASE = 'e7341433e5803024862260a52f072d3ab6af6b0e142bb712ac1bbc9f118b2ea3'
SEEDS = [1000000, 1000001]
CODE_NAMES = ('run_action_sensitivity.py', 'action_sensitivity_hooks.py', 'summarize_action_sensitivity.py',
              'full_policy.py', 'full_checkpoint.py', 'checkpoint_tearer.py', 'export_full_checkpoint.py',
              'run_sensitivity_shards.py', 'convex_checkpoint.py', 'segment_checkpoint.py', 'merge_segment_checkpoint.py',
              'segment_contract.py', 'single_compact_file.py', 'single_segment_checkpoint.py')


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def checkpoint_identity(identity_path=None):
    if identity_path is None:
        return dict(run_id=RUN, step=600, checkpoint_weights_sha256=WEIGHTS, frozen_base_manifest_sha256=BASE)
    identity = json.loads(Path(identity_path).read_text())
    require(set(identity) == {'run_id', 'step', 'checkpoint_weights_sha256',
                             'frozen_base_manifest_sha256', 'checkpoint_manifest_sha256', 'topology'},
            'Incomplete explicit checkpoint identity')
    require(identity['topology'] in ('convex_replace_v2', 'segment_residual_v3') and type(identity['step']) is int and identity['step'] >= 0,
            'Unsupported sensitivity identity')
    for key in ('checkpoint_weights_sha256', 'frozen_base_manifest_sha256', 'checkpoint_manifest_sha256'):
        require(re.fullmatch('[0-9a-f]{64}', identity[key]) is not None, 'Invalid identity hash')
    return identity


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def identity_barrier(args, report, fixture_ids):
    """No shard starts meaningful ablations until all 40 seam cases pass."""
    if args.shard_count == 1:
        return
    ready = {key: report[key] for key in ('identity', 'layout', 'code_sha256', 'fixture_manifest_sha256')}
    ready.update(shard_index=args.shard_index, shard_count=args.shard_count,
                 fixture_ids=[f['id'] for f in report['fixtures']],
                 identity_cases=2 * len(report['fixtures']))
    atomic_json(args.out / 'identity_ready.json', ready)
    report['stage'] = 'global_identity_barrier'
    report['status'] = 'WAITING_FOR_ALL_IDENTITY_CHECKS'
    atomic_json(args.out / 'measurements.json', report)
    deadline = time.monotonic() + 1800
    while True:
        peers = []
        for i in range(args.shard_count):
            folder = args.barrier_root / f'shard_{i:02d}'
            status_file = folder / 'measurements.json'
            if status_file.is_file():
                require(json.loads(status_file.read_text())['status'] != 'FAILED_NO_RETRY', 'Peer shard failed; no ablations permitted')
            marker = folder / 'identity_ready.json'
            if not marker.is_file():
                break
            peer = json.loads(marker.read_text())
            require(peer['shard_index'] == i and peer['shard_count'] == args.shard_count,
                    'Wrong identity barrier shard')
            require(peer['fixture_ids'] == fixture_ids[i::args.shard_count] and
                    peer['identity_cases'] == 2 * len(peer['fixture_ids']), 'Wrong identity barrier coverage')
            for key in ('identity', 'layout', 'code_sha256', 'fixture_manifest_sha256'):
                require(peer[key] == ready[key], 'Identity barrier mismatch: ' + key)
            peers.append(peer)
        if len(peers) == args.shard_count:
            require(sum(p['identity_cases'] for p in peers) == 40, 'Incomplete global identity coverage')
            report['global_identity_cases_passed'] = 40
            return
        require(time.monotonic() < deadline, 'Identity barrier timeout')
        time.sleep(1)


def fixtures_from_manifest(path):
    manifest = json.loads(path.read_text())
    complete = path.with_name('COMPLETE.json')
    if complete.is_file():
        require(json.loads(complete.read_text())['fixtures_sha256'] == digest(path), 'Frozen fixture manifest changed')
    require(manifest['schema'] == 'action_sensitivity_fixtures_v1', 'Unknown fixture schema')
    require(manifest['depth_mode'] in ('gt', 'cached_calibrated_fixture'), 'Explicit fixture depth mode required')
    fixtures = manifest['fixtures']
    require(len(fixtures) == 20 and len({f['id'] for f in fixtures}) == 20, 'Need 20 unique saved fixtures')
    require(len({f['sha256'] for f in fixtures}) == 20, 'Duplicate fixture bytes')
    result = []
    for item in fixtures:
        source = (path.resolve().parent / item['path']).resolve()
        require(digest(source) == item['sha256'], 'Fixture hash mismatch: ' + item['id'])
        with np.load(source, allow_pickle=False) as saved:
            data = {k: saved[k].copy() for k in ('rgb', 'intrinsics', 'state', 'instruction', 'depth_m')}
        require(data['rgb'].shape == (3, 240, 320, 3) and data['rgb'].dtype == np.uint8, 'Bad fixture RGB')
        for key, shape in [('intrinsics', (3, 3, 3)), ('state', (14,)), ('depth_m', (3, 240, 320))]:
            require(data[key].shape == shape and np.isfinite(data[key]).all(), 'Bad fixture ' + key)
        require((data['depth_m'] >= 0).all(), 'Negative metric GT depth')
        require((data['intrinsics'][:, 0, 0] > 0).all() and (data['intrinsics'][:, 1, 1] > 0).all(), 'Bad focal lengths')
        require(data['instruction'].shape == () and data['instruction'].dtype.kind == 'U', 'Instruction must be a Unicode scalar')
        data['instruction'] = str(data['instruction'].item())
        require(bool(data['instruction'].strip()), 'Empty fixture instruction')
        require(item['configuration'] in ('demo_clean', 'demo_randomized') and bool(item['task']), 'Missing scene metadata')
        result.append((item, data))
    return manifest, result


def run(args, fixture_manifest, fixtures, report):
    # A shell parent owns this open descriptor until this GPU process exits.
    # Do not invoke before the training owner confirms the checkpoint-safe handoff.
    import fcntl
    lock_path = Path('/data/jiarui/experiments') / (args.gpu_uuid + '.lock')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == args.gpu_uuid, 'Select exactly the handed-off GPU UUID')
    require(os.fstat(args.lock_fd).st_ino == lock_path.stat().st_ino and
            os.fstat(args.lock_fd).st_dev == lock_path.stat().st_dev, 'Wrong inherited GPU lock')
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    require(not any(line.split(',')[0].strip() == args.gpu_uuid for line in active.splitlines()), 'Handed-off GPU still has a compute process')
    import torch
    from action_sensitivity_hooks import SensitivityHooks, prefix_layout
    from full_policy import load_policy
    torch.set_num_threads(2)
    require(torch.cuda.device_count() == 1, 'One GPU required')
    report['hardware'] = dict(gpu_uuid=args.gpu_uuid, gpu_name=torch.cuda.get_device_name(0),
                              capability=list(torch.cuda.get_device_capability(0)),
                              torch=torch.__version__, cuda=torch.version.cuda)
    started = time.perf_counter()
    report['stage'] = 'model_load'
    identity = checkpoint_identity(args.identity_json)
    if 'checkpoint_manifest_sha256' in identity:
        require(digest(args.checkpoint / 'manifest.json') == identity['checkpoint_manifest_sha256'], 'Changed checkpoint pack')
    policy = load_policy(args.checkpoint, frozen_base=args.frozen_base, expected_run_id=identity['run_id'],
                         expected_step=identity['step'], depth_mode=fixture_manifest['depth_mode'])
    report['load_seconds'] = time.perf_counter() - started
    require(policy.receipt['weights_sha256'] == identity['checkpoint_weights_sha256'] and
            policy.receipt['frozen_base_manifest_sha256'] == identity['frozen_base_manifest_sha256'],
            'Wrong checkpoint or frozen base identity')
    report['identity'].update(identity)
    convex = getattr(policy.adapter, 'topology', None) in ('convex_replace_v2', 'segment_residual_v3')
    conditions = CONVEX_CONDITIONS if convex else CONDITIONS
    gates = [float(layer.effective_gain().detach().cpu()) if convex else
             float((.5 * layer.theta.detach().float().tanh()).cpu()) for layer in policy.adapter.layers]
    report['effective_gates'] = dict(values=gates, max_abs=max(map(abs, gates)))
    if convex:
        require(identity.get('topology') == policy.adapter.topology, 'Missing explicit convex/segment identity')
        report['saved_inference'] = policy.receipt['saved_inference']
        report['protocol']['topology'] = policy.adapter.topology
        if policy.adapter.topology == 'segment_residual_v3':
            report['identity']['segment_layout'] = policy.receipt['segment_layout']
            report['protocol']['segment_residual'] = 'Retain the trained rank8 segment residuals in every condition; narrow masks after residual and frozen img_emb'
        definitions = report['protocol']['perturbation_definitions']
        del definitions['vlm_off(theta=0)']
        definitions['vlm_off(gain=0,gates=0)'] = 'Zero saved schedule gain AND all40 learned gate offsets; restore both; full CLIP port restored'
        definitions['t5_empty_vlm_off'] = 'Direct T5 empty plus scheduled gain and all40 offsets zero'
        definitions['payload_masks_note'] = 'Mask narrowing also changes masked RMS matching in the pinned v2 layer'
        # Keep the 11 condition keys exact; attach the extra semantic note separately.
        report['protocol']['payload_rms_semantics'] = definitions.pop('payload_masks_note')
        definitions['clip_off'] = 'Zero only depth CLIP contribution before convex mix; VLM contribution remains g*VLM; RGB prefill unchanged'
    from prismwam.deployment.policy import PROMPT_TEMPLATE
    report['stage'] = 'empty_text_preparation'
    with torch.inference_mode():
        empty_context = policy.model._resolve_inference_language_context(
            prompt=PROMPT_TEMPLATE.format(task=''), context=None, context_mask=None)
    original_inputs = policy._prefix_inputs
    layouts = []
    def checked_inputs(sample):
        inputs = original_inputs(sample)
        current = prefix_layout(policy.prefix.flow, inputs, 286)
        if getattr(policy.adapter, 'topology', None) == 'segment_residual_v3':
            bounds = policy.adapter.segment_bounds(286)
            require({n: [a, b] for n, a, b in bounds} == current, 'Residual and sensitivity segment maps differ')
        require(not layouts or current == layouts[0], 'Fixture token layout changed')
        if not layouts:
            layouts.append(current)
            report['layout'] = current
        return inputs
    policy._prefix_inputs = checked_inputs
    report['status'] = 'RUNNING_BASELINES_AND_IDENTITY'
    atomic_json(args.out / 'measurements.json', report)

    def predict(index, data, condition, seed):
        report['current_trial'] = dict(fixture=index, condition=condition, seed=seed)
        report['stage'] = 'policy_forward'
        atomic_json(args.out / 'measurements.json', report)
        policy.reset()
        policy.observe(**data, step=0)
        if condition == 'baseline':
            action, metric = policy.predict(seed=seed)
            hook_receipt = None
        else:
            with SensitivityHooks(policy, condition, seed, empty_context, layouts[0]) as hooks:
                action, metric = policy.predict(seed=seed)
                hook_receipt = hooks.receipt()
        require(action.shape == (32, 14) and np.isfinite(action).all(), 'Invalid action output')
        report['stage'] = 'record_write'
        name = f'fixture_{index:02d}_{condition.replace("(theta=0)", "")}_{seed}.npy'
        path = args.out / name
        with path.open('xb') as stream:
            np.save(stream, action, allow_pickle=False)
        record = dict(path=name, sha256=digest(path), seed=seed, metric=metric, hooks=hook_receipt)
        report['completed_forwards'] += 1
        print(json.dumps(dict(fixture=index, condition=condition, seed=seed,
                              completed=report['completed_forwards'], latency_s=metric['latency_s'],
                              peak_allocated_bytes=metric['peak_allocated_bytes'])), flush=True)
        return action, record

    assigned = list(enumerate(fixtures))[args.shard_index::args.shard_count]
    # Global barrier below covers all 40 cases across disjoint shards.
    for index, (item, data) in assigned:
        row = dict(id=item['id'], input_sha256=item['sha256'], task=item['task'],
                   configuration=item['configuration'], scene_seed=item.get('scene_seed'),
                   baseline=[], conditions={k: [] for k in conditions}, payload_seam_bitwise_equal=False)
        report['fixtures'].append(row)
        for seed in SEEDS:
            baseline, record = predict(index, data, 'baseline', seed)
            row['baseline'].append(record)
            atomic_json(args.out / 'measurements.json', report)
            identity, record = predict(index, data, 'payload_all286', seed)
            row['conditions']['payload_all286'].append(record)
            # Preserve the failed identity output and report before raising.
            atomic_json(args.out / 'measurements.json', report)
            report['stage'] = 'identity_verification'
            require(baseline.dtype == identity.dtype and baseline.tobytes() == identity.tobytes(),
                    f'Bitwise identity seam failed on fixture {index}, seed {seed}')
            require(record['hooks']['payload_seam_bitwise_equal'], 'Payload identity failed')
        row['payload_seam_bitwise_equal'] = True
        atomic_json(args.out / 'measurements.json', report)
    identity_barrier(args, report, [item['id'] for item, _ in fixtures])
    report['status'] = 'RUNNING_ABLATIONS'
    for (index, (_, data)), row in zip(assigned, report['fixtures']):
        for condition in conditions[1:]:
            for seed in SEEDS:
                _, record = predict(index, data, condition, seed)
                row['conditions'][condition].append(record)
                atomic_json(args.out / 'measurements.json', report)
    require(report['completed_forwards'] == 24 * len(assigned), 'Wrong forward count')
    report['status'] = 'COMPLETE' if args.shard_count == 1 else 'SHARD_COMPLETE'
    report['total_seconds'] = time.perf_counter() - started
    if args.shard_count == 1:
        atomic_json(args.out / 'summary.json', summarize(report, args.out.resolve()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identity-json', type=Path, help='Explicit v2/v3 run/step/weights/base/manifest hashes and topology')
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--validate-fixtures-only', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--frozen-base', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--gpu-uuid')
    parser.add_argument('--lock-fd', type=int, default=9)
    parser.add_argument('--action-columns', type=int, nargs='+')
    parser.add_argument('--count-threshold', choices=['per_fixture_jitter', 'global_mean_jitter'])
    parser.add_argument('--code-manifest', type=Path, help='Published code commit and SHA256 files for extracted checkouts')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--barrier-root', type=Path)
    args = parser.parse_args()
    fixture_manifest, fixtures = fixtures_from_manifest(args.fixtures)
    if args.validate_fixtures_only:
        print(json.dumps(dict(status='PASS_CPU_FIXTURE_VALIDATION', fixtures=len(fixtures),
                              manifest_sha256=digest(args.fixtures), expert_attempts=0, policy_episodes=0)))
        return
    require(all([args.checkpoint, args.frozen_base, args.out, args.gpu_uuid, args.action_columns,
                 args.count_threshold]), 'Specify checkpoint, frozen base, output, GPU, metric columns and count threshold')
    require(not {6, 13}.intersection(args.action_columns) and
            all(0 <= i < 14 for i in args.action_columns), 'Radian metric must exclude grippers')
    require(args.shard_count in (1, 8) and 0 <= args.shard_index < args.shard_count, 'Use one worker or eight disjoint shards')
    if args.shard_count > 1:
        require(args.barrier_root and args.out.resolve() == (args.barrier_root / f'shard_{args.shard_index:02d}').resolve(), 'Wrong shard output/barrier directory')
    code_hashes = {name: digest(Path(__file__).with_name(name)) for name in CODE_NAMES}
    require(args.code_manifest, 'Provide published code manifest; do not infer identity from an extracted checkout')
    code_manifest = json.loads(args.code_manifest.read_text())
    commit = code_manifest['commit']
    require(re.fullmatch('[0-9a-f]{40}', commit) and code_manifest['files'] == code_hashes,
            'Evaluation code differs from the declared published snapshot')
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(schema='action_sensitivity_measurements_v1', status='STARTING',
                  identity=dict(eval_code_commit=commit), fixtures=[], completed_forwards=0,
                  expert_attempts=0, policy_episodes=0, infrastructure_errors=[], policy_errors=[],
                  fixture_manifest_sha256=digest(args.fixtures),
                  depth_mode=fixture_manifest['depth_mode'],
                  shard_index=args.shard_index, shard_count=args.shard_count,
                  fixture_indices=list(range(20))[args.shard_index::args.shard_count],
                  code_sha256=code_hashes,
                  protocol=dict(units='rad', action_shape=[32, 14], action_columns=args.action_columns,
                    action_units=['rad'] * 6 + ['gripper'] + ['rad'] * 6 + ['gripper'],
                    trial_seeds=SEEDS, aggregation='mean_fixture_rms', jitter_method='two_seed_action_rms',
                    count_threshold=args.count_threshold, comparison=fixture_manifest['comparison'],
                    fixture_provenance=fixture_manifest['provenance'],
                    reference_script_sha256=fixture_manifest.get('reference_script_sha256'),
                    reference_fixture_manifest_sha256=fixture_manifest.get('reference_fixture_manifest_sha256'),
                    denormalization='Pinned parent500 ActionStatistics; raw 32x14 output, no gripper clipping',
                    jitter_definition='RMS(baseline seed1000000, baseline seed1000001); global denominator mean of 20 jitters',
                    noise_seed_handling='Condition paired with same-seed unpatched baseline; depth_noise normal(0,1) generator on depth device, seed=trial_seed+zero_based_call_index',
                    mask_handling='Preserve prefix padding; intersect selected spans. T5 replaces first128 mask positions; proprio position128 unchanged.',
                    perturbation_definitions={
                        'payload_all286': 'Both hooks installed, unchanged payload objects and predict_noise kwargs; bitwise action equality required',
                        'payload_lang_query88': 'Keep language and current/future query mask positions only',
                        'payload_query16': 'Keep current/future query mask positions only',
                        'payload_lang72': 'Keep language mask positions only',
                        'payload_patch198': 'Keep camera blocks including six vision boundary tokens only',
                        'vlm_off(theta=0)': 'Set all40 theta gates to0, restore after prediction',
                        't5_empty': 'Direct depth/action first128 T5 tokens and mask from empty task template; true-prompt RGB prefill unchanged',
                        't5_empty_vlm_off': 'Direct T5 empty plus all40 theta0',
                        'depth_zero': 'Zero three future depth latents at each10 denoising calls, preserve current depth_condition',
                        'depth_noise': 'Replace three future depth latents with seeded standard normal at each10 calls, preserve current depth_condition',
                        'clip_off': 'depth_clip_keep=false gates only depth cross-attention CLIP contribution; RGB prefill and encoder unchanged'}))
    def stop_signal(signum, frame):
        raise KeyboardInterrupt('Shard stop requested')
    signal.signal(signal.SIGTERM, stop_signal)
    try:
        run(args, fixture_manifest, fixtures, report)
    except BaseException as error:
        report['status'] = 'FAILED_NO_RETRY'
        record = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        target = 'policy_errors' if report.get('stage') in ('policy_forward', 'identity_verification') and not isinstance(error, (OSError, ImportError, MemoryError)) and type(error).__name__ != 'OutOfMemoryError' else 'infrastructure_errors'
        report[target].append(record)
        raise
    finally:
        atomic_json(args.out / 'measurements.json', report)


if __name__ == '__main__':
    main()
