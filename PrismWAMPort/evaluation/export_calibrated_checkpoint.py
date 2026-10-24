"""CPU-only strict export for the NEW calibrated run; never resumes training.

Published without execution/validation at the user's request. Only load trusted
training checkpoints: their sampler/RNG payloads use Python pickle.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import uuid

import torch

from verify_snapshot import digest, require, verify_files

RUN_ID = 'e75461d2d31c40319099263b3a7d6586'
SOURCE_COMMIT = 'cd2bc12c8a438a9db5781b8f8ed6428619e8e521'


def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def export(args):
    root = args.run_root.resolve()
    checkpoint = root / f'checkpoint_{args.step:08d}'
    require(not checkpoint.is_symlink(), 'Checkpoint must not be a symlink')
    manifest = json.loads((checkpoint / 'manifest.json').read_text())
    marker = json.loads((checkpoint / 'COMPLETE.json').read_text())
    owner = json.loads((checkpoint / 'owner.json').read_text())
    base_path = root / 'base.json'
    base = json.loads(base_path.read_text())
    require(marker['manifest_sha256'] == digest(checkpoint / 'manifest.json'), 'Incomplete checkpoint')
    require(manifest['base_sha256'] == digest(base_path), 'Wrong run base.json')
    require(manifest['format'] == base['format'] == owner['format'] == 's1_elastic_v1', 'Wrong checkpoint format')
    require(manifest['run_id'] == base['run_id'] == owner['run_id'] == RUN_ID, 'Not the NEW calibrated run')
    require(manifest['step'] == owner['step'] == args.step, 'Wrong checkpoint step')
    require(manifest['world'] == owner['world'], 'Checkpoint world mismatch')
    require(set(manifest['files']) == {'state.pt', *(f'rng_{r}.pt' for r in range(manifest['world']))}, 'Incomplete checkpoint inventory')
    verify_files(checkpoint, manifest)
    provenance = base['provenance']
    policy = provenance['run_policy']
    require(policy['format'] == 's1_calibrated_fresh_v1' and policy['purpose'] == 'formal', 'Wrong run policy')
    require(policy['source_commit'] == SOURCE_COMMIT, 'Unexpected training commit')
    require(policy['initialization'] == 'fresh_adapters_optimizer_sampler', 'Not the fresh calibrated run')
    require(policy['objective'] == 'action_flow_plus_frozen_star_velocity_mse', 'Wrong objective')
    for sources in (provenance['source'], policy['source_sha256']):
        for name, sha in sources.items():
            require(Path(name).name == name, 'Unsafe source filename')
            require(digest(args.source / name) == sha, 'Training source mismatch: ' + name)
    config = provenance['config']
    defaults = dict(lambda_depth=1., lambda_action=1., anchor_depth=0., anchor_action=0., lora_bound=None)
    require(tuple(config.get(k, defaults[k]) for k in defaults) == (0., 1., 0., 1., 1.), 'Wrong calibrated objective/bound')
    calibration = args.calibration_receipt or Path(policy['calibration_receipt'])
    require(digest(calibration) == policy['calibration_receipt_sha256'], 'Calibration receipt mismatch')
    receipt = json.loads(calibration.read_text())
    require(receipt['status'] == 'PASS_FULL_CALIBRATED_CACHE' and receipt['ground_truth_used'] is False, 'Unaccepted calibration')
    require(receipt['manifest_sha256'] == policy['manifest_sha256'] == provenance['data_manifest']['sha256'], 'Calibration/data mismatch')
    require(receipt['calibration_method'] == 'plane_mode_smallest_v1' and receipt['episodes'] == 2500, 'Wrong calibration recipe')
    state = torch.load(checkpoint / 'state.pt', map_location='cpu', weights_only=False)
    optim = state['optim']
    require(optim['update'] == args.step and optim['microstep'] == 0, 'Not an update boundary')
    require(optim['config'] == config, 'Optimizer config mismatch')
    require(state['sampler']['cursor'] == args.step * 1024 and provenance['global_batch'] == 1024, 'Sampler mismatch')
    expected = {'projection.weight': (1280, 2560), 'projection.bias': (1280,)}
    for i in range(40):
        expected[f'layers.{i}.theta'] = ()
        for branch in 'kv':
            expected[f'layers.{i}.vlm_{branch}.a.weight'] = (32, 5120)
            expected[f'layers.{i}.vlm_{branch}.b.weight'] = (5120, 32)
    masters = optim['master']
    require(masters.keys() == expected.keys(), 'Adapter master keys differ')
    for name, tensor in masters.items():
        require(isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == expected[name], 'Bad tensor: ' + name)
        require(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()), 'Nonfinite/non-FP32 master: ' + name)
    out = args.out.absolute()
    require(not out.exists(), 'Output already exists; refusing overwrite')
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_name(out.name + '.pending-' + uuid.uuid4().hex)
    pending.mkdir()
    exported = dict(run_id=RUN_ID, optimizer_step=args.step, global_cursor=state['sampler']['cursor'],
                    parameters=sum(t.numel() for t in masters.values()), optimizer_included=False,
                    frozen_weights_included=False, training_commit=SOURCE_COMMIT,
                    calibration_method=receipt['calibration_method'],
                    calibration_receipt_sha256=digest(calibration))
    require(exported['parameters'] == 29492520, 'Wrong parameter count')
    shutil.copyfile(base_path, pending / 'base.json')
    shutil.copyfile(checkpoint / 'manifest.json', pending / 'source_checkpoint_manifest.json')
    shutil.copyfile(checkpoint / 'COMPLETE.json', pending / 'source_checkpoint_COMPLETE.json')
    shutil.copyfile(calibration, pending / 'calibration_receipt.json')
    write_json(pending / 'config_snapshot.json', config)
    write_json(pending / 'provenance.json', exported)
    write_json(pending / 'run_policy.json', policy)
    with (pending / 'adapter_model.pt').open('xb') as f:
        torch.save(dict(format='lingbot_s1_eval_adapter_fp32_v1', adapter=masters,
                        optimizer_step=args.step, config=config, provenance=exported), f)
        f.flush(); os.fsync(f.fileno())
    files = {}
    for path in pending.iterdir():
        with path.open('rb') as f: os.fsync(f.fileno())
        files[path.name] = dict(bytes=path.stat().st_size, sha256=digest(path))
    write_json(pending / 'snapshot_manifest.json', dict(format='lingbot_s1_eval_snapshot_v1',
               run_id=RUN_ID, optimizer_step=args.step, files=files))
    write_json(pending / 'COMPLETE.json', dict(snapshot_manifest_sha256=digest(pending / 'snapshot_manifest.json')))
    require(not out.exists(), 'Output appeared during export')
    os.rename(pending, out)
    fd = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    print(json.dumps(dict(status='EXPORTED_NOT_GPU_VALIDATED', snapshot=str(out), **exported), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True, help='Contains original base.json and completed checkpoint directory')
    p.add_argument('--step', type=int, default=100)
    p.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--calibration-receipt', type=Path, help='Relocated original completion.json; exact hash still required')
    p.add_argument('--out', type=Path, required=True)
    export(p.parse_args())
