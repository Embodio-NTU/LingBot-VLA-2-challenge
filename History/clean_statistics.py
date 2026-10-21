#!/usr/bin/env python3
"""Compute current-relative normalization using only the frozen clean manifest.

Excluded: final raw frame (no next-action training target), t<30, nonfinite
windows. No validation collection, randomized, or padded histories are read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import torch
from History.memory import OFFSETS, quaternion_matrix, relative_features


def compute(manifest_path, raw_root, robot_config, output, pose_offsets=(0., 0.)):
    import yaml
    manifest_bytes = Path(manifest_path).read_bytes()
    manifest = json.loads(manifest_bytes)
    episodes = manifest['episodes']
    if not manifest.get('complete_2500') or len(episodes) != 2500:
        raise ValueError('Require frozen original 2500 clean episodes')
    if len({(r['task'], r['episode']) for r in episodes}) != 2500:
        raise ValueError('Duplicate clean episode')
    rc = yaml.safe_load(Path(robot_config).read_text())
    roots = rc['robot_pose']
    if len(roots) != 1:
        raise ValueError('This statistics version expects shared dual-arm Aloha base')
    base = quaternion_matrix(torch.tensor([roots[0][3:]]*2, dtype=torch.float64))
    count, total, squares, frames = 0, torch.zeros(18, dtype=torch.float64), torch.zeros(18, dtype=torch.float64), 0
    provenance = []
    for row in episodes:
        task, episode = row['task'], row['episode']
        if Path(task).name != task or task not in manifest['tasks'] or episode not in range(50):
            raise ValueError('Unexpected training episode')
        path = Path(raw_root)/task/'aloha-agilex_clean_50/data'/f'episode{episode}.hdf5'
        with h5py.File(path) as f:
            if f.attrs.get('validation_only', False):
                raise ValueError('Validation-only trajectories must never enter training statistics')
            p = torch.from_numpy(__import__('numpy').stack([f['endpose/left_endpose'][:], f['endpose/right_endpose'][:]], 1)).double()
        frames += len(p)-1
        if not torch.isfinite(p).all():
            raise ValueError(f'Nonfinite clean data: {task}/{episode}; investigate before training')
        from History.alignment_corrections import interpolate_pose
        start = 31 if min(pose_offsets) < 0 else 30
        t = torch.arange(start, len(p)-1)
        current, past = [], []
        for arm in range(2):
            current.append(torch.from_numpy(interpolate_pose(p[:,arm].numpy(),t.numpy()+pose_offsets[arm])))
            past.append(torch.from_numpy(interpolate_pose(p[:,arm].numpy(),(t[:,None]-torch.tensor(OFFSETS)).flatten().numpy()+pose_offsets[arm])).reshape(-1,10,7))
        features = relative_features(torch.stack(current,1),torch.stack(past,2),base)[..., :18].reshape(-1,18)
        count += len(features); total += features.sum(0); squares += features.square().sum(0)
        provenance.append(dict(task=task, episode=episode, raw_frames=len(p), eligible_training_frames=len(t),
             pose_array_float64_sha256=hashlib.sha256(p.numpy().tobytes()).hexdigest(),
             manifest_source_hdf5_sha256=row['sha256']))
    mean = total/count
    raw_std = (squares/count-mean.square()).clamp_min(0).sqrt()
    data = dict(mean=mean.tolist(), std=raw_std.clamp_min(1e-6).tolist(), raw_std=raw_std.tolist(),
                normalization='population moments across clean training frames and history slots; age unchanged',
                reference='current t; base-axis translation; relative rotation columns', offsets=list(OFFSETS), pose_offsets=list(pose_offsets),
                manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                robot_config_sha256=hashlib.sha256(Path(robot_config).read_bytes()).hexdigest(),
                training_frames=frames, eligible_training_frames=count//10, feature_observations=count,
                full_hdf5_hashes_reverified=False, episodes=provenance)
    with Path(output).open('x') as f: json.dump(data, f, indent=2)
    print(json.dumps({k:v for k,v in data.items() if k!='episodes'}, indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True); p.add_argument('--raw-root', required=True)
    p.add_argument('--robot-config', required=True); p.add_argument('--output', required=True)
    p.add_argument('--pose-offsets', nargs=2, type=float, default=[0.,0.])
    a=p.parse_args(); compute(a.manifest, a.raw_root, a.robot_config, a.output, a.pose_offsets)
