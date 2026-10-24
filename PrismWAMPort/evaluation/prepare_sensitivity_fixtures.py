"""Freeze 20 existing clean recorded observations; CPU only, no simulator.

First 20 task names in sorted validation split, lowest episode per task, frame0.
Uses existing hash-bound teacher depth and per-view metric scale. Never GT.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from run_action_sensitivity import atomic_json, digest, fixtures_from_manifest
from summarize_action_sensitivity import require

CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-manifest', type=Path, required=True)
    parser.add_argument('--expected-manifest-sha256', required=True)
    parser.add_argument('--decoder-module', type=Path, required=True)
    parser.add_argument('--robotwin', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(not torch.cuda.is_initialized(), 'CPU preparation must not initialize CUDA')
    require(digest(args.dataset_manifest) == args.expected_manifest_sha256, 'Dataset manifest changed')
    metadata = json.loads(args.dataset_manifest.read_text())
    records = metadata['episodes']
    tasks = sorted({r['task'] for r in records if r['split'] == 'val'})[:20]
    require(len(tasks) == 20, 'Need 20 validation tasks')
    selected = [min((r for r in records if r['task'] == task and r['split'] == 'val'), key=lambda r: r['episode']) for task in tasks]
    args.out.mkdir(parents=True, exist_ok=False)
    # Freeze selection before reading any observations; errors stop, no replacement.
    atomic_json(args.out / 'selection.json', dict(dataset_manifest_sha256=args.expected_manifest_sha256,
                selection_rule=__doc__, selected=selected, frame=0, expert_attempts=0))
    spec = importlib.util.spec_from_file_location('_sensitivity_rgb_decoder', args.decoder_module)
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    result = dict(schema='action_sensitivity_fixtures_v1', comparison='comparable_not_identical',
                  depth_mode='cached_calibrated_fixture', expert_attempts=0, policy_episodes=0,
                  provenance='New fixtures: 20 lexicographically first clean validation tasks, lowest episode per task, recorded frame0. No randomized data or new expert collection. Frame0 repeated by the policy history pad. Cached teacher depth times existing per-view calibration; not simulator GT.',
                  selection_sha256=digest(args.out / 'selection.json'),
                  decoder_sha256=digest(args.decoder_module), fixtures=[])
    for index, record in enumerate(selected):
        require(record['phase'] == 'aloha-agilex_clean_50', 'Wrong source configuration')
        paths = {}
        for key in ('path', 'instruction_path', 'depth_path', 'depth_scale_path'):
            paths[key] = (args.dataset_manifest.parent / record[key]).resolve()
            require(digest(paths[key]) == record[key + '_sha256'], 'Source hash changed: ' + key)
        depth = torch.load(paths['depth_path'], weights_only=True, map_location='cpu', mmap=True)
        scale = torch.load(paths['depth_scale_path'], weights_only=True, map_location='cpu')
        require(depth['source_sha256'] == record['path_sha256'] and depth['units'] == 'meters'
                and depth['target_kind'] == 'raw_rgb_teacher_metric_depth', 'Wrong teacher depth provenance')
        require(scale['kind'] == 'per_view_metric_scale' and scale['ground_truth_used'] is False
                and scale['source_sha256'] == record['path_sha256']
                and scale['depth_sha256'] == record['depth_path_sha256']
                and scale['frames'] == depth['frames'] and tuple(scale['cameras']) == CAMERAS,
                'Wrong per-view calibration provenance')
        require(depth['frames'][0] == 0, 'Missing fixed frame0; do not substitute another observation')
        calibrated = depth['depth_m'][:, 0].float() * scale['scale'][:, 0, None, None].float()
        require(torch.isfinite(calibrated).all() and (calibrated > 0).all(), 'Invalid cached depth')
        with h5py.File(paths['path'], 'r') as source:
            rgb = np.stack([decoder.decode_rgb_frame(source[f'observation/{camera}/rgb'][0], str(args.robotwin)) for camera in CAMERAS])
            intrinsics = np.stack([source[f'observation/{camera}/intrinsic_cv'][0] for camera in CAMERAS])
            state = np.asarray(source['joint_action/vector'][0], dtype=np.float32)
        instruction = json.loads(paths['instruction_path'].read_text())['seen'][0]
        name = f'fixture_{index:02d}_{record["task"]}.npz'
        np.savez(args.out / name, rgb=rgb, intrinsics=intrinsics, state=state,
                 instruction=np.asarray(instruction), depth_m=calibrated.numpy())
        result['fixtures'].append(dict(id=f'{record["task"]}_episode{record["episode"]}_frame0',
            path=name, sha256=digest(args.out / name), task=record['task'], configuration='demo_clean',
            dataset_phase=record['phase'], episode=record['episode'], frame=0, scene_seed=None,
            instruction=instruction, source_sha256={k: record[k + '_sha256'] for k in paths},
            depth_calibration_method=scale['method']))
        print(json.dumps(dict(fixture=index, task=record['task'], bytes=(args.out / name).stat().st_size)), flush=True)
    atomic_json(args.out / 'fixtures.json', result)
    fixtures_from_manifest(args.out / 'fixtures.json')
    require(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    atomic_json(args.out / 'COMPLETE.json', dict(fixtures_sha256=digest(args.out / 'fixtures.json'),
                count=20, status='PASS_CPU_FROZEN_FIXTURES', expert_attempts=0, policy_episodes=0))


if __name__ == '__main__':
    main()
