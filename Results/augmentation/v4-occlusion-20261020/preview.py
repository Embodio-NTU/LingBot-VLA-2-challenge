#!/usr/bin/env python3
"""V4 occlusion before/after previews and wrist front-region check on RoboTwin clean frames.

Reads HDF5 episodes in the release layout (observation/<head|left|right>_camera/rgb) or the
local collector layout (vision/cam_<head|left_wrist|right_wrist>/colors). Writes PNGs and a
manifest into a NEW output directory. CPU only; no simulator, training or evaluation.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[3]
CAMS = ('camera_top', 'camera_wrist_left', 'camera_wrist_right')
LAYOUTS = ({c: f'observation/{s}/rgb' for c, s in zip(CAMS, ('head_camera', 'left_camera', 'right_camera'))},
           {c: f'vision/{s}/colors' for c, s in zip(CAMS, ('cam_head', 'cam_left_wrist', 'cam_right_wrist'))})
# (task, episode file, frame): the active wrist sees the task object in each frame.
GROUPS = (('beat_block_hammer', 'episode_0000000.hdf5', 38), ('beat_block_hammer', 'episode_0000001.hdf5', 40),
          ('click_bell', 'episode_0000000.hdf5', 30), ('click_bell', 'episode_0000001.hdf5', 30))
PROPOSED = (0.15, 0.2, 0.85, 0.85)
ROWS = (('original', None), ('V4, no idle focus', None), ('V4, idle arm = left', 'left'), ('V4, idle arm = right', 'right'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frames(h5, t):
    import h5py
    with h5py.File(h5, 'r') as h:
        layout = next(l for l in LAYOUTS if all(k in h for k in l.values()))
        return {c: cv2.cvtColor(cv2.imdecode(np.frombuffer(h[k][t], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                for c, k in layout.items()}, h[layout['camera_top']].shape[0]


def box(image, region, colour):
    h, w = image.shape[:2]
    x0, y0, x1, y1 = region
    cv2.rectangle(image, (round(x0 * w), round(y0 * h)), (round(x1 * w) - 1, round(y1 * h) - 1), colour, 1)


def label(image, text, origin, scale=.45):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)


def preview(aug, cfg, images, index, title):
    oc = aug.occlusion_config(cfg['occlusion'])
    y0, y1 = oc['bias']['head_region_y']
    tiles = []
    for name, idle in ROWS:
        row = []
        if name == 'original':
            row = [images[c].copy() for c in CAMS]
        else:
            obj = aug.SampleAugment(cfg, 42, 0, index, 'unused', 'preview')
            obj.idle_arm = idle
            tensors = {c: torch.from_numpy(images[c].transpose(2, 0, 1).copy()) for c in CAMS}
            students, teachers, _, _ = obj.apply_pair(tensors)
            for c in CAMS:
                assert torch.equal(teachers[c], tensors[c])          # teacher stays clean
                im = aug.uint8_hwc(students[c]).copy()
                if idle is not None:                                 # annotation only, drawn after augmentation
                    if c == 'camera_top':
                        box(im, (0, y0, .5, y1) if idle == 'left' else (.5, y0, 1, y1), (0, 200, 255))
                    elif c == f'camera_wrist_{idle}':
                        box(im, oc['bias']['wrist_front_region'], (0, 200, 255))
                row.append(im)
        tiles.append((name, row))
    h, w = images['camera_top'].shape[:2]
    canvas = np.full((40 + 4 * (h + 4), 160 + 3 * (w + 4), 3), 255, np.uint8)
    label(canvas, title, (8, 16), .42)
    for j, c in enumerate(CAMS):
        label(canvas, c, (160 + j * (w + 4) + 4, 34))
    for i, (name, row) in enumerate(tiles):
        y = 40 + i * (h + 4)
        label(canvas, name, (6, y + h // 2))
        for j, im in enumerate(row):
            x = 160 + j * (w + 4)
            canvas[y:y + h, x:x + w] = im
    return canvas


def wrist_region(roots, adopted):
    """Centroids of coloured or very dark object pixels in wrist frames (fingertip band excluded)."""
    import h5py
    points, sheet = [], []
    for h5 in roots:
        with h5py.File(h5, 'r') as h:
            layout = next(l for l in LAYOUTS if all(k in h for k in l.values()))
            for c in CAMS[1:]:
                n = h[layout[c]].shape[0]
                for t in range(n):
                    im = cv2.imdecode(np.frombuffer(h[layout[c]][t], np.uint8), cv2.IMREAD_COLOR)
                    pix = im.astype(np.int16)
                    mask = ((pix.max(-1) - pix.min(-1)) > 45) | (pix.max(-1) < 70)
                    mask[int(.85 * im.shape[0]):] = False
                    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
                    if mask.mean() < .03:
                        continue
                    ys, xs = np.nonzero(mask)
                    points.append((xs.mean() / im.shape[1], ys.mean() / im.shape[0]))
                    if t in (n // 3, n // 2, 2 * n // 3):
                        sheet.append(im)
    points = np.array(points)
    inside = lambda r: float(((points[:, 0] >= r[0]) & (points[:, 0] <= r[2]) & (points[:, 1] >= r[1]) & (points[:, 1] <= r[3])).mean())
    stats = {'frames_with_object': len(points),
             'centroid_x_percentiles_5_25_50_75_95': np.percentile(points[:, 0], (5, 25, 50, 75, 95)).round(3).tolist(),
             'centroid_y_percentiles_5_25_50_75_95': np.percentile(points[:, 1], (5, 25, 50, 75, 95)).round(3).tolist(),
             'inside_proposed': round(inside(PROPOSED), 3), 'inside_adopted': round(inside(adopted), 3),
             'proposed': PROPOSED, 'adopted': list(adopted)}
    tiles = []
    for im in sheet[:12]:
        im = im.copy()
        box(im, PROPOSED, (255, 0, 0))                               # BGR: blue = proposed
        box(im, adopted, (0, 170, 0))                                # green = adopted
        tiles.append(im)
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
    return stats, grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke-root', required=True, help='directory containing <task>/aloha_agilex/data/episode_*.hdf5')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('augment_preview', REPO / 'Augmentation/augment.py')
    aug = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aug)
    cfg = yaml.safe_load((REPO / 'Training/configs/finetune_v4_occlusion.yaml').read_text())['data']['aug']
    # Preview settings: always occlude and always take the idle focus, no colour/geometry jitter,
    # so each figure isolates block placement. Training uses the YAML values unchanged.
    cfg.update(color={'p': 0}, geometric={'p': 0})
    cfg['occlusion'] = dict(cfg['occlusion'], p=1, bias=dict(cfg['occlusion']['bias'], idle_focus_p=1))
    manifest = {'augment_py_sha256': sha256(REPO / 'Augmentation/augment.py'),
                'config_sha256': sha256(REPO / 'Training/configs/finetune_v4_occlusion.yaml'),
                'preview_overrides': {'occlusion.p': 1, 'occlusion.bias.idle_focus_p': 1, 'color.p': 0, 'geometric.p': 0},
                'seed': 42, 'epoch': 0, 'groups': [], 'outputs': {}}
    sources = []
    for k, (task, episode, t) in enumerate(GROUPS, 1):
        h5 = Path(a.smoke_root) / task / 'aloha_agilex/data' / episode
        sources.append(h5)
        images, n = frames(h5, t)
        title = f'{task} {episode} frame {t}/{n}  (sample index {k}; cyan = bias region, annotation only)'
        name = f'group{k}_{task}_{Path(episode).stem}_t{t:03d}.png'
        cv2.imwrite(str(out / name), cv2.cvtColor(preview(aug, cfg, images, k, title), cv2.COLOR_RGB2BGR))
        manifest['groups'].append({'file': name, 'task': task, 'episode': episode, 'frame': t, 'frames': n,
                                   'sample_index': k, 'source_sha256': sha256(h5)})
    stats, grid = wrist_region(sources, cfg['occlusion']['bias']['wrist_front_region'])
    cv2.imwrite(str(out / 'wrist-region-check.png'), grid)
    manifest['wrist_region'] = stats
    for f in sorted(out.glob('*.png')):
        manifest['outputs'][f.name] = sha256(f)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
