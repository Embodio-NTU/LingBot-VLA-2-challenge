#!/usr/bin/env python3
"""V4 previews on RoboTwin clean frames: occlusion placement, the full pipeline at training
probabilities, each operation forced on alone, a zoomed photometric detail sheet, and the
wrist front-region check.

Reads HDF5 episodes in the release layout (observation/<head|left|right>_camera/rgb) or the
local collector layout (vision/cam_<head|left_wrist|right_wrist>/colors). Writes PNGs and a
manifest into a NEW output directory. CPU only; no simulator, training or evaluation.
"""
import argparse
import copy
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
# (task, episode file, frame, idle arm): the active wrist sees the task object in each frame; the
# idle arm is the hand that does not act in this episode (set by hand, not detected from actions).
GROUPS = (('beat_block_hammer', 'episode_0000000.hdf5', 38, 'left'), ('beat_block_hammer', 'episode_0000001.hdf5', 40, 'right'),
          ('click_bell', 'episode_0000000.hdf5', 30, 'right'), ('click_bell', 'episode_0000001.hdf5', 30, 'left'))
PROPOSED = (0.15, 0.2, 0.85, 0.85)
ROWS = (('original', None), ('V4, no idle focus', None), ('V4, idle arm = left', 'left'), ('V4, idle arm = right', 'right'))
PIPELINE_SAMPLES = 6       # sample indices 100*group + 0..5, not hand-picked
OPS = ('temperature', 'motion_blur', 'jpeg')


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


def tensors(images):
    return {c: torch.from_numpy(images[c].transpose(2, 0, 1).copy()) for c in CAMS}


def augmented(aug, cfg, images, index, idle):
    obj = aug.SampleAugment(copy.deepcopy(cfg), 42, 0, index, 'unused', 'preview')
    obj.idle_arm = idle
    clean = tensors(images)
    students, teachers, _, _ = obj.apply_pair(clean)
    for c in CAMS:
        assert torch.equal(teachers[c], aug.tensor_image(aug.geometry(images[c], obj.geom) if obj.geom else images[c], clean[c]))
    return obj, {c: aug.uint8_hwc(students[c]).copy() for c in CAMS}


def sheet(title, rows, w, h, label_width=160, scale=.4):
    """rows: (label lines, [image per camera])."""
    canvas = np.full((40 + len(rows) * (h + 4), label_width + 3 * (w + 4), 3), 255, np.uint8)
    label(canvas, title, (8, 16), .42)
    for j, c in enumerate(CAMS):
        label(canvas, c, (label_width + j * (w + 4) + 4, 34))
    for i, (lines, row) in enumerate(rows):
        y = 40 + i * (h + 4)
        for k, line in enumerate(lines):
            label(canvas, line, (6, y + h // 2 - 8 * (len(lines) - 1) + 16 * k), scale)
        for j, im in enumerate(row):
            x = label_width + j * (w + 4)
            canvas[y:y + h, x:x + w] = im
    return canvas


def preview(aug, cfg, images, index, title):
    """Occlusion placement only: rows without / with idle focus, cyan bias regions."""
    oc = aug.occlusion_config(cfg['occlusion'])
    y0, y1 = oc['bias']['head_region_y']
    rows = []
    for name, idle in ROWS:
        if name == 'original':
            rows.append(([name], [images[c].copy() for c in CAMS]))
            continue
        _, out = augmented(aug, cfg, images, index, idle)
        row = []
        for c in CAMS:
            im = out[c]
            if idle is not None:                                 # annotation only, drawn after augmentation
                if c == 'camera_top':
                    box(im, (0, y0, .5, y1) if idle == 'left' else (.5, y0, 1, y1), (0, 200, 255))
                elif c == f'camera_wrist_{idle}':
                    box(im, oc['bias']['wrist_front_region'], (0, 200, 255))
            row.append(im)
        rows.append(([name], row))
    h, w = images['camera_top'].shape[:2]
    return sheet(title, rows, w, h, scale=.45)


def describe(obj, students_cams):
    """Which operations fired for this sample, as two short label lines."""
    first = ['geom' if obj.geom else '', 'color' if obj.color else '']
    d = obj.degradation
    if 'temperature' in d:
        first.append(f'temp {d["temperature"]:+.2f}')
    second = []
    if 'motion_blur' in d:
        second.append(f'blur {d["motion_blur"][0]}px@{d["motion_blur"][1]:.0f}')
    if 'jpeg' in d:
        second.append(f'jpeg q{d["jpeg"]}')
    if students_cams:
        second.append('occl ' + '+'.join({'camera_top': 'top', 'camera_wrist_left': 'wl', 'camera_wrist_right': 'wr'}[c] for c in students_cams))
    return [' '.join(x for x in first if x) or 'no geom/colour/temp', ' '.join(second)]


def pipeline(aug, cfg, images, group, idle, title):
    """(a) Full pipeline at the YAML probabilities, consecutive sample indices."""
    rows, record = [(['original'], [images[c].copy() for c in CAMS])], []
    for r in range(PIPELINE_SAMPLES):
        index = 100 * group + r
        obj, out = augmented(aug, cfg, images, index, idle)
        focus = obj.occlusion_focus()
        occluded = [c for c in CAMS if obj.occlusion_blocks(c, *images[c].shape[:2], focus)]
        lines = describe(obj, occluded)
        rows.append(([f'#{index}'] + lines, [out[c] for c in CAMS]))
        record.append({'sample_index': index, 'geom': bool(obj.geom), 'color': bool(obj.color),
                       'photometric': obj.degradation, 'occluded_cameras': occluded, 'idle_focus': focus})
    h, w = images['camera_top'].shape[:2]
    return sheet(title, rows, w, h, 200), record


def forced(cfg, op):
    """Only `op` on (p=1); the extremes of the photometric ranges, so worst cases are visible."""
    c = copy.deepcopy(cfg)
    c.update(color={**c['color'], 'p': 0}, geometric={**c['geometric'], 'p': 0}, photometric={})
    c['occlusion'] = dict(c['occlusion'], p=0)
    ph = cfg['photometric']
    if op in ('geometric', 'color'):
        c[op]['p'] = 1
    elif op == 'occlusion':
        c['occlusion']['p'] = 1
    elif op == 'temperature-':
        c['photometric'] = {'temperature': dict(ph['temperature'], p=1, shift=[ph['temperature']['shift'][0]] * 2)}
    elif op == 'temperature+':
        c['photometric'] = {'temperature': dict(ph['temperature'], p=1, shift=[ph['temperature']['shift'][1]] * 2)}
    elif op == 'motion_blur':
        c['photometric'] = {'motion_blur': dict(ph['motion_blur'], p=1, length=[ph['motion_blur']['length'][1]] * 2)}
    elif op == 'jpeg':
        c['photometric'] = {'jpeg': dict(ph['jpeg'], p=1, quality=[ph['jpeg']['quality'][0]] * 2)}
    return c


SINGLE = (('geometric', 'geometry only'), ('color', 'colour only'), ('temperature-', 'temperature min'),
          ('temperature+', 'temperature max'), ('motion_blur', 'motion blur max length'), ('jpeg', 'JPEG min quality'),
          ('occlusion', 'occlusion only'))


def single(aug, cfg, images, group, idle, title):
    """(b) Each operation forced on alone, same sample index for every row."""
    rows, record = [(['original'], [images[c].copy() for c in CAMS])], []
    for op, name in SINGLE:
        obj, out = augmented(aug, forced(cfg, op), images, group, idle)
        if op == 'geometric':
            detail = 'crop {:.2f} shift {:+.3f} {:+.3f}'.format(obj.geom[0], *obj.geom[3:])
        elif op == 'color':
            detail = 'b{:.2f} c{:.2f} s{:.2f} hue{:+d}'.format(*obj.color[:4])
        elif op == 'occlusion':
            detail = 'p=1, idle focus at YAML p'
        else:
            detail = describe(obj, [])[0 if op.startswith('temperature') else 1]
        rows.append(([name, detail], [out[c] for c in CAMS]))
        record.append({'operation': op, 'geom': obj.geom, 'color': obj.color, 'photometric': obj.degradation})
    h, w = images['camera_top'].shape[:2]
    return sheet(title, rows, w, h, 200), record


def detail(aug, groups):
    """3x nearest-neighbour crops of the active wrist view: photometric extremes side by side."""
    columns = (('original', {}), ('temp -0.15', {'temperature': -0.15}), ('temp +0.15', {'temperature': 0.15}),
               ('blur 7px@0', {'motion_blur': (7, 0.0)}), ('blur 7px@90', {'motion_blur': (7, 90.0)}),
               ('JPEG q90', {'jpeg': 90}), ('JPEG q40', {'jpeg': 40}))
    tiles = []
    for name, images, active in groups:
        im = images[f'camera_wrist_{active}']
        h, w = im.shape[:2]
        y0, x0 = round(.2 * h), round(.45 * w)
        row = []
        for _, params in columns:
            crop = aug.degrade(im, params)[y0:y0 + 72, x0:x0 + 96] if params else im[y0:y0 + 72, x0:x0 + 96]
            row.append(cv2.resize(crop, (288, 216), interpolation=cv2.INTER_NEAREST))
        tiles.append((name, row))
    canvas = np.full((24 + len(tiles) * 220, 150 + len(columns) * 292, 3), 255, np.uint8)
    for j, (name, _) in enumerate(columns):
        label(canvas, name, (150 + j * 292 + 4, 16))
    for i, (name, row) in enumerate(tiles):
        y = 24 + i * 220
        for k, line in enumerate(name):
            label(canvas, line, (6, y + 100 + 16 * k), .4)
        for j, im in enumerate(row):
            canvas[y:y + 216, 150 + j * 292:150 + j * 292 + 288] = im
    return canvas


def wrist_region(roots, adopted):
    """Centroids of coloured or very dark object pixels in wrist frames (fingertip band excluded)."""
    import h5py
    points, sheet_frames = [], []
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
                        sheet_frames.append(im)
    points = np.array(points)
    inside = lambda r: float(((points[:, 0] >= r[0]) & (points[:, 0] <= r[2]) & (points[:, 1] >= r[1]) & (points[:, 1] <= r[3])).mean())
    stats = {'frames_with_object': len(points),
             'centroid_x_percentiles_5_25_50_75_95': np.percentile(points[:, 0], (5, 25, 50, 75, 95)).round(3).tolist(),
             'centroid_y_percentiles_5_25_50_75_95': np.percentile(points[:, 1], (5, 25, 50, 75, 95)).round(3).tolist(),
             'inside_proposed': round(inside(PROPOSED), 3), 'inside_adopted': round(inside(adopted), 3),
             'proposed': PROPOSED, 'adopted': list(adopted)}
    tiles = []
    for im in sheet_frames[:12]:
        im = im.copy()
        box(im, PROPOSED, (255, 0, 0))                               # BGR: blue = proposed
        box(im, adopted, (0, 170, 0))                                # green = adopted
        tiles.append(im)
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
    return stats, grid


def write(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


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
    # Placement figures: always occlude and always take the idle focus, no colour/geometry/photometric,
    # so each figure isolates block placement. Training uses the YAML values unchanged.
    placement = dict(copy.deepcopy(cfg), color={'p': 0}, geometric={'p': 0}, photometric={})
    placement['occlusion'] = dict(placement['occlusion'], p=1, bias=dict(placement['occlusion']['bias'], idle_focus_p=1))
    manifest = {'augment_py_sha256': sha256(REPO / 'Augmentation/augment.py'),
                'config_sha256': sha256(REPO / 'Training/configs/finetune_v4_occlusion.yaml'),
                'placement_overrides': {'occlusion.p': 1, 'occlusion.bias.idle_focus_p': 1, 'color.p': 0, 'geometric.p': 0, 'photometric': 'off'},
                'pipeline': 'YAML values unchanged; idle_arm set per group; sample indices 100*group+0..5',
                'single': 'one operation at p=1, others off; photometric at range extremes; sample index = group',
                'seed': 42, 'epoch': 0, 'groups': [], 'outputs': {}}
    sources, zoom = [], []
    for k, (task, episode, t, idle) in enumerate(GROUPS, 1):
        h5 = Path(a.smoke_root) / task / 'aloha_agilex/data' / episode
        sources.append(h5)
        images, n = frames(h5, t)
        stem = f'group{k}_{task}_{Path(episode).stem}_t{t:03d}'
        where = f'{task} {episode} frame {t}/{n}'
        write(out / f'{stem}.png', preview(aug, placement, images, k, f'{where}  (sample index {k}; cyan = bias region, annotation only)'))
        figure, piped = pipeline(aug, cfg, images, k, idle, f'{where}  (a) training probabilities, idle arm = {idle}')
        write(out / f'pipeline_{stem}.png', figure)
        figure, alone = single(aug, cfg, images, k, idle, f'{where}  (b) one operation forced on, sample index {k}')
        write(out / f'single_{stem}.png', figure)
        active = 'right' if idle == 'left' else 'left'
        zoom.append(([f'{task}', f'ep{int(Path(episode).stem[-1])} wrist {active}'], images, active))
        manifest['groups'].append({'file': f'{stem}.png', 'pipeline': f'pipeline_{stem}.png', 'single': f'single_{stem}.png',
                                   'task': task, 'episode': episode, 'frame': t, 'frames': n, 'idle_arm': idle,
                                   'sample_index': k, 'source_sha256': sha256(h5), 'pipeline_samples': piped, 'single_rows': alone})
    write(out / 'photometric-detail-zoom.png', detail(aug, zoom))
    stats, grid = wrist_region(sources, cfg['occlusion']['bias']['wrist_front_region'])
    cv2.imwrite(str(out / 'wrist-region-check.png'), grid)
    manifest['wrist_region'] = stats
    for f in sorted(out.glob('*.png')):
        manifest['outputs'][f.name] = sha256(f)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=lambda x: list(x) if isinstance(x, tuple) else float(x)) + '\n')
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
