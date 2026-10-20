#!/usr/bin/env python3
"""V4b global texture previews (NOT FOR SUBMISSION until organizer confirmation): procedural_v2
family sheets and V4 vs V4b on the same samples, at training probabilities and with the
texture forced on. Frame reading and sheet layout come from the V4 preview script.
Writes PNGs and a manifest into a NEW output directory. CPU only.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
LEGACY = ('wavy stripes', 'diagonal waves', 'fine dots', 'grid', 'stripes', 'checker', 'perlin', 'blocks')
NEW = ('wood', 'marble', 'tiles', 'weave', 'terrazzo', 'brushed metal', 'plain')
FAMILIES = LEGACY + NEW
SHORT = {'camera_top': 'top', 'camera_wrist_left': 'wl', 'camera_wrist_right': 'wr'}
EXAMPLES = 6


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def family_sheets(aug, v4p, tc):
    """EXAMPLES textures per family exactly as make_texture returns them (kind = its first draw)."""
    found = {k: [] for k in range(len(FAMILIES))}
    i = 0
    while any(len(v) < EXAMPLES for v in found.values()):
        rng = aug.sample_rng(42, 0, i, 'family-preview')
        kind = int(copy.deepcopy(rng).integers(len(FAMILIES)))
        tex = aug.make_texture(tc, rng)
        if len(found[kind]) < EXAMPLES:
            found[kind].append(tex)
        i += 1
    sheets = {}
    for name, kinds, side in (('new', range(8, 15), 256), ('legacy', range(8), 192)):
        canvas = np.full((30 + len(kinds) * (side + 4), 130 + EXAMPLES * (side + 4), 3), 255, np.uint8)
        v4p.label(canvas, f'procedural_v2 {name} families, {EXAMPLES} draws each (256x256 as returned)', (8, 18), .45)
        for r, k in enumerate(kinds):
            y = 30 + r * (side + 4)
            v4p.label(canvas, FAMILIES[k], (6, y + side // 2), .45)
            for j, tex in enumerate(found[k]):
                x = 130 + j * (side + 4)
                canvas[y:y + side, x:x + side] = tex if side == 256 else cv2.resize(tex, (side, side), interpolation=cv2.INTER_AREA)
        sheets[name] = canvas
    return sheets, i


def camera_textures(aug, obj):
    """Family and alpha of each camera's global texture (replays the start of its stream)."""
    lo, hi = obj.config['texture'].get('alpha', aug.GLOBAL_ALPHA)
    out = {}
    for c in (aug.HEAD_CAMERA, *aug.WRIST_CAMERAS.values()):
        rng = aug.sample_rng(*obj._key, f'global_texture:{c}')
        alpha = float(rng.uniform(lo, hi))
        out[c] = (FAMILIES[int(rng.integers(len(FAMILIES)))], alpha)
    return out


def compare(aug, v4p, v4, v4b, images, indices, idle, title):
    """Rows: original, then V4 / V4b pairs for each sample index."""
    rows, record = [(['original'], [images[c].copy() for c in v4p.CAMS])], []
    for index in indices:
        a, sa = v4p.augmented(aug, v4, images, index, idle)
        b, sb = v4p.augmented(aug, v4b, images, index, idle)
        assert (a.geom, a.color, a.degradation) == (b.geom, b.color, b.degradation)
        textures = camera_textures(aug, b) if b.global_texture else {}
        if not b.global_texture:
            assert all(np.array_equal(sa[c], sb[c]) for c in v4p.CAMS)       # texture off: identical to V4
        rows.append(([f'V4 #{index}'], [sa[c] for c in v4p.CAMS]))
        lines = [f'V4b #{index}'] + ([f'{SHORT[c]} {f} a{al:.2f}' for c, (f, al) in textures.items()] or ['texture off', '= V4'])
        rows.append((lines, [sb[c] for c in v4p.CAMS]))
        record.append({'sample_index': index, 'texture': {c: {'family': f, 'alpha': al} for c, (f, al) in textures.items()},
                       'geom': bool(b.geom), 'color': bool(b.color), 'photometric': b.degradation})
    h, w = images['camera_top'].shape[:2]
    return v4p.sheet(title, rows, w, h, 200), record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke-root', required=True, help='directory containing <task>/aloha_agilex/data/episode_*.hdf5')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    aug = load('augment_preview', REPO / 'Augmentation/augment.py')
    v4p = load('v4_preview', REPO / 'Results/augmentation/v4-occlusion-20261020/preview.py')
    configs = REPO / 'Training/configs'
    v4 = yaml.safe_load((configs / 'finetune_v4_occlusion.yaml').read_text())['data']['aug']
    v4b = yaml.safe_load((configs / 'finetune_v4b_global_texture.yaml').read_text())['data']['aug']
    forced = copy.deepcopy(v4b)
    forced['texture']['p'] = 1
    manifest = {'augment_py_sha256': sha256(REPO / 'Augmentation/augment.py'),
                'config_sha256': {n: sha256(configs / f'{n}.yaml') for n in ('finetune_v4_occlusion', 'finetune_v4b_global_texture')},
                'sampled': 'YAML values unchanged; idle_arm set per group; sample indices 100*group+0..3',
                'forced': 'V4b texture.p = 1, everything else at YAML values; sample indices group, group+10, group+20',
                'seed': 42, 'epoch': 0, 'groups': [], 'outputs': {}}
    sheets, draws = family_sheets(aug, v4p, v4b['texture'])
    for name, canvas in sheets.items():
        v4p.write(out / f'families-{name}.png', canvas)
    manifest['family_draws'] = draws
    for k, (task, episode, t, idle) in enumerate(v4p.GROUPS, 1):
        h5 = Path(a.smoke_root) / task / 'aloha_agilex/data' / episode
        images, n = v4p.frames(h5, t)
        stem = f'group{k}_{task}_{Path(episode).stem}_t{t:03d}'
        where = f'{task} {episode} frame {t}/{n}'
        figure, sampled = compare(aug, v4p, v4, v4b, images, [100 * k + r for r in range(4)], idle,
                                  f'{where}  V4 vs V4b, training probabilities, idle arm = {idle}  (V4b NOT FOR SUBMISSION)')
        v4p.write(out / f'sampled_{stem}.png', figure)
        figure, pinned = compare(aug, v4p, v4, forced, images, [k, k + 10, k + 20], idle,
                                 f'{where}  V4 vs V4b with texture forced on  (V4b NOT FOR SUBMISSION)')
        v4p.write(out / f'forced_{stem}.png', figure)
        manifest['groups'].append({'sampled': f'sampled_{stem}.png', 'forced': f'forced_{stem}.png', 'task': task,
                                   'episode': episode, 'frame': t, 'frames': n, 'idle_arm': idle, 'source_sha256': sha256(h5),
                                   'sampled_rows': sampled, 'forced_rows': pinned})
    for f in sorted(out.glob('*.png')):
        manifest['outputs'][f.name] = sha256(f)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=lambda x: list(x) if isinstance(x, tuple) else float(x)) + '\n')


if __name__ == '__main__':
    main()
