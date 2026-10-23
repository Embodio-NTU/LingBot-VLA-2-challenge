"""Run the production teacher chain on calibration frames. RGB + intrinsics only.

Same recipe as the S1 training corpus (MoGe-2 -> LingBot-Depth MDM,
num_tokens=1200, resolution_level=3, apply_mask=False, enable_depth_mask=False,
raw uncalibrated metres). Reads only `<frame>/<cam>/rgb` and
`<frame>/<cam>/intrinsic_cv`; the `gt_depth_m` arrays are never opened.
"""
import argparse, hashlib, json, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--vision', type=Path, required=True)
p.add_argument('--moge', type=Path, required=True)
p.add_argument('--mdm', type=Path, required=True)
p.add_argument('--frames', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--tokens', type=int, default=1200)
a = p.parse_args()

sys.path[:0] = [str(a.vision / 'MoGe'), str(a.vision / 'lingbot-depth')]
import numpy as np, torch
from moge.model.v2 import MoGeModel
from mdm.model.v2 import MDMModel

EXPECT = {'moge': '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6',
          'mdm': 'd70c5191eab853d436763b35d40ff99d13534b4bcd43e4d02823656968159e5b'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def normalize_intrinsics(k, height, width):
    k = k.clone(); k[..., 0, :] /= width; k[..., 1, :] /= height
    return k


z = np.load(a.frames)
keys = sorted(k for k in z.files if k.endswith('/rgb'))
if not keys:
    raise ValueError('No rgb entries in frame file')

moge = MoGeModel.from_pretrained(str(a.moge)).cuda().eval().requires_grad_(False)
mdm = MDMModel.from_pretrained(str(a.mdm)).cuda().eval().requires_grad_(False)

out = {}
meta = {'recipe': {'num_tokens': a.tokens, 'resolution_level': 3, 'apply_mask': False,
                   'enable_depth_mask': False, 'units': 'meters', 'affine_correction': None},
        'weights': {'moge_sha256': sha256(a.moge), 'mdm_sha256': sha256(a.mdm)},
        'inputs_used': ['<frame>/<camera>/rgb', '<frame>/<camera>/intrinsic_cv'], 'views': []}
meta['weights']['matches_training_recipe'] = (
    meta['weights']['moge_sha256'] == EXPECT['moge'] and meta['weights']['mdm_sha256'] == EXPECT['mdm'])

for key in keys:
    frame, cam = key.split('/')[0], key.split('/')[1]
    rgb_u8 = z[key]
    k_px = torch.from_numpy(np.asarray(z[f'{frame}/{cam}/intrinsic_cv'], dtype=np.float32))[None]
    height, width = rgb_u8.shape[:2]
    rgb = torch.from_numpy(rgb_u8).permute(2, 0, 1)[None].cuda().float() / 255.
    kn = normalize_intrinsics(k_px, height, width).cuda()
    with torch.inference_mode():
        initial = moge.infer(rgb, num_tokens=a.tokens, resolution_level=3, apply_mask=False)['depth']
        est = mdm.infer(rgb, depth_in=initial, intrinsics=kn, num_tokens=a.tokens,
                        resolution_level=3, apply_mask=False, enable_depth_mask=False)['depth']
    teacher = est[0].float().cpu().numpy()
    out[f'{frame}/{cam}/teacher_m'] = teacher.astype(np.float32)
    out[f'{frame}/{cam}/moge_m'] = initial[0].float().cpu().numpy().astype(np.float32)
    meta['views'].append({'frame': frame, 'camera': cam, 'shape': list(teacher.shape),
                          'finite_fraction': float(np.isfinite(teacher).mean()),
                          'median_m': float(np.nanmedian(teacher))})
    print(frame, cam, 'done', flush=True)

a.out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.out, **out)
Path(str(a.out) + '.meta.json').write_text(json.dumps(meta, indent=2))
print(json.dumps({'views': len(meta['views']), 'recipe_match': meta['weights']['matches_training_recipe']}, indent=2))
