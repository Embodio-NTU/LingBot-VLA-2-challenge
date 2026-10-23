"""Read-only comparison: LingBot-Depth teacher chain vs RoboTwin GT depth.

Replicates the exact production teacher recipe used to build the S1 training
targets (MoGe-2 -> LingBot-Depth MDM, num_tokens=1200, resolution_level=3,
apply_mask=False, enable_depth_mask=False, raw metres, no affine correction)
and compares it against the aligned RoboTwin ground-truth depth that the GT
evaluation feeds to the PrismWAM depth VAE.

Nothing is written outside --out. No checkpoint or shared file is modified.
"""
import argparse, hashlib, json, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--vision', type=Path, required=True)
p.add_argument('--moge', type=Path, required=True)
p.add_argument('--mdm', type=Path, required=True)
p.add_argument('--obs', type=Path, nargs='+', required=True, help='initial_observation.npz files')
p.add_argument('--out', type=Path, required=True)
p.add_argument('--tokens', type=int, default=1200)
a = p.parse_args()

sys.path[:0] = [str(a.vision / 'MoGe'), str(a.vision / 'lingbot-depth')]
import numpy as np, torch
from moge.model.v2 import MoGeModel
from mdm.model.v2 import MDMModel

EXPECT = {'moge': '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6',
          'mdm': 'd70c5191eab853d436763b35d40ff99d13534b4bcd43e4d02823656968159e5b'}
CAMERAS = ('head_camera', 'left_camera', 'right_camera')
DEPTH_MAX = 1.5


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def normalize_intrinsics(k, height, width):
    k = k.clone()
    k[..., 0, :] /= width
    k[..., 1, :] /= height
    return k


def vae_space(x):
    """Exactly what the depth VAE consumes (upstream and GT-eval agree)."""
    return np.clip(np.nan_to_num(x, nan=DEPTH_MAX, posinf=DEPTH_MAX, neginf=0.0), 0.0, DEPTH_MAX) / DEPTH_MAX * 2 - 1


def q(x, probs=(1, 5, 25, 50, 75, 95, 99)):
    return {f'p{v}': float(np.percentile(x, v)) for v in probs}


a.out.mkdir(parents=True, exist_ok=True)
report = {'recipe': {'num_tokens': a.tokens, 'resolution_level': 3, 'apply_mask': False,
                     'enable_depth_mask': False, 'units': 'meters', 'affine_correction': None},
          'weights': {'moge_sha256': sha256(a.moge), 'mdm_sha256': sha256(a.mdm)},
          'gt': {'source': 'RoboTwin simulator aligned depth / 1000 -> metres, nan_to_num then clip[0,1.5]'},
          'views': []}
report['weights']['matches_training_recipe'] = (
    report['weights']['moge_sha256'] == EXPECT['moge'] and report['weights']['mdm_sha256'] == EXPECT['mdm'])
(a.out / 'report.json').write_text(json.dumps(report, indent=2))

moge = MoGeModel.from_pretrained(str(a.moge)).cuda().eval().requires_grad_(False)
mdm = MDMModel.from_pretrained(str(a.mdm)).cuda().eval().requires_grad_(False)

for obs_path in a.obs:
    x = np.load(obs_path, allow_pickle=True)
    task = obs_path.parent.name
    rgb_u8 = x['rgb']                      # (3,240,320,3) uint8
    gt = x['depth_m'].astype(np.float64)   # (3,240,320) metres, already clipped to [0,1.5]
    k_px = torch.from_numpy(np.asarray(x['intrinsics'], dtype=np.float32))
    height, width = rgb_u8.shape[1:3]
    rgb = torch.from_numpy(rgb_u8).permute(0, 3, 1, 2).cuda().float() / 255.
    kn = normalize_intrinsics(k_px, height, width).cuda()
    with torch.inference_mode():
        initial = moge.infer(rgb, num_tokens=a.tokens, resolution_level=3, apply_mask=False)['depth']
        est = mdm.infer(rgb, depth_in=initial, intrinsics=kn, num_tokens=a.tokens,
                        resolution_level=3, apply_mask=False, enable_depth_mask=False)['depth']
    teacher = est.float().cpu().numpy().astype(np.float64)
    moge_only = initial.float().cpu().numpy().astype(np.float64)

    gt_vae = vae_space(gt)
    teacher_vae = vae_space(teacher)
    for ci, cam in enumerate(CAMERAS):
        T, G = teacher[ci], gt[ci]
        # GT saved already clipped at 1.5 m; only unsaturated GT pixels carry a usable metric target.
        valid = (G > 0.05) & (G < 1.49) & np.isfinite(T) & (T > 0)
        row = {'task': task, 'camera': cam, 'valid_gt_pixels': int(valid.sum()),
               'valid_gt_fraction': float(valid.mean()),
               'gt_clipped_at_1p5_fraction': float((G >= 1.49).mean()),
               'teacher_over_1p5m_fraction': float((T > DEPTH_MAX).mean()),
               'teacher_metres': {'min': float(T.min()), 'max': float(T.max()), **q(T)},
               'gt_metres': {'min': float(G.min()), 'max': float(G.max()), **q(G)},
               'moge_only_metres_median': float(np.median(moge_only[ci])),
               'fov_x_deg': float(2 * np.degrees(np.arctan(width / (2 * float(k_px[ci, 0, 0]))))),
               }
        if valid.sum() > 1000:
            t, g = T[valid], G[valid]
            ratio = t / g
            s_ls = float((t * g).sum() / (t * t).sum())          # least-squares scale on teacher
            A = np.stack([t, np.ones_like(t)], 1)
            coef, *_ = np.linalg.lstsq(A, g, rcond=None)
            row['fit'] = {'median_ratio_teacher_over_gt': float(np.median(ratio)),
                          'ratio_p5_p95': [float(np.percentile(ratio, 5)), float(np.percentile(ratio, 95))],
                          'least_squares_scale_to_gt': s_ls,
                          'affine_scale_to_gt': float(coef[0]), 'affine_offset_to_gt_m': float(coef[1])}
            row['error_raw'] = {'abs_rel_median': float(np.median(np.abs(t - g) / g)),
                                'abs_rel_mean': float((np.abs(t - g) / g).mean()),
                                'rmse_m': float(np.sqrt(((t - g) ** 2).mean())),
                                'median_signed_m': float(np.median(t - g)),
                                'pearson_r': float(np.corrcoef(t, g)[0, 1])}
            ts = t * row['fit']['median_ratio_teacher_over_gt'] ** -1
            row['error_after_median_scale'] = {
                'abs_rel_median': float(np.median(np.abs(ts - g) / g)),
                'rmse_m': float(np.sqrt(((ts - g) ** 2).mean()))}
            ta = t * coef[0] + coef[1]
            row['error_after_affine'] = {'abs_rel_median': float(np.median(np.abs(ta - g) / g)),
                                         'rmse_m': float(np.sqrt(((ta - g) ** 2).mean()))}
        # The number that actually matters: difference in the tensor the depth VAE sees.
        d = teacher_vae[ci] - gt_vae[ci]
        row['vae_input_space'] = {
            'range': 2.0,
            'rms': float(np.sqrt((d ** 2).mean())),
            'mean_abs': float(np.abs(d).mean()),
            'mean_signed': float(d.mean()),
            'abs_percentiles': q(np.abs(d)),
            'fraction_abs_over_0p2': float((np.abs(d) > 0.2).mean()),
            'fraction_abs_over_0p5': float((np.abs(d) > 0.5).mean()),
            'teacher_saturated_high_fraction': float((teacher_vae[ci] >= 0.999).mean()),
            'gt_saturated_high_fraction': float((gt_vae[ci] >= 0.999).mean()),
            'teacher_mean': float(teacher_vae[ci].mean()), 'gt_mean': float(gt_vae[ci].mean()),
            'teacher_std': float(teacher_vae[ci].std()), 'gt_std': float(gt_vae[ci].std())}
        report['views'].append(row)
    np.savez_compressed(a.out / f'{task}_depth.npz', teacher=teacher.astype(np.float16),
                        moge_only=moge_only.astype(np.float16), gt=gt.astype(np.float16))
    (a.out / 'report.json').write_text(json.dumps(report, indent=2))
    print(task, 'done', flush=True)

v = report['views']
report['summary'] = {
    'views': len(v),
    'tasks': sorted({r['task'] for r in v}),
    'median_fitted_scale_teacher_to_gt': float(np.median([r['fit']['least_squares_scale_to_gt'] for r in v if 'fit' in r])),
    'fitted_scale_range': [float(min(r['fit']['least_squares_scale_to_gt'] for r in v if 'fit' in r)),
                           float(max(r['fit']['least_squares_scale_to_gt'] for r in v if 'fit' in r))],
    'median_abs_rel_raw': float(np.median([r['error_raw']['abs_rel_median'] for r in v if 'error_raw' in r])),
    'median_abs_rel_after_scale': float(np.median([r['error_after_median_scale']['abs_rel_median'] for r in v if 'error_raw' in r])),
    'median_vae_space_rms': float(np.median([r['vae_input_space']['rms'] for r in v])),
    'vae_space_rms_range': [float(min(r['vae_input_space']['rms'] for r in v)),
                            float(max(r['vae_input_space']['rms'] for r in v))],
    'median_teacher_over_1p5m_fraction': float(np.median([r['teacher_over_1p5m_fraction'] for r in v])),
    'median_gt_clipped_fraction': float(np.median([r['gt_clipped_at_1p5_fraction'] for r in v])),
}
(a.out / 'report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report['summary'], indent=2), flush=True)
