"""Score a release-only calibration against simulator ground-truth depth.

Ground truth enters here and only here, as the measurement reference. Reports
what the depth VAE would actually consume: abs-rel, far-plane saturation and
[-1,1] tensor error before and after calibration, plus the per-view oracle scale
as the attainable ceiling for a single-scale correction.
"""
import argparse, json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--frames', type=Path, nargs='+', required=True)
p.add_argument('--teacher', type=Path, nargs='+', required=True)
p.add_argument('--calibration', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--mosaic', nargs='+', default=['head_camera:0.6667', 'left_camera:0.16665', 'right_camera:0.16665'])
a = p.parse_args()

DEPTH_MAX = 1.5
weights = {k: float(v) for k, v in (s.split(':') for s in a.mosaic)}
calibration = json.loads(a.calibration.read_text())
scales = {c: f['scale'] for c, f in calibration['per_camera'].items()}
per_view = {k: v['scale'] for k, v in calibration.get('per_view', {}).items() if v.get('scale')}


def scale_for(episode, frame, cam):
    """Per-view scale when the calibration has one, else the per-camera fallback."""
    return per_view.get(f'{episode}/{frame}/{cam}', scales.get(cam))


def vae_space(x):
    return np.clip(np.nan_to_num(x, nan=DEPTH_MAX, posinf=DEPTH_MAX, neginf=0.0), 0.0, DEPTH_MAX) / DEPTH_MAX * 2 - 1


def metrics(teacher, gt):
    valid = (gt > 0.05) & (gt < 1.49) & np.isfinite(teacher) & (teacher > 0)
    out = {'valid_fraction': float(valid.mean())}
    tv, gv = teacher[valid], gt[valid]
    out['abs_rel_median'] = float(np.median(np.abs(tv - gv) / gv))
    out['abs_rel_mean'] = float((np.abs(tv - gv) / gv).mean())
    out['rmse_m'] = float(np.sqrt(((tv - gv) ** 2).mean()))
    out['oracle_scale'] = float((tv * gv).sum() / max((tv * tv).sum(), 1e-12))
    t_or = tv * out['oracle_scale']
    out['abs_rel_median_oracle_scale'] = float(np.median(np.abs(t_or - gv) / gv))
    d = vae_space(teacher) - vae_space(gt)
    out['vae_rms'] = float(np.sqrt((d ** 2).mean()))
    out['vae_mean_abs'] = float(np.abs(d).mean())
    out['saturated_high_fraction'] = float((vae_space(teacher) >= 0.999).mean())
    out['gt_saturated_high_fraction'] = float((vae_space(gt) >= 0.999).mean())
    out['over_1p5m_fraction'] = float((teacher > DEPTH_MAX).mean())
    return out


report = {'reference': 'RoboTwin simulator aligned GT depth, used only as the measurement reference',
          'calibration': str(a.calibration), 'per_camera_scale': scales, 'views': [], 'episodes': {}}
stores = {Path(f).parent.name: np.load(f) for f in a.frames}
teachers = {Path(f).parent.name: np.load(f) for f in a.teacher}

for episode, z in sorted(stores.items()):
    tz = teachers[episode]
    for key in sorted(k for k in z.files if k.endswith('/gt_depth_m')):
        frame, cam = key.split('/')[0], key.split('/')[1]
        scale = scale_for(episode, frame, cam)
        if scale is None:
            continue
        gt = np.clip(np.nan_to_num(np.asarray(z[key], dtype=np.float64), nan=DEPTH_MAX,
                                   posinf=DEPTH_MAX, neginf=0.0), 0.0, DEPTH_MAX)
        teacher = np.asarray(tz[f'{frame}/{cam}/teacher_m'], dtype=np.float64)
        row = {'episode': episode, 'frame': frame, 'camera': cam, 'scale_applied': scale,
               'per_view': f'{episode}/{frame}/{cam}' in per_view,
               'raw': metrics(teacher, gt), 'calibrated': metrics(teacher * scale, gt)}
        row['oracle_vs_calibrated_scale'] = {'oracle': row['raw']['oracle_scale'],
                                             'calibrated': scale,
                                             'ratio': scale / row['raw']['oracle_scale']}
        report['views'].append(row)

rows = report['views']


def agg(field, stage):
    return [r[stage][field] for r in rows]


def mosaic_mean(field, stage):
    per_frame = {}
    for r in rows:
        per_frame.setdefault((r['episode'], r['frame']), []).append(r)
    values = []
    for group in per_frame.values():
        total = sum(weights.get(r['camera'], 0.0) for r in group)
        if total <= 0:
            continue
        values.append(sum(weights.get(r['camera'], 0.0) * r[stage][field] for r in group) / total)
    return float(np.mean(values)) if values else None


report['summary'] = {
    'views': len(rows),
    'per_view_fraction': float(np.mean([r['per_view'] for r in rows])),
    'cameras': sorted({r['camera'] for r in rows}),
    'abs_rel_median': {s: float(np.median(agg('abs_rel_median', s))) for s in ('raw', 'calibrated')},
    'abs_rel_median_oracle_ceiling': float(np.median(agg('abs_rel_median_oracle_scale', 'raw'))),
    'vae_rms_median': {s: float(np.median(agg('vae_rms', s))) for s in ('raw', 'calibrated')},
    'mosaic_vae_rms_mean': {s: mosaic_mean('vae_rms', s) for s in ('raw', 'calibrated')},
    'mosaic_saturation_mean': {s: mosaic_mean('saturated_high_fraction', s) for s in ('raw', 'calibrated')},
    'gt_saturation_mean': mosaic_mean('gt_saturated_high_fraction', 'raw'),
    'calibrated_over_oracle_scale': {
        c: {'median': float(np.median([r['oracle_vs_calibrated_scale']['ratio'] for r in rows if r['camera'] == c])),
            'min': float(np.min([r['oracle_vs_calibrated_scale']['ratio'] for r in rows if r['camera'] == c])),
            'max': float(np.max([r['oracle_vs_calibrated_scale']['ratio'] for r in rows if r['camera'] == c]))}
        for c in sorted({r['camera'] for r in rows})},
    'oracle_scale_spread': {
        c: {'median': float(np.median([r['raw']['oracle_scale'] for r in rows if r['camera'] == c])),
            'min': float(np.min([r['raw']['oracle_scale'] for r in rows if r['camera'] == c])),
            'max': float(np.max([r['raw']['oracle_scale'] for r in rows if r['camera'] == c]))}
        for c in sorted({r['camera'] for r in rows})},
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2))
print(json.dumps(report['summary'], indent=2))
