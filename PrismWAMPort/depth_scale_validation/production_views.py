"""Run the production s1_calibration.fit_view_scale over calibration frames.

Emits the calibration schema score_calibration.py reads. Reads only rgb-derived
teacher depth and the release camera fields; `gt_depth_m` is never opened.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--port', type=Path, required=True, help='PrismWAMPort directory')
p.add_argument('--frames', type=Path, nargs='+', required=True)
p.add_argument('--teacher', type=Path, nargs='+', required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.port))
from s1_calibration import fit_view_scale, VIEW_SCALE_METHOD, VIEW_SCALE_SETTINGS

report = {'method': VIEW_SCALE_METHOD, 'settings': VIEW_SCALE_SETTINGS, 'ground_truth_used': False,
          'per_view': {}, 'per_camera': {}}
for frame_path, teacher_path in zip(a.frames, a.teacher):
    episode = Path(frame_path).parent.name
    task = episode.split('@')[0]
    z, tz = np.load(frame_path), np.load(teacher_path)
    for key in sorted(k for k in z.files if k.endswith('/intrinsic_cv')):
        frame, cam = key.split('/')[:2]
        scale, fit = fit_view_scale(tz[f'{frame}/{cam}/teacher_m'], z[key], z[f'{frame}/{cam}/extrinsic_cv'],
                                    z[f'{frame}/{cam}/cam2world_gl'], task)
        report['per_view'][f'{episode}/{frame}/{cam}'] = {
            'scale': scale, 'source': fit['plane'],
            'fits': {n: f for n, f in fit['fits'].items()}}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=1))
print('views', len(report['per_view']), 'fitted', sum(v['scale'] is not None for v in report['per_view'].values()))
