"""Copy evenly spaced frames of a clean-release episode into the calibration frame layout.

Writes `f<i>/<camera>/{rgb,intrinsic_cv,extrinsic_cv,cam2world_gl}` exactly as the
release ships them; the release has no depth, so no `gt_depth_m` exists here.
Legacy release JPEGs decode straight to RGB order (see S1.md); no channel swap.
"""
import argparse, hashlib, json
from pathlib import Path
import cv2, h5py, numpy as np

p = argparse.ArgumentParser()
p.add_argument('--hdf5', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--frames', type=int, default=6)
a = p.parse_args()

CAMERAS = ('front_camera', 'head_camera', 'left_camera', 'right_camera')
out, picked = {}, None
with h5py.File(a.hdf5, 'r') as h:
    n = len(h['joint_action/vector'])
    picked = np.unique(np.linspace(0, n - 1, a.frames).round().astype(int)).tolist()
    for i, t in enumerate(picked):
        for cam in CAMERAS:
            g = h[f'observation/{cam}']
            rgb = cv2.imdecode(np.frombuffer(g['rgb'][t], np.uint8), cv2.IMREAD_COLOR)
            out[f'f{i}/{cam}/rgb'] = rgb
            for field in ('intrinsic_cv', 'extrinsic_cv', 'cam2world_gl'):
                out[f'f{i}/{cam}/{field}'] = np.asarray(g[field][t])
a.out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.out / 'calib_frames.npz', **out)
digest = hashlib.sha256(a.hdf5.read_bytes()).hexdigest()
(a.out / 'release.json').write_text(json.dumps({'source': str(a.hdf5), 'source_sha256': digest,
                                                'episode_length': n, 'frames': picked}, indent=1))
print(a.out.name, picked)
