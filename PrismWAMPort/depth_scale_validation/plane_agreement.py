"""Ground-truth-free geometry check: do table and wall fits agree on the same view?

Each plane gives an independent scale from a different official constant (table
top height vs wall face y). A wrong constant would show as a systematic
wall/table ratio. Also reports the share of teacher pixels beyond the 1.5 m VAE
range before and after per-view scaling, per camera. Reads only calibration
JSON from production_views.py plus teacher depth.
"""
import json, sys
from pathlib import Path
import numpy as np

cal = json.load(open(sys.argv[1]))
roots = [Path(x) for x in sys.argv[2:]]
teachers = {}
for root in roots:
    for d in sorted(root.iterdir()):
        if (d / 'teacher.npz').exists():
            teachers[d.name] = np.load(d / 'teacher.npz')

ratios, over = {}, {}
for key, v in cal['per_view'].items():
    episode, frame, cam = key.split('/')
    t, w = v['fits'].get('table'), v['fits'].get('wall')
    if t and w and t['support'] >= .04 and w['support'] >= .04:
        ratios.setdefault(cam, []).append(np.log(w['scale'] / t['scale']))
    if episode in teachers and v['scale']:
        d = teachers[episode][f'{frame}/{cam}/teacher_m']
        over.setdefault(cam, []).append(((d > 1.5).mean(), (d * v['scale'] > 1.5).mean()))
print('wall/table scale agreement (views with both planes):')
for cam, r in sorted(ratios.items()):
    r = np.array(r)
    print(f'  {cam:13s} n={len(r):3d} median ratio {np.exp(np.median(r)):.3f}  IQR [{np.exp(np.percentile(r, 25)):.3f}, {np.exp(np.percentile(r, 75)):.3f}]')
print('share of teacher pixels > 1.5 m (raw -> per-view scaled):')
for cam, o in sorted(over.items()):
    o = np.array(o)
    print(f'  {cam:13s} n={len(o):3d} {o[:, 0].mean():.4f} -> {o[:, 1].mean():.5f}')
