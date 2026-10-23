"""Offline comparison of peak-selection rules on stored profiles (analysis only)."""
import json, sys
import numpy as np
cal = json.load(open(sys.argv[1]))
score = json.load(open(sys.argv[2]))


def local_peaks(y):
    return [i for i in range(1, len(y) - 1) if y[i] >= y[i - 1] and y[i] > y[i + 1]]


def rules(pl, xv, x):
    out = {}
    if pl.max() <= 0:
        return out
    pn = pl / pl.max()
    xn = xv / xv.max() if xv.max() > 0 else np.zeros_like(xv)
    pk = local_peaks(pn)
    out['R0_plane_argmax'] = int(np.argmax(pn))
    for tau in (0.3, 0.4, 0.5, 0.6):
        cand = [i for i in pk if pn[i] >= tau]
        out[f'R3_smallest_peak>={tau}'] = min(cand) if cand else int(np.argmax(pn))
        if xv.max() > 0:
            out[f'R1_xview_among>={tau}'] = max(cand, key=lambda i: xn[i]) if cand else int(np.argmax(pn))
            out[f'R4_smallest_xview_ok>={tau}'] = (
                min([i for i in cand if xn[i] >= 0.5] or cand) if cand else int(np.argmax(pn)))
    return out


results = {}
by_cam = {}
for r in score['views']:
    key = f"{r['episode']}/{r['frame']}/{r['camera']}"
    pr = cal['per_view'][key].get('profiles')
    if not pr:
        continue
    x = np.array(pr['log_scale'])
    lo = np.log(r['raw']['oracle_scale'])
    for name, i in rules(np.array(pr['plane']), np.array(pr['cross_view']), x).items():
        err = abs(x[i] - lo)
        results.setdefault(name, []).append(err)
        by_cam.setdefault((name, r['camera']), []).append(err)
print(f"{'rule':32s} within10% within20% max|log| | per camera within10%")
for name, errs in sorted(results.items()):
    e = np.array(errs)
    cams = ' '.join(f"{c[:4]}={np.mean(np.array(by_cam[(name, c)]) < 0.1):.2f}"
                    for c in ('front_camera', 'head_camera', 'left_camera', 'right_camera'))
    print(f'{name:32s} {np.mean(e < 0.1):.3f}    {np.mean(e < 0.2):.3f}    {e.max():.2f} | {cams}')
