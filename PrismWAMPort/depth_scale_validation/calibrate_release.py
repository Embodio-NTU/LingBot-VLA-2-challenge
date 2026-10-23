"""Per-camera metric depth scale from release-only information.

Absolute scale is recovered from the metric camera poses the clean release ships
per frame. No ground truth depth, point cloud, table height or scene constant is
used anywhere; the fields read are `<frame>/<camera>/{rgb,intrinsic_cv,
extrinsic_cv}` plus the RGB-derived teacher depth. Opening a `gt_depth_m` array
raises.

Three anchors, reported separately so they can be cross-checked:

  A1  known-motion triangulation -- SIFT correspondences between the same camera
      at two times, triangulated with the known metric poses. Strong for the
      wrist cameras, which translate tens of centimetres along the trajectory,
      and useless for the static head/front cameras.
  A2  cross-camera triangulation -- same engine, two cameras at one instant.
      Limited by descriptor matching across a 0.5 m baseline and a large
      viewpoint change on low-texture clean scenes.
  A3  dense cross-view depth consistency -- descriptor free. Unproject one
      view's scaled depth, project into another view, and require that view's
      own scaled depth to agree. Fixed metric camera centres make this
      determine absolute scale rather than only relative shape; a trimmed loss
      absorbs occlusion. This is the anchor that works for static cameras.

A4 (dense photometric agreement) is computed alongside A3 as an independent
appearance-based check on the same warp.
"""
import argparse, itertools, json
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import minimize

p = argparse.ArgumentParser()
p.add_argument('--frames', type=Path, nargs='+', required=True)
p.add_argument('--teacher', type=Path, nargs='+', required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--upscale', type=int, default=3)
p.add_argument('--ratio', type=float, default=0.85)
p.add_argument('--min-baseline-m', type=float, default=0.03)
p.add_argument('--max-sampson-px', type=float, default=2.0)
p.add_argument('--max-reproj-px', type=float, default=1.5)
p.add_argument('--min-angle-deg', type=float, default=1.0)
p.add_argument('--depth-range-m', type=float, nargs=2, default=(0.05, 4.0))
p.add_argument('--stride', type=int, default=4, help='pixel subsampling for the dense anchors')
p.add_argument('--max-pairs-per-camera-pair', type=int, default=10,
               help='cap on dense pairs per ordered camera pair, keeping the widest baselines')
p.add_argument('--trim', type=float, default=0.6, help='kept fraction of squared residuals')
p.add_argument('--invalid-residual', type=float, default=1.0)
p.add_argument('--scale-bounds', type=float, nargs=2, default=(0.1, 5.0))
p.add_argument('--profile-points', type=int, default=61)
a = p.parse_args()

FORBIDDEN = 'gt_depth_m'
LO, HI = a.depth_range_m


def read(z, frame, cam, field):
    if FORBIDDEN in field:
        raise AssertionError('calibration may not read ground-truth depth')
    return z[f'{frame}/{cam}/{field}']


def pose(extrinsic):
    e = np.asarray(extrinsic, dtype=np.float64)
    if e.shape == (4, 4):
        e = e[:3]
    if e.shape != (3, 4):
        raise ValueError(f'Unexpected extrinsic shape {e.shape}')
    return e[:, :3].copy(), e[:, 3].copy()


def sift_features(rgb, upscale):
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    big = cv2.resize(grey, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.005, edgeThreshold=25)
    kp, desc = sift.detectAndCompute(big, None)
    if desc is None or len(kp) < 2:
        return np.zeros((0, 2)), None
    return np.array([k.pt for k in kp], dtype=np.float64) / upscale, desc


def mutual_matches(d1, d2, ratio):
    bf = cv2.BFMatcher(cv2.NORM_L2)
    forward = bf.knnMatch(d1, d2, k=2)
    backward = bf.knnMatch(d2, d1, k=2)
    best_back = {m[0].queryIdx: m[0].trainIdx for m in backward if len(m) >= 1}
    out = []
    for m in forward:
        if len(m) < 2 or m[0].distance >= ratio * m[1].distance:
            continue
        if best_back.get(m[0].trainIdx, -1) != m[0].queryIdx:
            continue
        out.append((m[0].queryIdx, m[0].trainIdx))
    return out


def sampson(F, x1, x2):
    o = np.ones((len(x1), 1))
    p1 = np.hstack([x1, o]); p2 = np.hstack([x2, o])
    Fx1 = p1 @ F.T; Ftx2 = p2 @ F
    num = np.einsum('ij,ij->i', p2, Fx1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def bilinear(image, xy, fill=np.nan):
    h, w = image.shape
    x, y = xy[:, 0], xy[:, 1]
    inside = (x >= 0) & (y >= 0) & (x <= w - 1.001) & (y <= h - 1.001)
    out = np.full(len(xy), fill, dtype=np.float64)
    if not inside.any():
        return out, inside
    xi, yi = x[inside], y[inside]
    x0 = np.floor(xi).astype(int); y0 = np.floor(yi).astype(int)
    fx = xi - x0; fy = yi - y0
    out[inside] = (image[y0, x0] * (1 - fx) * (1 - fy) + image[y0, x0 + 1] * fx * (1 - fy)
                   + image[y0 + 1, x0] * (1 - fx) * fy + image[y0 + 1, x0 + 1] * fx * fy)
    return out, inside


def robust_scale(teacher, metric):
    ratios = metric / teacher
    s = float(np.median(ratios))
    for _ in range(40):
        residual = s * teacher - metric
        sigma = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-9
        u = residual / (4.685 * sigma)
        w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
        if w.sum() < 4:
            break
        new = float((w * teacher * metric).sum() / max((w * teacher * teacher).sum(), 1e-12))
        if abs(new - s) < 1e-10:
            s = new; break
        s = new
    residual = s * teacher - metric
    return {'scale': s, 'median_ratio': float(np.median(ratios)),
            'ratio_p25_p75': [float(np.percentile(ratios, 25)), float(np.percentile(ratios, 75))],
            'points': int(len(teacher)),
            'abs_rel_after_scale_median': float(np.median(np.abs(residual) / metric)),
            'rmse_m': float(np.sqrt((residual ** 2).mean()))}


# ---------------------------------------------------------------- load views
views = {}
for frame_path, teacher_path in zip(a.frames, a.teacher):
    episode = Path(frame_path).parent.name
    z = np.load(frame_path); tz = np.load(teacher_path)
    for key in sorted(k for k in z.files if k.endswith('/rgb')):
        frame, cam = key.split('/')[0], key.split('/')[1]
        rgb = np.asarray(read(z, frame, cam, 'rgb'))
        R, t = pose(read(z, frame, cam, 'extrinsic_cv'))
        K = np.asarray(read(z, frame, cam, 'intrinsic_cv'), dtype=np.float64)
        teacher = np.asarray(tz[f'{frame}/{cam}/teacher_m'], dtype=np.float64)
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.
        views[(episode, frame, cam)] = {
            'R': R, 't': t, 'K': K, 'Kinv': np.linalg.inv(K), 'C': -R.T @ t,
            'teacher': teacher, 'grey': grey, 'rgb': rgb, 'shape': teacher.shape}

cameras = sorted({k[2] for k in views})
episodes = sorted({k[0] for k in views})
report = {'inputs_used': ['rgb', 'intrinsic_cv', 'extrinsic_cv', 'teacher_depth(rgb-derived)'],
          'ground_truth_used': False, 'cameras': cameras, 'episodes': episodes,
          'views': len(views), 'settings': {k: v for k, v in vars(a).items() if not isinstance(v, (Path, list))}}

# ------------------------------------------------- A1/A2 sparse triangulation
features = {k: sift_features(v['rgb'], a.upscale) for k, v in views.items()}
samples, pair_log = {}, []
keys = sorted(views)
for k1, k2 in itertools.combinations(keys, 2):
    if k1[0] != k2[0]:
        continue
    same_camera, same_frame = k1[2] == k2[2], k1[1] == k2[1]
    if not (same_camera or same_frame):
        continue
    (kp1, d1), (kp2, d2) = features[k1], features[k2]
    if d1 is None or d2 is None:
        continue
    v1, v2 = views[k1], views[k2]
    baseline = float(np.linalg.norm(v1['C'] - v2['C']))
    if baseline < a.min_baseline_m:
        continue
    pairs = mutual_matches(d1, d2, a.ratio)
    if len(pairs) < 8:
        continue
    x1 = kp1[[q for q, _ in pairs]]; x2 = kp2[[t for _, t in pairs]]
    R_rel = v2['R'] @ v1['R'].T; t_rel = v2['t'] - R_rel @ v1['t']
    tx = np.array([[0, -t_rel[2], t_rel[1]], [t_rel[2], 0, -t_rel[0]], [-t_rel[1], t_rel[0], 0]])
    F = np.linalg.inv(v2['K']).T @ (tx @ R_rel) @ v1['Kinv']
    keep = sampson(F, x1, x2) < a.max_sampson_px
    if keep.sum() < 8:
        continue
    x1, x2 = x1[keep], x2[keep]
    P1 = v1['K'] @ np.hstack([v1['R'], v1['t'][:, None]])
    P2 = v2['K'] @ np.hstack([v2['R'], v2['t'][:, None]])
    Xh = cv2.triangulatePoints(P1, P2, x1.T, x2.T)
    finite = np.abs(Xh[3]) > 1e-9
    Xw = (Xh[:3] / np.where(finite, Xh[3], 1.0)).T
    z1 = (v1['R'] @ Xw.T).T[:, 2] + v1['t'][2]
    z2 = (v2['R'] @ Xw.T).T[:, 2] + v2['t'][2]
    ok = finite & (z1 > LO) & (z1 < HI) & (z2 > LO) & (z2 < HI)
    hom = np.hstack([Xw, np.ones((len(Xw), 1))])
    pr1 = (P1 @ hom.T).T; pr2 = (P2 @ hom.T).T
    with np.errstate(invalid='ignore', divide='ignore'):
        e1 = np.linalg.norm(pr1[:, :2] / pr1[:, 2:3] - x1, axis=1)
        e2 = np.linalg.norm(pr2[:, :2] / pr2[:, 2:3] - x2, axis=1)
    ok &= (e1 < a.max_reproj_px) & (e2 < a.max_reproj_px)
    r1 = Xw - v1['C']; r2 = Xw - v2['C']
    cosang = np.einsum('ij,ij->i', r1, r2) / np.maximum(
        np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1), 1e-12)
    angle = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    ok &= angle > a.min_angle_deg
    if ok.sum() < 4:
        continue
    kind = 'A1_known_motion' if same_camera else 'A2_cross_camera'
    for key, x, zz in ((k1, x1[ok], z1[ok]), (k2, x2[ok], z2[ok])):
        rows = np.clip(np.rint(x[:, 1]).astype(int), 0, views[key]['shape'][0] - 1)
        cols = np.clip(np.rint(x[:, 0]).astype(int), 0, views[key]['shape'][1] - 1)
        td = views[key]['teacher'][rows, cols]
        valid = np.isfinite(td) & (td > 1e-3)
        if not valid.any():
            continue
        bucket = samples.setdefault((key[2], kind), {'teacher': [], 'metric': []})
        bucket['teacher'].append(td[valid]); bucket['metric'].append(zz[valid])
    pair_log.append({'a': list(k1), 'b': list(k2), 'baseline_m': baseline, 'kind': kind,
                     'matched': len(pairs), 'triangulated': int(ok.sum()),
                     'median_angle_deg': float(np.median(angle[ok]))})

report['sparse_pairs'] = pair_log
report['sparse'] = {}
for (cam, kind), data in sorted(samples.items()):
    report['sparse'].setdefault(kind, {})[cam] = robust_scale(
        np.concatenate(data['teacher']), np.concatenate(data['metric']))

# ------------------------------------------- A3/A4 dense cross-view agreement
# Stratify by ordered camera pair and keep the widest baselines in each stratum:
# the cost is linear in the pair count, and wide baselines carry the scale signal.
candidates = {}
for k1, k2 in itertools.permutations(keys, 2):
    if k1[0] != k2[0]:
        continue
    same_camera, same_frame = k1[2] == k2[2], k1[1] == k2[1]
    if not (same_camera or same_frame):
        continue
    baseline = float(np.linalg.norm(views[k1]['C'] - views[k2]['C']))
    if baseline < a.min_baseline_m:
        continue
    candidates.setdefault((k1[2], k2[2]), []).append((baseline, k1, k2))

dense_pairs = []
for stratum in candidates.values():
    stratum.sort(key=lambda row: -row[0])
    dense_pairs.extend((k1, k2) for _, k1, k2 in stratum[:a.max_pairs_per_camera_pair])

# One cache per source view; the warp depends on the target only through its pose.
for key in {k1 for k1, _ in dense_pairs}:
    v = views[key]
    h, w = v['shape']
    vv, uu = np.mgrid[0:h:a.stride, 0:w:a.stride]
    uu = uu.ravel(); vv = vv.ravel()
    d = v['teacher'][vv, uu]
    v['dense'] = {'rays': v['Kinv'] @ np.stack([uu, vv, np.ones_like(uu)]).astype(np.float64),
                  'd': d, 'finite': np.isfinite(d) & (d > 1e-3),
                  'grey': v['grey'][vv, uu], 'n': len(d)}


def pair_residual(k1, k2, s1, s2):
    """Relative depth disagreement and photometric error of the k1->k2 warp."""
    v1, v2 = views[k1], views[k2]
    cache = v1['dense']
    d = cache['d'] * s1
    X = cache['rays'] * d
    Xw = v1['R'].T @ (X - v1['t'][:, None])
    Xs = v2['R'] @ Xw + v2['t'][:, None]
    z = Xs[2]
    with np.errstate(invalid='ignore', divide='ignore'):
        proj = (v2['K'] @ Xs)[:2] / z
    residual = np.full(cache['n'], a.invalid_residual)
    photo = np.full(cache['n'], a.invalid_residual)
    ok = cache['finite'] & np.isfinite(z) & (z > LO) & (z < HI)
    if ok.any():
        xy = proj[:, ok].T
        d2, inside = bilinear(v2['teacher'], xy)
        g2, _ = bilinear(v2['grey'], xy)
        good = inside & np.isfinite(d2) & (d2 > 1e-3)
        idx = np.where(ok)[0][good]
        residual[idx] = np.abs(s2 * d2[good] - z[ok][good]) / np.maximum(z[ok][good], 1e-6)
        photo[idx] = np.abs(g2[good] - cache['grey'][ok][good])
    return residual, photo


def trimmed(values):
    q = np.quantile(values, a.trim)
    kept = values[values <= q]
    return float((kept ** 2).mean()) if len(kept) else float('inf')


index = {c: i for i, c in enumerate(cameras)}


def objective(log_scales, photometric=False):
    scales = np.exp(log_scales)
    total = 0.0
    for k1, k2 in dense_pairs:
        residual, photo = pair_residual(k1, k2, scales[index[k1[2]]], scales[index[k2[2]]])
        total += trimmed(photo if photometric else residual)
    return total / max(len(dense_pairs), 1)


start = np.zeros(len(cameras))
for cam in cameras:
    for kind in ('A1_known_motion', 'A2_cross_camera'):
        fit = report['sparse'].get(kind, {}).get(cam)
        if fit and fit['points'] >= 30:
            start[index[cam]] = np.log(np.clip(fit['scale'], *a.scale_bounds)); break

bounds = [(np.log(a.scale_bounds[0]), np.log(a.scale_bounds[1]))] * len(cameras)


def solve(photometric, init):
    """Coordinate descent on a shrinking log grid, then a short simplex polish.

    The trimmed loss is piecewise flat, so a plain simplex started far from the
    optimum stalls; the sweep brackets each camera globally first.
    """
    cost = lambda x: objective(x, photometric=photometric)
    current = init.copy()
    half = np.log(4.0)
    for _ in range(3):
        for cam in cameras:
            i = index[cam]
            grid = np.linspace(max(current[i] - half, bounds[i][0]),
                               min(current[i] + half, bounds[i][1]), 21)
            values = []
            for candidate in grid:
                probe = current.copy(); probe[i] = candidate
                values.append(cost(probe))
            current[i] = grid[int(np.argmin(values))]
        half /= 3.0
        print(f'sweep {"photo" if photometric else "depth"} '
              f'{ {c: round(float(np.exp(current[index[c]])), 4) for c in cameras} } '
              f'cost={cost(current):.6g}', flush=True)
    polished = minimize(cost, current, method='Nelder-Mead',
                        options={'xatol': 1e-4, 'fatol': 1e-10, 'maxiter': 600, 'maxfev': 600})
    if polished.fun < cost(current):
        current = polished.x
    return np.exp(np.clip(current, bounds[0][0], bounds[0][1])), float(cost(current))


dense_scales, dense_cost = solve(False, start)
report['dense'] = {'A3_depth_consistency': {cam: float(dense_scales[index[cam]]) for cam in cameras},
                   'cost': dense_cost, 'pairs': len(dense_pairs),
                   'pairs_per_camera_pair': {f'{c1}->{c2}': len(v) for (c1, c2), v in sorted(candidates.items())},
                   'pixels_per_view': int(views[dense_pairs[0][0]]['dense']['n']),
                   'start': {cam: float(np.exp(start[index[cam]])) for cam in cameras}}

photo_scales, photo_cost = solve(True, np.log(dense_scales))
report['dense']['A4_photometric'] = {cam: float(photo_scales[index[cam]]) for cam in cameras}
report['dense']['A4_cost'] = photo_cost

# 1-D conditioning profiles around the dense solution.
profiles = {}
for cam in cameras:
    grid = np.exp(np.linspace(np.log(0.15), np.log(3.5), a.profile_points))
    costs = []
    for value in grid:
        probe = dense_scales.copy(); probe[index[cam]] = value
        costs.append(objective(np.log(probe)))
    costs = np.asarray(costs)
    best = int(np.argmin(costs))
    span = costs.max() - costs.min()
    half = np.where(costs <= costs.min() + 0.25 * span)[0] if span > 0 else np.array([best])
    profiles[cam] = {'argmin_scale': float(grid[best]),
                     'cost_min': float(costs.min()), 'cost_max': float(costs.max()),
                     'quarter_depth_scale_interval': [float(grid[half.min()]), float(grid[half.max()])],
                     'grid': grid.round(4).tolist(), 'cost': costs.round(8).tolist()}
report['dense']['profiles'] = profiles

# -------------------------------------------------------------- final choice
final = {}
for cam in cameras:
    a1 = report['sparse'].get('A1_known_motion', {}).get(cam)
    chosen, source = float(dense_scales[index[cam]]), 'A3_depth_consistency'
    if a1 and a1['points'] >= 30:
        chosen, source = a1['scale'], 'A1_known_motion'
    final[cam] = {'scale': chosen, 'source': source,
                  'A1': a1['scale'] if a1 else None,
                  'A2': report['sparse'].get('A2_cross_camera', {}).get(cam, {}).get('scale'),
                  'A3': float(dense_scales[index[cam]]),
                  'A4': float(photo_scales[index[cam]]),
                  'A3_profile_argmin': profiles[cam]['argmin_scale']}
report['per_camera'] = final

a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2))
print(json.dumps({'views': report['views'], 'dense_pairs': len(dense_pairs),
                  'sparse_pairs': len(pair_log), 'per_camera': final}, indent=2))
