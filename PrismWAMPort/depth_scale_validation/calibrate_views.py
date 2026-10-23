"""Per-view metric depth scale from release-only information.

The teacher's metric scale drifts from frame to frame (measured GT-oracle scale
for the static head camera moves 0.35-1.28 inside single episodes), so one scale
per camera cannot remove the far-plane saturation. Each view is calibrated on
its own against planes whose world position is fixed by the official simulator
source, using only the camera pose the clean release ships per frame:

  table  top z = 0.74 m (task table_height_bias, e.g. place_dual_shoes -0.1),
         footprint 1.2 x 0.7 m centred at the task table_xy_bias.
  wall   front face y = 0.40 m (box centre y=1.0, half depth 0.6).

For a pixel with unscaled teacher point P (camera frame) and world direction
D = R^T P, the scale that puts it on plane n.X = c is s = (c - n.C) / (n.D). Plane
pixels agree on s; everything else scatters. The mode of log s over pixels whose
scaled point also lands inside the plane's footprint is the view's scale. Only
`intrinsic_cv`, `extrinsic_cv` and the RGB-derived teacher depth are read;
opening `gt_depth_m` raises.
"""
import argparse, json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--frames', type=Path, nargs='+', required=True)
p.add_argument('--teacher', type=Path, nargs='+', required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--stride', type=int, default=2)
p.add_argument('--scale-bounds', type=float, nargs=2, default=(0.05, 5.0))
p.add_argument('--bandwidth', type=float, default=0.03, help='log-scale KDE bandwidth')
p.add_argument('--inlier-log', type=float, default=0.06)
p.add_argument('--margin-m', type=float, default=0.03, help='shrink plane footprints by this much')
p.add_argument('--min-support', type=float, default=0.04, help='min inlier fraction of sampled pixels')
p.add_argument('--sweep-points', type=int, default=241)
p.add_argument('--sweep-tol', type=float, default=0.03, help='relative depth agreement for the cross-view sweep')
p.add_argument('--sweep-min-range-m', type=float, default=0.12,
               help='ignore points closer than this to the swept camera (camera-body collapse)')
p.add_argument('--anchor-support', type=float, default=0.25,
               help='plane support a view needs to serve as a cross-view reference')
p.add_argument('--anchor-peak-ratio', type=float, default=0.5)
p.add_argument('--sweep-metric', choices=('unique_ref', 'source_fraction'), default='source_fraction')
p.add_argument('--fuse', choices=('product', 'plane_only'), default='plane_only')
p.add_argument('--select', choices=('argmax', 'smallest'), default='smallest')
p.add_argument('--peak-tau', type=float, default=0.5, help='min relative height of a selectable peak')
p.add_argument('--ambiguity', type=float, default=None,
               help='peak_ratio above which a view falls back to its camera median of confident views')
p.add_argument('--keep-profiles', action='store_true')
a = p.parse_args()

FORBIDDEN = 'gt_depth_m'
TABLE_TOP, TABLE_HALF = 0.74, (0.6, 0.35)
TASK_TABLE = {'place_dual_shoes': {'height_bias': -0.1},
              'dump_bin_bigbin': {'xy_bias': (0.3, 0.0)},
              'put_bottles_dustbin': {'xy_bias': (0.3, 0.0)}}
WALL_Y, WALL_HALF_X, WALL_Z = 0.40, 3.0, (0.0, 3.0)


def read(z, frame, cam, field):
    if FORBIDDEN in field:
        raise AssertionError('calibration may not read ground-truth depth')
    return np.asarray(z[f'{frame}/{cam}/{field}'], dtype=np.float64)


def planes(task):
    cfg = TASK_TABLE.get(task, {})
    h = TABLE_TOP + cfg.get('height_bias', 0.0)
    bx, by = cfg.get('xy_bias', (0.0, 0.0))
    m = a.margin_m
    table = {'axis': 2, 'value': h,
             'box': ((bx - TABLE_HALF[0] + m, bx + TABLE_HALF[0] - m),
                     (by - TABLE_HALF[1] + m, by + TABLE_HALF[1] - m), None)}
    wall = {'axis': 1, 'value': WALL_Y,
            'box': ((-WALL_HALF_X + m, WALL_HALF_X - m), None, (WALL_Z[0] + m, WALL_Z[1] - m))}
    return {'table': table, 'wall': wall}


def plane_scale(D, C, plane):
    """Mode of per-pixel plane-hitting scales; D is (3, N) unscaled world offsets."""
    ax, c = plane['axis'], plane['value']
    denom = D[ax]
    gap = c - C[ax]
    with np.errstate(divide='ignore', invalid='ignore'):
        s = gap / denom
    ok = np.isfinite(s) & (s > a.scale_bounds[0]) & (s < a.scale_bounds[1])
    W = C[:, None] + s[None] * D
    for i, rng in enumerate(plane['box']):
        if rng is not None:
            ok &= (W[i] > rng[0]) & (W[i] < rng[1])
    n_total = D.shape[1]
    if ok.sum() < 20:
        return None
    ls = np.log(s[ok])
    grid = np.arange(np.log(a.scale_bounds[0]), np.log(a.scale_bounds[1]), a.bandwidth / 4)
    # Histogram-based KDE: bin then smooth with a Gaussian of the bandwidth.
    hist, edges = np.histogram(ls, bins=np.append(grid, grid[-1] + a.bandwidth / 4))
    k = np.arange(-12, 13) * (a.bandwidth / 4)
    kernel = np.exp(-0.5 * (k / a.bandwidth) ** 2)
    dens = np.convolve(hist, kernel, mode='same')
    top = int(np.argmax(dens))
    pick = top
    if a.select == 'smallest':
        # Every non-table horizontal surface inside the footprint lies above the
        # table (and everything in front of the wall lies in front of it), so a
        # spurious plane always solves to a LARGER scale than the true one.
        peaks = [i for i in range(1, len(dens) - 1)
                 if dens[i] >= dens[i - 1] and dens[i] > dens[i + 1] and dens[i] >= a.peak_tau * dens[top]]
        pick = min(peaks) if peaks else top
    mode = grid[pick] + a.bandwidth / 8
    inl = np.abs(ls - mode) < a.inlier_log
    # Highest density away from the chosen peak, for an ambiguity ratio.
    far = np.abs(grid - mode) > 3 * a.inlier_log
    second = float(dens[far].max()) if far.any() else 0.0
    return {'scale': float(np.exp(np.median(ls[inl]))), 'support': float(inl.sum() / n_total),
            'candidates': int(ok.sum()), 'peak_ratio': float(second / max(dens[pick], 1e-9)),
            'spread_log_iqr': float(np.subtract(*np.percentile(ls[inl], [75, 25]))),
            'density': (grid, dens / n_total)}


def cross_view_profile(view, refs, grid):
    """Distinct reference pixels confirmed by the swept view at each log scale.

    `refs` carry metric depth from their own plane fit. Counting distinct
    reference pixels (not source pixels) stops the s -> 0 collapse, where every
    source point lands on the camera body as seen from the reference, from
    looking like agreement.
    """
    profile = np.zeros(len(grid))
    rng = np.linalg.norm(view['D'], axis=0)
    for ref in refs:
        h, w = ref['depth'].shape
        for i, ls in enumerate(grid):
            s = np.exp(ls)
            keep = s * rng > a.sweep_min_range_m
            X = view['C'][:, None] + s * view['D'][:, keep]
            Xr = ref['R'] @ X + ref['t'][:, None]
            z = Xr[2]
            front = z > 0.05
            if not front.any():
                continue
            uv = (ref['K'] @ Xr[:, front])[:2] / z[front]
            u = np.rint(uv[0]).astype(int); v = np.rint(uv[1]).astype(int)
            inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            u, v, zz = u[inside], v[inside], z[front][inside]
            dr = ref['depth'][v, u]
            agree = np.abs(zz - dr) < a.sweep_tol * dr
            if a.sweep_metric == 'unique_ref':
                profile[i] += len(np.unique(v[agree] * w + u[agree])) / (h * w)
            else:
                # Fraction of all swept points (not only visible ones), so points
                # flying out of the reference image count as disagreement.
                profile[i] += agree.sum() / max(len(rng), 1)
    return profile


report = {'inputs_used': ['intrinsic_cv', 'extrinsic_cv', 'teacher_depth(rgb-derived)',
                          'official simulator table/wall geometry'],
          'ground_truth_used': False, 'settings': {k: v for k, v in vars(a).items()
                                                   if not isinstance(v, (Path, list))},
          'per_view': {}}

# Stage 1: plane anchors, independently per view.
views = {}
for frame_path, teacher_path in zip(a.frames, a.teacher):
    episode = Path(frame_path).parent.name
    task = episode.split('@')[0]
    z = np.load(frame_path); tz = np.load(teacher_path)
    pl = planes(task)
    for key in sorted(k for k in z.files if k.endswith('/intrinsic_cv')):
        frame, cam = key.split('/')[:2]
        K = read(z, frame, cam, 'intrinsic_cv')
        E = read(z, frame, cam, 'extrinsic_cv')[:3]
        R, t = E[:, :3], E[:, 3]
        C = -R.T @ t
        d = np.asarray(tz[f'{frame}/{cam}/teacher_m'], dtype=np.float64)
        h, w = d.shape
        vv, uu = np.mgrid[0:h:a.stride, 0:w:a.stride]
        dd = d[vv, uu].ravel()
        good = np.isfinite(dd) & (dd > 1e-3)
        rays = np.linalg.inv(K) @ np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
        D = R.T @ (rays[:, good] * dd[good])
        fits = {name: plane_scale(D, C, plane) for name, plane in pl.items()}
        accepted = {n: f for n, f in fits.items() if f and f['support'] >= a.min_support}
        best = max(accepted, key=lambda n: accepted[n]['support']) if accepted else None
        views[(episode, frame, cam)] = {'K': K, 'R': R, 't': t, 'C': C, 'D': D[:, ::4],
                                        'teacher': np.where(np.isfinite(d), d, 0.0),
                                        'fits': fits, 'plane': best,
                                        'plane_scale': accepted[best]['scale'] if best else None}

# Stage 2: fuse each view's plane density with agreement against confidently
# plane-anchored views of the same instant (other cameras, same frame).
grid = np.linspace(np.log(a.scale_bounds[0]), np.log(a.scale_bounds[1]), a.sweep_points)


def anchored(v):
    f = v['fits'].get(v['plane']) if v['plane'] else None
    return bool(f and f['support'] >= a.anchor_support and f['peak_ratio'] <= a.anchor_peak_ratio)


for key, v in views.items():
    refs = [{'K': r['K'], 'R': r['R'], 't': r['t'], 'depth': r['teacher'] * r['plane_scale']}
            for k, r in views.items()
            if k[:2] == key[:2] and k[2] != key[2] and anchored(r)]
    plane_density = np.zeros(len(grid))
    for f in v['fits'].values():
        if f:
            plane_density = np.maximum(plane_density, np.interp(grid, *f['density']))
    wanted = a.fuse == 'product' or a.keep_profiles
    profile = cross_view_profile(v, refs, grid) if refs and wanted else np.zeros(len(grid))
    entry = {'fits': {n: ({k: x for k, x in f.items() if k != 'density'} if f else None)
                      for n, f in v['fits'].items()},
             'camera_z': float(v['C'][2]), 'plane_source': v['plane'], 'plane_scale': v['plane_scale'],
             'anchored': anchored(v), 'references': len(refs)}
    if a.keep_profiles:
        entry['profiles'] = {'log_scale': grid.round(4).tolist(),
                             'plane': plane_density.round(5).tolist(),
                             'cross_view': profile.round(5).tolist()}
    if a.fuse == 'product' and profile.max() > 0 and plane_density.max() > 0:
        # A floor keeps the cross-view peak alive where no plane is visible.
        fused = (0.15 + plane_density / plane_density.max()) * (profile / profile.max())
        i = int(np.argmax(fused))
        candidate = float(np.exp(grid[i]))
        # Prefer the plane's inlier median when the fused peak sits on the plane mode.
        ps = v['plane_scale']
        scale = ps if ps and abs(np.log(ps) - grid[i]) < 2 * a.inlier_log else candidate
        entry.update(scale=scale, source='plane+cross_view' if scale == ps else 'cross_view_peak',
                     cross_view_argmax=float(np.exp(grid[int(np.argmax(profile))])),
                     cross_view_peak_fraction=float(profile.max()))
    elif v['plane_scale']:
        entry.update(scale=v['plane_scale'], source='plane_only')
    else:
        entry.update(scale=None, source=None)
    report['per_view'][f'{key[0]}/{key[1]}/{key[2]}'] = entry

def ambiguous(entry):
    f = entry['fits'].get(entry['plane_source']) if entry['plane_source'] else None
    return f is None or (a.ambiguity is not None and f['peak_ratio'] > a.ambiguity)


# Per-camera fallback: median over views whose plane fit is unambiguous.
per_camera = {}
for k, v in report['per_view'].items():
    if v['scale'] is not None and not ambiguous(v):
        per_camera.setdefault(k.split('/')[-1], []).append(v['scale'])
report['per_camera'] = {c: {'scale': float(np.median(s)), 'views': len(s)} for c, s in per_camera.items()}
for k, v in report['per_view'].items():
    cam = k.split('/')[-1]
    if ambiguous(v) and cam in report['per_camera']:
        v.update(scale=report['per_camera'][cam]['scale'], source='camera_median_fallback')
report['coverage'] = {c: sum(1 for k, v in report['per_view'].items()
                             if k.endswith('/' + c) and v['scale'] is not None) /
                         max(1, sum(1 for k in report['per_view'] if k.endswith('/' + c)))
                      for c in sorted({k.split('/')[-1] for k in report['per_view']})}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=1))
print(json.dumps({'views': len(report['per_view']), 'coverage': report['coverage'],
                  'per_camera': report['per_camera']}, indent=1))
