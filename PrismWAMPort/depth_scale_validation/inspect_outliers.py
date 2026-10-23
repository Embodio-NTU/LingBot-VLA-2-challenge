"""Join per-view calibrator diagnostics with scorer oracle ratios (analysis only)."""
import json, sys
import numpy as np
cal = json.load(open(sys.argv[1]))
score = json.load(open(sys.argv[2]))
rows = []
for r in score['views']:
    key = f"{r['episode']}/{r['frame']}/{r['camera']}"
    v = cal['per_view'][key]
    ratio = r['oracle_vs_calibrated_scale']['ratio']
    ps = v.get('plane_source', v['source'])
    f = v['fits'].get(ps) or {}
    rows.append((abs(np.log(ratio)), key, ratio, v['source'], f.get('support'), f.get('peak_ratio'),
                 v.get('plane_scale'), v.get('cross_view_argmax'), v.get('references'),
                 r['raw']['oracle_scale'],
                 r['calibrated']['saturated_high_fraction'], r['calibrated']['abs_rel_median']))
rows.sort(reverse=True)
print('key ratio src support peak2 plane_scale xview_argmax refs oracle sat absrel')
for x in rows[:int(sys.argv[3]) if len(sys.argv) > 3 else 30]:
    print(x[1], ' '.join('-' if y is None else (f'{y:.3f}' if isinstance(y, float) else str(y)) for y in x[2:]))
err = np.array([x[0] for x in rows])
print('views', len(rows), '|log ratio| > 0.1:', int((err > 0.1).sum()), '> 0.2:', int((err > 0.2).sum()))
