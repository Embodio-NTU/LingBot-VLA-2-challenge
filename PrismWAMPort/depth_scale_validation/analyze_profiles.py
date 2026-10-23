"""Where do plane / cross-view profiles peak relative to the GT oracle? (analysis only)"""
import json, sys
import numpy as np
cal = json.load(open(sys.argv[1]))
score = json.load(open(sys.argv[2]))
pattern = sys.argv[3] if len(sys.argv) > 3 else ''


def peaks(y, x, k=3):
    y = np.asarray(y)
    idx = [i for i in range(1, len(y) - 1) if y[i] >= y[i - 1] and y[i] > y[i + 1] and y[i] > 0.05 * y.max()]
    idx = sorted(idx, key=lambda i: -y[i])[:k]
    return ' '.join(f'{np.exp(x[i]):.3f}({y[i] / y.max():.2f})' for i in idx)


hits = {'plane': 0, 'xview': 0, 'n': 0}
for r in score['views']:
    key = f"{r['episode']}/{r['frame']}/{r['camera']}"
    if pattern not in key:
        continue
    v = cal['per_view'][key]
    pr = v.get('profiles')
    if not pr:
        continue
    x = np.array(pr['log_scale'])
    oracle = r['raw']['oracle_scale']
    pl, xv = np.array(pr['plane']), np.array(pr['cross_view'])
    hits['n'] += 1
    if pl.max() > 0 and abs(x[np.argmax(pl)] - np.log(oracle)) < 0.1:
        hits['plane'] += 1
    if xv.max() > 0 and abs(x[np.argmax(xv)] - np.log(oracle)) < 0.1:
        hits['xview'] += 1
    if len(sys.argv) > 4:
        print(f"{key} oracle={oracle:.3f} ceil_absrel={r['raw']['abs_rel_median_oracle_scale']:.3f} "
              f"| plane: {peaks(pl, x)} | xview: {peaks(xv, x)}")
print('argmax within 10% of oracle:', hits)
