"""Preregistered task-balanced paired statistics; no seed replacement."""
from collections import defaultdict
import math

import numpy as np

BOOTSTRAP = 1000
RNG_SEED = 20261017
KEY = ('checkpoint', 'task', 'setting', 'seed')


def identity(row):
    return tuple(row[k] for k in KEY)


def indexed(rows):
    out = {}
    for row in rows:
        key = identity(row)
        if key in out:
            raise ValueError(f'Duplicate paired episode: {key}')
        if row['status'] not in ('valid', 'invalid_env', 'runtime_error'):
            raise ValueError('Unknown episode status')
        if row['success'] not in (0, 1):
            raise ValueError('Success must remain binary')
        out[key] = row
    return out


def exact_mcnemar(gained, lost):
    """Two-sided binomial discordance test, including the no-discordance case."""
    n = gained + lost
    if n == 0:
        return 1.
    lower = min(gained, lost)
    # Sum exact integers before converting; safe even for many discordant pairs.
    return min(1., 2 * (sum(math.comb(n, i) for i in range(lower + 1)) / 2**n))


def balanced_ci(values):
    """Cells are task -> seed -> checkpoint replicates; sample seeds jointly.

    Preserve a scene's cross-checkpoint correlation. Individual checkpoint
    reports are just the one-replicate case. All inputs must share a setting.
    """
    if not values:
        return dict(estimate=None, ci95=None, tasks=0, scene_clusters=0)
    arrays = [np.asarray([np.mean(v) for _, v in sorted(seeds.items())], dtype=float)
              for _, seeds in sorted(values.items())]
    point = float(np.mean([v.mean() for v in arrays]))
    rng = np.random.default_rng(RNG_SEED)
    draws = np.zeros(BOOTSTRAP)
    for v in arrays:
        draws += v[rng.integers(0, len(v), size=(BOOTSTRAP, len(v)))].mean(axis=1) / len(arrays)
    return dict(estimate=point, ci95=np.quantile(draws, [.025,.975]).tolist(),
                tasks=len(arrays), scene_clusters=sum(len(v) for v in arrays))


def success_summary(rows):
    table = indexed(rows)
    if len({r['setting'] for r in table.values()}) > 1:
        raise ValueError('Report clean and randomized separately')
    cells = defaultdict(lambda: defaultdict(list))
    counts = dict(valid=0, invalid_env=0, runtime_error=0)
    for row in table.values():
        counts[row['status']] += 1
        if row['status'] == 'valid':
            cells[row['task']][row['seed']].append(row['success'])
    return dict(**balanced_ci(cells), counts=counts, attempts=len(table),
                successes=sum(r['success'] for r in table.values() if r['status']=='valid'))


def paired_summary(candidate, reference, metric='success'):
    a, b = indexed(candidate), indexed(reference)
    if len({r['setting'] for r in [*a.values(), *b.values()]}) > 1:
        raise ValueError('Pair within a setting')
    cells = defaultdict(lambda: defaultdict(list))
    gained = lost = pairs = 0
    excluded = []
    for key in sorted(a.keys() | b.keys()):
        x, y = a.get(key), b.get(key)
        if x is None or y is None or x['status'] != 'valid' or y['status'] != 'valid':
            excluded.append(dict(key=key, candidate=None if x is None else x['status'],
                                 reference=None if y is None else y['status']))
            continue
        if x['case_sha256'] != y['case_sha256']:
            raise ValueError(f'Paired scene/instruction hash mismatch: {key}')
        u, v = x.get(metric), y.get(metric)
        if u is None or v is None:
            excluded.append(dict(key=key, reason=f'Missing {metric}'))
            continue
        cells[x['task']][x['seed']].append(float(u)-float(v))
        pairs += 1
        if metric == 'success':
            gained += u == 1 and v == 0
            lost += u == 0 and v == 1
    out = dict(**balanced_ci(cells), pairs=pairs, excluded=excluded,
               excluded_pairs=len(excluded), metric=metric)
    if metric == 'success':
        out.update(gained=int(gained), lost=int(lost),
                   mcnemar_p=exact_mcnemar(gained, lost) if pairs else None)
        # Aggregate exact McNemar treats ckpt episodes as independent. Do not
        # claim that assumption when the same scene spans checkpoints.
        if len({r['checkpoint'] for r in a.values()}) > 1:
            out.update(mcnemar_p=None, mcnemar_note='Report exact test per checkpoint; pooled scenes correlated')
    return out


def clean_gate(summary):
    return (summary['estimate'] is not None and summary['ci95'] is not None
            and summary['estimate'] >= -.05-1e-12 and summary['ci95'][1] >= 0.)
