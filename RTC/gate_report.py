"""Episode-clustered, task/setting-balanced frozen real-pair acceptance report."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def summarize(fixture_path, shards, output):
    import hashlib
    digest = hashlib.sha256(Path(fixture_path).read_bytes()).hexdigest()
    fixture = json.loads(Path(fixture_path).read_text())
    pairs, steps, shard_numbers, betas = [], [], [], []
    for directory in map(Path, shards):
        complete = json.loads((directory/'complete.json').read_text())
        if complete['fixture_sha256'] != digest:
            raise ValueError('Shard fixture mismatch')
        if complete['shards'] != len(shards):
            raise ValueError('Shard count mismatch')
        shard_numbers.append(complete['shard'])
        betas.append(complete['beta'])
        pairs.extend(json.loads(line) for line in (directory/'pairs.jsonl').read_text().splitlines())
        own_pairs = [json.loads(line) for line in (directory/'pairs.jsonl').read_text().splitlines()]
        if complete['pairs'] != len(own_pairs) or any(
                p['pair_index'] % len(shards) != complete['shard'] for p in own_pairs):
            raise ValueError('Shard pair assignment mismatch')
        steps.extend(json.loads(line) for line in (directory/'steps.jsonl').read_text().splitlines())
    if sorted(shard_numbers) != list(range(len(shards))):
        raise ValueError('Incomplete or duplicate shards')
    if sorted(p['pair_index'] for p in pairs) != list(range(len(fixture['pairs']))):
        raise ValueError('Incomplete or duplicate pairs')
    if not pairs or len(set(betas + [p['beta'] for p in pairs])) != 1:
        raise ValueError('Empty or mixed-beta gate')
    coverage = defaultdict(int)
    for record in steps:
        key = (record['pair_index'], record['kind'])
        coverage[key] += 1
        if [s['step'] for s in record['steps']] != list(range(10)):
            raise ValueError('Incomplete or duplicate denoising steps')
        if any(not np.isfinite(s['ratio']) for s in record['steps']):
            raise ValueError('Nonfinite guidance ratio')
    expected_coverage = {(i, kind) for i in range(len(fixture['pairs']))
                         for kind in ('original', 'grad_zero', 'rtc')}
    if set(coverage) != expected_coverage or any(n != 1 for n in coverage.values()):
        raise ValueError('Incomplete or duplicate pair diagnostics')
    episodes = defaultdict(list)
    for row in pairs:
        expected = fixture['pairs'][row['pair_index']]
        if any(row[k] != expected[k] for k in ('episode_id', 'task', 'setting', 'seed', 'executed')):
            raise ValueError('Pair identity mismatch')
        episodes[(row['task'], row['setting'], row['episode_id'])].append(row)
    cells = defaultdict(list)
    for (task, setting, eid), values in sorted(episodes.items()):
        means = {kind:{metric:float(np.mean([p['metrics'][kind][metric] for p in values]))
                       for metric in values[0]['metrics'][kind]} for kind in values[0]['metrics']}
        cells[(task, setting)].append(means)
    report = dict(fixture_sha256=digest, beta=pairs[0]['beta'], pairs=len(pairs),
        episodes=len(episodes), cells=len(cells), bootstrap=1000, rng=20261017,
        aggregation='Pair mean within episode; equal episode weight within cell; equal task-setting weight',
        comparisons={}, numerical={}, per_cell={})
    rng = np.random.default_rng(20261017)
    draws = [{key:rng.integers(0, len(values), len(values)) for key, values in cells.items()}
             for _ in range(1000)]
    for baseline in ('original', 'grad_zero'):
        comparison = {}
        for metric in ('weighted_mse', 'unweighted_mse', 'boundary_rmse', 'arm_mse', 'gripper_mse',
                       'physical_arm_boundary_rmse', 'physical_gripper_boundary_rmse'):
            def avg(kind, draw=None):
                return float(np.mean([np.mean([values[i][kind][metric] for i in
                    (draw[key] if draw is not None else range(len(values)))])
                    for key, values in cells.items()]))
            base, rtc = avg(baseline), avg('rtc')
            delta = [avg('rtc', d)-avg(baseline, d) for d in draws]
            reduction = [(1-avg('rtc', d)/avg(baseline, d)) if avg(baseline, d)>0 else None for d in draws]
            comparison[metric] = dict(baseline=base, rtc=rtc, delta=rtc-base,
                delta_ci95=np.quantile(delta, [.025,.975]).tolist(),
                reduction=1-rtc/base if base>0 else None,
                reduction_ci95=np.quantile([r for r in reduction if r is not None], [.025,.975]).tolist()
                    if any(r is not None for r in reduction) else None)
        report['comparisons'][baseline] = comparison
    for key, values in cells.items():
        report['per_cell']['/'.join(key)] = {kind:{metric:float(np.mean([v[kind][metric] for v in values]))
            for metric in values[0][kind]} for kind in values[0]}
    numeric = defaultdict(list)
    nonfinite = 0
    for record in steps:
        for step in record['steps']:
            nonfinite += sum(n for counts in step['finite'].values() for n in counts.values())
            numeric[(record['kind'], str(step['step']))].append(step['ratio'])
            numeric[(record['kind'], 'all')].append(step['ratio'])
    for (kind, step), values in numeric.items():
        report['numerical'].setdefault(kind, {})[step] = dict(n=len(values),
            median=float(np.median(values)), p95=float(np.quantile(values,.95)), max=max(values))
    report['nonfinite_count'] = nonfinite
    same = report['comparisons']['grad_zero']
    metrics = [same[m] for m in ('weighted_mse','boundary_rmse')]
    if nonfinite:
        decision = 'STOP_NONFINITE'
    elif all(m['reduction'] is not None and m['reduction'] >= .5 and m['delta_ci95'][1] < 0 for m in metrics):
        decision = 'PASS_DIRECT'
    elif all(m['reduction'] is not None and m['reduction'] >= .2 for m in metrics):
        decision = 'GRAY_COMPARE_BETA5_10'
    else:
        decision = 'FAIL_INSPECT_MAX_TWO_ROUNDS'
    report['decision'] = decision
    report['decision_basis'] = 'RTC vs same-kernel grad_zero: weighted overlap MSE and boundary RMSE; original comparison also retained'
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    lines = [f'# Real consecutive-pair gate: beta={report["beta"]}', '',
        f'{len(episodes)} episodes, {len(pairs)} frozen pairs. Decision: **{decision}**.', '',
        '| Reference | Metric | Reference | RTC | Reduction | Paired difference 95% CI |',
        '| --- | --- | ---: | ---: | ---: | --- |']
    for baseline, comparison in report['comparisons'].items():
        for metric, m in comparison.items():
            reduction = f'{100*m["reduction"]:.2f}%' if m['reduction'] is not None else 'NA'
            lines.append(f'| {baseline} | {metric} | {m["baseline"]:.6g} | {m["rtc"]:.6g} | {reduction} | {m["delta_ci95"]} |')
    lines.extend(['', f'NaN/Inf count: {nonfinite}. Bootstrap: 1000, RNG 20261017; pair averages within episode, episode clusters within task-setting. No closed-loop success conclusion follows from this gate.'])
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(decision=decision, comparisons=report['comparisons'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fixtures', required=True)
    p.add_argument('--shards', required=True, nargs='+')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    summarize(a.fixtures, a.shards, a.output)
