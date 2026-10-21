"""Summarize paired training and export immutable TensorBoard comparison runs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from History.quick_report import clustered_mean


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)


def write_csv(path, rows):
    fields = sorted({field for row in rows for field in row})
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample_key(row):
    return row['task'], row['episode'], row['frame']


def paired_loss(first, second):
    first_map = {sample_key(row): row for row in first}
    second_map = {sample_key(row): row for row in second}
    if len(first_map) != len(first) or set(first_map) != set(second_map) or len(second_map) != len(second):
        raise ValueError('Fixed samples differ or contain duplicates')
    identities = sorted(first_map)
    for identity in identities:
        for field in ('input_sha256', 'manifest_sha256', 'noise_sha256', 'time_sha256'):
            if first_map[identity][field] != second_map[identity][field]:
                raise ValueError('Fixed inputs or noise/time differ: ' + field)
    differences = {identity: first_map[identity]['action_loss'] - second_map[identity]['action_loss']
                   for identity in identities}
    result = clustered_mean(list(differences.values()), [identity[:2] for identity in identities])
    result['first_mean'] = statistics.fmean(row['action_loss'] for row in first)
    result['second_mean'] = statistics.fmean(row['action_loss'] for row in second)
    result['relative_percent'] = 100 * (result['first_mean'] / result['second_mean'] - 1)
    result['exactly_equal_samples'] = sum(value == 0 for value in differences.values())
    return result, differences


def analyze(snapshot):
    records = {arm: {row['step']: row for row in rows} for arm, rows in snapshot['training'].items()}
    if any(sorted(rows) != list(range(8001, 9001)) for rows in records.values()):
        raise ValueError('Need all 1000 effective training updates per arm')
    if any(not math.isfinite(value) for rows in records.values() for row in rows.values()
           for value in row.values() if isinstance(value, (int, float))):
        raise ValueError('Nonfinite training metrics')
    if [row['step'] for row in snapshot['history']] != list(range(8001, 9001)):
        raise ValueError('Incomplete history diagnostics')
    if any(row['ranks'] != 8 for row in snapshot['history']):
        raise ValueError('Missing history rank')
    report = dict(snapshot_utc=snapshot['time_utc'], training_windows=[], blocks=[], probes={},
                  history_conditions={}, condition_growth={}, task_probes={}, residuals={})
    windows = [(8001, 8100), (8001, 9000), (8501, 9000), (8901, 9000)]
    blocks = [(stop - 99, stop) for stop in range(8100, 9001, 100)]
    for destination, spans in (('training_windows', windows), ('blocks', blocks)):
        for first, last in spans:
            row = dict(first=first, last=last, count=last - first + 1, metrics={})
            for field in ('loss', 'vla_loss', 'depth_loss', 'future_depth_loss', 'future_video_loss', 'grad_norm'):
                means = {arm: statistics.fmean(values[step][field] for step in range(first, last + 1))
                         for arm, values in records.items()}
                row['metrics'][field] = dict(**means, ratio=means['history'] / means['control'],
                    relative_percent=100 * (means['history'] / means['control'] - 1))
            report[destination].append(row)

    def select(arm, step, cohort, condition='normal', task=None):
        return [row for row in snapshot['probes'] if row['arm'] == arm and row['step'] == step
                and row['cohort'] == cohort and row['condition'] == condition
                and (task is None or row['task'] == task)]

    for step in (8500, 9000):
        report['probes'][str(step)] = {}
        for cohort, expected in (('uniform', 128), ('ambiguous', 96)):
            history, control = [select(arm, step, cohort) for arm in ('history', 'control')]
            if len(history) != expected or len(control) != expected:
                raise ValueError('Incomplete fixed cohort')
            comparison, _ = paired_loss(history, control)
            comparison['versus_original8k'] = {
                arm: paired_loss(select(arm, step, cohort), select('baseline', 8000, cohort))[0]
                for arm in ('history', 'control')}
            report['probes'][str(step)][cohort] = comparison
        report['history_conditions'][str(step)] = {}
        for condition in ('off', 'other_episode', 'oscillation'):
            result, _ = paired_loss(select('history', step, 'ambiguous', condition),
                                    select('history', step, 'ambiguous'))
            report['history_conditions'][str(step)][condition] = result
        report['task_probes'][str(step)] = {}
        tasks = sorted({row['task'] for row in select('history', step, 'ambiguous')})
        for task in tasks:
            report['task_probes'][str(step)][task] = paired_loss(
                select('history', step, 'ambiguous', task=task),
                select('control', step, 'ambiguous', task=task))[0]
    for condition in ('off', 'other_episode', 'oscillation'):
        differences = {}
        for step in (8500, 9000):
            _, differences[step] = paired_loss(select('history', step, 'ambiguous', condition),
                                               select('history', step, 'ambiguous'))
        identities = sorted(differences[8500])
        report['condition_growth'][condition] = clustered_mean(
            [differences[9000][identity] - differences[8500][identity] for identity in identities],
            [identity[:2] for identity in identities])
    report['fixed_probe_positive_signal'] = all(
        report['history_conditions']['9000'][condition]['ci'][0] > 0
        and report['condition_growth'][condition]['mean'] > 0 for condition in ('off', 'other_episode'))
    for step in (8050, 8300, 8500, 9000):
        row = snapshot['history'][step - 8001]
        report['residuals'][str(step)] = {key: value for key, value in row.items()
            if 'residual_' in key or 'bf16_' in key or key.endswith('_gate')}
    final_rows = snapshot['history'][-100:]
    report['residuals']['last100'] = {key: statistics.fmean(row[key] for row in final_rows)
        for key in report['residuals']['9000']}
    report['interpretation'] = ('Training windows are descriptive, not independent statistical replicates. '
        'Fixed samples come from clean training episodes, not a held-out validation set. '
        'Probe CIs resample paired episodes, using 1000 draws and seed 20261017. '
        'Task comparisons are exploratory and not corrected for multiple comparisons. '
        'Loss does not measure policy success or clean-to-randomized generalization.')
    return report, records


def plots(output, snapshot, records, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    steps = np.arange(8001, 9001)
    for arm, rows in records.items():
        for axis, field, title in ((axes[0, 0], 'loss', 'Total loss'), (axes[0, 1], 'vla_loss', 'Action loss')):
            values = np.array([rows[step][field] for step in steps])
            axis.plot(steps[99:], np.convolve(values, np.ones(100) / 100, mode='valid'), label=arm)
            axis.set_title(title + ' (100-step trailing mean)')
    for axis, field in ((axes[1, 0], 'loss'), (axes[1, 1], 'vla_loss')):
        axis.plot([row['last'] for row in report['blocks']],
                  [row['metrics'][field]['ratio'] for row in report['blocks']], marker='o')
        axis.axhline(1, color='black', linestyle='--', alpha=.5)
        axis.set_title(field + ': history/control, disjoint 100-step blocks')
    for axis in axes.flat:
        axis.set_xlabel('Global step')
        axis.grid(alpha=.2)
    axes[0, 0].legend()
    axes[0, 1].legend()
    figure.savefig(output / 'loss_curves.png', dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    for column, injection in enumerate(('state', 'action')):
        for suffix, label in (('residual_ratio_mean', 'all samples'),
                              ('residual_ratio_active_mean', 'active samples'),
                              ('residual_centered_ratio_active_mean', 'active centered')):
            axes[0, column].plot(steps, [100 * row[f'history/{injection}_{suffix}']
                for row in snapshot['history']], label=label)
        axes[0, column].axhline(.5, color='black', linestyle='--', alpha=.5)
        axes[0, column].set_yscale('log')
        axes[0, column].set_title(injection + ' residual / token norm (%)')
        axes[0, column].legend()
        axes[1, column].plot(steps, [row[injection + '_gate'] for row in snapshot['history']])
        axes[1, column].set_title(injection + ' gate')
        axes[2, column].plot(steps, [100 * row[f'history/{injection}_bf16_unchanged_active_fraction']
            for row in snapshot['history']])
        axes[2, column].set_title(injection + ' unchanged BF16 elements, active (%)')
    for axis in axes.flat:
        axis.set_xlabel('Global step')
        axis.grid(alpha=.2)
    figure.savefig(output / 'residual_curves.png', dpi=160)
    plt.close(figure)


def tensorboard(logdir, snapshot, report, records):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    logdir.mkdir(parents=True, exist_ok=False)
    run_names = dict(history='history_B6', control='control_B7', ratio='history_over_control',
                     reference='reference_1.0', baseline='baseline8k_fixed')
    writers = {arm: EventFileWriter(str(logdir / name)) for arm, name in run_names.items()}
    timestamp = time.time()

    def write(arm, step, values):
        writers[arm].add_event(Event(wall_time=timestamp, step=step, summary=Summary(value=[
            Summary.Value(tag=key, simple_value=float(value)) for key, value in values.items()])))

    for step in range(8001, 9001):
        ratios = {}
        for arm, rows in records.items():
            current = rows[step]
            values = {'01_loss/total_raw': current['loss'], '02_action_loss/raw': current['vla_loss'],
                      '06_optimizer/base_lr': current['lr'], '06_optimizer/gradient_norm': current['grad_norm']}
            if step >= 8100:
                for field, tag in (('loss', '01_loss/total_mean100'), ('vla_loss', '02_action_loss/mean100')):
                    values[tag] = statistics.fmean(rows[index][field] for index in range(step - 99, step + 1))
            for field in ('depth_loss', 'future_depth_loss', 'future_video_loss'):
                values['09_auxiliary/' + field] = current[field]
            write(arm, step, values)
        for field, tag in (('loss', 'total'), ('vla_loss', 'action')):
            ratios[f'00_loss_ratio/{tag}_raw'] = records['history'][step][field] / records['control'][step][field]
            if step >= 8100:
                ratios[f'00_loss_ratio/{tag}_rolling100'] = (
                    sum(records['history'][index][field] for index in range(step - 99, step + 1)) /
                    sum(records['control'][index][field] for index in range(step - 99, step + 1)))
                if step % 100 == 0:
                    ratios[f'00_loss_ratio/{tag}_blocks100'] = ratios[f'00_loss_ratio/{tag}_rolling100']
        write('ratio', step, ratios)
        write('reference', step, {tag: 1. for tag in ratios})
    for row in snapshot['history']:
        values = {}
        for injection, section in (('state', '03_state_residual'), ('action', '04_action_residual')):
            for suffix, tag in (('residual_ratio_mean', 'ratio_all'), ('residual_ratio_active_mean', 'ratio_active'),
                ('residual_centered_ratio_active_mean', 'centered_ratio_active'),
                ('bf16_unchanged_active_fraction', 'bf16_unchanged_active')):
                values[section + '/' + tag] = row[f'history/{injection}_{suffix}']
            values['05_gates/' + injection] = row[injection + '_gate']
        values['07_history/active_fraction'] = row['history/active_fraction']
        values['07_history/min_gradient_norm'] = row['min_gradient_norm']
        write('history', row['step'], values)
    for arm, step in sorted({(row['arm'], row['step']) for row in snapshot['probes']}):
        values = {}
        selected = [row for row in snapshot['probes'] if row['arm'] == arm and row['step'] == step]
        for cohort, condition in sorted({(row['cohort'], row['condition']) for row in selected}):
            values[f'08_fixed_probes/{cohort}_{condition}'] = statistics.fmean(
                row['action_loss'] for row in selected if row['cohort'] == cohort and row['condition'] == condition)
        write(arm, step, values)
    for step, conditions in report['history_conditions'].items():
        values = {}
        for condition, result in conditions.items():
            for name, value in (('mean', result['mean']), ('ci_lower', result['ci'][0]), ('ci_upper', result['ci'][1])):
                values[f'10_probe_difference/{condition}_minus_normal_{name}'] = value
        write('history', int(step), values)
    for writer in writers.values():
        writer.close()
    for arm in ('history', 'control'):
        events = EventAccumulator(str(logdir / run_names[arm]), size_guidance={'scalars': 0}).Reload()
        observed = events.Scalars('02_action_loss/raw')
        assert [row.step for row in observed] == list(range(8001, 9001))
        assert all(math.isclose(row.value, records[arm][row.step]['vla_loss'], rel_tol=1e-6) for row in observed)
    events = EventAccumulator(str(logdir / run_names['history']), size_guidance={'scalars': 0}).Reload()
    assert len(events.Scalars('03_state_residual/ratio_active')) == 1000
    assert len(events.Scalars('04_action_residual/ratio_active')) == 1000
    assert [row.step for row in events.Scalars('08_fixed_probes/ambiguous_normal')] == [8500, 9000]
    return dict(logdir=str(logdir), runs=run_names, scalar_readback_verified=True,
                residual_units='dimensionless ratio, not percent', wall_time='export time; use Step on X axis')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tensorboard-logdir', required=True)
    args = parser.parse_args()
    source = Path(args.snapshot)
    snapshot = json.loads(source.read_text())
    report, records = analyze(snapshot)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    for arm, rows in snapshot['training'].items():
        write_csv(output / f'{arm}_metrics.csv', rows)
    write_csv(output / 'probe_samples.csv', snapshot['probes'])
    write_csv(output / 'history_branch_metrics.csv', [{key: value for key, value in row.items()
        if isinstance(value, (int, float))} for row in snapshot['history']])
    plots(output, snapshot, records, report)
    report['tensorboard'] = tensorboard(Path(args.tensorboard_logdir), snapshot, report, records)
    write_json(output / 'summary.json', report)
    write_json(output / 'sources.json', dict(snapshot_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        remote_sources=snapshot['sources'], states=snapshot['states'], probe_index=snapshot['probe_index']))
    print(json.dumps(dict(output=str(output), tensorboard=report['tensorboard'],
                         fixed_probe_positive_signal=report['fixed_probe_positive_signal'])))


if __name__ == '__main__':
    main()
