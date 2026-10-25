"""Validate and summarize saved action-sensitivity measurements on CPU.

This does not create fixtures, choose perturbations, or run a policy. The input
manifest must identify those choices. Arrays are plain .npy files, never pickle.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

CONDITIONS = (
    'payload_all286', 'payload_lang_query88', 'payload_query16',
    'payload_lang72', 'payload_patch198', 'vlm_off(theta=0)', 't5_empty',
    't5_empty_vlm_off', 'depth_zero', 'depth_noise', 'clip_off',
)


CONVEX_CONDITIONS = tuple("vlm_off(gain=0,gates=0)" if c == "vlm_off(theta=0)" else c for c in CONDITIONS)

def require(test, message):
    if not test:
        raise ValueError(message)


def rms(a, b, columns):
    # Convert before subtraction: BF16/FP16 rounding must not alter the metric.
    delta = a[:, columns].astype(np.float64) - b[:, columns].astype(np.float64)
    return float(np.sqrt(np.mean(np.square(delta))))


def load_array(root, record, shape, seed):
    require(record['seed'] == seed, 'Diffusion seed differs within paired comparison')
    relative = Path(record['path'])
    path = (root / relative).resolve()
    require(not relative.is_absolute() and path.is_relative_to(root), 'Unsafe action path')
    require(hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'],
            'Action file hash mismatch: ' + str(relative))
    action = np.load(path, allow_pickle=False)
    require(isinstance(action, np.ndarray) and action.shape == tuple(shape), 'Action shape mismatch')
    require(action.dtype.kind == 'f' and np.isfinite(action).all(), 'Nonfinite/nonfloating action')
    return action


def summarize(manifest, root):
    require(manifest['schema'] == 'action_sensitivity_measurements_v1', 'Unknown schema')
    protocol = manifest['protocol']
    conditions = CONVEX_CONDITIONS if protocol.get('topology') in ('convex_replace_v2', 'segment_residual_v3') else CONDITIONS
    for field in ('fixture_provenance', 'perturbation_definitions', 'denormalization',
                  'jitter_definition', 'mask_handling', 'noise_seed_handling'):
        require(bool(protocol.get(field)), 'Missing protocol: ' + field)
    require(set(protocol['perturbation_definitions']) == set(conditions), 'Incomplete condition definitions')
    require(protocol['units'] == 'rad', 'Radian action columns must be explicit')
    shape, columns = protocol['action_shape'], protocol['action_columns']
    require(len(shape) == 2 and all(type(x) is int and x > 0 for x in shape), 'Invalid action shape')
    require(columns and len(set(columns)) == len(columns) and
            all(type(i) is int and 0 <= i < shape[1] for i in columns), 'Invalid metric columns')
    units = protocol['action_units']
    require(len(units) == shape[1] and all(units[i] == 'rad' for i in columns),
            'Selected action columns include non-radian units')
    if shape[1] == 14:
        require(not {6, 13}.intersection(columns), 'PrismWAM grippers are not radian joints')
    require(protocol['aggregation'] == 'mean_fixture_rms', 'Protocol requires mean fixture RMS')
    require(protocol['trial_seeds'] == [1000000, 1000001], 'Protocol requires the two supplied seeds')
    require(protocol['jitter_method'] == 'two_seed_action_rms', 'Wrong jitter definition')
    require(protocol['count_threshold'] in ('per_fixture_jitter', 'global_mean_jitter'), 'Explicit count threshold required')
    require(protocol['comparison'] in ('exact_replication', 'comparable_not_identical'), 'Missing comparison label')
    if protocol['comparison'] == 'exact_replication':
        require(protocol.get('reference_script_sha256') and protocol.get('reference_fixture_manifest_sha256'),
                'Exact replication requires original script and fixture hashes')
    require(manifest['expert_attempts'] == 0 and manifest['policy_episodes'] == 0,
            'Offline fixture sensitivity must not collect expert or policy episodes')
    require(manifest['infrastructure_errors'] == [] and manifest['policy_errors'] == [],
            'Incomplete/failed run cannot be summarized as a complete 20-fixture table')
    for name in ('checkpoint_weights_sha256', 'frozen_base_manifest_sha256', 'eval_code_commit'):
        length = 40 if name == 'eval_code_commit' else 64
        require(re.fullmatch('[0-9a-f]{%d}' % length, manifest['identity'].get(name, '')),
                'Invalid model identity: ' + name)
    fixtures = manifest['fixtures']
    require(len(fixtures) == 20 and len({f['id'] for f in fixtures}) == 20, 'Exactly 20 unique fixed fixtures required')
    require(len({f['input_sha256'] for f in fixtures}) == 20, 'Duplicate fixture bytes')
    rows = []
    for fixture in fixtures:
        require(re.fullmatch('[0-9a-f]{64}', fixture.get('input_sha256', '')), 'Missing fixture input hash')
        require(set(fixture['conditions']) == set(conditions), 'Missing/extra conditions')
        seeds = protocol['trial_seeds']
        require(len(fixture['baseline']) == 2, 'Exactly two unpatched seed baselines required')
        baseline = [load_array(root, x, shape, seed) for x, seed in zip(fixture['baseline'], seeds)]
        noise = rms(baseline[0], baseline[1], columns)
        require(baseline[0].dtype == baseline[1].dtype, 'Baseline dtypes differ')
        require(fixture.get('payload_seam_bitwise_equal') is True, 'Payload seam was not verified')
        for condition in conditions:
            records = fixture['conditions'][condition]
            require(len(records) == 2, 'Exactly two paired condition outputs required')
            actions = [load_array(root, x, shape, seed) for x, seed in zip(records, seeds)]
            require(all(a.dtype == baseline[0].dtype for a in actions), 'Condition dtypes differ')
            if condition == 'payload_all286':
                require(all(a.tobytes() == b.tobytes() for a, b in zip(actions, baseline)),
                        'Action seam is not bitwise unchanged: ' + fixture['id'])
            paired = [rms(b, a, columns) for b, a in zip(baseline, actions)]
            value = float(np.mean(paired))
            rows.append(dict(fixture_id=fixture['id'], condition=condition, rms_rad=value,
                             paired_seed_rms_rad=paired, jitter_rad=noise,
                             xfixture_jitter=value / noise if noise > 0 else None,
                             zero_jitter=(noise == 0)))
    global_jitter = float(np.mean([r['jitter_rad'] for r in rows if r['condition'] == conditions[0]]))
    for row in rows:
        threshold = row['jitter_rad'] if protocol['count_threshold'] == 'per_fixture_jitter' else global_jitter
        row['threshold_rad'] = threshold
        row['xglobal_jitter'] = row['rms_rad'] / global_jitter if global_jitter > 0 else None
        row['at_least_1x'] = row['rms_rad'] >= threshold if threshold > 0 else None
    table = []
    for condition in conditions:
        chosen = [r for r in rows if r['condition'] == condition]
        aggregate = lambda key: float(np.mean([r[key] for r in chosen]))
        value, noise = aggregate('rms_rad'), aggregate('jitter_rad')
        table.append(dict(condition=condition, rms_rad=value, jitter_rad=noise,
                          xjitter_ratio_of_aggregates=value / noise if noise > 0 else None,
                          at_least_1x_count=sum(r['at_least_1x'] is True for r in chosen),
                          defined_jitter_fixtures=sum(r['at_least_1x'] is not None for r in chosen),
                          fixture_count=20))
    return dict(schema='action_sensitivity_summary_v1', identity=manifest['identity'],
                protocol=protocol, per_fixture=rows, summary=table,
                caveat='Sensitivity is not task success or evidence that dependence is beneficial. Zero-jitter ratios are undefined, not silently floored.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.manifest.read_text()), args.manifest.resolve().parent)
    # Never overwrite a prior result, including failed attempts.
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
