"""Fixed500 clean episode gate; infrastructure failures never count as losses."""
import csv
import json
from pathlib import Path

from History.evaluation.statistics import paired


def comparable(row):
    metadata = row['metadata']
    if row['status'] != 'valid' or not row.get('paired_scene_verified'):
        raise ValueError('Clean gate requires complete valid scene-paired episodes')
    result = dict(row)
    for name in ('H', 'flow_steps', 'precision', 'vision_attention', 'norm_sha256'):
        result[name] = metadata[name]
    result['moe_backend'] = metadata.get('moe_backend', 'original')
    result['policy_seed'] = metadata.get('policy_seed', 0)
    return result


def compare(baseline_csv, results):
    baseline = []
    for row in csv.DictReader(Path(baseline_csv).open()):
        if row['setting'] == 'clean':
            baseline.append(comparable(json.loads((Path(row['job_dir']) / 'result.json').read_text())))
    observed = [comparable(row) for row in results]
    if len(baseline) != 500 or len(observed) != 500:
        raise ValueError('Quick clean gate requires50 tasks x10 paired episodes')
    baseline_map = {(row['task'], row['seed']):row for row in baseline}
    observed_map = {(row['task'], row['seed']):row for row in observed}
    if len(baseline_map) != 500 or set(baseline_map) != set(observed_map):
        raise ValueError('Clean gate episode identities differ from10500')
    for identity, row in observed_map.items():
        for field in ('condition', 'k', 'vision_attention', 'norm_sha256'):
            if row[field] != baseline_map[identity][field]:
                raise ValueError(f'Clean gate protocol mismatch {identity}: {field}')
    result = paired(observed, baseline)
    result['rollback_required'] = result['delta_ci'][1] < 0
    result['criterion'] = 'paired95%CI entirely below0; no additional percentage threshold'
    return result
