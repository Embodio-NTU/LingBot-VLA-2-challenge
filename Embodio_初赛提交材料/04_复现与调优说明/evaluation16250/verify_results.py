#!/usr/bin/env python3
"""Verify the official-template JSON against all 10,000 archived episode rows."""
import collections
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent.parent

def main():
    result = json.loads((BUNDLE / '01_评测结果/lingbot_d16250/results.json').read_text())
    template = json.loads((HERE / 'official_results_template.json').read_text())
    summary = json.loads((HERE / 'summary.json').read_text())
    provenance = json.loads((HERE / 'provenance.json').read_text())
    checksums = json.loads((HERE / 'checksums.json').read_text())
    for rel, expected in checksums.items():
        assert hashlib.sha256((BUNDLE / rel).read_bytes()).hexdigest() == expected, rel
    assert set(result) == set(template) == {'schema_version', 'team_id', 'results'}
    assert result['schema_version'] == template['schema_version'] == 1
    assert result['team_id'] == summary['team_id'] == '1385359'
    assert set(result['results']) == set(template['results']) == {'clean', 'randomized'}
    with (HERE / 'episodes.csv').open() as f:
        episodes = list(csv.DictReader(f))
    assert len(episodes) == 10000
    by = collections.defaultdict(list)
    seen = set()
    for r in episodes:
        key = r['task'], r['setting'], int(r['seed'])
        assert key not in seen, key
        seen.add(key)
        assert r['checkpoint'] == 'depth_d_16250' and r['status'] == 'valid'
        assert int(r['success']) in (0, 1)
        assert len(r['source_record_sha256']) == 64
        m = provenance['metadata'][r['metadata_id']]
        assert m['model'] == r['checkpoint']
        assert (m['H'], m['flow_steps'], m['precision'], m['vision_attention']) == (50, 10, 'bf16', 'flash_attention_2')
        assert m['default_condition'] == 'combined' and m['history_kind'] is None
        by[key[:2]].append(r)
    ledger_jobs = {j['job_id']: j for j in provenance['ledger_jobs']}
    assert len(ledger_jobs) == 100
    for r in episodes:
        job = ledger_jobs[r['source_job']]
        assert (r['task'], r['setting']) == (job['task'], job['setting'])
        assert int(r['success']) == job['accepted_outcomes'][r['seed']]
        record = dict(job_id=r['source_job'], task=r['task'], setting=r['setting'], seed=int(r['seed']), success=int(r['success']))
        assert hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == r['source_record_sha256']
    expected_tasks = {line.split()[1] for line in (BUNDLE / '02_代码材料/src/Training/data/train_clean.txt').read_text().splitlines()}
    assert len(expected_tasks) == 50
    assert set(by) == {(t, s) for t in expected_tasks for s in result['results']}
    for setting, tasks in result['results'].items():
        assert set(tasks) == set(template['results'][setting]) == expected_tasks
        for task, cell in tasks.items():
            rows = by[task, setting]
            assert set(cell) == set(template['results'][setting][task]) == {'attempts', 'successes'}
            assert all(type(v) is int for v in cell.values())
            assert cell['attempts'] == len(rows) == 100
            assert cell['successes'] == sum(int(r['success']) for r in rows)
            assert {r['phase'] for r in rows} == {'official'}
    for name in ('clean', 'randomized', 'overall'):
        rows = [r for r in episodes if name == 'overall' or r['setting'] == name]
        successes = sum(int(r['success']) for r in rows)
        assert summary['summary'][name] == dict(episodes=len(rows), successes=successes, success_rate=successes / len(rows))
    with (HERE / 'tasks.csv').open() as f:
        tasks = list(csv.DictReader(f))
    assert len(tasks) == 100
    for r in tasks:
        cell = result['results'][r['setting']][r['task']]
        assert int(r['episodes']) == cell['attempts'] and int(r['successes']) == cell['successes']
    for proofs in provenance['export_proofs'].values():
        p = proofs['VERIFIED.json']
        assert p['step'] == 16250 and p['export_tensor_exact_match'] and p['tensors'] == 1708
        assert [s['sha256'] for s in p['shards']] == provenance['weight_shards']
    attempts = json.loads((HERE / 'attempt_audit.json').read_text())['attempts']
    assert dict(collections.Counter(a['status'] for a in attempts)) == summary['audit']['attempt_status_counts']
    submitted = json.loads((BUNDLE / '03_模型权重/checkpoint/VERIFIED.json').read_text())
    assert submitted == provenance['export_proofs']['worker-01']['VERIFIED.json']
    assert hashlib.sha256((HERE / 'official_results_template.json').read_bytes()).hexdigest() == provenance['official_template']['json_sha256']
    print('PASS: official template, team_id=1385359, 100 cells x 100 unique seeds; 6788/10000; checksums and export receipts agree.')

if __name__ == '__main__':
    main()
