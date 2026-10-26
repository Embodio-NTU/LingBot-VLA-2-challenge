#!/usr/bin/env python3
"""Verify all 1,000 fusion outcomes against the unchanged official JSON schema."""
import collections
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent.parent


def main():
    assert (BUNDLE/'01_评测结果/results.json').read_bytes() == (BUNDLE/'01_评测结果/prism_fusion/results.json').read_bytes()
    result = json.loads((BUNDLE/'01_评测结果/prism_fusion/results.json').read_text())
    template = json.loads((HERE.parent/'evaluation16250/official_results_template.json').read_text())
    summary = json.loads((HERE/'summary.json').read_text())
    provenance = json.loads((HERE/'provenance.json').read_text())
    assert set(result) == set(template) == {'schema_version', 'team_id', 'results'}
    assert result['schema_version'] == 1 and result['team_id'] == '1385359'
    assert set(result['results']) == {'clean', 'randomized'}
    expected_tasks = {l.split()[1] for l in (BUNDLE/'02_代码材料/src/Training/data/train_clean.txt').read_text().splitlines() if l.strip()}
    with (HERE/'episodes.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1000 and len(expected_tasks) == 50
    by = collections.defaultdict(list)
    seen = set()
    for row in rows:
        key = row['task'], row['setting'], int(row['seed'])
        assert key not in seen and key[2] >= 0
        seen.add(key)
        assert row['checkpoint'] == 'fusion_port_v3_step500'
        assert int(row['success']) in (0, 1)
        by[key[:2]].append(row)
    assert set(by) == {(t,s) for t in expected_tasks for s in ('clean','randomized')}
    for setting, tasks in result['results'].items():
        assert set(tasks) == set(template['results'][setting]) == expected_tasks
        for task, cell in tasks.items():
            assert set(cell) == {'attempts', 'successes'}
            assert all(type(v) is int for v in cell.values())
            assert cell['attempts'] == len(by[task,setting]) == 10
            assert cell['successes'] == sum(int(r['success']) for r in by[task,setting])
    for setting, successes in [('clean',462), ('randomized',346), ('overall',808)]:
        selected = [r for r in rows if setting=='overall' or r['setting']==setting]
        assert sum(int(r['success']) for r in selected) == successes
        assert summary['summary'][setting] == dict(episodes=len(selected), successes=successes, success_rate=successes/len(selected))
    assert summary['official_100_episode_budget_complete'] is False
    assert provenance['training_stages'] == dict(v2_updates=405,v3_updates=500,cumulative_updates=905)
    for rel, expected in json.loads((HERE/'checksums.json').read_text()).items():
        assert hashlib.sha256((BUNDLE/rel).read_bytes()).hexdigest() == expected, rel
    print('PASS: 100 cells x 10 unique accepted seeds; clean462/500 + randomized346/500 =808/1000; V2 405 + V3 500 =905.')


if __name__ == '__main__':
    main()
