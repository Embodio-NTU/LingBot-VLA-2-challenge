"""Derive auditable three-tier probabilities from the completed paired evaluation."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def build(episodes_path, old_manifest_path, clean_list_path):
    rows = list(csv.DictReader(Path(episodes_path).open()))
    old_manifest = json.loads(Path(old_manifest_path).read_text())
    old_labels = {task['task']: task['tier'] for task in old_manifest['tasks']}
    tasks = [row.split()[1] for row in Path(clean_list_path).read_text().splitlines()]
    if len(tasks) != 50 or len(set(tasks)) != 50 or len(rows) != 1000:
        raise ValueError('Require exactly 50 clean tasks and 1000 evaluation episodes')
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        identity = (row['task'], row['setting'], row['seed'])
        if identity in seen or row['task'] not in tasks or row['setting'] not in ('clean', 'randomized'):
            raise ValueError('Duplicate or unknown evaluation identity')
        if row['status'] != 'valid' or row['success'] not in ('0', '1'):
            raise ValueError('Incomplete/invalid evaluation cannot define these tiers')
        if row['checkpoint'] != 'hard_p1p2_v6_10500' or row['condition'] != 'combined' or row['k'] != '35':
            raise ValueError('Mixed checkpoint or evaluation protocol')
        seen.add(identity)
        groups[(row['task'], row['setting'])].append(int(row['success']))
    result = []
    for task in tasks:
        clean, randomized = groups[(task, 'clean')], groups[(task, 'randomized')]
        if len(clean) != 10 or len(randomized) != 10:
            raise ValueError('Each task needs 10 clean and 10 randomized results')
        successes = sum(clean) + sum(randomized)
        score_tier = 'P1' if successes < 10 else 'P2' if successes < 18 else 'normal'
        old_tier = old_labels.get(task, 'normal')
        protected = old_tier == 'P1' and score_tier == 'normal'
        tier = 'P2' if protected else score_tier
        weight = {'P1': 2.0, 'P2': 1.0, 'normal': 0.7}[tier]
        result.append(dict(task=task, old_tier=old_tier, score_tier=score_tier, tier=tier,
            clean_success=sum(clean), randomized_success=sum(randomized), trials_per_setting=10,
            mean_success_rate=successes / 20, old_p1_floor_applied=protected,
            label_changed=old_tier != tier, weight=weight))
    total = sum(task['weight'] for task in result)
    for task in result:
        task['probability'] = task['weight'] / total
        task['uniform_task_probability'] = 1 / 50
        task['relative_to_uniform_tasks'] = task['probability'] * 50
    return dict(version=1, source_checkpoint=10500, policy='task_tier_then_conditional_frame',
        tier_counts=dict(Counter(task['tier'] for task in result)), total_weight=total,
        tasks=result, label_changes=[task for task in result if task['label_changed']],
        source_sha256={str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (episodes_path, old_manifest_path, clean_list_path)},
        rule='score <50% P1/2.0; 50%-<90% P2/1.0; >=90% normal/0.7; old P1 floor P2/1.0')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', required=True)
    parser.add_argument('--old-manifest', default='Training/data/hard_p1p2_v6/manifest.json')
    parser.add_argument('--clean-list', default='Training/data/train_clean.txt')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = build(args.episodes, args.old_manifest, args.clean_list)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'task-weights.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output / 'task-weights.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result['tasks'][0]))
        writer.writeheader()
        writer.writerows(result['tasks'])
    print(json.dumps(dict(tier_counts=result['tier_counts'], total_weight=result['total_weight'])))


if __name__ == '__main__':
    main()
