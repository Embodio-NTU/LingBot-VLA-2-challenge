"""Recompute sampling probabilities from fixed priorities and clean metadata.

Task tiers, operation families and instruction-derived labels are manifest
inputs. This checks frequency balancing; it does not infer manual task tiers.
Only the Python standard library is needed. Run from any working directory.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


CODE = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(math.isfinite(actual) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
            f'{label}: {actual!r} != {expected!r}')


def inverse(count, average):
    return max(0.8, min(1.25, (average / count) ** 0.5))


def load(relative):
    return json.loads((CODE / relative).read_text())


def task_list(relative):
    return [line.split()[1] for line in (CODE / relative).read_text().splitlines() if line.strip()]


def verify_hard():
    manifest = load('src/Training/data/hard_p1p2_v6/manifest.json')
    tasks = manifest['tasks']
    names = [t['task'] for t in tasks]
    require(names == task_list('src/Training/data/hard_p1p2_v6/tasks.txt'), 'Hard task order')
    require(len(set(names)) == 48, 'Hard task count')
    require(set(names) <= set(task_list('src/Training/data/train_clean.txt')), 'Unknown clean task')
    require(Counter(t['tier'] for t in tasks) == {'P1': 35, 'P2': 13}, 'Hard tiers')
    require(manifest['base_task_weights'] == {'P1': 4.0, 'P2': 1.0}, 'Hard base weights')
    require(manifest['balance_bounds'] == [0.8, 1.25], 'Balance bounds')
    for tier, base in manifest['base_task_weights'].items():
        group = [t for t in tasks if t['tier'] == tier]
        counts = Counter(t['family'] for t in group)
        factors = [inverse(counts[t['family']], len(group) / len(counts)) for t in group]
        for task, factor in zip(group, factors):
            close(task['family_factor'], factor, task['task'] + ' family factor')
            close(task['weight'], base * len(group) * factor / sum(factors), task['task'] + ' weight')
    total = sum(t['weight'] for t in tasks)
    close(total, 153.0, 'Hard total weight')
    frame_mass = 0.0
    for task in tasks:
        name = task['task']
        close(task['probability'], task['weight'] / total, name + ' probability')
        episodes = task['episodes']
        require([e['episode'] for e in episodes] == list(range(50)), name + ' episode order')
        source = load(f'src/Training/data/clean_episodes_{name}.manifest.json')
        hashes = {e['episode']: e['instructions_sha256'] for e in source['episodes']}
        categories = Counter(e['target_category'] for e in episodes)
        colors = Counter(e['target_colors'] for e in episodes if e['target_colors'] != 'unspecified')
        factors = []
        cursor = 0
        for episode in episodes:
            require(episode['instructions_sha256'] == hashes[episode['episode']], name + ' instruction hash')
            require(episode['from'] == cursor and episode['to'] - cursor == episode['length'] > 0,
                    name + ' episode bounds')
            cursor = episode['to']
            category = inverse(categories[episode['target_category']], 50 / len(categories))
            color = (inverse(colors[episode['target_colors']], sum(colors.values()) / len(colors))
                     if episode['target_colors'] != 'unspecified' else 1.0)
            factor = max(0.8, min(1.25, (category * color) ** 0.5))
            factors.append(factor)
            close(episode['semantic_factor'], factor, name + ' semantic factor')
        require(cursor == task['frames'], name + ' frame total')
        for episode, factor in zip(episodes, factors):
            close(episode['conditional_probability'], factor / sum(factors), name + ' episode probability')
            frame_mass += task['probability'] * episode['conditional_probability']
    close(frame_mass, 1.0, 'Total frame probability')
    frames = sum(t['frames'] for t in tasks)
    require(frames == 523440, 'Hard frame count')
    return dict(tasks=len(tasks), episodes=len(tasks) * 50, frames=frames, total_weight=total)


def verify_paired(stage, previous=None):
    manifest = load(f'configs/task_weights_{stage}.json')
    tasks = manifest['tasks']
    names = [t['task'] for t in tasks]
    require(names == task_list('src/Training/data/train_clean.txt') and len(set(names)) == 50,
            'Paired clean task order')
    require(manifest['policy'] == 'task_tier_then_conditional_frame', 'Paired policy')
    require(Counter(t['tier'] for t in tasks) == manifest['tier_counts'] == {'P1': 8, 'P2': 36, 'normal': 6},
            'Paired tiers')
    bases = manifest['base_task_weights']
    require(bases == {'P1': 2.0, 'P2': 1.0, 'normal': 0.7}, 'Paired base weights')
    boosted = set()
    if stage == 16000:
        adjustment = manifest['clean_priority_adjustment']
        boosted = set(adjustment['tasks'])
        require(len(boosted) == len(adjustment['tasks']) == 6 and boosted <= set(names), 'Priority task list')
        close(adjustment['multiplier'], 1.25, 'Priority multiplier')
        require([(t['task'], t['tier']) for t in tasks] == previous, 'Final stage preserves tiers')
    total = sum(t['weight'] for t in tasks)
    close(total, manifest['total_weight'], 'Paired total weight')
    close(total, 56.2 if stage == 10500 else 58.7, 'Stage weight budget')
    for task in tasks:
        multiplier = 1.25 if task['task'] in boosted else 1.0
        close(task.get('clean_priority_multiplier', 1.0), multiplier, 'Task priority multiplier')
        close(task['weight'], bases[task['tier']] * multiplier, task['task'] + ' weight')
        close(task['probability'], task['weight'] / total, task['task'] + ' probability')
        close(task['uniform_task_probability'], 1 / 50, 'Uniform task probability')
        close(task['relative_to_uniform_tasks'], task['probability'] * 50, 'Relative task probability')
    for relative, expected in manifest['source_sha256'].items():
        actual = hashlib.sha256((CODE / 'src' / relative).read_bytes()).hexdigest()
        require(actual == expected, 'Source hash: ' + relative)
    return dict(tasks=len(tasks), tier_counts=manifest['tier_counts'], total_weight=total), tasks


def verify_depth_d():
    manifest = load('configs/task_weights_16250.json')
    tasks = manifest['tasks']
    require([t['task'] for t in tasks] == task_list('src/Training/data/train_clean.txt'),
            'D stage clean task order')
    require(manifest['policy'] == 'task_tier_then_conditional_frame', 'D stage policy')
    require(Counter(t['tier'] for t in tasks) == manifest['tier_counts'], 'D stage tiers')
    total = sum(t['weight'] for t in tasks)
    close(total, manifest['total_weight'], 'D stage total weight')
    close(total, 66.39125, 'D stage weight budget')
    for task in tasks:
        require(task['weight'] > 0, 'D stage positive task weight')
        close(task['probability'], task['weight'] / total, task['task'] + ' probability')
        close(task['uniform_task_probability'], 1 / 50, 'Uniform task probability')
        close(task['relative_to_uniform_tasks'], task['probability'] * 50, 'Relative task probability')
    return dict(tasks=len(tasks), total_weight=total)


def main():
    hard = verify_hard()
    paired, tasks = verify_paired(10500)
    final, _ = verify_paired(16000, [(t['task'], t['tier']) for t in tasks])
    depth_d = verify_depth_d()
    print(json.dumps(dict(hard=hard, control=paired, visual_control=final, depth_d=depth_d, verified=True), indent=2))


if __name__ == '__main__':
    main()
