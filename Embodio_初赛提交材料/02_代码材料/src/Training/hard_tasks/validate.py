"""Validate the sampling manifest against real LeRobot episode boundaries."""
import json
from pathlib import Path
import pandas as pd


def validate(path, processed, repo):
    manifest=json.loads(Path(path).read_text())
    names=[t['task'] for t in manifest['tasks']]
    expected=[r.split()[1] for r in (repo/'Training/data/hard_p1p2_v6/tasks.txt').read_text().splitlines()]
    if names!=expected: raise ValueError('Task set mismatch')
    for task in manifest['tasks']:
        if len(task['episodes']) != 50 or {e['episode'] for e in task['episodes']} != set(range(50)):
            raise ValueError('Manifest episode IDs mismatch')
        root=processed/task['task']
        info=json.loads((root/'meta/info.json').read_text())
        if info['total_episodes']!=50 or info['total_frames']!=task['frames']: raise ValueError('Dataset size mismatch')
        meta=pd.concat([pd.read_parquet(p) for p in sorted((root/'meta/episodes').rglob('*.parquet'))]).set_index('episode_index')
        if len(meta)!=50 or set(meta.index)!=set(range(50)): raise ValueError('Episode IDs mismatch')
        source=json.loads((repo/f"Training/data/clean_episodes_{task['task']}.manifest.json").read_text())
        hashes={e['episode']:e['instructions_sha256'] for e in source['episodes']}
        for e in task['episodes']:
            row=meta.loc[e['episode']]
            if tuple(int(row[k]) for k in ('dataset_from_index','dataset_to_index','length'))!=(e['from'],e['to'],e['length']):
                raise ValueError('Episode boundary mismatch')
            if hashes[e['episode']]!=e['instructions_sha256']: raise ValueError('Instruction provenance mismatch')
    print(f"HARD_DATASET_VERIFIED tasks={len(names)} episodes={len(names)*50}")
