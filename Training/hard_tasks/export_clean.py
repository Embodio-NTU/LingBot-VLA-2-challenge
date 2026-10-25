"""Read only clean seen instructions and LeRobot metadata; emit JSON on stdout.

Run in an existing training environment on a data host. ROOT is the existing
lingbot root, REPO is a checkout containing Training/data release manifests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd


def export(root, repo):
    result=[]
    for manifest in sorted((repo/'Training/data').glob('clean_episodes_*.manifest.json')):
        source=json.loads(manifest.read_text());name=source['tasks'][0]
        data=root/'data/clean_processed/lerobot'/name
        meta=pd.concat([pd.read_parquet(p) for p in sorted((data/'meta/episodes').rglob('*.parquet'))]).set_index('episode_index')
        episodes=[]
        for e in source['episodes']:
            raw=(root/e['instructions_path']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=e['instructions_sha256']: raise ValueError('Instruction SHA mismatch')
            instructions=json.loads(raw)
            if set(instructions)!={'seen'}: raise ValueError('Only clean seen instructions may enter this export')
            row=meta.loc[e['episode']]
            episodes.append(dict(episode=e['episode'],seen=instructions['seen'],instructions_sha256=e['instructions_sha256'],
                                 length=int(row['length']),**{'from':int(row['dataset_from_index']),'to':int(row['dataset_to_index'])}))
        result.append(dict(task=name,episodes=episodes,info=json.loads((data/'meta/info.json').read_text())['total_frames']))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
    a=p.parse_args();print(json.dumps(export(a.root,a.repo)))
