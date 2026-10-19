"""Freeze a blinded video-review pilot; merge evidence-based failure labels."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

CLASSES=('perception_wrong_target','distractor','position_offset','oscillation_intent','other')


def pilot(export_paths, output, per_condition=4):
    by=defaultdict(list)
    for path in export_paths:
        for row in json.loads(Path(path).read_text())['rows']:
            if row['status']=='valid' and row['success']==0 and row['setting']=='randomized':
                if row['condition'] in ('original','combined','rtc'):by[row['condition']].append(row)
    rng=random.Random(20261017);chosen=[]
    for condition,rows in sorted(by.items()):
        rows.sort(key=lambda r:(r['checkpoint'],r['k'],r['task'],r['seed']))
        rng.shuffle(rows);chosen.extend(rows[:per_condition])
    rng.shuffle(chosen)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    private=[];blind=[]
    for i,r in enumerate(chosen):
        review_id=f'pilot-{i:03d}'
        private.append(dict(review_id=review_id,**r))
        blind.append(dict(review_id=review_id,hostname=r['hostname'],
            video=r['job_dir']+'/artifacts/three_views.mp4',
            task=r['task'],setting=r['setting'],failure_class=None,
            timestamps=[],evidence='',uncertain=False))
    for name,value in (('private.json',private),('review.json',blind)):
        with (out/name).open('x') as f:json.dump(value,f,indent=2)
    (out/'selection.json').write_text(json.dumps(dict(seed=20261017,per_condition=per_condition,
        conditions={k:len(v) for k,v in by.items()},n=len(blind),
        note='Condition labels hidden in review.json; video paths can reveal provenance. Human review, not automatic causal attribution.'),indent=2))


def validate_labels(rows):
    ids=set()
    for r in rows:
        if r['review_id'] in ids:raise ValueError('Duplicate review ID')
        ids.add(r['review_id'])
        if r['failure_class'] not in CLASSES:raise ValueError('Missing/unknown failure class')
        if not r['evidence'] or not r['timestamps']:raise ValueError('Missing video evidence')
        if not r.get('video_sha256') or not r.get('rubric_sha256'):
            raise ValueError('Unfrozen video/rubric')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('pilot');s.add_argument('--exports',nargs='+',required=True)
    s.add_argument('--output',required=True);s.add_argument('--per-condition',type=int,default=4)
    s=sub.add_parser('validate');s.add_argument('--labels',required=True)
    a=p.parse_args()
    if a.command=='pilot':pilot(a.exports,a.output,a.per_condition)
    else:validate_labels(json.loads(Path(a.labels).read_text()));print('LABELS_VALID')
