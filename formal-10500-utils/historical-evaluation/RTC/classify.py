"""Freeze a blinded video-review pilot; merge evidence-based failure labels."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from RTC.statistics import identity, paired_summary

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


def label_digest(label):
    return hashlib.sha256(json.dumps(label, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def load_labels(paths, correction_paths=()):
    """Apply explicit, hash-linked addenda without rewriting frozen evidence."""
    labels = [r for p in paths for r in json.loads(Path(p).read_text())]
    validate_labels(labels)
    indexed = {r['review_id']:r for r in labels}
    corrections = [r for p in correction_paths for r in json.loads(Path(p).read_text())]
    seen = set()
    mutable = {'failure_class', 'uncertain', 'evidence', 'timestamps',
               'reviewed_sheets', 'reviewed_at', 'reviewer', 'correction_history'}
    for correction in sorted(corrections, key=lambda c:c['correction_id']):
        cid = correction['correction_id']
        if cid in seen or not correction.get('reason'):
            raise ValueError('Duplicate correction ID or missing reason')
        seen.add(cid)
        old = indexed.get(correction['review_id'])
        if old is None or label_digest(old) != correction['base_label_sha256']:
            raise ValueError('Correction source label/hash mismatch')
        new = dict(correction['replacement'])
        if {k:v for k,v in old.items() if k not in mutable} != {
                k:v for k,v in new.items() if k not in mutable}:
            raise ValueError('Correction cannot change episode/video/rubric identity')
        new['correction_history'] = old.get('correction_history', []) + [dict(
            correction_id=cid, base_label_sha256=correction['base_label_sha256'],
            reason=correction['reason'])]
        validate_labels([new])
        indexed[new['review_id']] = new
    return [indexed[r['review_id']] for r in labels]


def merge(rows, labels, rubric_sha256):
    """Join reviewed evidence without inferring a class for an unseen video."""
    validate_labels(labels)
    targets = {(r['hostname'], r['source_result']): r for r in rows}
    if len(targets) != len(rows):
        raise ValueError('Duplicate source episode')
    attached = {}
    for item in labels:
        key = (item['hostname'], item['source_result'])
        row = targets.get(key)
        if row is None:
            raise ValueError('Label does not belong to supplied episodes')
        if key in attached:
            raise ValueError('Duplicate label for episode')
        if row['setting'] != 'randomized' or row['status'] != 'valid' or row['success']:
            raise ValueError('Only valid randomized failures can receive failure labels')
        if item['rubric_sha256'] != rubric_sha256 or item['case_sha256'] != row['case_sha256']:
            raise ValueError('Label rubric/scene hash mismatch')
        if item.get('source_sha256', row['source_sha256']) != row['source_sha256']:
            raise ValueError('Label source result hash mismatch')
        if item['video'] != row['job_dir']+'/artifacts/three_views.mp4':
            raise ValueError('Label video is not the source episode video')
        for k in ('task', 'seed', 'k', 'setting', 'condition'):
            if k in item and item[k] != row[k]:
                raise ValueError('Label metadata differs from source episode')
        attached[key] = item
    joined = []
    for row in rows:
        if row['setting'] != 'randomized':
            continue
        item = attached.get((row['hostname'], row['source_result']))
        state = (row['status'] if row['status'] != 'valid' else
                 'success' if row['success'] else item['failure_class'] if item else 'unreviewed')
        joined.append(dict(row, review_state=state,
                           review_uncertain=bool(item and item.get('uncertain')),
                           review_id=item['review_id'] if item else None,
                           review_corrections=item.get('correction_history', []) if item else []))
    return joined


def classification_summary(rows, labels, rubric_sha256):
    joined = merge(rows, labels, rubric_sha256)
    states = ('success', *CLASSES, 'unreviewed')
    cells = defaultdict(list)
    for row in joined:
        cells[(row['checkpoint'], row['group'])].append(row)
        cells[('all_checkpoints', row['group'])].append(row)
    summaries, comparisons = {}, {}
    for (checkpoint, group), values in sorted(cells.items()):
        valid = [r for r in values if r['status'] == 'valid']
        counts = {s:sum(r['review_state'] == s for r in valid) for s in states}
        summaries[checkpoint+'/'+group] = dict(valid=len(valid), counts=counts,
            rates_per_all_valid={s:counts[s]/len(valid) if valid else None for s in states},
            uncertain=sum(r['review_uncertain'] for r in valid),
            invalid_env=sum(r['status']=='invalid_env' for r in values),
            runtime_error=sum(r['status']=='runtime_error' for r in values))
        for (other_ckpt, reference), baseline in sorted(cells.items()):
            if checkpoint != other_ckpt or group == reference:
                continue
            b = {identity(r):r for r in baseline}
            transitions = defaultdict(int)
            excluded = []
            for r in values:
                match = b.get(identity(r))
                if match is None or r['status'] != 'valid' or match['status'] != 'valid':
                    excluded.append(identity(r)); continue
                if r['case_sha256'] != match['case_sha256']:
                    raise ValueError('Paired classification scene hash mismatch')
                transitions[match['review_state']+' -> '+r['review_state']] += 1
            changes = {}
            for state in states:
                def indicator(v):
                    return [dict(r, category_indicator=int(r['review_state']==state)) for r in v]
                changes[state] = paired_summary(indicator(values), indicator(baseline), 'category_indicator')
            comparisons[checkpoint+'/'+group+'__vs__'+reference] = dict(
                transition_direction='reference -> candidate', transitions=dict(sorted(transitions.items())),
                excluded_candidate_pairs=excluded, paired_category_rate_changes=changes)
    return dict(rubric_sha256=rubric_sha256, summaries=summaries, comparisons=comparisons,
        episodes=joined, complete=all(r['review_state']!='unreviewed' for r in joined),
        note='Classes describe visible behavior, not internal intent. Rates use all valid randomized episodes. Unreviewed is never filled as other. Pooled intervals preserve cross-checkpoint scene correlation.')


def summarize(export_paths, label_paths, rubric, output, correction_paths=()):
    rows = [r for p in export_paths for r in json.loads(Path(p).read_text())['rows']]
    labels = load_labels(label_paths, correction_paths)
    report = classification_summary(rows, labels, hashlib.sha256(Path(rubric).read_bytes()).hexdigest())
    root = Path(output); root.mkdir(parents=True, exist_ok=False)
    (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    lines = ['# Randomized failure categories', '', report['note'], '',
             '| Checkpoint / group | Valid | Success | Wrong target | Distractor | Position | Oscillation | Other | Unreviewed | Uncertain |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key, s in report['summaries'].items():
        lines.append('| '+key+' | '+' | '.join(str(x) for x in
            [s['valid'], *s['counts'].values(), s['uncertain']])+' |')
    lines += ['', 'Paired rate intervals and seed transition counts are in report.json.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('pilot');s.add_argument('--exports',nargs='+',required=True)
    s.add_argument('--output',required=True);s.add_argument('--per-condition',type=int,default=4)
    s=sub.add_parser('validate');s.add_argument('--labels',required=True)
    s=sub.add_parser('summarize');s.add_argument('--exports',nargs='+',required=True)
    s.add_argument('--labels',nargs='*',default=[]);s.add_argument('--rubric',required=True)
    s.add_argument('--corrections',nargs='*',default=[])
    s.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='pilot':pilot(a.exports,a.output,a.per_condition)
    elif a.command=='validate':validate_labels(json.loads(Path(a.labels).read_text()));print('LABELS_VALID')
    else:summarize(a.exports,a.labels,a.rubric,a.output,a.corrections)
