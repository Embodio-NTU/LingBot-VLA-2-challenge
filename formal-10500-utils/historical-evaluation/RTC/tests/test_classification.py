import unittest
import json
from pathlib import Path
import tempfile

from RTC.classify import classification_summary, label_digest, load_labels, merge


def row(group, seed, success, ckpt='8k'):
    return dict(hostname='node', source_result=f'/{ckpt}/{group}/{seed}/result.json',
        source_sha256='result-hash', job_dir=f'/{ckpt}/{group}/{seed}',
        checkpoint=ckpt,group=group,task='bell',setting='randomized',seed=seed,
        k=20,condition=group,status='valid',success=success,case_sha256=str(seed))


def evidence(r):
    return dict(review_id=r['source_result'],hostname=r['hostname'],
        source_result=r['source_result'], case_sha256=r['case_sha256'],
        video=r['job_dir']+'/artifacts/three_views.mp4',video_sha256='video-hash',
        rubric_sha256='rubric-hash',failure_class='oscillation_intent',
        evidence='Repeated reversals at the visible target', timestamps=[{'frame':1}],uncertain=False)


class ClassificationTests(unittest.TestCase):
    def test_addendum_preserves_source_and_updates_paired_category(self):
        a,b=row('original',0,0),row('combined',0,1)
        old=evidence(a)
        replacement=dict(old, failure_class='other', uncertain=True,
                         evidence='Dense review does not confirm repeated reversals')
        correction=dict(correction_id='20261020-001',review_id=old['review_id'],
                        base_label_sha256=label_digest(old),reason='New dense evidence',
                        replacement=replacement)
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'labels.json';addendum=Path(d)/'corrections.json'
            source.write_text(json.dumps([old]));original_bytes=source.read_bytes()
            addendum.write_text(json.dumps([correction]))
            labels=load_labels([source],[addendum])
            self.assertEqual(source.read_bytes(),original_bytes)
            report=classification_summary([a,b],labels,'rubric-hash')
            self.assertEqual(report['summaries']['8k/original']['counts']['other'],1)
            self.assertEqual(report['comparisons']['8k/combined__vs__original']['transitions'],{'other -> success':1})
            self.assertEqual(report['episodes'][0]['review_corrections'][0]['correction_id'],'20261020-001')
            for bad in (dict(correction,base_label_sha256='wrong'),
                        dict(correction,replacement=dict(replacement,video_sha256='different'))):
                addendum.write_text(json.dumps([bad]))
                with self.assertRaises(ValueError):load_labels([source],[addendum])
            addendum.write_text(json.dumps([correction,correction]))
            with self.assertRaises(ValueError):load_labels([source],[addendum])

    def test_unreviewed_is_not_other_and_transitions_are_paired(self):
        a,b,c,d=row('original',0,0),row('combined',0,1),row('original',1,0),row('combined',1,0)
        report=classification_summary([a,b,c,d],[evidence(a)],'rubric-hash')
        original=report['summaries']['8k/original']
        self.assertEqual(original['counts']['oscillation_intent'],1)
        self.assertEqual(original['counts']['unreviewed'],1)
        self.assertEqual(original['counts']['other'],0)
        self.assertEqual(original['rates_per_all_valid']['oscillation_intent'],.5)
        change=report['comparisons']['8k/combined__vs__original']
        self.assertEqual(change['transitions'],{'oscillation_intent -> success':1,'unreviewed -> unreviewed':1})
        self.assertFalse(report['complete'])

    def test_mismatched_duplicate_and_success_labels_rejected(self):
        r=row('original',0,0);label=evidence(r)
        with self.assertRaises(ValueError):merge([r],[dict(label,case_sha256='wrong')],'rubric-hash')
        with self.assertRaises(ValueError):merge([r],[dict(label,review_id='second'),label],'rubric-hash')
        with self.assertRaises(ValueError):merge([dict(r,success=1)],[label],'rubric-hash')
        with self.assertRaises(ValueError):merge([r],[label],'wrong-rubric')

    def test_pooled_category_ci_preserves_shared_scene(self):
        rows=[];labels=[]
        for ckpt in ('7k','8k','9k'):
            for seed in (0,1):
                a=row('original',seed,seed,ckpt);b=row('combined',seed,1,ckpt)
                rows.extend([a,b])
                if not a['success']:labels.append(evidence(a))
        report=classification_summary(rows,labels,'rubric-hash')
        delta=report['comparisons']['all_checkpoints/combined__vs__original']['paired_category_rate_changes']['oscillation_intent']
        self.assertEqual(delta['estimate'],-.5)
        self.assertEqual(delta['scene_clusters'],2)
        self.assertEqual(delta['pairs'],6)
        self.assertEqual(delta['ci95'],[-1.,0.])


if __name__=='__main__':unittest.main()
