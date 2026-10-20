import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from History.evaluation.review_failures import pending_reviews,summarize


class ReviewCoverage(unittest.TestCase):
    def test_batches_are_disjoint_and_incomplete_previous_is_rejected(self):
        index=[dict(review_id=str(i)) for i in range(10)]
        first,stats=pending_reviews(index,[],4)
        self.assertEqual([r['review_id'] for r in first],['0','1','2','3'])
        self.assertEqual(stats['pending_after_this_batch'],6)
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'annotations.json'
            annotations=[dict(review_id=r['review_id'],category='other',confidence='low',note='occluded at step 30',evidence_steps=[30]) for r in first]
            path.write_text(json.dumps(annotations))
            second,stats=pending_reviews(index,[path],4)
            self.assertEqual([r['review_id'] for r in second],['4','5','6','7'])
            self.assertEqual(stats['previously_annotated'],4)
            with self.assertRaisesRegex(ValueError,'Duplicate'):pending_reviews(index,[path,path])
            annotations[0]['category']=None;path.write_text(json.dumps(annotations))
            with self.assertRaisesRegex(ValueError,'not complete'):pending_reviews(index,[path])
            annotations[0].update(category='other',review_id='another-cohort');path.write_text(json.dumps(annotations))
            with self.assertRaisesRegex(ValueError,'another cohort'):pending_reviews(index,[path])

    def test_final_summary_cannot_omit_unreviewed_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);annotations=root/'annotations.json';annotations.write_text('[]')
            (root/'private_index.json').write_text(json.dumps(dict(failures=[dict(review_id='unreviewed')],cohort=[])))
            with self.assertRaisesRegex(ValueError,'Every failure'):
                summarize(SimpleNamespace(review=str(root),annotations=str(annotations),reviewer='test',output=str(root/'summary.json')))
            self.assertFalse((root/'summary.json').exists())


if __name__=='__main__':unittest.main()
