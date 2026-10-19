import json
from pathlib import Path
import tempfile
import unittest

from RTC.collect import validate_plan
from RTC.progress import health


class CollectionTests(unittest.TestCase):
    def test_global_coverage_does_not_trust_worker_completeness(self):
        job = dict(checkpoint='8k', condition='combined', k=35, beta=5, alpha=1,
                   d=0, task='click_bell', setting='clean', seed=0, stage='A',
                   episode_index=0, case_sha256='c', seed_manifest_sha256='s')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'export.json'
            p.write_text(json.dumps(dict(rows=[], controller_complete=True)))
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                validate_plan([job], [p])
            p.write_text(json.dumps(dict(rows=[job])))
            self.assertEqual(validate_plan([job], [p])[1], [])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                validate_plan([job], [p, p])
            p.write_text(json.dumps(dict(rows=[dict(job, case_sha256='altered')])))
            with self.assertRaisesRegex(ValueError, 'differs'):
                validate_plan([job], [p])

    def test_error_threshold_has_fixed_setting_denominators(self):
        base = dict(checkpoint='8k', group='combined_k35', setting='clean',
                    nonfinite=False, source_result='r', status='valid')
        rows = [dict(base, status='runtime_error' if i < 5 else 'valid') for i in range(200)]
        self.assertTrue(health(rows)['runtime_breaches'])
        self.assertFalse(health(rows[:-1])['runtime_breaches'])
        rows[-1] = dict(base, nonfinite=True)
        self.assertEqual(health(rows)['nonfinite'], ['r'])


if __name__ == '__main__':
    unittest.main()
