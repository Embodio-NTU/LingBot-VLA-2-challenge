import unittest
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

from History.report_resources import aggregate, snapshot, union_seconds


class ResourceAccounting(unittest.TestCase):
    def test_model_and_simulator_overlap_is_counted_once(self):
        self.assertEqual(union_seconds([(0, 10), (2, 5), (4, 12), (20, 22)]), 14)
        self.assertEqual(union_seconds([]), 0)

    def test_device_sums_and_exit_uncertainty(self):
        rows = [dict(hostname='node', gpu_uuid='gpu0', kind='evaluation', start=0,
                     end_lower=3600, end_upper=3630),
                dict(hostname='node', gpu_uuid='gpu0', kind='evaluation', start=300,
                     end_lower=3300, end_upper=3330),
                dict(hostname='node', gpu_uuid='gpu1', kind='training', start=0,
                     end_lower=1800, end_upper=1830)]
        summary = aggregate(rows)
        self.assertEqual(summary['all']['gpu_hours_lower'], 1.5)
        self.assertAlmostEqual(summary['all']['gpu_hours_upper'], 1.5 + 60 / 3600)
        self.assertEqual(summary['evaluation']['gpu_hours_lower'], 1.)
        with self.assertRaises(ValueError):
            union_seconds([(5, 1)])

    def test_active_snapshot_ignores_newer_or_incomplete_event(self):
        p = dict(pid=1, gpu_uuid='gpu', kind='training', started_epoch=0,
                 last_seen_epoch=100)
        first = dict(p, event='first_seen', key='identity', observed_epoch=10)
        later = dict(p, event='exit_interval', key='identity', observed_epoch=130,
                     exit_after_epoch=100, exit_by_epoch=130)
        status = dict(hostname='node', time_utc=datetime.fromtimestamp(100, timezone.utc).isoformat(),
                      sampling_seconds=30, active={'identity': p})
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'status.json').write_text(json.dumps(status))
            (folder / 'events.jsonl').write_text(json.dumps(first) + '\n' + json.dumps(later) + '\n{"event":')
            rows, _ = snapshot(folder)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['active'])
        self.assertEqual(rows[0]['end_lower'], 100)
        self.assertEqual(rows[0]['end_upper'], 100)


if __name__ == '__main__':
    unittest.main()
