import tempfile
import unittest
from pathlib import Path

from Evaluation.OfficialRoboTwin.dynamic_scheduler import DynamicScheduler
from Evaluation.OfficialRoboTwin.dynamic_daemon import estimate_worker_capacity


class SchedulerTests(unittest.TestCase):
    def test_memory_profile_scales_capacity_and_keeps_running_clients(self):
        capacity = lambda total, used, active, maximum=5: estimate_worker_capacity(
            total, used, active, maximum, memory_per_worker_mb=7000, memory_reserve_mb=8192
        )
        self.assertEqual(capacity(81920, 17000, 0), 5)  # A100: config cap
        self.assertEqual(capacity(40960, 17000, 0), 2)  # A800: only two fit with reserve
        self.assertEqual(capacity(40960, 23000, 1), 2)  # one active; one more fits
        self.assertEqual(capacity(40960, 28700, 2), 2)  # do not cancel active clients
        self.assertEqual(capacity(40960, 37000, 1), 1)  # contention prevents new work
        self.assertEqual(capacity(0, 0, 2), 2)  # unknown memory: existing clients only

    def test_campaigns_isolate_remote_roots_and_units(self):
        with tempfile.TemporaryDirectory() as td:
            base = {
                "ledger": str(Path(td) / "ledger.sqlite"),
                "state_file": str(Path(td) / "state.json"),
                "nodes": [{
                    "host": "pub-8", "root": "/var/tmp/lingbot-dynamic",
                    "gpus": [{"gpu": 1, "sim_workers": 2}],
                }],
                "jobs": [],
            }
            first = DynamicScheduler(dict(base, campaign_id="run-a"))
            second = DynamicScheduler(dict(base, campaign_id="run-b"))
            try:
                self.assertNotEqual(first.slots[0].root, second.slots[0].root)
                self.assertNotEqual(first.unit_name(first.slots[0]), second.unit_name(second.slots[0]))
                self.assertEqual(first.slots[0].max_workers, 2)
            finally:
                first.ledger.close()
                second.ledger.close()


if __name__ == "__main__":
    unittest.main()
