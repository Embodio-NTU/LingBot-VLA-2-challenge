import tempfile
import concurrent.futures
import json
import unittest
from unittest import mock
from pathlib import Path

from Evaluation.OfficialRoboTwin.dynamic_scheduler import DynamicScheduler
from Evaluation.OfficialRoboTwin.dynamic_daemon import atomic_json, estimate_worker_capacity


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

    def test_poll_once_keeps_node_dicts_out_of_snapshot_keys(self):
        with tempfile.TemporaryDirectory() as td:
            config = {
                "campaign_id": "poll-test",
                "ledger": str(Path(td) / "ledger.sqlite"),
                "state_file": str(Path(td) / "state.json"),
                "nodes": [{"host": "node-a", "root": "/tmp/poll-test", "gpus": []}],
                "jobs": [],
            }
            scheduler = DynamicScheduler(config)
            try:
                with mock.patch.object(scheduler, "launch_idle_slots"), \
                     mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.collect_remote",
                                return_value={"reachable": True, "slots": [], "results": []}), \
                     mock.patch.object(scheduler, "assign_idle"):
                    snapshot = scheduler.poll_once()
                self.assertEqual(snapshot["completed"], 0)
                self.assertEqual(scheduler.last_snapshot["node-a"]["reachable"], True)
            finally:
                scheduler.ledger.close()

    def test_atomic_json_supports_concurrent_heartbeat_writers(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "status.json"

            def write_many(worker):
                for index in range(50):
                    atomic_json(path, {"worker": worker, "index": index})

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(write_many, range(8)))

            data = json.loads(path.read_text())
            self.assertIn(data["worker"], range(8))
            self.assertIn(data["index"], range(50))
            self.assertEqual(list(Path(td).glob("*.tmp")), [])

    def test_failed_daemon_launches_are_retried_only_to_configured_limit(self):
        with tempfile.TemporaryDirectory() as td:
            node = {
                "host": "node-a", "root": "/var/tmp/retry-test",
                "code": "/var/tmp/retry-test/code", "source": "/src",
                "deployment": "/deployment", "model_env": "/env",
                "sim_install": "/sim", "tokenizer": "/tokenizer", "cuda": "/cuda",
                "checkpoint": "ckpt", "port_base": 42000,
                "gpu_lock_dir": "/var/tmp/retry-test/locks",
                "restart_failed_slots": True,
                "max_daemon_launches": 2,
                "gpus": [{"gpu": 1, "sim_workers": 1}],
            }
            scheduler = DynamicScheduler({
                "campaign_id": "retry-test",
                "ledger": str(Path(td) / "ledger.sqlite"),
                "state_file": str(Path(td) / "state.json"),
                "nodes": [node], "jobs": [],
            })
            slot = scheduler.slots[0]
            scheduler._staged_hosts.add("node-a")
            scheduler.last_snapshot = {"node-a": {"slots": [{
                "slot_id": slot.slot_id, "state": "failed", "server_ready": True,
            }]}}
            commands = []

            def remote(host, command, timeout=30):
                commands.append(command)
                if "is-active" in command:
                    return "failed\n"
                return ""

            try:
                with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.remote_shell", side_effect=remote), \
                     mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.parse_gpu_usage",
                                return_value={1: (0, 0)}), \
                     mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.write_remote_json"):
                    scheduler.launch_idle_slots()
                    scheduler.launch_idle_slots()
                    scheduler.launch_idle_slots()
                starts = [command for command in commands if command.startswith("systemd-run")]
                self.assertEqual(len(starts), 2)
            finally:
                scheduler.ledger.close()


if __name__ == "__main__":
    unittest.main()
