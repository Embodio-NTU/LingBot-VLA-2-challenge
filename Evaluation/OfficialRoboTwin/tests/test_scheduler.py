import tempfile
import concurrent.futures
import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

from Evaluation.OfficialRoboTwin.dynamic_scheduler import (
    DynamicScheduler, collect_remote, write_remote_json,
)
from Evaluation.OfficialRoboTwin.dynamic_daemon import (
    atomic_json, estimate_worker_capacity, pending_launch_count, resolve_worker_cap,
)
from Evaluation.OfficialRoboTwin.make_campaigns import build
from Evaluation.OfficialRoboTwin.extend_seed_limit import extend_campaign


class SchedulerTests(unittest.TestCase):
    def test_memory_profile_scales_capacity_and_keeps_running_clients(self):
        capacity = lambda total, used, active, maximum="auto": estimate_worker_capacity(
            total, used, active, maximum, memory_per_worker_mb=7000, memory_reserve_mb=8192,
            auto_worker_cap=5,
        )
        self.assertEqual(capacity(81920, 17000, 0), 5)  # A100: auto-selected, bounded at five
        self.assertEqual(capacity(81920, 47000, 0), 3)  # live contention lowers capacity
        self.assertEqual(capacity(40960, 17000, 0), 2)  # A800: only two fit with reserve
        self.assertEqual(capacity(40960, 23000, 1), 2)  # one active; one more fits
        self.assertEqual(capacity(40960, 28700, 2), 2)  # do not cancel active clients
        self.assertEqual(capacity(40960, 37000, 1), 1)  # contention prevents new work
        self.assertEqual(capacity(0, 0, 2), 2)  # unknown memory: existing clients only
        self.assertEqual(resolve_worker_cap("auto", auto_cap=5), (5, "memory-auto"))
        self.assertEqual(resolve_worker_cap(2), (2, "memory-capped"))

    def test_mailbox_dispatch_starts_queued_workers_up_to_live_capacity(self):
        self.assertEqual(pending_launch_count(5, 0, 5), 5)
        self.assertEqual(pending_launch_count(5, 3, 5), 2)
        self.assertEqual(pending_launch_count(2, 2, 1), 0)
        self.assertEqual(pending_launch_count(1, 3, 4), 0)

    def test_draining_slot_finishes_existing_work_without_claiming_another_job(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "campaign_id": "drain-test",
                "ledger": str(root / "ledger.sqlite"),
                "state_file": str(root / "state.json"),
                "drain_slots": ["node-a:gpu1:w0"],
                "nodes": [{"host": "node-a", "root": "/tmp/drain-test",
                           "gpus": [{"gpu": 1, "sim_workers": 5}]}],
                "jobs": [{"job_id": "job-a", "task": "adjust_bottle", "setting": "clean",
                          "target": 10, "chunk_size": 10, "seed_window": 256}],
            }
            scheduler = DynamicScheduler(cfg)
            slot = scheduler.slots[0]
            scheduler.last_snapshot = {"node-a": {"slots": [{
                "slot_id": slot.slot_id, "server_ready": True, "state": "idle",
                "active": [], "pending": 0, "capacity": 5,
            }]}}
            try:
                with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.write_remote_json") as upload:
                    scheduler.assign_idle()
                upload.assert_not_called()
                status = scheduler.ledger.status()
                self.assertEqual(status["completed"], 0)
                self.assertEqual(status["attempts"], [])
            finally:
                scheduler.ledger.close()

    def test_slot_below_live_capacity_gets_refilled_from_the_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "campaign_id": "refill-test",
                "ledger": str(root / "ledger.sqlite"),
                "state_file": str(root / "state.json"),
                "nodes": [{"host": "node-a", "root": "/tmp/refill-test",
                           "gpus": [{"gpu": 1, "sim_workers": 5}]}],
                "jobs": [{"job_id": "job-a", "task": "adjust_bottle", "setting": "clean",
                          "target": 50, "chunk_size": 10, "seed_window": 256}],
            }
            scheduler = DynamicScheduler(cfg)
            slot = scheduler.slots[0]
            live = [scheduler.ledger.claim_next(slot.slot_id) for _ in range(4)]
            live_ids = [item["attempt_id"] for item in live]
            scheduler.last_snapshot = {"node-a": {"slots": [{
                "slot_id": slot.slot_id, "server_ready": True, "state": "running",
                "active": [{"attempt_id": attempt_id} for attempt_id in live_ids],
                "pending": 0, "capacity": 5,
            }]}}
            try:
                with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.write_remote_json") as upload:
                    scheduler.assign_idle()
                self.assertEqual(upload.call_count, 1)
                assignment = upload.call_args.args[2]
                self.assertEqual(assignment["target"], 10)
                self.assertEqual(len(scheduler.ledger.status()["attempts"]), 5)
            finally:
                scheduler.ledger.close()

    def test_mailbox_claims_count_during_daemon_startup_race(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "campaign_id": "mailbox-race-test",
                "ledger": str(root / "ledger.sqlite"),
                "state_file": str(root / "state.json"),
                "nodes": [{"host": "node-a", "root": "/tmp/mailbox-race-test",
                           "gpus": [{"gpu": 1, "sim_workers": 5}]}],
                "jobs": [{"job_id": "job-a", "task": "adjust_bottle", "setting": "clean",
                          "target": 60, "chunk_size": 10, "seed_window": 256}],
            }
            scheduler = DynamicScheduler(cfg)
            slot = scheduler.slots[0]
            live = [scheduler.ledger.claim_next(slot.slot_id) for _ in range(5)]
            live_ids = [item["attempt_id"] for item in live]
            scheduler.last_snapshot = {"node-a": {
                "slots": [{
                    "slot_id": slot.slot_id, "server_ready": True, "state": "running",
                    # The daemon has renamed one assignment but has not yet
                    # registered its child in status.json.
                    "active": [{"attempt_id": attempt_id} for attempt_id in live_ids[:4]],
                    "pending": 0, "capacity": 5,
                }],
                "active_ids_by_slot": {"slots/gpu1-w0": live_ids},
                "pending_ids_by_slot": {},
            }}
            try:
                with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.write_remote_json") as upload:
                    scheduler.assign_idle()
                upload.assert_not_called()
                self.assertEqual(len(scheduler.ledger.status()["attempts"]), 5)
            finally:
                scheduler.ledger.close()

    def test_stale_active_mailbox_does_not_block_refill(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "campaign_id": "stale-mailbox-test",
                "ledger": str(root / "ledger.sqlite"),
                "state_file": str(root / "state.json"),
                "nodes": [{"host": "node-a", "root": "/tmp/stale-mailbox-test",
                           "gpus": [{"gpu": 1, "sim_workers": 5}]}],
                "jobs": [{"job_id": "job-a", "task": "adjust_bottle", "setting": "clean",
                          "target": 20, "chunk_size": 10, "seed_window": 256}],
            }
            scheduler = DynamicScheduler(cfg)
            slot = scheduler.slots[0]
            live = scheduler.ledger.claim_next(slot.slot_id)
            stale_ids = [f"stale-{i}" for i in range(4)]
            scheduler.last_snapshot = {"node-a": {
                "slots": [{
                    "slot_id": slot.slot_id, "server_ready": True, "state": "running",
                    "active": [{"attempt_id": live["attempt_id"]}]
                              + [{"attempt_id": attempt_id} for attempt_id in stale_ids],
                    "pending": 0, "capacity": 5,
                }],
                "active_ids_by_slot": {"slots/gpu1-w0": [live["attempt_id"]] + stale_ids},
                "pending_ids_by_slot": {},
            }}
            try:
                with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.write_remote_json") as upload:
                    scheduler.assign_idle()
                self.assertEqual(upload.call_count, 1)
                self.assertEqual(len(scheduler.ledger.status()["attempts"]), 2)
            finally:
                scheduler.ledger.close()

    def test_collect_remote_ignores_orphaned_mailbox_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "campaign"
            mailbox = root / "slots" / "gpu1-w0" / "mailbox"
            mailbox.mkdir(parents=True)
            (mailbox / "active-assign-live.json").write_text("{}")
            (mailbox / "active-assign-orphan.json").write_text("{}")

            def local_ssh(host, args, *, input_text=None, timeout=30):
                self.assertEqual(host, "node-a")
                proc = subprocess.run(
                    ["python3", "-c", args[2], args[3]],
                    capture_output=True, text=True, check=True,
                )
                return subprocess.CompletedProcess(args, 0, proc.stdout, proc.stderr)

            with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.run_ssh",
                            side_effect=local_ssh):
                data = collect_remote(
                    {"host": "node-a", "root": str(root)},
                    {"slots/gpu1-w0": ["live"]},
                )
            self.assertEqual(data["active_ids_by_slot"], {"slots/gpu1-w0": ["live"]})
            self.assertEqual(data["assignment_ids"], ["live"])

    def test_drain_control_file_can_pause_and_resume_a_slot_live(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            control = root / "drain-control.json"
            cfg = {
                "campaign_id": "drain-file-test",
                "ledger": str(root / "ledger.sqlite"),
                "state_file": str(root / "state.json"),
                "drain_control_file": str(control),
                "nodes": [{"host": "node-a", "root": "/tmp/drain-file-test",
                           "gpus": [{"gpu": 1, "sim_workers": 5}]}],
                "jobs": [],
            }
            scheduler = DynamicScheduler(cfg)
            try:
                control.write_text(json.dumps({"drain_slots": ["node-a:gpu1:w0"]}))
                scheduler._refresh_draining_slots()
                self.assertEqual(scheduler.draining_slots, {"node-a:gpu1:w0"})
                control.write_text(json.dumps({"drain_slots": []}))
                scheduler._refresh_draining_slots()
                self.assertEqual(scheduler.draining_slots, set())
            finally:
                scheduler.ledger.close()

    def test_drained_stopped_slot_preserves_leases_for_replacement_daemon(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "campaign_id": "drain-stop-test",
                "ledger": str(root / "ledger.sqlite"),
                "state_file": str(root / "state.json"),
                "drain_slots": ["node-a:gpu1:w0"],
                "nodes": [{"host": "node-a", "root": "/tmp/drain-stop-test",
                           "gpus": [{"gpu": 1, "sim_workers": 2}]}],
                "jobs": [{"job_id": "job-a", "task": "adjust_bottle", "setting": "clean",
                          "target": 10, "chunk_size": 10, "seed_window": 256}],
            }
            scheduler = DynamicScheduler(cfg)
            slot = scheduler.slots[0]
            lease = scheduler.ledger.claim_next(slot.slot_id)
            scheduler._last_launch_check = __import__("time").monotonic()
            try:
                with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.collect_remote",
                                return_value={"reachable": True, "slots": [{
                                    "slot_id": slot.slot_id, "state": "stopped",
                                    "server_ready": False, "active": [], "pending": 1,
                                }], "results": [], "assignment_ids": [lease["attempt_id"]]}), \
                     mock.patch.object(scheduler, "assign_idle"):
                    snapshot = scheduler.poll_once()
                attempts = scheduler.ledger.status()["attempts"]
                self.assertEqual(len(attempts), 1)
                self.assertEqual(attempts[0]["status"], "assigned")
                self.assertEqual(snapshot["completed"], 0)
            finally:
                scheduler.ledger.close()

    def test_remote_json_stream_and_result_filter_are_atomic_and_narrow(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            slot = root / "slots" / "gpu1-w0"
            (slot / "results").mkdir(parents=True)
            (slot / "mailbox").mkdir(parents=True)
            (slot / "status.json").write_text(json.dumps({"slot_id": "h:gpu1:w0", "state": "running"}))
            (slot / "results" / "a.json").write_text(json.dumps({"attempt_id": "a", "status": "done"}))
            (slot / "results" / "stale.json").write_text(json.dumps({"attempt_id": "stale"}))
            (slot / "mailbox" / "assign-b.json").write_text("{}")

            def local_ssh(host, args, *, input_text=None, timeout=30):
                completed = subprocess.run(
                    ["python3", *args[1:]], input=input_text, text=True,
                    capture_output=True, check=True,
                )
                return subprocess.CompletedProcess(args, 0, completed.stdout, completed.stderr)

            with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.run_ssh", side_effect=local_ssh):
                data = collect_remote({"host": "local", "root": str(root)},
                                      {"slots/gpu1-w0": ["a", "b"]})
                write_remote_json("local", str(slot / "mailbox" / "assign-x.json"), {"x": 1})

            self.assertEqual([r["attempt_id"] for r in data["results"]], ["a"])
            self.assertEqual(data["assignment_ids"], ["b"])
            self.assertEqual(data["pending_ids_by_slot"], {"slots/gpu1-w0": ["b"]})
            self.assertEqual(data["active_ids_by_slot"], {})
            self.assertEqual(json.loads((slot / "mailbox" / "assign-x.json").read_text()), {"x": 1})

    def test_campaign_generator_defaults_to_memory_auto_worker_count(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nodes_path = root / "nodes.json"
            nodes_path.write_text(json.dumps([{
                "host": "pub-8", "hostname": "lyg2098", "user": "pubuser",
                "idle_gpus": [1], "base_code": "/base/code",
                "base_deployment": "/base/deployment", "model_env": "/env",
                "sim_install": "/sim", "tokenizer": "/tokenizer", "cuda": "/cuda",
            }]))
            configs = build(SimpleNamespace(
                nodes=str(nodes_path), task_list="Training/data/train_clean.txt",
                output_dir=str(root / "results"), stamp="auto-test",
            ))
            gpu = configs["C-16250"]["nodes"][0]["gpus"][0]
            self.assertEqual(gpu["sim_workers"], "auto")
            self.assertEqual(gpu["auto_worker_cap"], 5)
            self.assertEqual(gpu["memory_per_worker_mb"], 7000)
            self.assertEqual(gpu["memory_reserve_mb"], 8192)
            self.assertEqual(configs["C-16250"]["poll_seconds"], 1)
            self.assertEqual(configs["C-16250"]["launch_check_seconds"], 15)
            self.assertEqual(configs["C-16250"]["assignment_concurrency"], 32)

    def test_stage_code_can_install_local_source_and_deployment_snapshots(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "campaign_id": "stage-source-test",
                "ledger": str(root / "ledger.sqlite"),
                "state_file": str(root / "state.json"),
                "nodes": [{
                    "host": "node-a", "hostname": "node-a",
                    "root": "/var/tmp/stage-source-test",
                    "code": "/var/tmp/stage-source-test/code",
                    "source": "/var/tmp/stage-source-test/source",
                    "base_deployment": "/var/tmp/stage-source-test/base-deployment",
                    "source_tree": str(root / "source-tree"),
                    "base_deployment_tree": str(root / "deployment-tree"),
                    "model_env": "/env", "gpus": [],
                }],
                "jobs": [],
            }
            scheduler = DynamicScheduler(cfg)
            calls = []
            try:
                with mock.patch(
                    "Evaluation.OfficialRoboTwin.dynamic_scheduler.remote_shell",
                    side_effect=lambda host, command, timeout=30: (
                        "node-a" if command == "hostname" else "absent" if "test -e" in command else ""
                    ),
                ), mock.patch(
                    "Evaluation.OfficialRoboTwin.dynamic_scheduler.subprocess.run",
                    side_effect=lambda args, **kwargs: calls.append(args),
                ), mock.patch(
                    "Evaluation.OfficialRoboTwin.dynamic_scheduler.write_remote_json"
                ):
                    scheduler.stage_code()
                copied = [str(args[2]) for args in calls if args and args[0] == "scp"]
                self.assertTrue(any("source-tree/." in path for path in copied))
                self.assertTrue(any("deployment-tree/." in path for path in copied))
                self.assertIn("node-a", scheduler._staged_hosts)
            finally:
                scheduler.ledger.close()

    def test_resume_discovers_matching_prepared_hosts_before_relaunch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "campaign_id": "resume-stage-test",
                "ledger": str(root / "ledger.sqlite"),
                "state_file": str(root / "state.json"),
                "nodes": [{
                    "host": "node-a", "root": "/var/tmp/resume-stage-test",
                    "model_env": "/env", "checkpoint": "ckpt", "checkpoint_step": 16000,
                    "gpus": [],
                }],
                "jobs": [],
            }
            scheduler = DynamicScheduler(cfg)
            try:
                with mock.patch(
                    "Evaluation.OfficialRoboTwin.dynamic_scheduler.remote_shell",
                    return_value="ready\n",
                ) as remote:
                    scheduler._discover_staged_hosts()
                self.assertEqual(scheduler._staged_hosts, {"node-a"})
                remote.assert_called_once()

                # The proof is checked once per host during a process lifetime.
                with mock.patch(
                    "Evaluation.OfficialRoboTwin.dynamic_scheduler.remote_shell",
                    side_effect=AssertionError("resume proof was rechecked"),
                ):
                    scheduler._discover_staged_hosts()
            finally:
                scheduler.ledger.close()

    def test_campaigns_isolate_remote_roots_and_units(self):
        with tempfile.TemporaryDirectory() as td:
            base = {
                "ledger": str(Path(td) / "ledger.sqlite"),
                "state_file": str(Path(td) / "state.json"),
                "nodes": [{
                    "host": "pub-8", "root": "/var/tmp/lingbot-dynamic",
                    "gpus": [{"gpu": 1, "sim_workers": "auto"}],
                }],
                "jobs": [],
            }
            first = DynamicScheduler(dict(base, campaign_id="run-a"))
            second = DynamicScheduler(dict(base, campaign_id="run-b"))
            try:
                self.assertNotEqual(first.slots[0].root, second.slots[0].root)
                self.assertNotEqual(first.unit_name(first.slots[0]), second.unit_name(second.slots[0]))
                self.assertEqual(first.slots[0].max_workers, 5)
                self.assertEqual(first.slots[0].worker_policy, "memory-auto")
            finally:
                first.ledger.close()
                second.ledger.close()

    def test_extend_seed_limit_reopens_incomplete_exhausted_jobs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ledger = root / "ledger.sqlite"
            config_path = root / "campaign.json"
            config_path.write_text(json.dumps({
                "ledger": str(ledger),
                "jobs": [{"job_id": "job-a", "max_seed": 2000}],
            }))
            from Evaluation.OfficialRoboTwin.ledger import Ledger
            db = Ledger(ledger)
            db.add_job({"job_id": "job-a", "task": "task", "setting": "clean",
                        "target": 100, "completed": 80, "max_seed": 2000})
            db._conn.execute("UPDATE jobs SET status='exhausted', next_seed=2001")
            db._conn.commit()
            db.close()
            result = extend_campaign(config_path, 100000)
            self.assertEqual(result["ledger_jobs_changed"], 1)
            reopened = Ledger(ledger)
            row = reopened._conn.execute("SELECT max_seed,status,next_seed FROM jobs").fetchone()
            self.assertEqual(tuple(row), (100000, "queued", 2001))
            reopened.close()
            self.assertEqual(json.loads(config_path.read_text())["jobs"][0]["max_seed"], 100000)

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
                return ""

            def ssh(host, args, *, input_text=None, timeout=30):
                if args[0] == "python3" and args[1] == "-c":
                    return subprocess.CompletedProcess(
                        args, 0,
                        stdout=json.dumps({
                            "hostname": "node-a", "usage": {"1": [0, 0]},
                            "units": {"node-a:gpu1:w0": "failed"},
                        }), stderr="",
                    )
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

            try:
                with mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.remote_shell", side_effect=remote), \
                     mock.patch("Evaluation.OfficialRoboTwin.dynamic_scheduler.run_ssh", side_effect=ssh), \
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
