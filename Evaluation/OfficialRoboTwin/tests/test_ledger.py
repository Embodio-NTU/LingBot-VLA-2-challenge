import concurrent.futures
import tempfile
import unittest
from pathlib import Path

from Evaluation.OfficialRoboTwin.ledger import Ledger


class LedgerTests(unittest.TestCase):
    def test_parallel_claims_use_disjoint_seed_windows(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "ledger.sqlite")
            for i in range(8):
                ledger.add_slot(dict(
                    slot_id=f"s{i}", host=f"h{i}", gpu=i,
                    remote_root=f"/tmp/s{i}", max_workers=1,
                ))
            ledger.add_job(dict(
                job_id="pick.clean", task="pick", setting="clean",
                target=40, chunk_size=5, seed_window=64,
            ))

            def claim(i):
                return ledger.claim_next(f"s{i}")

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                attempts = [a for a in pool.map(claim, range(8)) if a]
            self.assertEqual(len(attempts), 8)
            self.assertEqual(
                len({(a["seed_start"], a["seed_end"]) for a in attempts}),
                len(attempts),
            )
            self.assertEqual(sum(a["target"] for a in attempts), 40)

            for a in attempts:
                seeds = list(range(a["seed_start"], a["seed_start"] + a["target"]))
                ledger.finish(a["attempt_id"], len(seeds), seeds, tried_seeds=seeds)

            self.assertTrue(ledger.campaign_done())
            status = ledger.status()
            self.assertEqual(status["completed"], 40)
            self.assertEqual(len(set(__import__("json").loads(status["jobs"][0]["accepted_seeds"]))), 40)

    def test_failed_attempt_requeues_remaining_with_new_seed_range(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "ledger.sqlite")
            ledger.add_slot(dict(slot_id="s", host="h", gpu=1, remote_root="/tmp/s"))
            ledger.add_job(dict(
                job_id="task.randomized", task="task", setting="randomized",
                target=3, chunk_size=3, seed_window=20,
            ))
            first = ledger.claim_next("s")
            self.assertEqual((first["seed_start"], first["seed_end"]), (0, 20))
            ledger.finish(first["attempt_id"], 1, [0], tried_seeds=[0, 1, 2], status="failed")
            second = ledger.claim_next("s")
            self.assertEqual(second["target"], 2)
            self.assertEqual(second["seed_start"], 20)
            self.assertEqual(second["skip_seeds"], [0, 1, 2])
            # The first attempt reserved three episode slots.  Its failed
            # rollout can be retried safely; the reserved range is retained so
            # concurrent result records never reuse an episode index.
            self.assertEqual(second["episode_offset"], 13)

    def test_skip_seeds_are_tried_not_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "ledger.sqlite")
            ledger.add_slot(dict(slot_id="s", host="h", gpu=1, remote_root="/tmp/s"))
            ledger.add_job(dict(
                job_id="task.clean", task="task", setting="clean", target=2,
                seed_start=2, accepted_seeds=[9], skip_seeds=[0, 1],
            ))
            first = ledger.claim_next("s")
            self.assertEqual(first["skip_seeds"], [0, 1])
            self.assertEqual(ledger.status()["jobs"][0]["completed"], 1)
            ledger.finish(first["attempt_id"], 1, [2], tried_seeds=[2])
            job = ledger.status()["jobs"][0]
            self.assertEqual(job["completed"], 2)
            self.assertEqual(__import__("json").loads(job["accepted_seeds"]), [2, 9])

    def test_candidate_seed_limit_marks_incomplete_job_exhausted(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "ledger.sqlite")
            ledger.add_slot(dict(slot_id="s", host="h", gpu=1, remote_root="/tmp/s"))
            ledger.add_job(dict(
                job_id="task.clean", task="task", setting="clean", target=2,
                chunk_size=1, seed_window=3, max_seed=4,
            ))
            first = ledger.claim_next("s")
            self.assertEqual((first["seed_start"], first["seed_end"]), (0, 3))
            ledger.finish(first["attempt_id"], 0, [], tried_seeds=[0, 1, 2], status="failed")
            second = ledger.claim_next("s")
            self.assertEqual((second["seed_start"], second["seed_end"]), (3, 5))
            ledger.finish(second["attempt_id"], 1, [3], tried_seeds=[3, 4], status="failed")
            self.assertIsNone(ledger.claim_next("s"))
            job = ledger.status()["jobs"][0]
            self.assertEqual(job["completed"], 1)
            self.assertEqual(job["status"], "exhausted")

    def test_successes_merge_by_accepted_seed(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "ledger.sqlite")
            ledger.add_slot(dict(slot_id="s", host="h", gpu=1, remote_root="/tmp/s"))
            ledger.add_job(dict(job_id="task.clean", task="task", setting="clean",
                                target=2, chunk_size=1, seed_window=10))
            first = ledger.claim_next("s")
            ledger.finish(first["attempt_id"], 1, [0], outcomes=[{"seed": 0, "success": 1}])
            second = ledger.claim_next("s")
            ledger.finish(second["attempt_id"], 1, [1], outcomes=[{"seed": 1, "success": 0}])
            job = ledger.status()["jobs"][0]
            self.assertEqual((job["completed"], job["successes"], job["status"]), (2, 1, "done"))


if __name__ == "__main__":
    unittest.main()
