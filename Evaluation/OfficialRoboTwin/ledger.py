"""Durable task/attempt ledger for the dynamic RoboTwin evaluator.

The ledger deliberately stores accepted expert-valid seeds.  A retry therefore
can be counted without silently double-counting a rollout that finished just as
an SSH connection failed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    setting TEXT NOT NULL,
    target INTEGER NOT NULL CHECK(target >= 0),
    completed INTEGER NOT NULL DEFAULT 0,
    successes INTEGER NOT NULL DEFAULT 0,
    accepted_seeds TEXT NOT NULL DEFAULT '[]',
    accepted_outcomes TEXT NOT NULL DEFAULT '{}',
    tried_seeds TEXT NOT NULL DEFAULT '[]',
    next_seed INTEGER NOT NULL DEFAULT 0,
    next_episode_index INTEGER NOT NULL DEFAULT 10,
    chunk_size INTEGER NOT NULL DEFAULT 10,
    seed_window INTEGER NOT NULL DEFAULT 256,
    max_seed INTEGER NOT NULL DEFAULT 100000,
    status TEXT NOT NULL DEFAULT 'queued',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS slots (
    slot_id TEXT PRIMARY KEY,
    host TEXT NOT NULL,
    gpu INTEGER NOT NULL,
    remote_root TEXT NOT NULL,
    max_workers INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'unknown',
    last_seen REAL
);
CREATE TABLE IF NOT EXISTS attempts (
    attempt_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    slot_id TEXT NOT NULL REFERENCES slots(slot_id),
    requested INTEGER NOT NULL,
    seed_start INTEGER NOT NULL,
    seed_end INTEGER NOT NULL,
    episode_offset INTEGER NOT NULL,
    output TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'assigned',
    valid INTEGER NOT NULL DEFAULT 0,
    successes INTEGER NOT NULL DEFAULT 0,
    outcomes TEXT NOT NULL DEFAULT '{}',
    accepted_seeds TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    assigned_at REAL NOT NULL,
    heartbeat REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS attempts_slot_state ON attempts(slot_id, status);
CREATE INDEX IF NOT EXISTS attempts_job_state ON attempts(job_id, status);
"""


def _now() -> float:
    return time.time()


class Ledger:
    """Small SQLite-backed coordinator state machine.

    Every mutating operation uses ``BEGIN IMMEDIATE``.  This is enough for one
    scheduler process and also makes accidental concurrent status writers safe.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Add fields introduced after an early development ledger."""
        fields = {
            "jobs": {
                "tried_seeds": "TEXT NOT NULL DEFAULT '[]'",
                "successes": "INTEGER NOT NULL DEFAULT 0",
                "accepted_outcomes": "TEXT NOT NULL DEFAULT '{}'",
                "next_seed": "INTEGER NOT NULL DEFAULT 0",
                "next_episode_index": "INTEGER NOT NULL DEFAULT 10",
                "seed_window": "INTEGER NOT NULL DEFAULT 256",
                "max_seed": "INTEGER NOT NULL DEFAULT 100000",
            },
            "attempts": {
                "seed_start": "INTEGER NOT NULL DEFAULT 0",
                "seed_end": "INTEGER NOT NULL DEFAULT 256",
                "episode_offset": "INTEGER NOT NULL DEFAULT 10",
                "successes": "INTEGER NOT NULL DEFAULT 0",
                "outcomes": "TEXT NOT NULL DEFAULT '{}'",
            },
        }
        for table, additions in fields.items():
            present = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            for name, typ in additions.items():
                if name not in present:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _begin(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    @staticmethod
    def _seeds(value: str | list[int] | tuple[int, ...] | None) -> list[int]:
        if value is None:
            return []
        if isinstance(value, str):
            value = json.loads(value)
        return sorted({int(x) for x in value})

    def add_slot(self, slot: dict) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO slots(slot_id,host,gpu,remote_root,max_workers)
                   VALUES(?,?,?,?,?) ON CONFLICT(slot_id) DO UPDATE SET
                   host=excluded.host,gpu=excluded.gpu,remote_root=excluded.remote_root,
                   max_workers=excluded.max_workers""",
                (slot["slot_id"], slot["host"], int(slot["gpu"]), slot["remote_root"],
                 int(slot.get("max_workers", 1))),
            )
            self._conn.commit()

    def add_job(self, job: dict) -> None:
        accepted = self._seeds(job.get("accepted_seeds", []))
        tried = self._seeds(job.get("tried_seeds", job.get("skip_seeds", accepted)))
        target = int(job["target"])
        completed = min(max(int(job.get("completed", len(accepted))), len(accepted)), target)
        status = "done" if completed >= target else "queued"
        with self._lock:
            self._conn.execute(
                """INSERT INTO jobs(job_id,task,setting,target,completed,accepted_seeds,tried_seeds,
                   next_seed,next_episode_index,chunk_size,seed_window,max_seed,status,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(job_id) DO UPDATE SET task=excluded.task,
                   setting=excluded.setting,target=excluded.target,
                   chunk_size=excluded.chunk_size,max_seed=excluded.max_seed""",
                (job["job_id"], job["task"], job["setting"], target, completed,
                 json.dumps(accepted), json.dumps(tried), int(job.get("seed_start", 0)),
                 int(job.get("episode_offset", 10)), int(job.get("chunk_size", 10)),
                 int(job.get("seed_window", 256)), int(job.get("max_seed", 100000)), status, _now()),
            )
            self._conn.commit()

    def _row_assignment(self, row: sqlite3.Row, slot: sqlite3.Row, requested: int) -> dict:
        tried = self._seeds(row["tried_seeds"])
        seed_start = int(row["next_seed"])
        seed_end = min(
            seed_start + int(row["seed_window"] if "seed_window" in row.keys() else row["chunk_size"] * 16),
            int(row["max_seed"]) + 1,
        )
        attempt_id = f"{row['job_id']}-{uuid.uuid4().hex[:12]}"
        output = f"{slot['remote_root'].rstrip('/')}/jobs/{row['job_id']}/{attempt_id}"
        return {
            "attempt_id": attempt_id,
            "job_id": row["job_id"],
            "task": row["task"],
            "setting": row["setting"],
            "target": requested,
            "skip_seeds": tried,
            "seed_start": seed_start,
            "seed_end": seed_end,
            "max_seed": int(row["max_seed"]),
            "episode_offset": int(row["next_episode_index"]),
            "output": output,
            "slot_id": slot["slot_id"],
        }

    def claim_next(self, slot_id: str) -> dict | None:
        """Atomically reserve one unfinished job for a slot."""
        with self._lock:
            self._begin()
            try:
                slot = self._conn.execute("SELECT * FROM slots WHERE slot_id=?", (slot_id,)).fetchone()
                if slot is None:
                    raise KeyError(slot_id)
                self._conn.execute(
                    """UPDATE jobs SET status='exhausted' WHERE completed < target
                       AND next_seed > max_seed AND NOT EXISTS (
                         SELECT 1 FROM attempts a WHERE a.job_id=jobs.job_id
                         AND a.status IN ('assigned','running'))"""
                )
                row = self._conn.execute(
                    """SELECT j.*, COALESCE((SELECT SUM(a.requested) FROM attempts a
                         WHERE a.job_id=j.job_id AND a.status IN ('assigned','running')),0) reserved
                       FROM jobs j WHERE j.next_seed <= j.max_seed
                         AND j.completed + COALESCE((SELECT SUM(a.requested) FROM attempts a
                         WHERE a.job_id=j.job_id AND a.status IN ('assigned','running')),0) < j.target
                       ORDER BY (j.target-j.completed) DESC, j.job_id LIMIT 1"""
                ).fetchone()
                if row is None:
                    self._conn.commit()
                    return None
                remaining = int(row["target"] - row["completed"] - row["reserved"])
                requested = min(int(row["chunk_size"]), remaining)
                a = self._row_assignment(row, slot, requested)
                now = _now()
                self._conn.execute(
                    """INSERT INTO attempts(attempt_id,job_id,slot_id,requested,seed_start,seed_end,
                       episode_offset,output,assigned_at,heartbeat) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (a["attempt_id"], a["job_id"], slot_id, a["target"], a["seed_start"],
                     a["seed_end"], a["episode_offset"], a["output"], now, now),
                )
                self._conn.execute("UPDATE jobs SET next_seed=?,next_episode_index=? WHERE job_id=?",
                                   (a["seed_end"], a["episode_offset"] + a["target"], a["job_id"]))
                self._conn.execute("UPDATE jobs SET status='assigned' WHERE job_id=?", (a["job_id"],))
                self._conn.commit()
                return a
            except Exception:
                self._conn.rollback()
                raise

    def attempts_for_slot(self, slot_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM attempts WHERE slot_id=? AND status IN ('assigned','running') ORDER BY assigned_at",
                (slot_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def known_results(self) -> set[str]:
        with self._lock:
            return {r[0] for r in self._conn.execute("SELECT attempt_id FROM attempts WHERE status IN ('done','failed')")}

    def heartbeat(self, attempt_id: str, status: str = "running") -> None:
        with self._lock:
            self._conn.execute("UPDATE attempts SET heartbeat=?,status=? WHERE attempt_id=?", (_now(), status, attempt_id))
            self._conn.commit()

    def finish(self, attempt_id: str, valid: int, seeds: list[int], *, outcomes: list[dict] | None = None,
               tried_seeds: list[int] | None = None,
               status: str = "done", error: str | None = None) -> dict:
        """Merge a result, de-duplicating seeds, and release the job lease."""
        with self._lock:
            self._begin()
            try:
                attempt = self._conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
                if attempt is None:
                    raise KeyError(attempt_id)
                job = self._conn.execute("SELECT * FROM jobs WHERE job_id=?", (attempt["job_id"],)).fetchone()
                old = set(self._seeds(job["accepted_seeds"]))
                fresh = sorted(set(int(x) for x in seeds) - old)
                old_outcomes = {int(k): int(v) for k, v in json.loads(job["accepted_outcomes"]).items()}
                result_outcomes = {int(item["seed"]): int(bool(item.get("success", 0)))
                                   for item in (outcomes or []) if "seed" in item}
                for seed in fresh:
                    old_outcomes[seed] = result_outcomes.get(seed, 0)
                old_tried = set(self._seeds(job["tried_seeds"]))
                tried = old_tried | set(int(x) for x in (tried_seeds if tried_seeds is not None else seeds))
                completed = min(job["target"], int(job["completed"]) + len(fresh))
                successes = sum(old_outcomes.values())
                final_status = "done" if completed >= job["target"] else "queued"
                self._conn.execute(
                    """UPDATE attempts SET status=?,valid=?,successes=?,outcomes=?,accepted_seeds=?,error=?,
                       heartbeat=?,finished_at=? WHERE attempt_id=?""",
                    (status, int(valid), sum(result_outcomes.get(seed, 0) for seed in seeds),
                     json.dumps({str(k): v for k, v in result_outcomes.items()}),
                     json.dumps(fresh), error, _now(), _now(), attempt_id),
                )
                self._conn.execute(
                    "UPDATE jobs SET completed=?,successes=?,accepted_seeds=?,accepted_outcomes=?,tried_seeds=?,status=? WHERE job_id=?",
                    (completed, successes, json.dumps(sorted(old | set(fresh))),
                     json.dumps({str(k): v for k, v in sorted(old_outcomes.items())}),
                     json.dumps(sorted(tried)), final_status, job["job_id"]),
                )
                self._conn.commit()
                return {"job_id": job["job_id"], "completed": completed, "target": job["target"],
                        "new_seeds": fresh, "successes": successes, "status": final_status}
            except Exception:
                self._conn.rollback()
                raise

    def abandon(self, attempt_id: str, error: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE attempts SET status='stale',error=?,finished_at=? WHERE attempt_id=?", (error, _now(), attempt_id))
            self._conn.commit()

    def recover_stale(self, timeout_s: float) -> list[str]:
        cutoff = _now() - timeout_s
        with self._lock:
            rows = self._conn.execute(
                "SELECT attempt_id FROM attempts WHERE status IN ('assigned','running') AND heartbeat < ?", (cutoff,)
            ).fetchall()
            for row in rows:
                self._conn.execute("UPDATE attempts SET status='stale',error=?,finished_at=? WHERE attempt_id=?",
                                   (f"lease timeout after {timeout_s}s", _now(), row["attempt_id"]))
            if rows:
                self._conn.commit()
            return [r["attempt_id"] for r in rows]

    def campaign_done(self) -> bool:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM jobs WHERE completed < target").fetchone()[0] == 0

    def status(self) -> dict:
        with self._lock:
            jobs = [dict(r) for r in self._conn.execute("SELECT * FROM jobs ORDER BY job_id")]
            attempts = [dict(r) for r in self._conn.execute("SELECT * FROM attempts ORDER BY assigned_at")]
            slots = [dict(r) for r in self._conn.execute("SELECT * FROM slots ORDER BY slot_id")]
            return {"jobs": jobs, "attempts": attempts, "slots": slots,
                    "completed": sum(j["completed"] for j in jobs),
                    "target": sum(j["target"] for j in jobs)}
