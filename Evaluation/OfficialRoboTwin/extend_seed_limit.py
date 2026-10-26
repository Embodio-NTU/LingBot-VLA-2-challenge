"""Safely extend candidate-seed limits for a live campaign.

An official task counts expert-valid episodes, so a fixed candidate bound must
never turn an incomplete task into a terminal result merely because its first
seed window was sparse.  This tool updates the JSON used for a future resume
and the SQLite ledger used by the currently running scheduler in one command.
It changes no accepted results, leases, or remote outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from pathlib import Path


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    except BaseException:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
        raise


def extend_campaign(config_path: str | Path, max_seed: int) -> dict:
    if int(max_seed) < 1:
        raise ValueError("max_seed must be positive")
    config_file = Path(config_path)
    config = json.loads(config_file.read_text())
    jobs = config.get("jobs", [])
    changed_config = 0
    for job in jobs:
        if int(job.get("max_seed", 0)) < max_seed:
            job["max_seed"] = int(max_seed)
            changed_config += 1

    ledger_path = Path(config["ledger"])
    with sqlite3.connect(ledger_path, timeout=30) as db:
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            """SELECT COUNT(*) FROM jobs
               WHERE completed < target AND max_seed < ?""",
            (int(max_seed),),
        ).fetchone()
        changed_ledger = int(row[0])
        db.execute(
            """UPDATE jobs SET max_seed=?,
                   status=CASE WHEN completed < target THEN 'queued' ELSE status END
               WHERE completed < target AND max_seed < ?""",
            (int(max_seed), int(max_seed)),
        )
        db.commit()
    if changed_config:
        _write_json(config_file, config)
    return dict(config=str(config_file), ledger=str(ledger_path), max_seed=int(max_seed),
                config_jobs_changed=changed_config, ledger_jobs_changed=changed_ledger)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--max-seed", type=int, default=100000)
    args = parser.parse_args()
    print(json.dumps([extend_campaign(path, args.max_seed) for path in args.config], indent=2))


if __name__ == "__main__":
    main()
