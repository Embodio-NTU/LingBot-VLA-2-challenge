#!/usr/bin/env python3
"""Read-only task scoreboard from existing append6 evaluation receipts.

No network, allocations, process changes, writes, or backup work. Only valid
policy outcomes enter the denominator; unavailable evidence stays unknown.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import time
from retry_evidence import CATEGORIES, retry_category, needs_causal_review
from reviewed_resume import reviewed


def read_json(path):
    try:
        return json.loads(path.read_text()), None
    except (OSError, ValueError) as exc:
        return None, f"{path.name}: {type(exc).__name__}"


def scoreboard(run_dir, stale_after=180, now=None):
    now = time.time() if now is None else now
    manifest, error = read_json(run_dir / "shard_manifest.json")
    if error:
        raise RuntimeError(f"Cannot read task manifest: {error}")
    master, error = read_json(run_dir / "selection.json")
    if error:
        raise RuntimeError(f"Cannot read original task plan: {error}")
    task_order = master["tasks"]
    assigned = [task for batch in manifest["shards"] for task in batch["tasks"]]
    if len(task_order) != 50 or len(assigned) != 50 or set(assigned) != set(task_order):
        raise ValueError("Task manifest must contain exactly 50 distinct tasks")
    workers = {batch: worker for worker, batches in manifest["worker_batches"].items() for batch in batches}
    rows, sources, warnings = {}, [], []
    for batch in manifest["shards"]:
        batch_id = batch["shard_id"]
        live_path = run_dir / f"results_backups/shard{batch_id}/live_status.json"
        live, live_error = read_json(live_path)
        supervisor_path = run_dir / f"supervisor_shard{batch_id}.json"
        supervisor, supervisor_error = read_json(supervisor_path)
        supervisor = supervisor or {}
        expected_pending = (batch.get("status") == "PENDING_ON_EXISTING_WORKER"
                            and not supervisor_path.exists()
                            and not (run_dir / f"supervisor_shard{batch_id}.pid").exists()
                            and not live_path.exists())
        summary = live.get("summary") if live else None
        fetched = live.get("observed_unix") if live else None
        age = max(0, now - fetched) if isinstance(fetched, (int, float)) else None
        terminal = bool(summary and summary.get("status") == "COMPLETE")
        stale = bool(not terminal and age is not None and age > stale_after)
        source = {"batch": batch_id, "worker": workers[batch_id], "path": str(live_path),
                  "fetched_unix": fetched, "age_s": age, "stale": stale,
                  "controller_update": summary.get("updated_utc") if summary else None,
                  "state": summary.get("status") if summary else ("PENDING" if expected_pending else "NO_DATA"),
                  "archives_committed": live.get("latest_archives_committed") if live else None}
        sources.append(source)
        if stale:
            warnings.append(f"Batch {batch_id}: snapshot is {age:.0f}s old; showing last known counts, not live worker health.")
        if "RETRY" in supervisor.get("status", "") or supervisor.get("consecutive_monitor_errors", 0):
            warnings.append(f"Batch {batch_id}: backup supervisor reports a read/backup error; worker reachability is unconfirmed.")
        if not summary:
            if not expected_pending:
                warnings.append(f"Batch {batch_id}: no readable controller evidence ({live_error or 'summary unavailable'}); counts are unknown.")
            for task in batch["tasks"]:
                rows[task] = {"task": task, "successes": 0 if expected_pending else None,
                              "completed": 0 if expected_pending else None, "target": 10,
                              "simulator_replacements": 0 if expected_pending else None,
                              "runtime_errors": 0 if expected_pending else None,
                              "retry_breakdown": {k: 0 if expected_pending else None for k in CATEGORIES},
                              "causal_review": 0 if expected_pending else None,
                              "status": "PENDING" if expected_pending else "NO DATA",
                              "worker": workers[batch_id], "batch": batch_id, "stale": False}
            continue
        if (summary.get("depth_source") != "simulator_ground_truth" or summary.get("checkpoint_step") != 500 or summary.get("shard_id") != batch_id
                or summary.get("adapter_sha256") != manifest["adapter_sha256"]
                or summary.get("global_selection_sha256") != manifest["global_selection_sha256"]):
            raise ValueError(f"Batch {batch_id}: checkpoint/plan identity mismatch; refusing mixed results")
        attempts = summary.get("attempts", [])
        valid = [a for a in attempts if a.get("classification") == "valid"]
        keys = [(a["task"], a["task_episode"]) for a in valid]
        if len(keys) != len(set(keys)) or any(task not in batch["tasks"] for task, _ in keys):
            raise ValueError(f"Batch {batch_id}: duplicate or unassigned valid episode")
        if len(valid) != summary["completed_valid"] or sum(bool(a["success"]) for a in valid) != summary["successes"]:
            raise ValueError(f"Batch {batch_id}: raw attempts disagree with summary totals")
        counts = {task: [a for a in valid if a["task"] == task] for task in batch["tasks"]}
        first_unfinished = next((task for task in batch["tasks"] if len(counts[task]) < 10), None)
        active_task = (summary.get("active") or {}).get("task") or first_unfinished
        blocked = summary["status"] in ("BLOCKED", "PAUSED_DEADLINE")
        if blocked:
            warnings.append(f"Batch {batch_id}: controller is {summary['status']}; future tasks are not progressing.")
        for task in batch["tasks"]:
            n = len(counts[task]); k = sum(bool(a["success"]) for a in counts[task])
            if n > 10:
                raise ValueError(f"{task}: more than 10 valid episodes")
            declared = summary["per_task"][task]
            if declared["completed_valid"] != n or declared["successes"] != k:
                raise ValueError(f"{task}: raw outcomes disagree with per-task summary")
            status = "COMPLETE" if n == 10 else ("BLOCKED" if blocked and task == active_task else
                      "RUNNING" if summary["status"] == "RUNNING" and task == active_task else "PENDING")
            own = [a for a in attempts if a["task"] == task]
            breakdown = {name: sum(retry_category(a) == name for a in own) for name in CATEGORIES}
            review = sum(needs_causal_review(a) and not reviewed(a, summary.get("runtime_error_reviews", {})) for a in own)
            if review:
                warnings.append(f"{task}: {review} failed attempt(s) require causal review; do not assume an exogenous simulator failure.")
            rows[task] = {"retry_breakdown": breakdown, "causal_review": review, "task": task, "successes": k, "completed": n, "target": 10,
                          "simulator_replacements": sum(a.get("classification") == "simulator_rejection" for a in own),
                          "runtime_errors": sum(a.get("classification") == "runtime_error" for a in own),
                          "status": status, "worker": workers[batch_id], "batch": batch_id, "stale": stale}
    result = [rows[task] for task in task_order]
    known = [r for r in result if r["completed"] is not None]
    return {"generated_utc": dt.datetime.fromtimestamp(now, dt.timezone.utc).isoformat(),
            "checkpoint_step": 500, "successes": sum(r["successes"] for r in known),
            "completed": sum(r["completed"] for r in known), "target": 500,
            "unknown_tasks": len(result) - len(known),
            "simulator_replacements": sum(r["simulator_replacements"] for r in known),
            "runtime_errors": sum(r["runtime_errors"] for r in known),
            "retry_breakdown": {name: sum(r["retry_breakdown"][name] for r in known) for name in CATEGORIES},
            "causal_review": sum(r["causal_review"] for r in known),
            "tasks": result, "sources": sources, "warnings": warnings}


def render(data):
    lines = [f"Checkpoint 500 | SIMULATOR GT DEPTH | randomized/unseen C2R | {data['generated_utc']}",
             "Success = successes/completed VALID episodes. Pending episodes are not failures.", "",
             f"{'Task':29} {'Success':>9} {'Target':>6} {'Unstable':>8} {'Expert':>6} {'Reset':>5} {'Run err':>7} {'Other':>5} {'Worker':>6}  Status",
             "-" * 114]
    for r in data["tasks"]:
        fraction = "?/?" if r["completed"] is None else f"{r['successes']}/{r['completed']}"
        detail = ["?" if r["retry_breakdown"][name] is None else str(r["retry_breakdown"][name]) for name in ("unstable_scene", "expert_rejection", "second_reset", "other_rejection")]
        err = "?" if r["runtime_errors"] is None else str(r["runtime_errors"])
        lines.append(f"{r['task']:29} {fraction:>9} {r['target']:>6} {detail[0]:>8} {detail[1]:>6} {detail[2]:>5} {err:>7} {detail[3]:>5} {r['worker']:>6}  {r['status']}{' [STALE]' if r['stale'] else ''}")
    label = "KNOWN SUBTOTAL" if data["unknown_tasks"] else "OVERALL"
    rate = f" ({100 * data['successes'] / data['completed']:.1f}%)" if data["completed"] else " (no valid outcomes yet)"
    lines += ["", f"{label}: {data['successes']}/{data['completed']} successes{rate}; completed {data['completed']}/500.",
              f"Simulator rejections/replacements: {data['simulator_replacements']} | Runtime errors: {data['runtime_errors']} | Unknown tasks: {data['unknown_tasks']}",
              f"Retry breakdown: unstable scene={data['retry_breakdown']['unstable_scene']}, expert precheck={data['retry_breakdown']['expert_rejection']}, second reset={data['retry_breakdown']['second_reset']}, other={data['retry_breakdown']['other_rejection']}; causal review={data['causal_review']}.",
              "Unstable/Expert/Reset occur before policy actions; Run err includes actual exceptions, crashes, timeouts or ambiguous failures.",
              "Other is an unclassified recorded rejection requiring inspection; it is not assumed to be an infrastructure bug.",
              "The partial task mix is not the final 50-task success rate.", "", "Sources (existing local backup snapshots; this command does not contact Colab):"]
    for s in data["sources"]:
        if s["fetched_unix"] is None:
            lines.append(f"  Batch {s['batch']} / worker {s['worker']}: {s['state']}; no runtime snapshot yet.")
        else:
            timestamp = dt.datetime.fromtimestamp(s["fetched_unix"], dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            age = "final snapshot" if s["state"] == "COMPLETE" else f"age {s['age_s']:.0f}s"
            lines.append(f"  Batch {s['batch']} / worker {s['worker']}: fetched {timestamp} ({age}); controller {s['controller_update']}; backups committed={s['archives_committed']}.")
    lines.extend("WARNING: " + warning for warning in data["warnings"])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--watch", nargs="?", type=float, const=60, metavar="SECONDS", help="refresh local receipts; default 60 seconds")
    p.add_argument("--stale-after", type=float, default=180, metavar="SECONDS")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if a.watch is not None and a.watch < 5:
        p.error("--watch must be at least 5 seconds")
    try:
        while True:
            try:
                data = scoreboard(a.run_dir, a.stale_after)
                output = json.dumps(data, indent=2) if a.json else render(data)
                code = 0
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                output = f"ERROR: {exc}. No replacement zero counts were generated."
                code = 1
            if a.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(output, flush=True)
            if a.watch is None:
                return code
            time.sleep(a.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
