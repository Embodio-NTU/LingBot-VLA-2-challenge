"""Run a small same-GPU simulator-concurrency smoke test.

This is deliberately separate from the official campaign. It starts one policy
server and N independent official-group clients, then records stability,
valid episodes, wall time, and peak physical-GPU memory.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import statistics
import subprocess
import threading
import time
from pathlib import Path

from dynamic_daemon import wait_health


def gpu_sample(gpu: int) -> tuple[int, int]:
    try:
        p = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        for line in p.stdout.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if len(fields) != 2:
                continue
            try:
                return tuple(int(x) for x in fields)
            except ValueError:
                pass
        return 0, 0
    except Exception:
        return 0, 0


def main(args: argparse.Namespace) -> None:
    cfg = json.loads(Path(args.config).read_text())
    root = Path(cfg["remote_root"])
    root.mkdir(parents=True, exist_ok=True)
    (root / "groups").mkdir(exist_ok=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(cfg["gpu"]),
        RTC_CODE=cfg["code"],
        RTC_MODEL_SOURCE=cfg["source"],
        RTC_MODEL_ENV=cfg["model_env"],
        RTC_DEPLOYMENT=cfg["deployment"],
        QWEN3VL_PATH=cfg["tokenizer"],
        CUDA_HOME=cfg["cuda"],
        RTC_JOB=str(root),
        RTC_INSTALL=cfg["sim_install"],
        RTC_CHECKPOINT=cfg["checkpoint"],
        RTC_CHECKPOINT_LABEL=cfg.get("checkpoint_label", cfg["checkpoint"]),
    )
    server_out = root / "server"
    cmd = [
        "bash", str(Path(cfg["code"]) / "RTC/run_server.sh"),
        "--deployment", cfg["deployment"], "--source", cfg["source"],
        "--checkpoint", cfg["checkpoint"], "--output", str(server_out),
        "--port", str(cfg["port"]), "--mode", "combined", "--beta", "10",
        "--alpha", "1", "--d", "0",
    ]
    log = (root / "server.log").open("w")
    server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    peak_mem = 0
    peak_util = 0
    sample_stop = threading.Event()

    def sample() -> None:
        nonlocal peak_mem, peak_util
        while not sample_stop.wait(2):
            mem, util = gpu_sample(int(cfg["gpu"]))
            peak_mem = max(peak_mem, mem)
            peak_util = max(peak_util, util)

    sampler = threading.Thread(target=sample, daemon=True)
    try:
        wait_health(int(cfg["port"]), server)
        sampler.start()
        started = time.monotonic()

        def run_one(index: int) -> dict:
            episode_started = time.monotonic()
            out = root / "groups" / f"worker-{index}"
            out.mkdir(parents=True, exist_ok=True)
            group = [
                cfg["model_env"] + "/bin/python", "-B", "-u", cfg["group_script"],
                "--task", cfg["task"], "--setting", cfg["setting"],
                "--output", str(out), "--port", str(cfg["port"]),
                "--target", str(cfg.get("episodes_per_worker", 1)),
                "--max-seed", str(cfg.get("max_seed", 512)),
                "--seed-start", str(index * cfg.get("seed_window", 256)),
                "--seed-end", str((index + 1) * cfg.get("seed_window", 256)),
                "--episode-offset", str(10 + index * cfg.get("episodes_per_worker", 1)),
            ]
            child_env = dict(
                env,
                RTC_JOB=str(out),
                PYTHONPATH=cfg["code"] + ":" + cfg["source"] + ":" + cfg["deployment"] + "/scripts",
            )
            with (out / "worker.log").open("w") as child_log:
                child = subprocess.run(
                    ["bash", "-lc",
                     'source "$RTC_CODE/RTC/sim_env.sh"; exec "$CONDA_PREFIX/bin/python" -B -u '
                     + " ".join(__import__("shlex").quote(x) for x in group[3:])],
                    env=child_env, stdout=child_log, stderr=subprocess.STDOUT,
                    timeout=float(cfg.get("episode_timeout_s", 600)),
                )
            valid = 0
            for p in out.glob("[0-9][0-9][0-9][0-9][0-9].json"):
                try:
                    if json.loads(p.read_text()).get("status") == "valid":
                        valid += 1
                except Exception:
                    pass
            return {"index": index, "returncode": child.returncode, "valid": valid,
                    "target": int(cfg.get("episodes_per_worker", 1)),
                    "wall_time_s": time.monotonic() - episode_started, "output": str(out)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_one, range(args.workers)))
        wall = time.monotonic() - started
        runtime_errors = sum(len(list((Path(r["output"]) / "runtime-errors").glob("*.json"))) for r in results)
        invalid_screens = sum(len(list((Path(r["output"]) / "screening").glob("*.json"))) for r in results)
        worker_wall_times = [float(r["wall_time_s"]) for r in results]
        result = dict(
            status="stable" if all(r["returncode"] == 0 and r["valid"] == r["target"] for r in results)
            and runtime_errors == 0 else "failed",
            workers=args.workers, valid=sum(r["valid"] for r in results), results=results,
            wall_time_s=wall, episodes_per_hour=(sum(r["valid"] for r in results) / wall * 3600 if wall else 0),
            p95_worker_wall_time_s=(statistics.quantiles(worker_wall_times, n=20, method="inclusive")[18]
                                    if len(worker_wall_times) >= 2 else (worker_wall_times[0] if worker_wall_times else 0)),
            runtime_errors=runtime_errors, invalid_screens=invalid_screens,
            peak_memory_mib=peak_mem, peak_utilization=peak_util, gpu=cfg["gpu"],
            device=cfg.get("device"), started=time.time() - wall,
        )
    except BaseException as exc:
        result = dict(status="failed", workers=args.workers, valid=0, error=repr(exc),
                      peak_memory_mib=peak_mem, peak_utilization=peak_util)
        raise
    finally:
        sample_stop.set()
        if server.poll() is None:
            try:
                os.killpg(server.pid, signal.SIGTERM)
                server.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(server.pid, signal.SIGKILL)
                except Exception:
                    pass
        log.close()
        (root / "result.json").write_text(json.dumps(result, indent=2))
        (root / "done").write_text("done\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--workers", required=True, type=int)
    main(p.parse_args())
