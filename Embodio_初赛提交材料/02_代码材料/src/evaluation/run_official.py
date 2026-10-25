#!/usr/bin/env python3
"""Run the 50-task clean/randomized evaluation on one allocated GPU."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
TASKS = HERE.parent.parent / "Training" / "data" / "train_clean.txt"


def wait_for_server(port: int, timeout: float = 1200.0) -> None:
    import socket
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"evaluation server did not listen on {port}")


def launch_server(args: argparse.Namespace, output: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(
        RTC_CODE=str(HERE),
        RTC_MODEL_SOURCE=str(Path(args.source).resolve()),
        RTC_MODEL_ENV=str(Path(args.model_env).resolve()),
        RTC_DEPLOYMENT=str(Path(args.deployment).resolve()),
        RTC_JOB=str(output / "server"),
        QWEN3VL_PATH=str(Path(args.tokenizer).resolve()),
        CUDA_HOME=str(Path(args.cuda_home).resolve()),
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    if args.sim_install:
        env["RTC_INSTALL"] = str(Path(args.sim_install).resolve())
    log = (output / "server.log").open("w")
    cmd = [
        "bash", str(HERE / "RTC" / "run_server.sh"),
        "--deployment", env["RTC_DEPLOYMENT"], "--source", env["RTC_MODEL_SOURCE"],
        "--checkpoint", args.checkpoint, "--output", str(output / "server"),
        "--port", str(args.port), "--mode", "combined", "--beta", "10", "--alpha", "1", "--d", "0",
    ]
    process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    process._embodio_log = log  # type: ignore[attr-defined]
    wait_for_server(args.port)
    return process


def run_group(args: argparse.Namespace, task: str, setting: str, output: Path) -> None:
    env = os.environ.copy()
    env.update(
        ROBOTWIN_ROOT=str(Path(args.robotwin_root).resolve()),
        RTC_CODE=str(HERE),
        RTC_MODEL_SOURCE=str(Path(args.source).resolve()),
        RTC_MODEL_ENV=str(Path(args.model_env).resolve()),
        RTC_DEPLOYMENT=str(Path(args.deployment).resolve()),
        RTC_INSTALL=str(Path(args.sim_install).resolve()),
        RTC_JOB=str(output),
        CUDA_HOME=str(Path(args.cuda_home).resolve()),
        CUDA_VISIBLE_DEVICES=str(args.gpu),
    )
    env["PYTHONPATH"] = ":".join(filter(None, [str(HERE), env.get("PYTHONPATH", "")]))
    command = [
        str(Path(args.model_env) / "bin" / "python"), "-B", "-u", str(HERE / "official_group.py"),
        "--task", task, "--setting", setting, "--output", str(output),
        "--port", str(args.port), "--checkpoint", args.checkpoint,
        "--target", str(args.target), "--max-seed", str(args.max_seed), "--episode-offset", "0",
    ]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "worker.log").open("w") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"evaluation group failed: {task}/{setting}; see {output / 'worker.log'}")


def main(args: argparse.Namespace) -> None:
    output = Path(args.output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"use a new evaluation output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks or [line.split()[1] for line in TASKS.read_text().splitlines()]
    if len(tasks) != 50 or len(set(tasks)) != 50:
        raise ValueError("expected exactly the 50 official clean tasks")
    server = launch_server(args, output)
    rows = []
    try:
        for task in tasks:
            for setting in ("clean", "randomized"):
                group = output / "groups" / task / setting
                run_group(args, task, setting, group)
                for result_path in sorted(group.glob("[0-9][0-9][0-9][0-9][0-9].json")):
                    rows.append(json.loads(result_path.read_text()))
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=10)
        log = getattr(server, "_embodio_log", None)
        if log is not None:
            log.close()
    summary = {"checkpoint": args.checkpoint, "tasks": len(tasks), "target_per_cell": args.target,
               "episodes": len(rows), "successes": sum(int(row.get("success", 0)) for row in rows),
               "rows": rows}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin-root", required=True)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--model-env", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--cuda-home", required=True)
    parser.add_argument("--sim-install", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int, default=29101)
    parser.add_argument("--checkpoint", default="paired_control_16000")
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--max-seed", type=int, default=2000)
    parser.add_argument("--tasks", nargs="*")
    main(parser.parse_args())
