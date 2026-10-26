#!/usr/bin/env python3
"""Run the 50-task clean/randomized evaluation on one allocated GPU."""
from __future__ import annotations

import argparse
import json
import os
import signal
import shlex
import shutil
import subprocess
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
TASKS = HERE.parent / "Training" / "data" / "train_clean.txt"


def wait_for_server(port: int, process: subprocess.Popen | None = None,
                    timeout: float = 1200.0) -> None:
    import urllib.request
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"evaluation server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1):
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
        RTC_JOB=str(output / "runtime"),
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
    try:
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    except BaseException:
        log.close()
        raise
    process._embodio_log = log  # type: ignore[attr-defined]
    try:
        wait_for_server(args.port, process, timeout=args.server_timeout)
    except BaseException:
        stop_server(process)
        raise
    return process


def stop_server(server: subprocess.Popen) -> None:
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
    expected_root = Path(args.sim_install).resolve() / "RoboTwin"
    if Path(args.robotwin_root).resolve() != expected_root:
        raise ValueError(f"--robotwin-root must equal {expected_root} for the selected simulator install")
    # deploy.websocket_client_policy lives in the assembled model source.
    env["PYTHONPATH"] = os.pathsep.join((str(HERE), str(Path(args.source).resolve())))
    command = [
        "-B", "-u", str(HERE / "official_group.py"),
        "--task", task, "--setting", setting, "--output", str(output),
        "--port", str(args.port), "--checkpoint", args.checkpoint,
        "--target", str(args.target), "--max-seed", str(args.max_seed), "--episode-offset", "0",
    ]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "worker.log").open("w") as log:
        # The simulator environment owns RoboTwin's Python path, Vulkan and
        # runtime libraries. The policy server remains in MODEL_ENV.
        shell = (
            'source "$RTC_CODE/RTC/sim_env.sh"; '
            'exec "$CONDA_PREFIX/bin/python" ' + shlex.join(command)
        )
        result = subprocess.run(["bash", "-c", shell], env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"evaluation group failed: {task}/{setting}; see {output / 'worker.log'}")


def main(args: argparse.Namespace) -> None:
    import socket
    official_tasks = [line.split()[1] for line in TASKS.read_text().splitlines() if line.strip()]
    tasks = args.tasks or official_tasks
    if len(official_tasks) != 50 or len(set(tasks)) != len(tasks) or not set(tasks) <= set(official_tasks):
        raise ValueError("tasks must be unique names from the 50-task clean list")
    if args.target <= 0 or args.max_seed < args.target - 1:
        raise ValueError("target must be positive and max-seed must allow at least target candidates")
    if not 0 < args.port < 65536 or args.server_timeout <= 0:
        raise ValueError("invalid port or server timeout")
    if Path(args.checkpoint).name != args.checkpoint:
        raise ValueError("checkpoint label must be a directory basename")
    if len(set(args.settings)) != len(args.settings):
        raise ValueError("settings must be unique")
    from RTC.verify_checkpoint import verify_checkpoint
    checkpoint_dir = (Path(args.checkpoint_dir) if args.checkpoint_dir else
                      Path(args.deployment) / "models" / args.checkpoint).resolve()
    verify_checkpoint(checkpoint_dir)
    expected_root = Path(args.sim_install).resolve() / "RoboTwin"
    if Path(args.robotwin_root).resolve() != expected_root:
        raise ValueError(f"--robotwin-root must equal {expected_root}")
    # Refuse a listener owned by another job before starting a model process.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    output = Path(args.output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"use a new evaluation output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if not args.source:
        from prepare_source import prepare_source
        args.source = str(prepare_source(output / "source"))
    if args.checkpoint_dir:
        deployment = output / "deployment"
        shutil.copytree(args.deployment, deployment, ignore=shutil.ignore_patterns("models", "__pycache__"))
        (deployment / "models").mkdir()
        (deployment / "models" / args.checkpoint).symlink_to(checkpoint_dir, target_is_directory=True)
        args.deployment = str(deployment)
    server = launch_server(args, output)
    rows = []
    try:
        for task in tasks:
            for setting in args.settings:
                group = output / "groups" / task / setting
                run_group(args, task, setting, group)
                cell = [json.loads(p.read_text()) for p in sorted(group.glob("[0-9][0-9][0-9][0-9][0-9].json"))]
                if (len(cell) != args.target or len({r["seed"] for r in cell}) != args.target
                        or any(r.get("status") != "valid" or r["task"] != task
                               or r["setting"] != setting or r["checkpoint"] != args.checkpoint
                               or r["success"] not in (0, 1) for r in cell)):
                    raise ValueError(f"incomplete or inconsistent results: {task}/{setting}")
                rows.extend(cell)
    finally:
        stop_server(server)
    summary = {"checkpoint": args.checkpoint, "tasks": len(tasks), "target_per_cell": args.target,
               "episodes": len(rows), "successes": sum(int(row.get("success", 0)) for row in rows),
               "rows": rows}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if set(tasks) == set(official_tasks) and set(args.settings) == {"clean", "randomized"} and args.target == 100:
        result = {"schema_version": 1, "team_id": "1385359", "results": {}}
        for setting in args.settings:
            result["results"][setting] = {}
            for task in official_tasks:
                cell = [row for row in rows if row["task"] == task and row["setting"] == setting]
                if len(cell) != 100 or len({row["seed"] for row in cell}) != 100:
                    raise ValueError(f"incomplete or duplicate results: {task}/{setting}")
                result["results"][setting][task] = {"attempts": 100, "successes": sum(int(r["success"]) for r in cell)}
        (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin-root", required=True)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--source", help="optional prebuilt model source; otherwise assemble from this package")
    parser.add_argument("--checkpoint-dir", help="verified export directory; mapped into an isolated deployment")
    parser.add_argument("--model-env", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--cuda-home", required=True)
    parser.add_argument("--sim-install", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int, default=29101)
    parser.add_argument("--server-timeout", type=float, default=1200)
    parser.add_argument("--checkpoint", default="paired_control_16000")
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--max-seed", type=int, default=2000)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--settings", nargs="+", choices=("clean", "randomized"), default=["clean", "randomized"])
    main(parser.parse_args())
