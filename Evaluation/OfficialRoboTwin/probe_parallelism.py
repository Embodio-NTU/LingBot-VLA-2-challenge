"""Launch isolated one-vs-two simulator-client probes on idle remote GPUs."""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import shlex
import subprocess
import time


HERE = pathlib.Path(__file__).resolve().parent


def ssh(host: str, command: str, timeout: int = 30) -> str:
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
         "bash -lc " + shlex.quote(command)],
        capture_output=True, text=True, timeout=timeout, check=True,
    )
    return p.stdout


def probe_one(spec: dict, count: int, args: argparse.Namespace) -> dict:
    host, gpu = spec["host"], int(spec["gpu"])
    safe = host.replace("-", "_")
    root = f"/var/tmp/lingbot-dynamic-probe-{args.stamp}-{safe}-g{gpu}-n{count}"
    unit = f"lingbot-dynamic-probe-{args.stamp.lower()}-{safe}-g{gpu}-n{count}"
    try:
        observed = ssh(host, "hostname").strip()
        if spec.get("hostname") and observed != spec["hostname"]:
            raise RuntimeError(f"hostname mismatch {observed} != {spec['hostname']}")
        usage = ssh(host, f"nvidia-smi -i {gpu} --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits")
        parsed = None
        for line in usage.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if len(fields) != 2:
                continue
            try:
                parsed = tuple(int(x) for x in fields)
                break
            except ValueError:
                continue
        if parsed is None:
            raise RuntimeError(f"could not parse nvidia-smi idle check: {usage[-500:]!r}")
        mem, util = parsed
        if mem > args.max_memory_mb or util > args.max_utilization:
            raise RuntimeError(f"GPU not idle: {mem} MiB, {util}%")
        ssh(host, f"mkdir -p {shlex.quote(root)}")
        files = [HERE / "probe_runner.py", HERE / "dynamic_daemon.py", HERE / "official_group.py"]
        for f in files:
            subprocess.run(["scp", "-q", str(f), f"{host}:{root}/{f.name}"], check=True)
        cfg = dict(spec)
        cfg.update(
            remote_root=root,
            group_script=f"{root}/official_group.py",
            checkpoint=args.checkpoint,
            task=args.task,
            setting=args.setting,
            episodes_per_worker=args.episodes_per_worker,
            port=args.port_base + gpu + count * 100,
            seed_window=args.seed_window,
            episode_timeout_s=args.episode_timeout_s,
            device=spec.get("device"),
        )
        cfg_path = pathlib.Path(args.local_output) / f"{safe}-g{gpu}-n{count}.config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))
        subprocess.run(["scp", "-q", str(cfg_path), f"{host}:{root}/config.json"], check=True)
        command = [
            "systemd-run", "--user", f"--unit={unit}", "--property=KillMode=control-group",
            "--property=Restart=no", "--property=StandardOutput=append:" + root + "/probe.log",
            "--property=StandardError=append:" + root + "/probe.log",
            "/usr/bin/python3", "-B", "-u", f"{root}/probe_runner.py",
            "--config", f"{root}/config.json", "--workers", str(count),
        ]
        ssh(host, shlex.join(command))
        deadline = time.monotonic() + args.timeout_s
        while time.monotonic() < deadline:
            try:
                ssh(host, f"test -f {shlex.quote(root)}/done", timeout=15)
                break
            except Exception:
                time.sleep(5)
        else:
            raise TimeoutError(f"probe timeout after {args.timeout_s}s")
        result = json.loads(ssh(host, f"cat {shlex.quote(root)}/result.json", timeout=20))
        result.update(host=host, gpu=gpu, workers=count, root=root, unit=unit)
        return result
    except Exception as exc:
        return {"status": "failed", "host": host, "gpu": gpu, "workers": count,
                "root": root, "unit": unit, "error": repr(exc)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--host", help="limit probes to one configured SSH host")
    p.add_argument("--counts", default="1,2")
    p.add_argument("--task", default="adjust_bottle")
    p.add_argument("--setting", choices=["clean", "randomized"], default="clean")
    p.add_argument("--checkpoint", default="paired_control_16000")
    p.add_argument("--stamp", default=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower())
    p.add_argument("--port-base", type=int, default=46300)
    p.add_argument("--seed-window", type=int, default=256)
    p.add_argument("--episode-timeout-s", type=float, default=900)
    p.add_argument("--episodes-per-worker", type=int, default=1)
    p.add_argument("--timeout-s", type=float, default=1800)
    p.add_argument("--max-memory-mb", type=int, default=100)
    p.add_argument("--max-utilization", type=int, default=10)
    args = p.parse_args()
    args.local_output = str(pathlib.Path(args.output).resolve())
    pathlib.Path(args.local_output).mkdir(parents=True, exist_ok=True)
    devices = json.loads(pathlib.Path(args.manifest).read_text())["devices"]
    if args.host:
        devices = [d for d in devices if d["host"] == args.host]
    if not devices:
        raise ValueError(f"no devices selected for host {args.host!r}")
    counts = [int(x) for x in args.counts.split(",") if x.strip()]
    if not counts or any(n < 1 for n in counts):
        raise ValueError("worker counts must be positive integers")
    results = []
    for device in devices:
        # Compare worker counts serially on a device so a 1-client and 2-client
        # test never compete for the same GPU at the same time.
        for count in counts:
            results.append(probe_one(device, count, args))
    pathlib.Path(args.local_output, "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
