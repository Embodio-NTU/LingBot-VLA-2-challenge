"""One remote GPU slot: keep one policy server and run assigned groups.

Assignments arrive as atomically renamed JSON files in ``mailbox/``.  Multiple
group processes may share one policy server when the slot profile says so;
the central scheduler controls that number.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path


DEFAULT_AUTO_WORKER_CAP = 5
DAEMON_PROTOCOL_VERSION = 2


def resolve_worker_cap(value: int | str | None, *, auto_cap: int = DEFAULT_AUTO_WORKER_CAP,
                       default: int = 1) -> tuple[int, str]:
    """Return a finite worker cap and the policy used to obtain it.

    ``auto`` is deliberately a cap, rather than an unbounded request.  The
    live VRAM calculation below still decides the number of workers admitted
    at this instant; the cap only prevents a faulty or unusually large GPU
    from spawning an accidental process storm.  Keeping the cap finite also
    makes a campaign reproducible when it is resumed on a different device.
    """
    raw = value
    if raw is None:
        return max(0, int(default)), "fixed"
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        cap = int(auto_cap)
        if cap < 1:
            raise ValueError(f"auto worker cap must be >= 1, got {cap}")
        return cap, "memory-auto"
    try:
        cap = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"worker cap must be a positive integer or 'auto', got {raw!r}") from exc
    if cap < 1:
        raise ValueError(f"worker cap must be >= 1, got {cap}")
    return cap, "memory-capped"


def pending_launch_count(capacity: int, active_workers: int, pending_workers: int) -> int:
    """Return how many already-assigned mailbox entries can start now.

    Pending entries are queued work waiting to become active, so they must be
    limited by the remaining active capacity, not subtracted from it.
    """
    room = max(0, int(capacity) - max(0, int(active_workers)))
    return min(room, max(0, int(pending_workers)))


def estimate_worker_capacity(
    total_mb: int,
    used_mb: int,
    active_workers: int,
    max_workers: int | str,
    memory_per_worker_mb: int,
    memory_reserve_mb: int,
    auto_worker_cap: int = DEFAULT_AUTO_WORKER_CAP,
) -> int:
    """Estimate safe total slots from live free VRAM and active clients.

    Active clients are already reflected in ``used_mb``. Add them back after
    estimating how many additional clients fit in the current free memory.
    If the memory query is invalid, permit existing clients to finish but do
    not launch another one.
    """
    active = max(0, int(active_workers))
    limit, _ = resolve_worker_cap(max_workers, auto_cap=auto_worker_cap, default=0)
    budget = int(memory_per_worker_mb)
    if total_mb <= 0 or used_mb < 0 or used_mb > total_mb or budget <= 0:
        return min(active, limit)
    additional_mb = max(0, int(total_mb) - int(used_mb) - max(0, int(memory_reserve_mb)))
    additional_workers = additional_mb // budget
    return min(limit, active + additional_workers)


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # status() is called by both the main loop and the heartbeat thread. A
    # process-only temporary name lets those writers unlink each other's temp
    # file between write() and replace(). Include the thread identity so each
    # concurrent writer owns its temporary path.
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str))
    os.replace(tmp, path)


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 1200) -> None:
    deadline = time.monotonic() + timeout
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"policy server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1):
                return
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"policy server startup timeout on port {port}")
            time.sleep(3)


class Daemon:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = Path(cfg["remote_root"])
        self.mailbox = self.root / "mailbox"
        self.results = self.root / "results"
        self.root.mkdir(parents=True, exist_ok=True)
        self.mailbox.mkdir(exist_ok=True)
        self.results.mkdir(exist_ok=True)
        self.status_path = self.root / "status.json"
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.active: dict[str, dict] = {}
        self.last_error = None
        self.server = None
        self.server_ready = False
        self._old_signal = {}
        self.device_lock = None
        self._memory_lock = threading.Lock()
        self._memory_sampled_at = 0.0
        self._memory_sample = {"valid": False, "total_mb": 0, "used_mb": 0, "error": "not sampled"}

    def _gpu_memory(self) -> dict:
        now = time.monotonic()
        with self._memory_lock:
            if now - self._memory_sampled_at < 2:
                return dict(self._memory_sample)
            try:
                p = subprocess.run(
                    ["nvidia-smi", "-i", str(self.cfg["gpu"]),
                     "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True,
                )
                parsed = None
                for line in p.stdout.splitlines():
                    fields = [x.strip() for x in line.split(",")]
                    if len(fields) != 2:
                        continue
                    try:
                        parsed = tuple(int(x) for x in fields)
                        break
                    except ValueError:
                        continue
                if parsed is None:
                    raise RuntimeError(f"could not parse nvidia-smi output: {p.stdout[-300:]!r}")
                total, used = parsed
                self._memory_sample = {"valid": True, "total_mb": total, "used_mb": used,
                                       "free_mb": max(total - used, 0), "error": None}
            except Exception as exc:
                self._memory_sample = {"valid": False, "total_mb": 0, "used_mb": 0,
                                       "free_mb": 0, "error": repr(exc)}
            self._memory_sampled_at = now
            return dict(self._memory_sample)

    def memory_profile(self) -> dict:
        with self.lock:
            active_workers = len(self.active)
            pending_workers = len(list(self.mailbox.glob("assign-*.json")))
        memory = self._gpu_memory()
        worker_cap, inferred_policy = resolve_worker_cap(
            self.cfg.get("max_workers", 1),
            auto_cap=int(self.cfg.get("auto_worker_cap", DEFAULT_AUTO_WORKER_CAP)),
            default=1,
        )
        capacity = estimate_worker_capacity(
            memory["total_mb"], memory["used_mb"], active_workers,
            worker_cap,
            int(self.cfg.get("memory_per_worker_mb", 7000)),
            int(self.cfg.get("memory_reserve_mb", 8192)),
        )
        worker_policy = self.cfg.get("worker_policy", inferred_policy)
        return dict(**memory, active_workers=active_workers, pending_workers=pending_workers,
                    capacity=capacity, worker_policy=worker_policy, worker_cap=worker_cap)

    def status(self, state: str | None = None) -> None:
        with self.lock:
            active = [{k: v[k] for k in ("attempt_id", "job_id", "started", "pid", "output")} for v in self.active.values()]
            pending = len(list(self.mailbox.glob("assign-*.json")))
            server_ready = self.server_ready
        memory = self.memory_profile()
        data = dict(slot_id=self.cfg["slot_id"], host=self.cfg.get("host"), gpu=self.cfg["gpu"],
                    daemon_protocol_version=DAEMON_PROTOCOL_VERSION,
                    state=state or ("running" if active else "idle"), pid=os.getpid(),
                    capacity=memory["capacity"], max_workers=memory["worker_cap"],
                    worker_policy=memory["worker_policy"],
                    auto_worker_cap=int(self.cfg.get("auto_worker_cap", DEFAULT_AUTO_WORKER_CAP)),
                    memory_per_worker_mb=int(self.cfg.get("memory_per_worker_mb", 7000)),
                    memory_reserve_mb=int(self.cfg.get("memory_reserve_mb", 8192)),
                    gpu_memory_total_mb=memory["total_mb"], gpu_memory_used_mb=memory["used_mb"],
                    gpu_memory_free_mb=memory["free_mb"], gpu_memory_valid=memory["valid"],
                    gpu_memory_error=memory["error"], active=active, pending=pending,
                    completed=sorted(p.stem for p in self.results.glob("*.json")),
                    server_ready=server_ready, heartbeat=time.time(), error=self.last_error)
        atomic_json(self.status_path, data)

    def _heartbeat(self) -> None:
        while not self.stop.wait(5):
            self.status()

    def start_server(self) -> None:
        stamp = f"{int(time.time())}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        output = self.root / f"server-{stamp}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.cfg["gpu"]),
                   RTC_CODE=self.cfg["code"], RTC_MODEL_SOURCE=self.cfg["source"],
                   RTC_MODEL_ENV=self.cfg["model_env"], RTC_DEPLOYMENT=self.cfg["deployment"],
                   QWEN3VL_PATH=self.cfg["tokenizer"], CUDA_HOME=self.cfg["cuda"],
                   RTC_JOB=str(self.root), RTC_INSTALL=self.cfg["sim_install"],
                   RTC_CHECKPOINT=self.cfg["checkpoint"],
                   RTC_CHECKPOINT_LABEL=self.cfg.get("checkpoint_label", self.cfg["checkpoint"]))
        cmd = ["bash", str(Path(self.cfg["code"]) / "RTC/run_server.sh"),
               "--deployment", self.cfg["deployment"], "--source", self.cfg["source"],
               "--checkpoint", self.cfg["checkpoint"], "--output", str(output),
               "--port", str(self.cfg["port"]), "--mode", "combined", "--beta", "10", "--alpha", "1", "--d", "0"]
        log = (self.root / "server.log").open("a")
        self.server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        wait_health(int(self.cfg["port"]), self.server)
        self.server_ready = True

    def acquire_device_lock(self) -> None:
        lock_dir = Path(self.cfg.get("gpu_lock_dir", str(self.root / "gpu-locks")))
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / f"gpu{int(self.cfg['gpu'])}.lock"
        self.device_lock = lock_path.open("a+")
        while not self.stop.is_set():
            try:
                fcntl.flock(self.device_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.device_lock.seek(0)
                self.device_lock.truncate()
                self.device_lock.write(json.dumps(dict(slot_id=self.cfg["slot_id"],
                                                       campaign=self.cfg.get("campaign_id"),
                                                       pid=os.getpid(), acquired=time.time())))
                self.device_lock.flush()
                return
            except BlockingIOError:
                self.status("waiting_gpu_lock")
                self.stop.wait(5)
        raise RuntimeError("stopped while waiting for GPU lock")

    def _group_process(self, assignment: dict, active_path: Path) -> tuple[subprocess.Popen, object, Path]:
        out = Path(assignment["output"])
        out.mkdir(parents=True, exist_ok=True)
        short_tmp = Path("/tmp") / ("rw" + hashlib.blake2s(
            assignment["attempt_id"].encode(), digest_size=6
        ).hexdigest())
        cmd = [self.cfg["model_env"] + "/bin/python", "-B", "-u", self.cfg["group_script"],
               "--task", assignment["task"], "--setting", assignment["setting"],
               "--output", str(out), "--port", str(self.cfg["port"]),
               "--target", str(assignment["target"]), "--max-seed", str(assignment.get("max_seed", 100000)),
               "--episode-offset", str(assignment.get("episode_offset", 10)),
               "--seed-start", str(assignment.get("seed_start", 0)),
               "--seed-end", str(assignment["seed_end"])]
        for seed in assignment.get("skip_seeds", []):
            cmd += ["--skip-seed", str(seed)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.cfg["gpu"]),
                   RTC_CODE=self.cfg["code"], RTC_MODEL_SOURCE=self.cfg["source"],
                   RTC_MODEL_ENV=self.cfg["model_env"], RTC_DEPLOYMENT=self.cfg["deployment"],
                   QWEN3VL_PATH=self.cfg["tokenizer"], CUDA_HOME=self.cfg["cuda"],
                   RTC_JOB=str(out), RTC_INSTALL=self.cfg["sim_install"],
                   RTC_CHECKPOINT=self.cfg["checkpoint"],
                   RTC_CHECKPOINT_LABEL=self.cfg.get("checkpoint_label", self.cfg["checkpoint"]),
                   RTC_SHORT_TMPDIR=str(short_tmp),
                   PYTHONPATH=self.cfg["code"] + ":" + self.cfg["source"] + ":" + self.cfg["deployment"] + "/scripts")
        log = (out / "daemon.log").open("a")
        import shlex
        shell = (
            'source "$RTC_CODE/RTC/sim_env.sh"; '
            'export TMPDIR="$RTC_SHORT_TMPDIR"; '
            'export XDG_CACHE_HOME="$RTC_SHORT_TMPDIR" HF_HOME="$RTC_SHORT_TMPDIR/huggingface"; '
            'export FONTCONFIG_FILE="$RTC_SHORT_TMPDIR/fonts.conf" MPLCONFIGDIR="$RTC_SHORT_TMPDIR/matplotlib"; '
            'export WARP_CACHE_PATH="$RTC_SHORT_TMPDIR/warp"; '
            'export TORCH_EXTENSIONS_DIR="$RTC_SHORT_TMPDIR/torch_extensions"; '
            'mkdir -p "$TMPDIR" "$WARP_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"; '
            'exec "$CONDA_PREFIX/bin/python" -B -u ' + shlex.join(cmd[3:])
        )
        proc = subprocess.Popen(["bash", "-lc", shell], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        return proc, log, short_tmp

    def start_assignment(self, path: Path) -> None:
        active_path = self.mailbox / ("active-" + path.name)
        try:
            os.replace(path, active_path)
        except FileNotFoundError:
            return
        try:
            assignment = json.loads(active_path.read_text())
            attempt_id = assignment["attempt_id"]
            proc, log, short_tmp = self._group_process(assignment, active_path)
            with self.lock:
                self.active[attempt_id] = dict(attempt_id=attempt_id, job_id=assignment["job_id"],
                                               output=assignment["output"], started=time.time(), pid=proc.pid,
                                               proc=proc, log=log, assignment=assignment, active_path=active_path,
                                               short_tmp=short_tmp)
        except Exception as exc:
            attempt_id = assignment.get("attempt_id", path.stem) if "assignment" in locals() else path.stem
            atomic_json(self.results / f"{attempt_id}.json", dict(attempt_id=attempt_id, status="failed", valid=0,
                                                                      seeds=[], error=repr(exc), finished=time.time()))
            active_path.unlink(missing_ok=True)

    def reap(self) -> None:
        for attempt_id, info in list(self.active.items()):
            proc = info["proc"]
            if proc.poll() is None:
                continue
            out = Path(info["output"])
            rows = []
            for p in out.glob("*.json"):
                if not p.stem.isdigit():
                    continue
                try:
                    d = json.loads(p.read_text())
                    if d.get("status") == "valid":
                        rows.append(d)
                except Exception:
                    pass
            seeds = sorted({int(x["seed"]) for x in rows if "seed" in x})
            episodes = [dict(seed=int(x["seed"]), success=int(x.get("success", 0)))
                        for x in rows if "seed" in x]
            tried = set(seeds)
            for subdir in ("screening", "runtime-errors"):
                for p in (out / subdir).glob("*.json"):
                    if p.stem.isdigit():
                        tried.add(int(p.stem))
            result = dict(attempt_id=attempt_id, job_id=info["job_id"], status="done" if proc.returncode == 0 else "failed",
                          returncode=proc.returncode, valid=len(seeds), seeds=seeds, episodes=episodes,
                          successes=sum(x["success"] for x in episodes), tried_seeds=sorted(tried),
                          output=str(out), finished=time.time())
            if proc.returncode != 0:
                result["error"] = f"group process exited {proc.returncode}"
            atomic_json(self.results / f"{attempt_id}.json", result)
            info["log"].close()
            info["active_path"].unlink(missing_ok=True)
            import shutil
            shutil.rmtree(info["short_tmp"], ignore_errors=True)
            with self.lock:
                self.active.pop(attempt_id, None)

    def run(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            self._old_signal[sig] = signal.signal(sig, lambda *_: self.stop.set())
        thread = threading.Thread(target=self._heartbeat, daemon=True)
        thread.start()
        try:
            self.status("starting")
            self.acquire_device_lock()
            self.start_server()
            self.status("idle")
            while not self.stop.is_set():
                self.reap()
                profile = self.memory_profile()
                pending_paths = sorted(self.mailbox.glob("assign-*.json"))
                start_count = pending_launch_count(
                    profile["capacity"], profile["active_workers"], len(pending_paths)
                )
                for path in pending_paths[:start_count]:
                    self.start_assignment(path)
                self.status()
                self.stop.wait(1)
        except BaseException as exc:
            self.last_error = repr(exc)
            self.status("failed")
            raise
        finally:
            self.stop.set()
            for info in list(self.active.values()):
                proc = info["proc"]
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=20)
                    except Exception:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except Exception:
                            pass
                try:
                    info["log"].close()
                except Exception:
                    pass
                try:
                    import shutil
                    shutil.rmtree(info["short_tmp"], ignore_errors=True)
                except Exception:
                    pass
            if self.server is not None and self.server.poll() is None:
                try:
                    os.killpg(self.server.pid, signal.SIGTERM)
                    self.server.wait(timeout=30)
                except Exception:
                    try:
                        os.killpg(self.server.pid, signal.SIGKILL)
                    except Exception:
                        pass
            self.status("stopped")
            if self.device_lock is not None:
                try:
                    fcntl.flock(self.device_lock.fileno(), fcntl.LOCK_UN)
                    self.device_lock.close()
                except Exception:
                    pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    Daemon(json.loads(Path(a.config).read_text())).run()


if __name__ == "__main__":
    main()
