"""Dynamic work-stealing coordinator for official RoboTwin evaluation.

The coordinator is intentionally local and durable: SQLite owns leases and
accepted seeds, while each remote GPU slot owns a mailbox, a heartbeat, and a
small result summary. A temporary SSH failure is treated as unknown; it never
immediately reassigns a live attempt.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass

from .ledger import Ledger
from .dynamic_daemon import DEFAULT_AUTO_WORKER_CAP, resolve_worker_cap


HERE = pathlib.Path(__file__).resolve().parent


def atomic_local_json(path: pathlib.Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with tmp.open("x") as f:
        json.dump(value, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_ssh(host: str, args: list[str], *, input_text: str | None = None, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, shlex.join(args)],
        input=input_text, text=True, capture_output=True, timeout=timeout, check=True,
    )


def remote_shell(host: str, command: str, timeout: int = 30) -> str:
    return run_ssh(host, ["bash", "-lc", command], timeout=timeout).stdout


def write_remote_json(host: str, path: str, value: dict) -> None:
    """Upload through one SSH stream and atomically rename it.

    Assignments are small JSON messages.  Using one SSH connection instead of
    ``mkdir`` + ``scp`` + ``mv`` cuts three round trips down to one, which is
    material when a large pool refills hundreds of workers at once.
    """
    command = r'''import json,os,pathlib,sys,uuid
path=pathlib.Path(sys.argv[1]); value=json.load(sys.stdin); path.parent.mkdir(parents=True,exist_ok=True)
tmp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
with tmp.open('x') as f:
 json.dump(value,f,indent=2); f.flush(); os.fsync(f.fileno())
os.replace(tmp,path)'''
    payload = json.dumps(value, indent=2)
    run_ssh(host, ["python3", "-c", command, path], input_text=payload, timeout=30)


def collect_remote(node: dict, pending_results: dict[str, list[str]] | None = None) -> dict:
    """Read heartbeats, queued assignments, and expected results per node."""
    script = r'''
import json, pathlib, sys
root=pathlib.Path(%r)
requested=json.loads(sys.argv[1])
requested_by_slot={slot:set(ids) for slot,ids in requested.items()}
out={'reachable':True,'slots':[],'results':[],'assignment_ids':[]}
out['assignment_ids_by_slot']={}
out['pending_ids_by_slot']={}
out['active_ids_by_slot']={}
for p in sorted(root.glob('slots/gpu*-w*/status.json')):
    try:
        out['slots'].append(json.loads(p.read_text()))
    except Exception as e:
        out['slots'].append({'state':'read_error','error':repr(e),'path':str(p)})
for slot_rel,attempt_ids in requested.items():
  for aid in attempt_ids:
    p=root/slot_rel/'results'/(aid+'.json')
    if not p.exists(): continue
    try:
        out['results'].append(json.loads(p.read_text()))
    except Exception as e:
        out['results'].append({'status':'read_error','error':repr(e),'path':str(p)})
for pattern,prefix in (('assign-*.json','assign-'),('active-assign-*.json','active-assign-')):
 for p in root.glob('slots/gpu*-w*/mailbox/'+pattern):
  attempt_id=p.name[len(prefix):-5]
  slot_rel=str(p.parent.parent.relative_to(root))
  # A daemon can leave an active mailbox file behind after a crash.  Only
  # expose files for attempts that are still leased in the local ledger;
  # otherwise they would permanently consume a worker slot during refill.
  if attempt_id not in requested_by_slot.get(slot_rel,set()):
   continue
  out['assignment_ids'].append(attempt_id)
  out['assignment_ids_by_slot'].setdefault(slot_rel,[]).append(attempt_id)
  target=out['pending_ids_by_slot'] if prefix == 'assign-' else out['active_ids_by_slot']
  target.setdefault(slot_rel,[]).append(attempt_id)
print(json.dumps(out))
''' % node["root"]
    try:
        requested_json = json.dumps(pending_results or {})
        p = run_ssh(node["host"], ["python3", "-c", script, requested_json], timeout=35)
        return json.loads(p.stdout)
    except Exception as exc:
        return {"reachable": False, "error": repr(exc), "slots": [], "results": []}


def parse_gpu_usage(host: str) -> dict[int, tuple[int, int]]:
    text = remote_shell(host, "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits")
    out = {}
    for line in text.splitlines():
        fields = [x.strip() for x in line.split(",")]
        if len(fields) != 3:
            continue
        try:
            i, mem, util = (int(x) for x in fields)
        except ValueError:
            continue
        out[i] = mem, util
    if not out:
        raise RuntimeError(f"could not parse nvidia-smi query output: {text[-500:]!r}")
    return out


@dataclass
class Slot:
    node: dict
    gpu: int
    worker_index: int
    max_workers: int
    memory_per_worker_mb: int = 7000
    memory_reserve_mb: int = 8192
    worker_policy: str = "fixed"
    auto_worker_cap: int = DEFAULT_AUTO_WORKER_CAP

    @property
    def slot_id(self) -> str:
        return f"{self.node['host']}:gpu{self.gpu}:w{self.worker_index}"

    @property
    def root(self) -> str:
        return f"{self.node['root']}/slots/gpu{self.gpu}-w{self.worker_index}"

    @property
    def port(self) -> int:
        return int(self.node.get("port_base", 42300)) + self.gpu * 100 + self.worker_index

    def config(self, daemon_script: str, group_script: str) -> dict:
        c = dict(self.node)
        c.update(
            slot_id=self.slot_id, gpu=self.gpu, worker_index=self.worker_index,
            max_workers=self.max_workers, remote_root=self.root, port=self.port,
            worker_policy=self.worker_policy,
            auto_worker_cap=self.auto_worker_cap,
            campaign_id=self.node.get("campaign_id"),
            memory_per_worker_mb=self.memory_per_worker_mb,
            memory_reserve_mb=self.memory_reserve_mb,
            daemon_script=daemon_script, group_script=group_script,
        )
        return c


class DynamicScheduler:
    def __init__(self, config: dict):
        self.campaign_id = str(config.get("campaign_id") or hashlib.sha256(
            str(pathlib.Path(config["ledger"]).resolve()).encode()
        ).hexdigest()[:10])
        if not re.fullmatch(r"[A-Za-z0-9-]{1,24}", self.campaign_id):
            raise ValueError("campaign_id must contain 1-24 letters, digits, or hyphens")
        self.config = dict(config)
        self.config["nodes"] = [
            dict(node, root=str(pathlib.PurePosixPath(node["root"]) / f"campaign-{self.campaign_id}"))
            for node in config["nodes"]
        ]
        self.ledger = Ledger(config["ledger"])
        self.slots: list[Slot] = []
        for node in self.config["nodes"]:
            for gpu_cfg in node.get("gpus", []):
                gpu = int(gpu_cfg if isinstance(gpu_cfg, int) else gpu_cfg["gpu"])
                sim_workers = (
                    node.get("sim_workers", "auto")
                    if isinstance(gpu_cfg, int)
                    else gpu_cfg.get("sim_workers", node.get("sim_workers", "auto"))
                )
                auto_worker_cap = int(
                    node.get("auto_worker_cap", DEFAULT_AUTO_WORKER_CAP)
                    if isinstance(gpu_cfg, int)
                    else gpu_cfg.get("auto_worker_cap", node.get("auto_worker_cap", DEFAULT_AUTO_WORKER_CAP))
                )
                sim_workers, worker_policy = resolve_worker_cap(
                    sim_workers, auto_cap=auto_worker_cap, default=1
                )
                server_workers = int(
                    node.get("server_workers", 1)
                    if isinstance(gpu_cfg, int)
                    else gpu_cfg.get("server_workers", node.get("server_workers", 1))
                )
                if server_workers != 1:
                    raise ValueError(
                        f"{node['host']} GPU {gpu}: use one policy server and raise sim_workers; "
                        "multiple policy servers on one GPU are not memory-qualified"
                    )
                memory_per_worker_mb = int(
                    node.get("memory_per_worker_mb", 7000)
                    if isinstance(gpu_cfg, int)
                    else gpu_cfg.get("memory_per_worker_mb", node.get("memory_per_worker_mb", 7000))
                )
                memory_reserve_mb = int(
                    node.get("memory_reserve_mb", 8192)
                    if isinstance(gpu_cfg, int)
                    else gpu_cfg.get("memory_reserve_mb", node.get("memory_reserve_mb", 8192))
                )
                if sim_workers < 1 or memory_per_worker_mb < 1 or memory_reserve_mb < 0:
                    raise ValueError(f"invalid worker/memory profile for {node['host']} GPU {gpu}")
                for wi in range(server_workers):
                    self.slots.append(Slot(node, gpu, wi, sim_workers,
                                           memory_per_worker_mb, memory_reserve_mb, worker_policy,
                                           auto_worker_cap))
        for slot in self.slots:
            self.ledger.add_slot(dict(
                slot_id=slot.slot_id, host=slot.node["host"], gpu=slot.gpu,
                remote_root=slot.root, max_workers=slot.max_workers,
            ))
        self._slot_ids = {slot.slot_id for slot in self.slots}
        self.draining_slots: set[str] = set()
        self._refresh_draining_slots(initial=True)
        for job in self.config.get("jobs", []):
            self.ledger.add_job(job)
        self._slot_by_id = {s.slot_id: s for s in self.slots}
        self.last_snapshot = {}
        self._staged_hosts: set[str] = set()
        self._resume_stage_checks: set[str] = set()
        self._slot_launch_attempts: dict[str, int] = {}
        self._last_launch_check = 0.0

    def _refresh_draining_slots(self, *, initial: bool = False) -> None:
        """Reload the optional local drain-control file without restarting."""
        raw = self.config.get("drain_slots", [])
        if not isinstance(raw, list):
            if initial:
                raise ValueError("drain_slots must be a list of slot IDs")
            print("invalid drain_slots config; retaining previous drain set", flush=True)
            return
        slot_ids = {str(slot_id) for slot_id in raw}
        control_file = self.config.get("drain_control_file")
        if control_file:
            path = pathlib.Path(control_file)
            if path.exists():
                try:
                    control = json.loads(path.read_text())
                    listed = control.get("drain_slots", []) if isinstance(control, dict) else control
                    if not isinstance(listed, list):
                        raise ValueError("drain control must contain a list of slot IDs")
                    slot_ids.update(str(slot_id) for slot_id in listed)
                except Exception as exc:
                    if initial:
                        raise ValueError(f"could not read drain control {path}: {exc}") from exc
                    print(f"could not read drain control {path}: {exc}; retaining previous drain set",
                          flush=True)
                    return
        unknown = slot_ids - self._slot_ids
        if unknown:
            if initial:
                raise ValueError(f"drain_slots contains unknown slots: {sorted(unknown)}")
            print(f"drain control contains unknown slots: {sorted(unknown)}; retaining previous drain set",
                  flush=True)
            return
        if slot_ids != self.draining_slots:
            print(json.dumps({"draining_slots": sorted(slot_ids)}, sort_keys=True), flush=True)
            self.draining_slots = slot_ids

    def stage_code(self) -> None:
        """Prepare isolated deployment/export, then stage daemon code on each node."""
        local_daemon = str(HERE / "dynamic_daemon.py")
        local_group = str(HERE / "official_group.py")
        local_prepare = str(HERE / "prepare_node.py")

        def stage_one(node: dict) -> str:
            host = node["host"]
            observed = remote_shell(host, "hostname").strip()
            if node.get("hostname") and observed != node["hostname"]:
                raise RuntimeError(f"{host} hostname mismatch: {observed} != {node['hostname']}")
            exists = remote_shell(host, f"test -e {shlex.quote(node['root'])} && echo exists || echo absent").strip()
            if exists == "exists":
                proof_path = f"{node['root']}/prepared.json"
                proof_check = shlex.join([
                    node["model_env"] + "/bin/python", "-c",
                    "import json,sys; d=json.load(open(sys.argv[1])); "
                    "print('ready' if d.get('verified') is True "
                    "and d.get('checkpoint_alias') == sys.argv[2] "
                    "and int(d.get('checkpoint_step', -1)) == int(sys.argv[3]) else 'mismatch')",
                    proof_path, node["checkpoint"], str(node["checkpoint_step"]),
                ])
                ready = remote_shell(host, proof_check).strip()
                if ready != "ready":
                    raise FileExistsError(
                        f"campaign root exists without a matching verified export on {host}: {node['root']}"
                    )
                subprocess.run(["scp", "-q", local_daemon,
                                f"{host}:{node['root']}/dynamic_daemon.py"], check=True)
                subprocess.run(["scp", "-q", local_group,
                                f"{host}:{node['root']}/official_group.py"], check=True)
                return host
            if exists != "absent":
                raise RuntimeError(f"could not determine campaign root state on {host}: {node['root']}")
            # ``code`` contains the small campaign RTC wrapper.  The model
            # exporter and the deployment snapshot are separate trees because
            # they are immutable inputs and may be shared by all GPU slots on
            # this host.  Keeping them explicit also lets a campaign use a
            # reviewed source snapshot when the host has no old /var/tmp copy.
            directories = [node["root"], node["code"]]
            for key in ("source", "base_deployment"):
                value = node.get(key)
                if value:
                    directories.extend([str(pathlib.PurePosixPath(value).parent), value])
            remote_shell(host, "mkdir -p " + " ".join(shlex.quote(x) for x in directories))
            subprocess.run(["scp", "-qr", str(HERE.parents[1] / "RTC"),
                            f"{host}:{node['code']}/"], check=True)
            source_tree = node.get("source_tree")
            if source_tree:
                source_target = node["source"]
                subprocess.run(["scp", "-qr", str(source_tree) + "/.",
                                f"{host}:{source_target}/"], check=True)
            deployment_tree = node.get("base_deployment_tree")
            if deployment_tree:
                deployment_target = node["base_deployment"]
                subprocess.run(["scp", "-qr", str(deployment_tree) + "/.",
                                f"{host}:{deployment_target}/"], check=True)
            subprocess.run(["scp", "-q", local_prepare,
                            f"{host}:{node['root']}/prepare_node.py"], check=True)
            bootstrap = dict(node)
            bootstrap_path = f"{node['root']}/bootstrap.json"
            write_remote_json(host, bootstrap_path, bootstrap)
            remote_shell(host, shlex.join([
                node["model_env"] + "/bin/python", "-B", "-u",
                node["root"] + "/prepare_node.py", "--config", bootstrap_path,
            ]), timeout=int(node.get("bootstrap_timeout_s", 14400)))
            remote_shell(host, f"mkdir -p {shlex.quote(node['root'])}")
            subprocess.run(["scp", "-q", local_daemon, f"{host}:{node['root']}/dynamic_daemon.py"], check=True)
            subprocess.run(["scp", "-q", local_group, f"{host}:{node['root']}/official_group.py"], check=True)
            return host

        bootstrap_concurrency = max(1, int(self.config.get("bootstrap_concurrency", 1)))
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(bootstrap_concurrency, max(1, len(self.config["nodes"])))
        ) as pool:
            for host in pool.map(stage_one, self.config["nodes"]):
                self._staged_hosts.add(host)

    def stage_and_launch(self) -> None:
        """Stage code and start any configured GPU slot that is currently idle."""
        self.stage_code()
        self.launch_idle_slots()
        self._last_launch_check = time.monotonic()

    def _discover_staged_hosts(self) -> None:
        """Allow a coordinator restart to resume already-prepared hosts.

        ``_staged_hosts`` is process-local, so a resumed scheduler must verify
        the campaign proof remotely before it can relaunch a missing daemon.
        The check is read-only and is performed once per host; a host staged
        by ``stage_code`` is already trusted for this process.
        """
        candidates = [
            node for node in self.config["nodes"]
            if node["host"] not in self._staged_hosts
            and node["host"] not in self._resume_stage_checks
        ]
        if not candidates:
            return

        def check(node: dict) -> tuple[str, bool, str | None]:
            host = node["host"]
            self._resume_stage_checks.add(host)
            try:
                proof_check = shlex.join([
                    node["model_env"] + "/bin/python", "-c",
                    "import json,sys; d=json.load(open(sys.argv[1])); "
                    "print('ready' if d.get('verified') is True "
                    "and d.get('checkpoint_alias') == sys.argv[2] "
                    "and int(d.get('checkpoint_step', -1)) == int(sys.argv[3]) else 'mismatch')",
                    f"{node['root']}/prepared.json", node["checkpoint"],
                    str(node["checkpoint_step"]),
                ])
                ready = remote_shell(node["host"], proof_check).strip()
                return host, ready == "ready", None if ready == "ready" else ready
            except Exception as exc:
                return host, False, repr(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(candidates))) as pool:
            for host, ready, error in pool.map(check, candidates):
                if ready:
                    self._staged_hosts.add(host)
                elif error:
                    print(f"skip resume on {host}: prepared proof {error}", flush=True)

    def unit_name(self, slot: Slot) -> str:
        safe = slot.node["host"].replace("_", "-").replace(".", "-")
        return f"lingbot-official-dynamic-{self.campaign_id}-{safe}-g{slot.gpu}-w{slot.worker_index}"

    def launch_idle_slots(self) -> None:
        """Start missing daemons after one batched, per-node resource probe."""
        self._refresh_draining_slots()
        self._discover_staged_hosts()
        probe_script = r'''import concurrent.futures,json,subprocess,sys
d=json.load(sys.stdin)
host=subprocess.run(['hostname'],capture_output=True,text=True,check=True).stdout.strip()
p=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=8,check=True)
usage={}
for line in p.stdout.splitlines():
 f=[x.strip() for x in line.split(',')]
 if len(f)!=3: continue
 try: i,m,u=map(int,f)
 except ValueError: continue
 usage[str(i)]=[m,u]
def unit_state(item):
 sid,unit=item
 try:
  q=subprocess.run(['systemctl','--user','is-active',unit],capture_output=True,text=True,timeout=5)
  return sid,q.stdout.strip() or 'inactive'
 except Exception as e: return sid,'unknown:'+repr(e)
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,len(d['units']))) as pool:
 units=dict(pool.map(unit_state,d['units'].items()))
print(json.dumps({'hostname':host,'usage':usage,'units':units}))'''

        def inspect_node(node: dict) -> tuple[dict, dict | None, str | None]:
            host = node["host"]
            if host not in self._staged_hosts:
                return node, None, "host not staged"
            slots = [s for s in self.slots if s.node is node]
            payload = json.dumps({"units": {
                s.slot_id: self.unit_name(s) for s in slots
            }})
            try:
                p = run_ssh(host, ["python3", "-c", probe_script], input_text=payload, timeout=25)
                return node, json.loads(p.stdout), None
            except Exception as exc:
                return node, None, repr(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(self.config["nodes"]))) as pool:
            inspections = list(pool.map(inspect_node, self.config["nodes"]))

        for node, data, error in inspections:
            host = node["host"]
            if error:
                if error != "host not staged":
                    print(f"skip launch on {host}: {error}", flush=True)
                continue
            observed = data.get("hostname")
            if node.get("hostname") and observed != node["hostname"]:
                print(f"skip launch on {host}: hostname mismatch {observed} != {node['hostname']}", flush=True)
                continue
            usage = {int(k): tuple(v) for k, v in data.get("usage", {}).items()}
            remote_slots = self.last_snapshot.get(host, {}).get("slots", [])
            by_id = {s.get("slot_id"): s for s in remote_slots}
            for slot in [s for s in self.slots if s.node is node]:
                if slot.slot_id in self.draining_slots:
                    continue
                status = by_id.get(slot.slot_id)
                unit = self.unit_name(slot)
                try:
                    active = data.get("units", {}).get(slot.slot_id, "unknown")
                    if active in ("active", "activating", "reloading"):
                        continue
                    if (status and status.get("state") in ("failed", "stopped")
                            and not node.get("restart_failed_slots", False)):
                        continue
                    launches = self._slot_launch_attempts.get(slot.slot_id, 0)
                    max_launches = max(1, int(node.get("max_daemon_launches", 2)))
                    if launches >= max_launches:
                        continue
                    mem, util = usage.get(slot.gpu, (10**9, 100))
                    if mem > int(node.get("idle_memory_mb", 100)) or util > int(node.get("idle_utilization", 10)):
                        continue
                    cfg_path = f"{slot.root}/config.json"
                    cfg = slot.config(
                        f"{node['root']}/dynamic_daemon.py", f"{node['root']}/official_group.py"
                    )
                    write_remote_json(host, cfg_path, cfg)
                    command = [
                        "systemd-run", "--user", f"--unit={unit}", "--property=KillMode=control-group",
                        "--property=Restart=no",
                        "--property=StandardOutput=append:" + slot.root + "/daemon.log",
                        "--property=StandardError=append:" + slot.root + "/daemon.log",
                        "/usr/bin/python3", "-B", "-u", cfg["daemon_script"], "--config", cfg_path,
                    ]
                    remote_shell(host, f"systemctl --user reset-failed {shlex.quote(unit)} || true")
                    remote_shell(host, shlex.join(command))
                    self._slot_launch_attempts[slot.slot_id] = launches + 1
                except Exception as exc:
                    self._slot_launch_attempts[slot.slot_id] = self._slot_launch_attempts.get(slot.slot_id, 0) + 1
                    print(f"skip launch {slot.slot_id}: {exc!r}", flush=True)

    def stop(self) -> None:
        for slot in self.slots:
            try:
                remote_shell(slot.node["host"], "systemctl --user stop " + shlex.quote(self.unit_name(slot)))
            except Exception:
                pass

    def _finish_results(self, data: dict) -> None:
        done = self.ledger.known_results()
        for result in data.get("results", []):
            aid = result.get("attempt_id")
            if not aid or aid in done:
                continue
            try:
                self.ledger.finish(
                    aid, int(result.get("valid", 0)), result.get("seeds", []),
                    outcomes=result.get("episodes", []),
                    tried_seeds=result.get("tried_seeds", result.get("seeds", [])),
                    status="done" if result.get("status") == "done" else "failed",
                    error=result.get("error"),
                )
                done.add(aid)
            except KeyError:
                # A stale result from a previous ledger is harmless.
                continue

    def poll_once(self) -> dict:
        self._refresh_draining_slots()
        now = time.monotonic()
        launch_check_seconds = max(1.0, float(self.config.get("launch_check_seconds", 15)))
        if now - self._last_launch_check >= launch_check_seconds:
            self.launch_idle_slots()
            self._last_launch_check = now
        result_requests: dict[str, dict[str, list[str]]] = {}
        for slot in self.slots:
            attempts = self.ledger.attempts_for_slot(slot.slot_id)
            if attempts:
                slot_rel = f"slots/gpu{slot.gpu}-w{slot.worker_index}"
                result_requests.setdefault(slot.node["host"], {})[slot_rel] = [
                    a["attempt_id"] for a in attempts
                ]

        def get(node):
            return node, collect_remote(node, result_requests.get(node["host"], {}))

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(self.config["nodes"]))) as pool:
            # ``node`` is a dict and cannot be used as a dictionary key. Keep
            # the paired results as a list, then index snapshots by host.
            snapshots = list(pool.map(get, self.config["nodes"]))
        self.last_snapshot = {n["host"]: d for n, d in snapshots}
        for node, data in snapshots:
            if not data.get("reachable"):
                continue
            self._finish_results(data)
            for s in data.get("slots", []):
                sid = s.get("slot_id")
                if not sid:
                    continue
                for active in s.get("active", []):
                    try:
                        self.ledger.heartbeat(active["attempt_id"], "running")
                    except KeyError:
                        pass
                if s.get("state") in ("failed", "stopped"):
                    if sid in self.draining_slots:
                        # A rolling upgrade intentionally stops an idle daemon
                        # while preserving any not-yet-started mailbox leases.
                        # Leave those leases assigned for the replacement
                        # daemon to resume from the same mailbox files.
                        continue
                    slot = self._slot_by_id.get(sid)
                    for attempt in self.ledger.attempts_for_slot(sid):
                        result = self._inspect_attempt(slot, attempt) if slot else {}
                        self.ledger.finish(
                            attempt["attempt_id"], int(result.get("valid", 0)), result.get("seeds", []),
                            outcomes=result.get("episodes", []),
                            tried_seeds=result.get("tried_seeds", result.get("seeds", [])),
                            status="failed", error=f"daemon state={s.get('state')}; {s.get('error', '')}",
                        )
                elif (s.get("state") in ("running", "idle") and s.get("server_ready")
                      and 0 <= time.time() - float(s.get("heartbeat", 0)) < 20):
                    # Recover an attempt lost between the durable SQLite claim
                    # and its remote mailbox/active record. This also makes a
                    # coordinator restart safe without disturbing live workers.
                    live_ids = set(data.get("assignment_ids", []))
                    live_ids.update(a.get("attempt_id") for a in s.get("active", []))
                    for attempt in self.ledger.attempts_for_slot(sid):
                        if attempt["attempt_id"] in live_ids:
                            continue
                        slot = self._slot_by_id.get(sid)
                        result = self._inspect_attempt(slot, attempt) if slot else {}
                        self.ledger.finish(
                            attempt["attempt_id"], int(result.get("valid", 0)), result.get("seeds", []),
                            outcomes=result.get("episodes", []),
                            tried_seeds=result.get("tried_seeds", result.get("seeds", [])),
                            status="failed", error="attempt missing from fresh remote daemon state",
                        )

        self.assign_idle()
        snapshot = self.ledger.status()
        snapshot["remote"] = self.last_snapshot
        snapshot["draining_slots"] = sorted(self.draining_slots)
        atomic_local_json(pathlib.Path(self.config["state_file"]), snapshot)
        report_path = self.config.get("report_file")
        if report_path:
            jobs = []
            for job in snapshot["jobs"]:
                jobs.append({k: job[k] for k in (
                    "job_id", "task", "setting", "target", "completed", "successes", "status"
                )})
                jobs[-1]["success_rate"] = (
                    job["successes"] / job["completed"] if job["completed"] else None
                )
            report = {
                "campaign_id": self.campaign_id,
                "updated_at": time.time(),
                "completed": snapshot["completed"], "target": snapshot["target"],
                "successes": sum(j["successes"] for j in snapshot["jobs"]),
                "success_rate": (sum(j["successes"] for j in snapshot["jobs"]) / snapshot["completed"]
                                 if snapshot["completed"] else None),
                "jobs_complete": sum(j["status"] == "done" for j in snapshot["jobs"]),
                "jobs_total": len(snapshot["jobs"]), "jobs": jobs,
            }
            path = pathlib.Path(report_path)
            atomic_local_json(path, report)
        return snapshot

    def assign_idle(self) -> None:
        pending_uploads: list[tuple[Slot, str, dict]] = []
        live_attempts_by_slot = {
            slot.slot_id: {a["attempt_id"] for a in self.ledger.attempts_for_slot(slot.slot_id)}
            for slot in self.slots
        }
        for slot in self.slots:
            # A drained slot finishes already-claimed work but receives no new
            # leases. This permits safe rolling daemon upgrades without
            # interrupting active RoboTwin episodes.
            if slot.slot_id in self.draining_slots:
                continue
            data = self.last_snapshot.get(slot.node["host"], {})
            status = next((x for x in data.get("slots", []) if x.get("slot_id") == slot.slot_id), None)
            if not status or not status.get("server_ready") or status.get("state") in ("starting", "failed", "stopped"):
                continue
            slot_rel = f"slots/gpu{slot.gpu}-w{slot.worker_index}"
            # status.json and mailbox files are written by different daemon
            # threads. Use the file inventory as the lower-level source of
            # truth so a stale status snapshot cannot over-claim leases while
            # an assignment is still being atomically renamed.
            live_ids = live_attempts_by_slot[slot.slot_id]
            active_status_ids = {
                item.get("attempt_id") for item in status.get("active", [])
                if item.get("attempt_id") in live_ids
            }
            active_ids = set(data.get("active_ids_by_slot", {}).get(slot_rel, [])) & live_ids
            pending_ids = set(data.get("pending_ids_by_slot", {}).get(slot_rel, [])) & live_ids
            active = max(len(active_status_ids), len(active_ids)) + len(pending_ids)
            capacity = min(slot.max_workers, max(0, int(status.get("capacity", slot.max_workers))))
            while active < capacity:
                assignment = self.ledger.claim_next(slot.slot_id)
                if assignment is None:
                    break
                path = f"{slot.root}/mailbox/assign-{assignment['attempt_id']}.json"
                pending_uploads.append((slot, path, assignment))
                active += 1

        def upload(item: tuple[Slot, str, dict]) -> tuple[Slot, dict, Exception | None]:
            slot, path, assignment = item
            try:
                write_remote_json(slot.node["host"], path, assignment)
                return slot, assignment, None
            except Exception as exc:
                return slot, assignment, exc

        if pending_uploads:
            concurrency = max(1, int(self.config.get("assignment_concurrency", 32)))
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(concurrency, len(pending_uploads))
            ) as pool:
                for slot, assignment, error in pool.map(upload, pending_uploads):
                    if error is not None:
                        self.ledger.abandon(
                            assignment["attempt_id"], f"assignment upload failed: {error!r}"
                        )

    def run(self, *, once: bool = False) -> None:
        while True:
            snap = self.poll_once()
            print(json.dumps({
                "completed": snap["completed"], "target": snap["target"],
                "active": sum(a["status"] in ("assigned", "running") for a in snap["attempts"]),
            }, sort_keys=True), flush=True)
            active = any(a["status"] in ("assigned", "running") for a in snap["attempts"])
            if snap["completed"] >= snap["target"] and not active:
                self.stop()
                return
            unfinished = [j for j in snap["jobs"] if j["completed"] < j["target"]]
            exhausted = [j for j in unfinished if j["status"] == "exhausted"]
            if not active and exhausted:
                print(f"campaign stopped: {len(exhausted)} job(s) exhausted candidate seed limits", flush=True)
                self.stop()
                return
            if once:
                return
            time.sleep(float(self.config.get("poll_seconds", 2)))

    def _inspect_attempt(self, slot: Slot, attempt: dict) -> dict:
        """Recover completed episodes when a remote daemon dies mid-attempt."""
        if slot is None:
            return {}
        script = r'''
import json, pathlib
out=pathlib.Path(%r)
valid=[]; tried=set()
for p in out.glob('[0-9][0-9][0-9][0-9][0-9].json'):
    try:
        d=json.loads(p.read_text())
        if d.get('status')=='valid':
            valid.append(d)
            if 'seed' in d: tried.add(int(d['seed']))
    except Exception: pass
for dirname in ('screening','runtime-errors'):
    for p in (out/dirname).glob('*.json'):
        if p.stem.isdigit(): tried.add(int(p.stem))
unique={int(d['seed']):d for d in valid if 'seed' in d}
print(json.dumps({'valid':len(unique), 'seeds':sorted(unique),
 'episodes':[{'seed':seed,'success':int(d.get('success',0))} for seed,d in sorted(unique.items())],
 'tried_seeds':sorted(tried)}))
''' % attempt["output"]
        try:
            p = run_ssh(slot.node["host"], ["python3", "-"], input_text=script, timeout=30)
            return json.loads(p.stdout)
        except Exception:
            return {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--once", action="store_true")
    p.add_argument("--launch", action="store_true", help="stage code and start remote slot daemons")
    p.add_argument("--stop", action="store_true")
    a = p.parse_args()
    cfg = json.loads(pathlib.Path(a.config).read_text())
    scheduler = DynamicScheduler(cfg)
    if a.stop:
        scheduler.stop()
        return
    if a.launch:
        scheduler.stage_and_launch()
    scheduler.run(once=a.once)


if __name__ == "__main__":
    main()
