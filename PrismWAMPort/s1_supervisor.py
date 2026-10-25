"""Idle-only, cooperative elastic S1 supervisor. No allocation while waiting.

Only token/UID/identity-verified processes are signalled, through pidfds to avoid
PID reuse. GPU locks are advisory: unrelated users are never blocked or killed.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from contextlib import contextmanager

from s1_elastic import CheckpointStore, atomic_json, SPLIT_FORMAT, SPLIT_V3_FORMAT

PROTECTED = {'checkpoint', 'evaluation'}
# Not every CPython build has these: they are gated on HAVE_PIDFD_OPEN at compile
# time, and conda builds targeting an old glibc omit them even on a 5.15 kernel
# (the local CPU test environment is one). See require_pidfd.
PIDFD = hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal')


def require_pidfd():
    """Refuse to supervise at all rather than degrade to `os.kill`.

    `signal_owned` re-verifies ownership while already holding the pidfd, which
    is what makes signalling a recycled PID impossible. On a shared GPU node a
    recycled PID can belong to another user's job, so an `os.kill` fallback would
    silently reintroduce exactly that race. Checked at startup so an interpreter
    without pidfds is a refusal to launch, not an AttributeError during the
    teardown of a run that is already in trouble.
    """
    if not PIDFD:
        raise RuntimeError('This interpreter has no pidfd support; supervision would not be PID-reuse safe')


@contextmanager
def gate(attempt):
    with (Path(attempt) / 'phase.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def proc_identity(pid):
    try:
        root = Path('/proc') / str(int(pid))
        stat = (root / 'stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': int(pid), 'uid': root.stat().st_uid, 'state': stat[0],
                'pgid': int(stat[2]), 'session': int(stat[3]), 'start': int(stat[19])}
    except (OSError, ValueError):
        return None


def is_owned(pid, token, session):
    before = proc_identity(pid)
    if not before or before['uid'] != os.getuid() or before['state'] == 'Z':
        return False
    try:
        env = (Path('/proc') / str(pid) / 'environ').read_bytes().split(b'\0')
        owned = ('S1_ATTEMPT_TOKEN=' + token).encode() in env
    except OSError:
        return False
    after = proc_identity(pid)
    # torchrun creates a NEW session for each rank. The unpredictable inherited
    # attempt token, UID, and stable kernel identity identify all our descendants
    # even after the launcher dies. R/S state changes are not PID reuse.
    return owned and after is not None and all(before[k] == after[k] for k in
                                               ('pid', 'uid', 'start', 'session', 'pgid'))


def owned_processes(token, session):
    return [int(p.name) for p in Path('/proc').iterdir()
            if p.name.isdigit() and is_owned(int(p.name), token, session)]


def recover_session(token):
    """Recover the narrow crash window between Popen and launch-record fsync."""
    sessions = set()
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        identity = proc_identity(int(path.name))
        if identity and is_owned(identity['pid'], token, identity['session']):
            sessions.add(identity['session'])
    # Ranks may each have their own session; this field is diagnostic only.
    return min(sessions) if sessions else None


def signal_owned(token, session, sig):
    require_pidfd()
    signalled = []
    for pid in owned_processes(token, session):
        try:
            fd = os.pidfd_open(pid)
            try:
                if is_owned(pid, token, session):
                    signal.pidfd_send_signal(fd, sig)
                    signalled.append(pid)
            finally:
                os.close(fd)
        except ProcessLookupError:
            pass
    return signalled


def inventory():
    def query(kind, fields):
        out = subprocess.check_output(['nvidia-smi', '--query-' + kind + '=' + fields,
                                       '--format=csv,noheader,nounits'], text=True, timeout=15)
        return [[x.strip() for x in row] for row in csv.reader(out.splitlines()) if row]
    devices = {u: {'memory': int(m), 'util': int(v), 'pids': []}
               for u, m, v in query('gpu', 'uuid,memory.used,utilization.gpu')}
    for u, pid in query('compute-apps', 'gpu_uuid,pid'):
        if u in devices:
            # Unresolvable/N/A PIDs are deliberately busy.
            devices[u]['pids'].append(int(pid) if pid.isdigit() else None)
    # Include graphics/other GPU clients, not only compute applications.
    xml = subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True, timeout=15)
    for gpu in ET.fromstring(xml).findall('gpu'):
        u = gpu.findtext('uuid')
        if u in devices:
            for process in gpu.findall('./processes/process_info'):
                value = process.findtext('pid', '')
                pid = int(value) if value.isdigit() else None
                if pid not in devices[u]['pids']:
                    devices[u]['pids'].append(pid)
    return devices


def idle_devices(devices):
    return [u for u, row in devices.items()
            if not row['pids'] and row['memory'] <= 8 and row['util'] == 0]


def foreign_devices(devices, assigned, token, session):
    return [u for u in assigned if u not in devices or
            any(pid is None or not is_owned(pid, token, session) for pid in devices[u]['pids'])]


def request_stop(attempt, reason, *, failed=False):
    """Phase check and stop request share a lock with every phase transition."""
    with gate(attempt):
        state = read_json(Path(attempt) / 'phase.json', {})
        if state.get('phase') in PROTECTED and not failed:
            atomic_json(Path(attempt) / 'deferred.json', {'reason': reason})
            return False
        atomic_json(Path(attempt) / 'stop.json', {'reason': reason, 'failed': failed})
        return True


class WorkerControl:
    """Rank0 control-plane protocol; callers broadcast its decisions to ranks."""
    def __init__(self, attempt):
        self.attempt = Path(attempt)

    def phase(self, name, step):
        with gate(self.attempt):
            if (self.attempt / 'stop.json').exists():
                return False
            atomic_json(self.attempt / 'phase.json', {'phase': name, 'step': step, 'time': time.time()})
            return True

    def checkpoint_decision(self, step, timeout=300):
        if not self.phase('checkpoint_ready', step):
            return 'restart'
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if (self.attempt / 'stop.json').exists():
                return 'restart'
            decision = read_json(self.attempt / 'decision.json', {})
            if decision.get('step') == step:
                return decision['action']
            time.sleep(.2)
        # A vanished supervisor cannot leave training running indefinitely.
        return 'restart'


def acquire_gpus(root, candidates, limit):
    handles = {}
    for gpu in candidates:
        if len(handles) == limit:
            break
        if not gpu.startswith('GPU-') or Path(gpu).name != gpu:
            raise ValueError('Use complete GPU UUIDs')
        f = (Path(root) / (gpu + '.lock')).open('a')
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handles[gpu] = f
        except BlockingIOError:
            f.close()
    return handles


def release(handles):
    for handle in handles.values():
        handle.close()


def terminate_attempt(attempt, record, *, grace=10):
    token, session = record['token'], record['session']
    terminated = signal_owned(token, session, signal.SIGTERM)
    end = time.monotonic() + grace
    while owned_processes(token, session) and time.monotonic() < end:
        time.sleep(.2)
    killed = signal_owned(token, session, signal.SIGKILL)
    end = time.monotonic() + 10
    while owned_processes(token, session) and time.monotonic() < end:
        time.sleep(.2)
    if owned_processes(token, session):
        raise RuntimeError('Owned group did not exit; refusing overlapping launch')
    atomic_json(Path(attempt) / 'terminated.json', {'term': terminated, 'kill': killed})


def event(root, name, **fields):
    row = dict(event=name, time=time.time(), **fields)
    with (root / 'supervisor.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')
        f.flush()
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'manifest', 'prefix-export', 'out', 'lock-root'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--config', default=str(Path(__file__).with_name('s1_config_elastic_b8.json')))
    parser.add_argument('--updates', type=int, required=True, help='Explicit stopping optimizer update, multiple of 5')
    parser.add_argument('--resume', action='store_true', help='Requeue this owned run using latest valid checkpoint')
    parser.add_argument('--init-from', help='Regrafted v1 projection payload warm-starting a NEW run; not a resume')
    parser.add_argument('--purpose', choices=('validation', 'formal'), default='validation')
    parser.add_argument('--calibration-receipt', help='Original calibrated-cache completion.json')
    parser.add_argument('--max-gpus', type=int, default=8)
    parser.add_argument('--gpus', nargs='+', help='Optional UUID candidate subset; never reserves occupied GPUs')
    parser.add_argument('--validate-every', type=int, default=100)
    parser.add_argument('--poll-seconds', type=float, default=5)
    parser.add_argument('--debounce-seconds', type=float, default=15)
    parser.add_argument('--max-restarts', type=int, default=20)
    parser.add_argument('--phase-timeout', type=float, default=3600, help='Failed/hung-phase watchdog, seconds')
    parser.add_argument('--max-seconds', type=float, required=True, help='Bounded invocation, includes waiting; protected phase drains')
    parser.add_argument('--smoke', action='store_true', help='Bounded tiny synthetic model; not scientific S1 training')
    parser.add_argument('--model-probe', action='store_true', help='Actual v2 architecture/gradient probe; zero optimizer updates')
    parser.add_argument('--execution-plan', help='Hash-bound tested execution-only transition')
    a = parser.parse_args()
    require_pidfd()
    if not 1 <= a.max_gpus <= 8 or a.updates < 5 or a.updates % 5 or a.max_seconds <= 0:
        parser.error('Require 1..8 GPUs, stopping update multiple of 5, and positive time budget')
    if a.poll_seconds <= 0 or a.debounce_seconds < 0 or a.phase_timeout <= 0 or a.validate_every < 1 or a.max_restarts < 0:
        parser.error('Invalid timing/cadence/restart limit')
    if a.smoke and a.model_probe:
        parser.error('Choose synthetic smoke or actual model probe')
    if a.model_probe and (a.purpose != 'validation' or a.max_gpus != 1 or a.resume):
        parser.error('Model probe requires one validation GPU and fresh output')
    if a.max_gpus > (4 if a.purpose == 'validation' else 8):
        parser.error('GPU allocation exceeds explicit validation/formal ceiling')
    policy = None
    if not a.smoke:
        if not a.calibration_receipt:
            parser.error('--calibration-receipt is required')
        from s1_port_policy import make_policy
        policy = make_policy(a.config, a.manifest, a.prefix_export, a.calibration_receipt,
                             a.purpose, a.max_gpus, a.updates)
    checkpoint_format = (SPLIT_V3_FORMAT if policy and policy.get('topology')=='segment_residual_v3'
                         else SPLIT_FORMAT if policy else 's1_elastic_v1')
    store = CheckpointStore(a.out, create=not a.resume,checkpoint_format=checkpoint_format)
    root = store.root
    execution=None
    if a.execution_plan:
        if not a.resume or a.smoke or a.model_probe:raise ValueError('Execution plan requires real-model resume')
        from s1_execution import load_plan
        execution=load_plan(a.execution_plan,root,policy,world=a.max_gpus)
        if execution['purpose']!='formal':raise ValueError('Supervisor requires formal accepted execution plan')
    if policy:
        if a.resume and execution is None:
            if store.format != checkpoint_format or read_json(root/'run_policy.json') != policy:
                raise ValueError('Source/calibration/run policy changed on resume')
        elif not a.resume:
            atomic_json(root/'run_policy.json', policy)
    run_lock = (root / 'supervisor.lock').open('a')
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop_requested = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: stop_requested.append(signum))
    deadline = time.monotonic() + a.max_seconds
    # Recover a previous supervisor crash. GPU locks inherited by torchrun stay
    # held while it lives; requeue waits for protected phases then drains ONLY it.
    for attempt in sorted(root.glob('attempt_*')):
        record = read_json(attempt / 'launch.json')
        if not record:
            continue
        if 'session' not in record:
            record['session'] = recover_session(record['token'])
            if record['session'] is None:
                continue
        while owned_processes(record['token'], record['session']):
            phase = read_json(attempt / 'phase.json', {})
            failed = time.time() - phase.get('time', record['time']) > a.phase_timeout
            if request_stop(attempt, 'supervisor-requeue', failed=failed):
                terminate_attempt(attempt, record)
                break
            time.sleep(a.poll_seconds)
    if a.resume and (root / 'base.json').exists() and store.latest() is None:
        raise RuntimeError('Existing run has no valid checkpoint; preserve evidence and investigate')
    restarts = 0
    while time.monotonic() < deadline and not stop_requested:
        last = store.latest() if (root / 'base.json').exists() else None
        if last and store.verify(last)['step'] >= a.updates:
            event(root, 'stop_reached', step=store.verify(last)['step'])
            return
        first = inventory()
        candidates = [u for u in idle_devices(first) if not a.gpus or u in a.gpus]
        if not candidates:
            event(root, 'waiting_for_idle_gpus')
            time.sleep(a.poll_seconds)
            continue
        # Stable-idle debounce before taking advisory locks, then recheck twice.
        time.sleep(a.debounce_seconds)
        if time.monotonic() >= deadline or stop_requested:
            break
        second = inventory()
        candidates = [u for u in candidates if u in idle_devices(second)]
        handles = acquire_gpus(a.lock_root, candidates, a.max_gpus)
        selected = list(handles)
        if not selected:
            time.sleep(a.poll_seconds)
            continue
        child = None
        try:
            if not set(selected) <= set(idle_devices(inventory())):
                continue
            attempt = root / ('attempt_' + uuid.uuid4().hex)
            attempt.mkdir()
            token = store.run_id + ':' + uuid.uuid4().hex
            record = dict(token=token, gpus=selected, time=time.time())
            atomic_json(attempt / 'launch.json', record)
            WorkerControl(attempt).phase('startup', 0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(selected), S1_ATTEMPT_TOKEN=token,
                       CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                       TORCH_NCCL_ASYNC_ERROR_HANDLING='1', SPT_NOENV='1')
            entry = ('s1_port_v3_probe.py' if policy and policy.get('topology')=='segment_residual_v3'
                     else 's1_port_probe.py') if a.model_probe else 's1_elastic_train.py'
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--max-restarts=0',
                       '--nproc-per-node=' + str(len(selected)), str(Path(__file__).with_name(entry)),
                       '--root', a.root, '--manifest', a.manifest, '--prefix-export', a.prefix_export,
                       '--out', str(root), '--attempt', str(attempt), '--config', a.config,
                       '--updates', str(a.updates)]
            if not a.model_probe:
                command += ['--validate-every', str(a.validate_every)]
            if last:
                command.append('--resume')
            elif a.init_from:
                # Warm start applies only to the very first attempt of a run; once
                # a checkpoint exists, resume carries the grafted values forward.
                command += ['--init-from', a.init_from]
            if a.execution_plan:
                command += ['--execution-plan',a.execution_plan]
                record['execution_plan_sha256']=execution['plan_sha256']
            if a.smoke:
                command.append('--smoke')
            with (attempt / 'train.log').open('x') as log:
                child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True, pass_fds=tuple(f.fileno() for f in handles.values()))
            record.update(pid=child.pid, session=child.pid, identity=proc_identity(child.pid), command=command)
            atomic_json(attempt / 'launch.json', record)
            event(root, 'launched', attempt=attempt.name, gpus=selected, resume=last.name if last else None)
            seen_ready = None
            reason = 'worker-failure'
            while child.poll() is None:
                phase = read_json(attempt / 'phase.json', {})
                failed = time.time() - phase.get('time', record['time']) > a.phase_timeout
                try:
                    devices = inventory()
                    foreign = foreign_devices(devices, selected, token, child.pid)
                    if foreign:
                        # nvidia-smi can briefly retain an exiting rank's PID.
                        # Recheck before acting; unresolved PIDs remain busy.
                        time.sleep(.2)
                        devices = inventory()
                        foreign = foreign_devices(devices, selected, token, child.pid)
                except (OSError, ValueError, ET.ParseError, subprocess.SubprocessError):
                    devices, foreign = {}, selected  # fail closed; unknown devices busy
                expired = time.monotonic() >= deadline or bool(stop_requested)
                deferred = read_json(attempt / 'deferred.json')
                if foreign or expired or failed or deferred:
                    reason = ('phase-timeout' if failed else 'bounded-stop' if expired else
                              deferred['reason'] if deferred else 'foreign-process')
                    if request_stop(attempt, reason, failed=failed):
                        event(root, 'stopping_owned_group', reason=reason, foreign=foreign)
                        terminate_attempt(attempt, record)
                        break
                if phase.get('phase') == 'checkpoint_ready' and phase.get('step') != seen_ready:
                    seen_ready = phase['step']
                    # The worker waits here: no new update may begin until the
                    # checkpoint decision. Probe free locks without holding them.
                    extra = [u for u in idle_devices(devices) if u not in selected and (not a.gpus or u in a.gpus)]
                    possible = acquire_gpus(a.lock_root, extra, max(0, a.max_gpus - len(selected)))
                    try:
                        if possible:
                            # Expansion uses stable availability between jobs.
                            time.sleep(a.debounce_seconds)
                        stable = inventory() if possible else devices
                        expand = bool(set(possible) & set(idle_devices(stable)))
                    finally:
                        release(possible)
                    action = 'restart' if expand else 'continue'
                    if foreign or expired:
                        action = 'restart'
                    atomic_json(attempt / 'decision.json', {'step': seen_ready, 'action': action})
                    event(root, 'checkpoint_decision', step=seen_ready, action=action)
                time.sleep(a.poll_seconds)
            # torchrun can die before its ranks. Check survivors even on rc=0.
            if owned_processes(token, child.pid):
                request_stop(attempt, 'worker-exited', failed=True)
                terminate_attempt(attempt, record)
            child.wait(timeout=20)
            if child.returncode==0 and reason=='worker-failure':
                reason='completed'
            atomic_json(attempt / 'exit.json', {'returncode': child.returncode, 'reason': reason})
            event(root, 'worker_exit', returncode=child.returncode)
        except BaseException:
            # Even a supervisor-side exception must not strand our ranks. Let a
            # healthy protected phase drain; dead/hung ranks use the watchdog.
            if child is not None:
                while owned_processes(record['token'], record['session']):
                    phase = read_json(attempt / 'phase.json', {})
                    failed = child.poll() is not None or time.time() - phase.get('time', record['time']) > a.phase_timeout
                    if request_stop(attempt, 'supervisor-exception', failed=failed):
                        terminate_attempt(attempt, record)
                        break
                    time.sleep(a.poll_seconds)
                child.wait(timeout=20)
            raise
        finally:
            release(handles)
        if a.model_probe and child.returncode == 0 and (attempt / 'probe_complete.json').exists():
            event(root, 'actual_model_probe_completed', **read_json(attempt / 'probe_complete.json'))
            return
        final = store.latest() if (root / 'base.json').exists() else None
        if final and store.verify(final)['step'] >= a.updates:
            event(root, 'stop_reached', step=store.verify(final)['step'])
            return
        restarts += 1
        if restarts > a.max_restarts:
            raise RuntimeError('Restart limit reached; checkpoint/evidence preserved')
    event(root, 'bounded_invocation_finished')


if __name__ == '__main__':
    main()
