"""Run-owned status timer and verified milestone backup; never restarts training.

Never signals training or GPU processes. Existing supervisor owns all GPU policy.
"""
import concurrent.futures
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import select
import signal
import struct
import subprocess
import sys
import time

import argparse
parser=argparse.ArgumentParser()
for name in ('root','drive-parent','rclone','expected-run-id','launch-receipt','code','frozen-assets'):
    parser.add_argument('--'+name,required=True)
a=parser.parse_args()
ROOT=Path(a.root).resolve()
CODE=Path(a.code).resolve()
RCLONE=a.rclone
DRIVE_PARENT=a.drive_parent
PERIOD = 1800
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(CODE))
from s1_elastic import CheckpointStore, atomic_json
from s1_logic import sha256
from s1_supervisor import inventory, is_owned, read_json, proc_identity

MON = ROOT / 'monitor'
MON.mkdir(exist_ok=True)
lock = (MON / 'monitor.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
owner = read_json(ROOT / 'owner.json')
RUN_ID = owner['run_id']
assert RUN_ID==a.expected_run_id and owner['format']=='port_v3_split_resume_v1','Wrong sharded v3 run'
RUN_FOLDER='port_v3_'+RUN_ID
REMOTE = 'drive:' + RUN_FOLDER
stop = []
wake_read, wake_write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
def request_monitor_stop(signum, frame):
    stop.append(signum)
    os.write(wake_write, b's')
for sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(sig, request_monitor_stop)

def event(name, **fields):
    row = {'event': name, 'time': time.time(), **fields}
    with (MON / 'events.jsonl').open('a') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')
        f.flush()
    print(json.dumps(row, sort_keys=True), flush=True)

def tail(path, n=1):
    try:
        return path.read_text(errors='replace').splitlines()[-n:]
    except OSError:
        return []

def latest_attempt():
    paths = list(ROOT.glob('attempt_*/launch.json'))
    return max(paths, key=lambda p: p.stat().st_mtime).parent if paths else None

def progress_timeout(attempt, rows):
    """Allow slower elastic world sizes; the trainer watchdog remains authoritative."""
    launch = read_json(attempt / 'launch.json', {}) if attempt else {}
    world = max(1, len(launch.get('gpus', [])))
    if not rows:
        return 3600.
    expected = max(r['seconds'] * r.get('world', world) / world for r in rows)
    return max(900., min(3600., 3 * expected))

def owned_service_processes(name):
    result = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p / 'cmdline').read_bytes().decode().split('\0')
            matches = (str(Path(__file__).resolve()) in args if name == 'monitor' else
                       str(ROOT) in args and any(Path(a).name == 's1_supervisor.py' for a in args))
            ident = proc_identity(int(p.name))
            if matches and ident and ident['uid'] == os.getuid() and ident['state'] != 'Z':
                result.append(ident)
        except (OSError, ValueError):
            pass
    return result

def heartbeat():
    status = read_json(MON / 'latest_status.json', {})
    own = proc_identity(os.getpid())
    boot = next(int(line.split()[1]) for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime '))
    result = {'time': time.time(), 'run_id': RUN_ID, 'identity': own,
              'process_start_time': boot + own['start'] / os.sysconf('SC_CLK_TCK'),
              'exclusive_monitor_lock_held': True, 'routine_period_seconds': PERIOD,
              'last_completed_routine': status.get('time'),
              'next_routine_due': status.get('time', time.time()) + PERIOD,
              'upload_in_progress': pending_key if pending is not None and not pending.done() else None,
              'restart_on_failure': True, 'watchdog_installed': False, 'service_manager': 'systemd-user Restart=on-failure'}
    atomic_json(MON / 'heartbeat.json', result)
    return result

def self_health(reason):
    result = heartbeat()
    monitors = owned_service_processes('monitor')
    supervisors = owned_service_processes('supervisor')
    attempt = latest_attempt()
    phase = read_json(attempt / 'phase.json', {}) if attempt else {}
    updates = [json.loads(x) for x in tail(attempt / 'updates_rank0.jsonl')] if attempt else []
    successes = [read_json(p, {}) for p in [MON / 'base_upload_verified.json', *MON.glob('upload_*.verified.json')]]
    success = max(successes, key=lambda r: r.get('completed_time', 0), default={})
    errors = []
    if len(monitors) != 1 or monitors[0]['pid'] != os.getpid():
        errors.append('Missing or duplicate run monitor')
    step = updates[0]['step'] if updates else 0
    if len(supervisors) != (0 if step >= 600 else 1):
        errors.append('Missing or duplicate run supervisor')
    if result['last_completed_routine'] and time.time() > result['next_routine_due'] + 120:
        errors.append('Routine status is stale')
    timeout = progress_timeout(attempt, updates)
    if phase.get('phase') == 'training' and time.time() - phase.get('time', time.time()) > timeout:
        errors.append('Training progress is stale')
    result.update(reason=reason, monitors=monitors, supervisors=supervisors,
        optimizer_step=step, phase=phase, progress_timeout_seconds=timeout,
        last_upload_success={k: success[k] for k in ('completed_time', 'step', 'destination') if k in success},
        last_upload_failure=read_json(MON / 'last_upload_failure.json'), upload_blocked=read_json(MON/'upload_blocked.json'), errors=errors)
    atomic_json(MON / 'self_health.json', result)
    with (MON / 'self_health.jsonl').open('a') as f:
        f.write(json.dumps(result, sort_keys=True) + '\n')
        f.flush()
    event('monitor_self_health', reason=reason, optimizer_step=step, errors=errors,
          last_completed_routine=result['last_completed_routine'], next_due=result['next_routine_due'],
          monitor_pids=[p['pid'] for p in monitors], supervisor_pids=[p['pid'] for p in supervisors])
    return result

def metadata(path):
    manifest = read_json(path / 'manifest.json')
    marker = read_json(path / 'COMPLETE.json')
    own = read_json(path / 'owner.json')
    assert manifest and marker and own and not path.is_symlink()
    assert manifest['run_id'] == own['run_id'] == RUN_ID
    assert manifest['step'] == own['step']
    assert marker['manifest_sha256'] == sha256(path / 'manifest.json')
    assert manifest['base_sha256'] == sha256(ROOT / 'base.json')
    for name, info in manifest['files'].items():
        assert Path(name).name == name
        assert not (path / name).is_symlink()
        assert (path / name).stat().st_size == info['bytes']
    return manifest

def rclone(*args):
    cmd = [RCLONE, *map(str, args), '--drive-root-folder-id', DRIVE_PARENT,
           '--contimeout', '20s', '--timeout', '5m', '--retries', '3',
           '--low-level-retries', '3', '--checkers', '4', '--transfers', '2']
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=7200)
    if result.returncode:
        raise RuntimeError('rclone %s failed (%s): %s' %
                           (args[0], result.returncode, result.stderr[-2000:]))
    return result.stdout

def upload_directory(source,destination,marker_name):
    from s1_split_upload import upload_directory as upload
    if marker_name=='INFERENCE_COMPLETE.json':
        from s1_v3_transport import model_inventory
        return upload(source,destination,marker_name,rclone,inventory_fn=model_inventory)
    return upload(source,destination,marker_name,rclone)


def ensure_base():
    from s1_split_bundle import create_base,verify_base
    receipt_path=MON/'base_upload_verified.json'
    if receipt_path.exists():return read_json(receipt_path)
    source=MON/'base_payload'
    if not source.exists():create_base(ROOT,source,read_json(a.frozen_assets))
    verify_base(source)
    result=upload_directory(source,REMOTE+'/run_base','BASE_COMPLETE.json')
    folders=json.loads(rclone('lsjson','drive:','--dirs-only','--max-depth','1'))
    matches=[x for x in folders if x['Name']==RUN_FOLDER]
    if len(matches)!=1:raise ValueError('Ambiguous new run folder')
    result.update(run_id=RUN_ID,drive_parent_id=DRIVE_PARENT,drive_run_folder_id=matches[0]['ID'])
    atomic_json(receipt_path,result)
    event('base_upload_verified',folder_id=matches[0]['ID'],bytes=result['bytes'])
    return result


def upload_checkpoint(path):
    from s1_v3_transport import stage,verify,MARKER
    store=CheckpointStore(ROOT);manifest=store.verify(path);step=manifest['step']
    if not step or step%100 or manifest['run_id']!=RUN_ID:raise ValueError('Wrong milestone')
    ensure_base()
    staging=MON/'inference_packages';staging.mkdir(exist_ok=True)
    package=staging/('inference_%08d'%step)
    if not package.exists():stage(ROOT,path,package)
    verify(MON/'base_payload',package)
    result=upload_directory(package,REMOTE+'/'+package.name,MARKER)
    result.update(exact_training_resume=False,optimizer_included=False,rank_rng_included=False)
    result.update(run_id=RUN_ID,step=step,checkpoint_manifest_sha256=sha256(path/'manifest.json'))
    pending=MON/('upload_%08d.pending.json'%step);atomic_json(pending,result)
    rclone('copyto',pending,REMOTE+'/upload_receipts/step_%08d.json'%step,'--checksum','--immutable')
    atomic_json(MON/('upload_%08d.verified.json'%step),result)
    event('milestone_upload_verified',step=step,bytes=result['bytes'],destination=result['destination'])
    return result

def routine():
    attempt = latest_attempt()
    launch = read_json(attempt / 'launch.json', {}) if attempt else {}
    phase = read_json(attempt / 'phase.json', {}) if attempt else {}
    devices = inventory()
    assigned = launch.get('gpus', [])
    gpu_rows = []
    for gpu in assigned:
        d = devices.get(gpu, {'pids': [], 'memory': None, 'util': None})
        clients = [{'pid': p, 'ours': p is not None and is_owned(p, launch['token'], launch.get('session')),
                    'identity': proc_identity(p) if p else None} for p in d['pids']]
        gpu_rows.append(dict(uuid=gpu, memory_mib=d['memory'], utilization=d['util'], processes=clients))
    rows = [json.loads(x) for p in sorted(attempt.glob('updates_rank*.jsonl')) for x in tail(p)] if attempt else []
    latest = read_json(ROOT / 'latest.json')
    checkpoints, invalid = [], []
    for p in ROOT.glob('checkpoint_*'):
        try:
            checkpoints.append((metadata(p)['step'], p.name))
        except Exception as exc:
            invalid.append({'path': p.name, 'error': str(exc)})
    checkpoints.sort()
    if latest:
        CheckpointStore(ROOT).verify(ROOT / latest['name'])
    last_step = max((r['step'] for r in rows), default=0)
    hundred = max((s for s, _ in checkpoints if s % 100 == 0), default=0)
    extra = [n for s, n in checkpoints if s != (latest or {}).get('step') and s % 100 and not (s % 25 == 0 and s > hundred)]
    errors = []
    if any(not p['ours'] for d in gpu_rows for p in d['processes']):
        errors.append('Foreign GPU clients detected; existing supervisor owns yielding/protected phases')
    if latest and (last_step - latest['step'] > 25 or latest['step'] % 5):
        errors.append('Checkpoint cadence/progress mismatch')
    timeout = progress_timeout(attempt, rows)
    if phase.get('phase') == 'training' and time.time() - phase.get('time', time.time()) > timeout:
        errors.append('No training phase/update progress beyond measured elastic allowance')
    if any(not math.isfinite(r[k]) for r in rows for k in ('local_loss_sum', 'grad_norm', 'seconds')):
        errors.append('Nonfinite update statistics')
    if (MON/'upload_blocked.json').exists():errors.append('Drive upload blocked: storageQuotaExceeded; local checkpoints preserved')
    usage = shutil.disk_usage(ROOT)
    if usage.free < 200 * 1024**3:
        errors.append('Less than 200GiB disk free for sharded full-prefix checkpoints')
    result = dict(time=time.time(), run_id=RUN_ID, phase=phase, attempt=attempt.name if attempt else None,
        last_optimizer_step=last_step, latest_checkpoint=latest, checkpoints=checkpoints,
        invalid_checkpoints=invalid, unexpected_retention=extra, gpu=gpu_rows, disk_free=usage.free,
        rank_updates=rows, errors=errors, routine_period_seconds=PERIOD, progress_timeout_seconds=timeout,
        drive_destination=REMOTE, drive_parent_id=DRIVE_PARENT,
        verified_uploads=[p.name for p in sorted(MON.glob('upload_*.verified.json'))])
    atomic_json(MON / 'latest_status.json', result)
    with (MON / 'status.jsonl').open('a') as f:
        f.write(json.dumps(result, sort_keys=True) + '\n')
        f.flush()
    event('routine_status', optimizer_step=last_step, checkpoint=latest,
          phase=phase.get('phase'), gpu_count=len(assigned), disk_free=usage.free,
          errors=errors, unexpected_retention=extra)
    self_health('30-minute-routine-completed')
    return result

def live_s1_supervisors():
    found = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p / 'cmdline').read_bytes().decode().split('\0')
            if str(ROOT) in args and any(Path(x).name=='s1_supervisor.py' for x in args):
                found.append(int(p.name))
        except (OSError, ValueError):
            pass
    return found

def wake_after_upload(future):
    os.write(wake_write, b'u')

def configure_event_wait():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.inotify_init1.argtypes = [ctypes.c_int]
    libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'inotify_init1')
    root_watch = libc.inotify_add_watch(fd, os.fsencode(ROOT), 0x80)  # IN_MOVED_TO
    supervisor_watch = libc.inotify_add_watch(fd, os.fsencode(ROOT / 'supervisor.jsonl'), 0x2)  # IN_MODIFY
    if min(root_watch, supervisor_watch) < 0:
        raise OSError(ctypes.get_errno(), 'inotify_add_watch')
    return fd, root_watch, supervisor_watch

def sleep_until_important_event(deadline):
    # Sleeping select replaces periodic stats polling. Filesystem notifications
    # wake for committed 100-step milestones or supervisor failures/restarts;
    # normal five-step decisions are ignored without querying GPU statistics.
    important = {'launched', 'worker_exit', 'stopping_owned_group',
                 'bounded_invocation_finished', 'stop_reached'}
    while not stop and not (MON / 'STOP').exists():
        timeout = max(0, deadline - time.monotonic())
        ready, _, _ = select.select([event_fd, wake_read], [], [], timeout)
        if not ready:
            return
        if wake_read in ready:
            os.read(wake_read, 65536)
            return
        raw = os.read(event_fd, 65536)
        offset = 0
        while offset < len(raw):
            wd, mask, cookie, length = struct.unpack_from('iIII', raw, offset)
            name = raw[offset + 16:offset + 16 + length].split(b'\0')[0].decode()
            offset += 16 + length
            if wd == root_watch and name.startswith('checkpoint_'):
                try:
                    step = int(name.split('_')[1])
                    if step > 0 and step % 100 == 0:
                        return
                except ValueError:
                    pass
            if wd == supervisor_watch:
                events = [json.loads(x) for x in tail(ROOT / 'supervisor.jsonl', 3)]
                if any(e['event'] in important and e['time'] > last_important_event_time for e in events):
                    return

event('monitor_started', pid=os.getpid(), run_id=RUN_ID, routine_period_seconds=PERIOD,
      wake_mode='30-minute-timer-or-important-filesystem-event', destination=REMOTE, drive_parent_id=DRIVE_PARENT)
atomic_json(MON / 'monitor_identity.json', dict(proc_identity(os.getpid()), run_id=RUN_ID))
pending = None
pending_key = None
retry_at = {}
last_terminal = None
last_important_event_time = time.time()
event_fd, root_watch, supervisor_watch = configure_event_wait()
previous_status = read_json(MON / 'latest_status.json', {})
next_routine = time.monotonic() + max(0, previous_status.get('time', 0) + PERIOD - time.time())
self_health('monitor-started-existing-cadence-preserved')
with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='drive_backup') as pool:
    while not stop and not (MON / 'STOP').exists():
        try:
            if time.monotonic() >= next_routine:
                routine()
                next_routine = time.monotonic() + PERIOD
            if pending is not None and pending.done():
                try:
                    pending.result()
                except Exception as exc:
                    event('upload_failed_retry_pending', target=pending_key, error=str(exc))
                    atomic_json(MON / 'last_upload_failure.json', {'time': time.time(), 'target': pending_key, 'error': str(exc)})
                    if 'storageQuotaExceeded' in str(exc):
                        atomic_json(MON/'upload_blocked.json', {'time':time.time(),'reason':'storageQuotaExceeded','target':pending_key,'state':'blocked_no_write_retries','requires':'quota restored and explicit unblock after read-only verification'})
                    else:
                        retry_at[pending_key] = time.monotonic() + 300
                pending = pending_key = None
            if pending is None and (ROOT / 'base.json').exists() and not (MON/'upload_blocked.json').exists():
                if not (MON / 'base_upload_verified.json').exists() and time.monotonic() >= retry_at.get('base', 0):
                    pending_key, pending = 'base', pool.submit(ensure_base)
                    pending.add_done_callback(wake_after_upload)
                elif (MON / 'base_upload_verified.json').exists():
                    for path in sorted(ROOT.glob('checkpoint_*')):
                        try:
                            step = metadata(path)['step']
                        except Exception:
                            continue
                        key = 'step_%08d' % step
                        if step > 0 and step % 100 == 0 and not (MON / ('upload_%08d.verified.json' % step)).exists() and time.monotonic() >= retry_at.get(key, 0):
                            pending_key, pending = key, pool.submit(upload_checkpoint, path)
                            pending.add_done_callback(wake_after_upload)
                            break
            heartbeat()
            terminal = tail(ROOT / 'supervisor.jsonl', 1)
            if terminal and terminal[-1] != last_terminal:
                last_terminal = terminal[-1]
                row = json.loads(terminal[-1])
                if row['event'] in ('worker_exit', 'stopping_owned_group', 'bounded_invocation_finished', 'stop_reached'):
                    event('supervisor_event_observed', supervisor_event=row)
            last_important_event_time = time.time()
            if read_json(ROOT / 'latest.json', {}).get('step', 0) >= 600 and (MON / 'upload_00000600.verified.json').exists() and pending is None and not live_s1_supervisors():
                routine()
                event('S1_complete_all_milestones_uploaded', step=600)
                break
        except Exception as exc:
            event('monitor_check_failed', error=str(exc))
            next_routine=max(next_routine,time.monotonic()+60)
        future_retries = [t for t in retry_at.values() if t > time.monotonic()]
        sleep_until_important_event(min([next_routine, *future_retries]))
event('monitor_exited', signals=stop)
