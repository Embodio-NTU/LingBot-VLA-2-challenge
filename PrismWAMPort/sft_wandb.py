"""Independent CPU metrics logger. Never launches or signals training processes."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

ENTITY = PROJECT = EXPECTED_USER = None
API_URL = 'https://api.wandb.ai'

def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default

def rows(path):
    try:
        text = Path(path).read_text()
    except FileNotFoundError:
        return []
    result = []
    for line in text.splitlines(keepends=True):
        try:
            result.append(json.loads(line))
        except ValueError:
            if line.endswith('\n'):
                raise
    return result

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic(path, value):
    path = Path(path)
    pending = path.with_name(path.name + '.tmp.%s' % os.getpid())
    with pending.open('w') as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)

def checkpoint_cap(root):
    owner = read(root / 'owner.json')
    latest = read(root / 'latest.json')
    cp = root / latest['name']
    manifest, complete = read(cp / 'manifest.json'), read(cp / 'COMPLETE.json')
    if cp.is_symlink() or manifest['run_id'] != owner['run_id'] or manifest['step'] != latest['step']:
        raise ValueError('Checkpoint ownership/progress mismatch')
    if complete['manifest_sha256'] != file_hash(cp / 'manifest.json'):
        raise ValueError('Checkpoint completion metadata mismatch')
    if manifest['base_sha256'] != file_hash(root / 'base.json'):
        raise ValueError('Checkpoint base reference mismatch')
    for name, info in manifest['files'].items():
        if Path(name).name != name or (cp / name).is_symlink() or (cp / name).stat().st_size != info['bytes']:
            raise ValueError('Checkpoint payload size/path mismatch')
    return manifest['step']

def collect_events(root):
    """Commit-gated canonical history; later resumes replace discarded tails."""
    root = Path(root)
    cap = checkpoint_cap(root)
    train, validation = {}, {}
    attempts = sorted(root.glob('attempt_*/launch.json'), key=lambda p: read(p)['time'])
    for attempt_index, launch_path in enumerate(attempts):
        attempt, launch = launch_path.parent, read(launch_path)
        resumed = read(attempt / 'resume_rank0.json')
        if '--resume' in launch.get('command', []) and not resumed:
            # A loading worker has no publishable new progress yet.
            continue
        if resumed:
            start = resumed['step']
            train = {s: v for s, v in train.items() if s <= start}
            validation = {s: v for s, v in validation.items() if s <= start}
        world = len(launch['gpus'])
        rank_rows = {rank: {x['step']: x for x in rows(attempt / ('updates_rank%d.jsonl' % rank))} for rank in range(world)}
        common = set.intersection(*(set(v) for v in rank_rows.values()))
        for step in sorted(common):
            if step > cap:
                continue
            group = [rank_rows[rank][step] for rank in range(world)]
            if any(x['world'] != world or x['rank'] != rank or x['global_batch'] != 1024 or x['global_cursor'] != step * 1024 for rank, x in enumerate(group)):
                raise ValueError('Rank/update/global-batch mismatch')
            if sum(x['local_samples'] for x in group) != 1024:
                raise ValueError('Incomplete global sample count')
            if any(x['sft_step']!=step-500 or x['lr_groups']!=group[0]['lr_groups'] for x in group):
                raise ValueError('SFT stage/group LR disagreement')
            if not all(math.isfinite(v) for v in group[0]['lr_groups'].values()):
                raise ValueError('Nonfinite group LR')
            if not all(math.isfinite(x[k]) for x in group for k in ('local_loss_sum', 'grad_norm', 'seconds', 'lr')):
                raise ValueError('Nonfinite training statistic')
            train[step] = {'optimizer_step': step, 'train/total_loss': sum(x['local_loss_sum'] for x in group) / 1024,
                'train/lr': group[0]['lr'], 'train/grad_norm_before_clip': group[0]['grad_norm'],
                'train/update_seconds': max(x['seconds'] for x in group), 'train/global_samples': 1024,
                'train/global_cursor': step * 1024, 'elastic/world_size': world, 'elastic/attempt_index': attempt_index}
            names=('depth_flow','action_flow','depth_anchor','action_anchor')
            for i,name in enumerate(names):
                values=[x['objective_parts_mean'][i] for x in group]
                if not all(math.isfinite(v) for v in values):raise ValueError('Nonfinite objective component')
                train[step]['train/'+name]=sum(v*x['local_samples'] for v,x in zip(values,group))/1024
            if not math.isclose(train[step]['train/total_loss'],train[step]['train/action_flow']+train[step]['train/action_anchor']+.1*train[step]['train/depth_anchor'],rel_tol=2e-5,abs_tol=1e-6):raise ValueError('Objective arithmetic mismatch')
            train[step]['sft_step']=step-500
            for name,value in group[0]['lr_groups'].items():
                train[step]['train/lr_'+name]=value
            train[step]['train/weighted_depth_anchor']=.1*train[step]['train/depth_anchor']
            train[step]['train/weighted_depth_flow']=0.
            train[step]['train/weighted_action_flow']=train[step]['train/action_flow']
            train[step]['train/weighted_action_anchor']=train[step]['train/action_anchor']
            train[step]['train/peak_allocated_gib']=max(x['peak_allocated'] for x in group)/2**30
            train[step]['train/peak_reserved_gib']=max(x['peak_reserved'] for x in group)/2**30
        for path in sorted(attempt.glob('validation_*.json')):
            val = read(path)
            if val['step'] <= cap and val['step'] not in validation:
                validation[val['step']] = val
    if set(train) != set(range(501, cap + 1)):
        raise ValueError('Committed training history has missing updates')
    events = {'train:%d' % step: data for step, data in train.items()}
    for step, val in validation.items():
        data = {'optimizer_step': step, 'validation/heldout_windows': sum(v.get('heldout_windows', 0) for v in val['ranks'])}
        groups = {}
        for rank in val['ranks']:
            for case in rank.get('cases', []):
                key = ('clip_dropped' if case['clip_dropped'] else 'clip_present') + ('/vlm_on' if case['vlm_on'] else '/vlm_off')
                groups.setdefault(key, []).append(case['losses'])
        for group, losses in groups.items():
            if not all(math.isfinite(x) for pair in losses for x in pair):
                raise ValueError('Nonfinite validation statistic')
            data['validation/' + group + '/depth_loss'] = sum(x[0] for x in losses) / len(losses)
            data['validation/' + group + '/action_loss'] = sum(x[1] for x in losses) / len(losses)
        data['validation/star_action_deviation_mean']=sum(v['star_action_deviation_mean']*v['heldout_windows'] for v in val['ranks'])/data['validation/heldout_windows']
        data['validation/cases'] = sum(map(len, groups.values()))
        events['validation:%d' % step] = data
    committed = {x['step'] for x in rows(root / 'supervisor.jsonl') if x['event'] == 'checkpoint_decision' and x['step'] <= cap}
    committed.add(cap)
    for step in committed:
        events['checkpoint:%d' % step] = {'optimizer_step': step, 'checkpoint/committed_step': step}
    for path in sorted((root / 'monitor').glob('upload_*.verified.json')):
        receipt = read(path)
        if receipt['step'] <= cap:
            events['drive:%d' % receipt['step']] = {'optimizer_step': receipt['step'], 'backup/drive_verified_step': receipt['step'],
                'backup/drive_files': receipt['files'], 'backup/drive_bytes': receipt['bytes']}
    return cap, events

def sanitized_config(root):
    base = read(root / 'base.json')['provenance']
    return {'training_run_id': read(root / 'owner.json')['run_id'], 'stage':'PlanB-joint-SFT','parent_run_id':base['parent']['run_id'],'parent_step':500, 'training_config': base['config'],
        'global_batch': 1024, 'maximum_gpus': 8, 'total_optimizer_updates': 3000,'stage_optimizer_updates':2500,
        'trainable_parameters':base['trainable_parameters'],'parameter_groups':base['parameter_groups'],
        'vae_channels_last': base['config']['vae_channels_last'], 'data_manifest_sha256': base['run_policy']['manifest_sha256'],
        'frozen_loaded_weights_sha256': base['frozen_loaded_weights_sha256'],
        'training_base_sha256': file_hash(root / 'base.json'), 'logging': 'external CPU, committed history only',
        'training_component_losses': 'sample-weighted across all ranks; action flow1 + fixed original-Star action velocity MSE1 + depth velocity MSE0.1; pseudo-depth flow0',
        'historical_gpu_telemetry': 'not reconstructed', 'validation_definition': '50 held-out windows; paired CLIP/VLM diagnostics'}

def main():
    global ENTITY,PROJECT,EXPECTED_USER
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    for name in ('entity','project','expected-user','expected-run-id'):parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    ENTITY,PROJECT,EXPECTED_USER=args.entity,args.project,args.expected_user
    root = args.root.resolve()
    directory = root / 'monitor/wandb_activation'
    directory.mkdir(exist_ok=True)
    lock = (directory / 'logger.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['WANDB_BASE_URL'] = API_URL
    os.environ['WANDB_ENTITY'] = ENTITY
    os.environ['WANDB_PROJECT'] = PROJECT
    os.environ['WANDB_SILENT'] = 'true'
    os.environ.pop('WANDB_API_KEY', None)  # Explicitly use the user's existing netrc, never a stale inherited key.
    import netrc
    import wandb
    owner = read(root / 'owner.json')['run_id']
    assert owner==args.expected_run_id and read(root/'owner.json')['format']=='planb_sft_sharded_v1','Wrong SFT run'
    run_id = 'sft-' + owner
    run_path = ENTITY + '/' + PROJECT + '/' + run_id
    stopping = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, f: stopping.append(s))
    state_path = directory / 'logger_ledger.json'
    state = read(state_path, {'training_run_id': owner, 'events': {}, 'next_internal_step': 0})
    if state['training_run_id'] != owner:
        raise ValueError('Logger ledger belongs to another run')
    atomic(directory / 'logger_identity.json', {'pid': os.getpid(), 'uid': os.getuid(), 'training_run_id': owner,
        'start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]), 'wandb_run_id': run_id})
    active, api, submitted = None, None, set()
    secret = ''
    while not stopping:
        emitted = 0
        try:
            if active is None:
                creds = netrc.netrc()
                auth = creds.authenticators('api.wandb.ai') or creds.authenticators('wandb.ai')
                secret = auth[2] if auth else ''
                if not secret:
                    raise ValueError('No existing W&B credential')
                api = wandb.Api(api_key=secret, timeout=15)
                if api.viewer.username != EXPECTED_USER:
                    raise ValueError('Authenticated account differs from authorized new identity')
                privacy = api._service_api.execute_graphql('query($e:String!,$p:String!){project(entityName:$e,name:$p){entityName name access readOnly}}', variables={'e': ENTITY, 'p': PROJECT})['project']
                if not privacy or privacy['entityName'] != ENTITY or privacy['access'] != 'PRIVATE' or privacy['readOnly']:
                    raise ValueError('Authorized team/project is not PRIVATE and writable')
                settings = wandb.Settings(base_url=API_URL, x_disable_stats=True, x_disable_meta=True,
                    x_disable_machine_info=True, disable_code=True, save_code=False, disable_git=True,
                    disable_job_creation=True, console='off', silent=True, ignore_globs=['*'])
                active = wandb.init(entity=ENTITY, project=PROJECT, id=run_id, resume='allow',
                    name='PlanB SFT parent500 global1024 '+owner[:8], job_type='metrics-sidecar',
                    config=sanitized_config(root), dir=str(directory), settings=settings)
                if active is None or active.entity != ENTITY or active.project != PROJECT or active.id != run_id:
                    raise ValueError('W&B initialized to an unexpected destination')
                submitted.clear()
                active.define_metric('optimizer_step')
                for prefix in ('train/*', 'validation/*', 'elastic/*', 'checkpoint/*', 'backup/*'):
                    active.define_metric(prefix, step_metric='optimizer_step', step_sync=False)
                atomic(directory / 'run_verified.json', {'time': time.time(), 'username': EXPECTED_USER,
                    'entity': active.entity, 'project': active.project, 'run_id': active.id,
                    'run_url': active.url, 'api_base_url': API_URL, 'visibility': 'PRIVATE',
                    'only_metrics_and_sanitized_config': True})
            remote = api.run(run_path)
            # This 3000-update run has fewer than 4000 event rows. The plain
            # server history query avoids the SDK bulk scanner's automatic
            # parquet-export artifact and repeated downloaded-cache rows.
            remote_history = remote.history(samples=10000, pandas=False)
            keyed=[row for row in remote_history if 'event_key' in row]
            acknowledged = {row['event_key']: row['_step'] for row in keyed}
            if len(keyed)!=len(acknowledged):raise ValueError('Duplicate remote event keys; stop publication for review')
            if len(acknowledged) >= 10000:
                raise ValueError('Unexpected history volume; explicit pagination required')
            if acknowledged:
                state['next_internal_step'] = max(state['next_internal_step'], max(acknowledged.values()) + 1)
            cap, events = collect_events(root)
            published_train_steps = [int(key.split(':')[1]) for key in acknowledged if key.startswith('train:')]
            if published_train_steps and max(published_train_steps) > cap:
                raise ValueError('Checkpoint rollback below published committed history; manual reconciliation required')
            emitted = 0
            for key, payload in sorted(events.items(), key=lambda item: (item[1]['optimizer_step'], item[0])):
                previous = state['events'].get(key)
                if key in acknowledged:
                    if key.startswith('train:') and previous and previous['payload_sha256'] != digest(payload):
                        raise ValueError('Canonical committed update changed; manual reconciliation required')
                    state['events'][key] = {'internal_step': acknowledged[key], 'payload_sha256': digest(payload), 'remote_verified': True}
                    continue
                if key in submitted:
                    continue
                if previous and not previous.get('remote_verified'):
                    internal=previous['internal_step']
                    if internal < int(active.step):
                        continue  # SDK/server may still be acknowledging; never duplicate a submitted event.
                else:
                    internal = max(int(active.step), state['next_internal_step'])
                state['events'][key] = {'internal_step': internal, 'payload_sha256': digest(payload), 'remote_verified': False}
                state['next_internal_step'] = internal + 1
                atomic(state_path, state)  # Durable intent precedes asynchronous publication.
                active.log(dict(payload, event_key=key), step=internal, commit=True)
                submitted.add(key)
                emitted += 1
            atomic(state_path, state)
            atomic(directory / 'logger_status.json', {'time': time.time(), 'pid': os.getpid(), 'training_run_id': owner,
                'run_url': active.url, 'committed_cap': cap, 'canonical_events': len(events),
                'remote_verified_events': len(acknowledged), 'pending_events': len(set(events) - set(acknowledged)),
                'last_remote_training_step': max(published_train_steps, default=0), 'new_events_submitted': emitted,
                'error': None, 'nonfatal_to_training': True})
            if emitted:
                print(json.dumps({'event': 'metrics_submitted', 'cap': cap, 'events': emitted, 'run_url': active.url}), flush=True)
            complete = any(row.get('event') == 'S1_complete_all_milestones_uploaded' for row in rows(root / 'monitor/events.jsonl')[-4:])
            if complete and cap >= 3000 and set(events) <= set(acknowledged):
                break
        except Exception as exc:
            error = (type(exc).__name__ + ': ' + str(exc)).replace(secret, '[REDACTED]') if secret else type(exc).__name__
            atomic(directory / 'logger_status.json', {'time': time.time(), 'pid': os.getpid(), 'error': error[:1000], 'nonfatal_to_training': True})
            print(json.dumps({'event': 'logging_error_training_unaffected', 'error': error[:1000]}), flush=True)
            if active is not None:
                try:
                    active.finish(exit_code=1)
                except Exception:
                    pass
            active = None
        # Only CPU file/API work; no training, GPU sampling, or monitor ownership.
        for _ in range(10 if 'emitted' in locals() and emitted else 60):
            if stopping:
                break
            time.sleep(1)
    if active is not None:
        active.finish()
    atomic(directory / 'logger_exit.json', {'time': time.time(), 'signals': stopping})

if __name__ == '__main__':
    main()
