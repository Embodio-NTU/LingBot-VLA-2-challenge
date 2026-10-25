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

ENTITY = 'lingbot-challenge'
PROJECT = 'lingbot-prismwam'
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
            anchor_scale=group[0]['anchor_action_scale']
            if not 0.2-1e-12<=anchor_scale<=1. or any(x['anchor_action_scale']!=anchor_scale for x in group):raise ValueError('Rank action-anchor schedule mismatch')
            if not math.isclose(train[step]['train/total_loss'],train[step]['train/action_flow']+.5*anchor_scale*train[step]['train/action_anchor']+.5*train[step]['train/depth_anchor'],rel_tol=2e-5,abs_tol=1e-6):raise ValueError('Objective arithmetic mismatch')
            train[step]['train/action_anchor_coefficient']=.5*anchor_scale
            for key in ('prefix_lr','prefix_grad_norm','unused_prefix_tensors'):
                train[step]['train/'+key]=group[0][key]
            for name,weight in zip(names,(0.,1.,.5,.5*anchor_scale)):
                train[step]['train/weighted_'+name]=weight*train[step]['train/'+name]
            train[step]['train/scheduled_gain']=group[0]['scheduled_gain']
            if any(x['scheduled_gain']!=group[0]['scheduled_gain'] for x in group):raise ValueError('Rank gain mismatch')
            train[step]['train/peak_allocated_gib']=max(x['peak_allocated_GiB'] for x in group)
            train[step]['train/peak_reserved_gib']=max(x['peak_reserved_GiB'] for x in group)
        for path in sorted(attempt.glob('validation_*.json')):
            val = read(path)
            if val['step'] <= cap and val['step'] not in validation:
                validation[val['step']] = val
    if set(train) != set(range(1, cap + 1)):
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
        data['validation/star_depth_deviation_mean']=sum(v['star_depth_deviation_mean']*v['heldout_windows'] for v in val['ranks'])/data['validation/heldout_windows']
        data['validation/scheduled_gain']=val['ranks'][0]['scheduled_gain']
        data['validation/cases'] = sum(map(len, groups.values()))
        lang=[v for v in val['ranks'] if v.get('swapped_instruction_windows',0)>0]
        count=sum(v['swapped_instruction_windows'] for v in lang)
        data['validation/swapped_instruction_windows']=count
        if count:
            for key in ('swapped_instruction_action_loss_delta','swapped_instruction_depth_loss_delta','swapped_instruction_action_deviation_delta'):
                data['validation/'+key]=sum(v[key]*v['swapped_instruction_windows'] for v in lang)/count
        events['validation:%d' % step] = data
    committed = {x['step'] for x in rows(root / 'supervisor.jsonl') if x['event'] == 'checkpoint_decision' and x['step'] <= cap}
    committed.add(cap)
    for step in committed:
        events['checkpoint:%d' % step] = {'optimizer_step': step, 'checkpoint/committed_step': step}
    for path in sorted((root / 'monitor').glob('upload_*.verified.json')):
        receipt = read(path)
        if receipt['step'] <= cap:
            events['drive:%d' % receipt['step']] = {'optimizer_step': receipt['step'], 'backup/drive_verified_step': receipt['step'],
                'backup/drive_files': len(receipt['files']) if isinstance(receipt['files'],dict) else receipt['files'], 'backup/drive_bytes': receipt['bytes']}
    return cap, events

def sanitized_config(root):
    base = read(root / 'base.json')['provenance']
    return {'training_run_id': read(root / 'owner.json')['run_id'], 'stage': 'segment_residual_v3_from_v2_405', 'training_config': base['config'],
        'global_batch': 1024, 'maximum_gpus': 8, 'total_optimizer_updates': 600,
        'vae_channels_last': base['config']['vae_channels_last'], 'data_manifest_sha256': base['data_manifest']['sha256'],
        'frozen_loaded_weights_sha256': base['frozen_loaded_weights_sha256'],
        'initialization': base['init_from']['source'], 'migrated_keys':base['init_from']['regrafted'],
        'training_base_sha256': file_hash(root / 'base.json'), 'logging': 'external CPU, committed history only',
        'training_component_losses': 'sample-weighted across all ranks; action1 depth0 depth_anchor0.5 action_anchor0.5 hold150 then cosine to0.1; anchors are velocity MSE, not KL',
        'historical_gpu_telemetry': 'not reconstructed', 'validation_definition': '50 held-out windows; paired CLIP/VLM diagnostics'}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--expected-run-id', required=True)
    args = parser.parse_args()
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
    if owner != args.expected_run_id or read(root/'owner.json')['format'] != 'port_v3_split_resume_v1':
        raise ValueError('Wrong run or checkpoint format')
    run_id = 'port-v3-' + owner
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
                if api.viewer.username != 'jzheng025':
                    raise ValueError('Authenticated account differs from authorized new identity')
                privacy = api._service_api.execute_graphql('query($e:String!,$p:String!){project(entityName:$e,name:$p){entityName name access readOnly}}', variables={'e': ENTITY, 'p': PROJECT})['project']
                if not privacy or privacy['entityName'] != ENTITY or privacy['access'] != 'PRIVATE' or privacy['readOnly']:
                    raise ValueError('Authorized team/project is not PRIVATE and writable')
                settings = wandb.Settings(base_url=API_URL, x_disable_stats=True, x_disable_meta=True,
                    x_disable_machine_info=True, disable_code=True, save_code=False, disable_git=True,
                    disable_job_creation=True, console='off', silent=True, ignore_globs=['*'])
                active = wandb.init(entity=ENTITY, project=PROJECT, id=run_id, resume='allow',
                    name='Port v3 from v2 checkpoint405 global1024 ' + owner[:8], job_type='metrics-sidecar',
                    config=sanitized_config(root), dir=str(directory), settings=settings)
                if active is None or active.entity != ENTITY or active.project != PROJECT or active.id != run_id:
                    raise ValueError('W&B initialized to an unexpected destination')
                submitted.clear()
                active.define_metric('optimizer_step')
                for prefix in ('train/*', 'validation/*', 'elastic/*', 'checkpoint/*', 'backup/*'):
                    active.define_metric(prefix, step_metric='optimizer_step', step_sync=False)
                atomic(directory / 'run_verified.json', {'time': time.time(), 'username': 'jzheng025',
                    'entity': active.entity, 'project': active.project, 'run_id': active.id,
                    'run_url': active.url, 'api_base_url': API_URL, 'visibility': 'PRIVATE',
                    'only_metrics_and_sanitized_config': True})
            remote = api.run(run_path)
            # This 600-update run has fewer than 1000 event rows. The plain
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
            if complete and cap >= 600 and set(events) <= set(acknowledged):
                break
        except Exception as exc:
            error = (type(exc).__name__ + ': ' + str(exc)).replace(secret, '[REDACTED]') if secret else type(exc).__name__
            atomic(directory / 'logger_status.json', {'time': time.time(), 'pid': os.getpid(), 'error': error[:1000], 'nonfatal_to_training': True})
            print(json.dumps({'event': 'logging_error_training_unaffected', 'error': error[:1000]}), flush=True)
            # A transient API or ledger read failure must not mark healthy
            # training crashed. Preserve the same active run and retry reads;
            # deterministic data errors remain visible in logger_status.json.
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
