"""Resume audited training milestones without waiting for evaluation results."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import traceback

from History.paired10500.remote import ARMS, train, write_json
from History.paired10500.runner import complete_checkpoint


def validate_checkpoint(checkpoint, step):
    checkpoint = Path(checkpoint)
    complete_checkpoint(checkpoint, step)
    expected = {f'extra_state_rank_{rank}.pt' for rank in range(8)}
    files = list((checkpoint / 'extra_state').glob('*.pt'))
    if {path.name for path in files} != expected or any(path.stat().st_size == 0 for path in files):
        raise ValueError(f'Missing or empty rank state: {checkpoint}')
    for part in ('model', 'optimizer'):
        folder = checkpoint / part
        shards = list(folder.glob('*.distcp'))
        if not (folder / '.metadata').stat().st_size or not shards or any(path.stat().st_size == 0 for path in shards):
            raise ValueError(f'Missing or empty checkpoint data: {folder}')


def read_plan(control_dir, arm):
    plan = json.loads((control_dir / 'plan.json').read_text())
    if plan.get('evaluation_policy') != 'asynchronous_no_gate':
        raise ValueError('Explicit asynchronous_no_gate policy required')
    spec = plan['arms'][arm]
    step = spec['resume_step']
    if step not in (10500, 11500, 12500) or spec.get('scale') != 1.:
        raise ValueError('Unexpected audited resume step or learning-rate scale')
    for stage in spec['stages']:
        if stage['stop_step'] != step + 1000 or stage['stop_step'] > 13500:
            raise ValueError('Expected consecutive 1000-step milestones through 13500')
        if Path(stage['attempt']).name != stage['attempt']:
            raise ValueError('Attempt must be a single directory name')
        step = stage['stop_step']
    if step != 13500 or not spec['stages']:
        raise ValueError('Plan must finish at 13500')
    return plan, spec


def status(control_dir, name, **fields):
    target = control_dir / f'{name}-status.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(fields, updated_utc=datetime.now(timezone.utc).isoformat()), indent=2))
    temporary.replace(target)


def service_state(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'ActiveState',
                             '-p', 'ExecMainStatus', '-p', 'Result'],
                            capture_output=True, text=True, check=True)
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


def wait_training(record):
    checkpoint = Path(record['run']) / 'output/checkpoints' / f"global_step_{record['stop_step']}"
    while True:
        state = service_state(record['unit'])
        if state.get('ActiveState') not in ('active', 'activating', 'deactivating'):
            if state.get('ActiveState') != 'inactive' or state.get('ExecMainStatus') != '0' or state.get('Result') != 'success':
                raise RuntimeError(f'Training service failed: {record["unit"]}, {state}')
            validate_checkpoint(checkpoint, record['stop_step'])
            message = f'Distributed checkpoint saved at {checkpoint} successfully!'
            if message not in Path(record['log']).read_text(errors='replace'):
                raise ValueError(f'Checkpoint lacks successful-save evidence: {checkpoint}')
            return str(checkpoint)
        time.sleep(15)


def run_worker(control_dir, arm):
    control_dir = Path(control_dir).resolve()
    plan, spec = read_plan(control_dir, arm)
    root = Path(plan['root'])
    checkpoint, resume_step = spec['checkpoint'], spec['resume_step']
    validate_checkpoint(checkpoint, resume_step)
    for stage in spec['stages']:
        stop_step, attempt = stage['stop_step'], stage['attempt']
        marker = control_dir / 'milestones' / str(stop_step) / f'{arm}.json'
        marker.parent.mkdir(parents=True, exist_ok=True)
        record_file = (root / attempt / arm).with_suffix('.launch.json')
        expected = dict(arm=arm, run=str(root / attempt / arm), resume_step=resume_step,
                        stop_step=stop_step, scale=spec['scale'], checkpoint=checkpoint)
        if marker.is_file():
            record = json.loads(marker.read_text())
            if any(record.get(key) != value for key, value in expected.items()):
                raise ValueError(f'Existing completion differs from the audited plan: {marker}')
            checkpoint = record['saved_checkpoint']
            validate_checkpoint(checkpoint, stop_step)
        else:
            status(control_dir, arm, state='starting', attempt=attempt, **expected)
            if not record_file.exists():
                train(argparse.Namespace(root=str(root), attempt=attempt, **expected))
            record = json.loads(record_file.read_text())
            if any(record.get(key) != value for key, value in expected.items()):
                raise ValueError(f'Existing launch differs from the audited plan: {record_file}')
            status(control_dir, arm, state='training', evaluation_gate=False, **record)
            checkpoint = wait_training(record)
            write_json(marker, dict(record, saved_checkpoint=checkpoint, evaluation_gate=False))
        resume_step = stop_step
        status(control_dir, arm, state='checkpoint_complete', step=resume_step,
               checkpoint=checkpoint, evaluation_gate=False)
    status(control_dir, arm, state='complete', step=resume_step, checkpoint=checkpoint,
           evaluation_gate=False)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-dir', required=True, type=Path)
    parser.add_argument('--arm', required=True, choices=ARMS)
    args = parser.parse_args()
    with (args.control_dir / f'{args.arm}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run_worker(args.control_dir, args.arm)
        except Exception as error:
            status(args.control_dir, args.arm, state='failed', error=repr(error), traceback=traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
