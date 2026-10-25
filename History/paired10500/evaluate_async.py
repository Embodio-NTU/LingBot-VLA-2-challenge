"""Run checkpoint evaluations independently of training continuation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from History.paired10500.remote import ARMS, evaluation, service, write_json


def load_plan(control_dir):
    control_dir = Path(control_dir).resolve()
    plan = json.loads((control_dir / 'plan.json').read_text())
    root = Path(plan['root']).resolve()
    control_dir.relative_to(root)
    if set(plan['arms']) != set(ARMS):
        raise ValueError('Evaluation requires all three training arms')
    steps = sorted({11500} | {stage['stop_step'] for arm in plan['arms'].values()
                             for stage in arm['stages']})
    return control_dir, root, steps


def update_status(control_dir, **value):
    target = control_dir / 'evaluation-status.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(value, updated_utc=datetime.now(timezone.utc).isoformat()), indent=2))
    temporary.replace(target)


def prepare_staging(control_dir, root, step):
    records = {}
    for arm in ARMS:
        marker = control_dir / 'milestones' / str(step) / f'{arm}.json'
        if not marker.is_file():
            return None
        record = json.loads(marker.read_text())
        run = Path(record['run']).resolve()
        checkpoint = run / 'output/checkpoints' / f'global_step_{step}'
        if Path(record['saved_checkpoint']).resolve() != checkpoint:
            raise ValueError(f'{arm}: checkpoint does not match its recorded run')
        if record.get('stop_step', step) != step or not checkpoint.is_dir():
            raise ValueError(f'{arm}: milestone checkpoint is unavailable')
        run.relative_to(root)
        records[arm] = record
    staging = control_dir / f'evaluation-step{step}'
    staging.mkdir(exist_ok=True)
    for arm, record in records.items():
        target = Path(record['run']).resolve()
        link = staging / arm
        if link.is_symlink():
            if link.resolve() != target:
                raise ValueError(f'Existing evaluation link targets a different run: {link}')
        elif link.exists():
            raise FileExistsError(link)
        else:
            link.symlink_to(target, target_is_directory=True)
    manifest = staging / 'milestones.json'
    if not manifest.exists():
        write_json(manifest, records)
    return staging


def launch_services(control_dir, root, staging, step):
    attempt = str(staging.relative_to(root))
    prefix = f'lingbot-{root.name}-{control_dir.name}-step{step}'
    commands = {
        'evaluation': [sys.executable, '-u', str(Path(__file__).resolve()),
                       '--control-dir', str(control_dir), '--evaluate-step', str(step)],
        'probe': [sys.executable, '-u', '-m', 'History.paired10500.runner', 'probe',
                  '--root', str(root), '--attempt', attempt, '--stop-step', str(step)],
    }
    launches = {}
    for name, command in commands.items():
        unit = f'{prefix}-{name}'
        try:
            service(unit, command, staging / f'{name}-service.log',
                    dict(PYTHONPATH=str(root / 'code'), ATEN_CPU_CAPABILITY='avx2'))
            launches[name] = dict(unit=unit, launched=True)
        except Exception as error:
            launches[name] = dict(unit=unit, launched=False, error=repr(error))
    write_json(staging / 'launches.json', launches)
    return launches


def service_state(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'ActiveState',
                             '-p', 'ExecMainStatus', '-p', 'Result'], capture_output=True,
                            text=True, timeout=15)
    if result.returncode:
        raise RuntimeError(f'Unable to query {unit}: {result.stderr.strip()}')
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


def completed_services(staging, launches):
    outcomes = {}
    for name, launch in launches.items():
        if not launch['launched']:
            outcomes[name] = dict(passed=False, error=launch['error'])
            continue
        fields = service_state(launch['unit'])
        if fields.get('ActiveState') in ('active', 'activating', 'deactivating', 'reloading'):
            return None
        report = staging / ('evaluation-result.json' if name == 'evaluation' else 'probes/result.json')
        passed = fields.get('Result') == 'success' and fields.get('ExecMainStatus') == '0'
        outcomes[name] = dict(passed=passed and report.is_file(), service=fields)
        if report.is_file():
            try:
                outcomes[name]['report'] = json.loads(report.read_text())
                if name == 'evaluation':
                    outcomes[name]['passed'] &= outcomes[name]['report']['passed']
                else:
                    outcomes[name]['passed'] &= all(outcomes[name]['report']['outcomes'].get(arm, {}).get('passed', False)
                                                    for arm in ARMS)
            except Exception as error:
                outcomes[name].update(passed=False, error=f'Invalid result report: {error!r}')
        else:
            outcomes[name]['error'] = 'Service exited without a result report'
    return outcomes


def coordinator_tick(control_dir, root, steps):
    for step in steps:
        completed = control_dir / f'evaluation-step{step}-complete.json'
        if completed.is_file():
            continue
        staging = prepare_staging(control_dir, root, step)
        if staging is None:
            update_status(control_dir, state='waiting_checkpoints', step=step, training_unaffected=True)
            return False
        receipt = staging / 'launches.json'
        launches = json.loads(receipt.read_text()) if receipt.exists() else launch_services(control_dir, root, staging, step)
        outcomes = completed_services(staging, launches)
        if outcomes is None:
            update_status(control_dir, state='evaluating', step=step, training_unaffected=True)
            return False
        write_json(completed, dict(step=step, outcomes=outcomes, training_unaffected=True,
                                  rollback_advisory_only=True))
    update_status(control_dir, state='complete', training_unaffected=True, rollback_advisory_only=True)
    return True


def evaluate_step(control_dir, root, step):
    staging = control_dir / f'evaluation-step{step}'
    result = dict(step=step, training_unaffected=True, rollback_advisory_only=True)
    try:
        evaluation(SimpleNamespace(root=str(root), attempt=str(staging.relative_to(root)), stop_step=step))
        result.update(passed=True, gate=json.loads((staging / 'evaluation/gate.json').read_text()))
    except Exception as error:
        result.update(passed=False, error=repr(error), traceback=traceback.format_exc())
    write_json(staging / 'evaluation-result.json', result)
    return 0 if result['passed'] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--control-dir', required=True)
    parser.add_argument('--evaluate-step', type=int)
    parser.add_argument('--poll-seconds', type=float, default=30.)
    args = parser.parse_args()
    if socket.gethostname() != 'lyg2084':
        raise ValueError('Evaluation coordinator must run on a3')
    control_dir, root, steps = load_plan(args.control_dir)
    if args.evaluate_step is not None:
        return evaluate_step(control_dir, root, args.evaluate_step)
    while True:
        try:
            if coordinator_tick(control_dir, root, steps):
                return 0
        except Exception as error:
            update_status(control_dir, state='monitor_error', error=repr(error),
                          traceback=traceback.format_exc(), training_unaffected=True)
        time.sleep(max(1., args.poll_seconds))


if __name__ == '__main__':
    sys.exit(main())
