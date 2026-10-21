"""Independent checkpoint observer: probe failures never control training jobs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def effective_checkpoints(status, steps=(8500, 9000)):
    found = {}
    attempts = status.get('attempts', [])
    for position, attempt in enumerate(attempts):
        ceiling = attempts[position + 1]['resume_step'] if position + 1 < len(attempts) else max(steps)
        text = Path(attempt['log']).read_text(errors='replace')
        for step in steps:
            if not attempt['resume_step'] < step <= ceiling:
                continue
            checkpoint = Path(attempt['run']) / 'output/checkpoints' / f'global_step_{step}'
            saved = f'Distributed checkpoint saved at {checkpoint} successfully!' in text
            if saved and all((checkpoint / part / '.metadata').is_file() for part in ('model', 'optimizer')) and len(list((checkpoint / 'extra_state').glob('*.pt'))) == 8:
                found[step] = str(checkpoint)
    return found


def write_index(path, index):
    index['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(index, indent=2) + '\n')
    temporary.replace(path)


def run(config):
    if socket.gethostname() != config['hostname'] or os.getuid() != config['uid']:
        raise ValueError('Offline probe host/account mismatch')
    output = Path(config['output'])
    output.mkdir(parents=True, exist_ok=False)
    index = dict(version=1, inputs=config['inputs'], runs=[], errors=[], training_unaffected=True)
    index_path = output / 'index.json'
    write_index(index_path, index)
    while True:
        qualifications = [read_json(path) for path in config['qualification_results']]
        if all(result and result.get('passed') for result in qualifications):
            break
        failed = [str(Path(path).parent / 'error.json') for path in config['qualification_results']
                  if (Path(path).parent / 'error.json').exists()]
        if failed:
            index['errors'].append(dict(stage='qualification', evidence=failed))
            write_index(index_path, index)
            with (output / 'result.json').open('x') as stream:
                json.dump(dict(finished=True, passed=False, index=str(index_path), errors=index['errors']), stream, indent=2)
            return
        time.sleep(30)
    while True:
        statuses = {arm: read_json(path) for arm, path in config['training_statuses'].items()}
        selected = {arm: effective_checkpoints(status) if status else {} for arm, status in statuses.items()}
        pending = [(arm, step, checkpoint) for arm, checkpoints in selected.items() for step, checkpoint in sorted(checkpoints.items())
                   if not any(row['arm'] == arm and row['step'] == step and row['checkpoint'] == checkpoint for row in index['runs'])]
        if pending:
            arm, step, checkpoint = pending[0]
            occupied = subprocess.check_output(['nvidia-smi', '--id', str(config['gpu']), '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
            if occupied:
                time.sleep(30)
                continue
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            destination = output / f'{arm}_{step}_{stamp}'
            log = destination.with_suffix('.log')
            command = [config['python'], '-m', 'History.offline_probes', 'run', '--inputs', config['inputs'],
                       '--checkpoint', checkpoint, '--output', str(destination)]
            entry = dict(arm=arm, step=step, checkpoint=checkpoint, output=str(destination), log=str(log), status='running')
            index['runs'].append(entry)
            write_index(index_path, index)
            try:
                with log.open('xb') as stream:
                    completed = subprocess.run(command, cwd=config['repo'], env=dict(os.environ, **config['env']),
                                               stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, timeout=3600)
                result = read_json(destination / 'result.json')
                entry.update(status='passed' if completed.returncode == 0 and result and result.get('passed') else 'failed',
                             exit_code=completed.returncode)
                if entry['status'] == 'failed':
                    entry['error'] = read_json(destination / 'error.json') or dict(error='Probe process failed; see log')
            except Exception as error:
                entry.update(status='failed', error=dict(error=repr(error), traceback=traceback.format_exc()))
            write_index(index_path, index)
            continue
        training_finished = all(status and status.get('status') in ('complete', 'history_abandoned', 'needs_infrastructure_repair') for status in statuses.values())
        if training_finished:
            for arm, checkpoints in selected.items():
                for step in (8500, 9000):
                    if step not in checkpoints:
                        index['errors'].append(dict(arm=arm, step=step, error='No complete saved checkpoint'))
            write_index(index_path, index)
            passed = not index['errors'] and all(row['status'] == 'passed' for row in index['runs'])
            with (output / 'result.json').open('x') as stream:
                json.dump(dict(finished=True, passed=passed, index=str(index_path)), stream, indent=2)
            return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    try:
        run(config)
    except Exception as error:
        traceback.print_exc()
        path = Path(config['output']) / 'service_error.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open('x') as stream:
                json.dump(dict(error=repr(error), traceback=traceback.format_exc(), training_unaffected=True), stream, indent=2)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
