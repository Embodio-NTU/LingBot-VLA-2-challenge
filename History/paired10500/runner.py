"""Three checkpoint barriers coordinate both workers without cross-node SSH."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from .remote import ARMS, train, evaluation, write_json, service


def wait_json(path):
    path = Path(path)
    while not path.is_file():
        time.sleep(30)
    return json.loads(path.read_text())


def status(root, name, value):
    target = root / 'control' / f'{name}-status.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(value, updated_utc=datetime.now(timezone.utc).isoformat()), indent=2))
    temporary.replace(target)


def complete_checkpoint(path, step):
    path = Path(path)
    if len(list((path / 'extra_state').glob('*.pt'))) != 8:
        raise ValueError('Incomplete rank extras after training exit')
    if any(not (path / part / '.metadata').is_file() for part in ('model', 'optimizer')):
        raise ValueError('Incomplete DCP after training exit')
    if path.name != f'global_step_{step}':
        raise ValueError('Wrong checkpoint milestone')


def worker(args):
    root = Path(args.root)
    settings = json.loads((root / 'control/evaluation.json').read_text())
    checkpoint = settings['bootstrap']
    resume_step, stop_step, retry, scale = 10500, 11500, 0, 1.
    while stop_step <= 13500:
        attempt = f'step{stop_step}-retry{retry}'
        status(root, args.arm, dict(state='starting', attempt=attempt, resume_step=resume_step,
            stop_step=stop_step, checkpoint=checkpoint, scale=scale))
        request = argparse.Namespace(root=str(root), attempt=attempt, arm=args.arm, checkpoint=checkpoint,
                                     resume_step=resume_step, stop_step=stop_step, scale=scale)
        train(request)
        record = json.loads((root / attempt / args.arm).with_suffix('.launch.json').read_text())
        status(root, args.arm, dict(state='training', **record))
        saved = Path(record['run']) / 'output/checkpoints' / f'global_step_{stop_step}'
        while True:
            if saved.is_dir() and f'Distributed checkpoint saved at {saved} successfully!' in Path(record['log']).read_text(errors='replace'):
                complete_checkpoint(saved, stop_step)
            result = subprocess.run(['systemctl', '--user', 'show', record['unit'],
                '-p', 'ActiveState', '-p', 'ExecMainStatus', '-p', 'Result'], capture_output=True, text=True)
            fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            if fields.get('ActiveState') not in ('active', 'activating', 'deactivating'):
                recorded_save = saved.is_dir() and f'Distributed checkpoint saved at {saved} successfully!' in Path(record['log']).read_text(errors='replace')
                if not recorded_save or fields.get('ActiveState') == 'failed':
                    raise RuntimeError(f'Training service failed: {record}, {fields}')
                break
            time.sleep(30)
        complete_checkpoint(saved, stop_step)
        write_json(root / attempt / f'{args.arm}-complete.json', dict(record, saved_checkpoint=str(saved)))
        status(root, args.arm, dict(state='waiting_clean_gate', **record, saved_checkpoint=str(saved)))
        gate = wait_json(root / attempt / 'evaluation/gate.json')
        if gate['rollback_required'] and retry == 0:
            retry, scale = 1, .5
            status(root, args.arm, dict(state='rollback_once', from_step=stop_step, to_step=resume_step,
                                       checkpoint=checkpoint, scale=scale))
            continue
        checkpoint, resume_step = str(saved), stop_step
        stop_step += 1000
    status(root, args.arm, dict(state='complete', step=13500, checkpoint=checkpoint, rollback_used=bool(retry)))


def probe(args):
    root = Path(args.root)
    output = root / args.attempt / 'probes'
    output.mkdir(exist_ok=False)
    config = json.loads((root / 'control/evaluation.json').read_text())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', ATEN_CPU_CAPABILITY='avx2', PYTHONHASHSEED='42',
        PYTHONPATH=f'{root}/code:{root}/code/Training:{root}/smoke-history/source')
    outcomes = {}
    for arm in ARMS:
        checkpoint = root / args.attempt / arm / 'output/checkpoints' / f'global_step_{args.stop_step}'
        with (output / f'{arm}.log').open('x') as stream:
            try:
                result = subprocess.run([config['model_env'] + '/bin/python', '-u', '-m',
                    'History.offline_probes', 'run', '--inputs', str(root / 'frozen-probes'),
                    '--checkpoint', str(checkpoint), '--output', str(output / arm)],
                    env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=7200)
                outcomes[arm] = dict(exit_code=result.returncode, passed=result.returncode == 0)
            except Exception as error:
                outcomes[arm] = dict(passed=False, error=repr(error))
    if all(item['passed'] for item in outcomes.values()):
        rows = {arm:[json.loads(line) for path in (output / arm).glob('fixed_probes_rank*.jsonl')
                     for line in path.read_text().splitlines()] for arm in outcomes}
        means = {}
        for arm, records in rows.items():
            means[arm] = {}
            for condition in ('normal', 'off', 'other_episode', 'oscillation'):
                losses = [loss for row in records if row['cohort'] == 'ambiguous' and row['condition'] == condition
                          for loss in row['action_losses']]
                if losses:
                    means[arm][condition] = sum(losses) / len(losses)
        normal = means['history']['normal']
        outcomes['metrics'] = dict(history_control_action_loss_ratio=normal/means['control']['normal'],
            b_minus_a=means['history']['off']-normal,
            c_minus_a=means['history']['other_episode']-normal,
            d_minus_a=means['history']['oscillation']-normal, means=means)
        strong_normal = means['strong_history']['normal']
        outcomes['metrics']['strong_history'] = dict(
            action_loss_ratio_vs_history=strong_normal/normal,
            b_minus_a=means['strong_history']['off']-strong_normal,
            c_minus_a=means['strong_history']['other_episode']-strong_normal,
            d_minus_a=means['strong_history']['oscillation']-strong_normal)
    write_json(output / 'result.json', dict(outcomes=outcomes, training_unaffected=True))


def coordinator(args):
    if socket.gethostname() != 'lyg2084':
        raise ValueError('Coordinator must run on a3')
    root = Path(args.root)
    stop_step, retry = 11500, 0
    while stop_step <= 13500:
        attempt = f'step{stop_step}-retry{retry}'
        status(root, 'coordinator', dict(state='waiting_three_checkpoints', attempt=attempt))
        for arm in ARMS:
            wait_json(root / attempt / f'{arm}-complete.json')
        command = [sys.executable, '-u', '-m', 'History.paired10500.runner', 'probe',
            '--root', str(root), '--attempt', attempt, '--stop-step', str(stop_step)]
        try:
            service(f'lingbot-{root.name}-probe-{attempt}', command,
                root / attempt / 'probe-service.log', dict(PYTHONPATH=str(root / 'code')))
        except Exception as error:
            write_json(root / attempt / 'probe-launch-error.json', dict(error=repr(error), training_unaffected=True))
        status(root, 'coordinator', dict(state='quick_clean_evaluation', attempt=attempt))
        evaluation(argparse.Namespace(root=str(root), attempt=attempt, stop_step=stop_step))
        gate = wait_json(root / attempt / 'evaluation/gate.json')
        if gate['rollback_required'] and retry == 0:
            retry = 1
            continue
        stop_step += 1000
    status(root, 'coordinator', dict(state='complete', rollback_used=bool(retry)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('worker', 'coordinator', 'probe'))
    parser.add_argument('--root', required=True)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--attempt')
    parser.add_argument('--stop-step', type=int)
    args = parser.parse_args()
    try:
        {'worker':worker, 'coordinator':coordinator, 'probe':probe}[args.command](args)
    except Exception as error:
        status(Path(args.root), args.arm or args.command,
               dict(state='failed', error=repr(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
