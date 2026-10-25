"""Account-owned remote launch and checkpoint evaluation for paired10500."""
import argparse
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

ARMS = ('history', 'control', 'strong_history')
PROFILES = dict(history='history_10500', control='control_10500', strong_history='visual_control_10500')

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2)
    os.link(temporary, path)
    temporary.unlink()


def service(unit, command, log, env=None):
    invocation = ['systemd-run', '--user', '--unit=' + unit, '--property=Restart=no',
        '--property=KillMode=control-group', '--property=StandardOutput=append:' + str(log),
        '--property=StandardError=inherit']
    invocation += ['--setenv=' + key + '=' + str(value) for key, value in (env or {}).items()]
    subprocess.run(invocation + command, check=True)


def train(args):
    root = Path(args.root)
    host = {'history':'lyg2103', 'control':'lyg2112', 'strong_history':'lyg2121'}[args.arm]
    if socket.gethostname() != host:
        raise ValueError('Wrong training host')
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
    values = [int(row) for row in memory.splitlines()]
    if len(values) != 8 or max(values) > 100:
        raise ValueError('Eight GPUs are not idle')
    run = root / args.attempt / args.arm
    run.parent.mkdir(exist_ok=True)
    if run.exists():
        raise FileExistsError(run)
    unit = f'lingbot-{root.name}-{args.arm}-{args.attempt}'
    log = run.with_suffix('.log')
    env_file = run.with_suffix('.env')
    values = (root / 'control/paths.env').read_text().splitlines()
    values = [line for line in values if not line.startswith('RESUME_CHECKPOINT=')]
    values.append('RESUME_CHECKPOINT=' + shlex.quote(args.checkpoint))
    with env_file.open('x') as stream:
        stream.write('\n'.join(values) + '\n')
    command = ['bash', str(root / 'code/Training/launch.sh'), '--profile', PROFILES[args.arm],
        '--run-dir', str(run), '--stop-step', str(args.stop_step), '--resume-step', str(args.resume_step),
        '--backbone-lr-scale', str(args.scale)]
    if args.resume_step > 10500:
        command.append('--resume-dataloader')
    record = dict(arm=args.arm, unit=unit, run=str(run), log=str(log), resume_step=args.resume_step,
        stop_step=args.stop_step, scale=args.scale, checkpoint=args.checkpoint, hostname=host)
    write_json(run.with_suffix('.launch.json'), record)
    service(unit, command, log, dict(LINGBOT_PATHS_FILE=env_file,
        PYTHONHASHSEED='42', ATEN_CPU_CAPABILITY='avx2',
        CACHE_ROOT=f'/var/tmp/chenyuhong/paired10500-{args.arm}-{root.name}/cache'))
    print(json.dumps(record))


def evaluation(args):
    if socket.gethostname() != 'lyg2084':
        raise ValueError('Evaluation is assigned to a3')
    root = Path(args.root)
    destination = root / args.attempt / 'evaluation'
    destination.mkdir(parents=True, exist_ok=False)
    config = json.loads((root / 'control/evaluation.json').read_text())
    code = root / 'code'
    python = config['model_env'] + '/bin/python'
    env = dict(os.environ, PYTHONPATH=str(code) + ':' + str(root / 'smoke-history/source'))
    children = []
    for arm, gpus in (('history', [2, 3]), ('control', [4, 5]), ('strong_history', [6, 7])):
        label = f'paired_{arm}_{args.stop_step}'
        deployment = destination / arm / 'deployment'
        (deployment / 'models').mkdir(parents=True)
        for name in ('configs', 'scripts'):
            (deployment / name).symlink_to(Path(config['baseline_deployment']) / name, target_is_directory=True)
        checkpoint = ((root / ('smoke-' + arm)) if args.stop_step == 10501 else root / args.attempt / arm) / 'output/checkpoints' / f'global_step_{args.stop_step}'
        command = [python, '-m', 'History.export', '--checkpoint', str(checkpoint),
            '--base-weights', config['base_weights'], '--output', str(deployment / 'models' / label)]
        if arm != 'control':
            command.append('--history')
        with (destination / arm / 'export.log').open('x') as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        from RTC.stages import jobs, V1_SHA256
        tasks = sorted(json.loads((Path(config['seeds']) / 'valid_seeds.json').read_text())['seeds']['clean'])
        planned = jobs(config['seeds'], V1_SHA256, [dict(condition='combined', k=35, beta=10., alpha=1., d=0)],
            stage=args.attempt, checkpoint=label, tasks=tasks[:1] if args.stop_step == 10501 else tasks,
            count=1 if args.stop_step == 10501 else 10)
        planned = [dict(job, history_protocol=True, has_history=arm != 'control')
                   for job in planned if job['setting'] == 'clean']
        run = destination / arm / 'worker'
        run.mkdir()
        node = dict(code=str(code), checkpoint=label, beta=10., alpha=1., d=0,
            source=str(root / 'smoke-history/source'), model_env=config['model_env'],
            deployment=str(deployment), tokenizer=config['tokenizer'], cuda=config['cuda'],
            sim_install=config['sim_install'], gpus=gpus, port_base=29800,
            episode_timeout=1800, require_all_valid=True)
        write_json(run / 'jobs.json', planned)
        write_json(run / 'node.json', node)
        stream = (run / 'worker.log').open('x')
        child = subprocess.Popen([sys.executable, '-u', '-m', 'RTC.node_worker', '--run', str(run)],
            env=env, stdout=stream, stderr=subprocess.STDOUT)
        children.append((arm, child, stream, run))
    reports = {}
    for arm, child, stream, run in children:
        code_value = child.wait()
        stream.close()
        if code_value:
            raise RuntimeError(f'Quick evaluation infrastructure failed: {arm}, {run}')
        from .clean_gate import compare
        rows = [json.loads(path.read_text()) for path in sorted((run / 'jobs').glob('*/result.json'))]
        reports[arm] = (dict(qualification=True, episodes=len(rows), rollback_required=False)
                        if args.stop_step == 10501 else compare(root / 'control/episodes-10500.csv', rows))
    write_json(destination / 'gate.json', dict(step=args.stop_step, arms=reports,
        rollback_required=any(report['rollback_required'] for report in reports.values())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('train', 'evaluate'))
    parser.add_argument('--root', required=True)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--stop-step', type=int, required=True)
    parser.add_argument('--resume-step', type=int)
    parser.add_argument('--checkpoint')
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--scale', type=float, default=1.)
    args = parser.parse_args()
    (train if args.command == 'train' else evaluation)(args)


if __name__ == '__main__':
    main()
