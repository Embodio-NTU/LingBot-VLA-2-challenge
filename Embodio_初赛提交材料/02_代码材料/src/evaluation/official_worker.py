"""Start one combined policy server per assigned GPU and drain task groups."""
import argparse
import json
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path


def main(args):
    root = Path(args.run).resolve()
    cfg = json.loads((root / 'node.json').read_text())
    gpu = args.gpu
    group_map = json.loads((root / 'groups.json').read_text())
    groups = group_map.get(str(gpu), [])
    gpu_root = root / f'gpu{gpu}'
    gpu_root.mkdir(parents=True, exist_ok=True)
    port = int(cfg['port_base']) + gpu
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), RTC_CODE=cfg['code'],
               RTC_MODEL_SOURCE=cfg['source'], RTC_MODEL_ENV=cfg['model_env'],
               RTC_DEPLOYMENT=cfg['deployment'], QWEN3VL_PATH=cfg['tokenizer'],
               CUDA_HOME=cfg['cuda'], RTC_JOB=str(gpu_root), RTC_INSTALL=cfg['sim_install'])
    server_cmd = ['bash', str(Path(cfg['code']) / 'RTC/run_server.sh'),
                  '--deployment', cfg['deployment'], '--source', cfg['source'],
                  '--checkpoint', cfg['checkpoint'], '--output', str(gpu_root / 'server'),
                  '--port', str(port), '--mode', 'combined', '--beta', '10', '--alpha', '1', '--d', '0']
    with (gpu_root / 'server.log').open('w') as log:
        server = subprocess.Popen(server_cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            deadline = time.monotonic() + 1200
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'policy server failed on GPU {gpu}')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=1):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f'policy server startup timeout on GPU {gpu}')
                    time.sleep(3)
            for i, group in enumerate(groups):
                output = root / 'groups' / str(gpu) / f'{i:02d}_{group["setting"]}_{group["task"]}'
                output.mkdir(parents=True, exist_ok=True)
                cmd = [cfg['model_env'] + '/bin/python', '-B', '-u', str(root / 'official_group.py'),
                       '--task', group['task'], '--setting', group['setting'], '--output', str(output),
                       '--port', str(port), '--target', str(group.get('target', 100)),
                       '--max-seed', str(group.get('max_seed', 2000)),
                       '--episode-offset', str(group.get('episode_offset', 0))]
                for seed in group.get('skip_seeds', []):
                    cmd += ['--skip-seed', str(seed)]
                group_env = dict(env, RTC_JOB=str(output), PYTHONPATH=cfg['code'] + ':' + cfg['source'] + ':' + cfg['deployment'] + '/scripts')
                with (output / 'worker.log').open('w') as outlog:
                    shell = 'source "$RTC_CODE/RTC/sim_env.sh"; exec "$CONDA_PREFIX/bin/python" -B -u ' + shlex.join(cmd[3:])
                    result = subprocess.run(['bash', '-c', shell], env=group_env,
                                            stdout=outlog, stderr=subprocess.STDOUT)
                (output / 'command.json').write_text(json.dumps(dict(cmd=cmd, returncode=result.returncode), indent=2))
                if result.returncode:
                    raise RuntimeError(f'official group failed: {output}')
            (root / f'gpu{gpu}.complete.json').write_text(json.dumps(dict(gpu=gpu, groups=len(groups), time=time.time()), indent=2))
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--gpu', required=True, type=int)
    main(p.parse_args())
