"""Drain a frozen job list on explicitly assigned, freshly checked idle GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2)


def main(a):
    run = Path(a.run).resolve()
    config = json.loads((run/'node.json').read_text())
    jobs = json.loads((run/'jobs.json').read_text())
    write(run/'controller.json', dict(pid=os.getpid(), hostname=socket.gethostname(), started=time.time()))
    gpus = config['gpus']
    if len(set(gpus)) != len(gpus) or not all(1 <= gpu <= 7 for gpu in gpus):
        raise ValueError('Explicit unique GPUs 1-7 required; GPU0 excluded')
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                     '--format=csv,noheader,nounits'], text=True)
    usage = {int(i):int(m) for i,m in (line.split(',') for line in memory.splitlines())}
    if any(usage[gpu] > 100 for gpu in gpus):
        raise RuntimeError(f'Requested GPU no longer idle: {usage}')
    write(run/'resource_preflight.json', dict(memory_used_mib=usage, gpus=gpus))
    def worker(slot, gpu):
        own = run/f'gpu{gpu}'
        own.mkdir(exist_ok=False)
        port = config['port_base']+gpu
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), RTC_CODE=config['code'],
                   RTC_MODEL_SOURCE=config['source'], RTC_MODEL_ENV=config['model_env'],
                   RTC_DEPLOYMENT=config['deployment'], QWEN3VL_PATH=config['tokenizer'],
                   CUDA_HOME=config['cuda'], RTC_JOB=str(own), RTC_INSTALL=config['sim_install'])
        log = (own/'server.log').open('x')
        cmd = ['bash', str(Path(config['code'])/'RTC/run_server.sh'),
               '--deployment', config['deployment'], '--source', config['source'],
               '--checkpoint', config['checkpoint'], '--output', str(own/'server'),
               '--port', str(port), '--beta', str(config['beta']),
               '--alpha', str(config['alpha']), '--d', str(config['d'])]
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(own/'server_process.json', dict(pid=server.pid, args=cmd))
        try:
            deadline = time.monotonic()+900
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'Server failed on GPU{gpu}; see {own}')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=1):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Server startup timeout')
                    time.sleep(2)
            for index in range(slot, len(jobs), len(gpus)):
                if (run/'STOP').exists():
                    break
                job = jobs[index]
                directory = run/'jobs'/f'{index:05d}'
                directory.mkdir(parents=True, exist_ok=False)
                write(directory/'job.json', job)
                childenv = dict(env, RTC_JOB=str(directory))
                with (directory/'episode.log').open('x') as episode_log:
                    child = subprocess.run(['bash', str(Path(config['code'])/'RTC/run_episode.sh'),
                        '--job', str(directory/'job.json'), '--port', str(port)],
                        env=childenv, stdout=episode_log, stderr=subprocess.STDOUT, timeout=1800)
                resultpath = directory/'result.json'
                if child.returncode or not resultpath.exists():
                    write(run/f'failed-{index:05d}.json', dict(index=index, code=child.returncode,
                                                            job_dir=str(directory)))
                    (run/'STOP').touch(exist_ok=True)
                    raise RuntimeError(f'Episode infrastructure failure {directory}')
                result = json.loads(resultpath.read_text())
                print('JOB', index, gpu, result['status'], result['success'], flush=True)
                if result['nonfinite']:
                    (run/'STOP').touch(exist_ok=True)
                    raise FloatingPointError(f'Nonfinite guidance {directory}')
                if config.get('require_all_valid', False) and result['status'] != 'valid':
                    (run/'STOP').touch(exist_ok=True)
                    raise RuntimeError(f'Fixture capture requires every frozen episode: {directory}')
                # No result substitution or seed retries. Stage coordinator
                # decides about fresh reruns of affected groups.
        finally:
            # Only the child process created and tracked by this worker.
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)
            log.close()
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(worker, slot, gpu) for slot, gpu in enumerate(gpus)]
        for f in futures:
            f.result()
    write(run/'complete.json', dict(time=time.time(), stopped=(run/'STOP').exists(),
        results=len(list((run/'jobs').glob('*/result.json'))), expected=len(jobs)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    main(p.parse_args())
