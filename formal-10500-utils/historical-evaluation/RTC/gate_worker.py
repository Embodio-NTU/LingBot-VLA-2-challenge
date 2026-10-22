"""Run isolated real-pair shards after a complete baseline capture, then report."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import time


def main(a):
    capture, run = Path(a.capture), Path(a.run)
    run.mkdir(parents=True, exist_ok=False)
    config = json.loads((capture/'node.json').read_text())
    code = Path(a.code).resolve()
    deadline = time.monotonic()+3600
    while not (capture/'complete.json').exists():
        if (capture/'STOP').exists():
            raise RuntimeError('Capture stopped; do not silently filter episodes')
        if time.monotonic() > deadline:
            raise TimeoutError('Capture has not completed')
        time.sleep(10)
    frozen = run/'fixtures.json'
    if a.frozen_fixtures:
        source = Path(a.frozen_fixtures)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if not a.fixture_sha256 or digest != a.fixture_sha256:
            raise ValueError('Reused frozen fixture hash mismatch')
        shutil.copyfile(source, frozen)
        frozen.chmod(0o444)
    else:
        subprocess.run(['python3', str(code/'RTC/freeze_fixtures.py'), '--run', str(capture),
                        '--output', str(frozen)], check=True)
    digest = hashlib.sha256(frozen.read_bytes()).hexdigest()
    gpus = a.gpus
    usage = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
        '--format=csv,noheader,nounits'], text=True)
    memory = {int(i):int(m) for i,m in (line.split(',') for line in usage.splitlines())}
    if len(set(gpus)) != len(gpus) or any(not 1<=g<=7 or memory[g]>100 for g in gpus):
        raise RuntimeError(f'Gate GPU not idle: {memory}')
    (run/'resource_preflight.json').write_text(json.dumps(memory))
    beta_root = run/f'beta{a.beta:g}'
    beta_root.mkdir()
    def shard(index, gpu):
        own = beta_root/f'shard{index}'
        cache = beta_root/f'cache{index}'
        cache.mkdir()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
            PYTHONPATH=f'{code}:{config["source"]}:{config["deployment"]}/scripts',
            PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONHASHSEED='42',
            CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', QWEN3VL_PATH=config['tokenizer'],
            CUDA_HOME=config['cuda'], PATH=config['cuda']+'/bin:'+os.environ['PATH'],
            TORCH_EXTENSIONS_DIR=str(cache/'torch_extensions'), XDG_CACHE_HOME=str(cache))
        with (beta_root/f'shard{index}.log').open('x') as log:
            subprocess.run([config['model_env']+'/bin/python', '-B', '-u', '-m', 'RTC.validate_pairs',
                '--deployment',config['deployment'],'--source',config['source'],
                '--fixtures',str(frozen),'--fixture-sha256',digest,'--output',str(own),
                '--beta',str(a.beta),'--shard',str(index),'--shards',str(len(gpus))],
                env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(shard,i,g) for i,g in enumerate(gpus)]
        for future in futures:
            future.result()
    env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    subprocess.run([config['model_env']+'/bin/python','-B','-m','RTC.gate_report',
        '--fixtures',str(frozen),'--shards',*[str(beta_root/f'shard{i}') for i in range(len(gpus))],
        '--output',str(beta_root/'report')], env=env, check=True)
    with (run/'complete.json').open('x') as f:
        json.dump(dict(capture=str(capture), beta=a.beta, report=str(beta_root/'report/report.json')),f)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('capture', 'run', 'code'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--frozen-fixtures')
    p.add_argument('--fixture-sha256')
    p.add_argument('--beta', type=float, default=5)
    p.add_argument('--gpus', type=int, nargs='+', default=[1,2,3,4,5,6])
    main(p.parse_args())
