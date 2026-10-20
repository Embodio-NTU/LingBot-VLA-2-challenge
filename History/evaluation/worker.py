"""One reserved GPU: one immutable model server and sequential frozen episodes."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def main(a):
    root=Path(a.root).resolve();plan=json.loads((root/'plan.json').read_text())
    spec=plan['workers'][a.worker]
    worker=Path(spec.get('output_dir',root/'workers'/a.worker))
    if not worker.is_absolute():raise ValueError('Worker output must be absolute')
    if spec.get('hostname',socket.gethostname())!=socket.gethostname():raise ValueError('Frozen worker node identity mismatch')
    worker.mkdir(parents=True,exist_ok=False);(worker/'episodes').mkdir();(worker/'jobs').mkdir()
    repo=Path(a.repo).resolve();sim=Path(a.simulator).resolve();runtime=Path(a.runtime).resolve()
    model=spec['model'];gpu=spec['gpu'];port=a.port
    episode_timeout=plan.get('episode_timeout_seconds',1200)
    # Detect pre-existing listeners without disturbing them. Port 0 asks the OS.
    with socket.socket() as reservation:
        try:reservation.bind(('127.0.0.1',port))
        except OSError:
            if port==0:raise
            print('REQUESTED_PORT_OCCUPIED',port,flush=True)
            reservation.bind(('127.0.0.1',0))
        port=reservation.getsockname()[1]
    occupied=subprocess.check_output(['nvidia-smi','--id',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if occupied:raise RuntimeError(f'Reserved GPU occupied before worker launch: {occupied}')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
             OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',
             LD_LIBRARY_PATH=str(Path(a.model_env)/'lib'),
             PYTHONPATH=str(repo)+':'+a.source,
             TORCH_EXTENSIONS_DIR=str(worker/'server_cache'))
    command=[str(Path(a.model_env)/'bin/python'),'-m','History.evaluation.server',
             '--work-dir',str(worker/'server'),'--config',a.config,'--robot-config',str(repo/'Training/data/robotwin.yaml'),
             '--norm',str(repo/'Training/data/normalization.json'),'--weights',model['weights'],
             '--label',model['label'],'--port',str(port)]
    if model['has_history']:command+=['--history',model['history']]
    with (worker/'server.log').open('xb') as f:
        server=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    stats=dict(worker=a.worker,gpu=gpu,port=port,pid=os.getpid(),server_pid=server.pid,completed=0,skipped=0,planned=len(spec['jobs']),episode_timeout_seconds=episode_timeout)
    def status(**kwargs):
        stats.update(kwargs);tmp=worker/'status.tmp';tmp.write_text(json.dumps(stats,indent=2));tmp.replace(worker/'status.json')
    status(state='loading')
    try:
        ready=False
        for _ in range(180):
            if server.poll() is not None:raise RuntimeError(f'Server failed: {server.returncode}')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                    ready=response.status==200
            except Exception:pass
            if ready:break
            time.sleep(5)
        if not ready:raise RuntimeError('Model server readiness timeout')
        # NVRTC rejects long TMPDIR paths even when the filesystem accepts them.
        # Retain this private local directory and record it for failure diagnosis.
        sim_tmpdir=tempfile.mkdtemp(prefix=f'lh-{os.getuid()}-',dir='/tmp')
        stats['sim_tmpdir']=sim_tmpdir
        simenv=dict(env,CONDA_PREFIX=a.sim_env,CUDA_HOME=a.cuda,
            PATH=str(Path(a.sim_env)/'bin')+':'+str(Path(a.cuda)/'bin')+':'+str(runtime/'sim-local/usr/bin')+':'+os.environ['PATH'],
            LD_LIBRARY_PATH=str(runtime/'sim-local/usr/lib/x86_64-linux-gnu')+':'+str(Path(a.sim_env)/'lib'),
            VK_ICD_FILENAMES=str(runtime/'sim-local/vulkan/nvidia_icd.json'),PYTHONNOUSERSITE='1',
            PYTHONPATH=':'.join(map(str,[repo,sim,sim/'envs/curobo/src',sim/'XPolicyLab',Path(a.source)])),
            OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',MAX_JOBS='4',
            TORCH_EXTENSIONS_DIR=str(worker/'sim_cache/torch_extensions'),XDG_CACHE_HOME=str(worker/'sim_cache'),
            TMPDIR=sim_tmpdir)
        Path(simenv['TORCH_EXTENSIONS_DIR']).mkdir(parents=True)
        for job in spec['jobs']:
            # Coordinator can drain a group after a >=200-episode runtime alarm.
            drain=root/'drain_groups'/job['group']
            if drain.exists():
                stats['skipped']+=1
                status(state='draining',reason=drain.read_text())
                continue
            if server.poll() is not None:raise RuntimeError('Model server exited during rollouts')
            jobfile=worker/'jobs'/(job['id']+'.json');jobfile.write_text(json.dumps(job,indent=2))
            episode=worker/'episodes'/job['id'];status(state='running',current=job['id'])
            cmd=[str(Path(a.sim_env)/'bin/python'),'-m','History.evaluation.episode',
                 '--simulator',str(sim),'--output',str(episode),'--job',str(jobfile),'--port',str(port)]
            with (worker/(job['id']+'.log')).open('xb') as f:
                proc=subprocess.Popen(cmd,env=simenv,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=episode_timeout)
                except subprocess.TimeoutExpired:
                    # Only this worker's own child; preserve all partial artifacts.
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    code=124
            if not (episode/'result.json').exists():
                episode.mkdir(exist_ok=True)
                started=(episode/'inference_started.json').exists()
                result=dict(job,status='runtime_error' if started else 'invalid_env',success=0,
                            error=f'episode process exit={code} without result',failure_stage='worker',
                            precision='bf16',moe_backend='robby_fixed_order_v1',H=50,flow_steps=10,policy_seed=0,
                            job_dir=str(episode),history_inferences=0,total_inferences=0)
                result['episode_timeout_seconds']=episode_timeout
                with (episode/'result.json').open('x') as f:json.dump(result,f,indent=2)
            stats['completed']+=1;status(state='running',current=None)
        else:status(state='drained' if stats['skipped'] else 'complete',current=None)
    except BaseException as exc:
        status(state='infrastructure_error',error=repr(exc));raise
    finally:
        if server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['root','worker','repo','source','simulator','runtime','model-env','sim-env','cuda','config']:
        p.add_argument('--'+key,required=True)
    p.add_argument('--port',type=int,required=True)
    main(p.parse_args())
