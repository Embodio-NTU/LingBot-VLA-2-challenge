"""Launch one model's frozen workers only after each reserved GPU is free."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from History.evaluation.health import load_if_complete


def node_workers(plan,label,hostname):
    workers={n:s for n,s in plan['workers'].items() if s['model']['label']==label and s.get('hostname',hostname)==hostname}
    if not workers:raise ValueError('No workers for this model on this node')
    if len({s['gpu'] for s in workers.values()})!=len(workers):raise ValueError('More than one worker per physical GPU')
    return workers


def main(a):
    if socket.gethostname()!=a.hostname:raise ValueError('Node identity mismatch')
    root=Path(a.root).resolve();repo=Path(a.repo).resolve()
    plan=json.loads((root/'plan.json').read_text())
    workers=node_workers(plan,a.label,a.hostname)
    state_dir=Path(a.output).resolve();state_dir.mkdir(parents=True,exist_ok=False)
    state=dict(node=socket.gethostname(),pid=os.getpid(),label=a.label,started_utc=datetime.now(timezone.utc).isoformat(),workers={})
    children={}
    env=dict(os.environ,PYTHONPATH=str(repo))
    while True:
        for name,spec in workers.items():
            worker_dir=root/'workers'/name
            prior=load_if_complete(worker_dir/'status.json')
            if prior:
                state['workers'][name]=prior
                continue
            if name in children:
                if children[name].poll() is not None:
                    raise RuntimeError(f'Worker exited before status: {name}; see preserved log')
                continue
            if worker_dir.exists():raise RuntimeError(f'Existing worker directory without status: {worker_dir}')
            occupied=subprocess.check_output(['nvidia-smi','--id',str(spec['gpu']),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            if occupied:
                state['workers'][name]=dict(state='waiting_for_idle',gpu=spec['gpu'],observed_pids=occupied.splitlines())
                continue
            command=[a.python,'-m','History.evaluation.worker','--root',str(root),'--worker',name,'--repo',str(repo),'--port','0']
            for key in ['source','simulator','runtime','model_env','sim_env','cuda','config']:
                command+=['--'+key.replace('_','-'),getattr(a,key)]
            with (state_dir/(name+'.log')).open('xb') as log:
                children[name]=subprocess.Popen(command,cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                               stderr=subprocess.STDOUT,start_new_session=True)
            state['workers'][name]=dict(state='launched',pid=children[name].pid,gpu=spec['gpu'])
        state['time_utc']=datetime.now(timezone.utc).isoformat()
        temp=state_dir/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(state_dir/'status.json')
        if all(s['state'] in ('complete','drained','infrastructure_error') for s in state['workers'].values()):break
        time.sleep(15)
    if any(s['state']!='complete' for s in state['workers'].values()):raise RuntimeError('Queue requires infrastructure diagnosis')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['root','label','repo','hostname','output','source','simulator','runtime','model-env','sim-env','cuda','config']:
        p.add_argument('--'+key,required=True)
    p.add_argument('--python',default='/usr/bin/python3')
    main(p.parse_args())
