"""Own-process-only Stage B health monitor and preregistered retry policy.

Run once per arm on its reserved node, after A passes. All attempt directories
are immutable; only the monitor's own status file is atomically updated.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time


def atomic(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def read_metrics(run):
    p=Path(run)/'output/training_metrics.jsonl'
    if not p.exists():return {}
    rows={}
    for line in p.read_text().splitlines():
        try:
            d=json.loads(line);rows[d['step']]=d
        except json.JSONDecodeError:
            # A concurrently written final line is retried on the next poll.
            continue
    return rows


def effective_metrics(attempts):
    rows={}
    for attempt in attempts:
        rows={k:v for k,v in rows.items() if k<=attempt['resume_step']}
        rows.update(read_metrics(attempt['run']))
    return rows


def divergent(history, control, after_step=8000, stop_step=10000):
    windows=[]
    common=set(history)&set(control)
    for stop in range((after_step//100+1)*100,stop_step+1,100):
        steps=set(range(stop-99,stop+1))
        if not steps<=common:break
        h=sum(history[s]['loss'] for s in steps)/100
        c=sum(control[s]['loss'] for s in steps)/100
        windows.append(dict(stop=stop,history_loss=h,control_loss=c,ratio=h/c))
    for i in range(2,len(windows)):
        if all(w['ratio']>1.5 for w in windows[i-2:i+1]):return windows[i-2:i+1]
    return None


def complete_checkpoint(path):
    return (path/'model/.metadata').is_file() and (path/'optimizer/.metadata').is_file() and len(list((path/'extra_state').glob('*.pt')))==8


def latest_checkpoint(attempts, original, before_step=10000):
    original=Path(original)
    candidates=[(int(original.name.split('_')[-1]),original)]
    for attempt in attempts:
        run=Path(attempt['run'])
        text=Path(attempt['log']).read_text(errors='replace')
        for cp in (run/'output/checkpoints').glob('global_step_*'):
            if int(cp.name.split('_')[-1]) < before_step and complete_checkpoint(cp) and f'Distributed checkpoint saved at {cp} successfully!' in text:
                candidates.append((int(cp.name.split('_')[-1]),cp))
    return max(candidates,key=lambda v:v[0])


def wait_idle():
    while True:
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if not apps:return
        print('WAIT_NODE_OCCUPIED',apps,flush=True)
        time.sleep(30)


def main(a):
    root=Path(a.root).resolve();arm=root/a.arm;arm.mkdir(parents=True,exist_ok=False)
    gate=json.loads(Path(a.stage_a_gate).read_text())
    if not gate.get('passed'):raise ValueError('Stage A has not passed')
    not_before=datetime.fromisoformat(a.not_before).timestamp()
    while time.time()<not_before:time.sleep(min(30,not_before-time.time()))
    initial=json.loads(Path(a.initial_attempt).read_text()) if a.initial_attempt else None
    state=dict(arm=a.arm,node=socket.gethostname(),status='waiting_for_idle',attempts=[initial] if initial else [],events=[],started_utc=datetime.now(timezone.utc).isoformat(),stop_step=a.stop_step)
    status=arm/'status.json';atomic(status,state)
    current_step=int(Path(a.checkpoint).name.split('_')[-1]);checkpoint=a.checkpoint;multiplier=a.history_lr_multiplier;gradient_retries=loss_retries=0
    if current_step!=8000 and not a.extension and (not initial or initial['resume_step']!=8000):
        raise ValueError('Continuation requires the accepted first-stage attempt')
    if a.extension and (current_step!=9000 or a.stop_step!=12000):
        raise ValueError('Registered extension must be9k to12k')
    profile='control_8k' if a.arm=='control' else 'history_8k'
    def event(kind,**details):
        state['events'].append(dict(time=datetime.now(timezone.utc).isoformat(),kind=kind,**details));atomic(status,state)
    while True:
        wait_idle()
        if shutil.disk_usage(root).free<300*1024**3:raise RuntimeError('Less than 300 GiB free before launch')
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        run=arm/('attempt_'+stamp);log=arm/(run.name+'.log');paths=arm/(run.name+'.env')
        # Explicit task paths only; source the approved existing paths file.
        paths.write_text('source '+shlex.quote(str(Path(a.paths).resolve()))+'\nRESUME_CHECKPOINT='+shlex.quote(str(checkpoint))+'\n')
        command=['bash',str(Path(a.repo)/'Training/launch.sh'),'--profile',profile,'--resume-step',str(current_step),'--stop-step',str(a.stop_step),'--run-dir',str(run)]
        if a.task_weights:command+=['--task-weights',a.task_weights]
        if a.fixed_probe_manifest:command+=['--fixed-probe-manifest',a.fixed_probe_manifest]
        if a.save_steps:command+=['--save-steps',str(a.save_steps)]
        if profile=='history_8k':command+=['--history-lr-multiplier',str(multiplier),'--history-dropout',str(a.dropout),
            '--history-warmup-steps',str(a.history_warmup_steps)]
        env=dict(os.environ,LINGBOT_PATHS_FILE=str(paths))
        with log.open('xb') as output:
            proc=subprocess.Popen(command,env=env,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        attempt=dict(run=str(run),log=str(log),resume_step=current_step,checkpoint=str(checkpoint),lr_multiplier=multiplier,pid=proc.pid,started=time.time())
        state['attempts'].append(attempt);state['status']='training';atomic(status,state)
        trigger=None
        while proc.poll() is None:
            time.sleep(30)
            text=log.read_text(errors='replace')
            if 'HISTORY_GRADIENT_NOT_STARTED_AT_50' in text:trigger='gradient50'
            elif 'NONFINITE_TRAINING_LOSS' in text or 'Nonfinite history gradients' in text:trigger='loss_nonfinite'
            if profile=='history_8k' and trigger is None and a.control_status and Path(a.control_status).exists():
                control=json.loads(Path(a.control_status).read_text())
                bad=divergent(effective_metrics(state['attempts']),effective_metrics(control['attempts']),current_step,a.stop_step)
                # Only windows after the most recent recovery can trigger anew.
                if bad and bad[-1]['stop']>current_step+200:trigger='loss_ratio';event('divergent_windows',windows=bad)
            if trigger:
                event('automatic_stop_own_attempt',reason=trigger,pid=proc.pid)
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=45)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                break
        code=proc.wait();attempt.update(exit_code=code,finished=time.time())
        text=log.read_text(errors='replace')
        if trigger is None:
            if 'HISTORY_GRADIENT_NOT_STARTED_AT_50' in text:trigger='gradient50'
            elif 'NONFINITE_TRAINING_LOSS' in text or 'Nonfinite history gradients' in text:trigger='loss_nonfinite'
        final=run/f'output/checkpoints/global_step_{a.stop_step}'
        if code==0 and trigger is None and complete_checkpoint(final):
            if profile=='history_8k' and a.control_status:
                # The control may trail by minutes; never skip the last windows.
                state['status']='waiting_for_paired_loss_windows';atomic(status,state)
                while True:
                    if Path(a.control_status).exists():
                        control=json.loads(Path(a.control_status).read_text())
                        if control['status']=='needs_infrastructure_repair':
                            print('WAIT_CONTROL_REPAIR',flush=True)
                        cm=effective_metrics(control['attempts'])
                        if all(s in cm for s in range((9001 if a.extension else 8001),a.stop_step+1)):
                            bad=divergent(effective_metrics(state['attempts']),cm,current_step,a.stop_step)
                            if bad:trigger='loss_ratio';event('divergent_windows_after_completion',windows=bad)
                            break
                    time.sleep(30)
            if trigger is None:
                state.update(status='complete',checkpoint=str(final));atomic(status,state);return
        if profile=='history_8k' and trigger=='gradient50' and gradient_retries==0 and not a.fixed_probe_manifest:
            gradient_retries+=1;multiplier=20.;current_step=8000;checkpoint=a.checkpoint
            event('restart_gradient50',history_lr_multiplier=multiplier);continue
        if profile=='history_8k' and trigger in ('loss_nonfinite','loss_ratio') and loss_retries==0:
            loss_retries+=1;multiplier/=2;current_step,checkpoint=latest_checkpoint(state['attempts'],a.checkpoint,a.stop_step)
            event('retry_loss',history_lr_multiplier=multiplier,resume_step=current_step,checkpoint=str(checkpoint));continue
        if profile=='history_8k' and trigger in ('loss_nonfinite','loss_ratio','gradient50'):
            state.update(status='history_abandoned',reason=trigger);atomic(status,state);return
        # Infrastructure failures need module-specific diagnosis, never a blind restart.
        state.update(status='needs_infrastructure_repair',reason=trigger or f'exit_{code}')
        atomic(status,state);raise RuntimeError(state['reason'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['root','arm','repo','paths','checkpoint','stage-a-gate','not-before']:p.add_argument('--'+key,required=True)
    p.add_argument('--control-status');p.add_argument('--dropout',type=float,default=.4)
    p.add_argument('--stop-step',type=int,default=10000);p.add_argument('--task-weights')
    p.add_argument('--initial-attempt')
    p.add_argument('--history-lr-multiplier',type=float,default=10.)
    p.add_argument('--history-warmup-steps',type=int,default=100)
    p.add_argument('--save-steps',type=int)
    p.add_argument('--fixed-probe-manifest')
    p.add_argument('--extension',action='store_true')
    main(p.parse_args())
