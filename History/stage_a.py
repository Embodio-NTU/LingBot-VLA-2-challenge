"""Persistent paired v2 acceptance: no optimizer updates outside the1000 budget."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import shlex
import time

from History.pipeline import remote,read,launch


class AcceptanceRunner:
    def __init__(self,config,path):
        self.config=config;self.path=Path(path)
        self.root=Path(config['stage_a']);self.repo=Path(config['repo'])
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(stage='prepare',jobs={},events=[])
        self.primary=config['nodes']['history']['alias']
        self.python=config['model_env']+'/bin/python'
        self.source=str(self.root/'source_view/source')
        self.env=dict(PYTHONPATH=str(self.repo)+':'+self.source,LD_LIBRARY_PATH=config['model_env']+'/lib',
            PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1')
        self.save()

    def save(self):
        self.state['updated_utc']=datetime.now(timezone.utc).isoformat()
        temporary=self.path.with_suffix('.tmp');temporary.write_text(json.dumps(self.state,indent=2)+'\n');temporary.replace(self.path)

    def event(self,name,**values):
        self.state['events'].append(dict(name=name,time_utc=datetime.now(timezone.utc).isoformat(),**values));self.save()
        print(json.dumps(self.state['events'][-1]),flush=True)

    def start(self,name,arm,command,*,gpus=(),metadata=None,env=None):
        if name in self.state['jobs']:return
        node=self.config['nodes'][arm]
        spec=dict(hostname=node['hostname'],uid=node['uid'],gpus=list(gpus),command=command,cwd=str(self.repo),
            log=str(self.root/(name+'.log')),result=str(self.root/(name+'_exit.json')),
            metadata=metadata or {},env=dict(self.env,**(env or {})))
        path=self.root/(name+'_spec.json')
        remote(node['alias'],'import json\nfrom pathlib import Path\nPath('+repr(str(self.root))+').mkdir(parents=True,exist_ok=True)\n'
            'with open('+repr(str(path))+',"x") as stream:json.dump('+repr(spec)+',stream,indent=2)\nprint("null")\n')
        job=launch(node['alias'],['/usr/bin/python3','-m','History.jobs','--spec',str(path)],
            str(self.root/(name+'_runner.log')),self.repo,dict(PYTHONPATH=str(self.repo)))
        job.update(node=node['alias'],result=spec['result'],name=name)
        self.state['jobs'][name]=job;self.event('started',job=name,node=node['alias'])

    def complete(self,name):
        if name not in self.state['jobs']:return False
        job=self.state['jobs'][name];result=read(job['node'],job['result'])
        if result is None:return False
        if result['exit_code']!=0:raise RuntimeError(f'{name} failed; preserved evidence: {result["log"]}')
        job['complete']=True;job['evidence']=result
        return True

    def training_command(self,arm,run,resume,checkpoint,probe=False):
        paths=run.with_suffix('.env')
        text='source '+shlex.quote(self.config['paths'])+'\nRESUME_CHECKPOINT='+shlex.quote(checkpoint)+'\n'
        remote(self.primary,'import json\nwith open('+repr(str(paths))+',"x") as stream:stream.write('+repr(text)+')\nprint("null")\n')
        command=['bash',str(self.repo/'Training/launch.sh'),'--profile',arm+'_8k','--run-dir',str(run),
            '--resume-step',str(resume),'--stop-step',str(resume+3 if probe else 8050),
            '--task-weights',self.config['sidecars']+'/sampling.json','--save-steps','500',
            '--fixed-probe-manifest',self.config['sidecars']+'/probes.json']
        if arm=='history':command+=['--history-lr-multiplier','20','--history-warmup-steps','50','--history-dropout','.2']
        if probe:command+=['--resume-probe-batches','3']
        return command,dict(LINGBOT_PATHS_FILE=str(paths))

    def advance(self):
        stage=self.state['stage']
        if stage=='prepare':
            command='set -a; source '+shlex.quote(self.config['paths'])+'; source '+shlex.quote(str(self.repo/'Training/activate.sh'))+'; '+shlex.join([
                self.python,str(self.repo/'Training/prepare.py'),'--profile','history_8k','--run-dir',str(self.root/'source_view'),
                '--stop-step','8050','--save-steps','500','--history-lr-multiplier','20','--history-warmup-steps','50',
                '--history-dropout','.2','--task-weights',self.config['sidecars']+'/sampling.json',
                '--fixed-probe-manifest',self.config['sidecars']+'/probes.json'])
            self.start('prepare','history',['bash','-c',command])
            self.start('cpu_tests','control',[self.python,'-m','unittest','discover','-s','History/tests'])
            if self.complete('prepare') and self.complete('cpu_tests'):
                self.state['stage']='identity';self.event('source_and_production_tests_passed')
        elif stage=='identity':
            for precision,arm in (('fp32','history'),('bf16','control')):
                command=[self.python,'-m','History.identity_8k','--output',str(self.root/('identity_'+precision)),
                    '--config',self.config['inference_config'],'--robot-config',str(self.repo/'Training/data/robotwin.yaml'),
                    '--norm',str(self.repo/'Training/data/normalization.json'),'--weights',self.config['original_weights'],
                    '--original-model',str(self.repo/'Competition/Code/lingbot-vla-v2/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla.py'),
                    '--history-norm',self.config['sidecars']+'/normalization.json','--moe-backend','fixed_order','--precision',precision]
                for task in ('bell','lift','move'):command+=['--'+task+'-cache',self.config['caches'][task]]
                self.start('identity_'+precision,arm,command,gpus=[0],env=dict(CUDA_VISIBLE_DEVICES='0'))
            if all(self.complete('identity_'+precision) for precision in ('fp32','bf16')):
                self.state['stage']='information_gate';self.event('real8k_zero_gate_identity_passed')
        elif stage=='information_gate':
            information=read(self.primary,self.config['information_result'])
            signal=read(self.primary,self.config['signal_result'])
            if information is None or signal is None:return
            if not information['passed']:raise RuntimeError('Information probe near majority; investigate features before optimizer updates')
            fk=read(self.primary,self.config['root']+'/fk_validation.json')
            if not fk or not fk['passed']:raise RuntimeError('Actual URDF verification missing/failed')
            compiled=read(self.primary,self.config['compiled_metrics_result'])
            if compiled is None:return
            if not compiled['passed']:raise RuntimeError('Compiled BF16 metric verification failed')
            for name,evidence in (('fk',fk),('information_probe',information),('signal',signal),('compiled_metrics',compiled)):
                remote(self.primary,'import json\nwith open('+repr(str(self.root/(name+'_evidence.json')))+',"x") as stream:json.dump('+repr(evidence)+',stream,indent=2)\nprint("null")\n')
            self.state['stage']='train50';self.event('diagnostic_gates_passed')
        elif stage=='train50':
            for arm in ('history','control'):
                name=arm+'_initial'
                if name not in self.state['jobs']:
                    run=self.root/(arm+'_train8000to8050')
                    command,environment=self.training_command(arm,run,8000,self.config['original_checkpoint'])
                    self.start(name,arm,command,gpus=range(8),env=environment,
                        metadata=dict(run=str(run),resume_step=8000,checkpoint=self.config['original_checkpoint']))
            if all(self.complete(arm+'_initial') for arm in ('history','control')):
                for arm in ('history','control'):
                    attempt=self.state['jobs'][arm+'_initial']['evidence']
                    remote(self.primary,'import json\nwith open('+repr(str(self.root/(arm+'_attempt.json')))+',"x") as stream:json.dump('+repr(attempt)+',stream,indent=2)\nprint("null")\n')
                self.state['stage']='restore1';self.event('paired_first50_updates_completed')
        elif stage in ('restore1','restore2'):
            repeat=int(stage[-1])
            for arm in ('history','control'):
                name=f'{arm}_restore{repeat}'
                if name not in self.state['jobs']:
                    checkpoint=str(self.root/(arm+'_train8000to8050/output/checkpoints/global_step_8050'))
                    command,environment=self.training_command(arm,self.root/(name+'_run'),8050,checkpoint,probe=True)
                    self.start(name,arm,command,gpus=range(8),env=environment)
            if all(self.complete(f'{arm}_restore{repeat}') for arm in ('history','control')):
                self.state['stage']='restore2' if repeat==1 else 'export';self.event(stage+'_passed')
        elif stage=='export':
            self.start('export_history8050','history',[self.python,'-m','History.export','--checkpoint',
                str(self.root/'history_train8000to8050/output/checkpoints/global_step_8050'),
                '--base-weights',self.config['base_weights'],'--output',str(self.root/'history8050_export'),'--history'])
            if self.complete('export_history8050'):
                self.state['stage']='protocol';self.event('history8050_export_verified')
        elif stage=='protocol':
            self.start('protocol','history',[self.python,'-m','History.protocol_runner','--stage-a',str(self.root),
                '--repo',str(self.repo),'--config',self.config['inference_config'],'--cache',self.config['caches']['bell']],
                gpus=[0],env=dict(CUDA_VISIBLE_DEVICES='0'))
            if self.complete('protocol'):
                self.state['stage']='verify';self.event('live_dual_injection_protocol_passed')
        elif stage=='verify':
            self.start('verify','history',[self.python,'-m','History.acceptance','--root',str(self.root),
                '--output',str(self.root/'PASSED_v2.json')])
            if self.complete('verify'):
                self.state['stage']='complete';self.event('stage_A_complete',gate=str(self.root/'PASSED_v2.json'))
        self.save()


def main(args):
    path=Path(args.state)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runner=AcceptanceRunner(json.loads(Path(args.config).read_text()),path)
        while runner.state['stage']!='complete':
            try:runner.advance()
            except Exception as error:
                runner.state['needs_diagnosis']=repr(error);runner.event('acceptance_error',error=repr(error));raise
            time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--state',required=True)
    main(parser.parse_args())
