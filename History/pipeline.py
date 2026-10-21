"""Persistent B→C→D coordinator. Runs on the authorized SSH control host.

Only launches this route's immutable jobs. Unknown failures leave a diagnostic
state for module-specific repair rather than restarting jobs or relaxing gates.
Machine-specific paths belong in an untracked JSON config, not in this module.
"""
import argparse
from datetime import datetime,timezone,timedelta
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


def stamp():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def remote(node,script):
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',node,'python3','-'],
                          input=script,text=True,capture_output=True,timeout=50)
    if result.returncode:raise RuntimeError(f'{node}: {result.stderr[-4000:]} {result.stdout[-2000:]}')
    return json.loads(result.stdout)


def read(node,path):
    return remote(node,'from pathlib import Path\nimport json\np=Path('+repr(str(path))+')\nprint(p.read_text() if p.exists() else "null")\n')


def launch(node,command,log,cwd,env=None):
    return remote(node,'import os,subprocess,json\n'+
        'with open('+repr(str(log))+',"xb") as f:\n'+
        ' p=subprocess.Popen('+repr(list(map(str,command)))+',cwd='+repr(str(cwd))+',env=dict(os.environ,**'+repr(env or {})+'),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)\n'+
        'print(json.dumps({"pid":p.pid,"log":'+repr(str(log))+'}))\n')


def still_running(node,job):
    return remote(node,'from pathlib import Path\nimport json\np=Path("/proc/'+str(job['pid'])+'/cmdline")\n'+
                  'print(json.dumps(p.exists() and '+repr(job['output'])+' in p.read_bytes().replace(b"\\0",b" ").decode()))\n')


class Pipeline:
    def __init__(self,config,statefile):
        self.c=config;self.path=Path(statefile)
        self.s=json.loads(self.path.read_text()) if self.path.exists() else dict(created_utc=stamp(),stage='waiting_B',jobs={},events=[])
        self.r=Path(config['root']);self.repo=Path(config['repo']);self.primary=config['nodes']['history']['alias']
        self.env=dict(PYTHONPATH=str(self.repo)+':'+config['source'],LD_LIBRARY_PATH=config['model_env']+'/lib',
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4')
        self.python=config['model_env']+'/bin/python'
        self.stop_step=config.get('stop_step',10000)
        self.label_suffix=f'{self.stop_step//1000}k' if self.stop_step%1000==0 else str(self.stop_step)
        if self.s.get('needs_diagnosis'):
            raise RuntimeError('Recorded failure requires module-specific repair before coordinator resume')
        self.save()

    def save(self):
        self.s['updated_utc']=datetime.now(timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.s,indent=2)+'\n');tmp.replace(self.path)

    def event(self,kind,**values):
        e=dict(time_utc=datetime.now(timezone.utc).isoformat(),kind=kind,**values)
        self.s['events'].append(e);self.save();print(json.dumps(e),flush=True)

    def watch(self):
        statuses={arm:read(self.primary,self.r/'stage_b'/arm/'status.json') for arm in ['history','control']}
        self.s['training']=statuses
        if any(s and s['status']=='needs_infrastructure_repair' for s in statuses.values()):
            raise RuntimeError('Stage B infrastructure failure requires diagnosis; no blind retry')
        if not all(s and s['status'] in ('complete','history_abandoned') for s in statuses.values()):
            self.start_reused_control_c()
            return
        self.s['history_abandoned']=statuses['history']['status']=='history_abandoned'
        self.s['stage']='export';self.event('B_finished',history_abandoned=self.s['history_abandoned'])

    def start_reused_control_c(self):
        """A verified pre-existing control may evaluate while history trains."""
        if not self.c.get('overlap_reused_control_c',False) or 'C_control' in self.s['jobs']:return
        state=self.s.get('training',{}).get('control') or {}
        if state.get('status')!='complete' or state.get('provenance',{}).get('kind')!='reused_existing_baseline10k':return
        job=self.s['jobs'].get('export_control')
        if not job:return
        proof=read(self.primary,Path(job['output'])/'VERIFIED.json')
        if not proof or proof.get('step')!=10000 or not proof.get('export_tensor_exact_match'):return
        if proof.get('source')!=state['checkpoint']:raise RuntimeError('Reused control export source mismatch')
        seed=self.shared()
        if not seed:return
        job['verified']=True
        self.start_cohort('C_control','C',[20,35],seed,arms=('control',))
        self.event('reused_control_C_overlaps_history_training',rule='same frozen C episodes; selection waits for both arms')

    def c_roots(self):
        return [self.s['jobs'][key]['root'] for key in ['C','C_control'] if key in self.s['jobs']]

    def export(self):
        done=True
        for arm,status in self.s['training'].items():
            if status['status']=='history_abandoned':continue
            key='export_'+arm;node=self.c['nodes'][arm]['alias']
            if key not in self.s['jobs']:
                out=self.r/'exports'/(arm+self.label_suffix+'_'+stamp())
                remote(node,'from pathlib import Path\nimport json\nPath('+repr(str(out.parent))+').mkdir(exist_ok=True)\nprint("null")\n')
                cmd=[self.python,'-m','History.export','--checkpoint',status['checkpoint'],'--base-weights',self.c['base_weights'],'--output',str(out)]
                if arm=='history':cmd+=['--history']
                job=launch(node,cmd,str(out)+'.log',self.repo,self.env);job.update(output=str(out),node=node)
                self.s['jobs'][key]=job;self.event('export_started',arm=arm,**job)
            job=self.s['jobs'][key];proof=read(node,Path(job['output'])/'VERIFIED.json')
            if proof:
                if proof['step']!=self.stop_step or not proof['export_tensor_exact_match']:raise RuntimeError('Export proof failed')
                job['verified']=True
            else:
                if not still_running(node,job):raise RuntimeError('Export exited without verified bundle: '+job['log'])
                done=False
        if not done:return
        self.s['stage']='choose_first_eval';self.event('exports_verified')

    def shared(self):
        audit=read(self.primary,self.c['seed_audit'])
        if not audit or not audit.get('accepted'):return None
        return dict(manifest=str(Path(audit['shared'])/'valid_seeds.json'),sha256=audit['manifest_sha256'],cases=str(Path(audit['shared'])/'cases'))

    def model(self,arm):
        weights=self.s['jobs']['export_'+arm]['output']
        has_history=arm.startswith('history')
        return dict(label=arm+self.label_suffix,weights=weights,has_history=has_history,history=weights+'/history.pt' if has_history else None)

    def dropout60(self):
        """Additional matched 2000-step arm, only after registered dependence warning."""
        key='training_history60';node=self.c['nodes']['history60']['alias']
        if key not in self.s['jobs']:
            root=self.r/('stage_b_dropout60_'+stamp())
            not_before=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
            notice='\n## History dependence-triggered additional training notice — '+datetime.now(timezone.utc).isoformat()+\
                '\n- History60: same original8k, clean-only'+str(self.stop_step-8000)+'steps, dropout60%, '+node+\
                ' all8GPUs, earliest '+not_before+'. Existing evaluation episodes/workers finish first; no other task interrupted. '+\
                'Run '+str(root)+'. Original history/control D continue with registered k.\n'
            remote(self.primary,'import json,fcntl\nwith open('+repr(self.c['coord'])+',"a") as f:\n fcntl.flock(f,fcntl.LOCK_EX)\n f.write('+repr(notice)+')\nprint("null")\n')
            cmd=['/usr/bin/python3','-m','History.train_watchdog','--root',str(root),'--arm','history60',
                 '--repo',str(self.repo),'--paths',self.c['paths'],'--checkpoint',self.c['original_checkpoint'],
                 '--stage-a-gate',self.c['stage_a_gate'],'--not-before',not_before,
                 '--control-status',str(self.r/'stage_b/control/status.json'),'--dropout','.6','--stop-step',str(self.stop_step)]
            if self.c.get('task_weights'):cmd+=['--task-weights',self.c['task_weights']]
            job=launch(node,cmd,str(root)+'.log',self.repo,dict(PYTHONPATH=str(self.repo)))
            job.update(root=str(root),status_file=str(root/'history60/status.json'),node=node)
            self.s['jobs'][key]=job;self.event('dropout60_training_scheduled',**job)
        job=self.s['jobs'][key];status=read(node,job['status_file'])
        if not status:return False
        if status['status']=='needs_infrastructure_repair':raise RuntimeError('Dropout60 training requires infrastructure repair')
        if status['status']=='history_abandoned':
            self.s['dropout60_abandoned']=True;return True
        if status['status']!='complete':return False
        if 'export_history60' not in self.s['jobs']:
            out=self.r/'exports'/('history60'+self.label_suffix+'_'+stamp())
            cmd=[self.python,'-m','History.export','--checkpoint',status['checkpoint'],'--base-weights',self.c['base_weights'],
                 '--output',str(out),'--history']
            job=launch(node,cmd,str(out)+'.log',self.repo,self.env);job.update(output=str(out),node=node)
            self.s['jobs']['export_history60']=job;self.event('dropout60_export_started',**job)
        proof=read(node,Path(self.s['jobs']['export_history60']['output'])/'VERIFIED.json')
        if proof is None and not still_running(node,self.s['jobs']['export_history60']):
            raise RuntimeError('Dropout60 export exited without proof')
        return bool(proof and proof['step']==self.stop_step and proof['export_tensor_exact_match'])

    def start_cohort(self,name,phase,ks,seed,modes='normal',arms=('history','control')):
        arms=[a for a in arms if not(a=='history' and self.s.get('history_abandoned'))]
        root=self.r/'evaluation'/(name+'_'+stamp())
        models=[self.model(a) for a in arms];modelsfile=str(root)+'_models.json'
        labels={arm:model['label'] for arm,model in zip(arms,models)}
        allocation={a:self.c.get('eval_nodes',{}).get(a) or [self.c['nodes'][a]] for a in arms}
        placement={}
        for arm in arms:
            placement[labels[arm]]=[]
            for node in allocation[arm]:
                entry=dict(hostname=node['hostname'],gpus=node.get('gpus',list(range(8))))
                if node.get('output_base'):entry['output_base']=str(Path(node['output_base'])/root.name)
                placement[labels[arm]].append(entry)
        placementfile=str(root)+'_placement.json'
        script='from pathlib import Path\nimport json,subprocess,os\n'+\
               'Path('+repr(str(root.parent))+').mkdir(parents=True,exist_ok=True)\n'+\
               'with open('+repr(modelsfile)+',"x") as f:json.dump('+repr(models)+',f)\n'
        script+='with open('+repr(placementfile)+',"x") as f:json.dump('+repr(placement)+',f)\n'
        cmd=[self.python,'-m','History.evaluation.plan','--output',str(root),'--manifest',seed['manifest'],'--sha256',seed['sha256'],
             '--cases',seed['cases'],'--models',modelsfile,'--phase',phase,'--k',','.join(map(str,ks)),
             '--episodes','10' if phase=='D' else '20','--start-index','0' if phase=='D' else '10','--modes',modes]
        cmd+=['--placement',placementfile]
        script+='p=subprocess.run('+repr(cmd)+',cwd='+repr(str(self.repo))+',env=dict(os.environ,**'+repr(self.env)+'),capture_output=True,text=True)\n'
        script+='assert p.returncode==0,(p.stdout,p.stderr)\nprint(json.dumps({"root":'+repr(str(root))+'}))\n'
        remote(self.primary,script)
        notice='\n## History evaluation queue — '+datetime.now(timezone.utc).isoformat()+'\n- '+name+': '+\
               ', '.join(arm+' on '+node['alias']+' GPUs '+','.join(map(str,node.get('gpus',range(8)))) for arm in arms for node in allocation[arm])+\
               '; '+str(root)+'. Every worker checks for an idle GPU before starting; other processes are never stopped.\n'
        remote(self.primary,'import fcntl\nwith open('+repr(self.c['coord'])+',"a") as f:\n fcntl.flock(f,fcntl.LOCK_EX)\n f.write('+repr(notice)+')\nprint("null")\n')
        queue_jobs=[]
        for arm in arms:
            for node in allocation[arm]:
                state=(str(Path(node['output_base'])/(root.name+'_queue_'+arm))
                       if node.get('output_base') else str(root)+'_queue_'+arm+'_'+node['hostname'])
                cmd=['/usr/bin/python3','-m','History.evaluation.node_queue','--root',str(root),'--label',labels[arm],
                     '--repo',str(self.repo),'--hostname',node['hostname'],'--output',state]
                for key in ['source','simulator','runtime','model_env','sim_env','cuda','config']:
                    cmd+=['--'+key.replace('_','-'),self.c[key]]
                queue_env=dict(node.get('env',{}),PYTHONPATH=str(self.repo),PYTHONDONTWRITEBYTECODE='1')
                launched=launch(node['alias'],cmd,state+'.log',self.repo,queue_env)
                launched.update(node=node['alias'],output=state);queue_jobs.append(launched)
        health=str(root)+'_health'
        health_job=launch(self.primary,['/usr/bin/python3','-m','History.evaluation.health','--root',str(root),'--output',health,'--drain'],
                          health+'.log',self.repo,dict(PYTHONPATH=str(self.repo)))
        health_job.update(node=self.primary,output=health)
        job=dict(root=str(root),health=health,health_job=health_job,queues=queue_jobs,phase=phase,ks=list(ks),arms=arms,modes=modes)
        self.s['jobs'][name]=job;self.event('cohort_started',name=name,**job)

    def finished(self,name):
        job=self.s['jobs'][name];health=read(self.primary,Path(job['health'])/'status.json')
        if not health:
            if 'health_job' in job and not still_running(self.primary,job['health_job']):raise RuntimeError('Health monitor exited before first status')
            return False
        if any(g['runtime_alarm'] or g['worker_errors'] or g['drain_requested'] for g in health['groups'].values()):
            raise RuntimeError(f'{name} requires infrastructure diagnosis and fresh group rerun')
        if health['all_attempted'] and health['all_workers_terminal']:return True
        for queue in job.get('queues',[]):
            status=read(queue['node'],Path(queue['output'])/'status.json')
            terminal=status and status.get('workers') and all(w['state']=='complete' for w in status['workers'].values())
            if not terminal and not still_running(queue['node'],queue):raise RuntimeError('Node queue exited prematurely: '+queue['log'])
        return health['all_attempted'] and health['all_workers_terminal']

    def report(self,name,roots,options=()):
        key='report_'+name
        if key not in self.s['jobs']:
            out=self.r/'reports'/(name+'_'+stamp())
            cmd=[self.python,'-m','History.evaluation.report','--output',str(out),
                 '--history-label','history'+self.label_suffix,'--control-label','control'+self.label_suffix]+list(options)
            for root in roots:cmd+=['--root',root]
            job=launch(self.primary,cmd,str(out)+'.log',self.repo,self.env);job['output']=str(out)
            self.s['jobs'][key]=job;self.event('report_started',name=name,**job)
        report=read(self.primary,Path(self.s['jobs'][key]['output'])/'statistics.json')
        if report is None and not still_running(self.primary,self.s['jobs'][key]):
            raise RuntimeError('Report exited without result: '+self.s['jobs'][key]['log'])
        return report

    def overlap_selected_d(self):
        """k is already frozen; control D may run during history diagnostics.

        History D workers wait for their GPUs to be released. Require dependency
        servers to have loaded first so the two queues cannot race at startup.
        """
        if not self.c.get('overlap_d_with_dependency',False):return
        k=self.s['selection']['k'];name='D'+str(k)
        if name in self.s['jobs']:return
        health=read(self.primary,Path(self.s['jobs']['dependency']['health'])/'status.json')
        if not health or not health.get('workers'):return
        if not all(s and s['state'] in ('running','complete') for s in health['workers'].values()):return
        if any(g['runtime_alarm'] or g['worker_errors'] or g['drain_requested'] for g in health['groups'].values()):return
        self.start_cohort(name,'D',[k],self.c['d_seeds'])
        self.event('selected_D_overlaps_dependency',k=k,
                   rule='C selection is final; dependency warning continues D; history workers wait for idle GPU')

    def advance(self):
        stage=self.s['stage']
        if stage=='waiting_B':self.watch()
        elif stage=='export':self.export()
        elif stage=='choose_first_eval':
            seed=self.shared()
            if self.s['history_abandoned'] or not seed:
                self.start_cohort('D35','D',[35],self.c['d_seeds']);self.s['stage']='D35_before_C'
            else:
                self.start_cohort('C','C',[20,35],seed,arms=('history',) if 'C_control' in self.s['jobs'] else ('history','control'))
                self.s['stage']='C'
        elif stage=='D35_before_C':
            if self.finished('D35'):
                self.report('D35',[self.s['jobs']['D35']['root']])
                if self.s['history_abandoned']:
                    self.s['stage']='needs_final_report';self.event('history_abandoned_control_evaluation_finished');return
                seed=self.shared()
                if seed:self.start_cohort('C','C',[20,35],seed);self.s['stage']='C'
        elif stage=='C':
            if not self.finished('C'):return
            if 'C_control' in self.s['jobs'] and not self.finished('C_control'):return
            report=self.report('C',self.c_roots(),['--select'])
            if not report:return
            self.s['selection']=report['decision'];self.event('C_completed',selection=report['decision'])
            if report['decision'].get('append_k10'):
                self.start_cohort('C10','C',[10],self.shared());self.s['stage']='C10'
            else:self.s['stage']='dependency_start'
        elif stage=='C10':
            if not self.finished('C10'):return
            roots=self.c_roots()+[self.s['jobs']['C10']['root']]
            report=self.report('C10',roots,['--select','--initial-selection',self.s['jobs']['report_C']['output']+'/statistics.json'])
            if not report:return
            self.s['selection']=report['decision'];self.event('C10_completed',selection=report['decision']);self.s['stage']='dependency_start'
        elif stage=='dependency_start':
            self.start_cohort('dependency','dependency',[self.s['selection']['k']],self.shared(),modes='off,shuffle',arms=('history',))
            self.s['stage']='dependency'
        elif stage=='dependency':
            self.overlap_selected_d()
            if not self.finished('dependency'):return
            roots=self.c_roots()+[self.s['jobs']['dependency']['root']]
            if 'C10' in self.s['jobs']:roots.append(self.s['jobs']['C10']['root'])
            report=self.report('dependency',roots,['--dependency-k',str(self.s['selection']['k'])])
            if not report:return
            self.s['dependency']=report['decision'];self.event('dependency_completed',diagnostic=report['decision'])
            self.s['stage']='D_start'
        elif stage=='D_start':
            if self.s['dependency']['warning']:self.dropout60()
            k=self.s['selection']['k'];name='D'+str(k)
            if name not in self.s['jobs']:self.start_cohort(name,'D',[k],self.c['d_seeds'])
            self.s['stage']='D';self.s['selected_d']=name
        elif stage=='D':
            if self.s['dependency']['warning']:self.dropout60()
            name=self.s['selected_d']
            if not self.finished(name):return
            if not self.report(name,[self.s['jobs'][name]['root']]):return
            self.s['stage']='dropout60' if self.s['dependency']['warning'] else 'needs_final_report';self.event('primary_evaluation_complete',k=self.s['selection']['k'],
                dropout60_required=self.s['dependency']['warning'],baseline_at_selected_k_required=self.s['selection']['k']!=35,
                visual_failure_review_required=True)
        elif stage=='dropout60':
            if not self.dropout60():return
            if self.s.get('dropout60_abandoned'):
                self.s['stage']='needs_final_report';self.event('dropout60_abandoned_after_registered_retry');return
            self.start_cohort('D_history60','D',[self.s['selection']['k']],self.c['d_seeds'],arms=('history60',))
            self.s['stage']='D_history60'
        elif stage=='D_history60':
            if not self.finished('D_history60'):return
            if not self.report('D_history60',[self.s['jobs']['D_history60']['root'],self.s['jobs'][self.s['selected_d']]['root']]):return
            self.s['stage']='needs_final_report';self.event('dropout60_evaluation_completed')
        self.save()


def main(a):
    lock=Path(a.state).with_suffix('.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pipeline=Pipeline(json.loads(Path(a.config).read_text()),a.state)
    while pipeline.s['stage']!='needs_final_report':
        try:
            pipeline.advance()
        except Exception as exc:
            pipeline.s['needs_diagnosis']=repr(exc);pipeline.event('coordinator_error',error=repr(exc));raise
        time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--state',required=True)
    main(p.parse_args())
