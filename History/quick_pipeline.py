"""Paired v2 continuation with a mandatory quick-validation decision at9k."""
import argparse
from datetime import datetime,timedelta,timezone
import fcntl
import json
from pathlib import Path
import time

from History.pipeline import Pipeline,launch,read,remote,stamp,still_running


class QuickPipeline(Pipeline):
    def __init__(self,config,statefile):
        fresh=not Path(statefile).exists()
        super().__init__(dict(config,stop_step=9000),statefile)
        if fresh:self.s['stage']='waiting_A'
        self.stop_step=self.s.get('active_stop',9000)
        self.label_suffix=str(self.stop_step//1000)+'k'
        self.env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        self.save()

    def model(self,arm):
        if arm=='baseline':
            return dict(label='baseline8k',weights=self.c['original_weights'],has_history=False,history=None)
        return super().model(arm)

    def result_job(self,name,module,arguments,filename):
        key='result_'+name
        if key not in self.s['jobs']:
            output=self.r/'reports'/(name+'_'+stamp())
            remote(self.primary,'from pathlib import Path\nPath('+repr(str(output.parent))+').mkdir(exist_ok=True)\nprint("null")\n')
            command=[self.python,'-m',module,'--output',str(output)]+list(arguments)
            job=launch(self.primary,command,str(output)+'.log',self.repo,self.env)
            job.update(output=str(output),node=self.primary)
            self.s['jobs'][key]=job;self.event('report_started',name=name,**job)
        job=self.s['jobs'][key];result=read(self.primary,Path(job['output'])/filename)
        if result is None and not still_running(self.primary,job):raise RuntimeError('Report failed: '+job['log'])
        return result

    def nodes_ready(self):
        ready=True
        for arm in ('history','control'):
            node=self.c['nodes'][arm]
            result=remote(node['alias'],'import json,os,shutil,socket,subprocess\n'+
                'print(json.dumps(dict(hostname=socket.gethostname(),uid=os.getuid(),free=shutil.disk_usage('+repr(str(self.r))+').free,'+
                'occupied=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip())))\n')
            if result['hostname']!=node['hostname'] or result['uid']!=node['uid']:raise RuntimeError('Training host/account changed')
            if result['free']<300*1024**3:raise RuntimeError('Less than300GiB before paired training')
            ready=ready and not result['occupied']
        return ready

    def start_training(self,extension=False):
        if not self.nodes_ready():return False
        root=self.r/('stage_b_12k' if extension else 'stage_b_9k')
        not_before=self.s['extension_not_before'] if extension else self.c['not_before']
        remote(self.primary,'from pathlib import Path\nPath('+repr(str(root))+').mkdir(exist_ok=True)\nprint("null")\n')
        for arm in ('control','history'):
            key=f'train{self.stop_step}_{arm}'
            if key in self.s['jobs']:continue
            checkpoint=(self.s['training9'][arm]['checkpoint'] if extension else self.c['stage_a']+'/'+arm+'_train8000to8050/output/checkpoints/global_step_8050')
            command=['/usr/bin/python3','-m','History.train_watchdog','--root',str(root),'--arm',arm,
                '--repo',str(self.repo),'--paths',self.c['paths'],'--checkpoint',checkpoint,
                '--stage-a-gate',self.c['stage_a_gate'],'--not-before',not_before,
                '--stop-step',str(self.stop_step),'--task-weights',self.c['sidecars']+'/sampling.json',
                '--fixed-probe-manifest',self.c['sidecars']+'/probes.json','--save-steps','1500' if extension else '500']
            if extension:command+=['--extension']
            else:command+=['--initial-attempt',self.c['stage_a']+'/'+arm+'_attempt.json']
            if arm=='history':
                multiplier=self.s['training9'][arm]['attempts'][-1]['lr_multiplier'] if extension else 20
                command+=['--control-status',str(root/'control/status.json'),'--history-lr-multiplier',str(multiplier),
                    '--history-warmup-steps','50','--dropout','.2']
            node=self.c['nodes'][arm]['alias']
            job=launch(node,command,str(root/(arm+'_watchdog.log')),self.repo,dict(PYTHONPATH=str(self.repo)))
            job.update(node=node,output=str(root),status_file=str(root/arm/'status.json'))
            self.s['jobs'][key]=job;self.event('paired_training_scheduled',arm=arm,stop_step=self.stop_step,**job)
        return True

    def watch_training(self):
        statuses={}
        for arm in ('history','control'):
            job=self.s['jobs'][f'train{self.stop_step}_{arm}']
            status=read(job['node'],job['status_file']);statuses[arm]=status
            if status and status['status'] in ('needs_infrastructure_repair','history_abandoned'):
                raise RuntimeError(f'{arm} requires registered recovery: {status}')
            if not status and not still_running(job['node'],job):raise RuntimeError('Training watchdog exited: '+job['log'])
        self.s['training']=statuses;self.save()
        return all(status and status['status']=='complete' for status in statuses.values())

    def training_report(self):
        arguments=[]
        for arm in ('history','control'):
            arguments+=['--status',arm+'='+self.s['jobs'][f'train{self.stop_step}_{arm}']['status_file']]
        if self.c.get('probe_service'):arguments+=['--probe-index',self.c['probe_service']['output']+'/index.json']
        return self.result_job('training'+self.label_suffix,'History.report_training',arguments,'v2_training.json')

    def service_probes(self):
        service=self.c.get('probe_service')
        if not service:return True
        if self.s.get('probe_service_failed'):return True
        try:
            key='offline_probes'
            if key not in self.s['jobs']:
                job=launch(service['node'],['/usr/bin/python3','-m','History.probe_watchdog','--config',service['config']],
                    service['output']+'_controller.log',self.repo,dict(PYTHONPATH=str(self.repo)))
                job.update(node=service['node'],output=service['config']);self.s['jobs'][key]=job
                self.event('independent_probes_started',**job)
            job=self.s['jobs'][key]
            result=read(service['node'],service['output']+'/result.json')
            if result:
                self.s['probe_service_result']=result
                return True
            if not still_running(service['node'],job):raise RuntimeError('Independent probe service exited; see '+job['log'])
            return False
        except Exception as error:
            self.s['probe_service_failed']=repr(error)
            self.event('independent_probe_error',error=repr(error),training_unaffected=True)
            return True

    def cohort(self,name,phase,ks,seed,modes='normal',arms=('history','control')):
        if name not in self.s['jobs']:self.start_cohort(name,phase,ks,seed,modes,arms)
        return self.finished(name)

    def reserve_extension(self):
        if not self.s.get('quick_decision',{}).get('extend_to_12000'):
            raise RuntimeError('12k continuation requires the preregistered positive signal and clean gate')
        if 'extension_not_before' in self.s:return
        not_before=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
        notice=('\n## History v2 positive-signal continuation — '+datetime.now(timezone.utc).isoformat()+'\n'+
            '- B6/B7 (or configured paired nodes)9k→12k,8GPUs each, earliest '+not_before+'. '+str(self.r)+
            '. Both nodes must be idle; wait for RTC episodes, never terminate others. Decision '+json.dumps(self.s['quick_decision'])+'\n')
        remote(self.primary,'import fcntl\nwith open('+repr(self.c['coord'])+',"a") as stream:\n'+
            ' fcntl.flock(stream,fcntl.LOCK_EX)\n stream.write('+repr(notice)+')\nprint("null")\n')
        self.s['extension_not_before']=not_before;self.event('extension_reserved',not_before=not_before)

    def advance(self):
        self.service_probes()
        stage=self.s['stage']
        if stage=='waiting_A':
            gate=read(self.primary,self.c['stage_a_gate'])
            if not gate:return
            if not gate['passed'] or gate['accepted_training_updates']!=50:raise RuntimeError('Invalid real-model stageA gate')
            self.s['stage']='start_B9';self.event('A_accepted',gate=self.c['stage_a_gate'])
        elif stage=='start_B9':
            if datetime.now(timezone.utc)<datetime.fromisoformat(self.c['not_before']):return
            if self.start_training():self.s['stage']='B9'
        elif stage in ('B9','B12'):
            if not self.watch_training():return
            if not self.service_probes():return
            if not self.training_report():return
            if stage=='B9':self.s['training9']=self.s['training']
            self.s['stage']='export';self.event('paired_training_completed',stop_step=self.stop_step)
        elif stage=='export':self.export()
        elif stage=='choose_first_eval':
            self.s['stage']='C9' if self.stop_step==9000 else 'D12'
        elif stage=='C9':
            seed=self.shared()
            if not seed:return
            if not self.cohort('C9','C',[20,35],seed):return
            self.s['stage']='diagnostic9';self.event('C9_completed')
        elif stage=='diagnostic9':
            if not self.cohort('dependency9','dependency',[20],self.shared(),'off,shuffle',('history',)):return
            self.s['stage']='baseline9';self.event('dependency9_completed',k=20)
        elif stage=='baseline9':
            if not self.cohort('baseline9','C',[20,35],self.shared(),arms=('baseline',)):return
            self.s['stage']='quick_decision'
        elif stage=='quick_decision':
            arguments=['--history-status',self.s['jobs']['train9000_history']['status_file'],
                '--closure-reference',self.c['sidecars']+'/gripper_closure_reference.json']
            if self.c.get('probe_service'):arguments+=['--probe-index',self.c['probe_service']['output']+'/index.json']
            for name in ('C9','dependency9','baseline9'):arguments+=['--root',self.s['jobs'][name]['root']]
            report=self.result_job('quick9k','History.quick_report',arguments,'quick_validation.json')
            if not report:return
            self.s['quick_decision']=report['decision'];self.s['selection']=report['k_selection']
            self.event('quick_validation_decision',decision=report['decision'],dependency_warning=report['dependency']['warning'])
            if report['decision']['extend_to_12000']:
                self.reserve_extension()
                self.s['stage']='C10' if self.s['selection']['append_k10'] else 'start_B12'
            else:self.s['stage']='quick_complete'
        elif stage=='C10':
            if not self.cohort('C10','C',[10],self.shared()):return
            report=self.report('C10',[self.s['jobs'][name]['root'] for name in ('C9','C10')])
            if not report:return
            program=('import json,sys\nsys.path.insert(0,'+repr(str(self.repo))+')\n'+
                'from History.evaluation.report import collect\nfrom History.evaluation.statistics import select_k10_extension\n'+
                'rows,_,_=collect('+repr([self.s['jobs'][name]['root'] for name in ('C9','C10')])+')\n'+
                'print(json.dumps(select_k10_extension(rows,"history9k","control9k",'+repr(self.s['selection'])+')))\n')
            result=remote(self.primary,'import os\nos.execv('+repr(self.python)+','+repr([self.python,'-c',program])+')\n')
            self.s['selection']=result;self.s['stage']='start_B12';self.event('k10_extension_completed',selection=result)
        elif stage=='start_B12':
            if not self.s['quick_decision']['extend_to_12000']:raise RuntimeError('No positive signal')
            if datetime.now(timezone.utc)<datetime.fromisoformat(self.s['extension_not_before']):return
            self.stop_step=12000;self.label_suffix='12k';self.s['active_stop']=12000
            for arm in ('history','control'):
                if 'export_'+arm in self.s['jobs']:
                    self.s['jobs']['export9_'+arm]=self.s['jobs'].pop('export_'+arm)
            if self.start_training(extension=True):self.s['stage']='B12'
        elif stage=='D12':
            candidate=self.s['selection']['k']
            if not self.cohort('D12','D',[candidate],self.c['d_seeds']):return
            roots=[self.s['jobs']['D12']['root']]
            baseline=self.c.get('baseline_d_reuse',{}).get(str(candidate))
            if baseline:roots.append(baseline)
            else:
                if not self.cohort('baselineD12','D',[candidate],self.c['d_seeds'],arms=('baseline',)):return
                roots.append(self.s['jobs']['baselineD12']['root'])
            self.s['d12_roots']=roots
            if not self.report('D12',roots):return
            self.s['stage']='dependency12';self.event('D12_completed',k=candidate)
        elif stage=='dependency12':
            if not self.cohort('dependency12','D',[self.s['selection']['k']],self.c['d_seeds'],'off,shuffle',('history',)):return
            roots=self.s['d12_roots']+[self.s['jobs']['dependency12']['root']]
            if not self.report('final12k',roots):return
            self.s['stage']='extended_complete';self.event('full_D_dependency_completed',visual_failure_review_required=True)
        elif stage not in ('quick_complete','extended_complete'):raise ValueError('Unknown v2 pipeline stage: '+stage)
        self.save()


def main(args):
    path=Path(args.state)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pipeline=QuickPipeline(json.loads(Path(args.config).read_text()),path)
        while pipeline.s['stage'] not in ('quick_complete','extended_complete'):
            try:pipeline.advance()
            except Exception as error:
                pipeline.s['needs_diagnosis']=repr(error);pipeline.event('v2_pipeline_error',error=repr(error));raise
            time.sleep(60)
        marker=pipeline.r/'PIPELINE_COMPUTE_FINISHED.json'
        remote(pipeline.primary,'import json\nfrom pathlib import Path\n'+
            'with Path('+repr(str(marker))+').open("x") as stream:json.dump('+repr(dict(stage=pipeline.s['stage'],
                decision=pipeline.s.get('quick_decision'),visual_failure_review_required=True))+',stream,indent=2)\nprint("null")\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--state',required=True)
    main(parser.parse_args())
