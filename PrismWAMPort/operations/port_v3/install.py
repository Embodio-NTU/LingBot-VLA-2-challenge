"""Install new-run CPU services after completed GPU acceptance; no trainer control."""
import argparse,json,os,pathlib,subprocess,sys
p=argparse.ArgumentParser()
for name in ('run','launch','code','acceptance','frozen-assets','python','rclone','drive-parent'):
 p.add_argument('--'+name,required=True)
p.add_argument('--services',nargs='+',choices=('monitor','wandb'),required=True,
               help='Explicit independently authorized services; no implicit W&B activation')
a=p.parse_args();run=pathlib.Path(a.run).resolve();code=pathlib.Path(a.code).resolve()
if len(set(a.services))!=len(a.services):raise ValueError('Duplicate service selection')
sys.path.insert(0,str(code))
from s1_elastic import CheckpointStore,atomic_json
from s1_supervisor import read_json
from s1_logic import sha256
store=CheckpointStore(run);policy=read_json(run/'run_policy.json');base=read_json(run/'base.json')['provenance']
acceptance=read_json(a.acceptance)
if acceptance['status']!='PASS_PORT_V3_ACCEPTANCE' or policy['purpose']!='formal':raise ValueError('Formal acceptance missing')
for key in ('source_sha256','config_sha256','manifest_sha256','calibration_receipt_sha256','prefix_manifest_sha256'):
 if policy[key]!=acceptance['formal_policy'][key]:raise ValueError('Formal/accepted policy differs: '+key)
if base['init_from']['sha256']!=acceptance['initialization_sha256']:raise ValueError('Initializer differs')
if sha256(a.frozen_assets)!=acceptance['frozen_assets_sha256']:raise ValueError('Frozen asset references changed')
if base['config']['total_updates']!=600 or base['config']['microbatch']!=1:raise ValueError('Untested formal budget/batch')
if store.format!='port_v3_split_resume_v1':raise ValueError('Require model-only v3 uploader')
(run/'monitor').mkdir(exist_ok=True);scripts=pathlib.Path(__file__).resolve().parent
commands={
 'monitor':[a.python,str(scripts/'monitor.py'),'--root',str(run),'--expected-run-id',store.run_id,
  '--rclone',a.rclone,'--drive-parent',a.drive_parent,'--launch-receipt',a.launch,'--code',str(code),'--frozen-assets',a.frozen_assets],
 'wandb':[a.python,str(scripts/'wandb_logger.py'),'--root',str(run),'--expected-run-id',store.run_id]}
units=[];unitroot=pathlib.Path.home()/'.config/systemd/user';unitroot.mkdir(parents=True,exist_ok=True)
for kind in a.services:
 command=commands[kind]
 name='port-v3-'+store.run_id[:8]+'-'+kind+'.service';path=unitroot/name
 if path.exists():raise ValueError('Service exists; inspect before changing')
 if any(any(c in arg for c in '\n\r%"') for arg in command):raise ValueError('Unsafe service argument')
 content='\n'.join(['[Unit]','Description=Port v3 '+kind+' '+store.run_id,'After=network-online.target',
  '[Service]','Type=simple','Environment=CUDA_VISIBLE_DEVICES=','Environment=OMP_NUM_THREADS=2',
  'Environment=PYTHONUNBUFFERED=1','Environment=PYTHONPATH='+str(code),
  'ExecStart='+' '.join('"'+arg+'"' for arg in command),'Restart=on-failure','RestartSec=30',
  'KillMode=mixed' if kind=='wandb' else 'KillMode=control-group',
  'TimeoutStopSec=90' if kind=='wandb' else 'TimeoutStopSec=30',
  'StandardOutput=append:'+str(run/'monitor'/(kind+'.service.log')),
  'StandardError=append:'+str(run/'monitor'/(kind+'.service.log')),'[Install]','WantedBy=default.target',''])
 fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,'w') as f:f.write(content)
 units.append(name)
subprocess.run(['systemctl','--user','daemon-reload'],check=True)
subprocess.run(['systemctl','--user','enable','--now',*units],check=True)
receipt={'run_id':store.run_id,'activated_kinds':a.services,'services':units,'scripts_sha256':{f.name:sha256(f) for f in scripts.glob('*.py')},
 'acceptance_sha256':sha256(a.acceptance),'frozen_assets_sha256':sha256(a.frozen_assets),
 'status':subprocess.check_output(['systemctl','--user','show',*units,'--property=Id,ActiveState,SubState,MainPID'],text=True),
 'drive_folder':'port_v3_'+store.run_id,'routine_seconds':1800}
if 'wandb' in a.services:receipt['wandb_url']='https://wandb.ai/lingbot-challenge/lingbot-prismwam/runs/port-v3-'+store.run_id
atomic_json(run/'monitor'/('services_installed_'+'_'.join(a.services)+'.json'),receipt)
previous=read_json(run/'monitor/services_installed.json',{'services':[]})
atomic_json(run/'monitor/services_installed.json',dict(receipt,services=sorted(set(previous['services']+units))))
print(json.dumps(receipt),flush=True)
