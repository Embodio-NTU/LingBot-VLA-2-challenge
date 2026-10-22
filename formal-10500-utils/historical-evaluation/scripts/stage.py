import os,json,subprocess,shlex,hashlib,time
from pathlib import Path
P=Path(os.environ['ABLATION_ROOT']);N=Path(os.environ['NODE_ROOT']);n=json.loads((N/'assignment.json').read_text());I=Path(n['root']);pilot=os.environ.get('PILOT')=='1'
for d in ['logs','reports','cache']:(N/d).mkdir(exist_ok=True)
assert (I/'RoboTwin/assets/objects/objaverse/list.json').is_file() and not str((I/'RoboTwin/assets').resolve()).startswith('/dev/shm/')
time.sleep(5)
rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,name','--format=csv,noheader,nounits'],text=True)
free={int(x.split(',')[0]) for x in rows.splitlines() if int(x.split(',')[1])<100 and int(x.split(',')[2])<5 and x.split(',')[3].strip()==n['gpu_name']};n['gpus']=[g for g in n['gpus'] if g in free];assert n['gpus'],'No idle GPU'
mem_kb=int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')).split()[1]);max_gpu=max(0,(mem_kb*1024-20*2**30)//(10*2**30));n['gpus']=n['gpus'][:max_gpu];assert n['gpus'],'Insufficient host RAM for model/simulator staging'
if pilot:n['gpus']=n['gpus'][:1];n['slots']=1
command='source '+shlex.quote(str(I/'activate.sh'))+'; python -B -c '+shlex.quote("import json,importlib;from pathlib import Path;M=json.loads(Path("+repr(str(P/'manifest.json'))+").read_text());[importlib.import_module('envs.'+t) for t in M['tasks']];print('ALL_TASK_IMPORTS_OK',len(M['tasks']))")
with (N/'logs/preflight.log').open('x') as log:subprocess.run(['bash','-c',command],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(n['gpus'][0])),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
# Shared immutable model copies: hashes at staging source and actual weights validated by strict loader.
if n['kind']!='case':
 models=['7k','8k','9k'] if n['kind']=='k' else ['5k','6k','7k','8k','9k']
 for model in models:
  p=P/'models'/model/'VERIFIED.json';start=time.time()
  while not p.exists() or not (p.parent/'SOURCE_MATCH.json').exists():
   assert time.time()-start<3600;time.sleep(10)
  r=json.loads(p.read_text());assert r['tensors']==1708
  for s in r['shards']:assert (p.parent/s['file']).stat().st_size==s['bytes']
original=(P/'scripts/original_server_v2.sh').read_text();old='/var/tmp/chenyuhong/robotwin2/evaluations/lingbot_vla2_8k9k_20261017_10ep'
server=original.replace(old,str(P)).replace('server_v2.py','server.py').replace('"$2" "$3"','"$2" "$3" "$4"')
server=server.replace('"$E/cache/torch_extensions/$1"',str(N/'cache/torch_extensions')+'/$1').replace('"$E/cache/$1"',str(N/'cache')+'/$1')
(N/'server.sh').write_text(server)
episode='#!/bin/bash\nset -euo pipefail\nsource '+str(I/'activate.sh')+'\nexport PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8\nexport PYTHONPATH=/media/home/chenyuhong/lingbot/native_sources/repos/lingbot-vla-v2:'+str(P/'scripts')+':"$PYTHONPATH"\nexec python -u '+str(P/'scripts/episode.py')+'\n'
(N/'episode.sh').write_text(episode)
time.sleep(5)
rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
free={int(x.split(',')[0]) for x in rows.splitlines() if int(x.split(',')[1])<100 and int(x.split(',')[2])<5};n['gpus']=[g for g in n['gpus'] if g in free];assert n['gpus']
(N/'node.json').write_text(json.dumps(n,indent=2));print('NODE_STAGED',n['alias'],n['kind'],n['gpus'],flush=True)
os.execv('/usr/bin/python3',['python3','-u',str(P/'scripts/worker.py')])
