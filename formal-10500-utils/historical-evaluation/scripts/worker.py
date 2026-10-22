import os,json,time,subprocess,socket,urllib.request,signal,threading,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(os.environ['ABLATION_ROOT']);N=Path(os.environ['NODE_ROOT']);n=json.loads((N/'node.json').read_text());I=Path(n['root']);URL='http://10.30.40.84:18985/';pilot=os.environ.get('PILOT')=='1'
def call(op,d):
 for i in range(6):
  try:
   with urllib.request.urlopen(urllib.request.Request(URL+op,data=json.dumps(d).encode(),headers={'Content-Type':'application/json'}),timeout=60) as r:return json.load(r)
  except Exception:
   if i==5:raise
   time.sleep(5)
def kill(p):
 if p.poll() is not None:return
 os.killpg(p.pid,signal.SIGTERM)
 try:p.wait(timeout=20)
 except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
def health(port):
 try:
  with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz',timeout=2) as r:return r.status==200
 except Exception:return False
def loop(gpu,slot,kind,ckpt,port,screen_helper=False):
 worker=f'{socket.gethostname()}:gpu{gpu}:slot{slot}:{kind}';completed=0
 while True:
  j=call('claim',dict(kind=kind,ckpt=ckpt,worker=worker,gpu_name=n['gpu_name'],precision='bf16' if kind=='k' else 'fp32'))
  if j['kind'] in ['done','paused']:print('WORKER_'+j['kind'].upper(),worker,j,flush=True);return
  if j['kind']=='wait':
   if screen_helper and not call('status',{})['screening']:return
   time.sleep(10);continue
  job=j['job'];J=N/'jobs'/job['id']/job['lease'];J.mkdir(parents=True);(J/'job.json').write_text(json.dumps(job,indent=2));call('heartbeat',dict(lease=job['lease'],job_dir=str(J)))
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),JOB_ROOT=str(J),POLICY_PORT=str(port),WARP_CACHE_PATH=str(J/'warp_cache'))
  with (J/'episode.log').open('x') as log:
   p=subprocess.Popen(['bash',str(N/'episode.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);start=time.time();error=None
   limit=1800 if kind=='case' else (7200 if kind=='k' else 2400)
   while p.poll() is None:
    time.sleep(15);hb=call('heartbeat',dict(lease=job['lease']))
    if not hb['ok'] or time.time()-start>limit:kill(p);error=f'lease expired or timeout>{limit}s; no retry';break
  result=J/'result.json'
  if result.exists():r=json.loads(result.read_text())
  elif kind=='case':r=dict(status='error',setting=job['setting'],task=job['task'],seed=job['seed'],error=error or f'exit={p.returncode}',job_dir=str(J))
  else:r=dict(ckpt=ckpt,k=job['k'],setting=job['setting'],task=job['task'],seed=job['seed'],success=0,episode_steps=0,num_inference_calls=0,wall_time_s=time.time()-start,error=error or f'exit={p.returncode}',job_dir=str(J))
  if r.get('error') and kind!='case':
   import re
   matches=re.findall(r'step: \x1b\[92m(\d+) /', (J/'episode.log').read_text(errors='replace'))
   if matches:r['episode_steps']=max(r.get('episode_steps',0),int(matches[-1]))
   trace=J/'inference.jsonl'
   if trace.exists():r['num_inference_calls']=max(r.get('num_inference_calls',0),len(trace.read_text().splitlines()))
   r['partial_counts']=True
  if p.returncode and not r.get('error'):r.update(success=0,error=f'process exit={p.returncode} after result; no retry')
  if kind!='case':
   r.update(episode_index=job['episode_index'],inference_started=(J/'inference_started.json').exists(),status=('runtime_error' if (J/'inference_started.json').exists() else 'invalid_env') if r.get('error') else 'valid')
  if not result.exists():
   with result.open('x') as f:json.dump(r,f,indent=2)
  response=call('finish',dict(lease=job['lease'],worker=worker,result=r));print('FINISH',worker,job['id'],r.get('success'),r.get('error'),response,flush=True)
  completed+=1
  if pilot:return

def gpuworker(gpu,index):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PROBE_REPORT=str(N/'reports'/f'render-gpu{gpu}.json'))
 subprocess.run(['bash','-c',f'source {I}/activate.sh; python -B {I}/tools/render_probe.py'],env=env,check=True,timeout=180)
 if n['kind']=='case':loop(gpu,0,'case','',0);return
 if call('status',{})['screening']:loop(gpu,0,'case','',0,screen_helper=True)
 ckpts=['7k','8k','9k'] if n['kind']=='k' else ['5k','6k','7k','8k','9k'];ckpts=ckpts[index%len(ckpts):]+ckpts[:index%len(ckpts)]
 for ckpt in ckpts:
  if call('status',{})['paused'].get(n['kind']):return
  precision='bf16' if n['kind']=='k' else 'fp32'
  with socket.socket() as sock:
   sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
  proof=N/'reports'/f'{ckpt}-{precision}-gpu{gpu}.json'
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),SERVER_PROOF=str(proof))
  with (N/'logs'/f'server-{ckpt}-gpu{gpu}.log').open('x') as log:
   p=subprocess.Popen(['bash',str(N/'server.sh'),str(gpu),ckpt,str(port),precision],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:
    start=time.time()
    while not health(port):
     if p.poll() is not None:raise RuntimeError(f'server {ckpt} {precision} GPU{gpu} exit{p.returncode}')
     if time.time()-start>1200:raise RuntimeError('server load timeout')
     time.sleep(5)
    print('GPU_READY',gpu,ckpt,precision,flush=True)
    with ThreadPoolExecutor(max_workers=n['slots']) as pool:
     fs=[pool.submit(loop,gpu,slot,n['kind'],ckpt,port) for slot in range(n['slots'])]
     for f in fs:f.result()
   finally:kill(p)
  if pilot:return
print('WORKER_START',n,flush=True)
with ThreadPoolExecutor(max_workers=len(n['gpus'])) as pool:
 fs=[pool.submit(gpuworker,g,i+n.get('model_offset',0)) for i,g in enumerate(n['gpus'])]
 for f in fs:f.result()
print('NODE_WORK_FINISHED',flush=True)
