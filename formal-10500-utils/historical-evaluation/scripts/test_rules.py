import os,tempfile,json,hashlib
from pathlib import Path
source=Path(__file__).with_name('coordinator.py').read_text().split('threading.Thread(target=reporter')[0]
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);(p/'reports').mkdir();tasks=['t'+str(i) for i in range(5)]
 (p/'manifest.json').write_text(json.dumps(dict(tasks=tasks,k_gpu='A100')));(p/'cluster.json').write_text('{"allowed_ips":[]}');os.environ.update(ABLATION_ROOT=tmp,QUEUE_DB=tmp+'/q.sqlite');n={};exec(compile(source,'coordinator','exec'),n);d=n['db'];n['setmeta']('phase','coarse')
 for ck in ['7k','8k','9k']:
  for k in [5,10,15,20,25,35,50]:n['group']('coarse',ck,k,'clean',50)
 req=dict(kind='k',worker='w',ckpt='7k',precision='bf16',gpu_name='A100');assert n['handle']('claim',req)['kind']=='wait'
 # Each task's seed0 invalid; all21groups must share fixed seeds1..50.
 for t in tasks:
  for seed in range(51):
   r=dict(status='valid' if seed else 'invalid_env',expert_success=bool(seed),task=t,setting='clean',seed=seed,error=None if seed else 'UnStableError')
   d.execute("INSERT OR REPLACE INTO jobs(id,kind,gid,setting,task,seed,ckpt,k,state,result) VALUES (?,?,?,?,?,?,?,?,?,?)",(f'screen/clean/{t}/{seed:03d}','case','screen','clean',t,seed,'',0,'done',json.dumps(r)));n['immutable'](n['casepath']('clean',t,seed),r)
 n['advance']();assert n['mapping_ready']();f=p/'valid_seeds.json';digest=hashlib.sha256(f.read_bytes()).hexdigest()
 for t in tasks:assert n['map_for']('clean',t)==list(range(1,51))
 job=n['handle']('claim',req)['job'];assert job['seed']==1 and job['episode_index']==0
 # Pre-inference error triggers shared replacement, not runtime pause; original manifest retained.
 r=dict(ckpt=job['ckpt'],k=job['k'],setting='clean',task=job['task'],seed=1,episode_index=0,success=0,error='setup crash',status='invalid_env',episode_steps=0,num_inference_calls=0,wall_time_s=1)
 n['handle']('finish',dict(lease=job['lease'],worker='w',result=r));assert not n['meta']('paused_k');assert n['handle']('claim',req)['kind']=='wait'
 t=job['task'];j=d.execute("SELECT * FROM jobs WHERE kind='case' AND task=? AND seed=51",(t,)).fetchone();n['finish_case'](j,dict(status='valid',expert_success=True,task=t,setting='clean',seed=51));n['advance']()
 assert n['map_for']('clean',t)[0]==51 and n['map_for']('clean',t)[1:]==list(range(2,51));assert hashlib.sha256(f.read_bytes()).hexdigest()==digest;assert not n['meta']('needs_remap');assert d.execute('SELECT count(*) FROM history').fetchone()[0]==1
 # Run errors at <200 must not pause; crossing200 with5/200 triggers even if last result valid.
 gid='coarse-7k-k5-clean';jobs=d.execute('SELECT * FROM jobs WHERE gid=? ORDER BY id',(gid,)).fetchall()
 for i,j in enumerate(jobs[:199]):
  r=dict(ckpt=j['ckpt'],k=j['k'],setting='clean',task=j['task'],seed=n['actual'](j),episode_index=j['seed'],success=0,error='runtime failure' if i<5 else None,status='runtime_error' if i<5 else 'valid',episode_steps=0,num_inference_calls=1,wall_time_s=1)
  n['store_result'](j,r)
 assert not n['meta']('paused_k')
 j=jobs[199];n['store_result'](j,dict(ckpt=j['ckpt'],k=j['k'],setting='clean',task=j['task'],seed=n['actual'](j),episode_index=j['seed'],success=1,status='valid',episode_steps=1,num_inference_calls=1,wall_time_s=1))
 assert n['meta']('paused_k')['runtime_errors']==5 and n['meta']('paused_k')['evaluated']==200
 # Persistence and all21 precision metadata.
 d.commit();d.close();n2={};exec(compile(source,'coordinator','exec'),n2);assert n2['meta']('paused_k');assert n2['status']()['attention']['all_21_groups_identical']
 print('PASS prescreen barrier, all21 paired seed replacement, immutable original manifest/history, environment errors never pause, runtime warmup199/200, crossing threshold on valid finish, durable restart')
