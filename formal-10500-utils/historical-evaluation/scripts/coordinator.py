import os,json,time,sqlite3,threading,uuid,hashlib,traceback
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
P=Path(os.environ['ABLATION_ROOT']);M=json.loads((P/'manifest.json').read_text());C=json.loads((P/'cluster.json').read_text());lock=threading.RLock()
DB=Path(os.environ['QUEUE_DB']);db=sqlite3.connect(DB,check_same_thread=False);db.row_factory=sqlite3.Row
# Separate queue: original FP32 coordinator and its active leases are untouched.
db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
CREATE TABLE IF NOT EXISTS groups(id TEXT PRIMARY KEY,study TEXT,phase TEXT,ckpt TEXT,k INT,setting TEXT,n INT);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,kind TEXT,gid TEXT,setting TEXT,task TEXT,seed INT,ckpt TEXT,k INT,state TEXT DEFAULT 'pending',lease TEXT,worker TEXT,expires REAL,started REAL,result TEXT);
CREATE INDEX IF NOT EXISTS pending ON jobs(state,kind,ckpt);
CREATE TABLE IF NOT EXISTS events(ts REAL,kind TEXT,data TEXT);
CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY,gid TEXT,result TEXT);
CREATE TABLE IF NOT EXISTS rejected(setting TEXT,task TEXT,seed INT,reason TEXT,PRIMARY KEY(setting,task,seed));
''')
def meta(k,default=None):
 r=db.execute('SELECT value FROM meta WHERE key=?',(k,)).fetchone();return json.loads(r[0]) if r else default
def setmeta(k,v):db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',(k,json.dumps(v)))
def event(k,r):db.execute('INSERT INTO events VALUES (?,?,?)',(time.time(),k,json.dumps(r)))
def atomic(p,r):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(r,indent=2));t.replace(p)
def immutable(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(r,f,indent=2)
def group(phase,ck,k,setting,n):
 gid=f'{phase}-{ck}-k{k}-{setting}';db.execute('INSERT OR IGNORE INTO groups VALUES (?,?,?,?,?,?,?)',(gid,'k',phase,ck,k,setting,n))
 for t in M['tasks']:
  for i in range(n):db.execute('INSERT OR IGNORE INTO jobs(id,kind,gid,setting,task,seed,ckpt,k) VALUES (?,?,?,?,?,?,?,?)',(f'{gid}/{t}/{i:03d}','k',gid,setting,t,i,ck,k))
def casepath(s,t,seed):return P/'cases/k'/s/t/f'{seed:03d}.json'
def target():return {'clean':100,'randomized':100} if meta('phase') in ['fine','complete'] else {'clean':50}
def accepted(s,t):
 return [j['seed'] for j in db.execute("SELECT seed,result FROM jobs WHERE kind='case' AND setting=? AND task=? AND state='done' ORDER BY seed",(s,t)) if json.loads(j['result']).get('status')=='valid' and not db.execute('SELECT 1 FROM rejected WHERE setting=? AND task=? AND seed=?',(s,t,j['seed'])).fetchone()]
def map_for(s,t):return meta('seed_map',{}).get(s,{}).get(t,[])
def actual(j):return map_for(j['setting'],j['task'])[j['seed']]
def canonical(j):return casepath(j['setting'],j['task'],actual(j))
def schedule_screen():
 if meta('paused_k'):return
 for s,n in target().items():
  for t in M['tasks']:
   valid=accepted(s,t)
   if len(valid)>=n:continue
   if db.execute("SELECT 1 FROM jobs WHERE kind='case' AND setting=? AND task=? AND state IN ('pending','running')",(s,t)).fetchone():continue
   row=db.execute("SELECT max(seed) FROM jobs WHERE kind='case' AND setting=? AND task=?",(s,t)).fetchone();seed=(row[0]+1) if row[0] is not None else 0
   db.execute('INSERT INTO jobs(id,kind,gid,setting,task,seed,ckpt,k) VALUES (?,?,?,?,?,?,?,?)',(f'screen/{s}/{t}/{seed:03d}','case','screen',s,t,seed,'',0))
def mapping_ready():return all(len(map_for(s,t))>=n for s,n in target().items() for t in M['tasks']) and not meta('repair',[])
def freeze_if_ready():
 if meta('repair',[]):return
 if not all(len(accepted(s,t))>=n for s,n in target().items() for t in M['tasks']):return
 old=meta('seed_map',{});new=json.loads(json.dumps(old))
 for s,n in target().items():
  new.setdefault(s,{})
  for t in M['tasks']:
   valid=accepted(s,t);prev=old.get(s,{}).get(t,[]);used={v for v in prev if v in valid};extra=iter(v for v in valid if v not in used)
   values=[v if v in valid else next(extra) for v in prev]
   while len(values)<n:values.append(next(extra))
   new[s][t]=values
 if mapping_ready() and new==old:return
 revision=meta('map_revision',0)+1;r=dict(revision=revision,phase=meta('phase'),created=time.time(),selection='ascending candidate seeds; official setup, expert success, reset and scene snapshot validated; original valid slot order preserved',seeds=new,targets=target())
 f=P/'seed_manifests'/f'valid_seeds-r{revision:03d}.json';immutable(f,r)
 digest=hashlib.sha256(f.read_bytes()).hexdigest();setmeta('seed_map',new);setmeta('map_revision',revision);setmeta('map_sha256',digest);setmeta('needs_remap',False)
 # Fixed coarse manifest is never overwritten. Later fine/repair revisions have separate immutable files.
 if not (P/'valid_seeds.json').exists():immutable(P/'valid_seeds.json',r)
 atomic(P/'reports/active_seed_manifest.json',dict(path=str(f),sha256=digest,revision=revision));event('SEEDS_FROZEN',dict(path=str(f),sha256=digest));db.commit()
def archive(j,r,reason):
 r=dict(r,excluded=True,exclusion_reason=reason);key=j['id']+'/'+uuid.uuid4().hex;db.execute('INSERT INTO history VALUES (?,?,?)',(key,j['gid'],json.dumps(r)))
 immutable(P/'audit'/f'{uuid.uuid4().hex}.json',dict(job=j['id'],record=r))
def repair_after_drain():
 repairs=meta('repair',[])
 if not repairs or db.execute("SELECT 1 FROM jobs WHERE kind='k' AND state='running'").fetchone():return
 for x in repairs:
  s,t,raw=x['setting'],x['task'],x['seed'];vals=map_for(s,t)
  if raw not in vals:continue
  idx=vals.index(raw)
  for j in db.execute("SELECT * FROM jobs WHERE kind='k' AND setting=? AND task=? AND seed=?",(s,t,idx)).fetchall():
   if j['result']:archive(j,json.loads(j['result']),'paired seed invalidated after pre-inference environment error; original record retained')
   db.execute("UPDATE jobs SET state='pending',result=NULL,lease=NULL,worker=NULL,expires=NULL,started=NULL WHERE id=?",(j['id'],))
 setmeta('repair',[]);setmeta('needs_remap',True);event('REPAIR_DRAINED',repairs)
def valid_result(j,r):
 r=dict(r);r.setdefault('episode_index',j['seed']);r.setdefault('group',j['gid']);r.setdefault('phase',j['gid'].split('-')[0]);r.setdefault('worker',j['worker']);r.setdefault('status','runtime_error' if r.get('error') else 'valid');return r
def store_result(j,r):
 r=valid_result(j,r);immutable(P/'results'/j['gid']/j['task']/f"{j['seed']:03d}-{j['lease'] or uuid.uuid4().hex}.json",r)
 db.execute("UPDATE jobs SET state='done',result=?,expires=NULL WHERE id=?",(json.dumps(r),j['id']))
 if r['status']=='invalid_env':
  raw=r['seed'];db.execute('INSERT OR IGNORE INTO rejected VALUES (?,?,?,?)',(j['setting'],j['task'],raw,r.get('error','invalid environment')))
  repairs=meta('repair',[]);x=dict(setting=j['setting'],task=j['task'],seed=raw)
  if x not in repairs:repairs.append(x)
  setmeta('repair',repairs);event('ENV_REPAIR_REQUEST',x)
 # Runtime errors only; evaluate rate on every finish, including crossing the warmup threshold.
 rows=[json.loads(x[0]) for x in db.execute("SELECT result FROM jobs WHERE gid=? AND state='done'",(j['gid'],))];rs=[x for x in rows if x['status'] in ['valid','runtime_error']];errors=sum(x['status']=='runtime_error' for x in rs)
 if len(rs)>=200 and errors/len(rs)>.02 and not meta('paused_k'):
  reason=dict(group=j['gid'],runtime_errors=errors,evaluated=len(rs),rate=errors/len(rs),trigger_job=j['id']);setmeta('paused_k',reason);event('PAUSED',reason);atomic(P/'reports/PAUSED-k.json',reason)
def finish_case(j,r):
 r=dict(r);r['status']='valid' if not r.get('error') and r.get('expert_success',False) else 'invalid_env'
 if r['status']=='invalid_env':r.setdefault('error','Official expert validation did not succeed')
 if r['status']=='invalid_env':
  for g in db.execute('SELECT * FROM groups WHERE setting=?',(j['setting'],)).fetchall():
   key='environment/'+j['id']+'/'+g['id']
   old=db.execute("SELECT 1 FROM history WHERE gid=? AND json_extract(result,'$.task')=? AND json_extract(result,'$.seed')=? AND json_extract(result,'$.status')='invalid_env'",(g['id'],j['task'],j['seed'])).fetchone()
   if not old:
    h=dict(ckpt=g['ckpt'],k=g['k'],setting=j['setting'],task=j['task'],seed=j['seed'],success=None,episode_index=None,episode_steps=0,num_inference_calls=0,wall_time_s=r.get('seconds',0),status='invalid_env',error=r['error'],group=g['id'],phase=g['phase'],excluded=True,exclusion_reason='prescreen environment or official expert validation failed',job_dir=r.get('job_dir'))
    db.execute('INSERT OR IGNORE INTO history VALUES (?,?,?)',(key,g['id'],json.dumps(h)))
 immutable(casepath(j['setting'],j['task'],j['seed']),r);db.execute("UPDATE jobs SET state='done',result=?,expires=NULL WHERE id=?",(json.dumps(r),j['id']));event('SCREEN',dict(task=j['task'],seed=j['seed'],status=r['status']))
def expire():
 for j in db.execute("SELECT * FROM jobs WHERE state='running' AND expires<?",(time.time(),)).fetchall():
  if j['kind']=='case':finish_case(j,dict(setting=j['setting'],task=j['task'],seed=j['seed'],error='screen lease expired',status='invalid_env'))
  else:
   # Durable pre-inference marker distinguishes crashes/timeouts before/after first policy request.
   proof=meta('job_proof:'+j['lease'],{});marker=Path(proof.get('job_dir','/nonexistent'))/'inference_started.json'
   started=marker.exists();r=dict(ckpt=j['ckpt'],k=j['k'],setting=j['setting'],task=j['task'],seed=actual(j),episode_index=j['seed'],success=0,episode_steps=0,num_inference_calls=0,wall_time_s=time.time()-(j['started'] or time.time()),error='worker lease expired; original attempt preserved',status='runtime_error' if started else 'invalid_env',inference_started=started)
   store_result(j,r)
 db.commit()
def phase_complete(phases):
 gs=db.execute('SELECT id FROM groups WHERE phase IN ('+','.join('?' for _ in phases)+')',phases).fetchall()
 return bool(gs) and all(not db.execute("SELECT 1 FROM jobs WHERE gid=? AND state!='done'",(g[0],)).fetchone() for g in gs)
def advance():
 repair_after_drain();schedule_screen();freeze_if_ready()
 if meta('paused_k') or not mapping_ready() or meta('needs_remap',False):return
 ph=meta('phase')
 if ph in ['coarse','boundary'] and phase_complete(['coarse'] if ph=='coarse' else ['coarse','boundary']):
  scores={}
  for g in db.execute("SELECT * FROM groups WHERE phase IN ('coarse','boundary')"):
   rs=[json.loads(r[0]) for r in db.execute('SELECT result FROM jobs WHERE gid=?',(g['id'],))];rs=[r for r in rs if r['status']=='valid'];scores[(g['ckpt'],g['k'])]=sum(r['success'] for r in rs)/len(rs) if rs else 0
  ks=sorted(set(k for ck,k in scores));av={k:sum(scores[(ck,k)] for ck in ['7k','8k','9k'])/3 for k in ks};order=sorted(ks,key=lambda k:(-av[k],-k))
  if ph=='coarse' and order[0]==5:
   for ck in ['7k','8k','9k']:
    for k in [2,3]:group('boundary',ck,k,'clean',50)
   setmeta('phase','boundary');event('BOUNDARY_ADDED',dict(k=[2,3]))
  else:
   selected={(ck,k) for ck in ['7k','8k','9k'] for k in set(order[:2]+[50])};single=sorted(scores,key=lambda x:(-scores[x],-x[1],x[0]))[0];selected.add(single)
   selection=dict(top_two_k=order[:2],mean_success=av,single_best=list(single),groups=[list(x) for x in sorted(selected)],denominator='status=valid only')
   for ck,k in selected:
    for s in ['clean','randomized']:group('fine',ck,k,s,100)
   setmeta('selection',selection);setmeta('phase','fine');atomic(P/'reports/selection.json',selection);event('FINE_SCREEN_STARTED',selection)
 elif ph=='fine' and phase_complete(['fine']):setmeta('phase','complete');event('COMPLETE',{})
 db.commit()
def status():
 groups=[]
 for g in db.execute('SELECT * FROM groups ORDER BY phase,ckpt,k,setting'):
  rs=[json.loads(x[0]) for x in db.execute("SELECT result FROM jobs WHERE gid=? AND state='done'",(g['id'],))];valid=[x for x in rs if x['status']=='valid'];runtime=sum(x['status']=='runtime_error' for x in rs);groups.append(dict(g,planned=len(M['tasks'])*g['n'],completed=len(valid)+runtime,valid=len(valid),runtime_error=runtime,successes=sum(x['success'] for x in valid),success_rate=sum(x['success'] for x in valid)/len(valid) if valid else None))
 screen=[]
 for s,n in target().items():
  for t in M['tasks']:
   rs=[json.loads(x[0]) for x in db.execute("SELECT result FROM jobs WHERE kind='case' AND setting=? AND task=? AND state='done'",(s,t))];bad=sum(r['status']=='invalid_env' for r in rs);screen.append(dict(setting=s,task=t,target=n,valid=len(accepted(s,t)),invalid_env=bad,checked=len(rs),invalid_rate=bad/len(rs) if rs else 0,flag_over_10pct=bool(rs) and bad/len(rs)>.1))
 return dict(time=time.time(),phase=meta('phase'),screening=not mapping_ready() or meta('needs_remap',False),seed_manifest_revision=meta('map_revision'),seed_manifest_sha256=meta('map_sha256'),paused={'k':meta('paused_k')},groups=groups,screening_tasks=screen,states=[dict(r) for r in db.execute('SELECT kind,state,count(*) AS n FROM jobs GROUP BY kind,state')],running=db.execute("SELECT count(*) FROM jobs WHERE state='running'").fetchone()[0],selection=meta('selection'),attention=dict(k_precision='bf16',k_vision='flash_attention_2',k_text_action='original custom eager',fp32_precision='fp32',fp32_vision='eager',all_21_groups_identical=True))
def handle(op,d):
 expire();advance()
 if op=='status':return status()
 if op=='heartbeat':
  q=db.execute("UPDATE jobs SET expires=? WHERE lease=? AND state='running'",(time.time()+300,d['lease']))
  if d.get('job_dir'):setmeta('job_proof:'+d['lease'],dict(job_dir=d['job_dir']))
  db.commit();return dict(ok=q.rowcount==1)
 if op=='claim':
  kind=d['kind'];assert kind in ['case','k']
  if meta('paused_k'):return dict(kind='paused',reason=meta('paused_k'))
  if kind=='k':
   assert d['gpu_name']==M['k_gpu'] and d['precision']=='bf16'
   if not mapping_ready() or meta('needs_remap',False):return dict(kind='wait',reason='all-task prescreen and frozen shared manifest required')
   q=db.execute("SELECT * FROM jobs WHERE kind='k' AND ckpt=? AND state='pending' ORDER BY seed,task,k,setting LIMIT 1",(d['ckpt'],)).fetchone()
  else:q=db.execute("SELECT * FROM jobs WHERE kind='case' AND state='pending' ORDER BY seed,task,setting LIMIT 1").fetchone()
  if q is None:
   left=db.execute("SELECT count(*) FROM jobs WHERE kind=? AND state!='done'"+(" AND ckpt=?" if kind=='k' else ''),(kind,d['ckpt']) if kind=='k' else (kind,)).fetchone()[0]
   return dict(kind='done' if meta('phase')=='complete' and left==0 else 'wait')
  lease=uuid.uuid4().hex;now=time.time();db.execute("UPDATE jobs SET state='running',lease=?,worker=?,started=?,expires=? WHERE id=?",(lease,d['worker'],now,now+300,q['id']));db.commit();j=dict(q);j.update(lease=lease,worker=d['worker'])
  if kind=='k':j.update(episode_index=q['seed'],seed=actual(q),case_path=str(canonical(q)),seed_manifest_sha256=meta('map_sha256'),seed_manifest_revision=meta('map_revision'))
  else:j['case_path']=None
  return dict(kind='job',job=j)
 if op=='finish':
  j=db.execute('SELECT * FROM jobs WHERE lease=?',(d['lease'],)).fetchone();assert j and j['worker']==d['worker']
  if j['state']=='done':return dict(ok=True,duplicate=True)
  assert j['state']=='running';r=d['result']
  if j['kind']=='case':
   assert all(r[k]==j[k] for k in ['setting','task','seed']);finish_case(j,r)
  else:
   assert all(r[k]==j[k] for k in ['ckpt','k','setting','task']) and r['episode_index']==j['seed'] and r['seed']==actual(j)
   if r['status']=='valid':assert not r.get('error') and r['case_sha256']==hashlib.sha256(canonical(j).read_bytes()).hexdigest() and r['H']==50 and r['flow_steps']==10 and r['paired_scene_verified'] and r['precision']=='bf16' and r['vision_attention']=='flash_attention_2'
   store_result(j,r)
  db.commit();advance();return dict(ok=True)
 raise ValueError(op)
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_POST(self):
  if self.client_address[0] not in C['allowed_ips']:self.send_error(403);return
  try:
   length=int(self.headers['Content-Length']);assert 0<length<2000000;d=json.loads(self.rfile.read(length))
   with lock:r=handle(self.path.strip('/'),d)
   b=json.dumps(r).encode();self.send_response(200);self.end_headers();self.wfile.write(b)
  except Exception as e:traceback.print_exc();self.send_error(400,str(e))
def reporter():
 while True:
  with lock:expire();advance();s=status();atomic(P/'reports/status.json',s)
  print('STATUS',time.strftime('%F %T'),s['phase'],'screening',s['screening'],s['states'],s['paused'],flush=True);time.sleep(30)
threading.Thread(target=reporter,daemon=True).start()
ThreadingHTTPServer(('10.30.40.84',18985),Handler).serve_forever()
