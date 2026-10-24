"""Bounded loopback SIM policy server, with explicit episode resets and receipts."""
import argparse,json,os,socket,sys,time,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--expected-step',type=int,required=True);p.add_argument('--expected-run-id');p.add_argument('--snapshot',type=Path);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--port',type=int,default=18715);p.add_argument('--max-chunks',type=int,default=40);p.add_argument('--max-episodes',type=int,default=1);a=p.parse_args()
r=a.root.resolve();sys.path[:0]=[str(Path(__file__).resolve().parent),str(r),str(r/'runtime-extra'),str(r/'PrismWAMPort'),str(r/'PrismWAM/src')]
os.environ['PRISMWAM_WEIGHTS_ROOT']=str(r/'weights');os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
from eval_rpc import receive,send
from s1_eval_policy import S1EvalPolicy
import numpy as np,torch
out=a.out.resolve();out.mkdir(exist_ok=False,parents=True)
report={'status':'LOADING','scope':'S1 C2R evaluation','chunks':[],'episodes':[]}
def save(): (out/'policy_receipt.json').write_text(json.dumps(report,indent=2))
save()
try:
 torch.cuda.reset_peak_memory_stats()
 snapshot=a.snapshot or r/'snapshot500'
 from verify_snapshot import verify_snapshot,digest
 _,preflight=verify_snapshot(snapshot,r/'PrismWAMPort')
 if preflight['step']!=a.expected_step:raise ValueError('Wrong checkpoint step')
 if a.expected_run_id and preflight['run_id']!=a.expected_run_id:raise ValueError('Wrong training run')
 if a.expected_run_id=='e75461d2d31c40319099263b3a7d6586':
  base=json.loads((snapshot/'base.json').read_text());pin=base['provenance']['run_policy']
  if digest(snapshot/'calibration_receipt.json')!=pin['calibration_receipt_sha256']:raise ValueError('Calibration provenance mismatch')
  if digest(r/'prefix10500/manifest.json')!=base['provenance']['prefix_manifest']['sha256']:raise ValueError('Wrong frozen LingBot prefix')
  assets=json.loads((Path(__file__).resolve().parent.parent/'frozen_assets.json').read_text())
  for asset in assets:
   if asset['repo'] not in ('THUSI-Lab/PrismWAM-Star','Wan-AI/Wan2.2-TI2V-5B','Wan-AI/Wan2.1-I2V-14B-480P'):continue
   for item in asset['files']:
    if digest(r/'weights'/asset['repo']/item['file'])!=item['sha256']:raise ValueError('Frozen asset mismatch: '+item['file'])
 start=time.perf_counter();policy=S1EvalPolicy(r,snapshot);report['load_s']=time.perf_counter()-start;report['load']=policy.receipt
 report['load_peak_allocated_bytes']=torch.cuda.max_memory_allocated();report['load_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
 report['status']='READY';save()
 with socket.socket() as server:
  server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);server.bind(('127.0.0.1',a.port));server.listen(1);server.settimeout(600)
  print('POLICY_READY',flush=True)
  for episode_index in range(a.max_episodes):
   conn,_=server.accept();episode={'index':episode_index,'status':'CONNECTED','chunks':0};report['episodes'].append(episode)
   with conn:
    conn.settimeout(600);reset_done=False
    try:
     while True:
      data=receive(conn);op=str(data.pop('op'))
      if op=='reset':
       if reset_done:raise ValueError('Duplicate episode reset')
       policy.reset();reset_done=True;episode['status']='RESET';save();send(conn,status=np.array('ok'))
      elif op=='observe':
       if not reset_done:raise ValueError('Episode reset required')
       if set(data)!={'rgb','intrinsics','state','instruction','step','depth_m'}:raise ValueError('Unexpected policy observation fields')
       policy.observe(data['rgb'],data['intrinsics'],data['state'],str(data['instruction']),int(data['step']),data['depth_m']);send(conn,status=np.array('ok'))
      elif op=='predict':
       if not reset_done:raise ValueError('Episode reset required')
       if len(report['chunks'])>=a.max_chunks:raise ValueError('Bounded chunk limit reached')
       actions,metric=policy.predict(seed=int(data.get('seed',0)));i=len(report['chunks']);np.save(out/f'actions_{i:04}.npy',actions)
       metric['episode_index']=episode_index;report['chunks'].append(metric);episode['chunks']+=1;save();send(conn,status=np.array('ok'),actions=actions,metric=np.array(json.dumps(metric)))
      elif op=='finish':
       episode['status']='COMPLETE';save();send(conn,status=np.array('ok'));break
      else:raise ValueError('Unknown RPC operation')
    except EOFError:
     episode['status']='CLIENT_DISCONNECTED';save()
    finally:policy.reset()
 report['status']='BOUNDED_INFERENCE_COMPLETE';save()
except BaseException as e:
 report['status']='FAILED';report['error']=repr(e);report['traceback']=traceback.format_exc();save()
 try:send(conn,status=np.array('error'),error=np.array(repr(e)))
 except Exception:pass
 raise
