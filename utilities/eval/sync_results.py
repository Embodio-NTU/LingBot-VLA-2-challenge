"""One verified backup pass using caller-owned SSH and private rclone access.

No runtime allocation, credential provisioning, or lifecycle operations.
"""
import argparse,hashlib,json,shlex,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--ssh',type=Path,required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--remote',required=True,help='Existing private rclone destination, e.g. gdrive:team-eval');p.add_argument('--drive-root-folder-id',default=None);p.add_argument('--ssh-target',default='root@colab');a=p.parse_args()
b=a.run_dir.resolve();dest=b/'results_backups'/('shard'+str(a.shard));dest.mkdir(exist_ok=True,parents=True);receipt=dest/'backup_receipt.json';journal=json.loads(receipt.read_text()) if receipt.exists() else {'archives':{}}
remote_base=a.remote.rstrip('/');drive_flags=['--drive-root-folder-id',a.drive_root_folder_id] if a.drive_root_folder_id else []
code='''import pathlib,json,os,hashlib
r=pathlib.Path('/content/prism_eval_s15');d=r/'exports500gt';o=r/'backup_outbox500gt';o.mkdir(exist_ok=True);rows=[]
if d.exists():
 for p in d.glob('*.sha256.json'):
  x=json.loads(p.read_text());name=p.name.removesuffix('.sha256.json');src=d/(name+'.tar.gz');f=o/(name+'_'+x['sha256']+'.tar.gz')
  if not f.exists():
   try:os.link(src,f)
   except FileExistsError:pass
  if f.stat().st_size!=x['bytes'] or hashlib.sha256(f.read_bytes()).hexdigest()!=x['sha256']:
   f.unlink();continue
  rows.append(dict(x,task=name,path=str(f)))
s=r/'results/g4_step500_gt_c2r50x10_v1/summary.json';pipe=r/'pipeline500gt.json'
print(json.dumps({'archives':rows,'summary':json.loads(s.read_text()) if s.exists() else None,'pipeline':json.loads(pipe.read_text()) if pipe.exists() else None}))
'''
def ssh(cmd,**kwargs):return subprocess.run([str(a.ssh),a.ssh_target,cmd],check=True,timeout=180,**kwargs)
def digest(path,kind):
 h=hashlib.new(kind)
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
info=json.loads(ssh('python3 -c '+shlex.quote(code),stdout=subprocess.PIPE).stdout)
if info.get('summary'):
 assert info['summary']['shard_id']==a.shard, 'SSH target belongs to a different shard'
 assert info['summary']['depth_source']=='simulator_ground_truth', 'Wrong depth experiment'
 assert info['summary']['adapter_sha256']=='7304d9a5763502ced33698b2307cc5e18f4a48611d4fd4649a1e2d66d8a469a3', 'Wrong checkpoint'
for row in info['archives']:
 key=row['task']+'_'+row['sha256'];path=dest/(key+'.tar.gz')
 if key in journal['archives']:continue
 tmp=path.with_suffix('.pending')
 with tmp.open('wb') as f:ssh('cat '+shlex.quote(row['path']),stdout=f)
 if tmp.stat().st_size!=row['bytes'] or digest(tmp,'sha256')!=row['sha256']:
  tmp.unlink();raise RuntimeError('Export changed during receipt capture; retry backup pass')
 tmp.replace(path);md5=digest(path,'md5');remote=remote_base+'/'+row['task']+'/'+path.name
 subprocess.run(['rclone','copyto',str(path),remote,*drive_flags,'--checksum'],check=True,timeout=180)
 listing=json.loads(subprocess.check_output(['rclone','lsjson',remote.rsplit('/',1)[0],*drive_flags,'--hash','--files-only','--max-depth','1'],timeout=120))
 matches=[x for x in listing if x['Name']==remote.rsplit('/',1)[1]];assert len(matches)==1;got=matches[0]
 assert got['Size']==row['bytes'] and got['Hashes']['MD5']==md5,'Drive server commit mismatch'
 journal['archives'][key]={'task':row['task'],'bytes':row['bytes'],'sha256':row['sha256'],'server_md5':md5,'drive_path':remote,'verified_unix':time.time()}
 receipt.write_text(json.dumps(journal,indent=2))
info['latest_archives_committed']=all(x['task']+'_'+x['sha256'] in journal['archives'] for x in info['archives'])
info['observed_unix']=time.time();tmp=dest/'live_status.tmp';tmp.write_text(json.dumps(info,indent=2));tmp.replace(dest/'live_status.json')
print(json.dumps({'completed_valid':(info['summary'] or {}).get('completed_valid',0),'pipeline':(info['pipeline'] or {}).get('status'),'archives_committed':len(journal['archives']),'latest_archives_committed':info['latest_archives_committed']}))
