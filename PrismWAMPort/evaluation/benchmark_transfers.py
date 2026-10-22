"""Bounded same-file network/storage test, only after authorized rollouts finish."""
import os,time,json,hashlib,subprocess,sys,datetime,concurrent.futures,importlib.metadata
from pathlib import Path
ROOT=Path('/content/prism_eval_s15'); OUT=ROOT/'results/transfer_benchmark'; SIZE=1316220456
SHA='d70c5191eab853d436763b35d40ff99d13534b4bcd43e4d02823656968159e5b'
REV='11c703bf6a5c1f45b3b69168482da11fdbba53d7'
DRIVE=Path('/content/drive/.shortcut-targets-by-id/1a92bpnXyIhqLaKCfRitzR51yFJoVQIUh/s1_elastic_train_20261023_v1_d8d441a417b242a4bb0680fcd5505d37/evaluation_step15/weights/robbyant/lingbot-vla-v2-6b/depth/model.pt')
def verify(p):
 t=time.perf_counter(); h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 assert Path(p).stat().st_size==SIZE and h.hexdigest()==SHA
 return time.perf_counter()-t
if len(sys.argv)>1:
 method=sys.argv[1]; t=time.perf_counter()
 if method=='hf':
  from huggingface_hub import hf_hub_download
  p=Path(hf_hub_download('robbyant/lingbot-vla-v2-6b','depth/model.pt',revision=REV,cache_dir=str(OUT/'fresh_hf_cache'),force_download=True,token=False))
  with p.open('rb') as f:os.fsync(f.fileno())
 else:
  assert DRIVE.stat().st_size==SIZE
  p=OUT/'fresh_drive_model.pt'; fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_RDWR,0o600);os.ftruncate(fd,SIZE)
  def copy_range(start):
   end=min(start+128*1024**2,SIZE)
   with DRIVE.open('rb') as f:
    f.seek(start)
    while start<end:
     b=f.read(min(8*1024**2,end-start));assert b
     n=os.pwrite(fd,b,start);assert n==len(b);start+=n
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(copy_range,range(0,SIZE,128*1024**2)))
  os.fsync(fd);os.close(fd)
 elapsed=time.perf_counter()-t; hash_s=verify(p)
 result={'method':method,'bytes':SIZE,'transfer_elapsed_s':elapsed,'transfer_MiB_s':SIZE/1024**2/elapsed,'sha256':SHA,'hash_verify_s':hash_s,'verified_total_s':elapsed+hash_s,'verified_MiB_s':SIZE/1024**2/(elapsed+hash_s),'destination':str(p)}
 (OUT/(method+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);raise SystemExit
for run in ('g4_step15_hanging_mug10_open_microwave10_v1','g4_step15_open_microwave_slot09_recovery_v1'):
 s=json.loads((ROOT/'results'/run/'summary.json').read_text());assert s['status']=='COMPLETE' and s.get('finished_utc'), 'Wait until all policy inference and cleanup finish'
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip();assert not processes, 'Do not overlap policy inference'
OUT.mkdir(exist_ok=False)
env=dict(os.environ);env.update(HF_HOME=str(OUT/'fresh_hf_home'),HF_HUB_CACHE=str(OUT/'fresh_hf_cache'),HF_XET_CACHE=str(OUT/'fresh_xet_cache'),HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_DOWNLOAD_TIMEOUT='60')
for key in ('HF_HUB_OFFLINE','HF_HUB_DISABLE_XET','HF_XET_HIGH_PERFORMANCE','HF_XET_NUM_CONCURRENT_RANGE_GETS','HF_HUB_ENABLE_HF_TRANSFER'):env.pop(key,None)
report={'status':'RUNNING','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'file':'depth/model.pt','repo':'robbyant/lingbot-vla-v2-6b','revision':REV,'bytes':SIZE,'sha256':SHA,'order':['hf','drive'],'versions':{p:importlib.metadata.version(p) for p in ('huggingface_hub','hf_xet')},'hf_method':'hf_hub_download, public token=False, force_download, fresh hub and Xet directories; installed hf_xet adaptive concurrency, high-performance mode unset','drive_method':'existing authenticated DriveFS mount, four workers, 128 MiB ranges, local pwrite and fsync','cache_limitations':'HF local destinations/cache fresh; remote CDN state uncontrolled. Drive source read during prior restore, DriveFS/kernel caches uncontrolled; fresh destination does not prove cold network. No global cache flushing. Single trial each; not a general speed guarantee.','gpu_compute_for_benchmark':False}
def save(): (OUT/'report.json').write_text(json.dumps(report,indent=2))
save()
for method in ('hf','drive'):
 try:subprocess.run([sys.executable,__file__,method],env=env,check=True,timeout=600)
 except Exception as e:report[method]={'error':str(e)}
 else:report[method]=json.loads((OUT/(method+'.json')).read_text())
 save()
report.update(status='COMPLETE',finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save();print(json.dumps(report,indent=2))
