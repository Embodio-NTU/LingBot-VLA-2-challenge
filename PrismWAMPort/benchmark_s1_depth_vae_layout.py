"""Isolated real-window frozen depth-VAE layout gate; no production changes."""
import argparse,csv,fcntl,json,os,subprocess,time,types,statistics
from pathlib import Path
p=argparse.ArgumentParser()
for k in ('root','manifest','out','gpu','lock-root'):p.add_argument('--'+k,required=True)
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
lock=open(Path(a.lock_root)/(a.gpu+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
try:
 rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
 assert a.gpu not in apps and any(u.strip()==a.gpu and int(m)<=8 and int(v)==0 for u,m,v in rows)
 os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu,CUBLAS_WORKSPACE_CONFIG=':4096:8')
 import torch
 from s1_data import CleanWindows
 from s1_logic import generator,sha256
 from prismwam.models.wan22.helpers.loader import _load_wan_video_vae
 torch.set_num_threads(4);torch.manual_seed(20261022);torch.use_deterministic_algorithms(True)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 root=Path(a.root)
 ds=CleanWindows(a.manifest,'train',str(root/'reference/robotwin'))
 # Existing paired manifest has four anchors per episode, including the terminal.
 samples=[ds.get(i,generator(20261022,'vae_layout',i),False,True) for i in (0,3)]
 vae=_load_wan_video_vae(root/'weights/THUSI-Lab/PrismWAM-Star/robotwin/depth_vae.pt',torch_dtype=torch.bfloat16,device='cuda',vae_variant='depth',depth_vae_require_latent_stats=True).eval().requires_grad_(False)
 report={'pid':os.getpid(),'gpu':a.gpu,'status':'RUNNING','manifest_sha256':sha256(a.manifest),'source_sha256':sha256(__file__),'torch':torch.__version__,'cudnn':torch.backends.cudnn.version(),'rows':[],'backend_signatures':[]}
 (out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),gpu=a.gpu,lock_held=True,started_unix=time.time()),indent=2))
 mode='reference';seen=set();originals=[]
 for name,m in vae.named_modules():
  if isinstance(m,torch.nn.Conv3d):
   originals.append((m,m._conv_forward));original=m._conv_forward
   cl_weight=m.weight.contiguous(memory_format=torch.channels_last_3d)
   def conv(self,x,w,b,_name=name,_original=original,_cl=cl_weight):
    if mode=='channels_last_3d':x=x.contiguous(memory_format=torch.channels_last_3d);w=_cl
    sig=(mode,_name,tuple(x.shape))
    if sig not in seen:
     seen.add(sig)
     backend=str(torch._C._select_conv_backend(x,w,b,self.stride,self.padding,self.dilation,False,(0,0,0),self.groups))
     report['backend_signatures'].append(dict(mode=mode,name=_name,shape=list(x.shape),kernel=list(w.shape),backend=backend,input_cl3d=x.is_contiguous(memory_format=torch.channels_last_3d),weight_cl3d=w.is_contiguous(memory_format=torch.channels_last_3d)))
    return _original(x,w,b)
   m._conv_forward=types.MethodType(conv,m)
 refs={}
 def save():(out/'receipt.json').write_text(json.dumps(report,indent=2))
 with torch.no_grad():
  for mode in ('reference','channels_last_3d'):
   for i,sample in enumerate(samples):
    for kind in ('condition','target'):
     x=(sample['condition'][:,None] if kind=='condition' else sample['depth'])[None].cuda().bfloat16()
     for _ in range(2):z=vae.encode(x,device='cuda')
     torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
     for _ in range(3):
      t=time.perf_counter();z=vae.encode(x,device='cuda');torch.cuda.synchronize();times.append(time.perf_counter()-t)
     key=(i,kind)
     row=dict(mode=mode,identity=sample['identity'],kind=kind,terminal=bool(sample['action_valid'].sum()==0),input_shape=list(x.shape),latent_shape=list(z.shape),median_s=statistics.median(times),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
     if mode=='reference':refs[key]=z.clone()
     else:
      ref=refs[key];diff=z.float()-ref.float()
      row.update(exact=torch.equal(ref,z),max_abs=float(diff.abs().max()),rms_relative=float(diff.square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-12)),finite=bool(torch.isfinite(z).all()))
     report['rows'].append(row);save();print(json.dumps(row),flush=True)
     del x,z
 report['status']='PASS_EXACT_LATENTS' if all(r.get('exact',True) for r in report['rows']) else 'REJECT_NUMERICAL_CHANGE'
 report['full_S1_started']=False;save()
finally:
 fcntl.flock(lock,fcntl.LOCK_UN);lock.close();(out/'release.json').write_text(json.dumps(dict(pid=os.getpid(),lock_released=True,ended_unix=time.time()),indent=2))
