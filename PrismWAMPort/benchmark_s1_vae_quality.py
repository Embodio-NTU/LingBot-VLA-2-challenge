"""Optional VAE layout assessment: held-out losses/gradients and bounded timing."""
import argparse,csv,fcntl,json,os,subprocess,time,types,statistics
from pathlib import Path
p=argparse.ArgumentParser()
for k in ('root','manifest','prefix-export','out','gpu','lock-root'):p.add_argument('--'+k,required=True)
a=p.parse_args();root=Path(a.root);out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
lock=open(Path(a.lock_root)/(a.gpu+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
try:
 rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
 assert a.gpu not in apps and any(u.strip()==a.gpu and int(m)<=8 and int(v)==0 for u,m,v in rows)
 (out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),gpu=a.gpu,lock_held=True,started_unix=time.time()),indent=2))
 os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu,CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',PRISMWAM_WEIGHTS_ROOT=str(root/'weights'))
 import torch,h5py
 from dataclasses import replace
 from s1_logic import S1Config,generator,capture_rng,restore_rng,SampleStream,sha256
 from s1_data import CleanWindows
 from s1_runtime import S1Runtime
 from s1_microbatch import iter_microbatches,encode_microbatch
 from s1_optim import MasterOptimizer,checked_trainables
 from s1_train import digest
 torch.set_num_threads(4);torch.manual_seed(20261022);torch.use_deterministic_algorithms(True)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 full=json.loads(Path(a.manifest).read_text());records=[];tasks=set()
 for item in full['episodes']:
  if item['split']=='val' and item['task'] not in tasks:
   row=dict(item);tasks.add(row['task'])
   with h5py.File(row['path'],'r') as h:n=len(h['joint_action/vector'])
   row['anchors']=[0,n//3,2*n//3,n-1];records.append(row)
  if len(records)==8:break
 manifest=out/'heldout_manifest.json';manifest.write_text(json.dumps(dict(full,episodes=records),indent=2))
 dataset=CleanWindows(manifest,'val',str(root/'reference/robotwin'));assert len(dataset)==32
 runtime=S1Runtime(root,a.prefix_export,'cuda:0');named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
 with torch.no_grad():
  for layer in runtime.adapter.layers:layer.theta.fill_(.01)
 initial={n:p.detach().cpu().clone() for n,p in named.items()};rng=capture_rng()
 frozen={id(p):(p,p._version) for m in (runtime.model,runtime.prefix) for p in m.parameters() if not p.requires_grad}
 report={'status':'RUNNING','pid':os.getpid(),'gpu':a.gpu,'quality':[],'timing':[],'candidate_optional':True,'full_S1_started':False,'source_sha256':sha256(__file__),'manifest_sha256':sha256(manifest),'scope':'eight held-out tasks; quality on eight windows including terminal; timing32 distinct held-out windows; diagnostic weights discarded; no checkpoint','torch':torch.__version__,'cudnn':torch.backends.cudnn.version()}
 mode='reference';capture=False;latents={}
 # Bind after existing CausalConv3d padding; preserve all temporal caches and dtype.
 for name,m in runtime.model.vae.named_modules():
  if isinstance(m,torch.nn.Conv3d):
   original=m._conv_forward;cl=m.weight.contiguous(memory_format=torch.channels_last_3d)
   def conv(self,x,w,b,_original=original,_cl=cl):
    if mode=='candidate' and not x.requires_grad and not w.requires_grad and (b is None or not b.requires_grad):
     x=x.contiguous(memory_format=torch.channels_last_3d);w=_cl
    return _original(x,w,b)
   m._conv_forward=types.MethodType(conv,m)
 for method,key in [('_encode_video_latents','target'),('_encode_input_image_latents_tensor','condition')]:
  original=getattr(runtime.model,method)
  def wrapped(*args,_original=original,_key=key,**kw):
   value=_original(*args,**kw)
   if capture:latents.setdefault(_key,[]).append(value.detach().cpu())
   return value
  setattr(runtime.model,method,wrapped)
 def reset():
  with torch.no_grad():
   for n,p in named.items():p.copy_(initial[n]);p.grad=None
  restore_rng(rng)
 def save():(out/'receipt.json').write_text(json.dumps(report,indent=2))
 def stamp():torch.cuda.synchronize();return time.perf_counter()
 def metrics(ref,value):
  r=ref.double().reshape(-1);v=value.double().reshape(-1);d=v-r
  nr=torch.linalg.vector_norm(r);nv=torch.linalg.vector_norm(v)
  return dict(exact=torch.equal(ref,value),relative_l2=float(torch.linalg.vector_norm(d)/nr.clamp_min(1e-12)),norm_ratio=float(nv/nr.clamp_min(1e-12)),cosine=float(torch.dot(r,v)/(nr*nv).clamp_min(1e-12)),max_abs=float(d.abs().max()),finite=bool(torch.isfinite(v).all()))
 indexes=[i*4+(3 if i%3==0 else 1) for i in range(8)]
 samples=[dataset.get(i,generator(20261022,'heldout',i),False,False) for i in indexes]
 decisions=[{k:torch.zeros(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')} for _ in samples]
 report['heldout_identities']=[s['identity'] for s in samples];report['terminal_windows']=sum(bool(s['action_valid'].sum()==0) for s in samples)
 ref=None
 for label,batch in [('reference_B8',8),('repeat_B8',8),('reference_B4',4),('candidate_B8',8)]:
  mode='candidate' if label.startswith('candidate') else 'reference';capture=True;latents={};reset()
  config=replace(S1Config(),microbatch=batch,accumulation=8//batch,cpu_prefetch=True);optim=MasterOptimizer(named,config)
  losses=[];trace=[]
  for begin in range(0,8,batch):
   gens=[generator(20261022,'quality_noise',i) for i in indexes[begin:begin+batch]]
   enc=encode_microbatch(runtime,samples[begin:begin+batch],gens,decisions[begin:begin+batch],config)
   loss,parts=runtime.loss(enc);optim.backward(loss)
   losses.append([float(x.detach()) for x in parts])
   for j in range(batch):trace.append(digest([enc[4][0][j],enc[4][1][j],enc[6][0][j],enc[6][1][j],enc[3][1][j]]))
   del enc,loss,parts
  grad=torch.cat([p.grad.detach().cpu().reshape(-1) for p in optim.master.values()]);latent={k:torch.cat(v) for k,v in latents.items()}
  loss_mean=[sum(x[k] for x in losses)/len(losses) for k in range(2)]
  row={'label':label,'loss_depth_action':loss_mean,'gradient_norm':float(grad.norm())}
  if ref is None:ref={'gradient':grad.clone(),'latent':latent,'loss':loss_mean,'trace':trace}
  else:
   row.update(gradient_vs_reference=metrics(ref['gradient'],grad),latents_vs_reference={k:metrics(ref['latent'][k],v) for k,v in latent.items()},loss_relative_difference=[(v-r)/max(abs(r),1e-12) for r,v in zip(ref['loss'],loss_mean)],action_targets_timesteps_masks_exact=trace==ref['trace'])
  report['quality'].append(row);save();print(json.dumps(row),flush=True);del optim,grad,latent
 capture=False;latents={};del ref
 # Same real I/O, prefetch, optimizer lifecycle and sampled ordinals in both modes.
 for mode in ('reference','candidate'):
  reset();config=replace(S1Config(),microbatch=8,accumulation=4,cpu_prefetch=True);optim=MasterOptimizer(named,config);stream=SampleStream(len(dataset),config.seed)
  for update in range(3):
   torch.cuda.reset_peak_memory_stats();start=stamp();losses=[]
   batches=iter_microbatches(dataset,stream,config,300,4)
   for _ in range(4):
    ss,gg,dd,positions=next(batches);enc=encode_microbatch(runtime,ss,gg,dd,config)
    loss,parts=runtime.loss(enc);optim.backward(loss);losses.append(float(loss.detach()))
    del ss,gg,dd,enc,loss,parts
   batches.close();stats=optim.step();end=stamp()
   row=dict(mode=mode,update=update,warmup=update==0,elapsed_s=end-start,loss=sum(losses)/4,optimizer=stats,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
   report['timing'].append(row);save();print(json.dumps(row),flush=True)
  del optim
 assert all(p.grad is None and p._version==v for p,v in frozen.values())
 report['means']={mode:statistics.mean(r['elapsed_s'] for r in report['timing'] if r['mode']==mode and not r['warmup']) for mode in ('reference','candidate')}
 report['throughput_ratio']=report['means']['reference']/report['means']['candidate'];report['frozen_unchanged']=True
 report['status']='COMPLETE_OPTIONAL_VAE_QUALITY_ASSESSMENT';save()
finally:
 fcntl.flock(lock,fcntl.LOCK_UN);lock.close();(out/'release.json').write_text(json.dumps(dict(pid=os.getpid(),lock_released=True,ended_unix=time.time()),indent=2))
