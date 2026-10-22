"""One-GPU synthetic-shape candidate gate; never changes production models."""
import os,json,time,fcntl,subprocess,csv,statistics,sys,argparse
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--gpu',required=True);parser.add_argument('--lock-root',required=True);parser.add_argument('--out',required=True)
args=parser.parse_args();uuid=args.gpu
lock=open(Path(args.lock_root)/(uuid+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
assert uuid not in apps and len(set(apps.splitlines()))<8,'GPU occupied or eight GPUs already active'
rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
assert any(u.strip()==uuid and int(m)<=8 and int(v)==0 for u,m,v in rows)
os.environ['CUDA_VISIBLE_DEVICES']=uuid;os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
import torch.nn.functional as F
torch.set_num_threads(4);torch.manual_seed(20261022);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
report={'pid':os.getpid(),'gpu':uuid,'synthetic_shape_gate':True,'rows':[]}
def candidate(x,w,b):
 B,C,T,H,W=x.shape
 cols=x.reshape(B,C,T,H//2,2,W//2,2).permute(0,1,4,6,2,3,5).reshape(B,C*4,-1)
 return torch.baddbmm(b[None,:,None].expand(B,-1,cols.shape[-1]),w.flatten(1)[None].expand(B,-1,-1),cols).reshape(B,w.shape[0],T,H//2,W//2)
def measure(fn):
 for _ in range(2):fn()
 torch.cuda.synchronize();times=[]
 for _ in range(5):
  start=time.perf_counter();fn();torch.cuda.synchronize();times.append(time.perf_counter()-start)
 return statistics.median(times)
try:
 for B,T in [(1,2),(8,2),(8,3)]:
  x=torch.randn(B,36,T,48,40,device='cuda',dtype=torch.bfloat16)
  w=torch.randn(5120,36,1,2,2,device='cuda',dtype=torch.bfloat16)*.05
  b=torch.randn(5120,device='cuda',dtype=torch.bfloat16)*.05
  y=F.conv3d(x,w,b,stride=(1,2,2));z=candidate(x,w,b)
  row={'batch':B,'frames':T,'output_exact':torch.equal(y,z),'max_abs':float((y-z).abs().max()),'ref_s':measure(lambda:F.conv3d(x,w,b,stride=(1,2,2))),'candidate_s':measure(lambda:candidate(x,w,b))}
  # Frozen projection still test its input Jacobian on the real tensor dimensions.
  x.requires_grad_();g=torch.randn_like(y)
  dy=torch.autograd.grad(F.conv3d(x,w,b,stride=(1,2,2)),x,g)[0]
  dz=torch.autograd.grad(candidate(x,w,b),x,g)[0]
  row.update(input_grad_exact=torch.equal(dy,dz),input_grad_max_abs=float((dy-dz).abs().max()))
  report['rows'].append(row);print(json.dumps(row),flush=True)
  del x,w,b,y,z,g,dy,dz
 report['status']='PASS' if all(r['output_exact'] and r['input_grad_exact'] for r in report['rows']) else 'CANDIDATE_NOT_EXACT'
finally:
 report['lock_released']=True;Path(args.out).write_text(json.dumps(report,indent=2));fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
