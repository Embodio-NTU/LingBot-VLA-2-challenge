"""Bounded alternative recipe: known camera FOV for MoGe focal recovery.

No target recipe is silently changed and no cache is marked accepted.
MDM's intrinsics argument only constructs output points after depth prediction.
"""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--gpu',required=True);p.add_argument('--lock-root',required=True)
p.add_argument('--moge',required=True);p.add_argument('--mdm',required=True);p.add_argument('--out',required=True);a=p.parse_args()
root=Path(a.root);out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
lock=open(Path(a.lock_root)/(a.gpu+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
if a.gpu in apps:raise RuntimeError('GPU occupied')
os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
import torch,numpy as np,h5py
from s1_logic import sha256
from estimated_depth import normalize_intrinsics
from s1_calibration import fit_table
from prismwam.datasets.xpolicylab_images import decode_rgb_frame
vision=root/'reference/formal-10500-utils/training-source/lingbotvla/models/vla/vision_models'
sys.path[:0]=[str(vision/'MoGe'),str(vision/'lingbot-depth')]
from moge.model.v2 import MoGeModel
from mdm.model.v2 import MDMModel
torch.set_num_threads(4)
moge=MoGeModel.from_pretrained(a.moge).cuda().eval().requires_grad_(False)
mdm=MDMModel.from_pretrained(a.mdm).cuda().eval().requires_grad_(False)
records=json.loads((root/'results/s1_depth_default3600_v1/receipt.json').read_text())['records']
report={'status':'DIAGNOSTIC_CANDIDATE_ONLY','candidate':'known horizontal FOV passed to MoGe; original true K passed to MDM output point construction',
        'MDM_K_effect':'post-prediction point conversion only; not a model input',
        'num_tokens':3600,'batch_size':1,'moge_sha256':sha256(a.moge),'mdm_sha256':sha256(a.mdm),'views':[]}
with torch.inference_mode():
 for file,cam,frame in records:
  task=Path(file).parents[2].name
  with h5py.File(file,'r') as h:
   g=h['observation/'+cam];rgb=decode_rgb_frame(g['rgb'][frame],str(root/'reference/robotwin'))
   k=torch.from_numpy(g['intrinsic_cv'][frame:frame+1]);e=g['extrinsic_cv'][frame];gl=g['cam2world_gl'][frame]
  height,width=rgb.shape[:2]
  if not np.allclose(k[0,[0,1],[2,2]].numpy(),[width/2,height/2],atol=1e-4):raise ValueError('Off-center principal point: simple FOV constraint invalid')
  image=torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/255.;kn=normalize_intrinsics(k,height,width).cuda()
  fov=2*torch.atan(torch.tensor(width)/(2*k[:,0,0]))*180/torch.pi
  baseline=moge.infer(image,num_tokens=3600,apply_mask=False)
  constrained=moge.infer(image,num_tokens=3600,apply_mask=False,fov_x=fov.cuda())
  targets=[];fits=[]
  for first in (baseline,constrained):
   depth=mdm.infer(image,depth_in=first['depth'],intrinsics=kn,num_tokens=3600,apply_mask=False,enable_depth_mask=False)['depth'][0].cpu().numpy()
   _,fit=fit_table(depth,k[0].numpy(),e,gl,task,frame);targets.append(depth);fits.append(fit)
  row={'task':task,'camera':cam,'frame':frame,'actual_fov_x_deg':float(fov[0]),
       'actual_fx_normalized':float(kn[0,0,0]),'estimated_fx_normalized':float(baseline['intrinsics'][0,0,0]),
       'constrained_fx_normalized':float(constrained['intrinsics'][0,0,0]),
       'output_delta_p99_m':float(np.quantile(np.abs(targets[1]-targets[0]),.99)),
       'baseline_fit':fits[0],'known_fov_fit':fits[1]}
  report['views'].append(row)
  (out/'receipt.json').write_text(json.dumps(report,indent=2))
report['summary']={'views':len(report['views']),'baseline_accepted':sum(x['baseline_fit']['accepted'] for x in report['views']),
                   'known_fov_accepted':sum(x['known_fov_fit']['accepted'] for x in report['views']),
                   'median_estimated_fx_relative_error':float(np.median([abs(x['estimated_fx_normalized']/x['actual_fx_normalized']-1) for x in report['views']])),
                   'cache_accepted':False}
(out/'receipt.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['summary']),flush=True)
