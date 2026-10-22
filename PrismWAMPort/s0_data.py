"""One prescribed clean episode, RGB-only estimated depth and Star future decode.

Table-plane scale/offset calibration is deliberately marked unverified until an
exact episode table-plane reference is available. Never consumes rendered depth.
"""
import os,sys,json,time,hashlib,fcntl,subprocess
from pathlib import Path
root=Path(os.environ['SIM_ROOT']).resolve()
uuid=os.environ['SIM_DATA_GPU_UUID']
lock=open(Path(os.environ['SIM_LOCK_ROOT'])/(uuid+'.lock'),'a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
if uuid in apps: raise RuntimeError('Assigned GPU has an active process')
os.environ['CUDA_VISIBLE_DEVICES']=uuid
os.environ['PRISMWAM_WEIGHTS_ROOT']=str(root/'weights')
import numpy as np, torch,h5py
from PIL import Image
torch.set_num_threads(4)
from estimated_depth import estimate_depth,normalize_intrinsics
from prismwam.datasets.xpolicylab_images import decode_rgb_frame
from prismwam.models.prismwam_star.model import create_prismwam_star
from prismwam.deployment.policy import ActionStatistics,PROMPT_TEMPLATE
vision=root/'reference/formal-10500-utils/training-source/lingbotvla/models/vla/vision_models'
sys.path[:0]=[str(vision/'MoGe'),str(vision/'lingbot-depth')]
from moge.model.v2 import MoGeModel
from mdm.model.v2 import MDMModel
out=root/'results'/os.environ.get('SIM_DATA_RUN_ID','s0_data');out.mkdir(exist_ok=False)
report={'status':'RUNNING','gpu_uuid':uuid,'sample':'official click_bell clean episode0',
        'table_plane_calibration':'UNVERIFIED: exact episode theoretical table height not established',
        'training_depth_source':'MoGe2 -> LingBot-Depth; no GT depth read','frames':list(range(16,49,4)),
        'rgb_history_frames':[0,4,8,12,16],'action_frames':list(range(17,49)),
        'current_frame':16,'geometry_augmentations':False}
def save(): (out/'receipt.json').write_text(json.dumps(report,indent=2))
save()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
moge_path=Path(os.environ['MOGE_WEIGHTS']);mdm_path=Path(os.environ['LINGBOT_DEPTH_WEIGHTS'])
report['moge_sha256']=sha(moge_path);report['lingbot_depth_sha256']=sha(mdm_path)
moge=MoGeModel.from_pretrained(str(moge_path)).cuda().eval().requires_grad_(False)
mdm=MDMModel.from_pretrained(str(mdm_path)).cuda().eval().requires_grad_(False)
# Verify every checkpoint key, despite the upstream MDM helper's strict=False.
mdm_state=torch.load(mdm_path,map_location='cpu',weights_only=True)['model']
actual=mdm.state_dict()
missing=set(actual)-set(mdm_state);extra=set(mdm_state)-set(actual)
# The frozen LingBot MDM implementation constructs depth/mask heads only; the
# released checkpoint additionally carries an unused normal prediction head.
assert not missing
assert len(extra)==38 and all(k.startswith('normal_head.') for k in extra)
assert all(tuple(mdm_state[k].shape)==tuple(v.shape) for k,v in actual.items())
assert all(torch.equal(mdm_state[k],v.cpu()) for k,v in actual.items())
report['mdm_load']={'missing':sorted(missing),'explicit_unused_normal_head':sorted(extra),
                    'loaded_tensors':len(actual),'all_loaded_tensors_exact':True}
del actual
del mdm_state
cams=['head_camera','left_camera','right_camera']; histories=[];depths=[];calibration={}
start=time.perf_counter()
with h5py.File(root/'data/click_bell_one/episode0.hdf5','r') as h, h5py.File(out/'estimated_window.hdf5','w') as output:
    assert all(f'observation/{cam}/depth' not in h for cam in cams)
    proprio=torch.from_numpy(h['joint_action/vector'][16].astype(np.float32))
    output.create_dataset('source_frame_index',data=report['frames'])
    for cam in cams:
        group=h['observation/'+cam]
        images=np.stack([decode_rgb_frame(group['rgb'][i],str(root/'reference/robotwin')) for i in report['frames']])
        history=np.stack([decode_rgb_frame(group['rgb'][i],str(root/'reference/robotwin')) for i in report['rgb_history_frames']])
        pixel_k=group['intrinsic_cv'][report['frames']]
        extr=group['extrinsic_cv'][report['frames']]
        k=normalize_intrinsics(torch.from_numpy(pixel_k),images.shape[1],images.shape[2]).cuda()
        results=[]
        for i in range(len(images)):
            rgb=torch.from_numpy(images[i:i+1]).permute(0,3,1,2).cuda()
            d=estimate_depth(rgb,k[i:i+1],moge,mdm)['depth'].cpu()
            results.append(d)
        estimated=torch.cat(results,dim=0)
        assert estimated.shape==images.shape[:3]
        assert (estimated>0).all()
        output.create_dataset('observation/'+cam+'/depth',data=(estimated.numpy()*1000).astype(np.float16))
        output.create_dataset('observation/'+cam+'/intrinsic_cv',data=pixel_k)
        output.create_dataset('observation/'+cam+'/extrinsic_cv',data=extr)
        calibration[cam]={'image_shape':list(images.shape[1:]),'intrinsics_first':pixel_k[0].tolist(),
            'extrinsic_first':extr[0].tolist(),'extrinsics_change':float(np.abs(extr-extr[0]).max()),
            'depth_m_min':float(estimated.min()),'depth_m_max':float(estimated.max())}
        histories.append(torch.from_numpy(history).permute(0,3,1,2).float()/127.5-1)
        depths.append(estimated[:,None].clamp(0,1.5)/1.5*2-1)
        Image.fromarray(images[0]).save(out/(cam+'_rgb.png'))
        Image.fromarray((estimated[0].clamp(0,1.5)/1.5*255).byte().numpy()).save(out/(cam+'_estimated_depth.png'))
        print(cam,calibration[cam],flush=True)
torch.cuda.synchronize();report['estimation_27_views_s']=time.perf_counter()-start
report['calibration']=calibration;save()
del moge,mdm;torch.cuda.empty_cache()
def layout(videos):
    import torch.nn.functional as F
    a=F.interpolate(videos[0],size=(256,320),mode='bilinear',align_corners=False)
    b=F.interpolate(videos[1],size=(128,160),mode='bilinear',align_corners=False)
    c=F.interpolate(videos[2],size=(128,160),mode='bilinear',align_corners=False)
    return torch.cat((a,torch.cat((b,c),dim=-1)),dim=-2)
history=layout(histories).permute(1,0,2,3)[None]
depth_window=layout(depths).permute(1,0,2,3)[None]
release=root/'weights/THUSI-Lab/PrismWAM-Star/robotwin'
model=create_prismwam_star(checkpoint_path=str(release/'policy.pt'),rgb_vae_checkpoint_path=str(release/'rgb_vae.pth'),
    depth_vae_checkpoint_path=str(release/'depth_vae.pt'),device='cuda',model_dtype=torch.bfloat16)
model.eval().requires_grad_(False)
stats=ActionStatistics.load(release/'action_stats.pt',14)
proprio=stats.normalize_state(proprio)
instruction=json.loads((root/'data/click_bell_one/episode0.json').read_text())['seen'][0]
prompt=PROMPT_TEMPLATE.format(task=instruction)
captured={};original=model._predict_depth_action_noise
def capture(**kwargs):
    values=original(**kwargs)
    captured['depth']=kwargs['depth'].detach().clone()
    captured['pred']=values[0].detach().clone()
    return values
model._predict_depth_action_noise=capture
torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
result=model.infer_action(prompt=prompt,input_image=depth_window[:,:,0],rgb_input_image=history[:,:,-1],
    rgb_history_images=history,proprio=proprio,action_horizon=32,num_video_frames=9,seed=123,num_inference_steps=10)
torch.cuda.synchronize();report['cold_observation_inference_s']=time.perf_counter()-start
report['inference_peak_allocated']=torch.cuda.max_memory_allocated();report['inference_peak_reserved']=torch.cuda.max_memory_reserved()
_,deltas=model.infer_video_scheduler.build_inference_schedule(10,model.device,torch.float32)
final_latents=model.infer_video_scheduler.step(captured['pred'],deltas[-1],captured['depth'])
with torch.no_grad(): decoded=model.vae.decode(final_latents,device=model.device,tiled=False).float().cpu()
assert decoded.shape==(1,1,9,384,320) and torch.isfinite(decoded).all()
strip=torch.cat([decoded[0,0,i] for i in (0,4,8)],dim=-1).clamp(-1,1).add(1).mul(127.5).byte().numpy()
Image.fromarray(strip).save(out/'predicted_depth_0_4_8.png')
report['decoded_shape']=list(decoded.shape);report['decoded_min_max']=[float(decoded.min()),float(decoded.max())]
report['action_finite']=bool(torch.isfinite(result['action']).all())
report['status']='FINITE_ESTIMATED_DEPTH_DECODE_VISUAL_REVIEW_PENDING';save()
torch.save({'estimated_depth':depth_window,'decoded_depth':decoded,'action_normalized':result['action'],
    'action_absolute':stats.denormalize_action(result['action'])},out/'diagnostic.pt')
print(json.dumps(report,indent=2),flush=True)
