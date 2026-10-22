"""Bounded frozen-source prefix parity on one official clean observation."""
import os,sys,json,time,socket,fcntl,subprocess,hashlib
from pathlib import Path
root=Path(os.environ['SIM_ROOT']).resolve()
uuid=os.environ['SIM_PREFIX_GPU_UUID']
lock=open(Path(os.environ['SIM_LOCK_ROOT'])/(uuid+'.lock'),'a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
if uuid in apps: raise RuntimeError('Assigned GPU has an active process')
os.environ['CUDA_VISIBLE_DEVICES']=uuid
import numpy as np,torch,h5py,yaml
from torchvision.transforms import Resize
from types import SimpleNamespace
from prefix import import_source,load_reference,FrozenPrefix,verify_sample_actions_prefix
from prismwam.datasets.xpolicylab_images import decode_rgb_frame
torch.set_num_threads(4)
package=root/'reference/formal-10500-utils'
_,Config,_=import_source(package)
from lingbotvla.data.vla_data.utils import FeatureTransform
from lingbotvla.models import build_processor
out=root/'results'/os.environ.get('SIM_PREFIX_RUN_ID','s0_prefix')
out.mkdir(exist_ok=False)
report={'status':'RUNNING','host':socket.gethostname(),'gpu_uuid':uuid,
        'source':'formal-10500-utils frozen training-source FlowMatchingV2',
        'precision':'BF16 retained parameters and rotary buffers, exact source attention casts',
        'attention':'vision flash_attention_2; VLM flex_cached',
        'reference':'sample_actions intercepted immediately after prefix fill; excluded suffix never executed',
        'sample':'official clean click_bell episode0 frame16, first seen instruction'}
def save(): (out/'receipt.json').write_text(json.dumps(report,indent=2))
save()
cfg=Config.from_pretrained(str(package/'model_assets'))
data=SimpleNamespace(**yaml.safe_load((package/'run/lingbotvla_cli.original.yaml').read_text())['data'])
processor=build_processor(str(package/'model_assets'))
norm=package/'training-repo/Training/data/normalization.json'
assert hashlib.sha256(norm.read_bytes()).hexdigest()=='bccf8d00c0bae955802c9d9522383b8f38761e568af6a49852b64184f095a4bc'
transform=FeatureTransform(str(package/'run/robot_configs/robotwin.yaml'),data,cfg,processor,
    chunk_size=cfg.chunk_size,norm_stats_path=str(norm))
instruction=json.loads((root/'data/click_bell_one/episode0.json').read_text())['seen'][0]
observation={'task':instruction}
with h5py.File(root/'data/click_bell_one/episode0.hdf5','r') as h:
    observation['observation.state']=torch.from_numpy(h['joint_action/vector'][16].astype(np.float32))
    for cam,key in [('head_camera','cam_high'),('left_camera','cam_left_wrist'),('right_camera','cam_right_wrist')]:
        rgb=decode_rgb_frame(h['observation/'+cam+'/rgb'][16],str(root/'reference/robotwin'))
        observation['observation.images.'+key]=Resize((data.img_size,data.img_size))(
            torch.as_tensor(rgb).permute(2,0,1).contiguous().float())
transformed=transform.apply(observation,policy_eval=True)
keys=('images','img_masks','lang_tokens','lang_masks','image_grid_thw')
inputs={k:transformed[k].unsqueeze(0) for k in keys}
report['input_shapes']={k:list(v.shape) for k,v in inputs.items()}
report['image_grid_thw']=inputs['image_grid_thw'].tolist()
report['instruction']=instruction
report['preprocessing']='frozen FeatureTransform; exact deployment float32 Resize(256,256), bundled model_assets processor, recorded normalization'
torch.save(inputs,out/'inputs_cpu.pt')
save();print(json.dumps(report),flush=True)
if os.environ.get('SIM_PREFIX_PREPROCESS_ONLY')=='1':
    report['status']='PREPROCESS_ONLY_PASS';save();sys.exit(0)
inputs={k:v.cuda() for k,v in inputs.items()}
inputs['images']=inputs['images'].bfloat16()
start=time.perf_counter()
reference,manifest=load_reference(package,Path(os.environ['SIM_PREFIX_EXPORT']),'cuda')
prefix=FrozenPrefix(reference)
torch.cuda.synchronize();report['load_s']=time.perf_counter()-start
report['loaded_tensor_count']=len(manifest['retained'])
report['excluded_tensor_count']=len(manifest['excluded'])
report['b1']=verify_sample_actions_prefix(reference,prefix,inputs)
inputs2={k:v.repeat(2,*([1]*(v.ndim-1))) for k,v in inputs.items()}
report['b2']=verify_sample_actions_prefix(reference,prefix,inputs2)
report['prefix_eval_identity']=not prefix.training and not prefix.flow.training
report['trainable_parameters']=sum(p.numel() for p in prefix.parameters() if p.requires_grad)
assert report['trainable_parameters']==0
del reference
times=[]
torch.cuda.reset_peak_memory_stats()
for step in range(5):
    torch.cuda.synchronize();start=time.perf_counter()
    hidden,mask,cache=prefix(**inputs)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    if step>=2:times.append(elapsed)
report['b1_two_warm_three_measured_s']=times
report['peak_allocated']=torch.cuda.max_memory_allocated()
report['peak_reserved']=torch.cuda.max_memory_reserved()
report['hidden_finite']=bool(torch.isfinite(hidden).all())
assert report['hidden_finite']
torch.save({'hidden':hidden.cpu(),'mask':mask.cpu(),'inputs':{k:v.cpu() for k,v in inputs.items()}},out/'prefix_fixture.pt')
report['status']='FROZEN_PREFIX_B1_B2_EXACT_PASS';save()
print(json.dumps(report,indent=2),flush=True)
