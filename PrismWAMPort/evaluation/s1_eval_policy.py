"""PrismWAM-port S1 SIM inference. No simulator depth, future RGB, or training path.

Source modules are the checkpoint-pinned PrismWAMPort and formal custom10500.
Only observation RGB, true camera intrinsics, current joints and instruction enter.
"""
from collections import deque
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

CAMERAS = ('head_camera', 'left_camera', 'right_camera')

class ObservationHistory:
    def __init__(self): self.reset()
    def reset(self):
        self.frames = deque(maxlen=17)
        self.first = None
        self.step = -1
        self.instruction = None
        self.current = None
    def append(self, rgb, intrinsics, state, instruction, step):
        if step != self.step + 1: raise ValueError('One observation per native action is required')
        rgb = np.asarray(rgb)
        intrinsics = np.asarray(intrinsics, dtype=np.float32)
        state = np.asarray(state, dtype=np.float32)
        if rgb.dtype != np.uint8 or rgb.shape != (3,240,320,3): raise ValueError('Expected camera-ordered uint8 RGB [3,240,320,3]')
        if intrinsics.shape != (3,3,3) or not np.isfinite(intrinsics).all(): raise ValueError('Invalid per-camera K')
        if (intrinsics[:,0,0] <= 0).any() or (intrinsics[:,1,1] <= 0).any(): raise ValueError('Invalid focal length')
        if state.shape != (14,) or not np.isfinite(state).all(): raise ValueError('Expected finite 14D current joints')
        if not isinstance(instruction,str) or not instruction.strip(): raise ValueError('Missing instruction')
        if self.instruction is not None and self.instruction != instruction: raise ValueError('Instruction changed without episode reset')
        self.instruction = instruction
        owned = torch.from_numpy(rgb.copy()).permute(0,3,1,2)
        if self.first is None: self.first = owned
        self.frames.append(owned); self.step = int(step)
        self.current = (owned,torch.from_numpy(intrinsics.copy()),torch.from_numpy(state.copy()))
    def indices(self):
        if self.step < 0: raise ValueError('Empty episode')
        return [max(0,self.step+i) for i in (-16,-12,-8,-4,0)]
    def tensor(self):
        start = self.step-len(self.frames)+1
        frames = [self.first if i==0 else self.frames[i-start] for i in self.indices()]
        return torch.stack(frames,1) # camera, time, channel, height, width


def mosaic(videos):
    head = F.interpolate(videos[0],(256,320),mode='bilinear',align_corners=False)
    wrists = [F.interpolate(x,(128,160),mode='bilinear',align_corners=False) for x in videos[1:]]
    return torch.cat((head,torch.cat(wrists,-1)),-2).permute(1,0,2,3).contiguous()


def strict_teacher(cls,path,excluded_prefix=None):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    model=cls(**checkpoint['model_config'])
    state=checkpoint['model']; expected=model.state_dict()
    extra=set(state)-set(expected); missing=set(expected)-set(state)
    if missing or (extra and (excluded_prefix is None or any(not k.startswith(excluded_prefix) for k in extra))):
        raise ValueError({'teacher_missing':sorted(missing),'teacher_extra':sorted(extra)})
    if excluded_prefix and len(extra)!=38: raise ValueError('Unexpected unused teacher normal-head set')
    model.load_state_dict({k:state[k] for k in expected},strict=True)
    return model.eval().requires_grad_(False), {'loaded':len(expected),'explicit_unused':sorted(extra)}


class S1EvalPolicy:
    def __init__(self,root,snapshot,device='cuda:0'):
        import sys,yaml
        from torchvision.transforms import Resize
        root=Path(root).resolve(); self.device=torch.device(device)
        if self.device.type!='cuda': raise ValueError('Full inference requires an authorized evaluation GPU')
        free,total=torch.cuda.mem_get_info(self.device)
        if free < 72*1024**3: raise RuntimeError(f'All-resident smoke requires >=72 GiB free, found {free/1024**3:.2f}; no implicit offload/quantization')
        os.environ['PRISMWAM_WEIGHTS_ROOT']=str(root/'weights')
        from verify_snapshot import verify_snapshot,load_into_adapter,load_into_prefix,digest
        payload,self.receipt=verify_snapshot(snapshot,root/'PrismWAMPort')
        from prefix import import_source,load_reference,FrozenPrefix
        from adapter import DepthAdapter
        from s1_runtime import S1Runtime
        from s1_wan_patch import install_frozen_wan_patch
        from s1_vae_layout import install_vae_channels_last
        from prismwam.models.prismwam_star.model import create_prismwam_star
        from prismwam.deployment.policy import ActionStatistics
        package=root/'reference/formal-10500-utils'
        _,Config,_=import_source(package)
        from lingbotvla.data.vla_data.utils import FeatureTransform
        from lingbotvla.models import build_processor
        cfg=Config.from_pretrained(str(package/'model_assets'))
        data=SimpleNamespace(**yaml.safe_load((package/'run/lingbotvla_cli.original.yaml').read_text())['data'])
        norm=package/'training-repo/Training/data/normalization.json'
        if digest(norm)!='bccf8d00c0bae955802c9d9522383b8f38761e568af6a49852b64184f095a4bc': raise ValueError('Changed LingBot preprocessing statistics')
        self.transform=FeatureTransform(str(package/'run/robot_configs/robotwin.yaml'),data,cfg,build_processor(str(package/'model_assets')),chunk_size=cfg.chunk_size,norm_stats_path=str(norm))
        self.resize=Resize((data.img_size,data.img_size))
        reference,_=load_reference(package,root/'prefix10500',str(device))
        # A segment_residual_v3 snapshot finetuned the VLM, so the released prefix
        # weights are no longer the trained function. It is constructed trainable
        # only long enough to declare which tensors the snapshot may overwrite,
        # then pinned straight back to the frozen path: same no_grad, same detach,
        # different weights. Leaving `trainable` set would make this inference
        # build a graph the eval harness never frees.
        finetuned='prefix' in payload
        self.prefix=FrozenPrefix(reference,optimize_patch=True,trainable=finetuned);del reference
        if finetuned:
            self.receipt['prefix_finetune_load']=load_into_prefix(self.prefix,payload)
            self.prefix.trainable=False
        self.prefix.eval().requires_grad_(False)
        release=root/'weights/THUSI-Lab/PrismWAM-Star/robotwin'
        if digest(release/'action_stats.pt')!='2a4ca0120519bea8d03d5c0495640e40daa40e7dac48e0c00abc8bc074cf0546': raise ValueError('Changed Star statistics')
        self.stats=ActionStatistics.load(release/'action_stats.pt',14)
        self.model=create_prismwam_star(checkpoint_path=str(release/'policy.pt'),rgb_vae_checkpoint_path=str(release/'rgb_vae.pth'),depth_vae_checkpoint_path=str(release/'depth_vae.pt'),device=str(device),model_dtype=torch.bfloat16,load_text_encoder=False)
        from strict_text_encoder import load_text_encoder
        self.model.text_encoder,self.model.tokenizer,self.receipt['t5_load']=load_text_encoder(root,device)
        self.model.eval().requires_grad_(False)
        install_frozen_wan_patch(self.model)
        self.receipt['vae_layout']=install_vae_channels_last(self.model.vae,enabled=True)
        # Topology and injection bound are part of the trained function; legacy
        # v1 configs declare neither, so their defaults are the v1 declaration.
        topology=payload['config'].get('topology','lora_residual_v1')
        # The per-segment residual's rows are bound to a prefix split. The split
        # is read off the LIVE frozen source rather than taken from the snapshot,
        # so `adapter.load`'s layout check compares the trained layout against the
        # one actually being evaluated instead of against a restatement of itself.
        segment=dict(segment_rank=payload['config'].get('segment_rank',0),
                     segment_layout=self.prefix.segment_layout) if topology=='segment_residual_v3' else {}
        self.adapter=DepthAdapter(self.model,lora_bound=payload['config'].get('lora_bound'),
            topology=topology,gate_offset=payload['config'].get('gate_offset',0.),**segment)
        self.receipt['adapter_load']=load_into_adapter(self.adapter,payload)
        self.adapter.eval().requires_grad_(False); self.model.eval().requires_grad_(False)
        self.model.mot.mot_checkpoint_mixed_attn=False
        del payload
        vision=package/'training-source/lingbotvla/models/vla/vision_models'
        sys.path[:0]=[str(vision/'MoGe'),str(vision/'lingbot-depth')]
        from moge.model.v2 import MoGeModel
        from mdm.model.v2 import MDMModel
        moge=root/'weights/Ruicheng/moge-2-vitb-normal/model.pt'
        mdm=root/'weights/robbyant/lingbot-vla-v2-6b/depth/model.pt'
        for p,h in [(moge,'16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6'),(mdm,'d70c5191eab853d436763b35d40ff99d13534b4bcd43e4d02823656968159e5b')]:
            if digest(p)!=h:raise ValueError('Changed teacher '+str(p))
        self.moge,self.receipt['moge_load']=strict_teacher(MoGeModel,moge)
        self.mdm,self.receipt['mdm_load']=strict_teacher(MDMModel,mdm,'normal_head.')
        self.moge.to(device);self.mdm.to(device)
        self.history=ObservationHistory();self.context=None;self.metrics=[]
        self._prefix_inputs=S1Runtime.prefix_inputs.__get__(self)
        self.receipt['shared_rgb_depth_blocks']=self.model.rgb_expert.blocks is self.model.video_expert.blocks
        for name,module in [('model',self.model),('prefix',self.prefix),('adapter',self.adapter),('moge',self.moge),('mdm',self.mdm)]:
            if any(p.requires_grad or p.is_meta for p in module.parameters()): raise ValueError('Trainable/meta parameters: '+name)
        # Account for actual storage, including shared RGB/depth and adapter
        # references, only once across all resident modules.
        seen=set();storage_by_module={};storage_by_dtype={}
        for name,module in [('model',self.model),('prefix',self.prefix),('adapter',self.adapter),('moge',self.moge),('mdm',self.mdm)]:
            storage_by_module[name]=0
            for p in module.parameters():
                storage=p.untyped_storage();key=(str(p.device),storage.data_ptr(),storage.nbytes())
                if key in seen:continue
                seen.add(key);size=storage.nbytes()
                storage_by_module[name]+=size
                dtype=str(p.dtype);storage_by_dtype[dtype]=storage_by_dtype.get(dtype,0)+size
        self.receipt['unique_parameter_storage_bytes']=sum(storage_by_module.values())
        self.receipt['unique_parameter_storage_by_module']=storage_by_module
        self.receipt['unique_parameter_storage_by_dtype']=storage_by_dtype
        self.receipt.update({'status':'LOADED_NOT_ROLLOUT_VERIFIED','frozen_model_strict_load':'PASS','gpu':torch.cuda.get_device_name(self.device),'gpu_total_bytes':total,'resident_allocated':torch.cuda.memory_allocated(self.device),'resident_reserved':torch.cuda.memory_reserved(self.device)})
        self.reset()
    def reset(self):
        from prefix import clear_visual_cache
        self.history.reset();self.context=None;self.metrics=[]
        clear_visual_cache(self.prefix.flow);self.prefix._image_grid=None
        for vae in (self.model.rgb_vae,self.model.vae): vae.model.clear_cache()
    def observe(self,rgb,intrinsics,state,instruction,step):
        self.history.append(rgb,intrinsics,state,instruction,step)
    @torch.inference_mode()
    def predict(self,seed=0):
        from adapter import predict_noise
        from estimated_depth import normalize_intrinsics
        from prismwam.deployment.policy import PROMPT_TEMPLATE
        torch.cuda.synchronize(self.device);begin=time.perf_counter();torch.cuda.reset_peak_memory_stats(self.device)
        stage_times={};stage_start=begin
        def mark(name):
            nonlocal stage_start
            torch.cuda.synchronize(self.device);now=time.perf_counter()
            stage_times[name]=now-stage_start;stage_start=now
        rgb,k,state=self.history.current
        depths=[]
        for i in range(3):
            image=rgb[i:i+1].to(self.device).float()/255.
            kn=normalize_intrinsics(k[i:i+1],240,320).to(self.device)
            initial=self.moge.infer(image,num_tokens=1200,resolution_level=3,apply_mask=False)['depth']
            estimated=self.mdm.infer(image,depth_in=initial,intrinsics=kn,num_tokens=1200,resolution_level=3,apply_mask=False,enable_depth_mask=False)['depth']
            if not torch.isfinite(estimated).all() or (estimated<=0).any():raise ValueError('Invalid RGB-estimated depth')
            # Match the training sidecar's raw FP16-meter storage round trip.
            depths.append(estimated.cpu().half().float())
        del image,kn,initial,estimated
        mark('rgb_depth_teacher_s')
        condition=mosaic([x[:,None].clamp(0,1.5)/1.5*2-1 for x in depths])[:,0][None]
        history=mosaic([x.float()/127.5-1 for x in self.history.tensor()])[None]
        sample={'instruction':self.history.instruction,'state':state,'current_rgb':rgb}
        hidden,mask,kv=self.prefix(**self._prefix_inputs(sample));del kv
        if tuple(hidden.shape)!=(1,286,2560):raise ValueError('Unexpected LingBot prefix shape')
        vlm=self.adapter.payload(hidden,mask);del hidden,mask
        mark('history_and_prefix_s')
        prompt=PROMPT_TEMPLATE.format(task=self.history.instruction)
        if self.context is None:
            self.context=self.model._resolve_inference_language_context(prompt=prompt,context=None,context_mask=None)
        mark('instruction_context_s')
        original=self.model._predict_depth_action_noise
        count=0
        def adapted(**kwargs):
            nonlocal count
            count+=1
            return predict_noise(self.model,**kwargs,vlm_payload=vlm)
        self.model._predict_depth_action_noise=adapted
        try:
            result=self.model.infer_action(prompt=None,context=self.context[0],context_mask=self.context[1],input_image=condition,rgb_input_image=history[:,:,-1],rgb_history_images=history,proprio=self.stats.normalize_state(state),action_horizon=32,num_video_frames=9,num_inference_steps=10,sigma_shift=5.0,seed=int(seed))['action']
        finally:
            self.model._predict_depth_action_noise=original
            for vae in (self.model.rgb_vae,self.model.vae):vae.model.clear_cache()
        action=self.stats.denormalize_action(result).numpy()
        mark('star_joint_inference_s')
        if action.shape!=(32,14) or not np.isfinite(action).all() or count!=10:raise ValueError('Invalid denoising/action output')
        torch.cuda.synchronize(self.device)
        metric={'seed':int(seed),'step':self.history.step,'history_indices':self.history.indices(),'latency_s':time.perf_counter()-begin,'peak_allocated_bytes':torch.cuda.max_memory_allocated(self.device),'peak_reserved_bytes':torch.cuda.max_memory_reserved(self.device),'denoise_calls':count,'action_min':float(action.min()),'action_max':float(action.max()),'gripper_min':float(action[:,[6,13]].min()),'gripper_max':float(action[:,[6,13]].max()),'finite':True}
        self.metrics.append(metric)
        metric['stage_latency_s']=stage_times
        return action,metric
