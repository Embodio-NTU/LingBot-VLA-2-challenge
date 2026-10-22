import os,sys,copy,time,json,hashlib
from pathlib import Path
import torch
E=Path(os.environ['ABLATION_ROOT'])
os.chdir(E)
os.environ['EVAL_CONFIG']=str(E/'configs/inference.yaml')
from inference_policy import LingbotVLAv2Server
from deploy.websocket_policy_server import WebsocketPolicyServer

class Sessions:
    """Share read-only model weights; each simulator has separate policy state and noise."""
    def __init__(self,base):
        self.base=base;self.sessions={}
    def infer(self,obs):
        sid=obs.pop('_eval_session')
        if obs.pop('_close_session',False):
            self.sessions.pop(sid,None)
            return {'closed':True}
        if 'path_to_pi_model' in obs:raise ValueError('Cannot reload weights through a simulator client')
        if sid not in self.sessions:
            if not obs.get('reset'):raise ValueError('New session must reset')
            p=copy.copy(self.base)
            p.paired_noise_generator=torch.Generator(device='cpu').manual_seed(42)
            p.global_step=0;p.last_action_chunk=None;p.last_normalized_action_chunk=None
            def sample(*args,**kwargs):
                state=args[4] if len(args)>4 else kwargs['state']
                shape=(state.shape[0],p.vla.model.config.n_action_steps,p.vla.model.config.max_action_dim)
                noise=torch.randn(shape,generator=p.paired_noise_generator,device='cpu',dtype=torch.float32)
                p.noise_sha256=hashlib.sha256(noise.numpy().tobytes()).hexdigest()
                kwargs['noise']=noise.to(device=state.device,dtype=state.dtype)
                return p.vla.model.sample_actions(*args,**kwargs)
            p.sample_actions_fn=sample
            self.sessions[sid]=p
        # Websocket server calls infer synchronously, so model calls cannot overlap.
        result=self.sessions[sid].infer(obs)
        if not obs.get('reset') and precision=='fp32' and not metadata.get('activation_audit_complete'):
            assert not ({'torch.bfloat16','torch.float16'} & activation_dtypes), activation_dtypes
            metadata.update(activation_audit_complete=True,activation_dtypes=sorted(activation_dtypes))
            proof.write_text(json.dumps(metadata,indent=2))
            for hook in activation_hooks:hook.remove()
            print('FP32_ACTIVATIONS_VERIFIED',metadata['activation_dtypes'],flush=True)
        if not obs.get('reset'):result['_noise_sha256']=self.sessions[sid].noise_sha256
        return result

label,port,precision=sys.argv[1],int(sys.argv[2]),sys.argv[3]
base=LingbotVLAv2Server(path_to_pi_model=str(E/'models'/label),robot_norm_path=str(E/'configs/robotwin_norm.json'),use_length=50,chunk_ret=True,use_bf16=(precision=="bf16"),use_fp32=(precision=="fp32"),use_compile=False)
base.reset('robotwin')
assert base.config.chunk_size==base.config.n_action_steps==50
assert base.config.num_steps==10
assert base.chunk_ret and base.use_length==50 and not base.use_compile
if precision=='fp32':
    assert all(p.dtype==torch.float32 for p in base.vla.parameters() if p.is_floating_point())
    assert all(b.dtype==torch.float32 for b in base.vla.buffers() if b.is_floating_point())
    assert base.vla.model.config.vit_attn_implementation=='eager'
if precision=='bf16':
    assert base.vla.model.config.vit_attn_implementation=='flash_attention_2'
    assert all(p.dtype==torch.bfloat16 for p in base.vla.parameters() if p.is_floating_point())
# Record actual model config, parameter dtypes and sampler setting before serving.
from collections import Counter
metadata=dict(model=label,precision=precision,H=50,flow_steps=10,session_isolation=True,gpu=torch.cuda.get_device_name(0),tf32=False,exec_steps_on_client=True,temporal_ensemble=False,rtc=False,async_inference=False,policy_action_interpolation=False,vision_attention=base.vla.model.config.vit_attn_implementation,parameter_dtypes=dict(Counter(str(p.dtype) for p in base.vla.parameters())))
proof=Path(os.environ['SERVER_PROOF']);proof.write_text(json.dumps(metadata,indent=2))
print('PRECISION_PREFLIGHT',json.dumps(metadata),flush=True)
activation_dtypes=set();activation_hooks=[]
def audit_tensor(v):
    if isinstance(v,torch.Tensor) and v.is_floating_point():activation_dtypes.add(str(v.dtype))
    elif isinstance(v,(tuple,list)):
        for x in v:audit_tensor(x)
    elif isinstance(v,dict):
        for x in v.values():audit_tensor(x)
def hook(module,args,output):audit_tensor(args);audit_tensor(output)
if precision=='fp32':
    activation_hooks=[module.register_forward_hook(hook) for module in base.vla.modules() if not list(module.children())]
print('SESSION_SERVER_READY',label,port,flush=True)
WebsocketPolicyServer(Sessions(base),host='127.0.0.1',port=port,metadata=metadata).serve_forever()
