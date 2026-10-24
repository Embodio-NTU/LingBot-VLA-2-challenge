"""Full VLM action-only tuning through immutable checkpoint500 bridge and Star."""
import torch
from s1_runtime import S1Runtime
from adapter import predict_noise
from s1_logic import masked_mse
from vft_prefix import TrainablePrefix,checkpoint_vision
from vft_linear import install_frozen_linear_arithmetic

EXPECTED_ACTIVE=4466656768
INACTIVE=('flow.input_perturbation.',)

def trainable_plan(runtime):
    runtime.model.requires_grad_(False);runtime.adapter.requires_grad_(False)
    runtime.prefix.requires_grad_(False)
    named={};groups={};inactive={}
    for name,p in runtime.prefix.named_parameters():
        if name.startswith(INACTIVE):inactive[name]=p.numel();continue
        p.requires_grad_(True);key='prefix.'+name;named[key]=p
        groups[key]='vision' if '.visual.' in name else 'language' if '.language_model.' in name else 'prefix'
    if sum(p.numel() for p in named.values())!=EXPECTED_ACTIVE:raise ValueError('Full active prefix inventory differs')
    if len({id(p) for p in named.values()})!=len(named):raise ValueError('Duplicate VLM parameters')
    if any(p.requires_grad for p in runtime.model.parameters()) or any(p.requires_grad for p in runtime.adapter.parameters()):
        raise ValueError('Bridge/Star must stay frozen')
    return dict(sorted(named.items())),groups,inactive

class VFTRuntime(S1Runtime):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.named,self.groups,self.inactive=trainable_plan(self)
        self.prefix.__class__=TrainablePrefix
        self.linear_arithmetic=install_frozen_linear_arithmetic(self.prefix,self.named,self.groups)
        from vft_patch import install
        install(self.prefix)
        checkpoint_vision(self.prefix)
        # Star remains frozen, but its depth/action graph must transmit input
        # gradients from the loss back through the bridge into the VLM.
        self.model.mot.train()
        for expert in (self.model.rgb_expert,self.model.video_expert,self.model.action_expert):expert.use_gradient_checkpointing=True
        self.model.mot.mot_checkpoint_mixed_attn=True
        self.reference_calls=0

    def encode_vlm(self,samples,generators,decisions,config):
        from s1_batched import encode_batch
        # Frozen encoders have no trainable inputs/weights; only the prefix
        # builds a graph. Bypass the outer inference-only no_grad decorator.
        encoded=encode_batch.__wrapped__(self,samples,generators,decisions,config)
        self.gradient_paths={'prefix_hidden':encoded[0].requires_grad}
        return encoded

    def encode(self,sample,gen,decisions,config):return self.encode_vlm([sample],[gen],[decisions],config)

    def predictions(self,encoded):
        hidden,mask,args,*_=encoded
        weight=self.adapter.projection.weight
        context=self.model.video_expert.img_emb(self.adapter.projection(hidden.to(weight)))
        vlm_mask=None if mask is None else mask[:,None,None,:].to(device=weight.device,dtype=torch.bool)
        self.gradient_paths['bridge_context']=context.requires_grad
        return predict_noise(self.model,**args,vlm_payload=(context,vlm_mask))

    def loss(self,encoded,report_anchor=False):
        _,_,_,targets,times,schedulers,valid=encoded
        predictions=self.predictions(encoded)
        action=(masked_mse(predictions[1],targets[1],valid[1],1)*schedulers[1].training_weight(times[1])).mean()
        zero=action.detach().new_zeros(())
        # No depth objective and no original-Star reference forward.
        return action,[zero,action,zero,zero]
