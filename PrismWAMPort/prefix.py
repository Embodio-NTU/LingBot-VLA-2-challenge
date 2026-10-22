"""Exact-source LingBot prefix extraction. Runtime parity is a separate gate.

Uses the frozen formal-10500-utils training source, not generic HF forward.
The reference keeps unused parameters on meta and aborts sample_actions exactly
after its prefix fill. It never executes an incompletely loaded action expert.
"""
import copy, hashlib, json, sys, types
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file


def import_source(package):
    source=Path(package).resolve()/'training-source'
    sys.path.insert(0,str(source))
    # The dataset initializer eagerly imports LeRobot. No dataset is used here;
    # expose the real package path so its constants/submodules remain authentic.
    for name,relative in [('lingbotvla.data','lingbotvla/data'),
                          ('lingbotvla.data.vla_data','lingbotvla/data/vla_data')]:
        if name not in sys.modules:
            data=types.ModuleType(name)
            data.__path__=[str(source/relative)]
            sys.modules[name]=data
        elif list(sys.modules[name].__path__) != [str(source/relative)]:
            raise ValueError('A different source package is already imported: '+name)
    from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import FlowMatchingV2
    from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import apply_lingbot_qwen3_vl_patch
    apply_lingbot_qwen3_vl_patch()
    from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
    from lingbotvla.models.vla.lingbot_vla.utils import make_att_2d_masks
    return FlowMatchingV2,LingbotVLAV2Config,make_att_2d_masks


def load_reference(package,export,device):
    Flow,Config,_=import_source(package)
    cfg=Config.from_pretrained(str(Path(package)/'model_assets'))
    cfg.tokenizer_path=str(Path(package).resolve()/'tokenizer')
    # The frozen deployment wrapper enables prefix caching for inference.
    cfg.use_cache=True
    cfg.use_compile=False
    # The policy constructor removes both unused LM heads and sets the frozen
    # deployment matmul policy. Construct it exactly, then retain its flow core.
    from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import LingbotVlaV2Policy
    with torch.device('meta'): reference=LingbotVlaV2Policy(cfg,eval=True).model
    manifest=json.loads((Path(export)/'manifest.json').read_text())
    all_keys={x['key'].removeprefix('model.') for group in ('retained','excluded') for x in manifest[group]}
    actual_keys=set(reference.state_dict())
    if all_keys!=actual_keys:
        raise ValueError('Frozen source and complete DCP tensor key sets differ: '+json.dumps({
            'checkpoint_only':sorted(all_keys-actual_keys),'model_only':sorted(actual_keys-all_keys)}))
    for group in ('retained','excluded'):
        for item in manifest[group]:
            if tuple(reference.state_dict()[item['key'].removeprefix('model.')].shape)!=tuple(item['shape']):
                raise ValueError('Frozen source and DCP shape differ: '+item['key'])
    for item in manifest['retained']:
        state=load_file(str(Path(export)/item['file']))
        tensor=state[item['key']]
        actual=hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
        if actual!=item['runtime_sha256']: raise ValueError('Corrupt runtime tensor '+item['key'])
        reference.load_state_dict({item['key'].removeprefix('model.'):tensor.to(device)},strict=False,assign=True)
    remaining={n for n,tensor in reference.state_dict().items() if tensor.is_meta}
    excluded={x['key'].removeprefix('model.') for x in manifest['excluded']}
    if remaining!=excluded: raise ValueError('Unexpected unloaded tensors: '+json.dumps({
        'unexpected_meta':sorted(remaining-excluded),'unexpected_loaded':sorted(excluded-remaining)}))
    # Non-persistent rotary buffers are not checkpoint tensors. Recreate only
    # these deterministic buffers with the installed, version-matched classes.
    qwen=reference.qwenvl_with_expert.qwenvl.model
    old=qwen.visual.rotary_pos_emb
    qwen.visual.rotary_pos_emb=type(old)(old.inv_freq.numel()*2).to(device=device,dtype=torch.bfloat16)
    old=qwen.language_model.rotary_emb
    qwen.language_model.rotary_emb=type(old)(qwen.language_model.config,device=device)
    qwen.language_model.rotary_emb.to(dtype=torch.bfloat16)
    reference.eval().requires_grad_(False)
    return reference,manifest


class FrozenPrefix(nn.Module):
    def __init__(self,reference,*,optimize_patch=False):
        super().__init__()
        flow=copy.copy(reference)
        flow._modules=dict(reference._modules)
        keep={'qwenvl_with_expert','input_perturbation','current_shared_task_proj','future_shared_task_proj'}
        for key in list(flow._modules):
            if key not in keep: del flow._modules[key]
        wrapper=copy.copy(flow.qwenvl_with_expert)
        wrapper._modules=dict(wrapper._modules)
        del wrapper._modules['qwen_expert']
        wrapper.qwen_expert=types.SimpleNamespace(model=None)
        if optimize_patch:
            from prefix_patch import install_frozen_patch_projection
            install_frozen_patch_projection(wrapper)
        flow.qwenvl_with_expert=wrapper
        flow._parameters={k:v for k,v in reference._parameters.items()}
        if any(p.is_meta for p in flow.parameters()):
            raise ValueError('Prefix still references an excluded tensor')
        if any(b.is_meta for b in flow.buffers()):
            raise ValueError('Meta rotary buffers must be reconstructed from the frozen configuration before runtime acceptance')
        self.flow=flow
        self._image_grid=None
        self.eval().requires_grad_(False)

    def train(self,mode=True):
        # Frozen input perturbation must remain identity even during adapter training.
        return super().train(False)

    @torch.no_grad()
    def forward(self,*,images,img_masks,lang_tokens,lang_masks,image_grid_thw):
        from lingbotvla.models.vla.lingbot_vla.utils import make_att_2d_masks
        # The released fixed-grid cache has no invalidation. Clear derived
        # positions when batch/grid changes; preserve its exact computation.
        if self._image_grid is None or not torch.equal(self._image_grid,image_grid_thw):
            clear_visual_cache(self.flow)
            self._image_grid=image_grid_thw.detach().clone()
        embs,pad,att,pos,visual,deepstack=self.flow.embed_prefix(images,img_masks,lang_tokens,lang_masks,image_grid_thw=image_grid_thw)
        outputs,cache,_=self.flow.qwenvl_with_expert.forward(attention_mask=make_att_2d_masks(pad,att),
            position_ids=pos,vlm_position_ids=pos,past_key_values=None,inputs_embeds=[embs,None],
            use_cache=self.flow.config.use_cache,fill_kv_cache=True,visual_pos_masks=visual,deepstack_visual_embeds=deepstack)
        return outputs[0].detach(),pad,cache


def clear_visual_cache(flow):
    for name in ('pos_embeds','position_embeddings','cu_seqlens','visual_split_sizes','visual_max_seqlen'):
        setattr(flow.qwenvl_with_expert,name,None)


@torch.no_grad()
def verify_sample_actions_prefix(reference,prefix,inputs):
    clear_visual_cache(reference)
    captured={}
    original=reference.qwenvl_with_expert.forward
    class PrefixComplete(Exception): pass
    def capture(*args,**kwargs):
        result=original(*args,**kwargs)
        captured['hidden']=result[0][0];captured['cache']=result[1]
        raise PrefixComplete
    reference.qwenvl_with_expert.forward=capture
    try:
        reference.sample_actions(**inputs,
            state=inputs['images'].new_zeros((inputs['images'].shape[0],reference.config.max_state_dim)),
            noise=inputs['images'].new_zeros((inputs['images'].shape[0],reference.config.n_action_steps,reference.config.max_action_dim)))
    except PrefixComplete:
        pass
    finally:
        reference.qwenvl_with_expert.forward=original
    hidden,mask,cache=prefix(**inputs)
    assert torch.equal(hidden,captured['hidden'])
    assert cache.keys()==captured['cache'].keys()
    for layer,values in cache.items():
        for key,value in values.items(): assert torch.equal(value,captured['cache'][layer][key])
    return {'hidden_exact':True,'kv_exact':True,'prefix_shape':list(hidden.shape),
            'unmasked_tokens':mask.sum(-1).tolist(),'cache_layers':len(cache),
            'reference':'original sample_actions prefix fill at matching BF16 precision/backend; no suffix executed'}
