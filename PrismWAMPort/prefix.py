"""Exact-source LingBot prefix extraction. Runtime parity is a separate gate.

Uses the frozen formal-10500-utils training source, not generic HF forward.
The reference keeps unused parameters on meta and aborts sample_actions exactly
after its prefix fill. It never executes an incompletely loaded action expert.
"""
import contextlib, copy, hashlib, json, sys, types
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file

# Submodules the `segment_residual_v3` stage makes trainable. `input_perturbation`
# is deliberately absent: `FrozenPrefix.train` pins this module in eval mode so the
# perturbation stays the deployed identity, and a parameter that only ever sees an
# identity path would be fitted to a transform inference never applies.
PREFIX_TRAINABLE_MODULES = ('qwenvl_with_expert', 'current_shared_task_proj', 'future_shared_task_proj')
# Learned task-query embeddings. They are bare `nn.Parameter`s hung directly on
# the flow module rather than submodules, so the module sweep above cannot reach
# them -- and they are precisely the depth/video query tokens this stage exists
# to adapt, since they ARE the 16 tail positions the per-segment residual
# corrects downstream. Leaving them frozen would mean finetuning everything that
# reads those queries while pinning the queries themselves.
PREFIX_TRAINABLE_PARAMETERS = ('depth_align_embs', 'current_video_align_embs',
                               'future_depth_align_embs', 'future_video_align_embs')
# Grid-derived tensors cached on the VLM wrapper and only invalidated when the
# image grid changes, i.e. they outlive an optimizer update.
VISUAL_CACHE = ('pos_embeds', 'position_embeddings', 'cu_seqlens', 'visual_split_sizes', 'visual_max_seqlen')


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


def prefix_segment_layout(flow):
    """(language_tokens, ordered (name,count) query tail) read off the frozen source.

    Calls the source's own `prefix_query_token_spans`, so the 72/8/8 layout is
    never restated here; a configuration change shows up as a different residual
    shape rather than as a silently mismatched segment map. The probe
    `prefix_len` is arbitrary because that helper anchors the tail at
    `prefix_len - sum(counts)`: segment SIZES and their order are independent of
    it, and sizes are all that shape a per-segment parameter row.
    """
    from lingbotvla.models.vla.lingbot_vla.utils import prefix_query_token_spans
    if not getattr(flow,'use_depth_align',False):
        raise ValueError('The frozen source has no depth-align task queries to segment')
    probe=1<<20
    spans=prefix_query_token_spans(prefix_len=probe,num_task_tokens=flow.num_task_tokens,
        use_depth_align=True,use_future_depth=getattr(flow,'use_future_depth',False),
        use_future_video=getattr(flow,'use_future_video',False),
        use_future_video_cls=getattr(flow,'use_future_video_cls',False),
        use_future_video_patch=getattr(flow,'use_future_video_patch',True),
        future_video_share_future_depth_query=getattr(flow,'future_video_share_future_depth_query',False))
    ordered=sorted(spans.items(),key=lambda item:item[1][0])
    if not ordered or ordered[-1][1][1]!=probe:
        raise ValueError('Frozen source task queries are not the prefix tail')
    return int(flow.config.tokenizer_max_length),tuple((name,int(end-start)) for name,(start,end) in ordered)


class FrozenPrefix(nn.Module):
    def __init__(self,reference,*,optimize_patch=False,trainable=False):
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
        # `trainable` is the segment_residual_v3 stage: the 4.47e9-parameter prefix
        # becomes part of the optimized model. The name is kept because every
        # earlier topology still constructs this with trainable=False, and because
        # even here the module stays frozen in the two senses that matter for
        # reproducibility -- eval mode, and an unchanged computation graph shape.
        self.trainable=bool(trainable)
        self._positions_checked=False
        if self.trainable:
            self._unfreeze()
        self.segment_layout=prefix_segment_layout(flow)

    def _unfreeze(self):
        """Make exactly the declared modules and task-query parameters trainable.

        requires_grad is independent of train/eval, so the eval pin below costs
        no gradient on the modules that are in the set. What the pin does buy is
        that the trainable prefix runs the same deterministic computation the
        frozen one did, with only its weights free.
        """
        wanted=[]
        for name in PREFIX_TRAINABLE_MODULES:
            module=getattr(self.flow,name,None)
            if not isinstance(module,nn.Module):
                raise ValueError('Prefix is missing a declared trainable module: '+name)
            module.requires_grad_(True)
            wanted.extend(module.parameters())
        # The align embeddings are optional: which of the four exist is decided by
        # the frozen config's use_depth_align/use_future_* flags, and
        # share_future_depth_query can make two names the same tensor. Absent is
        # fine; present-but-unmaterialized is not, because the reference leaves
        # genuinely unused parameters on `meta` and an FP32 master cloned off a
        # meta tensor is not a weight.
        for name in PREFIX_TRAINABLE_PARAMETERS:
            parameter=getattr(self.flow,name,None)
            if parameter is None:
                continue
            if not isinstance(parameter,nn.Parameter):
                raise ValueError('Declared trainable task query is not a parameter: '+name)
            parameter.requires_grad_(True)
            wanted.append(parameter)
        if any(p.is_meta for p in wanted):
            raise ValueError('Cannot finetune an unmaterialized prefix parameter')
        # Compared by identity, not by name: named_parameters() deduplicates
        # shared tensors and would report a tied weight under one module path only.
        wanted={id(p) for p in wanted}
        actual={id(p) for p in self.parameters() if p.requires_grad}
        if not wanted or actual!=wanted:
            raise ValueError('Prefix unfreeze did not match its declared parameter set')

    def trainable_named(self):
        """Deduplicated name->parameter map for the FP32 master optimizer."""
        return {n:p for n,p in self.named_parameters() if p.requires_grad} if self.trainable else {}

    def train(self,mode=True):
        # Frozen input perturbation must remain identity even during adapter
        # training, and must stay identity when the rest of the prefix is being
        # finetuned -- otherwise the run optimizes a train-only input transform.
        return super().train(False)

    def _check_visual_cache(self):
        """The cross-update visual cache must never hold a graph.

        `clear_visual_cache` only fires when the image grid changes, so whatever
        is cached on the wrapper survives optimizer updates. Those tensors are
        functions of the integer grid alone; with the VLM trainable, one
        parameter leaking into any of them would retain a freed graph and
        surface as a second-backward error later instead of here.
        """
        if not self.trainable or self._positions_checked:
            return
        wrapper=self.flow.qwenvl_with_expert
        for name in VISUAL_CACHE:
            value=getattr(wrapper,name,None)
            for item in (value if isinstance(value,(tuple,list)) else (value,)):
                if torch.is_tensor(item) and item.requires_grad:
                    raise ValueError('Cross-update visual cache carries a graph: '+name)
        self._positions_checked=True

    def forward(self,*,images,img_masks,lang_tokens,lang_masks,image_grid_thw):
        from lingbotvla.models.vla.lingbot_vla.utils import make_att_2d_masks
        # Frozen: never build a graph, exactly as before. Trainable: inherit the
        # caller's grad mode, so the Star-anchor and validation paths can still
        # wrap this in no_grad without a second, divergent code path here.
        with contextlib.nullcontext() if self.trainable else torch.no_grad():
            # The released fixed-grid cache has no invalidation. Clear derived
            # positions when batch/grid changes; preserve its exact computation.
            if self._image_grid is None or not torch.equal(self._image_grid,image_grid_thw):
                clear_visual_cache(self.flow)
                self._positions_checked=False
                self._image_grid=image_grid_thw.detach().clone()
            embs,pad,att,pos,visual,deepstack=self.flow.embed_prefix(images,img_masks,lang_tokens,lang_masks,image_grid_thw=image_grid_thw)
            outputs,cache,_=self.flow.qwenvl_with_expert.forward(attention_mask=make_att_2d_masks(pad,att),
                position_ids=pos,vlm_position_ids=pos,past_key_values=None,inputs_embeds=[embs,None],
                use_cache=self.flow.config.use_cache,fill_kv_cache=True,visual_pos_masks=visual,deepstack_visual_embeds=deepstack)
            self._check_visual_cache()
            hidden=outputs[0]
            return (hidden if self.trainable else hidden.detach()),pad,cache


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
