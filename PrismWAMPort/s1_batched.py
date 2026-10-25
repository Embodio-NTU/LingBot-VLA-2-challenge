"""Per-example-randomness S1 batching, retaining B1-only released encoder calls."""
import time
import torch
import torch.nn.functional as F
from s1_logic import sample_flow, latent_valid, depth_text_mask


def cat_prefix_inputs(inputs):
    result = {}
    for key in inputs[0]:
        values = [item[key] for item in inputs]
        if key in ('lang_tokens','lang_masks'):
            length = max(x.shape[1] for x in values)
            values = [F.pad(x,(0,length-x.shape[1]),value=0) for x in values]
        result[key] = torch.cat(values,0)
    return result


def flow_per_example(schedulers, clean, generators, coupling):
    rows = [sample_flow(schedulers,tuple(x[i:i+1] for x in clean),gen,coupling)
            for i,gen in enumerate(generators)]
    return tuple([torch.cat([row[section][branch] for row in rows],0) for branch in range(2)]
                 for section in range(3))


def encode_batch(runtime, samples, generators, decisions, config, profile=None):
    """No encoded-feature cache. Only frozen exact-prompt CPU text cache is reused.

    Prefix and RGB prefill are batched. CLIP and current-depth VAE wrappers run
    once per example because the released helpers are explicitly B1-only.
    RGB/target VAEs receive the batch; their implementation may internally loop.
    """
    if not samples or len(samples)!=len(generators) or len(samples)!=len(decisions):
        raise ValueError('One sample, generator and decision dictionary per example required')
    m=runtime.model;device=m.device;dtype=m.torch_dtype
    def stamp():
        if profile is not None:torch.cuda.synchronize()
        return time.perf_counter()
    start=stamp()
    inputs=cat_prefix_inputs([runtime.prefix_inputs(s) for s in samples])
    hidden,hidden_mask,_=runtime.prefix(**inputs);prefix_done=stamp()
    # Match S1Runtime.encode: only the trainable prefix builds a graph. Do not
    # override an enclosing no_grad context used by fixed validation.
    star = _encode_star_batch(runtime, samples, generators, decisions, config, profile)
    if profile is not None:
        profile['prefix'] = profile.get('prefix', 0.) + prefix_done-start
    return hidden, hidden_mask, *star


@torch.no_grad()
def _encode_star_batch(runtime, samples, generators, decisions, config, profile=None):
    from prismwam.deployment.policy import PROMPT_TEMPLATE
    m=runtime.model;device=m.device;dtype=m.torch_dtype
    def stamp():
        if profile is not None:torch.cuda.synchronize()
        return time.perf_counter()
    prefix_done=stamp()
    history=torch.stack([s['history'] for s in samples])
    rgb=m._encode_rgb_history(history);rgb_vae_done=stamp()
    clip=torch.cat([m._encode_clip(history[i:i+1]) for i in range(len(samples))],0);clip_done=stamp()
    condition=torch.cat([m._encode_input_image_latents_tensor(s['condition'][None].to(device=device,dtype=dtype)).to(dtype)
        for s in samples],0);condition_done=stamp()
    clean=m._encode_video_latents(torch.stack([s['depth'] for s in samples]).to(device=device,dtype=dtype))
    if isinstance(clean,list):clean=torch.stack(clean)
    clean=clean.to(dtype);depth_vae_done=stamp()
    actions=torch.stack([(s['actions']-runtime.stats.action_mean)/runtime.stats.action_std for s in samples]).to(device=device,dtype=dtype)
    state=torch.stack([runtime.stats.normalize_state(s['state']) for s in samples]).to(device=device,dtype=dtype)
    contexts=[];masks=[]
    for sample in samples:
        prompt=PROMPT_TEMPLATE.format(task=sample['instruction'])
        cached=runtime.text_cache.get(prompt)
        if cached is None:
            cached=runtime.text_cache.put(prompt,m._resolve_inference_language_context(prompt=prompt,context=None,context_mask=None))
        contexts.append(cached[0][0]);masks.append(cached[1][0])
    text=torch.nn.utils.rnn.pad_sequence(contexts,batch_first=True).to(device)
    mask=torch.nn.utils.rnn.pad_sequence(masks,batch_first=True,padding_value=False).to(device)
    context,context_mask=m._append_proprio_to_context(context=text,context_mask=mask,proprio=state)
    text_done=stamp()
    noise=torch.cat([torch.randn(rgb[i:i+1].shape,generator=gen) for i,gen in enumerate(generators)],0).to(rgb)
    pre,cache=m._prefill_rgb(noise=noise,condition=rgb,clip_fea=clip,context=context,context_mask=context_mask)
    prefill_done=stamp()
    schedulers=(m.train_video_scheduler,m.train_action_scheduler)
    ts,noisy,targets=flow_per_example(schedulers,(clean,actions),generators,config.timestep_coupling)
    valid=(latent_valid(torch.stack([s['depth_valid'] for s in samples])).to(device),
           torch.stack([s['action_valid'] for s in samples]).to(device))
    if clean.shape[2]!=valid[0].shape[1]:raise ValueError('Temporal VAE mask shape differs')
    drops={key:torch.cat([d[key] for d in decisions]) for key in ('clip','text','edge')}
    args=dict(rgb_pre=pre,rgb_cache=cache,depth=noisy[0],depth_condition=condition,clip_fea=clip,
        action=noisy[1],timestep_depth=ts[0],timestep_action=ts[1],context=context,context_mask=context_mask,
        depth_context_mask=depth_text_mask(context_mask,drops['text']),depth_clip_keep=~drops['clip'],
        drop_depth_rgb_edge=drops['edge'])
    done=stamp()
    if profile is not None:
        for key,left,right in [('rgb_vae',prefix_done,rgb_vae_done),
            ('clip_serial',rgb_vae_done,clip_done),('condition_vae_serial',clip_done,condition_done),
            ('target_depth_vae',condition_done,depth_vae_done),('text_state',depth_vae_done,text_done),
            ('rgb_prefill',text_done,prefill_done),('flow_masks',prefill_done,done)]:
            profile[key]=profile.get(key,0.)+right-left
    return args,targets,ts,schedulers,valid
