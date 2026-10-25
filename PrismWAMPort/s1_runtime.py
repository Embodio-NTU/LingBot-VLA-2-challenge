"""Adapter-only S1 forward pipeline using exact frozen LingBot preprocessing."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import yaml
from torchvision.transforms import Resize
from s1_logic import STATS_SHA256,sha256,sample_flow,latent_valid,depth_text_mask
from prefix import import_source,load_reference,FrozenPrefix
from adapter import DepthAdapter,predict_noise,flow_loss
from s1_port import TOPOLOGY_V1,TOPOLOGY_V3
from s1_cache import TextCache
from s1_wan_patch import install_frozen_wan_patch
from s1_vae_layout import install_vae_channels_last


class S1Runtime:
    def __init__(self,root,prefix_export,device,*,optimize_prefix_patch=True,optimize_wan_patch=True,optimize_vae_channels_last=False,config=None):
        # Objective and injection bound come from S1Config; None keeps the original S1 objective.
        self.config=config
        root=Path(root);package=root/'reference/formal-10500-utils'
        _,Config,_=import_source(package)
        from lingbotvla.data.vla_data.utils import FeatureTransform
        from lingbotvla.models import build_processor
        from prismwam.models.prismwam_star.model import create_prismwam_star
        from prismwam.deployment.policy import ActionStatistics
        cfg=Config.from_pretrained(str(package/'model_assets'))
        data=SimpleNamespace(**yaml.safe_load((package/'run/lingbotvla_cli.original.yaml').read_text())['data'])
        norm=package/'training-repo/Training/data/normalization.json'
        if sha256(norm)!='bccf8d00c0bae955802c9d9522383b8f38761e568af6a49852b64184f095a4bc':
            raise ValueError('LingBot preprocessing statistics changed')
        self.transform=FeatureTransform(str(package/'run/robot_configs/robotwin.yaml'),data,cfg,
            build_processor(str(package/'model_assets')),chunk_size=cfg.chunk_size,norm_stats_path=str(norm))
        self.resize=Resize((data.img_size,data.img_size))
        reference,_=load_reference(package,prefix_export,device)
        self.topology=TOPOLOGY_V1 if config is None else config.topology
        # Only segment_residual_v3 finetunes the prefix; every earlier topology
        # keeps it frozen and detached, which DepthAdapter.payload still asserts.
        self.prefix=FrozenPrefix(reference,optimize_patch=optimize_prefix_patch,
            trainable=self.topology==TOPOLOGY_V3 and config.prefix_trainable);del reference
        # The per-segment residual owns one parameter row per prefix segment, which
        # is only well defined because the instruction block is right-padded to a
        # fixed width. Checked against the live tokenizer output in prefix_inputs.
        self.anchor_scale=1.
        release=root/'weights/THUSI-Lab/PrismWAM-Star/robotwin'
        if sha256(release/'action_stats.pt')!=STATS_SHA256:raise ValueError('Released Star action stats changed')
        self.stats=ActionStatistics.load(release/'action_stats.pt',14)
        self.model=create_prismwam_star(checkpoint_path=str(release/'policy.pt'),rgb_vae_checkpoint_path=str(release/'rgb_vae.pth'),
            depth_vae_checkpoint_path=str(release/'depth_vae.pt'),device=device,model_dtype=torch.bfloat16)
        self.model.eval().requires_grad_(False)
        if optimize_wan_patch:
            install_frozen_wan_patch(self.model)
        self.vae_layout_receipt=install_vae_channels_last(self.model.vae,enabled=optimize_vae_channels_last)
        self.vae_layout_receipt['helper_sha256']=sha256(Path(__file__).with_name('s1_vae_layout.py'))
        self.adapter=DepthAdapter(self.model,
            lora_bound=None if config is None else config.lora_bound,
            topology=self.topology,
            gate_offset=0. if config is None else config.gate_offset,
            segment_rank=config.segment_rank if self.topology==TOPOLOGY_V3 else 0,
            segment_layout=self.prefix.segment_layout if self.topology==TOPOLOGY_V3 else None,
            prefix_trainable=self.prefix.trainable)
        self.model.mot.mot_checkpoint_mixed_attn=True
        self.model.mot.train()
        self.text_cache=TextCache(max_bytes=256*1024**2)

    def prefix_inputs(self,sample):
        observation={'task':sample['instruction'],'observation.state':sample['state']}
        for image,key in zip(sample['current_rgb'],('cam_high','cam_left_wrist','cam_right_wrist')):
            observation['observation.images.'+key]=self.resize(image.contiguous().float())
        transformed=self.transform.apply(observation,policy_eval=True)
        inputs={k:transformed[k].unsqueeze(0).to(self.model.device) for k in
                ('images','img_masks','lang_tokens','lang_masks','image_grid_thw')}
        inputs['images']=inputs['images'].bfloat16()
        if self.topology==TOPOLOGY_V3 and inputs['lang_tokens'].shape[1]!=self.prefix.segment_layout[0]:
            raise ValueError('Tokenized instruction width differs from the declared language block')
        return inputs

    def encode(self,sample,gen,decisions,config):
        """Prefix forward plus the frozen Star encodings for one sample.

        No longer blanket `no_grad`: under segment_residual_v3 the LingBot prefix
        is trainable and its forward must build a graph. Nothing else widens --
        the prefix keeps its own `no_grad` on every earlier topology, and all the
        frozen Star preprocessing stays inside `_encode_star`.
        """
        hidden,hidden_mask,_=self.prefix(**self.prefix_inputs(sample))
        return (hidden,hidden_mask,*self._encode_star(sample,gen,decisions,config))

    @torch.no_grad()
    def _encode_star(self,sample,gen,decisions,config):
        from prismwam.deployment.policy import PROMPT_TEMPLATE
        m=self.model;dtype=m.torch_dtype;device=m.device
        history=sample['history'][None]
        rgb=m._encode_rgb_history(history);clip=m._encode_clip(history)
        condition=m._encode_input_image_latents_tensor(sample['condition'][None].to(device=device,dtype=dtype)).to(dtype)
        clean=m._encode_video_latents(sample['depth'][None].to(device=device,dtype=dtype))
        if isinstance(clean,list):clean=torch.stack(clean)
        clean=clean.to(dtype)
        actions=((sample['actions']-self.stats.action_mean)/self.stats.action_std)[None].to(device=device,dtype=dtype)
        state=self.stats.normalize_state(sample['state'])[None].to(device=device,dtype=dtype)
        prompt=PROMPT_TEMPLATE.format(task=sample['instruction'])
        # Cache only frozen text, keyed by exact formatted prompt. Never image features.
        cached = self.text_cache.get(prompt)
        if cached is None:
            text,mask=m._resolve_inference_language_context(prompt=prompt,context=None,context_mask=None)
            cached = self.text_cache.put(prompt,(text,mask))
        text,mask=(x.to(device) for x in cached)
        context,context_mask=m._append_proprio_to_context(context=text,context_mask=mask,proprio=state)
        noise=torch.randn(rgb.shape,generator=gen).to(rgb)
        pre,cache=m._prefill_rgb(noise=noise,condition=rgb,clip_fea=clip,context=context,context_mask=context_mask)
        schedulers=(m.train_video_scheduler,m.train_action_scheduler)
        ts,noisy,targets=sample_flow(schedulers,(clean,actions),gen,config.timestep_coupling)
        valid=(latent_valid(sample['depth_valid'][None]).to(device),sample['action_valid'][None].to(device))
        if clean.shape[2]!=valid[0].shape[1]:raise ValueError('Star temporal VAE mask shape differs')
        args=dict(rgb_pre=pre,rgb_cache=cache,depth=noisy[0],depth_condition=condition,clip_fea=clip,
                  action=noisy[1],timestep_depth=ts[0],timestep_action=ts[1],context=context,context_mask=context_mask,
                  depth_context_mask=depth_text_mask(context_mask,decisions['text']),
                  depth_clip_keep=~decisions['clip'],drop_depth_rgb_edge=decisions['edge'])
        return args,targets,ts,schedulers,valid

    def set_anchor_scale(self,value):
        """Per-update multiplier on the ACTION anchor only; see s1_port.anchor_action_scale."""
        if not 0.<=float(value)<=1.:
            raise ValueError('Anchor scale must lie in [0,1]')
        self.anchor_scale=float(value)
        return self.anchor_scale

    def loss(self,encoded,report_anchor=False):
        """Weighted flow terms, plus the original-Star anchor when configured.

        parts: [depth_flow, action_flow] unweighted, then [depth_anchor, action_anchor]
        when the anchor is on or `report_anchor` asks for it (validation).

        `anchor_scale` decays the ACTION anchor and nothing else. With the prefix
        frozen the anchor was an unreachable trust region; with 4.47e9 prefix
        parameters free it becomes reachable, and the cheapest way to reach it is
        for the VLM to make its payload behave like the CLIP features Star was
        built on. The DEPTH anchor stays at full weight: under lambda_depth=0 it
        is the only constraint the depth world model has.
        """
        hidden,mask,args,targets,ts,schedulers,valid=encoded
        predictions=predict_noise(self.model,**args,vlm_payload=self.adapter.payload(hidden,mask))
        c=self.config
        loss,parts=flow_loss(predictions,targets,ts,schedulers,valid,
                             (1.,1.) if c is None else (c.lambda_depth,c.lambda_action))
        if report_anchor or (c is not None and c.uses_star_anchor):
            weights=(0.,0.) if c is None else (c.anchor_depth,c.anchor_action*self.anchor_scale)
            anchor,anchor_parts=flow_loss(predictions,self.star_reference(encoded),ts,schedulers,valid,weights)
            loss,parts=loss+anchor,[*parts,*anchor_parts]
        return loss,parts

    @torch.no_grad()
    def star_reference(self,encoded):
        """Original Star's velocity predictions on the same noisy inputs and timesteps.

        No VLM payload runs the upstream cross-attention arithmetic, and the
        train-only depth dropouts are omitted: the reference is Star as deployed.
        """
        args={k:v for k,v in encoded[2].items() if k not in ('depth_context_mask','depth_clip_keep','drop_depth_rgb_edge')}
        return tuple(x.detach() for x in predict_noise(self.model,**args))
