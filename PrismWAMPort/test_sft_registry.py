"""Actual released Star classes on meta: no weights, no GPUs, no dummy architecture."""
import json
from types import SimpleNamespace
import torch
from torch import nn
from prismwam.models.prismwam_star.model import PrismWAMStar, I2VExpert, ActionDiT, ACTION_DIT_CONFIG, MoT
from adapter import DepthAdapter
from sft_runtime import fixed_reference, trainable_plan, BLOCKS


def main():
    with torch.device('meta'):
        rgb=I2VExpert(num_condition_frames=2); depth=I2VExpert(num_condition_frames=1)
        depth.blocks=rgb.blocks
        action=ActionDiT(**ACTION_DIT_CONFIG)
        mot=MoT({'rgb':rgb,'video':depth,'action':action})
        mot.to(dtype=torch.bfloat16)
    # Frozen encoders are placeholders only; the complete real policy core
    # and every audited trainable module use their released constructors.
    model=PrismWAMStar(rgb_expert=rgb,rgb_vae=nn.Linear(1,1),clip_encoder=nn.Linear(1,1),
        video_expert=depth,action_expert=action,mot=mot,vae=nn.Linear(1,1),
        text_dim=4096,proprio_dim=14,device='meta',torch_dtype=torch.bfloat16)
    model.requires_grad_(False)
    adapter=DepthAdapter(model,lora_bound=1.)
    reference=fixed_reference(model)
    runtime=SimpleNamespace(model=model,adapter=adapter,reference=reference,prefix=nn.Linear(1,1).requires_grad_(False))
    named,groups=trainable_plan(runtime)
    model.mot.train();reference.mot.eval()
    assert model.mot.training and model.action_expert.training and model.video_expert.training and model.rgb_expert.training
    assert all(not module.training for module in reference.modules())
    assert model.rgb_expert.blocks is model.video_expert.blocks
    assert reference.rgb_expert.blocks is reference.video_expert.blocks
    assert reference.mot.mixtures['action'] is reference.action_expert
    assert reference.mot.mixtures['video'] is reference.video_expert
    assert reference.mot.mixtures['rgb'] is reference.rgb_expert
    assert reference.dit is reference.mot and model.dit is model.mot
    assert all(not p.requires_grad for p in reference.parameters())
    assert all('vlm_' not in n and not n.endswith('theta') for n in reference.state_dict())
    assert all(not p.requires_grad for n,p in adapter.layers[39].named_parameters())
    shared={id(p) for p in model.parameters()}
    cloned=sum(p.numel() for p in reference.parameters() if id(p) not in shared)
    assert cloned==5499842318,cloned
    for i in range(40):
        student=model.video_expert.blocks[i];teacher=reference.video_expert.blocks[i]
        assert (student.self_attn.q.weight is teacher.self_attn.q.weight)==(i not in BLOCKS)
    counts={g:sum(p.numel() for n,p in named.items() if groups[n]==g) for g in sorted(set(groups.values()))}
    print(json.dumps({'status':'PASS_ACTUAL_STAR_META_REGISTRY','groups':counts,'trainable':sum(counts.values()),
                      'cloned_reference_parameters':cloned,'shared_rgb_depth_preserved':True,
                      'reference_trainable_aliases':0,'inactive_adapter39_frozen':True}),flush=True)


if __name__=='__main__':main()
