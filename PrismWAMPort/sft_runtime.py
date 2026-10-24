"""Plan B: joint Star SFT, immutable original-Star reference, frozen encoders."""
import copy
import torch
from torch import nn
from adapter import predict_noise, flow_loss
from s1_runtime import S1Runtime

BLOCKS = tuple(range(31, 39))
CONDITIONING = ('text_embedding', 'time_embedding', 'time_projection', 'img_emb')
EXPECTED_PARAMETERS = 5528679477


def shallow(module):
    result = copy.copy(module)
    result._modules = dict(module._modules)
    result._parameters = dict(module._parameters)
    result._buffers = dict(module._buffers)
    return result


def original_cross_attention(module):
    from prismwam.models.prismwam_star.dit import ImageTextCrossAttention
    result = shallow(module)
    result.__class__ = ImageTextCrossAttention
    for name in ('vlm_k', 'vlm_v'): result._modules.pop(name)
    result._parameters.pop('theta')
    return result


def fixed_reference(model):
    """Copy only changed base weights; share immutable encoders/base parameters."""
    ref = shallow(model)
    rgb, depth = shallow(model.rgb_expert), shallow(model.video_expert)
    blocks = []
    for i, original in enumerate(model.video_expert.blocks):
        block = shallow(original)
        block.cross_attn = original_cross_attention(original.cross_attn)
        if i in BLOCKS: block = copy.deepcopy(block).requires_grad_(False)
        blocks.append(block)
    rgb.blocks = depth.blocks = nn.ModuleList(blocks)
    for name in CONDITIONING:
        setattr(depth, name, copy.deepcopy(getattr(depth, name)).requires_grad_(False))
    action = copy.deepcopy(model.action_expert).requires_grad_(False)
    ref.rgb_expert, ref.video_expert, ref.action_expert = rgb, depth, action
    ref.proprio_encoder = copy.deepcopy(model.proprio_encoder).requires_grad_(False)
    ref.mot = shallow(model.mot)
    ref.mot.mixtures = nn.ModuleDict({'rgb': rgb, 'video': depth, 'action': action})
    ref.dit = ref.mot
    ref.eval()
    return ref


def trainable_plan(runtime):
    model, adapter = runtime.model, runtime.adapter
    named = {}; groups = {}
    def add(prefix, module, group, predicate=lambda n: True):
        for name, parameter in module.named_parameters():
            if predicate(name):
                key = prefix + '.' + name
                parameter.requires_grad_(True)
                named[key] = parameter; groups[key] = group
    model.requires_grad_(False)
    add('action_expert', model.action_expert, 'action')
    for i in BLOCKS:
        add(f'shared_blocks.{i}', model.video_expert.blocks[i], 'visual',
            lambda n: not ('.vlm_' in n or n.endswith('.theta')))
    for name in CONDITIONING:
        add('depth.' + name, getattr(model.video_expert, name), 'conditioning')
    add('proprio_encoder', model.proprio_encoder, 'conditioning')
    add('adapter.projection', adapter.projection, 'adapter')
    for i, layer in enumerate(adapter.layers):
        if i == 39: continue  # No action path; keep this adapter frozen in Plan B.
        key = f'adapter.layers.{i}.theta'
        layer.theta.requires_grad_(True); named[key] = layer.theta; groups[key] = 'adapter'
        for branch in 'kv':
            add(f'adapter.layers.{i}.vlm_{branch}', getattr(layer, 'vlm_' + branch), 'adapter')
    if len({id(p) for p in named.values()}) != len(named): raise ValueError('Duplicate shared parameter')
    if sum(p.numel() for p in named.values()) != EXPECTED_PARAMETERS: raise ValueError('Plan B parameter count differs')
    if {id(p) for p in model.parameters() if p.requires_grad} | {id(p) for p in adapter.parameters() if p.requires_grad} != {id(p) for p in named.values()}:
        raise ValueError('Unregistered trainable parameter')
    if any(p.requires_grad for p in runtime.prefix.parameters()): raise ValueError('Prefix must stay frozen')
    trainable_ids = {id(q) for q in named.values()}
    if any(id(p) in trainable_ids for p in runtime.reference.parameters()):
        raise ValueError('Reference aliases trainable student weights')
    return dict(sorted(named.items())), groups


class SFTRuntime(S1Runtime):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference = fixed_reference(self.model)
        self.named, self.groups = trainable_plan(self)
        self.model.mot.train()
        for expert in (self.model.rgb_expert, self.model.video_expert, self.model.action_expert):
            expert.use_gradient_checkpointing = True
        self.model.mot.mot_checkpoint_mixed_attn = True
        self.reference.mot.eval()
        self.model.proprio_encoder.train()
        if any(module.training for module in self.reference.modules()):
            raise ValueError('Original-Star teacher must stay in evaluation mode')
        if any(isinstance(module,nn.Dropout) and module.training and module.p>0 for module in self.model.modules()):
            raise ValueError('Unspecified stochastic dropout in SFT core')

    def encode(self, sample, gen, decisions, config):
        return self.encode_sft([sample],[gen],[decisions],config)

    def loss(self, encoded, report_anchor=False):
        return self.loss_sft(encoded)

    def encode_sft(self, samples, generators, decisions, config):
        """Reuse frozen encoding; defer RGB prefill/state projection to loss()."""
        from s1_batched import encode_batch
        saved_prefill, saved_state = self.model._prefill_rgb, self.model._append_proprio_to_context
        captured = {}
        def capture_prefill(**kwargs):
            captured['prefill'] = kwargs
            return None, None
        def capture_state(**kwargs):
            captured['state'] = kwargs
            return self.reference._append_proprio_to_context(**kwargs)
        self.model._prefill_rgb = capture_prefill
        self.model._append_proprio_to_context = capture_state
        try:
            encoded = encode_batch(self, samples, generators, decisions, config)
        finally:
            self.model._prefill_rgb, self.model._append_proprio_to_context = saved_prefill, saved_state
        return encoded, captured

    @torch.no_grad()
    def reference_predictions(self, encoded):
        (hidden, mask, args, targets, times, schedulers, valid), captured = encoded
        ref_args = {k: v for k, v in args.items() if k not in ('depth_context_mask', 'depth_clip_keep', 'drop_depth_rgb_edge')}
        pre, cache = self.reference._prefill_rgb(**captured['prefill'])
        ref_args.update(rgb_pre=pre, rgb_cache=cache)
        return tuple(x.detach() for x in predict_noise(self.reference, **ref_args))

    def student_predictions(self, encoded):
        (hidden, mask, args, targets, times, schedulers, valid), captured = encoded
        # Explicitly bypass only the inference-only no_grad decorator. Frozen
        # image/text/VAE encoding above stays detached; proprio and RGB are live.
        context, context_mask = self.model._append_proprio_to_context(**captured['state'])
        prefill = dict(captured['prefill'], context=context, context_mask=context_mask)
        pre, cache = type(self.model)._prefill_rgb.__wrapped__(self.model, **prefill)
        student = dict(args, context=context, context_mask=context_mask, rgb_pre=pre, rgb_cache=cache)
        self.gradient_paths = {'proprio_context':context.requires_grad,
                               'rgb_cache_trainable_layers':all(cache[i]['k'].requires_grad and cache[i]['v'].requires_grad for i in BLOCKS)}
        return predict_noise(self.model, **student, vlm_payload=self.adapter.payload(hidden, mask))

    def loss_sft(self, encoded):
        (_, _, _, targets, times, schedulers, valid), _ = encoded
        reference = self.reference_predictions(encoded)
        predictions = self.student_predictions(encoded)
        flow, parts = flow_loss(predictions, targets, times, schedulers, valid,
                               (self.config.lambda_depth,self.config.lambda_action))
        anchor, anchor_parts = flow_loss(predictions, reference, times, schedulers, valid,
                                        (self.config.anchor_depth,self.config.anchor_action))
        return flow + anchor, [*parts, *anchor_parts]
