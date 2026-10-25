"""Offline full-checkpoint construction and explicit GT-depth policy.

No original weight files are opened. Model constructors are local and receive
strictly checked safetensors states. Non-persistent rotary/scale buffers are
recreated from the packaged, pinned implementation and saved latent statistics.
"""
import argparse
import ast
from contextlib import nullcontext
import inspect
import importlib.util
import json
import os
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

import torch

from full_checkpoint import FullCheckpoint, read_json, require


def bootstrap(bundle):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    root = bundle.root
    sys.path[:0] = [str(root / 'code/PrismWAMPort'), str(root / 'code/PrismWAM/src')]
    # The only usable runtime paths live under this relocated package.
    os.environ['PRISMWAM_WEIGHTS_ROOT'] = str(root / 'assets/weights')
    from prismwam.models.wan22.helpers.io import ModelConfig
    def forbidden_download(*args, **kwargs):
        raise RuntimeError('Full checkpoint must never invoke a weight resolver/download')
    ModelConfig.download_if_necessary = forbidden_download
    for module in ('prismwam', 'adapter', 'prefix'):
        existing = sys.modules.get(module)
        if existing and getattr(existing, '__file__', None):
            require(Path(existing.__file__).resolve().is_relative_to(root), 'Foreign runtime module: ' + module)


def prefix_blueprint(bundle, package, device):
    # The aggregate ops initializer imports training-only grouped GEMM and
    # probes CUDA at import time. The retained dense VLM never calls it. Expose
    # the real package path and import actual requested submodules directly,
    # as prefix.import_source already does for the unused dataset initializer.
    ops_path = str(package / 'training-source/lingbotvla/ops')
    if 'lingbotvla.ops' not in sys.modules:
        ops = ModuleType('lingbotvla.ops')
        ops.__path__ = [ops_path]
        sys.modules['lingbotvla.ops'] = ops
    else:
        require(list(sys.modules['lingbotvla.ops'].__path__) == [ops_path], 'Foreign LingBot ops package')
    from prefix import import_source, FrozenPrefix
    _, Config, _ = import_source(package)
    cfg = Config.from_pretrained(str(package / 'model_assets'), local_files_only=True)
    cfg.tokenizer_path = str(package / 'tokenizer')
    cfg.use_cache, cfg.use_compile = True, False
    from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import LingbotVlaV2Policy
    from transformers import PreTrainedModel
    def meta_only_attention_config(self, attention=None, *args, **kwargs):
        require(torch.get_default_device().type == 'meta', 'CPU availability exemption is meta-construction-only')
        return attention or 'eager'
    # Transformers refuses even meta construction of an FA2-configured model
    # without a GPU. Exempt only that availability probe for CPU architecture
    # checks/kernel imports; retain the exact FA2 configuration and perform no forward. GPU
    # loading always runs the original dispatch checks unchanged.
    probe = patch.object(PreTrainedModel, '_check_and_adjust_attn_implementation', meta_only_attention_config) \
        if torch.device(device).type == 'cpu' else nullcontext()
    with torch.device('meta'), probe:
        reference = LingbotVlaV2Policy(cfg, eval=True).model
    return reference


def load_prefix(bundle, package, device):
    from prefix import FrozenPrefix
    reference = prefix_blueprint(bundle, package, device)
    original = read_json(bundle.root / 'provenance/prefix_manifest.json')
    expected = reference.state_dict()
    all_keys = {x['key'].removeprefix('model.') for group in ('retained', 'excluded') for x in original[group]}
    require(set(expected) == all_keys, 'Prefix full architecture differs from recorded export')
    for group in ('retained', 'excluded'):
        for item in original[group]:
            require(list(expected[item['key'].removeprefix('model.')].shape) == item['shape'], 'Prefix source shape differs')
    retained = {'flow.' + x['key'].removeprefix('model.') for x in original['retained']}
    require(bundle.names('prefix') == retained, 'Missing/extra retained prefix tensor')
    state = {}
    for key in sorted(retained):
        tensor = bundle.tensor('prefix.' + key)
        require(tensor.dtype == torch.bfloat16 and tensor.shape == expected[key.removeprefix('flow.')].shape,
                'Prefix shape/dtype mismatch: ' + key)
        state[key.removeprefix('flow.')] = tensor.to(device)
    result = reference.load_state_dict(state, strict=False, assign=True)
    excluded = {x['key'].removeprefix('model.') for x in original['excluded']}
    require(set(result.missing_keys) == excluded and not result.unexpected_keys, 'Unexpected prefix load omissions')
    require({k for k, v in reference.state_dict().items() if v.is_meta} == excluded, 'Unexpected meta prefix tensors')
    qwen = reference.qwenvl_with_expert.qwenvl.model
    old = qwen.visual.rotary_pos_emb
    qwen.visual.rotary_pos_emb = type(old)(old.inv_freq.numel() * 2).to(device=device, dtype=torch.bfloat16)
    old = qwen.language_model.rotary_emb
    qwen.language_model.rotary_emb = type(old)(qwen.language_model.config, device=device).to(dtype=torch.bfloat16)
    reference.eval().requires_grad_(False)
    return FrozenPrefix(reference, optimize_patch=True)


def load_star(bundle, device):
    from prismwam.models.prismwam_star.model import (PrismWAMStar, I2VExpert, ActionDiT, MoT,
        ACTION_DIT_CONFIG, expand_shared_blocks, precompute_freqs_cis, precompute_freqs_cis_3d)
    from prismwam.models.prismwam_star.clip import CLIPImageEncoder
    from prismwam.models.wan22.wan_video_vae import WanVideoVAE, WanDepthVAE16
    from prismwam.models.wan22.wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer
    from prismwam.models.wan22.helpers.loader import _depth_latent_scale_from_state
    with torch.device('meta'):
        rgb = I2VExpert(num_condition_frames=2)
        depth = I2VExpert(num_condition_frames=1)
        action = ActionDiT(**ACTION_DIT_CONFIG)
        depth.blocks = rgb.blocks
        mot = MoT({'rgb': rgb, 'video': depth, 'action': action}, mot_checkpoint_mixed_attn=False)
        clip = CLIPImageEncoder()
        text = WanTextEncoder()
    bundle.load_module(mot, 'star.mot', device=device, dtype=torch.bfloat16, aliases=expand_shared_blocks)
    require(rgb.blocks is depth.blocks, 'Shared Star block identity lost')
    rgb.freqs = precompute_freqs_cis_3d(rgb.attn_head_dim)
    depth.freqs = precompute_freqs_cis_3d(depth.attn_head_dim)
    action.freqs = precompute_freqs_cis(action.attn_head_dim, end=1024)
    bundle.load_module(clip, 'clip', device=device, dtype=torch.float16)
    bundle.load_module(text, 't5', device=device, dtype=torch.bfloat16)
    # VAE constructors also initialize unregistered latent scale tensors. Those
    # small deterministic values must be real CPU values, not meta placeholders.
    # Construct network on meta, then restore explicit scale attributes below.
    with torch.device('meta'):
        rgb_vae = WanVideoVAE()
        depth_vae = WanDepthVAE16()
    bundle.load_module(rgb_vae, 'rgb_vae', device=device, dtype=torch.float32)
    # The RGB constants are defined by the pinned class, independent of weights.
    # Use a CPU default-device override for just its constructor constants via
    # reading the same canonical constants exposed by the implementation.
    constants = {}
    tree = ast.parse(textwrap.dedent(inspect.getsource(WanVideoVAE.__init__)))
    for node in tree.body[0].body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('mean', 'std'):
                constants[node.targets[0].id] = torch.tensor(ast.literal_eval(node.value), dtype=torch.float32)
    require(set(constants) == {'mean', 'std'} and all(v.shape == (16,) for v in constants.values()),
            'Pinned RGB VAE constants changed')
    rgb_vae.mean, rgb_vae.std = constants['mean'], constants['std']
    rgb_vae.scale = [rgb_vae.mean, 1. / rgb_vae.std]
    depth_state = bundle.state('depth_vae')
    mean, std = _depth_latent_scale_from_state(depth_state, z_dim=16, require_latent_stats=True)
    stats = {'latent_mean', 'latent_std', 'latent_stats_ready'}
    model_state = {k: v for k, v in depth_state.items() if k not in stats}
    require(set(model_state) == set(depth_vae.state_dict()), 'Depth VAE keys differ')
    for k, t in model_state.items():
        require(t.dtype == torch.bfloat16 and t.shape == depth_vae.state_dict()[k].shape, 'Depth VAE shape/dtype differs')
    depth_vae.load_state_dict({k: v.to(device) for k, v in model_state.items()}, strict=True, assign=True)
    depth_vae.mean, depth_vae.std = mean, std
    depth_vae.scale = [mean, 1. / std]
    tokenizer = HuggingfaceTokenizer(name=str(bundle.root / 'assets/weights/Wan-AI/Wan2.2-TI2V-5B/google/umt5-xxl'),
                                    seq_len=128, clean='whitespace')
    model = PrismWAMStar(rgb_expert=rgb, rgb_vae=rgb_vae, clip_encoder=clip,
                        video_expert=depth, action_expert=action, mot=mot, vae=depth_vae,
                        text_encoder=text, tokenizer=tokenizer, text_dim=4096, proprio_dim=14,
                        device=str(device), torch_dtype=torch.bfloat16)
    bundle.load_module(model.proprio_encoder, 'star.proprio_encoder', device=device, dtype=torch.bfloat16)
    return model.eval().requires_grad_(False)


def load_bridge(bundle, model):
    from adapter import DepthAdapter
    from export_full_checkpoint import bridge_shapes
    adapter = DepthAdapter(model, lora_bound=1.)
    parameters = dict(adapter.named_parameters())
    require(bundle.names('bridge') == set(bridge_shapes()), 'Bridge inventory mismatch')
    with torch.no_grad():
        for name in sorted(bundle.names('bridge')):
            value, target = bundle.tensor('bridge.' + name), parameters[name]
            require(value.shape == target.shape and value.dtype == target.dtype, 'Bridge runtime shape/dtype mismatch')
            target.copy_(value)
    return adapter.eval().requires_grad_(False)


def load_components(bundle, device):
    segment = hasattr(bundle, 'segment_manifest')
    frozen = bundle.base if hasattr(bundle, 'convex_manifest') or segment else bundle
    bootstrap(frozen)
    if segment:
        from segment_checkpoint import install_runtime
        install_runtime(bundle.pack_root / 'code', frozen)
    package = frozen.root / 'assets/formal-10500-utils'
    prefix = load_prefix(bundle if segment else frozen, package, device)
    model = load_star(frozen, device)
    if segment:
        from segment_checkpoint import load_bridge as load_segment_bridge
        adapter = load_segment_bridge(bundle, model, prefix)
    elif hasattr(bundle, 'convex_manifest'):
        from convex_checkpoint import load_bridge as load_convex_bridge
        adapter = load_convex_bridge(bundle, model)
    else:
        adapter = load_bridge(bundle, model)
    from s1_wan_patch import install_frozen_wan_patch
    from s1_vae_layout import install_vae_channels_last
    install_frozen_wan_patch(model)
    install_vae_channels_last(model.vae, enabled=True)
    model.mot.mot_checkpoint_mixed_attn = False
    for component in (prefix, model, adapter):
        require(not any(p.is_meta or p.requires_grad for p in component.parameters()), 'Unloaded/trainable inference parameter')
        require(not any(b.is_meta for b in component.buffers()), 'Meta inference buffer')
    required_components = {'prefix', 'star', 'bridge', 't5', 'clip', 'rgb_vae', 'depth_vae', 'stats'}
    require({k.split('.', 1)[0] for k in frozen.manifest['tensors']} == required_components, 'Unused/missing inference component')
    return prefix, model, adapter


def preprocessing(bundle):
    import yaml
    from torchvision.transforms import Resize
    from prefix import import_source
    from prismwam.deployment.policy import ActionStatistics
    package = bundle.root / 'assets/formal-10500-utils'
    _, Config, _ = import_source(package)
    from lingbotvla.data.vla_data.utils import FeatureTransform
    from lingbotvla.models import build_processor
    cfg = Config.from_pretrained(str(package / 'model_assets'), local_files_only=True)
    cfg.tokenizer_path = str(package / 'tokenizer')
    data = SimpleNamespace(**yaml.safe_load((package / 'run/lingbotvla_cli.original.yaml').read_text())['data'])
    transform = FeatureTransform(str(package / 'run/robot_configs/robotwin.yaml'), data, cfg,
        build_processor(str(package / 'model_assets')), chunk_size=cfg.chunk_size,
        norm_stats_path=str(package / 'training-repo/Training/data/normalization.json'))
    runtime = read_json(bundle.root / 'runtime.json')
    require(runtime['lora_bound'] == 1., 'Unexpected packaged adapter bound')
    require(bundle.names('stats') == {'mean', 'std'}, 'Action statistics inventory differs')
    stats = ActionStatistics(dict(runtime['stats_metadata'], **bundle.state('stats')), 14)
    return transform, Resize((data.img_size, data.img_size)), stats


def load_policy(checkpoint, *, expected_run_id, expected_step, depth_mode, device='cuda:0', frozen_base=None):
    require(depth_mode in ('gt', 'cached_calibrated_fixture'),
            'Online predicted depth is blocked pending camera-pose metadata integration; no fallback')
    depth_source = 'simulator_ground_truth' if depth_mode == 'gt' else 'offline_cached_calibrated_teacher_fixture'
    device = torch.device(device)
    require(device.type == 'cuda', 'Policy rollout requires an explicitly allocated GPU')
    free, total = torch.cuda.mem_get_info(device)
    require(free >= 72 * 1024**3, 'Historical full-policy guard requires >=72 GiB free; no implicit offload')
    from checkpoint_tearer import open_inference_checkpoint
    bundle = open_inference_checkpoint(checkpoint, expected_run_id=expected_run_id,
                                       expected_step=expected_step, frozen_base=frozen_base)
    prefix, model, adapter = load_components(bundle, device)
    # Reuse the exact GT observation/prediction arithmetic, without invoking the
    # old external-file constructor or any expert feasibility runner.
    path = bundle.root / 'code/PrismWAMPort/evaluation/c2r500_gt/s1_eval_policy.py'
    spec = importlib.util.spec_from_file_location('_full_gt_arithmetic', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = module.S1EvalPolicy.__new__(module.S1EvalPolicy)
    policy.device, policy.prefix, policy.model, policy.adapter = device, prefix, model, adapter
    # Keep embedded, hash-validated runtime text alive for the policy lifetime.
    if hasattr(bundle, '_assets_owner'):
        policy._checkpoint_assets = bundle._assets_owner
    from s1_runtime import S1Runtime
    policy.transform, policy.resize, policy.stats = preprocessing(bundle)
    policy.history = module.ObservationHistory()
    policy._prefix_inputs = S1Runtime.prefix_inputs.__get__(policy)
    storage = getattr(bundle, 'standalone_manifest', bundle.manifest)
    policy.receipt = dict(status='FULL_LOADED_NOT_ROLLOUT_VERIFIED', run_id=expected_run_id, step=expected_step,
                          depth_source=depth_source, weights_sha256=storage['files']['model.safetensors']['sha256'],
                          gpu_total_bytes=total, shared_rgb_depth_blocks=model.rgb_expert.blocks is model.video_expert.blocks,
                          expert_attempts=0, policy_episodes=0, package_format=bundle.manifest['format'],
                          frozen_base_manifest_sha256=bundle.manifest.get('frozen_base_manifest_sha256'))
    if hasattr(bundle, 'convex_manifest') or hasattr(bundle, 'segment_manifest'):
        policy.receipt.update(saved_inference=bundle.manifest['inference'],
                              effective_gains=adapter.effective_gains(),
                              prefix_source='trained_v3' if hasattr(bundle, 'segment_manifest') else 'original_frozen_10500',
                              legacy_bridge_used=False)
    if hasattr(bundle, 'segment_manifest'):
        policy.receipt['segment_layout'] = bundle.manifest['segment_layout']
        original_inputs = policy._prefix_inputs
        def segment_inputs(sample):
            inputs = original_inputs(sample)
            require(inputs['lang_tokens'].shape[-1] == adapter.segment_layout[0], 'V3 instruction width differs')
            return inputs
        policy._prefix_inputs = segment_inputs
    policy.reset()
    if depth_mode == 'cached_calibrated_fixture':
        # Offline sensitivity consumes already calibrated, hash-bound fixture
        # depth. This does not implement or claim online calibrated prediction.
        original_predict = policy.predict
        def predict_cached(seed=0):
            action, metric = original_predict(seed=seed)
            metric['depth_source'] = depth_source
            return action, metric
        policy.predict = predict_cached
    return policy


def main():
    p = argparse.ArgumentParser(description='CPU strict full-checkpoint architecture reload; no inference or simulator')
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--expected-run-id', required=True)
    p.add_argument('--expected-step', type=int, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--frozen-base', type=Path, help='Required full parent500 package for VLM-only exports')
    a = p.parse_args()
    torch.set_num_threads(2)
    from checkpoint_tearer import open_inference_checkpoint
    bundle = open_inference_checkpoint(a.checkpoint, expected_run_id=a.expected_run_id,
                                       expected_step=a.expected_step, frozen_base=a.frozen_base)
    prefix, model, adapter = load_components(bundle, 'cpu')
    preprocessing(bundle)
    from full_checkpoint import write_json
    storage = getattr(bundle, 'standalone_manifest', bundle.manifest)
    receipt = dict(status='PASS_CPU_STRICT_ARCHITECTURE_RELOAD', run_id=a.expected_run_id, step=a.expected_step,
                   shared_rgb_depth_blocks=model.rgb_expert.blocks is model.video_expert.blocks,
                   tensor_count=len(storage['tensors']), gpu_inference=False,
                   package_format=bundle.manifest['format'],
                   frozen_base_manifest_sha256=bundle.manifest.get('frozen_base_manifest_sha256'),
                   policy_episodes=0, expert_attempts=0, infrastructure_errors=0,
                   weights_sha256=storage['files']['model.safetensors']['sha256'])
    if hasattr(bundle, 'convex_manifest') or hasattr(bundle, 'segment_manifest'):
        receipt.update(saved_inference=bundle.manifest['inference'], effective_gains=adapter.effective_gains(),
                       prefix_source='trained_v3' if hasattr(bundle, 'segment_manifest') else 'original_frozen_10500',
                       legacy_bridge_used=False)
    if hasattr(bundle, 'segment_manifest'):
        receipt['segment_layout'] = bundle.manifest['segment_layout']
    write_json(a.report, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
