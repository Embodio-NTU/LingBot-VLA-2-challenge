"""Minimal architecture/base checks retained from tool commit bd0e958.

Only helpers needed by the V3 compact exporter; no legacy exporter, policy,
evaluation runner, network transport or predecessor training entry point.
"""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch
import torch
from full_checkpoint import FullCheckpoint, digest, relative_file, require
BASE_HASH = 'e7341433e5803024862260a52f072d3ab6af6b0e142bb712ac1bbc9f118b2ea3'
BASE_RUN = 'e75461d2d31c40319099263b3a7d6586'


def active_inventory(prefix_manifest):
    return {'prefix.flow.' + row['key'].removeprefix('model.'): row['shape']
            for row in prefix_manifest['retained']
            if not row['key'].startswith('model.input_perturbation.')}


def shapes():
    return {'projection.weight': (1280, 2560), 'projection.bias': (1280,),
            **{f'layers.{i}.gate': () for i in range(40)}}


def frozen_base(root):
    require(root is not None and not Path(root).is_symlink(), 'Explicit nonsymlink frozen base required')
    root = Path(root).resolve()
    require(digest(relative_file(root, 'manifest.json')) == BASE_HASH,
            'Unsupported frozen base; do not use full-VLM600 or an old-run bridge as v2')
    return FullCheckpoint(root, expected_run_id=BASE_RUN, expected_step=500)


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
