"""Exercise the real deployment FeatureTransform and frozen norm, CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
import yaml

from RTC.chunks import ActionCodec, ChunkState, crossfade, align_remaining


def main(a):
    sys.path.insert(0, a.source)
    from lingbotvla.data.vla_data.utils import FeatureTransform
    from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
    config = yaml.safe_load((Path(a.deployment)/'configs/inference.yaml').read_text())
    norm = Path(a.deployment)/'configs/robotwin_norm.json'
    model = LingbotVLAV2Config(**(config['model'] | config['train']))
    transform = FeatureTransform(str(Path(a.deployment)/'configs/robot_configs/robotwin.yaml'),
                                 SimpleNamespace(**config['data']), model, None,
                                 disabled_image_features=True, norm_stats_path=str(norm))
    codec = ActionCodec(transform, hashlib.sha256(norm.read_bytes()).hexdigest())
    assert codec.active_mask.nonzero().flatten().tolist() == list(range(12))+[28, 29]
    # Nonzero padding is deliberately discarded by the real inverse transform;
    # the contract covers the 14 actions actually exposed to the executor.
    z = torch.randn(50, 55, generator=torch.Generator().manual_seed(37))
    state = torch.zeros(model.max_state_dim)
    state_mask = torch.zeros(model.max_state_dim, dtype=torch.bool)
    state_mask[codec.active_mask.nonzero().flatten()] = True
    item = dict(actions=z, state=state, action_joint_mask=codec.active_mask,
                state_joint_mask=state_mask)
    result = transform.unapply(item)
    physical = np.asarray(result[codec.key], dtype=np.float32)
    restored = codec.normalize(physical)
    error = (restored[:, codec.active_mask]-z[:, codec.active_mask]).abs()
    assert float(error.max()) < 2e-6, float(error.max())
    old, length = align_remaining(restored, 20)
    fused = crossfade(z, old, length, codec.active_mask)
    physical_fused = np.asarray(transform.unapply(dict(item, actions=fused))[codec.key], dtype=np.float32)
    cached = ChunkState(codec)
    cached.issue(physical_fused)
    fused_error = (cached.previous[:, codec.active_mask]-fused[:, codec.active_mask]).abs()
    assert float(fused_error.max()) < 2e-6, float(fused_error.max())
    report = dict(passed=True, active_indices=codec.active_mask.nonzero().flatten().tolist(),
                  norm_sha256=codec.norm_hash, normalized_roundtrip_max=float(error.max()),
                  fused_roundtrip_max=float(fused_error.max()), physical_shape=list(physical.shape))
    print(json.dumps(report, indent=2))
    if a.output:
        with Path(a.output).open('x') as f:
            json.dump(report, f, indent=2)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--deployment', required=True)
    p.add_argument('--output')
    main(p.parse_args())
