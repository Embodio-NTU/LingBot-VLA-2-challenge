"""Optional target-history v2 bridge using a pinned History package snapshot."""
import json
from pathlib import Path

import torch

from RTC.runtime import sha


def load_memory(checkpoint_dir, enabled):
    from History.evaluation.runtime import SessionMemory
    from History.memory import HistoryEncoder

    root = Path(checkpoint_dir).resolve()
    proof = json.loads((root / 'VERIFIED.json').read_text())
    encoder = None
    metadata = dict(history_kind=None, history_weights_sha256=None,
                    history_norm_sha256=None, history_updates=None,
                    moe_backend='original', history_protocol=True)
    if enabled:
        if sha(root / 'history.pt') != proof['history']['sha256']:
            raise ValueError('History export hash mismatch')
        saved = torch.load(root / 'history.pt', map_location='cpu', weights_only=False)
        if saved['kind'] != 'target_v2' or saved['updates'] != proof['step'] - saved.get('bootstrap_step', 8000):
            raise ValueError('Unexpected history kind or checkpoint step')
        if saved['normalization_sha256'] != proof['history']['normalization_sha256']:
            raise ValueError('History normalization proof mismatch')
        encoder = HistoryEncoder(kind=saved['kind'], kinematics=saved['kinematics'],
                                 bounded_gates=saved.get('bounded_gates', False)).cuda().eval()
        encoder.load_state_dict(saved['encoder'], strict=True)
        encoder.requires_grad_(False)
        if not all(torch.isfinite(value).all() for value in encoder.state_dict().values()):
            raise ValueError('Nonfinite history encoder')
        metadata.update(history_kind=encoder.kind, history_spec=encoder.spec,
                        history_weights_sha256=proof['history']['sha256'],
                        history_norm_sha256=saved['normalization_sha256'],
                        history_updates=saved['updates'])
    elif 'history' in proof or (root / 'history.pt').exists():
        raise ValueError('Control export unexpectedly contains history weights')

    def factory(observation):
        if observation.get('_eval_k') != 35 or observation.get('policy_seed') != 0:
            raise ValueError('History combined evaluation requires k35 and seed0')
        return SessionMemory(encoder, 'normal', 35, 0)

    return factory, metadata
