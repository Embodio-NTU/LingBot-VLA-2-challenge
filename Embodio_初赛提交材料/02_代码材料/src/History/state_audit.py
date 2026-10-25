"""Deterministic fingerprints for trusted training state, without consuming RNG."""
import hashlib
import json
import numpy as np
import torch
from PIL import Image


def fingerprint(value):
    digest = hashlib.sha256()

    def update(x):
        if isinstance(x, torch.Tensor):
            if hasattr(x, 'to_local'):
                x = x.to_local()
            x = x.detach().cpu().contiguous()
            digest.update(f'torch:{x.dtype}:{tuple(x.shape)}'.encode())
            digest.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, Image.Image):
            digest.update(f'PIL:{x.mode}:{x.size}'.encode())
            digest.update(x.tobytes())
        elif isinstance(x, np.ndarray):
            digest.update(f'numpy:{x.dtype}:{x.shape}'.encode())
            digest.update(x.tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=repr):
                update(key)
                update(x[key])
        elif isinstance(x, (list, tuple)):
            digest.update(type(x).__name__.encode())
            for item in x:
                update(item)
        else:
            digest.update(json.dumps(x, sort_keys=True, default=str).encode())
        digest.update(b'\0')

    update(value)
    return digest.hexdigest()


def assert_same(expected, actual, name):
    before, after = fingerprint(expected), fingerprint(actual)
    if before != after:
        raise ValueError(f'STRICT_RESTORE_CONTENT_MISMATCH: {name} {before} != {after}')
    return before
