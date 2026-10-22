"""Deterministic per-sample branch and independent conditional gates.

Keys match the dataset's seed/epoch/global-frame augmentation clock. Separate
hash streams ensure that changing one probability cannot change another gate.
No process-global RNG is consumed; worker prefetch and resume keep the gates.
"""
import hashlib


def sample_gates(mixture, seed, epoch, index):
    def uniform(stream):
        key = f'{int(seed)}:{int(epoch)}:{int(index)}:input-mixture:{stream}'
        bits = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')
        return (bits >> 11) / (1 << 53)

    branch = uniform('branch') >= mixture['clean_p']
    return (branch,) + tuple(
        branch and uniform(name) < mixture[name + '_p']
        for name in ('v6', 'state', 'visual_mask', 'visual_noise')
    )
