"""Explicit historical identities; no GPU, network or implicit asset lookup."""
import argparse
import hashlib
import json
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
PROJECTION_RUN = 'e75461d2d31c40319099263b3a7d6586'
V2_RUN = '3ce2917da08e4796a0cea9ba693bdb2e'
PROJECTION_STATE = '797ce6f7c19a713cdced2364026c0d57eef0549d6f7773b21150086957a5280d'
PROJECTION_FILE = '44ff29e1ef4c6858ef4447cd768b0f9eb0d225e7cd0a73073df4bae59afa117e'
V2_MANIFEST = 'd85d13a059106de1d342d708230cfd9983a2ffaec868240bc291e5ca7a8b3a63'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def check_prefix(manifest):
    identity = json.loads((CODE/'assets/prism_fusion/prefix10500.identity.json').read_text())
    fields = identity['tensor_identity_fields']
    rows = sorted([{k: row[k] for k in fields} for row in manifest['retained']], key=lambda r: r['key'])
    actual = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if len(rows) != identity['retained_count'] or actual != identity['tensor_identity_sha256']:
        raise ValueError('Not the verified team10500 prefix tensor identity')
    return actual


def check_initializer(payload, stage, mode='historical', expected_run=None):
    if stage not in ('v2', 'v3') or mode not in ('historical', 'method'):
        raise ValueError('Unknown initialization stage/mode')
    if stage == 'v2' and (mode != 'historical' or expected_run is not None):
        raise ValueError('Historical projection accepts only its pinned original asset')
    source = payload['source']
    topology, step, run = ('lora_residual_v1', 500, PROJECTION_RUN) if stage == 'v2' else ('convex_replace_v2', 405, V2_RUN)
    source_topology = source.get('topology', source['config'].get('topology', 'lora_residual_v1'))
    if source['step'] != step or source_topology != topology:
        raise ValueError(f'Wrong initialization checkpoint/topology; expected checkpoint{step}')
    if mode == 'historical':
        if source['run_id'] != run:
            raise ValueError('Wrong historical source run')
        if stage == 'v2' and source['state_sha256'] != PROJECTION_STATE:
            raise ValueError('Wrong historical projection checkpoint500 state')
        if stage == 'v3' and source['checkpoint_manifest_sha256'] != V2_MANIFEST:
            raise ValueError('Wrong historical V2 checkpoint405 manifest')
    elif not expected_run or source['run_id'] != expected_run:
        raise ValueError('Method reproduction requires the explicit source run ID')
    if stage == 'v3':
        expected_config = json.loads((CODE/'configs/prism_fusion/v2.json').read_text())
        defaults = {'lambda_action': 1., 'anchor_depth': 0., 'prefix_trainable': False}
        for key, value in expected_config.items():
            if source['config'].get(key, defaults.get(key)) != value:
                raise ValueError('Source scientific config differs: ' + key)
    expected = {'projection.weight', 'projection.bias'}
    if stage == 'v3':
        expected |= {f'layers.{i}.gate' for i in range(40)}
    # The original historical projection file uses `projection`; newer regrafts use
    # `tensors`. Both carry the same FP32 data, and the worker supports both.
    if 'projection' in payload and 'tensors' in payload:
        raise ValueError('Ambiguous initializer tensor containers')
    tensors = payload.get('tensors', payload.get('projection', {}))
    if set(tensors) != expected:
        raise ValueError('Incomplete inherited tensor set')
    return {'mode': mode, 'source_run': source['run_id'], 'source_step': step,
            'inherited_tensors': len(expected), 'exact_trajectory_verified': False}


def check_initializer_file(path, stage, mode='historical', expected_run=None):
    # Pin the actual bytes, not just self-reported run/state metadata. A source
    # training framework or its configuration is unnecessary for this asset.
    if stage == 'v2' and digest(path) != PROJECTION_FILE:
        raise ValueError('Historical projection file SHA256 mismatch')
    import torch
    payload = torch.load(path, map_location='cpu', weights_only=True)
    return check_initializer(payload, stage, mode, expected_run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('initializer')
    a.add_argument('--path', required=True)
    a.add_argument('--stage', choices=('v2', 'v3'), required=True)
    a.add_argument('--mode', choices=('historical', 'method'), default='historical')
    a.add_argument('--expected-source-run')
    args = p.parse_args()
    print(json.dumps(check_initializer_file(args.path, args.stage, args.mode, args.expected_source_run)))


if __name__ == '__main__':
    main()
