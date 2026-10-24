"""B300 port-v2 limits and immutable calibration/source policy."""
import json
from pathlib import Path
from s1_logic import S1Config, sha256
from s1_port import TOPOLOGY_V2

ARCHITECTURE_COMMIT = '3fdee339bf517cc491117b4a688be5642e298723'


def validate_limits(config, purpose, world, updates):
    if purpose not in ('validation', 'formal'):
        raise ValueError('Explicit validation/formal purpose required')
    maximum = 4 if purpose == 'validation' else 8
    if not 1 <= world <= maximum:
        raise ValueError(f'{purpose} GPU ceiling is {maximum}')
    if config.topology != TOPOLOGY_V2 or config.total_updates != 600:
        raise ValueError('Require reviewed v2 topology and 600-update schedule')
    if (config.lambda_action, config.lambda_depth, config.anchor_action, config.anchor_depth) != (1., 0., .5, .5):
        raise ValueError('Reviewed action/depth velocity-MSE objective differs')
    if not 5 <= updates <= (10 if purpose == 'validation' else 600) or updates % 5:
        raise ValueError('Validation is bounded to ten updates; formal endpoint at most600')


def make_policy(config_path, manifest, prefix, calibration, purpose, world, updates):
    config = S1Config(**json.loads(Path(config_path).read_text()))
    validate_limits(config, purpose, world, updates)
    receipt = Path(calibration)
    if not receipt.is_file():
        raise ValueError('Original calibration completion receipt required')
    root = Path(__file__).parent
    return {'format': 'b300_port_v2_policy_v1', 'architecture_commit': ARCHITECTURE_COMMIT,
            'purpose': purpose, 'maximum_gpus': 4 if purpose == 'validation' else 8,
            'global_batch': 1024, 'schedule_updates': 600,
            'objective': 'action_flow1_depth_flow0_action_velocity_mse0.5_depth_velocity_mse0.5',
            'config_sha256': sha256(config_path), 'manifest_sha256': sha256(manifest),
            'prefix_manifest_sha256': sha256(Path(prefix) / 'manifest.json'),
            'calibration_receipt': str(receipt.resolve()), 'calibration_receipt_sha256': sha256(receipt),
            'source_sha256': {p.name: sha256(p) for p in sorted(root.glob('*.py'))}}
