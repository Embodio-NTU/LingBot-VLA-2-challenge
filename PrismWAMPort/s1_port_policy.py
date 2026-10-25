"""B300 port-v2 limits and immutable calibration/source policy."""
import json
from pathlib import Path
from s1_logic import S1Config, sha256
from s1_port import TOPOLOGY_V2,TOPOLOGY_V3

ARCHITECTURE_COMMIT = '3fdee339bf517cc491117b4a688be5642e298723'


def validate_limits(config, purpose, world, updates):
    if purpose not in ('validation', 'formal'):
        raise ValueError('Explicit validation/formal purpose required')
    maximum = 4 if purpose == 'validation' else 8
    if not 1 <= world <= maximum:
        raise ValueError(f'{purpose} GPU ceiling is {maximum}')
    if config.topology not in (TOPOLOGY_V2,TOPOLOGY_V3) or config.total_updates != 600:
        raise ValueError('Require reviewed v2/v3 topology and 600-update schedule')
    if (config.lambda_action, config.lambda_depth, config.anchor_action, config.anchor_depth) != (1., 0., .5, .5):
        raise ValueError('Reviewed action/depth velocity-MSE objective differs')
    if not 5 <= updates <= (10 if purpose == 'validation' else 600) or updates % 5:
        raise ValueError('Validation is bounded to ten updates; formal endpoint at most600')
    if config.topology==TOPOLOGY_V3:
        if (config.segment_rank,config.prefix_trainable,config.gate_initial,config.gate_target,
            config.anchor_action_final,config.anchor_hold_updates,config.prefix_lr_scale,
            config.prefix_weight_decay)!=(8,True,.9,.9,.1,150,.1,0.):
            raise ValueError('Requested v3 architecture/objective differs')
        if config.checkpoint_every!=(5 if purpose=='validation' else 25):
            raise ValueError('V3 acceptance saves every5; formal follows upstream every25')


def make_policy(config_path, manifest, prefix, calibration, purpose, world, updates):
    config = S1Config(**json.loads(Path(config_path).read_text()))
    validate_limits(config, purpose, world, updates)
    receipt = Path(calibration)
    if not receipt.is_file():
        raise ValueError('Original calibration completion receipt required')
    root = Path(__file__).parent
    return {'format': 'b300_port_v2_policy_v1' if config.topology==TOPOLOGY_V2 else 'b300_port_v3_policy_v1',
            'architecture_commit': ARCHITECTURE_COMMIT if config.topology==TOPOLOGY_V2 else 'f93bb658ceb4e342f510e113f382779f0e29918c',
            **({'topology':config.topology} if config.topology==TOPOLOGY_V3 else {}),
            'purpose': purpose, 'maximum_gpus': 4 if purpose == 'validation' else 8,
            'global_batch': 1024, 'schedule_updates': 600,
            'objective': ('action_flow1_depth_flow0_action_velocity_mse0.5_depth_velocity_mse0.5' if config.topology==TOPOLOGY_V2 else
                          'action_flow1_depth_flow0_depth_velocity_mse0.5_action_velocity_mse0.5_hold150_cosine_to0.1'),
            'config_sha256': sha256(config_path), 'manifest_sha256': sha256(manifest),
            'prefix_manifest_sha256': sha256(Path(prefix) / 'manifest.json'),
            'calibration_receipt': str(receipt.resolve()), 'calibration_receipt_sha256': sha256(receipt),
            'source_sha256': {p.name: sha256(p) for p in sorted(root.glob('*.py'))}}
