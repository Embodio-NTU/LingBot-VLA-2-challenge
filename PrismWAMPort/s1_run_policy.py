"""Immutable resource and calibration deployment contract for calibrated, fresh S1 runs."""
import json
from pathlib import Path
from s1_logic import S1Config, sha256

HARD_MAX_GPUS = 8
VALIDATION_MAX_GPUS = 4
OBJECTIVE = 'action_flow_plus_frozen_star_velocity_mse'


def validate_policy(path, manifest, config_path, prefix_export, *, updates, world):
    policy = json.loads(Path(path).read_text())
    if policy.get('format') != 's1_calibrated_fresh_v1':
        raise ValueError('Explicit calibrated fresh-run policy required')
    purpose = policy.get('purpose')
    if purpose not in ('validation', 'formal'):
        raise ValueError('Run policy must distinguish validation from formal training')
    ceiling = VALIDATION_MAX_GPUS if purpose == 'validation' else HARD_MAX_GPUS
    if not 1 <= world <= policy['max_gpus'] <= ceiling:
        raise ValueError('Validation permits <=4 GPUs; formal training permits <=8 GPUs')
    if policy['global_batch'] != 1024 or policy['initialization'] != 'fresh_adapters_optimizer_sampler':
        raise ValueError('Require fresh initialization and constant global batch 1024')
    config = S1Config(**json.loads(Path(config_path).read_text()))
    if policy['objective'] != OBJECTIVE or (config.lambda_depth, config.lambda_action,
            config.anchor_depth, config.anchor_action, config.lora_bound) != (0., 1., 0., 1., 1.):
        raise ValueError('Require action-only flow plus frozen-Star velocity-MSE and bounded residual')
    if not 5 <= updates <= policy['stop_update'] == config.total_updates or updates % 5:
        raise ValueError('Stopping update outside immutable budget')
    for name, actual_path in (('manifest', manifest), ('config', config_path),
                              ('prefix_manifest', Path(prefix_export)/'manifest.json')):
        if sha256(actual_path) != policy[name+'_sha256']:
            raise ValueError(name+' differs from immutable run policy')
    receipt_path = Path(policy['calibration_receipt'])
    if sha256(receipt_path) != policy['calibration_receipt_sha256']:
        raise ValueError('Calibration acceptance receipt changed')
    receipt = json.loads(receipt_path.read_text())
    if (receipt['status'] != 'PASS_FULL_CALIBRATED_CACHE' or receipt['ground_truth_used'] is not False
            or receipt['manifest_sha256'] != policy['manifest_sha256'] or receipt['episodes'] != 2500
            or receipt['calibration_method'] != 'plane_mode_smallest_v1'):
        raise ValueError('Calibration receipt does not authorize this full manifest')
    metadata = json.loads(Path(manifest).read_text())
    if metadata['approved_raw_recipe_sha256'] != receipt['recipe_sha256']:
        raise ValueError('Raw recipe differs from calibration acceptance')
    if len(metadata['episodes']) != 2500 or any(
            not r.get('depth_scale_path') or not r.get('depth_scale_path_sha256') or
            r.get('depth_scale_method') != receipt['calibration_method'] for r in metadata['episodes']):
        raise ValueError('Every episode requires its hash-bound calibrated scale sidecar')
    sources = policy.get('source_sha256', {})
    if not sources:
        raise ValueError('Pinned implementation source hashes required')
    for name,digest in sources.items():
        if Path(name).name != name or sha256(Path(__file__).parent/name) != digest:
            raise ValueError('Pinned implementation source changed: '+name)
    return policy
