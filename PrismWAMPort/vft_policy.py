"""Hash-bound full-VLM action-only stage authorization, parent identity and calibration."""
import json
from pathlib import Path
from s1_logic import sha256
from vft_config import VFTConfig

HARD_MAX_GPUS = 8
VALIDATION_MAX_GPUS = 4


def validate_policy(path, manifest, config_path, prefix_export, *, updates, world):
    policy=json.loads(Path(path).read_text())
    if policy.get('format')!='vlm_full_action_after500_v1' or policy['purpose'] not in ('validation','formal'):
        raise ValueError('Explicit full-VLM action-only stage policy required')
    ceiling=4 if policy['purpose']=='validation' else 8
    if not 1<=policy['min_gpus']<=world<=policy['max_gpus']<=ceiling:
        raise ValueError('GPU count outside validated stage policy')
    if policy['global_batch']!=1024 or policy['initialization']!='parent500_frozen_bridge_sampler_fresh_vlm_adam':
        raise ValueError('SFT initialization/global batch changed')
    if policy['objective']!='demonstration_action_flow_only':
        raise ValueError('Wrong SFT objective/reference')
    config=VFTConfig(**json.loads(Path(config_path).read_text()))
    if not 500 < updates <= policy['stop_update']==config.total_updates or updates%5:
        raise ValueError('SFT budget outside parent500..global3000')
    if policy['purpose']=='validation' and updates>510:
        raise ValueError('Validation is limited to ten new optimizer updates')
    for name,actual in (('manifest',manifest),('config',config_path),('prefix_manifest',Path(prefix_export)/'manifest.json')):
        if sha256(actual)!=policy[name+'_sha256']:raise ValueError('Changed '+name)
    receipt=json.loads(Path(policy['calibration_receipt']).read_text())
    if sha256(policy['calibration_receipt'])!=policy['calibration_receipt_sha256']:
        raise ValueError('Calibration receipt changed')
    if (receipt['status']!='PASS_FULL_CALIBRATED_CACHE' or receipt['ground_truth_used'] is not False or
        receipt['manifest_sha256']!=policy['manifest_sha256'] or receipt['episodes']!=2500 or
        receipt['calibration_method']!='plane_mode_smallest_v1'):
        raise ValueError('Invalid calibration provenance')
    metadata=json.loads(Path(manifest).read_text())
    if metadata['approved_raw_recipe_sha256']!=receipt['recipe_sha256'] or len(metadata['episodes'])!=2500:
        raise ValueError('Wrong clean-data/calibration recipe')
    if any(not r.get('depth_scale_path') or not r.get('depth_scale_path_sha256') or
           r.get('depth_scale_method')!=receipt['calibration_method'] for r in metadata['episodes']):
        raise ValueError('Every episode needs calibrated scale sidecar')
    from s1_elastic import CheckpointStore as ParentStore
    parent_path=Path(policy['parent_checkpoint']); parent=ParentStore(parent_path.parent)
    if parent.run_id!=policy['parent_run_id'] or parent.verify(parent_path)['step']!=500:
        raise ValueError('Require complete original parent500')
    if sha256(parent_path/'manifest.json')!=policy['parent_manifest_sha256']:
        raise ValueError('Parent500 changed')
    parent_base=json.loads((parent_path.parent/'base.json').read_text())['provenance']
    if parent_base['data_manifest']['sha256']!=policy['manifest_sha256'] or parent_base['prefix_manifest']['sha256']!=policy['prefix_manifest_sha256']:
        raise ValueError('SFT must retain parent data and frozen prefix')
    old_config=parent_base['config']
    for key in ('seed','beta1','beta2','weight_decay','max_grad_norm','clip_drop','text_drop','edge_drop',
                'ramp_updates','style_probability','photo_probability','timestep_coupling','vae_channels_last'):
        if getattr(config,key)!=old_config[key]:raise ValueError('Unrequested parent configuration change: '+key)
    validation=Path(policy['parent_validation'])
    if sha256(validation)!=policy['parent_validation_sha256'] or json.loads(validation.read_text())['step']!=500:
        raise ValueError('Parent validation500 must finish before transition')
    if not policy.get('source_sha256') or not policy.get('dependency_sha256'):
        raise ValueError('Pinned stage source and dependencies required')
    for name,digest in policy['source_sha256'].items():
        if Path(name).name!=name or sha256(Path(__file__).parent/name)!=digest:
            raise ValueError('SFT source changed: '+name)
    for dependency,digest in policy['dependency_sha256'].items():
        if sha256(dependency)!=digest:raise ValueError('Frozen dependency source changed: '+dependency)
    if policy['purpose']=='formal':
        accepted=Path(policy['acceptance_receipt'])
        if sha256(accepted)!=policy['acceptance_receipt_sha256']:
            raise ValueError('SFT acceptance receipt changed')
        report=json.loads(accepted.read_text())
        if report['status']!='PASS_FULL_VLM_ACTION' or report['source_sha256']!=policy['source_sha256']:
            raise ValueError('Current source has not passed SFT acceptance')
        if report['config_sha256']!=policy['config_sha256'] or policy['min_gpus']<report['minimum_tested_gpus']:
            raise ValueError('Config/minimum world differs from acceptance')
    return policy
