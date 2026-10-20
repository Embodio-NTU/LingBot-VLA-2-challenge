"""Configuration validation shared by preparation and the model."""
import ast
import math


def validate_config(config, state_dim):
    config = config or {}
    if not isinstance(config, dict):
        raise ValueError('input_perturbation must be a mapping')
    unknown = set(config) - {'state', 'visual_mask', 'visual_noise'}
    if unknown:
        raise ValueError(f'Unknown input perturbations: {unknown}')
    allowed = {
        'state': {'enabled', 'joint_indices', 'gripper_indices', 'joint_std', 'gripper_std', 'drop_p'},
        'visual_mask': {'enabled', 'ratio'},
        'visual_noise': {'enabled', 'relative_std'},
    }
    for name, opts in config.items():
        if not isinstance(opts, dict) or set(opts) - allowed[name]:
            raise ValueError(f'Invalid {name} configuration: {opts}')
        if not isinstance(opts.get('enabled', False), bool):
            raise ValueError(f'{name}.enabled must be boolean')
    state = config.get('state', {})
    for key in ('joint_std', 'gripper_std', 'drop_p'):
        value = state.get(key, 0.)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'state.{key} must be finite and in [0, 1]')
    joints, grippers = state.get('joint_indices', []), state.get('gripper_indices', [])
    if not isinstance(joints, list) or not isinstance(grippers, list):
        raise ValueError('joint_indices and gripper_indices must be lists')
    indices = joints + grippers
    if any(type(i) is not int or not 0 <= i < state_dim for i in indices) or len(set(indices)) != len(indices):
        raise ValueError('State indices must be unique, disjoint, and within max_state_dim')
    if state.get('enabled', False) and not joints:
        raise ValueError('State perturbation requires explicit normalized joint_indices')
    for name, key in (('visual_mask', 'ratio'), ('visual_noise', 'relative_std')):
        values = config.get(name, {}).get(key, [0., 0.])
        if (not isinstance(values, (list, tuple)) or len(values) != 2
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)
                or not 0 <= values[0] <= values[1] <= 1):
            raise ValueError(f'{name}.{key} must be [min, max] within [0, 1]')
    return config


def validate_training_config(config):
    """Prevent incompatible state layouts and accidental double state noise."""
    train, data = config['train'], config['data']
    opts = validate_config(train.get('input_perturbation'), train['max_state_dim'])
    state = opts.get('state', {})
    if state.get('enabled', False):
        joints = [ast.literal_eval(x) if isinstance(x, str) else x for x in data['joints']]
        if joints != [{'arm.position': 14}, {'end.position': 14}, {'effector.position': 2}]:
            raise ValueError('State perturbation currently supports the RoboTwin joint layout only')
        if set(state['joint_indices']) - set(range(12)) or set(state.get('gripper_indices', [])) - {28, 29}:
            raise ValueError('RoboTwin normalized joints are 0:12; grippers are 28,29; other dimensions are padding')
        if data.get('aug', {}).get('state_noise', {}).get('enabled', False):
            raise ValueError('Disable data.aug.state_noise when model state perturbation is enabled')
    if train.get('initialize_input_perturbation', False):
        if not train.get('expected_resume_step') or not any(o.get('enabled', False) for o in opts.values()):
            raise ValueError('initialize_input_perturbation requires perturbations and a legacy resume checkpoint')
        if train.get('ckpt_manager') != 'dcp' or train.get('data_parallel_mode') != 'fsdp2':
            raise ValueError('Legacy perturbation initialization requires DCP / FSDP2')
        if train.get('allow_partial_checkpoint', False):
            raise ValueError('Legacy perturbation initialization requires strict checkpoint loading')
