"""Strict validation for the training-only depth-priority recipe."""

TOP_KEYS = {'version', 'start_step', 'ramp_steps', 'depth_weight', 'action_rgb_cut'}
WEIGHT_KEYS = {'target', 'future_target'}
CUT_KEYS = {'enabled', 'granularity', 'sample_p', 'ratio'}


def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f'depth_priority.{name} must be a number in [{low}, {high}]')
    return float(value)


def validate(train):
    """Validate ``train.depth_priority``; an empty mapping disables the recipe."""
    cfg = train.get('depth_priority') or {}
    if not cfg:
        return
    if not isinstance(cfg, dict) or set(cfg) - TOP_KEYS or cfg.get('version') != 1:
        raise ValueError(f'depth_priority allows version: 1 and {sorted(TOP_KEYS - {"version"})}')
    for name in ('start_step', 'ramp_steps'):
        if isinstance(cfg.get(name), bool) or not isinstance(cfg.get(name), int):
            raise ValueError(f'depth_priority.{name} must be an integer')
    if cfg['start_step'] < 0 or cfg['ramp_steps'] < 1:
        raise ValueError('depth_priority needs start_step >= 0 and ramp_steps >= 1')
    if cfg['start_step'] > train.get('expected_resume_step', 0):
        raise ValueError('depth_priority.start_step must not lie after the resume step')
    align = train.get('align_params') or {}
    if align.get('mode') != 'query' or not align.get('depth'):
        raise ValueError('depth_priority requires query-mode depth distillation in align_params')
    weights = cfg.get('depth_weight') or {}
    if set(weights) - WEIGHT_KEYS or 'target' not in weights:
        raise ValueError('depth_priority.depth_weight allows target and optional future_target')
    base = _number(align.get('depth_loss_weight'), 'base depth_loss_weight', 1e-8, 1.)
    _number(weights['target'], 'depth_weight.target', base, 1.)
    if 'future_target' in weights:
        if not align['depth'].get('use_future_depth'):
            raise ValueError('depth_priority.depth_weight.future_target requires use_future_depth')
        future = _number(align.get('future_depth_loss_weight', 1.), 'base future_depth_loss_weight', 1e-8, 1.)
        _number(weights['future_target'], 'depth_weight.future_target', future, 1.)
    cut = cfg.get('action_rgb_cut') or {}
    if set(cut) - CUT_KEYS:
        raise ValueError(f'depth_priority.action_rgb_cut allows {sorted(CUT_KEYS)}')
    if cut.get('enabled'):
        if cut.get('granularity') not in ('view', 'token'):
            raise ValueError('depth_priority.action_rgb_cut.granularity must be view or token')
        # p < 1 keeps full-RGB samples in every batch: inference always runs uncut.
        p = _number(cut.get('sample_p'), 'action_rgb_cut.sample_p', 0., 1.)
        if p >= 1.:
            raise ValueError('depth_priority.action_rgb_cut.sample_p must stay below 1')
        ratio = cut.get('ratio')
        if not isinstance(ratio, list) or len(ratio) != 2:
            raise ValueError('depth_priority.action_rgb_cut.ratio must be [min, max]')
        low = _number(ratio[0], 'action_rgb_cut.ratio[0]', 0., 1.)
        _number(ratio[1], 'action_rgb_cut.ratio[1]', low, 1.)
