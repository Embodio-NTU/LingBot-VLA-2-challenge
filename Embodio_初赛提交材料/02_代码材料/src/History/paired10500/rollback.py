"""One explicit backbone schedule rescaling after full checkpoint restoration."""
def apply_scale(optimizer, scheduler, saved_scale, requested_scale):
    if saved_scale not in (1., .5) or requested_scale not in (1., .5) or requested_scale > saved_scale:
        raise ValueError('Only one backbone LR halving is supported')
    ratio = requested_scale / saved_scale
    if ratio != 1:
        scheduler.base_lrs = [value * ratio for value in scheduler.base_lrs]
        scheduler._last_lr = [value * ratio for value in scheduler.get_last_lr()]
        for group in optimizer.param_groups:
            group['lr'] *= ratio
            if 'initial_lr' in group:
                group['initial_lr'] *= ratio
    return scheduler.get_last_lr()
