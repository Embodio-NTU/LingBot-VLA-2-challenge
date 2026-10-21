"""Package the deployed strong-visual pipeline and its dataset-level gates."""
from Augmentation.V6.augment import V6Augment
from Training.input_perturbation.gating import sample_gates, sample_global_clean


def create_context(config, seed, epoch, index, raw_path='', task='', policy_eval=False):
    """Return the image augmentation context, or None for an unchanged sample."""
    strong = config.get('strong_visual', {})
    mixture = config.get('mixture', {})
    if strong.get('clean_p') != .1 or mixture.get('clean_p') != .5:
        raise ValueError('V7 requires the shared ten-percent clean gate and original visual mixture')
    if config.get('sample_p', 1.) != 1.:
        raise ValueError('V7 owns sample gating; sample_p must be one')
    if policy_eval or sample_global_clean(mixture, seed, epoch, index):
        return None
    context = V6Augment(config, seed, epoch, index, raw_path, task)
    if not sample_gates(mixture, seed, epoch, index)[1]:
        context.config = dict(config, instruction_swap={'enabled': False})
    return context
