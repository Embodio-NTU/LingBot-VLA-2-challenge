"""Public inference defaults, independent of model and simulator imports."""
from dataclasses import dataclass
import math


MODES = ('combined', 'rtc', 'original', 'grad_zero')
DEFAULT_MODE = 'combined'
DEFAULT_K = 35
DEFAULT_BETA = 10.0
# Deployment model directories under deployment/models with export proofs.
CHECKPOINTS = ('7k', '8k', '9k', 'hard_p1p2_v6_10500', 'hard_p1p2_v6_11500')


@dataclass(frozen=True)
class InferenceOptions:
    mode: str = DEFAULT_MODE
    k: int = DEFAULT_K
    checkpoint: str = '8k'
    beta: float = DEFAULT_BETA
    alpha: float = 1.0
    d: int = 0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'Unknown inference mode: {self.mode}')
        if type(self.k) is not int or not 1 <= self.k <= 50:
            raise ValueError('k must be an integer in [1,50]')
        if self.checkpoint not in CHECKPOINTS:
            raise ValueError(f'Expected a verified deployment: {CHECKPOINTS}')
        if not all(math.isfinite(value) and value >= 0 for value in (self.beta, self.alpha)):
            raise ValueError('beta and alpha must be finite and nonnegative')
        if type(self.d) is not int or not 0 <= self.d <= 50-self.k:
            raise ValueError('d must fit the overlap at the configured k')

    def cell(self):
        return dict(condition=self.mode, k=self.k, beta=self.beta, alpha=self.alpha, d=self.d)
