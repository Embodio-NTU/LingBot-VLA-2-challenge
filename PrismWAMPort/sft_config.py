"""Immutable Plan B configuration; global steps retain the parent chronology."""
from dataclasses import dataclass, asdict
import math
from s1_logic import S1Config


@dataclass(frozen=True)
class SFTConfig(S1Config):
    parent_step: int = 500
    stage_warmup: int = 100
    adapter_lr: float = 5e-5
    action_lr: float = 5e-6
    visual_lr: float = 1e-6
    conditioning_lr: float = 1e-5
    stage_min_lr_ratio: float = .2
    lambda_depth: float = 0.
    lambda_action: float = 1.
    anchor_depth: float = .1
    anchor_action: float = 1.
    lora_bound: float | None = 1.

    def __post_init__(self):
        super().__post_init__()
        if self.parent_step != 500 or self.total_updates != 3000:
            raise ValueError('Plan B retains parent500 and global3000 budget')
        if not 0 < self.stage_warmup < self.total_updates-self.parent_step:
            raise ValueError('Invalid stage warmup')
        if not 0 <= self.stage_min_lr_ratio <= 1:
            raise ValueError('Invalid minimum LR ratio')
        if (self.lambda_depth,self.lambda_action,self.anchor_depth,self.anchor_action,self.lora_bound) != (0.,1.,.1,1.,1.):
            raise ValueError('Plan B objective must be explicit and fixed')
        for group in ('adapter','action','visual','conditioning'):
            if not math.isfinite(getattr(self,group+'_lr')) or getattr(self,group+'_lr') <= 0:
                raise ValueError('Invalid group LR')

    def group_lr(self, group, update):
        stage = update-self.parent_step
        if not 0 <= stage < self.total_updates-self.parent_step:
            raise ValueError('Update outside SFT stage')
        peak = getattr(self,group+'_lr')
        # Existing adapter moments continue, but all groups enter the new
        # coupled objective with the same explicit 100-update stage warmup.
        if stage < self.stage_warmup:
            return peak*(stage+1)/self.stage_warmup
        fraction = (stage-self.stage_warmup)/(self.total_updates-self.parent_step-self.stage_warmup-1)
        return peak*(self.stage_min_lr_ratio+(1-self.stage_min_lr_ratio)*.5*(1+math.cos(math.pi*fraction)))

    def as_dict(self):
        values=asdict(self)
        # S1 encoder/dropout helpers share this dataclass, but SFT has no fixed
        # accumulation count or legacy single-LR schedule.
        for key in ('lr','min_lr','warmup_updates','accumulation'):values.pop(key)
        return values

    def lr_for_update(self, update):
        raise RuntimeError('SFT requires group_lr(group, global_update)')
