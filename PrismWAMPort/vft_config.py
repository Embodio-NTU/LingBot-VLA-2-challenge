"""Full retained LingBot VLM, frozen checkpoint500 bridge/Star, action only."""
from dataclasses import dataclass,asdict
import math
from s1_logic import S1Config

@dataclass(frozen=True)
class VFTConfig(S1Config):
    parent_step:int=500
    stage_warmup:int=100
    language_lr:float=5e-6
    vision_lr:float=1e-6
    prefix_lr:float=5e-6
    stage_min_lr_ratio:float=.2
    lambda_depth:float=0.
    lambda_action:float=1.
    anchor_depth:float=0.
    anchor_action:float=0.
    lora_bound:float|None=1.
    def __post_init__(self):
        super().__post_init__()
        if self.parent_step!=500 or self.total_updates!=3000:raise ValueError('Require parent500/global3000')
        if (self.lambda_depth,self.lambda_action,self.anchor_depth,self.anchor_action,self.lora_bound)!=(0.,1.,0.,0.,1.):
            raise ValueError('Only demonstration action flow loss is authorized')
        if not 0<self.stage_warmup<2500 or not 0<=self.stage_min_lr_ratio<=1:raise ValueError('Invalid stage schedule')
        for g in ('language','vision','prefix'):
            if not math.isfinite(getattr(self,g+'_lr')) or getattr(self,g+'_lr')<=0:raise ValueError('Invalid LR')
    def group_lr(self,group,update):
        stage=update-self.parent_step
        if not 0<=stage<2500:raise ValueError('Update outside stage')
        peak=getattr(self,group+'_lr')
        if stage<self.stage_warmup:return peak*(stage+1)/self.stage_warmup
        f=(stage-self.stage_warmup)/(2500-self.stage_warmup-1)
        return peak*(self.stage_min_lr_ratio+(1-self.stage_min_lr_ratio)*.5*(1+math.cos(math.pi*f)))
    def as_dict(self):
        d=asdict(self)
        for k in ('lr','min_lr','warmup_updates','accumulation'):d.pop(k)
        return d
    def lr_for_update(self,update):raise RuntimeError('Use group_lr')
