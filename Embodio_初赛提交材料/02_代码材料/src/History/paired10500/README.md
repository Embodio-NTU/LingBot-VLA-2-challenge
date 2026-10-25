# 10500 paired sampler

`training.py`, `sampling.py`, `schedule.py` and `rollback.py` implement the formal 10500→13500 paired continuation. Task weights are applied before conditional ambiguity-frame sampling; selected ambiguity frames are capped at 30% globally. The control arm uses the same clean sidecars and random streams but disables history residual injection. The full sidecar generator is `History/prepare_v2.py`; sidecars and URDFs stay outside Git.
