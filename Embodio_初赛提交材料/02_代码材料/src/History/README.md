# Formal 10500 paired continuation

This package contains the history sidecar adapter, FK target representation, independent history optimizer, paired schedule, task-tier sampler and strict checkpoint state. Both 10500 profiles use all 50 clean tasks; the control arm still reads the immutable sidecars so its batches and random streams remain aligned, but it disables the history residual branch. Sidecars are generated outside Git with `History/prepare_v2.py` from the official 2500 clean episodes and a verified robot URDF/config.

Only the files required by the formal 10500→16000 recipe are included. Older history experiments and evaluation utilities are intentionally omitted from this submission package.
