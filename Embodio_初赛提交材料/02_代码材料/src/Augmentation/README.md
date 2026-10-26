# V6 augmentation

The formal chain uses `V6/augment.py` with `teacher_uses_clean: true`. It operates on each complete RGB frame as an overlay/photometric transformation. It does not replace simulator backgrounds or insert/copy scene objects. The original light procedural overlay-degradation field remains enabled; the former line-erasing experiment is not part of this submission.

`V6/strong_visual.py` is used only by `visual_control_16000.yaml` after step 13500. It adds the documented visual control branch while keeping geometric alignment for the teacher. `Training/prepare.py` installs the selected module into a fresh copy of the official dataset code.
