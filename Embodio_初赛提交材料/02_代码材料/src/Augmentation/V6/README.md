# V6 augmentation

`augment.py` is the formal V6 clean-image overlay and degradation implementation. `overlay_degradation` is the original light procedural overlay; the rejected line-erasing experiment is absent. Geometry is replayed for the depth/DINO teacher, while color, noise, blur, compression and occlusion remain student-only.

`strong_visual.py` supplies the 13500→16000 visual-control branch. All transforms operate on complete RGB frames and do not replace simulator backgrounds or synthesize scene objects.
