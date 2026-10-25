# Submission source layout

- `lingbot-vla-v2/`: official LingBot-VLA-v2 source snapshot used as the isolated base.
- `Training/`: portable launcher, strict DCP resume, selected clean manifests and training-only integrations.
- `Augmentation/V6/`: the V6 clean-image overlay/photometric implementation used by the formal chain.
- `History/`: only the 10500 paired history/sampling implementation required by the formal chain.
- `evaluation/`: read-only RoboTwin official worker and the combined k=35 adapter.

The launcher never mutates this checkout or installs dependencies. It copies `lingbot-vla-v2/` into a new run directory and applies the tracked patches there.
