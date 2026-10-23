# Depth scale validation tools

Offline tools behind [docs/prismwam_depth_scale_calibration.md](../../docs/prismwam_depth_scale_calibration.md). The production code is `../s1_calibration.py::fit_view_scale` and `../calibrate_depth_sidecars.py`; nothing here is imported by training.

Simulator renders carry GT depth **for scoring only**. Every calibrator here reads only `rgb`, `intrinsic_cv`, `extrinsic_cv`, `cam2world_gl` and RGB-derived teacher depth, and raises if asked for `gt_depth_m`. Renders never enter training.

| Script | Role |
| --- | --- |
| `prepare_calib_frames.py` | Render release-shaped frames along the official expert trajectory (4 cameras) plus GT depth. Runs inside the evaluation simulator runtime and imports `rollout_review_guard` from the evaluation control directory (`Operations/prismwam-step900-eval-20261023/` in the LingBotVLA ops repo). |
| `extract_release_frames.py` | Copy evenly spaced frames of a clean-release HDF5 into the same layout (no depth exists). |
| `teacher_depth_frames.py` | Production teacher chain (MoGe-2 → LingBot-Depth, 1200 tokens, recipe hashes checked) on a frame file. |
| `production_views.py` | Run `fit_view_scale` from a given PrismWAMPort directory over frame files. |
| `score_calibration.py` | Score per-view or per-camera scales against GT: abs-rel, VAE-space RMS, far-plane saturation, mosaic weighting. |
| `oracle_ceiling.py` | Emit GT-oracle per-view scales as an analysis ceiling (marked `ORACLE_GT_DERIVED`, never a training input). |
| `plane_agreement.py` | GT-free check: wall vs table scale agreement and >1.5 m share before/after scaling. |
| `calibrate_views.py` | Research version with the cross-view sweep and fallback options (negative results in the doc). |
| `calibrate_release.py` | Earlier per-camera calibrator: known-motion and cross-camera triangulation, dense depth/photometric consistency. |
| `evaluate_rules.py`, `analyze_profiles.py`, `inspect_outliers.py` | Peak-rule comparison and outlier inspection on stored profiles. |

Typical sequence (paths are placeholders; keep machine paths in local config):

```bash
python prepare_calib_frames.py --robotwin <ROBOTWIN> --out <FRAMES>/<task> --task <task> --config demo_clean --seed 200001 --frames 12
python teacher_depth_frames.py --vision <VISION_MODELS> --moge <MOGE_PT> --mdm <MDM_PT> --frames <FRAMES>/<task>/calib_frames.npz --out <FRAMES>/<task>/teacher.npz
python production_views.py --port .. --frames <FRAMES>/*/calib_frames.npz --teacher <FRAMES>/*/teacher.npz --out <OUT>/prod.json
python score_calibration.py --frames <FRAMES>/*/calib_frames.npz --teacher <FRAMES>/*/teacher.npz --calibration <OUT>/prod.json --out <OUT>/prod_score.json
```
