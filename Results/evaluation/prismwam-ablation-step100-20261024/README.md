# Zero-training ablations of the step100 LingBot→Star fusion, simulator GT depth

Four ablations from §3 of the fusion review, measured as action deviation only: no training, no rollouts. 20 observation fixtures (10 Aloha AgileX tasks × `demo_clean`/`demo_randomized`) × 2 seeds × 11 conditions = 440 action chunks, 7×A100-80GB on a3, 451 s wall clock per shard.

Checkpoint: calibrated run `e75461d2d31c40319099263b3a7d6586`, `optimizer_step=100`, adapter SHA256 `8e6695fd07c7c1bae8a1d457ecfc69ea7ec534fb2c107dc4e98e5a3ed3acd291`, 29,492,520 trainable parameters. GT depth, native horizon 32, 10 denoising steps — the same loader and precision choices as the 92.00%/81.33% rollout round in `Results/evaluation/prismwam-calibrated100-gt-3ep-20261024`.

## Scale

Deviations are divided by the seed-to-seed jitter **measured on these same 20 fixtures**: rms **0.0107 rad** (per-fixture range 0.0031–0.0218). The step900 figure quoted in the review, 0.014 rad rms / 0.051 rad max_abs (`docs/prismwam_s1_regression_diagnosis.md:89`), is reported for comparison only and is not used in any verdict. A condition whose rms deviation is below 1× measured jitter is indistinguishable from the policy's own sampling noise; ≥2× is called load-bearing.

| condition | question | rms (rad) | ×jitter | max_abs | fixtures ≥1× | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `payload_all286` | seam identity check | 0.00000 | 0.00 | 0.0000 | 0/20 | bitwise equal to the unpatched policy |
| `payload_lang_query88` | 1. language + task queries only | 0.00135 | 0.13 | 0.0110 | 0/20 | NOT_LOAD_BEARING |
| `payload_query16` | 1. task queries only | 0.00137 | 0.13 | 0.0159 | 0/20 | NOT_LOAD_BEARING |
| `payload_lang72` | 1. language only | 0.00133 | 0.12 | 0.0159 | 0/20 | NOT_LOAD_BEARING |
| `payload_patch198` | 1. image patches only | 0.00135 | 0.13 | 0.0159 | 0/20 | NOT_LOAD_BEARING |
| `vlm_off` | reference: gates zeroed = stock Star | 0.00134 | 0.12 | 0.0110 | 0/20 | NOT_LOAD_BEARING |
| `t5_empty` | 2. empty umT5 prompt, VLM on | 0.05775 | 5.38 | 2.0485 | 18/20 | LOAD_BEARING |
| `t5_empty_vlm_off` | 2. empty umT5 prompt, VLM off | 0.05770 | 5.37 | 2.0485 | 18/20 | LOAD_BEARING |
| `depth_zero` | 3. future depth latents zeroed | 0.17987 | 16.75 | 1.2725 | 20/20 | LOAD_BEARING |
| `depth_noise` | 3. future depth latents resampled as noise | 0.10999 | 10.24 | 0.9570 | 20/20 | LOAD_BEARING |
| `clip_off` | 4. depth CLIP dropped at inference | 0.00569 | 0.53 | 0.1276 | 1/20 | NOT_LOAD_BEARING |

## Reading

**The whole VLM pathway is off at step100, so ablation 1 is near-vacuous.** Cutting the entire 286-token payload (`vlm_off`, 40 gates forced to 0) moves the action chunk by 0.0013 rad rms — one eighth of the policy's own seed noise. Every payload subset lands within 0.00002 rad of that same floor, i.e. the five subsets are not distinguishable from each other or from removing the VLM altogether. The cause is in the receipt: the effective gates `0.5·tanh(θ)` are still at most **0.0012** in absolute value after 100 optimizer steps, having started at exactly 0. So this does **not** show that language, patches, or task queries are useless content — it shows that at step100 the injection is numerically not yet connected, and no payload-subset question can be answered on this checkpoint. Rerunning ablation 1 is only meaningful once a checkpoint exists whose `vlm_off` deviation is itself ≥2× jitter.

**umT5 is load-bearing, and the VLM adds nothing on top of it.** Replacing the depth+action umT5 context with an empty prompt (RGB prefill untouched) moves actions 5.4× jitter, up to 2.05 rad on individual joints, on 18 of 20 fixtures. The VLM-on and VLM-off variants agree to 5×10⁻⁵ rad — the 286-token prefix does not recover any of what removing the text destroys. This answers the review's T5 question directly: on this fusion the action expert's language channel is umT5 alone, and the third language encoding is the one that matters.

**The depth branch is load-bearing for the action output, despite `lambda_depth=0`.** Zeroing the three future depth latents moves actions 16.8× jitter, resampling them as pure noise 10.2× jitter, on 20/20 fixtures. The 1440-token branch is therefore not pure overhead at inference: the joint depth-action denoiser's action output depends strongly on the depth latents it is co-denoising. Note what this does and does not say — the branch carries signal, but with `lambda_depth=0` nothing supervises whether that signal is *correct*, so a large sensitivity is as consistent with the action expert being perturbed by an unconstrained input as with the world model being useful. Distinguishing those two requires a supervised-depth run, not a deviation measurement.

**Depth CLIP is not load-bearing.** Dropping it at inference moves actions 0.53× jitter, exceeding jitter on 1 of 20 fixtures.

## Method and seams

Both patches are installed on released code; **no `PrismWAMPort` source file is modified**:

- `policy.adapter.payload` — the returned bool key mask `[B,1,1,286]` is narrowed per segment. Segment bounds are derived live from the policy's own `prefix_query_token_spans` and flow flags, not hardcoded: `patch=(0,198)`, `language=(198,270)`, `current_depth=(270,278)`, `future_depth=(278,286)`, confirming the review's 286/88/16/72/198 split (`prefix_layout.matches_review_286_88_16_72_198: true`).
- `adapter.predict_noise` — `S1EvalPolicy.predict` imports it inside the call, so rebinding the module attribute takes effect. Carries the empty-T5 splice, the depth-latent replacement, and `depth_clip_keep=False`.

VLM-off zeroes the 40 `theta` gates rather than masking the whole payload: an all-false key mask would make the depth cross-attention soft-max over an empty key set. This mirrors `PrismWAMPort/diagnose_gate_injection.py`, whose `stats()` definition the deviation metric reuses.

The empty-prompt condition splices only the 128 umT5 text positions and carries the 1 appended proprio token through untouched (`t5_empty_prompt` in `report.json`), so it isolates the language channel of the depth and action experts and leaves the RGB prefill — computed before the hook — on the real prompt.

Two correctness checks are recorded in the report rather than asserted in prose: `payload_all286` with real T5, real depth and CLIP on is **bitwise identical** to the unpatched `policy.predict` on all 20 fixtures × 2 seeds (`seam_identity_check_all_bitwise_equal: true`), proving the seams have no side effects; and `vlm_off` reproduces the order of magnitude of a3's existing step100 `gate_injection_ab.json`.

## Evidence

- `report.json` — merged 7-shard report: per-fixture per-condition `rms`/`max_abs`/per-arm/gripper deviations, per-seed breakdown, within-condition seed jitter, fixture sha256 and instruction, gate values, prefix layout, checkpoint receipt.
- `table.txt` — the summary table as emitted by `Operations/prismwam-ablation-20261024/report.py`.
- `Operations/prismwam-ablation-20261024/` — `capture.py` (fixture capture), `run.py` (GPU sharding), `report.py` (merge), `status.json` (7/7 shards COMPLETE, 0 failed), `evidence/capture.json` (20/20 CAPTURED, seeds 100000 except three cells at 100001 after a bounded expert rejection — same protocol as the step100 rollout round), `evidence/smoke-report.json` (the single-fixture pre-flight).
- Diagnostic sources, staged outside the bundle: `PrismWAMPort/evaluation/c2r500_gt/diagnose_vlm_ablations.py` SHA256 `17f52045fb826d67bfef9daabf3b36f6e33bbe8555e0495d3216334b704da185`, `ablation_logic.py` SHA256 `c72ddc8b5233e594382f5294c128787a0bbb5bdaa38572ea6892ca234b8396ea`, plus 18 GPU-free unit tests in `test_vlm_ablations.py`.
- Node-local run root: `a3:/var/tmp/chenyuhong/prismwam-calibrated100-20261024-v1/ablation/` (`fixtures/`, `smoke/`, `grid/gpu{1..7}/`, `merged/`). Full logs stay there; no checkpoint or shared-filesystem path was written.

## Scope

This measures action deviation under a frozen step100 adapter. It reports no rollout success rate, trains nothing, and makes no competition-eligibility claim. The step900 checkpoint and its leftover fixture are not used.
