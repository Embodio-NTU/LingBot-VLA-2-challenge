# Step 500 randomized/unseen evaluation controller

This is an internal exploratory C2R evaluation of the PrismWAM-ported LingBot S1 adapter: all 50 RoboTwin tasks, 10 valid policy episodes per task. It is not an official competition submission or an eligibility determination. No results are claimed by committing this controller.

The immutable adapter is step 500 of run `d8d441a417b242a4bb0680fcd5505d37`, SHA256 `7304d9a5763502ced33698b2307cc5e18f4a48611d4fd4649a1e2d66d8a469a3`. It contains 202 FP32 adapter tensors; frozen model assets are the separately verified files in `../frozen_assets.json`. The custom 10500 prefix must not be replaced with the released base. Source/load requirements remain those of the existing strict evaluator and the snapshot's `base.json`.

`selection.json` preserves the complete 500-slot seed plan. Every task/slot has 100 disjoint replacement seeds. A successful simulator/expert feasibility check selects a randomized scene, followed by the unseen instruction split. Pre-policy setup/precheck failures are logged as simulator rejections and get a new seed. Exceptions during policy-driven observation/actions require causal review and cannot automatically receive a replacement seed. A normal policy failure at the native action limit is a valid unsuccessful episode. Policy/transport/action-validation errors and ambiguous timeouts halt for diagnosis; they are not silently excluded. Each rollout has a 30-minute infrastructure bound, whose expiration is not treated as a simulator failure.

Two G4 workers were available; a third request returned a generic precondition/capacity/session-limit refusal. `shard_manifest.json` assigns each worker 250 episodes in successive batches: worker 0 runs batches 0 then 2 (170 + 80), and worker 1 runs 1 then 3 (170 + 80). The two 80-episode batches split only the unstarted third batch. The global 500 slot/seed plan is unchanged, and task sets are disjoint. Each runtime must have exactly one active controller and must preserve a completed batch before starting another.

Stage the immutable snapshot as `snapshot500` under an already verified evaluation runtime root. Install the current files here alongside the existing `s1_eval_policy.py`, `eval_rpc.py`, `strict_text_encoder.py`, and strict snapshot verifier. Choose exactly one shard selection per controller:

```bash
"$EVAL_ROOT/env/bin/python" "$EVAL_ROOT/run_c2r50.py" \
  --root "$EVAL_ROOT" \
  --out "$EVAL_OUTPUT" \
  --selection "$EVAL_SELECTION" \
  --expected-step 500 \
  --durable-dir "$EVAL_EXPORTS"
```

The runtime root and output/export locations are deployment configuration, not repository paths. The compiled Colab environment used for this experiment expects its original restoration root. Allocation, consent, provisioning, artifact export, and release are separate from the policy controller. `--durable-dir` can be a local export directory: its completion receipt is not proof of remote durability. The external owner must copy the atomic task archive, verify SHA256, and verify private-storage server checksums before releasing the runtime.

The wrapper keeps the validated architecture and precision: three RGB cameras, causal five-frame history at stride 4, RGB-estimated depth only, 32 × 14 absolute actions with offset 1 and 24 executed actions, fixed released Star normalization, and 10 joint denoising calls. Every denoising call is routed through the adapter with current LingBot context. Each episode resets history and caches. Source `s1_eval_policy.py` remains byte-identical to the step 15-tested wrapper (SHA256 `546d59ac4eae66af7ee7180e9191305ca278c42f88df539d0a0acb697932f299`).

Validation before launch: CPU failure-classification/seed-partition tests, exact adapter snapshot checks, public/private asset hashes, renderer preflight, strict frozen-model/adapter loading, and observed adapter-aware inference. Full completion requires independently checking all 500slot outcomes, videos/frame counts, finite action arrays, and per-task denominators. Preserve raw simulator rejections and infrastructure errors separately. No production training or B300 GPU operations are part of this controller.

## Read-only progress display

`show_progress.py --run-dir "$EVAL_STATE"` reads the existing local task manifest and backup snapshots. It lists all 50 tasks as **successes/completed valid episodes**, target 10, worker, task status, simulator replacements, and runtime errors. `--watch` refreshes the local display every 60 seconds; `--watch 30` changes that interval, and `--json` provides structured output. It makes no network calls and performs no writes or runtime operations.

The display recomputes counts from raw classified outcomes and checks them against summary totals and checkpoint/plan identity. Pending `0/0`, completed `0/10`, and unavailable `?/?` are distinct. Missing active-worker evidence is unknown, not zero. Each batch shows its fetch timestamp and controller update; stale snapshots retain their last known counts with warnings. Planned batches that have not started are explicitly pending. Partial task-mix percentages are not the final all-task success rate.

Run `python3 test_show_progress.py` for denominator, stale-data, missing-data, and identity checks.

The display separates `Unstable` (initial-scene stability), `Expert` (expert-precheck rejection), `Reset` (unstable second setup after an expert pass), `Run err` (exceptions/crashes/timeouts or ambiguous failures), and `Other` (unclassified recorded rejections). Categories are derived from existing receipts and do not rewrite outcomes. A causal-review warning flags failures during policy actions or observations, including a first-action exception with zero completed actions.

`rollout_review_guard.py` supervises each rollout with one lightweight CPU parent process. The child executes the same simulator/policy code and seeds. A Python exception or native crash outside proven pre-policy setup/expert checks preserves the original receipt, writes a causal-review receipt, and causes the affected controller to halt without trying another seed. Healthy workers continue. Successful episodes and ordinary action-limit failures are unchanged. CPU tests include a real child-process signal, first-action exceptions, stale crash receipts, and unchanged normal policy failures: `python3 test_review_guard.py` and `python3 test_protocol.py`.

The rollout resets the same accepted expert task object, matching RoboTwin's native evaluator. Creating a fresh object discarded fields such as `open_laptop.arm_tag`, which its success checker requires. The lifecycle regression test executes the actual precheck/reset statements with a fake task, verifying one object, two same-seed setups, and one expert run. A preserved `open_laptop` initialization exception may be resumed only with an explicit hash-bound review record in the result directory. The original exception stays recorded, its exact seed is retried, and no exception is promoted to a policy outcome. Completed outcomes remain immutable. Run `python3 test_task_lifecycle.py` and `python3 test_reviewed_resume.py`.

For the known missing task-initialization fields, `supervisor_recovery.py` defines a bounded five-minute diagnosis window after a blocked outcome is detected. The external supervisor first preserves the stopped result. It accepts an in-place recovery only with the same runtime/model/selection identity, unchanged prior attempt records, an explicit same-seed review tied to the repaired runner hash, and a verified live controller. Otherwise it releases a verified still-blocked runtime at expiry. Restarting the monitor cannot extend that deadline. Unknown process state or a stale BLOCKED pipeline alongside a RUNNING controller requires reconciliation, not automatic termination. This does not retry an episode, alter a score, or hold unrelated policy failures. `python3 test_supervisor_recovery.py` tests these decisions without GPU or process operations.
