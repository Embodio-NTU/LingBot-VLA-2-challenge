# Completed B8 timeline analysis

No GPU job was launched by this analysis. The existing bounded four-rank job completed with return code 0, selected GPU processes absent, and all four lock handles released. Source trace remains on B300 at `/data/jiarui/lingbot/results/s1_b8_prefetch_timeline_v1/rank0_trace.nsys-rep`; SQLite and raw report are not included because Nsight can embed environment metadata.

The capture covers rank 0's last two B8 microsteps and first optimizer step, after 30 warm-up microsteps. It is **14.038914 s**, with **7.844780 s GPU activity** (union of kernels, copies, memsets) and **6.194134 s device idle, 44.12%**. This is not SM occupancy and not a steady-state training idle percentage. The optimizer was still cold; profiling and Python stack sampling also perturb timing. Use the unprofiled production acceptance (143.45–144.14 s/update) for throughput.

## Main attribution

- **3.564260 s of idle occurs inside eight `cuLibraryLoadData` calls during the first AdamW step**, 57.54% of captured idle. These cold loads must not be extrapolated to every subsequent update. The remaining idle outside these calls is 2.629874 s, not a clean steady-state estimate because it still includes profiling, diagnostics, and other first-use effects.
- **CPU prefetch wait is 0.000407 s total** for both microsteps. The worker was decoding/augmenting concurrently; this capture does not support blaming disk or data loading for the residual gaps.
- The trace contains **701,045 kernel events**, dominated by **563,906 BF16 direct-copy kernels** (1.087227 s aggregate kernel execution). Native convolution paths produce extensive small-kernel launch traffic. Depth condition and target encoder phases together launch **399,360 BF16 copies and 1,472 `vol2col` kernels**. Their sampled stacks enter `torch.nn.Conv3d` through `wan_video_vae.py`.
- RGB prefill and suffix forward launch **82,168 and 82,492 BF16 copies**, respectively, plus 16 `vol2col` kernels each. Sampled stacks point to `prismwam_star/dit.py:230`, `self.patch_embedding(torch.cat([x, mask, known], dim=1))`. This Wan patch embedding is separate from the fixed LingBot prefix projection. It is a useful target for a bounded correctness-preserving backend/patch-projection experiment; none was performed here.
- Backward's host range spans 2.976591 s with only 0.032477 s GPU idle. Rank 0's NCCL kernel union is 0.000313 s; this does not establish the wait profile of other ranks. Captured host synchronization API spans mostly coincide with busy GPU execution; idle overlap is only 0.022332 s.
- A 0.220906 s gap after the final backward corresponds to the diagnostic `subprocess.communicate` memory polling path. Another 0.214803 s gap lies in LingBot prefix Python dispatch; sampled prefix stacks include interpreted flex-attention math/vmap and positional-index construction. The samples do not justify assigning that entire gap to one function or claiming GIL contention.

## Critical overhead correction

The original `timeline_summary.json` key `profiler_reported_overhead_union_s=3.191046421` combines different categories. It **must not be described as 3.19 s of profiler-induced GPU idle**:

| Recorded category | Union in capture | Overlap with GPU idle | Overlap with library loading |
|---|---:|---:|---:|
| CUDA command buffer full, 15,889 events | 3.179465 s | 0.004564 s | 0 |
| CUDA lazy function loading | 0.000309 s | 0.000300 s | 0 |
| Explicit profiler overhead | 0.011417 s | 0.007594 s | 0.000002 s |

Command-buffer-full intervals mostly occur while kernels execute, especially backward; they indicate CUDA enqueue backpressure rather than device starvation. These recorded intervals cannot quantify all profiler timing perturbation. Do not subtract their sum from captured idle or label them CUPTI instrumentation.

## Fix priority and limits

1. Retain validated CPU prefetch; it already removes the exposed data wait here.
2. Investigate the Wan patch embedding and depth VAE native Conv3d paths with bounded exactness and unprofiled before/after tests before changing production. The count and stack evidence identify targets, not guaranteed speedups. Do not blindly apply the LingBot nonoverlapping patch rewrite to general overlapping VAE convolution.
3. Keep diagnostic subprocess memory polling outside measured hot paths or less frequent. Warm the optimizer before any future steady-state capture.
4. Larger microbatch alone does not remove the observed kernel/dispatch pattern; B8 is the best validated batch and memory-headroom limits still apply.

No further trace is required to report these findings. This is an optional performance investigation and does not itself block the already accepted production training path. Full training was not started.

`attribution.json` is computed by `analyze_trace_attribution.py`. Kernel phases are assigned by the launching CPU thread's enclosing NVTX range; asynchronous backward launches on unmarked worker threads remain unattributed rather than being incorrectly assigned from GPU timestamps. Kernel sums may overlap and are not additive phase wall times. `stack_phase.json` and `stack_phase.py` use only the main thread's NVTX ranges and sanitized filename/function/line stack samples. All analysis reads were restricted to timing/kernel/NVTX tables and sanitized stack data, not environment metadata.

Reproduce with `python analyze_timeline.py TRACE_DIRECTORY`, `python analyze_trace_attribution.py TRACE_DIRECTORY/rank0_trace.sqlite`, and `python stack_phase.py TRACE_DIRECTORY`. The latter requires the existing sanitized `python_stacks_rank0.json`. These scripts require no GPU and must use the existing capture.
