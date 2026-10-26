#!/usr/bin/env bash
set -euo pipefail
: "${FUSION_SIM_RUNTIME:?}" "${FUSION_SIM_ROOT:?}" "${RTC_JOB:?}" "${CUDA_HOME:?}"
export CONDA_PREFIX="$FUSION_SIM_RUNTIME/env"
export PATH="$CONDA_PREFIX/bin:$CUDA_HOME/bin:$FUSION_SIM_RUNTIME/local/usr/bin:$PATH"
export LD_LIBRARY_PATH="$FUSION_SIM_RUNTIME/local/usr/lib/x86_64-linux-gnu:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n "${ROBOTWIN_VULKAN_ICD:-}" ]]; then
  export VK_ICD_FILENAMES="$ROBOTWIN_VULKAN_ICD"
elif [[ -f "$FUSION_SIM_RUNTIME/local/vulkan/nvidia_icd.json" ]]; then
  export VK_ICD_FILENAMES="$FUSION_SIM_RUNTIME/local/vulkan/nvidia_icd.json"
fi
export PYTHONPATH="$FUSION_SIM_ROOT:$FUSION_SIM_ROOT/envs/curobo/src:${FUSION_RUNTIME}/PrismWAMPort/evaluation/c2r500_gt"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TMPDIR="${RTC_SHORT_TMPDIR:-$RTC_JOB/cache/tmp}" XDG_CACHE_HOME="$RTC_JOB/cache/xdg" WARP_CACHE_PATH="$RTC_JOB/cache/warp"
export TORCH_EXTENSIONS_DIR="$RTC_JOB/cache/torch_extensions"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$WARP_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
cd "$FUSION_SIM_ROOT"
exec "$CONDA_PREFIX/bin/python" -B -u "$@"
