#!/usr/bin/env bash
# Source with RTC_INSTALL and RTC_JOB already set. Never touch install caches.
set -euo pipefail
: "${RTC_INSTALL:?}" "${RTC_JOB:?}"
export ROBOTWIN_INSTALL="$RTC_INSTALL"
export ROBOTWIN_ROOT="$RTC_INSTALL/RoboTwin"
export CONDA_PREFIX="$RTC_INSTALL/env"
export CUDA_HOME="${RTC_CUDA_HOME:-/media/home/chenyuhong/lingbot/envs/cuda128-build}"
export PATH="$CONDA_PREFIX/bin:$CUDA_HOME/bin:$RTC_INSTALL/local/usr/bin:$PATH"
export LD_LIBRARY_PATH="$RTC_INSTALL/local/usr/lib/x86_64-linux-gnu:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$RTC_INSTALL/local/vulkan/nvidia_icd.json"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
export PYTHONPATH="$ROBOTWIN_ROOT:$ROBOTWIN_ROOT/envs/curobo/src:$ROBOTWIN_ROOT/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$RTC_JOB/cache/torch_extensions"
export XDG_CACHE_HOME="$RTC_JOB/cache" HF_HOME="$RTC_JOB/cache/huggingface"
export TMPDIR="$RTC_JOB/cache/tmp" WARP_CACHE_PATH="$RTC_JOB/cache/warp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
ulimit -Sn 65536
cd "$ROBOTWIN_ROOT"
