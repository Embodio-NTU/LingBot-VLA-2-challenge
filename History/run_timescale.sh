#!/usr/bin/env bash
set -euo pipefail
: "${HISTORY_RUN_ROOT:?new isolated artifact root required}"
: "${ROBOTWIN_ENV:?existing simulator environment required}"
: "${CUDA_TOOLCHAIN:?existing CUDA toolchain required}"
: "${CUDA_VISIBLE_DEVICES:?explicit idle GPU required}"
export CONDA_PREFIX="$ROBOTWIN_ENV"
export CUDA_HOME="$CUDA_TOOLCHAIN"
export PATH="$ROBOTWIN_ENV/bin:$CUDA_TOOLCHAIN/bin:$HISTORY_RUN_ROOT/sim-local/usr/bin:$PATH"
export LD_LIBRARY_PATH="$HISTORY_RUN_ROOT/sim-local/usr/lib/x86_64-linux-gnu:$ROBOTWIN_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$HISTORY_RUN_ROOT/sim-local/vulkan/nvidia_icd.json"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$HISTORY_RUN_ROOT/simulator:$HISTORY_RUN_ROOT/simulator/envs/curobo/src:$HISTORY_RUN_ROOT/simulator/XPolicyLab"
export TORCH_EXTENSIONS_DIR="$HISTORY_RUN_ROOT/stage_a/cache/torch_extensions"
export XDG_CACHE_HOME="$HISTORY_RUN_ROOT/stage_a/cache"
export HF_HOME="$HISTORY_RUN_ROOT/stage_a/cache/huggingface"
export TMPDIR="$HISTORY_RUN_ROOT/stage_a/cache/tmp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
ulimit -Sn 65536
exec "$ROBOTWIN_ENV/bin/python" "$(dirname "$0")/validate_timescale.py" --simulator "$HISTORY_RUN_ROOT/simulator" "$@"
