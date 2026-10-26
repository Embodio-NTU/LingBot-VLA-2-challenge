#!/usr/bin/env bash
# Source with RTC_INSTALL and RTC_JOB already set. Never touch install caches.
set -euo pipefail
: "${RTC_INSTALL:?}" "${RTC_JOB:?}"
export ROBOTWIN_INSTALL="$RTC_INSTALL"
export ROBOTWIN_ROOT="$RTC_INSTALL/RoboTwin"
export CONDA_PREFIX="$RTC_INSTALL/env"
export CUDA_HOME="${RTC_CUDA_HOME:-${CUDA_HOME:?Set CUDA_HOME or RTC_CUDA_HOME to the existing toolkit}}"
export PATH="$CONDA_PREFIX/bin:$CUDA_HOME/bin:$RTC_INSTALL/local/usr/bin:$PATH"
export LD_LIBRARY_PATH="$RTC_INSTALL/local/usr/lib/x86_64-linux-gnu:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n "${ROBOTWIN_VULKAN_ICD:-}" ]]; then
    export VK_ICD_FILENAMES="$ROBOTWIN_VULKAN_ICD"
elif [[ -f "$RTC_INSTALL/local/vulkan/nvidia_icd.json" ]]; then
    export VK_ICD_FILENAMES="$RTC_INSTALL/local/vulkan/nvidia_icd.json"
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
export PYTHONPATH="$ROBOTWIN_ROOT:$ROBOTWIN_ROOT/envs/curobo/src:$ROBOTWIN_ROOT/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$RTC_JOB/cache/torch_extensions"
export XDG_CACHE_HOME="$RTC_JOB/cache" HF_HOME="$RTC_JOB/cache/huggingface"
export FONTCONFIG_FILE="$RTC_JOB/cache/fonts.conf"
export MPLCONFIGDIR="$RTC_JOB/cache/matplotlib"
export TMPDIR="$RTC_JOB/cache/tmp" WARP_CACHE_PATH="$RTC_JOB/cache/warp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
if [[ ! -e "$FONTCONFIG_FILE" ]]; then
    (set -o noclobber; cat > "$FONTCONFIG_FILE" <<'FONTS'
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
  <dir>/usr/share/fonts</dir>
  <cachedir prefix="xdg">fontconfig</cachedir>
</fontconfig>
FONTS
    )
fi
if [[ $(ulimit -Hn) == unlimited ]] || (( $(ulimit -Hn) >= 65536 )); then ulimit -Sn 65536; fi
cd "$ROBOTWIN_ROOT"
