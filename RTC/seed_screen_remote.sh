#!/usr/bin/env bash
set -euo pipefail

# Run one seed check inside the existing RoboTwin installation.  The caller
# supplies the job directory and CUDA ordinal; all transient caches stay below
# the screening run and the packaged simulator is never modified.
if [[ $# -ne 5 ]]; then
  echo "usage: $0 <job-dir> <gpu> <task> <setting> <seed>" >&2
  exit 2
fi
JOB_DIR=$1
GPU=$2
TASK=$3
SETTING=$4
SEED=$5
INSTALL=/var/tmp/chenyuhong/robotwin2
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 PYTHONNOUSERSITE=1
export RTC_RUN="${RTC_RUN:?RTC_RUN is required}"
export XDG_CACHE_HOME="$RTC_RUN/cache/gpu-${GPU}"
export TORCH_EXTENSIONS_DIR="$RTC_RUN/torch_extensions/gpu-${GPU}"
export RTC_SCRIPT="${RTC_SCRIPT:-$RTC_RUN/scripts/seed_episode.py}"
mkdir -p "$JOB_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR"
source "$INSTALL/activate.sh"
exec "$CONDA_PREFIX/bin/python" -B "$RTC_SCRIPT" \
  --robotwin "$ROBOTWIN_ROOT" --task "$TASK" --setting "$SETTING" \
  --seed "$SEED" --output "$JOB_DIR/result.json"
