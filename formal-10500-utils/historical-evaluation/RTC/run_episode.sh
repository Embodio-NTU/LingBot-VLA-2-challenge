#!/usr/bin/env bash
set -euo pipefail
: "${RTC_CODE:?}" "${RTC_MODEL_SOURCE:?}"
source "$RTC_CODE/RTC/sim_env.sh"
export PYTHONPATH="$RTC_CODE:$RTC_MODEL_SOURCE:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$CONDA_PREFIX/bin/python" -B -u -m RTC.episode "$@"
