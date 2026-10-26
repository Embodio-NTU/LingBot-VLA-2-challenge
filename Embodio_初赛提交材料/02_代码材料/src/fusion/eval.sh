#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ "${1:-}" == --help ]]; then
  exec python3 -B "$here/evaluation/run.py" --help
fi
: "${FUSION_ENV:?}" "${FUSION_RUNTIME:?}" "${FUSION_CHECKPOINT:?}"
: "${FUSION_SIM_RUNTIME:?}" "${FUSION_SIM_ROOT:?}" "${EVAL_OUTPUT:?}" "${CUDA_HOME:?}"
exec "$FUSION_ENV/bin/python" -B "$here/evaluation/run.py" \
  --runtime "$FUSION_RUNTIME" --checkpoint "$FUSION_CHECKPOINT" \
  --model-python "$FUSION_ENV/bin/python" --sim-runtime "$FUSION_SIM_RUNTIME" \
  --sim-root "$FUSION_SIM_ROOT" --output "$EVAL_OUTPUT" --cuda-home "$CUDA_HOME" \
  --gpu "${GPU_ID:-0}" --port "${EVAL_PORT:-29102}" \
  --target "${EPISODES_PER_CELL:-10}" "$@"
