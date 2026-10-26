#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
variant=lingbot_d16250
if [[ "${1:-}" == --variant ]]; then
  variant=${2:?Missing variant}; shift 2
fi
case "$variant" in
  prism_fusion) exec bash "$here/src/fusion/eval.sh" "$@" ;;
  lingbot_d16250) ;;
  *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
: "${ROBOTWIN_INSTALL:?Set ROBOTWIN_INSTALL to the RoboTwin install root}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$ROBOTWIN_INSTALL/RoboTwin}"
EVAL_DEPLOYMENT="${EVAL_DEPLOYMENT:-$here/deployment}"
EVAL_CHECKPOINT_DIR="${EVAL_CHECKPOINT_DIR:-$here/../03_模型权重/checkpoint}"
source_args=()
if [[ -n "${EVAL_SOURCE:-}" ]]; then source_args=(--source "$EVAL_SOURCE"); fi
: "${MODEL_ENV:?Set MODEL_ENV to the existing evaluation environment}"
: "${QWEN3VL_PATH:?Set QWEN3VL_PATH to the tokenizer/config directory}"
: "${CUDA_HOME:?Set CUDA_HOME to the existing CUDA toolkit}"
: "${EVAL_OUTPUT:?Set EVAL_OUTPUT to a new private output directory}"
exec "$MODEL_ENV/bin/python" -B "$here/src/evaluation/run_official.py" \
  --robotwin-root "$ROBOTWIN_ROOT" \
  --deployment "$EVAL_DEPLOYMENT" \
  "${source_args[@]}" \
  --checkpoint-dir "$EVAL_CHECKPOINT_DIR" \
  --model-env "$MODEL_ENV" \
  --tokenizer "$QWEN3VL_PATH" \
  --cuda-home "$CUDA_HOME" \
  --sim-install "$ROBOTWIN_INSTALL" \
  --output "$EVAL_OUTPUT" \
  --gpu "${GPU_ID:-0}" \
  --port "${EVAL_PORT:-29101}" \
  --checkpoint "${CHECKPOINT_LABEL:-depth_d_16250}" \
  --target "${EPISODES_PER_CELL:-100}" \
  "$@"
