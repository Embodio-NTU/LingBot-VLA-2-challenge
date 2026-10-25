#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${ROBOTWIN_ROOT:?Set ROBOTWIN_ROOT to the external RoboTwin installation}"
: "${EVAL_DEPLOYMENT:?Set EVAL_DEPLOYMENT to the external deployment directory containing paired_control_16000}"
: "${EVAL_SOURCE:?Set EVAL_SOURCE to the verified model source used by the deployment loader}"
: "${MODEL_ENV:?Set MODEL_ENV to the existing evaluation environment}"
: "${QWEN3VL_PATH:?Set QWEN3VL_PATH to the tokenizer/config directory}"
: "${CUDA_HOME:?Set CUDA_HOME to the existing CUDA toolkit}"
: "${ROBOTWIN_INSTALL:?Set ROBOTWIN_INSTALL to the RoboTwin install root}"
: "${EVAL_OUTPUT:?Set EVAL_OUTPUT to a new private output directory}"
exec "$MODEL_ENV/bin/python" -B "$here/src/evaluation/run_official.py" \
  --robotwin-root "$ROBOTWIN_ROOT" \
  --deployment "$EVAL_DEPLOYMENT" \
  --source "$EVAL_SOURCE" \
  --model-env "$MODEL_ENV" \
  --tokenizer "$QWEN3VL_PATH" \
  --cuda-home "$CUDA_HOME" \
  --sim-install "$ROBOTWIN_INSTALL" \
  --output "$EVAL_OUTPUT" \
  --gpu "${GPU_ID:-0}" \
  --port "${EVAL_PORT:-29101}" \
  --checkpoint "${CHECKPOINT_LABEL:-paired_control_16000}" \
  --target "${EPISODES_PER_CELL:-100}" \
  ${EVAL_TASKS:-}
