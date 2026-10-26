#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
code=$(cd -- "$here/../.." && pwd)
if [[ "${1:-}" == --help || $# == 0 ]]; then
  echo 'Usage: train.sh --variant prism_fusion v2|v3 [--resume]'
  echo 'Required: FUSION_ENV FUSION_RUNTIME FUSION_MANIFEST FUSION_CALIBRATION FUSION_OUT FUSION_LOCK_ROOT FUSION_MAX_SECONDS'
  echo 'New v2 run: FUSION_V2_INIT (historical projection warm-start). New v3 run: FUSION_V2_RUN (with checkpoint_00000405).'
  exit 0
fi
stage=$1; shift
resume=()
if [[ "${1:-}" == --resume ]]; then resume=(--resume); shift; fi
[[ $# == 0 ]] || { echo 'Unexpected arguments' >&2; exit 2; }
case "$stage" in v2) updates=405 ;; v3) updates=500 ;; *) echo 'Choose v2 or v3' >&2; exit 2 ;; esac
: "${FUSION_ENV:?}" "${FUSION_RUNTIME:?}" "${FUSION_MANIFEST:?}" "${FUSION_CALIBRATION:?}"
: "${FUSION_OUT:?}" "${FUSION_LOCK_ROOT:?}" "${FUSION_MAX_SECONDS:?}"
export PYTHONPATH="$FUSION_RUNTIME/PrismWAMPort:$FUSION_RUNTIME/PrismWAM/src"
export PRISMWAM_WEIGHTS_ROOT="$FUSION_RUNTIME/weights"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$FUSION_LOCK_ROOT"
init=()
if [[ ${#resume[@]} == 0 ]]; then
  [[ ! -e "$FUSION_OUT" ]] || { echo 'New training run requires a new FUSION_OUT' >&2; exit 2; }
  if [[ "$stage" == v2 ]]; then
    : "${FUSION_V2_INIT:?Set the v1-to-v2 projection warm-start payload; see README}"
    init=(--init-from "$FUSION_V2_INIT")
  else
    : "${FUSION_V2_RUN:?Set the source V2 run containing checkpoint_00000405}"
    "$FUSION_ENV/bin/python" -B "$FUSION_RUNTIME/PrismWAMPort/s1_regraft.py" \
      --run "$FUSION_V2_RUN" --checkpoint checkpoint_00000405 \
      --target segment_residual_v3 --out "${FUSION_OUT}.init.pt"
    init=(--init-from "${FUSION_OUT}.init.pt")
  fi
fi
exec "$FUSION_ENV/bin/python" -B "$FUSION_RUNTIME/PrismWAMPort/s1_supervisor.py" \
  --root "$FUSION_RUNTIME" --manifest "$FUSION_MANIFEST" \
  --prefix-export "$FUSION_RUNTIME/prefix10500" --out "$FUSION_OUT" \
  --lock-root "$FUSION_LOCK_ROOT" --config "$code/configs/prism_fusion/$stage.json" \
  --updates "$updates" --purpose formal --calibration-receipt "$FUSION_CALIBRATION" \
  --max-gpus 8 --max-seconds "$FUSION_MAX_SECONDS" "${resume[@]}" "${init[@]}"
