#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
code=$(cd -- "$here/../.." && pwd)
if [[ "${1:-}" == --help || $# == 0 ]]; then
  echo 'Usage: train.sh [--variant prism_fusion] v2|v3 [--resume] [--init historical-projection|random]'
  echo 'Fresh V2 requires --init. Historical-projection requires FUSION_V2_INIT; random forbids initializer paths/lineage overrides.'
  echo 'Fresh V3 requires FUSION_V2_RUN with checkpoint_00000405. Resume forbids initialization options.'
  echo 'Required: FUSION_ENV FUSION_RUNTIME FUSION_MANIFEST FUSION_CALIBRATION FUSION_OUT FUSION_LOCK_ROOT FUSION_MAX_SECONDS'
  exit 0
fi
stage=$1; shift
resume=(); choice=''
while [[ $# != 0 ]]; do
  case "$1" in
    --resume) [[ ${#resume[@]} == 0 ]] || { echo 'Duplicate --resume' >&2; exit 2; }; resume=(--resume); shift ;;
    --init) [[ -z "$choice" && $# -ge 2 ]] || { echo 'Duplicate/missing --init' >&2; exit 2; }; choice=$2; shift 2 ;;
    *) echo "Unexpected argument: $1" >&2; exit 2 ;;
  esac
done
case "$stage" in v2) updates=405 ;; v3) updates=500 ;; *) echo 'Choose v2 or v3' >&2; exit 2 ;; esac
if [[ ${#resume[@]} != 0 ]]; then
  [[ -z "$choice${FUSION_V2_INIT:-}${FUSION_V2_RUN:-}${FUSION_INIT_SOURCE_RUN:-}${FUSION_LINEAGE_MODE:-}" ]] || {
    echo 'Resume restores saved initialization; unset initializer paths/lineage options and omit --init' >&2; exit 2; }
elif [[ "$stage" == v2 ]]; then
  [[ -z "${FUSION_V2_RUN:-}" ]] || { echo 'FUSION_V2_RUN is only for V3' >&2; exit 2; }
  case "$choice" in
    historical-projection)
      : "${FUSION_V2_INIT:?Historical projection requires an explicit verified initializer}"
      [[ -z "${FUSION_INIT_SOURCE_RUN:-}" && "${FUSION_LINEAGE_MODE:-historical}" == historical ]] || {
        echo 'Historical projection requires the pinned original asset; source overrides are only for V3' >&2; exit 2; } ;;
    random) [[ -z "${FUSION_V2_INIT:-}${FUSION_INIT_SOURCE_RUN:-}${FUSION_LINEAGE_MODE:-}" ]] || {
      echo 'Random initialization conflicts with initializer paths or lineage overrides' >&2; exit 2; } ;;
    *) echo 'Fresh V2 requires --init historical-projection or --init random; no fallback' >&2; exit 2 ;;
  esac
else
  [[ -z "$choice${FUSION_V2_INIT:-}" ]] || { echo 'V3 uses its V2 run, not a V2 initialization option/path' >&2; exit 2; }
  : "${FUSION_V2_RUN:?Set the source V2 run containing checkpoint_00000405}"
fi
: "${FUSION_ENV:?}" "${FUSION_RUNTIME:?}" "${FUSION_MANIFEST:?}" "${FUSION_CALIBRATION:?}"
: "${FUSION_OUT:?}" "${FUSION_LOCK_ROOT:?}" "${FUSION_MAX_SECONDS:?}"
export PYTHONPATH="$FUSION_RUNTIME/PrismWAMPort:$FUSION_RUNTIME/PrismWAM/src"
export PRISMWAM_WEIGHTS_ROOT="$FUSION_RUNTIME/weights"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
init=(); execution=()
if [[ -n "${FUSION_EXECUTION_PLAN:-}" ]]; then
  [[ "$stage" == v3 && ${#resume[@]} != 0 ]] || { echo 'Execution plan requires V3 --resume' >&2; exit 2; }
  execution=(--execution-plan "$FUSION_EXECUTION_PLAN")
fi
mkdir -p "$FUSION_LOCK_ROOT"
if [[ ${#resume[@]} == 0 ]]; then
  [[ ! -e "$FUSION_OUT" ]] || { echo 'New training run requires a new FUSION_OUT' >&2; exit 2; }
  if [[ "$stage" == v2 && "$choice" == historical-projection ]]; then
    init=(--init-from "$FUSION_V2_INIT")
  elif [[ "$stage" == v3 ]]; then
    "$FUSION_ENV/bin/python" -B "$FUSION_RUNTIME/PrismWAMPort/s1_regraft.py" \
      --run "$FUSION_V2_RUN" --checkpoint checkpoint_00000405 \
      --target segment_residual_v3 --out "${FUSION_OUT}.init.pt"
    init=(--init-from "${FUSION_OUT}.init.pt")
  fi
  if [[ ${#init[@]} != 0 ]]; then
    identity_args=()
    if [[ -n "${FUSION_INIT_SOURCE_RUN:-}" ]]; then identity_args=(--expected-source-run "$FUSION_INIT_SOURCE_RUN"); fi
    "$FUSION_ENV/bin/python" -B "$here/training_identity.py" initializer \
      --path "${init[1]}" --stage "$stage" --mode "${FUSION_LINEAGE_MODE:-historical}" "${identity_args[@]}"
  fi
fi
exec "$FUSION_ENV/bin/python" -B "$FUSION_RUNTIME/PrismWAMPort/s1_supervisor.py" \
  --root "$FUSION_RUNTIME" --manifest "$FUSION_MANIFEST" \
  --prefix-export "$FUSION_RUNTIME/prefix10500" --out "$FUSION_OUT" \
  --lock-root "$FUSION_LOCK_ROOT" --config "$code/configs/prism_fusion/$stage.json" \
  --updates "$updates" --purpose formal --calibration-receipt "$FUSION_CALIBRATION" \
  --max-gpus 8 --max-seconds "$FUSION_MAX_SECONDS" "${resume[@]}" "${init[@]}" "${execution[@]}"
