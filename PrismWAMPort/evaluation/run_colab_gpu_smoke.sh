#!/bin/bash
# Run only after private CPU staging has been materialized and verified.
# Runtime allocation/release is owned by the invoking agent, not this script.
set -euo pipefail
EVAL_ROOT=${1:-/content/prism_eval_s15}
EVAL_RUN=${2:-$EVAL_ROOT/results/g4_step15_$(date -u +%Y%m%dT%H%M%SZ)}
EVAL_CONFIG=${3:-demo_clean}
EVAL_SEED=${4:-100001}
case "$EVAL_CONFIG" in
  demo_clean) EVAL_EPISODE=clean_seen ;;
  demo_randomized) EVAL_EPISODE=randomized_unseen ;;
  *) echo "Unsupported smoke configuration: $EVAL_CONFIG" >&2; exit 2 ;;
esac
cd "$EVAL_ROOT"
export PYTHONPATH="$EVAL_ROOT/runtime-extra:$EVAL_ROOT/PrismWAMPort:$EVAL_ROOT/PrismWAM/src:$EVAL_ROOT"
export PRISMWAM_WEIGHTS_ROOT="$EVAL_ROOT/weights"
export EVAL_ROOT
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$EVAL_RUN"
(cd "$EVAL_ROOT/robotwin" && "$EVAL_ROOT/sim-env/bin/python" script/update_embodiment_config_path.py) > "$EVAL_RUN/robotwin_config_generation.log" 2>&1
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv > "$EVAL_RUN/hardware.csv"
"$EVAL_ROOT/env/bin/python" - <<'PY'
import json,torch,os
from pathlib import Path
r=Path(os.environ['EVAL_ROOT'])
assert torch.cuda.is_available()
assert torch.cuda.mem_get_info()[0]>=72*1024**3, 'Insufficient headroom: do not attempt blind loading'
assert json.loads((r/'frozen_verified.json').read_text())['status']=='PASS'
assert json.loads((r/'teacher_sim_verified.json').read_text())['status']=='PASS'
assert json.loads((r/'cpu_stage_verification.json').read_text())['status']=='PASS'
PY
timeout 90s "$EVAL_ROOT/sim-env/bin/python" "$EVAL_ROOT/gpu_render_preflight.py" --out "$EVAL_RUN/gpu_preflight.json" > "$EVAL_RUN/gpu_preflight.log" 2>&1
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 > "$EVAL_RUN/gpu_samples.csv" &
GPU_MONITOR_PID=$!
"$EVAL_ROOT/env/bin/python" "$EVAL_ROOT/serve_s1_eval.py" --root "$EVAL_ROOT" --out "$EVAL_RUN/policy" --max-chunks 40 > "$EVAL_RUN/policy.log" 2>&1 &
POLICY_PID=$!
cleanup() {
  if kill -0 "$POLICY_PID" 2>/dev/null; then kill -TERM "$POLICY_PID"; wait "$POLICY_PID" || true; fi
  if kill -0 "$GPU_MONITOR_PID" 2>/dev/null; then kill -TERM "$GPU_MONITOR_PID"; wait "$GPU_MONITOR_PID" || true; fi
}
trap cleanup EXIT
# Model materialization must finish promptly; this is not an asset download step.
for ((i=0;i<360;i++)); do
  if grep -q '^POLICY_READY$' "$EVAL_RUN/policy.log"; then break; fi
  kill -0 "$POLICY_PID" || { cat "$EVAL_RUN/policy.log"; exit 1; }
  sleep 1
done
grep -q '^POLICY_READY$' "$EVAL_RUN/policy.log" || { echo 'Model startup exceeded six-minute bound'; exit 1; }
timeout --signal=TERM --kill-after=30s 1200s "$EVAL_ROOT/sim-env/bin/python" "$EVAL_ROOT/run_robotwin_smoke.py" --robotwin "$EVAL_ROOT/robotwin" --out "$EVAL_RUN/$EVAL_EPISODE" --config "$EVAL_CONFIG" --seed "$EVAL_SEED" --max-actions 400 > "$EVAL_RUN/rollout.log" 2>&1
wait "$POLICY_PID"
