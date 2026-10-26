#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${LINGBOT_PATHS_FILE:?Set LINGBOT_PATHS_FILE to your local paths.env}"
set -a
source "$LINGBOT_PATHS_FILE"
set +a
source "$here/activate.sh"
# All launcher options go to prepare.py. Existing directories are refused.
"$LINGBOT_ENV/bin/python" "$here/prepare.py" "$@"
run_dir=$("$LINGBOT_ENV/bin/python" -c 'import argparse,pathlib; p=argparse.ArgumentParser(); p.add_argument("--run-dir",required=True); a,_=p.parse_known_args(); print(pathlib.Path(a.run_dir).expanduser().resolve())' "$@")
export LINGBOT_ROOT="$run_dir/data-view"
export AUG_SOURCE="$run_dir/source"
export AUG_ORIGINAL_SOURCE="$here/../lingbot-vla-v2"
export PYTHONPATH="$run_dir/source${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
cache_root="${CACHE_ROOT:-$run_dir/cache}"
export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor" TRITON_CACHE_DIR="$cache_root/triton"
export TORCH_EXTENSIONS_DIR="$cache_root/torch_extensions" XDG_CACHE_HOME="$cache_root/xdg"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME/torch/kernels"
export TMPDIR=$(mktemp -d /tmp/lingbot.XXXXXXXX)
unset LINGBOT_UNSEEN_TEXTURE_ORACLE
if [[ $(ulimit -Hn) == unlimited ]] || (( $(ulimit -Hn) >= 65536 )); then ulimit -Sn 65536; fi
cd "$run_dir/source"
exec "$LINGBOT_ENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" "$here/train.py" "$run_dir/config.yaml"
