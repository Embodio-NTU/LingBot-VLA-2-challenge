#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${LINGBOT_PATHS_FILE:?Set LINGBOT_PATHS_FILE to your T-Rex paths.env}"
set -a
source "$LINGBOT_PATHS_FILE"
set +a
source "$here/../activate.sh"
"$LINGBOT_ENV/bin/python" "$here/prepare.py" "$@"
run_dir=$("$LINGBOT_ENV/bin/python" -c 'import argparse,pathlib; p=argparse.ArgumentParser();p.add_argument("--run-dir",required=True);a,_=p.parse_known_args();print(pathlib.Path(a.run_dir).expanduser().resolve())' "$@")
export PYTHONPATH="$run_dir/source${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$run_dir/cache/inductor" TRITON_CACHE_DIR="$run_dir/cache/triton"
export TORCH_EXTENSIONS_DIR="$run_dir/cache/extensions" XDG_CACHE_HOME="$run_dir/cache/xdg"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}" TORCH_NCCL_DUMP_ON_TIMEOUT=1 TORCH_NCCL_TRACE_BUFFER_SIZE=20000
ulimit -Sn 1048576
cd "$run_dir/source"
exec "$LINGBOT_ENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node=8 "$run_dir/entry/train.py" "$run_dir/config.yaml"
