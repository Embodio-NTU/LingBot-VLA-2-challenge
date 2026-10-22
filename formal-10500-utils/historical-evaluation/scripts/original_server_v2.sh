#!/bin/bash
set -euo pipefail
E=/var/tmp/chenyuhong/robotwin2/evaluations/lingbot_vla2_8k9k_20261017_10ep
R=/media/home/chenyuhong/lingbot
export CUDA_VISIBLE_DEVICES="$1"
export PYTHONPATH="$R/native_sources/repos/lingbot-vla-v2:$E/scripts"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export QWEN3VL_PATH="$R/models/Qwen3-VL-4B-Instruct-config"
export CUDA_HOME="$R/envs/cuda128-build"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$E/cache/torch_extensions/$1"
export XDG_CACHE_HOME="$E/cache/$1"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME"
exec "$R/envs/lingbotvla/bin/python" -u "$E/scripts/server_v2.py" "$2" "$3"
