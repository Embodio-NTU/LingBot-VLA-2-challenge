#!/usr/bin/env bash
# Install into a newly created, private Python 3.12 environment.
set -Eeuo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${MODEL_ENV:?Set MODEL_ENV to a new Python 3.12 environment}"
: "${FLASH_ATTN_WHEEL:?Download and verify the wheel described in env/flash-attn-wheel.json}"
python_bin="$MODEL_ENV/bin/python"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
"$python_bin" -m pip install pip==25.2 setuptools==80.9.0 wheel==0.45.1
"$python_bin" -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$python_bin" -m pip install --no-deps -r "$code/env/model-requirements.txt"
"$python_bin" - "$FLASH_ATTN_WHEEL" "$code/env/flash-attn-wheel.json" <<'PY'
import hashlib, json, pathlib, sys, torch
p = pathlib.Path(sys.argv[1]); m = json.loads(pathlib.Path(sys.argv[2]).read_text())
assert p.name == m['name'] and p.stat().st_size == m['size'], 'Wrong FlashAttention wheel'
assert hashlib.sha256(p.read_bytes()).hexdigest() == m['digest'].split(':')[1], 'Wheel checksum mismatch'
assert torch.__version__.split('+')[0] == '2.8.0' and torch.version.cuda == '12.8'
assert torch._C._GLIBCXX_USE_CXX11_ABI is True
PY
"$python_bin" -m pip install --no-deps "$FLASH_ATTN_WHEEL" \
  'lerobot @ https://github.com/huggingface/lerobot/archive/refs/tags/v0.4.2.tar.gz' \
  'utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183'
"$python_bin" -m pip install --no-deps --no-build-isolation -e "$code/src/lingbot-vla-v2" \
  -e "$code/src/lingbot-vla-v2/lingbotvla/models/vla/vision_models/lingbot-depth" \
  -e "$code/src/lingbot-vla-v2/lingbotvla/models/vla/vision_models/MoGe"
"$python_bin" -B "$code/scripts/check_environment.py" model
if ! "$python_bin" -m pip check > "$MODEL_ENV/submission-pip-check.txt" 2>&1; then
  cat "$MODEL_ENV/submission-pip-check.txt"
  printf '%s\n' 'Compare these metadata conflicts with env/README.md; this is not a clean pip-check result.'
fi
