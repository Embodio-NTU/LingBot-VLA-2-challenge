#!/usr/bin/env bash
# Build in a fresh private install; does not install drivers or download assets.
set -Eeuo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${ROBOTWIN_INSTALL:?Set a fresh private install root containing env/}"
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA 12.8 toolkit}"
python_bin="$ROBOTWIN_INSTALL/env/bin/python"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 10)'
for p in "$ROBOTWIN_INSTALL/RoboTwin" "$ROBOTWIN_INSTALL/pytorch3d"; do
  [[ ! -e "$p" ]] || { printf 'Refusing existing source: %s\n' "$p" >&2; exit 1; }
done
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-2}"
"$python_bin" -m pip install pip==25.2 setuptools==69.5.1 wheel==0.45.1
"$python_bin" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
"$python_bin" -m pip install --no-deps -r "$code/env/sim-requirements.txt"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$("$python_bin" -c 'import torch; assert torch.cuda.is_available(); print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')}"
git clone --filter=blob:none https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN_INSTALL/RoboTwin"
git -C "$ROBOTWIN_INSTALL/RoboTwin" checkout --detach ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
git -C "$ROBOTWIN_INSTALL/RoboTwin" submodule update --init --recursive
"$python_bin" -m pip install --no-deps --no-build-isolation -e "$ROBOTWIN_INSTALL/RoboTwin/XPolicyLab"
git clone https://github.com/NVlabs/curobo.git "$ROBOTWIN_INSTALL/RoboTwin/envs/curobo"
git -C "$ROBOTWIN_INSTALL/RoboTwin/envs/curobo" checkout --detach d64c4b005459db10c5dd867d8b30a87d5bda9bdb
"$python_bin" -m pip install --no-deps --no-build-isolation -e "$ROBOTWIN_INSTALL/RoboTwin/envs/curobo"
git clone https://github.com/facebookresearch/pytorch3d.git "$ROBOTWIN_INSTALL/pytorch3d"
git -C "$ROBOTWIN_INSTALL/pytorch3d" checkout --detach 75ebeeaea0908c5527e7b1e305fbc7681382db47
FORCE_CUDA=1 "$python_bin" -m pip install --no-deps --no-build-isolation "$ROBOTWIN_INSTALL/pytorch3d"
# Apply the two dependency adjustments in the pinned RoboTwin scripts/_install.sh.
"$python_bin" - <<'PY'
from pathlib import Path
import re, sapien, mplib
p = Path(sapien.__file__).resolve().parent / 'wrapper/urdf_loader.py'
s = p.read_text(); p.write_text(re.sub(r'("r")(\))( as)', r'\1, encoding="utf-8") as', s))
p = Path(mplib.__file__).resolve().parent / 'planner.py'
s = p.read_text(); p.write_text(s.replace('if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:',
                                       'if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:'))
PY
"$python_bin" -B "$code/scripts/check_environment.py" sim
if ! "$python_bin" -m pip check > "$ROBOTWIN_INSTALL/env/submission-pip-check.txt" 2>&1; then
  cat "$ROBOTWIN_INSTALL/env/submission-pip-check.txt"
  printf '%s\n' 'Review dependency metadata against env/README.md before running evaluation.'
fi
