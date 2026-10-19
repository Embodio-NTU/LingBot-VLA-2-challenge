#!/usr/bin/env bash
# Source after loading your paths.env. Does not modify/install any environment.
: "${LINGBOT_ENV:?Set LINGBOT_ENV to the existing training environment prefix}"
[[ -x "$LINGBOT_ENV/bin/python" ]] || { echo "Missing $LINGBOT_ENV/bin/python" >&2; return 2; }
export PATH="$LINGBOT_ENV/bin:${CUDA_HOME:+$CUDA_HOME/bin:}$PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="${RUNTIME_LIBS:+$RUNTIME_LIBS:}${LINGBOT_ENV}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
