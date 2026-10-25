#!/usr/bin/env bash
set -Eeuo pipefail
# Select baseline_initial or baseline_resume1k explicitly.
exec "$(dirname -- "$0")/launch.sh" "$@"
