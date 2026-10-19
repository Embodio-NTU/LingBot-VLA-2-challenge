#!/usr/bin/env bash
set -Eeuo pipefail
# Select baseline_initial, baseline_resume1k or baseline_10k explicitly.
exec "$(dirname -- "$0")/launch.sh" "$@"
