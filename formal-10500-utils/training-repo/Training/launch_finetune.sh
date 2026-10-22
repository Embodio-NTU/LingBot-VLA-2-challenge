#!/usr/bin/env bash
set -Eeuo pipefail
exec "$(dirname -- "$0")/launch.sh" --profile finetune_v2b "$@"
