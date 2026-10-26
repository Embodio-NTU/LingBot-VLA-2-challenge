#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
variant=lingbot_d16250
if [[ "${1:-}" == --variant ]]; then
  variant=${2:?Missing variant}; shift 2
fi
case "$variant" in
  prism_fusion) exec bash "$here/src/fusion/train.sh" "$@" ;;
  lingbot_d16250) ;;
  *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
exec "$here/src/Training/launch.sh" "$@"
