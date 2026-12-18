#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ${2:-} != down_* || ( ${3:-} != pc && ${3:-} != pt ) ]]; then
  printf 'Usage: %s <GPU_ID> <Down OSE method> <pc|pt>\n' "$0" >&2
  exit 2
fi
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_experiment.sh" "$@"
