#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ${2:-} != ose_2c_c[0-4] || ( ${3:-} != pc && ${3:-} != pt ) ]]; then
  printf 'Usage: %s <GPU_ID> <ose_2c_c0|ose_2c_c1|ose_2c_c2|ose_2c_c3|ose_2c_c4> <pc|pt>\n' "$0" >&2
  exit 2
fi
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_experiment.sh" "$@"
