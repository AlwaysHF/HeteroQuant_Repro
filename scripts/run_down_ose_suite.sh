#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ( ${2:-} != pc && ${2:-} != pt ) ]]; then
  printf 'Usage: %s <GPU_ID> <pc|pt>\n' "$0" >&2
  exit 2
fi
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_suite.sh" "$1" down_ose "$2"
