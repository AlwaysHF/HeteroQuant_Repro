#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ( ${2:-} != pc && ${2:-} != pt ) ]]; then
  printf 'Usage: %s <GPU_ID> <pc|pt> [selection|scaling]\n' "$0" >&2
  exit 2
fi
case "${3:-}" in
  '') suite=down_ose_opt ;;
  selection|scaling) suite=down_ose_opt_$3 ;;
  *) printf 'Unknown Phase 2B subset: %s\n' "$3" >&2; exit 2 ;;
esac
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_suite.sh" "$1" "$suite" "$2"
