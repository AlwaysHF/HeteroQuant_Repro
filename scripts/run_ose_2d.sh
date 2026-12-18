#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ( ${3:-} != pc && ${3:-} != pt ) ]]; then
  printf 'Usage: %s <GPU_ID> <ose_static_a8|ose_static_a8_mig|ose_token_a4|ose_token_a4_mig|ose_dynamic_a8> <pc|pt>\n' "$0" >&2
  exit 2
fi
case "$2" in
  ose_static_a8|ose_static_a8_mig|ose_token_a4|ose_token_a4_mig|ose_dynamic_a8) ;;
  *) printf 'Unknown Phase 2D method: %s\n' "$2" >&2; exit 2 ;;
esac
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_experiment.sh" "$@"
