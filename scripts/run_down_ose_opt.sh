#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ( ${3:-} != pc && ${3:-} != pt ) ]]; then
  printf 'Usage: %s <GPU_ID> <Phase 2B method> <pc|pt>\n' "$0" >&2
  exit 2
fi
case "$2" in
  down_ose_otsu|down_ose_qerror|down_ose_otsu_qerror|down_ose_scaling|down_ose_otsu_scaling) ;;
  *) printf 'Unknown Phase 2B method: %s\n' "$2" >&2; exit 2 ;;
esac
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_experiment.sh" "$@"
