#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! ${1:-} =~ ^[0-9]+$ ]]; then
  printf 'Usage: %s <GPU_ID> <basic|enhanced|all|down_ose|down_ose_opt[_selection|_scaling]|ose_2c|ose_2d> [pc|pt]\n' "$0" >&2
  exit 2
fi
gpu=$1
suite=$2
grain=${3:-}
case "$grain" in
  '') grains=(pc pt) ;;
  pc|pt) grains=("$grain") ;;
  *) printf 'Suite granularity must be pc or pt\n' >&2; exit 2 ;;
esac
basic=(rtn migration ose_only ose_random ose)
enhanced=(duquant eaquant enhanced_ose enhanced_ose_mp enhanced_ose_no_down)
experiment_root=acl_qwen
record_batch_status=0
case "$suite" in
  basic) methods=("${basic[@]}") ;;
  enhanced) methods=("${enhanced[@]}") ;;
  all) methods=("${basic[@]}" "${enhanced[@]}") ;;
  down_ose)
    methods=(down_base down_ose_k64 down_ose_mig_k64 down_ose_k128 down_ose_mig_k128)
    experiment_root=acl_qwen_down_ose
    ;;
  down_ose_opt|down_ose_opt_selection|down_ose_opt_scaling)
    selection=(down_ose_otsu down_ose_qerror down_ose_otsu_qerror)
    scaling=(down_ose_scaling down_ose_otsu_scaling)
    case "$suite" in
      *_selection) methods=("${selection[@]}") ;;
      *_scaling) methods=("${scaling[@]}") ;;
      *) methods=("${selection[@]}" "${scaling[@]}") ;;
    esac
    record_batch_status=1
    experiment_root=acl_qwen_down_ose_opt
    ;;
  ose_2c)
    methods=(ose_2c_c0 ose_2c_c1 ose_2c_c2 ose_2c_c3 ose_2c_c4)
    record_batch_status=1
    experiment_root=acl_qwen_ose_2c
    ;;
  ose_2d)
    methods=(ose_static_a8 ose_static_a8_mig ose_token_a4 ose_token_a4_mig ose_dynamic_a8)
    record_batch_status=1
    experiment_root=acl_qwen_ose_2d
    ;;
  *) printf 'Unknown suite: %s\n' "$suite" >&2; exit 2 ;;
esac

jobs=()
if [[ ( $suite == basic || $suite == all ) && $grain != pt ]]; then jobs+=(fp16); fi
for g in "${grains[@]}"; do
  for method in "${methods[@]}"; do jobs+=("$method:$g"); done
done

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
out_root=${OUT_ROOT:-$root/experiments/$experiment_root}
mkdir -p -- "$out_root"
export EXPERIMENT_BATCH_DIR
EXPERIMENT_BATCH_DIR="$(mktemp -d "$out_root/${suite}_gpu${gpu}_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
printf 'Batch directory: %s\n' "$EXPERIMENT_BATCH_DIR"
if (( record_batch_status )); then
  batch_status_file="$EXPERIMENT_BATCH_DIR/batch_status.tsv"
  printf 'status\ttotal\tsucceeded\tfailed\tsummary_exit_code\n' > "$batch_status_file"
  printf 'incomplete\t%s\t0\t0\t\n' "${#jobs[@]}" >> "$batch_status_file"
fi

ok=0
failed=()
summary_rc=0
for i in "${!jobs[@]}"; do
  job=${jobs[i]}
  args=("$gpu" "${job%%:*}")
  if [[ $job == *:* ]]; then args+=("${job#*:}"); fi
  printf '[%d/%d] GPU %s  %s  %s\n' "$((i + 1))" "${#jobs[@]}" "$gpu" "${args[1]}" "${args[2]:-}"
  if bash scripts/run_experiment.sh "${args[@]}"; then
    ok=$((ok + 1))
  else
    rc=$?
    failed+=("$job (exit $rc)")
  fi
  summary_rc=0
  python tools/summarize_experiments.py "$EXPERIMENT_BATCH_DIR" || summary_rc=$?
done

printf 'GPU %s: %d/%d succeeded; %d failed\n' "$gpu" "$ok" "${#jobs[@]}" "${#failed[@]}"
if (( ${#failed[@]} )); then printf '  %s\n' "${failed[@]}"; fi
if (( summary_rc != 0 )); then printf 'Summary update failed (exit %s)\n' "$summary_rc" >&2; fi
if (( record_batch_status )); then
  batch_status=failed
  if (( ${#failed[@]} == 0 && summary_rc == 0 )); then batch_status=success; fi
  {
    printf 'status\ttotal\tsucceeded\tfailed\tsummary_exit_code\n'
    printf '%s\t%s\t%s\t%s\t%s\n' "$batch_status" "${#jobs[@]}" "$ok" "${#failed[@]}" "$summary_rc"
  } > "$batch_status_file.tmp"
  mv -f -- "$batch_status_file.tmp" "$batch_status_file"
fi
(( ${#failed[@]} == 0 && summary_rc == 0 ))
