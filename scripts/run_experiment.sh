#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! ${1:-} =~ ^[0-9]+$ ]]; then
  printf 'Usage: %s <GPU_ID> <METHOD> [pc|pt|positive group size]\n' "$0" >&2
  exit 2
fi
gpu=$1
method=$2
grain=${3:-}
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

wbits=4 abits=8 router_wbits=8 router_abits=8
attention=off fc1=none down=none
weight_method=per_channel router_method=per_channel activation=per_token
score=smooth_scale k=0 implementation=
summarize_single=0
default_out_root=$root/experiments/acl_qwen
extra=()
case "$method" in
  fp16)
    if [[ -n $grain ]]; then
      printf 'fp16 does not take a granularity\n' >&2
      exit 2
    fi
    wbits=16 abits=16 router_wbits=16 router_abits=16
    ;;
  rtn|migration|ose_only|ose_random|ose)
    extra+=(--disable_all_rotation)
    case "$method" in
      migration|ose_random|ose) fc1=act_p99 ;;
    esac
    case "$method" in
      ose_only|ose_random|ose) k=${OSE_TOPK:-64} ;;
    esac
    if [[ $method == ose_random ]]; then score=shared_random; fi
    ;;
  duquant)
    attention=on fc1=max down=duquant implementation=repo_moe_adaptation
    ;;
  eaquant)
    attention=on fc1=max down=otsu
    weight_method=per_channel_tensor router_method=per_channel_kl_top0 activation=per_tensor
    ;;
  enhanced_ose|enhanced_ose_mp|enhanced_ose_no_down|down_base|down_ose_k64|down_ose_mig_k64|down_ose_k128|down_ose_mig_k128|down_ose_otsu|down_ose_qerror|down_ose_otsu_qerror|down_ose_scaling|down_ose_otsu_scaling|ose_2c_c[0-4]|ose_static_a8|ose_static_a8_mig|ose_token_a4|ose_token_a4_mig|ose_dynamic_a8)
    attention=on fc1=act_p99 down=otsu k=${OSE_TOPK:-64}
    weight_method=per_channel_tensor router_method=per_channel_kl_top0
    extra+=(--disable_moe_gate_up_duquant_rotation)
    case "$method" in
      enhanced_ose_mp)
        extra+=(--moe_quant_plan "${PLAN_PATH:-$root/plans/qwen_routed_range/moe_quant_plan_routed_range.json}")
        ;;
      enhanced_ose_no_down) extra+=(--disable_moe_down_rotation) ;;
      ose_2c_c[0-4]|ose_static_a8|ose_static_a8_mig|ose_token_a4|ose_token_a4_mig|ose_dynamic_a8)
        summarize_single=1
        default_out_root=$root/experiments/acl_qwen_ose_2c
        down=none k=64 down_topk=64
        case "$method" in
          ose_2c_c1|ose_2c_c3) fc1=none ;;
        esac
        case "$method" in
          ose_2c_c2|ose_2c_c3) score=shared_qerror ;;
          ose_2c_c4) down_topk=32 ;;
        esac
        case "$method" in
          ose_static_a8|ose_static_a8_mig|ose_token_a4|ose_token_a4_mig|ose_dynamic_a8)
            default_out_root=$root/experiments/acl_qwen_ose_2d
            score=shared_qerror fc1=none fc1_bits=8
            case "$method" in
              *_mig) fc1=act_p99 ;;
            esac
            case "$method" in
              ose_static_a8*) fc1_act=static_tensor ;;
              ose_token_a4*) fc1_act=per_token fc1_bits=4 ;;
              ose_dynamic_a8) fc1_act=dynamic_tensor ;;
            esac
            extra+=(--fc1_act_mode "$fc1_act" --fc1_act_bits "$fc1_bits" --fc1_act_calibration minmax)
            ;;
        esac
        extra+=(--moe_outlier_isolate_activation --disable_moe_down_rotation
          --down_ose_topk "$down_topk" --down_ose_score qerror --down_ose_scaling none
          --down_ose_migration none --down_ose_beta 1.0)
        ;;
      down_*)
        default_out_root=$root/experiments/acl_qwen_down_ose
        down=none k=64 down_topk=0 down_migration=none
        case "$method" in
          *_k64) down_topk=64 ;;
          *_k128) down_topk=128 ;;
          down_ose_otsu|down_ose_qerror|down_ose_otsu_qerror|down_ose_scaling|down_ose_otsu_scaling)
            summarize_single=1
            default_out_root=$root/experiments/acl_qwen_down_ose_opt
            down_topk=64 down_score=act_p99 down_scaling=none
            case "$method" in down_ose_otsu*) down=otsu ;; esac
            case "$method" in *_qerror) down_score=qerror ;; *_scaling) down_scaling=search ;; esac
            extra+=(--down_ose_score "$down_score" --down_ose_scaling "$down_scaling" --down_ose_scaling_tokens 256)
            ;;
        esac
        if [[ $method == down_ose_mig_* ]]; then down_migration=act_p99; fi
        extra+=(--disable_moe_down_rotation --down_ose_topk "$down_topk"
          --down_ose_migration "$down_migration" --down_ose_beta 1.0)
        ;;
    esac
    ;;
  *)
    printf 'Unknown method: %s\n' "$method" >&2
    exit 2
    ;;
esac

if [[ $method != fp16 ]]; then
  case "$grain" in
    pc) group=1 ;;
    pt) group=-1 ;;
    *)
      if [[ ! $grain =~ ^[1-9][0-9]*$ ]]; then
        printf 'Specify pc, pt or a positive group size for %s\n' "$method" >&2
        exit 2
      fi
      group=$grain
      ;;
  esac
  extra+=(--weight_channel_group_size 1 --router_weight_channel_group_size 1
    --shared_expert_weight_channel_group_size 1 --moe_weight_channel_group_size "$group"
    --experiment_granularity "$grain"
    --attention_smooth "$attention" --moe_fc1_mode "$fc1" --moe_down_smooth_mode "$down"
    --w_dynamic_method "$weight_method" --router_w_dynamic_method "$router_method"
    --a_dynamic_method "$activation" --scale_search_steps 100 --act_mean_beta 1.0
    --moe_outlier_topk "$k")
  if [[ $method == ose* || $method == enhanced_ose* || $method == down_* ]]; then
    if [[ ! $k =~ ^[1-9][0-9]*$ ]]; then
      printf 'OSE_TOPK must be positive for %s\n' "$method" >&2
      exit 2
    fi
    extra+=(--moe_outlier_quant w8a8 --moe_outlier_score "$score")
  fi
  if [[ -n $implementation ]]; then
    extra+=(--experiment_implementation "$implementation")
  fi
fi

out_root=${OUT_ROOT:-$default_out_root}
batch_dir=${EXPERIMENT_BATCH_DIR:-}
if [[ -z $batch_dir ]]; then
  mkdir -p -- "$out_root"
  batch_dir="$(mktemp -d "$out_root/single_gpu${gpu}_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
fi
run_dir="$batch_dir/$method${grain:+_$grain}"
mkdir -- "$run_dir"
status_file="$run_dir/run_status.tsv"
printf '%s\t%s\tincomplete\t\n' "$method" "$grain" > "$status_file"

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export WIKITEXT2_PATH="${WIKITEXT2_PATH:-/home/linweikun/datasets/wikitext-2-raw-v1}"
test_dataset=${TEST_DATASET:-wikitext2}
tasks=${TASKS:-}
if [[ $test_dataset == wikitext2 && -z $tasks ]]; then
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

cmd=(python -u main.py
  --model "${MODEL:-/home/linweikun/models/Qwen/Qwen1.5-MoE-A2.7B}" --model_name qwen2_moe
  --experiment_method "$method" --output_dir "$run_dir"
  --calib_dataset wikitext2 --eval_ppl --test_dataset "$test_dataset" --tasks "$tasks"
  --seed "${SEED:-2}" --nsamples "${NSAMPLES:-128}" --seq_length 4096 --batch_size "${BATCH_SIZE:-1}"
  --wbits "$wbits" --abits "$abits" --router_wbits "$router_wbits" --router_abits "$router_abits"
  --group_size -1 --act_group_size -1 "${extra[@]}")

set +e
{
  printf 'cd %q\n' "$root"
  printf 'CUDA_DEVICE_ORDER=%q CUDA_VISIBLE_DEVICES=%q WIKITEXT2_PATH=%q ' "$CUDA_DEVICE_ORDER" "$gpu" "$WIKITEXT2_PATH"
  for name in HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE; do
    if [[ -v $name ]]; then printf '%s=%q ' "$name" "${!name}"; fi
  done
  printf '%q ' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}"
} 2>&1 | tee "$run_dir/run.log"
codes=("${PIPESTATUS[@]}")
set -e

rc=${codes[0]}
if (( rc == 0 )); then rc=${codes[1]}; fi
status=failed
result_files=("$run_dir"/*/results.json)
if (( rc == 0 )); then
  if [[ -s ${result_files[0]} ]]; then
    status=success
  else
    printf 'Missing results.json in %s\n' "$run_dir" | tee -a "$run_dir/run.log" >&2
    rc=1
  fi
fi
printf '%s\t%s\t%s\t%s\n' "$method" "$grain" "$status" "$rc" > "$status_file"
if (( summarize_single )) && [[ -z ${EXPERIMENT_BATCH_DIR:-} ]]; then
  summary_rc=0
  python tools/summarize_experiments.py "$batch_dir" || summary_rc=$?
  if (( rc == 0 )); then rc=$summary_rc; fi
fi
exit "$rc"
