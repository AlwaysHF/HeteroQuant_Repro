# =============================================================================
# Runtime setup and imports
# =============================================================================

import os
import sys
import random
import json
import hashlib
import re
import gc
import numpy as np
import torch


# 功能: 从环境变量读取并设置 PyTorch CPU 线程数。
# 输入: 无显式参数；读取 DUQUANT_TORCH_NUM_THREADS 和 DUQUANT_TORCH_NUM_INTEROP_THREADS。
# 输出: 无返回值；副作用是修改 torch 的线程配置。
def _configure_torch_threads_from_env():
    num_threads = os.environ.get("DUQUANT_TORCH_NUM_THREADS")
    interop_threads = os.environ.get("DUQUANT_TORCH_NUM_INTEROP_THREADS")
    if num_threads:
        torch.set_num_threads(int(num_threads))
    if interop_threads:
        torch.set_num_interop_threads(int(interop_threads))


from models.LMClass import LMClass
import time
from datautils import data_cache_path, dataset_cache_source, get_loaders, save_data_cache
from pprint import pprint
import torch.nn as nn
from quantize.duquant import duquant
from quantize.down_ose import apply_down_migration, down_ose_summary, select_down_ose_indices
from quantize.int_linear import QuantLinear
from quantize.ose_activation import fc1_index_diagnostics, summarize_fc1_activation
from tqdm import tqdm
import utils
from pathlib import Path
from collections import Counter, defaultdict
from categories import subcategories, categories
from utils import *

from quantize.smooth import build_moe_fc1_smooth_scales, smooth_lm
from quantize.moe_outlier_score import (
    MOE_OUTLIER_SCORE_CHOICES,
    normalize_moe_outlier_score,
    prepare_moe_outlier_scores,
)
import logging


def _sync_cuda_for_timing():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def add_smoothing_args(parser):
    parser.add_argument("--smooth", action="store_true", help="enable legacy smoothing defaults")
    parser.add_argument("--attention_smooth", choices=("on", "off"))
    parser.add_argument("--fc1_scale_merge", default="act_mean", choices=("act_mean", "act_p99", "max"))
    parser.add_argument("--moe_fc1_mode", choices=("none", "act_mean", "act_p99", "max", "smoothquant"))
    parser.add_argument("--moe_down_smooth_mode", choices=("none", "duquant", "otsu"))
    parser.add_argument("--moe_weight_channel_group_size", type=int, help="output grouping for routed experts")
    parser.add_argument("--shared_expert_weight_channel_group_size", type=int, help="output grouping for Qwen shared expert")


def resolve_smoothing_args(args):
    args.attention_smooth = args.smooth if args.attention_smooth is None else args.attention_smooth == "on"
    args.moe_fc1_mode = args.moe_fc1_mode or (args.fc1_scale_merge if args.smooth else "none")
    args.moe_down_smooth_mode = args.moe_down_smooth_mode or ("duquant" if args.smooth else "none")
    args.smooth = args.attention_smooth or args.moe_fc1_mode != "none" or args.moe_down_smooth_mode != "none"
    args.moe_outlier_score = normalize_moe_outlier_score(args.moe_outlier_score)
    args.moe_outlier_scale_mode = (
        ("act_p99" if args.moe_fc1_mode == "none" else args.moe_fc1_mode)
        if args.moe_outlier_topk > 0 and args.moe_outlier_score == "smooth_scale" else None
    )
    for name in ("moe_weight_channel_group_size", "shared_expert_weight_channel_group_size"):
        group = getattr(args, name)
        if group is None:
            setattr(args, name, args.weight_channel_group_size)
        elif group < -1 or group == 0:
            raise ValueError(f"--{name} must be positive or -1")


def resolve_rotation_args(args):
    enabled = not args.disable_all_rotation
    args.attention_rotation = enabled and not args.disable_attention_rotation
    args.moe_gate_up_rotation = enabled and not args.disable_moe_gate_up_duquant_rotation
    args.moe_down_rotation = enabled and not args.disable_moe_down_rotation
    args.router_rotation = enabled


def validate_down_ose_args(args):
    if args.down_ose_topk < 0:
        raise ValueError("--down_ose_topk must be non-negative")
    if not args.down_ose_topk:
        if (args.down_ose_migration != "none" or args.down_ose_score != "act_p99"
                or args.down_ose_scaling != "none"):
            raise ValueError("Down OSE migration, QError and Scaling require --down_ose_topk > 0")
        return
    model_name = args.model_name or Path(args.model).name
    if "qwen" not in model_name.lower():
        raise ValueError("Down OSE currently supports Qwen2MoE")
    if args.moe_down_rotation or args.moe_down_smooth_mode == "duquant":
        raise ValueError("Down OSE requires --disable_moe_down_rotation and Down smoothing none or otsu")
    if args.moe_quant_plan or args.fast_moe_down_calibration:
        raise ValueError("Down OSE requires uniform precision and routed expert calibration")
    if (args.wbits, args.abits, args.w_dynamic_method, args.a_dynamic_method) != (
        4, 8, "per_channel_tensor", "per_token",
    ) or args.scale_search_steps <= 0:
        raise ValueError("Down OSE requires W4A8 with per_channel_tensor MSE search and per_token activation")
    if args.down_ose_migration != "none" and not (0 < args.down_ose_beta < float("inf")):
        raise ValueError("--down_ose_beta must be finite and positive")
    if (args.down_ose_score == "qerror" or args.down_ose_scaling == "search") and args.down_ose_migration != "none":
        raise ValueError("Down OSE QError and Scaling require --down_ose_migration none")
    if args.down_ose_scaling == "search":
        if args.down_ose_score != "act_p99" or args.moe_gate_up_rotation:
            raise ValueError("Down OSE Scaling requires fixed act_p99 indices and Gate/Up rotation disabled")
        if args.down_ose_scaling_tokens <= 0:
            raise ValueError("--down_ose_scaling_tokens must be positive")


def validate_gate_up_ose_args(args):
    shared_qerror = args.moe_outlier_score == "shared_qerror"
    if args.fc1_act_mode != "legacy":
        if not shared_qerror or not args.moe_outlier_isolate_activation:
            raise ValueError("Shared FC1 activation requires Shared QError and Gate/Up activation isolation")
        if (args.fc1_act_bits or args.abits) not in (4, 8) or (args.act_group_size or 0) > 0:
            raise ValueError("Shared FC1 activation requires A4 or A8 with ungrouped activations")
        if args.fast_moe_down_calibration or args.down_ose_scaling != "none":
            raise ValueError("Shared FC1 activation requires routed calibration with Down OSE Scaling disabled")
    elif args.fc1_act_bits is not None:
        raise ValueError("--fc1_act_bits requires a non-legacy --fc1_act_mode")
    if not (args.moe_outlier_isolate_activation or shared_qerror):
        return
    model_name = args.model_name or Path(args.model).name
    if "qwen" not in model_name.lower() or args.moe_outlier_topk <= 0 or args.moe_gate_up_rotation:
        raise ValueError("Gate/Up activation isolation and shared QError require Qwen OSE with Gate/Up rotation disabled")
    if shared_qerror and (
        args.moe_fc1_mode not in ("none", "act_p99") or args.moe_quant_plan
        or args.wbits != 4 or args.moe_outlier_quant != "w8a8"
        or args.w_dynamic_method != "per_channel_tensor" or args.scale_search_steps <= 0
    ):
        raise ValueError("Shared QError requires W4 MSE, W8A8 OSE, uniform precision and FC1 none or act_p99")


# =============================================================================
# MoE quantization-plan parser
# =============================================================================


# 功能: 统一规范 group size，非正数按不分组处理。
# 输入: value，可能是 None、字符串或数字形式的 group size。
# 输出: int 或 None；正数转 int，None/非正数返回 None。
def _normalize_group_size(value):
    if value is None:
        return None
    value = int(value)
    if value <= 0:
        return None
    return value


def _normalize_weight_channel_group_size(value):
    if value is None:
        return None
    value = int(value)
    if value == -1:
        return -1
    if value <= 1:
        return None
    return value


# 功能: 解析量化配置字符串，提取 abits/wbits 和可选 group size。
# 输入: quant_name，如 a4w4、w4g128-a8g128、a8g128-w4g128。
# 输出: dict 或 None；成功时返回标准化量化配置，失败时返回 None。
def _parse_quantization_name(quant_name):
    lowered = str(quant_name).lower().replace("_", "")
    legacy = re.fullmatch(r"a(\d+)w(\d+)", lowered)
    if legacy is not None:
        return {
            "quantization": lowered,
            "abits": int(legacy.group(1)),
            "wbits": int(legacy.group(2)),
        }
    w_first = re.fullmatch(r"w(\d+)g(-?\d+)-a(\d+)g(-?\d+)", lowered)
    a_first = re.fullmatch(r"a(\d+)g(-?\d+)-w(\d+)g(-?\d+)", lowered)
    if w_first is not None:
        wbits, wg, abits, ag = int(w_first.group(1)), int(w_first.group(2)), int(w_first.group(3)), int(w_first.group(4))
    elif a_first is not None:
        abits, ag, wbits, wg = int(a_first.group(1)), int(a_first.group(2)), int(a_first.group(3)), int(a_first.group(4))
    else:
        return None
    wg = _normalize_group_size(wg)
    ag = _normalize_group_size(ag)
    normalized = f"w{wbits}g{wg if wg is not None else -1}-a{abits}g{ag if ag is not None else -1}"
    return {
        "quantization": normalized,
        "abits": abits,
        "wbits": wbits,
        "act_group_size": ag,
        "weight_group_size": wg,
    }


# 功能: 读取并校验 MoE per-module 异构量化计划 JSON。
# 输入: plan_path，JSON 文件路径，支持 per_module、plan list、list 或直接 dict 格式。
# 输出: dict；键为 module_name，值为包含 abits/wbits/group size 的规范化配置。
def _load_moe_quant_plan(plan_path):
    with open(plan_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "per_module" in data:
        items = data["per_module"].items()
    elif isinstance(data, dict) and "plan" in data and isinstance(data["plan"], list):
        items = ((item["module_name"], item) for item in data["plan"])
    elif isinstance(data, list):
        items = ((item["module_name"], item) for item in data)
    elif isinstance(data, dict):
        items = data.items()
    else:
        raise ValueError(f"unsupported moe quant plan format: {plan_path}")

    plan = {}
    for module_name, item in items:
        if isinstance(item, str):
            parsed = _parse_quantization_name(item)
            if parsed is None:
                raise ValueError(f"cannot parse quantization name {item!r} for {module_name}")
            entry = parsed
        else:
            entry = dict(item)
            quant_name = entry.get("quantization") or entry.get("quant")
            parsed = _parse_quantization_name(quant_name) if quant_name else None
            if parsed is not None:
                entry.setdefault("quantization", parsed["quantization"])
                entry.setdefault("abits", parsed["abits"])
                entry.setdefault("wbits", parsed["wbits"])
            if "abits" not in entry and "a_bits" in entry:
                entry["abits"] = entry["a_bits"]
            if "wbits" not in entry and "w_bits" in entry:
                entry["wbits"] = entry["w_bits"]
            for field, aliases in (
                ("act_group_size", ("a_group_size", "activation_group_size")),
                ("weight_group_size", ("w_group_size",)),
                ("weight_channel_group_size", ("w_channel_group_size", "output_channel_group_size")),
            ):
                for alias in aliases:
                    if alias in entry:
                        entry.setdefault(field, entry[alias])
                if parsed is not None and field in parsed:
                    entry.setdefault(field, parsed[field])

        if "abits" not in entry or "wbits" not in entry:
            raise ValueError(f"missing abits/wbits in moe quant plan entry for {module_name}")
        entry["abits"] = int(entry["abits"])
        entry["wbits"] = int(entry["wbits"])
        for field, normalize in (
            ("act_group_size", _normalize_group_size),
            ("weight_group_size", _normalize_group_size),
            ("weight_channel_group_size", _normalize_weight_channel_group_size),
        ):
            if field in entry:
                entry[field] = normalize(entry[field])
        if entry["abits"] not in (4, 8, 16):
            raise ValueError(f"unsupported activation bits {entry['abits']} for {module_name}")
        if entry["wbits"] > entry["abits"]:
            raise ValueError(f"invalid plan entry {module_name}: abits must be >= wbits")
        plan[module_name] = entry
    return plan


# =============================================================================
# Pipeline stages: smooth_lm, duquant, evaluate
# =============================================================================


def needs_smooth_statistics(args):
    return getattr(args, "down_ose_topk", 0) > 0 or args.smooth or args.moe_outlier_scale_mode is not None or (
        args.moe_outlier_topk > 0 and args.moe_outlier_score in ("shared_scale", "shared_qerror")
    )


def run_smooth_lm_stage(*, lm, args, dataloader, logger, move_model=False):
    _sync_cuda_for_timing()
    smooth_start = time.perf_counter()
    if move_model:
        convert_device(lm, args.model_name)
    fc1_mode = args.moe_fc1_mode
    down_mode = args.moe_down_smooth_mode
    down_ose_topk = getattr(args, "down_ose_topk", 0)
    down_stat = "down_act_p99s"
    down_moment_stat = "down_act_second_moments"
    qwen_moment_stat = "qwen_routed_second_moments"
    raw_ose_stats = {down_stat, down_moment_stat, qwen_moment_stat}
    qerror = down_ose_topk > 0 and args.down_ose_score == "qerror"
    scaling = down_ose_topk > 0 and args.down_ose_scaling == "search"
    shared_qerror = args.moe_outlier_topk > 0 and args.moe_outlier_score == "shared_qerror"
    moe_stats_mode = "act_p99" if shared_qerror else args.moe_outlier_scale_mode or fc1_mode
    moe_stat = {"act_mean": "moe_act_means", "act_p99": "moe_act_p99s"}.get(moe_stats_mode)

    max_suffixes = []
    if args.attention_smooth:
        max_suffixes.extend((".q_proj", ".o_proj"))
    if fc1_mode in ("max", "smoothquant"):
        max_suffixes.append(".mlp.gate")
    if fc1_mode == "max" or (args.moe_outlier_topk > 0 and args.moe_outlier_score == "shared_scale"):
        max_suffixes.append(".up_proj")
    if down_mode != "none":
        max_suffixes.append(".down_proj")

    stats = {}
    missing = set()
    cache_paths = {}
    for name, suffixes in (
        (moe_stat, ()),
        ("act_scales", tuple(max_suffixes) or None),
        ("act_per_channel_scales", (".down_proj",) if down_mode == "otsu" else None),
        (down_stat, () if down_ose_topk > 0 else None),
        (down_moment_stat, () if qerror else None),
        (qwen_moment_stat, () if shared_qerror else None),
    ):
        if name is None or suffixes is None:
            continue
        # Raw OSE statistics have separate keys shared by PC and PT.
        extra = {"projections": suffixes} if suffixes else {}
        path = data_cache_path(
            args.cache_dir, "smooth_stats", args.model, args.calib_dataset, args.seq_length,
            nsamples=args.nsamples, seed=args.seed, model_name=args.model_name,
            attn_implementation=args.attn_implementation, stat_name=name, **extra,
        )
        cache_paths[name] = path
        refresh = args.refresh_act_stats_cache and (name in raw_ose_stats or not down_ose_topk)
        if not args.disable_act_stats_cache and not refresh and path.exists():
            try:
                stats[name] = torch.load(path, map_location="cpu")
                logger.info(f"load {name} from {path}")
                continue
            except Exception as exc:
                if name in raw_ose_stats:
                    raise RuntimeError(f"Cannot read {name} cache {path}; use --refresh_act_stats_cache") from exc
                logger.warning(f"failed to load {name} cache {path}: {exc}; recomputing")
        missing.add(name)

    qwen_stats_seconds = 0.0
    if missing:
        stats_start = time.perf_counter()
        collected = get_smooth_activation_stats(
            lm.model, dataloader, args.nsamples,
            collect_moe_act_mean="moe_act_means" in missing,
            collect_moe_act_p99="moe_act_p99s" in missing,
            collect_act_scales="act_scales" in missing,
            collect_act_per_channel_scales="act_per_channel_scales" in missing,
            act_scale_suffixes=tuple(max_suffixes),
            channel_scale_suffixes=(".down_proj",),
            collect_down_act_p99=down_stat in missing,
            collect_down_act_second_moment=down_moment_stat in missing,
            collect_qwen_routed_second_moments=qwen_moment_stat in missing,
        )
        if qwen_moment_stat in missing:
            qwen_stats_seconds = time.perf_counter() - stats_start
        stats.update(collected)
        if not args.disable_act_stats_cache:
            for name, value in collected.items():
                if (down_ose_topk > 0 or name == qwen_moment_stat) and not (
                    name in raw_ose_stats and args.refresh_act_stats_cache
                ):
                    # Concurrent cold runs use the same first complete raw OSE statistics.
                    published = save_data_cache(value, cache_paths[name], replace=False)
                    if name in raw_ose_stats and not published:
                        stats[name] = torch.load(cache_paths[name], map_location="cpu")
                else:
                    save_data_cache(value, cache_paths[name])

    if down_ose_topk > 0:
        args.down_ose_indices = select_down_ose_indices(lm.model, stats[down_stat], down_ose_topk)
        args.down_ose_smooth_scales = {}
    if qerror:
        args.down_ose_second_moments = stats[down_moment_stat]
        args.down_ose_qerror_overlaps = []
    if scaling:
        args.down_ose_p99 = stats[down_stat]

    fc1_scales = (
        build_moe_fc1_smooth_scales(stats[moe_stat], act_mean_beta=args.act_mean_beta, model=lm.model)
        if moe_stat else {}
    )
    act_scales = stats.get("act_scales", {})
    if args.smooth:
        act_samples, weight_scores, router_logits = {}, {}, {}
        if fc1_mode == "max":
            act_samples = get_act_samples(lm.model, dataloader, args.nsamples)
            weight_scores = get_weight_scores(lm.model)
            router_logits = get_router_logits(lm.model, dataloader, args.nsamples)
        smooth_lm(
            lm.model, act_scales, stats.get("act_per_channel_scales", ({}, {})),
            act_samples, weight_scores, router_logits,
            attention_smooth=args.attention_smooth, fc1_scale_merge=fc1_mode,
            moe_down_smooth_mode=down_mode, moe_fc1_smooth_scales=fc1_scales,
            alpha=args.alpha, otsu_ratio=args.otsu_ratio, otsu_smooth_rate=args.otsu_smooth_rate,
            logger=logger,
            qwen_down_scales=args.down_ose_smooth_scales if down_ose_topk and down_mode == "otsu" else None,
        )
        if down_ose_topk and down_mode == "otsu":
            missing_scales = args.down_ose_indices.keys() - args.down_ose_smooth_scales.keys()
            if missing_scales:
                raise ValueError(f"Missing Otsu scale for {sorted(missing_scales)[0]}")

    if shared_qerror:
        args.moe_qerror_moments = stats[qwen_moment_stat]
        args.moe_qerror_p99 = stats[moe_stat]
        args.moe_qerror_fc1_scales = fc1_scales
        args.moe_qerror_stats_seconds = qwen_stats_seconds
        args.moe_qerror_stats_cache_hit = qwen_moment_stat not in missing
        args.moe_qerror_layer_stats = []
        args.moe_shared_qerror_indices = {}
    else:
        args.moe_outlier_scores = prepare_moe_outlier_scores(
            lm.model, score_method=args.moe_outlier_score, moe_fc1_smooth_scales=fc1_scales,
            act_scales=act_scales, args=args, model_name=args.model_name, logger=logger,
        )
    if down_ose_topk > 0 and args.down_ose_migration == "act_p99":
        apply_down_migration(lm.model, stats[down_stat], args.down_ose_beta)
    if move_model:
        lm.model.cpu()
    _sync_cuda_for_timing()
    smooth_seconds = time.perf_counter() - smooth_start
    logger.info(f"[timing] smooth_seconds: {smooth_seconds:.6f}")
    return smooth_seconds


def run_duquant_stage(*, lm, duquant_args, dataloader, logger):
    _sync_cuda_for_timing()
    duquant_start = time.perf_counter()
    duquant(
        lm,
        duquant_args,
        dataloader,
        logger=logger,
    )
    _sync_cuda_for_timing()
    duquant_seconds = time.perf_counter() - duquant_start
    logger.info(f"[timing] duquant_seconds: {duquant_seconds:.6f}")
    return duquant_seconds


def _effective_quantization(model):
    groups = defaultdict(Counter)
    for name, module in model.named_modules():
        if not isinstance(module, QuantLinear):
            continue
        projection = "down_proj" if name.endswith(".down_proj.main") else name.rsplit(".", 1)[-1]
        if ".mlp.experts." in name:
            category = f"routed_{projection}"
        elif ".mlp.shared_expert." in name:
            category = f"shared_expert_{projection}"
        elif name.endswith(".mlp.gate"):
            category = "router"
        elif name.endswith(".mlp.shared_expert_gate"):
            category = "shared_expert_gate"
        elif ".self_attn." in name:
            category = f"attention_{projection}"
        else:
            continue
        weight, act = module.weight_quantizer, module.act_quantizer
        output_group = weight.weight_channel_group_size or 1
        effective_output_group = weight._effective_weight_channel_group_size(module.weight) or 1
        groups[category][(
            weight.n_bits, act.n_bits if act is not None else 16, output_group,
            effective_output_group, weight.group_size, act.act_group_size if act is not None else None,
        )] += 1

    fields = ("wbits", "abits", "weight_channel_group_size", "effective_output_group_size",
              "weight_group_size", "act_group_size")
    return {
        category: [dict(zip(fields, config), count=count) for config, count in counts.items()]
        for category, counts in sorted(groups.items())
    }



def _ose_summary(model, args):
    layers = []
    index_hash = hashlib.sha256()
    for layer_idx, layer in enumerate(model.model.layers):
        routed = layer.mlp.outlier_expert
        if routed is None:
            continue
        gate, up = routed.gate_indices.cpu(), routed.up_indices.cpu()
        for branch_indices in (gate, up):
            index_hash.update(branch_indices.numpy().astype("<u4").tobytes())
        indices = gate[0]
        same_gate_up = torch.equal(gate, up)
        same_experts = torch.equal(gate, indices.expand_as(gate)) and torch.equal(up, up[0].expand_as(up))
        entry = {"layer": layer_idx, "k": indices.numel(), "same_gate_up": same_gate_up,
                 "same_routed_experts": same_experts}
        shared = getattr(layer.mlp, "shared_outlier_expert", None)
        if shared is not None:
            shared_gate, shared_up = shared.gate_indices.cpu(), shared.up_indices.cpu()
            for branch_indices in (shared_gate, shared_up):
                index_hash.update(branch_indices.numpy().astype("<u4").tobytes())
            entry["same_shared_expert"] = (
                torch.equal(shared_gate[0], indices) and torch.equal(shared_up[0], indices)
            )
        if same_gate_up and same_experts and entry.get("same_shared_expert", True):
            entry["shared_indices"] = indices.tolist()
        layers.append(entry)
    summary = {
        "layers_enabled": len(layers), "layers": layers,
        "activation_isolated": args.moe_outlier_isolate_activation,
        "score": args.moe_outlier_score, "fc1_migration": args.moe_fc1_mode,
        "index_hash": index_hash.hexdigest(),
        "index_hash_format": "sha256_le_uint32_per_layer_routed_gate_up_shared_gate_up",
    }
    if args.moe_outlier_score == "shared_qerror":
        overlap, routed, shared, seconds = zip(*args.moe_qerror_layer_stats)
        routed_sum, shared_sum = sum(routed), sum(shared)
        total = routed_sum + shared_sum
        summary["shared_qerror"] = {
            "quantizer": "actual",
            "activation_statistics": "original_float_qwen_router_weight_squared_token_mean",
            "fc1_moment_adjusted": args.moe_fc1_mode == "act_p99",
            "raw_p99_overlap_mean": sum(overlap) / len(overlap),
            "contribution_definition": "signed_sum_over_all_layers_and_channels",
            "routed_score_sum": routed_sum, "shared_score_sum": shared_sum, "total_score_sum": total,
            "routed_fraction": routed_sum / total if total else None,
            "shared_fraction": shared_sum / total if total else None,
            "statistics_cache_hit": args.moe_qerror_stats_cache_hit,
            "statistics_pass_seconds": args.moe_qerror_stats_seconds,
            "score_seconds": sum(seconds),
        }
    return summary



def main():
    import argparse

    # =============================================================================
    # CLI arguments
    # =============================================================================

    _configure_torch_threads_from_env()
    torch.backends.cudnn.benchmark = True
    parser = argparse.ArgumentParser()
    add_smoothing_args(parser)
    parser.add_argument("--model", type=str, help="model name of model path")
    parser.add_argument("--cache_dir", default="./cache", type=str, help="cache dir of dataset, leading to faster debug")
    parser.add_argument("--output_dir", default="./log/", type=str, help="direction of logging file")
    parser.add_argument("--experiment_method")
    parser.add_argument("--experiment_implementation")
    parser.add_argument("--experiment_granularity")
    parser.add_argument("--calib_dataset",type=str,default="wikitext2",
        choices=["wikitext2", "ptb", "c4", "mix","pile"],
        help="Where to extract calibration data from.",
    )
    parser.add_argument('--test_dataset', type=str, default='wikitext2', help='dataset for testing')
    parser.add_argument("--nsamples", type=int, default=128, help="Number of calibration data samples.")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size.")
    parser.add_argument("--seed", type=int, default=2, help="Seed for sampling the calibration data.")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--eval_ppl", action="store_true")
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--wbits", type=int, default=4)
    parser.add_argument("--abits", type=int, default=4)
    parser.add_argument("--router_wbits", type=int, default=8)
    parser.add_argument("--router_abits", type=int, default=8)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument(
        "--weight_channel_group_size",
        type=int,
        default=None,
        help=(
            "number of output channels sharing one weight scale; "
            "None/1 keeps per-output-channel scales, -1 uses one tensor scale per Linear"
        ),
    )
    parser.add_argument(
        "--router_weight_channel_group_size",
        type=int,
        default=None,
        help=(
            "output-channel group size for router weights; "
            "defaults to --weight_channel_group_size when unset"
        ),
    )
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--otsu_ratio", type=float, default=0.65)
    parser.add_argument("--otsu_smooth_rate", type=float, default=0.7)
    parser.add_argument("--act_group_size", type=int, default=None)
    parser.add_argument("--disable_act_stats_cache", default=False, action="store_true", help="disable smooth activation/statistics cache")
    parser.add_argument("--refresh_act_stats_cache", default=False, action="store_true", help="recompute and overwrite smooth activation/statistics cache")
    parser.add_argument("--symmetric",default=False, action="store_true", help="symmetric quantization")
    parser.add_argument("--a_dynamic_method", type=str, default="per_token")
    parser.add_argument("--w_dynamic_method", type=str, default="per_channel")
    parser.add_argument("--model_name", type=str, default=None, help="normalized model structure name, e.g. olmoe or qwen2_moe")

    parser.add_argument("--seq_length", type=int, default=4096)
    parser.add_argument("--act_mean_beta", type=float, default=2.0, help="beta for act_mean MoE fc1 smoothing scale")
    parser.add_argument("--router_w_dynamic_method", type=str, default="per_channel", help="the dynamic_method of the gate layer's weight")
    parser.add_argument("--scale_search_steps", type=int, default=100, help="number of clipping-ratio candidates for weight scale search; 0 disables multi-trial search")
    parser.add_argument("--expert_token_num_ratio", type=float, default=2.0, help="the ratio of expect expert_token_num over average expert_token_num")
    parser.add_argument("--fast_moe_down_calibration", default=False, action="store_true", help="skip routed expert-token calibration and calibrate MoE experts with unrouted mlp.gate tokens")
    parser.add_argument("--fast_moe_calib_tokens", type=int, default=512, help="number of unrouted mlp.gate tokens used by --fast_moe_down_calibration")

    # DuQuant
    parser.add_argument("--max_rotation_step", type=int, default=256, help="max steps for rotation transformation")
    parser.add_argument("--permutation_times", type=int, default=1, help="times of permutation transformation")
    parser.add_argument("--lac", type=float, default=None, help="activation clipping ratio")
    parser.add_argument("--swc", type=float, default=None, help="static weight clipping ratio")
    parser.add_argument("--block_size", type=int, default=128, help="block size for rotation matrices")
    parser.add_argument("--disable_all_rotation", action="store_true", help="disable all quantization rotations and Hadamard transforms")
    parser.add_argument("--disable_attention_rotation", action="store_true", help="disable Attention projection rotations and Q/K Hadamard")
    parser.add_argument("--disable_moe_down_rotation", action="store_true", help="disable routed and shared expert Down rotations")
    parser.add_argument("--down_ose_topk", type=int, default=0)
    parser.add_argument("--down_ose_migration", choices=("none", "act_p99"), default="none")
    parser.add_argument("--down_ose_beta", type=float, default=1.0)
    parser.add_argument("--down_ose_score", choices=("act_p99", "qerror"), default="act_p99")
    parser.add_argument("--down_ose_scaling", choices=("none", "search"), default="none")
    parser.add_argument("--down_ose_scaling_tokens", type=int, default=256)
    parser.add_argument(
        "--disable_moe_gate_up_duquant_rotation",
        default=False,
        action="store_true",
        help="disable DuQuant rotation for MoE expert gate_proj and up_proj layers",
    )
    parser.add_argument(
        "--moe_outlier_topk",
        type=int,
        default=0,
        help="split top-k input channels from each MoE expert gate_proj and up_proj into separate column outlier branches",
    )
    parser.add_argument("--moe_outlier_isolate_activation", action="store_true",
                        help="exclude OSE columns from Qwen Gate/Up main activation calibration")
    parser.add_argument("--fc1_act_mode", choices=("legacy", "per_token", "dynamic_tensor", "static_tensor"),
                        default="legacy")
    parser.add_argument("--fc1_act_bits", type=int, choices=(4, 8))
    parser.add_argument("--fc1_act_calibration", choices=("minmax",), default="minmax")
    parser.add_argument(
        "--moe_outlier_quant",
        type=str,
        default="same",
        choices=["same", "fp16", "w16a16", "w8a8", "w4a4"],
        help="quantization mode for the layer-level MoE gate/up outlier expert bank",
    )
    parser.add_argument(
        "--moe_outlier_score",
        type=str,
        default="smooth_scale",
        choices=(*MOE_OUTLIER_SCORE_CHOICES, "shared_qerror"),
        help="score used to select MoE gate/up outlier input columns",
    )
    parser.add_argument(
        "--moe_quant_plan",
        type=str,
        default=None,
        help="JSON plan assigning per-module MoE expert gate/up/down abits and wbits",
    )

    args = parser.parse_args()

    # =============================================================================
    # Argument validation, reproducibility, and fixed runtime defaults
    # =============================================================================

    if args.moe_outlier_topk < 0:
        raise ValueError("--moe_outlier_topk must be non-negative")
    if args.weight_channel_group_size is not None and args.weight_channel_group_size == 0:
        raise ValueError("--weight_channel_group_size must be positive, -1, or unset")
    if args.router_weight_channel_group_size is not None and args.router_weight_channel_group_size == 0:
        raise ValueError("--router_weight_channel_group_size must be positive, -1, or unset")
    if args.router_weight_channel_group_size is None:
        args.router_weight_channel_group_size = args.weight_channel_group_size
    resolve_smoothing_args(args)
    resolve_rotation_args(args)
    validate_down_ose_args(args)
    validate_gate_up_ose_args(args)
    args.moe_outlier_scores = {}
    if args.fast_moe_calib_tokens <= 0:
        raise ValueError("--fast_moe_calib_tokens must be positive")
    args.moe_quant_plan_dict = {}
    if args.moe_quant_plan:
        args.moe_quant_plan_dict = _load_moe_quant_plan(args.moe_quant_plan)
        if args.experiment_granularity:
            if not any(".experts." in f".{name}" for name in args.moe_quant_plan_dict):
                raise ValueError("Experiment precision plan has no routed expert entries")
            for module_name, entry in args.moe_quant_plan_dict.items():
                is_routed = ".experts." in f".{module_name}"
                output_group = (args.moe_weight_channel_group_size if is_routed
                                else args.shared_expert_weight_channel_group_size)
                for field, expected in (
                    ("weight_channel_group_size", _normalize_weight_channel_group_size(output_group)),
                    ("weight_group_size", _normalize_group_size(args.group_size)),
                    ("act_group_size", _normalize_group_size(args.act_group_size)),
                ):
                    if field in entry and entry[field] != expected:
                        raise ValueError(f"Experiment plan changes {field} for {module_name}: {entry[field]!r}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    args.attn_implementation = "eager"
    args.quant_method = "duquant"
    args.expert_ratio = 8/64.0   # default for olmoe; updated after model load for other MoE models
    args.expert_token_num = int(args.expert_ratio * args.seq_length * args.expert_token_num_ratio)

    # =============================================================================
    # Output directory and logger
    # =============================================================================

    args.output_dir = os.path.join(args.output_dir, f"{args.model.split('/')[-1]}_w{args.wbits}a{args.abits}_Rw{args.router_wbits}a{args.router_abits}")   
    print(f"args.output_dir: {args.output_dir}")
    
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.cache_dir:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    output_dir = Path(args.output_dir)
    logger = utils.create_logger(output_dir)
    logger.info(f"args.output_dir: {args.output_dir}")
    if args.moe_quant_plan_dict:
        logger.info(
            f"loaded moe quant plan from {args.moe_quant_plan}: "
            f"{len(args.moe_quant_plan_dict)} expert projection entries"
        )
    
    # =============================================================================
    # Model loading and model-name setup
    # =============================================================================

    if args.model_name is None:
        args.model_name = args.model.split('/')[-1]
    lm = LMClass(args)
    if "qwen" in args.model_name.lower():
        args.model_name = "qwen2_moe"
    elif "olmoe" in args.model_name.lower():
        args.model_name = "olmoe"
    elif "pangumoe" in args.model_name.lower():
        args.model_name = "pangumoe"
    else:
        args.model_name = args.model_name.split('-')[0]
    if hasattr(lm.model.config, "num_experts") and hasattr(lm.model.config, "num_experts_per_tok"):
        args.expert_ratio = lm.model.config.num_experts_per_tok / lm.model.config.num_experts
        args.expert_token_num = int(args.expert_ratio * args.seq_length * args.expert_token_num_ratio)
    lm.seqlen = args.seq_length
    print(f"lm.device: {args.output_dir}")
    lm.model.eval()
    for param in lm.model.parameters():
        param.requires_grad = False
    args_for_log = argparse.Namespace(**vars(args))
    if args.moe_quant_plan_dict:
        args_for_log.moe_quant_plan_dict = f"<{len(args.moe_quant_plan_dict)} entries>"
    logger.info(args_for_log)

    # =============================================================================
    # Quantizer parameter assembly
    # =============================================================================

    args.weight_quant_params = {
        "n_bits": args.wbits,
        "per_channel_axes": [0],
        "symmetric": args.symmetric,
        "dynamic_method": args.w_dynamic_method,
        "group_size": args.group_size,
        "weight_channel_group_size": args.weight_channel_group_size,
        "swc":args.swc,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
        "scale_search_steps": args.scale_search_steps,
    }
    args.act_quant_params = {
        "n_bits":  args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "lac":args.lac,
        "act_group_size": args.act_group_size,
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
    }
    
    args.router_weight_quant_params = {
        "n_bits": args.router_wbits,
        "per_channel_axes": [0],
        "symmetric": args.symmetric,
        "dynamic_method": args.router_w_dynamic_method,
        "router_top_k": getattr(lm.model.config, "num_experts_per_tok", None),
        "group_size": args.group_size,
        "weight_channel_group_size": args.router_weight_channel_group_size,
        "swc":args.swc,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
        "scale_search_steps": args.scale_search_steps,
    }
    args.router_act_quant_params = {
        "n_bits":  args.router_abits,
        "per_channel_axes": [],
        "symmetric": False,
        "lac":args.lac,
        "act_group_size": args.act_group_size,
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
    }
    args.q_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
    }
    args.k_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
    }
    args.v_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.p_quant_params = {
        "n_bits": 16,
        "metric": "fix0to1",
    }
    dataloader = None

    # =============================================================================
    # Calibration dataset setup
    # =============================================================================

    timing = {}
    memory = {}
    if args.wbits < 16 or args.abits <16:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        logger.info("=== start quantization ===")
        dataloader_start = time.perf_counter()
        # load calibration dataset
        cache_dataloader = data_cache_path(
            args.cache_dir, "dataloader", args.model, args.calib_dataset, args.seq_length,
            seed=args.seed, nsamples=args.nsamples,
        )
        if os.path.exists(cache_dataloader):
            dataloader = torch.load(cache_dataloader)
            logger.info(f"load calibration from {cache_dataloader}")
        else:
            dataloader, _ = get_loaders(
                args.calib_dataset,
                nsamples=args.nsamples,
                seed=args.seed,
                model=args.model,
                seqlen=lm.seqlen,
            )
            save_data_cache(dataloader, cache_dataloader)
        dataloader_seconds = time.perf_counter() - dataloader_start
        timing["calibration_dataloader_seconds"] = dataloader_seconds
        logger.info(f"[timing] calibration_dataloader_seconds: {dataloader_seconds:.6f}")

        _sync_cuda_for_timing()
        calibration_start = time.perf_counter()

        # =============================================================================
        # Stage 1: Smooth_LM transform and smooth-dependent statistics
        # =============================================================================

        if needs_smooth_statistics(args):
            timing["smooth_seconds"] = run_smooth_lm_stage(
                lm=lm, args=args, dataloader=dataloader, logger=logger, move_model=True,
            )
        elif args.moe_outlier_topk > 0:
            args.moe_outlier_scores = prepare_moe_outlier_scores(
                lm.model, score_method=args.moe_outlier_score, args=args,
                model_name=args.model_name, logger=logger,
            )

        if args.moe_outlier_topk > 0 and args.moe_outlier_score != "shared_qerror" and not args.moe_outlier_scores:
            raise ValueError(
                "--moe_outlier_topk > 0 requires non-empty args.moe_outlier_scores "
                "before run_duquant_stage"
            )

        # =============================================================================
        # Stage 2: DuQuant layer-wise calibration and quantization
        # =============================================================================

        timing["duquant_seconds"] = run_duquant_stage(
            lm=lm,
            duquant_args=args,
            dataloader=dataloader,
            logger=logger,
        )
        calibration_seconds = time.perf_counter() - calibration_start
        timing["calibration_seconds"] = calibration_seconds
        logger.info(f"[timing] calibration_seconds: {calibration_seconds:.6f}")
        if torch.cuda.is_available():
            memory["peak_calibration_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30

        dataloader = None
        gc.collect()
        torch.cuda.empty_cache()

    # =============================================================================
    # Stage 3: Evaluation
    # =============================================================================

    logger.info(f"args.output_dir: {args.output_dir}")
    logger.info(f"args.tasks: {args.tasks}")
    settings = {
        key: getattr(args, key) for key in (
            "wbits", "abits", "router_wbits", "router_abits", "weight_channel_group_size",
            "router_weight_channel_group_size", "act_group_size", "smooth", "fc1_scale_merge",
            "act_mean_beta", "moe_down_smooth_mode", "moe_outlier_topk",
            "moe_outlier_quant", "moe_outlier_score", "fast_moe_down_calibration",
            "fast_moe_calib_tokens", "attention_smooth", "moe_fc1_mode", "moe_outlier_scale_mode",
            "attention_rotation", "moe_gate_up_rotation", "moe_down_rotation", "router_rotation",
            "w_dynamic_method", "a_dynamic_method", "router_w_dynamic_method", "scale_search_steps",
            "moe_weight_channel_group_size", "shared_expert_weight_channel_group_size", "lac", "swc",
        )
    }
    settings.update(
        weight_group_size=args.group_size,
        symmetric=args.symmetric,
        weight_zero_point_mode="symmetric" if args.symmetric else "affine",
        activation_zero_point_mode="affine",
        gate_up_rotation=args.moe_gate_up_rotation,  # Preserve the Phase 1A JSON field.
        moe_outlier_isolate_activation=args.moe_outlier_isolate_activation,
        qk_hadamard=args.attention_rotation,
        shared_expert_gate_rotation=args.router_rotation if args.model_name == "qwen2_moe" else None,
        layer_shared_ose_indices=(
            args.moe_outlier_topk > 0 and args.moe_outlier_score in ("smooth_scale", "shared_random", "shared_qerror")
        ),
        mixed_precision=bool(args.moe_quant_plan_dict),
        moe_quant_plan=args.moe_quant_plan,
    )
    result = {"model_name": args.model_name, "model_path": args.model, "quantization": settings}
    if args.experiment_method:
        result.update(method=args.experiment_method, seed=args.seed)
    if args.experiment_implementation:
        result["implementation"] = args.experiment_implementation
    if args.experiment_granularity:
        result.update(granularity=args.experiment_granularity, granularity_scope="routed_experts")
    if timing:
        result["calibration"] = {
            "dataset": args.calib_dataset,
            "dataset_source": dataset_cache_source(args.calib_dataset),
            "seed": args.seed,
            "nsamples": args.nsamples,
            "seq_length": args.seq_length,
        }
        result["effective_quantization"] = _effective_quantization(lm.model)
        if args.moe_outlier_topk > 0:
            result["ose"] = _ose_summary(lm.model, args)
        if args.down_ose_topk > 0 or args.experiment_method == "down_base":
            result["down_ose"] = down_ose_summary(lm.model, args)
        if args.fc1_act_mode != "legacy":
            fc1_activation = summarize_fc1_activation(args)
            reference_root = Path(__file__).resolve().parent / "experiments" / "acl_qwen_ose_2c"
            fc1_activation.update(fc1_index_diagnostics(result, reference_root))
            result["fc1_activation"] = fc1_activation
    else:
        result["quantization"] = {"wbits": 16, "abits": 16, "router_wbits": 16, "router_abits": 16}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    evaluation = evaluate(lm, args, logger)
    if torch.cuda.is_available():
        memory["peak_evaluation_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    if memory:
        result["memory"] = memory
    timing.update(evaluation.pop("timing"))
    result.update(evaluation, timing=timing)
    if args.eval_ppl:
        result["ppl_seq_length"] = lm.seqlen
    (output_dir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    print(sys.argv)
    main()
