"""Offline equivalent scaling search with fixed OSE columns."""

from collections import Counter
import math
import time

import torch
import torch.nn.functional as F


SCALING_CANDIDATES = (
    ("C0", "all", 0.0, 0.0),
    ("C1", "main", 0.25, 0.0),
    ("C2", "main", 0.5, 0.0),
    ("C3", "main", 0.0, 0.25),
    ("C4", "main", 0.0, 0.5),
    ("C5", "main", 0.25, 0.25),
    ("C6", "main", 0.5, 0.5),
    ("C7", "ose", 0.5, 0.0),
    ("C8", "all", 0.5, 0.5),
)


def build_scaling_candidates(act_p99, weight_max, indices, eps=1e-5):
    act = (act_p99 / (act_p99.mean() + eps)).clamp_min(eps)
    weight = (weight_max / (weight_max.mean() + eps)).clamp_min(eps)
    is_ose = torch.zeros_like(act, dtype=torch.bool)
    is_ose[indices] = True
    identity = torch.ones_like(act)
    yield identity
    for _, scope, alpha, gamma in SCALING_CANDIDATES[1:]:
        scale = (act.pow(alpha) * weight.pow(-gamma)).clamp_(0.25, 4.0)
        if scope == "main":
            scale = torch.where(is_ose, identity, scale)
        elif scope == "ose":
            scale = torch.where(is_ose, scale, identity)
        yield scale


class RoutedTokenSampler:
    """Keep a bounded CPU sample for each expert in the current layer."""

    def __init__(self, limit, seed):
        self.limit = min(limit, 256)
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.samples = {}

    def capture(self, _module, inputs, name):
        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        if not x.numel():
            return
        priority = torch.rand(x.shape[0], dtype=torch.float64, device="cpu", generator=self.generator)
        # Prefer one token from each contributing calibration sequence before filling other slots.
        priority[priority.argmax()] += 1
        if name in self.samples:
            old_priority, old_tokens = self.samples[name]
            priority = torch.cat((old_priority, priority))
            old_count = old_priority.numel()
            keep = priority.topk(min(self.limit, priority.numel())).indices.sort().values
            keep_old = keep[keep < old_count]
            keep_new = keep[keep >= old_count] - old_count
            tokens = torch.cat((old_tokens[keep_old], x.index_select(0, keep_new.to(x.device)).cpu()))
        else:
            keep = priority.topk(min(self.limit, priority.numel())).indices
            tokens = x.index_select(0, keep.to(x.device)).cpu()
        self.samples[name] = (priority[keep], tokens)


def _apply_down_scale(expert, up_ose_weight, scale):
    up, down = expert.up_proj, expert.down_proj
    up.weight.div_(scale[:, None])
    if up.bias is not None:
        up.bias.div_(scale)
    if up_ose_weight is not None:
        up_ose_weight.div_(scale[:, None])
    down.main.weight.mul_(scale[down.main_indices])
    down.ose.weight.mul_(scale[down.ose_indices])


@torch.no_grad()
def search_down_ose_scale(expert, original, bank, bank_index, tokens, act_p99, otsu_scale):
    start = time.perf_counter()
    gate, up, down = expert.gate_proj, expert.up_proj, expert.down_proj
    x = tokens.to(up.weight)

    # Reference uses the unsplit, smoothed floating expert on the same routed tokens.
    gate_fp = F.linear(x, original.gate_proj.weight.to(x),
                       None if original.gate_proj.bias is None else original.gate_proj.bias.to(x))
    up_fp = F.linear(x, original.up_proj.weight.to(x),
                     None if original.up_proj.bias is None else original.up_proj.bias.to(x))
    down_weight = original.down_proj.weight.to(x)
    reference = F.linear(expert.act_fn(gate_fp) * up_fp, down_weight, down.main.bias).float()
    weight_max = down_weight.abs().amax(dim=0).float()
    del gate_fp, up_fp, down_weight
    denominator = reference.square().sum() + 1e-12

    act_p99 = act_p99.to(device=x.device)
    if otsu_scale is not None:
        otsu_scale = otsu_scale.to(device=x.device)
        act_p99 = act_p99 / otsu_scale

    gate_q = F.linear(gate._quantize_input(x, gate.act_quantizer.quantize_minmax),
                      gate.weight_quantizer.quantize_minmax(gate.weight), gate.bias)
    up_x = up._quantize_input(x, up.act_quantizer.quantize_minmax)
    up_ose_weight = None
    if bank is not None:
        gate_ose_x = bank._quantize_input(x.index_select(-1, bank.gate_indices[bank_index]), "gate")
        gate_ose_weight = bank._quantize_weight(bank._slice_weight(bank.gate_weight, bank_index))
        gate_q = expert._add_outlier(gate_q, F.linear(gate_ose_x, gate_ose_weight))
        up_ose_x = bank._quantize_input(x.index_select(-1, bank.up_indices[bank_index]), "up")
        up_ose_weight = bank._slice_weight(bank.up_weight, bank_index)
    gate_q = expert.act_fn(gate_q)

    main_idx, ose_idx = down.main_indices, down.ose_indices
    base_main_weight = down.main.weight_quantizer.quantize_minmax(down.main.weight)
    base_ose_weight = down.ose._quantize_weight()
    losses, scales = [], []
    for (name, scope, _, _), scale in zip(SCALING_CANDIDATES, build_scaling_candidates(act_p99, weight_max, ose_idx)):
        scale = scale.to(up.weight)
        scales.append(scale)
        rows = scale[:, None]
        up_bias = None if up.bias is None else up.bias / scale
        up_q = F.linear(up_x, up.weight_quantizer.quantize_minmax(up.weight / rows), up_bias)
        if up_ose_weight is not None:
            up_ose_q = F.linear(up_ose_x, bank._quantize_weight(up_ose_weight / rows))
            up_q = expert._add_outlier(up_q, up_ose_q)
        h = gate_q * up_q

        main_x = down.main.act_quantizer.quantize_minmax(h.index_select(-1, main_idx))
        ose_x = down.ose._quantize_input(h.index_select(-1, ose_idx))
        main_weight, ose_weight = base_main_weight, base_ose_weight
        if name != "C0" and scope != "ose":
            main_weight = down.main.weight_quantizer.quantize_minmax(down.main.weight * scale[main_idx])
        if name != "C0" and scope != "main":
            ose_weight = down.ose._quantize_weight(down.ose.weight * scale[ose_idx])
        reconstructed = F.linear(main_x, main_weight, down.main.bias) + F.linear(ose_x, ose_weight)
        losses.append((reference - reconstructed.float()).square_().sum() / denominator)

    candidates = torch.stack(losses)
    best = torch.where(torch.isfinite(candidates), candidates, torch.inf).argmin().item()
    scale = scales[best]
    scale_fp32 = scale.float()
    final_scale = scale_fp32 if otsu_scale is None else scale_fp32 * otsu_scale
    values = torch.stack((candidates[0], candidates[best], scale_fp32.min(), scale_fp32.sum(), scale_fp32.max(),
                          final_scale.min(), final_scale.sum(), final_scale.max())).cpu().tolist()
    before, after, scale_min, scale_sum, scale_max, final_min, final_sum, final_max = values
    if not math.isfinite(before):
        raise FloatingPointError(f"Non-finite Down OSE Scaling identity loss for {down.main.model_name}")
    if best:
        _apply_down_scale(expert, up_ose_weight, scale)
    return {
        "candidate": SCALING_CANDIDATES[best][0], "tokens": x.shape[0],
        "before": before, "after": after, "channels": scale.numel(),
        "scale": (scale_min, scale_sum, scale_max), "final_scale": (final_min, final_sum, final_max),
        "seconds": time.perf_counter() - start,
    }


def summarize_down_ose_scaling(records, args):
    chosen = Counter(record["candidate"] for record in records)
    tokens = [record["tokens"] for record in records]
    count = len(records)
    channels = sum(record["channels"] for record in records)
    scale_stats = {}
    for key in ("scale", "final_scale"):
        stats = [record[key] for record in records]
        scale_stats[key] = {
            "min": min(v[0] for v in stats), "mean": sum(v[1] for v in stats) / channels,
            "max": max(v[2] for v in stats),
        }
    return {
        "after_otsu": args.moe_down_smooth_mode == "otsu",
        "quantizer": "minmax_proxy",
        "token_source": "layer_float_routed_calibration",
        "candidate_scale_bounds": [0.25, 4.0],
        "candidates": [
            {"id": name, "scope": scope, "alpha": alpha, "gamma": gamma}
            for name, scope, alpha, gamma in SCALING_CANDIDATES
        ],
        "candidate_counts": {name: chosen[name] for name, *_ in SCALING_CANDIDATES},
        "tokens": {"limit": min(args.down_ose_scaling_tokens, 256),
                   "min": min(tokens), "mean": sum(tokens) / count, "max": max(tokens), "total": sum(tokens)},
        "identity_fraction": chosen["C0"] / count,
        "mean_relative_error_before": sum(record["before"] for record in records) / count,
        "mean_relative_error_after": sum(record["after"] for record in records) / count,
        "residual_scale": scale_stats["scale"],
        "final_scale": scale_stats["final_scale"],
        "search_seconds": sum(record["seconds"] for record in records),
    }
