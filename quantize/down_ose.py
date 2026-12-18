"""Independent Down Projection OSE for routed and shared experts."""

import hashlib
import struct
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantize.int_linear import QuantLinear
from quantize.ose_fake_quant import fake_quant
from quantize.ose_scaling import summarize_down_ose_scaling
from quantize.ose_selection import compute_mse_qerror_score


def iter_down_ose_experts(mlp):
    for index, expert in enumerate(mlp.experts):
        yield f"experts.{index}", expert
    if hasattr(mlp, "shared_expert"):
        yield "shared_expert", mlp.shared_expert


def _named_experts(model):
    for layer_index, layer in enumerate(model.model.layers):
        for name, expert in iter_down_ose_experts(layer.mlp):
            yield f"model.layers.{layer_index}.mlp.{name}.down_proj", expert


def select_down_ose_indices(model, act_p99, topk):
    experts = dict(_named_experts(model))
    missing = experts.keys() - act_p99.keys()
    if missing:
        names = ", ".join(sorted(missing)[:8])
        raise ValueError(f"Down OSE P99 missing for {len(missing)} experts with no tokens: {names}")
    indices = {}
    for name, expert in experts.items():
        width = expert.down_proj.in_features
        if topk >= width:
            raise ValueError(f"Down OSE topk={topk} must be smaller than {name} input width {width}")
        # Break equal P99 scores by channel order across all runs.
        indices[name] = torch.argsort(act_p99[name], descending=True, stable=True)[:topk].clone()
    return indices


@torch.no_grad()
def apply_down_migration(model, act_p99, beta):
    from quantize.smooth import normalize_moe_activation_scale, scale_fc_fc

    for name, expert in _named_experts(model):
        down = expert.down_proj
        scale = normalize_moe_activation_scale(act_p99[name].to(down.weight), beta)
        scale_fc_fc(expert.up_proj, down, scale)


class DownOSEBranch(nn.Module):
    weight_bits = 8
    act_bits = 8

    def __init__(self, weight, symmetric):
        super().__init__()
        self.register_buffer("weight", weight)
        self.symmetric = symmetric
        self.weight_quantized = False
        self.set_quant_state(False, False)

    def set_quant_state(self, weight_quant, act_quant):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant

    def _quantize_weight(self, weight=None):
        weight = self.weight if weight is None else weight
        return fake_quant(weight, self.weight_bits, dim=1, symmetric=self.symmetric)

    def _quantize_input(self, x):
        return fake_quant(x, self.act_bits, dim=-1)

    def quantize_weight_inplace(self):
        if not self.weight_quantized:
            self.weight = self._quantize_weight()
            self.weight_quantized = True

    def forward(self, x):
        if self.use_act_quant:
            x = self._quantize_input(x)
        weight = self._quantize_weight() if self.use_weight_quant and not self.weight_quantized else self.weight
        return F.linear(x, weight)


class DownOSEProjection(nn.Module):
    def __init__(self, projection, indices, weight_quant_params, act_quant_params, name):
        super().__init__()
        weight = projection.weight.detach()
        ose_indices = indices.to(weight.device)
        is_main = torch.ones(projection.in_features, device=weight.device, dtype=torch.bool)
        is_main[ose_indices] = False
        self.register_buffer("main_indices", is_main.nonzero(as_tuple=True)[0])
        self.register_buffer("ose_indices", ose_indices)

        main = nn.Linear(self.main_indices.numel(), projection.out_features, bias=False,
                         device="meta", dtype=weight.dtype)
        main.weight = nn.Parameter(weight.index_select(1, self.main_indices), requires_grad=False)
        main.bias = projection.bias
        self.main = QuantLinear(main, weight_quant_params, act_quant_params, name, rotate=False)
        self.ose = DownOSEBranch(weight.index_select(1, self.ose_indices), weight_quant_params["symmetric"])

    def forward(self, x):
        x_main = x.index_select(-1, self.main_indices)
        x_ose = x.index_select(-1, self.ose_indices)
        return self.main(x_main) + self.ose(x_ose)


@torch.no_grad()
def select_down_qerror_indices(projection, second_moment, weight_params, topk, device, smooth_scale=None):
    weight = projection.weight.detach().to(device)
    second_moment = second_moment.to(device)
    if smooth_scale is not None:
        second_moment = second_moment / smooth_scale.to(device).square()
    scores = compute_mse_qerror_score(weight, second_moment, weight_params, DownOSEBranch.weight_bits)
    return torch.argsort(scores, descending=True, stable=True)[:topk].cpu()


def down_ose_summary(model, args):
    summary = {"enabled": args.down_ose_topk > 0, "topk": args.down_ose_topk,
               "migration": args.down_ose_migration, "beta": args.down_ose_beta}
    if not summary["enabled"]:
        return summary

    layers = []
    all_indices = hashlib.sha256()
    configs = {"routed": Counter(), "shared": Counter()}
    for layer_index, layer in enumerate(model.model.layers):
        layer_indices = hashlib.sha256()
        counts = Counter()
        for name, expert in iter_down_ose_experts(layer.mlp):
            down = expert.down_proj
            if not isinstance(down, DownOSEProjection):
                raise RuntimeError(f"Missing Down OSE in layer {layer_index}, {name}")
            indices = down.ose_indices.cpu().tolist()
            packed = struct.pack(f"<{len(indices)}I", *indices)
            layer_indices.update(packed)
            all_indices.update(packed)
            kind = "shared" if name == "shared_expert" else "routed"
            weight, act = down.main.weight_quantizer, down.main.act_quantizer
            configs[kind][(
                weight.n_bits, act.n_bits, weight.weight_channel_group_size or 1,
                weight._effective_weight_channel_group_size(down.main.weight) or 1,
                down.main.in_features, down.ose.weight_bits, down.ose.act_bits, down.ose.weight.shape[1],
                weight.group_size, act.act_group_size, weight.symmetric, down.ose.symmetric,
            )] += 1
            counts[kind] += 1
        layers.append({"layer": layer_index, "index_hash": layer_indices.hexdigest(),
                       "routed_expert_count": counts["routed"], "shared_expert_count": counts["shared"]})

    fields = ("main_wbits", "main_abits", "main_weight_channel_group_size",
              "main_effective_output_group_size", "main_input_width", "ose_wbits", "ose_abits", "ose_input_width",
              "main_weight_input_group_size", "main_act_input_group_size", "main_symmetric", "ose_symmetric")
    summary.update(
        score=args.down_ose_score, original_down_smooth=args.moe_down_smooth_mode,
        scaling=args.down_ose_scaling, quant="w8a8", index_scope="per_expert", activation_split=True,
        routed_expert_count=sum(configs["routed"].values()),
        shared_expert_count=sum(configs["shared"].values()),
        effective_quantization={
            kind: [dict(zip(fields, config), count=count) for config, count in counts.items()]
            for kind, counts in configs.items()
        },
        index_hash=all_indices.hexdigest(), index_hash_format="sha256_le_uint32_layer_routed_shared",
        layers=layers,
    )
    if args.down_ose_score == "qerror":
        overlaps = args.down_ose_qerror_overlaps
        summary.update(
            activation_statistics="original_float_routed_down_input_second_moment",
            qerror_otsu_adjusted=args.moe_down_smooth_mode == "otsu",
            qerror_quantizer="actual",
            qerror_weight_scope="unsplit",
            qerror_low_quantizer="mse_tensor",
            qerror_high_quantizer="per_output_channel_minmax",
            qerror_p99_overlap_mean=sum(overlaps) / len(overlaps),
        )
    else:
        summary["activation_statistics"] = "original_float_routed_down_input_p99"
    summary["ose_weight_output_group_size"] = 1
    if args.down_ose_scaling == "search":
        summary["scaling_search"] = summarize_down_ose_scaling(args.down_ose_scaling_records, args)
    return summary
