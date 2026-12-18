"""Shared Qwen Gate/Up activation quantization in the post-migration input space."""

import json
from functools import partial

import torch
from torch import nn

from quantize.ose_fake_quant import affine_minmax_qparams, apply_fake_quant_qparams
from quantize.quantizer import UniformAffineQuantizer


def _error_energy(x, quantized):
    error = (x.float() - quantized).square_().sum()
    energy = torch.linalg.vector_norm(x, dtype=torch.float32).square()
    return torch.stack((error, energy))


def _nmse(error, energy):
    return error / (energy + 1e-12)


class SharedFC1Activation(nn.Module):
    ose_bits = 8

    def __init__(self, mode, act_bits, act_params, ose_indices, width):
        super().__init__()
        self.mode = mode
        self.main_quantizer = UniformAffineQuantizer(**dict(act_params, n_bits=act_bits), rotate=False)
        is_main = torch.ones(width, dtype=torch.bool, device=ose_indices.device)
        is_main[ose_indices] = False
        self.register_buffer("main_indices", is_main.nonzero(as_tuple=True)[0])
        self.register_buffer("ose_indices", ose_indices.clone())
        self.register_buffer("static_qparams", None)
        self.static_bounds = None
        self.static_events = []
        self.activation_stats = [None, None]
        self.scale_counts = [0, 0]
        self.weight_stats = {}
        self.last_tensor_qparams = None

    def _split(self, x):
        return x.index_select(-1, self.main_indices), x.index_select(-1, self.ose_indices)

    def qparams_for(self, main, ose, packed=None):
        if self.mode == "static_tensor":
            return tuple(params.unbind() for params in self.static_qparams.unbind())
        if packed is not None:
            # Dynamic PT calibration can replay tokens originating from different forwards.
            main_params, ose_params = packed.unbind(dim=1)
            return (main_params[:, :1].to(main), main_params[:, 1:].to(main)), (ose_params[:, :1], ose_params[:, 1:])
        if self.mode == "per_token":
            main_params = self.main_quantizer._per_token_qparams(main)
            ose_params = affine_minmax_qparams(
                ose.amin(dim=-1, keepdim=True).float(), ose.amax(dim=-1, keepdim=True).float(), self.ose_bits,
            )
        else:
            main_params = self.main_quantizer._calculate_qparams_from_minmax(main.amin(), main.amax())
            ose_params = affine_minmax_qparams(ose.amin().float(), ose.amax().float(), self.ose_bits)
        return main_params, ose_params

    def _quantize(self, main, ose, params):
        main_params, ose_params = params
        return (self.main_quantizer.fake_quant(main, *main_params).to(main.dtype),
                apply_fake_quant_qparams(ose, self.ose_bits, *ose_params))

    def forward(self, x, tensor_qparams=None):
        main, ose = self._split(x)
        main, ose = self._quantize(main, ose, self.qparams_for(main, ose, tensor_qparams))
        return main.new_zeros(x.shape).index_copy_(-1, self.main_indices, main), ose

    def collect_static_bounds(self, _router, inputs):
        x = inputs[0]
        if x.is_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        bounds = []
        for part in self._split(x):
            part = part.float()
            bounds.append(torch.stack((part.amin(), part.amax())))
        bounds = torch.stack(bounds)
        if self.static_bounds is None:
            self.static_bounds = bounds
        else:
            self.static_bounds[:, 0] = torch.minimum(self.static_bounds[:, 0], bounds[:, 0])
            self.static_bounds[:, 1] = torch.maximum(self.static_bounds[:, 1], bounds[:, 1])
        if x.is_cuda:
            end.record()
            self.static_events.append((start, end))

    def freeze(self):
        main_bounds, ose_bounds = self.static_bounds.unbind()
        self.static_qparams = torch.stack((
            torch.stack(self.main_quantizer._calculate_qparams_from_minmax(*main_bounds)),
            torch.stack(affine_minmax_qparams(*ose_bounds, self.ose_bits)),
        ))

    def capture_tensor_qparams(self, _router, inputs):
        self.last_tensor_qparams = torch.stack(tuple(torch.stack(p) for p in self.qparams_for(*self._split(inputs[0]))))

    def collect_error(self, _router, inputs):
        main, ose = self._split(inputs[0])
        params = self.qparams_for(main, ose)
        if self.mode == "dynamic_tensor":
            self.last_tensor_qparams = torch.stack(tuple(torch.stack(p) for p in params))
        quantized = self._quantize(main, ose, params)
        for index, (x, q, (scale, _)) in enumerate(zip((main, ose), quantized, params)):
            scale = scale.float()
            error, energy = _error_energy(x, q)
            current = torch.stack((x.amax().float().abs().maximum(x.amin().float().abs()),
                                   scale.amin(), scale.sum(), scale.amax(), error, energy))
            previous = self.activation_stats[index]
            if previous is not None:
                current[0] = torch.maximum(previous[0], current[0])
                current[1] = torch.minimum(previous[1], current[1])
                current[2] += previous[2]
                current[3] = torch.maximum(previous[3], current[3])
                current[4:] += previous[4:]
            self.activation_stats[index] = current
            self.scale_counts[index] += scale.numel()

    def observe_weight(self, key, weight, quantized):
        totals = self.weight_stats.get(key)
        for x, q in zip(weight.split(512), quantized.split(512)):
            values = _error_energy(x, q)
            totals = values if totals is None else totals + values
        self.weight_stats[key] = totals

    def weight_observers(self, mlp):
        observers = {mlp.outlier_expert: self.observe_weight, mlp.shared_outlier_expert: self.observe_weight}
        for expert in (*mlp.experts, mlp.shared_expert):
            observers[expert.gate_proj] = partial(self.observe_weight, "gate_main")
            observers[expert.up_proj] = partial(self.observe_weight, "up_main")
        return observers

    def finish_statistics(self, layer):
        report = {"layer": layer, "activation": {}, "weight": {}}
        for name, count, stats in zip(("main", "ose"), self.scale_counts, self.activation_stats):
            absmax, smin, ssum, smax, error, energy = stats.cpu().tolist()
            report["activation"][name] = {
                "absmax": absmax, "scale_min": smin, "scale_mean": ssum / count, "scale_max": smax,
                "squared_error": error, "energy": energy, "nmse": _nmse(error, energy),
            }
        for name, stats in self.weight_stats.items():
            error, energy = stats.cpu().tolist()
            report["weight"][name] = {"squared_error": error, "energy": energy, "nmse": _nmse(error, energy)}
        report["static_calibration_seconds"] = sum(start.elapsed_time(end) for start, end in self.static_events) / 1000
        if self.static_qparams is not None:
            for name, bounds, params in zip(("main", "ose"), self.static_bounds.cpu().tolist(),
                                            self.static_qparams.cpu().tolist()):
                report["activation"][name].update(
                    static_min=bounds[0], static_max=bounds[1], static_scale=params[0], static_zero_point=params[1],
                )
        self.static_bounds = None
        self.static_events.clear()
        self.activation_stats = [None, None]
        self.weight_stats.clear()
        self.last_tensor_qparams = None
        return report


def summarize_fc1_activation(args):
    layers = args.fc1_activation_layers
    summary = {
        "fc1_act_mode": args.fc1_act_mode,
        "fc1_act_bits": args.fc1_act_bits or args.abits,
        "fc1_ose_act_bits": SharedFC1Activation.ose_bits,
        "fc1_act_calibration": args.fc1_act_calibration,
        "fc1_migration": args.moe_fc1_mode,
        "activation_error_source": "quantized_attention_prerouter_training_samples",
        "fc1_static_calibration_seconds": sum(row["static_calibration_seconds"] for row in layers),
        "layers": layers,
    }
    if args.fc1_act_mode == "static_tensor":
        summary["static_range_source"] = "float_layer_propagation_prerouter_training_samples"
        summary["static_calibration_seconds_scope"] = "gpu_prerouter_minmax_collection"
    for family, key, label in (
        ("activation", "main", "main_act"), ("activation", "ose", "ose_act"),
        ("weight", "gate_main", "gate_weight"), ("weight", "up_main", "up_weight"),
        ("weight", "gate_ose", "gate_ose_weight"), ("weight", "up_ose", "up_ose_weight"),
    ):
        stats = [row[family][key] for row in layers]
        summary[f"fc1_{label}_nmse"] = _nmse(sum(s["squared_error"] for s in stats), sum(s["energy"] for s in stats))
    return summary


def fc1_index_diagnostics(result, reference_root):
    quant = result["quantization"]
    grouping_keys = (
        "wbits", "symmetric", "weight_group_size", "moe_weight_channel_group_size",
        "shared_expert_weight_channel_group_size", "w_dynamic_method", "scale_search_steps",
        "act_mean_beta", "moe_outlier_topk", "moe_outlier_quant", "moe_outlier_score",
    )
    identity_keys = ("model_path", "granularity", "calibration")
    references = {}
    for method in ("ose_2c_c2", "ose_2c_c3"):
        matches = {}
        for path in sorted(reference_root.glob(f"*/{method}_{result.get('granularity', '')}/*/results.json")):
            try:
                reference = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (
                reference.get("method") == method and reference.get("ppl")
                and all(reference.get(k) == result.get(k) for k in identity_keys)
                and all(reference["quantization"].get(k) == quant.get(k) for k in grouping_keys)
            ):
                key = reference["ose"]["index_hash"], reference.get("down_ose", {}).get("index_hash")
                matches[key] = reference
        if len(matches) == 1:
            references[method] = next(iter(matches.values()))

    same, opposite = ("ose_2c_c2", "ose_2c_c3") if quant["moe_fc1_mode"] == "act_p99" else (
        "ose_2c_c3", "ose_2c_c2"
    )
    current = result["ose"]
    reference = references.get(same)
    summary = {
        "fc1_ose_index_hash": current["index_hash"],
        "down_ose_index_hash": result.get("down_ose", {}).get("index_hash"),
        "fc1_index_reference": same,
        "fc1_index_reference_match": None,
        "down_index_reference_match": None,
        "fc1_migration_topk_overlap_mean": None,
    }
    if reference is not None:
        summary["fc1_index_reference_match"] = current["index_hash"] == reference["ose"]["index_hash"]
        expected = reference.get("down_ose", {}).get("index_hash")
        if expected is not None and summary["down_ose_index_hash"] is not None:
            summary["down_index_reference_match"] = summary["down_ose_index_hash"] == expected
    if opposite in references:
        other = {layer["layer"]: set(layer["shared_indices"]) for layer in references[opposite]["ose"]["layers"]}
        overlaps = [
            len(other[layer["layer"]].intersection(layer["shared_indices"])) / layer["k"]
            for layer in current["layers"] if layer["layer"] in other
        ]
        if overlaps and len(overlaps) == len(current["layers"]) == len(other):
            summary["fc1_migration_topk_overlap_mean"] = sum(overlaps) / len(overlaps)
    return summary
