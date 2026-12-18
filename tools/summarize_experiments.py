"""Summarize every experiment result and retain failed or incomplete runs."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path


FIELDS = """
run_id method implementation model seed granularity granularity_scope
wbits abits router_wbits router_abits symmetric weight_zero_point_mode activation_zero_point_mode
ose_topk ose_quant ose_score moe_fc1_mode attention_smooth moe_down_smooth_mode
down_ose_topk down_ose_migration down_ose_beta down_ose_quant down_ose_index_hash
attention_rotation router_rotation gate_up_rotation down_rotation
weight_dynamic_method act_dynamic_method router_dynamic_method
mixed_precision plan_path fast_calibration routed_weight_group shared_weight_group router_weight_group
wikitext2 c4 acc_avg calibration_seconds quantization_seconds inference_wikitext2_seconds
peak_calibration_memory_gib peak_evaluation_memory_gib status exit_code log_path result_path
down_ose_score down_ose_qerror_quantizer down_ose_qerror_otsu_adjusted down_ose_qerror_p99_overlap_mean
down_ose_scaling down_ose_scaling_after_otsu down_ose_scaling_quantizer down_ose_scaling_mean_tokens
down_ose_scaling_identity_fraction down_ose_scaling_error_before down_ose_scaling_error_after down_ose_scaling_seconds
ose_activation_isolated ose_fc1_migration ose_index_hash ose_qerror_raw_p99_overlap_mean
ose_qerror_routed_fraction ose_qerror_shared_fraction ose_qerror_statistics_pass_seconds ose_qerror_score_seconds
down_ose_b2_index_check down_ose_b2_index_hash
fc1_act_mode fc1_act_bits fc1_ose_act_bits fc1_act_calibration fc1_migration
fc1_main_act_nmse fc1_ose_act_nmse fc1_gate_weight_nmse fc1_up_weight_nmse
fc1_gate_ose_weight_nmse fc1_up_ose_weight_nmse fc1_static_calibration_seconds
fc1_ose_index_hash fc1_index_reference fc1_index_reference_match down_index_reference_match
fc1_migration_topk_overlap_mean
""".split()

QUANT_FIELDS = """
wbits abits router_wbits router_abits symmetric weight_zero_point_mode activation_zero_point_mode
moe_fc1_mode attention_smooth moe_down_smooth_mode attention_rotation router_rotation
mixed_precision
""".split()

FC1_FIELDS = [key for key in FIELDS if key.startswith("fc1_") or key == "down_index_reference_match"]


def _b2_reference_results():
    root = Path(__file__).resolve().parents[1] / "experiments" / "acl_qwen_down_ose_opt"
    for path in sorted(root.glob("*/down_ose_qerror_*/*/results.json")):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            status = (path.parent.parent / "run_status.tsv").read_text(encoding="utf-8").strip().split("\t")
            if (status[2:] == ["success", "0"] and result.get("method") == "down_ose_qerror"
                    and result.get("down_ose", {}).get("index_hash")):
                yield result
        except (OSError, ValueError):
            continue


def _down_ose_signature(result):
    quant = result["quantization"]
    down = result["down_ose"]
    return (
        result.get("model_path"), result.get("granularity"), result.get("calibration"),
        down.get("topk"), down.get("effective_quantization"), down.get("score"), down.get("migration"),
        down.get("scaling"), down.get("original_down_smooth"), down.get("qerror_quantizer"),
        quant.get("moe_down_rotation"), quant.get("w_dynamic_method"), quant.get("scale_search_steps"),
    )


def _check_down_ose_against_b2(data, references):
    down = data["down_ose"]
    if down["topk"] != 64:
        return "different_budget", None
    signature = _down_ose_signature(data)
    hashes = {
        ref["down_ose"]["index_hash"] for ref in references if _down_ose_signature(ref) == signature
    }
    if not hashes:
        return "no_matching_reference", None
    if len(hashes) != 1:
        return "conflicting_references", None
    expected = hashes.pop()
    return ("match" if down["index_hash"] == expected else "mismatch"), expected


def result_columns(data, b2_references=()):
    quant = data["quantization"]
    ose = data.get("ose", {})
    shared_qerror = ose.get("shared_qerror", {})
    down_ose = data.get("down_ose", {})
    scaling = down_ose.get("scaling_search", {})
    calibration = data.get("calibration", {})
    timing = data.get("timing", {})
    ppl = data.get("ppl", {})
    values = {key: quant.get(key) for key in QUANT_FIELDS}
    values.update(
        model=data["model_path"],
        seed=data.get("seed", calibration.get("seed")),
        implementation=data.get("implementation"),
        granularity_scope=data.get("granularity_scope"),
        ose_topk=quant.get("moe_outlier_topk"),
        down_ose_topk=down_ose.get("topk"),
        down_ose_migration=down_ose.get("migration"),
        down_ose_beta=down_ose.get("beta"),
        down_ose_quant=down_ose.get("quant"),
        down_ose_index_hash=down_ose.get("index_hash"),
        down_ose_score=down_ose.get("score"),
        down_ose_qerror_quantizer=down_ose.get("qerror_quantizer"),
        down_ose_qerror_otsu_adjusted=down_ose.get("qerror_otsu_adjusted"),
        down_ose_qerror_p99_overlap_mean=down_ose.get("qerror_p99_overlap_mean"),
        down_ose_scaling=down_ose.get("scaling"),
        down_ose_scaling_after_otsu=scaling.get("after_otsu"),
        down_ose_scaling_quantizer=scaling.get("quantizer"),
        down_ose_scaling_mean_tokens=scaling.get("tokens", {}).get("mean"),
        down_ose_scaling_identity_fraction=scaling.get("identity_fraction"),
        down_ose_scaling_error_before=scaling.get("mean_relative_error_before"),
        down_ose_scaling_error_after=scaling.get("mean_relative_error_after"),
        down_ose_scaling_seconds=scaling.get("search_seconds"),
        gate_up_rotation=quant.get("moe_gate_up_rotation", quant.get("gate_up_rotation")),
        down_rotation=quant.get("moe_down_rotation"),
        weight_dynamic_method=quant.get("w_dynamic_method"),
        act_dynamic_method=quant.get("a_dynamic_method"),
        router_dynamic_method=quant.get("router_w_dynamic_method"),
        plan_path=quant.get("moe_quant_plan"),
        fast_calibration=quant.get("fast_moe_down_calibration"),
        routed_weight_group=quant.get("moe_weight_channel_group_size", quant.get("weight_channel_group_size")),
        shared_weight_group=quant.get("shared_expert_weight_channel_group_size", quant.get("weight_channel_group_size")),
        router_weight_group=quant.get("router_weight_channel_group_size"),
        wikitext2=ppl.get("wikitext2"),
        c4=ppl.get("c4"),
        acc_avg=data.get("downstream", {}).get("acc_avg"),
        calibration_seconds=timing.get("calibration_seconds"),
        quantization_seconds=timing.get("quantization_seconds", timing.get("duquant_seconds")),
        inference_wikitext2_seconds=timing.get("ppl_seconds", {}).get("wikitext2"),
    )
    if values["ose_topk"]:
        values.update(
            ose_quant=quant.get("moe_outlier_quant"), ose_score=ose.get("score", quant.get("moe_outlier_score")),
            ose_activation_isolated=ose.get("activation_isolated"),
            ose_fc1_migration=ose.get("fc1_migration", quant.get("moe_fc1_mode")),
            ose_index_hash=ose.get("index_hash"),
            ose_qerror_raw_p99_overlap_mean=shared_qerror.get("raw_p99_overlap_mean"),
            ose_qerror_routed_fraction=shared_qerror.get("routed_fraction"),
            ose_qerror_shared_fraction=shared_qerror.get("shared_fraction"),
            ose_qerror_statistics_pass_seconds=shared_qerror.get("statistics_pass_seconds"),
            ose_qerror_score_seconds=shared_qerror.get("score_seconds"),
        )
    if data.get("method", "").startswith("ose_2c_"):
        index_check, reference_hash = _check_down_ose_against_b2(data, b2_references)
        values.update(down_ose_b2_index_check=index_check, down_ose_b2_index_hash=reference_hash)
    if "fc1_activation" in data:
        values.update({key: data["fc1_activation"].get(key) for key in FC1_FIELDS})
    for key in ("peak_calibration_memory_gib", "peak_evaluation_memory_gib"):
        values[key] = data.get("memory", {}).get(key)
    return values


def rows_for_run(root, run_dir, results, marker=None, b2_references=()):
    method, grain, status, code = "", "", "", ""
    log = run_dir / "run.log"
    if marker:
        fields = marker.read_text(encoding="utf-8").rstrip("\n").split("\t")
        if len(fields) == 4:
            method, grain, status, code = fields
        else:
            status = "incomplete"
    for path in results or [None]:
        row = {
            "run_id": str((run_dir if marker else path.parent).relative_to(root.parent)),
            "method": method,
            "granularity": grain,
            "status": status or "incomplete",
            "exit_code": code,
            "log_path": str(log) if log.is_file() else "",
            "result_path": str(path) if path else "",
        }
        if path and status in ("", "success"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not (data.get("ppl") or data.get("downstream")):
                    raise ValueError("evaluation results are missing")
                if marker and not data.get("ppl"):
                    raise ValueError("suite PPL results are missing")
                columns = result_columns(data, b2_references)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                row["status"] = "invalid_result"
            else:
                row.update(columns)
                row["method"] = data.get("method") or method
                row["granularity"] = data.get("granularity") or grain
                row["status"] = "success"
        elif status == "success":
            row["status"] = "missing_result"
        yield row


def summarize(root):
    markers = {path.parent: path for path in root.rglob("run_status.tsv")}
    results = defaultdict(list)
    for path in sorted(root.rglob("results.json")):
        owner = next((parent for parent in path.parents if parent in markers), path.parent)
        results[owner].append(path)
    phase_2c = any(run_dir.name.startswith("ose_2c_") for run_dir in markers.keys() | results.keys())
    b2_references = tuple(_b2_reference_results()) if phase_2c else ()
    output = root / "summary.csv"
    temp = root / f".summary.csv.tmp.{os.getpid()}"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for run_dir in sorted(markers.keys() | results.keys()):
            writer.writerows(rows_for_run(root, run_dir, results[run_dir], markers.get(run_dir), b2_references))
    temp.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory.resolve()
    if not root.is_dir():
        parser.error(f"Directory does not exist: {root}")
    print(summarize(root))


if __name__ == "__main__":
    main()
