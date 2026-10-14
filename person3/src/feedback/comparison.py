"""Compare held-out runs on exactly the same intervention inputs."""
import math


def compare_runs(baseline_summary, feedback_summary, baseline_rows, feedback_rows):
    synthetic_a="SYNTHETIC" in baseline_summary.get("status","")
    synthetic_b="SYNTHETIC" in feedback_summary.get("status","")
    if synthetic_a != synthetic_b:
        raise ValueError("Cannot mix synthetic and real model runs")
    if baseline_summary.get("split") != feedback_summary.get("split") or baseline_summary.get("split") not in {"val", "test"}:
        raise ValueError("Ablations must use the same held-out split")
    if baseline_summary.get("js_log_base") != feedback_summary.get("js_log_base"):
        raise ValueError("JS log bases differ")
    if any(not r.get("no_intervention_control", {}).get("passed") for r in [baseline_summary, feedback_summary]):
        raise ValueError("Both models must pass their no-intervention controls")
    def index(rows):
        result = {}
        for row in rows:
            if row["pair_id"] in result:
                raise ValueError("Duplicate pair ID")
            result[row["pair_id"]] = row
        return result
    before, after = index(baseline_rows), index(feedback_rows)
    if not before or before.keys() != after.keys():
        raise ValueError("Ablations require identical nonempty pair sets")
    names = ["js", "absolute_chosen_probability_delta", "l1", "entropy_delta", "argmax_changed",
             "original_choice_nll", "original_choice_correct"]
    totals = dict.fromkeys(names, 0.0)
    for key, a in before.items():
        b = after[key]
        for field in ("experiment", "participant", "source_trial_id", "prediction_trial_id", "target_action",
                      "manipulation", "original_context_sha256", "modified_context_sha256"):
            if a[field] != b[field]:
                raise ValueError(f"Ablation input mismatch: {field}")
        for name in names:
            if not all(math.isfinite(r[name]) for r in (a, b)):
                raise ValueError("Nonfinite ablation metric")
            totals[name] += b[name] - a[name]
    return {"n": len(before), "split": baseline_summary["split"],
            "status":"SYNTHETIC SOFTWARE TEST - NOT RESEARCH RESULT" if synthetic_a else "paired_model_comparison_external_provenance_audit_required",
            "baseline_model": baseline_summary["model_id"], "feedback_model": feedback_summary["model_id"],
            "mean_change_feedback_minus_baseline": {k: v/len(before) for k, v in totals.items()},
            "interpretation": "Paired descriptive differences. Higher sensitivity is not necessarily better. No significance or causal claim."}
