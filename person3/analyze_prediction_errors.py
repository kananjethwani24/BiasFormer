"""Associate value prediction errors with changes in the subsequent decision."""
import argparse
import json
from src.feedback.analysis import prediction_error_sensitivity
from compare_feedback import load_run
from person3 import save


def analyze(error_path, feedback_path, metric="absolute_chosen_probability_delta"):
    if metric not in {"absolute_chosen_probability_delta","js","l1"}:
        raise ValueError("Choose a nonnegative feedback-change metric")
    summary,rows=load_run(feedback_path)
    if not summary.get("no_intervention_control",{}).get("passed"):
        raise ValueError("Feedback inference must pass the no-intervention control")
    split=summary.get("split")
    if split not in {"train","val","test"}:
        raise ValueError("Feedback run split is required")
    with open(error_path,encoding="utf-8") as f:
        errors=[r for line in f if (r:=json.loads(line)).get("split") == split]
    changes=({**r,"change":r[metric]} for r in rows)
    result=prediction_error_sensitivity(errors,changes)
    result.update(metric=metric,split=split,feedback_model=summary["model_id"],
                  data_status=summary.get("status"),
                  interpretation="Descriptive association only; no causal or significance claim")
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--errors",required=True); p.add_argument("--feedback",required=True)
    p.add_argument("--metric",default="absolute_chosen_probability_delta"); p.add_argument("--out",required=True)
    a=p.parse_args(); save(a.out,analyze(a.errors,a.feedback,a.metric))
