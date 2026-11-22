"""Descriptive associations only: no significance or causality claims."""
import numpy as np
from scipy.stats import rankdata


def correlations(x, y, min_samples=3):
    if min_samples < 3:
        raise ValueError("At least three samples required")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Aligned vectors required")
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    result = {"n": len(x), "pearson": None, "spearman": None, "status": "insufficient_samples"}
    if len(x) < min_samples:
        return result
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        result["status"] = "constant_input"
        return result
    result.update(pearson=float(np.corrcoef(x, y)[0, 1]),
                  spearman=float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]), status="descriptive_only")
    return result


def prediction_error_sensitivity(error_rows, change_rows):
    """Join by experiment/participant/source/prediction IDs, never array position.

    error_rows: experiment, participant, trial_id, prediction_error
    change_rows: experiment, participant, source_trial_id, prediction_trial_id, change
    """
    errors, seen, x, y = {}, set(), [], []
    for row in error_rows:
        key = row["experiment"], row["participant"], row["trial_id"]
        if key in errors:
            raise ValueError("Duplicate prediction error")
        errors[key] = row["prediction_error"]
    for row in change_rows:
        if row["prediction_trial_id"] != row["source_trial_id"] + 1:
            raise ValueError("This analysis requires trial t -> t+1")
        key = row["experiment"], row["participant"], row["source_trial_id"]
        if key in seen:
            raise ValueError("Duplicate subsequent-change record")
        seen.add(key)
        if key in errors:
            x.append(abs(errors[key])); y.append(row["change"])
    return correlations(x, y)


def behavior_rows(history, adapter):
    for previous, current in zip(history.trials, history.trials[1:]):
        obs = adapter.extract(previous.outcome)
        if obs is None or current.index != previous.index + 1:
            continue
        yield dict(experiment=history.experiment, participant=history.participant,
                   source_trial_id=previous.index, prediction_trial_id=current.index,
                   previous_reward=obs.value, action=previous.action, next_action=current.action,
                   stayed=int(previous.action == current.action), reward_kind=obs.kind)


def behavior_summary(rows, quantile_edges=None):
    rows = list(rows)
    if not rows:
        return {"n": 0, "bins": [], "status": "no_valid_transitions"}
    rewards = np.array([r["previous_reward"] for r in rows])
    stays = np.array([r["stayed"] for r in rows])
    edges = np.unique(np.quantile(rewards, [0.25, 0.5, 0.75])) if quantile_edges is None else np.asarray(quantile_edges)
    if edges.ndim != 1 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("Quantile edges must be finite and strictly increasing")
    bins = np.searchsorted(edges, rewards, side="right")
    participants = {}
    for r in rows:
        participants.setdefault((r["experiment"], r["participant"]), []).append(r["stayed"])
    return {"n": len(rows), "quantile_edges": edges.tolist(),
            "bin_definition": "data-derived reward bins; not win/loss labels; edge values enter upper bin",
            "stay_probability": float(stays.mean()), "switch_probability": float(1-stays.mean()),
            "participant_count": len(participants),
            "participant_macro_stay_probability": float(np.mean([np.mean(v) for v in participants.values()])),
            "bins": [{"bin": i, "n": int((bins == i).sum()),
                      "stay_probability": float(stays[bins == i].mean()) if (bins == i).any() else None}
                     for i in range(len(edges) + 1)],
            "association": correlations(rewards, stays),
            "interpretation": "Key repetition only; changing tasks/action meanings may confound behavior. No causal claim."}
