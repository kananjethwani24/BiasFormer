"""Person 2 plugs in a predictor; Person 5 receives keyed metric records."""
from dataclasses import dataclass
from itertools import islice
import math
from typing import Protocol
import torch
from .feedback_metrics import feedback_metrics, probabilities, js_divergence


@dataclass
class ChoiceBatch:
    pair_ids: list[str]
    action_labels: tuple[str, ...]
    values: torch.Tensor
    logits: bool = False


class ChoicePredictor(Protocol):
    # Implementations must use evaluation mode, disable dropout, and preserve row order.
    # Current target actions/rewards are deliberately not passed into predict().
    def predict(self, contexts, pair_ids, action_labels) -> ChoiceBatch: ...


def evaluate_pairs(pairs, predictor, adapter, model_id, synthetic=False, batch_size=64,
                   base=2, control_tolerance=1e-6, record_sink=None, retain_records=True):
    """Stream contexts in bounded batches; identical-input controls fail on drift."""
    if not model_id or batch_size < 1 or not math.isfinite(control_tolerance) or control_tolerance < 0:
        raise ValueError("Model provenance, positive batch size and nonnegative tolerance required")
    if isinstance(predictor, torch.nn.Module):
        predictor.eval()
    iterator = iter(pairs)
    seen, records, sums, participant_sums = set(), [], {}, {}
    count, max_control_delta = 0, 0.0

    def predict(contexts, ids, labels):
        output = predictor.predict(contexts, ids, labels)
        if (output.pair_ids != ids or output.action_labels != labels or
                output.values.shape != (len(ids), len(labels))):
            raise ValueError("Predictor row/action alignment mismatch")
        return probabilities(output.values, output.logits).clone()

    with torch.no_grad():
        while block := list(islice(iterator, batch_size)):
            groups = {}
            for pair in block:
                pair.validate(adapter)
                if pair.pair_id in seen:
                    raise ValueError("Duplicate pair ID")
                seen.add(pair.pair_id)
                groups.setdefault(pair.original.options, []).append(pair)
            for labels, batch in groups.items():
                ids = [p.pair_id for p in batch]
                contexts = [p.original for p in batch]
                p = predict(contexts, ids, labels)
                control = predict(contexts, ids, labels)
                control_delta = (p - control).abs().amax(-1)
                if (control_delta > control_tolerance).any():
                    raise ValueError("No-intervention control failed: identical inputs changed predictions; disable dropout/stochastic inference")
                q = predict([p.modified for p in batch], ids, labels)
                actions = torch.tensor([labels.index(pair.target_action) for pair in batch], device=p.device)
                metrics = feedback_metrics(p, q, actions, base)
                metrics.update(control_js=js_divergence(p, control, base),
                    control_max_probability_delta=control_delta,
                    original_choice_nll=-p.gather(1, actions[:, None]).squeeze(1).clamp_min(torch.finfo(p.dtype).tiny).log(),
                    original_choice_correct=(p.argmax(-1) == actions).to(p.dtype))
                max_control_delta = max(max_control_delta, float(control_delta.max()))
                for i, pair in enumerate(batch):
                    values = {k: float(v[i]) for k, v in metrics.items()}
                    row = {**pair.record(), **values}
                    if record_sink is not None:
                        record_sink(row)
                    if retain_records:
                        records.append(row)
                    key = (pair.original.experiment, pair.original.participant)
                    participant = participant_sums.setdefault(key, {"n": 0})
                    participant["n"] += 1
                    for name, value in values.items():
                        sums[name] = sums.get(name, 0.0) + value
                        participant[name] = participant.get(name, 0.0) + value
                    count += 1
    if not count:
        raise ValueError("Nonempty unique pairs required")
    return {"model_id": model_id, "js_log_base": base,
            "status": "SYNTHETIC SOFTWARE TEST - NOT RESEARCH RESULT" if synthetic else "model_inference_requires_provenance_audit",
            "n": count, "participant_count": len(participant_sums),
            "no_intervention_control": {"passed": True, "tolerance": control_tolerance, "max_probability_delta": max_control_delta},
            "micro": {k: value/count for k, value in sums.items()},
            "participant_macro": {k: sum(v[k]/v["n"] for v in participant_sums.values())/len(participant_sums) for k in sums},
            "records": records if retain_records else None}
