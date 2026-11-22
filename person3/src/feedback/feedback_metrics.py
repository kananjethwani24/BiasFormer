import math
import torch


def probabilities(values, logits=False):
    if not isinstance(values, torch.Tensor) or values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected floating [batch, num_actions>=2] tensor")
    if not values.is_floating_point() or not torch.isfinite(values).all():
        raise ValueError("Finite floating probabilities/logits required")
    if logits:
        return values.softmax(-1)
    if (values < 0).any() or not torch.allclose(values.sum(-1), torch.ones_like(values[:, 0]), atol=1e-5, rtol=1e-5):
        raise ValueError("Probabilities must be nonnegative and sum to one")
    return values


def _log_base(base):
    if not math.isfinite(base) or base <= 1:
        raise ValueError("Log base must be finite and greater than one")
    return math.log(base)


def entropy(p, base=2):
    p = probabilities(p)
    return -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1) / _log_base(base)


def js_divergence(p, q, base=2):
    p, q = probabilities(p), probabilities(q)
    if p.shape != q.shape or p.device != q.device:
        raise ValueError("Choice distributions must align")
    m = (p + q) / 2
    tiny = torch.finfo(p.dtype).tiny
    kl_p = (p * (p.clamp_min(tiny).log() - m.clamp_min(tiny).log())).sum(-1)
    kl_q = (q * (q.clamp_min(tiny).log() - m.clamp_min(tiny).log())).sum(-1)
    return ((kl_p + kl_q) / (2 * _log_base(base))).clamp_min(0)


def feedback_metrics(p, q, chosen_actions, base=2):
    js = js_divergence(p, q, base)
    if chosen_actions.shape != (len(p),) or chosen_actions.dtype != torch.long:
        raise ValueError("Chosen-action indices must be an int64 vector")
    if ((chosen_actions < 0) | (chosen_actions >= p.shape[1])).any():
        raise ValueError("Chosen action outside action space")
    delta = (q - p).gather(1, chosen_actions[:, None]).squeeze(1)
    return {"js": js, "chosen_probability_delta": delta,
            "absolute_chosen_probability_delta": delta.abs(), "l1": (q-p).abs().sum(-1),
            "entropy_delta": entropy(q, base) - entropy(p, base),
            "argmax_changed": (p.argmax(-1) != q.argmax(-1)).to(p.dtype)}


def value_change(original, modified):
    if original.shape != modified.shape or not torch.isfinite(original).all() or not torch.isfinite(modified).all():
        raise ValueError("Aligned finite values required")
    delta = modified - original
    return {"signed_value_delta": delta, "absolute_value_delta": delta.abs()}
