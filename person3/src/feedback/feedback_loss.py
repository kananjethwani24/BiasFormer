import math
import torch
from .feedback_metrics import js_divergence


def feedback_loss(original, modified, mask=None, mode="consistency", margin=0.1,
                  target_delta=None, rationale=None, base=2):
    """Optional auxiliary objective. Sensitivity is not automatically desirable.

    Directional mode fits an explicitly justified probability-shift vector.
    Invalid rows are removed before probability validation, including NaN rows.
    """
    if original.shape != modified.shape or original.ndim != 2:
        raise ValueError("Aligned [batch, actions] distributions required")
    if mode not in {"consistency", "margin", "directional"}:
        raise ValueError("Unknown feedback objective")
    if not math.isfinite(base) or base <= 1:
        raise ValueError("Invalid log base")
    if not 0 <= margin <= math.log(2) / math.log(base):
        raise ValueError("Margin must be within the JS range")
    if mode != "consistency" and not rationale:
        raise ValueError("Sensitivity/directional objectives require a scientific rationale")
    if mask is None:
        mask = torch.ones(len(original), dtype=torch.bool, device=original.device)
    if mask.shape != (len(original),) or mask.dtype != torch.bool:
        raise ValueError("Mask must be a boolean batch vector")
    p, q = original[mask], modified[mask]
    if not len(p):
        return (torch.nan_to_num(original) * 0).sum() + (torch.nan_to_num(modified) * 0).sum()
    js = js_divergence(p, q, base)
    if mode == "consistency":
        return js.mean()
    if mode == "margin":
        return (margin - js).clamp_min(0).mean()
    if target_delta is None or target_delta.shape != original.shape:
        raise ValueError("Directional targets must match probability shape")
    d = target_delta[mask]
    if not torch.isfinite(d).all() or (d.abs() > 1).any() or not torch.allclose(d.sum(-1), torch.zeros_like(d[:, 0]), atol=1e-5):
        raise ValueError("Directional shifts must be finite, sum to zero and lie in [-1,1]")
    return ((q - p - d) ** 2).mean()
