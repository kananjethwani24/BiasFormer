"""Call from Person 2's minibatch loop; no Transformer architecture is imposed."""
import math
import torch
from torch.nn import functional as F
from src.reward.value import masked_reward_loss
from src.feedback.feedback_loss import feedback_loss


def configured_objective(config, **batch):
    """Use configs/person3.json in Person 2's joint training loop.

    Pass feedback_options with rationale/targets when choosing a non-consistency objective.
    """
    options = dict(batch.pop("feedback_options", {}))
    options.update(mode=config["feedback_objective"], base=config["js_log_base"])
    return joint_objective(**batch, reward_kind=config["reward_loss"],
        huber_delta=config["huber_delta"], feedback_weight=config["feedback_weight"], feedback_options=options)


def joint_objective(choice_logits, choices, choice_mask, reward_predictions=None,
                    rewards=None, reward_mask=None, modified_choice_logits=None,
                    pair_mask=None, reward_weight=1.0, feedback_weight=0.0,
                    reward_kind="huber", huber_delta=1.0, feedback_options=None):
    if any(not math.isfinite(w) or w < 0 for w in (reward_weight, feedback_weight)):
        raise ValueError("Loss weights must be finite and nonnegative")
    if choice_logits.ndim != 2 or choices.shape != (len(choice_logits),) or choices.dtype != torch.long:
        raise ValueError("Aligned logits and int64 targets required")
    if choice_mask.shape != choices.shape or choice_mask.dtype != torch.bool:
        raise ValueError("Boolean choice mask required")
    if choice_mask.any():
        logits = choice_logits[choice_mask]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite valid logits")
        choice = F.cross_entropy(logits, choices[choice_mask])
    else:
        choice = (torch.nan_to_num(choice_logits) * 0).sum()
    total = choice
    losses = {"choice": choice}
    if reward_weight:
        if reward_predictions is None or rewards is None:
            raise ValueError("Reward tensors required when reward weight is nonzero")
        losses["reward"] = masked_reward_loss(reward_predictions, rewards, reward_mask, reward_kind, huber_delta)
        total = total + reward_weight * losses["reward"]
    if feedback_weight:
        if modified_choice_logits is None or pair_mask is None:
            raise ValueError("Modified logits and pair mask required")
        # Zero invalid rows before softmax so masked NaNs cannot poison gradients.
        if pair_mask.dtype != torch.bool or pair_mask.shape != choices.shape:
            raise ValueError("Boolean pair mask required")
        before = torch.where(pair_mask[:, None], choice_logits, 0).softmax(-1)
        after = torch.where(pair_mask[:, None], modified_choice_logits, 0).softmax(-1)
        losses["feedback"] = feedback_loss(before, after, pair_mask, **(feedback_options or {}))
        total = total + feedback_weight * losses["feedback"]
    return total, losses
