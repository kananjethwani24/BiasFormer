"""Predict immediate experienced reward from pre-decision encoder features."""
from dataclasses import dataclass
from copy import deepcopy
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class ValueHead(nn.Module):
    def __init__(self, hidden_size, num_actions=1):
        super().__init__()
        if hidden_size < 1 or num_actions < 1:
            raise ValueError("Positive dimensions required")
        self.hidden_size, self.num_actions = hidden_size, num_actions
        self.projection = nn.Linear(hidden_size, num_actions)

    def forward(self, representation):
        return self.projection(representation)

    def selected(self, representation, actions=None):
        values = self(representation)
        if self.num_actions == 1:
            return values.squeeze(-1)
        if actions is None or actions.dtype != torch.long or actions.shape != (len(values),):
            raise ValueError("Action-value head requires aligned int64 actions")
        if ((actions < 0) | (actions >= self.num_actions)).any():
            raise ValueError("Invalid selected action")
        return values.gather(1, actions[:, None]).squeeze(1)


def masked_reward_loss(prediction, target, mask=None, kind="huber", delta=1.0, weights=None):
    if prediction.shape != target.shape or prediction.ndim != 1:
        raise ValueError("Reward predictions and targets must be aligned vectors")
    if kind not in {"mse", "huber"} or not math.isfinite(delta) or delta <= 0:
        raise ValueError("Invalid reward loss configuration")
    mask = torch.ones_like(target, dtype=torch.bool) if mask is None else mask
    if mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("Boolean reward mask required")
    if weights is not None:
        if weights.shape != target.shape or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Finite nonnegative aligned weights required")
        mask = mask & (weights > 0)
    p, y = prediction[mask], target[mask]
    if not len(p):
        return (torch.nan_to_num(prediction) * 0).sum()
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError("Valid reward rows must be finite")
    loss = (p-y).square() if kind == "mse" else F.huber_loss(p, y, reduction="none", delta=delta)
    return loss.mean() if weights is None else (loss * weights[mask]).sum() / weights[mask].sum()


@dataclass(frozen=True)
class RewardNormalizer:
    mean: float
    scale: float

    @classmethod
    def fit(cls, targets, mask=None):
        valid = targets if mask is None else targets[mask]
        if not len(valid) or not torch.isfinite(valid).all():
            raise ValueError("Finite, nonempty training rewards required")
        return cls(valid.mean().item(), max(valid.std(unbiased=False).item(), 1e-8))

    def encode(self, targets):
        return (targets - self.mean) / self.scale

    def decode(self, values):
        return values * self.scale + self.mean


@dataclass
class RepresentationData:
    features: torch.Tensor
    rewards: torch.Tensor
    valid: torch.Tensor
    participant_keys: list[tuple[str, str]]
    trial_ids: list[int]
    last_observed_trial_ids: list[int]
    split: str
    encoder_id: str
    actions: torch.Tensor | None = None

    def validate(self):
        n = len(self.features)
        if self.split not in {"train", "val", "test"} or not self.encoder_id:
            raise ValueError("Split and encoder provenance required")
        if self.features.ndim != 2 or self.rewards.shape != (n,) or self.valid.shape != (n,) or self.valid.dtype != torch.bool:
            raise ValueError("Misaligned representation tensors")
        if any(len(x) != n for x in (self.participant_keys, self.trial_ids, self.last_observed_trial_ids)):
            raise ValueError("Misaligned provenance metadata")
        if any(not isinstance(i, int) for i in self.trial_ids + self.last_observed_trial_ids):
            raise ValueError("Trial IDs and feature cutoff IDs must be integers")
        if len(set(zip(self.participant_keys, self.trial_ids))) != n:
            raise ValueError("Duplicate representation trial")
        if any(last >= current for last, current in zip(self.last_observed_trial_ids, self.trial_ids)):
            raise ValueError("Representation contains current/future completed trial")
        if not torch.isfinite(self.features[self.valid]).all() or not torch.isfinite(self.rewards[self.valid]).all():
            raise ValueError("Nonfinite valid representation rows")
        if self.actions is not None and (self.actions.shape != (n,) or self.actions.dtype != torch.long):
            raise ValueError("Misaligned action indices")


def regression_metrics(prediction, target):
    if prediction.shape != target.shape or not target.numel() or not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Nonempty finite aligned vectors required")
    errors = prediction - target
    return {"n": target.numel(), "mse": errors.square().mean().item(),
            "rmse": errors.square().mean().sqrt().item(), "mae": errors.abs().mean().item()}


def prediction_error(observed, predicted):
    if observed.shape != predicted.shape:
        raise ValueError("Aligned rewards and pre-outcome values required")
    return observed - predicted


class ValueTrainer:
    """Train only the value head on cached, frozen shared-encoder representations.

    Tensor metadata is an audit contract, not proof that an external encoder is leakage-free.
    For joint encoder training use masked_reward_loss in Person 2's training loop.
    """
    def __init__(self, head, lr=1e-3, loss="huber", delta=1.0, seed=42):
        if lr <= 0 or loss not in {"mse", "huber"}:
            raise ValueError("Invalid trainer configuration")
        self.head, self.lr, self.loss, self.delta, self.seed = head, lr, loss, delta, seed
        self.normalizer = None
        self.training_keys = set()
        self.validation_keys = set()

    def fit(self, train, val, checkpoint, epochs=100, batch_size=128, patience=10):
        for data in (train, val):
            data.validate()
        if train.split != "train" or val.split != "val":
            raise ValueError("Only train/val may be used for fitting and model selection")
        if train.encoder_id != val.encoder_id or train.features.shape[1] != val.features.shape[1]:
            raise ValueError("Encoder mismatch")
        if set(train.participant_keys) & set(val.participant_keys):
            raise ValueError("Participant overlap between training and validation")
        if min(epochs, batch_size, patience) < 1 or not train.valid.any() or not val.valid.any():
            raise ValueError("Positive training settings and valid train/val rows required")
        self.training_keys, self.validation_keys = set(train.participant_keys), set(val.participant_keys)
        self.encoder_id = train.encoder_id
        self.normalizer = RewardNormalizer.fit(train.rewards, train.valid)
        optimizer = torch.optim.Adam(self.head.parameters(), lr=self.lr)
        generator = torch.Generator().manual_seed(self.seed)
        device = next(self.head.parameters()).device
        indices = torch.where(train.valid.cpu())[0]
        best, stale, history, best_state, best_epoch = math.inf, 0, [], None, 0
        for epoch in range(epochs):
            self.head.train()
            order = indices[torch.randperm(len(indices), generator=generator)]
            for batch in order.split(batch_size):
                x = train.features[batch].detach().to(device)
                actions = None if train.actions is None else train.actions[batch].to(device)
                y = self.normalizer.encode(train.rewards[batch].to(device))
                loss = masked_reward_loss(self.head.selected(x, actions), y, kind=self.loss, delta=self.delta)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            stats = self.evaluate(val)
            history.append({"epoch": epoch + 1, **stats})
            if stats["mse"] < best:
                best, stale, best_epoch = stats["mse"], 0, epoch + 1
                best_state = deepcopy(self.head.state_dict())
            else:
                stale += 1
                if stale >= patience:
                    break
        self.head.load_state_dict(best_state)
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "hidden_size": self.head.hidden_size,
                    "num_actions": self.head.num_actions, "normalizer": vars(self.normalizer),
                    "encoder_id": self.encoder_id, "best_epoch": best_epoch,
                    "training_keys": sorted(self.training_keys), "validation_keys": sorted(self.validation_keys),
                    "loss": self.loss, "delta": self.delta, "seed": self.seed}, checkpoint)
        return {"best_epoch": best_epoch, "validation": self.evaluate(val), "history": history}

    @classmethod
    def load(cls, checkpoint, device="cpu"):
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        head = ValueHead(saved["hidden_size"], saved["num_actions"]).to(device)
        head.load_state_dict(saved["state_dict"])
        trainer = cls(head, loss=saved["loss"], delta=saved["delta"], seed=saved["seed"])
        trainer.normalizer = RewardNormalizer(**saved["normalizer"])
        trainer.encoder_id = saved["encoder_id"]
        trainer.training_keys = {tuple(k) for k in saved["training_keys"]}
        trainer.validation_keys = {tuple(k) for k in saved["validation_keys"]}
        return trainer

    @torch.no_grad()
    def evaluate(self, data):
        data.validate()
        if self.normalizer is None or data.encoder_id != self.encoder_id:
            raise ValueError("Unfitted trainer or wrong encoder")
        if data.split == "test" and set(data.participant_keys) & (self.training_keys | self.validation_keys):
            raise ValueError("Test participants overlap training/model selection")
        self.head.eval()
        device = next(self.head.parameters()).device
        ids = torch.where(data.valid)[0]
        predictions = []
        for batch in ids.split(1024):
            actions = None if data.actions is None else data.actions[batch].to(device)
            predictions.append(self.normalizer.decode(self.head.selected(data.features[batch].to(device), actions)).cpu())
        if not predictions:
            raise ValueError("No valid rewards for evaluation")
        return regression_metrics(torch.cat(predictions), data.rewards[ids].cpu())

    def prediction_records(self, data):
        """Yield source-trial predictions/errors in original reward units."""
        data.validate()
        if self.normalizer is None or data.encoder_id != self.encoder_id:
            raise ValueError("Unfitted trainer or wrong encoder")
        if data.split == "test" and set(data.participant_keys) & (self.training_keys | self.validation_keys):
            raise ValueError("Test participants overlap training/model selection")
        self.head.eval(); device=next(self.head.parameters()).device
        for batch in torch.where(data.valid)[0].split(1024):
            with torch.no_grad():
                actions=None if data.actions is None else data.actions[batch].to(device)
                predictions=self.normalizer.decode(self.head.selected(data.features[batch].to(device),actions)).cpu()
            for index,prediction in zip(batch.tolist(),predictions.tolist()):
                observed=float(data.rewards[index])
                if not math.isfinite(prediction):raise ValueError("Nonfinite value prediction")
                yield dict(experiment=data.participant_keys[index][0],participant=data.participant_keys[index][1],
                    trial_id=data.trial_ids[index],split=data.split,encoder_id=data.encoder_id,
                    observed_reward=observed,predicted_reward=prediction,prediction_error=observed-prediction)
