"""Actual shared-model adapters for Person 3 inference and feature export."""
import os
from types import SimpleNamespace
import torch
from biasformer import person2 as p2
from biasformer.joint_model import load_model
from biasformer.joint_data import JointCollator
from biasformer.joint_training import sha256
from biasformer.person3_bridge import PERSON3_ROOT
from src.feedback.inference import ChoiceBatch


def context_example(context):
    reverse = {v: k for k, v in p2.EXPS.items()}
    if context.experiment not in reverse:
        raise ValueError("No audited Person 2 task renderer for this experiment")
    key = reverse[context.experiment]
    instruction, first = p2.split_instruction(key, context.instruction)
    if not context.state.strip():
        raise ValueError("Context must have explicit current problem; use prepared canonical histories")
    current = p2.strip_press(context.state)
    displayed = tuple(sorted(p2.parse_options(key, current)))
    if displayed != tuple(context.options) or len(displayed) != 2:
        raise ValueError("Context action space differs from displayed task")
    hist, carried = [], first
    indexes = [t.index for t in context.history]
    if indexes != sorted(set(indexes)):
        raise ValueError("History trial IDs must be unique and chronological")
    for trial in context.history:
        if trial.index >= context.prediction_trial:
            raise ValueError("Current/future trial in encoder history")
        state = p2.strip_press(trial.state)
        if state: carried = state
        descriptions = p2.parse_options(key, carried)
        options = sorted(descriptions)
        if len(options) != 2 or trial.action not in options:
            raise ValueError("Historical action meaning is unavailable")
        hist.append((options.index(trial.action), trial.action, descriptions[trial.action], trial.outcome))
    return dict(inputs=dict(instruction=instruction, state=current, options=list(context.options),
                            hist=hist, h_used=len(hist)), choice=None, reward=None,
                bias=[None]*4, intensity=[None]*4)


class SharedPredictor:
    def __init__(self, tokenizer, model, encoder_id="unsaved", allow_untrained=False):
        self.tokenizer, self.model, self.encoder_id = tokenizer, model.eval(), encoder_id
        self.allow_untrained = allow_untrained

    @classmethod
    def load(cls, checkpoint, device="cpu", allow_untrained=False):
        from pathlib import Path
        tokenizer, model, metadata = load_model(checkpoint, device)
        predictor = cls(tokenizer, model, sha256(Path(checkpoint) / "joint.pt"), allow_untrained)
        predictor.metadata = metadata
        return predictor

    @torch.no_grad()
    def _forward(self, contexts):
        config = self.model.joint_config
        if any(len(c.history) > config.max_history for c in contexts):
            raise ValueError("Inference context exceeds checkpoint history setting")
        batch = JointCollator(self.tokenizer, config.max_length, config.cognitive)(
            [context_example(c) for c in contexts])
        device = next(self.model.parameters()).device
        self.model.eval()
        return self.model(batch["input_ids"].to(device), batch["attention_mask"].to(device))

    def predict(self, contexts, pair_ids, action_labels):
        if "choice" not in self.model.trained_tasks and not self.allow_untrained:
            raise ValueError("Checkpoint has no trained choice head")
        if (len(contexts) != len(pair_ids) or len(set(pair_ids)) != len(pair_ids)
                or any(tuple(c.options) != tuple(action_labels) for c in contexts)):
            raise ValueError("Prediction IDs or ordered action labels do not match")
        return ChoiceBatch(pair_ids, tuple(action_labels), self._forward(contexts)["choice_logits"].cpu(), logits=True)

    def encode(self, contexts, sample_ids):
        if len(contexts) != len(sample_ids):
            raise ValueError("Representation IDs do not align")
        return SimpleNamespace(sample_ids=sample_ids, features=self._forward(contexts)["pooled"].cpu())


def load_predictor():
    return SharedPredictor.load(os.environ["BIASFORMER_CHECKPOINT"], os.environ.get("BIASFORMER_DEVICE", "cpu"))


load_encoder = load_predictor


def load_software_predictor():
    """Explicit untrained fixture factory for Person 3's --synthetic CLI only."""
    if os.environ.get("BIASFORMER_SOFTWARE_ONLY") != "1":
        raise ValueError("Untrained fixture inference requires BIASFORMER_SOFTWARE_ONLY=1")
    return SharedPredictor.load(os.environ["BIASFORMER_CHECKPOINT"], "cpu", allow_untrained=True)
