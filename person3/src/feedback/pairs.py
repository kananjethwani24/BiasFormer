"""Single-source feedback interventions for a later decision, never a changed label."""
from dataclasses import dataclass, replace
import random
from src.data import Context, context_at


@dataclass(frozen=True)
class RewardDonor:
    experiment: str
    participant: str
    trial_index: int
    reward: float
    split: str
    match_key: str = ""


@dataclass(frozen=True)
class ContrastivePair:
    original: Context
    modified: Context
    source_trial_id: int
    target_action: str
    original_reward: float
    modified_reward: float | None
    manipulation: str
    provenance: str

    @property
    def pair_id(self):
        import json
        key = [self.original.experiment, self.original.participant,
                           self.source_trial_id, self.original.prediction_trial,
                           self.manipulation]
        if self.manipulation != "mask":
            key.extend([self.modified_reward, self.provenance])
        return json.dumps(key, separators=(",", ":"))

    def validate(self, adapter):
        a, b = self.original, self.modified
        if a.experiment != adapter.experiment:
            raise ValueError("Reward adapter does not match the experiment")
        if replace(a, history=()) != replace(b, history=()) or len(a.history) != len(b.history):
            raise ValueError("Pair changes participant, prediction or non-feedback context")
        if self.target_action not in a.options or len(set(a.options)) != len(a.options):
            raise ValueError("Explicit valid action space required")
        if self.source_trial_id >= a.prediction_trial:
            raise ValueError("Feedback must precede the predicted decision")
        if [t.index for t in a.history] != sorted(set(t.index for t in a.history)):
            raise ValueError("History IDs must be ordered and unique")
        changes = 0
        for x, y in zip(a.history, b.history):
            if x.index >= a.prediction_trial or replace(x, outcome="") != replace(y, outcome=""):
                raise ValueError("Future information or changed actions/state")
            if x.index == self.source_trial_id:
                obs = adapter.extract(x.outcome)
                if obs is None or obs.value != self.original_reward:
                    raise ValueError("Source reward metadata mismatch")
                if self.manipulation == "mask":
                    expected = adapter.replace(x.outcome)
                    if self.modified_reward is not None:
                        raise ValueError("Masked reward metadata must be null")
                elif self.manipulation in {"swap", "counterfactual"}:
                    if self.modified_reward is None:
                        raise ValueError("Replacement reward missing")
                    expected = adapter.replace(x.outcome, self.modified_reward)
                else:
                    raise ValueError("Unknown manipulation")
                if expected != y.outcome or x.outcome == y.outcome:
                    raise ValueError("Incorrect or no-op reward replacement")
                changes += 1
            elif x != y:
                raise ValueError("Only the source feedback may differ")
        if changes != 1 or not self.provenance:
            raise ValueError("Exactly one source and documented provenance required")

    def record(self):
        import hashlib
        return dict(pair_id=self.pair_id, experiment=self.original.experiment,
                    participant=self.original.participant, source_trial_id=self.source_trial_id,
                    prediction_trial_id=self.original.prediction_trial,
                    target_action=self.target_action, original_reward=self.original_reward,
                    modified_reward=self.modified_reward, manipulation=self.manipulation,
                    provenance=self.provenance,
                    original_context_sha256=hashlib.sha256(self.original.render().encode()).hexdigest(),
                    modified_context_sha256=hashlib.sha256(self.modified.render().encode()).hexdigest())


def make_pair(history, prediction_position, adapter, manipulation="mask", replacement=None,
              provenance=None, max_history=64):
    if history.experiment != adapter.experiment or not 1 <= prediction_position < len(history.trials):
        raise ValueError("Adapter mismatch or no previous trial")
    previous, current = history.trials[prediction_position - 1:prediction_position + 1]
    if current.index != previous.index + 1:
        raise ValueError("Cannot treat a gap as the next decision")
    original = context_at(history, prediction_position, max_history)
    # Fail closed if the same supported feedback grammar appears in state/instructions.
    # Reconstruct from raw task data rather than masking a duplicate incompletely.
    for text in [original.instruction, original.state, *(t.state for t in original.history)]:
        if adapter.extract(text) is not None:
            raise ValueError("Feedback occurs outside outcome; audit/reparse raw transcript")
    observation = adapter.extract(previous.outcome)
    if observation is None:
        raise ValueError("Source has no supported feedback")
    if manipulation == "mask":
        if replacement is not None:
            raise ValueError("Mask does not accept a replacement")
        provenance = provenance or "numeric experienced-feedback masking diagnostic"
    elif manipulation in {"swap", "counterfactual"}:
        if not provenance:
            raise ValueError("Explicit replacement provenance/justification required")
        if replacement is None:
            raise ValueError("Explicit replacement required")
        replacement = adapter.validate(replacement)
        if replacement == observation.value:
            raise ValueError("Replacement must change feedback")
    else:
        raise ValueError("Unknown manipulation")
    changed = replace(original.history[-1], outcome=adapter.replace(previous.outcome, replacement))
    modified = replace(original, history=original.history[:-1] + (changed,))
    pair = ContrastivePair(original, modified, previous.index, current.action,
                           observation.value, replacement, manipulation, provenance)
    pair.validate(adapter)
    return pair


def choose_donor(donors, *, experiment, participant, source_trial, split,
                 strategy="within_participant", seed=42, match_key=None):
    if strategy not in {"within_participant", "within_experiment", "matched"}:
        raise ValueError("Unknown donor strategy")
    if split not in {"train", "val", "test"}:
        raise ValueError("Unknown split")
    valid = []
    for d in donors:
        if d.experiment != experiment:
            continue
        if d.participant == participant:
            if d.split != split or d.trial_index >= source_trial:
                continue
        elif strategy == "within_participant" or d.split != "train":
            continue
        if strategy == "matched" and (not match_key or d.match_key != match_key):
            continue
        valid.append(d)
    if not valid:
        raise ValueError("No past/split-safe donor available")
    return random.Random(seed).choice(sorted(valid, key=lambda d: (d.participant, d.trial_index, d.reward)))


def swap_pair(history, position, adapter, donors, split, strategy="within_participant",
              seed=42, match_key=None, scientific_justification=None):
    if not scientific_justification:
        raise ValueError("Real swaps require a task-specific scientific justification")
    source = history.trials[position - 1]
    obs = adapter.extract(source.outcome)
    if obs is None:
        raise ValueError("Missing source reward")
    donor = choose_donor([d for d in donors if d.reward != obs.value], experiment=history.experiment,
                         participant=history.participant, source_trial=source.index, split=split,
                         strategy=strategy, seed=seed, match_key=match_key)
    provenance = f"{strategy}; donor={donor}; rationale={scientific_justification}"
    return make_pair(history, position, adapter, "swap", donor.reward, provenance)
