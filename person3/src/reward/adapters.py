"""Only explicit experienced feedback is parsed; offers and scores are not rewards."""
from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class RewardObservation:
    value: float
    start: int
    end: int
    kind: str


class RewardAdapter:
    def __init__(self, experiment, pattern, kind="received_reward", bounds=None):
        self.experiment = experiment
        self.pattern = re.compile(pattern, re.I)
        self.kind = kind
        self.bounds = bounds

    def validate(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Reward must be finite")
        if self.bounds and not self.bounds[0] <= value <= self.bounds[1]:
            raise ValueError("Reward outside configured task bounds")
        return value

    def extract(self, outcome):
        if not isinstance(outcome, str):
            return None
        matches = list(self.pattern.finditer(outcome))
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("Ambiguous feedback: multiple experienced rewards")
        m = matches[0]
        return RewardObservation(self.validate(m.group("reward")), *m.span("reward"), self.kind)

    def replace(self, outcome, replacement=None, mask_token="[MASKED_REWARD]"):
        observation = self.extract(outcome)
        if observation is None:
            raise ValueError("No supported reward in source outcome")
        text = mask_token if replacement is None else format(self.validate(replacement), ".12g")
        if not text or "<<" in text or "\n" in text:
            raise ValueError("Invalid replacement token")
        return outcome[:observation.start] + text + outcome[observation.end:]


NUMBER = r"(?P<reward>[-+]?(?:\d+(?:\.\d*)?|\.\d+))"


def get_adapter(experiment):
    # Bahrami's range is supplied by the prior-work notes, pending raw-data audit.
    if experiment == "bahrami2020four/exp.csv":
        return RewardAdapter(experiment, r"\bYou (?:get|receive|received|win|won) " + NUMBER + r" points\b", bounds=(1, 98))
    if experiment == "peterson2021using/exp1.csv":
        return RewardAdapter(experiment, r"\bYou receive " + NUMBER + r" points by selecting this option\b")
    if experiment == "wulff2018sampling/exp1.csv":
        return RewardAdapter(experiment, r"\band observe " + NUMBER + r" points\b", kind="sampling_observation")
    raise ValueError(f"No audited reward grammar for {experiment!r}; do not infer reward from arbitrary numbers")
