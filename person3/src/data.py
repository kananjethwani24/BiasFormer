"""Adapters for Person 1 histories; model inputs omit duplicate previous_* fields."""
from dataclasses import dataclass, replace
import json
import re
from pathlib import Path


@dataclass(frozen=True)
class Trial:
    index: int
    state: str
    action: str
    outcome: str
    options: tuple[str, ...]


@dataclass(frozen=True)
class History:
    experiment: str
    participant: str
    instruction: str
    trials: tuple[Trial, ...]

    @property
    def key(self):
        return (self.experiment, self.participant)


@dataclass(frozen=True)
class Context:
    experiment: str
    participant: str
    prediction_trial: int
    instruction: str
    history: tuple[Trial, ...]
    state: str
    options: tuple[str, ...]

    def render(self):
        # JSON escaping prevents feedback strings from altering record structure.
        return json.dumps({"instruction": self.instruction,
            "history": [{"trial": t.index, "state": t.state, "action": t.action,
                         "feedback": t.outcome} for t in self.history],
            "next_state": self.state, "available_actions": self.options}, ensure_ascii=False)


def history_from_dict(raw):
    trials = tuple(Trial(int(t["trial_index"]), str(t.get("state", "")),
                         str(t["current_decision"]), str(t.get("outcome", "")),
                         tuple(str(x) for x in t.get("options", []))) for t in raw["trials"])
    indices = [t.index for t in trials]
    if not trials or indices != sorted(set(indices)) or any(not t.action for t in trials):
        raise ValueError("History must have nonempty actions and unique ordered trial IDs")
    instruction = raw.get("instruction", raw["trials"][0].get("instruction", ""))
    if raw["experiment"] == "peterson2021using/exp1.csv":
        # Person 1's seen_keys is cumulative across problems. Peterson supplies
        # current options explicitly; use visible descriptions, never future choices.
        current_options = tuple(sorted(set(re.findall(r"\bOption ([A-Z])\b", instruction))))
        corrected = []
        for trial in trials:
            visible = tuple(sorted(set(re.findall(r"\bOption ([A-Z])\b", trial.state))))
            if visible:
                current_options = visible
            if not current_options:
                current_options = trial.options
            if len(current_options) != 2 or trial.action not in current_options:
                raise ValueError("Peterson requires two current visible options; audit raw task text")
            corrected.append(replace(trial, options=current_options))
        trials = tuple(corrected)
    return History(str(raw["experiment"]), str(raw["participant"]), str(instruction), trials)


def iter_histories(path, experiment=None):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            if experiment is None or raw["experiment"] == experiment:
                yield history_from_dict(raw)


def context_at(history, position, max_history=None):
    if not 0 <= position < len(history.trials):
        raise ValueError("Prediction position outside history")
    if max_history is not None and max_history < 1:
        raise ValueError("max_history must be positive")
    current = history.trials[position]
    start = 0 if max_history is None else max(0, position - max_history)
    return Context(history.experiment, history.participant, current.index,
                   history.instruction, history.trials[start:position], current.state, current.options)


def load_split_manifest(path):
    """JSON list of {experiment, participant, split}; never silently re-split."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    for row in rows:
        key = str(row["experiment"]), str(row["participant"])
        if key in result or row["split"] not in {"train", "val", "test"}:
            raise ValueError("Duplicate participant or invalid split in manifest")
        result[key] = row["split"]
    return result


def export_split_manifest(data_dir, destination):
    """Read only ID columns from supplied Parquet splits (requires pyarrow)."""
    import pandas as pd
    rows, seen = [], set()
    for split in ("train", "val", "test"):
        df = pd.read_parquet(Path(data_dir) / f"{split}.parquet", columns=["experiment", "participant"])
        for e, p in df.drop_duplicates().itertuples(index=False, name=None):
            key = str(e), str(p)
            if key in seen:
                raise ValueError(f"Participant overlaps between splits: {key}")
            seen.add(key)
            rows.append(dict(experiment=key[0], participant=key[1], split=split))
    Path(destination).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return len(rows)
