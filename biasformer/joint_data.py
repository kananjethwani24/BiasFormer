"""Canonical supervised examples, with labels separated from rendered inputs."""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from biasformer import person2 as p2
from biasformer.bias_schema import BIAS_NAMES, LABEL_COLUMNS, INTENSITY_COLUMNS
from biasformer.person3_bridge import get_adapter

SPLITS = ("train", "val", "test")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def corrected_options(frame, key):
    """Use displayed options, never choices observed elsewhere in the experiment."""
    frame = frame.sort_values(["participant", "trial_index"]).copy()
    for _, group in frame.groupby("participant", sort=False):
        _, carried = p2.split_instruction(key, group.instruction.iloc[0])
        for idx, row in group.iterrows():
            state = p2.strip_press(row.state)
            if state:
                carried = state
            options = sorted(p2.parse_options(key, carried))
            if len(options) != 2 or row.current_decision not in options:
                raise ValueError(f"Cannot establish two visible options: {key}, trial {row.trial_index}")
            frame.at[idx, "options"] = options
    return frame


def choice_examples(frame, key, max_history=5, feedback_mask=False):
    frame = corrected_options(frame, key)
    rows = p2.build_rows(frame, key, max_hist=max_history)
    reward_by_id = {}
    try:
        adapter = get_adapter(p2.EXPS[key])
    except ValueError:
        adapter = None
    for r in frame.itertuples():
        reward = adapter.extract(r.outcome) if adapter else None
        reward_by_id[(str(r.participant), int(r.trial_index))] = reward.value if reward else None
    examples = []
    for row in rows.to_dict("records"):
        # Only this explicit whitelist ever enters the encoder.
        inputs = dict(instruction=p2.safe_text(row["instruction"]), state=p2.safe_text(row["state"]),
            options=[str(k) for k in row["options"]],
            hist=[(int(pos), str(letter), p2.safe_text(desc), p2.safe_text(outcome))
                  for pos, letter, desc, outcome in row["hist"]], h_used=int(row["h_used"]))
        example = dict(
            sample_id=json.dumps([row["experiment"], str(row["participant"]), int(row["trial_index"]) ]),
            experiment=row["experiment"], participant=str(row["participant"]),
            trial_index=int(row["trial_index"]), kind="choice", inputs=inputs,
            choice=int(row["label"]), reward=reward_by_id[(str(row["participant"]), int(row["trial_index"]))],
            bias=[None] * 4, intensity=[None] * 4)
        if feedback_mask and adapter and inputs["hist"] and adapter.extract(inputs["hist"][-1][3]):
            import copy
            modified = copy.deepcopy(inputs)
            modified["hist"] = [list(t) for t in modified["hist"]]
            modified["hist"][-1][3] = adapter.replace(modified["hist"][-1][3])
            example["modified_inputs"] = modified
        examples.append(example)
    return examples


def bias_examples(labels, jansen=None, raw_texts=None):
    """One assessment per participant; reuse Person 4's allowed feature extractors.

    Confirmation features describe a separate task phase, so these examples are
    retrospective participant assessments, not pre-decision predictions.
    """
    from biasformer.confirmation_features import features_for, FEATURE_NAMES
    answers = {} if jansen is None else {
        (str(r["experiment"]), str(r["participant"])): r for r in jansen.to_dict("records")}
    examples = []
    for row in labels.to_dict("records"):
        key = str(row["experiment"]), str(row["participant"])
        cls = [None if pd.isna(row[c]) else float(row[c]) for c in LABEL_COLUMNS]
        levels = [None if pd.isna(row[c]) else float(row[c]) for c in INTENSITY_COLUMNS]
        if any(x is not None for x in cls[:2] + levels[:2]):
            raise ValueError("Anchoring/framing have no validated individual labels")
        features, allowed_bias = None, None
        if cls[3] is not None or levels[3] is not None:
            if key not in answers:
                raise ValueError(f"Missing allowed Jansen answers for {key}")
            source = answers[key]
            if "split" in source and source["split"] != row["split"]:
                raise ValueError("Jansen input split differs from label split")
            values = []
            for q in range(1, 21):
                v = source[f"answer_q{q:02d}"]
                if pd.isna(v):
                    values.append(f"question {q}: missing")
                else:
                    if float(v) != int(v) or not 0 <= int(v) < 5:
                        raise ValueError("Jansen answer outside 0..4")
                    values.append(f"question {q}: answer {int(v)}")
            features, allowed_bias = "; ".join(values), 3
        elif cls[2] is not None or levels[2] is not None:
            if raw_texts is None or key not in raw_texts:
                raise ValueError(f"Missing raw source for confirmation inputs: {key}")
            f = features_for(key[0], raw_texts[key])
            features = "; ".join(f"{name}: {float(f[name]):.8g}" for name in FEATURE_NAMES if math.isfinite(f[name]))
            if not features:
                raise ValueError(f"No allowed confirmation features for {key}")
            allowed_bias = 2
        if features is None:
            continue
        if any(v is not None for i, v in enumerate(cls) if i != allowed_bias):
            raise ValueError("Bias example has labels from a different measurement")
        if any(v is not None for i, v in enumerate(levels) if i != allowed_bias):
            raise ValueError("Intensity example has labels from a different measurement")
        examples.append(dict(sample_id=json.dumps([*key, "assessment"]), experiment=key[0],
            participant=key[1], trial_index=None, kind="assessment", split=row["split"],
            inputs=dict(instruction="Assess behavioral tendencies from separate permitted observations.",
                        state=features, options=[], hist=[], h_used=0),
            choice=None, reward=None, bias=cls, intensity=levels))
    return examples


def validate_examples(parts):
    assignments, ids = {}, set()
    for split, rows in parts.items():
        if split not in SPLITS:
            raise ValueError("Invalid split")
        for row in rows:
            key = row["experiment"], str(row["participant"])
            if key in assignments and assignments[key] != split:
                raise ValueError(f"Participant crosses splits: {key}")
            assignments[key] = split
            if row["sample_id"] in ids:
                raise ValueError("Duplicate sample ID")
            ids.add(row["sample_id"])
            if len(row["bias"]) != 4 or len(row["intensity"]) != 4:
                raise ValueError("Four canonical bias targets required")
            for values, upper in ((row["bias"], 1), (row["intensity"], 4)):
                if any(v is not None and (not math.isfinite(v) or int(v) != v or not 0 <= v <= upper) for v in values):
                    raise ValueError("Invalid bias target")
            if row["reward"] is not None and not math.isfinite(row["reward"]):
                raise ValueError("Nonfinite reward")
            if row["choice"] is not None and row["choice"] not in (0, 1):
                raise ValueError("Only two-action choice tasks are supported")
            if row["kind"] not in {"choice", "assessment"}:
                raise ValueError("Unknown sample kind")
            inputs = row["inputs"]
            if inputs["h_used"] != len(inputs["hist"]) or any(len(t) != 4 for t in inputs["hist"]):
                raise ValueError("Invalid completed-history representation")
            if row["kind"] == "assessment" and (row["choice"] is not None or row["reward"] is not None):
                raise ValueError("Participant assessments cannot supervise trial targets")
            if row["kind"] == "choice" and (len(inputs["options"]) != 2 or len(set(inputs["options"])) != 2):
                raise ValueError("Choice examples need two distinct current actions")
            if set(row["inputs"]) != {"instruction", "state", "options", "hist", "h_used"}:
                raise ValueError("Unexpected encoder input fields")
            if "modified_inputs" in row:
                a, b = row["inputs"], row["modified_inputs"]
                if row["choice"] is None or set(a) != set(b) or any(a[k] != b[k] for k in a if k != "hist"):
                    raise ValueError("Feedback pair changes non-feedback input")
                if len(a["hist"]) != len(b["hist"]):
                    raise ValueError("Feedback pair changes history length")
                changed = 0
                adapter = get_adapter(row["experiment"])
                for old, new in zip(a["hist"], b["hist"]):
                    if list(old[:3]) != list(new[:3]):
                        raise ValueError("Feedback pair changes action/state")
                    if old[3] != new[3]:
                        if adapter.replace(old[3]) != new[3]:
                            raise ValueError("Only audited reward masking is supported")
                        changed += 1
                if changed != 1:
                    raise ValueError("Feedback pair needs exactly one changed reward")
    return assignments


def render_example(row, cognitive=True):
    return p2.render(row["inputs"], cognitive)


class JointCollator:
    def __init__(self, tokenizer, max_length=1024, cognitive=True):
        self.tokenizer, self.max_length, self.cognitive = tokenizer, max_length, cognitive

    def __call__(self, rows):
        texts = [render_example(r, self.cognitive) for r in rows]
        encoded = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if encoded["input_ids"].shape[1] > self.max_length:
            raise ValueError("Context exceeds max_length; reduce history explicitly before training")
        cls = np.array([[np.nan if v is None else v for v in r["bias"]] for r in rows])
        levels = np.array([[np.nan if v is None else v for v in r["intensity"]] for r in rows])
        from biasformer.training import make_target_tensors
        result = dict(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
            choices=torch.tensor([r["choice"] if r["choice"] is not None else 0 for r in rows]),
            choice_mask=torch.tensor([r["choice"] is not None for r in rows]),
            rewards=torch.tensor([r["reward"] if r["reward"] is not None else 0.0 for r in rows], dtype=torch.float32),
            reward_mask=torch.tensor([r["reward"] is not None for r in rows]),
            **make_target_tensors(cls, levels))
        if any("modified_inputs" in r for r in rows):
            modified = self.tokenizer([p2.render(r.get("modified_inputs", r["inputs"]), self.cognitive) for r in rows],
                                      padding=True, truncation=False, return_tensors="pt")
            if modified["input_ids"].shape[1] > self.max_length:
                raise ValueError("Modified context exceeds max_length")
            result.update(modified_ids=modified["input_ids"], modified_attention=modified["attention_mask"],
                          pair_mask=torch.tensor(["modified_inputs" in r for r in rows]))
        return result
