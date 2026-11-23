"""Shared training, validation selection, held-out metrics and keyed predictions."""
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from biasformer.joint_data import JointCollator, validate_examples, SPLITS
from biasformer.joint_model import save_model
from biasformer.bias_schema import BIAS_NAMES
from biasformer.bias_metrics import binary_extended_metrics, ordinal_extended_metrics
from biasformer.person3_bridge import RewardNormalizer


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(path, value):
    Path(path).write_text(json.dumps(clean_json(value), indent=2, allow_nan=False), encoding="utf-8")


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def batch_objective(model, batch, outputs):
    modified = None
    pair_mask = batch.get("pair_mask")
    if model.joint_config.feedback_weight:
        if "modified_ids" in batch:
            modified = model(batch["modified_ids"], batch["modified_attention"])["choice_logits"]
        else:
            modified = outputs["choice_logits"]
            pair_mask = torch.zeros_like(batch["choice_mask"])
    return model.objective(outputs, batch, modified, pair_mask)


@torch.no_grad()
def predict_rows(model, tokenizer, rows, batch_size=16):
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(rows, batch_size=batch_size, collate_fn=JointCollator(
        tokenizer, model.joint_config.max_length, model.joint_config.cognitive))
    records, offset = [], 0
    for batch in loader:
        batch = move(batch, device)
        out = model(batch["input_ids"], batch["attention_mask"])
        probs = out["choice_logits"].softmax(-1).cpu().tolist()
        reward = (out["reward"] * model.reward_scale + model.reward_mean).cpu().tolist()
        bias = out["bias"].cls_probs.cpu().tolist()
        intensity = out["bias"].int_preds.cpu().tolist()
        for i in range(len(probs)):
            source = rows[offset + i]
            records.append({k: source[k] for k in ("sample_id", "experiment", "participant", "trial_index", "kind", "choice", "reward", "bias", "intensity")} | dict(
                input_sha256=hashlib.sha256(json.dumps(source["inputs"], sort_keys=True).encode()).hexdigest(),
                choice_probabilities=probs[i] if source["kind"] == "choice" else None,
                reward_prediction=reward[i] if source["kind"] == "choice" else None,
                bias_probabilities=bias[i], intensity_prediction=intensity[i]))
        offset += len(probs)
    return records


def metric_summary(records, bootstrap=0, seed=42):
    if bootstrap < 0: raise ValueError("Bootstrap count cannot be negative")
    choices = [r for r in records if r["choice"] is not None]
    result = {"samples": len(records), "participants": len({(r["experiment"], r["participant"]) for r in records})}
    if choices:
        p = np.array([r["choice_probabilities"] for r in choices])
        y = np.array([r["choice"] for r in choices], dtype=int)
        values = dict(accuracy=(p.argmax(1) == y).astype(float),
            nll=-np.log(np.clip(p[np.arange(len(p)), y], 1e-12, 1)),
            brier=((p - np.eye(2)[y]) ** 2).sum(1))
        result["choice"] = {"n": len(y), **{k: float(v.mean()) for k, v in values.items()}}
        result["choice"]["uniform_baseline"] = {"nll": float(np.log(2)), "brier": 0.5}
        if bootstrap:
            keys = [(r["experiment"], r["participant"]) for r in choices]
            unique = sorted(set(keys))
            lookup = {k: i for i, k in enumerate(unique)}
            ids = np.array([lookup[k] for k in keys])
            counts = np.bincount(ids)
            rng = np.random.default_rng(seed)
            intervals = {k: [] for k in values}
            totals = {k: np.bincount(ids, weights=v) for k, v in values.items()}
            if len(unique) >= 2:
                for _ in range(bootstrap):
                    selected = rng.integers(0, len(unique), len(unique))
                    for k in values:
                        intervals[k].append(float(totals[k][selected].sum() / counts[selected].sum()))
                result["choice"]["participant_bootstrap_ci95"] = {
                    k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in intervals.items()}
    reward = [r for r in records if r["reward"] is not None]
    if reward:
        e = np.array([r["reward_prediction"] - r["reward"] for r in reward])
        result["reward"] = dict(n=len(e), mse=float((e ** 2).mean()), mae=float(abs(e).mean()))
    result["bias"] = {}
    for i, name in enumerate(BIAS_NAMES):
        valid = [r for r in records if r["bias"][i] is not None]
        levels = [r for r in records if r["intensity"][i] is not None]
        result["bias"][name] = dict(classification={"n": 0, "status": "unassessable"},
                                   intensity={"n": 0, "status": "unassessable"})
        if valid:
            result["bias"][name]["classification"] = binary_extended_metrics(
                np.array([r["bias"][i] for r in valid]), np.array([r["bias_probabilities"][i] for r in valid]))
            from sklearn.metrics import precision_score,recall_score,f1_score
            yt=np.array([r['bias'][i] for r in valid],dtype=int)
            yp=np.array([r['bias_probabilities'][i]>=.5 for r in valid],dtype=int)
            if len(valid)>=5:
                result['bias'][name]['classification'].update(
                    precision=float(precision_score(yt,yp,zero_division=0)),
                    recall=float(recall_score(yt,yp,zero_division=0)),
                    f1=float(f1_score(yt,yp,zero_division=0)),
                    macro_f1=float(f1_score(yt,yp,labels=[0,1],average='macro',zero_division=0)))
        if levels:
            result["bias"][name]["intensity"] = ordinal_extended_metrics(
                np.array([r["intensity"][i] for r in levels]), np.array([r["intensity_prediction"][i] for r in levels]))
            from src.feedback.analysis import correlations
            result['bias'][name]['intensity']['correlation']=correlations(
                [r['intensity'][i] for r in levels],[r['intensity_prediction'][i] for r in levels])
    return result


def evaluate(model, tokenizer, rows, batch_size=16, bootstrap=1000):
    records = predict_rows(model, tokenizer, rows, batch_size)
    groups = defaultdict(list)
    for row in records:
        groups[row["experiment"]].append(row)
    report = dict(overall=metric_summary(records, bootstrap),
        per_experiment={k: metric_summary(v, bootstrap) for k, v in groups.items()},
        trained_tasks=model.trained_tasks,
        note="Output slots without a trained task are untrained; assessments are participant-level.")
    report["capabilities"] = {task: ("trained" if task in model.trained_tasks else "untrained")
        for task in ["choice", "reward", *[f"bias:{b}" for b in BIAS_NAMES], *[f"intensity:{b}" for b in BIAS_NAMES]]}
    from biasformer.joint_evaluation import behavioral_report
    report["behavior"] = behavioral_report(rows, records)
    return clean_json(report), records


def validation_score(model, records):
    """Normalize each validation component by its own valid-target count."""
    c = model.joint_config
    losses, counts = defaultdict(float), defaultdict(int)
    for r in records:
        if r["choice"] is not None:
            losses["choice"] -= math.log(max(r["choice_probabilities"][r["choice"]], 1e-12))
            counts["choice"] += 1
        if r["reward"] is not None and c.reward_weight:
            error = abs((r["reward_prediction"] - r["reward"]) / model.reward_scale.item())
            losses["reward"] += error * error / 2 if error < 1 else error - 0.5
            counts["reward"] += 1
        for i in range(4):
            if r["bias"][i] is not None and c.bias_weight:
                p = min(max(r["bias_probabilities"][i], 1e-7), 1 - 1e-7)
                y = r["bias"][i]
                losses["bias"] -= y * math.log(p) + (1-y) * math.log(1-p)
                counts["bias"] += 1
            if r["intensity"][i] is not None and c.intensity_weight:
                losses["intensity"] += abs(r["intensity_prediction"][i] - r["intensity"][i]) / 4
                counts["intensity"] += 1
    if not counts:
        raise ValueError("Validation has no targets with an enabled task")
    weights = dict(choice=1, reward=c.reward_weight, bias=c.bias_weight, intensity=c.intensity_weight)
    return sum(weights[k] * losses[k] / count for k, count in counts.items())


def train(model, tokenizer, parts, out, epochs=3, batch_size=8, lr=3e-5, patience=1,
          seed=42, freeze_encoder=False, provenance=None):
    assignments = validate_examples(parts)
    if not parts["train"] or not parts["val"] or min(epochs, batch_size, patience) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Nonempty train/val and positive training settings required")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Training output must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rewards = torch.tensor([r["reward"] for r in parts["train"] if r["reward"] is not None])
    if len(rewards):
        normalizer = RewardNormalizer.fit(rewards)
        model.reward_mean.fill_(normalizer.mean); model.reward_scale.fill_(normalizer.scale)
    if model.joint_config.feedback_weight and not any("modified_inputs" in r for r in parts["train"]):
        raise ValueError("No audited feedback training pairs")
    if freeze_encoder:
        model.choice_model.backbone.requires_grad_(False)
    c = model.joint_config
    tasks = set(model.trained_tasks)
    if any(r["choice"] is not None for r in parts["train"]): tasks.add("choice")
    if len(rewards) and c.reward_weight: tasks.add("reward")
    for i, name in enumerate(BIAS_NAMES):
        if c.bias_weight and any(r["bias"][i] is not None for r in parts["train"]): tasks.add(f"bias:{name}")
        if c.intensity_weight and any(r["intensity"][i] is not None for r in parts["train"]): tasks.add(f"intensity:{name}")
    model.trained_tasks = sorted(tasks)
    loader = DataLoader(parts["train"], batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), collate_fn=JointCollator(tokenizer, c.max_length, c.cognitive))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    device = next(model.parameters()).device
    best, bad, history = math.inf, 0, []
    metadata = dict(seed=seed, freeze_encoder=freeze_encoder,
        split_assignments=[dict(experiment=k[0], participant=k[1], split=v) for k, v in assignments.items()],
        provenance=provenance or {}, selection="weighted validation choice NLL, reward Huber, bias BCE, normalized intensity MAE",
        epochs_requested=epochs, batch_size=batch_size, lr=lr)
    for epoch in range(1, epochs + 1):
        model.train()
        if freeze_encoder: model.choice_model.backbone.eval()
        sums, steps = defaultdict(float), 0
        for batch in loader:
            batch = move(batch, device)
            active = (batch["choice_mask"].any() or (c.reward_weight and batch["reward_mask"].any())
                or (c.bias_weight and batch["cls_mask"].any()) or (c.intensity_weight and batch["int_mask"].any()))
            if not active: continue
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["input_ids"], batch["attention_mask"])
            loss, components = batch_objective(model, batch, outputs)
            if not torch.isfinite(loss): raise ValueError("Nonfinite joint loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sums["total"] += loss.item()
            for k, v in components.items(): sums[k] += v.item()
            steps += 1
        if not steps: raise ValueError("Training has no targets for enabled objectives")
        records = predict_rows(model, tokenizer, parts["val"], batch_size)
        score = validation_score(model, records)
        history.append(dict(epoch=epoch, validation_score=score, train={k: v/steps for k, v in sums.items()}))
        print(json.dumps(history[-1]), flush=True)
        if score < best:
            best, bad = score, 0
            save_model(model, tokenizer, out / "best", {**metadata, "best_epoch": epoch, "validation_score": score})
        else:
            bad += 1
        save_json(out / "history.json", history)
        if bad >= patience: break
    return history
