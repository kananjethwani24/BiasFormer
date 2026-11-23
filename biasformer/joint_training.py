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


def supervised_tasks(model, batch):
    """Capabilities actually supervised in this batch, separate from presence."""
    c = model.joint_config
    tasks = set()
    if batch["choice_mask"].any(): tasks.add("choice")
    if c.reward_weight and batch["reward_mask"].any(): tasks.add("reward")
    for i, name in enumerate(BIAS_NAMES):
        if c.bias_weight and batch["cls_mask"][:, i].any(): tasks.add(f"bias:{name}")
        if c.intensity_weight and batch["int_mask"][:, i].any(): tasks.add(f"intensity:{name}")
    return tasks


def row_tasks(model, row):
    """Enabled, valid supervision in one canonical row (no new task meanings)."""
    c = model.joint_config
    tasks = set()
    if row["choice"] is not None: tasks.add("choice")
    if c.reward_weight and row["reward"] is not None: tasks.add("reward")
    for i, name in enumerate(BIAS_NAMES):
        if c.bias_weight and row["bias"][i] is not None: tasks.add(f"bias:{name}")
        if c.intensity_weight and row["intensity"][i] is not None: tasks.add(f"intensity:{name}")
    return tasks


def canonical_fingerprints(parts):
    return {split: hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest() for split, rows in parts.items()}


def training_contract(model, parts, seed, trainer):
    """Actual canonical population and settings, separate from external claims."""
    return dict(trainer=trainer, seed=seed, canonical_data_sha256=canonical_fingerprints(parts),
        objective_weights=dict(choice=1., reward=model.joint_config.reward_weight,
            classification=model.joint_config.bias_weight, intensity=model.joint_config.intensity_weight,
            feedback=model.joint_config.feedback_weight),
        splits={s: dict(records=len(rs), participants=len({(r["experiment"], r["participant"]) for r in rs}),
            eligible_records=sum(bool(row_tasks(model, r)) for r in rs),
            eligible_targets={task: sum(task in row_tasks(model, r) for r in rs)
                for task in sorted(set().union(*(row_tasks(model, r) for r in rs)))}) for s, rs in parts.items()})


def record_supervision(model, rows, progress):
    """Count actual optimized draws separately from unique samples/participants."""
    batch_tasks = set()
    for row in rows:
        for task in row_tasks(model, row):
            entry = progress.setdefault(task, dict(draws=0, updates=0, sample_ids=set(), participants=set()))
            entry["draws"] += 1
            entry["sample_ids"].add(row["sample_id"])
            entry["participants"].add((row["experiment"], row["participant"]))
            batch_tasks.add(task)
    for task in batch_tasks: progress[task]["updates"] += 1
    model.trained_tasks = sorted(set(model.trained_tasks) | batch_tasks)


def supervision_summary(progress):
    return {task: dict(optimized_sample_draws=e["draws"], optimizer_updates=e["updates"],
        unique_samples=len(e["sample_ids"]), unique_participants=len(e["participants"]),
        optimized_sample_ids_sha256=hashlib.sha256(json.dumps(sorted(e["sample_ids"])).encode()).hexdigest())
        for task, e in progress.items()}


def step_preserving_masked_bias(model, optimizer, batch):
    """Protect inactive bias rows and whole choice/reward heads from optimizer state.

    The established function name is retained for existing integration callers.
    """
    c = model.joint_config
    protected = []
    for head, active in ((model.choice_model.head, batch["choice_mask"].any()),
                         (model.reward_head, c.reward_weight and batch["reward_mask"].any())):
        if not active:
            for parameter in head.parameters():
                inactive = torch.ones(parameter.shape[0], dtype=torch.bool, device=parameter.device)
                protected.append((parameter, inactive, parameter.detach().clone()))
    for head, mask, enabled in ((model.bias_head.cls_head, batch["cls_mask"], c.bias_weight),
                                 (model.bias_head.int_head, batch["int_mask"], c.intensity_weight)):
        inactive = ~mask.any(dim=0) if enabled else torch.ones(4, dtype=torch.bool, device=mask.device)
        for parameter in head.parameters():
            if inactive.any():
                protected.append((parameter, inactive, parameter.detach()[inactive].clone()))
    optimizer.step()
    with torch.no_grad():
        for parameter, inactive, values in protected:
            parameter[inactive] = values
            # A later active batch must not inherit stale masked-row momentum.
            for value in optimizer.state.get(parameter, {}).values():
                if torch.is_tensor(value) and value.shape == parameter.shape:
                    value[inactive] = 0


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


def fit_reward_normalizer(model, parts):
    """Reuse Person 3 normalization on eligible train rows only; never refit off."""
    rows = [r for r in parts["train"] if r["kind"] == "choice" and r["reward"] is not None]
    enabled = bool(model.joint_config.reward_weight)
    if enabled and rows:
        normalizer = RewardNormalizer.fit(torch.tensor([r["reward"] for r in rows], dtype=torch.float32))
        model.reward_mean.fill_(normalizer.mean)
        model.reward_scale.fill_(normalizer.scale)
    return dict(status="fitted_on_train" if enabled and rows else "preserved_no_enabled_training_targets",
                fit_split="train" if enabled and rows else None,
                n_fit=len(rows) if enabled else 0,
                eligible_train_targets=len(rows),
                fit_rows_sha256=hashlib.sha256(json.dumps(
                    [(r["sample_id"], r["reward"]) for r in rows] if enabled else [],
                    separators=(",", ":")).encode()).hexdigest(),
                mean=model.reward_mean.item(), scale=model.reward_scale.item())


def prediction_record(model, source, probabilities, reward, bias, intensity, provenance=None):
    """One keyed export shared by live/cached inference, in original units."""
    mean, scale = model.reward_mean.item(), model.reward_scale.item()
    if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Reward normalization must be finite with positive scale")
    trial = source["kind"] == "choice"
    if trial and not math.isfinite(reward):
        raise ValueError("Nonfinite immediate reward prediction")
    observed = source["reward"]
    valid = trial and observed is not None
    return {k: source[k] for k in ("sample_id", "experiment", "participant", "trial_index",
        "kind", "choice", "reward", "bias", "intensity")} | dict(
        input_sha256=hashlib.sha256(json.dumps(source["inputs"], sort_keys=True).encode()).hexdigest(),
        choice_probabilities=probabilities if trial else None,
        reward_prediction=reward if trial else None,
        prediction_error=observed - reward if valid else None,
        reward_target_valid=valid,
        reward_semantics="scalar immediate experienced reward; pre-decision estimate",
        reward_head_status="trained" if "reward" in model.trained_tasks else "untrained",
        reward_normalization=dict(mean=mean, scale=scale),
        model_variant="B" if model.joint_config.cognitive else "A",
        target_masks=dict(choice=source["choice"] is not None, reward=valid,
            classification=[v is not None for v in source["bias"]],
            intensity=[v is not None for v in source["intensity"]]),
        capabilities={task: ("unsupported" if task.split(":")[-1] in {"anchoring", "framing"}
            else "trained" if task in model.trained_tasks else "untrained") for task in
            ["choice", "reward", *[f"bias:{n}" for n in BIAS_NAMES], *[f"intensity:{n}" for n in BIAS_NAMES]]},
        output_note="Raw architectural slots; consult capabilities and target_masks. Untrained slots are software outputs, not trained performance.",
        provenance=provenance or {}, bias_probabilities=bias, intensity_prediction=intensity)


@torch.no_grad()
def predict_rows(model, tokenizer, rows, batch_size=16, provenance=None):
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
            records.append(prediction_record(model, source, probs[i], reward[i], bias[i], intensity[i], provenance))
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


def evaluate(model, tokenizer, rows, batch_size=16, bootstrap=1000, provenance=None):
    records = predict_rows(model, tokenizer, rows, batch_size, provenance=provenance)
    groups = defaultdict(list)
    for row in records:
        groups[row["experiment"]].append(row)
    report = dict(overall=metric_summary(records, bootstrap),
        per_experiment={k: metric_summary(v, bootstrap) for k, v in groups.items()},
        trained_tasks=model.trained_tasks,
        provenance=provenance or {},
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
    reward_normalization = fit_reward_normalizer(model, parts)
    if model.joint_config.feedback_weight and not any("modified_inputs" in r for r in parts["train"]):
        raise ValueError("No audited feedback training pairs")
    if freeze_encoder:
        model.choice_model.backbone.requires_grad_(False)
    c = model.joint_config
    eligible = [r for r in parts["train"] if row_tasks(model, r)]
    if not eligible: raise ValueError("Training has no targets for enabled objectives")
    indices_by_id = {r["sample_id"]: i for i, r in enumerate(parts["train"])}
    collator = JointCollator(tokenizer, c.max_length, c.cognitive)
    def training_collate(rows):
        return {**collator(rows), "row_indices": torch.tensor([indices_by_id[r["sample_id"]] for r in rows])}
    loader = DataLoader(eligible, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), collate_fn=training_collate)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    device = next(model.parameters()).device
    best, bad, history = math.inf, 0, []
    progress = {}
    metadata = dict(seed=seed, freeze_encoder=freeze_encoder,
        split_assignments=[dict(experiment=k[0], participant=k[1], split=v) for k, v in assignments.items()],
        provenance=provenance or {}, selection="weighted validation choice NLL, reward Huber, bias BCE, normalized intensity MAE",
        epochs_requested=epochs, batch_size=batch_size, lr=lr,
        training_contract=training_contract(model, parts, seed, "live"),
        sampling=dict(policy="Uniform shuffle without replacement over enabled eligible records per epoch", eligible_rows=len(eligible)),
        optimizer=dict(name="AdamW", learning_rate=lr, weight_decay=optimizer.param_groups[0]["weight_decay"], schedule="none", gradient_accumulation=1),
        selection_contract=dict(criterion="weighted validation choice NLL, normalized reward Huber, bias BCE, intensity MAE/4",
            improvement_threshold=0., patience=patience, min_direction=True),
        reward_normalization=reward_normalization)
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
            step_preserving_masked_bias(model, optimizer, batch)
            record_supervision(model, [parts["train"][i] for i in batch["row_indices"].tolist()], progress)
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
            save_model(model, tokenizer, out / "best", {**metadata, "best_epoch": epoch, "validation_score": score,
                "actual_supervision": supervision_summary(progress)})
        else:
            bad += 1
        save_json(out / "history.json", history)
        if bad >= patience: break
    return history
