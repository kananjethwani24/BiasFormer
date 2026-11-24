"""M6-A read-only CPU readiness audit. This module cannot dispatch training."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

from biasformer.integrate import load_parts
from biasformer.joint_data import SPLITS, audit_variant_lengths, read_jsonl, validate_examples
from biasformer.joint_model import JointConfig
from biasformer.joint_training import canonical_fingerprints, row_tasks, sha256
from biasformer.cached_training import enabled_sampling_weights
from biasformer.person2 import SPECIAL
from biasformer.person3_bridge import RewardNormalizer, get_adapter

ROOT = Path(__file__).resolve().parents[1]
RECIPE = dict(trainer="cached_cpu", freeze_encoder=True, device="cpu", precision="float32",
    optimizer="AdamW", learning_rate=5e-4, weight_decay=1e-3,
    encoding_microbatch=4, head_microbatch=32, gradient_accumulation=1,
    effective_head_batch=32, epochs=30, patience=5, schedule="none",
    gradient_clip_norm=1.0, validation_frequency="every_epoch",
    selection="weighted_validation_score", improvement_threshold=1e-5,
    sampling="enabled_group_balanced_with_replacement", resume="reject")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def local_path(value, root=ROOT):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Use repository-relative paths without parent traversal")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Path escapes repository")
    return resolved


def load_plan(path, root=ROOT):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    matrix = json.loads((root / "configs/person5/experiment_matrix.json").read_text())
    if plan["training_authorized"] is not False or plan["approval_status"] != "pending_final_approval":
        raise ValueError("M6-A requires an unapproved, training-disabled proposal")
    if plan["recipe"] != RECIPE or plan["seeds"] != [42, 43, 44] or plan["head_seed"] != 137:
        raise ValueError("Unsupported recipe or matched seed policy")
    expected = {(v, p) for v in ("A", "B") for p in matrix["profiles"]}
    if len(plan["runs"]) != 8 or {(r["variant"], r["profile"]) for r in plan["runs"]} != expected:
        raise ValueError("Exactly eight independent A/B objective configurations required")
    base = local_path(plan["base_directory"], root)
    data = local_path(plan["data_directory"], root)
    outputs = set()
    for run in plan["runs"]:
        cfg_path = local_path(run["config"], root)
        cfg = JointConfig(**json.loads(cfg_path.read_text()))
        profile = matrix["profiles"][run["profile"]]
        if (cfg.cognitive != (run["variant"] == "B") or cfg.feedback_weight != 0
                or cfg.max_history != 2 or cfg.max_length != 1024 or cfg.dropout != .1
                or cfg.model_name != plan["base_directory"]
                or any(getattr(cfg, k) != v for k, v in profile.items())):
            raise ValueError("Run identity, context or objective differs from proposal")
        for seed in plan["seeds"]:
            destination = local_path(run["output_template"].format(seed=seed), root)
            allowed = (root / "output/pilots/m6_proposed").resolve()
            if not destination.is_relative_to(allowed) or destination == allowed:
                raise ValueError("Run outputs must be isolated under output/pilots/m6_proposed")
            if destination in outputs or destination.exists():
                raise ValueError("Duplicate or existing run output; resume is unsupported")
            if any(destination == p or destination in p.parents or p in destination.parents
                   for p in (base, data, (root / "output/final/demo").resolve())):
                raise ValueError("Output overlaps protected input/demo")
            outputs.add(destination)
    return plan


def audit_rows(parts, histories, assignments, max_history):
    """Join existing canonical targets to complete source histories, never resplit."""
    actual = validate_examples(parts)
    declared = {}
    for item in assignments:
        key = (item["experiment"], str(item["participant"]))
        if key in declared or item["split"] not in SPLITS:
            raise ValueError("Duplicate or invalid declared participant assignment")
        declared[key] = item["split"]
    if any(declared.get(key) != split for key, split in actual.items()):
        raise ValueError("Canonical rows disagree with immutable participant assignments")
    sources = {}
    for history in histories:
        key = (history["experiment"], str(history["participant"]))
        if key in sources or key not in declared:
            raise ValueError("Duplicate or unassigned participant history")
        trials = history["trials"]
        ids = [r["trial_index"] for r in trials]
        if ids != sorted(set(ids)):
            raise ValueError("Source history must be chronological and unique")
        sources[key] = {r["trial_index"]: r for r in trials}
    retained = {}
    for rows in parts.values():
        for row in rows:
            expected = [row["experiment"], str(row["participant"]),
                        row["trial_index"] if row["kind"] == "choice" else "assessment"]
            if json.loads(row["sample_id"]) != expected:
                raise ValueError("Sample ID and target identity disagree")
            if row["kind"] != "choice":
                continue
            key = (row["experiment"], str(row["participant"]))
            trials = sources.get(key, {})
            source = trials.get(row["trial_index"])
            if source is None:
                raise ValueError("Choice target missing from complete source history")
            options = row["inputs"]["options"]
            if options != sorted(options) or options != source["options"]:
                raise ValueError("Legal action ordering differs from source")
            if options[row["choice"]] != source["current_decision"]:
                raise ValueError("Choice target misaligned with source decision")
            reward = get_adapter(row["experiment"]).extract(source["outcome"])
            if reward is None and str(source["outcome"] or "").strip():
                raise ValueError("Unsupported nonempty reward format")
            observed = reward.value if reward else None
            if observed != row["reward"]:
                raise ValueError("Reward target/mask differs from source decision")
            prior = [t for t in trials if t < row["trial_index"]][-max_history:]
            hist = row["inputs"]["hist"]
            if len(hist) != len(prior):
                raise ValueError("Retained history length differs from declared cutoff")
            for tid, item in zip(prior, hist):
                previous = trials[tid]
                if (item[1] != previous["current_decision"] or item[3] != previous["outcome"]
                        or item[0] != previous["options"].index(previous["current_decision"])):
                    raise ValueError("Retained history is not aligned to preceding source trials")
            retained[row["sample_id"]] = prior
    return retained


def coverage(parts):
    result = {}
    for split, rows in parts.items():
        biases = {}
        for i, name in enumerate(("anchoring", "framing", "confirmation", "overconfidence")):
            labels = [r["bias"][i] for r in rows if r["bias"][i] is not None]
            levels = [r["intensity"][i] for r in rows if r["intensity"][i] is not None]
            biases[name] = dict(n=len(labels), negative=labels.count(0), positive=labels.count(1),
                intensity_n=len(levels), intensity_levels=sorted(set(levels)))
        result[split] = dict(rows=len(rows),
            participants=len({(r["experiment"], r["participant"]) for r in rows}),
            choice=sum(r["choice"] is not None for r in rows),
            choice_participants=len({(r["experiment"], r["participant"]) for r in rows if r["choice"] is not None}),
            reward=sum(r["reward"] is not None for r in rows), biases=biases)
    return result


def audit(plan, root=ROOT, tokenizers=None):
    """No model construction, optimization, checkpoint writes or dataset preparation."""
    data = local_path(plan["data_directory"], root)
    base = local_path(plan["base_directory"], root)
    matrix = json.loads((root / "configs/person5/experiment_matrix.json").read_text())
    frozen = matrix["m1_cohort"]
    if sha256(data / "dataset.json") != frozen["dataset_manifest_sha256"]:
        raise ValueError("Accepted dataset manifest changed")
    parts, manifest = load_parts(data)
    if manifest["sha256"] != frozen["sha256"] or manifest["max_history"] != 2:
        raise ValueError("Population/history differs from accepted contract")
    asset_hashes = {}
    for relative, expected in plan["asset_sha256"].items():
        path = local_path(relative, root)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing or changed required asset: {relative}")
        asset_hashes[relative] = expected
    retained = audit_rows(parts, read_jsonl(data / "participant_histories.jsonl"),
        json.loads((data / "split_manifest.json").read_text()), 2)
    if tokenizers is None:
        from transformers import AutoTokenizer
        a = AutoTokenizer.from_pretrained(base, local_files_only=True)
        a.padding_side = "right"
        b = copy.deepcopy(a)
        if b.add_special_tokens({"additional_special_tokens": SPECIAL}) != 6:
            raise ValueError("Base tokenizer unexpectedly contains cognitive roles")
        tokenizers = {"A": a, "B": b}
    lengths = audit_variant_lengths([r for s in SPLITS for r in parts[s]], tokenizers, 1024)
    if lengths["rejected_ids"]:
        raise ValueError("Overlength common cohort: explicit preparation/exclusion approval required")
    cov = coverage(parts)
    import torch
    values = [r["reward"] for r in parts["train"] if r["reward"] is not None]
    normalizer = RewardNormalizer.fit(torch.tensor(values), torch.ones(len(values), dtype=torch.bool))
    runs = []
    for run in plan["runs"]:
        cfg = JointConfig(**json.loads(local_path(run["config"], root).read_text()))
        model_contract = SimpleNamespace(joint_config=cfg)
        weights, groups = enabled_sampling_weights(model_contract, parts["train"])
        eligible = int((weights > 0).sum())
        requirements = {task for row in parts["train"] for task in row_tasks(model_contract, row)}
        if not requirements or "choice" not in requirements:
            raise ValueError("Choice supervision required for every proposed profile")
        if cfg.reward_weight and "reward" not in requirements:
            raise ValueError("Enabled reward profile lacks training targets")
        for name in ("confirmation", "overconfidence"):
            if cfg.bias_weight and f"bias:{name}" not in requirements:
                raise ValueError("Enabled supported bias lacks training targets")
            if cfg.intensity_weight and f"intensity:{name}" not in requirements:
                raise ValueError("Enabled intensity lacks training targets")
        gates = []
        if min(cov[s]["choice"] for s in ("train", "val")) < 30:
            gates.append("Insufficient choice targets")
        if cfg.reward_weight and min(cov[s]["reward"] for s in ("train", "val")) < 30:
            gates.append("Insufficient reward targets")
        if cfg.bias_weight:
            for name in ("confirmation", "overconfidence"):
                for s in ("train", "val"):
                    b = cov[s]["biases"][name]
                    if min(b["negative"], b["positive"]) < 5:
                        gates.append(f"{s} {name}: fewer than five labels per class")
                    if b["intensity_n"] < 10 or len(b["intensity_levels"]) < 2:
                        gates.append(f"{s} {name}: insufficient intensity coverage")
        runs.append(dict(**run, joint_config=vars(cfg), eligible_train_records=eligible,
            group_counts={g: groups.count(g) for g in sorted(set(groups)-{None})},
            required_supervised_tasks=sorted(requirements), trained_tasks=[],
            maximum_updates=math.ceil(eligible/32)*plan["recipe"]["epochs"],
            maximum_draws=eligible*plan["recipe"]["epochs"],
            supervision_gates=gates, configuration_sha256=sha256(local_path(run["config"], root))))
    return dict(status="CPU preflight only; no training performed", training_ready=False,
        training_authorized=False, approval_status=plan["approval_status"], recipe=plan["recipe"],
        source_data=manifest, asset_sha256=asset_hashes, canonical_sha256=canonical_fingerprints(parts),
        ordered_ids={s:[r["sample_id"] for r in parts[s]] for s in SPLITS},
        input_target_sha256={r["sample_id"]:fingerprint(r) for rows in parts.values() for r in rows},
        retained_history_ids=retained, coverage=cov, length_audit=lengths, runs=runs,
        reward_normalization_preview=dict(mean=normalizer.mean, scale=normalizer.scale,
            fit_split="train", n=len(values), persisted_in_checkpoint=False),
        tokenizer_identity={v:dict(vocab_sha256=fingerprint(t.get_vocab()), size=len(t),
            role_token_ids={s:t.convert_tokens_to_ids(s) for s in SPECIAL} if v=="B" else {},
            pooling="current_decision" if v=="B" else "final_sep") for v,t in tokenizers.items()},
        blockers=["User approval and M6-B execution authorization pending",
            "No optimizer/RNG resume is implemented: new empty run only",
            "Existing test and all frozen cohorts are exposed development evidence",
            "Bias discrimination gates fail for confirmation on this cohort",
            "No measured research throughput or memory benchmark",
            "Original trained A/B and original split archives remain missing"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/person5/m6a/pilot_plan.json")
    p.add_argument("--mode", choices=("dry-run", "train"), default="dry-run")
    p.add_argument("--out", required=True, help="New output/integration/m6a_* directory only")
    args = p.parse_args(argv)
    if args.mode != "dry-run":
        p.error("M6-A training is disabled; separate M6-B authorization and reviewed dispatch are required")
    destination = local_path(args.out)
    if (destination.parent != (ROOT / "output/integration").resolve()
            or not destination.name.startswith("m6a_") or destination.exists()):
        p.error("Preflight requires a new output/integration/m6a_* directory; overwrite/resume forbidden")
    plan = load_plan(args.config)
    result = audit(plan)
    import subprocess
    result["provenance"] = dict(git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        working_diff_sha256=hashlib.sha256(subprocess.check_output(["git","diff","HEAD"],cwd=ROOT)).hexdigest(),
        untracked_files=subprocess.check_output(["git","ls-files","--others","--exclude-standard"],cwd=ROOT,text=True).splitlines(),
        plan_sha256=sha256(args.config),
        implementation_sha256={str(x.relative_to(ROOT)):sha256(x) for x in (Path(__file__),
            ROOT/"biasformer/cached_training.py",ROOT/"biasformer/joint_training.py")})
    # Persist the exact proposal, not an inferred combination of trainer defaults.
    result["exact_plan"] = plan
    destination.mkdir(exist_ok=False)
    (destination / "preflight.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    (destination / "plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    print(json.dumps(dict(status=result["status"], runs=len(result["runs"]),
        coverage=result["coverage"], training_ready=False, out=args.out),indent=2))


if __name__ == "__main__":
    main()
