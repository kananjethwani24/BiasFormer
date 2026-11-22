"""CLI: audit, export splits, prepare pairs/behavior, and software validation."""
import argparse
from collections import Counter
import json
from pathlib import Path
from src.data import iter_histories, load_split_manifest, export_split_manifest
from src.reward.adapters import get_adapter
from src.feedback.pairs import make_pair
from src.feedback.analysis import behavior_rows, behavior_summary


def save(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def audit(path, destination):
    sessions, trials, observed, missing, rejected = Counter(), Counter(), Counter(), Counter(), Counter()
    seen = set()
    for history in iter_histories(path):
        if history.key in seen:
            raise ValueError(f"Duplicate participant-experiment history: {history.key}")
        seen.add(history.key)
        e = history.experiment
        sessions[e] += 1; trials[e] += len(history.trials)
        try:
            adapter = get_adapter(e)
        except ValueError:
            continue
        for t in history.trials:
            try:
                obs = adapter.extract(t.outcome)
            except ValueError:
                rejected[e] += 1
                continue
            if obs is None:
                missing[e] += 1
            else:
                observed[e] += 1
    result = {"source": str(Path(path).resolve()), "sessions": dict(sessions), "trials": dict(trials),
              "supported_feedback_observations": dict(observed), "missing_feedback": dict(missing),
              "ambiguous_or_out_of_range_feedback": dict(rejected),
              "bahrami_present": "bahrami2020four/exp.csv" in sessions,
              "status": "REAL DATA STRUCTURAL AUDIT; no model inference"}
    save(destination, result)
    return result


def prepare(path, experiment, destination, manifest_path=None, max_pairs=None, max_history=64):
    """Stream compact pairs, no duplicated histories. Optional cap is explicit."""
    adapter = get_adapter(experiment)
    manifest = load_split_manifest(manifest_path) if manifest_path else None
    out = Path(destination); out.mkdir(parents=True, exist_ok=True)
    save(out / "summary.json", {"status": "INCOMPLETE: preparation has not finished", "experiment": experiment})
    counts, skipped, human = Counter(), Counter(), {s: [] for s in ("train", "val", "test", "unspecified")}
    rewards_by_split = {s: [] for s in human}
    n_sessions = 0
    with (out / "masking_pairs.jsonl").open("w", encoding="utf-8") as pair_file, (out / "behavior.jsonl").open("w", encoding="utf-8") as human_file:
        for history in iter_histories(path, experiment):
            n_sessions += 1
            if manifest is not None and history.key not in manifest:
                raise ValueError(f"History absent from split manifest: {history.key}")
            split = manifest[history.key] if manifest is not None else "unspecified"
            for t in history.trials:
                obs = adapter.extract(t.outcome)
                if obs is not None:
                    rewards_by_split[split].append(obs.value)
            for row in behavior_rows(history, adapter):
                row["split"] = split
                human[split].append(row)
                human_file.write(json.dumps(row) + "\n")
            for position in range(1, len(history.trials)):
                if max_pairs is not None and sum(counts.values()) >= max_pairs:
                    continue
                try:
                    pair = make_pair(history, position, adapter, max_history=max_history)
                except ValueError as exc:
                    skipped[str(exc)] += 1
                    continue
                pair_file.write(json.dumps({**pair.record(), "split": split, "max_history": max_history}) + "\n")
                counts[split] += 1
    if not n_sessions:
        raise ValueError(f"Experiment {experiment} absent from supplied histories; no results generated")
    train_summary = behavior_summary(human["train"])
    edges = train_summary.get("quantile_edges")
    descriptions = {}
    for split, rows in human.items():
        if rows:
            descriptions[split] = behavior_summary(rows, edges if manifest else None)
    baseline = {"status": "requires preserved split manifest and training rewards"}
    if rewards_by_split["train"]:
        import numpy as np
        mean = float(np.mean(rewards_by_split["train"]))
        baseline = {"status": "REAL training-mean reward baseline; not neural", "training_mean": mean, "splits": {}}
        for split, values in rewards_by_split.items():
            if values:
                error = np.asarray(values) - mean
                baseline["splits"][split] = {"n": len(values), "mse": float(np.mean(error**2)),
                    "rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.mean(abs(error)))}
    result = {"experiment": experiment, "sessions": n_sessions, "pairs": dict(counts),
              "status": "COMPLETE input diagnostic; not neural inference",
              "pair_cap": max_pairs, "pair_sampling": "first valid pairs in file order, not representative" if max_pairs else "all valid next-trial masking pairs",
              "max_history": max_history, "skipped_before_cap": dict(skipped),
              "feedback_kind": adapter.kind, "real_swaps": "NOT APPROVED FOR RESEARCH USE",
              "neural_results": "NOT RUN: trained Person 2 predictor not supplied",
              "human_behavior": descriptions, "reward_baseline": baseline,
              "mask_semantics": "Mask only experienced numeric feedback; unchosen feedback is preserved. Information-removal diagnostic, not a causal intervention."}
    save(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser("audit"); a.add_argument("--histories", required=True); a.add_argument("--out", required=True)
    s = commands.add_parser("export-splits"); s.add_argument("--data-dir", required=True); s.add_argument("--out", required=True)
    p = commands.add_parser("prepare"); p.add_argument("--histories", required=True); p.add_argument("--out", required=True)
    p.add_argument("--config", default="configs/person3.json"); p.add_argument("--experiment")
    p.add_argument("--manifest"); p.add_argument("--max-pairs", type=int)
    commands.add_parser("synthetic-check")
    args = parser.parse_args()
    if args.command == "audit":
        result = audit(args.histories, args.out)
    elif args.command == "export-splits":
        result = {"participant_assignments": export_split_manifest(args.data_dir, args.out)}
    elif args.command == "prepare":
        config = json.loads(Path(args.config).read_text())
        if args.max_pairs is not None and args.max_pairs < 1:
            parser.error("--max-pairs must be positive")
        result = prepare(args.histories, args.experiment or config["experiment"], args.out,
                         args.manifest, args.max_pairs, config["max_history"])
    else:
        from synthetic_check import run
        result = run()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
