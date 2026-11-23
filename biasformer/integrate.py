"""Run `python -m biasformer.integrate --help` for the integrated workflow."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from biasformer import person2 as p2
from biasformer.joint_data import (SPLITS, read_jsonl, write_jsonl, choice_examples,
    bias_examples, corrected_options, validate_examples)
from biasformer.joint_model import JointConfig, build_model, import_person2, load_model
from biasformer.joint_training import train, evaluate, sha256, save_json
from biasformer.bias_schema import BIAS_NAMES


def load_parts(directory):
    directory = Path(directory)
    parts = {s: read_jsonl(directory / f"{s}.jsonl") for s in SPLITS}
    validate_examples(parts)
    manifest = json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
    for split in SPLITS:
        if sha256(directory / f"{split}.jsonl") != manifest["sha256"][split]:
            raise ValueError("Prepared data changed since manifest creation")
    for filename, digest in manifest.get("aux_sha256", {}).items():
        if sha256(directory / filename) != digest:
            raise ValueError("Prepared history or split manifest changed")
    return parts, manifest


def prepare(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Prepare output must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    parts, histories, source_hashes = {s: [] for s in SPLITS}, [], {}
    for split in SPLITS:
        path = Path(args.splits) / f"{split}.parquet"
        source_hashes[str(path.resolve())] = sha256(path)
        frame = pd.read_parquet(path, filters=[("experiment", "in", [p2.EXPS[k] for k in args.experiments])])
        for key in args.experiments:
            selected = frame[frame.experiment == p2.EXPS[key]].copy()
            if selected.empty:
                raise ValueError(f"Experiment missing from {split}: {key}")
            # Make carried-forward problems explicit before history truncation.
            selected = corrected_options(selected, key)
            for _, group in selected.groupby("participant", sort=False):
                _, carried = p2.split_instruction(key, group.instruction.iloc[0])
                for idx, row in group.iterrows():
                    if p2.strip_press(row.state): carried = p2.strip_press(row.state)
                    selected.at[idx, "state"] = carried
            parts[split].extend(choice_examples(selected, key, args.max_history, args.feedback_mask))
            for participant, group in selected.groupby("participant", sort=False):
                trials = []
                for r in group.to_dict("records"):
                    trials.append(dict(trial_index=int(r["trial_index"]), state=r["state"],
                        current_decision=r["current_decision"], outcome=r["outcome"], options=list(r["options"])))
                histories.append(dict(experiment=p2.EXPS[key], participant=str(participant),
                    instruction=group.instruction.iloc[0], trials=trials))
    if args.bias_labels:
        for path in (args.bias_labels, args.jansen, args.psych101):
            if path: source_hashes[str(Path(path).resolve())] = sha256(path)
        labels = pd.read_parquet(args.bias_labels)
        jansen = pd.read_parquet(args.jansen) if args.jansen else None
        raw = None
        if args.psych101:
            raw = {}
            needed = {(str(r.experiment), str(r.participant)) for r in labels.itertuples()}
            with Path(args.psych101).open(encoding="utf-8") as stream:
                for line in stream:
                    r = json.loads(line)
                    key = str(r["experiment"]), str(r["participant"])
                    if key in needed: raw[key] = r["text"]
        for example in bias_examples(labels, jansen, raw):
            split = example.pop("split")
            if split not in parts: raise ValueError("Invalid bias split")
            parts[split].append(example)
    assignments = validate_examples(parts)
    for split in SPLITS: write_jsonl(out / f"{split}.jsonl", parts[split])
    write_jsonl(out / "participant_histories.jsonl", histories)
    save_json(out / "split_manifest.json", [dict(experiment=k[0], participant=k[1], split=s) for k, s in assignments.items()])
    result = dict(status="prepared_real_inputs_require_source_audit", max_history=args.max_history,
        experiments=args.experiments, feedback_mask=args.feedback_mask, source_sha256=source_hashes,
        counts={s: len(parts[s]) for s in SPLITS},
        sha256={s: sha256(out / f"{s}.jsonl") for s in SPLITS})
    result["aux_sha256"] = {name: sha256(out / name) for name in ("participant_histories.jsonl", "split_manifest.json")}
    save_json(out / "dataset.json", result)
    print(json.dumps(result, indent=2))


def run_train(args):
    parts, manifest = load_parts(args.data)
    config = JointConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    if config.max_history != manifest["max_history"]:
        raise ValueError("Dataset history differs from model configuration")
    torch.manual_seed(args.seed)
    tokenizer, model = build_model(config)
    if args.person2_checkpoint:
        import_person2(model, tokenizer, args.person2_checkpoint)
        manifest = {**manifest, "person2_checkpoint_sha256": sha256(args.person2_checkpoint)}
    model.to(args.device)
    train(model, tokenizer, parts, args.out, args.epochs, args.batch_size, args.lr,
        args.patience, args.seed, args.freeze_encoder, manifest)
    tokenizer, model, _ = load_model(Path(args.out) / "best", args.device)
    # Test is first used only after validation has selected the best checkpoint.
    for split in ("val", "test"):
        report, records = evaluate(model, tokenizer, parts[split], args.batch_size, args.bootstrap,
            provenance=dict(checkpoint_sha256=sha256(Path(args.out) / "best/joint.pt"),
                            source_data_sha256=manifest["sha256"], split=split))
        report.update(split=split, data_manifest=manifest)
        save_json(Path(args.out) / f"{split}_metrics.json", report)
        write_jsonl(Path(args.out) / f"{split}_predictions.jsonl", records)


def run_evaluate(args):
    parts, manifest = load_parts(args.data)
    tokenizer, model, metadata = load_model(args.checkpoint, args.device)
    if metadata["provenance"].get("sha256") != manifest["sha256"]:
        raise ValueError("Evaluation dataset differs from the checkpoint's recorded dataset")
    report, records = evaluate(model, tokenizer, parts[args.split], args.batch_size, args.bootstrap,
        provenance=dict(checkpoint_sha256=sha256(Path(args.checkpoint) / "joint.pt"),
                        source_data_sha256=manifest["sha256"], split=args.split))
    destination = Path(args.out)
    if destination.exists(): raise ValueError("Evaluation output already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    report["split"] = args.split
    save_json(destination, report)
    write_jsonl(destination.with_suffix(".predictions.jsonl"), records)


def run_predict(args):
    from biasformer.joint_training import predict_rows
    rows = read_jsonl(args.inputs)
    # Targets may be omitted entirely for inference.
    for row in rows:
        for key, value in dict(choice=None, reward=None, bias=[None]*4, intensity=[None]*4).items():
            row.setdefault(key, value)
    validate_examples({"test": rows})
    tokenizer, model, _ = load_model(args.checkpoint, args.device)
    destination = Path(args.out)
    if destination.exists(): raise ValueError("Prediction output already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    predictions = predict_rows(model, tokenizer, rows, args.batch_size,
        provenance=dict(checkpoint_sha256=sha256(Path(args.checkpoint) / "joint.pt"),
                        source_inputs_sha256=sha256(args.inputs)))
    for row in predictions:
        row["trained_tasks"] = model.trained_tasks
        if "choice" not in model.trained_tasks: row["choice_probabilities"] = None
        if "reward" not in model.trained_tasks:
            row["reward_prediction"] = None
            row["prediction_error"] = None
        for i, bias in enumerate(BIAS_NAMES):
            if f"bias:{bias}" not in model.trained_tasks: row["bias_probabilities"][i] = None
            if f"intensity:{bias}" not in model.trained_tasks: row["intensity_prediction"][i] = None
    write_jsonl(destination, predictions)


def run_baselines(args):
    from biasformer.joint_evaluation import classical_baselines, chronological_baselines
    parts, manifest = load_parts(args.data)
    destination = Path(args.out)
    if destination.exists() and any(destination.iterdir()): raise ValueError("Baseline output must be new or empty")
    destination.mkdir(parents=True, exist_ok=True)
    if getattr(args,'mode','chronological') == 'chronological':
        from src.data import load_split_manifest
        report,predictions=chronological_baselines(parts,read_jsonl(Path(args.data)/'participant_histories.jsonl'),
            load_split_manifest(Path(args.data)/'split_manifest.json'),provenance=dict(source_data_sha256=manifest['sha256'],
                split_manifest_sha256=sha256(Path(args.data)/'split_manifest.json')))
    else: report, predictions = classical_baselines(parts)
    save_json(destination / "baselines.json", dict(data_manifest=manifest, per_experiment=report))
    combined = {}
    for key, records in predictions.items():
        _, split, name = key.rsplit(":", 2)
        combined.setdefault((split, name), []).extend(records)
    for (split, name), records in combined.items():
        write_jsonl(destination / f"{split}_{name}.predictions.jsonl", records)


def run_compare(args):
    from biasformer.joint_evaluation import compare_predictions
    destination = Path(args.out)
    if destination.exists(): raise ValueError("Comparison output already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = compare_predictions(read_jsonl(args.baseline), read_jsonl(args.candidate), args.bootstrap)
    save_json(destination, report)
    print(json.dumps(report, indent=2))


def run_feedback(args):
    from biasformer.joint_adapter import SharedPredictor
    from biasformer.feedback_evaluation import build_cohort, export_cohort, evaluate_cohort
    from src.data import load_split_manifest
    predictor = SharedPredictor.load(args.checkpoint, args.device,allow_untrained=getattr(args,'software_only',False))
    parts, data_manifest = load_parts(args.data)
    if predictor.metadata.get("provenance",{}).get("sha256") != data_manifest["sha256"]:
        raise ValueError("Feedback data differs from checkpoint's recorded dataset")
    config = predictor.model.joint_config
    manifest = load_split_manifest(Path(args.data) / "split_manifest.json")
    destination = Path(args.out)
    cohort_path=destination.with_suffix('.cohort.json')
    if (destination.exists() or destination.with_suffix(".records.jsonl").exists() or cohort_path.exists()
            or cohort_path.with_suffix('.person3_pairs.jsonl').exists()):
        raise ValueError("Feedback output already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    histories=read_jsonl(Path(args.data)/'participant_histories.jsonl')
    if getattr(args,'cohort',None): cohort=json.loads(Path(args.cohort).read_text(encoding='utf-8'))
    else:
        cohort=build_cohort(parts,histories,manifest,args.split,args.experiment,config.max_history,
            source_provenance=dict(source_data_sha256=data_manifest['sha256'],
                split_manifest_sha256=sha256(Path(args.data)/'split_manifest.json')),
            mode=getattr(args,'cohort_mode','selected_targets'))
    if cohort['split']!=args.split or cohort['experiment']!=args.experiment:
        raise ValueError('Requested split/experiment differs from declared cohort')
    source_hashes=cohort['source_provenance'].get('source_data_sha256',cohort['source_provenance'].get('sha256'))
    if source_hashes is not None and source_hashes!=data_manifest['sha256']:
        raise ValueError('Declared cohort source data fingerprint differs')
    result=evaluate_cohort(cohort,histories,manifest,predictor,batch_size=args.batch_size)
    export_cohort(cohort,cohort_path)
    write_jsonl(destination.with_suffix('.records.jsonl'),result.pop('records'))
    result['records_file']=destination.with_suffix('.records.jsonl').name
    result.update(split=args.split, max_history=config.max_history)
    save_json(destination, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("smoke", help="Offline tiny ModernBERT synthetic software validation")
    p.add_argument("--out", required=True)
    def smoke(args):
        from biasformer.joint_smoke import run_smoke
        run_smoke(args.out)
    p.set_defaults(run=smoke)
    p = commands.add_parser("prepare", help="Prepare Person 1 splits and optional Person 4 labels")
    p.add_argument("--splits", required=True); p.add_argument("--out", required=True)
    p.add_argument("--experiments", nargs="+", choices=list(p2.EXPS), default=["peterson"])
    p.add_argument("--max-history", type=int, default=5)
    p.add_argument("--feedback-mask", action="store_true")
    for name in ("bias-labels", "jansen", "psych101"): p.add_argument("--"+name)
    p.set_defaults(run=prepare)
    p = commands.add_parser("train", help="Train shared backbone and supervised heads")
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--config"); p.add_argument("--person2-checkpoint")
    p.add_argument("--epochs", type=int, default=3); p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--patience", type=int, default=1); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--freeze-encoder", action="store_true")
    p.set_defaults(run=run_train)
    p = commands.add_parser("evaluate", help="Evaluate the selected checkpoint on its recorded dataset")
    for name in ("data", "checkpoint", "out"): p.add_argument("--"+name, required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.set_defaults(run=run_evaluate)
    p = commands.add_parser("predict", help="Predict unlabeled canonical examples; untrained outputs are null")
    for name in ("inputs", "checkpoint", "out"): p.add_argument("--"+name, required=True)
    p.set_defaults(run=run_predict)
    p = commands.add_parser("baselines", help="Fit train-only references with task-aware Q/RW resets")
    for name in ("data", "out"): p.add_argument("--"+name, required=True)
    p.set_defaults(run=run_baselines)
    p.add_argument('--mode',choices=['chronological','legacy_sampled'],default='chronological')
    p = commands.add_parser("compare", help="Paired choice differences with participant-bootstrap intervals")
    for name in ("baseline", "candidate", "out"): p.add_argument("--"+name, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.set_defaults(run=run_compare)
    p = commands.add_parser("feedback", help="Run Person 3 masking evaluation through the actual shared model")
    for name in ("data", "checkpoint", "out"): p.add_argument("--"+name, required=True)
    p.add_argument("--experiment", default=p2.EXPS["peterson"])
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument('--cohort',help='Explicit fingerprinted feedback cohort JSON')
    p.add_argument('--cohort-mode',choices=['selected_targets','legacy_all_history'],default='selected_targets')
    p.add_argument('--software-only',action='store_true',help='Explicit untrained fixture inference; never research performance')
    p.set_defaults(run=run_feedback)
    for p in (commands.choices["train"], commands.choices["evaluate"], commands.choices["feedback"], commands.choices["predict"]):
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--batch-size", type=int, default=8)
        if p in (commands.choices["train"], commands.choices["evaluate"]):
            p.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
