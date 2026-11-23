"""Fingerprint declared cohorts around the existing Person 3 evaluation APIs.

No training, arrays cache, label generation or replacement feedback metric.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
from biasformer.joint_adapter import context_example
from biasformer.joint_data import validate_examples
from biasformer.joint_model import variant_identity
from biasformer.person3_bridge import get_adapter
from src.data import history_from_dict
from src.feedback.pairs import make_pair
from src.feedback.inference import evaluate_pairs
from src.feedback.feedback_metrics import probabilities
from src.feedback.analysis import prediction_error_sensitivity


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def history_objects(histories):
    result = [history_from_dict(h) if isinstance(h, dict) else h for h in histories]
    if len({h.key for h in result}) != len(result):
        raise ValueError("Duplicate source participant history")
    return result


def pair_entry(pair, split, max_history):
    original, modified = context_example(pair.original)["inputs"], context_example(pair.modified)["inputs"]
    return dict(**pair.record(), split=split, max_history=max_history,
        sample_id=json.dumps([pair.original.experiment, pair.original.participant, pair.original.prediction_trial]),
        original_input_id=pair.pair_id + ":original", modified_input_id=pair.pair_id + ":modified",
        original_inputs=original, modified_inputs=modified,
        original_input_sha256=fingerprint(original), modified_input_sha256=fingerprint(modified),
        original_context=asdict(pair.original), modified_context=asdict(pair.modified),
        history_trial_ids=[t.index for t in pair.original.history],
        feedback_history_position=[t.index for t in pair.original.history].index(pair.source_trial_id),
        action_labels=list(pair.original.options), valid=True, exclusion_reason=None)


def build_cohort(parts, histories, assignments, split, experiment, max_history,
                 source_provenance=None, mode="selected_targets"):
    validate_examples(parts)
    if split not in parts or mode not in {"selected_targets", "legacy_all_history"}:
        raise ValueError("Unknown evaluation split or cohort mode")
    objects = history_objects(histories)
    adapter = get_adapter(experiment)
    selected = {r["sample_id"]: r for r in parts[split] if r["kind"] == "choice" and r["experiment"] == experiment}
    entries, exclusions, visited = [], [], set()
    for h in objects:
        if h.experiment != experiment or assignments.get(h.key) != split: continue
        for position, trial in enumerate(h.trials):
            sample_id = json.dumps([experiment, h.participant, trial.index])
            if mode == "selected_targets" and sample_id not in selected: continue
            visited.add(sample_id)
            reason = ("no_previous_trial" if position == 0 else
                "nonadjacent_source_target" if trial.index != h.trials[position-1].index+1 else
                "missing_supported_previous_reward" if adapter.extract(h.trials[position-1].outcome) is None else None)
            if reason:
                exclusions.append(dict(sample_id=sample_id, reason=reason)); continue
            pair = make_pair(h, position, adapter, max_history=max_history)
            entry = pair_entry(pair, split, max_history)
            if mode == "selected_targets":
                row = selected[sample_id]
                if fingerprint(row["inputs"]) != entry["original_input_sha256"]:
                    raise ValueError("Selected target input differs from legal source history")
                if "modified_inputs" in row and fingerprint(row["modified_inputs"]) != entry["modified_input_sha256"]:
                    raise ValueError("Selected intervention differs from source masking")
            entries.append(entry)
    if mode == "selected_targets" and set(selected) != visited:
        raise ValueError("Selected target absent from preserved split/source histories")
    body = dict(schema_version=1, mode=mode, split=split, experiment=experiment,
        max_history=max_history, intervention="mask_latest_experienced_reward_numeric_span",
        source_provenance=source_provenance or {}, source_histories_sha256=fingerprint([asdict(h) for h in objects]),
        split_assignments_sha256=fingerprint(sorted([e,p,s] for (e,p),s in assignments.items())),
        declared_target_ids=sorted(visited), pairs=entries, exclusions=exclusions)
    body["cohort_sha256"] = fingerprint(body)
    return body


def validate_cohort(cohort, histories, assignments):
    body = {k:v for k,v in cohort.items() if k != "cohort_sha256"}
    if cohort.get("cohort_sha256") != fingerprint(body): raise ValueError("Cohort fingerprint mismatch")
    declared=cohort["declared_target_ids"]
    covered=[r["sample_id"] for r in cohort["pairs"]]+[r["sample_id"] for r in cohort["exclusions"]]
    if len(set(declared)) != len(declared) or sorted(covered) != sorted(declared):
        raise ValueError("Missing/duplicate declared cohort targets")
    objects = history_objects(histories)
    if cohort["source_histories_sha256"] != fingerprint([asdict(h) for h in objects]):
        raise ValueError("Cohort source histories changed")
    if cohort["split_assignments_sha256"] != fingerprint(sorted([e,p,s] for (e,p),s in assignments.items())):
        raise ValueError("Cohort split assignments changed")
    lookup = {h.key:h for h in objects}; seen=set(); samples=set(); pairs=[]
    for row in cohort["pairs"]:
        if not {'pair_id','sample_id','experiment','participant','prediction_trial_id'}.issubset(row):
            raise ValueError('Incomplete cohort pair identity')
        if row["pair_id"] in seen or row["sample_id"] in samples: raise ValueError("Duplicate cohort pair/sample ID")
        seen.add(row["pair_id"]); samples.add(row["sample_id"])
        key=row["experiment"],row["participant"]
        if (row['experiment']!=cohort['experiment'] or row.get('split')!=cohort['split']
                or assignments.get(key) != cohort["split"]): raise ValueError("Pair crosses declared evaluation split/experiment")
        if key not in lookup:raise ValueError('Pair participant absent from source')
        h=lookup[key]; positions={t.index:i for i,t in enumerate(h.trials)}
        if row['prediction_trial_id'] not in positions:raise ValueError('Pair target absent from source')
        pair=make_pair(h,positions[row["prediction_trial_id"]],get_adapter(h.experiment),max_history=cohort["max_history"])
        if fingerprint(pair_entry(pair,cohort["split"],cohort["max_history"])) != fingerprint(row):
            raise ValueError("Cohort pair/input/action metadata differs from source")
        pairs.append(pair)
    for excluded in cohort['exclusions']:
        experiment,participant,trial_id=json.loads(excluded['sample_id'])
        h=lookup.get((experiment,participant))
        if h is None or assignments.get(h.key)!=cohort['split']:raise ValueError('Excluded target absent from split/source')
        positions={t.index:i for i,t in enumerate(h.trials)}
        if trial_id not in positions:raise ValueError('Excluded target absent from source')
        pos=positions[trial_id]
        reason=('no_previous_trial' if pos==0 else 'nonadjacent_source_target' if trial_id!=h.trials[pos-1].index+1
            else 'missing_supported_previous_reward' if get_adapter(experiment).extract(h.trials[pos-1].outcome) is None else None)
        if reason is None or excluded['reason']!=reason:raise ValueError('Invalid cohort exclusion reason')
    if not pairs: raise ValueError("Nonempty valid declared feedback cohort required")
    return pairs


def export_cohort(cohort, destination):
    """Also write records accepted by Person 3's existing saved-pairs CLI."""
    destination=Path(destination); records=destination.with_suffix(".person3_pairs.jsonl")
    if destination.exists() or records.exists(): raise ValueError("Cohort outputs already exist")
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(cohort,indent=2,allow_nan=False),encoding="utf-8")
    records.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in cohort["pairs"]),encoding="utf-8")


def evaluate_cohort(cohort, histories, assignments, predictor, batch_size=4, error_rows=()):
    pairs=validate_cohort(cohort,histories,assignments)
    if predictor.model.joint_config.feedback_weight != 0: raise ValueError("M5 evaluates feedback with training weight zero")
    if predictor.model.joint_config.max_history != cohort["max_history"]:
        raise ValueError("Cohort context exceeds/differs from saved model history")
    source_hashes=cohort['source_provenance'].get('source_data_sha256',cohort['source_provenance'].get('sha256'))
    checkpoint_hashes=getattr(predictor,'metadata',{}).get('provenance',{}).get('sha256')
    if source_hashes is not None and checkpoint_hashes is not None and source_hashes!=checkpoint_hashes:
        raise ValueError('Feedback cohort source differs from checkpoint data provenance')
    if not predictor.encoder_id or predictor.encoder_id == "unsaved": raise ValueError("Explicit model/checkpoint identity required")
    identity=variant_identity(predictor.model,predictor.tokenizer); cache={}
    class RecordingPredictor:
        def predict(self,contexts,pair_ids,action_labels):
            result=predictor.predict(contexts,pair_ids,action_labels)
            probs=probabilities(result.values,result.logits).tolist()
            for context,pair_id,p in zip(contexts,pair_ids,probs): cache[(pair_id,context.render())]=p
            return result
    result=evaluate_pairs(pairs,RecordingPredictor(),get_adapter(cohort["experiment"]),predictor.encoder_id,
        synthetic="choice" not in predictor.model.trained_tasks,batch_size=batch_size,base=2)
    entries={r["pair_id"]:r for r in cohort["pairs"]}; lookup={p.pair_id:p for p in pairs}; changes=[]
    for row in result["records"]:
        pair=lookup[row["pair_id"]]; entry=entries[row["pair_id"]]
        p=cache[(pair.pair_id,pair.original.render())]; q=cache[(pair.pair_id,pair.modified.render())]
        def ids(context):
            from biasformer.joint_data import render_example
            return predictor.tokenizer(render_example(context_example(context),identity["cognitive"]),truncation=False)["input_ids"]
        original_ids,modified_ids=ids(pair.original),ids(pair.modified)
        if original_ids == modified_ids: raise ValueError("Feedback intervention invisible to tokenizer")
        row.update(entry, model_variant=identity["variant"], model_identity=identity,
            checkpoint_id=predictor.encoder_id, cohort_sha256=cohort["cohort_sha256"],
            source_provenance=cohort["source_provenance"], original_probabilities=p,modified_probabilities=q,
            original_token_ids=original_ids,modified_token_ids=modified_ids,
            original_tokens_sha256=fingerprint(original_ids),modified_tokens_sha256=fingerprint(modified_ids),
            choice_capability="trained" if "choice" in predictor.model.trained_tasks else "untrained_software_fixture",
            change=max(abs(a-b) for a,b in zip(p,q)))
        changes.append(row)
    result.update(cohort_sha256=cohort["cohort_sha256"],cohort_mode=cohort["mode"],split=cohort["split"],
        model_identity=identity, source_provenance=cohort["source_provenance"],exclusions=cohort["exclusions"],
        prediction_error_sensitivity=prediction_error_sensitivity(error_rows,changes),
        directional_sensitivity=dict(status="not_assessable",reason="Reward masking has no justified expected probability direction."),
        interpretation="Base-2 JS in [0,1]. Modified minus original probabilities. Changed predictions are not improvement, causality or human-like adaptation.")
    return result
