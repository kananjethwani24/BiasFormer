"""Task-aware classical references and paired participant-bootstrap comparisons."""
import hashlib
import json
from collections import defaultdict
import numpy as np
from biasformer import person2 as p2
from biasformer.joint_training import metric_summary
from biasformer.person3_bridge import get_adapter
from src.reward.baselines import q_learning, fit_q_learning


def descriptions(row):
    key = {v: k for k,v in p2.EXPS.items()}[row["experiment"]]
    return p2.parse_options(key, row["inputs"]["state"])


def sessions(rows):
    """Reset values at a new option set or a trial gap; key letters are not identities."""
    people = defaultdict(list)
    for row in rows:
        if row["kind"] == "choice": people[(row["experiment"], row["participant"])].append(row)
    result = []
    for group in people.values():
        group.sort(key=lambda r: r["trial_index"])
        segment, last_id, signature = [], None, None
        for row in group:
            desc = descriptions(row)
            current = tuple(sorted(desc.values()))
            if len(current) != 2 or len(set(current)) != 2:
                raise ValueError("Baseline needs two distinct described options")
            if segment and (current != signature or row["trial_index"] != last_id + 1):
                result.append(segment); segment = []
            segment.append(row)
            signature, last_id = current, row["trial_index"]
        if segment: result.append(segment)
    return result


def semantic_action(row):
    desc = descriptions(row)
    chosen_key = row["inputs"]["options"][row["choice"]]
    return sorted(desc.values()).index(desc[chosen_key])


def previous_position(row, by_key=False):
    history = row["inputs"]["hist"]
    if not history: return None
    _, key, description, _ = history[-1]
    if by_key:
        return row["inputs"]["options"].index(key) if key in row["inputs"]["options"] else None
    desc = descriptions(row)
    positions = [i for i,k in enumerate(row["inputs"]["options"]) if desc.get(k) == description]
    return positions[0] if len(positions) == 1 else None


def classical_baselines(parts, replay_parts=None, provenance=None):
    """Train-only fitting, then score exactly the available held-out choice rows."""
    reports, predictions = {}, {}
    experiments = sorted({r["experiment"] for r in parts["train"] if r["kind"] == "choice"})
    for experiment in experiments:
        groups = {s: [r for r in rows if r["experiment"] == experiment and r["choice"] is not None]
                  for s, rows in parts.items()}
        replay = groups if replay_parts is None else {s: [r for r in rs if r["experiment"] == experiment and r["choice"] is not None] for s,rs in replay_parts.items()}
        for split,rows in groups.items():
            targets={r['sample_id']:r for r in replay[split]}
            if len(targets)!=len(replay[split]) or any(r['sample_id'] not in targets for r in rows):
                raise ValueError('Chronological replay must cover unique scored targets')
            for row in rows:
                source=targets[row['sample_id']]
                if any(row[k]!=source[k] for k in ('experiment','participant','trial_index','choice','reward')):
                    raise ValueError('Replay target labels/identities differ')
        reward = np.array([r["reward"] for r in replay["train"] if r["reward"] is not None])
        mean = float(reward.mean()) if len(reward) else 0.0
        scale = max(float(reward.std()), 1e-8) if len(reward) else 1.0
        fit = None
        if len(reward):
            training = [([semantic_action(r) for r in segment],
                         [None if r["reward"] is None else (r["reward"]-mean)/scale for r in segment])
                        for segment in sessions(replay["train"])]
            fit = fit_q_learning(training, 2)
        repeat = {}
        for name, by_key in (("repeat_option", False), ("repeat_key", True)):
            valid = [(r, previous_position(r, by_key)) for r in replay["train"]]
            valid = [(r,p) for r,p in valid if p is not None]
            repeat[name] = (sum(r["choice"] == p for r,p in valid)+1)/(len(valid)+2)
        exp_report = dict(training_reward_mean=mean if len(reward) else None,
            training_reward_scale=scale if len(reward) else None, q_fit=fit,
            repeat_probabilities=repeat,
            q_status='train_fitted' if fit is not None else 'not_assessable_no_supported_training_rewards',
            reward_coverage={s:dict(valid=sum(r['reward'] is not None for r in rs),
                missing_or_unparsed=sum(r['reward'] is None for r in rs)) for s,rs in replay.items()},
            evaluation_mode='legacy_sampled' if replay_parts is None else 'chronological_replay_scored_targets',
            replay_counts={s:len(rs) for s,rs in replay.items()},
            q_semantics=("Q-learning/RW is one shared immediate-reward chosen-action update; reset on option-description set change or "
                + ("sampled trial gap (legacy mode)." if replay_parts is None else "actual source trial gap; unsampled intervening trials replayed.")),
            reward_reference="Training mean reward; Q chosen-action value is not compared to a scalar pre-decision reward head.",
            splits={})
        for split in ("val", "test"):
            rows = groups[split]
            model_probs = {name: {r["sample_id"]: [0.5,0.5] for r in rows}
                           for name in ("uniform", "repeat_option", "repeat_key")}
            for name, by_key in (("repeat_option", False), ("repeat_key", True)):
                for row in rows:
                    prev = previous_position(row, by_key)
                    if prev is not None:
                        p = repeat[name]
                        values = [1-p, 1-p]; values[prev] = p
                        model_probs[name][row["sample_id"]] = values
            if fit is not None:
                model_probs["q_learning_rw"] = {}
                for segment in sessions(replay[split]):
                    actions = [semantic_action(r) for r in segment]
                    rewards = [None if r["reward"] is None else (r["reward"]-mean)/scale for r in segment]
                    result = q_learning(actions, rewards, 2, fit["alpha"], fit["beta"])
                    for row, prob in zip(segment, result["choice_probs"]):
                        desc = descriptions(row); meanings = sorted(desc.values())
                        model_probs["q_learning_rw"][row["sample_id"]] = [
                            float(prob[meanings.index(desc[k])]) for k in row["inputs"]["options"]]
            # Explicit reward-sign WSLS, uniform when prior feedback/meaning unavailable.
            if replay_parts is not None:
                model_probs['win_stay_lose_shift']={}
                for row in rows:
                    prev=previous_position(row);values=[.5,.5]
                    try: observation=get_adapter(experiment).extract(row['inputs']['hist'][-1][3]) if row['inputs']['hist'] else None
                    except ValueError: observation=None
                    if prev is not None and observation is not None and observation.value != 0:
                        chosen=prev if observation.value>0 else 1-prev
                        values=[0.,0.];values[chosen]=1.
                    model_probs['win_stay_lose_shift'][row['sample_id']]=values
            exp_report["splits"][split] = {}
            for name, mapping in model_probs.items():
                records = []
                for row in rows:
                    records.append({k: row[k] for k in ("sample_id","experiment","participant","trial_index","kind","choice")} |
                        dict(choice_probabilities=mapping[row["sample_id"]], reward=None,
                             input_sha256=hashlib.sha256(json.dumps(row["inputs"], sort_keys=True).encode()).hexdigest(),
                             provenance=provenance or {},baseline_mode=exp_report['evaluation_mode'],
                             bias=[None]*4, intensity=[None]*4, bias_probabilities=[0.5]*4, intensity_prediction=[0]*4))
                exp_report["splits"][split][name] = metric_summary(records)["choice"] if records else {"n":0}
                predictions[f"{experiment}:{split}:{name}"] = records
            valid_reward = [r["reward"] for r in rows if r["reward"] is not None]
            if valid_reward and len(reward):
                error = np.array(valid_reward)-mean
                exp_report["splits"][split]["mean_reward"] = dict(n=len(error), mse=float((error**2).mean()), mae=float(abs(error).mean()))
        reports[experiment] = exp_report
    return reports, predictions


def chronological_baselines(parts, histories, assignments, provenance=None):
    """Reuse baseline equations, replay complete legal histories, score locked IDs."""
    from biasformer.feedback_evaluation import history_objects, fingerprint
    from biasformer.joint_data import choice_examples, validate_examples
    from dataclasses import asdict
    import pandas as pd
    validate_examples(parts)
    replay={s:[] for s in parts}
    experiments={r['experiment'] for rs in parts.values() for r in rs if r['kind']=='choice'}
    reverse={v:k for k,v in p2.EXPS.items()}
    objects=history_objects(histories)
    for h in objects:
        if h.experiment not in experiments: continue
        if h.experiment not in reverse: raise ValueError('No audited chronological task renderer')
        split=assignments.get(h.key)
        if split not in replay: continue
        frame=pd.DataFrame([dict(experiment=h.experiment,participant=h.participant,instruction=h.instruction,
            trial_index=t.index,state=t.state,options=list(t.options),current_decision=t.action,outcome=t.outcome) for t in h.trials])
        replay[split].extend(choice_examples(frame,reverse[h.experiment],max_history=5))
    provenance={**(provenance or {}),
        'replay_histories_sha256':fingerprint([asdict(h) for h in objects]),
        'replay_split_assignments_sha256':fingerprint(sorted([e,p,s] for (e,p),s in assignments.items())),
        'scored_target_ids_sha256':fingerprint({s:[r['sample_id'] for r in rs if r['kind']=='choice'] for s,rs in parts.items()})}
    return classical_baselines(parts,replay_parts=replay,provenance=provenance)


def behavioral_report(rows, predictions):
    if len({r['sample_id'] for r in predictions}) != len(predictions):
        raise ValueError('Duplicate behavioural prediction IDs')
    lookup = {r["sample_id"]: r for r in predictions}
    groups = defaultdict(list)
    for row in rows:
        if row["kind"] != "choice" or not row["inputs"]["hist"]: continue
        position = previous_position(row)
        if position is None: continue
        try: adapter = get_adapter(row["experiment"])
        except ValueError: continue
        reward = adapter.extract(row["inputs"]["hist"][-1][3])
        if reward is None or reward.value == 0: continue
        condition = "positive_reward_stay" if reward.value > 0 else "negative_reward_shift"
        p = lookup[row["sample_id"]]["choice_probabilities"][position]
        observed = int(row["choice"] == position)
        if reward.value < 0: observed, p = 1-observed, 1-p
        groups[(row["experiment"],condition)].append((row["participant"], observed, p))
    result = {}
    for (experiment, condition), values in groups.items():
        people = defaultdict(list)
        for participant, actual, predicted in values: people[participant].append((actual,predicted))
        result.setdefault(experiment,{})[condition] = dict(n=len(values), participants=len(people),
            observed=float(np.mean([v[1] for v in values])), predicted=float(np.mean([v[2] for v in values])),
            participant_macro_observed=float(np.mean([np.mean([v[0] for v in vs]) for vs in people.values()])),
            participant_macro_predicted=float(np.mean([np.mean([v[1] for v in vs]) for vs in people.values()])))
    return dict(conditions=result,
        definition="Reward >0 and <0; zeros excluded. Option identity uses descriptions, and unavailable prior options are excluded. These are operational reward-sign summaries.",
        reversal_adaptation={"status":"not_assessable", "reason":"No annotated reversal boundaries supplied."})


def behavioral_contract(rows, predictions, histories, error_rows=(), feedback_rows=()):
    """Authenticate target/history joins before reusing the reward-sign summaries."""
    from biasformer.feedback_evaluation import history_objects, fingerprint
    from biasformer.joint_adapter import context_example
    from src.data import context_at
    from src.feedback.analysis import prediction_error_sensitivity
    lookup={h.key:h for h in history_objects(histories)}
    if len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Duplicate behavioural target IDs')
    expected={r['sample_id'] for r in rows if r['kind']=='choice'}
    actual={r['sample_id'] for r in predictions if r['kind']=='choice'}
    if expected!=actual:raise ValueError('Behaviour predictions must cover exact target IDs')
    source_by_id={r['sample_id']:r for r in rows}
    from src.feedback.feedback_metrics import probabilities
    import torch
    for prediction in predictions:
        if prediction['kind']!='choice':continue
        source=source_by_id[prediction['sample_id']]
        if any(prediction[k]!=source[k] for k in ('experiment','participant','trial_index','choice')):
            raise ValueError('Behaviour prediction identity/label mismatch')
        probabilities(torch.tensor([prediction['choice_probabilities']],dtype=torch.float64))
        expected_hash=hashlib.sha256(json.dumps(source['inputs'],sort_keys=True).encode()).hexdigest()
        if prediction.get('input_sha256')!=expected_hash:raise ValueError('Behaviour prediction input mismatch')
    valid=[];excluded=[]
    for row in rows:
        if row['kind']!='choice':continue
        h=lookup[(row['experiment'],row['participant'])]; positions={t.index:i for i,t in enumerate(h.trials)}
        pos=positions[row['trial_index']]
        if pos==0 or h.trials[pos-1].index+1!=row['trial_index']:
            excluded.append(dict(sample_id=row['sample_id'],reason='no_adjacent_previous_trial'));continue
        context=context_at(h,pos,max(1,row['inputs']['h_used']))
        if fingerprint(context_example(context)['inputs']) != fingerprint(row['inputs']):
            raise ValueError('Behaviour target inputs differ from source history')
        valid.append(row)
    result=behavioral_report(valid,predictions)
    result.update(source_join='experiment/participant/source_trial -> exact adjacent target trial',
        exclusions=excluded,prediction_error_sensitivity=prediction_error_sensitivity(error_rows,feedback_rows))
    return result


def compare_predictions(baseline, candidate, bootstrap=1000, seed=42):
    if bootstrap < 0: raise ValueError("Bootstrap count cannot be negative")
    a = {r["sample_id"]: r for r in baseline if r["choice"] is not None}
    b = {r["sample_id"]: r for r in candidate if r["choice"] is not None}
    if not a or a.keys() != b.keys(): raise ValueError("Comparison needs identical nonempty choice sample IDs")
    if len(a) != sum(r["choice"] is not None for r in baseline) or len(b) != sum(r["choice"] is not None for r in candidate):
        raise ValueError("Duplicate prediction IDs")
    ids = sorted(a)
    for key in ids:
        for field in ("experiment","participant","choice","input_sha256"):
            if field not in a[key] or field not in b[key] or a[key][field] != b[key][field]:
                raise ValueError("Comparison labels, inputs or participant identities differ")
    def metrics(rows):
        p = np.array([rows[k]["choice_probabilities"] for k in ids])
        if p.shape != (len(ids),2) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1):
            raise ValueError("Invalid choice probabilities")
        y = np.array([a[k]["choice"] for k in ids])
        return dict(accuracy=(p.argmax(1)==y).astype(float), nll=-np.log(p[np.arange(len(y)),y].clip(1e-12)),
                    brier=((p-np.eye(2)[y])**2).sum(1))
    va, vb = metrics(a), metrics(b)
    keys = [(a[k]["experiment"], a[k]["participant"]) for k in ids]
    people = sorted(set(keys)); indexes = {k:i for i,k in enumerate(people)}
    group = np.array([indexes[k] for k in keys]); counts = np.bincount(group)
    sums = {name: np.bincount(group, weights=vb[name]-va[name]) for name in va}
    samples = {name:[] for name in va}; rng = np.random.default_rng(seed)
    if len(people) >= 2:
        for _ in range(bootstrap):
            selected = rng.integers(0,len(people),len(people))
            for name in va: samples[name].append(float(sums[name][selected].sum()/counts[selected].sum()))
    return dict(n=len(ids), participants=len(people), direction="candidate minus baseline; positive accuracy and negative NLL/Brier favor candidate",
        differences={name: dict(mean=float((vb[name]-va[name]).mean()),
            ci95=np.percentile(samples[name],[2.5,97.5]).tolist() if samples[name] else None) for name in va})
