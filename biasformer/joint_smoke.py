"""Offline software validation with a tiny, randomly initialized ModernBERT."""
from pathlib import Path
from types import SimpleNamespace
import json
import pandas as pd
import torch
from biasformer.joint_data import choice_examples, bias_examples, write_jsonl, SPLITS, validate_examples
from biasformer.joint_model import BiasFormer, JointConfig, load_model
from biasformer.joint_training import train, evaluate, save_json, sha256, predict_rows
from biasformer.person2 import NextChoiceModel, ROLE, SPECIAL

STATUS = "SYNTHETIC SOFTWARE VALIDATION; RANDOM TINY MODERNBERT; NOT A RESEARCH RESULT"


def fixture_parts():
    parts, histories = {}, []
    problem = "Option A delivers 2 points with 50% chance. Option B delivers 1 point with 100% chance."
    for split in SPLITS:
        frame, labels, people = [], [], []
        for n in range(2):
            participant = f"synthetic-{split}-{n}"
            trials = []
            for i in range(4):
                r = dict(experiment="peterson2021using/exp1.csv", participant=participant,
                    trial_index=i, instruction="Choose an option. " + problem,
                    state=problem, options=["A", "B"], current_decision="A" if (i+n)%2 else "B",
                    outcome=f"You receive {i%3} points by selecting this option.")
                frame.append(r)
                trials.append({k: r[k] for k in ("trial_index", "state", "options", "current_decision", "outcome")})
            histories.append(dict(experiment=frame[-1]["experiment"], participant=participant,
                instruction=frame[-1]["instruction"], trials=trials))
            label = dict(experiment="jansen2021dunningkruger/exp1.csv", participant=participant, split=split)
            from biasformer.bias_schema import LABEL_COLUMNS, INTENSITY_COLUMNS
            label.update({c: float("nan") for c in (*LABEL_COLUMNS, *INTENSITY_COLUMNS)})
            label.update(bias_overconfidence=n, bias_overconfidence_intensity=n*3)
            labels.append(label)
            people.append(dict(experiment=label["experiment"], participant=participant,
                               **{f"answer_q{q:02d}": (q+n)%5 for q in range(1,21)}))
        examples = choice_examples(pd.DataFrame(frame), "peterson", feedback_mask=True)
        for row in bias_examples(pd.DataFrame(labels), pd.DataFrame(people)):
            row.pop("split")
            examples.append(row)
        parts[split] = examples
    return parts, histories


def tiny_model(directory, feedback=False):
    from transformers import BertTokenizerFast, ModernBertConfig, ModernBertModel
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *SPECIAL,
             "a", "b", "option", "points", "you", "receive", "choose", "question", "answer",
             "0", "1", "2", "3", "4", ".", ":", ";", "with", "chance", "delivers", "by", "selecting", "this"]
    path = directory / "vocab.txt"
    path.write_text("\n".join(vocab)+"\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path), do_lower_case=True,
                                  additional_special_tokens=SPECIAL)
    config = JointConfig(model_name="offline-tiny-random-ModernBERT", max_length=512,
        feedback_weight=0.1 if feedback else 0.0, feedback_mode="margin",
        feedback_rationale="Synthetic intervention exercises the differentiable pair path only." if feedback else "")
    bb_config = ModernBertConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=512,
        local_attention=32, global_attn_every_n_layers=2,
        pad_token_id=tokenizer.pad_token_id, cls_token_id=tokenizer.cls_token_id,
        sep_token_id=tokenizer.sep_token_id, attention_dropout=0.0)
    bb_config._attn_implementation = "sdpa"
    backbone = ModernBertModel(bb_config)
    choice = NextChoiceModel(backbone, cur_id=tokenizer.convert_tokens_to_ids(ROLE["CUR"]),
                             sep_id=tokenizer.sep_token_id)
    return tokenizer, BiasFormer(choice, config)


def run_smoke(destination):
    from biasformer.joint_adapter import SharedPredictor
    from biasformer.person3_bridge import get_adapter
    from src.data import history_from_dict
    from src.feedback.pairs import make_pair
    from src.feedback.inference import evaluate_pairs
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Smoke output must be new or empty")
    destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    parts, histories = fixture_parts()
    assignments = validate_examples(parts)
    tokenizer, model = tiny_model(destination / "tokenizer", feedback=True)
    train(model, tokenizer, parts, destination / "run", epochs=2, batch_size=4, lr=1e-3,
          patience=2, provenance={"status": STATUS})
    tokenizer, model, _ = load_model(destination / "run/best")
    report, records = evaluate(model, tokenizer, parts["test"], batch_size=4, bootstrap=50)
    report["status"] = STATUS
    for record in records: record["status"] = STATUS
    save_json(destination / "metrics.json", report)
    write_jsonl(destination / "predictions.jsonl", records)
    predictor = SharedPredictor(tokenizer, model, sha256(destination / "run/best/joint.pt"))
    adapter = get_adapter("peterson2021using/exp1.csv")
    pairs = []
    for raw in histories:
        if assignments[(raw["experiment"], raw["participant"])] != "test": continue
        history = history_from_dict(raw)
        pairs.extend(make_pair(history, i, adapter, max_history=5) for i in range(1, len(history.trials)))
    feedback = evaluate_pairs(pairs, predictor, adapter, predictor.encoder_id, synthetic=True, batch_size=4)
    save_json(destination / "feedback.json", feedback)
    # A second disk load must reproduce probabilities exactly in eval mode.
    tok2, model2, _ = load_model(destination / "run/best")
    second = predict_rows(model2, tok2, parts["test"], 4)
    for record in second: record["status"] = STATUS
    if second != records: raise AssertionError("Checkpoint reload changed predictions")
    result = dict(status=STATUS, checkpoint_reload_identical=True,
        counts={k: len(v) for k,v in parts.items()}, trained_tasks=model.trained_tasks,
        feedback_pairs=feedback["n"], no_intervention_control=feedback["no_intervention_control"])
    save_json(destination / "validation.json", result)
    print(json.dumps(result, indent=2))
    return result
