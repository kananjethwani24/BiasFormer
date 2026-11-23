"""Exercise cross-module contracts with an actual tiny ModernBERT, offline."""
import copy
import json
import pandas as pd
import pytest
import torch
from biasformer.joint_data import (JointCollator, choice_examples, validate_examples,
                                   bias_examples, render_example)
from biasformer.joint_smoke import fixture_parts, tiny_model, run_smoke
from biasformer.joint_model import JointConfig, import_person2
from biasformer.joint_training import batch_objective


def test_current_targets_do_not_enter_context_and_past_feedback_does():
    frame = pd.DataFrame([
        dict(experiment="peterson2021using/exp1.csv", participant="p", trial_index=i,
             instruction="Choose. Option A delivers 1 point. Option B delivers 2 points.",
             state="Option A delivers 1 point. Option B delivers 2 points.",
             options=["A","B","Z"], current_decision="A",
             outcome="You receive 1 points by selecting this option.") for i in range(3)])
    before = choice_examples(frame, "peterson")
    frame.loc[1,"current_decision"] = "B"
    frame.loc[1,"outcome"] = "You receive 99 points by selecting this option."
    after = choice_examples(frame, "peterson")
    assert render_example(before[1]) == render_example(after[1])
    assert render_example(before[2]) != render_example(after[2])
    assert before[1]["inputs"]["options"] == ["A","B"]
    assert after[1]["choice"] == 1


def test_split_overlap_and_pair_tampering_rejected():
    parts, _ = fixture_parts()
    validate_examples(parts)
    bad = copy.deepcopy(parts)
    bad["val"][0]["participant"] = bad["train"][0]["participant"]
    with pytest.raises(ValueError, match="crosses splits"): validate_examples(bad)
    bad = copy.deepcopy(parts)
    paired = next(r for r in bad["train"] if "modified_inputs" in r)
    paired["modified_inputs"]["state"] = "tampered"
    with pytest.raises(ValueError, match="non-feedback"): validate_examples(bad)


def test_all_heads_backpropagate_into_one_encoder_and_masks_work(tmp_path):
    torch.set_num_threads(2)
    tokenizer, model = tiny_model(tmp_path, feedback=True)
    parts, _ = fixture_parts()
    rows = [parts["train"][1], parts["train"][-1]]
    batch = JointCollator(tokenizer, 512)(rows)
    outputs = model(batch["input_ids"], batch["attention_mask"])
    loss, components = batch_objective(model, batch, outputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.choice_model.backbone.embeddings.tok_embeddings.weight.grad.abs().sum() > 0
    assert model.reward_head.projection.weight.grad.abs().sum() > 0
    assert model.bias_head.cls_head.linear.weight.grad[3].abs().sum() > 0
    assert model.bias_head.int_head.linear.weight.grad[3].abs().sum() > 0
    assert model.bias_head.cls_head.linear.weight.grad[:3].abs().sum() == 0
    assert outputs["bias"].int_logits.shape == (2,4,4)
    assert set(components) == {"choice","reward","bias","intensity","feedback"}


def test_oversize_context_rejected_without_losing_decision_marker(tmp_path):
    tokenizer, _ = tiny_model(tmp_path)
    parts, _ = fixture_parts()
    with pytest.raises(ValueError, match="exceeds max_length"):
        JointCollator(tokenizer, 8)(parts["train"][:1])


def test_unassessable_does_not_become_negative_and_targets_not_rendered():
    parts, _ = fixture_parts()
    row = parts["train"][-1]
    text = render_example(row)
    assert row["bias"][:3] == [None]*3
    changed = copy.deepcopy(row)
    changed["bias"][3] = 0
    changed["intensity"][3] = 4
    assert render_example(changed) == text


def test_feedback_requires_rationale():
    with pytest.raises(ValueError, match="rationale"):
        JointConfig(feedback_weight=1)


def test_person2_checkpoint_import_and_tokenizer_guard(tmp_path):
    tokenizer, model = tiny_model(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    path = tmp_path / "best.pt"
    torch.save(dict(cog=True, cfg=dict(max_hist=5,max_len=512),
                    state_dict=model.choice_model.state_dict()), path)
    original = model.choice_model.head[-1].weight.detach().clone()
    with torch.no_grad(): model.choice_model.head[-1].weight.zero_()
    import_person2(model, tokenizer, path)
    assert torch.equal(model.choice_model.head[-1].weight, original)
    assert model.trained_tasks == ["choice"]


def test_smoke_trains_reloads_and_runs_real_inference_path(tmp_path):
    result = run_smoke(tmp_path / "smoke")
    assert result["checkpoint_reload_identical"]
    assert result["feedback_pairs"] == 6
    assert result["no_intervention_control"]["passed"]
    assert "bias:framing" not in result["trained_tasks"]


def test_cli_prepare_train_evaluate_feedback_and_unlabeled_predict(tmp_path):
    from types import SimpleNamespace as Args
    from biasformer.integrate import prepare, load_parts, run_train, run_evaluate, run_feedback, run_predict
    from biasformer.joint_data import write_jsonl, read_jsonl
    parts, histories = fixture_parts()
    splits = tmp_path / "splits"; splits.mkdir()
    for split in ("train", "val", "test"):
        frame = []
        for h in histories:
            if f"-{split}-" not in h["participant"]: continue
            for t in h["trials"]:
                frame.append(dict(**t, experiment=h["experiment"], participant=h["participant"], instruction=h["instruction"]))
        pd.DataFrame(frame).to_parquet(splits / f"{split}.parquet", index=False)
    data = tmp_path / "prepared"
    prepare(Args(out=str(data), splits=str(splits), experiments=["peterson"], max_history=5,
                 feedback_mask=True, bias_labels=None, jansen=None, psych101=None))
    prepared, manifest = load_parts(data)
    assert len(prepared["test"]) == 8
    tokenizer, model = tiny_model(tmp_path / "source")
    base = tmp_path / "base"
    tokenizer.save_pretrained(base); model.choice_model.backbone.save_pretrained(base)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(model_name=str(base), max_length=512)), encoding="utf-8")
    run = tmp_path / "run"
    run_train(Args(data=str(data), config=str(config), person2_checkpoint=None, device="cpu",
        seed=42, out=str(run), epochs=1, batch_size=4, lr=1e-3, patience=1, freeze_encoder=True, bootstrap=3))
    checkpoint = run / "best"
    result = tmp_path / "evaluation.json"
    run_evaluate(Args(data=str(data), checkpoint=str(checkpoint), device="cpu", split="test",
                      out=str(result), batch_size=4, bootstrap=3))
    assert json.loads(result.read_text())["overall"]["choice"]["n"] == 8
    feedback = tmp_path / "feedback.json"
    run_feedback(Args(data=str(data), checkpoint=str(checkpoint), device="cpu", split="test",
                     out=str(feedback), experiment="peterson2021using/exp1.csv", batch_size=4))
    assert json.loads(feedback.read_text())["n"] == 6
    unlabeled = copy.deepcopy(prepared["test"][:1])
    for key in ("choice", "reward", "bias", "intensity"): unlabeled[0].pop(key)
    inputs = tmp_path / "inputs.jsonl"; output = tmp_path / "predictions.jsonl"
    write_jsonl(inputs, unlabeled)
    run_predict(Args(inputs=str(inputs), checkpoint=str(checkpoint), device="cpu", out=str(output), batch_size=4))
    prediction = read_jsonl(output)[0]
    assert len(prediction["choice_probabilities"]) == 2
    assert prediction["reward_prediction"] is not None
    assert prediction["bias_probabilities"] == [None]*4
    from biasformer.integrate import run_baselines, run_compare
    baseline_dir = tmp_path / "baselines"
    run_baselines(Args(data=str(data), out=str(baseline_dir)))
    report = json.loads((baseline_dir / "baselines.json").read_text())
    assert report["per_experiment"]["peterson2021using/exp1.csv"]["splits"]["test"]["q_learning_rw"]["n"] == 8
    comparison = tmp_path / "comparison.json"
    run_compare(Args(baseline=str(baseline_dir / "test_uniform.predictions.jsonl"),
        candidate=str(run / "test_predictions.jsonl"), out=str(comparison), bootstrap=5))
    assert json.loads(comparison.read_text())["n"] == 8
    # Prepared-data identity is checked before any re-evaluation.
    with (data / "test.jsonl").open("a") as stream: stream.write("\n")
    with pytest.raises(ValueError, match="changed since manifest"): load_parts(data)


def test_q_resets_and_semantics_follow_descriptions_not_letters():
    from biasformer.joint_evaluation import sessions, semantic_action, compare_predictions
    parts, _ = fixture_parts()
    rows = copy.deepcopy(parts["train"][:4])
    assert len(sessions(rows)) == 1
    original = semantic_action(rows[1])
    rows[1]["inputs"]["options"] = ["B","A"]
    rows[1]["choice"] = 1-rows[1]["choice"]
    assert semantic_action(rows[1]) == original
    rows[2]["inputs"]["state"] = "Option A delivers 99 points. Option B delivers 3 points."
    assert len(sessions(rows)) == 3
    with pytest.raises(ValueError, match="identical nonempty"):
        compare_predictions([],[])
