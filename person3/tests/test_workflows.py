from dataclasses import asdict
import json
import numpy as np
import pytest
import torch
from person3 import prepare
from evaluate_feedback import reconstruct
from train_value import load_npz
from run_baselines import run
from src.integration import configured_objective


def write_fixture(tmp_path, experiment="peterson2021using/exp1.csv"):
    histories=[]; manifest=[]
    for split, rewards in [("train",[2,4,6]),("val",[8,10,12]),("test",[14,16,18])]:
        histories.append(dict(experiment=experiment,participant=split,instruction="Press A or B.",
            trials=[dict(trial_index=i,state="You press",options=["A","B"],current_decision="A" if i%2 == 0 else "B",
                         outcome=f"You receive {r} points by selecting this option.") for i,r in enumerate(rewards)]))
        manifest.append(dict(experiment=experiment,participant=split,split=split))
    path=tmp_path/"histories.jsonl"; path.write_text("\n".join(json.dumps(h) for h in histories))
    mp=tmp_path/"manifest.json"; mp.write_text(json.dumps(manifest))
    return path,mp


def test_prepare_preserves_splits_and_training_mean(tmp_path):
    path,manifest=write_fixture(tmp_path)
    result=prepare(path,"peterson2021using/exp1.csv",tmp_path/"out",manifest)
    assert result["pairs"] == {"train":2,"val":2,"test":2}
    assert result["reward_baseline"]["training_mean"] == 4
    assert result["reward_baseline"]["splits"]["test"]["mse"] == pytest.approx((100+144+196)/3)
    records=[json.loads(l) for l in (tmp_path/"out/masking_pairs.jsonl").read_text().splitlines()]
    assert len(reconstruct(path,records,"peterson2021using/exp1.csv")) == 6
    records[0]["original_context_sha256"]="tampered"
    with pytest.raises(ValueError): reconstruct(path,records,"peterson2021using/exp1.csv")


def test_absent_bahrami_fails(tmp_path):
    path,manifest=write_fixture(tmp_path)
    with pytest.raises(ValueError,match="absent"): prepare(path,"bahrami2020four/exp.csv",tmp_path/"out",manifest)
    with pytest.raises(ValueError,match="absent"): run(path,manifest,tmp_path/"baseline")


def test_baseline_workflow_software_fixture(tmp_path):
    path,manifest=write_fixture(tmp_path,"bahrami2020four/exp.csv")
    result=run(path,manifest,tmp_path/"baseline")
    assert result["training_reward_mean"] == 4
    assert result["splits"]["test"]["choice_n"] == 3


def test_npz_loader(tmp_path):
    path=tmp_path/"features.npz"
    kwargs=dict(features=np.ones((2,3),dtype="float32"), rewards=np.ones(2,dtype="float32"),valid=np.ones(2,dtype=bool),
        experiment=np.array(["e","e"]),participant=np.array(["p","p"]),trial_ids=np.array([1,2]),
        last_observed_trial_ids=np.array([0,1]),split=np.array("train"),encoder_id=np.array("synthetic"),feature_timing=np.array("pre_decision"))
    np.savez(path,**kwargs)
    assert load_npz(path).features.shape == (2,3)
    kwargs["feature_timing"]=np.array("post_outcome"); np.savez(path,**kwargs)
    with pytest.raises(ValueError): load_npz(path)


def test_configured_joint_objective():
    config=dict(feedback_objective="consistency",js_log_base=2,reward_loss="mse",huber_delta=1.,feedback_weight=0.)
    loss,parts=configured_objective(config,choice_logits=torch.tensor([[1.,0.]],requires_grad=True),
        choices=torch.tensor([0]),choice_mask=torch.tensor([True]),reward_predictions=torch.tensor([1.]),rewards=torch.tensor([3.]))
    assert parts["reward"].item() == 4
    assert "feedback" not in parts


def test_manifest_missing_participant_fails(tmp_path):
    path,manifest=write_fixture(tmp_path)
    manifest.write_text("[]")
    with pytest.raises(ValueError,match="absent from split"): prepare(path,"peterson2021using/exp1.csv",tmp_path/"out",manifest)
