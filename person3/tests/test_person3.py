from dataclasses import replace
import json
import math
import numpy as np
import pytest
import torch
from src.data import history_from_dict, context_at, load_split_manifest
from src.reward.adapters import get_adapter
from src.reward.value import ValueHead, ValueTrainer, RepresentationData, RewardNormalizer, masked_reward_loss, prediction_error
from src.reward.baselines import q_learning, rescorla_wagner, fit_q_learning
from src.feedback.pairs import make_pair, RewardDonor, choose_donor, swap_pair
from src.feedback.feedback_metrics import probabilities, js_divergence, feedback_metrics, value_change
from src.feedback.feedback_loss import feedback_loss
from src.feedback.analysis import correlations, prediction_error_sensitivity, behavior_rows, behavior_summary
from src.feedback.inference import evaluate_pairs, ChoiceBatch
from src.integration import joint_objective


@pytest.fixture
def history():
    return history_from_dict({"experiment": "peterson2021using/exp1.csv", "participant": "p1",
        "instruction": "Press A or B.", "trials": [dict(trial_index=i, state="You press", options=["A", "B"],
        current_decision=a, outcome=f"You receive {r} points by selecting this option. You would have received 90 points had you chosen the other option.")
        for i, (a, r) in enumerate([("A", 5), ("B", -2), ("B", 10)])]})


@pytest.fixture
def adapter(history):
    return get_adapter(history.experiment)


def test_reward_not_unchosen_or_offer(adapter):
    assert adapter.extract("You would have received 90 points.") is None
    assert adapter.extract("Option A delivers 50 points.") is None
    assert adapter.extract("Your current score is 50.") is None
    assert adapter.extract("You receive -2 points by selecting this option.").value == -2


def test_unknown_task_rejected():
    with pytest.raises(ValueError): get_adapter("unknown")


def test_ambiguous_rewards(adapter):
    with pytest.raises(ValueError): adapter.extract("You receive 1 points by selecting this option. You receive 2 points by selecting this option.")


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), 0, 99])
def test_bahrami_bounds(reward):
    with pytest.raises(ValueError): get_adapter("bahrami2020four/exp.csv").validate(reward)


def test_sampling_is_not_payment():
    assert get_adapter("wulff2018sampling/exp1.csv").extract("and observe 4 points.").kind == "sampling_observation"


def test_context_omits_target_and_future(history):
    c = context_at(history, 1)
    assert len(c.history) == 1 and c.history[0].index == 0
    assert "receive -2" not in c.render() and "receive 10" not in c.render()
    assert "current_decision" not in c.render() and "previous_outcome" not in c.render()
    assert len(context_at(history, 2, 1).history) == 1


def test_future_poison_does_not_change_context(history):
    original=context_at(history,1).render()
    changed=replace(history,trials=(history.trials[0],replace(history.trials[1],action="OTHER",outcome="FUTURE REWARD"),
        replace(history.trials[2],state="FUTURE STATE",action="FUTURE ACTION",outcome="FUTURE OUTCOME")))
    assert context_at(changed,1).render() == original


def test_peterson_current_options_replace_past_keys():
    raw=dict(experiment="peterson2021using/exp1.csv",participant="p",instruction="Option A delivers 1 point. Option B delivers 2 points.",
        trials=[dict(trial_index=0,state="You press",options=["A","B"],current_decision="A",outcome=""),
                dict(trial_index=1,state="Option C delivers 3 points. Option D delivers 4 points. You press",
                     options=["A","B","C","D"],current_decision="D",outcome="")])
    h=history_from_dict(raw)
    assert h.trials[0].options == ("A","B")
    assert h.trials[1].options == ("C","D")


def test_mask_pair_only_reward(history, adapter):
    p = make_pair(history, 1, adapter)
    p.validate(adapter)
    assert p == make_pair(history, 1, adapter)
    assert p.original.history[0].action == p.modified.history[0].action
    assert "90 points" in p.modified.render()
    assert "[MASKED_REWARD]" in p.modified.render()
    assert p.source_trial_id == 0 and p.original.prediction_trial == 1


@pytest.mark.parametrize("field,value", [("participant", "other"), ("experiment", "other"), ("prediction_trial", 0), ("state", "altered")])
def test_pair_alignment_rejected(history, adapter, field, value):
    p = make_pair(history, 1, adapter)
    with pytest.raises(ValueError): replace(p, modified=replace(p.modified, **{field:value})).validate(adapter)


def test_changed_action_rejected(history, adapter):
    p = make_pair(history, 1, adapter)
    c = replace(p.modified, history=(replace(p.modified.history[0], action="B"),))
    with pytest.raises(ValueError): replace(p, modified=c).validate(adapter)


def test_feedback_in_state_rejected(history, adapter):
    h = replace(history, trials=(history.trials[0], replace(history.trials[1], state=history.trials[0].outcome)))
    with pytest.raises(ValueError, match="outside outcome"): make_pair(h, 1, adapter)


def test_gap_rejected(history, adapter):
    h = replace(history, trials=(history.trials[0], replace(history.trials[1], index=5)))
    with pytest.raises(ValueError): make_pair(h, 1, adapter)


def test_counterfactual_explicit(history, adapter):
    with pytest.raises(ValueError): make_pair(history, 1, adapter, "counterfactual")
    p = make_pair(history, 1, adapter, "counterfactual", 1, "controlled software test")
    assert p.modified_reward == 1
    with pytest.raises(ValueError): make_pair(history, 1, adapter, "counterfactual", 5)


def test_donors_past_and_split_safe(history):
    e = history.experiment
    donors = [RewardDonor(e,"p1",0,5,"val"), RewardDonor(e,"p1",5,10,"val"),
              RewardDonor(e,"other",0,20,"test"), RewardDonor(e,"train",0,30,"train")]
    kwargs = dict(experiment=e,participant="p1",source_trial=1,split="val",seed=2)
    assert choose_donor(donors,**kwargs) == donors[0]
    assert choose_donor(donors,**kwargs) == choose_donor(donors,**kwargs)
    for seed in range(10):
        assert choose_donor(donors,**{**kwargs,"seed":seed},strategy="within_experiment") in (donors[0],donors[3])
    with pytest.raises(ValueError): choose_donor(donors,**kwargs,strategy="matched",match_key="missing")


def test_swap_provenance_and_gate(history, adapter):
    donor = RewardDonor(history.experiment,"p1",0,5,"train")
    with pytest.raises(ValueError): swap_pair(history,2,adapter,[donor],"train")
    p = swap_pair(history,2,adapter,[donor],"train",scientific_justification="software fixture only")
    assert "donor=" in p.provenance and p.modified_reward == 5


def test_js_properties_and_gradients():
    p = torch.tensor([[1.,0.],[.2,.8]],requires_grad=True)
    q = torch.tensor([[0.,1.],[.4,.6]],requires_grad=True)
    d = js_divergence(p,q)
    assert d.shape == (2,) and d[0].item() == pytest.approx(1)
    assert torch.all(d >= 0) and torch.all(d <= 1)
    assert torch.allclose(d,js_divergence(q,p))
    assert torch.allclose(js_divergence(p,p),torch.zeros(2))
    d.sum().backward()
    assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all()
    assert js_divergence(p,q,math.e)[0].item() == pytest.approx(math.log(2))


@pytest.mark.parametrize("p", [[[.2,.2]], [[-1.,2.]], [[float("nan"),1.]], [[float("inf"),0.]]])
def test_bad_probabilities(p):
    with pytest.raises(ValueError): probabilities(torch.tensor(p))


def test_logits_stability():
    assert torch.allclose(probabilities(torch.tensor([[10000.,10000.]]),True),torch.tensor([[.5,.5]]))


def test_metric_values():
    p,q = torch.tensor([[1.,0.]]),torch.tensor([[.25,.75]])
    m = feedback_metrics(p,q,torch.tensor([0]))
    assert m["chosen_probability_delta"].item() == -.75
    assert m["l1"].item() == 1.5
    assert m["argmax_changed"].item() == 1
    assert m["entropy_delta"].item() == pytest.approx(.811278,abs=1e-5)


@pytest.mark.parametrize("mode", ["consistency", "margin", "directional"])
def test_feedback_losses_and_masks(mode):
    p = torch.tensor([[.8,.2],[float("nan"),float("nan")]],requires_grad=True)
    q = torch.tensor([[.5,.5],[float("nan"),float("nan")]],requires_grad=True)
    kwargs = dict(mode=mode,rationale="software test",target_delta=torch.tensor([[-.3,.3],[0.,0.]]))
    loss = feedback_loss(p,q,torch.tensor([True,False]),**kwargs)
    assert torch.isfinite(loss)
    if mode == "directional": assert loss.item() < 1e-12
    loss.backward(); assert torch.isfinite(p.grad).all()
    zero = feedback_loss(p,q,torch.tensor([False,False]),**kwargs)
    assert zero.item() == 0


def test_feedback_margin_and_rationale():
    p = torch.tensor([[.5,.5]])
    assert feedback_loss(p,p,mode="margin",rationale="test").item() == pytest.approx(.1)
    with pytest.raises(ValueError): feedback_loss(p,p,mode="margin")
    with pytest.raises(ValueError): feedback_loss(p,p,margin=2)


@pytest.mark.parametrize("kind,expected", [("mse",4.),("huber",1.5)])
def test_reward_loss(kind, expected):
    p = torch.tensor([2.,float("nan")],requires_grad=True); y=torch.tensor([0.,float("nan")])
    loss=masked_reward_loss(p,y,torch.tensor([True,False]),kind)
    assert loss.item() == expected
    loss.backward(); assert torch.isfinite(p.grad).all()
    assert masked_reward_loss(p,y,torch.tensor([False,False]),kind).item() == 0


def test_weighted_loss():
    assert masked_reward_loss(torch.tensor([1.,2.]),torch.zeros(2),kind="mse",weights=torch.tensor([0.,2.])).item() == 4


def test_value_head_and_error():
    head=ValueHead(3,2); x=torch.zeros(4,3); a=torch.tensor([0,1,0,1])
    assert head.selected(x,a).shape == (4,)
    assert prediction_error(torch.tensor([5.]),torch.tensor([2.])).item() == 3
    assert value_change(torch.tensor([2.]),torch.tensor([5.]))["absolute_value_delta"].item() == 3


def test_normalizer_train_only():
    n=RewardNormalizer.fit(torch.tensor([1.,3.]))
    assert n.mean == 2 and n.scale == 1
    assert n.decode(n.encode(torch.tensor([100.]))).item() == 100


def make_data(split):
    x=torch.arange(12,dtype=torch.float32).reshape(6,2)/12
    return RepresentationData(x,x[:,0]*2+1,torch.ones(6,dtype=torch.bool),
        [("e",split)]*6,list(range(1,7)),list(range(6)),split,"fixture")


def test_value_training_checkpoint(tmp_path):
    torch.manual_seed(1); torch.set_num_threads(1)
    trainer=ValueTrainer(ValueHead(2),lr=.1,loss="mse")
    train,val=make_data("train"),make_data("val")
    result=trainer.fit(train,val,tmp_path/"value.pt",epochs=100,patience=20)
    assert result["validation"]["mse"] < .02
    loaded=ValueTrainer.load(tmp_path/"value.pt")
    assert loaded.evaluate(make_data("test")) == trainer.evaluate(make_data("test"))


def test_training_rejects_test_and_overlap(tmp_path):
    trainer=ValueTrainer(ValueHead(2))
    with pytest.raises(ValueError): trainer.fit(make_data("train"),make_data("test"),tmp_path/"x")
    val=make_data("val"); val.participant_keys=make_data("train").participant_keys
    with pytest.raises(ValueError): trainer.fit(make_data("train"),val,tmp_path/"x")


def test_representation_future_rejected():
    d=make_data("train"); d.last_observed_trial_ids=d.trial_ids
    with pytest.raises(ValueError): d.validate()


def test_q_update_and_rw_equivalence():
    r=q_learning([0,0],[10.,0.],2,alpha=.5)
    assert r["values"].tolist() == [0,5]
    assert r["prediction_errors"].tolist() == [10,-5]
    assert rescorla_wagner is q_learning
    assert fit_q_learning([([0,1],[1.,2.])],2)["n"] == 2


def test_q_missing_feedback_no_update():
    assert q_learning([0],[None],2)["final_values"].tolist() == [0,0]


@pytest.mark.parametrize("x,y,status", [([1,2],[2,3],"insufficient_samples"),([1,1,1],[2,3,4],"constant_input"),([1,2,3],[2,4,6],"descriptive_only")])
def test_correlations(x,y,status):
    r=correlations(x,y); assert r["status"] == status
    if status == "descriptive_only": assert r["pearson"] == pytest.approx(1)


def test_pe_join_respects_participants():
    errors=[dict(experiment="e",participant="p1",trial_id=0,prediction_error=2)]
    changes=[dict(experiment="e",participant="p2",source_trial_id=0,prediction_trial_id=1,change=.2)]
    assert prediction_error_sensitivity(errors,changes)["n"] == 0
    changes[0]["prediction_trial_id"]=0
    with pytest.raises(ValueError): prediction_error_sensitivity(errors,changes)


def test_human_behavior(history,adapter):
    rows=list(behavior_rows(history,adapter))
    assert [r["stayed"] for r in rows] == [0,1]
    assert behavior_summary(rows)["stay_probability"] == .5


def test_split_overlap_manifest(tmp_path):
    p=tmp_path/"splits.json"; p.write_text(json.dumps([dict(experiment="e",participant="p",split=s) for s in ("train","test")]))
    with pytest.raises(ValueError): load_split_manifest(p)


def test_inference_alignment(history,adapter):
    class Predictor:
        def predict(self,contexts,pair_ids,action_labels):
            return ChoiceBatch(pair_ids,action_labels,torch.tensor([[.5,.5]]*len(contexts)))
    pairs=[make_pair(history,1,adapter),make_pair(history,2,adapter)]
    r=evaluate_pairs(pairs,Predictor(),adapter,"fixture",synthetic=True)
    assert r["micro"]["js"] == 0 and r["n"] == 2
    class Bad(Predictor):
        def predict(self,*args):
            b=super().predict(*args); b.action_labels=("B","A"); return b
    with pytest.raises(ValueError): evaluate_pairs(pairs,Bad(),adapter,"fixture")


def test_joint_gradients():
    logits=torch.tensor([[1.,0.]],requires_grad=True)
    modified=torch.tensor([[0.,1.]],requires_grad=True)
    reward=torch.tensor([1.],requires_grad=True)
    total,parts=joint_objective(logits,torch.tensor([0]),torch.tensor([True]),reward,torch.tensor([2.]),
        modified_choice_logits=modified,pair_mask=torch.tensor([True]),feedback_weight=.1)
    total.backward()
    assert all(torch.isfinite(x.grad).all() for x in (logits,modified,reward))
    assert set(parts) == {"choice","reward","feedback"}
