import json
from pathlib import Path
import pytest
import torch
from src.data import iter_histories,load_split_manifest
from src.reward.adapters import get_adapter
from src.feedback.pairs import make_pair
from src.feedback.inference import ChoiceBatch,evaluate_pairs
from src.feedback.comparison import compare_runs
from export_representations import export_features,RepresentationBatch
from train_value import load_npz
from evaluate_feedback import iter_reconstruct
from person3 import prepare
from tests.test_workflows import write_fixture


class FixedPredictor:
    def predict(self,contexts,pair_ids,action_labels):
        return ChoiceBatch(pair_ids,action_labels,torch.tensor([[.5,.5]]*len(contexts)))


def fixture_pairs(tmp_path):
    path,manifest=write_fixture(tmp_path)
    h=next(iter_histories(path));adapter=get_adapter(h.experiment)
    return h,adapter,[make_pair(h,i,adapter) for i in (1,2)]


def test_no_intervention_control(tmp_path):
    _,adapter,pairs=fixture_pairs(tmp_path)
    result=evaluate_pairs(iter(pairs),FixedPredictor(),adapter,"synthetic",synthetic=True)
    assert result["no_intervention_control"]["passed"]
    assert result["micro"]["control_js"] == 0
    assert result["micro"]["original_choice_nll"] == pytest.approx(.693147,abs=1e-5)


def test_noisy_predictor_rejected(tmp_path):
    _,adapter,pairs=fixture_pairs(tmp_path)
    class Noisy:
        calls=0
        def predict(self,contexts,pair_ids,action_labels):
            self.calls+=1
            values=[.8,.2] if self.calls%2 else [.2,.8]
            return ChoiceBatch(pair_ids,action_labels,torch.tensor([values]*len(contexts)))
    with pytest.raises(ValueError,match="No-intervention control failed"):
        evaluate_pairs(pairs,Noisy(),adapter,"synthetic")


def test_streamed_records(tmp_path):
    _,adapter,pairs=fixture_pairs(tmp_path);rows=[]
    summary=evaluate_pairs(iter(pairs),FixedPredictor(),adapter,"synthetic",batch_size=1,record_sink=rows.append,retain_records=False)
    assert summary["records"] is None and len(rows)==2 and summary["n"]==2


def test_comparison_alignment_and_control(tmp_path):
    _,adapter,pairs=fixture_pairs(tmp_path)
    summary=evaluate_pairs(pairs,FixedPredictor(),adapter,"synthetic");summary["split"]="test"
    result=compare_runs(summary,summary,summary["records"],summary["records"])
    assert all(v==0 for v in result["mean_change_feedback_minus_baseline"].values())
    bad=[dict(r) for r in summary["records"]];bad[0]["original_context_sha256"]="wrong"
    with pytest.raises(ValueError,match="input mismatch"):compare_runs(summary,summary,summary["records"],bad)
    bad_summary={**summary,"split":"val"}
    with pytest.raises(ValueError):compare_runs(summary,bad_summary,summary["records"],summary["records"])


def test_encoder_export_and_shards(tmp_path):
    path,manifest=write_fixture(tmp_path)
    class Encoder:
        encoder_id="SYNTHETIC_FEATURES"
        def encode(self,contexts,sample_ids):
            assert all(not hasattr(c,"target_action") and not hasattr(c,"reward") for c in contexts)
            return RepresentationBatch(sample_ids,torch.tensor([[float(c.prediction_trial),1.] for c in contexts]))
    result=export_features(path,manifest,"peterson2021using/exp1.csv",Encoder(),tmp_path/"features",batch_size=2,shard_size=2,synthetic=True)
    assert result["rows"]=={"train":3,"val":3,"test":3}
    loaded=load_npz(tmp_path/"features/train")
    assert loaded.features.shape==(3,2) and loaded.last_observed_trial_ids==[-1,0,1]
    with pytest.raises(ValueError,match="already contains"):export_features(path,manifest,"peterson2021using/exp1.csv",Encoder(),tmp_path/"features")


def test_encoder_wrong_ids_rejected(tmp_path):
    path,manifest=write_fixture(tmp_path)
    class Bad:
        encoder_id="synthetic"
        def encode(self,contexts,sample_ids):return RepresentationBatch(["wrong"]*len(contexts),torch.ones(len(contexts),2))
    with pytest.raises(ValueError,match="misaligned"):export_features(path,manifest,"peterson2021using/exp1.csv",Bad(),tmp_path/"features")


def test_streamed_reconstruction_checks_split(tmp_path):
    path,manifest=write_fixture(tmp_path)
    prepare(path,"peterson2021using/exp1.csv",tmp_path/"pairs",manifest)
    records=[json.loads(l) for l in (tmp_path/"pairs/masking_pairs.jsonl").read_text().splitlines()]
    assert len(list(iter_reconstruct(path,iter(records),"peterson2021using/exp1.csv",load_split_manifest(manifest))))==6
    records[0]["split"]="test"
    with pytest.raises(ValueError,match="split"):list(iter_reconstruct(path,iter(records),"peterson2021using/exp1.csv",load_split_manifest(manifest)))


def test_counterfactual_ids_distinguish_rewards(tmp_path):
    h,adapter,_=fixture_pairs(tmp_path)
    a=make_pair(h,1,adapter,"counterfactual",3,"synthetic fixture")
    b=make_pair(h,1,adapter,"counterfactual",4,"synthetic fixture")
    assert a.pair_id != b.pair_id


def test_prediction_records_original_units(tmp_path):
    from src.reward.value import ValueHead,ValueTrainer
    from tests.test_person3 import make_data
    trainer=ValueTrainer(ValueHead(2),lr=.1,loss="mse")
    trainer.fit(make_data("train"),make_data("val"),tmp_path/"value.pt",epochs=2)
    rows=list(trainer.prediction_records(make_data("test")))
    assert len(rows)==6
    assert rows[0]["prediction_error"]==pytest.approx(rows[0]["observed_reward"]-rows[0]["predicted_reward"])
    assert rows[0]["split"]=="test"


def test_prediction_error_analysis_command(tmp_path):
    from analyze_prediction_errors import analyze
    _,adapter,pairs=fixture_pairs(tmp_path)
    summary=evaluate_pairs(pairs,FixedPredictor(),adapter,"synthetic",synthetic=True);summary["split"]="test"
    feedback=tmp_path/"feedback.json";feedback.write_text(json.dumps(summary))
    errors=tmp_path/"errors.jsonl"
    errors.write_text("\n".join(json.dumps(dict(experiment=r["experiment"],participant=r["participant"],
        trial_id=r["source_trial_id"],split="test",prediction_error=2.)) for r in summary["records"]))
    result=analyze(errors,feedback)
    assert result["n"]==2 and result["status"]=="insufficient_samples" and result["data_status"].startswith("SYNTHETIC")
