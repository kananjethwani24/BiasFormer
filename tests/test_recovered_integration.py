"""Inference-only recovered format tests. Tiny random weights are software fixtures."""
import copy
import io
import json
import pickle
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

from biasformer import recovered as rec
from biasformer import historical_data as hd
from biasformer.joint_model import JointConfig,build_model,save_model,load_model,import_person2,variant_identity
from biasformer.joint_training import sha256
from biasformer.person2 import render

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def prohibit_optimizer_steps(monkeypatch):
    def forbidden(*a,**kw): pytest.fail('Optimizer steps forbidden during recovered inference verification')
    for value in vars(torch.optim).values():
        if isinstance(value,type) and issubclass(value,torch.optim.Optimizer):
            monkeypatch.setattr(value,'step',forbidden)


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    from transformers import AutoTokenizer,ModernBertConfig,ModernBertModel
    tokenizer_path=ROOT/'output/person5/pretrained'
    if not (tokenizer_path/'tokenizer.json').exists():pytest.skip('Authentic tokenizer not installed')
    tok=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    path=tmp_path_factory.mktemp('recovered_random_format_fixture')
    torch.set_num_threads(2);torch.manual_seed(51)
    config=ModernBertConfig(vocab_size=len(tok),hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,max_position_embeddings=1024,
        local_attention=32,global_attn_every_n_layers=2,pad_token_id=tok.pad_token_id,
        cls_token_id=tok.cls_token_id,sep_token_id=tok.sep_token_id)
    ModernBertModel(config).save_pretrained(path);tok.save_pretrained(path)
    return path


@pytest.fixture(scope='module',params=['A','B'])
def original(request,base,tmp_path_factory):
    variant=request.param
    tok,model=build_model(JointConfig(model_name=str(base),cognitive=variant=='B',max_history=5),head_seed=137)
    directory=tmp_path_factory.mktemp('original_format_'+variant)
    tok.save_pretrained(directory)
    torch.save(dict(state_dict=model.choice_model.state_dict(),cog=variant=='B',
        cfg=dict(model_name='answerdotai/ModernBERT-base',max_hist=5,max_len=1024,head_dropout=.1)),directory/'best.pt')
    return variant,directory,base


@pytest.fixture
def raw():
    r=json.loads((ROOT/'tests/fixtures/m1_real_inputs.json').read_text())['examples'][0]
    return dict(experiment=r['experiment'],participant=r['participant'],trial_index=r['trial_index'],
        **copy.deepcopy(r['inputs']),label=r['choice'])


def test_original_import_reload_suppression_identity_and_immutability(original,tmp_path,raw):
    variant,directory,base=original;source=directory/'best.pt';before=sha256(source)
    tok,model,meta=rec.import_checkpoint(source,before,variant,base/'config.json',sha256(base/'config.json'),
        tmp_path/'converted',{'status':'SOFTWARE-ONLY RANDOM FORMAT FIXTURE'})
    assert model.trained_tasks==['choice']
    assert model.joint_config.max_history==5 and model.joint_config.max_length==1024
    assert all(getattr(model.joint_config,k)==0 for k in ['reward_weight','bias_weight','intensity_weight','feedback_weight'])
    identity=variant_identity(model,tok)
    assert identity['variant']==variant
    assert identity['pooling']==('current_decision' if variant=='B' else 'final_sep')
    assert len(identity['role_token_ids'])==(6 if variant=='B' else 0)
    rows=[hd.canonical_row(raw)]
    records=rec.choice_predictions(model,tok,rows)
    assert records[0]['reward_prediction'] is None and records[0]['prediction_error'] is None
    assert records[0]['bias_probabilities']==[None]*4 and records[0]['intensity_prediction']==[None]*4
    tok2,model2,metadata=load_model(tmp_path/'converted',expected_cognitive=variant=='B')
    assert rec.choice_predictions(model2,tok2,rows)[0]['choice_probabilities']==records[0]['choice_probabilities']
    assert sha256(source)==before
    assert metadata['provenance']['status'].startswith('SOFTWARE-ONLY')


def test_cross_variant_hash_model_name_and_overwrite_rejection(original,tmp_path):
    variant,directory,base=original;source=directory/'best.pt';digest=sha256(source)
    args=(source,digest,'B' if variant=='A' else 'A',base/'config.json',sha256(base/'config.json'),tmp_path/'new',{})
    with pytest.raises(ValueError,match='variant'):rec.import_checkpoint(*args)
    with pytest.raises(ValueError,match='hash'):rec.import_checkpoint(source,'0'*64,variant,base/'config.json',sha256(base/'config.json'),tmp_path/'new',{})
    with pytest.raises(ValueError,match='logical backbone'):rec.import_checkpoint(source,digest,variant,base/'config.json',sha256(base/'config.json'),tmp_path/'new',{},logical_model_name='different')
    (tmp_path/'exists').mkdir()
    with pytest.raises(ValueError,match='must not exist'):rec.import_checkpoint(source,digest,variant,base/'config.json',sha256(base/'config.json'),tmp_path/'exists',{})


@pytest.mark.parametrize('retained',[0,1,2])
def test_historical_adapter_retains_rendering_and_masks(raw,retained):
    raw['h_used']=min(retained,len(raw['hist']))
    row=hd.canonical_row(raw)
    assert len(row['inputs']['hist'])==raw['h_used']
    for cognitive in (False,True):assert render(row['inputs'],cognitive)==render(raw,cognitive)
    assert row['reward'] is None and row['bias']==[None]*4


@pytest.mark.parametrize('mutation',['actions','history','label'])
def test_bad_historical_row_rejected(raw,mutation):
    if mutation=='actions':raw['options'].reverse()
    elif mutation=='history':raw['h_used']=99
    else:raw['label']=2
    with pytest.raises(ValueError):hd.canonical_row(raw)


def test_restricted_loader_rejects_unknown_global_without_executing():
    stream=io.BytesIO(b'cos\nsystem\n.')
    with pytest.raises(pickle.UnpicklingError,match='Blocked unknown'):hd.RestrictedRows(stream).load()


def test_archive_hash_and_member_checks_fail_closed(tmp_path):
    path=tmp_path/'rows.zip'
    with zipfile.ZipFile(path,'w') as z:z.writestr('../wrong.pkl',b'not a pickle')
    with pytest.raises(ValueError,match='hash'):hd.load_rows(path,'0'*64)
    with pytest.raises(ValueError,match='members'):hd.load_rows(path,sha256(path))


def test_array_alignment_and_paired_participant_metrics(tmp_path,raw):
    from biasformer.joint_evaluation import compare_predictions
    frame=pd.DataFrame([raw,{**raw,'participant':'second'}])
    p=np.array([[.6,.4],[.45,.55]],dtype=np.float32);path=tmp_path/'p.npy';np.save(path,p)
    assert np.array_equal(hd.saved_probabilities(path,frame),p)
    a=list(hd.prediction_records(frame,p,{'population':'historical'},'A'))
    b=list(hd.prediction_records(frame,p,{'population':'historical'},'B'))
    result=compare_predictions(a,b,bootstrap=20)
    assert result['participants']==2 and result['n']==2
    assert all(v['mean']==0 and v['ci95']==[0.,0.] for v in result['differences'].values())
    b[0]['input_sha256']='changed'
    with pytest.raises(ValueError,match='differ'):compare_predictions(a,b)
    with pytest.raises(ValueError,match='misaligned'):hd.saved_probabilities(path,frame.iloc[:1])


def test_feedback_adapter_changes_only_reward(raw):
    row=hd.canonical_row(raw);changed=hd.masked_feedback(row)
    assert changed['choice']==row['choice'] and changed['sample_id']==row['sample_id']
    assert changed['inputs']['hist'][:-1]==row['inputs']['hist'][:-1]
    assert changed['inputs']['hist'][-1][:3]==row['inputs']['hist'][-1][:3]
    assert changed['inputs']['hist'][-1][3]!=row['inputs']['hist'][-1][3]


def test_demo_is_rejected_as_historical_choice_only():
    from types import SimpleNamespace
    model=SimpleNamespace(trained_tasks=['choice','reward'],joint_config=SimpleNamespace(max_history=2))
    with pytest.raises(ValueError,match='history-five choice-only'):rec.choice_predictions(model,None,[])


def test_snapshot_request_is_predeclared_and_training_disabled():
    m=json.loads((ROOT/'configs/person5/recovered_artifacts.json').read_text())
    assert not m['training_authorized'] and m['population'].endswith('historical')
    assert m['checkpoints']['A']['file']==m['checkpoints']['B']['file']=='best.pt'
    assert m['diagnostics']['initial_max_abs_tolerance']==.0002
    assert m['diagnostics']['stratified_max_abs_tolerance']==.002


def test_no_output_escape():
    with pytest.raises(ValueError):rec.resolve('../escape')


def test_process_memory_observation_and_fixed_discrepancy_summary():
    observation=rec.memory_observation()
    assert observation and all(v>0 for v in observation.values())
    summary=rec.numerical_summary([0.,.0001,.0002])
    assert summary['max_abs']==.0002 and summary['mean_abs']==pytest.approx(.0001)


@pytest.mark.parametrize('error',[0.,.003])
def test_fixed_sample_tolerances_and_bounded_fp16_probe(raw,monkeypatch,error):
    from types import SimpleNamespace
    class Tokenizer:
        def __call__(self,*a,**kw):return dict(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones((1,3),dtype=torch.long))
    class Model:
        joint_config=SimpleNamespace(cognitive=False)
        calls=0
        def __call__(self,*a):
            self.calls+=1
            return {'choice_logits':torch.tensor([[.6,.4]]).log()}
    model=Model()
    def predict(*a,**kw):return [dict(choice_probabilities=[.6+error,.4-error],input_sha256='fixture')]
    monkeypatch.setattr(rec,'choice_predictions',predict)
    frame=pd.DataFrame([{**raw,'participant':str(i)} for i in range(3)])
    plan=json.loads((ROOT/'configs/person5/recovered_artifacts.json').read_text())['diagnostics']
    result=rec.diagnostics(model,Tokenizer(),[('test',0,'original_two_row'),('test',1,'original_two_row'),('test',2,'stratified')],
        {'test':frame},{'test':np.array([[.6,.4]]*3)},plan,'original','converted')
    assert result['passed_predeclared_tolerances']==(error==0.)
    assert model.calls==2 and result['entries'][2]['cpu_fp16_abs_delta'] is None


def test_committed_result_reconciliation_rejects_changed_metrics():
    import csv
    with (ROOT/'results_all.csv').open(encoding='utf-8') as f:
        row=next(r for r in csv.DictReader(f) if r['model']=='Model A (ModernBERT baseline)')
    metrics=dict(model='modelA_baseline',eval_set=row['eval_set'],
        **{k:float(row[k]) for k in ['accuracy','nll','brier']})
    assert rec.reconcile_metrics([metrics])[0]['passed']
    metrics['accuracy']+=.01
    with pytest.raises(ValueError,match='differs'):rec.reconcile_metrics([metrics])


def test_folds_reject_duplicate_and_overlap(raw):
    def frame(person):return pd.DataFrame([{**raw,'participant':person}])
    rows={'train':frame('train'),'es':frame('val'),'peterson_val':frame('val'),'peterson_test':frame('test'),
          'ruggeri_val':frame('rv'),'ruggeri_test':frame('rt'),'wulff_desc_val':frame('wv'),'wulff_desc_test':frame('wt')}
    hd.validate_folds(rows)
    rows['peterson_test']=frame('train')
    with pytest.raises(ValueError,match='overlap'):hd.validate_folds(rows)


def test_stratified_selection_is_deterministic_without_probabilities():
    f=pd.DataFrame([dict(experiment='e',participant=str(i),trial_index=i%9,
        tok_len=50+i*5,tok_len_cog=53+i*5) for i in range(40)])
    rows={n:f for n in ['peterson_test','peterson_val','ruggeri_test','wulff_desc_test']}
    policy=dict(initial_rows=2,selection_seed=20261124,additional_peterson=18,additional_per_other_set=2)
    a=hd.select_diagnostics(rows,policy)
    assert a==hd.select_diagnostics(rows,policy) and len(a)==26
    assert len({(n,i) for n,i,_ in a})==26
