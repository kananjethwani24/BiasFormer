"""M2 immediate-reward CPU contracts; random-fixture results are software-only."""
import copy
import gc
import json
import os
from pathlib import Path

import pandas as pd
import pytest
import torch

# Reuse the accepted M1 assets and model factory instead of duplicating them.
from test_two_variant_contract import (ROOT, BASE, DEMO, real, tokens, tiny_base,
    fixture_model, VARIANTS)
from biasformer.joint_data import JointCollator, choice_examples, read_jsonl, write_jsonl, render_example
from biasformer.joint_model import JointConfig, build_model, load_model, save_model
from biasformer.joint_training import (fit_reward_normalizer, predict_rows, sha256,
    metric_summary, train, prediction_record)
from biasformer.cached_training import encode_rows, records_from_features, train_cached
from biasformer.joint_smoke import fixture_parts
from biasformer.person3_bridge import RewardNormalizer, masked_reward_loss, ValueHead, get_adapter
from src.reward.value import regression_metrics, prediction_error


@pytest.fixture(scope='module')
def m2_evidence():
    records={}
    yield records
    if os.environ.get('BIASFORMER_M2_OUTPUT'):
        path=Path(os.environ['BIASFORMER_M2_OUTPUT'])/'reward_evidence.json'
        if path.exists():raise RuntimeError('Refusing to overwrite M2 evidence')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(records,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def synthetic_parts():
    parts,_=fixture_parts()
    for split,rows in parts.items():
        parts[split]=[r for r in rows if r['kind']=='choice']
        for i,r in enumerate(parts[split]):
            r.pop('modified_inputs',None)  # Feedback interventions are outside M2.
            r['inputs']['hist']=r['inputs']['hist'][-2:]
            r['inputs']['h_used']=len(r['inputs']['hist'])
            r['reward']=None if i==0 else float(i*2 if split=='train' else (10000 if split=='val' else -20000)+i)
    return parts


def raw_frame(history):
    return pd.DataFrame([dict(t,experiment=history['experiment'],participant=history['participant'],
        instruction=history['instruction']) for t in history['trials']])


def test_original_reward_implementations_reused():
    assert ValueHead.__module__=='src.reward.value'
    assert RewardNormalizer.__module__=='src.reward.value'
    assert masked_reward_loss.__module__=='src.reward.value'


@pytest.mark.parametrize('kind',['huber','mse'])
def test_masked_losses_reference_values_and_missing_gradients(kind):
    prediction=torch.tensor([0.,2.,float('nan')],requires_grad=True)
    target=torch.tensor([1.,-1.,float('nan')]);mask=torch.tensor([True,True,False])
    loss=masked_reward_loss(prediction,target,mask,kind=kind)
    assert loss.item()==pytest.approx(1.5 if kind=='huber' else 5.)
    loss.backward();assert prediction.grad[-1].item()==0
    empty=masked_reward_loss(prediction,target,torch.zeros(3,dtype=torch.bool),kind=kind)
    assert empty.item()==0 and torch.isfinite(empty)
    with pytest.raises(ValueError,match='finite'):
        masked_reward_loss(prediction,target,torch.ones(3,dtype=torch.bool),kind=kind)
    with pytest.raises(ValueError,match='aligned vectors'):
        masked_reward_loss(prediction[:,None],target,mask,kind=kind)


def test_normalizer_roundtrip_constant_missing_and_prediction_error():
    targets=torch.tensor([2.,4.,float('nan')]);mask=torch.tensor([True,True,False])
    norm=RewardNormalizer.fit(targets,mask)
    assert norm.mean==3 and norm.scale==1
    assert torch.equal(norm.decode(norm.encode(targets[:2])),targets[:2])
    assert torch.isfinite(RewardNormalizer.fit(torch.tensor([7.,7.])).encode(torch.tensor([7.])))
    observed=torch.tensor([2.,4.]);predicted=torch.tensor([3.,1.])
    assert prediction_error(observed,predicted).tolist()==[-1.,3.]
    metrics=regression_metrics(predicted,observed)
    assert metrics['mse']==5 and metrics['mae']==2
    with pytest.raises(ValueError):RewardNormalizer.fit(targets,torch.zeros(3,dtype=torch.bool))


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_reward_alignment_and_strict_formats_without_choice_contamination(real,tokens,cognitive,m2_evidence):
    tok=tokens['B' if cognitive else 'A'];checked=[]
    for h in real['raw_histories']:
        frame=raw_frame(h);rows=choice_examples(frame.sample(frac=1,random_state=42),'peterson',2,strict_rewards=True)
        source={int(r.trial_index):r for r in frame.itertuples()}
        for row in rows:
            raw=source[row['trial_index']];expected=get_adapter(row['experiment']).extract(raw.outcome)
            assert row['reward']==(expected.value if expected else None)
            assert row['inputs']['options'][row['choice']]==raw.current_decision
        row=next(r for r in rows if r['trial_index']==h['prediction_trial'])
        changed=frame.copy(deep=True);idx=changed.index[changed.trial_index==h['prediction_trial']][0]
        changed.at[idx,'outcome']='You receive -123 points by selecting this option. You would have received 999 points had you chosen the other option.'
        modified=next(r for r in choice_examples(changed,'peterson',2,strict_rewards=True) if r['trial_index']==h['prediction_trial'])
        assert modified['reward']==-123
        assert row['choice']==modified['choice'] and row['inputs']['options']==modified['inputs']['options']
        assert tok(render_example(row,cognitive))['input_ids']==tok(render_example(modified,cognitive))['input_ids']
        # Identical participant/trial identifiers in a different experiment cannot overwrite this target.
        other=frame.copy(deep=True);other['experiment']='unrelated/exp.csv';other['outcome']='You receive 999 points by selecting this option.'
        mixed=choice_examples(pd.concat([frame,other],ignore_index=True),'peterson',2,strict_rewards=True)
        assert [(r['sample_id'],r['reward']) for r in mixed]==[(r['sample_id'],r['reward']) for r in rows]
        blank=frame.copy(deep=True);blank.at[idx,'outcome']=''
        missing=next(r for r in choice_examples(blank,'peterson',2,strict_rewards=True) if r['trial_index']==h['prediction_trial'])
        assert missing['reward'] is None
        for unsupported in ('Score 17; hypothetical payoff 90','You would have received 999 points had you chosen the other option.',42):
            bad=frame.copy(deep=True);bad['outcome']=bad['outcome'].astype(object);bad.at[idx,'outcome']=unsupported
            with pytest.raises(ValueError,match='Unsupported reward format'):choice_examples(bad,'peterson',2,strict_rewards=True)
        duplicate=pd.concat([frame,frame.iloc[:1]],ignore_index=True)
        with pytest.raises(ValueError,match='Duplicate source reward'):choice_examples(duplicate,'peterson',2)
        checked.append(row['sample_id'])
    with pytest.raises(ValueError,match='No audited reward grammar'):get_adapter('unsupported/task.csv')
    adapter=get_adapter('peterson2021using/exp1.csv')
    with pytest.raises(ValueError,match='multiple experienced rewards'):
        adapter.extract('You receive 1 points by selecting this option. You receive 2 points by selecting this option.')
    m2_evidence['target_alignment_'+('B' if cognitive else 'A')]={'sample_ids':checked,'strict_unsupported_formats_rejected':True,'counterfactual_number_ignored':True,'choice_labels_and_action_order_unchanged':True,'mixed_experiment_collision_prevented':True}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_shared_reward_scalar_decode_exports_and_reload(tiny_base,real,cognitive,tmp_path,m2_evidence):
    tok,model=fixture_model(tiny_base,cognitive,'choice_reward');model.eval()
    normalization=fit_reward_normalizer(model,synthetic_parts())
    rows=copy.deepcopy(real['examples']);rows[0]['reward']=None
    provenance={'status':'UNTRAINED TINY FIXTURE; SOFTWARE ONLY','source_fixture_sha256':sha256(ROOT/'tests/fixtures/m1_real_inputs.json')}
    batch=JointCollator(tok,1024,cognitive)(rows)
    with torch.no_grad():out=model(batch['input_ids'],batch['attention_mask'])
    assert out['pooled'].shape==(5,32) and out['reward'].shape==(5,)
    assert model.reward_head.num_actions==1
    assert torch.equal(out['reward'],model.reward_head.selected(out['pooled']))
    records=predict_rows(model,tok,rows,2,provenance=provenance)
    features=encode_rows(model,tok,rows,2)
    cached=records_from_features(model,rows,features,provenance=provenance)
    for r,c in zip(records,cached):
        assert r['sample_id']==c['sample_id']
        assert r['reward_prediction']==pytest.approx(c['reward_prediction'],abs=2e-6) if r['kind']=='choice' else c['reward_prediction'] is None
    for i,r in enumerate(records):
        assert r['model_variant']==('B' if cognitive else 'A')
        assert r['provenance']==provenance and r['reward_head_status']=='untrained'
        if r['kind']=='choice':
            assert r['reward_prediction']==pytest.approx(float(out['reward'][i]*model.reward_scale+model.reward_mean),abs=2e-6)
        if r['reward'] is None:assert r['prediction_error'] is None and not r['reward_target_valid']
        else:assert r['prediction_error']==pytest.approx(r['reward']-r['reward_prediction'])
    assert metric_summary(records)['reward']['n']==sum(r['reward'] is not None for r in rows)
    path=tmp_path/'roundtrip';save_model(model,tok,path,{'status':'UNTRAINED TINY SOFTWARE FIXTURE','reward_normalization':normalization,'provenance':provenance})
    tok2,model2,metadata=load_model(path,expected_cognitive=cognitive)
    assert torch.equal(model.reward_mean,model2.reward_mean) and torch.equal(model.reward_scale,model2.reward_scale)
    assert torch.equal(model.reward_head.projection.weight,model2.reward_head.projection.weight)
    assert predict_rows(model2,tok2,rows,2,provenance=provenance)==records
    assert metadata['reward_normalization']==normalization
    # Stable keyed exports survive serialization and matching row/feature reordering.
    dest=tmp_path/'records.jsonl';write_jsonl(dest,records);assert read_jsonl(dest)==records
    order=list(reversed(range(len(rows))));reversed_records=records_from_features(model,[rows[i] for i in order],features[order],provenance=provenance)
    assert {r['sample_id']:r['reward_prediction'] for r in reversed_records}=={r['sample_id']:r['reward_prediction'] for r in cached}
    with pytest.raises(ValueError,match='align'):records_from_features(model,rows,features[:-1])
    # Invalid saved scale fails instead of producing invalid original-unit predictions.
    saved=torch.load(path/'joint.pt',weights_only=True);saved['state_dict']['reward_scale'].zero_();torch.save(saved,path/'joint.pt')
    with pytest.raises(ValueError,match='reward normalization'):load_model(path)
    m2_evidence['tiny_reward_'+('B' if cognitive else 'A')]={'status':'UNTRAINED RANDOM TINY MODERNBERT; SOFTWARE ONLY','pooled_shape':list(out['pooled'].shape),'reward_shape':list(out['reward'].shape),'reward_normalization':normalization,'original_unit_decode_verified':True,'prediction_error_sign':'observed minus predicted','save_reload_identical':True,'untrained_status_preserved':True}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_reward_only_gradient_and_disabled_adamw_immutability(tiny_base,real,cognitive):
    tok,model=fixture_model(tiny_base,cognitive,'choice_reward');model.eval()
    rows=copy.deepcopy(real['examples'][:3]);batch=JointCollator(tok,1024,cognitive)(rows)
    out=model(batch['input_ids'],batch['attention_mask']);out['pooled'].retain_grad()
    _,losses=model.objective(out,batch);losses['reward'].backward()
    assert out['pooled'].grad.abs().sum()>0
    assert model.reward_head.projection.weight.grad.abs().sum()>0
    assert model.choice_model.backbone.get_input_embeddings().weight.grad.abs().sum()>0
    assert model.choice_model.head[-1].weight.grad is None
    model.zero_grad(set_to_none=True)
    no_rewards={**batch,'reward_mask':torch.zeros_like(batch['reward_mask'])}
    out=model(batch['input_ids'],batch['attention_mask']);loss,_=model.objective(out,no_rewards);loss.backward()
    assert all(p.grad is None for p in model.reward_head.parameters())
    model.zero_grad(set_to_none=True);model.joint_config.reward_weight=0
    before=copy.deepcopy(model.reward_head.state_dict());mean=model.reward_mean.clone();scale=model.reward_scale.clone()
    fit_reward_normalizer(model,synthetic_parts())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.1)
    out=model(batch['input_ids'],batch['attention_mask']);loss,_=model.objective(out,batch);loss.backward()
    assert all(p.grad is None for p in model.reward_head.parameters())
    optimizer.step()
    assert all(torch.equal(before[k],v) for k,v in model.reward_head.state_dict().items())
    assert torch.equal(model.reward_mean,mean) and torch.equal(model.reward_scale,scale)


@pytest.mark.parametrize('cognitive',VARIANTS)
@pytest.mark.parametrize('cached',[False,True],ids=['joint_trainer','cached_trainer'])
@pytest.mark.parametrize('enabled',[False,True],ids=['reward_disabled','reward_enabled'])
def test_tiny_trainer_train_only_normalizer_and_task_metadata(tiny_base,cognitive,cached,enabled,tmp_path,m2_evidence):
    tok,model=fixture_model(tiny_base,cognitive,'choice_reward' if enabled else 'choice')
    parts=synthetic_parts();initial=copy.deepcopy(model.reward_head.state_dict())
    model.reward_mean.fill_(7);model.reward_scale.fill_(3)
    provenance={'status':'SYNTHETIC TINY SOFTWARE TEST ONLY','sha256':{s:__import__('hashlib').sha256(json.dumps(rs,sort_keys=True).encode()).hexdigest() for s,rs in parts.items()},'backbone_sha256':sha256(tiny_base/'model.safetensors')}
    dest=tmp_path/'run'
    if cached:train_cached(model,tok,parts,dest,provenance,epochs=1,patience=1)
    else:train(model,tok,parts,dest,epochs=1,batch_size=4,patience=1,freeze_encoder=True,provenance=provenance)
    _,restored,meta=load_model(dest/'best',expected_cognitive=cognitive)
    expected=RewardNormalizer.fit(torch.tensor([r['reward'] for r in parts['train'] if r['reward'] is not None]))
    assert ('reward' in restored.trained_tasks)==enabled
    if enabled:
        assert restored.reward_mean.item()==pytest.approx(expected.mean)
        assert restored.reward_scale.item()==pytest.approx(expected.scale)
        assert meta['reward_normalization']['fit_split']=='train' and meta['reward_normalization']['n_fit']==7
    else:
        assert restored.reward_mean.item()==7 and restored.reward_scale.item()==3
        assert meta['reward_normalization']['n_fit']==0
        assert all(torch.equal(initial[k],v) for k,v in restored.reward_head.state_dict().items())
    saved_stats=(restored.reward_mean.clone(),restored.reward_scale.clone())
    for split in ('val','test'):predict_rows(restored,tok,parts[split])
    assert torch.equal(saved_stats[0],restored.reward_mean) and torch.equal(saved_stats[1],restored.reward_scale)
    assert meta['provenance']==provenance
    if cached:
        export=read_jsonl(dest/'test_predictions.jsonl')
        assert all(r['provenance']['checkpoint_sha256']==sha256(dest/'best/joint.pt') for r in export)
    key=f"trainer_{'B' if cognitive else 'A'}_{'cached' if cached else 'joint'}_{'on' if enabled else 'off'}"
    m2_evidence[key]={'status':'ONE-EPOCH RANDOM TINY SOFTWARE TEST; NOT EXPERIMENT MATRIX','enabled':enabled,'trained_tasks':restored.trained_tasks,'normalization':meta['reward_normalization'],'heldout_extremes_do_not_refit':True,'provenance_preserved':True}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_existing_reward_capability_preserved_when_cached_objective_disabled(tiny_base,cognitive,tmp_path):
    tok,model=fixture_model(tiny_base,cognitive,'choice');model.trained_tasks=['reward']
    model.reward_mean.fill_(11);model.reward_scale.fill_(2)
    before=copy.deepcopy(model.reward_head.state_dict());parts=synthetic_parts()
    provenance={'status':'PREVIOUSLY MARKED TINY SOFTWARE FIXTURE','sha256':{s:s for s in parts},'backbone_sha256':'TINY_TEST_ONLY'}
    train_cached(model,tok,parts,tmp_path/'continued',provenance,epochs=1,patience=1)
    _,restored,_=load_model(tmp_path/'continued/best',expected_cognitive=cognitive)
    assert 'reward' in restored.trained_tasks
    assert restored.reward_mean.item()==11 and restored.reward_scale.item()==2
    assert all(torch.equal(before[k],v) for k,v in restored.reward_head.state_dict().items())


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_empty_train_rewards_never_borrow_heldout_targets(tiny_base,cognitive):
    _,model=fixture_model(tiny_base,cognitive,'choice_reward');parts=synthetic_parts()
    for r in parts['train']:r['reward']=None
    result=fit_reward_normalizer(model,parts)
    assert result['n_fit']==0 and result['fit_split'] is None
    assert model.reward_mean.item()==0 and model.reward_scale.item()==1


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_real_full_size_reward_attachment_and_saved_normalizer(real,cognitive,m2_evidence):
    from biasformer.integrate import load_parts
    torch.set_num_threads(2)
    if not (ROOT/'output/final/data/dataset.json').exists():pytest.skip('Local frozen real data unavailable')
    parts,manifest=load_parts(ROOT/'output/final/data')
    expected=RewardNormalizer.fit(torch.tensor([r['reward'] for r in parts['train'] if r['kind']=='choice' and r['reward'] is not None]))
    if cognitive:
        if not (DEMO/'joint.pt').exists():pytest.skip('Existing trained B demo unavailable')
        tok,model,metadata=load_model(DEMO,expected_cognitive=True)
        assert model.joint_config.max_history==2 and model.joint_config.max_length==1024 and metadata['freeze_encoder']
        assert 'reward' in model.trained_tasks
        assert model.reward_mean.item()==pytest.approx(expected.mean)
        assert model.reward_scale.item()==pytest.approx(expected.scale)
        source={'checkpoint_sha256':sha256(DEMO/'joint.pt'),'source_data_sha256':manifest['sha256'],'status':'EXISTING B FROZEN DEMO; SAVED CONFIGURATION'}
    else:
        if not (BASE/'model.safetensors').exists():pytest.skip('Pretrained A base unavailable')
        tok,model=build_model(JointConfig(model_name=str(BASE),cognitive=False,max_history=2),head_seed=137)
        fit_reward_normalizer(model,parts) # Statistics only; no head/encoder training.
        assert model.trained_tasks==[]
        source={'base_weight_sha256':sha256(BASE/'model.safetensors'),'source_data_sha256':manifest['sha256'],'status':'A PRETRAINED BASE + UNTRAINED REWARD HEAD; SOFTWARE ONLY'}
    rows=real['examples'][:2];model.eval();batch=JointCollator(tok,1024,cognitive)(rows)
    with torch.no_grad():out=model(batch['input_ids'],batch['attention_mask'])
    assert out['pooled'].shape==(2,768) and out['reward'].shape==(2,)
    assert model.reward_head.num_actions==1 and torch.isfinite(out['reward']).all()
    records=predict_rows(model,tok,rows,2,provenance=source)
    for i,r in enumerate(records):
        assert r['reward_prediction']==pytest.approx(float(out['reward'][i]*model.reward_scale+model.reward_mean),abs=2e-5)
        assert r['prediction_error']==pytest.approx(r['reward']-r['reward_prediction']) if r['reward'] is not None else r['prediction_error'] is None
        assert r['sample_id']==rows[i]['sample_id'] and r['provenance']==source
    m2_evidence['real_full_'+('B' if cognitive else 'A')]={'status':source['status'],'source_provenance':source,'sample_ids':[r['sample_id'] for r in records],'pooled_shape':list(out['pooled'].shape),'reward_shape':list(out['reward'].shape),'normalization':{'mean':model.reward_mean.item(),'scale':model.reward_scale.item()},'train_targets':sum(r['reward'] is not None for r in parts['train']),'heldout_refit':False,'performance_metrics_computed':False,'scalar_immediate_reward_only':True}
    del model;gc.collect()


def test_entire_frozen_reward_cohort_matches_source_feedback(m2_evidence):
    from biasformer.integrate import load_parts
    directory=ROOT/'output/final/data'
    if not (directory/'dataset.json').exists():pytest.skip('Frozen real data unavailable')
    parts,_=load_parts(directory)
    lookup={(h['experiment'],h['participant'],t['trial_index']):t for h in read_jsonl(directory/'participant_histories.jsonl') for t in h['trials']}
    counts={}
    for split,rows in parts.items():
        valid=missing=0
        for row in rows:
            if row['kind']!='choice':assert row['reward'] is None;continue
            t=lookup[(row['experiment'],row['participant'],row['trial_index'])]
            extracted=get_adapter(row['experiment']).extract(t['outcome'])
            assert row['reward']==(extracted.value if extracted else None)
            assert row['inputs']['options'][row['choice']]==t['current_decision']
            if extracted:valid+=1
            else:
                assert not str(t['outcome']).strip()
                missing+=1
        counts[split]={'valid_reward_targets':valid,'missing_empty_feedback':missing}
    m2_evidence['full_cohort_reward_alignment']=counts
