"""M4 software contracts only. No full-size training or research matrix execution."""
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_two_variant_contract import ROOT,real,tokens,tiny_base,fixture_model,VARIANTS
from biasformer.joint_data import JointCollator,validate_examples,read_jsonl
from biasformer.joint_model import load_model,save_model,JointConfig,variant_identity
from biasformer.joint_training import (predict_rows,validation_score,fit_reward_normalizer,
    step_preserving_masked_bias,training_contract,canonical_fingerprints,train,row_tasks,sha256)
from biasformer.cached_training import (encode_rows,records_from_features,train_cached,enabled_sampling_weights)

PROFILES=['choice','choice_reward','choice_bias','joint']


@pytest.fixture(scope='module')
def evidence():
    result={}
    yield result
    if os.environ.get('BIASFORMER_M4_OUTPUT'):
        path=Path(os.environ['BIASFORMER_M4_OUTPUT'])/'multitask_evidence.json'
        if path.exists():raise RuntimeError('Refusing to overwrite M4 evidence')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def software_parts(real):
    """Permitted real input texts; split identities/labels are software fixtures."""
    parts={}
    for split in ('train','val','test'):
        rows=copy.deepcopy(real['examples'])
        for r in rows:
            r.pop('modified_inputs',None)
            r['participant']='m4-software-'+split+'-'+r['participant']
            r['sample_id']=json.dumps([r['experiment'],r['participant'],r['trial_index'] if r['kind']=='choice' else 'assessment'])
        rows[0]['reward']=None
        # Independent missing targets, without changing scientific label definitions.
        rows[-2]['intensity']=[None]*4;rows[-1]['bias']=[None]*4
        parts[split]=rows
    validate_examples(parts)
    return parts


@pytest.mark.parametrize('cognitive',VARIANTS)
@pytest.mark.parametrize('profile',PROFILES)
def test_all_profiles_weighting_combined_gradients_and_live_cached(tiny_base,real,cognitive,profile,evidence):
    tok,model=fixture_model(tiny_base,cognitive,profile);model.eval()
    parts=software_parts(real);fit_reward_normalizer(model,parts)
    rows=copy.deepcopy(real['examples']);rows[0]['reward']=None
    rows[-2]['intensity']=[None]*4;rows[-1]['bias']=[None]*4
    batch=JointCollator(tok,1024,cognitive)(rows)
    assert batch['choice_mask'].tolist()==[True,True,True,False,False]
    assert not batch['cls_mask'][:3].any() and not batch['int_mask'][:3].any()
    assert not batch['cls_mask'][:,:2].any() and not batch['int_mask'][:,:2].any()
    out=model(batch['input_ids'],batch['attention_mask'])
    total,components=model.objective(out,batch)
    weights={'choice':1.,'reward':model.joint_config.reward_weight,'bias':model.joint_config.bias_weight,'intensity':model.joint_config.intensity_weight}
    expected=sum(weights[t]*components[t] for t in weights)
    assert torch.allclose(total,expected) and torch.isfinite(total)
    pooled=out['pooled'];embedding=model.choice_model.backbone.get_input_embeddings().weight
    combined=torch.autograd.grad(total,(pooled,embedding),retain_graph=True)
    summed=[torch.zeros_like(g) for g in combined]
    for task,w in weights.items():
        if w and components[task].requires_grad:
            gradients=torch.autograd.grad(w*components[task],(pooled,embedding),retain_graph=True)
            summed=[a+g for a,g in zip(summed,gradients)]
    assert all(torch.allclose(a,b,atol=2e-6,rtol=2e-4) for a,b in zip(combined,summed))
    # Masked placeholder corruption cannot change any supervised component.
    corrupted={k:v.clone() for k,v in batch.items()}
    corrupted['rewards'][~batch['reward_mask']]=float('nan')
    corrupted['choices'][~batch['choice_mask']]=999
    corrupted['cls_targets'][~batch['cls_mask']]=float('nan')
    corrupted['int_targets'][~batch['int_mask']]=999
    other,losses=model.objective(out,corrupted)
    assert torch.equal(total,other)
    assert all(torch.equal(components[t],losses[t]) for t in components)
    features=encode_rows(model,tok,rows,2)
    cached_out=model.from_pooled(features)
    cached_total,cached_components=model.objective(cached_out,batch)
    assert torch.allclose(total,cached_total,atol=2e-6,rtol=2e-5)
    assert all(torch.allclose(components[t],cached_components[t],atol=2e-6,rtol=2e-5) for t in components)
    live=predict_rows(model,tok,rows,2,provenance={'status':'UNTRAINED SOFTWARE ONLY'})
    cached=records_from_features(model,rows,features,provenance={'status':'UNTRAINED SOFTWARE ONLY'})
    for r,c,source in zip(live,cached,rows):
        assert r['sample_id']==c['sample_id']==source['sample_id']
        assert r['target_masks']['classification']==[v is not None for v in source['bias']]
        assert r['target_masks']['intensity']==[v is not None for v in source['intensity']]
        assert r['capabilities']['choice']=='untrained'
        assert r['capabilities']['bias:anchoring']=='unsupported'
        assert r['capabilities']['intensity:framing']=='unsupported'
        if r['reward'] is not None:assert r['prediction_error']==pytest.approx(r['reward']-r['reward_prediction'])
        if r['kind']=='choice':assert r['choice_probabilities']==pytest.approx(c['choice_probabilities'],abs=2e-6)
    evidence[f'objective_{"B" if cognitive else "A"}_{profile}']={'status':'RANDOM TINY SOFTWARE ONLY','sample_ids':[r['sample_id'] for r in rows],'input_order_sha256':hashlib.sha256(json.dumps([r['inputs'] for r in rows],sort_keys=True).encode()).hexdigest(),'legal_actions':[r['inputs']['options'] for r in rows],'feedback_weight':model.joint_config.feedback_weight,'weights':weights,'combined_gradients_equal_sum':True,'live_cached_objective_equal':True,'independent_masks_verified':True,'untrained_outputs_explicitly_marked':True}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_inactive_whole_heads_and_rows_with_adamw_momentum(tiny_base,real,cognitive):
    tok,model=fixture_model(tiny_base,cognitive,'joint');model.eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.1)
    batches=[JointCollator(tok,1024,cognitive)(real['examples']),
             JointCollator(tok,1024,cognitive)(real['examples'][-2:]),
             JointCollator(tok,1024,cognitive)(real['examples'][:1])]
    for n,batch in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        before={k:v.detach().clone() for k,v in model.named_parameters() if not k.startswith('choice_model.backbone.')}
        out=model(batch['input_ids'],batch['attention_mask']);loss,_=model.objective(out,batch);loss.backward()
        step_preserving_masked_bias(model,optimizer,batch)
        if n==1:
            assert all(torch.equal(before[k],v) for k,v in model.named_parameters() if k.startswith(('choice_model.head.','reward_head.')))
            assert all(p.grad is None for p in model.choice_model.head.parameters())
        if n==2:
            assert all(torch.equal(before[k],v) for k,v in model.named_parameters() if k.startswith('bias_head.'))
        for k,v in model.named_parameters():
            if k.startswith('bias_head.'):assert torch.equal(before[k][:2],v[:2])


@pytest.mark.parametrize('cognitive',VARIANTS)
@pytest.mark.parametrize('profile',PROFILES)
@pytest.mark.parametrize('cached',[False,True],ids=['live','cached'])
def test_profile_checkpoints_actual_counts_provenance_and_reload(tiny_base,real,cognitive,profile,cached,tmp_path,evidence):
    tok,model=fixture_model(tiny_base,cognitive,profile);parts=software_parts(real)
    source_hashes=canonical_fingerprints(parts)
    provenance={'status':'M4 RANDOM TINY SOFTWARE CHECK ONLY','sha256':source_hashes,
        'split_manifest_sha256':hashlib.sha256(json.dumps({s:[r['sample_id'] for r in rows] for s,rows in parts.items()},sort_keys=True).encode()).hexdigest(),
        'backbone_sha256':hashlib.sha256((tiny_base/'model.safetensors').read_bytes()).hexdigest(),
        'fixture_sha256':sha256(ROOT/'tests/fixtures/m1_real_inputs.json'),'head_seed':137}
    destination=tmp_path/'new_run'
    # Keep all original capabilities if supplied; this fixture starts untrained.
    if cached:train_cached(model,tok,parts,destination,provenance,epochs=1,patience=1)
    else:train(model,tok,parts,destination,epochs=1,batch_size=5,patience=1,freeze_encoder=True,provenance=provenance)
    tok2,restored,metadata=load_model(destination/'best',expected_cognitive=cognitive)
    assert vars(restored.joint_config)==vars(model.joint_config)
    assert metadata['provenance']==provenance and metadata['seed']==42 and metadata['best_epoch']==1
    assert metadata['training_contract']['canonical_data_sha256']==source_hashes
    assert metadata['training_contract']['objective_weights']['feedback']==0
    assert metadata['selection_contract']['improvement_threshold']==(1e-5 if cached else 0.)
    assert metadata['sampling']['eligible_rows']==(5 if profile in ('choice_bias','joint') else 3)
    actual=metadata['actual_supervision']
    assert set(restored.trained_tasks)==set(actual)
    assert all(t in set().union(*(row_tasks(model,r) for r in parts['train'])) for t in actual)
    assert all(x['optimizer_updates']>0 and x['unique_samples']<=x['optimized_sample_draws'] and x['unique_participants']<=x['unique_samples'] for x in actual.values())
    assert restored.reward_mean.item()==model.reward_mean.item() and restored.reward_scale.item()==model.reward_scale.item()
    if not cached:
        wanted=set().union(*(row_tasks(model,r) for r in parts['train']))
        assert set(restored.trained_tasks)==wanted
    identity=variant_identity(restored,tok2)
    assert identity['variant']==('B' if cognitive else 'A')
    assert predict_rows(model,tok,parts['test'],5)==predict_rows(restored,tok2,parts['test'],5)
    with pytest.raises(ValueError,match='requested variant'):load_model(destination/'best',expected_cognitive=not cognitive)
    # New writers must never overwrite an existing run.
    if cached:
        with pytest.raises(ValueError,match='cannot be overwritten'):train_cached(model,tok,parts,destination,provenance,epochs=1)
    else:
        with pytest.raises(ValueError,match='new or empty'):train(model,tok,parts,destination,epochs=1)
    key=f'checkpoint_{"B" if cognitive else "A"}_{profile}_{"cached" if cached else "live"}'
    evidence[key]={'status':'ONE-EPOCH FROZEN TINY SOFTWARE TEST; NOT A RESEARCH RUN','identity':identity,'actual_supervision':actual,'trained_tasks':restored.trained_tasks,'sampling':metadata['sampling'],'optimizer':metadata['optimizer'],'selection_contract':metadata['selection_contract'],'source_provenance_verified':True,'independent_checkpoint_reload_identical':True,'cross_variant_rejected':True}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_unsampled_choice_reward_never_premarked_and_prior_flags_retained(tiny_base,real,cognitive,tmp_path,monkeypatch):
    tok,model=fixture_model(tiny_base,cognitive,'joint');parts=software_parts(real)
    model.trained_tasks=['intensity:overconfidence']
    monkeypatch.setattr(torch,'multinomial',lambda weights,n,replacement,generator:torch.full((n,),3,dtype=torch.long))
    provenance={'status':'TINY CAPABILITY OMISSION CHECK','sha256':canonical_fingerprints(parts),'backbone_sha256':'SOFTWARE_ONLY'}
    train_cached(model,tok,parts,tmp_path/'omission',provenance,epochs=1,patience=1)
    _,restored,meta=load_model(tmp_path/'omission/best',expected_cognitive=cognitive)
    assert set(restored.trained_tasks)=={'intensity:overconfidence','bias:confirmation'}
    assert set(meta['actual_supervision'])=={'bias:confirmation'}


def test_repeated_draws_not_new_participants_and_validation_formula(tiny_base,real,evidence):
    from biasformer.joint_training import record_supervision,supervision_summary
    tok,model=fixture_model(tiny_base,True,'joint')
    progress={};row=real['examples'][1]
    record_supervision(model,[row,row,row],progress);record_supervision(model,[row],progress)
    summary=supervision_summary(progress)
    assert summary['choice']['optimized_sample_draws']==4
    assert summary['choice']['unique_samples']==summary['choice']['unique_participants']==1
    assert summary['choice']['optimizer_updates']==2
    record={'choice':1,'choice_probabilities':[.25,.75],'reward':5.,'reward_prediction':3.,'bias':[None,None,1,None],
        'bias_probabilities':[.1,.1,.8,.1],'intensity':[None,None,4,None],'intensity_prediction':[0,0,2,0]}
    model.reward_scale.fill_(2.)
    expected=-__import__('math').log(.75)+.5-__import__('math').log(.8)+.5*.5
    assert validation_score(model,[record])==pytest.approx(expected)
    evidence['repeated_draws']={'draws':4,'unique_samples':1,'unique_participants':1,'updates':2}
    evidence['selection_formula']={'same_shared_function':True,'includes_intensity_mae_divided_by_4_not_training_ordinal_bce':True,'live_threshold':0.,'cached_threshold':1e-5,'research_selection_not_chosen':True}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_cache_rejects_row_order_or_tokenizer_identity_change(tiny_base,real,cognitive,tmp_path):
    tok,model=fixture_model(tiny_base,cognitive,'joint');parts=software_parts(real)
    provenance={'status':'TINY CACHE REJECTION ONLY','sha256':{s:s for s in parts},'backbone_sha256':'DECLARED_TINY'}
    train_cached(model,tok,parts,tmp_path/'source',provenance,epochs=1,patience=1)
    import shutil
    tampered=tmp_path/'tampered';tampered.mkdir()
    shutil.copyfile(tmp_path/'source/frozen_features.pt',tampered/'frozen_features.pt')
    parts['train'].reverse()
    with pytest.raises(ValueError,match='identity differs'):train_cached(model,tok,parts,tampered,provenance,epochs=1)
    parts['train'].reverse()
    from tokenizers import Tokenizer
    altered=copy.deepcopy(tok)
    serialized=json.loads(tok.backend_tokenizer.to_str())
    vocab=serialized['model']['vocab'];ordinary=[k for k in vocab if k not in tok.all_special_tokens][:2]
    vocab[ordinary[0]],vocab[ordinary[1]]=vocab[ordinary[1]],vocab[ordinary[0]]
    altered._tokenizer=Tokenizer.from_str(json.dumps(serialized))
    with pytest.raises(ValueError,match='identity differs'):train_cached(model,altered,parts,tampered,provenance,epochs=1)


def test_all_frozen_cohort_profile_counts_and_invariant_population(evidence):
    from biasformer.integrate import load_parts
    path=ROOT/'output/final/data'
    if not path.exists():pytest.skip('Frozen real-data cohort unavailable')
    parts,manifest=load_parts(path);matrix=json.loads((ROOT/'configs/person5/experiment_matrix.json').read_text())
    common=canonical_fingerprints(parts);records={}
    for variant in ('A','B'):
        for profile,w in matrix['profiles'].items():
            model=SimpleNamespace(joint_config=JointConfig(cognitive=variant=='B',max_history=2,**w))
            contract=training_contract(model,parts,42,'READ_ONLY_REAL_COHORT_AUDIT')
            assert contract['canonical_data_sha256']==common
            assert contract['splits']['train']['eligible_records']==(667 if profile in ('choice_bias','joint') else 384)
            weights,groups=enabled_sampling_weights(model,parts['train'])
            assert int((weights>0).sum())==contract['splits']['train']['eligible_records']
            for group in set(groups)-{None}:assert weights[[i for i,g in enumerate(groups) if g==group]].sum()==pytest.approx(1.)
            records[f'{variant}_{profile}']=contract['splits']
    evidence['real_cohort_profiles']={'status':'READ-ONLY eligibility/identity audit; no research runs','source_fingerprints':manifest['sha256'],'canonical_data_sha256':common,'profiles':records,'split_manifest_sha256':sha256(path/'split_manifest.json')}
