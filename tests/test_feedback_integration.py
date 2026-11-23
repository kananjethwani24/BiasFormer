"""M5 evaluation-only CPU contracts; no new optimizer or feedback-training run."""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from test_two_variant_contract import ROOT,DEMO,real,tokens,tiny_base,fixture_model,VARIANTS
from biasformer.joint_smoke import fixture_parts
from biasformer.joint_data import choice_examples,validate_examples,read_jsonl,write_jsonl
from biasformer.joint_adapter import SharedPredictor,context_example
from biasformer.joint_model import save_model,load_model
from biasformer.joint_training import sha256,predict_rows
from biasformer.feedback_evaluation import (build_cohort,validate_cohort,export_cohort,evaluate_cohort,
    fingerprint,history_objects)
from biasformer.joint_evaluation import (chronological_baselines,classical_baselines,behavioral_contract,
    sessions,semantic_action)
from biasformer.person3_bridge import get_adapter,PERSON3_ROOT
from src.feedback.pairs import make_pair
from src.feedback.inference import evaluate_pairs,ChoiceBatch
from src.feedback.feedback_metrics import js_divergence,feedback_metrics,probabilities
from src.feedback.analysis import prediction_error_sensitivity
from src.data import load_split_manifest

EXP='peterson2021using/exp1.csv'


@pytest.fixture(scope='module')
def evidence():
    result={}
    yield result
    if os.environ.get('BIASFORMER_M5_OUTPUT'):
        p=Path(os.environ['BIASFORMER_M5_OUTPUT'])/'feedback_evidence.json'
        if p.exists():raise RuntimeError('Refusing to overwrite M5 evidence')
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def software_source():
    parts,histories=fixture_parts()
    for split,rows in parts.items():
        choices=[]
        for h in histories:
            if '-'+split+'-' not in h['participant']:continue
            frame=pd.DataFrame([dict(t,experiment=h['experiment'],participant=h['participant'],instruction=h['instruction']) for t in h['trials']])
            choices.extend(choice_examples(frame,'peterson',max_history=2,feedback_mask=True))
        parts[split]=choices+[r for r in rows if r['kind']=='assessment']
    return parts,histories,validate_examples(parts)


def seal(cohort):
    cohort['cohort_sha256']=fingerprint({k:v for k,v in cohort.items() if k!='cohort_sha256'})
    return cohort


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_same_pairs_contexts_tokens_controls_and_prediction_alignment(tiny_base,tokens,cognitive,evidence):
    parts,histories,assignments=software_source()
    cohort=build_cohort(parts,histories,assignments,'test',EXP,2,{'status':'SYNTHETIC SOFTWARE FIXTURE'})
    pairs=validate_cohort(cohort,histories,assignments)
    assert len(pairs)==6 and len(cohort['exclusions'])==2
    for pair in pairs:
        pair.validate(get_adapter(EXP))
        assert pair.original.prediction_trial>pair.source_trial_id
        assert pair.original.options==tuple(sorted(pair.original.options))
        a,b=context_example(pair.original)['inputs'],context_example(pair.modified)['inputs']
        assert all(a[k]==b[k] for k in a if k!='hist')
        assert a['hist'][:-1]==b['hist'][:-1] and a['hist'][-1][:3]==b['hist'][-1][:3]
        assert a['hist'][-1][3]!=b['hist'][-1][3]
    tok,model=fixture_model(tiny_base,cognitive,'joint')
    assert model.joint_config.feedback_weight==0 and not model.trained_tasks
    default=SharedPredictor(tok,model,'UNTRAINED_TINY_DEFAULT_REJECTION')
    with pytest.raises(ValueError,match='no trained choice'):default.predict([pairs[0].original],[pairs[0].pair_id],pairs[0].original.options)
    predictor=SharedPredictor(tok,model,'EXPLICIT_UNTRAINED_TINY_'+('B' if cognitive else 'A'),allow_untrained=True)
    result=evaluate_cohort(cohort,histories,assignments,predictor,batch_size=2)
    assert result['no_intervention_control']['passed'] and result['no_intervention_control']['max_probability_delta']==0
    assert result['js_log_base']==2 and result['n']==6
    assert result['prediction_error_sensitivity']['status']=='insufficient_samples'
    assert result['directional_sensitivity']['status']=='not_assessable'
    for r in result['records']:
        assert r['original_token_ids']!=r['modified_token_ids'] and r['original_tokens_sha256']!=r['modified_tokens_sha256']
        assert r['model_variant']==('B' if cognitive else 'A')
        assert r['choice_capability']=='untrained_software_fixture'
        assert r['cohort_sha256']==cohort['cohort_sha256']
        position=r['action_labels'].index(r['target_action'])
        assert r['chosen_probability_delta']==pytest.approx(r['modified_probabilities'][position]-r['original_probabilities'][position])
        assert 0<=r['js']<=1+1e-6
    evidence['variant_'+('B' if cognitive else 'A')]={'status':'UNTRAINED TINY SOFTWARE ONLY','cohort_sha256':cohort['cohort_sha256'],'pair_ids':[p.pair_id for p in pairs],'n':6,'sorted_actions':True,'single_source_intervention':True,'token_intervention_visible':True,'repeated_input_max_delta':0,'identity':result['model_identity'],'feedback_training_weight':0,'directional_metric':'not_assessable'}


@pytest.mark.parametrize('mutation',['fingerprint','duplicate','missing','wrong_pair_id','action_order','current_outcome','split','source_changed'])
def test_invalid_manifests_fail_closed(mutation):
    parts,histories,assignments=software_source();cohort=build_cohort(parts,histories,assignments,'test',EXP,2)
    if mutation=='fingerprint':cohort['split']='val'
    elif mutation=='duplicate':cohort['pairs'].append(copy.deepcopy(cohort['pairs'][0]));seal(cohort)
    elif mutation=='missing':cohort['pairs'].pop();seal(cohort)
    elif mutation=='wrong_pair_id':cohort['pairs'][0]['pair_id']='OTHER';seal(cohort)
    elif mutation=='action_order':cohort['pairs'][0]['action_labels'].reverse();seal(cohort)
    elif mutation=='current_outcome':cohort['pairs'][0]['modified_inputs']['state']='forbidden changed state';seal(cohort)
    elif mutation=='split':assignments={**assignments,(EXP,cohort['pairs'][0]['participant']):'val'}
    else:histories=copy.deepcopy(histories);histories[0]['trials'][0]['outcome']='source altered'
    with pytest.raises(ValueError):validate_cohort(cohort,histories,assignments)


def test_pair_validation_current_future_and_id_failures(tiny_base):
    parts,histories,assignments=software_source();cohort=build_cohort(parts,histories,assignments,'test',EXP,2)
    pairs=validate_cohort(cohort,histories,assignments);pair=pairs[0];adapter=get_adapter(EXP)
    h=next(h for h in history_objects(histories) if h.key==(pair.original.experiment,pair.original.participant))
    pos=next(i for i,t in enumerate(h.trials) if t.index==pair.original.prediction_trial)
    altered=replace(h,trials=tuple(replace(t,outcome='FORBIDDEN CURRENT/FUTURE REWARD',
        state='FUTURE STATE' if t.index>pair.original.prediction_trial else t.state)
        if t.index>=pair.original.prediction_trial else t for t in h.trials))
    independent=make_pair(altered,pos,adapter,max_history=2)
    assert independent.original==pair.original and independent.modified==pair.modified
    with pytest.raises(ValueError):replace(pair,source_trial_id=pair.original.prediction_trial).validate(adapter)
    with pytest.raises(ValueError):replace(pair,modified=replace(pair.modified,state='changed state')).validate(adapter)
    with pytest.raises(ValueError):replace(pair,modified=replace(pair.modified,history=pair.modified.history+pair.modified.history)).validate(adapter)
    tok,model=fixture_model(tiny_base,False,'joint');predictor=SharedPredictor(tok,model,'UNTRAINED_TEST',allow_untrained=True)
    with pytest.raises(ValueError,match='Duplicate pair'):evaluate_pairs([pair,pair],predictor,adapter,'TEST',synthetic=True)
    with pytest.raises(ValueError,match='do not match'):predictor.predict([pair.original,pair.original],['same','same'],pair.original.options)
    class Mismatch:
        def predict(self,contexts,ids,labels):return ChoiceBatch(['mismatch']*len(ids),labels,torch.tensor([[.5,.5]]*len(ids)))
    with pytest.raises(ValueError,match='alignment'):evaluate_pairs([pair],Mismatch(),adapter,'TEST')
    class Drifting:
        n=0
        def predict(self,contexts,ids,labels):
            self.n+=1;return ChoiceBatch(ids,labels,torch.tensor([[.5+.1*(self.n%2),.5-.1*(self.n%2)]]*len(ids)))
    with pytest.raises(ValueError,match='control failed'):evaluate_pairs([pair],Drifting(),adapter,'TEST')
    with pytest.raises(ValueError,match='Nonempty'):evaluate_pairs([],predictor,adapter,'TEST')


def test_metrics_reference_base_ranges_signs_and_invalid_distributions(evidence):
    p=torch.tensor([[1.,0.],[.25,.75]],dtype=torch.float64);q=torch.tensor([[0.,1.],[.75,.25]],dtype=torch.float64)
    assert torch.equal(js_divergence(p,p),torch.zeros(2,dtype=torch.float64))
    assert js_divergence(p,q)[0].item()==pytest.approx(1)
    assert js_divergence(p,q,base=__import__('math').e)[0].item()==pytest.approx(__import__('math').log(2))
    m=feedback_metrics(p,q,torch.tensor([0,1]));assert m['chosen_probability_delta'].tolist()==[-1.,-.5]
    assert feedback_metrics(p,q,torch.tensor([1,0]))['chosen_probability_delta'].tolist()==[1.,.5]
    for value in (torch.tensor([[.2,.2]]),torch.tensor([[-.1,1.1]]),torch.tensor([[float('nan'),.5]])):
        with pytest.raises(ValueError):probabilities(value)
    for base in (0,1,float('nan')):
        with pytest.raises(ValueError):js_divergence(p,q,base)
    with pytest.raises(ValueError):feedback_metrics(p,q,torch.tensor([2,0]))
    evidence['reference_metrics']={'log_base':2,'identical_js':0,'disjoint_js':1,'signed_delta':'modified minus original, same ordered action','nonzero_js_is_not_improvement':True}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_person3_and_shared_cli_same_declared_cohort(tiny_base,cognitive,tmp_path,evidence):
    parts,histories,assignments=software_source();data=tmp_path/'data';data.mkdir()
    for split,rows in parts.items():write_jsonl(data/f'{split}.jsonl',rows)
    write_jsonl(data/'participant_histories.jsonl',histories)
    (data/'split_manifest.json').write_text(json.dumps([dict(experiment=e,participant=p,split=s) for (e,p),s in assignments.items()]))
    source={'max_history':2,'sha256':{s:sha256(data/f'{s}.jsonl') for s in parts},'aux_sha256':{n:sha256(data/n) for n in ('participant_histories.jsonl','split_manifest.json')}}
    (data/'dataset.json').write_text(json.dumps(source))
    tok,model=fixture_model(tiny_base,cognitive,'joint');checkpoint=tmp_path/'checkpoint'
    save_model(model,tok,checkpoint,{'status':'UNTRAINED TINY SOFTWARE ONLY','provenance':source})
    cohort=build_cohort(parts,histories,assignments,'test',EXP,2,source)
    manifest=tmp_path/'declared.json';export_cohort(cohort,manifest)
    from biasformer.integrate import run_feedback
    shared=tmp_path/'shared.json'
    run_feedback(SimpleNamespace(data=str(data),checkpoint=str(checkpoint),device='cpu',out=str(shared),
        experiment=EXP,split='test',batch_size=2,cohort=str(manifest),software_only=True))
    shared_result=json.loads(shared.read_text());shared_records=read_jsonl(shared.with_suffix('.records.jsonl'))
    assert shared_result['n']==6 and {r['pair_id'] for r in shared_records}=={r['pair_id'] for r in cohort['pairs']}
    config=tmp_path/'config.json';config.write_text(json.dumps({'js_log_base':2}))
    original=tmp_path/'person3.json'
    env={**os.environ,'PYTHONPATH':str(ROOT)+os.pathsep+PERSON3_ROOT,'BIASFORMER_CHECKPOINT':str(checkpoint),
        'BIASFORMER_SOFTWARE_ONLY':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    command=[sys.executable,str(ROOT/'person3/evaluate_feedback.py'),'--histories',str(data/'participant_histories.jsonl'),
        '--pairs',str(manifest.with_suffix('.person3_pairs.jsonl')),'--experiment',EXP,'--predictor','biasformer.joint_adapter:load_software_predictor',
        '--model-id',sha256(checkpoint/'joint.pt'),'--out',str(original),'--manifest',str(data/'split_manifest.json'),
        '--config',str(config),'--synthetic','--batch-size','2']
    completed=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=120)
    assert completed.returncode==0,completed.stderr
    original_result=json.loads(original.read_text());original_records=read_jsonl(original.with_suffix('.records.jsonl'))
    assert original_result['n']==shared_result['n'] and original_result['micro']==pytest.approx(shared_result['micro'],abs=2e-6)
    assert {r['pair_id'] for r in original_records}=={r['pair_id'] for r in shared_records}
    # Guard rejects reuse before attempting inference.
    again=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    assert again.returncode!=0 and 'already exist' in again.stderr
    with pytest.raises(ValueError,match='already exists'):run_feedback(SimpleNamespace(data=str(data),checkpoint=str(checkpoint),device='cpu',out=str(shared),experiment=EXP,split='test',batch_size=2,cohort=str(manifest),software_only=True))
    evidence['cli_'+('B' if cognitive else 'A')]={'status':'UNTRAINED TINY SOFTWARE ONLY','shared_pairs':6,'person3_pairs':6,'exact_pair_ids_equal':True,'micro_metrics_equal':True,'checkpoint_sha256':sha256(checkpoint/'joint.pt'),'overwrite_rejected':True}


def test_chronological_sparse_target_baselines_and_causality(evidence):
    parts,histories,assignments=software_source()
    sparse={s:[r for r in rows if r['kind']=='choice' and r['trial_index']==3] for s,rows in parts.items()}
    reports,records=chronological_baselines(sparse,histories,assignments,{'status':'SYNTHETIC REPLAY FIXTURE'})
    legacy,legacy_predictions=classical_baselines(sparse)
    assert reports[EXP]['replay_counts']['test']==8 and len(sparse['test'])==2
    assert reports[EXP]['q_fit']['n']==8 and legacy[EXP]['q_fit']['n']==2
    assert [r['choice_probabilities'] for r in records[f'{EXP}:test:q_learning_rw']] != [r['choice_probabilities'] for r in legacy_predictions[f'{EXP}:test:q_learning_rw']]
    assert 'win_stay_lose_shift' in reports[EXP]['splits']['test']
    for key,rs in records.items():
        split=key.rsplit(':',2)[1]
        assert {r['sample_id'] for r in rs}=={r['sample_id'] for r in sparse[split]}
        assert all(r['provenance']['scored_target_ids_sha256'] for r in rs)
    # Changing the scored decision's own/future feedback cannot change its pre-decision baseline.
    altered=copy.deepcopy(histories)
    for h in altered:
        if '-test-' in h['participant']:h['trials'][-1]['outcome']='You receive 99999 points by selecting this option.'
    changed=copy.deepcopy(sparse)
    for r in changed['test']:r['reward']=99999.
    _,after=chronological_baselines(changed,altered,assignments)
    before=records[f'{EXP}:test:q_learning_rw'];later=after[f'{EXP}:test:q_learning_rw']
    assert [r['choice_probabilities'] for r in before]==[r['choice_probabilities'] for r in later]
    from src.reward.baselines import rescorla_wagner,q_learning
    assert rescorla_wagner is q_learning
    evidence['chronological_baselines']={'source_test_trials_replayed':8,'scored_test_targets':2,'training_decisions_full':8,'legacy_sampled_training_decisions':2,'target_or_future_reward_invariant':True,'Q_RW_one_shared_update':True,'wsls':'reward >0 stay meaning; <0 shift; missing/zero or unavailable meaning uniform'}


def test_behavioral_rules_key_changes_and_adjacent_error_joins(evidence):
    parts,histories,assignments=software_source();rows=parts['test']
    predictions=[]
    for r in rows:
        if r['kind']=='choice':predictions.append({**r,'input_sha256':__import__('hashlib').sha256(json.dumps(r['inputs'],sort_keys=True).encode()).hexdigest(),'choice_probabilities':[.4,.6]})
    report=behavioral_contract(rows,predictions,histories)
    assert report['reversal_adaptation']['status']=='not_assessable'
    assert report['prediction_error_sensitivity']['status']=='insufficient_samples'
    # Reference signs and explicit source joins, in deliberately permuted row order.
    errors=[dict(experiment=EXP,participant='p',trial_id=i,prediction_error=float(i+1)) for i in range(3)]
    changes=[dict(experiment=EXP,participant='p',source_trial_id=i,prediction_trial_id=i+1,change=float(i+1)) for i in reversed(range(3))]
    pe=prediction_error_sensitivity(errors,changes);assert pe['n']==3 and pe['pearson']==pytest.approx(1.)
    with pytest.raises(ValueError,match='Duplicate prediction error'):prediction_error_sensitivity(errors+errors[:1],changes)
    with pytest.raises(ValueError,match='Duplicate subsequent'):prediction_error_sensitivity(errors,changes+changes[:1])
    with pytest.raises(ValueError,match=r't -> t\+1'):prediction_error_sensitivity(errors,[{**changes[0],'prediction_trial_id':99}])
    bad=copy.deepcopy(predictions);bad[0]['participant']='wrong'
    with pytest.raises(ValueError,match='identity'):behavioral_contract(rows,bad,histories)
    with pytest.raises(ValueError,match='exact target'):behavioral_contract(rows,predictions[:-1],histories)
    evidence['behavioral_contract']={'adjacent_source_join_test_n':3,'permuted_keyed_join_verified':True,'reversal_annotations':'absent; unavailable','real_prediction_error_sensitivity':'not inferred from synthetic joins'}


@pytest.mark.parametrize('reward',[1.,-1.,0.,None],ids=['win','loss','zero','missing'])
def test_reward_sign_semantic_stay_shift_with_changed_keys(reward):
    original='Option A delivers 2 points. Option B delivers 1 point.'
    changed='Option X delivers 2 points. Option Y delivers 1 point.'
    history=dict(experiment=EXP,participant='semantic',instruction='Choose. '+original,trials=[
        dict(trial_index=0,state=original,options=['A','B'],current_decision='A',
             outcome='' if reward is None else f'You receive {reward} points by selecting this option.'),
        dict(trial_index=1,state=changed,options=['X','Y'],current_decision='X',outcome='')])
    frame=pd.DataFrame([dict(t,experiment=EXP,participant='semantic',instruction=history['instruction']) for t in history['trials']])
    row=choice_examples(frame,'peterson',2)[1]
    from biasformer.joint_evaluation import previous_position
    assert previous_position(row)==0 and previous_position(row,by_key=True) is None
    prediction={**row,'choice_probabilities':[.8,.2],
        'input_sha256':__import__('hashlib').sha256(json.dumps(row['inputs'],sort_keys=True).encode()).hexdigest()}
    result=behavioral_contract([row],[prediction],[history])
    if reward is None or reward==0:assert result['conditions']=={}
    else:
        condition='positive_reward_stay' if reward>0 else 'negative_reward_shift'
        value=result['conditions'][EXP][condition]
        assert value['n']==1 and value['observed']==(1 if reward>0 else 0)
        assert value['predicted']==pytest.approx(.8 if reward>0 else .2)


def test_real_cohort_exact_historical_73_pairs_and_insufficient_error_joins(tokens,evidence):
    data=ROOT/'output/final/data'
    if not data.exists():pytest.skip('Frozen real cohort unavailable')
    from biasformer.integrate import load_parts
    parts,source=load_parts(data);histories=read_jsonl(data/'participant_histories.jsonl');assignments=load_split_manifest(data/'split_manifest.json')
    cohort=build_cohort(parts,histories,assignments,'test',EXP,2,source)
    pairs=validate_cohort(cohort,histories,assignments);assert len(pairs)==73 and len(cohort['declared_target_ids'])==96
    previous=json.loads((ROOT/'reports/final/feedback_pairs.json').read_text())
    key=lambda r:(r['experiment'],r['participant'],r['source_trial_id'],r['prediction_trial_id'])
    assert {key(r) for r in previous}=={key(r) for r in cohort['pairs']}
    for variant,tok in tokens.items():
        from biasformer.joint_data import render_example
        for pair in pairs:
            before=tok(render_example(context_example(pair.original),variant=='B'))['input_ids']
            after=tok(render_example(context_example(pair.modified),variant=='B'))['input_ids']
            assert before!=after
    recorded=read_jsonl(ROOT/'output/final/run/test_predictions.jsonl')
    errors=[dict(experiment=r['experiment'],participant=r['participant'],trial_id=r['trial_index'],prediction_error=r['reward']-r['reward_prediction'])
        for r in recorded if r['reward'] is not None]
    pe=prediction_error_sensitivity(errors,previous);assert pe['n']==0 and pe['status']=='insufficient_samples'
    behavior=behavioral_contract(parts['test'],recorded,histories,error_rows=errors,feedback_rows=previous)
    assert behavior['prediction_error_sensitivity']['n']==0
    evidence['real_cohort']={'pairs':73,'declared_targets':96,'exclusions':len(cohort['exclusions']),'historical_target_set_equal':True,'all_interventions_visible_in_A_B':True,'source_error_join':pe,'cohort_sha256':cohort['cohort_sha256'],'historical_results_overwritten':False,'behavior_source_joins_verified':True,'behavior_source_exclusions':behavior['exclusions'],'reward_sign_eligible_counts':{e:{c:v['n'] for c,v in conditions.items()} for e,conditions in behavior['conditions'].items()}}


def test_real_frozen_B_small_subset_matches_packaged_predictions(evidence):
    if not (DEMO/'joint.pt').exists():pytest.skip('Original B demo unavailable')
    from biasformer.integrate import load_parts
    data=ROOT/'output/final/data';parts,source=load_parts(data);histories=read_jsonl(data/'participant_histories.jsonl');assignments=load_split_manifest(data/'split_manifest.json')
    cohort=build_cohort(parts,histories,assignments,'test',EXP,2,source)
    selected=copy.deepcopy(cohort);selected['mode']='selected_targets';selected['pairs']=selected['pairs'][:2]
    selected['declared_target_ids']=[r['sample_id'] for r in selected['pairs']];selected['exclusions']=[];seal(selected)
    predictor=SharedPredictor.load(DEMO,'cpu');assert predictor.model.joint_config.max_history==2 and predictor.metadata['freeze_encoder']
    result=evaluate_cohort(selected,histories,assignments,predictor,batch_size=2)
    old={r['sample_id']:r for r in json.loads((ROOT/'reports/final/feedback_pairs.json').read_text())}
    for r in result['records']:
        assert r['original_probabilities']==pytest.approx(old[r['sample_id']]['original_probabilities'],abs=2e-5)
        assert r['modified_probabilities']==pytest.approx(old[r['sample_id']]['masked_probabilities'],abs=2e-5)
        assert r['choice_capability']=='trained'
    assert result['no_intervention_control']['max_probability_delta']==0
    evidence['real_B_subset']={'n':2,'checkpoint_sha256':predictor.encoder_id,'cohort_sha256':selected['cohort_sha256'],'saved_history':2,'frozen_encoder':True,'packaged_probability_agreement':True,'identical_input_max_delta':0,'scope':'Small diagnostic; not a new performance or 73-pair reevaluation'}
