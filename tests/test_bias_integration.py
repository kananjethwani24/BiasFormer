"""M3 CPU bias contracts: tiny/random outputs are software-only, never performance."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from test_two_variant_contract import ROOT,BASE,DEMO,real,tokens,tiny_base,fixture_model,VARIANTS
from biasformer.bias_schema import BIAS_NAMES,LABEL_COLUMNS,INTENSITY_COLUMNS
from biasformer.joint_data import bias_examples,validate_examples,JointCollator,read_jsonl,render_example
from biasformer.joint_model import JointConfig,build_model,load_model,save_model,variant_identity
from biasformer.joint_training import (train,predict_rows,metric_summary,sha256,
    supervised_tasks,step_preserving_masked_bias)
from biasformer.cached_training import train_cached,enabled_sampling_weights
from biasformer.bias_intensity import (confirmation_learning_asymmetry_to_intensity,
    overconfidence_gap_to_intensity,CONFIRMATION_LEARNING_THRESHOLDS,OVERCONFIDENCE_THRESHOLDS)


@pytest.fixture(scope='module')
def evidence():
    result={}
    yield result
    if os.environ.get('BIASFORMER_M3_OUTPUT'):
        path=Path(os.environ['BIASFORMER_M3_OUTPUT'])/'bias_evidence.json'
        if path.exists():raise RuntimeError('Refusing to overwrite evidence')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def assessment_parts(real):
    parts={}
    for split in ('train','val','test'):
        rows=copy.deepcopy(real['examples'][-2:])
        for row in rows:
            row['participant']=f'tiny-{split}-{row["participant"]}'
            row['sample_id']=json.dumps([row['experiment'],row['participant'],'assessment'])
        # One classification-only and one intensity-only observation per bias.
        for row in list(rows):
            second=copy.deepcopy(row);second['participant']+='-int'
            second['sample_id']=json.dumps([second['experiment'],second['participant'],'assessment'])
            row['intensity']=[None]*4;second['bias']=[None]*4
            rows.append(second)
        parts[split]=rows
    return parts


def test_original_contract_losses_and_thresholds():
    from biasformer.bias_heads import BiasHead
    from biasformer.bias_losses import MaskedBCEWithLogitsLoss,MaskedOrdinalLoss
    head=BiasHead(32)
    assert BIAS_NAMES==('anchoring','framing','confirmation','overconfidence')
    assert isinstance(head.loss_fn.cls_loss_fn,MaskedBCEWithLogitsLoss)
    assert isinstance(head.loss_fn.int_loss_fn,MaskedOrdinalLoss)
    assert CONFIRMATION_LEARNING_THRESHOLDS==(1e-9,.1,.3,.6)
    assert OVERCONFIDENCE_THRESHOLDS==(1e-6,.1,.2,.35)
    assert confirmation_learning_asymmetry_to_intensity(.4)==3
    assert overconfidence_gap_to_intensity(.4)==4 # Levels use different scientific scales.
    assert np.isnan(confirmation_learning_asymmetry_to_intensity(None))
    assert np.isnan(overconfidence_gap_to_intensity(None))


@pytest.mark.parametrize('cognitive',VARIANTS)
@pytest.mark.parametrize('mode',['classification','intensity','both','disabled','missing'])
def test_bias_losses_gradients_and_optimizer_inactive_slots(tiny_base,real,cognitive,mode,evidence):
    tok,model=fixture_model(tiny_base,cognitive,'choice_bias');model.eval()
    model.joint_config.bias_weight=float(mode in ('classification','both','missing'))
    model.joint_config.intensity_weight=.5 if mode in ('intensity','both','missing') else 0
    rows=copy.deepcopy(real['examples'])
    if mode=='missing':
        for r in rows:r['bias']=[None]*4;r['intensity']=[None]*4
    batch=JointCollator(tok,1024,cognitive)(rows)
    assert batch['cls_mask'].shape==(5,4) and batch['int_mask'].shape==(5,4)
    assert not batch['cls_mask'][:3].any() and not batch['int_mask'][:3].any()
    before={k:v.clone() for k,v in model.bias_head.state_dict().items()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.1)
    out=model(batch['input_ids'],batch['attention_mask']);out['pooled'].retain_grad()
    loss,components=model.objective(out,batch)
    bias=out['bias'];assert bias.cls_logits.shape==(5,4) and bias.int_logits.shape==(5,4,4)
    assert bias.int_preds.shape==(5,4) and ((bias.int_preds>=0)&(bias.int_preds<=4)).all()
    assert torch.isfinite(bias.cls_probs).all() and ((bias.cls_probs>=0)&(bias.cls_probs<=1)).all()
    cumulative=bias.int_logits.sigmoid();assert (cumulative[:,:,:-1]>=cumulative[:,:,1:]).all()
    assert torch.allclose(loss,components['choice']+model.joint_config.bias_weight*components['bias']+model.joint_config.intensity_weight*components['intensity'])
    loss.backward()
    for head,enabled in [(model.bias_head.cls_head,mode in ('classification','both')),(model.bias_head.int_head,mode in ('intensity','both'))]:
        assert (head.linear.weight.grad is not None)==enabled
        if enabled:
            assert head.linear.weight.grad[2:].abs().sum()>0
            assert head.linear.weight.grad[:2].abs().sum()==0
    step_preserving_masked_bias(model,optimizer,batch)
    for k,value in model.bias_head.state_dict().items():
        assert torch.equal(before[k][:2],value[:2]),k
        enabled=mode in (('classification','both') if k.startswith('cls_head') else ('intensity','both'))
        if not enabled:assert torch.equal(before[k],value),k
    # Bias-only backward: enabled losses route to pooled/encoder, never choice/reward head.
    if mode in ('classification','intensity','both'):
        model.zero_grad(set_to_none=True)
        out=model(batch['input_ids'],batch['attention_mask']);out['pooled'].retain_grad()
        _,components=model.objective(out,batch)
        objective=model.joint_config.bias_weight*components['bias']+model.joint_config.intensity_weight*components['intensity']
        objective.backward()
        assert out['pooled'].grad.abs().sum()>0
        assert model.choice_model.backbone.get_input_embeddings().weight.grad.abs().sum()>0
        assert model.choice_model.head[-1].weight.grad is None
        assert model.reward_head.projection.weight.grad is None
    evidence[f'gradient_{"B" if cognitive else "A"}_{mode}']={'finite_loss':True,'inactive_rows_unchanged_after_adamw':True,'classification_enabled':bool(model.joint_config.bias_weight),'intensity_enabled':bool(model.joint_config.intensity_weight),'status':'RANDOM TINY SOFTWARE FIXTURE ONLY'}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_separate_masks_and_masked_momentum(tiny_base,real,cognitive):
    tok,model=fixture_model(tiny_base,cognitive,'choice_bias');model.eval()
    rows=assessment_parts(real)['train'];batch=JointCollator(tok,1024,cognitive)(rows)
    assert not batch['choice_mask'].any() and not batch['reward_mask'].any()
    assert batch['cls_mask'].sum()==2 and batch['int_mask'].sum()==2
    assert supervised_tasks(model,batch)=={'bias:confirmation','bias:overconfidence','intensity:confirmation','intensity:overconfidence'}
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.1)
    for active in (2,3):
        optimizer.zero_grad(set_to_none=True)
        masked={**batch,'cls_mask':batch['cls_mask'].clone(),'int_mask':batch['int_mask'].clone()}
        masked['cls_mask'][:,[i for i in range(4) if i!=active]]=False
        masked['int_mask'][:,[i for i in range(4) if i!=active]]=False
        before={k:v.clone() for k,v in model.bias_head.state_dict().items()}
        out=model(masked['input_ids'],masked['attention_mask']);loss,_=model.objective(out,masked);loss.backward()
        step_preserving_masked_bias(model,optimizer,masked)
        inactive=[i for i in range(4) if i!=active]
        for k,v in model.bias_head.state_dict().items():assert torch.equal(before[k][inactive],v[inactive])


def test_trial_assessment_boundaries_and_target_mutations(real,tokens):
    validate_examples({'test':real['examples']})
    for variant,tok in tokens.items():
        for r in real['examples'][-2:]:
            changed=copy.deepcopy(r);changed['bias']=[None,None,0,None];changed['intensity']=[None,None,4,None]
            assert tok(render_example(r,variant=='B'))['input_ids']==tok(render_example(changed,variant=='B'))['input_ids']
    for mutation,message in [('broadcast','Trial rows'),('unsupported','Anchoring/framing'),('trial_id','separate participant'),('actions','separate participant'),('mixed','different measurements')]:
        rows=copy.deepcopy(real['examples'])
        if mutation=='broadcast':rows[0]['bias'][2]=1
        elif mutation=='unsupported':rows[-1]['bias'][0]=0
        elif mutation=='trial_id':rows[-1]['trial_index']=1
        elif mutation=='actions':rows[-1]['inputs']['options']=['A','B']
        else:rows[-1]['bias'][2]=1
        with pytest.raises(ValueError,match=message):validate_examples({'test':rows})


@pytest.mark.parametrize('cognitive',VARIANTS)
@pytest.mark.parametrize('mode',['classification','intensity','both','disabled'])
def test_cached_sampling_capabilities_reload_and_preserved_heads(tiny_base,real,cognitive,mode,tmp_path,evidence):
    tok,model=fixture_model(tiny_base,cognitive,'choice_bias')
    model.joint_config.bias_weight=float(mode in ('classification','both'))
    model.joint_config.intensity_weight=.5 if mode in ('intensity','both') else 0
    parts=assessment_parts(real)
    # A trial row guarantees a legitimate choice-only path when assessments disabled.
    for split,rows in parts.items():
        trial=copy.deepcopy(real['examples'][0]);trial['participant']='trial-'+split
        trial['sample_id']=json.dumps([trial['experiment'],trial['participant'],trial['trial_index']]);rows.append(trial)
    weights,groups=enabled_sampling_weights(model,parts['train'])
    for i,row in enumerate(parts['train']):
        expected=row['kind']=='choice' or (bool(model.joint_config.bias_weight) and any(v is not None for v in row['bias'])) or (bool(model.joint_config.intensity_weight) and any(v is not None for v in row['intensity']))
        assert (weights[i]>0).item()==bool(expected)
    for g in set(groups)-{None}:assert weights[[i for i,x in enumerate(groups) if x==g]].sum().item()==pytest.approx(1.)
    # Many eligible repeats make the deterministic tiny run exercise every supported slot.
    parts['train']=sum([[dict(copy.deepcopy(r),sample_id=json.dumps([r['experiment'],r['participant']+f'-{n}','assessment' if r['kind']=='assessment' else r['trial_index']]),participant=r['participant']+f'-{n}') for r in parts['train']] for n in range(8)],[])
    provenance={'status':'RANDOM TINY SOFTWARE FIXTURE ONLY','sha256':{s:s for s in parts},'backbone_sha256':'TINY_SOFTWARE_ONLY'}
    before={k:v.clone() for k,v in model.bias_head.state_dict().items()}
    train_cached(model,tok,parts,tmp_path/'run',provenance,epochs=1,patience=1)
    tok2,restored,meta=load_model(tmp_path/'run/best',expected_cognitive=cognitive)
    wanted={'choice'}
    if mode in ('classification','both'):wanted|={'bias:confirmation','bias:overconfidence'}
    if mode in ('intensity','both'):wanted|={'intensity:confirmation','intensity:overconfidence'}
    assert set(restored.trained_tasks)==wanted
    saved=json.loads((tmp_path/'run/best/integration.json').read_text())['bias_capabilities']
    for name,capability in saved.items():
        assert capability['architecturally_present']
        assert capability['individual_supervision_supported']==(name in ('confirmation','overconfidence'))
        assert capability['classification_enabled']==bool(model.joint_config.bias_weight)
        assert capability['intensity_enabled']==bool(model.joint_config.intensity_weight)
        assert capability['classification_trained']==(f'bias:{name}' in wanted)
        assert capability['intensity_trained']==(f'intensity:{name}' in wanted)
    for k,v in restored.bias_head.state_dict().items():
        assert torch.equal(before[k][:2],v[:2])
        if mode=='disabled' or (mode=='classification' and k.startswith('int_head')) or (mode=='intensity' and k.startswith('cls_head')):assert torch.equal(before[k],v)
    assert meta['sampling']['eligible_rows']>0
    assert variant_identity(restored,tok2)['variant']==('B' if cognitive else 'A')
    assert predict_rows(model,tok,parts['test'])==predict_rows(restored,tok2,parts['test'])
    evidence[f'cached_{"B" if cognitive else "A"}_{mode}']={'trained_tasks':restored.trained_tasks,'sampling':meta['sampling'],'independent_checkpoint_reload':True,'status':'ONE-EPOCH TINY SOFTWARE CHECK; NOT MATRIX RUN'}


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_existing_capabilities_preserved_no_new_supervision(tiny_base,real,cognitive,tmp_path):
    tok,model=fixture_model(tiny_base,cognitive,'choice');model.trained_tasks=['bias:confirmation','intensity:overconfidence']
    parts=assessment_parts(real)
    for split in parts:
        row=copy.deepcopy(real['examples'][0]);row['participant']='p-'+split;row['sample_id']=json.dumps([row['experiment'],row['participant'],row['trial_index']]);parts[split].append(row)
    before=copy.deepcopy(model.bias_head.state_dict())
    train_cached(model,tok,parts,tmp_path/'keep',{'status':'PREEXISTING CAPABILITY TINY FIXTURE','sha256':{s:s for s in parts},'backbone_sha256':'TINY'},epochs=1,patience=1)
    assert set(model.trained_tasks)=={'choice','bias:confirmation','intensity:overconfidence'}
    assert all(torch.equal(v,before[k]) for k,v in model.bias_head.state_dict().items())
    only=assessment_parts(real)['train']
    with pytest.raises(ValueError,match='No targets'):enabled_sampling_weights(model,only)


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_general_trainer_separate_intensity_capability(tiny_base,real,cognitive,tmp_path):
    tok,model=fixture_model(tiny_base,cognitive,'choice_bias');model.joint_config.bias_weight=0
    parts=assessment_parts(real)
    before=copy.deepcopy(model.bias_head.cls_head.state_dict())
    train(model,tok,parts,tmp_path/'joint',epochs=1,batch_size=4,patience=1,freeze_encoder=True,provenance={'status':'TINY SOFTWARE ONLY'})
    _,restored,_=load_model(tmp_path/'joint/best',expected_cognitive=cognitive)
    assert set(restored.trained_tasks)=={'intensity:confirmation','intensity:overconfidence'}
    assert all(torch.equal(v,before[k]) for k,v in restored.bias_head.cls_head.state_dict().items())


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_eligible_but_unsampled_bias_is_not_marked_trained(tiny_base,real,cognitive,tmp_path,monkeypatch):
    tok,model=fixture_model(tiny_base,cognitive,'choice_bias')
    parts=assessment_parts(real)
    for split,rows in parts.items():
        row=copy.deepcopy(real['examples'][0]);row['participant']='draw-only-'+split
        row['sample_id']=json.dumps([row['experiment'],row['participant'],row['trial_index']])
        rows.append(row)
    # Simulate a legal stochastic draw that happens to miss all assessments.
    monkeypatch.setattr(torch,'multinomial',lambda weights,n,replacement,generator:
        torch.full((n,),len(parts['train'])-1,dtype=torch.long))
    train_cached(model,tok,parts,tmp_path/'unsampled',{'status':'TINY UNSAMPLED CAPABILITY CHECK',
        'sha256':{s:s for s in parts},'backbone_sha256':'TINY'},epochs=1,patience=1)
    _,restored,_=load_model(tmp_path/'unsampled/best',expected_cognitive=cognitive)
    assert restored.trained_tasks==['choice']


@pytest.fixture(scope='module')
def real_sources(real):
    directory=ROOT/'output/final/data';jpath=ROOT/'output/real_bias/jansen_overconfidence_participants.parquet';rawpath=ROOT/'data/psych101/prompts_training.jsonl'
    if not jpath.exists() or not rawpath.exists():pytest.skip('Permitted real source files unavailable; no synthetic substitute')
    from biasformer.integrate import load_parts
    parts,manifest=load_parts(directory)
    jansen=pd.read_parquet(jpath);jansen['participant']=jansen.participant.astype(str)
    assert sha256(jpath)==manifest['source_sha256']['jansen_participants']
    assert sha256(rawpath)==manifest['source_sha256']['psych101']
    needed={(r['experiment'],r['participant']) for rows in parts.values() for r in rows if r['kind']=='assessment' and r['bias'][2] is not None}
    raw={}
    with rawpath.open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line);key=(r['experiment'],str(r['participant']))
            if key in needed:raw[key]=r['text']
    assert set(raw)==needed
    return parts,manifest,jansen,raw


def test_all_real_labels_inputs_provenance_and_counts(real_sources,evidence):
    parts,manifest,jansen,raw=real_sources
    fits=pd.read_csv(ROOT/'output/final/data/confirmation_fits.csv',dtype={'participant':str})
    fits_lookup={(r.experiment,r.participant):r for r in fits.itertuples()}
    jlookup={(r.experiment,r.participant):r for r in jansen.itertuples()}
    labels=[];summary={}
    from biasformer.confirmation_features import FEATURE_NAMES,features_for
    for split,rows in parts.items():
        summary[split]={}
        for i,name in enumerate(BIAS_NAMES):
            valid=[r for r in rows if r['bias'][i] is not None]
            summary[split][name]={'classification_n':len(valid),'positive_n':sum(r['bias'][i]==1 for r in valid),'intensity_n':sum(r['intensity'][i] is not None for r in rows)}
        for row in rows:
            if row['kind']=='choice':assert row['bias']==[None]*4 and row['intensity']==[None]*4;continue
            key=row['experiment'],row['participant']
            label={'experiment':key[0],'participant':key[1],'split':split,**{c:np.nan for c in LABEL_COLUMNS+INTENSITY_COLUMNS}}
            if row['bias'][2] is not None:
                source=fits_lookup[key]
                assert source.n_feedback_trials>=40 and source.lr_p<.05 and source.learning_detected
                assert source.asymmetry==pytest.approx((source.alpha_con-source.alpha_dis)/(source.alpha_con+source.alpha_dis))
                assert row['bias'][2]==float(source.asymmetry>0)
                assert row['intensity'][2]==confirmation_learning_asymmetry_to_intensity(source.asymmetry)
                assert row['bias'][2]==source.bias_confirmation and row['intensity'][2]==source.bias_confirmation_intensity
                allowed=features_for(key[0],raw[key]);expected='; '.join(f'{n}: {float(allowed[n]):.8g}' for n in FEATURE_NAMES if np.isfinite(allowed[n]))
                assert row['inputs']['state']==expected
                label.update(bias_confirmation=row['bias'][2],bias_confirmation_intensity=row['intensity'][2])
            else:
                source=jlookup[key];assert source.split==split
                gap=(source.abs_post-source.actual_score)/20
                assert row['bias'][3]==float(gap>0) and row['intensity'][3]==overconfidence_gap_to_intensity(gap)
                assert row['bias'][3]==source.bias_overconfidence and row['intensity'][3]==source.bias_overconfidence_intensity
                label.update(bias_overconfidence=row['bias'][3],bias_overconfidence_intensity=row['intensity'][3])
                assert 'abs_post' not in row['inputs']['state'] and 'actual_score' not in row['inputs']['state']
            labels.append(label)
    rebuilt=bias_examples(pd.DataFrame(labels),jansen,raw)
    original={r['sample_id']:r for rows in parts.values() for r in rows if r['kind']=='assessment'}
    assert len(rebuilt)==426
    for row in rebuilt:
        row.pop('split');assert row==original[row['sample_id']]
    assert summary['val']['confirmation']['classification_n']==8 and summary['val']['confirmation']['positive_n']==8
    evidence['real_assessment_audit']={'counts':summary,'rebuilt_assessments':len(rebuilt),'source_provenance':manifest['source_sha256'],'confirmation_fit_sha256':sha256(ROOT/'output/final/data/confirmation_fits.csv'),'confirmation_validation':'single class: 8/8 positive; discrimination insufficient','inputs_rebuilt_exactly':True,'labels_checked_against_existing_sources':True,'meaning':'retrospective participant assessment, not online choice prediction'}


def test_extractor_forbidden_fields_and_duplicate_sources(real_sources):
    parts,_,jansen,raw=real_sources
    rows=[next(r for r in parts['test'] if r['bias'][3] is not None),next(r for r in parts['test'] if r['bias'][2] is not None)]
    labels=[]
    for r in rows:labels.append(dict(experiment=r['experiment'],participant=r['participant'],split='test',**dict(zip(LABEL_COLUMNS,r['bias'])),**dict(zip(INTENSITY_COLUMNS,r['intensity']))))
    frame=pd.DataFrame(labels);baseline=bias_examples(frame,jansen,raw)
    changed=jansen.copy()
    for name in ['abs_post','actual_score','overconfidence_gap_raw','bias_overconfidence','bias_overconfidence_intensity']:changed[name]=987654
    assert bias_examples(frame,changed,raw)==baseline
    changed_labels=frame.copy();changed_labels['bias_overconfidence']=changed_labels['bias_overconfidence'].map(lambda x:1-x if pd.notna(x) else x)
    mutated=bias_examples(changed_labels,jansen,raw)
    assert [r['inputs'] for r in mutated]==[r['inputs'] for r in baseline]
    with pytest.raises(ValueError,match='Duplicate participant'):bias_examples(frame,pd.concat([jansen,jansen.iloc[:1]],ignore_index=True),raw)
    from biasformer.confirmation_features import assert_segment_free_of_label_trials
    with pytest.raises(AssertionError,match='label-defining'):
        assert_segment_free_of_label_trials('You would have gotten 1 points')
    # No new labels are created by these checks; all altered data is in memory.


@pytest.mark.parametrize('cognitive',VARIANTS)
def test_full_size_bias_inference_saved_identity(real,cognitive,evidence):
    torch.set_num_threads(2)
    if cognitive:
        if not (DEMO/'joint.pt').exists():pytest.skip('Saved B checkpoint unavailable')
        tok,model,metadata=load_model(DEMO,expected_cognitive=True)
        assert model.joint_config.max_history==2 and metadata['freeze_encoder']
        status='EXISTING B FROZEN DEMO; actual saved configuration'
        provenance={'checkpoint_sha256':sha256(DEMO/'joint.pt')}
    else:
        if not (BASE/'model.safetensors').exists():pytest.skip('Base weights unavailable')
        tok,model=build_model(JointConfig(model_name=str(BASE),cognitive=False,max_history=2),head_seed=137)
        assert not model.trained_tasks
        status='A PRETRAINED BASE WITH UNTRAINED HEADS; SOFTWARE ONLY'
        provenance={'base_weight_sha256':sha256(BASE/'model.safetensors')}
    model.eval();rows=real['examples'][-2:];batch=JointCollator(tok,1024,cognitive)(rows)
    with torch.no_grad():out=model(batch['input_ids'],batch['attention_mask'])
    assert out['pooled'].shape==(2,768) and out['bias'].cls_logits.shape==(2,4) and out['bias'].int_logits.shape==(2,4,4)
    assert torch.isfinite(out['bias'].cls_probs).all() and ((out['bias'].int_preds>=0)&(out['bias'].int_preds<=4)).all()
    records=predict_rows(model,tok,rows,2,provenance=provenance)
    metrics=metric_summary(records)
    assert all(metrics['bias'][b]['classification']['n']==0 for b in ('anchoring','framing'))
    assert all(metrics['bias'][b]['classification']['n_valid']==1 for b in ('confirmation','overconfidence'))
    assert all(metrics['bias'][b]['classification']['warning'] for b in ('confirmation','overconfidence'))
    identity=variant_identity(model,tok)
    evidence['full_size_'+identity['variant']]={'status':status,'identity':identity,'sample_ids':[r['sample_id'] for r in rows],'output_shapes':{'pooled':[2,768],'classification':[2,4],'intensity_logits':[2,4,4],'intensity_levels':[2,4]},'trained_tasks':model.trained_tasks,'provenance':provenance,'metric_interface_only':True,'performance_claim':False}
