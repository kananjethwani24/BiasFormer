"""M0/M1 CPU contracts. Fixture predictions are never trained-A performance.

Real input fixture is tracked. Full local cohort/tokenizers/checkpoints are
optional external assets: their absence produces explicit skips, never a
synthetic replacement. Set BIASFORMER_M1_OUTPUT to a NEW directory for evidence.
"""
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from biasformer.joint_data import (JointCollator, audit_variant_lengths,
    choice_examples, read_jsonl, render_example, validate_examples)
from biasformer.joint_model import (JointConfig, build_model, import_person2,
    load_model, save_model, variant_identity)
from biasformer.joint_training import sha256
from biasformer.person2 import SPECIAL, ROLE

ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / 'configs/person5/experiment_matrix.json'
FIXTURE_PATH = ROOT / 'tests/fixtures/m1_real_inputs.json'
BASE = ROOT / 'output/person5/pretrained'
DEMO = ROOT / 'output/final/demo/model'
VARIANTS = [pytest.param(False, id='A'), pytest.param(True, id='B')]


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def evidence():
    records = {}
    yield records
    if os.environ.get('BIASFORMER_M1_OUTPUT'):
        path = Path(os.environ['BIASFORMER_M1_OUTPUT']) / 'contract_evidence.json'
        if path.exists():
            raise RuntimeError('Refusing to overwrite M1 evidence')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records, indent=2, allow_nan=False), encoding='utf-8')


@pytest.fixture(scope='module')
def real():
    fixture = load_json(FIXTURE_PATH)
    assert fixture['status'].startswith('REAL')
    validate_examples({'test': fixture['examples']})
    return fixture


@pytest.fixture(scope='module')
def tokens():
    from transformers import AutoTokenizer
    if not (BASE / 'tokenizer.json').exists():
        pytest.skip('Local authentic ModernBERT tokenizer unavailable; no substitute used')
    a = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    a.padding_side = 'right'
    b = copy.deepcopy(a)
    assert b.add_special_tokens({'additional_special_tokens': SPECIAL}) == 6
    return {'A': a, 'B': b}


@pytest.fixture(scope='module')
def tiny_base(tmp_path_factory, tokens):
    """Random 2-layer ModernBERT, authentic tokenizer. No optimization occurs."""
    from transformers import ModernBertConfig, ModernBertModel
    path = tmp_path_factory.mktemp('m1_random_modernbert')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = tokens['A']
    cfg = ModernBertConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=1024,
        local_attention=32, global_attn_every_n_layers=2, pad_token_id=tok.pad_token_id,
        cls_token_id=tok.cls_token_id, sep_token_id=tok.sep_token_id)
    cfg._attn_implementation = 'sdpa'
    ModernBertModel(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def fixture_model(path, cognitive, profile='joint'):
    weights = load_json(MATRIX_PATH)['profiles'][profile]
    torch.manual_seed(42)
    return build_model(JointConfig(model_name=str(path), cognitive=cognitive,
        max_history=2, max_length=1024, **weights), head_seed=137)


def test_matrix_protocol_and_fixture_are_frozen(real, evidence):
    m = load_json(MATRIX_PATH)
    assert len(m['runs_per_seed']) == 8
    assert {(r['variant'], r['profile']) for r in m['runs_per_seed']} == {
        (v, p) for v in ('A', 'B') for p in m['profiles']}
    assert len({r['checkpoint_template'] for r in m['runs_per_seed']}) == 8
    for r in m['runs_per_seed']:
        assert not r['training_authorized']
        assert r['joint_config']['feedback_weight'] == 0
        assert r['joint_config']['cognitive'] == (r['variant'] == 'B')
    assert m['reference_proposal']['approval_status'] == 'pending_final_approval'
    assert m['reference_proposal']['effective_batch_size'] == 32
    assert m['historical_notebook']['effective_batch_size'] == 8
    assert sha256(FIXTURE_PATH) == m['m1_cohort']['fixture_sha256']
    assert [r['sample_id'] for r in real['examples']] == m['m1_cohort']['fixture_sample_ids']
    assert all(not e['fresh_confirmatory'] for e in m['exposure_ledger']['entries'])
    evidence['protocol'] = dict(runs_per_seed=8, training_authorized=False,
        reference_approval='pending', fixture_sha256=sha256(FIXTURE_PATH))


@pytest.mark.parametrize('cognitive', VARIANTS)
def test_real_raw_cutoff_actions_targets_and_future_mutations(real, tokens, cognitive, evidence):
    tok = tokens['B' if cognitive else 'A']
    checks = []
    for history in real['raw_histories']:
        target = history['prediction_trial']
        frame = pd.DataFrame([dict(t, experiment=history['experiment'],
            participant=history['participant'], instruction=history['instruction']) for t in history['trials']])
        before = choice_examples(frame, 'peterson', max_history=2)
        original = next(r for r in before if r['trial_index'] == target)
        frozen = next(r for r in real['examples'] if r['sample_id'] == original['sample_id'])
        # JSON serialization canonicalizes the builder's tuples to disk lists.
        assert json.loads(json.dumps(original['inputs'])) == frozen['inputs']
        assert original['choice'] == frozen['choice'] and original['reward'] == frozen['reward']
        assert original['inputs']['options'] == sorted(original['inputs']['options'])
        assert original['inputs']['h_used'] == 2
        assert [t['trial_index'] for t in history['trials'] if t['trial_index'] < target] == [target-2, target-1]
        changed = frame.copy(deep=True)
        changed.loc[changed.trial_index >= target, 'outcome'] = 'FORBIDDEN CURRENT OR FUTURE REWARD'
        for idx in changed.index[changed.trial_index >= target]:
            old = changed.at[idx, 'current_decision']
            changed.at[idx, 'current_decision'] = next(k for k in original['inputs']['options'] if k != old)
        changed.loc[changed.trial_index > target, 'state'] = 'Option A delivers 123 points. Option B delivers 456 points.'
        # Future action must remain legal in the deliberately changed future state.
        changed.loc[changed.trial_index > target, 'current_decision'] = 'A'
        after = next(r for r in choice_examples(changed, 'peterson', 2) if r['trial_index'] == target)
        enc = lambda r: tok(render_example(r, cognitive), truncation=False)['input_ids']
        assert enc(original) == enc(after)
        assert original['choice'] != after['choice']
        # Positive control: the immediately previous feedback IS an allowed input.
        past = frame.copy(deep=True)
        past.loc[past.trial_index == target-1, 'outcome'] = 'LEGAL PAST FEEDBACK CHANGED'
        past_row = next(r for r in choice_examples(past, 'peterson', 2) if r['trial_index'] == target)
        assert enc(original) != enc(past_row)
        # Illegal current choices fail at preparation; they are not remapped.
        bad = frame.copy(deep=True)
        bad.loc[bad.trial_index == target, 'current_decision'] = 'ILLEGAL'
        with pytest.raises(ValueError, match='two visible options'):
            choice_examples(bad, 'peterson', 2)
        from biasformer.joint_adapter import context_example
        current = next(t for t in history['trials'] if t['trial_index'] == target)
        forbidden_trial = SimpleNamespace(index=target, state=current['state'],
            action=current['current_decision'], outcome=current['outcome'])
        context = SimpleNamespace(experiment=history['experiment'], instruction=history['instruction'],
            state=current['state'], options=original['inputs']['options'],
            prediction_trial=target, history=[forbidden_trial])
        with pytest.raises(ValueError, match='Current/future'):
            context_example(context)
        context.history = [forbidden_trial, forbidden_trial]
        with pytest.raises(ValueError, match='unique and chronological'):
            context_example(context)
        checks.append(dict(sample_id=original['sample_id'], history_trial_ids=[target-2,target-1],
            action_order=original['inputs']['options'], target_mutation_invariant=True,
            future_mutation_invariant=True, past_positive_control=True))
    evidence['cutoff_' + ('B' if cognitive else 'A')] = checks


@pytest.mark.parametrize('cognitive', VARIANTS)
def test_real_input_architecture_pooling_outputs_and_masks(tiny_base, real, cognitive, evidence):
    tok, model = fixture_model(tiny_base, cognitive)
    rows = real['examples']
    batch = JointCollator(tok, 1024, cognitive)(rows)
    model.eval()
    with torch.no_grad(): out = model(batch['input_ids'], batch['attention_mask'])
    identity = variant_identity(model, tok)
    assert model.joint_config.cognitive == cognitive
    assert len(tok) == (50374 if cognitive else 50368)
    assert model.choice_model.backbone.get_input_embeddings().num_embeddings == (50432 if cognitive else 50368)
    idx = model.choice_model.pool_index(batch['input_ids'], batch['attention_mask'])
    if cognitive:
        assert set(tok.additional_special_tokens) == set(SPECIAL)
        assert [tok.convert_tokens_to_ids(t) for t in SPECIAL] == list(range(50368,50374))
        assert ((batch['input_ids'] == tok.convert_tokens_to_ids(ROLE['CUR'])).sum(1) == 1).all()
        assert torch.equal(batch['input_ids'][torch.arange(len(rows)),idx], torch.full_like(idx,50373))
    else:
        assert not set(tok.additional_special_tokens).intersection(SPECIAL)
        assert all('[CURRENT_DECISION]' not in render_example(r, False) for r in rows)
        assert torch.equal(idx, batch['attention_mask'].sum(1)-1)
        assert (batch['input_ids'][torch.arange(len(rows)),idx] == tok.sep_token_id).all()
    assert out['choice_logits'].shape == (len(rows),2)
    probs = out['choice_logits'].softmax(-1)
    assert torch.isfinite(probs).all() and torch.allclose(probs.sum(-1),torch.ones(len(rows)))
    assert batch['choice_mask'].tolist() == [r['choice'] is not None for r in rows]
    assert batch['reward_mask'].tolist() == [r['reward'] is not None for r in rows]
    assert not batch['cls_mask'][:,:2].any() and not batch['int_mask'][:,:2].any()
    masked = copy.deepcopy(rows)
    for r in masked:
        r.update(choice=None,reward=None,bias=[None]*4,intensity=[None]*4)
    missing = JointCollator(tok,1024,cognitive)(masked)
    assert torch.equal(batch['input_ids'], missing['input_ids'])
    assert not any(missing[k].any() for k in ('choice_mask','reward_mask','cls_mask','int_mask'))
    loss, _ = model.objective(out, missing)
    assert loss.item() == 0
    for options in (['A'],['A','B','C'],['A','A']):
        bad = copy.deepcopy(rows[:1]);bad[0]['inputs']['options']=options
        with pytest.raises(ValueError,match='two distinct'):JointCollator(tok,1024,cognitive)(bad)
    bad = copy.deepcopy(rows[:1]);bad[0]['choice']=2
    with pytest.raises(ValueError,match='two-action'):JointCollator(tok,1024,cognitive)(bad)
    with pytest.raises(ValueError,match='exceeds max_length'):JointCollator(tok,8,cognitive)(rows)
    malformed = batch['input_ids'].clone()
    if cognitive:
        malformed[malformed==50373] = tok.unk_token_id
    else:
        malformed[torch.arange(len(rows)),idx] = tok.unk_token_id
    with pytest.raises(AssertionError):model.choice_model.pool_index(malformed,batch['attention_mask'])
    if cognitive:
        duplicated = batch['input_ids'].clone()
        duplicated[:, 0] = 50373
        with pytest.raises(AssertionError, match='duplicated'):
            model.choice_model.pool_index(duplicated, batch['attention_mask'])
    evidence['architecture_' + identity['variant']] = dict(identity=identity,
        status='UNTRAINED TINY RANDOM MODERNBERT; SOFTWARE CONTRACT ONLY',
        sample_ids=[r['sample_id'] for r in rows], lengths=batch['attention_mask'].sum(1).tolist(),
        output_shape=list(probs.shape), probabilities_finite=True, probabilities_normalized=True,
        missing_target_loss=loss.item(), action_order=[r['inputs']['options'] for r in rows[:3]])


@pytest.mark.parametrize('cognitive', VARIANTS)
@pytest.mark.parametrize('profile',['choice','choice_reward','choice_bias','joint'])
def test_enabled_loss_gradients_on_safe_fixtures(tiny_base, real, cognitive, profile):
    tok, model = fixture_model(tiny_base,cognitive,profile)
    batch = JointCollator(tok,1024,cognitive)(real['examples'])
    model.eval()  # deterministic dropout; gradients remain enabled
    out = model(batch['input_ids'],batch['attention_mask'])
    total, components = model.objective(out,batch)
    assert torch.isfinite(total)
    total.backward()
    nonzero = lambda p: p.grad is not None and p.grad.abs().sum().item()>0
    assert nonzero(model.choice_model.backbone.get_input_embeddings().weight)
    assert nonzero(model.choice_model.head[-1].weight)
    assert nonzero(model.reward_head.projection.weight) == (profile in ('choice_reward','joint'))
    assert nonzero(model.bias_head.cls_head.linear.weight) == (profile in ('choice_bias','joint'))
    assert nonzero(model.bias_head.int_head.linear.weight) == (profile in ('choice_bias','joint'))
    # M3: disabled heads deliberately have no gradient tensor, preventing decay.
    for parameter in (model.bias_head.cls_head.linear.weight, model.bias_head.int_head.linear.weight):
        assert parameter.grad is None or parameter.grad[:2].abs().sum() == 0
    weights=load_json(MATRIX_PATH)['profiles'][profile]
    expected=components['choice']+weights['reward_weight']*components['reward']+weights['bias_weight']*components['bias']+weights['intensity_weight']*components['intensity']
    assert torch.allclose(total,expected)
    # No optimizer step, no fitted task flags, no training run.
    assert model.trained_tasks == []


def test_common_head_initialization_and_independence(tiny_base, evidence):
    ta,a=fixture_model(tiny_base,False)
    tb,b=fixture_model(tiny_base,True)
    for prefix in ('choice_model.head.','reward_head.','bias_head.'):
        sa={k:v for k,v in a.state_dict().items() if k.startswith(prefix)}
        sb={k:v for k,v in b.state_dict().items() if k.startswith(prefix)}
        assert sa.keys()==sb.keys() and all(torch.equal(sa[k],sb[k]) for k in sa)
    assert a.choice_model.backbone.get_input_embeddings().weight.data_ptr()!=b.choice_model.backbone.get_input_embeddings().weight.data_ptr()
    assert torch.equal(a.choice_model.backbone.get_input_embeddings().weight,b.choice_model.backbone.get_input_embeddings().weight[:len(ta)])
    evidence['initialization']={'head_seed':137,'common_heads_identical':True,'independent_model_storage':True,'scope':'new tiny fixtures only; saved B demo is not reinitialized'}


@pytest.mark.parametrize('cognitive', VARIANTS)
def test_checkpoint_roundtrip_variant_and_tokenizer_tampering(tiny_base, real, cognitive, tmp_path, evidence):
    tok,model=fixture_model(tiny_base,cognitive)
    model.eval()
    batch=JointCollator(tok,1024,cognitive)(real['examples'][:1])
    with torch.no_grad(): before=model(batch['input_ids'],batch['attention_mask'])['choice_logits']
    dest=tmp_path/('B' if cognitive else 'A')
    save_model(model,tok,dest,{'status':'UNTRAINED FIXTURE; NO PERFORMANCE CLAIM','seed':42,'head_seed':137})
    restored_tok,restored,metadata=load_model(dest,expected_cognitive=cognitive)
    assert restored_tok.get_vocab()==tok.get_vocab()
    assert restored.trained_tasks==[]
    assert metadata['status'].startswith('UNTRAINED')
    with torch.no_grad(): after=restored(batch['input_ids'],batch['attention_mask'])['choice_logits']
    assert torch.equal(before,after)
    with pytest.raises(ValueError,match='requested variant'):
        load_model(dest,expected_cognitive=not cognitive)
    # Also reject legacy Person 2 checkpoints of the wrong architecture.
    p2=tmp_path/'wrong_person2.pt'
    torch.save({'cog':not cognitive},p2)
    with pytest.raises(ValueError,match='different role-token variant'):import_person2(model,tok,p2)
    # Swap ordinary token IDs without changing vocabulary size or role IDs.
    tokenizer_file=dest/'tokenizer.json';raw=load_json(tokenizer_file)
    vocabulary=raw['model']['vocab']; keys=[k for k in vocabulary if k not in tok.all_special_tokens][:2]
    vocabulary[keys[0]],vocabulary[keys[1]]=vocabulary[keys[1]],vocabulary[keys[0]]
    tokenizer_file.write_text(json.dumps(raw),encoding='utf-8')
    with pytest.raises(ValueError,match='identity mismatch'):load_model(dest,expected_cognitive=cognitive)
    evidence['reload_'+('B' if cognitive else 'A')]={'identical_logits':True,'variant_substitution_rejected':True,'same_size_tokenizer_tampering_rejected':True,'fixture_status':'untrained'}


def test_full_frozen_cohort_lengths_and_split_identity(tokens, real, evidence):
    from biasformer.integrate import load_parts
    directory=ROOT/'output/final/data'
    if not (directory/'dataset.json').exists():pytest.skip('Local frozen real cohort unavailable')
    cohort=load_json(MATRIX_PATH)['m1_cohort']
    assert sha256(directory/'dataset.json')==cohort['dataset_manifest_sha256']
    parts,manifest=load_parts(directory)
    assignments=validate_examples(parts)
    split_manifest=load_json(directory/'split_manifest.json')
    original={(r['experiment'],str(r['participant'])):r['split'] for r in split_manifest}
    assert all(original[k]==s for k,s in assignments.items())
    summary={}
    for split,rows in parts.items():
        ids=[r['sample_id'] for r in rows]
        assert hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()==cohort['ordered_sample_ids_sha256'][split]
        for row in rows:
            expected=[row['experiment'],row['participant'],row['trial_index'] if row['kind']=='choice' else 'assessment']
            assert json.loads(row['sample_id'])==expected
            assert row['inputs']['h_used']<=2
            if row['kind']=='choice':assert row['inputs']['options']==sorted(row['inputs']['options'])
        audit=audit_variant_lengths(rows,tokens,1024)
        assert not audit['rejected_ids']
        summary[split]={k:v for k,v in audit.items() if k!='records'}
    for row in real['examples']:assert row in parts['test']
    evidence['cohort']={'split_manifest_sha256':sha256(directory/'split_manifest.json'),'participant_assignments':len(assignments),'original_person2_identity':'unverified','length_audit':summary}


def test_common_length_failure_never_trims_one_variant(real, tokens):
    rows = copy.deepcopy(real['examples'][:1])
    rows[0]['inputs']['state'] = 'visible option ' * 700
    before = copy.deepcopy(rows)
    audit = audit_variant_lengths(rows, tokens, 1024)
    assert audit['rejected_ids'] == [rows[0]['sample_id']]
    assert rows == before
    for variant, tok in tokens.items():
        with pytest.raises(ValueError, match='exceeds max_length'):
            JointCollator(tok, 1024, variant == 'B')(rows)


@pytest.mark.parametrize('cognitive', VARIANTS)
def test_full_size_architectures_with_actual_local_artifacts(real,cognitive,evidence):
    """CPU inference only. A uses base weights + UNTRAINED heads; B is unchanged."""
    torch.set_num_threads(2)
    if cognitive:
        if not (DEMO/'joint.pt').exists():pytest.skip('Actual B demo checkpoint unavailable')
        expected=load_json(MATRIX_PATH)['variants']['B']['local_demo_checkpoint']['sha256']
        assert sha256(DEMO/'joint.pt')==expected
        tok,model,metadata=load_model(DEMO,expected_cognitive=True)
        assert model.joint_config.max_history==2 and model.joint_config.max_length==1024
        assert metadata['freeze_encoder'] is True
        assert 'choice' in model.trained_tasks
        status='EXISTING B DEMO: saved history-two frozen encoder and trained heads'
    else:
        if not (BASE/'model.safetensors').exists():pytest.skip('Local pretrained base unavailable')
        tok,model=build_model(JointConfig(model_name=str(BASE),cognitive=False,max_history=2),head_seed=137)
        metadata={};status='A: PRETRAINED BASE WITH UNTRAINED HEADS; SOFTWARE VALIDATION ONLY'
        assert model.trained_tasks==[]
    model.eval()
    rows=real['examples'][:2]
    batch=JointCollator(tok,model.joint_config.max_length,cognitive)(rows)
    with torch.no_grad():probs=model(batch['input_ids'],batch['attention_mask'])['choice_logits'].softmax(-1)
    assert probs.shape==(2,2) and torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(-1),torch.ones(2))
    identity=variant_identity(model,tok)
    assert identity['hidden_size']==768
    evidence['full_size_'+identity['variant']]=dict(status=status,identity=identity,sample_ids=[r['sample_id'] for r in rows],history_used=[r['inputs']['h_used'] for r in rows],lengths=batch['attention_mask'].sum(1).tolist(),output_shape=list(probs.shape),probabilities_normalized=True,trained_tasks=model.trained_tasks,performance_metrics_computed=False)
    del model
    gc.collect()
