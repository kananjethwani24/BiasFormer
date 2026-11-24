"""M6-A gates only: these tests never construct or optimize an encoder."""
import copy
import json
from pathlib import Path

import pytest

from biasformer import pilot_preflight as pf

PLAN = pf.ROOT / 'configs/person5/m6a/pilot_plan.json'


def test_eight_configs_are_disabled_independent_and_match_cached_recipe():
    plan = pf.load_plan(PLAN)
    assert len(plan['runs']) == 8
    assert plan['recipe'] == pf.RECIPE
    assert plan['recipe']['gradient_accumulation'] == 1
    assert plan['recipe']['effective_head_batch'] == 32
    assert not plan['training_authorized']


@pytest.mark.parametrize('mutation', ['authorize', 'feedback', 'identity', 'duplicate', 'recipe', 'output'])
def test_reject_invalid_or_unsupported_proposals(tmp_path, mutation):
    plan = json.loads(PLAN.read_text())
    if mutation == 'authorize': plan['training_authorized'] = True
    elif mutation == 'duplicate': plan['runs'][1] = copy.deepcopy(plan['runs'][0])
    elif mutation == 'recipe': plan['recipe']['gradient_accumulation'] = 8
    elif mutation == 'output': plan['runs'][0]['output_template'] = 'output/final/demo/{seed}'
    else:
        # Read a modified config through an isolated miniature repository.
        root = tmp_path / 'repo'; root.mkdir()
        for run in plan['runs']:
            source = pf.ROOT / run['config']; target = root / run['config']
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(source.read_bytes())
        matrix = root / 'configs/person5/experiment_matrix.json'
        matrix.write_bytes((pf.ROOT / 'configs/person5/experiment_matrix.json').read_bytes())
        config = root / plan['runs'][0]['config']; cfg=json.loads(config.read_text())
        cfg['feedback_weight' if mutation=='feedback' else 'cognitive'] = 1
        config.write_text(json.dumps(cfg))
        path=tmp_path/'plan.json'; path.write_text(json.dumps(plan))
        with pytest.raises(ValueError): pf.load_plan(path, root)
        return
    path=tmp_path/'plan.json'; path.write_text(json.dumps(plan))
    with pytest.raises(ValueError): pf.load_plan(path)


def test_existing_run_rejected_even_if_empty(tmp_path):
    plan=json.loads(PLAN.read_text()); root=tmp_path/'repo'; root.mkdir()
    for run in plan['runs']:
        dst=root/run['config']; dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((pf.ROOT/run['config']).read_bytes())
    (root/'configs/person5/experiment_matrix.json').write_bytes(
        (pf.ROOT/'configs/person5/experiment_matrix.json').read_bytes())
    (root/plan['runs'][0]['output_template'].format(seed=42)).mkdir(parents=True)
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='existing run output'): pf.load_plan(path,root)


@pytest.mark.parametrize('value', ['../escape', '/absolute', 'output/../../escape'])
def test_relative_paths_cannot_escape(value):
    with pytest.raises(ValueError): pf.local_path(value)


def fixture():
    # Existing permitted real fixture, with complete raw windows retained by M1.
    content=json.loads((pf.ROOT/'tests/fixtures/m1_real_inputs.json').read_text())
    return content


def tiny_rows():
    # Synthetic alignment fixture only; no neural outputs or research claims.
    row=dict(sample_id=json.dumps(['peterson2021using/exp1.csv','p',1]),
        experiment='peterson2021using/exp1.csv', participant='p',trial_index=1,kind='choice',
        inputs=dict(instruction='Choose',state='G or N',options=['G','N'],hist=[],h_used=0),
        choice=0,reward=None,bias=[None]*4,intensity=[None]*4)
    history=dict(experiment=row['experiment'],participant='p',trials=[dict(
        trial_index=1,options=['G','N'],current_decision='G',outcome='')])
    return {'train':[row],'val':[],'test':[]},[history],[dict(
        experiment=row['experiment'],participant='p',split='train')]


def test_missing_reward_is_masked_and_source_identity_preserved():
    parts,hist,folds=tiny_rows()
    assert pf.audit_rows(parts,hist,folds,2)=={parts['train'][0]['sample_id']:[]}
    cov=pf.coverage(parts)['train']
    assert cov['choice']==1 and cov['reward']==0
    assert cov['biases']['confirmation']['n']==0


@pytest.mark.parametrize('mutation', ['id','choice','reward','options','split','duplicate','future','grammar'])
def test_source_and_split_misalignment_rejected(mutation):
    parts,hist,folds=tiny_rows(); row=parts['train'][0]
    if mutation=='id': row['sample_id']=json.dumps([row['experiment'],'other',1])
    elif mutation=='choice': row['choice']=1
    elif mutation=='reward': row['reward']=17
    elif mutation=='options': row['inputs']['options'].reverse()
    elif mutation=='split': folds[0]['split']='val'
    elif mutation=='duplicate': hist.append(copy.deepcopy(hist[0]))
    elif mutation=='grammar': hist[0]['trials'][0]['outcome']='unsupported reward statement'
    elif mutation=='future':
        row['inputs']['hist']=[[0,'G','x','']];row['inputs']['h_used']=1
    with pytest.raises(ValueError): pf.audit_rows(parts,hist,folds,2)


def test_training_mode_refuses_before_loading_config_or_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(pf,'load_plan',lambda *a: pytest.fail('Train mode read config'))
    with pytest.raises(SystemExit) as error:
        pf.main(['--mode','train','--config','missing','--out',str(tmp_path/'new')])
    assert error.value.code==2
    assert not (tmp_path/'new').exists()


def test_dry_run_is_default_and_existing_evidence_cannot_be_overwritten(tmp_path, monkeypatch):
    root=tmp_path/'repo'; root.mkdir(); monkeypatch.setattr(pf,'ROOT',root)
    resolve=pf.local_path
    monkeypatch.setattr(pf,'local_path',lambda value:resolve(value,root))
    out=root/'output/integration/m6a_existing';out.mkdir(parents=True)
    sentinel=out/'sentinel';sentinel.write_text('preserve')
    with pytest.raises(SystemExit): pf.main(['--out','output/integration/m6a_existing'])
    assert sentinel.read_text()=='preserve'


def test_real_audit_preserves_exact_proposals_without_claiming_training():
    plan=pf.load_plan(PLAN)
    if not (pf.ROOT/plan['data_directory']/'dataset.json').exists():
        pytest.skip('Required frozen real cohort not installed; no synthetic replacement')
    result=pf.audit(plan)
    assert not result['training_authorized'] and not result['training_ready']
    for run in result['runs']:
        expected=pf.JointConfig(**json.loads((pf.ROOT/run['config']).read_text()))
        assert run['joint_config']==vars(expected)
        assert run['trained_tasks']==[]
        assert run['joint_config']['feedback_weight']==0
    assert result['coverage']['train']['reward']==300
    assert result['reward_normalization_preview']['fit_split']=='train'


def test_real_fixture_has_canonical_trial_and_assessment_units():
    rows=fixture()['examples']
    pf.validate_examples({'test':rows})
    assert {r['kind'] for r in rows}=={'choice','assessment'}
    assert all(r['choice'] is None and r['reward'] is None for r in rows if r['kind']=='assessment')


def test_symlink_escape_rejected_when_supported(tmp_path):
    root=tmp_path/'repo';root.mkdir();outside=tmp_path/'outside';outside.mkdir()
    try: (root/'linked').symlink_to(outside,target_is_directory=True)
    except OSError:
        import os
        import subprocess
        if os.name != 'nt': raise
        # Windows junctions do not require the symlink privilege.
        env={**os.environ,'BIASFORMER_TEST_LINK':str(root/'linked'),
             'BIASFORMER_TEST_TARGET':str(outside)}
        subprocess.run(['powershell','-NoProfile','-Command',
            'New-Item -ItemType Junction -Path $env:BIASFORMER_TEST_LINK '
            '-Target $env:BIASFORMER_TEST_TARGET | Out-Null'],env=env,check=True,
            capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    with pytest.raises(ValueError): pf.local_path('linked/data',root)
