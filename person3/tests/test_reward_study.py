from dataclasses import replace
import numpy as np
import pytest
from src.data import history_from_dict
from src.reward.study import (study_rows,state_features,canonical_options,FEATURE_NAMES,
    ACTION_COLS,REWARD_COLS,action_design,cluster_bootstrap,TorchRegressor,ActionMixture)


def history():
    return history_from_dict(dict(experiment='peterson2021using/exp1.csv',participant='p',
        instruction='Option A delivers 10 points with 100% chance. Option B delivers 2 points with 100% chance.',
        trials=[dict(trial_index=i,state='You press',options=['A','B'],current_decision=a,
            outcome=f'You receive {r} points by selecting this option.') for i,(a,r) in enumerate([('A',8),('B',1),('A',9)])]))


def test_current_future_targets_never_enter_inputs():
    h=history();before=list(study_rows(h))[1]
    changed=replace(h,trials=(h.trials[0],replace(h.trials[1],action='A',outcome='You receive 100 points by selecting this option.'),
        replace(h.trials[2],state='future',action='B',outcome='future')))
    after=list(study_rows(changed))[1]
    for w in (1,3,5):np.testing.assert_equal(before['x'][w],after['x'][w])
    np.testing.assert_equal(before['masked'],after['masked'])


def test_canonical_actions_depend_on_offers_not_letters():
    offers={'Z':[2,2,2,2,0],'A':[10,10,10,10,0]}
    assert canonical_options(('A','Z'),offers)==('Z','A')


def test_mask_reconstructs_all_reward_features_and_preserves_actions():
    row=list(study_rows(history()))[1]
    assert row['mask_applicable'] and len(row['masked'])==len(FEATURE_NAMES)==28
    np.testing.assert_equal(row['x'][5][ACTION_COLS],row['masked'][ACTION_COLS])
    assert row['x'][5][14]==8 and np.isnan(row['masked'][14])
    # Higher-paying action A is canonical action b; its learned Q is reset to the initial task value.
    assert row['x'][5][25]==pytest.approx(9.6) and row['masked'][25]==10
    assert row['x'][5][26]==-2 and np.isnan(row['masked'][26])


def test_windows_include_only_requested_past_trials():
    rows=list(study_rows(history()))
    assert rows[2]['x'][1][17]==1 and rows[2]['x'][3][17]==2


def test_new_problem_resets_rpe_and_counts():
    h=history();changed=replace(h,trials=(h.trials[0],replace(h.trials[1],state=h.instruction)))
    row=list(study_rows(changed))[1]
    assert row['x'][5][0]==0 and row['x'][5][17]==0 and not row['mask_applicable']


def test_candidate_action_view_is_equivariant():
    x=list(study_rows(history()))[2]['x'][5][None,:]
    a=action_design(x,0);b=action_design(x,1)
    np.testing.assert_equal(a[:,1:6],b[:,6:11])
    np.testing.assert_equal(a[:,6:11],b[:,1:6])


def test_cluster_bootstrap_paired_identical_models():
    y=np.array([1.,2.,5.,7.]);p=np.array([2.,2.,4.,6.]);ids=np.array(['a','a','b','b'])
    r=cluster_bootstrap(y,p,ids,p,reps=50)
    assert r['participants']==2
    assert r['intervals']['rmse_difference_vs_reference']==[0.,0.]
    assert r==cluster_bootstrap(y,p,ids,p,reps=50)


@pytest.mark.parametrize('loss',['mse','huber'])
def test_small_reward_heads_fit_and_reload(loss,tmp_path):
    import joblib
    rng=np.random.default_rng(9);x=rng.normal(size=(32,3)).astype('float32');x[0,0]=np.nan;y=np.nan_to_num(x[:,0])*2
    model=TorchRegressor(hidden=(8,),loss=loss,epochs=2).fit(x,y,x,y)
    p=model.predict(x);assert np.isfinite(p).all()
    joblib.dump(model,tmp_path/'model.joblib');np.testing.assert_allclose(joblib.load(tmp_path/'model.joblib').predict(x),p)


def test_no_reward_model_is_invariant_and_action_mixture_marginalizes(tmp_path):
    import joblib
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(18)
    x=rng.normal(size=(220,28)).astype('float32')
    x[:,11]=rng.integers(-1,2,len(x));actions=rng.integers(0,2,len(x))
    y=x[:,1]+actions*3+rng.normal(size=len(x))
    changed=x.copy();changed[:,REWARD_COLS]=np.nan
    with threadpool_limits(limits=2):
        model=ActionMixture(feedback=False).fit(x,y,actions)
        p=model.predict(x)
        np.testing.assert_array_equal(p,model.predict(changed))
        np.testing.assert_allclose(p,(model.predict_proba(x)*model.action_values(x)).sum(axis=1))
        np.testing.assert_allclose(model.predict_proba(x).sum(axis=1),1)
        joblib.dump(model,tmp_path/'mixture.joblib')
        np.testing.assert_array_equal(p,joblib.load(tmp_path/'mixture.joblib').predict(x))
