"""Verify saved test inference, intervention inputs and auxiliary choice controls."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from src.reward.study import ACTION_COLS
from run_reward_study import data,digest,shifts
from person3 import save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='results/reward_study_v1')
    args=parser.parse_args();out=Path(args.out)
    selection=json.loads((out/'selection_locked.json').read_text())
    evaluation=json.loads((out/'evaluation.json').read_text())
    assert digest(out/'selection_locked.json')==evaluation['selection_file_sha256']
    test=data(out,'test');x=test['w5'];modified=test['masked'];valid=test['applicable']
    assert np.array_equal(x[:,ACTION_COLS],modified[:,ACTION_COLS],equal_nan=True)
    assert np.isfinite(x[valid,14]).all() and np.isnan(modified[valid,14]).all()
    assert np.array_equal(x[~valid],modified[~valid],equal_nan=True)
    result={'selection_unchanged':True,'real_rows':len(x),'intervention_rows':int(valid.sum()),
            'offers_and_action_features_unchanged':True,'previous_reward_removed_on_all_applicable_rows':True,
            'non_applicable_rows_unchanged':True}
    config=next(r['config'] for r in selection['all_validation'] if r['name']==selection['selected'])
    with threadpool_limits(limits=4):
        model=joblib.load(out/'models'/f"{selection['selected']}.joblib")
        predicted=model.predict(test[config['view']])
        np.testing.assert_allclose(predicted,np.load(out/'predictions'/f"{selection['selected']}_test.npy"),rtol=0,atol=1e-9)
        result['selected_saved_predictions_reproduced']=True
        if config['view']=='w5':
            result['selected_model_reward_mask_changes']=shifts(predicted[valid],model.predict(modified)[valid])
        # These are fixed auxiliary tabular policies, never the shared Person 2 model.
        policies={name:joblib.load(out/'models'/f'{name}.joblib') for name in
                  ['action_mixture_no_feedback','action_mixture_feedback']}
        result['auxiliary_choice_comparison']={}
        correct={}
        for name,policy in policies.items():
            probabilities=policy.predict_proba(x[valid]);actions=test['action'][valid]
            correct[name]=(probabilities.argmax(1)==actions).astype(float)
            result['auxiliary_choice_comparison'][name]={
                'n':int(valid.sum()),'accuracy':float(correct[name].mean()),
                'log_loss':float(-np.log(np.clip(probabilities[np.arange(len(actions)),actions],1e-15,1)).mean())}
        no_feedback=policies['action_mixture_no_feedback']
        result['no_reward_policy_mask_max_change']=float(abs(no_feedback.predict_proba(x[valid])-no_feedback.predict_proba(modified[valid])).max())
    participants,inverse=np.unique(test['participant'][valid],return_inverse=True)
    counts=np.bincount(inverse)
    diffs=correct['action_mixture_feedback']-correct['action_mixture_no_feedback']
    sums=np.bincount(inverse,weights=diffs);rng=np.random.default_rng(1719)
    samples=[]
    for _ in range(1000):
        draw=rng.integers(0,len(participants),len(participants));samples.append(sums[draw].sum()/counts[draw].sum())
    result['auxiliary_accuracy_difference_full_minus_no_reward']={
        'difference':float(diffs.mean()),'participant_bootstrap_95_ci':np.quantile(samples,[.025,.975]).tolist(),
        'replicates':1000,'seed':1719,'participants':len(participants)}
    result['scope']='Post-selection descriptive auxiliary-policy analysis on the same mask-applicable real test cohort; no retraining or selection change; NOT shared BiasFormer accuracy.'
    save(out/'inference_verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
