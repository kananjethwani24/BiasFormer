"""Second validation-only search; freeze selection before one selected-model test."""
import argparse,json,time
from pathlib import Path
import joblib
import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits
from src.reward.choice import ChoiceMLP
from src.reward.choice_ensemble import WeightedChoiceEnsemble
from run_choice_optimization import load,scores,bootstrap
from run_reward_study import digest
from person3 import save

PLAN=[{'name':f'xgb_depth{d}','family':'xgb','depth':d} for d in (4,6,8)]+[
    {'name':'mlp_256_128','family':'mlp','hidden':[256,128],'seed':42},
    {'name':'mlp_128_64_seed7','family':'mlp','hidden':[128,64],'seed':7}]


def train(out,prior):
    if (out/'selection_locked.json').exists():return
    for folder in ('models','predictions'): (out/folder).mkdir(parents=True,exist_ok=True)
    save(out/'plan.json',{'models':PLAN,'xgb_common':{'n_estimators':1200,'learning_rate':.04,'early_stopping_rounds':60,
        'eval_metric':'logloss','min_child_weight':20,'reg_lambda':10,'reg_alpha':.1,'subsample':.85,'colsample_bytree':.9,'n_jobs':4,'tree_method':'hist'},
        'ensembles':'best new model at validation threshold 0.5 mixed with prior MLP at weights 0.25/0.5/0.75',
        'threshold_grid':np.linspace(.4,.6,21).tolist(),'selection':'maximum eligible validation accuracy; retain prior if within 0.0005; break other ties by log loss then proximity to 0.5',
        'test_policy':'one selected model evaluated only after selection freeze; reused cohort, no test tuning',
        'scope':'same 60 inference-available features and same participant split as choice_optimization_v1'})
    tr,va=load(prior,'train'),load(prior,'val');valid=va['eligible'];records=[]
    old=joblib.load(prior/'best_choice_model.joblib')['model']
    p=old.predict_proba(va['x'])[:,1]
    joblib.dump(old,out/'models/prior_mlp.joblib');np.save(out/'predictions/prior_mlp_val.npy',p)
    records.append({'name':'prior_mlp','config':{'family':'prior'},'val':scores(va['action'][valid],p[valid])})
    with threadpool_limits(limits=4):
        for config in PLAN:
            name=config['name'];record=out/'models'/f'{name}.json'
            if record.exists():records.append(json.loads(record.read_text()));continue
            started=time.monotonic();print('Training',name,flush=True)
            if config['family']=='xgb':
                model=xgb.XGBClassifier(n_estimators=1200,max_depth=config['depth'],learning_rate=.04,
                    early_stopping_rounds=60,eval_metric='logloss',min_child_weight=20,reg_lambda=10,reg_alpha=.1,
                    subsample=.85,colsample_bytree=.9,n_jobs=4,tree_method='hist',random_state=42)
                model.fit(tr['x'],tr['action'],eval_set=[(va['x'][valid],va['action'][valid])],verbose=False)
            else:
                model=ChoiceMLP(seed=config['seed']);model.hidden=tuple(config['hidden'])
                model.fit(tr['x'],tr['action'],va['x'],va['action'],valid)
            p=model.predict_proba(va['x'])[:,1]
            result={'name':name,'config':config,'val':scores(va['action'][valid],p[valid]),'seconds':time.monotonic()-started}
            if hasattr(model,'best_iteration'):result['best_iteration']=model.best_iteration
            if hasattr(model,'training_history'):result['training_history']=model.training_history
            joblib.dump(model,out/'models'/f'{name}.joblib');np.save(out/'predictions'/f'{name}_val.npy',p)
            save(record,result);records.append(result);print(name,result['val'],flush=True)
    best_new=max(records[1:],key=lambda r:r['val']['accuracy'])
    new=joblib.load(out/'models'/f"{best_new['name']}.joblib")
    pold=np.load(out/'predictions/prior_mlp_val.npy');pnew=np.load(out/'predictions'/f"{best_new['name']}_val.npy")
    for weight in (.25,.5,.75):
        name=f'ensemble_new_{weight}';model=WeightedChoiceEnsemble([new,old],[weight,1-weight]);p=weight*pnew+(1-weight)*pold
        joblib.dump(model,out/'models'/f'{name}.joblib');np.save(out/'predictions'/f'{name}_val.npy',p)
        records.append({'name':name,'config':{'new_model':best_new['name'],'new_weight':weight},'val':scores(va['action'][valid],p[valid])})
    candidates=[]
    for r in records:
        p=np.load(out/'predictions'/f"{r['name']}_val.npy")
        for threshold in np.linspace(.4,.6,21):
            candidates.append({'name':r['name'],'threshold':float(threshold),**scores(va['action'][valid],p[valid],threshold)})
    best=min(candidates,key=lambda r:(-r['accuracy'],r['log_loss'],abs(r['threshold']-.5)))
    previous=next(r for r in candidates if r['name']=='prior_mlp' and r['threshold']==.5)
    if previous['accuracy']>=best['accuracy']-.0005:best=previous
    save(out/'selection_locked.json',{'selected':best,'models':records,'validation_candidates':candidates,'test_used_for_selection':False})
    print('LOCKED',best,flush=True)


def evaluate(out,prior):
    if (out/'evaluation.json').exists() and (out/'artifact_verification.json').exists():return
    lock=json.loads((out/'selection_locked.json').read_text());selected=lock['selected'];te=load(prior,'test');valid=te['eligible']
    model=joblib.load(out/'models'/f"{selected['name']}.joblib")
    with threadpool_limits(limits=4):p=model.predict_proba(te['x'])[:,1]
    old=np.load(prior/'predictions/rich_mlp_128_64_test.npy')
    baseline=scores(te['action'][valid],old[valid]);assert abs(baseline['accuracy']-.8036575562700965)<1e-12
    primary=scores(te['action'][valid],p[valid],selected['threshold'])
    uncertainty=bootstrap(te['action'][valid],(p[valid]>=selected['threshold']).astype(int),(old[valid]>=.5).astype(int),te['participant'][valid])
    result={'selected':selected,'primary':primary,'all_reward_eligible':scores(te['action'],p,selected['threshold']),
        'previous_model':baseline,'uncertainty':uncertainty,'target_90_reached':primary['accuracy']>=.9,
        'selection_sha256':digest(out/'selection_locked.json'),'xgboost_version':xgb.__version__,
        'scope':'real auxiliary choice prediction, same 74640 decisions; reused test participants; not full BiasFormer'}
    np.save(out/'predictions/selected_test.npy',p)
    joblib.dump({'model':model,'threshold':selected['threshold'],'feature_count':60,'feature_source':'src.reward.choice'},out/'selected_choice_model.joblib')
    # Verify the exported model at realistic float32 tolerance, with exact decisions.
    with threadpool_limits(limits=4):reloaded=joblib.load(out/'selected_choice_model.joblib')['model'].predict_proba(te['x'])[:,1]
    np.testing.assert_allclose(p,reloaded,atol=1e-6,rtol=1e-6)
    np.testing.assert_array_equal(p>=selected['threshold'],reloaded>=selected['threshold'])
    save(out/'artifact_verification.json',{'model_sha256':digest(out/'selected_choice_model.joblib'),'identical_reloaded_decisions':True,'rows':len(p)})
    save(out/'evaluation.json',result)
    print('TEST',result,flush=True)


def report(out):
    r=json.loads((out/'evaluation.json').read_text());lock=json.loads((out/'selection_locked.json').read_text());ci=r['uncertainty']
    lines=['# Second choice optimization round','',
        f"Selected: **{r['selected']['name']}**; frozen threshold {r['selected']['threshold']:.2f}.",
        f"Same-cohort test accuracy: **{100*r['primary']['accuracy']:.3f}%**; previous model **{100*r['previous_model']['accuracy']:.3f}%**.",
        f"Change: **{100*(r['primary']['accuracy']-r['previous_model']['accuracy']):+.3f} percentage points**. 90% target reached: **{r['target_90_reached']}**.",'',
        f"Accuracy 95% participant-bootstrap interval: {100*ci['accuracy_ci'][0]:.3f}% to {100*ci['accuracy_ci'][1]:.3f}%. Paired gain interval: {100*ci['paired_accuracy_gain_ci'][0]:+.3f} to {100*ci['paired_accuracy_gain_ci'][1]:+.3f} percentage points (1,000 draws, seed 1719; fixed fitted models).",'',
        f"The primary cohort remains {r['primary']['n']:,} decisions from {ci['participants']:,} participants. All {r['all_reward_eligible']['n']:,} reward-eligible decisions, including first choices: {100*r['all_reward_eligible']['accuracy']:.3f}% accuracy.",'',
        'This is an auxiliary human-choice classifier, not the shared BiasFormer Transformer. No cohort filtering, train/test overlap, current/future outcomes or test-based model selection was introduced. Participant IDs are not features. The same test set has now been reused across rounds; these are exploratory development results, not independent confirmation. More model capacity does not guarantee 90% predictability, and these results do not establish an absolute performance ceiling.','',
        '## Methods','',
        'Three XGBoost classifiers used depths 4/6/8, up to 1,200 histogram-boosted trees, learning rate 0.04, row sampling 0.85, feature sampling 0.9, child weight 20, L1 0.1 and L2 10. Early stopping used validation log loss with patience 60; no test labels entered fitting. Two further neural classifiers used hidden widths 256/128 and 128/64 with a new seed. Three weighted ensembles combined the best new validation model with the prior neural model. Thresholds 0.40–0.60 were compared on validation only. The prior model was retained if within 0.05 percentage points of the highest validation accuracy.','',
        'XGBoost sklearn prediction uses its validation-selected best iteration: [official documentation](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html). Installed version: '+r['xgboost_version']+'.','',
        '## Validation comparisons (threshold 0.5)','']
    for item in lock['models']:lines.append(f"- {item['name']}: {100*item['val']['accuracy']:.3f}% accuracy; log loss {item['val']['log_loss']:.6f}.")
    lines += ['',f"Selected validation accuracy after threshold selection: {100*r['selected']['accuracy']:.3f}%. Selection hash: `{r['selection_sha256']}`.",'',
        '## Files and reproduction','',
        '`selected_choice_model.joblib` contains the fitted model and frozen threshold. It accepts the same 60-column inputs from `src/reward/choice.py`. `evaluation.json` contains test scores and intervals; `selection_locked.json` contains all validation choices. Previous studies and models are preserved. The exported bundle was reloaded and reproduced every test decision.','',
        'Run from the project root: `python run_choice_boosting.py`. Completed stages resume. For a fresh run use `python run_choice_boosting.py --out results/choice_boosting_reproduction`. XGBoost 3.2.0 is required in addition to the existing requirements. No Git operations were performed.']
    if (out/'software_tests.log').exists():
        lines += ['','## Software validation','','```text',(out/'software_tests.log').read_text(encoding='utf-8',errors='replace').strip(),'```']
    if (out/'validation_error_diagnostic.json').exists():
        diagnostic=json.loads((out/'validation_error_diagnostic.json').read_text())
        lines += ['','## Previous-model error diagnostic (validation only)','',
            'Groups below use the actual outcome to explain errors after prediction. They are not inference-time groups or alternative headline accuracies.']
        for group,values in diagnostic.items():
            lines.append(f"- {group}: {values['n']:,} decisions; {100*values['accuracy']:.2f}% accuracy.")
        lines += ['','The previous model predicts repeated choices much better than switches. This identifies an empirical weakness, not a proof that higher overall accuracy is impossible. Reporting accuracy on repeated choices alone would change the benchmark.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='results/choice_boosting_v2');parser.add_argument('--prior',default='results/choice_optimization_v1')
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);prior=Path(args.prior)
    train(out,prior);evaluate(out,prior);report(out)


if __name__=='__main__':main()
