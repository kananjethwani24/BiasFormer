"""Compare adaptive history and stay/switch learners on the frozen participant split."""
import argparse,json,time
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from src.reward.choice import ChoiceMLP
from src.reward.switching import adaptive_features,SwitchPolicy,PrefixColumns
from src.reward.choice_ensemble import WeightedChoiceEnsemble
from run_choice_optimization import load,scores,bootstrap
from run_reward_study import digest
from person3 import save

PLAN=[{'name':'adaptive_direct_mlp','family':'mlp','switch':False},
      {'name':'switch_mlp','family':'mlp','switch':True},
      {'name':'switch_hgb63','family':'hgb','switch':True,'leaves':63},
      {'name':'switch_hgb127','family':'hgb','switch':True,'leaves':127}]


def dataset(prior,split):
    d=load(prior,split);d['x']=adaptive_features(d['x'],d['action'],d['participant']);return d


def train(out,prior):
    if (out/'selection_locked.json').exists():return
    for name in ('models','predictions'):(out/name).mkdir(parents=True,exist_ok=True)
    save(out/'plan.json',{'models':PLAN,'thresholds':np.linspace(.4,.6,21).tolist(),
        'ensemble':'three weights 0.25/0.5/0.75 combining best new validation learner with prior model',
        'selection':'maximum primary validation accuracy; retain prior within 0.0005; other ties lower log loss then threshold nearest 0.5',
        'cohort':'unchanged previous-reward-observed cohort; first decisions use prior fallback in switch models',
        'personalization':'online observed-history updates; target choice enters state only after its features are emitted'})
    tr,va=dataset(prior,'train'),dataset(prior,'val');valid=va['eligible'];original=joblib.load(prior/'best_choice_model.joblib')['model']
    fallback=PrefixColumns(original);records=[]
    with threadpool_limits(limits=4):
        p=fallback.predict_proba(va['x'])[:,1];np.save(out/'predictions/prior_val.npy',p);joblib.dump(fallback,out/'models/prior.joblib')
        records.append({'name':'prior','config':{},'val':scores(va['action'][valid],p[valid])})
        for config in PLAN:
            name=config['name'];record=out/'models'/f'{name}.json'
            if record.exists():records.append(json.loads(record.read_text()));continue
            start=time.monotonic();print('Training',name,flush=True)
            train_mask=tr['eligible'] if config['switch'] else np.ones(len(tr['x']),dtype=bool)
            val_mask=valid if config['switch'] else np.ones(len(va['x']),dtype=bool)
            y=(tr['action']!=tr['x'][:,11]).astype(int) if config['switch'] else tr['action']
            yv=(va['action']!=va['x'][:,11]).astype(int) if config['switch'] else va['action']
            if config['family']=='mlp':
                estimator=ChoiceMLP().fit(tr['x'][train_mask],y[train_mask],va['x'][val_mask],yv[val_mask],
                    np.ones(val_mask.sum(),dtype=bool) if config['switch'] else valid)
            else:
                estimator=HistGradientBoostingClassifier(max_iter=400,max_leaf_nodes=config['leaves'],learning_rate=.05,
                    min_samples_leaf=100,l2_regularization=20,early_stopping=False,random_state=42).fit(tr['x'][train_mask],y[train_mask])
            model=SwitchPolicy(estimator,original) if config['switch'] else estimator
            p=model.predict_proba(va['x'])[:,1]
            result={'name':name,'config':config,'val':scores(va['action'][valid],p[valid]),'seconds':time.monotonic()-start}
            if hasattr(estimator,'training_history'):result['training_history']=estimator.training_history
            save(record,result);joblib.dump(model,out/'models'/f'{name}.joblib');np.save(out/'predictions'/f'{name}_val.npy',p)
            records.append(result);print(name,result['val'],flush=True)
    top=max(records[1:],key=lambda r:r['val']['accuracy']);new=joblib.load(out/'models'/f"{top['name']}.joblib")
    a=np.load(out/'predictions'/f"{top['name']}_val.npy");b=np.load(out/'predictions/prior_val.npy')
    for w in (.25,.5,.75):
        name=f'ensemble_{w}';model=WeightedChoiceEnsemble([new,fallback],[w,1-w]);p=w*a+(1-w)*b
        joblib.dump(model,out/'models'/f'{name}.joblib');np.save(out/'predictions'/f'{name}_val.npy',p)
        records.append({'name':name,'config':{'new':top['name'],'weight':w},'val':scores(va['action'][valid],p[valid])})
    candidates=[]
    for r in records:
        p=np.load(out/'predictions'/f"{r['name']}_val.npy")
        for threshold in np.linspace(.4,.6,21):
            candidates.append({'name':r['name'],'threshold':float(threshold),**scores(va['action'][valid],p[valid],threshold)})
    selected=min(candidates,key=lambda r:(-r['accuracy'],r['log_loss'],abs(r['threshold']-.5)))
    previous=next(c for c in candidates if c['name']=='prior' and c['threshold']==.5)
    if previous['accuracy']>=selected['accuracy']-.0005:selected=previous
    save(out/'selection_locked.json',{'selected':selected,'models':records,'candidates':candidates,'test_used':False})
    print('LOCKED',selected,flush=True)


def evaluate(out,prior):
    if (out/'evaluation.json').exists():return
    lock=json.loads((out/'selection_locked.json').read_text());selected=lock['selected'];te=dataset(prior,'test');valid=te['eligible']
    model=joblib.load(out/'models'/f"{selected['name']}.joblib")
    with threadpool_limits(limits=4):p=model.predict_proba(te['x'])[:,1]
    previous=np.load(prior/'predictions/rich_mlp_128_64_test.npy')
    primary=scores(te['action'][valid],p[valid],selected['threshold']);old=scores(te['action'][valid],previous[valid])
    assert abs(old['accuracy']-.8036575562700965)<1e-12
    ci=bootstrap(te['action'][valid],(p[valid]>=selected['threshold']).astype(int),(previous[valid]>=.5).astype(int),te['participant'][valid])
    groups={}
    for label,mask in [('repeat',valid&(te['action']==te['x'][:,11])),('switch',valid&(te['action']!=te['x'][:,11]))]:
        groups[label]={'new':scores(te['action'][mask],p[mask],selected['threshold']),'prior':scores(te['action'][mask],previous[mask])}
    joblib.dump({'model':model,'threshold':selected['threshold'],'feature_count':te['x'].shape[1],
        'builder':'src.reward.switching.adaptive_features applied to prior 60-column features'},out/'selected_model.joblib')
    with threadpool_limits(limits=4):q=joblib.load(out/'selected_model.joblib')['model'].predict_proba(te['x'])[:,1]
    np.testing.assert_allclose(p,q,atol=1e-6,rtol=1e-6);np.testing.assert_array_equal(p>=selected['threshold'],q>=selected['threshold'])
    np.save(out/'predictions/selected_test.npy',p)
    save(out/'evaluation.json',{'selected':selected,'primary':primary,'prior':old,'all_reward_eligible':scores(te['action'],p,selected['threshold']),
        'uncertainty':ci,'diagnostic_groups':groups,'selection_sha256':digest(out/'selection_locked.json'),
        'model_sha256':digest(out/'selected_model.joblib'),'reloaded_decisions_identical':True,'feature_count':te['x'].shape[1],
        'scope':'same reused test cohort, auxiliary classifier, not Person 2 Transformer'})
    print('TEST',primary,ci,flush=True)


def report(out):
    r=json.loads((out/'evaluation.json').read_text());lock=json.loads((out/'selection_locked.json').read_text());ci=r['uncertainty']
    text=['# Adaptive stay/switch study','',f"Selected model: **{r['selected']['name']}**.",
        f"Same-cohort test accuracy: **{100*r['primary']['accuracy']:.3f}%**, versus **{100*r['prior']['accuracy']:.3f}%** previously.",
        f"Gain: **{100*(r['primary']['accuracy']-r['prior']['accuracy']):+.3f} percentage points**.",
        f"95% participant-bootstrap accuracy interval: {100*ci['accuracy_ci'][0]:.3f}%–{100*ci['accuracy_ci'][1]:.3f}%; paired gain interval {100*ci['paired_accuracy_gain_ci'][0]:+.3f}–{100*ci['paired_accuracy_gain_ci'][1]:+.3f} points.",'',
        f"Primary cohort: {r['primary']['n']:,} choices from {ci['participants']:,} participants. All reward-eligible test decisions: {100*r['all_reward_eligible']['accuracy']:.3f}% over {r['all_reward_eligible']['n']:,} decisions. No easy-case filtering was used.",'',
        '## Approach','',
        'Added past-only participant switch rates conditioned on previous regret, negative/positive received reward, and previous action; rolling switch rates over 20 completed eligible decisions; and payoff/value differences oriented relative to the previous choice. Counts are updated only after emitting the current input. The resulting input has 86 columns. Personal state resets between participants, not between tasks; no participant ID is a model feature.',
        'Compared direct adaptive choice prediction against three binary switch classifiers (neural, 63-leaf and 127-leaf gradient boosting). Switch labels are training targets only. At inference a switch probability is converted to the canonical action probability using the known previous action. First decisions fall back to the prior choice model. Three ensembles mix the best new validation candidate with the prior model.',
        'A stay/switch target is a reparameterization of the same binary choice problem, not new information. It may improve how the model learns, but cannot itself guarantee higher accuracy. No class rebalancing was used to inflate switch recall at the expense of the stated accuracy objective.',
        'Models and thresholds were selected on validation. The prior model is retained if within 0.05 percentage points of the highest validation accuracy. Only the frozen selection was evaluated on test. Training/validation/test participants are unchanged. The test cohort has been repeatedly reused, so this is exploratory evidence rather than independent confirmation. Bootstrap uses 1,000 participant draws, seed 1719, with fitted weights held fixed. No full BiasFormer Transformer accuracy is claimed.','',
        '## Validation comparisons (threshold 0.5)','']
    for item in lock['models']:text.append(f"- {item['name']}: {100*item['val']['accuracy']:.3f}% accuracy; log loss {item['val']['log_loss']:.6f}.")
    text += ['',f"Frozen threshold: {r['selected']['threshold']:.3f}; selected validation accuracy {100*r['selected']['accuracy']:.3f}%.",'','## Error diagnostics','',
        'The following groups are defined by the actual test outcome after prediction, not used to choose a model or filter its reported overall accuracy.']
    for label,g in r['diagnostic_groups'].items():text.append(f"- {label}: new {100*g['new']['accuracy']:.2f}%, prior {100*g['prior']['accuracy']:.2f}%, N={g['new']['n']:,}.")
    text += ['','## Files and reproduction','',
        '`selected_model.joblib` holds the fitted model, frozen threshold and feature-builder reference. Reload verification reproduced all test decisions. `evaluation.json` records metrics, hashes and uncertainty; `selection_locked.json` records validation choices. Prior studies remain unchanged. No Git operations were performed.',
        'From the project root run `python run_switch_optimization.py`. Completed stages resume. A separate complete run uses `python run_switch_optimization.py --out results/switch_reproduction`. The existing choice-study cache is required. This uses observed earlier human choices at inference, not the model’s own simulated choices.']
    if (out/'software_tests.log').exists():text+=['','## Software tests','','```text',(out/'software_tests.log').read_text().strip(),'```']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='results/switch_optimization_v3');parser.add_argument('--prior',default='results/choice_optimization_v1')
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);prior=Path(args.prior)
    train(out,prior);evaluate(out,prior);report(out)


if __name__=='__main__':main()
