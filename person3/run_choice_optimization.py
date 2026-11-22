"""Optimize the auxiliary choice classifier; preserve cohorts and lock before test."""
import argparse,json,time
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from src.data import iter_histories,load_split_manifest
from src.reward.tabular import offer_features
from src.reward.study import canonical_options
from src.reward.adapters import get_adapter
from src.reward.choice import missed_reward,counterfactual_prefix,enriched_features,ChoiceMLP,ChoiceEnsemble,ChoiceColumns
from run_reward_study import data,digest
from person3 import save

PLAN=[dict(name='original_7853',family='original',rank=0),
      dict(name='rich_hgb_31_200',family='hgb',leaves=31,iterations=200,l2=10,rank=1),
      dict(name='rich_hgb_63_300',family='hgb',leaves=63,iterations=300,l2=20,rank=2),
      dict(name='rich_hgb_127_300',family='hgb',leaves=127,iterations=300,l2=30,rank=3),
      dict(name='rich_hgb_15_500',family='hgb',leaves=15,iterations=500,l2=10,rank=1),
      dict(name='rich_no_missed_31_200',family='hgb',leaves=31,iterations=200,l2=10,no_missed=True,rank=1),
      dict(name='rich_mlp_128_64',family='mlp',rank=3)]


def prepare(out,prior,histories='output/participant_histories.jsonl'):
    if (out/'prepared.json').exists():return
    manifest=load_split_manifest('results/split_manifest.json')
    old=json.loads((prior/'prepared.json').read_text())
    assert digest('results/split_manifest.json')==old['manifest_sha256']
    cached={s:data(prior,s) for s in ('train','val','test')};position={s:0 for s in cached}
    cf={s:[] for s in cached};adapter=get_adapter('peterson2021using/exp1.csv')
    for history in iter_histories(histories,'peterson2021using/exp1.csv'):
        split=manifest[history.key];records=[];eligible=[];offers=offer_features(history.instruction)
        for j,t in enumerate(history.trials):
            new=offer_features(t.state)
            if new:offers=new
            labels=canonical_options(t.options,offers);reward=adapter.extract(t.outcome)
            records.append((j==0 or bool(new),labels.index(t.action),np.nan if reward is None else reward.value,missed_reward(t.outcome)))
            if reward is not None:
                i=position[split];d=cached[split]
                assert str(d['participant'][i])==history.participant and d['trial'][i]==t.index
                assert d['action'][i]==labels.index(t.action) and d['y'][i]==reward.value
                position[split]+=1;eligible.append(j)
        features=list(counterfactual_prefix(records));cf[split].extend(features[j] for j in eligible)
    (out/'cache').mkdir(parents=True,exist_ok=True)
    for split,d in cached.items():
        assert position[split]==len(d['y'])
        x=enriched_features(d['w5'],d['action'],d['y'],d['participant'],np.asarray(cf[split]))
        np.savez_compressed(out/'cache'/f'{split}.npz',x=x,action=d['action'],participant=d['participant'],trial=d['trial'],eligible=d['applicable'])
        print('Prepared',split,len(x),'rows',x.shape[1],'features',flush=True)
    save(out/'prepared.json',{'prior_provenance':old,'target':'canonical next choice','primary_cohort':'same previous-reward-observed/mask-applicable cohort as reported 78.53%',
        'source_sha256':digest(histories),'feature_count':x.shape[1],
        'feature_layout':{'existing_w5':[0,28],'offer_and_history_differences':[28,38],'lag_action_reward_pairs':[38,46],'personal_prefix':[46,51],'previous_missed_feedback':[51,60]},
        'personalization':'previous reward-eligible rows only; no participant ID feature; chronological observed-history evaluation, not free-running rollout'})
    save(out/'plan.json',{'models':PLAN,'ensemble':'mean of the three best new models on validation at threshold 0.5',
        'threshold_grid':np.linspace(.35,.65,13).tolist(),'selection':'highest eligible validation accuracy; tie within 0.0005 prefers lower complexity then log loss',
        'test':'reused held-out participants; only evaluated after selection lock; no test tuning','goal_accuracy':.90})


def load(out,s):
    with np.load(out/'cache'/f'{s}.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}


def scores(y,p,threshold=.5):
    return {'n':len(y),'accuracy':float(((p>=threshold)==y).mean()),
            'log_loss':float(-(y*np.log(np.clip(p,1e-12,1))+(1-y)*np.log(np.clip(1-p,1e-12,1))).mean()),
            'brier':float(np.mean((p-y)**2))}


def train(out,prior):
    if (out/'selection_locked.json').exists():return
    tr,va=load(out,'train'),load(out,'val');results=[]
    (out/'models').mkdir(exist_ok=True);(out/'predictions').mkdir(exist_ok=True)
    with threadpool_limits(limits=4):
        for config in PLAN:
            name=config['name'];record=out/'models'/f'{name}.json';path=out/'models'/f'{name}.joblib'
            if record.exists():results.append(json.loads(record.read_text()));continue
            started=time.monotonic();print('Training',name,flush=True)
            if config['family']=='original':
                original=joblib.load(prior/'models/action_mixture_feedback.joblib').policy
                model=ChoiceColumns(original,list(range(28)))
            elif config['family']=='hgb':
                columns=list(range(51 if config.get('no_missed') else tr['x'].shape[1]))
                model=ChoiceColumns(HistGradientBoostingClassifier(max_iter=config['iterations'],max_leaf_nodes=config['leaves'],
                    l2_regularization=config['l2'],learning_rate=.06,min_samples_leaf=100,random_state=42,early_stopping=False).fit(tr['x'][:,columns],tr['action']),columns)
            else:model=ChoiceMLP().fit(tr['x'],tr['action'],va['x'],va['action'],va['eligible'])
            p=model.predict_proba(va['x'])[:,1];np.save(out/'predictions'/f'{name}_val.npy',p)
            result={'name':name,'config':config,'val':scores(va['action'][va['eligible']],p[va['eligible']]),'seconds':time.monotonic()-started}
            if hasattr(model,'training_history'):result['training_history']=model.training_history
            joblib.dump(model,path);save(record,result);results.append(result)
            print(name,result['val'],flush=True)
        top=sorted([r for r in results if r['name']!='original_7853'],key=lambda r:(-r['val']['accuracy'],r['val']['log_loss']))[:3]
        ensemble=ChoiceEnsemble([joblib.load(out/'models'/f"{r['name']}.joblib") for r in top])
        p=np.mean([np.load(out/'predictions'/f"{r['name']}_val.npy") for r in top],axis=0)
        name='validation_top3_ensemble';joblib.dump(ensemble,out/'models'/f'{name}.joblib');np.save(out/'predictions'/f'{name}_val.npy',p)
        result={'name':name,'config':{'members':[r['name'] for r in top],'rank':4},'val':scores(va['action'][va['eligible']],p[va['eligible']])}
        save(out/'models'/f'{name}.json',result);results.append(result)
    candidates=[]
    for r in results:
        p=np.load(out/'predictions'/f"{r['name']}_val.npy")
        for threshold in np.linspace(.35,.65,13):
            candidates.append({'name':r['name'],'threshold':float(threshold),'rank':r['config']['rank'],
                **scores(va['action'][va['eligible']],p[va['eligible']],threshold)})
    maximum=max(c['accuracy'] for c in candidates)
    winner=min([c for c in candidates if c['accuracy']>=maximum-.0005],key=lambda c:(c['rank'],c['log_loss'],abs(c['threshold']-.5),-c['accuracy']))
    save(out/'selection_locked.json',{'selected':winner,'test_used':False,'models':results,'threshold_candidates':candidates})
    print('SELECTION LOCKED',winner,flush=True)


def bootstrap(y,p,old,participants):
    ids,inv=np.unique(participants,return_inverse=True);n=np.bincount(inv)
    correct=np.bincount(inv,weights=(p==y));delta=np.bincount(inv,weights=(p==y).astype(float)-(old==y))
    rng=np.random.default_rng(1719);sample=[]
    for _ in range(1000):
        draw=rng.integers(0,len(ids),len(ids));sample.append([correct[draw].sum()/n[draw].sum(),delta[draw].sum()/n[draw].sum()])
    return {'participants':len(ids),'replicates':1000,'seed':1719,'accuracy_ci':np.quantile(sample,[.025,.975],axis=0)[:,0].tolist(),
            'paired_accuracy_gain_ci':np.quantile(sample,[.025,.975],axis=0)[:,1].tolist()}


def evaluate(out):
    if (out/'evaluation.json').exists():return
    lock=json.loads((out/'selection_locked.json').read_text());test=load(out,'test');valid=test['eligible'];results={}
    with threadpool_limits(limits=4):
        for item in lock['models']:
            name=item['name'];model=joblib.load(out/'models'/f'{name}.joblib');p=model.predict_proba(test['x'])[:,1]
            np.save(out/'predictions'/f'{name}_test.npy',p)
            threshold=lock['selected']['threshold'] if name==lock['selected']['name'] else .5
            results[name]={'primary':scores(test['action'][valid],p[valid],threshold),'all_reward_eligible':scores(test['action'],p,threshold),'threshold':threshold}
    old=np.load(out/'predictions/original_7853_test.npy')
    assert abs(scores(test['action'][valid],old[valid])['accuracy']-.7852625937834941)<1e-12
    best=np.load(out/'predictions'/f"{lock['selected']['name']}_test.npy")
    interval=bootstrap(test['action'][valid],(best[valid]>=lock['selected']['threshold']).astype(int),(old[valid]>=.5).astype(int),test['participant'][valid])
    repeat=scores(test['action'][valid],test['x'][valid,11])
    save(out/'evaluation.json',{'selected':lock['selected'],'selection_sha256':digest(out/'selection_locked.json'),'models':results,
        'uncertainty':interval,'repeat_previous_action':repeat,'target_90_reached':results[lock['selected']['name']]['primary']['accuracy']>=.9,
        'scope':'auxiliary choice classifier on unchanged real Peterson cohort; not shared Person 2 Transformer; reused test cohort'})
    print('EVALUATION',results[lock['selected']['name']],interval,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='results/choice_optimization_v1')
    parser.add_argument('--prior',default='results/reward_study_v1');parser.add_argument('--stage',choices=['all','prepare','train','evaluate'],default='all')
    parser.add_argument('--histories',default='output/participant_histories.jsonl',help='Existing Person 1 histories; no preprocessing or re-splitting')
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);prior=Path(args.prior)
    if args.stage in ('prepare','all'):prepare(out,prior,args.histories)
    if args.stage in ('train','all'):train(out,prior)
    if args.stage in ('evaluate','all'):evaluate(out)


if __name__=='__main__':main()
