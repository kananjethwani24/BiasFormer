"""Real pre-decision reward regression; not a shared Transformer or choice model."""
import argparse,json,hashlib,platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from threadpoolctl import threadpool_limits
import joblib
from src.data import iter_histories,load_split_manifest
from src.reward.tabular import feature_rows,FEATURE_NAMES
from person3 import save


def metrics(y,p):
    return dict(n=len(y),mse=float(mean_squared_error(y,p)),rmse=float(mean_squared_error(y,p)**.5),
        mae=float(mean_absolute_error(y,p)),r2=float(r2_score(y,p)),
        rmse_over_target_std=float(mean_squared_error(y,p)**.5/np.std(y)))


def run(histories,manifest_path,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    save(out/'summary.json',{'status':'INCOMPLETE'})
    manifest=load_split_manifest(manifest_path)
    data={s:{'x':[],'y':[],'participant':[]} for s in ['train','val','test']}
    seen=set()
    for h in iter_histories(histories,'peterson2021using/exp1.csv'):
        if h.key in seen:raise ValueError('Duplicate history')
        seen.add(h.key);split=manifest[h.key]
        for trial,x,y in feature_rows(h):
            if y is not None:
                data[split]['x'].append(x);data[split]['y'].append(y);data[split]['participant'].append(h.participant)
    for split,d in data.items():
        if not d['y']:raise ValueError(f'Empty {split}')
        d['x']=np.stack(d['x']);d['y']=np.array(d['y'],dtype=np.float64)
        d['participant']=np.array(d['participant'])
    for a,b in [('train','val'),('train','test'),('val','test')]:
        if set(data[a]['participant']) & set(data[b]['participant']):raise ValueError('Participant leakage')
    train,val=data['train'],data['val']
    training_mean=float(train['y'].mean())
    best=None;best_rmse=metrics(val['y'],np.full(len(val['y']),training_mean))['rmse'];selected='training_mean'
    trials=[]
    # Fixed small grid; test values never select the winning model.
    with threadpool_limits(limits=4):
        for leaves,iterations in [(15,100),(31,200)]:
            model=HistGradientBoostingRegressor(loss='squared_error',learning_rate=.08,
                max_leaf_nodes=leaves,max_iter=iterations,min_samples_leaf=50,l2_regularization=10,
                early_stopping=False,random_state=42)
            model.fit(train['x'],train['y'])
            scores=metrics(val['y'],model.predict(val['x']))
            name=f'hist_gradient_boosting_leaves{leaves}_iterations{iterations}'
            trials.append({'candidate':name,'validation':scores})
            print(name,scores,flush=True)
            if scores['rmse']<best_rmse:best=model;best_rmse=scores['rmse'];selected=name
        results={}
        for split,d in data.items():
            constant=np.full(len(d['y']),training_mean)
            pred=constant if best is None else best.predict(d['x'])
            results[split]={'constant_baseline':metrics(d['y'],constant),'selected_model':metrics(d['y'],pred)}
            if split=='test':
                np.savez_compressed(out/'test_predictions.npz',reward=d['y'],prediction=pred,participant=d['participant'])
        # Pre-specified held-out feedback ablation; no retraining/tuning from its result.
        test=data['test'];masked=test['x'].copy()
        # Remove reward features only, retaining previous choices and choice counts.
        reward_columns=[2,3,4,10,11,12,19,20,21]
        masked[:,reward_columns]=np.nan
        ablation=metrics(test['y'],np.full(len(test['y']),training_mean) if best is None else best.predict(masked))
    joblib.dump({'model':best,'training_mean':training_mean,'feature_names':FEATURE_NAMES,
                 'sklearn_version':sklearn.__version__},out/'reward_regressor.joblib')
    result={'status':'REAL PETERSON TABULAR REWARD BASELINE; NOT BIASFORMER TRANSFORMER',
        'selected_model':selected,'selection':'minimum validation RMSE including constant baseline; test evaluated after selection',
        'feature_timing':'pre_decision; excludes current action, current outcome, participant identity and future information',
        'feature_names':FEATURE_NAMES,'training_mean':training_mean,'candidates':trials,'splits':results,
        'test_reward_history_masked':ablation,
        'test_rmse_reduction_percent':100*(1-results['test']['selected_model']['rmse']/results['test']['constant_baseline']['rmse']),
        'test_reward_distribution':{'min':float(test['y'].min()),'max':float(test['y'].max()),'std':float(test['y'].std())},
        'limitations':['Predicts stochastic realized rewards, not human choices; classification accuracy is not applicable.',
          'Previously inspected test set; treat as development held-out evaluation, not a fresh confirmatory benchmark.',
          'Reward-history masking is a diagnostic with possible distribution shift, not causal evidence.'],
        'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__},
        'manifest_sha256':hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()}
    save(out/'summary.json',result)
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--histories',default='output/participant_histories.jsonl')
    p.add_argument('--manifest',default='results/split_manifest.json')
    p.add_argument('--out',default='results/improved_reward_baseline')
    a=p.parse_args();run(a.histories,a.manifest,a.out)
