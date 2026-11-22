"""Reproducible reward study: prepare, train on train/val, lock selection, then evaluate."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from src.data import iter_histories,load_split_manifest
from src.reward.tabular import feature_rows
from src.reward.study import (study_rows,FEATURE_NAMES,TASK_COLS,ACTION_COLS,ConstantModel,
    ColumnModel,TorchRegressor,ActionMixture,ConditionModel,cluster_bootstrap)
from improve_reward_baseline import metrics
from person3 import save

PLAN=[
 dict(name='constant',family='constant',view='w5',complexity=0),
 dict(name='existing_hgb',family='existing',view='legacy',complexity=1),
 dict(name='hgb_task_only',family='hgb',view='w5',columns=TASK_COLS,complexity=2),
 dict(name='hgb_task_actions',family='hgb',view='w5',columns=ACTION_COLS,complexity=2),
 *[dict(name=f'hgb_feedback_w{w}',family='hgb',view=f'w{w}',complexity=3) for w in (1,3,5)],
 dict(name='ridge_feedback_w5',family='ridge',view='w5',complexity=1),
 *[dict(name=f'{arch}_{loss}',family='torch',view='w5',hidden=[] if arch=='linear' else [64,32],
        loss='mse' if loss=='mse' else 'huber',delta=.5 if loss=='huber05' else 1.,complexity=1 if arch=='linear' else 5)
    for arch in ('linear','mlp') for loss in ('mse','huber05','huber10')],
 dict(name='action_mixture_no_feedback',family='action',feedback=False,view='w5',complexity=4),
 dict(name='action_mixture_feedback',family='action',feedback=True,view='w5',complexity=4),
 dict(name='condition_specific_feedback',family='condition',view='w5',complexity=4)
]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def data(out,split):
    with np.load(out/'cache'/f'{split}.npz',allow_pickle=False) as d:return {k:d[k] for k in d.files}


def prepare(out,histories,manifest_path,prior):
    if (out/'prepared.json').exists():return
    (out/'cache').mkdir(parents=True,exist_ok=True)
    baseline=json.loads((prior/'summary.json').read_text())
    if digest(manifest_path)!=baseline['manifest_sha256']:raise ValueError('Authoritative split differs from existing model')
    manifest=load_split_manifest(manifest_path)
    keys=['legacy','w1','w3','w5','masked','y','action','known','applicable','participant','trial']
    datasets={s:{k:[] for k in keys} for s in ('train','val','test')}
    seen=set();problem_lengths={}
    for h in iter_histories(histories,'peterson2021using/exp1.csv'):
        if h.key in seen:raise ValueError('Duplicate participant')
        seen.add(h.key);d=datasets[manifest[h.key]]
        for old,new in zip(feature_rows(h),study_rows(h),strict=True):
            trial,x,y=old
            if trial!=new['trial_id'] or y!=new['reward']:raise ValueError('Target alignment mismatch')
            if y is None:continue
            d['legacy'].append(x)
            for w in (1,3,5):d[f'w{w}'].append(new['x'][w])
            for key,value in [('masked',new['masked']),('y',y),('action',new['action']),('known',new['known']),
                ('applicable',new['mask_applicable']),('participant',h.participant),('trial',trial)]:d[key].append(value)
            step=new['problem_length_so_far'];problem_lengths[step]=problem_lengths.get(step,0)+1
    cohorts={}
    for s,d in datasets.items():
        for key in d:
            d[key]=np.stack(d[key]) if key in ['legacy','w1','w3','w5','masked'] else np.array(d[key])
        if len(d['y'])!=baseline['splits'][s]['selected_model']['n']:raise ValueError('Different evaluation cohort size')
        record_hash=hashlib.sha256()
        for p,t,y in zip(d['participant'],d['trial'],d['y']):record_hash.update(json.dumps([str(p),int(t),float(y)]).encode())
        cohorts[s]={'rows':len(d['y']),'participants':len(set(d['participant'])),'ordered_target_ids_sha256':record_hash.hexdigest()}
        np.savez_compressed(out/'cache'/f'{s}.npz',**d)
    for a,b in [('train','val'),('train','test'),('val','test')]:
        if set(datasets[a]['participant'])&set(datasets[b]['participant']):raise ValueError('Participant overlap')
    test=datasets['test'];saved=np.load(prior/'test_predictions.npz',allow_pickle=False)
    if not np.array_equal(test['y'],saved['reward']) or not np.array_equal(test['participant'],saved['participant']):
        raise ValueError('Existing saved test targets/order do not match reconstructed cohort')
    model=joblib.load(prior/'reward_regressor.joblib')['model']
    reproduced={}
    with threadpool_limits(limits=4):
        for s,d in datasets.items():
            p=model.predict(d['legacy']);m=metrics(d['y'],p)
            for k in ['mse','rmse','mae','r2']:
                if not np.isclose(m[k],baseline['splits'][s]['selected_model'][k],rtol=1e-8,atol=1e-8):raise ValueError(f'Baseline failed reproduction {s}/{k}')
            reproduced[s]=m
            if s=='test' and not np.allclose(p,saved['prediction'],rtol=1e-10,atol=1e-10):raise ValueError('Saved predictions differ')
    result={'status':'verified','cohorts':cohorts,'baseline_reproduced':reproduced,
        'dataset_sha256':digest(histories),'manifest_sha256':digest(manifest_path),
        'old_model_sha256':digest(prior/'reward_regressor.joblib'),'observed_problem_steps':problem_lengths,
        'features':FEATURE_NAMES,'test_targets_match_existing':True,'participant_overlap':False}
    save(out/'prepared.json',result)
    save(out/'study_plan.json',{'experiments':PLAN,'selection_rule':'lowest validation RMSE; among models within 0.01 points choose smallest complexity rank, then RMSE',
        'tie_tolerance_points':.01,'bootstrap_replicates':1000,'bootstrap_seed':1719,
        'test_policy':'Evaluate all fixed configurations only after selection is locked; do not retune from test results',
        'mlp_max_epochs':12,'early_stopping_patience':3,'history_windows':[1,3,5]})
    print('Preparation and exact baseline reproduction complete',cohorts,flush=True)


def train(out,prior):
    if (out/'selection_locked.json').exists():return
    tr,va=data(out,'train'),data(out,'val');results=[]
    (out/'models').mkdir(exist_ok=True);(out/'predictions').mkdir(exist_ok=True)
    with threadpool_limits(limits=4):
        for config in PLAN:
            name=config['name'];path=out/'models'/f'{name}.joblib';record=out/'models'/f'{name}.json'
            if record.exists() and path.exists():results.append(json.loads(record.read_text()));continue
            start=time.monotonic();family=config['family'];x=tr[config['view']];xv=va[config['view']]
            if family=='constant':model=ConstantModel(tr['y'].mean())
            elif family=='existing':model=joblib.load(prior/'reward_regressor.joblib')['model']
            elif family=='hgb':
                cols=config.get('columns',list(range(x.shape[1])))
                model=ColumnModel(HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=50,
                    l2_regularization=10,learning_rate=.08,early_stopping=False,random_state=42).fit(x[:,cols],tr['y']),cols)
            elif family=='ridge':model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=10)).fit(x,tr['y'])
            elif family=='torch':model=TorchRegressor(tuple(config['hidden']),config['loss'],config['delta']).fit(x,tr['y'],xv,va['y'])
            elif family=='action':model=ActionMixture(config['feedback']).fit(x,tr['y'],tr['action'])
            elif family=='condition':model=ConditionModel().fit(x,tr['y'])
            else:raise ValueError(family)
            p=model.predict(x);pv=model.predict(xv)
            result={'name':name,'config':config,'train':metrics(tr['y'],p),'val':metrics(va['y'],pv),'seconds':time.monotonic()-start}
            if family=='torch':result['training_history']=model.training_history;result['best_epoch']=model.best_epoch
            joblib.dump(model,path);save(record,result)
            np.savez_compressed(out/'predictions'/f'{name}_development.npz',train=p,val=pv)
            results.append(result);print(name,'validation RMSE',result['val']['rmse'],'seconds',round(result['seconds'],1),flush=True)
    minimum=min(r['val']['rmse'] for r in results)
    eligible=[r for r in results if r['val']['rmse']<=minimum+.01]
    best=min(eligible,key=lambda r:(r['config']['complexity'],r['val']['rmse']))
    selection={'selected':best['name'],'validation_rmse':best['val']['rmse'],'minimum_validation_rmse':minimum,
        'rule':'simplest within 0.01 reward points of minimum validation RMSE','all_validation':results,
        'test_used_for_selection':False}
    save(out/'selection_locked.json',selection)
    print('SELECTION LOCKED',best['name'],flush=True)


def shifts(before,after):
    delta=np.asarray(after)-np.asarray(before)
    return {'n':len(delta),'mean_signed_change':float(delta.mean()),'mean_absolute_change':float(abs(delta).mean()),
        'p95_absolute_change':float(np.quantile(abs(delta),.95)),'fraction_change_gt_0_01':float((abs(delta)>.01).mean()),
        'maximum_absolute_change':float(abs(delta).max())}


def evaluate(out):
    if (out/'evaluation.json').exists():return
    lock=json.loads((out/'selection_locked.json').read_text());test=data(out,'test');y=test['y']
    predictions={};models={};rows=[]
    with threadpool_limits(limits=4):
        for r in lock['all_validation']:
            name=r['name'];models[name]=joblib.load(out/'models'/f'{name}.joblib')
            x=test[r['config']['view']];p=models[name].predict(x)
            if not np.all(np.isfinite(p)):raise ValueError('Nonfinite prediction')
            predictions[name]=p;np.save(out/'predictions'/f'{name}_test.npy',p)
        constant=predictions['constant'];previous=predictions['existing_hgb'];results={};conditions={}
        for r in lock['all_validation']:
            name=r['name'];p=predictions[name];result=metrics(y,p)
            result['rmse_improvement_vs_constant_pct']=100*(1-result['rmse']/metrics(y,constant)['rmse'])
            result['rmse_improvement_vs_previous_pct']=100*(1-result['rmse']/metrics(y,previous)['rmse'])
            result['bootstrap']=cluster_bootstrap(y,p,test['participant'],previous)
            results[name]=result
            conditions[name]={}
            for label,mask in [('known_probabilities',test['known']),('unknown_probability',~test['known']),
                ('first_decision',test['w5'][:,0]==0),('later_decision',test['w5'][:,0]>0)]:
                if mask.sum()>=100:conditions[name][label]=metrics(y[mask],p[mask])
            for split,scores in [('train',r['train']),('val',r['val']),('test',result)]:
                base=next(a for a in lock['all_validation'] if a['name']=='constant')
                old=next(a for a in lock['all_validation'] if a['name']=='existing_hgb')
                baseline_rmse=metrics(y,constant)['rmse'] if split=='test' else base[split]['rmse']
                old_rmse=metrics(y,previous)['rmse'] if split=='test' else old[split]['rmse']
                rows.append({'experiment':name,'split':split,'n':scores['n'],**{k:scores[k] for k in ['mse','rmse','mae','r2']},
                    'rmse_improvement_vs_constant_pct':100*(1-scores['rmse']/baseline_rmse),
                    'rmse_improvement_vs_previous_best_pct':100*(1-scores['rmse']/old_rmse),
                    'selected_on_validation':name==lock['selected'],'configuration':json.dumps(r['config']),
                    'rmse_ci_low':result['bootstrap']['intervals']['rmse'][0] if split=='test' else '',
                    'rmse_ci_high':result['bootstrap']['intervals']['rmse'][1] if split=='test' else ''})
        matched={}
        for full,without in [('hgb_feedback_w5','hgb_task_actions'),('action_mixture_feedback','action_mixture_no_feedback')]:
            matched[full]={'reference':without,'rmse_difference':results[full]['rmse']-results[without]['rmse'],
                'paired_bootstrap':cluster_bootstrap(y,predictions[full],test['participant'],predictions[without])}
        sensitivity={};valid=test['applicable']
        for name,view in [('existing_hgb','legacy'),('hgb_feedback_w5','w5'),('action_mixture_feedback','w5')]:
            model=models[name];x=test[view];control=model.predict(x)
            if not np.allclose(control,predictions[name],rtol=0,atol=1e-9):raise ValueError('No-intervention control failed')
            if view=='legacy':
                masked=x.copy();masked[:,[2,3,4,10,11,12,19,20,21]]=np.nan
                mask=np.ones(len(y),dtype=bool);semantics='all reward-history columns missing; out-of-distribution diagnostic'
            else:masked=test['masked'];mask=valid;semantics='mask only immediately previous experienced reward, reconstruct all derived reward features; actions and offers unchanged'
            q=model.predict(masked)
            item={'semantics':semantics,'no_intervention_control':shifts(predictions[name],control),
                'prediction_changes':shifts(predictions[name][mask],q[mask]),
                'original_metrics':metrics(y[mask],predictions[name][mask]),'modified_metrics':metrics(y[mask],q[mask])}
            if isinstance(model,ActionMixture):
                import torch
                from src.feedback.feedback_metrics import feedback_metrics
                a=model.predict_proba(x[mask]);b=model.predict_proba(masked[mask]);c=model.predict_proba(x[mask])
                m=feedback_metrics(torch.tensor(a),torch.tensor(b),torch.tensor(test['action'][mask],dtype=torch.long))
                item['auxiliary_policy_metrics']={key:float(value.mean()) for key,value in m.items()}
                item['auxiliary_policy_control_max_probability_change']=float(abs(a-c).max())
                item['auxiliary_policy_original_accuracy_on_reward_observed_cohort']=float((a.argmax(1)==test['action'][mask]).mean())
                item['policy_label']='REAL tabular auxiliary choice policy, NOT shared BiasFormer/Person 2'
            sensitivity[name]=item
        # Save data provenance for matched held-out analyses, without changing test selection.
        np.savez_compressed(out/'predictions'/'test_targets.npz',reward=y,participant=test['participant'],trial=test['trial'],known=test['known'])
    with (out/'results_intermediate.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(out/'comparison_rows.json',rows)
    save(out/'evaluation.json',{'selection':lock['selected'],'selection_file_sha256':digest(out/'selection_locked.json'),
        'results':results,'conditions':conditions,'matched_feedback_comparisons':matched,'sensitivity':sensitivity,
        'test_status':'previously used development held-out set; not a fresh confirmatory holdout',
        'shared_person2_metrics':'NOT AVAILABLE: shared trained model absent'})
    print('Evaluation complete; selected',lock['selected'],'test RMSE',results[lock['selected']]['rmse'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','train','evaluate','all'],default='all')
    p.add_argument('--out',default='results/reward_study_v1')
    p.add_argument('--histories',default='output/participant_histories.jsonl')
    p.add_argument('--manifest',default='results/split_manifest.json')
    p.add_argument('--prior',default='results/improved_reward_baseline')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.stage in ('prepare','all'):prepare(out,a.histories,a.manifest,Path(a.prior))
    if a.stage in ('train','all'):train(out,Path(a.prior))
    if a.stage in ('evaluate','all'):evaluate(out)


if __name__=='__main__':main()
