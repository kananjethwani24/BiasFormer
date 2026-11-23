"""Verify and package the real trained checkpoint, examples, and measured results."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from biasformer.integrate import load_parts
from biasformer.joint_model import load_model
from biasformer.joint_training import sha256,save_json,metric_summary,predict_rows
from biasformer.joint_evaluation import classical_baselines,compare_predictions,behavioral_report,previous_position
from biasformer.cached_training import encode_rows,records_from_features
from biasformer.joint_data import read_jsonl


def package(out):
    from src.feedback.feedback_metrics import feedback_metrics
    from src.feedback.analysis import prediction_error_sensitivity
    torch.set_num_threads(2)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data=ROOT/'output/final/data';run=ROOT/'output/final/run'
    parts,dataset=load_parts(data)
    tokenizer,model,metadata=load_model(run/'best')
    if not metadata.get('freeze_encoder') or metadata['provenance']['sha256']!=dataset['sha256']:
        raise ValueError('Final trained checkpoint does not match the audited real-data cohort')
    expected={'choice','reward','bias:confirmation','bias:overconfidence','intensity:confirmation','intensity:overconfidence'}
    if not expected.issubset(model.trained_tasks):raise ValueError('Final supported heads are not all trained')
    checksum=sha256(run/'best/joint.pt')
    test_records=read_jsonl(run/'test_predictions.jsonl')
    val_records=read_jsonl(run/'val_predictions.jsonl')
    def report(split,records):
        groups={}
        for row in records:groups.setdefault(row['experiment'],[]).append(row)
        return dict(split=split,status='Real-data CPU demonstration cohort; frozen pretrained ModernBERT-base',
            overall=metric_summary(records,1000),per_experiment={e:metric_summary(rs,1000) for e,rs in groups.items()},
            trained_tasks=model.trained_tasks,behavior=behavioral_report(parts[split],records))
    baselines,baseline_records=classical_baselines(parts)
    uniform=[]
    for key,rows in baseline_records.items():
        if key.endswith(':test:uniform'):uniform.extend(rows)
    comparison=compare_predictions(uniform,test_records,1000)
    # Reward masking evaluation on exactly the eligible held-out selected trials.
    paired=[r for r in parts['test'] if 'modified_inputs' in r]
    cache=out/'feedback_features.pt'
    if cache.exists():
        item=torch.load(cache,weights_only=True)
        if item['checkpoint_sha256']!=checksum or item['sample_ids']!=[r['sample_id'] for r in paired]:
            raise ValueError('Feedback feature cache differs from the checkpoint or pair IDs')
        features=item['features']
    else:
        modified=[{**r,'inputs':r['modified_inputs']} for r in paired]
        features=encode_rows(model,tokenizer,modified,progress=lambda d,n: print(f'FEEDBACK ENCODING {d}/{n}',flush=True) if d%16==0 or d==n else None)
        torch.save(dict(checkpoint_sha256=checksum,sample_ids=[r['sample_id'] for r in paired],features=features),cache)
    modified_records=records_from_features(model,paired,features)
    original_lookup={r['sample_id']:r for r in test_records}
    p=torch.tensor([original_lookup[r['sample_id']]['choice_probabilities'] for r in paired])
    q=torch.tensor([r['choice_probabilities'] for r in modified_records])
    choices=torch.tensor([r['choice'] for r in paired])
    fm=feedback_metrics(p,q,choices)
    people={};pair_records=[]
    for i,row in enumerate(paired):
        key=(row['experiment'],row['participant']);people.setdefault(key,[]).append(i)
        pair_records.append(dict(experiment=row['experiment'],participant=row['participant'],
            source_trial_id=row['trial_index']-1,prediction_trial_id=row['trial_index'],
            change=float((p[i]-q[i]).abs().max()),sample_id=row['sample_id'],
            original_probabilities=p[i].tolist(),masked_probabilities=q[i].tolist()))
    feedback=dict(n=len(paired),participants=len(people),
        metrics={k:float(v.mean()) for k,v in fm.items()},
        participant_macro={k:float(torch.stack([v[index].mean() for index in people.values()]).mean()) for k,v in fm.items()},
        definition='Mask only the most recent chosen reward; unchosen feedback can remain; greater sensitivity is not automatically better.')
    errors=[dict(experiment=r['experiment'],participant=r['participant'],trial_id=r['trial_index'],
                 prediction_error=r['reward']-r['reward_prediction']) for r in test_records if r['reward'] is not None]
    feedback['prediction_error_sensitivity']=prediction_error_sensitivity(errors,pair_records)
    candidates=sorted(parts['test'],key=lambda r:r['sample_id'])
    examples=[]
    selected_choices=[r for r in candidates if r['kind']=='choice' and 'modified_inputs' in r and previous_position(r) is not None][:6]
    for i,row in enumerate(selected_choices):
        examples.append(dict(id=f'choice-{i+1}',title=f'Gambling task · Example {i+1}',
            subtitle='Peterson 2021 · Unseen participant',kind='choice',example=row,
            source='marcelbinz/Psych-101 · peterson2021using/exp1.csv'))
    for bias,index in [('confirmation',2),('overconfidence',3)]:
        selected=[r for r in candidates if r['bias'][index] is not None][:3]
        for i,row in enumerate(selected):
            examples.append(dict(id=f'{bias}-{i+1}',title=f'{bias.capitalize()} · Example {i+1}',
                subtitle='Separate permitted observations · Unseen participant',kind='assessment',
                assessment_bias=bias,example=row,source=f"marcelbinz/Psych-101 · {row['experiment']}"))
    # Live inference must agree with exported cached-feature predictions.
    verification=[]
    for row in [selected_choices[0],next(r for r in candidates if r['bias'][2] is not None),next(r for r in candidates if r['bias'][3] is not None)]:
        predicted=predict_rows(model,tokenizer,[row],1)[0]
        recorded=original_lookup[row['sample_id']]
        for key in ('bias_probabilities','intensity_prediction'):
            if not torch.allclose(torch.tensor(predicted[key],dtype=torch.float64),torch.tensor(recorded[key],dtype=torch.float64),atol=2e-5):
                raise AssertionError(f'Cached/live inference disagreement: {key}')
        if row['kind']=='choice':
            if not torch.allclose(torch.tensor(predicted['choice_probabilities']),torch.tensor(recorded['choice_probabilities']),atol=2e-5):
                raise AssertionError('Cached/live choice inference disagreement')
        again=predict_rows(model,tokenizer,[row],1)[0]
        if again!=predicted:raise AssertionError('Repeated live input changed its prediction')
        verification.append(dict(kind=row['kind'],sample_id=row['sample_id'],cached_live_agreement=True,repeated_input_identical=True))
    model_dir=out/'model';model_dir.mkdir(exist_ok=True)
    for path in (run/'best').iterdir():
        if path.is_file():shutil.copy2(path,model_dir/path.name)
    save_json(out/'examples.json',examples)
    result=dict(dataset=dataset,test=report('test',test_records),validation=report('val',val_records),
        baselines=dict(per_experiment=baselines),vs_uniform=comparison,feedback=feedback,
        training=dict(profile=metadata['training_profile'],best_epoch=metadata['best_epoch'],
            validation_score=metadata['validation_score'],seed=42,backbone='answerdotai/ModernBERT-base',
            frozen_encoder=True,feedback_training_weight=0.0,
            epochs_run=len(json.loads((run/'history.json').read_text()))),
        checkpoint_sha256=checksum,verification=dict(live_cases=verification,all_checks_passed=True),
        scope='Measured real-data CPU cohort. These are not full-corpus results or causal claims.')
    save_json(out/'results.json',result)
    save_json(out/'demo.json',dict(checkpoint_sha256=checksum,training=result['training'],dataset=dataset,
        examples_sha256=sha256(out/'examples.json'),results_sha256=sha256(out/'results.json'),
        verification=result['verification'],source='Real data; no synthetic prediction fallback',model='ModernBERT-base'))
    reports=ROOT/'reports/final';reports.mkdir(exist_ok=True)
    save_json(reports/'results.json',result)
    save_json(reports/'dataset_manifest.json',dataset)
    save_json(reports/'feedback_pairs.json',pair_records)
    print('DEMO BUNDLE READY',out,checksum,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default=str(ROOT/'output/final/demo'))
    package(p.parse_args().out)
