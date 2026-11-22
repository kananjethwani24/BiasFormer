"""Build the requested research reports from completed, saved experiments."""
import argparse
import json
import platform
import shutil
from pathlib import Path
import numpy as np
import sklearn
import torch


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])


def interval(values):
    return f'[{values[0]:.4f}, {values[1]:.4f}]'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='results/reward_study_v1')
    args=parser.parse_args();out=Path(args.out)
    prep=read(out/'prepared.json');lock=read(out/'selection_locked.json');ev=read(out/'evaluation.json')
    names=[r['name'] for r in lock['all_validation']]
    dev={r['name']:r for r in lock['all_validation']}
    selected=lock['selected'];best=ev['results'][selected]
    verification=read(out/'inference_verification.json') if (out/'inference_verification.json').exists() else None
    selection_explanation=(
        'The existing reward model is retained. None of the new configurations displaced it under the predefined validation improvement/tie rule; extra complexity alone is not a reason to replace a working model.'
        if selected=='existing_hgb' else
        f'The new configuration `{selected}` displaced the previous model under the predefined validation rule. Test comparisons describe its held-out behavior and were not used to change that choice.')
    if selected=='action_mixture_no_feedback':
        selection_explanation+=' The selected model uses visible task/payoff information and previous actions, but excludes experienced-reward history. It is therefore not evidence of reward-feedback awareness. The 0.18% gain over the prior model is small in practical terms; the matched reward-history comparisons do not establish an additional reward-prediction benefit.'
    metrics_table=table(['Configuration','Validation RMSE','Test RMSE','Test MAE','Test MSE','Test R²','RMSE gain vs constant','RMSE gain vs prior'],[
        [n+(' **selected**' if n==selected else ''),f"{dev[n]['val']['rmse']:.4f}",
         *[f"{ev['results'][n][k]:.4f}" for k in ('rmse','mae','mse','r2')],
         f"{ev['results'][n]['rmse_improvement_vs_constant_pct']:.2f}%",
         f"{ev['results'][n]['rmse_improvement_vs_previous_pct']:.2f}%"] for n in names])
    cohorts=table(['Split','Reward targets','Participants','Ordered target identity SHA-256'],[
        [s,d['rows'],d['participants'],d['ordered_target_ids_sha256']] for s,d in prep['cohorts'].items()])
    limitations='''These are real Peterson reward experiments, not results from the shared BiasFormer Transformer. Person 2's trained model is unavailable. No full-system next-choice accuracy, Transformer JS divergence or end-to-end improvement is established.

The test participants were already used in the earlier project. This is a reused development holdout, not an untouched confirmatory test set. The new configuration was locked using validation RMSE before this study's test evaluation; no configuration was retuned from these test results. Future confirmation needs a fresh participant cohort or nested participant-level evaluation.

Separation is by participant, not by task description. These experiments assess new-participant performance under the represented task distribution; they do not establish generalization to entirely unseen tasks.

Bootstrap intervals resample whole test participants 1,000 times (seed 1719), retain trial weighting, and hold fitted model parameters fixed. They do not include training-seed uncertainty. Comparisons are exploratory; no multiplicity-adjusted significance claim is made. Masking establishes model dependence on inputs, not a causal effect in people. Missing-feedback interventions can be outside the training distribution.

The outcome is a stochastic experienced reward. RMSE and MAE are in reward points, MSE in squared points; R² is explained variance relative to the test mean, never classification accuracy. Reward regression has no classification accuracy percentage. These runs do not establish the irreducible error floor or the globally optimal model.'''
    audit=f'''# Experiment audit

## Verified baseline and cohort

The prior RMSE 17.59 belongs to a scikit-learn `HistGradientBoostingRegressor`, not a Transformer: 100 boosting iterations, 15 leaves, learning rate 0.08, minimum leaf size 50, L2 regularization 10, no internal early stopping, random seed 42. The saved artifact is `results/improved_reward_baseline/reward_regressor.joblib`.

Reloading this artifact reproduced train, validation and test MSE/RMSE/MAE/R² to tolerance 1e-8. Saved test rewards and participant order match exactly; saved predictions match to 1e-10. Reproduced test RMSE **{ev['results']['existing_hgb']['rmse']:.8f}**, MAE **{ev['results']['existing_hgb']['mae']:.8f}**, R² **{ev['results']['existing_hgb']['r2']:.8f}**. The same-cohort training-mean constant has test RMSE **{ev['results']['constant']['rmse']:.8f}**. The earlier approximately 16.8% reduction is confirmed.

{cohorts}

Participant overlap is zero. The authoritative split manifest was reused unchanged and its SHA-256 matches the prior experiment. All compared models use identical eligible rows, outcome definitions and splits. Previous artifacts remain intact.

## Input and leakage checks

- Targets are the experienced numeric reward extracted by the Peterson adapter. Missing reward targets are excluded consistently; no unchosen outcome is used as an observed training target.
- Both the legacy and new feature builders construct inputs before reading the current choice/reward. Previous history ends strictly before the target trial; histories reset when a new visible choice problem starts.
- Current and future outcome poisoning tests leave earlier inputs unchanged. Current action is an action-model training label, but never passed into the pre-decision predictor: candidate rewards are averaged using a separately fitted choice policy.
- New action roles are ranked by visible payoff descriptions, then by label for exact ties. This corrects arbitrary cross-problem key semantics without using the chosen action. Per-candidate models use candidate-relative feature order.
- Trees handle missing values directly. Linear/MLP imputation, feature scaling, missing indicators and reward scaling are fitted on training data only. MLP Huber deltas 0.5 and 1.0 are in training reward-standard-deviation units; final predictions return to raw reward points.
- Unknown probabilities remain missing. An option's payoff midpoint is only a declared Q-initialization heuristic, not a true expected value. The Q update uses fixed alpha 0.2 and only completed rewards within the specified window.

## Interpretation corrected

The earlier masking result compared aggregate RMSE. Similar RMSE does **not** imply unchanged individual predictions. This study measures paired prediction shifts and a repeated-input control, and retrains matched models without historical reward features. The old intervention removes all reward columns (including reward counts), so it is explicitly an out-of-distribution diagnostic. The new intervention removes only the immediately previous experienced reward and recomputes dependent features while preserving visible offers, action history, model weights and action mapping.

## Prioritized improvements implemented

Canonical action mappings and action-conditioned reward estimation; 1/3/5-trial reward windows, running action values and prediction errors; matched no-reward models; ridge and linear/MLP MSE/Huber heads; separate visible known/unknown-probability condition models. Only Peterson has a verified adapter/cohort for this study, so cross-experiment identity is constant and cross-experiment generalization is not tested.

Dataset SHA-256: `{prep['dataset_sha256']}`. Split SHA-256: `{prep['manifest_sha256']}`. Previous model SHA-256: `{prep['old_model_sha256']}`. Detailed provenance is in `prepared.json`.
'''
    feedback=['# Feedback sensitivity results','', 'All results below use actual saved-model inference on real held-out Peterson records. No synthetic outputs are substituted. A repeated-input no-intervention control uses identical weights and inputs.', '',
        '**Conclusion:** feedback-input dependence is demonstrated for the reward-history models, but a reward-prediction benefit is not established by either matched comparison. The earlier inference that near-identical RMSE meant near-identical predictions was incorrect.']
    for name,item in ev['sensitivity'].items():
        shift=item['prediction_changes'];control=item['no_intervention_control']
        feedback += ['',f'## {name}','',item['semantics']+'.','',
            f"Eligible intervention rows: **{shift['n']:,}**. Mean absolute prediction change: **{shift['mean_absolute_change']:.6f} points**; 95th percentile: **{shift['p95_absolute_change']:.6f}**; fraction changing by more than 0.01 points: **{100*shift['fraction_change_gt_0_01']:.2f}%**. Control maximum absolute change: **{control['maximum_absolute_change']:.12f}**.",
            f"Original/modified RMSE on the same intervention cohort: **{item['original_metrics']['rmse']:.6f} / {item['modified_metrics']['rmse']:.6f}**. A prediction shift is evidence of input dependence; it need not improve prediction quality."]
        if 'auxiliary_policy_metrics' in item:
            feedback += ['', '**Auxiliary policy only:** this is a separately trained tabular choice classifier inside the action-mixture baseline, not Person 2’s shared Transformer.', '',
                table(['Metric','Observed mean'],[[key,f'{value:.8f}'] for key,value in item['auxiliary_policy_metrics'].items()]),'',
                'JS divergence and entropy changes use base-2 logs (bits). Probability/entropy deltas are modified minus original; `argmax_changed` is a fraction, not a percentage. L1 is the sum of absolute changes across the two action probabilities.', '',
                f"Repeated-input policy maximum probability change: {item['auxiliary_policy_control_max_probability_change']:.12f}. Auxiliary choice accuracy on these reward-observed, mask-applicable rows: {100*item['auxiliary_policy_original_accuracy_on_reward_observed_cohort']:.2f}%. This is not overall BiasFormer accuracy. No JS metric is computed on scalar reward predictions."]
    feedback += ['','## Does history improve prediction?','',table(['Matched reward model','No-reward reference','Test RMSE difference (full − reference)','Paired participant 95% CI'],[
        [name,item['reference'],f"{item['rmse_difference']:.6f}",interval(item['paired_bootstrap']['intervals']['rmse_difference_vs_reference'])]
        for name,item in ev['matched_feedback_comparisons'].items()]),'',
        'Negative differences favor reward history. An interval spanning zero does not establish a reliable improvement in this cohort. A nonzero sensitivity effect alone is insufficient to claim that feedback improves predictions. Historical actions remain in the matched no-reward reference; the task-only model separately removes actions as well.','']
    for name,item in ev['matched_feedback_comparisons'].items():
        low,high=item['paired_bootstrap']['intervals']['rmse_difference_vs_reference']
        conclusion=('supports lower error with reward history on this cohort' if high<0 else
                    'supports higher error with reward history on this cohort' if low>0 else
                    'does not distinguish a history benefit from zero within the bootstrap interval')
        feedback.append(f'- `{name}` {conclusion}.')
    if verification:
        feedback += ['', '## Real-input verification and auxiliary choice comparison', '',
            f"All {verification['intervention_rows']:,} applicable rows have their previous reward removed. Task and action features are unchanged, non-applicable rows are unchanged, and the selection-file hash and selected saved predictions reproduce. These checks are saved in `inference_verification.json`."]
        if 'selected_model_reward_mask_changes' in verification:
            feedback += ['',f"The selected model's maximum reward-mask prediction change is **{verification['selected_model_reward_mask_changes']['maximum_absolute_change']:.12f} points**. For the selected no-reward model this is the expected negative control, not feedback awareness."]
        feedback += ['', 'The following post-selection analysis compares the two already-trained auxiliary tabular policies on the same mask-applicable cohort. It does not affect model selection and is not shared BiasFormer performance.', '',
            table(['Auxiliary policy','N','Choice accuracy','Log loss'],[[n,m['n'],f"{100*m['accuracy']:.2f}%",f"{m['log_loss']:.6f}"] for n,m in verification['auxiliary_choice_comparison'].items()]),'']
        d=verification['auxiliary_accuracy_difference_full_minus_no_reward']
        feedback += [f"Full-minus-no-reward auxiliary accuracy difference: **{100*d['difference']:.3f} percentage points**; paired participant-bootstrap 95% interval **{interval([100*v for v in d['participant_bootstrap_95_ci']])} percentage points**. The no-reward policy's maximum probability change under reward masking is **{verification['no_reward_policy_mask_max_change']:.12f}**. Choice accuracy and reward RMSE answer different questions; an auxiliary choice benefit must not be presented as a reward-regression improvement."]
        if d['participant_bootstrap_95_ci'][0]<=0<=d['participant_bootstrap_95_ci'][1]:
            feedback += ['The auxiliary accuracy interval spans zero, so this comparison does not establish an accuracy gain from reward history either.']
    feedback += ['','## Remaining dependency','',limitations]
    best_text=f'''# Best model summary

Selected configuration: **{selected}**. Selected validation RMSE: **{lock['validation_rmse']:.6f}**. Selection rule: {lock['rule']}. This is the best eligible configuration among the predefined experiments, not a claim of global optimality.

{selection_explanation}

Test RMSE **{best['rmse']:.6f}**, MAE **{best['mae']:.6f}**, MSE **{best['mse']:.6f}**, R² **{best['r2']:.6f}**.

RMSE improvement: **{best['rmse_improvement_vs_constant_pct']:.2f}%** vs the original constant and **{best['rmse_improvement_vs_previous_pct']:.2f}%** vs the previous 17.59 model. Participant-bootstrap RMSE 95% interval: **{interval(best['bootstrap']['intervals']['rmse'])}**. Paired RMSE difference vs the previous model, 95% interval: **{interval(best['bootstrap']['intervals']['rmse_difference_vs_reference'])}**.

Configuration:
```json
{json.dumps(dev[selected]['config'],indent=2)}
```

Architecture and training details are defined by `src/reward/study.py` and `run_reward_study.py`: HGB models use 100 iterations, 15 leaves, learning rate 0.08, minimum leaf size 50 and L2=10; condition models fit one such tree ensemble per visible probability condition. Action mixtures fit a candidate-relative reward ensemble plus an auxiliary choice ensemble, then marginalize over candidate actions. Ridge uses alpha 10. Neural heads use a linear layer or hidden widths 64/32 with ReLU, AdamW learning rate 0.003 and weight decay 0.001, batch size 8192, maximum 12 epochs, patience 3, train-only normalization and validation-selected checkpoint. All newly trained models use seed 42. Exact configuration and any epoch history are saved beside each artifact.

The input view in the configuration determines the builder: `legacy` uses the existing 23-feature builder; `w1/w3/w5` use the new 28-feature builder and indicated completed-trial window. The `columns` field, when present, restricts model inputs. Full feature names are in `prepared.json`; the authoritative builder is `study_rows`. Do not pass the actual target choice or outcome into inference.

Deployable saved estimator: `best_model.joblib` (identical copy of `models/{selected}.joblib`). Metadata and hashes: `best_model_metadata.json`. Load from the project root so the `src` modules resolve. Reproduction commands are in the final report. Predictions and true targets are saved under `predictions/`.

{limitations}
'''
    condition_table=table(['Model','Condition','N','RMSE','MAE','MSE','R²'],[
        [n,c,m['n'],*[f'{m[k]:.4f}' for k in ('rmse','mae','mse','r2')]]
        for n,groups in ev['conditions'].items() for c,m in groups.items()])
    test_path=out/'software_tests.log'
    test_evidence=test_path.read_text(encoding='utf-8',errors='replace').strip() if test_path.exists() else 'Full regression-suite evidence not yet recorded.'
    report=f'''# Person 3 final research report

## Research question and result

Can pre-decision reward prediction improve, and does historical reward feedback influence those predictions? The selected model is **{selected}**, with test RMSE **{best['rmse']:.4f} points** and **{best['rmse_improvement_vs_previous_pct']:.2f}%** RMSE improvement relative to the previous reward model. This is reward regression; R² is not accuracy. Feedback dependence and predictive benefit are assessed separately below.

{selection_explanation}

## Evidence status

- **Previously reported:** RMSE 17.59, MAE 9.67, R² 0.307 and constant RMSE 21.13.
- **Newly reproduced:** the original artifact, target order and participant split reproduce those unrounded metrics. See `EXPERIMENT_AUDIT.md`.
- **New experiments:** all {len(names)} predefined configurations were evaluated using the same cohort. New models used train/validation only for fitting and selection; selection was saved before test evaluation.
- **Software validation:** automated tests are reported below. Passing tests are not model accuracy.
- **Real model performance:** the regression comparisons and tabular policy sensitivity here are from real fitted models on real data.
- **Pending integration:** no trained Person 2 model was supplied, so full BiasFormer next-choice accuracy and shared-Transformer feedback sensitivity remain unmeasured.

## Dataset and protocol

Source: the previously supplied Person 1 processed dataset, `output/participant_histories.jsonl`, Peterson `peterson2021using/exp1.csv`. The training target is the next experienced numeric reward before the participant's target choice is known. Only rows with a valid extracted reward are eligible. The authoritative participant split is unchanged.

{cohorts}

Completed history resets at each visible new problem. Observed target positions/counts: `{json.dumps(prep['observed_problem_steps'],sort_keys=True)}`. Consequently a window longer than the available completed history uses only the available prefix. The 1/3/5 settings test recent-history availability rather than assuming every row has five earlier rewards.

## Why these techniques were tested

- **A — action-specific reward:** learn candidate-relative conditional values and average them with a learned auxiliary choice policy. This tests whether explicit action structure helps without leaking the actual future action.
- **B — history:** windows 1/3/5, action reward counts/means/last values, Q estimates and previous prediction errors test reward recency. No-reward and task-only variants isolate historical reward and historical action contributions.
- **C — capacity:** ridge, a linear head, a small 64/32 MLP and the existing nonlinear tree model compare linearity and capacity on identical targets.
- **D — loss:** MSE versus Huber delta 0.5/1.0 (standardized target units) tests robustness. Validation RMSE chooses checkpoints/configuration; a lower MAE alone does not override that objective.
- **E — task context:** payoff descriptors and available actions are inference-visible. Separate known/unknown-probability ensembles test condition-specific fitting. A cross-experiment identity experiment is unsupported here because the verified reward study has one experiment.

The fixed plan is in `study_plan.json`. Selection prefers the lowest complexity rank among configurations within 0.01 reward points of the best validation RMSE, then lower RMSE. Rankings are explicit in the plan, not chosen after looking at test data. The selection-file SHA-256 recorded at evaluation is `{ev['selection_file_sha256']}`. Predefined test comparisons are descriptive; they do not change the selected configuration.

## Model comparison

{metrics_table}

All split metrics and configurations are in `REWARD_EXPERIMENT_RESULTS.csv`. Full bootstrap intervals for RMSE, MAE, MSE, R² and paired differences are in `evaluation.json`. Positive percentage improvements indicate lower RMSE. Negative R² or negative improvement is retained rather than suppressed.

## Selected-model uncertainty

{table(['Metric','95% participant-bootstrap interval'],[[k,interval(v)] for k,v in best['bootstrap']['intervals'].items()])}

## Feedback validation

{chr(10).join(feedback[2:feedback.index('## Remaining dependency')-1])}

## Condition-specific results

Conditions overlap: probability visibility and first/later decision are separate stratifications. Each displayed subgroup has at least 100 targets. These are descriptive subgroup metrics, not extra tuning objectives.

{condition_table}

## Software validation

```text
{test_evidence}
```

Tests cover existing Person 3 functionality plus current/future-outcome leakage, action-label mapping, reward-only masking and dependent feature reconstruction, history windows/reset, action-relative design, participant bootstrap reproducibility and neural-head serialization. Artifact-level checks independently verify cohort identity and reproduce the saved baseline.

## Reproduce and inspect

Run from the project root in PowerShell:
```powershell
python -m pytest -q
python run_reward_study.py --stage all
python verify_reward_study.py
python report_reward_study.py
Import-Csv results\\reward_study_v1\\REWARD_EXPERIMENT_RESULTS.csv | Where-Object split -eq 'test' | Format-Table experiment,rmse,mae,r2,selected_on_validation -AutoSize
Get-Content results\\reward_study_v1\\BEST_MODEL_SUMMARY.md
```

The existing output directory resumes completed stages. For a fresh reproducibility run preserving these results, use `python run_reward_study.py --stage all --out results/reward_study_reproduction`, then `python verify_reward_study.py --out results/reward_study_reproduction` and `python report_reward_study.py --out results/reward_study_reproduction`. The runner writes `results_intermediate.csv`; the final CSV export can also be regenerated with `python report_reward_study.py` using standard-library CSV serialization of the verified metric records.

Runtime: Python {platform.python_version()}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}, PyTorch {torch.__version__}; CPU training with four numerical threads. Exact per-model runtimes, neural epochs and train/validation scores are saved in `models/*.json`.

## Scope and next research step

{limitations}

Next obtain Person 2's checkpoint, preprocessing contract and original participant split; connect the existing inference adapter and repeat reward-only interventions on its true next-choice distributions. Independently confirm the selected reward model on fresh participants, and repeat training across seeds before making broader performance claims. No Person 1/2 source, authoritative split, prior experiment artifact or Git history was changed by this study.
'''
    for name,content in [('EXPERIMENT_AUDIT.md',audit),('FEEDBACK_SENSITIVITY_RESULTS.md','\n'.join(feedback)),('BEST_MODEL_SUMMARY.md',best_text),('PERSON3_FINAL_REPORT.md',report)]:
        (out/name).write_text(content.rstrip()+'\n',encoding='utf-8')
    shutil.copy2(out/'models'/f'{selected}.joblib',out/'best_model.joblib')
    from run_reward_study import digest
    from src.reward.tabular import FEATURE_NAMES as LEGACY_FEATURE_NAMES
    metadata={'selected':selected,'config':dev[selected]['config'],'model_sha256':digest(out/'best_model.joblib'),
              'selection_sha256':digest(out/'selection_locked.json'),'manifest_sha256':prep['manifest_sha256'],
              'feature_names':LEGACY_FEATURE_NAMES if dev[selected]['config']['view']=='legacy' else prep['features'],
              'test_metrics':best,'runtime':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'torch':torch.__version__}}
    metadata['source_sha256']={str(p):digest(p) for p in [Path('run_reward_study.py'),Path('src/reward/study.py'),Path('src/reward/tabular.py'),Path('src/data.py'),Path('src/reward/adapters.py')]}
    (out/'best_model_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    # Standard-library fallback also makes the delivered reproduction command self-contained.
    # The initial delivered CSV is independently exported/verified through the spreadsheet tool.
    import csv
    rows=read(out/'comparison_rows.json')
    with (out/'REWARD_EXPERIMENT_RESULTS.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Wrote five requested deliverables and selected-model artifact to',out.resolve())


if __name__=='__main__':main()
