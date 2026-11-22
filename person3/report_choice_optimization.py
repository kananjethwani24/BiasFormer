"""Summarize real held-out choice results and export the selected inference bundle."""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from run_choice_optimization import load
from run_reward_study import digest
from person3 import save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='results/choice_optimization_v1')
    args=parser.parse_args();out=Path(args.out)
    evaluation=json.loads((out/'evaluation.json').read_text());lock=json.loads((out/'selection_locked.json').read_text())
    provenance=json.loads((out/'prepared.json').read_text())
    assert evaluation['selection_sha256']==digest(out/'selection_locked.json')
    assert provenance['source_sha256']==provenance['prior_provenance']['dataset_sha256']
    selected=lock['selected'];name=selected['name'];result=evaluation['models'][name];accuracy=result['primary']['accuracy']
    baseline=.7852625937834941;gain=accuracy-baseline;ci=evaluation['uncertainty']
    model=joblib.load(out/'models'/f'{name}.joblib')
    bundle={'model':model,'threshold':selected['threshold'],'feature_layout':provenance['feature_layout'],
            'canonical_action_mapping':'src.reward.study.canonical_options using visible task offers',
            'feature_builder':'src.reward.choice.enriched_features plus counterfactual_prefix; emit before target update',
            'scope':evaluation['scope']}
    joblib.dump(bundle,out/'best_choice_model.joblib')
    test=load(out,'test')
    with threadpool_limits(limits=4):
        reloaded=joblib.load(out/'best_choice_model.joblib')
        p=reloaded['model'].predict_proba(test['x'])[:,1]
        saved=np.load(out/'predictions'/f'{name}_test.npy')
        # Float32 neural kernels can round differently with a different thread count.
        np.testing.assert_allclose(p,saved,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(p>=selected['threshold'],saved>=selected['threshold'])
        reload_error=float(abs(p-saved).max())
    models=[]
    validation={m['name']:m for m in lock['models']}
    for n,r in evaluation['models'].items():
        models.append(f"- `{n}`: validation accuracy at threshold 0.5 **{100*validation[n]['val']['accuracy']:.3f}%**; test primary accuracy **{100*r['primary']['accuracy']:.3f}%** (threshold {r['threshold']:.3f}); test log loss {r['primary']['log_loss']:.6f}.")
    tests=(out/'software_tests.log').read_text(encoding='utf-8',errors='replace').strip() if (out/'software_tests.log').exists() else 'See automated tests in tests/test_choice_optimization.py.'
    status='The requested 90% target was reached on this reused held-out cohort.' if accuracy>=.9 else 'The requested 90% target was NOT reached. These results support an improvement, not a claim of 90% accuracy or a proven accuracy ceiling.'
    report=f'''# Auxiliary choice-model optimization

Selected model: **{name}**. Same-cohort test accuracy: **{100*accuracy:.3f}%**, compared with the original **{100*baseline:.3f}%**. Change: **{100*gain:+.3f} percentage points**. Relative error reduction: **{100*gain/(1-baseline):.2f}%**.

{status}

This is the Person 3 auxiliary next-choice classifier on Peterson data, not the shared Person 2 Transformer and not reward-regression accuracy. The previous reward-regression model and reports are preserved separately.

## What changed

- Increased model capacity: 31/63/127-leaf boosted classifiers with 200/300 iterations, and a regularized 15-leaf 500-iteration model.
- Added previous **missed reward** feedback that was visible to the participant, previous regret, and per-option historical outcomes. The current trial's missed/received reward is never used as an input.
- Added four previous action/reward pairs, payoff differences, and earlier participant behaviour across problems. Participant IDs are not model inputs. Personal summaries reset between participants and use only earlier reward-eligible rows.
- Tested a no-missed-feedback ablation, a 128/64-unit ReLU neural classifier trained with binary cross-entropy, and a validation-selected three-model probability ensemble.
- Compared decision thresholds 0.35–0.65 on validation only. Selection prefers lower complexity within 0.05 percentage points of the highest validation accuracy, then log loss. All configurations, threshold candidates and the frozen choice are saved.

## Evaluation conditions

Training used the original 735,880 reward-eligible rows. Validation used the original split; the primary validation objective was the same previous-reward-observed subset corresponding to the reported 78.53% benchmark. The test comparison covers **{result['primary']['n']:,} decisions from {ci['participants']:,} held-out participants**, exactly the original primary cohort. No confidence filtering or selection of easy cases was used.

The new model's accuracy over **all {result['all_reward_eligible']['n']:,} reward-eligible test decisions**, including first decisions, is **{100*result['all_reward_eligible']['accuracy']:.3f}%**. This secondary cohort must not be confused with the 74,640-decision primary benchmark.

Observed earlier decisions and feedback are available at each prediction, just as in the original benchmark. This is chronological observed-history prediction, not a rollout that feeds the model's own guessed choices back into future inputs. Evaluation is participant-separated, not task-separated. This test cohort has been examined in previous studies and is not a fresh confirmation set.

The selected model's validation accuracy at its frozen threshold **{selected['threshold']:.3f}** is **{100*selected['accuracy']:.3f}%**. Selection SHA-256: `{evaluation['selection_sha256']}`. Test predictions were produced only after this selection was frozen. No test-based tuning followed.

## Uncertainty and baselines

Participant-cluster bootstrap (1,000 draws, seed 1719; fixed fitted models):

- Test accuracy 95% interval: **{100*ci['accuracy_ci'][0]:.3f}% to {100*ci['accuracy_ci'][1]:.3f}%**.
- Paired accuracy gain over the original model, 95% interval: **{100*ci['paired_accuracy_gain_ci'][0]:+.3f} to {100*ci['paired_accuracy_gain_ci'][1]:+.3f} percentage points**.
- Always repeat the immediately previous choice: **{100*evaluation['repeat_previous_action']['accuracy']:.3f}%** on the same primary cohort.
- Selected-model primary log loss: **{result['primary']['log_loss']:.6f}**; Brier score: **{result['primary']['brier']:.6f}**.

These intervals do not include training-seed uncertainty. They are exploratory, not a confirmation of performance on new data.

## Fixed model comparisons

Only the selected model uses its validation-chosen threshold in the test entries; other entries use 0.5. The full model/threshold search is in `selection_locked.json`.

{chr(10).join(models)}

## Software validation and saved model

```text
{tests}
```

New tests check parsing, problem resets, current/future target exclusion, and isolation between participants. Original benchmark accuracy reproduced exactly. The source dataset and participant-split hashes match the prior study. The exported bundle was reloaded and reproduced all {len(p):,} saved test decisions exactly, with maximum probability difference {reload_error:.3g} (float32 tolerance 1e-6).

`best_choice_model.joblib` contains the fitted model, frozen decision threshold and feature layout. Input is a 60-column feature array constructed by the supplied builders, never the target choice/outcome. For two-column probabilities, canonical action 1 is predicted when column 1 is at least the saved threshold; otherwise predict canonical action 0. Convert to visible action labels using the recorded canonical mapping.

## Reproduce

From the project root:

```powershell
python run_choice_optimization.py --stage all
python report_choice_optimization.py
Get-Content results\\choice_optimization_v1\\CHOICE_OPTIMIZATION.md
```

Completed stages resume from saved artifacts. For a separate complete rerun preserving these results, use `--out results/choice_optimization_reproduction` on both scripts. The original reward study cache and original dataset are required.

## What remains

The 90% target must be validated on the full intended cohort, not achieved by training-set scoring or selectively omitting difficult choices. Additional gains may require better task/context measurements or a trained sequential representation from Person 2; these are future experiments, not guaranteed improvements. Fresh participants and multiple training seeds are needed to confirm the gain. No Person 1/2 source or Git history was modified.
'''
    (out/'CHOICE_OPTIMIZATION.md').write_text(report,encoding='utf-8')
    save(out/'best_choice_metadata.json',{'selected':selected,'test':result,'uncertainty':ci,'goal_90_reached':accuracy>=.9,
        'reload_check':{'rows':len(p),'identical_decisions':True,'max_probability_difference':reload_error},
        'model_sha256':digest(out/'best_choice_model.joblib'),'source_sha256':{str(p):digest(p) for p in [Path('src/reward/choice.py'),Path('run_choice_optimization.py')]}})
    print(f'Test accuracy {accuracy:.3%}; original {baseline:.3%}; gain {100*gain:+.3f} percentage points; 90% reached: {accuracy>=.9}')
    print('Saved report and inference bundle:',out.resolve())


if __name__=='__main__':main()
