# Reward-prediction improvement — 19 November 2026

## What accuracy means here

No measured shared BiasFormer next-choice classification accuracy is available.
The previously reported 73.1% was observed human key repetition, not model accuracy.
Reward prediction is regression: report RMSE, MAE, MSE and R-squared, not an
invented accuracy percentage. Synthetic validation is not research performance.

## Implemented and evaluated locally

Added `src/reward/tabular.py`, `improve_reward_baseline.py` and four feature tests.
The new baseline uses histogram gradient boosting, with 23 pre-decision features:
visible option payoffs, explicitly stated probabilities/expected values, earlier
choices, and earlier received rewards. Unknown probabilities remain missing;
their expected values are not invented. Feedback history resets when a new
problem description appears. No current action, current outcome, participant ID,
or future trial enters the features.

Original participant splits were reused: 735,880 training reward observations,
92,080 validation observations and 93,300 test observations. Two prespecified
configurations and the constant baseline were compared using validation RMSE.
The selected regressor has 15 leaves and 100 iterations. The larger candidate
did not improve validation RMSE and was not selected. Test results did not select
the model. The test set has been inspected in prior development, so these are
development held-out results, not a new confirmatory benchmark.

## Real Peterson test results

- Constant baseline RMSE: 21.130938; improved RMSE: **17.590284**.
- Relative RMSE reduction: **16.7558%**.
- Constant MAE: 15.542814; improved MAE: **9.666886**.
- Constant MSE: 446.516529; improved MSE: **309.418096**.
- Improved R-squared: **0.306944**. This is not 30.7% classification accuracy.
- Validation RMSE: 17.825147; training RMSE: 17.662080.
- Test reward range: -50 to 172 points; test standard deviation: 21.129477.

The old RMSE was approximately the reward standard deviation because the old
baseline always predicted the same reward. The new model reduces that error,
but substantial unpredictability remains. Gambling outcomes are stochastic;
zero realized-reward RMSE is not a defensible automatic target.

## Feedback diagnostic and honest limitation

Masking reward-history features at test time changed RMSE from 17.590284 to
17.594503. This small difference does not establish useful feedback learning.
The diagnostic also introduces a missing-feature distribution shift. Do not
claim a causal result or that this model has learned human feedback sensitivity.
This model is a reward-regression baseline, not the shared Transformer, not a
human next-choice classifier, and not a replacement for Person 2's model.

## Recommended next experiments

1. Train otherwise identical models with task-only features versus task plus
   reward history, selecting settings on participant-held-out validation data.
   This distinguishes payoff-information benefits from feedback benefits better
   than missing-feature masking alone.
2. Connect Person 2's pre-decision encoder to the existing value and choice heads.
   Report next-choice accuracy/NLL separately from reward RMSE/MAE. For action-value
   predictions, maintain a valid semantic action mapping; never feed the current
   answer into features to make the score look better.
3. Model reward uncertainty and assess distributions/calibration as well as means.
   Separate known-probability problems from unknown-probability problems to locate
   where reward history helps. These evaluations are proposed, not completed.
4. Add participant-clustered uncertainty estimates and use a fresh locked test
   set or an agreed evaluation protocol for confirmatory research.

## Files and commands

Saved model: `results/improved_reward_baseline/reward_regressor.joblib`.
Saved metrics: `results/improved_reward_baseline/summary.json`.
Saved held-out predictions: `results/improved_reward_baseline/test_predictions.npz`.
Latest test log: `results/pytest_reward_improvement.log` — **78 tests passed**.

Run from the project root:

```powershell
python -m pip install -r requirements.txt
python improve_reward_baseline.py
python -m pytest -q
$r = Get-Content results/improved_reward_baseline/summary.json -Raw | ConvertFrom-Json
$r.splits.test | Format-List
```

Model serialization was produced with scikit-learn 1.8.0; use the same version
when reloading this checkpoint for reproducibility. Only load trusted joblib files.
The original baseline results remain intact. These updates have not been pushed
to GitHub. The earlier complete ZIP remains its original snapshot; the new
`Person3_reward_improvement_update.zip` contains the changed/new files to overlay
on the complete project.

Implementation reference: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html
