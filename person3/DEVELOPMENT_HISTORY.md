# BiasFormer — Person 3 reward and feedback module

**Current choice model: 80.74% accuracy**, improved from 80.37% on the same
74,640 test decisions. The selected ensemble combines a participant-adaptive
stay/switch classifier (75%) with the previous neural choice classifier (25%).
Accuracy over all 93,300 reward-eligible decisions is 77.94%. The 90% target
remains unmet. All **98 tests pass**.

The current artifact is `results/switch_optimization_v3/selected_model.joblib`;
the project-level pointer is `CURRENT_CHOICE_MODEL.json`. It requires the
86-column adaptive input built by `src/reward/switching.py`, extending the prior
60 features. Read the [current results and reproduction instructions](results/switch_optimization_v3/RESULTS.md).
Earlier model artifacts and reports below are retained for comparison.

**Further 90%-target experiment:** three XGBoost variants, two additional neural
models, and three weighted ensembles did not displace the prior model under
validation selection. Same-cohort test accuracy remains **80.37%**; **90% was
not achieved**. All **95 tests pass**. See the
[second-round results](results/choice_boosting_v2/RESULTS.md).

**Choice-classifier update:** the independently optimized auxiliary neural
classifier achieves **80.37%** accuracy versus **78.53%** on the same 74,640
held-out decisions. This is a **1.84 percentage-point** gain; **90% was not
reached**. Accuracy over all 93,300 reward-eligible decisions, including first
decisions, is **77.64%**. These are auxiliary classifier results, not the shared
BiasFormer Transformer. All **92 tests pass**.

See [choice optimization results](results/choice_optimization_v1/CHOICE_OPTIMIZATION.md).
The saved inference bundle is `results/choice_optimization_v1/best_choice_model.joblib`.
Run `python run_choice_optimization.py --stage all` to resume the study and
`python report_choice_optimization.py` to regenerate its report and model bundle.
The study uses previously visible missed-reward feedback, earlier choice/reward
sequences, and past-only participant summaries. Selection uses validation;
the original participant splits and reward-study artifacts are preserved.

**19 November controlled-study update:** 17 configurations were compared using
the original participant splits. The validation-selected action-specific model
achieves test RMSE **17.5590**, MAE **9.5559**, and R² **0.3094**: a small **0.18%**
RMSE improvement over the reproduced 17.5903 model, and **16.90%** over the
constant baseline. These are reward-regression metrics, not classification accuracy.
All **88 tests pass**.

Start with [the final research report](results/reward_study_v1/PERSON3_FINAL_REPORT.md)
and [the experiment CSV](results/reward_study_v1/REWARD_EXPERIMENT_RESULTS.csv).
The five requested reports, saved best model and validation-selection record are
in `results/reward_study_v1/`. `run_reward_study.py` reproduces the experiments;
`verify_reward_study.py` checks real inference and interventions;
`report_reward_study.py` rebuilds the reports. The earlier results remain in
`REWARD_IMPROVEMENT.md` and `results/improved_reward_baseline/`.

The best reward model excludes experienced-reward history. Separate feedback
models demonstrably respond to reward masking, but matched comparisons do not
establish a reward-prediction benefit. Shared Person 2 Transformer inference
remains pending. The old test set was reused and is not a fresh confirmation set.

This package extends **BiasFormer_person1_fixed.zip**. Person 1's `run_pipeline.py`
and seven original parser tests are preserved. The additions implement Person 3's
reward prediction, feedback objectives, controlled input pairs, behavioral
baselines, sensitivity analysis and integration contracts.

**The supplied data does not contain Bahrami. No shared Transformer/checkpoint is
included. Shared-Transformer research results and the previously reported Bahrami results
cannot be reproduced from these inputs.** Synthetic outputs are software checks.

## Install and combine with your existing data

The current complete package includes the supplied Person 1 `output` data folder.
Its contents are copied unchanged from your fixed ZIP. Extract the package, open
a terminal in its root, then install dependencies and run the checks below.

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python person3.py audit --histories output/participant_histories.jsonl --out results/data_audit.json
python person3.py export-splits --data-dir output --out results/split_manifest.json
```

The exporter preserves exact `(experiment, participant)` membership from the
existing Parquet files and rejects overlap. It never generates replacement splits.
The included manifest was exported from the supplied fixed ZIP.

## Run Person 3 on the available data

Peterson contains literal experienced rewards and separately stated unchosen
outcomes. The implemented diagnostic masks **only the experienced numeric reward**;
it retains unchosen feedback. This is partial feedback removal, not removal of all
information about task outcomes, and not a causal counterfactual experiment.

```powershell
python person3.py prepare --histories output/participant_histories.jsonl --experiment peterson2021using/exp1.csv --manifest results/split_manifest.json --out results/peterson_full
python person3.py synthetic-check
```

`--max-pairs` limits saved pairs, not the human descriptive analysis or constant
reward baseline. The cap selects the first valid pairs in file order; **this is
not a representative research sample**. Omit it for all eligible pairs. Explicit
`--experiment` overrides the Bahrami default in `configs/person3.json`.

The delivered full run contains **910,303 pairs**: 727,117 training, 90,997
validation and 92,189 test. No pair cap was used. The earlier capped diagnostic
is a historical sample; use `results/peterson_full` for the complete outputs.

Outputs: compact `masking_pairs.jsonl` (IDs, intervention, context hashes, split,
window length), `behavior.jsonl` (observed transitions), and `summary.json`.
Contexts are reconstructed from the unchanged source histories, preventing large
duplicate text files. Never delete the source histories needed for reconstruction.

Reward quantile boundaries are learned from training transitions when a manifest
and training transitions are available. Human descriptions use recorded keys;
they do not assert that the same key always has the same task meaning. Correlations
are descriptive and unadjusted for clustering; no p-values or causal effects are
claimed. Observed positive/negative rewards retain their signs; no invented win/loss
threshold is used.

## Run the original Bahrami workflow when its files are available

Provide histories for `bahrami2020four/exp.csv` and the **saved original** participant
manifest (608 train / 130 validation / 131 test if that is the accepted split).
The current seven-experiment manifest is not a replacement for it. Bahrami's
adapter accepts explicit `You get/receive/received/win/won NUMBER points` feedback
and the reported 1–98 reward range. Validate it against raw transcripts before
research use; it was not verified against missing Bahrami data in this delivery.

```powershell
python person3.py prepare --histories bahrami_histories.jsonl --manifest bahrami_split_manifest.json --out results/bahrami_input_diagnostic
python run_baselines.py --histories bahrami_histories.jsonl --manifest bahrami_split_manifest.json --out results/bahrami_baselines
```

These commands fail if Bahrami is absent. They do not silently substitute another
experiment. Q-learning is fit by training-session choice NLL, with reward scaling
fit on training rewards only. Values reset between participants. The immediate
chosen-action update is mathematically the same as this implementation's
Rescorla–Wagner update; it is not presented as a second independent baseline.

## Modules

- `src/reward/adapters.py`: task-specific numeric feedback extraction and replacement.
  Cumulative scores, hypothetical offers and arbitrary numbers are not treated as rewards.
  Wulff sampling observations are explicitly distinguished from received payment.
- `src/data.py`: immutable histories, pre-decision contexts, exact split manifests.
  For Peterson, active options are rebuilt from visible current problem descriptions
  instead of retaining Person 1's cumulative keys from previous problems.
- `src/reward/value.py`: scalar value or chosen-action value head, training-only
  normalization, masked/weighted MSE and Huber losses, reward prediction error,
  early stopping, checkpoint save/load and held-out evaluation.
- `src/reward/baselines.py`: Q-learning / action-specific Rescorla–Wagner.
- `src/feedback/pairs.py`: validated reward masks, explicit counterfactuals and
  deterministic donor selection with logged provenance and split/temporal checks.
- `src/feedback/feedback_metrics.py`: differentiable JS, chosen-action probability
  shifts, L1 movement, entropy differences, argmax changes and value changes.
- `src/feedback/feedback_loss.py`: consistency, bounded sensitivity margin and
  externally justified directional objectives; invalid rows are excluded safely.
- `src/feedback/analysis.py`: observed stay/switch descriptions and keyed t→t+1
  prediction-error association, including constant/insufficient-sample handling.
- `src/feedback/inference.py`: action-aligned batched inference and micro/participant
  macro reporting for Person 5.
- `src/integration.py`: joint choice/reward/feedback objective for Person 2's loop.
- `train_value.py`, `evaluate_feedback.py`: runnable integration entry points.
- `export_representations.py`: exports Person 2's pre-decision features into
  split-preserving NPZ shards. No target action/reward is passed to the encoder.
- `compare_feedback.py`: compares two models on identical held-out pairs.
- `analyze_prediction_errors.py`: joins source-trial value errors to subsequent
  choice-distribution changes, preserving participant and trial identities.
- `check_readiness.py`: reports which supplied data/model artifacts are available.

Paired inference now repeats original inputs as a no-intervention control and
fails if predictions drift beyond tolerance. Full inference streams contexts and
writes record JSONL separately from its compact summary. Value training exports
keyed prediction-error JSONL in original reward units.

## Configuration

`experiment` and `max_history` control pair preparation. `seed`, `reward_loss` and
`huber_delta` control `train_value.py` (CLI overrides exist for seed/loss).
`js_log_base` controls inference and the configured joint objective. The joint
objective also reads `feedback_objective` and `feedback_weight`.

Feedback weight defaults to **zero**: using a margin merely to force sensitivity
would manufacture the effect being measured. Enable an auxiliary objective only
with a task-specific rationale, choose hyperparameters without test-set tuning,
and compare against an otherwise identical model trained without that objective.
The mask token is fixed as `[MASKED_REWARD]`; the tokenizer behavior must be audited.

## What remains external

See `INTEGRATION.md` for exactly what Person 2 must provide. This package does not
implement their Transformer, Person 4's cognitive-bias heads, or RMT. Real neural
training and feedback sensitivity evaluation require the actual shared encoder,
its choice head, explicit action mapping, checkpoint provenance and usable data.
The original note's 111 tests and Bahrami metrics were not supplied as code/results;
they are not claimed as reproduced here.
