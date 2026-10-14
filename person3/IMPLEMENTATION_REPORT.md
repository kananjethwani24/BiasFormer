# Person 3 implementation report — 14 October 2026

## Outcome

Person 3's software modules and runnable workflows are implemented on top of the
fixed Person 1 repository. **74 tests pass**, including all seven original parser
tests. Source checksums confirm that `run_pipeline.py` and `test_parse.py` are
unchanged. The implementation also corrects Peterson's cumulative action-option
problem in the Person 3 data adapter.

This is not a claim that the full BiasFormer research experiment is complete.
No shared trained encoder was supplied, and Bahrami is absent from the provided
data. The earlier claimed 111 tests, 125,083 Bahrami masking pairs and Bahrami
baseline scores are not independently reproduced here.

## Delivered capabilities

- Task-specific reward parsing with missing/ambiguous feedback handling.
- Immediate-reward scalar/action-value prediction; training-only normalization;
  masked and weighted MSE/Huber losses; prediction error; early stopping;
  checkpoint save/reload; separate train/validation/test handling.
- Q-learning and mathematically equivalent action-specific Rescorla–Wagner baseline.
- Immutable original/modified contexts, feedback-only masking, deterministic
  split-safe donor selection, and explicit counterfactual reward interfaces.
- Differentiable JS, chosen-action probability changes, L1 movement, entropy
  change, argmax-change rates and generic value-change diagnostics.
- Consistency, margin and justified directional feedback objectives, plus a
  combined choice/reward/feedback loss for Person 2's shared training loop.
- Keyed prediction-error association and descriptive human stay/switch summaries.
- CLI preparation, constant reward baseline, cached-representation training,
  saved-pair reconstruction, and externally supplied model inference.
- Clear Person 2 input contracts and Person 5 output records.
- Sharded representation export through a supplied encoder, with target actions
  and rewards excluded from encoder inputs.
- Streaming paired inference with automatic no-intervention checks that reject
  unstable predictions on repeated identical inputs.
- Matched-input model comparisons, keyed prediction-error exports and a runnable
  prediction-error association command.
- A self-contained project folder with the supplied source data copied unchanged,
  exact file locations and a readiness report. No Git operations were performed.

## Verified real-data artifacts

The supplied histories contain **4,482,244 trials in 37,226 participant–experiment
sessions**, spanning seven experiments. The exported participant manifest has
29,777 training / 3,720 validation / 3,729 test assignments, with no cross-split
overlap for the same `(experiment, participant)` key.

The audit found 921,260 explicit received-reward observations in Peterson, and
944,233 sampling observations in Wulff. These are distinct feedback types; a
sampling observation is not treated as a paid reward. Other experiments have no
approved numeric-reward adapter in this package.

For Peterson, **910,303 reward-masking pairs** were saved: **727,117 training,
90,997 validation and 92,189 test**. This full run has no pair cap. Each generated pair validates temporal order,
same participant/task/target, unchanged actions and states, and replacement of
only the source experienced-reward span. Context SHA-256 hashes enable replay
verification. Unchosen feedback remains visible by design. The earlier 10,000-pair
diagnostic remains a historical sample; use `results/peterson_full` for current work.

The full Peterson descriptive analysis covers 727,117 training, 90,997 validation
and 92,189 test transitions with supported prior feedback. Test key-repetition
probability is approximately 0.731. This is descriptive behavior across changing
problems, not proof of a causal feedback effect or a stable semantic action.

The real training-mean reward baseline predicts **11.2975308474 points**:
- Training MSE: 456.277556; RMSE: 21.360654; MAE: 15.644008.
- Validation MSE: 460.584353; RMSE: 21.461229; MAE: 15.755726.
- Test MSE: 446.516529; RMSE: 21.130938; MAE: 15.542814.

These are **Peterson constant-baseline results**, not Bahrami or neural results.
Only training rewards determine the constant; training transitions determine the
reward quantile boundaries used in held-out descriptive summaries.

## Verification

`results/pytest.log` records the passing suite. Tests exercise future-information
poisoning, pair alignment, feedback-only changes, active options, donor leakage,
zero probabilities and gradients, masked invalid rows, all-masked batches,
split overlap rejection, training-only normalization, checkpoint reloads,
integration gradients, saved-pair hash validation and CLI workflows.

`results/synthetic_validation/summary.json` records software-only value training
and feedback inference. Its synthetic checkpoint is explicitly labeled through
its directory and encoder provenance. Synthetic metrics must not appear as human
research performance in a report.

`results/provenance.json` records the input archive hash, unchanged original
source checks and installed package versions. The complete package includes the
supplied `output/participant_histories.jsonl` and Parquet files, copied unchanged.
`results/completion_audit.json` independently checks all 910,303 saved pair records
for unique IDs, correct temporal order and original split membership, and records
SHA-256 hashes confirming the copied data is identical to the supplied data.

## Pending real experiments

1. Supply Bahrami histories/raw transcripts and the original accepted split file.
2. Audit Bahrami's task grammar and reward range on those actual files.
3. Supply Person 2's trained encoder/tokenizer/checkpoint, representation timing
   and action mapping; export pre-decision features or connect the joint loss.
4. Run the value trainer and feedback evaluator on the real shared model.
5. Compare with a no-intervention control and a model without the feedback
   auxiliary objective; select hyperparameters without test-set tuning.

Real swaps remain **not approved for research use** until task semantics justify
the donor/replacement. No Transformer, cognitive-bias head or RMT was fabricated
to replace another team member's contribution.

The user confirmed that no Person 2 model is currently available. These remaining
real-model experiments are external dependencies, not completed research results.
All standalone implementation and available-data processing described above is
complete. See `FILES_AND_STATUS.md` for exact local paths.
