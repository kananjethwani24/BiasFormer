# Person 3: reward prediction and feedback-aware learning

This source-only module is integrated alongside the existing Person 1 pipeline
and Person 4 `biasformer/` package. It does not replace either implementation.
Datasets, generated results, prediction caches, and trained checkpoints are
intentionally excluded from Git. Run the commands below to create local outputs.

## Included components

- `src/reward/value.py`: scalar/action-value heads, training-only normalization,
  masked MSE/Huber losses, checkpoint loading, and prediction errors.
- `src/reward/baselines.py`: Q-learning without bootstrapping / action-specific
  Rescorla-Wagner updates and training-session hyperparameter fitting. These are
  mathematically the same immediate-reward update, not independent baselines.
- `src/data.py`, `src/reward/adapters.py`: chronological contexts, preserved
  participant splits, numeric feedback extraction, and legal-action validation.
- `src/feedback/pairs.py`: controlled reward masking, pair validation and
  experimental swap helpers. Real reward swaps are not approved research evidence.
- `src/feedback/inference.py`, `feedback_metrics.py`, `analysis.py`: aligned
  prediction comparison, no-intervention controls, JS/L1/entropy/choice shifts,
  behavioral summaries, and feedback sensitivity.
- `src/integration.py`, `src/feedback/feedback_loss.py`: differentiable choice,
  reward and feedback objectives for a supplied shared Transformer.
- `export_representations.py`, `train_value.py`, `evaluate_feedback.py`,
  `compare_feedback.py`: data/model integration entry points.
- `src/reward/tabular.py`, `study.py`, `choice.py`, `choice_ensemble.py`,
  `switching.py` and their runners: reproducible independent reward and auxiliary
  choice-model studies. These are not Person 2's shared Transformer.

## Install and test

From the repository root:

```powershell
python -m pip install -r person3/requirements.txt
# Optional XGBoost experiment and its dependency-specific test:
python -m pip install -r person3/requirements-choice.txt
python -m pytest -q tests
Set-Location person3
python -m pytest -q
python person3.py synthetic-check
```

The synthetic check validates software only and creates ignored local outputs.
The source bundle's old Person 1 parser and its seven tests are intentionally
not copied: the repository's current `run_pipeline.py` remains authoritative.

## Use the existing data and splits

Run these commands from `person3/`. They read Person 1's existing outputs without
rerunning preprocessing or changing participant assignments:

```powershell
python person3.py audit --histories ../output/participant_histories.jsonl --out results/data_audit.json
python person3.py export-splits --data-dir ../output --out results/split_manifest.json
python person3.py prepare --histories ../output/participant_histories.jsonl --manifest results/split_manifest.json --experiment peterson2021using/exp1.csv --out results/peterson_full
```

The export reads the existing train/validation/test Parquet assignments; it does
not resplit participants. Supply your authoritative existing manifest instead
if your data directory differs. The default masking configuration uses Peterson.
`run_baselines.py` currently expects a fixed-action Bahrami dataset; do not apply
that CLI to changing Peterson lottery identities without a validated task reset
and mapping. Its underlying baseline functions are tested with explicit fixtures.

## Reproduce the independent studies

After the data audit and manifest export above, run in dependency order:

```powershell
python improve_reward_baseline.py --histories ../output/participant_histories.jsonl --manifest results/split_manifest.json
python run_reward_study.py --stage all --histories ../output/participant_histories.jsonl --manifest results/split_manifest.json
python verify_reward_study.py
python report_reward_study.py
python run_choice_optimization.py --stage all --histories ../output/participant_histories.jsonl
python report_choice_optimization.py
python run_choice_boosting.py
python run_switch_optimization.py
```

These runs can be expensive and generate local caches/checkpoints. Completed
stages resume; use a separate output directory for new configurations rather than
mixing incompatible cached experiments. Derived choice studies consume the prior
reward-study and choice-study caches. Install the optional requirements before
running the XGBoost round.

## Shared-model integration and limitations

See [INTEGRATION.md](INTEGRATION.md) for the encoder/predictor interfaces,
representation timing metadata, action mappings, and joint-loss API. Inputs must
exclude the current choice/outcome and all future trials. An actual Person 2
checkpoint is still required for shared-Transformer inference. Auxiliary
feedback objectives default to disabled until a task-specific rationale exists.

The earlier development study reported 80.74% auxiliary choice accuracy on
74,640 reused held-out decisions. That number is not full BiasFormer accuracy,
not a fresh confirmation result, and not rerun as part of this source-only
integration. The checkpoints/data needed to reproduce it are not in Git.
The historical implementation notes are retained in `DEVELOPMENT_HISTORY.md`,
`IMPLEMENTATION_REPORT.md`, `FILES_AND_STATUS.md` and `REWARD_IMPROVEMENT.md`;
their local output/checkpoint references describe the development workspace.

See [the repository integration note](../docs/person3_reward_feedback.md) for
scope, publishing exclusions and verification results.
