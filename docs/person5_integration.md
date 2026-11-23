# Person 5 shared BiasFormer integration

This workflow connects the team's existing implementations to one ModernBERT
backbone. It prepares canonical examples, trains with masked supervision, selects
a checkpoint on validation data, and evaluates held-out participants. Historical
standalone metrics and checkpoints remain separate from new shared-model runs.

## Source contributions

| Contribution | Source reviewed | Reused implementation |
|---|---|---|
| Data and bias module | `main` at `d95cab8` | `run_pipeline.py`, `biasformer/bias_*`, permitted bias features |
| ModernBERT choice model | `biasformer-complete` at `f61faa5` | Notebook input construction, role tokens, pooling and choice-head layout |
| Reward and feedback | `person3-reward-feedback` at `9e64fec` | Reward head/normalization, masked losses, feedback pairs/inference, Q/RW functions |

The older `person-3-reward-feedback` branch is not used as the integration base.
The integration branch includes the newer Person 3 contribution and merges the
Person 2 branch. The original notebook and result figures/tables are preserved.

`scripts/extract_person2.py` extracts a fixed whitelist of definitions with Python
AST parsing. It does not execute notebook cells. Its generated `person2.py`
preserves the original two-action choice-head state-dictionary layout. Changes
needed for integration live in the `joint_*` modules.

## What is connected

`joint_model.py` shares the Person 2 pooled representation across its existing
choice head, Person 3's scalar immediate-reward head, and Person 4's four-output
classification and ordinal-intensity heads. The role-aware model pools at exactly
one `[CURRENT_DECISION]` marker; the plain model uses the closing separator.

The weighted objective includes choice cross-entropy, normalized-reward Huber,
masked bias BCE, ordinal intensity loss and an optional feedback term. Each
component uses its own valid-target mask. Unknown labels are never negatives.
Reward mean and scale are fitted only on training targets and saved as buffers.

Choice/reward examples are pre-decision trial contexts. Bias examples are separate
participant assessments, interleaved in training and sharing the same backbone.
They do not repeat a participant label across every trial. Overconfidence inputs
include only the 20 grammar-answer indices. Confirmation inputs serialize the
existing permitted feature extractor's outputs, using separate task phases or
no-feedback choices. These are retrospective assessments, not claims of advance
prediction of confirmation bias. Label-generating scores, self-reports, fitted
parameters and target/evidence tables are excluded from encoder inputs.

The output order is always `anchoring, framing, confirmation, overconfidence`.
Anchoring and framing remain unassessable for individual training. Prediction
exports use null for untrained outputs. A four-slot head does not establish four
trained capabilities. Person 4's historical MLP weights have incompatible input
dimensions and are not relabeled as ModernBERT weights.

## Install and validate

Run commands from the repository root. A local virtual environment is recommended.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-integration.txt
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m biasformer.integrate smoke --out output/person5/smoke
```

The smoke output must be a new directory. It trains a tiny randomly initialized
ModernBERT on synthetic trial/assessment examples, exercises feedback gradients,
reloads the selected checkpoint, checks prediction identity and runs Person 3's
feedback evaluator with repeated-input controls. Every result is labeled as
software validation. The regular test suite does not require internet or GPUs.

`requirements-person5-lock.txt` records the tested Windows Python 3.13 environment.
Use the regular requirements for other platforms and the appropriate PyTorch
build for the target GPU. The optional XGBoost study remains separately installed
with `person3/requirements-choice.txt`.

## Prepare team data

Use the team's authoritative `train.parquet`, `val.parquet`, `test.parquet` files.
Generated data and model checkpoints were not published in the reviewed source
branches. If those files are unavailable, reproduce them using the existing
`run_pipeline.py`; reproduce bias exports using the Person 4 guide. Do not
regenerate splits when the authoritative outputs are already available.

```powershell
.venv/Scripts/python -m biasformer.integrate prepare --splits output --out output/person5/data --experiments peterson --max-history 5 --feedback-mask
```

To include available validated bias targets in a fresh prepared directory:

```powershell
.venv/Scripts/python -m biasformer.integrate prepare --splits output --out output/person5/data_joint --experiments peterson --max-history 5 --feedback-mask --bias-labels output/real_bias/bias_labels_all.parquet --jansen output/real_bias/jansen_overconfidence_participants.parquet --psych101 data/psych101/prompts_training.jsonl
```

Confirmation labels require their raw Psych-101 sources for the permitted feature
extractor. Missing required sources cause an explicit error. Participants without
any assessable bias target are omitted from assessment batches. Split conflicts
between trial and bias exports are rejected, rather than silently repaired.

Supported two-action choice tasks are `peterson`, `ruggeri`, `wulff_desc`.
Select multiple names after `--experiments` to include them. This is within-task
held-out-participant evaluation when all are in training; it is not zero-shot
transfer. Other Person 1 experiments require audited task-specific renderers.

Preparation writes supervised JSONL files, canonical histories, a split manifest
and a dataset manifest with source/prepared-file hashes. Current available actions
come from displayed option descriptions, not the experiment-wide set of observed
key presses. Problems are carried forward before history truncation, so a short
context cannot lose the current problem. Current choices, current outcomes and
future trials are excluded from trial inputs. Overlong inputs fail explicitly;
they are not silently truncated past the prediction marker.

## Train the shared model

Use an appropriate GPU for full-scale runs. The default downloads the pretrained
ModernBERT-base backbone and trains the heads jointly. Initializing from the
team's trained choice checkpoint is optional, but required to reproduce or extend
that specific model.

```powershell
.venv/Scripts/python -m biasformer.integrate train --data output/person5/data_joint --config configs/person5/joint.json --out output/person5/joint_run --epochs 3 --batch-size 4 --device cuda
```

To initialize from Person 2, add `--person2-checkpoint PATH/TO/best.pt`. Keep that
checkpoint's saved tokenizer files in the same directory. Import validates the
tokenizer vocabulary, role-token variant, context settings and backbone identity,
then loads the choice-model weights strictly. Its SHA-256 is recorded. Initial
reward/bias heads are trained on this backbone; unrelated standalone head weights
are not silently converted.

`--freeze-encoder` trains heads with a fixed encoder and disables its dropout.
`--device cpu` supports small pilot runs. Full prepared datasets are currently
loaded into RAM; size the machine accordingly. Training has seeded ordering,
gradient clipping, early stopping, and validation-selected checkpoints. It does
not implement resumable optimizer state or RMT.

The run directory contains `best/joint.pt`, tokenizer/backbone configuration,
`history.json`, validation/test metrics and keyed predictions. Test is first
evaluated after the best validation checkpoint is selected. Selection combines
valid choice NLL, normalized reward Huber, bias BCE and intensity MAE divided by
four, with configured weights. Feedback sensitivity is not a selection reward.

## Evaluate and predict

```powershell
.venv/Scripts/python -m biasformer.integrate evaluate --data output/person5/data_joint --checkpoint output/person5/joint_run/best --out output/person5/joint_test.json --split test
.venv/Scripts/python -m biasformer.integrate predict --inputs PATH/TO/unlabeled_examples.jsonl --checkpoint output/person5/joint_run/best --out output/person5/inference.jsonl
```

Unlabeled examples have `sample_id`, `experiment`, `participant`, `trial_index`,
`kind` (`choice` or `assessment`) and `inputs`. The latter contains exactly
`instruction`, `state`, `options`, `hist`, `h_used`. Each completed history entry
is `[chosen_position, chosen_key, chosen_description, outcome_text]`. Targets can
be omitted. Use the same task adapters and allowed feature extractors as training;
arbitrary full participant transcripts are not legal pre-decision inputs.

Evaluation reports overall and per-experiment choice Accuracy/NLL/Brier, original
reward-unit MSE/MAE, and per-bias metrics. Brier is the multiclass sum over both
outputs. Choice intervals resample participants. Bias metrics remain separate per
construct and report insufficient/unassessable targets explicitly. Checkpoint
capabilities are listed independently of output dimensions.

Behavior summaries compare observed and predicted staying after positive rewards
and shifting after negative rewards, matching options by description. Zeros and
unavailable prior options are excluded. These are reward-sign operationalizations,
not a general definition of winning. Reversal adaptation is explicitly
unassessable until annotated reversal boundaries are supplied.

## Feedback checks and optional training

```powershell
.venv/Scripts/python -m biasformer.integrate feedback --data output/person5/data_joint --checkpoint output/person5/joint_run/best --out output/person5/feedback.json --split test
```

This uses canonical histories and the checkpoint's history limit, regenerates
Person 3's validated reward-masking pairs, and runs actual shared-model inference.
It records keyed predictions, context hashes, JS/probability/entropy changes,
participant-macro summaries and repeated-input controls. The default is Peterson.
Only the chosen reward is masked; unchosen feedback can remain, so this does not
establish removal of every feedback signal.

Feedback loss defaults to zero. To enable it, prepare `--feedback-mask` examples,
make a config with positive `feedback_weight`, choose `feedback_mode` (`margin`
or `consistency`) and document a task-specific `feedback_rationale`. Consistency
minimizes JS; margin promotes sensitivity. Neither is automatically appropriate
for every masking intervention. Directional targets and reward swaps are not
invented by this workflow. Compare a feedback-trained run against its controlled
baseline on both choice performance and feedback behavior.

`joint_adapter.SharedPredictor` also implements Person 3's predictor and encoder
contracts. Its factory reads `BIASFORMER_CHECKPOINT` and optional
`BIASFORMER_DEVICE`. When using Person 3's standalone runners, put repository root
on `PYTHONPATH`, use canonical prepared histories, and explicitly pass the same
`--max-history`. Empty current-problem states are rejected by the adapter.

## Baselines and ablations

```powershell
.venv/Scripts/python -m biasformer.integrate baselines --data output/person5/data_joint --out output/person5/baselines
.venv/Scripts/python -m biasformer.integrate compare --baseline output/person5/baselines/test_uniform.predictions.jsonl --candidate output/person5/joint_run/test_predictions.jsonl --out output/person5/vs_uniform.json
```

References include uniform choice, training-calibrated repeat-option/repeat-key,
and Person 3's Q-learning/RW where rewards exist. Q/RW is one chosen-action
immediate-reward update, not two independent baselines. It uses semantic option
indices and resets values at a change in the described option set or a trial gap.
Its learning-rate/softmax-temperature grid and reward normalization use training
data only. A training-mean scalar reward reference is reported separately.

Configuration presets cover choice-only, choice-plus-reward, full joint, and
plain-separator joint training. Use identical prepared examples, seed, training
budget and initialization policy. For plain separators, omit an incompatible
role-token checkpoint. The comparison command validates sample IDs, targets,
participant identities and input hashes, then reports candidate-minus-baseline
choice differences with participant-bootstrap intervals. It does not establish
causality or significance for every bias output.

## Validation and remaining experimental work

The final demonstration now has a real-data frozen-backbone checkpoint and
held-out evaluation, documented in [FINAL_PROJECT.md](FINAL_PROJECT.md). Use
[DEMO_GUIDE.md](DEMO_GUIDE.md) for one-click launch and the presentation walkthrough.
The historical notes below describe the initial integration checkpoint; the
missing local artifacts were subsequently reproduced for the final CPU cohort.

The validation record is in [person5_validation.md](person5_validation.md).
It distinguishes offline integration tests, real-source parser checks and actual
trained-model results. The reviewed repository does not supply Person 2's trained
ModernBERT checkpoint/tokenizer, the complete prepared split files or the local
bias label exports. Full real-data joint training and research evaluation must be
run with those artifacts or their reproducible replacements. Historical teammate
scores are not substituted for a completed shared-model run.

RMT remains optional. Measure token lengths and the value of longer history
before adding recurrent memory; no RMT result is claimed by this integration.
