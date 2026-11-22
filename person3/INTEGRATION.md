# Integration contract for Persons 2, 3 and 5

## 1. Data and timing

Canonical history key: `(experiment, participant)`. Trial indices must be unique,
ordered and preserved. Do not use participant IDs alone across experiments.
`context_at(history, t)` includes completed trials strictly before t and the state
and available actions of t. It excludes the current action, current reward and
all future trials. Duplicate Person 1 `previous_action`/`previous_outcome` fields
are omitted because their content already exists in completed history records.

Person 2 must encode this context using a documented tokenizer, pooling location
and context window, preserving the prediction state's tokens. A bidirectional
encoder is acceptable within an already truncated legal context; encoding the
entire participant transcript and then selecting an earlier representation is not.
Validate the preprocessing against raw transcripts, including feedback embedded
in states, session boundaries, changing tasks and available-action meanings.
The Person 3 Peterson adapter replaces cumulative keys with options explicitly
visible in the current problem. Other tasks still require task-specific checks;
do not interpret every Person 1 `options` list as an audited legal action space.

## 2. Reward prediction from cached representations

Create one NPZ per split with `numpy.savez`, using only non-object arrays:

```python
np.savez("train.npz",
    features=features,                 # float32 [N, hidden_size], detached
    rewards=rewards,                   # float32 [N], immediate observed rewards
    valid=valid,                       # bool [N], missing rewards False
    experiment=experiments,            # unicode [N]
    participant=participants,          # unicode [N]
    trial_ids=trial_ids,               # integer [N], target trial
    last_observed_trial_ids=cutoffs,   # integer [N], strictly < target trial
    split=np.array("train"),          # scalar unicode: train / val / test
    encoder_id=np.array("checkpoint-and-tokenizer-fingerprint"),
    feature_timing=np.array("pre_decision"),
    actions=action_indices)            # optional int64 [N] for action-value head
```

The scalar head estimates the immediate reward under the observed behavior
distribution. A multi-action head predicts an immediate reward per action and is
trained only on the experienced action. Unchosen outputs are not supervised
counterfactual ground truth; this is not a discounted-return RL value estimate.
For multi-action heads, action indices must have **shared semantic meanings**
across cached rows; random participant-specific key letters are insufficient.

```powershell
python train_value.py --train train.npz --val val.npz --test test.npz --out results/value_real
```

Use `--num-actions K` for a chosen-action head. Hyperparameters are selected using
validation only; test is evaluated after training. `ValueTrainer.load()` restores
the head, normalizer and split provenance. Real data metadata is an external audit
contract, not proof that feature tensors are free of hidden future information.

## 3. Feedback inference

Implement a factory in your own module that returns an object with:

```python
from src.feedback.inference import ChoiceBatch

class SharedPredictor:
    def predict(self, contexts, pair_ids, action_labels):
        # Put the real shared model in eval mode and disable dropout.
        # Encode each Context using the identical original/modified pipeline.
        # Return only probabilities for these explicitly ordered action_labels.
        return ChoiceBatch(pair_ids, action_labels, probabilities, logits=False)

def load_predictor():
    # Load the actual audited checkpoint here.
    return SharedPredictor()
```

`probabilities` must have shape `[batch, len(action_labels)]`, be finite,
nonnegative, and sum to one per row. `logits=True` permits finite logits instead.
Rows and action labels must preserve the requested order. The runner groups pairs
by action labels and validates alignment. Model inputs receive contexts, not pair
objects containing labels. User factories are trusted executable code.

```powershell
python evaluate_feedback.py --histories output/participant_histories.jsonl --pairs results/peterson_full/masking_pairs.jsonl --manifest results/split_manifest.json --experiment peterson2021using/exp1.csv --predictor person2_adapter:load_predictor --model-id CHECKPOINT_HASH --split test --out results/feedback_real.json
```

The complete delivered Peterson run contains 92,189 test pairs. Do not call
synthetic predictors real models. The runner automatically repeats each original
input as a no-intervention control. It rejects probability drift above 1e-6.
Outputs are `feedback_real.json` plus `feedback_real.records.jsonl`; the latter
contains per-pair results. Input pairs must retain source participant order.

## 4. Joint training

Person 2 can call `configured_objective(config, **batch)` from `src.integration`.
It returns a differentiable total and its choice/reward/feedback components:

`L = L_choice + reward_weight * L_reward + feedback_weight * L_feedback`.

Required choice tensors: logits `[B,A]`, int64 choices `[B]`, boolean choice mask.
Reward inputs: selected/scalar reward predictions `[B]`, rewards `[B]`, boolean
reward mask. For feedback training, supply aligned modified logits `[B,A]` and a
boolean pair mask. Values passed to the joint objective should use the same
training-fitted normalization; validation/test never refit it. Cached feature
training freezes the encoder; joint training can propagate both original and
modified paths into the shared encoder.

Feedback modes:
- `consistency`: minimize JS for interventions expected not to matter.
- `margin`: `max(0, margin-JS)` for interventions with a justified sensitivity hypothesis.
- `directional`: fit a supplied per-action probability-shift target, with justification.

Supply rationale and optional margin/target_delta through `feedback_options` for
the latter two modes. Reward masking does not automatically justify any one of
these training targets. Keep primary supervised choice prediction in the loss.

## 5. Swaps and scientific validity

Swap donors are selected deterministically from earlier same-participant trials,
or from the training pool for other participants in the same experiment. Matched
selection also requires an explicit match key. Future same-participant donors,
held-out donors from other participants and cross-experiment donors are rejected.
Every swap records donor identity, value, strategy and rationale.

Numerical admissibility is not scientific validity. Verify task state, payoff
support, action meaning and any dependent feedback before research use. Peterson
also displays unchosen outcomes; masking only chosen reward retains this signal.
No real reward swaps were approved or run in this delivery. The explicit
counterfactual API accepts supplied rewards, but those rewards still require a
defensible task-specific interpretation.

## 6. Person 5 outputs

Per-pair records include source/prediction IDs, original/replacement reward,
provenance, context hashes and sensitivity metrics. Summary JSON includes both
pair-weighted and participant-macro means. JS uses base 2 by default (range 0–1);
entropy uses the same base. Chosen probability and entropy changes are modified
minus original. L1 ranges 0–2. Argmax ties follow PyTorch's first-index convention.
Higher sensitivity is not automatically better.

`prediction_error_sensitivity` joins source-trial prediction errors to next-trial
changes by experiment, participant and trial IDs. It returns valid sample count,
Pearson/Spearman associations and explicit insufficient/constant-input statuses.
Participant-clustered uncertainty, significance testing and causal identification
are not implemented or claimed.

## 7. Export features directly from Person 2's encoder

The factory passed to `--encoder` returns an object with a stable `encoder_id`
and `encode(contexts, sample_ids)`. It returns
`export_representations.RepresentationBatch(sample_ids, features)` with finite
features `[batch, hidden_size]`. Only pre-decision contexts and opaque sample IDs
are passed to the encoder; targets are stored separately by the exporter.

```powershell
python export_representations.py --histories output/participant_histories.jsonl --manifest results/split_manifest.json --experiment peterson2021using/exp1.csv --encoder person2_adapter:load_encoder --out results/features_real
python train_value.py --train results/features_real/train --val results/features_real/val --test results/features_real/test --out results/value_real
```

The exporter writes bounded-size NPZ shards and refuses to overwrite existing
shards. Use a new output directory for a new checkpoint. The trainer accepts
either a single NPZ or a shard directory. Training currently loads the selected
feature arrays into memory; ensure sufficient RAM for the encoder's hidden size.
The exporter does not invent a shared semantic action mapping, so its default is
the scalar immediate-reward head.

## 8. Compare feedback training against a baseline model

Run `evaluate_feedback.py` separately with the real baseline checkpoint and the
real feedback-trained checkpoint, using the same test pairs, split manifest,
context window and action semantics. Both runs must pass no-intervention checks.

```powershell
python compare_feedback.py --baseline results/baseline_feedback.json --feedback results/trained_feedback.json --out results/feedback_ablation.json
python analyze_prediction_errors.py --errors results/value_real/prediction_errors.jsonl --feedback results/trained_feedback.json --out results/prediction_error_association.json
```

The comparison refuses mismatched pair IDs, context hashes, target identities,
log bases or splits. It reports changes in original-choice NLL/accuracy as well
as sensitivity, so higher JS alone is not mistaken for better prediction. Train
both models under controlled, documented conditions; the comparison cannot prove
that external training procedures differed only in the feedback objective.

The prediction-error command selects the same split and joins by source-trial ID.
It keeps the correlation validity status (for example `constant_input`) separate
from the synthetic/real provenance label. Baseline and value-training workflows
both export compatible `prediction_errors.jsonl` files.
