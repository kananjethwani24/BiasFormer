# Feedback framework delivery status

Implemented: immutable contrastive pairs, strict temporal alignment, masking,
logged donor selection, explicit counterfactual interface, batched differentiable
JS, probability/entropy/argmax metrics, masked feedback objectives, generic value
changes, keyed prediction-error association, descriptive human transitions,
configuration, model-independent inference, and synthetic validation.

The original Person 3 source tree was not supplied. These are new additions to the
fixed Person 1 repository, not verified continuation of the earlier claimed 111-test
implementation. Person 1's original source and tests were preserved.

## Real evidence in this delivery

- Input ZIP: `BiasFormer_person1_fixed.zip`.
- Complete history audit: 37,226 participant–experiment sessions, 4,482,244 trials.
- Split membership exported from the actual Parquet files, with overlap checks.
- Peterson: 13,735 sessions; 921,260 explicitly received numeric rewards.
- Wulff sampling: 944,233 numeric observations, tagged as observations rather than payment.
- Peterson: 910,303 valid next-trial masking pairs saved with no cap.
  Membership: 727,117 train / 90,997 validation / 92,189 test.
- Full Peterson descriptive transitions and training-mean reward baseline generated.

These real Peterson results do **not** reproduce the missing Bahrami experiment.
No claim of 125,083 validated Bahrami pairs is made. No real swap experiment was
run or scientifically approved. No neural feedback inference was run.

## Software-only evidence

`results/synthetic_validation/` contains linear synthetic representation training,
checkpoint validation and fixed synthetic probability comparisons. The head
learning a deliberately linear synthetic target verifies software mechanics;
its low error is not evidence of human reward prediction performance.

## Remaining external dependencies

1. Bahrami raw/structured data and the original accepted participant manifest to
   reproduce the earlier experiment and validate its adapter grammar.
2. Person 2's shared encoder/checkpoint, tokenizer, context/pooling specification,
   and valid semantic action mapping.
3. Pre-decision representations for value training, or a shared training loop that
   calls the joint objective.
4. A probability predictor satisfying `ChoicePredictor` for actual paired inference.
5. Task-specific justification before reward swaps or feedback-sensitive training
   targets are used as research interventions.

The delivered code supports these workflows; the absent data/model artifacts
prevent completing the real neural experiments. Person 3 should not build the
missing Transformer or invent outputs to fill that gap.

Completion update (14 October 2026): 74 tests pass. Automatic no-intervention
controls, sharded feature export, streaming inference, model comparison and
prediction-error export/association workflows are implemented. The original
supplied data is included unchanged in `output/`, with checksums in the completion
audit. No Git operations were performed.
