# Final model capabilities

Status: 24 November 2026. This handoff integrates existing trained artifacts;
it does not repeat their training. The three systems below are independent.
See [the QA report](../reports/integration/FINAL_INTEGRATION_QA_REPORT.md) for
results, verification counts and limitations, and [the reproduction guide](FINAL_INTEGRATION_GUIDE.md)
for commands and required local assets.

## Architecture and responsibilities

```mermaid
flowchart LR
  H[Original audited histories: up to five trials] --> A[Fine-tuned standard ModernBERT + trained choice head]
  H --> B[Fine-tuned six-role ModernBERT + trained choice head]
  D[Separate demo inputs: up to two trials] --> C[Frozen six-role ModernBERT]
  C --> CH[Trained choice and scalar reward heads]
  C --> BH[Trained confirmation / overconfidence and ordinal intensity heads]
```

All use the implemented ModernBERT-base architecture, with 22 layers, hidden
width 768 and 12 attention heads in the effective saved configuration. Their
learned representations and populations must not be conflated. No demo heads
are copied onto the original fine-tuned encoders.

| Component owner | Reused responsibility |
|---|---|
| Person 1 | Source parsing, trial structure, participant-held-out split utility |
| Person 2 | Original A/B trained next-choice models; input rendering, legal-action mapping and pooling |
| Person 3 | Scalar immediate-reward head/loss/normalizer, feedback adapters and base-2 JS metrics, chronological baseline interfaces |
| Person 4 | Canonical bias slots, permitted assessment features, masked binary/ordinal heads and task-specific label definitions |
| Person 5 | Shared wrapper, independent artifact import, masks/capability metadata, keyed exports, paired evaluation, demonstration and final QA |

## Three distinct systems

| Property | Original A | Original B | Default integrated B demo |
|---|---|---|---|
| Encoder | Fine-tuned | Fine-tuned | Frozen pretrained encoder |
| Input | Plain separators | Six cognitive roles | Six cognitive roles |
| Pooling | Final non-padding SEP | Current-decision marker | Current-decision marker |
| Maximum retained history | 5 | 5 | 2 |
| Maximum tokens | 1,024 | 1,024 | 1,024 |
| Trained next choice | Yes | Yes | Yes |
| Trained scalar immediate reward | No | No | Yes, on applicable choice inputs |
| Trained confirmation classification/intensity | No | No | Yes, on separate permitted assessments |
| Trained overconfidence classification/intensity | No | No | Yes, on separate permitted assessments |
| Individual anchoring/framing supervision | Unsupported | Unsupported | Unsupported |
| Feedback training objective | Disabled | Disabled | Disabled |
| Interactive public demo default | No | No | Yes, unchanged |

The original imports contain auxiliary architectural slots required by the
shared format, but their objective weights are zero and trained flags are
choice-only. Guarded historical inference and the existing `integrate predict`
route return null auxiliary predictions. Low-level architectural forward slots
are not evidence of trained reward or bias capability.

Original next-choice labels are positions in each row's two sorted displayed
legal keys, not global key-letter classes. Missing targets are masked. History
contains completed past trials only; current choice/reward labels are separate.
Participant identity is keyed by experiment and participant string.

## Artifact identity

| Artifact | SHA-256 |
|---|---|
| Original A `best.pt` | `73d0728e338d1935fd6b6233ee2036a6cdde3bb8d5dfc3be636e4a4978132ce8` |
| Original B `best.pt` | `dc8dcc26a06e2519959fa1c03df7f9350233c797db4f5bed3c15f97b4d25177f` |
| Converted A `joint.pt` | `2846220a80e2fab7e9623985c6557cfa987f3483b6f0dff3cd52fccda4aeb404` |
| Converted B `joint.pt` | `585a5e81a597623be7df205ac8ffad45168030faeb51ca291e9b59e6efaa7aa0` |
| Existing B demo `joint.pt` | `2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce` |

The versioned `configs/person5/recovered_artifacts.json` and
`recovered_imports.json` record exact local paths and source/converted identity.
A's older `best (1).pt` is a different trained run and is not primary A.
Within-Ruggeri/Wulff checkpoints/results are separate within-experiment systems,
not substitutes for the primary models' zero-shot transfer predictions.

## Reward and cognitive-bias meanings

The demo reward output is a pre-decision scalar estimate of immediate experienced
reward. Normalization is fitted on eligible training targets and saved for
validation/test reconstruction. Prediction error is observed minus predicted
reward in original units. It is not a discounted return or counterfactual
per-action value. Original A/B reward forecasts are unavailable because those
imports have no trained reward head.

Bias outputs are independent supported binary assessment slots and ordinal
levels 0–4, not an unrestricted four-class diagnosis. Confirmation uses the
existing learning-asymmetry definition and permitted separate observations;
overconfidence uses the official-key-validated self-estimate/score-gap target
with answer-only permitted inputs. They remain retrospective participant
assessments, not labels broadcast over choice trials.

Confirmation validation has only eight positive cases; the exposed demo test
has seven confirmation and 64 overconfidence assessments. A trained flag proves
that a task received training, not useful discrimination. The recorded demo
classification results are weak/majority-dominated and must be reported honestly.
Anchoring/framing have no validated individual labels here; absent labels remain
missing, never negative examples.

Person 4's separately versioned structured-answer MLP checkpoints support
overconfidence classification/intensity. The active four-slot MLP has only
overconfidence trained. Its 100-dimensional input/64-wide feature encoder is
not interchangeable with 768-dimensional ModernBERT representations. Person 3's
documented external tabular regressor is a separate baseline whose joblib was
not supplied; its recorded metrics are not shared-Transformer results.

## Feedback, behaviour and unavailable claims

| Evidence | Verified scope |
|---|---|
| Existing demo masking result | 73 selected eligible pairs / 22 participants; base-2 micro JS 0.018117607, participant-macro JS 0.018981498 |
| Broader legacy history cohort | 1,607 eligible-pair cardinality, separate mode; no pooled neural score claimed |
| Recovered A/B masking | Three identical historical targets per model, history five; descriptive numeric-span masks using existing Person 3 metrics |
| Chronological baseline contracts | Complete-history replay, train-only fitting, exact scored IDs, pre-update predictions and participant/task resets verified by regression tests |
| Original A/B full chronological Q/RW | Blocked by incomplete unsampled training histories/current outcomes in the supplied cache |
| Demo prediction-error sensitivity | `n=0`, insufficient source-forecast joins; no fabricated correlation |
| Reversal adaptation | No verified reversal annotations; unavailable |
| Reward/bias clustered intervals and training-seed variation | Not provided by the historical result artifacts; do not infer from choice intervals |

Q-learning and the implemented action-specific Rescorla–Wagner update are one
shared chosen-action update, not two independent wins. Greater masking JS is not
automatically better and does not establish causal/human-like feedback learning.
No eight-profile research training matrix or universal Model B superiority is
claimed. These limits do not require repeating the team's training to complete
the integration handoff.
