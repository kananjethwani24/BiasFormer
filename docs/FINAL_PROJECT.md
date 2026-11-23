# BiasFormer final project and demonstration

The project provides a trained real-data CPU checkpoint, a local interactive demonstration, reproducible preparation and training scripts, and held-out evaluation. The demonstration uses one shared pretrained ModernBERT-base encoder with choice, reward, bias-classification and ordinal-intensity heads.

## Launch

Double-click **Launch_BiasFormer.bat**. The application opens only after its model-readiness check passes. See [the presentation guide](DEMO_GUIDE.md) for the five-minute walkthrough.

## Training and cohort

The encoder was frozen during head training. Balanced task sampling used a fixed seed of 42. Validation selected epoch **68** from 83 completed epochs. Test labels were used for final evaluation after selection. The feedback-masking intervention is evaluated; the auxiliary feedback training loss is disabled in this CPU profile.

| Split | Examples | Participants | Confirmation labels | Overconfidence labels |
|---|---:|---:|---:|---:|
| train | 667 | 379 | 27 | 256 |
| val | 168 | 96 | 8 | 64 |
| test | 167 | 95 | 7 | 64 |

The Person 1 split algorithm was applied to the full relevant source experiment populations before fixed-seed sampling. No participant appears in multiple splits. The context contains up to two earlier trials; inputs exceeding 1,024 tokens are explicitly excluded and counted. The current run excluded zero examples for length.

## Held-out results

| Output | Metric | Measured value |
|---|---|---:|
| Choice (96 trials) | Accuracy | 60.42% |
| Choice | NLL | 0.6630 |
| Choice | Multiclass Brier | 0.4686 |
| Reward (77 trials) | MSE | 313.1801 |
| Reward | MAE, points | 12.1905 |
| Confirmation (7 participants) | Macro F1 | 0.4615 |
| Confirmation | AUROC | 0.0000 |
| Confirmation intensity | MAE, levels | 1.1429 |
| Overconfidence (64 participants) | Macro F1 | 0.4128 |
| Overconfidence | AUROC | 0.4398 |
| Overconfidence intensity | MAE, levels | 1.2344 |

Choice accuracy participant-bootstrap 95% interval: **47.92% to 71.88%**.

The bias heads have weak discrimination in this cohort. At the fixed threshold both defaulted to the positive class; their accuracy reflects class prevalence. These experimental outputs demonstrate the implemented pipeline, not validated bias-detection performance.

## Baseline comparison

| Reference | Accuracy | NLL | Brier |
|---|---:|---:|---:|
| Uniform | 44.79% | 0.6931 | 0.5000 |
| Repeat previous option | 66.67% | 0.5952 | 0.4055 |
| Repeat previous key | 69.79% | 0.6104 | 0.4191 |
| Q-learning / RW | 44.79% | 0.6931 | 0.5000 |
| BiasFormer | 60.42% | 0.6630 | 0.4686 |

Paired accuracy difference versus uniform: +15.62 percentage points. Participant-bootstrap 95% interval: [+0.00, +31.25] percentage points.

Q-learning and RW are one immediate-reward update here, not independent baselines. Their values reset at option-set changes and sampled-trial gaps. Different reference memory assumptions limit interpretation of this comparison. No general superiority claim is made.

## Feedback evaluation

73 eligible held-out decisions from 22 participants were compared with their most recent chosen reward masked. Mean base-2 JS divergence was 0.018118; mean absolute change in the observed-choice probability was 0.122540.

Prediction-error sensitivity analysis status: `insufficient_samples`, with 0 matched adjacent transitions. This is a descriptive analysis and does not establish causality.

The packaged examples passed live-versus-cached prediction checks and repeated-input controls. The interface labels cached inference separately from live inference. Unchosen feedback can remain after the chosen-reward mask.

## Validity and scope

The deployed classification capabilities cover assessable confirmation and overconfidence tasks. Anchoring and framing have no validated individual supervision and remain unavailable. Bias targets are operational measurements, not clinical diagnoses. Confirmation has a very small test group, and all reported results apply to this defined CPU cohort rather than the full Psych-101 corpus. Reversal adaptation requires annotated reversal boundaries; RMT remains an optional extension.

## Artifacts

- `output/final/demo/model/`: saved trained model, tokenizer and configuration.
- `output/final/demo/`: examples, results and integrity manifest used by the interface.
- `reports/final/results.json`: measured results and provenance.
- `output/final/BiasFormer_Demo.zip`: portable source and trained-model archive.
- `Prepare_BiasFormer.bat`: install or reproduce the complete demonstration.
- `Launch_BiasFormer.bat`: one-click local demonstration.

Checkpoint SHA-256: `2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce`.

## Software validation

338 passed, 32 warnings in 76.74s (0:01:16).
