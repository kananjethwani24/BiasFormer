# Person 5 validation record

This records the initial integration verification. The final delivery adds a
trained real-data demonstration, complete dependencies, 338 passing tests with
no skips, and live inference checks. Its current results and scope are recorded
in [FINAL_PROJECT.md](FINAL_PROJECT.md).

Validated on 23 November 2026 in Windows with Python 3.13.0, PyTorch 2.15.0+cpu
and Transformers 4.57.6. Exact installed versions are recorded in
`requirements-person5-lock.txt`. No CUDA device was available.

## Repository tests

`python -m pytest -q -rs` completed with **332 passed, 2 skipped**.
The 10 Person 5 tests cover the cross-module workflow, including an offline
ModernBERT run and end-to-end preparation/training/evaluation/prediction commands.

The skips are the optional XGBoost-specific study test (dependency not installed)
and the official Jansen answer-key reproduction test (external OSF files not
downloaded). Existing insufficient-label, pandas deprecation and test-fixture
shuffle warnings remain; no failures were ignored or marked expected.

Dependency checks (`pip check`), Python compilation and Git whitespace checks
with CRLF recognized also passed. The original CSV result files retain their
upstream line endings. Student module tests remain present and unchanged.

## Offline shared-model run

`python -m biasformer.integrate smoke --out output/person5/smoke` exercised a
randomly initialized tiny ModernBERT, not pretrained research weights. It used
10 synthetic examples in each of train, validation and test: eight trial examples
and two participant overconfidence assessments.

The run exercised gradients from choice, reward, bias classification, ordinal
intensity and a synthetic feedback objective. It selected and reloaded a
checkpoint and reproduced every exported prediction exactly after a second disk
load. Six feedback pairs passed Person 3's inference evaluator. The repeated-input
control's maximum probability change was zero, below the tolerance of 1e-6.
Anchoring, framing and confirmation outputs were not claimed as trained in this
fixture. Its arbitrary predictive scores are not research evidence.

The command-level test additionally writes Parquet inputs, prepares them, creates
a local tiny pretrained-format backbone, trains through the production loader,
evaluates held-out examples, runs feedback evaluation, predicts unlabeled inputs,
fits classical baselines and creates a paired comparison. It verifies that
tampered prepared files are rejected.

## Real source parsing and timing

`python scripts/audit_person5_sources.py` queried one participant per supported
experiment from the official Hugging Face Psych-101 dataset-server endpoint.
This was a narrow source audit; participants were not used to construct an
artificial train/test split or claim trained-model performance.

| Experiment | Participants checked | Parsed trials | Eligible reward-masking examples |
|---|---:|---:|---:|
| Peterson 2021 | 1 | 100 | 79 |
| Ruggeri 2022 | 1 | 10 | 0 |
| Wulff description 2018 | 1 | 3 | 0 |

All three passed the inherited Person 2 checks: current input is invariant to
current outcome/answer changes, later history responds, history length respects
the configured limit, and labels match the raw decisions. Integration validation
also checked current visible option sets and example schemas. Source response
SHA-256 hashes and raw responses are stored under ignored `output/person5/`.
These checks do not establish correctness for every participant or other tasks.

## Experimental boundaries

No full real-data shared ModernBERT run was performed. The reviewed branches
include code, historical metrics and Person 4's small MLP checkpoints; they do not
include the team's full prepared splits, local bias exports or Person 2's trained
ModernBERT checkpoint and tokenizer. The integration can reproduce data exports,
start from pretrained ModernBERT-base, or strictly import the team's checkpoint
when supplied. Full-scale training should use suitable GPU compute.

Confirmation retains Person 4's measurement/input restrictions; its predictive
validity has not been established by the synthetic tests. Anchoring and framing
have no released valid individual supervision. Reversal adaptation requires
annotated boundaries. RMT, causal feedback claims and claims that joint training
outperforms baselines are not established by this validation record.
