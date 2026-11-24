# BiasFormer

BiasFormer studies human decisions using ModernBERT and structured behavioural
histories from Psych-101. The project brings together data preparation,
next-choice prediction, scalar immediate-reward prediction, supported cognitive-bias
assessments, feedback diagnostics and a local interactive demonstration.

This branch, **`person5-integration`**, contains the final reviewed integration.
The integration and recovered-model evaluation were saved in commit
[`08036ba`](https://github.com/Sanidhyasharma03/Biasformer/commit/08036baf37858815ea2a4e0990825367903aabfd).
Final CPU QA on 24 November 2026 recorded **517 tests passed, zero failures or
skips, and 32 documented warnings**. See the
[final QA report](reports/integration/FINAL_INTEGRATION_QA_REPORT.md).

## What is available

There are **three independent trained systems**. Their checkpoints, histories
and results must stay separate.

| System | Encoder and input | Trained capabilities |
|---|---|---|
| Original Model A | Fine-tuned standard ModernBERT; plain separators; up to five previous trials | Next choice only |
| Original Model B | Fine-tuned ModernBERT with six cognitive-role tokens; up to five previous trials | Next choice only |
| Default integrated B demo | Frozen pretrained role-aware ModernBERT; up to two previous trials | Choice, immediate reward, confirmation/overconfidence classification and ordinal intensity |

All three use a maximum input length of 1,024 tokens. Original A/B weights were
recovered from the teammate's completed training and imported independently
without retraining. Their untrained reward/bias/intensity outputs remain null
in guarded prediction exports. The default demo uses its own trained heads;
these were not transferred onto the original A/B encoders.

Individual anchoring/framing labels are unsupported and remain unavailable.
Bias intensity is an ordinal level from 0 to 4. Reward estimates represent
immediate experienced reward, not discounted returns or counterfactual action
values. See the [complete capability matrix](docs/FINAL_MODEL_CAPABILITIES.md).

## Run the local demonstration

**Required first:** a compatible CPU Python environment and the separately
supplied complete `output/final/demo/` bundle. A Git clone alone does not contain
the trained ModernBERT models or participant datasets.

From the repository root in PowerShell, with the existing `.venv`:

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.venv\Scripts\python.exe scripts/verify_demo.py
.\Launch_BiasFormer.bat
```

Verification should print `Trained BiasFormer bundle verified. Ready to launch.`
The launcher opens [the local demo](http://127.0.0.1:8765) after the matching
checkpoint is ready. It provides live choice/reward predictions, separate
confirmation and overconfidence assessments, eligible prior-feedback masking,
and the saved evaluation results. Stop it with Ctrl+C in its launcher terminal
or `Stop_BiasFormer.bat`.

Restore the supplied bundle when it is missing. **`Prepare_BiasFormer.bat` can
rebuild datasets and invoke training**; it is not the verification path for
reusing the completed models. Follow the
[final demonstration and reproduction guide](docs/FINAL_INTEGRATION_GUIDE.md)
for environment requirements, independent A/B inference, evaluation commands
and expected outputs. The [five-minute walkthrough](docs/DEMO_GUIDE.md)
provides the presentation sequence.

## Model artifacts and reproducibility

| Workflow | Separately supplied local assets |
|---|---|
| Original A/B choice inference | Complete converted `A/` and `B/` directories under `output/integration/recovered_ab_20261124/run_final/`, including `joint.pt`, tokenizer/config files, and canonical input rows |
| Re-import original models | Original A/B `best.pt` files and saved tokenizers, verified extraction layout, and the pinned backbone architecture config |
| Historical evaluation | Authenticated saved prediction arrays and results, `Files/rows_audited_v3.zip`, and source files pinned in the artifact manifest |
| Multi-task demo | Complete `output/final/demo/`, including `model/`, `demo.json`, `examples.json` and `results.json` |
| Broader demo feedback/behaviour diagnostics | Frozen `output/final/data/` and the declared cohort manifest, in addition to the demo model |

The small versioned manifests
[`recovered_artifacts.json`](configs/person5/recovered_artifacts.json) and
[`recovered_imports.json`](configs/person5/recovered_imports.json) identify exact
paths, SHA-256 fingerprints, tokenizer/pooling identities and trained-task flags.
The [recovered-model guide](docs/RECOVERED_CHOICE_MODELS.md) explains the imports.

`Files/`, `output/`, raw downloaded datasets, model caches and virtual environments
remain outside Git. Source, tests, small manifests and reports are committed;
they do not replace the required trained weights or private historical rows.

## Verified results and their scope

The original primary A/B comparison below was reproduced from authenticated
**saved prediction arrays**, not new full-population neural inference.

| Peterson test: 110,935 decisions / 1,374 participants | Accuracy | NLL | Multiclass Brier |
|---|---:|---:|---:|
| Original Model A | 72.55% | 0.531459 | 0.352722 |
| Original Model B | 72.41% | 0.530228 | 0.353766 |

Lower NLL and Brier are better. B has lower NLL here; A has higher accuracy and
lower Brier. Zero-shot transfer and separate within-experiment models have
different results, so there is no universal Model B superiority claim. All
12 historical arrays and keyed exports were checked, and six paired participant-cluster
comparisons were reproduced. Full tables and confidence intervals are
in the [final QA report](reports/integration/FINAL_INTEGRATION_QA_REPORT.md).

The **separate multi-task demo** has a test cohort of 167 rows / 95 participant
units: 96 choice rows, 77 reward targets, seven confirmation assessments and
64 overconfidence assessments. Its packaged results include choice accuracy
60.42%, reward MAE 12.19 points, and confirmation/overconfidence Macro-F1 of
0.4615/0.4128. These bias scores are weak and majority-dominated; a trained head
is not evidence of strong discrimination. See the
[demo results and cohort description](docs/FINAL_PROJECT.md).

Feedback masking is descriptive: the existing demo's declared 73-pair cohort
has base-2 micro JS 0.018117607 and participant-macro JS 0.018981498. Greater JS
does not automatically mean better or causal feedback learning. The feedback
training objective remains disabled in these systems.

## Software verification and environment

Final integration QA used **Python 3.13, PyTorch 2.15.0+cpu and Transformers
4.57.6**. The dependency entry point is
[`requirements-integration.txt`](requirements-integration.txt); the recorded
package snapshot is [`requirements-person5-lock.txt`](requirements-person5-lock.txt).
A fresh environment needs compatible CPU wheels. The dependency snapshot does
not include the trained artifacts.

For a separate software-only smoke check in a configured environment, choose
an unused output directory:

```powershell
.venv\Scripts\python.exe -m biasformer.integrate smoke --out output/integration/readme_smoke_new
```

This uses synthetic inputs and a tiny random encoder. It validates software
contracts and provides no trained-model performance evidence. The final full
suite also includes permitted tiny synthetic optimizer/backward regressions;
no full-size training was performed. Its 517-case result requires the complete
verified local assets. Missing dependencies or real-data artifacts must be
reported as skips or errors, rather than claimed as equivalent verification.
See the [reproduction guide](docs/FINAL_INTEGRATION_GUIDE.md) for the full-suite
command and fresh output-path requirements.

## Repository and team responsibilities

| Location | Responsibility |
|---|---|
| `run_pipeline.py` | Person 1: Psych-101 parsing, structured trials, histories and participant-held-out split utilities |
| `ModernBERT_Research_Final_Working_ModelB.ipynb` | Person 2: original A/B training code and recorded historical results; notebook outputs are not the actual model weights |
| `person3/` | Person 3: reward prediction, feedback adapters, behavioural metrics and baseline implementations |
| `biasformer/bias_*.py`, `docs/person4_bias_module.md` | Person 4: canonical bias definitions, masked heads/losses, ordinal targets and standalone assessment baselines |
| `biasformer/joint_model.py`, `joint_data.py`, `joint_training.py`, `cached_training.py` | Shared encoder/head, data, capability and training contracts |
| `biasformer/historical_data.py`, `recovered.py`, `integrate.py` | Person 5: recovered-model import, authenticated historical alignment, guarded prediction and evaluation |
| `biasformer/demo_server.py`, `scripts/verify_demo.py`, launchers | Existing multi-task demo and readiness verification |
| `configs/person5/`, `tests/`, `reports/integration/` | Integration configurations, contract/regression tests, provenance and milestone reports |

The source dataset is [`marcelbinz/Psych-101`](https://huggingface.co/datasets/marcelbinz/Psych-101).
The original preprocessing pipeline curates seven experiments; the recovered
model and demo evaluations each use their own explicitly documented populations.
Contributor scripts for dataset building and training remain available for
reference, but they are not prerequisites for demonstrating the existing models.

## Documentation and limitations

- [Final integration guide](docs/FINAL_INTEGRATION_GUIDE.md): required assets and reproducible inference/evaluation commands.
- [Final model capabilities](docs/FINAL_MODEL_CAPABILITIES.md): architecture, supported outputs, semantics and unavailable metrics.
- [Final QA report](reports/integration/FINAL_INTEGRATION_QA_REPORT.md): full results, paired intervals, verification and preservation evidence.
- [Recovered A/B integration report](reports/integration/RECOVERED_AB_INTEGRATION_REPORT.md): tensor identity and fixed 26-row inference diagnostics.
- [Shared integration workflow](docs/person5_integration.md), [reward/feedback guide](docs/person3_reward_feedback.md) and [bias methodology](docs/person4_bias_module.md): contributor interfaces and detailed contracts.
- [Implementation checklist](INTEGRATION_IMPLEMENTATION_CHECKLIST.md): milestone history. M6-A files preserve disabled planning/preflight, not a requirement for new training.

Historical populations have already been exposed; these results are not a fresh
confirmatory holdout. The fixed 26-row A/B inference checks do not establish
full-population numerical equivalence. Original upstream runtime/config
provenance is incomplete. Full original chronological Q/RW evaluation needs
complete histories, prediction-error sensitivity lacks sufficient source-forecast
joins, and reversal metrics lack verified annotations. No new research
training matrix, original A/B auxiliary-head training or training-seed variation
is claimed. Earlier milestone reports retain their original dates and scope.
