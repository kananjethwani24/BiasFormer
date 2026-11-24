# BiasFormer

BiasFormer integrates Psych-101 data preparation, a role-aware ModernBERT
choice model, reward/feedback learning, and masked cognitive-bias and intensity
heads. Person 5's shared-model workflow is documented in
[the integration guide](docs/person5_integration.md).

M0–M5 CPU integration contracts are verified. Person 2's recovered trained A/B
**choice-only** models are now imported independently and their historical
saved-prediction comparison is verified without retraining. The default
multi-task B demonstration remains a separate frozen-encoder system.
ModernBERT checkpoints, participant data and local verification outputs are
**not included in Git**. See the [recovered-model guide](docs/RECOVERED_CHOICE_MODELS.md)
and [integration report](reports/integration/RECOVERED_AB_INTEGRATION_REPORT.md).
Historical [M0–M5 reports](reports/integration/M5_FEEDBACK_REPORT.md) retain their
original evidence/availability dates. Original full split/source archives and
upstream runtime/config provenance remain incomplete; no new training matrix is claimed.

## Demonstrate the completed project

Double-click **Launch_BiasFormer.bat** to open the trained local demonstration.
It includes real held-out participant examples, live choice/reward predictions,
confirmation and overconfidence assessments, controlled feedback masking, and
the saved checkpoint's measured evaluation. The demonstration checkpoint uses a
frozen pretrained ModernBERT-base encoder with trained prediction heads on a
declared real-data CPU cohort.

For the final integration handoff, restore the separately supplied trained
artifacts and follow [the final reproduction guide](docs/FINAL_INTEGRATION_GUIDE.md).
Verify the existing bundle with `scripts/verify_demo.py`; an already prepared
demonstration runs locally without internet. **Prepare_BiasFormer.bat** can
rebuild data and invoke training when a bundle is absent, so it is not a read-only
verification step and is not required to reuse the recovered models.

See [the five-minute demo guide](docs/DEMO_GUIDE.md) and
[the final measured project report](docs/FINAL_PROJECT.md).

## Integration software checks

```powershell
python -m pip install -r requirements-integration.txt
python -m biasformer.integrate smoke --out output/person5/smoke
python -m pytest -q
```

The offline smoke run uses synthetic examples and a tiny randomly initialized
ModernBERT. It verifies the software path; it is not a trained research model.
The complete workflow provides `prepare`, `train`, `evaluate`, `predict`,
`feedback`, `baselines`, and paired `compare` commands. Existing results below
describe their original standalone components, not new joint-model results.

This project focuses on a curated subset of seven experiments from the
Psych-101 corpus, with the data pipeline implemented in `run_pipeline.py` and
the bias-labeling module implemented in `biasformer/`.

---

## Repository structure

```text
Biasformer/
├── README.md
├── run_pipeline.py            ← Person 1: raw data → structured trials
├── biasformer/
│   ├── __init__.py
│   ├── bias_labels.py         ← operationalizations → binary labels + provenance
│   ├── bias_intensity.py      ← continuous measurements → ordinal intensity (0–4)
│   ├── bias_heads.py          ← PyTorch prediction heads (requires torch)
│   ├── bias_losses.py         ← masked losses (requires torch)
│   ├── bias_metrics.py        ← sklearn/scipy evaluation metrics (no torch required)
│   ├── bias_registry.py       ← bias library: status, measurement, 0–4 meaning, forbidden inputs, feasibility matrix
│   ├── psych101_overconfidence.py ← REAL overconfidence labels (Jansen et al. 2021)
│   ├── psych101_confirmation.py # real complete-feedback labels
│   ├── psych101_anchoring.py # exploratory population analysis
│   └── training.py            ← seeding, masked targets, train/val loop, checkpoints (torch)
├── scripts/
│   ├── build_bias_labels.py   ← generic per-trial labeling pipeline
│   ├── run_bias_demo.py       ← end-to-end demo on synthetic data
│   ├── evaluate_bias.py       ← standalone evaluation and reporting
│   ├── download_real_data.py  ← Psych-101 + OSF files, SHA-256 verified
│   ├── audit_psych101.py      ← keyword screen of all Psych-101 experiments
│   ├── build_real_bias_dataset.py ← overconfidence labels, provenance, splits, leakage check
│   ├── build_four_bias_dataset.py # unified four-target dataset
│   └── train_real_bias.py     ← bias-specific real-data baselines (with sample-size/leakage gates)
├── data/
│   ├── sample/
│   │   └── synthetic_trials.csv   ← clearly-labeled synthetic demo data
│   ├── psych101/              ← downloaded Psych-101 (gitignored)
│   └── external/              ← downloaded OSF files (gitignored)
├── tests/                     ← four-bias tests (see current test report)
├── docs/
│   └── person4_bias_module.md ← full methodology and integration guide
├── reports/person4/           ← Person 4 audit, methodology, results, test log
└── output/                    ← pipeline outputs (gitignored)
```

---

## Project goal

- Load the raw Psych-101 dataset
- Parse experiment transcripts into structured trial-level data
- Clean malformed rows and short sessions
- Build ordered participant histories
- Create per-experiment participant-held-out train/val/test splits
- Apply scientifically defensible cognitive-bias labels to trials
- Produce ordinal intensity targets and masked loss targets for model training

---

## Dataset source

The pipeline loads the official `marcelbinz/Psych-101` dataset from Hugging Face:

```python
load_dataset("marcelbinz/Psych-101")["train"]
```

A local file can also be provided via `DATA_PATH` in `run_pipeline.py`.

---

## Setup

### Python version

Python 3.10 or later is required.

### Dependencies

```bash
python -m pip install -r requirements.txt   # pandas, numpy, scipy, scikit-learn, pyarrow, torch, pytest
```

**Parquet dependency:** `pyarrow` is required for reading and writing `.parquet`
files.  It is used by both `run_pipeline.py` (Person 1) and
`scripts/build_bias_labels.py` / `scripts/run_bias_demo.py`.  If `pyarrow` is
not installed, any operation that reads or writes `.parquet` will raise a
`ModuleNotFoundError`.  `fastparquet` is a supported alternative but is not
installed in the current environment; `pyarrow` is the tested backend.

Install `pyarrow` with:

```bash
pip install pyarrow          # currently tested: pyarrow==22.0.0
```

**PyTorch** is required for `bias_heads.py`, `bias_losses.py`, `training.py`
and the real-data training script (CPU wheels are sufficient).  The
labeling, intensity and metric modules run without it; without torch the
torch-dependent tests are skipped and the demo skips its forward pass.

### Verified environment

| Package      | Tested version |
|--------------|----------------|
| Python       | 3.14.2         |
| pandas       | 2.3.3          |
| numpy        | 2.4.0          |
| scipy        | 1.17.1         |
| scikit-learn | 1.8.0          |
| pyarrow      | 22.0.0         |
| pytest       | 9.1.1          |
| torch        | 2.14.1+cpu     |

---

## Running the data pipeline (Person 1)

```bash
python run_pipeline.py
```

This writes:
- `output/experiment_summary.csv`
- `output/trials_structured.parquet`
- `output/participant_histories.jsonl`
- `output/train.csv`, `output/val.csv`, `output/test.csv`
- `output/train.parquet`, `output/val.parquet`, `output/test.parquet`

**Completed run results:**
- Train: 2,386,547 trials, 14,986 participants
- Validation: 305,641 trials, 3,353 participants
- Test: 299,266 trials, 3,312 participants

---


## Person 4: exactly four biases

Canonical order: **anchoring | framing | confirmation | overconfidence**.
See [the complete guide](docs/person4_bias_module.md) for evidence, intensity,
assessability, leakage rules and integration.

| Bias | Real evidence | Participant labels |
|---|---|---:|
| Anchoring | Exploratory population association; placebo comparison inconclusive (difference 0.0145, CI [-0.0127, 0.0426], p=0.156); unreliable individual slopes | 0 |
| Framing | Unsupported: no equivalent gain/loss conditions identified; synthetic demo separate | 0 |
| Confirmation | Complete-feedback learning-rate asymmetry with separate kappa perseveration; no predictive training run | 462 of 562 |
| Overconfidence | Official-key-validated score gap; grammar-answer baseline trained | 3,192 |

The active dataset has 3,882 participant rows and exactly eight label/intensity
columns. Unassessable labels remain NaN. Both heads produce four predictions;
intensity levels remain 0-4. Checkpoints record the canonical four names and
which tasks were actually trained. Existing valid historical overconfidence
artifacts are retained; a one-output historical checkpoint is not an active
four-output model.

```bash
python scripts/build_real_bias_dataset.py
python scripts/build_three_bias_dataset.py --workers 8
python scripts/build_four_bias_dataset.py
python scripts/train_real_bias.py --seeds 42
python scripts/build_bias_labels.py --synthetic
python scripts/run_bias_demo.py
python -m pytest tests/ -v -rs -p no:cacheprovider --basetemp output/pytest_four_bias_final
```

Source evidence is reused when available; never feed the target/evidence table
to the encoder. Confirmation feedback trials and fitted parameters are excluded
from its predictive features. Overconfidence inputs exclude self-reports and
scores. Participant splits are preserved from Person 1's split utility.

The seed-42 four-output overconfidence baseline has test AUROC 0.721 and intensity
QWK 0.436 (n=320). Its MLP encoder is a placeholder. Other output slots are
untrained. See `reports/person4/four_bias_real_data_evaluation.json` and
`reports/person4/artifacts/bias_head_four_bias_seed42.pt`.

Person 4's recorded test results are in `reports/person4/four_bias_test_results.txt`.
Historical test records are scope-filtered and explicitly marked; their full
original versions remain in Git history. Raw data and other team contributions
are unchanged. Person 5's shared integration is in `biasformer/joint_model.py`
and `biasformer/integrate.py`; the historical metrics above are not joint results.

## Integration with Person 2 (ModernBERT encoder)

**Standalone head interface** (connected by Person 5's shared model):

```python
from biasformer.bias_heads import BiasHead

# Assumes Person 2 provides:
#   encoder.config.hidden_size  (e.g. 768 for ModernBERT-base)
#   encoder(input_ids, attention_mask) → pooled (batch, hidden_size) tensor

bias_head = BiasHead(hidden_dim=encoder.config.hidden_size)
hidden = encoder(input_ids, attention_mask)  # (batch, hidden_dim) pooled
outputs = bias_head(hidden)
losses  = bias_head.compute_loss(outputs, targets)
```

The `BiasHead` is designed to share the encoder backbone with Person 3's
feedback-learning head.  Both heads receive the same pooled representation and
add their own linear projections; no code changes are required to co-train.

**Implemented:** `biasformer/training.py` (seeded training/validation loop,
early stopping, checkpoints) for any encoder returning `(batch, hidden_dim)`.
**Integrated:** joint training with ModernBERT, reward, bias and intensity
heads through `python -m biasformer.integrate train`. Feedback objectives remain
disabled by default and require an explicit intervention rationale.

---

## Integration with Person 3 (RL / feedback head)

Two options exist:

1. **Shared representation:** Both heads use the same ModernBERT pooled output.
   No code change needed; losses are summed with configurable weights.

2. **Bias-conditioned RL:** Bias probability estimates from `BiasHead` can be
   fed into Person 3's head as soft constraints.

**What is NOT yet implemented:** the bias-conditioned RL path.  Option 1 (shared
representation) follows directly from `BiasHead` and requires no additional
code once Person 3's head is available.

---


## License

This project is intended for research and academic use as part of the
BiasFormer pipeline works fine after this
