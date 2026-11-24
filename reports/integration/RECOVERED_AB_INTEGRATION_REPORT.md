# Recovered trained A/B integration and historical evaluation

24 November 2026 (Asia/Calcutta). Branch `person5-integration`; baseline HEAD
`f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6`.

**Scope:** integrate Person 2's completed choice training and verify CPU inference
and historical evaluation. No retraining, optimizer update, backward call, GPU
job, research-matrix execution or new real bias-label generation is authorized.
The implementation and recovered artifacts are authoritative; the synopsis and
M6-A training proposal are not execution recipes for this task.

**Outcome:** recovered A and B are integrated as independent choice-only models;
all scoped import/inference/evaluation checks pass. The existing multi-task demo
verifies successfully and remains the default. No retraining was performed.

## 1. Imported artifacts and identity

Incoming ZIPs and the 43-file verified extraction were authenticated against the
new small `configs/person5/recovered_artifacts.json` manifest. This includes all
three specifically approved checkpoint hashes, the saved tokenizer/array files,
the audited-row ZIP and pinned local backbone configuration. Primary `best.pt`
is used for both variants; A's older `best (1).pt` remains excluded.

| Artifact | SHA-256 |
|---|---|
| Original A `modelA_baseline/best.pt` | `73d0728e338d1935fd6b6233ee2036a6cdde3bb8d5dfc3be636e4a4978132ce8` |
| Original B `modelB_cognitive/best.pt` | `dc8dcc26a06e2519959fa1c03df7f9350233c797db4f5bed3c15f97b4d25177f` |
| Excluded older A `best (1).pt` | `1960331ed24d3de440004692fdc0fff6ae469cf84a5f7541031c1ef1c3f5099d` |
| Converted A `joint.pt` | `2846220a80e2fab7e9623985c6557cfa987f3483b6f0dff3cd52fccda4aeb404` |
| Converted B `joint.pt` | `585a5e81a597623be7df205ac8ffad45168030faeb51ca291e9b59e6efaa7aa0` |

The active converted directories are independent:

```text
output/integration/recovered_ab_20261124/run_final/A/
output/integration/recovered_ab_20261124/run_final/B/
```

They contain standard shared `joint.pt`, `integration.json`, backbone config
and tokenizer files. Partial earlier inspection directories are not the active
models. No incoming, extracted, demo or pretrained checkpoint was overwritten.

| Contract | Original A import | Original B import |
|---|---|---|
| Cognitive / pooling | false / final closing SEP | true / current-decision marker |
| History / max tokens | five / 1,024 | five / 1,024 |
| Tokenizer size | 50,368 | 50,374 |
| Embedding rows / hidden width | 50,368 / 768 | 50,432 / 768 |
| Roles | No cognitive-role additions | Exactly six, IDs 50,368–50,373 |
| Saved primary batch / accumulation | 1 / 8 | 1 / 8 |
| Trained tasks | `choice` only | `choice` only |
| Reward / classification / intensity / feedback weights | All zero | All zero |
| Converted reload probability difference | 0 on checked row | 0 on checked row |

The unchanged `import_person2` is called for both imports. Saved logical name
`answerdotai/ModernBERT-base` is retained so its model-name guard compares the
actual saved name. A hashed local ModernBERT config constructs the offline
architecture; B uses the same embedding-padding rule as the existing builder.
All original learned choice tensors are strict-loaded; no pretrained encoder
weights substitute for them. Saved vocabulary, variant, context, tensor shapes
and finite values are checked. No guard is removed or aliased around.

Final integrity checks confirm **all 138 original choice-state tensors per model
are bit-identical** in the converted checkpoint. Saved original versus converted
tokenizers produce identical token IDs on all 26 sampled inputs. The existing
`integrate.run_predict` route reproduces every sampled probability exactly and
suppresses all untrained auxiliary predictions. `converted_integrity.json`
records these checks independently of the sampled historical-array agreement.
The separate `choice_tensor_bytewise.json` additionally compares dtype, shape
and uint8 views of all original versus converted tensor bytes, including signed
zero representation; both 138-tensor checks pass.

A standalone original backbone `config.json` and immutable upstream revision
were not supplied. The pinned local configuration is an explicitly audited
architecture resolution, supported by shape compatibility and sampled inference,
not a claim that missing original environment/config metadata was recovered.
The effective architecture config is included in each converted save for normal
offline reload. The tokenizer's vocabulary and relevant inference behaviour are
preserved; normal library serialization may update tokenizer-config metadata.

## 2. Historical input adapter and safe loading

The exact hashed `rows_audited_v3.zip` is loaded using the same narrow explicit
pandas/NumPy/Arrow restricted unpickler as the handoff audit. Unknown globals,
unexpected members/size and changed hashes fail closed. No unrestricted pickle
fallback, notebook cell or supplied training script is executed.

Historical raw rows can retain five history items while rendering fewer via
`h_used`. The new canonical adapter slices only that already-audited visible
window, then asserts exact equality of the original and canonical A/B rendered
texts. It does not trim new tokens, change rows/actions/labels or regenerate data.
Two sorted displayed action keys and position labels are preserved. Choice is
the only supervised target; missing auxiliary labels remain masked, not zero.
Current/future targets never enter the explicit input whitelist.

The supplied primary train/validation/test participant folds remain disjoint;
early stopping remains a subset of validation. Target identities use experiment,
participant-string and actual trial index. Original ordered rows are reused for
both A/B arrays. Full raw-source timing/reward-history reconstruction is not
claimed from the row cache alone.

## 3. Exact versus approximate inference agreement

The deterministic plan was saved before diagnostics. It selects the original two
Peterson-test rows plus 24 additional historical rows: 18 Peterson test, two
Peterson validation, two Ruggeri test and two Wulff-description test. Selection
uses seed 20261124, trial-position and joint A/B length quantile cells, and
distinct additional participants; it does not consult probability discrepancies
or outcomes. Total: **26 rows / 25 experiment-participant units per model**,
trial indices 0–74 and actual token lengths 73–862. This is not coverage of every
held-out participant, every trial position or the global longest input.

Every diagnostic records exact sample ID, source row index/set, legal actions,
retained history count, input/token/attention-mask hashes, original and converted
checkpoint identity, probabilities, saved probabilities, numerical differences,
runtime and observed process memory. A/B consume the exact same selected rows.

Predeclared absolute-probability limits, **never relaxed after inference**:

- Original two-row maximum: 0.0002.
- Additional sample maximum: 0.002; p99: 0.001; mean: 0.0003.
- Converted reload maximum: 0.000001.

| CPU FP32 discrepancy | A | B |
|---|---:|---:|
| Original two-row maximum | 0.0001975894 | 0.0000928938 |
| Additional 24-row maximum | 0.0004742444 | 0.0007554591 |
| Additional mean | 0.0000819624 | 0.0000801938 |
| Additional median | 0.0000371337 | 0.0000441968 |
| Additional p95 | 0.0004136950 | 0.0001635939 |
| Additional p99 | 0.0004742303 | 0.0007554451 |
| Predeclared checks | Pass | Pass |

FP32 repeated inference is bit-identical on all sampled rows. Converted reload
reproduces the checked in-memory probability vector exactly. Agreement with the
supplied historical arrays is **approximate**, not exact full-population
checkpoint reproduction. Full historical metrics below come from supplied arrays,
not a new forward pass over all 110,935 test examples.

The notebook records CUDA AMP/float16, Transformers 4.48.3 and PyTorch
2.14.1+cu126 in one saved environment output. Current verification is CPU FP32,
Python 3.13, Transformers 4.57.6 and PyTorch 2.15.0+cpu. Original per-checkpoint
environment provenance remains incomplete. Saved model parameters and tokenizers
are used; dropout is disabled with evaluation mode, and the effective attention
implementation is SDPA on CPU rather than the original GPU arithmetic.

A secondary CPU-autocast FP16 check on the original two rows reduces maximum
discrepancy to 0.0001732111 for A and 0.0000301003 for B. This supports precision/
backend variation as a plausible contributor; it does not uniquely establish the
cause or reproduce CUDA kernels. CPU FP16 is expensive on this host, so the
secondary probe was bounded to two rows. The full FP32 selection, repeat checks
and numerical thresholds remained unchanged. No training/selection setting was
chosen using these exposed test outcomes.

Observed diagnostic totals: approximately 98.95 seconds for A and 107.04 seconds
for B, including repeated inference and the two FP16 probes, not just a single
forward-pass benchmark. Maximum sampled working sets were ~1.57 GiB / 1.03 GiB;
the observed cumulative process peak was ~1.98 GiB. These observations do not
estimate GPU throughput, research training memory or full-population runtime.

## 4. Full saved-array evaluation and paired historical comparison

All **12 authenticated arrays** were re-evaluated on their exact supplied ordered
rows, with shape/finite/range/normalization checks and identical canonical A/B
input hashes, targets and action order. Eight primary arrays and four separately
named within-experiment arrays reproduce the corresponding committed CSV rows
within 1e-6. No original array/result CSV is changed. Keyed probability exports
include source-array SHA, historical population, checkpoint directory and sample
identity; large participant exports remain ignored local evidence.

Primary Peterson test: **110,935 decisions, 1,374 participants**.

| Model | Accuracy | NLL | Multiclass Brier |
|---|---:|---:|---:|
| Original A | 0.725497 | 0.531459 | 0.352722 |
| Original B | 0.724136 | 0.530228 | 0.353766 |

Existing `compare_predictions` computes paired candidate-minus-baseline (B−A)
differences, resampling experiment/participant clusters 1,000 times with seed 42:

| Metric | B−A | Participant-clustered 95% interval |
|---|---:|---|
| Accuracy | −0.001361157 | [−0.002450694, −0.000125292] |
| NLL | −0.001230300 | [−0.002197405, −0.000283201] |
| Brier | +0.001043428 | [+0.000474635, +0.001617086] |

In this historical cohort B has lower NLL, while A has higher accuracy and lower
Brier. Neither architecture is universally superior. These are trial-weighted,
paired participant-bootstrap intervals conditional on the saved models; they
are not training-seed uncertainty, a new confirmatory holdout or proof of every
historical training setting being matched. Within-Ruggeri/Wulff checkpoints and
their metrics remain separate from primary zero-shot transfer arrays.

Exposure supplement: on 24 November 2026 the supplied historical evaluation rows
and saved predictions were inspected, metrics recomputed and the fixed sample
newly inferred. No cohort is promoted to fresh evaluation status and no historical
test outcomes tune new model hyperparameters.

## 5. Existing evaluation routes, feedback and baselines

The new historical path reuses `predict_rows`, `metric_summary`, `save_model`,
`load_model`, `variant_identity`, `compare_predictions`, `behavioral_report` and
`classical_baselines`. It adds a faithful input adapter, not a parallel trainer,
reward framework or feedback metric. Converted checkpoints use the normal shared
format. The existing prediction entry point accepts their canonical historical
inputs and suppresses untrained auxiliary slots; this is separately checked on
the exported sample.

Three identical eligible masking targets per variant are evaluated using the
existing Person 3 numeric reward replacement and base-2 feedback metrics, on the
already-audited visible history window. They are participant 10036/trial 1,
3627/trial 11 and 2342/trial 39 in Peterson. Original/modified canonical inputs,
hashes, action-aligned probabilities and signed changes are retained. The
observed JS ranges are ~1.35e-6–4.78e-5 for A and ~8.25e-7–1.35e-4 for B.
These are small descriptive masking checks, not full-cohort causal sensitivity,
directional reward learning or a trained feedback objective. Reward predictions
and prediction errors from the untrained recovered auxiliary heads stay null.

The generic full-history cohort CLI requires original complete source histories
and split provenance. It is not silently fed the demo population or reconstructed
through a potentially different historical trimming rule. The canonical adapter
is the verified route for these original audited rows.

Existing uniform/repeat-choice baselines are fit only from the historical train
rows and scored on the original Peterson held-out targets. Their shared fit uses
its existing Laplace smoothing; it is not relabeled as the notebook's unsmoothed
repeat baseline. Existing reward-sign behavioural summaries use the supplied
visible preceding feedback and exact model target IDs. Reversal metrics remain
unavailable without annotations.

Full chronological Q/RW fitting remains **not assessable** from this handoff:
the 45,455-row training cache is sampled and lacks complete unsampled training
histories/current outcomes. No sampled-gap replay or history-two demo substitute
is used. Obtain those source histories if that specific baseline is required;
their absence does not require retraining the recovered neural models.

## 6. Independent capabilities and preserved demonstration

| System | Encoder | Actual trained capabilities |
|---|---|---|
| Recovered original A | Fine-tuned plain-input ModernBERT | Next choice only |
| Recovered original B | Fine-tuned six-role ModernBERT | Next choice only |
| Existing default B demo | Frozen pretrained encoder | Choice, scalar immediate reward, confirmation/overconfidence classification and supported intensity |

No demo head is transplanted into either recovered encoder. New auxiliary slots
are explicitly untrained, weights are zero in the objective, trained flags are
choice-only and exported auxiliary predictions are null. The original demo
continues using its saved history-two configuration and checkpoint; its default
behaviour, server code, examples, historical results and weights are unchanged.
`scripts/verify_demo.py` passes with “Trained BiasFormer bundle verified. Ready
to launch.” No claim is made that a browser/server was launched during this task.

## 7. Tests, artifact safety and provenance

Focused inference-only tests cover A/B import, saved tokenizers/pooling, flags,
auxiliary suppression, immutable original weights, converted reload, rejected
cross-variant/model-name/hash imports, unsafe pickle/member rejection, lossless
history views, saved-array alignment, participant pairing, diagnostic thresholds,
precision-probe scope, historical/demo separation and output safety.

- Final focused suite: **23 passed**, zero failures/errors/skips.
- Inference-only regression selection: **106 passed, 8 deselected, 5 expected
  insufficient-label warnings**, zero failures/errors/skips. The selected cases
  include the earlier recovered-format tests, so these counts must not be added
  as disjoint unique tests.
- Optimizer and backward guards remain active: **zero executed updates/calls**.
- The unrestricted full suite was not run: it includes optimizer/training
  regressions excluded by this task's explicit authorization. Existing tests and
  assertions were not weakened or rewritten to obtain passes.

The initial execution stopped in the Windows memory-observation helper because
its native handle needed an explicit 64-bit signature. That was corrected and
covered by a focused test. A later full FP16 diagnostic attempt was stopped for
CPU cost and retained; the final run bounds FP16 to the two original rows, with
unchanged FP32 rows/tolerances. Partial `run/` and `run_verified/` artifacts/logs
are preserved separately and are not selected by the final manifest.

Final integrity, demo and complete before/after fingerprint evidence are recorded
under `output/integration/recovered_ab_20261124/`. No learned tensor, incoming
archive, original array, source data or accepted milestone report is overwritten.
The source matrix, fixture, existing tests, M6-A proposals and original contributor
implementations remain unchanged. Local HEAD/main and the Git index are preserved.
All **51 pinned incoming/extracted handoff files** are unchanged. Of **238 start
fingerprints, 235 are unchanged**; the only documented existing-file edits are
`.gitignore`, `README.md` and the checklist. Historical checkpoint/result changes:
zero. The report and small manifests record the new copies without replacing old
evidence. `preservation_final.json` contains the exact path/hash inventory.

## 8. Exact files changed and reproduction

| File | Change |
|---|---|
| `biasformer/historical_data.py` | New hashed restricted loader, fold/array validation and lossless canonical historical adapter |
| `biasformer/recovered.py` | New CPU-only strict import, suppressed choice export, fixed sampled diagnostics, existing metrics/feedback/baseline orchestration |
| `configs/person5/recovered_artifacts.json` | Small original-asset manifest, architecture resolution, immutable diagnostic plan and retrieval instructions |
| `configs/person5/recovered_imports.json` | Small verified converted-artifact locations/identities/fingerprints |
| `tests/test_recovered_integration.py` | New focused inference/format/safety tests; tiny random fixtures explicitly software-only |
| `docs/RECOVERED_CHOICE_MODELS.md` | Local retrieval, exact executable inference workflow and scientific boundaries |
| `.gitignore` | Add only `/Files/` exclusion for large private local handoff assets |
| `README.md` | Replace stale missing-checkpoint status with recovered choice-only integration and retain the separate default demo |
| `INTEGRATION_IMPLEMENTATION_CHECKLIST.md` | Separate recovered-model integration section, preserving earlier work |
| `reports/integration/RECOVERED_AB_INTEGRATION_REPORT.md` | This report |

From the repository root, with the local handoff assets installed, a fresh
verification uses:

```powershell
.venv\Scripts\python.exe -m biasformer.recovered --manifest configs/person5/recovered_artifacts.json --out output/integration/recovered_ab_next_verification
```

It refuses existing output. It cannot train. No large weights, original participant
rows or ZIPs are staged or committed. Re-obtain immutable originals from Person 2
if absent; there is no public original-weight URL or fabricated checkpoint.

## 9. Remaining limits and final-report recommendation

Use the recovered A/B choice models and their paired historical results for the
original choice comparison, and the existing independent default B system for
the multi-task demonstration. Keep those systems and populations clearly named.
Full original-population forward reproduction, a fully authenticated original
runtime/upstream config, complete chronological training histories and new
confirmatory/seed-variation studies remain outside the evidence established here.

These limitations do not establish a requirement to repeat the teammate's
completed training. Proceed with final reporting/demo documentation from the
available trained components. Do not claim that original A/B reward/bias heads,
an eight-profile trained matrix or a fresh holdout experiment were completed.

**Stop after recovered-model integration and evaluation.** No M6-B, merge, commit
or push is performed or authorized by this report.
