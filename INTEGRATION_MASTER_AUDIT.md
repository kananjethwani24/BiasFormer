# BiasFormer integration master audit

Review date: 23 November 2026. Repository root: this checkout of `Sanidhyasharma03/Biasformer`.

**Decision:** preserve the existing implementation and demo, but do not describe the required two-model scientific comparison as complete. The reusable model supports both variants through configuration. Only a role-aware, frozen-encoder Model B demonstration checkpoint is present locally. A matched Model A/Model B multi-task experiment matrix has not been executed.

This audit distinguishes **verified** source/artifact facts, **recorded** historical results, **inferred risks**, **missing** evidence, and **proposed** changes. No source code, notebook, checkpoint, result, branch history, or demo configuration was changed for this review. Remote refs were refreshed; the only intended new working files are this audit and `INTEGRATION_IMPLEMENTATION_CHECKLIST.md`. No training, merge, commit, or push was performed. Previously recorded tests were inspected, not rerun.

## 1. Repository and exact branch status

Authoritative remote: `https://github.com/Sanidhyasharma03/Biasformer.git`.

The working tree was clean at the start. Current branch is `person5-integration`; HEAD is `0851872108bd6ecd194c7a709f9079f5bbe0566f`. This local branch is not a published remote branch. Its earlier commits and merge already existed before this audit; they were not created during this review. Local `main` remains at the remote main SHA below.

| Inspected ref | Exact commit SHA | Relevant contents |
|---|---|---|
| `origin/main` / local `main` | `d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e` | Person 1 parser/splits and Person 4 bias framework |
| `origin/biasformer-complete` | `f61faa5a74615b347763c6a4ed3ce5a2ac98dbe9` | Main contents plus Person 2 notebook, result CSVs and figures |
| `origin/person3-reward-feedback` | `9e64fec3d221dfdfa4c3a87a919dab8d8e4a63e9` | Newer Person 3 package alongside Person 4 |
| `origin/person-3-reward-feedback` | `92626af4c75e5abd8078672837015e8022661793` | Older standalone Person 3 contribution |
| `origin/dataset` | `b5c710b3fdc1bdd0120d33f4374f2e8ed920ce24` | Earlier data pipeline |
| `origin/configure-selected-experiments` | `d021f28ed0bd4e6a74109e818110efea2a47e029` | Earlier experiment configuration |
| local `person5-integration` | `0851872108bd6ecd194c7a709f9079f5bbe0566f` | Shared model, CPU Model B training, evaluation and demo |

`git ls-remote --heads origin` reported these six remote branches and no newer remote integration branch. All seven listed trees were inspected for contribution layout and the requested Person 5 files. The notebook and its two result CSVs are unchanged between `origin/biasformer-complete` and current HEAD.

Specification: `v2-BiasFormer_Synopsis.docx` (local reference document, not included in this repository), SHA-256 `6ee545b9265f2596937f156f24b8b48820325b0da9ae23b0cccd102a196b708e`. The source document's current-prototype section explicitly requires Model A versus Model B, identical training conditions, Peterson, up to five previous trials, 1,024 tokens, AdamW at 3e-5, effective batch 32, and early stopping on validation NLL.

## 2. Prior Person 5 work and available artifacts

None of the following paths exists in any inspected branch tree or in this checkout:

```text
person5/evaluation.py
person5/integration.py
person5/behavioral.py
person5/baselines.py
person5/ablations.py
person5/artifacts.py
person5/feedback_provenance.py
person5/uncertainty.py
person5/COMPLETION_AUDIT.md
```

The separately developed workspace is unavailable to this review. Its files, completion status and tests cannot be assumed. Request that workspace's branch/commit or exact source directory before attempting to recover it. Existing equivalent functionality must be assessed first:

| Requested responsibility | Existing code to reuse | Remaining gap |
|---|---|---|
| Evaluation | `biasformer/joint_training.py`, `biasformer/bias_metrics.py` | Full matched experiment registry and broader clustered uncertainty |
| Integration | `biasformer/joint_model.py`, `biasformer/integrate.py` | Explicit A/B experiment orchestration |
| Behaviour | `biasformer/joint_evaluation.py`, `person3/src/feedback/analysis.py` | Reversal annotations and usable adjacent-trial prediction errors |
| Baselines | `biasformer/joint_evaluation.py`, `person3/src/reward/baselines.py` | Fair chronological replay before scoring sparse target rows |
| Ablations | `configs/person5/`, `compare_predictions()` | Complete eight-profile matrix and matched run metadata |
| Artifacts | `save_model()`, `load_model()`, SHA checks, `scripts/export_demo_zip.py` | General experiment provenance and immutable run IDs |
| Feedback provenance | `person3/src/feedback/pairs.py`, `person3/evaluate_feedback.py` | One explicit target/pair cohort across all entry points |
| Uncertainty | Notebook `cluster_boot_diff()`, `compare_predictions()` | Reward/bias/intensity/behaviour intervals and multiple-training-seed reporting |

Other existing deliverables include `docs/person5_integration.md`, `docs/person5_validation.md`, `docs/FINAL_PROJECT.md`, `docs/DEMO_GUIDE.md`, `reports/final/`, and `tests/test_person5_integration.py` / `tests/test_demo.py`. Their existence is not evidence that the missing `person5/` workspace was recovered.

## 3. Model A verification

**Verified implementation:** `cognitive=False` in `biasformer/joint_model.py`, with Person 2's `NextChoiceModel` and renderer preserved in `biasformer/person2.py`. Components are separated with plain `[SEP]`; the classifier pools at the final non-padding closing `[SEP]`. The head is LayerNorm -> Dropout -> Linear(768, 2). The same wrapper can attach reward and bias/intensity heads to this variant's own backbone.

The locally available base tokenizer in `output/person5/pretrained/` has **50,368 entries**. It contains the normal `[UNK]`, `[SEP]`, `[PAD]`, `[CLS]`, `[MASK]` specials. Cognitive role strings are not registered specials there; direct ID lookup returns unknown ID 50280. This is expected because the Model A renderer does not insert those role strings.

**Missing checkpoint:** there is no trained Model A choice or multi-task checkpoint in the inspected branch trees or local checkpoint inventory. `output/person5/pretrained/model.safetensors` is an unmodified pretrained backbone, not a trained Model A choice predictor. The tiny synthetic smoke checkpoint is also not Model A evidence.

`configs/person5/plain_separators.json` provides an A-style joint preset, but dedicated A choice-only, A choice+reward and A choice+bias presets are absent. Source support does not establish completed training or real inference validation for each profile. Current integration tests use a role-aware tiny model; parameterized A/B gradient, pooling and reload coverage is missing. The notebook contains a two-variant pilot routine, but that is a separate historical test path.

**Recorded historical results** exist for Model A in the Person 2 CSVs, detailed in section 5. They cannot be tied to a locally available trained A checkpoint.

## 4. Model B verification

**Verified implementation:** `cognitive=True` inserts six registered specials, resizes embeddings to a multiple of 64, initializes the actual role rows from descriptive-word embeddings, and pools at exactly one `[CURRENT_DECISION]` marker. `[AI_ADVICE]` and `[INITIAL_BELIEF]` are absent from the implemented notebook vocabulary and remain unregistered locally.

| Registered role | Saved B token ID |
|---|---:|
| `[INSTRUCTION]` | 50368 |
| `[STATE]` | 50369 |
| `[OPTIONS]` | 50370 |
| `[PREVIOUS_ACTION]` | 50371 |
| `[PREVIOUS_OUTCOME]` | 50372 |
| `[CURRENT_DECISION]` | 50373 |

The saved B tokenizer has **50,374 entries**; the padded embedding tensor has shape **(50,432, 768)**. Padding rows are not additional registered vocabulary items.

**Available local checkpoint:**

```text
output/final/run/best/joint.pt
output/final/demo/model/joint.pt
SHA-256 for both copies:
2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce
```

Both copies were rehashed during this audit. Checkpoint configuration confirms `cognitive=true`, `max_history=2`, `max_length=1024`, reward/classification weights 1, intensity weight 0.5 and feedback weight 0. It records a **frozen pretrained encoder**, balanced task sampling, seed 42, best epoch 68 of 83 completed epochs. This is a CPU demonstration profile, not Person 2's original five-history fine-tuned Model B checkpoint.

Actual saved projection shapes are choice `(2,768)`, reward `(1,768)`, classification `(4,768)` and intensity latent projection `(4,768)`. Four cumulative thresholds per bias produce ordinal logits `(batch,4,4)` and levels `(batch,4)` in 0..4. Declared trained tasks are choice, reward, confirmation classification/intensity and overconfidence classification/intensity. Anchoring and framing are not trained capabilities.

The source pretrained file fingerprint recorded by this run is `0a451cc20c2f8d1029dba4e2352c77c905474e27512d15a56565d4f6a740e9e3`. Model/tokenizer files are local ignored artifacts, not published learned A/B weights in the remote branches.

## 5. Person 2 notebook and result provenance

Notebook: `ModernBERT_Research_Final_Working_ModelB.ipynb`, SHA-256 `e8ac60af9dc92ff5a23d675b9c7c27072fe2293c407c243945c36f0e3dba16d7`. Cell numbers below are zero-based JSON cell indices.

| Property | Synopsis prototype | Latest notebook source | Local B demo |
|---|---|---|---|
| History | Up to 5 | 5 | 2 |
| Max tokens | 1024 | 1024, shared A/B audit with margin 16 | 1024, B-only filtering in its preparation script |
| Training cohort | 1200 Peterson participants, <=40 sampled trials each | Same nominal configuration | 96 training Peterson participants, 4 target trials each; separate assessments |
| Early-stop cohort | Validation NLL | 200 participants x <=25 trials | Weighted multi-task validation score |
| Optimizer | AdamW | **Adafactor**, cell 43 | AdamW on heads only |
| Learning rate | 3e-5 | 3e-5 | 5e-4 |
| Effective batch | 32 | **1 x 8 = 8** before any undocumented runtime override | 32 sampled rows |
| Schedule | Matched between variants | 10% warmup + linear decay | No scheduler |
| Epoch cap | Prototype setting | 3; patience 1 on validation NLL | 100; patience 15 |
| Encoder updates | Fine-tuning prototype | Enabled; gradient checkpointing and CUDA autocast | Frozen |

Important reproducibility findings:

1. Cell 13 is headed/commented as a Model B setup but sets `RUN_MODEL_A=True`, `RUN_MODEL_B=False`, `RUN_PILOT=False`, `RUN_FULL=False`, `RUN_WITHIN=True`. Use executable values, not comments, as evidence.
2. Cell 59 trains Model A with `force=True` without gating on `RUN_FULL` or requiring a passing pilot. **Do not Run All as a validation step.** Cell 73 also invokes within-experiment training when `RUN_WITHIN` is true.
3. Cells 61/63 inspect an existing Model B folder; cell 69 expects `PRED_B` and `HIST_B` already in kernel state. This is not a clean, self-contained regeneration path for both primary models in the saved notebook.
4. Execution counts are non-monotonic; a setup cell has a later count than downstream cells. Stored outputs, current code and committed CSVs cannot be assumed to describe one uninterrupted run.
5. `predict_cached()` accepts a cached array if its shape matches `(number_of_rows,2)`. It does not authenticate row IDs, inputs, tokenizer, checkpoint or split fingerprints. Equal-size stale caches can produce invalid comparisons.
6. Notebook checkpoint loading rebuilds the model/tokenizer from current code/base model settings rather than treating the saved tokenizer and exact backbone configuration as authoritative. The current shared-model loader is stronger and should be reused.
7. Same global seed does not prove identical head initialization: B resizes/initializes embeddings before constructing the head, consuming a different RNG path. This is an **inferred comparability risk**, not a measured head-weight comparison. Explicitly verify/copy the common head initialization or use a separate head seed.
8. The source saves `best.pt` with `state_dict`, `cog`, and `cfg`, plus tokenizer files and `history.json`. A hardcoded checkpoint reference in cell 62 points to another workstation. Neither those source A/B folders nor the original split ZIPs are in this checkout.

### Recorded historical results

The following are committed CSV values, **not rerun or checkpoint-verified in this audit**. They are not early pilot accuracies. The notebook implements participant bootstrap differences, but summary tables alone cannot reproduce paired intervals without aligned per-row predictions.

| Dataset and evaluation | Variant | Trials | Accuracy % | NLL | Multiclass Brier |
|---|---|---:|---:|---:|---:|
| Peterson validation | A | 109575 | 72.3550 | 0.534223 | 0.354994 |
| Peterson validation | B | 109575 | 72.1816 | 0.532493 | 0.355726 |
| Peterson test | A | 110935 | 72.5497 | 0.531459 | 0.352722 |
| Peterson test | B | 110935 | 72.4136 | 0.530228 | 0.353766 |
| Ruggeri test, exploratory zero-shot | A | 14222 | 56.9892 | 0.666290 | 0.473952 |
| Ruggeri test, exploratory zero-shot | B | 14222 | 55.5548 | 0.689781 | 0.496647 |
| Wulff description test, exploratory zero-shot | A | 2376 | 52.4832 | 0.684879 | 0.492052 |
| Wulff description test, exploratory zero-shot | B | 2376 | 55.7660 | 0.697348 | 0.498875 |
| Ruggeri test, within-experiment training | A | 14222 | 67.4870 | 0.602269 | 0.413793 |
| Ruggeri test, within-experiment training | B | 14222 | 76.8528 | 0.487146 | 0.323706 |
| Wulff description test, within-experiment training | A | 2376 | 51.3047 | 0.693049 | 0.499901 |
| Wulff description test, within-experiment training | B | 2376 | 64.2256 | 0.623783 | 0.435143 |

Sources: `results_all.csv`, `results_within_experiment.csv`. Peterson test contains 1,374 participant units. Within-experiment Ruggeri/Wulff training tables record 600/1,376 training participants respectively. There is no basis for a blanket claim that B improves every metric. Do not compare these values directly to the 60.4% local frozen B demo: cohort, history, trainability, budget and selection all differ.

### Precise Person 2 handoff or reproduction requirements

Obtain both `modelA_baseline/` and `modelB_cognitive/` folders containing `best.pt`, saved tokenizer files, `history.json`, original base configuration/revision and environment versions. Obtain pilot reports/checkpoints, per-row predictions with exact row/participant IDs, token-audit records, sampling IDs, and SHA-256 manifests for the authoritative train/validation/test Parquet or ZIP files. The notebook expects `dataset_zips/train (2).zip`, `val.zip`, `test.zip`; all are absent. Root `output/{train,val,test}.parquet` is also absent.

If handoff is unavailable, reproduce both variants from the same pinned pretrained revision and newly locked manifest. First choose either the synopsis AdamW protocol or the latest notebook Adafactor protocol; do not mix them and call the result a replication. Record the choice and run both variants independently. Existing strict `import_person2()` can import compatible original checkpoints within the correct variant; never turn B into A by deleting role embeddings or relabeling a checkpoint.

## 6. Shared data contract and read-only verification

Canonical participant unit: `(experiment, participant)` with participant IDs normalized to strings. Trial identity additionally includes its original integer trial index. Participant IDs alone are not globally unique across experiments.

The local authoritative manifest for the **demo cohort** is `output/final/data/split_manifest.json`, SHA-256 `4f777a82909f0c78f1939ca2ab2652754cdf96667d24223e1bb015b8b4058846`. All 570 prepared participant units were checked against it with no conflict. This is not proof of byte-identical split identity with the missing Person 2 archives: the same split algorithm and seed are insufficient without the same eligible population, ordering and filtering.

| Split | Rows | Participant units | Choice rows | Assessment rows | Confirmation labels / positives | Overconfidence labels / positives |
|---|---:|---:|---:|---:|---:|---:|
| Train | 667 | 379 | 384 | 283 | 27 / 23 | 256 / 168 |
| Validation | 168 | 96 | 96 | 72 | 8 / 8 | 64 / 42 |
| Test | 167 | 95 | 96 | 71 | 7 / 6 | 64 / 45 |

**New read-only checks in this audit:** all existing prepared rows passed `validate_examples()` and matched their saved fold. Both actual tokenizers were applied in memory, without truncation or artifact writes:

| Split | A maximum token count | B maximum token count | Rows over 1024 in either variant |
|---|---:|---:|---:|
| Train | 543 | 546 | 0 |
| Validation | 439 | 442 | 0 |
| Test | 519 | 522 | 0 |

On one existing real test choice row, changing its current choice and reward left the token IDs unchanged for both A and B. The resulting input shapes were `(1,256)` and `(1,259)`. A ended at separator ID 50282; B had current-decision ID 50373 immediately before that separator. This checks tokenization and target exclusion; it is not a new A inference or training result, nor an exhaustive raw-transcript leakage proof.

Required contract details:

- Current legal actions must come from displayed task options, sorted consistently. `run_pipeline.py` currently builds experiment-wide observed-key sets. The task adapters in `joint_data.corrected_options()` correct this for Peterson, Ruggeri and Wulff description. Raw parser options must not bypass them.
- Current choice is a target; current reward is a target; only completed earlier actions/outcomes enter trial inputs. Preserve full legal history construction before sampling target rows. Bidirectional attention is safe only within this already legal prefix.
- The choice implementation is fixed at two actions. No general variable-action padding/mask exists. For the supported tasks, both logits correspond to valid options; larger action spaces require a documented extension.
- Inputs are whitelisted as `instruction`, `state`, `options`, `hist`, `h_used`. `hist` contains chosen position/key/description/outcome but no explicit source trial IDs. Persist source-history IDs and cutoff metadata outside encoder text for independent timing audits and feedback/error joins.
- Participant assessments are separate rows. Confirmation inputs use permitted other phases/no-feedback features; overconfidence inputs use only 20 grammar-answer indices. They are retrospective assessments, not future-trial bias forecasts. Never broadcast them onto trial rows.
- Canonical bias order is `anchoring, framing, confirmation, overconfidence`. Unknown targets remain null/NaN and become masks, not negative labels. Intensity is ordinal 0..4 per construct and is not comparable across constructs.
- The full raw Psych-101 file is present and was rehashed as `7a370a94084acd6f73f20d6559214683cfadcab8a1f69e369df285ba75ccef01`. `output/real_bias/jansen_overconfidence_participants.parquet` is present. Full unified `output/real_bias/bias_labels_all.parquet` is absent; the local confirmation CSV contains the selected demo fits, not the historical full 562-person fit export.
- Lock one master participant manifest and one scored sample-ID list per experiment. Every A/B profile, baseline, reward error and feedback pair must join to these, with source/tokenizer/backbone/config fingerprints.

## 7. Reward, feedback, bias and evaluation status

| Area | Verified reusable implementation | Evidence and boundaries |
|---|---|---|
| Reward | `person3/src/reward/value.py`, `adapters.py`; shared `ValueHead` | Scalar immediate reward, training-only normalization and masked Huber/MSE. Not discounted RL return or validated unchosen-action value. Peterson grammar is supported; arbitrary numbers are not rewards. |
| Feedback | `person3/src/feedback/{pairs,inference,feedback_loss,feedback_metrics}.py` | Pair provenance, alignment, repeated-input controls, base-2 JS and probability changes. Generic directional function exists in Person 3; integrated config currently exposes consistency/margin, not directional targets. Training remains disabled. |
| Bias | `biasformer/bias_heads.py`, `bias_losses.py`, `bias_schema.py`, `confirmation_features.py`, `psych101_*` | Four ordered output slots; masked BCE and rank-consistent ordinal heads. Only assessable confirmation and overconfidence have individual supervision. |
| Classical references | `person3/src/reward/baselines.py`, `joint_evaluation.py` | Q/RW is one chosen-action immediate-reward update, not two independent baselines. Repeat-option and repeat-key semantics are separated. |
| Metrics | `joint_training.metric_summary()`, `bias_metrics.py` | Choice Accuracy/NLL/Brier; reward MSE/MAE; bias precision/recall/Macro-F1/AUROC; intensity MAE/exact/within-one/QWK/correlation. |
| Uncertainty | `compare_predictions()`, notebook `cluster_boot_diff()` | Paired choice intervals cluster by experiment/participant. They do not quantify all reward/bias/behaviour metrics or training-seed variation. |
| Behaviour | `joint_evaluation.behavioral_report()`, Person 3 analysis | Positive-reward stay / negative-reward shift use a declared zero threshold. Reversal adaptation lacks annotations. Sparse-row prediction-error sensitivity has zero matched transitions in the saved demo report. |

Person 4's historical source evidence reports zero released individual anchoring/framing labels, 462 assessable confirmation labels and 3,192 overconfidence labels. Its small `reports/person4/artifacts/*.pt` checkpoints use an MLP with hidden dimension 64 and permitted structured features. They are not ModernBERT weights and must not be loaded as such. The historical 0.721 overconfidence AUROC is not the local shared model's score.

## 8. What works on real data versus synthetic fixtures

**Recorded real operation:** the local B CPU checkpoint, 1,002 prepared rows across folds, three cached-versus-live checks, repeated-input identity, source parser audits, demo inference and browser flows. `reports/final/results.json` and `demo_verification.json` contain the evidence. The prior full-suite log records 338 passed and 32 warnings, no skips. This review did not rerun that suite or infer that every test uses real data.

The saved B demo reports choice accuracy **60.4167% on 96 decisions from 24 held-out Peterson participant units**, NLL 0.663004 and Brier 0.468566. Reward MAE is 12.1905 points on 77 rewards. Choice-accuracy participant-bootstrap interval is 47.92% to 71.88%. Repeat-option/key references score 66.67%/69.79%; superiority is not established. The uniform-distribution reference uses deterministic argmax tie-breaking, giving 44.79% accuracy on this cohort; this is not the expected accuracy of randomly drawing actions from a uniform distribution.

Confirmation test AUROC is 0.000 on 7 participants; overconfidence AUROC is 0.439766 on 64. Both have balanced accuracy 0.5 at the fixed threshold. The validation confirmation subset is all positive. These are weak experimental heads, not validated bias detection. The 73 recorded masking pairs from 22 participants have mean JS 0.018118, but sensitivity alone is not improvement or a causal effect.

**Synthetic-only or missing verification:** current end-to-end automated gradient, checkpoint import, reload, masking and cached-training tests use a tiny randomly initialized ModernBERT fixture (hidden size 32). The fixture is role-aware. Full real-encoder backpropagation, Model A real-model reload, A/B matched fine-tuning, and the complete objective matrix are not established by that suite. The notebook pilot tests both architectures in source, but its original standalone pilot artifact is missing. Original full A/B learned checkpoints and aligned prediction arrays are also missing.

## 9. Blockers and risks before controlled experiments

| Priority | Finding | Required resolution |
|---|---|---|
| P0 | No trained A checkpoint; original A/B checkpoints, exact configs and split archives absent | Handoff, or explicitly approved reproduction with both variants and pinned provenance |
| P0 | Current demo is one frozen B profile, not the eight-profile comparison | Preserve it; create independent A/B configs/checkpoints and a locked experiment matrix |
| P0 | Notebook full-training cell ignores `RUN_FULL` / passing-pilot gates | Use a guarded runner; no Run All validation or automatic training |
| P0 | Original notebook cached predictions are authenticated only by shape | Require sample/input/checkpoint/tokenizer/split hashes before reuse |
| P0 | General feedback CLI iterates every trial in selected held-out histories; packaged feedback scores only selected target rows | Lock and enforce one pair/target-ID cohort; do not combine the two aggregates |
| P1 | Cached CPU trainer marks bias/intensity tasks trained whenever labels exist, regardless of their individual loss weights | Correct capability accounting before using it for ablations; its task sampler is also hardcoded to three demo groups |
| P1 | Demo preparation length-filters B only; full five-history A/B rows could differ in token fit | Reuse notebook's common trimming policy or common exclusion set for both variants |
| P1 | Generic joint trainer lacks the notebook's accumulation/warmup schedule and uses weighted multi-task validation selection | Document one common protocol and selection rule; expose only the settings needed to match it |
| P1 | Head initialization can differ despite the same global seed | Verify/common-initialize compatible heads and isolate initialization, shuffle and sampling seeds |
| P1 | Sparse trial sampling makes Q/RW frequently reset and leaves zero adjacent prediction-error joins | Replay legal chronological histories, score the shared target cohort, and compute source-trial predictions where needed |
| P1 | Same split recipe is not proof of original split identity | Obtain original split manifests/hashes and reconcile eligible participant populations before calling it replication |
| P1 | Confirmation validation is single-class; test n=7 | Use a prospectively defined larger valid cohort within preserved folds, or declare discrimination evaluation insufficient |
| P1 | Existing demo test metrics have already been inspected | Treat this cohort as development/replication; log exposure and reserve any fresh confirmatory cohort before tuning |
| P2 | A/B bootstrap alone does not capture training-seed variation; non-choice uncertainty incomplete | Add matched seeds and extend existing clustered resampling to declared endpoints |
| P2 | No validated reversal annotations or evidence requiring RMT | Report unavailable metrics honestly; audit context retention before any recurrent extension |

No risk here justifies overwriting existing results or inventing labels. The live demo should remain a preserved, limited artifact while controlled research runs are added separately.

## 10. Proposed architecture and complete experiment matrix

Retain `BiasFormer`, `NextChoiceModel`, `JointConfig`, `JointCollator`, the Person 3 value/loss/pair modules and Person 4 bias heads. Instantiate a separate encoder and independent checkpoint for each variant/run. Within a run, its encoder is shared by all task heads; A and B do not share learned run state.

Use the same canonical examples and task-specific input views, a shared retained-history record, identical action order, sampling, primary selection rule and training budget. Declare frozen versus fine-tuned profiles as different experiments. Preserve A's final-SEP and B's current-marker pooling as the defined architectural comparison; attributing effects exclusively to role-token semantics would require additional pooling/initialization controls.

| Profile | A cognitive flag | B cognitive flag | Enabled supervised losses |
|---|---|---|---|
| Choice-only | false | true | Choice |
| Choice + reward | false | true | Choice, reward |
| Choice + supported bias tasks | false | true | Choice, classification, intensity |
| Joint | false | true | Choice, reward, classification, intensity |

This is eight run configurations per seed. Feedback weight stays zero for the initial matrix. Pre-register whether the primary checkpoint selection is choice validation NLL for all profiles or an explicitly justified alternative; do not silently compare different selection rules. Record actual valid-target counts for every loss. Use existing masked-loss implementations, not placeholder labels. Run seeds as matched A/B pairs; never pair different cohorts just because their sizes match.

## 11. Minimal proposed file changes

**New files, only after approval:**

- `configs/person5/experiment_matrix.json`: common protocol, two variant definitions, four objective profiles, immutable cohort/seed references.
- `scripts/run_controlled_experiments.py`: thin staged orchestration around existing preparation, training, evaluation, artifacts and comparison APIs; explicit verification/pilot/train/evaluate stages, no auto-GPU execution.
- `tests/test_two_variant_contract.py`: parameterized pooling, tokenization, action-order, target-cutoff, masks, gradients, checkpoint identity and matched-cohort checks.

**Targeted modifications, with documented reasons:**

- `joint_data.py`: common A/B length audit and explicit non-input timing provenance; retain current adapters and schema boundaries.
- `joint_model.py`: explicit variant identity/initialization verification if necessary; preserve the current constructor and strict loading.
- `joint_training.py`: configurable shared selection, accumulation/schedule only as required by the approved protocol. Keep existing objective and metrics.
- `cached_training.py`: weight-aware trained-task flags and enabled-task sampling; separate safe encoder-cache identity from head objective configuration if caching is reused across frozen profiles.
- `integrate.py` / runner: score declared target/pair IDs consistently and authenticate experiment provenance.
- `joint_evaluation.py`: chronological Q replay and source-trial prediction/error alignment; extend its existing bootstrap instead of creating a duplicate evaluator.
- Demo changes are later: expose A/B selection only for independently identified available checkpoints. Never route both labels to the same B model.

Do not replace the original notebook, Person 1 parser, Person 3 CLI layout or Person 4 modules. Do not generate a parallel `person5/` implementation unless recovered source demonstrates a distinct necessary capability.

## 12. Implementation milestones and pass/fail gates

| Milestone | Work | Pass criterion | Stop/fail criterion |
|---|---|---|---|
| M0 Protocol freeze | Select synopsis/notebook protocol; pin source refs, manifest, objectives, cohort and seeds | One explicit matrix and exposure ledger; historical artifacts labeled separately | Ambiguous split/config/checkpoint provenance |
| M1 Two-variant real-input contract | Same small deterministic existing real batch through independent A/B configurations on CPU | A plain separators/final SEP; B six IDs/current marker; same targets/history/actions; finite `(N,2)` probabilities summing to one; current/future target mutations do not affect current token IDs | Silent B-for-A substitution, truncation, changed IDs or current-target leakage |
| M1 checkpoint extension | Reload available B and a separately identified A artifact or explicitly untrained architecture fixture | Variant, tokenizer, head, outputs and row order preserved; fixture is labeled untrained | Missing trained A is mislabeled as trained evidence |
| M2 Reward | Connect existing scalar head; fit normalizer on train only | Finite masked loss, original-unit predictions and correctly keyed errors | Test-fitted normalization or counterfactual value claims |
| M3 Bias | Separate participant views and supported targets | Canonical four slots; missing-label gradients zero; valid assessment gradients nonzero; no label-defining features in input | Broadcast labels, unsupported targets or MLP weight relabeling |
| M4 Shared objective | Parameterized tests for both variants and each objective profile | Per-component masks/weights, nonzero enabled gradients, correct trained-task metadata and deterministic reload | Disabled head marked trained or masked target poisons loss |
| M5 Feedback evaluation | Fixed legal pair IDs, same context, deterministic inference | Repeated-input controls pass; aligned A/B pair records and declared JS base | Stochastic control drift, changing actions/state, hidden feedback duplication or cohort drift |
| M6 Pilot | Small approved matched training runs, with no automatic full launch | All prior gates pass; matched protocol and valid metrics/artifacts saved independently | Pilot failure, missing checkpoint metadata or incomparable cohorts |
| M7 Matrix and analysis | Execute approved eight-profile runs, matched seeds, baselines and clustered comparisons | All comparisons authenticate IDs/provenance; unsupported metrics explicit; uncertainty and seed scope reported | Invented numbers, test-guided model selection or improvement claims unsupported by paired evidence |

**Recommended first implementation milestone: M0 + M1.** Restore a provable two-variant contract on a locked real-data batch before adding training orchestration. The current local cohort already fits both tokenizers. An untrained A head can validate architecture and dimensions but cannot supply trained-A accuracy. Obtaining or reproducing trained A remains a distinct requirement.

## 13. Estimated engineering effort and compute

These are planning estimates, not measured training guarantees. With the needed handoffs, M0/M1 and parameterized checks are approximately 4-8 engineering hours; contract/cached-trainer fixes and orchestration another 6-12 hours; analysis/artifact validation another 4-8 hours. Missing full data provenance or label exports can add time. A practical implementation allowance is 2-4 working days, excluding full experimental compute and handoff delays.

This machine has an Intel i3-1115G4 (2 cores / 4 logical processors), approximately 8 GB RAM, CPU-only PyTorch and no available CUDA device. It can support small CPU contract checks and the existing frozen-backbone workflow. It is not a suitable assumed platform for the complete full-data fine-tuning matrix.

For a fine-tuned 1,024-token reference, provision a CUDA GPU with roughly 12-16 GB VRAM as an initial target, preferably 24 GB, using a measured microbatch, mixed precision and gradient checkpointing as needed. More host RAM or streaming is needed before assuming all full prepared splits fit in memory. These are estimates; benchmark the actual configuration. The notebook's 4 GB RTX 3050-oriented settings use Adafactor/microbatch 1 and are not evidence that the synopsis AdamW profile fits that hardware.

At the nominal <=48,000 training rows and effective batch 32, the upper-bound budget is about 1,500 optimizer steps per epoch, 4,500 per three-epoch run, 36,000 for eight profiles per seed, or 108,000 for three seeds, plus validation/test and bias-task rows. Effective batch 8 increases nominal step counts fourfold. Full runs can require tens to hundreds of GPU-hours depending on throughput and evaluation size. Measure at least 100 representative steps and evaluation throughput before allocating the budget. No GPU training is authorized by this audit.

## 14. Validation commands and stopping point

All paths are relative to the repository root unless absolute. The following existing commands describe verification or future execution; only the read-only source, metadata, manifest and tokenization checks documented above were executed in this review.

Read-only status and existing-bundle verification:

```powershell
git status --short --branch
git rev-parse HEAD
git for-each-ref --format="%(refname:short) %(objectname)" refs/heads refs/remotes
.venv/Scripts/python scripts/verify_demo.py
```

After approval, existing software checks and a new, clearly synthetic output directory:

```powershell
.venv/Scripts/python -m pytest -q -rs
.venv/Scripts/python -m biasformer.integrate smoke --out output/approved_review/synthetic_smoke
.venv/Scripts/python -m biasformer.integrate evaluate --data output/final/data --checkpoint output/final/run/best --out output/approved_review/B_cpu_test.json --split test --device cpu
.venv/Scripts/python -m biasformer.integrate baselines --data output/final/data --out output/approved_review/baselines
.venv/Scripts/python -m biasformer.integrate compare --baseline output/approved_review/baselines/test_uniform.predictions.jsonl --candidate output/approved_review/B_cpu_test.predictions.jsonl --out output/approved_review/B_vs_uniform.json
```

Do not use the current feedback CLI as an exact reproduction of the packaged 73-pair cohort until its target-ID selection is reconciled. Do not run `Prepare_BiasFormer.bat`, `setup_final_demo.py`, `train_final_demo.py`, or notebook Run All as a read-only verification: they can train or replace generated outputs.

The intended post-implementation runner contract is below. These files/options are **proposed, not currently executable**; finalize their CLI in M0/M1. The training stage needs separate explicit GPU authorization.

```powershell
.venv/Scripts/python scripts/run_controlled_experiments.py --matrix configs/person5/experiment_matrix.json --stage verify --device cpu
.venv/Scripts/python scripts/run_controlled_experiments.py --matrix configs/person5/experiment_matrix.json --stage pilot --device cpu
# Only after pilot gates, resource estimation and explicit training approval:
.venv/Scripts/python scripts/run_controlled_experiments.py --matrix configs/person5/experiment_matrix.json --stage train --device cuda
.venv/Scripts/python scripts/run_controlled_experiments.py --matrix configs/person5/experiment_matrix.json --stage evaluate --device cpu
```

**Stop here.** The audit and checklist are the deliverables of this turn. No code implementation or training should follow until the user approves the next milestone.
