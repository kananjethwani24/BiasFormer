# Final integration QA and submission readiness

24 November 2026 (Asia/Calcutta). Branch: `person5-integration`.
Saved M0â€“M5/base HEAD: `f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6`.

**Decision: ready for review and a separately authorized integration commit,
and ready for the verified local demonstration.** The assigned integration and
evaluation scope uses the team's completed training. No retraining is required
to hand off the three clearly identified systems. Publication/commit approval
and transfer of ignored model/data artifacts are still separate steps.

The full current suite passes **517 tests, zero failures/errors/skips**, with
32 existing warnings. Fresh QA verifies the recovered A/B fixed 26-row diagnostics,
the independent default demo, all 12 historical arrays and every keyed export,
and six participant-paired historical comparisons. Historical metrics below
come from saved arrays; full original populations were not neurally re-inferred.

## 1. Reviewed scope, architecture and responsibilities

Reviewed: the recovered integration/recovery reports, recovered-model guide,
M0â€“M5 reports, checklist, M6-A planning/preflight, current source and actual local
trained artifacts. Old milestone availability statements retain their original
dates; recovered-model documentation supersedes the earlier missing-weight
status. The synopsis did not override the actual implementation.

| System | Actual architecture/protocol | Trained outputs |
|---|---|---|
| A: original trained baseline | Fine-tuned standard ModernBERT-base; plain separators; final-SEP pooling; history five / 1,024 tokens | Choice only |
| B: original trained role-aware model | Fine-tuned ModernBERT-base; exactly six roles/current-decision pooling; history five / 1,024 tokens | Choice only |
| C: existing default integrated B demo | Separate frozen pretrained role-aware encoder; history two / 1,024 tokens | Choice, scalar immediate reward, supported confirmation/overconfidence classification and ordinal intensity |

The effective ModernBERT configuration has 22 layers, hidden width 768 and 12
attention heads. A has 50,368 tokenizer/embedding rows; B has 50,374 tokenizer
entries and 50,432 padded embedding rows. B's role IDs are 50,368â€“50,373.
No choice/reward/bias weights are transplanted between systems.

Person 1 supplies parsing/trial/split utilities; Person 2 supplies learned A/B
choice artifacts and rendering/pooling; Person 3 supplies the scalar reward,
feedback and behavioural baseline interfaces; Person 4 supplies supported
bias definitions, permitted assessment features and masked binary/ordinal heads;
Person 5 supplies the shared import, capability/provenance contracts, evaluation
and demonstration handoff. See `docs/FINAL_MODEL_CAPABILITIES.md` for the exact
model-specific output matrix and architecture diagram.

## 2. Real recovered-checkpoint rechecks

Fresh CPU QA reloaded both converted models through the strict existing loader.
All 138 original choice-state tensors per variant have matching dtype, shape
and raw bytes in the converted files. Original versus converted tokenizers match
on every sampled input; pooling/vocabulary identities, history, context length,
choice-only flags and zero auxiliary weights agree with the manifests. The
untrained auxiliary outputs are null in guarded exports. Cross-variant rejection
and save/reload contracts are included in the full test suite.

| Artifact | SHA-256 |
|---|---|
| Original A `best.pt` | `73d0728e338d1935fd6b6233ee2036a6cdde3bb8d5dfc3be636e4a4978132ce8` |
| Converted A `joint.pt` | `2846220a80e2fab7e9623985c6557cfa987f3483b6f0dff3cd52fccda4aeb404` |
| Original B `best.pt` | `dc8dcc26a06e2519959fa1c03df7f9350233c797db4f5bed3c15f97b4d25177f` |
| Converted B `joint.pt` | `585a5e81a597623be7df205ac8ffad45168030faeb51ca291e9b59e6efaa7aa0` |
| Independent default demo | `2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce` |

A's older `best (1).pt` is authenticated but excluded from primary A. Within-
experiment checkpoints are not substituted for zero-shot models. Current asset
locations/fingerprints are in `configs/person5/recovered_artifacts.json` and
`recovered_imports.json`. All learned choice parameters come from original
checkpoints. The pinned local architecture config resolves offline construction
without relaxing the existing logical-model-name/tokenizer/shape guards.

### Fixed sample versus full historical evaluation

Fresh inference covers exactly the previously fixed 26 rows per model: original
two-row diagnostic plus 24 deterministic additional rows, selected without
probability/outcome-based tuning. There are 25 experiment/participant units,
trial indices 0â€“74, and sampled token lengths 73â€“862. Exact IDs, input/token/
attention hashes and probabilities are retained in the local QA evidence.

| Fresh CPU FP32 check | A | B |
|---|---:|---:|
| Max difference from prior converted-model inference | 0 | 0 |
| Repeated 26-row inference | Exact | Exact |
| Original two-row max difference from saved arrays | 0.0001975894 | 0.0000928938 |
| Additional sample max difference from saved arrays | 0.0004742444 | 0.0007554591 |
| Additional sample mean absolute difference | 0.0000819624 | 0.0000801938 |
| Additional sample p99 absolute difference | 0.0004742303 | 0.0007554451 |

The original fixed limits remain unchanged: initial maximum .0002; additional
maximum .002, p99 .001, mean .0003; reload maximum .000001. All pass. Raw tensor
preservation, tokenizer checks and current repeated inference are exact; agreement
with saved original CUDA-era arrays is approximate. No full-population numerical
equivalence is claimed from a 26-row sample.

Earlier two-row CPU FP16 diagnostic evidence remains preserved: maximum differences
.0001732111 / .0000301003 for A/B. It was not rerun as a full precision study in
this QA. Notebook-recorded CUDA AMP/older libraries differ from current CPU FP32
(Python 3.13, Torch 2.15.0+cpu, Transformers 4.57.6). Original per-run environment/
upstream config provenance is incomplete; precision/backend differences are a
plausible contributor, not a uniquely proven explanation. No tolerance was
weakened and no test result selected new model settings.

## 3. Final historical comparison tables

The fresh restricted-data audit rechecks unique ordered IDs and original
participant folds, two sorted legal actions/label positions, input hashes,
array shapes/probability validity, checkpoint naming, and **all records** in each
of the 12 keyed exports. Results reconcile with committed CSVs. Original and
within-experiment scopes remain separate. No new labels, splits or training
population are constructed.

Accuracy below is a fraction; lower NLL and multiclass Brier are better.
Peterson validation is development data used for selection. All populations are
historically exposed; none is a newly reserved confirmatory holdout.

### Primary models: Peterson and zero-shot transfer

| Evaluation set | Model | Decisions | Participants | Accuracy | NLL | Brier |
|---|---|---:|---:|---:|---:|---:|
| peterson_test | A | 110,935 | 1,374 | 0.725497 | 0.531459 | 0.352722 |
| peterson_val | A | 109,575 | 1,373 | 0.723550 | 0.534223 | 0.354994 |
| ruggeri_test | A | 14,222 | 1,195 | 0.569892 | 0.666290 | 0.473952 |
| wulff_desc_test | A | 2,376 | 173 | 0.524832 | 0.684879 | 0.492052 |
| peterson_test | B | 110,935 | 1,374 | 0.724136 | 0.530228 | 0.353766 |
| peterson_val | B | 109,575 | 1,373 | 0.721816 | 0.532493 | 0.355726 |
| ruggeri_test | B | 14,222 | 1,195 | 0.555548 | 0.689781 | 0.496647 |
| wulff_desc_test | B | 2,376 | 173 | 0.557660 | 0.697348 | 0.498875 |

### Separate within-experiment models

| Evaluation set | Model | Decisions | Participants | Accuracy | NLL | Brier |
|---|---|---:|---:|---:|---:|---:|
| ruggeri_test | A | 14,222 | 1,195 | 0.674870 | 0.602269 | 0.413793 |
| ruggeri_test | B | 14,222 | 1,195 | 0.768528 | 0.487146 | 0.323706 |
| wulff_desc_test | A | 2,376 | 173 | 0.513047 | 0.693049 | 0.499901 |
| wulff_desc_test | B | 2,376 | 173 | 0.642256 | 0.623783 | 0.435143 |

### Paired uncertainty

The existing `compare_predictions` is reused with 1,000 participant-cluster
resamples, seed 42, common A/B targets and canonical input hashes. Intervals
apply to the **Bâˆ’A difference**, not each model's absolute metric. Resampling is
paired and trial-weighted after resampling experiment/participant units.

| Scope / evaluation set | Accuracy Bâˆ’A [95% CI] | NLL Bâˆ’A [95% CI] | Brier Bâˆ’A [95% CI] |
|---|---|---|---|
| primary / peterson_test | -0.001361 [-0.002451, -0.000125] | -0.001230 [-0.002197, -0.000283] | +0.001043 [+0.000475, +0.001617] |
| primary / peterson_val | -0.001734 [-0.002845, -0.000523] | -0.001730 [-0.002625, -0.000791] | +0.000732 [+0.000213, +0.001294] |
| primary / ruggeri_test | -0.014344 [-0.020235, -0.008654] | +0.023491 [+0.020740, +0.026534] | +0.022695 [+0.020053, +0.025564] |
| primary / wulff_desc_test | +0.032828 [+0.014878, +0.052148] | +0.012469 [+0.001512, +0.024751] | +0.006823 [-0.002689, +0.017083] |
| within_experiment / ruggeri_test | +0.093658 [+0.086690, +0.101111] | -0.115123 [-0.123104, -0.107289] | -0.090088 [-0.095866, -0.084162] |
| within_experiment / wulff_desc_test | +0.129209 [+0.090267, +0.164943] | -0.069265 [-0.095600, -0.042247] | -0.064759 [-0.086750, -0.042356] |

B has lower Peterson NLL but lower accuracy and worse Brier. On primary zero-shot
Ruggeri, A is better on all three recorded metrics. Primary zero-shot Wulff trades
better B accuracy against worse NLL; its Brier interval includes zero. Within-
experiment B results are stronger in these saved runs, but those models have
different training scope from zero-shot transfer. There is no universal B win.
These intervals are conditional historical-sample uncertainty, not training-seed
variation or a new test-selected research conclusion.

## 4. Reward, bias, feedback and behavioural status

M2/M3 integrate the original Person 3 scalar head/normalizer/masked loss and
Person 4 binary/ordinal heads, separate trial versus assessment targets,
train-only normalization, missing masks, supported bias semantics and capability
metadata. M4 verifies shared multi-task software contracts on tiny fixtures;
it does not establish a trained eight-profile research matrix. M5 verifies
declared feedback populations, controls, source joins and chronological baseline
contracts. Those implementations and reports are preserved.

The available **default demo**, not original A/B, has trained reward and supported
bias/intensity heads. Its exposed test cohort contains 167 rows / 95 participant
units, including 96 choice rows / 24 choice participants, 77 rewards, seven
confirmation and 64 overconfidence assessments. The following are preserved
packaged results, not newly inferred whole-cohort demo results in final QA:

| Demo endpoint | n | Recorded result |
|---|---:|---|
| Choice | 96 | Accuracy .604167; NLL .663004; multiclass Brier .468566 |
| Choice participant-bootstrap 95% intervals | 24 participants | Accuracy [.479167,.718750]; NLL [.589736,.732781]; Brier [.402037,.531995] |
| Immediate reward | 77 | MSE 313.180107; MAE 12.190498; RMSE 17.696895 derived from recorded MSE |
| Confirmation classification | 7 | Accuracy .857143; precision .857143; recall 1; Macro-F1 .461538; balanced accuracy .5; AUROC 0 |
| Confirmation intensity | 7 | MAE 1.142857; Pearson âˆ’.175035; Spearman âˆ’.075624 |
| Overconfidence classification | 64 | Accuracy .703125; precision .703125; recall 1; Macro-F1 .412844; balanced accuracy .5; AUROC .439766 |
| Overconfidence intensity | 64 | MAE 1.234375; Pearson .032885; Spearman .042179 |

These classification scores are majority-dominated/weak, not evidence of strong
bias discrimination. Confirmation validation is eight positives only. Intensity
is an ordinal 0â€“4 assessment, not a universal clinical score. Unsupported
anchoring/framing labels are absent/masked rather than invented negative examples.
Reward means immediate experienced reward, not a discounted return or a
counterfactual action value. Original A/B auxiliary heads remain untrained/null.

| Feedback/behaviour item | Status |
|---|---|
| Existing demo selected-target feedback cohort | 96 selected targets, 73 eligible pairs, 23 exclusions; 22 participants; base-2 micro JS .018117607, macro JS .018981498 |
| Legacy all-history mode | 1,607 eligible-pair cardinality; kept separate; no aggregate neural score substituted for the 73-pair result |
| Recovered history-five A/B masks | Three identical targets per model; earlier verified JS ranges A ~1.35e-6â€“4.78e-5, B ~8.25e-7â€“1.35e-4; small descriptive diagnostics only |
| Chronological baseline contracts | Full-history replay, train-only fitting, exact target IDs, pre-update probabilities and participant/task resets pass software regression |
| Original-population Q/RW | Missing complete unsampled training histories/current outcomes; no sampled-gap or demo-population substitute |
| Existing shared repeat baselines | Train-only original row fit; existing Laplace smoothing explicitly differs from notebook unsmoothed repeats |
| Demo source-error sensitivity | n=0 / insufficient source-forecast joins; no correlation claimed |
| Reversal adaptation | Missing verified reversal boundaries; unavailable |
| Non-choice clustered intervals / training-seed variation | Not provided by historical result artifacts; not fabricated |

Q and the implemented action-specific RW equation are the same chosen-action
update. Nonzero JS is not automatically desirable or causal. Full source/cohort
feedback CLI use must preserve the declared history/input protocol; the original
row adapter is used for recovered historical masks, not a history-two substitute.

## 5. Full regression and real-demo verification

| Check | Final result |
|---|---|
| Complete automated suite | **517 passed, 0 failed, 0 errors, 0 skipped, 0 deselected** |
| Warnings / runtime | 32 existing warnings; 357.98 seconds |
| Test assertion/source changes for final QA | None |
| Full-size training guard events | 0; no full-size training attempted |
| Non-CPU / oversized optimizer guard events | 0 |
| Actual trained-model QA optimization | None; pretrained/full-size parameters are inference/read only |
| A/B byte identity, tokenizer/pooling, strict reload, all 26 rows | Passed for both |
| Historical saved arrays / keyed exports | 12/12 fully aligned; six paired scopes recomputed |
| Existing real default demo | Fresh headless HTTP static/status, choice/reward, masking and both supported assessments pass; temporary server closed |

Your final-QA authorization permits existing tiny synthetic optimizer/backward
regressions. They were executed only in isolated new test outputs. The external
guard recorded 590 tiny-CPU step-wrapper entries (inherited optimizer wrappers
can nest, so this is not asserted as a unique update count or research budget).
It rejects non-CPU/large optimizer groups and entering training mode on full-size
ModernBERT. No substantive pretrained/model training, matrix run or production
dataset rebuilding was performed. No test was weakened to obtain passes.

The warnings concern intentionally insufficient bias-label fixtures and a
synthetic test splitter shuffling an ArrowStringArray. The production Person 1
split utility uses `pd.Series.sample`; actual immutable historical folds are
independently validated. Warnings are retained, not silenced. Tiny fixtures are
software-only, never substituted for the original A/B or demo weights.

The standalone `scripts/verify_demo.py` also exited successfully with
`Trained BiasFormer bundle verified. Ready to launch.` The fresh HTTP demo
check loads the existing bundle and validates its exact checkpoint,
frozen/history-two metadata and six trained tasks. Choice rows expose choice/reward
and unavailable bias slots; assessment rows expose only the applicable supported
bias/intensity, with null choice/reward. HTTP checks use a temporary local port,
preserving the default launcher/port behaviour. No fresh visual browser/mobile
inspection is claimed; prior browser evidence remains dated historical evidence.

## 6. Reproduction and Git-only boundaries

`docs/FINAL_INTEGRATION_GUIDE.md` contains required assets, exact commands and
expected outputs for demo verification, independent A/B loading and prediction,
historical metrics and all six paired comparisons, demo reward/assessment
inspection, feedback and chronological diagnostic modes, and complete tests.
`docs/FINAL_MODEL_CAPABILITIES.md` provides model-specific architecture/output
responsibilities and blocked metrics.

Git supplies source, tests, manifests and small documented structured checkpoints;
it does not supply original ModernBERT weights, participant arrays/data, source
ZIPs, virtual environments or local QA logs. Full real-data verification requires
the separately supplied assets. A Git-only checkout with missing assets must
report skips rather than invent equivalent data/models. The current final
changes are local/uncommitted until approval, so the existing remote M0â€“M5 commit
alone does not yet contain the new final files.

The README is changed only to correct its recommendation to run preparation on
a new checkout: actual `Prepare_BiasFormer.bat`/`setup_final_demo.py` can regenerate
data and train if the bundle is absent. The final handoff instead restores and
verifies existing artifacts. No public-demo code or default is changed.

## 7. Changed-file and artifact review since M0â€“M5

The proposed source commit contains **28 explicitly enumerated small files**.
M6-A files are historical disabled planning/preflight, not new training authority
or requirements to repeat completed teammate work. Recovery reports retain their
availability dates. The code integration and current manifests are distinct from
generated private inference/evaluation outputs.

| Group | Explicit reviewed path |
|---|---|
| Current status and artifact safety | `.gitignore` |
| Current status and artifact safety | `INTEGRATION_IMPLEMENTATION_CHECKLIST.md` |
| Current status and artifact safety | `README.md` |
| Recovered model integration, manifests and tests | `biasformer/historical_data.py` |
| Recovered model integration, manifests and tests | `biasformer/recovered.py` |
| Recovered model integration, manifests and tests | `configs/person5/recovered_artifacts.json` |
| Recovered model integration, manifests and tests | `configs/person5/recovered_imports.json` |
| Recovered model integration, manifests and tests | `docs/RECOVERED_CHOICE_MODELS.md` |
| Recovered model integration, manifests and tests | `reports/integration/RECOVERED_AB_INTEGRATION_REPORT.md` |
| Recovered model integration, manifests and tests | `tests/test_recovered_integration.py` |
| M6-A historical planning/preflight; disabled | `biasformer/pilot_preflight.py` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/A_choice.json` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/A_choice_bias.json` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/A_choice_reward.json` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/A_joint.json` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/B_choice.json` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/B_choice_bias.json` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/B_choice_reward.json` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/B_joint.json` |
| M6-A historical planning/preflight; disabled | `configs/person5/m6a/pilot_plan.json` |
| M6-A historical planning/preflight; disabled | `docs/M6A_EXECUTION_PLAN.md` |
| M6-A historical planning/preflight; disabled | `reports/integration/M6_PILOT_READINESS_REPORT.md` |
| M6-A historical planning/preflight; disabled | `tests/test_pilot_preflight.py` |
| Final QA and handoff documentation | `docs/FINAL_INTEGRATION_GUIDE.md` |
| Final QA and handoff documentation | `docs/FINAL_MODEL_CAPABILITIES.md` |
| Final QA and handoff documentation | `reports/integration/FINAL_INTEGRATION_QA_REPORT.md` |
| Recovery and handoff audit history | `reports/integration/TEAMMATE_HANDOFF_VERIFICATION_20261124.md` |
| Recovery and handoff audit history | `reports/integration/TEAMMATE_MODEL_RECOVERY_AUDIT.md` |

Excluded: `Files/`, `output/` (including original/extracted/converted weights,
participant JSONL, Parquet/ZIP/NumPy arrays, full keyed exports, diagnostics,
pytest fixtures/caches, logs), raw `data/psych101/`, `data/external/`, virtual
environments and bytecode. `.gitignore` already enforces these exclusions.
No large artifact is selected, and no original contributor implementation or
historical result/checkpoint is deleted.

Runtime paths in the new source/manifests are repository-relative. Historical
recovery reports intentionally quote teammate Windows storage locations as
evidence; they are not executable configuration or required current-machine
paths. Auto-generated hostnames, environment/disk inventories and machine-bound
logs remain ignored. The security review checks all proposed files and the
tracked diff for credential formats/private keys and literal secret assignments.
All 28 proposed paths passed: no credential-pattern matches, no file above 1 MiB,
no deletion or unresolved conflict, and no staged files. `git diff --check` passed.

## 8. Preservation and current repository state

Final QA fingerprints **341 pre-existing paths**, including the original handoff,
converted models, default demo, frozen data, original notebook/CSVs, accepted
milestone reports and current source. Only the explicitly authorized README
correction and checklist addition differ in that starting set: **339 of 341
paths are byte-identical; the other two are those authorized documents**. No
historical checkpoint, data, source, test, accepted report or result changed.
Exact hashes are recorded in `preservation_after.json`.

Local HEAD remains `f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6`; local main remains
`d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e`. Read-only `ls-remote` confirms those
same integration/main remote heads during QA. The Git index is empty. No branch
merge, stage, commit or push occurred.

New evidence is isolated under `output/integration/final_qa_20261124/`:
full test log/XML and scope guard counts; `three_systems.json`/fixed-26 exports;
fresh full keyed-array audit and six paired intervals; source before/after
fingerprints; explicit commit plan/security review. Earlier evidence is preserved.

## 9. Commit recommendation and remaining limits

**Recommend one normal integration commit on `person5-integration` after explicit
approval**, with message:

```text
feat: integrate recovered A/B choice models and finalize integration QA
```

The staging list above is exact: review those paths, then stage only those paths
after approval. Run `git diff --cached --check`, inspect staged size/security and
the complete staged diff, and create a new commit without amending teammate
history. No `git add .`, force push, merge into main or automatic training belongs
in this handoff. Before any separately approved push, fetch/recheck the remote
destination and stop if it diverged; use only a normal new/fast-forward push.
This report is a plan, not execution of any Git mutation.

Remaining optional/scientific limits: incomplete original upstream runtime/config
provenance; no full-population forward reproduction; no complete original training
histories for chronological Q/RW; insufficient demo source forecasts for prediction-
error sensitivity; no reversal annotations; weak/small confirmation evaluation;
no new seed-variation or eight-profile trained matrix. None creates an unavoidable
retraining requirement for the assigned integration/evaluation responsibility.

Hand off the reviewed source plus the separately identified trained artifact
inventory. Demonstrate original A/B choice comparison and the independent
multi-task B demo under their own names/populations. **Stop here and await
approval to commit the reviewed changes.**
