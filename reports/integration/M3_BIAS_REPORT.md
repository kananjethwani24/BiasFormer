# BiasFormer M3 cognitive-bias integration and CPU verification

Date: 23 November 2026 (Asia/Calcutta). Repository: `Sanidhyasharma03/Biasformer`.
Working branch: `person5-integration`; HEAD baseline `0851872108bd6ecd194c7a709f9079f5bbe0566f`.

**Scope:** M3 classification/intensity integration and CPU contract verification only. M0/M1/M2 are accepted. The repository implementation is authoritative; the synopsis is reference material. No full-size model training, GPU training, eight-profile matrix execution, branch merge or push is authorized or performed.

**Verification status:** 32 targeted M3 tests and 273 relevant regressions pass. **M3 is complete within its authorized CPU contract scope: 415 full-suite tests pass, the existing demo verifies, and historical artifacts are unchanged. Stopped before M4.**

## 1. Existing implementation reused

| Existing component | Reused contract |
|---|---|
| `biasformer/bias_heads.py::BiasHead` | Original four-output classification head and four ordinal-intensity heads over the shared representation. |
| `BiasClassificationHead` | Existing linear logits and sigmoid probabilities. |
| `BiasIntensityHead` | One latent score per bias plus monotonically decreasing threshold offsets; four cumulative logits define five levels 0-4. |
| `biasformer/bias_losses.py` | Original masked BCE and masked ordinal loss implementations, invoked individually by the shared objective to skip disabled/absent branches. No replacement scientific loss is introduced. |
| `biasformer/bias_schema.py` | Canonical names/order and five-level contract. |
| `biasformer/bias_intensity.py` | Existing bias-specific, a-priori intensity mappings; thresholds are unchanged. |
| `biasformer/bias_metrics.py` | Existing classification and ordinal metrics, valid-pair exclusions, minimum-sample warnings and single-class handling. |
| `biasformer/confirmation_features.py` | Original Garcia parts-2/3 and CPC18 no-feedback feature extractors; no learning-fit parameters or labels are added as inputs. |
| `biasformer/psych101_confirmation.py` | Existing complete-feedback learning-asymmetry label/assessability definition. Stored fits are checked, not refitted. |
| `biasformer/psych101_overconfidence.py` | Existing official-key-based overestimation definition and permitted grammar-answer input contract. No new answer key or labels are inferred. |
| `biasformer/psych101_anchoring.py` and Person 4 feasibility reports | Individual-release reliability gate and documented absence of usable individual anchoring/framing supervision. |
| Shared model/data/live and cached trainers | Existing A/B pooling, collators, save/load, participant examples and keyed exports; targeted fixes below. |

Original Person 4 head/loss/metric/schema/extractor/psych101/intensity source files remain unchanged. No standalone MLP weights were loaded into either ModernBERT variant and no parallel bias framework was created.

## 2. Supported targets and ordinal meanings

Canonical output order remains **anchoring, framing, confirmation, overconfidence**.

- **Confirmation:** supported only for assessable participant learning fits. Existing asymmetry is `A=(alpha_CON-alpha_DIS)/(alpha_CON+alpha_DIS)`, classification is `A>0`, with at least 40 feedback trials and learning likelihood-ratio p<.05. Real learning-asymmetry intensity boundaries remain **1e-9, 0.10, 0.30, 0.60**. These are distinct from the repository's other generic confirmation-effect scale.
- **Overconfidence:** supported for Jansen grammar participants with assessable official-key scores and post-test estimated number correct. Existing gap is `(post_estimate-actual_score)/20`; classification is `gap>0`, and intensity boundaries remain **1e-6, 0.10, 0.20, 0.35**.
- **Anchoring:** no released individual supervision in the inspected implementation/evidence. The existing reliability report has Spearman-Brown approximately -0.044, below its 0.5 individual-release gate. Population association is not an individual target.
- **Framing:** no verified individual supervision; no suitable equivalent-outcome frame contrast in the inspected sources.

All four output slots remain architecturally present. Unsupported individual targets stay null/masked, never negative examples. Shared-data validation rejects attempts to supervise unsupported slots. Intensity levels 0-4 do **not** imply equal measurement units or equal scientific meaning across biases. Tests explicitly check that the same numeric effect 0.4 maps to confirmation level 3 and overconfidence level 4 under their respective mappings.

## 3. Trial/participant boundaries and input cutoff

Choice/reward remain trial-level predictions. A trial row cannot carry participant bias targets. An assessment has a null trial ID, no action options, no completed-trial history, and no choice/reward target. One assessment cannot mix targets from different bias measurements. The existing sample-ID convention is preserved: JSON `[experiment, participant_string, "assessment"]`.

The assessment input whitelist remains `instruction`, `state`, `options`, `hist`, `h_used`, and only the permitted feature extractor populates the state. A participant's labels are never copied onto their choice trials. Classification and intensity have separate null masks: classification-only and intensity-only observations are both verified.

**Confirmation assessment cutoff:** retrospective participant assessment using other task phases. Garcia labels come from part-1 feedback learning; permitted inputs come from parts 2/3 after that phase. CPC18 inputs use no-feedback descriptions/choices while label fitting uses feedback trials. This is not a claim that later-phase observations are available before a part-1 choice.

**Overconfidence assessment cutoff:** permitted completed grammar answer selections, with self-reported estimates and score/gap columns excluded from the encoded state. Pre/post self-assessment, actual score, gap and labels are not inserted as explicit input fields. **The grammar answers determine the actual-score component of this target; they are explicitly permitted by the existing task contract. This does not establish statistical independence of inputs and target, or a pre-decision cognitive-bias forecast.** The official key/score computation was not redefined here.

Assessments remain retrospective rather than online choice predictions. The accepted M0/M1 raw current/future mutation checks still pass; assessment data is not inserted into pre-decision choice inputs.

## 4. Real-data input, label and provenance audit

All **426** frozen participant assessments were rebuilt in memory from existing permitted sources and matched **exactly** to their stored canonical records, including IDs, state text, labels, levels and masks. No labels, split assignments or frozen JSONLs were rewritten. The 576 choice records retain no bias classification/intensity targets.

| Split | Confirmation classification | Confirmation intensity | Overconfidence classification | Overconfidence intensity |
|---|---|---|---|---|
| train | 27 (23 positive) | 27 | 256 (168 positive) | 256 |
| val | 8 (8 positive) | 8 | 64 (42 positive) | 64 |
| test | 7 (6 positive) | 7 | 64 (45 positive) | 64 |

Anchoring and framing have zero classification/intensity targets in every split. The 42 confirmation and 384 overconfidence assessments are separate participant records. Their IDs resolve to the correct experiment/participant and preserved participant split.

Confirmation stored fits were checked against the recorded alpha ratio, positive-asymmetry label, feedback-count/likelihood-ratio assessability gate and original intensity mapping. Overconfidence targets were checked against the existing post-estimate/actual-score gap, labels and intensity mapping. This verifies stored source/target consistency; it does not refit the confirmation model or repeat the earlier official answer-key validation study.

Every permitted confirmation input was regenerated by the original feature extractor. Every overconfidence assessment was regenerated from the 20 allowed answer positions. Mutating post-estimate/score/gap/label columns leaves those assessment inputs unchanged. Mutating target arrays also leaves both tokenizations unchanged. Duplicate participant input records fail explicitly; the existing confirmation segment guard rejects complete-feedback label trials in the protected feature segment.

Reverified source SHA-256 values:

- Raw Psych-101 prompts: `7a370a94084acd6f73f20d6559214683cfadcab8a1f69e369df285ba75ccef01`.
- Jansen participant table: `52b400f05364d66e27b63c814c714b637fa9f0e8f1f996175ebd98c948fc8c56`.
- Existing selected confirmation fits: `48722a6815b701b5bdcdad8510247e4fbf38f5beb5618d3af09479932d8a8075`.

The split manifest and accepted M0/M1 cohort/fixture/matrix remain the original frozen files. As in M2, this is the existing exposed local cohort, not authenticated recovery of the unavailable original Person 2 training population.

## 5. Model A compatibility

Model A retains `cognitive=false`, the authentic 50,368-token tokenizer without cognitive-role additions, 50,368 embedding rows and final closing-SEP pooling. Independent random hidden-32 fixtures connect to the original Person 4 heads, and full-size CPU inference with the existing pretrained base produces:

- Shared representation `(2,768)`.
- Classification logits/probabilities `(2,4)`.
- Ordinal logits `(2,4,4)` and predicted levels `(2,4)`.

The full-size A prediction heads remain **untrained**, and `trained_tasks=[]`. Outputs are software compatibility evidence only, never trained-A bias-discrimination results. No A performance claim or full-size training is made.

## 6. Model B compatibility

Model B retains `cognitive=true`, exactly six cognitive-role specials at IDs 50368-50373, authentic tokenizer length 50,374, resized 50,432 embedding rows and exactly-one-current-decision-marker pooling.

The existing demo checkpoint is loaded only with its actual saved history-two, 1,024-token frozen-encoder configuration. It produces the same full-size output dimensions as A on the same two assessment IDs (Garcia exp1 participant 16; Jansen participant 772). Its existing trained capabilities include confirmation/overconfidence classification and intensity, choice and reward; unsupported biases remain unavailable.

Checkpoint SHA-256: `2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce`. Its weights, metadata and tokenizer files were not rewritten. It is not relabeled as the missing original Person 2 fine-tuned checkpoint.

## 7. Loss, masks and gradient routing

Parameterized A/B tests cover classification-only, intensity-only, both enabled, both disabled and completely missing bias targets. Separate classification-only/intensity-only participant observations verify independent masks. Masked losses use the original Person 4 functions; the shared total includes only enabled branches with valid supervision.

Finite sigmoid probabilities lie in [0,1]. Ordinal cumulative probabilities are nonincreasing across thresholds, predictions remain integer levels 0-4, and output ordering remains canonical. Loss arithmetic matches the declared weighted sum.

Bias-only backward checks route nonzero gradients to the relevant head, pooled representation and shared encoder. They do not route bias-only gradients into choice or reward heads. Missing/disabled branches have no gradient tensor, while unsupported/masked rows of an active head have zero gradients. These gradient checks use random tiny encoders and safe fixtures only; no full-size backward or optimizer training is performed.

## 8. Optimizer immutability and necessary shared-contract changes

Zero gradients alone are insufficient to prevent AdamW weight decay on unsupported rows within a shared tensor. The shared trainers now call a small optimizer-step wrapper that restores inactive bias-parameter rows and clears their matching momentum state. The active rows retain their normal update. Tests verify this for classification weights/biases, intensity latent weights and ordinal threshold parameters, including a two-step confirmation-to-overconfidence switch with existing optimizer state.

Entire disabled/all-missing classification or intensity branches are skipped in the shared objective, leaving gradients absent. The original standalone Person 4 loss behavior is preserved; the shared wrapper controls enabled-task routing and immutability. Neither choice nor reward objective arithmetic/normalization is changed by M3.

One accepted M1 test assertion was updated: it previously indexed a gradient tensor unconditionally even when a head was disabled. It now accepts either absent gradients or zero masked gradients. This is the documented assertion change required by the stronger decay-safe contract, not removal of its checks. The two original assertions can be reconstructed byte-for-byte from the new assertion block; the preservation evidence verifies that this is the only accepted-test edit.

## 9. Enabled-only sampling and trained-capability provenance

The cached sampler no longer assigns every assessment to a fixed group regardless of objective state. It balances the existing choice group and each assessment-bias group that has at least one enabled valid target. Rows with no enabled valid targets receive weight zero. The number of draws is the eligible-row count, preserving that budget when inactive assessments are excluded. Repeated draws remain repeated observations, not additional participants. With no eligible targets the sampler fails explicitly.

Classification and intensity supervision are checked separately. In both shared trainers, **bias/intensity trained flags are added only after an actual optimized batch with the corresponding valid target**. Presence of labels in the dataset is no longer sufficient. A controlled stochastic-draw test deliberately skips all eligible assessments and confirms that the checkpoint remains choice-only. Cached best-checkpoint task flags are captured with its selected weights, rather than taken from a later epoch. Valid prior trained flags are preserved when continuing with disabled objectives.

New saves explicitly record four distinct concepts per bias:

1. Architecture presence (all four slots).
2. Available individual supervision support (confirmation/overconfidence only).
3. Globally enabled classification/intensity objectives for this run.
4. Classification/intensity capability actually recorded as trained in the checkpoint.

An enabled global loss weight does not create supervision for an unsupported slot. New `bias_capabilities` metadata accompanies existing `trained_tasks`, canonical names, config, variant identity and external source provenance. Legacy B metadata remains unchanged; its existing trained-task list is used.

## 10. Save/reload, evaluation and status

Independent tiny A/B checkpoint directories preserve head parameters, levels, normalizer/reward state, vocabulary/pooling identity, enabled settings and trained-task lists. Reloaded keyed predictions match the selected in-memory weights exactly. Prior capability preservation and disabled-head weight equality are checked. These are explicitly labeled tiny software checkpoints, not research-trained models.

The original metric interfaces accept both full-size variant outputs and canonical masks. A one-example-per-bias interface probe returns `n_valid=1` with an insufficient-sample warning; no discrimination score is promoted from that probe. Existing single-class handling remains: AUROC and balanced accuracy are unavailable for a one-class evaluation target. Classification and intensity metrics use their own valid samples and meanings.

Confirmation validation in the actual cohort is **8/8 positive**, and test has only seven labels (six positive). It cannot establish strong discrimination, robust calibration or superiority. No new bias-performance table, significance claim or final-model-completion claim is produced by M3.

## 11. Real evidence versus software-only evidence

**Real-data checks:** complete frozen assessment reconstruction; original source/target definition checks; source fingerprints and participant folds; permitted-input exclusions; counts/masks; same-ID full-size A/B forward inference with explicit checkpoint status; metric interface/insufficiency handling.

**Software-only checks:** random hidden-32 encoder gradients; isolated objective modes; synthetic classification-only and intensity-only assessments; optimizer decay/momentum immutability; tiny one-epoch frozen-encoder trainer checks; sampler omission control; checkpoint roundtrips and prior-capability retention. These tests are not execution of the eight-profile experiment matrix, fine-tuning of full-size variants or new cognitive-bias label generation.

## 12. Test counts and verification history

| Verification | Passed | Failures/errors | Skipped |
|---|---|---|---|
| Final focused M3 suite | 32 | 0 | 0 |
| Person 4/bias + M0/M1 + M2 + shared/demo regressions | 273 | 0 | 0 |
| Full automated suite | 415 | 0 | 0 |
| Existing demo bundle/live HTTP | Passed | 0 | n/a |
| Protected files and refs | Passed (documented assertion exception) | 0 unexpected changes | n/a |

The first 30-case attempt had **28 passes and two test assertion failures** because the interface probe expected `n` while the existing Person 4 metric API uses `n_valid` for supported labels. The assertion was corrected to check `n_valid` and the intended insufficient-sample warning; production metrics were not changed. The next 30 cases passed. Two explicit eligible-but-unsampled capability cases were then added, and the final **32-case suite passed**. All attempt logs remain separate; nothing was overwritten.

Regression run: 273 passed, 19 existing warnings, 142.94 seconds. Final targeted run: 32 passed, no skips, 66.63 seconds. The full suite passed all 415 tests in 186.41 seconds with 32 warnings from existing pandas/deprecation/insufficient-metric fixtures. There were no failures, errors or skips. It includes the prior 383 cases plus 32 M3 cases. Runtime: Python 3.13.0, PyTorch 2.15.0, Transformers 4.57.6, CPU/offline; shared architecture checks use two torch threads.

## 13. Output artifacts and exact M3 file changes

All new verification output is under `output/integration/m3_bias_20261123/`, a new Git-ignored directory. It contains:

- `targeted.txt/.xml`, `targeted/bias_evidence.json`: initial 28-pass/two-failure attempt.
- `targeted_verified.txt/.xml`, `verified/bias_evidence.json`: passing 30-case intermediate run.
- `final_targeted.txt/.xml`, `final_targeted/bias_evidence.json`: final 32-case suite and detailed real/source/gradient/sampler/identity evidence.
- `regressions.txt/.xml`: 273 passing relevant regressions.
- `full_suite.txt/.xml`: final full-suite results.
- `demo_verification.txt`: existing bundle verification.
- `preservation_before.json`, `preservation_after.json`: refs, protected hashes, documented test-assertion exception, environment and live HTTP result.
- New temporary fixture directories for these runs only. No historical directory was reused.

Exact M3 changes relative to the accepted M2 working state:

| File | Change |
|---|---|
| `biasformer/joint_model.py` | Route enabled/valid classification and ordinal components through original losses; add explicit bias capability metadata to new saves. |
| `biasformer/joint_data.py` | Enforce trial/assessment/unsupported-target boundaries and reject duplicate participant input sources. |
| `biasformer/joint_training.py` | Track bias supervision after actual batch updates; protect inactive bias-parameter rows from optimizer decay/momentum. |
| `biasformer/cached_training.py` | Enabled-valid sampling; separate actual classification/intensity capabilities; preserve prior flags and associate best flags with best weights; reuse protected optimizer step. |
| `tests/test_bias_integration.py` | New 32-case A/B CPU, real-data and software-only M3 suite, reusing accepted M1 fixtures/factory. |
| `tests/test_two_variant_contract.py` | Minimal disabled-gradient assertion update described above. |
| `INTEGRATION_IMPLEMENTATION_CHECKLIST.md` | Record M0/M1/M2 acceptance, M3 completion and M4 stop gate. |
| `reports/integration/M3_BIAS_REPORT.md` | This report. |

Accepted M0/M1/M2 source changes remain uncommitted from earlier turns; a raw diff against HEAD includes those earlier changes as well. The table isolates M3. `biasformer/integrate.py` and the M2 reward tests were not edited for M3. Original contributor implementations, frozen matrix, participant splits, historical results and checkpoints remain preserved. No files were staged or committed.

## 14. Demo and historical preservation

The existing `scripts/verify_demo.py` completed successfully: “Trained BiasFormer bundle verified. Ready to launch.” The running demo returned HTTP 200 and its BiasFormer page. No demo source, manifest, examples, results, weights or configuration was changed.

Of 31 pre-M3 protected fingerprints, **30 files remain byte-identical**. The sole difference is the explicitly documented M1 gradient assertion; reconstructing its original assertion block reproduces the exact pre-M3 file SHA-256, verifying that no unrelated edit was made to that test. Historical artifact changes: **none**.

Preserved files include both B checkpoint copies, pretrained base weights, frozen split JSONLs and manifests/histories, the original notebook/result CSVs, accepted matrix and real fixture, accepted M0/M1/M2 reports, M2 tests, Person 2 extraction, Person 3 reward implementations, Person 4 heads/losses/metrics/schema/extractors/psych101/intensity source and public demo server. Raw prompt and Jansen source fingerprints were separately reverified during the complete assessment audit.

HEAD remains `0851872108bd6ecd194c7a709f9079f5bbe0566f`; local `main` remains `d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e`; working branch remains `person5-integration`. No commit, staging, merge or push occurred. All new checkpoint artifacts are explicitly tiny software fixtures in new output/temporary directories.

The explicit exception to source-test preservation is the small accepted M1 assertion update documented in section 8. The original test content is reconstructed and hashed against the pre-M3 fingerprint to rule out unrelated test changes. No historical artifact is part of that exception.

Exposure supplement: M3 re-inspected the already exposed frozen demo cohort for assessment consistency and reused its permitted real examples. This is additional development exposure, recorded here without modifying the accepted M0/M1 matrix/exposure ledger. It creates no fresh confirmatory evidence.

## 15. Remaining issues before M4

The missing original trained A/B checkpoints, original split archives and separate prior Person 5 workspace remain unavailable. Full-size A is still an untrained-head fixture; no trained A/B scientific comparison exists. The frozen small and single-class confirmation validation cohort remains inadequate for strong discrimination claims. A future cohort needs prospectively documented supervision, input cutoffs, label validity and exposure status; M3 does not resolve that scientific limitation.

M3 fixes the previously identified shared bias/intensity capability/sampling defects. It does not establish a final multi-task training protocol, fair full-run sampling budget, common validation selection decision, new full-data population identity or measured training-compute plan. Existing feedback target/pair-cohort drift, chronological-baseline replay and insufficient adjacent prediction-error joins remain later work. No optional recurrent-memory extension is implemented.

## 16. Recommended next milestone and stop

Recommend **M4 shared multi-task objective and artifact contract verification on CPU only**, after separate authorization: verify accepted choice/reward/bias components together on identical A/B samples, objective weights and masks, task-aware sampling, per-task supervision counts, normalization, validation-selection policy and complete checkpoint/export provenance. Use existing code and tiny software fixtures; resolve remaining protocol choices explicitly before any pilot/full run. Do not interpret this recommendation as approval to execute the matrix or train full-size models.

M4 and later milestones have not been started. **Stopped after M3. Awaiting further authorization before M4.**
