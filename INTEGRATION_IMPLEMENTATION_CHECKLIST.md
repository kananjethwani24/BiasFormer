# BiasFormer implementation checklist

Current baseline: `person5-integration` at `f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6`, saved and verified on GitHub. M0–M5 are accepted. On 23 November 2026 the user authorized M6-A pilot-readiness preparation and CPU preflight only. M6-B training, M7, GPU runs and the research matrix remain unauthorized. The implementation is authoritative; the synopsis is reference material only. The M6-A recipe is proposed and pending final approval. Historical milestone sections below retain their original execution scope.

## Approval gate

- [x] M0–M5 accepted, committed and pushed; remote SHA verified before M6-A.
- [x] Keep `main`, existing branches, notebook, checkpoints and historical results unchanged; verify preservation hashes.
- [x] Preservation commit/push separately authorized and completed; no M6 commit, push, merge, GPU or research training.
- [x] Store M0/M1 verification in new `output/integration/m0_m1_20261123/`.

## Provenance and handoffs

- [ ] Obtain Person 2's A/B `best.pt`, tokenizers, histories, pilot reports, row-aligned predictions, exact configs and base revision.
- [ ] Obtain original split ZIP/Parquet fingerprints, manifest and sampled participant/trial IDs.
- [x] Record the separate prior `person5/` workspace unavailable; preserve the audit overlap map.
- [ ] Document an explicitly approved GitHub-based training recipe before future training; keep synopsis settings as reference only. Preserve the accepted M0/M1 matrix unchanged.
- [x] Lock existing M1 split/file hashes, ordered sample IDs and exposure ledger in the matrix; scored feedback-pair reconciliation remains a later milestone.

## Model A and Model B contract

- [x] Reuse the shared implementation; verify independent models and separate checkpoint paths.
- [x] Verify A: `cognitive=false`, plain separators, final `[SEP]` pooling, no role-special additions.
- [x] Verify B: `cognitive=true`, exactly six implemented role specials and current-marker pooling.
- [x] Keep `[AI_ADVICE]` / `[INITIAL_BELIEF]` unsupported.
- [x] Verify isolated common-head initialization, independent storage and locked M1 row order; define matched seed/sampler policy. Future training sampler execution remains unverified.
- [x] Audit both tokenizers on all 1,002 frozen real rows; no exclusions or truncation.
- [x] Verify current/future mutation invariance for three deterministic real target histories in both variants, with past-feedback positive controls; this is not a full-corpus timing proof.
- [x] Verify sorted legal actions, `(N,2)` finite normalized outputs and rejection of unsupported/duplicate action counts.
- [x] Parameterize mask, gradient, identity, reload and cross-variant/tampered-tokenizer rejection checks across A/B. Gradients use tiny safe fixtures only.
- [x] Label A fixtures untrained and software-only; no performance metrics computed.

## Existing-module integration

- [x] M2 verifies trial-level choice/reward views and separate participant assessments without reward supervision.
- [x] M2 reuses Person 3 scalar reward head, normalization, audited adapters and masked Huber/MSE losses.
- [x] M5 reuses existing Person 3 pair validation, deterministic controls and base-2 JS evaluation; no new feedback-training objective is enabled.
- [x] M3 reuses Person 4 heads, masked BCE/ordinal losses, per-bias thresholds and permitted input extractors; original contributor implementations remain unchanged.
- [x] M3 retains anchoring/framing as unsupported individual targets and rejects their supervision; no standalone MLP weights are transferred.
- [x] M2 verifies reward capability metadata; disabled/no-target reward objectives preserve head weights and normalization.
- [x] M3 corrects separate bias/intensity capability tracking based on actual supervised batches and enables sampling only for valid, enabled objectives. Full ablation runs remain unauthorized.
- [ ] Freeze one selection criterion, optimizer, schedule, accumulation and training budget per declared comparison.

## Eight-profile experiment matrix

- [x] Define A choice-only / B choice-only; training not executed.
- [x] Define A choice+reward / B choice+reward; training not executed.
- [x] Define A choice+supported bias tasks / B choice+supported bias tasks; training not executed.
- [x] Define A joint / B joint; training not executed.
- [x] Keep feedback training weight zero in all eight proposed configurations.
- [ ] Complete a matched small pilot and all gates before requesting full training authorization.
- [ ] Run matched seeds; authenticate every comparison's inputs, labels, folds and checkpoint provenance.

## Evaluation and handoff

- [ ] Report Accuracy/NLL/multiclass Brier, reward errors, per-bias precision/recall/Macro-F1 and intensity metrics.
- [x] M5 adds explicit chronological baseline replay of complete histories, train-only fitting and exact scored target IDs; retains separately named legacy sampled mode.
- [x] M5 freezes the selected 73-pair cohort and source/input fingerprints; new shared and Person 3 CLI paths accept the same pairs; historical all-history mode stays separate.
- [x] Export keyed, original-unit source-trial reward prediction errors (observed minus predicted) with variant and artifact provenance.
- [ ] Score/reconcile sufficient adjacent-trial joins before any later prediction-error sensitivity analysis; retain insufficiency until then.
- [x] M5 verifies positive-reward semantic stay, negative-reward shift, zero/missing exclusions and source adjacency; reversal adaptation remains unavailable without annotations.
- [ ] Extend clustered uncertainty to declared non-choice endpoints and distinguish it from seed variation.
- [ ] Do not treat the exposed demo cohort as fresh confirmatory evidence after tuning.
- [ ] Add A/B demo selection only when independent, correctly identified checkpoints exist.
- [ ] Review context retention before deciding whether optional RMT is needed.
- [ ] Publish no improvement or completion claim unsupported by the verified experiment artifacts.

## M2 reward integration and verification

- [x] Verify independent A/B shared representations connect to the existing scalar immediate-reward head.
- [x] Audit all frozen real reward targets against keyed source feedback and the corresponding selected action.
- [x] Mask empty feedback; provide explicit strict rejection for unsupported nonempty reward formats while preserving choice-only preparation compatibility.
- [x] Fit normalization only on eligible training rewards and preserve saved normalization when reward is disabled or unavailable.
- [x] Verify original-unit reconstruction, prediction-error sign, missing-target exclusion and unchanged choice labels/action order.
- [x] Verify reward-only gradients and protect disabled/all-missing reward heads from AdamW decay.
- [x] Verify both trainers' reward task metadata and source/checkpoint provenance on tiny software fixtures.
- [x] Verify checkpoint reload, exact reward parameters/statistics and explicit failure for invalid saved scale.
- [x] Check full-size A with untrained heads and existing frozen B with its saved history-two configuration; publish no A performance claim.
- [x] Record 25 targeted, 125 relevant regression and 383 full-suite passes, with no failures/skips; existing demo verification and all 20 protected-file hashes pass.

## M3 cognitive-bias integration and verification

- [x] Reuse canonical order: anchoring, framing, confirmation, overconfidence; preserve ordinal levels 0-4 and distinct bias-specific meanings.
- [x] Verify independent A/B four-slot classification and `(N,4,4)` ordinal outputs with authentic tokenizers and original pooling.
- [x] Enforce separate participant assessments; reject trial-row bias targets, unsupported slots and mixed-measurement targets.
- [x] Rebuild all 426 frozen real assessments from permitted sources and match saved target definitions/IDs; do not create labels or change splits.
- [x] Verify separate classification/intensity masks, label mutation invariance and excluded self-report/score fields.
- [x] Verify enabled-only loss routing and gradients; protect disabled heads and masked parameter rows against AdamW decay and stale momentum.
- [x] Verify cached enabled-task sampling and actual-supervision capability metadata; preserve valid prior capabilities.
- [x] Distinguish architecture presence, enabled objectives, actual supervision and saved trained flags.
- [x] Report confirmation validation as single-class (8/8 positive), not evidence of discrimination.
- [x] Record 32 M3 targeted, 273 relevant regression and 415 full-suite passes; no failures/errors/skips. Existing demo verifies; 30 protected files unchanged and the sole earlier-test assertion update is explicitly reconstructed/verified.

## M4 shared multi-task objective and artifact contracts

- [x] Verify all eight A/B objective-profile software contracts on identical real input IDs/actions and tiny independent models; feedback weight stays zero.
- [x] Verify weighted loss arithmetic, independent masks, masked placeholder exclusion and equality of combined shared-encoder gradients to weighted component gradients.
- [x] Verify live versus cached objective/output semantics with deterministic pooled representations.
- [x] Protect inactive choice/reward heads and masked bias rows against AdamW decay/momentum; preserve prior trained capabilities.
- [x] Mark every new capability only after actual supervised optimizer updates, including choice/reward; omit unsampled tasks.
- [x] Count eligible records, optimized draws, unique samples, unique participants and updates separately.
- [x] Exclude inactive live-training records; preserve/document uniform live versus group-balanced cached sampling.
- [x] Record actual canonical data hashes, declared source/split provenance, config, seed, objective weights, normalization and selection settings in new software checkpoints.
- [x] Verify independent checkpoint reloads and reject cross-variant imports, stale ordered-data/tokenizer caches and overwrite of existing runs.
- [x] Export explicit choice/reward/classification/intensity masks and trained/untrained/unsupported status; retain original-unit reward errors.
- [x] Document current validation differences and a separate unresolved training-readiness decision table; do not choose a final recipe.
- [x] Record 32 M4 targeted tests, 77 accepted-milestone regressions and 447 full-suite passes; no failures/errors/skips. Existing demo verifies; all 33 protected fingerprints and Git refs remain unchanged.

## M5 feedback and behavioural evaluation contracts

- [x] Fingerprint 96 selected targets, 73 eligible masking pairs and 23 explicit exclusions; preserve historical 73-pair results.
- [x] Separate selected-target mode from legacy all-history mode (1,607 eligible pairs); do not merge their aggregates.
- [x] Record source/target IDs, original/modified canonical inputs and histories, sorted actions, intervention positions and split/source provenance.
- [x] Verify identical A/B pairs, numeric-span-only intervention, token visibility, current/future exclusion and deterministic repeated-input controls.
- [x] Reject duplicate/mismatched/missing pairs, changed source/split/input/action provenance and invalid probability distributions.
- [x] Verify base-2 JS limits and signed modified-minus-original probability changes; no unjustified directional or causal claim.
- [x] Validate chronological Q/RW, repeat-key/option and reward-sign WSLS contracts; Q and RW remain one shared chosen-action update.
- [x] Verify exact source/adjacent-target joins and missing source prediction-error handling; historical source-error joins remain n=0 and insufficient.
- [x] Keep reversal metrics unavailable without verified annotations and keep untrained A software outputs labeled.
- [x] Preserve public demo defaults and the historical feedback feature cache; new M5 evaluation recomputes fresh aligned predictions.
- [x] Record 22 M5 targeted, 214 Person 3/M0-M4 regression and 469 full-suite passes; zero failures/errors/skips. Existing demo verifies. All historical artifacts are unchanged; the only protected-source exception is the reconstructed/verified two-line CLI overwrite guard.

**Historical M5 stopping point:** M5 completed its CPU evaluation-contract scope before the separately authorized preservation and M6-A tasks. See `reports/integration/M5_FEEDBACK_REPORT.md`.

## M6-A pilot-readiness preparation

- [x] Verify local and remote preservation commit `f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6`; keep `main` unchanged.
- [x] Inspect live/cached trainer differences, accepted matrix, source provenance, checkpoints and host hardware.
- [x] Prepare eight independent A/B configuration proposals and one exact cached-CPU recipe; feedback stays zero and training authorization false.
- [x] Explicitly propose history two for the exposed first pilot; preserve the original history-five matrix unchanged.
- [x] Add read-only CPU preflight with unconditional train-mode rejection, strict output safety, source joins, split/hash/ID checks and normalization preview.
- [x] Record shared A/B inputs, tokenizers, lengths, masks, assessment coverage and immutable manifest evidence without constructing a new dataset.
- [x] Provide staged commands, resource estimates, minimum supervision gates, evaluation and no-resume policy in `docs/M6A_EXECUTION_PLAN.md`.
- [x] Pass 25 M6-A targeted tests and 494 full-suite tests (including 131 M0–M5 focused cases), with zero failures/errors/skips; demo verifies, all 214 non-checklist start fingerprints and both Git remote refs are preserved.
- [ ] Obtain approval of the exact frozen-encoder recipe, history-two exposed development cohort and target compute host.
- [ ] Approve and review M6-B selected-run dispatch, request pinning and a measured CPU encoding/head-epoch resource pilot.
- [ ] Resolve confirmation coverage failures before research bias/joint pilots; no relabeling or silent task removal.
- [ ] Obtain original A/B handoffs or approve matched new reproduction; identify an eligible future evaluation population.
- [ ] Authorize any dataset derivation, real training, benchmark, GPU work or full experiment matrix separately.

**Current stopping point:** M6-A preparation only. See `reports/integration/M6_PILOT_READINESS_REPORT.md` for verification results. No M6-B training, research matrix, GPU experiment, M6 commit or push is authorized or performed.

## Recovered trained A/B integration — 24 November 2026

This separately authorized section supersedes earlier missing-checkpoint/current-stopping labels for current availability. M6-A proposals remain preserved and pending; no M6-B training is activated.

- [x] Authenticate original A/B primary and older-A fingerprints, all immutable handoff files, saved tokenizers and restricted audited-row loading.
- [x] Reuse unchanged `import_person2` and shared rendering/pooling; resolve the local architecture path through a hashed config without relaxing logical model-name/vocabulary/shape guards.
- [x] Save independent history-five/1,024-token A/B shared checkpoints into new directories; preserve all original learned choice tensors bit-identically.
- [x] Verify converted reload, original/converted tokenization on all 26 sample rows and the existing keyed prediction route.
- [x] Preserve choice-only trained flags; disable/suppress untrained reward, classification, intensity and feedback slots; keep the existing multi-task B demo separate.
- [x] Reproduce the original two-row diagnostic and 24 deterministic stratified additional rows with fixed predeclared tolerances and exact repeated inference.
- [x] Record CPU FP32 versus saved-array discrepancies, bounded two-row CPU FP16 probes, token/input hashes, runtime and working-set observations without claiming full-population forward reproduction.
- [x] Re-evaluate all 12 saved arrays and reconcile committed CSVs; export keyed historical predictions with legal actions and input/source hashes.
- [x] Compare primary Peterson test predictions on 110,935 decisions / 1,374 participants using 1,000 paired participant-cluster bootstrap resamples.
- [x] Evaluate three shared historical masking targets per model with existing Person 3 adapters/metrics; retain limited descriptive meaning.
- [x] Reuse train-only uniform/repeat baselines and reward-sign behaviour; explicitly refuse full chronological Q/RW claims without complete original training histories.
- [x] Pass 23 focused CPU tests and 106 inference-only regression cases (8 gradient cases deselected); guards execute zero optimizer/backward calls.
- [x] Keep weights/participant ZIPs outside Git; add small original/converted manifests and current documentation.
- [x] Pass original-byte/dtype/shape checks for all 138 choice tensors per model; verify the existing trained demo; preserve all 51 handoff files and 235 other start fingerprints.
- [ ] Obtain original upstream config/revision and complete source histories if exact original-runtime reproduction or full chronological baselines are required.

**Current stopping point:** recovered trained-choice integration/evaluation only. See `reports/integration/RECOVERED_AB_INTEGRATION_REPORT.md`. No retraining, GPU job, matrix run, merge, commit or push.

## Final integration QA and submission readiness — 24 November 2026

The assigned integration scope reuses recovered teammate training; M6-A training proposals are historical/disabled and are not prerequisites for this handoff.

- [x] Audit three separate systems: original trained history-five choice A/B and the independent frozen history-two multi-task B demo.
- [x] Recheck all 138 original/converted choice tensors per model byte-for-byte, saved tokenizer/pooling, hashes and strict reload.
- [x] Re-run the unchanged fixed 26-row FP32 diagnostics for both A/B with exact repeats and zero difference from prior converted-model inference; suppress untrained auxiliary outputs.
- [x] Freshly validate all 12 saved arrays and every keyed export; recompute six scope-separated participant-paired comparisons without full-population neural inference.
- [x] Run the complete authorized deterministic CPU suite: 517 passed, zero failures/errors/skips, 32 existing warnings; tiny software optimizer/backward tests only, with full-size/non-CPU optimization guards.
- [x] Verify real default demo status/static/prediction HTTP routes, reward, eligible masking and both supported assessments on a temporary local server; close it afterward without changing defaults.
- [x] Document capabilities, historical exposure, supported/unsupported tasks, source-forecast/history limits and reproducible commands with required assets.
- [x] Prepare an explicit 28-file source staging/commit plan; exclude all large/private artifacts and retain historical planning/audit records.
- [x] Correct the README preparation recommendation because it can rebuild/train; direct the final handoff to supplied artifacts and verification.
- [ ] Obtain separate approval before staging, committing or pushing the reviewed changes.

**Current stopping point:** final integration QA complete within the documented evidence and limitations. See `reports/integration/FINAL_INTEGRATION_QA_REPORT.md`, `docs/FINAL_INTEGRATION_GUIDE.md` and `docs/FINAL_MODEL_CAPABILITIES.md`. No actual pretrained/full-size retraining, GPU job, new labels/dataset rebuild, merge, stage, commit or push.
