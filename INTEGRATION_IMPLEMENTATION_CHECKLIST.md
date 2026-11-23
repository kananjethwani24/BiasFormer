# BiasFormer implementation checklist

Audit baseline: local `person5-integration` at `0851872108bd6ecd194c7a709f9079f5bbe0566f`, 23 November 2026. M0/M1/M2/M3/M4 are accepted. The user authorized M5 feedback sensitivity, cohort alignment and behavioural contract verification on CPU only on 23 November 2026. M6/M7 remain unauthorized. The GitHub implementation is authoritative; the synopsis is reference material only. No full-model training recipe is approved. See `INTEGRATION_MASTER_AUDIT.md` for evidence and pass/fail criteria.

## Approval gate

- [x] M0–M4 accepted; M5 CPU feedback/behaviour evaluation contracts authorized only.
- [x] Keep `main`, existing branches, notebook, checkpoints and historical results unchanged; verify preservation hashes.
- [x] No merges, commits, pushes, GPU training or full-variant training performed.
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

**Current stopping point:** M5 is complete within its CPU evaluation-contract scope. See `reports/integration/M5_FEEDBACK_REPORT.md`. Stopped here. M6 pilot-readiness work is recommended only after separate approval; M6/M7, feedback training and research/full-size training remain unauthorized.
