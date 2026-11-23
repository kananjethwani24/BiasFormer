# BiasFormer M2 reward integration and CPU verification

Date: 23 November 2026 (Asia/Calcutta). Repository: `Sanidhyasharma03/Biasformer`.
Working branch: `person5-integration`. HEAD remains `0851872108bd6ecd194c7a709f9079f5bbe0566f`.

**Outcome: M2 passes.** Both independent ModernBERT variants connect their pooled representation to the existing scalar immediate-reward head. Train-only normalization, masks, original-unit reconstruction, keyed prediction errors, task metadata and save/reload behavior pass CPU checks. M0/M1 regressions pass. The existing demonstration remains operational. **Stopped before M3.**

The GitHub implementation is authoritative. The synopsis was not used to replace its reward implementation or choose a new training recipe. The accepted M0/M1 matrix is unchanged. No full-size model was trained, no eight-profile experiment runs were initiated, and no original checkpoint/result was overwritten.

## Existing code reused

| Existing component | M2 use |
|---|---|
| `person3/src/reward/value.py::ValueHead` | Existing `Linear(hidden_size, 1)` projection; `selected()` returns one scalar per sample. No action-value vector is introduced. |
| `RewardNormalizer` in the same module | Existing mean/population-standard-deviation fit, encode/decode semantics and constant-target scale floor. Integration code calls this implementation rather than defining a second normalizer. |
| `masked_reward_loss` in the same module | Existing masked Huber/MSE losses, finite-value checks and empty-mask handling. Shared model retains the existing Huber default; MSE is verified through the existing API. |
| `regression_metrics`, `prediction_error` in the same module | Original reference functions are tested; integrated exports use the same observed-minus-predicted error convention. Existing integrated MSE/MAE evaluation is retained. |
| `person3/src/reward/adapters.py` | Existing audited experienced-feedback grammar, ambiguity rejection and reward validation. No inference from arbitrary offer/score/counterfactual numbers. |
| `biasformer/joint_model.py` | Existing A/B backbone wrapper and shared scalar head, normalizer buffers, objective, checkpoint save/load and M0/M1 variant guards. |
| `biasformer/joint_data.py` | Existing raw-to-canonical trial mapping, explicit input whitelist, action ordering and reward masks. |
| `biasformer/joint_training.py`, `biasformer/cached_training.py` | Existing live/cached prediction paths, masked objective, train-only fitting, validation and evaluation. |

Contributor implementations, including Person 3's reward files, remain unchanged. Tests verify the imported head/normalizer/loss objects are the original `src.reward.value` definitions. No parallel reward framework was created.

## Both-model attachment and meaning of the prediction

| Check | Model A | Model B |
|---|---|---|
| Identity | `cognitive=false`, plain separators, final-SEP pooling | `cognitive=true`, six role tokens, current-decision pooling |
| Independent tiny fixture | Random two-layer hidden-32 ModernBERT | Separate random two-layer hidden-32 ModernBERT |
| Tiny real-input batch | Pooled `(5,32)`, reward `(5,)` | Pooled `(5,32)`, reward `(5,)` |
| Full-size CPU check | Pretrained base + **untrained** prediction heads | Existing trained-head, frozen-encoder demo |
| Same full-size target IDs | Peterson participants 11461/trial 4 and 12343/trial 10 | The same two target IDs, histories, actions and labels |
| Full-size representation/output | Pooled `(2,768)`, reward `(2,)` | Pooled `(2,768)`, reward `(2,)` |
| Reward projection | Existing one-output scalar head | Existing one-output scalar head |

The output estimates the **immediate experienced reward following the target decision**, from pre-decision inputs. The current decision label is not an input to the reward head. Shared encoder gradients from enabled tasks are intentional; choice labels and legal-action ordering remain unchanged. Predictions are neither discounted reinforcement-learning returns nor counterfactual action values. Person 3's optional multi-action head mode is not used here.

A full-size A fixture can establish dimensions, execution and original-unit reconstruction. It supplies **no evidence of trained Model A reward performance**. No full-size A performance metrics were computed or reported.

## Real target alignment, supported formats and missing targets

All frozen-cohort choice rows were joined to source histories by **experiment + participant + trial index**. Each canonical reward equals the adapter's experienced reward from that exact source trial, and the canonical choice index maps to that trial's selected action. Participant-assessment rows have no reward targets.

| Split | Valid experienced-reward targets | Missing rewards from empty feedback |
|---|---|---|
| train | 300 | 84 |
| val | 68 | 28 |
| test | 77 | 19 |

The three accepted M1 raw target windows were also rebuilt for both variants after deterministic source-row shuffling. Current reward mutation changes the target while leaving token IDs, choice labels and action order unchanged. A counterfactual payoff of 999 in the same outcome is ignored. A same-participant/same-trial row from another experiment cannot overwrite the selected experiment's reward. Duplicate source reward-trial keys fail explicitly.

`choice_examples(..., strict_rewards=True)` provides explicit rejection of unsupported nonempty feedback, numeric/nontext feedback, unsupported task grammars and ambiguous multiple experienced rewards. Empty/missing feedback remains masked. **The default choice-only preparation mode remains permissive for compatibility**, including tasks with no audited reward grammar; it must not be described as strict reward validation. Callers preparing reward-verified data should opt into strict mode. The current real cohort was independently audited against its source feedback: its missing rewards are empty feedback, not hidden unsupported formats. No historical data was regenerated.

Masks exclude missing rewards from losses and integrated reward metrics. Assessment outputs have no reward prediction or error. Unsupported or absent targets never become zero-valued supervised rewards merely because tensors use placeholder zeros.

## Normalization, reconstruction and provenance

Both trainers now call one integration helper around the original `RewardNormalizer.fit`. It reads eligible **training choice rows only**, excluding missing rewards and all assessments. It never reads validation/test targets to fit statistics. If the reward objective is disabled or there are no eligible training targets, existing buffers are preserved; held-out targets are not borrowed.

For the preserved real cohort, the **300 training targets** produce:

- Mean: `12.925000190734863` points.
- Scale (population standard deviation): `19.827049255371094` points.

These match the saved B checkpoint buffers. B was loaded with its actual saved **history-two, 1,024-token, frozen-encoder** configuration and was never renormalized. The A software fixture uses the same train-only statistics without fitting its head or encoder.

The verified transformation is `z=(reward-mean)/scale`, original-unit forecast `predicted_reward=z_hat*scale+mean`, and prediction error `observed_reward-predicted_reward`. The exact saved parameters apply to validation and test. Constant targets use the contributor's existing positive scale floor.

Synthetic trainer fixtures deliberately use training rewards 2,4,6,8,10,12,14 plus one missing target, while validation/test rewards are near +10,000/-20,000. Both trainers and both variants retain training mean 8 and scale 4. Evaluation does not refit them. With reward disabled, deliberately pre-existing mean/scale values remain unchanged. No-eligible-training-target tests preserve identity normalization even when held-out targets are present.

New checkpoint metadata records normalization status, actual fit split, eligible/fit counts, keyed training reward-row digest, mean and scale, alongside existing source provenance and variant identity. Invalid saved normalization (nonfinite mean/scale or nonpositive scale) fails load. Legacy valid checkpoints remain compatible and are not rewritten; new fit-count metadata cannot be retroactively added to them.

Live and cached exports share a single record formatter. Records retain sample/experiment/participant/trial IDs, input hash and existing labels/predictions, and add:

- `prediction_error`, or null without an observed reward.
- `reward_target_valid`, scalar-immediate-reward semantics, and trained/untrained reward-head status.
- Actual model variant and saved normalization values.
- Explicit source/checkpoint provenance when supplied. CLI evaluation/prediction and cached-training exports populate their known checkpoint/data/input fingerprints; low-level callers must supply external provenance, otherwise it is an empty object rather than a fabricated identity.

JSONL roundtrips preserve keyed records. Reordering source rows and their matching cached features preserves ID-keyed predictions. A feature shape/row-count mismatch fails explicitly. Live and cached numerical predictions agree within floating-point tolerance. Untrained reward outputs and errors are suppressed by the prediction CLI, while software tests retain explicit untrained labels.

Existing B checkpoint SHA-256: `2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce`. Pretrained A/base weight SHA-256: `0a451cc20c2f8d1029dba4e2352c77c905474e27512d15a56565d4f6a740e9e3`. Source split hashes and precise fixture IDs are in `verified/reward_evidence.json` and the preserved M0/M1 matrix.

## Necessary defects fixed, and the M0/M1 contract impact

1. **Disabled reward could still move.** A zero-weight reward loss previously produced zero gradient tensors, allowing AdamW weight decay to alter the head. A reward-disabled or all-reward-missing batch now leaves reward-head gradients absent. Tests verify enabled reward gradients reach the shared encoder, reward-only gradients do not reach the choice head, and an optimizer step cannot move the disabled reward head.
2. **Reward-off runs refitted normalization.** Both trainers now preserve the normalizer when disabled or unavailable, avoiding a change in original-unit output semantics for an untouched head.
3. **Cached continuation could lose reward capability metadata.** A genuinely existing reward capability is preserved when its objective is off. A fresh reward-disabled model is not marked reward-trained; enabled models acquire that task only with eligible training targets. Historical trained capability and current enabled objective are distinct.
4. **Exports lacked explicit errors and artifact context.** The shared formatter and thin CLI plumbing now provide keyed errors, normalization, status and source/checkpoint provenance.
5. **Raw target scoping was weaker than the canonical ID contract.** Preparation now isolates the requested experiment, uses the full canonical reward key and rejects duplicates. Optional strict format checking enables reward verification without breaking approved choice-only preparation.
6. **Cached metadata hardcoded real/pretrained claims.** New cached runs identify a frozen shared encoder and defer data/fixture status to provenance, so tiny software checkpoints are not mislabeled as real pretrained experiments.

The M0/M1 matrix, participant splits, role token definitions/tokenizers, pooling rules and fixture files were not changed. The only intentional contract strengthening is explicit reward-off/no-target immutability, strict-format opt-in, complete source-key scoping, invalid-normalizer rejection and additive export/metadata fields. All M0/M1 regression tests pass. No sampler redesign, bias integration or later milestone was implemented.

## CPU test results and real-versus-software evidence

| Verification | Passed | Failed/errors | Skipped |
|---|---|---|---|
| Targeted M2 tests | 25 | 0 | 0 |
| Relevant regressions (M0/M1, shared integration, demo, Person 3) | 125 | 0 | 0 |
| Full automated suite | 383 | 0 | 0 |
| Existing trained-demo verification | Passed | 0 | n/a |
| Protected-file/ref checks and live demo HTTP | Passed | 0 | n/a |

The full suite contains the previous 358 tests plus 25 M2 cases, and took **137.11 seconds**. Its 32 warnings are from existing pandas/deprecation/insufficient-metric fixtures. CPU execution used Python 3.13.0, PyTorch 2.15.0 and Transformers 4.57.6, with offline model loading.

**Real-data verification:** full frozen-cohort reward/source alignment, empty-feedback exclusion, matching train-only saved B statistics, real target/input identity checks, and full-size A/B scalar inference with the distinctions above.

**Software-only verification:** exact masked Huber/MSE reference values; missing/nonfinite-target handling; constant-target normalization; gradients; disabled AdamW immutability; one-epoch tiny-encoder trainer fixtures; capability metadata; synthetic held-out contamination controls; and fresh tiny checkpoint roundtrips/corruption rejection. The new tiny fixtures freeze their encoder during trainer checks. Separate backward-only checks use random hidden-32 encoders. Neither activity is full-size fine-tuning or execution of the eight-profile experiment matrix.

The first targeted attempt recorded **15 passes and 10 fixture failures**: synthetic histories had been shortened while retaining unused feedback-intervention views with the old history length. The existing validator correctly rejected that inconsistency. Removing those out-of-scope feedback views fixed the fixture; production validation was not weakened. The subsequent 25 targeted cases, 125 regressions and full 383-case suite all pass. The failed log and evidence remain preserved separately.

## Outputs and exact changed files

All new verification outputs are in `output/integration/m2_reward_20261123/` (Git-ignored):

- `targeted.txt/.xml`, `targeted/reward_evidence.json`: original attempt, retained.
- `targeted_verified.txt/.xml`, `verified/reward_evidence.json`: passing detailed M2 checks, data counts, normalization and variant/source identities.
- `regressions.txt/.xml`: 125 passing relevant regressions.
- `full_suite.txt/.xml`: 383 passing tests.
- `demo_verification.txt`: existing trained bundle verified.
- `preservation_before.json`, `preservation_after.json`: protected hashes, unchanged refs, runtime versions, test counts and live HTTP 200.
- New `targeted_tmp/`, `verified_tmp/`, `regression_tmp/`, `full_suite_tmp/`: software-only temporary artifacts. No historical output path was reused.

Exact files changed **for M2**, relative to the accepted M0/M1 working state:

| File | M2 change |
|---|---|
| `biasformer/joint_data.py` | Scoped canonical reward joins, duplicate-key rejection and optional strict reward format validation. |
| `biasformer/joint_model.py` | Protect disabled/all-missing reward heads from gradient/decay updates; reject invalid saved normalization. |
| `biasformer/joint_training.py` | Shared train-only normalization/provenance helper, shared keyed record formatter, error/status/normalization export fields, optional prediction/evaluation provenance. |
| `biasformer/cached_training.py` | Reuse those helpers, retain existing reward capability, validate feature alignment, authenticate new exports and label training provenance accurately. |
| `biasformer/integrate.py` | Add known checkpoint/source hashes to existing CLI exports; suppress untrained reward errors alongside untrained reward predictions. |
| `tests/test_reward_integration.py` | New 25-case M2 CPU suite reusing accepted M1 fixtures/factory. |
| `INTEGRATION_IMPLEMENTATION_CHECKLIST.md` | Record M0/M1 acceptance, M2 verification and GitHub authority; leave M3/later unauthorized. |
| `reports/integration/M2_REWARD_REPORT.md` | This report. |

Accepted M0/M1 changes were already uncommitted at the start. Therefore a raw diff against HEAD also includes those accepted earlier changes; the table above identifies the M2 scope. No files were staged or committed.

**Preservation:** all **20 fingerprinted protected files** are unchanged, including both existing B checkpoint copies, base weights, frozen data and split/history manifests, historical notebook/results, accepted M0/M1 matrix/tests/fixture/report, Person 3 reward source, Person 2 extraction and public demo server. HEAD is unchanged. Local `main` remains `d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e`. The existing bundle verification passed and the running demo returned HTTP 200. No merges or pushes occurred.

**Exposure-ledger supplement:** on 23 November 2026, M2 re-inspected the already exposed frozen demo cohort for target/normalizer checks and reused its permitted real fixture for CPU inference. This report records that additional exposure without editing the frozen M0/M1 matrix/ledger. No fresh confirmatory cohort or new performance claim is implied.

## Remaining blockers and recommendation for M3

There is no unresolved blocker to the scoped M2 software contract. Scientific/model-comparison completion still requires the missing original trained A/B checkpoints, original split archives and, if needed, the separate prior Person 5 workspace. The existing exposed small cohort is not a new confirmatory test set. A future dataset needs its own audited experienced-reward grammar and unit contract; the current scalar path does not establish counterfactual values or discounted returns.

Cached-trainer bias capability flags and enabled-task sampling remain as previously audited; M2 only fixes reward behavior. Adjacent-trial prediction-error sensitivity still needs the separately authorized cohort/replay work. New keyed error exports do not establish sufficient adjacent joins by themselves. The GitHub-based full-training recipe and compute plan remain unapproved; no synopsis setting was imposed.

**Recommend M3 CPU bias integration and contract verification only, after authorization:** reuse the existing Person 4 classification/ordinal heads, canonical four-slot masks and permitted feature extractors; verify separate participant assessments for confirmation/overconfidence, missing-label exclusion, no broadcasting to trial rows, no label-defining input leakage, correct enabled-task metadata and independent A/B checkpoint provenance. Keep anchoring/framing unsupported without validated individual labels. Address confirmation's single-class/small validation cohort explicitly. Do not initiate full training, matrix runs, feedback work or claim trained-A performance under that proposed scope.

**Stopped after M2. Awaiting further authorization before M3.**
