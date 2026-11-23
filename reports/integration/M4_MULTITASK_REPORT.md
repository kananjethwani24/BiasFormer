# BiasFormer M4 shared multi-task objective and artifact verification

Date: 23 November 2026 (Asia/Calcutta). Repository: `Sanidhyasharma03/Biasformer`.
Working branch: `person5-integration`. HEAD baseline: `0851872108bd6ecd194c7a709f9079f5bbe0566f`.

**Scope:** M4 CPU software verification only. M0/M1/M2/M3 are accepted. The actual GitHub implementation is authoritative; the synopsis is reference material. Feedback training remains zero. No final research recipe is selected, no full-size model is trained, and the eight-profile research experiment matrix is not executed. M5/M6/M7 are not started.

**Verification status:** 32 targeted M4 cases and 77 M0/M1/M2/M3 regressions pass. **M4 is complete within its authorized CPU scope: 447 full-suite tests pass; the existing demo verifies; all 33 protected fingerprints and Git refs are unchanged. Stopped before M5.**

## 1. Existing modules reused

The existing `BiasFormer`, Person 2 `NextChoiceModel` renderers/pooling, `JointConfig`, `JointCollator`, canonical validation, Person 3 scalar immediate-reward head/normalizer/masked Huber loss, Person 4 four-slot classification/ordinal heads and masked losses remain the foundation. No contributor head, label definition, bias threshold, action grammar or participant split was replaced. Existing checkpoint loading and variant/tokenizer guards are reused.

Changes are limited to shared orchestration, inactive-choice loss routing, explicit artifact fields, supervision accounting and cache/output safety. Original Person 2/3/4 implementations, source label definitions, the accepted matrix, real fixture and historical demo remain preserved.

## 2. Four-loss objective, eligible units and masks

The existing supervised objective remains:

`L = L_choice + lambda_r*L_reward + lambda_b*L_classification + lambda_i*L_intensity`.

Choice is cross-entropy over trial-level legal-action indices. Reward is the original scalar **immediate experienced reward**, with train-only normalization and masked Huber loss. Bias classification and ordinal intensity use separate participant-assessment samples and independent masks. Confirmation/overconfidence remain supported; anchoring/framing individual targets remain unavailable and masked. Intensity retains its bias-specific definitions on levels 0-4.

Tests verify numerical weighting for each declared profile, finite losses, separate missing masks, and exclusion of deliberately corrupted placeholders under false masks (including NaN missing rewards/classification targets and out-of-range masked choice/intensity placeholders). No task labels are broadcast between trial and assessment views. Current/future target invariance and canonical action ordering continue to pass through the accepted regression suite.

For each profile/variant, the gradient of the full objective with respect to both pooled representations and shared embedding parameters equals the sum of the enabled weighted component gradients, within declared floating-point tolerance. Disabled branches contribute no gradient. This checks computational routing, not scientific predictive quality.

## 3. All eight software configurations

Every A/B and objective-profile pair passed loss/gradient/live-cached checks and both live/cached tiny-checkpoint contracts. A retains plain separators and final-SEP pooling; B retains six role tokens and current-decision pooling. Authentic tokenizers and independent random hidden-32 ModernBERT fixtures are used.

The direct objective checks use the same five accepted real input IDs, texts, legal actions and histories for every pair. Some labels are deliberately masked in memory to stress separate classification/intensity availability; they are not regenerated or changed in the frozen data. The trainer checks use those permitted input texts under explicitly **software-only** participant IDs that are disjoint across synthetic train/validation/test sets. All eight profiles use exactly the same software population and input order before their declared eligible-record filtering.

For the mixed tiny fixture: C=choice, R=reward, CC=confirmation classification, IO=overconfidence intensity. Confirmation intensity and overconfidence classification are deliberately masked in this M4 fixture; the accepted M3 regressions separately verify both supported biases with both objectives.

| Variant | Software profile | Loss/gradient/reload contracts | Actual live-checkpoint tasks | Actual cached-checkpoint tasks | Eligible training rows |
|---|---|---|---|---|---|
| A | choice | Passed | C | C | 3 |
| A | choice_reward | Passed | C, R | C | 3 |
| A | choice_bias | Passed | CC, C, IO | CC, C | 5 |
| A | joint | Passed | CC, C, IO, R | CC, C, R | 5 |
| B | choice | Passed | C | C | 3 |
| B | choice_reward | Passed | C, R | C | 3 |
| B | choice_bias | Passed | CC, C, IO | CC, C | 5 |
| B | joint | Passed | CC, C, IO, R | CC, C, R | 5 |

**These are tiny one-epoch software fixtures, not eight research training runs.** Cached replacement sampling may miss a task in such a small run: for example, the choice+reward fixture can draw only missing-reward rows, and an assessment group may not be drawn. Such a task stays **untrained** in the saved checkpoint even though its objective was enabled and eligible labels existed. The table reports actual supervision; it does not invent missing capabilities. Independent deterministic objective/gradient checks exercise all enabled branches for every profile. A research run must separately require adequate task coverage before being declared complete.

## 4. Inactive-parameter and capability defects fixed

Previously, a choice-empty batch returned a graph-connected zero loss. That produced zero gradient tensors and could allow AdamW decay to alter the choice head during assessment-only updates. Choice-empty loss is now an unconnected zero; the existing optimizer protection wrapper also preserves whole inactive choice/reward heads and clears their stale optimizer state, in addition to protecting inactive bias rows.

A full joint update followed by an assessment-only update and then a trial-only update verifies inactive whole-head and per-slot equality, including LayerNorm/linear choice parameters, reward projection parameters, bias weights/biases and ordinal thresholds. Shared encoder changes are expected when another valid task is active. An inactive head/slot does not drift from decay or momentum.

Live and cached trainers previously pre-marked choice/reward from dataset eligibility. They now add **all newly trained tasks only after actual optimized supervised draws**. A controlled draw restricted to an assessment confirms that eligible choice/reward labels do not create choice/reward trained flags. Valid prior capabilities remain preserved when their objectives are subsequently disabled or unsampled.

The report distinguishes architecture presence, enabled loss weights, available supervision and checkpoint-trained capability. A zero numerical gradient at a valid supervised optimum is not confused with missing supervision; the criterion is an actual optimized batch with eligible targets, not a requirement that every parameter move numerically.

## 5. Sampling and actual sample accounting

Both trainers use the same enabled-valid row eligibility definition. Live training now excludes inactive records before shuffling, rather than allowing them to occupy otherwise active batches. This is a documented integration fix to eligible-record handling, **not a selection of the final research sampling recipe**.

- **Live:** uniform shuffled traversal without replacement over eligible records, once per epoch.
- **Cached:** replacement sampling with equal expected total weight per existing active group (choice, each supported assessment-bias group). Inactive rows have zero weight; epoch draws equal the eligible-row count. Classification-only and intensity-only observations activate their group independently.

Actual optimized sample draws, optimizer updates, unique sample IDs and unique experiment/participant units are recorded per task. A repeated-draw control verifies that four draws from one row across two optimizer updates remain one unique sample and one participant. Unique counts are not inflated by repeated draws. The cached best checkpoint stores the actual supervision summary and capability list belonging to its selected weights.

On the complete frozen real cohort, train eligibility is **384 trial rows** for choice/choice+reward, versus **667 rows** for choice+bias/joint (384 trial rows plus 283 assessments). All eight read-only profile audits preserve identical canonical population fingerprints and source split assignments. Validation/test populations remain the same frozen 168/167 rows; the enabled subset varies only as declared by objective masks. Unsupported slots have no eligible supervision.

No real-cohort optimization was performed. Exact per-split/per-task counts and fingerprints are in `verified/multitask_evidence.json`.

## 6. Live versus cached semantics and current selection differences

With dropout disabled and the same deterministic encoder outputs, live forward and cached pooled-head inference give equivalent component losses, total objective and keyed predictions within floating-point tolerance. Both use the same source targets, masks, scalar reward reconstruction and shared validation-score function. These checks do not imply identical training trajectories under the two production loops.

| Current implementation property | Live trainer | Cached trainer |
|---|---|---|
| Encoder mode | Fine-tunable by default; optional freeze | Always frozen |
| Default optimizer | AdamW, LR 3e-5, default weight decay 0.01 | AdamW, LR 5e-4, weight decay 0.001 |
| Default batch | 8 | Head batches of 32; encoder caching batches of 4 |
| Schedule/gradient accumulation | None / 1 | None / 1 |
| Gradient norm clipping | 1.0 | 1.0 |
| Default epochs/patience | 3 / 1 | 100 / 15 |
| Sampling | Eligible uniform shuffle | Enabled-group balanced replacement |
| Validation score | Shared weighted score below | Same shared weighted score |
| Improvement condition | Strictly less than best | Less than best minus 1e-5 |
| Returned in-memory weights | Last epoch; best saved separately (CLI reloads best) | Best head state restored before export |

The shared score is validation choice NLL + weighted normalized reward Huber + weighted classification BCE + weighted **intensity MAE/4**. It is **not** the exact training ordinal BCE objective, and it is not plain validation choice NLL from the historical notebook/reference proposal. Each component uses its own valid count. A hand-calculated score test verifies the current formula. New metadata records the actual criterion, improvement threshold, patience, optimizer/schedule/accumulation and sampling description; it does not silently replace the criterion.

These are facts about current code defaults, not retrospectively authenticated hyperparameters for missing historical checkpoints. Final selection, comparable training budgets and fine-tuned versus frozen profiles remain explicit decisions in the separate readiness table.

## 7. Train-only reward normalization and complete keyed outputs

Existing normalization still fits eligible **training** rewards only, excludes missing targets and assessments, and is preserved when disabled/unavailable. Both loops save its actual mean/scale, fit counts and training-row digest. M2 regressions verify that extreme held-out rewards do not fit normalization, original units reconstruct correctly and disabled heads/statistics remain unchanged.

Live and cached keyed records retain sample/experiment/participant/trial identity, legal-action labels and probabilities, original-unit reward predictions and observed-minus-predicted errors, four bias probabilities and ordinal predictions, input hashes and external provenance. They now explicitly add separate choice/reward/classification/intensity target masks plus per-task **trained/untrained/unsupported** status and a raw-slot interpretation note.

Low-level functions retain raw architectural slots for software/evaluation checks and mark their status explicitly. Existing prediction CLI behavior continues to suppress untrained task outputs. An assessment has no choice/reward prediction; missing reward targets have no prediction error. Unsupported anchoring/framing slots are never presented as supported trained targets. No untrained fixture predictions are published as model-performance findings.

## 8. Checkpoints, provenance and cache safety

Both variants and all four profiles were independently saved/reloaded in new tiny software directories. Checks verify exact run config/weights, seed and declared head seed provenance, tokenizer/pooling identity, normalization buffers, bias support metadata, actual trained-task flags, actual supervision counts, best epoch and selection metadata, and equivalent keyed predictions. Wrong requested A/B identity is rejected; accepted M0/M1 guards continue to reject vocabulary/variant corruption.

New artifacts distinguish:

- Actual canonical-data hashes, including ordered rows, labels and masks.
- Actual split record/participant/eligible counts and objective weights.
- Declared external source/split/backbone provenance, retained without fabricating unavailable history.
- Actual supervised draws/unique counts associated with selected weights.
- Actual optimizer, sampling and validation-selection settings used by that software run.

The canonical JSON fingerprints are not mislabeled as physical JSONL-file hashes; external physical source hashes remain separately recorded. The accepted real cohort's original file hashes are checked through the existing loader and preservation snapshot.

Cached feature identity now also includes the actual ordered canonical-data fingerprints and tokenizer/variant identity. Tests reject changed row order and changed ordinary tokenizer IDs even when the caller's declared source fingerprint is unchanged. The backbone fingerprint is still an explicit caller-provided provenance field; callers must supply the correct pinned encoder/checkpoint identity. This work does not manufacture a missing historical encoder revision or certify an arbitrary external claim.

Both trainer paths reject overwrite of an existing completed run. The cached path can still inspect/reuse a feature-only cache when its full identity matches, but cannot overwrite an existing history or best checkpoint. Legacy demo checkpoints remain readable without being rewritten or retroactively assigned new metadata.

## 9. Real-data evidence versus software-only evidence

**Real data:** the original five permitted input IDs/texts used in identical A/B/profile objective checks; the complete frozen real population's canonical identity/eligible-count audit; source/split fingerprints; all accepted M0/M1 timing/action/tokenizer checks and M2/M3 source/assessment/normalization regressions. Those regressions include full-size untrained-A and saved frozen-B forward checks with their original status distinctions.

**Software only:** random hidden-32 encoders; isolated/combined gradient arithmetic; mixed independent masks; optimizer immutability; synthetic disjoint split identities; tiny one-epoch live/cached artifacts; replacement-sampler omission controls; cache tampering and checkpoint rejection. None constitutes a trained A result, a new real-data performance result, a research-matrix execution or a GPU/full-size fine-tuning run.

## 10. Test counts and attempt history

| Verification | Passed | Failures/errors | Skipped |
|---|---|---|---|
| Targeted M4 suite | 32 | 0 | 0 |
| M0/M1 + M2 + M3 regression suite | 77 | 0 | 0 |
| Full automated suite | 447 | 0 | 0 |
| Existing trained-demo verification/live HTTP | Passed | 0 | n/a |
| Historical/protected fingerprints and refs | Passed (33 unchanged) | 0 | n/a |

The initial targeted attempt recorded **15 passes and 17 failures** because the new test module omitted the existing `sha256` helper import. Adding that import fixed the test harness; production guards were not weakened. The subsequent 32 targeted cases passed in 43.12 seconds, and all 77 regressions passed in 151.89 seconds. The final full suite also includes the added exact-config reload and ordinary-tokenizer-ID cache rejection assertions. All failed/passing logs are preserved separately.

The full automated suite passed **447 tests in 283.68 seconds**, with **32 existing warnings**, zero failures/errors and zero skips. It includes the prior 415 tests and 32 new M4 tests. Runtime was CPU/offline, Python 3.13.0, PyTorch 2.15.0, Transformers 4.57.6; test entry points set two torch threads. The existing tiny training regressions use only new temporary software artifacts.

## 11. Exact M4 files changed and verification outputs

| File | M4 change |
|---|---|
| `biasformer/joint_model.py` | Choice-empty objective branch returns an unconnected zero to avoid inactive-head decay. |
| `biasformer/joint_training.py` | Shared enabled eligibility, canonical fingerprints, actual supervision accounting, whole inactive-head protection, live eligible-row loader, explicit export masks/capabilities and new trainer metadata. |
| `biasformer/cached_training.py` | Reuse eligibility/count helpers, defer all new trained flags until actual supervision, associate counts with selected weights, strengthen cache identity, reject completed-run overwrite and record actual settings. |
| `tests/test_multitask_integration.py` | New 32-case A/B/profile/gradient/mask/sampling/checkpoint/provenance CPU suite, reusing accepted fixtures. |
| `INTEGRATION_IMPLEMENTATION_CHECKLIST.md` | Record M4 results and later-milestone stop gate. |
| `reports/integration/M4_MULTITASK_REPORT.md` | This report and separate readiness decision table. |

Earlier accepted M0-M3 changes were already uncommitted at M4 start, so a raw diff against HEAD also includes prior work. The table isolates M4. `joint_data.py`, `integrate.py`, previous test modules/reports, the matrix, label definitions and contributor implementations were not edited for M4. No staging or commit occurred.

New outputs are only under `output/integration/m4_multitask_20261123/`:

- `targeted.txt/.xml`, `targeted/multitask_evidence.json`: first attempt.
- `targeted_verified.txt/.xml`, `verified/multitask_evidence.json`: passing 32-case detailed evidence.
- `regressions.txt/.xml`: 77 accepted-milestone regressions.
- `full_suite.txt/.xml`: final automated suite.
- `demo_verification.txt`: existing trained bundle check.
- `preservation_before.json`, `preservation_after.json`: protected fingerprints, refs, environment, test counts and HTTP status.
- New tiny software temporary directories for each run; no historical output directory was reused.

## 12. Demonstration and historical preservation

`scripts/verify_demo.py` completed successfully with “Trained BiasFormer bundle verified. Ready to launch.” The existing running demo returned HTTP 200 with its BiasFormer page.

All **33 protected files are byte-identical** to their accepted pre-M4 state. This includes historical B checkpoint copies and pretrained base weights, frozen data/split/history manifests and JSONLs, the original notebook/result CSVs, accepted matrix/fixture/tests/reports, original Person 2/3/4 source and the public demo server. Unlike M3, there is **no accepted-test assertion exception** in M4: all existing test modules remain unchanged. No historical output/checkpoint path was written by the M4 work.

HEAD remains `0851872108bd6ecd194c7a709f9079f5bbe0566f`; local `main` remains `d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e`; working branch remains `person5-integration`. No staging, commit, merge or push occurred. Full-size B was only loaded under its saved configuration in regressions/demo verification. Full-size A remained an untrained-head software fixture. Neither was trained.

Exposure supplement: M4 inspected the already exposed frozen demo inputs/targets and cohort eligibility. This report records that additional development exposure without changing the accepted matrix/ledger. No cohort became a fresh confirmatory evaluation set.

## 13. Separate training-readiness decision table

**Decision: full research training is not authorized or ready to claim completion.** M4 establishes the scoped software contracts, while the following choices/evidence remain unresolved. Recommendations below are proposals only.

| Decision | Current evidence / unresolved choice | Recommendation before any authorized research run |
|---|---|---|
| Model A/B checkpoints | No original trained A or original Person 2 fine-tuned B; available B is the preserved frozen demo. A fixtures have untrained heads. | Obtain authenticated checkpoints/tokenizers/configs/predictions, or explicitly approve a matched reproduction from the same pinned base. Never substitute B for A or compare unmatched frozen/fine-tuned recipes. |
| Canonical population and splits | Frozen M1 history-two demo cohort is verified; identity with original Person 2 populations is not established. Full original split archives remain missing. | Approve one population, immutable IDs/splits/source hashes, retained-history policy and exclusion policy for both variants. Preserve existing splits; do not infer original identity from the same splitting algorithm. |
| Optimizer and schedule | Current live AdamW 3e-5 versus cached head-only AdamW 5e-4; neither has a schedule. Historical notebook uses Adafactor. | Declare frozen versus fine-tuned study first; specify a matched optimizer/LR/schedule for its intended comparison. Treat synopsis settings as reference, not authority. |
| Batch/accumulation | Live default 8, cached 32 head batches; no accumulation. Reference proposal's effective 32 is not implemented as an approved training protocol. | Specify microbatch, accumulation, effective batch, partial-batch handling and shared task-draw budget after measurement. |
| Duration/early stopping | Live defaults 3 epochs/patience 1; cached 100/patience 15; epoch meanings differ with replacement sampling. | Set comparable optimizer-step/eligible-draw budgets, validation frequency, max duration and patience; retain early-stop metadata and actual coverage counts. |
| Checkpoint selection | Current weighted mixed validation score; intensity MAE/4 differs from training ordinal BCE; live improvement 0 versus cached 1e-5. | Choose a predeclared primary criterion for the scientific objective. Choice NLL is a candidate if next-choice prediction is primary; any weighted alternative needs fixed components/weights. Harmonize tolerance only after approval. |
| Task sampling and loss weights | Matrix proposes reward 1, bias 1, intensity .5 where enabled; live uniform versus cached balanced groups. Tiny replacement draws can omit tasks. | Approve matched weights/sampling and minimum per-task supervision/coverage criteria; keep feedback weight zero until later authorization. Do not call an enabled-but-unsampled task trained. |
| GPU/host memory | CPU contract tests do not measure full-size training throughput, VRAM, mixed precision or optimizer memory. | Measure the chosen context/optimizer/batch on an explicitly authorized later pilot before budgeting full runs. No verified GPU-memory requirement or training-time guarantee is supplied by M4. |
| Evaluation cohorts/exposure | Existing demo/test cohorts and historical aggregates are inspected; confirmation validation is eight positives and test only seven labels. | Keep development/replication evidence labeled exposed; prospectively approve an appropriate evaluation population and uncertainty protocol. Do not claim strong confirmation discrimination from this cohort. |

The separate prior Person 5 workspace is also still unavailable if its recovery is required. All missing handoffs remain explicit rather than reconstructed from assumptions.

## 14. Remaining blockers, next recommendation and stop

No unresolved failure is known in the scoped targeted/regression checks. The full suite, demo verification and protected-file/ref checks also pass. The missing historical checkpoints/splits, exposed/small evaluation cohort and unresolved research recipe remain blockers to a final scientific comparison. Later feedback cohort/replay alignment and adjacent prediction-error sensitivity remain untouched. Optional RMT is not introduced.

After accepting M4, the next potential milestone is **M5 feedback evaluation contract verification on CPU**, only under separate authorization: freeze the exact intervention/target cohort, reuse the existing Person 3 pair construction and deterministic controls, reconcile CLI/packaged cohorts, and authenticate context/action/provenance alignment. Do not infer authorization to train, run a pilot, execute the matrix or expand feedback training from this recommendation.

**Stopped after M4. Awaiting explicit authorization before M5 or any later work. No research training or matrix execution is approved.**
