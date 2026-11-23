# BiasFormer M5 feedback and behavioural evaluation contracts

Date: 23 November 2026 (Asia/Calcutta). Repository: `Sanidhyasharma03/Biasformer`.
Branch: `person5-integration`; HEAD baseline `0851872108bd6ecd194c7a709f9079f5bbe0566f`.

**Scope:** M5 feedback sensitivity, cohort alignment and behavioural evaluation contracts on CPU only. M0-M4 are accepted. The actual repository implementation is authoritative; the synopsis is reference material. No new feedback-training configuration, full-size/GPU training or research-matrix execution is enabled. M6/M7 are not started.

**Status:** 22 targeted M5 cases and 214 Person 3/M0-M4 regressions pass. **M5 is complete within its CPU evaluation-contract scope: all 469 full-suite tests pass, the existing demo verifies and historical artifacts remain unchanged. Stopped before M6.**

## 1. Existing implementations reused

| Existing component | Reused function |
|---|---|
| `person3/src/feedback/pairs.py` | `make_pair`, `ContrastivePair.validate/record`, source-trial metadata and numeric-span masking. |
| `person3/src/feedback/inference.py` | Streaming `evaluate_pairs`, exact pair/action alignment, duplicate detection and repeated-identical-input controls. |
| `person3/src/feedback/feedback_metrics.py` | Probability validation, declared-base JS divergence, signed/absolute probability changes and entropy/control metrics. |
| `person3/src/feedback/analysis.py` | Keyed adjacent prediction-error sensitivity, minimum sample handling and descriptive correlations. |
| `person3/src/feedback/feedback_loss.py` | Inspected to distinguish its optional training objectives from evaluation. New M5 code **does not call or enable** it. |
| `person3/evaluate_feedback.py` | Original saved-pair reconstruction CLI; scientific reconstruction/inference logic is unchanged. A narrow overwrite guard is added. |
| `person3/src/reward/baselines.py` | Original chronological pre-update Q probabilities, train-only grid fitting and chosen-action immediate-reward update. RW remains the same implementation. |
| Shared adapter/data/evaluation | Existing Person 2 rendering and pooling, canonical examples, Person 3 adapters, behavioural summaries, baseline equations and keyed exports. |

The new `biasformer/feedback_evaluation.py` is cohort/provenance orchestration around those APIs, not a second feedback metric or training framework. Original Person 3 pair, metric, analysis, loss and baseline source implementations are unchanged. No bias label definitions, participant splits or objective weights are changed.

## 2. One declared cohort and reconciliation of evaluation modes

The actual mismatch was in **cohort generation**: the old shared feedback CLI expanded eligible decisions across complete held-out histories, whereas the demo packager evaluated eligible *selected* held-out targets. Person 3's standalone saved-pairs CLI already accepts an explicit pair population; it is reused through compatible exported records.

| Named mode | Declared population on frozen local data | M5 action |
|---|---|---|
| `selected_targets` | 96 selected test choice targets; **73 valid masking pairs**, 23 explicit exclusions | Frozen manifest created; exact target/source set matches historical packaged 73 pairs. All interventions token-audited; only two real B pairs newly inferred. |
| `legacy_all_history` | **1,607 eligible pairs** on these complete held-out source histories | Separate mode and cohort fingerprint; cardinality audited only. Not model-evaluated, pooled or substituted for the selected result. |

Selected cohort fingerprint: `c5e33db7e275098f6672708837655a883657ee6a026f324c18a50bef20e32f6c`.
Legacy all-history fingerprint: `de8b4bbe219bf3fb6f9b99c70f84ae08fb77abd9870a0f37580193b5dafbcbfb`.

The frozen manifest is `output/integration/m5_feedback_20261123/selected_test_cohort.json`. Its companion `selected_test_cohort.person3_pairs.jsonl` is accepted by the original Person 3 saved-pair CLI. `cohort_alignment.json` records the historical target-set comparison, mode counts and fingerprints. The 1,607 number is a derived eligible-pair count, **not an invented historical model score**.

Each pair binds experiment/participant IDs, current target and source trial IDs, pair ID, original/modified input IDs, full canonical inputs, both raw contexts/histories, input/context hashes, retained history trial IDs, feedback history position, sorted action labels, original/replacement reward metadata, split, context length and intervention provenance. The cohort also fingerprints source histories and preserved split assignments, and records the declared target population and exclusions. It is variant-independent so the same pair population can be consumed by A and B.

The shared CLI now defaults explicitly to `selected_targets`; the broader historical behavior is available only by the named `legacy_all_history` mode. An explicit `--cohort` manifest can be supplied. The reusable packaged library evaluator is `evaluate_cohort`; the CLI calls that same API. The **public demo and its historical packaging script/default outputs remain untouched**—the old script is not claimed to have acquired a new manifest option.

## 3. CLI/library agreement and historical result preservation

For both untrained tiny A/B fixtures, the shared CLI handler and the original standalone Person 3 CLI consumed exactly the same exported six-pair software cohort and actual tiny-checkpoint fingerprint. Pair-ID sets and micro metrics agreed within tolerance. Standalone invocation uses the existing predictor-factory interface with an explicitly gated software-only factory and `--synthetic`; no trained flags are fabricated.

The full real 73-pair manifest has the same experiment/participant/source/target set as `reports/final/feedback_pairs.json`. For two real pairs, fresh frozen-B original and masked probabilities match those historical packaged records within 2e-5. This is a small consistency diagnostic, **not a recomputation of all 73 neural predictions or a new research evaluation**.

Historical 73-pair metrics, reports, feature cache, model weights and public examples remain unchanged. They are never pooled with the all-history population. Original standalone CLI output keeps its established schema; the shared library/CLI adds richer source/input/tokenizer/cohort provenance to new records.

## 4. Intervention validity and leakage boundaries

The intervention masks **only the numeric experienced-reward span in the most recent completed trial**, using the original audited reward adapter. Earlier historical actions, states and feedback are preserved; current target participant/decision, current pre-decision state and legal actions are identical. Target choice is retained only as evaluation metadata; it is not passed into prediction inputs.

This is not removal of every possible feedback cue. Unchosen/counterfactual feedback elsewhere in the source outcome and task descriptions remain unchanged, as in the historical demo's diagnostic. No causal or directional learning claim follows from this limited intervention.

Existing pair validation rejects current/future source trials, changed participant/state/action context, unordered/duplicate history IDs, incorrect source-reward metadata, no-op or ambiguous replacements and duplicated pair IDs. The new cohort validator reconstructs pairs from actual histories, checks complete declared target coverage, rejects missing/duplicate/mismatched pair/sample IDs, validates source/split/input/action hashes and checks exclusion reasons against source data. Sorted current actions are now required by the shared adapter, consistent with the accepted canonical contract.

Explicit tests show that current/future outcome changes and future state changes do not affect a target pair's original or modified context. Both actual tokenizers distinguish original from intervened input for **all 73 real pairs**. Existing M0-M4 target-cutoff/tokenizer/pooling regressions also pass. No source files were mutated by these in-memory checks.

## 5. Independent Model A and Model B checks

| Contract | Model A | Model B |
|---|---|---|
| Tiny architecture | Independent random hidden-32 ModernBERT | Separate random hidden-32 ModernBERT |
| Tokenizer/pooling | Authentic plain tokenizer, final closing SEP | Authentic six-role tokenizer, current-decision marker |
| Software cohort | Same six pair IDs/targets and sorted actions | Identical cohort fingerprint/pairs/actions |
| Repeated-input control | Maximum probability delta 0 | Maximum probability delta 0 |
| Tiny checkpoint | Independently saved/reloaded; explicitly untrained | Independently saved/reloaded; explicitly untrained |
| Real M5 forward check | No trained A result invented | Two pairs using the existing frozen B checkpoint and actual history-two/1,024-token saved configuration |

Untrained choice inference remains rejected by default. It is allowed only through an explicit software-only argument/factory gate and records `untrained_software_fixture`. The normal trained predictor factory keeps its default guard. No new Model A or original fine-tuned Model B checkpoint is fabricated.

Frozen B checkpoint SHA-256: `2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce`. It is loaded as a frozen demonstration with trained heads, not relabeled as the missing original Person 2 fine-tuned model. Neural result records derive variant identity from the actual model/tokenizer and bind it to the model/checkpoint ID.

## 6. Deterministic controls and invalid prediction alignment

Person 3's evaluator predicts every original context twice and fails if identical inputs drift beyond its declared tolerance. It also requires returned pair IDs, ordered action labels and distribution shapes to match the request. Tests cover wrong IDs, duplicate request IDs, drifting predictors, missing cohorts and invalid distributions. The two real B diagnostics also have repeated-input maximum delta **0**.

The wrapper records original/modified probabilities from those actual calls, joins them by pair ID/context and exports actual token IDs and token hashes. No array is accepted solely because it has the expected shape. The in-process capture is local to one validated cohort/predictor call and does not replace repeated-input inference with a cache lookup.

No external probability/feature cache is consumed by the new M5 evaluator. The historical demo cache is preserved and **not** loaded by this path. A future cache would need a separate authenticated contract; legacy cache files are not silently upgraded or reused for new pairs/checkpoints/tokenizers.

## 7. JS divergence, probability signs and directional interpretation

The shared path declares **log base 2**, so JS lies in [0,1], up to floating-point tolerance. Reference tests verify identical distributions give 0, disjoint binary distributions give 1, and natural-log base gives ln(2) for the same disjoint example. Invalid bases and nonfinite/negative/non-normalized distributions fail explicitly.

Probability changes are **modified minus original**, in the exact same sorted action order. `chosen_probability_delta` selects the *observed target decision's action* using its explicit action label; it is not silently reinterpreted as the historical source action. Reference examples verify positive and negative signs under alternate action selections.

Directional sensitivity is reported **not assessable** for reward masking: no scientifically justified expected probability direction has been supplied. Signed descriptive deltas are retained, but greater divergence is not automatically improvement, causal learning or human-like adaptation. Existing entropy/L1/argmax metrics retain their Person 3 definitions. No contrastive/directional training objective is enabled.

## 8. Chronological behavioural baselines

The shared baseline equations are reused with a new explicit complete-history replay input. Training hyperparameters and reward normalization are fitted from training histories only. For validation/test, probabilities are recorded before the current observed action/reward update, then only the locked scoring target IDs are exported. The intervening observed trials are replayed even when they are not scored. Input, replay-history, split-assignment and scored-target fingerprints are recorded.

A deterministic sparse-target fixture scores two target decisions after replaying eight complete test trials. Q/RW fitting uses eight training decisions rather than the two sampled targets used by legacy mode, and sparse-target Q predictions differ from the incorrectly reset legacy reference. Changing the target trial's own feedback does not change its pre-decision baseline prediction. Actual option-description-set changes and genuine source gaps remain reset boundaries; the prepared chronological renderer fails closed if a source history cannot meet its legal task/contiguity contract.

The implementations remain scientifically distinct as follows:

- **Q-learning/RW:** one shared immediate-reward chosen-action update, with no discounted bootstrapping. `rescorla_wagner is q_learning`; these are not two independent baselines.
- **Repeat option:** exact option-description identity, with the existing train-fitted repeat probability and smoothing.
- **Repeat key:** literal previous key, separately tracked when keys still exist in the current legal set.
- **Win-stay/lose-shift:** explicit raw-reward-sign semantic rule in chronological mode. Positive previous reward chooses the same still-available option meaning; negative reward chooses the other meaning. Zero/missing reward or unavailable meaning yields uniform probabilities.

The CLI baseline default is now explicitly `chronological`; `--mode legacy_sampled` preserves the prior sampled-history baseline mode. The original low-level `classical_baselines(parts)` default remains legacy, preserving the historical public packaging path. No real-cohort baseline performance table is newly computed in M5. Replay counts, supported reward coverage and unavailable-Q status are explicit; unsupported renderers fail rather than guessing legal actions/rewards.

Chronological Q/RW uses accumulated legal history, whereas the saved neural demo has a finite history-two window. That difference is declared; these tests do not establish a scientifically matched memory budget or superiority claim.

## 9. Behavioural rules, adjacent joins and unavailable metrics

Win/loss summaries use **raw experienced points >0 or <0**, not train-normalized rewards or data-derived quantile bins. Zero is excluded from win/loss; missing feedback and unavailable previous option meanings are excluded. Semantic option identity uses exact parsed descriptions, not a claim of general numerical lottery equivalence. Separate changed-key fixtures verify that key repetition and semantic staying are not confused.

The authenticated behavioural wrapper requires exact prediction target IDs, matching experiment/participant/trial/choice fields, valid probabilities, correct input hashes and reconstructed legal source histories. Only true adjacent source-trial to target-trial joins are accepted. Nonadjacent/no-prior targets have explicit exclusion reasons. Existing summaries are reused after validation; label-derived phase assessments are not inserted into choice inputs.

Synthetic, deliberately permuted keyed error/change rows recover the expected descriptive correlation with three aligned source trials. Duplicate errors/changes and nonadjacent joins fail. This is numerical software evidence only.

For the historical frozen cohort, source reward prediction-error joins remain **n=0**, status `insufficient_samples`: scored target predictions do not supply the necessary preceding source-trial forecasts. The report does not invent such predictions, infer missing values, or copy an unaligned array. The final full suite also verifies all available historical choice-prediction/source-context joins in the frozen data. Key matching alone is not a substitute for separately authenticating any future externally supplied error forecast's checkpoint/provenance.

Reversal adaptation remains **not assessable** because no verified reversal annotations were supplied. Changes in states/outcomes are not automatically labeled reversal events. No new reversal or bias labels are generated.

## 10. Feedback artifacts and safety

New exports contain actual variant/tokenizer/pooling identity and model/checkpoint ID; pair, original/modified input and sample IDs; source/target trial IDs; complete histories and intervention position; original/modified context, canonical input and token hashes; source/split provenance and cohort fingerprint; original/modified probabilities; declared-base JS and signed changes; trained/untrained choice status; validity fields and cohort exclusions.

Source provenance is checked against known checkpoint/data hashes when available. Historical fields that did not exist are not fabricated. `export_cohort` and the shared CLI refuse existing destinations. The original Person 3 CLI now has a **two-line guard before inference** rejecting an existing summary or `.records.jsonl`; previously its INCOMPLETE/result writers could overwrite them. No scientific contributor logic was replaced. New artifacts are independently named under the M5 output directory.

The standalone CLI's original `--model-id` interface remains caller-supplied. Tests supply the actual saved tiny-checkpoint hash. The shared adapter/evaluator additionally derives and exports actual variant and loaded checkpoint identity; it does not certify an arbitrary external caller's model label or missing historical information.

## 11. Real evidence versus software-only checks

**Real-data evidence:** complete 96-target/73-pair membership reconciliation; canonical input/history reconstruction; both-tokenizer visibility for all 73 interventions; source/split fingerprints; historical sampled-error join insufficiency; two actual saved-B original/masked probability comparisons and deterministic controls. No full-size A research result or all-history neural evaluation is produced.

**Software-only evidence:** independent random tiny A/B models; six-pair CLI/library equality; pair mutation/duplicate/mismatch rejection; reference JS/sign examples; stochastic-control failure detection; sparse chronological baseline replay; changed-key win/loss/zero/missing rules; synthetic adjacent error joins. No optimizer or feedback-loss call occurs in new M5 fixtures.

The requested unchanged regression suite still contains its prior tiny training/backward and optional feedback-loss unit tests. They remain regression-only, write fresh temporary software artifacts, and do not enable a new M5 feedback-training experiment. No new feedback-training recipe, full-size/GPU training or matrix execution is introduced.

## 12. Tests, attempts, outputs and exact changed files

| Verification | Passed | Failures/errors | Skipped |
|---|---|---|---|
| Focused M5 suite | 22 | 0 | 0 |
| Person 3 + accepted M0-M4/shared/demo regressions | 214 | 0 | 0 |
| Full automated suite | 469 | 0 | 0 |
| Existing demo / live HTTP | Passed | 0 | n/a |
| Protected fingerprints and refs | Passed (documented two-line CLI guard) | 0 unexpected changes | n/a |

Initial 18-case attempt: **17 passed, one assertion failed** because the test expected an error message containing `alignment` while the correctly raised adapter error said `do not match`. The assertion was corrected; its invalid regex escape warning was also fixed. Four explicit win/loss/zero/missing cases were added; the next **22 tests passed in 123.58 seconds**. The 214 accepted regressions passed in **271.44 seconds**. The full suite includes the later source-exclusion/provenance and complete historical behavioural-join checks. No failed output was overwritten.

The full suite passed **469 tests in 387.65 seconds**, with **32 existing warnings**, zero failures/errors and zero skips. It includes the prior 447 tests plus 22 M5 cases. Runtime: CPU/offline, Python 3.13.0, PyTorch 2.15.0, Transformers 4.57.6. Torch test entry points and CLI test subprocesses use two-thread settings.

Exact M5 changes relative to the accepted M4 working state:

| File | Change |
|---|---|
| `biasformer/feedback_evaluation.py` | New thin cohort/fingerprint/reconstruction/export and audited evaluation wrapper around Person 3. |
| `biasformer/joint_adapter.py` | Canonical sorted action validation, duplicate request rejection and explicitly gated untrained software fixture factory. |
| `biasformer/joint_evaluation.py` | Complete-history replay for locked baseline targets, explicit chronological WSLS/coverage/provenance, authenticated behavioural joins and duplicate checks. |
| `biasformer/integrate.py` | Explicit selected/legacy feedback cohorts, manifest import/export and chronological/legacy baseline modes; reuse shared evaluation APIs. |
| `person3/evaluate_feedback.py` | Two-line existing-output guard only; contributor reconstruction/metric logic unchanged. |
| `tests/test_feedback_integration.py` | New 22-case feedback/cohort/CLI/metric/behaviour CPU suite using accepted fixtures. |
| `INTEGRATION_IMPLEMENTATION_CHECKLIST.md` | M5 verification and M6/M7 stop gate. |
| `reports/integration/M5_FEEDBACK_REPORT.md` | This report. |

M0-M4 source changes were already uncommitted; a raw diff against HEAD contains those earlier changes too. The table isolates M5. Previous reports/tests, matrix, objective/training modules, original label definitions and public demo source/defaults were not edited for M5.

New evidence is only in `output/integration/m5_feedback_20261123/`:

- `selected_test_cohort.json`, `selected_test_cohort.person3_pairs.jsonl`, `cohort_alignment.json`: declared real cohort and historical-set equality.
- `targeted.txt/.xml`, `targeted/feedback_evidence.json`: original 18-case attempt.
- `targeted_verified.txt/.xml`, `verified/feedback_evidence.json`: passing 22-case checks and detailed variant/control/provenance results.
- `regressions.txt/.xml`, `full_suite.txt/.xml`: accepted regressions and final suite.
- `demo_verification.txt`, `preservation_before.json`, `preservation_after.json`: demo/ref/file/runtime checks.
- `real_behavioral_audit.json`: additional exact source/input/adjacency validation using the historical forecast export; one first-trial target excluded, real source-error join n=0. This is a reuse audit, not new model inference or fresh performance evidence.
- New software temporary directories and subprocess CLI artifacts only. All `output/` artifacts remain Git-ignored.

The full-suite fixture checks some additional provenance/source validations added after the focused run; detailed focused evidence is not misrepresented as a whole new real-data performance export.

## 13. Demo and historical preservation

The existing `scripts/verify_demo.py` succeeded: “Trained BiasFormer bundle verified. Ready to launch.” The unchanged running demo returned HTTP 200 with its BiasFormer page.

Of **49 protected file fingerprints**, **48 remain byte-identical**. The sole difference is the explicitly documented two-line overwrite guard in `person3/evaluate_feedback.py`; removing exactly those guard lines reconstructs its original pre-M5 SHA-256. No historical checkpoint/result, original pair/metric/loss/analysis/baseline implementation or accepted M0-M4 test/report changed.

Preserved artifacts include both B checkpoint copies, pretrained base weights, frozen data/split/history files, accepted matrix and real fixtures, original notebook/results, public demo source/manifest/results, historical packaged feedback pairs/results and packaging script. The existing historical 73-pair result and feedback feature cache were not recomputed or overwritten by M5.

HEAD remains `0851872108bd6ecd194c7a709f9079f5bbe0566f`; local `main` remains `d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e`; branch remains `person5-integration`. There was no staging, commit, merge or push. All new evidence and temporary software artifacts use the unique M5 directory.

The narrow contributor-CLI guard is the only intended protected-source exception. Removing those two guard lines reconstructs the exact pre-M5 file fingerprint. No existing scientific contributor function or accepted M0-M4 test is part of that exception.

Exposure supplement: M5 re-inspected the already exposed demo cohort and performed two limited frozen-B diagnostics. It creates no fresh confirmatory test set. The accepted matrix/exposure ledger remains unchanged; additional exposure is recorded here.

## 14. Remaining scientific blockers

There is no new trained A checkpoint or recovered original fine-tuned B. Original Person 2 split archives and the separate prior Person 5 workspace remain unavailable. The current small/exposed cohort, including eight all-positive confirmation validation participants, does not support a final A/B scientific comparison or strong bias discrimination claim.

The selected-cohort mismatch and sampled-gap replay defects are addressed in the new declared modes. Historical reports retain their original populations/limitations. Real prediction-error sensitivity still lacks source forecasts; reversal adaptation still lacks annotations; numeric masking has no justified directional target. No causal learning, human-like adaptation or superiority result follows from nonzero divergence.

M4's training-readiness choices remain unresolved: authoritative population/context/exclusion rules, matched optimizer/sampling/weights/budgets, selection criterion, adequate per-task coverage, actual compute/memory and appropriate evaluation exposure/uncertainty policy. M5 does not choose or execute them.

## 15. M6 readiness recommendation and stop

**Yes: M6 pilot-readiness work is recommended after separate approval, within a clearly stated planning/CPU guard scope.** First resolve/pin checkpoint availability and source/target/split/context fingerprints, required per-task supervision, training and selection settings, feedback evaluation cohort and evaluation limitations. Define explicit pass/fail gates and compute/memory measurement requirements before requesting any pilot training. Existing exposed results cannot become fresh confirmatory evidence through renaming.

This recommendation is not authorization to train a pilot, enable feedback loss, run the matrix, provision GPUs or begin M6/M7. **Stopped after M5. Awaiting explicit authorization before M6 or M7.**
