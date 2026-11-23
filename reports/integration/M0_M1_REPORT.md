# BiasFormer M0/M1 verification report

Date: 23 November 2026 (Asia/Calcutta). Repository: `Sanidhyasharma03/Biasformer`.
Branch: `person5-integration`. Baseline and current HEAD: `0851872108bd6ecd194c7a709f9079f5bbe0566f`.

**Outcome:** M0's structural contracts, proposed matrix, frozen M1 cohort and exposure ledger are recorded. **The reference training protocol is still pending final approval; it is not frozen as an authorized training recipe.** M1 CPU contract validation passes for both architectures. No trained Model A performance has been established. M2 and later milestones were not started.

## M0: recorded protocol and unresolved decisions

`configs/person5/experiment_matrix.json` defines four objective profiles for each of A and B: choice; choice+reward; choice+supported classification/intensity; and joint. That is **eight independent configurations per seed**, each with its own checkpoint directory. Feedback weight is zero in every configuration and `training_authorized=false`.

The proposed synopsis reference is Peterson, up to five previous trials, 1,024 tokens, AdamW at 3e-5, effective batch 32 and early stopping on validation choice NLL. Approval of this reference remains pending. Microbatch/accumulation, epochs/patience, weight decay/schedule, task sampling, authoritative training population and base revision must be resolved before any run. The matrix does not invent values for these unresolved settings.

Historical notebook settings are recorded separately: Adafactor at 3e-5, batch 1 with accumulation 8, effective batch 8, three epochs, patience 1 and 10% warmup. Its parameter groups apply CFG weight decay 0.01 outside bias/norm and 0 inside them. Notebook execution and historical output provenance issues remain as documented in the master audit; the notebook was not executed or edited.

Canonical sample IDs use the existing JSON array of experiment, participant string and integer trial ID; participant assessments use the literal `assessment` in place of trial ID. Legal actions are the sorted displayed keys, with a choice label indexing exactly that order. Trial inputs and retrospective participant-assessment inputs remain distinct. Missing targets are masked individually. Anchoring/framing remain unavailable rather than becoming negative labels.

The matrix records input fields/cutoffs, history alignment, length policy, target masks, checkpoint identity, provenance requirements, proposed matched seeds 42/43/44, and an isolated common-head initialization seed 137. Only seed-42 software checks were executed. A/B data sampling and multi-seed training were **not** executed. An exposure ledger marks existing demo train/validation/test cohorts and inspected historical results as exposed development evidence, unsuitable for fresh confirmatory claims.

## Frozen real-data cohort and fixture provenance

The existing `output/final/data` files and split manifest were preserved, not regenerated. The M1 cohort has **1,002 rows and 570 experiment/participant units**, participant-disjoint across splits: train 667/379, validation 168/96, test 167/95 (rows/participant units). Every present assignment agrees with the original local manifest. Canonical sample IDs and ordered split-ID digests were checked. This does not establish identity with Person 2's original training population; its split archives remain missing.

Split-manifest SHA-256: `4f777a82909f0c78f1939ca2ab2652754cdf96667d24223e1bb015b8b4058846`.

A tracked fixture, `tests/fixtures/m1_real_inputs.json`, contains three deterministic real choice targets with completed histories and one permitted assessment example for each supported bias. It also retains the source raw-trial windows needed for mutation checks. These rows are members of the frozen test JSONL, whose fingerprint is checked. Fixture SHA-256: `51e01f1706696e07e5ba179d8708b34eb2154ea37dfa8e5ad095bb8ad3e1eef1`. Fixture choice rows, in the order used by both variants:

| Peterson participant | Target trial | Retained history trial IDs | Ordered legal actions |
|---|---|---|---|
| `11461` | 4 | `[2, 3]` | `['G', 'N']` |
| `12343` | 10 | `[8, 9]` | `['E', 'S']` |
| `12617` | 7 | `[5, 6]` | `['C', 'V']` |

The same five fixture rows, labels, action order and retained histories enter both variant tests. Inputs differ only through the defined rendering/tokenization architecture. Full-size inference uses the same first two choice targets in both variants. Fixture classification outputs on assessment rows have no legal-action interpretation and are never evaluated as choice performance.

## M1: verified tokenizer, pooling and output contracts

| Check | Model A | Model B |
|---|---|---|
| Cognitive flag | false | true |
| Rendering | Plain separators | Six cognitive roles |
| Tokenizer length | 50,368 | 50,374 |
| Embedding rows | 50,368 | 50,432 (64-row alignment) |
| Pooling | Last non-padding, closing `[SEP]` (50282) | Exactly one `[CURRENT_DECISION]` (50373) |
| Full-size hidden dimension | 768 | 768 |
| Five-row tiny-fixture output | `(5, 2)` | `(5, 2)` |
| Two-row full-size output | `(2, 2)` | `(2, 2)` |
| Probabilities | Finite, sum to one | Finite, sum to one |
| Fixture token lengths | 256, 280, 463, 174, 140 | 259, 283, 466, 177, 143 |

A has no cognitive-role special-token additions. B registers exactly these six tokens; no `[AI_ADVICE]` or `[INITIAL_BELIEF]` role is implemented:

| Token | ID |
|---|---|
| `[INSTRUCTION]` | 50368 |
| `[STATE]` | 50369 |
| `[OPTIONS]` | 50370 |
| `[PREVIOUS_ACTION]` | 50371 |
| `[PREVIOUS_OUTCOME]` | 50372 |
| `[CURRENT_DECISION]` | 50373 |

Tokenizer vocabulary fingerprints: A `723c223c839224e88be148275579b9c4e19738fa6b3a8400ac584e8761d79b67`; B `25b1bd7aeed9ac4149361b406818f869b716d3c52c28087d70ebd3df04b745aa`.

Both authentic tokenizers were audited on the entire frozen cohort with identical histories and no truncation:

| Split | Rows | Max A tokens | Max B tokens | Common rejections |
|---|---|---|---|---|
| train | 667 | 543 | 546 | 0 |
| val | 168 | 439 | 442 | 0 |
| test | 167 | 519 | 522 | 0 |

A deliberately oversized fixture fails for both collators. The common length-audit helper never mutates histories or silently trims one variant. Five-history data preparation and a future trimming policy remain unapproved.

## Data leakage and masking checks

For each of the three real choice targets and both variants, changing the current choice/reward and future state/action/reward leaves current token IDs unchanged. Changing immediately previous feedback changes the input, providing a positive control. The raw builder's reconstructed current input matches the frozen disk input after JSON tuple/list canonicalization.

The existing context adapter rejects current/future trial IDs in history and duplicate/nonchronological history IDs. Invalid current actions fail raw preparation. Unsupported action counts, duplicate action keys and out-of-range choice labels fail explicitly. Missing targets leave input token IDs unchanged and receive false masks; an all-missing-target batch has zero objective. Assessment rows do not supervise choice/reward, and unsupported anchoring/framing slots are masked.

These are deterministic checks over the recorded real fixtures plus identity/length/mask checks over the complete frozen cohort. They are **not a proof of timing correctness for the unavailable original corpus**, and they do not make retrospective bias assessments into pre-decision predictions.

## Gradients, initialization and save/reload

Parameterized CPU backward checks cover both variants and all four objective profiles on a random two-layer, hidden-32 ModernBERT with the authentic tokenizer and safe fixture targets. Enabled heads and shared embeddings receive nonzero gradients; disabled objectives contribute zero head gradients; masked unsupported bias slots receive zero gradients. The weighted objective equals the declared sum. No optimizer step occurs in these new gradient checks, and fixture `trained_tasks` stays empty. This is M1 software verification, not completion of later task-training milestones.

An optional `head_seed` argument isolates common-head initialization from B's embedding-resize RNG consumption. Tests verify bitwise-identical common heads, equal original base embeddings and independent A/B parameter storage. Existing callers retain their old default RNG behavior; the saved B demo is never reinitialized.

Separate tiny A/B save/reload fixtures retain exact choice logits, vocabulary, variant identity and untrained status. Wrong requested variants and opposite-variant Person 2 imports fail explicitly. Same-size vocabulary-ID tampering is rejected using the newly saved vocabulary fingerprint. New saves include variant/pooling/tokenizer/embedding identity; the optional `expected_cognitive` loader argument enforces requested A/B identity. Legacy checkpoints remain loadable with structural checks; missing historical fingerprints cannot be retroactively supplied without rewriting them.

## Checkpoint availability and preservation

- **Original trained Model A:** unavailable. Full-size A checks use the existing pretrained base with **untrained prediction heads**, explicitly labeled software-only. No A accuracy, NLL or other performance metric was computed.
- **Original Person 2 fine-tuned Model B:** unavailable.
- **Existing Model B demo:** `output/final/demo/model/joint.pt`, SHA-256 `2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce`. Loaded with its actual saved history-two/1,024-token configuration, frozen encoder and six declared trained tasks. It was not treated as the synopsis fine-tuned reference.
- **Pretrained base:** `output/person5/pretrained/model.safetensors`, SHA-256 `0a451cc20c2f8d1029dba4e2352c77c905474e27512d15a56565d4f6a740e9e3`.
- **Original split archives and separate prior Person 5 workspace:** unavailable, recorded as unresolved handoffs rather than fabricated.

All **12 fingerprinted historical files** are unchanged, including both B checkpoint copies, the pretrained base, data/split/history manifests, split JSONLs, notebook and historical CSVs. Local `main` remains `d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e`. HEAD remains the baseline. There were no commits, merges or pushes.

The existing bundle verification script passed using the updated loader. The running demo returned HTTP 200 with its BiasFormer page. No public demo code, configuration, examples, results or trained checkpoints were changed.

## Tests and verification outputs

| Check | Passed | Failed/errors | Skipped |
|---|---|---|---|
| Targeted M0/M1 suite | 20 | 0 | 0 |
| Focused cached-trainer regression | 1 | 0 | 0 |
| Final full automated suite | 358 | 0 | 0 |
| Existing trained-demo verification | Passed | 0 | n/a |
| Historical-file and branch preservation | Passed | 0 | n/a |

The final full suite includes the previous 338 tests and 20 new cases, took 87.69 seconds and emitted 32 warnings from existing pandas/insufficient-metric fixtures. The full suite's pre-existing tiny synthetic training tests run only inside new temporary directories; neither full-size ModernBERT variant was trained.

Verification history is preserved: the first targeted attempt had 17 passes and two failures caused by tuple-versus-JSON-list equality in the test assertion; canonicalizing the comparison fixed it. The first full run had 357 passes and one regression because the cached trainer's target-only placeholder erased legal actions. Preserving the row's original action list fixed that incompatibility without changing cached features, target tensors or objectives. The focused regression and final full suite then passed. No failed logs were overwritten.

New outputs are under `output/integration/m0_m1_20261123/`:

- `targeted_tests.txt/.xml`, `contract_evidence.json`: first-attempt history.
- `targeted_verified.txt/.xml`, `verified/contract_evidence.json`: passing targeted checks and detailed identities/IDs/lengths.
- `full_suite.txt/.xml`: initial full-suite regression record.
- `cache_regression.txt/.xml`: focused passing regression.
- `final_suite.txt/.xml`: final 358-test passing run.
- `demo_verification.txt`: successful existing-bundle check.
- `preservation_before.json`, `preservation_after.json`, `environment.json`: hashes, refs, HTTP status and runtime/package versions.
- `full_suite_tmp/`, `regression_tmp/`, `final_suite_tmp/`: new temporary synthetic-test artifacts only.

The `output/` directory remains Git-ignored. Existing output locations were not reused. Optional local assets are required for authentic-tokenizer/full-cohort/full-size checks; absent assets cause explicit skips, never an unnoticed synthetic substitution. **No such skips occurred on this machine.** Re-running with an evidence environment variable requires a fresh path because evidence overwrite is rejected.

## Exact implementation file summary

| File | Change |
|---|---|
| `configs/person5/experiment_matrix.json` | New proposed eight-run matrix; contracts, cohort fingerprints, exposure ledger, seeds and unresolved handoffs. |
| `tests/fixtures/m1_real_inputs.json` | New deterministic real source/target fixture with provenance and raw cutoff windows. |
| `tests/test_two_variant_contract.py` | New 20-case parameterized CPU verification, optional detailed evidence output and explicit missing-asset skips. |
| `biasformer/joint_model.py` | Optional isolated head seed; variant/tokenizer identity in new saves; structural legacy validation; requested-variant and vocabulary-tampering guards. |
| `biasformer/joint_data.py` | Common two-tokenizer length audit and collator rejection of unsupported action spaces/labels. |
| `biasformer/cached_training.py` | Preserve original legal actions in target-only collation placeholders for compatibility with the stricter contract. |
| `INTEGRATION_IMPLEMENTATION_CHECKLIST.md` | Record authorized M0/M1 work and verification, leaving later milestones unchecked. |
| `reports/integration/M0_M1_REPORT.md` | This report. |

`INTEGRATION_MASTER_AUDIT.md` was already an untracked deliverable from the preceding review and remains unchanged in this implementation. The notebook, Person 2 extracted module, shared trainer, original contributor modules and public demo were not edited. No duplicate model/data/training implementation or automatic training runner was introduced.

## Remaining blockers and next recommendation

1. Approve the synopsis reference versus the historical notebook recipe, then resolve the remaining training hyperparameters, base revision and population identity. The proposed reference is not an executable approved training protocol.
2. Obtain original A/B checkpoints, tokenizers, histories and aligned predictions; obtain original split archives; recover the separate Person 5 workspace if it is still needed. Otherwise explicitly approve a new reproduction and its provenance.
3. Preserve the exposed-demo limitation. Confirmation validation has one class and very few labels; the existing cohort is insufficient for strong discrimination claims or final superiority claims.
4. Before any later ablations, fix cached-trainer weight-aware capability flags and task sampling. The M1 compatibility change does not solve those previously audited issues.
5. Before later feedback/baseline comparisons, reconcile CLI versus packaged target/pair cohorts and replay chronological baselines; prediction-error sensitivity currently lacks adequate adjacent joins. These remain outside M0/M1.

**Recommended next milestone, only after approval:** M2 CPU reward-contract verification using the existing head/adapter/normalizer: train-only normalization, missing-target masks, original-unit prediction/error checks and keyed artifact provenance for both variants. This can proceed as a limited software check while the original checkpoint handoff is pending. Full-model training, bias training, feedback integration, experiment execution and publication remain separate approvals.

**Stopped after M0/M1. Awaiting approval before any M2 work.**
