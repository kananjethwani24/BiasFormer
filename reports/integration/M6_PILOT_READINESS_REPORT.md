# M6-A pilot-readiness preparation and CPU preflight

23 November 2026 (Asia/Calcutta). Branch: `person5-integration`.

**Outcome:** M6-A preparation is complete. CPU preflight and all 494 automated
tests pass. This is not a trained A/B comparison or authorization to run one.
The proposed recipe remains pending approval. Confirmation supervision fails
the proposed bias-stage gates, and measured research resource requirements are
not yet available. No M6-B, GPU experiment, full-size optimizer run, research
matrix, dataset regeneration, commit, push or merge was performed.

## Saved integration and authority

Before any edits, local HEAD and the actual Git remote branch both resolved to
`f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6`. The working tree was clean and branch
was `person5-integration`. Remote/local main was
`d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e`. The preservation push succeeded;
M6-A did not proceed on an assumed backup. Implementation, M0–M5 reports,
checklist and eight-profile matrix were inspected; the synopsis was not used
as a source of execution defaults.

Original trained A, original Person 2 fine-tuned B, original split archives and
the separate earlier Person 5 workspace remain unavailable. The local B demo
is frozen pretrained ModernBERT-base with trained heads, history two/1,024.
Its checkpoint SHA remains
`2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce`.
It is not substituted into A or used as B's initialization in the proposal.
The common pretrained snapshot is available locally, pinned by content hashes;
its upstream Hub revision is unknown and is not fabricated.

## Concrete proposed recipe and trainer choice

The complete proposed settings, stages, commands, resources, dataset derivations
and gates are in `docs/M6A_EXECUTION_PLAN.md`; machine-readable settings and all
eight independent `JointConfig` files are under `configs/person5/m6a/`.

**Recommend a matched frozen-encoder, cached-CPU first pilot**, starting with
A choice versus B choice on seed 42, on the immutable exposed development cohort.
Use AdamW LR 5e-4, weight decay .001, encoding batch 4, head batch/effective batch
32, accumulation 1, no schedule, norm clip 1, at most 30 epochs, validation every
epoch and patience 5. Minimize the existing weighted validation score, requiring
improvement >1e-5. Choice-only selection is NLL; mixed selection includes train-
normalized reward Huber, bias BCE and intensity MAE/4. Keep feedback weight zero.

Use identical canonical rows, order, masks and legal actions in each A/B pair,
separate encoders/caches/checkpoint paths, matched seed 42 (later 42/43/44), and
isolated common-head seed 137. Seed Python/NumPy/Torch before model construction,
then let the existing cached trainer seed dropout and its dedicated replacement
sampler. Do not initialize B from the trained demo. Histories remain two, maximum
length 1,024, with no truncation; shared length rejection if either variant fails.
This is a proposed history-two overlay requiring approval, not an amendment to
the frozen M0 history-five reference matrix.

| Implementation inspected | Actual behavior and disposition |
|---|---|
| Live `joint_training.train` | AdamW, LR default 3e-5, decay .01 from optimizer default, batch 8, uniform eligible rows without replacement, three epochs/patience one by default, improvement >0. Not selected. |
| Cached `train_cached` | Frozen encoder; LR 5e-4/decay .001; encoding batch four, head batch 32, group-balanced replacement draws; default 100 epochs/patience 15. Selected explicitly with 30/5 overrides. |
| Historical notebook | Colab/T4, Adafactor/AMP, historical uploaded splits and settings. Inspected statically, not executed or reused as the new runner. |
| New preflight | Loads accepted configuration/data validators, target eligibility and sampling helpers; cannot construct an encoder or call training. |

Cached group balancing changes task exposure across profiles. A/B fairness is
within a profile; cross-profile contrasts include that sampling difference.
Frozen features support a representation/head study, not a full encoder
fine-tuning or shared-gradient-learning claim. These limitations are explicit.

## Dataset, source and supervision checks

The authoritative *proposed pilot* population is the unchanged M1 cohort:
1,002 rows and 570 experiment/participant units, all already exposed. Saved
participant assignments, hashes and row IDs are reused, not regenerated. This
does not authenticate the original Person 2 cohort. No new evaluation cohort
was created or promoted to confirmatory status.

| Split | Rows | Participant units | Choice | Reward | Confirmation | Overconfidence |
|---|---:|---:|---:|---:|---:|---:|
| Train | 667 | 379 | 384 | 300 | 27 (4 negative/23 positive) | 256 |
| Validation | 168 | 96 | 96 | 68 | 8 (0 negative/8 positive) | 64 |
| Exposed test | 167 | 95 | 96 | 77 | 7 (1 negative/6 positive) | 64 |

The preflight audits each canonical trial against complete keyed histories:
sample/experiment/participant/trial identity, sorted displayed legal actions,
correct chosen index, same-decision scalar reward and missing mask, chronological
preceding action/outcome/history-position alignment. The first history element
is a legal-action **position**, not a source trial ID; retained trial IDs are
reconstructed from the source history and exported separately. Nonempty feedback
without the audited reward grammar fails. Canonical validation enforces separate
assessment units, masks and unsupported anchoring/framing slots. Full M0–M5
regressions additionally reconstruct real assessments from permitted sources and
verify input timing, label exclusion and gradients on software fixtures.

Both authentic tokenizers audit all 1,002 rows with no common length exclusions.
A vocabulary is 50,368; B is 50,374, with the six roles at 50,368–50,373.
Vocabulary hashes match the accepted M1 values, and declared pooling is final
SEP for A versus current decision for B. Actual encoder pooling/hidden-state,
checkpoint identity/reload and both-model objective contracts are covered by
the accepted regressions, not inferred solely from token counts.

Reward normalization preview reuses Person 3 `RewardNormalizer.fit` on 300 train
targets only: mean 12.92500019, population scale 19.82704926. No validation/test
fit or model mutation occurs. Disabled objectives do not become trained merely
by being enabled; new run previews have `trained_tasks=[]`. Existing trainer
metadata tracks actual optimized draws, unique samples/participants and updates.
The selected checkpoint must pass task-coverage gates before later claims.

`preflight.json` freezes exact plan/config hashes, base/tokenizer/config/source/
demo fingerprints, ordered target IDs, per-row input/target hashes, retained
history IDs, canonical split hashes, normalization preview and task coverage.
Local evidence is under `output/integration/m6a_preflight_final_20261123/`.

Source metadata audit counted 60,092 JSONL session rows, Peterson 13,735, Jansen
3,192, and Garcia exp1–4 87/87/86/86. These are not new eligible-trial or distinct-
human counts. Larger-data commands in the execution plan explicitly use new
directories, existing pure Person 1 functions and shared prepare. They were not
executed. The current prepare CLI is permissive for unsupported reward formats;
strict reward and common-tokenizer audits remain required before a new release.
Larger bias source fits/`three_bias_observations.csv` are missing locally; the
existing label builders can derive them only with separate authorization.

## Stage gates and resource decision

Stages are (1) choice A/B, (2) choice+reward A/B, (3) choice+supported bias A/B,
(4) joint A/B, (5) all eight profiles on matched seeds after separate approval.
The first two profiles have at most 360 updates/run; bias/joint have at most
630, using a 30-epoch ceiling. Stop on insufficient supervision, invalid
provenance, nonfinite results, OOM, overwrite risk, missing artifacts or invalid
capability metadata. Do not require an architecture to win in order to pass.

The current choice/reward count and participant gates pass. Stage 3/4 research
gates fail: confirmation train has <5 negatives, validation has zero negatives
and <10 assessments. Do not drop confirmation silently or weaken validity rules.
The current cohort cannot establish bias discrimination. Cross-endpoint clustered
uncertainty and a credible prospectively reserved evaluation cohort are further
full-study gates. See the execution plan for every threshold and endpoint.

Observed host: Intel i3-1115G4, 2 cores/4 threads, 7.73 GiB RAM, about 0.9–1.1 GiB
free during audit, Intel UHD; PyTorch 2.15.0+cpu, CUDA unavailable/zero devices.
Local tests/demo work, but an occupied 8-GB laptop is not the recommended research
host. Recommend a persistent CPU host with >=16 GiB, preferably 24–32 GiB RAM,
and >=20 GiB free disk for three-seed checkpoints. A/B should run sequentially.

Arithmetic only: base FP32 weights 0.555 GiB; complete cohort cached vectors
2.94 MiB per variant; 24 checkpoint files approximately 13.3 GiB. Activations,
runtime, source tables and temporary copies add memory. No peak/RSS/throughput
or training-time benchmark was measured. The cached path is CPU-oriented and
does not transfer token tensors/features to CUDA. A future live GPU protocol
requires its own approved settings and measurement; do not combine defaults.
Colab resource availability varies ([official FAQ](https://research.google.com/colaboratory/faq.html));
no connected account/runtime allocation was verified. The plan contains safe
future benchmark/inventory commands, explicitly unauthorized until approval.

## Safe execution tooling and remaining boundaries

`python -m biasformer.pilot_preflight` defaults to dry-run; `--mode train` fails
before loading configuration/data or writing output. Only a new
`output/integration/m6a_*` audit directory is accepted. Config/run outputs must
remain repository-relative, non-escaping and isolated under
`output/pilots/m6_proposed`; existing outputs, duplicate paths and resume are
rejected. Symlink/junction escape rejection is tested on Windows.

This adds no parallel trainer or reward/bias framework. It reuses `JointConfig`,
`load_parts`, canonical validators, both-tokenizer length audit, existing
sampling/task helpers and the original normalizer. Existing sources/trainers,
contributor code, label definitions, matrix, splits, checkpoints and demo are
unchanged. Cached best weights are restored before saving; strict checkpoint
load authenticates variant/tokenizer/config. Regression tests cover these
contracts. There is no optimizer/RNG resume state; inference reload is not exact
training continuation. Preflight safely rejects resume rather than inventing it.

The execution plan provides exact proposed training API calls and evaluation
commands. Those calls have not been executed on a research model. A selected-run
dispatch with approval/request/coverage pinning must be reviewed in M6-B before
any launch. The new module deliberately contains no training dispatcher; merely
editing a config flag cannot enable one. Frozen M6-A configuration proposals
should be retained as the approval record, with a separately approved execution
request later. This is an execution gate, not a claim that real training passed.

## Verification

| Check | Result |
|---|---|
| Remote preservation SHA/branch and initial clean state | Passed |
| Real CPU preflight, all eight configs | Passed, training remains disabled |
| New preflight safety tests | 25 passed, zero failures/errors/skips |
| Full automated suite, including accepted M0–M5 regressions | 494 passed, 32 existing warnings, zero failures/errors/skips; 445.27 s (includes all 131 focused M0–M5 tests) |
| Existing trained B demo | Passed: trained bundle verified; live HTTP 200 with BiasFormer page |
| Historical/source preservation | 214/215 start fingerprints unchanged; sole expected change is the checklist; zero historical artifact changes; local/remote HEAD and main unchanged |

The first new targeted run had 23 passes and one skip because Windows denied
symbolic-link creation. The test now exercises the same escape check using a
native junction; the subsequent 24 cases and full suite pass without skips.
The final real-audit/config-persistence assertion brings the targeted count to 25; the final full suite passes 494. The earlier full run passed 493 before that additional assertion. No production gate or test assertion was weakened. The full suite's existing
tiny synthetic optimizer/checkpoint tests remain software-only; no full-size
optimizer or research pilot was run. Source/notebook metadata inspection needed
an explicit UTF-8 read on Windows; the successful audit is saved separately.

Evidence directory: `output/integration/m6a_readiness_20261123/` contains test
logs/XML, source/resource metadata, hardware inventory, preservation snapshots
and demo verification. Output files stay ignored; historical results are not
overwritten. New preflight outputs are in their separately named directory.

## Exact changed-file summary

| Path | Change |
|---|---|
| `biasformer/pilot_preflight.py` | New CPU audit and unconditional training rejection; existing APIs reused |
| `configs/person5/m6a/pilot_plan.json` | Pending recipe, eight runs, hashes, seeds and independent output paths |
| `configs/person5/m6a/A_choice.json`, `B_choice.json` | Independent choice-only proposals |
| `configs/person5/m6a/A_choice_reward.json`, `B_choice_reward.json` | Independent reward proposals |
| `configs/person5/m6a/A_choice_bias.json`, `B_choice_bias.json` | Independent supported-bias proposals |
| `configs/person5/m6a/A_joint.json`, `B_joint.json` | Independent joint proposals; feedback zero |
| `tests/test_pilot_preflight.py` | 25 CPU safety/configuration/alignment and persisted-config cases, no encoder optimization |
| `docs/M6A_EXECUTION_PLAN.md` | Proposed recipe, exact future commands, dataset/compute plans and gates |
| `reports/integration/M6_PILOT_READINESS_REPORT.md` | This report |
| `INTEGRATION_IMPLEMENTATION_CHECKLIST.md` | Current authorization/status and M6-A gates; historical milestones retained |

That is 14 files: 13 new and the checklist updated. None are staged, committed
or pushed. No existing production source is modified.

## Approval decisions and stop

Approve or revise (1) the frozen cached-CPU recipe, (2) history two on the existing
exposed cohort for an engineering/development first pair, (3) the target host and
a measured resource pilot, and (4) later dataset derivation/confirmation coverage
and evaluation-population policies. Original handoffs remain required for an
original-result reproduction claim; explicitly approved matched new training
can instead be a distinct reproduction study.

**Stop after M6-A.** No authorization to execute the proposed training snippets,
M6-B, GPU work, feedback training, the matrix or M7 is implied by this report.
