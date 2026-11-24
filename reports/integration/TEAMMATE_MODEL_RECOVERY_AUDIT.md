# Teammate trained-model recovery audit

Date: 23 November 2026 (Asia/Calcutta). Read-only investigation of existing
artifacts; this report and new ignored audit evidence are the only outputs.
Branch: `person5-integration`, HEAD
`f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6`.

**Decision: pursue checkpoint handoff and reuse before considering training.**
The notebook contains concrete historical evidence that both trained choice
checkpoint folders existed on the teammate's machine. Original A/B weights are
not in the currently accessible Git branches/history, Git LFS references or
GitHub Releases, and were not found in the inspected local project locations.
That is an artifact-availability finding, not evidence that training was never
performed, that the teammate's files are lost, or that retraining is necessary.
The highest-priority next action is to obtain those existing folders from the
teammate's Windows workstation and/or Google Drive.

This investigation supersedes any inference in the M6-A proposal that new
training is the immediate next integration step. M6-A files are preserved as
pending proposals, not activated or changed. No retraining is recommended here
merely to replace a missing handoff.

## 1. Remote recovery search and its limits

The repository is **private**. Authenticated GitHub API requests succeeded;
an unauthenticated 404 is not proof that an artifact/repository is absent.
The existing credential was used in memory only, never printed or saved.

| Remote branch | Verified head |
|---|---|
| `biasformer-complete` | `f61faa5a74615b347763c6a4ed3ce5a2ac98dbe9` |
| `configure-selected-experiments` | `d021f28ed0bd4e6a74109e818110efea2a47e029` |
| `dataset` | `b5c710b3fdc1bdd0120d33f4374f2e8ed920ce24` |
| `main` | `d95cab87720805f48c5a6e4e7dd7f46bf7a7f46e` |
| `person-3-reward-feedback` | `92626af4c75e5abd8078672837015e8022661793` |
| `person3-reward-feedback` | `9e64fec3d221dfdfa4c3a87a919dab8d8e4a63e9` |
| `person5-integration` | `f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6` |

A new independent, unfiltered bare clone was inspected without fetching into
or changing the working repository's branch refs. All **26 reachable commits**
and **322 reachable blob versions** were inventoried, including deleted historical
paths and actual blob contents/sizes. No original ModernBERT `best.pt`, prediction
`.npy`/`.npz`, data ZIP/Parquet or source-row pickle was present. The largest
reachable blob is a ~4 MB Person 3 split manifest; no ~569 MiB model is embedded
under an unexpected filename. The notebook is ~862 KB and contains recorded
outputs, not serialized backbone weights.

Git LFS is installed. An initial `lfs ls-files --all` against the existing partial
clone failed on a missing object; that failure was not interpreted as absence.
The complete bare clone's LFS scan succeeded with no entries, and direct pointer
signature scanning found **zero reachable LFS pointers**. No downloadable LFS OID
for either original model was found. This cannot enumerate orphaned server LFS
objects without pointers or deleted/unreachable Git history.

Authenticated API lists show **zero Releases and zero tags**, including the
accessible release inventory; no release assets are available to recover. This
does not cover another repository, an unshared Drive folder, an expired Colab
runtime, private teammate storage, deleted branches or inaccessible artifacts.
No connected Google Drive/Colab account or share URL was supplied.

Relevant history: `3f08178` uploaded the Person 2 notebook/results;
`f61faa5` is the complete-project branch tip; `92626af` and `9e64fec` contain
Person 3 source/report handoffs; `e3dcc27`, `e45de4e`, `d95cab8` contain Person 4
model/schema history; `9d73c6c`, `0851872` and `f72a675` contain the shared
integration/demo and M0–M5 work. Historical deleted Person 4 weights were found
and inspected in memory, but are not original A/B weights.

Repository documentation across reachable versions yielded no trained-A/B
download URL or Drive share ID. The named Hugging Face model is the **pretrained
base**, not the teammate's trained choice checkpoint. Source-root searches of
the current project and `E:/POMEEL` found no original `best*.pt`/prediction arrays;
generated software-test models are excluded from research availability claims.
This was not an exhaustive search of every disk/account on the teammate's machine.

## 2. Exact notebook recovery leads

References below use **zero-based notebook cell indices** in
`ModernBERT_Research_Final_Working_ModelB.ipynb`, matching the saved audit evidence.
Cells were read as JSON/text; none were executed.

| Artifact / location | Recorded evidence and present status |
|---|---|
| `C:\Users\ASUS\Desktop\BiasFromer\biasformer_out\modelA_baseline\best (1).pt` | Cells 5–8: exists, ~568.50 MiB, successfully loaded dictionary with `state_dict`, `cog`, `cfg`; printed `cog=False`. Strong historical existence evidence; file itself not supplied here. |
| `...\modelA_baseline\best.pt` | Cell 60 lists ~568.51 MiB alongside `best (1).pt`; cell 59 records best-save, early stopping and completed evaluation. Preserve **both** versions: they may be different trained runs. |
| `C:\Users\ASUS\Desktop\BiasFromer\biasformer_out\modelB_cognitive\best.pt` | Cells 61/63 list ~568.69 MiB, tokenizer, history and four prediction arrays. Both-model result tables and combined histories exist in saved outputs. Actual file/config has not been inspected here. |
| `/content/drive/MyDrive/biasformer_out` | Cell 14 output: Drive mounted and folder exists. This is a recovery lead, not a verified current listing or proof that both model folders were copied into it. Ask teammate to check it first. |
| `/content/biasformer_out` | With `OUT=os.path.join(os.getcwd(),'biasformer_out')`, this would be the runtime-local destination in Colab. Cell 65 records it absent in that saved check. Runtime-local and Drive-backed folders are distinct. |
| `OUT/modelA_baseline/`, `OUT/modelB_cognitive/` | Cell 43 saves checkpoint and tokenizer **in the same model directory**, with `history.json`. On the recorded Windows session `OUT` is `C:\Users\ASUS\Desktop\BiasFromer\biasformer_out`. |

**A misleading failed lookup is explained:** cell 62 checks `best(1).pt` (no
space), while the successful cells and directory listing say `best (1).pt`
(with a space). Its `File exists: False` does not contradict the successful
load or prove that the actual file was missing.

Saved Model A completion evidence (cell 59): epoch 1 train loss .5738,
validation-subset NLL .5356, best checkpoint saved; epoch 2 train loss .5315,
validation NLL .5510, early stopping; subsequent evaluation on all four sets and
“Model A training and evaluation complete.” Network-retry messages occur during
later model loading; the recorded output ultimately reaches completion. This is
historical notebook evidence, not a newly reproduced training result.

Model B evidence is the saved directory listings, prediction-array shapes,
combined histories and result tables. The currently saved execution path in
cell 59 trains **only A**, while B is loaded from previous results/kernel state.
It therefore does not independently document the complete original B training
session. Request B's actual `history.json` and checkpoint metadata rather than
inferring its optimizer/configuration from A or current notebook flags.

### Saved configurations are not all the same

The successfully loaded **A `best (1).pt`** printed configuration (cell 7) records
seed 42; ModernBERT-base; history 5; length 1,024; margin 16; 1,200 train
participants, up to 40 trials each; early-stop subset 200 participants x25;
train batch **8**, accumulation **4** (effective 32), eval batch 32; LR 3e-5,
decay .01, warmup fraction .1; maximum three epochs, patience one, dropout .1.
Pilot batch 8/accumulation 1 is also printed. **This is an embedded saved-checkpoint
configuration printout**, distinct from the latest source settings.

Cell 13's later executable CFG instead sets batch **1**, accumulation **8**,
eval batch 1 for an RTX 3050 4-GB session. Cell 43's executable trainer uses
Adafactor with explicit decay groups, warmup/linear scheduling and CUDA AMP.
The methodology Markdown describes AdamW/effective 32. The `cfg` dictionary
alone does not identify the optimizer actually used in an earlier run. Request
both checkpoint histories and run-source/version information to resolve this;
do not silently treat these runs/configurations as identical.

### Predictions and results

Each original model folder is recorded to contain:

| Exact filename | B shape recorded in cells 10–11; A/B listing evidence |
|---|---:|
| `pred_peterson_val.npy` | `(109575, 2)`, float32 |
| `pred_peterson_test.npy` | `(110935, 2)`, float32 |
| `pred_ruggeri_test.npy` | `(14222, 2)`, float32 |
| `pred_wulff_desc_test.npy` | `(2376, 2)`, float32 |

These are original **choice probabilities**, not rewards/bias predictions.
`PRED_A`, `PRED_B`, `HIST_A`, `HIST_B`/combined `PRED`/`HIST` are notebook variables;
their printed existence is not an array export embedded in the notebook.
Cell 43 uses `OUT/{tag}/pred_{name}.npy` and `np.save`; its cache acceptance checks
only shape. Authentication needs original ordered row IDs/content and checkpoint
identity, not merely a matching row count.

`results_all.csv`, `results_within_experiment.csv` and saved plots **are actually
committed**, along with table/interval outputs in the notebook. They are usable
as attributed recorded results, not weights or row-level prediction arrays.
For example the primary Peterson-test table records A accuracy ~.7255/NLL .5315
and B ~.7241/NLL .5302. These are choice-only recorded results; this audit does
not validate those scores against recovered checkpoints or claim B superiority.

`OUT/rows_v3.pkl` records prepared `DATA` rows, including sampled training and
early-stop/evaluation row orders. Notebook input paths are
`dataset_zips/train (2).zip`, `val.zip`, `test.zip`, extracted to
`data/train/train.parquet`, `data/val/val.parquet`, `data/test/test.parquet`.
`OUT/pilot_report.csv` is the expected pilot report. Within-experiment folders
are `within_ruggeri_modelA_baseline`, `within_ruggeri_modelB_cognitive`,
`within_wulff_desc_modelA_baseline`, `within_wulff_desc_modelB_cognitive`, using
the same `best.pt`/tokenizer/history convention. Their completion/weights are
not established by the aggregate CSV alone; request them only if reproducing
the optional within-experiment comparisons is in scope.

## 3. What trained components are actually available

Checkpoint metadata was loaded on CPU with `weights_only=True`; no optimizer or
notebook code was invoked. Existing full-size weights were not rewritten.

| Component | Actual trained status / reuse boundary |
|---|---|
| Original teammate Model A | Historical trained choice model evidenced above; actual weights currently unavailable in inspected stores. No original shared reward/bias/intensity heads evidenced by its `NextChoiceModel` training. |
| Original teammate Model B | Historical trained choice model evidenced by listings/results; actual weights/config presently unavailable. Six-role choice architecture, not evidence of an original joint multitask checkpoint. |
| Local `output/final/demo/model/joint.pt` and identical `output/final/run/best/joint.pt` | Actual available trained heads: `choice`, `reward`, `bias:confirmation`, `bias:overconfidence`, `intensity:confirmation`, `intensity:overconfidence`. Frozen encoder, history two/1,024, selected epoch 68, seed 42. These can be used **now without training** under the saved config. |
| `output/person5/pretrained/model.safetensors` | Actual pretrained backbone only; not a trained A next-choice head. |
| `reports/person4/artifacts/bias_head_four_bias_seed42.pt` | Actual 50,901-byte structured-feature MLP checkpoint, input dimension 100, hidden 64. `extra.trained_bias_names=['overconfidence']`; overconfidence classification **and ordinal intensity** trained. Four output slots do not mean four trained biases. Confirmation/anchoring/framing untrained in this checkpoint. |
| `reports/person4/artifacts/bias_head_overconfidence_seed42.pt` | Actual 49,173-byte historical one-bias MLP, overconfidence classification/intensity; preserve historical schema, active four-slot loader rejects it. |
| Historical `bias_head_jansen_seed42.pt` | Actual 50,277-byte blob reachable in Git history (`d6daf638e375606fc26378a62f0147857daaf559`), inspected in memory. Legacy structured Jansen checkpoint, not a ModernBERT checkpoint; retain only as its matching historical baseline/schema. |
| Person 3 scalar value/feedback modules | Implemented and software-verified. No original shared-Transformer reward checkpoint found in reachable Git artifacts. The local B demo reward head is a separate **actually trained** available component. |
| Person 3 improved tabular reward regressor | Documentation reports trained `results/improved_reward_baseline/reward_regressor.joblib`, `summary.json`, `test_predictions.npz` in the teammate workspace, plus `Person3_reward_improvement_update.zip`. Not supplied in inspected Git/local stores. It is a tabular baseline, not a transferable encoder head. |
| Feedback objective / anchoring / framing / optional RMT | Feedback training disabled; sensitivity inference is not proof of feedback-objective training. No validated individual anchoring/framing training in available active checkpoints. RMT not trained/required by the existing context contracts. |
| Tiny temporary checkpoints from automated tests | Software-only fixtures; not completed research models or replacements for teammate weights. |

The local demo's SHA-256 is
`2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce`;
file size 596,400,871 bytes. Metadata records the frozen real-data cohort and
train/validation selection. It predates richer M4 actual-supervision accounting;
do not invent missing legacy update counts. Confirmation's eight all-positive
validation cases still prevent a discrimination claim despite a trained flag.

The Person 4 MLP weights take 100 answer one-hot features through their own
feature encoder; the shared heads take 768-dimensional ModernBERT representations.
They can be reused through the matching standalone inference pipeline, **not**
copied into the shared encoder heads. Likewise a trained demo head cannot be
declared trained on a recovered fine-tuned A/B representation merely by copying
its tensor: encoder/context distributions differ and joint compatibility has
not been validated. Preserve the complete demo model as its own usable system.

Person 3's earlier workspace is documented as
`C:\Users\umeka\Documents\Codex\2026-10-13\ti\outputs\BiasFormer_person3`.
Its earlier reports distinguish human-repeat statistics, tabular reward studies
and synthetic checks from shared neural-model performance. None should be
relabeled as original A/B ModernBERT trained capabilities.

## 4. Exact teammate handoff request — recover, do not rerun

Ask Person 2 to **copy/export the existing files**, preserving originals, from
the Windows `BiasFromer\biasformer_out` folder and/or Drive `MyDrive/biasformer_out`:

1. Complete `modelA_baseline/` and `modelB_cognitive/` directories. Include
   `best.pt` in both and A's separate `best (1).pt` as well. Do not replace one
   with the other or infer equivalence from their filenames/sizes.
2. From each directory: `tokenizer.json`, `tokenizer_config.json`,
   `special_tokens_map.json`, and any `added_tokens.json`, vocabulary/merges or
   other tokenizer files that exist; `history.json`; all four `pred_*.npy` files
   listed above. A complete directory ZIP is preferable to selective renaming.
3. Saved backbone `config.json` and immutable pretrained model revision/cache
   snapshot identification, environment/library versions and the exact training
   notebook/script used for **each** checkpoint. The notebook's save routine
   does not explicitly save backbone config; if absent, provide the original
   cached backbone config. The trained state dict is expected to contain the
   encoder and choice head, so separate pretrained weights are not a substitute
   for `best.pt` or automatically an additional required learned artifact.
4. `rows_v3.pkl` plus an interchange export (Parquet/JSONL) of the exact ordered
   rows/IDs, inputs, sorted actions, labels, retained histories and split for each
   cached prediction set. Supply sampled train/early-stop participant/trial IDs,
   length-audit/exclusion records and `pilot_report.csv` if retained. Pickle alone
   is not self-authenticating and should not be executed from an untrusted source.
5. Original `train (2).zip`, `val.zip`, `test.zip` or their actual extracted
   Parquets, split manifest/source hashes, and a SHA-256 inventory of the handoff.
   Preserve the full data/context that created the predictions, not a freshly
   regenerated equal-size dataset. If privacy/size prevents raw transfer, supply
   the approved minimal keyed evaluation rows plus source/split hashes.
6. Clarify which A checkpoint belongs with each prediction array and whether
   B came from the same population/seed/context/protocol. Retrieve optional
   within-experiment folders only for the comparisons that need them.

Weights+tokenizer+architecture config are the minimum for inference. Exact
row/input/split and run provenance are additionally required for authenticated
historical evaluation; missing logs do not by themselves make trained tensors
unusable, but limit what can be claimed. If only arrays can be recovered,
provide them with keyed rows/provenance; do not rerun training to produce logs.
For Person 3's standalone reward baseline, request its existing joblib, fitted
preprocessor if any, summary, keyed predictions, feature schema and recorded
scikit-learn 1.8.0 environment, only if that baseline is needed.

## 5. Compatibility and safe future import/inference procedure

The notebook's cell-38 `NextChoiceModel` and current `biasformer/person2.py`
class are **AST-identical**: `backbone` plus LayerNorm/Dropout/Linear choice head,
A pooling at final SEP, B at exactly one current-decision marker. The checkpoint
dictionary convention is the one supported by `joint_model.import_person2`:
`state_dict`, `cog`, `cfg`. Compatibility is promising, **not verified against
missing tensors**. No import was performed during this audit.

After handoff and approval, proposed no-training verification:

1. Inventory/hash immutable incoming files in a new staging directory. Load only
   trusted state dictionaries using `torch.load(..., map_location='cpu',
   weights_only=True)`; never execute the notebook's Run All, cell 59 `force=True`
   training or an untrusted pickle. If safe loading fails, investigate formats
   rather than automatically disabling safe loading.
2. Inspect both `cog` flags, saved `cfg`, actual state keys/shapes/dtypes and finite
   tensors. Use the **saved** tokenizer and backbone config. Authenticate B's
   six role IDs, padded embedding dimensions and A's absence of role additions.
   Validate matching base family/context and per-checkpoint identity; do not pad,
   delete or silently discard tensors to make a wrong variant load.
3. Build separate `JointConfig`s with saved history/length/dropout, and fresh
   untrained auxiliary heads, then use existing `import_person2` to strict-load
   the complete `choice_model` state. The importer checks `cog`, vocabulary,
   history/length, model-name string and strict state compatibility, and marks
   **choice only** trained. It expects tokenizer files beside the checkpoint.
   Its model-name check compares strings: a local path versus the saved Hub name
   requires a reviewed offline resolution/configuration approach, not dropping
   the check. Non-default saved dropout also needs explicit matching because the
   importer does not itself validate every CFG field. No current code change is
   requested or made here.
4. Keep auxiliary reward/bias/intensity outputs untrained/null for these imported
   choice-only models. Preserve the separate demo checkpoint and standalone MLP
   pipelines. Never mark random attached heads trained or combine unrelated
   heads/checkpoints without a separately justified, verified composition.
5. Reconstruct a small exact historical evaluation subset with saved action
   order/history trimming. Run CPU `eval()`/`no_grad()`, check finite normalized
   `(N,2)` choice probabilities, deterministic repeats and current/future target
   exclusion. Compare against keyed original arrays with declared numeric
   tolerance; diagnose tokenizer/input/dtype drift before any performance claim.
6. Save converted artifacts only to new A/B directories if separately approved,
   preserving incoming files. Strict reload and compare predictions/identity;
   authenticate checkpoint/data/tokenizer/source hashes in every export. Then
   evaluate the original held-out cohort, with participant-clustered paired
   comparison and explicit historical exposure status. None of this requires an
   optimizer or training if the supplied checkpoints are valid.

Original history-five trimmed rows and the demo history-two cohort are different
protocols. Do not use current frozen examples or freshly rebuilt rows as though
they exactly reproduce the old arrays. Shared code is an integration vehicle;
the recovered learned artifacts and their true saved configurations remain
authoritative for historical inference.

## 6. Integration and evaluation possible without training

**Available now:** preserve and demonstrate the complete trained B demo (choice,
scalar reward, supported classification/intensity); reuse keyed local demo
predictions for their declared exposed cohort; retain the completed M0–M5
integration/mask/provenance/behaviour contracts; use Person 4's trained standalone
overconfidence MLP for its intended inputs; present committed A/B CSVs/plots as
recorded teammate results with limitations. No new claims of original A/B
checkpoint verification follow from those CSVs. This audit did not rerun tests
or neural inference; prior verification evidence is kept distinct.

**After original A/B checkpoint handoff:** strict import and independent inference,
choice evaluation, new keyed choice predictions, paired comparisons and
controlled feedback-sensitivity inference can proceed without training. Reward
targets, label/split audits, chronological baselines and behaviour summaries can
also be evaluated without training neural weights. Feedback sensitivity requires
model inference on both original and modified inputs; original-only arrays
cannot supply the intervention response.

**After authenticated arrays + keyed evaluation-row handoff, even without weights:**
recompute accuracy/NLL/Brier, calibration, confusion matrices, participant-
clustered paired intervals, subgroup/observed stay-switch descriptions and
baseline comparisons on exactly those rows. Validate probabilities/row order and
reconcile committed aggregate scores. Aggregate CSVs alone cannot reconstruct
paired intervals or validate row-level alignment. Arrays cannot serve novel
inputs, reveal hidden representations, provide reward/bias outputs not exported,
or power an interactive original-model demo.

Original checkpoints are required for faithful new inference with the original
models and original-encoder integration; authenticated saved predictions can
substitute for checkpoints for **fixed-cohort evaluation only**. The separate
available demo already supports a functional integrated demonstration, so missing
original files do not prevent every final integration/evaluation task.

**No unavoidable training requirement is established for the user's current
integration/evaluation responsibility.** Recover artifacts first. Only if an
explicit requirement is later added for new joint reward/bias heads on the
original fine-tuned encoders, and no compatible trained heads/predictions can be
recovered, would learning those new parameters require training. That is new
model development, not a reason to redo completed A/B choice training. Likewise
an unperformed eight-profile ablation study would be an additional research
request, not a prerequisite for importing the teammate models. If all copies of
a required original model and authenticated predictions are genuinely lost,
record that result as unrecoverable; any replacement training would require
separate approval and would be a new reproduction, not recovery of the original.

## 7. Evidence, preservation and stop

New ignored evidence only under
`output/integration/teammate_recovery_20261123/`: authenticated GitHub inventory,
complete bare repository and blob/LFS inventory, notebook excerpts, safely read
checkpoint metadata and existing-input fingerprints. No credentials are stored.
Public/reachable-history limits are explicit; no teammate was contacted and no
Drive account was accessed.

The pre-existing uncommitted M6-A files and checklist were identified at task
start and left unchanged. Existing working-tree source, notebook, results,
datasets, checkpoints, branch/main refs and index are preserved. This task adds
only this report to the visible working tree; no code/checklist changes, training,
merge, commit, push, historical overwrite or M6-B work was performed.

**Stop after this recovery investigation.** Await approval/handoff before any
artifact import, conversion, new inference verification or further work.
