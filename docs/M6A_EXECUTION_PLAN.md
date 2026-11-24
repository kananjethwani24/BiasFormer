# M6-A proposed execution plan

23 November 2026. **Pending final approval. No training is authorized.**
The authoritative saved integration is commit
`f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6` on `person5-integration`.
Run commands from the repository root. Windows uses `.venv\Scripts\python.exe`;
on a separately provisioned Linux host use its pinned environment's `python`.
Do not run setup/preparation scripts against historical output directories.

## Proposed primary comparison

Use the **existing CPU cached trainer**, independently initialized A and B from
the same content-addressed pretrained base. This tests frozen representations
and trained heads; it does not test encoder fine-tuning or shared-encoder gradient
learning. Do not warm-start B from the successful demonstration checkpoint.
The historical notebook, live trainer and synopsis are separate protocols.

| Setting | Proposed value, matched within every A/B pair |
|---|---|
| Backbone | Local ModernBERT-base snapshot, 149,014,272 base tensor parameters |
| Backbone weight SHA-256 | `0a451cc20c2f8d1029dba4e2352c77c905474e27512d15a56565d4f6a740e9e3` |
| Upstream revision | Unknown; pin local weight/config/tokenizer hashes, do not invent a Hub revision |
| Encoder | Frozen, evaluation mode while encoding, independent A/B feature caches |
| Optimizer | Existing cached AdamW, LR 0.0005, weight decay 0.001 on trainable parameters |
| Schedule / clipping | No schedule; gradient norm cap 1.0 |
| Encoding / head batches | 4 sequences / 32 cached vectors; accumulation 1 |
| Effective head batch | 32; final partial batch retained; not a full-model batch-size claim |
| Context | 1,024 tokens, up to two preceding completed trials; no truncation |
| Length failures | Reject common A/B target if either exceeds limit; no variant-specific filtering |
| Seeds | First pair 42; later matched 42/43/44 only with separate scope approval; common head seed 137 |
| Sampling | Cached trainer's enabled-group balance, replacement, eligible-row-count draws per epoch |
| Weights | Choice 1; reward 1 if enabled; bias BCE 1 and ordinal intensity BCE 0.5 if enabled; feedback 0 |
| Budget | At most 30 epochs, validation every epoch, patience 5 |
| Selection | Existing `validation_score`: weighted choice NLL + normalized reward Huber + bias BCE + intensity MAE/4 |
| Improvement | Minimize; improvement strictly greater than 0.00001 |
| Resume | Unsupported: reject existing destination, restart only into a new run ID |

The intensity selection component is MAE/4, while the training component is
ordinal BCE. This is intentional reuse of the cached implementation. In a
choice-only run selection reduces to NLL. We are not silently changing mixed
runs to choice-only selection. Head dropout remains the existing implementation.
This history-two proposal is an explicit *pending* overlay to the frozen M0
history-five reference; that original matrix remains unchanged. A future
history-five/full-fine-tuning study needs a separate population/context audit,
recipe and authorization. For fairness, compare A/B within a profile; balanced
sampling changes choice exposure between profiles, so profile contrasts are
whole-recipe effects unless later matched-task budgets are approved.

## Population, targets and dataset preparation

The first proposed pilot uses **only** the immutable exposed M1 development
cohort at `output/final/data`. It is not Person 2's authenticated original
population and is not fresh confirmatory evaluation evidence. Authoritative
pilot split assignments are the saved `split_manifest.json`, not a new random
split. Identity is `(experiment, participant-string)`; sample IDs add the actual
integer trial index, or `assessment` for a separate retrospective bias example.
Never broadcast participant assessments over trial rows or merge participants
across experiments merely because their numeric IDs coincide. Cross-experiment
human identity cannot be established from these IDs.

| Split | All rows / participant units | Choice / choice participants | Reward | Confirmation (-/+) | Overconfidence (-/+) |
|---|---:|---:|---:|---:|---:|
| Train | 667 / 379 | 384 / 96 | 300 | 27 (4/23) | 256 (88/168) |
| Validation | 168 / 96 | 96 / 24 | 68 | 8 (0/8) | 64 (22/42) |
| Test, already exposed | 167 / 95 | 96 / 24 | 77 | 7 (1/6) | 64 (19/45) |

Current source snapshot contains 60,092 session rows, including Peterson
13,735; Jansen 3,192; Garcia experiments 1–4: 87, 87, 86, 86. These are source
row counts, not newly authenticated unique humans or eligible training counts.
The raw Psych-101 SHA is
`7a370a94084acd6f73f20d6559214683cfadcab8a1f69e369df285ba75ccef01`.
The saved split SHA is
`4f777a82909f0c78f1939ca2ab2652754cdf96667d24223e1bb015b8b4058846`.
All file pins are in `pilot_plan.json`; preflight exports ordered IDs,
per-row canonical/input-target hashes, retained source trial IDs, common length
audits and exact run configs. Copy this manifest with each approved run.

Pre-decision inputs remain the accepted whitelist; current/future choice and
outcome are targets, not inputs. Legal actions are the sorted two displayed
keys, with choice indexing that order. Reward is scalar immediate experienced
feedback, not a return or counterfactual value. Audit nonempty unsupported
feedback strictly. Empty feedback stays masked. Fit reward normalization only
on the 300 eligible train targets, reuse it on validation/test; never balance
or normalize using held-out labels. Current preview: mean 12.92500019,
scale 19.82704926. The trainer fits and saves it again on the locked train rows.

Use the existing permitted confirmation features and Jansen answer-only inputs;
keep self-estimates, scores, fit parameters and evidence columns out of encoder
inputs. Separate classification/intensity masks retain missing labels.
Anchoring/framing are unsupported and masked. No new pseudo-labels, threshold
tuning, oversampled observations claimed as new participants, or changed
confirmation label-validity rules are proposed.

For Stage 1/2 no preparation is required. For a larger study, the proposed
population is all audited eligible Peterson choice trials plus supported Garcia
and Jansen participant assessments from this pinned source. This is a **new
reproduction population**, pending approval; it is not a recovered original
split. Preserve all existing assignments, perform Person 1 participant-held-out
splitting only for previously unassigned units, and freeze exclusions jointly
for both tokenizers. Reserve an evaluation population prospectively before
inspecting targets; exclude exposed participants and any historical populations
whose exposure cannot be ruled out. The notebook's missing IDs may prevent a
credible fresh holdout from this source. New data may be necessary.

Future dataset commands below are **not authorized/executed in M6-A**. The
existing `run_pipeline.py` main writes broad defaults into `output/`; use its
pure functions with explicit new output paths instead. A first choice-only
larger-data preparation can use this PowerShell command after approval:

```powershell
@'
import json
from pathlib import Path
import pandas as pd
from run_pipeline import build_trial_table, clean_trial_table, participant_held_out_split
root=Path('output/pilots/m6_population_v1')
assert not root.exists(), 'Never reuse a dataset output'
rows=[]
with Path('data/psych101/prompts_training.jsonl').open(encoding='utf-8') as stream:
    for line in stream:
        row=json.loads(line)
        if row['experiment']=='peterson2021using/exp1.csv': rows.append(row)
frame=clean_trial_table(build_trial_table(pd.DataFrame(rows)))
# Preserve all saved full-source assignments. Split only previously unseen units.
locked=json.loads(Path('output/final/data/split_manifest.json').read_text())
folds={(r['experiment'],str(r['participant'])):r['split'] for r in locked}
people=frame[['experiment','participant']].drop_duplicates()
unseen=people[[ (r.experiment,str(r.participant)) not in folds for r in people.itertuples() ]]
if not unseen.empty:
    for split, people_part in participant_held_out_split(unseen,.8,.1,42).items():
        for r in people_part.itertuples(): folds[(r.experiment,str(r.participant))]=split
frame['split']=[folds[(r.experiment,str(r.participant))] for r in frame.itertuples()]
root.mkdir(parents=True)
for split in ('train','val','test'):
    part=frame[frame['split']==split]
    assert not part.empty
    part.to_parquet(root/f'{split}.parquet',index=False)
'@ | .venv\Scripts\python.exe -

.venv\Scripts\python.exe -m biasformer.integrate prepare --splits output/pilots/m6_population_v1 --out output/pilots/m6_population_v1/canonical --experiments peterson --max-history 2
```

Before adoption, hash raw inputs and all outputs, compare per-trial rewards with
`choice_examples(..., strict_rewards=True)`, audit both tokenizers, record common
overlength exclusions, freeze ordered IDs and write the exposure ledger. The
existing prepare CLI is not itself an authenticated research release builder;
these additional checks remain mandatory. The above commands construct data,
not a fresh holdout, and are unsuitable for unattended low-memory execution.

Larger bias preparation additionally needs `three_bias_observations.csv` and
validated source fits, which are **not available** in `output/real_bias`.
Exact existing derivation entry points, for a separately approved new directory:

```powershell
.venv\Scripts\python.exe scripts/build_real_bias_dataset.py --psych101 data/psych101/prompts_training.jsonl --jansen-dir data/external/jansen2021 --out-dir output/pilots/m6_bias_sources_v1
.venv\Scripts\python.exe scripts/build_three_bias_dataset.py --psych101 data/psych101/prompts_training.jsonl --out-dir output/pilots/m6_bias_sources_v1 --report-dir output/pilots/m6_bias_reports_v1 --workers 2
.venv\Scripts\python.exe scripts/build_four_bias_dataset.py --data-dir output/pilots/m6_bias_sources_v1 --out-dir output/pilots/m6_bias_targets_v1 --report-dir output/pilots/m6_bias_reports_v1/assembly
.venv\Scripts\python.exe -m biasformer.integrate prepare --splits output/pilots/m6_population_v1 --out output/pilots/m6_population_v1/joint_canonical --experiments peterson --max-history 2 --bias-labels output/pilots/m6_bias_targets_v1/bias_labels_all.parquet --jansen output/pilots/m6_bias_sources_v1/jansen_overconfidence_participants.parquet --psych101 data/psych101/prompts_training.jsonl
```

Check every new destination is absent first. The first builder prints its own
label audit; three-bias preparation can fit cognitive models and run recovery
and bootstrap work. These are substantive derivations requiring separate
authorization and resources, not M6-A preflight. Do not disable validity/recovery
checks to fill missing classes. Measure population coverage after derivation;
the source may still fail confirmation gates. Do not substitute temporary
pytest Parquet fixtures for original source split archives.

## Stages and pass/fail gates

Every stage needs the pinned base directory, both tokenizers/configs, immutable
canonical rows, full source histories and split/data manifests. All runs start
from the base with independent heads; later profiles do not continue earlier
checkpoints. Use the recipe above and a new output path per seed/variant/profile.

| Stage | Pair and maximum optimizer updates per run | Required coverage and decision |
|---|---|---|
| 1 | A/B `choice`, seed 42; 12 updates/epoch, at most 360 | Train >=100 and val >=30 choice targets; >=30/20 choice participant units. Current 384/96 and 96/24 pass. Pilot execution still unapproved. |
| 2 | A/B `choice_reward`; at most 360 | Stage 1 operational gates pass; train >=100 and val >=30 aligned rewards, >=20 reward participants per split; missing masks correct. Current 300/68 targets and 89/21 reward participant units pass. |
| 3 | A/B `choice_bias`; 21 updates/epoch, at most 630 | Stage 1 operational gates; each supported bias train >=20/val >=10 assessments, >=5 per binary class in each, >=2 intensity levels. Confirmation currently fails. Stop pending adequate cohort, do not silently drop confirmation. |
| 4 | A/B `joint`; at most 630 | Stage 2/3 supervision and operational gates, actual trained-task counts for all enabled objectives. Currently blocked by Stage 3. |
| 5 | All eight profiles per matched seed 42/43/44, 24 runs | Separate authorization after pilots and population/holdout/uncertainty review; no new fine-tuning protocol implied. |

The research coverage thresholds are pragmatic minimum pilot gates, not a power
calculation or guarantee of adequate statistical inference. Stage 3/4 can only
become an explicitly narrower engineering smoke run if that scope is separately
approved; they cannot be called a successful cognitive-bias comparison now.

Operational success requires finite loss/predictions, exact common IDs and
actions, no participant overlap, no test-selected settings, no overwritten
assets, deterministic same-seed draws, correctly isolated head initialization,
trained flags backed by actual optimizer supervision, and successful selected
checkpoint reload with matching normalization/variant/config/predictions. Require
at least 20 unique train participants for choice/reward and every enabled bias
at the selected checkpoint (plus configured task minimums); repeated replacement
draws do not count as new units. Check metadata after selection. If a task was
not sampled, it remains untrained and the run fails that task's gate.

Report choice accuracy/NLL/multiclass Brier and keyed participant-bootstrap
intervals; reward MSE/RMSE/MAE in original units and observed-minus-predicted
errors; per-bias precision/recall/Macro-F1, calibration where assessable, ordinal
MAE and correlation. RMSE may be derived as sqrt(exported MSE). Degenerate
classes/correlations remain unassessable. Describe seed variation separately
from participant uncertainty. Existing choice comparison tooling does not
implement all non-choice clustered intervals; that remains a full-study gate.
Feedback sensitivity is evaluation only on a declared common selected cohort;
no feedback training, causal adaptation or reversal claim is added.

Do not require B to outperform A as an operational success condition. If either
choice pilot fails to beat the train-only constant-choice validation NLL,
investigate data/learning/configuration before expanding; a null architecture
contrast remains a valid result. Stop on mismatched provenance, nonfinite values,
OOM, lost runtime, inadequate coverage, missing artifacts or any protected hash
change. Do not change hyperparameters after seeing test results.

Expected new artifacts: exact request/plan/config and hashes, source/split/ordered
ID manifests, variant-specific `frozen_features.pt`, `history.json`, `best/`
with tokenizer/config/`joint.pt`/`integration.json`, val/test keyed predictions
and metrics, actual supervision counts, normalization and selected epoch. This
trainer does not save optimizer/RNG continuation state; `best` is for inference
and evaluation, not exact resume. Test features are encoded by the cached trainer
before optimization; they never select weights, but this is not blind external
evaluation and the cohort is already exposed.

## Commands and execution boundary

**Authorized read-only CPU preflight** (choose a new suffix for repeated checks):

```powershell
.venv\Scripts\python.exe -m biasformer.pilot_preflight --config configs/person5/m6a/pilot_plan.json --mode dry-run --out output/integration/m6a_preflight_review2
```

Default mode is dry-run. `--mode train` always exits before reading data or
creating output. There is no training dispatch in the new module. Existing
trainer APIs/CLIs remain as before. A selected-run dispatcher and approved run
request must be reviewed under M6-B; approving a recipe does not mutate these
M6-A disabled configuration files. The all-run preflight rejects any existing
proposed run directory; subsequent staged execution must validate only the
new selected run against its frozen request, preserving previous run outputs.

For precision, the **future training call** is the following existing API, not
the live trainer CLI. The complete PowerShell recipe below is **unauthorized
until separate M6-B approval**, and intentionally checks an explicit approval
environment marker. The marker is an operator guard, not evidence of approval.
After approval it can be used for `A choice 42`, then `B choice 42`; later stages
replace the profile only after their gates pass. Do not execute it in M6-A.

```powershell
# FUTURE ONLY: set BIASFORMER_M6B_APPROVAL only for the specifically approved run.
@'
import os,sys,json,random,hashlib
from pathlib import Path
import numpy as np
import torch
from biasformer.integrate import load_parts
from biasformer.joint_model import JointConfig,build_model,load_model,variant_identity
from biasformer.joint_training import sha256
from biasformer.cached_training import train_cached
variant,profile,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
assert os.environ.get('BIASFORMER_M6B_APPROVAL')==f'{variant}:{profile}:{seed}'
plan=json.loads(Path('configs/person5/m6a/pilot_plan.json').read_text())
run=next(r for r in plan['runs'] if (r['variant'],r['profile'])==(variant,profile))
directory=Path(run['output_template'].format(seed=seed))
assert not directory.exists(), 'No resume or overwrite'
for path,digest in plan['asset_sha256'].items(): assert sha256(path)==digest
parts,manifest=load_parts(plan['data_directory'])
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
config=JointConfig(**json.loads(Path(run['config']).read_text()))
tokenizer,model=build_model(config,head_seed=plan['head_seed'])
assert not model.trained_tasks
identity=variant_identity(model,tokenizer)
provenance={**manifest,'backbone_sha256':plan['asset_sha256'][plan['base_directory']+'/model.safetensors'],
    'proposed_recipe':plan,'head_seed':plan['head_seed'],'variant_identity':identity}
# M6-B must additionally authenticate the approved preflight/working-tree hash,
# per-run coverage, ordered IDs and exact request before dispatching this call.
reports,records=train_cached(model,tokenizer,parts,directory,provenance,
    epochs=30,patience=5,seed=seed)
del model
tokenizer,selected,metadata=load_model(directory/'best',expected_cognitive=(variant=='B'))
assert variant_identity(selected,tokenizer)==identity
assert metadata['optimizer']['learning_rate']==0.0005
print('Selected checkpoint:',directory/'best',sha256(directory/'best/joint.pt'))
'@ | .venv\Scripts\python.exe - A choice 42
```

The above is a concrete API recipe, not a newly approved production dispatcher.
Current preflight JSON supplies the exact reproducibility request for review.
Full request pinning and selected-run dispatch are explicit remaining execution
gates; no full-size optimizer has been invoked to test this snippet in M6-A.

**Future evaluation**, after that specific checkpoint exists and has passed
reload/metadata checks (do not execute now):

```powershell
.venv\Scripts\python.exe -m biasformer.integrate baselines --data output/final/data --out output/pilots/m6_proposed/baselines_v1 --mode chronological
.venv\Scripts\python.exe -m biasformer.integrate evaluate --data output/final/data --checkpoint output/pilots/m6_proposed/seed_42/A/choice/best --split val --device cpu --batch-size 4 --bootstrap 1000 --out output/pilots/m6_proposed/seed_42/A/choice/validation_reload.json
.venv\Scripts\python.exe -m biasformer.integrate evaluate --data output/final/data --checkpoint output/pilots/m6_proposed/seed_42/B/choice/best --split val --device cpu --batch-size 4 --bootstrap 1000 --out output/pilots/m6_proposed/seed_42/B/choice/validation_reload.json
.venv\Scripts\python.exe -m biasformer.integrate compare --baseline output/pilots/m6_proposed/seed_42/A/choice/val_predictions.jsonl --candidate output/pilots/m6_proposed/seed_42/B/choice/val_predictions.jsonl --bootstrap 1000 --out output/pilots/m6_proposed/seed_42/choice_AB_validation.json
```

Use `test` only after validation decisions are locked; the cached trainer already
exports exposed test diagnostics after selecting best weights. No test tuning.
The evaluate CLI may write a companion predictions path; verify both destinations
are absent before invoking it. Historical evaluation commands are not generalized
overwrite guards for every possible sidecar; the future dispatcher must check them.

## Compute and memory

Observed locally: i3-1115G4, 2 physical / 4 logical cores, 7.73 GiB visible RAM;
roughly 0.9–1.1 GiB free at audit time; Intel UHD; PyTorch 2.15.0+cpu, CUDA false,
zero CUDA devices. Free disk approximately 67 GiB on C and 122 GiB on E. Local
CPU contract/demo checks work, but a research run on this occupied 8-GB machine
is not recommended without a separately approved memory/time benchmark.

Arithmetic bounds, **not measured peaks**: base FP32 weights 0.555 GiB; features
for all 1,002 rows at 768 FP32 values are 3,078,144 bytes (2.94 MiB) per variant.
Token tensors, encoder activations, head optimizer, Python runtime, cache copies
and checkpoint loading add memory. Encoding batch four at length 1,024 must be
measured; a fixed memory promise would be unsupported. Recommend a hosted CPU
with >=16 GiB RAM, preferably 24–32 GiB, and >=20 GiB free disk for a three-seed
archive (24 checkpoints alone about 13.3 GiB). Run A then B sequentially, not
concurrently. First choice pair needs about 1.11 GiB just for its two model files.
Full source-table construction may need substantially more RAM than the pilot.

For a future *fine-tuning* study, raw FP32 parameters+gradients+Adam moments alone
would be approximately 2.22 GiB before activations/runtime. A 16–24 GiB CUDA GPU
is a candidate to benchmark, not a verified sufficient requirement; accumulation,
mixed precision, device transfer and checkpointing policy must be separately
implemented/approved where absent. No GPU speed, epoch-time or peak-VRAM claim
has been measured. The current cached encoder/feature path is CPU-oriented and
does not move token tensors/caches to the GPU. Do not pass a CUDA model into it
and assume compatibility. A GPU-hosted notebook can run this proposed recipe
on its CPU; GPU utilization requires a later reviewed change or a separate live
recipe. Neither option is silently substituted here.

The existing research notebook describes Colab/T4 and Adafactor with AMP,
uploaded splits and a three-epoch historical protocol. It is not an authenticated
runner for the new eight cached profiles and should not be run as this pilot.
[Colab's official FAQ](https://research.google.com/colaboratory/faq.html) states
that accelerator types, availability, usage limits and lifetimes vary. No
connected Colab account/runtime or guaranteed GPU allocation has been verified.
Choose a persistent CPU host for this cached proposal, or approve a separately
benchmarked live GPU protocol. Save artifacts to persistent storage between runs;
an interrupted cached run restarts in a new directory, without exact resume.

**Future benchmark commands, not authorized/executed in M6-A:**

```powershell
# Existing B CPU inference diagnostic only; no training throughput inference.
.venv\Scripts\python.exe -m torch.utils.bottleneck scripts/verify_demo.py
# GPU inventory on a separately approved CUDA host; not a benchmark result.
nvidia-smi
```

Before any large study, separately authorize timing the first encoding pass and
one head-training epoch on the approved target host with process RSS and disk
use recorded, then estimate total runtime from observed rows/draws. That includes
real training and cannot be performed under M6-A. Pilot time/memory estimates
must remain unmeasured until then.
