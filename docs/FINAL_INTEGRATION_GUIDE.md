# Final integration demonstration and reproduction guide

24 November 2026. Run commands from the repository root, using the existing CPU
environment. The current local working tree contains the final changes; at QA
time the remote backup remains M0–M5 commit
`f72a6752c1f00a3b391d3fc35f1d3c8bf4d585c6`. Source-only instructions for the final
files apply after the separately approved commit is published. No commit/push
has been performed by final QA.

This workflow uses completed teammate training. `Prepare_BiasFormer.bat` can
rebuild data and invoke training when the bundle is missing, so it is not the
verification/setup path for this handoff. Restore the supplied artifacts instead.
The historical notebook and training/dataset-builder entry points are not needed.

## Required assets and what Git supplies

| Workflow | Required separately supplied local assets | Expected source from Git |
|---|---|---|
| Software-only tests | CPU dependencies; no trained checkpoint for synthetic cases | Tests, tiny random fixtures, source and configs |
| Default multi-task B demo | Complete `output/final/demo/`: `model/` with `joint.pt`, tokenizer/config; `demo.json`, `examples.json`, `results.json` | Demo code/web assets, launchers and verification script |
| Direct recovered A/B inference | Converted directories identified by `configs/person5/recovered_imports.json`, plus canonical input rows | Shared loader, guarded predictor and source manifest |
| Re-import and historical evaluation | `Files/` handoff ZIPs; verified extraction at the manifest's `artifact_root`; `rows_audited_v3.zip`; pinned `output/person5/pretrained/config.json` | Restricted loader, original hashes, import/evaluation CLI |
| Full real-data regression coverage | Above assets, authentic base tokenizer/weights, frozen `output/final/data/`, raw Psych-101 JSONL and Jansen source table used by accepted tests | Tests and skip/error reporting; no synthetic replacement for missing real assets |
| Full demo-cohort feedback/baselines | Complete frozen `output/final/data/`, demo model and optional M5 explicit cohort manifest | Existing feedback/baseline CLIs |

Original/converted weights, private participant rows, `Files/` ZIPs, virtual
environments and local QA evidence are ignored. Git alone cannot supply trained
inference or reproduce real-model metrics. Obtain the immutable handoff from
Person 2 and the existing demo bundle from the project owner. Manifests contain
hashes and paths; no public original-weight URL is supplied. Do not overlay an
old source-code ZIP onto the reviewed checkout when restoring model/data folders.

Recorded QA environment: Python 3.13, PyTorch 2.15.0+cpu, Transformers 4.57.6;
dependency records are in `requirements-person5-lock.txt` and the integration
requirements. A fresh platform must use compatible CPU wheels and rerun tests.
Absent optional assets/dependencies can cause explicit skips; report those
counts instead of claiming the complete local 517-case verification.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
```

These settings keep the commands below offline. All newly written output paths
must be absent; change the suffix for a repeat. Do not delete/reuse historical
results merely to make a command proceed.

## 1. Verify and open the existing multi-task B demo

Required: the complete existing demo bundle from the table above.

```powershell
.venv\Scripts\python.exe scripts/verify_demo.py
.\Launch_BiasFormer.bat
```

Expected verification: `Trained BiasFormer bundle verified. Ready to launch.`
The launcher opens the unchanged default demo at `http://127.0.0.1:8765` after
checkpoint-specific readiness. It uses the frozen history-two B bundle, not the
recovered history-five choice models. Close/stop it with its normal launcher
control or `Stop_BiasFormer.bat`. The GUI can show existing choice/reward,
separate confirmation/overconfidence assessments and eligible feedback masking.

Alternatively, serve it directly in a terminal without changing the default:

```powershell
.venv\Scripts\python.exe -m biasformer.demo_server --bundle output/final/demo --port 8765
```

Expected output is a local readiness URL; Ctrl+C stops that terminal's server.
The bundle can run offline. No training, dataset construction or checkpoint
write is performed by either verification or serving.

## 2. Load original A and B independently

Required: existing converted directories and `recovered_imports.json`.
Run one process per model; changing `v` from A to B is an explicit selection.

```powershell
.venv\Scripts\python.exe -c "import json,torch; from pathlib import Path; from biasformer.joint_model import load_model,variant_identity; torch.set_num_threads(2); v='A'; p=json.loads(Path('configs/person5/recovered_imports.json').read_text())['variants'][v]['checkpoint_directory']; t,m,_=load_model(p,'cpu',expected_cognitive=v=='B'); assert m.trained_tasks==['choice'] and m.joint_config.max_history==5; print(variant_identity(m,t)); print(m.trained_tasks)"
.venv\Scripts\python.exe -c "import json,torch; from pathlib import Path; from biasformer.joint_model import load_model,variant_identity; torch.set_num_threads(2); v='B'; p=json.loads(Path('configs/person5/recovered_imports.json').read_text())['variants'][v]['checkpoint_directory']; t,m,_=load_model(p,'cpu',expected_cognitive=v=='B'); assert m.trained_tasks==['choice'] and m.joint_config.max_history==5; print(variant_identity(m,t)); print(m.trained_tasks)"
```

Expected: A `final_sep`, 50,368 tokenizer entries; B `current_decision`, six roles,
50,374 tokenizer entries. Both report `['choice']`, history five, maximum length
1,024. No output files or optimizer operations are produced. Auxiliary slots
are untrained; use the guarded prediction routes below to suppress them.

## 3. Independent choice inference on the fixed historical sample

Required: converted A/B and the existing
`output/integration/recovered_ab_20261124/run_final/canonical_sample_inputs.jsonl`
(26 audited canonical rows). Its input text comes from the restricted authenticated
row archive; it is not a synthetic replacement or a new training dataset.

```powershell
.venv\Scripts\python.exe -m biasformer.integrate predict --checkpoint output/integration/recovered_ab_20261124/run_final/A --inputs output/integration/recovered_ab_20261124/run_final/canonical_sample_inputs.jsonl --device cpu --batch-size 1 --out output/integration/submission_A_choice_review.jsonl
.venv\Scripts\python.exe -m biasformer.integrate predict --checkpoint output/integration/recovered_ab_20261124/run_final/B --inputs output/integration/recovered_ab_20261124/run_final/canonical_sample_inputs.jsonl --device cpu --batch-size 1 --out output/integration/submission_B_choice_review.jsonl
```

Expected: separate 26-record keyed JSONL files, two normalized choice probabilities
per row, exact action ordering and null reward/bias/intensity predictions.
The fixed sample spans historical sets and is for numerical QA, not a new
representative population score. The original test population is not re-inferred.

If that optional sample export is missing, regenerate only the same input view
from the immutable supplied rows, with no label/split/history changes:

```powershell
@'
import json
from pathlib import Path
from biasformer.historical_data import load_rows,select_diagnostics,canonical_row
from biasformer.joint_data import write_jsonl
m=json.loads(Path('configs/person5/recovered_artifacts.json').read_text())
rows=load_rows(m['rows_archive'],m['rows_archive_sha256'],m['rows_member'])['rows']
selected=select_diagnostics(rows,m['diagnostics'])
out=Path('output/integration/submission_fixed26_inputs.jsonl')
assert not out.exists()
out.parent.mkdir(parents=True,exist_ok=True)
write_jsonl(out,[canonical_row(rows[n].iloc[i].to_dict()) for n,i,_ in selected])
print('Exported',len(selected),'unchanged historical input views to',out)
'@ | .venv\Scripts\python.exe -
```

Use this new file as `--inputs`. Required: the hashed audited-row ZIP. Output:
26 canonical views selected by the fixed seed, without executing an unrestricted
pickle loader or rebuilding the underlying dataset.

## 4. Reproduce original historical A/B evaluation

Required: every input pinned in `recovered_artifacts.json`, including source
tokenizers/checkpoints/arrays and the original audited rows. Restore the exact
verified extraction layout first; missing/changed inputs fail hash checks.

```powershell
.venv\Scripts\python.exe -m biasformer.recovered --manifest configs/person5/recovered_artifacts.json --out output/integration/submission_recovered_review
```

Expected new outputs: independent A/B checkpoint copies, fixed sampled diagnostics,
keyed sample predictions, 12 historical saved-array exports/metrics, CSV
reconciliation, primary Peterson paired comparison, small feedback checks and
baseline/behaviour status. Check `summary.json` for both
`passed_predeclared_tolerances=true`; investigate any failure without changing
tolerances to force a pass. This performs sampled CPU neural inference and
complete saved-array evaluation, not full-population neural inference or training.

The output already generated and protected by this handoff is
`output/integration/recovered_ab_20261124/run_final/`. Inspect its results without
re-running imports:

```powershell
Get-Content output/integration/recovered_ab_20261124/run_final/historical_metrics.json -Raw
Get-Content output/integration/recovered_ab_20261124/run_final/primary_peterson_paired.json -Raw
```

To reproduce all six final paired intervals from existing keyed exports, choose
a new comparison directory. Required: the 12 keyed exports at `$r`.

```powershell
$r='output/integration/recovered_ab_20261124/run_final'
$o='output/integration/submission_pair_review'
if (Test-Path $o) { throw 'Choose a new comparison directory' }
New-Item -ItemType Directory -Path $o | Out-Null
$pairs=@(
  @('primary_peterson_val','modelA_baseline_peterson_val','modelB_cognitive_peterson_val'),
  @('primary_peterson_test','modelA_baseline_peterson_test','modelB_cognitive_peterson_test'),
  @('zero_shot_ruggeri','modelA_baseline_ruggeri_test','modelB_cognitive_ruggeri_test'),
  @('zero_shot_wulff','modelA_baseline_wulff_desc_test','modelB_cognitive_wulff_desc_test'),
  @('within_ruggeri','within_ruggeri_modelA_baseline_ruggeri_test','within_ruggeri_modelB_cognitive_ruggeri_test'),
  @('within_wulff','within_wulff_desc_modelA_baseline_wulff_desc_test','within_wulff_desc_modelB_cognitive_wulff_desc_test')
)
foreach ($p in $pairs) {
  .venv\Scripts\python.exe -m biasformer.integrate compare --baseline "$r/$($p[1]).predictions.jsonl" --candidate "$r/$($p[2]).predictions.jsonl" --bootstrap 1000 --out "$o/$($p[0]).json"
  if ($LASTEXITCODE -ne 0) { throw 'Comparison failed' }
}
```

Expected: six B−A paired participant-bootstrap JSON reports using the implemented
default seed 42. No model inference occurs here. Keep primary/zero-shot/within
scopes separate. These exposed historical results are not a fresh holdout and
the intervals do not measure training-seed variation.

## 5. Inspect trained reward and supported bias outputs from the demo

Required: the unchanged demo bundle and a running default demo server from step 1.
Use a separate terminal for these read/prediction requests:

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/status
$examples=Invoke-RestMethod http://127.0.0.1:8765/api/examples
$choice=$examples | Where-Object kind -eq 'choice' | Select-Object -First 1
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/api/predict -ContentType application/json -Body (@{id=$choice.id;masked=$false} | ConvertTo-Json)
$assessments=$examples | Where-Object kind -eq 'assessment'
foreach ($item in $assessments) {
  Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/api/predict -ContentType application/json -Body (@{id=$item.id;masked=$false} | ConvertTo-Json)
}
```

Expected: choice probabilities and scalar reward for choice examples; only the
applicable supported assessment's probability/intensity for each assessment.
Other bias slots remain unavailable/null. Current target labels are displayed
as references, not encoder inputs. The server retains its existing in-memory
cache; these requests write no model/results artifacts.

## 6. Feedback and behavioural diagnostics

The GUI's eligible choice examples expose a prior-reward mask. Required: the
same demo server. Choose an example whose `/api/example?id=...` response has
`can_mask=true`, then submit only its ID and mask flag:

```powershell
$eligible=$null
foreach ($item in $examples | Where-Object kind -eq 'choice') {
  $detail=Invoke-RestMethod ("http://127.0.0.1:8765/api/example?id="+[uri]::EscapeDataString($item.id))
  if ($detail.can_mask) { $eligible=$item; break }
}
if ($null -eq $eligible) { throw 'No eligible masking example' }
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/api/predict -ContentType application/json -Body (@{id=$eligible.id;masked=$true} | ConvertTo-Json)
```

Expected: changed visible prior feedback and a second choice/reward prediction,
without changing the current target/action order. This is a descriptive
intervention; nonzero sensitivity is not automatically an improvement.

Read the already verified original A/B three-target masking and behavioural
artifacts (requires the protected recovered run outputs):

```powershell
Get-Content output/integration/recovered_ab_20261124/run_final/A_feedback.json -Raw
Get-Content output/integration/recovered_ab_20261124/run_final/B_feedback.json -Raw
Get-Content output/integration/recovered_ab_20261124/run_final/A_historical_behavior.json -Raw
Get-Content output/integration/recovered_ab_20261124/run_final/B_historical_behavior.json -Raw
Get-Content output/integration/recovered_ab_20261124/run_final/historical_baselines.json -Raw
```

For a separately named full **demo-cohort** selected-pair evaluation, required
assets are the demo checkpoint plus frozen `output/final/data/` histories/splits
and the M5 cohort manifest. This command evaluates the existing 73-pair cohort;
it does not evaluate the original A/B historical population:

```powershell
.venv\Scripts\python.exe -m biasformer.integrate feedback --checkpoint output/final/demo/model --data output/final/data --cohort output/integration/m5_feedback_20261123/selected_test_cohort.json --experiment peterson2021using/exp1.csv --split test --device cpu --batch-size 1 --out output/integration/submission_demo_selected_feedback.json
```

Expected: a new JSON summary plus cohort/record sidecars; base-2 JS and signed
modified-minus-original probability changes. All output/sidecar names must be
absent. The 1,607-pair legacy mode is a different cohort and is not substituted.

The existing chronological baseline contract can be replayed on **complete frozen
demo histories** using a new directory:

```powershell
.venv\Scripts\python.exe -m biasformer.integrate baselines --data output/final/data --mode chronological --out output/integration/submission_demo_chronological
```

Expected: `baselines.json` and keyed baseline exports. This fits only the existing
classical train-fold parameters; neural checkpoints are not optimized. It is a
different declared mode from historical sampled-gap reports. The original A/B
training cache is incomplete for full chronological Q/RW; do not use it or the
history-two cohort as a silent replacement. Prediction-error sensitivity remains
insufficient without source forecasts; reversal metrics require annotations.

## 7. Full regression verification and handoff

Required: source, compatible CPU dependencies; complete local assets for zero
real-data skips. Existing deterministic tiny synthetic optimizer/backward tests
are software checks, not trained research results.

```powershell
.venv\Scripts\python.exe -m pytest -q --basetemp output/integration/submission_tests_new --junitxml=output/integration/submission_tests_new.xml
```

Expected on the verified complete environment: 517 passed, zero failed/skipped,
32 existing warnings. Choose new temporary/XML paths. Missing optional assets
must produce disclosed skips, not fake checkpoints/data. No full-size training
or data-rebuild script is required. Final QA also applied external CPU/model-size
guards without changing test assertions.

For submission, include reviewed source/docs/manifests and separately transfer
the model/data inventory needed for the workflows you will demonstrate. Keep
virtual environments, ZIPs, weights, participant exports and QA caches outside
Git. The [final QA report](../reports/integration/FINAL_INTEGRATION_QA_REPORT.md)
contains the exact proposed staging list and commit recommendation. Staging,
commit, push and merge still require separate approval.
