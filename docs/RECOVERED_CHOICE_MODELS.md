# Recovered original A/B choice models

These imports reuse Person 2's completed training. No optimizer or training
entry point is included in the recovered workflow. The existing public B demo
remains the default and is not replaced by these choice-only models.

## Local artifacts and retrieval

`configs/person5/recovered_artifacts.json` is the small reproducibility manifest.
It records primary/older checkpoint hashes, all handoff archive/extraction hashes,
the restricted audited-row ZIP hash, the pinned local backbone-config hash and
the fixed diagnostic selection/tolerances. The large artifacts are not in Git.

Obtain the original ZIPs directly from Person 2, put them in local `Files/`, and
authenticate them against that manifest. No public download URL or original Hub
revision was supplied. The verified extraction is currently at
`output/integration/teammate_handoff_20261124/extracted/`. Preserve original ZIPs
and extracted files. Both that output tree and `Files/` are ignored by Git.
The supplied row ZIP is loaded only through the hashed restricted loader; do not
substitute `pandas.read_pickle` or unrestricted `pickle.load`.

Primary A is `modelA_baseline/best.pt`; primary B is
`modelB_cognitive/best.pt`. A's `best (1).pt` is a distinct historical run.
Within-Ruggeri/Wulff artifacts remain separate from primary zero-shot outputs.

## Offline import and evaluation

From the repository root, in the existing pinned CPU environment:

```powershell
.venv\Scripts\python.exe -m biasformer.recovered --manifest configs/person5/recovered_artifacts.json --out output/integration/recovered_ab_new_verification
```

The output must not exist; there is no overwrite or resume option. This command
authenticates inputs, reproduces the restricted row loader, independently imports
A/B, runs predeclared sampled CPU/precision/reload checks, exports the historical
saved predictions, recomputes their metrics and participant-clustered comparison,
and runs small feedback-mask diagnostics. It does not regenerate labels or train.
It is substantive CPU evaluation and may take time/space on the 8-GB laptop.
Original population inference is sampled; the full historical metrics come from
the authenticated saved arrays, not newly inferred full-population probabilities.

The strict existing `import_person2` function remains unchanged. The saved
logical model name stays `answerdotai/ModernBERT-base`. A pinned local ModernBERT
configuration constructs the offline architecture, with the same B embedding
padding rule; every learned choice tensor is then strict-loaded from the original
checkpoint. This resolves a filesystem location difference without relabeling
the backbone or relaxing tokenizer/model-name/shape checks. Missing original
upstream revision/config provenance remains explicit. Converted checkpoints save
their effective backbone config for subsequent ordinary offline reload.

Converted `A/` and `B/` directories have standard shared `joint.pt`, tokenizer,
backbone `config.json` and `integration.json` files. `load_model` and
`SharedPredictor.load` can load them. They report `trained_tasks=['choice']`,
history five/length 1,024, A final-SEP pooling and B six-role/current-marker
pooling. Auxiliary loss weights are zero; auxiliary slots remain untrained.
`biasformer.recovered.choice_predictions` suppresses untrained auxiliary outputs.
The existing `biasformer.integrate predict` route also suppresses them when
given canonical JSONL rows with the same historical input contract.

Historical raw rows may retain five history items while `h_used` renders fewer.
`canonical_row` slices only that already-audited retained window and asserts exact
A/B rendered-text equality. It never re-audits away rows, changes actions or
truncates tokens. Generic `integrate prepare/evaluate` demo-population defaults
are not used for these recovered histories. Use the historical adapter rather
than the history-two dataset or freshly reconstructed equal-length inputs.

## Evaluation boundaries

Saved-array metrics and paired uncertainty use the existing `metric_summary`
and `compare_predictions`; exported records include exact sample IDs, sorted
legal actions, labels, input hashes, array hashes and historical provenance.
The 1,000-resample paired comparison clusters by experiment/participant and is
trial-weighted within each resampled participant population. It measures paired
historical-sample uncertainty, not training-seed variation or fresh confirmatory
performance. No historical test result selects new settings.

For feedback sensitivity, the adapter masks only the visible latest completed
reward's numeric span using Person 3's existing task adapter and calls the
existing base-2 feedback metrics on model inference. It preserves the original
audited history window and legal-action order. It does not feed a reconstructed
generic context through a potentially different history-trimming contract.
These small descriptive masking checks are not full-cohort causal evidence or
proof of a trained feedback objective. The generic full-source feedback cohort
CLI still needs the original complete source histories and split provenance.

Uniform/repeat-choice baselines and existing reward-sign behavioural summaries
can use these canonical rows. The shared repeat fit applies its documented
Laplace smoothing, unlike the original notebook's unsmoothed fit. Full original
training histories/current outcomes were not included in the supplied sampled
training cache; authentic full chronological Q/RW fitting remains unavailable.
No sampled-gap replay or history-two cohort is substituted. Reversal annotation
and shared reward/bias outputs are not invented.

The independent existing B demo has frozen encoder plus trained choice/reward,
confirmation/overconfidence classification and intensity heads. The original
fine-tuned A/B checkpoints contain trained choice predictors only. Do not
transplant or relabel weights across these three systems.
