# Teammate handoff verification — 24 November 2026

The new handoff is in `Files/` under the local `Biasformer-review` repository.
**The original choice-model weights and saved prediction arrays have now been
received. Their previous unavailable status is superseded by this handoff.**
Do not retrain the original A/B choice models merely because they were missing
from Git during the earlier recovery audit.

## Received files

| ZIP | Contents verified |
|---|---|
| `modelA_baseline.zip` | `best.pt`, separate `best (1).pt`, saved tokenizer files, history and four prediction arrays |
| `modelB_cognitive.zip` | `best.pt`, saved six-role tokenizer, history and four prediction arrays |
| `within_ruggeri_modelA_baseline.zip` | Checkpoint, tokenizer, history and Ruggeri-test predictions |
| `within_ruggeri_modelB_cognitive.zip` | Checkpoint, tokenizer, history and Ruggeri-test predictions |
| `within_wulff_desc_modelA_baseline.zip` | Checkpoint, tokenizer, history and Wulff-test predictions |
| `within_wulff_desc_modelB_cognitive.zip` | Checkpoint, tokenizer, history and Wulff-test predictions |
| `rows_audited_v3.zip` | Audited ordered row container (`rows` and `audit`), serialized as pandas/NumPy/Arrow pickle |
| `rows_audited_v3 (1).zip` | Byte-identical duplicate of the other audited-row ZIP |

Both row archives have SHA-256
`5b720ea700d17808e40e37b7b59c5418229a0539860cab981f77ba462befd8e3`.
All eight archive hashes and entry names/sizes/CRCs are recorded in the ignored
audit evidence. Six model ZIPs were safely extracted into a new directory under
`output/integration/teammate_handoff_20261124/extracted/`: 43 files, with path
traversal checks, exclusive new-file writes and CRC validation while reading.
The originals in `Files/` were not extracted over or changed.

## Training histories actually supplied

Primary A and B each record 45,455 training examples, two epochs, and selection
of epoch 1. A's selected validation-subset NLL is .5356260343; B's is .5346780661.
These histories agree with the notebook evidence; history is a supplied training
record, not an optimizer run performed during this inspection.

Within-experiment selected epochs: Ruggeri A=1/B=3, Wulff A=1/B=3. These are
independent within-experiment artifacts and must not replace the primary
Peterson-trained checkpoints in zero-shot comparisons.

## Audited rows and saved predictions

The pickle was statically inspected, then loaded with a narrow explicit
pandas/NumPy/Arrow global allowlist. Unknown globals were rejected; no notebook
cell, arbitrary unpickler fallback or supplied training code was executed. The
first restricted attempt rejected the ordinary `pandas.Index` class; the
explicit known-class allowlist was corrected before the successful audit.

| Row set | Rows | Participant units |
|---|---:|---:|
| Train | 45,455 | 1,200 |
| Early stopping | 4,875 | 200 |
| Peterson validation | 109,575 | 1,373 |
| Peterson test | 110,935 | 1,374 |
| Ruggeri validation | 14,241 | 1,193 |
| Ruggeri test | 14,222 | 1,195 |
| Wulff description validation | 3,240 | 172 |
| Wulff description test | 2,376 | 173 |

Canonical experiment/participant/trial identities are unique within each set.
The primary train, validation and test participant sets are disjoint; the
early-stopping participants are a subset of Peterson validation. Recorded
token lengths remain within 1,024 for both variants (largest saved primary-test
length: A 972/B 975). This is inspection of supplied audited rows, not a new
full-source leakage or original split-archive audit.

All **12** supplied prediction arrays have the expected `(N,2)` shape, finite
probabilities in [0,1] and normalized rows. Recomputed accuracy, NLL and
multiclass Brier reproduce all corresponding committed result CSV rows to
1e-6; accuracy and Brier agree exactly. The eight primary arrays reconcile with
`results_all.csv`, and four within-experiment arrays reconcile with
`results_within_experiment.csv`.

| Primary Peterson test | Accuracy | NLL | Brier |
|---|---:|---:|---:|
| A | .725496913 | .531458676 | .352722472 |
| B | .724135755 | .530228436 | .353765900 |

This authenticates internal agreement between the supplied rows/arrays and
committed tables. It is not an independent signed provenance chain or a fresh
test population. NLL differs slightly through floating-point reduction precision.
Do not assert blanket B superiority: these metrics favor different variants.

## Weight compatibility and remaining integration boundary

The delivered `best (1).pt` safely deserializes with `weights_only=True` and
contains exactly `state_dict`, `cog`, `cfg`. Its A flag is false; it contains 138
state tensors, `(50368,768)` token embeddings and the expected
LayerNorm/Dropout/Linear two-choice head. Its saved settings include history
five, length 1,024 and batch 8/accumulation 4. It is not a bare pretrained model.
The two A checkpoint filenames are distinct learned artifacts. The subsequent
sample check below identifies `best.pt` as the compatible candidate for the
supplied predictions; preserve `best (1).pt` as a separate historical run.

**All seven checkpoint files pass safe deserialization, finite-value checks and
strict state-dictionary loading into the current `NextChoiceModel` architecture.**
No keys were discarded or weights reshaped. A has 50,368 tokenizer/embedding rows;
B has 50,374 tokenizer entries, the six expected roles and 50,432 padded embedding
rows. The architecture candidate uses the existing local ModernBERT base config.

Small CPU inference checks used the first two supplied Peterson-test rows
(`peterson2021using/exp1.csv`, participant `10036`, trials 0 and 1), original
rendering and saved tokenizers. Each checked checkpoint produced finite normalized
choice probabilities and bit-identical repeats in evaluation/inference mode.
Comparison tolerance was declared as maximum absolute probability error 2e-4
before the check, accommodating a small diagnostic across CPU/library/precision
environments; this is not a full-corpus checkpoint authentication threshold.

| Checkpoint | Maximum difference from supplied probability arrays on two rows | Result |
|---|---:|---|
| A `best.pt` | 0.0001975894 | Approximate agreement within the diagnostic tolerance |
| B `best.pt` | 0.0000928938 | Approximate agreement within the diagnostic tolerance |
| A `best (1).pt` | 0.0871279240 | Does not agree; do not pair it with the supplied arrays |

Use **A `best.pt` and B `best.pt`** as the primary integration candidates.
Both candidates' actual saved CFGs specify seed 42, history five, length 1,024,
microbatch one and accumulation eight; A's older `best (1).pt` instead records
microbatch eight/accumulation four. This resolves the earlier source/printed-CFG
ambiguity without changing any training settings.

Primary checkpoint SHA-256 fingerprints:

- A `best.pt`: `73d0728e338d1935fd6b6233ee2036a6cdde3bb8d5dfc3be636e4a4978132ce8`
- B `best.pt`: `dc8dcc26a06e2519959fa1c03df7f9350233c797db4f5bed3c15f97b4d25177f`
- Older A `best (1).pt`: `1960331ed24d3de440004692fdc0fff6ae469cf84a5f7541031c1ef1c3f5099d`

Full-array metrics reconcile exactly as described above, but only two rows were
newly inferred from each primary candidate, not the complete 110,935-row test
population. The small CPU discrepancies are measured, not assumed away; their
cause (including saved precision/environment differences) has not been isolated.
Preserve that limitation before claiming complete checkpoint/prediction identity.
The four within-experiment checkpoints pass strict loading/tensor checks only;
their complete saved arrays were evaluated, but no new neural inference was run
from those four models in this check.

The initial memory-saving meta-device inspection harness failed during inference
because nonpersistent rotary buffers remained on `meta`. It was corrected to
construct real CPU buffers while skipping random parameter initialization and
assigning all checkpoint tensors strictly. The corrected run passed all seven
loads and the three primary-file inference diagnostics. This was an audit-harness
issue, not a checkpoint defect or a production-code change. Both logs are retained.

Detailed tensor/configuration and inference evidence is recorded in
`output/integration/teammate_handoff_20261124/checkpoint_compatibility.json`.
The received archives do not include a standalone
backbone `config.json`. The existing local base configuration is a candidate
architecture for strict state loading, not newly recovered original revision
metadata. Original upstream revision/config and per-checkpoint provenance still
need to be retained or clarified for a definitive reproducibility archive.

The original checkpoints supply **trained choice capabilities**. They contain
no shared reward/classification/intensity heads. The existing complete B demo
remains the available trained joint system for those outputs, under its own
history-two frozen-encoder configuration. Do not transplant its heads onto a
different recovered representation and label the result trained without
validation. No model conversion, production/demo replacement or auxiliary-head
training is part of this file inspection.

The handoff now supports fixed-cohort paired choice evaluation from existing
arrays without training. After correct checkpoint/prediction pairing and strict
inference verification, the original A/B models can be used for new choice
inference and feedback sensitivity evaluation without training. This is the
integration route to pursue before any new research-training proposal.

## Evidence and preservation

New evidence is only under `output/integration/teammate_handoff_20261124/`:
archive/extracted hashes, static-pickle inspection, restricted-loader results,
ordered-ID fingerprints, row/probability checks, CSV reconciliation and
checkpoint verification logs. Large handoff ZIPs and extracted weights are
local assets, not staged Git content. `Files/` is currently untracked, so any
later commit must explicitly exclude it.

Preservation hashes confirm all eight original archives and all 228 previously
fingerprinted project files remain unchanged; local HEAD/main and Git index are
unchanged. No production code or existing milestone report was edited. No test
suite rerun was needed for this data-only inspection; these are direct artifact
and inference checks, not additional automated-test pass counts.

No training, optimizer update, GPU experiment, commit, push or merge was run.
Existing historical reports remain as records of what was available at their
audit dates; this dated report records the newly received evidence.
