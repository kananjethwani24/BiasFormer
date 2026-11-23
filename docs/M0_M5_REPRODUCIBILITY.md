# M0–M5 reproduction and local assets

The integration branch preserves software verified through M5 on CPU. It does
not contain a trained Model A baseline, the original Person 2 fine-tuned A/B
checkpoints, or the original Person 2 split archives. The available local B demo
is a frozen pretrained ModernBERT-base encoder with trained heads, history two
and maximum length 1,024. It is not the original fine-tuned reference model.

## What Git preserves

Shared integration source, the independent A/B contract, the proposed eight
objective configurations, tests, one small public Psych-101 real-input fixture,
the master audit, checklist and M0–M5 reports. The fixture's exact bytes are
protected by `.gitattributes` because its SHA-256 is part of the accepted matrix.
Do not normalize or regenerate it without updating and reviewing that contract.

The matrix remains a proposal, with feedback weight zero and research training
not authorized. M6/M7 have not started. Milestone reports describe previous
verification records; local `output/` evidence referenced there is not uploaded.

## Ignored assets remaining on the original machine

| Asset | Needed for |
|---|---|
| `output/final/demo/model/` including `joint.pt`, backbone config and tokenizer files | Existing trained B demo and full-size B contract checks |
| `output/final/demo/demo.json`, `examples.json`, `results.json` | Demo integrity checks, examples and saved measured results |
| `output/person5/pretrained/` including weights, config and tokenizer | Authentic-tokenizer/tiny-fixture checks and full-size pretrained A compatibility |
| `output/final/data/` including split JSONLs, `dataset.json`, full participant histories, split manifest and confirmation fits | Complete frozen-cohort, source-join and length/target checks |
| `output/real_bias/jansen_overconfidence_participants.parquet` | Permitted real overconfidence input/label verification |
| `data/psych101/prompts_training.jsonl` | Original source-text and confirmation assessment verification |
| `output/final/run/` including selected B checkpoint and keyed validation/test predictions | Historical prediction comparisons and source-error availability checks |
| `output/integration/` and other `output/` runs/caches, `output/final/BiasFormer_Demo.zip` | Local verification logs, cohort manifests, temporary software artifacts and optional transport bundle |
| `data/external/`, virtual environments and Python caches | Downloaded upstream evidence and local runtime; not source deliverables |

Preserved B demo checkpoint SHA-256:
`2e91d8808702828f1669c4e051e9c260d9cd0642f71cd6ba7f310ca403ba48ce`.

Preserved pretrained base weight SHA-256:
`0a451cc20c2f8d1029dba4e2352c77c905474e27512d15a56565d4f6a740e9e3`.

Frozen split-manifest SHA-256:
`4f777a82909f0c78f1939ca2ab2652754cdf96667d24223e1bb015b8b4058846`.

The local demo ZIP and checkpoint copies are not GitHub release attachments or
Git LFS uploads. Preserve a separate copy of the complete demo directory or ZIP
if transporting the existing demonstration. The historical feature cache is not
consumed by the new M5 cohort evaluator.

## Verification on a prepared checkout

Install dependencies in a virtual environment using `requirements-integration.txt`.
Use `requirements-person5-lock.txt` as the original environment record, not as a
guarantee that every pinned wheel exists for every platform/Python version.
The recorded verification used Python 3.13, PyTorch 2.15 and Transformers 4.57.6.

From the repository root, with required local assets restored:

```powershell
python -m pytest tests/test_two_variant_contract.py tests/test_reward_integration.py tests/test_bias_integration.py tests/test_multitask_integration.py tests/test_feedback_integration.py -q
python -m pytest -q
python scripts/verify_demo.py
```

Use fresh temporary/evidence output paths for each run. Tests that need the
authentic tokenizer, raw corpus, frozen cohort or existing checkpoint explicitly
skip when those assets are absent. **A clean clone is not expected to reproduce
the recorded 469 passes with zero skips until the required assets are restored.**
Inspect skip counts; a fixture-only pass is not full real-data verification.
Untrained fixture predictions must never be reported as trained-A performance.

`Launch_BiasFormer.bat` serves an already prepared local bundle. The preparation
scripts can download data, derive labels, train heads and regenerate reports;
they are **not** read-only verification commands and were not run for this
preservation task. Do not use preparation to reconstruct or overwrite the
historical artifact set merely to test a checkout. Any later training,
reproduction, public release or M6 work requires its own explicit scope.

## Scientific limits retained

Confirmation validation has eight positive participants and cannot establish
strong discrimination. The selected feedback cohort is 73 pairs; the separately
named all-history mode has 1,607 eligible pairs and must not be pooled with it.
Historical sampled source-error joins are insufficient, and reversal adaptation
has no verified annotations. Existing exposed results are development/replication
evidence, not a newly reserved confirmatory cohort.
