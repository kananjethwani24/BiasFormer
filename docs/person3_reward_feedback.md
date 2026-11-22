# Person 3 repository integration

Person 3 lives in `person3/` and keeps its existing runnable CLI/module layout.
No existing Person 1 parser, Person 4 module, test, split or tracked artifact is
replaced. The root dependency file is unchanged; Person 3's requirements are
installed separately and are compatible with the existing minimum versions.

The integrated source includes reward/value heads, masked reward losses,
feedback-aware joint objectives, controlled feedback pairs and validation,
Q-learning/Rescorla-Wagner functions, behavioral/feedback metrics, model adapters,
independent tabular/neural studies, automated tests and reproducibility docs.

See [Person 3 setup and commands](../person3/README.md) and its
[shared-model contract](../person3/INTEGRATION.md).

## Publication exclusions

No data, generated result directories, trained checkpoints, prediction caches,
virtual environments, temporary files, secrets or credentials are included.
Person 3's ignore rules cover these artifacts without changing Person 4's
existing documented checkpoint exception. Old Person 1 parser copies and their
seven parser tests are omitted to keep the current root parser authoritative.

Historical development reports refer to local files intentionally not versioned.
The 80.74% result belongs to an auxiliary classifier, not a supplied shared
Transformer. Real-data studies are not retrained during repository integration.

## Verification

Before integration, the existing suite completed with 232 passed and 1 skipped.
After integration:

- Repository-wide `python -m pytest -q`: **323 passed, 1 skipped**.
- From `person3/`, `python -m pytest -q`: **91 passed**.
- `python person3.py synthetic-check`: passed end-to-end reward training and
  feedback-inference software validation; this is not a real-data result.
- The new `--histories` CLI option is accepted by the choice-study runner.
- All pre-existing tracked files retain their exact SHA-256 hashes.

The skipped existing test is
`tests/test_psych101_overconfidence.py::test_real_official_key_reproduces_authors_scores`:
its OSF files have not been downloaded. The seven existing insufficient-label
warnings were already present before integration. Real-data retraining and
shared-Transformer inference were not run; those require external data and the
actual Person 2 checkpoint, neither of which is being published here.

The commit is intended only for `person3-reward-feedback`, without merge,
force-push or history rewrite.
