# Where to find everything

Main project folder:

`C:\Users\umeka\Documents\Codex\2026-10-13\ti\outputs\BiasFormer_person3`

Complete ZIP:

`C:\Users\umeka\Documents\Codex\2026-10-13\ti\outputs\BiasFormer_person3_complete.zip`

Inside the project folder:

- `src/reward/`: reward adapters, value head/trainer and behavioral baselines.
- `src/feedback/`: controlled pairs, losses, sensitivity metrics, inference,
  human descriptions and model comparison.
- `src/data.py`: data adaptation, legal pre-decision context and split preservation.
- `src/integration.py`: shared choice/reward/feedback training objective.
- `output/`: the actual data from your supplied fixed Person 1 ZIP, copied unchanged.
- `results/peterson_full/masking_pairs.jsonl`: all 910,303 validated Peterson pairs.
- `results/peterson_full/behavior.jsonl`: real descriptive human transitions.
- `results/peterson_full/summary.json`: pair counts, descriptions and reward baseline.
- `results/split_manifest.json`: exact original participant assignments.
- `results/completion_audit.json`: independent record checks and source-data hashes.
- `results/pytest.log`: latest test results.
- `results/synthetic_validation/`: software-only tests and synthetic checkpoint.
- `results/readiness.json`: remaining external dependencies.
- `tests/`: automated tests, including workflow, leakage and alignment checks.
- `README.md`: installation and routine commands.
- `INTEGRATION.md`: Person 2 and Person 5 integration instructions.
- `IMPLEMENTATION_REPORT.md`: completed work and remaining research dependencies.

Command-line entry points are in the project root: `person3.py`,
`export_representations.py`, `train_value.py`, `evaluate_feedback.py`,
`compare_feedback.py`, `analyze_prediction_errors.py`, `run_baselines.py`,
`synthetic_check.py` and `check_readiness.py`.

## Research status

Person 3's standalone software and the available real-data preprocessing/
diagnostics are implemented. The user confirmed that no Person 2 model is
available. Real shared-model training and inference therefore remain pending;
the integration code is ready for that model. Bahrami is not in the supplied
dataset, so its earlier experiment also requires the actual Bahrami files and
original split manifest. Real swaps require task-specific scientific justification.

No Git commands, commits, pushes, branch changes or Git metadata changes were performed.
