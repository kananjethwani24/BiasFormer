# BiasFormer

BiasFormer is a data-preparation pipeline for the Psych-101 dataset, designed to turn raw experiment transcripts into structured trial-level data, participant histories, and train/validation/test splits suitable for behavioral modeling and sequence learning.

This project focuses on a curated subset of seven experiments from the Psych-101 corpus, with the pipeline implemented in `run_pipeline.py`.

## Project goal

The goal is to:

- load the raw Psych-101 dataset
- identify usable experiments
- parse each transcript into structured trials
- clean malformed rows and too-short sessions
- build ordered participant histories
- create per-experiment participant-held-out train/validation/test splits
- save all intermediate and final artifacts to the `output/` directory

## Repository structure

```text
Biasformer/
├── README.md
├── run_pipeline.py
├── test_parse.py
├── data/
│   └── raw/
├── output/
│   ├── experiment_summary.csv
│   ├── participant_histories.jsonl
│   ├── trials_structured.parquet
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   ├── train.parquet
│   ├── val.parquet
│   ├── test.parquet
│   └── README.md
└── __pycache__/
```

## Dataset source

The pipeline loads the official `marcelbinz/Psych-101` dataset from Hugging Face by default:

```python
load_dataset("marcelbinz/Psych-101")["train"]
```

If a local dataset file is available, it can also be provided via `DATA_PATH` in `run_pipeline.py`.

## Selected experiments

The project currently uses these seven experiments:

- `jansen2021dunningkruger/exp1.csv`
- `peterson2021using/exp1.csv`
- `wulff2018description/exp1.csv`
- `wulff2018sampling/exp1.csv`
- `frey2017risk/exp1.csv`
- `frey2017cct/exp1.csv`
- `ruggeri2022globalizability/exp1.csv`

These were selected because they are relevant behavioral and decision-making studies and fit the bias-focused modeling objective.

## Pipeline overview

The project pipeline is implemented in `run_pipeline.py` and contains the following stages:

### 1) Load raw data

- reads the raw Psych-101 dataset from Hugging Face or a local file
- expects the standard schema with fields like:
  - `text`
  - `experiment`
  - `participant`

### 2) Explore and summarize experiments

- groups the dataset by experiment
- counts participants per experiment
- saves the summary to `output/experiment_summary.csv`

### 3) Parse transcripts into structured trials

The pipeline detects choice markers using the pattern:

```python
CHOICE_PATTERN = re.compile(r"<<(.*?)>>((?:(?!<<)[^\n])*)")
```

For each transcript, it extracts:

- instruction text
- trial state text
- chosen action
- trial outcome
- trial index
- the trial's option keys (see below)

Some tasks put many choices on one line (balloon task: `You press <<H>> <<H>> <<W>>.`). Each `<<...>>` is its own trial; a trial's outcome stops at the next `<<` or end of line.

### 4) Clean the parsed data

The cleaning stage removes:

- exact duplicate rows
- participant-experiment sessions with fewer than 3 trials
- stray whitespace artifacts from transcript parsing

The resulting file is:

- `output/trials_structured.parquet`

### 5) Build participant histories

Each participant-experiment pair is reordered by trial index and saved as a structured JSON object with:

- `experiment`
- `participant`
- `n_trials`
- `instruction` (stored once per session, not inside each trial)
- ordered `trials` list

Output:

- `output/participant_histories.jsonl`

### 6) Create train/validation/test split

The pipeline performs a participant-held-out split within each experiment, preserving each experiment’s representation across splits.

Outputs:

- `output/train.csv`
- `output/val.csv`
- `output/test.csv`

Parquet versions are also saved:

- `output/train.parquet`
- `output/val.parquet`
- `output/test.parquet`

## Output schema

The main structured dataset contains the following columns:

- `experiment`
- `participant`
- `trial_index`
- `instruction`
- `state`
- `options`
- `previous_action`
- `previous_outcome`
- `current_decision`
- `outcome`
- `sample_weight` (train/val/test only, see below)

This schema is designed for sequential modeling of decision trajectories and participant behavior.

## Important implementation notes

### Per-trial options

Psych-101 picks random response keys **per participant** (one person presses E/C, the next K/O), and states them in the text the participant sees ("Press E to ...", "Option L delivers ...", "buttons J, E, V, H, and G").

So a trial's `options` = the standalone capital letters in the instruction plus the states seen up to that trial. No future trials, no other participants. `A` and `I` are dropped only when used as English words ("A policeman ...", "I would ..."), since they are also real keys. Free-text answers (`You say <<50>>%`) get `options = []`.

Checked on the full raw data for all 7 experiments: every key-press action is inside its trial's `options`. Parser checks: `python test_parse.py`.

Empty `<<>>` markers are skipped while parsing, so `previous_action`/`previous_outcome` never jump over a dropped trial.

### Per-experiment split methodology

The split follows the reference methodology used in the underlying study design: each experiment is split separately into train/validation/test subsets by participant, rather than using a global participant split across all experiments.

This matches the paper’s experimental structure because the independent experiments are separate tasks/studies rather than a single shared participant pool.

## Running the pipeline

From the project root:

```bash
python run_pipeline.py
```

This will:

1. load the dataset
2. print the experiment summary
3. filter to the selected experiments
4. parse transcript rows into trial-level data
5. clean and save the structured table
6. create participant histories
7. split by participant into train/validation/test sets
8. write outputs to `output/`

## Current status

The project has successfully processed the real Psych-101 dataset and generated the output files.

Verified pipeline outputs include:

- `output/trials_structured.parquet`
- `output/participant_histories.jsonl`
- `output/train.csv`
- `output/val.csv`
- `output/test.csv`

The processed run completed successfully with the following final split summary:

- Train: 3,586,718 trials, 14,988 participants
- Validation: 447,702 trials, 3,347 participants
- Test: 447,824 trials, 3,334 participants

### Experiment balance weights

Trial counts differ a lot between experiments (balloon task about 1.2M train trials, description lotteries about 22k). Every split has a `sample_weight` column so each experiment gets the same total weight inside that split (mean weight = 1). Multiply the per-row loss by it to balance tasks, or ignore it to train on raw counts. No rows are dropped.

### Feedback availability per experiment

`outcome` is the feedback shown after a choice. It is mostly present for frey2017cct, wulff2018sampling and peterson2021using. In the balloon task only the last press of each balloon has an outcome (the explode/collect message). ruggeri2022globalizability and wulff2018description show no feedback, and jansen2021dunningkruger almost none. Reward/feedback losses should be masked on rows with an empty outcome.

### Bias coverage

Of the four target biases, overconfidence maps to jansen2021dunningkruger and framing-style choices to ruggeri2022globalizability. A keyword search over all Psych-101 experiments found no anchoring or confirmation-bias task. Covering those needs a dataset outside Psych-101 or a narrower bias scope.

## Notes

- This project is focused on dataset preparation and structured behavioral modeling inputs.
- It is not yet a full training pipeline or a model-serving application.
- The output is meant to support downstream sequence-modeling experiments, behavioral analysis, and bias-structured prediction tasks.

## Future work opportunities

Potential next steps after the data-preparation stage include:

- building a model-training pipeline
- adding experiment-level metadata joins
- creating a canonical benchmark config
- evaluating model performance on train/val/test splits
- adding notebook-based exploratory analysis

## License

This project is intended for research and academic use as part of the BiasFormer pipeline work.
