"""
BiasFormer - Person 1 pipeline: raw Psych-101 -> structured, split dataset
============================================================================

HOW TO USE THIS FILE
---------------------
1. Set DATA_PATH below to point at your copy of the dataset, OR leave it as
   None to load directly from HuggingFace (needs internet + `pip install
   datasets`).
2. Run: python run_pipeline.py
3. Look in ./output/ for the results.

Supported DATA_PATH formats: .jsonl, .parquet, .csv (must have columns
'text', 'experiment', 'participant' -- this matches the official
marcelbinz/Psych-101 schema).
"""

import json
import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG - edit these two things for your setup
# ---------------------------------------------------------------------------

DATA_PATH = None  # e.g. Path("prompts_training.jsonl") -- or None to use HF `datasets`

# Which experiments to keep. Leave as None on your FIRST run -- the script
# will print every available experiment name + participant count so you can
# choose. Then paste your chosen names in here and re-run.
SELECTED_EXPERIMENTS = [
    "jansen2021dunningkruger/exp1.csv",
    "peterson2021using/exp1.csv",
    "wulff2018description/exp1.csv",
    "wulff2018sampling/exp1.csv",
    "frey2017risk/exp1.csv",
    "frey2017cct/exp1.csv",
    "ruggeri2022globalizability/exp1.csv",
]

OUTPUT_DIR = Path("output")
TRAIN_FRAC, VAL_FRAC = 0.8, 0.1  # test = the remainder (0.1)
RANDOM_SEED = 42
MIN_TRIALS_PER_SESSION = 3  # sessions shorter than this get dropped during cleaning


# ---------------------------------------------------------------------------
# STEP 1: Load the raw data
# ---------------------------------------------------------------------------

def load_raw_data(path):
    if path is None:
        from datasets import load_dataset
        ds = load_dataset("marcelbinz/Psych-101")["train"]
        return ds.to_pandas()

    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.open()]
        return pd.DataFrame(rows)
    elif path.suffix == ".parquet":
        return pd.read_parquet(path)
    elif path.suffix == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")


# ---------------------------------------------------------------------------
# STEP 2: Explore & select experiments
# ---------------------------------------------------------------------------

def summarize_experiments(df):
    summary = (
        df.groupby("experiment")["participant"]
        .nunique()
        .sort_values(ascending=False)
        .rename("n_participants")
        .reset_index()
    )
    return summary


# ---------------------------------------------------------------------------
# STEP 3: Parse each session (text blob) into individual trials
# ---------------------------------------------------------------------------

# Every human choice in Psych-101 is guaranteed to be wrapped in << >>
# (confirmed by the official dataset card), so we anchor on that rather
# than on any particular verb ("press"/"choose"/"select"), making this
# robust across differently-worded experiments.
# The outcome stops at the end of the line OR at the next "<<", because some
# tasks put many choices on one line (balloon task: "You press <<H>> <<H>>
# <<W>>. You get 3 points."). Stopping only at "\n" would swallow every
# choice after the first one on that line.
CHOICE_PATTERN = re.compile(r"<<(.*?)>>((?:(?!<<)[^\n])*)")

# Response keys are random letters chosen PER PARTICIPANT (one person presses
# E/C, the next K/O), and they are stated in the text the participant sees
# ("Press E to ...", "Option L delivers ...", "buttons J, E, V, H, and G").
# So a trial's options = standalone capital letters in the instruction and in
# the states seen so far.
KEY_LETTER = re.compile(r"\b([A-Z])\b")
# "A" and "I" are also English words ("A policeman ...", "I would ...") but
# they are real keys in thousands of transcripts, so only drop them when they
# start a lowercase phrase that is not a key mention like "A or B",
# "or A to stop" or "Option A delivers".
A_OR_I_AS_WORD = re.compile(
    r"(?<![Pp]ress )(?<![Pp]ressing )(?<!Option )(?<!Lottery )(?<!or )(?<!and )\b[AI](?= (?!or\b|and\b)[a-z])"
)


def option_keys(text: str):
    return set(KEY_LETTER.findall(A_OR_I_AS_WORD.sub(" ", text)))


def parse_transcript(text: str):
    """Returns (instruction, [trial_dict, trial_dict, ...]).

    IMPORTANT: the instruction is everything before the FIRST LINE that
    contains a choice marker -- not just "before the first <<". If we cut
    at the first "<<" directly, trial 1's own state text (e.g. "D: piecrust,
    P: game, and H: bracelet.") gets wrongly absorbed into the instruction,
    leaving trial 1 with an empty state. Splitting by line first avoids this.
    """
    lines = text.split("\n")
    first_trial_line = next((i for i, ln in enumerate(lines) if "<<" in ln), None)
    if first_trial_line is None:
        return text.strip(), []

    instruction = "\n".join(lines[:first_trial_line]).strip()
    trial_region = "\n".join(lines[first_trial_line:])

    matches = list(CHOICE_PATTERN.finditer(trial_region))
    trials = []
    seen_keys = option_keys(instruction)
    for i, m in enumerate(matches):
        action = m.group(1).strip()
        outcome = m.group(2).strip()
        if outcome.startswith("."):
            outcome = outcome[1:].strip()
        start = matches[i - 1].end() if i > 0 else 0
        state = trial_region[start : m.start()].strip()
        seen_keys |= option_keys(state)
        # Empty markers are parse failures. Skip them here, not in cleaning,
        # so previous_action/previous_outcome never point across a gap.
        if not action:
            continue
        # "You say <<50>>%" is a free-text/number answer, not a key press,
        # so it has no fixed option set.
        options = [] if state.endswith("say") else sorted(seen_keys)
        trials.append(
            {
                "trial_index": len(trials),
                "state": state,
                "options": options,
                "action": action,
                "outcome": outcome,
            }
        )
    return instruction, trials


def build_trial_table(df):
    """STEP 3 + STEP 4: parse every row, and add the derived fields
    (options, previous_action, previous_outcome, current_decision)."""

    # Single pass: parse every session once, keep instruction + trials.
    parsed_sessions = []  # list of (experiment, participant, instruction, trials)
    for row in df.itertuples(index=False):
        instruction, trials = parse_transcript(row.text)
        if trials:
            parsed_sessions.append((row.experiment, row.participant, instruction, trials))

    records = []
    for experiment, participant, instruction, trials in parsed_sessions:
        prev_action, prev_outcome = None, None
        for t in trials:
            records.append(
                {
                    "experiment": experiment,
                    "participant": participant,
                    "trial_index": t["trial_index"],
                    "instruction": instruction,
                    "state": t["state"],
                    "options": t["options"],
                    "previous_action": prev_action,
                    "previous_outcome": prev_outcome,
                    "current_decision": t["action"],   # what we ultimately predict
                    "outcome": t["outcome"],            # result of THIS trial
                }
            )
            prev_action, prev_outcome = t["action"], t["outcome"]

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# STEP 4.5: Clean the structured trials
# ---------------------------------------------------------------------------

def clean_trial_table(df, min_trials_per_session=3, verbose=True):
    """
    Removes junk from the parsed trial table:
      - exact duplicate rows (can happen if a participant's row appears
        twice in the raw data)
      - whole participant-experiment sessions that are too short to be
        useful for sequence modeling (default: fewer than 3 trials)
      - normalizes stray whitespace left over from manual transcription
        (double spaces, leading/trailing spaces)

    Prints a short report of what was removed and why, so nothing silently
    disappears without you knowing.
    """
    start_n = len(df)
    report = {}

    # 1. Normalize whitespace in every text column.
    text_cols = [
        "instruction", "state", "previous_action",
        "previous_outcome", "current_decision", "outcome",
    ]
    for col in text_cols:
        df[col] = df[col].apply(
            lambda x: re.sub(r"\s+", " ", x).strip() if isinstance(x, str) else x
        )

    # 2. Drop exact duplicate rows. ('options' holds a list, which pandas
    #    can't hash for dedup, so we compare every OTHER column instead.)
    before = len(df)
    dedup_cols = [c for c in df.columns if c != "options"]
    df = df.drop_duplicates(subset=dedup_cols)
    report["dropped_duplicates"] = before - len(df)

    # 3. Drop participant-experiment sessions that are too short to give a
    #    model any meaningful sequence to learn from.
    before = len(df)
    session_lengths = df.groupby(["experiment", "participant"])["trial_index"].transform("count")
    df = df[session_lengths >= min_trials_per_session]
    report["dropped_too_short_sessions"] = before - len(df)

    if verbose:
        print(f"  cleaning: {start_n} -> {len(df)} rows")
        for k, v in report.items():
            print(f"    {k}: {v}")

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# STEP 5: Build participant histories (nested, ordered sequences)
# ---------------------------------------------------------------------------

def build_participant_histories(trial_df):
    histories = []
    for (experiment, participant), group in trial_df.groupby(["experiment", "participant"]):
        group = group.sort_values("trial_index")
        histories.append(
            {
                "experiment": experiment,
                "participant": participant,
                "n_trials": len(group),
                # One instruction per session, so store it once here instead
                # of repeating it inside every trial.
                "instruction": group["instruction"].iloc[0],
                "trials": group.drop(
                    columns=["experiment", "participant", "instruction"]
                ).to_dict(orient="records"),
            }
        )
    return histories


# ---------------------------------------------------------------------------
# STEP 6: Participant-held-out split
# ---------------------------------------------------------------------------

def participant_held_out_split(trial_df, train_frac, val_frac, seed):
    splits = {"train": [], "val": [], "test": []}

    # Split WITHIN each experiment so every experiment is represented in
    # every split, then split by unique participant id (never by row).
    for experiment, group in trial_df.groupby("experiment"):
        participants = group["participant"].unique()
        rng = pd.Series(participants).sample(frac=1, random_state=seed)  # shuffle
        n = len(rng)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)

        train_ids = set(rng.iloc[:n_train])
        val_ids = set(rng.iloc[n_train : n_train + n_val])
        test_ids = set(rng.iloc[n_train + n_val :])

        splits["train"].append(group[group["participant"].isin(train_ids)])
        splits["val"].append(group[group["participant"].isin(val_ids)])
        splits["test"].append(group[group["participant"].isin(test_ids)])

    splits = {k: pd.concat(v, ignore_index=True) for k, v in splits.items()}
    for split_df in splits.values():
        add_experiment_balance_weight(split_df)
    return splits


def add_experiment_balance_weight(split_df):
    """Experiments differ ~50x in trial count (balloon task: 1.5M trials,
    description lotteries: 28k), so an unweighted loss is mostly the biggest
    tasks. sample_weight gives every experiment the same total weight within
    the split (mean weight = 1). Use it in the loss, or ignore it to train
    on raw counts -- no rows are dropped either way."""
    trials_per_experiment = split_df.groupby("experiment")["experiment"].transform("size")
    n_experiments = split_df["experiment"].nunique()
    split_df["sample_weight"] = len(split_df) / (n_experiments * trials_per_experiment)


# ---------------------------------------------------------------------------
# STEP 7: Save outputs
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("STEP 1: loading raw data...")
    raw_df = load_raw_data(DATA_PATH)
    print(f"  -> {len(raw_df)} raw rows (one per participant-session)")

    print("\nSTEP 2: experiment summary")
    summary = summarize_experiments(raw_df)
    print(summary.head(20).to_string(index=False))
    summary.to_csv(OUTPUT_DIR / "experiment_summary.csv", index=False)
    print(f"  -> full list saved to {OUTPUT_DIR/'experiment_summary.csv'}")

    if SELECTED_EXPERIMENTS is None:
        print(
            "\n>>> SELECTED_EXPERIMENTS is not set yet. Open "
            f"{OUTPUT_DIR/'experiment_summary.csv'}, pick 5-10 experiment "
            "names, paste them into SELECTED_EXPERIMENTS at the top of this "
            "file, and re-run. Stopping here for now."
        )
        return

    filtered_df = raw_df[raw_df["experiment"].isin(SELECTED_EXPERIMENTS)]
    print(f"\nFiltered to {len(filtered_df)} rows across {len(SELECTED_EXPERIMENTS)} experiments")

    print("\nSTEP 3+4: parsing transcripts into structured trials...")
    trial_df = build_trial_table(filtered_df)
    print(f"  -> {len(trial_df)} trial-level rows (before cleaning)")

    print("\nSTEP 4.5: cleaning...")
    trial_df = clean_trial_table(trial_df, min_trials_per_session=MIN_TRIALS_PER_SESSION)
    trial_df.to_parquet(OUTPUT_DIR / "trials_structured.parquet", index=False)

    print("\nSTEP 5: building participant histories...")
    histories = build_participant_histories(trial_df)
    with open(OUTPUT_DIR / "participant_histories.jsonl", "w") as f:
        for h in histories:
            f.write(json.dumps(h) + "\n")
    print(f"  -> {len(histories)} participant-experiment histories saved")

    print("\nSTEP 6: participant-held-out split...")
    splits = participant_held_out_split(trial_df, TRAIN_FRAC, VAL_FRAC, RANDOM_SEED)
    for name, split_df in splits.items():
        n_participants = split_df["participant"].nunique()
        print(f"  {name}: {len(split_df)} trials, {n_participants} unique participants")

    print("\nSTEP 7: saving splits...")
    for name, split_df in splits.items():
        split_df.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
        split_df.to_parquet(OUTPUT_DIR / f"{name}.parquet", index=False)

    print(f"\nDone. Everything is in {OUTPUT_DIR.resolve()}/")


if __name__ == "__main__":
    main()
