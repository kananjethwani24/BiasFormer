"""Run: python test_parse.py  (no framework needed)"""

from run_pipeline import parse_transcript


def test_many_choices_on_one_line():
    # Balloon task: every pump is its own trial.
    text = (
        "Pump by pressing H, stop by pressing W.\n\n"
        "Balloon 1:\n"
        "You press <<H>> <<H>> <<W>>. You stop inflating the balloon and get 2 points.\n"
    )
    _, trials = parse_transcript(text)
    assert [t["action"] for t in trials] == ["H", "H", "W"]
    assert trials[0]["state"] == "You press"
    assert trials[0]["outcome"] == ""
    assert trials[2]["outcome"] == "You stop inflating the balloon and get 2 points."
    assert [t["trial_index"] for t in trials] == [0, 1, 2]


def test_options_come_from_participant_text():
    text = (
        "Press E to turn a card over, or C to stop.\n\n"
        "You press <<E>> and turn over a gain card.\n"
    )
    _, trials = parse_transcript(text)
    assert trials[0]["options"] == ["C", "E"]


def test_options_never_use_future_text():
    # Peterson-style: keys first appear in the problem text, not the instruction.
    text = (
        "Select between two options.\n\n"
        "Option L delivers 10 points. Option B delivers 5 points.\n"
        "You press <<B>>. You receive 5.0 points.\n\n"
        "Option K delivers 1 point. Option P delivers 2 points.\n"
        "You press <<K>>. You receive 1.0 points.\n"
    )
    _, trials = parse_transcript(text)
    assert trials[0]["options"] == ["B", "L"]  # K/P not visible yet
    assert set(trials[1]["options"]) == {"B", "K", "L", "P"}


def test_free_response_has_no_options():
    text = "How many will you get right?\nYou say <<4>>.\n"
    _, trials = parse_transcript(text)
    assert trials[0]["action"] == "4"
    assert trials[0]["options"] == []


def test_a_and_i_as_words_vs_keys():
    words = "Q1. A policeman said I would go.\nYou press <<J>>.\n"
    _, trials = parse_transcript(words)
    assert "A" not in trials[0]["options"] and "I" not in trials[0]["options"]

    keys = "Press I to go, or A to stop. Option A delivers 3 points.\nYou press <<A>>.\n"
    _, trials = parse_transcript(keys)
    assert trials[0]["options"] == ["A", "I"]


def test_empty_marker_skipped_without_gap():
    text = "Press X or Y.\n\nYou press <<X>>.\nYou press <<>>.\nYou press <<Y>>.\n"
    _, trials = parse_transcript(text)
    assert [t["action"] for t in trials] == ["X", "Y"]
    assert [t["trial_index"] for t in trials] == [0, 1]


def test_every_experiment_gets_equal_total_weight():
    import pandas as pd
    from run_pipeline import add_experiment_balance_weight

    df = pd.DataFrame({"experiment": ["big"] * 9 + ["small"] * 1})
    add_experiment_balance_weight(df)
    totals = df.groupby("experiment")["sample_weight"].sum()
    assert abs(totals["big"] - totals["small"]) < 1e-9
    assert abs(df["sample_weight"].mean() - 1) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
