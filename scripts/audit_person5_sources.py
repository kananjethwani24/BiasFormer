"""Optional online audit of one official Psych-101 participant per supported task.

This checks parsing and decision-time inputs, never model performance. Raw source
responses stay in the ignored output directory. The regular tests are offline.
"""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_pipeline import build_trial_table, clean_trial_table
from biasformer import person2 as p2
from biasformer.joint_data import corrected_options, choice_examples, validate_examples
from biasformer.joint_training import sha256, save_json


def audit(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for key, experiment in p2.EXPS.items():
        response = requests.get("https://datasets-server.huggingface.co/filter",
            params=dict(dataset="marcelbinz/Psych-101", config="default", split="train",
                        where=f'"experiment"=\'{experiment}\'', length=1), timeout=30)
        response.raise_for_status()
        path = out / f"{key}_source_response.json"
        path.write_bytes(response.content)
        source = response.json()
        rows = [r["row"] for r in source["rows"]]
        if len(rows) != 1 or rows[0]["experiment"] != experiment:
            raise ValueError("Dataset preview did not return the requested source")
        frame = clean_trial_table(build_trial_table(pd.DataFrame(rows)), verbose=False)
        frame = corrected_options(frame, key)
        examples = choice_examples(frame, key, feedback_mask=True)
        validate_examples({"test": examples})
        if len(frame) < 2: raise ValueError("Source participant has fewer than two parsed trials")
        timing = p2.leak_test(frame, key, n=1, probe_pos=min(10, len(frame)-2))
        if not all(timing.values()): raise AssertionError(timing)
        results[key] = dict(experiment=experiment, participants=1, trials=len(examples),
            feedback_pairs=sum("modified_inputs" in r for r in examples),
            leakage_tests=timing, source_response_sha256=sha256(path))
        print(key, json.dumps(results[key]), flush=True)
    save_json(out / "audit.json", dict(
        status="Real-source parser/input-timing audit only; not trained-model results",
        experiments=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "output/person5/source_audit"))
    audit(parser.parse_args().out)
