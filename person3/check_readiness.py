"""Read-only readiness report; this command never downloads models or creates splits."""
import argparse
import json
from pathlib import Path


def check(root, encoder=None, bahrami_histories=None, bahrami_manifest=None):
    root=Path(root).resolve()
    dataset=root/"output/participant_histories.jsonl"
    manifest=root/"results/split_manifest.json"
    full_summary=root/"results/peterson_full/summary.json"
    report={"project_path":str(root),"dataset_path":str(dataset),"dataset_present":dataset.is_file(),
            "split_manifest_path":str(manifest),"split_manifest_present":manifest.is_file(),
            "person2_encoder_supplied":bool(encoder),
            "bahrami_histories_present":bool(bahrami_histories and Path(bahrami_histories).is_file()),
            "bahrami_original_manifest_present":bool(bahrami_manifest and Path(bahrami_manifest).is_file()),
            "full_peterson_pairs_complete":False,"waiting_for":[]}
    if full_summary.is_file():
        summary=json.loads(full_summary.read_text(encoding="utf-8"))
        report["full_peterson_pairs_complete"]=summary.get("status","").startswith("COMPLETE") and summary.get("pair_cap") is None
        report["peterson_pairs"]=summary.get("pairs")
    if not encoder:report["waiting_for"].append("Person 2 encoder/checkpoint and choice predictor")
    if not report["bahrami_histories_present"]:report["waiting_for"].append("Bahrami data to reproduce the earlier Bahrami experiment")
    if not report["bahrami_original_manifest_present"]:report["waiting_for"].append("Original Bahrami participant split manifest")
    report["note"]="A supplied encoder string is not a completed audit or a verified checkpoint. No real neural result is claimed."
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default=str(Path(__file__).parent));p.add_argument("--encoder")
    p.add_argument("--bahrami-histories");p.add_argument("--bahrami-manifest")
    a=p.parse_args();print(json.dumps(check(a.root,a.encoder,a.bahrami_histories,a.bahrami_manifest),indent=2))
