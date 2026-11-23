"""Load a user-supplied Person 2 predictor factory and evaluate saved masking pairs."""
import argparse
import importlib
import json
from pathlib import Path
from itertools import groupby
from src.data import iter_histories, load_split_manifest
from src.feedback.pairs import make_pair
from src.feedback.inference import evaluate_pairs
from src.reward.adapters import get_adapter
from person3 import save


def reconstruct(histories_path, records, experiment):
    return list(iter_reconstruct(histories_path, records, experiment))


def iter_reconstruct(histories_path, records, experiment, manifest=None):
    """Saved records must retain source participant order; contexts are streamed."""
    groups=iter(groupby(records, key=lambda row: (row["experiment"], str(row["participant"]))))
    pending=next(groups, None)
    adapter=get_adapter(experiment)
    for history in iter_histories(histories_path,experiment):
        if pending is None:
            return
        if pending[0] != history.key:
            continue
        positions={t.index:i for i,t in enumerate(history.trials)}
        for row in pending[1]:
            if row["experiment"] != experiment or row["manipulation"] != "mask":
                raise ValueError("CLI supports masking records from one experiment")
            if manifest is not None and manifest.get(history.key) != row.get("split"):
                raise ValueError("Saved pair split does not match the preserved manifest")
            if row["prediction_trial_id"] not in positions:
                raise ValueError("Saved target trial absent from current data")
            pair=make_pair(history,positions[row["prediction_trial_id"]],adapter,max_history=row["max_history"])
            expected=pair.record()
            if any(row.get(k) != v for k,v in expected.items()):
                raise ValueError("Pair metadata differs from reconstructed source data")
            yield pair
        pending=next(groups, None)
    if pending is not None:
        raise ValueError("Saved participant absent or records not in source participant order")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("histories","pairs","experiment","predictor","model-id","out"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--split",choices=["train","val","test"],default="test")
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--config",default="configs/person3.json")
    p.add_argument("--manifest", default="results/split_manifest.json")
    p.add_argument("--synthetic", action="store_true", help="Explicit software-only labeling")
    args=p.parse_args()
    if Path(args.out).exists() or Path(args.out).with_suffix('.records.jsonl').exists():
        raise ValueError('Feedback outputs already exist; choose a new destination')
    module,name=args.predictor.split(":",1)
    predictor=getattr(importlib.import_module(module),name)()
    config=json.loads(Path(args.config).read_text())
    manifest=load_split_manifest(args.manifest)
    output=Path(args.out); output.parent.mkdir(parents=True,exist_ok=True)
    records_path=output.with_suffix(".records.jsonl")
    save(output, {"status":"INCOMPLETE inference", "model_id":args.model_id})
    with open(args.pairs,encoding="utf-8") as f, records_path.open("w",encoding="utf-8") as sink:
        records=(r for line in f if (r:=json.loads(line))["split"] == args.split)
        pairs=iter_reconstruct(args.histories,records,args.experiment,manifest)
        result=evaluate_pairs(pairs,predictor,get_adapter(args.experiment),args.model_id,
            batch_size=args.batch_size,base=config["js_log_base"],synthetic=args.synthetic,
            record_sink=lambda row:sink.write(json.dumps(row,allow_nan=False)+"\n"),retain_records=False)
    result["records_file"]=records_path.name
    result["split"]=args.split
    save(args.out,result)
    print(f"Saved {args.out}")


if __name__ == "__main__": main()
