"""Compare two completed model runs; no model inference or model fitting."""
import argparse
import json
from pathlib import Path
from src.feedback.comparison import compare_runs
from person3 import save


def load_run(path):
    path=Path(path)
    summary=json.loads(path.read_text(encoding="utf-8"))
    if summary.get("records") is not None:
        return summary, iter(summary["records"])
    records_path=path.parent/summary["records_file"]
    def rows():
        with records_path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
    return summary,rows()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",required=True); p.add_argument("--feedback",required=True); p.add_argument("--out",required=True)
    args=p.parse_args()
    a,ar=load_run(args.baseline); b,br=load_run(args.feedback)
    result=compare_runs(a,b,ar,br)
    save(args.out,result)
    print(json.dumps(result,indent=2))
