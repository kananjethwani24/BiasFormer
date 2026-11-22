"""Bahrami fixed-action immediate-reward baseline, using preserved participant splits."""
import argparse
import json
from pathlib import Path
import numpy as np
from src.data import iter_histories, load_split_manifest
from src.reward.adapters import get_adapter
from src.reward.baselines import q_learning, fit_q_learning
from person3 import save


def run(histories_path, manifest_path, out):
    experiment="bahrami2020four/exp.csv"
    histories=list(iter_histories(histories_path,experiment))
    if not histories:
        raise ValueError("Bahrami absent; no replacement experiment is silently used")
    manifest=load_split_manifest(manifest_path)
    adapter=get_adapter(experiment)
    groups={s:[] for s in ("train","val","test")}
    for h in histories:
        if h.key not in manifest: raise ValueError("Missing preserved participant assignment")
        labels=h.trials[0].options
        if len(labels) < 2 or len(set(labels)) != len(labels): raise ValueError("Fixed distinct action labels required")
        if any(t.options != labels for t in h.trials): raise ValueError("Changing options require a task-specific Q adapter")
        if any(b.index != a.index+1 for a,b in zip(h.trials,h.trials[1:])): raise ValueError("Gaps require explicit reset semantics")
        observations=[adapter.extract(t.outcome) for t in h.trials]
        actions=[labels.index(t.action) for t in h.trials]
        groups[manifest[h.key]].append((h,actions,[o.value if o else None for o in observations]))
    counts={len(h.trials[0].options) for h in histories}
    if len(counts) != 1: raise ValueError("Baseline currently requires one action-space size")
    n_actions=counts.pop()
    rewards=np.array([r for _,_,rs in groups["train"] for r in rs if r is not None])
    if not len(rewards): raise ValueError("Training rewards required")
    mean,scale=float(rewards.mean()),max(float(rewards.std()),1e-8)
    normalize=lambda rs:[None if r is None else (r-mean)/scale for r in rs]
    fit=fit_q_learning([(a,normalize(rs)) for _,a,rs in groups["train"]],n_actions)
    summaries={}; errors=[]
    for split,sessions in groups.items():
        squared,absolute,nll,n=0.,0.,0.,0
        for h,actions,rewards in sessions:
            result=q_learning(actions,normalize(rewards),n_actions,fit["alpha"],fit["beta"])
            probs=result["choice_probs"]
            nll-=float(np.log(np.maximum(probs[np.arange(len(actions)),actions],1e-300)).sum())
            for t,r,v in zip(h.trials,rewards,result["values"]):
                if r is None: continue
                error=r-(v*scale+mean); squared+=error**2; absolute+=abs(error); n+=1
                errors.append(dict(experiment=h.experiment,participant=h.participant,trial_id=t.index,
                                   split=split,prediction_error=float(error)))
        decisions=sum(len(a) for _,a,_ in sessions)
        summaries[split]={"reward_n":n,"mse":squared/n if n else None,"mae":absolute/n if n else None,
                          "rmse":(squared/n)**.5 if n else None,"choice_nll":nll/decisions if decisions else None,
                          "choice_n":decisions}
    report={"status":"REAL behavioral baseline; not neural BiasFormer", "fit":fit,
            "training_reward_mean":mean,"training_reward_scale":scale,"splits":summaries,
            "rescorla_wagner":"Mathematically identical to this chosen-action immediate-reward update; not an independent comparison"}
    save(Path(out)/"summary.json",report); save(Path(out)/"prediction_errors.json",errors)
    with (Path(out)/"prediction_errors.jsonl").open("w",encoding="utf-8") as f:
        for row in errors:f.write(json.dumps(row,allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--histories",required=True); p.add_argument("--manifest",required=True); p.add_argument("--out",required=True)
    a=p.parse_args(); print(run(a.histories,a.manifest,a.out))
