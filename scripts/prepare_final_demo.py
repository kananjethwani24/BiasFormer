"""Prepare a reproducible real-data CPU demonstration cohort, preserving full-cohort splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_pipeline import participant_held_out_split, build_trial_table, clean_trial_table
from biasformer.joint_data import (choice_examples, bias_examples, corrected_options,
    validate_examples, write_jsonl, SPLITS)
from biasformer.joint_training import save_json, sha256
from biasformer.bias_schema import LABEL_COLUMNS, INTENSITY_COLUMNS


def fit_confirmation(job):
    from biasformer.psych101_confirmation import label_participants
    row, seed = job
    return label_participants(pd.DataFrame([row]), seed=seed).iloc[0].to_dict()


def prepare(out, seed=42):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "data/psych101/prompts_training.jsonl"
    if sha256(source) != "7a370a94084acd6f73f20d6559214683cfadcab8a1f69e369df285ba75ccef01":
        raise ValueError("Psych-101 source hash differs from the reviewed corpus")
    wanted = {"peterson2021using/exp1.csv", *[f"garcia2023experiential/exp{i}.csv" for i in range(1,5)]}
    sessions = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["experiment"] in wanted:
                row["participant"] = str(row["participant"])
                sessions.append(row)
    frame = pd.DataFrame(sessions)
    folds = participant_held_out_split(frame[["experiment","participant"]], .8,.1,seed)
    assignments = {(r.experiment,str(r.participant)): s for s,f in folds.items() for r in f.itertuples()}
    frame['split']=[assignments[(e,p)] for e,p in zip(frame.experiment,frame.participant)]
    parts, histories, choices, conf_selected = {s:[] for s in SPLITS}, [], [], []
    for split in SPLITS:
        for experiment in sorted(wanted):
            group = frame[(frame.experiment==experiment) & (frame.split==split)]
            count = ({"train":96,"val":24,"test":24}[split] if experiment.startswith("peterson")
                     else {"train":8,"val":2,"test":2}[split])
            selected = random.Random(seed).sample(group.to_dict("records"), min(count,len(group)))
            if not experiment.startswith("peterson"):
                conf_selected.extend(selected); continue
            trials = corrected_options(clean_trial_table(build_trial_table(pd.DataFrame(selected)),verbose=False),"peterson")
            for _, g in trials.groupby("participant",sort=False):
                from biasformer import person2 as p2
                _, carried = p2.split_instruction("peterson",g.instruction.iloc[0])
                for idx,row in g.iterrows():
                    if p2.strip_press(row.state): carried=p2.strip_press(row.state)
                    trials.at[idx,"state"]=carried
            examples = choice_examples(trials,"peterson",max_history=2,feedback_mask=True)
            by_person={}
            for row in examples: by_person.setdefault(row["participant"],[]).append(row)
            for participant, rows in by_person.items():
                # Select trials after complete legal histories have been constructed.
                sample=random.Random(f"{seed}:{participant}").sample(rows,min(4,len(rows)))
                sample.sort(key=lambda r:r["trial_index"])
                parts[split].extend(sample)
            for participant,g in trials.groupby("participant",sort=False):
                histories.append(dict(experiment=experiment,participant=str(participant),instruction=g.instruction.iloc[0],
                    trials=[dict(trial_index=int(r.trial_index),state=r.state,options=list(r.options),
                                 current_decision=r.current_decision,outcome=r.outcome) for r in g.itertuples()]))
        print(split,"choice examples",len(parts[split]),flush=True)
    # The official-key validated table is produced by the existing Person 4 pipeline.
    jansen_path=ROOT/"output/real_bias/jansen_overconfidence_participants.parquet"
    jansen=pd.read_parquet(jansen_path)
    sampled=[]
    for split in SPLITS:
        group=jansen[jansen.split==split]
        sampled.extend(random.Random(seed).sample(group.to_dict("records"),min(len(group),{"train":256,"val":64,"test":64}[split])))
    jansen_sample=pd.DataFrame(sampled)
    labels=[]
    for r in sampled:
        label={k:r[k] for k in ("experiment","participant","split")}
        label.update({c:float("nan") for c in (*LABEL_COLUMNS,*INTENSITY_COLUMNS)})
        label.update(bias_overconfidence=r["bias_overconfidence"],bias_overconfidence_intensity=r["bias_overconfidence_intensity"])
        labels.append(label)
    cache_path=out/"confirmation_fits.csv"
    cached=pd.read_csv(cache_path,dtype={"participant":str}).to_dict("records") if cache_path.exists() else []
    fits={(r["experiment"],str(r["participant"])):r for r in cached}
    jobs=[(r,seed+i) for i,r in enumerate(conf_selected) if (r["experiment"],r["participant"]) not in fits]
    print("Confirmation fits remaining:",len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=2) as executor:
        for i,result in enumerate(executor.map(fit_confirmation,jobs)):
            fits[(result["experiment"],str(result["participant"]))]=result
            pd.DataFrame(fits.values()).to_csv(cache_path,index=False)
            print("Confirmation fit",i+1,"/",len(jobs),"assessable",pd.notna(result["bias_confirmation"]),flush=True)
    for r in conf_selected:
        key=(r["experiment"],r["participant"]); result=fits[key]
        label=dict(experiment=key[0],participant=key[1],split=assignments[key])
        label.update({c:float("nan") for c in (*LABEL_COLUMNS,*INTENSITY_COLUMNS)})
        label.update(bias_confirmation=result["bias_confirmation"],bias_confirmation_intensity=result["bias_confirmation_intensity"])
        labels.append(label)
    raw={(r["experiment"],r["participant"]):r["text"] for r in conf_selected}
    for row in bias_examples(pd.DataFrame(labels),jansen_sample,raw):
        split=row.pop("split"); parts[split].append(row)
    # Audit token lengths using the actual pretrained tokenizer before encoding.
    from transformers import AutoTokenizer
    from biasformer.person2 import SPECIAL
    from biasformer.joint_data import render_example
    tok=AutoTokenizer.from_pretrained(ROOT/"output/person5/pretrained",local_files_only=True)
    tok.add_special_tokens({"additional_special_tokens":SPECIAL})
    excluded={s:0 for s in SPLITS}
    for split in SPLITS:
        valid=[]
        for row in parts[split]:
            length=len(tok(render_example(row))["input_ids"])
            if length>1024: excluded[split]+=1
            else: valid.append(row)
        parts[split]=valid
    assigned=validate_examples(parts)
    for split in SPLITS: write_jsonl(out/f"{split}.jsonl",parts[split])
    write_jsonl(out/"participant_histories.jsonl",histories)
    # Include all sampled histories, including participants whose individual trial
    # examples were length-filtered, so feedback evaluation has an explicit fold.
    manifest={**assignments, **{(str(r.experiment),str(r.participant)):r.split for r in jansen_sample.itertuples()}}
    save_json(out/"split_manifest.json",[dict(experiment=k[0],participant=k[1],split=v) for k,v in manifest.items()])
    report=dict(status="REAL DATA: CPU demonstration cohort; frozen pretrained ModernBERT-base",
        seed=seed,max_history=2, max_length=1024,
        split_policy="Person 1 algorithm on full source experiment populations before fixed-seed subsampling",
        counts={s:len(parts[s]) for s in SPLITS}, excluded_overlength=excluded,
        participants={s:len({(r['experiment'],r['participant']) for r in parts[s]}) for s in SPLITS},
        label_counts={s:{b:sum(r['bias'][i] is not None for r in parts[s]) for i,b in enumerate(['anchoring','framing','confirmation','overconfidence'])} for s in SPLITS},
        source_sha256={"psych101":sha256(source),"jansen_participants":sha256(jansen_path)},
        sha256={s:sha256(out/f"{s}.jsonl") for s in SPLITS},
        aux_sha256={name:sha256(out/name) for name in ("participant_histories.jsonl","split_manifest.json")})
    save_json(out/"dataset.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",default=str(ROOT/"output/final/data"))
    prepare(parser.parse_args().out)
