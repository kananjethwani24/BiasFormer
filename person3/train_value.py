"""Train on Person 2's cached pre-decision representations. See INTEGRATION.md."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from src.reward.value import RepresentationData, ValueHead, ValueTrainer
from person3 import save


def load_npz(path):
    path=Path(path)
    if path.is_dir():
        files=sorted(path.glob("part-*.npz"))
        if not files:raise ValueError("No representation shards found")
        parts=[load_npz(file) for file in files]
        first=parts[0]
        if any((p.split,p.encoder_id,p.features.shape[1],p.actions is None) !=
               (first.split,first.encoder_id,first.features.shape[1],first.actions is None) for p in parts):
            raise ValueError("Representation shards have inconsistent metadata")
        data=RepresentationData(torch.cat([p.features for p in parts]),torch.cat([p.rewards for p in parts]),
            torch.cat([p.valid for p in parts]),sum((p.participant_keys for p in parts),[]),
            sum((p.trial_ids for p in parts),[]),sum((p.last_observed_trial_ids for p in parts),[]),
            first.split,first.encoder_id,None if first.actions is None else torch.cat([p.actions for p in parts]))
        data.validate()
        return data
    with np.load(path, allow_pickle=False) as z:
        if "actions" in z and not np.issubdtype(z["actions"].dtype, np.integer):
            raise ValueError("actions must contain integer indices")
        actions = torch.as_tensor(z["actions"], dtype=torch.long) if "actions" in z else None
        if str(z["feature_timing"].item()) != "pre_decision":
            raise ValueError("Only pre_decision features accepted; target reward/action must not be encoded")
        if z["valid"].dtype != np.bool_:
            raise ValueError("valid must be a boolean vector")
        data = RepresentationData(torch.as_tensor(z["features"], dtype=torch.float32),
            torch.as_tensor(z["rewards"], dtype=torch.float32), torch.as_tensor(z["valid"]),
            list(zip(z["experiment"].astype(str).tolist(), z["participant"].astype(str).tolist())),
            z["trial_ids"].tolist(), z["last_observed_trial_ids"].tolist(),
            str(z["split"].item()), str(z["encoder_id"].item()), actions)
    data.validate()
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",required=True); parser.add_argument("--val",required=True)
    parser.add_argument("--test"); parser.add_argument("--out",required=True)
    parser.add_argument("--num-actions",type=int,default=1)
    parser.add_argument("--epochs",type=int,default=100); parser.add_argument("--batch-size",type=int,default=128)
    parser.add_argument("--patience",type=int,default=10); parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--loss",choices=["mse","huber"])
    parser.add_argument("--seed",type=int)
    parser.add_argument("--config",default="configs/person3.json")
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text())
    args.seed=config["seed"] if args.seed is None else args.seed
    args.loss=args.loss or config["reward_loss"]
    torch.manual_seed(args.seed)
    train,val=load_npz(args.train),load_npz(args.val)
    head=ValueHead(train.features.shape[1],args.num_actions)
    trainer=ValueTrainer(head,lr=args.lr,loss=args.loss,delta=config["huber_delta"],seed=args.seed)
    out=Path(args.out)
    result=trainer.fit(train,val,out/"value_head.pt",epochs=args.epochs,batch_size=args.batch_size,patience=args.patience)
    result.update(encoder_id=train.encoder_id,feature_contract="pre_decision; externally audited",
                  reward_target="immediate reward; not discounted return",train=trainer.evaluate(train))
    if args.test:
        test=load_npz(args.test)
        if test.split != "test": raise ValueError("--test must contain a test split")
        result["test"]=trainer.evaluate(test)
    datasets=[train,val]+([test] if args.test else [])
    with (out/"prediction_errors.jsonl").open("w",encoding="utf-8") as f:
        for data in datasets:
            for row in trainer.prediction_records(data):
                f.write(json.dumps(row,allow_nan=False)+"\n")
    save(out/"summary.json",result)
    print(f"Saved {out/'summary.json'}")


if __name__ == "__main__": main()
