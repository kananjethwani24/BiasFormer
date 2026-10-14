"""Export pre-decision features through a supplied Person 2 encoder factory."""
import argparse
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import numpy as np
import torch
from src.data import iter_histories, load_split_manifest, context_at
from src.reward.adapters import get_adapter
from person3 import save


@dataclass
class RepresentationBatch:
    sample_ids: list[str]
    features: torch.Tensor


def export_features(histories_path, manifest_path, experiment, encoder, destination,
                    batch_size=64, shard_size=2048, max_history=64, synthetic=False):
    """Encoder implements encode(contexts, sample_ids) and has a stable encoder_id.

    It receives neither target actions nor target rewards. The features still
    require independent audit of the encoder/checkpoint itself.
    """
    if batch_size < 1 or shard_size < 1 or not getattr(encoder,"encoder_id",None):
        raise ValueError("Positive batch/shard sizes and encoder_id required")
    out=Path(destination)
    if list(out.glob("*/part-*.npz")):
        raise ValueError("Representation destination already contains shards; use a fresh directory")
    out.mkdir(parents=True,exist_ok=True)
    save(out/"export.json",{"status":"INCOMPLETE feature export"})
    manifest=load_split_manifest(manifest_path); adapter=get_adapter(experiment)
    buffers={s:[] for s in ("train","val","test")}
    counts={s:0 for s in buffers}; shard_counts={s:0 for s in buffers}
    pending=[]; hidden_size=None; seen=set(); skipped=0

    def flush(split):
        rows=buffers[split]
        if not rows:return
        directory=out/split; directory.mkdir(exist_ok=True)
        np.savez_compressed(directory/f"part-{shard_counts[split]:05d}.npz",
            features=np.stack([r[0] for r in rows]), rewards=np.array([r[1] for r in rows],dtype=np.float32),
            valid=np.ones(len(rows),dtype=bool),experiment=np.array([r[2].experiment for r in rows]),
            participant=np.array([r[2].participant for r in rows]),trial_ids=np.array([r[2].prediction_trial for r in rows]),
            last_observed_trial_ids=np.array([r[2].history[-1].index if r[2].history else -1 for r in rows]),
            split=np.array(split),encoder_id=np.array(encoder.encoder_id),feature_timing=np.array("pre_decision"))
        shard_counts[split]+=1; buffers[split]=[]

    def encode_pending():
        nonlocal pending,hidden_size
        if not pending:return
        contexts=[r[0] for r in pending]
        ids=[json.dumps([c.experiment,c.participant,c.prediction_trial]) for c in contexts]
        with torch.no_grad():
            result=encoder.encode(contexts,ids)
        features=result.features
        if (result.sample_ids != ids or not isinstance(features,torch.Tensor) or features.ndim != 2 or
                len(features) != len(ids) or features.shape[1] < 1 or not torch.isfinite(features).all()):
            raise ValueError("Encoder returned invalid/misaligned features")
        if hidden_size is None:hidden_size=features.shape[1]
        if features.shape[1] != hidden_size:raise ValueError("Encoder hidden size changed")
        array=features.detach().float().cpu().numpy()
        for feature,(context,reward,split) in zip(array,pending):
            buffers[split].append((feature.copy(),reward,context)); counts[split]+=1
            if len(buffers[split]) >= shard_size:flush(split)
        pending=[]

    if isinstance(encoder,torch.nn.Module):encoder.eval()
    for history in iter_histories(histories_path,experiment):
        if history.key in seen:raise ValueError("Duplicate participant history")
        seen.add(history.key)
        if history.key not in manifest:raise ValueError("Missing preserved participant assignment")
        for i,trial in enumerate(history.trials):
            obs=adapter.extract(trial.outcome)
            if obs is None:skipped+=1; continue
            pending.append((context_at(history,i,max_history),obs.value,manifest[history.key]))
            if len(pending) >= batch_size:encode_pending()
    encode_pending()
    for split in buffers:flush(split)
    if not sum(counts.values()):raise ValueError("No supported reward rows found")
    result={"status":"SYNTHETIC SOFTWARE TEST - NOT RESEARCH RESULT" if synthetic else "features_exported_external_encoder_audit_required",
            "encoder_id":encoder.encoder_id,"experiment":experiment,"rows":counts,"shards":shard_counts,
            "hidden_size":hidden_size,"max_history":max_history,"skipped_missing_rewards":skipped,
            "feature_timing":"pre_decision","action_values":"scalar reward head; semantic action-index mapping is not inferred"}
    save(out/"export.json",result)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("histories","manifest","experiment","encoder","out"):p.add_argument("--"+name,required=True)
    p.add_argument("--batch-size",type=int,default=64);p.add_argument("--shard-size",type=int,default=2048)
    p.add_argument("--max-history",type=int,default=64);p.add_argument("--synthetic",action="store_true")
    a=p.parse_args(); module,name=a.encoder.split(":",1)
    encoder=getattr(importlib.import_module(module),name)()
    print(export_features(a.histories,a.manifest,a.experiment,encoder,a.out,a.batch_size,a.shard_size,a.max_history,a.synthetic))
