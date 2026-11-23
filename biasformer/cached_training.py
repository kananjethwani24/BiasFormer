"""Train shared heads efficiently on one pass through a frozen pretrained encoder."""
import json
from pathlib import Path
import random
import numpy as np
import torch
from biasformer.joint_data import JointCollator, SPLITS, validate_examples
from biasformer.joint_model import save_model
from biasformer.joint_training import metric_summary, validation_score, clean_json, save_json
from biasformer.person3_bridge import RewardNormalizer


@torch.no_grad()
def encode_rows(model, tokenizer, rows, batch_size=4, progress=None):
    model.eval()
    collate=JointCollator(tokenizer,model.joint_config.max_length,model.joint_config.cognitive)
    features=[]
    for start in range(0,len(rows),batch_size):
        block=[{k:v for k,v in r.items() if k!='modified_inputs'} for r in rows[start:start+batch_size]]
        batch=collate(block)
        features.append(model(batch['input_ids'],batch['attention_mask'])['pooled'].cpu())
        if progress: progress(min(start+len(block),len(rows)),len(rows))
    return torch.cat(features) if features else torch.empty((0,model.choice_model.backbone.config.hidden_size))


def records_from_features(model, rows, features):
    model.eval()
    records=[]
    with torch.no_grad():
        for start in range(0,len(rows),128):
            output=model.from_pooled(features[start:start+128])
            probs=output['choice_logits'].softmax(-1).tolist()
            rewards=(output['reward']*model.reward_scale+model.reward_mean).tolist()
            bias=output['bias'].cls_probs.tolist(); intensity=output['bias'].int_preds.tolist()
            for i,row in enumerate(rows[start:start+128]):
                import hashlib
                records.append({k:row[k] for k in ('sample_id','experiment','participant','trial_index','kind','choice','reward','bias','intensity')} | dict(
                    input_sha256=hashlib.sha256(json.dumps(row['inputs'],sort_keys=True).encode()).hexdigest(),
                    choice_probabilities=probs[i] if row['kind']=='choice' else None,
                    reward_prediction=rewards[i] if row['kind']=='choice' else None,
                    bias_probabilities=bias[i],intensity_prediction=intensity[i]))
    return records


def train_cached(model,tokenizer,parts,directory,provenance,epochs=100,patience=15,seed=42):
    """Test features may be encoded early, but no test labels select weights."""
    from biasformer.joint_training import sha256
    from biasformer.joint_evaluation import behavioral_report
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    assignments=validate_examples(parts)
    if model.joint_config.feedback_weight:
        raise ValueError('Cached CPU profile evaluates feedback; use the joint trainer for a feedback training objective')
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model.choice_model.backbone.requires_grad_(False)
    model.choice_model.backbone.eval()
    cache_path=directory/'frozen_features.pt'
    identity=dict(dataset=provenance['sha256'],config=vars(model.joint_config),
                  backbone_sha256=provenance['backbone_sha256'])
    features={}
    if cache_path.exists():
        cache=torch.load(cache_path,weights_only=True,map_location='cpu')
        if cache['identity']!=identity: raise ValueError('Frozen feature cache identity differs')
        features=cache['features']
    for split in SPLITS:
        if split in features: continue
        last_print=[0]
        def progress(done,total):
            if done==total or done-last_print[0]>=32:
                print(f'ENCODING {split}: {done}/{total}',flush=True);last_print[0]=done
        features[split]=encode_rows(model,tokenizer,parts[split],progress=progress)
        torch.save(dict(identity=identity,features=features),cache_path)
    reward=torch.tensor([r['reward'] for r in parts['train'] if r['reward'] is not None])
    if len(reward):
        norm=RewardNormalizer.fit(reward);model.reward_mean.fill_(norm.mean);model.reward_scale.fill_(norm.scale)
    tasks=[]
    if any(r['choice'] is not None for r in parts['train']):tasks.append('choice')
    if len(reward) and model.joint_config.reward_weight:tasks.append('reward')
    from biasformer.bias_schema import BIAS_NAMES
    for i,name in enumerate(BIAS_NAMES):
        if any(r['bias'][i] is not None for r in parts['train']): tasks.extend([f'bias:{name}',f'intensity:{name}'])
    model.trained_tasks=sorted(tasks)
    collate=JointCollator(tokenizer,model.joint_config.max_length,model.joint_config.cognitive)
    # Target tensors are taken from the same collator, preserving every mask.
    targets={}
    for split in SPLITS:
        chunks=[collate([{**{k:v for k,v in r.items() if k!='modified_inputs'},'inputs':dict(instruction='',state='',options=[],hist=[],h_used=0)} for r in parts[split][i:i+128]])
                for i in range(0,len(parts[split]),128)]
        targets[split]={k:torch.cat([b[k] for b in chunks]) for k in
            ('choices','choice_mask','rewards','reward_mask','cls_targets','cls_mask','int_targets','int_mask')}
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-4,weight_decay=1e-3)
    groups=[]
    for row in parts['train']:
        group='choice' if row['kind']=='choice' else ('confirmation' if row['bias'][2] is not None else 'overconfidence')
        groups.append(group)
    counts={g:groups.count(g) for g in set(groups)}
    weights=torch.tensor([1/counts[g] for g in groups],dtype=torch.double)
    generator=torch.Generator().manual_seed(seed)
    best=float('inf');bad=0;history=[];best_weights=None;best_epoch=0
    for epoch in range(1,epochs+1):
        model.train();model.choice_model.backbone.eval()
        indices=torch.multinomial(weights,len(groups),replacement=True,generator=generator)
        totals=[]
        for start in range(0,len(indices),32):
            idx=indices[start:start+32];batch={k:v[idx] for k,v in targets['train'].items()}
            optimizer.zero_grad(set_to_none=True)
            loss,_=model.objective(model.from_pooled(features['train'][idx]),batch)
            if not torch.isfinite(loss): raise ValueError('Nonfinite head-training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            totals.append(loss.item())
        val_records=records_from_features(model,parts['val'],features['val'])
        score=validation_score(model,val_records)
        history.append(dict(epoch=epoch,training_loss=float(np.mean(totals)),validation_score=score))
        if score<best-1e-5:
            best=score;bad=0;best_epoch=epoch
            best_weights={k:v.detach().clone() for k,v in model.state_dict().items() if not k.startswith('choice_model.backbone.')}
        else: bad+=1
        if epoch%5==0 or epoch==1: print('HEAD TRAINING',json.dumps(history[-1]),flush=True)
        save_json(directory/'history.json',history)
        if bad>=patience: break
    model.load_state_dict(best_weights,strict=False);model.eval()
    metadata=dict(seed=seed,freeze_encoder=True,training_profile='frozen pretrained ModernBERT-base; balanced task sampling; real data',
        best_epoch=best_epoch,validation_score=best,provenance=provenance,
        split_assignments=[dict(experiment=k[0],participant=k[1],split=s) for k,s in assignments.items()],
        sampling='Equal expected weight to choice, overconfidence and confirmation tasks; repeated draws are not new observations')
    save_model(model,tokenizer,directory/'best',metadata)
    reports={};records_by_split={}
    for split in ('val','test'):
        records=records_from_features(model,parts[split],features[split])
        grouped={}
        for r in records:grouped.setdefault(r['experiment'],[]).append(r)
        report=dict(status=provenance.get('status','Frozen-backbone cohort requiring provenance audit'),split=split,
            overall=metric_summary(records,1000),per_experiment={e:metric_summary(rs,1000) for e,rs in grouped.items()},
            trained_tasks=model.trained_tasks,behavior=behavioral_report(parts[split],records),metadata=metadata)
        save_json(directory/f'{split}_metrics.json',report)
        from biasformer.joint_data import write_jsonl
        write_jsonl(directory/f'{split}_predictions.jsonl',records)
        reports[split]=report;records_by_split[split]=records
    print('TRAINING COMPLETE',best_epoch,best,flush=True)
    return reports,records_by_split
