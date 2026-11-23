"""Train shared heads efficiently on one pass through a frozen pretrained encoder."""
import json
from pathlib import Path
import random
import numpy as np
import torch
from biasformer.joint_data import JointCollator, SPLITS, validate_examples
from biasformer.joint_model import save_model
from biasformer.joint_training import (metric_summary, validation_score, clean_json, save_json,
    fit_reward_normalizer, prediction_record, step_preserving_masked_bias, row_tasks,
    training_contract, canonical_fingerprints, record_supervision, supervision_summary)


def enabled_sampling_weights(model, rows):
    """Balance only groups with at least one enabled valid target; exclude others."""
    groups=[]
    for row in rows:
        tasks=row_tasks(model,row)
        if row['kind']=='choice': group='choice' if tasks else None
        else:
            active=[i for i,name in enumerate(('anchoring','framing','confirmation','overconfidence'))
                    if f'bias:{name}' in tasks or f'intensity:{name}' in tasks]
            group=f'assessment:{active[0]}' if active else None
        groups.append(group)
    counts={g:groups.count(g) for g in set(groups) if g is not None}
    if not counts: raise ValueError('No targets for enabled cached objectives')
    return torch.tensor([1/counts[g] if g is not None else 0 for g in groups],dtype=torch.double), groups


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


def records_from_features(model, rows, features, provenance=None):
    if features.ndim != 2 or features.shape != (len(rows), model.choice_model.backbone.config.hidden_size):
        raise ValueError('Cached features must align with source rows and hidden size')
    model.eval()
    records=[]
    with torch.no_grad():
        for start in range(0,len(rows),128):
            output=model.from_pooled(features[start:start+128])
            probs=output['choice_logits'].softmax(-1).tolist()
            rewards=(output['reward']*model.reward_scale+model.reward_mean).tolist()
            bias=output['bias'].cls_probs.tolist(); intensity=output['bias'].int_preds.tolist()
            for i,row in enumerate(rows[start:start+128]):
                records.append(prediction_record(model,row,probs[i],rewards[i],bias[i],intensity[i],provenance))
    return records


def train_cached(model,tokenizer,parts,directory,provenance,epochs=100,patience=15,seed=42):
    """Test features may be encoded early, but no test labels select weights."""
    from biasformer.joint_training import sha256
    from biasformer.joint_model import variant_identity
    from biasformer.joint_evaluation import behavioral_report
    directory=Path(directory)
    if (directory/'best/joint.pt').exists() or (directory/'history.json').exists():
        raise ValueError('Cached training requires new outputs; existing checkpoints/results cannot be overwritten')
    directory.mkdir(parents=True,exist_ok=True)
    assignments=validate_examples(parts)
    if model.joint_config.feedback_weight:
        raise ValueError('Cached CPU profile evaluates feedback; use the joint trainer for a feedback training objective')
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model.choice_model.backbone.requires_grad_(False)
    model.choice_model.backbone.eval()
    cache_path=directory/'frozen_features.pt'
    identity=dict(dataset=provenance['sha256'],config=vars(model.joint_config),
                  backbone_sha256=provenance['backbone_sha256'],
                  canonical_data_sha256=canonical_fingerprints(parts),
                  variant_identity=variant_identity(model,tokenizer))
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
    reward_normalization=fit_reward_normalizer(model,parts)
    collate=JointCollator(tokenizer,model.joint_config.max_length,model.joint_config.cognitive)
    # Target tensors are taken from the same collator, preserving every mask.
    targets={}
    for split in SPLITS:
        chunks=[collate([{**{k:v for k,v in r.items() if k!='modified_inputs'},'inputs':dict(instruction='',state='',options=r['inputs']['options'],hist=[],h_used=0)} for r in parts[split][i:i+128]])
                for i in range(0,len(parts[split]),128)]
        targets[split]={k:torch.cat([b[k] for b in chunks]) for k in
            ('choices','choice_mask','rewards','reward_mask','cls_targets','cls_mask','int_targets','int_mask')}
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-4,weight_decay=1e-3)
    weights,groups=enabled_sampling_weights(model,parts['train'])
    draws=int((weights>0).sum())
    generator=torch.Generator().manual_seed(seed)
    best=float('inf');bad=0;history=[];best_weights=None;best_epoch=0
    progress={}
    for epoch in range(1,epochs+1):
        model.train();model.choice_model.backbone.eval()
        indices=torch.multinomial(weights,draws,replacement=True,generator=generator)
        totals=[]
        for start in range(0,len(indices),32):
            idx=indices[start:start+32];batch={k:v[idx] for k,v in targets['train'].items()}
            optimizer.zero_grad(set_to_none=True)
            loss,_=model.objective(model.from_pooled(features['train'][idx]),batch)
            if not torch.isfinite(loss): raise ValueError('Nonfinite head-training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            step_preserving_masked_bias(model,optimizer,batch)
            record_supervision(model,[parts['train'][i] for i in idx.tolist()],progress)
            totals.append(loss.item())
        val_records=records_from_features(model,parts['val'],features['val'])
        score=validation_score(model,val_records)
        history.append(dict(epoch=epoch,training_loss=float(np.mean(totals)),validation_score=score))
        if score<best-1e-5:
            best=score;bad=0;best_epoch=epoch
            best_weights={k:v.detach().clone() for k,v in model.state_dict().items() if not k.startswith('choice_model.backbone.')}
            best_tasks=list(model.trained_tasks)
            best_supervision=supervision_summary(progress)
        else: bad+=1
        if epoch%5==0 or epoch==1: print('HEAD TRAINING',json.dumps(history[-1]),flush=True)
        save_json(directory/'history.json',history)
        if bad>=patience: break
    model.load_state_dict(best_weights,strict=False);model.trained_tasks=best_tasks;model.eval()
    metadata=dict(seed=seed,freeze_encoder=True,training_profile='frozen shared encoder; head-only training; data/fixture status is recorded in provenance',
        best_epoch=best_epoch,validation_score=best,provenance=provenance,
        reward_normalization=reward_normalization,
        training_contract=training_contract(model,parts,seed,'cached'), actual_supervision=best_supervision,
        optimizer=dict(name='AdamW',learning_rate=5e-4,weight_decay=1e-3,schedule='none',gradient_accumulation=1),
        selection_contract=dict(criterion='weighted validation choice NLL, normalized reward Huber, bias BCE, intensity MAE/4',
                                improvement_threshold=1e-5,patience=patience,min_direction=True),
        split_assignments=[dict(experiment=k[0],participant=k[1],split=s) for k,s in assignments.items()],
        sampling=dict(policy='Equal expected weight per group with enabled valid supervision; inactive rows excluded; repeated draws are not new observations',
                      eligible_rows=draws,group_counts={g:groups.count(g) for g in set(groups) if g is not None}))
    save_model(model,tokenizer,directory/'best',metadata)
    reports={};records_by_split={}
    for split in ('val','test'):
        records=records_from_features(model,parts[split],features[split],provenance=dict(
            checkpoint_sha256=sha256(directory/'best/joint.pt'),
            source_data_sha256=provenance['sha256'],split=split))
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
