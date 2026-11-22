"""Pre-decision choice features and a small classification head."""
import re
import numpy as np
from src.reward.study import TorchRegressor

MISSED=re.compile(r'You would have received ([-+]?(?:\d+(?:\.\d*)?|\.\d+)) points had you chosen the other option')


def missed_reward(outcome):
    match=MISSED.search(outcome)
    return float(match.group(1)) if match else np.nan


def counterfactual_prefix(rows):
    """rows: (problem_start, action, received, missed); emit BEFORE consuming target."""
    past=[]
    for start,action,received,missed in rows:
        if start:past=[]
        last=past[-1] if past else None
        regrets=[r-m for a,r,m in past if np.isfinite(r) and np.isfinite(m)]
        values=[last[2] if last else np.nan,
                last[1]-last[2] if last else np.nan,
                np.mean(regrets) if regrets else np.nan]
        for candidate in (0,1):
            observed=[r if a==candidate else m for a,r,m in past]
            observed=[v for v in observed if np.isfinite(v)]
            values += [np.mean(observed) if observed else np.nan,observed[-1] if observed else np.nan,len(observed)]
        yield values
        past.append((action,received,missed))


def enriched_features(x,actions,rewards,participants,counterfactual):
    """No IDs as features. Personal summaries use earlier rows only, including across tasks."""
    extras=[];previous_id=None;past=[];total=0;choice_sum=reward_sum=reward_sq=0.;switches=transitions=0
    for i,(row,action,reward,participant) in enumerate(zip(x,actions,rewards,participants)):
        if participant!=previous_id:
            total=0;choice_sum=reward_sum=reward_sq=0.;switches=transitions=0;past=[];previous_id=participant
        if row[0]==0:past=[]
        elif past and row[0]!=len(past):raise ValueError('Incomplete within-problem cache history')
        base=[*(row[6:11]-row[1:6]),row[19]-row[23],row[21]-row[25],
              float(np.isfinite(row[4])),float(np.isfinite(row[9])),row[12]-row[13]]
        for lag in range(1,5):
            base += list(past[-lag]) if len(past)>=lag else [np.nan,np.nan]
        personal=[np.log1p(total),(choice_sum+1)/(total+2),reward_sum/total if total else 0.,
                  max(0,reward_sq/total-(reward_sum/total)**2)**.5 if total else 0.,
                  (switches+1)/(transitions+2)]
        extras.append(base+personal)
        # All updates happen after this row's inputs have been emitted.
        if past:transitions+=1;switches+=int(action!=past[-1][0])
        past.append((float(action),float(reward)))
        total+=1;choice_sum+=action;reward_sum+=reward;reward_sq+=reward*reward
    return np.column_stack([x,np.asarray(extras,dtype=np.float32),counterfactual]).astype(np.float32)


class ChoiceMLP(TorchRegressor):
    def __init__(self,seed=42):
        super().__init__(hidden=(128,64),seed=seed,epochs=24)

    def fit(self,x,y,xval,yval,eligible):
        import torch,copy
        torch.set_num_threads(4);torch.manual_seed(self.seed)
        self.center=np.nan_to_num(np.nanmean(x,axis=0));self.scale=np.nanstd(x,axis=0)
        self.scale=np.where(np.isfinite(self.scale)&(self.scale>1e-6),self.scale,1)
        xx=torch.tensor(self.transform(x),dtype=torch.float32);yy=torch.tensor(y,dtype=torch.float32)
        xv=torch.tensor(self.transform(xval),dtype=torch.float32)
        model=self.network();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        generator=torch.Generator().manual_seed(self.seed);best=-1;stale=0;self.training_history=[]
        for epoch in range(self.epochs):
            model.train()
            for ids in torch.randperm(len(xx),generator=generator).split(4096):
                prediction=model(xx[ids]).squeeze(1)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(prediction,yy[ids])
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            model.eval()
            with torch.no_grad():probability=torch.cat([model(b).squeeze(1).sigmoid() for b in xv.split(8192)]).numpy()
            accuracy=float(((probability[eligible]>=.5)==yval[eligible]).mean())
            self.training_history.append({'epoch':epoch+1,'validation_accuracy':accuracy})
            if accuracy>best:
                best=accuracy;stale=0;state=copy.deepcopy(model.state_dict());self.best_epoch=epoch+1
            else:
                stale+=1
                if stale>=5:break
        self.state={k:v.cpu().numpy() for k,v in state.items()};return self

    def predict_proba(self,x):
        import torch
        model=self.network();model.load_state_dict({k:torch.from_numpy(v) for k,v in self.state.items()});model.eval()
        with torch.no_grad():
            xx=torch.tensor(self.transform(x),dtype=torch.float32)
            p=torch.cat([model(b).squeeze(1).sigmoid() for b in xx.split(8192)]).numpy()
        return np.column_stack([1-p,p])


class ChoiceEnsemble:
    def __init__(self,models):self.models=models
    def predict_proba(self,x):return np.mean([model.predict_proba(x) for model in self.models],axis=0)


class ChoiceColumns:
    def __init__(self,model,columns):self.model=model;self.columns=columns
    def predict_proba(self,x):return self.model.predict_proba(x[:,self.columns])
