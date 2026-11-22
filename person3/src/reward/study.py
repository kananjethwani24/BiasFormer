"""Leakage-safe features and estimators for the controlled Person 3 study."""
import math
import numpy as np
from src.reward.adapters import get_adapter
from src.reward.tabular import offer_features

TASK_NAMES=['problem_trial']+[f'option_{a}_{s}' for a in ('a','b') for s in ('min','max','mean','expected','variance')]
ACTION_NAMES=['previous_action_index','choice_count_a','choice_count_b']
REWARD_NAMES=['previous_reward','window_mean','window_std','window_reward_count']+[f'option_{a}_{s}' for a in ('a','b') for s in ('reward_count','reward_mean','last_reward','q')]+['previous_prediction_error','absolute_previous_prediction_error']
FEATURE_NAMES=TASK_NAMES+ACTION_NAMES+REWARD_NAMES
TASK_COLS=list(range(len(TASK_NAMES)))
ACTION_COLS=list(range(len(TASK_NAMES)+len(ACTION_NAMES)))
REWARD_COLS=list(range(len(ACTION_COLS),len(FEATURE_NAMES)))


def canonical_options(labels,offers):
    """Rank available actions using visible payoffs; never use the chosen action."""
    def key(label):
        return tuple(float(v) if math.isfinite(v) else float('inf') for v in offers.get(label,[np.nan]*5))+(label,)
    return tuple(sorted(labels,key=key))


def state_features(offers,labels,past,window,mask_previous=False):
    if window<1:raise ValueError('Positive history length required')
    # Entries are completed trials (action, reward or None); do not drop missing trials.
    original=past
    if mask_previous and past:
        past=past[:-1]+[(past[-1][0],None)]
    task=[len(past)]+[v for key in labels for v in offers.get(key,[np.nan]*5)]
    actions=[labels.index(past[-1][0]) if past and past[-1][0] in labels else -1]+[sum(a==key for a,r in original) for key in labels]
    recent=past[-window:]
    rewards=[r for a,r in recent if r is not None]
    mean=sum(rewards)/len(rewards) if rewards else np.nan
    std=(sum((r-mean)**2 for r in rewards)/len(rewards))**.5 if rewards else np.nan
    values=[past[-1][1] if past and past[-1][1] is not None else np.nan,mean,std,len(rewards)]
    q={}
    for key in labels:
        offer=offers.get(key,[np.nan]*5)
        # Unknown-probability midpoint is a stated initialization heuristic, not a claimed expectation.
        q[key]=offer[3] if math.isfinite(offer[3]) else offer[2] if math.isfinite(offer[2]) else 0.
    previous_error=np.nan
    for action,reward in recent:
        previous_error=np.nan
        if reward is not None and action in q:
            previous_error=reward-q[action]
            q[action]+=.2*previous_error
    for key in labels:
        rs=[r for a,r in recent if a==key and r is not None]
        values += [len(rs),sum(rs)/len(rs) if rs else np.nan,rs[-1] if rs else np.nan,q[key]]
    values += [previous_error,abs(previous_error)]
    return np.array(task+actions+values,dtype=np.float32)


def study_rows(history,windows=(1,3,5)):
    adapter=get_adapter(history.experiment)
    offers=offer_features(history.instruction);past=[]
    for trial in history.trials:
        changed=offer_features(trial.state)
        if changed:offers=changed;past=[]
        labels=canonical_options(trial.options,offers)
        if len(labels)!=2:raise ValueError('Two available actions required')
        features={w:state_features(offers,labels,past,w) for w in windows}
        masked=state_features(offers,labels,past,5,True)
        applicable=bool(past and past[-1][1] is not None)
        known=all(math.isfinite(offers.get(k,[np.nan]*5)[3]) for k in labels)
        # Targets are read only after all model inputs are built.
        reward=adapter.extract(trial.outcome)
        yield dict(trial_id=trial.index,x=features,masked=masked,mask_applicable=applicable,
                   known=known,action=labels.index(trial.action),reward=None if reward is None else reward.value,
                   problem_length_so_far=len(past)+1)
        past.append((trial.action,None if reward is None else reward.value))


class ConstantModel:
    def __init__(self,value):self.value=float(value)
    def predict(self,x):return np.full(len(x),self.value)


class ColumnModel:
    def __init__(self,model,columns):self.model=model;self.columns=columns
    def predict(self,x):return self.model.predict(x[:,self.columns])


class TorchRegressor:
    """Training-only imputation/scaling; tiny linear or MLP reward head."""
    def __init__(self,hidden=(),loss='mse',delta=1.,seed=42,epochs=12):
        self.hidden=hidden;self.loss=loss;self.delta=delta;self.seed=seed;self.epochs=epochs

    def transform(self,x):
        return np.concatenate([np.where(np.isnan(x),self.center,x)-self.center,np.isnan(x).astype(float)*self.scale],axis=1).astype(np.float32)/np.concatenate([self.scale,self.scale])

    def network(self):
        import torch
        layers=[];d=len(self.center)*2
        for size in self.hidden:layers.extend([torch.nn.Linear(d,size),torch.nn.ReLU()]);d=size
        layers.append(torch.nn.Linear(d,1))
        return torch.nn.Sequential(*layers)

    def fit(self,x,y,xval,yval):
        import torch,copy
        torch.set_num_threads(4);torch.manual_seed(self.seed)
        self.center=np.nanmean(x,axis=0);self.center=np.nan_to_num(self.center)
        self.scale=np.nanstd(x,axis=0);self.scale=np.where(np.isfinite(self.scale)&(self.scale>1e-6),self.scale,1)
        self.mean=float(np.mean(y));self.std=max(float(np.std(y)),1e-6)
        xx=torch.from_numpy(self.transform(x).astype(np.float32));yy=torch.tensor((y-self.mean)/self.std,dtype=torch.float32)
        xv=torch.from_numpy(self.transform(xval).astype(np.float32))
        model=self.network();opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
        gen=torch.Generator().manual_seed(self.seed);best=float('inf');stale=0;self.training_history=[]
        for epoch in range(self.epochs):
            model.train()
            for ids in torch.randperm(len(xx),generator=gen).split(8192):
                p=model(xx[ids]).squeeze(1)
                loss=(p-yy[ids]).square().mean() if self.loss=='mse' else torch.nn.functional.huber_loss(p,yy[ids],delta=self.delta)
                opt.zero_grad();loss.backward();opt.step()
            model.eval()
            with torch.no_grad():pred=torch.cat([model(b).squeeze(1) for b in xv.split(8192)]).numpy()*self.std+self.mean
            rmse=float(np.mean((pred-yval)**2)**.5);self.training_history.append(dict(epoch=epoch+1,validation_rmse=rmse))
            if rmse<best:
                best=rmse;stale=0;state=copy.deepcopy(model.state_dict());self.best_epoch=epoch+1
            else:
                stale+=1
                if stale>=3:break
        self.state={k:v.cpu().numpy() for k,v in state.items()}
        return self

    def predict(self,x):
        import torch
        model=self.network();model.load_state_dict({k:torch.from_numpy(v) for k,v in self.state.items()});model.eval()
        with torch.no_grad():
            xx=torch.tensor(self.transform(x),dtype=torch.float32)
            return torch.cat([model(b).squeeze(1) for b in xx.split(8192)]).numpy()*self.std+self.mean


def action_design(x,index):
    """Candidate action role relative to the other option, not participant key identity."""
    own=x[:,1:6] if index==0 else x[:,6:11]
    other=x[:,6:11] if index==0 else x[:,1:6]
    has_reward=x.shape[1]==len(FEATURE_NAMES)
    base=np.column_stack([x[:,0],own,other,(x[:,11]==index).astype(float),x[:,12+index],x[:,13-index]])
    if has_reward:
        # global reward statistics, candidate/other action reward statistics, previous PE.
        own_history=x[:,18:22] if index==0 else x[:,22:26]
        other_history=x[:,22:26] if index==0 else x[:,18:22]
        base=np.column_stack([base,x[:,14:18],own_history,other_history,x[:,26:28]])
    return base


class ActionMixture:
    """Learn action-conditional reward and marginalize via a separately fitted choice policy.

    No observed target action is passed at prediction time. The auxiliary policy
    is an explicit tabular baseline, never labeled as Person 2's shared model.
    """
    def __init__(self,feedback=True):self.feedback=feedback
    def subset(self,x):return x if self.feedback else x[:,ACTION_COLS]
    def fit(self,x,y,actions):
        from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
        x=self.subset(x)
        a0,a1=action_design(x,0),action_design(x,1)
        observed=np.where(actions[:,None]==0,a0,a1)
        config=dict(max_iter=100,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=10,learning_rate=.08,early_stopping=False,random_state=42)
        self.reward=HistGradientBoostingRegressor(**config).fit(observed,y)
        self.policy=HistGradientBoostingClassifier(**config).fit(x,actions)
        return self
    def predict_proba(self,x):return self.policy.predict_proba(self.subset(x))
    def action_values(self,x):
        x=self.subset(x)
        return np.column_stack([self.reward.predict(action_design(x,i)) for i in (0,1)])
    def predict(self,x):return (self.predict_proba(x)*self.action_values(x)).sum(axis=1)


class ConditionModel:
    def fit(self,x,y):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.models={}
        condition=np.isfinite(x[:,4])&np.isfinite(x[:,9])
        for known in (False,True):
            mask=condition==known
            if mask.sum()<100:raise ValueError('Insufficient task-condition training rows')
            self.models[known]=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=50,
                l2_regularization=10,learning_rate=.08,early_stopping=False,random_state=42).fit(x[mask],y[mask])
        return self
    def predict(self,x):
        condition=np.isfinite(x[:,4])&np.isfinite(x[:,9]);out=np.empty(len(x))
        for known,model in self.models.items():
            mask=condition==known
            if mask.any():out[mask]=model.predict(x[mask])
        return out


def cluster_bootstrap(y,p,participants,other=None,reps=1000,seed=1719):
    """Resample whole participants; retain trial-weighted metrics within draws."""
    ids,inv=np.unique(participants,return_inverse=True)
    count=np.bincount(inv);se=np.bincount(inv,weights=(p-y)**2);ae=np.bincount(inv,weights=abs(p-y))
    sy=np.bincount(inv,weights=y);sy2=np.bincount(inv,weights=y*y)
    other_se=None if other is None else np.bincount(inv,weights=(other-y)**2)
    rng=np.random.default_rng(seed);samples=[]
    for _ in range(reps):
        draw=rng.integers(0,len(ids),len(ids));n=count[draw].sum();mse=se[draw].sum()/n
        variance=sy2[draw].sum()/n-(sy[draw].sum()/n)**2
        row=[mse**.5,ae[draw].sum()/n,mse,1-mse/variance if variance>0 else np.nan]
        if other_se is not None:row.append(mse**.5-(other_se[draw].sum()/n)**.5)
        samples.append(row)
    names=['rmse','mae','mse','r2']+(['rmse_difference_vs_reference'] if other is not None else [])
    return {'participants':len(ids),'replicates':reps,'seed':seed,'method':'participant-cluster percentile bootstrap; trial-weighted metrics',
            'intervals':{name:np.nanquantile(np.array(samples)[:,i],[.025,.975]).tolist() for i,name in enumerate(names)}}
