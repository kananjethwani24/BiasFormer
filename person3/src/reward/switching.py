"""Past-only participant adaptation and binary stay/switch prediction."""
from collections import deque
import numpy as np


def adaptive_features(x,actions,participants):
    """Build personal conditional switch rates before observing each target action."""
    output=[];last_id=None
    for row,action,participant in zip(x,actions,participants):
        if participant!=last_id:
            # Laplace-smoothed binomial histories: total, regret negative/nonnegative,
            # received reward negative/nonnegative, and previous action 0/1.
            counts=np.zeros(7);switches=np.zeros(7);recent=deque(maxlen=20);last_id=participant
        previous=row[11];eligible=previous in (0,1) and row[0]>0
        regret=row[52];reward=row[14]
        buckets=[0]
        if eligible:
            if np.isfinite(regret):buckets.append(1 if regret<0 else 2)
            if np.isfinite(reward):buckets.append(3 if reward<0 else 4)
            buckets.append(5+int(previous))
        rates=(switches+1)/(counts+2)
        personal=[*rates,*np.log1p(counts),np.mean(recent) if recent else .5,
                  rates[1 if regret<0 else 2] if np.isfinite(regret) else .5]
        sign=1 if previous==0 else -1
        # Chosen-before versus alternative: inference-visible symmetric contrasts.
        relative=[*(sign*(row[1:6]-row[6:11])),sign*(row[19]-row[23]),
                  sign*(row[21]-row[25]),sign*(row[54]-row[57]),
                  sign*(row[55]-row[58]),float(previous==0)]
        output.append([*personal,*relative])
        if eligible:
            switched=int(action!=previous)
            for bucket in buckets:counts[bucket]+=1;switches[bucket]+=switched
            recent.append(switched)
    return np.column_stack([x,np.asarray(output,dtype=np.float32)]).astype(np.float32)


class SwitchPolicy:
    """Convert switch probabilities to canonical choices, with first-choice fallback."""
    def __init__(self,model,fallback):self.model=model;self.fallback=fallback
    def predict_proba(self,x):
        valid=(x[:,0]>0)&np.isin(x[:,11],[0,1])
        result=np.empty((len(x),2))
        if (~valid).any():result[~valid]=self.fallback.predict_proba(x[~valid,:60])
        if valid.any():
            p=self.model.predict_proba(x[valid])[:,1]
            p=np.where(x[valid,11]==0,p,1-p)
            result[valid]=np.column_stack([1-p,p])
        return result


class PrefixColumns:
    def __init__(self,model,width=60):self.model=model;self.width=width
    def predict_proba(self,x):return self.model.predict_proba(x[:,:self.width])
