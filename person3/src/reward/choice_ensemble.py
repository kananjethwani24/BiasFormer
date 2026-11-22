"""Weighted inference ensemble with no target-dependent inputs."""
import numpy as np


class WeightedChoiceEnsemble:
    def __init__(self,models,weights):
        weights=np.asarray(weights,dtype=float)
        if len(models)!=len(weights) or not len(models) or (weights<0).any() or not np.isfinite(weights).all() or weights.sum()<=0:
            raise ValueError('Finite nonnegative weights with positive total required')
        self.models=models;self.weights=weights/weights.sum()

    def predict_proba(self,x):
        return sum(w*m.predict_proba(x) for w,m in zip(self.weights,self.models))
