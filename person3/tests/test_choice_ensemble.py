import numpy as np
import pytest
from src.reward.choice_ensemble import WeightedChoiceEnsemble


class FixedPolicy:
    def __init__(self,p):self.p=p
    def predict_proba(self,x):return np.tile([1-self.p,self.p],(len(x),1))


def test_weighted_ensemble_normalizes_and_reloads(tmp_path):
    import joblib
    model=WeightedChoiceEnsemble([FixedPolicy(.2),FixedPolicy(.8)],[1,3]);x=np.zeros((3,2))
    np.testing.assert_allclose(model.predict_proba(x),np.tile([.35,.65],(3,1)))
    joblib.dump(model,tmp_path/'model.joblib')
    np.testing.assert_array_equal(model.predict_proba(x),joblib.load(tmp_path/'model.joblib').predict_proba(x))


def test_invalid_ensemble_weights():
    for weights in ([0,0],[-1,2],[np.nan,1],[1]):
        with pytest.raises(ValueError):WeightedChoiceEnsemble([FixedPolicy(.2),FixedPolicy(.8)],weights)


def test_xgboost_early_stopping_model_roundtrip(tmp_path):
    import joblib
    xgb=pytest.importorskip('xgboost')
    rng=np.random.default_rng(1);x=rng.normal(size=(200,4));y=(x[:,0]+x[:,1]>0).astype(int)
    model=xgb.XGBClassifier(n_estimators=20,max_depth=2,tree_method='hist',n_jobs=2,early_stopping_rounds=3)
    model.fit(x[:150],y[:150],eval_set=[(x[150:],y[150:])],verbose=False)
    p=model.predict_proba(x[150:]);assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1),1)
    joblib.dump(model,tmp_path/'xgb.joblib')
    np.testing.assert_array_equal(p,joblib.load(tmp_path/'xgb.joblib').predict_proba(x[150:]))
