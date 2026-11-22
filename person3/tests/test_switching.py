import numpy as np
from src.reward.switching import adaptive_features,SwitchPolicy


class Fixed:
    def __init__(self,p):self.p=p
    def predict_proba(self,x):return np.tile([1-self.p,self.p],(len(x),1))


def fixture():
    x=np.zeros((4,60),dtype=np.float32);x[:,0]=[0,1,2,0];x[:,11]=[-1,0,1,-1]
    x[:,52]=[np.nan,-2,4,np.nan];x[:,14]=[np.nan,1,2,np.nan]
    return x,np.array([0,1,1,0]),np.array(['a','a','a','b'])


def test_adaptation_uses_only_past_targets():
    x,y,ids=fixture();before=adaptive_features(x,y,ids)
    changed=y.copy();changed[1:]=1-changed[1:]
    after=adaptive_features(x,changed,ids)
    np.testing.assert_equal(before[:2],after[:2])
    assert before.shape==(4,86)
    assert before[2,60]==2/3  # Exactly one earlier switch, with Laplace smoothing.
    np.testing.assert_equal(before[0,60:76],before[3,60:76])


def test_switch_to_choice_mapping_and_first_choice_fallback():
    x,_,_=fixture();model=SwitchPolicy(Fixed(.2),Fixed(.7));p=model.predict_proba(x)
    np.testing.assert_allclose(p[:,1],[.7,.2,.8,.7])
    np.testing.assert_allclose(p.sum(axis=1),1)


def test_switch_policy_roundtrip(tmp_path):
    import joblib
    x,_,_=fixture();model=SwitchPolicy(Fixed(.2),Fixed(.7))
    joblib.dump(model,tmp_path/'model.joblib')
    np.testing.assert_array_equal(model.predict_proba(x),joblib.load(tmp_path/'model.joblib').predict_proba(x))
