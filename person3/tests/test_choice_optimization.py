import numpy as np
from src.reward.choice import counterfactual_prefix,enriched_features,missed_reward


def test_missed_reward_parser():
    assert missed_reward('You would have received -25.0 points had you chosen the other option.')==-25
    assert np.isnan(missed_reward('You receive 12 points by selecting this option.'))


def test_counterfactual_inputs_exclude_current_and_future_outcomes():
    rows=[(True,0,4.,9.),(False,1,8.,2.),(False,0,5.,3.)]
    before=list(counterfactual_prefix(rows))
    rows[1]=(False,0,999.,-999.);rows[2]=(False,1,0.,0.)
    after=list(counterfactual_prefix(rows))
    np.testing.assert_equal(before[:2],after[:2])
    assert before[1][0]==9 and before[1][1]==-5


def test_counterfactual_new_problem_resets():
    output=list(counterfactual_prefix([(True,0,4.,9.),(True,1,8.,2.)]))
    np.testing.assert_equal(output[0],output[1])


def test_personalization_excludes_target_future_and_other_participants():
    x=np.zeros((4,28),dtype=np.float32);x[:,0]=[0,1,0,0]
    actions=np.array([0,1,1,0]);reward=np.array([1.,2.,3.,4.]);participants=np.array(['a','a','a','b'])
    cf=np.full((4,9),np.nan);before=enriched_features(x,actions,reward,participants,cf)
    changed=actions.copy();changed[1:]=1-changed[1:];r=reward.copy();r[1:]=999
    after=enriched_features(x,changed,r,participants,cf)
    np.testing.assert_equal(before[:2],after[:2])
    np.testing.assert_equal(before[0,46:51],before[3,46:51])
    assert before[2,46]>0  # Carry only earlier personal observations across problems.
