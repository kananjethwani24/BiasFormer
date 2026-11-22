from dataclasses import replace
import numpy as np
from src.data import history_from_dict
from src.reward.tabular import offer_features,feature_rows,FEATURE_NAMES


def fixture():
    return history_from_dict(dict(experiment='peterson2021using/exp1.csv',participant='p',
        instruction='Option A delivers 10 points with 50% chance, or 0 points with 50% chance. Option B delivers 2 points with unknown chance.',
        trials=[dict(trial_index=i,state='You press',options=['A','B'],current_decision='A',
        outcome=f'You receive {r} points by selecting this option.') for i,r in enumerate([10,0,10])]))


def test_offer_expectation_and_unknown():
    offers=offer_features(fixture().instruction)
    assert offers['A'][3:]==[5,25]
    assert np.isnan(offers['B'][3])


def test_current_and_future_poison_cannot_change_features():
    h=fixture();before=list(feature_rows(h))[1][1]
    changed=replace(h,trials=(h.trials[0],replace(h.trials[1],action='B',outcome='You receive 999 points by selecting this option.'),
                              replace(h.trials[2],state='FUTURE',outcome='FUTURE')))
    np.testing.assert_equal(before,list(feature_rows(changed))[1][1])
    assert len(before)==len(FEATURE_NAMES)==23


def test_past_feedback_changes_features():
    h=fixture()
    changed=replace(h,trials=(replace(h.trials[0],outcome='You receive 1 points by selecting this option.'),*h.trials[1:]))
    assert list(feature_rows(h))[1][1][2]==10
    assert list(feature_rows(changed))[1][1][2]==1


def test_new_problem_resets_history():
    h=fixture();changed=replace(h,trials=(h.trials[0],replace(h.trials[1],state=h.instruction)))
    x=list(feature_rows(changed))[1][1]
    assert x[0]==0 and x[1]==-1 and np.isnan(x[2])
    assert x[10]==0 and x[13]==0
