"""Pre-decision Peterson features. No current action/outcome or participant ID inputs."""
import re
import numpy as np
from src.reward.adapters import get_adapter

NUM=r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
OPTIONS=re.compile(r"\bOption ([A-Z])\s+(.*?)(?=\bOption [A-Z]\b|$)")
PAYOFF=re.compile(r"("+NUM+r") points\b")
PROB=re.compile(r"("+NUM+r") points with ("+NUM+r")% chance")
FEATURE_NAMES=["problem_trial","previous_action_index","previous_reward","recent_reward_mean","recent_reward_std"]
for i in range(2):
    FEATURE_NAMES += [f"option_{i}_{name}" for name in ("minimum","maximum","payoff_mean","expected_value","outcome_variance","reward_count","reward_mean","last_reward","choice_count")]


def offer_features(text):
    result={}
    for key,description in OPTIONS.findall(text):
        amounts=[float(x) for x in PAYOFF.findall(description)]
        if not amounts:continue
        known=[(float(x),float(p)/100) for x,p in PROB.findall(description)]
        expected=variance=np.nan
        if len(known)==len(amounts) and all(0<=p<=1 for _,p in known) and abs(sum(p for _,p in known)-1)<1e-6:
            expected=sum(x*p for x,p in known)
            variance=sum(p*(x-expected)**2 for x,p in known)
        result[key]=[min(amounts),max(amounts),float(np.mean(amounts)),expected,variance]
    return result


def feature_rows(history):
    if history.experiment != "peterson2021using/exp1.csv":raise ValueError("Peterson adapter only")
    adapter=get_adapter(history.experiment)
    offers=offer_features(history.instruction)
    rewards={};choices={};recent=[];previous_action=None;previous_reward=np.nan;step=0
    for trial in history.trials:
        changed=offer_features(trial.state)
        if changed:
            offers=changed
            rewards={};choices={};recent=[];previous_action=None;previous_reward=np.nan;step=0
        labels=trial.options
        if len(labels)!=2:raise ValueError("Two active options required")
        x=[step,labels.index(previous_action) if previous_action in labels else -1,previous_reward,
           float(np.mean(recent[-5:])) if recent else np.nan,float(np.std(recent[-5:])) if recent else np.nan]
        for key in labels:
            past=rewards.get(key,[])
            x+=offers.get(key,[np.nan]*5)+[len(past),float(np.mean(past)) if past else np.nan,
                                         past[-1] if past else np.nan,choices.get(key,0)]
        # x is fully constructed before reading this trial's target action/outcome.
        obs=adapter.extract(trial.outcome)
        yield trial.index,np.asarray(x,dtype=np.float32),None if obs is None else obs.value
        previous_action=trial.action
        choices[trial.action]=choices.get(trial.action,0)+1
        previous_reward=np.nan if obs is None else obs.value
        if obs is not None:
            rewards.setdefault(trial.action,[]).append(obs.value);recent.append(obs.value)
        step+=1
