"""Q-learning with no bootstrapping = action-specific Rescorla-Wagner.

This immediate-reward baseline requires a fixed, meaningful action space;
do not apply it to changing lottery identities without a task adapter/reset.
"""
import math
import numpy as np


def q_learning(actions, rewards, num_actions, alpha=0.2, beta=1.0, initial=0.0):
    if not 0 <= alpha <= 1 or beta < 0 or num_actions < 2 or not all(map(math.isfinite, [alpha, beta, initial])):
        raise ValueError("Invalid Q-learning parameters")
    if len(actions) != len(rewards):
        raise ValueError("Actions and rewards must align")
    q = np.full(num_actions, initial, dtype=float)
    values, probabilities, errors = [], [], []
    for action, reward in zip(actions, rewards):
        if not isinstance(action, (int, np.integer)) or not 0 <= action < num_actions:
            raise ValueError("Invalid action")
        logits = beta * (q - q.max())
        p = np.exp(logits); p /= p.sum()
        probabilities.append(p.copy()); values.append(q[action])
        if reward is None:
            errors.append(float("nan"))
            continue
        if not math.isfinite(reward):
            raise ValueError("Use None for missing reward")
        error = reward - q[action]
        errors.append(error)
        q[action] += alpha * error
    return {"values": np.asarray(values), "choice_probs": np.asarray(probabilities),
            "prediction_errors": np.asarray(errors), "final_values": q}


rescorla_wagner = q_learning


def fit_q_learning(training_sessions, num_actions, alphas=(0.1, 0.3, 0.5), betas=(0.01, 0.1, 1.0), initial=0.0):
    """Fit training-session NLL; pass independent sessions to reset values."""
    if not training_sessions or not alphas or not betas:
        raise ValueError("Nonempty training sessions and grid required")
    best = None
    for alpha in alphas:
        for beta in betas:
            total, count = 0.0, 0
            for actions, rewards in training_sessions:
                result = q_learning(actions, rewards, num_actions, alpha, beta, initial)
                if len(actions):
                    total -= np.log(np.maximum(result["choice_probs"][np.arange(len(actions)), actions], 1e-300)).sum()
                    count += len(actions)
            if not count:
                raise ValueError("No training decisions")
            candidate = {"alpha": alpha, "beta": beta, "initial": initial, "train_nll": float(total/count), "n": count}
            if best is None or candidate["train_nll"] < best["train_nll"]:
                best = candidate
    return best
