"""SYNTHETIC SOFTWARE VALIDATION ONLY. This is not a BiasFormer experiment."""
from pathlib import Path
import torch
from src.data import history_from_dict
from src.reward.adapters import get_adapter
from src.reward.value import ValueHead, ValueTrainer, RepresentationData
from src.feedback.pairs import make_pair
from src.feedback.inference import ChoiceBatch, evaluate_pairs


def run():
    from person3 import save
    torch.manual_seed(42)
    torch.set_num_threads(1)
    def data(split, n):
        x = torch.randn(n, 3)
        return RepresentationData(x, 4*x[:, 0]-2*x[:, 1]+10, torch.ones(n, dtype=torch.bool),
            [("synthetic", f"{split}-{i}") for i in range(n)], [1]*n, [0]*n, split, "synthetic-linear-features")
    train, val, test = data("train", 128), data("val", 32), data("test", 32)
    trainer = ValueTrainer(ValueHead(3), lr=0.05, loss="mse")
    out = Path("results/synthetic_validation")
    training = trainer.fit(train, val, out / "value_head.pt", epochs=120, batch_size=32, patience=15)
    history = history_from_dict({"experiment": "peterson2021using/exp1.csv", "participant": "SYNTHETIC",
        "instruction": "Press A or B.", "trials": [dict(trial_index=i, state="You press", options=["A", "B"],
        current_decision="A", outcome=f"You receive {r} points by selecting this option.") for i, r in enumerate([5, 1, 3])]})
    adapter = get_adapter(history.experiment)
    pairs = [make_pair(history, i, adapter) for i in (1, 2)]
    class FakePredictor:
        def predict(self, contexts, pair_ids, action_labels):
            return ChoiceBatch(pair_ids, action_labels, torch.tensor([[.5, .5] if "[MASKED_REWARD]" in c.render() else [.8, .2] for c in contexts]))
    feedback = evaluate_pairs(pairs, FakePredictor(), adapter, "synthetic-fixed-probabilities", synthetic=True)
    result = {"status": "SYNTHETIC SOFTWARE TEST - NOT RESEARCH RESULT", "value_training": training,
              "synthetic_test": trainer.evaluate(test), "feedback": feedback}
    save(out / "summary.json", result)
    return result


if __name__ == "__main__":
    run()
