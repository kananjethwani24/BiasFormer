"""Verify the installed trained demo bundle without downloading or retraining."""
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from biasformer.demo_server import DemoModel
    torch.set_num_threads(2)
    app=DemoModel(ROOT/'output/final/demo')
    required={'choice','reward','bias:confirmation','bias:overconfidence','intensity:confirmation','intensity:overconfidence'}
    if not required.issubset(app.model.trained_tasks):raise ValueError('A required supported output is not trained')
    for kind in ('choice','assessment'):
        example=next(e for e in app.examples if e['kind']==kind)
        result=app.predict(example['id'])
        if kind=='choice' and abs(sum(r['probability'] for r in result['choice'])-1)>1e-5:
            raise AssertionError('Invalid choice probabilities')
    print('Trained BiasFormer bundle verified. Ready to launch.',flush=True)


if __name__=='__main__':main()
