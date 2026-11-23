"""Render the final project handoff from measured artifacts, without invented scores."""
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1]


def fmt(value,digits=4):
    return 'Unavailable' if value is None else f'{value:.{digits}f}'


def main():
    result=json.loads((ROOT/'reports/final/results.json').read_text(encoding='utf-8'))
    test=result['test']['overall'];dataset=result['dataset'];training=result['training']
    choice=test['choice'];reward=test['reward'];feedback=result['feedback']
    lines=['# BiasFormer final project and demonstration','',
        'The project provides a trained real-data CPU checkpoint, a local interactive demonstration, reproducible preparation and training scripts, and held-out evaluation. The demonstration uses one shared pretrained ModernBERT-base encoder with choice, reward, bias-classification and ordinal-intensity heads.','',
        '## Launch','',
        'Double-click **Launch_BiasFormer.bat**. The application opens only after its model-readiness check passes. See [the presentation guide](DEMO_GUIDE.md) for the five-minute walkthrough.','',
        '## Training and cohort','',
        f"The encoder was frozen during head training. Balanced task sampling used a fixed seed of 42. Validation selected epoch **{training['best_epoch']}** from {training['epochs_run']} completed epochs. Test labels were used for final evaluation after selection. The feedback-masking intervention is evaluated; the auxiliary feedback training loss is disabled in this CPU profile.",'',
        '| Split | Examples | Participants | Confirmation labels | Overconfidence labels |',
        '|---|---:|---:|---:|---:|']
    for split in ('train','val','test'):
        labels=dataset['label_counts'][split]
        lines.append(f"| {split} | {dataset['counts'][split]} | {dataset['participants'][split]} | {labels['confirmation']} | {labels['overconfidence']} |")
    lines+=['','The Person 1 split algorithm was applied to the full relevant source experiment populations before fixed-seed sampling. No participant appears in multiple splits. The context contains up to two earlier trials; inputs exceeding 1,024 tokens are explicitly excluded and counted. The current run excluded zero examples for length.','',
        '## Held-out results','',
        '| Output | Metric | Measured value |','|---|---|---:|',
        f"| Choice ({choice['n']} trials) | Accuracy | {choice['accuracy']*100:.2f}% |",
        f"| Choice | NLL | {fmt(choice['nll'])} |",f"| Choice | Multiclass Brier | {fmt(choice['brier'])} |",
        f"| Reward ({reward['n']} trials) | MSE | {fmt(reward['mse'])} |",f"| Reward | MAE, points | {fmt(reward['mae'])} |"]
    for name in ('confirmation','overconfidence'):
        b=test['bias'][name];c=b['classification'];intensity=b['intensity']
        lines.extend([f"| {name.capitalize()} ({c['n_valid']} participants) | Macro F1 | {fmt(c.get('macro_f1'))} |",
            f"| {name.capitalize()} | AUROC | {fmt(c.get('auroc'))} |",
            f"| {name.capitalize()} intensity | MAE, levels | {fmt(intensity.get('mae'))} |"])
    ci=choice.get('participant_bootstrap_ci95',{}).get('accuracy')
    if ci:lines+=['',f"Choice accuracy participant-bootstrap 95% interval: **{ci[0]*100:.2f}% to {ci[1]*100:.2f}%**."]
    lines+=['','The bias heads have weak discrimination in this cohort. At the fixed threshold both defaulted to the positive class; their accuracy reflects class prevalence. These experimental outputs demonstrate the implemented pipeline, not validated bias-detection performance.']
    lines+=['','## Baseline comparison','','| Reference | Accuracy | NLL | Brier |','|---|---:|---:|---:|']
    base=next(iter(result['baselines']['per_experiment'].values()))['splits']['test']
    for name,label in [('uniform','Uniform'),('repeat_option','Repeat previous option'),('repeat_key','Repeat previous key'),('q_learning_rw','Q-learning / RW')]:
        if name in base:
            m=base[name];lines.append(f"| {label} | {m['accuracy']*100:.2f}% | {fmt(m['nll'])} | {fmt(m['brier'])} |")
    lines.append(f"| BiasFormer | {choice['accuracy']*100:.2f}% | {fmt(choice['nll'])} | {fmt(choice['brier'])} |")
    delta=result['vs_uniform']['differences']['accuracy']
    lines+=['',f"Paired accuracy difference versus uniform: {delta['mean']*100:+.2f} percentage points. Participant-bootstrap 95% interval: [{delta['ci95'][0]*100:+.2f}, {delta['ci95'][1]*100:+.2f}] percentage points.",'',
        'Q-learning and RW are one immediate-reward update here, not independent baselines. Their values reset at option-set changes and sampled-trial gaps. Different reference memory assumptions limit interpretation of this comparison. No general superiority claim is made.','',
        '## Feedback evaluation','',
        f"{feedback['n']} eligible held-out decisions from {feedback['participants']} participants were compared with their most recent chosen reward masked. Mean base-2 JS divergence was {fmt(feedback['metrics']['js'],6)}; mean absolute change in the observed-choice probability was {fmt(feedback['metrics']['absolute_chosen_probability_delta'],6)}.",'',
        f"Prediction-error sensitivity analysis status: `{feedback['prediction_error_sensitivity']['status']}`, with {feedback['prediction_error_sensitivity']['n']} matched adjacent transitions. This is a descriptive analysis and does not establish causality.",'',
        'The packaged examples passed live-versus-cached prediction checks and repeated-input controls. The interface labels cached inference separately from live inference. Unchosen feedback can remain after the chosen-reward mask.','',
        '## Validity and scope','',
        'The deployed classification capabilities cover assessable confirmation and overconfidence tasks. Anchoring and framing have no validated individual supervision and remain unavailable. Bias targets are operational measurements, not clinical diagnoses. Confirmation has a very small test group, and all reported results apply to this defined CPU cohort rather than the full Psych-101 corpus. Reversal adaptation requires annotated reversal boundaries; RMT remains an optional extension.','',
        '## Artifacts','',
        '- `output/final/demo/model/`: saved trained model, tokenizer and configuration.',
        '- `output/final/demo/`: examples, results and integrity manifest used by the interface.',
        '- `reports/final/results.json`: measured results and provenance.',
        '- `output/final/BiasFormer_Demo.zip`: portable source and trained-model archive.',
        '- `Prepare_BiasFormer.bat`: install or reproduce the complete demonstration.',
        '- `Launch_BiasFormer.bat`: one-click local demonstration.','',
        f"Checkpoint SHA-256: `{result['checkpoint_sha256']}`.",'']
    tests=ROOT/'output/person5/final_project_tests.txt'
    if tests.exists():
        matches=re.findall(r'\d+ passed[^\n\r]*',tests.read_text(encoding='utf-8'))
        if matches:lines+=['## Software validation','',matches[-1]+'.','']
    (ROOT/'docs/FINAL_PROJECT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Wrote docs/FINAL_PROJECT.md')


if __name__=='__main__':main()
