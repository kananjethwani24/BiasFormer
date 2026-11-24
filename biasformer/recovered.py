"""CPU-only recovered-choice import and historical evaluation; no training mode."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from biasformer.historical_data import (canonical_row, fingerprint, load_rows,
    prediction_records, saved_probabilities, select_diagnostics, masked_feedback)
from biasformer.joint_model import (BiasFormer, JointConfig, import_person2,
    load_model, save_model, variant_identity)
from biasformer.joint_training import predict_rows, metric_summary, sha256, save_json
from biasformer.joint_data import write_jsonl
from biasformer.person2 import NextChoiceModel, ROLE, SPECIAL, render

ROOT = Path(__file__).resolve().parents[1]


def memory_observation():
    """Observed process working set/peak, not allocated VRAM or training capacity."""
    import os
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
                *[(name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize',
                'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]]
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        info = ctypes.windll.psapi.GetProcessMemoryInfo
        info.argtypes = [wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        info.restype = wintypes.BOOL
        if not info(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
            raise OSError('Cannot inspect process working set')
        return dict(working_set_bytes=counters.WorkingSetSize,peak_working_set_bytes=counters.PeakWorkingSetSize)
    import resource
    return dict(peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def resolve(relative, root=ROOT):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Artifact paths must be repository-relative without parent traversal')
    p = (root / p).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError('Artifact path escapes repository')
    return p


def verify_manifest(path, root=ROOT):
    m = json.loads(Path(path).read_text(encoding='utf-8'))
    if m['population'] != 'recovered_person2_history5_exposed_historical' or m['training_authorized'] is not False:
        raise ValueError('Wrong recovered historical provenance')
    if m['backbone_resolution']['logical_model_name'] != 'answerdotai/ModernBERT-base':
        raise ValueError('Unaudited logical backbone')
    for name, digest in {**m['files_sha256'], m['base_config']: m['base_config_sha256']}.items():
        if sha256(resolve(name, root)) != digest:
            raise ValueError(f'Artifact hash differs: {name}')
    for variant, entry in m['checkpoints'].items():
        if variant not in ('A', 'B') or entry['file'] != 'best.pt':
            raise ValueError('Only primary A/B best.pt imports are approved')
        p = resolve(m['artifact_root'], root) / entry['directory'] / entry['file']
        if sha256(p) != entry['sha256']:
            raise ValueError('Primary checkpoint differs')
    return m


def import_checkpoint(source, expected_sha256, variant, base_config, base_config_sha256, out,
                      provenance, logical_model_name='answerdotai/ModernBERT-base'):
    """Use the strict original importer; no model-name alias or tokenizer guard bypass."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from transformers.modeling_utils import no_init_weights
    source, out = Path(source), Path(out)
    if out.exists():
        raise ValueError('Imported checkpoint output must not exist')
    if sha256(source) != expected_sha256 or sha256(base_config) != base_config_sha256:
        raise ValueError('Checkpoint or offline backbone config hash differs')
    ck = torch.load(source, map_location='cpu', weights_only=True, mmap=True)
    if set(ck) != {'state_dict', 'cog', 'cfg'}:
        raise ValueError('Unexpected Person 2 checkpoint schema')
    c = ck['cfg']
    if variant not in ('A', 'B') or ck['cog'] != (variant == 'B'):
        raise ValueError('Original checkpoint variant differs')
    if c['model_name'] != logical_model_name or c['max_hist'] != 5 or c['max_len'] != 1024:
        raise ValueError('Original logical backbone/context contract differs')
    tok = AutoTokenizer.from_pretrained(source.parent, local_files_only=True)
    tok.padding_side = 'right'
    registered = set(tok.additional_special_tokens)
    if ((variant == 'B' and registered != set(SPECIAL))
            or (variant == 'A' and registered.intersection(SPECIAL))):
        raise ValueError('Original tokenizer roles differ from requested variant')
    bc = AutoConfig.from_pretrained(Path(base_config).parent, local_files_only=True)
    if bc.model_type != 'modernbert' or (bc.vocab_size + (6 if variant == 'B' else 0)) != len(tok):
        raise ValueError('Pinned offline architecture and saved tokenizer disagree')
    # The same 64-row padding rule as build_model; all learned rows come from the checkpoint.
    bc.vocab_size = ((len(tok)+63)//64)*64 if variant == 'B' else len(tok)
    config = JointConfig(model_name=c['model_name'], cognitive=ck['cog'], max_history=c['max_hist'],
        max_length=c['max_len'], dropout=c['head_dropout'], reward_weight=0., bias_weight=0.,
        intensity_weight=0., feedback_weight=0.)
    with no_init_weights():
        backbone = AutoModel.from_config(bc, attn_implementation='sdpa')
        choice = NextChoiceModel(backbone, cur_id=tok.convert_tokens_to_ids(ROLE['CUR']) if ck['cog'] else None,
            dropout=c['head_dropout'], sep_id=tok.sep_token_id)
    expected = choice.state_dict()
    if (expected.keys() != ck['state_dict'].keys()
            or any(expected[k].shape != v.shape for k,v in ck['state_dict'].items())
            or not all(torch.isfinite(v).all().item() for v in ck['state_dict'].values())):
        raise ValueError('Original tensor shape, keys or finiteness differs')
    # Initialize only explicitly UNTRAINED auxiliary slots; never transplant demo heads.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(137)
        model = BiasFormer(choice, config)
    del expected
    del ck
    import_person2(model, tok, source)
    model.eval().requires_grad_(False)
    if model.trained_tasks != ['choice']:
        raise ValueError('Imported model must have only a trained choice capability')
    identity = variant_identity(model, tok)
    metadata = dict(status='Recovered original fine-tuned choice model; auxiliary heads untrained',
        provenance=provenance, original_checkpoint_sha256=expected_sha256, original_config=c,
        backbone_resolution=dict(logical_model_name=logical_model_name,
            local_architecture_config_sha256=base_config_sha256,
            method='Offline architecture construction, strict complete learned-state import; model-name guard unchanged',
            upstream_revision='not supplied'), trained_tasks=['choice'], variant_identity=identity)
    save_model(model, tok, out, metadata)
    if sha256(source) != expected_sha256:
        raise ValueError('Incoming checkpoint changed during import')
    return tok, model, metadata


def choice_predictions(model, tok, rows, provenance=None, batch_size=1):
    if model.trained_tasks != ['choice'] or model.joint_config.max_history != 5:
        raise ValueError('Recovered inference requires history-five choice-only provenance')
    records = predict_rows(model, tok, rows, batch_size=batch_size, provenance=provenance)
    for source, record in zip(rows, records):
        record.update(reward_prediction=None, prediction_error=None, bias_probabilities=[None]*4,
            intensity_prediction=[None]*4, trained_tasks=['choice'],
            action_labels=source['inputs']['options'],
            output_note='Recovered original choice predictor; auxiliary heads are untrained and suppressed')
    return records


def numerical_summary(delta):
    a = np.asarray(delta, dtype=float)
    return dict(max_abs=float(a.max()), mean_abs=float(a.mean()),
        p50_abs=float(np.quantile(a,.5)), p95_abs=float(np.quantile(a,.95)), p99_abs=float(np.quantile(a,.99)))


def diagnostics(model, tok, selections, rows, arrays, policy, checkpoint_sha, converted_sha):
    entries = []
    for name, index, purpose in selections:
        raw = rows[name].iloc[index].to_dict()
        row = canonical_row(raw)
        encoded = tok(render(row['inputs'], model.joint_config.cognitive), return_tensors='pt', truncation=False)
        if encoded['input_ids'].shape[1] > 1024:
            raise ValueError('Historical input exceeds saved context')
        start = time.perf_counter()
        record = choice_predictions(model,tok,[row],dict(population='historical',checkpoint_sha256=converted_sha))[0]
        repeated = choice_predictions(model,tok,[row])[0]
        if record['choice_probabilities'] != repeated['choice_probabilities']:
            raise ValueError('Repeated CPU inference differs')
        half = None
        if purpose == 'original_two_row':
            with torch.inference_mode(), torch.autocast('cpu', dtype=torch.float16):
                half = model(encoded['input_ids'],encoded['attention_mask'])['choice_logits'].float().softmax(-1)[0].tolist()
        saved = arrays[name][index].astype(float)
        prob = np.array(record['choice_probabilities'])
        entries.append(dict(eval_set=name,row_index=int(index),purpose=purpose,sample_id=row['sample_id'],
            participant=row['participant'],trial_index=row['trial_index'],history_used=row['inputs']['h_used'],
            action_labels=row['inputs']['options'],input_sha256=record['input_sha256'],
            token_ids_sha256=fingerprint(encoded['input_ids'].tolist()),
            attention_mask_sha256=fingerprint(encoded['attention_mask'].tolist()),tokens=int(encoded['input_ids'].shape[1]),
            original_checkpoint_sha256=checkpoint_sha,converted_checkpoint_sha256=converted_sha,
            probabilities=prob.tolist(),saved_probabilities=saved.tolist(),
            abs_delta=abs(prob-saved).tolist(),cpu_fp16_probabilities=half,
            cpu_fp16_abs_delta=abs(np.array(half)-saved).tolist() if half is not None else None,
            repeated_exact=True,elapsed_seconds=time.perf_counter()-start,memory=memory_observation()))
        print(('B' if model.joint_config.cognitive else 'A'),name,int(index),
            'sample max abs delta',max(entries[-1]['abs_delta']),flush=True)
    initial = [r for r in entries if r['purpose']=='original_two_row']
    extra = [r for r in entries if r['purpose']=='stratified']
    a = numerical_summary([d for r in initial for d in r['abs_delta']])
    b = numerical_summary([d for r in extra for d in r['abs_delta']])
    passed = (a['max_abs'] <= policy['initial_max_abs_tolerance']
        and b['max_abs'] <= policy['stratified_max_abs_tolerance']
        and b['p99_abs'] <= policy['stratified_p99_abs_tolerance']
        and b['mean_abs'] <= policy['stratified_mean_abs_tolerance'])
    return dict(entries=entries,initial=a,stratified=b,passed_predeclared_tolerances=passed,
        fp16=numerical_summary([d for r in initial for d in r['cpu_fp16_abs_delta']]),
        fp16_scope='Two original diagnostic rows only; CPU FP16 cost bounded; full FP32 sample and thresholds unchanged',
        limitation='Sampled inference only; CPU FP16 does not reproduce the saved CUDA AMP environment')


def feedback_diagnostic(model, tok, rows):
    from biasformer.person3_bridge import get_adapter
    from src.feedback.feedback_metrics import feedback_metrics
    original = []
    for row in rows:
        try:
            modified = masked_feedback(row)
        except ValueError:
            continue
        original.append((row, modified))
        if len(original) == 3:
            break
    result = []
    for row, modified in original:
        p = choice_predictions(model,tok,[row])[0]['choice_probabilities']
        q = choice_predictions(model,tok,[modified])[0]['choice_probabilities']
        metrics = feedback_metrics(torch.tensor([p]),torch.tensor([q]),torch.tensor([row['choice']]),base=2)
        result.append(dict(sample_id=row['sample_id'],original_input_sha256=fingerprint(row['inputs']),
            modified_input_sha256=fingerprint(modified['inputs']),
            original_inputs=row['inputs'],modified_inputs=modified['inputs'],
            original_probabilities=p,modified_probabilities=q,
            metrics={k:float(v[0]) for k,v in metrics.items()},
            semantics='Audited visible latest-history numeric reward mask; descriptive sensitivity, not causal or trained feedback learning'))
    return dict(n=len(result),records=result,
        route='Historical canonical adapter plus existing Person 3 adapter/metrics; original history-five rendering',
        full_history_cli='Requires original full source histories; existing generic cohort CLI is not fed the history-two demo')


def run(args):
    torch.set_num_threads(2)
    destination = resolve(args.out)
    if not destination.is_relative_to((ROOT/'output/integration').resolve()) or destination.exists():
        raise ValueError('Recovered integration requires a new output/integration directory')
    manifest = verify_manifest(args.manifest)
    obj = load_rows(resolve(manifest['rows_archive']),manifest['rows_archive_sha256'],manifest['rows_member'])
    rows = obj['rows']
    selection = select_diagnostics(rows, manifest['diagnostics'])
    destination.mkdir(exist_ok=False,parents=True)
    save_json(destination/'request.json',dict(manifest=manifest,selection=selection,
        versions=dict(python=platform.python_version(),torch=torch.__version__,
            transformers=__import__('transformers').__version__),
        no_optimizer_steps=True,no_training=True))
    converted = {}
    diagnostic_results = {}
    for variant in ('A','B'):
        entry = manifest['checkpoints'][variant]
        source = resolve(manifest['artifact_root'])/entry['directory']/entry['file']
        path = destination/variant
        tok, model, metadata = import_checkpoint(source,entry['sha256'],variant,
            resolve(manifest['base_config']),manifest['base_config_sha256'],path,
            dict(population=manifest['population'],rows_archive_sha256=manifest['rows_archive_sha256'],
                 source_manifest_sha256=sha256(args.manifest)))
        digest = sha256(path/'joint.pt')
        arrays = {name:saved_probabilities(source.parent/f'pred_{name}.npy',rows[name])
            for name in ('peterson_test','peterson_val','ruggeri_test','wulff_desc_test')}
        result = diagnostics(model,tok,selection,rows,arrays,manifest['diagnostics'],entry['sha256'],digest)
        save_json(destination/f'{variant}_diagnostics.json',result)
        diagnostic_results[variant] = {k:v for k,v in result.items() if k!='entries'}
        sample_rows = [canonical_row(rows[n].iloc[i].to_dict()) for n,i,_ in selection]
        predictions = choice_predictions(model,tok,sample_rows,dict(population=manifest['population'],
            original_checkpoint_sha256=entry['sha256'],checkpoint_sha256=digest))
        write_jsonl(destination/f'{variant}_sample.predictions.jsonl',predictions)
        save_json(destination/f'{variant}_sample.metrics.json',metric_summary(predictions))
        save_json(destination/f'{variant}_feedback.json',feedback_diagnostic(model,tok,sample_rows))
        reference = predictions[0]['choice_probabilities']
        identity = variant_identity(model,tok)
        del model,tok
        gc.collect()
        tok, model, saved_meta = load_model(path,'cpu',expected_cognitive=variant=='B')
        reloaded = choice_predictions(model,tok,sample_rows[:1])[0]['choice_probabilities']
        error = float(np.max(abs(np.array(reference)-reloaded)))
        if error > manifest['diagnostics']['reload_max_abs_tolerance'] or variant_identity(model,tok)!=identity:
            raise ValueError('Converted checkpoint reload changed identity/predictions')
        converted[variant] = dict(original_checkpoint_sha256=entry['sha256'],converted_checkpoint_sha256=digest,
            checkpoint_directory=str(path.relative_to(ROOT)),identity=identity,trained_tasks=model.trained_tasks,
            reload_max_abs_error=error,original_unchanged=sha256(source)==entry['sha256'])
        del tok,model
        gc.collect()
        print(variant,'import, sampled diagnostics, feedback and reload complete',flush=True)
    save_json(destination/'converted_manifest.json',converted)
    saved_evaluation(manifest,rows,destination)
    save_json(destination/'summary.json',dict(converted=converted,diagnostics=diagnostic_results,
        training_performed=False,optimizer_steps=0,population=manifest['population']))


def saved_evaluation(manifest, rows, destination):
    from biasformer.joint_evaluation import compare_predictions, behavioral_report, classical_baselines
    all_metrics = []
    paired = {}
    root = resolve(manifest['artifact_root'])
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        variant = 'B' if 'modelB' in directory.name else 'A'
        for path in sorted(directory.glob('pred_*.npy')):
            name = path.stem.removeprefix('pred_')
            p = saved_probabilities(path,rows[name])
            provenance = dict(population=manifest['population'],ordered_rows_archive_sha256=manifest['rows_archive_sha256'],
                saved_array_sha256=sha256(path),checkpoint_directory=directory.name,
                status='Supplied saved probabilities on exposed historical rows; full inference not rerun')
            records = []
            target = destination/f'{directory.name}_{name}.predictions.jsonl'
            with target.open('x',encoding='utf-8') as stream:
                for r in prediction_records(rows[name],p,provenance,variant):
                    del r['inputs']
                    stream.write(json.dumps(r,allow_nan=False)+'\n')
                    records.append(r)
            metrics = metric_summary(records)['choice']
            all_metrics.append(dict(model=directory.name,eval_set=name,**metrics))
            if directory.name in ('modelA_baseline','modelB_cognitive') and name=='peterson_test':
                paired[variant] = records
                # Reuse the existing reward-sign summary without inventing current reward labels.
                canonical = (canonical_row(r._asdict()) for r in rows[name].itertuples(index=False))
                save_json(destination/f'{variant}_historical_behavior.json',behavioral_report(canonical,records))
            else:
                del records
    comparison = compare_predictions(paired['A'],paired['B'],**{'bootstrap':manifest['bootstrap']['count'],'seed':manifest['bootstrap']['seed']})
    save_json(destination/'historical_metrics.json',all_metrics)
    save_json(destination/'csv_reconciliation.json',reconcile_metrics(all_metrics))
    save_json(destination/'primary_peterson_paired.json',dict(**comparison,population=manifest['population'],
        source='Authenticated saved arrays; both models share exact ordered IDs, labels and canonical-input hashes'))
    del paired
    # The source cache has sampled training trials, not full train reward histories.
    # Reuse existing uniform/repeat baselines only; do not mislabel Q replay as chronological.
    parts = {s:[canonical_row(r._asdict()) for r in rows[n].itertuples(index=False)]
        for s,n in [('train','train'),('val','peterson_val'),('test','peterson_test')]}
    report, _ = classical_baselines(parts)
    save_json(destination/'historical_baselines.json',dict(reused_uniform_repeat=report,
        protocol='Existing shared implementation, including train-only Laplace smoothing; not identical to notebook unsmoothed repeat baseline',
        chronological_q_status='not_assessable: full original unsampled train histories/current outcomes absent; no sampled-gap replay substituted'))


def reconcile_metrics(metrics):
    import csv
    with (ROOT/'results_all.csv').open(encoding='utf-8',newline='') as f:
        primary = list(csv.DictReader(f))
    with (ROOT/'results_within_experiment.csv').open(encoding='utf-8',newline='') as f:
        within = list(csv.DictReader(f))
    result = []
    for row in metrics:
        model = 'Model B (ModernBERT cognitive tokens)' if 'modelB' in row['model'] else 'Model A (ModernBERT baseline)'
        if row['model'].startswith('within_'):
            experiment = 'ruggeri' if 'ruggeri' in row['model'] else 'wulff_desc'
            reference = [r for r in within if r['experiment']==experiment and r['model']==model]
        else:
            reference = [r for r in primary if r['eval_set']==row['eval_set'] and r['model']==model]
        if len(reference)!=1:
            raise ValueError('Saved metrics do not identify one committed result row')
        delta = {k:row[k]-float(reference[0][k]) for k in ('accuracy','nll','brier')}
        if max(abs(v) for v in delta.values())>1e-6:
            raise ValueError('Recovered array evaluation differs from committed CSV')
        result.append(dict(model=row['model'],eval_set=row['eval_set'],deltas=delta,passed=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',default='configs/person5/recovered_artifacts.json')
    parser.add_argument('--out',required=True)
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
