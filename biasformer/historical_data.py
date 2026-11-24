"""Authenticated Person 2 rows: restricted deserialization and lossless input view.

This is an inference adapter, not a dataset generator or a new source split.
"""
import copy
import hashlib
import importlib
import json
import pickle
from pathlib import Path
import zipfile

import numpy as np
from biasformer.joint_data import validate_examples
from biasformer.person2 import render
from biasformer.joint_training import sha256

ALLOWED = {
    'pandas': {'DataFrame', 'StringDtype', 'Index', 'RangeIndex'},
    'pandas.core.frame': {'DataFrame'},
    'pandas.core.internals.managers': {'BlockManager'},
    'pandas._libs.internals': {'_unpickle_block'},
    'pandas.arrays': {'ArrowStringArray'},
    'pandas.core.arrays.string_arrow': {'ArrowStringArray'},
    'pyarrow.lib': {'_restore_array', 'type_for_alias', 'py_buffer', '_restore_chunked_array'},
    'numpy._core.numeric': {'_frombuffer'}, 'numpy.core.numeric': {'_frombuffer'},
    'numpy._core.multiarray': {'_reconstruct', 'scalar'},
    'numpy.core.multiarray': {'_reconstruct', 'scalar'},
    'numpy': {'dtype', 'ndarray'}, 'builtins': {'slice'},
    'pandas.core.indexes.base': {'_new_Index', 'Index'},
    'pandas.core.indexes.range': {'RangeIndex'},
}


class RestrictedRows(pickle.Unpickler):
    def find_class(self, module, name):
        if name not in ALLOWED.get(module, set()):
            raise pickle.UnpicklingError(f'Blocked unknown pickle global: {module}.{name}')
        return getattr(importlib.import_module(module), name)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


def load_rows(archive, digest, member='rows_audited_v3.pkl'):
    if sha256(archive) != digest:
        raise ValueError('Historical rows archive hash differs')
    with zipfile.ZipFile(archive) as z:
        if z.namelist() != [member] or z.getinfo(member).file_size > 350_000_000:
            raise ValueError('Unexpected historical archive members or size')
        with z.open(member) as stream:
            obj = RestrictedRows(stream).load()
    import pandas as pd
    if not isinstance(obj, dict) or set(obj) != {'rows', 'audit'} or not isinstance(obj['rows'], dict):
        raise ValueError('Invalid audited row container')
    if not all(isinstance(f, pd.DataFrame) for f in obj['rows'].values()):
        raise ValueError('Historical row sets must be DataFrames')
    validate_folds(obj['rows'])
    return obj


def validate_folds(rows):
    def people(name):
        f = rows[name]
        return set(zip(f.experiment.astype(str), f.participant.astype(str)))
    for name, frame in rows.items():
        ids = [(str(r.experiment), str(r.participant), int(r.trial_index)) for r in frame.itertuples()]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate historical target ID: {name}')
    for prefix in ('peterson', 'ruggeri', 'wulff_desc'):
        if not people(prefix + '_val').isdisjoint(people(prefix + '_test')):
            raise ValueError('Historical validation/test participant overlap')
    if not people('train').isdisjoint(people('peterson_val') | people('peterson_test')):
        raise ValueError('Historical training/evaluation participant overlap')
    if not people('es') <= people('peterson_val'):
        raise ValueError('Early stopping must remain a subset of historical validation')


def canonical_row(raw):
    """Trim only already-audited hidden history; prove rendered text is unchanged."""
    used = int(raw['h_used'])
    if used < 0 or used > 5 or used > len(raw['hist']):
        raise ValueError('Invalid saved history retention')
    options = list(raw['options'])
    if options != sorted(options) or len(options) != 2 or len(set(options)) != 2:
        raise ValueError('Historical actions must be two sorted displayed keys')
    inputs = dict(instruction=raw['instruction'], state=raw['state'], options=options,
        hist=[list(x) for x in (raw['hist'][-used:] if used else [])], h_used=used)
    for cognitive in (False, True):
        if render(raw, cognitive) != render(inputs, cognitive):
            raise ValueError('Canonical adapter changed historical rendering')
    row = dict(sample_id=json.dumps([str(raw['experiment']), str(raw['participant']), int(raw['trial_index'])]),
        experiment=str(raw['experiment']), participant=str(raw['participant']), trial_index=int(raw['trial_index']),
        kind='choice', inputs=inputs, choice=int(raw['label']), reward=None,
        bias=[None]*4, intensity=[None]*4)
    validate_examples({'test': [row]})
    return row


def saved_probabilities(path, frame):
    p = np.load(path, allow_pickle=False)
    if (p.shape != (len(frame), 2) or not np.isfinite(p).all() or (p < 0).any()
            or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-5)):
        raise ValueError('Invalid or misaligned historical probability array')
    return p


def prediction_records(frame, p, provenance, variant):
    """Same keyed schema used by existing choice metrics and paired comparison."""
    if p.shape != (len(frame), 2):
        raise ValueError('Historical predictions must cover the exact ordered rows')
    for raw, prob in zip((r._asdict() for r in frame.itertuples(index=False)), p):
        row = canonical_row(raw)
        yield {**row, 'choice_probabilities': prob.tolist(),
            'input_sha256': hashlib.sha256(json.dumps(row['inputs'], sort_keys=True).encode()).hexdigest(),
            'action_labels': row['inputs']['options'], 'model_variant': variant,
            'trained_tasks': ['choice'], 'reward_prediction': None, 'prediction_error': None,
            'bias_probabilities': [None]*4, 'intensity_prediction': [None]*4,
            'provenance': provenance}


def select_diagnostics(rows, policy):
    """Fixed seed/quantile grid, no probabilities/targets consulted in selection."""
    selected = []
    first = rows['peterson_test']
    for i in range(policy['initial_rows']):
        selected.append(('peterson_test', i, 'original_two_row'))
    rng = np.random.default_rng(policy['selection_seed'])
    for name in ('peterson_test', 'peterson_val', 'ruggeri_test', 'wulff_desc_test'):
        frame = rows[name]
        length = np.maximum(frame.tok_len.to_numpy(), frame.tok_len_cog.to_numpy())
        trial = frame.trial_index.to_numpy()
        lcuts, tcuts = np.quantile(length, [1/3, 2/3]), np.quantile(trial, [1/3, 2/3])
        bins = np.column_stack((np.searchsorted(lcuts, length), np.searchsorted(tcuts, trial)))
        cells = [(a, b) for a in range(3) for b in range(3)]
        wanted = policy['additional_peterson'] if name == 'peterson_test' else policy['additional_per_other_set']
        candidates = []
        for a, b in cells:
            indexes = np.flatnonzero((bins[:, 0] == a) & (bins[:, 1] == b))
            rng.shuffle(indexes)
            candidates.append(indexes.tolist())
        seen_ids = {i for n, i, _ in selected if n == name}
        seen_people = set()
        count = 0
        while count < wanted and any(candidates):
            for bucket in candidates:
                while bucket:
                    i = int(bucket.pop())
                    person = (str(frame.iloc[i].experiment), str(frame.iloc[i].participant))
                    if i in seen_ids or person in seen_people:
                        continue
                    selected.append((name, i, 'stratified'))
                    seen_ids.add(i); seen_people.add(person); count += 1
                    break
                if count >= wanted:
                    break
        if count != wanted:
            raise ValueError('Insufficient distinct participants for planned diagnostic')
    return selected


def masked_feedback(row):
    """Preserve the audited canonical history, reusing Person 3 numeric masking."""
    from biasformer.person3_bridge import get_adapter
    hist = row['inputs']['hist']
    if not hist:
        raise ValueError('No visible historical feedback')
    adapter = get_adapter(row['experiment'])
    if adapter.extract(hist[-1][3]) is None:
        raise ValueError('No supported visible historical reward')
    modified = copy.deepcopy(row)
    modified['inputs']['hist'][-1][3] = adapter.replace(hist[-1][3])
    if modified['inputs'] == row['inputs']:
        raise ValueError('Mask must change exactly the audited reward span')
    return modified
