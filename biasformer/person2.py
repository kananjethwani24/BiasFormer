"""Person 2 definitions extracted by scripts/extract_person2.py.

Do not edit by hand; integration overrides belong in joint_data/model.
Importing this module does not execute experiments or download weights.
"""
import re
import collections
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch import nn

CFG = {"max_hist": 5}
EXPS = {"peterson": "peterson2021using/exp1.csv",
        "ruggeri": "ruggeri2022globalizability/exp1.csv",
        "wulff_desc": "wulff2018description/exp1.csv"}

ROLE = dict(INS='[INSTRUCTION]', STA='[STATE]', OPT='[OPTIONS]', PA='[PREVIOUS_ACTION]', PO='[PREVIOUS_OUTCOME]', CUR='[CURRENT_DECISION]')

SPECIAL = list(ROLE.values())

ROLE_INIT_WORDS = {'[INSTRUCTION]': 'instruction', '[STATE]': 'state', '[OPTIONS]': 'options', '[PREVIOUS_ACTION]': 'previous action', '[PREVIOUS_OUTCOME]': 'previous outcome', '[CURRENT_DECISION]': 'current decision'}

_EMBEDDED = {'peterson': re.compile('\\s*Option [A-Z] delivers.*$', re.S), 'wulff_desc': re.compile('\\s*Lottery [A-Z] offers.*$', re.S)}

_OPT_RX = {'peterson': re.compile('Option ([A-Z]) delivers (.*?)(?=\\s+Option [A-Z] delivers|\\s*$)', re.S), 'wulff_desc': re.compile('Lottery ([A-Z]) offers (.*?)(?=\\s+Lottery [A-Z] offers|\\s*$)', re.S)}

_RUG_RX = re.compile('between (.+?) \\(press ([A-Z])\\) or (.+?) \\(press ([A-Z])\\)')

def safe_text(value):
    if value is None:
        return ''
    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return ''
        except (TypeError, ValueError):
            pass
        return str(value)
    return value

def strip_press(s):
    s = safe_text(s)
    return re.sub('\\s*You press\\s*$', '', s).strip()

def split_instruction(key, ins):
    ins = safe_text(ins)
    if key in _EMBEDDED:
        m = _EMBEDDED[key].search(ins)
        if m:
            return (ins[:m.start()].strip(), ins[m.start():].strip())
    return (ins, '')

@lru_cache(maxsize=50000)
def parse_options(key, text):
    text = safe_text(text)
    if not text:
        return {}
    if key == 'ruggeri':
        m = _RUG_RX.search(text)
        if m:
            return {m.group(2): m.group(1).strip(), m.group(4): m.group(3).strip()}
        return {}
    if key not in _OPT_RX:
        raise ValueError(f'Unknown experiment key: {key}')
    return {letter: description.strip() for letter, description in _OPT_RX[key].findall(text)}

PARSE_STATS = collections.Counter()

def build_rows(df, key, max_hist=CFG['max_hist']):
    if key not in EXPS:
        raise ValueError(f'Unknown experiment key: {key}')
    df = df[df.experiment == EXPS[key]].copy()
    df = df.sort_values(['participant', 'trial_index'])
    out = []
    for pid, g in df.groupby('participant', sort=False):
        dec = g.current_decision.tolist()
        opts = [list(o) for o in g.options]
        outc = g.outcome.tolist()
        st = g.state.tolist()
        tidx = g.trial_index.tolist()
        assert tidx == list(range(tidx[0], tidx[0] + len(tidx))), f'Non-contiguous trials for participant {pid}'
        gen, prob0 = split_instruction(key, g.instruction.iloc[0])
        carried = strip_press(prob0)
        probs = []
        for t in range(len(g)):
            s = strip_press(st[t])
            if key == 'ruggeri':
                probs.append(s)
            else:
                if s:
                    carried = s
                probs.append(carried)
        descs = [parse_options(key, p) for p in probs]
        for t in range(len(g)):
            o = opts[t]
            if len(o) < 2:
                raise ValueError(f'Fewer than two options for participant {pid}, trial {tidx[t]}')
            if dec[t] not in o:
                raise ValueError(f'Decision {dec[t]} not found in options for participant {pid}, trial {tidx[t]}')
            lab = o.index(dec[t])
            if t > 0:
                kp = dec[t - 1]
                dp = descs[t - 1].get(kp)
                same = dp is not None and descs[t].get(kp) == dp
                mt = [i for i, k in enumerate(o) if dp is not None and descs[t].get(k) == dp]
                popt = mt[0] if len(mt) == 1 else -1
            else:
                same, popt = (False, -1)
            hist = []
            for j in range(max(0, t - max_hist), t):
                d = descs[j].get(dec[j])
                PARSE_STATS['hist_items'] += 1
                if d is None:
                    PARSE_STATS['hist_desc_missing'] += 1
                    d = '(parse failed) ' + probs[j]
                hist.append((opts[j].index(dec[j]), dec[j], d, outc[j]))
            out.append(dict(experiment=EXPS[key], key=key, participant=pid, pkey=f'{EXPS[key]}|{pid}', trial_index=tidx[t], instruction=gen, state=probs[t], options=o, hist=hist, h_used=len(hist), label=lab, nopt=len(o), prev_pos=o.index(dec[t - 1]) if t > 0 and dec[t - 1] in o else -1, prev_opt_pos=popt, key_same_meaning=bool(same), has_prev=t > 0))
    return pd.DataFrame(out)

def render(r, cog):
    k = r['h_used']
    hist = r['hist'][-k:] if k > 0 else []
    segs = [('INS', safe_text(r['instruction'])), ('STA', safe_text(r['state'])), ('OPT', ' | '.join((f'{i}: {letter}' for i, letter in enumerate(r['options']))))]
    if not hist:
        segs += [('PA', 'none'), ('PO', 'none')]
    for pos, letter, desc, outcome in hist:
        segs += [('PA', f'option {pos} ({letter}): {desc}'), ('PO', safe_text(outcome).strip() if safe_text(outcome).strip() else 'no feedback')]
    if cog:
        return ' '.join(((ROLE[a] + ' ' + b).strip() for a, b in segs + [('CUR', '')]))
    return ' [SEP] '.join((b for a, b in segs))

def leak_test(df, key, n=30, probe_pos=10):
    d = df[df.experiment == EXPS[key]].sort_values(['participant', 'trial_index']).copy()
    ids = d.participant.drop_duplicates().iloc[:n]
    d = d[d.participant.isin(ids)].copy()
    d['_pos'] = d.groupby('participant').cumcount()
    assert (d._pos == probe_pos).any(), 'No participant long enough for the probe position'
    base = build_rows(d.drop(columns='_pos'), key)
    base['_pos'] = base.groupby('pkey').cumcount()
    d2 = d.copy()
    m = d2._pos == probe_pos
    d2.loc[m, 'outcome'] = 'LEAK'
    for idx in d2.index[m]:
        options = list(d2.at[idx, 'options'])
        original = d2.at[idx, 'current_decision']
        d2.at[idx, 'current_decision'] = options[-1] if options[-1] != original else options[0]
    new = build_rows(d2.drop(columns='_pos'), key)
    a = base.merge(new, on=['pkey', 'trial_index'], suffixes=('_a', '_b'))
    cols = ['instruction', 'state', 'options', 'hist', 'h_used']

    def rn(x, suffix):
        return x[[c + suffix for c in cols]].set_axis(cols)
    s_p = a[a._pos == probe_pos]
    s_n = a[a._pos == probe_pos + 1]
    same_p = all((render(rn(x, '_a'), True) == render(rn(x, '_b'), True) and render(rn(x, '_a'), False) == render(rn(x, '_b'), False) for _, x in s_p.iterrows()))
    react_n = any((x.hist_a != x.hist_b for _, x in s_n.iterrows()))
    hist_ok = bool((base['hist'].map(len).values == np.minimum(base._pos.values, CFG['max_hist'])).all())
    lab = np.array([list(o).index(c) for o, c in zip(d.options, d.current_decision)])
    lab_ok = bool((lab == base.label.values).all())
    return dict(input_t_invariant_to_outcome_t=same_p, reacts_to_trial_before=react_n, history_len_ok=hist_ok, labels_match_raw=lab_ok)

class NextChoiceModel(nn.Module):

    def __init__(self, backbone, cur_id=None, n_classes=2, dropout=0.1, sep_id=None):
        super().__init__()
        self.backbone = backbone
        self.cur_id = cur_id
        self.sep_id = sep_id
        hidden_size = backbone.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Dropout(dropout), nn.Linear(hidden_size, n_classes))

    def pool_index(self, input_ids, attention_mask):
        batch_size = input_ids.size(0)
        if self.cur_id is None:
            idx = attention_mask.sum(dim=1) - 1
            assert bool((idx >= 0).all()), 'An input sequence has no real tokens.'
            if self.sep_id is not None:
                last_tokens = input_ids[torch.arange(batch_size, device=input_ids.device), idx]
                assert bool((last_tokens == self.sep_id).all()), 'Model A pooling position is not the closing [SEP].'
            return idx
        is_cur = input_ids == self.cur_id
        counts = is_cur.sum(dim=1)
        assert bool((counts == 1).all()), '[CURRENT_DECISION] is missing or duplicated.'
        return is_cur.long().argmax(dim=1)

    def forward(self, input_ids, attention_mask, return_pooled=False):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        idx = self.pool_index(input_ids, attention_mask)
        pooled = hidden_states[torch.arange(input_ids.size(0), device=input_ids.device), idx]
        logits = self.head(pooled)
        if return_pooled:
            return (logits, pooled, hidden_states)
        return logits
