"""
Build per-hospital selected representations for UKB and SU,
following codes/MedRep/codes/representation/select_representation.py.

Changes vs. reference:
    - Hospitals: ('ukb', 'su') instead of ('mimic', 'ehrshot').
    - Special tokens now include race_* codes. UKB and SU carry different
      race codes, so the special-token set is the UNION of both vocabularies'
      race_* entries (sorted for determinism) plus the 7 base tokens.
    - Concept representations come from both concept_representation_{rep_type}.npy
      and unk_concept_representation_{rep_type}.npy at /remote/home/jmkim96/data/medrep/.
    - UKB vocab contains 9 suffixed concepts (e.g. '4152360_7') absent from the
      main+unk index; these fall back to their base concept id.
"""
import os
import numpy as np
import pandas as pd
import torch


DATA_ROOT = '/remote/home/jmkim96/data/medrep'
USEDATA_ROOT = '/remote/home/jmkim96/projects/eofusion/usedata'
OUT_DIR = DATA_ROOT
HOSPS = ('ukb', 'su')
REP_TYPES = ('description',)   # extend when unk_concept_representation_<type>.npy becomes available
EMB_DIM = 768


def load_vocabs():
    return {h: torch.load(os.path.join(USEDATA_ROOT, h, 'vocab.pt'), weights_only=False)
            for h in HOSPS}


def build_special_tokens(vocabs):
    race = set()
    for v in vocabs.values():
        race.update(k for k in v.keys() if k.startswith('race_'))
    base = ['[PAD]', '[MASK]', '[UNK]', '[CLS]', '[SEP]', 'M', 'F']
    return base + sorted(race)


def load_or_init_special_rep(n_special):
    path = os.path.join(DATA_ROOT, 'special_tokens_representation.npy')
    if os.path.exists(path):
        rep = np.load(path)
        if rep.shape[0] == n_special:
            return rep
        print(f'[warn] {path} has {rep.shape[0]} rows, expected {n_special}; regenerating.')
    rep = torch.randn(n_special, EMB_DIM).numpy()
    np.save(path, rep)
    return rep


def build_desc_index(special_tokens):
    known = pd.read_csv(os.path.join(DATA_ROOT, 'concept_idx.csv'),
                        dtype={'concept_id': str})['concept_id'].astype(str)
    unk = pd.read_csv(os.path.join(DATA_ROOT, 'unk_concept_idx.csv'),
                      dtype={'concept_id': str})['concept_id'].astype(str)
    unk_keep_mask = ~unk.isin(set(known))   # prefer known for overlaps
    total_known = len(known)
    total_unk = len(unk)
    n_known_idx = total_known
    n_unk_idx = int(unk_keep_mask.sum())
    desc = pd.DataFrame(
        {'idx': np.arange(n_known_idx + n_unk_idx)},
        index=np.concatenate([known.values, unk[unk_keep_mask].values]),
    )
    if desc.index.duplicated().any():
        raise ValueError('Duplicate concept ids remain after dedup.')
    sp = pd.DataFrame(
        {'idx': np.arange(len(desc), len(desc) + len(special_tokens))},
        index=special_tokens,
    )
    return pd.concat([desc, sp]), total_known, total_unk, unk_keep_mask.values


def resolve(keys, desc_index):
    """Map vocab keys to desc_index labels, falling back to base concept id
    for suffixed UKB concepts, else [UNK]."""
    idx_set = desc_index.index
    out, fallbacks = [], 0
    for k in keys:
        if k in idx_set:
            out.append(k)
        elif '_' in k and k.split('_')[0] in idx_set:
            out.append(k.split('_')[0])
            fallbacks += 1
        else:
            out.append('[UNK]')
            fallbacks += 1
    return out, fallbacks


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    vocabs = load_vocabs()
    special_tokens = build_special_tokens(vocabs)
    print(f'#special tokens = {len(special_tokens)} '
          f'(base 7 + race {len(special_tokens) - 7})')

    special_rep = load_or_init_special_rep(len(special_tokens))
    desc_index, n_known, n_unk, unk_keep_mask = build_desc_index(special_tokens)
    print(f'concept_idx={n_known}, unk_concept_idx={n_unk} '
          f'(kept {int(unk_keep_mask.sum())} after dedup), '
          f'total index rows={len(desc_index)}')

    for rep_type in REP_TYPES:
        known_path = os.path.join(DATA_ROOT, f'concept_representation_{rep_type}.npy')
        unk_path = os.path.join(DATA_ROOT, f'unk_concept_representation_{rep_type}.npy')
        parts = [np.load(known_path)]
        if os.path.exists(unk_path):
            parts.append(np.load(unk_path)[unk_keep_mask])
        elif n_unk > 0:
            raise FileNotFoundError(
                f'{unk_path} missing but unk_concept_idx has {n_unk} rows.')
        parts.append(special_rep)
        representation = np.concatenate(parts, axis=0)
        assert representation.shape[0] == len(desc_index), (
            representation.shape[0], len(desc_index))

        for hosp in HOSPS:
            keys = list(vocabs[hosp].keys())
            mapped, n_fb = resolve(keys, desc_index)
            idx = desc_index.loc[mapped, 'idx'].values
            selected = representation[idx]
            out_path = os.path.join(OUT_DIR, f'concept_representation_{rep_type}_{hosp}.npy')
            np.save(out_path, selected)
            print(f'[{rep_type}/{hosp}] {selected.shape} fallbacks={n_fb} -> {out_path}')


if __name__ == '__main__':
    main()
