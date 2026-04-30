# %%
import os
import sys
import pickle
import random
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc as sk_auc

sys.path.append('/remote/home/jmkim96/projects/eofusion/codes')
from src.stat_function import (
    auc_ci, prc_ci,
    calculate_f1_score, calculate_sensitivity, calculate_specificity,
    calculate_precision, calculate_confidence_interval,
)

SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument('--hosp', nargs='+', default=['ukb', 'su', 'mimic'],
                    choices=['ukb', 'su', 'mimic'])
parser.add_argument('--cuda', type=int, default=2)
args, _ = parser.parse_known_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

abspath     = '/remote/home/jmkim96/projects/eofusion'
spath_tpl   = os.path.join(abspath, 'usedata/{h}/')
motor_tpl   = os.path.join(abspath, 'usedata/{h}/motor_reps/{o}.pkl')
labels_tpl  = os.path.join(abspath, 'usedata/{h}/labels.parquet')
LINKAGE_CSV = '/remote/private/UK_biobank/ukb_v02/ukbb_v01_v02_linkages.csv'

OUT_DIR_TPL = os.path.join(abspath, 'results/{h}/downstream')

ukb_link = pd.read_csv(LINKAGE_CSV)[['eid_v01', 'eid_v02']].dropna().drop_duplicates('eid_v01')
ukb_link['eid_v01'] = ukb_link['eid_v01'].astype(np.int64)
ukb_link['eid_v02'] = ukb_link['eid_v02'].astype(np.int64)
ukb_v01_to_v02 = pd.Series(ukb_link['eid_v02'].values, index=ukb_link['eid_v01'].values)

DEVICE = torch.device(f'cuda:{args.cuda}' if torch.cuda.is_available() else 'cpu')


def pickleload(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


# %%
# Data loading: align motor representations with labels for a (hospital, outcome)

def load_outcome_data(h, o):
    labels = pd.read_parquet(labels_tpl.format(h=h))
    labels = labels[labels['outcome'] == o].copy()
    labels['person_id'] = labels['person_id'].astype(np.int64)
    labels = labels.drop_duplicates('person_id').set_index('person_id')

    motor_rep = pickleload(motor_tpl.format(h=h, o=o))
    pids = np.asarray(motor_rep['patient_ids']).astype(np.int64)
    reps = np.asarray(motor_rep['representations'])

    if h == 'ukb':
        mapped = ukb_v01_to_v02.reindex(pids).values
        keep = ~pd.isna(mapped)
        pids = mapped[keep].astype(np.int64)
        reps = reps[keep]

    s_pids = pd.Series(np.arange(len(pids)), index=pids)
    common = s_pids.index.intersection(labels.index)
    if len(common) == 0:
        return None, None
    pos = s_pids.loc[common].values
    pids = pids[pos]
    reps = reps[pos]

    Y = labels.loc[pids]['label'].values.astype(np.int64)
    X = reps[:, :768].astype(np.float32)
    return X, Y


def split_data(X, Y, seed=SEED):
    X_tv, X_te, Y_tv, Y_te = train_test_split(
        X, Y, test_size=0.2, random_state=seed, stratify=Y,
    )
    X_tr, X_va, Y_tr, Y_va = train_test_split(
        X_tv, Y_tv, test_size=0.25, random_state=seed, stratify=Y_tv,
    )
    return X_tr, Y_tr, X_va, Y_va, X_te, Y_te


# %%
# MLP

class MLP(nn.Module):
    def __init__(self, in_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 128),    nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, Ytr, Xva, Yva, tag='',
              epochs=300, batch_size=1024, patience=10, lr=1e-3, wd=1e-5):
    set_seed(SEED)
    scaler = StandardScaler().fit(Xtr)
    Xtr_t = torch.tensor(scaler.transform(Xtr), dtype=torch.float32)
    Xva_t = torch.tensor(scaler.transform(Xva), dtype=torch.float32).to(DEVICE)
    Ytr_t = torch.tensor(Ytr, dtype=torch.float32)

    model = MLP(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()

    g = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(Xtr_t, Ytr_t),
        batch_size=batch_size, shuffle=True, drop_last=False, generator=g,
    )

    best_auc = -1.0
    best_state = None
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(Xva_t)).cpu().numpy()
        auc = roc_auc_score(Yva, p)

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        sys.stdout.write(
            f'\r{tag} epoch {epoch:03d}/{epochs} | '
            f'valid AUC {auc:.4f} | best {best_auc:.4f} | '
            f'patience {stale}/{patience}   '
        )
        sys.stdout.flush()

        if stale >= patience:
            break

    sys.stdout.write('\n')
    sys.stdout.flush()

    model.load_state_dict(best_state)
    return {'auc': best_auc, 'model': model, 'scaler': scaler}


def predict_mlp(best, X):
    X_t = torch.tensor(best['scaler'].transform(X), dtype=torch.float32).to(DEVICE)
    best['model'].eval()
    with torch.no_grad():
        return torch.sigmoid(best['model'](X_t)).cpu().numpy()


# %%
# Metrics + Youden threshold

def youden_threshold(y_true, y_pred):
    fpr, tpr, thr = roc_curve(y_true, y_pred)
    j = tpr - fpr
    return thr[int(np.argmax(j))]


def fmt_ci(score, lo, hi):
    return f'{score:.3f} ({lo:.3f}-{hi:.3f})'


def compute_metrics(y_true, y_pred):
    auroc = roc_auc_score(y_true, y_pred)
    auroc_lo, auroc_hi = auc_ci(y_true, y_pred)

    p, r, _ = precision_recall_curve(y_true, y_pred)
    auprc = sk_auc(r, p)
    auprc_lo, auprc_hi = prc_ci(y_true, y_pred)

    thr = youden_threshold(y_true, y_pred)
    y_bin = (y_pred >= thr).astype(int)

    sens, sens_lo, sens_hi = calculate_confidence_interval(calculate_sensitivity, y_true, y_bin)
    spec, spec_lo, spec_hi = calculate_confidence_interval(calculate_specificity, y_true, y_bin)
    prec, prec_lo, prec_hi = calculate_confidence_interval(calculate_precision,  y_true, y_bin)
    f1,   f1_lo,   f1_hi   = calculate_confidence_interval(calculate_f1_score,   y_true, y_bin)

    return {
        'auroc':        fmt_ci(auroc, auroc_lo, auroc_hi),
        'auprc':        fmt_ci(auprc, auprc_lo, auprc_hi),
        'sensitivity':  fmt_ci(sens,  sens_lo,  sens_hi),
        'specificity':  fmt_ci(spec,  spec_lo,  spec_hi),
        'precision':    fmt_ci(prec,  prec_lo,  prec_hi),
        'f1_score':     fmt_ci(f1,    f1_lo,    f1_hi),
        'threshold':    thr,
        'auroc_score':  auroc,
    }


# %%
# Main loop

hosps = args.hosp

for h in hosps:
    labels_path = labels_tpl.format(h=h)
    if not os.path.exists(labels_path):
        print(f'[skip] missing {labels_path}')
        continue

    out_dir = OUT_DIR_TPL.format(h=h)
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, 'results_motor.csv')
    rows = []

    labels_all = pd.read_parquet(labels_path)
    outcomes = labels_all['outcome'].unique()

    for o in tqdm(outcomes, desc=h):
        motor_path = motor_tpl.format(h=h, o=o)
        if not os.path.exists(motor_path):
            print(f'[skip] missing {motor_path}')
            continue

        X, Y = load_outcome_data(h, o)
        if X is None or len(np.unique(Y)) < 2 or len(Y) < 50:
            print(f'[skip] {h}/{o}: insufficient data')
            continue

        Xtr, Ytr, Xva, Yva, Xte, Yte = split_data(X, Y)
        if min(len(np.unique(Ytr)), len(np.unique(Yva)), len(np.unique(Yte))) < 2:
            print(f'[skip] {h}/{o}: a split lost a class')
            continue

        mlp_best = train_mlp(Xtr, Ytr, Xva, Yva, tag=f'[{h}/{o}]')

        test_preds = predict_mlp(mlp_best, Xte)
        m = compute_metrics(Yte, test_preds)

        row = {
            'hospital':             h,
            'outcome':              o,
            'test_N':               int(len(Yte)),
            'incidence_rate':       f'{Yte.mean():.4f}',
            'mlp_valid_auc':        f"{mlp_best['auc']:.4f}",
            'test_auc':             m['auroc'],
            'auprc':                m['auprc'],
            'sensitivity':          m['sensitivity'],
            'specificity':          m['specificity'],
            'precision':            m['precision'],
            'f1_score':             m['f1_score'],
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    final_df = pd.DataFrame(rows)
    final_df.to_csv(out_csv, index=False)
    print(final_df)


# %%
