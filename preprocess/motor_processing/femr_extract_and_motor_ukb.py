# %%
import os
import duckdb
import pandas as pd
import numpy as np
from tqdm import tqdm


abspath = '/remote/home/jmkim96/projects/eofusion'
spath   = os.path.join(abspath, 'usedata/ukb/')
idpath  = os.path.join(abspath, 'usedata/ids/')

ALLRECORDS_PARQUET = os.path.join(spath, 'allrecords.parquet')
LABELS_PARQUET     = os.path.join(spath, 'labels.parquet')
LINKAGE_CSV        = '/remote/private/UK_biobank/ukb_v02/ukbb_v01_v02_linkages.csv'

MODEL            = '/remote/private/starr_omop_deid/ro/motor_train_ids/motor-t-base'
EXTRACT_LOCATION = '/remote/private/UK_biobank/femr_v1_uk_biobank/extract'
OUT_ROOT         = os.path.join(spath, 'motor_reps')
LABELS_DIR       = os.path.join(OUT_ROOT, 'labels')
DEVICE           = 1

os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)


# Split ids (eid_v02)
train_id = np.load(os.path.join(idpath, 'train_sample_ids.npy')).squeeze().astype(np.int64)
valid_id = np.load(os.path.join(idpath, 'valid_sample_ids.npy')).squeeze().astype(np.int64)
test_id  = np.load(os.path.join(idpath, 'test_sample_ids.npy')).squeeze().astype(np.int64)


# v02 -> v01 remap (extract uses v01 eids)
link_df = pd.read_csv(LINKAGE_CSV)[['eid_v01', 'eid_v02']].dropna()
link_df['eid_v01'] = link_df['eid_v01'].astype(np.int64)
link_df['eid_v02'] = link_df['eid_v02'].astype(np.int64)
v02_to_v01 = dict(zip(link_df['eid_v02'], link_df['eid_v01']))


def run_femr(labels_csv, out_path):
    os.system(
        f"CUDA_VISIBLE_DEVICES={DEVICE} XLA_PYTHON_CLIENT_PREALLOCATE=false "
        f"femr_compute_representations "
        f"--data_path {EXTRACT_LOCATION} "
        f"--model_path {MODEL} "
        f"--prediction_times_path {labels_csv} "
        f"--batch_size 32768 "
        f"{out_path}"
    )


# %%
# Train / valid: prediction_time = last record_datetime per person (from allrecords.parquet)
print('Computing last record_datetime per person from allrecords.parquet...')
last_dt = duckdb.query(f"""
    SELECT CAST(person_id AS BIGINT) AS person_id,
           date_trunc('minute', MAX(CAST(record_datetime AS TIMESTAMP))) AS prediction_time
    FROM read_parquet('{ALLRECORDS_PARQUET}')
    GROUP BY person_id
""").df()

for split_name, split_ids in [('train', train_id), ('valid', valid_id)]:
    out_path = os.path.join(OUT_ROOT, f'{split_name}.pkl')
    if os.path.exists(out_path):
        print(f'{out_path} exists, skip.')
        continue

    split_df = last_dt[last_dt['person_id'].isin(set(split_ids.tolist()))].copy()
    split_df['person_id'] = split_df['person_id'].map(v02_to_v01)
    split_df = split_df.dropna(subset=['person_id']).copy()
    split_df['person_id'] = split_df['person_id'].astype(np.int64)
    split_df = split_df.rename(columns={'person_id': 'patient_id'})

    labels_csv = os.path.join(LABELS_DIR, f'labels_{split_name}.csv')
    split_df[['patient_id', 'prediction_time']].to_csv(labels_csv, index=False)
    print(f'{split_name}: {len(split_df)} rows -> {labels_csv}')
    run_femr(labels_csv, out_path)


# %%
# Outcomes: only test_id cases
print('Computing outcome representations for test split...')
labels = pd.read_parquet(LABELS_PARQUET)
labels['person_id'] = labels['person_id'].astype(np.int64)
labels = labels[labels['person_id'].isin(set(test_id.tolist()))].copy()

outcomes = labels['outcome'].unique()

labels['person_id'] = labels['person_id'].map(v02_to_v01)
labels = labels.dropna(subset=['person_id']).copy()
labels['person_id'] = labels['person_id'].astype(np.int64)

for o in tqdm(outcomes):
    print(o)
    out_path = os.path.join(OUT_ROOT, f'{o}.pkl')
    if os.path.exists(out_path):
        continue
    labels_csv = os.path.join(LABELS_DIR, f'labels_{o}.csv')
    uselabel = labels[labels['outcome'] == o][['person_id', 'date']].copy()
    uselabel.columns = ['patient_id', 'prediction_time']
    uselabel.to_csv(labels_csv, index=False)
    run_femr(labels_csv, out_path)


# %%
