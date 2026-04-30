# %%
import os
import pandas as pd
from tqdm import tqdm


abspath = '/remote/home/jmkim96/projects/eofusion'
spath   = os.path.join(abspath, 'usedata/su/')

LABELS_PARQUET = os.path.join(spath, 'labels.parquet')

MODEL            = '/remote/private/starr_omop_deid/ro/motor_train_ids/motor-t-base'
EXTRACT_LOCATION = '/remote/home/jmkim96/data/femr_v1/STARR_OMOP_cdm5_confidential_lite_2025_04_14/extract'
OUT_ROOT         = os.path.join(spath, 'motor_reps')
LABELS_DIR       = os.path.join(OUT_ROOT, 'labels')
DEVICE           = 1

os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)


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
labels = pd.read_parquet(LABELS_PARQUET)

exclude_ids = pd.concat([
    pd.read_csv(os.path.join(spath, 'train_person_ids.csv')),
    pd.read_csv(os.path.join(spath, 'valid_person_ids.csv')),
])['person_id'].unique()
labels = labels[~labels['person_id'].isin(exclude_ids)]

outcomes = labels['outcome'].unique()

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
