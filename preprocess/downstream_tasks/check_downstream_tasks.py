# %%
import os
import json
import sys
import duckdb
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import ray
import modin.pandas as mpd
import pickle

abspath = '/remote/home/jmkim96/projects/eofusion/'
spath = '/remote/home/jmkim96/projects/eofusion/usedata/{hosp}/'
cpath = '/remote/home/jmkim96/data/concept/'
save_path = '/remote/home/jmkim96/projects/eofusion/usedata/base_code.pkl'

ray.init(num_cpus=64)
co = mpd.read_csv(os.path.join(cpath, 'CONCEPT.csv'), delimiter='\t')
cr = mpd.read_csv(os.path.join(cpath, 'CONCEPT_RELATIONSHIP.csv'), delimiter='\t')

def icd10_codes(prefixes):
    prefixes = tuple(prefixes) if not isinstance(prefixes, str) else (prefixes,)
    return cr[
        (cr['concept_id_1'].isin(co[
            (co['vocabulary_id'].str.startswith('ICD10', na=False)) &
            (co['concept_code'].str.startswith(prefixes, na=False))
        ]['concept_id'].values)) &
        (cr['relationship_id'] == 'Maps to')
    ]['concept_id_2'].unique().astype(str)

base_code = {
    # ========== Cardiovascular (9) ==========
    # Chronic IHD (I25)
    'CAD': icd10_codes(['I25']),
    # Acute IHD (I20 UAP, I21 MI, I24 other acute) — overlaps MI by design
    'IHD': icd10_codes(['I20', 'I21', 'I24']),
    # Acute MI (I21, I22, I23) — UKB ADO
    'MI': icd10_codes(['I21', 'I22', 'I23']),
    # Heart Failure (I50)
    'HF': icd10_codes(['I50']),
    # Atrial Fibrillation / Flutter (I48)
    'AF': icd10_codes(['I48']),
    # Any Stroke (I60-I64) — Stroke ⊇ IS ∪ HS
    'Stroke': icd10_codes(['I60', 'I61', 'I62', 'I63', 'I64']),
    # Ischemic Stroke (I63, I64)
    'IS': icd10_codes(['I63', 'I64']),
    # Hemorrhagic Stroke (I60 SAH, I61 ICH, I62)
    'HS': icd10_codes(['I60', 'I61', 'I62']),
    # Venous Thromboembolism: PE (I26) + DVT (I80) + other venous thrombosis (I82)
    'VTE': icd10_codes(['I26', 'I80', 'I82']),

    # ========== Metabolic (2) ==========
    # Type 2 DM — E11 + HbA1c/glucose measurement concepts
    'DM': np.concatenate([
        icd10_codes(['E11']),
        np.array([
            '3000483_8', '3000483_9', '3004410_8', '3004410_9', '3005673_8', '3005673_9',
            '3007263_9', '3034639_8', '3034639_9', '3037110_9', '40762352_8', '40762352_9',
        ]),
    ]),
    # Gout (M10)
    'Gout': icd10_codes(['M10']),

    # ========== Cancer (4) ==========
    # Breast cancer (C50, D05 in situ)
    'BRCA': icd10_codes(['C50', 'D05']),
    # Colorectal cancer (C18, C19, C20)
    'CRC': icd10_codes(['C18', 'C19', 'C20']),
    # Prostate cancer (C61)
    'PCa': icd10_codes(['C61']),
    # Lung cancer (C33, C34)
    'LC': icd10_codes(['C33', 'C34']),

    # ========== Respiratory (2) ==========
    # Asthma (J45, J46)
    'Asthma': icd10_codes(['J45', 'J46']),
    # COPD (J40-J44)
    'COPD': icd10_codes(['J40', 'J41', 'J42', 'J43', 'J44']),

    # ========== Renal (2) ==========
    # CKD (N18)
    'CKD': icd10_codes(['N18']),
    # AKI (N17)
    'AKI': icd10_codes(['N17']),

    # ========== Autoimmune (2) ==========
    # Rheumatoid Arthritis — seropositive only (M05)
    'RA': icd10_codes(['M05']),
    # IBD (K50 Crohn's + K51 UC)
    'IBD': icd10_codes(['K50', 'K51']),

    # ========== Neurological (1) ==========
    # All-cause Dementia (F00-F03, G30, G31)
    'Dementia': icd10_codes(['F00', 'F01', 'F02', 'F03', 'G30', 'G31']),

    # ========== Musculoskeletal (2) ==========
    # Osteoporosis dx (M80, M81)
    'OP': icd10_codes(['M80', 'M81']),
    # Osteoporotic Fracture — hip (S72.0-2), vertebral (S22.0/1, S32.0), wrist (S52.5-6)
    # Include both dotted (ICD10) and undotted (ICD10CM) formats
    'OF': icd10_codes([
        'S22.0', 'S22.1', 'S32.0', 'S52.5', 'S52.6', 'S72.0', 'S72.1', 'S72.2',
        'S220', 'S221', 'S320', 'S525', 'S526', 'S720', 'S721', 'S722',
    ]),

    # ========== Acute (1) ==========
    # Sepsis (A40, A41, R65.2) — both dotted and undotted R65.2
    'Sepsis': icd10_codes(['A40', 'A41', 'R65.2', 'R652']),
}

os.makedirs(os.path.dirname(save_path), exist_ok=True)
with open(save_path, 'wb') as f:
    pickle.dump(base_code, f)

# %%
with open(save_path, 'rb') as f:
    base_code = pickle.load(f)
    
code_map = pd.DataFrame(
    [(key, str(c)) for key, codes in base_code.items() for c in np.asarray(codes)],
    columns=['key', 'concept_id'],
)

prevalence = {}
for hosp in ('ukb', 'su', 'mimic'):
    parquet_path = os.path.join(spath.format(hosp=hosp), 'allrecords.parquet')
    con = duckdb.connect()
    con.register('code_map', code_map)

    total_n = con.execute(
        f"SELECT COUNT(DISTINCT person_id) FROM read_parquet('{parquet_path}')"
    ).fetchone()[0]

    case_df = con.execute(f"""
        SELECT cm.key, COUNT(DISTINCT r.person_id) AS n_case
        FROM read_parquet('{parquet_path}') r
        JOIN code_map cm ON r.concept_id = cm.concept_id
        GROUP BY cm.key
    """).df()
    con.close()

    case_df = (pd.DataFrame({'key': list(base_code.keys())})
               .merge(case_df, on='key', how='left')
               .fillna({'n_case': 0}))
    case_df['n_case'] = case_df['n_case'].astype(int)
    case_df['n_total'] = total_n
    case_df['prevalence'] = case_df['n_case'] / total_n if total_n else 0.0

    prevalence[hosp] = case_df.sort_values('prevalence', ascending=False).reset_index(drop=True)
    print(f'\n===== {hosp} (N={total_n}) =====')
    print(prevalence[hosp].to_string(index=False))


# %%









# %%









# %%









# %%









# %%









# %%









# %%








