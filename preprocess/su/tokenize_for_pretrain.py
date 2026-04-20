# %%
"""
SU Pretraining tokenization (DuckDB + parquet).

Mirrors codes/preprocess/ukb/tokenize_for_pretrain.py but targets the SU cohort:
    - Inputs are parquet (person, visit_occurrence, allrecords)
    - No v01 -> v02 id mapping (person_id used directly)
    - Person IDs come from motor_train_ids/train_person_ids.csv and are split 7:1.5
      into train / valid (no test). Resulting splits are persisted as CSVs under spath.

Pipeline:
    1. Load / split person IDs, save `{train,valid}_person_ids.csv`
    2. Join allrecords.parquet + person.parquet + visit_occurrence.parquet
    3. Compute age, visit_rank (dense-rank over visit dates, bfill/ffill over records)
    4. Divide long sequences into `divided_person_id` chunks of `seq_length`
    5. Persist `allrecords_divided.parquet` + vocab (train+valid based)
    6. Tokenize train / valid splits and save pickle outputs for pretraining
"""

import os
import json
import sys
import duckdb
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


class makeargs:
    num_threads = 128
    seq_length = 2048
    memory_limit = '600GB'
    train_ratio = 7.0
    valid_ratio = 1.5
    seed = 42
args = makeargs


# Paths (aligned with codes/preprocess/su/create_trajectory.py)
abspath = '/remote/home/jmkim96/projects/eofusion'
dpath = '/remote/home/jmkim96/data/omop_deid/'
spath = os.path.join(abspath, 'usedata/su/')
tpath = os.path.join(spath, 'tokens/')
mpath = '/remote/home/jmkim96/data/medrep'
source_ids_csv = '/remote/home/jmkim96/data/motor_train_ids/train_person_ids.csv'
train_ids_csv = os.path.join(spath, 'train_person_ids.csv')
valid_ids_csv = os.path.join(spath, 'valid_person_ids.csv')
os.makedirs(tpath, exist_ok=True)
os.makedirs(os.path.join(abspath, 'trashbin/duckdb_tmp'), exist_ok=True)

allrecords_pq = os.path.join(spath, 'allrecords.parquet')
allrecords_divided_pq = os.path.join(spath, 'allrecords_divided.parquet')


sys.path.append(os.path.join(abspath, 'codes'))
from src.tokenizer import EHRTokenizer
from src.utils import featurization, picklesave
from src.vars import tokenizer_config


# %%
# DuckDB connection
con = duckdb.connect(os.path.join(abspath, 'trashbin/tokenize_pretrain_su.duckdb'))
con.execute(f"PRAGMA threads={args.num_threads}")
con.execute(f"PRAGMA temp_directory='{os.path.join(abspath, 'trashbin/duckdb_tmp')}'")
con.execute(f"PRAGMA memory_limit='{args.memory_limit}'")


# Split IDs: load source person_ids and split 7:1.5 into train/valid
print(f'Loading and splitting person IDs from {source_ids_csv}...')
if os.path.exists(train_ids_csv) and os.path.exists(valid_ids_csv):
    train_id = pd.read_csv(train_ids_csv)['person_id'].astype(int).to_numpy()
    valid_id = pd.read_csv(valid_ids_csv)['person_id'].astype(int).to_numpy()
    print(f'  reusing existing splits: train={len(train_id):,}, valid={len(valid_id):,}')
else:
    all_person_ids = pd.read_csv(source_ids_csv)['person_id'].astype(int).to_numpy()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(all_person_ids)

    n_total = len(all_person_ids)
    n_train = int(round(n_total * args.train_ratio / (args.train_ratio + args.valid_ratio)))
    train_id = all_person_ids[:n_train]
    valid_id = all_person_ids[n_train:]

    pd.DataFrame({'person_id': train_id}).to_csv(train_ids_csv, index=False)
    pd.DataFrame({'person_id': valid_id}).to_csv(valid_ids_csv, index=False)
    print(f'  created splits: train={len(train_id):,}, valid={len(valid_id):,}')

allpid_vocab = np.sort(np.concatenate([train_id, valid_id])).astype(int)
con.register('allpid_df', pd.DataFrame({'person_id': allpid_vocab}))


# %%
# Person + visit (filtered to allpid_vocab)
print('Loading person / visit...')
con.execute(f"""
CREATE OR REPLACE TABLE person AS
SELECT person_id,
       year_of_birth,
       gender_concept_id,
       race_concept_id
FROM read_parquet('{dpath}/person.parquet')
WHERE person_id IN (SELECT person_id FROM allpid_df)
""")

con.execute(f"""
CREATE OR REPLACE TABLE visit AS
SELECT
    v.person_id,
    CAST(v.visit_concept_id AS BIGINT) AS visit_concept_id,
    COALESCE(CAST(v.visit_start_datetime AS TIMESTAMP),
             CAST(v.visit_start_date AS TIMESTAMP)) AS visit_start_datetime,
    COALESCE(CAST(v.visit_end_datetime AS TIMESTAMP),
             CAST(v.visit_end_date AS TIMESTAMP)) AS visit_end_datetime
FROM read_parquet('{dpath}/visit_occurrence.parquet') v
WHERE v.person_id IN (SELECT person_id FROM allpid_df)
""")

# Prolonged-LOS label set
con.execute("""
CREATE OR REPLACE TABLE plos_person AS
SELECT DISTINCT person_id
FROM visit
WHERE date_diff('day', visit_start_datetime, visit_end_datetime) >= 7
""")


# %%
# Merge allrecords + visit events, attach age and visit_rank
print('Merging allrecords with visits and computing age / visit_rank...')

con.execute(f"""
CREATE OR REPLACE TABLE concepts AS
SELECT CAST(concept_id AS VARCHAR) AS concept_id
FROM read_csv_auto('{mpath}/concept_idx.csv')
""")

# Domain string -> integer (visit = 5, dropped later)
con.execute(f"""
CREATE OR REPLACE TABLE merged AS
WITH base_records AS (
    SELECT person_id,
           CAST(concept_id AS VARCHAR) AS concept_id,
           CAST(record_datetime AS TIMESTAMP) AS record_datetime,
           domain
    FROM read_parquet('{allrecords_pq}')
),
visit_records AS (
    SELECT person_id,
           CAST(visit_concept_id AS VARCHAR) AS concept_id,
           visit_start_datetime AS record_datetime,
           'visit' AS domain
    FROM visit
),
combined AS (
    SELECT * FROM base_records
    UNION ALL
    SELECT * FROM visit_records
)
SELECT c.person_id,
       c.concept_id,
       c.record_datetime,
       CASE c.domain
            WHEN 'special_token' THEN 0
            WHEN 'cond'          THEN 1
            WHEN 'drug'          THEN 2
            WHEN 'meas'          THEN 3
            WHEN 'proc'          THEN 4
            WHEN 'visit'         THEN 5
       END AS domain,
       GREATEST(EXTRACT(year FROM c.record_datetime) - p.year_of_birth, 18) AS age,
       CAST(c.record_datetime AS DATE) AS record_date
FROM combined c
JOIN person p ON c.person_id = p.person_id
""")

# Visit rank: dense-rank over distinct visit dates per person
con.execute("""
CREATE OR REPLACE TABLE visit_rank_tbl AS
SELECT person_id,
       record_date,
       DENSE_RANK() OVER (PARTITION BY person_id ORDER BY record_date) AS visit_rank
FROM (
    SELECT DISTINCT person_id, record_date
    FROM merged
    WHERE domain = 5
)
""")

# Join rank onto records (keep visit rows as fill anchors; dropped after bfill/ffill)
con.execute("""
CREATE OR REPLACE TABLE with_vr AS
SELECT m.person_id, m.concept_id, m.record_datetime, m.domain, m.age,
       vr.visit_rank AS visit_rank_raw
FROM merged m
LEFT JOIN visit_rank_tbl vr
  ON m.person_id = vr.person_id AND m.record_date = vr.record_date
""")
con.execute("DROP TABLE merged")


con.execute("""
CREATE OR REPLACE TABLE filled AS
WITH grouped AS (
    SELECT *,
           COUNT(visit_rank_raw) OVER (
               PARTITION BY person_id ORDER BY record_datetime
               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
           ) AS ffill_grp,
           COUNT(visit_rank_raw) OVER (
               PARTITION BY person_id ORDER BY record_datetime
               ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING
           ) AS bfill_grp
    FROM with_vr
),
filled_vals AS (
    SELECT person_id, concept_id, record_datetime, domain, age,
           MAX(visit_rank_raw) OVER (PARTITION BY person_id, ffill_grp) AS vr_ffill,
           MAX(visit_rank_raw) OVER (PARTITION BY person_id, bfill_grp) AS vr_bfill
    FROM grouped
)
SELECT person_id, concept_id, record_datetime, domain, age,
       COALESCE(vr_bfill, vr_ffill, 1) AS visit_rank
FROM filled_vals
WHERE domain != 5
""")
con.execute("DROP TABLE with_vr")


# %%
# Divide long sequences, re-rank visit_rank / compute record_rank, write parquet
print('Dividing long sequences + ranking...')

con.execute(f"""
CREATE OR REPLACE TABLE ranked AS
WITH with_idx AS (
    SELECT person_id, concept_id, record_datetime, domain, age,
           visit_rank AS _vr_global,
           ROW_NUMBER() OVER (PARTITION BY person_id ORDER BY record_datetime) AS _rn
    FROM filled
),
with_dpid AS (
    SELECT person_id, concept_id, record_datetime, domain, age, _vr_global,
           CAST(person_id AS VARCHAR) || '_' ||
               CAST(_rn // {args.seq_length} AS VARCHAR) AS divided_person_id
    FROM with_idx
)
SELECT person_id, concept_id, record_datetime, domain, age, divided_person_id,
       DENSE_RANK() OVER (PARTITION BY divided_person_id ORDER BY _vr_global)
           AS visit_rank,
       DENSE_RANK() OVER (PARTITION BY divided_person_id, _vr_global ORDER BY record_datetime)
           AS record_rank
FROM with_dpid
""")
con.execute("DROP TABLE filled")

print(f'Saving {allrecords_divided_pq} ...')
con.execute(f"""
COPY (
    SELECT person_id, concept_id, record_datetime, domain, age,
           divided_person_id, visit_rank, record_rank
    FROM ranked
    ORDER BY person_id, record_datetime
) TO '{allrecords_divided_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# %%
# Vocab (built from train+valid records)
print('Saving vocab...')
raceids = [f'race_{r}' for r in con.execute(
    "SELECT DISTINCT CAST(race_concept_id AS VARCHAR) AS r FROM person"
).fetchdf()['r'].tolist()]
concept_ids = con.execute(
    "SELECT DISTINCT CAST(concept_id AS VARCHAR) AS c FROM ranked"
).fetchdf()['c'].tolist()

vocab_list = ['[PAD]', '[MASK]', '[UNK]', '[CLS]', '[SEP]', 'M', 'F'] + raceids + concept_ids
vocab = {str(v): n for n, v in enumerate(vocab_list)}
torch.save(vocab, os.path.join(spath, 'vocab.pt'))
with open(os.path.join(spath, 'vocab.json'), 'w') as f:
    json.dump(vocab, f)


# %%
# Tokenize train / valid splits for pretraining
print('Tokenizing for pretraining...')
tokenizer = EHRTokenizer(vocabulary=vocab, config=tokenizer_config)
tokenizer.freeze_vocabulary()

person_df = con.execute("""
SELECT person_id,
       CASE WHEN gender_concept_id = 8507 THEN 'M' ELSE 'F' END AS gender_source_value,
       'race_' || CAST(race_concept_id AS VARCHAR) AS race_concept_id
FROM person
""").fetchdf()
genders = person_df.set_index('person_id')['gender_source_value']
races = person_df.set_index('person_id')['race_concept_id']

plos_person_set = set(
    con.execute("SELECT person_id FROM plos_person").fetchdf()['person_id'].tolist()
)

for split_name, split_ids in [('train', train_id), ('valid', valid_id)]:
    print(f'\n=== Processing {split_name} split ===')
    split_ids = np.asarray(split_ids).astype(int)
    con.register('split_ids_df', pd.DataFrame({'person_id': split_ids}))

    split_records = con.execute("""
        SELECT person_id, concept_id, record_datetime, domain, age,
               divided_person_id, visit_rank, record_rank
        FROM ranked
        WHERE person_id IN (SELECT person_id FROM split_ids_df)
        ORDER BY divided_person_id, record_datetime
    """).fetchdf()

    unique_dpids = split_records['divided_person_id'].drop_duplicates().values
    dpid_chunks = np.array_split(unique_dpids, 30)

    all_tokenized = []
    all_plos_label = []
    for n, dpid in enumerate(dpid_chunks):
        print(f'dpid idx: {n+1} featurizing...')
        chunk = split_records[split_records['divided_person_id'].isin(set(dpid.tolist()))]
        real_id = [int(d.split('_')[0]) for d in dpid]
        gender_info = genders.loc[real_id].values
        race_info = races.loc[real_id].values
        features = featurization(chunk, race_info, gender_info)

        print('Tokenizing...')
        all_tokenized.append(tokenizer(features))

        _pids = chunk['divided_person_id'].drop_duplicates().tolist()
        plos_label = [int(i.split('_')[0]) in plos_person_set for i in tqdm(_pids)]
        all_plos_label.append(plos_label)

    tokenized = {
        k: torch.cat([d[k] for d in all_tokenized])
        for k in all_tokenized[0].keys()
    }
    plos_label = np.concatenate(all_plos_label).tolist()

    picklesave(tokenized, os.path.join(tpath, f'Pretraining_tokens_{split_name}.pkl'))
    picklesave(plos_label, os.path.join(tpath, f'Pretraining_plos_{split_name}.pkl'))
    print(f'{split_name} Done')


con.close()
print('All done.')

# %%
