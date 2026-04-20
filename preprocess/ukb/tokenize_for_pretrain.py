# %%
"""
UKB Pretraining tokenization.

Pipeline (single file, DuckDB + parquet based):
    1. Join `allrecords.parquet` with person / visit_occurrence (v01 -> v02 id mapping)
    2. Compute age, visit_rank (dense-rank over visit dates, bfill/ffill over records)
    3. Divide long sequences into `divided_person_id` chunks of `seq_length`
    4. Persist `allrecords_divided.parquet` + vocab (train+valid+test based)
    5. Tokenize train / valid splits and save pickle outputs for pretraining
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
    num_threads = 80
    seq_length = 2048
    memory_limit = '600GB'
args = makeargs


# Paths
abspath = '/remote/home/jmkim96/projects/eofusion'
dpath = '/remote/private/UK_biobank/omop/'
spath = os.path.join(abspath, 'usedata/ukb/')
tpath = os.path.join(abspath, 'usedata/ukb/tokens/')
idpath = os.path.join(abspath, 'usedata/ids/')
mpath = '/remote/home/jmkim96/data/medrep'
id_match_path = '/remote/private/UK_biobank/ukb_v02/ukbb_v01_v02_linkages.csv'
os.makedirs(tpath, exist_ok=True)
os.makedirs(os.path.join(abspath, 'trashbin/duckdb_tmp'), exist_ok=True)

allrecords_pq = os.path.join(spath, 'allrecords.parquet')
allrecords_divided_pq = os.path.join(spath, 'allrecords_divided.parquet')


sys.path.append(os.path.join(abspath, 'codes'))
from src.tokenizer import EHRTokenizer
from src.utils import featurization, picklesave
from src.vars import tokenizer_config


# DuckDB connection (in-memory -> clean state every run)
con = duckdb.connect(':memory:')
con.execute(f"PRAGMA threads={args.num_threads}")
con.execute(f"PRAGMA temp_directory='{os.path.join(abspath, 'trashbin/duckdb_tmp')}'")
con.execute(f"PRAGMA memory_limit='{args.memory_limit}'")


# Split IDs
train_id = np.load(os.path.join(idpath, 'train_sample_ids.npy')).squeeze().astype(int)
valid_id = np.load(os.path.join(idpath, 'valid_sample_ids.npy')).squeeze().astype(int)
test_id = np.load(os.path.join(idpath, 'test_sample_ids.npy')).squeeze().astype(int)
allpid_vocab = np.sort(np.concatenate([train_id, valid_id, test_id])).astype(int)

con.register('allpid_df', pd.DataFrame({'person_id': allpid_vocab}))


# Person + visit with v01 -> v02 ID mapping (filtered to allpid_vocab)
print('Loading person / visit with id matching...')
con.execute(f"""
CREATE OR REPLACE TABLE id_match AS
SELECT CAST(eid_v01 AS BIGINT) AS eid_v01,
       CAST(eid_v02 AS BIGINT) AS eid_v02
FROM read_csv_auto('{id_match_path}')
""")

con.execute(f"""
CREATE OR REPLACE TABLE person AS
SELECT m.eid_v02 AS person_id,
       p.year_of_birth,
       p.gender_concept_id,
       p.race_concept_id
FROM read_csv_auto('{dpath}/person.csv') p
JOIN id_match m ON p.person_id = m.eid_v01
WHERE m.eid_v02 IN (SELECT person_id FROM allpid_df)
""")

con.execute(f"""
CREATE OR REPLACE TABLE visit AS
SELECT
    m.eid_v02 AS person_id,
    CAST(v.visit_concept_id AS BIGINT) AS visit_concept_id,
    COALESCE(CAST(v.visit_start_datetime AS TIMESTAMP),
             CAST(v.visit_start_date AS TIMESTAMP)) AS visit_start_datetime,
    COALESCE(CAST(v.visit_end_datetime AS TIMESTAMP),
             CAST(v.visit_end_date AS TIMESTAMP)) AS visit_end_datetime
FROM read_csv_auto('{dpath}/visit_occurrence.csv') v
JOIN id_match m ON v.person_id = m.eid_v01
WHERE m.eid_v02 IN (SELECT person_id FROM allpid_df)
""")

# Prolonged-LOS label set
con.execute("""
CREATE OR REPLACE TABLE plos_person AS
SELECT DISTINCT person_id
FROM visit
WHERE date_diff('day', visit_start_datetime, visit_end_datetime) >= 7
""")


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


# Vocab (built from train+valid+test records, same as original script)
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
    dpid_chunks = np.array_split(unique_dpids, 2)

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
