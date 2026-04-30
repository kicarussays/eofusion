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

with open('/remote/home/jmkim96/projects/eofusion/usedata/base_code.pkl', 'rb') as f:
    base_code = pickle.load(f)

# %%
for hosp in ('ukb', 'su', 'mimic'):
    data_path = f'/remote/home/jmkim96/projects/eofusion/usedata/{hosp}/allrecords.parquet'
    save_file = f'/remote/home/jmkim96/projects/eofusion/usedata/{hosp}/labels.parquet'

    con = duckdb.connect()
    con.execute(f"""
        CREATE OR REPLACE VIEW records AS
        SELECT * FROM read_parquet('{data_path}')
    """)

    if hosp == 'su':
        exclude_ids = pd.concat([
            pd.read_csv(f'/remote/home/jmkim96/projects/eofusion/usedata/su/train_person_ids.csv'),
            pd.read_csv(f'/remote/home/jmkim96/projects/eofusion/usedata/su/valid_person_ids.csv'),
        ], ignore_index=True)[['person_id']].astype({'person_id': 'int64'})
        con.register('exclude_ids', exclude_ids)
        con.execute("""
            CREATE OR REPLACE TEMP TABLE person_last AS
            SELECT person_id, MAX(record_datetime) AS last_dt
            FROM records
            WHERE person_id NOT IN (SELECT person_id FROM exclude_ids)
            GROUP BY person_id
        """)
        print(f'[{hosp}] excluded {len(exclude_ids):,} train/valid person_ids')
    else:
        con.execute("""
            CREATE OR REPLACE TEMP TABLE person_last AS
            SELECT person_id, MAX(record_datetime) AS last_dt
            FROM records
            GROUP BY person_id
        """)

    MIN_RECORDS_BEFORE_PRED = 10

    parts = []
    for outcome, codes in base_code.items():
        codes_df = pd.DataFrame({'concept_id': [str(c) for c in codes]})
        con.register('codes_df', codes_df)

        con.execute("""
            CREATE OR REPLACE TEMP TABLE first_occ AS
            SELECT r.person_id, MIN(r.record_datetime) AS first_dt
            FROM records r
            JOIN codes_df c ON r.concept_id = c.concept_id
            GROUP BY r.person_id
        """)

        df = con.execute(f"""
            WITH preds AS (
                SELECT
                    p.person_id,
                    CASE WHEN f.first_dt IS NOT NULL THEN 1 ELSE 0 END AS label,
                    CASE
                        WHEN f.first_dt IS NOT NULL THEN CAST(f.first_dt - INTERVAL '1 year' AS DATE)
                        ELSE CAST(p.last_dt  - INTERVAL '1 year' AS DATE)
                    END AS pred_date
                FROM person_last p
                LEFT JOIN first_occ f ON p.person_id = f.person_id
            ),
            counts AS (
                SELECT pr.person_id, COUNT(*) AS n_before
                FROM preds pr
                JOIN records r
                  ON r.person_id = pr.person_id
                 AND r.record_datetime <= CAST(pr.pred_date AS TIMESTAMP)
                GROUP BY pr.person_id
            )
            SELECT
                '{hosp}' AS hospital,
                pr.person_id,
                '{outcome}' AS outcome,
                pr.label,
                pr.pred_date AS date
            FROM preds pr
            JOIN counts c ON c.person_id = pr.person_id
            WHERE c.n_before >= {MIN_RECORDS_BEFORE_PRED}
        """).df()

        n_total = con.execute(
            "SELECT COUNT(*) FROM person_last"
        ).fetchone()[0]

        con.unregister('codes_df')
        parts.append(df)
        print(f'[{hosp}] {outcome}: positives={int(df["label"].sum()):,} / '
              f'kept={len(df):,} / total={n_total:,} '
              f'(dropped {n_total - len(df):,} for <{MIN_RECORDS_BEFORE_PRED} records before pred_date)')

    result = pd.concat(parts, ignore_index=True)
    result = result[['hospital', 'person_id', 'outcome', 'label', 'date']]
    result.to_parquet(save_file, index=False)
    con.close()
    print(f'[{hosp}] saved -> {save_file} ({len(result)} rows)')


