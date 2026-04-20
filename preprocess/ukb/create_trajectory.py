# %%
import os
import duckdb

abspath = '/remote/home/jmkim96/projects/eofusion/'
dpath = '/remote/private/UK_biobank/omop/'
spath = '/remote/home/jmkim96/projects/eofusion/usedata/ukb/'
cpath = '/remote/home/jmkim96/data/concept/'
id_match_path = '/remote/private/UK_biobank/ukb_v02/ukbb_v01_v02_linkages.csv'
os.makedirs(spath, exist_ok=True)

# DuckDB 연결 — 디스크 기반 DB로 만들면 메모리 부족 시 알아서 spill
con = duckdb.connect(os.path.join(abspath, 'trashbin/omop_ukb.duckdb'))
con.execute("PRAGMA threads=128")
con.execute(f"PRAGMA temp_directory='{os.path.join(abspath, 'trashbin/duckdb_tmp')}'")
con.execute("PRAGMA memory_limit='600GB'")

# ============ 1. 개념 테이블 + person 테이블 로드 ============
print('Loading concept & person...')
con.execute(f"""
CREATE OR REPLACE TABLE concept AS
SELECT concept_id FROM read_csv_auto('{cpath}/CONCEPT.csv', delim='\t')
WHERE domain_id IN ('Condition', 'Drug', 'Measurement', 'Procedure')
""")

con.execute(f"""
CREATE OR REPLACE TABLE person AS
SELECT person_id, year_of_birth
FROM read_csv_auto('{dpath}/person.csv')
""")

# ============ 2. Condition ============
print('Cond processing...')
con.execute(f"""
CREATE OR REPLACE TABLE cond AS
SELECT
    c.person_id,
    CAST(c.condition_concept_id AS BIGINT) AS concept_id,
    COALESCE(CAST(c.condition_start_datetime AS TIMESTAMP), CAST(c.condition_start_date AS TIMESTAMP)) AS record_datetime,
    'cond' AS domain
FROM read_csv_auto('{dpath}/condition_occurrence.csv') c
JOIN person p ON c.person_id = p.person_id
JOIN concept co ON CAST(c.condition_concept_id AS BIGINT) = co.concept_id
WHERE c.condition_concept_id != 0
  AND COALESCE(CAST(c.condition_start_datetime AS TIMESTAMP), CAST(c.condition_start_date AS TIMESTAMP))
      BETWEEN TIMESTAMP '1900-01-01' AND TIMESTAMP '2260-12-31'
  AND EXTRACT(year FROM COALESCE(CAST(c.condition_start_datetime AS TIMESTAMP), CAST(c.condition_start_date AS TIMESTAMP)))
      - p.year_of_birth >= 18
""")
print(f"  cond rows: {con.execute('SELECT COUNT(*) FROM cond').fetchone()[0]:,}")

# ============ 3. Drug ============
print('Drug processing...')
con.execute(f"""
CREATE OR REPLACE TABLE drug AS
SELECT
    d.person_id,
    CAST(d.drug_concept_id AS BIGINT) AS concept_id,
    COALESCE(CAST(d.drug_exposure_start_datetime AS TIMESTAMP), CAST(d.drug_exposure_start_date AS TIMESTAMP)) AS record_datetime,
    'drug' AS domain
FROM read_csv_auto('{dpath}/drug_exposure.csv') d
JOIN person p ON d.person_id = p.person_id
JOIN concept co ON CAST(d.drug_concept_id AS BIGINT) = co.concept_id
WHERE d.drug_concept_id != 0
  AND COALESCE(CAST(d.drug_exposure_start_datetime AS TIMESTAMP), CAST(d.drug_exposure_start_date AS TIMESTAMP))
      BETWEEN TIMESTAMP '1900-01-01' AND TIMESTAMP '2260-12-31'
  AND EXTRACT(year FROM COALESCE(CAST(d.drug_exposure_start_datetime AS TIMESTAMP), CAST(d.drug_exposure_start_date AS TIMESTAMP)))
      - p.year_of_birth >= 18
""")
print(f"  drug rows: {con.execute('SELECT COUNT(*) FROM drug').fetchone()[0]:,}")

# ============ 4. Procedure ============
print('Proc processing...')
con.execute(f"""
CREATE OR REPLACE TABLE proc AS
SELECT
    pr.person_id,
    CAST(pr.procedure_concept_id AS BIGINT) AS concept_id,
    COALESCE(CAST(pr.procedure_datetime AS TIMESTAMP), CAST(pr.procedure_date AS TIMESTAMP)) AS record_datetime,
    'proc' AS domain
FROM read_csv_auto('{dpath}/procedure_occurrence.csv') pr
JOIN person p ON pr.person_id = p.person_id
JOIN concept co ON CAST(pr.procedure_concept_id AS BIGINT) = co.concept_id
WHERE pr.procedure_concept_id != 0
  AND COALESCE(CAST(pr.procedure_datetime AS TIMESTAMP), CAST(pr.procedure_date AS TIMESTAMP))
      BETWEEN TIMESTAMP '1900-01-01' AND TIMESTAMP '2260-12-31'
  AND EXTRACT(year FROM COALESCE(CAST(pr.procedure_datetime AS TIMESTAMP), CAST(pr.procedure_date AS TIMESTAMP)))
      - p.year_of_birth >= 18
""")
print(f"  proc rows: {con.execute('SELECT COUNT(*) FROM proc').fetchone()[0]:,}")

# ============ 5. Measurement ============
print('Meas loading...')
con.execute(f"""
CREATE OR REPLACE TABLE meas_raw AS
SELECT
    m.person_id,
    CAST(m.measurement_concept_id AS BIGINT) AS measurement_concept_id,
    COALESCE(CAST(m.measurement_datetime AS TIMESTAMP), CAST(m.measurement_date AS TIMESTAMP)) AS measurement_datetime,
    TRY_CAST(m.value_as_number AS DOUBLE) AS value_as_number,
    COALESCE(m.unit_source_value, 'nan_unit') AS unit_source_value
FROM read_csv_auto('{dpath}/measurement.csv') m
JOIN person p ON m.person_id = p.person_id
JOIN concept co ON CAST(m.measurement_concept_id AS BIGINT) = co.concept_id
WHERE m.measurement_concept_id != 0
  AND COALESCE(CAST(m.measurement_datetime AS TIMESTAMP), CAST(m.measurement_date AS TIMESTAMP))
      BETWEEN TIMESTAMP '1900-01-01' AND TIMESTAMP '2260-12-31'
  AND EXTRACT(year FROM COALESCE(CAST(m.measurement_datetime AS TIMESTAMP), CAST(m.measurement_date AS TIMESTAMP)))
      - p.year_of_birth >= 18
""")

# 시간당 하나만
print('Meas dedup per hour...')
con.execute("""
CREATE OR REPLACE TABLE meas_dedup AS
SELECT person_id, measurement_concept_id, measurement_datetime, value_as_number, unit_source_value
FROM meas_raw
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY person_id, measurement_concept_id, date_trunc('hour', measurement_datetime)
    ORDER BY measurement_datetime
) = 1
""")
con.execute("DROP TABLE meas_raw")

# Quantile 계산: (concept_id, unit)별로 10건 이상인 것만
print('Quantile processing...')
con.execute("""
CREATE OR REPLACE TABLE meas_quantiles AS
SELECT
    measurement_concept_id,
    unit_source_value,
    quantile_cont(value_as_number, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) AS q
FROM meas_dedup
WHERE value_as_number IS NOT NULL
GROUP BY measurement_concept_id, unit_source_value
HAVING COUNT(*) >= 10
""")

# quantile 테이블 CSV로 저장
print('Saving quantile csv...')
con.execute(f"""
COPY (
    SELECT
        measurement_concept_id,
        unit_source_value,
        q[1] AS quantile_0, q[2] AS quantile_1, q[3] AS quantile_2, q[4] AS quantile_3,
        q[5] AS quantile_4, q[6] AS quantile_5, q[7] AS quantile_6, q[8] AS quantile_7,
        q[9] AS quantile_8, q[10] AS quantile_9, q[11] AS quantile_10
    FROM meas_quantiles
) TO '{spath}/meas_quantiles.csv' (HEADER, DELIMITER ',')
""")

# Measurement를 numeric / non-numeric으로 나눠서 concept_id에 quantile 붙이기
print('Assigning quantiles...')
con.execute("""
CREATE OR REPLACE TABLE meas_numeric AS
SELECT
    d.person_id,
    CAST(d.measurement_concept_id AS VARCHAR) || '_' || CAST(
        LEAST(9, GREATEST(0,
            len(list_filter(q.q, x -> x < d.value_as_number)) - 1
        )) AS VARCHAR
    ) AS concept_id,
    d.measurement_datetime AS record_datetime,
    'meas' AS domain
FROM meas_dedup d
JOIN meas_quantiles q
  ON d.measurement_concept_id = q.measurement_concept_id
 AND d.unit_source_value = q.unit_source_value
WHERE d.value_as_number IS NOT NULL
""")

con.execute("""
CREATE OR REPLACE TABLE meas_nonnumeric AS
SELECT
    person_id,
    CAST(measurement_concept_id AS VARCHAR) AS concept_id,
    measurement_datetime AS record_datetime,
    'meas' AS domain
FROM meas_dedup
WHERE value_as_number IS NULL
""")

con.execute("DROP TABLE meas_dedup")

# ============ 6. 전부 합치기 + ID matching (v01 -> v02) + 정렬/중복제거 ============
print('Loading ID linkage table...')
con.execute(f"""
CREATE OR REPLACE TABLE id_match AS
SELECT eid_v01, eid_v02
FROM read_csv_auto('{id_match_path}')
""")

print('Merging all records + ID matching...')
con.execute("""
CREATE OR REPLACE TABLE allrecords_dedup AS
SELECT m.eid_v02 AS person_id, a.domain, a.concept_id, a.record_datetime
FROM (
    SELECT person_id, domain, CAST(concept_id AS VARCHAR) AS concept_id, record_datetime FROM cond
    UNION ALL
    SELECT person_id, domain, CAST(concept_id AS VARCHAR) AS concept_id, record_datetime FROM drug
    UNION ALL
    SELECT person_id, domain, CAST(concept_id AS VARCHAR) AS concept_id, record_datetime FROM proc
    UNION ALL
    SELECT person_id, domain, concept_id, record_datetime FROM meas_numeric
    UNION ALL
    SELECT person_id, domain, concept_id, record_datetime FROM meas_nonnumeric
) a
JOIN id_match m ON a.person_id = m.eid_v01
GROUP BY ALL  -- drop_duplicates
""")

# Drop patients with fewer than 10 records (matches MedRep's create_trajectory.py)
print('Filtering patients with < 10 records...')
n_before = con.execute("SELECT COUNT(DISTINCT person_id) FROM allrecords_dedup").fetchone()[0]
con.execute(f"""
COPY (
    SELECT person_id, domain, concept_id, record_datetime
    FROM allrecords_dedup
    WHERE person_id IN (
        SELECT person_id FROM allrecords_dedup
        GROUP BY person_id HAVING COUNT(*) >= 10
    )
    ORDER BY person_id, record_datetime
) TO '{spath}/allrecords.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)
""")
n_after = con.execute(f"""
    SELECT COUNT(DISTINCT person_id) FROM read_parquet('{spath}/allrecords.parquet')
""").fetchone()[0]
print(f'  patients: {n_before:,} -> {n_after:,} (dropped {n_before - n_after:,})')
con.execute("DROP TABLE allrecords_dedup")

print('Cleaning up intermediate tables...')
for t in ['cond', 'drug', 'proc', 'meas_numeric', 'meas_nonnumeric',
          'meas_quantiles', 'person', 'concept', 'id_match']:
    con.execute(f"DROP TABLE IF EXISTS {t}")
con.execute("CHECKPOINT")

print('Done')
con.close()
