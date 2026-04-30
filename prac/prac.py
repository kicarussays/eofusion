# %%
import pyarrow.parquet as pq

pf = pq.ParquetFile('/remote/home/jmkim96/data/ukb/first_occurrence/first_occurrence_all.parquet')
cols = pf.schema_arrow.names

# C-chapter date field ID는 대략 130652~131084 범위
c_chapter = [c for c in cols if c.startswith('p13') 
             and 130652 <= int(c[1:].split('_')[0]) <= 131084]
print(f"C-chapter 컬럼 수: {len(c_chapter)}")
print(c_chapter[:10])

# R-chapter는 대략 132020~132182
r_chapter = [c for c in cols if c.startswith('p13')
             and 132020 <= int(c[1:].split('_')[0]) <= 132200]
print(f"R-chapter 컬럼 수: {len(r_chapter)}")

# %%