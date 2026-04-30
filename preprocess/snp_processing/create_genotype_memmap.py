"""
Create genotype memmap file from PLINK .bed files.
Reads all 22 chromosomes and writes a single memmap file.
Shape: (486748, 583854), dtype: uint8
Values: 0, 1, 2 (genotype), 3 (missing)

Usage:
    cd /remote/home/jmkim96/projects/eofusion/codes
    python preprocess/create_genotype_memmap.py
"""

import numpy as np
from bed_reader import open_bed
import time
import os

QC_DIR = "/remote/home/jmkim96/data/ukb/snps_qc"
OUT_DIR = "/remote/home/jmkim96/projects/eofusion/usedata/snp_geno"
os.makedirs(OUT_DIR, exist_ok=True)

N_SAMPLES = 486748
N_SNPS = 583854
OUT_PATH = f"{OUT_DIR}/genotype_all.dat"
META_PATH = f"{OUT_DIR}/genotype_meta.npz"

if os.path.exists(OUT_PATH):
    print(f"File already exists: {OUT_PATH}")
    print(f"Delete it first if you want to recreate.")
    exit()

# Create memmap file
print(f"Creating memmap: {N_SAMPLES} x {N_SNPS}, uint8")
print(f"Expected size: {N_SAMPLES * N_SNPS / 1e9:.1f} GB")
print(f"Output: {OUT_PATH}")
print()

mm = np.memmap(OUT_PATH, dtype=np.uint8, mode='w+', shape=(N_SAMPLES, N_SNPS))

col_offset = 0
t_total = time.time()

for chr_no in range(1, 23):
    t0 = time.time()
    bed_path = f"{QC_DIR}/ukb_chr{chr_no}_qc.bed"
    
    with open_bed(bed_path) as bed:
        n_snps_chr = bed.sid_count
        # Read all samples, all SNPs for this chromosome
        geno = bed.read(dtype=np.int8)
    
    # Map: -127 -> 3
    geno[geno == -127] = 3
    geno = geno.astype(np.uint8)
    
    # Write to memmap
    mm[:, col_offset:col_offset + n_snps_chr] = geno
    col_offset += n_snps_chr
    
    t1 = time.time()
    print(f"chr{chr_no}: {n_snps_chr} SNPs, offset={col_offset}, time={t1-t0:.1f}s")
    
    del geno

# Flush to disk
mm.flush()
del mm

t_end = time.time()
print(f"\nTotal time: {t_end - t_total:.1f}s")
print(f"File size: {os.path.getsize(OUT_PATH) / 1e9:.1f} GB")

# Save metadata
np.savez(META_PATH, 
         n_samples=N_SAMPLES, 
         n_snps=N_SNPS, 
         dtype='uint8')
print(f"Metadata saved: {META_PATH}")

# Verify: read back one sample
print("\nVerification:")
mm = np.memmap(OUT_PATH, dtype=np.uint8, mode='r', shape=(N_SAMPLES, N_SNPS))
sample0 = mm[0, :20]
print(f"  Sample 0, first 20 SNPs: {list(sample0)}")
print(f"  Value distribution (sample 0):")
for v in [0, 1, 2, 3]:
    c = (mm[0] == v).sum()
    print(f"    {v}: {c} ({c/N_SNPS*100:.2f}%)")
del mm
print("\nDone!")