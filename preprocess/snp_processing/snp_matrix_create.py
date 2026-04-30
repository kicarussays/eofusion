"""
SNP Matrix Creation & Train/Valid/Test Split
- Creates train/valid/test sample ID splits (7:1.5:1.5)
- Creates haplotype metadata (haplotype_ids, snp_index_in_haplotype)
- Genotype values are read directly from .bed files during training

Usage:
    cd /remote/home/jmkim96/projects/eofusion/codes
    python preprocess/snp_matrix_create.py
"""

import numpy as np
import os

# === Paths ===
UKB_BASE = "/remote/home/jmkim96/data/ukb"
QC_DIR = f"{UKB_BASE}/snps_qc"
BLOCK_DIR = f"{UKB_BASE}/haploblocks"

PROJECT_BASE = "/remote/home/jmkim96/projects/eofusion"
ID_DIR = f"{PROJECT_BASE}/usedata/ids"
META_DIR = f"{PROJECT_BASE}/usedata/snp_meta"

os.makedirs(ID_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)

# =============================================
# Step 1: Train/Valid/Test Split
# =============================================
print("=" * 50)
print("Step 1: Train/Valid/Test Split")
print("=" * 50)

fam_path = f"{QC_DIR}/ukb_chr1_qc.fam"
sample_ids = []
with open(fam_path) as f:
    for line in f:
        parts = line.strip().split()
        sample_ids.append(parts[1])  # IID

n = len(sample_ids)
sample_ids = np.array(sample_ids)

rng = np.random.RandomState(42)
indices = np.arange(n)
rng.shuffle(indices)

n_train = int(n * 0.7)
n_valid = int(n * 0.15)
n_test = n - n_train - n_valid

train_idx = np.sort(indices[:n_train])
valid_idx = np.sort(indices[n_train:n_train + n_valid])
test_idx = np.sort(indices[n_train + n_valid:])

# Save indices
np.save(f"{ID_DIR}/train_indices.npy", train_idx)
np.save(f"{ID_DIR}/valid_indices.npy", valid_idx)
np.save(f"{ID_DIR}/test_indices.npy", test_idx)

# Save sample IDs
np.save(f"{ID_DIR}/all_sample_ids.npy", sample_ids)
np.save(f"{ID_DIR}/train_sample_ids.npy", sample_ids[train_idx])
np.save(f"{ID_DIR}/valid_sample_ids.npy", sample_ids[valid_idx])
np.save(f"{ID_DIR}/test_sample_ids.npy", sample_ids[test_idx])

print(f"Total samples: {n}")
print(f"Train: {len(train_idx)}")
print(f"Valid: {len(valid_idx)}")
print(f"Test:  {len(test_idx)}")
print(f"Saved to: {ID_DIR}/")

# =============================================
# Step 2: Haplotype Metadata
# =============================================
print()
print("=" * 50)
print("Step 2: Haplotype Metadata")
print("=" * 50)

haplotype_ids = []       # haplotype index within each chromosome (resets per chr)
snp_indices_in_hap = []
snp_rsids_ordered = []
chr_ids = []             # which chromosome each SNP belongs to
hap_counts_per_chr = []  # number of haplotype groups per chromosome

for chr_no in range(1, 23):
    current_hap_id = 0   # reset per chromosome
    bim_path = f"{QC_DIR}/ukb_chr{chr_no}_qc.bim"
    bim_snps = []
    with open(bim_path) as f:
        for line in f:
            parts = line.strip().split('\t')
            bim_snps.append(parts[1])

    rsid_to_idx = {rsid: i for i, rsid in enumerate(bim_snps)}

    block_path = f"{BLOCK_DIR}/haploblock_chr{chr_no}.blocks.det"
    blocks = []
    with open(block_path) as f:
        next(f)
        for line in f:
            parts = line.strip().split()
            block_rsids = parts[5].split('|')
            valid = [r for r in block_rsids if r in rsid_to_idx]
            if valid:
                valid.sort(key=lambda r: rsid_to_idx[r])
                min_idx = rsid_to_idx[valid[0]]
                blocks.append((min_idx, valid))

    snps_in_blocks = set()
    for _, block_rsids in blocks:
        for r in block_rsids:
            snps_in_blocks.add(r)

    blocks.sort(key=lambda x: x[0])
    block_by_first_idx = {b[0]: b[1] for b in blocks}
    block_starts = set(b[0] for b in blocks)

    i = 0
    while i < len(bim_snps):
        rsid = bim_snps[i]
        if i in block_starts:
            block_rsids = block_by_first_idx[i]
            for j, r in enumerate(block_rsids):
                haplotype_ids.append(current_hap_id)
                snp_indices_in_hap.append(j)
                snp_rsids_ordered.append(r)
                chr_ids.append(chr_no)
            current_hap_id += 1
            i += 1
        else:
            if rsid not in snps_in_blocks:
                haplotype_ids.append(current_hap_id)
                snp_indices_in_hap.append(0)
                snp_rsids_ordered.append(rsid)
                chr_ids.append(chr_no)
                current_hap_id += 1
            i += 1

    hap_counts_per_chr.append(current_hap_id)
    print(f"  chr{chr_no}: {len(bim_snps)} SNPs, {len(blocks)} blocks, {current_hap_id} hap groups")

haplotype_ids = np.array(haplotype_ids, dtype=np.int32)
snp_indices_in_hap = np.array(snp_indices_in_hap, dtype=np.int32)
chr_ids = np.array(chr_ids, dtype=np.int8)
hap_counts_per_chr = np.array(hap_counts_per_chr, dtype=np.int32)

# Save
np.save(f"{META_DIR}/haplotype_ids.npy", haplotype_ids)
np.save(f"{META_DIR}/snp_index_in_haplotype.npy", snp_indices_in_hap)
np.save(f"{META_DIR}/chr_ids.npy", chr_ids)
np.save(f"{META_DIR}/hap_counts_per_chr.npy", hap_counts_per_chr)

with open(f"{META_DIR}/snp_rsids_ordered.txt", 'w') as f:
    for r in snp_rsids_ordered:
        f.write(r + '\n')

print(f"\nTotal SNPs: {len(haplotype_ids)}")
print(f"Total haplotype groups (sum over chr): {hap_counts_per_chr.sum()}")
print(f"Max haplotype index per chr: {hap_counts_per_chr.max() - 1}")
# Per-chromosome (chr, hap) pair determines a unique block; count sizes via pair encoding
_pair = chr_ids.astype(np.int64) * (hap_counts_per_chr.max() + 1) + haplotype_ids.astype(np.int64)
_, sizes = np.unique(_pair, return_counts=True)
print(f"Singletons: {(sizes == 1).sum()}")
print(f"Max block size: {sizes.max()}")
print(f"Saved to: {META_DIR}/")

# =============================================
# Summary
# =============================================
print()
print("=" * 50)
print("Summary")
print("=" * 50)
print(f"IDs:      {ID_DIR}/")
print(f"  train_indices.npy, valid_indices.npy, test_indices.npy")
print(f"  all_sample_ids.npy, train/valid/test_sample_ids.npy")
print(f"Metadata: {META_DIR}/")
print(f"  haplotype_ids.npy (per-chr, resets to 0 each chromosome)")
print(f"  snp_index_in_haplotype.npy, chr_ids.npy")
print(f"  hap_counts_per_chr.npy, snp_rsids_ordered.txt")
print(f"Genotype: read from {QC_DIR}/ukb_chr{{1..22}}_qc.bed at training time")