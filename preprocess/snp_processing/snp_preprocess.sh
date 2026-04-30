#!/bin/bash
# ============================================================================
# SNP QC and Haploblock Estimation Pipeline
# Project: EHR + Omics Foundation Model (SNP Embedding)
# Based on: Taş et al. (2024) "Computing LD aware genome embeddings using autoencoders"
# 
# Input:  UKBB genotype data (PLINK binary, per-chromosome)
#         - data/ukb/snps/ukb22418_c{1..22}_b0_v2.{bed,bim,fam}
#         - data/ukb/snps/ukb_sqc_v2.txt   (sample QC, 68 columns, no header)
#         - data/ukb/snps/ukb_snp_qc.txt    (SNP QC, with header)
#         - data/ukb/snps/ukb_rel.dat        (relatedness, not used in this step)
#
# Output: QC'd PLINK files + haploblock definitions
#         - data/ukb/snps_qc/ukb_chr{1..22}_qc.{bed,bim,fam}
#         - data/ukb/haploblocks/haploblock_chr{1..22}.blocks.det
#
# Requirements: plink (v1.9), plink2
# ============================================================================

set -euo pipefail

# --- Configuration ---
BASE_DIR="${HOME}/data/ukb"
RAW_DIR="${BASE_DIR}/snps"
QC_DIR="${BASE_DIR}/snps_qc"
BLOCK_DIR="${BASE_DIR}/haploblocks"

PLINK1="plink"       # plink v1.9 (needed for --blocks)
PLINK2="${HOME}/bin/plink2"  # plink v2.0

# Adjust these paths if your plink binaries are elsewhere
# PLINK1="${HOME}/bin/plink"
# PLINK2="${HOME}/bin/plink2"

# QC parameters
MAF_THRESHOLD=0.01
GENO_THRESHOLD=0.02   # max missing rate per SNP (paper used 0, relaxed for UKBB)

# Haploblock parameters (from Taş et al. 2024, Section 2.2)
BLOCKS_MAX_KB=10000
BLOCKS_MIN_MAF=0.01
BLOCKS_RECOMB_HIGHCI=0.7
BLOCKS_STRONG_HIGHCI=0.85
BLOCKS_STRONG_LOWCI=0.5001
BLOCKS_MEMORY=8000    # MB per process (for parallel execution)

echo "============================================"
echo "Step 1: Sample QC"
echo "============================================"

# ---------------------------------------------------------------------------
# Step 1-1: Identify samples failing QC from ukb_sqc_v2.txt
# 
# The sqc file has NO header and 68 columns, row-aligned with .fam files.
# Key columns (1-indexed):
#   Col 19: het.missing.outliers       (1 = exclude)
#   Col 20: putative.sex.chromosome.aneuploidy (1 = exclude)
#   Col 22: excluded.from.kinship.inference    (1 = exclude)
#
# We paste the fam and sqc files together. Since fam has 6 columns,
# sqc col 19 -> combined col 25, col 20 -> col 26, col 22 -> col 28.
# ---------------------------------------------------------------------------

FAM_FILE="${RAW_DIR}/ukb22418_c1_b0_v2.fam"
SQC_FILE="${RAW_DIR}/ukb_sqc_v2.txt"
SAMPLES_FAIL="${RAW_DIR}/samples_fail_qc.txt"

if [ ! -f "${SAMPLES_FAIL}" ]; then
    echo "Creating sample exclusion list..."
    paste "${FAM_FILE}" "${SQC_FILE}" | \
        awk '{if ($25!=0 || $26!=0 || $28!=0) print $1, $2}' \
        > "${SAMPLES_FAIL}"
    echo "Samples to exclude: $(wc -l < ${SAMPLES_FAIL})"
else
    echo "Sample exclusion list already exists: $(wc -l < ${SAMPLES_FAIL}) samples"
fi

echo ""
echo "============================================"
echo "Step 2: SNP QC"
echo "============================================"

# ---------------------------------------------------------------------------
# Step 2-1: Extract SNPs passing QC from ukb_snp_qc.txt
#
# The last column (in_Phasing_Input) = 1 means the SNP was used in phasing.
# We extract rs_id (col 1) for those SNPs.
# ---------------------------------------------------------------------------

SNP_QC_FILE="${RAW_DIR}/ukb_snp_qc.txt"
SNPS_PASS="${RAW_DIR}/snps_pass_qc.txt"

if [ ! -f "${SNPS_PASS}" ]; then
    echo "Creating SNP pass list from ukb_snp_qc.txt..."
    awk 'NR>1 && $NF==1 {print $1}' "${SNP_QC_FILE}" > "${SNPS_PASS}"
    echo "SNPs passing QC: $(wc -l < ${SNPS_PASS})"
else
    echo "SNP pass list already exists: $(wc -l < ${SNPS_PASS}) SNPs"
fi

echo ""
echo "============================================"
echo "Step 3: PLINK filtering (per chromosome)"
echo "============================================"

# ---------------------------------------------------------------------------
# Step 3: Apply filters using plink2
#   --remove: exclude QC-failed samples
#   --extract: keep only QC-passed SNPs
#   --maf 0.01: remove rare variants
#   --geno 0.02: remove SNPs with >2% missing rate
# ---------------------------------------------------------------------------

mkdir -p "${QC_DIR}"

for chr_no in {1..22}; do
    OUTPUT="${QC_DIR}/ukb_chr${chr_no}_qc"
    if [ -f "${OUTPUT}.bed" ]; then
        echo "chr${chr_no}: already done, skipping"
        continue
    fi
    echo "Processing chr${chr_no}..."
    ${PLINK2} --bfile "${RAW_DIR}/ukb22418_c${chr_no}_b0_v2" \
        --remove "${SAMPLES_FAIL}" \
        --extract "${SNPS_PASS}" \
        --maf ${MAF_THRESHOLD} \
        --geno ${GENO_THRESHOLD} \
        --make-bed \
        --out "${OUTPUT}" \
        --threads 4 \
        2>&1 | grep -E "variants remaining|variants removed|samples remaining"
done

# Print summary
echo ""
echo "--- QC Summary ---"
TOTAL_SNPS=0
for chr_no in {1..22}; do
    N=$(wc -l < "${QC_DIR}/ukb_chr${chr_no}_qc.bim")
    TOTAL_SNPS=$((TOTAL_SNPS + N))
    echo "chr${chr_no}: ${N} SNPs"
done
N_SAMPLES=$(wc -l < "${QC_DIR}/ukb_chr1_qc.fam")
echo "---"
echo "Total: ${TOTAL_SNPS} SNPs, ${N_SAMPLES} samples"

echo ""
echo "============================================"
echo "Step 4: Haploblock estimation (parallel)"
echo "============================================"

# ---------------------------------------------------------------------------
# Step 4: Estimate haplotype blocks using PLINK 1.9 --blocks
#
# Parameters adjusted from Haploview defaults to produce longer blocks
# (more SNPs per block = better compression by autoencoders).
#
# Note: --blocks requires plink v1.9 (not plink2)
# All 22 chromosomes run in parallel with & and wait.
# ---------------------------------------------------------------------------

mkdir -p "${BLOCK_DIR}"

for chr_no in {1..22}; do
    OUTPUT="${BLOCK_DIR}/haploblock_chr${chr_no}"
    if [ -f "${OUTPUT}.blocks.det" ]; then
        echo "chr${chr_no}: already done, skipping"
        continue
    fi
    ${PLINK1} --bfile "${QC_DIR}/ukb_chr${chr_no}_qc" \
        --blocks no-pheno-req \
        --blocks-max-kb ${BLOCKS_MAX_KB} \
        --blocks-min-maf ${BLOCKS_MIN_MAF} \
        --blocks-recomb-highci ${BLOCKS_RECOMB_HIGHCI} \
        --blocks-strong-highci ${BLOCKS_STRONG_HIGHCI} \
        --blocks-strong-lowci ${BLOCKS_STRONG_LOWCI} \
        --chr ${chr_no} \
        --memory ${BLOCKS_MEMORY} \
        --out "${OUTPUT}" &
done
wait
echo "All chromosomes done."

# Print summary
echo ""
echo "--- Haploblock Summary ---"
TOTAL_BLOCKS=0
TOTAL_SNPS_IN_BLOCKS=0
for chr_no in {1..22}; do
    N=$(awk 'NR>1' "${BLOCK_DIR}/haploblock_chr${chr_no}.blocks.det" | wc -l)
    S=$(awk 'NR>1 {sum+=$5} END{print sum}' "${BLOCK_DIR}/haploblock_chr${chr_no}.blocks.det")
    TOTAL_BLOCKS=$((TOTAL_BLOCKS + N))
    TOTAL_SNPS_IN_BLOCKS=$((TOTAL_SNPS_IN_BLOCKS + S))
    echo "chr${chr_no}: ${N} blocks, ${S} SNPs in blocks"
done
echo "---"
echo "Total: ${TOTAL_BLOCKS} blocks, ${TOTAL_SNPS_IN_BLOCKS} SNPs in blocks"
echo "Singleton SNPs (not in any block): $((TOTAL_SNPS - TOTAL_SNPS_IN_BLOCKS))"

echo ""
echo "============================================"
echo "Pipeline complete!"
echo "============================================"
echo ""
echo "Next step: Train per-haploblock autoencoders"
echo "  - QC'd data: ${QC_DIR}/ukb_chr{1..22}_qc.{bed,bim,fam}"
echo "  - Haploblocks: ${BLOCK_DIR}/haploblock_chr{1..22}.blocks.det"
echo "  - Singleton SNPs will be passed through as-is (bottleneck=1)"