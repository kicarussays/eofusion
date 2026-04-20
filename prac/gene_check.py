"""
CPIC 가이드라인에 포함된 유전자 중 현재 UKB SNP 데이터에서
몇 개의 SNP가 확인 가능한지 점검한다.

- .bim 파일(GRCh37)을 직접 파싱하여 {chr, bp} 목록을 구성
- Ensembl GRCh37 REST API로 유전자별 좌표(chr, start, end) 조회
- 각 유전자 구간에 몇 개의 SNP가 들어오는지 집계

셀 단위 실행 (VS Code / Jupyter Interactive: # %%)
"""

# %% [1] Imports & paths
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

UKB_QC_DIR = Path("/remote/home/jmkim96/data/ukb/snps_qc")
META_DIR   = Path("/remote/home/jmkim96/projects/eofusion/usedata/snp_meta")
OUT_DIR    = Path("/remote/home/jmkim96/projects/eofusion/usedata/gene_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ENSEMBL_GRCH37 = "https://grch37.rest.ensembl.org"
HEADERS = {"Content-Type": "application/json"}


# %% [2] CPIC 가이드라인 유전자 목록 (29개 가이드라인의 유전자 유니온)
CPIC_GENES = sorted({
    # CFTR
    "CFTR",
    # CYP family
    "CYP2B6", "CYP2C19", "CYP2C9", "CYP2C8", "CYP2D6",
    "CYP3A4", "CYP3A5", "CYP4F2",
    # Warfarin
    "VKORC1",
    # HLA
    "HLA-A", "HLA-B",
    # Beta-blocker
    "ADRA2C", "ADRB1", "ADRB2", "GRK4", "GRK5",
    # Antidepressants
    "HTR2A", "SLC6A4",
    # Opioids
    "COMT", "OPRM1",
    # Others
    "DPYD", "G6PD", "NAT2", "IFNL3",
    "RYR1", "CACNA1S",
    "ABCG2", "HMGCR", "SLCO1B1",
    "MT-RNR1",   # 미토콘드리아 — autosomal chip에서는 커버 X
    "TPMT", "NUDT15",
    "UGT1A1",
})
print(f"Total CPIC genes: {len(CPIC_GENES)}")


# %% [3] Ensembl GRCh37 REST로 유전자 좌표 조회
def fetch_gene_region(symbol: str, species: str = "homo_sapiens") -> dict | None:
    url = f"{ENSEMBL_GRCH37}/lookup/symbol/{species}/{symbol}?expand=0"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
    except Exception as e:
        return {"error": f"request failed: {e}"}
    if r.status_code != 200:
        return {"error": f"HTTP {r.status_code}: {r.text[:160]}"}
    d = r.json()
    return {
        "gene":        symbol,
        "chr":         str(d.get("seq_region_name")),
        "start":       int(d.get("start")),
        "end":         int(d.get("end")),
        "strand":      int(d.get("strand", 0)),
        "ensg":        d.get("id"),
        "biotype":     d.get("biotype"),
        "description": d.get("description"),
    }


cache_path = OUT_DIR / "gene_regions_grch37.json"
if cache_path.exists():
    with open(cache_path) as f:
        gene_regions = json.load(f)
    print(f"Loaded cached gene regions: {len(gene_regions)}")
else:
    gene_regions = {}
    for g in CPIC_GENES:
        info = fetch_gene_region(g)
        gene_regions[g] = info
        print(f"  {g:10s} -> {info}")
        time.sleep(0.15)   # public endpoint 부하 고려
    with open(cache_path, "w") as f:
        json.dump(gene_regions, f, indent=2)
    print(f"Saved: {cache_path}")


# %% [4] Ensembl 응답을 표 형태로 정리
def _row(symbol, info):
    if info is None or "error" in info:
        return {"gene": symbol, "chr": None, "start": None, "end": None,
                "strand": None, "ensg": None,
                "error": info.get("error") if info else "None"}
    return {"gene": symbol,
            **{k: info[k] for k in ("chr", "start", "end", "strand", "ensg")},
            "error": None}

regions_df = pd.DataFrame([_row(g, gene_regions.get(g)) for g in CPIC_GENES])
print(regions_df.to_string(index=False))


# %% [5] UKB .bim 로드 → (chr, bp, rsid)
def load_all_bim(qc_dir: Path) -> pd.DataFrame:
    frames = []
    for chr_no in range(1, 23):
        p = qc_dir / f"ukb_chr{chr_no}_qc.bim"
        df = pd.read_csv(
            p, sep="\t", header=None,
            names=["chr", "rsid", "cm", "bp", "a1", "a2"],
            dtype={"chr": str, "rsid": str, "bp": np.int64},
        )
        frames.append(df[["chr", "rsid", "bp"]])
    return pd.concat(frames, ignore_index=True)

bim_df = load_all_bim(UKB_QC_DIR)
print(f"Total SNPs in .bim: {len(bim_df):,}")
print(bim_df.head())
print("\nPer-chromosome counts:")
print(bim_df["chr"].value_counts().sort_index())


# %% [6] 유전자별 SNP 커버리지 집계
# - 매칭: 동일 염색체 내에서 start <= bp <= end
# - UKB는 autosomal 1~22만 보유 → HLA는 chr6, MT-RNR1은 chrMT(커버 X)
bim_by_chr = {c: g[["rsid", "bp"]].reset_index(drop=True)
              for c, g in bim_df.groupby("chr")}

rows = []
for g in CPIC_GENES:
    info = gene_regions.get(g)
    if info is None or "error" in info:
        rows.append({"gene": g, "chr": None, "start": None, "end": None,
                     "length": None, "n_snps": 0, "covered": False,
                     "note": info.get("error") if info else "missing"})
        continue

    chrom = info["chr"]
    sub   = bim_by_chr.get(chrom)
    if sub is None:
        rows.append({"gene": g, "chr": chrom,
                     "start": info["start"], "end": info["end"],
                     "length": info["end"] - info["start"] + 1,
                     "n_snps": 0, "covered": False,
                     "note": f"chr{chrom} not in UKB autosomal data"})
        continue

    mask = (sub["bp"] >= info["start"]) & (sub["bp"] <= info["end"])
    n    = int(mask.sum())
    rows.append({
        "gene":    g,
        "chr":     chrom,
        "start":   info["start"],
        "end":     info["end"],
        "length":  info["end"] - info["start"] + 1,
        "n_snps":  n,
        "covered": n > 0,
        "note":    "" if n > 0 else "no SNP in region",
    })

cov_df = pd.DataFrame(rows).sort_values(
    ["covered", "n_snps"], ascending=[False, False]
)
print(cov_df.to_string(index=False))

cov_path = OUT_DIR / "cpic_gene_coverage.tsv"
cov_df.to_csv(cov_path, sep="\t", index=False)
print(f"\nSaved: {cov_path}")


# %% [7] 요약
n_total   = len(cov_df)
n_covered = int(cov_df["covered"].sum())
print("=" * 50)
print(f"CPIC genes              : {n_total}")
print(f"Covered (>=1 SNP in bim): {n_covered}")
print(f"Not covered             : {n_total - n_covered}")
print("=" * 50)

print("\n[Not covered]")
print(cov_df[~cov_df["covered"]][["gene", "chr", "note"]].to_string(index=False))

print("\n[Top-10 most-covered]")
print(cov_df[cov_df["covered"]]
      .head(10)[["gene", "chr", "n_snps", "length"]]
      .to_string(index=False))


# %% [8] (옵션) 유전자별 rsID 덤프 — downstream task 용
per_gene_rsids = {}
for _, row in cov_df.iterrows():
    if not row["covered"]:
        continue
    chrom = row["chr"]
    sub = bim_by_chr[chrom]
    mask = (sub["bp"] >= row["start"]) & (sub["bp"] <= row["end"])
    per_gene_rsids[row["gene"]] = sub.loc[mask, "rsid"].tolist()

rsid_path = OUT_DIR / "cpic_gene_rsids.json"
with open(rsid_path, "w") as f:
    json.dump(per_gene_rsids, f, indent=2)
print(f"Saved per-gene rsIDs: {rsid_path}")
print(f"Genes with rsIDs: {len(per_gene_rsids)}")


# %% [9] CPIC 핵심 기능 variant rsID 목록 (star-allele tag / functional SNPs)
# 출처: CPIC Allele Definition Tables + PharmGKB clinical annotation.
# 목표: 유전자 region 기반 매핑과 별개로, "임상적으로 중요한 variant" 자체가
#       우리 UKB QC 데이터에 실제로 들어있는지 확인.
# TA-repeat/indel/CNV 등 chip으로 직접 측정 어려운 variant에는 # (*note) 주석.
CPIC_CORE_RSIDS: dict[str, list[tuple[str, str]]] = {
    # (rsid, star-allele or functional annotation)
    "CYP2C19": [
        ("rs4244285",  "*2  (splice defect, loss-of-function)"),
        ("rs4986893",  "*3  (premature stop)"),
        ("rs12248560", "*17 (increased function)"),
        ("rs28399504", "*4  (loss-of-function)"),
        ("rs41291556", "*8  (decreased)"),
    ],
    "CYP2D6": [
        ("rs3892097",  "*4  (splice defect, no function)"),
        ("rs1065852",  "*10 (decreased function)"),
        ("rs28371725", "*41 (decreased function)"),
        ("rs5030655",  "*6  (frameshift, no function)"),
        ("rs28371706", "*17 (decreased function)"),
        # *5 (gene deletion) / *xN (duplication)은 CNV → chip X
    ],
    "CYP2C9": [
        ("rs1799853",  "*2  (decreased function)"),
        ("rs1057910",  "*3  (decreased function)"),
        ("rs28371686", "*5  (decreased function)"),
        ("rs7900194",  "*8  (decreased function)"),
        ("rs28371685", "*11 (decreased function)"),
    ],
    "CYP2B6": [
        ("rs3745274",  "*6  tag (Q172H)"),
        ("rs2279343",  "*6  tag (K262R)"),
        ("rs28399499", "*18 (African, decreased)"),
    ],
    "CYP2C8": [
        ("rs11572103", "*2"),
        ("rs10509681", "*3 tag"),
        ("rs11572080", "*3 tag"),
    ],
    "CYP3A5": [
        ("rs776746",   "*3  (splice, loss-of-function)"),
        ("rs10264272", "*6"),
        ("rs41303343", "*7"),
    ],
    "CYP3A4": [
        ("rs35599367", "*22 (decreased)"),
    ],
    "CYP4F2": [
        ("rs2108622",  "*3  (V433M, warfarin dose)"),
    ],
    "VKORC1": [
        ("rs9923231",  "-1639G>A (warfarin sensitivity)"),
        ("rs7294",     "3730G>A"),
    ],
    "DPYD": [
        ("rs3918290",  "*2A (splice, no function)"),
        ("rs55886062", "*13 (I560S, no function)"),
        ("rs67376798", "D949V (decreased)"),
        ("rs75017182", "HapB3 tag"),
    ],
    "TPMT": [
        ("rs1800462",  "*2"),
        ("rs1800460",  "*3A/*3B"),
        ("rs1142345",  "*3A/*3C"),
    ],
    "NUDT15": [
        ("rs116855232", "*3 (R139C, loss-of-function)"),
        ("rs746071566", "*2"),
    ],
    "SLCO1B1": [
        ("rs4149056",  "*5  (V174A, decreased transport — statin myopathy)"),
        ("rs2306283",  "*1B"),
    ],
    "ABCG2": [
        ("rs2231142",  "Q141K (decreased function)"),
    ],
    "UGT1A1": [
        ("rs8175347",  "*28 (TA repeat — chip 측정 어려움)"),
        ("rs4148323",  "*6  (G71R, Asian)"),
    ],
    "NAT2": [
        ("rs1801280",  "*5  (slow)"),
        ("rs1799930",  "*6  (slow)"),
        ("rs1799931",  "*7  (slow)"),
        ("rs1801279",  "*14 (slow)"),
    ],
    "G6PD": [
        ("rs1050828",  "A-  (202G>A, deficient)"),
        ("rs1050829",  "A   (376A>G)"),
        ("rs5030868",  "Mediterranean"),
    ],
    "IFNL3": [
        ("rs12979860", "HCV treatment response"),
        ("rs8099917",  "HCV treatment response"),
    ],
    "HLA-B": [
        ("rs2395029",  "*57:01 tag (abacavir hypersensitivity)"),
        ("rs9263726",  "*58:01 tag (allopurinol SCAR)"),
        ("rs144012689", "*15:02 tag (carbamazepine SJS/TEN)"),
    ],
    "HLA-A": [
        ("rs1633021",  "*31:01 tag (carbamazepine)"),
    ],
    "OPRM1": [
        ("rs1799971",  "A118G (N40D)"),
    ],
    "COMT": [
        ("rs4680",     "Val158Met"),
    ],
    "HTR2A": [
        ("rs7997012",  "antidepressant response"),
        ("rs6313",     "T102C"),
    ],
    "SLC6A4": [
        ("rs25531",    "5-HTTLPR tag"),
    ],
    "ADRB1": [
        ("rs1801253",  "Arg389Gly"),
        ("rs1801252",  "Ser49Gly"),
    ],
    "ADRB2": [
        ("rs1042713",  "Arg16Gly"),
        ("rs1042714",  "Gln27Glu"),
    ],
    "CFTR": [
        ("rs75527207", "G551D (ivacaftor responsive)"),
    ],
    # RYR1/CACNA1S는 rare variant 다수 → 대표 한두 개만
    "RYR1": [
        ("rs118192178", "R614C (MH susceptibility)"),
    ],
}

# 모든 rsID를 평탄화 → .bim rsID set과 교집합 확인
rsid_set = set(bim_df["rsid"].tolist())
print(f".bim rsID set size: {len(rsid_set):,}")

func_rows = []
for gene, variants in CPIC_CORE_RSIDS.items():
    for rsid, ann in variants:
        func_rows.append({
            "gene": gene,
            "rsid": rsid,
            "annotation": ann,
            "in_bim": rsid in rsid_set,
        })

func_df = pd.DataFrame(func_rows)
print(f"\nCPIC core variants checked: {len(func_df)}")
print(f"Present in UKB QC data    : {int(func_df['in_bim'].sum())}")
print(f"Absent                    : {int((~func_df['in_bim']).sum())}")

print("\n[Per-gene presence]")
presence = (
    func_df.groupby("gene")["in_bim"]
    .agg(n_present="sum", n_total="count")
    .assign(rate=lambda x: x["n_present"] / x["n_total"])
    .sort_values(["rate", "n_present"], ascending=[False, False])
)
print(presence.to_string())

func_path = OUT_DIR / "cpic_core_variants_check.tsv"
func_df.to_csv(func_path, sep="\t", index=False)
print(f"\nSaved: {func_path}")

print("\n[MISSING core variants — 우선순위 높은 누락]")
print(func_df[~func_df["in_bim"]].to_string(index=False))


# %% [10] Flanking ±N kb 재계산
# 이유: promoter/enhancer/3'UTR SNP이 유전자 body 밖 수 kb에 있을 수 있음.
# N=20kb가 관례적. ADRA2C/ADRB1 같은 0-covered 유전자가 살아나는지 확인.
def coverage_with_flanking(flank_bp: int) -> pd.DataFrame:
    rows = []
    for g in CPIC_GENES:
        info = gene_regions.get(g)
        if info is None or "error" in info:
            rows.append({"gene": g, "chr": None, "n_snps": 0, "covered": False})
            continue
        chrom = info["chr"]
        sub = bim_by_chr.get(chrom)
        if sub is None:
            rows.append({"gene": g, "chr": chrom, "n_snps": 0, "covered": False})
            continue
        lo = max(1, info["start"] - flank_bp)
        hi = info["end"] + flank_bp
        mask = (sub["bp"] >= lo) & (sub["bp"] <= hi)
        n = int(mask.sum())
        rows.append({"gene": g, "chr": chrom, "n_snps": n, "covered": n > 0})
    return pd.DataFrame(rows)

flank_kb_list = [0, 5, 20, 50]
flank_summary = {}
for kb in flank_kb_list:
    df_k = coverage_with_flanking(kb * 1_000)
    flank_summary[kb] = df_k.set_index("gene")["n_snps"]

flank_df = pd.DataFrame(flank_summary)
flank_df.columns = [f"+/-{kb}kb" for kb in flank_kb_list]
flank_df["covered_0kb"]  = flank_df["+/-0kb"]  > 0
flank_df["covered_20kb"] = flank_df["+/-20kb"] > 0
flank_df["gained_by_20kb"] = (~flank_df["covered_0kb"]) & flank_df["covered_20kb"]

print("Flanking analysis (SNP counts):")
print(flank_df.sort_values("+/-20kb", ascending=False).to_string())

gained = flank_df[flank_df["gained_by_20kb"]].index.tolist()
print(f"\n±20kb 추가로 covered 된 유전자: {gained}")
flank_df.to_csv(OUT_DIR / "cpic_gene_flanking.tsv", sep="\t")


# %% [11] Haploblock 메타데이터 로드 + 전역 index 매핑
# snp_rsids_ordered.txt 의 i번째 rsID ↔ (chr_ids[i], haplotype_ids[i], snp_pos[i])
# (haplotype_ids는 chromosome 내부에서 reset 되므로 chr+hap 조합이 고유 block ID)
rsids_ordered = np.array(
    [r.strip() for r in open(META_DIR / "snp_rsids_ordered.txt")]
)
hap_ids       = np.load(META_DIR / "haplotype_ids.npy")
snp_pos_ids   = np.load(META_DIR / "snp_index_in_haplotype.npy")
chr_ids       = np.load(META_DIR / "chr_ids.npy")
assert len(rsids_ordered) == len(hap_ids) == len(chr_ids)

# rsid -> global_index 역매핑
rsid_to_gidx = {r: i for i, r in enumerate(rsids_ordered)}

# block_key = (chr, hap_id) → 고유 haploblock
def block_key(i: int) -> tuple[int, int]:
    return int(chr_ids[i]), int(hap_ids[i])

print(f"Total SNPs in meta: {len(rsids_ordered):,}")
print(f"Unique haploblocks: "
      f"{len(set((int(c), int(h)) for c, h in zip(chr_ids, hap_ids))):,}")


# %% [12] 유전자별 — 해당 유전자 SNP들이 몇 개의 haploblock에 분산되어 있는가
# per_gene_rsids 는 [8]에서 region-based 로 구한 것. 이걸 block로 변환.
gene_block_map: dict[str, list[tuple[int, int]]] = {}
gene_block_detail = []

for gene, rsids in per_gene_rsids.items():
    blocks = []
    for r in rsids:
        gi = rsid_to_gidx.get(r)
        if gi is None:
            continue   # 메타데이터에 없는 rsID (거의 없어야 함)
        blocks.append(block_key(gi))

    unique_blocks = sorted(set(blocks))
    gene_block_map[gene] = unique_blocks
    gene_block_detail.append({
        "gene":        gene,
        "n_snps":      len(rsids),
        "n_blocks":    len(unique_blocks),
        "mean_per_block": len(rsids) / max(1, len(unique_blocks)),
        "singletons":  sum(1 for b in unique_blocks
                           if blocks.count(b) == 1),
    })

gene_block_df = pd.DataFrame(gene_block_detail).sort_values(
    "n_snps", ascending=False
)
print("Gene → haploblock 분산 요약:")
print(gene_block_df.to_string(index=False))
gene_block_df.to_csv(OUT_DIR / "gene_haploblock_summary.tsv",
                     sep="\t", index=False)


# %% [13] Block 공유 — 같은 haploblock 내에 두 개 이상의 pharmacogene이 공존하는가
# chr10의 CYP2C19-CYP2C9-CYP2C8 cluster 가 한 block으로 묶였을지가 핵심 관심.
block_to_genes: dict[tuple[int, int], set[str]] = {}
for gene, blocks in gene_block_map.items():
    for b in blocks:
        block_to_genes.setdefault(b, set()).add(gene)

shared_blocks = [(b, gs) for b, gs in block_to_genes.items() if len(gs) >= 2]
print(f"Blocks shared by 2+ CPIC genes: {len(shared_blocks)}")

if shared_blocks:
    rows = []
    for (chrom, hid), genes in shared_blocks:
        # 해당 block 의 전체 SNP 개수 (block 크기)
        block_size = int(((chr_ids == chrom) & (hap_ids == hid)).sum())
        rows.append({
            "chr":        chrom,
            "hap_id":     hid,
            "block_size": block_size,
            "genes":      ",".join(sorted(genes)),
            "n_genes":    len(genes),
        })
    shared_df = pd.DataFrame(rows).sort_values(
        ["n_genes", "block_size"], ascending=[False, False]
    )
    print("\n[공유 block detail]")
    print(shared_df.to_string(index=False))
    shared_df.to_csv(OUT_DIR / "shared_haploblocks.tsv",
                     sep="\t", index=False)
else:
    print("(공유 block 없음)")


# %% [14] CYP2C cluster 전용 확대 분석 (chr10: CYP2C19-CYP2C9-CYP2C8)
cyp2c = ["CYP2C19", "CYP2C9", "CYP2C8"]
cyp2c_blocks = {g: set(gene_block_map.get(g, [])) for g in cyp2c}
for g in cyp2c:
    print(f"{g:10s} blocks ({len(cyp2c_blocks[g])}): "
          f"{sorted(cyp2c_blocks[g])[:10]}{'...' if len(cyp2c_blocks[g]) > 10 else ''}")

intersections = {
    f"{a}∩{b}": cyp2c_blocks[a] & cyp2c_blocks[b]
    for a, b in [("CYP2C19", "CYP2C9"),
                 ("CYP2C19", "CYP2C8"),
                 ("CYP2C9",  "CYP2C8")]
}
for k, v in intersections.items():
    print(f"{k}: {len(v)} shared block(s) {sorted(v)}")

all3 = cyp2c_blocks["CYP2C19"] & cyp2c_blocks["CYP2C9"] & cyp2c_blocks["CYP2C8"]
print(f"\nAll three share: {len(all3)} block(s) -> {sorted(all3)}")


# %% [15] 누락된 핵심 variant 의 GRCh37 좌표를 Ensembl 에서 조회
# Hypothesis C 검증: rsID는 merge/rename 되었을 수 있으나 position 은 안정적.
# Ensembl variation API 는 merged rsID 도 current_id + synonyms 로 해석해준다.
def fetch_variant_region(rsid: str) -> dict:
    url = f"{ENSEMBL_GRCH37}/variation/human/{rsid}?"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
    except Exception as e:
        return {"error": f"request failed: {e}"}
    if r.status_code != 200:
        return {"error": f"HTTP {r.status_code}: {r.text[:120]}"}
    d = r.json()
    mappings = d.get("mappings", [])
    # 주 염색체(1-22, X, Y, MT)만. alt contig/HLA haplotype 은 배제.
    primary = [m for m in mappings
               if str(m.get("seq_region_name", "")) in
               ({str(i) for i in range(1, 23)} | {"X", "Y", "MT"})]
    if not primary:
        return {"error": "no primary assembly mapping",
                "current_id": d.get("name"),
                "synonyms":   d.get("synonyms", [])}
    m = primary[0]
    return {
        "rsid_queried": rsid,
        "current_id":   d.get("name"),
        "synonyms":     d.get("synonyms", []),
        "chr":          str(m["seq_region_name"]),
        "bp":           int(m["start"]),
        "bp_end":       int(m.get("end", m["start"])),
        "alleles":      m.get("allele_string"),
    }

missing_rsids = func_df.loc[~func_df["in_bim"], "rsid"].tolist()
print(f"Missing core rsIDs to look up: {len(missing_rsids)}")

var_cache = OUT_DIR / "missing_variant_regions.json"
if var_cache.exists():
    with open(var_cache) as f:
        missing_coords = json.load(f)
    print(f"Loaded cached: {len(missing_coords)}")
else:
    missing_coords = {}
    for rs in missing_rsids:
        info = fetch_variant_region(rs)
        missing_coords[rs] = info
        print(f"  {rs:12s} -> "
              f"{info.get('chr')}:{info.get('bp')} "
              f"(current={info.get('current_id')}, "
              f"syn={info.get('synonyms')})"
              f"{'  ERR=' + info['error'] if 'error' in info else ''}")
        time.sleep(0.15)
    with open(var_cache, "w") as f:
        json.dump(missing_coords, f, indent=2)
    print(f"Saved: {var_cache}")


# %% [16] 좌표로 .bim 역탐색 — 같은 (chr, bp) 에 무엇이 저장되어 있는가?
# .bim 을 (chr, bp) → rsid 로 인덱싱
bim_by_pos: dict[tuple[str, int], list[str]] = {}
for chrom, rsid, bp in zip(bim_df["chr"], bim_df["rsid"], bim_df["bp"]):
    bim_by_pos.setdefault((str(chrom), int(bp)), []).append(str(rsid))

def find_at_pos(chrom: str, bp: int, window: int = 10):
    """exact → ±window bp 순서로 탐색. (hits, offset) 반환."""
    if (chrom, bp) in bim_by_pos:
        return bim_by_pos[(chrom, bp)], 0
    for d in range(1, window + 1):
        for dbp in (bp - d, bp + d):
            if (chrom, dbp) in bim_by_pos:
                return bim_by_pos[(chrom, dbp)], dbp - bp
    return [], None

rescue_rows = []
for rs in missing_rsids:
    gene = func_df.loc[func_df["rsid"] == rs, "gene"].iloc[0]
    ann  = func_df.loc[func_df["rsid"] == rs, "annotation"].iloc[0]
    info = missing_coords.get(rs, {})

    if "error" in info and "chr" not in info:
        rescue_rows.append({
            "gene": gene, "rsid": rs, "annotation": ann,
            "chr_exp": None, "bp_exp": None,
            "bim_rsid_at_pos": None, "offset": None,
            "synonym_match": None,
            "status": f"lookup_failed: {info['error']}",
        })
        continue

    chrom = info["chr"]
    bp    = info["bp"]
    syns  = set(info.get("synonyms") or [])
    current = info.get("current_id")

    hits, offset = find_at_pos(chrom, bp, window=10)

    if not hits:
        status = "truly absent (not on array / QC removed)"
        bim_rsid = None
        syn_match = False
    else:
        bim_rsid = ",".join(hits)
        # bim 에 저장된 id 중 어느 하나가 (a) current_id 이거나
        # (b) synonyms 에 포함되면 → 확실한 rescue
        syn_match = any((h == current) or (h in syns) for h in hits)
        if syn_match:
            status = ("RESCUED (exact bp, synonym match)" if offset == 0
                      else f"RESCUED (±{abs(offset)}bp, synonym match)")
        else:
            status = ("same position, different ID — MANUAL CHECK"
                      if offset == 0
                      else f"near position (±{abs(offset)}bp) — MANUAL CHECK")

    rescue_rows.append({
        "gene": gene, "rsid": rs, "annotation": ann,
        "chr_exp": chrom, "bp_exp": bp,
        "bim_rsid_at_pos": bim_rsid, "offset": offset,
        "synonym_match": syn_match,
        "status": status,
    })

rescue_df = pd.DataFrame(rescue_rows)
print(rescue_df.to_string(index=False))
rescue_df.to_csv(OUT_DIR / "missing_variants_rescue.tsv",
                 sep="\t", index=False)


# %% [17] 요약 — 진짜 absent vs rsID 이름만 다른 경우 분류
n_miss    = len(rescue_df)
n_rescued = int(rescue_df["synonym_match"].fillna(False).sum())
n_samepos = int((rescue_df["bim_rsid_at_pos"].notna()
                 & ~rescue_df["synonym_match"].fillna(False)).sum())
n_absent  = int(rescue_df["bim_rsid_at_pos"].isna().sum() - \
                rescue_df["status"].str.startswith("lookup_failed").sum())
n_err     = int(rescue_df["status"].str.startswith("lookup_failed").sum())

print("=" * 60)
print(f"Missing core variants            : {n_miss}")
print(f"  RESCUED (synonym match)        : {n_rescued}  ← bim 에 다른 이름으로 존재")
print(f"  same position, unrelated ID    : {n_samepos}  ← 수동 확인 필요 (alleles 비교)")
print(f"  truly absent                   : {n_absent}")
print(f"  ensembl lookup failed          : {n_err}")
print("=" * 60)

print("\n[RESCUED] — 이 rsID들은 실제로 데이터에 있으나 다른 이름으로 저장됨")
print(rescue_df[rescue_df["synonym_match"].fillna(False)][
    ["gene", "rsid", "bim_rsid_at_pos", "offset", "annotation"]
].to_string(index=False))

print("\n[Same position, unrelated ID] — allele 비교로 실제 동일 variant 인지 수동 검증")
print(rescue_df[
    rescue_df["bim_rsid_at_pos"].notna()
    & ~rescue_df["synonym_match"].fillna(False)
][["gene", "rsid", "chr_exp", "bp_exp", "bim_rsid_at_pos", "offset"]]
      .to_string(index=False))

print("\n[Per-gene rescue]")
g_sum = rescue_df.groupby("gene").agg(
    n_missing=("rsid", "count"),
    n_rescued=("synonym_match", lambda s: int(s.fillna(False).sum())),
    n_samepos_unrelated=("bim_rsid_at_pos",
                         lambda s: int(s.notna().sum())),
)
g_sum["n_samepos_unrelated"] = g_sum["n_samepos_unrelated"] - g_sum["n_rescued"]
g_sum["n_truly_absent"] = g_sum["n_missing"] - g_sum["n_rescued"] - g_sum["n_samepos_unrelated"]
print(g_sum.to_string())


# %% [18] 최종 통합 presence 표 — region/core/rescue 모두 합친 ground truth
# gene 단위로 "실제 다룰 수 있음"을 판정:
#   - region 기반으로 bim 내 SNP 존재 AND/OR
#   - core variant 가 (original rsID 또는 rescue 후) 존재
core_present_by_gene = (
    func_df.groupby("gene")["in_bim"].sum().astype(int).rename("core_orig")
)
rescued_by_gene = (
    rescue_df.assign(ok=rescue_df["synonym_match"].fillna(False))
    .groupby("gene")["ok"].sum().astype(int).rename("core_rescued")
)
core_total_by_gene = (
    func_df.groupby("gene")["rsid"].count().rename("core_total")
)

region_cov = cov_df.set_index("gene")["n_snps"].rename("region_snps")

final_df = (
    pd.concat([region_cov, core_total_by_gene, core_present_by_gene,
               rescued_by_gene], axis=1)
    .fillna(0).astype({"core_total": int, "core_orig": int,
                       "core_rescued": int, "region_snps": int})
)
final_df["core_effective"] = final_df["core_orig"] + final_df["core_rescued"]
final_df["usable"] = (final_df["region_snps"] > 0) | (final_df["core_effective"] > 0)
final_df = final_df.sort_values(
    ["usable", "core_effective", "region_snps"],
    ascending=[False, False, False],
)
print(final_df.to_string())
final_df.to_csv(OUT_DIR / "final_gene_usability.tsv", sep="\t")
print(f"\nSaved: {OUT_DIR / 'final_gene_usability.tsv'}")
