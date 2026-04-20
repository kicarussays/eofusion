# %%
# SNPBertForMLM forward-pass smoke test
# ---------------------------------------------------------------
# Wires the real dataset → DataLoader → model, runs one training-style
# forward + backward, and checks output shapes, loss finiteness, and
# that gradients reach both the embedding tables and the MLM head.

import os
# Must be set BEFORE `import torch` — otherwise PyTorch creates a CUDA context
# on cuda:0 during initialization and that GPU ends up with a few hundred MB
# of residual allocation even when you later move tensors to cuda:2.
# PCI_BUS_ID makes torch's device ordering match `nvidia-smi`'s numbering
# (default FASTEST_FIRST can reorder devices).
os.environ["CUDA_DEVICE_ORDER"]   = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path("/remote/home/jmkim96/projects/eofusion")
sys.path.insert(0, str(PROJECT_DIR / "codes"))

from dataset.snp_dataset import (
    SNPBertDataset,
    build_dataloader,
    CLS_TOKEN,
    MASK_TOKEN,
)
from model.snp_bert import SNPBertConfig, SNPBertForMLM

# %%
# Paths & metadata

GENO_PATH = PROJECT_DIR / "usedata" / "snp_geno" / "genotype_all.dat"
META_DIR  = PROJECT_DIR / "usedata" / "snp_meta"
ID_DIR    = PROJECT_DIR / "usedata" / "ids"

N_SAMPLES  = 486_748
N_SNPS     = 583_854
CHUNK_SIZE = 8_192
SEQ_LEN    = CHUNK_SIZE + 1

haplotype_ids     = np.load(META_DIR / "haplotype_ids.npy")
snp_pos_ids       = np.load(META_DIR / "snp_index_in_haplotype.npy")
chr_ids           = np.load(META_DIR / "chr_ids.npy")
hap_counts_per_chr = np.load(META_DIR / "hap_counts_per_chr.npy")
train_indices     = np.load(ID_DIR / "train_indices.npy")

print(f"haplotype_ids  : shape={haplotype_ids.shape}  range=[{haplotype_ids.min()}, {haplotype_ids.max()}]")
print(f"snp_pos_ids    : shape={snp_pos_ids.shape}    max={snp_pos_ids.max()}")
print(f"chr_ids        : shape={chr_ids.shape}        range=[{chr_ids.min()}, {chr_ids.max()}]")
print(f"hap_counts/chr : {hap_counts_per_chr.tolist()}  sum={hap_counts_per_chr.sum()}")

# %%
# Dataset + DataLoader

BATCH_SIZE  = 4
NUM_WORKERS = 2

ds = SNPBertDataset(
    geno_path      = str(GENO_PATH),
    geno_shape     = (N_SAMPLES, N_SNPS),
    sample_indices = train_indices,
    haplotype_ids  = haplotype_ids,
    snp_pos_ids    = snp_pos_ids,
    chr_ids        = chr_ids,
    chunk_size     = CHUNK_SIZE,
    mask_prob      = 0.30,
    seed           = 42,
)
loader = build_dataloader(
    ds,
    batch_size  = BATCH_SIZE,
    shuffle     = True,
    num_workers = NUM_WORKERS,
    pin_memory  = torch.cuda.is_available(),
)

# %%
# Model — set embedding table sizes from the loaded metadata so the
# config stays in sync with whatever preprocessing just produced.

config = SNPBertConfig(
    num_haplotype_groups = int(hap_counts_per_chr.max()),             # per-chr max + 0
    max_snp_pos_in_hap   = int(snp_pos_ids.max()) + 1,
    num_chromosomes      = int(chr_ids.max()) + 1,                    # 0 reserved for [CLS]
    chunk_size           = CHUNK_SIZE,
    total_snps           = N_SNPS,
)
print(f"config.num_haplotype_groups = {config.num_haplotype_groups}")
print(f"config.max_snp_pos_in_hap   = {config.max_snp_pos_in_hap}")
print(f"config.num_chromosomes      = {config.num_chromosomes}")

device = torch.device("cuda:0")   # maps to physical GPU 2 via CUDA_VISIBLE_DEVICES
model  = SNPBertForMLM(config).to(device)
print(f"device      = {device}")
print(f"total params     : {model.num_parameters()/1e6:.2f}M")
print(f"trainable params : {model.num_trainable_parameters()/1e6:.2f}M")

# %%
# One forward + backward pass

batch = next(iter(loader))
input_ids     = batch["input_ids"].to(device)
haplotype_b   = batch["haplotype_ids"].to(device)
snp_pos_b     = batch["snp_pos_ids"].to(device)
chr_b         = batch["chr_ids"].to(device)
labels        = batch["labels"].to(device)

# Sanity on input ranges vs embedding sizes (would otherwise trigger CUDA asserts)
assert int(haplotype_b.max()) < config.num_haplotype_groups, \
    f"hap id {int(haplotype_b.max())} >= table size {config.num_haplotype_groups}"
assert int(snp_pos_b.max())   < config.max_snp_pos_in_hap
assert int(chr_b.max())       < config.num_chromosomes

model.train()
t0 = time.time()
out = model(
    input_ids     = input_ids,
    haplotype_ids = haplotype_b,
    snp_pos_ids   = snp_pos_b,
    chr_ids       = chr_b,
    labels        = labels,
)
fwd_dt = time.time() - t0

logits = out["logits"]
hidden = out["hidden_states"]
loss   = out["loss"]

print(f"forward time     : {fwd_dt:.3f}s")
print(f"logits           : shape={tuple(logits.shape)}  dtype={logits.dtype}  "
      f"(expect {(BATCH_SIZE, SEQ_LEN, 4)})")
print(f"hidden_states    : shape={tuple(hidden.shape)}  (expect {(BATCH_SIZE, SEQ_LEN, config.hidden_size)})")
print(f"loss             : {loss.item():.4f}  (random init ≈ ln(4) = {np.log(4):.4f})")

assert logits.shape == (BATCH_SIZE, SEQ_LEN, 4)
assert hidden.shape == (BATCH_SIZE, SEQ_LEN, config.hidden_size)
assert torch.isfinite(loss), "loss is not finite"

# %%
# Backward + gradient reach check

t0 = time.time()
loss.backward()
bwd_dt = time.time() - t0
print(f"backward time    : {bwd_dt:.3f}s")

def _grad_norm(p):
    return float(p.grad.detach().norm()) if p.grad is not None else None

checks = {
    "token_embeddings"     : model.bert.embeddings.token_embeddings.weight,
    "haplotype_embeddings" : model.bert.embeddings.haplotype_embeddings.weight,
    "snp_pos_embeddings"   : model.bert.embeddings.snp_pos_embeddings.weight,
    "chr_embeddings"       : model.bert.embeddings.chr_embeddings.weight,
    "mlm_head.decoder"     : model.mlm_head.decoder.weight,
}
for name, p in checks.items():
    g = _grad_norm(p)
    print(f"  grad norm [{name:22s}] = {g}")
    assert g is not None and np.isfinite(g), f"{name} has no / non-finite grad"

# %%
# Chunk-representation ([CLS] hidden) smoke check — inference path

model.eval()
with torch.no_grad():
    rep = model.bert.get_chunk_representation(
        input_ids, haplotype_b, snp_pos_b, chr_b,
    )
print(f"chunk rep        : shape={tuple(rep.shape)}  (expect {(BATCH_SIZE, config.hidden_size)})")
assert rep.shape == (BATCH_SIZE, config.hidden_size)
print("all checks passed.")

# %%
