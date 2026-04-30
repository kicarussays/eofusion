"""
SNP BERT Inference — generate per-patient (n_chunks_per_patient × 768)
sub-representations from a pretrained MLM checkpoint.

Chunking
--------
For each chromosome 1..22, SNPs are split into ⌈n_snps_chr / chunk_size⌉
chunks of EXACTLY `chunk_size` SNPs. Chunks are evenly spaced so consecutive
chunks overlap by a constant amount and the union covers every SNP of the
chromosome — no padding. With the project's SNP layout (583,854 SNPs, chunk
size 8,192), this yields 82 chunks per patient.

NOTE — this diverges from the chunking described in `model/snp_bert.py`
(`num_chunks_per_patient = 72`, "tile non-overlapping, last chunk padded").
That field/docstring describes an earlier whole-genome tiling scheme; the
sub-representation pipeline implemented here is intentionally chromosome-
aware and overlap-based (82 chunks, no padding). The model itself doesn't
read `num_chunks_per_patient` at forward time, so the divergence is purely
documentation — the model is reused as-is, only the chunk plan changes.

Each chunk's [CLS] hidden state from `SNPBertModel` is the sub-representation,
giving an (82, 768) array per patient.

Usage
-----
Single GPU:
    python train/inference_snp_bert.py ckpt=/path/to/best.pt splits=train,valid

Multi-GPU (torchrun):
    torchrun --nproc_per_node=4 train/inference_snp_bert.py \
        ckpt=/path/to/best.pt splits=train,valid

Outputs (per split, under `output_dir`):
    {split}_representations.dat   raw memmap of shape (N, n_chunks, 768)
                                  with dtype = save_dtype (default fp16).
    {split}_representations.json  metadata sidecar — shape, dtype, split.
    {split}_sample_ids.npy        original patient IDs aligned with axis 0.
    chunk_plan.npy                (n_chunks, chunk_size) absolute SNP indices
                                  used for each chunk (shared across splits).
    chunk_chr.npy                 (n_chunks,) chromosome label for each chunk.

Reading the output:
    import json, numpy as np
    meta = json.load(open(f"{out}/train_representations.json"))
    rep  = np.memmap(f"{out}/train_representations.dat",
                     mode="r", dtype=np.dtype(meta["dtype"]),
                     shape=tuple(meta["shape"]))   # (N, 82, 768)
"""

import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
if "LOCAL_RANK" not in os.environ and "RANK" not in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")

import sys
import json
import time
import logging
from dataclasses import dataclass, asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.snp_bert import SNPBertConfig, SNPBertForMLM
from dataset.snp_dataset import SNPBertChrInferenceDataset


# ============================================================
# Config
# ============================================================

@dataclass
class InferConfig:
    # --- Paths ---
    project_dir: str = "/remote/home/jmkim96/projects/eofusion"
    geno_path: str   = "/remote/home/jmkim96/projects/eofusion/usedata/snp_geno/genotype_all.dat"
    ckpt: str        = "/remote/home/jmkim96/projects/eofusion/results/snp_rep/best.pt"
    output_dir: str  = "/remote/home/jmkim96/projects/eofusion/usedata/snp_reps"

    # Comma-separated split names — must match files at
    # {project_dir}/usedata/ids/{split}_indices.npy and {split}_sample_ids.npy.
    splits: str = "train,valid"

    # --- Data shape ---
    n_samples: int   = 486_748
    n_snps: int      = 583_854
    chunk_size: int  = 8_192

    # --- Inference ---
    batch_size: int  = 64
    num_workers: int = 8
    dtype: str       = "bf16"          # autocast dtype during forward
    save_dtype: str  = "fp16"          # storage dtype for output memmap


# ============================================================
# DDP / logging utilities
# ============================================================

def setup_ddp() -> tuple[int, int, int]:
    if "RANK" not in os.environ:
        return 0, 0, 1
    # Default NCCL timeout (10 min) is too tight: at the end-of-split barrier,
    # rank imbalance + a slow remote-FS `out_mm.flush()` of ~10 GB can push
    # the laggard rank past 10 min, killing the run mid-loop.
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=1))
    rank       = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def get_autocast_dtype(s: str):
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[s]


def get_save_np_dtype(s: str):
    # bf16 has no native numpy dtype — fall back to fp32 if requested.
    return {"fp32": np.float32, "fp16": np.float16, "bf16": np.float32}[s]


def setup_logging(log_dir: str, rank: int) -> logging.Logger:
    logger = logging.getLogger("snp_bert_infer")
    logger.setLevel(logging.INFO)
    # Avoid duplicate handlers when this is called more than once per rank
    # (e.g. during repeated split processing).
    if logger.handlers:
        return logger
    if rank == 0:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / "inference.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(sh)
    return logger


# ============================================================
# Model loading
# ============================================================

def load_model(cfg: InferConfig, hap_max: int, snp_pos_max: int, chr_max: int,
               device, logger) -> SNPBertForMLM:
    """
    Build SNPBertForMLM from the saved config (when available) and load the
    pretrained weights. Embedding-table sizes default to the values derived
    from current metadata if the checkpoint config doesn't pin them.
    """
    ckpt = torch.load(cfg.ckpt, map_location="cpu")
    saved = ckpt.get("config", {}) or {}

    model_cfg = SNPBertConfig(
        hidden_size                  = saved.get("hidden_size", 768),
        num_hidden_layers            = saved.get("num_hidden_layers", 6),
        num_attention_heads          = saved.get("num_attention_heads", 12),
        intermediate_size            = saved.get("intermediate_size", 3_072),
        hidden_dropout_prob          = saved.get("hidden_dropout_prob", 0.1),
        attention_probs_dropout_prob = saved.get("attention_probs_dropout_prob", 0.1),
        gradient_checkpointing       = False,
        chunk_size                   = saved.get("chunk_size", cfg.chunk_size),
        num_haplotype_groups         = saved.get("num_haplotype_groups", hap_max),
        max_snp_pos_in_hap           = saved.get("max_snp_pos_in_hap",   snp_pos_max),
        num_chromosomes              = saved.get("num_chromosomes",      chr_max),
    )

    model = SNPBertForMLM(model_cfg).to(device)
    state_dict = ckpt["model_state_dict"]
    # Strip any "module." prefix that DDP-saved checkpoints carry.
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    if logger is not None:
        n_params = sum(p.numel() for p in model.parameters())
        logger.info(
            f"Loaded checkpoint {cfg.ckpt} "
            f"(step={ckpt.get('step','?')}, epoch={ckpt.get('epoch','?')}, "
            f"best_metric={ckpt.get('best_metric','?')}) — "
            f"{n_params/1e6:.1f}M params"
        )
    return model


# ============================================================
# Per-split inference
# ============================================================

@torch.no_grad()
def run_inference_for_split(
    cfg: InferConfig, split: str,
    rank: int, world_size: int,
    device, autocast_dtype, model: SNPBertForMLM,
    haplotype_ids: np.ndarray, snp_pos_ids: np.ndarray, chr_ids: np.ndarray,
    logger: logging.Logger,
):
    is_main = (rank == 0)
    id_dir  = Path(cfg.project_dir) / "usedata" / "ids"

    sample_indices = np.load(id_dir / f"{split}_indices.npy")
    sample_ids_path = id_dir / f"{split}_sample_ids.npy"
    sample_ids = np.load(sample_ids_path) if sample_ids_path.exists() else sample_indices

    n_split = len(sample_indices)

    # ---- Build dataset (full split — every rank constructs the same plan) ----
    geno_shape = (cfg.n_samples, cfg.n_snps)
    ds = SNPBertChrInferenceDataset(
        geno_path=cfg.geno_path, geno_shape=geno_shape,
        sample_indices=sample_indices,
        haplotype_ids=haplotype_ids, snp_pos_ids=snp_pos_ids, chr_ids=chr_ids,
        chunk_size=cfg.chunk_size,
    )
    n_chunks = ds.n_chunks_per_patient
    total_items = len(ds)

    save_np_dtype = get_save_np_dtype(cfg.save_dtype)
    out_dir   = Path(cfg.output_dir)
    out_path  = out_dir / f"{split}_representations.dat"
    meta_path = out_dir / f"{split}_representations.json"
    out_shape = (n_split, n_chunks, model.bert.config.hidden_size)

    # ---- Allocate output memmap (rank 0 only, then barrier) ----
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Touch the file with the right size; do NOT zero-fill explicitly
        # since w+ already creates a sparse-ish file we'll fully overwrite.
        mm = np.memmap(out_path, mode="w+", dtype=save_np_dtype, shape=out_shape)
        mm.flush()
        del mm

        meta = {
            "split": split,
            "shape": list(out_shape),
            "dtype": str(np.dtype(save_np_dtype)),
            "n_chunks_per_patient": n_chunks,
            "chunk_size": cfg.chunk_size,
            "ckpt": cfg.ckpt,
        }
        meta_path.write_text(json.dumps(meta, indent=2))

        np.save(out_dir / f"{split}_sample_ids.npy", sample_ids)

        # Save chunk plan once per inference run (identical across splits).
        chunk_plan_path = out_dir / "chunk_plan.npy"
        chunk_chr_path  = out_dir / "chunk_chr.npy"
        if not chunk_plan_path.exists():
            np.save(chunk_plan_path, ds._abs_indices.astype(np.int32))
            chunk_chr = np.array([p["chr"] for p in ds.chunk_plan], dtype=np.int8)
            np.save(chunk_chr_path, chunk_chr)

        logger.info(
            f"[{split}] N={n_split} samples, {n_chunks} chunks/patient → "
            f"output {out_path} shape={out_shape} dtype={save_np_dtype}"
        )

    if world_size > 1 and dist.is_initialized():
        dist.barrier()

    # ---- Each rank takes a contiguous slice of the (sample, chunk) item space ----
    items_per_rank = (total_items + world_size - 1) // world_size
    my_start = rank * items_per_rank
    my_end   = min(my_start + items_per_rank, total_items)
    if my_start >= my_end:
        if world_size > 1 and dist.is_initialized():
            dist.barrier()
        return

    my_subset = Subset(ds, list(range(my_start, my_end)))
    loader = DataLoader(
        my_subset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=2 if cfg.num_workers > 0 else None,
        drop_last=False,
    )

    # All ranks open the output file in r+ mode.
    out_mm = np.memmap(out_path, mode="r+", dtype=save_np_dtype, shape=out_shape)

    raw_model = model.module if hasattr(model, "module") else model

    t0 = time.time()
    n_done = 0
    log_every_items = max(1, cfg.batch_size * 50)
    next_log_at = log_every_items

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        hap       = batch["haplotype_ids"].to(device, non_blocking=True)
        pos       = batch["snp_pos_ids"].to(device, non_blocking=True)
        ch        = batch["chr_ids"].to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda", dtype=autocast_dtype,
            enabled=(autocast_dtype != torch.float32),
        ):
            cls_emb = raw_model.bert.get_chunk_representation(
                input_ids, hap, pos, ch
            )                                          # (B, hidden_size)

        cls_np = cls_emb.float().cpu().numpy().astype(save_np_dtype, copy=False)
        sp = batch["sample_pos"].numpy()
        ci = batch["chunk_idx"].numpy()
        # Per-row write — vectorized assignment isn't safe for arbitrary
        # (sample_pos, chunk_idx) orderings; the inner loop is negligible
        # next to the forward pass.
        for k in range(cls_np.shape[0]):
            out_mm[sp[k], ci[k]] = cls_np[k]

        n_done += cls_np.shape[0]
        if is_main and n_done >= next_log_at:
            elapsed = time.time() - t0
            speed   = n_done / max(1e-6, elapsed)
            remain  = (len(my_subset) - n_done) / max(1e-6, speed)
            logger.info(
                f"[{split}] rank0 {n_done}/{len(my_subset)} items "
                f"({100*n_done/max(1,len(my_subset)):.1f}%) | "
                f"{speed:.0f} it/s | ETA {remain:.0f}s"
            )
            next_log_at = n_done + log_every_items

    out_mm.flush()
    del out_mm

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
    if is_main:
        logger.info(
            f"[{split}] done in {time.time()-t0:.0f}s | output: {out_path}"
        )


# ============================================================
# Main
# ============================================================

def main(cfg: InferConfig):
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    autocast_dtype = get_autocast_dtype(cfg.dtype)

    logger = setup_logging(str(Path(cfg.output_dir) / "logs"), rank)
    if rank == 0:
        logger.info(f"Inference config: {asdict(cfg)}")
        logger.info(f"world_size={world_size}, device={device}, autocast={cfg.dtype}, "
                    f"save_dtype={cfg.save_dtype}")

    # ---- Metadata for embedding-table sizing & chunk plan ----
    meta_dir = Path(cfg.project_dir) / "usedata" / "snp_meta"
    haplotype_ids = np.load(meta_dir / "haplotype_ids.npy")
    snp_pos_ids   = np.load(meta_dir / "snp_index_in_haplotype.npy")
    chr_ids       = np.load(meta_dir / "chr_ids.npy")

    hap_max     = int(haplotype_ids.max()) + 1
    snp_pos_max = int(snp_pos_ids.max())   + 1
    chr_max     = int(chr_ids.max())       + 1

    # ---- Model ----
    model = load_model(cfg, hap_max, snp_pos_max, chr_max, device,
                       logger if rank == 0 else None)

    # ---- Run inference for each requested split ----
    splits = [s.strip() for s in cfg.splits.split(",") if s.strip()]
    for sp in splits:
        if rank == 0:
            logger.info(f"=== split={sp} ===")
        run_inference_for_split(
            cfg, sp, rank, world_size,
            device, autocast_dtype, model,
            haplotype_ids, snp_pos_ids, chr_ids,
            logger,
        )

    cleanup_ddp()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    cfg = InferConfig()
    for arg in sys.argv[1:]:
        if "=" in arg:
            k, v = arg.split("=", 1)
            if hasattr(cfg, k):
                attr_type = type(getattr(cfg, k))
                if attr_type == bool:
                    setattr(cfg, k, v.lower() in ("1", "true", "yes"))
                else:
                    setattr(cfg, k, attr_type(v))

    main(cfg)
