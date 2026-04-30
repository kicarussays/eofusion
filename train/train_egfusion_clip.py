"""
EG-Fusion CLIP — contrastive alignment of UKB motor (FEMR/MOTOR) and SNP
(SNPBert) representations.

Joins per-patient
    motor : (N, 768)        — from preprocess/motor_processing/femr_extract_and_motor_ukb.py
                              (the trailing 769th column is a constant 1.0
                              flag — discarded)
    snp   : (N, 82, 768)    — from train/inference_snp_bert.py

on the v01↔v02 intersection of patient ids, then trains a CLIP-style
symmetric InfoNCE objective with two encoders:

    motor branch :  Linear(768 → 768)
    snp   branch :  SeqAggregator(82×768 → 768) → Linear(768 → 768)

Both outputs are L2-normalized; logits = exp(logit_scale) · z_motor · z_snp^T.

Defaults / references
---------------------
Transformer aggregator:
    6 layers / 12 heads / 768 hidden / 3072 FFN / dropout 0.1 / GELU /
    pre-LN / learnable [CLS] + learned positional embeddings.
    Per-layer values from BERT-base (Devlin et al., NAACL 2019); depth (6)
    matches the upstream SNPBert encoder (see inference_snp_bert.py:167).
    Half-depth aggregator over pre-encoded chunks is a standard pattern
    in multimodal / MIL literature (e.g. Set Transformer, Perceiver IO).

LSTM / GRU aggregator:
    2-layer bidirectional, hidden=768, dropout 0.1, mean-pool over time
    + Linear(2·768 → 768) + LayerNorm. Architecture inspired by ELMo
    (Peters et al., NAACL 2018).

CLIP training (Radford et al., ICML 2021):
    AdamW(β=(0.9, 0.98), ε=1e-6); weight_decay=0.2 on weight matrices only
    (bias / LayerNorm / logit_scale excluded). Cosine LR schedule with
    2000-step warmup. Initial temperature 0.07 → learnable logit_scale,
    clamped to log(100). Symmetric cross-entropy with batch index targets,
    all-gathered negatives across DDP ranks (open_clip pattern). Gradient
    clipping at global norm 1.0.

Best checkpoint by validation contrastive loss; additionally reports
within-batch retrieval R@{1,5,10} both directions for monitoring.

Usage
-----
Single GPU:
    CUDA_VISIBLE_DEVICES=0 python train/train_egfusion_clip.py \
        snp_encoder=transformer batch_size=256

Multi-GPU (4 GPUs):
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
        train/train_egfusion_clip.py snp_encoder=transformer batch_size=256

Outputs (under output_dir):
    best.pt       best checkpoint by val_loss
    last.pt       latest checkpoint
    train.log     log
    cache/{split}_snp_idx.npy     aligned SNP row indices (intersection)
    cache/{split}_motor.npy       motor reps reordered to match snp_idx
"""

import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import sys
import json
import time
import pickle
import logging
from dataclasses import dataclass, asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


# ============================================================
# Config
# ============================================================

@dataclass
class TrainConfig:
    # --- Paths ---
    project_dir: str  = "/remote/home/jmkim96/projects/eofusion"
    snp_dir: str      = "/remote/home/jmkim96/projects/eofusion/usedata/snp_reps"
    motor_dir: str    = "/remote/home/jmkim96/projects/eofusion/usedata/ukb/motor_reps"
    linkage_csv: str  = "/remote/private/UK_biobank/ukb_v02/ukbb_v01_v02_linkages.csv"
    output_dir: str   = "/remote/home/jmkim96/projects/eofusion/results/ukb/egfusion"

    # --- Model ---
    snp_encoder: str  = "transformer"   # "transformer" / "lstm" / "gru"
    proj_dim: int     = 768
    # Transformer (BERT-base per-layer values; depth matches SNPBert)
    tf_layers: int    = 6
    tf_heads: int     = 12
    tf_ffn: int       = 3072
    tf_dropout: float = 0.1
    # RNN (ELMo-style 2-layer bidirectional)
    rnn_layers: int   = 2
    rnn_dropout: float = 0.1

    # --- CLIP head ---
    init_temperature: float = 0.07

    # --- Training (CLIP paper defaults) ---
    batch_size: int     = 256
    num_workers: int    = 8
    max_epochs: int     = 100
    early_stop_patience: int = 10
    lr: float           = 5e-4
    weight_decay: float = 0.2
    beta1: float        = 0.9
    beta2: float        = 0.98
    eps: float          = 1e-6
    warmup_steps: int   = 2000
    grad_clip: float    = 1.0
    dtype: str          = "bf16"        # autocast dtype during forward
    seed: int           = 42
    log_every: int      = 50

    # --- Data shape ---
    snp_n_chunks: int   = 82


# ============================================================
# DDP / logging utilities
# ============================================================

def setup_ddp() -> tuple[int, int, int]:
    if "RANK" not in os.environ:
        return 0, 0, 1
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


def setup_logging(out_dir: str, rank: int) -> logging.Logger:
    logger = logging.getLogger("egfusion_clip")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    if rank == 0:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(out_dir) / "train.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(sh)
    return logger


# ============================================================
# Alignment / cache
# ============================================================

def build_split_alignment(cfg: TrainConfig, split: str, logger=None):
    """
    Compute and cache (snp_row_idx, motor_aligned) for `split`:
      snp_row_idx[i]  : row index into the SNP memmap for the i-th paired patient
      motor_aligned[i]: that patient's motor 768-d vector

    Cache files (idempotent — recompute happens only if both are missing):
        {output_dir}/cache/{split}_snp_idx.npy
        {output_dir}/cache/{split}_motor.npy
    """
    cache_dir = Path(cfg.output_dir) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    snp_idx_path = cache_dir / f"{split}_snp_idx.npy"
    motor_path   = cache_dir / f"{split}_motor.npy"

    if snp_idx_path.exists() and motor_path.exists():
        return np.load(snp_idx_path), np.load(motor_path)

    snp_dir   = Path(cfg.snp_dir)
    motor_dir = Path(cfg.motor_dir)

    # SNP sample ids (eid_v02; stored as strings in some splits)
    snp_ids = np.load(snp_dir / f"{split}_sample_ids.npy").astype(np.int64)

    # Motor reps + ids (eid_v01)
    with open(motor_dir / f"{split}.pkl", "rb") as f:
        m = pickle.load(f)
    motor_v01 = np.asarray(m["patient_ids"]).astype(np.int64)
    # Trailing 769th column is a constant 1.0 flag from femr_compute_representations.
    motor_rep = np.asarray(m["representations"])[:, :768]

    # v01 -> v02 (motor side speaks v01; SNP side speaks v02)
    link = pd.read_csv(cfg.linkage_csv, usecols=["eid_v01", "eid_v02"]).dropna()
    link["eid_v01"] = link["eid_v01"].astype(np.int64)
    link["eid_v02"] = link["eid_v02"].astype(np.int64)
    v01_to_v02 = dict(zip(link["eid_v01"].values, link["eid_v02"].values))

    motor_v02 = np.fromiter(
        (v01_to_v02.get(int(x), -1) for x in motor_v01),
        dtype=np.int64, count=len(motor_v01),
    )
    keep = motor_v02 >= 0
    motor_v02 = motor_v02[keep]
    motor_rep = motor_rep[keep]
    motor_v02_to_row = {int(v): i for i, v in enumerate(motor_v02)}

    # Walk SNP ids in their existing order; intersection only.
    pairs = [
        (i, motor_v02_to_row[int(s)])
        for i, s in enumerate(snp_ids)
        if int(s) in motor_v02_to_row
    ]
    snp_row_idx = np.array([p[0] for p in pairs], dtype=np.int64)
    motor_rows  = np.array([p[1] for p in pairs], dtype=np.int64)
    motor_aligned = motor_rep[motor_rows].astype(np.float16)

    np.save(snp_idx_path, snp_row_idx)
    np.save(motor_path,   motor_aligned)
    if logger is not None:
        logger.info(
            f"[{split}] aligned {len(snp_row_idx)} pairs "
            f"(snp={len(snp_ids)}, motor={len(motor_v01)}) → {cache_dir}"
        )
    return snp_row_idx, motor_aligned


# ============================================================
# Dataset
# ============================================================

class EGFusionDataset(Dataset):
    """SNP memmap (lazy, per-worker open) + motor in-memory array."""

    def __init__(self, snp_memmap_path: str, snp_meta: dict,
                 snp_row_idx: np.ndarray, motor_array: np.ndarray):
        self.snp_path  = snp_memmap_path
        self.snp_dtype = np.dtype(snp_meta["dtype"])
        self.snp_shape = tuple(snp_meta["shape"])
        self.snp = None
        self.snp_row_idx = snp_row_idx
        self.motor = motor_array

    def _ensure_open(self):
        if self.snp is None:
            self.snp = np.memmap(self.snp_path, mode="r",
                                  dtype=self.snp_dtype, shape=self.snp_shape)

    def __len__(self):
        return len(self.snp_row_idx)

    def __getitem__(self, i):
        self._ensure_open()
        si = int(self.snp_row_idx[i])
        snp   = np.asarray(self.snp[si]).astype(np.float32)   # (82, 768)
        motor = self.motor[i].astype(np.float32)              # (768,)
        return torch.from_numpy(snp), torch.from_numpy(motor)


# ============================================================
# Encoders
# ============================================================

class TransformerAggregator(nn.Module):
    """82×768 → 768 via prepended [CLS] token + Transformer encoder."""

    def __init__(self, d=768, heads=12, layers=6, ffn=3072, dropout=0.1, max_len=82):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=ffn,
            dropout=dropout, batch_first=True, activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                                     # (B, L, D)
        B = x.size(0)
        x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1) # (B, L+1, D)
        x = x + self.pos[:, :x.size(1)]
        x = self.encoder(x)
        return self.norm(x[:, 0])                             # (B, D)


class RNNAggregator(nn.Module):
    """82×768 → 768 via 2-layer bidirectional RNN, mean-pooled, projected."""

    def __init__(self, kind="lstm", d=768, layers=2, dropout=0.1):
        super().__init__()
        rnn_cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=d, hidden_size=d, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.proj = nn.Linear(2 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                                     # (B, L, D)
        out, _ = self.rnn(x)                                  # (B, L, 2D)
        return self.norm(self.proj(out.mean(dim=1)))          # (B, D)


# ============================================================
# CLIP model
# ============================================================

class EGFusionCLIP(nn.Module):
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        d = 768
        if cfg.snp_encoder == "transformer":
            self.snp_enc = TransformerAggregator(
                d=d, heads=cfg.tf_heads, layers=cfg.tf_layers,
                ffn=cfg.tf_ffn, dropout=cfg.tf_dropout,
                max_len=cfg.snp_n_chunks,
            )
        elif cfg.snp_encoder in ("lstm", "gru"):
            self.snp_enc = RNNAggregator(
                kind=cfg.snp_encoder, d=d,
                layers=cfg.rnn_layers, dropout=cfg.rnn_dropout,
            )
        else:
            raise ValueError(f"unknown snp_encoder: {cfg.snp_encoder!r}")

        self.snp_proj   = nn.Linear(d, cfg.proj_dim, bias=False)
        self.motor_proj = nn.Linear(d, cfg.proj_dim, bias=False)
        self.logit_scale = nn.Parameter(
            torch.tensor(float(np.log(1.0 / cfg.init_temperature)))
        )

    def encode_snp(self, snp):
        return F.normalize(self.snp_proj(self.snp_enc(snp)), dim=-1)

    def encode_motor(self, motor):
        return F.normalize(self.motor_proj(motor), dim=-1)

    def forward(self, snp, motor):
        return self.encode_snp(snp), self.encode_motor(motor)


# ============================================================
# CLIP loss (with cross-rank gather for global negatives)
# ============================================================

def _gather_with_grad(t: torch.Tensor, world_size: int, rank: int) -> torch.Tensor:
    """All-gather across ranks; gradient flows only through this rank's slice
    (open_clip pattern — `dist.all_gather` is not differentiable, so we
    splice the local tensor back into the gathered list)."""
    if world_size <= 1:
        return t
    parts = [torch.zeros_like(t) for _ in range(world_size)]
    dist.all_gather(parts, t)
    parts[rank] = t
    return torch.cat(parts, dim=0)


def clip_loss(z_a: torch.Tensor, z_b: torch.Tensor,
              logit_scale: torch.Tensor,
              world_size: int, rank: int) -> torch.Tensor:
    z_a_all = _gather_with_grad(z_a, world_size, rank)
    z_b_all = _gather_with_grad(z_b, world_size, rank)
    scale = logit_scale.exp().clamp(max=100.0)
    logits_ab = scale * z_a @ z_b_all.t()                     # (B, B·W)
    logits_ba = scale * z_b @ z_a_all.t()                     # (B, B·W)
    B = z_a.size(0)
    targets = torch.arange(B, device=z_a.device) + rank * B
    return 0.5 * (F.cross_entropy(logits_ab, targets) +
                  F.cross_entropy(logits_ba, targets))


@torch.no_grad()
def _gather_uneven(t: torch.Tensor, world_size: int) -> torch.Tensor:
    """All-gather tensors whose first-dim sizes may differ across ranks.
    Pads each rank's tensor to the global max, gathers, then trims back."""
    if world_size <= 1:
        return t
    device = t.device
    n_local = torch.tensor([t.size(0)], device=device, dtype=torch.long)
    sizes = [torch.zeros_like(n_local) for _ in range(world_size)]
    dist.all_gather(sizes, n_local)
    max_n = max(int(s.item()) for s in sizes)
    pad = max_n - t.size(0)
    if pad > 0:
        t = torch.cat(
            [t, torch.zeros(pad, *t.shape[1:], device=device, dtype=t.dtype)],
            dim=0,
        )
    gathered = [torch.zeros_like(t) for _ in range(world_size)]
    dist.all_gather(gathered, t)
    return torch.cat(
        [g[:int(s.item())] for g, s in zip(gathered, sizes)], dim=0,
    )


@torch.no_grad()
def global_recall_at_k(z_motor: torch.Tensor, z_snp: torch.Tensor,
                        ks=(1, 5, 10), chunk_size: int = 2048) -> dict:
    """Retrieval R@K computed over the FULL paired set (not within-batch).
    For each row i, rank = #candidates whose score strictly exceeds the
    matched (i-th) score; R@k = fraction of rows with rank < k. Similarity
    is computed in chunks to bound peak memory."""
    N = z_motor.size(0)
    device = z_motor.device
    target = torch.arange(N, device=device)

    def directional(za, zb):
        ranks = torch.zeros(N, dtype=torch.long, device=device)
        for i in range(0, N, chunk_size):
            sim = za[i:i + chunk_size] @ zb.t()                # (chunk, N)
            tgt_score = sim.gather(1, target[i:i + chunk_size].unsqueeze(1))
            ranks[i:i + chunk_size] = (sim > tgt_score).sum(dim=1)
        return ranks

    r_m2s = directional(z_motor, z_snp)
    r_s2m = directional(z_snp, z_motor)
    out = {}
    for k in ks:
        out[f"R@{k}_m2s"] = (r_m2s < k).float().mean().item()
        out[f"R@{k}_s2m"] = (r_s2m < k).float().mean().item()
    return out


# ============================================================
# LR schedule (cosine + warmup)
# ============================================================

def cosine_lr(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1.0 + np.cos(np.pi * progress))


# ============================================================
# Train / eval
# ============================================================

def _logit_scale_param(model):
    return (model.module if hasattr(model, "module") else model).logit_scale


@torch.no_grad()
def evaluate(model, loader, device, autocast_dtype, world_size, rank):
    """Validation pass over the FULL valid set:
      - val_loss : sample-weighted mean of the same symmetric InfoNCE used
                   in training (so it is directly comparable to train_loss
                   and to the contrastive baseline log(N_global_neg))
      - R@K      : retrieval recall over ALL pairs (gathered across ranks),
                   not a within-batch approximation."""
    model.eval()
    sum_loss = torch.zeros(1, device=device)
    sum_n    = torch.zeros(1, device=device)
    z_motor_chunks, z_snp_chunks = [], []

    for snp, motor in loader:
        snp   = snp.to(device, non_blocking=True)
        motor = motor.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=autocast_dtype,
                            enabled=(autocast_dtype != torch.float32)):
            z_snp, z_motor = model(snp, motor)
            loss = clip_loss(z_motor, z_snp,
                             _logit_scale_param(model), world_size, rank)
        B = z_snp.size(0)
        sum_loss += loss.detach() * B
        sum_n    += B
        z_motor_chunks.append(z_motor.float())
        z_snp_chunks.append(z_snp.float())

    if world_size > 1:
        dist.all_reduce(sum_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_n,    op=dist.ReduceOp.SUM)
    val_loss = (sum_loss / sum_n.clamp(min=1)).item()

    z_motor_local = torch.cat(z_motor_chunks, dim=0)
    z_snp_local   = torch.cat(z_snp_chunks,   dim=0)
    z_motor_full  = _gather_uneven(z_motor_local, world_size)
    z_snp_full    = _gather_uneven(z_snp_local,   world_size)

    recalls = global_recall_at_k(z_motor_full, z_snp_full)
    return val_loss, recalls


def make_param_groups(model, weight_decay):
    """CLIP convention: weight_decay only on weight matrices (>=2D);
    biases, LayerNorm, and logit_scale are excluded."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or n.endswith("logit_scale"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def train(cfg: TrainConfig):
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    autocast_dtype = get_autocast_dtype(cfg.dtype)
    is_main = (rank == 0)

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg.output_dir, rank)
    if is_main:
        logger.info(f"Config: {asdict(cfg)}")
        logger.info(f"world_size={world_size}, device={device}, autocast={cfg.dtype}")

    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)

    # ---- Pair alignment (rank 0 builds; others wait, then load cache) ----
    if is_main:
        train_idx, train_motor = build_split_alignment(cfg, "train", logger)
        valid_idx, valid_motor = build_split_alignment(cfg, "valid", logger)
    if world_size > 1:
        dist.barrier()
    if not is_main:
        train_idx, train_motor = build_split_alignment(cfg, "train")
        valid_idx, valid_motor = build_split_alignment(cfg, "valid")

    # ---- SNP memmap meta ----
    snp_dir = Path(cfg.snp_dir)
    train_meta = json.loads((snp_dir / "train_representations.json").read_text())
    valid_meta = json.loads((snp_dir / "valid_representations.json").read_text())

    train_ds = EGFusionDataset(
        str(snp_dir / "train_representations.dat"),
        train_meta, train_idx, train_motor,
    )
    valid_ds = EGFusionDataset(
        str(snp_dir / "valid_representations.dat"),
        valid_meta, valid_idx, valid_motor,
    )

    if world_size > 1:
        # Train: drop_last=True keeps batch shapes uniform for the
        # all-gather inside clip_loss. Validation: drop_last=False so
        # every patient is evaluated exactly once (DistributedSampler
        # pads by repeating ≤world_size-1 indices; identical batch shapes
        # are still preserved across ranks because num_samples is rounded
        # up to the same value on every rank).
        train_sampler = DistributedSampler(train_ds, shuffle=True,  drop_last=True)
        valid_sampler = DistributedSampler(valid_ds, shuffle=False, drop_last=False)
    else:
        train_sampler = None
        valid_sampler = None

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, sampler=train_sampler,
        shuffle=(train_sampler is None), num_workers=cfg.num_workers,
        pin_memory=True, persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=2 if cfg.num_workers > 0 else None,
        drop_last=True,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=cfg.batch_size, sampler=valid_sampler,
        shuffle=False, num_workers=cfg.num_workers,
        pin_memory=True, persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=2 if cfg.num_workers > 0 else None,
        drop_last=False,
    )

    # ---- Model ----
    model = EGFusionCLIP(cfg).to(device)
    if is_main:
        n_params = sum(p.numel() for p in model.parameters())
        logger.info(
            f"Model: {n_params/1e6:.1f}M params | snp_encoder={cfg.snp_encoder} | "
            f"train_pairs={len(train_ds)}, valid_pairs={len(valid_ds)}"
        )

    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
            find_unused_parameters=False,
        )

    # ---- Optimizer ----
    optim = torch.optim.AdamW(
        make_param_groups(model, cfg.weight_decay),
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
    )

    total_steps = cfg.max_epochs * len(train_loader)
    log_clamp   = float(np.log(100.0))

    # ---- Train loop ----
    best_val   = float("inf")
    best_epoch = -1
    no_improve = 0
    global_step = 0
    warmup_done_prev = False    # for detecting the warmup→post-warmup edge

    for epoch in range(cfg.max_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        epoch_losses = []

        for it, (snp, motor) in enumerate(train_loader):
            snp   = snp.to(device, non_blocking=True)
            motor = motor.to(device, non_blocking=True)

            lr = cosine_lr(global_step, total_steps, cfg.warmup_steps, cfg.lr)
            for g in optim.param_groups:
                g["lr"] = lr

            with torch.autocast(device_type="cuda", dtype=autocast_dtype,
                                enabled=(autocast_dtype != torch.float32)):
                z_snp, z_motor = model(snp, motor)
                loss = clip_loss(z_motor, z_snp,
                                 _logit_scale_param(model), world_size, rank)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()

            with torch.no_grad():
                _logit_scale_param(model).clamp_(max=log_clamp)

            epoch_losses.append(loss.detach())
            global_step += 1

            if is_main and (it + 1) % cfg.log_every == 0:
                temp = 1.0 / _logit_scale_param(model).exp().item()
                logger.info(
                    f"epoch {epoch} step {it+1}/{len(train_loader)} "
                    f"loss={loss.item():.4f} lr={lr:.2e} temp={temp:.4f}"
                )

        train_loss = torch.stack(epoch_losses).mean()
        if world_size > 1:
            dist.all_reduce(train_loss, op=dist.ReduceOp.AVG)

        val_loss, val_recall = evaluate(
            model, valid_loader, device, autocast_dtype, world_size, rank,
        )

        # Warmup → post-warmup edge: the first epoch whose end falls past
        # `warmup_steps` resets best_val / no_improve so that pre-warmup
        # noise (large random-init jitter at very low LR) doesn't poison
        # the early-stopping tracker. Best.pt and patience are tracked
        # only after this point.
        warmup_done       = global_step >= cfg.warmup_steps
        warmup_just_done  = warmup_done and not warmup_done_prev
        warmup_done_prev  = warmup_done

        if is_main:
            logger.info(
                f"[epoch {epoch}] train_loss={train_loss.item():.4f} "
                f"val_loss={val_loss:.4f} | "
                f"R@1 m→s={val_recall.get('R@1_m2s',0):.4f} "
                f"s→m={val_recall.get('R@1_s2m',0):.4f} | "
                f"R@5 m→s={val_recall.get('R@5_m2s',0):.4f} "
                f"s→m={val_recall.get('R@5_s2m',0):.4f} | "
                f"R@10 m→s={val_recall.get('R@10_m2s',0):.4f} "
                f"s→m={val_recall.get('R@10_s2m',0):.4f} | "
                f"({time.time()-t0:.0f}s)"
            )

            if warmup_just_done:
                logger.info(
                    f"  ↳ warmup complete (step {global_step}/{cfg.warmup_steps}); "
                    f"resetting early-stopping tracker."
                )
                best_val   = float("inf")
                best_epoch = -1
                no_improve = 0

            ck = {
                "epoch": epoch,
                "model_state_dict": (model.module if hasattr(model, "module")
                                     else model).state_dict(),
                "optimizer_state_dict": optim.state_dict(),
                "config": asdict(cfg),
                "train_loss": train_loss.item(),
                "val_loss": val_loss,
                "val_recall": val_recall,
            }
            torch.save(ck, Path(cfg.output_dir) / "last.pt")

            if val_loss < best_val:
                best_val   = val_loss
                best_epoch = epoch
                no_improve = 0
                torch.save(ck, Path(cfg.output_dir) / "best.pt")
                logger.info(f"  ↳ new best val_loss={val_loss:.4f} → best.pt")
            else:
                if warmup_done:
                    no_improve += 1
                    logger.info(
                        f"  ↳ no improvement (best={best_val:.4f} @ epoch {best_epoch}, "
                        f"patience {no_improve}/{cfg.early_stop_patience})"
                    )
                else:
                    logger.info(
                        f"  ↳ no improvement; warmup in progress "
                        f"({global_step}/{cfg.warmup_steps} steps), "
                        f"early stopping deferred"
                    )

        # Sync early-stop decision across ranks (only fires post-warmup).
        stop = torch.tensor(0, device=device)
        if is_main and warmup_done and no_improve >= cfg.early_stop_patience:
            stop.fill_(1)
        if world_size > 1:
            dist.broadcast(stop, src=0)
        if stop.item() == 1:
            if is_main:
                logger.info(
                    f"Early stopping at epoch {epoch} "
                    f"(best @ {best_epoch}, val_loss={best_val:.4f})"
                )
            break

    if is_main:
        logger.info(f"Done. best val_loss={best_val:.4f} @ epoch {best_epoch}")
    cleanup_ddp()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    cfg = TrainConfig()
    for arg in sys.argv[1:]:
        if "=" in arg:
            k, v = arg.split("=", 1)
            if hasattr(cfg, k):
                attr_type = type(getattr(cfg, k))
                if attr_type == bool:
                    setattr(cfg, k, v.lower() in ("1", "true", "yes"))
                else:
                    setattr(cfg, k, attr_type(v))
    train(cfg)
