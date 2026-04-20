"""
SNP BERT Pretraining — Masked Language Modeling

Usage (single GPU):
    python train/train_snp_bert.py

Usage (multi-GPU, torchrun):
    torchrun --nproc_per_node=NUM_GPUS train/train_snp_bert.py

Metrics:
  - Train loss / accuracy: logged every `log_every` steps.
  - Val loss / accuracy / Macro-AUC: computed every `eval_every` steps on a
    fast subset of the validation set (see `val_subset_size`). AUC is a
    3-class (0/1/2) Macro-AUC computed ONLY at masked positions — 30% of
    SNP tokens per sample — so it reflects true reconstruction quality,
    not leakage from unmasked inputs.
  - Early stopping: best-so-far Macro-AUC with patience = `patience` evals.
  - Time-to-next-eval / time-to-finish (capped at `max_evals` evaluations)
    is printed at every training log step.
"""

import os
# GPU selection — must be set BEFORE `import torch`. Without these, torch
# initializes CUDA on cuda:0 at import time and that GPU is "claimed" for the
# process lifetime even if you later move tensors elsewhere. Override with
# `CUDA_VISIBLE_DEVICES=... python train/train_snp_bert.py` or via torchrun.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
# Only force a single-GPU default when NOT launched via torchrun. Under
# torchrun, LOCAL_RANK/RANK are already set and each rank must see all GPUs
# (or the user-provided CUDA_VISIBLE_DEVICES) so `torch.cuda.set_device`
# can pick its own device. Override the default for local single-GPU runs
# via `CUDA_VISIBLE_DEVICES=... python train/train_snp_bert.py`.
if "LOCAL_RANK" not in os.environ and "RANK" not in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")

import sys
import math
import time
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.utils.data import DistributedSampler, Subset
import torch.distributed as dist

from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.snp_bert import SNPBertConfig, SNPBertForMLM
from dataset.snp_dataset import SNPBertDataset, build_dataloader


# ============================================================
# *** USER-CONFIGURABLE SETTINGS ***
# ============================================================

@dataclass
class TrainConfig:
    # --- Paths ---
    project_dir: str    = "/remote/home/jmkim96/projects/eofusion"
    geno_path: str      = "/remote/home/jmkim96/projects/eofusion/usedata/snp_geno/genotype_all.dat"
    output_dir: str     = "/remote/home/jmkim96/projects/eofusion/results/snp_rep"
    log_dir: str        = "/remote/home/jmkim96/projects/eofusion/results/logs/snp_bert"
    resume_from: str    = None

    # --- Data ---
    n_samples: int      = 486_748
    n_snps: int         = 583_854
    chunk_size: int     = 8_192
    mask_prob: float    = 0.30

    # --- Model ---
    hidden_size: int    = 768
    num_hidden_layers: int = 6
    num_attention_heads: int = 12
    intermediate_size: int = 3_072
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    gradient_checkpointing: bool = False

    # Embedding table sizing — set from data in train() if left at defaults.
    num_haplotype_groups: int = 11_999
    max_snp_pos_in_hap:   int = 237
    num_chromosomes:      int = 23

    # --- Training ---
    n_epochs: int       = 10
    batch_size: int     = 64
    grad_accum_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float  = 0.01
    max_grad_norm: float = 1.0
    warmup_steps: int    = 2_000
    dtype: str           = "bf16"

    # --- Logging / eval / early-stop ---
    log_every: int       = 100            # steps
    eval_every: int      = 2_000          # steps → ~5 evals per epoch at bs=32
    save_every: int      = 10_000         # steps
    num_workers: int     = 8

    val_subset_size: int = 10_000         # samples drawn once from valid split for fast eval
    max_evals: int       = 500            # hard cap on evaluations — used for ETA and global stop
    patience: int        = 10             # early-stop on Macro-AUC
    min_delta: float     = 1e-3            # min AUC gain to count as improvement

    # --- Reproducibility ---
    seed: int            = 42


# ============================================================
# Utilities
# ============================================================

def setup_logging(log_dir: str, rank: int) -> logging.Logger:
    logger = logging.getLogger("snp_bert")
    logger.setLevel(logging.INFO)
    if rank == 0:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / "train.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(sh)
    return logger


def setup_ddp() -> tuple[int, int, int]:
    if "RANK" not in os.environ:
        return 0, 0, 1
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def get_dtype(dtype_str: str):
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_str]


def cosine_lr_with_warmup(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def count_params(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def macro_auc_from_buffers(
    probs_list: list, labels_list: list
) -> float:
    """
    Compute weighted-average multiclass AUC from per-step (probs3, labels)
    buffers. Matches `evaluate()`'s scheme: only classes that actually appear
    in `labels` participate, and their probs are renormalized to sum to 1.
    Returns NaN if fewer than two classes are present.
    """
    if not labels_list:
        return float("nan")
    y_true = torch.cat(labels_list, dim=0).numpy()
    y_prob = torch.cat(probs_list,  dim=0).numpy()
    present = np.unique(y_true)
    if len(present) < 2:
        return float("nan")
    y_prob_p = y_prob[:, present]
    y_prob_p = y_prob_p / y_prob_p.sum(axis=1, keepdims=True).clip(min=1e-12)
    return float(roc_auc_score(
        y_true, y_prob_p,
        multi_class="ovr", average="weighted", labels=present,
    ))


def fmt_time(seconds: float) -> str:
    """Human-readable duration — e.g. '2d 03:14:05' / '01:05:22' / '42s'."""
    if not math.isfinite(seconds) or seconds < 0:
        return "?"
    seconds = int(seconds)
    d, rem = divmod(seconds, 86_400)
    h, rem = divmod(rem, 3_600)
    m, s   = divmod(rem, 60)
    if d > 0:
        return f"{d}d {h:02d}:{m:02d}:{s:02d}"
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    if m > 0:
        return f"{m:02d}:{s:02d}"
    return f"{s}s"


def save_checkpoint(path, model, optimizer, scheduler, scaler,
                    step, epoch, best_metric, cfg,
                    patience_ctr: int = 0, eval_count: int = 0):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    torch.save(
        {
            "model_state_dict":     raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict":    scaler.state_dict() if scaler else None,
            "step":  step,
            "epoch": epoch,
            "best_metric":  best_metric,
            "patience_ctr": patience_ctr,
            "eval_count":   eval_count,
            "config": asdict(cfg),
        },
        path,
    )


def find_latest_checkpoint(output_dir: str) -> str | None:
    """
    Auto-resume helper. Picks the most recent checkpoint in `output_dir`,
    preferring a `last.pt` snapshot (written every `save_every`), then falling
    back to the highest-step `step_*.pt`, then `epoch_*.pt`. Returns None if
    no checkpoint is present.

    `best.pt` is intentionally skipped: it is an early point (best val metric
    seen so far) and resuming from it would rewind training state.
    """
    d = Path(output_dir)
    if not d.exists():
        return None

    last = d / "last.pt"
    if last.exists():
        return str(last)

    step_ckpts = sorted(d.glob("step_*.pt"),
                        key=lambda p: int(p.stem.split("_")[1]))
    if step_ckpts:
        return str(step_ckpts[-1])

    epoch_ckpts = sorted(d.glob("epoch_*.pt"),
                         key=lambda p: int(p.stem.split("_")[1]))
    if epoch_ckpts:
        return str(epoch_ckpts[-1])

    return None


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None):
    ckpt = torch.load(path, map_location="cpu")
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and ckpt.get("scheduler_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler and ckpt.get("scaler_state_dict"):
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return (
        ckpt.get("step", 0),
        ckpt.get("epoch", 0),
        ckpt.get("best_metric", -float("inf")),
        ckpt.get("patience_ctr", 0),
        ckpt.get("eval_count", 0),
    )


# ============================================================
# Evaluation — Macro-AUC on masked positions only
# ============================================================

@torch.no_grad()
def evaluate(model, val_loader, device, dtype, world_size: int = 1) -> dict:
    """
    Returns val_loss, val_accuracy, and Macro-AUC(3-class) computed ONLY at
    masked positions. The MLM head outputs 4 logits (classes 0/1/2/3=missing),
    but masking never selects position-3 tokens, so we slice off the missing
    class before computing probabilities for AUC.

    Under DDP, loss/acc are all-reduced; softmax probs + labels are all-gathered
    to rank 0 which computes Macro-AUC once, then broadcasts.
    """
    model.eval()

    loss_sum    = torch.zeros(1, device=device, dtype=torch.float64)
    correct_sum = torch.zeros(1, device=device, dtype=torch.float64)
    token_sum   = torch.zeros(1, device=device, dtype=torch.float64)

    probs_buf  = []   # list of (N_i, 3) float32 tensors, CPU
    labels_buf = []   # list of (N_i,)   int64   tensors, CPU

    for batch in val_loader:
        input_ids     = batch["input_ids"].to(device, non_blocking=True)
        haplotype_ids = batch["haplotype_ids"].to(device, non_blocking=True)
        snp_pos_ids   = batch["snp_pos_ids"].to(device, non_blocking=True)
        chr_ids       = batch["chr_ids"].to(device, non_blocking=True)
        labels        = batch["labels"].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(dtype != torch.float32)):
            out = model(input_ids, haplotype_ids, snp_pos_ids, chr_ids, labels)

        mask  = labels != -100
        n_tok = mask.sum()

        loss_sum    += out["loss"].double() * n_tok.double()
        token_sum   += n_tok.double()

        logits_masked = out["logits"][mask]                 # (N, 4)
        labels_masked = labels[mask]                        # (N,)

        preds = logits_masked.argmax(dim=-1)
        correct_sum += (preds == labels_masked).sum().double()

        # 3-class softmax over classes {0,1,2} only (drop "missing" logit)
        probs3 = torch.softmax(logits_masked[:, :3].float(), dim=-1)
        probs_buf.append(probs3.cpu())
        labels_buf.append(labels_masked.cpu())

    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(loss_sum,    op=dist.ReduceOp.SUM)
        dist.all_reduce(correct_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(token_sum,   op=dist.ReduceOp.SUM)

    avg_loss = (loss_sum / token_sum.clamp(min=1)).item()
    accuracy = (correct_sum / token_sum.clamp(min=1)).item()

    # Gather probs/labels across ranks → rank 0 computes AUC → broadcast.
    probs_local  = torch.cat(probs_buf,  dim=0) if probs_buf  else torch.zeros(0, 3)
    labels_local = torch.cat(labels_buf, dim=0) if labels_buf else torch.zeros(0, dtype=torch.int64)

    if world_size > 1 and dist.is_initialized():
        gathered_probs  = [None] * world_size
        gathered_labels = [None] * world_size
        dist.all_gather_object(gathered_probs,  probs_local)
        dist.all_gather_object(gathered_labels, labels_local)
        probs_all  = torch.cat(gathered_probs,  dim=0)
        labels_all = torch.cat(gathered_labels, dim=0)
    else:
        probs_all, labels_all = probs_local, labels_local

    macro_auc = float("nan")
    rank = dist.get_rank() if (world_size > 1 and dist.is_initialized()) else 0
    if rank == 0 and labels_all.numel() > 0:
        y_true = labels_all.numpy()
        y_prob = probs_all.numpy()
        present = np.unique(y_true)
        if len(present) >= 2:
            # Use only the classes that actually appear — roc_auc_score needs
            # at least two present classes per averaged axis.
            macro_auc = roc_auc_score(
                y_true, y_prob[:, present] / y_prob[:, present].sum(axis=1, keepdims=True),
                multi_class="ovr", average="weighted", labels=present,
            )

    if world_size > 1 and dist.is_initialized():
        auc_t = torch.tensor([macro_auc], device=device, dtype=torch.float64)
        dist.broadcast(auc_t, src=0)
        macro_auc = auc_t.item()

    model.train()
    return {"val_loss": avg_loss, "val_accuracy": accuracy, "val_macro_auc": macro_auc}


# ============================================================
# Training loop
# ============================================================

def train(cfg: TrainConfig):
    rank, local_rank, world_size = setup_ddp()
    is_main = (rank == 0)
    device  = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype   = get_dtype(cfg.dtype)

    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)

    logger = setup_logging(cfg.log_dir, rank)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    # Scale eval cadence inversely with world_size: effective batch grows
    # linearly with GPUs, so dividing `eval_every` by world_size keeps the
    # number of training samples between evals constant across launches.
    if world_size > 1:
        orig_eval_every = cfg.eval_every
        cfg.eval_every = max(1, cfg.eval_every // world_size)
        if is_main:
            logger.info(
                f"Scaled eval_every {orig_eval_every} → {cfg.eval_every} "
                f"(÷ world_size={world_size})"
            )

    # ----------------------------------------------------------
    # Load metadata
    # ----------------------------------------------------------
    meta_dir = Path(cfg.project_dir) / "usedata" / "snp_meta"
    id_dir   = Path(cfg.project_dir) / "usedata" / "ids"

    haplotype_ids = np.load(meta_dir / "haplotype_ids.npy")
    snp_pos_ids   = np.load(meta_dir / "snp_index_in_haplotype.npy")
    chr_ids_arr   = np.load(meta_dir / "chr_ids.npy")

    train_indices = np.load(id_dir / "train_indices.npy")
    valid_indices = np.load(id_dir / "valid_indices.npy")

    # Derive embedding-table sizes from the actual data so the config never
    # lies to the embedding tables.
    cfg.num_haplotype_groups = int(haplotype_ids.max()) + 1
    cfg.max_snp_pos_in_hap   = int(snp_pos_ids.max())   + 1
    cfg.num_chromosomes      = int(chr_ids_arr.max())   + 1

    if is_main:
        logger.info(f"Train samples: {len(train_indices)}, Valid samples: {len(valid_indices)}")
        logger.info(f"Embedding sizes — hap:{cfg.num_haplotype_groups} "
                    f"snp_pos:{cfg.max_snp_pos_in_hap} chr:{cfg.num_chromosomes}")

    # Sub-sample a fixed validation subset (deterministic given seed) for fast eval.
    rng = np.random.RandomState(cfg.seed)
    val_n = min(cfg.val_subset_size, len(valid_indices))
    val_subset_idx = rng.choice(len(valid_indices), size=val_n, replace=False)
    val_subset_idx.sort()
    valid_indices_subset = valid_indices[val_subset_idx]
    if is_main:
        logger.info(f"Using {val_n} samples for fast validation (out of {len(valid_indices)}).")

    # ----------------------------------------------------------
    # Datasets & DataLoaders
    # ----------------------------------------------------------
    geno_shape = (cfg.n_samples, cfg.n_snps)

    train_ds = SNPBertDataset(
        geno_path=cfg.geno_path, geno_shape=geno_shape,
        sample_indices=train_indices,
        haplotype_ids=haplotype_ids, snp_pos_ids=snp_pos_ids, chr_ids=chr_ids_arr,
        chunk_size=cfg.chunk_size, mask_prob=cfg.mask_prob,
        seed=cfg.seed + rank,
    )

    val_ds = SNPBertDataset(
        geno_path=cfg.geno_path, geno_shape=geno_shape,
        sample_indices=valid_indices_subset,
        haplotype_ids=haplotype_ids, snp_pos_ids=snp_pos_ids, chr_ids=chr_ids_arr,
        chunk_size=cfg.chunk_size, mask_prob=cfg.mask_prob,
        seed=cfg.seed + 9_999,
    )

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) \
        if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) \
        if world_size > 1 else None

    train_loader = build_dataloader(
        train_ds, cfg.batch_size, shuffle=(train_sampler is None),
        num_workers=cfg.num_workers, sampler=train_sampler,
    )
    val_loader = build_dataloader(
        val_ds, cfg.batch_size * 2, shuffle=False,
        num_workers=cfg.num_workers, sampler=val_sampler,
    )

    # ----------------------------------------------------------
    # Model
    # ----------------------------------------------------------
    model_cfg = SNPBertConfig(
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        intermediate_size=cfg.intermediate_size,
        hidden_dropout_prob=cfg.hidden_dropout_prob,
        attention_probs_dropout_prob=cfg.attention_probs_dropout_prob,
        gradient_checkpointing=cfg.gradient_checkpointing,
        chunk_size=cfg.chunk_size,
        num_haplotype_groups=cfg.num_haplotype_groups,
        max_snp_pos_in_hap=cfg.max_snp_pos_in_hap,
        num_chromosomes=cfg.num_chromosomes,
    )

    model = SNPBertForMLM(model_cfg).to(device)

    if is_main:
        pc = count_params(model)
        logger.info(f"Model params: {pc['total'] / 1e6:.1f}M total, {pc['trainable'] / 1e6:.1f}M trainable")

    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
        )

    # ----------------------------------------------------------
    # Optimizer & scheduler
    # ----------------------------------------------------------
    decay_params   = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,   "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate, betas=(0.9, 0.999), eps=1e-8,
    )

    steps_per_epoch = len(train_loader)
    total_steps     = cfg.n_epochs * steps_per_epoch

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_lr_with_warmup(step, cfg.warmup_steps, total_steps),
    )
    scaler = GradScaler("cuda", enabled=(cfg.dtype == "fp16"))

    # ----------------------------------------------------------
    # Resume
    # ----------------------------------------------------------
    global_step    = 0
    start_epoch    = 0
    best_metric    = -float("inf")   # tracking Macro-AUC (higher better)
    resumed_patience_ctr = 0
    resumed_eval_count   = 0

    # Resolve resume path: explicit `cfg.resume_from` wins; otherwise auto-pick
    # the newest checkpoint in `output_dir` so that accidental interruption +
    # relaunch just continues where we left off. Set cfg.resume_from="" (empty
    # string) on the CLI to force a fresh run even when an older run exists.
    resume_path = cfg.resume_from
    if resume_path is None:
        resume_path = find_latest_checkpoint(cfg.output_dir)
        if is_main and resume_path is not None:
            logger.info(f"Auto-resume: found checkpoint {resume_path}")
    elif resume_path == "":
        resume_path = None   # user explicitly disabled resume
        if is_main:
            logger.info("Auto-resume disabled (cfg.resume_from=\"\"); starting fresh.")

    if resume_path and Path(resume_path).exists():
        (global_step, start_epoch, best_metric,
         resumed_patience_ctr, resumed_eval_count) = load_checkpoint(
            resume_path, model, optimizer, scheduler, scaler
        )
        if is_main:
            logger.info(
                f"Resumed from {resume_path} | step={global_step} "
                f"epoch={start_epoch} best_macro_auc={best_metric:.4f} "
                f"eval_count={resumed_eval_count} patience={resumed_patience_ctr}"
            )

    # ----------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------
    model.train()

    # ETA tracking — we want two numbers:
    #   (1) time to next evaluation (eval_every steps away)
    #   (2) time remaining until the max_evals-th evaluation (global stop)
    # Both are driven by a moving estimate of seconds-per-step from the most
    # recent log window. `last_log_time` / `last_log_step` form that window.
    training_start_time = time.time()
    last_log_time = training_start_time
    last_log_step = global_step
    eval_count    = resumed_eval_count
    patience_ctr  = resumed_patience_ctr
    should_stop   = False

    # Train-time Macro-AUC buffers. We subsample masked tokens per step to keep
    # memory bounded: with bs=64, chunk=8192, and 30% mask rate, the raw count
    # per batch is ~157k tokens; capping at MAX_AUC_TOKENS_PER_STEP keeps the
    # log-window buffer (cleared each `log_every` steps) well under 10 MB.
    MAX_AUC_TOKENS_PER_STEP = 2_048
    log_probs_buf, log_labels_buf     = [], []   # cleared every log_every steps
    epoch_probs_buf, epoch_labels_buf = [], []   # cleared every epoch

    for epoch in range(start_epoch, cfg.n_epochs):
        if should_stop:
            break
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_loss    = 0.0
        epoch_correct = 0
        epoch_masked  = 0
        t0_epoch = time.time()

        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            if should_stop:
                break

            input_ids     = batch["input_ids"].to(device)
            haplotype_ids = batch["haplotype_ids"].to(device)
            snp_pos_ids   = batch["snp_pos_ids"].to(device)
            chr_ids       = batch["chr_ids"].to(device)
            labels        = batch["labels"].to(device)

            with torch.autocast(device_type="cuda", dtype=dtype, enabled=(dtype != torch.float32)):
                out  = model(input_ids, haplotype_ids, snp_pos_ids, chr_ids, labels)
                loss = out["loss"] / cfg.grad_accum_steps

            if cfg.dtype == "fp16":
                scaler.scale(loss).backward()
            else:
                loss.backward()

            with torch.no_grad():
                mask = labels != -100
                preds = out["logits"].argmax(dim=-1)
                epoch_correct += (preds[mask] == labels[mask]).sum().item()
                epoch_masked  += mask.sum().item()
                epoch_loss    += out["loss"].item()

                # Collect a subsampled chunk of masked positions for train-time
                # Macro-AUC. Drop the "missing" logit (class 3) before softmax so
                # probabilities are over the {0,1,2} space the head is actually
                # ever asked to predict — same treatment as in evaluate().
                if is_main:
                    logits_m = out["logits"][mask]                  # (N, 4)
                    labels_m = labels[mask]                         # (N,)
                    n = logits_m.size(0)
                    if n > MAX_AUC_TOKENS_PER_STEP:
                        idx = torch.randperm(n, device=device)[:MAX_AUC_TOKENS_PER_STEP]
                        logits_m = logits_m[idx]
                        labels_m = labels_m[idx]
                    probs3 = torch.softmax(logits_m[:, :3].float(), dim=-1).cpu()
                    labels_m_cpu = labels_m.cpu()
                    log_probs_buf.append(probs3);    log_labels_buf.append(labels_m_cpu)
                    epoch_probs_buf.append(probs3);  epoch_labels_buf.append(labels_m_cpu)

            if (step + 1) % cfg.grad_accum_steps == 0:
                if cfg.dtype == "fp16":
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # ---- Logging ----
                if is_main and global_step % cfg.log_every == 0:
                    avg_loss = epoch_loss / (step + 1)
                    accuracy = epoch_correct / max(1, epoch_masked)
                    lr_now   = scheduler.get_last_lr()[0]

                    window_auc = macro_auc_from_buffers(log_probs_buf, log_labels_buf)
                    log_probs_buf.clear();  log_labels_buf.clear()

                    now = time.time()
                    dt_window = max(1e-6, now - last_log_time)
                    steps_window = max(1, global_step - last_log_step)
                    sec_per_step = dt_window / steps_window

                    steps_to_next_eval = cfg.eval_every - (global_step % cfg.eval_every)
                    if steps_to_next_eval == cfg.eval_every:
                        steps_to_next_eval = 0   # just evaluated (or exactly at boundary)
                    eta_next_eval = steps_to_next_eval * sec_per_step

                    evals_remaining = max(0, cfg.max_evals - eval_count)
                    eta_done = eta_next_eval + max(0, evals_remaining - 1) * cfg.eval_every * sec_per_step

                    logger.info(
                        f"epoch {epoch+1:3d} | step {global_step:7d} | "
                        f"loss {avg_loss:.4f} | acc {accuracy:.4f} | "
                        f"macro_auc {window_auc:.4f} | "
                        f"lr {lr_now:.2e} | {sec_per_step*1000:.0f} ms/step | "
                        f"eval {eval_count}/{cfg.max_evals} "
                        f"(next in {steps_to_next_eval} steps ≈ {fmt_time(eta_next_eval)}, "
                        f"finish ≈ {fmt_time(eta_done)})"
                    )

                    last_log_time = now
                    last_log_step = global_step

                # ---- Evaluation ----
                if global_step % cfg.eval_every == 0:
                    t_eval = time.time()
                    val_metrics = evaluate(model, val_loader, device, dtype, world_size)
                    eval_count += 1
                    if is_main:
                        eval_dt = time.time() - t_eval
                        logger.info(
                            f"  [VAL {eval_count}/{cfg.max_evals}] step {global_step} | "
                            f"loss {val_metrics['val_loss']:.4f} | "
                            f"acc {val_metrics['val_accuracy']:.4f} | "
                            f"macro_auc {val_metrics['val_macro_auc']:.4f} | "
                            f"{fmt_time(eval_dt)}"
                        )

                        cur_auc = val_metrics["val_macro_auc"]
                        # Require a min_delta absolute improvement over the
                        # current best; NaN-safe via the self-equality check.
                        improved = (cur_auc == cur_auc) and (cur_auc > best_metric + cfg.min_delta)
                        if improved:
                            best_metric  = cur_auc
                            patience_ctr = 0
                            save_checkpoint(
                                Path(cfg.output_dir) / "best.pt",
                                model, optimizer, scheduler, scaler,
                                global_step, epoch, best_metric, cfg,
                                patience_ctr=patience_ctr, eval_count=eval_count,
                            )
                            logger.info(f"  → new best macro_auc {best_metric:.4f}, saved.")
                        else:
                            patience_ctr += 1
                            logger.info(
                                f"  no improvement (best {best_metric:.4f}) "
                                f"— patience {patience_ctr}/{cfg.patience}"
                            )

                        # Always refresh `last.pt` after an eval so an
                        # interrupted run resumes from the most recent
                        # training state (not just the last best).
                        save_checkpoint(
                            Path(cfg.output_dir) / "last.pt",
                            model, optimizer, scheduler, scaler,
                            global_step, epoch, best_metric, cfg,
                            patience_ctr=patience_ctr, eval_count=eval_count,
                        )

                    # Broadcast stop flag so every rank exits together.
                    stop_flag = torch.zeros(1, device=device, dtype=torch.int32)
                    if is_main:
                        if patience_ctr >= cfg.patience:
                            stop_flag[0] = 1
                            logger.info(
                                f"Early stopping at step {global_step}: "
                                f"Macro-AUC has not improved in {cfg.patience} evals."
                            )
                        if eval_count >= cfg.max_evals:
                            stop_flag[0] = 1
                            logger.info(f"Reached max_evals={cfg.max_evals}; stopping.")
                    if world_size > 1 and dist.is_initialized():
                        dist.broadcast(stop_flag, src=0)
                    if stop_flag.item() == 1:
                        should_stop = True

                    # Reset the ms/step window so the eval time doesn't
                    # poison the throughput estimate.
                    last_log_time = time.time()
                    last_log_step = global_step

                # ---- Periodic checkpoint ----
                if is_main and global_step % cfg.save_every == 0:
                    save_checkpoint(
                        Path(cfg.output_dir) / f"step_{global_step:07d}.pt",
                        model, optimizer, scheduler, scaler,
                        global_step, epoch, best_metric, cfg,
                        patience_ctr=patience_ctr, eval_count=eval_count,
                    )

        if is_main and not should_stop:
            avg_loss = epoch_loss / max(1, len(train_loader))
            accuracy = epoch_correct / max(1, epoch_masked)
            epoch_auc = macro_auc_from_buffers(epoch_probs_buf, epoch_labels_buf)
            epoch_probs_buf.clear();  epoch_labels_buf.clear()
            elapsed  = time.time() - t0_epoch
            logger.info(
                f"=== epoch {epoch+1} done | loss {avg_loss:.4f} | acc {accuracy:.4f} | "
                f"macro_auc {epoch_auc:.4f} | {fmt_time(elapsed)} ==="
            )
            save_checkpoint(
                Path(cfg.output_dir) / f"epoch_{epoch+1:03d}.pt",
                model, optimizer, scheduler, scaler,
                global_step, epoch + 1, best_metric, cfg,
                patience_ctr=patience_ctr, eval_count=eval_count,
            )
            save_checkpoint(
                Path(cfg.output_dir) / "last.pt",
                model, optimizer, scheduler, scaler,
                global_step, epoch + 1, best_metric, cfg,
                patience_ctr=patience_ctr, eval_count=eval_count,
            )

    cleanup_ddp()
    if is_main:
        total_time = time.time() - training_start_time
        logger.info(f"Training complete. total wall time: {fmt_time(total_time)}, "
                    f"evals run: {eval_count}/{cfg.max_evals}, "
                    f"best macro_auc: {best_metric:.4f}")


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
                elif attr_type == type(None):
                    setattr(cfg, k, v)
                else:
                    setattr(cfg, k, attr_type(v))

    train(cfg)
