"""
SNP BERT Dataset
- Loads genotype from memmap (486,748 × 583,854, uint8)
- Randomly selects one chunk of `chunk_size` SNPs per sample per step
- Applies MLM masking (30%: 80% MASK / 10% random / 10% keep)
- Returns haplotype, snp-in-hap, and chromosome positional IDs
"""

import math

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


CLS_TOKEN       = 5
MASK_TOKEN      = 4
MISSING_TOKEN   = 3
NUM_REAL_TOKENS = 4   # 0, 1, 2, 3  (logits dim — missing is a valid class but never masked)
NUM_OBSERVED_TOKENS = 3   # 0, 1, 2  — random-token replacement draws from this set only


class SNPBertDataset(Dataset):
    """
    Training-time dataset. Each __getitem__ returns a window of exactly
    `chunk_size` SNPs whose start position is drawn uniformly at random from
    [0, n_snps − chunk_size]. No chunk grid, no padding, fully random.
    """

    def __init__(
        self,
        geno_path: str,                  # path to genotype_all.dat
        geno_shape: tuple,               # (n_samples, n_snps)
        sample_indices: np.ndarray,      # indices into geno rows for this split
        haplotype_ids: np.ndarray,       # (n_snps,) int32
        snp_pos_ids: np.ndarray,         # (n_snps,) int32  — position in haplotype
        chr_ids: np.ndarray,             # (n_snps,) int8   — chromosome 1~22
        chunk_size: int = 8192,
        mask_prob: float = 0.30,
        mask_token_ratio: float = 0.80,
        random_token_ratio: float = 0.10,
        seed: int = None,
    ):
        self.geno_path     = geno_path
        self.geno_shape    = geno_shape
        self.sample_indices = sample_indices
        self.chunk_size    = chunk_size
        self.mask_prob     = mask_prob
        self.mask_token_ratio   = mask_token_ratio
        self.random_token_ratio = random_token_ratio

        # Metadata — small enough to keep in memory
        self.haplotype_ids = haplotype_ids.astype(np.int32)
        self.snp_pos_ids   = snp_pos_ids.astype(np.int32)
        self.chr_ids       = chr_ids.astype(np.int32)   # keep as int32 for torch

        self.n_snps = geno_shape[1]
        if self.n_snps < chunk_size:
            raise ValueError(
                f"chunk_size ({chunk_size}) exceeds n_snps ({self.n_snps})."
            )
        self.max_start = self.n_snps - chunk_size   # inclusive upper bound for start

        self._rng = np.random.default_rng(seed)

        # Memmap opened lazily in each worker to avoid multiprocessing issues
        self._geno = None

    # ------------------------------------------------------------------
    # Memmap — opened once per worker process
    # ------------------------------------------------------------------

    def _open_geno(self):
        if self._geno is None:
            self._geno = np.memmap(
                self.geno_path,
                dtype=np.uint8,
                mode="r",
                shape=self.geno_shape,
            )

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> dict:
        self._open_geno()

        # Random start position uniformly in [0, max_start]; the SNP window
        # always has exactly `chunk_size` valid SNPs. A [CLS] token is then
        # prepended, so the final sequence length is `chunk_size + 1`.
        start = int(self._rng.integers(0, self.max_start + 1))
        end   = start + self.chunk_size

        row  = self.sample_indices[idx]
        geno = self._geno[row, start:end].astype(np.int64)              # (chunk_size,)

        hap_ids = self.haplotype_ids[start:end].astype(np.int64)
        pos_ids = self.snp_pos_ids[start:end].astype(np.int64)
        chr_arr = self.chr_ids[start:end].astype(np.int64)

        # Apply MLM masking to the SNP portion only
        input_ids, labels = self._apply_masking(geno, valid_length=self.chunk_size)

        # Prepend [CLS]. Its positional IDs are all 0 (padding_idx for chr;
        # haplotype group 0 and snp_pos 0 are reserved slots the model can
        # specialize for [CLS] via gradient descent). Label = -100 so the MLM
        # head never tries to predict it.
        input_ids = np.concatenate([[CLS_TOKEN], input_ids])
        hap_ids   = np.concatenate([[0], hap_ids])
        pos_ids   = np.concatenate([[0], pos_ids])
        chr_arr   = np.concatenate([[0], chr_arr])
        labels    = np.concatenate([[-100], labels])

        return {
            "input_ids":    torch.from_numpy(input_ids).long(),
            "haplotype_ids": torch.from_numpy(hap_ids).long(),
            "snp_pos_ids":  torch.from_numpy(pos_ids).long(),
            "chr_ids":      torch.from_numpy(chr_arr).long(),
            "labels":       torch.from_numpy(labels).long(),
            "start":        start,
            "sample_idx":   row,
        }

    # ------------------------------------------------------------------
    # MLM masking
    # ------------------------------------------------------------------

    def _apply_masking(
        self, geno: np.ndarray, valid_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Standard BERT masking restricted to OBSERVED genotype positions.

        Eligibility rules:
          • Position is within the valid (non-padded) region  (idx < valid_length)
          • Token is observed genotype, i.e. in {0, 1, 2}     (value != 3 missing)

        labels: -100 everywhere except selected positions, which keep original value (0-2).
        Missing-token positions are never masked and never contribute to loss, since
        predicting "missing" from context only injects noise.
        """
        L = len(geno)
        input_ids = geno.copy()
        labels    = np.full(L, -100, dtype=np.int64)

        # Eligible = inside valid region AND not a missing token
        eligible = np.zeros(L, dtype=bool)
        eligible[:valid_length] = True
        eligible &= (geno != MISSING_TOKEN)

        selected_pool = np.where(eligible)[0]
        n_eligible    = selected_pool.size
        if n_eligible == 0:
            return input_ids, labels   # degenerate chunk (all missing / all padded)

        n_mask = max(1, int(n_eligible * self.mask_prob))
        n_mask = min(n_mask, n_eligible)
        selected = self._rng.choice(selected_pool, size=n_mask, replace=False)

        labels[selected] = geno[selected]   # store original token as prediction target

        # Partition selected positions into [MASK]/random/keep per 80/10/10
        shuffled     = self._rng.permutation(selected)
        n_mask_token = int(round(n_mask * self.mask_token_ratio))
        n_random     = int(round(n_mask * self.random_token_ratio))
        # keep: remainder = n_mask - n_mask_token - n_random

        mask_positions   = shuffled[:n_mask_token]
        random_positions = shuffled[n_mask_token: n_mask_token + n_random]

        input_ids[mask_positions]   = MASK_TOKEN
        # Random replacement draws only from observed tokens {0,1,2} — replacing with
        # the missing token (3) would defeat the point of excluding missings above.
        input_ids[random_positions] = self._rng.integers(
            0, NUM_OBSERVED_TOKENS, size=len(random_positions)
        )

        return input_ids, labels


# ============================================================
# Inference dataset — iterates all chunks for a set of samples
# ============================================================

class SNPBertInferenceDataset(Dataset):
    """
    Iterates over all chunks × all samples. No masking.
    Used to extract full-genome representations.
    """

    def __init__(
        self,
        geno_path: str,
        geno_shape: tuple,
        sample_indices: np.ndarray,
        haplotype_ids: np.ndarray,
        snp_pos_ids: np.ndarray,
        chr_ids: np.ndarray,
        chunk_size: int = 8192,
    ):
        self.geno_path     = geno_path
        self.geno_shape    = geno_shape
        self.sample_indices = sample_indices
        self.chunk_size    = chunk_size

        self.haplotype_ids = haplotype_ids.astype(np.int32)
        self.snp_pos_ids   = snp_pos_ids.astype(np.int32)
        self.chr_ids       = chr_ids.astype(np.int32)

        self.n_snps   = geno_shape[1]
        self.n_chunks = (self.n_snps + chunk_size - 1) // chunk_size
        self._geno    = None

    def _open_geno(self):
        if self._geno is None:
            self._geno = np.memmap(
                self.geno_path, dtype=np.uint8, mode="r", shape=self.geno_shape
            )

    def __len__(self) -> int:
        return len(self.sample_indices) * self.n_chunks

    def __getitem__(self, idx: int) -> dict:
        self._open_geno()
        sample_pos = idx // self.n_chunks
        chunk_idx  = idx %  self.n_chunks

        start  = chunk_idx * self.chunk_size
        end    = min(start + self.chunk_size, self.n_snps)
        length = end - start

        row  = self.sample_indices[sample_pos]
        geno = self._geno[row, start:end].astype(np.int64)

        hap_ids = self.haplotype_ids[start:end].astype(np.int64)
        pos_ids = self.snp_pos_ids[start:end].astype(np.int64)
        chr_arr = self.chr_ids[start:end].astype(np.int64)

        if length < self.chunk_size:
            pad = self.chunk_size - length
            geno    = np.pad(geno,    (0, pad), constant_values=3)
            hap_ids = np.pad(hap_ids, (0, pad), constant_values=0)
            pos_ids = np.pad(pos_ids, (0, pad), constant_values=0)
            chr_arr = np.pad(chr_arr, (0, pad), constant_values=0)

        # Prepend [CLS] for parity with training-time sequences
        geno    = np.concatenate([[CLS_TOKEN], geno])
        hap_ids = np.concatenate([[0], hap_ids])
        pos_ids = np.concatenate([[0], pos_ids])
        chr_arr = np.concatenate([[0], chr_arr])

        return {
            "input_ids":    torch.from_numpy(geno).long(),
            "haplotype_ids": torch.from_numpy(hap_ids).long(),
            "snp_pos_ids":  torch.from_numpy(pos_ids).long(),
            "chr_ids":      torch.from_numpy(chr_arr).long(),
            "chunk_idx":    chunk_idx,
            "sample_idx":   row,
        }


# ============================================================
# Chromosome-aware inference dataset — evenly-overlapping chunks, no padding
# ============================================================

class SNPBertChrInferenceDataset(Dataset):
    """
    Per-chromosome chunking for sub-representation extraction.

    For each chromosome 1..22, the SNPs are split into
    ⌈n_snps_chr / chunk_size⌉ chunks of EXACTLY `chunk_size` SNPs. To avoid
    padding the tail, chunks are placed at evenly-spaced starts so consecutive
    chunks overlap by a constant amount; the first chunk starts at the first
    SNP of the chromosome and the last chunk ends at the last SNP. With the
    project's SNP layout (583,854 SNPs, 8,192 chunk size), this produces
    n_chunks_per_patient = 82.

    No masking is applied — outputs are meant for forward-pass-only inference
    where the [CLS] hidden state is taken as the chunk representation.

    __getitem__ returns one (sample, chunk) pair so that each call drives a
    single transformer forward. Use DataLoader(shuffle=False) to keep writes
    to a pre-allocated output array deterministic.
    """

    def __init__(
        self,
        geno_path: str,
        geno_shape: tuple,
        sample_indices: np.ndarray,
        haplotype_ids: np.ndarray,
        snp_pos_ids: np.ndarray,
        chr_ids: np.ndarray,
        chunk_size: int = 8192,
    ):
        self.geno_path     = geno_path
        self.geno_shape    = geno_shape
        self.sample_indices = sample_indices
        self.chunk_size    = chunk_size

        self.haplotype_ids = haplotype_ids.astype(np.int32)
        self.snp_pos_ids   = snp_pos_ids.astype(np.int32)
        self.chr_ids       = chr_ids.astype(np.int32)
        self.n_snps        = geno_shape[1]

        # Build chunk plan once. Each entry holds the absolute SNP indices
        # (length = chunk_size) into the full-genome arrays for one chunk.
        self.chunk_plan = self._build_chunk_plan(self.chr_ids, chunk_size)
        self.n_chunks_per_patient = len(self.chunk_plan)

        # Stack absolute indices into a (n_chunks, chunk_size) int32 array for
        # fast per-chunk fancy indexing into geno / metadata arrays.
        self._abs_indices = np.stack(
            [p["abs_indices"] for p in self.chunk_plan], axis=0
        ).astype(np.int64)

        self._geno = None

    @staticmethod
    def _build_chunk_plan(chr_ids: np.ndarray, chunk_size: int) -> list:
        """
        Returns a list of dicts (one per chunk):
            { "chr": int, "abs_indices": np.ndarray of shape (chunk_size,) }
        Chunks are ordered by chromosome (1..22), then by start position.
        Within each chromosome, n_chunks = ⌈n_snps / chunk_size⌉; chunks are
        placed at starts evenly spaced over [0, n_snps − chunk_size] so the
        union of chunk windows covers the whole chromosome with no padding.
        """
        plan = []
        for c in range(1, 23):
            positions = np.where(chr_ids == c)[0]
            n = positions.size
            if n == 0:
                continue
            if n < chunk_size:
                raise ValueError(
                    f"chromosome {c} has only {n} SNPs, fewer than "
                    f"chunk_size={chunk_size}; overlap-without-padding requires "
                    f"n_snps_chr ≥ chunk_size."
                )
            n_chunks = math.ceil(n / chunk_size)
            if n_chunks == 1:
                starts = [0]
            else:
                stride = (n - chunk_size) / (n_chunks - 1)
                starts = [int(round(i * stride)) for i in range(n_chunks)]
            for s in starts:
                plan.append({
                    "chr":         c,
                    "abs_indices": positions[s : s + chunk_size],
                })
        return plan

    def _open_geno(self):
        if self._geno is None:
            self._geno = np.memmap(
                self.geno_path, dtype=np.uint8, mode="r", shape=self.geno_shape
            )

    def __len__(self) -> int:
        return len(self.sample_indices) * self.n_chunks_per_patient

    def __getitem__(self, idx: int) -> dict:
        self._open_geno()
        sample_pos = idx // self.n_chunks_per_patient
        chunk_idx  = idx %  self.n_chunks_per_patient

        abs_idx = self._abs_indices[chunk_idx]
        row     = int(self.sample_indices[sample_pos])

        geno    = self._geno[row, abs_idx].astype(np.int64)
        hap_ids = self.haplotype_ids[abs_idx].astype(np.int64)
        pos_ids = self.snp_pos_ids[abs_idx].astype(np.int64)
        chr_arr = self.chr_ids[abs_idx].astype(np.int64)

        # Prepend [CLS]; positional fields use the reserved 0 slot.
        geno    = np.concatenate([[CLS_TOKEN], geno])
        hap_ids = np.concatenate([[0], hap_ids])
        pos_ids = np.concatenate([[0], pos_ids])
        chr_arr = np.concatenate([[0], chr_arr])

        return {
            "input_ids":     torch.from_numpy(geno).long(),
            "haplotype_ids": torch.from_numpy(hap_ids).long(),
            "snp_pos_ids":   torch.from_numpy(pos_ids).long(),
            "chr_ids":       torch.from_numpy(chr_arr).long(),
            "sample_pos":    sample_pos,
            "chunk_idx":     chunk_idx,
            "sample_idx":    row,
        }


# ============================================================
# DataLoader factory
# ============================================================

def _worker_init_fn(worker_id: int) -> None:
    """
    Reseed each worker's numpy RNG. Without this, fork-spawned workers inherit
    an identical `_rng` state from the parent process, so parallel calls to
    __getitem__ across workers would produce correlated random-start / masking
    patterns until each worker's RNG naturally diverges.

    `torch.initial_seed()` inside a worker already returns a distinct per-worker,
    per-epoch seed (base_seed + worker_id, shifted by DataLoader each epoch), so
    we use it directly rather than stacking `+ worker_id` on top.
    """
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    seed = torch.initial_seed() % (2 ** 32)
    info.dataset._rng = np.random.default_rng(seed)


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 8,
    pin_memory: bool = True,
    sampler=None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
        drop_last=False,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )
