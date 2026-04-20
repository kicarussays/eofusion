"""
SNP BERT Model
- Tokenizes SNP genotype values (0/1/2/3/MASK) as tokens
- Positional embedding = haplotype group ID + SNP position in haplotype + chromosome
- Transformer encoder (BERT-style) trained with Masked Language Modeling (MLM)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ============================================================
# Config
# ============================================================

@dataclass
class SNPBertConfig:
    # Vocabulary
    # 0: hom-ref, 1: het, 2: hom-alt, 3: missing, 4: [MASK], 5: [CLS]
    vocab_size: int = 6
    missing_token_id: int = 3
    mask_token_id: int = 4
    cls_token_id: int = 5

    # Model dimensions: 6L / 768d / 12h (head_dim = 64).
    # A single training/inference chunk of 8,192 SNPs + [CLS] is passed through
    # the encoder; the [CLS] hidden state is the 768-dim per-chunk / per-sample
    # representation.
    hidden_size: int = 768
    num_hidden_layers: int = 6
    num_attention_heads: int = 12
    intermediate_size: int = 3_072   # 4 × hidden_size

    # Dropout
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1

    # Positional embedding sizes (set from data)
    # Haplotype IDs are per-chromosome (reset to 0 each chr). Max per-chr hap
    # index observed = 11,998, so table size = 11,999. A haplotype is uniquely
    # identified only by the (chr_id, haplotype_id) pair; chr_embeddings therefore
    # carry load-bearing information, not just a coarse chromosome tag.
    num_haplotype_groups: int = 11_999    # per-chr hap index range 0 ~ 11,998
    max_snp_pos_in_hap: int = 237         # index range 0 ~ 236 (verified: max=236)
    num_chromosomes: int = 23             # 0 reserved for [CLS], 1 ~ 22 for real chrs

    # Sequence:
    #   Training: each sample gets a single random-start window of length `chunk_size`
    #     drawn uniformly from [0, total_snps − chunk_size] — no chunk grid, no padding.
    #     Output: (batch, 768) from the [CLS] hidden state.
    #   Inference (full-genome rep): tile non-overlapping, last chunk padded.
    #     n_chunks = ⌈583,854 / 8,192⌉ = 72
    chunk_size: int = 8_192
    num_chunks_per_patient: int = 72
    total_snps: int = 583_854

    # Misc
    layer_norm_eps: float = 1e-12
    gradient_checkpointing: bool = False


# ============================================================
# Embeddings
# ============================================================

class SNPBertEmbeddings(nn.Module):
    """
    embedding(token) + embedding(haplotype_group) + embedding(snp_pos_in_hap) + embedding(chr)

    Pre-norm architecture: LayerNorm is applied inside each encoder layer (norm1/norm2)
    and a final LayerNorm is applied after the encoder stack. An extra LayerNorm on the
    embeddings is therefore redundant and can distort the initial residual stream, so
    we drop it here.
    """

    def __init__(self, config: SNPBertConfig):
        super().__init__()
        H = config.hidden_size

        self.token_embeddings    = nn.Embedding(config.vocab_size, H)
        self.haplotype_embeddings = nn.Embedding(config.num_haplotype_groups, H)
        self.snp_pos_embeddings  = nn.Embedding(config.max_snp_pos_in_hap, H)
        self.chr_embeddings      = nn.Embedding(config.num_chromosomes, H, padding_idx=0)

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self._init_weights()

    def _init_weights(self):
        for emb in [self.token_embeddings, self.haplotype_embeddings,
                    self.snp_pos_embeddings, self.chr_embeddings]:
            nn.init.normal_(emb.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,       # (B, L) int, values 0-4
        haplotype_ids: torch.Tensor,   # (B, L) int, values 0 ~ 11,998 (per-chromosome)
        snp_pos_ids: torch.Tensor,     # (B, L) int, values 0 ~ 236
        chr_ids: torch.Tensor,         # (B, L) int, values 1 ~ 22 (0 reserved for [CLS])
    ) -> torch.Tensor:
        x = (
            self.token_embeddings(input_ids)
            + self.haplotype_embeddings(haplotype_ids)
            + self.snp_pos_embeddings(snp_pos_ids)
            + self.chr_embeddings(chr_ids)
        )
        return self.dropout(x)


# ============================================================
# Transformer blocks
# ============================================================

class SNPBertAttention(nn.Module):
    """Multi-head self-attention using F.scaled_dot_product_attention (Flash Attention when available)."""

    def __init__(self, config: SNPBertConfig):
        super().__init__()
        assert config.hidden_size % config.num_attention_heads == 0

        self.num_heads = config.num_attention_heads
        self.head_dim  = config.hidden_size // config.num_attention_heads
        self.attn_drop = config.attention_probs_dropout_prob

        self.qkv  = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=True)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.proj_drop = nn.Dropout(config.hidden_dropout_prob)

        nn.init.normal_(self.qkv.weight,  std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape

        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)                  # each (B, L, H, D)
        q = q.transpose(1, 2)                         # (B, H, L, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dropout_p = self.attn_drop if self.training else 0.0
        # Uses Flash Attention automatically when available (PyTorch >= 2.0)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)

        attn_out = attn_out.transpose(1, 2).reshape(B, L, C)
        return self.proj_drop(self.proj(attn_out))


class SNPBertLayer(nn.Module):
    """Single BERT layer: Attention + FFN, both with pre/post LayerNorm."""

    def __init__(self, config: SNPBertConfig):
        super().__init__()
        H = config.hidden_size

        self.attn     = SNPBertAttention(config)
        self.norm1    = nn.LayerNorm(H, eps=config.layer_norm_eps)
        self.norm2    = nn.LayerNorm(H, eps=config.layer_norm_eps)
        self.ffn      = nn.Sequential(
            nn.Linear(H, config.intermediate_size),
            nn.GELU(),
            nn.Linear(config.intermediate_size, H),
            nn.Dropout(config.hidden_dropout_prob),
        )

        for layer in self.ffn:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class SNPBertEncoder(nn.Module):

    def __init__(self, config: SNPBertConfig):
        super().__init__()
        self.layers = nn.ModuleList([SNPBertLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = config.gradient_checkpointing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x


# ============================================================
# Base model
# ============================================================

class SNPBertModel(nn.Module):
    """
    Bare BERT encoder. Returns hidden states of all tokens.
    For chunk-level representation, use mean pooling over all tokens.
    """

    def __init__(self, config: SNPBertConfig):
        super().__init__()
        self.config     = config
        self.embeddings = SNPBertEmbeddings(config)
        self.encoder    = SNPBertEncoder(config)
        self.norm       = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,      # (B, L)
        haplotype_ids: torch.Tensor,  # (B, L)
        snp_pos_ids: torch.Tensor,    # (B, L)
        chr_ids: torch.Tensor,        # (B, L)
    ) -> torch.Tensor:
        x = self.embeddings(input_ids, haplotype_ids, snp_pos_ids, chr_ids)
        x = self.encoder(x)
        x = self.norm(x)
        return x  # (B, L, hidden_size)

    def get_chunk_representation(
        self,
        input_ids: torch.Tensor,
        haplotype_ids: torch.Tensor,
        snp_pos_ids: torch.Tensor,
        chr_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Chunk representation = hidden state at position 0 ([CLS] token).

        Expects the dataset to have prepended [CLS] as the first token of the
        sequence (positional metadata for that slot = 0 for all three fields).
        For full-genome inference, tile 72 non-overlapping chunks of 8,192 SNPs
        and concatenate the per-chunk [CLS] reps → 72 × 768 = 55,296-dim.
        """
        hidden = self.forward(input_ids, haplotype_ids, snp_pos_ids, chr_ids)  # (B, L, H)
        return hidden[:, 0]                                                    # (B, H)


# ============================================================
# MLM head
# ============================================================

class SNPBertMLMHead(nn.Module):

    def __init__(self, config: SNPBertConfig):
        super().__init__()
        H = config.hidden_size
        # Predict the 4 genotype classes (0: hom-ref, 1: het, 2: hom-alt, 3: missing).
        # Special tokens [MASK] (4) and [CLS] (5) are never prediction targets —
        # labels at those positions are -100 and CE ignores them.
        num_genotype_classes = 4

        self.dense      = nn.Linear(H, H)
        self.activation = nn.GELU()
        self.norm       = nn.LayerNorm(H, eps=config.layer_norm_eps)
        self.decoder    = nn.Linear(H, num_genotype_classes, bias=True)

        nn.init.normal_(self.dense.weight,   std=0.02)
        nn.init.normal_(self.decoder.weight, std=0.02)
        nn.init.zeros_(self.dense.bias)
        nn.init.zeros_(self.decoder.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.dense(hidden_states))
        x = self.norm(x)
        return self.decoder(x)  # (B, L, 4)


# ============================================================
# Full MLM model
# ============================================================

class SNPBertForMLM(nn.Module):
    """
    SNP BERT + MLM head for pretraining.

    IMPORTANT — DataLoader-side masking rules:
      - Only positions with input_ids in {0, 1, 2} are eligible for masking.
        Positions where input_ids == 3 (missing) MUST be excluded from the masking
        candidate set; predicting "missing" from context adds only noise.
      - `labels` should be set to -100 at every position that is not a masking target
        (including all missing positions), so CE loss ignores them.
      - Standard BERT masking recipe on the eligible set:
            80% → replace with [MASK] (token id 4)
            10% → replace with a random token in {0, 1, 2}
            10% → keep original
        Apply to 30% of eligible (non-missing) positions, per project plan.
    """

    def __init__(self, config: SNPBertConfig):
        super().__init__()
        self.bert = SNPBertModel(config)
        self.mlm_head = SNPBertMLMHead(config)

    def forward(
        self,
        input_ids: torch.Tensor,       # (B, L)  values: 0-4
        haplotype_ids: torch.Tensor,   # (B, L)
        snp_pos_ids: torch.Tensor,     # (B, L)
        chr_ids: torch.Tensor,         # (B, L)
        labels: torch.Tensor = None,   # (B, L)  values: 0-3 at masked positions, -100 elsewhere
    ) -> dict:
        hidden = self.bert(input_ids, haplotype_ids, snp_pos_ids, chr_ids)  # (B, L, H)
        logits = self.mlm_head(hidden)                                       # (B, L, 4)

        output = {"logits": logits, "hidden_states": hidden}

        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
            output["loss"] = loss

        return output

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
