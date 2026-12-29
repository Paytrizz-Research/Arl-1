"""Arl Chessformer — Lc0 BT4 / ICLR 2026 style encoder-only chess Transformer.

Components:
- 64 square tokens from canonical ``(B, 20, 8, 8)`` input
- Learned 2D absolute positional embeddings + Pre-RMSNorm
- Multi-Head Self-Attention with QK-Norm (``bias=False``)
- Static 2D Relative Position Bias (15 x 15 grid)
- Compact SmolGen / Geometric Attention Bias (GAB) with one shared trunk projection
- SwiGLU Feed-Forward Network
- Source-Destination Attention Policy Head (1,858 canonical moves + 66 underpromotions)
- Square-Preserving WDL Value Head (no mean pooling)
- Square-Preserving Moves-Left Head (MLH)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoding.board import NUM_INPUT_CHANNELS
from ..encoding.moves import (
    MOVE_FROM_SQUARES,
    MOVE_TO_SQUARES,
    UNDERPROMO_FILE_INDICES,
    UNDERPROMO_MOVE_INDICES,
    UNDERPROMO_TYPE_INDICES,
)
from .base import BaseChessModel, ChessModelOutput


@dataclass
class ChessformerConfig:
    in_channels: int = NUM_INPUT_CHANNELS
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    d_ff: int = 512
    dropout: float = 0.05
    smolgen_compress_dim: int = 16
    smolgen_hidden_dim: int = 128
    smolgen_gen_dim: int = 64
    policy_dim: int = 128
    value_channels: int = 32
    value_hidden: int = 128
    mlh_channels: int = 8
    mlh_hidden: int = 128
    norm_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed.to(orig_dtype)) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class CompactSmolGen(nn.Module):
    """Generates dynamic board-dependent attention biases via a shared trunk projection."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        compress_dim: int = 16,
        hidden_dim: int = 128,
        gen_dim: int = 64,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.gen_dim = gen_dim
        self.compress = nn.Linear(d_model, compress_dim, bias=False)
        self.fc1 = nn.Linear(64 * compress_dim, hidden_dim, bias=False)
        self.norm1 = RMSNorm(hidden_dim, eps=norm_eps)
        self.fc2 = nn.Linear(hidden_dim, num_heads * gen_dim, bias=False)
        self.norm2 = RMSNorm(gen_dim, eps=norm_eps)

    def forward(self, x: torch.Tensor, shared_proj: nn.Linear) -> torch.Tensor:
        # x: (B, 64, D)
        bsz = x.shape[0]
        h = self.compress(x).reshape(bsz, -1)
        h = F.silu(self.norm1(self.fc1(h)))
        h = self.fc2(h).view(bsz, self.num_heads, self.gen_dim)
        h = self.norm2(h)
        # shared_proj maps gen_dim -> 4096 (64 x 64)
        bias = shared_proj(h).view(bsz, self.num_heads, 64, 64)
        return bias


def _build_relative_position_index() -> torch.Tensor:
    """Return (64, 64) index tensor into a 15 x 15 relative coordinate table."""
    coords = torch.arange(64, dtype=torch.long)
    rows = coords >> 3
    cols = coords & 7
    dr = rows[:, None] - rows[None, :] + 7  # 0..14
    dc = cols[:, None] - cols[None, :] + 7  # 0..14
    return dr * 15 + dc  # 0..224


class ChessformerBlock(nn.Module):
    def __init__(self, cfg: ChessformerConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.num_heads != 0:
            raise ValueError(
                f"d_model ({cfg.d_model}) must be divisible by num_heads ({cfg.num_heads})"
            )
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.dropout_p = cfg.dropout

        self.norm_attn = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)

        # Static 2D relative position bias (225 relative offsets x H heads)
        self.rpe_table = nn.Parameter(torch.zeros(225, cfg.num_heads))
        # Dynamic SmolGen / GAB bias generator
        self.smolgen = CompactSmolGen(
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            compress_dim=cfg.smolgen_compress_dim,
            hidden_dim=cfg.smolgen_hidden_dim,
            gen_dim=cfg.smolgen_gen_dim,
            norm_eps=cfg.norm_eps,
        )

        self.norm_ffn = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rpe_index: torch.Tensor,
        shared_smolgen_proj: nn.Linear,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape

        # --- Self-Attention with QK-Norm + 2D RPE + Compact SmolGen ---
        h = self.norm_attn(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, 64, head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        rpe_bias = self.rpe_table[rpe_index].permute(2, 0, 1).unsqueeze(0)  # (1, H, 64, 64)
        smolgen_bias = self.smolgen(h, shared_smolgen_proj)                  # (B, H, 64, 64)
        attn_bias = (rpe_bias + smolgen_bias).to(q.dtype)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.attn_drop(self.out_proj(attn_out))

        # --- SwiGLU FFN ---
        x = x + self.ffn(self.norm_ffn(x))
        return x


class Chessformer(BaseChessModel):
    """Encoder-only Transformer chess network (Lc0 BT4 / ICLR 2026 style)."""

    def __init__(self, cfg: ChessformerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Input stem: (B, 20, 8, 8) -> (B, 64, D)
        self.input_proj = nn.Linear(cfg.in_channels, cfg.d_model, bias=False)
        self.pos_emb = nn.Parameter(torch.zeros(1, 64, cfg.d_model))
        self.stem_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.stem_drop = nn.Dropout(cfg.dropout)

        # Shared SmolGen output projection across all layers (parameter-efficient GAB)
        self.shared_smolgen_proj = nn.Linear(cfg.smolgen_gen_dim, 64 * 64, bias=False)
        self.register_buffer("rpe_index", _build_relative_position_index(), persistent=False)

        self.blocks = nn.ModuleList([ChessformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)

        # Source-Destination Attention Policy Head -> 1,858 canonical moves
        self.policy_q = nn.Linear(cfg.d_model, cfg.policy_dim, bias=False)
        self.policy_k = nn.Linear(cfg.d_model, cfg.policy_dim, bias=False)
        self.policy_scale = 1.0 / math.sqrt(cfg.policy_dim)
        # Underpromotion offsets projected from destination rank-8 square tokens (56..63)
        self.promo_proj = nn.Linear(cfg.policy_dim, 3, bias=True)

        self.register_buffer(
            "move_from_sq", torch.from_numpy(MOVE_FROM_SQUARES), persistent=False
        )
        self.register_buffer(
            "move_to_sq", torch.from_numpy(MOVE_TO_SQUARES), persistent=False
        )
        self.register_buffer(
            "underpromo_move_idx", torch.from_numpy(UNDERPROMO_MOVE_INDICES), persistent=False
        )
        self.register_buffer(
            "underpromo_file_idx", torch.from_numpy(UNDERPROMO_FILE_INDICES), persistent=False
        )
        self.register_buffer(
            "underpromo_type_idx", torch.from_numpy(UNDERPROMO_TYPE_INDICES), persistent=False
        )

        # Square-preserving WDL Value Head (no mean pooling!)
        self.value_compress = nn.Linear(cfg.d_model, cfg.value_channels, bias=False)
        self.value_fc1 = nn.Linear(64 * cfg.value_channels, cfg.value_hidden)
        self.value_fc2 = nn.Linear(cfg.value_hidden, 3)

        # Square-preserving Moves-Left Head (MLH)
        self.mlh_compress = nn.Linear(cfg.d_model, cfg.mlh_channels, bias=False)
        self.mlh_fc1 = nn.Linear(64 * cfg.mlh_channels, cfg.mlh_hidden)
        self.mlh_fc2 = nn.Linear(cfg.mlh_hidden, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Keep shared SmolGen projection scaled gently so early attention stays stable
        nn.init.normal_(self.shared_smolgen_proj.weight, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> ChessModelOutput:
        # x: (B, 20, 8, 8) -> (B, 64, 20)
        bsz = x.shape[0]
        tokens = x.flatten(2).transpose(1, 2)
        h = self.input_proj(tokens) + self.pos_emb
        h = self.stem_drop(self.stem_norm(h))

        for blk in self.blocks:
            h = blk(h, self.rpe_index, self.shared_smolgen_proj)
        h = self.final_norm(h)

        # --- Source-Destination Attention Policy Head ---
        pq = self.policy_q(h)  # (B, 64, d_pol)
        pk = self.policy_k(h)  # (B, 64, d_pol)
        pair_scores = torch.bmm(pq, pk.transpose(1, 2)) * self.policy_scale  # (B, 64, 64)
        policy_logits = pair_scores[:, self.move_from_sq, self.move_to_sq]   # (B, 1858)

        # Add learned underpromotion bias (N, B, R) from destination rank-8 keys
        promo_bias = self.promo_proj(pk[:, 56:64, :])  # (B, 8, 3)
        under_offsets = promo_bias[:, self.underpromo_file_idx, self.underpromo_type_idx]
        policy_logits = policy_logits.clone()
        policy_logits[:, self.underpromo_move_idx] = (
            policy_logits[:, self.underpromo_move_idx] + under_offsets
        )

        # --- Square-Preserving WDL Value Head ---
        v = F.silu(self.value_compress(h)).reshape(bsz, -1)
        v = F.silu(self.value_fc1(v))
        wdl_logits = self.value_fc2(v)

        # --- Square-Preserving Moves-Left Head ---
        ml = F.silu(self.mlh_compress(h)).reshape(bsz, -1)
        ml = F.silu(self.mlh_fc1(ml))
        mlh = F.softplus(self.mlh_fc2(ml))

        return ChessModelOutput(
            policy_logits=policy_logits,
            wdl_logits=wdl_logits,
            mlh=mlh,
        )
