"""V4 Joint Relational Value + V_shop + Dueling Counterfactual Q + Policy + Multi-Horizon Network.

100% standalone inside `balatro_ai.solver_v4` (zero legacy `solver`/`train`/`solver_v3` imports)
and 100% CUDA-Graph-safe across all inference paths (zero `.item()`, `.tolist()`, or dynamic CPU
control flow).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from balatro_ai.engine.cards import GameState
from balatro_ai.solver_v2.fast_sim import CombatStats
from balatro_ai.solver_v2.features import (
    BLIND_VOCAB_SIZE,
    CONS_VOCAB_SIZE,
    JOKER_VOCAB,
    JOKER_VOCAB_SIZE,
    MAX_CONSUMABLES,
    MAX_JOKERS,
    NUM_HANDS,
    NUM_VOUCHERS,
    SIM_DIM,
)
from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM, joker_semantic_vec
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    ACT_TYPE_MAP,
    A_MAX_V4,
    DEC_CTX_V4,
    N_ACT_TYPES,
    N_BOOSTER_KINDS,
    N_EDITIONS,
    N_ENH,
    N_RARITIES,
    N_SEALS,
    N_STICKERS,
    N_SUITS,
    N_TAGS,
    N_VOUCHERS,
)
from balatro_ai.solver_v4.features_v4 import (
    NUM_V4_STATE_TOKENS,
    V4_DECK_DIM,
    V4_FEATURE_VERSION,
    V4_GLOBAL_DIM,
    V4_JOKER_NUM_DIM,
    V4_META_DIM,
    V4_PACK_HAND_DIM,
    encode_v4_states_batch,
)

# Exact exit/baseline action-type IDs pinned to `action_space_v4.ACT_TYPE_MAP`.
ACT_NEXT_ROUND: int = ACT_TYPE_MAP["next_round"]
ACT_PACK_SKIP: int = ACT_TYPE_MAP["pack_skip"]
ACT_SELECT_BLIND: int = ACT_TYPE_MAP["select_blind"]

# FP16/BF16/FP32-safe additive mask value (`-1e4` fits cleanly in FP16 with `exp(-1e4) == 0`).
_MASK_NEG: float = -1e4

# State token layout (L = 30) matching `features_v4.py`'s `pad_mask (30,)` 100% exactly:
#   0      : [CLS]
#   1      : Global (72) + Full-Deck Summary (28)
#   2      : Boss Blind ID embedding
#   3      : Owned Vouchers (32)
#   4..15  : 12 Hand-Type tokens (12, 6) + learned hand_pos_emb
#   16..23 : 8 Joker slots (masked by pad_mask[:, 16:24])
#   24..27 : 4 Consumable slots (masked by pad_mask[:, 24:28])
#   28     : Meta / Tags / Fool / Skip-Tags token (meta_feats[64] + cons_id_emb + tag_emb[2])
#   29     : Pack Live-Hand token (pack_hand_feats[24], masked by pad_mask[:, 29])
_HAND_OFF: int = 4
_JOKER_OFF: int = 16
_CONS_OFF: int = 24
_JOKER_PAIR_DIM: int = JOKER_SEM_DIM + 6  # sem(20) + live scalars[:3] + V4 dynamics[11:14]

V4_ARCH_PRESETS: Dict[str, Dict[str, Any]] = {
    "v4_sw192": {
        "d_model": 192,
        "n_heads": 6,
        "n_state_layers": 4,
        "n_action_layers": 3,
        "arch_kind": "swiglu",
        "drop_path": 0.05,
    },
    "v4_eq160": {
        "d_model": 160,
        "n_heads": 5,
        "n_state_layers": 5,
        "n_action_layers": 3,
        "arch_kind": "equivariant",
        "drop_path": 0.05,
    },
    "v4_wide224": {
        "d_model": 224,
        "n_heads": 7,
        "n_state_layers": 3,
        "n_action_layers": 2,
        "arch_kind": "swiglu_film",
        "drop_path": 0.05,
    },
    "v4_deep128": {
        "d_model": 128,
        "n_heads": 4,
        "n_state_layers": 6,
        "n_action_layers": 3,
        "arch_kind": "equivariant",
        "drop_path": 0.10,
    },
}

_VALID_ARCH_KINDS = frozenset({"swiglu", "equivariant", "swiglu_film"})


def _build_joker_sem_table() -> torch.Tensor:
    """Build `(JOKER_VOCAB_SIZE, JOKER_SEM_DIM)` semantic lookup table (row 0 = zeros)."""
    tbl = torch.zeros((JOKER_VOCAB_SIZE, JOKER_SEM_DIM), dtype=torch.float32)
    for key, idx in JOKER_VOCAB.items():
        tbl[idx] = torch.from_numpy(np.asarray(joker_semantic_vec(key), dtype=np.float32))
    return tbl


def _gather_with_zero(tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Prepend a zero vector at index 0 and gather `(B, A, D)` from `(B, N, D)` by 1-based `idx (B, A)`."""
    B, N, D = tokens.shape
    table = torch.cat([torch.zeros((B, 1, D), dtype=tokens.dtype, device=tokens.device), tokens], dim=1)
    return torch.gather(table, 1, idx.clamp(0, N).unsqueeze(-1).expand(-1, -1, D))


def _match_dtype(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == ref.dtype else x.to(dtype=ref.dtype)


def _drop_path(x: torch.Tensor, drop_p: float, training: bool) -> torch.Tensor:
    if not training or drop_p <= 0.0:
        return x
    keep = 1.0 - drop_p
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep).div_(keep)
    return x * mask


def _sanitize_meta(val: Any) -> Any:
    """Recursively convert metadata to `torch.load(..., weights_only=True)`-safe primitives."""
    if isinstance(val, dict):
        return {str(k): _sanitize_meta(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_meta(v) for v in val]
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


class GatedStateLayer(nn.Module):
    """Pre-LN Gated Transformer block over `L = 30` state tokens (SwiGLU / GELU / Context-FiLM)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_ff: int,
        dropout: float = 0.05,
        swiglu: bool = True,
        use_film: bool = False,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_drop_p = float(dropout)
        self.swiglu = bool(swiglu)
        self.use_film = bool(use_film)
        self.drop_path_p = float(drop_path)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * int(dim_ff) if self.swiglu else int(dim_ff))
        self.ff2 = nn.Linear(int(dim_ff), self.d_model)
        self.drop = nn.Dropout(dropout)
        self.gate_attn = nn.Parameter(torch.full((self.d_model,), -0.5))
        self.gate_ffn = nn.Parameter(torch.full((self.d_model,), -0.5))

        if self.use_film:
            self.film_mod: Optional[nn.Linear] = nn.Linear(self.d_model, 2 * self.d_model)
            nn.init.normal_(self.film_mod.weight, std=1e-3)
            nn.init.zeros_(self.film_mod.bias)
        else:
            self.film_mod = None

    def _ff_act(self, h: torch.Tensor) -> torch.Tensor:
        if self.swiglu:
            g, u = h.chunk(2, dim=-1)
            return F.silu(g) * u
        return F.gelu(h)

    def forward(
        self,
        src: torch.Tensor,
        attn_mask: torch.Tensor,
        cls_only: bool = False,
        film_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = src.shape
        H, hd = self.n_heads, self.head_dim
        nx = self.norm1(src)
        dp = self.attn_drop_p if self.training else 0.0

        if cls_only:
            q = F.linear(nx[:, :1, :], self.qkv.weight[:D], self.qkv.bias[:D]).view(B, 1, H, hd).transpose(1, 2)
            kv = F.linear(nx, self.qkv.weight[D:], self.qkv.bias[D:]).view(B, L, 2, H, hd).transpose(1, 3)
            attn_out = F.scaled_dot_product_attention(
                q, kv[:, :, 0], kv[:, :, 1], attn_mask=attn_mask.to(dtype=q.dtype), dropout_p=dp
            )
            attn_out = attn_out.transpose(1, 2).reshape(B, 1, D)
            res = src[:, :1, :]
        else:
            qkv = self.qkv(nx).view(B, L, 3, H, hd).transpose(1, 3)
            attn_out = F.scaled_dot_product_attention(
                qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], attn_mask=attn_mask.to(dtype=qkv.dtype), dropout_p=dp
            )
            attn_out = attn_out.transpose(1, 2).reshape(B, L, D)
            res = src

        ao = self.out_proj(attn_out)
        if self.training:
            ao = self.drop(ao)
        x = res + _drop_path(torch.sigmoid(self.gate_attn).to(dtype=ao.dtype) * ao, self.drop_path_p, self.training)

        h2 = self.norm2(x)
        if self.film_mod is not None and film_ctx is not None:
            gamma, beta = self.film_mod(film_ctx.to(dtype=h2.dtype)).chunk(2, dim=-1)
            h2 = h2 * (1.0 + 0.5 * torch.tanh(gamma.unsqueeze(1))) + beta.unsqueeze(1)
        fo = self.ff2(self._ff_act(self.ff1(h2)))
        if self.training:
            fo = self.drop(fo)
        return x + _drop_path(torch.sigmoid(self.gate_ffn).to(dtype=fo.dtype) * fo, self.drop_path_p, self.training)


class GatedStateEncoder(nn.Module):
    """Stack of `n_state_layers` Pre-LN Gated Transformer layers over `L = 30` state tokens."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_ff: int,
        n_layers: int,
        dropout: float = 0.05,
        swiglu: bool = True,
        use_film: bool = False,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            GatedStateLayer(
                d_model=d_model,
                n_heads=n_heads,
                dim_ff=dim_ff,
                dropout=dropout,
                swiglu=swiglu,
                use_film=use_film,
                drop_path=float(drop_path) * (i / max(1, n_layers - 1)),
            )
            for i in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        src: torch.Tensor,
        safe_pad_mask: torch.Tensor,
        return_cls_only: bool = False,
        pair_bias: Optional[torch.Tensor] = None,
        film_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # `safe_pad_mask` always has `safe_pad_mask[:, 0] == False`, guaranteeing every row has >= 1 valid key.
        cls_mask = safe_pad_mask.unsqueeze(1).unsqueeze(2).to(dtype=src.dtype) * _MASK_NEG
        if pair_bias is not None:
            right_pad = NUM_V4_STATE_TOKENS - (_JOKER_OFF + MAX_JOKERS)
            pair_pad = F.pad(pair_bias.to(dtype=src.dtype), (_JOKER_OFF, right_pad, _JOKER_OFF, right_pad))
            full_mask = cls_mask + pair_pad
        else:
            full_mask = cls_mask

        n_layers = len(self.layers)
        x = src
        for i, layer in enumerate(self.layers):
            is_last_cls = return_cls_only and (i == n_layers - 1)
            x = layer(x, attn_mask=(cls_mask if is_last_cls else full_mask), cls_only=is_last_cls, film_ctx=film_ctx)
        return self.norm(x[:, 0, :]) if return_cls_only else self.norm(x)


class GatedActionDecoderLayer(nn.Module):
    """Pre-LN Gated Action-Set Decoder block: State Cross-Attn (`A->M`) -> Visible Self-Attn (`A<->A`) -> FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_ff: int,
        dropout: float = 0.05,
        swiglu: bool = True,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_drop_p = float(dropout)
        self.swiglu = bool(swiglu)
        self.drop_path_p = float(drop_path)

        self.norm_cross = nn.LayerNorm(self.d_model)
        self.norm_mem = nn.LayerNorm(self.d_model)
        self.cross_q = nn.Linear(self.d_model, self.d_model)
        self.cross_kv = nn.Linear(self.d_model, 2 * self.d_model)
        self.cross_out = nn.Linear(self.d_model, self.d_model)

        self.norm_self = nn.LayerNorm(self.d_model)
        self.self_qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.self_out = nn.Linear(self.d_model, self.d_model)

        self.norm_ffn = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * int(dim_ff) if self.swiglu else int(dim_ff))
        self.ff2 = nn.Linear(int(dim_ff), self.d_model)
        self.drop = nn.Dropout(dropout)

        self.gate_cross = nn.Parameter(torch.full((self.d_model,), -0.5))
        self.gate_self = nn.Parameter(torch.full((self.d_model,), -0.5))
        self.gate_ffn = nn.Parameter(torch.full((self.d_model,), -0.5))

    def forward(
        self,
        act: torch.Tensor,
        mem: torch.Tensor,
        mem_pad_mask: torch.Tensor,
        safe_vis_mask: torch.Tensor,
        vis_f: torch.Tensor,
    ) -> torch.Tensor:
        B, A, D = act.shape
        H, hd = self.n_heads, self.head_dim
        dp = self.attn_drop_p if self.training else 0.0

        # 1. State Cross-Attention (A -> M) with FP16-safe -1e4 additive mask.
        q = self.cross_q(self.norm_cross(act)).view(B, A, H, hd).transpose(1, 2)
        kv = self.cross_kv(self.norm_mem(mem)).view(B, mem.shape[1], 2, H, hd).transpose(1, 3)
        c_mask = mem_pad_mask.unsqueeze(1).unsqueeze(2).to(dtype=q.dtype) * _MASK_NEG
        co = F.scaled_dot_product_attention(q, kv[:, :, 0], kv[:, :, 1], attn_mask=c_mask, dropout_p=dp)
        co = self.cross_out(co.transpose(1, 2).reshape(B, A, D))
        if self.training:
            co = self.drop(co)
        act = act + _drop_path(torch.sigmoid(self.gate_cross).to(dtype=co.dtype) * co, self.drop_path_p, self.training)

        # 2. Visible-Mask Action Self-Attention (A <-> A) with row-0 guard against all-masked NaN.
        qkv = self.self_qkv(self.norm_self(act)).view(B, A, 3, H, hd).transpose(1, 3)
        s_mask = (~safe_vis_mask).unsqueeze(1).unsqueeze(2).to(dtype=qkv.dtype) * _MASK_NEG
        so = F.scaled_dot_product_attention(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], attn_mask=s_mask, dropout_p=dp)
        so = self.self_out(so.transpose(1, 2).reshape(B, A, D))
        if self.training:
            so = self.drop(so)
        act = act + _drop_path(torch.sigmoid(self.gate_self).to(dtype=so.dtype) * so, self.drop_path_p, self.training)

        # 3. Gated FFN (SwiGLU or GELU) + strict zeroing of padded slots.
        fh = self.ff1(self.norm_ffn(act))
        if self.swiglu:
            g, u = fh.chunk(2, dim=-1)
            fh = F.silu(g) * u
        else:
            fh = F.gelu(fh)
        fo = self.ff2(fh)
        if self.training:
            fo = self.drop(fo)
        act = act + _drop_path(torch.sigmoid(self.gate_ffn).to(dtype=fo.dtype) * fo, self.drop_path_p, self.training)
        return act * vis_f


class BalatroV4Net(nn.Module):
    """Unified V4 Joint Value (`v_fast`, `v_cond`, `v_shop`), Dueling `Q(s,a)`, Policy `pi`, and Aux Network."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_state_layers: int = 4,
        n_action_layers: int = 3,
        arch_kind: str = "swiglu",
        drop_path: float = 0.05,
        dropout: float = 0.05,
        preset: Optional[str] = None,
        meta_dim: int = V4_META_DIM,
        dec_ctx_dim: int = DEC_CTX_V4,
        act_nums_dim: int = ACT_NUMS_V4,
    ) -> None:
        super().__init__()
        if preset is not None:
            if preset not in V4_ARCH_PRESETS:
                raise ValueError(f"Unknown V4 preset {preset!r}; expected one of {sorted(V4_ARCH_PRESETS)}")
            pcfg = V4_ARCH_PRESETS[preset]
            d_model = int(pcfg["d_model"])
            n_heads = int(pcfg["n_heads"])
            n_state_layers = int(pcfg["n_state_layers"])
            n_action_layers = int(pcfg["n_action_layers"])
            arch_kind = str(pcfg["arch_kind"])
            drop_path = float(pcfg["drop_path"])

        if arch_kind not in _VALID_ARCH_KINDS:
            raise ValueError(f"Unsupported arch_kind={arch_kind!r}; expected one of {sorted(_VALID_ARCH_KINDS)}")
        if int(d_model) % int(n_heads) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.preset: Optional[str] = preset
        self.d_model: int = int(d_model)
        self.n_heads: int = int(n_heads)
        self.n_state_layers: int = int(n_state_layers)
        self.n_action_layers: int = int(n_action_layers)
        self.arch_kind: str = str(arch_kind)
        self.drop_path: float = float(drop_path)
        self.dropout: float = float(dropout)
        self.meta_dim: int = int(meta_dim)
        self.dec_ctx_dim: int = int(dec_ctx_dim)
        self.act_nums_dim: int = int(act_nums_dim)

        self.is_equivariant: bool = self.arch_kind == "equivariant"
        self.use_swiglu: bool = self.arch_kind in ("swiglu", "swiglu_film")
        self.use_state_film: bool = self.arch_kind == "swiglu_film"
        self.dim_ff: int = (2 * self.d_model) if self.use_swiglu else (3 * self.d_model)

        D = self.d_model
        head_hid = max(64, D // 2)

        # Calibration temperatures (persistent buffers, saved in checkpoints).
        self.register_buffer("temp_fast", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("temp_full", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("temp_shop", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("temp_pol", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("joker_sem_table", _build_joker_sem_table(), persistent=False)

        # --- Backbone: L = 30 Relational State Encoder ---
        self.cls_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.token_type_emb = nn.Embedding(9, D)
        self.hand_pos_emb = nn.Embedding(NUM_HANDS, D)
        if self.is_equivariant:
            self.joker_slot_emb: Optional[nn.Embedding] = None
            self.cons_slot_emb: Optional[nn.Embedding] = None
            nn.init.normal_(self.token_type_emb.weight, std=0.25)
            nn.init.normal_(self.hand_pos_emb.weight, std=0.25)
        else:
            self.joker_slot_emb = nn.Embedding(MAX_JOKERS, D)
            self.cons_slot_emb = nn.Embedding(MAX_CONSUMABLES, D)

        self.global_proj = nn.Sequential(nn.Linear(V4_GLOBAL_DIM + V4_DECK_DIM, D), nn.LayerNorm(D))
        self.boss_emb = nn.Embedding(BLIND_VOCAB_SIZE, D)
        self.voucher_proj = nn.Sequential(nn.Linear(NUM_VOUCHERS, D), nn.LayerNorm(D))
        self.hand_proj = nn.Sequential(nn.Linear(6, D), nn.LayerNorm(D))

        # Shared entity embeddings (reused by both state encoder and action decoder).
        self.joker_id_emb = nn.Embedding(JOKER_VOCAB_SIZE, 32)
        self.joker_ed_emb = nn.Embedding(N_EDITIONS, 16)
        self.joker_rar_emb = nn.Embedding(N_RARITIES, 16)
        self.joker_stk_emb = nn.Embedding(N_STICKERS, 16)
        self.joker_vis_emb = nn.Embedding(3, 8)
        joker_in_dim = 32 + 16 + 16 + 16 + 8 + V4_JOKER_NUM_DIM + JOKER_SEM_DIM
        self.joker_proj = nn.Sequential(nn.Linear(joker_in_dim, D), nn.LayerNorm(D))

        self.cons_id_emb = nn.Embedding(CONS_VOCAB_SIZE, 32)
        self.cons_proj = nn.Sequential(nn.Linear(32 + 4, D), nn.LayerNorm(D))

        self.tag_emb = nn.Embedding(N_TAGS, 24)
        self.meta_proj = nn.Sequential(nn.Linear(self.meta_dim + 32 + 2 * 24, D), nn.LayerNorm(D))
        self.pack_hand_proj = nn.Sequential(nn.Linear(V4_PACK_HAND_DIM, D), nn.LayerNorm(D))

        if self.is_equivariant:
            self.pair_w: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(self.n_heads, _JOKER_PAIR_DIM, _JOKER_PAIR_DIM) * 0.01
            )
        else:
            self.pair_w = None

        if self.use_state_film:
            self.state_film_ctx: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(V4_GLOBAL_DIM + V4_DECK_DIM + self.meta_dim, D),
                nn.GELU(),
                nn.LayerNorm(D),
            )
        else:
            self.state_film_ctx = None

        self.state_encoder = GatedStateEncoder(
            d_model=D,
            n_heads=self.n_heads,
            dim_ff=self.dim_ff,
            n_layers=self.n_state_layers,
            dropout=self.dropout,
            swiglu=self.use_swiglu,
            use_film=self.use_state_film,
            drop_path=self.drop_path,
        )

        # --- Backbone Value Heads (`v_fast`, `v_cond`) & Multi-Horizon Auxiliary Heads ---
        self.fast_win_head = nn.Sequential(nn.Linear(D, head_hid), nn.GELU(), nn.Linear(head_hid, 1))

        self.sim_film_mlp = nn.Sequential(nn.Linear(SIM_DIM, head_hid), nn.GELU(), nn.Linear(head_hid, 2 * D))
        nn.init.normal_(self.sim_film_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.sim_film_mlp[-1].bias)
        self.sim_proj = nn.Sequential(nn.Linear(SIM_DIM, 32), nn.GELU())
        self.cond_win_head = nn.Sequential(nn.Linear(D + 32, head_hid), nn.GELU(), nn.Linear(head_hid, 1))

        self.aux_reach_a8_head = nn.Sequential(nn.Linear(D, head_hid), nn.GELU(), nn.Linear(head_hid, 1))
        self.aux_outcome_9bin_head = nn.Sequential(nn.Linear(D, head_hid), nn.GELU(), nn.Linear(head_hid, 9))
        self.aux_cash_next_ante_head = nn.Sequential(nn.Linear(D, head_hid), nn.GELU(), nn.Linear(head_hid, 1))
        self.aux_log_margin_a8_head = nn.Sequential(nn.Linear(D, head_hid), nn.GELU(), nn.Linear(head_hid, 1))

        # --- Action-Set Cross-Attention + Visible-Mask Self-Attention Decoder ---
        self.ctx_proj = nn.Sequential(nn.Linear(self.dec_ctx_dim, D), nn.LayerNorm(D))
        self.act_type_emb = nn.Embedding(N_ACT_TYPES, 24)
        self.voucher_emb = nn.Embedding(N_VOUCHERS, 24)
        self.booster_emb = nn.Embedding(N_BOOSTER_KINDS, 16)
        self.card_enh_emb = nn.Embedding(N_ENH, 8)
        self.card_seal_emb = nn.Embedding(N_SEALS, 8)
        self.card_suit_emb = nn.Embedding(N_SUITS, 8)

        act_in_dim = (
            self.act_type_emb.embedding_dim
            + self.joker_id_emb.embedding_dim
            + JOKER_SEM_DIM
            + self.joker_ed_emb.embedding_dim
            + self.joker_rar_emb.embedding_dim
            + self.joker_stk_emb.embedding_dim
            + self.cons_id_emb.embedding_dim
            + self.voucher_emb.embedding_dim
            + self.booster_emb.embedding_dim
            + self.tag_emb.embedding_dim
            + self.card_enh_emb.embedding_dim
            + self.card_seal_emb.embedding_dim
            + self.card_suit_emb.embedding_dim
            + self.act_nums_dim
            + 4  # flag bits: legal, visible, is_shop_shelf, is_pack_card
        )
        self.act_proj = nn.Sequential(nn.Linear(act_in_dim, D), nn.LayerNorm(D))
        self.w_vic = nn.Linear(D, D, bias=False)
        self.w_hc = nn.Linear(D, D, bias=False)
        self.w_hd = nn.Linear(D, D, bias=False)
        self.act_in_norm = nn.LayerNorm(D)

        self.action_layers = nn.ModuleList([
            GatedActionDecoderLayer(
                d_model=D,
                n_heads=self.n_heads,
                dim_ff=self.dim_ff,
                dropout=self.dropout,
                swiglu=self.use_swiglu,
                drop_path=self.drop_path * (i / max(1, self.n_action_layers - 1)),
            )
            for i in range(self.n_action_layers)
        ])
        self.action_norm = nn.LayerNorm(D)

        # --- Coordinated Policy, Dueling Counterfactual Q, and Zero-Init Residual `v_shop` Heads ---
        self.v_shop_pool_score = nn.Linear(D, 1)
        self.v_shop_head = nn.Sequential(nn.Linear(2 * D, head_hid), nn.GELU(), nn.Linear(head_hid, 1))
        nn.init.zeros_(self.v_shop_head[-1].weight)
        nn.init.zeros_(self.v_shop_head[-1].bias)

        self.adv_head = nn.Sequential(nn.Linear(D, head_hid), nn.GELU(), nn.Linear(head_hid, 1))
        self.policy_head = nn.Sequential(nn.Linear(D, head_hid), nn.GELU(), nn.Linear(head_hid, 1))

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "BalatroV4Net":
        """Instantiate one of the 4 canonical `V4_ARCH_PRESETS` with optional keyword overrides."""
        if preset not in V4_ARCH_PRESETS:
            raise ValueError(f"Unknown V4 preset {preset!r}; expected one of {sorted(V4_ARCH_PRESETS)}")
        cfg = dict(V4_ARCH_PRESETS[preset])
        cfg.update(overrides)
        model = cls(**cfg)
        model.preset = preset
        return model

    def get_config(self) -> Dict[str, Any]:
        """Return `weights_only=True`-safe architecture config dict."""
        cfg: Dict[str, Any] = {
            "d_model": int(self.d_model),
            "n_heads": int(self.n_heads),
            "n_state_layers": int(self.n_state_layers),
            "n_action_layers": int(self.n_action_layers),
            "arch_kind": str(self.arch_kind),
            "drop_path": float(self.drop_path),
            "dropout": float(self.dropout),
            "meta_dim": int(self.meta_dim),
            "dec_ctx_dim": int(self.dec_ctx_dim),
            "act_nums_dim": int(self.act_nums_dim),
        }
        if self.preset is not None:
            cfg["preset"] = str(self.preset)
        return cfg

    def count_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad))

    def _backbone_parameters(self) -> List[nn.Parameter]:
        """Parameters belonging to the state encoder, shared entity embeddings, `v_fast`/`v_cond`, and aux heads."""
        mods: List[Optional[nn.Module]] = [
            self.token_type_emb,
            self.hand_pos_emb,
            self.joker_slot_emb,
            self.cons_slot_emb,
            self.global_proj,
            self.boss_emb,
            self.voucher_proj,
            self.hand_proj,
            self.joker_id_emb,
            self.joker_ed_emb,
            self.joker_rar_emb,
            self.joker_stk_emb,
            self.joker_vis_emb,
            self.joker_proj,
            self.cons_id_emb,
            self.cons_proj,
            self.tag_emb,
            self.meta_proj,
            self.pack_hand_proj,
            self.state_film_ctx,
            self.state_encoder,
            self.fast_win_head,
            self.sim_film_mlp,
            self.sim_proj,
            self.cond_win_head,
            self.aux_reach_a8_head,
            self.aux_outcome_9bin_head,
            self.aux_cash_next_ante_head,
            self.aux_log_margin_a8_head,
        ]
        params: List[nn.Parameter] = [self.cls_token]
        if self.pair_w is not None:
            params.append(self.pair_w)
        for m in mods:
            if m is not None:
                params.extend(m.parameters())
        return params

    def _decoder_parameters(self) -> List[nn.Parameter]:
        """Parameters belonging to the action decoder, `v_shop`, dueling `Q` advantage, and `policy` heads."""
        mods: List[nn.Module] = [
            self.ctx_proj,
            self.act_type_emb,
            self.voucher_emb,
            self.booster_emb,
            self.card_enh_emb,
            self.card_seal_emb,
            self.card_suit_emb,
            self.act_proj,
            self.w_vic,
            self.w_hc,
            self.w_hd,
            self.act_in_norm,
            self.action_layers,
            self.action_norm,
            self.v_shop_pool_score,
            self.v_shop_head,
            self.adv_head,
            self.policy_head,
        ]
        params: List[nn.Parameter] = []
        for m in mods:
            params.extend(m.parameters())
        return params

    def set_backbone_trainable(self, flag: bool) -> None:
        """Toggle `requires_grad` on backbone (state encoder + `v_fast`/`v_cond`/aux) without touching decoder."""
        req = bool(flag)
        for p in self._backbone_parameters():
            p.requires_grad = req

    def get_backbone_param_groups(
        self,
        lr: float,
        backbone_lr_mult: float = 0.1,
        weight_decay: float = 0.0,
        only_trainable: bool = True,
    ) -> List[Dict[str, Any]]:
        """Build optimizer param groups separating backbone (`lr * backbone_lr_mult`) and decoder (`lr`)."""
        bb = [p for p in self._backbone_parameters() if (not only_trainable or p.requires_grad)]
        dec = [p for p in self._decoder_parameters() if (not only_trainable or p.requires_grad)]
        groups: List[Dict[str, Any]] = []
        if bb:
            groups.append({
                "name": "backbone",
                "params": bb,
                "lr": float(lr) * float(backbone_lr_mult),
                "weight_decay": float(weight_decay),
            })
        if dec:
            groups.append({
                "name": "decoder",
                "params": dec,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
            })
        return groups

    # ------------------------------------------------------------------
    # Core CUDA-Graph-Safe Forward Building Blocks
    # ------------------------------------------------------------------

    def _encode_state_tokens(
        self,
        batch: Dict[str, torch.Tensor],
        return_cls_only: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Encode fixed `L = 30` relational state tokens with zero CPU sync (100% CUDA-Graph safe).

        Returns `(cls_h[B, D], h_raw[B, 30, D] | None, safe_pm[B, 30])`.
        """
        ref = self.cls_token
        gf = _match_dtype(batch["global_feats"], ref)
        df = _match_dtype(batch["deck_feats"], ref)
        mf = _match_dtype(batch["meta_feats"], ref)
        phf = _match_dtype(batch["pack_hand_feats"], ref)
        ov = _match_dtype(batch["owned_vouchers"], ref)
        hf = _match_dtype(batch["hand_feats"], ref)
        jn = _match_dtype(batch["joker_nums"], ref)
        js = _match_dtype(batch["joker_sem"], ref)
        cn = _match_dtype(batch["cons_nums"], ref)

        B = gf.shape[0]
        pm_in = batch["pad_mask"].bool()
        # Token 0 ([CLS]) is NEVER masked, guaranteeing >= 1 valid key for every row.
        safe_pm = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=pm_in.device), pm_in[:, 1:]], dim=1)

        tw = self.token_type_emb.weight
        boss_id = batch["boss_id"].long().clamp(0, BLIND_VOCAB_SIZE - 1)
        j_ids = batch["joker_ids"].long().clamp(0, JOKER_VOCAB_SIZE - 1)
        jc = batch["joker_cats"].long()
        c_ids = batch["cons_ids"].long().clamp(0, CONS_VOCAB_SIZE - 1)
        last_cid = batch["last_cons_id"].long().clamp(0, CONS_VOCAB_SIZE - 1)
        skip_tids = batch["skip_tag_ids"].long().clamp(0, N_TAGS - 1)

        j_add = tw[5].view(1, 1, -1) if self.joker_slot_emb is None else (self.joker_slot_emb.weight + tw[5]).unsqueeze(0)
        j_tok = self.joker_proj(torch.cat([
            self.joker_id_emb(j_ids),
            self.joker_ed_emb(jc[..., 0].clamp(0, N_EDITIONS - 1)),
            self.joker_rar_emb(jc[..., 1].clamp(0, N_RARITIES - 1)),
            self.joker_stk_emb(jc[..., 2].clamp(0, N_STICKERS - 1)),
            self.joker_vis_emb(jc[..., 3].clamp(0, 2)),
            jn,
            js,
        ], dim=-1)) + j_add

        c_add = tw[6].view(1, 1, -1) if self.cons_slot_emb is None else (self.cons_slot_emb.weight + tw[6]).unsqueeze(0)
        c_tok = self.cons_proj(torch.cat([self.cons_id_emb(c_ids), cn], dim=-1)) + c_add

        meta_tok = self.meta_proj(torch.cat([
            mf,
            self.cons_id_emb(last_cid),
            self.tag_emb(skip_tids[:, 0]),
            self.tag_emb(skip_tids[:, 1]),
        ], dim=-1)) + tw[7]

        pack_tok = self.pack_hand_proj(phf) + tw[8]

        x = torch.cat([
            (self.cls_token + tw[0]).expand(B, 1, -1),
            (self.global_proj(torch.cat([gf, df], dim=-1)) + tw[1]).unsqueeze(1),
            (self.boss_emb(boss_id) + tw[2]).unsqueeze(1),
            (self.voucher_proj(ov) + tw[3]).unsqueeze(1),
            self.hand_proj(hf) + (self.hand_pos_emb.weight + tw[4]).unsqueeze(0),
            j_tok,
            c_tok,
            meta_tok.unsqueeze(1),
            pack_tok.unsqueeze(1),
        ], dim=1)

        pair_bias: Optional[torch.Tensor] = None
        if self.pair_w is not None:
            j_live = (~safe_pm[:, _JOKER_OFF : _JOKER_OFF + MAX_JOKERS]) & (jc[..., 3] == 1) & (jn[..., 7] < 0.5)
            jf = torch.cat([js, jn[..., :3], jn[..., 11:14]], dim=-1) * j_live.to(dtype=jn.dtype).unsqueeze(-1)
            pw = self.pair_w.to(dtype=jf.dtype).transpose(0, 1).reshape(_JOKER_PAIR_DIM, self.n_heads * _JOKER_PAIR_DIM)
            pj = torch.matmul(jf, pw).view(B, MAX_JOKERS, self.n_heads, _JOKER_PAIR_DIM).transpose(1, 2)
            pair_bias = 2.0 * torch.tanh(torch.matmul(pj, jf.unsqueeze(1).transpose(-1, -2)))

        film_ctx: Optional[torch.Tensor] = None
        if self.state_film_ctx is not None:
            film_ctx = self.state_film_ctx(torch.cat([gf, df, mf], dim=-1))

        out = self.state_encoder(
            x,
            safe_pad_mask=safe_pm,
            return_cls_only=return_cls_only,
            pair_bias=pair_bias,
            film_ctx=film_ctx,
        )
        if return_cls_only:
            return out, None, safe_pm
        return out[:, 0], out, safe_pm

    def _v_fast_raw_and_logit(self, cls_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.fast_win_head(cls_h).squeeze(-1)
        t_fast = self.temp_fast.clamp(min=1e-3).to(dtype=raw.dtype)
        return raw, raw / t_fast

    def _v_cond_logit(
        self,
        cls_h: torch.Tensor,
        sim_feats: torch.Tensor,
        v_fast_raw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        sf = _match_dtype(sim_feats, cls_h)
        gamma, beta = self.sim_film_mlp(sf).chunk(2, dim=-1)
        h_cond = cls_h * (1.0 + 0.5 * torch.tanh(gamma.to(dtype=cls_h.dtype))) + beta.to(dtype=cls_h.dtype)
        sim_h = self.sim_proj(sf)
        res = self.cond_win_head(torch.cat([h_cond, sim_h.to(dtype=h_cond.dtype)], dim=-1)).squeeze(-1)
        base = self.fast_win_head(cls_h).squeeze(-1) if v_fast_raw is None else v_fast_raw
        raw = base + res.to(dtype=base.dtype)
        t_full = self.temp_full.clamp(min=1e-3).to(dtype=raw.dtype)
        return raw / t_full

    def _encode_actions(
        self,
        act_ints: torch.Tensor,
        act_nums: torch.Tensor,
        ctx_tok: torch.Tensor,
        hand_h: torch.Tensor,
        joker_h: torch.Tensor,
        cons_h: torch.Tensor,
        safe_pm: torch.Tensor,
    ) -> torch.Tensor:
        ai = act_ints.long()
        jid = ai[..., 1].clamp(0, JOKER_VOCAB_SIZE - 1)
        at_e = self.act_type_emb(ai[..., 0].clamp(0, N_ACT_TYPES - 1))
        feat_dt = at_e.dtype
        flags = ai[..., 15]
        flag_bits = torch.stack([
            (flags & 1) != 0,
            (flags & 2) != 0,
            (flags & 4) != 0,
            (flags & 8) != 0,
        ], dim=-1).to(dtype=feat_dt)

        a_base = self.act_proj(torch.cat([
            at_e,
            self.joker_id_emb(jid),
            self.joker_sem_table[jid].to(dtype=feat_dt),
            self.joker_ed_emb(ai[..., 2].clamp(0, N_EDITIONS - 1)),
            self.joker_rar_emb(ai[..., 3].clamp(0, N_RARITIES - 1)),
            self.joker_stk_emb(ai[..., 4].clamp(0, N_STICKERS - 1)),
            self.cons_id_emb(ai[..., 5].clamp(0, CONS_VOCAB_SIZE - 1)),
            self.voucher_emb(ai[..., 6].clamp(0, N_VOUCHERS - 1)),
            self.booster_emb(ai[..., 7].clamp(0, N_BOOSTER_KINDS - 1)),
            self.tag_emb(ai[..., 8].clamp(0, N_TAGS - 1)),
            self.card_enh_emb(ai[..., 9].clamp(0, N_ENH - 1)),
            self.card_seal_emb(ai[..., 10].clamp(0, N_SEALS - 1)),
            self.card_suit_emb(ai[..., 11].clamp(0, N_SUITS - 1)),
            act_nums.to(dtype=feat_dt),
            flag_bits,
        ], dim=-1))

        j_clean = joker_h * (~safe_pm[:, _JOKER_OFF : _JOKER_OFF + MAX_JOKERS]).to(dtype=joker_h.dtype).unsqueeze(-1)
        c_clean = cons_h * (~safe_pm[:, _CONS_OFF : _CONS_OFF + MAX_CONSUMABLES]).to(dtype=cons_h.dtype).unsqueeze(-1)
        v_h = _gather_with_zero(j_clean, ai[..., 12])
        c_h = _gather_with_zero(c_clean, ai[..., 13])
        h_h = _gather_with_zero(hand_h, ai[..., 14])
        fused = (
            a_base
            + ctx_tok.to(dtype=a_base.dtype)
            + self.w_vic(v_h.to(dtype=a_base.dtype))
            + self.w_hc(c_h.to(dtype=a_base.dtype))
            + self.w_hd(h_h.to(dtype=a_base.dtype))
        )
        return self.act_in_norm(fused)

    def _decode_action_heads(
        self,
        cls_h: torch.Tensor,
        h_raw: torch.Tensor,
        safe_pm: torch.Tensor,
        v_fast_raw: torch.Tensor,
        dec_ctx: torch.Tensor,
        act_ints: torch.Tensor,
        act_nums: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run action decoder and return `(policy_logits[B, A], q_logits[B, A], v_shop_logit[B])`."""
        B = cls_h.shape[0]
        ctx_tok = self.ctx_proj(_match_dtype(dec_ctx, self.ctx_proj[0].weight)).unsqueeze(1)
        mem = torch.cat([cls_h.unsqueeze(1), ctx_tok.to(dtype=cls_h.dtype), h_raw[:, 1:].to(dtype=cls_h.dtype)], dim=1)
        m_pad = torch.cat([torch.zeros((B, 2), dtype=torch.bool, device=safe_pm.device), safe_pm[:, 1:]], dim=1)

        ai = act_ints.long()
        flags = ai[..., 15]
        legal_mask = (flags & 1) != 0
        visible_mask = (flags & 3) != 0
        # Safe guard: if every action slot in a row is masked, temporarily unmask slot 0 inside attention.
        has_any_vis = visible_mask.any(dim=1, keepdim=True)
        safe_vis_mask = torch.cat([visible_mask[:, :1] | (~has_any_vis), visible_mask[:, 1:]], dim=1)

        hand_h = h_raw[:, _HAND_OFF : _HAND_OFF + NUM_HANDS]
        joker_h = h_raw[:, _JOKER_OFF : _JOKER_OFF + MAX_JOKERS]
        cons_h = h_raw[:, _CONS_OFF : _CONS_OFF + MAX_CONSUMABLES]

        a = self._encode_actions(ai, act_nums, ctx_tok, hand_h, joker_h, cons_h, safe_pm)
        vis_f = visible_mask.to(dtype=a.dtype).unsqueeze(-1)
        a = a * vis_f
        for layer in self.action_layers:
            a = layer(a, mem, m_pad, safe_vis_mask, vis_f)
        act_h = self.action_norm(a) * vis_f

        # `v_shop_logit`: attention pooling over visible actions -> zero-init residual on unscaled `v_fast_raw`.
        pool_scores = self.v_shop_pool_score(act_h).squeeze(-1)
        pool_scores = torch.where(safe_vis_mask, pool_scores, torch.full_like(pool_scores, _MASK_NEG))
        pool_w = torch.softmax(pool_scores.float(), dim=-1).to(dtype=act_h.dtype) * visible_mask.to(dtype=act_h.dtype)
        a_pool = torch.bmm(pool_w.unsqueeze(1), act_h).squeeze(1)

        v_shop_res = self.v_shop_head(torch.cat([cls_h.to(dtype=a_pool.dtype), a_pool], dim=-1)).squeeze(-1)
        v_shop_raw = v_fast_raw + v_shop_res.to(dtype=v_fast_raw.dtype)
        t_shop = self.temp_shop.clamp(min=1e-3).to(dtype=v_shop_raw.dtype)
        v_shop_logit = v_shop_raw / t_shop

        # Dueling Counterfactual `q_logits`: exact Bellman optimal-value centering (`max_{a in legal} q_logits == v_shop_logit`).
        adv_raw = self.adv_head(act_h).squeeze(-1)
        adv_f32 = adv_raw.float()
        has_leg = legal_mask.any(dim=-1, keepdim=True)
        safe_leg = torch.cat([legal_mask[:, :1] | (~has_leg), legal_mask[:, 1:]], dim=1)
        adv_max = torch.where(safe_leg, adv_f32, torch.full_like(adv_f32, -1e9)).amax(dim=-1)
        adv_base = torch.where(has_leg.squeeze(-1), adv_max, torch.zeros_like(adv_max)).to(dtype=adv_raw.dtype)
        adv_centered = (adv_raw - adv_base.unsqueeze(-1)) * visible_mask.to(dtype=adv_raw.dtype)
        q_logits = (v_shop_raw.to(dtype=adv_raw.dtype).unsqueeze(-1) + adv_centered) / t_shop.to(dtype=adv_raw.dtype)

        # `policy_logits`: temperature-scaled and masked to FP16-safe `_MASK_NEG` on illegal slots.
        raw_pol = self.policy_head(act_h).squeeze(-1)
        t_pol = self.temp_pol.clamp(min=1e-3).to(dtype=raw_pol.dtype)
        policy_logits = torch.where(legal_mask, raw_pol / t_pol, torch.full_like(raw_pol, _MASK_NEG))
        return policy_logits, q_logits, v_shop_logit

    # ------------------------------------------------------------------
    # Public Inference & Training Entry Points
    # ------------------------------------------------------------------

    def forward_fast_logits(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return temperature-scaled unconditional win logits `v_fast_logit (B,)` (CUDA-Graph safe)."""
        B = batch["global_feats"].shape[0]
        if B == 0:
            return torch.zeros((0,), dtype=self.cls_token.dtype, device=batch["global_feats"].device)
        cls_h, _, _ = self._encode_state_tokens(batch, return_cls_only=True)
        _, v_fast_logit = self._v_fast_raw_and_logit(cls_h)
        return v_fast_logit

    def forward_full_logits(
        self,
        batch: Dict[str, torch.Tensor],
        sim_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return temperature-scaled combat-conditional win logits `v_cond_logit (B,)` (CUDA-Graph safe)."""
        B = batch["global_feats"].shape[0]
        if B == 0:
            return torch.zeros((0,), dtype=self.cls_token.dtype, device=batch["global_feats"].device)
        cls_h, _, _ = self._encode_state_tokens(batch, return_cls_only=True)
        v_fast_raw = self.fast_win_head(cls_h).squeeze(-1)
        sf = batch["sim_feats"] if sim_feats is None else sim_feats
        return self._v_cond_logit(cls_h, sf, v_fast_raw=v_fast_raw)

    def forward_pqv_tensors(
        self,
        batch: Dict[str, torch.Tensor],
        dec_ctx: torch.Tensor,
        act_ints: torch.Tensor,
        act_nums: torch.Tensor,
        has_sim_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast inference returning `(policy_logits, q_probs, v_fast_prob, v_shop_prob, v_cond_prob)`.

        Skips auxiliary heads; 100% pure tensor ops (zero `.item()`, FP16/BF16/FP32 & CUDA-Graph safe).
        When `has_sim_mask (B,)` is provided, rows with `False` return `v_fast_prob` in `v_cond_prob`.
        """
        B = batch["global_feats"].shape[0]
        A = act_ints.shape[1]
        if B == 0:
            dev, dt = batch["global_feats"].device, self.cls_token.dtype
            za = torch.zeros((0, A), dtype=dt, device=dev)
            zv = torch.zeros((0,), dtype=dt, device=dev)
            return za, za.clone(), zv, zv.clone(), zv.clone()

        cls_h, h_raw, safe_pm = self._encode_state_tokens(batch, return_cls_only=False)
        assert h_raw is not None
        v_fast_raw, v_fast_logit = self._v_fast_raw_and_logit(cls_h)
        v_cond_logit = self._v_cond_logit(cls_h, batch["sim_feats"], v_fast_raw=v_fast_raw)
        policy_logits, q_logits, v_shop_logit = self._decode_action_heads(
            cls_h, h_raw, safe_pm, v_fast_raw, dec_ctx, act_ints, act_nums
        )

        v_fast_prob = torch.sigmoid(v_fast_logit)
        v_shop_prob = torch.sigmoid(v_shop_logit)
        v_cond_raw_prob = torch.sigmoid(v_cond_logit)
        if has_sim_mask is not None:
            mask_b = has_sim_mask.to(device=v_fast_prob.device).bool()
            v_cond_prob = torch.where(mask_b, v_cond_raw_prob.to(dtype=v_fast_prob.dtype), v_fast_prob)
        else:
            v_cond_prob = v_cond_raw_prob
        q_probs = torch.sigmoid(q_logits)
        return policy_logits, q_probs, v_fast_prob, v_shop_prob, v_cond_prob

    def forward_all(
        self,
        batch: Dict[str, torch.Tensor],
        dec_ctx: Optional[torch.Tensor] = None,
        act_ints: Optional[torch.Tensor] = None,
        act_nums: Optional[torch.Tensor] = None,
        sim_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Full training/evaluation pass computing all primary + 4 multi-horizon auxiliary heads."""
        B = batch["global_feats"].shape[0]
        has_actions = dec_ctx is not None and act_ints is not None and act_nums is not None
        if B == 0:
            dev, dt = batch["global_feats"].device, self.cls_token.dtype
            zv = torch.zeros((0,), dtype=dt, device=dev)
            out0: Dict[str, torch.Tensor] = {
                "v_fast_logit": zv,
                "v_fast": zv,
                "v_cond_logit": zv,
                "v_cond": zv,
                "p_reach_a8_logit": zv,
                "outcome_9bin_logits": torch.zeros((0, 9), dtype=dt, device=dev),
                "e_cash_next_ante": zv,
                "e_log_margin_a8": zv,
            }
            if has_actions:
                assert act_ints is not None
                za = torch.zeros((0, act_ints.shape[1]), dtype=dt, device=dev)
                out0.update({
                    "v_shop_logit": zv,
                    "v_shop": zv,
                    "q_logits": za,
                    "q_probs": za,
                    "policy_logits": za,
                })
            return out0

        cls_h, h_raw, safe_pm = self._encode_state_tokens(batch, return_cls_only=not has_actions)
        v_fast_raw, v_fast_logit = self._v_fast_raw_and_logit(cls_h)
        sf = batch["sim_feats"] if sim_feats is None else sim_feats
        v_cond_logit = self._v_cond_logit(cls_h, sf, v_fast_raw=v_fast_raw)

        out: Dict[str, torch.Tensor] = {
            "v_fast_logit": v_fast_logit,
            "v_fast": torch.sigmoid(v_fast_logit),
            "v_cond_logit": v_cond_logit,
            "v_cond": torch.sigmoid(v_cond_logit),
            "p_reach_a8_logit": self.aux_reach_a8_head(cls_h).squeeze(-1),
            "outcome_9bin_logits": self.aux_outcome_9bin_head(cls_h),
            "e_cash_next_ante": self.aux_cash_next_ante_head(cls_h).squeeze(-1),
            "e_log_margin_a8": self.aux_log_margin_a8_head(cls_h).squeeze(-1),
        }
        if has_actions:
            assert h_raw is not None and dec_ctx is not None and act_ints is not None and act_nums is not None
            policy_logits, q_logits, v_shop_logit = self._decode_action_heads(
                cls_h, h_raw, safe_pm, v_fast_raw, dec_ctx, act_ints, act_nums
            )
            out.update({
                "v_shop_logit": v_shop_logit,
                "v_shop": torch.sigmoid(v_shop_logit),
                "q_logits": q_logits,
                "q_probs": torch.sigmoid(q_logits),
                "policy_logits": policy_logits,
            })
        return out

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        dec_ctx: Optional[torch.Tensor] = None,
        act_ints: Optional[torch.Tensor] = None,
        act_nums: Optional[torch.Tensor] = None,
        sim_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Default module forward delegating to `forward_all`."""
        return self.forward_all(batch, dec_ctx=dec_ctx, act_ints=act_ints, act_nums=act_nums, sim_feats=sim_feats)

    # ------------------------------------------------------------------
    # High-Level NumPy Scoring Helpers
    # ------------------------------------------------------------------

    def _to_device_batch(self, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        dev = self.cls_token.device
        f_dt = self.cls_token.dtype
        return {
            k: (v.to(device=dev, dtype=f_dt) if v.is_floating_point() else v.to(device=dev))
            for k, v in raw_batch.items()
        }

    def score_fast_batch(self, batch: Dict[str, torch.Tensor]) -> np.ndarray:
        """Score a pre-collated V4 batch with `v_fast` and return float32 probabilities `(B,)`."""
        if batch["global_feats"].shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        b_dev = self._to_device_batch(batch)
        with torch.inference_mode():
            probs = torch.sigmoid(self.forward_fast_logits(b_dev))
        return probs.detach().float().cpu().numpy().astype(np.float32, copy=False)

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        """Return calibrated `[0, 1]` unconditional win probabilities `v_fast (B,)` with zero `fast_sim` calls."""
        if not states:
            return np.zeros((0,), dtype=np.float32)
        return self.score_fast_batch(encode_v4_states_batch(states))

    def score_full(self, states_and_combats: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        """Return calibrated `[0, 1]` combat-conditional win probabilities `v_cond (B,)`."""
        if not states_and_combats:
            return np.zeros((0,), dtype=np.float32)
        raw_b = encode_v4_states_batch([s for s, _ in states_and_combats], [c for _, c in states_and_combats])
        b_dev = self._to_device_batch(raw_b)
        with torch.inference_mode():
            probs = torch.sigmoid(self.forward_full_logits(b_dev))
        return probs.detach().float().cpu().numpy().astype(np.float32, copy=False)

    def score_policy_q_value(
        self,
        states: Sequence[GameState],
        dec_ctxs: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_ints: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_nums: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        combats: Optional[Sequence[Optional[CombatStats]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(policy_logits[B,48], q_probs[B,48], v_fast[B], v_shop[B], v_cond[B])` as float32 arrays."""
        n = len(states)
        if n == 0:
            ea = np.zeros((0, A_MAX_V4), dtype=np.float32)
            ev = np.zeros((0,), dtype=np.float32)
            return ea, ea.copy(), ev, ev.copy(), ev.copy()

        dev = self.cls_token.device
        f_dt = self.cls_token.dtype
        raw_b = encode_v4_states_batch(states, combats=combats)
        b_dev = self._to_device_batch(raw_b)

        dc_t = (
            dec_ctxs.to(device=dev, dtype=f_dt)
            if isinstance(dec_ctxs, torch.Tensor)
            else torch.as_tensor(np.asarray(dec_ctxs, dtype=np.float32), dtype=f_dt, device=dev)
        )
        ai_t = (
            act_ints.to(device=dev, dtype=torch.long)
            if isinstance(act_ints, torch.Tensor)
            else torch.as_tensor(np.asarray(act_ints, dtype=np.int64), dtype=torch.long, device=dev)
        )
        an_t = (
            act_nums.to(device=dev, dtype=f_dt)
            if isinstance(act_nums, torch.Tensor)
            else torch.as_tensor(np.asarray(act_nums, dtype=np.float32), dtype=f_dt, device=dev)
        )
        if combats is None:
            has_sim = torch.zeros((n,), dtype=torch.bool, device=dev)
        else:
            has_sim = torch.tensor([c is not None for c in combats], dtype=torch.bool, device=dev)

        with torch.inference_mode():
            pol, qp, vf, vs, vc = self.forward_pqv_tensors(b_dev, dc_t, ai_t, an_t, has_sim_mask=has_sim)

        def _np(t: torch.Tensor) -> np.ndarray:
            return t.detach().float().cpu().numpy().astype(np.float32, copy=False)

        return _np(pol), _np(qp), _np(vf), _np(vs), _np(vc)


def save_v4_model(
    model: BalatroV4Net,
    path: Union[str, Path],
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Save `BalatroV4Net` weights, architecture config, and sanitized metadata (`weights_only=True` safe)."""
    raw: BalatroV4Net = getattr(model, "_orig_mod", model)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_kind": "v4_joint_net",
            "feature_version": V4_FEATURE_VERSION,
            "config": raw.get_config(),
            "state_dict": {k: v.detach().cpu() for k, v in raw.state_dict().items()},
            "meta": _sanitize_meta(meta or {}),
        },
        str(out),
    )


# Known V4.0 -> V4.1 zero-init expandable input projections mapped to exact `(v40_in_cols, tail_cols)`:
# - `meta_proj.0.weight`: `[meta_feats(48->64), cons_id_emb(32), tag_emb0(24), tag_emb1(24)]` -> (128, 80)
# - `state_film_ctx.0.weight`: `[global(72), deck(28), meta_feats(48->64)]` -> (148, 0)
# - `ctx_proj.0.weight`: `[dec_ctx(24->32)]` -> (24, 0)
# - `act_proj.0.weight`: `[embs(244), act_nums(28->42), flag_bits(4)]` -> (276, 4)
_V4_EXPANDABLE_INPUT_PROJS: Dict[str, Tuple[int, int]] = {
    "meta_proj.0.weight": (48 + 32 + 2 * 24, 32 + 2 * 24),
    "state_film_ctx.0.weight": (V4_GLOBAL_DIM + V4_DECK_DIM + 48, 0),
    "ctx_proj.0.weight": (24, 0),
    "act_proj.0.weight": (244 + 28 + 4, 4),
}


def _expand_v40_state_dict(
    model: BalatroV4Net,
    raw_sd: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Zero-init expand exact V4.0 input-projection columns into V4.1 while preserving trailing embeddings/flags."""
    cur_sd = model.state_dict()
    sd: Dict[str, torch.Tensor] = dict(raw_sd)
    for key, (v40_in_cols, tail_cols) in _V4_EXPANDABLE_INPUT_PROJS.items():
        if key not in sd or key not in cur_sd:
            continue
        w_old = sd[key]
        w_cur = cur_sd[key]
        if w_old.shape == w_cur.shape:
            continue
        if (
            w_old.ndim == 2
            and w_cur.ndim == 2
            and w_old.shape[0] == w_cur.shape[0]
            and w_old.shape[1] == v40_in_cols
            and v40_in_cols < w_cur.shape[1]
        ):
            old_prefix = v40_in_cols - tail_cols
            new_prefix = int(w_cur.shape[1]) - tail_cols
            w_new = torch.zeros(w_cur.shape, dtype=w_old.dtype, device=w_old.device)
            w_new[:, :old_prefix] = w_old[:, :old_prefix]
            if tail_cols > 0:
                w_new[:, new_prefix:] = w_old[:, old_prefix:]
            sd[key] = w_new
    return sd


def load_v4_model(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[BalatroV4Net, Dict[str, Any]]:
    """Load `BalatroV4Net` safely with `torch.load(..., weights_only=True)` and return `(model.eval(), meta)`.

    Seamlessly zero-expands legacy V4.0 checkpoints (`meta=48, dec_ctx=24, act_nums=28`) into V4.1
    (`64, 32, 42`) with bit-exact step-0 equivalence while enforcing `strict=True` on all other keys
    and bypassing expansion entirely on native V4.1 checkpoints.
    """
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    if ckpt.get("model_kind") != "v4_joint_net":
        raise ValueError(f"Expected model_kind='v4_joint_net', got {ckpt.get('model_kind')!r}")
    raw_cfg = dict(ckpt.get("config") or {})
    is_legacy_v40 = (
        ("meta_dim" not in raw_cfg)
        or ("dec_ctx_dim" not in raw_cfg)
        or ("act_nums_dim" not in raw_cfg)
        or int(raw_cfg["meta_dim"]) < V4_META_DIM
        or int(raw_cfg["dec_ctx_dim"]) < DEC_CTX_V4
        or int(raw_cfg["act_nums_dim"]) < ACT_NUMS_V4
    )
    cfg = dict(raw_cfg)
    preset = cfg.pop("preset", None)
    if is_legacy_v40:
        cfg["meta_dim"] = max(int(cfg.get("meta_dim", V4_META_DIM)), V4_META_DIM)
        cfg["dec_ctx_dim"] = max(int(cfg.get("dec_ctx_dim", DEC_CTX_V4)), DEC_CTX_V4)
        cfg["act_nums_dim"] = max(int(cfg.get("act_nums_dim", ACT_NUMS_V4)), ACT_NUMS_V4)
    model = BalatroV4Net(**cfg).to(device)
    model.preset = preset
    sd = _expand_v40_state_dict(model, ckpt["state_dict"]) if is_legacy_v40 else ckpt["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, dict(ckpt.get("meta") or {})


__all__ = [
    "ACT_NEXT_ROUND",
    "ACT_PACK_SKIP",
    "ACT_SELECT_BLIND",
    "V4_ARCH_PRESETS",
    "GatedStateLayer",
    "GatedStateEncoder",
    "GatedActionDecoderLayer",
    "BalatroV4Net",
    "save_v4_model",
    "load_v4_model",
]
