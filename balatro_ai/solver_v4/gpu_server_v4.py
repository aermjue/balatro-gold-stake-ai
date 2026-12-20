"""RTX 4090 Batched Joint Policy + Dueling Q + Value GPU Inference Server for Solver V4.

100% standalone inside `balatro_ai.solver_v4` (zero `balatro_ai.solver` / `train` / `solver_v3` imports).
Supports all 3 serving modes over 1-DMA 128B-aligned pinned SharedMemory IPC with CUDA Graphs and
vectorized K-member homogeneous grouping for heterogeneous ensembles across all 4 `BalatroV4Net` presets
(`v4_sw192`, `v4_eq160`, `v4_wide224`, `v4_deep128`):

  - mode 0 (`score_fast` / `score_fast_batch`): 2,688 B/row L=30 state -> `v_fast (B,)`
  - mode 1 (`score_full`): 2,688 B/row L=30 state + `sim_feats` -> `v_cond (B,)`
  - mode 2 (`score_policy_q_value`): 14,080 B/row packed state + ctx + 48 actions + `has_sim`
    -> 99 f32/row `[v_fast, v_shop, v_cond, policy_logits[48], q_probs[48]]`
"""
from __future__ import annotations

import bisect
import ctypes
import struct
import threading
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection, wait
from multiprocessing.shared_memory import SharedMemory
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
    JOKER_VOCAB_SIZE,
    MAX_CONSUMABLES,
    MAX_JOKERS,
    NUM_HANDS,
    NUM_VOUCHERS,
    SIM_DIM,
)
from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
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
    V4_GLOBAL_DIM,
    V4_JOKER_NUM_DIM,
    V4_META_DIM,
    V4_PACK_HAND_DIM,
    encode_v4_states_batch,
)
from balatro_ai.solver_v4.net_v4 import (
    ACT_NEXT_ROUND,
    ACT_PACK_SKIP,
    ACT_SELECT_BLIND,
    BalatroV4Net,
    _CONS_OFF,
    _HAND_OFF,
    _JOKER_OFF,
    _JOKER_PAIR_DIM,
    _MASK_NEG,
    load_v4_model,
)

# ---------------------------------------------------------------------------
# Protocol & 128B-Aligned 1-DMA Packed SharedMemory Layouts
# ---------------------------------------------------------------------------

MODE_FAST: int = 0
MODE_FULL: int = 1
MODE_PQV: int = 2

_LCB_PROB: int = 0
_LCB_LOGIT: int = 1

_REQ_STRUCT = struct.Struct("<iiiif")  # (mode, n, model_idx, lcb_mode_int, ucb_beta)
_ACK_BYTE: bytes = b"\x01"

# State float offsets (590 contiguous floats, padded to 592 for 32B-aligned m32 attention mask).
# Note: [global_feats, deck_feats] is contiguous [0:100] and [global_feats, deck_feats, meta_feats]
# is contiguous [0:164], avoiding torch.cat for global_proj and state_film_ctx!
_OFF_GF: int = 0
_OFF_DF: int = _OFF_GF + V4_GLOBAL_DIM                        # 72
_OFF_MF: int = _OFF_DF + V4_DECK_DIM                          # 100
_OFF_PHF: int = _OFF_MF + V4_META_DIM                         # 164
_OFF_SF: int = _OFF_PHF + V4_PACK_HAND_DIM                    # 188
_OFF_OV: int = _OFF_SF + SIM_DIM                              # 198
_OFF_HF: int = _OFF_OV + NUM_VOUCHERS                         # 230
_OFF_JN: int = _OFF_HF + NUM_HANDS * 6                        # 302
_OFF_JS: int = _OFF_JN + MAX_JOKERS * V4_JOKER_NUM_DIM        # 414
_OFF_CN: int = _OFF_JS + MAX_JOKERS * JOKER_SEM_DIM           # 574
_OFF_M32: int = ((_OFF_CN + MAX_CONSUMABLES * 4 + 7) // 8) * 8  # 592 (32B aligned!)
_MASK_PAD: int = ((NUM_V4_STATE_TOKENS + 7) // 8) * 8         # 32 (CUTLASS FMHA stride-32 aligned)
_N_FLOATS: int = _OFF_M32 + _MASK_PAD                         # 624
_N_FLOATS_PAD: int = ((_N_FLOATS + 7) // 8) * 8               # 624

# State int32 offsets (48 int32s = 192 bytes, naturally 32B aligned).
_I_BOSS: int = 0
_I_JID: int = 1
_I_JCAT: int = _I_JID + MAX_JOKERS                            # 9
_I_CID: int = _I_JCAT + MAX_JOKERS * 4                        # 41
_I_LCID: int = _I_CID + MAX_CONSUMABLES                       # 45
_I_STAG: int = _I_LCID + 1                                    # 46
_N_INTS: int = _I_STAG + 2                                    # 48
_N_INTS_PAD: int = ((_N_INTS + 7) // 8) * 8                   # 48

_ROW_BYTES: int = (((_N_FLOATS_PAD + _N_INTS_PAD) * 4 + 127) // 128) * 128  # 2,688 B/row

# Mode 2 (PQV) packed input row: state(2688B) + dec_ctx(128B) + act_nums(8064B) + act_ints(3072B) + has_sim(4B)
_PQV_OFF_DEC_CTX: int = _ROW_BYTES                                           # 2,688
_PQV_OFF_ACT_NUMS: int = _PQV_OFF_DEC_CTX + DEC_CTX_V4 * 4                   # 2,816
_PQV_OFF_ACT_INTS: int = _PQV_OFF_ACT_NUMS + A_MAX_V4 * ACT_NUMS_V4 * 4      # 10,880
_PQV_OFF_HAS_SIM: int = _PQV_OFF_ACT_INTS + A_MAX_V4 * ACT_INTS_V4 * 4       # 13,952
_PQV_ROW_BYTES: int = ((_PQV_OFF_HAS_SIM + 4 + 127) // 128) * 128            # 14,080 B/row

_PQV_F32_DEC_CTX: int = _PQV_OFF_DEC_CTX // 4                                # 672
_PQV_F32_ACT_NUMS: int = _PQV_OFF_ACT_NUMS // 4                              # 704
_PQV_I32_ACT_INTS: int = _PQV_OFF_ACT_INTS // 4                              # 2,720
_PQV_I32_HAS_SIM: int = _PQV_OFF_HAS_SIM // 4                                # 3,488

# Mode 2 packed output row: [v_fast, v_shop, v_cond, policy_logits[48], q_probs[48]]
_PQV_OUT_PL_OFF: int = 3
_PQV_OUT_QP_OFF: int = 3 + A_MAX_V4                                          # 51
_PQV_OUT_FLOATS: int = 3 + 2 * A_MAX_V4                                      # 99
_PQV_OUT_BYTES: int = _PQV_OUT_FLOATS * 4                                    # 396 B/row

# CUDA-Graph batch buckets (power-of-two ladder covering B=1..512 for value and B=1..128 for PQV).
_VAL_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
_VAL_MAX_BUCKET: int = _VAL_BUCKETS[-1]
_PQV_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
_PQV_MAX_BUCKET: int = _PQV_BUCKETS[-1]


# ---------------------------------------------------------------------------
# Spec Parsing, Dtype Resolution, Priority & Ensemble Reduction Helpers
# ---------------------------------------------------------------------------


def parse_lcb_mode(lcb_mode: Any) -> int:
    """Normalize `lcb_mode` ('prob'/'logit' or 0/1) to integer protocol code."""
    if isinstance(lcb_mode, bool):
        return _LCB_LOGIT if lcb_mode else _LCB_PROB
    if isinstance(lcb_mode, int):
        if lcb_mode in (_LCB_PROB, _LCB_LOGIT):
            return lcb_mode
        raise ValueError(f"Unsupported integer lcb_mode: {lcb_mode!r}")
    s = str(lcb_mode if lcb_mode is not None else "prob").strip().lower()
    if s in ("", "prob", "p", "0"):
        return _LCB_PROB
    if s in ("logit", "l", "1"):
        return _LCB_LOGIT
    raise ValueError(f"Unsupported lcb_mode: {lcb_mode!r} (expected 'prob' or 'logit')")


def parse_v4_model_spec(spec: str) -> Tuple[List[str], float, str]:
    """Parse `'m0.pt,m1.pt[@[L|P]<beta>]'` into `(model_paths, ucb_beta, lcb_mode)`."""
    if "@" in spec:
        mod_part, beta_s = spec.rsplit("@", 1)
        bs = beta_s.strip()
        if not bs:
            raise ValueError(f"Missing beta value after '@' in model spec: {spec!r}")
        if bs[0] in ("L", "l"):
            lcb_mode = "logit"
            beta = float(bs[1:])
        elif bs[0] in ("P", "p"):
            lcb_mode = "prob"
            beta = float(bs[1:])
        else:
            lcb_mode = "prob"
            beta = float(bs)
    else:
        mod_part, beta, lcb_mode = spec, 0.0, "prob"
    names = [fn.strip() for fn in mod_part.split(",") if fn.strip()]
    return names, beta, lcb_mode


def _resolve_server_dtype(dtype: Optional[str], use_bf16: Optional[bool]) -> Tuple[str, torch.dtype]:
    """Resolve explicit dtype (`'fp16'|'bf16'|'fp32'`) with optional `use_bf16` fallback."""
    if dtype is None:
        norm = "fp32" if use_bf16 is False else "fp16"
    else:
        norm = str(dtype).strip().lower()
        if use_bf16 is False and norm == "fp16":
            norm = "fp32"
        elif use_bf16 is True and norm == "fp16":
            norm = "bf16"
    if norm in ("fp16", "float16"):
        return "fp16", torch.float16
    if norm in ("bf16", "bfloat16"):
        return "bf16", torch.bfloat16
    if norm in ("fp32", "float32"):
        return "fp32", torch.float32
    raise ValueError(f"Unsupported dtype: {dtype!r} (expected 'fp16', 'bf16', or 'fp32')")


def _boost_server_thread_priority() -> None:
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k32.SetThreadPriority.restype = ctypes.c_bool
        k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
    except Exception:
        pass


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _v4_shm_layout(max_batch: int, max_pqv_batch: int) -> Tuple[int, int, int, int]:
    """Return 128B-aligned offsets `(total_bytes, val_out_off, pqv_in_off, pqv_out_off)`."""
    val_out_off = _align128(max_batch * _ROW_BYTES)
    pqv_in_off = _align128(val_out_off + max_batch * 4)
    pqv_out_off = _align128(pqv_in_off + max_pqv_batch * _PQV_ROW_BYTES)
    total_bytes = _align128(pqv_out_off + max_pqv_batch * _PQV_OUT_BYTES)
    return total_bytes, val_out_off, pqv_in_off, pqv_out_off


def _bind_server_views(buf: memoryview, max_batch: int, max_pqv_batch: int) -> Tuple[np.ndarray, ...]:
    """Bind the 4 contiguous SHM views owned by the GPU server thread."""
    _, val_out_off, pqv_in_off, pqv_out_off = _v4_shm_layout(max_batch, max_pqv_batch)
    return (
        np.ndarray((max_batch, _ROW_BYTES), dtype=np.uint8, buffer=buf, offset=0),
        np.ndarray((max_batch,), dtype=np.float32, buffer=buf, offset=val_out_off),
        np.ndarray((max_pqv_batch, _PQV_ROW_BYTES), dtype=np.uint8, buffer=buf, offset=pqv_in_off),
        np.ndarray((max_pqv_batch, _PQV_OUT_FLOATS), dtype=np.float32, buffer=buf, offset=pqv_out_off),
    )


def _bind_worker_views(buf: memoryview, max_batch: int, max_pqv_batch: int) -> Dict[str, np.ndarray]:
    """Bind all zero-copy strided SHM views owned by a CPU worker proxy."""
    _, val_out_off, pqv_in_off, pqv_out_off = _v4_shm_layout(max_batch, max_pqv_batch)
    val_u8 = np.ndarray((max_batch, _ROW_BYTES), dtype=np.uint8, buffer=buf, offset=0)
    pqv_u8 = np.ndarray((max_pqv_batch, _PQV_ROW_BYTES), dtype=np.uint8, buffer=buf, offset=pqv_in_off)
    return {
        "val_u8": val_u8,
        "val_f32": val_u8.view(np.float32)[:, :_N_FLOATS_PAD],
        "val_i32": val_u8.view(np.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS],
        "val_out": np.ndarray((max_batch,), dtype=np.float32, buffer=buf, offset=val_out_off),
        "pqv_u8": pqv_u8,
        "pqv_state_f32": pqv_u8.view(np.float32)[:, :_N_FLOATS_PAD],
        "pqv_state_i32": pqv_u8.view(np.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS],
        "pqv_dec_ctx": np.ndarray(
            (max_pqv_batch, DEC_CTX_V4),
            dtype=np.float32,
            buffer=buf,
            offset=pqv_in_off + _PQV_OFF_DEC_CTX,
            strides=(_PQV_ROW_BYTES, 4),
        ),
        "pqv_act_nums": np.ndarray(
            (max_pqv_batch, A_MAX_V4, ACT_NUMS_V4),
            dtype=np.float32,
            buffer=buf,
            offset=pqv_in_off + _PQV_OFF_ACT_NUMS,
            strides=(_PQV_ROW_BYTES, ACT_NUMS_V4 * 4, 4),
        ),
        "pqv_act_ints": np.ndarray(
            (max_pqv_batch, A_MAX_V4, ACT_INTS_V4),
            dtype=np.int32,
            buffer=buf,
            offset=pqv_in_off + _PQV_OFF_ACT_INTS,
            strides=(_PQV_ROW_BYTES, ACT_INTS_V4 * 4, 4),
        ),
        "pqv_has_sim": np.ndarray(
            (max_pqv_batch,),
            dtype=np.int32,
            buffer=buf,
            offset=pqv_in_off + _PQV_OFF_HAS_SIM,
            strides=(_PQV_ROW_BYTES,),
        ),
        "pqv_out": np.ndarray((max_pqv_batch, _PQV_OUT_FLOATS), dtype=np.float32, buffer=buf, offset=pqv_out_off),
    }


def _to_np(x: Union[np.ndarray, torch.Tensor, Sequence[Any]], dtype: Any) -> np.ndarray:
    arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return np.asarray(arr, dtype=dtype)


def _pack_v4_state_slice(
    batch: Dict[str, Any],
    s: int,
    e: int,
    f32_dst: np.ndarray,
    i32_dst: np.ndarray,
) -> None:
    """Pack `batch[s:e]` L=30 V4 state tensors + aligned `m32` mask directly into SharedMemory."""
    m = e - s

    def _sl(k: str) -> np.ndarray:
        v = batch[k]
        a = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        return a[s:e]

    f = f32_dst[:m]
    f[:, _OFF_GF:_OFF_DF] = _sl("global_feats")
    f[:, _OFF_DF:_OFF_MF] = _sl("deck_feats")
    f[:, _OFF_MF:_OFF_PHF] = _sl("meta_feats")
    f[:, _OFF_PHF:_OFF_SF] = _sl("pack_hand_feats")
    f[:, _OFF_SF:_OFF_OV] = _sl("sim_feats")
    f[:, _OFF_OV:_OFF_HF] = _sl("owned_vouchers")
    f[:, _OFF_HF:_OFF_JN] = _sl("hand_feats").reshape(m, -1)
    f[:, _OFF_JN:_OFF_JS] = _sl("joker_nums").reshape(m, -1)
    f[:, _OFF_JS:_OFF_CN] = _sl("joker_sem").reshape(m, -1)
    f[:, _OFF_CN : _OFF_CN + MAX_CONSUMABLES * 4] = _sl("cons_nums").reshape(m, -1)
    if _OFF_CN + MAX_CONSUMABLES * 4 < _OFF_M32:
        f[:, _OFF_CN + MAX_CONSUMABLES * 4 : _OFF_M32] = 0.0

    # Stride-32 aligned additive attention mask (Token 0 [CLS] ALWAYS unmasked -> matches safe_pm!).
    pm = _sl("pad_mask").astype(np.bool_, copy=False)
    f[:, _OFF_M32] = 0.0
    f[:, _OFF_M32 + 1 : _OFF_M32 + NUM_V4_STATE_TOKENS] = np.where(pm[:, 1:NUM_V4_STATE_TOKENS], _MASK_NEG, 0.0)
    f[:, _OFF_M32 + NUM_V4_STATE_TOKENS : _OFF_M32 + _MASK_PAD] = 0.0

    ii = i32_dst[:m]
    ii[:, _I_BOSS] = _sl("boss_id")
    ii[:, _I_JID:_I_JCAT] = _sl("joker_ids")
    ii[:, _I_JCAT:_I_CID] = _sl("joker_cats").reshape(m, -1)
    ii[:, _I_CID:_I_LCID] = _sl("cons_ids")
    ii[:, _I_LCID] = _sl("last_cons_id")
    ii[:, _I_STAG:_N_INTS] = _sl("skip_tag_ids")


def _pack_v4_pqv_slice(
    batch: Dict[str, Any],
    dec_ctxs: np.ndarray,
    act_ints: np.ndarray,
    act_nums: np.ndarray,
    has_sim: np.ndarray,
    s: int,
    e: int,
    views: Dict[str, np.ndarray],
) -> None:
    """Pack `[s:e]` V4 state + dec_ctx + act_nums + act_ints + per-row `has_sim` into SHM."""
    m = e - s
    _pack_v4_state_slice(batch, s, e, views["pqv_state_f32"], views["pqv_state_i32"])
    views["pqv_dec_ctx"][:m] = dec_ctxs[s:e]
    views["pqv_act_nums"][:m] = act_nums[s:e]
    views["pqv_act_ints"][:m] = act_ints[s:e]
    views["pqv_has_sim"][:m] = has_sim[s:e]


# ---------------------------------------------------------------------------
# Post-Graph FP32 Ensemble Reduction Helpers (Works on GPU & CPU!)
# ---------------------------------------------------------------------------


def reduce_logits_gpu(
    logits_k: torch.Tensor,
    model_idx: int = -1,
    ucb_beta: float = 0.0,
    lcb_mode: Any = _LCB_PROB,
) -> torch.Tensor:
    """FP32 ensemble reduction along dim 0 for `(K, B)` or `(K, B, A)` logits (prob/logit UCB/LCB or Thompson)."""
    k_cnt = int(logits_k.shape[0])
    if k_cnt == 1:
        return torch.sigmoid(logits_k[0])
    if 0 <= model_idx < k_cnt:
        return torch.sigmoid(logits_k[model_idx])
    mode_i = parse_lcb_mode(lcb_mode)
    beta = float(ucb_beta)
    if mode_i == _LCB_LOGIT:
        mu_z = logits_k.mean(dim=0)
        if beta != 0.0:
            mu_z = mu_z + beta * logits_k.std(dim=0, unbiased=False)
        return torch.sigmoid(mu_z)
    probs = torch.sigmoid(logits_k)
    mu_p = probs.mean(dim=0)
    if beta != 0.0:
        return (mu_p + beta * probs.std(dim=0, unbiased=False)).clamp(1e-4, 1.0 - 1e-4)
    return mu_p


def _safe_legal_mask(legal_ba: torch.Tensor) -> torch.Tensor:
    has_legal = legal_ba.any(dim=-1, keepdim=True)
    return torch.cat([legal_ba[:, :1] | (~has_legal), legal_ba[:, 1:]], dim=-1)


def _ensemble_policy_logits(pl_kba: torch.Tensor, legal_ba: torch.Tensor) -> torch.Tensor:
    """Average masked `log_softmax(policy_logits_k)` across K members; illegal slots stay `_MASK_NEG`."""
    safe_leg = _safe_legal_mask(legal_ba)
    masked = torch.where(safe_leg.unsqueeze(0), pl_kba, torch.full_like(pl_kba, -1e9))
    mean_log_p = F.log_softmax(masked, dim=-1).mean(dim=0)
    return torch.where(legal_ba, mean_log_p, torch.full_like(mean_log_p, _MASK_NEG))


def _reduce_logits_chunk(
    logits_k: torch.Tensor,
    chunk_reqs: Sequence[Tuple[int, int, int, int, int, float, int]],
    scratch_dst: torch.Tensor,
) -> torch.Tensor:
    """Reduce `(K, B, ...)` FP32 logits supporting mixed prob-LCB, logit-LCB, and Thompson per worker request."""
    K, total_n = int(logits_k.shape[0]), int(logits_k.shape[1])
    if K == 1:
        return torch.sigmoid(logits_k[0])
    _, _, _, midx0, lcb0, beta0, _ = chunk_reqs[0]
    if all(r[3] == midx0 and r[4] == lcb0 and r[5] == beta0 for r in chunk_reqs):
        return reduce_logits_gpu(logits_k, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)
    if all(0 <= r[3] < K for r in chunk_reqs):
        row_midx = torch.empty((total_n,), dtype=torch.long, device=logits_k.device)
        off = 0
        for _, _, n, midx, _, _, _ in chunk_reqs:
            row_midx[off : off + n] = midx
            off += n
        return torch.sigmoid(logits_k[row_midx, torch.arange(total_n, device=logits_k.device)])

    probs = mu_p = sd_p = mu_z = sd_z = None
    dst, off = scratch_dst[:total_n], 0
    for _, _, n, midx, lcb_i, beta, _ in chunk_reqs:
        sl = slice(off, off + n)
        if 0 <= midx < K:
            probs = torch.sigmoid(logits_k) if probs is None else probs
            dst[sl] = probs[midx, sl]
        elif lcb_i == _LCB_LOGIT:
            mu_z = logits_k.mean(dim=0) if mu_z is None else mu_z
            if beta != 0.0:
                sd_z = logits_k.std(dim=0, unbiased=False) if sd_z is None else sd_z
                dst[sl] = torch.sigmoid(mu_z[sl] + float(beta) * sd_z[sl])
            else:
                dst[sl] = torch.sigmoid(mu_z[sl])
        else:
            probs = torch.sigmoid(logits_k) if probs is None else probs
            mu_p = probs.mean(dim=0) if mu_p is None else mu_p
            if beta != 0.0:
                sd_p = probs.std(dim=0, unbiased=False) if sd_p is None else sd_p
                dst[sl] = (mu_p[sl] + float(beta) * sd_p[sl]).clamp(1e-4, 1.0 - 1e-4)
            else:
                dst[sl] = mu_p[sl]
        off += n
    return dst


def _reduce_pqv_chunk_gpu(
    vf_z_kb: torch.Tensor,
    vs_z_kb: torch.Tensor,
    vc_z_kb: torch.Tensor,
    pl_kba: torch.Tensor,
    q_z_kba: torch.Tensor,
    legal_ba: torch.Tensor,
    chunk_reqs: Sequence[Tuple[int, int, int, int, int, float, int]],
    out_pqv_gpu: torch.Tensor,
    val_scratch_gpu: torch.Tensor,
) -> torch.Tensor:
    """Pack FP32 reduced Mode-2 outputs into `(total_n, 99)` `[vf, vs, vc, pl[48], qp[48]]`."""
    K, total_n = int(vf_z_kb.shape[0]), int(vf_z_kb.shape[1])
    dst = out_pqv_gpu[:total_n]

    if K == 1:
        dst[:, 0] = torch.sigmoid(vf_z_kb[0])
        dst[:, 1] = torch.sigmoid(vs_z_kb[0])
        dst[:, 2] = torch.sigmoid(vc_z_kb[0])
        dst[:, _PQV_OUT_PL_OFF:_PQV_OUT_QP_OFF] = pl_kba[0]
        dst[:, _PQV_OUT_QP_OFF:_PQV_OUT_FLOATS] = torch.sigmoid(q_z_kba[0])
        return dst

    _, _, _, midx0, lcb0, beta0, _ = chunk_reqs[0]
    if all(r[3] == midx0 and r[4] == lcb0 and r[5] == beta0 for r in chunk_reqs):
        dst[:, 0] = reduce_logits_gpu(vf_z_kb, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)
        dst[:, 1] = reduce_logits_gpu(vs_z_kb, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)
        dst[:, 2] = reduce_logits_gpu(vc_z_kb, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)
        dst[:, _PQV_OUT_PL_OFF:_PQV_OUT_QP_OFF] = (
            pl_kba[midx0] if 0 <= midx0 < K else _ensemble_policy_logits(pl_kba, legal_ba)
        )
        dst[:, _PQV_OUT_QP_OFF:_PQV_OUT_FLOATS] = reduce_logits_gpu(
            q_z_kba, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0
        )
        return dst

    dst[:, 0] = _reduce_logits_chunk(vf_z_kb, chunk_reqs, val_scratch_gpu)
    dst[:, 1] = _reduce_logits_chunk(vs_z_kb, chunk_reqs, val_scratch_gpu)
    dst[:, 2] = _reduce_logits_chunk(vc_z_kb, chunk_reqs, val_scratch_gpu)
    dst[:, _PQV_OUT_QP_OFF:_PQV_OUT_FLOATS] = _reduce_logits_chunk(
        q_z_kba, chunk_reqs, dst[:, _PQV_OUT_QP_OFF:_PQV_OUT_FLOATS]
    )

    ens_pl: Optional[torch.Tensor] = None
    off = 0
    for _, _, n, midx, _, _, _ in chunk_reqs:
        sl = slice(off, off + n)
        if 0 <= midx < K:
            dst[sl, _PQV_OUT_PL_OFF:_PQV_OUT_QP_OFF] = pl_kba[midx, sl]
        else:
            if ens_pl is None:
                ens_pl = _ensemble_policy_logits(pl_kba, legal_ba)
            dst[sl, _PQV_OUT_PL_OFF:_PQV_OUT_QP_OFF] = ens_pl[sl]
        off += n
    return dst


# ---------------------------------------------------------------------------
# Fused Batched K-Model V4 Homogeneous Ensemble (CUDA-Graph Capturable)
# ---------------------------------------------------------------------------


def _stack_lin(linears: Sequence[nn.Linear], dev: torch.device, dt: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    W = torch.stack([l.weight.detach().t() for l in linears], dim=0).to(dev, dtype=dt).contiguous()
    b = torch.stack([l.bias.detach() for l in linears], dim=0).to(dev, dtype=dt).unsqueeze(1).contiguous()
    return W, b


def _stack_lin_nobias(linears: Sequence[nn.Linear], dev: torch.device, dt: torch.dtype) -> torch.Tensor:
    return torch.stack([l.weight.detach().t() for l in linears], dim=0).to(dev, dtype=dt).contiguous()


def _stack_ln(lns: Sequence[nn.LayerNorm], dev: torch.device, dt: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.stack([l.weight.detach() for l in lns], dim=0).to(dev, dtype=dt).contiguous(),
        torch.stack([l.bias.detach() for l in lns], dim=0).to(dev, dtype=dt).contiguous(),
    )


def _fold_ln_lin(
    lns: Sequence[nn.LayerNorm],
    linears: Sequence[nn.Linear],
    dev: torch.device,
    dt: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    Ws, bs = [], []
    for ln, lin in zip(lns, linears):
        wl, bl = ln.weight.detach().float(), ln.bias.detach().float()
        W, b = lin.weight.detach().float().t(), lin.bias.detach().float()
        Ws.append(W * wl.unsqueeze(1))
        bs.append(bl @ W + b)
    return (
        torch.stack(Ws, dim=0).to(dev, dtype=dt).contiguous(),
        torch.stack(bs, dim=0).to(dev, dtype=dt).unsqueeze(1).contiguous(),
    )


class _FusedHomogeneousV4Ensemble(nn.Module):
    """Fuses K identical-architecture `BalatroV4Net`s into one vectorized, zero-sync CUDA-Graph runner."""

    def __init__(self, models_list: Sequence[BalatroV4Net], dev: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        K = len(models_list)
        m0 = models_list[0]
        self.K = K
        self.d_model = int(m0.d_model)
        self.n_heads = int(m0.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_state_layers = int(m0.n_state_layers)
        self.n_action_layers = int(m0.n_action_layers)
        self.arch_kind = str(m0.arch_kind)
        self.is_equivariant = bool(m0.is_equivariant)
        self.use_swiglu = bool(m0.use_swiglu)
        self.use_state_film = bool(m0.use_state_film)
        self.dtype = dtype

        self.j_in_dim = int(m0.joker_proj[0].in_features)
        self.meta_in_dim = int(m0.meta_proj[0].in_features)
        self.act_in_dim = int(m0.act_proj[0].in_features)
        exp_meta_in = V4_META_DIM + 32 + 2 * 24
        exp_act_in = 24 + 32 + JOKER_SEM_DIM + 16 + 16 + 16 + 32 + 24 + 16 + 24 + 8 + 8 + 8 + ACT_NUMS_V4 + 4
        exp_sfilm_in = V4_GLOBAL_DIM + V4_DECK_DIM + V4_META_DIM
        for mi, m in enumerate(models_list):
            if int(m.meta_proj[0].in_features) != exp_meta_in:
                raise ValueError(f"Model[{mi}] meta_proj in_features={m.meta_proj[0].in_features} != {exp_meta_in}")
            if int(m.ctx_proj[0].in_features) != DEC_CTX_V4:
                raise ValueError(f"Model[{mi}] ctx_proj in_features={m.ctx_proj[0].in_features} != {DEC_CTX_V4}")
            if int(m.act_proj[0].in_features) != exp_act_in:
                raise ValueError(f"Model[{mi}] act_proj in_features={m.act_proj[0].in_features} != {exp_act_in}")
            if self.use_state_film:
                assert m.state_film_ctx is not None
                if int(m.state_film_ctx[0].in_features) != exp_sfilm_in:
                    raise ValueError(
                        f"Model[{mi}] state_film_ctx in_features={m.state_film_ctx[0].in_features} != {exp_sfilm_in}"
                    )
        D = self.d_model

        with torch.no_grad():
            self.register_buffer("inv_tf", torch.stack([1.0 / m.temp_fast.float().clamp(min=1e-3) for m in models_list]).to(dev).view(K, 1))
            self.register_buffer("inv_tfull", torch.stack([1.0 / m.temp_full.float().clamp(min=1e-3) for m in models_list]).to(dev).view(K, 1))
            self.register_buffer("inv_tshop", torch.stack([1.0 / m.temp_shop.float().clamp(min=1e-3) for m in models_list]).to(dev).view(K, 1))
            self.register_buffer("inv_tpol", torch.stack([1.0 / m.temp_pol.float().clamp(min=1e-3) for m in models_list]).to(dev).view(K, 1, 1))
            self.register_buffer("jsem_tbl", m0.joker_sem_table.detach().to(dev, dtype=dtype).contiguous())

            tw = torch.stack([m.token_type_emb.weight.detach().float() for m in models_list], dim=0).to(dev)
            cls_t = torch.stack([m.cls_token.detach().float().squeeze(0) for m in models_list], dim=0).to(dev)
            self.register_buffer("cls_tok", (cls_t + tw[:, 0:1, :]).to(dtype).unsqueeze(1).contiguous())

            def _se(getter: Any, add_b: Optional[torch.Tensor] = None) -> torch.Tensor:
                w = torch.stack([getter(m).weight.detach().float() for m in models_list], dim=0).to(dev)
                if add_b is not None:
                    w = w + add_b
                return w.to(dtype).permute(1, 0, 2).contiguous().view(w.shape[1], K * w.shape[2])

            # Shared state + action embeddings
            self.register_buffer("boss_w", _se(lambda m: m.boss_emb, tw[:, 2:3, :]))
            self.register_buffer("jid_w", _se(lambda m: m.joker_id_emb))
            self.register_buffer("jed_w", _se(lambda m: m.joker_ed_emb))
            self.register_buffer("jrar_w", _se(lambda m: m.joker_rar_emb))
            self.register_buffer("jstk_w", _se(lambda m: m.joker_stk_emb))
            self.register_buffer("jvis_w", _se(lambda m: m.joker_vis_emb))
            self.register_buffer("cid_w", _se(lambda m: m.cons_id_emb))
            self.register_buffer("tag_w", _se(lambda m: m.tag_emb))

            # Action-only embeddings
            for bn, getter in (
                ("at_w", lambda m: m.act_type_emb),
                ("av_w", lambda m: m.voucher_emb),
                ("ab_w", lambda m: m.booster_emb),
                ("aenh_w", lambda m: m.card_enh_emb),
                ("aseal_w", lambda m: m.card_seal_emb),
                ("asuit_w", lambda m: m.card_suit_emb),
            ):
                self.register_buffer(bn, _se(getter))

            # Single-token state projections (token_type_emb folded into LN bias!)
            for name, fn, twi in (
                ("global", lambda m: m.global_proj, 1),
                ("voucher", lambda m: m.voucher_proj, 3),
                ("meta", lambda m: m.meta_proj, 7),
                ("pack", lambda m: m.pack_hand_proj, 8),
            ):
                W, b = _stack_lin([fn(m)[0] for m in models_list], dev, dtype)
                lnw, lnb = _stack_ln([fn(m)[1] for m in models_list], dev, torch.float32)
                self.register_buffer(f"{name}_W", W)
                self.register_buffer(f"{name}_b", b)
                self.register_buffer(f"{name}_lnw", lnw.to(dtype).view(K, 1, D).contiguous())
                self.register_buffer(f"{name}_lnb", (lnb + tw[:, twi, :]).to(dtype).view(K, 1, D).contiguous())

            # Multi-slot state projections (slot_emb + token_type_emb + LN bias folded into *_pos!)
            for name, fn, sfn, n_sl, twi in (
                ("hand", lambda m: m.hand_proj, lambda m: m.hand_pos_emb, NUM_HANDS, 4),
                ("joker", lambda m: m.joker_proj, lambda m: m.joker_slot_emb, MAX_JOKERS, 5),
                ("cons", lambda m: m.cons_proj, lambda m: m.cons_slot_emb, MAX_CONSUMABLES, 6),
            ):
                W, b = _stack_lin([fn(m)[0] for m in models_list], dev, dtype)
                lnw, lnb = _stack_ln([fn(m)[1] for m in models_list], dev, torch.float32)
                slot = (
                    torch.zeros((K, n_sl, D), dtype=torch.float32, device=dev)
                    if sfn(m0) is None
                    else torch.stack([sfn(m).weight.detach().float() for m in models_list], dim=0).to(dev)
                )
                self.register_buffer(f"{name}_W", W)
                self.register_buffer(f"{name}_b", b)
                self.register_buffer(f"{name}_lnw", lnw.to(dtype).view(K, 1, 1, D).contiguous())
                self.register_buffer(
                    f"{name}_pos",
                    (slot + tw[:, twi : twi + 1, :] + lnb.unsqueeze(1)).to(dtype).unsqueeze(1).contiguous(),
                )

            # Equivariant pairwise Joker attention bias
            if self.is_equivariant:
                pw = torch.stack(
                    [
                        m.pair_w.detach().float().transpose(0, 1).reshape(_JOKER_PAIR_DIM, self.n_heads * _JOKER_PAIR_DIM)
                        for m in models_list
                    ],
                    dim=0,
                ).to(dev, dtype=dtype).contiguous()
                self.register_buffer("pair_W", pw)

            # SwiGLU-FiLM state context MLP
            if self.use_state_film:
                W, b = _stack_lin([m.state_film_ctx[0] for m in models_list], dev, dtype)
                lnw, lnb = _stack_ln([m.state_film_ctx[2] for m in models_list], dev, dtype)
                self.register_buffer("sfilm_W", W)
                self.register_buffer("sfilm_b", b)
                self.register_buffer("sfilm_lnw", lnw.view(K, 1, D).contiguous())
                self.register_buffer("sfilm_lnb", lnb.view(K, 1, D).contiguous())

            # State Transformer encoder layers
            for li in range(self.n_state_layers):
                lyrs = [m.state_encoder.layers[li] for m in models_list]
                qkvW, qkvb = _fold_ln_lin([l.norm1 for l in lyrs], [l.qkv for l in lyrs], dev, dtype)
                g1 = torch.stack([torch.sigmoid(l.gate_attn.detach().float()) for l in lyrs], dim=0).to(dev, dtype=dtype)
                g2 = torch.stack([torch.sigmoid(l.gate_ffn.detach().float()) for l in lyrs], dim=0).to(dev, dtype=dtype)
                opW, opb = _stack_lin([l.out_proj for l in lyrs], dev, dtype)
                ff2W, ff2b = _stack_lin([l.ff2 for l in lyrs], dev, dtype)

                if self.use_state_film:
                    # FiLM sits between norm2 and ff1 -> keep norm2 and ff1 separate!
                    n2w, n2b = _stack_ln([l.norm2 for l in lyrs], dev, dtype)
                    ff1W, ff1b = _stack_lin([l.ff1 for l in lyrs], dev, dtype)
                    fmW, fmb = _stack_lin([l.film_mod for l in lyrs], dev, dtype)
                    self.register_buffer(f"l{li}_n2w", n2w.view(K, 1, D).contiguous())
                    self.register_buffer(f"l{li}_n2b", n2b.view(K, 1, D).contiguous())
                    self.register_buffer(f"l{li}_fm_W", fmW)
                    self.register_buffer(f"l{li}_fm_b", fmb)
                else:
                    ff1W, ff1b = _fold_ln_lin([l.norm2 for l in lyrs], [l.ff1 for l in lyrs], dev, dtype)

                for sfx, t in (
                    ("qkv_W", qkvW),
                    ("qkv_b", qkvb),
                    ("op_W", (opW * g1.unsqueeze(1)).contiguous()),
                    ("op_b", (opb * g1.unsqueeze(1)).contiguous()),
                    ("ff1_W", ff1W),
                    ("ff1_b", ff1b),
                    ("ff2_W", (ff2W * g2.unsqueeze(1)).contiguous()),
                    ("ff2_b", (ff2b * g2.unsqueeze(1)).contiguous()),
                ):
                    self.register_buffer(f"l{li}_{sfx}", t)

            enw, enb = _stack_ln([m.state_encoder.norm for m in models_list], dev, dtype)
            self.register_buffer("enc_nw", enw.view(K, 1, D).contiguous())
            self.register_buffer("enc_nb", enb.view(K, 1, D).contiguous())

            # Backbone value heads (v_fast, sim_film_mlp, sim_proj, cond_win_head)
            for name, fn in (
                ("fast0", lambda m: m.fast_win_head[0]),
                ("fast2", lambda m: m.fast_win_head[2]),
                ("sff0", lambda m: m.sim_film_mlp[0]),
                ("sff2", lambda m: m.sim_film_mlp[2]),
                ("sim0", lambda m: m.sim_proj[0]),
                ("cond0", lambda m: m.cond_win_head[0]),
                ("cond2", lambda m: m.cond_win_head[2]),
            ):
                W, b = _stack_lin([fn(m) for m in models_list], dev, dtype)
                self.register_buffer(f"{name}_W", W)
                self.register_buffer(f"{name}_b", b)

            # Action decoder input projections & entity cross-injection
            for pfx, fn, ln_shape in (
                ("ctx", lambda m: m.ctx_proj, (K, 1, D)),
                ("act", lambda m: m.act_proj, (K, 1, 1, D)),
            ):
                W, b = _stack_lin([fn(m)[0] for m in models_list], dev, dtype)
                lnw, lnb = _stack_ln([fn(m)[1] for m in models_list], dev, dtype)
                self.register_buffer(f"{pfx}_W", W)
                self.register_buffer(f"{pfx}_b", b)
                self.register_buffer(f"{pfx}_lnw", lnw.view(*ln_shape).contiguous())
                self.register_buffer(f"{pfx}_lnb", lnb.view(*ln_shape).contiguous())

            for bn, fn in (("wvic_W", lambda m: m.w_vic), ("whc_W", lambda m: m.w_hc), ("whd_W", lambda m: m.w_hd)):
                self.register_buffer(bn, _stack_lin_nobias([fn(m) for m in models_list], dev, dtype))

            for pfx, fn in (("act_in", lambda m: m.act_in_norm), ("act_out", lambda m: m.action_norm)):
                nw, nb = _stack_ln([fn(m) for m in models_list], dev, dtype)
                self.register_buffer(f"{pfx}_nw", nw.view(K, 1, 1, D).contiguous())
                self.register_buffer(f"{pfx}_nb", nb.view(K, 1, 1, D).contiguous())

            # Action-Set Transformer Decoder layers
            for pi in range(self.n_action_layers):
                lyrs = [m.action_layers[pi] for m in models_list]
                cqW, cqb = _fold_ln_lin([l.norm_cross for l in lyrs], [l.cross_q for l in lyrs], dev, dtype)
                ckvW, ckvb = _fold_ln_lin([l.norm_mem for l in lyrs], [l.cross_kv for l in lyrs], dev, dtype)
                sqkvW, sqkvb = _fold_ln_lin([l.norm_self for l in lyrs], [l.self_qkv for l in lyrs], dev, dtype)
                ff1W, ff1b = _fold_ln_lin([l.norm_ffn for l in lyrs], [l.ff1 for l in lyrs], dev, dtype)
                gc = torch.stack([torch.sigmoid(l.gate_cross.detach().float()) for l in lyrs], dim=0).to(dev, dtype=dtype)
                gs = torch.stack([torch.sigmoid(l.gate_self.detach().float()) for l in lyrs], dim=0).to(dev, dtype=dtype)
                gf = torch.stack([torch.sigmoid(l.gate_ffn.detach().float()) for l in lyrs], dim=0).to(dev, dtype=dtype)
                coW, cob = _stack_lin([l.cross_out for l in lyrs], dev, dtype)
                soW, sob = _stack_lin([l.self_out for l in lyrs], dev, dtype)
                ff2W, ff2b = _stack_lin([l.ff2 for l in lyrs], dev, dtype)
                for sfx, t in (
                    ("cq_W", cqW),
                    ("cq_b", cqb),
                    ("ckv_W", ckvW),
                    ("ckv_b", ckvb),
                    ("co_W", (coW * gc.unsqueeze(1)).contiguous()),
                    ("co_b", (cob * gc.unsqueeze(1)).contiguous()),
                    ("sqkv_W", sqkvW),
                    ("sqkv_b", sqkvb),
                    ("so_W", (soW * gs.unsqueeze(1)).contiguous()),
                    ("so_b", (sob * gs.unsqueeze(1)).contiguous()),
                    ("ff1_W", ff1W),
                    ("ff1_b", ff1b),
                    ("ff2_W", (ff2W * gf.unsqueeze(1)).contiguous()),
                    ("ff2_b", (ff2b * gf.unsqueeze(1)).contiguous()),
                ):
                    self.register_buffer(f"p{pi}_{sfx}", t)

            # Action decoder output heads (v_shop_pool_score, v_shop_head, adv_head, policy_head)
            for name, fn in (
                ("vspool", lambda m: m.v_shop_pool_score),
                ("vs0", lambda m: m.v_shop_head[0]),
                ("vs2", lambda m: m.v_shop_head[2]),
                ("adv0", lambda m: m.adv_head[0]),
                ("adv2", lambda m: m.adv_head[2]),
                ("pol0", lambda m: m.policy_head[0]),
                ("pol2", lambda m: m.policy_head[2]),
            ):
                W, b = _stack_lin([fn(m) for m in models_list], dev, dtype)
                self.register_buffer(f"{name}_W", W)
                self.register_buffer(f"{name}_b", b)

            # For K=1, pre-transpose weights for cuBLASLt F.linear fast path
            if K == 1:
                for kn in list(self._buffers.keys()):
                    if kn.endswith("_W"):
                        self.register_buffer(kn + "t", self._buffers[kn][0].t().contiguous())
                    elif kn.endswith("_b"):
                        self.register_buffer(kn + "1", self._buffers[kn].view(-1).contiguous())

    def _lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if self.K == 1:
            return F.linear(x, getattr(self, name + "_Wt"), getattr(self, name + "_b1"))
        return torch.baddbmm(getattr(self, name + "_b"), x, getattr(self, name + "_W"))

    def _lin_nb(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if self.K == 1:
            return F.linear(x, getattr(self, name + "_Wt"))
        return torch.bmm(x, getattr(self, name + "_W"))

    def _lin_shared(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if self.K == 1:
            return F.linear(x, getattr(self, name + "_Wt"), getattr(self, name + "_b1")).unsqueeze(0)
        return torch.matmul(x, getattr(self, name + "_W")) + getattr(self, name + "_b")

    def _ek(self, idx: torch.Tensor, w: torch.Tensor, E: int) -> torch.Tensor:
        if self.K == 1:
            return F.embedding(idx, w).unsqueeze(0)
        out = F.embedding(idx, w).view(*idx.shape, self.K, E)
        return out.permute([out.ndim - 2] + list(range(out.ndim - 2)) + [out.ndim - 1])

    def _ff_act(self, h: torch.Tensor) -> torch.Tensor:
        if self.use_swiglu:
            g, u = h.chunk(2, dim=-1)
            return F.silu(g) * u
        return F.gelu(h)

    @staticmethod
    def _gather_with_zero_k(tokens_kbnd: torch.Tensor, idx_ba: torch.Tensor) -> torch.Tensor:
        K, B, N, D = tokens_kbnd.shape
        table = torch.cat(
            [torch.zeros((K, B, 1, D), dtype=tokens_kbnd.dtype, device=tokens_kbnd.device), tokens_kbnd], dim=2
        )
        return torch.gather(
            table, 2, idx_ba.long().clamp(0, N).view(1, B, idx_ba.shape[1], 1).expand(K, B, idx_ba.shape[1], D)
        )

    def _encode_state(
        self,
        f_all: torch.Tensor,
        i_all: torch.Tensor,
        return_cls_only: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Encode `L = 30` relational state tokens -> `(cls[K,B,D], h_raw[K,B,30,D]|None, sf[B,10], m32[B,32])`."""
        K, B, D = self.K, f_all.shape[0], self.d_model
        nh, hd, L = self.n_heads, self.head_dim, NUM_V4_STATE_TOKENS

        gf_df = f_all[:, _OFF_GF:_OFF_MF]  # contiguous (B, 100)
        mf = f_all[:, _OFF_MF:_OFF_PHF]
        phf = f_all[:, _OFF_PHF:_OFF_SF]
        sf = f_all[:, _OFF_SF:_OFF_OV]
        ov = f_all[:, _OFF_OV:_OFF_HF]
        hf = f_all[:, _OFF_HF:_OFF_JN].view(B, NUM_HANDS, 6)
        jn = f_all[:, _OFF_JN:_OFF_JS].view(B, MAX_JOKERS, V4_JOKER_NUM_DIM)
        js = f_all[:, _OFF_JS:_OFF_CN].view(B, MAX_JOKERS, JOKER_SEM_DIM)
        cn = f_all[:, _OFF_CN : _OFF_CN + MAX_CONSUMABLES * 4].view(B, MAX_CONSUMABLES, 4)
        m32 = f_all[:, _OFF_M32 : _OFF_M32 + _MASK_PAD]

        bid = i_all[:, _I_BOSS].clamp(0, BLIND_VOCAB_SIZE - 1)
        ji = i_all[:, _I_JID:_I_JCAT].clamp(0, JOKER_VOCAB_SIZE - 1)
        jc = i_all[:, _I_JCAT:_I_CID].view(B, MAX_JOKERS, 4)
        ci = i_all[:, _I_CID:_I_LCID].clamp(0, CONS_VOCAB_SIZE - 1)
        lcid = i_all[:, _I_LCID].clamp(0, CONS_VOCAB_SIZE - 1)
        stags = i_all[:, _I_STAG:_N_INTS].clamp(0, N_TAGS - 1)

        g_tok = (F.layer_norm(self._lin_shared(gf_df, "global"), (D,)) * self.global_lnw + self.global_lnb).unsqueeze(2)
        b_tok = self._ek(bid, self.boss_w, D).unsqueeze(2)
        v_tok = (F.layer_norm(self._lin_shared(ov, "voucher"), (D,)) * self.voucher_lnw + self.voucher_lnb).unsqueeze(2)

        h_lin = (
            F.linear(hf, self.hand_Wt, self.hand_b1).unsqueeze(0)
            if K == 1
            else (torch.matmul(hf.unsqueeze(0), self.hand_W.unsqueeze(1)) + self.hand_b.unsqueeze(1))
        )
        h_tok = F.layer_norm(h_lin, (D,)) * self.hand_lnw + self.hand_pos

        j_in = torch.cat(
            [
                self._ek(ji, self.jid_w, 32),
                self._ek(jc[..., 0].clamp(0, N_EDITIONS - 1), self.jed_w, 16),
                self._ek(jc[..., 1].clamp(0, N_RARITIES - 1), self.jrar_w, 16),
                self._ek(jc[..., 2].clamp(0, N_STICKERS - 1), self.jstk_w, 16),
                self._ek(jc[..., 3].clamp(0, 2), self.jvis_w, 8),
                jn.unsqueeze(0).expand(K, -1, -1, -1),
                js.unsqueeze(0).expand(K, -1, -1, -1),
            ],
            dim=-1,
        ).reshape(K, B * MAX_JOKERS, self.j_in_dim)
        j_tok = F.layer_norm(self._lin(j_in, "joker").view(K, B, MAX_JOKERS, D), (D,)) * self.joker_lnw + self.joker_pos

        c_in = torch.cat([self._ek(ci, self.cid_w, 32), cn.unsqueeze(0).expand(K, -1, -1, -1)], dim=-1).reshape(
            K, B * MAX_CONSUMABLES, 36
        )
        c_tok = F.layer_norm(self._lin(c_in, "cons").view(K, B, MAX_CONSUMABLES, D), (D,)) * self.cons_lnw + self.cons_pos

        meta_in = torch.cat(
            [
                mf.unsqueeze(0).expand(K, -1, -1),
                self._ek(lcid, self.cid_w, 32),
                self._ek(stags[:, 0], self.tag_w, 24),
                self._ek(stags[:, 1], self.tag_w, 24),
            ],
            dim=-1,
        )
        meta_tok = (F.layer_norm(self._lin(meta_in, "meta"), (D,)) * self.meta_lnw + self.meta_lnb).unsqueeze(2)
        pack_tok = (F.layer_norm(self._lin_shared(phf, "pack"), (D,)) * self.pack_lnw + self.pack_lnb).unsqueeze(2)

        x = torch.cat(
            [self.cls_tok.expand(K, B, 1, D), g_tok, b_tok, v_tok, h_tok, j_tok, c_tok, meta_tok, pack_tok],
            dim=2,
        )

        # Stride-32 aligned additive attention mask sliced to L = 30
        cls_mask = m32.unsqueeze(0).expand(K, B, _MASK_PAD).reshape(K * B, 1, 1, _MASK_PAD)[..., :L]
        if self.is_equivariant:
            j_live = (
                ((m32[:, _JOKER_OFF : _JOKER_OFF + MAX_JOKERS] > -1.0) & (jc[..., 3] == 1) & (jn[..., 7] < 0.5))
                .to(self.dtype)
                .unsqueeze(-1)
            )
            jf = torch.cat([js, jn[..., :3], jn[..., 11:14]], dim=-1) * j_live
            if K == 1:
                pj = F.linear(jf, self.pair_Wt).view(B, MAX_JOKERS, nh, _JOKER_PAIR_DIM).transpose(1, 2)
                jf_t = jf.unsqueeze(1).transpose(-1, -2)
            else:
                pj = (
                    torch.matmul(jf.reshape(B * MAX_JOKERS, _JOKER_PAIR_DIM), self.pair_W)
                    .view(K * B, MAX_JOKERS, nh, _JOKER_PAIR_DIM)
                    .transpose(1, 2)
                )
                jf_t = (
                    jf.unsqueeze(0)
                    .expand(K, B, MAX_JOKERS, _JOKER_PAIR_DIM)
                    .reshape(K * B, 1, MAX_JOKERS, _JOKER_PAIR_DIM)
                    .transpose(-1, -2)
                )
            pb = 2.0 * torch.tanh(torch.matmul(pj, jf_t))
            full_m_pad = (
                m32.unsqueeze(0)
                .expand(K, B, _MASK_PAD)
                .reshape(K * B, 1, 1, _MASK_PAD)
                .expand(K * B, nh, L, _MASK_PAD)
                .clone()
            )
            j_end = _JOKER_OFF + MAX_JOKERS
            full_m_pad[:, :, _JOKER_OFF:j_end, _JOKER_OFF:j_end] = full_m_pad[:, :, _JOKER_OFF:j_end, _JOKER_OFF:j_end] + pb
            attn_mask_full = full_m_pad[..., :L]
        else:
            attn_mask_full = cls_mask

        film_ctx: Optional[torch.Tensor] = None
        if self.use_state_film:
            ctx_in = f_all[:, _OFF_GF:_OFF_PHF]  # contiguous [gf, df, mf] (B, 164)
            film_ctx = F.layer_norm(F.gelu(self._lin_shared(ctx_in, "sfilm")), (D,)) * self.sfilm_lnw + self.sfilm_lnb

        for li in range(self.n_state_layers):
            is_last_cls = return_cls_only and (li == self.n_state_layers - 1)
            nx = F.layer_norm(x, (D,))
            if is_last_cls:
                if K == 1:
                    qkvWt, qkvb1 = getattr(self, f"l{li}_qkv_Wt"), getattr(self, f"l{li}_qkv_b1")
                    q = F.linear(nx[0, :, 0, :], qkvWt[:D], qkvb1[:D]).view(B, 1, nh, hd).transpose(1, 2)
                    kv = F.linear(nx[0], qkvWt[D:], qkvb1[D:]).view(B, L, 2, nh, hd).transpose(1, 3)
                else:
                    qkvW, qkvb = getattr(self, f"l{li}_qkv_W"), getattr(self, f"l{li}_qkv_b")
                    q = torch.baddbmm(qkvb[:, :, :D], nx[:, :, 0, :], qkvW[:, :, :D]).view(K * B, 1, nh, hd).transpose(1, 2)
                    kv = (
                        torch.baddbmm(qkvb[:, :, D:], nx.reshape(K, B * L, D), qkvW[:, :, D:])
                        .view(K * B, L, 2, nh, hd)
                        .transpose(1, 3)
                    )
                ao = F.scaled_dot_product_attention(q, kv[:, :, 0], kv[:, :, 1], attn_mask=cls_mask)
                x = x[:, :, 0, :] + self._lin(ao.transpose(1, 2).reshape(K, B, D), f"l{li}_op")
                if self.use_state_film:
                    assert film_ctx is not None
                    h2 = F.layer_norm(x, (D,)) * getattr(self, f"l{li}_n2w") + getattr(self, f"l{li}_n2b")
                    gamma, beta = self._lin(film_ctx, f"l{li}_fm").chunk(2, dim=-1)
                    h2 = h2 * (1.0 + 0.5 * torch.tanh(gamma)) + beta
                    x = x + self._lin(self._ff_act(self._lin(h2, f"l{li}_ff1")), f"l{li}_ff2")
                else:
                    x = x + self._lin(self._ff_act(self._lin(F.layer_norm(x, (D,)), f"l{li}_ff1")), f"l{li}_ff2")
            else:
                qkv = self._lin(nx.reshape(K, B * L, D), f"l{li}_qkv").view(K * B, L, 3, nh, hd).transpose(1, 3)
                ao = F.scaled_dot_product_attention(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], attn_mask=attn_mask_full)
                x = x + self._lin(ao.transpose(1, 2).reshape(K, B * L, D), f"l{li}_op").view(K, B, L, D)
                if self.use_state_film:
                    assert film_ctx is not None
                    h2 = (
                        F.layer_norm(x, (D,)) * getattr(self, f"l{li}_n2w").unsqueeze(2)
                        + getattr(self, f"l{li}_n2b").unsqueeze(2)
                    )
                    gamma, beta = self._lin(film_ctx, f"l{li}_fm").chunk(2, dim=-1)
                    h2 = h2 * (1.0 + 0.5 * torch.tanh(gamma.unsqueeze(2))) + beta.unsqueeze(2)
                    fh = self._ff_act(self._lin(h2.reshape(K, B * L, D), f"l{li}_ff1"))
                    x = x + self._lin(fh, f"l{li}_ff2").view(K, B, L, D)
                else:
                    fh = self._ff_act(self._lin(F.layer_norm(x, (D,)).reshape(K, B * L, D), f"l{li}_ff1"))
                    x = x + self._lin(fh, f"l{li}_ff2").view(K, B, L, D)

        if return_cls_only:
            cls = F.layer_norm(x, (D,)) * self.enc_nw + self.enc_nb
            return cls, None, sf, m32
        h_raw = F.layer_norm(x, (D,)) * self.enc_nw.unsqueeze(2) + self.enc_nb.unsqueeze(2)
        return h_raw[:, :, 0, :], h_raw, sf, m32

    def _v_fast_raw(self, cls: torch.Tensor) -> torch.Tensor:
        return self._lin(F.gelu(self._lin(cls, "fast0")), "fast2").squeeze(-1)

    def _v_cond_logit(self, cls: torch.Tensor, sf: torch.Tensor, v_fast_raw: torch.Tensor) -> torch.Tensor:
        gamma, beta = self._lin(F.gelu(self._lin_shared(sf, "sff0")), "sff2").chunk(2, dim=-1)
        h_cond = cls * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        sim_h = F.gelu(self._lin_shared(sf, "sim0"))
        res = self._lin(F.gelu(self._lin(torch.cat([h_cond, sim_h], dim=-1), "cond0")), "cond2").squeeze(-1)
        return (v_fast_raw + res).float() * self.inv_tfull

    def forward_val_mode(self, f_all: torch.Tensor, i_all: torch.Tensor, mode: int) -> torch.Tensor:
        """Mode 0 (`v_fast_logit`) or Mode 1 (`v_cond_logit`) -> FP32 `(K, B)`."""
        cls, _, sf, _ = self._encode_state(f_all, i_all, return_cls_only=True)
        v_fast_raw = self._v_fast_raw(cls)
        if mode == MODE_FAST:
            return v_fast_raw.float() * self.inv_tf
        return self._v_cond_logit(cls, sf, v_fast_raw)

    def forward_pqv(
        self,
        f_all: torch.Tensor,
        i_all: torch.Tensor,
        dec_ctx: torch.Tensor,
        act_nums: torch.Tensor,
        act_ints: torch.Tensor,
        legal_mask: torch.Tensor,
        visible_mask: torch.Tensor,
        safe_vis: torch.Tensor,
        has_sim_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mode 2 -> FP32 `(v_fast_z[K,B], v_shop_z[K,B], v_cond_eff_z[K,B], policy_logits[K,B,48], q_logits[K,B,48])`."""
        K, B, D, nh, hd, A = self.K, f_all.shape[0], self.d_model, self.n_heads, self.head_dim, A_MAX_V4
        cls, h_raw, sf, m32 = self._encode_state(f_all, i_all, return_cls_only=False)
        assert h_raw is not None

        v_fast_raw = self._v_fast_raw(cls)
        v_fast_z = v_fast_raw.float() * self.inv_tf
        v_cond_raw_z = self._v_cond_logit(cls, sf, v_fast_raw)
        v_cond_z = torch.where(has_sim_mask.unsqueeze(0), v_cond_raw_z, v_fast_z)

        ctx_tok = (F.layer_norm(self._lin_shared(dec_ctx, "ctx"), (D,)) * self.ctx_lnw + self.ctx_lnb).unsqueeze(2)
        mem = torch.cat([cls.unsqueeze(2), ctx_tok, h_raw[:, :, 1:, :]], dim=2)  # (K, B, 31, D)
        M = mem.shape[2]  # 31

        # Stride-32 aligned cross-attention mask (2 unmasked [cls, ctx] + 29 state tokens + 1 pad = 32)
        z2 = torch.zeros((B, 2), dtype=self.dtype, device=f_all.device)
        z1 = torch.zeros((B, 1), dtype=self.dtype, device=f_all.device)
        c_mask = (
            torch.cat([z2, m32[:, 1:NUM_V4_STATE_TOKENS], z1], dim=1)
            .unsqueeze(0)
            .expand(K, B, _MASK_PAD)
            .reshape(K * B, 1, 1, _MASK_PAD)[..., :M]
        )
        # A_MAX_V4 = 48 is natively a multiple of 8 (16B/32B aligned for CUTLASS FMHA)
        s_mask = ((~safe_vis).to(self.dtype) * _MASK_NEG).unsqueeze(0).expand(K, B, A).reshape(K * B, 1, 1, A)

        jid = act_ints[..., 1].clamp(0, JOKER_VOCAB_SIZE - 1)
        flags = act_ints[..., 15]
        flag_bits = torch.stack(
            [(flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0, (flags & 8) != 0],
            dim=-1,
        ).to(self.dtype)

        act_in = torch.cat(
            [
                self._ek(act_ints[..., 0].clamp(0, N_ACT_TYPES - 1), self.at_w, 24),
                self._ek(jid, self.jid_w, 32),
                F.embedding(jid, self.jsem_tbl).unsqueeze(0).expand(K, -1, -1, -1),
                self._ek(act_ints[..., 2].clamp(0, N_EDITIONS - 1), self.jed_w, 16),
                self._ek(act_ints[..., 3].clamp(0, N_RARITIES - 1), self.jrar_w, 16),
                self._ek(act_ints[..., 4].clamp(0, N_STICKERS - 1), self.jstk_w, 16),
                self._ek(act_ints[..., 5].clamp(0, CONS_VOCAB_SIZE - 1), self.cid_w, 32),
                self._ek(act_ints[..., 6].clamp(0, N_VOUCHERS - 1), self.av_w, 24),
                self._ek(act_ints[..., 7].clamp(0, N_BOOSTER_KINDS - 1), self.ab_w, 16),
                self._ek(act_ints[..., 8].clamp(0, N_TAGS - 1), self.tag_w, 24),
                self._ek(act_ints[..., 9].clamp(0, N_ENH - 1), self.aenh_w, 8),
                self._ek(act_ints[..., 10].clamp(0, N_SEALS - 1), self.aseal_w, 8),
                self._ek(act_ints[..., 11].clamp(0, N_SUITS - 1), self.asuit_w, 8),
                act_nums.unsqueeze(0).expand(K, -1, -1, -1),
                flag_bits.unsqueeze(0).expand(K, -1, -1, -1),
            ],
            dim=-1,
        ).reshape(K, B * A, self.act_in_dim)
        a_base = F.layer_norm(self._lin(act_in, "act").view(K, B, A, D), (D,)) * self.act_lnw + self.act_lnb

        j_clean = (
            h_raw[:, :, _JOKER_OFF : _JOKER_OFF + MAX_JOKERS, :]
            * (m32[:, _JOKER_OFF : _JOKER_OFF + MAX_JOKERS] > -1.0).to(self.dtype).view(1, B, MAX_JOKERS, 1)
        )
        c_clean = (
            h_raw[:, :, _CONS_OFF : _CONS_OFF + MAX_CONSUMABLES, :]
            * (m32[:, _CONS_OFF : _CONS_OFF + MAX_CONSUMABLES] > -1.0).to(self.dtype).view(1, B, MAX_CONSUMABLES, 1)
        )
        v_h = self._gather_with_zero_k(j_clean, act_ints[..., 12]).reshape(K, B * A, D)
        c_h = self._gather_with_zero_k(c_clean, act_ints[..., 13]).reshape(K, B * A, D)
        h_h = self._gather_with_zero_k(h_raw[:, :, _HAND_OFF : _HAND_OFF + NUM_HANDS, :], act_ints[..., 14]).reshape(
            K, B * A, D
        )

        vis_f = visible_mask.to(self.dtype).view(1, B, A, 1)
        a = (
            F.layer_norm(
                a_base
                + ctx_tok
                + (self._lin_nb(v_h, "wvic") + self._lin_nb(c_h, "whc") + self._lin_nb(h_h, "whd")).view(K, B, A, D),
                (D,),
            )
            * self.act_in_nw
            + self.act_in_nb
        ) * vis_f

        nm = F.layer_norm(mem, (D,)).reshape(K, B * M, D)
        for pi in range(self.n_action_layers):
            q = self._lin(F.layer_norm(a, (D,)).reshape(K, B * A, D), f"p{pi}_cq").view(K * B, A, nh, hd).transpose(1, 2)
            kv = self._lin(nm, f"p{pi}_ckv").view(K * B, M, 2, nh, hd).transpose(1, 3)
            co = F.scaled_dot_product_attention(q, kv[:, :, 0], kv[:, :, 1], attn_mask=c_mask).transpose(1, 2).reshape(K, B * A, D)
            a = a + self._lin(co, f"p{pi}_co").view(K, B, A, D)

            sqkv = self._lin(F.layer_norm(a, (D,)).reshape(K, B * A, D), f"p{pi}_sqkv").view(K * B, A, 3, nh, hd).transpose(1, 3)
            so = F.scaled_dot_product_attention(sqkv[:, :, 0], sqkv[:, :, 1], sqkv[:, :, 2], attn_mask=s_mask).transpose(1, 2).reshape(K, B * A, D)
            a = a + self._lin(so, f"p{pi}_so").view(K, B, A, D)

            fh = self._ff_act(self._lin(F.layer_norm(a, (D,)).reshape(K, B * A, D), f"p{pi}_ff1"))
            a = (a + self._lin(fh, f"p{pi}_ff2").view(K, B, A, D)) * vis_f

        act_h = (F.layer_norm(a, (D,)) * self.act_out_nw + self.act_out_nb) * vis_f
        act_flat = act_h.reshape(K, B * A, D)

        # Attention-pooled v_shop_logit residual on v_fast_logit
        pool_scores = self._lin(act_flat, "vspool").view(K, B, A)
        pool_scores = torch.where(safe_vis.unsqueeze(0), pool_scores, torch.full_like(pool_scores, _MASK_NEG))
        pool_w = torch.softmax(pool_scores.float(), dim=-1).to(self.dtype) * visible_mask.to(self.dtype).unsqueeze(0)
        a_pool = torch.matmul(pool_w.unsqueeze(2), act_h).squeeze(2)  # (K, B, D)

        v_shop_res = self._lin(F.gelu(self._lin(torch.cat([cls, a_pool], dim=-1), "vs0")), "vs2").squeeze(-1).float()
        v_shop_raw = v_fast_raw.float() + v_shop_res
        v_shop_z = v_shop_raw * self.inv_tshop

        # Dueling Counterfactual Q logits (exact Bellman legal-max centering: max_legal q_z == v_shop_z)
        adv_f32 = self._lin(F.gelu(self._lin(act_flat, "adv0")), "adv2").view(K, B, A).float()
        has_leg = legal_mask.any(dim=-1, keepdim=True)  # (B, 1)
        safe_leg = torch.cat([legal_mask[:, :1] | (~has_leg), legal_mask[:, 1:]], dim=1)  # (B, A)
        adv_max = torch.where(safe_leg.unsqueeze(0), adv_f32, torch.full_like(adv_f32, -1e9)).amax(dim=-1)  # (K, B)
        adv_base = torch.where(has_leg.squeeze(-1).unsqueeze(0), adv_max, torch.zeros_like(adv_max))
        adv_centered = (adv_f32 - adv_base.unsqueeze(-1)) * visible_mask.float().unsqueeze(0)
        q_z = (v_shop_raw.unsqueeze(-1) + adv_centered) * self.inv_tshop.unsqueeze(-1)

        # Policy logits (temperature-scaled, strictly _MASK_NEG on illegal slots)
        raw_pol = self._lin(F.gelu(self._lin(act_flat, "pol0")), "pol2").view(K, B, A).float()
        policy_logits = torch.where(
            legal_mask.unsqueeze(0),
            raw_pol * self.inv_tpol,
            torch.full_like(raw_pol, _MASK_NEG),
        )
        return v_fast_z, v_shop_z, v_cond_z, policy_logits, q_z


class _MultiArchV4Runner(nn.Module):
    """Groups 1+ homogeneous `BalatroV4Net` presets into one CUDA-Graphable heterogeneous runner."""

    def __init__(self, models_list: Sequence[BalatroV4Net], dev: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.K = len(models_list)
        self.dtype = dtype

        by_sig: Dict[Tuple[Any, ...], List[Tuple[int, BalatroV4Net]]] = {}
        for idx, m in enumerate(models_list):
            sig = (
                int(m.d_model),
                int(m.n_heads),
                int(m.dim_ff),
                int(m.n_state_layers),
                int(m.n_action_layers),
                str(m.arch_kind),
                int(m.fast_win_head[0].out_features),
            )
            by_sig.setdefault(sig, []).append((idx, m))

        self.groups = nn.ModuleList()
        order: List[int] = []
        for items in by_sig.values():
            self.groups.append(_FusedHomogeneousV4Ensemble([m for _, m in items], dev, dtype))
            order.extend(i for i, _ in items)

        self._identity_order = order == list(range(self.K))
        if not self._identity_order:
            inv = [0] * self.K
            for pos, orig_idx in enumerate(order):
                inv[orig_idx] = pos
            self.register_buffer("_inv_perm", torch.tensor(inv, dtype=torch.long, device=dev))

        self._dev = dev
        self._group_streams: List[torch.cuda.Stream] = (
            [torch.cuda.Stream(device=dev) for _ in range(len(self.groups) - 1)]
            if dev.type == "cuda" and len(self.groups) > 1
            else []
        )
        self._ev_start: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if self._group_streams else None
        )
        self._ev_done: List[torch.cuda.Event] = [torch.cuda.Event() for _ in self._group_streams]

    def _reorder(self, t: torch.Tensor) -> torch.Tensor:
        return t if self._identity_order else t.index_select(0, self._inv_perm)

    def _run_groups(self, fn: Any, shared_inputs: Sequence[torch.Tensor]) -> List[Any]:
        """Run heterogeneous architecture groups concurrently via CUDA stream fork-join (CUDA-Graph safe)."""
        if not self._group_streams:
            return [fn(g) for g in self.groups]
        s_main = torch.cuda.current_stream(self._dev)
        assert self._ev_start is not None
        self._ev_start.record(s_main)
        outs: List[Any] = [None] * len(self.groups)
        for gi, s_g in enumerate(self._group_streams, start=1):
            for inp in shared_inputs:
                inp.record_stream(s_g)
            s_g.wait_event(self._ev_start)
            with torch.cuda.stream(s_g):
                res = fn(self.groups[gi])
            if isinstance(res, tuple):
                for t in res:
                    t.record_stream(s_main)
            else:
                res.record_stream(s_main)
            outs[gi] = res
            self._ev_done[gi - 1].record(s_g)
        outs[0] = fn(self.groups[0])
        for ev in self._ev_done:
            s_main.wait_event(ev)
        return outs

    def forward_val_packed(self, u8_rows: torch.Tensor, mode: int) -> torch.Tensor:
        """Mode 0/1: unpack `(B, 2688)` -> temperature-scaled FP32 logits `(K, B)`."""
        f_all = u8_rows.view(torch.float32)[:, :_N_FLOATS].to(self.dtype)
        i_all = u8_rows.view(torch.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS]
        if len(self.groups) == 1:
            return self.groups[0].forward_val_mode(f_all, i_all, mode)
        outs = self._run_groups(lambda g: g.forward_val_mode(f_all, i_all, mode), (f_all, i_all))
        return self._reorder(torch.cat(outs, dim=0))

    def forward_pqv_packed(self, u8_rows: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Mode 2: unpack `(B, 14080)` -> FP32 `(v_fast_z, v_shop_z, v_cond_z, pl, q_z, legal_mask)`."""
        B = u8_rows.shape[0]
        f32_rows = u8_rows.view(torch.float32)
        i32_rows = u8_rows.view(torch.int32)

        f_all = f32_rows[:, :_N_FLOATS].to(self.dtype)
        i_all = i32_rows[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS]
        dec_ctx = f32_rows[:, _PQV_F32_DEC_CTX : _PQV_F32_DEC_CTX + DEC_CTX_V4].to(self.dtype)
        act_nums = (
            f32_rows[:, _PQV_F32_ACT_NUMS : _PQV_F32_ACT_NUMS + A_MAX_V4 * ACT_NUMS_V4]
            .to(self.dtype)
            .view(B, A_MAX_V4, ACT_NUMS_V4)
        )
        act_ints = i32_rows[:, _PQV_I32_ACT_INTS : _PQV_I32_ACT_INTS + A_MAX_V4 * ACT_INTS_V4].reshape(
            B, A_MAX_V4, ACT_INTS_V4
        )
        has_sim_mask = i32_rows[:, _PQV_I32_HAS_SIM] != 0

        flags = act_ints[..., 15]
        legal_mask = (flags & 1) != 0
        visible_mask = (flags & 3) != 0
        safe_vis = torch.cat([visible_mask[:, :1] | (~visible_mask.any(dim=1, keepdim=True)), visible_mask[:, 1:]], dim=1)

        if len(self.groups) == 1:
            return (
                *self.groups[0].forward_pqv(
                    f_all, i_all, dec_ctx, act_nums, act_ints, legal_mask, visible_mask, safe_vis, has_sim_mask
                ),
                legal_mask,
            )
        shared = (f_all, i_all, dec_ctx, act_nums, act_ints, legal_mask, visible_mask, safe_vis, has_sim_mask)
        outs = self._run_groups(
            lambda g: g.forward_pqv(
                f_all, i_all, dec_ctx, act_nums, act_ints, legal_mask, visible_mask, safe_vis, has_sim_mask
            ),
            shared,
        )
        return (*(self._reorder(torch.cat([o[j] for o in outs], dim=0)) for j in range(5)), legal_mask)


# ---------------------------------------------------------------------------
# Zero-CUDA Worker Proxy (Duck-Types BalatroV4Net Inference API 100%)
# ---------------------------------------------------------------------------


class GPUWorkerProxyV4Model:
    """Drop-in V4 model proxy inside a CPU worker process (0 MB CUDA VRAM in worker!)."""

    def __init__(
        self,
        shm_name: str,
        conn: Connection,
        max_batch: int = 512,
        max_pqv_batch: int = 128,
        model_idx: int = -1,
        ucb_beta: float = 0.0,
        lcb_mode: str = "prob",
    ) -> None:
        self._shm: Optional[SharedMemory] = SharedMemory(name=shm_name)
        self._conn = conn
        self._max_batch = int(max_batch)
        self._max_pqv_batch = int(max_pqv_batch)
        self._views: Optional[Dict[str, np.ndarray]] = _bind_worker_views(
            self._shm.buf, self._max_batch, self._max_pqv_batch
        )
        self.model_idx = int(model_idx)
        self.ucb_beta = float(ucb_beta)
        self.lcb_mode = "logit" if parse_lcb_mode(lcb_mode) == _LCB_LOGIT else "prob"

    def __enter__(self) -> "GPUWorkerProxyV4Model":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Explicitly release ALL numpy SharedMemory views before closing SHM (zero BufferError!)."""
        if self._views is not None:
            self._views.clear()
            self._views = None
        if self._shm is not None:
            shm, self._shm = self._shm, None
            shm.close()

    def _call_val_batch(self, batch: Dict[str, Any], mode: int) -> np.ndarray:
        if self._views is None:
            raise RuntimeError("GPUWorkerProxyV4Model is closed")
        n = int(batch["global_feats"].shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        lcb_i = parse_lcb_mode(self.lcb_mode)
        f32_v, i32_v, out_v = self._views["val_f32"], self._views["val_i32"], self._views["val_out"]
        if n <= self._max_batch:
            _pack_v4_state_slice(batch, 0, n, f32_v, i32_v)
            self._conn.send_bytes(_REQ_STRUCT.pack(mode, n, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            return out_v[:n].copy()
        out = np.empty((n,), dtype=np.float32)
        for s in range(0, n, self._max_batch):
            e = min(n, s + self._max_batch)
            _pack_v4_state_slice(batch, s, e, f32_v, i32_v)
            self._conn.send_bytes(_REQ_STRUCT.pack(mode, e - s, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            out[s:e] = out_v[: e - s]
        return out

    def score_fast_batch(self, batch: Dict[str, Any]) -> np.ndarray:
        """Score a pre-collated V4 batch with `v_fast` and return float32 `(B,)`."""
        return self._call_val_batch(batch, MODE_FAST)

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        """Encode `states` and return calibrated `[0, 1]` unconditional `v_fast (B,)`."""
        if not states:
            return np.zeros((0,), dtype=np.float32)
        return self._call_val_batch(encode_v4_states_batch(states), MODE_FAST)

    def score_full(self, states_and_combats: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        """Encode `(state, combat)` pairs and return calibrated `[0, 1]` combat-conditional `v_cond (B,)`."""
        if not states_and_combats:
            return np.zeros((0,), dtype=np.float32)
        batch = encode_v4_states_batch([s for s, _ in states_and_combats], [c for _, c in states_and_combats])
        return self._call_val_batch(batch, MODE_FULL)

    def score_policy_q_value(
        self,
        states: Sequence[GameState],
        dec_ctxs: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_ints: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_nums: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        combats: Optional[Sequence[Optional[CombatStats]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(policy_logits[B,48], q_probs[B,48], v_fast[B], v_shop[B], v_cond[B])` as float32 arrays."""
        if self._views is None:
            raise RuntimeError("GPUWorkerProxyV4Model is closed")
        n = len(states)
        if n == 0:
            ea = np.zeros((0, A_MAX_V4), dtype=np.float32)
            ev = np.zeros((0,), dtype=np.float32)
            return ea, ea.copy(), ev, ev.copy(), ev.copy()

        dc_np = _to_np(dec_ctxs, np.float32)
        ai_np = _to_np(act_ints, np.int32)
        an_np = _to_np(act_nums, np.float32)
        if dc_np.shape != (n, DEC_CTX_V4) or ai_np.shape != (n, A_MAX_V4, ACT_INTS_V4) or an_np.shape != (n, A_MAX_V4, ACT_NUMS_V4):
            raise ValueError(f"Bad V4 action shapes: dc={dc_np.shape}, ai={ai_np.shape}, an={an_np.shape} for B={n}")

        if combats is None:
            has_sim = np.zeros((n,), dtype=np.int32)
        else:
            if len(combats) != n:
                raise ValueError(f"combats length {len(combats)} != states length {n}")
            has_sim = np.fromiter((1 if c is not None else 0 for c in combats), dtype=np.int32, count=n)

        batch = encode_v4_states_batch(states, combats=combats)
        lcb_i = parse_lcb_mode(self.lcb_mode)
        out_v = self._views["pqv_out"]

        if n <= self._max_pqv_batch:
            _pack_v4_pqv_slice(batch, dc_np, ai_np, an_np, has_sim, 0, n, self._views)
            self._conn.send_bytes(_REQ_STRUCT.pack(MODE_PQV, n, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            raw = out_v[:n].copy()
        else:
            raw = np.empty((n, _PQV_OUT_FLOATS), dtype=np.float32)
            for s in range(0, n, self._max_pqv_batch):
                e = min(n, s + self._max_pqv_batch)
                _pack_v4_pqv_slice(batch, dc_np, ai_np, an_np, has_sim, s, e, self._views)
                self._conn.send_bytes(_REQ_STRUCT.pack(MODE_PQV, e - s, self.model_idx, lcb_i, self.ucb_beta))
                self._conn.recv_bytes()
                raw[s:e] = out_v[: e - s]

        return (
            np.ascontiguousarray(raw[:, _PQV_OUT_PL_OFF:_PQV_OUT_QP_OFF], dtype=np.float32),
            np.ascontiguousarray(raw[:, _PQV_OUT_QP_OFF:_PQV_OUT_FLOATS], dtype=np.float32),
            np.ascontiguousarray(raw[:, 0], dtype=np.float32),
            np.ascontiguousarray(raw[:, 1], dtype=np.float32),
            np.ascontiguousarray(raw[:, 2], dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# RTX 4090 Batched 3-Mode CUDA-Graph V4 Server
# ---------------------------------------------------------------------------


class RTX4090V4Server:
    """CUDA-Graph + Fused Multi-Arch K-Model + 1-DMA Pinned SharedMemory V4 Server."""

    def __init__(
        self,
        ckpt_paths: Optional[Sequence[Any]] = None,
        n_workers: int = 1,
        max_batch: int = 512,
        max_pqv_batch: int = 128,
        microbatch_ms: float = 0.35,
        use_bf16: Optional[bool] = None,
        device: str = "cuda:0",
        dtype: str = "fp16",
        use_cuda_graphs: bool = True,
        *,
        model_paths: Optional[Sequence[Any]] = None,
    ) -> None:
        if ckpt_paths is not None and model_paths is not None:
            raise ValueError("Pass only one of ckpt_paths or model_paths")
        raw_paths = ckpt_paths if ckpt_paths is not None else model_paths
        if isinstance(raw_paths, (str, Path)):
            paths: List[Any] = [raw_paths]
        else:
            paths = list(raw_paths) if raw_paths is not None else []
        if not paths:
            raise ValueError("RTX4090V4Server requires at least 1 checkpoint path")
        if int(n_workers) <= 0:
            raise ValueError(f"n_workers must be >= 1, got {n_workers}")
        if int(max_batch) <= 0 or int(max_pqv_batch) <= 0:
            raise ValueError(f"max_batch={max_batch} and max_pqv_batch={max_pqv_batch} must be >= 1")

        dtype_name, torch_dtype = _resolve_server_dtype(dtype, use_bf16)
        assert torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA required for RTX4090V4Server!"
        use_tf32 = torch_dtype != torch.float32
        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        torch.backends.cudnn.allow_tf32 = use_tf32
        self.dev = torch.device(device)

        raw_models = [load_v4_model(str(p), device=device)[0].eval() for p in paths]
        self.n_models = len(raw_models)
        self.dtype = dtype_name
        self._dtype = torch_dtype
        self._runner = _MultiArchV4Runner(raw_models, self.dev, self._dtype).to(self.dev).eval()
        del raw_models

        self.n_workers = int(n_workers)
        self.max_batch = int(max_batch)
        self.max_pqv_batch = int(max_pqv_batch)
        self.microbatch_s = min(float(microbatch_ms) * 1e-3, 0.00045) if microbatch_ms > 0.0 else 0.0
        self.use_cuda_graphs = bool(use_cuda_graphs)

        total_bytes, _, _, _ = _v4_shm_layout(self.max_batch, self.max_pqv_batch)
        self._shms: List[SharedMemory] = []
        self._val_u8_views: List[np.ndarray] = []
        self._val_out_views: List[np.ndarray] = []
        self._pqv_u8_views: List[np.ndarray] = []
        self._pqv_out_views: List[np.ndarray] = []
        self._srv_conns: List[Connection] = []
        self.worker_endpoints: List[Tuple[str, Connection]] = []

        views: Any = None
        try:
            for _ in range(self.n_workers):
                shm = SharedMemory(create=True, size=total_bytes)
                self._shms.append(shm)
                views = _bind_server_views(shm.buf, self.max_batch, self.max_pqv_batch)
                self._val_u8_views.append(views[0])
                self._val_out_views.append(views[1])
                self._pqv_u8_views.append(views[2])
                self._pqv_out_views.append(views[3])
                views = None
                c_srv, c_wrk = Pipe(duplex=True)
                self._srv_conns.append(c_srv)
                self.worker_endpoints.append((shm.name, c_wrk))
        except BaseException:
            views = None
            self._cleanup_ipc()
            raise

        self._stop_ev = threading.Event()
        self._ready_ev = threading.Event()
        self._init_err: Optional[BaseException] = None
        self._runtime_err: Optional[BaseException] = None
        self.stats: Dict[str, Any] = {
            "batches": 0,
            "states": 0,
            "gpu_s": 0.0,
            "pqv_batches": 0,
            "pqv_states": 0,
            "pqv_gpu_s": 0.0,
        }
        self._thread = threading.Thread(target=self._serve_loop, name="rtx4090-v4-srv", daemon=True)

    def __enter__(self) -> "RTX4090V4Server":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _cleanup_ipc(self) -> None:
        """Release ALL server numpy views before closing & unlinking SharedMemory (zero BufferError!)."""
        self._val_u8_views.clear()
        self._val_out_views.clear()
        self._pqv_u8_views.clear()
        self._pqv_out_views.clear()
        for _, c_wrk in self.worker_endpoints:
            try:
                c_wrk.close()
            except Exception:
                pass
        self.worker_endpoints.clear()
        for c_srv in self._srv_conns:
            try:
                c_srv.close()
            except Exception:
                pass
        self._srv_conns.clear()
        for shm in self._shms:
            shm.close()
            try:
                shm.unlink()
            except (FileNotFoundError, OSError):
                pass
        self._shms.clear()

    def start(self) -> None:
        self._thread.start()
        self._ready_ev.wait()
        if self._init_err is not None:
            self._cleanup_ipc()
            raise self._init_err

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=5.0)
        self._cleanup_ipc()

    def _capture_graphs(self) -> Dict[str, Any]:
        torch.cuda.set_device(self.dev)
        val_cap = max(_VAL_MAX_BUCKET, self.max_batch)
        pqv_cap = max(_PQV_MAX_BUCKET, self.max_pqv_batch)

        val_u_pin = torch.zeros((val_cap, _ROW_BYTES), dtype=torch.uint8, pin_memory=True)
        val_u_gpu = torch.zeros((val_cap, _ROW_BYTES), dtype=torch.uint8, device=self.dev)
        val_out_gpu = torch.empty((val_cap,), dtype=torch.float32, device=self.dev)
        val_out_pin = torch.empty((val_cap,), dtype=torch.float32, pin_memory=True)

        pqv_u_pin = torch.zeros((pqv_cap, _PQV_ROW_BYTES), dtype=torch.uint8, pin_memory=True)
        pqv_u_gpu = torch.zeros((pqv_cap, _PQV_ROW_BYTES), dtype=torch.uint8, device=self.dev)
        # Seed slot 0 as a valid legal+visible exit action + has_sim=1 for finite graph capture
        pqv_i32_gpu = pqv_u_gpu.view(torch.int32)
        pqv_i32_gpu[:, _PQV_I32_ACT_INTS] = ACT_NEXT_ROUND
        pqv_i32_gpu[:, _PQV_I32_ACT_INTS + 15] = 3
        pqv_i32_gpu[:, _PQV_I32_HAS_SIM] = 1
        pqv_out_gpu = torch.empty((pqv_cap, _PQV_OUT_FLOATS), dtype=torch.float32, device=self.dev)
        pqv_out_pin = torch.empty((pqv_cap, _PQV_OUT_FLOATS), dtype=torch.float32, pin_memory=True)

        val_graphs: Dict[Tuple[int, int], Tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        pqv_graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, Tuple[torch.Tensor, ...]]] = {}

        if self.use_cuda_graphs:
            pool = torch.cuda.graph_pool_handle()
            s_cap = torch.cuda.Stream(device=self.dev)
            s_cap.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s_cap), torch.inference_mode():
                for bcap in _VAL_BUCKETS:
                    for mode in (MODE_FAST, MODE_FULL):
                        for _ in range(2):
                            _ = self._runner.forward_val_packed(val_u_gpu[:bcap], mode)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool):
                            res = self._runner.forward_val_packed(val_u_gpu[:bcap], mode)
                        val_graphs[(mode, bcap)] = (g, res)
                for bcap in _PQV_BUCKETS:
                    for _ in range(2):
                        _ = self._runner.forward_pqv_packed(pqv_u_gpu[:bcap])
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        res_pqv = self._runner.forward_pqv_packed(pqv_u_gpu[:bcap])
                    pqv_graphs[bcap] = (g, res_pqv)
            torch.cuda.current_stream(self.dev).wait_stream(s_cap)
            torch.cuda.synchronize(self.dev)
        else:
            with torch.inference_mode():
                _ = self._runner.forward_val_packed(val_u_gpu[:4], MODE_FAST)
                _ = self._runner.forward_val_packed(val_u_gpu[:4], MODE_FULL)
                _ = self._runner.forward_pqv_packed(pqv_u_gpu[:4])
            torch.cuda.synchronize(self.dev)

        return {
            "val_u_pin": val_u_pin,
            "val_u_np": val_u_pin.numpy(),
            "val_u_gpu": val_u_gpu,
            "val_out_gpu": val_out_gpu,
            "val_out_pin": val_out_pin,
            "val_out_np": val_out_pin.numpy(),
            "pqv_u_pin": pqv_u_pin,
            "pqv_u_np": pqv_u_pin.numpy(),
            "pqv_u_gpu": pqv_u_gpu,
            "pqv_out_gpu": pqv_out_gpu,
            "pqv_out_pin": pqv_out_pin,
            "pqv_out_np": pqv_out_pin.numpy(),
            "val_graphs": val_graphs,
            "pqv_graphs": pqv_graphs,
        }

    def _run_val_chunk(
        self,
        chunk_reqs: List[Tuple[int, int, int, int, int, float, int]],
        mode: int,
        bufs: Dict[str, Any],
    ) -> None:
        t0, off = time.perf_counter(), 0
        val_u_np, val_u_gpu = bufs["val_u_np"], bufs["val_u_gpu"]
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            val_u_np[off : off + n] = self._val_u8_views[wid][src_off : src_off + n]
            off += n
        total_n = off

        val_u_gpu[:total_n].copy_(bufs["val_u_pin"][:total_n], non_blocking=True)
        with torch.inference_mode():
            val_graphs = bufs["val_graphs"]
            if val_graphs and total_n <= _VAL_MAX_BUCKET:
                bcap = _VAL_BUCKETS[bisect.bisect_left(_VAL_BUCKETS, total_n)]
                if total_n < bcap:
                    val_u_gpu[total_n:bcap].copy_(val_u_gpu[0:1].expand(bcap - total_n, -1))
                g, res = val_graphs[(mode, bcap)]
                g.replay()
                logits_kb = res[:, :total_n]
            else:
                logits_kb = self._runner.forward_val_packed(val_u_gpu[:total_n], mode)
            reduced = _reduce_logits_chunk(logits_kb, chunk_reqs, bufs["val_out_gpu"])
            bufs["val_out_pin"][:total_n].copy_(reduced, non_blocking=False)

        off, val_out_np = 0, bufs["val_out_np"]
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            self._val_out_views[wid][src_off : src_off + n] = val_out_np[off : off + n]
            off += n
        self.stats["batches"] += 1
        self.stats["states"] += total_n
        self.stats["gpu_s"] += time.perf_counter() - t0

    def _run_pqv_chunk(
        self,
        chunk_reqs: List[Tuple[int, int, int, int, int, float, int]],
        bufs: Dict[str, Any],
    ) -> None:
        t0, off = time.perf_counter(), 0
        pqv_u_np, pqv_u_gpu = bufs["pqv_u_np"], bufs["pqv_u_gpu"]
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            pqv_u_np[off : off + n] = self._pqv_u8_views[wid][src_off : src_off + n]
            off += n
        total_n = off

        pqv_u_gpu[:total_n].copy_(bufs["pqv_u_pin"][:total_n], non_blocking=True)
        with torch.inference_mode():
            pqv_graphs = bufs["pqv_graphs"]
            if pqv_graphs and total_n <= _PQV_MAX_BUCKET:
                bcap = _PQV_BUCKETS[bisect.bisect_left(_PQV_BUCKETS, total_n)]
                if total_n < bcap:
                    # Replicate valid row 0 into unused graph slots -> 100% finite inputs, zero FP16 NaN!
                    pqv_u_gpu[total_n:bcap].copy_(pqv_u_gpu[0:1].expand(bcap - total_n, -1))
                g, res = pqv_graphs[bcap]
                g.replay()
                vf_z, vs_z, vc_z, pl, q_z, leg = (
                    res[0][:, :total_n],
                    res[1][:, :total_n],
                    res[2][:, :total_n],
                    res[3][:, :total_n],
                    res[4][:, :total_n],
                    res[5][:total_n],
                )
            else:
                vf_z, vs_z, vc_z, pl, q_z, leg = self._runner.forward_pqv_packed(pqv_u_gpu[:total_n])
            packed = _reduce_pqv_chunk_gpu(
                vf_z, vs_z, vc_z, pl, q_z, leg, chunk_reqs, bufs["pqv_out_gpu"], bufs["val_out_gpu"]
            )
            bufs["pqv_out_pin"][:total_n].copy_(packed, non_blocking=False)

        off, pqv_out_np = 0, bufs["pqv_out_np"]
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            self._pqv_out_views[wid][src_off : src_off + n] = pqv_out_np[off : off + n]
            off += n
        dt = time.perf_counter() - t0
        self.stats["batches"] += 1
        self.stats["states"] += total_n
        self.stats["gpu_s"] += dt
        self.stats["pqv_batches"] += 1
        self.stats["pqv_states"] += total_n
        self.stats["pqv_gpu_s"] += dt

    def _dispatch_mode_group(
        self,
        mode: int,
        grp: List[Tuple[int, int, int, int, int, float]],
        bufs: Dict[str, Any],
        active: List[Connection],
    ) -> None:
        max_b = _PQV_MAX_BUCKET if mode == MODE_PQV else _VAL_MAX_BUCKET
        cur: List[Tuple[int, int, int, int, int, float, int]] = []
        cur_n = 0
        for wid, md, n, midx, lcb_i, beta in grp:
            rem_n, src_off = n, 0
            while rem_n > 0:
                space = max_b - cur_n
                if space == 0:
                    self._run_pqv_chunk(cur, bufs) if mode == MODE_PQV else self._run_val_chunk(cur, mode, bufs)
                    cur, cur_n, space = [], 0, max_b
                take = rem_n if rem_n <= space else space
                cur.append((wid, md, take, midx, lcb_i, beta, src_off))
                cur_n += take
                src_off += take
                rem_n -= take
        if cur:
            self._run_pqv_chunk(cur, bufs) if mode == MODE_PQV else self._run_val_chunk(cur, mode, bufs)
        for wid, _, _, _, _, _ in grp:
            c = self._srv_conns[wid]
            try:
                c.send_bytes(_ACK_BYTE)
            except (BrokenPipeError, EOFError, OSError):
                if c in active:
                    active.remove(c)

    def _serve_loop(self) -> None:
        _boost_server_thread_priority()
        try:
            bufs = self._capture_graphs()
        except BaseException as exc:
            self._init_err = exc
            self._ready_ev.set()
            return
        self._ready_ev.set()

        conn_to_wid = {c: i for i, c in enumerate(self._srv_conns)}
        active = list(self._srv_conns)
        try:
            while not self._stop_ev.is_set() and active:
                ready = wait(active, timeout=0.02)
                if not ready:
                    continue
                reqs: List[Tuple[int, int, int, int, int, float]] = []
                seen_w: set[int] = set()
                tot_n = 0

                def _drain(conns: Sequence[Any]) -> None:
                    nonlocal tot_n
                    for c in conns:
                        wid = conn_to_wid[c]
                        if wid in seen_w:
                            continue
                        try:
                            mode, n, midx, lcb_i, beta = _REQ_STRUCT.unpack(c.recv_bytes())
                            if n < 0 or (mode == MODE_PQV and n > self.max_pqv_batch) or (mode in (MODE_FAST, MODE_FULL) and n > self.max_batch):
                                raise ValueError(f"Invalid batch size n={n} for mode={mode}")
                            reqs.append((wid, mode, n, midx, lcb_i, beta))
                            seen_w.add(wid)
                            tot_n += n
                        except (EOFError, OSError):
                            if c in active:
                                active.remove(c)

                _drain(ready)
                min_w = min(len(active), max(2, len(active) // 2))
                if len(reqs) < min_w and tot_n < 128 and self.microbatch_s > 0.0:
                    deadline = time.perf_counter() + self.microbatch_s
                    while len(reqs) < min_w and tot_n < 128 and time.perf_counter() < deadline:
                        rem = [c for c in active if conn_to_wid[c] not in seen_w]
                        if not rem:
                            break
                        more = wait(rem, timeout=0.0)
                        if more:
                            _drain(more)

                if not reqs:
                    continue
                by_mode: Dict[int, List[Tuple[int, int, int, int, int, float]]] = {}
                for r in reqs:
                    by_mode.setdefault(r[1], []).append(r)
                for mode, grp in by_mode.items():
                    if mode not in (MODE_FAST, MODE_FULL, MODE_PQV):
                        raise ValueError(f"Unsupported inference mode: {mode!r}")
                    self._dispatch_mode_group(mode, grp, bufs, active)
        except BaseException as exc:
            self._runtime_err = exc
        finally:
            # ALWAYS close every server-side pipe on exit/crash so workers never deadlock on recv_bytes()!
            for c in list(self._srv_conns):
                try:
                    c.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# CPU / Direct-Torch Multi-Model Ensemble (Encodes States ONCE Across K Models!)
# ---------------------------------------------------------------------------


class CPULiveV4Ensemble:
    """CPU/fallback heterogeneous K-model V4 ensemble implementing the exact `BalatroV4Net` inference API."""

    def __init__(
        self,
        models_or_paths: Union[str, Path, Sequence[Union[str, Path, BalatroV4Net]]],
        device: Union[str, torch.device] = "cpu",
        dtype: str = "fp32",
        ucb_beta: float = 0.0,
        lcb_mode: str = "prob",
        model_idx: int = -1,
    ) -> None:
        if isinstance(models_or_paths, str):
            paths, spec_beta, spec_lcb = parse_v4_model_spec(models_or_paths)
            items: List[Union[str, Path, BalatroV4Net]] = list(paths)
            if ucb_beta == 0.0 and lcb_mode == "prob" and ("@" in models_or_paths):
                ucb_beta, lcb_mode = spec_beta, spec_lcb
        elif isinstance(models_or_paths, Path):
            items = [models_or_paths]
        else:
            items = list(models_or_paths)
        if not items:
            raise ValueError("CPULiveV4Ensemble requires at least 1 model or checkpoint path")

        dtype_name, torch_dtype = _resolve_server_dtype(dtype, None)
        self.dev = torch.device(device)
        self.dtype = dtype_name
        self._dtype = torch_dtype

        loaded: List[BalatroV4Net] = []
        for it in items:
            if isinstance(it, BalatroV4Net):
                m = it.to(device=self.dev, dtype=self._dtype).eval()
            else:
                m, _ = load_v4_model(str(it), device=self.dev)
                if self._dtype != torch.float32:
                    m = m.to(dtype=self._dtype)
                m.eval()
            loaded.append(m)

        self.models: List[BalatroV4Net] = loaded
        self.n_models: int = len(loaded)
        self.model_idx: int = int(model_idx)
        self.ucb_beta: float = float(ucb_beta)
        self.lcb_mode: str = "logit" if parse_lcb_mode(lcb_mode) == _LCB_LOGIT else "prob"

    @classmethod
    def from_spec(
        cls,
        spec: str,
        device: Union[str, torch.device] = "cpu",
        dtype: str = "fp32",
        model_idx: int = -1,
    ) -> "CPULiveV4Ensemble":
        """Build a `CPULiveV4Ensemble` directly from `'m0.pt,m1.pt[@[L|P]<beta>]'`."""
        paths, beta, lcb_mode = parse_v4_model_spec(spec)
        return cls(paths, device=device, dtype=dtype, ucb_beta=beta, lcb_mode=lcb_mode, model_idx=model_idx)

    def __enter__(self) -> "CPULiveV4Ensemble":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        return None

    def _to_device_batch(self, raw_batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in raw_batch.items():
            t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
            out[k] = t.to(device=self.dev, dtype=self._dtype) if t.is_floating_point() else t.to(device=self.dev)
        return out

    def score_fast_batch(self, batch: Dict[str, Any]) -> np.ndarray:
        """Score a pre-collated V4 batch once across all K models -> float32 `(B,)`."""
        if int(batch["global_feats"].shape[0]) == 0:
            return np.zeros((0,), dtype=np.float32)
        b_dev = self._to_device_batch(batch)
        with torch.inference_mode():
            logits_kb = torch.stack([m.forward_fast_logits(b_dev).float() for m in self.models], dim=0)
            probs = reduce_logits_gpu(logits_kb, model_idx=self.model_idx, ucb_beta=self.ucb_beta, lcb_mode=self.lcb_mode)
        return probs.detach().float().cpu().numpy().astype(np.float32, copy=False)

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        """Encode `states` ONCE and evaluate `v_fast` across all K models -> float32 `(B,)`."""
        if not states:
            return np.zeros((0,), dtype=np.float32)
        return self.score_fast_batch(encode_v4_states_batch(states))

    def score_full(self, states_and_combats: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        """Encode `(state, combat)` pairs ONCE and evaluate `v_cond` across all K models -> float32 `(B,)`."""
        if not states_and_combats:
            return np.zeros((0,), dtype=np.float32)
        raw_b = encode_v4_states_batch([s for s, _ in states_and_combats], [c for _, c in states_and_combats])
        b_dev = self._to_device_batch(raw_b)
        with torch.inference_mode():
            logits_kb = torch.stack([m.forward_full_logits(b_dev).float() for m in self.models], dim=0)
            probs = reduce_logits_gpu(logits_kb, model_idx=self.model_idx, ucb_beta=self.ucb_beta, lcb_mode=self.lcb_mode)
        return probs.detach().float().cpu().numpy().astype(np.float32, copy=False)

    def score_policy_q_value(
        self,
        states: Sequence[GameState],
        dec_ctxs: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_ints: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_nums: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        combats: Optional[Sequence[Optional[CombatStats]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode `states` ONCE and return `(policy_logits[B,48], q_probs[B,48], v_fast[B], v_shop[B], v_cond[B])`."""
        n = len(states)
        if n == 0:
            ea = np.zeros((0, A_MAX_V4), dtype=np.float32)
            ev = np.zeros((0,), dtype=np.float32)
            return ea, ea.copy(), ev, ev.copy(), ev.copy()

        dc_np = _to_np(dec_ctxs, np.float32)
        ai_np = _to_np(act_ints, np.int64)
        an_np = _to_np(act_nums, np.float32)
        if dc_np.shape != (n, DEC_CTX_V4) or ai_np.shape != (n, A_MAX_V4, ACT_INTS_V4) or an_np.shape != (n, A_MAX_V4, ACT_NUMS_V4):
            raise ValueError(f"Bad V4 action shapes: dc={dc_np.shape}, ai={ai_np.shape}, an={an_np.shape} for B={n}")

        raw_b = encode_v4_states_batch(states, combats=combats)
        b_dev = self._to_device_batch(raw_b)
        dc_t = torch.from_numpy(np.ascontiguousarray(dc_np)).to(device=self.dev, dtype=self._dtype)
        ai_t = torch.from_numpy(np.ascontiguousarray(ai_np)).to(device=self.dev, dtype=torch.long)
        an_t = torch.from_numpy(np.ascontiguousarray(an_np)).to(device=self.dev, dtype=self._dtype)
        if combats is None:
            has_sim = torch.zeros((n,), dtype=torch.bool, device=self.dev)
        else:
            if len(combats) != n:
                raise ValueError(f"combats length {len(combats)} != states length {n}")
            has_sim = torch.tensor([c is not None for c in combats], dtype=torch.bool, device=self.dev)
        legal_ba = (ai_t[..., 15] & 1) != 0

        vf_zs: List[torch.Tensor] = []
        vs_zs: List[torch.Tensor] = []
        vc_zs: List[torch.Tensor] = []
        pls: List[torch.Tensor] = []
        q_zs: List[torch.Tensor] = []

        with torch.inference_mode():
            for m in self.models:
                cls_h, h_raw, safe_pm = m._encode_state_tokens(b_dev, return_cls_only=False)
                assert h_raw is not None
                v_fast_raw, v_fast_logit = m._v_fast_raw_and_logit(cls_h)
                v_cond_raw = m._v_cond_logit(cls_h, b_dev["sim_feats"], v_fast_raw=v_fast_raw)
                pol_l, q_l, v_shop_l = m._decode_action_heads(cls_h, h_raw, safe_pm, v_fast_raw, dc_t, ai_t, an_t)
                vf_f = v_fast_logit.float()
                vc_f = torch.where(has_sim, v_cond_raw.float(), vf_f)
                vf_zs.append(vf_f)
                vs_zs.append(v_shop_l.float())
                vc_zs.append(vc_f)
                pls.append(pol_l.float())
                q_zs.append(q_l.float())

            vf_kb = torch.stack(vf_zs, dim=0)
            vs_kb = torch.stack(vs_zs, dim=0)
            vc_kb = torch.stack(vc_zs, dim=0)
            pl_kba = torch.stack(pls, dim=0)
            q_kba = torch.stack(q_zs, dim=0)

            vf = reduce_logits_gpu(vf_kb, model_idx=self.model_idx, ucb_beta=self.ucb_beta, lcb_mode=self.lcb_mode)
            vs = reduce_logits_gpu(vs_kb, model_idx=self.model_idx, ucb_beta=self.ucb_beta, lcb_mode=self.lcb_mode)
            vc = reduce_logits_gpu(vc_kb, model_idx=self.model_idx, ucb_beta=self.ucb_beta, lcb_mode=self.lcb_mode)
            qp = reduce_logits_gpu(q_kba, model_idx=self.model_idx, ucb_beta=self.ucb_beta, lcb_mode=self.lcb_mode)

            if self.n_models == 1:
                pl = pl_kba[0]
            elif 0 <= self.model_idx < self.n_models:
                pl = pl_kba[self.model_idx]
            else:
                pl = _ensemble_policy_logits(pl_kba, legal_ba)

        def _np(t: torch.Tensor) -> np.ndarray:
            return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)

        return _np(pl), _np(qp), _np(vf), _np(vs), _np(vc)


__all__ = [
    "MODE_FAST",
    "MODE_FULL",
    "MODE_PQV",
    "parse_lcb_mode",
    "parse_v4_model_spec",
    "reduce_logits_gpu",
    "GPUWorkerProxyV4Model",
    "RTX4090V4Server",
    "CPULiveV4Ensemble",
]
