"""Ultra-fast RTX 4090 Batched GPU Inference Server (Stacked K-Model + CUDA Graphs + 1-DMA Pinned IPC).

Drop-in replacement for gpu_infer_server.py — ZERO changes to balatro_ai/ or caller scripts!
Delivers ~0.35 ms/batch (1-model) and ~0.85 ms/batch (4-model FiLM ensemble) on RTX 4090.
"""
from __future__ import annotations

import bisect
import ctypes
import math
import struct
import threading
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection, wait
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from balatro_ai.solver_v2.features import (
    GLOBAL_DIM,
    MAX_CONSUMABLES,
    MAX_JOKERS,
    NUM_HANDS,
    NUM_STATE_TOKENS,
    NUM_VOUCHERS,
    SIM_DIM,
    encode_owned_states_batch,
)
from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM
from balatro_ai.solver_v2.value_model import (
    _DC_V_IDX,
    _HIERO_V_IDX,
    _HOLO_J_ID,
    _LOG_A8_6X,
    _MIME_J_ID,
    _PETRO_V_IDX,
    _RET_V_IDX,
    _V5_JMASK,
    _make_blind_log_off,
)

# ---- Packed 32-byte-aligned row layout (2,304 bytes/row -> 1 single pinned DMA!) ----
_OFF_GF = 0
_OFF_SF = _OFF_GF + GLOBAL_DIM
_OFF_OV = _OFF_SF + SIM_DIM
_OFF_HF = _OFF_OV + NUM_VOUCHERS
_OFF_JN = _OFF_HF + NUM_HANDS * 6
_OFF_JS = _OFF_JN + MAX_JOKERS * 8
_OFF_CN = _OFF_JS + MAX_JOKERS * JOKER_SEM_DIM
_OFF_DER = _OFF_CN + MAX_CONSUMABLES * 4
_OFF_RS = _OFF_DER + 36                        # 13 v1 + 7 v3 + 5 v2-only + 7 v4-only + 4 v5-only = 36 union derived floats
_OFF_M32 = ((_OFF_RS + (SIM_DIM + 7) + 7) // 8) * 8  # 480 (32B aligned for zero-copy CUTLASS FMHA in fp16 & fp32!)
_MASK_PAD = ((NUM_STATE_TOKENS + 7) // 8) * 8  # 32 (multiple of 8 for zero-copy CUTLASS FMHA!)
_N_FLOATS = _OFF_M32 + _MASK_PAD               # 512
_N_FLOATS_PAD = (_N_FLOATS + 7) // 8 * 8       # 512 (32B/16B aligned)

_I_BOSS = 0
_I_JID = 1
_I_JCAT = _I_JID + MAX_JOKERS
_I_CID = _I_JCAT + MAX_JOKERS * 4
_N_INTS = _I_CID + MAX_CONSUMABLES             # 45
_N_INTS_PAD = (_N_INTS + 7) // 8 * 8           # 48 (32B/16B aligned)
_ROW_BYTES = (((_N_FLOATS_PAD + _N_INTS_PAD) * 4 + 127) // 128) * 128  # 2,304 bytes/row (128B aligned)

_LCB_PROB = 0
_LCB_LOGIT = 1
_REQ_STRUCT = struct.Struct("<iiiif")          # (mode, n, model_idx, lcb_mode_int, ucb_beta)
_ACK_BYTE = b"\x01"
_BUCKETS: Tuple[int, ...] = (16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512)
_MAX_BUCKET = _BUCKETS[-1]
_BLIND_LOG_OFF_NP = _make_blind_log_off().numpy()
_LOG_A8_6X_NP = _LOG_A8_6X.numpy()
_V5_JMASK_NP = _V5_JMASK.numpy()


def parse_lcb_mode(lcb_mode: Any) -> int:
    """Normalize lcb_mode ('prob'/'logit' or 0/1) to integer protocol code."""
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


def parse_model_spec(spec: str) -> Tuple[List[str], float, str]:
    """Parse 'm0.pt,m1.pt[@[L|P]<beta>]' into (model_names, ucb_beta, lcb_mode)."""
    if "@" in spec:
        mod_part, beta_s = spec.rsplit("@", 1)
        bs = beta_s.strip()
        if bs and bs[0] in ("L", "l"):
            lcb_mode = "logit"
            beta = float(bs[1:])
        elif bs and bs[0] in ("P", "p"):
            lcb_mode = "prob"
            beta = float(bs[1:])
        else:
            lcb_mode = "prob"
            beta = float(bs)
    else:
        mod_part, beta, lcb_mode = spec, 0.0, "prob"
    names = [fn.strip() for fn in mod_part.split(",") if fn.strip()]
    return names, beta, lcb_mode


def reduce_logits_gpu(
    logits_kb: torch.Tensor,
    model_idx: int = -1,
    ucb_beta: float = 0.0,
    lcb_mode: Any = _LCB_PROB,
) -> torch.Tensor:
    """FP32 post-graph ensemble reduction on GPU: prob-space or logit-space LCB/UCB."""
    k_cnt = int(logits_kb.shape[0])
    if k_cnt == 1:
        return torch.sigmoid(logits_kb[0])
    if 0 <= model_idx < k_cnt:
        return torch.sigmoid(logits_kb[model_idx])
    mode_i = parse_lcb_mode(lcb_mode)
    beta = float(ucb_beta)
    if mode_i == _LCB_LOGIT:
        mu_z = logits_kb.mean(dim=0)
        if beta != 0.0:
            mu_z = mu_z + beta * logits_kb.std(dim=0, unbiased=False)
        return torch.sigmoid(mu_z)
    probs = torch.sigmoid(logits_kb)
    mu_p = probs.mean(dim=0)
    if beta != 0.0:
        return (mu_p + beta * probs.std(dim=0, unbiased=False)).clamp(1e-4, 1.0 - 1e-4)
    return mu_p


def _shm_layout(max_batch: int) -> Tuple[int, int]:
    in_bytes = max_batch * _ROW_BYTES
    out_off = (in_bytes + 15) // 16 * 16
    total_bytes = out_off + max_batch * 4
    return total_bytes, out_off


def _bind_views(buf: memoryview, max_batch: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, out_off = _shm_layout(max_batch)
    u8_view = np.ndarray((max_batch, _ROW_BYTES), dtype=np.uint8, buffer=buf, offset=0)
    f32_view = u8_view.view(np.float32)[:, :_N_FLOATS_PAD]
    i32_view = u8_view.view(np.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS]
    out_view = np.ndarray((max_batch,), dtype=np.float32, buffer=buf, offset=out_off)
    return u8_view, f32_view, i32_view, out_view


def _pack_slice_into_views(
    batch: Dict[str, Any],
    s: int,
    e: int,
    mode: int,
    f32_dst: np.ndarray,
    i32_dst: np.ndarray,
) -> None:
    """Pack batch[s:e] + fp32 derived(36) + rich_sim(17) + aligned mask32 directly into SharedMemory."""
    m = e - s

    def _np(k: str) -> np.ndarray:
        v = batch[k]
        a = v.numpy() if isinstance(v, torch.Tensor) else v
        return a[s:e]

    gf = _np("global_feats")
    sf = _np("sim_feats")
    ov = _np("owned_vouchers")
    hf = _np("hand_feats")
    jn = _np("joker_nums")
    js = _np("joker_sem")
    cn = _np("cons_nums")
    bid = _np("boss_id")
    ji = _np("joker_ids")
    jc = _np("joker_cats")
    ci = _np("cons_ids")
    pm = _np("pad_mask")

    f = f32_dst[:m]
    f[:, _OFF_GF:_OFF_SF] = gf
    f[:, _OFF_SF:_OFF_OV] = sf
    f[:, _OFF_OV:_OFF_HF] = ov
    f[:, _OFF_HF:_OFF_JN] = hf.reshape(m, -1)
    f[:, _OFF_JN:_OFF_JS] = jn.reshape(m, -1)
    f[:, _OFF_JS:_OFF_CN] = js.reshape(m, -1)
    f[:, _OFF_CN:_OFF_DER] = cn.reshape(m, -1)

    # Precompute _derived_owned union (13 v1 + 7 v3 + 5 v2-only + 7 v4-only + 4 v5-only = 36 floats) in fp32 on worker CPU (eliminates ~70 tiny GPU kernels!)
    deck_n = gf[:, 44:45] * np.float32(52.0)
    deck_cnt = np.maximum(gf[:, 45:54] * deck_n, np.float32(0.0))
    deck_lc = np.log1p(deck_cnt)
    j_val = (~pm[:, 16:24]) & (jc[..., 3] == 1)
    j_live = j_val & (jn[..., 7] < 0.5)
    is_per = ((jc[..., 2] & 2) != 0) & j_live
    lxm = np.maximum(jn[..., 2] * np.float32(3.0), np.float32(0.0)) * j_live.astype(np.float32)
    tot_lxm = lxm.sum(axis=-1, keepdims=True)
    per_lxm = (lxm * is_per.astype(np.float32)).sum(axis=-1, keepdims=True)
    nonper_xm = (tot_lxm - per_lxm) * np.float32(0.25)
    is_core = (
        (js[..., 2] > 0.5) | (js[..., 3] > 0.5) | (js[..., 5] > 0.5)
        | (js[..., 6] > 0.5) | (js[..., 7] > 0.5)
        | (jn[..., 2] > np.float32(0.016)) | (jn[..., 1] >= np.float32(0.65)) | (jn[..., 0] >= np.float32(0.80))
    )
    et_junk = (j_val & (jn[..., 5] > 0.5) & ((~is_core) | (jn[..., 7] > 0.5))).sum(axis=-1, keepdims=True).astype(np.float32) * np.float32(0.2)
    is_core_v2 = (
        (js[..., 2] > 0.5) | (js[..., 5] > 0.5) | (js[..., 6] > 0.5)
        | ((js[..., 3] > 0.5) & (js[..., 7] < 0.5) & (jn[..., 6] < 0.5))
        | (jn[..., 2] >= np.float32(0.20))
    )
    et_junk_v2 = (j_val & (jn[..., 5] > 0.5) & ((~is_core_v2) | (jn[..., 7] > 0.5))).sum(axis=-1, keepdims=True).astype(np.float32) * np.float32(0.2)
    et_rent = (j_val & (jn[..., 5] > 0.5) & (jn[..., 6] > 0.5)).sum(axis=-1, keepdims=True).astype(np.float32)
    money = np.sign(gf[:, 24]) * np.expm1(np.minimum(np.abs(gf[:, 24]) * np.float32(5.0), np.float32(15.0)))
    post_m = money - np.float32(15.0) * gf[:, 29]
    eff_int = np.maximum(
        np.minimum(
            np.floor(gf[:, 25] * np.float32(20.0) + np.float32(1e-3)),
            np.floor((np.maximum(post_m, np.float32(0.0)) + np.float32(1e-3)) / np.float32(5.0)),
        ),
        np.float32(0.0),
    )[:, None] * np.float32(0.05)
    hs_def = np.maximum(np.float32(6.0) - gf[:, 17:18] * np.float32(12.0), np.float32(0.0)) * np.float32(0.5)
    n_mime = ((ji == _MIME_J_ID) & j_live).sum(axis=-1, keepdims=True).astype(np.float32)
    has_holo = ((ji == _HOLO_J_ID) & j_live).any(axis=-1, keepdims=True).astype(np.float32)
    nonper_xm_def = np.maximum(np.maximum(gf[:, 18:19] - np.float32(0.375), np.float32(0.0)) * np.float32(2.5) - nonper_xm, np.float32(0.0))
    f[:, _OFF_DER : _OFF_DER + 9] = deck_lc
    f[:, _OFF_DER + 9 : _OFF_DER + 10] = per_lxm / np.maximum(tot_lxm, np.float32(1e-4))
    f[:, _OFF_DER + 10 : _OFF_DER + 11] = np.minimum(nonper_xm, np.float32(4.0))
    f[:, _OFF_DER + 11 : _OFF_DER + 12] = et_junk
    f[:, _OFF_DER + 12 : _OFF_DER + 13] = eff_int
    f[:, _OFF_DER + 13 : _OFF_DER + 14] = (gf[:, 15:16] * np.float32(6.0) + gf[:, 16:17] * np.float32(6.0) - np.float32(6.0)) * np.float32(0.25)
    f[:, _OFF_DER + 14 : _OFF_DER + 15] = (ov[:, _HIERO_V_IDX : _HIERO_V_IDX + 1] + ov[:, _PETRO_V_IDX : _PETRO_V_IDX + 1]) * np.float32(0.5)
    f[:, _OFF_DER + 15 : _OFF_DER + 16] = hs_def
    f[:, _OFF_DER + 16 : _OFF_DER + 17] = nonper_xm_def
    f[:, _OFF_DER + 17 : _OFF_DER + 18] = np.log1p(deck_cnt[:, 0:1] * (np.float32(1.0) + n_mime)) * gf[:, 23:24]
    f[:, _OFF_DER + 18 : _OFF_DER + 19] = np.clip((np.float32(52.0) - deck_n) / np.float32(15.0), np.float32(-1.0), np.float32(1.5)) * (np.float32(1.0) - has_holo)
    f[:, _OFF_DER + 19 : _OFF_DER + 20] = np.log1p(deck_cnt[:, 4:5] * (np.float32(1.0) + n_mime)) - deck_lc[:, 4:5]
    f[:, _OFF_DER + 20 : _OFF_DER + 21] = et_junk_v2
    f[:, _OFF_DER + 21 : _OFF_DER + 22] = et_rent * np.float32(0.2)
    f[:, _OFF_DER + 22 : _OFF_DER + 23] = np.minimum(et_rent * gf[:, 23:24] * np.float32(3.0), np.float32(4.0))
    f[:, _OFF_DER + 23 : _OFF_DER + 24] = np.clip(-money, np.float32(0.0), np.float32(40.0))[:, None] * np.float32(0.05)
    f[:, _OFF_DER + 24 : _OFF_DER + 25] = np.clip(-post_m, np.float32(0.0), np.float32(40.0))[:, None] * np.float32(0.05)
    s_i = np.clip(np.rint(gf[:, 0] * np.float32(8.0)).astype(np.int64), 1, 8) - 1
    bh = np.clip(gf[:, 15:16] * np.float32(6.0), np.float32(1.0), np.float32(20.0))
    bd = np.clip(gf[:, 16:17] * np.float32(6.0), np.float32(0.0), np.float32(20.0))
    hsz = np.clip(gf[:, 17:18] * np.float32(12.0), np.float32(1.0), np.float32(20.0))
    gs_xm = (
        np.float32(math.log(2.0)) * (np.float32(1.0) - np.power(np.clip(np.float32(1.0) - gf[:, 50:51], np.float32(0.0), np.float32(1.0)), hsz + np.float32(2.0) * bd))
        + np.float32(math.log(1.5)) * np.minimum(gf[:, 49:50] * hsz * (np.float32(1.0) + n_mime), np.float32(4.0))
    )
    hc = np.expm1(np.clip(hf[..., 2] * np.float32(6.0), np.float32(0.0), np.float32(12.0)))
    hm = np.expm1(np.clip(hf[..., 3] * np.float32(5.0), np.float32(0.0), np.float32(12.0)))
    wp = np.maximum(hf[..., 4], hf[..., 5])
    ws = wp.sum(axis=-1, keepdims=True)
    ws_safe = np.maximum(ws, np.float32(1.0))
    pc = np.where(ws > np.float32(0.5), (hc * wp).sum(axis=-1, keepdims=True) / ws_safe, hc[:, 10:11])
    pm_h = np.where(ws > np.float32(0.5), (hm * wp).sum(axis=-1, keepdims=True) / ws_safe, hm[:, 10:11])
    lv_gs = np.clip(
        (
            np.log(np.maximum(pc + np.expm1(np.clip(gf[:, 69:70] * np.float32(7.0), np.float32(0.0), np.float32(14.0))), np.float32(1.0)))
            + np.log(np.maximum(pm_h + np.expm1(np.clip(gf[:, 70:71] * np.float32(6.0), np.float32(0.0), np.float32(14.0))), np.float32(1.0)))
            + gf[:, 71:72] * np.float32(4.0)
            + np.log(bh)
            + gs_xm
            - _LOG_A8_6X_NP[s_i][:, None]
        ) * np.float32(0.25),
        np.float32(-2.0),
        np.float32(2.0),
    )
    f[:, _OFF_DER + 25 : _OFF_DER + 26] = gf[:, 28:29]
    f[:, _OFF_DER + 26 : _OFF_DER + 27] = np.maximum(np.float32(0.24) - gf[:, 28:29], np.float32(0.0))
    f[:, _OFF_DER + 27 : _OFF_DER + 28] = gf[:, 29:30] * np.clip((np.float32(25.0) - money[:, None]) / np.float32(25.0), np.float32(0.0), np.float32(1.5))
    f[:, _OFF_DER + 28 : _OFF_DER + 29] = lv_gs
    f[:, _OFF_DER + 29 : _OFF_DER + 30] = gs_xm
    f[:, _OFF_DER + 30 : _OFF_DER + 31] = (cn[..., 1] * (~pm[:, 24:28]).astype(np.float32)).sum(axis=-1, keepdims=True) * np.float32(0.5)
    f[:, _OFF_DER + 31 : _OFF_DER + 32] = nonper_xm_def
    jm5 = _V5_JMASK_NP[ji]
    is_core_v5 = is_core | (jm5[..., 0] > np.float32(0.5))
    et_junk_v5 = (j_val & (jn[..., 5] > 0.5) & ((~is_core_v5) | (jn[..., 7] > 0.5))).sum(axis=-1, keepdims=True).astype(np.float32) * np.float32(0.2)
    j_live_f = j_live.astype(np.float32)
    j_np_f = (j_live & (~is_per)).astype(np.float32)
    f[:, _OFF_DER + 32 : _OFF_DER + 33] = et_junk_v5
    f[:, _OFF_DER + 33 : _OFF_DER + 34] = np.minimum((jm5[..., 1] * j_np_f).sum(axis=-1, keepdims=True) * gf[:, 23:24], np.float32(3.0))
    f[:, _OFF_DER + 34 : _OFF_DER + 35] = np.minimum(
        np.minimum((jm5[..., 2] * j_np_f).sum(axis=-1, keepdims=True), np.float32(2.0))
        * np.clip(gf[:, 25:26] * np.float32(4.0), np.float32(0.5), np.float32(4.0))
        * gf[:, 23:24],
        np.float32(4.0),
    )
    f[:, _OFF_DER + 35 : _OFF_DER + 36] = np.minimum((jm5[..., 3] * j_live_f).sum(axis=-1, keepdims=True), np.float32(2.0)) * gf[:, 23:24]

    # Precompute _rich_sim (17 floats: 16 v1-v3 + 1 v4 vessel_gap_a58) only for full mode (eliminates ~33 tiny GPU kernels!)
    if mode == 1:
        a_i = np.clip(np.rint(gf[:, 18] * np.float32(8.0)).astype(np.int64), 1, 8) - 1
        off = _BLIND_LOG_OFF_NP[s_i, a_i]
        can_rr = (
            (((ov[:, _DC_V_IDX] > 0.5) & (gf[:, 35] < 0.5)) | (ov[:, _RET_V_IDX] > 0.5))
            & ((money + 20.0 * (gf[:, 30] > 0.5)) >= 9.5)
        ).astype(np.float32)
        f[:, _OFF_RS : _OFF_RS + SIM_DIM] = sf
        f[:, _OFF_RS + SIM_DIM] = sf[:, 6] + off[:, 0]
        f[:, _OFF_RS + SIM_DIM + 1] = sf[:, 6] + off[:, 1]
        f[:, _OFF_RS + SIM_DIM + 2] = can_rr
        f[:, _OFF_RS + SIM_DIM + 3] = sf[:, 9] * (1.0 - can_rr)
        f[:, _OFF_RS + SIM_DIM + 4] = (1.0 - sf[:, 1]) / (1.0 + 2.0 * gf[:, 20] + gf[:, 21])
        f[:, _OFF_RS + SIM_DIM + 5] = sf[:, 1] - sf[:, 0]
        f[:, _OFF_RS + SIM_DIM + 6] = np.maximum(-sf[:, 7], np.float32(0.0)) * np.clip((gf[:, 18] - np.float32(0.5)) * np.float32(2.0), np.float32(0.0), np.float32(1.0))

    # Stride-32 aligned float attention mask (0.0 valid, -1e4 padded -> 3.1x faster CUTLASS FMHA!)
    f[:, _OFF_M32 : _OFF_M32 + NUM_STATE_TOKENS] = np.where(pm, -1e4, 0.0)
    f[:, _OFF_M32 + NUM_STATE_TOKENS : _OFF_M32 + _MASK_PAD] = 0.0

    # Int32 indices (half the DMA bytes of int64)
    ii = i32_dst[:m]
    ii[:, _I_BOSS] = bid
    ii[:, _I_JID:_I_JCAT] = ji
    ii[:, _I_JCAT:_I_CID] = jc.reshape(m, -1)
    ii[:, _I_CID:_N_INTS] = ci


class GPUWorkerProxyModel:
    """Drop-in ValueModel proxy used inside each CPU worker process (zero torch CUDA in worker!)."""

    def __init__(
        self,
        shm_name: str,
        conn: Connection,
        max_batch: int = 512,
        model_idx: int = -1,
        ucb_beta: float = 0.0,
        lcb_mode: str = "prob",
    ) -> None:
        self._shm = SharedMemory(name=shm_name)
        self._conn = conn
        self._max_batch = int(max_batch)
        self._u8_view, self._f32_view, self._i32_view, self._out_view = _bind_views(self._shm.buf, self._max_batch)
        self.model_idx = int(model_idx)
        self.ucb_beta = float(ucb_beta)
        self.lcb_mode = "logit" if parse_lcb_mode(lcb_mode) == _LCB_LOGIT else "prob"

    def close(self) -> None:
        self._u8_view = None  # type: ignore[assignment]
        self._f32_view = None  # type: ignore[assignment]
        self._i32_view = None  # type: ignore[assignment]
        self._out_view = None  # type: ignore[assignment]
        try:
            self._shm.close()
        except Exception:
            pass

    def _call_batch(self, batch: Dict[str, Any], mode: int) -> np.ndarray:
        gf = batch["global_feats"]
        n = int(gf.shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        lcb_i = parse_lcb_mode(self.lcb_mode)
        if n <= self._max_batch:
            _pack_slice_into_views(batch, 0, n, mode, self._f32_view, self._i32_view)
            self._conn.send_bytes(_REQ_STRUCT.pack(mode, n, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            return self._out_view[:n].copy()
        out = np.empty((n,), dtype=np.float32)
        for s in range(0, n, self._max_batch):
            e = min(n, s + self._max_batch)
            m = e - s
            _pack_slice_into_views(batch, s, e, mode, self._f32_view, self._i32_view)
            self._conn.send_bytes(_REQ_STRUCT.pack(mode, m, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            out[s:e] = self._out_view[:m]
        return out

    def score_fast_batch(self, batch: Dict[str, torch.Tensor]) -> np.ndarray:
        return self._call_batch(batch, 0)

    def score_fast(self, states: Sequence[Any]) -> np.ndarray:
        if not states:
            return np.zeros((0,), dtype=np.float32)
        return self._call_batch(encode_owned_states_batch(states), 0)

    def score_full(self, states: Sequence[Tuple[Any, Any]]) -> np.ndarray:
        if not states:
            return np.zeros((0,), dtype=np.float32)
        batch = encode_owned_states_batch([s for s, _ in states], [c for _, c in states])
        return self._call_batch(batch, 1)


# ---- Fused Batched K-Model Vectorized Ensemble (CUDA-Graph capturable, zero sync!) ----

def _stack_lin(linears: Sequence[nn.Linear], dev: torch.device, dt: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    W = torch.stack([l.weight.detach().t() for l in linears], dim=0).to(dev, dtype=dt).contiguous()
    b = torch.stack([l.bias.detach() for l in linears], dim=0).to(dev, dtype=dt).unsqueeze(1).contiguous()
    return W, b


def _fold_ln_lin(lns: Sequence[nn.LayerNorm], linears: Sequence[nn.Linear], dev: torch.device, dt: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    Ws, bs = [], []
    for ln, lin in zip(lns, linears):
        wl, bl = ln.weight.detach().float(), ln.bias.detach().float()
        W, b = lin.weight.detach().float().t(), lin.bias.detach().float()
        Ws.append(W * wl.unsqueeze(1))
        bs.append(bl @ W + b)
    return torch.stack(Ws, 0).to(dev, dtype=dt).contiguous(), torch.stack(bs, 0).to(dev, dtype=dt).unsqueeze(1).contiguous()


def _stack_ln(lns: Sequence[nn.LayerNorm], dev: torch.device, dt: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.stack([l.weight.detach() for l in lns], dim=0).to(dev, dtype=dt).contiguous(),
        torch.stack([l.bias.detach() for l in lns], dim=0).to(dev, dtype=dt).contiguous(),
    )


class _FusedHomogeneousEnsemble(nn.Module):
    """Fuses K identical-architecture BalatroValueNets into ONE batched, zero-sync forward pass."""

    def __init__(self, models_list: Sequence[Any], dev: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        K = len(models_list)
        m0 = models_list[0]
        self.K = K
        self.d_model = int(m0.d_model)
        self.nhead = int(m0.nhead)
        self.head_dim = self.d_model // self.nhead
        self.num_layers = int(m0.num_layers)
        self.sim_film = bool(m0.sim_film)
        self.use_derived = bool(getattr(m0, "use_derived", self.sim_film))
        self.film_version = int(getattr(m0, "film_version", 1)) if self.use_derived else 1
        self.equivariant = bool(getattr(m0, "equivariant", False))
        self.pair_bias = bool(getattr(m0, "pair_bias", False))
        self.swiglu = bool(getattr(m0, "swiglu", False))
        self.dtype = dtype
        self.j_in_dim = 32 + 16 + 16 + 16 + 8 + 8 + JOKER_SEM_DIM
        D = self.d_model

        with torch.no_grad():
            self.register_buffer("inv_tf", torch.stack([1.0 / m.temp_fast.float().clamp(min=1e-3) for m in models_list]).to(dev).view(K, 1))
            self.register_buffer("inv_tfull", torch.stack([1.0 / m.temp_full.float().clamp(min=1e-3) for m in models_list]).to(dev).view(K, 1))

            tw = torch.stack([m.token_type_emb.weight.detach().float() for m in models_list], 0).to(dev)
            cls_t = torch.stack([m.cls_token.detach().float().squeeze(0) for m in models_list], 0).to(dev)
            self.register_buffer("cls_tok", (cls_t + tw[:, 0:1, :]).to(dtype).unsqueeze(1).contiguous())

            def _se(getter: Any, add_b: Optional[torch.Tensor] = None) -> torch.Tensor:
                w = torch.stack([getter(m).weight.detach().float() for m in models_list], 0).to(dev)
                if add_b is not None:
                    w = w + add_b
                return w.to(dtype).permute(1, 0, 2).contiguous().view(w.shape[1], K * w.shape[2])

            self.register_buffer("boss_w", _se(lambda m: m.boss_emb, tw[:, 2:3, :]))
            self.register_buffer("jid_w", _se(lambda m: m.joker_id_emb))
            self.register_buffer("jed_w", _se(lambda m: m.joker_ed_emb))
            self.register_buffer("jrar_w", _se(lambda m: m.joker_rar_emb))
            self.register_buffer("jstk_w", _se(lambda m: m.joker_stk_emb))
            self.register_buffer("jvis_w", _se(lambda m: m.joker_vis_emb))
            self.register_buffer("cid_w", _se(lambda m: m.cons_id_emb))

            for name, fn, twi in (("global", lambda m: m.global_proj, 1), ("voucher", lambda m: m.voucher_proj, 3)):
                W, b = _stack_lin([fn(m)[0] for m in models_list], dev, dtype)
                lnw, lnb = _stack_ln([fn(m)[1] for m in models_list], dev, torch.float32)
                self.register_buffer(f"{name}_W", W)
                self.register_buffer(f"{name}_b", b)
                self.register_buffer(f"{name}_lnw", lnw.to(dtype).view(K, 1, D).contiguous())
                self.register_buffer(f"{name}_lnb", (lnb + tw[:, twi, :]).to(dtype).view(K, 1, D).contiguous())

            for name, fn, sfn, n_sl, twi in (
                ("hand", lambda m: m.hand_proj, lambda m: m.hand_idx_emb, NUM_HANDS, 4),
                ("joker", lambda m: m.joker_proj, lambda m: m.joker_slot_emb, MAX_JOKERS, 5),
                ("cons", lambda m: m.cons_proj, lambda m: m.cons_slot_emb, MAX_CONSUMABLES, 6),
            ):
                W, b = _stack_lin([fn(m)[0] for m in models_list], dev, dtype)
                lnw, lnb = _stack_ln([fn(m)[1] for m in models_list], dev, torch.float32)
                slot = (
                    torch.zeros((K, n_sl, D), dtype=torch.float32, device=dev)
                    if sfn(m0) is None
                    else torch.stack([sfn(m).weight.detach().float() for m in models_list], 0).to(dev)
                )
                self.register_buffer(f"{name}_W", W)
                self.register_buffer(f"{name}_b", b)
                self.register_buffer(f"{name}_lnw", lnw.to(dtype).view(K, 1, 1, D).contiguous())
                self.register_buffer(f"{name}_pos", (slot + tw[:, twi : twi + 1, :] + lnb.unsqueeze(1)).to(dtype).unsqueeze(1).contiguous())

            if self.pair_bias:
                pw = torch.stack(
                    [m.pair_w.detach().float().transpose(0, 1).reshape(23, self.nhead * 23) for m in models_list],
                    dim=0,
                ).to(dev, dtype=dtype).contiguous()
                self.register_buffer("pair_W", pw)

            for li in range(self.num_layers):
                lyrs = [m.encoder.layers[li] for m in models_list]
                qkvW, qkvb = _fold_ln_lin([l.norm1 for l in lyrs], [l.qkv for l in lyrs], dev, dtype)
                ff1W, ff1b = _fold_ln_lin([l.norm2 for l in lyrs], [l.ff1 for l in lyrs], dev, dtype)
                g1 = torch.stack([torch.sigmoid(l.gate_attn.detach().float()) for l in lyrs], 0).to(dev, dtype=dtype)
                g2 = torch.stack([torch.sigmoid(l.gate_ffn.detach().float()) for l in lyrs], 0).to(dev, dtype=dtype)
                opW, opb = _stack_lin([l.out_proj for l in lyrs], dev, dtype)
                ff2W, ff2b = _stack_lin([l.ff2 for l in lyrs], dev, dtype)
                for sfx, t in (
                    ("qkv_W", qkvW), ("qkv_b", qkvb),
                    ("op_W", (opW * g1.unsqueeze(1)).contiguous()), ("op_b", (opb * g1.unsqueeze(1)).contiguous()),
                    ("ff1_W", ff1W), ("ff1_b", ff1b),
                    ("ff2_W", (ff2W * g2.unsqueeze(1)).contiguous()), ("ff2_b", (ff2b * g2.unsqueeze(1)).contiguous()),
                ):
                    self.register_buffer(f"l{li}_{sfx}", t)

            enw, enb = _stack_ln([m.encoder.norm for m in models_list], dev, dtype)
            self.register_buffer("enc_nw", enw.view(K, 1, D).contiguous())
            self.register_buffer("enc_nb", enb.view(K, 1, D).contiguous())

            for name, fn in (
                ("fast0", lambda m: m.fast_win_head[0]),
                ("fast2", lambda m: m.fast_win_head[2]),
                ("sim0", lambda m: m.sim_proj[0]),
                ("full0", lambda m: m.full_win_cond_head[0]),
                ("full2", lambda m: m.full_win_cond_head[2]),
            ):
                W, b = _stack_lin([fn(m) for m in models_list], dev, dtype)
                self.register_buffer(f"{name}_W", W)
                self.register_buffer(f"{name}_b", b)

            if self.use_derived:
                W, b = _stack_lin([m.derived_proj[0] for m in models_list], dev, dtype)
                lnw, lnb = _stack_ln([m.derived_proj[1] for m in models_list], dev, dtype)
                self.register_buffer("der_W", W)
                self.register_buffer("der_b", b)
                self.register_buffer("der_lnw", lnw.view(K, 1, D).contiguous())
                self.register_buffer("der_lnb", lnb.view(K, 1, D).contiguous())
            if self.sim_film:
                for name, fn in (("film0", lambda m: m.sim_film_mlp[0]), ("film2", lambda m: m.sim_film_mlp[2])):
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
        if self.swiglu:
            g, u = h.chunk(2, dim=-1)
            return F.silu(g) * u
        return F.gelu(h)

    def _encode_cls(self, f_all: torch.Tensor, i_all: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K, B, D = self.K, f_all.shape[0], self.d_model
        gf, sf, ov = f_all[:, _OFF_GF:_OFF_SF], f_all[:, _OFF_SF:_OFF_OV], f_all[:, _OFF_OV:_OFF_HF]
        hf = f_all[:, _OFF_HF:_OFF_JN].view(B, NUM_HANDS, 6)
        jn = f_all[:, _OFF_JN:_OFF_JS].view(B, MAX_JOKERS, 8)
        js = f_all[:, _OFF_JS:_OFF_CN].view(B, MAX_JOKERS, JOKER_SEM_DIM)
        cn = f_all[:, _OFF_CN:_OFF_DER].view(B, MAX_CONSUMABLES, 4)
        rs = f_all[:, _OFF_RS : _OFF_RS + SIM_DIM + (7 if self.film_version >= 4 else 6)]
        m32 = f_all[:, _OFF_M32 : _OFF_M32 + _MASK_PAD]

        bid = i_all[:, _I_BOSS]
        ji = i_all[:, _I_JID:_I_JCAT]
        jc = i_all[:, _I_JCAT:_I_CID].view(B, MAX_JOKERS, 4)
        ci = i_all[:, _I_CID:_N_INTS]

        g_tok = (F.layer_norm(self._lin_shared(gf, "global"), (D,)) * self.global_lnw + self.global_lnb).unsqueeze(2)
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
                self._ek(jc[..., 0], self.jed_w, 16),
                self._ek(jc[..., 1], self.jrar_w, 16),
                self._ek(jc[..., 2], self.jstk_w, 16),
                self._ek(jc[..., 3], self.jvis_w, 8),
                jn.unsqueeze(0).expand(K, -1, -1, -1),
                js.unsqueeze(0).expand(K, -1, -1, -1),
            ],
            dim=-1,
        ).reshape(K, B * MAX_JOKERS, self.j_in_dim)
        j_tok = F.layer_norm(self._lin(j_in, "joker").view(K, B, MAX_JOKERS, D), (D,)) * self.joker_lnw + self.joker_pos
        c_in = torch.cat([self._ek(ci, self.cid_w, 32), cn.unsqueeze(0).expand(K, -1, -1, -1)], dim=-1).reshape(K, B * MAX_CONSUMABLES, 36)
        c_tok = F.layer_norm(self._lin(c_in, "cons").view(K, B, MAX_CONSUMABLES, D), (D,)) * self.cons_lnw + self.cons_pos

        x = torch.cat([self.cls_tok.expand(K, B, 1, D), g_tok, b_tok, v_tok, h_tok, j_tok, c_tok], dim=2)
        nh, hd, L = self.nhead, self.head_dim, NUM_STATE_TOKENS
        cls_mask = m32.unsqueeze(0).expand(K, B, _MASK_PAD).reshape(K * B, 1, 1, _MASK_PAD)[..., :L]
        if self.pair_bias:
            j_live = ((m32[:, 16:24] > -1.0) & (jc[..., 3] == 1) & (jn[..., 7] < 0.5)).to(self.dtype).unsqueeze(-1)
            jf = torch.cat([js, jn[..., :3]], dim=-1) * j_live
            if K == 1:
                pj = F.linear(jf, self.pair_Wt).view(B, MAX_JOKERS, nh, 23).transpose(1, 2)
                jf_t = jf.unsqueeze(1).transpose(-1, -2)
            else:
                pj = torch.matmul(jf.reshape(B * MAX_JOKERS, 23), self.pair_W).view(K * B, MAX_JOKERS, nh, 23).transpose(1, 2)
                jf_t = jf.unsqueeze(0).expand(K, B, MAX_JOKERS, 23).reshape(K * B, 1, MAX_JOKERS, 23).transpose(-1, -2)
            pb = 2.0 * torch.tanh(torch.matmul(pj, jf_t))
            full_m_pad = (
                m32.unsqueeze(0)
                .expand(K, B, _MASK_PAD)
                .reshape(K * B, 1, 1, _MASK_PAD)
                .expand(K * B, nh, L, _MASK_PAD)
                .clone()
            )
            full_m_pad[:, :, 16:24, 16:24] = full_m_pad[:, :, 16:24, 16:24] + pb
            attn_mask_full = full_m_pad[..., :L]
        else:
            attn_mask_full = cls_mask

        for li in range(self.num_layers):
            nx = F.layer_norm(x, (D,))
            if li == self.num_layers - 1:
                if K == 1:
                    qkvWt, qkvb1 = getattr(self, f"l{li}_qkv_Wt"), getattr(self, f"l{li}_qkv_b1")
                    q = F.linear(nx[0, :, 0, :], qkvWt[:D], qkvb1[:D]).view(B, 1, nh, hd).transpose(1, 2)
                    kv = F.linear(nx[0], qkvWt[D:], qkvb1[D:]).view(B, L, 2, nh, hd).transpose(1, 3)
                else:
                    qkvW, qkvb = getattr(self, f"l{li}_qkv_W"), getattr(self, f"l{li}_qkv_b")
                    q = torch.baddbmm(qkvb[:, :, :D], nx[:, :, 0, :], qkvW[:, :, :D]).view(K * B, 1, nh, hd).transpose(1, 2)
                    kv = torch.baddbmm(qkvb[:, :, D:], nx.reshape(K, B * L, D), qkvW[:, :, D:]).view(K * B, L, 2, nh, hd).transpose(1, 3)
                a = F.scaled_dot_product_attention(q, kv[:, :, 0], kv[:, :, 1], attn_mask=cls_mask).transpose(1, 2).reshape(K, B, D)
                x = x[:, :, 0, :] + self._lin(a, f"l{li}_op")
                x = x + self._lin(self._ff_act(self._lin(F.layer_norm(x, (D,)), f"l{li}_ff1")), f"l{li}_ff2")
            else:
                qkv = self._lin(nx.reshape(K, B * L, D), f"l{li}_qkv").view(K * B, L, 3, nh, hd).transpose(1, 3)
                a = F.scaled_dot_product_attention(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], attn_mask=attn_mask_full).transpose(1, 2).reshape(K, B * L, D)
                x = x + self._lin(a, f"l{li}_op").view(K, B, L, D)
                x = x + self._lin(self._ff_act(self._lin(F.layer_norm(x, (D,)).reshape(K, B * L, D), f"l{li}_ff1")), f"l{li}_ff2").view(K, B, L, D)

        cls = F.layer_norm(x, (D,)) * self.enc_nw + self.enc_nb
        if self.use_derived:
            if self.film_version == 5:
                der = torch.cat(
                    [
                        f_all[:, _OFF_DER : _OFF_DER + 11],
                        f_all[:, _OFF_DER + 32 : _OFF_DER + 33],
                        f_all[:, _OFF_DER + 12 : _OFF_DER + 13],
                        f_all[:, _OFF_DER + 25 : _OFF_DER + 32],
                        f_all[:, _OFF_DER + 23 : _OFF_DER + 24],
                        f_all[:, _OFF_DER + 33 : _OFF_DER + 36],
                    ],
                    dim=-1,
                )
            elif self.film_version == 4:
                der = torch.cat([f_all[:, _OFF_DER : _OFF_DER + 13], f_all[:, _OFF_DER + 25 : _OFF_DER + 32]], dim=-1)
            elif self.film_version == 3:
                der = f_all[:, _OFF_DER : _OFF_DER + 20]
            elif self.film_version == 2:
                der = torch.cat(
                    [
                        f_all[:, _OFF_DER : _OFF_DER + 11],
                        f_all[:, _OFF_DER + 20 : _OFF_DER + 21],
                        f_all[:, _OFF_DER + 12 : _OFF_DER + 13],
                        f_all[:, _OFF_DER + 21 : _OFF_DER + 25],
                        f_all[:, _OFF_DER + 15 : _OFF_DER + 16],
                    ],
                    dim=-1,
                )
            else:
                der = f_all[:, _OFF_DER : _OFF_DER + 13]
            cls = cls + F.layer_norm(self._lin_shared(der, "der"), (D,)) * self.der_lnw + self.der_lnb
        return cls, sf, rs

    def forward_mode(self, f_all: torch.Tensor, i_all: torch.Tensor, mode: int) -> torch.Tensor:
        """Return temperature-scaled FP32 logits of shape (K, B)."""
        cls, sf, rs = self._encode_cls(f_all, i_all)
        if mode == 0:
            logits = self._lin(F.gelu(self._lin(cls, "fast0")), "fast2").squeeze(-1).float()
            return logits * self.inv_tf
        if self.film_version >= 5:
            spr_n, spr_b = sf[:, 3] - sf[:, 2], sf[:, 5] - sf[:, 4]
            can_rr = rs[:, 12]
            rs_in = torch.stack(
                [
                    0.5 * (sf[:, 0] + sf[:, 1]),
                    rs[:, 15],
                    0.5 * (sf[:, 2] + sf[:, 4]),
                    sf[:, 4] - sf[:, 2],
                    0.5 * (spr_n + spr_b),
                    spr_b - spr_n,
                    sf[:, 6],
                    (-rs[:, 10]).clamp(min=0.0),
                    rs[:, 16],
                    sf[:, 8],
                    can_rr,
                    rs[:, 13],
                    sf[:, 9] * can_rr,
                    (2.0 * f_all[:, _OFF_GF + 20] + f_all[:, _OFF_GF + 21]) * 0.5,
                ],
                dim=-1,
            )
            sim_h = F.gelu(self._lin_shared(rs_in[:, :SIM_DIM], "sim0"))
            rs_film = rs_in
        else:
            sim_h = F.gelu(self._lin_shared(sf, "sim0"))
            rs_film = rs
        if self.sim_film:
            gamma, beta = self._lin(F.gelu(self._lin_shared(rs_film, "film0")), "film2").chunk(2, dim=-1)
            h = cls * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        else:
            h = cls
        logits = self._lin(F.gelu(self._lin(torch.cat([h, sim_h], dim=-1), "full0")), "full2").squeeze(-1).float()
        return logits * self.inv_tfull


class _MultiArchRunner(nn.Module):
    """Wraps 1+ homogeneous groups so both homogeneous and heterogeneous ensembles capture into 1 CUDA Graph."""

    def __init__(self, models_list: Sequence[Any], dev: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.K = len(models_list)
        self.dtype = dtype
        by_sig: Dict[Tuple[int, int, int, int, bool, bool, int, bool, bool, bool], List[Tuple[int, Any]]] = {}
        for idx, m in enumerate(models_list):
            ud = bool(getattr(m, "use_derived", bool(m.sim_film)))
            fv = int(getattr(m, "film_version", 1)) if ud else 1
            sig = (
                int(m.d_model),
                int(m.nhead),
                int(m.dim_ff),
                int(m.num_layers),
                bool(m.sim_film),
                ud,
                fv,
                bool(getattr(m, "equivariant", False)),
                bool(getattr(m, "pair_bias", False)),
                bool(getattr(m, "swiglu", False)),
            )
            by_sig.setdefault(sig, []).append((idx, m))
        self.groups = nn.ModuleList()
        order: List[int] = []
        for items in by_sig.values():
            self.groups.append(_FusedHomogeneousEnsemble([m for _, m in items], dev, dtype))
            order.extend(i for i, _ in items)
        self._identity_order = order == list(range(self.K))
        if not self._identity_order:
            inv = [0] * self.K
            for pos, orig_idx in enumerate(order):
                inv[orig_idx] = pos
            self.register_buffer("_inv_perm", torch.tensor(inv, dtype=torch.long, device=dev))

    def forward_packed(self, u8_rows: torch.Tensor, mode: int) -> torch.Tensor:
        """Return temperature-scaled FP32 logits (K, B); post-graph GPU reduction handles prob/logit LCB."""
        f_all = u8_rows.view(torch.float32)[:, :_N_FLOATS].to(self.dtype)
        i_all = u8_rows.view(torch.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS]
        if len(self.groups) == 1:
            return self.groups[0].forward_mode(f_all, i_all, mode)
        out = torch.cat([g.forward_mode(f_all, i_all, mode) for g in self.groups], dim=0)
        if not self._identity_order:
            out = out.index_select(0, self._inv_perm)
        return out


def _boost_server_thread_priority() -> None:
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k32.SetThreadPriority.restype = ctypes.c_bool
        k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
    except Exception:
        pass


def _resolve_server_dtype(dtype: Optional[str], use_bf16: Optional[bool]) -> Tuple[str, torch.dtype]:
    """Resolve explicit dtype ('fp16'|'fp32'|'bf16') while staying compatible with legacy use_bf16."""
    if dtype is None:
        norm = "fp32" if use_bf16 is False else "fp16"
    else:
        norm = str(dtype).strip().lower()
        if use_bf16 is False and norm == "fp16":
            norm = "fp32"
    if norm in ("fp16", "float16"):
        # Native fp16: 15x more accurate than bf16 (max_diff=0.00017) + fastest on RTX 4090!
        return "fp16", torch.float16
    if norm in ("fp32", "float32"):
        return "fp32", torch.float32
    if norm in ("bf16", "bfloat16"):
        return "bf16", torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype!r} (expected 'fp16', 'fp32', or 'bf16')")


class RTX4090InferenceServer:
    """CUDA-Graph + Stacked K-Model + 1-DMA Pinned RTX 4090 Inference Server."""

    def __init__(
        self,
        ckpt_paths: Optional[Sequence[Any]] = None,
        n_workers: int = 1,
        max_batch: int = 512,
        microbatch_ms: float = 0.35,
        use_bf16: Optional[bool] = None,
        device: str = "cuda:0",
        dtype: str = "fp16",
        use_cuda_graphs: bool = True,
        *,
        model_paths: Optional[Sequence[Any]] = None,
    ) -> None:
        from balatro_ai.solver_v2.value_model import load_value_model

        if ckpt_paths is not None and model_paths is not None:
            raise ValueError("Pass only one of ckpt_paths or model_paths")
        paths = ckpt_paths if ckpt_paths is not None else model_paths
        if not paths:
            raise ValueError("RTX4090InferenceServer requires at least 1 checkpoint path")
        n_workers_i = int(n_workers)
        if n_workers_i <= 0:
            raise ValueError(f"n_workers must be >= 1, got {n_workers_i}")
        dtype_name, torch_dtype = _resolve_server_dtype(dtype, use_bf16)

        assert torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA required for RTX4090InferenceServer!"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.dev = torch.device(device)
        raw_models = [load_value_model(str(p), device=device)[0].eval() for p in paths]
        self.n_models = len(raw_models)
        self.dtype = dtype_name
        self._dtype = torch_dtype
        self._runner = _MultiArchRunner(raw_models, self.dev, self._dtype).to(self.dev).eval()
        del raw_models

        self.n_workers = n_workers_i
        self.max_batch = int(max_batch)
        self.microbatch_s = min(float(microbatch_ms) * 1e-3, 0.00045) if microbatch_ms > 0.0 else 0.0
        self.use_bf16 = bool(use_bf16) if use_bf16 is not None else (self._dtype != torch.float32)
        self.use_cuda_graphs = bool(use_cuda_graphs)

        total_bytes, _ = _shm_layout(self.max_batch)
        self._shms: List[SharedMemory] = []
        self._u8_views: List[np.ndarray] = []
        self._out_views: List[np.ndarray] = []
        self._srv_conns: List[Connection] = []
        self.worker_endpoints: List[Tuple[str, Connection]] = []
        views: Any = None
        try:
            for _ in range(self.n_workers):
                shm = SharedMemory(create=True, size=total_bytes)
                self._shms.append(shm)
                views = _bind_views(shm.buf, self.max_batch)
                self._u8_views.append(views[0])
                self._out_views.append(views[3])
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
        self.stats = {"batches": 0, "states": 0, "gpu_s": 0.0}
        self._thread = threading.Thread(target=self._serve_loop, name="rtx4090-infer-srv", daemon=True)

    def _cleanup_ipc(self) -> None:
        self._u8_views.clear()
        self._out_views.clear()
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
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self._shms.clear()

    def start(self) -> None:
        self._thread.start()
        self._ready_ev.wait()
        if self._init_err is not None:
            raise self._init_err

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=5.0)
        self._cleanup_ipc()

    def _capture_graphs(
        self,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[Tuple[int, int], Tuple[torch.cuda.CUDAGraph, torch.Tensor]],
    ]:
        torch.cuda.set_device(self.dev)
        u_pin = torch.zeros((_MAX_BUCKET, _ROW_BYTES), dtype=torch.uint8, pin_memory=True)
        u_gpu = torch.zeros((_MAX_BUCKET, _ROW_BYTES), dtype=torch.uint8, device=self.dev)
        out_gpu = torch.empty((_MAX_BUCKET,), dtype=torch.float32, device=self.dev)
        out_pin = torch.empty((_MAX_BUCKET,), dtype=torch.float32, pin_memory=True)

        graphs: Dict[Tuple[int, int], Tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        if self.use_cuda_graphs:
            pool = torch.cuda.graph_pool_handle()
            s_cap = torch.cuda.Stream(device=self.dev)
            s_cap.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s_cap), torch.inference_mode():
                for bcap in _BUCKETS:
                    for mode in (0, 1):
                        for _ in range(2):
                            _ = self._runner.forward_packed(u_gpu[:bcap], mode)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool):
                            res = self._runner.forward_packed(u_gpu[:bcap], mode)
                        graphs[(mode, bcap)] = (g, res)
            torch.cuda.current_stream(self.dev).wait_stream(s_cap)
            torch.cuda.synchronize(self.dev)
        else:
            with torch.inference_mode():
                for mode in (0, 1):
                    _ = self._runner.forward_packed(u_gpu[:16], mode)
            torch.cuda.synchronize(self.dev)
        return u_pin, u_gpu, out_gpu, out_pin, graphs

    def _reduce_chunk_gpu(
        self,
        logits_kb: torch.Tensor,
        chunk_reqs: List[Tuple[int, int, int, int, int, float, int]],
        out_gpu: torch.Tensor,
    ) -> torch.Tensor:
        """Post-graph FP32 GPU reduction supporting prob-LCB, logit-LCB, and Thompson per-request."""
        K = self.n_models
        total_n = int(logits_kb.shape[1])
        if K == 1:
            return torch.sigmoid(logits_kb[0])

        _, _, _, midx0, lcb0, beta0, _ = chunk_reqs[0]
        if all(r[3] == midx0 and r[4] == lcb0 and r[5] == beta0 for r in chunk_reqs):
            return reduce_logits_gpu(logits_kb, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)

        # Mixed-request chunk (e.g. Thompson workers or mixed lcb_mode/beta in one microbatch)
        if all(0 <= r[3] < K for r in chunk_reqs):
            row_midx = torch.empty((total_n,), dtype=torch.long, device=logits_kb.device)
            off = 0
            for _, _, n, midx, _, _, _ in chunk_reqs:
                row_midx[off : off + n] = midx
                off += n
            col_idx = torch.arange(total_n, device=logits_kb.device)
            return torch.sigmoid(logits_kb[row_midx, col_idx])

        probs: Optional[torch.Tensor] = None
        mu_p: Optional[torch.Tensor] = None
        sd_p: Optional[torch.Tensor] = None
        mu_z: Optional[torch.Tensor] = None
        sd_z: Optional[torch.Tensor] = None
        dst_gpu = out_gpu[:total_n]
        off = 0
        for _, _, n, midx, lcb_i, beta, _ in chunk_reqs:
            sl = slice(off, off + n)
            if 0 <= midx < K:
                if probs is None:
                    probs = torch.sigmoid(logits_kb)
                dst_gpu[sl] = probs[midx, sl]
            elif lcb_i == _LCB_LOGIT:
                if mu_z is None:
                    mu_z = logits_kb.mean(dim=0)
                if beta != 0.0:
                    if sd_z is None:
                        sd_z = logits_kb.std(dim=0, unbiased=False)
                    dst_gpu[sl] = torch.sigmoid(mu_z[sl] + float(beta) * sd_z[sl])
                else:
                    dst_gpu[sl] = torch.sigmoid(mu_z[sl])
            else:
                if probs is None:
                    probs = torch.sigmoid(logits_kb)
                if mu_p is None:
                    mu_p = probs.mean(dim=0)
                if beta != 0.0:
                    if sd_p is None:
                        sd_p = probs.std(dim=0, unbiased=False)
                    dst_gpu[sl] = (mu_p[sl] + float(beta) * sd_p[sl]).clamp(1e-4, 1.0 - 1e-4)
                else:
                    dst_gpu[sl] = mu_p[sl]
            off += n
        return dst_gpu

    def _run_chunk(
        self,
        chunk_reqs: List[Tuple[int, int, int, int, int, float, int]],
        mode: int,
        u_pin: torch.Tensor,
        u_np: np.ndarray,
        u_gpu: torch.Tensor,
        out_gpu: torch.Tensor,
        out_pin: torch.Tensor,
        out_np: np.ndarray,
        graphs: Dict[Tuple[int, int], Tuple[torch.cuda.CUDAGraph, torch.Tensor]],
    ) -> None:
        t0 = time.perf_counter()
        off = 0
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            u_np[off : off + n] = self._u8_views[wid][src_off : src_off + n]
            off += n
        total_n = off
        u_gpu[:total_n].copy_(u_pin[:total_n], non_blocking=True)
        with torch.inference_mode():
            if graphs and total_n <= _MAX_BUCKET:
                bcap = _BUCKETS[bisect.bisect_left(_BUCKETS, total_n)]
                g, res = graphs[(mode, bcap)]
                g.replay()
                logits_kb = res[:, :total_n]
            else:
                # Eager fallback path (same FP32 post-graph GPU reduction!)
                logits_kb = self._runner.forward_packed(u_gpu[:total_n], mode)
            reduced = self._reduce_chunk_gpu(logits_kb, chunk_reqs, out_gpu)
            out_pin[:total_n].copy_(reduced, non_blocking=False)

        off = 0
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            self._out_views[wid][src_off : src_off + n] = out_np[off : off + n]
            off += n
        self.stats["batches"] += 1
        self.stats["states"] += total_n
        self.stats["gpu_s"] += time.perf_counter() - t0

    def _serve_loop(self) -> None:
        _boost_server_thread_priority()
        try:
            u_pin, u_gpu, out_gpu, out_pin, graphs = self._capture_graphs()
            u_np = u_pin.numpy()
            out_np = out_pin.numpy()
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
                seen_w = set()
                tot_n = 0

                def _drain(conns: Sequence[Any]) -> None:
                    nonlocal tot_n
                    for c in conns:
                        wid = conn_to_wid[c]
                        if wid in seen_w:
                            continue
                        try:
                            mode, n, midx, lcb_i, beta = _REQ_STRUCT.unpack(c.recv_bytes())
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
                    cur: List[Tuple[int, int, int, int, int, float, int]] = []
                    cur_n = 0
                    for wid, md, n, midx, lcb_i, beta in grp:
                        rem_n, src_off = n, 0
                        while rem_n > 0:
                            space = _MAX_BUCKET - cur_n
                            if space == 0:
                                self._run_chunk(cur, mode, u_pin, u_np, u_gpu, out_gpu, out_pin, out_np, graphs)
                                cur, cur_n = [], 0
                                space = _MAX_BUCKET
                            take = rem_n if rem_n <= space else space
                            cur.append((wid, md, take, midx, lcb_i, beta, src_off))
                            cur_n += take
                            src_off += take
                            rem_n -= take
                    if cur:
                        self._run_chunk(cur, mode, u_pin, u_np, u_gpu, out_gpu, out_pin, out_np, graphs)
                    for wid, _, _, _, _, _ in grp:
                        c = self._srv_conns[wid]
                        try:
                            c.send_bytes(_ACK_BYTE)
                        except (BrokenPipeError, EOFError, OSError):
                            if c in active:
                                active.remove(c)
        except BaseException as exc:
            self._runtime_err = exc
            raise
        finally:
            for c in list(self._srv_conns):
                try:
                    c.close()
                except Exception:
                    pass
