"""RTX 4090 Batched Policy-Value GPU Inference Server for Solver V3.

Supports all 3 serving modes over 1-DMA pinned SharedMemory IPC with CUDA Graphs:
  - mode 0 (`score_fast`): 2,304 B/row owned-state -> v_fast (1 f32/row), 100% V2 compatible
  - mode 1 (`score_full`): 2,304 B/row owned-state+sim -> v_cond (1 f32/row), 100% V2 compatible
  - mode 2 (`score_policy_and_value`): 7,552 B/row packed state+ctx+actions -> 68 f32/row
    `[v_fast, v_cond, v_shop, entropy, policy_logits[32], q_prior[32]]`

Reuses V2 packed row encoding (`_pack_slice_into_views`, `_ROW_BYTES=2304`), `reduce_logits_gpu`,
and `_FusedHomogeneousEnsemble` directly from `scripts/gpu_infer_server.py` with zero edits to V2.
"""
from __future__ import annotations

import bisect
import sys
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

from balatro_ai.solver_v2.features import (
    CONS_VOCAB_SIZE, JOKER_VOCAB_SIZE, MAX_CONSUMABLES, MAX_JOKERS,
    NUM_HANDS, NUM_STATE_TOKENS, SIM_DIM, encode_owned_states_batch,
)
from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM
from balatro_ai.solver_v3.policy_value_net import (
    A_MAX, ACT_INTS, ACT_NUMS, DEC_CTX_DIM, N_ACT_TYPES, N_BOOSTER_KINDS,
    N_ENH, N_SEAL, N_SUIT, N_TAGS, N_VOUCHERS, BalatroPolicyValueNet,
    _MASK_NEG, load_policy_value_model,
)

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.gpu_infer_server import (  # noqa: E402
    _ACK_BYTE, _FusedHomogeneousEnsemble, _I_BOSS, _I_CID, _I_JCAT, _I_JID,
    _LCB_LOGIT, _MASK_PAD, _N_FLOATS, _N_FLOATS_PAD, _N_INTS, _OFF_CN,
    _OFF_DER, _OFF_GF, _OFF_HF, _OFF_JN, _OFF_JS, _OFF_M32, _OFF_OV, _OFF_RS,
    _OFF_SF, _REQ_STRUCT, _ROW_BYTES, _boost_server_thread_priority,
    _fold_ln_lin, _pack_slice_into_views, _resolve_server_dtype, _stack_lin,
    _stack_ln, parse_lcb_mode, parse_model_spec, reduce_logits_gpu,
)

# ---- Mode 2 packed row & output layouts (128B-aligned input -> 1 single pinned DMA!) ----
MODE_FAST, MODE_FULL, MODE_POLICY_VALUE = 0, 1, 2

_PV_OFF_DEC_CTX = _ROW_BYTES                                           # 2,304 (16 f32 = 64 B)
_PV_OFF_ACT_NUMS = _PV_OFF_DEC_CTX + DEC_CTX_DIM * 4                   # 2,368 (32 * 24 f32 = 3,072 B)
_PV_OFF_ACT_INTS = _PV_OFF_ACT_NUMS + A_MAX * ACT_NUMS * 4             # 5,440 (32 * 16 i32 = 2,048 B)
_PV_ROW_BYTES = ((_PV_OFF_ACT_INTS + A_MAX * ACT_INTS * 4 + 127) // 128) * 128  # 7,552 B (64 B tail pad)

_PV_F32_DEC_CTX = _PV_OFF_DEC_CTX // 4                                 # 576
_PV_F32_ACT_NUMS = _PV_OFF_ACT_NUMS // 4                               # 592
_PV_I32_ACT_INTS = _PV_OFF_ACT_INTS // 4                               # 1,360

_PV_OUT_FLOATS = 4 + 2 * A_MAX                                         # 68: [vf, vc, vs, ent, pl[32], qp[32]]
_PV_OUT_BYTES = _PV_OUT_FLOATS * 4                                     # 272 B/row
_PV_OUT_PL_OFF, _PV_OUT_QP_OFF = 4, 4 + A_MAX

_VAL_BUCKETS: Tuple[int, ...] = (16, 32, 64, 128, 256, 512)
_VAL_MAX_BUCKET = _VAL_BUCKETS[-1]
_PV_BUCKETS: Tuple[int, ...] = (1, 4, 8, 16, 32, 64, 128, 256)
_PV_MAX_BUCKET = _PV_BUCKETS[-1]


def parse_v3_model_spec(spec: str) -> Tuple[List[str], float, str]:
    """Parse 'm0.pt,m1.pt[@[L|P]<beta>]' into `(model_paths, ucb_beta, lcb_mode)`."""
    return parse_model_spec(spec)


def _align128(n: int) -> int:
    return (n + 127) // 128 * 128


def _v3_shm_layout(max_batch: int, max_pv_batch: int) -> Tuple[int, int, int, int]:
    """Return 128B-aligned offsets `(total_bytes, val_out_off, pv_in_off, pv_out_off)`."""
    val_out_off = _align128(max_batch * _ROW_BYTES)
    pv_in_off = _align128(val_out_off + max_batch * 4)
    pv_out_off = _align128(pv_in_off + max_pv_batch * _PV_ROW_BYTES)
    return _align128(pv_out_off + max_pv_batch * _PV_OUT_BYTES), val_out_off, pv_in_off, pv_out_off


def _bind_server_views(buf: memoryview, max_batch: int, max_pv_batch: int) -> Tuple[np.ndarray, ...]:
    """Bind only the 4 contiguous SHM views needed by the GPU server thread."""
    _, val_out_off, pv_in_off, pv_out_off = _v3_shm_layout(max_batch, max_pv_batch)
    return (
        np.ndarray((max_batch, _ROW_BYTES), dtype=np.uint8, buffer=buf, offset=0),
        np.ndarray((max_batch,), dtype=np.float32, buffer=buf, offset=val_out_off),
        np.ndarray((max_pv_batch, _PV_ROW_BYTES), dtype=np.uint8, buffer=buf, offset=pv_in_off),
        np.ndarray((max_pv_batch, _PV_OUT_FLOATS), dtype=np.float32, buffer=buf, offset=pv_out_off),
    )


def _bind_worker_views(buf: memoryview, max_batch: int, max_pv_batch: int) -> Dict[str, np.ndarray]:
    """Bind all zero-copy strided SHM views needed by a CPU worker proxy."""
    _, val_out_off, pv_in_off, pv_out_off = _v3_shm_layout(max_batch, max_pv_batch)
    val_u8 = np.ndarray((max_batch, _ROW_BYTES), dtype=np.uint8, buffer=buf, offset=0)
    pv_u8 = np.ndarray((max_pv_batch, _PV_ROW_BYTES), dtype=np.uint8, buffer=buf, offset=pv_in_off)
    return {
        "val_u8": val_u8,
        "val_f32": val_u8.view(np.float32)[:, :_N_FLOATS_PAD],
        "val_i32": val_u8.view(np.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS],
        "val_out": np.ndarray((max_batch,), dtype=np.float32, buffer=buf, offset=val_out_off),
        "pv_u8": pv_u8,
        "pv_state_f32": pv_u8.view(np.float32)[:, :_N_FLOATS_PAD],
        "pv_state_i32": pv_u8.view(np.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS],
        "pv_dec_ctx": np.ndarray(
            (max_pv_batch, DEC_CTX_DIM), dtype=np.float32, buffer=buf,
            offset=pv_in_off + _PV_OFF_DEC_CTX, strides=(_PV_ROW_BYTES, 4),
        ),
        "pv_act_nums": np.ndarray(
            (max_pv_batch, A_MAX, ACT_NUMS), dtype=np.float32, buffer=buf,
            offset=pv_in_off + _PV_OFF_ACT_NUMS, strides=(_PV_ROW_BYTES, ACT_NUMS * 4, 4),
        ),
        "pv_act_ints": np.ndarray(
            (max_pv_batch, A_MAX, ACT_INTS), dtype=np.int32, buffer=buf,
            offset=pv_in_off + _PV_OFF_ACT_INTS, strides=(_PV_ROW_BYTES, ACT_INTS * 4, 4),
        ),
        "pv_out": np.ndarray((max_pv_batch, _PV_OUT_FLOATS), dtype=np.float32, buffer=buf, offset=pv_out_off),
    }


def _to_np(x: Union[np.ndarray, torch.Tensor, Sequence[Any]], dtype: Any) -> np.ndarray:
    arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return np.asarray(arr, dtype=dtype)


def _pack_pv_slice_into_views(
    batch: Dict[str, Any], dec_ctxs: np.ndarray, act_ints: np.ndarray, act_nums: np.ndarray,
    s: int, e: int, views: Dict[str, np.ndarray],
) -> None:
    """Pack `[s:e]` owned-state (with fresh rich_sim) + dec_ctx + act_nums + act_ints into SHM."""
    m = e - s
    # Always pass mode=1 so rich_sim is freshly computed from sim_feats (zeros if combats=None -> zero stale data).
    _pack_slice_into_views(batch, s, e, 1, views["pv_state_f32"], views["pv_state_i32"])
    views["pv_dec_ctx"][:m] = dec_ctxs[s:e]
    views["pv_act_nums"][:m] = act_nums[s:e]
    views["pv_act_ints"][:m] = act_ints[s:e]


# ---- Post-graph FP32 GPU Reduction Helpers ----

def _safe_legal_mask(legal_ba: torch.Tensor) -> torch.Tensor:
    has_legal = legal_ba.any(dim=-1, keepdim=True)
    return torch.cat([legal_ba[:, :1] | (~has_legal), legal_ba[:, 1:]], dim=-1)


def _ensemble_policy_logits(pl_kba: torch.Tensor, legal_ba: torch.Tensor) -> torch.Tensor:
    """Average `log_softmax(policy_logits_k)` over legal actions; illegal slots stay `-1e4`."""
    safe_leg = _safe_legal_mask(legal_ba)
    masked = torch.where(safe_leg.unsqueeze(0), pl_kba, torch.full_like(pl_kba, -1e9))
    mean_log_p = F.log_softmax(masked, dim=-1).mean(dim=0)
    return torch.where(legal_ba, mean_log_p, torch.full_like(mean_log_p, _MASK_NEG))


def _policy_entropy(pl_ba: torch.Tensor, legal_ba: torch.Tensor) -> torch.Tensor:
    """Shannon entropy over legal actions in nats (0.0 on <=1 legal action; NaN-safe)."""
    safe_leg = _safe_legal_mask(legal_ba)
    log_p = F.log_softmax(torch.where(safe_leg, pl_ba, torch.full_like(pl_ba, -1e9)), dim=-1)
    p = log_p.exp()
    terms = torch.where(legal_ba, p * log_p, torch.zeros_like(p))
    return (-terms.sum(dim=-1)).clamp(min=0.0) + 0.0


def _reduce_val_logits_chunk(
    logits_kb: torch.Tensor,
    chunk_reqs: Sequence[Tuple[int, int, int, int, int, float, int]],
    scratch_gpu: torch.Tensor,
) -> torch.Tensor:
    """Reduce `(K, B)` FP32 value logits supporting prob-LCB, logit-LCB, and Thompson per-request."""
    K, total_n = int(logits_kb.shape[0]), int(logits_kb.shape[1])
    if K == 1:
        return torch.sigmoid(logits_kb[0])
    _, _, _, midx0, lcb0, beta0, _ = chunk_reqs[0]
    if all(r[3] == midx0 and r[4] == lcb0 and r[5] == beta0 for r in chunk_reqs):
        return reduce_logits_gpu(logits_kb, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)
    if all(0 <= r[3] < K for r in chunk_reqs):
        row_midx = torch.empty((total_n,), dtype=torch.long, device=logits_kb.device)
        off = 0
        for _, _, n, midx, _, _, _ in chunk_reqs:
            row_midx[off : off + n] = midx
            off += n
        return torch.sigmoid(logits_kb[row_midx, torch.arange(total_n, device=logits_kb.device)])

    probs = mu_p = sd_p = mu_z = sd_z = None
    dst, off = scratch_gpu[:total_n], 0
    for _, _, n, midx, lcb_i, beta, _ in chunk_reqs:
        sl = slice(off, off + n)
        if 0 <= midx < K:
            probs = torch.sigmoid(logits_kb) if probs is None else probs
            dst[sl] = probs[midx, sl]
        elif lcb_i == _LCB_LOGIT:
            mu_z = logits_kb.mean(dim=0) if mu_z is None else mu_z
            if beta != 0.0:
                sd_z = logits_kb.std(dim=0, unbiased=False) if sd_z is None else sd_z
                dst[sl] = torch.sigmoid(mu_z[sl] + float(beta) * sd_z[sl])
            else:
                dst[sl] = torch.sigmoid(mu_z[sl])
        else:
            probs = torch.sigmoid(logits_kb) if probs is None else probs
            mu_p = probs.mean(dim=0) if mu_p is None else mu_p
            if beta != 0.0:
                sd_p = probs.std(dim=0, unbiased=False) if sd_p is None else sd_p
                dst[sl] = (mu_p[sl] + float(beta) * sd_p[sl]).clamp(1e-4, 1.0 - 1e-4)
            else:
                dst[sl] = mu_p[sl]
        off += n
    return dst


def _reduce_pv_chunk_gpu(
    vf_z_kb: torch.Tensor, vc_z_kb: torch.Tensor, vs_z_kb: torch.Tensor,
    pl_kba: torch.Tensor, qp_kba: torch.Tensor, legal_ba: torch.Tensor,
    chunk_reqs: Sequence[Tuple[int, int, int, int, int, float, int]],
    out_pv_gpu: torch.Tensor, val_scratch_gpu: torch.Tensor,
) -> torch.Tensor:
    """Pack FP32 reduced Mode-2 outputs into `(total_n, 68)` `[vf, vc, vs, ent, pl[32], qp[32]]`."""
    K, total_n = int(vf_z_kb.shape[0]), int(vf_z_kb.shape[1])
    dst = out_pv_gpu[:total_n]

    if K == 1:
        dst[:, 0], dst[:, 1], dst[:, 2] = torch.sigmoid(vf_z_kb[0]), torch.sigmoid(vc_z_kb[0]), torch.sigmoid(vs_z_kb[0])
        pl = pl_kba[0]
        dst[:, 3] = _policy_entropy(pl, legal_ba)
        dst[:, _PV_OUT_PL_OFF:_PV_OUT_QP_OFF], dst[:, _PV_OUT_QP_OFF:_PV_OUT_FLOATS] = pl, qp_kba[0]
        return dst

    _, _, _, midx0, lcb0, beta0, _ = chunk_reqs[0]
    if all(r[3] == midx0 and r[4] == lcb0 and r[5] == beta0 for r in chunk_reqs):
        dst[:, 0] = reduce_logits_gpu(vf_z_kb, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)
        dst[:, 1] = reduce_logits_gpu(vc_z_kb, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)
        dst[:, 2] = reduce_logits_gpu(vs_z_kb, model_idx=midx0, ucb_beta=beta0, lcb_mode=lcb0)
        pl, qp = (pl_kba[midx0], qp_kba[midx0]) if 0 <= midx0 < K else (_ensemble_policy_logits(pl_kba, legal_ba), qp_kba.mean(dim=0))
        dst[:, 3] = _policy_entropy(pl, legal_ba)
        dst[:, _PV_OUT_PL_OFF:_PV_OUT_QP_OFF], dst[:, _PV_OUT_QP_OFF:_PV_OUT_FLOATS] = pl, qp
        return dst

    dst[:, 0] = _reduce_val_logits_chunk(vf_z_kb, chunk_reqs, val_scratch_gpu)
    dst[:, 1] = _reduce_val_logits_chunk(vc_z_kb, chunk_reqs, val_scratch_gpu)
    dst[:, 2] = _reduce_val_logits_chunk(vs_z_kb, chunk_reqs, val_scratch_gpu)
    ens_pl: Optional[torch.Tensor] = None
    ens_qp: Optional[torch.Tensor] = None
    off = 0
    for _, _, n, midx, _, _, _ in chunk_reqs:
        sl = slice(off, off + n)
        if 0 <= midx < K:
            dst[sl, _PV_OUT_PL_OFF:_PV_OUT_QP_OFF] = pl_kba[midx, sl]
            dst[sl, _PV_OUT_QP_OFF:_PV_OUT_FLOATS] = qp_kba[midx, sl]
        else:
            if ens_pl is None:
                ens_pl, ens_qp = _ensemble_policy_logits(pl_kba, legal_ba), qp_kba.mean(dim=0)
            dst[sl, _PV_OUT_PL_OFF:_PV_OUT_QP_OFF] = ens_pl[sl]
            dst[sl, _PV_OUT_QP_OFF:_PV_OUT_FLOATS] = ens_qp[sl]  # type: ignore[index]
        off += n
    dst[:, 3] = _policy_entropy(dst[:, _PV_OUT_PL_OFF:_PV_OUT_QP_OFF], legal_ba)
    return dst


# ---- Fused Batched K-Model Policy-Value Runner (CUDA-Graph Capturable, Zero Sync) ----

def _stack_lin_nobias(linears: Sequence[nn.Linear], dev: torch.device, dt: torch.dtype) -> torch.Tensor:
    return torch.stack([l.weight.detach().t() for l in linears], dim=0).to(dev, dtype=dt).contiguous()


class _FusedHomogeneousPVEnsemble(_FusedHomogeneousEnsemble):
    """Extends V2 `_FusedHomogeneousEnsemble` with fused K-model Dual-Attention policy decoder."""

    def __init__(self, models_list: Sequence[BalatroPolicyValueNet], dev: torch.device, dtype: torch.dtype) -> None:
        super().__init__([m.value_net for m in models_list], dev, dtype)
        K, D, m0 = self.K, self.d_model, models_list[0]
        self.num_pol_layers = int(m0.num_pol_layers)
        self.act_in_dim = int(m0.act_proj[0].in_features)

        with torch.no_grad():
            self.register_buffer("inv_tpol", torch.stack([1.0 / m.temp_pol.float().clamp(min=1e-3) for m in models_list]).to(dev).view(K, 1, 1))
            self.register_buffer("jsem_tbl", m0.joker_sem_table.detach().to(dev, dtype=dtype).contiguous())

            def _se(getter: Any) -> torch.Tensor:
                w = torch.stack([getter(m).weight.detach().float() for m in models_list], 0).to(dev)
                return w.to(dtype).permute(1, 0, 2).contiguous().view(w.shape[1], K * w.shape[2])

            for bn, getter in (
                ("at_w", lambda m: m.act_type_emb), ("av_w", lambda m: m.voucher_emb),
                ("ab_w", lambda m: m.booster_emb), ("atg_w", lambda m: m.tag_emb),
                ("aenh_w", lambda m: m.card_enh_emb), ("aseal_w", lambda m: m.card_seal_emb),
                ("asuit_w", lambda m: m.card_suit_emb),
            ):
                self.register_buffer(bn, _se(getter))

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

            for pfx, fn in (("act_in", lambda m: m.act_in_norm), ("pol", lambda m: m.pol_norm)):
                nw, nb = _stack_ln([fn(m) for m in models_list], dev, dtype)
                self.register_buffer(f"{pfx}_nw", nw.view(K, 1, 1, D).contiguous())
                self.register_buffer(f"{pfx}_nb", nb.view(K, 1, 1, D).contiguous())

            for pi in range(self.num_pol_layers):
                lyrs = [m.pol_layers[pi] for m in models_list]
                cqW, cqb = _fold_ln_lin([l.norm_cross for l in lyrs], [l.cross_q for l in lyrs], dev, dtype)
                ckvW, ckvb = _fold_ln_lin([l.norm_mem for l in lyrs], [l.cross_kv for l in lyrs], dev, dtype)
                sqkvW, sqkvb = _fold_ln_lin([l.norm_self for l in lyrs], [l.self_qkv for l in lyrs], dev, dtype)
                ff1W, ff1b = _fold_ln_lin([l.norm_ffn for l in lyrs], [l.ff1 for l in lyrs], dev, dtype)
                gc = torch.stack([torch.sigmoid(l.gate_cross.detach().float()) for l in lyrs], 0).to(dev, dtype=dtype)
                gs = torch.stack([torch.sigmoid(l.gate_self.detach().float()) for l in lyrs], 0).to(dev, dtype=dtype)
                gf = torch.stack([torch.sigmoid(l.gate_ffn.detach().float()) for l in lyrs], 0).to(dev, dtype=dtype)
                coW, cob = _stack_lin([l.cross_out for l in lyrs], dev, dtype)
                soW, sob = _stack_lin([l.self_out for l in lyrs], dev, dtype)
                ff2W, ff2b = _stack_lin([l.ff2 for l in lyrs], dev, dtype)
                for sfx, t in (
                    ("cq_W", cqW), ("cq_b", cqb), ("ckv_W", ckvW), ("ckv_b", ckvb),
                    ("co_W", (coW * gc.unsqueeze(1)).contiguous()), ("co_b", (cob * gc.unsqueeze(1)).contiguous()),
                    ("sqkv_W", sqkvW), ("sqkv_b", sqkvb),
                    ("so_W", (soW * gs.unsqueeze(1)).contiguous()), ("so_b", (sob * gs.unsqueeze(1)).contiguous()),
                    ("ff1_W", ff1W), ("ff1_b", ff1b),
                    ("ff2_W", (ff2W * gf.unsqueeze(1)).contiguous()), ("ff2_b", (ff2b * gf.unsqueeze(1)).contiguous()),
                ):
                    self.register_buffer(f"p{pi}_{sfx}", t)

            for name, fn in (
                ("ah0", lambda m: m.act_head[0]), ("ah2", lambda m: m.act_head[2]),
                ("vs0", lambda m: m.v_shop_head[0]), ("vs2", lambda m: m.v_shop_head[2]),
            ):
                W, b = _stack_lin([fn(m) for m in models_list], dev, dtype)
                self.register_buffer(f"{name}_W", W)
                self.register_buffer(f"{name}_b", b)

            if K == 1:
                for kn in list(self._buffers.keys()):
                    if kn.endswith("_W") and (kn + "t") not in self._buffers:
                        self.register_buffer(kn + "t", self._buffers[kn][0].t().contiguous())
                    elif kn.endswith("_b") and (kn + "1") not in self._buffers:
                        self.register_buffer(kn + "1", self._buffers[kn].view(-1).contiguous())

    def _lin_nb(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.linear(x, getattr(self, name + "_Wt")) if self.K == 1 else torch.bmm(x, getattr(self, name + "_W"))

    def _extract_der(self, f_all: torch.Tensor) -> torch.Tensor:
        if self.film_version == 5:
            return torch.cat([
                f_all[:, _OFF_DER : _OFF_DER + 11], f_all[:, _OFF_DER + 32 : _OFF_DER + 33],
                f_all[:, _OFF_DER + 12 : _OFF_DER + 13], f_all[:, _OFF_DER + 25 : _OFF_DER + 32],
                f_all[:, _OFF_DER + 23 : _OFF_DER + 24], f_all[:, _OFF_DER + 33 : _OFF_DER + 36],
            ], dim=-1)
        if self.film_version == 4:
            return torch.cat([f_all[:, _OFF_DER : _OFF_DER + 13], f_all[:, _OFF_DER + 25 : _OFF_DER + 32]], dim=-1)
        if self.film_version == 3:
            return f_all[:, _OFF_DER : _OFF_DER + 20]
        if self.film_version == 2:
            return torch.cat([
                f_all[:, _OFF_DER : _OFF_DER + 11], f_all[:, _OFF_DER + 20 : _OFF_DER + 21],
                f_all[:, _OFF_DER + 12 : _OFF_DER + 13], f_all[:, _OFF_DER + 21 : _OFF_DER + 25],
                f_all[:, _OFF_DER + 15 : _OFF_DER + 16],
            ], dim=-1)
        return f_all[:, _OFF_DER : _OFF_DER + 13]

    def _cond_logits(self, cls: torch.Tensor, f_all: torch.Tensor, sf: torch.Tensor, rs: torch.Tensor) -> torch.Tensor:
        """Compute temperature-scaled FP32 conditional win logits `(K, B)`."""
        if self.film_version >= 5:
            spr_n, spr_b, can_rr = sf[:, 3] - sf[:, 2], sf[:, 5] - sf[:, 4], rs[:, 12]
            rs_in = torch.stack([
                0.5 * (sf[:, 0] + sf[:, 1]), rs[:, 15], 0.5 * (sf[:, 2] + sf[:, 4]), sf[:, 4] - sf[:, 2],
                0.5 * (spr_n + spr_b), spr_b - spr_n, sf[:, 6], (-rs[:, 10]).clamp(min=0.0), rs[:, 16],
                sf[:, 8], can_rr, rs[:, 13], sf[:, 9] * can_rr,
                (2.0 * f_all[:, _OFF_GF + 20] + f_all[:, _OFF_GF + 21]) * 0.5,
            ], dim=-1)
            sim_h, rs_film = F.gelu(self._lin_shared(rs_in[:, :SIM_DIM], "sim0")), rs_in
        else:
            sim_h, rs_film = F.gelu(self._lin_shared(sf, "sim0")), rs
        if self.sim_film:
            gamma, beta = self._lin(F.gelu(self._lin_shared(rs_film, "film0")), "film2").chunk(2, dim=-1)
            h = cls * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        else:
            h = cls
        return self._lin(F.gelu(self._lin(torch.cat([h, sim_h], dim=-1), "full0")), "full2").squeeze(-1).float() * self.inv_tfull

    def _encode_all_tokens(self, f_all: torch.Tensor, i_all: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Encode full `L=28` state tokens (matching `BalatroPolicyValueNet._encode_state_tokens`)."""
        K, B, D = self.K, f_all.shape[0], self.d_model
        gf, sf, ov = f_all[:, _OFF_GF:_OFF_SF], f_all[:, _OFF_SF:_OFF_OV], f_all[:, _OFF_OV:_OFF_HF]
        hf = f_all[:, _OFF_HF:_OFF_JN].view(B, NUM_HANDS, 6)
        jn = f_all[:, _OFF_JN:_OFF_JS].view(B, MAX_JOKERS, 8)
        js = f_all[:, _OFF_JS:_OFF_CN].view(B, MAX_JOKERS, JOKER_SEM_DIM)
        cn = f_all[:, _OFF_CN:_OFF_DER].view(B, MAX_CONSUMABLES, 4)
        rs = f_all[:, _OFF_RS : _OFF_RS + SIM_DIM + (7 if self.film_version >= 4 else 6)]
        m32 = f_all[:, _OFF_M32 : _OFF_M32 + _MASK_PAD]
        bid, ji, jc, ci = i_all[:, _I_BOSS], i_all[:, _I_JID:_I_JCAT], i_all[:, _I_JCAT:_I_CID].view(B, MAX_JOKERS, 4), i_all[:, _I_CID:_N_INTS]

        g_tok = (F.layer_norm(self._lin_shared(gf, "global"), (D,)) * self.global_lnw + self.global_lnb).unsqueeze(2)
        b_tok = self._ek(bid, self.boss_w, D).unsqueeze(2)
        v_tok = (F.layer_norm(self._lin_shared(ov, "voucher"), (D,)) * self.voucher_lnw + self.voucher_lnb).unsqueeze(2)
        h_lin = (
            F.linear(hf, self.hand_Wt, self.hand_b1).unsqueeze(0) if K == 1
            else (torch.matmul(hf.unsqueeze(0), self.hand_W.unsqueeze(1)) + self.hand_b.unsqueeze(1))
        )
        h_tok = F.layer_norm(h_lin, (D,)) * self.hand_lnw + self.hand_pos
        j_in = torch.cat([
            self._ek(ji, self.jid_w, 32), self._ek(jc[..., 0], self.jed_w, 16), self._ek(jc[..., 1], self.jrar_w, 16),
            self._ek(jc[..., 2], self.jstk_w, 16), self._ek(jc[..., 3], self.jvis_w, 8),
            jn.unsqueeze(0).expand(K, -1, -1, -1), js.unsqueeze(0).expand(K, -1, -1, -1),
        ], dim=-1).reshape(K, B * MAX_JOKERS, self.j_in_dim)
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
                pj, jf_t = F.linear(jf, self.pair_Wt).view(B, MAX_JOKERS, nh, 23).transpose(1, 2), jf.unsqueeze(1).transpose(-1, -2)
            else:
                pj = torch.matmul(jf.reshape(B * MAX_JOKERS, 23), self.pair_W).view(K * B, MAX_JOKERS, nh, 23).transpose(1, 2)
                jf_t = jf.unsqueeze(0).expand(K, B, MAX_JOKERS, 23).reshape(K * B, 1, MAX_JOKERS, 23).transpose(-1, -2)
            full_m_pad = m32.unsqueeze(0).expand(K, B, _MASK_PAD).reshape(K * B, 1, 1, _MASK_PAD).expand(K * B, nh, L, _MASK_PAD).clone()
            full_m_pad[:, :, 16:24, 16:24] = full_m_pad[:, :, 16:24, 16:24] + 2.0 * torch.tanh(torch.matmul(pj, jf_t))
            attn_mask_full = full_m_pad[..., :L]
        else:
            attn_mask_full = cls_mask

        # Last layer uses `cls_mask` (no pair_bias) over all L=28 tokens, matching GatedTransformerEncoder.
        for li in range(self.num_layers):
            am = cls_mask if li == self.num_layers - 1 else attn_mask_full
            qkv = self._lin(F.layer_norm(x, (D,)).reshape(K, B * L, D), f"l{li}_qkv").view(K * B, L, 3, nh, hd).transpose(1, 3)
            a = F.scaled_dot_product_attention(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], attn_mask=am).transpose(1, 2).reshape(K, B * L, D)
            x = x + self._lin(a, f"l{li}_op").view(K, B, L, D)
            x = x + self._lin(self._ff_act(self._lin(F.layer_norm(x, (D,)).reshape(K, B * L, D), f"l{li}_ff1")), f"l{li}_ff2").view(K, B, L, D)

        h_raw = F.layer_norm(x, (D,)) * self.enc_nw.unsqueeze(2) + self.enc_nb.unsqueeze(2)
        cls = h_raw[:, :, 0, :]
        if self.use_derived:
            cls = cls + F.layer_norm(self._lin_shared(self._extract_der(f_all), "der"), (D,)) * self.der_lnw + self.der_lnb
        return cls, h_raw, sf, rs, m32

    @staticmethod
    def _gather_with_zero_k(tokens_kbnd: torch.Tensor, idx_ba: torch.Tensor) -> torch.Tensor:
        K, B, N, D = tokens_kbnd.shape
        table = torch.cat([torch.zeros((K, B, 1, D), dtype=tokens_kbnd.dtype, device=tokens_kbnd.device), tokens_kbnd], dim=2)
        return torch.gather(table, 2, idx_ba.long().clamp(0, N).view(1, B, idx_ba.shape[1], 1).expand(K, B, idx_ba.shape[1], D))

    def forward_pv(
        self, f_all: torch.Tensor, i_all: torch.Tensor, dec_ctx: torch.Tensor, act_nums: torch.Tensor,
        act_ints: torch.Tensor, legal_mask: torch.Tensor, visible_mask: torch.Tensor, safe_vis: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return FP32 `(v_fast_z, v_cond_z, v_shop_z, policy_logits, q_prior)` for all K models."""
        K, B, D, nh, hd, A = self.K, f_all.shape[0], self.d_model, self.nhead, self.head_dim, A_MAX
        cls, h_raw, sf, rs, m32 = self._encode_all_tokens(f_all, i_all)
        ctx_tok = (F.layer_norm(self._lin_shared(dec_ctx, "ctx"), (D,)) * self.ctx_lnw + self.ctx_lnb).unsqueeze(2)
        mem = torch.cat([cls.unsqueeze(2), ctx_tok, h_raw[:, :, 1:, :]], dim=2)  # (K, B, 29, D)
        M = mem.shape[2]

        # Stride-32 aligned additive masks (0.0 valid, -1e4 padded) for zero-copy CUTLASS FMHA.
        z2 = torch.zeros((B, 2), dtype=self.dtype, device=f_all.device)
        z3 = torch.zeros((B, 3), dtype=self.dtype, device=f_all.device)
        c_mask = torch.cat([z2, m32[:, 1:NUM_STATE_TOKENS], z3], dim=1).unsqueeze(0).expand(K, B, 32).reshape(K * B, 1, 1, 32)[..., :M]
        s_mask = ((~safe_vis).to(self.dtype) * _MASK_NEG).unsqueeze(0).expand(K, B, A).reshape(K * B, 1, 1, A)

        jid = act_ints[..., 1].clamp(0, JOKER_VOCAB_SIZE - 1)
        act_in = torch.cat([
            self._ek(act_ints[..., 0].clamp(0, N_ACT_TYPES - 1), self.at_w, 24),
            self._ek(jid, self.jid_w, 32),
            F.embedding(jid, self.jsem_tbl).unsqueeze(0).expand(K, -1, -1, -1),
            self._ek(act_ints[..., 2].clamp(0, 4), self.jed_w, 16),
            self._ek(act_ints[..., 3].clamp(0, 4), self.jrar_w, 16),
            self._ek(act_ints[..., 4].clamp(0, 15), self.jstk_w, 16),
            self._ek(act_ints[..., 5].clamp(0, CONS_VOCAB_SIZE - 1), self.cid_w, 32),
            self._ek(act_ints[..., 6].clamp(0, N_VOUCHERS - 1), self.av_w, 24),
            self._ek(act_ints[..., 7].clamp(0, N_BOOSTER_KINDS - 1), self.ab_w, 16),
            self._ek(act_ints[..., 8].clamp(0, N_TAGS - 1), self.atg_w, 24),
            self._ek(act_ints[..., 9].clamp(0, N_ENH - 1), self.aenh_w, 8),
            self._ek(act_ints[..., 10].clamp(0, N_SEAL - 1), self.aseal_w, 8),
            self._ek(act_ints[..., 11].clamp(0, N_SUIT - 1), self.asuit_w, 8),
            act_nums.unsqueeze(0).expand(K, -1, -1, -1),
        ], dim=-1).reshape(K, B * A, self.act_in_dim)
        a_base = F.layer_norm(self._lin(act_in, "act").view(K, B, A, D), (D,)) * self.act_lnw + self.act_lnb

        j_clean = h_raw[:, :, 16:24, :] * (m32[:, 16:24] > -1.0).to(self.dtype).view(1, B, MAX_JOKERS, 1)
        c_clean = h_raw[:, :, 24:28, :] * (m32[:, 24:28] > -1.0).to(self.dtype).view(1, B, MAX_CONSUMABLES, 1)
        v_h = self._gather_with_zero_k(j_clean, act_ints[..., 12]).reshape(K, B * A, D)
        c_h = self._gather_with_zero_k(c_clean, act_ints[..., 13]).reshape(K, B * A, D)
        h_h = self._gather_with_zero_k(h_raw[:, :, 4:16, :], act_ints[..., 14]).reshape(K, B * A, D)
        a = F.layer_norm(
            a_base + (self._lin_nb(v_h, "wvic") + self._lin_nb(c_h, "whc") + self._lin_nb(h_h, "whd")).view(K, B, A, D),
            (D,),
        ) * self.act_in_nw + self.act_in_nb

        nm = F.layer_norm(mem, (D,)).reshape(K, B * M, D)
        for pi in range(self.num_pol_layers):
            q = self._lin(F.layer_norm(a, (D,)).reshape(K, B * A, D), f"p{pi}_cq").view(K * B, A, nh, hd).transpose(1, 2)
            kv = self._lin(nm, f"p{pi}_ckv").view(K * B, M, 2, nh, hd).transpose(1, 3)
            co = F.scaled_dot_product_attention(q, kv[:, :, 0], kv[:, :, 1], attn_mask=c_mask).transpose(1, 2).reshape(K, B * A, D)
            a = a + self._lin(co, f"p{pi}_co").view(K, B, A, D)

            sqkv = self._lin(F.layer_norm(a, (D,)).reshape(K, B * A, D), f"p{pi}_sqkv").view(K * B, A, 3, nh, hd).transpose(1, 3)
            so = F.scaled_dot_product_attention(sqkv[:, :, 0], sqkv[:, :, 1], sqkv[:, :, 2], attn_mask=s_mask).transpose(1, 2).reshape(K, B * A, D)
            a = a + self._lin(so, f"p{pi}_so").view(K, B, A, D)

            fh = self._ff_act(self._lin(F.layer_norm(a, (D,)).reshape(K, B * A, D), f"p{pi}_ff1"))
            a = a + self._lin(fh, f"p{pi}_ff2").view(K, B, A, D)

        a_out = F.layer_norm(a, (D,)) * self.pol_nw + self.pol_nb
        act_raw = self._lin(F.gelu(self._lin(a_out.reshape(K, B * A, D), "ah0")), "ah2").view(K, B, A, 2)
        policy_logits = torch.where(
            legal_mask.unsqueeze(0), act_raw[..., 0].float() * self.inv_tpol, torch.full_like(act_raw[..., 0].float(), _MASK_NEG)
        )
        q_prior = torch.sigmoid(act_raw[..., 1].float())

        vis_f = visible_mask.to(self.dtype).view(1, B, A, 1)
        a_pool = (a_out * vis_f).sum(dim=2) / vis_f.sum(dim=2).clamp(min=1.0)
        v_fast_raw = self._lin(F.gelu(self._lin(cls, "fast0")), "fast2").squeeze(-1).float()
        v_shop_res = self._lin(F.gelu(self._lin(torch.cat([cls, a_pool], dim=-1), "vs0")), "vs2").squeeze(-1).float()
        return v_fast_raw * self.inv_tf, self._cond_logits(cls, f_all, sf, rs), (v_fast_raw + v_shop_res) * self.inv_tf, policy_logits, q_prior


class _MultiArchPVRunner(nn.Module):
    """Groups 1+ homogeneous `BalatroPolicyValueNet` architectures into 1 CUDA-Graphable runner."""

    def __init__(self, models_list: Sequence[BalatroPolicyValueNet], dev: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.K, self.dtype = len(models_list), dtype
        by_sig: Dict[Tuple[Any, ...], List[Tuple[int, BalatroPolicyValueNet]]] = {}
        for idx, m in enumerate(models_list):
            vn = m.value_net
            ud = bool(getattr(vn, "use_derived", bool(vn.sim_film)))
            sig = (
                int(vn.d_model), int(vn.nhead), int(vn.dim_ff), int(vn.num_layers), bool(vn.sim_film),
                ud, int(getattr(vn, "film_version", 1)) if ud else 1, bool(getattr(vn, "equivariant", False)),
                bool(getattr(vn, "pair_bias", False)), bool(getattr(vn, "swiglu", False)),
                int(m.num_pol_layers), int(m.act_head[0].out_features), int(m.v_shop_head[0].out_features),
            )
            by_sig.setdefault(sig, []).append((idx, m))

        self.groups, order = nn.ModuleList(), []
        for items in by_sig.values():
            self.groups.append(_FusedHomogeneousPVEnsemble([m for _, m in items], dev, dtype))
            order.extend(i for i, _ in items)
        self._identity_order = order == list(range(self.K))
        if not self._identity_order:
            inv = [0] * self.K
            for pos, orig_idx in enumerate(order):
                inv[orig_idx] = pos
            self.register_buffer("_inv_perm", torch.tensor(inv, dtype=torch.long, device=dev))

    def _reorder(self, t: torch.Tensor) -> torch.Tensor:
        return t if self._identity_order else t.index_select(0, self._inv_perm)

    def forward_val_packed(self, u8_rows: torch.Tensor, mode: int) -> torch.Tensor:
        """Mode 0/1: unpack `(B, 2304)` -> temperature-scaled FP32 logits `(K, B)`."""
        f_all = u8_rows.view(torch.float32)[:, :_N_FLOATS].to(self.dtype)
        i_all = u8_rows.view(torch.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS]
        if len(self.groups) == 1:
            return self.groups[0].forward_mode(f_all, i_all, mode)
        return self._reorder(torch.cat([g.forward_mode(f_all, i_all, mode) for g in self.groups], dim=0))

    def forward_pv_packed(self, u8_rows: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Mode 2: unpack `(B, 7552)` -> FP32 `(v_fast_z, v_cond_z, v_shop_z, pl, qp, legal_mask)`."""
        B, f32_rows, i32_rows = u8_rows.shape[0], u8_rows.view(torch.float32), u8_rows.view(torch.int32)
        f_all = f32_rows[:, :_N_FLOATS].to(self.dtype)
        i_all = i32_rows[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS]
        dec_ctx = f32_rows[:, _PV_F32_DEC_CTX : _PV_F32_DEC_CTX + DEC_CTX_DIM].to(self.dtype)
        act_nums = f32_rows[:, _PV_F32_ACT_NUMS : _PV_F32_ACT_NUMS + A_MAX * ACT_NUMS].to(self.dtype).view(B, A_MAX, ACT_NUMS)
        act_ints = i32_rows[:, _PV_I32_ACT_INTS : _PV_I32_ACT_INTS + A_MAX * ACT_INTS].reshape(B, A_MAX, ACT_INTS)

        flags = act_ints[..., 15]
        legal_mask = (flags & 1) != 0
        visible_mask = ((flags & 2) != 0) | legal_mask
        safe_vis = torch.cat([visible_mask[:, :1] | (~visible_mask.any(dim=1, keepdim=True)), visible_mask[:, 1:]], dim=1)

        if len(self.groups) == 1:
            return (*self.groups[0].forward_pv(f_all, i_all, dec_ctx, act_nums, act_ints, legal_mask, visible_mask, safe_vis), legal_mask)
        outs = [g.forward_pv(f_all, i_all, dec_ctx, act_nums, act_ints, legal_mask, visible_mask, safe_vis) for g in self.groups]
        return (*(self._reorder(torch.cat([o[j] for o in outs], dim=0)) for j in range(5)), legal_mask)


# ---- Zero-CUDA Worker Proxy (Duck-types ALL V2 ValueModel + V3 PolicyValueNet methods!) ----

class GPUWorkerProxyPolicyValueModel:
    """Drop-in V2+V3 Policy-Value proxy inside a CPU worker process (zero torch CUDA in worker!)."""

    def __init__(
        self, shm_name: str, conn: Connection, max_batch: int = 512, max_pv_batch: int = 64,
        model_idx: int = -1, ucb_beta: float = 0.0, lcb_mode: str = "prob",
    ) -> None:
        self._shm: Optional[SharedMemory] = SharedMemory(name=shm_name)
        self._conn, self._max_batch, self._max_pv_batch = conn, int(max_batch), int(max_pv_batch)
        self._views: Optional[Dict[str, np.ndarray]] = _bind_worker_views(self._shm.buf, self._max_batch, self._max_pv_batch)
        self.model_idx = int(model_idx)
        self.ucb_beta = float(ucb_beta)
        self.lcb_mode = "logit" if parse_lcb_mode(lcb_mode) == _LCB_LOGIT else "prob"

    def __enter__(self) -> "GPUWorkerProxyPolicyValueModel":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release ALL numpy SharedMemory views before closing SHM (zero BufferError!)."""
        if self._views is not None:
            self._views.clear()
            self._views = None
        if self._shm is not None:
            shm, self._shm = self._shm, None
            shm.close()

    def _call_val_batch(self, batch: Dict[str, Any], mode: int) -> np.ndarray:
        assert self._views is not None, "GPUWorkerProxyPolicyValueModel is closed"
        n = int(batch["global_feats"].shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        lcb_i = parse_lcb_mode(self.lcb_mode)
        f32_v, i32_v, out_v = self._views["val_f32"], self._views["val_i32"], self._views["val_out"]
        if n <= self._max_batch:
            _pack_slice_into_views(batch, 0, n, mode, f32_v, i32_v)
            self._conn.send_bytes(_REQ_STRUCT.pack(mode, n, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            return out_v[:n].copy()
        out = np.empty((n,), dtype=np.float32)
        for s in range(0, n, self._max_batch):
            e = min(n, s + self._max_batch)
            _pack_slice_into_views(batch, s, e, mode, f32_v, i32_v)
            self._conn.send_bytes(_REQ_STRUCT.pack(mode, e - s, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            out[s:e] = out_v[: e - s]
        return out

    def score_fast_batch(self, batch: Dict[str, Any]) -> np.ndarray:
        return self._call_val_batch(batch, MODE_FAST)

    def score_fast(self, states: Sequence[Any]) -> np.ndarray:
        return np.zeros((0,), dtype=np.float32) if not states else self._call_val_batch(encode_owned_states_batch(states), MODE_FAST)

    def score_full(self, pairs: Sequence[Tuple[Any, Any]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        return self._call_val_batch(encode_owned_states_batch([s for s, _ in pairs], [c for _, c in pairs]), MODE_FULL)

    def score_policy_and_value_raw(
        self, states: Sequence[Any], dec_ctxs: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_ints: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_nums: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        combats: Optional[Sequence[Optional[Any]]] = None,
    ) -> np.ndarray:
        """Execute Mode 2 and return packed `(B, 68)` float32 `[v_fast, v_cond, v_shop, entropy, pl[32], qp[32]]`."""
        assert self._views is not None, "GPUWorkerProxyPolicyValueModel is closed"
        n = len(states)
        if n == 0:
            return np.zeros((0, _PV_OUT_FLOATS), dtype=np.float32)

        dc_np, ai_np, an_np = _to_np(dec_ctxs, np.float32), _to_np(act_ints, np.int32), _to_np(act_nums, np.float32)
        if dc_np.shape != (n, DEC_CTX_DIM) or ai_np.shape != (n, A_MAX, ACT_INTS) or an_np.shape != (n, A_MAX, ACT_NUMS):
            raise ValueError(f"Bad V3 action shapes: dc={dc_np.shape}, ai={ai_np.shape}, an={an_np.shape} for B={n}")

        batch = encode_owned_states_batch(states, combats)
        lcb_i, out_v = parse_lcb_mode(self.lcb_mode), self._views["pv_out"]
        if n <= self._max_pv_batch:
            _pack_pv_slice_into_views(batch, dc_np, ai_np, an_np, 0, n, self._views)
            self._conn.send_bytes(_REQ_STRUCT.pack(MODE_POLICY_VALUE, n, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            return out_v[:n].copy()

        out = np.empty((n, _PV_OUT_FLOATS), dtype=np.float32)
        for s in range(0, n, self._max_pv_batch):
            e = min(n, s + self._max_pv_batch)
            _pack_pv_slice_into_views(batch, dc_np, ai_np, an_np, s, e, self._views)
            self._conn.send_bytes(_REQ_STRUCT.pack(MODE_POLICY_VALUE, e - s, self.model_idx, lcb_i, self.ucb_beta))
            self._conn.recv_bytes()
            out[s:e] = out_v[: e - s]
        return out

    def score_policy_and_value(
        self, states: Sequence[Any], dec_ctxs: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_ints: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_nums: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        combats: Optional[Sequence[Optional[Any]]] = None,
    ) -> Tuple[np.ndarray, ...]:
        """Return `(policy_logits[B,32], q_prior[B,32], v_fast[B], v_shop[B][, v_cond[B]])`."""
        if not states:
            ea, ev = np.zeros((0, A_MAX), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            return (ea, ea.copy(), ev, ev.copy(), ev.copy()) if combats is not None else (ea, ea.copy(), ev, ev.copy())
        raw = self.score_policy_and_value_raw(states, dec_ctxs, act_ints, act_nums, combats=combats)
        base = (
            np.ascontiguousarray(raw[:, _PV_OUT_PL_OFF:_PV_OUT_QP_OFF], dtype=np.float32),
            np.ascontiguousarray(raw[:, _PV_OUT_QP_OFF:_PV_OUT_FLOATS], dtype=np.float32),
            np.ascontiguousarray(raw[:, 0], dtype=np.float32),
            np.ascontiguousarray(raw[:, 2], dtype=np.float32),
        )
        return (*base, np.ascontiguousarray(raw[:, 1], dtype=np.float32)) if combats is not None else base


# ---- RTX 4090 Batched 3-Mode CUDA-Graph Policy-Value Server ----

class RTX4090PolicyValueServer:
    """CUDA-Graph + Stacked K-Model + 1-DMA Pinned IPC Server supporting V2 value + V3 policy-value."""

    def __init__(
        self, ckpt_paths: Optional[Sequence[Any]] = None, n_workers: int = 1, max_batch: int = 512,
        max_pv_batch: int = 64, microbatch_ms: float = 0.35, use_bf16: Optional[bool] = None,
        device: str = "cuda:0", dtype: str = "fp16", use_cuda_graphs: bool = True,
        *, model_paths: Optional[Sequence[Any]] = None,
    ) -> None:
        if ckpt_paths is not None and model_paths is not None:
            raise ValueError("Pass only one of ckpt_paths or model_paths")
        paths = ckpt_paths if ckpt_paths is not None else model_paths
        if not paths:
            raise ValueError("RTX4090PolicyValueServer requires at least 1 checkpoint path")
        if int(n_workers) <= 0:
            raise ValueError(f"n_workers must be >= 1, got {n_workers}")
        dtype_name, torch_dtype = _resolve_server_dtype(dtype, use_bf16)

        assert torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA required for RTX4090PolicyValueServer!"
        use_tf32 = torch_dtype != torch.float32
        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        torch.backends.cudnn.allow_tf32 = use_tf32
        self.dev = torch.device(device)

        raw_models = [load_policy_value_model(str(p), device=device)[0].eval() for p in paths]
        self.n_models, self.dtype, self._dtype = len(raw_models), dtype_name, torch_dtype
        self._runner = _MultiArchPVRunner(raw_models, self.dev, self._dtype).to(self.dev).eval()
        del raw_models

        self.n_workers, self.max_batch, self.max_pv_batch = int(n_workers), int(max_batch), int(max_pv_batch)
        self.microbatch_s = min(float(microbatch_ms) * 1e-3, 0.00045) if microbatch_ms > 0.0 else 0.0
        self.use_cuda_graphs = bool(use_cuda_graphs)

        total_bytes, _, _, _ = _v3_shm_layout(self.max_batch, self.max_pv_batch)
        self._shms: List[SharedMemory] = []
        self._val_u8_views: List[np.ndarray] = []
        self._val_out_views: List[np.ndarray] = []
        self._pv_u8_views: List[np.ndarray] = []
        self._pv_out_views: List[np.ndarray] = []
        self._srv_conns: List[Connection] = []
        self.worker_endpoints: List[Tuple[str, Connection]] = []

        views: Any = None
        try:
            for _ in range(self.n_workers):
                shm = SharedMemory(create=True, size=total_bytes)
                self._shms.append(shm)
                views = _bind_server_views(shm.buf, self.max_batch, self.max_pv_batch)
                self._val_u8_views.append(views[0])
                self._val_out_views.append(views[1])
                self._pv_u8_views.append(views[2])
                self._pv_out_views.append(views[3])
                views = None
                c_srv, c_wrk = Pipe(duplex=True)
                self._srv_conns.append(c_srv)
                self.worker_endpoints.append((shm.name, c_wrk))
        except BaseException:
            views = None
            self._cleanup_ipc()
            raise

        self._stop_ev, self._ready_ev = threading.Event(), threading.Event()
        self._init_err: Optional[BaseException] = None
        self._runtime_err: Optional[BaseException] = None
        self.stats: Dict[str, Any] = {"batches": 0, "states": 0, "gpu_s": 0.0, "pv_batches": 0, "pv_states": 0, "pv_gpu_s": 0.0}
        self._thread = threading.Thread(target=self._serve_loop, name="rtx4090-pv-srv", daemon=True)

    def __enter__(self) -> "RTX4090PolicyValueServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _cleanup_ipc(self) -> None:
        self._val_u8_views.clear()
        self._val_out_views.clear()
        self._pv_u8_views.clear()
        self._pv_out_views.clear()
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
        val_u_pin = torch.zeros((_VAL_MAX_BUCKET, _ROW_BYTES), dtype=torch.uint8, pin_memory=True)
        val_u_gpu = torch.zeros((_VAL_MAX_BUCKET, _ROW_BYTES), dtype=torch.uint8, device=self.dev)
        val_out_gpu = torch.empty((_VAL_MAX_BUCKET,), dtype=torch.float32, device=self.dev)
        val_out_pin = torch.empty((_VAL_MAX_BUCKET,), dtype=torch.float32, pin_memory=True)

        pv_u_pin = torch.zeros((_PV_MAX_BUCKET, _PV_ROW_BYTES), dtype=torch.uint8, pin_memory=True)
        pv_u_gpu = torch.zeros((_PV_MAX_BUCKET, _PV_ROW_BYTES), dtype=torch.uint8, device=self.dev)
        pv_u_gpu.view(torch.int32)[:, _PV_I32_ACT_INTS + 15] = 3  # valid visible+legal slot 0 for capture
        pv_out_gpu = torch.empty((_PV_MAX_BUCKET, _PV_OUT_FLOATS), dtype=torch.float32, device=self.dev)
        pv_out_pin = torch.empty((_PV_MAX_BUCKET, _PV_OUT_FLOATS), dtype=torch.float32, pin_memory=True)

        val_graphs: Dict[Tuple[int, int], Tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        pv_graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, Tuple[torch.Tensor, ...]]] = {}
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
                for bcap in _PV_BUCKETS:
                    for _ in range(2):
                        _ = self._runner.forward_pv_packed(pv_u_gpu[:bcap])
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        res_pv = self._runner.forward_pv_packed(pv_u_gpu[:bcap])
                    pv_graphs[bcap] = (g, res_pv)
            torch.cuda.current_stream(self.dev).wait_stream(s_cap)
            torch.cuda.synchronize(self.dev)
        else:
            with torch.inference_mode():
                _ = self._runner.forward_val_packed(val_u_gpu[:16], MODE_FAST)
                _ = self._runner.forward_val_packed(val_u_gpu[:16], MODE_FULL)
                _ = self._runner.forward_pv_packed(pv_u_gpu[:4])
            torch.cuda.synchronize(self.dev)

        return {
            "val_u_pin": val_u_pin, "val_u_np": val_u_pin.numpy(), "val_u_gpu": val_u_gpu,
            "val_out_gpu": val_out_gpu, "val_out_pin": val_out_pin, "val_out_np": val_out_pin.numpy(),
            "pv_u_pin": pv_u_pin, "pv_u_np": pv_u_pin.numpy(), "pv_u_gpu": pv_u_gpu,
            "pv_out_gpu": pv_out_gpu, "pv_out_pin": pv_out_pin, "pv_out_np": pv_out_pin.numpy(),
            "val_graphs": val_graphs, "pv_graphs": pv_graphs,
        }

    def _run_val_chunk(self, chunk_reqs: List[Tuple[int, int, int, int, int, float, int]], mode: int, bufs: Dict[str, Any]) -> None:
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
            reduced = _reduce_val_logits_chunk(logits_kb, chunk_reqs, bufs["val_out_gpu"])
            bufs["val_out_pin"][:total_n].copy_(reduced, non_blocking=False)

        off, val_out_np = 0, bufs["val_out_np"]
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            self._val_out_views[wid][src_off : src_off + n] = val_out_np[off : off + n]
            off += n
        self.stats["batches"] += 1
        self.stats["states"] += total_n
        self.stats["gpu_s"] += time.perf_counter() - t0

    def _run_pv_chunk(self, chunk_reqs: List[Tuple[int, int, int, int, int, float, int]], bufs: Dict[str, Any]) -> None:
        t0, off = time.perf_counter(), 0
        pv_u_np, pv_u_gpu = bufs["pv_u_np"], bufs["pv_u_gpu"]
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            pv_u_np[off : off + n] = self._pv_u8_views[wid][src_off : src_off + n]
            off += n
        total_n = off

        pv_u_gpu[:total_n].copy_(bufs["pv_u_pin"][:total_n], non_blocking=True)
        with torch.inference_mode():
            pv_graphs = bufs["pv_graphs"]
            if pv_graphs and total_n <= _PV_MAX_BUCKET:
                bcap = _PV_BUCKETS[bisect.bisect_left(_PV_BUCKETS, total_n)]
                if total_n < bcap:
                    # Copy valid row 0 into unused graph slots -> 100% finite inputs, zero FP16 NaN!
                    pv_u_gpu[total_n:bcap].copy_(pv_u_gpu[0:1].expand(bcap - total_n, -1))
                g, res = pv_graphs[bcap]
                g.replay()
                vf_z, vc_z, vs_z, pl, qp, leg = (
                    res[0][:, :total_n], res[1][:, :total_n], res[2][:, :total_n],
                    res[3][:, :total_n], res[4][:, :total_n], res[5][:total_n],
                )
            else:
                vf_z, vc_z, vs_z, pl, qp, leg = self._runner.forward_pv_packed(pv_u_gpu[:total_n])
            packed = _reduce_pv_chunk_gpu(vf_z, vc_z, vs_z, pl, qp, leg, chunk_reqs, bufs["pv_out_gpu"], bufs["val_out_gpu"])
            bufs["pv_out_pin"][:total_n].copy_(packed, non_blocking=False)

        off, pv_out_np = 0, bufs["pv_out_np"]
        for wid, _, n, _, _, _, src_off in chunk_reqs:
            self._pv_out_views[wid][src_off : src_off + n] = pv_out_np[off : off + n]
            off += n
        dt = time.perf_counter() - t0
        self.stats["batches"] += 1
        self.stats["states"] += total_n
        self.stats["gpu_s"] += dt
        self.stats["pv_batches"] += 1
        self.stats["pv_states"] += total_n
        self.stats["pv_gpu_s"] += dt

    def _dispatch_mode_group(
        self, mode: int, grp: List[Tuple[int, int, int, int, int, float]], bufs: Dict[str, Any], active: List[Connection]
    ) -> None:
        max_b = _PV_MAX_BUCKET if mode == MODE_POLICY_VALUE else _VAL_MAX_BUCKET
        cur: List[Tuple[int, int, int, int, int, float, int]] = []
        cur_n = 0
        for wid, md, n, midx, lcb_i, beta in grp:
            rem_n, src_off = n, 0
            while rem_n > 0:
                space = max_b - cur_n
                if space == 0:
                    self._run_pv_chunk(cur, bufs) if mode == MODE_POLICY_VALUE else self._run_val_chunk(cur, mode, bufs)
                    cur, cur_n, space = [], 0, max_b
                take = rem_n if rem_n <= space else space
                cur.append((wid, md, take, midx, lcb_i, beta, src_off))
                cur_n += take
                src_off += take
                rem_n -= take
        if cur:
            self._run_pv_chunk(cur, bufs) if mode == MODE_POLICY_VALUE else self._run_val_chunk(cur, mode, bufs)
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
                seen_w, tot_n = set(), 0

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
                    if mode not in (MODE_FAST, MODE_FULL, MODE_POLICY_VALUE):
                        raise ValueError(f"Unsupported inference mode: {mode!r}")
                    self._dispatch_mode_group(mode, grp, bufs, active)
        except BaseException as exc:
            self._runtime_err = exc
            raise
        finally:
            for c in list(self._srv_conns):
                try:
                    c.close()
                except Exception:
                    pass
