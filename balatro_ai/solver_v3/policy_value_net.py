"""V3 Dual-Attention Policy-Value Network warm-started from V2 BalatroValueNet."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from balatro_ai.engine.cards import GameState
from balatro_ai.solver_v2.fast_sim import CombatStats
from balatro_ai.solver_v2.features import CONS_VOCAB_SIZE, FEATURE_VERSION, JOKER_VOCAB, JOKER_VOCAB_SIZE, MAX_JOKERS, encode_owned_states_batch
from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM, joker_semantic_vec
from balatro_ai.solver_v2.value_model import BalatroValueNet, _sanitize_meta

# Exact pinned V3 action-space / context dimensions (must match solver_v3/action_space.py).
A_MAX, DEC_CTX_DIM, ACT_INTS, ACT_NUMS = 32, 16, 16, 24
N_ACT_TYPES, N_VOUCHERS, N_BOOSTER_KINDS, N_TAGS = 18, 33, 6, 25
N_ENH, N_SEAL, N_SUIT = 9, 5, 5
_MASK_NEG: float = -1e4


def _build_joker_sem_table() -> torch.Tensor:
    """Build `(JOKER_VOCAB_SIZE, JOKER_SEM_DIM)` semantic lookup table (row 0 = zeros)."""
    tbl = torch.zeros((JOKER_VOCAB_SIZE, JOKER_SEM_DIM), dtype=torch.float32)
    for key, idx in JOKER_VOCAB.items():
        tbl[idx] = torch.from_numpy(np.asarray(joker_semantic_vec(key), dtype=np.float32))
    return tbl


def _gather_with_zero(tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Prepend a zero vector at index 0 and gather `(B, A, D)` from `(B, N, D)` by `idx (B, A)`."""
    B, N, D = tokens.shape
    table = torch.cat([torch.zeros((B, 1, D), dtype=tokens.dtype, device=tokens.device), tokens], dim=1)
    return torch.gather(table, 1, idx.clamp(0, N).unsqueeze(-1).expand(-1, -1, D))


def _backbone_config(vn: BalatroValueNet) -> Dict[str, Any]:
    """Extract `weights_only=True`-safe architecture config dict from a `BalatroValueNet`."""
    cfg: Dict[str, Any] = {
        "d_model": int(vn.d_model), "nhead": int(vn.nhead), "dim_ff": int(vn.dim_ff),
        "num_layers": int(vn.num_layers), "dropout": float(vn.dropout),
    }
    use_der = bool(getattr(vn, "use_derived", vn.sim_film))
    if vn.sim_film:
        cfg["sim_film"] = True
    elif use_der:
        cfg["use_derived"] = True
    if use_der and int(getattr(vn, "film_version", 1)) > 1:
        cfg["film_version"] = int(vn.film_version)
    for flag in ("equivariant", "pair_bias", "swiglu"):
        if getattr(vn, flag, False):
            cfg[flag] = True
    if float(getattr(vn, "drop_path", 0.0)) > 0.0:
        cfg["drop_path"] = float(vn.drop_path)
    return cfg


class GatedPolicyDecoderLayer(nn.Module):
    """Pre-LN Gated Dual-Attention block: State Cross-Attn (`A->M`) -> Action Self-Attn (`A<->A`) -> FFN."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.10, swiglu: bool = False) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim = int(d_model), int(nhead), int(d_model) // int(nhead)
        self.attn_drop_p, self.swiglu = float(dropout), bool(swiglu)

        self.norm_cross, self.norm_mem = nn.LayerNorm(self.d_model), nn.LayerNorm(self.d_model)
        self.cross_q, self.cross_kv, self.cross_out = (
            nn.Linear(self.d_model, self.d_model), nn.Linear(self.d_model, 2 * self.d_model), nn.Linear(self.d_model, self.d_model)
        )
        self.norm_self = nn.LayerNorm(self.d_model)
        self.self_qkv, self.self_out = nn.Linear(self.d_model, 3 * self.d_model), nn.Linear(self.d_model, self.d_model)
        self.norm_ffn = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * dim_feedforward if self.swiglu else dim_feedforward)
        self.ff2, self.drop = nn.Linear(dim_feedforward, self.d_model), nn.Dropout(dropout)
        self.gate_cross = nn.Parameter(torch.full((self.d_model,), -0.5))
        self.gate_self = nn.Parameter(torch.full((self.d_model,), -0.5))
        self.gate_ffn = nn.Parameter(torch.full((self.d_model,), -0.5))

    def forward(
        self, act: torch.Tensor, mem: torch.Tensor, mem_pad_mask: torch.Tensor, safe_vis_mask: torch.Tensor
    ) -> torch.Tensor:
        """Apply Cross-Attn, visible Self-Attn, and gated FFN (CUDA-Graph & FP16 safe)."""
        B, A, D = act.shape
        H, hd = self.nhead, self.head_dim
        dp = self.attn_drop_p if self.training else 0.0

        # 1. State Cross-Attention (A -> M) with FP16-safe -1e4 additive mask.
        q = self.cross_q(self.norm_cross(act)).view(B, A, H, hd).transpose(1, 2)
        kv = self.cross_kv(self.norm_mem(mem)).view(B, mem.shape[1], 2, H, hd).transpose(1, 3)
        c_mask = mem_pad_mask.unsqueeze(1).unsqueeze(2).to(dtype=q.dtype) * _MASK_NEG
        co = F.scaled_dot_product_attention(q, kv[:, :, 0], kv[:, :, 1], attn_mask=c_mask, dropout_p=dp)
        co = self.cross_out(co.transpose(1, 2).reshape(B, A, D))
        act = act + torch.sigmoid(self.gate_cross).to(dtype=co.dtype) * (self.drop(co) if self.training else co)

        # 2. Action Self-Attention (A <-> A) over visible actions (row-0 guarded against all-pad NaN).
        qkv = self.self_qkv(self.norm_self(act)).view(B, A, 3, H, hd).transpose(1, 3)
        s_mask = (~safe_vis_mask).unsqueeze(1).unsqueeze(2).to(dtype=qkv.dtype) * _MASK_NEG
        so = F.scaled_dot_product_attention(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], attn_mask=s_mask, dropout_p=dp)
        so = self.self_out(so.transpose(1, 2).reshape(B, A, D))
        act = act + torch.sigmoid(self.gate_self).to(dtype=so.dtype) * (self.drop(so) if self.training else so)

        # 3. Gated FFN (SwiGLU if backbone uses SwiGLU, else GELU).
        fh = self.ff1(self.norm_ffn(act))
        if self.swiglu:
            g, u = fh.chunk(2, dim=-1)
            fh = F.silu(g) * u
        else:
            fh = F.gelu(fh)
        fo = self.ff2(fh)
        return act + torch.sigmoid(self.gate_ffn).to(dtype=fo.dtype) * (self.drop(fo) if self.training else fo)


class BalatroPolicyValueNet(nn.Module):
    """V3 Policy-Value Network wrapping a pretrained V2 `BalatroValueNet` backbone."""

    def __init__(self, value_net: BalatroValueNet, num_pol_layers: int = 2, pol_dropout: float = 0.10) -> None:
        super().__init__()
        self.value_net = value_net
        self.d_model, self.nhead = int(value_net.d_model), int(value_net.nhead)
        self.num_pol_layers, self.pol_dropout = int(num_pol_layers), float(pol_dropout)

        D = self.d_model
        self.register_buffer("joker_sem_table", _build_joker_sem_table(), persistent=False)
        self.register_buffer("temp_pol", torch.tensor(1.0, dtype=torch.float32))

        self.ctx_proj = nn.Sequential(nn.Linear(DEC_CTX_DIM, D), nn.LayerNorm(D))
        self.act_type_emb, self.voucher_emb = nn.Embedding(N_ACT_TYPES, 24), nn.Embedding(N_VOUCHERS, 24)
        self.booster_emb, self.tag_emb = nn.Embedding(N_BOOSTER_KINDS, 16), nn.Embedding(N_TAGS, 24)
        self.card_enh_emb, self.card_seal_emb, self.card_suit_emb = nn.Embedding(N_ENH, 8), nn.Embedding(N_SEAL, 8), nn.Embedding(N_SUIT, 8)

        act_in_dim = (
            self.act_type_emb.embedding_dim + value_net.joker_id_emb.embedding_dim + JOKER_SEM_DIM
            + value_net.joker_ed_emb.embedding_dim + value_net.joker_rar_emb.embedding_dim
            + value_net.joker_stk_emb.embedding_dim + value_net.cons_id_emb.embedding_dim
            + self.voucher_emb.embedding_dim + self.booster_emb.embedding_dim + self.tag_emb.embedding_dim
            + self.card_enh_emb.embedding_dim + self.card_seal_emb.embedding_dim
            + self.card_suit_emb.embedding_dim + ACT_NUMS
        )
        self.act_proj = nn.Sequential(nn.Linear(act_in_dim, D), nn.LayerNorm(D))
        self.w_vic, self.w_hc, self.w_hd = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.act_in_norm, self.pol_norm = nn.LayerNorm(D), nn.LayerNorm(D)
        self.pol_layers = nn.ModuleList([
            GatedPolicyDecoderLayer(D, self.nhead, int(value_net.dim_ff), self.pol_dropout, bool(value_net.swiglu))
            for _ in range(self.num_pol_layers)
        ])

        head_hid = max(1, D // 2)
        self.act_head = nn.Sequential(nn.Linear(D, head_hid), nn.GELU(), nn.Linear(head_hid, 2))
        self.v_shop_head = nn.Sequential(nn.Linear(2 * D, head_hid), nn.GELU(), nn.Linear(head_hid, 1))
        nn.init.zeros_(self.v_shop_head[-1].weight)
        nn.init.zeros_(self.v_shop_head[-1].bias)
        self.init_voucher_emb_from_backbone()

    def init_voucher_emb_from_backbone(self) -> None:
        """Warm-start `voucher_emb[1:]` via truncated SVD of `value_net.voucher_proj[0].weight`."""
        with torch.no_grad():
            wt = self.value_net.voucher_proj[0].weight.detach().float().t()
            u, s, _ = torch.linalg.svd(wt, full_matrices=False)
            emb_w = self.voucher_emb.weight
            emb_w.zero_()
            n_copy, k = min(wt.shape[0], emb_w.shape[0] - 1), min(s.shape[0], emb_w.shape[1])
            proj = u[:n_copy, :k] * s[:k].unsqueeze(0)
            emb_w[1 : 1 + n_copy, :k].copy_(proj.to(device=emb_w.device, dtype=emb_w.dtype))

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze V2 backbone parameters."""
        for p in self.value_net.parameters():
            p.requires_grad = bool(trainable)

    def _encode_state_tokens(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode fixed `L=28` owned-state tokens with zero `.tolist()` CPU sync (CUDA-Graph safe)."""
        vn = self.value_net
        tw, pm, B = vn.token_type_emb.weight, batch["pad_mask"], batch["global_feats"].shape[0]
        jc, jn, js = batch["joker_cats"], batch["joker_nums"], batch["joker_sem"]
        j_add = tw[5].view(1, 1, -1) if vn.equivariant else (vn.joker_slot_emb.weight + tw[5]).unsqueeze(0)
        j_tok = vn.joker_proj(torch.cat([
            vn.joker_id_emb(batch["joker_ids"]), vn.joker_ed_emb(jc[..., 0]), vn.joker_rar_emb(jc[..., 1]),
            vn.joker_stk_emb(jc[..., 2]), vn.joker_vis_emb(jc[..., 3]), jn, js,
        ], dim=-1)) + j_add

        pair_b: Optional[torch.Tensor] = None
        if vn.pair_bias:
            j_live = (~pm[:, 16:24]) & (jc[..., 3] == 1) & (jn[..., 7] < 0.5)
            jf = torch.cat([js, jn[..., :3]], dim=-1) * j_live.to(dtype=jn.dtype).unsqueeze(-1)
            pw = vn.pair_w.transpose(0, 1).reshape(23, vn.nhead * 23)
            pj = torch.matmul(jf, pw).view(B, MAX_JOKERS, vn.nhead, 23).transpose(1, 2)
            pair_b = 2.0 * torch.tanh(torch.matmul(pj, jf.unsqueeze(1).transpose(-1, -2)))

        c_add = tw[6].view(1, 1, -1) if vn.equivariant else (vn.cons_slot_emb.weight + tw[6]).unsqueeze(0)
        c_tok = vn.cons_proj(torch.cat([vn.cons_id_emb(batch["cons_ids"]), batch["cons_nums"]], dim=-1)) + c_add
        x = torch.cat([
            (vn.cls_token + tw[0]).expand(B, 1, -1),
            (vn.global_proj(batch["global_feats"]) + tw[1]).unsqueeze(1),
            (vn.boss_emb(batch["boss_id"]) + tw[2]).unsqueeze(1),
            (vn.voucher_proj(batch["owned_vouchers"]) + tw[3]).unsqueeze(1),
            vn.hand_proj(batch["hand_feats"]) + (vn.hand_idx_emb.weight + tw[4]).unsqueeze(0),
            j_tok, c_tok,
        ], dim=1)
        h_raw = vn.encoder(x, src_key_padding_mask=pm, return_cls_only=False, all_cls_valid=True, pair_bias=pair_b)
        cls_h = h_raw[:, 0] + vn.derived_proj(vn._derived_owned(batch)) if vn.use_derived else h_raw[:, 0]
        return cls_h, h_raw, h_raw[:, 4:16], h_raw[:, 16:24], h_raw[:, 24:28], pm

    def _encode_actions(
        self, act_ints: torch.Tensor, act_nums: torch.Tensor,
        hand_h: torch.Tensor, joker_h: torch.Tensor, cons_h: torch.Tensor, pm: torch.Tensor,
    ) -> torch.Tensor:
        """Embed candidate actions and fuse direct state-entity gathers."""
        vn, ai = self.value_net, act_ints.long()
        jid = ai[..., 1].clamp(0, JOKER_VOCAB_SIZE - 1)
        at_e = self.act_type_emb(ai[..., 0].clamp(0, N_ACT_TYPES - 1))
        feat_dt = at_e.dtype
        a_base = self.act_proj(torch.cat([
            at_e, vn.joker_id_emb(jid), self.joker_sem_table[jid].to(dtype=feat_dt),
            vn.joker_ed_emb(ai[..., 2].clamp(0, 4)), vn.joker_rar_emb(ai[..., 3].clamp(0, 4)),
            vn.joker_stk_emb(ai[..., 4].clamp(0, 15)), vn.cons_id_emb(ai[..., 5].clamp(0, CONS_VOCAB_SIZE - 1)),
            self.voucher_emb(ai[..., 6].clamp(0, N_VOUCHERS - 1)),
            self.booster_emb(ai[..., 7].clamp(0, N_BOOSTER_KINDS - 1)),
            self.tag_emb(ai[..., 8].clamp(0, N_TAGS - 1)),
            self.card_enh_emb(ai[..., 9].clamp(0, N_ENH - 1)),
            self.card_seal_emb(ai[..., 10].clamp(0, N_SEAL - 1)),
            self.card_suit_emb(ai[..., 11].clamp(0, N_SUIT - 1)),
            act_nums.to(dtype=feat_dt),
        ], dim=-1))

        j_clean = joker_h * (~pm[:, 16:24]).to(dtype=joker_h.dtype).unsqueeze(-1)
        c_clean = cons_h * (~pm[:, 24:28]).to(dtype=cons_h.dtype).unsqueeze(-1)
        v_h = _gather_with_zero(j_clean, ai[..., 12])
        c_h = _gather_with_zero(c_clean, ai[..., 13])
        h_h = _gather_with_zero(hand_h, ai[..., 14])
        return self.act_in_norm(a_base + self.w_vic(v_h) + self.w_hc(c_h) + self.w_hd(h_h))

    def forward_policy_value(
        self, batch: Dict[str, torch.Tensor], dec_ctx: torch.Tensor,
        act_ints: torch.Tensor, act_nums: torch.Tensor, sim_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Jointly evaluate policy logits, Q-priors, and owned/shop/conditional value heads."""
        B, A = batch["global_feats"].shape[0], act_ints.shape[1]
        dev, dt = batch["global_feats"].device, batch["global_feats"].dtype
        if B == 0:
            z_a, z_v = torch.zeros((0, A), dtype=dt, device=dev), torch.zeros((0,), dtype=dt, device=dev)
            out: Dict[str, torch.Tensor] = {
                "policy_logits": z_a, "q_prior": z_a, "q_prior_logit": z_a,
                "v_fast_logit": z_v, "v_shop_logit": z_v, "v_fast": z_v, "v_shop": z_v,
            }
            if sim_feats is not None:
                out["v_cond_logit"], out["v_cond"] = z_v, z_v
            return out

        vn = self.value_net
        cls_h, h_raw, hand_h, joker_h, cons_h, pm = self._encode_state_tokens(batch)
        ctx_tok = self.ctx_proj(dec_ctx.to(dtype=self.ctx_proj[0].weight.dtype)).unsqueeze(1)
        mem = torch.cat([cls_h.unsqueeze(1), ctx_tok.to(dtype=cls_h.dtype), h_raw[:, 1:].to(dtype=cls_h.dtype)], dim=1)
        m_pad = torch.cat([torch.zeros((B, 2), dtype=torch.bool, device=pm.device), pm[:, 1:]], dim=1)

        flags = act_ints[..., 15].long()
        legal_mask = (flags & 1) != 0
        visible_mask = ((flags & 2) != 0) | legal_mask
        safe_vis = torch.cat([visible_mask[:, :1] | (~visible_mask.any(dim=1, keepdim=True)), visible_mask[:, 1:]], dim=1)

        a = self._encode_actions(act_ints, act_nums, hand_h, joker_h, cons_h, pm)
        for layer in self.pol_layers:
            a = layer(a, mem, m_pad, safe_vis)
        a_out = self.pol_norm(a)

        act_raw = self.act_head(a_out)
        raw_logit_a, raw_q_a = act_raw[..., 0], act_raw[..., 1]
        t_pol = self.temp_pol.clamp(min=1e-3).to(dtype=raw_logit_a.dtype)
        policy_logits = torch.where(legal_mask, raw_logit_a / t_pol, torch.full_like(raw_logit_a, _MASK_NEG))
        q_prior = torch.sigmoid(raw_q_a)

        vis_f = visible_mask.to(dtype=a_out.dtype).unsqueeze(-1)
        a_pool = (a_out * vis_f).sum(dim=1) / vis_f.sum(dim=1).clamp(min=1.0)
        v_fast_logit = vn.fast_win_head(cls_h).squeeze(-1)
        v_shop_res = self.v_shop_head(torch.cat([cls_h.to(dtype=a_pool.dtype), a_pool], dim=-1)).squeeze(-1)
        v_shop_logit = v_fast_logit + v_shop_res.to(dtype=v_fast_logit.dtype)

        t_fast = vn.temp_fast.clamp(min=1e-3).to(dtype=v_fast_logit.dtype)
        res: Dict[str, torch.Tensor] = {
            "policy_logits": policy_logits, "q_prior": q_prior, "q_prior_logit": raw_q_a,
            "v_fast_logit": v_fast_logit, "v_shop_logit": v_shop_logit,
            "v_fast": torch.sigmoid(v_fast_logit / t_fast), "v_shop": torch.sigmoid(v_shop_logit / t_fast),
        }
        if sim_feats is not None:
            v_cond_logit = vn._win_cond_logit(cls_h, {**batch, "sim_feats": sim_feats.to(dtype=cls_h.dtype)})
            t_full = vn.temp_full.clamp(min=1e-3).to(dtype=v_cond_logit.dtype)
            res["v_cond_logit"], res["v_cond"] = v_cond_logit, torch.sigmoid(v_cond_logit / t_full)
        return res

    def forward(
        self, batch: Dict[str, torch.Tensor], dec_ctx: Optional[torch.Tensor] = None,
        act_ints: Optional[torch.Tensor] = None, act_nums: Optional[torch.Tensor] = None,
        sim_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Dispatch to `forward_policy_value` when action tensors are given, else V2 `value_net`."""
        if dec_ctx is None or act_ints is None or act_nums is None:
            return self.value_net(batch)
        return self.forward_policy_value(batch, dec_ctx, act_ints, act_nums, sim_feats=sim_feats)

    def forward_fast_logits(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return raw unconditional win logits via the V2 backbone (CUDA-Graph safe)."""
        if batch["global_feats"].shape[0] == 0:
            return torch.zeros((0,), dtype=batch["global_feats"].dtype, device=batch["global_feats"].device)
        return self.value_net.fast_win_head(self._encode_state_tokens(batch)[0]).squeeze(-1)

    def forward_full_logits(self, batch: Dict[str, torch.Tensor], sim_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return raw conditional win logits via the V2 backbone (CUDA-Graph safe)."""
        if batch["global_feats"].shape[0] == 0:
            return torch.zeros((0,), dtype=batch["global_feats"].dtype, device=batch["global_feats"].device)
        cls_h = self._encode_state_tokens(batch)[0]
        sf = (batch["sim_feats"] if sim_feats is None else sim_feats).to(dtype=cls_h.dtype)
        return self.value_net._win_cond_logit(cls_h, {**batch, "sim_feats": sf})

    def score_fast_batch(self, batch: Dict[str, torch.Tensor]) -> np.ndarray:
        return self.value_net.score_fast_batch(batch)

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        return self.value_net.score_fast(states)

    def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        return self.value_net.score_full(pairs)

    def score_policy_and_value(
        self, states: Sequence[GameState],
        dec_ctxs: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_ints: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        act_nums: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        combats: Optional[Sequence[Optional[CombatStats]]] = None,
    ) -> Tuple[np.ndarray, ...]:
        """Return `(policy_logits[B,A], q_prior[B,A], v_fast[B], v_shop[B][, v_cond[B]])`."""
        if not states:
            ea, ev = np.zeros((0, A_MAX), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            return (ea, ea.copy(), ev, ev.copy(), ev.copy()) if combats is not None else (ea, ea.copy(), ev, ev.copy())

        dev, f_dt = self.temp_pol.device, self.ctx_proj[0].weight.dtype
        raw_b = encode_owned_states_batch(states, combats)
        batch = {k: (v.to(device=dev, dtype=f_dt) if v.is_floating_point() else v.to(device=dev)) for k, v in raw_b.items()}
        dc_t = torch.as_tensor(dec_ctxs, dtype=f_dt, device=dev)
        ai_t = torch.as_tensor(act_ints, dtype=torch.long, device=dev)
        an_t = torch.as_tensor(act_nums, dtype=f_dt, device=dev)
        sf_t = batch["sim_feats"] if combats is not None else None
        with torch.inference_mode():
            out = self.forward_policy_value(batch, dc_t, ai_t, an_t, sim_feats=sf_t)

        def _np(t: torch.Tensor) -> np.ndarray:
            return t.detach().float().cpu().numpy().astype(np.float32, copy=False)

        base = (_np(out["policy_logits"]), _np(out["q_prior"]), _np(out["v_fast"]), _np(out["v_shop"]))
        return (*base, _np(out["v_cond"])) if combats is not None else base

    @classmethod
    def _from_v2_ckpt_dict(
        cls, ckpt: Dict[str, Any], device: str = "cpu", num_pol_layers: int = 2, pol_dropout: float = 0.10
    ) -> "BalatroPolicyValueNet":
        vn = BalatroValueNet(**dict(ckpt.get("config") or {}))
        vn.load_state_dict(ckpt["state_dict"], strict=True)
        model = cls(vn, num_pol_layers=num_pol_layers, pol_dropout=pol_dropout).to(device)
        model.eval()
        return model

    @classmethod
    def from_v2_checkpoint(
        cls, path: Union[str, Path], device: str = "cpu", num_pol_layers: int = 2, pol_dropout: float = 0.10
    ) -> "BalatroPolicyValueNet":
        """Warm-start a V3 `BalatroPolicyValueNet` from a saved V2 `BalatroValueNet` checkpoint."""
        ckpt = torch.load(str(path), map_location=device, weights_only=True)
        return cls._from_v2_ckpt_dict(ckpt, device=device, num_pol_layers=num_pol_layers, pol_dropout=pol_dropout)


def save_policy_value_model(
    model: BalatroPolicyValueNet, path: Union[str, Path], meta: Optional[Dict[str, Any]] = None
) -> None:
    """Save `BalatroPolicyValueNet` weights, configs, and sanitized metadata (`weights_only=True` safe)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_kind": "v3_policy_value",
        "feature_version": FEATURE_VERSION,
        "backbone_config": _backbone_config(model.value_net),
        "policy_config": {"num_pol_layers": int(model.num_pol_layers), "pol_dropout": float(model.pol_dropout)},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": _sanitize_meta(meta or {}),
    }, str(out))


def load_policy_value_model(
    path: Union[str, Path], device: str = "cpu"
) -> Tuple[BalatroPolicyValueNet, Dict[str, Any]]:
    """Load `BalatroPolicyValueNet` safely (`weights_only=True`); auto-wraps V2 checkpoints."""
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    meta = dict(ckpt.get("meta") or {})
    if ckpt.get("model_kind") != "v3_policy_value":
        return BalatroPolicyValueNet._from_v2_ckpt_dict(ckpt, device=device), meta
    vn = BalatroValueNet(**dict(ckpt.get("backbone_config") or {}))
    pol_cfg = dict(ckpt.get("policy_config") or {})
    model = BalatroPolicyValueNet(
        vn, num_pol_layers=int(pol_cfg.get("num_pol_layers", 2)), pol_dropout=float(pol_cfg.get("pol_dropout", 0.10))
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, meta
