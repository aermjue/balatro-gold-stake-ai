"""Comprehensive tests for V4 Exact-Chance + V_shop + Dueling Q_theta Multi-Step Search."""
from __future__ import annotations

import ast
import copy
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from balatro_ai.engine.cards import ConsumableCard, GameState, ShopItem
from balatro_ai.sim.env import HeadlessBalatroClient, _make_v2_dagger_eval_fn
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat
from balatro_ai.solver_v2.transitions import apply_buy_joker, apply_pack_skip, apply_sell_joker
from balatro_ai.solver_v2.value_model import BootstrapValueV0
from balatro_ai.solver_v4 import search_v4
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    ACT_TYPE_MAP,
    A_MAX_V4,
    DEC_CTX_V4,
    enumerate_macro_actions_v4,
)
from balatro_ai.solver_v4.features_v4 import encode_v4_states_batch
from balatro_ai.solver_v4.net_v4 import BalatroV4Net
from balatro_ai.solver_v4.search_v4 import (
    V4SearchResult,
    V4SolverContext,
    _eval_j_full_batch,
    _eval_j_full_batch_v4,
    _fuse_v4_policy_q,
    choose_luchador_sell,
    choose_verdant_leaf_sell,
    compute_blind_shadow_prices,
    decide_in_round_consumable,
    search_v4 as run_search_v4,
    solve_blind_select,
    solve_blind_select_v4,
    solve_pack,
    solve_pack_v4,
    solve_shop,
    solve_shop_v4,
)
from balatro_ai.tests.conftest import base_state, make_joker

_V4_DIR = Path(__file__).resolve().parent.parent / "solver_v4"


def _imported_modules(path: Path) -> Set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def _assert_valid_v4_result(res: V4SearchResult, expected_phase: Optional[str] = None) -> None:
    if expected_phase is not None:
        assert res.phase == expected_phase
    assert res.dec_ctx.shape == (DEC_CTX_V4,) and res.dec_ctx.dtype == np.float32
    assert res.act_ints.shape == (A_MAX_V4, ACT_INTS_V4) and res.act_ints.dtype == np.int32
    assert res.act_nums.shape == (A_MAX_V4, ACT_NUMS_V4) and res.act_nums.dtype == np.float32
    assert res.q_tree.shape == (A_MAX_V4,) and res.q_tree.dtype == np.float32
    assert res.q_neural.shape == (A_MAX_V4,) and res.q_neural.dtype == np.float32
    assert res.q_blend.shape == (A_MAX_V4,) and res.q_blend.dtype == np.float32
    assert res.log_pi_old.shape == (A_MAX_V4,) and res.log_pi_old.dtype == np.float32
    assert res.pi_search.shape == (A_MAX_V4,) and res.pi_search.dtype == np.float32
    for arr in (res.dec_ctx, res.act_nums, res.q_tree, res.q_neural, res.q_blend, res.log_pi_old, res.pi_search):
        assert np.all(np.isfinite(arr))
    for v in (res.v_fast, res.v_shop, res.v_search):
        assert math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-6

    legal_m = np.array([i < len(res.slots) and res.slots[i].legal for i in range(A_MAX_V4)], dtype=bool)
    assert legal_m.any()
    assert 0 <= res.chosen_slot_idx < len(res.slots)
    assert res.slots[res.chosen_slot_idx].legal
    assert res.decision == res.slots[res.chosen_slot_idx].decision
    assert np.all(res.pi_search[~legal_m] == 0.0)
    assert np.all(res.pi_search >= 0.0)
    assert abs(float(np.sum(res.pi_search)) - 1.0) < 1e-4
    # Pure log_pi_old strictly normalized over ALL legal slots!
    assert abs(float(np.sum(np.exp(res.log_pi_old[legal_m]))) - 1.0) < 1e-4


class _ControlledV4Model:
    """Deterministic duck-typed V4 model for testing Q_theta, V_shop, and policy fusion cleanly."""

    def __init__(
        self,
        logit_by_slot: Optional[Dict[int, float]] = None,
        q_by_slot: Optional[Dict[int, float]] = None,
        v_shop_fn: Optional[Any] = None,
        base_model: Optional[Any] = None,
    ) -> None:
        self.logit_by_slot = dict(logit_by_slot or {})
        self.q_by_slot = dict(q_by_slot or {})
        self.v_shop_fn = v_shop_fn
        self.base = base_model if base_model is not None else BootstrapValueV0()
        self.pqv_calls: int = 0
        self.captured_combats: List[Optional[CombatStats]] = []

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        return np.asarray(self.base.score_fast(states), dtype=np.float32)

    def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        return np.asarray(self.base.score_full(pairs), dtype=np.float32)

    def score_policy_q_value(
        self,
        states: Sequence[GameState],
        dec_ctxs: np.ndarray,
        act_ints: np.ndarray,
        act_nums: np.ndarray,
        combats: Optional[Sequence[Optional[CombatStats]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.pqv_calls += 1
        if combats is not None:
            self.captured_combats.extend(combats)
        b = len(states)
        pol = np.full((b, A_MAX_V4), -1e4, dtype=np.float32)
        qp = np.zeros((b, A_MAX_V4), dtype=np.float32)
        vf = self.score_fast(states)
        vs = vf.copy()
        vc = vf.copy()
        for bi, st in enumerate(states):
            flags = act_ints[bi, :, 15]
            legal = (flags & 1) != 0
            for a in range(A_MAX_V4):
                if legal[a]:
                    pol[bi, a] = float(self.logit_by_slot.get(a, 0.0))
                    qp[bi, a] = float(self.q_by_slot.get(a, vf[bi]))
            if self.v_shop_fn is not None:
                vs[bi] = float(self.v_shop_fn(st))
            if combats is not None and combats[bi] is not None:
                vc[bi] = float(self.score_full([(st, combats[bi])])[0])
        return pol, qp, vf, vs, vc


def _run_v4_headless_game(
    deck: str = "b_yellow",
    stake: int = 8,
    seed: str = "V4_SMOKE_1",
    ctx: Optional[V4SolverContext] = None,
    max_steps: int = 1200,
) -> Dict[str, Any]:
    """Run one complete Gold Stake game on HeadlessBalatroClient using V4 search & bellman combat."""
    ctx = ctx if ctx is not None else V4SolverContext(n_sim_samples=10, booster_draws=6, reroll_draws=8)
    client = HeadlessBalatroClient(seed=seed)
    st = client.start_run(deck=deck, stake=stake, seed=seed)
    last_good = st
    shop_steps = 0
    blind_steps = 0
    pending_swap_buy: Optional[Tuple[int, str, bool]] = None
    shop_bought_keys: Set[str] = set()

    for _ in range(max_steps):
        if st.game_over or st.state_name == "GAME_OVER":
            return {"won": False, "ante": last_good.ante, "round": last_good.round, "money": last_good.money}
        if st.won:
            return {"won": True, "ante": st.ante, "round": st.round, "money": st.money}
        last_good = st
        ph = st.state_name

        if ph != "SHOP":
            pending_swap_buy = None
            if "PACK" not in ph and "BOOSTER" not in ph:
                shop_bought_keys.clear()
        if ph != "BLIND_SELECT":
            blind_steps = 0

        if ph == "BLIND_SELECT":
            shop_steps = 0
            blind_steps += 1
            if blind_steps > 12:
                st = client.select_blind()
                continue
            bdec = solve_blind_select_v4(st, ctx)
            if bdec.action == "reroll_boss":
                st = client.reroll_boss()
            elif bdec.action == "skip_blind":
                st = client.skip_blind()
            elif bdec.action == "sell_joker":
                st = client.sell_joker(bdec.index)
            elif bdec.action == "use_consumable":
                st = client.use_consumable(bdec.index, getattr(bdec, "targets", None) or None)
            elif bdec.action == "sell_consumable":
                st = client.sell_consumable(bdec.index)
            else:
                st = client.select_blind()
        elif ph == "SELECTING_HAND":
            luch_idx = choose_luchador_sell(st, ctx)
            if luch_idx is not None:
                st = client.sell_joker(luch_idx)
                continue
            vl_idx = choose_verdant_leaf_sell(st, ctx)
            if vl_idx is not None:
                st = client.sell_joker(vl_idx)
                continue
            cdec = decide_in_round_consumable(st, ctx)
            if cdec is not None and cdec.action == "use":
                st = client.use_consumable(cdec.index, cdec.targets or None)
                continue
            if cdec is not None and cdec.action in ("sell", "sell_consumable"):
                st = client.sell_consumable(cdec.index)
                continue
            hdec = solve_hand(st)
            if hdec.action == "discard":
                st = client.discard(hdec.card_indices, hdec.joker_order)
            else:
                st = client.play(hdec.card_indices, hdec.joker_order)
        elif ph == "ROUND_EVAL":
            st = client.cash_out()
        elif ph == "SHOP":
            shop_steps += 1
            if isinstance(st.raw, dict) and shop_bought_keys:
                st.raw["_shop_bought_keys"] = sorted(shop_bought_keys)
            if pending_swap_buy is not None:
                want_sid, want_key, want_use = pending_swap_buy
                pending_swap_buy = None
                tgt = next(
                    (it for it in st.shop_jokers if (want_sid and it.sort_id == want_sid) or (not want_sid and it.key == want_key)),
                    None,
                )
                if tgt is None and want_key:
                    tgt = next((it for it in st.shop_jokers if it.key == want_key), None)
                if tgt is not None:
                    shop_bought_keys.add(tgt.key)
                    st = client.buy_card("jokers", tgt.index, buy_and_use=want_use)
                    continue
            sdec = solve_shop_v4(st, ctx, shop_actions_taken=shop_steps)
            if sdec.action == "next_round":
                st = client.next_round()
            elif sdec.action == "reroll":
                st = client.reroll_shop()
            elif sdec.action in ("buy_joker", "buy_voucher", "buy_booster"):
                if sdec.action == "buy_joker":
                    it_m = next((it for it in st.shop_jokers if it.index == sdec.index), None)
                    if it_m is not None:
                        shop_bought_keys.add(it_m.key)
                st = client.buy_card(sdec.area, sdec.index, buy_and_use=False)
            elif sdec.action == "buy_and_use":
                st = client.buy_card(sdec.area, sdec.index, buy_and_use=True)
            elif sdec.action == "use_consumable":
                st = client.use_consumable(sdec.index)
            elif sdec.action == "sell_consumable":
                st = client.sell_consumable(sdec.index)
            elif sdec.action == "sell_joker":
                if getattr(sdec, "buy_after_sell_sort_id", 0) or getattr(sdec, "buy_after_sell_key", ""):
                    pending_swap_buy = (
                        int(sdec.buy_after_sell_sort_id or 0),
                        str(sdec.buy_after_sell_key or ""),
                        bool(getattr(sdec, "buy_after_sell_use", False)),
                    )
                st = client.sell_joker(sdec.index)
            else:
                st = client.next_round()
        elif "PACK" in ph or "BOOSTER" in ph:
            pdec = solve_pack_v4(st, ctx)
            if pdec.action == "pack_skip":
                st = client.pack_skip()
            elif pdec.action == "pack_select":
                st = client.pack_select(pdec.index, pdec.targets)
            elif pdec.action == "sell_joker":
                st = client.sell_joker(pdec.index)
            elif pdec.action == "use_consumable":
                st = client.use_consumable(pdec.index, pdec.targets or None)
            elif pdec.action == "sell_consumable":
                st = client.sell_consumable(pdec.index)
            else:
                st = client.pack_skip()
        else:
            break

    return {"won": bool(st.won), "ante": last_good.ante, "round": last_good.round, "money": last_good.money}


# ---------------------------------------------------------------------------
# 1. Isolation, Exports, Compatibility Aliases & Dagger Compatibility
# ---------------------------------------------------------------------------


def test_zero_legacy_imports_and_v4_exports() -> None:
    """Verify zero forbidden imports across solver_v4 and complete public compatibility aliases."""
    for py_path in sorted(_V4_DIR.glob("*.py")):
        mods = _imported_modules(py_path)
        for mod in mods:
            for bad in ("balatro_ai.solver", "balatro_ai.train", "balatro_ai.solver_v3"):
                assert mod != bad and not mod.startswith(bad + "."), f"Forbidden import {mod} in {py_path.name}"

    assert solve_shop is solve_shop_v4
    assert solve_pack is solve_pack_v4
    assert solve_blind_select is solve_blind_select_v4
    assert _eval_j_full_batch is _eval_j_full_batch_v4
    assert search_v4._SHOP_CONS_MERGED is True
    assert callable(choose_luchador_sell)
    assert callable(choose_verdant_leaf_sell)
    assert callable(decide_in_round_consumable)
    assert callable(compute_blind_shadow_prices)
    assert callable(run_search_v4)

    # Dagger eval compatibility + shared shadow-price cache on V4SolverContext
    st = base_state(ante=3, money=12, stake=8, state_name="BLIND_SELECT")
    st.jokers = [make_joker("j_ceremonial", index=1, sort_id=1), make_joker("j_joker", index=2, sort_id=2)]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6)
    dag_fn = _make_v2_dagger_eval_fn(st, ctx, search_v4)
    vals = dag_fn([st])
    assert len(vals) == 1 and math.isfinite(vals[0]) and 0.0 <= vals[0] <= 1.0

    st_hand = base_state(ante=3, money=12, stake=8, state_name="SELECTING_HAND")
    sp = compute_blind_shadow_prices(st_hand, ctx)
    assert len(ctx._shadow_cache) == 1
    assert any(v is sp for v in ctx._shadow_cache.values())
    assert compute_blind_shadow_prices(st_hand, ctx) is sp


# ---------------------------------------------------------------------------
# 2. Unified Q_tree + Dueling Q_theta + pi_theta Root Fusion & Survival Guard
# ---------------------------------------------------------------------------


def test_q_blend_survival_safety_guard_and_long_horizon_override() -> None:
    """Q_blend freely overrides +-0.01..0.15 myopia while blocking >0.20 lethal blunders."""
    st = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    st.round = 7
    st.shop_vouchers = [ShopItem(index=1, sort_id=11, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10)]
    st.shop_jokers = [ShopItem(index=1, sort_id=12, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    slots = enumerate_macro_actions_v4(st, phase="SHOP")
    legal_idxs = [i for i, sl in enumerate(slots) if sl.legal]
    assert len(legal_idxs) >= 3
    exit_idx, h_idx, bad_idx = legal_idxs[0], legal_idxs[1], legal_idxs[2]

    dec_ctx = np.zeros(DEC_CTX_V4, dtype=np.float32)
    act_ints = np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32)
    act_nums = np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32)
    logits = np.full(A_MAX_V4, -1e4, dtype=np.float32)
    for a in legal_idxs:
        logits[a] = 0.0

    # Part A: Long-horizon myopia override (gap = 0.10 <= 0.20): Dueling Q_theta cleanly lifts Hieroglyph above exit!
    q_tree_a = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree_a[exit_idx] = 0.55
    q_tree_a[h_idx] = 0.45  # -0.10 myopic lag (<= 0.20)
    q_tree_a[bad_idx] = 0.40
    q_neural_a = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural_a[exit_idx] = 0.45
    q_neural_a[h_idx] = 0.85
    q_neural_a[bad_idx] = 0.35

    ctx_a = V4SolverContext(model=BootstrapValueV0(), q_weight=0.25, pol_weight=0.0, eval_mode=True)
    res_a = _fuse_v4_policy_q(
        state=st,
        phase="SHOP",
        slots=slots,
        q_tree=q_tree_a,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=1e-4,
        suppressed=set(),
        ctx=ctx_a,
        policy_logits=logits,
        q_neural_raw=q_neural_a,
        v_fast=0.50,
        v_shop=0.60,
        has_q_head=True,
    )
    _assert_valid_v4_result(res_a, "SHOP")
    assert res_a.chosen_slot_idx == h_idx
    assert abs(float(res_a.q_blend[h_idx]) - (0.75 * 0.45 + 0.25 * 0.85)) < 1e-5
    assert float(res_a.q_blend[h_idx]) > float(res_a.q_blend[exit_idx])

    # Part B: Survival-safety guard (gap > 0.20): adversarial Q_theta (best=0.0, suicide=1.0) NEVER causes lethal blunder!
    for q_best, q_suic, qw in ((0.85, 0.10, 0.25), (0.90, 0.65, 0.25), (0.60, 0.25, 0.45), (0.35, 0.05, 0.25)):
        q_tree_b = np.zeros(A_MAX_V4, dtype=np.float32)
        q_tree_b[exit_idx] = q_best
        q_tree_b[h_idx] = q_suic  # gap >= 0.25 > 0.20!
        q_tree_b[bad_idx] = max(0.0, q_suic - 0.05)
        q_neural_b = np.zeros(A_MAX_V4, dtype=np.float32)
        q_neural_b[exit_idx] = 0.0
        q_neural_b[h_idx] = 1.0
        q_neural_b[bad_idx] = 1.0

        ctx_b = V4SolverContext(model=BootstrapValueV0(), q_weight=qw, pol_weight=0.0, eval_mode=True)
        res_b = _fuse_v4_policy_q(
            state=st,
            phase="SHOP",
            slots=slots,
            q_tree=q_tree_b,
            dec_ctx=dec_ctx,
            act_ints=act_ints,
            act_nums=act_nums,
            exit_idx=exit_idx,
            eps_exit=0.0,
            suppressed=set(),
            ctx=ctx_b,
            policy_logits=logits,
            q_neural_raw=q_neural_b,
            v_fast=0.50,
            v_shop=0.50,
            has_q_head=True,
        )
        _assert_valid_v4_result(res_b, "SHOP")
        assert res_b.chosen_slot_idx == exit_idx, f"Lethal blunder slipped through for {(q_best, q_suic, qw)}"
        assert float(res_b.q_blend[h_idx]) < float(res_b.q_blend[exit_idx])

    # Part C: Consistent conservative Q_theta shifted -0.40 everywhere preserves exact ordering without boosting blunder!
    q_tree_c = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree_c[exit_idx] = 0.90
    q_tree_c[h_idx] = 0.60
    q_neural_c = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural_c[exit_idx] = 0.50
    q_neural_c[h_idx] = 0.20
    ctx_c = V4SolverContext(model=BootstrapValueV0(), q_weight=0.50, pol_weight=0.0, eval_mode=True)
    res_c = _fuse_v4_policy_q(
        state=st,
        phase="SHOP",
        slots=slots,
        q_tree=q_tree_c,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=0.0,
        suppressed=set(),
        ctx=ctx_c,
        policy_logits=logits,
        q_neural_raw=q_neural_c,
        v_fast=0.50,
        v_shop=0.50,
        has_q_head=True,
    )
    assert abs(float(res_c.q_blend[exit_idx]) - 0.70) < 1e-5
    assert abs(float(res_c.q_blend[h_idx]) - 0.40) < 1e-5
    assert res_c.chosen_slot_idx == exit_idx

    # Part D: Plain Bootstrap fallback sets q_neural == q_tree, q_blend == q_tree, uniform log_pi_old!
    ctx_d = V4SolverContext(model=BootstrapValueV0(), q_weight=0.25, pol_weight=0.015, eval_mode=True)
    res_d = _fuse_v4_policy_q(
        state=st,
        phase="SHOP",
        slots=slots,
        q_tree=q_tree_a,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=0.0,
        suppressed=set(),
        ctx=ctx_d,
    )
    _assert_valid_v4_result(res_d, "SHOP")
    assert np.allclose(res_d.q_neural[legal_idxs], res_d.q_tree[legal_idxs], atol=1e-6)
    assert np.allclose(res_d.q_blend[legal_idxs], res_d.q_tree[legal_idxs], atol=1e-6)
    exp_u = -math.log(len(legal_idxs))
    assert np.allclose(res_d.log_pi_old[legal_idxs], exp_u, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. V_shop Mid-Shop Continuation Leaf Evaluation & v_blank Guard
# ---------------------------------------------------------------------------


def test_v_shop_leaf_continuation_and_v_blank_guard() -> None:
    """Mid-shop depth-2 continuation leaves receive max(J_exit(s'), v_shop_leaf_weight * V_shop(s'))."""
    # Shop with v_clearance_sale ($10) + j_sly ($3) + p_buffoon ($4) and $20 cash:
    # Depth-2 chain `v_clearance_sale -> buy j_sly` leaves `$8` + `p_buffoon` (non-exit mid-shop continuation!).
    st = base_state(ante=2, money=20, stake=8, state_name="SHOP")
    st.round = 4
    st.reroll_cost = 5
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st.shop_vouchers = [
        ShopItem(index=1, sort_id=101, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10),
    ]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=102, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=103, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]

    def _high_vshop_on_clearance_and_sly(s: GameState) -> float:
        if "v_clearance_sale" in s.vouchers and any(j.key == "j_sly" for j in s.jokers):
            return 0.94
        return 0.15

    model = _ControlledV4Model(v_shop_fn=_high_vshop_on_clearance_and_sly)
    ctx_off = V4SolverContext(
        model=model, n_sim_samples=6, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    solve_shop_v4(st, ctx_off)
    res_off = ctx_off.last_result
    assert res_off is not None
    v_slot = next(sl.slot_idx for sl in res_off.slots if sl.key.startswith("buy_voucher:") and sl.legal)
    q_off = float(res_off.q_tree[v_slot])

    ctx_on = V4SolverContext(
        model=model, n_sim_samples=6, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, eval_mode=True,
    )
    solve_shop_v4(st, ctx_on)
    res_on = ctx_on.last_result
    assert res_on is not None
    _assert_valid_v4_result(res_on, "SHOP")
    q_on = float(res_on.q_tree[v_slot])
    assert q_on >= 0.50 * 0.94 - 1e-4, f"Expected V_shop leaf lift >= 0.47, got {q_on:.5f}"
    assert q_on > q_off + 0.05, f"Expected V_shop leaf continuation lift: on={q_on:.5f} vs off={q_off:.5f}"

    # Part B: Useless `v_blank` ($10) with $10 cash (no remaining continuation!) MUST NEVER beat `next_round`!
    st_blk = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_blk.round = 7
    st_blk.reroll_cost = 5
    st_blk.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_blk.shop_vouchers = [ShopItem(index=1, sort_id=201, key="v_blank", set="Voucher", name="Blank", cost=10)]
    st_blk.shop_jokers = []
    st_blk.shop_boosters = []
    ctx_blk = V4SolverContext(
        model=_ControlledV4Model(v_shop_fn=lambda _s: 0.99),
        n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, eval_mode=True,
    )
    dec_blk = solve_shop_v4(st_blk, ctx_blk)
    assert dec_blk.action == "next_round"

    # Part C: 3-step shop chain (c_hermit -> v_clearance_sale -> buy j_cavendish) + exactly 1 root pqv_calls when v_shop_w=0!
    # At $9, neither $10 v_clearance_sale nor $10 j_cavendish is affordable until c_hermit ($9->$18) -> Clearance ($8) -> Cavendish ($7->$1)!
    st_3 = base_state(ante=3, money=9, stake=8, state_name="SHOP")
    st_3.round = 6
    st_3.reroll_cost = 15
    st_3.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_3.consumables = [
        ConsumableCard(index=1, sort_id=301, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
    ]
    st_3.shop_vouchers = [
        ShopItem(index=1, sort_id=302, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10),
    ]
    st_3.shop_jokers = [
        ShopItem(index=1, sort_id=303, key="j_cavendish", set="Joker", name="Cavendish", cost=10, rarity=1),
    ]
    spy_root = _ControlledV4Model()
    ctx_3 = V4SolverContext(
        model=spy_root, n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, depth2_k=10, depth3_k=4, eval_mode=True,
    )
    dec_3 = solve_shop_v4(st_3, ctx_3)
    # Track A: pure eval with all neural weights=0 and on_root_result=None skips root PQV RPC completely (0 calls)!
    assert spy_root.pqv_calls == 0, f"Expected 0 score_policy_q_value calls in pure-eval zero-weight mode, got {spy_root.pqv_calls}"
    assert dec_3.action == "use_consumable" and dec_3.index == 1
    # With on_root_result telemetry enabled and v_shop_leaf_weight=0.0: exactly 1 root PQV call (0 Depth-2/3 calls)!
    spy_root_tel = _ControlledV4Model()
    ctx_3_tel = V4SolverContext(
        model=spy_root_tel, n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, depth2_k=10, depth3_k=4, eval_mode=True,
        on_root_result=lambda _r, _s: None,
    )
    dec_3_tel = solve_shop_v4(st_3, ctx_3_tel)
    assert spy_root_tel.pqv_calls == 1, f"Expected exactly 1 root score_policy_q_value call with telemetry, got {spy_root_tel.pqv_calls}"
    assert dec_3_tel.action == "use_consumable" and dec_3_tel.index == 1


# ---------------------------------------------------------------------------
# 4. Unified SHOP -> BLIND_SELECT Boss-Reroll Coupling (Lethal Eye vs Harmless Boss)
# ---------------------------------------------------------------------------


def test_shop_to_blind_select_boss_reroll_reserve_lethal_eye_vs_harmless_boss() -> None:
    """$10 is natively reserved before lethal The Eye (bl_eye) and NOT wasted on a harmless Boss."""

    def _mk_boss_shop(boss_key: str, boss_name: str, chips_needed: int, shop_item: ShopItem) -> GameState:
        st = base_state(ante=5, money=12, stake=8, state_name="SHOP")
        st.round = 14
        st.reroll_cost = 5
        st.boss_rerolled = False
        st.vouchers = ["v_directors_cut"]
        st.blind_on_deck = "Boss"
        st.blind_choices = {
            "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000},
            "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500},
            "Boss": {"state": "Select", "key": boss_key, "name": boss_name, "chips_needed": chips_needed},
        }
        # Pure Pair build: crushes normal Bosses, gets destroyed by The Eye (no repeat hand types)!
        st.hands["Pair"].level = 12
        st.hands["Pair"].chips = 190
        st.hands["Pair"].mult = 14
        st.hands["Pair"].played = 25
        st.jokers = [
            make_joker("j_sly", index=1, sort_id=1, sell_cost=2, eternal=True),
            make_joker("j_card_sharp", index=2, sort_id=2, sell_cost=3, eternal=True),
            make_joker("j_jolly", index=3, sort_id=3, sell_cost=2, eternal=True),
        ]
        st.shop_jokers = [shop_item]
        st.shop_vouchers = []
        st.shop_boosters = []
        return st

    # Part A: Lethal The Eye (bl_eye) -> Pair + Card Sharp cannot repeat Pair -> MUST reserve $10!
    sly_upgrade = ShopItem(index=1, sort_id=501, key="j_wily", set="Joker", name="Wily Joker", cost=4, rarity=1)
    st_eye = _mk_boss_shop("bl_eye", "The Eye", 25000, sly_upgrade)
    ctx_eye = V4SolverContext(
        model=BootstrapValueV0(), n_sim_samples=16, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, eval_mode=True,
    )
    dec_eye = solve_shop_v4(st_eye, ctx_eye)
    res_eye = ctx_eye.last_result
    assert res_eye is not None
    _assert_valid_v4_result(res_eye, "SHOP")
    assert dec_eye.action == "next_round", f"Expected $10 reserve before lethal The Eye, got {dec_eye}"
    buy_eye_idx = next(sl.slot_idx for sl in res_eye.slots if sl.key.startswith("buy_joker:") and sl.legal)
    assert float(res_eye.q_tree[0]) > float(res_eye.q_tree[buy_eye_idx]) + 0.05

    # Part B: Harmless Boss (bl_goad / The Goad on all-Hearts/Diamonds deck) -> MUST buy strong $4 Cavendish!
    cav_item = ShopItem(index=1, sort_id=502, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)
    st_harm = _mk_boss_shop("bl_goad", "The Goad", 25000, cav_item)
    for c in st_harm.full_deck:
        if c.suit == "Spades":
            c.suit = "Hearts"
    ctx_harm = V4SolverContext(
        model=BootstrapValueV0(), n_sim_samples=16, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, eval_mode=True,
    )
    dec_harm = solve_shop_v4(st_harm, ctx_harm)
    assert dec_harm.action == "buy_joker", f"Expected buying strong Cavendish on harmless Boss, got {dec_harm}"

    # Part C: Selling fodder in SHOP at $8 before lethal The Eye crosses $10 and unlocks Boss reroll!
    st_unl = _mk_boss_shop("bl_eye", "The Eye", 25000, sly_upgrade)
    st_unl.money = 8
    st_unl.shop_jokers = []
    st_unl.jokers.append(make_joker("j_joker", index=4, sort_id=4, sell_cost=3, eternal=False))
    dec_unl = solve_shop_v4(st_unl, ctx_eye)
    assert dec_unl.action == "sell_joker" and dec_unl.index == 4, (
        f"Expected selling fodder at $8 to unlock $10 Boss reroll before lethal The Eye, got {dec_unl}"
    )

    # Part D: `_boss_rr_min_cash_v4` excludes `j_egg` sell_cost growth (never hallucinates liquid Boss-reroll cash)!
    st_egg = base_state(ante=3, money=5, stake=8, state_name="SHOP")
    st_egg.vouchers = ["v_directors_cut"]
    st_egg.blind_on_deck = "Big"
    egg = make_joker("j_egg", index=1, sort_id=1, sell_cost=3)
    egg.ability = {"extra": 3}
    st_egg.jokers = [egg]
    st_no_egg = copy.deepcopy(st_egg)
    st_no_egg.jokers = []
    assert search_v4._boss_rr_min_cash_v4(st_egg, "Big", 0.0) == search_v4._boss_rr_min_cash_v4(st_no_egg, "Big", 0.0)


# ---------------------------------------------------------------------------
# 5. Calibrated BSYM, Post-Action bankrupt_at, & Zero-Power Reroll Guard
# ---------------------------------------------------------------------------


def test_bsym_post_action_bankrupt_at_and_reroll_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify post-Credit-Card bankrupt_at fix, calibrated BSYM, and zero-purchasing-power reroll suppression."""
    # Part A: Post-action bankrupt_at fix (-20 on buy j_credit_card, 0 on sell j_credit_card)
    orig_rr = search_v4._rr_bellman_v4
    recorded: List[Tuple[int, int]] = []

    def _spy_rr(synth, pidx, r_rows, scores, b_at, mono):
        recorded.append((int(b_at), int(synth[pidx[0]].bankrupt_at)))
        return orig_rr(synth, pidx, r_rows, scores, b_at, mono)

    monkeypatch.setattr(search_v4, "_rr_bellman_v4", _spy_rr)
    cav_shop = ShopItem(index=1, sort_id=901, key="j_cavendish", set="Joker", name="Cavendish", cost=8, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav_shop])])

    st = base_state(ante=4, money=2, stake=8, state_name="SHOP")
    st.round = 9
    st.reroll_cost = 5
    st.bankrupt_at = 0
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    cc_item = ShopItem(index=1, sort_id=101, key="j_credit_card", set="Joker", name="Credit Card", cost=1, rarity=1)
    s_buy = apply_buy_joker(st, cc_item, None)
    assert s_buy is not None and int(s_buy.bankrupt_at) == -20
    cand_buy = search_v4._ShopCandV4(
        j_val=0.05, decision=search_v4.ShopDecision("buy_joker", "jokers", 1, "buy j_credit_card"),
        non_persistent=True, allow_explore=True, state=s_buy,
    )
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0)
    search_v4._eval_boosters_and_reroll_v4(
        st, ctx, dev_rounds=10, j_stay=0.05, j_fight_stay=0.05, dc_sig={},
        allow_reroll=False, shelf_roots=[(cand_buy, s_buy, 0.05, 0.05, 0.9, 0.9, 1.0, True, [], False, False)],
    )
    assert recorded and all(p == e for p, e in recorded) and any(p == -20 for p, _ in recorded)

    recorded.clear()
    st_sell = copy.deepcopy(s_buy)
    st_sell.money = 12
    s_sold = apply_sell_joker(st_sell, 1)
    assert s_sold is not None and int(s_sold.bankrupt_at) == 0
    cand_sell = search_v4._ShopCandV4(
        j_val=0.05, decision=search_v4.ShopDecision("sell_joker", "", 2, "sell j_credit_card"),
        non_persistent=False, allow_explore=True, state=s_sold,
    )
    search_v4._eval_boosters_and_reroll_v4(
        st_sell, ctx, dev_rounds=10, j_stay=0.05, j_fight_stay=0.05, dc_sig={},
        allow_reroll=False, shelf_roots=[(cand_sell, s_sold, 0.05, 0.05, 0.9, 0.9, 1.0, True, [], False, False)],
    )
    assert recorded and all(p == e for p, e in recorded) and any(p == 0 for p, _ in recorded)

    # Part B: Calibrated BSYM — negative-EV junk pack at $60 stays strictly < reroll!
    worthless_cards = [
        {"index": k, "sort_id": 0, "set": "Default", "rank": "2", "rank_id": 2, "suit": "Clubs",
         "base_chips": 2, "bonus_chips": 0, "enhancement": "none", "edition": None, "seal": None, "can_select": True}
        for k in (1, 2, 3)
    ]
    rr_whiff = [ShopItem(index=1, sort_id=913, key="j_8_ball", set="Joker", name="8 Ball", cost=4, rarity=1)]
    monkeypatch.setattr(search_v4, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, worthless_cards)])
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(0.5, [cav_shop]), (0.5, rr_whiff)])

    st_junk = base_state(ante=4, money=60, stake=8, state_name="SHOP")
    st_junk.round = 10
    st_junk.reroll_cost = 5
    st_junk.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_junk.shop_boosters = [
        ShopItem(index=1, sort_id=502, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3),
    ]
    jf_j, jfi_j, cs_j = _eval_j_full_batch_v4([st_junk], ctx, 8, shop_batch=True)
    b_junk, j_rr_junk = search_v4._eval_boosters_and_reroll_v4(
        st_junk, ctx, 11, jf_j[0], jfi_j[0], {}, allow_reroll=True,
        p_next_stay=float(cs_j[0].p_next), p_boss_stay=float(cs_j[0].p_boss), hs_stay=float(cs_j[0].hands_saved),
    )
    assert j_rr_junk is not None and b_junk[1] < j_rr_junk

    # Part B2: Calibrated BSYM Boss-reroll reserve guard ($15 -> 0 shifted rolls, $20 -> 1 safe shifted roll)
    orig_sh = search_v4._rr_bellman_shifted_v4
    sh_ks: List[int] = []

    def _spy_sh(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use):
        sh_ks.append(int(k_use))
        return orig_sh(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use)

    monkeypatch.setattr(search_v4, "_rr_bellman_shifted_v4", _spy_sh)

    def _mk_dc_bsym(money: int) -> GameState:
        s_dc = base_state(ante=5, money=money, stake=8, state_name="SHOP")
        s_dc.round = 14
        s_dc.reroll_cost = 5
        s_dc.boss_rerolled = False
        s_dc.vouchers = ["v_directors_cut"]
        s_dc.blind_on_deck = "Boss"
        s_dc.blind_choices = {
            "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000},
            "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500},
            "Boss": {"state": "Select", "key": "bl_wall", "name": "The Wall", "chips_needed": 44000},
        }
        s_dc.hands["Pair"].level = 6
        s_dc.hands["Pair"].chips = 100
        s_dc.hands["Pair"].mult = 8
        s_dc.jokers = [
            make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
            make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
            make_joker("j_sly", index=3, sort_id=3, sell_cost=2, eternal=True),
        ]
        s_dc.shop_boosters = [
            ShopItem(index=1, sort_id=501, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
        ]
        return s_dc

    sh_ks.clear()
    solve_shop_v4(_mk_dc_bsym(15), V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0))
    assert sh_ks == [], f"Expected 0 BSYM rolls at $15 with v_directors_cut, got {sh_ks}"
    sh_ks.clear()
    solve_shop_v4(_mk_dc_bsym(20), V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0))
    assert sh_ks == [1], f"Expected k_use=[1] at $20 with v_directors_cut, got {sh_ks}"

    # Part B3: `pre_step3_q` guard — rich $25 shop with j_credit_card ($1) never suppresses strictly higher-Q reroll!
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [ShopItem(index=1, sort_id=921, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)])])
    st_rich_cc = base_state(ante=3, money=25, stake=8, state_name="SHOP")
    st_rich_cc.round = 6
    st_rich_cc.reroll_cost = 5
    st_rich_cc.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True),
        make_joker("j_sly", index=2, sort_id=2, sell_cost=2, eternal=True),
        make_joker("j_wily", index=3, sort_id=3, sell_cost=2, eternal=True),
        make_joker("j_clever", index=4, sort_id=4, sell_cost=2, eternal=True),
    ]
    st_rich_cc.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_credit_card", set="Joker", name="Credit Card", cost=1, rarity=1)]
    ctx_rcc = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0)
    dec_rcc = solve_shop_v4(st_rich_cc, ctx_rcc)
    assert ctx_rcc.last_result is not None
    rr_s_idx = next(sl.slot_idx for sl in ctx_rcc.last_result.slots if sl.key == "reroll")
    assert float(ctx_rcc.last_result.pi_search[rr_s_idx]) > 0.0
    assert dec_rcc.action == "reroll"

    # Part C: Zero-purchasing-power reroll ($5 cash, $5 reroll -> $0) unconditionally suppressed with exact 0.0 pi_search!
    st_z = base_state(ante=2, money=5, stake=8, state_name="SHOP")
    st_z.round = 4
    st_z.reroll_cost = 5
    st_z.free_rerolls = 0
    st_z.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    z_slots = enumerate_macro_actions_v4(st_z, phase="SHOP")
    rr_idx = next(sl.slot_idx for sl in z_slots if sl.key == "reroll" and sl.legal)
    adv_m = _ControlledV4Model(logit_by_slot={rr_idx: 8.0, 0: 0.0}, q_by_slot={rr_idx: 0.99, 0: 0.10})
    for sd in range(25):
        ctx_z = V4SolverContext(
            model=adv_m, n_sim_samples=6, booster_draws=4, reroll_draws=4,
            q_weight=0.25, pol_weight=0.05, eval_mode=(sd == 0), rng=random.Random(7000 + sd),
        )
        dec_z = solve_shop_v4(st_z, ctx_z)
        assert dec_z.action == "next_round"
        assert ctx_z.last_result is not None
        _assert_valid_v4_result(ctx_z.last_result, "SHOP")
        assert float(ctx_z.last_result.pi_search[rr_idx]) == 0.0
        # Pure log_pi_old STILL includes suppressed legal reroll!
        assert math.isfinite(float(ctx_z.last_result.log_pi_old[rr_idx])) and float(ctx_z.last_result.log_pi_old[rr_idx]) > -1.0


# ---------------------------------------------------------------------------
# 6. PACK V4: Immolate/Judgement Stratified Eval, Edition-Targeting, Live-Hand, Non-Money Unlocks
# ---------------------------------------------------------------------------


def test_pack_v4_immolate_judgement_edition_targeting_live_hand_and_non_money_unlocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify V4 PACK physics (Immolate 4-branch, Judgement 20-sample, Mega real_c1, Ectoplasm targeting, non-money unlocks)."""
    # Part A: c_immolate 4-branch & c_judgement 20-sample stratified pack evaluation
    st_spec = base_state(ante=2, money=8, stake=8, state_name="SPECTRAL_PACK")
    st_spec.round = 4
    st_spec.pack_type = "Spectral Pack"
    st_spec.pack_choices_left = 1
    st_spec.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_spec.pack_cards = [
        {"index": 1, "sort_id": 1, "key": "c_immolate", "set": "Spectral", "name": "Immolate", "can_select": True},
        {"index": 2, "sort_id": 2, "key": "c_judgement", "set": "Tarot", "name": "Judgement", "can_select": True},
        {"index": 3, "sort_id": 3, "key": "c_sigil", "set": "Spectral", "name": "Sigil", "can_select": True},
        {"index": 4, "sort_id": 4, "key": "c_ouija", "set": "Spectral", "name": "Ouija", "can_select": True},
    ]
    slots_sp = enumerate_macro_actions_v4(st_spec, phase="PACK")
    imm_slot = next(sl for sl in slots_sp if sl.key.endswith(":c_immolate"))
    jdg_slot = next(sl for sl in slots_sp if sl.key.endswith(":c_judgement"))
    sig_slot = next(sl for sl in slots_sp if sl.key.endswith(":c_sigil"))
    oui_slot = next(sl for sl in slots_sp if sl.key.endswith(":c_ouija"))
    assert imm_slot.branches is not None and len(imm_slot.branches) == 4
    assert jdg_slot.branches is not None and len(jdg_slot.branches) == 20
    assert sig_slot.branches is not None and len(sig_slot.branches) == 4
    assert oui_slot.branches is not None and len(oui_slot.branches) == 13
    assert abs(sum(w for w, _ in imm_slot.branches) - 1.0) < 1e-6
    assert abs(sum(w for w, _ in jdg_slot.branches) - 1.0) < 1e-6
    assert abs(sum(w for w, _ in sig_slot.branches) - 1.0) < 1e-6
    assert abs(sum(w for w, _ in oui_slot.branches) - 1.0) < 1e-6

    ctx_sp = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4, eval_mode=True)
    dec_sp = solve_pack_v4(st_spec, ctx_sp)
    assert ctx_sp.last_result is not None
    _assert_valid_v4_result(ctx_sp.last_result, "PACK")
    assert dec_sp.action == "pack_select"
    # Immolate (+$20 + deck thinning) should be strongly valued above pack_skip!
    assert float(ctx_sp.last_result.q_tree[imm_slot.slot_idx]) > float(ctx_sp.last_result.q_tree[0])
    assert float(ctx_sp.last_result.q_tree[jdg_slot.slot_idx]) > float(ctx_sp.last_result.q_tree[0])

    # Part B: Mega Pick-2 exact pre-expansion `real_c1` blocks generator Pick-2 when slots=2
    orig_apply_pk = search_v4.apply_pack_card
    pick2_calls: List[str] = []

    def _spy_apply_pk(s, card, targets=None):
        pick2_calls.append(str(card.get("key") or ""))
        return orig_apply_pk(s, card, targets)

    monkeypatch.setattr(search_v4, "apply_pack_card", _spy_apply_pk)
    st_m2 = base_state(ante=2, money=10, stake=8, state_name="TAROT_PACK")
    st_m2.pack_type = "Arcana Pack"
    st_m2.pack_choices_left = 2
    st_m2.consumable_slots = 2
    st_m2.consumables = []
    st_m2.pack_cards = [
        {"index": 1, "sort_id": 1, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "can_select": True},
        {"index": 2, "sort_id": 2, "key": "c_high_priestess", "set": "Tarot", "name": "The High Priestess", "can_select": True},
    ]
    solve_pack_v4(st_m2, ctx_sp)
    assert pick2_calls == [], f"Expected 0 Pick-2 generator calls when slots=2, got {pick2_calls}"
    monkeypatch.setattr(search_v4, "apply_pack_card", orig_apply_pk)

    # Part C: Edition-targeting `sell_joker` before `c_ectoplasm` (isolate Blueprint for 100% Negative!)
    st_ect = base_state(ante=3, money=12, stake=8, state_name="SPECTRAL_PACK")
    st_ect.pack_type = "Spectral Pack"
    st_ect.pack_choices_left = 1
    st_ect.joker_slots = 5
    st_ect.jokers = [
        make_joker("j_blueprint", index=1, sort_id=1, sell_cost=5, eternal=True),
        make_joker("j_joker", index=2, sort_id=2, sell_cost=2, eternal=False),
    ]
    st_ect.pack_cards = [
        {"index": 1, "sort_id": 10, "key": "c_ectoplasm", "set": "Spectral", "name": "Ectoplasm", "can_select": True},
    ]
    ctx_ect = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, eval_mode=True)
    solve_pack_v4(st_ect, ctx_ect)
    res_ect = ctx_ect.last_result
    assert res_ect is not None
    _assert_valid_v4_result(res_ect, "PACK")
    sell_j_idx = next(sl.slot_idx for sl in res_ect.slots if sl.act_type == ACT_TYPE_MAP["sell_joker"] and sl.legal)
    assert float(res_ect.q_tree[sell_j_idx]) > 0.0

    # Part D: Live-hand `use_held_cons` in PACK (c_hanged_man usable on live hand, while Observatory & c_justice protected!)
    st_lh = base_state(ante=4, money=12, stake=8, state_name="ARCANA_PACK")
    st_lh.round = 10
    st_lh.vouchers = ["v_observatory"]
    st_lh.hands["Pair"].level = 8
    st_lh.hands["Pair"].played = 20
    st_lh.hand = list(st_lh.full_deck[:8])
    st_lh.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_lh.consumable_slots = 3
    st_lh.consumables = [
        ConsumableCard(index=1, sort_id=50, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=51, key="c_justice", set="Tarot", name="Justice", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=3, sort_id=52, key="c_hanged_man", set="Tarot", name="The Hanged Man", cost=3, sell_cost=1, can_use=True),
    ]
    st_lh.pack_type = "Arcana Pack"
    st_lh.pack_choices_left = 1
    st_lh.pack_cards = [
        {"index": 1, "sort_id": 60, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True},
    ]
    ctx_lh = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4, eval_mode=True)
    solve_pack_v4(st_lh, ctx_lh)
    res_lh = ctx_lh.last_result
    assert res_lh is not None
    _assert_valid_v4_result(res_lh, "PACK")
    for sl in res_lh.slots:
        if sl.legal and sl.act_type in (ACT_TYPE_MAP["use_held_cons"], ACT_TYPE_MAP["sell_held_cons"]):
            ck = sl.meta["cons"].key
            if ck in ("c_mercury", "c_justice"):
                assert float(res_lh.pi_search[sl.slot_idx]) == 0.0
            elif ck == "c_hanged_man" and sl.act_type == ACT_TYPE_MAP["use_held_cons"]:
                assert float(res_lh.pi_search[sl.slot_idx]) > 0.0

    # Part E: Non-money in-shop unlock (`j_credit_card` in Buffoon Pack unlocks unaffordable $6 Cavendish on shelf!)
    st_cc = base_state(ante=3, money=0, stake=8, state_name="BUFFOON_PACK")
    st_cc.round = 6
    st_cc.bankrupt_at = 0
    st_cc.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_cc.shop_jokers = [
        ShopItem(index=1, sort_id=701, key="j_cavendish", set="Joker", name="Cavendish", cost=6, rarity=1),
    ]
    st_cc.pack_type = "Buffoon Pack"
    st_cc.pack_choices_left = 1
    st_cc.pack_cards = [
        {"index": 1, "sort_id": 710, "key": "j_credit_card", "set": "Joker", "name": "Credit Card", "rarity": 1, "can_select": True},
        {"index": 2, "sort_id": 711, "key": "j_8_ball", "set": "Joker", "name": "8 Ball", "rarity": 1, "can_select": True},
    ]
    ctx_cc = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, eval_mode=True)
    dec_cc = solve_pack_v4(st_cc, ctx_cc)
    assert ctx_cc.last_result is not None
    cc_idx = next(sl.slot_idx for sl in ctx_cc.last_result.slots if sl.key.endswith(":j_credit_card"))
    b8_idx = next(sl.slot_idx for sl in ctx_cc.last_result.slots if sl.key.endswith(":j_8_ball"))
    assert float(ctx_cc.last_result.q_tree[cc_idx]) > float(ctx_cc.last_result.q_tree[b8_idx])
    assert dec_cc.action == "pack_select" and dec_cc.index == 1

    # Non-money unlock 2: `c_ectoplasm` frees a joker slot so waiting shelf Cavendish becomes buyable!
    st_ec_u = base_state(ante=3, money=10, stake=8, state_name="SPECTRAL_PACK")
    st_ec_u.round = 6
    st_ec_u.joker_slots = 1
    st_ec_u.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_ec_u.shop_jokers = [
        ShopItem(index=1, sort_id=721, key="j_cavendish", set="Joker", name="Cavendish", cost=6, rarity=1),
    ]
    st_ec_u.pack_type = "Spectral Pack"
    st_ec_u.pack_choices_left = 1
    st_ec_u.pack_cards = [
        {"index": 1, "sort_id": 722, "key": "c_ectoplasm", "set": "Spectral", "name": "Ectoplasm", "can_select": True},
    ]
    dec_ecu = solve_pack_v4(st_ec_u, ctx_cc)
    assert ctx_cc.last_result is not None
    ect_idx = next(sl.slot_idx for sl in ctx_cc.last_result.slots if sl.key.endswith(":c_ectoplasm"))
    assert float(ctx_cc.last_result.q_tree[ect_idx]) > float(ctx_cc.last_result.q_tree[0])
    assert dec_ecu.action == "pack_select" and dec_ecu.index == 1

    # Non-money unlock 3: `j_astronomer` makes unaffordable $4 Celestial Pack + $3 primary Planet on shelf FREE ($0)!
    st_ast = base_state(ante=3, money=0, stake=8, state_name="BUFFOON_PACK")
    st_ast.round = 6
    st_ast.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_ast.shop_jokers = [
        ShopItem(index=1, sort_id=731, key="c_mercury", set="Planet", name="Mercury", cost=3),
    ]
    st_ast.shop_boosters = [
        ShopItem(index=1, sort_id=732, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=3),
    ]
    st_ast.pack_type = "Buffoon Pack"
    st_ast.pack_choices_left = 1
    st_ast.pack_cards = [
        {"index": 1, "sort_id": 733, "key": "j_astronomer", "set": "Joker", "name": "Astronomer", "rarity": 2, "can_select": True},
        {"index": 2, "sort_id": 734, "key": "j_8_ball", "set": "Joker", "name": "8 Ball", "rarity": 1, "can_select": True},
    ]
    dec_ast = solve_pack_v4(st_ast, ctx_cc)
    assert ctx_cc.last_result is not None
    ast_idx = next(sl.slot_idx for sl in ctx_cc.last_result.slots if sl.key.endswith(":j_astronomer"))
    b8_a_idx = next(sl.slot_idx for sl in ctx_cc.last_result.slots if sl.key.endswith(":j_8_ball"))
    assert float(ctx_cc.last_result.q_tree[ast_idx]) > float(ctx_cc.last_result.q_tree[b8_a_idx])
    assert dec_ast.action == "pack_select" and dec_ast.index == 1

    # Part F: `j_red_card` pack uses pre-skip root combat (not post-skip +3 Mult)
    st_rc = base_state(ante=2, money=10, stake=8, state_name="ARCANA_PACK")
    st_rc.pack_type = "Arcana Pack"
    st_rc.pack_choices_left = 1
    rc = make_joker("j_red_card", index=1, sort_id=1, sell_cost=2, eternal=True)
    rc.ability = {"mult": 0, "extra": 3}
    st_rc.jokers = [rc]
    st_rc.pack_cards = [{"index": 1, "sort_id": 10, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True}]
    spy_m = _ControlledV4Model()
    ctx_rc = V4SolverContext(model=spy_m, n_sim_samples=10, booster_draws=4, reroll_draws=4, eval_mode=True)
    solve_pack_v4(st_rc, ctx_rc)
    assert len(spy_m.captured_combats) == 1 and spy_m.captured_combats[0] is not None
    pre_c = evaluate_combat(st_rc, n_samples=10, cache=ctx_rc.combat_cache, need_clean=True)
    post_c = evaluate_combat(apply_pack_skip(st_rc), n_samples=10, cache={}, need_clean=True)
    assert abs(float(spy_m.captured_combats[0].mean_next) - float(pre_c.mean_next)) < 1e-6
    assert float(post_c.mean_next) > float(pre_c.mean_next) + 1e-3


# ---------------------------------------------------------------------------
# 7. BLIND_SELECT V4: Diet Cola before Skip, Madness Fodder, Reroll Boss, 2-Step Lookahead
# ---------------------------------------------------------------------------


def test_blind_select_v4_diet_cola_sell_before_skip_and_full_ante_families() -> None:
    """Verify Diet Cola -> tag_double before skip_blind, BLIND_SELECT consumables/reroll_boss, and 2-step lookahead."""
    # Part A: `j_diet_cola` on Ante 1 Small Blind with `tag_investment` ($25 -> $50 with tag_double!)
    st_cola = base_state(ante=1, money=4, stake=8, state_name="BLIND_SELECT")
    st_cola.round = 0
    st_cola.blind_on_deck = "Small"
    st_cola.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 300, "tag_key": "tag_investment"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 450, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 600},
    }
    st_cola.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True),
        make_joker("j_diet_cola", index=2, sort_id=2, sell_cost=3, eternal=False),
    ]
    ctx_c = V4SolverContext(
        model=BootstrapValueV0(), n_sim_samples=10, booster_draws=6, reroll_draws=6,
        q_weight=0.0, pol_weight=0.0, eval_mode=True,
    )
    dec1 = solve_blind_select_v4(st_cola, ctx_c)
    res1 = ctx_c.last_result
    assert res1 is not None
    _assert_valid_v4_result(res1, "BLIND_SELECT")
    cola_slot = next(sl.slot_idx for sl in res1.slots if sl.act_type == ACT_TYPE_MAP["sell_joker"] and sl.meta["joker"].key == "j_diet_cola")
    skip_slot = next(sl.slot_idx for sl in res1.slots if sl.act_type == ACT_TYPE_MAP["skip_blind"])
    assert float(res1.q_tree[cola_slot]) > float(res1.q_tree[skip_slot]) + 1e-4, (
        f"Expected selling j_diet_cola before skip_blind to beat raw skip: cola={res1.q_tree[cola_slot]:.5f} vs skip={res1.q_tree[skip_slot]:.5f}"
    )
    assert dec1.action == "sell_joker" and dec1.index == 2

    # After selling j_diet_cola -> tag_double is now active -> next decision skips Small Blind for 2x Investment ($50)!
    st_after_cola = apply_sell_joker(st_cola, 1)
    assert st_after_cola is not None and "tag_double" in st_after_cola.tags
    dec2 = solve_blind_select_v4(st_after_cola, ctx_c)
    assert dec2.action == "skip_blind"

    # Part B: Holding `c_hermit` at $6 with `v_directors_cut` before lethal `bl_eye` unlocks $10 Boss reroll!
    st_h = base_state(ante=5, money=6, stake=8, state_name="BLIND_SELECT")
    st_h.round = 14
    st_h.vouchers = ["v_directors_cut"]
    st_h.boss_rerolled = False
    st_h.blind_on_deck = "Boss"
    st_h.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000},
        "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500},
        "Boss": {"state": "Select", "key": "bl_eye", "name": "The Eye", "chips_needed": 25000},
    }
    st_h.hands["Pair"].level = 12
    st_h.hands["Pair"].chips = 190
    st_h.hands["Pair"].mult = 14
    st_h.hands["Pair"].played = 25
    st_h.jokers = [
        make_joker("j_sly", index=1, sort_id=1, sell_cost=2, eternal=True),
        make_joker("j_card_sharp", index=2, sort_id=2, sell_cost=3, eternal=True),
        make_joker("j_jolly", index=3, sort_id=3, sell_cost=2, eternal=True),
    ]
    st_h.consumables = [
        ConsumableCard(index=1, sort_id=80, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
    ]
    dec_h = solve_blind_select_v4(st_h, ctx_c)
    assert dec_h.action == "use_consumable" and dec_h.index == 1

    # Part B2: With $12 already in hand before lethal `bl_eye`, `reroll_boss` wins cleanly!
    st_rb = copy.deepcopy(st_h)
    st_rb.money = 12
    st_rb.consumables = []
    dec_rb = solve_blind_select_v4(st_rb, ctx_c)
    assert dec_rb.action == "reroll_boss"

    # Part B3: `j_madness` + non-Eternal fodder on Small Blind -> sell fodder for +$3 before Madness destroys it for $0!
    st_mad = base_state(ante=2, money=12, stake=8, state_name="BLIND_SELECT")
    st_mad.round = 3
    st_mad.blind_on_deck = "Small"
    st_mad.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 800, "tag_key": "tag_garbage"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 1200, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 1600},
    }
    mad = make_joker("j_madness", index=1, sort_id=1, sell_cost=4, eternal=True)
    mad.ability = {"x_mult": 2.5}
    fodder = make_joker("j_8_ball", index=2, sort_id=2, sell_cost=3, eternal=False)
    st_mad.jokers = [mad, fodder]
    dec_mad = solve_blind_select_v4(st_mad, ctx_c)
    assert ctx_c.last_result is not None
    _assert_valid_v4_result(ctx_c.last_result, "BLIND_SELECT")
    sell_f_idx = next(sl.slot_idx for sl in ctx_c.last_result.slots if sl.act_type == ACT_TYPE_MAP["sell_joker"])
    assert float(ctx_c.last_result.q_tree[sell_f_idx]) > float(ctx_c.last_result.q_tree[0]), (
        f"Expected selling doomed Madness fodder to beat select_blind: sell={ctx_c.last_result.q_tree[sell_f_idx]:.5f} vs sel={ctx_c.last_result.q_tree[0]:.5f}"
    )
    assert dec_mad.action == "sell_joker" and dec_mad.index == 2

    # Part C: `reroll_boss` enumerated & evaluated cleanly on Small Blind (without wasting $10 when Boss is harmless!)
    st_sb = base_state(ante=3, money=15, stake=8, state_name="BLIND_SELECT")
    st_sb.round = 6
    st_sb.vouchers = ["v_directors_cut"]
    st_sb.boss_rerolled = False
    st_sb.blind_on_deck = "Small"
    st_sb.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 2800, "tag_key": "tag_garbage"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 4200, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 5600},
    }
    st_sb.jokers = [make_joker("j_photograph", index=1, sort_id=1, eternal=True), make_joker("j_hanging_chad", index=2, sort_id=2, eternal=True)]
    dec_sb = solve_blind_select_v4(st_sb, ctx_c)
    assert ctx_c.last_result is not None
    _assert_valid_v4_result(ctx_c.last_result, "BLIND_SELECT")
    assert dec_sb.action != "reroll_boss"


# ---------------------------------------------------------------------------
# 8. Fresh dc_sig={} In-Place Ability Mutation Safety
# ---------------------------------------------------------------------------


def test_fresh_dc_sig_inplace_ability_mutation_safety() -> None:
    """In-place ability['mult'] mutation across consecutive solve_shop_v4 calls NEVER hits stale dc_sig."""
    st = base_state(ante=4, money=10, stake=8, state_name="SHOP")
    st.round = 10
    st.reroll_cost = 20
    rc = make_joker("j_red_card", index=1, sort_id=1, sell_cost=2, eternal=True)
    rc.ability = {"mult": 3, "extra": 3}
    st.jokers = [rc]

    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=12, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0)
    solve_shop_v4(st, ctx, shop_actions_taken=0)
    assert ctx.last_result is not None
    q_m3 = float(ctx.last_result.q_tree[0])

    rc.ability["mult"] = 9
    solve_shop_v4(st, ctx, shop_actions_taken=1)
    assert ctx.last_result is not None
    q_m9 = float(ctx.last_result.q_tree[0])

    rc.ability["mult"] = 30
    solve_shop_v4(st, ctx, shop_actions_taken=2)
    assert ctx.last_result is not None
    q_m30 = float(ctx.last_result.q_tree[0])

    assert q_m9 > q_m3 + 1e-4, f"Expected stale-free increase mult 3->9, got {q_m3:.5f} -> {q_m9:.5f}"
    assert q_m30 > q_m9 + 1e-3, f"Expected stale-free increase mult 9->30, got {q_m9:.5f} -> {q_m30:.5f}"


# ---------------------------------------------------------------------------
# 9. eval_mode=False Gumbel Sampling & Exact BalatroV4Net log_pi_old Purity
# ---------------------------------------------------------------------------


def test_eval_mode_false_gumbel_sampling_and_v4_net_log_pi_old_purity() -> None:
    """Verify exact GRPO/PPO log_pi_old match vs BalatroV4Net.forward_pqv_tensors and safe Gumbel sampling."""
    torch.manual_seed(42)
    net = BalatroV4Net.from_preset("v4_deep128").eval()

    st = base_state(ante=2, money=12, stake=8, state_name="SHOP")
    st.round = 4
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, eternal=True)]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=10, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=11, key="j_wily", set="Joker", name="Wily Joker", cost=3, rarity=1),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=20, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
    ]

    ctx_eval = V4SolverContext(
        model=net, n_sim_samples=6, booster_draws=4, reroll_draws=4,
        q_weight=0.25, pol_weight=0.015, v_shop_leaf_weight=0.50, eval_mode=True,
    )
    solve_shop_v4(st, ctx_eval)
    res = ctx_eval.last_result
    assert res is not None
    _assert_valid_v4_result(res, "SHOP")

    # Exact GRPO/PPO log_pi_old parity against direct BalatroV4Net.forward_pqv_tensors!
    legal_m = np.array([i < len(res.slots) and res.slots[i].legal for i in range(A_MAX_V4)], dtype=bool)
    with torch.inference_mode():
        b_v4 = encode_v4_states_batch([st])
        pol_t, q_t, vf_t, vs_t, _ = net.forward_pqv_tensors(
            b_v4,
            torch.from_numpy(res.dec_ctx).unsqueeze(0),
            torch.from_numpy(res.act_ints).unsqueeze(0).long(),
            torch.from_numpy(res.act_nums).unsqueeze(0),
            has_sim_mask=torch.zeros((1,), dtype=torch.bool),
        )
        lsm = F.log_softmax(pol_t[0].float().masked_fill(~torch.from_numpy(legal_m), -1e9), dim=-1).numpy()
        assert np.allclose(res.log_pi_old[legal_m], lsm[legal_m], atol=1e-5)
        assert np.allclose(res.q_neural[legal_m], q_t[0].float().numpy()[legal_m], atol=1e-5)
        assert abs(res.v_fast - float(vf_t[0].item())) < 1e-5
        assert abs(res.v_shop - float(vs_t[0].item())) < 1e-5

    # eval_mode=False Gumbel sampling: deterministic per seed, explores across seeds, NEVER picks zero-mass slots!
    picks_a: List[int] = []
    picks_b: List[int] = []
    for sd in range(12):
        ctx_s1 = V4SolverContext(
            model=net, n_sim_samples=6, booster_draws=4, reroll_draws=4,
            q_weight=0.25, pol_weight=0.015, q_temp=0.08, v_shop_leaf_weight=0.0,
            eval_mode=False, rng=random.Random(100 + sd),
        )
        ctx_s2 = V4SolverContext(
            model=net, n_sim_samples=6, booster_draws=4, reroll_draws=4,
            q_weight=0.25, pol_weight=0.015, q_temp=0.08, v_shop_leaf_weight=0.0,
            eval_mode=False, rng=random.Random(100 + sd),
        )
        solve_shop_v4(st, ctx_s1)
        solve_shop_v4(st, ctx_s2)
        assert ctx_s1.last_result is not None and ctx_s2.last_result is not None
        _assert_valid_v4_result(ctx_s1.last_result, "SHOP")
        assert ctx_s1.last_result.chosen_slot_idx == ctx_s2.last_result.chosen_slot_idx
        assert float(ctx_s1.last_result.pi_search[ctx_s1.last_result.chosen_slot_idx]) > 0.0
        picks_a.append(ctx_s1.last_result.chosen_slot_idx)
        picks_b.append(ctx_s2.last_result.chosen_slot_idx)
    assert picks_a == picks_b
    assert len(set(picks_a)) >= 2, f"Expected Gumbel exploration across seeds, got {picks_a}"


# ---------------------------------------------------------------------------
# 10. Full-Game Headless Smoke Tests (Bootstrap + BalatroV4Net) & 2-Game CPU Timing Check
# ---------------------------------------------------------------------------


def test_full_headless_games_smoke_and_2game_cpu_timing() -> None:
    """Run 2 full Bootstrap Gold Stake games (timing check) + 1 BalatroV4Net Gold Stake smoke test."""
    emitted_boot: List[V4SearchResult] = []
    t0 = time.perf_counter()
    for gi, sd in enumerate(("V4_CPU_TIMING_1", "V4_CPU_TIMING_2")):
        ctx_b = V4SolverContext(
            model=BootstrapValueV0(),
            n_sim_samples=10,
            booster_draws=8,
            reroll_draws=10,
            eval_mode=True,
            on_root_result=lambda r, _s: emitted_boot.append(r),
        )
        rec = _run_v4_headless_game(deck="b_yellow", stake=8, seed=sd, ctx=ctx_b)
        assert rec["ante"] >= 1
    dt_2games = time.perf_counter() - t0
    assert len(emitted_boot) >= 4
    assert "BLIND_SELECT" in {r.phase for r in emitted_boot}
    for r in emitted_boot:
        _assert_valid_v4_result(r, r.phase)
    # 2 full headless games on single-threaded CPU must finish comfortably within budget!
    assert dt_2games < 60.0, f"2-game CPU runtime too slow: {dt_2games:.2f}s"

    # Full headless Gold Stake game with live BalatroV4Net (canonical v4_deep128 preset)
    torch.manual_seed(7)
    net = BalatroV4Net.from_preset("v4_deep128").eval()
    emitted_net: List[V4SearchResult] = []
    ctx_n = V4SolverContext(
        model=net,
        n_sim_samples=8,
        booster_draws=6,
        reroll_draws=6,
        q_weight=0.25,
        pol_weight=0.015,
        v_shop_leaf_weight=0.50,
        eval_mode=True,
        on_root_result=lambda r, _s: emitted_net.append(r),
    )
    rec_n = _run_v4_headless_game(deck="b_yellow", stake=8, seed="V4_NET_SMOKE_1", ctx=ctx_n)
    assert rec_n["ante"] >= 1
    assert len(emitted_net) >= 2
    for r in emitted_net:
        _assert_valid_v4_result(r, r.phase)


# ---------------------------------------------------------------------------
# 11. Dedicated Regression Tests for V4-Rev-1-Core Review Findings (Bugs 1-6)
# ---------------------------------------------------------------------------


def test_rev1_bug1_v_shop_grounding_screen_mask_allow_rr0_and_unl_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug 1: Constant/decreasing V_shop & lethal leaves never inflate, screen_u2 masks non-cont, allow_rr0 & unl_only stay grounded."""
    # Part A: Constant v_shop=0.99 on v_blank ($10) + j_8_ball ($4) with $25 cash (reroll continuation exists!)
    # MUST NOT inflate v_blank or j_8_ball above next_round!
    st_const = base_state(ante=3, money=25, stake=8, state_name="SHOP")
    st_const.round = 7
    st_const.reroll_cost = 12
    st_const.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_const.shop_vouchers = [ShopItem(index=1, sort_id=101, key="v_blank", set="Voucher", name="Blank", cost=10)]
    st_const.shop_jokers = [ShopItem(index=1, sort_id=102, key="j_8_ball", set="Joker", name="8 Ball", cost=4, rarity=1)]
    st_const.shop_boosters = []

    const_m = _ControlledV4Model(v_shop_fn=lambda _s: 0.99)
    ctx_c = V4SolverContext(
        model=const_m, n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, eval_mode=True,
    )
    # Disable reroll EV upside so we isolate v_blank / j_8_ball vs next_round!
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [])])
    dec_c = solve_shop_v4(st_const, ctx_c)
    assert dec_c.action == "next_round", f"Constant v_shop=0.99 inflated junk chain: got {dec_c}"

    # Part B: Monotone-decreasing v_shop (0.75 -> 0.65) on v_blank + j_8_ball MUST NOT inflate above next_round!
    dec_m = _ControlledV4Model(v_shop_fn=lambda s: 0.75 if int(s.money) >= 25 else 0.65)
    ctx_dec = V4SolverContext(
        model=dec_m, n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, eval_mode=True,
    )
    assert solve_shop_v4(st_const, ctx_dec).action == "next_round"

    # Part C: Survival-collapse guard — selling carry joker (dropping p_next by >0.15) blocks V_shop leaf lift!
    st_surv = base_state(ante=5, money=12, stake=8, state_name="SHOP")
    st_surv.round = 13
    st_surv.reroll_cost = 5
    st_surv.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=False),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
    ]
    st_surv.shop_vouchers = [ShopItem(index=1, sort_id=201, key="v_blank", set="Voucher", name="Blank", cost=10)]
    st_surv.shop_jokers = [ShopItem(index=1, sort_id=202, key="j_8_ball", set="Joker", name="8 Ball", cost=4, rarity=1)]
    surv_m = _ControlledV4Model(v_shop_fn=lambda s: 0.99 if not any(j.key == "j_photograph" for j in s.jokers) else 0.10)
    ctx_surv = V4SolverContext(
        model=surv_m, n_sim_samples=10, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, eval_mode=True,
    )
    dec_surv = solve_shop_v4(st_surv, ctx_surv)
    assert dec_surv.action != "sell_joker", f"V_shop leaf lift caused carry-sell suicide: {dec_surv}"

    # Part D: Grounded separation for `allow_rr0` & reroll suppression + `unl_only`!
    # Shop has j_8_ball ($4) + j_seance ($6) + held weak c_fool (unl_only) + $25 cash; reroll hits $4 Cavendish!
    # V_shop spikes to 0.98 on depth-2 (j_8_ball -> j_seance, and sell_fool -> j_8_ball), while grounded exit < j_stay!
    cav_item = ShopItem(index=1, sort_id=950, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav_item])])

    st_gr = base_state(ante=3, money=30, stake=8, state_name="SHOP")
    st_gr.round = 6
    st_gr.reroll_cost = 5
    st_gr.last_tarot_planet = ""
    st_gr.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
    ]
    st_gr.consumables = [
        ConsumableCard(index=1, sort_id=301, key="c_fool", set="Tarot", name="The Fool", cost=3, sell_cost=1, can_use=True),
    ]
    st_gr.shop_jokers = [
        ShopItem(index=1, sort_id=302, key="j_8_ball", set="Joker", name="8 Ball", cost=10, rarity=1),
        ShopItem(index=2, sort_id=303, key="j_seance", set="Joker", name="Seance", cost=10, rarity=2),
    ]
    st_gr.shop_vouchers = []
    st_gr.shop_boosters = []

    def _spike_vshop(s: GameState) -> float:
        if any(j.key == "j_8_ball" for j in s.jokers):
            return 0.98
        return 0.20

    # Baseline check at v_shop_leaf_weight=0.0: neither junk item beats j_stay grounded, so reroll is active!
    ctx_gr0 = V4SolverContext(
        model=_ControlledV4Model(v_shop_fn=_spike_vshop), n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    solve_shop_v4(st_gr, ctx_gr0)
    assert ctx_gr0.last_result is not None
    rr_idx0 = next(sl.slot_idx for sl in ctx_gr0.last_result.slots if sl.key == "reroll" and sl.legal)
    assert float(ctx_gr0.last_result.pi_search[rr_idx0]) > 0.0

    # With v_shop_leaf_weight=0.50: V_shop spike lifts j_8_ball at depth-2, YET MUST NOT suppress reroll or bypass unl_only!
    ctx_gr = V4SolverContext(
        model=_ControlledV4Model(v_shop_fn=_spike_vshop), n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, eval_mode=True,
    )
    solve_shop_v4(st_gr, ctx_gr)
    res_gr = ctx_gr.last_result
    assert res_gr is not None
    _assert_valid_v4_result(res_gr, "SHOP")
    rr_idx = next(sl.slot_idx for sl in res_gr.slots if sl.key == "reroll" and sl.legal)
    j8_idx = next(sl.slot_idx for sl in res_gr.slots if sl.key.endswith(":j_8_ball") and sl.legal)
    fool_sell_idx = next(sl.slot_idx for sl in res_gr.slots if sl.key.startswith("sell_cons:") and sl.legal)
    # 0) Confirm j_8_ball genuinely received the V_shop leaf lift (~0.49)
    assert float(res_gr.q_tree[j8_idx]) >= 0.48
    # 1) Reroll MUST NOT be suppressed by V_shop-only speculation on non-persistent j_8_ball!
    assert float(res_gr.pi_search[rr_idx]) > 0.0, "V_shop-only leaf lift wrongly suppressed reroll!"
    assert float(res_gr.q_tree[rr_idx]) > float(res_gr.q_tree[0])
    # 2) unl_only sell_cons(c_fool) MUST STILL be suppressed when only V_shop (not grounded value) lifted it!
    assert float(res_gr.pi_search[fool_sell_idx]) == 0.0, "V_shop-only leaf lift bypassed unl_only suppression!"

    # Part E: Whole-plan screening `screen_u2` masks `v_shop_w * vs_u2` strictly to continuation states (`_has_mid_shop_continuation`).
    st_scr = base_state(ante=3, money=12, stake=8, state_name="SHOP")
    st_scr.round = 6
    st_scr.reroll_cost = 10
    st_scr.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_scr.shop_jokers = [
        ShopItem(index=k, sort_id=400 + k, key=jk, set="Joker", name=jk, cost=6, rarity=1)
        for k, jk in enumerate(("j_sly", "j_wily", "j_clever", "j_devious", "j_crafty", "j_jolly"), start=1)
    ]
    st_scr.shop_vouchers = [ShopItem(index=1, sort_id=420, key="v_blank", set="Voucher", name="Blank", cost=10)]
    st_scr.shop_boosters = []
    # Force screening path (len(u2_states) > u2_cap) with fast_caps=False -> 6*5=30 pairs > 24!
    ctx_scr = V4SolverContext(
        model=_ControlledV4Model(v_shop_fn=lambda _s: 0.99), n_sim_samples=6, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, depth2_k=10, eval_mode=True,
    )
    solve_shop_v4(st_scr, ctx_scr)
    assert ctx_scr.last_result is not None
    _assert_valid_v4_result(ctx_scr.last_result, "SHOP")


def test_rev1_bug2_has_mid_shop_continuation_exact_legality_and_duplicate_cons() -> None:
    """Bug 2: `_has_mid_shop_continuation` checks exact Joker/Consumable/Playing-card legality & enumerates duplicate cons."""
    # 1) 5/5 Eternal jokers + affordable non-negative Joker on shelf (reroll unaffordable) -> False!
    st_et = base_state(ante=3, money=4, stake=8, state_name="SHOP")
    st_et.reroll_cost = 10
    st_et.joker_slots = 5
    st_et.jokers = [make_joker("j_joker", index=k, sort_id=k, sell_cost=2, eternal=True) for k in range(1, 6)]
    st_et.shop_jokers = [ShopItem(index=1, sort_id=10, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    st_et.shop_vouchers = []
    st_et.shop_boosters = []
    assert search_v4._has_mid_shop_continuation(st_et) is False

    # 2) Same 5/5 Eternal jokers + Negative Joker on shelf -> True!
    st_neg = copy.deepcopy(st_et)
    st_neg.shop_jokers[0].edition = "negative"
    assert search_v4._has_mid_shop_continuation(st_neg) is True

    # 3) 5/5 with 1 sellable non-Eternal joker + affordable Joker on shelf -> True!
    st_sw = copy.deepcopy(st_et)
    st_sw.jokers[0].eternal = False
    st_sw.jokers[0].can_sell = True
    assert search_v4._has_mid_shop_continuation(st_sw) is True

    # 4) Full consumables (2/2) + affordable hand-only Tarot (c_chariot) -> False!
    st_cf = base_state(ante=3, money=4, stake=8, state_name="SHOP")
    st_cf.reroll_cost = 10
    st_cf.consumable_slots = 2
    st_cf.consumables = [
        ConsumableCard(index=1, sort_id=21, key="c_chariot", set="Tarot", name="The Chariot", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=22, key="c_chariot", set="Tarot", name="The Chariot", cost=3, sell_cost=1, can_use=True),
    ]
    st_cf.shop_jokers = [ShopItem(index=1, sort_id=23, key="c_justice", set="Tarot", name="Justice", cost=3)]
    assert search_v4._has_mid_shop_continuation(st_cf) is False

    # 5) Full consumables (2/2) + affordable unusable c_emperor (needs open slot!) -> False!
    st_emp = copy.deepcopy(st_cf)
    st_emp.shop_jokers = [ShopItem(index=1, sort_id=24, key="c_emperor", set="Tarot", name="The Emperor", cost=3)]
    assert search_v4._has_mid_shop_continuation(st_emp) is False

    # 6) Full consumables (2/2) + affordable buy_and_use Planet (c_mercury) -> True!
    st_pl = copy.deepcopy(st_cf)
    st_pl.shop_jokers = [ShopItem(index=1, sort_id=25, key="c_mercury", set="Planet", name="Mercury", cost=3)]
    assert search_v4._has_mid_shop_continuation(st_pl) is True

    # 7) Affordable playing card on shelf -> True!
    st_pc = copy.deepcopy(st_cf)
    st_pc.shop_jokers = [
        ShopItem(index=1, sort_id=26, key="c_base", set="Default", name="Ace of Spades", cost=2, card=copy.copy(st_pc.full_deck[0]))
    ]
    assert search_v4._has_mid_shop_continuation(st_pc) is True

    # 8) Duplicate held consumables (index 0 un-usable, index 1 usable) uses enumerate cleanly!
    st_dup = base_state(ante=3, money=0, stake=8, state_name="SHOP")
    st_dup.reroll_cost = 10
    c_dup = ConsumableCard(index=1, sort_id=31, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True)
    st_dup.consumables = [c_dup, copy.copy(c_dup)]
    assert search_v4._has_mid_shop_continuation(st_dup) is True


def test_rev1_bug3_blind_select_blue_seal_yardstick_symmetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug 3: Small/Big reroll_boss, sell_joker, use_held_cons, sell_held_cons all use include_blue_seal=True."""
    orig_win = search_v4.apply_blind_win_transition_v4
    bs_flags: List[bool] = []

    def _spy_win(state, slot=None, hands_saved=0.0, *, include_blue_seal=False):
        bs_flags.append(bool(include_blue_seal))
        return orig_win(state, slot, hands_saved, include_blue_seal=include_blue_seal)

    monkeypatch.setattr(search_v4, "apply_blind_win_transition_v4", _spy_win)

    st = base_state(ante=3, money=15, stake=8, state_name="BLIND_SELECT")
    st.round = 6
    st.vouchers = ["v_directors_cut"]
    st.boss_rerolled = False
    st.blind_on_deck = "Small"
    st.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 2800, "tag_key": "tag_garbage"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 4200, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 5600},
    }
    # Load deck with Blue Seals so include_blue_seal=False vs True creates a huge yardstick mismatch!
    for c in st.full_deck[:12]:
        c.seal = "Blue"
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=False),
    ]
    st.consumable_slots = 2
    st.consumables = [
        ConsumableCard(index=1, sort_id=41, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
    ]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0)
    dec = solve_blind_select_v4(st, ctx)
    assert len(bs_flags) >= 4
    assert all(bs_flags), f"Expected all BLIND_SELECT win transitions to pass include_blue_seal=True, got {bs_flags}"
    # Using held c_mercury on a Blue Seal deck (frees consumable slot for Blue Seal AND levels Pair!) must cleanly beat select_blind!
    assert dec.action == "use_consumable" and dec.index == 1


def test_rev1_bug4_survival_safety_ceiling_vs_sharp_policy_logits() -> None:
    """Bug 4: Sharp policy logits NEVER cause a gap > 0.20 lethal blunder to beat safe actions, while log_pi_old stays 100% pure."""
    st = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    st.round = 7
    st.shop_jokers = [
        ShopItem(index=1, sort_id=11, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=12, key="j_wily", set="Joker", name="Wily Joker", cost=3, rarity=1),
    ]
    slots = enumerate_macro_actions_v4(st, phase="SHOP")
    legal_idxs = [i for i, sl in enumerate(slots) if sl.legal]
    exit_idx, suic_idx = legal_idxs[0], legal_idxs[1]

    q_tree = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree[exit_idx] = 0.85
    q_tree[suic_idx] = 0.10  # gap = 0.75 > 0.20 lethal blunder!
    for a in legal_idxs[2:]:
        q_tree[a] = 0.10

    # Adversarial sharp policy logits (+25 on lethal blunder, -25 on safe exit -> 50-nat log_pi_old swing!)
    logits = np.full(A_MAX_V4, -1e4, dtype=np.float32)
    for a in legal_idxs:
        logits[a] = -25.0
    logits[suic_idx] = 25.0
    q_neural = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural[exit_idx] = 0.0
    q_neural[suic_idx] = 1.0

    legal_m = np.array([i < len(slots) and slots[i].legal for i in range(A_MAX_V4)], dtype=bool)
    expected_pure_lpi = search_v4._masked_log_softmax(logits, legal_m)

    for qw, pw in ((0.0, 0.05), (0.25, 0.05), (0.25, 0.015)):
        ctx = V4SolverContext(model=BootstrapValueV0(), q_weight=qw, pol_weight=pw, q_temp=0.015, eval_mode=True)
        res = _fuse_v4_policy_q(
            state=st,
            phase="SHOP",
            slots=slots,
            q_tree=q_tree,
            dec_ctx=np.zeros(DEC_CTX_V4, dtype=np.float32),
            act_ints=np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32),
            act_nums=np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32),
            exit_idx=exit_idx,
            eps_exit=0.0,
            suppressed=set(),
            ctx=ctx,
            policy_logits=logits,
            q_neural_raw=q_neural,
            v_fast=0.50,
            v_shop=0.50,
            has_q_head=(qw > 0.0),
        )
        _assert_valid_v4_result(res, "SHOP")
        assert res.chosen_slot_idx == exit_idx, f"Sharp policy logits caused lethal blunder for qw={qw}, pw={pw}"
        assert float(res.pi_search[exit_idx]) > 0.99, f"Expected safe pi_search > 0.99, got {res.pi_search[exit_idx]:.5f}"
        # V4SearchResult.log_pi_old MUST remain 100% pure _masked_log_softmax(policy_logits, legal_mask)!
        assert np.allclose(res.log_pi_old[legal_m], expected_pure_lpi[legal_m], atol=1e-5)


def test_rev1_bug5_pack_held_ouija_strided_sampling_covers_all_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug 5: Held `c_ouija` in live-hand PACK uses even strided sampling + full 13-rank CRN (never drops ranks 6..Ace)."""
    seen_ranks_in_pack_cont: Set[int] = set()
    orig_apply_v4 = search_v4._apply_pack_card_v4_branches

    def _spy_apply_v4(st: GameState, card: Dict[str, Any]):
        if st.hand:
            ranks = {int(c.rank_id) for c in st.hand}
            if len(ranks) == 1:
                seen_ranks_in_pack_cont.update(ranks)
        return orig_apply_v4(st, card)

    monkeypatch.setattr(search_v4, "_apply_pack_card_v4_branches", _spy_apply_v4)

    st = base_state(ante=3, money=10, stake=8, state_name="ARCANA_PACK")
    st.round = 6
    st.hand = list(st.full_deck[:8])
    st.pack_type = "Arcana Pack"
    st.pack_choices_left = 1
    st.jokers = [make_joker("j_baron", index=1, sort_id=1, sell_cost=4, eternal=True)]
    st.consumables = [
        ConsumableCard(index=1, sort_id=50, key="c_ouija", set="Spectral", name="Ouija", cost=4, sell_cost=2, can_use=True),
    ]
    st.pack_cards = [
        {"index": 1, "sort_id": 51, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True},
    ]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4, eval_mode=True)
    solve_pack_v4(st, ctx)
    assert ctx.last_result is not None
    _assert_valid_v4_result(ctx.last_result, "PACK")
    # Strided sampling across 13 ranks (2..14) MUST cover low, mid, AND high/face/Ace ranks (never truncated to 2..5)!
    assert any(r >= 11 for r in seen_ranks_in_pack_cont), f"Expected face/Ace ranks >= 11 in strided Ouija, got {sorted(seen_ranks_in_pack_cont)}"
    assert any(r <= 5 for r in seen_ranks_in_pack_cont), f"Expected low ranks <= 5 in strided Ouija, got {sorted(seen_ranks_in_pack_cont)}"
    assert len(seen_ranks_in_pack_cont) == 6, f"Expected 6 strided Ouija ranks, got {sorted(seen_ranks_in_pack_cont)}"


def test_rev1_bug6_pack_rem_j_tarot_card_mega_preview_and_small_big_reroll_blind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug 6: Post-pack rem_j expands Tarot/Playing cards & passes hs_stay; Mega Pick-2 previews highlight Tarots; Small/Big reroll_boss preserves state.blind."""
    # Part A: Post-pack `rem_j` unlock expands Tarot (c_immolate / c_hermit) & Playing cards AND forwards `hs_stay`!
    seen_hs: List[float] = []
    orig_ebr = search_v4._eval_boosters_and_reroll_v4

    def _spy_ebr(*args, **kwargs):
        seen_hs.append(float(kwargs.get("hs_stay", -999.0)))
        return orig_ebr(*args, **kwargs)

    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", _spy_ebr)

    st_p = base_state(ante=3, money=0, stake=8, state_name="BUFFOON_PACK")
    st_p.round = 6
    st_p.bankrupt_at = 0
    st_p.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    poly_king = copy.copy(st_p.full_deck[0])
    poly_king.rank, poly_king.rank_id, poly_king.base_chips = "King", 13, 10
    poly_king.enhancement, poly_king.edition, poly_king.seal = "m_glass", "polychrome", "Red"
    st_p.shop_jokers = [
        ShopItem(index=1, sort_id=601, key="c_immolate", set="Spectral", name="Immolate", cost=4),
        ShopItem(index=2, sort_id=602, key="c_base", set="Enhanced", name="Glass King", cost=3, card=poly_king),
    ]
    st_p.pack_type = "Buffoon Pack"
    st_p.pack_choices_left = 1
    st_p.pack_cards = [
        {"index": 1, "sort_id": 603, "key": "j_credit_card", "set": "Joker", "name": "Credit Card", "rarity": 1, "can_select": True},
        {"index": 2, "sort_id": 604, "key": "j_8_ball", "set": "Joker", "name": "8 Ball", "rarity": 1, "can_select": True},
    ]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4, eval_mode=True)
    dec_p = solve_pack_v4(st_p, ctx)
    assert seen_hs and all(h >= 0.0 for h in seen_hs), f"Expected hs_stay forwarded to _eval_boosters_and_reroll_v4, got {seen_hs}"
    assert ctx.last_result is not None
    cc_idx = next(sl.slot_idx for sl in ctx.last_result.slots if sl.key.endswith(":j_credit_card"))
    b8_idx = next(sl.slot_idx for sl in ctx.last_result.slots if sl.key.endswith(":j_8_ball"))
    assert float(ctx.last_result.q_tree[cc_idx]) > float(ctx.last_result.q_tree[b8_idx])
    assert dec_p.action == "pack_select" and dec_p.index == 1
    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", orig_ebr)

    # Part B: Mega Pick-2 with `_TAROT_HIGHLIGHT` (`c_death`/`c_chariot`) when `not state.hand` calls `expand_hand_preview_branches`!
    hp_keys: List[str] = []
    orig_hp = search_v4.expand_hand_preview_branches

    def _spy_hp(st_x, key, cset, **kwargs):
        hp_keys.append(str(key))
        return orig_hp(st_x, key, cset, **kwargs)

    monkeypatch.setattr(search_v4, "expand_hand_preview_branches", _spy_hp)
    st_mega = base_state(ante=2, money=10, stake=8, state_name="ARCANA_PACK")
    st_mega.hand = []
    st_mega.pack_type = "Arcana Pack"
    st_mega.pack_choices_left = 2
    st_mega.pack_cards = [
        {"index": 1, "sort_id": 610, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
        {"index": 2, "sort_id": 611, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "can_select": True},
    ]
    solve_pack_v4(st_mega, ctx)
    assert "c_chariot" in hp_keys, f"Expected expand_hand_preview_branches called for Mega Pick-2 c_chariot, got {hp_keys}"
    monkeypatch.setattr(search_v4, "expand_hand_preview_branches", orig_hp)

    # Part C: Small/Big `reroll_boss` restores `sr.blind = state.blind` even if `state.blind.boss` is stale True!
    seen_rr_blinds: List[Tuple[str, bool]] = []
    orig_fight = search_v4._eval_j_fight_batch_v4

    def _spy_fight(states_in, *args, **kwargs):
        for s_in in states_in:
            if s_in.boss_rerolled:
                seen_rr_blinds.append((str(s_in.blind.key), bool(s_in.blind.boss)))
        return orig_fight(states_in, *args, **kwargs)

    monkeypatch.setattr(search_v4, "_eval_j_fight_batch_v4", _spy_fight)
    st_sb = base_state(ante=3, money=15, stake=8, state_name="BLIND_SELECT")
    st_sb.round = 6
    st_sb.vouchers = ["v_directors_cut"]
    st_sb.boss_rerolled = False
    st_sb.blind_on_deck = "Small"
    # Simulate stale previous-Ante defeated Boss still sitting on `st_sb.blind`!
    st_sb.blind.key = "bl_hook"
    st_sb.blind.name = "The Hook"
    st_sb.blind.boss = True
    st_sb.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 2800, "tag_key": "tag_garbage"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 4200, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_eye", "name": "The Eye", "chips_needed": 5600},
    }
    solve_blind_select_v4(st_sb, ctx)
    assert seen_rr_blinds, "Expected Small Blind reroll_boss states evaluated"
    assert all(bk == "bl_hook" for bk, _ in seen_rr_blinds), (
        f"Small Blind reroll_boss overwrote sr.blind instead of preserving state.blind: {seen_rr_blinds}"
    )


def test_eval_mega_2nd_v4_buffoon_and_spectral_packs_no_typeerror() -> None:
    """Regression: `_eval_mega_2nd_v4` extends `top_c1s` with `[:2]` inside `.extend([...][:2])` on Mega Buffoon/Spectral Packs."""
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=6, reroll_draws=4, eval_mode=True)
    for key, name, extra in (
        ("p_buffoon_mega_1", "Mega Buffoon Pack", 4),
        ("p_spectral_mega_1", "Mega Spectral Pack", 4),
    ):
        st = base_state(ante=3, money=25, stake=8, state_name="SHOP")
        st.round = 6
        st.jokers = [make_joker("j_sly", index=1, sort_id=1, sell_cost=2)]
        st.shop_jokers = [
            ShopItem(index=1, sort_id=701, key="j_joker", set="Joker", name="Joker", cost=2, rarity=1),
        ]
        st.shop_boosters = [
            ShopItem(index=1, sort_id=702, key=key, set="Booster", name=name, cost=8, choose=2, extra=extra),
        ]
        dec = solve_shop_v4(st, ctx)
        assert dec is not None
        assert ctx.last_result is not None
        _assert_valid_v4_result(ctx.last_result, "SHOP")
        b_slot = next((sl.slot_idx for sl in ctx.last_result.slots if sl.key.startswith("buy_booster:") and sl.legal), None)
        assert b_slot is not None and math.isfinite(float(ctx.last_result.q_tree[b_slot]))


def test_eval_skip_blind_ante8_small_investment_tag_no_unbound_error() -> None:
    """Regression: Ante 8 Small Blind with `tag_investment` takes the `else` branch and must not raise UnboundLocalError on `j_sk`."""
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4, eval_mode=True)
    st = base_state(ante=8, money=20, stake=8, state_name="BLIND_SELECT")
    st.round = 21
    st.blind_on_deck = "Small"
    st.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1),
        make_joker("j_blueprint", index=2, sort_id=2),
        make_joker("j_abstract", index=3, sort_id=3),
    ]
    st.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 110000, "tag_key": "tag_investment"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 1000, "tag_key": "tag_coupon"},
        "Boss": {"state": "Upcoming", "key": "bl_final_vessel", "name": "Violet Vessel", "chips_needed": 5000},
    }
    dec = solve_blind_select_v4(st, ctx)
    assert dec is not None
    assert ctx.last_result is not None
    _assert_valid_v4_result(ctx.last_result, "BLIND_SELECT")


# ---------------------------------------------------------------------------
# 12. Wave 14 Search-Ceiling, Survival-Safe Fusion, Speedup & Whole-Shop Synergy Regressions
# ---------------------------------------------------------------------------


def test_w14_bug1_blind_select_zero_phantom_lift_and_boss_rr_symmetry() -> None:
    """W14 Bug #1: `sel_lift_after_win` uses exact `v_after - j_win_0` (never sells j_mail/j_castle when j_fight > j_trans)."""

    class _HigherCurrentBlindModel:
        """Deterministic model where V_cond on current Small blind exceeds post-win Big/Boss V_cond,
        and small extra cash (+$3 from selling j_mail/j_castle) nudges post-win V_cond up slightly."""

        def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
            return np.array([min(0.95, 0.50 + 0.005 * max(0, int(s.money))) for s in states], dtype=np.float32)

        def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
            out = []
            for s, _c in pairs:
                on_small = s.blind_on_deck == "Small"
                has_econ = any(j.key in ("j_mail", "j_castle") for j in s.jokers)
                if on_small:
                    val = 0.86 if has_econ else 0.78
                else:
                    # Post-win Big Blind: strictly lower than current Small V_cond (0.55 vs 0.86),
                    # with +0.02 cash lift if sold!
                    val = 0.54 + (0.02 if not has_econ else 0.0) + 0.002 * min(20, max(0, int(s.money)))
                out.append(val)
            return np.array(out, dtype=np.float32)

    for econ_key, econ_name in (("j_mail", "Mail-In Rebate"), ("j_castle", "Castle")):
        st = base_state(ante=2, money=8, stake=8, state_name="BLIND_SELECT")
        st.round = 3
        st.blind_on_deck = "Small"
        st.blind_choices = {
            "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 600, "tag_key": "tag_garbage"},
            "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 900, "tag_key": "tag_handy"},
            "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 1200},
        }
        st.hands["Pair"].level = 6
        st.hands["Pair"].chips = 100
        st.hands["Pair"].mult = 8
        st.jokers = [
            make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
            make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
            make_joker(econ_key, index=3, sort_id=3, sell_cost=3, eternal=False),
        ]
        ctx = V4SolverContext(
            model=_HigherCurrentBlindModel(), n_sim_samples=8, booster_draws=4, reroll_draws=4,
            q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
        )
        # Verify 3-tuple return `(j_sel, j_win, v_after)` directly
        sc: Dict[Any, Any] = {}
        j_fulls, _, c_sel = _eval_j_full_batch_v4([st], ctx, 8, sig_cache=sc)
        j_sel, j_win, v_after = search_v4._eval_select_blind_full_ante_v4(
            st, "Small", float(j_fulls[0]), c_sel[0], ctx, sc, 8, False
        )
        assert j_sel > float(c_sel[0].p_next) * v_after + 0.10, "Test precondition: j_fight must exceed j_trans"
        true_lift = max(0.0, v_after - j_win)
        phantom_lift = max(0.0, (j_sel / max(1e-4, float(c_sel[0].p_next))) - j_win)
        assert phantom_lift > true_lift + 0.10

        dec = solve_blind_select_v4(st, ctx)
        assert ctx.last_result is not None
        _assert_valid_v4_result(ctx.last_result, "BLIND_SELECT")
        assert dec.action == "select_blind", f"Phantom sel_lift caused wrongful {econ_key} sell: got {dec}"
        sell_idx = next(sl.slot_idx for sl in ctx.last_result.slots if sl.act_type == ACT_TYPE_MAP["sell_joker"] and sl.legal)
        assert float(ctx.last_result.q_tree[0]) > float(ctx.last_result.q_tree[sell_idx]) + 0.02

    # Boss-reroll yardstick symmetry on Small Blind with v_directors_cut & lethal upcoming bl_eye:
    # Root select_blind uses _eval_j_full_batch_v4 (same yardstick as aux_flat), so keeping a useful joker beats selling it!
    st_sym = base_state(ante=5, money=12, stake=8, state_name="BLIND_SELECT")
    st_sym.round = 12
    st_sym.vouchers = ["v_directors_cut"]
    st_sym.boss_rerolled = False
    st_sym.blind_on_deck = "Small"
    st_sym.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000, "tag_key": "tag_garbage"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_eye", "name": "The Eye", "chips_needed": 25000},
    }
    st_sym.hands["Pair"].level = 12
    st_sym.hands["Pair"].chips = 190
    st_sym.hands["Pair"].mult = 14
    st_sym.hands["Pair"].played = 25
    st_sym.jokers = [
        make_joker("j_sly", index=1, sort_id=1, sell_cost=2, eternal=True),
        make_joker("j_card_sharp", index=2, sort_id=2, sell_cost=3, eternal=True),
        make_joker("j_jolly", index=3, sort_id=3, sell_cost=2, eternal=False),
    ]
    ctx_sym = V4SolverContext(
        model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    dec_sym = solve_blind_select_v4(st_sym, ctx_sym)
    assert dec_sym.action != "sell_joker", f"Asymmetric Boss-reroll yardstick caused wrongful sell: {dec_sym}"


def test_w14_bug2_v_shop_convex_blend_high_j_exit_and_fast_u2_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    """W14 Bug #2: Convex V_shop blend lifts continuation leaves even when j_exit >= 0.50 & u2 screening never calls PQV."""

    class _HighExitBase:
        def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
            return np.full((len(states),), 0.60, dtype=np.float32)

        def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
            return np.full((len(pairs),), 0.62, dtype=np.float32)

    st = base_state(ante=2, money=22, stake=8, state_name="SHOP")
    st.round = 4
    st.reroll_cost = 5
    st.hands["Pair"].level = 8
    st.hands["Pair"].chips = 130
    st.hands["Pair"].mult = 10
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
    ]
    st.shop_vouchers = [
        ShopItem(index=1, sort_id=101, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10),
    ]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=102, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=103, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]

    def _vs_hi(s: GameState) -> float:
        return 0.96 if ("v_clearance_sale" in s.vouchers and any(j.key == "j_sly" for j in s.jokers)) else 0.20

    model = _ControlledV4Model(v_shop_fn=_vs_hi, base_model=_HighExitBase())
    ctx_off = V4SolverContext(
        model=model, n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    solve_shop_v4(st, ctx_off)
    assert ctx_off.last_result is not None
    v_slot = next(sl.slot_idx for sl in ctx_off.last_result.slots if sl.key.startswith("buy_voucher:") and sl.legal)
    q_off = float(ctx_off.last_result.q_tree[v_slot])
    assert q_off >= 0.55, f"Expected high baseline j_exit >= 0.55, got {q_off:.5f}"

    ctx_on = V4SolverContext(
        model=model, n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, eval_mode=True,
    )
    solve_shop_v4(st, ctx_on)
    assert ctx_on.last_result is not None
    _assert_valid_v4_result(ctx_on.last_result, "SHOP")
    q_on = float(ctx_on.last_result.q_tree[v_slot])
    # Old broken `max(j_exit, 0.50 * 0.96)` gave 0.0 lift when j_exit >= 0.50; convex lift gives ~0.62 + 0.5*(0.96-0.62) = 0.79!
    assert q_on >= 0.75, f"Expected convex V_shop blend >= 0.75 at j_exit>=0.55, got {q_on:.5f} (off={q_off:.5f})"
    assert q_on > q_off + 0.12

    # Fast u2 screening: _score_v_shop_batch is NEVER called on unscreened u2_states (> u2_cap=24)!
    orig_vs_batch = search_v4._score_v_shop_batch
    vs_batch_lens: List[int] = []

    def _spy_vs_batch(states_in, ctx_in, shop_steps=1, combats=None):
        vs_batch_lens.append(len(states_in))
        assert combats is not None and len(combats) == len(states_in) and all(c is not None for c in combats)
        return orig_vs_batch(states_in, ctx_in, shop_steps=shop_steps, combats=combats)

    monkeypatch.setattr(search_v4, "_score_v_shop_batch", _spy_vs_batch)
    st_many = base_state(ante=3, money=30, stake=8, state_name="SHOP")
    st_many.round = 6
    st_many.reroll_cost = 5
    st_many.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_many.shop_jokers = [
        ShopItem(index=k, sort_id=400 + k, key=jk, set="Joker", name=jk, cost=3, rarity=1)
        for k, jk in enumerate(("j_sly", "j_wily", "j_clever", "j_devious", "j_crafty", "j_jolly", "j_zany"), start=1)
    ]
    st_many.shop_vouchers = [ShopItem(index=1, sort_id=420, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)]
    st_many.shop_boosters = []
    ctx_many = V4SolverContext(
        model=_ControlledV4Model(v_shop_fn=lambda _s: 0.90),
        n_sim_samples=6, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, depth2_k=10, eval_mode=True,
    )
    solve_shop_v4(st_many, ctx_many)
    assert vs_batch_lens and all(n <= 24 for n in vs_batch_lens), f"Unscreened u2_states passed to _score_v_shop_batch: {vs_batch_lens}"


def test_w14_bug3_fuse_survival_safe_p_eff_override_vs_lethal_block() -> None:
    """W14 Bug #3: `_fuse_v4_policy_q` with `p_eff` allows survival-safe >0.20 long-horizon play while blocking lethal drops."""
    st = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    st.round = 7
    st.shop_vouchers = [ShopItem(index=1, sort_id=11, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10)]
    st.shop_jokers = [ShopItem(index=1, sort_id=12, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    slots = enumerate_macro_actions_v4(st, phase="SHOP")
    legal_idxs = [i for i, sl in enumerate(slots) if sl.legal]
    exit_idx, long_idx, lethal_idx = legal_idxs[0], legal_idxs[1], legal_idxs[2]

    dec_ctx = np.zeros(DEC_CTX_V4, dtype=np.float32)
    act_ints = np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32)
    act_nums = np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32)

    q_tree = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree[exit_idx] = 0.80
    q_tree[long_idx] = 0.71    # gap = 0.09 <= 0.10 strategic band!
    q_tree[lethal_idx] = 0.71  # identical gap = 0.09, but TRUE combat survival drops!

    # Part A: Survival-safe `p_eff` (0.92 vs best 0.95 -> drop 0.03 <= 0.15) within strategic band allows Q_theta + pi_theta to pick long-horizon play!
    q_neural = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural[exit_idx] = 0.40
    q_neural[long_idx] = 0.98
    q_neural[lethal_idx] = 1.00
    logits = np.full(A_MAX_V4, -1e4, dtype=np.float32)
    for a in legal_idxs:
        logits[a] = 0.0
    logits[long_idx] = 3.0
    logits[lethal_idx] = 25.0  # Adversarial sharp policy logit on lethal slot!

    p_eff = np.full(A_MAX_V4, np.nan, dtype=np.float32)
    for a in legal_idxs:
        p_eff[a] = 0.90
    p_eff[exit_idx] = 0.95
    p_eff[long_idx] = 0.92     # Survival-safe!
    p_eff[lethal_idx] = 0.40   # Lethal combat drop (> 0.15 below 0.95)!

    ctx = V4SolverContext(model=BootstrapValueV0(), q_weight=0.45, pol_weight=0.05, q_temp=0.015, eval_mode=True)
    res = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=q_tree,
        dec_ctx=dec_ctx, act_ints=act_ints, act_nums=act_nums,
        exit_idx=exit_idx, eps_exit=0.0, suppressed=set(), ctx=ctx,
        policy_logits=logits, q_neural_raw=q_neural, v_fast=0.60, v_shop=0.60, has_q_head=True,
        p_eff=p_eff,
    )
    _assert_valid_v4_result(res, "SHOP")
    assert res.chosen_slot_idx == long_idx, f"Expected survival-safe long-horizon override, got slot {res.chosen_slot_idx}"
    assert abs(float(res.q_blend[long_idx]) - (0.55 * 0.71 + 0.45 * 0.98)) < 1e-5
    # Lethal slot STILL hard-blocked despite q_neural=1.0 and logit=+25.0!
    assert float(res.q_blend[lethal_idx]) < float(res.q_blend[long_idx])
    assert float(res.pi_search[lethal_idx]) < 0.01

    # Part B: Absolute combat danger (`p_eff[a] < 0.25 and p_best_eff >= 0.50`) and NaN fallback STILL hard-block!
    q_tree_b = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree_b[exit_idx] = 0.80
    q_tree_b[long_idx] = 0.54    # gap = 0.26 > 0.20 (NaN fallback -> hard guard)
    q_tree_b[lethal_idx] = 0.54
    p_eff_b = np.full(A_MAX_V4, np.nan, dtype=np.float32)
    p_eff_b[exit_idx] = 0.55
    p_eff_b[long_idx] = np.nan    # Unknown -> conservative fallback to gap > 0.20 hard guard
    p_eff_b[lethal_idx] = 0.22    # < 0.25 while p_best_eff >= 0.50 -> hard guard!
    q_neural_b = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural_b[exit_idx] = 0.0
    q_neural_b[long_idx] = 1.0
    q_neural_b[lethal_idx] = 1.0
    res_b = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=q_tree_b,
        dec_ctx=dec_ctx, act_ints=act_ints, act_nums=act_nums,
        exit_idx=exit_idx, eps_exit=0.0, suppressed=set(), ctx=ctx,
        policy_logits=logits, q_neural_raw=q_neural_b, v_fast=0.50, v_shop=0.50, has_q_head=True,
        p_eff=p_eff_b,
    )
    assert res_b.chosen_slot_idx == exit_idx, f"Expected hard survival guard to pick safe exit, got {res_b.chosen_slot_idx}"


def test_w14_bug3_allow_rr0_q_weight_and_small_margin_or_eternal(monkeypatch: pytest.MonkeyPatch) -> None:
    """W14 Bug #3: `allow_rr0` evaluates reroll cleanly when q_weight > 0, shelf joker is Eternal, or margin < 0.02."""
    cav = ShopItem(index=1, sort_id=951, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav])])

    # Case 1: q_weight > 0.0 -> reroll MUST NOT be suppressed even with a strong non-persistent shelf item!
    st1 = base_state(ante=3, money=25, stake=8, state_name="SHOP")
    st1.round = 6
    st1.reroll_cost = 5
    st1.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st1.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    slots1 = enumerate_macro_actions_v4(st1, phase="SHOP")
    rr_idx1 = next(sl.slot_idx for sl in slots1 if sl.key == "reroll" and sl.legal)
    ctx1 = V4SolverContext(
        model=_ControlledV4Model(q_by_slot={rr_idx1: 0.95}),
        n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.25, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    solve_shop_v4(st1, ctx1)
    assert ctx1.last_result is not None
    _assert_valid_v4_result(ctx1.last_result, "SHOP")
    assert float(ctx1.last_result.pi_search[rr_idx1]) > 0.0, "q_weight > 0.0 wrongly suppressed reroll!"
    assert float(ctx1.last_result.q_tree[rr_idx1]) > float(ctx1.last_result.q_tree[0])

    # Case 2: q_weight == 0.0 with Eternal shelf joker -> reroll MUST NOT be suppressed!
    st2 = copy.deepcopy(st1)
    st2.shop_jokers = [ShopItem(index=1, sort_id=102, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1, eternal=True)]
    ctx2 = V4SolverContext(
        model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    solve_shop_v4(st2, ctx2)
    assert ctx2.last_result is not None
    rr_idx2 = next(sl.slot_idx for sl in ctx2.last_result.slots if sl.key == "reroll" and sl.legal)
    assert float(ctx2.last_result.pi_search[rr_idx2]) > 0.0, "Eternal shelf item wrongly suppressed reroll!"

    # Case 3: q_weight == 0.0 with tiny positive margin (< 0.02) on non-eternal shelf joker -> reroll MUST be evaluated!
    class _TinyMarginModel:
        def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
            out = []
            for s in states:
                has_cav = any(j.key == "j_cavendish" for j in s.jokers)
                has_sly = any(j.key == "j_sly" for j in s.jokers)
                if has_cav:
                    out.append(0.84 if has_sly else 0.86)
                else:
                    out.append(0.505 if has_sly else 0.500)
            return np.array(out, dtype=np.float32)

        def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
            out = []
            for s, _ in pairs:
                if any(j.key == "j_cavendish" for j in s.jokers):
                    out.append(0.86)
                elif any(j.key == "j_sly" for j in s.jokers):
                    out.append(0.505)  # +0.005 < 0.02 margin!
                else:
                    out.append(0.500)
            return np.array(out, dtype=np.float32)

    st3 = copy.deepcopy(st1)
    st3.hands["Pair"].level = 8
    st3.hands["Pair"].chips = 130
    st3.hands["Pair"].mult = 10
    ctx3 = V4SolverContext(
        model=_TinyMarginModel(), n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    dec3 = solve_shop_v4(st3, ctx3)
    assert ctx3.last_result is not None
    rr_idx3 = next(sl.slot_idx for sl in ctx3.last_result.slots if sl.key == "reroll" and sl.legal)
    assert float(ctx3.last_result.pi_search[rr_idx3]) > 0.0, "Tiny margin (< 0.02) item wrongly suppressed reroll!"
    assert dec3.action == "reroll"


def test_w14_step3_general_roots_depth2_multisell_and_pack_combat_cons(monkeypatch: pytest.MonkeyPatch) -> None:
    """W14 Whole-Shop Synergy: general Step-3 roots (non-rental Chaos, v_directors_cut), Depth-2 multi-sell, & PACK c_chariot."""
    # Part A: Non-rental `j_chaos` ($4, rental=False) -> Step-3 free reroll hits $2 Cavendish!
    cav2 = ShopItem(index=1, sort_id=961, key="j_cavendish", set="Joker", name="Cavendish", cost=2, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav2])])

    st_ch = base_state(ante=3, money=6, stake=8, state_name="SHOP")
    st_ch.round = 6
    st_ch.reroll_cost = 5
    st_ch.free_rerolls = 0
    st_ch.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_ch.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_chaos", set="Joker", name="Chaos the Clown", cost=4, rarity=1, rental=False),
    ]
    st_ch.shop_vouchers = []
    st_ch.shop_boosters = []
    ctx_ch = V4SolverContext(
        model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    dec_ch = solve_shop_v4(st_ch, ctx_ch)
    assert ctx_ch.last_result is not None
    ch_slot = next(sl.slot_idx for sl in ctx_ch.last_result.slots if sl.key.endswith(":j_chaos") and sl.legal)
    assert float(ctx_ch.last_result.q_tree[ch_slot]) > float(ctx_ch.last_result.q_tree[0]) + 0.01
    assert dec_ch.action == "buy_joker"

    # Part B: Rule (b) includes `v_directors_cut` ($10) in Step-3 `shelf_roots` with remaining shelf booster (ar_b=False)!
    seen_root_reasons: List[Tuple[str, bool, int]] = []
    orig_ebr = search_v4._eval_boosters_and_reroll_v4

    def _spy_ebr(*args, **kwargs):
        for sr in kwargs.get("shelf_roots", ()):
            seen_root_reasons.append((str(sr[0].decision.reason), bool(sr[7]), len(sr[8])))
        return orig_ebr(*args, **kwargs)

    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", _spy_ebr)
    st_dc = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    st_dc.round = 6
    st_dc.reroll_cost = 5
    st_dc.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_dc.shop_vouchers = [
        ShopItem(index=1, sort_id=201, key="v_directors_cut", set="Voucher", name="Director's Cut", cost=10),
    ]
    st_dc.shop_boosters = [
        ShopItem(index=1, sort_id=202, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]
    st_dc.shop_jokers = []
    solve_shop_v4(st_dc, ctx_ch)
    assert any(r == "voucher v_directors_cut" and (not ar) and nb == 1 for r, ar, nb in seen_root_reasons), (
        f"Expected v_directors_cut in general Step-3 Rule (b) shelf_roots with ar=False and booster, got {seen_root_reasons}"
    )
    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", orig_ebr)

    # Part C: Depth-2 multi-sell ($4 + $3 + $3 = $10) unlocks unaffordable $10 Voucher (`v_antimatter`) at Depth-3!
    st_ms = base_state(ante=3, money=4, stake=8, state_name="SHOP")
    st_ms.round = 6
    st_ms.reroll_cost = 20
    st_ms.joker_slots = 5
    st_ms.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
        make_joker("j_8_ball", index=3, sort_id=3, sell_cost=3, eternal=False),
        make_joker("j_seance", index=4, sort_id=4, sell_cost=3, eternal=False),
    ]
    st_ms.shop_vouchers = [
        ShopItem(index=1, sort_id=301, key="v_antimatter", set="Voucher", name="Antimatter", cost=10),
    ]
    st_ms.shop_jokers = []
    st_ms.shop_boosters = []

    class _AntimatterModel:
        def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
            return np.array([0.92 if "v_antimatter" in s.vouchers else 0.55 for s in states], dtype=np.float32)

        def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
            return np.array([0.92 if "v_antimatter" in s.vouchers else 0.55 for s, _ in pairs], dtype=np.float32)

    ctx_ms = V4SolverContext(
        model=_AntimatterModel(), n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, depth2_k=10, depth3_k=4, eval_mode=True,
    )
    dec_ms = solve_shop_v4(st_ms, ctx_ms)
    assert ctx_ms.last_result is not None
    assert dec_ms.action == "sell_joker" and dec_ms.index in (3, 4), f"Expected Depth-2 multi-sell for Antimatter, got {dec_ms}"

    # Part D: PACK allows held `c_chariot` use (priming `c_fool`) & sell (freeing full slot for `c_emperor`)!
    st_pf = base_state(ante=3, money=10, stake=8, state_name="ARCANA_PACK")
    st_pf.round = 6
    st_pf.hand = list(st_pf.full_deck[:8])
    st_pf.last_tarot_planet = ""
    st_pf.consumable_slots = 2
    st_pf.consumables = [
        ConsumableCard(index=1, sort_id=501, key="c_chariot", set="Tarot", name="The Chariot", cost=3, sell_cost=1, can_use=True),
    ]
    st_pf.pack_type = "Arcana Pack"
    st_pf.pack_choices_left = 1
    st_pf.pack_cards = [
        {"index": 1, "sort_id": 502, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": False},
    ]
    ctx_pk = V4SolverContext(
        model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    solve_pack_v4(st_pf, ctx_pk)
    assert ctx_pk.last_result is not None
    use_ch_slot = next(
        sl.slot_idx for sl in ctx_pk.last_result.slots
        if sl.legal and sl.act_type == ACT_TYPE_MAP["use_held_cons"] and sl.meta["cons"].key == "c_chariot"
    )
    assert float(ctx_pk.last_result.pi_search[use_ch_slot]) > 0.0, "c_chariot use priming c_fool in PACK was suppressed!"

    st_pe = base_state(ante=3, money=10, stake=8, state_name="TAROT_PACK")
    st_pe.round = 6
    st_pe.hand = []
    st_pe.consumable_slots = 2
    st_pe.consumables = [
        ConsumableCard(index=1, sort_id=511, key="c_chariot", set="Tarot", name="The Chariot", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=512, key="c_justice", set="Tarot", name="Justice", cost=3, sell_cost=1, can_use=True),
    ]
    st_pe.pack_type = "Arcana Pack"
    st_pe.pack_choices_left = 1
    st_pe.pack_cards = [
        {"index": 1, "sort_id": 513, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "can_select": False},
    ]
    solve_pack_v4(st_pe, ctx_pk)
    assert ctx_pk.last_result is not None
    sell_ch_slot = next(
        sl.slot_idx for sl in ctx_pk.last_result.slots
        if sl.legal and sl.act_type == ACT_TYPE_MAP["sell_held_cons"] and sl.meta["cons"].key == "c_chariot"
    )
    assert float(ctx_pk.last_result.pi_search[sell_ch_slot]) > 0.0, "c_chariot sell freeing full slot for c_emperor in PACK was suppressed!"


# ---------------------------------------------------------------------------
# 13. Wave 15 Regression Tests (Survival Cliff, Corpse Guard, Step-3 Speed)
# ---------------------------------------------------------------------------


def test_w15_fix1_survival_cliff_low_q_tree_stochastic_thr_and_tag_boss() -> None:
    """W15 Fix 1: `_is_hard_blunder` blocks `p_eff` survival cliffs even at `q_best_tree <= 0.20`, respects 0.25 booster/reroll thr, and guards `tag_boss` vs 0% Boss."""
    st = base_state(ante=6, money=15, stake=8, state_name="SHOP")
    st.round = 16
    st.reroll_cost = 5
    st.shop_vouchers = [ShopItem(index=1, sort_id=11, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10)]
    st.shop_jokers = [ShopItem(index=1, sort_id=12, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=13, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]
    slots = enumerate_macro_actions_v4(st, phase="SHOP")
    exit_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["next_round"])
    booster_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["buy_booster"])
    buy_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["buy_joker"])
    vouch_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["buy_voucher"])

    dec_ctx = np.zeros(DEC_CTX_V4, dtype=np.float32)
    act_ints = np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32)
    act_nums = np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32)
    ctx = V4SolverContext(model=BootstrapValueV0(), q_weight=0.45, pol_weight=0.05, q_temp=0.015, eval_mode=True)

    # Part A: `q_best_tree = 0.12 <= 0.20` — BOTH (0.90 -> 0.45) and (0.56 -> 0.00) cliffs MUST be hard-blocked!
    for p_safe, p_cliff, q_cliff in ((0.90, 0.45, 0.07), (0.56, 0.00, 0.08)):
        q_tree = np.zeros(A_MAX_V4, dtype=np.float32)
        q_tree[exit_idx] = 0.12
        q_tree[buy_idx] = q_cliff
        q_neural = np.zeros(A_MAX_V4, dtype=np.float32)
        q_neural[exit_idx] = 0.02
        q_neural[buy_idx] = 1.00
        logits = np.full(A_MAX_V4, -1e4, dtype=np.float32)
        for sl in slots:
            if sl.legal:
                logits[sl.slot_idx] = -5.0
        logits[exit_idx] = 0.0
        logits[buy_idx] = 25.0  # Adversarial sharp policy spike on cliff!
        p_eff = np.full(A_MAX_V4, 0.0, dtype=np.float32)
        p_eff[exit_idx] = p_safe
        p_eff[buy_idx] = p_cliff
        res = _fuse_v4_policy_q(
            state=st, phase="SHOP", slots=slots, q_tree=q_tree,
            dec_ctx=dec_ctx, act_ints=act_ints, act_nums=act_nums,
            exit_idx=exit_idx, eps_exit=0.0, suppressed=set(), ctx=ctx,
            policy_logits=logits, q_neural_raw=q_neural, v_fast=0.12, v_shop=0.12, has_q_head=True,
            p_eff=p_eff,
        )
        _assert_valid_v4_result(res, "SHOP")
        assert res.chosen_slot_idx == exit_idx, f"Low-q_tree survival cliff {(p_safe, p_cliff)} slipped through: {res.chosen_slot_idx}"
        assert float(res.q_blend[buy_idx]) < float(res.q_blend[exit_idx])
        assert float(res.pi_search[buy_idx]) < 0.01

    # Part B: Survival-safe override at low `q_best_tree = 0.12` AND `0.25` threshold on `buy_booster` vs `0.15` on `buy_voucher`!
    q_tree_b = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree_b[exit_idx] = 0.12
    q_tree_b[booster_idx] = 0.08  # drop 0.20 <= 0.25 -> survival-safe for stochastic booster!
    q_tree_b[vouch_idx] = 0.08    # drop 0.20 > 0.15 -> hard-blocked for deterministic voucher!
    q_neural_b = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural_b[exit_idx] = 0.10
    q_neural_b[booster_idx] = 0.90
    q_neural_b[vouch_idx] = 1.00
    logits_b = np.full(A_MAX_V4, -1e4, dtype=np.float32)
    for sl in slots:
        if sl.legal:
            logits_b[sl.slot_idx] = -5.0
    logits_b[exit_idx] = 0.0
    logits_b[booster_idx] = 2.0
    logits_b[vouch_idx] = 20.0
    p_eff_b = np.full(A_MAX_V4, 0.0, dtype=np.float32)
    p_eff_b[exit_idx] = 0.90
    p_eff_b[booster_idx] = 0.70  # 0.90 - 0.70 = 0.20 <= 0.25 (allowed!)
    p_eff_b[vouch_idx] = 0.70    # 0.90 - 0.70 = 0.20 > 0.15 (blocked!)
    res_b = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=q_tree_b,
        dec_ctx=dec_ctx, act_ints=act_ints, act_nums=act_nums,
        exit_idx=exit_idx, eps_exit=0.0, suppressed=set(), ctx=ctx,
        policy_logits=logits_b, q_neural_raw=q_neural_b, v_fast=0.12, v_shop=0.12, has_q_head=True,
        p_eff=p_eff_b,
    )
    assert res_b.chosen_slot_idx == booster_idx, f"Expected buy_booster (0.20 <= 0.25 thr), got {res_b.chosen_slot_idx}"
    assert float(res_b.q_blend[vouch_idx]) < float(res_b.q_blend[booster_idx])

    # Part C: BLIND_SELECT `skip_blind: tag_boss` vs `select_blind` into unbeatable 0% Boss (`The Eye`)!
    st_bs = base_state(ante=5, money=4, stake=8, state_name="BLIND_SELECT")
    st_bs.round = 13
    st_bs.blind_on_deck = "Big"
    st_bs.hands["High Card"].level = 12
    st_bs.hands["High Card"].chips = 125
    st_bs.hands["High Card"].mult = 12
    st_bs.jokers = [
        make_joker("j_card_sharp", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_stuntman", index=2, sort_id=2, sell_cost=4, eternal=True),
        make_joker("j_cavendish", index=3, sort_id=3, sell_cost=2, eternal=True),
    ]
    st_bs.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 25000, "tag_key": None},
        "Big": {"state": "Select", "key": "bl_big", "name": "Big Blind", "chips_needed": 37500, "tag_key": "tag_boss"},
        "Boss": {"state": "Upcoming", "key": "bl_eye", "name": "The Eye", "chips_needed": 50000, "tag_key": None},
    }
    st_bs.blind.key = "bl_big"
    st_bs.blind.name = "Big Blind"
    st_bs.blind.chips_needed = 37500
    st_bs.blind.boss = False

    bs_slots = enumerate_macro_actions_v4(st_bs, phase="BLIND_SELECT", allow_sells=True)
    bs_exit = next(sl.slot_idx for sl in bs_slots if sl.legal and sl.act_type == ACT_TYPE_MAP["select_blind"])
    bs_skip = next(sl.slot_idx for sl in bs_slots if sl.legal and sl.act_type == ACT_TYPE_MAP["skip_blind"])
    # Adversarial Q_theta & policy trying to veto `tag_boss` skip and march straight into `0%` The Eye!
    adv_bs_model = _ControlledV4Model(
        q_by_slot={bs_exit: 0.99, bs_skip: 0.01},
        logit_by_slot={bs_exit: 20.0, bs_skip: -10.0},
    )
    ctx_bs = V4SolverContext(
        model=adv_bs_model, n_sim_samples=12, booster_draws=4, reroll_draws=4,
        q_weight=0.45, pol_weight=0.05, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    dec_bs = solve_blind_select_v4(st_bs, ctx_bs)
    assert ctx_bs.last_result is not None
    assert float(ctx_bs.last_result.q_tree[bs_skip]) > float(ctx_bs.last_result.q_tree[bs_exit]) + 0.01
    assert dec_bs.action == "skip_blind", f"Adversarial q_neural vetoed tag_boss into 0% The Eye! Got {dec_bs}"


def test_w15_fix2_perished_debuffed_corpse_sell_and_swap_not_blocked() -> None:
    """W15 Fix 2: Selling or swapping a perished debuffed joker (`debuff=True, perishable=True`) is never blocked by low `q_neural`."""
    # Part A: SHOP `sell_joker` of perished debuffed corpse beats `next_round` even under adversarial low `q_neural` & negative logit!
    st = base_state(ante=4, money=10, stake=8, state_name="SHOP")
    st.round = 10
    st.joker_slots = 5
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_blue_joker", index=2, sort_id=2, sell_cost=3, perishable=True, perish_tally=0, debuff=True),
        make_joker("j_sly", index=3, sort_id=3, sell_cost=2, perishable=True, perish_tally=3, debuff=False),
    ]
    st.shop_jokers = []
    st.shop_vouchers = []
    st.shop_boosters = []
    slots = enumerate_macro_actions_v4(st, phase="SHOP", allow_sells=True)
    exit_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["next_round"])
    corpse_sell_idx = next(
        sl.slot_idx for sl in slots
        if sl.legal and sl.act_type == ACT_TYPE_MAP["sell_joker"] and sl.meta.get("victim_idx") == 1
    )
    live_sell_idx = next(
        sl.slot_idx for sl in slots
        if sl.legal and sl.act_type == ACT_TYPE_MAP["sell_joker"] and sl.meta.get("victim_idx") == 2
    )

    dec_ctx = np.zeros(DEC_CTX_V4, dtype=np.float32)
    act_ints = np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32)
    act_nums = np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32)
    q_tree = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree[exit_idx] = 0.50
    q_tree[corpse_sell_idx] = 0.54  # > exit + 0.005
    q_tree[live_sell_idx] = 0.54    # identical q_tree, but victim is ALIVE (`debuff=False`)!
    q_neural = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural[exit_idx] = 0.85
    q_neural[corpse_sell_idx] = 0.05  # Neural blind to debuff -> strongly penalizes selling corpse
    q_neural[live_sell_idx] = 0.05
    logits = np.full(A_MAX_V4, -1e4, dtype=np.float32)
    for sl in slots:
        if sl.legal:
            logits[sl.slot_idx] = 0.0
    logits[exit_idx] = 3.0
    logits[corpse_sell_idx] = -3.0
    logits[live_sell_idx] = -3.0

    ctx = V4SolverContext(model=BootstrapValueV0(), q_weight=0.45, pol_weight=0.015, q_temp=0.015, eval_mode=True)
    res = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=q_tree,
        dec_ctx=dec_ctx, act_ints=act_ints, act_nums=act_nums,
        exit_idx=exit_idx, eps_exit=1e-4, suppressed=set(), ctx=ctx,
        policy_logits=logits, q_neural_raw=q_neural, v_fast=0.50, v_shop=0.50, has_q_head=True,
    )
    _assert_valid_v4_result(res, "SHOP")
    assert res.chosen_slot_idx == corpse_sell_idx, f"Expected perished corpse sell {corpse_sell_idx}, got {res.chosen_slot_idx}"
    assert float(res.q_blend[corpse_sell_idx]) > float(res.q_blend[exit_idx])
    # Live perishable joker (`debuff=False`) MUST NOT be floored!
    assert float(res.q_blend[live_sell_idx]) < float(res.q_blend[exit_idx])
    # Returned `q_neural` and `log_pi_old` MUST remain 100% immutable (raw neural head outputs, never floored)!
    assert abs(float(res.q_neural[corpse_sell_idx]) - 0.05) < 1e-6
    assert abs(float(res.q_neural[exit_idx]) - 0.85) < 1e-6
    legal_m_a = np.array([i < len(slots) and slots[i].legal for i in range(A_MAX_V4)], dtype=bool)
    exp_lp_a = search_v4._masked_log_softmax(logits, legal_m_a)
    assert np.allclose(res.log_pi_old[legal_m_a], exp_lp_a[legal_m_a], atol=1e-6)

    # Part B: SHOP `swap_joker` replacing a perished debuffed corpse is also protected against low `q_neural`!
    st_sw = base_state(ante=4, money=10, stake=8, state_name="SHOP")
    st_sw.round = 10
    st_sw.joker_slots = 2
    st_sw.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_blue_joker", index=2, sort_id=2, sell_cost=3, perishable=True, perish_tally=0, debuff=True),
    ]
    st_sw.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    st_sw.shop_vouchers = []
    st_sw.shop_boosters = []
    slots_sw = enumerate_macro_actions_v4(st_sw, phase="SHOP", allow_sells=True)
    exit_sw = next(sl.slot_idx for sl in slots_sw if sl.legal and sl.act_type == ACT_TYPE_MAP["next_round"])
    swap_corpse_idx = next(
        sl.slot_idx for sl in slots_sw
        if sl.legal and sl.act_type == ACT_TYPE_MAP["swap_joker"] and sl.meta.get("victim_idx") == 1
    )
    q_tree_sw = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree_sw[exit_sw] = 0.45
    q_tree_sw[swap_corpse_idx] = 0.56
    q_neural_sw = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural_sw[exit_sw] = 0.80
    q_neural_sw[swap_corpse_idx] = 0.05
    logits_sw = np.full(A_MAX_V4, -1e4, dtype=np.float32)
    for sl in slots_sw:
        if sl.legal:
            logits_sw[sl.slot_idx] = 0.0
    logits_sw[exit_sw] = 2.0
    logits_sw[swap_corpse_idx] = -2.0
    res_sw = _fuse_v4_policy_q(
        state=st_sw, phase="SHOP", slots=slots_sw, q_tree=q_tree_sw,
        dec_ctx=dec_ctx, act_ints=act_ints, act_nums=act_nums,
        exit_idx=exit_sw, eps_exit=1e-4, suppressed=set(), ctx=ctx,
        policy_logits=logits_sw, q_neural_raw=q_neural_sw, v_fast=0.45, v_shop=0.45, has_q_head=True,
    )
    _assert_valid_v4_result(res_sw, "SHOP")
    assert res_sw.chosen_slot_idx == swap_corpse_idx
    assert float(res_sw.q_blend[swap_corpse_idx]) > float(res_sw.q_blend[exit_sw])
    assert abs(float(res_sw.q_neural[swap_corpse_idx]) - 0.05) < 1e-6
    legal_m_sw = np.array([i < len(slots_sw) and slots_sw[i].legal for i in range(A_MAX_V4)], dtype=bool)
    exp_lp_sw = search_v4._masked_log_softmax(logits_sw, legal_m_sw)
    assert np.allclose(res_sw.log_pi_old[legal_m_sw], exp_lp_sw[legal_m_sw], atol=1e-6)


def test_w15_fix1_tag_boss_yardstick_symmetry_and_suicidal_skip_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """W15 SDD Review Findings 1-3: suicidal `tag_boss` skip stays blocked, non-cliff `tag_boss` uses symmetric `p_next`, positive cliff switches atomically, and `p_boss=None` is safe."""
    st = base_state(ante=5, money=6, stake=8, state_name="BLIND_SELECT")
    st.round = 13
    st.blind_on_deck = "Small"
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 25000, "tag_key": "tag_boss"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 37500, "tag_key": None},
        "Boss": {"state": "Upcoming", "key": "bl_wall", "name": "The Wall", "chips_needed": 100000, "tag_key": None},
    }
    st.blind.key = "bl_small"
    st.blind.name = "Small Blind"
    st.blind.chips_needed = 25000
    st.blind.boss = False

    slots = enumerate_macro_actions_v4(st, phase="BLIND_SELECT", allow_sells=True)
    exit_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["select_blind"])
    skip_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["skip_blind"])

    captured_p_eff: List[np.ndarray] = []
    orig_fuse = search_v4._fuse_v4_policy_q

    def _spy_fuse(*args, **kwargs):
        pe = kwargs.get("p_eff")
        if pe is not None:
            captured_p_eff.append(np.asarray(pe, dtype=np.float32).copy())
        return orig_fuse(*args, **kwargs)

    monkeypatch.setattr(search_v4, "_fuse_v4_policy_q", _spy_fuse)

    def _mk_cs(pn: float, pb: Optional[float], hs: float) -> CombatStats:
        return CombatStats(
            p_next=pn,
            q25_next=1.0,
            mean_next=1.0,
            p_boss=pb,  # type: ignore[arg-type]
            q25_boss=1.0,
            mean_boss=1.0,
            ante8_2x_ratio=0.5,
            ante8_6x_ratio=0.2,
            has_boss_counter=False,
            next_target=25000.0,
            boss_target=100000.0,
            hands_saved=hs,
        )

    def _run_case(
        *,
        p_sel: float,
        p_boss_0: Optional[float],
        j_sel: float,
        p_skip_next: float,
        p_skip_boss: Optional[float],
        j_skip: float,
        q_by_slot: Dict[int, float],
        logit_by_slot: Dict[int, float],
    ):
        captured_p_eff.clear()

        def _fake_eval_batch(states, ctx, n_eff, probe_cons=False, sig_cache=None, shop_batch=False):
            jfs, cs = [], []
            for s in states:
                if s.blind_on_deck == "Small":
                    c = _mk_cs(p_sel, p_boss_0, 1.5)
                    jfs.append(j_sel)
                    cs.append(c)
                else:
                    c = _mk_cs(p_skip_next, p_skip_boss, 1.0)
                    jfs.append(j_skip)
                    cs.append(c)
            return list(jfs), list(jfs), cs

        monkeypatch.setattr(search_v4, "_eval_j_full_batch_v4", _fake_eval_batch)
        monkeypatch.setattr(
            search_v4,
            "_eval_select_blind_full_ante_v4",
            lambda *a, **kw: (j_sel, j_sel, j_sel),
        )
        ctx_case = V4SolverContext(
            model=_ControlledV4Model(q_by_slot=q_by_slot, logit_by_slot=logit_by_slot),
            n_sim_samples=8,
            booster_draws=4,
            reroll_draws=4,
            q_weight=0.45,
            pol_weight=0.05,
            v_shop_leaf_weight=0.0,
            eval_mode=True,
        )
        dec = solve_blind_select_v4(st, ctx_case)
        assert captured_p_eff, "Expected p_eff passed to _fuse_v4_policy_q"
        return dec, captured_p_eff[-1], ctx_case.last_result

    # Case 1 (Finding 1): Suicidal `tag_boss` skip (`p_boss_0=0.0`, `tag_boss_skip_p=0.0001`, `p_sel=0.997`, `q_tree[exit]=0.119 > q_tree[skip]=0.0006`)!
    # `boss_cliff_tag_boss` MUST NOT fire; `_is_hard_blunder` MUST protect `select_blind` against adversarial `q_neural[skip]=0.99`!
    dec1, pe1, _ = _run_case(
        p_sel=0.997,
        p_boss_0=0.0,
        j_sel=0.1191,
        p_skip_next=0.014,
        p_skip_boss=0.0001,
        j_skip=0.0006,
        q_by_slot={exit_idx: 0.01, skip_idx: 0.99},
        logit_by_slot={exit_idx: -10.0, skip_idx: 20.0},
    )
    assert abs(float(pe1[exit_idx]) - 0.997) < 1e-4, f"Suicidal skip crushed select_blind p_eff: {pe1[exit_idx]}"
    assert abs(float(pe1[skip_idx]) - 0.014) < 1e-4, f"Expected skip p_eff on p_next=0.014, got {pe1[skip_idx]}"
    assert dec1.action == "select_blind", f"Adversarial q_neural picked suicidal tag_boss skip! Got {dec1}"

    # Case 2 (Finding 2): Non-cliff Small Blind with `tag_boss` (`p_boss_0=0.15 >= 0.10`, `p_sel=1.0`, Big `p_next=1.0`, alt Boss `p_boss=0.75`).
    # Both `select_blind` and `skip_blind` MUST stay symmetrically on `p_next` (`1.0` vs `1.0`), so `skip_blind` is NOT falsely hard-blocked!
    dec2, pe2, _ = _run_case(
        p_sel=1.0,
        p_boss_0=0.15,
        j_sel=0.55,
        p_skip_next=1.0,
        p_skip_boss=0.75,
        j_skip=0.45,
        q_by_slot={exit_idx: 0.10, skip_idx: 0.95},
        logit_by_slot={exit_idx: 0.0, skip_idx: 2.0},
    )
    assert abs(float(pe2[exit_idx]) - 1.0) < 1e-4
    assert abs(float(pe2[skip_idx]) - 1.0) < 1e-4, f"Mixed yardstick on Small tag_boss: skip p_eff={pe2[skip_idx]}"
    assert dec2.action == "skip_blind", f"Mixed yardstick falsely hard-blocked safe tag_boss skip! Got {dec2}"

    # Case 3 (Positive Boss-cliff rescue): `p_boss_0=0.02 < 0.10`, `tag_boss_skip_p=0.60 >= 0.17`, `q_tree[skip]=0.40 > q_tree[exit]=0.05`.
    # Both `select_blind` and `skip_blind` MUST switch atomically to `min(p_next, p_boss)` (`0.02` vs `0.60`) and block adversarial `q_neural[exit]=0.99`!
    dec3, pe3, _ = _run_case(
        p_sel=0.98,
        p_boss_0=0.02,
        j_sel=0.05,
        p_skip_next=0.95,
        p_skip_boss=0.60,
        j_skip=0.40,
        q_by_slot={exit_idx: 0.99, skip_idx: 0.01},
        logit_by_slot={exit_idx: 20.0, skip_idx: -10.0},
    )
    assert abs(float(pe3[exit_idx]) - 0.02) < 1e-4
    assert abs(float(pe3[skip_idx]) - 0.60) < 1e-4
    assert dec3.action == "skip_blind", f"Positive boss_cliff_tag_boss failed to guard against adversarial exit: {dec3}"

    # Case 4 (Finding 3): Defensive `_safe_p_boss` handles None, missing attr, and NaN cleanly!
    assert search_v4._safe_p_boss(_mk_cs(0.88, None, 1.0)) == pytest.approx(0.88)
    assert search_v4._safe_p_boss(_mk_cs(0.77, float("nan"), 1.0)) == pytest.approx(0.77)
    assert search_v4._safe_p_boss(type("_NoPBoss", (), {"p_next": 0.66})()) == pytest.approx(0.66)
    dec4, pe4, _ = _run_case(
        p_sel=0.90,
        p_boss_0=0.02,
        j_sel=0.05,
        p_skip_next=0.85,
        p_skip_boss=None,
        j_skip=0.40,
        q_by_slot={exit_idx: 0.99, skip_idx: 0.01},
        logit_by_slot={exit_idx: 20.0, skip_idx: -10.0},
    )
    assert abs(float(pe4[exit_idx]) - 0.02) < 1e-4
    assert abs(float(pe4[skip_idx]) - 0.85) < 1e-4
    assert dec4.action == "skip_blind"


def test_w15_fix3_rule_b_k1_ar_false_adaptive_draws_and_neural_allow_rr0(monkeypatch: pytest.MonkeyPatch) -> None:
    """W15 Fix 3a intact + W16 Fix 3b/3c reverted: Rule (b) K=1, ar_b=False, <=8 draws & no mega_in; full b_draws=16/r_draws=20 & BSYM allow_rr0 active."""
    # Part A: Rule (b) K=1, ar_b=False, booster draws <= 8, excluded from mega_in, while base b_draws=16 & r_draws=20 are restored!
    st_rb = base_state(ante=6, money=55, stake=8, state_name="SHOP")
    st_rb.round = 16
    st_rb.reroll_cost = 5
    st_rb.hands["Pair"].level = 11
    st_rb.hands["Pair"].chips = 160
    st_rb.hands["Pair"].mult = 12
    st_rb.jokers = [
        make_joker("j_stuntman", index=1, sort_id=1, sell_cost=4, eternal=True),
    ]
    st_rb.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=102, key="j_wily", set="Joker", name="Wily Joker", cost=4, rarity=1),
        ShopItem(index=3, sort_id=103, key="j_clever", set="Joker", name="Clever Joker", cost=4, rarity=1),
    ]
    st_rb.shop_vouchers = []
    st_rb.shop_boosters = [
        ShopItem(index=1, sort_id=201, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4),
    ]

    captured_roots: List[Tuple[Any, ...]] = []
    captured_pack_draws: List[Tuple[int, Optional[int]]] = []
    captured_rr_draws: List[int] = []
    captured_mega_lens: List[int] = []
    captured_shifted_calls: List[int] = []
    orig_ebr = search_v4._eval_boosters_and_reroll_v4
    orig_spr = search_v4._sample_pack_rows_v4
    orig_srr = search_v4._sample_refresh_rows_v4
    orig_em2 = search_v4._eval_mega_2nd_v4
    orig_sh = search_v4._rr_bellman_shifted_v4

    def _spy_ebr(*args, **kwargs):
        captured_roots.extend(kwargs.get("shelf_roots", ()))
        return orig_ebr(*args, **kwargs)

    def _spy_spr(sp, b, nd, *args, **kwargs):
        dov = kwargs.get("draws_ovr")
        captured_pack_draws.append((int(nd), len(dov) if dov is not None else None))
        return orig_spr(sp, b, nd, *args, **kwargs)

    def _spy_srr(st_r, nd, *args, **kwargs):
        captured_rr_draws.append(int(nd))
        return orig_srr(st_r, nd, *args, **kwargs)

    def _spy_em2(mega_in, *args, **kwargs):
        captured_mega_lens.append(len(mega_in))
        return orig_em2(mega_in, *args, **kwargs)

    def _spy_sh(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use):
        captured_shifted_calls.append(int(k_use))
        return orig_sh(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use)

    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", _spy_ebr)
    monkeypatch.setattr(search_v4, "_sample_pack_rows_v4", _spy_spr)
    monkeypatch.setattr(search_v4, "_sample_refresh_rows_v4", _spy_srr)
    monkeypatch.setattr(search_v4, "_eval_mega_2nd_v4", _spy_em2)
    monkeypatch.setattr(search_v4, "_rr_bellman_shifted_v4", _spy_sh)

    ctx_rb = V4SolverContext(
        model=_ControlledV4Model(), n_sim_samples=8, booster_draws=16, reroll_draws=20,
        q_weight=0.25, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    solve_shop_v4(st_rb, ctx_rb)
    rule_b_roots = [sr for sr in captured_roots if len(sr) >= 12 and bool(sr[11])]
    assert len(rule_b_roots) == 1, f"Expected exactly K=1 Rule (b) root, got {len(rule_b_roots)}: {rule_b_roots}"
    assert bool(rule_b_roots[0][7]) is False, f"Expected ar_b=False on Rule (b) root, got {rule_b_roots[0][7]}"
    # Wave 16: Full base b_draws=16 & r_draws=20 restored on rich A6 shop (Fix 3c reverted), Rule (b) still <= 8!
    assert captured_pack_draws[0][0] == 16, f"Expected restored full base b_draws=16, got {captured_pack_draws}"
    assert captured_rr_draws and captured_rr_draws[0] == 20, f"Expected restored full r_draws=20, got {captured_rr_draws}"
    assert captured_pack_draws[-1][0] <= 8 and (captured_pack_draws[-1][1] is None or captured_pack_draws[-1][1] <= 8), (
        f"Expected Rule (b) booster draws <= 8 with CRN prefix reuse, got {captured_pack_draws}"
    )
    assert captured_mega_lens == [1], f"Expected Rule (b) excluded from mega_in (len==1), got {captured_mega_lens}"
    # BSYM `rr_sym_data` active on rich A6 shop!
    assert captured_shifted_calls, "Expected BSYM _rr_bellman_shifted_v4 active on rich A6 shop"

    # Restore spies before Part B
    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", orig_ebr)
    monkeypatch.setattr(search_v4, "_sample_pack_rows_v4", orig_spr)
    monkeypatch.setattr(search_v4, "_sample_refresh_rows_v4", orig_srr)
    monkeypatch.setattr(search_v4, "_eval_mega_2nd_v4", orig_em2)
    monkeypatch.setattr(search_v4, "_rr_bellman_shifted_v4", orig_sh)

    # Part B (W16 Fix 3b revert): With `q_weight > 0`, `allow_rr0` stays True even when `qn_rr << qn_best_shelf`,
    # keeping `rr_plan` and BSYM `rr_sym_data` alive on rich A5-A8 shops!
    stunt_rr = ShopItem(index=1, sort_id=951, key="j_stuntman", set="Joker", name="Stuntman", cost=7, rarity=3)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [stunt_rr])])

    st_rr = base_state(ante=6, money=55, stake=8, state_name="SHOP")
    st_rr.round = 16
    st_rr.reroll_cost = 5
    st_rr.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_rr.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    st_rr.shop_vouchers = []
    st_rr.shop_boosters = [
        ShopItem(index=1, sort_id=202, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]
    slots_rr = enumerate_macro_actions_v4(st_rr, phase="SHOP")
    rr_idx = next(sl.slot_idx for sl in slots_rr if sl.key == "reroll" and sl.legal)
    shelf_idx = next(sl.slot_idx for sl in slots_rr if sl.key.endswith(":j_cavendish") and sl.legal)

    seen_allow_rr: List[bool] = []
    seen_bsym_rich: List[int] = []

    def _spy_allow(*args, **kwargs):
        seen_allow_rr.append(bool(kwargs.get("allow_reroll")))
        return orig_ebr(*args, **kwargs)

    def _spy_sh_rich(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use):
        seen_bsym_rich.append(int(k_use))
        return orig_sh(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use)

    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", _spy_allow)
    monkeypatch.setattr(search_v4, "_rr_bellman_shifted_v4", _spy_sh_rich)

    ctx_low = V4SolverContext(
        model=_ControlledV4Model(q_by_slot={rr_idx: 0.10, shelf_idx: 0.90}),
        n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.25, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    solve_shop_v4(st_rr, ctx_low)
    assert ctx_low.last_result is not None
    assert seen_allow_rr == [True], f"Expected allow_rr0=True when q_weight > 0 (Fix 3b reverted), got {seen_allow_rr}"
    assert seen_bsym_rich, "Expected BSYM rr_sym_data active on rich A6 shop even when qn_rr << qn_best_shelf"
    assert float(ctx_low.last_result.pi_search[rr_idx]) > 0.0


# ---------------------------------------------------------------------------
# 16. Wave 16 Regressions: Combat OOD Fix, Shelf Horizon Symmetry, Trust-Region Damping, & BLIND_SELECT Physics
# ---------------------------------------------------------------------------


def test_w16_score_v_shop_batch_passes_combat_and_has_sim_feats() -> None:
    """W16 Fix #2: `_score_v_shop_batch` forwards non-None `CombatStats` -> `dec_ctx[12] == 1.0` & non-None `combats`."""
    captured: List[Tuple[np.ndarray, Any]] = []

    class _SpyPQVModel(_ControlledV4Model):
        def score_policy_q_value(self, states, dec_ctxs, act_ints, act_nums, combats=None):
            captured.append((np.asarray(dec_ctxs, dtype=np.float32).copy(), combats))
            return super().score_policy_q_value(states, dec_ctxs, act_ints, act_nums, combats=combats)

    st = base_state(ante=3, money=25, stake=8, state_name="SHOP")
    st.round = 6
    st.reroll_cost = 5
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=102, key="j_wily", set="Joker", name="Wily Joker", cost=4, rarity=1),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=103, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]
    ctx = V4SolverContext(
        model=_SpyPQVModel(v_shop_fn=lambda _s: 0.70),
        n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50, depth2_k=8, depth3_k=2, eval_mode=True,
    )
    solve_shop_v4(st, ctx)
    # First call is root PQV, subsequent calls are Depth-2 / Depth-3 `_score_v_shop_batch` leaves!
    assert len(captured) >= 2, f"Expected root + mid-shop _score_v_shop_batch calls, got {len(captured)}"
    for call_idx, (dc_b, cb_b) in enumerate(captured[1:], start=1):
        assert cb_b is not None and len(cb_b) == dc_b.shape[0] and all(c is not None for c in cb_b), (
            f"Call {call_idx} passed None combats to score_policy_q_value!"
        )
        assert np.allclose(dc_b[:, 12], 1.0), f"Call {call_idx} had has_sim_feats != 1.0: {dc_b[:, 12]}"


def test_w16_shop_horizon_symmetry_and_non_cliff_trust_region_damping(monkeypatch: pytest.MonkeyPatch) -> None:
    """W16 Fix #3: Shelf purchases get multi-roll Bellman continuation + non-cliff `gap > 0.12` trust-region damping."""
    # Part A: Shop Multi-Roll Bellman Horizon Symmetry
    # Rich $55 shop with a helpful `$3` `c_mercury` Planet (+0.03) on shelf while rerolls hit Cavendish (+0.08):
    # Without Horizon Symmetry, `reroll` (+0.08) beat `buy_and_use c_mercury` (+0.03).
    # With Horizon Symmetry, `buy_and_use c_mercury` gets shifted multi-roll continuation and beats `reroll`!
    cav_rr = ShopItem(index=1, sort_id=971, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav_rr])])

    class _ShelfVsRollModel:
        def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
            out = []
            for s in states:
                has_cav = any(j.key == "j_cavendish" for j in s.jokers)
                pair_lvl = int(s.hands["Pair"].level)
                has_8b = any(j.key == "j_8_ball" for j in s.jokers)
                v = 0.50 + 0.035 * max(0, pair_lvl - 8) + (0.085 if has_cav else 0.0) - (0.02 if has_8b else 0.0)
                v -= 0.0005 * max(0, 55 - int(s.money))
                out.append(max(0.05, min(0.95, v)))
            return np.array(out, dtype=np.float32)

        def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
            return self.score_fast([s for s, _ in pairs])

    st_hs = base_state(ante=4, money=55, stake=8, state_name="SHOP")
    st_hs.round = 10
    st_hs.reroll_cost = 5
    st_hs.hands["Pair"].level = 8
    st_hs.hands["Pair"].chips = 130
    st_hs.hands["Pair"].mult = 10
    st_hs.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
    ]
    st_hs.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="c_mercury", set="Planet", name="Mercury", cost=3, can_buy_and_use=True),
        ShopItem(index=2, sort_id=102, key="j_8_ball", set="Joker", name="8 Ball", cost=4, rarity=1),
    ]
    st_hs.shop_vouchers = []
    st_hs.shop_boosters = []
    ctx_hs = V4SolverContext(
        model=_ControlledV4Model(base_model=_ShelfVsRollModel()),
        n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    # Use q_weight=0.01 (tiny) or let Planet have tiny margin? Wait: use q_weight=0.0 + _ControlledV4Model?
    # Note: Planet is +0.035 > 0.02 -> with q_weight=0.0 allow_rr0 would be False; use q_weight=0.05 with equal q_neural!
    ctx_hs_q = V4SolverContext(
        model=_ControlledV4Model(base_model=_ShelfVsRollModel()),
        n_sim_samples=8, booster_draws=4, reroll_draws=4,
        q_weight=0.05, pol_weight=0.0, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    dec_hs = solve_shop_v4(st_hs, ctx_hs_q)
    res_hs = ctx_hs_q.last_result
    assert res_hs is not None
    merc_idx = next(sl.slot_idx for sl in res_hs.slots if sl.key.endswith(":c_mercury") and sl.act_type == ACT_TYPE_MAP["buy_and_use_cons"])
    junk_idx = next(sl.slot_idx for sl in res_hs.slots if sl.key.endswith(":j_8_ball") and sl.legal)
    rr_idx = next(sl.slot_idx for sl in res_hs.slots if sl.key == "reroll" and sl.legal)
    assert float(res_hs.q_tree[merc_idx]) > float(res_hs.q_tree[rr_idx]), (
        f"Expected Horizon Symmetry to lift positive-EV Mercury above reroll: merc={res_hs.q_tree[merc_idx]:.5f} vs rr={res_hs.q_tree[rr_idx]:.5f}"
    )
    # Negative-EV junk (`j_8_ball`) MUST stay strictly below `reroll`!
    assert float(res_hs.q_tree[junk_idx]) < float(res_hs.q_tree[rr_idx])
    assert dec_hs.action == "buy_and_use"

    # Part B: Non-cliff `q_tree`-gap (`> 0.10`) trust-region damping + unmutated `q_neural` / `log_pi_old`!
    st_tr = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    st_tr.round = 7
    st_tr.shop_vouchers = [ShopItem(index=1, sort_id=11, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10)]
    st_tr.shop_jokers = [ShopItem(index=1, sort_id=12, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    slots_tr = enumerate_macro_actions_v4(st_tr, phase="SHOP")
    legal_tr = [i for i, sl in enumerate(slots_tr) if sl.legal]
    exit_i, band_i, big_gap_i = legal_tr[0], legal_tr[1], legal_tr[2]

    q_tree_tr = np.zeros(A_MAX_V4, dtype=np.float32)
    q_tree_tr[exit_i] = 0.80
    q_tree_tr[band_i] = 0.70     # gap = 0.10 <= 0.10 (100% full neural weight!)
    q_tree_tr[big_gap_i] = 0.54  # gap = 0.26 > 0.10 (smoothly damped by exp(-(0.26-0.10)/0.05)!)
    q_neural_tr = np.zeros(A_MAX_V4, dtype=np.float32)
    q_neural_tr[exit_i] = 0.40
    q_neural_tr[band_i] = 0.90
    q_neural_tr[big_gap_i] = 0.99
    logits_tr = np.full(A_MAX_V4, -1e4, dtype=np.float32)
    for a in legal_tr:
        logits_tr[a] = 0.0
    logits_tr[big_gap_i] = 6.0  # Strong policy logit trying to push big-gap action over exit!
    p_eff_tr = np.full(A_MAX_V4, 0.95, dtype=np.float32)  # Non-cliff everywhere!

    legal_m_tr = np.array([i < len(slots_tr) and slots_tr[i].legal for i in range(A_MAX_V4)], dtype=bool)
    exp_lpi_tr = search_v4._masked_log_softmax(logits_tr, legal_m_tr)

    # First check big_gap vs exit (band_i set to 0.0 so big_gap faces exit directly)
    q_tree_big = q_tree_tr.copy()
    q_tree_big[band_i] = 0.0
    ctx_tr = V4SolverContext(model=BootstrapValueV0(), q_weight=0.45, pol_weight=0.05, q_temp=0.015, eval_mode=True)
    res_big = _fuse_v4_policy_q(
        state=st_tr, phase="SHOP", slots=slots_tr, q_tree=q_tree_big,
        dec_ctx=np.zeros(DEC_CTX_V4, dtype=np.float32),
        act_ints=np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32),
        act_nums=np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32),
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_tr,
        policy_logits=logits_tr, q_neural_raw=q_neural_tr, v_fast=0.60, v_shop=0.60, has_q_head=True,
        p_eff=p_eff_tr,
    )
    exp_aw = 0.45 * math.exp(-(0.26 - 0.10) / 0.05)
    exp_qb_big = (1.0 - exp_aw) * 0.54 + exp_aw * 0.99
    assert abs(float(res_big.q_blend[big_gap_i]) - exp_qb_big) < 1e-5
    assert res_big.chosen_slot_idx == exit_i, f"Big non-cliff gap (0.26) bypassed trust-region damping: {res_big.chosen_slot_idx}"
    # RL targets `q_neural` and `log_pi_old` MUST remain 100% unmutated!
    assert abs(float(res_big.q_neural[big_gap_i]) - 0.99) < 1e-6
    assert np.allclose(res_big.log_pi_old[legal_m_tr], exp_lpi_tr[legal_m_tr], atol=1e-5)

    # Second check strategic band (`gap = 0.10 <= 0.10`) keeps 100% full `q_weight`!
    res_band = _fuse_v4_policy_q(
        state=st_tr, phase="SHOP", slots=slots_tr, q_tree=q_tree_tr,
        dec_ctx=np.zeros(DEC_CTX_V4, dtype=np.float32),
        act_ints=np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32),
        act_nums=np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32),
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_tr,
        policy_logits=logits_tr, q_neural_raw=q_neural_tr, v_fast=0.60, v_shop=0.60, has_q_head=True,
        p_eff=p_eff_tr,
    )
    assert abs(float(res_band.q_blend[band_i]) - (0.55 * 0.70 + 0.45 * 0.90)) < 1e-5
    assert res_band.chosen_slot_idx == band_i


def test_w16_blind_select_physics_3a_to_3f_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """W16 Fix #4: BLIND_SELECT Bug 3A-3F regressions (round+no 2x double-count, tag_d_six marginal, tag_investment reach, A1 tag_charm emerg, _retcon_k_val $10 cost, boss_cliff <0.25)."""
    # 3A: `_finish_single_blind_win_v4` increments `round` AND Small Blind skip for `tag_rare` evaluates deferred tag ONCE (not 2x inside Shop 2)!
    st_3a = base_state(ante=2, money=12, stake=8, state_name="BLIND_SELECT")
    st_3a.round = 3
    st_3a.blind_on_deck = "Small"
    st_3a.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 800, "tag_key": "tag_rare"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 1200, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 1600},
    }
    st_3a.hands["Pair"].level = 6
    st_3a.hands["Pair"].chips = 100
    st_3a.hands["Pair"].mult = 8
    st_3a.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
    ]
    win_brs_3a = search_v4.apply_blind_win_transition_v4(st_3a, "Small", 2.0)
    assert win_brs_3a and int(win_brs_3a[0][1].round) == 4, f"Expected round 3 -> 4, got {win_brs_3a[0][1].round}"

    orig_edt = search_v4._eval_deferred_tag_v4
    edt_calls: List[Tuple[str, bool]] = []

    def _spy_edt(s_sk_x, tk_x, *args, **kwargs):
        edt_calls.append((str(tk_x), bool(kwargs.get("post_blind", False))))
        return orig_edt(s_sk_x, tk_x, *args, **kwargs)

    monkeypatch.setattr(search_v4, "_eval_deferred_tag_v4", _spy_edt)
    ctx_bs = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0, eval_mode=True)
    search_v4._eval_skip_blind_full_ante_v4(
        st_3a, "Small", "bl_hook", st_3a.blind_choices["Small"], "tag_rare", ctx_bs, {}, 8, False
    )
    rare_calls = [c for c in edt_calls if c[0] == "tag_rare"]
    assert len(rare_calls) == 1 and rare_calls[0] == ("tag_rare", False), (
        f"Expected tag_rare priced exactly 1.0x (never double-counted inside Shop 2!), got {rare_calls}"
    )
    monkeypatch.setattr(search_v4, "_eval_deferred_tag_v4", orig_edt)

    # 3C: `tag_d_six` prices strictly marginal reroll-cost savings (never 1.5x gross refresh; $0 cash -> 0 lift; v_reroll_glut < base $5)!
    cav_d6 = ShopItem(index=1, sort_id=981, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav_d6])])
    st_d6_rich = base_state(ante=3, money=35, stake=8, state_name="BLIND_SELECT")
    st_d6_rich.round = 6
    st_d6_rich.blind_on_deck = "Big"
    st_d6_rich.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    j_base_d6 = 0.40
    v_d6_base5 = search_v4._eval_deferred_tag_v4(st_d6_rich, "tag_d_six", 1, j_base_d6, ctx_bs, {}, p_sk=1.0, post_blind=True)
    # Gross refresh value of Cavendish alone is much larger than the marginal $5 reroll-cost savings!
    st_d6_cav = apply_buy_joker(st_d6_rich, cav_d6, None)
    assert st_d6_cav is not None
    vf_d6 = search_v4._m_fast_v4(ctx_bs, [st_d6_rich, st_d6_cav], {})
    gross_refresh_lift = max(0.0, float(vf_d6[1]) - float(vf_d6[0]))
    assert (v_d6_base5 - j_base_d6) < gross_refresh_lift, (
        f"tag_d_six priced gross refresh ({v_d6_base5 - j_base_d6:.5f}) instead of marginal savings (< {gross_refresh_lift:.5f})!"
    )
    # With `v_reroll_glut` (`base_rc = $1`), marginal savings of `tag_d_six` MUST be strictly smaller than at `base_rc = $5`!
    st_d6_glut = copy.deepcopy(st_d6_rich)
    st_d6_glut.vouchers = ["v_reroll_surplus", "v_reroll_glut"]
    v_d6_glut = search_v4._eval_deferred_tag_v4(st_d6_glut, "tag_d_six", 1, j_base_d6, ctx_bs, {}, p_sk=1.0, post_blind=True)
    assert v_d6_glut <= v_d6_base5 + 1e-6
    # Broke ($0) post-blind state gets 0.0 lift from `tag_d_six`!
    st_d6_broke = copy.deepcopy(st_d6_rich)
    st_d6_broke.money = 0
    v_d6_broke = search_v4._eval_deferred_tag_v4(st_d6_broke, "tag_d_six", 1, j_base_d6, ctx_bs, {}, p_sk=1.0, post_blind=True)
    assert abs(v_d6_broke - j_base_d6) < 1e-7

    # 3D: `tag_investment` low-reach against 5% lethal Boss (`p_big=0.98, p_boss=0.05` -> `p_reach = 0.049`, NOT `0.833`!)
    st_inv = base_state(ante=3, money=4, stake=8, state_name="BLIND_SELECT")
    st_inv.round = 6
    st_inv.blind_on_deck = "Small"
    st_inv.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 2800, "tag_key": "tag_investment"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 4200, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_eye", "name": "The Eye", "chips_needed": 5600},
    }
    st_inv.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    lethal_c = CombatStats(
        p_next=0.98, q25_next=5000.0, mean_next=6000.0, hands_saved=1.5, next_target=4200.0,
        p_boss=0.05, q25_boss=1000.0, mean_boss=1500.0, boss_target=5600.0,
        ante8_2x_ratio=0.1, ante8_6x_ratio=0.05, has_boss_counter=True,
    )
    orig_ejfb = search_v4._eval_j_full_batch_v4
    orig_eb2b = search_v4._eval_big_to_boss_2step_v4
    monkeypatch.setattr(search_v4, "_eval_j_full_batch_v4", lambda states_in, *a, **kw: ([0.10] * len(states_in), [0.10] * len(states_in), [lethal_c] * len(states_in)))
    monkeypatch.setattr(search_v4, "_eval_big_to_boss_2step_v4", lambda *a, **kw: 0.10)
    j_inv_lethal = search_v4._eval_skip_blind_full_ante_v4(
        st_inv, "Small", "bl_eye", st_inv.blind_choices["Small"], "tag_investment", ctx_bs, {}, 8, False
    )
    # With true reach 0.98*0.05=0.049, lift over 0.10 MUST be tiny (< 0.04), whereas old 0.85*0.98=0.833 gave huge fake lift!
    assert j_inv_lethal - 0.10 < 0.04, f"tag_investment over-credited lethal 5% Boss! j_inv_lethal={j_inv_lethal:.5f}"
    monkeypatch.setattr(search_v4, "_eval_j_full_batch_v4", orig_ejfb)
    monkeypatch.setattr(search_v4, "_eval_big_to_boss_2step_v4", orig_eb2b)

    # 3E: Ante-1 Small Blind `tag_charm` evaluates with `emerg=True` (matching `_eval_win_shop_v4` symmetry)!
    st_a1_ch = base_state(ante=1, money=4, stake=8, state_name="BLIND_SELECT")
    st_a1_ch.round = 0
    st_a1_ch.blind_on_deck = "Big"
    st_a1_ch.jokers = []
    seen_emerg: List[bool] = []
    orig_ss = search_v4._score_synth_v4

    def _spy_ss(synth_in, ctx_in, dev_r, fast_f, dc_s=None, emerg=False, *a, **kw):
        seen_emerg.append(bool(emerg))
        return orig_ss(synth_in, ctx_in, dev_r, fast_f, dc_s, emerg, *a, **kw)

    monkeypatch.setattr(search_v4, "_score_synth_v4", _spy_ss)
    search_v4._eval_deferred_tag_v4(st_a1_ch, "tag_charm", 1, 0.25, ctx_bs, {}, p_sk=0.75)
    assert seen_emerg and seen_emerg[0] is True, f"Expected Ante-1 tag_charm emerg=True symmetry, got {seen_emerg}"
    monkeypatch.setattr(search_v4, "_score_synth_v4", orig_ss)

    # 3E (cont.): `tag_voucher` evaluates at post-blind cash (`$4` pre-blind + payout >= `$10` -> affordable!),
    # AND `_eval_win_shop_v4` uses `6` pack draws on `ante >= 2`!
    st_v = base_state(ante=2, money=4, stake=8, state_name="BLIND_SELECT")
    st_v.round = 4
    st_v.blind_on_deck = "Big"
    st_v.blind_choices = {
        "Small": {"state": "Skipped", "key": "bl_small", "name": "Small Blind", "chips_needed": 800, "tag_key": "tag_voucher"},
        "Big": {"state": "Select", "key": "bl_big", "name": "Big Blind", "chips_needed": 1200, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 1600},
    }
    st_v.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    seen_vouch_m: List[Tuple[int, int]] = []
    orig_stvs = search_v4.sample_tag_voucher_states

    def _spy_stvs(st_x, nd_x=6):
        out_v = orig_stvs(st_x, nd_x)
        seen_vouch_m.append((int(st_x.money), len(out_v)))
        return out_v

    class _VoucherValModel:
        def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
            return np.array([0.40 + 0.15 * len(s.vouchers) for s in states], dtype=np.float32)

        def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
            return self.score_fast([s for s, _ in pairs])

    monkeypatch.setattr(search_v4, "sample_tag_voucher_states", _spy_stvs)
    ctx_vouch = V4SolverContext(model=_VoucherValModel(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0, eval_mode=True)
    v_vouch_out = search_v4._eval_deferred_tag_v4(st_v, "tag_voucher", 1, 0.30, ctx_vouch, {}, p_sk=0.90, post_blind=False)
    assert seen_vouch_m and seen_vouch_m[0][0] >= 10 and seen_vouch_m[0][1] > 0, (
        f"Expected tag_voucher evaluated at post-blind cash >= $10 with affordable vouchers, got {seen_vouch_m}"
    )
    assert v_vouch_out > 0.30 + 0.05, f"Expected tag_voucher at $4 pre-blind cash to yield positive post-blind lift: {v_vouch_out}"
    monkeypatch.setattr(search_v4, "sample_tag_voucher_states", orig_stvs)

    ws_pk_draws: List[int] = []
    orig_spr_ws = search_v4._sample_pack_rows_v4

    def _spy_spr_ws(sp_x, b_x, nd_x, *a, **kw):
        ws_pk_draws.append(int(nd_x))
        return orig_spr_ws(sp_x, b_x, nd_x, *a, **kw)

    monkeypatch.setattr(search_v4, "_sample_pack_rows_v4", _spy_spr_ws)
    st_ws2 = base_state(ante=2, money=15, stake=8, state_name="BLIND_SELECT")
    st_ws2.round = 4
    st_ws2.blind_on_deck = "Boss"
    search_v4._eval_win_shop_v4(st_ws2, 0.40, ctx_bs, {}, p_win=0.90)
    assert ws_pk_draws and all(d == 6 for d in ws_pk_draws), f"Expected 6 pack draws on ante>=2 win-shop, got {ws_pk_draws}"
    monkeypatch.setattr(search_v4, "_sample_pack_rows_v4", orig_spr_ws)

    # 3F (CRN alignment): `_eval_j_full_batch_v4` and `_solve_blind_select_impl_v4` both sample `cap=4` on Small/Big!
    seen_caps: List[Optional[int]] = []
    orig_abp = search_v4._alt_boss_pool

    def _spy_abp(s_x, bk_x, cap=None):
        seen_caps.append(cap)
        return orig_abp(s_x, bk_x, cap=cap)

    monkeypatch.setattr(search_v4, "_alt_boss_pool", _spy_abp)
    st_cap = base_state(ante=5, money=15, stake=8, state_name="BLIND_SELECT")
    st_cap.round = 12
    st_cap.vouchers = ["v_directors_cut"]
    st_cap.boss_rerolled = False
    st_cap.blind_on_deck = "Small"
    st_cap.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000, "tag_key": "tag_garbage"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_eye", "name": "The Eye", "chips_needed": 25000},
    }
    st_cap.jokers = [make_joker("j_card_sharp", index=1, sort_id=1, sell_cost=3, eternal=True)]
    search_v4._eval_j_full_batch_v4([st_cap], ctx_bs, 6, sig_cache={})
    cap_from_jfull = list(seen_caps)
    seen_caps.clear()
    solve_blind_select_v4(st_cap, ctx_bs)
    assert cap_from_jfull == [4] and 4 in seen_caps and 3 not in seen_caps, (
        f"Expected aligned cap=4 boss pool CRN, got j_full={cap_from_jfull}, blind_select={seen_caps}"
    )
    monkeypatch.setattr(search_v4, "_alt_boss_pool", orig_abp)

    # 3F: `_retcon_k_val` deducts `$10`-per-roll cash cost (strictly below free-roll expectation on non-terminal Antes)!
    st_ret = base_state(ante=3, money=35, stake=8, state_name="BLIND_SELECT")
    st_ret.round = 7
    st_ret.vouchers = ["v_directors_cut", "v_retcon"]
    st_ret.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    vals_ret = [0.20, 0.55, 0.60, 0.65]
    # Free-roll upper bound:
    v_free = sum(vals_ret) / 4.0
    for _ in range(2):
        v_free = sum(max(x, v_free) for x in vals_ret) / 4.0
    v_paid = search_v4._retcon_k_val(vals_ret, st_ret, ctx=ctx_bs, sc={})
    assert v_paid < v_free - 1e-4, f"Expected _retcon_k_val to deduct $10/roll cash cost: paid={v_paid:.5f} vs free={v_free:.5f}"
    # Tiny-variance harmless bosses -> paying $10 for extra rolls is NOT worth it (equals 1-roll mean)!
    vals_flat = [0.50, 0.505, 0.51, 0.515]
    v_paid_flat = search_v4._retcon_k_val(vals_flat, st_ret, ctx=ctx_bs, sc={})
    assert abs(v_paid_flat - (sum(vals_flat) / 4.0)) < 1e-5, (
        f"Expected _retcon_k_val to skip pointless $10 extra rolls on harmless bosses: got {v_paid_flat:.5f}"
    )

    # 3F (cont.): Widened `boss_cliff_tag_boss` (`p_boss_0 = 0.18 < 0.25`) rescues against adversarial `q_neural`!
    st_bc = base_state(ante=5, money=4, stake=8, state_name="BLIND_SELECT")
    st_bc.round = 12
    st_bc.blind_on_deck = "Small"
    st_bc.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000, "tag_key": "tag_boss"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500, "tag_key": "tag_handy"},
        "Boss": {"state": "Upcoming", "key": "bl_eye", "name": "The Eye", "chips_needed": 25000},
    }
    st_bc.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    bc_slots = enumerate_macro_actions_v4(st_bc, phase="BLIND_SELECT", allow_sells=True)
    bc_exit = next(sl.slot_idx for sl in bc_slots if sl.legal and sl.act_type == ACT_TYPE_MAP["select_blind"])
    bc_skip = next(sl.slot_idx for sl in bc_slots if sl.legal and sl.act_type == ACT_TYPE_MAP["skip_blind"])
    c_bc_root = CombatStats(
        p_next=0.98, q25_next=20000.0, mean_next=22000.0, hands_saved=1.5, next_target=11000.0,
        p_boss=0.18, q25_boss=8000.0, mean_boss=10000.0, boss_target=25000.0,
        ante8_2x_ratio=0.5, ante8_6x_ratio=0.2, has_boss_counter=True,
    )
    monkeypatch.setattr(search_v4, "_eval_j_full_batch_v4", lambda st_in, *a, **kw: ([0.12] * len(st_in), [0.12] * len(st_in), [c_bc_root] * len(st_in)))
    monkeypatch.setattr(search_v4, "_eval_select_blind_full_ante_v4", lambda *a, **kw: (0.12, 0.12, 0.12))

    def _fake_skip_bc(*a, **kw):
        if kw.get("out_p") is not None:
            kw["out_p"].append(0.95)
        if kw.get("out_p_boss_eff") is not None:
            kw["out_p_boss_eff"].append(0.65)
        return 0.45

    monkeypatch.setattr(search_v4, "_eval_skip_blind_full_ante_v4", _fake_skip_bc)
    ctx_bc = V4SolverContext(
        model=_ControlledV4Model(q_by_slot={bc_exit: 0.99, bc_skip: 0.01}, logit_by_slot={bc_exit: 20.0, bc_skip: -10.0}),
        n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.45, pol_weight=0.05, eval_mode=True,
    )
    dec_bc = solve_blind_select_v4(st_bc, ctx_bc)
    assert dec_bc.action == "skip_blind", f"Widened boss_cliff_tag_boss (<0.25) failed to rescue at p_boss_0=0.18: {dec_bc}"


def test_w17a_hieroglyph_petroglyph_same_ante_yardstick_no_forced_lockdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """W17 Batch A #1a: Ante-rewinding vouchers (`v_hieroglyph`/`v_petroglyph`) use same-Ante `p_eff_shop` at Depth 1/2/3 and never force-block `exit` or shelf buys."""
    orig_fuse = search_v4._fuse_v4_policy_q
    for v_key, v_name in (("v_hieroglyph", "Hieroglyph"), ("v_petroglyph", "Petroglyph")):
        st = base_state(ante=4, money=16, stake=8, state_name="SHOP")
        st.round = 10
        st.blind_on_deck = "Small"
        st.blind_choices = {
            "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 6000},
            "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 9000},
            "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 12000},
        }
        st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
        st.shop_jokers = [
            ShopItem(index=1, sort_id=101, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ]
        st.shop_vouchers = [
            ShopItem(index=1, sort_id=201, key=v_key, set="Voucher", name=v_name, cost=10),
        ]
        st.shop_boosters = []

        slots = enumerate_macro_actions_v4(st, phase="SHOP")
        exit_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["next_round"])
        vouch_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["buy_voucher"])
        buy_idx = next(sl.slot_idx for sl in slots if sl.legal and sl.act_type == ACT_TYPE_MAP["buy_joker"])

        # Ante-4 states have p_next=0.65 (exit) / 0.67 (buy_joker); Ante-3 rewound states have inflated p_next=0.99!
        def _fake_jfull(states_in, *a, **kw):
            jf_out, cb_out = [], []
            for s in states_in:
                if int(s.ante) < 4:
                    jf_out.append(0.55)
                    cb_out.append(
                        CombatStats(
                            p_next=0.99, q25_next=5000.0, mean_next=6000.0, hands_saved=2.0, next_target=2800.0,
                            p_boss=0.99, q25_boss=5000.0, mean_boss=6000.0, boss_target=5600.0,
                            ante8_2x_ratio=0.5, ante8_6x_ratio=0.2, has_boss_counter=False,
                        )
                    )
                else:
                    has_sly = any(j.key == "j_sly" for j in s.jokers)
                    jf_out.append(0.49 if has_sly else 0.48)
                    pn = 0.67 if has_sly else 0.65
                    cb_out.append(
                        CombatStats(
                            p_next=pn, q25_next=5500.0, mean_next=6500.0, hands_saved=0.5, next_target=6000.0,
                            p_boss=0.65, q25_boss=8000.0, mean_boss=9000.0, boss_target=12000.0,
                            ante8_2x_ratio=0.5, ante8_6x_ratio=0.2, has_boss_counter=False,
                        )
                    )
            return jf_out, list(jf_out), cb_out

        # Same-Ante evaluation of the rewound child (with -1 hand or -1 discard on Ante 4) yields p_next=0.52 <= 0.65!
        sa_calls: List[int] = []

        def _fake_eval_combat(s_x, *a, **kw):
            sa_calls.append(int(s_x.ante))
            assert int(s_x.ante) == 4 and s_x.blind_choices is st.blind_choices
            return CombatStats(
                p_next=0.52, q25_next=4800.0, mean_next=5500.0, hands_saved=0.0, next_target=6000.0,
                p_boss=0.52, q25_boss=7000.0, mean_boss=8000.0, boss_target=12000.0,
                ante8_2x_ratio=0.4, ante8_6x_ratio=0.15, has_boss_counter=False,
            )

        monkeypatch.setattr(search_v4, "_eval_j_full_batch_v4", _fake_jfull)
        monkeypatch.setattr(search_v4, "evaluate_combat", _fake_eval_combat)
        monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", lambda *a, **kw: ({}, None))

        captured_peff: List[np.ndarray] = []

        def _spy_fuse(*a, **kw):
            if kw.get("p_eff") is not None:
                captured_peff.append(kw["p_eff"].copy())
            return orig_fuse(*a, **kw)

        monkeypatch.setattr(search_v4, "_fuse_v4_policy_q", _spy_fuse)

        # Neural prefers `exit` (gap = 0.07 <= 0.10 strategic band, > 0.10*0.55 so a false p_eff=0.99 cliff WOULD force-block exit!).
        model = _ControlledV4Model(
            q_by_slot={exit_idx: 0.90, buy_idx: 0.70, vouch_idx: 0.25},
            logit_by_slot={exit_idx: 3.0, buy_idx: 1.0, vouch_idx: -2.0},
        )
        ctx = V4SolverContext(
            model=model, n_sim_samples=6, booster_draws=2, reroll_draws=2,
            q_weight=0.45, pol_weight=0.05, v_shop_leaf_weight=0.0, eval_mode=True,
        )
        res = run_search_v4(st, phase="SHOP", ctx=ctx)
        assert sa_calls, f"Expected _same_ante_p_eff_v4 to evaluate rewound {v_key} child on Ante 4"
        assert captured_peff, "Expected p_eff_shop passed into _fuse_v4_policy_q"
        pe = captured_peff[-1]
        assert float(pe[vouch_idx]) <= 0.52 + 1e-5, f"{v_key} inflated p_eff_shop: {pe[vouch_idx]}"
        assert float(pe[buy_idx]) <= 0.67 + 1e-5, f"Depth-2 {v_key} child inflated buy_joker p_eff_shop: {pe[buy_idx]}"
        assert res.chosen_slot_idx == exit_idx, (
            f"{v_key} force-blocked exit (p_next=0.65)! chosen={res.decision}, pe_exit={pe[exit_idx]}, pe_vouch={pe[vouch_idx]}"
        )


def test_w17a_base_discards_zero_preserved_across_v2_transitions_value_and_features() -> None:
    """W17 Batch A #1b: True `base_discards == 0` is preserved (never inflated to 1/2/3) in transitions, BootstrapValueV0, and solver_v2 features."""
    from balatro_ai.solver_v2.features import encode_owned_state
    from balatro_ai.solver_v2.transitions import apply_blind_win_transition, apply_buy_voucher

    # 1. `apply_buy_voucher("v_petroglyph")` on a state that already has `base_hands=4, base_discards=0` stays at 0 (not 1/2)!
    st_p0 = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    st_p0.base_hands = 4
    st_p0.base_discards = 0
    st_p0.discards_left = 0
    v_petro = ShopItem(index=1, sort_id=50, key="v_petroglyph", set="Voucher", name="Petroglyph", cost=10)
    st_p0.shop_vouchers = [v_petro]
    nxt_p0 = apply_buy_voucher(st_p0, v_petro)
    assert nxt_p0 is not None
    assert nxt_p0.base_discards == 0 and nxt_p0.discards_left == 0, (
        f"apply_buy_voucher('v_petroglyph') fabricated phantom discards: bd={nxt_p0.base_discards}, dl={nxt_p0.discards_left}"
    )

    # 2. `apply_blind_win_transition` with `base_hands=4, base_discards=0` must NOT trigger `j_burnt`!
    st_bw = base_state(ante=3, money=10, stake=8, state_name="BLIND_SELECT")
    st_bw.base_hands = 4
    st_bw.base_discards = 0
    st_bw.vouchers = ["v_petroglyph"]
    st_bw.jokers = [make_joker("j_burnt", index=1, sort_id=1)]
    lv_before = st_bw.hands["Pair"].level
    sw_bw = apply_blind_win_transition(st_bw, "Small", 0.0)
    assert sw_bw.hands["Pair"].level == lv_before, (
        f"apply_blind_win_transition triggered j_burnt with 0 base_discards: {lv_before} -> {sw_bw.hands['Pair'].level}"
    )

    # 3. `BootstrapValueV0` penalizes `base_discards == 0` strictly below `base_discards == 2` (both with and without v_petroglyph)!
    vm = BootstrapValueV0()
    for vlist in ([], ["v_petroglyph"]):
        st_d0 = base_state(ante=3, money=20, stake=8, state_name="SHOP")
        st_d0.base_hands = 4
        st_d0.base_discards = 0
        st_d0.vouchers = list(vlist)
        st_d2 = copy.deepcopy(st_d0)
        st_d2.base_discards = 2
        v0 = float(vm.score_fast([st_d0])[0])
        v2 = float(vm.score_fast([st_d2])[0])
        assert v0 < v2 - 0.01, f"BootstrapValueV0 reset base_discards==0 to 2 (vouchers={vlist}): v0={v0:.5f}, v2={v2:.5f}"

    # 4. `solver_v2.features.encode_owned_state` emits `global_feats[16] == 0.0` for `base_hands=4, base_discards=0`!
    st_f0 = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    st_f0.base_hands = 4
    st_f0.base_discards = 0
    st_f0.vouchers = []
    gf0 = encode_owned_state(st_f0)["global_feats"]
    assert float(gf0[16]) == 0.0, f"solver_v2/features.py fabricated base_discards feature: {gf0[16]}"
    st_f0_p = copy.deepcopy(st_f0)
    st_f0_p.base_hands = 0
    st_f0_p.vouchers = ["v_petroglyph"]
    assert float(encode_owned_state(st_f0_p)["global_feats"][16]) == 0.0


def test_w17a_boss_emerg_split_2stage_boss_cap_and_finisher_rr(monkeypatch: pytest.MonkeyPatch) -> None:
    """W17 Batch A #2: `boss_emerg_rr` vs `boss_emerg_sim` split, 2-stage boss promotion cap <= 24, Ante 7/8 <0.95 & A8 Big res=10."""
    from balatro_ai.solver_v2.transitions import _rr_params

    # 1. `_rr_params`: Ante 8 Big with `boss_em=True` uses `res=10` (vs `15` on Ante 6 Big)!
    st_a8_big = base_state(ante=8, money=25, stake=8, state_name="SHOP")
    st_a8_big.blind_on_deck = "Big"
    _, res_a8_big, _ = _rr_params(st_a8_big, dev_r=1, next_em=False, boss_em=True, rr_a=False, slot="Big")
    assert res_a8_big == 10, f"Expected Ante 8 Big boss_em res=10, got {res_a8_big}"
    st_a6_big = base_state(ante=6, money=25, stake=8, state_name="SHOP")
    st_a6_big.blind_on_deck = "Big"
    _, res_a6_big, _ = _rr_params(st_a6_big, dev_r=1, next_em=False, boss_em=True, rr_a=False, slot="Big")
    assert res_a6_big == 15, f"Expected Ante 6 Big boss_em res=15, got {res_a6_big}"

    # 2. `boss_emerg_rr` vs `boss_emerg_sim` split inside `_eval_boosters_and_reroll_v4`:
    #    - Ante 3 Small (`p_next=0.95, p_boss=0.60 < 0.75`): `boss_emerg_rr=True`, `boss_emerg_sim=False` -> `emerg=False`!
    #    - Ante 5 Big (`p_next=0.95, p_boss=0.60 < 0.85`): BOTH True -> `emerg=True`, `rank_by_boss=True`!
    seen_rr_flags: List[bool] = []
    seen_ss_flags: List[Tuple[bool, bool, Optional[float]]] = []
    orig_rrp = search_v4._rr_p_v4
    orig_ss = search_v4._score_synth_v4

    def _spy_rrp(st_x, dev_r, ne, be, ra, sl, hs=0.0, *a, **kw):
        seen_rr_flags.append(bool(be))
        return orig_rrp(st_x, dev_r, ne, be, ra, sl, hs, *a, **kw)

    def _spy_ss(synth, ctx_x, dev_r, fast_f, dc_s=None, emerg=False, *a, **kw):
        seen_ss_flags.append((bool(emerg), bool(kw.get("rank_by_boss", False)), kw.get("p_boss_ref")))
        return [0.5] * len(synth)

    monkeypatch.setattr(search_v4, "_rr_p_v4", _spy_rrp)
    monkeypatch.setattr(search_v4, "_score_synth_v4", _spy_ss)

    ctx_sp = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2, eval_mode=True)
    st_a3_sm = base_state(ante=3, money=30, stake=8, state_name="SHOP")
    st_a3_sm.blind_on_deck = "Small"
    search_v4._eval_boosters_and_reroll_v4(
        st_a3_sm, ctx_sp, dev_rounds=15, j_stay=0.5, j_fight_stay=0.5, dc_sig={},
        allow_reroll=True, p_next_stay=0.95, p_boss_stay=0.60, hs_stay=1.0,
    )
    assert seen_rr_flags and seen_rr_flags[-1] is False, f"Expected boss_emerg_rr=False on A3 Small p_boss=0.60: {seen_rr_flags}"
    assert seen_ss_flags and seen_ss_flags[-1][:2] == (False, False), f"Expected emerg=False on A3 Small p_boss=0.60: {seen_ss_flags}"

    seen_rr_flags.clear()
    seen_ss_flags.clear()
    st_a5_big = base_state(ante=5, money=30, stake=8, state_name="SHOP")
    st_a5_big.blind_on_deck = "Big"
    st_a5_big.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 11000},
        "Big": {"state": "Select", "key": "bl_big", "chips_needed": 16500},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "chips_needed": 22000},
    }
    search_v4._eval_boosters_and_reroll_v4(
        st_a5_big, ctx_sp, dev_rounds=10, j_stay=0.5, j_fight_stay=0.5, dc_sig={},
        allow_reroll=True, p_next_stay=0.95, p_boss_stay=0.60, hs_stay=1.0,
    )
    assert seen_rr_flags and seen_rr_flags[-1] is True
    assert seen_ss_flags and seen_ss_flags[-1][:2] == (False, False), (
        f"Expected emerg=False on healthy A5 Big p_boss=0.60: {seen_ss_flags}"
    )

    seen_rr_flags.clear()
    seen_ss_flags.clear()
    search_v4._eval_boosters_and_reroll_v4(
        st_a5_big, ctx_sp, dev_rounds=10, j_stay=0.5, j_fight_stay=0.5, dc_sig={},
        allow_reroll=True, p_next_stay=0.95, p_boss_stay=0.25, hs_stay=1.0,
    )
    assert seen_rr_flags and seen_rr_flags[-1] is True
    assert seen_ss_flags and seen_ss_flags[-1] == (True, True, 0.25), (
        f"Expected emerg=True, rank_by_boss=True, p_boss_ref=0.25 on lethal A5 Big: {seen_ss_flags}"
    )
    monkeypatch.setattr(search_v4, "_rr_p_v4", orig_rrp)
    monkeypatch.setattr(search_v4, "_score_synth_v4", orig_ss)

    # 3. `_eval_combat_2stage_v4` with `rank_by_boss=True` caps Stage-2 promotions strictly at `<= 24` keys
    #    even when ALL 40 unique keys have `p_next=0.99` and `p_boss >= p_boss_ref - 0.06`!
    states_40: List[GameState] = []
    for k in range(40):
        sk = base_state(ante=5, money=10 + k, stake=8, state_name="SHOP")
        sk.jokers = [make_joker("j_joker", index=1, sort_id=1, ability={"mult": float(k)})]
        states_40.append(sk)
    s1_calls: List[int] = []
    s2_calls: List[int] = []

    def _fake_ec_2st(s_x, n_samples=6, **kw):
        m_id = int(float(s_x.jokers[0].ability["mult"]))
        if n_samples == 6:
            s1_calls.append(m_id)
        else:
            s2_calls.append(m_id)
        pb = 0.65 + 0.005 * m_id  # ALL 40 pass p_boss >= 0.70 - 0.06 = 0.64!
        return CombatStats(
            p_next=0.99, q25_next=20000.0, mean_next=22000.0, hands_saved=1.5, next_target=10000.0,
            p_boss=min(0.99, pb), q25_boss=10000.0 + 100.0 * m_id, mean_boss=12000.0, boss_target=20000.0,
            ante8_2x_ratio=0.5, ante8_6x_ratio=0.2, has_boss_counter=False,
        )

    monkeypatch.setattr(search_v4, "evaluate_combat", _fake_ec_2st)
    ctx_2st = V4SolverContext(model=BootstrapValueV0(), combat_cache=None)
    out_c = search_v4._eval_combat_2stage_v4(
        states_40, ctx_2st, ns=12, need_clean=True, sc={}, p_base_ref=0.99, rank_by_boss=True, p_boss_ref=0.70,
    )
    assert len(out_c) == 40
    assert len(s1_calls) == 40
    assert len(s2_calls) <= 24, f"rank_by_boss=True failed to cap Stage-2 promotions <= 24: got {len(s2_calls)}"
    assert 0 in s2_calls and 39 in s2_calls, f"Expected k0 (0) and top boss key (39) in Stage-2 promotions: {s2_calls}"

    # 4. Ante 7/8 Finisher `< 0.95` check in `_eval_j_full_batch_v4` triggers boss reroll on `p_boss=0.92` (non-counter)!
    rr_seen_bkeys: List[str] = []
    orig_abp = search_v4._alt_boss_pool

    def _spy_abp_a78(s_x, b_key, cap=None):
        rr_seen_bkeys.append(f"{s_x.ante}:{b_key}")
        return orig_abp(s_x, b_key, cap=cap)

    monkeypatch.setattr(search_v4, "_alt_boss_pool", _spy_abp_a78)
    monkeypatch.setattr(
        search_v4,
        "_eval_j_fight_batch_v4",
        lambda st_in, *a, **kw: (
            [0.70] * len(st_in),
            [
                CombatStats(
                    p_next=0.99, q25_next=50000.0, mean_next=55000.0, hands_saved=2.0, next_target=40000.0,
                    p_boss=0.92, q25_boss=70000.0, mean_boss=80000.0, boss_target=100000.0,
                    ante8_2x_ratio=0.9, ante8_6x_ratio=0.5, has_boss_counter=False,
                )
                for _ in st_in
            ],
        ),
    )
    st_a7 = base_state(ante=7, money=25, stake=8, state_name="SHOP")
    st_a7.vouchers = ["v_directors_cut"]
    st_a7.blind_on_deck = "Big"
    st_a7.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 35000},
        "Big": {"state": "Select", "key": "bl_big", "chips_needed": 52500},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "chips_needed": 70000},
    }
    st_a8f = copy.deepcopy(st_a7)
    st_a8f.ante = 8
    st_a8f.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 50000},
        "Big": {"state": "Select", "key": "bl_big", "chips_needed": 75000},
        "Boss": {"state": "Upcoming", "key": "bl_final_heart", "chips_needed": 100000},
    }
    _eval_j_full_batch_v4([st_a7, st_a8f], ctx_sp, 6, sig_cache={})
    assert "7:bl_hook" in rr_seen_bkeys and "8:bl_final_heart" in rr_seen_bkeys, (
        f"Expected Ante 7 and bl_final_* < 0.95 to trigger boss reroll check, got {rr_seen_bkeys}"
    )


def test_w17a_atomic_big_use_boss_pe_and_directors_cut_rr_big_credit(monkeypatch: pytest.MonkeyPatch) -> None:
    """W17 Batch A #3: Atomic `use_boss_pe` on Big (`p_b0 < 0.50`) + `v_directors_cut` `_rr_big` credit blocks lethal Boss exit."""
    st_big = base_state(ante=5, money=20, stake=8, state_name="SHOP")
    st_big.round = 13
    st_big.blind_on_deck = "Big"
    st_big.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 11000},
        "Big": {"state": "Select", "key": "bl_big", "chips_needed": 16500},
        "Boss": {"state": "Upcoming", "key": "bl_plant", "chips_needed": 22000},
    }
    st_big.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_big.shop_vouchers = [
        ShopItem(index=1, sort_id=301, key="v_directors_cut", set="Voucher", name="Director's Cut", cost=10),
    ]
    st_big.shop_boosters = [
        ShopItem(index=1, sort_id=302, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
    ]

    # Part A: Verify `_eval_j_full_batch_v4` populates `sig_cache["_rr_big"]` for Big state owning `v_directors_cut`,
    #         and `_eff_p(..., include_boss=True)` gives `_rr_big` credit while penalizing un-rerollable lethal Boss!
    def _fake_fight_big(st_in, *a, **kw):
        j_out, c_out = [], []
        for s in st_in:
            bkey = str((s.blind_choices or {}).get("Boss", {}).get("key", "bl_plant"))
            if bkey == "bl_plant":
                j_out.append(0.14)
                c_out.append(
                    CombatStats(
                        p_next=0.98, q25_next=25000.0, mean_next=28000.0, hands_saved=1.5, next_target=16500.0,
                        p_boss=0.12, q25_boss=8000.0, mean_boss=10000.0, boss_target=22000.0,
                        ante8_2x_ratio=0.4, ante8_6x_ratio=0.15, has_boss_counter=True,
                    )
                )
            else:
                j_out.append(0.72)
                c_out.append(
                    CombatStats(
                        p_next=0.98, q25_next=25000.0, mean_next=28000.0, hands_saved=1.5, next_target=16500.0,
                        p_boss=0.88, q25_boss=26000.0, mean_boss=29000.0, boss_target=22000.0,
                        ante8_2x_ratio=0.6, ante8_6x_ratio=0.3, has_boss_counter=False,
                    )
                )
        return j_out, c_out

    monkeypatch.setattr(search_v4, "_eval_j_fight_batch_v4", _fake_fight_big)
    st_dc = copy.deepcopy(st_big)
    st_dc.vouchers = ["v_directors_cut"]
    st_dc.money = 10
    sc_big: Dict[Any, Any] = {}
    ctx_b = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2, eval_mode=True)
    jf_b, _, cb_b = _eval_j_full_batch_v4([st_big, st_dc], ctx_b, 6, sig_cache=sc_big)
    sig_dc = search_v4._state_sig(st_dc, sc_big)
    assert sig_dc in sc_big.get("_rr_big", {}), f"Expected _rr_big populated for Big + v_directors_cut: {sc_big.keys()}"
    assert abs(sc_big["_rr_big"][sig_dc] - 0.88) < 1e-5
    pe_inc = search_v4._eff_p([st_big, st_dc], jf_b, cb_b, sc_big, include_boss=True)
    assert abs(pe_inc[0] - 0.14) < 1e-5, f"Unprotected Big lethal Boss should have low p_eff: {pe_inc[0]}"
    assert abs(pe_inc[1] - 0.88) < 1e-5, f"v_directors_cut Big state should receive _rr_big=0.88 credit: {pe_inc[1]}"

    # Part B: Full `solve_shop_v4` with adversarial `q_neural` preferring `exit` on Big (`p_b0=0.12 < 0.50`)!
    #         Atomic `use_boss_pe=True` sets `p_eff_shop[exit]=0.14` vs `p_eff_shop[v_directors_cut]=0.88` -> blocks exit!
    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", lambda *a, **kw: ({1: 0.15}, 0.15))
    slots_b = enumerate_macro_actions_v4(st_big, phase="SHOP")
    exit_b = next(sl.slot_idx for sl in slots_b if sl.legal and sl.act_type == ACT_TYPE_MAP["next_round"])
    dc_b = next(sl.slot_idx for sl in slots_b if sl.legal and sl.act_type == ACT_TYPE_MAP["buy_voucher"])
    adv_model = _ControlledV4Model(
        q_by_slot={exit_b: 0.99, dc_b: 0.05},
        logit_by_slot={exit_b: 20.0, dc_b: -10.0},
    )
    ctx_adv = V4SolverContext(
        model=adv_model, n_sim_samples=6, booster_draws=2, reroll_draws=2,
        q_weight=0.45, pol_weight=0.05, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    dec_b = solve_shop_v4(st_big, ctx_adv)
    assert dec_b.action == "buy_voucher", f"Atomic use_boss_pe failed to block lethal Big Boss exit: {dec_b}"

    # Part C: No real Boss rescuer + ante-rewound `v_hieroglyph` + held `c_death` (`pv_br` preview in flat1[1:])!
    #         MUST keep `use_boss_pe=False` so suicidal sell (`p_next=0.05`) is blocked on Big Blind!
    st_no_resc = copy.deepcopy(st_big)
    st_no_resc.shop_vouchers = [
        ShopItem(index=1, sort_id=401, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10),
    ]
    st_no_resc.consumables = [
        ConsumableCard(index=1, sort_id=502, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, can_use=False),
    ]
    st_no_resc.jokers = [
        make_joker("j_stuntman", index=1, sort_id=1, sell_cost=3, eternal=False, ability={"extra": {"chip_mod": 250}}),
    ]

    def _fake_fight_no_resc(states, *a, **kw):
        j_out, c_out = [], []
        for s in states:
            if not s.jokers:
                # Suicidal sell of sole scorer drops Big p_next to 0.05!
                j_out.append(0.02)
                c_out.append(
                    CombatStats(
                        p_next=0.05, q25_next=2000.0, mean_next=2500.0, hands_saved=0.0, next_target=16500.0,
                        p_boss=0.02, q25_boss=2000.0, mean_boss=2500.0, boss_target=22000.0,
                        ante8_2x_ratio=0.05, ante8_6x_ratio=0.02, has_boss_counter=True,
                    )
                )
            elif int(s.ante) < int(st_no_resc.ante) or s.full_deck is not st_no_resc.full_deck:
                # Ante-rewound v_hieroglyph OR held c_death pv_br preview (consumables popped) looks strong!
                j_out.append(0.85)
                c_out.append(
                    CombatStats(
                        p_next=0.99, q25_next=30000.0, mean_next=35000.0, hands_saved=2.0, next_target=6000.0,
                        p_boss=0.95, q25_boss=30000.0, mean_boss=35000.0, boss_target=12000.0,
                        ante8_2x_ratio=0.5, ante8_6x_ratio=0.2, has_boss_counter=False,
                    )
                )
            else:
                j_out.append(0.14)
                c_out.append(
                    CombatStats(
                        p_next=0.96, q25_next=25000.0, mean_next=28000.0, hands_saved=1.5, next_target=16500.0,
                        p_boss=0.12, q25_boss=8000.0, mean_boss=10000.0, boss_target=22000.0,
                        ante8_2x_ratio=0.4, ante8_6x_ratio=0.15, has_boss_counter=True,
                    )
                )
        return j_out, c_out

    monkeypatch.setattr(search_v4, "_eval_j_fight_batch_v4", _fake_fight_no_resc)
    monkeypatch.setattr(
        search_v4,
        "evaluate_combat",
        lambda s, *a, **kw: CombatStats(
            p_next=0.92, q25_next=22000.0, mean_next=24000.0, hands_saved=1.0, next_target=16500.0,
            p_boss=0.08, q25_boss=6000.0, mean_boss=8000.0, boss_target=22000.0,
            ante8_2x_ratio=0.35, ante8_6x_ratio=0.12, has_boss_counter=True,
        ),
    )
    slots_nr = enumerate_macro_actions_v4(st_no_resc, phase="SHOP")
    sell_nr = next(sl.slot_idx for sl in slots_nr if sl.legal and sl.act_type == ACT_TYPE_MAP["sell_joker"])
    adv_nr = _ControlledV4Model(
        q_by_slot={sell_nr: 0.99},
        logit_by_slot={sell_nr: 20.0},
    )
    ctx_nr = V4SolverContext(
        model=adv_nr, n_sim_samples=6, booster_draws=2, reroll_draws=2,
        q_weight=0.45, pol_weight=0.05, v_shop_leaf_weight=0.0, eval_mode=True,
    )
    dec_nr = solve_shop_v4(st_no_resc, ctx_nr)
    assert dec_nr.action != "sell_joker", f"False _s1_boss_resc disarmed Big Blind survival against suicidal sell: {dec_nr}"


def test_w17a_a8_rr_roots_crn_merge_a8_rule_b_pick2_and_tr_damp_010_005(monkeypatch: pytest.MonkeyPatch) -> None:
    """W17 Batch A #4: `a8_rr_roots` CRN merge (single batched `_eval_boosters_and_reroll_v4`), A8 Rule (b) K=2 Arcana/Spectral mega_in, & `_tr_damp` 0.10/0.05."""
    # Part A: `a8_rr_roots` CRN merge on Ante 8 Boss (`dev_rounds == 0`, `shop_boosters=[]`)!
    st_a8 = base_state(ante=8, money=12, stake=8, state_name="SHOP")
    st_a8.round = 23
    st_a8.reroll_cost = 5
    st_a8.blind_on_deck = "Boss"
    st_a8.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 50000},
        "Big": {"state": "Defeated", "key": "bl_big", "chips_needed": 75000},
        "Boss": {"state": "Select", "key": "bl_final_acorn", "chips_needed": 100000},
    }
    st_a8.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=6, eternal=False),
        make_joker("j_stuntman", index=2, sort_id=2, sell_cost=4, eternal=True),
    ]
    st_a8.consumables = [
        ConsumableCard(index=1, sort_id=501, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
    ]
    st_a8.shop_jokers = []
    st_a8.shop_vouchers = []
    st_a8.shop_boosters = []

    ebr_calls: List[List[str]] = []
    orig_ebr = search_v4._eval_boosters_and_reroll_v4

    def _spy_ebr_a8(*args, **kwargs):
        sr = kwargs.get("shelf_roots", ())
        ebr_calls.append([f"{r[0].decision.action}:{r[0].decision.reason}" for r in sr])
        return orig_ebr(*args, **kwargs)

    monkeypatch.setattr(
        search_v4,
        "_eval_j_full_batch_v4",
        lambda st_in, *a, **kw: (
            [0.45] * len(st_in),
            [0.45] * len(st_in),
            [
                CombatStats(
                    p_next=0.45, q25_next=80000.0, mean_next=90000.0, hands_saved=0.0, next_target=100000.0,
                    p_boss=0.45, q25_boss=80000.0, mean_boss=90000.0, boss_target=100000.0,
                    ante8_2x_ratio=0.9, ante8_6x_ratio=0.5, has_boss_counter=False,
                )
                for _ in st_in
            ],
        ),
    )
    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", _spy_ebr_a8)
    monkeypatch.setattr(search_v4, "_score_synth_v4", lambda synth, *a, **kw: [0.45] * len(synth))

    ctx_a8 = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2, eval_mode=True)
    solve_shop_v4(st_a8, ctx_a8)
    assert len(ebr_calls) == 1, f"Expected single CRN-merged _eval_boosters_and_reroll_v4 call, got {len(ebr_calls)}: {ebr_calls}"
    merged_roots = ebr_calls[0]
    assert any("use c_hermit" in r for r in merged_roots), f"Expected inc_money c_hermit merged into roots: {merged_roots}"
    assert any(r.startswith("sell_joker:") for r in merged_roots), f"Expected sb_t sell_joker merged into roots: {merged_roots}"

    # Part B: Ante 8 Boss (`dev_rounds == 0`) Rule (b) allows `K=2` AND includes Rule (b) Mega Arcana in `mega_in`!
    st_a8_rb = copy.deepcopy(st_a8)
    st_a8_rb.money = 40
    st_a8_rb.consumables = []
    st_a8_rb.jokers = [make_joker("j_stuntman", index=1, sort_id=1, sell_cost=4, eternal=True)]
    st_a8_rb.shop_jokers = [
        ShopItem(index=1, sort_id=601, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=602, key="j_wily", set="Joker", name="Wily Joker", cost=4, rarity=1),
        ShopItem(index=3, sort_id=603, key="j_clever", set="Joker", name="Clever Joker", cost=4, rarity=1),
    ]
    st_a8_rb.shop_boosters = [
        ShopItem(index=1, sort_id=604, key="p_arcana_mega_1", set="Booster", name="Mega Arcana Pack", cost=8, choose=2, extra=5),
    ]
    rb_captured: List[Tuple[Any, ...]] = []
    mega_lens: List[int] = []
    orig_em2 = search_v4._eval_mega_2nd_v4

    def _spy_ebr_rb(*args, **kwargs):
        rb_captured.extend(kwargs.get("shelf_roots", ()))
        return orig_ebr(*args, **kwargs)

    def _spy_em2_rb(mega_in, *args, **kwargs):
        mega_lens.append(len(mega_in))
        return {}

    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", _spy_ebr_rb)
    monkeypatch.setattr(search_v4, "_eval_mega_2nd_v4", _spy_em2_rb)
    solve_shop_v4(st_a8_rb, ctx_a8)
    rb_a8 = [sr for sr in rb_captured if len(sr) >= 12 and bool(sr[11])]
    assert len(rb_a8) == 2, f"Expected Rule (b) K=2 on Ante 8 Boss (dev_rounds==0), got {len(rb_a8)}"
    assert mega_lens == [3], f"Expected base + 2 Rule (b) Mega Arcana packs in mega_in (len==3), got {mega_lens}"

    # Part C: `_tr_damp` onset `0.10` / scale `0.05` exact formula verification on `gap = 0.10` vs `gap = 0.15`!
    st_td = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    st_td.shop_jokers = [
        ShopItem(index=1, sort_id=701, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=702, key="j_wily", set="Joker", name="Wily Joker", cost=4, rarity=1),
    ]
    slots_td = enumerate_macro_actions_v4(st_td, phase="SHOP")
    leg_td = [i for i, sl in enumerate(slots_td) if sl.legal]
    e_i, b10_i, g15_i = leg_td[0], leg_td[1], leg_td[2]
    qt_td = np.zeros(A_MAX_V4, dtype=np.float32)
    qt_td[e_i] = 0.80
    qt_td[b10_i] = 0.70  # gap = 0.10 -> damp = 1.0
    qt_td[g15_i] = 0.65  # gap = 0.15 -> damp = exp(-(0.15 - 0.10) / 0.05) = exp(-1)
    qn_td = np.zeros(A_MAX_V4, dtype=np.float32)
    qn_td[e_i] = 0.40
    qn_td[b10_i] = 0.90
    qn_td[g15_i] = 0.95
    lg_td = np.full(A_MAX_V4, -1e4, dtype=np.float32)
    for a in leg_td:
        lg_td[a] = 0.0
    pe_td = np.full(A_MAX_V4, 0.95, dtype=np.float32)
    ctx_td = V4SolverContext(model=BootstrapValueV0(), q_weight=0.45, pol_weight=0.05, q_temp=0.015, eval_mode=True)
    res_td = _fuse_v4_policy_q(
        state=st_td, phase="SHOP", slots=slots_td, q_tree=qt_td,
        dec_ctx=np.zeros(DEC_CTX_V4, dtype=np.float32),
        act_ints=np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32),
        act_nums=np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32),
        exit_idx=e_i, eps_exit=0.0, suppressed=set(), ctx=ctx_td,
        policy_logits=lg_td, q_neural_raw=qn_td, v_fast=0.60, v_shop=0.60, has_q_head=True,
        p_eff=pe_td,
    )
    assert abs(float(res_td.q_blend[b10_i]) - (0.55 * 0.70 + 0.45 * 0.90)) < 1e-5
    aw_15 = 0.45 * math.exp(-(0.15 - 0.10) / 0.05)
    assert abs(float(res_td.q_blend[g15_i]) - ((1.0 - aw_15) * 0.65 + aw_15 * 0.95)) < 1e-5






