"""Targeted unit tests for Wave 18.1 (Grandmaster Fusion Math, 3 Exact Physics Fixes, 2x Shop Speedup, & W18 Hotfixes)."""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, PlayingCard, ShopItem
from balatro_ai.solver_v2 import transitions as v2_trans
from balatro_ai.solver_v2.fast_sim import CombatStats, remaining_horizon
from balatro_ai.solver_v2.semantics import infer_primary_hand
from balatro_ai.solver_v2.transitions import (
    _card_copy_q,
    _deck_rank_counts,
    _destroy_val,
    _live_jk,
    _synth_temp_hand,
    expand_hand_preview_branches,
    pick_best_consumable_targets,
    should_hold_in_round_tarot,
    should_wait_for_better_target,
)
from balatro_ai.solver_v2.value_model import BootstrapValueV0
from balatro_ai.solver_v4 import search_v4
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    A_MAX_V4,
    DEC_CTX_V4,
    enumerate_macro_actions_v4,
    find_exit_slot_idx,
)
from balatro_ai.solver_v4.physics import (
    apply_blind_win_transition_v4,
    expected_liquid_cash_per_round,
    ox_wipes_cash_v4,
)
from balatro_ai.solver_v4.search_v4 import (
    V4SolverContext,
    _boss_emerg_rr_thr,
    _boss_emerg_sim_thr,
    _count_rolls,
    _eval_j_fight_batch_v4,
    _eval_mega_2nd_v4,
    _fuse_v4_policy_q,
    _rr_p_v4,
    _screen_swap_bases_v4,
    solve_blind_select_v4,
    solve_pack_v4,
    solve_shop_v4,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker


def _cs(p_next: float, p_boss: Optional[float] = None, hs: float = 1.0) -> CombatStats:
    pb = p_next if p_boss is None else p_boss
    return CombatStats(
        p_next=p_next,
        q25_next=10000.0 * max(0.01, p_next),
        mean_next=12000.0 * max(0.01, p_next),
        hands_saved=hs,
        next_target=10000.0,
        p_boss=pb,
        q25_boss=20000.0 * max(0.01, pb),
        mean_boss=22000.0 * max(0.01, pb),
        boss_target=20000.0,
        ante8_2x_ratio=1.0,
        ante8_6x_ratio=0.5,
        has_boss_counter=False,
    )


# ---------------------------------------------------------------------------
# Fix 1 — V-Scaled Policy Fusion, Horizon-Annealed qw, & Relative Safety Guards
# ---------------------------------------------------------------------------


def test_fix1_v_scaled_policy_horizon_annealed_qw_and_relative_safety() -> None:
    """Fix 1a/1b/1c: V-scaled log_pi, terminal qw_eff==0.0 / A8 Big 0.5x, and 0.046->0.005 relative blunder veto."""
    st = base_state(ante=5, money=12, stake=8, state_name="SHOP")
    st.round = 13
    st.blind_on_deck = "Small"
    st.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_joker", set="Joker", name="Joker", cost=2, rarity=1),
        ShopItem(index=2, sort_id=102, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=103, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]
    slots = enumerate_macro_actions_v4(st, phase="SHOP")
    exit_i = find_exit_slot_idx(slots)
    buy1_i = next(sl.slot_idx for sl in slots if sl.legal and "j_joker" in sl.key)
    buy2_i = next(sl.slot_idx for sl in slots if sl.legal and "j_sly" in sl.key)
    boost_i = next(sl.slot_idx for sl in slots if sl.legal and "p_buffoon_normal_1" in sl.key)
    legal_m = np.array([i < len(slots) and slots[i].legal for i in range(A_MAX_V4)], dtype=bool)

    zeros_dec = np.zeros(DEC_CTX_V4, dtype=np.float32)
    zeros_ai = np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32)
    zeros_an = np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32)

    # 1a. Low-V recovery: q_best_tree=0.046 vs qa=0.036; unscaled 0.025*2.0=0.050 would swamp 0.010 gap,
    # while V-scaled pw_eff = 0.025 * (4*0.046*0.954) = 0.004388 keeps 0.046 ahead AND log_pi_old 100% pure!
    qt_1a = np.zeros(A_MAX_V4, dtype=np.float32)
    qt_1a[exit_i] = 0.046
    qt_1a[buy1_i] = 0.036
    lg_1a = np.full(A_MAX_V4, -20.0, dtype=np.float32)
    lg_1a[exit_i] = 0.0
    lg_1a[buy1_i] = 2.0
    pe_1a = np.full(A_MAX_V4, 0.90, dtype=np.float32)
    ctx_1a = V4SolverContext(model=BootstrapValueV0(), q_weight=0.0, pol_weight=0.025, q_temp=0.015, eval_mode=True)
    res_1a = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=qt_1a,
        dec_ctx=zeros_dec, act_ints=zeros_ai, act_nums=zeros_an,
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_1a,
        policy_logits=lg_1a, q_neural_raw=None, v_fast=0.046, v_shop=0.046, has_q_head=False,
        p_eff=pe_1a,
    )
    assert res_1a.chosen_slot_idx == exit_i, f"V-scaled policy should not swamp low-V q_tree gap: got {res_1a.chosen_slot_idx}"
    exp_lpi = search_v4._masked_log_softmax(lg_1a, legal_m)
    assert np.allclose(res_1a.log_pi_old[legal_m], exp_lpi[legal_m], atol=1e-6)

    # 1b. Horizon-annealed qw_eff: Ante 8 Boss (dev_rounds=0) -> aw0=0.0; Ante 8 Big (dev_rounds=1) -> aw0=0.5*qw
    st_a8_boss = copy.deepcopy(st)
    st_a8_boss.ante = 8
    st_a8_boss.blind_on_deck = "Boss"
    st_a8_boss.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 100000},
        "Big": {"state": "Defeated", "key": "bl_big", "chips_needed": 150000},
        "Boss": {"state": "Select", "key": "bl_final_vessel", "chips_needed": 600000},
    }
    assert remaining_horizon(st_a8_boss)[0] == 0
    qt_1b = np.zeros(A_MAX_V4, dtype=np.float32)
    qt_1b[exit_i] = 0.046
    qt_1b[buy1_i] = 0.040
    qn_1b = np.zeros(A_MAX_V4, dtype=np.float32)
    qn_1b[exit_i] = 0.01
    qn_1b[buy1_i] = 0.99
    lg_eq = np.zeros(A_MAX_V4, dtype=np.float32)
    ctx_1b = V4SolverContext(model=BootstrapValueV0(), q_weight=0.40, pol_weight=0.0, q_temp=0.015, eval_mode=True)
    res_a8b = _fuse_v4_policy_q(
        state=st_a8_boss, phase="SHOP", slots=slots, q_tree=qt_1b,
        dec_ctx=zeros_dec, act_ints=zeros_ai, act_nums=zeros_an,
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_1b,
        policy_logits=lg_eq, q_neural_raw=qn_1b, v_fast=0.046, v_shop=0.046, has_q_head=True,
        p_eff=pe_1a,
    )
    assert math.isclose(float(res_a8b.q_blend[buy1_i]), 0.040, abs_tol=1e-6)
    assert math.isclose(float(res_a8b.q_blend[exit_i]), 0.046, abs_tol=1e-6)
    assert res_a8b.chosen_slot_idx == exit_i

    st_a8_big = copy.deepcopy(st_a8_boss)
    st_a8_big.blind_on_deck = "Big"
    st_a8_big.blind_choices["Big"]["state"] = "Select"
    st_a8_big.blind_choices["Boss"]["state"] = "Upcoming"
    assert remaining_horizon(st_a8_big)[0] == 1
    res_a8big = _fuse_v4_policy_q(
        state=st_a8_big, phase="SHOP", slots=slots, q_tree=qt_1b,
        dec_ctx=zeros_dec, act_ints=zeros_ai, act_nums=zeros_an,
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_1b,
        policy_logits=lg_eq, q_neural_raw=qn_1b, v_fast=0.046, v_shop=0.046, has_q_head=True,
        p_eff=pe_1a,
    )
    # aw0 = 0.40 * (1/2) = 0.20, gap = 0.006 <= 30% of 0.046 -> full aw0 = 0.20
    assert math.isclose(float(res_a8big.q_blend[buy1_i]), 0.80 * 0.040 + 0.20 * 0.99, abs_tol=1e-5)

    # 1c. Relative 0.046 -> 0.005 (-89%) veto:
    # (i) p_eff valid cliff 0.046 -> 0.005 hard-blunder vetoed even under adversarial q_neural=1.0 & logit=25.0
    qt_rel = np.zeros(A_MAX_V4, dtype=np.float32)
    qt_rel[exit_i] = 0.046
    qt_rel[buy1_i] = 0.005
    qn_rel = np.zeros(A_MAX_V4, dtype=np.float32)
    qn_rel[exit_i] = 0.005
    qn_rel[buy1_i] = 1.00
    lg_adv = np.full(A_MAX_V4, -10.0, dtype=np.float32)
    lg_adv[exit_i] = 0.0
    lg_adv[buy1_i] = 25.0
    pe_rel = np.zeros(A_MAX_V4, dtype=np.float32)
    pe_rel[exit_i] = 0.046
    pe_rel[buy1_i] = 0.005
    ctx_rel = V4SolverContext(model=BootstrapValueV0(), q_weight=0.45, pol_weight=0.05, q_temp=0.015, eval_mode=True)
    res_p_veto = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=qt_rel,
        dec_ctx=zeros_dec, act_ints=zeros_ai, act_nums=zeros_an,
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_rel,
        policy_logits=lg_adv, q_neural_raw=qn_rel, v_fast=0.046, v_shop=0.046, has_q_head=True,
        p_eff=pe_rel,
    )
    assert res_p_veto.chosen_slot_idx == exit_i
    assert float(res_p_veto.q_blend[buy1_i]) < float(res_p_veto.q_blend[exit_i])

    # (ii) p_eff=None fallback also hard-blunder vetoes 0.046 -> 0.005
    res_none_veto = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=qt_rel,
        dec_ctx=zeros_dec, act_ints=zeros_ai, act_nums=zeros_an,
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_rel,
        policy_logits=lg_adv, q_neural_raw=qn_rel, v_fast=0.046, v_shop=0.046, has_q_head=True,
        p_eff=None,
    )
    assert res_none_veto.chosen_slot_idx == exit_i

    # (iii) Equal p_eff (0.95 vs 0.95) with 0.046 -> 0.005 q_tree drop: relative _tr_damp severely damps override!
    res_tr = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=qt_rel,
        dec_ctx=zeros_dec, act_ints=zeros_ai, act_nums=zeros_an,
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_rel,
        policy_logits=lg_adv, q_neural_raw=qn_rel, v_fast=0.046, v_shop=0.046, has_q_head=True,
        p_eff=np.full(A_MAX_V4, 0.95, dtype=np.float32),
    )
    exp_td = math.exp(-((0.041 / 0.046) - 0.30) / 0.10)
    assert exp_td < 0.01
    assert math.isclose(float(res_tr.q_blend[buy1_i]), (1.0 - 0.45 * exp_td) * 0.005 + 0.45 * exp_td * 1.00, abs_tol=1e-5)
    assert res_tr.chosen_slot_idx == exit_i

    # (iv) Booster q_tree 0.12->0.08 with safe p_eff 0.90->0.70 is NOT hard-blocked!
    qt_ok = np.zeros(A_MAX_V4, dtype=np.float32)
    qt_ok[exit_i] = 0.12
    qt_ok[boost_i] = 0.08
    qt_ok[buy2_i] = 0.08
    qn_ok = np.zeros(A_MAX_V4, dtype=np.float32)
    qn_ok[exit_i] = 0.10
    qn_ok[boost_i] = 0.90
    qn_ok[buy2_i] = 1.00
    pe_ok = np.zeros(A_MAX_V4, dtype=np.float32)
    pe_ok[exit_i] = 0.90
    pe_ok[boost_i] = 0.70
    pe_ok[buy2_i] = 0.70
    res_ok = _fuse_v4_policy_q(
        state=st, phase="SHOP", slots=slots, q_tree=qt_ok,
        dec_ctx=zeros_dec, act_ints=zeros_ai, act_nums=zeros_an,
        exit_idx=exit_i, eps_exit=0.0, suppressed=set(), ctx=ctx_rel,
        policy_logits=lg_eq, q_neural_raw=qn_ok, v_fast=0.12, v_shop=0.12, has_q_head=True,
        p_eff=pe_ok,
    )
    assert res_ok.chosen_slot_idx == boost_i


# ---------------------------------------------------------------------------
# Fix 2 — Exact bl_ox Cash-Wipe Physics
# ---------------------------------------------------------------------------


def test_fix2_ox_cash_wipe_physics_and_credit_card_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 2: ox_wipes_cash_v4, zero-interest/zero-carryover blind win payout, Credit Card debt safety, & V_cond $0 copy."""
    st = base_state(ante=6, money=50, stake=8, state_name="SHOP")
    st.round = 17
    st.blind_on_deck = "Boss"
    st.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 20000},
        "Big": {"state": "Defeated", "key": "bl_big", "chips_needed": 30000},
        "Boss": {"state": "Select", "key": "bl_ox", "name": "The Ox", "chips_needed": 40000},
    }
    st.hands["Pair"].level = 8
    st.hands["Pair"].played = 25
    st.hands["High Card"].played = 2
    st.targets = {"most_played_poker_hand": "Pair"}
    assert infer_primary_hand(st)[0] == "Pair"

    # Helper positive & negative checks
    assert ox_wipes_cash_v4(st, "Boss") is True
    assert ox_wipes_cash_v4(st, "Big") is False

    st_no_tgt = copy.deepcopy(st)
    st_no_tgt.targets = {}
    assert ox_wipes_cash_v4(st_no_tgt, "Boss") is True  # hands[*].played fallback

    st_mismatch = copy.deepcopy(st)
    st_mismatch.targets = {"most_played_poker_hand": "Flush"}
    assert ox_wipes_cash_v4(st_mismatch, "Boss") is False

    st_chicot = copy.deepcopy(st)
    st_chicot.jokers = [make_joker("j_chicot", index=1, sort_id=1)]
    assert ox_wipes_cash_v4(st_chicot, "Boss") is False

    st_dis = copy.deepcopy(st)
    st_dis.state_name = "SELECTING_HAND"
    st_dis.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=40000, mult=2.0, boss=True, disabled=True)
    assert ox_wipes_cash_v4(st_dis, "Boss") is False

    # Blind-win transition: $50 cash wiped to $0 before payout -> $0 interest, money == payout ($5 boss + $2 hs = $7)!
    brs_ox = apply_blind_win_transition_v4(st, "Boss", hands_saved=2.0, include_blue_seal=False)
    s_win_ox = brs_ox[0][1]
    st_zero = copy.copy(st)
    st_zero.money = 0
    exp_pay0 = int(round(expected_liquid_cash_per_round(st_zero, slot="Boss", hands_saved=2.0)))
    assert exp_pay0 == 7  # $5 bl_ox + $0 interest + $2 hands_saved
    assert int(s_win_ox.money) == exp_pay0

    # Credit Card debt (money = -12) is untouched / never wiped or penalized!
    st_debt = copy.deepcopy(st)
    st_debt.money = -12
    st_debt.bankrupt_at = -20
    brs_debt = apply_blind_win_transition_v4(st_debt, "Boss", hands_saved=2.0, include_blue_seal=False)
    assert int(brs_debt[0][1].money) == -12 + exp_pay0

    # _eval_j_fight_batch_v4: evaluate_combat sees live $50 cash, _sf_batch_v4 sees $0 copy; debt state sees -$12!
    seen_comb_money: List[int] = []
    seen_sf_money: List[int] = []

    def _spy_ec(s_in: GameState, *a: Any, **kw: Any) -> CombatStats:
        seen_comb_money.append(int(s_in.money))
        return _cs(0.90, 0.90, 2.0)

    def _spy_sf(ctx_x: Any, pairs: Sequence[Tuple[GameState, CombatStats]], sc: Any = None) -> List[float]:
        seen_sf_money.extend(int(s_p.money) for s_p, _ in pairs)
        return [0.5] * len(pairs)

    monkeypatch.setattr(search_v4, "evaluate_combat", _spy_ec)
    monkeypatch.setattr(search_v4, "_sf_batch_v4", _spy_sf)
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6)
    _eval_j_fight_batch_v4([st, st_debt], ctx, n_eff=6)
    assert seen_comb_money == [50, -12]
    assert seen_sf_money == [0, -12]


# ---------------------------------------------------------------------------
# Fix 3 — tag_boss Ante-8 Small 2-Step Lookahead Symmetry
# ---------------------------------------------------------------------------


def test_fix3_tag_boss_ante8_small_2step_lookahead(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 3: Ante 8 Small tag_boss runs 2-step Big->Boss lookahead per showdown branch; Ante 5 keeps not-alt_st guard."""
    st_a8 = base_state(ante=8, money=25, stake=8, state_name="BLIND_SELECT")
    st_a8.round = 22
    st_a8.blind_on_deck = "Small"
    st_a8.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 100000, "tag_key": "tag_boss"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 150000, "tag_key": "tag_economy"},
        "Boss": {"state": "Upcoming", "key": "bl_final_vessel", "chips_needed": 600000, "tag_key": None},
    }

    calls_2step: List[str] = []

    def _fake_j_full(states: Sequence[GameState], *a: Any, **kw: Any) -> Tuple[List[float], List[float], List[CombatStats]]:
        return ([0.40] * len(states), [0.40] * len(states), [_cs(0.90, 0.50, 1.0) for _ in states])

    def _fake_2step(s_b: GameState, j_b: float, c_b: CombatStats, *a: Any, **kw: Any) -> float:
        calls_2step.append(str((s_b.blind_choices or {}).get("Boss", {}).get("key", "")))
        return 0.80

    monkeypatch.setattr(search_v4, "_eval_j_full_batch_v4", _fake_j_full)
    monkeypatch.setattr(search_v4, "_eval_big_to_boss_2step_v4", _fake_2step)

    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6)
    val_a8 = search_v4._eval_skip_blind_full_ante_v4(
        st_a8, "Small", "bl_final_vessel", st_a8.blind_choices["Small"], "tag_boss", ctx, {}, 6, fast=True,
    )
    # 5 Showdown Bosses minus bl_final_vessel == 4 branches, each blended 0.35*0.40 + 0.65*0.80 = 0.66!
    assert len(calls_2step) == 4, f"Expected 4 A8 showdown 2-step calls, got {calls_2step}"
    assert math.isclose(val_a8, 0.35 * 0.40 + 0.65 * 0.80, abs_tol=1e-6)

    # Ante 5 Small tag_boss must NOT call _eval_big_to_boss_2step_v4 (preserves not-alt_st guard!)
    calls_2step.clear()
    st_a5 = copy.deepcopy(st_a8)
    st_a5.ante = 5
    st_a5.round = 13
    st_a5.blind_choices["Boss"] = {"state": "Upcoming", "key": "bl_wall", "chips_needed": 100000, "tag_key": None}
    val_a5 = search_v4._eval_skip_blind_full_ante_v4(
        st_a5, "Small", "bl_wall", st_a5.blind_choices["Small"], "tag_boss", ctx, {}, 6, fast=True,
    )
    assert calls_2step == []
    assert math.isclose(val_a5, 0.40, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# Fix 4 — Madness + Retcon Small/Big Symmetry
# ---------------------------------------------------------------------------


def test_fix4_madness_retcon_small_blind_symmetry() -> None:
    """Fix 4: j_madness + non-Eternal companion on Small Blind with v_retcon must NOT panic-reroll harmless Boss."""
    st = base_state(ante=4, money=35, stake=8, state_name="BLIND_SELECT")
    st.round = 10
    st.vouchers = ["v_retcon"]
    st.blind_on_deck = "Small"
    st.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 10000, "tag_key": "tag_garbage"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 15000, "tag_key": "tag_economy"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 20000, "tag_key": None},
    }
    st.hands["Pair"].level = 7
    st.hands["Pair"].chips = 115
    st.hands["Pair"].mult = 9
    st.jokers = [
        make_joker("j_madness", index=1, sort_id=1, eternal=True, ability={"x_mult": 2.5}),
        make_joker("j_cavendish", index=2, sort_id=2, eternal=False, sell_cost=4),
        make_joker("j_stuntman", index=3, sort_id=3, eternal=True, sell_cost=4),
    ]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=2, reroll_draws=2, q_weight=0.0, pol_weight=0.0)
    dec = solve_blind_select_v4(st, ctx)
    res = ctx.last_result
    assert res is not None
    sel_i = find_exit_slot_idx(res.slots)
    rr_i = next(sl.slot_idx for sl in res.slots if sl.legal and sl.act_type == search_v4._AT_REROLL_BOSS)
    assert dec.action != "reroll_boss", f"Madness + Retcon must not panic-reroll harmless Boss: {dec}"
    assert float(res.q_tree[rr_i]) <= float(res.q_tree[sel_i]) + 1e-4


# ---------------------------------------------------------------------------
# Fix 5 — Boss-Reroll $10 Retcon Cash-Floor Protection & Big p_lrr_s0
# ---------------------------------------------------------------------------


def test_fix5_retcon_cash_floor_and_big_p_lrr_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 5: _rr_p_v4 protects $10 Retcon floor when p_boss<0.50 (no +4 when not rr_a) + Big p_lrr_s0 guard."""
    st11 = base_state(ante=5, money=11, stake=8, state_name="SHOP")
    st11.vouchers = ["v_retcon"]
    st11.reroll_cost = 5
    st11.blind_on_deck = "Boss"
    st11.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 11000},
        "Big": {"state": "Defeated", "key": "bl_big", "chips_needed": 16500},
        "Boss": {"state": "Select", "key": "bl_eye", "chips_needed": 22000},
    }
    rm11, res11, mk11 = _rr_p_v4(st11, dev_r=9, next_em=True, boss_em=False, rr_a=False, slot="Boss", hs=0.0, p_boss=0.20)
    assert res11 == 10
    assert _count_rolls(rm11, 0, 5, res11, mk11) == 0  # $11 -> $6 < $10 blocked!

    # $16 with no +4 allows 1 safe roll ($16 -> $11 >= 10) and stops before 2nd roll ($11 -> $6 < 10)!
    st16 = copy.copy(st11)
    st16.money = 16
    rm16, res16, mk16 = _rr_p_v4(st16, dev_r=9, next_em=True, boss_em=False, rr_a=False, slot="Boss", hs=0.0, p_boss=0.20)
    assert res16 == 10
    assert _count_rolls(rm16, 0, 5, res16, mk16) == 1

    # Ante 8 Boss with Credit Card (bankrupt_at=-20): min_c = (-10) - (-20) = 10 matches rm = money - (-20)!
    st_cc = copy.deepcopy(st11)
    st_cc.ante = 8
    st_cc.money = -9
    st_cc.bankrupt_at = -20
    rm_cc, res_cc, mk_cc = _rr_p_v4(st_cc, dev_r=0, next_em=False, boss_em=False, rr_a=False, slot="Boss", hs=0.0, p_boss=0.10)
    assert rm_cc == 11 and res_cc == 10 and _count_rolls(rm_cc, 0, 5, res_cc, mk_cc) == 0

    # Big Blind p_lrr_s0 guard: when slot0=="Big" and rr_boss_act0 and p_b0<0.50, losing Retcon sets p_eff=min(p_n0, p_b0)
    st_big = base_state(ante=6, money=12, stake=8, state_name="SHOP")
    st_big.round = 16
    st_big.reroll_cost = 5
    st_big.vouchers = ["v_retcon"]
    st_big.blind_on_deck = "Big"
    st_big.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 20000},
        "Big": {"state": "Select", "key": "bl_big", "chips_needed": 30000},
        "Boss": {"state": "Upcoming", "key": "bl_eye", "chips_needed": 40000},
    }
    # Rental jokers (-$6) + Big ($4) -> $12 reaches Boss with $10 (feasible!), while $8 after $4 booster drops to $6 (infeasible!)
    st_big.jokers = [
        make_joker("j_stuntman", index=1, sort_id=1, eternal=True, rental=True),
        make_joker("j_cavendish", index=2, sort_id=2, eternal=True, rental=True),
    ]
    st_big.shop_boosters = [
        ShopItem(index=1, sort_id=201, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]
    assert search_v4._boss_rr_feasible_v4(st_big, "Big", 0.0) is True
    st_big_after_b = copy.copy(st_big)
    st_big_after_b.money = 8
    assert search_v4._boss_rr_feasible_v4(st_big_after_b, "Big", 0.0) is False

    seen_pe: List[Optional[np.ndarray]] = []
    orig_fuse = search_v4._fuse_v4_policy_q

    def _spy_fuse(*a: Any, **kw: Any) -> Any:
        seen_pe.append(kw.get("p_eff"))
        return orig_fuse(*a, **kw)

    monkeypatch.setattr(search_v4, "_fuse_v4_policy_q", _spy_fuse)
    monkeypatch.setattr(
        search_v4,
        "_eval_j_full_batch_v4",
        lambda sts, *a, **kw: (
            [0.65] * len(sts),  # j_full (with Boss reroll) >> j_fight (0.15) -> rr_boss_act0=True!
            [0.15] * len(sts),
            [_cs(0.95, 0.15, 0.0) for _ in sts],
        ),
    )
    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", lambda *a, **kw: ({1: 0.20}, 0.20))

    ctx_b = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2, q_weight=0.0, pol_weight=0.0)
    solve_shop_v4(st_big, ctx_b)
    assert ctx_b.last_result is not None and seen_pe and seen_pe[0] is not None
    b_slot = next(sl.slot_idx for sl in ctx_b.last_result.slots if sl.legal and sl.act_type == search_v4._AT_BUY_BOOSTER)
    rr_slot = next(sl.slot_idx for sl in ctx_b.last_result.slots if sl.legal and sl.act_type == search_v4._AT_REROLL)
    assert math.isclose(float(seen_pe[0][b_slot]), 0.15, abs_tol=1e-5)
    assert math.isclose(float(seen_pe[0][rr_slot]), 0.15, abs_tol=1e-5)


# ---------------------------------------------------------------------------
# Fix 6 — should_hold_in_round_tarot (imm_base >= rem & bl_needle p_b < 0.70)
# ---------------------------------------------------------------------------


def test_fix6_should_hold_in_round_tarot_lethal_and_needle() -> None:
    """Fix 6: Combat-wait blocks gate on imm_base<rem without breaking Baron hold; bl_needle never withholds Glass/Steel."""
    # 1. Already lethal (imm_base >= rem) with j_acrobat & c_empress: skips combat-wait blocks, returns False when hand already best!
    st = base_state(ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st.hands_left = 2
    st.discards_left = 2
    st.jokers = [make_joker("j_acrobat", index=1, sort_id=1)]
    st.hands["Flush"].level = 5
    st.hands["Flush"].played = 12
    ace_sp = make_card("Ace", "Spades", index=1, sort_id=1, seal="Red")
    low_c = make_card("3", "Clubs", index=2, sort_id=2)
    st.hand = [ace_sp, low_c]
    st.remaining_deck = [make_card("4", "Diamonds", index=3, sort_id=3)]
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    # imm_base=50000 >= rem=10000 -> must NOT hold for Acrobat or Flush discard!
    assert should_hold_in_round_tarot(st, "c_empress", [1], [0], [0], 50000.0, 60000.0, 10000.0, 0.99) is False
    # Same state when NOT lethal (imm_base=5000 < rem=10000, imm_nxt=7000 < rem): Acrobat wait DOES fire!
    assert should_hold_in_round_tarot(st, "c_empress", [1], [0], [0], 5000.0, 7000.0, 10000.0, 0.80) is True

    # 2. Baron Steel-on-King optimal stopping still works even when imm_base >= rem!
    st_baron = base_state(ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st_baron.hands_left = 2
    st_baron.discards_left = 2
    st_baron.jokers = [make_joker("j_baron", index=1, sort_id=1)]
    st_baron.hand = [make_card("3", "Clubs", index=1, sort_id=1), make_card("4", "Diamonds", index=2, sort_id=2)]
    st_baron.remaining_deck = [make_card("King", "Spades", index=3 + k, sort_id=3 + k, seal="Red") for k in range(6)]
    st_baron.full_deck = list(st_baron.hand) + list(st_baron.remaining_deck)
    assert should_hold_in_round_tarot(st_baron, "c_chariot", [1], [0], [0], 50000.0, 50000.0, 10000.0, 0.99) is True

    # 3. bl_needle (hands_left==1, discards_left>0, p_b<0.70): never withholds c_justice or c_chariot!
    st_ndl = copy.deepcopy(st_baron)
    st_ndl.blind = BlindInfo(key="bl_needle", name="The Needle", chips_needed=20000, mult=1.0, boss=True)
    st_ndl.hands_left = 1
    st_ndl.discards_left = 2
    assert should_hold_in_round_tarot(st_ndl, "c_justice", [1], [0], [0], 5000.0, 8000.0, 20000.0, 0.40) is False
    assert should_hold_in_round_tarot(st_ndl, "c_chariot", [1], [0], [0], 5000.0, 8000.0, 20000.0, 0.40) is False


# ---------------------------------------------------------------------------
# Fix 7 — _card_copy_q O(N^2) Bottleneck Bit-Exact Parity
# ---------------------------------------------------------------------------


def test_fix7_card_copy_q_precompute_bit_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 7: Precomputed rk_cnt/dev_r matches default _card_copy_q/_destroy_val bit-for-bit and calls remaining_horizon O(1)."""
    st = base_state(ante=6, money=18, stake=8, state_name="SHOP")
    st.hands["Pair"].level = 6
    st.hands["Pair"].played = 15
    st.jokers = [
        make_joker("j_baron", index=1, sort_id=1),
        make_joker("j_mime", index=2, sort_id=2),
        make_joker("j_blackboard", index=3, sort_id=3),
    ]
    # Add diverse seals, enhancements, editions, and extra Kings so cnt_r > 4 branch executes!
    st.full_deck[0].seal = "Blue"
    st.full_deck[1].seal = "Red"
    st.full_deck[1].enhancement = "m_steel"
    st.full_deck[2].edition = "polychrome"
    st.full_deck[2].enhancement = "m_glass"
    for k in range(4):
        st.full_deck.append(make_card("King", "Spades", index=60 + k, sort_id=60 + k))

    for ante, sname, boss_f in ((3, "SHOP", False), (8, "SHOP", False), (8, "SELECTING_HAND", True)):
        st_c = copy.deepcopy(st)
        st_c.ante = ante
        st_c.state_name = sname
        st_c.blind_on_deck = "Boss" if ante == 8 else "Small"
        if boss_f:
            st_c.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=600000, mult=6.0, boss=True)
        ph, ds = infer_primary_hand(st_c)
        jks = _live_jk(st_c)
        rk_f = _deck_rank_counts(st_c.full_deck)
        dr = remaining_horizon(st_c)[0]
        for card in st_c.full_deck:
            q_def = _card_copy_q(card, st_c, ph, ds, jks)
            q_pre = _card_copy_q(card, st_c, ph, ds, jks, rk_f, dr)
            assert q_def == q_pre
            d_def = _destroy_val(card, st_c, ph, ds, True, False, False, jks)
            d_pre = _destroy_val(card, st_c, ph, ds, True, False, False, jks, rk_f, dr)
            assert d_def == d_pre

    # Verify O(1) remaining_horizon calls in _synth_temp_hand / expand_hand_preview_branches / pick_best_consumable_targets
    rh_calls = 0
    orig_rh = v2_trans.remaining_horizon

    def _spy_rh(s_in: GameState) -> Tuple[int, int]:
        nonlocal rh_calls
        rh_calls += 1
        return orig_rh(s_in)

    monkeypatch.setattr(v2_trans, "remaining_horizon", _spy_rh)
    th = _synth_temp_hand(st)
    assert th is not None and len(th) == 8
    assert rh_calls == 1, f"Expected O(1) remaining_horizon call in _synth_temp_hand, got {rh_calls}"

    rh_calls = 0
    for tk in ("c_death", "c_hanged_man", "c_strength", "c_moon", "c_deja_vu"):
        pick_best_consumable_targets(st, tk, th)
    assert rh_calls == 5, f"Expected exactly 1 remaining_horizon call per _card_copy_q tarot, got {rh_calls}"

    rh_calls = 0
    brs = expand_hand_preview_branches(st, "c_death", "Tarot", in_pack=True)
    assert brs and rh_calls <= 3, f"Expected O(1) remaining_horizon calls in expand_hand_preview_branches, got {rh_calls}"

    # Empty full_deck parity check (c_death, c_strength, c_hanged_man, c_chariot, should_wait_for_better_target)
    st_empty = copy.deepcopy(st)
    st_empty.state_name = "SELECTING_HAND"
    st_empty.hand = th
    st_empty.remaining_deck = list(th)
    st_empty.full_deck = []
    assert len(pick_best_consumable_targets(st_empty, "c_death", th)) == 2
    assert len(pick_best_consumable_targets(st_empty, "c_strength", th)) >= 1
    assert isinstance(should_wait_for_better_target(st_empty, "c_death", [1, 8], [0]), bool)


# ---------------------------------------------------------------------------
# Fix 8 — Cap inc_money Swap Roots (8A) & Batch _eval_mega_2nd_v4 Swap Screening (8B)
# ---------------------------------------------------------------------------


def test_fix8a_cap_inc_money_swap_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 8A: Multiple inc_money swaps (e.g. high-sell-cost Egg -> cheap jokers) cap at 1 root with is_rule_b=True."""
    st = base_state(ante=4, money=2, stake=8, state_name="SHOP")
    st.round = 10
    st.reroll_cost = 5
    st.joker_slots = 2
    st.jokers = [
        make_joker("j_stuntman", index=1, sort_id=1, sell_cost=4, eternal=True),
        make_joker("j_egg", index=2, sort_id=2, sell_cost=18, eternal=False),
    ]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_joker", set="Joker", name="Joker", cost=2, rarity=1),
        ShopItem(index=2, sort_id=102, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=3, sort_id=103, key="j_wily", set="Joker", name="Wily Joker", cost=4, rarity=1),
        ShopItem(index=4, sort_id=104, key="j_clever", set="Joker", name="Clever Joker", cost=4, rarity=1),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=105, key="p_arcana_mega_1", set="Booster", name="Mega Arcana Pack", cost=8, choose=2, extra=5),
    ]

    captured_roots: List[Tuple[Any, ...]] = []
    orig_ebr = search_v4._eval_boosters_and_reroll_v4

    def _spy_ebr(*a: Any, **kw: Any) -> Any:
        captured_roots.extend(kw.get("shelf_roots", ()))
        return orig_ebr(*a, **kw)

    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", _spy_ebr)
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2, q_weight=0.0, pol_weight=0.0)
    solve_shop_v4(st, ctx)

    inc_swaps = [
        r for r in captured_roots
        if r[0].decision.action == "sell_joker" and bool(r[0].decision.buy_after_sell_key)
    ]
    assert len(inc_swaps) == 1, f"Expected exactly 1 capped inc_money swap root, got {len(inc_swaps)}: {inc_swaps}"
    assert bool(inc_swaps[0][11]) is True, "Expected capped inc_money swap root marked is_rule_b=True"


def test_fix8b_eval_mega_2nd_batched_swap_screening_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 8B: _eval_mega_2nd_v4 pre-batches all Pick-1 swap screening into ONE _m_fast_v4 call with bit-exact parity."""
    st = base_state(ante=4, money=20, stake=8, state_name="SHOP")
    st.round = 10
    st.joker_slots = 5
    st.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2),
        make_joker("j_sly", index=2, sort_id=2, sell_cost=2, rental=True),
        make_joker("j_wily", index=3, sort_id=3, sell_cost=2),
        make_joker("j_clever", index=4, sort_id=4, sell_cost=2, debuff=True),
        make_joker("j_diet_cola", index=5, sort_id=5, sell_cost=3),
    ]
    # 3 distinct Pick-1 full-slot states (each replacing a different joker -> distinct id(s1.jokers)!)
    s1_a = copy.copy(st)
    s1_a.jokers = [make_joker("j_cavendish", index=1, sort_id=11, sell_cost=4), *st.jokers[1:]]
    s1_b = copy.copy(st)
    s1_b.jokers = [st.jokers[0], st.jokers[1], make_joker("j_duo", index=3, sort_id=12, sell_cost=4), *st.jokers[3:]]
    s1_c = copy.copy(st)
    s1_c.jokers = [*st.jokers[:2], make_joker("j_trio", index=3, sort_id=13, sell_cost=4), *st.jokers[3:]]
    synth = [st, s1_a, s1_b, s1_c]
    scores = [0.40, 0.70, 0.65, 0.60]

    cards = [
        {"index": 1, "sort_id": 21, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "can_select": True},
        {"index": 2, "sort_id": 22, "set": "Joker", "key": "j_duo", "name": "The Duo", "rarity": 3, "can_select": True},
        {"index": 3, "sort_id": 23, "set": "Joker", "key": "j_trio", "name": "The Trio", "rarity": 3, "can_select": True},
        {"index": 4, "sort_id": 24, "set": "Joker", "key": "j_card_sharp", "name": "Card Sharp", "rarity": 2, "can_select": True},
    ]
    skip_br = ((1.0, 0),)
    picks = [
        (skip_br, None),
        (((1.0, 1),), cards[0]),
        (((1.0, 2),), cards[1]),
        (((1.0, 3),), cards[2]),
    ]
    plans = [(0, 2, [(1.0, cards, skip_br, picks)], 0)]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6)

    # Count _m_fast_v4 calls during swap screening (stub _score_synth_v4 to isolate swap screening calls)
    mfast_batches: List[int] = []
    orig_mf = search_v4._m_fast_v4

    def _spy_mf(ctx_x: Any, states: Sequence[GameState], dc: Any = None) -> List[float]:
        mfast_batches.append(len(states))
        return orig_mf(ctx_x, states, dc)

    monkeypatch.setattr(search_v4, "_m_fast_v4", _spy_mf)
    monkeypatch.setattr(search_v4, "_score_synth_v4", lambda m_st, *a, **kw: [0.5 + 0.001 * i for i in range(len(m_st))])

    dc_batched: Dict[Any, Any] = {}
    out_batched = _eval_mega_2nd_v4(
        plans, synth, scores, ctx, dev_r=10, fast=False, fast_c=False, screen_sb=True, dc_sig=dc_batched, emerg=False,
    )
    assert len(mfast_batches) == 1, f"Expected ONE batched _m_fast_v4 call for all 3 Pick-1 states, got {mfast_batches}"
    assert mfast_batches[0] == 15  # 3 Pick-1 states * 5 sellable jokers each

    # Verify bit-exact parity of dc_batched["_ssb"] against unbatched _screen_swap_bases_v4
    dc_ref: Dict[Any, Any] = {}
    for s1 in (s1_a, s1_b, s1_c):
        sb = search_v4._sold_bases(s1)
        _screen_swap_bases_v4(s1, ctx, sb, 2, dc_ref, term=False)
    for ck, (_, keep_ref) in dc_ref["_ssb"].items():
        assert ck in dc_batched["_ssb"]
        assert dc_batched["_ssb"][ck][1] == keep_ref
    assert (0, 0) in out_batched


# ---------------------------------------------------------------------------
# Fix 9 — Decouple _boss_emerg_rr from _boss_emerg_sim & p_b0_urg
# ---------------------------------------------------------------------------


def test_fix9_boss_emerg_rr_sim_decoupling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 9: _boss_emerg_rr_thr vs _boss_emerg_sim_thr thresholds and p_boss_sim separation from p_b0_urg."""
    assert _boss_emerg_rr_thr(8, "Big") == 0.95
    assert _boss_emerg_rr_thr(5, "Big") == 0.75
    assert _boss_emerg_rr_thr(5, "Small") == 0.60
    assert _boss_emerg_rr_thr(4, "Small") == 0.0
    assert _boss_emerg_rr_thr(3, "Big") == 0.0

    assert _boss_emerg_sim_thr(8, "Big") == 0.95
    assert _boss_emerg_sim_thr(5, "Big") == 0.35
    assert _boss_emerg_sim_thr(5, "Small") == 0.0

    # Perishable urgency (p_boss_stay=0.10) triggers boss_emerg_rr=True,
    # while healthy live p_boss_sim=0.90 keeps emerg=False, rank_by_boss=False, p_boss_ref=0.90!
    st_big = base_state(ante=5, money=30, stake=8, state_name="SHOP")
    st_big.blind_on_deck = "Big"
    st_big.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 11000},
        "Big": {"state": "Select", "key": "bl_big", "chips_needed": 16500},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "chips_needed": 22000},
    }
    seen_be: List[bool] = []
    seen_ss: List[Tuple[bool, bool, Optional[float]]] = []
    orig_rrp = search_v4._rr_p_v4

    def _spy_rrp(st_x: Any, dev_r: Any, ne: Any, be: Any, ra: Any, sl: Any, hs: float = 0.0, *a: Any, **kw: Any) -> Any:
        seen_be.append(bool(be))
        return orig_rrp(st_x, dev_r, ne, be, ra, sl, hs, *a, **kw)

    def _spy_ss(synth: Any, ctx_x: Any, dev_r: Any, fast_f: Any, dc_s: Any = None, emerg: bool = False, *a: Any, **kw: Any) -> List[float]:
        seen_ss.append((bool(emerg), bool(kw.get("rank_by_boss", False)), kw.get("p_boss_ref")))
        return [0.5] * len(synth)

    monkeypatch.setattr(search_v4, "_rr_p_v4", _spy_rrp)
    monkeypatch.setattr(search_v4, "_score_synth_v4", _spy_ss)
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2, eval_mode=True)
    search_v4._eval_boosters_and_reroll_v4(
        st_big, ctx, dev_rounds=10, j_stay=0.5, j_fight_stay=0.5, dc_sig={},
        allow_reroll=True, p_next_stay=0.95, p_boss_stay=0.10, hs_stay=1.0, p_boss_sim=0.90,
    )
    assert seen_be and seen_be[-1] is True
    assert seen_ss and seen_ss[-1] == (False, False, 0.90)


# ---------------------------------------------------------------------------
# Fix 10 — Gate hh_i on p_n0 >= 0.85 & Restore jx < 0.85 for Paid Rolls
# ---------------------------------------------------------------------------


def test_fix10_hh_i_low_survival_skip_and_paid_roll_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 10: hh_i skipped when p_next < 0.85 in SHOP/PACK/BLIND_SELECT; paid multi-roll gated on jx < 0.85 (free rc==0 unblocked)."""
    # 1. Paid multi-roll gated when jx >= 0.85 and rc > 0; free reroll (rc == 0) still unblocked!
    cav_shop = ShopItem(index=1, sort_id=901, key="j_cavendish", set="Joker", name="Cavendish", cost=6, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav_shop])])
    st_paid = base_state(ante=3, money=60, stake=8, state_name="SHOP")
    st_paid.round = 7
    st_paid.reroll_cost = 5
    st_paid.free_rerolls = 0
    st_paid.jokers = [make_joker("j_cavendish", index=1, sort_id=1, eternal=True)]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2, q_weight=0.0, pol_weight=0.0)
    dc_paid: Dict[Any, Any] = {}
    search_v4._eval_boosters_and_reroll_v4(
        st_paid, ctx, 14, 0.92, 0.92, dc_paid, allow_reroll=True, p_next_stay=1.0, p_boss_stay=1.0, hs_stay=3.0,
    )
    assert "_rr_sym" not in dc_paid, "Expected paid multi-roll gated when jx=0.92 >= 0.85 and rc>0"

    st_free = copy.deepcopy(st_paid)
    st_free.free_rerolls = 1
    dc_free: Dict[Any, Any] = {}
    search_v4._eval_boosters_and_reroll_v4(
        st_free, ctx, 14, 0.92, 0.92, dc_free, allow_reroll=True, p_next_stay=1.0, p_boss_stay=1.0, hs_stay=3.0,
    )
    assert "_rr_sym" in dc_free and len(dc_free["_rr_sym"][0]) >= 2

    # 2. SHOP hh_i skipped when p_n0 < 0.85 -> buy_and_use c_hermit is NOT penalized by future hold value!
    st_sh = base_state(ante=4, money=8, stake=8, state_name="SHOP")
    st_sh.round = 10
    st_sh.reroll_cost = 99
    st_sh.shop_jokers = [ShopItem(index=1, sort_id=301, key="c_hermit", set="Tarot", name="The Hermit", cost=3)]
    monkeypatch.setattr(
        search_v4,
        "_eval_j_full_batch_v4",
        lambda sts, *a, **kw: (
            [0.30 + 0.01 * int(s.money) for s in sts],
            [0.30 + 0.01 * int(s.money) for s in sts],
            [_cs(0.50, 0.50, 0.0) for _ in sts],
        ),
    )
    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", lambda *a, **kw: ({}, None))
    dec_sh = solve_shop_v4(st_sh, ctx)
    assert dec_sh.action == "buy_and_use", f"At p_n0=0.50<0.85, must buy_and_use c_hermit (hh_i skipped), got {dec_sh}"

    # 3. PACK hh_pk skipped when p_next < 0.85 -> selecting c_hermit receives full unpenalized jv!
    st_pk = base_state(ante=4, money=8, stake=8, state_name="ARCANA_PACK")
    st_pk.round = 10
    st_pk.pack_type = "Arcana Pack"
    st_pk.pack_choices_left = 1
    st_pk.pack_cards = [
        {"index": 1, "sort_id": 401, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
    ]
    dec_pk = solve_pack_v4(st_pk, ctx)
    assert dec_pk.action == "pack_select" and ctx.last_result is not None
    sel_pk = next(sl.slot_idx for sl in ctx.last_result.slots if sl.legal and sl.act_type == search_v4._AT_PACK_SELECT)
    # At $8 -> $16, mocked jv = 0.30 + 0.16 = 0.46; without hh_pk skip, hpen would slash it below 0.46!
    assert math.isclose(float(ctx.last_result.q_tree[sel_pk]), 0.46, abs_tol=1e-5)

    # 4. BLIND_SELECT hh_i skipped when p_sel < 0.85 -> using held c_hermit receives full unpenalized value!
    st_bs = base_state(ante=4, money=8, stake=8, state_name="BLIND_SELECT")
    st_bs.round = 10
    st_bs.blind_on_deck = "Boss"
    st_bs.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "chips_needed": 10000},
        "Big": {"state": "Defeated", "key": "bl_big", "chips_needed": 15000},
        "Boss": {"state": "Select", "key": "bl_hook", "chips_needed": 20000},
    }
    st_bs.consumables = [ConsumableCard(index=1, sort_id=501, key="c_hermit", set="Tarot", name="The Hermit")]
    dec_bs = solve_blind_select_v4(st_bs, ctx)
    assert dec_bs.action == "use_consumable" and ctx.last_result is not None
    use_bs = next(sl.slot_idx for sl in ctx.last_result.slots if sl.legal and sl.act_type == search_v4._AT_USE_HELD_CONS)
    assert math.isclose(float(ctx.last_result.q_tree[use_bs]), 0.46, abs_tol=1e-5)
