"""Comprehensive CPU unit & end-to-end tests for Balatro V3 Exact-Chance KL-Regularized Tree Search."""
from __future__ import annotations

import ast
import copy
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, ShopItem
from balatro_ai.sim.env import HeadlessBalatroClient, _make_v2_dagger_eval_fn, run_headless_game
from balatro_ai.solver_v2.fast_sim import CombatStats
from balatro_ai.solver_v2.transitions import BlindDecision, ConsumableAction, ShopDecision
from balatro_ai.solver_v2.value_model import BootstrapValueV0
from balatro_ai.solver_v3 import (
    ACT_INTS,
    ACT_NUMS,
    A_MAX,
    DEC_CTX_DIM,
    ActionSlot,
    BalatroPolicyValueNet,
    MCTSSearchResult,
    V3SolverContext,
    _SHOP_CONS_MERGED,
    choose_luchador_sell,
    choose_verdant_leaf_sell,
    decide_in_round_consumable,
    encode_decision_and_actions,
    enumerate_macro_actions,
    load_policy_value_model,
    save_policy_value_model,
    solve_blind_select,
    solve_pack,
    solve_shop,
)
from balatro_ai.solver_v3 import mcts_search
from balatro_ai.solver_v3.action_space import ACT_TYPE_MAP
from balatro_ai.tests.conftest import base_state, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_V3_DIR = _REPO_ROOT / "balatro_ai" / "solver_v3"
_V2_CKPT = _REPO_ROOT / "balatro_ai" / "solver_v2" / "checkpoints" / "v2_gold_r10s2_film_0.pt"


def _imported_modules(py_path: Path) -> Set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _assert_valid_mcts_result(res: MCTSSearchResult, expected_phase: str) -> None:
    assert isinstance(res, MCTSSearchResult)
    assert res.phase == expected_phase
    assert 1 <= len(res.slots) <= A_MAX
    assert 0 <= res.chosen_slot_idx < len(res.slots)
    assert res.slots[res.chosen_slot_idx].legal
    assert res.decision == res.slots[res.chosen_slot_idx].decision

    legal_mask = np.array([i < len(res.slots) and res.slots[i].legal for i in range(A_MAX)], dtype=bool)
    assert legal_mask.any()

    assert res.pi_mcts.shape == (A_MAX,) and res.pi_mcts.dtype == np.float32
    assert np.isfinite(res.pi_mcts).all()
    assert (res.pi_mcts >= 0.0).all()
    assert math.isclose(float(res.pi_mcts.sum()), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert float(res.pi_mcts[~legal_mask].sum()) == 0.0

    assert res.log_pi_old.shape == (A_MAX,) and res.log_pi_old.dtype == np.float32
    assert np.isfinite(res.log_pi_old).all()
    assert math.isclose(float(np.exp(res.log_pi_old[legal_mask]).sum()), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert float(np.exp(res.log_pi_old[~legal_mask]).sum()) < 1e-6

    assert math.isfinite(res.v_mcts)
    assert res.q_values.shape == (A_MAX,) and res.q_values.dtype == np.float32
    assert np.isfinite(res.q_values).all()
    assert res.visits.shape == (A_MAX,) and res.visits.dtype == np.int32
    assert (res.visits >= 0).all()
    assert int(res.visits[~legal_mask].sum()) == 0
    assert int(res.visits[res.chosen_slot_idx]) >= 1

    assert res.dec_ctx.shape == (DEC_CTX_DIM,) and res.dec_ctx.dtype == np.float32
    assert np.isfinite(res.dec_ctx).all()
    assert res.act_ints.shape == (A_MAX, ACT_INTS) and res.act_ints.dtype == np.int32
    assert res.act_nums.shape == (A_MAX, ACT_NUMS) and res.act_nums.dtype == np.float32
    assert np.isfinite(res.act_nums).all()


def test_zero_legacy_imports_and_facade_exports() -> None:
    """AST check: ZERO balatro_ai.solver or balatro_ai.train imports in solver_v3/."""
    py_files = sorted(_V3_DIR.glob("*.py"))
    assert len(py_files) >= 4
    for p in py_files:
        mods = _imported_modules(p)
        for mod in mods:
            for bad in ("balatro_ai.solver", "balatro_ai.train"):
                assert mod != bad and not mod.startswith(bad + "."), f"Forbidden import {mod} in {p.name}"

    assert _SHOP_CONS_MERGED is True
    for sym in (
        A_MAX, DEC_CTX_DIM, ACT_INTS, ACT_NUMS, ActionSlot, enumerate_macro_actions,
        encode_decision_and_actions, BalatroPolicyValueNet, save_policy_value_model,
        load_policy_value_model, V3SolverContext, MCTSSearchResult, solve_shop,
        solve_pack, solve_blind_select, choose_luchador_sell, choose_verdant_leaf_sell,
        decide_in_round_consumable,
    ):
        assert sym is not None


class _ControlledPolicyModel:
    """BootstrapValueV0 wrapper emitting user-specified policy logits to test KL policy fusion."""

    def __init__(self, logit_map: Dict[int, float]) -> None:
        self._base = BootstrapValueV0()
        self._logit_map = dict(logit_map)

    def score_fast(self, states: Any) -> np.ndarray:
        return self._base.score_fast(states)

    def score_full(self, pairs: Any) -> np.ndarray:
        return self._base.score_full(pairs)

    def score_policy_and_value(
        self,
        states: Sequence[GameState],
        dec_ctxs: Any,
        act_ints: Any,
        act_nums: Any,
        combats: Optional[Sequence[Optional[CombatStats]]] = None,
    ) -> Tuple[np.ndarray, ...]:
        B = len(states)
        pl = np.full((B, A_MAX), -1e4, dtype=np.float32)
        ai = np.asarray(act_ints)
        for b in range(B):
            for a in range(A_MAX):
                if (int(ai[b, a, 15]) & 1) != 0:
                    pl[b, a] = float(self._logit_map.get(a, 0.0))
        qp = np.full((B, A_MAX), 0.5, dtype=np.float32)
        vf = np.asarray(self._base.score_fast(states), dtype=np.float32)
        if combats is not None:
            vc = np.asarray(self._base.score_full(list(zip(states, combats))), dtype=np.float32)
            return pl, qp, vf, vf.copy(), vc
        return pl, qp, vf, vf.copy()


def test_pol_weight_kl_policy_fusion_breaks_ties_never_overrides_survival() -> None:
    """pol_weight=0.0 gives pure Q_tree; pol_weight=0.02 lets policy break tight +-0.015 ties but NEVER overrides +0.10 survival."""
    # Part 1: Tight Q_tree tie between two strong suit-mult jokers ($2 each in Ante 3) -> pol_weight=0.02 flips choice!
    st_tie = base_state(ante=3, money=12, stake=8, state_name="SHOP")
    st_tie.round = 6
    st_tie.reroll_cost = 20
    st_tie.jokers = []
    st_tie.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_greedy_joker", set="Joker", name="Greedy Joker", cost=2, rarity=1),
        ShopItem(index=2, sort_id=102, key="j_lusty_joker", set="Joker", name="Lusty Joker", cost=2, rarity=1),
    ]
    st_tie.shop_boosters = []
    st_tie.shop_vouchers = []

    # First solve with pol_weight=0.0 to get exact pure Q_tree winner & runner-up
    ctx_pure = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    solve_shop(st_tie, ctx_pure)
    r_pure = ctx_pure.last_result
    assert r_pure is not None
    _assert_valid_mcts_result(r_pure, "SHOP")
    by_k = {sl.key: sl.slot_idx for sl in r_pure.slots}
    idx_a, idx_b = by_k["buy_joker:1:j_greedy_joker"], by_k["buy_joker:2:j_lusty_joker"]
    qa, qb = float(r_pure.q_values[idx_a]), float(r_pure.q_values[idx_b])
    assert qa > float(r_pure.q_values[0]) and qb > float(r_pure.q_values[0])
    assert abs(qa - qb) < 0.020, f"Expected tight Q_tree tie, got {qa:.4f} vs {qb:.4f}"
    # Identify the pure Q winner (including clean tie-breaking) and runner-up
    winner_idx = r_pure.chosen_slot_idx
    assert winner_idx in (idx_a, idx_b)
    runner_idx = idx_b if winner_idx == idx_a else idx_a

    # Now strongly prefer runner_idx in policy logits (+3.0 vs 0.0 -> delta_log_pi = +3.0 -> +0.06 at pol_weight=0.02)
    pol_mod = _ControlledPolicyModel({runner_idx: 3.0, winner_idx: 0.0, 0: -2.0})
    # With pol_weight=0.0, pure Q_tree STILL picks winner_idx!
    ctx_w0 = V3SolverContext(model=pol_mod, n_sim_samples=10, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    solve_shop(st_tie, ctx_w0)
    assert ctx_w0.last_result is not None and ctx_w0.last_result.chosen_slot_idx == winner_idx

    # With pol_weight=0.02, KL policy fusion cleanly flips choice to runner_idx!
    ctx_w2 = V3SolverContext(model=pol_mod, n_sim_samples=10, booster_draws=4, reroll_draws=4, pol_weight=0.02, eval_mode=True)
    solve_shop(st_tie, ctx_w2)
    assert ctx_w2.last_result is not None
    _assert_valid_mcts_result(ctx_w2.last_result, "SHOP")
    assert ctx_w2.last_result.chosen_slot_idx == runner_idx

    # Part 2: Clear +0.10 combat-survival gap (Ante 8 Boss with affordable $4 j_cavendish)
    # Even with policy favoring next_round by +3.0 logits (0.02 * 3.0 = 0.06 < +0.10), survival carry MUST win!
    st_surv = base_state(ante=8, money=10, stake=8, state_name="SHOP")
    st_surv.round = 23
    st_surv.reroll_cost = 5
    st_surv.blind_on_deck = "Boss"
    st_surv.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 50000},
        "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 75000},
        "Boss": {"state": "Select", "key": "bl_final_bell", "name": "Cerulean Bell", "chips_needed": 100000},
    }
    st_surv.hands["Pair"].level = 6
    st_surv.hands["Pair"].chips = 100
    st_surv.hands["Pair"].mult = 8
    st_surv.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
        make_joker("j_sly", index=3, sort_id=3, sell_cost=2, eternal=True),
    ]
    st_surv.shop_jokers = [
        ShopItem(index=1, sort_id=201, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1),
    ]
    st_surv.shop_boosters = []
    st_surv.shop_vouchers = []
    # Find cavendish slot idx
    s_slots = enumerate_macro_actions(st_surv, phase="SHOP")
    cav_idx = next(sl.slot_idx for sl in s_slots if sl.key == "buy_joker:1:j_cavendish")
    adv_pol = _ControlledPolicyModel({0: 3.0, cav_idx: 0.0})
    ctx_surv = V3SolverContext(model=adv_pol, n_sim_samples=12, booster_draws=4, reroll_draws=4, pol_weight=0.02, eval_mode=True)
    dec_surv = solve_shop(st_surv, ctx_surv)
    assert ctx_surv.last_result is not None
    _assert_valid_mcts_result(ctx_surv.last_result, "SHOP")
    assert float(ctx_surv.last_result.q_values[cav_idx]) - float(ctx_surv.last_result.q_values[0]) > 0.10
    assert dec_surv.action == "buy_joker" and dec_surv.index == 1


def test_exact_crn_v_blank_never_beats_next_round_and_directors_cut_credit() -> None:
    """Exact CRN parity: v_blank ($1) NEVER beats next_round on borderline Hook; v_directors_cut gets full credit on Big vs Plant."""
    # 1. Borderline The Hook with v_blank ($1) — identical combat state with -$1 cash must NEVER beat next_round!
    st_hook = base_state(ante=3, money=4, stake=8, state_name="SHOP")
    st_hook.round = 8
    st_hook.reroll_cost = 5
    st_hook.blind_on_deck = "Boss"
    st_hook.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 2000},
        "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 3000},
        "Boss": {"state": "Select", "key": "bl_hook", "name": "The Hook", "chips_needed": 4000},
    }
    st_hook.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True),
        make_joker("j_sly", index=2, sort_id=2, sell_cost=2, eternal=True),
    ]
    st_hook.shop_jokers = []
    st_hook.shop_boosters = []
    st_hook.shop_vouchers = [
        ShopItem(index=1, sort_id=301, key="v_blank", set="Voucher", name="Blank", cost=1),
    ]
    for pw in (0.0, 0.015):
        ctx = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=12, booster_draws=4, reroll_draws=4, pol_weight=pw, eval_mode=True)
        dec = solve_shop(st_hook, ctx)
        res = ctx.last_result
        assert res is not None
        _assert_valid_mcts_result(res, "SHOP")
        vb_idx = next(sl.slot_idx for sl in res.slots if sl.key == "buy_voucher:1:v_blank")
        assert float(res.q_values[vb_idx]) <= float(res.q_values[0]) + 1e-6
        assert dec.action == "next_round"

    # 2. Big Blind facing bl_plant with Photo+Chad+Sock -> v_directors_cut ($10) on shelf MUST get full Boss-reroll credit!
    st_plant = base_state(ante=5, money=25, stake=8, state_name="SHOP")
    st_plant.round = 13
    st_plant.reroll_cost = 5
    st_plant.blind_on_deck = "Big"
    st_plant.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000},
        "Big": {"state": "Select", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500},
        "Boss": {"state": "Upcoming", "key": "bl_plant", "name": "The Plant", "chips_needed": 22000},
    }
    st_plant.hands["Pair"].level = 6
    st_plant.hands["Pair"].chips = 100
    st_plant.hands["Pair"].mult = 8
    st_plant.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
        make_joker("j_sock_and_buskin", index=3, sort_id=3, sell_cost=3, eternal=True),
        make_joker("j_smiley", index=4, sort_id=4, sell_cost=2, eternal=True),
    ]
    st_plant.shop_jokers = []
    st_plant.shop_boosters = []
    st_plant.shop_vouchers = [
        ShopItem(index=1, sort_id=401, key="v_directors_cut", set="Voucher", name="Director's Cut", cost=10),
    ]
    ctx_dc = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=12, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    dec_dc = solve_shop(st_plant, ctx_dc)
    res_dc = ctx_dc.last_result
    assert res_dc is not None
    _assert_valid_mcts_result(res_dc, "SHOP")
    dc_idx = next(sl.slot_idx for sl in res_dc.slots if sl.key == "buy_voucher:1:v_directors_cut")
    assert float(res_dc.q_values[dc_idx]) > float(res_dc.q_values[0])
    assert dec_dc.action == "buy_voucher" and dec_dc.index == 1


def test_multistep_3step_hermit_to_carry_and_booster_then_reroll_symmetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove 3-step (Hermit->carry->exit) AND Booster-then-Reroll symmetry without worthless-pack inflation."""
    # Part 1: 3-step plan — $6 cash, eternal j_joker, held c_hermit ($6 -> $12), unaffordable $10 j_cavendish
    st = base_state(ante=3, money=6, stake=8, state_name="SHOP")
    st.round = 6
    st.reroll_cost = 5
    st.joker_slots = 5
    st.consumable_slots = 2
    st.jokers = [make_joker("j_joker", index=1, sort_id=101, sell_cost=2, eternal=True)]
    st.consumables = [
        ConsumableCard(index=1, sort_id=201, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
    ]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=301, key="j_cavendish", set="Joker", name="Cavendish", cost=10, rarity=1),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=401, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]

    ctx = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=8, reroll_draws=8, eval_mode=True)
    dec1 = solve_shop(st, ctx)
    assert ctx.last_result is not None
    _assert_valid_mcts_result(ctx.last_result, "SHOP")
    assert dec1.action == "use_consumable" and dec1.index == 1
    assert float(ctx.last_result.q_values[ctx.last_result.chosen_slot_idx]) > float(ctx.last_result.q_values[0])

    # Step 2 (after c_hermit -> money=$12): buys j_cavendish ($10)
    st2 = copy.deepcopy(st)
    st2.money = 12
    st2.consumables = []
    st2.last_tarot_planet = "c_hermit"
    dec2 = solve_shop(st2, ctx, shop_actions_taken=1)
    assert ctx.last_result is not None
    _assert_valid_mcts_result(ctx.last_result, "SHOP")
    assert dec2.action == "buy_joker" and dec2.index == 1

    # Step 3 (after buying j_cavendish -> money=$2): exits cleanly
    st3 = copy.deepcopy(st2)
    st3.money = 2
    st3.jokers.append(make_joker("j_cavendish", index=2, sort_id=301, sell_cost=5))
    st3.shop_jokers = []
    dec3 = solve_shop(st3, ctx, shop_actions_taken=2)
    assert ctx.last_result is not None
    _assert_valid_mcts_result(ctx.last_result, "SHOP")
    assert dec3.action == "next_round"

    # Part 2: Booster-then-Reroll symmetry invariant check — worthless $8 pack NEVER beats reroll or next_round!
    st_w = base_state(ante=2, money=25, stake=8, state_name="SHOP")
    st_w.round = 4
    st_w.reroll_cost = 5
    st_w.jokers = [
        make_joker("j_cavendish", index=1, sort_id=11, sell_cost=5),
        make_joker("j_blueprint", index=2, sort_id=12, sell_cost=5),
    ]
    st_w.shop_jokers = []
    st_w.shop_vouchers = []
    st_w.shop_boosters = [
        ShopItem(index=1, sort_id=401, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=8, choose=1, extra=3),
    ]
    worthless_cards = [
        {"index": k, "sort_id": 0, "set": "Default", "rank": "2", "rank_id": 2, "suit": "Clubs",
         "base_chips": 2, "bonus_chips": 0, "enhancement": "none", "edition": None, "seal": None, "can_select": True}
        for k in (1, 2, 3)
    ]
    import balatro_ai.solver_v2.search as v2_search
    monkeypatch.setattr(v2_search, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, worthless_cards)])

    ctx_w = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=8, pol_weight=0.0, eval_mode=True)
    dec_w = solve_shop(st_w, ctx_w)
    res_w = ctx_w.last_result
    assert res_w is not None
    _assert_valid_mcts_result(res_w, "SHOP")
    by_kw = {sl.key: sl.slot_idx for sl in res_w.slots}
    b_idx_w = by_kw["buy_booster:1:p_standard_normal_1"]
    rr_idx_w = by_kw["reroll"]
    # Worthless pack MUST be <= max(next_round, reroll) even WITH Booster-then-Reroll symmetry!
    assert float(res_w.q_values[b_idx_w]) <= max(float(res_w.q_values[0]), float(res_w.q_values[rr_idx_w])) + 1e-6
    assert dec_w.action != "buy_booster"


def test_mega_pack_pick_2_and_pack_consumable_unblock() -> None:
    """Mega Pack Pick-2 picks Hermit (+Fool unlock & $12 shelf carry), and held Hermit primes Fool inside pack."""
    st = base_state(ante=3, money=8, stake=8, state_name="PACK")
    st.round = 6
    st.joker_slots = 5
    st.consumable_slots = 2
    st.jokers = [make_joker("j_joker", index=1, sort_id=10, sell_cost=2)]
    st.last_tarot_planet = ""
    st.pack_type = "Arcana"
    st.pack_choices_left = 2
    st.pack_cards = [
        {"index": 1, "sort_id": 0, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "min_highlighted": 0, "max_highlighted": 0, "can_select": True, "can_use": True},
        {"index": 2, "sort_id": 0, "key": "c_fool", "set": "Tarot", "name": "The Fool", "min_highlighted": 0, "max_highlighted": 0, "can_select": False, "can_use": False},
        {"index": 3, "sort_id": 0, "key": "c_tower", "set": "Tarot", "name": "The Tower", "min_highlighted": 1, "max_highlighted": 1, "can_select": True, "can_use": True},
    ]
    ctx = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4, eval_mode=True)
    ctx._shop_id = mcts_search._shop_sid(st)
    ctx._shop_rem_jokers = (
        ShopItem(index=1, sort_id=501, key="j_cavendish", set="Joker", name="Cavendish", cost=12, rarity=1),
    )

    pdec = solve_pack(st, ctx)
    assert isinstance(pdec, ConsumableAction)
    assert ctx.last_result is not None
    _assert_valid_mcts_result(ctx.last_result, "PACK")
    assert pdec.action == "pack_select" and pdec.index == 1

    # Held c_hermit inside single-pick Arcana Pack containing c_fool (currently disabled since last_tarot_planet=""):
    # Using held c_hermit primes c_fool -> double Hermit cash!
    st_u = base_state(ante=3, money=12, stake=8, state_name="PACK")
    st_u.round = 6
    st_u.consumable_slots = 2
    st_u.last_tarot_planet = ""
    st_u.jokers = [make_joker("j_joker", index=1, sort_id=10, sell_cost=2)]
    st_u.consumables = [
        ConsumableCard(index=1, sort_id=99, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
    ]
    st_u.pack_type = "Arcana"
    st_u.pack_choices_left = 1
    st_u.pack_cards = [
        {"index": 1, "sort_id": 0, "key": "c_fool", "set": "Tarot", "name": "The Fool", "min_highlighted": 0, "max_highlighted": 0, "can_select": False, "can_use": False},
        {"index": 2, "sort_id": 0, "key": "c_tower", "set": "Tarot", "name": "The Tower", "min_highlighted": 1, "max_highlighted": 1, "can_select": True, "can_use": True},
    ]
    ctx_u = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4, eval_mode=True)
    pdec_u = solve_pack(st_u, ctx_u)
    assert ctx_u.last_result is not None
    _assert_valid_mcts_result(ctx_u.last_result, "PACK")
    assert pdec_u.action == "use_consumable" and pdec_u.index == 1


def test_all_three_phases_determinism_gumbel_and_200_seed_safety() -> None:
    """All 3 phases emit valid MCTSSearchResult, 100% deterministic in eval_mode=True, diverse & safe in eval_mode=False."""
    st_bs = base_state(ante=1, money=4, stake=8, state_name="BLIND_SELECT")
    st_bs.round = 0
    st_bs.blind_on_deck = "Small"
    st_bs.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "name": "Small Blind", "chips_needed": 300, "tag_key": "tag_buffoon"},
        "Big": {"state": "Upcoming", "key": "bl_big", "name": "Big Blind", "chips_needed": 450, "tag_key": "tag_coupon"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 600, "tag_key": None},
    }
    st_bs.jokers = []

    st_sh = base_state(ante=2, money=14, stake=8, state_name="SHOP")
    st_sh.round = 4
    st_sh.reroll_cost = 5
    st_sh.jokers = [make_joker("j_joker", index=1, sort_id=1)]
    st_sh.shop_jokers = [
        ShopItem(index=1, sort_id=10, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=11, key="c_mercury", set="Planet", name="Mercury", cost=3),
    ]
    st_sh.shop_boosters = [
        ShopItem(index=1, sort_id=20, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=3),
    ]

    st_pk = base_state(ante=2, money=10, stake=8, state_name="PACK")
    st_pk.round = 4
    st_pk.pack_type = "Celestial"
    st_pk.pack_choices_left = 1
    st_pk.pack_cards = [
        {"index": 1, "sort_id": 0, "key": "c_mercury", "set": "Planet", "name": "Mercury", "can_select": True, "can_use": True},
        {"index": 2, "sort_id": 0, "key": "c_jupiter", "set": "Planet", "name": "Jupiter", "can_select": True, "can_use": True},
        {"index": 3, "sort_id": 0, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True, "can_use": True},
    ]

    # Determinism check (eval_mode=True across repeated calls on SAME ctx AND fresh ctx)
    for phase, fn, st in (
        ("BLIND_SELECT", solve_blind_select, st_bs),
        ("SHOP", solve_shop, st_sh),
        ("PACK", solve_pack, st_pk),
    ):
        emitted: List[MCTSSearchResult] = []
        ctx1 = V3SolverContext(
            model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4,
            eval_mode=True, on_root_result=lambda r, s, buf=emitted: buf.append(r),
        )
        d1 = fn(st, ctx1)
        r1 = copy.deepcopy(ctx1.last_result)
        assert r1 is not None and len(emitted) == 1
        _assert_valid_mcts_result(r1, phase)

        d2 = fn(st, ctx1)
        r2 = ctx1.last_result
        assert r2 is not None and len(emitted) == 2
        _assert_valid_mcts_result(r2, phase)

        ctx_fresh = V3SolverContext(
            model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, eval_mode=True,
        )
        d3 = fn(st, ctx_fresh)
        r3 = ctx_fresh.last_result
        assert r3 is not None

        assert d1 == d2 == d3
        assert r1.chosen_slot_idx == r2.chosen_slot_idx == r3.chosen_slot_idx
        assert np.array_equal(r1.pi_mcts, r2.pi_mcts) and np.array_equal(r1.pi_mcts, r3.pi_mcts)
        assert np.array_equal(r1.log_pi_old, r2.log_pi_old) and np.array_equal(r1.log_pi_old, r3.log_pi_old)
        assert np.array_equal(r1.q_values, r2.q_values) and np.array_equal(r1.q_values, r3.q_values)
        assert np.array_equal(r1.visits, r2.visits) and np.array_equal(r1.visits, r3.visits)
        assert r1.v_mcts == r2.v_mcts == r3.v_mcts

    # Gumbel exploration diversity check (eval_mode=False)
    for phase, fn, st in (
        ("BLIND_SELECT", solve_blind_select, st_bs),
        ("SHOP", solve_shop, st_sh),
        ("PACK", solve_pack, st_pk),
    ):
        chosen_set: Set[int] = set()
        for seed in range(16):
            ctx_e = V3SolverContext(
                model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4,
                eval_mode=False, rng=random.Random(1000 + seed),
            )
            dec = fn(st, ctx_e)
            assert ctx_e.last_result is not None
            _assert_valid_mcts_result(ctx_e.last_result, phase)
            assert dec == ctx_e.last_result.decision
            chosen_set.add(ctx_e.last_result.chosen_slot_idx)
        assert len(chosen_set) >= 2, f"Expected Gumbel diversity in {phase}, got only {chosen_set}"

    # 200-seed strong 5/5 board safety check (100% legal + visited >= 1)
    st5 = base_state(ante=5, money=30, stake=8, state_name="SHOP")
    st5.round = 13
    st5.reroll_cost = 5
    st5.joker_slots = 5
    st5.jokers = [
        make_joker("j_blueprint", index=1, sort_id=1, sell_cost=5),
        make_joker("j_brainstorm", index=2, sort_id=2, sell_cost=5),
        make_joker("j_cavendish", index=3, sort_id=3, sell_cost=5),
        make_joker("j_constellation", index=4, sort_id=4, sell_cost=4, ability={"x_mult": 3.0}),
        make_joker("j_hologram", index=5, sort_id=5, sell_cost=4, ability={"x_mult": 3.0}),
    ]
    st5.shop_jokers = [
        ShopItem(index=1, sort_id=501, key="j_joker", set="Joker", name="Joker", cost=2, rarity=1),
        ShopItem(index=2, sort_id=502, key="j_greedy_joker", set="Joker", name="Greedy Joker", cost=5, rarity=1),
    ]
    st5.shop_boosters = [
        ShopItem(index=1, sort_id=701, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3),
    ]
    shared_cc: Dict[Any, CombatStats] = {}
    mod = BootstrapValueV0()
    for seed in range(200):
        ctx5 = V3SolverContext(
            model=mod, n_sim_samples=6, booster_draws=4, reroll_draws=4,
            eval_mode=False, rng=random.Random(5000 + seed), combat_cache=shared_cc,
        )
        solve_shop(st5, ctx5)
        res5 = ctx5.last_result
        assert res5 is not None
        _assert_valid_mcts_result(res5, "SHOP")
        assert int(res5.visits[res5.chosen_slot_idx]) >= 1


def test_shop_safeguards_perkeo_deferred_tag_and_v2_duck_typing() -> None:
    """Verify action cap, debuffed cleanup, Perkeo exit, Boss reroll, c_ankh, deferred-tag pure V_cond, and V2 in_round."""
    ctx = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4, eval_mode=True)

    # Action cap: 24 for ante < 8, 34 for ante == 8
    st_cap = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    assert solve_shop(st_cap, ctx, shop_actions_taken=24).action == "next_round"
    st_cap8 = base_state(ante=8, money=20, stake=8, state_name="SHOP")
    assert solve_shop(st_cap8, ctx, shop_actions_taken=34).action == "next_round"

    # Debuffed non-eternal joker auto-sell (respecting j_chaos free_rerolls and bl_final_leaf)
    st_deb = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_deb.jokers = [make_joker("j_joker", index=1, debuff=True, eternal=False, sell_cost=2)]
    dec_deb = solve_shop(st_deb, ctx)
    assert dec_deb.action == "sell_joker" and dec_deb.index == 1

    st_ch = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_ch.free_rerolls = 1
    st_ch.jokers = [make_joker("j_chaos", index=1, debuff=True, eternal=False, sell_cost=2)]
    assert not (solve_shop(st_ch, ctx).reason == "sell debuffed j_chaos")

    st_leaf = base_state(ante=8, money=10, stake=8, state_name="SHOP")
    st_leaf.blind_on_deck = "Boss"
    st_leaf.blind_choices = {"Boss": {"state": "Select", "key": "bl_final_leaf", "name": "Verdant Leaf", "chips_needed": 100000}}
    st_leaf.jokers = [make_joker("j_joker", index=1, debuff=True, eternal=False, sell_cost=2)]
    assert not (solve_shop(st_leaf, ctx).reason == "sell debuffed j_joker")

    # Perkeo exit + c_ankh _ha_val + Boss reroll_boss + Wave 12 Bellman #4 deferred tag (tag_rare on low p_next)
    st_pk = base_state(ante=3, money=6, stake=8, state_name="SHOP")
    st_pk.jokers = [make_joker("j_perkeo", index=1, sell_cost=10)]
    st_pk.consumables = [
        ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2),
    ]
    solve_shop(st_pk, ctx)
    assert ctx.last_result is not None
    _assert_valid_mcts_result(ctx.last_result, "SHOP")

    st_ha = base_state(ante=3, money=12, stake=8, state_name="SHOP")
    st_ha.jokers = [make_joker("j_cavendish", index=1, sort_id=1, sell_cost=5), make_joker("j_joker", index=2, sort_id=2, sell_cost=2)]
    st_ha.consumables = [ConsumableCard(index=1, sort_id=30, key="c_ankh", set="Spectral", name="Ankh", cost=4, sell_cost=2, can_use=True)]
    solve_shop(st_ha, ctx)
    assert ctx.last_result is not None
    _assert_valid_mcts_result(ctx.last_result, "SHOP")

    st_boss = base_state(ante=5, money=25, stake=8, state_name="BLIND_SELECT")
    st_boss.vouchers = ["v_directors_cut"]
    st_boss.blind_on_deck = "Boss"
    st_boss.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000},
        "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500},
        "Boss": {"state": "Select", "key": "bl_plant", "name": "The Plant", "chips_needed": 22000},
    }
    st_boss.jokers = [make_joker("j_photograph", index=1), make_joker("j_hanging_chad", index=2)]
    bdec = solve_blind_select(st_boss, ctx)
    assert isinstance(bdec, BlindDecision) and ctx.last_result is not None
    _assert_valid_mcts_result(ctx.last_result, "BLIND_SELECT")
    assert any(sl.act_type == ACT_TYPE_MAP["reroll_boss"] and sl.legal for sl in ctx.last_result.slots)

    # Exact V2 _eval_deferred_tag survival-weighted calibration parity
    import balatro_ai.solver_v2.search as v2_search
    st_tag = base_state(ante=2, money=8, stake=8, state_name="BLIND_SELECT")
    st_tag.blind_on_deck = "Big"
    st_tag.jokers = [make_joker("j_joker", index=1, sell_cost=2)]
    j_tag_v3 = mcts_search._eval_deferred_tag_v3(st_tag, "tag_rare", 1, 0.05, ctx, {}, p_sk=0.50)
    j_tag_v2 = v2_search._eval_deferred_tag(st_tag, "tag_rare", 1, 0.05, ctx, {}, p_sk=0.50)
    assert abs(j_tag_v3 - j_tag_v2) < 1e-6 and 0.05 <= j_tag_v3 <= 0.50

    # Duck-typing with solver_v2.in_round & _make_v2_dagger_eval_fn
    st_hand = base_state(ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st_hand.hand = list(st_hand.full_deck[:8])
    st_hand.remaining_deck = list(st_hand.full_deck[8:])
    st_hand.jokers = [make_joker("j_luchador", index=1, sell_cost=2)]
    st_hand.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=10000, mult=4.0, boss=True, disabled=False)
    st_hand.consumables = [ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury", can_use=True)]
    _ = decide_in_round_consumable(st_hand, ctx)
    _ = choose_luchador_sell(st_hand, ctx)
    st_hand.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=10000, mult=2.0, boss=True, disabled=False)
    _ = choose_verdant_leaf_sell(st_hand, ctx)
    dag_fn = _make_v2_dagger_eval_fn(st_hand, ctx, mcts_search)
    dag_vals = dag_fn([st_hand])
    assert len(dag_vals) == 1 and math.isfinite(dag_vals[0])


def test_full_headless_game_smoke_and_grpo_log_pi_old_contract() -> None:
    """Full 1-game headless smoke tests (Bootstrap + PolicyValueNet) & exact GRPO log_pi_old contract."""
    emitted_boot: List[MCTSSearchResult] = []
    ctx_boot = V3SolverContext(
        model=BootstrapValueV0(), n_sim_samples=8, booster_draws=6, reroll_draws=6,
        eval_mode=True, on_root_result=lambda r, _s: emitted_boot.append(r),
    )
    rec_boot, _ = run_headless_game(deck="b_yellow", stake=8, seed="V3_BOOT_SMOKE", solver="v3", solver_ctx=ctx_boot)
    assert rec_boot["ante"] >= 1 and len(emitted_boot) >= 2
    assert "BLIND_SELECT" in {r.phase for r in emitted_boot}
    for r in emitted_boot:
        _assert_valid_mcts_result(r, r.phase)

    assert _V2_CKPT.exists(), f"Missing checkpoint {_V2_CKPT}"
    pv_net = BalatroPolicyValueNet.from_v2_checkpoint(_V2_CKPT, device="cpu")
    emitted_pv: List[MCTSSearchResult] = []
    ctx_pv = V3SolverContext(
        model=pv_net, n_sim_samples=8, booster_draws=6, reroll_draws=6,
        eval_mode=True, on_root_result=lambda r, _s: emitted_pv.append(r),
    )
    rec_pv, _ = run_headless_game(deck="b_yellow", stake=8, seed="V3_PVNET_SMOKE", solver="v3", solver_ctx=ctx_pv)
    assert rec_pv["ante"] >= 1 and len(emitted_pv) >= 2
    assert "BLIND_SELECT" in {r.phase for r in emitted_pv}
    for r in emitted_pv:
        _assert_valid_mcts_result(r, r.phase)

    # Exact GRPO log_pi_old contract: matches forward_policy_value masked log_softmax to atol=1e-5!
    import torch
    import torch.nn.functional as F
    from balatro_ai.solver_v2.features import encode_owned_states_batch

    st_grpo = base_state(ante=2, money=12, stake=8, state_name="SHOP")
    st_grpo.round = 4
    st_grpo.jokers = [make_joker("j_joker", index=1, sort_id=1)]
    st_grpo.shop_jokers = [ShopItem(index=1, sort_id=10, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    st_grpo.shop_boosters = [ShopItem(index=1, sort_id=20, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3)]
    ctx_g = V3SolverContext(model=pv_net, n_sim_samples=6, booster_draws=4, reroll_draws=4, eval_mode=True)
    solve_shop(st_grpo, ctx_g)
    res_g = ctx_g.last_result
    assert res_g is not None
    _assert_valid_mcts_result(res_g, "SHOP")
    legal_m = np.array([i < len(res_g.slots) and res_g.slots[i].legal for i in range(A_MAX)], dtype=bool)
    with torch.inference_mode():
        b_own = encode_owned_states_batch([st_grpo])
        out_g = pv_net.forward_policy_value(
            b_own,
            torch.from_numpy(res_g.dec_ctx).unsqueeze(0),
            torch.from_numpy(res_g.act_ints).unsqueeze(0).long(),
            torch.from_numpy(res_g.act_nums).unsqueeze(0),
        )
        pl_t = out_g["policy_logits"][0].float()
        lsm = F.log_softmax(pl_t.masked_fill(~torch.from_numpy(legal_m), -1e9), dim=-1).numpy()
    assert np.allclose(res_g.log_pi_old[legal_m], lsm[legal_m], atol=1e-5)


def test_reg1_fuse_q_and_policy_pw_over_qt_continuity_and_argmax() -> None:
    """Fix 1: comb_logits = (q_pi + pw * log_pi_old) / qt is continuous as pw->0+ and argmax(pi_mcts)==argmax(Q+pw*log_pi)."""
    from balatro_ai.solver_v3.mcts_search import _fuse_q_and_policy

    st = base_state(ante=2, money=12, stake=8, state_name="SHOP")
    st.round = 4
    st.shop_jokers = [
        ShopItem(index=1, sort_id=11, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=12, key="j_wily", set="Joker", name="Wily Joker", cost=3, rarity=1),
    ]
    slots = enumerate_macro_actions(st, phase="SHOP")
    legal_idxs = [i for i, sl in enumerate(slots) if sl.legal]
    assert len(legal_idxs) >= 3
    dec_ctx = np.zeros(DEC_CTX_DIM, dtype=np.float32)
    act_ints = np.zeros((A_MAX, ACT_INTS), dtype=np.int32)
    act_nums = np.zeros((A_MAX, ACT_NUMS), dtype=np.float32)

    q_tree = np.zeros(A_MAX, dtype=np.float32)
    q_tree[legal_idxs[0]] = 0.50
    q_tree[legal_idxs[1]] = 0.49  # -0.01 behind slot 0
    q_tree[legal_idxs[2]] = 0.45
    logits = np.full(A_MAX, -1e4, dtype=np.float32)
    for a in legal_idxs:
        logits[a] = 0.0
    logits[legal_idxs[1]] = 3.0  # strong prior on slot 1

    def _run(pw: float, qt: float) -> MCTSSearchResult:
        ctx = V3SolverContext(model=BootstrapValueV0(), pol_weight=pw, q_temp=qt, eval_mode=True)
        return _fuse_q_and_policy(
            state=st, phase="SHOP", slots=slots, q_tree=q_tree, logits=logits,
            dec_ctx=dec_ctx, act_ints=act_ints, act_nums=act_nums,
            exit_idx=legal_idxs[0], eps_exit=0.0, suppressed=set(), ctx=ctx,
        )

    r_zero = _run(0.0, 0.015)
    r_tiny = _run(1e-4, 0.015)
    # Continuity as pw -> 0+: tiny pw MUST NOT discontinuously jump to 1.0 * log_pi_old!
    assert int(np.argmax(r_zero.pi_mcts)) == legal_idxs[0]
    assert int(np.argmax(r_tiny.pi_mcts)) == legal_idxs[0]
    assert float(np.max(np.abs(r_tiny.pi_mcts - r_zero.pi_mcts))) < 0.03

    # Exact argmax & softmax parity across sweep of (pw, qt)
    for pw, qt in ((0.0, 0.015), (1e-4, 0.015), (0.005, 0.015), (0.015, 0.015), (0.02, 0.005), (0.02, 0.05)):
        res = _run(pw, qt)
        _assert_valid_mcts_result(res, "SHOP")
        scores = {a: float(res.q_values[a]) + pw * float(res.log_pi_old[a]) for a in legal_idxs}
        expected_arg = max(legal_idxs, key=lambda a: (scores[a], -a))
        assert int(np.argmax(res.pi_mcts)) == expected_arg
        comb = np.array([scores[a] / qt for a in legal_idxs], dtype=np.float64)
        comb -= np.max(comb)
        exp_pi = np.exp(comb) / np.sum(np.exp(comb))
        assert np.allclose([res.pi_mcts[a] for a in legal_idxs], exp_pi, atol=1e-5)


def test_reg2_r_plans_uses_post_action_bankrupt_at_for_credit_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 2: r_plans passes synth[rr1_plan[1][0]].bankrupt_at (-20 buy / 0 sell j_credit_card) to _rr_bellman."""
    import balatro_ai.solver_v3.mcts_search as mcts_mod
    from balatro_ai.solver_v2.search import _ShopCand
    from balatro_ai.solver_v2.transitions import apply_buy_joker, apply_sell_joker

    orig_rr_bellman = mcts_mod._rr_bellman
    recorded: List[Tuple[int, int]] = []

    def _spy_rr_bellman(synth, pidx, r_rows, scores, bankrupt_at, mono):
        recorded.append((int(bankrupt_at), int(synth[pidx[0]].bankrupt_at)))
        return orig_rr_bellman(synth, pidx, r_rows, scores, bankrupt_at, mono)

    monkeypatch.setattr(mcts_mod, "_rr_bellman", _spy_rr_bellman)

    cav_shop = ShopItem(index=1, sort_id=901, key="j_cavendish", set="Joker", name="Cavendish", cost=8, rarity=1)
    monkeypatch.setattr(
        "balatro_ai.solver_v2.search.sample_shop_refreshes",
        lambda s, n_draws=8: [(1.0, [cav_shop])],
    )

    # Case A: buy j_credit_card shifts bankrupt_at 0 -> -20
    st = base_state(ante=4, money=2, stake=8, state_name="SHOP")
    st.round = 9
    st.reroll_cost = 5
    st.bankrupt_at = 0
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    cc_item = ShopItem(index=1, sort_id=101, key="j_credit_card", set="Joker", name="Credit Card", cost=1, rarity=1)
    s_buy = apply_buy_joker(st, cc_item, None)
    assert s_buy is not None and int(s_buy.bankrupt_at) == -20
    cand_buy = _ShopCand(
        j_val=0.05, decision=ShopDecision("buy_joker", "jokers", 1, "buy j_credit_card"),
        non_persistent=True, allow_explore=True, state=s_buy,
    )

    ctx = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    mcts_mod._eval_boosters_and_reroll_v3(
        st, ctx, dev_rounds=10, j_stay=0.05, j_fight_stay=0.05, dc_sig={},
        allow_reroll=False, shelf_roots=[(cand_buy, s_buy, 0.05, 0.05, 0.9, 0.9, 1.0, True, [], False, False)],
    )
    assert recorded and all(p == e for p, e in recorded) and any(p == -20 for p, _ in recorded)

    # Case B: sell j_credit_card shifts bankrupt_at -20 -> 0
    recorded.clear()
    st_sell = copy.deepcopy(s_buy)
    st_sell.money = 12
    s_sold = apply_sell_joker(st_sell, 1)
    assert s_sold is not None and int(s_sold.bankrupt_at) == 0
    cand_sell = _ShopCand(
        j_val=0.05, decision=ShopDecision("sell_joker", "", 2, "sell j_credit_card"),
        non_persistent=False, allow_explore=True, state=s_sold,
    )
    mcts_mod._eval_boosters_and_reroll_v3(
        st_sell, ctx, dev_rounds=10, j_stay=0.05, j_fight_stay=0.05, dc_sig={},
        allow_reroll=False, shelf_roots=[(cand_sell, s_sold, 0.05, 0.05, 0.9, 0.9, 1.0, True, [], False, False)],
    )
    assert recorded and all(p == e for p, e in recorded) and any(p == 0 for p, _ in recorded)


def test_reg3_mega_pack_real_c1_blocks_pick2_generators_when_emperor_fills_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 3: Mega Pack uses pre-expansion spawn count (+2 for Emperor/HP, +1 for Fool) for real_c1."""
    import balatro_ai.solver_v3.mcts_search as mcts_mod

    orig_apply_pack_card = mcts_mod.apply_pack_card
    pick2_calls: List[Tuple[str, int, int]] = []

    def _spy_apply_pack_card(s, card, targets=None):
        pick2_calls.append((str(card.get("key") or ""), len(s.consumables), int(s.consumable_slots)))
        return orig_apply_pack_card(s, card, targets)

    monkeypatch.setattr(mcts_mod, "apply_pack_card", _spy_apply_pack_card)

    # Case A: consumable_slots=2, 0 held -> Pick-1 c_emperor spawns +2 -> real_c1=2 == slots -> Pick-2 MUST skip c_fool/c_high_priestess!
    st2 = base_state(ante=2, money=10, stake=8, state_name="TAROT_PACK")
    st2.round = 4
    st2.pack_type = "Arcana Pack"
    st2.pack_choices_left = 2
    st2.consumable_slots = 2
    st2.consumables = []
    st2.last_tarot_planet = "c_hermit"
    st2.pack_cards = [
        {"index": 1, "sort_id": 1, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "can_select": True},
        {"index": 2, "sort_id": 2, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": True},
        {"index": 3, "sort_id": 3, "key": "c_high_priestess", "set": "Tarot", "name": "The High Priestess", "can_select": True},
    ]
    ctx2 = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4, eval_mode=True)
    solve_pack(st2, ctx2)
    # Neither c_emperor->c_fool nor c_emperor->c_high_priestess may be applied as Pick-2 when slots=2 (only c_fool->c_emperor/HP if c_fool spawns +1 < 2)!
    # Verify specifically by running a 2-card pack [c_emperor, c_high_priestess] where BOTH spawn +2 -> ZERO Pick-2 apply_pack_card calls!
    pick2_calls.clear()
    st2_only = copy.deepcopy(st2)
    st2_only.pack_cards = [
        {"index": 1, "sort_id": 1, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "can_select": True},
        {"index": 2, "sort_id": 2, "key": "c_high_priestess", "set": "Tarot", "name": "The High Priestess", "can_select": True},
    ]
    solve_pack(st2_only, ctx2)
    assert len(pick2_calls) == 0, f"Expected 0 Pick-2 calls when Emperor/HP fill all 2 slots, got {pick2_calls}"

    # Case B: consumable_slots=3, 0 held -> Pick-1 c_emperor spawns +2 -> real_c1=2 < 3 -> Pick-2 c_high_priestess IS allowed!
    pick2_calls.clear()
    st3 = copy.deepcopy(st2_only)
    st3.consumable_slots = 3
    solve_pack(st3, ctx2)
    assert any(ck == "c_high_priestess" for ck, _, _ in pick2_calls)
    assert any(ck == "c_emperor" for ck, _, _ in pick2_calls)


def test_reg4_zero_purchasing_power_reroll_always_suppressed() -> None:
    """Fix 4: When j_rr_val is None ($5 cash, $5 reroll -> $0 left), reroll is ALWAYS suppressed even under strong policy/Gumbel."""
    st = base_state(ante=2, money=5, stake=8, state_name="SHOP")
    st.round = 4
    st.reroll_cost = 5
    st.free_rerolls = 0
    st.bankrupt_at = 0
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st.shop_jokers = []
    st.shop_boosters = []
    st.shop_vouchers = []

    slots = enumerate_macro_actions(st, phase="SHOP")
    rr_idx = next(sl.slot_idx for sl in slots if sl.key == "reroll" and sl.legal)
    adv_model = _ControlledPolicyModel({rr_idx: 8.0, 0: 0.0})

    # eval_mode=True with aggressive pol_weight=0.05 -> STILL must suppress reroll and exit!
    ctx_eval = V3SolverContext(model=adv_model, n_sim_samples=6, booster_draws=4, reroll_draws=4, pol_weight=0.05, eval_mode=True)
    dec_eval = solve_shop(st, ctx_eval)
    assert dec_eval.action == "next_round"
    assert ctx_eval.last_result is not None
    _assert_valid_mcts_result(ctx_eval.last_result, "SHOP")

    # eval_mode=False across 50 Gumbel seeds -> MUST NEVER spend last $5 to reroll to $0!
    for sd in range(50):
        ctx_sp = V3SolverContext(
            model=adv_model, n_sim_samples=6, booster_draws=4, reroll_draws=4,
            pol_weight=0.05, eval_mode=False, rng=random.Random(9000 + sd),
        )
        dec_sp = solve_shop(st, ctx_sp)
        assert dec_sp.action == "next_round", f"Seed {sd} illegally picked {dec_sp}"


def test_reg5a_bsym_1roll_shop_exact_v2_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calibrated BSYM (Iter0E): on 1-roll shops (len(pidx_r)==1), BSYM NEVER fires -> exact V2 EV parity."""
    import balatro_ai.solver_v2.search as v2_search
    import balatro_ai.solver_v3.mcts_search as mcts_mod

    orig_shifted = mcts_mod._rr_bellman_shifted
    shifted_calls: List[int] = []

    def _spy_shifted(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use):
        shifted_calls.append(int(k_use))
        return orig_shifted(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use)

    monkeypatch.setattr(mcts_mod, "_rr_bellman_shifted", _spy_shifted)

    pack_cards = [
        {"index": 1, "sort_id": 1, "key": "j_cavendish", "set": "Joker", "name": "Cavendish", "rarity": 1, "can_select": True},
        {"index": 2, "sort_id": 2, "key": "j_joker", "set": "Joker", "name": "Joker", "rarity": 1, "can_select": True},
    ]
    cav_shop = ShopItem(index=1, sort_id=911, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)
    monkeypatch.setattr(v2_search, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, pack_cards)])
    monkeypatch.setattr(v2_search, "sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav_shop])])

    # $12 cash, $5 reroll, Ante 3 non-emergency -> k_rolls <= 1 -> len(pidx_r) == 1!
    st = base_state(ante=3, money=12, stake=8, state_name="SHOP")
    st.round = 7
    st.reroll_cost = 5
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
    ]
    st.shop_jokers = []
    st.shop_vouchers = []
    st.shop_boosters = [
        ShopItem(index=1, sort_id=501, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]

    ctx_v3 = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    ctx_v2 = v2_search.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4)
    jf, jfi, cs = v2_search._eval_j_full_batch([st], ctx_v2, 10, shop_batch=True)
    v2_br = v2_search._eval_boosters_and_reroll(
        st, ctx_v2, 14, jf[0], jfi[0], {}, allow_reroll=True,
        p_next_stay=float(cs[0].p_next), p_boss_stay=float(cs[0].p_boss), hs_stay=float(cs[0].hands_saved),
    )
    v2_b = next(c.j_val for c in v2_br if c.decision.action == "buy_booster")
    v2_r = next(c.j_val for c in v2_br if c.decision.action == "reroll")

    b_vals, j_rr = mcts_mod._eval_boosters_and_reroll_v3(
        st, ctx_v3, 14, jf[0], jfi[0], {}, allow_reroll=True,
        p_next_stay=float(cs[0].p_next), p_boss_stay=float(cs[0].p_boss), hs_stay=float(cs[0].hands_saved),
    )
    assert shifted_calls == [], f"Expected 0 BSYM calls on 1-roll shop, got {shifted_calls}"
    assert abs(b_vals[1] - v2_b) < 1e-6
    assert j_rr is not None and abs(j_rr - v2_r) < 1e-6


def test_reg5b_bsym_multiroll_strong_lift_and_junk_redcard_a8_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calibrated BSYM (Iter0E): rich multi-roll lifts strong pack, while junk pack / j_red_card / A8 Boss stay strictly < reroll."""
    import balatro_ai.solver_v2.search as v2_search
    import balatro_ai.solver_v3.mcts_search as mcts_mod

    orig_shifted = mcts_mod._rr_bellman_shifted
    shifted_calls: List[int] = []

    def _spy_shifted(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use):
        shifted_calls.append(int(k_use))
        return orig_shifted(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use)

    monkeypatch.setattr(mcts_mod, "_rr_bellman_shifted", _spy_shifted)

    # Part A: Rich $60 multi-roll shop (len(pidx_r) >= 2), strong Buffoon pack (50% Cavendish / 50% whiff)
    strong_hit = [{"index": 1, "sort_id": 1, "key": "j_cavendish", "set": "Joker", "name": "Cavendish", "rarity": 1, "can_select": True}]
    weak_whiff = [{"index": 1, "sort_id": 2, "key": "j_8_ball", "set": "Joker", "name": "8 Ball", "rarity": 1, "can_select": True}]
    rr_hit = [ShopItem(index=1, sort_id=912, key="j_card_sharp", set="Joker", name="Card Sharp", cost=6, rarity=2)]
    rr_whiff = [ShopItem(index=1, sort_id=913, key="j_8_ball", set="Joker", name="8 Ball", cost=4, rarity=1)]
    monkeypatch.setattr(v2_search, "sample_booster_outcomes", lambda s, b, n_draws=8: [(0.5, strong_hit), (0.5, weak_whiff)])
    monkeypatch.setattr(v2_search, "sample_shop_refreshes", lambda s, n_draws=8: [(0.5, rr_hit), (0.5, rr_whiff)])

    st_rich = base_state(ante=4, money=60, stake=8, state_name="SHOP")
    st_rich.round = 10
    st_rich.reroll_cost = 5
    st_rich.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_rich.shop_jokers = []
    st_rich.shop_vouchers = []
    st_rich.shop_boosters = [
        ShopItem(index=1, sort_id=501, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]
    ctx_v3 = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    ctx_v2 = v2_search.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4)
    jf, jfi, cs = v2_search._eval_j_full_batch([st_rich], ctx_v2, 10, shop_batch=True)
    v2_br = v2_search._eval_boosters_and_reroll(
        st_rich, ctx_v2, 11, jf[0], jfi[0], {}, allow_reroll=True,
        p_next_stay=float(cs[0].p_next), p_boss_stay=float(cs[0].p_boss), hs_stay=float(cs[0].hands_saved),
    )
    v2_b = next(c.j_val for c in v2_br if c.decision.action == "buy_booster")
    b_vals, j_rr = mcts_mod._eval_boosters_and_reroll_v3(
        st_rich, ctx_v3, 11, jf[0], jfi[0], {}, allow_reroll=True,
        p_next_stay=float(cs[0].p_next), p_boss_stay=float(cs[0].p_boss), hs_stay=float(cs[0].hands_saved),
    )
    assert shifted_calls and shifted_calls[0] >= 2
    assert b_vals[1] > v2_b + 1e-4, f"Expected multi-roll lift on strong pack: V3={b_vals[1]:.5f} vs V2={v2_b:.5f}"

    # Part B: Negative-EV junk pack (v_pack_1step <= base_s) at $60 MUST stay strictly < reroll!
    worthless_cards = [
        {"index": k, "sort_id": 0, "set": "Default", "rank": "2", "rank_id": 2, "suit": "Clubs",
         "base_chips": 2, "bonus_chips": 0, "enhancement": "none", "edition": None, "seal": None, "can_select": True}
        for k in (1, 2, 3)
    ]
    cav_shop = [ShopItem(index=1, sort_id=914, key="j_cavendish", set="Joker", name="Cavendish", cost=6, rarity=1)]
    monkeypatch.setattr(v2_search, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, worthless_cards)])
    monkeypatch.setattr(v2_search, "sample_shop_refreshes", lambda s, n_draws=8: [(0.5, cav_shop), (0.5, rr_whiff)])

    st_junk = copy.deepcopy(st_rich)
    st_junk.shop_boosters = [
        ShopItem(index=1, sort_id=502, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3),
    ]
    b_junk, j_rr_junk = mcts_mod._eval_boosters_and_reroll_v3(
        st_junk, ctx_v3, 11, jf[0], jfi[0], {}, allow_reroll=True,
        p_next_stay=float(cs[0].p_next), p_boss_stay=float(cs[0].p_boss), hs_stay=float(cs[0].hands_saved),
    )
    assert j_rr_junk is not None and b_junk[1] < j_rr_junk

    # Part C: j_red_card (cost_pen collapses to 0.0!) + worthless $4 pack at $45 MUST stay strictly < reroll!
    st_rc = copy.deepcopy(st_junk)
    st_rc.money = 45
    rc = make_joker("j_red_card", index=1, sort_id=1, sell_cost=2, eternal=True)
    rc.ability = {"mult": 6, "extra": 3}
    st_rc.jokers = [rc]
    jf_rc, jfi_rc, cs_rc = v2_search._eval_j_full_batch([st_rc], ctx_v2, 10, shop_batch=True)
    b_rc, j_rr_rc = mcts_mod._eval_boosters_and_reroll_v3(
        st_rc, ctx_v3, 11, jf_rc[0], jfi_rc[0], {}, allow_reroll=True,
        p_next_stay=float(cs_rc[0].p_next), p_boss_stay=float(cs_rc[0].p_boss), hs_stay=float(cs_rc[0].hands_saved),
    )
    assert j_rr_rc is not None and b_rc[1] < j_rr_rc

    # Part D: Ante 8 Boss (dev_rounds == 0, cost_pen == 0.0!) + worthless $4 pack at $45 MUST stay strictly < reroll!
    st_a8 = base_state(ante=8, money=45, stake=8, state_name="SHOP")
    st_a8.round = 23
    st_a8.reroll_cost = 5
    st_a8.blind_on_deck = "Boss"
    st_a8.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 50000},
        "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 75000},
        "Boss": {"state": "Select", "key": "bl_final_bell", "name": "Cerulean Bell", "chips_needed": 100000},
    }
    st_a8.hands["Pair"].level = 6
    st_a8.hands["Pair"].chips = 100
    st_a8.hands["Pair"].mult = 8
    st_a8.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
        make_joker("j_sly", index=3, sort_id=3, sell_cost=2, eternal=True),
    ]
    st_a8.shop_jokers = []
    st_a8.shop_vouchers = []
    st_a8.shop_boosters = [
        ShopItem(index=1, sort_id=503, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3),
    ]
    jf_a8, jfi_a8, cs_a8 = v2_search._eval_j_full_batch([st_a8], ctx_v2, 10, shop_batch=True)
    b_a8, j_rr_a8 = mcts_mod._eval_boosters_and_reroll_v3(
        st_a8, ctx_v3, 0, jf_a8[0], jfi_a8[0], {}, allow_reroll=True,
        p_next_stay=float(cs_a8[0].p_next), p_boss_stay=float(cs_a8[0].p_boss), hs_stay=float(cs_a8[0].hands_saved),
    )
    assert j_rr_a8 is not None and b_a8[1] < j_rr_a8


def test_reg5c_bsym_boss_reroll_reserve_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calibrated BSYM (Iter0E): when stay_can_rr=True, post-booster rolls NEVER violate _boss_rr_feasible."""
    import balatro_ai.solver_v3.mcts_search as mcts_mod

    orig_shifted = mcts_mod._rr_bellman_shifted
    shifted_k_calls: List[int] = []

    def _spy_shifted(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use):
        shifted_k_calls.append(int(k_use))
        return orig_shifted(vp, avail_rr, rr_gains, cost_spend, cost_pen, k_use)

    monkeypatch.setattr(mcts_mod, "_rr_bellman_shifted", _spy_shifted)

    def _mk_dc_shop(money: int) -> GameState:
        st = base_state(ante=5, money=money, stake=8, state_name="SHOP")
        st.round = 14
        st.reroll_cost = 5
        st.free_rerolls = 0
        st.boss_rerolled = False
        st.vouchers = ["v_directors_cut"]
        st.blind_on_deck = "Boss"
        st.blind_choices = {
            "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000},
            "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500},
            "Boss": {"state": "Select", "key": "bl_wall", "name": "The Wall", "chips_needed": 44000},
        }
        st.hands["Pair"].level = 6
        st.hands["Pair"].chips = 100
        st.hands["Pair"].mult = 8
        st.jokers = [
            make_joker("j_photograph", index=1, sort_id=1, sell_cost=3, eternal=True),
            make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2, eternal=True),
            make_joker("j_sly", index=3, sort_id=3, sell_cost=2, eternal=True),
        ]
        st.shop_jokers = []
        st.shop_vouchers = []
        st.shop_boosters = [
            ShopItem(index=1, sort_id=501, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
        ]
        return st

    # At $15: after $4 booster -> $11 -> roll 1 ($6 < $10, breaks Boss reroll) -> 0 safe rolls!
    shifted_k_calls.clear()
    ctx15 = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    solve_shop(_mk_dc_shop(15), ctx15)
    assert shifted_k_calls == [], f"Expected 0 shifted rerolls at $15 with v_directors_cut, got {shifted_k_calls}"

    # At $20: multi-roll root (len(pidx_r) >= 2), after $4 booster -> $16 -> roll 1 ($11 >= $10 safe) -> roll 2 ($6 < $10 unsafe) -> k_use == 1!
    shifted_k_calls.clear()
    ctx20 = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    solve_shop(_mk_dc_shop(20), ctx20)
    assert shifted_k_calls == [1], f"Expected k_use=[1] at $20 with v_directors_cut, got {shifted_k_calls}"


def test_reg6_red_card_pack_uses_pre_skip_root_combat() -> None:
    """Fix 6: When state has j_red_card, solve_pack passes pre-skip state combat (not +3 Mult post-skip) to policy encoder."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.transitions import apply_pack_skip

    st = base_state(ante=2, money=10, stake=8, state_name="ARCANA_PACK")
    st.round = 4
    st.pack_type = "Arcana Pack"
    st.pack_choices_left = 1
    rc = make_joker("j_red_card", index=1, sort_id=1, sell_cost=2, eternal=True)
    rc.ability = {"mult": 0, "extra": 3}
    st.jokers = [rc]
    st.pack_cards = [
        {"index": 1, "sort_id": 10, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True},
    ]

    captured: List[CombatStats] = []

    class _SpyPolicyModel(_ControlledPolicyModel):
        def score_policy_and_value(self, states, dec_ctx, act_ints, act_nums, combats=None):
            if combats is not None:
                captured.extend(combats)
            return super().score_policy_and_value(states, dec_ctx, act_ints, act_nums, combats=combats)

    ctx = V3SolverContext(model=_SpyPolicyModel({}), n_sim_samples=10, booster_draws=4, reroll_draws=4, eval_mode=True)
    solve_pack(st, ctx)
    assert len(captured) == 1
    pre_c = evaluate_combat(st, n_samples=10, cache=ctx.combat_cache, need_clean=True)
    post_c = evaluate_combat(apply_pack_skip(st), n_samples=10, cache={}, need_clean=True)
    assert abs(float(captured[0].mean_next) - float(pre_c.mean_next)) < 1e-6
    assert float(post_c.mean_next) > float(pre_c.mean_next) + 1e-3


def test_bug1_inplace_ability_mutation_never_stale_dc_sig() -> None:
    """Bug #1: In-place j_red_card ability['mult'] mutation across consecutive solve_shop calls NEVER hits stale combat_cache."""
    st = base_state(ante=4, money=10, stake=8, state_name="SHOP")
    st.round = 10
    st.reroll_cost = 20
    rc = make_joker("j_red_card", index=1, sort_id=1, sell_cost=2, eternal=True)
    rc.ability = {"mult": 3, "extra": 3}
    st.jokers = [rc]
    st.shop_jokers = []
    st.shop_vouchers = []
    st.shop_boosters = []

    ctx = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=12, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    solve_shop(st, ctx, shop_actions_taken=0)
    assert ctx.last_result is not None
    q_m3 = float(ctx.last_result.q_values[0])

    # Mutate SAME JokerCard & SAME ability dict in-place (exact env.py:3060 behavior within same (ante, round) shop!)
    rc.ability["mult"] = 9
    solve_shop(st, ctx, shop_actions_taken=1)
    assert ctx.last_result is not None
    q_m9 = float(ctx.last_result.q_values[0])

    rc.ability["mult"] = 30
    solve_shop(st, ctx, shop_actions_taken=2)
    assert ctx.last_result is not None
    q_m30 = float(ctx.last_result.q_values[0])

    assert q_m9 > q_m3 + 1e-4, f"Expected stale-free increase mult 3->9, got {q_m3:.5f} -> {q_m9:.5f}"
    assert q_m30 > q_m9 + 1e-3, f"Expected stale-free increase mult 9->30, got {q_m9:.5f} -> {q_m30:.5f}"


def test_bug3_credit_card_step3_never_suppresses_higher_q_reroll(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug #3: Non-rental j_credit_card on shelf NEVER suppresses a strictly higher-Q reroll."""
    cav_shop = ShopItem(index=1, sort_id=921, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)
    monkeypatch.setattr("balatro_ai.solver_v2.search.sample_shop_refreshes", lambda s, n_draws=8: [(1.0, [cav_shop])])

    # Rich $25 shop where non-rental j_credit_card ($1) does NOT beat j_stay in Step 1 (cash already capped),
    # while reroll hits $4 j_cavendish -> j_credit_card MUST NOT get Step-3 reroll credit that suppresses reroll!
    st = base_state(ante=3, money=25, stake=8, state_name="SHOP")
    st.round = 6
    st.reroll_cost = 5
    st.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True),
        make_joker("j_sly", index=2, sort_id=2, sell_cost=2, eternal=True),
        make_joker("j_wily", index=3, sort_id=3, sell_cost=2, eternal=True),
        make_joker("j_clever", index=4, sort_id=4, sell_cost=2, eternal=True),
    ]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_credit_card", set="Joker", name="Credit Card", cost=1, rarity=1),
    ]
    st.shop_vouchers = []
    st.shop_boosters = []

    ctx = V3SolverContext(model=BootstrapValueV0(), n_sim_samples=10, booster_draws=4, reroll_draws=4, pol_weight=0.0, eval_mode=True)
    dec = solve_shop(st, ctx)
    res = ctx.last_result
    assert res is not None
    _assert_valid_mcts_result(res, "SHOP")
    by_k = {sl.key: sl.slot_idx for sl in res.slots}
    rr_idx = by_k["reroll"]
    cc_idx = by_k["buy_joker:1:j_credit_card"]
    assert float(res.q_values[rr_idx]) > float(res.q_values[cc_idx])
    assert float(res.pi_mcts[rr_idx]) > 0.0
    assert dec.action == "reroll"


def test_bug5_pack_protects_justice_observatory_and_clean_tie_break() -> None:
    """Bug #5: PACK protects v_observatory primary Planet & combat c_justice/c_chariot; _fuse_q_and_policy tie-breaks cleanly."""
    from balatro_ai.solver_v3.mcts_search import _fuse_q_and_policy

    # Part A: v_observatory + primary Pair + held c_mercury + pack with c_fool -> NEVER use/sell c_mercury!
    st_obs = base_state(ante=4, money=12, stake=8, state_name="ARCANA_PACK")
    st_obs.round = 10
    st_obs.vouchers = ["v_observatory"]
    st_obs.hands["Pair"].level = 8
    st_obs.hands["Pair"].played = 20
    st_obs.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_obs.consumable_slots = 2
    st_obs.consumables = [
        ConsumableCard(index=1, sort_id=50, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=51, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
    ]
    st_obs.pack_type = "Arcana"
    st_obs.pack_choices_left = 1
    st_obs.pack_cards = [
        {"index": 1, "sort_id": 0, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": False},
        {"index": 2, "sort_id": 0, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True},
    ]
    obs_slots = enumerate_macro_actions(st_obs, phase="PACK")
    obs_cons_idxs = [sl.slot_idx for sl in obs_slots if sl.legal and sl.act_type in (mcts_search._AT_USE_HELD_CONS, mcts_search._AT_SELL_HELD_CONS)]
    assert obs_cons_idxs, "Expected held Observatory Planet actions enumerated in PACK"
    adv_obs = _ControlledPolicyModel({i: 6.0 for i in obs_cons_idxs})
    ctx_obs = V3SolverContext(model=adv_obs, n_sim_samples=6, booster_draws=4, reroll_draws=4, pol_weight=0.02, eval_mode=True)
    dec_obs = solve_pack(st_obs, ctx_obs)
    assert ctx_obs.last_result is not None
    assert dec_obs.action not in ("use_consumable", "sell_consumable")
    for i in obs_cons_idxs:
        assert float(ctx_obs.last_result.pi_mcts[i]) == 0.0

    # Part B: Held combat c_justice & c_chariot in full tray with blocked c_emperor -> NEVER burned or sold!
    st_jc = base_state(ante=4, money=12, stake=8, state_name="ARCANA_PACK")
    st_jc.round = 10
    st_jc.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st_jc.consumable_slots = 2
    st_jc.consumables = [
        ConsumableCard(index=1, sort_id=60, key="c_justice", set="Tarot", name="Justice", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=61, key="c_chariot", set="Tarot", name="The Chariot", cost=3, sell_cost=1, can_use=True),
    ]
    st_jc.pack_type = "Arcana"
    st_jc.pack_choices_left = 1
    st_jc.pack_cards = [
        {"index": 1, "sort_id": 0, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "can_select": False},
        {"index": 2, "sort_id": 0, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True},
    ]
    jc_slots = enumerate_macro_actions(st_jc, phase="PACK")
    jc_cons_idxs = [sl.slot_idx for sl in jc_slots if sl.legal and sl.act_type in (mcts_search._AT_USE_HELD_CONS, mcts_search._AT_SELL_HELD_CONS)]
    assert jc_cons_idxs, "Expected held c_justice/c_chariot sell/use actions enumerated in PACK"
    adv_jc = _ControlledPolicyModel({i: 6.0 for i in jc_cons_idxs})
    ctx_jc = V3SolverContext(model=adv_jc, n_sim_samples=6, booster_draws=4, reroll_draws=4, pol_weight=0.02, eval_mode=True)
    dec_jc = solve_pack(st_jc, ctx_jc)
    assert ctx_jc.last_result is not None
    assert dec_jc.action not in ("use_consumable", "sell_consumable")
    for i in jc_cons_idxs:
        assert float(ctx_jc.last_result.pi_mcts[i]) == 0.0

    # Part C: Clean tie-breaking uses tie_break (q_1step, non_persistent, -a) instead of raw -a!
    st_tb = base_state(ante=2, money=12, stake=8, state_name="SHOP")
    st_tb.round = 4
    st_tb.shop_jokers = [ShopItem(index=1, sort_id=1, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    st_tb.shop_vouchers = [ShopItem(index=1, sort_id=2, key="v_blank", set="Voucher", name="Blank", cost=5)]
    tb_slots = enumerate_macro_actions(st_tb, phase="SHOP")
    legal_tb = [i for i, sl in enumerate(tb_slots) if sl.legal]
    assert len(legal_tb) >= 3
    q_tb = np.zeros(A_MAX, dtype=np.float32)
    q_tb[legal_tb[0]] = 0.20
    q_tb[legal_tb[1]] = 0.50
    q_tb[legal_tb[2]] = 0.50  # exact tie with slot legal_tb[1]!
    logits_tb = np.full(A_MAX, -1e4, dtype=np.float32)
    for a in legal_tb:
        logits_tb[a] = 0.0
    ctx_tb = V3SolverContext(model=BootstrapValueV0(), pol_weight=0.0, eval_mode=True)
    res_tb = _fuse_q_and_policy(
        state=st_tb, phase="SHOP", slots=tb_slots, q_tree=q_tb, logits=logits_tb,
        dec_ctx=np.zeros(DEC_CTX_DIM, dtype=np.float32),
        act_ints=np.zeros((A_MAX, ACT_INTS), dtype=np.int32),
        act_nums=np.zeros((A_MAX, ACT_NUMS), dtype=np.float32),
        exit_idx=legal_tb[0], eps_exit=0.0, suppressed=set(), ctx=ctx_tb,
        tie_break={legal_tb[1]: (0.30, 0, -legal_tb[1]), legal_tb[2]: (0.45, 1, -legal_tb[2])},
    )
    assert res_tb.chosen_slot_idx == legal_tb[2]


def test_bug6_suppressed_actions_have_exact_zero_pi_mcts_mass() -> None:
    """Bug #6: Suppressed actions get EXACT 0.0 pi_mcts mass while log_pi_old stays normalized over ALL legal actions."""
    st = base_state(ante=2, money=5, stake=8, state_name="SHOP")
    st.round = 4
    st.reroll_cost = 5
    st.free_rerolls = 0
    st.bankrupt_at = 0
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2, eternal=True)]
    st.shop_jokers = []
    st.shop_boosters = []
    st.shop_vouchers = []

    slots = enumerate_macro_actions(st, phase="SHOP")
    rr_idx = next(sl.slot_idx for sl in slots if sl.key == "reroll" and sl.legal)
    adv_model = _ControlledPolicyModel({rr_idx: 8.0, 0: 0.0})
    ctx = V3SolverContext(model=adv_model, n_sim_samples=6, booster_draws=4, reroll_draws=4, pol_weight=0.05, eval_mode=True)
    dec = solve_shop(st, ctx)
    res = ctx.last_result
    assert res is not None
    _assert_valid_mcts_result(res, "SHOP")
    assert dec.action == "next_round"
    # Suppressed zero-purchasing-power reroll MUST have EXACT 0.0 pi_mcts mass despite +8.0 logit!
    assert float(res.pi_mcts[rr_idx]) == 0.0
    assert abs(float(np.sum(res.pi_mcts)) - 1.0) < 1e-5
    # log_pi_old MUST STILL cover ALL legal actions (including suppressed reroll) and sum to 1.0 in exp-space!
    legal_m = np.array([i < len(res.slots) and res.slots[i].legal for i in range(A_MAX)], dtype=bool)
    assert math.isfinite(float(res.log_pi_old[rr_idx])) and float(res.log_pi_old[rr_idx]) > -1.0
    assert abs(float(np.sum(np.exp(res.log_pi_old[legal_m]))) - 1.0) < 1e-5
