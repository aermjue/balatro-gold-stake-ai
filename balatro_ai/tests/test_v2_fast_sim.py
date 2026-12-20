"""TDD tests for V2 Task 4: solver_v2.semantics and solver_v2.fast_sim."""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
from typing import Set

import numpy as np
import pytest

from balatro_ai.engine.cards import BlindInfo, GameState, HandInfo, PlayingCard
from balatro_ai.sim.catalog import JOKERS
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS: Set[str] = {
    "balatro_ai.train",
    "balatro_ai.solver.state_eval",
    "balatro_ai.solver.shop_solver",
    "balatro_ai.solver.consumable_solver",
    "balatro_ai.solver.deck_sim",
    "balatro_ai.solver.blind_solver",
    "balatro_ai.solver.archetype",
}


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


def test_semantics_zero_legacy_imports() -> None:
    """AST-verify semantics.py and fast_sim.py import zero legacy V1 macro solvers or train modules."""
    for rel in ("balatro_ai/solver_v2/semantics.py", "balatro_ai/solver_v2/fast_sim.py"):
        fpath = _REPO_ROOT / rel
        assert fpath.exists(), f"Missing module {fpath}"
        mods = _imported_modules(fpath)
        for mod in mods:
            for bad in _FORBIDDEN_IMPORTS:
                assert mod != bad and not mod.startswith(bad + "."), (
                    f"Forbidden import {mod!r} found in {rel}"
                )


def test_semantics_stake_econ_and_live_scalars() -> None:
    """Verify 20-dim semantic vectors, Stake 1-8 econ rules, and Blueprint/Brainstorm cycle safety."""
    from balatro_ai.solver_v2.semantics import (
        HAND_TO_PLANET,
        JOKER_SEM_DIM,
        JOKER_SEM_NAMES,
        PLANET_HAND_MAP,
        SUIT_TAROTS,
        effective_interest_cap,
        expected_joker_econ_per_round,
        infer_primary_hand,
        joker_live_scalars,
        joker_semantic_vec,
        net_expected_econ_per_round,
    )

    assert JOKER_SEM_DIM == 20
    assert len(JOKER_SEM_NAMES) == 20
    assert len(PLANET_HAND_MAP) == 12
    assert HAND_TO_PLANET["Flush Five"] == "c_eris"
    assert SUIT_TAROTS["c_sun"] == "Hearts"

    # All 150 catalog jokers produce valid (20,) float32 binary vectors
    assert len(JOKERS) >= 150
    for k in JOKERS:
        vec = joker_semantic_vec(k)
        assert vec.shape == (20,)
        assert vec.dtype == np.float32
        assert np.all(np.isfinite(vec))
        assert np.all((vec == 0.0) | (vec == 1.0))
    assert np.all(joker_semantic_vec("not_a_joker") == 0.0)

    # Effective interest cap across b_green, v_seed_money, v_money_tree
    st_white = base_state(deck="b_yellow", ante=2, money=25, stake=1, state_name="SHOP")
    st_red = base_state(deck="b_yellow", ante=2, money=25, stake=2, state_name="SHOP")
    assert effective_interest_cap(st_red) == 25
    st_seed = copy.copy(st_red)
    st_seed.vouchers = ["v_seed_money"]
    st_seed.money = 50
    assert effective_interest_cap(st_seed) == 50
    st_tree = copy.copy(st_red)
    st_tree.vouchers = ["v_seed_money", "v_money_tree"]
    st_tree.money = 100
    assert effective_interest_cap(st_tree) == 100
    st_green = base_state(deck="b_green", ante=2, money=50, stake=8, state_name="SHOP")
    st_green.vouchers = ["v_money_tree"]
    assert effective_interest_cap(st_green) == 0

    # Red Stake Small Blind ($0) vs White Stake Small Blind ($3)
    econ_white = net_expected_econ_per_round(st_white)
    econ_red = net_expected_econ_per_round(st_red)
    assert math.isclose(econ_white - econ_red, 3.0, abs_tol=1e-6)
    assert math.isclose(econ_red, 5.0, abs_tol=1e-6)  # $0 blind + $5 interest

    # To The Moon doubles interest tier payout up to effective cap
    st_ttm = copy.copy(st_red)
    st_ttm.jokers = [make_joker("j_to_the_moon", index=1)]
    assert math.isclose(net_expected_econ_per_round(st_ttm), 10.0, abs_tol=1e-6)

    # Rental joker subtracts $3 in net_expected_econ_per_round, NOT in expected_joker_econ_per_round
    golden_rental = make_joker("j_golden", index=1, rental=True)
    st_rent = copy.copy(st_red)
    st_rent.jokers = [golden_rental]
    assert math.isclose(expected_joker_econ_per_round(golden_rental, st_rent), 4.0, abs_tol=1e-6)
    assert math.isclose(net_expected_econ_per_round(st_rent), 5.0 + 4.0 - 3.0, abs_tol=1e-6)

    # Blueprint / Brainstorm cycle safety + live scalars
    bp = make_joker("j_blueprint", index=1)
    bs = make_joker("j_brainstorm", index=2)
    cav = make_joker("j_cavendish", index=3)
    st_cyc = copy.copy(st_red)
    st_cyc.jokers = [bp, bs, cav]
    # Brainstorm at index 2 copies slot 0 (Blueprint), Blueprint at index 0 copies slot 1 (Brainstorm) -> cycle!
    assert joker_live_scalars(bp, st_cyc, "Pair") == (0.0, 0.0, 1.0)
    assert joker_live_scalars(bs, st_cyc, "Pair") == (0.0, 0.0, 1.0)
    # Valid Blueprint -> Cavendish
    bp2 = make_joker("j_blueprint", index=1)
    st_valid = copy.copy(st_red)
    st_valid.jokers = [bp2, cav]
    c_bp, m_bp, xm_bp = joker_live_scalars(bp2, st_valid, "Pair")
    assert (c_bp, m_bp, xm_bp) == (0.0, 0.0, 3.0)

    # Dynamic joker scalars (Stencil, Swashbuckler, Supernova, Steel Joker, Drivers License, Bull, Bootstraps, etc.)
    st_dyn = copy.copy(st_red)
    st_dyn.money = 30
    st_dyn.joker_slots = 5
    st_dyn.hands["Pair"].played = 11
    st_dyn.full_deck = list(st_dyn.full_deck)
    for i in range(16):
        st_dyn.full_deck[i] = make_card(
            st_dyn.full_deck[i].rank or "2",
            st_dyn.full_deck[i].suit or "Spades",
            index=i + 1,
            enhancement="m_steel" if i < 3 else "m_bonus",
        )
    stencil = make_joker("j_stencil", index=1)
    swash = make_joker("j_swashbuckler", index=2, sell_cost=2)
    bull = make_joker("j_bull", index=3, sell_cost=3)
    drv = make_joker("j_drivers_license", index=4, sell_cost=4)
    st_dyn.jokers = [stencil, swash, bull, drv]
    assert joker_live_scalars(stencil, st_dyn, "Pair")[2] == 2.0  # 5 slots - 4 jokers + 1 stencil
    assert joker_live_scalars(swash, st_dyn, "Pair")[1] == 11.0  # sell costs 4 (stencil) + 3 + 4
    assert joker_live_scalars(bull, st_dyn, "Pair")[0] == 60.0  # 2 * $30
    assert joker_live_scalars(drv, st_dyn, "Pair")[2] == 3.0  # >=16 enhanced cards
    steel_j = make_joker("j_steel_joker", index=5)
    assert math.isclose(joker_live_scalars(steel_j, st_dyn, "Pair")[2], 1.6, abs_tol=1e-6)

    # Archetype inference
    st_chk = base_state(deck="b_checkered", ante=2, money=10, stake=3, state_name="SHOP")
    assert infer_primary_hand(st_chk)[0] == "Flush"
    st_run = base_state(deck="b_yellow", ante=3, money=10, stake=3, state_name="SHOP")
    st_run.jokers = [make_joker("j_runner", index=1, ability={"extra": {"chips": 60, "chip_mod": 15}})]
    st_run.hands["Straight"].level = 3
    assert infer_primary_hand(st_run)[0] == "Straight"


def test_fast_sim_perishable_expiry_before_boss() -> None:
    """Stake 8 Small Blind shop (blinds_to_boss=2) with Perishable Cavendish (perish_tally=1) expires before Boss."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat, remaining_horizon

    st = base_state(deck="b_yellow", ante=3, money=14, stake=8, state_name="SHOP")
    st.blind_on_deck = "Small"
    st.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 3200},
        "Big": {"state": "Upcoming", "chips_needed": 4800},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 6400},
    }
    st.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=12, visible=True)
    st.jokers = [
        make_joker("j_joker", index=1, ability={"mult": 4}),
        make_joker("j_cavendish", index=2, perishable=True, perish_tally=1),
    ]

    stats = evaluate_combat(st, n_samples=16)
    assert stats.p_next > 0.85, f"Expected Cavendish active on Small Blind (p_next={stats.p_next})"
    assert stats.p_boss < 0.35, f"Expected Perishable Cavendish expired before Boss (p_boss={stats.p_boss})"
    # Also verify remaining_horizon on Ante 8 Boss vs Small
    st_a8_small = base_state(ante=8, stake=8, state_name="SHOP")
    st_a8_small.blind_on_deck = "Small"
    st_a8_small.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 200000},
        "Big": {"state": "Upcoming", "chips_needed": 300000},
        "Boss": {"key": "bl_final_vessel", "state": "Upcoming", "chips_needed": 1200000},
    }
    assert remaining_horizon(st_a8_small) == (2, 2)
    st_a8_boss = copy.copy(st_a8_small)
    st_a8_boss.blind_on_deck = "Boss"
    st_a8_boss.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 200000},
        "Big": {"state": "Defeated", "chips_needed": 300000},
        "Boss": {"key": "bl_final_vessel", "state": "Select", "chips_needed": 1200000},
    }
    assert remaining_horizon(st_a8_boss) == (0, 0)


def test_fast_sim_boss_counters_needle_plant_luchador_bones_leaf() -> None:
    """Verify Needle, Plant, Luchador, Mr. Bones, Verdant Leaf, and held Justice mechanics."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat

    # (a) Card Sharp low p_boss vs bl_needle
    st_needle = base_state(deck="b_yellow", ante=4, money=15, stake=3, state_name="SHOP")
    st_needle.blind_on_deck = "Big"
    st_needle.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 8000},
        "Big": {"state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_needle", "state": "Upcoming", "chips_needed": 8000},
    }
    st_needle.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=14, visible=True)
    st_needle.jokers = [
        make_joker("j_supernova", index=1),
        make_joker("j_card_sharp", index=2),
    ]
    res_needle = evaluate_combat(st_needle, n_samples=16)
    assert res_needle.p_next > 0.70
    assert res_needle.p_boss < 0.25
    assert res_needle.has_boss_counter is True

    # (b) Photo + Chad low p_boss vs bl_plant, lifted by (c) j_luchador
    st_plant = base_state(deck="b_yellow", ante=4, money=15, stake=3, state_name="SHOP")
    st_plant.blind_on_deck = "Boss"
    st_plant.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 8000},
        "Big": {"state": "Defeated", "chips_needed": 12000},
        "Boss": {"key": "bl_plant", "state": "Select", "chips_needed": 16000},
    }
    st_plant.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=12, visible=True)
    # Realistic PhotoChad deck: Death/Strength shifted extra Kings/Queens into the deck
    st_plant.full_deck = [
        make_card("King" if i % 3 == 0 else ("Queen" if i % 3 == 1 else "10"), ("Spades", "Hearts", "Clubs", "Diamonds")[i % 4], index=i + 1)
        for i in range(44)
    ]
    st_plant.jokers = [
        make_joker("j_photograph", index=1),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_smiley", index=3),
    ]
    res_plant = evaluate_combat(st_plant, n_samples=16)
    assert res_plant.p_boss < 0.25
    assert res_plant.has_boss_counter is True

    st_plant_luch = copy.copy(st_plant)
    st_plant_luch.jokers = list(st_plant.jokers) + [make_joker("j_luchador", index=4, sell_cost=3)]
    res_plant_luch = evaluate_combat(st_plant_luch, n_samples=16)
    assert res_plant_luch.p_boss > 0.75

    # (c2) Luchador disables Violet Vessel (/3 target)
    st_vessel = base_state(deck="b_yellow", ante=8, money=20, stake=3, state_name="SHOP")
    st_vessel.blind_on_deck = "Boss"
    st_vessel.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "state": "Select", "chips_needed": 600000},
    }
    st_vessel.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_vessel.jokers = [
        make_joker("j_supernova", index=1),
        make_joker("j_cavendish", index=2),
        make_joker("j_duo", index=3),
        make_joker("j_card_sharp", index=4),
    ]
    res_vessel_no_luch = evaluate_combat(st_vessel, n_samples=16)
    st_vessel_luch = copy.copy(st_vessel)
    st_vessel_luch.jokers = list(st_vessel.jokers) + [make_joker("j_luchador", index=5, sell_cost=3)]
    res_vessel_luch = evaluate_combat(st_vessel_luch, n_samples=16)
    assert res_vessel_no_luch.p_boss < 0.35
    assert res_vessel_luch.p_boss > 0.75

    # (d) Mr. Bones lifts Ante 8 Boss survival at ~35-45% score
    st_bones = base_state(deck="b_yellow", ante=8, money=20, stake=3, state_name="SHOP")
    st_bones.blind_on_deck = "Boss"
    st_bones.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_hook", "state": "Select", "chips_needed": 200000},
    }
    st_bones.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
    st_bones.jokers = [
        make_joker("j_supernova", index=1),
        make_joker("j_cavendish", index=2),
        make_joker("j_duo", index=3),
    ]
    res_no_bones = evaluate_combat(st_bones, n_samples=16)
    st_with_bones = copy.copy(st_bones)
    st_with_bones.jokers = list(st_bones.jokers) + [make_joker("j_mr_bones", index=4)]
    res_with_bones = evaluate_combat(st_with_bones, n_samples=16)
    assert res_no_bones.p_boss < 0.20
    assert res_with_bones.p_boss > 0.80

    # (e) Verdant Leaf simulates selling weakest non-eternal joker
    st_leaf = base_state(deck="b_yellow", ante=8, money=20, stake=3, state_name="SHOP")
    st_leaf.blind_on_deck = "Boss"
    st_leaf.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_leaf", "state": "Select", "chips_needed": 200000},
    }
    st_leaf.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=25, visible=True)
    st_leaf.full_deck = list(st_plant.full_deck)
    st_leaf.jokers = [
        make_joker("j_photograph", index=1, eternal=True),
        make_joker("j_hanging_chad", index=2, eternal=True),
        make_joker("j_cavendish", index=3, eternal=True),
        make_joker("j_duo", index=4, eternal=True),
        make_joker("j_joker", index=5, eternal=False, sell_cost=2, ability={"mult": 4}),
    ]
    res_leaf_sellable = evaluate_combat(st_leaf, n_samples=16)
    st_leaf_all_et = copy.copy(st_leaf)
    st_leaf_all_et.jokers = [
        make_joker("j_photograph", index=1, eternal=True),
        make_joker("j_hanging_chad", index=2, eternal=True),
        make_joker("j_cavendish", index=3, eternal=True),
        make_joker("j_duo", index=4, eternal=True),
        make_joker("j_joker", index=5, eternal=True, ability={"mult": 4}),
    ]
    res_leaf_locked = evaluate_combat(st_leaf_all_et, n_samples=16)
    assert res_leaf_sellable.p_boss > 0.75
    assert res_leaf_locked.p_boss < 0.25


def test_fast_sim_review_focus_hidden_and_empty_states() -> None:
    """Review Focus #1: never raise or produce NaN/Inf on Amber Acorn, The Mark, empty blind_choices, or empty full_deck."""
    from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat

    def _assert_finite_stats(stats: CombatStats) -> None:
        for fname in (
            "p_next", "q25_next", "mean_next", "hands_saved",
            "p_boss", "q25_boss", "mean_boss",
            "ante8_2x_ratio", "ante8_6x_ratio",
            "next_target", "boss_target",
        ):
            val = float(getattr(stats, fname))
            assert math.isfinite(val), f"Non-finite {fname}={val}"
        assert 0.0 <= stats.p_next <= 1.0
        assert 0.0 <= stats.p_boss <= 1.0
        assert isinstance(stats.has_boss_counter, bool)

    # (1) Amber Acorn: all j.hidden = True
    st_acorn = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_acorn.blind_on_deck = "Boss"
    st_acorn.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=400000, mult=2.0, boss=True)
    st_acorn.blind_choices = {"Boss": {"key": "bl_final_acorn", "state": "Select", "chips_needed": 400000}}
    j_hid = [make_joker("j_joker", index=1), make_joker("j_cavendish", index=2), make_joker("j_luchador", index=3)]
    for j in j_hid:
        j.hidden = True
    st_acorn.jokers = j_hid
    _assert_finite_stats(evaluate_combat(st_acorn, n_samples=8))

    # (2) The Mark: hidden hand cards
    st_mark = base_state(deck="b_yellow", ante=4, money=12, stake=8, state_name="SELECTING_HAND")
    st_mark.blind_on_deck = "Boss"
    st_mark.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=18000, mult=2.0, boss=True)
    st_mark.blind_choices = {"Boss": {"key": "bl_mark", "state": "Select", "chips_needed": 18000}}
    st_mark.hand = [
        make_card("King", "Spades", index=1, hidden=True),
        make_card("Queen", "Hearts", index=2, hidden=True),
        make_card("7", "Clubs", index=3),
    ]
    st_mark.full_deck = [make_card("King", "Spades", index=i + 1, hidden=(i % 3 == 0)) for i in range(20)]
    _assert_finite_stats(evaluate_combat(st_mark, n_samples=8))

    # (3) Empty blind_choices={} and empty full_deck=[]
    st_empty = base_state(deck="b_plasma", ante=2, money=10, stake=8, state_name="SHOP")
    st_empty.blind_choices = {}
    st_empty.full_deck = []
    st_empty.remaining_deck = []
    stats_empty = evaluate_combat(st_empty, n_samples=8)
    _assert_finite_stats(stats_empty)
    assert stats_empty.next_target >= 100.0
    assert stats_empty.boss_target >= 300.0


def test_fast_sim_cache_hits_on_non_cash_scaler_money_change() -> None:
    """Shared cache hits when money changes without Bull/Bootstraps, and misses when Bull is owned."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat

    cache: dict = {}
    st1 = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="SHOP")
    st1.jokers = [make_joker("j_jolly", index=1), make_joker("j_duo", index=2)]
    s1 = evaluate_combat(st1, n_samples=8, cache=cache)
    assert len(cache) == 1

    st2 = copy.copy(st1)
    st2.money = 20
    s2 = evaluate_combat(st2, n_samples=8, cache=cache)
    assert len(cache) == 1, "Pure cash change without cash-scaler jokers must hit cache!"
    assert s2 == s1

    # With j_bull owned, cash change MUST miss cache and alter score
    st_bull_25 = copy.copy(st1)
    st_bull_25.money = 25
    st_bull_25.jokers = [make_joker("j_bull", index=1)]
    sb1 = evaluate_combat(st_bull_25, n_samples=8, cache=cache)
    n_after_b1 = len(cache)
    assert n_after_b1 == 2

    st_bull_20 = copy.copy(st_bull_25)
    st_bull_20.money = 20
    sb2 = evaluate_combat(st_bull_20, n_samples=8, cache=cache)
    assert len(cache) == 3, "Cash change WITH j_bull must miss cache!"
    assert sb2.mean_next < sb1.mean_next


def test_fast_sim_pure_python_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pure-Python fallback works cleanly with zero NaN/Inf when _fast_core is disabled."""
    import balatro_ai.solver_v2.fast_sim as fast_sim_mod

    monkeypatch.setattr(fast_sim_mod, "_fast_simulate_blind_trajectories", None)
    st = base_state(deck="b_yellow", ante=2, money=15, stake=3, state_name="SHOP")
    st.jokers = [make_joker("j_jolly", index=1), make_joker("j_cavendish", index=2)]
    stats = fast_sim_mod.evaluate_combat(st, n_samples=4)
    assert 0.0 <= stats.p_next <= 1.0 and math.isfinite(stats.mean_next)
    assert 0.0 <= stats.p_boss <= 1.0 and math.isfinite(stats.mean_boss)
    assert stats.p_next > 0.50


def test_fast_sim_consumables_madness_and_plasma_ratios() -> None:
    """Verify held Justice/Chariot lift survival, Madness scales/destroys on Small/Big, and Plasma Ante 8 ratios."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver_v2.fast_sim import evaluate_combat

    # Held c_justice / c_chariot lifts Boss survival
    st_base = base_state(deck="b_yellow", ante=5, money=15, stake=3, state_name="SHOP")
    st_base.blind_on_deck = "Boss"
    st_base.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Defeated", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "state": "Select", "chips_needed": 40000},
    }
    st_base.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=18, visible=True)
    st_base.jokers = [
        make_joker("j_duo", index=1),
        make_joker("j_cavendish", index=2),
    ]
    res_no_cons = evaluate_combat(st_base, n_samples=16)

    st_just = copy.copy(st_base)
    st_just.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice")]
    res_just = evaluate_combat(st_just, n_samples=16)
    assert res_just.mean_boss > res_no_cons.mean_boss * 1.15
    assert res_just.p_boss >= res_no_cons.p_boss

    st_char = copy.copy(st_base)
    st_char.consumables = [ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot")]
    res_char = evaluate_combat(st_char, n_samples=16)
    assert res_char.mean_boss > res_no_cons.mean_boss * 1.05

    # Madness gains +0.5x on Small/Big and destroys non-eternal joker (or keeps eternal)
    st_mad = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SHOP")
    st_mad.blind_on_deck = "Small"
    st_mad.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 3200},
        "Big": {"state": "Upcoming", "chips_needed": 4800},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 6400},
    }
    st_mad.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, visible=True)
    st_mad.jokers = [
        make_joker("j_madness", index=1, eternal=True, ability={"x_mult": 2.0}),
        make_joker("j_cavendish", index=2, perishable=True, perish_tally=1),
        make_joker("j_supernova", index=3, eternal=False),
    ]
    snap_j = copy.deepcopy(st_mad.jokers)
    snap_h = copy.deepcopy(st_mad.hands)
    snap_d = copy.deepcopy(st_mad.full_deck)
    res_mad = evaluate_combat(st_mad, n_samples=8)
    assert res_mad.mean_next > 0.0 and math.isfinite(res_mad.p_boss)
    assert st_mad.jokers == snap_j
    assert st_mad.hands == snap_h
    assert st_mad.full_deck == snap_d

    # Plasma Ante 8 2x and 6x ratios (4x and 12x base_blind_amount(8, stake))
    st_pl = base_state(deck="b_plasma", ante=8, money=15, stake=8, state_name="SHOP")
    res_pl = evaluate_combat(st_pl, n_samples=4)
    assert math.isclose(res_pl.ante8_2x_ratio / max(1e-12, res_pl.ante8_6x_ratio), 3.0, rel_tol=1e-6)


def test_fast_sim_auto_joker_order_debuffed_luchador_and_cache_discriminators() -> None:
    """Verify _fast_core auto-orders jokers, debuffed/expired Luchador cannot disable Boss, and full cache discriminators."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver_v2.fast_sim import evaluate_combat

    # 1. Unordered [cavendish, jolly] and [supernova, blueprint] evaluate identically to optimal order
    st_ord = base_state(deck="b_yellow", ante=4, money=15, stake=3, state_name="SHOP")
    st_ord.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=14, visible=True)

    st_unord_xm = copy.copy(st_ord)
    st_unord_xm.jokers = [make_joker("j_cavendish", index=1), make_joker("j_jolly", index=2)]
    st_opt_xm = copy.copy(st_ord)
    st_opt_xm.jokers = [make_joker("j_jolly", index=1), make_joker("j_cavendish", index=2)]
    assert evaluate_combat(st_unord_xm, n_samples=8) == evaluate_combat(st_opt_xm, n_samples=8)

    st_unord_bp = copy.copy(st_ord)
    st_unord_bp.jokers = [make_joker("j_supernova", index=1), make_joker("j_blueprint", index=2)]
    st_opt_bp = copy.copy(st_ord)
    st_opt_bp.jokers = [make_joker("j_blueprint", index=1), make_joker("j_supernova", index=2)]
    assert evaluate_combat(st_unord_bp, n_samples=8) == evaluate_combat(st_opt_bp, n_samples=8)

    # 2. Perishable Luchador (perish_tally=1 in Small shop) or debuff=True Luchador does NOT disable Boss
    st_pl_perish = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SHOP")
    st_pl_perish.blind_on_deck = "Small"
    st_pl_perish.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 9000},
        "Big": {"state": "Upcoming", "chips_needed": 13500},
        "Boss": {"key": "bl_plant", "state": "Upcoming", "chips_needed": 18000},
    }
    st_pl_perish.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=12, visible=True)
    st_pl_perish.full_deck = [
        make_card("King" if i % 3 == 0 else ("Queen" if i % 3 == 1 else "10"), ("Spades", "Hearts", "Clubs", "Diamonds")[i % 4], index=i + 1)
        for i in range(44)
    ]
    st_pl_perish.jokers = [
        make_joker("j_photograph", index=1),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_smiley", index=3),
        make_joker("j_luchador", index=4, perishable=True, perish_tally=1, sell_cost=3),
    ]
    res_perish_luch = evaluate_combat(st_pl_perish, n_samples=16)
    assert res_perish_luch.p_boss < 0.25, f"Expired Perishable Luchador must NOT disable Boss (p_boss={res_perish_luch.p_boss})"

    st_pl_deb = copy.copy(st_pl_perish)
    st_pl_deb.blind_on_deck = "Boss"
    st_pl_deb.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 9000},
        "Big": {"state": "Defeated", "chips_needed": 13500},
        "Boss": {"key": "bl_plant", "state": "Select", "chips_needed": 18000},
    }
    st_pl_deb.jokers = [
        make_joker("j_photograph", index=1),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_smiley", index=3),
        make_joker("j_luchador", index=4, debuff=True, sell_cost=3),
    ]
    res_deb_luch = evaluate_combat(st_pl_deb, n_samples=16)
    assert res_deb_luch.p_boss < 0.25, f"Debuffed Luchador must NOT disable Boss (p_boss={res_deb_luch.p_boss})"

    # 3. Cache misses on total_hands_played, mid-round hands_played, boss_blind.debuff, and __probe__ consumable name
    cache: dict = {}
    st_c = base_state(deck="b_yellow", ante=4, money=15, stake=3, state_name="SELECTING_HAND")
    st_c.blind_on_deck = "Boss"
    st_c.blind = BlindInfo(key="bl_psychic", name="The Psychic", chips_needed=16000, mult=2.0, boss=True, debuff={"h_size_ge": 5})
    st_c.blind_choices = {"Boss": {"key": "bl_psychic", "state": "Select", "chips_needed": 16000}}
    st_c.hands_left = 3
    st_c.hands_played = 0
    st_c.total_hands_played = 5
    st_c.jokers = [make_joker("j_loyalty_card", index=1), make_joker("j_dna", index=2)]
    st_c.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice")]

    evaluate_combat(st_c, n_samples=8, cache=cache)
    assert len(cache) == 1

    st_c2 = copy.copy(st_c)
    st_c2.total_hands_played = 6
    evaluate_combat(st_c2, n_samples=8, cache=cache)
    assert len(cache) == 2, "total_hands_played change must miss cache"

    st_c3 = copy.copy(st_c)
    st_c3.hands_played = 1
    evaluate_combat(st_c3, n_samples=8, cache=cache)
    assert len(cache) == 3, "mid-round hands_played change must miss cache"

    st_c4 = copy.copy(st_c)
    st_c4.blind = BlindInfo(key="bl_psychic", name="The Psychic", chips_needed=16000, mult=2.0, boss=True, debuff={"h_size_ge": 4})
    evaluate_combat(st_c4, n_samples=8, cache=cache)
    assert len(cache) == 4, "boss_blind.debuff change must miss cache"

    st_c5 = copy.copy(st_c)
    st_c5.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="__probe__")]
    evaluate_combat(st_c5, n_samples=8, cache=cache)
    assert len(cache) == 5, "__probe__ consumable name change must miss cache"


def test_ante1_zero_joker_big_and_boss_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 0-Joker Ante 1 Big/Boss physics calibration and build-specific guards under Cython and Python."""
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.solver_v2.fast_sim import evaluate_combat

    st_hook = base_state(deck="b_yellow", ante=1, money=14, stake=3, state_name="SHOP")
    st_hook.base_discards = 3
    st_hook.blind_on_deck = "Big"
    st_hook.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 600},
    }

    for fc_flag in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_flag)
        n_hook = 16 if fc_flag == "1" else 48
        res_hook = evaluate_combat(st_hook, n_samples=n_hook)
        assert res_hook.p_next >= 0.85, f"FC={fc_flag} A1 Big p_next={res_hook.p_next:.4f} < 0.85"
        assert 0.65 <= res_hook.p_boss <= 0.96, f"FC={fc_flag} A1 Hook Boss p_boss={res_hook.p_boss:.4f}"

        big_ps, boss_ps = [], []
        n_seed = 16 if fc_flag == "1" else 48
        for idx in range(10):
            seed = f"C100_{idx:04d}"
            client = HeadlessBalatroClient(seed=seed)
            client.start_run(deck="b_yellow", stake=3, seed=seed)
            client.skip_blind()
            big_ps.append(evaluate_combat(client.get_state(), n_samples=n_seed).p_next)
            client.skip_blind()
            boss_ps.append(evaluate_combat(client.get_state(), n_samples=n_seed).p_next)

        mean_big = sum(big_ps) / len(big_ps)
        mean_boss = sum(boss_ps) / len(boss_ps)
        assert mean_big >= 0.85, f"FC={fc_flag} 10-seed A1 Big mean={mean_big:.4f} < 0.85"
        assert 0.65 <= mean_boss <= 0.96, f"FC={fc_flag} 10-seed A1 Boss mean={mean_boss:.4f} out of [0.65, 0.96]"

    # Build/joker/boss guards must not be degraded by want_big
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    st_a2 = base_state(deck="b_yellow", ante=2, money=14, stake=3, state_name="SHOP")
    st_a2.base_discards = 3
    st_a2.blind_on_deck = "Big"
    st_a2.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 800},
        "Big": {"state": "Select", "chips_needed": 1200},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 1600},
    }

    st_green = copy.copy(st_a2)
    st_green.jokers = [make_joker("j_green_joker", index=1, ability={"mult": 12})]
    assert evaluate_combat(st_green, n_samples=16).p_next > 0.95

    st_half = copy.copy(st_a2)
    st_half.jokers = [make_joker("j_half", index=1)]
    assert evaluate_combat(st_half, n_samples=16).p_next > 0.95

    st_hc = copy.copy(st_a2)
    st_hc.hands = {k: copy.copy(v) for k, v in st_a2.hands.items()}
    st_hc.hands["High Card"].level = 5
    st_hc.hands["High Card"].chips = 45
    st_hc.hands["High Card"].mult = 5
    st_hc.jokers = [make_joker("j_stuntman", index=1)]
    assert evaluate_combat(st_hc, n_samples=16).p_next > 0.99

    for jk, ab in (("j_ramen", {"x_mult": 2.0, "extra": 0.01}), ("j_burnt", None), ("j_square", {"extra": {"chips": 40, "chip_mod": 4}}), ("j_blackboard", None)):
        st_j = copy.copy(st_a2)
        st_j.jokers = [make_joker(jk, index=1, ability=ab)]
        r_j = evaluate_combat(st_j, n_samples=16)
        assert 0.0 <= r_j.p_next <= 1.0 and math.isfinite(r_j.mean_next)

    st_house = copy.copy(st_a2)
    st_house.blind_on_deck = "Boss"
    st_house.blind_choices = {"Boss": {"key": "bl_house", "state": "Select", "chips_needed": 600}}
    r_house = evaluate_combat(st_house, n_samples=16)
    assert 0.0 <= r_house.p_boss <= 1.0 and math.isfinite(r_house.mean_boss)

    # j_shortcut gapped straight parity between Cython and Python fallback + bl_serpent safety
    st_sc = base_state(deck="b_yellow", ante=1, money=14, stake=3, state_name="SHOP")
    st_sc.base_discards = 3
    st_sc.jokers = [make_joker("j_shortcut", index=1)]
    st_sc.full_deck = [
        make_card(rk, st_s, index=i + 1)
        for i, (rk, st_s) in enumerate((
            ("Ace", "Spades"), ("Queen", "Hearts"), ("10", "Clubs"), ("8", "Diamonds"),
            ("6", "Spades"), ("2", "Hearts"), ("2", "Clubs"), ("3", "Diamonds"),
        ))
    ]
    st_sc.blind_on_deck = "Boss"
    st_sc.blind_choices = {"Boss": {"key": "bl_needle", "state": "Select", "chips_needed": 250}}
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_sc_cy = evaluate_combat(st_sc, n_samples=4)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_sc_py = evaluate_combat(st_sc, n_samples=4)
    assert r_sc_cy.mean_boss == 300.0 and r_sc_py.mean_boss == 300.0
    assert r_sc_cy.p_boss > 0.80 and r_sc_py.p_boss > 0.80

    # Also verify _find_straight gapped straight detection (has_sc=True vs False)
    from balatro_ai.solver_v2.fast_sim import _find_straight

    assert len(_find_straight({14: 1, 12: 1, 10: 1, 8: 1, 6: 1}, 5, 2)) == 5
    assert _find_straight({14: 1, 12: 1, 10: 1, 8: 1, 6: 1}, 5, 1) == []
    assert len(_find_straight({14: 1, 7: 1, 5: 1, 4: 1, 2: 1}, 5, 2)) == 5

    st_serp = copy.copy(st_a2)
    st_serp.blind_on_deck = "Boss"
    st_serp.blind_choices = {"Boss": {"key": "bl_serpent", "state": "Select", "chips_needed": 800}}
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_serp_cy = evaluate_combat(st_serp, n_samples=16)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_serp_py = evaluate_combat(st_serp, n_samples=16)
    assert 0.0 <= r_serp_cy.p_boss <= 1.0 and 0.0 <= r_serp_py.p_boss <= 1.0


def test_crimson_heart_mr_bones_debuff_risk() -> None:
    """Task 9 regression: Crimson Heart discounts Mr. Bones by 1/N debuff risk; c_justice boost cap stays <= 2.4x."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver_v2.fast_sim import _consumable_boost_factors, evaluate_combat

    # (a) A8 Crimson Heart with 5 jokers incl. j_mr_bones at ~0.5x target -> p_next <= 0.85 (NOT 1.00!)
    st_ch = base_state(deck="b_yellow", ante=8, money=30, stake=3, state_name="SHOP")
    st_ch.blind_on_deck = "Boss"
    st_ch.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000},
    }
    st_ch.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_ch.jokers = [
        make_joker("j_supernova", index=1),
        make_joker("j_cavendish", index=2),
        make_joker("j_duo", index=3),
        make_joker("j_jolly", index=4),
        make_joker("j_mr_bones", index=5),
    ]
    r_ch = evaluate_combat(st_ch, n_samples=16)
    assert 0.25 * r_ch.next_target < r_ch.mean_next < 0.85 * r_ch.next_target, f"Unexpected ratio {r_ch.mean_next / r_ch.next_target:.2f}"
    assert r_ch.p_next <= 0.85, f"Crimson Heart must discount Mr. Bones by 1/5 debuff risk, got p_next={r_ch.p_next}"

    # Mirror: Violet Vessel at same ~0.5x score/target ratio still gets full Mr. Bones save (>= 0.95)
    st_vv = copy.deepcopy(st_ch)
    st_vv.blind_choices["Boss"] = {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": int(r_ch.mean_next * 2.0)}
    r_vv = evaluate_combat(st_vv, n_samples=16)
    assert r_vv.p_next >= 0.95, f"Violet Vessel at 0.5x target with Mr. Bones must save (>= 0.95), got {r_vv.p_next}"

    # Stake 8 expired-Perishable + live Mr. Bones: denominator uses LIVE jokers only (2 live -> 0.50 save, NOT 4/5=0.80)
    st_exp = copy.deepcopy(st_ch)
    st_exp.stake = 8
    st_exp.hands["Pair"] = HandInfo(name="Pair", level=15, chips=220, mult=16, l_chips=15, l_mult=1, played=45, visible=True)
    st_exp.jokers = [
        make_joker("j_cavendish", index=1),
        make_joker("j_mr_bones", index=2),
        make_joker("j_jolly", index=3, perishable=True, perish_tally=0, debuff=True),
        make_joker("j_abstract", index=4, perishable=True, perish_tally=0, debuff=True),
        make_joker("j_duo", index=5, perishable=True, perish_tally=0, debuff=True),
    ]
    st_exp.blind_choices["Boss"]["chips_needed"] = 120000
    r_exp = evaluate_combat(st_exp, n_samples=16)
    assert 0.25 * r_exp.next_target < r_exp.mean_next < 0.85 * r_exp.next_target
    assert r_exp.p_next <= 0.60, f"Only 2 live jokers incl. Mr. Bones on Crimson Heart must give <= 0.60, got {r_exp.p_next}"

    # Duplicate live Mr. Bones (2x) on Crimson Heart: at least one always stays live -> save >= 0.95
    st_dup = copy.deepcopy(st_ch)
    st_dup.jokers = [
        make_joker("j_supernova", index=1),
        make_joker("j_cavendish", index=2),
        make_joker("j_duo", index=3),
        make_joker("j_mr_bones", index=4),
        make_joker("j_mr_bones", index=5),
    ]
    st_dup.blind_choices["Boss"]["chips_needed"] = int(r_ch.mean_next * 2.0)
    r_dup = evaluate_combat(st_dup, n_samples=16)
    assert r_dup.p_next >= 0.95, f"2x live Mr. Bones on Crimson Heart must save (>= 0.95), got {r_dup.p_next}"

    # (b) Uncapped retriggered c_justice boost (> 2.4x, capped <= 6.0x) with Hanging Chad + Sock and Buskin retriggers
    st_j = base_state(deck="b_yellow", ante=4, money=15, stake=3, state_name="SHOP")
    st_j.jokers = [make_joker("j_hanging_chad", index=1), make_joker("j_sock_and_buskin", index=2), make_joker("j_duo", index=3)]
    st_j.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice")]
    n_j, just_f, _, _ = _consumable_boost_factors(st_j, st_j.jokers, "Pair")
    assert n_j == 1 and 2.4 < just_f <= 6.0, f"Expected unclamped retriggered c_justice factor in (2.4, 6.0], got {just_f}"


def test_burglar_copier_pre_blind_reorder_hands_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 2: Burglar + copiers pre-blind reorder, >10-hand Acrobat trigger, Needle, and debuffed/hidden gates (FC=1 & FC=0)."""
    from balatro_ai.solver_v2.fast_sim import _run_sim

    st = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SHOP")
    st.base_hands = 4
    st.tarots_used = 25
    st.jokers = [
        make_joker("j_fortune_teller", index=1, sort_id=1),
        make_joker("j_brainstorm", index=2, sort_id=2),
        make_joker("j_burglar", index=3, sort_id=3),
    ]
    boss_heart = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=200000, mult=2.0, boss=True)
    boss_needle = BlindInfo(key="bl_needle", name="The Needle", chips_needed=10000, mult=1.0, boss=True)

    # 13-hand Burglar + Blueprint + Brainstorm + Acrobat board (Pair L6 ensures steady Pair plays so hand 13 Acrobat 3x clearly fires)
    st_13 = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SHOP")
    st_13.base_hands = 4
    st_13.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=10, visible=True)
    st_13.full_deck = [make_card("King", ("Spades", "Hearts", "Clubs", "Diamonds")[i % 4], index=i + 1) for i in range(52)]
    st_13.jokers = [
        make_joker("j_burglar", index=1, sort_id=1),
        make_joker("j_blueprint", index=2, sort_id=2),
        make_joker("j_brainstorm", index=3, sort_id=3),
        make_joker("j_acrobat", index=4, sort_id=4),
    ]

    j_needle = [make_joker("j_burglar", index=1, sort_id=1), make_joker("j_blueprint", index=2, sort_id=2)]
    j_deb_burg = [
        make_joker("j_burglar", index=1, sort_id=1, perishable=True, perish_tally=0, debuff=True),
        make_joker("j_blueprint", index=2, sort_id=2),
    ]
    j_deb_bs = [
        make_joker("j_burglar", index=1, sort_id=1),
        make_joker("j_brainstorm", index=2, sort_id=2, debuff=True),
    ]
    bs_hid = make_joker("j_brainstorm", index=2, sort_id=2)
    bs_hid.hidden = True
    j_hid_bs = [make_joker("j_burglar", index=1, sort_id=1), bs_hid]

    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        trajs, ha = _run_sim(st, st.jokers, "Pair", 200000.0, 4, boss_blind=boss_heart)
        assert ha == 10, f"Expected 10 hands (4 base + 6 Burglar+Brainstorm) under FC={fc}, got {ha}"
        assert len(trajs) == 4 and all(len(t) == 10 for t in trajs)

        _, ha_ovr = _run_sim(st, st.jokers, "Pair", 200000.0, 2, boss_blind=boss_heart, hands_override=5)
        assert ha_ovr == 5, f"Expected hands_override=5 under FC={fc}, got {ha_ovr}"

        # 13 hands: [j_burglar, j_blueprint, j_brainstorm, j_acrobat] must NOT truncate at 10 and must trigger Acrobat 3x on hand 13
        tr13, ha13 = _run_sim(st_13, st_13.jokers, "Pair", 100000.0, 4)
        assert ha13 == 13, f"Expected 13 hands under FC={fc}, got {ha13}"
        assert len(tr13) == 4 and all(len(t) == 13 for t in tr13), f"Expected 13-hand trajectories under FC={fc}, got {[len(t) for t in tr13]}"
        assert all(t[-1] > t[-2] * 2.0 for t in tr13), f"Expected Acrobat 3x on hand 13 under FC={fc}, got {[(t[-2], t[-1]) for t in tr13]}"

        # bl_needle + [j_burglar, j_blueprint] -> 1 + 6 = 7; hands_override=3 -> 3
        tr_nd, ha_nd = _run_sim(st, j_needle, "Pair", 10000.0, 2, boss_blind=boss_needle)
        assert ha_nd == 7 and all(len(t) == 7 for t in tr_nd), f"Expected 7 hands on Needle+Burglar+Blueprint under FC={fc}, got {ha_nd}"
        _, ha_nd_ovr = _run_sim(st, j_needle, "Pair", 10000.0, 2, boss_blind=boss_needle, hands_override=3)
        assert ha_nd_ovr == 3, f"Expected hands_override=3 on Needle under FC={fc}, got {ha_nd_ovr}"

        # Debuffed/perished j_burglar + live j_blueprint -> 4; live j_burglar + debuffed/hidden j_brainstorm -> 7
        _, ha_db = _run_sim(st, j_deb_burg, "Pair", 10000.0, 2)
        assert ha_db == 4, f"Debuffed j_burglar must give 4 hands under FC={fc}, got {ha_db}"
        _, ha_dbs = _run_sim(st, j_deb_bs, "Pair", 10000.0, 2)
        assert ha_dbs == 7, f"Live j_burglar + debuffed j_brainstorm must give 7 hands under FC={fc}, got {ha_dbs}"
        _, ha_hbs = _run_sim(st, j_hid_bs, "Pair", 10000.0, 2)
        assert ha_hbs == 7, f"Live j_burglar + hidden j_brainstorm must give 7 hands under FC={fc}, got {ha_hbs}"


def test_fast_sim_ten_joker_monotonicity_and_half_photo_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 3: adding any of the 10 previously non-monotonic jokers on A1 bl_club or j_half on hs=10 Photo+Flush never craters p_next (FC=1 & FC=0)."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.semantics import infer_primary_hand

    ten_jokers = (
        "j_baron", "j_square", "j_runner", "j_order",
        "j_dna", "j_mime", "j_sixth_sense",
        "j_card_sharp", "j_obelisk", "j_onyx_agate",
    )

    # Also verify debuffed-suit Flush alignment in semantics.py
    st_active_club = base_state(deck="b_yellow", ante=1, money=10, stake=8, state_name="SELECTING_HAND")
    st_active_club.blind = BlindInfo(key="bl_club", name="The Club", chips_needed=600, mult=2.0, boss=True)
    st_active_club.jokers = [make_joker("j_onyx_agate", index=1)]
    assert infer_primary_hand(st_active_club)[0] != "Flush"

    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        st_club = base_state(deck="b_yellow", ante=1, money=10, stake=3, state_name="SHOP")
        st_club.base_discards = 3
        st_club.targets = {"ancient_suit": "__ROTATING__"}
        st_club.blind_on_deck = "Boss"
        st_club.blind_choices = {
            "Small": {"state": "Defeated", "chips_needed": 300},
            "Big": {"state": "Defeated", "chips_needed": 450},
            "Boss": {"key": "bl_club", "name": "The Club", "state": "Select", "chips_needed": 600},
        }
        r_empty = evaluate_combat(st_club, n_samples=24)
        for jk in ten_jokers:
            sj = copy.copy(st_club)
            sj.jokers = [make_joker(jk, index=1)]
            rj = evaluate_combat(sj, n_samples=24)
            assert rj.p_next >= r_empty.p_next - 0.02, (
                f"FC={fc} bl_club non-monotonicity for {jk}: {rj.p_next:.4f} < empty {r_empty.p_next:.4f}"
            )

        # j_half on hs=10 leveled Flush + Photo board must NOT crater p_boss
        st_hf = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SHOP")
        st_hf.hand_size = 10
        st_hf.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=8, visible=True)
        st_hf.blind_on_deck = "Boss"
        st_hf.blind_choices = {
            "Small": {"state": "Defeated", "chips_needed": 6000},
            "Big": {"state": "Defeated", "chips_needed": 9000},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 8000},
        }
        st_hf.jokers = [make_joker("j_photograph", index=1), make_joker("j_hanging_chad", index=2)]
        rh0 = evaluate_combat(st_hf, n_samples=24)
        st_hf2 = copy.copy(st_hf)
        st_hf2.jokers = list(st_hf.jokers) + [make_joker("j_half", index=3)]
        rh1 = evaluate_combat(st_hf2, n_samples=24)
        assert rh1.p_boss >= rh0.p_boss - 0.02, (
            f"FC={fc} j_half on hs=10 Photo+Flush dropped p_boss: {rh1.p_boss:.4f} < {rh0.p_boss:.4f}"
        )


def test_fast_sim_gold_stake_combat_parity_four_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Blackboard red-dump, Raised Fist low-dump, smart non-want_big discards, and all-build cycle-padding (FC=1 & FC=0)."""
    from balatro_ai.solver_v2.fast_sim import _run_sim, evaluate_combat

    st_base = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SHOP")
    st_base.base_discards = 2
    st_base.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, visible=True)

    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)

        # (1) Blackboard red-dump triggers 3x substantially above empty board on Pair L4
        c_empty = evaluate_combat(st_base, n_samples=16)
        st_bb = copy.copy(st_base)
        st_bb.jokers = [make_joker("j_blackboard", index=1)]
        c_bb = evaluate_combat(st_bb, n_samples=16)
        assert c_bb.mean_next > c_empty.mean_next * 2.0, f"FC={fc} Blackboard red-dump too weak: {c_bb.mean_next} vs {c_empty.mean_next}"

        # (2) Raised Fist low-dump & low-card discard lifts Pair L4 strongly
        st_rf = copy.copy(st_base)
        st_rf.jokers = [make_joker("j_raised_fist", index=1)]
        c_rf = evaluate_combat(st_rf, n_samples=16)
        assert c_rf.mean_next > c_empty.mean_next * 3.0, f"FC={fc} Raised Fist dump too weak: {c_rf.mean_next} vs {c_empty.mean_next}"

        # (3) Smart non-want_big discards: Burnt upgrades Pair/HC, Banner preserves chips, HTR scales on Jacks
        st_bn = copy.copy(st_base)
        st_bn.jokers = [make_joker("j_banner", index=1)]
        c_bn = evaluate_combat(st_bn, n_samples=16)
        assert c_bn.mean_next > c_empty.mean_next * 1.4, f"FC={fc} Banner lost chips: {c_bn.mean_next} vs {c_empty.mean_next}"

        st_br = copy.copy(st_base)
        st_br.jokers = [make_joker("j_burnt", index=1)]
        c_br = evaluate_combat(st_br, n_samples=16)
        assert c_br.mean_next > c_empty.mean_next * 1.15, f"FC={fc} Burnt failed to upgrade: {c_br.mean_next} vs {c_empty.mean_next}"

        if fc == "1":
            st_htr = copy.copy(st_base)
            st_htr.jokers = [make_joker("j_hit_the_road", index=1)]
            c_htr = evaluate_combat(st_htr, n_samples=16)
            assert c_htr.mean_next > c_empty.mean_next * 1.25, f"FC=1 HTR failed to discard Jacks: {c_htr.mean_next} vs {c_empty.mean_next}"

        # (4) Half Joker & DNA guards on cycle-padding: Half keeps +20 mult; DNA+Hologram still scales on hand 1
        st_half = copy.copy(st_base)
        st_half.jokers = [make_joker("j_half", index=1)]
        c_half = evaluate_combat(st_half, n_samples=16)
        assert c_half.mean_next > c_empty.mean_next * 3.0, f"FC={fc} Half Joker broken by cycle-padding: {c_half.mean_next}"

        if fc == "1":
            st_dna = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SHOP")
            st_dna.hands["High Card"] = HandInfo(name="High Card", level=5, chips=45, mult=5, l_chips=10, l_mult=1, played=20, visible=True)
            st_dna.jokers = [make_joker("j_dna", index=1), make_joker("j_hologram", index=2, ability={"x_mult": 1.0, "extra": 0.25})]
            tr_dna, _ = _run_sim(st_dna, st_dna.jokers, "High Card", 100000.0, 8)
            st_nodna = copy.copy(st_dna)
            st_nodna.jokers = [make_joker("j_hologram", index=2, ability={"x_mult": 1.0, "extra": 0.25})]
            tr_nodna, _ = _run_sim(st_nodna, st_nodna.jokers, "High Card", 100000.0, 8)
            assert sum(t[-1] for t in tr_dna) > sum(t[-1] for t in tr_nodna) * 1.15, "DNA hand-1 1-card play must not be padded!"

        # (5) Major #1 regression: mid-round j_burnt with discards_used=1 must NOT double-fire under FC=1 or FC=0
        st_mr = copy.deepcopy(st_base)
        st_mr.state_name = "SELECTING_HAND"
        st_mr.hands_left = 3
        st_mr.discards_left = 2
        st_mr.discards_used = 1
        st_mr.jokers = [make_joker("j_burnt", index=1)]
        tr_b_used1, _ = _run_sim(st_mr, st_mr.jokers, "Pair", 10000.0, 12, hands_override=3, discards_override=2)
        tr_empty_u1, _ = _run_sim(st_mr, [], "Pair", 10000.0, 12, hands_override=3, discards_override=2)
        st_mr0 = copy.copy(st_mr)
        st_mr0.discards_used = 0
        tr_b_used0, _ = _run_sim(st_mr0, st_mr.jokers, "Pair", 10000.0, 12, hands_override=3, discards_override=2)
        assert sum(sum(t) for t in tr_b_used1) == sum(sum(t) for t in tr_empty_u1), f"FC={fc} mid-round Burnt double-fired when discards_used=1!"
        assert sum(sum(t) for t in tr_b_used0) > sum(sum(t) for t in tr_b_used1), f"FC={fc} Burnt discards_used=0 should beat discards_used=1!"

        # (6) Major #2 regression: bl_plant + Photo+Chad protects live number pair over debuffed face pair (FC=1 & FC=0)
        st_pl = copy.deepcopy(st_base)
        st_pl.blind_on_deck = "Boss"
        st_pl.blind_choices = {"Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 5000}}
        st_pl.full_deck = (
            [make_card("King", ("Spades", "Hearts", "Clubs", "Diamonds")[i % 4], index=i + 1) for i in range(4)]
            + [make_card("10", ("Spades", "Hearts", "Clubs", "Diamonds")[i % 4], index=i + 5) for i in range(4)]
            + [make_card(str(2 + (i % 5)), ("Spades", "Hearts", "Clubs", "Diamonds")[i % 4], index=i + 9) for i in range(8)]
        )
        st_pl.jokers = [make_joker("j_photograph", index=1), make_joker("j_hanging_chad", index=2), make_joker("j_even_steven", index=3)]
        c_pl = evaluate_combat(st_pl, n_samples=16)
        assert c_pl.mean_boss > 3000.0, f"FC={fc} bl_plant Photo+Chad threw away live 10s for debuffed Kings: {c_pl.mean_boss}"

        # (7) Minor #3 regression: bl_needle + j_green_joker + Gold Seal deck must NOT burn Mult when already holding a Pair
        st_ng = copy.deepcopy(st_base)
        st_ng.blind_on_deck = "Boss"
        st_ng.blind_choices = {"Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 5000}}
        st_ng.full_deck = [
            make_card("10" if i % 2 == 0 else "9", ("Spades", "Hearts", "Clubs", "Diamonds")[i % 4], index=i + 1, seal="Gold" if i < 4 else None)
            for i in range(16)
        ]
        st_ng.jokers = [make_joker("j_green_joker", index=1, ability={"mult": 20})]
        boss_needle = BlindInfo(key="bl_needle", name="The Needle", chips_needed=5000, mult=1.0, boss=True)
        tr_ng_d2, _ = _run_sim(st_ng, st_ng.jokers, "Pair", 5000.0, 12, boss_blind=boss_needle, discards_override=2)
        tr_ng_d0, _ = _run_sim(st_ng, st_ng.jokers, "Pair", 5000.0, 12, boss_blind=boss_needle, discards_override=0)
        assert tr_ng_d2 == tr_ng_d0, f"FC={fc} bl_needle Green Joker burned Mult with Gold Seal card!"


def test_track2_want_big_lv1_pair_ramen_and_dynamic_copier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track 2: Lv1-2 Pair want_big fix (Burnt/Banner), Ramen Flush discard relaxation, and dynamic BP/BS reorder (FC=1 & FC=0)."""
    from balatro_ai.solver_v2.fast_sim import _run_sim, evaluate_combat

    # 1. Pair Lv2 + Flush Lv1: want_big must NOT hijack Burnt or Banner discards
    st_p2 = base_state(deck="b_yellow", ante=2, money=12, stake=8, state_name="SHOP")
    st_p2.base_discards = 2
    st_p2.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=8, visible=True)
    st_p2.hands["Flush"] = HandInfo(name="Flush", level=1, chips=35, mult=4, l_chips=15, l_mult=2, played=0, visible=True)

    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        c_emp = evaluate_combat(st_p2, n_samples=16)

        st_bu = copy.copy(st_p2)
        st_bu.jokers = [make_joker("j_burnt", index=1)]
        c_bu = evaluate_combat(st_bu, n_samples=16)
        assert c_bu.mean_next > c_emp.mean_next * 1.25, f"FC={fc} Lv2 Pair Burnt skipped upgrade: {c_bu.mean_next} vs {c_emp.mean_next}"

        st_bn = copy.copy(st_p2)
        st_bn.jokers = [make_joker("j_banner", index=1)]
        c_bn = evaluate_combat(st_bn, n_samples=16)
        assert c_bn.mean_next > c_emp.mean_next * 1.45, f"FC={fc} Lv2 Pair Banner burned discards: {c_bn.mean_next} vs {c_emp.mean_next}"

        # 2. Ramen relaxation on Flush build: discarding to complete Flush beats 0-discard Flush
        st_rm = copy.deepcopy(st_p2)
        st_rm.hands["Flush"] = HandInfo(name="Flush", level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=12, visible=True)
        st_rm.jokers = [make_joker("j_ramen", index=1, ability={"Xmult": 2.0, "extra": 0.01})]
        tr_rm_d2, _ = _run_sim(st_rm, st_rm.jokers, "Flush", 5000.0, 16, discards_override=2)
        tr_rm_d0, _ = _run_sim(st_rm, st_rm.jokers, "Flush", 5000.0, 16, discards_override=0)
        assert sum(sum(t) for t in tr_rm_d2) > sum(sum(t) for t in tr_rm_d0) * 1.20, f"FC={fc} Ramen refused to discard for Flush!"

        # 3. Dynamic Blueprint reorder: copies Card Sharp once Hand 2+ activates (beats non-copier static score on Hand 2+)
        st_cs = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SHOP")
        st_cs.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
        st_cs.jokers = [
            make_joker("j_blueprint", index=1),
            make_joker("j_jolly", index=2, ability={"t_mult": 8, "type": "Pair"}),
            make_joker("j_card_sharp", index=3, ability={"extra": {"Xmult": 3}}),
        ]
        tr_cs, _ = _run_sim(st_cs, st_cs.jokers, "Pair", 50000.0, 8)
        # Hand 2+ gets Card Sharp x Blueprint = 9x vs Hand 1's 1x!
        assert sum(t[1] for t in tr_cs) > sum(t[0] for t in tr_cs) * 4.0, f"FC={fc} Blueprint failed to jump to Card Sharp on Hand 2+: {tr_cs[:2]}"


def test_track2_unified_eff_xm_copier_ordering_and_splitting() -> None:
    """Track 2: Unified tier 5.0 eff_xm ranking, BP+BS splitting (Photo+Chad & Baron+Mime), and utility_joker_order affine sort."""
    from balatro_ai.solver.joker_order import fast_scoring_joker_order, utility_joker_order

    # 1. Blueprint MUST copy 5x Hologram over 2x plain Photograph (no Chad/Sock) and over 1.5x 1-King Baron
    st1 = base_state(deck="b_yellow", ante=6, money=20, stake=8, state_name="SELECTING_HAND")
    st1.hand = [
        make_card("King", "Spades", index=1),
        make_card("10", "Hearts", index=2),
        make_card("10", "Clubs", index=3),
        make_card("7", "Diamonds", index=4),
    ]
    bp = make_joker("j_blueprint", index=1)
    holo5 = make_joker("j_hologram", index=2, ability={"x_mult": 5.0, "extra": 0.25})
    photo = make_joker("j_photograph", index=3, ability={"extra": 2})
    baron = make_joker("j_baron", index=4, ability={"extra": 1.5})
    st1.jokers = [bp, baron, photo, holo5]
    ord1 = fast_scoring_joker_order(st1)
    bp_pos1 = ord1.index(bp)
    assert ord1[bp_pos1 + 1] is holo5, f"Blueprint must copy 5x Hologram over 2x Photo / 1.5x Baron, got {[j.key for j in ord1]}"

    # 2. Blueprint + Brainstorm MUST split across Photograph + Hanging Chad (2*5=10 > 3*3=9)
    st2 = copy.deepcopy(st1)
    bp2 = make_joker("j_blueprint", index=1)
    bs2 = make_joker("j_brainstorm", index=2)
    ph2 = make_joker("j_photograph", index=3, ability={"extra": 2})
    ch2 = make_joker("j_hanging_chad", index=4, ability={"extra": 2})
    jol2 = make_joker("j_jolly", index=5, ability={"t_mult": 8, "type": "Pair"})
    st2.jokers = [bp2, bs2, jol2, ph2, ch2]
    ord2 = fast_scoring_joker_order(st2)
    assert ord2[0] is ph2, f"Brainstorm must copy Photograph (slot 0), got {[j.key for j in ord2]}"
    assert ord2[ord2.index(bp2) + 1] is ch2, f"Blueprint must split onto Hanging Chad, got {[j.key for j in ord2]}"

    # 3. Blueprint + Brainstorm splits across Baron + Mime when holding Kings + Steel
    st3 = copy.deepcopy(st1)
    st3.hand = [
        make_card("King", "Spades", index=1, enhancement="m_steel"),
        make_card("King", "Hearts", index=2, enhancement="m_steel"),
        make_card("King", "Clubs", index=3),
        make_card("5", "Diamonds", index=4),
    ]
    bp3 = make_joker("j_blueprint", index=1)
    bs3 = make_joker("j_brainstorm", index=2)
    br3 = make_joker("j_baron", index=3, ability={"extra": 1.5})
    mm3 = make_joker("j_mime", index=4)
    st3.jokers = [bp3, bs3, br3, mm3]
    ord3 = fast_scoring_joker_order(st3)
    bp_tgt3 = ord3[ord3.index(bp3) + 1]
    assert {ord3[0].key, bp_tgt3.key} == {"j_baron", "j_mime"}, f"BP+BS must split across Baron & Mime, got {[j.key for j in ord3]}"

    # 4. utility_joker_order(st, "j_mime") sorts rest by _affine_tier (+Mult LEFT of xMult)
    st4 = copy.deepcopy(st1)
    bp4 = make_joker("j_blueprint", index=1)
    cav4 = make_joker("j_cavendish", index=2, ability={"extra": {"Xmult": 3}})
    jok4 = make_joker("j_joker", index=3, ability={"mult": 4})
    mm4 = make_joker("j_mime", index=4)
    st4.jokers = [cav4, bp4, mm4, jok4]
    uord4 = utility_joker_order(st4, "j_mime")
    assert uord4 is not None
    keys4 = [st4.jokers[i - 1].key for i in uord4]
    assert keys4.index("j_joker") < keys4.index("j_cavendish"), f"utility_joker_order scrambled +Mult vs xMult: {keys4}"
    assert keys4[keys4.index("j_blueprint") + 1] == "j_mime"


def test_track2_steel_preservation_hook_bb_and_phase1_fixes() -> None:
    """Track 2: G8BLD_0012 Steel preservation, G8BLD_0014 Hook+Blackboard dump, Phase 1a Burnt HL=1, Phase 1c Perishable/Pillar, The Arm, Sixth Sense & DNA."""
    from balatro_ai.solver.hand_candidates import _fast_best_play_on_sim_hand
    from balatro_ai.solver.hand_solver import _is_guarded_sub10_high_card, solve_hand

    # 1. G8BLD_0012: Non-lethal hand MUST preserve Steel King instead of consuming it in a non-lethal Full House
    st_st = base_state(deck="b_yellow", ante=5, money=15, stake=8, state_name="SELECTING_HAND")
    st_st.hands_left = 4
    st_st.discards_left = 0
    st_st.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=30000, mult=1.5, boss=False)
    st_st.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_st.hands["Full House"] = HandInfo(name="Full House", level=1, chips=40, mult=4, l_chips=25, l_mult=2, played=0, visible=True)
    st_st.jokers = [
        make_joker("j_baron", index=1, ability={"extra": 1.5}),
        make_joker("j_mime", index=2),
        make_joker("j_cavendish", index=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_st.hand = [
        make_card("King", "Spades", index=1, enhancement="m_steel"),
        make_card("King", "Hearts", index=2, enhancement="m_steel"),
        make_card("King", "Clubs", index=3),
        make_card("10", "Spades", index=4),
        make_card("10", "Hearts", index=5),
        make_card("7", "Clubs", index=6),
    ]
    dec_st = solve_hand(st_st)
    assert dec_st.action == "play"
    assert 1 not in dec_st.card_indices and 2 not in dec_st.card_indices, (
        f"Must hold Steel Kings (idx 1,2) in non-lethal Baron+Mime hand, got {dec_st}"
    )

    # 2. G8BLD_0014: Blackboard + The Hook generates 4-card dump leaving <=2 held cards
    st_hk = base_state(deck="b_yellow", ante=4, money=12, stake=8, state_name="SELECTING_HAND")
    st_hk.hands_left = 3
    st_hk.discards_left = 0
    st_hk.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=8000, mult=2.0, boss=True)
    st_hk.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=15, visible=True)
    st_hk.jokers = [make_joker("j_blackboard", index=1, ability={"extra": 3}), make_joker("j_jolly", index=2, ability={"t_mult": 8, "type": "Pair"})]
    st_hk.hand = [
        make_card("Ace", "Hearts", index=1),
        make_card("Ace", "Diamonds", index=2),
        make_card("9", "Hearts", index=3),
        make_card("7", "Diamonds", index=4),
        make_card("5", "Hearts", index=5),
        make_card("3", "Diamonds", index=6),
    ]
    p_hk, h_hk, res_hk = _fast_best_play_on_sim_hand(st_hk, list(st_hk.hand), list(st_hk.jokers), 8000.0, "Pair")
    assert len(p_hk) >= 4, f"Hook+Blackboard with 6 all-red cards should dump >=4 cards to leave <=2 held, got {len(p_hk)} cards"

    # 3. Phase 1a Burnt Joker: fires pre-lethal Burnt discard even when hands_left == 1!
    st_b1 = base_state(deck="b_yellow", ante=3, money=12, stake=8, state_name="SELECTING_HAND")
    st_b1.hands_left = 1
    st_b1.discards_left = 1
    st_b1.discards_used = 0
    st_b1.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=400, mult=1.0, boss=False)
    st_b1.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
    st_b1.jokers = [make_joker("j_burnt", index=1), make_joker("j_cavendish", index=2, ability={"extra": {"Xmult": 3}})]
    st_b1.hand = [
        make_card("Ace", "Spades", index=1),
        make_card("Ace", "Hearts", index=2),
        make_card("5", "Clubs", index=3),
        make_card("5", "Diamonds", index=4),
        make_card("3", "Spades", index=5),
    ]
    dec_b1 = solve_hand(st_b1)
    assert dec_b1.action == "discard" and set(dec_b1.card_indices) == {3, 4}, (
        f"Phase 1a Burnt must still upgrade Pair on hands_left==1 while keeping lethal Ace pair, got {dec_b1}"
    )

    # 4. Phase 1c: must NOT stall to farm Perishable joker with perish_tally <= 2, nor on Small Blind before The Pillar
    st_p1c = base_state(deck="b_yellow", ante=3, money=12, stake=8, state_name="SELECTING_HAND")
    st_p1c.hands_left = 4
    st_p1c.discards_left = 0
    st_p1c.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, mult=1.0, boss=False)
    st_p1c.blind_choices = {"Boss": {"key": "bl_pillar", "name": "The Pillar", "state": "Upcoming", "chips_needed": 1600}}
    st_p1c.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=12, visible=True)
    st_p1c.jokers = [
        make_joker("j_green_joker", index=1, perishable=True, perish_tally=2, ability={"mult": 12, "extra": {"hand_add": 1, "discard_sub": 1}}),
    ]
    st_p1c.hand = [
        make_card("Ace", "Spades", index=1),
        make_card("Ace", "Hearts", index=2),
        make_card("4", "Clubs", index=3),
        make_card("2", "Diamonds", index=4),
    ]
    dec_p1c = solve_hand(st_p1c)
    assert dec_p1c.action == "play" and set(dec_p1c.card_indices) == {1, 2}, (
        f"Must take lethal Ace pair instead of stalling on Perishable(tally=2) / upcoming Pillar, got {dec_p1c}"
    )

    # 5. The Arm: prefer lethal Two Pair (Lv1) over lethal Pair (Lv10) so Pair isn't deleveled
    st_arm = base_state(deck="b_yellow", ante=5, money=15, stake=8, state_name="SELECTING_HAND")
    st_arm.hands_left = 4
    st_arm.discards_left = 0
    st_arm.blind = BlindInfo(key="bl_arm", name="The Arm", chips_needed=2500, mult=2.0, boss=True)
    st_arm.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=30, visible=True)
    st_arm.hands["Two Pair"] = HandInfo(name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=0, visible=True)
    st_arm.jokers = [
        make_joker("j_joker", index=1, ability={"mult": 40}),
        make_joker("j_cavendish", index=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_arm.hand = [
        make_card("Ace", "Spades", index=1),
        make_card("Ace", "Hearts", index=2),
        make_card("King", "Clubs", index=3),
        make_card("King", "Diamonds", index=4),
    ]
    dec_arm = solve_hand(st_arm)
    assert dec_arm.action == "play" and dec_arm.hand_name == "Two Pair", (
        f"The Arm must pick lethal Lv1 Two Pair to avoid deleveling Lv10 Pair, got {dec_arm}"
    )

    # 6. Sixth Sense 1-card 6 stays guarded on Boss Blind while discards_left > 0
    st_ss = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st_ss.hands_left = 4
    st_ss.discards_left = 2
    st_ss.hands_played = 0
    st_ss.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=10000, mult=2.0, boss=True)
    st_ss.jokers = [make_joker("j_sixth_sense", index=1)]
    c6 = make_card("6", "Spades", index=1)
    from balatro_ai.engine.scorer import score_hand
    r6 = score_hand(st_ss, [c6], [], st_ss.jokers)
    assert _is_guarded_sub10_high_card(st_ss, [c6], r6, 0.5, 10000.0, "Pair", 2000.0, has_draw_pool=True) is True

    # 7. DNA Hand-1 1-card play wires Blueprint to copy DNA
    st_dna_h = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SELECTING_HAND")
    st_dna_h.hands_left = 4
    st_dna_h.hands_played = 0
    st_dna_h.discards_left = 0
    st_dna_h.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, mult=1.0, boss=False)
    st_dna_h.hands["High Card"] = HandInfo(name="High Card", level=8, chips=75, mult=8, l_chips=10, l_mult=1, played=20, visible=True)
    st_dna_h.jokers = [
        make_joker("j_blueprint", index=1),
        make_joker("j_cavendish", index=2, ability={"extra": {"Xmult": 3}}),
        make_joker("j_dna", index=3),
    ]
    st_dna_h.hand = [
        make_card("Ace", "Spades", index=1, enhancement="m_steel"),
        make_card("4", "Clubs", index=2),
        make_card("2", "Diamonds", index=3),
    ]
    dec_dna = solve_hand(st_dna_h)
    assert dec_dna.action == "play" and len(dec_dna.card_indices) == 1
    assert dec_dna.joker_order is not None
    bp_pos_d = dec_dna.joker_order.index(1)
    assert dec_dna.joker_order[bp_pos_d + 1] == 3, f"Blueprint must copy DNA on lethal Hand-1 1-card play, got {dec_dna.joker_order}"


def test_track2_review_m1_m2_and_m1_minor_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M1 (Ante 8 Violet Vessel DNA + Cavendish guard), M2 (6-Spade lethal Polychrome Blue-Seal Ace in rollout), and m1 (Chad + Mark + Glass without Photo)."""
    from balatro_ai.solver.hand_candidates import _fast_best_play_on_sim_hand
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.joker_order import fast_scoring_joker_order
    from balatro_ai.solver_v2.fast_sim import _order_play_cards, best_hand_imm_score

    # M1: Ante 8 Violet Vessel with Blueprint + Cavendish + DNA on Hand 1 (1-card High Card, non-lethal Hand 1):
    # MUST NOT swap Blueprint off Cavendish onto DNA!
    st_m1 = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_m1.hands_left = 2
    st_m1.hands_played = 0
    st_m1.discards_left = 0
    st_m1.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=12000, mult=6.0, boss=True)
    st_m1.hands["High Card"] = HandInfo(name="High Card", level=10, chips=95, mult=10, l_chips=10, l_mult=1, played=30, visible=True)
    st_m1.jokers = [
        make_joker("j_blueprint", index=1),
        make_joker("j_cavendish", index=2, ability={"extra": {"Xmult": 3}}),
        make_joker("j_dna", index=3),
    ]
    # Hand with 1 Steel Ace (worthy DNA target) and 3 low junk cards, no pairs/flush/straight
    st_m1.hand = [
        make_card("Ace", "Spades", index=1, enhancement="m_steel"),
        make_card("9", "Hearts", index=2),
        make_card("6", "Clubs", index=3),
        make_card("3", "Diamonds", index=4),
    ]
    st_m1.remaining_deck = [
        make_card("King", "Hearts", index=5),
        make_card("7", "Diamonds", index=6),
        make_card("4", "Clubs", index=7),
        make_card("2", "Spades", index=8),
    ]
    dec_m1 = solve_hand(st_m1)
    assert dec_m1.action == "play" and dec_m1.joker_order is not None
    bp_m1 = dec_m1.joker_order.index(1)
    assert bp_m1 + 1 < len(dec_m1.joker_order) and dec_m1.joker_order[bp_m1 + 1] == 2, (
        f"M1: Ante 8 Violet Vessel must keep Blueprint on Cavendish (2), NOT DNA (3), got {dec_m1}"
    )

    # M2: 6-Spade hand containing 5 plain low Spades + 1 Polychrome Blue-Seal Ace of Spades.
    # Lethal target (900) is ONLY cleared by playing the Polychrome Blue-Seal Ace inside the 5-Spade Flush!
    st_m2 = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SELECTING_HAND")
    st_m2.hands_left = 2
    st_m2.discards_left = 0
    st_m2.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=900, mult=1.5, boss=False)
    st_m2.hands["Flush"] = HandInfo(name="Flush", level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=10, visible=True)
    st_m2.jokers = []
    poly_blue_ace = make_card("Ace", "Spades", index=1, edition="polychrome", seal="Blue")
    sp5_low = [
        make_card("2", "Spades", index=2),
        make_card("3", "Spades", index=3),
        make_card("5", "Spades", index=4),
        make_card("7", "Spades", index=5),
        make_card("9", "Spades", index=6),
    ]
    st_m2.hand = [poly_blue_ace] + sp5_low
    # Plain 5-Spade flush = (65+2+3+5+7+9)*8 = 91*8 = 728 < 900; with Polychrome Blue-Seal Ace = (65+11+3+5+7+9)*12 = 100*12 = 1200 >= 900!
    p_m2, _, res_m2 = _fast_best_play_on_sim_hand(st_m2, list(st_m2.hand), [], 900.0, "Flush")
    assert res_m2.expected_score >= 900.0 and any(c is poly_blue_ace for c in p_m2), (
        f"M2 Python: held-value sort pruned lethal Polychrome Blue-Seal Ace Flush! got exp={res_m2.expected_score}"
    )
    # Also verify Cython FastRolloutCtx follow-up finds the exact same lethal 100% clear!
    st_m2_f = copy.deepcopy(st_m2)
    st_m2_f.hands_left = 2
    st_m2_f.discards_left = 0
    st_m2_f.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=1000, mult=1.5, boss=False)
    st_m2_f.hand = [make_card("2", "Hearts", index=7)] + [copy.copy(c) for c in st_m2.hand]
    st_m2_f.remaining_deck = [make_card("3", "Diamonds", index=8), make_card("4", "Clubs", index=9)]
    shuf_m2 = _build_crn_shuffles(st_m2_f, 4, allow_fast_cap=False)
    from balatro_ai.engine.scorer import score_hand
    p0_res = score_hand(st_m2_f, [st_m2_f.hand[0]], st_m2_f.hand[1:], [])
    p0_tup = ((0,), [st_m2_f.hand[0]], None, p0_res)
    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        _, cl_m2, _, _, _ = _rollout_remaining_blind(
            st_m2_f, "play", p0_tup, None, shuf_m2, "Flush", [],
            packed_shuffles=_pack_crn_shuffles(shuf_m2) if fc == "1" else None,
        )
        assert cl_m2 == 1.0, f"M2 FC={fc}: follow-up rollout missed lethal Polychrome Blue-Seal Ace Flush (clear_p={cl_m2})"

    # m1: Hanging Chad + The Mark + visible Glass card WITHOUT Photo/Trib -> Glass MUST be placed in slot 0!
    st_mk_g = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SELECTING_HAND")
    st_mk_g.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=5000, mult=2.0, boss=True)
    st_mk_g.jokers = [make_joker("j_hanging_chad", index=1, ability={"extra": 2})]
    hid_k = make_card("King", "Spades", index=1)
    hid_k.hidden = True
    glass_10 = make_card("10", "Hearts", index=2, enhancement="m_glass")
    plain_10 = make_card("10", "Clubs", index=3)
    st_mk_g.hand = [hid_k, glass_10, plain_10]
    ord_no_photo = _order_play_cards([hid_k, glass_10], has_photo=False, has_chad=True, has_trib=False, pareid=False, is_mark=True)
    assert ord_no_photo[0] is glass_10, "m1: Chad + Mark without Photo/Trib must put Glass in slot 0 ahead of hidden Mark card"
    ord_with_photo = _order_play_cards([hid_k, glass_10], has_photo=True, has_chad=True, has_trib=False, pareid=False, is_mark=True)
    assert ord_with_photo[0] is hid_k, "m1: Chad + Mark WITH Photo must keep hidden Mark face in slot 0"
    _, imm_p_mk, _ = best_hand_imm_score(st_mk_g)
    assert imm_p_mk[0] == 1, f"m1: best_hand_imm_score must put Glass 10 (idx 1) in slot 0, got {imm_p_mk}"


def test_wave2c_mr_bones_verdant_leaf_glass_boost_and_face_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 2C: Mr. Bones per-branch Verdant Leaf save, unclamped Glass/Steel boost, and additive face-retrigger _keep_value."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.hand_candidates import _keep_value
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver_v2.fast_sim import _consumable_boost_factors, evaluate_combat

    # 1. G8DIAG2_0027 regression: Ante 8 Verdant Leaf + Mr. Bones with debuffed q25 >= 25% of 400k (100k)
    #    MUST score >= 0.99 (NOT be overwritten by selling j_mr_bones to disable Verdant Leaf!)
    st_vl = base_state(deck="b_yellow", ante=8, money=7, stake=8, state_name="SHOP")
    st_vl.blind_on_deck = "Boss"
    st_vl.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 200000},
        "Big": {"state": "Defeated", "chips_needed": 300000},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Select", "chips_needed": 400000},
    }
    st_vl.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=30, visible=True)
    # All non-Mr.-Bones jokers Eternal so the ONLY sellable joker is j_mr_bones!
    # Debuffed 4-hand Pair score ~230k (< 400k, >> 100k Mr. Bones threshold); selling Mr. Bones lifts score to ~280k (still < 400k!).
    st_vl.jokers = [
        make_joker("j_supernova", index=1, eternal=True),
        make_joker("j_red_card", index=2, eternal=True, ability={"mult": 40}),
        make_joker("j_cavendish", index=3, eternal=True, ability={"extra": {"Xmult": 3}}),
        make_joker("j_duo", index=4, eternal=True, ability={"Xmult": 2, "type": "Pair"}),
        make_joker("j_mr_bones", index=5, eternal=False, sell_cost=2),
    ]
    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        r_vl = evaluate_combat(st_vl, n_samples=16)
        assert 100000.0 < r_vl.q25_boss < 380000.0, f"FC={fc} expected q25 in (100k, 380k), got {r_vl.q25_boss}"
        assert r_vl.p_boss >= 0.99, f"FC={fc} Verdant Leaf + Mr. Bones must credit 25% save (>=0.99), got {r_vl.p_boss}"

    # 2. Uncapped Glass (c_justice) / Steel (c_chariot) consumable boost with Blueprint/Brainstorm & card-phase triggers
    st_g = base_state(deck="b_yellow", ante=6, money=20, stake=8, state_name="SHOP")
    st_g.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_g.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice"),
        ConsumableCard(index=2, key="c_chariot", set="Tarot", name="The Chariot"),
    ]
    # Chad + Blueprint -> retrig=4 (2^4=16 -> just_f capped at 6.0)
    _, jf_chad_bp, _, _ = _consumable_boost_factors(
        st_g, [make_joker("j_hanging_chad", index=1), make_joker("j_blueprint", index=2)], "Pair"
    )
    assert jf_chad_bp == pytest.approx(6.0), f"Chad+Blueprint c_justice should hit 6.0 cap, got {jf_chad_bp}"

    # Sock + Brainstorm -> retrig=3 (2^3=8 -> just_f capped at 6.0)
    _, jf_sock_bs, _, _ = _consumable_boost_factors(
        st_g, [make_joker("j_sock_and_buskin", index=1), make_joker("j_brainstorm", index=2)], "Pair"
    )
    assert jf_sock_bs > 4.0 and jf_sock_bs <= 6.0, f"Sock+Brainstorm c_justice should exceed 4.0, got {jf_sock_bs}"

    # Mime + Blueprint -> steel_x = 1.5^3 = 3.375 (> old 2.8 cap)
    _, _, _, cf_mime_bp = _consumable_boost_factors(
        st_g, [make_joker("j_mime", index=1), make_joker("j_blueprint", index=2)], "Pair"
    )
    assert cf_mime_bp > 3.0 and cf_mime_bp <= 3.5, f"Mime+Blueprint c_chariot should be ~3.375, got {cf_mime_bp}"

    # Phase-2 played-card triggers (Photograph, Triboulet) raise both c_justice & c_chariot vs flat +Mult dilution;
    # Phase-3 held-in-hand triggers (Shoot the Moon, Raised Fist) fire AFTER Glass so they raise c_chariot without inflating c_justice.
    base_flat = [make_joker("j_hanging_chad", index=1), make_joker("j_red_card", index=2, ability={"mult": 40})]
    _, jf_plain, _, cf_plain = _consumable_boost_factors(st_g, base_flat, "Pair")
    for card_jk in ("j_photograph", "j_triboulet"):
        _, jf_c, _, cf_c = _consumable_boost_factors(st_g, base_flat + [make_joker(card_jk, index=3)], "Pair")
        assert jf_c > jf_plain, f"{card_jk} must raise c_justice boost over flat-mult baseline ({jf_c} <= {jf_plain})"
        assert cf_c > cf_plain, f"{card_jk} must raise c_chariot boost over flat-mult baseline ({cf_c} <= {cf_plain})"
    for held_jk in ("j_shoot_the_moon", "j_raised_fist"):
        _, jf_c, _, cf_c = _consumable_boost_factors(st_g, base_flat + [make_joker(held_jk, index=3)], "Pair")
        assert jf_c < jf_plain, f"{held_jk} fires in Phase 3 (after Glass) and must not inflate c_justice ({jf_c} >= {jf_plain})"
        assert cf_c > cf_plain, f"{held_jk} must raise c_chariot boost over flat-mult baseline ({cf_c} <= {cf_plain})"

    # 3. G8DIAG2_0047 regression: additive face-retrigger _keep_value retains QD over junk low pairs (2D,2H,2C)
    st_f = base_state(deck="b_yellow", ante=6, money=15, stake=8, state_name="SELECTING_HAND")
    st_f.hands_left = 3
    st_f.discards_left = 0
    st_f.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=60000, mult=1.0, boss=False)
    st_f.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_f.jokers = [
        make_joker("j_smiley", index=1),
        make_joker("j_scary_face", index=2),
        make_joker("j_sock_and_buskin", index=3),
        make_joker("j_hanging_chad", index=4),
        make_joker("j_ramen", index=5, ability={"x_mult": 1.8}),
    ]
    qd = make_card("Queen", "Diamonds", index=3)
    c2d = make_card("2", "Diamonds", index=4)
    qd_steel = make_card("Queen", "Diamonds", index=10, enhancement="m_steel")
    qd_blue = make_card("Queen", "Diamonds", index=11, seal="Blue")
    qd_gold = make_card("Queen", "Diamonds", index=12, enhancement="m_gold")
    c2_blue = make_card("2", "Clubs", index=13, seal="Blue")
    kv_qd = _keep_value(qd, st_f)
    kv_2d = _keep_value(c2d, st_f)
    assert kv_qd > 25.5, f"Smiley+Scary+Sock+Chad face _keep_value ({kv_qd}) must exceed paired junk 2D (25.5)"
    assert kv_qd > kv_2d + 25.0
    # Steel / Blue Seal / Gold preservation strictly maintained on top of face value
    assert _keep_value(qd_steel, st_f) > kv_qd
    assert _keep_value(qd_blue, st_f) > kv_qd
    assert _keep_value(qd_gold, st_f) > kv_qd
    assert 25.0 + _keep_value(c2_blue, st_f) > kv_qd  # paired Blue Seal still beats plain face
    # Additive check: Smiley + Scary > Smiley alone; Pareidolia grants face value to 2D
    st_sm_only = copy.copy(st_f)
    st_sm_only.jokers = [make_joker("j_smiley", index=1)]
    st_sm_sc = copy.copy(st_f)
    st_sm_sc.jokers = [make_joker("j_smiley", index=1), make_joker("j_scary_face", index=2)]
    assert _keep_value(qd, st_sm_sc) > _keep_value(qd, st_sm_only)
    assert kv_qd > _keep_value(qd, st_sm_sc)
    st_par = copy.copy(st_f)
    st_par.jokers = list(st_f.jokers) + [make_joker("j_pareidolia", index=6)]
    assert _keep_value(c2d, st_par) == pytest.approx(kv_qd)

    # Actual solve_hand check: playing Pair of Kings with QD and three 2s in hand must NOT pitch QD as unscored kicker!
    st_f.hand = [
        make_card("King", "Spades", index=1),
        make_card("King", "Hearts", index=2),
        qd,
        c2d,
        make_card("2", "Hearts", index=5),
        make_card("2", "Clubs", index=6),
        make_card("8", "Clubs", index=7),
        make_card("5", "Spades", index=8),
    ]
    st_f.remaining_deck = [
        make_card("Queen", "Hearts", index=9),
        make_card("Jack", "Spades", index=10),
        make_card("10", "Clubs", index=11),
        make_card("9", "Diamonds", index=12),
    ]
    dec_f = solve_hand(st_f)
    assert dec_f.action == "play"
    assert 3 not in dec_f.card_indices, f"Face-retrigger build must NOT pitch QD (idx 3) as unscored kicker! Got {dec_f}"


def test_wave2c_review_fixes_bones_non_a8_selzer_and_perish_chad(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 2C review fixes: Mr. Bones on non-Ante-8 Boss/Small/Madness, exhausted Seltzer guard, expired Perishable Chad on Crimson Heart."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.hand_candidates import _keep_value
    from balatro_ai.solver_v2.fast_sim import _consumable_boost_factors, evaluate_combat

    # 1. Critical #1: j_mr_bones when is_ante8_boss=False (Ante 5 Boss, Ante 8 Small/Big, Madness variants)
    st_a5 = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SHOP")
    st_a5.blind_on_deck = "Boss"
    st_a5.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 60000},
        "Big": {"state": "Defeated", "chips_needed": 90000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 120000},
    }
    st_a5.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=18, visible=True)
    base_j_a5 = [
        make_joker("j_supernova", index=1),
        make_joker("j_cavendish", index=2, ability={"extra": {"Xmult": 3}}),
        make_joker("j_duo", index=3, ability={"Xmult": 2, "type": "Pair"}),
    ]
    st_a5.jokers = list(base_j_a5)
    st_a5_b = copy.copy(st_a5)
    st_a5_b.jokers = list(base_j_a5) + [make_joker("j_mr_bones", index=4)]
    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        r_no = evaluate_combat(st_a5, n_samples=16)
        r_yes = evaluate_combat(st_a5_b, n_samples=16)
        assert 30000.0 < r_no.mean_boss < 90000.0
        assert r_no.p_boss < 0.20
        # Non-A8 Boss applies 0.50 * (p_25 - p) without UnboundLocalError
        assert 0.40 <= r_yes.p_boss <= 0.70, f"FC={fc} Ante 5 Boss Mr. Bones expected ~0.50 lift, got {r_yes.p_boss}"

    # Ante 8 Small Blind (is_ante8_boss=False for Small, True for Boss) + Madness variant with Mr. Bones
    st_a8s = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SHOP")
    st_a8s.blind_on_deck = "Small"
    st_a8s.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 200000},
        "Big": {"state": "Upcoming", "chips_needed": 300000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000},
    }
    st_a8s.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_a8s.jokers = [
        make_joker("j_madness", index=1, eternal=True, ability={"x_mult": 2.5}),
        make_joker("j_supernova", index=2, eternal=False),
        make_joker("j_cavendish", index=3, eternal=True, ability={"extra": {"Xmult": 3}}),
        make_joker("j_mr_bones", index=4, eternal=False),
    ]
    r_a8s = evaluate_combat(st_a8s, n_samples=16)
    assert math.isfinite(r_a8s.p_next) and math.isfinite(r_a8s.p_boss)
    assert 0.0 <= r_a8s.p_next <= 1.0 and 0.0 <= r_a8s.p_boss <= 1.0

    # 2. Minor #4: exhausted j_selzer (extra <= 0) must NOT boost c_justice factor
    st_sz = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SHOP")
    st_sz.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice")]
    _, jf_none, _, _ = _consumable_boost_factors(st_sz, [make_joker("j_duo", index=1)], "Pair")
    _, jf_dead, _, _ = _consumable_boost_factors(
        st_sz, [make_joker("j_duo", index=1), make_joker("j_selzer", index=2, ability={"extra": 0})], "Pair"
    )
    _, jf_live, _, _ = _consumable_boost_factors(
        st_sz, [make_joker("j_duo", index=1), make_joker("j_selzer", index=2, ability={"extra": 5})], "Pair"
    )
    assert jf_dead == pytest.approx(jf_none), f"Exhausted Seltzer (extra=0) boosted c_justice: {jf_dead} != {jf_none}"
    assert jf_live > jf_dead, f"Live Seltzer (extra=5) should boost c_justice: {jf_live} <= {jf_dead}"

    # 3. Minor #3: expired Perishable j_hanging_chad on Crimson Heart must NOT inflate face _keep_value
    st_hc = base_state(deck="b_yellow", ante=8, money=15, stake=8, state_name="SELECTING_HAND")
    st_hc.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=400000, mult=2.0, boss=True)
    qd = make_card("Queen", "Diamonds", index=1)
    st_hc.jokers = [make_joker("j_smiley", index=1), make_joker("j_scary_face", index=2)]
    kv_base = _keep_value(qd, st_hc)

    st_hc_exp = copy.copy(st_hc)
    st_hc_exp.jokers = list(st_hc.jokers) + [
        make_joker("j_hanging_chad", index=3, perishable=True, perish_tally=0, debuff=True)
    ]
    assert _keep_value(qd, st_hc_exp) == pytest.approx(kv_base), "Expired Perishable Chad must NOT boost face _keep_value on Crimson Heart"

    st_hc_tmp = copy.copy(st_hc)
    st_hc_tmp.jokers = list(st_hc.jokers) + [
        make_joker("j_hanging_chad", index=3, perishable=False, debuff=True)
    ]
    assert _keep_value(qd, st_hc_tmp) > kv_base, "Temporarily Heart-debuffed live Chad must still boost face _keep_value"


def test_wave1b_fast_sim_probe_next_juggle_chicot_tarots_and_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 1B: probe_next, tag_juggle, j_chicot has_boss_counter, full combat Tarots, sigmoid & infer_primary_hand de-hijack."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver_v2.fast_sim import _calibrate_trajs, _consumable_boost_factors, evaluate_combat
    from balatro_ai.solver_v2.semantics import infer_primary_hand

    # 1. Tightened _calibrate_trajs sigmoid: 1.10x clear -> >= 0.96 (was ~0.844)
    p_110, _, _, _ = _calibrate_trajs([[1100.0]], 1000.0, 1)
    p_090, _, _, _ = _calibrate_trajs([[900.0]], 1000.0, 1)
    assert p_110 >= 0.96, f"Expected 1.10x clear >= 0.96 under 0.80/0.20/0.06 sigmoid, got {p_110}"
    assert p_090 <= 0.05, f"Expected 0.90x miss <= 0.05 under 0.80/0.20/0.06 sigmoid, got {p_090}"

    # 2. probe_next (allow_cons_boost): suppresses next-blind boost while preserving Boss boost & cache isolation
    st_pr = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SHOP")
    st_pr.blind_on_deck = "Small"
    st_pr.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 12000},
        "Big": {"state": "Upcoming", "chips_needed": 18000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 24000},
    }
    st_pr.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
    st_pr.jokers = [
        make_joker("j_joker", index=1, ability={"mult": 10}),
        make_joker("j_hanging_chad", index=2, ability={"extra": 2}),
    ]
    st_pr.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice")]
    cache_pr: dict = {}
    st_pr_noc = copy.copy(st_pr)
    st_pr_noc.consumables = []
    cs_norm = evaluate_combat(st_pr, n_samples=16, cache=cache_pr, probe_next=False)
    cs_probe = evaluate_combat(st_pr, n_samples=16, cache=cache_pr, probe_next=True)
    cs_noc = evaluate_combat(st_pr_noc, n_samples=16, probe_next=False)
    assert cs_norm.mean_next > cs_probe.mean_next * 1.15, (
        f"probe_next=True must suppress next-blind consumable boost: norm={cs_norm.mean_next} vs probe={cs_probe.mean_next}"
    )
    assert math.isclose(cs_probe.mean_next, cs_noc.mean_next, rel_tol=1e-9, abs_tol=1e-6), (
        f"probe_next=True next-blind should match no-consumable baseline: {cs_probe.mean_next} vs {cs_noc.mean_next}"
    )
    assert math.isclose(cs_probe.mean_boss, cs_norm.mean_boss, rel_tol=1e-9, abs_tol=1e-6), (
        f"probe_next=True on Small Blind must preserve full boosted Boss: {cs_probe.mean_boss} vs {cs_norm.mean_boss}"
    )
    assert math.isclose(cs_probe.p_boss, cs_norm.p_boss, rel_tol=1e-9, abs_tol=1e-6)
    # On Boss slot itself, probe_next=True drops Boss boost too
    st_pr_b = copy.copy(st_pr)
    st_pr_b.blind_on_deck = "Boss"
    st_pr_b.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 12000},
        "Big": {"state": "Defeated", "chips_needed": 18000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 24000},
    }
    cs_bn = evaluate_combat(st_pr_b, n_samples=16, cache=cache_pr, probe_next=False)
    cs_bp = evaluate_combat(st_pr_b, n_samples=16, cache=cache_pr, probe_next=True)
    assert cs_bn.mean_boss > cs_bp.mean_boss * 1.15, (
        f"probe_next=True on Boss slot must suppress Boss boost: norm={cs_bn.mean_boss} vs probe={cs_bp.mean_boss}"
    )

    # 3. tag_juggle: +3*count hand_size on next blind ONLY (SHOP/BLIND_SELECT), NOT p_boss on Small, NOT SELECTING_HAND
    st_jg = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SHOP")
    st_jg.blind_on_deck = "Small"
    st_jg.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 30000},
        "Big": {"state": "Upcoming", "chips_needed": 45000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 120000},
    }
    st_jg.full_deck = [
        make_card("King", s, index=i + 1, enhancement="m_steel") if i < 16 else make_card(str((i % 8) + 2), s, index=i + 1)
        for i, s in enumerate(["Spades", "Hearts", "Clubs", "Diamonds"] * 13)
    ]
    st_jg.jokers = [
        make_joker("j_baron", index=1, ability={"extra": 1.5}),
        make_joker("j_joker", index=2, ability={"mult": 10}),
    ]
    st_jg_t = copy.copy(st_jg)
    st_jg_t.tags = ["tag_juggle"]
    cache_jg: dict = {}
    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        cache_jg.clear()
        r_base = evaluate_combat(st_jg, n_samples=16, cache=cache_jg)
        r_jugg = evaluate_combat(st_jg_t, n_samples=16, cache=cache_jg)
        assert r_jugg.mean_next > r_base.mean_next * 1.25, (
            f"FC={fc} tag_juggle must boost next-blind Baron+Steel score: {r_jugg.mean_next} vs {r_base.mean_next}"
        )
        assert math.isclose(r_jugg.mean_boss, r_base.mean_boss, rel_tol=1e-9, abs_tol=1e-6), (
            f"FC={fc} tag_juggle on Small must NOT leak into p_boss: {r_jugg.mean_boss} vs {r_base.mean_boss}"
        )
    # In SELECTING_HAND, tag_juggle is already inside state.hand_size -> must NOT double-count
    st_jg_ih = copy.copy(st_jg)
    st_jg_ih.state_name = "SELECTING_HAND"
    st_jg_ih.hands_left = 4
    st_jg_ih.discards_left = 2
    st_jg_ih.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=30000, mult=1.0, boss=False)
    st_jg_ih_t = copy.copy(st_jg_ih)
    st_jg_ih_t.tags = ["tag_juggle"]
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_ih0 = evaluate_combat(st_jg_ih, n_samples=12)
    r_ih1 = evaluate_combat(st_jg_ih_t, n_samples=12)
    assert math.isclose(r_ih0.mean_next, r_ih1.mean_next, rel_tol=1e-9, abs_tol=1e-6)

    # 4. j_chicot has_boss_counter bug fix: live Chicot disables Violet Vessel -> has_boss_counter MUST be False
    st_ch = base_state(deck="b_yellow", ante=8, money=15, stake=8, state_name="SHOP")
    st_ch.blind_on_deck = "Boss"
    st_ch.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 200000},
        "Big": {"state": "Defeated", "chips_needed": 300000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 1200000},
    }
    st_ch.jokers = [make_joker("j_joker", index=1, ability={"mult": 10})]
    cs_no_chicot = evaluate_combat(st_ch, n_samples=8)
    assert cs_no_chicot.has_boss_counter is True, "Without Chicot, failing Violet Vessel should flag has_boss_counter=True"
    st_ch_yes = copy.copy(st_ch)
    st_ch_yes.jokers = [make_joker("j_joker", index=1, ability={"mult": 10}), make_joker("j_chicot", index=2)]
    cs_with_chicot = evaluate_combat(st_ch_yes, n_samples=8)
    assert cs_with_chicot.p_boss < 0.90
    assert cs_with_chicot.has_boss_counter is False, (
        f"With live Chicot disabling Boss, has_boss_counter must be False (got True, p_boss={cs_with_chicot.p_boss})"
    )

    # 5. Full combat Tarot boosts in _consumable_boost_factors
    st_t = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SHOP")
    j_plain = [make_joker("j_joker", index=1, ability={"mult": 4})]
    for tk in ("c_empress", "c_heirophant", "c_magician"):
        st_t.consumables = [ConsumableCard(index=1, key=tk, set="Tarot", name=tk)]
        nj, jf, nc, cf = _consumable_boost_factors(st_t, j_plain, "Pair")
        assert nj == 1 and jf > 1.04, f"{tk} should boost peak factor, got {(nj, jf, nc, cf)}"
    # Vampire turns Empress into all-hand xMult lift via char_f
    st_t.consumables = [ConsumableCard(index=1, key="c_empress", set="Tarot", name="Empress")]
    nj_v, jf_v, nc_v, cf_v = _consumable_boost_factors(
        st_t, [make_joker("j_vampire", index=1, ability={"x_mult": 1.2})], "Pair"
    )
    assert nc_v > 0 and cf_v > 1.10, f"Vampire + Empress should lift all-hand factor, got {(nj_v, jf_v, nc_v, cf_v)}"
    # Death / Cryptid on Glass deck (SHOP probability-weighted vs SELECTING_HAND guaranteed)
    st_td = copy.copy(st_t)
    st_td.full_deck = [make_card("Ace", "Spades", index=1, enhancement="m_glass")] + list(st_t.full_deck[1:])
    st_td.consumables = [ConsumableCard(index=1, key="c_cryptid", set="Spectral", name="Cryptid")]
    nj_cr, jf_cr, _, _ = _consumable_boost_factors(st_td, j_plain, "Pair")
    assert nj_cr == 2 and 1.05 < jf_cr < 1.25, f"Cryptid in SHOP with 1/52 Glass should give prob-weighted 2x boost, got {(nj_cr, jf_cr)}"
    st_td_ih = copy.copy(st_td)
    st_td_ih.state_name = "SELECTING_HAND"
    st_td_ih.hand = [make_card("Ace", "Spades", index=1, enhancement="m_glass"), make_card("King", "Hearts", index=2)]
    nj_cr_ih, jf_cr_ih, _, _ = _consumable_boost_factors(st_td_ih, j_plain, "Pair")
    assert nj_cr_ih == 2 and jf_cr_ih > 1.25, f"Cryptid in SELECTING_HAND with Glass in hand should give full 2x boost, got {(nj_cr_ih, jf_cr_ih)}"
    # Suit tarots: Sun on Flush / Bloodstone, blocked on bl_head; World on Blackboard
    st_t.consumables = [ConsumableCard(index=1, key="c_sun", set="Tarot", name="Sun")]
    assert _consumable_boost_factors(st_t, j_plain, "Flush")[1] > 1.15
    assert _consumable_boost_factors(st_t, [make_joker("j_bloodstone", index=1)], "Pair")[1] > 1.20
    assert _consumable_boost_factors(st_t, [make_joker("j_bloodstone", index=1)], "Pair", boss_key="bl_head")[1] == 1.0
    st_t.consumables = [ConsumableCard(index=1, key="c_world", set="Tarot", name="World")]
    assert _consumable_boost_factors(st_t, [make_joker("j_blackboard", index=1)], "Pair")[1] >= 1.30
    # Hermit & Temperance with j_bull / j_bootstraps vs plain joker
    st_t.consumables = [ConsumableCard(index=1, key="c_hermit", set="Tarot", name="Hermit")]
    assert _consumable_boost_factors(st_t, j_plain, "Pair") == (0, 1.0, 0, 1.0)
    assert _consumable_boost_factors(st_t, [make_joker("j_bull", index=1, sell_cost=4)], "Pair")[3] > 1.10
    st_t.consumables = [ConsumableCard(index=1, key="c_temperance", set="Tarot", name="Temperance")]
    assert _consumable_boost_factors(st_t, [make_joker("j_bootstraps", index=1, sell_cost=10)], "Pair")[3] > 1.05
    # Wave 1B Review Fix 4a: SHOP Death/Cryptid pool filters boss suit debuff (incl. Smeared) and The Plant face debuff
    st_deb = copy.copy(st_t)
    st_deb.full_deck = [make_card("Ace", "Hearts", index=1, enhancement="m_glass")] + [
        make_card(str((i % 8) + 2), "Spades", index=i + 2) for i in range(51)
    ]
    st_deb.consumables = [ConsumableCard(index=1, key="c_death", set="Tarot", name="Death")]
    assert _consumable_boost_factors(st_deb, j_plain, "Pair", boss_key="bl_head") == (0, 1.0, 0, 1.0)
    st_deb_sm = copy.copy(st_deb)
    st_deb_sm.full_deck = [make_card("Ace", "Diamonds", index=1, enhancement="m_glass")] + st_deb.full_deck[1:]
    assert _consumable_boost_factors(st_deb_sm, [make_joker("j_smeared", index=1)], "Pair", boss_key="bl_head") == (0, 1.0, 0, 1.0)
    st_deb_pl = copy.copy(st_deb)
    st_deb_pl.full_deck = [make_card("King", "Spades", index=1, enhancement="m_glass")] + st_deb.full_deck[1:]
    assert _consumable_boost_factors(st_deb_pl, j_plain, "Pair", boss_key="bl_plant") == (0, 1.0, 0, 1.0)
    # Wave 1B Review Fix 4b: Suit Tarot + j_smeared checks smeared-partner debuff (Star+Head, Moon+Goad)
    st_t.consumables = [ConsumableCard(index=1, key="c_star", set="Tarot", name="Star")]
    assert _consumable_boost_factors(st_t, [make_joker("j_smeared", index=1)], "Flush", boss_key="bl_head") == (0, 1.0, 0, 1.0)
    st_t.consumables = [ConsumableCard(index=1, key="c_moon", set="Tarot", name="Moon")]
    assert _consumable_boost_factors(
        st_t, [make_joker("j_smeared", index=1), make_joker("j_blackboard", index=2)], "Pair", boss_key="bl_goad"
    ) == (0, 1.0, 0, 1.0)
    # Wave 1B Review Fix 4c: j_bull with negative money must not credit debt paydown below $0
    st_neg = copy.copy(st_t)
    st_neg.money = -15
    st_neg.consumables = [ConsumableCard(index=1, key="c_temperance", set="Tarot", name="Temperance")]
    assert _consumable_boost_factors(st_neg, [make_joker("j_bull", index=1, sell_cost=4)], "Pair") == (0, 1.0, 0, 1.0)
    st_neg2 = copy.copy(st_neg)
    st_neg2.money = -5
    st_zero = copy.copy(st_neg)
    st_zero.money = 0
    cf_neg2 = _consumable_boost_factors(st_neg2, [make_joker("j_bull", index=1, sell_cost=15)], "Pair")[3]
    cf_zero = _consumable_boost_factors(st_zero, [make_joker("j_bull", index=1, sell_cost=15)], "Pair")[3]
    assert 1.05 < cf_neg2 < cf_zero, f"Bull from -$5 to +$10 (+10$) must be < $0 to +$15 (+15$): {cf_neg2} vs {cf_zero}"

    # 6. GM-7 Tier-A semantics.infer_primary_hand de-hijack
    st_sem = base_state(deck="b_yellow", ante=1, money=10, stake=8, state_name="SHOP")
    for jk in ("j_crafty", "j_droll", "j_bloodstone", "j_arrowhead", "j_onyx_agate", "j_wily", "j_zany", "j_baron"):
        st_sem.jokers = [make_joker(jk, index=1)]
        ph, _ = infer_primary_hand(st_sem)
        assert ph == "Pair", f"Standard 52-card deck with {jk} must NOT hijack Pair, got {ph}"
    # Baron with 8 Kings (>=7) switches to High Card
    st_sem_k = copy.copy(st_sem)
    st_sem_k.jokers = [make_joker("j_baron", index=1)]
    st_sem_k.full_deck = [make_card("King", "Spades", index=i + 1) for i in range(8)] + list(st_sem.full_deck[8:])
    assert infer_primary_hand(st_sem_k)[0] == "High Card"
    # Bloodstone with Flush Lv2 switches to Flush
    st_sem_fl = copy.copy(st_sem)
    st_sem_fl.hands = dict(st_sem.hands)
    st_sem_fl.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=2, visible=True)
    st_sem_fl.jokers = [make_joker("j_bloodstone", index=1)]
    assert infer_primary_hand(st_sem_fl)[0] == "Flush"
    # Trousers softened when Pair Lv2 + j_duo present
    st_sem_tr = copy.copy(st_sem)
    st_sem_tr.hands = dict(st_sem.hands)
    st_sem_tr.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=5, visible=True)
    st_sem_tr.jokers = [make_joker("j_trousers", index=1), make_joker("j_duo", index=2)]
    assert infer_primary_hand(st_sem_tr)[0] == "Pair"
    # Trousers alone at Pair Lv1 still chooses Two Pair
    st_sem.jokers = [make_joker("j_trousers", index=1)]
    assert infer_primary_hand(st_sem)[0] == "Two Pair"






