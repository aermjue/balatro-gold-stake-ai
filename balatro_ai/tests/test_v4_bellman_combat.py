"""Comprehensive tests for pure-Bellman V4 combat (`balatro_ai/solver_v4/bellman_combat.py`)."""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from balatro_ai.engine.cards import (
    RANK_BASE_CHIPS,
    RANK_TO_ID,
    SUITS,
    BlindInfo,
    ConsumableCard,
    GameState,
    HandInfo,
    JokerCard,
    PlayingCard,
)
from balatro_ai.solver_v2.fast_sim import CombatStats, best_hand_imm_score
from balatro_ai.solver_v2.search import V2SolverContext
from balatro_ai.solver_v2.transitions import _make_cons_card
from balatro_ai.solver_v2.value_model import BalatroValueNet, BootstrapValueV0
from balatro_ai.solver_v4.bellman_combat import (
    _SHADOW_CACHE_MAX,
    _STOCHASTIC_HAND_CONS,
    ShadowPriceTable,
    _branch_unblock_eligible,
    choose_luchador_sell_v4,
    choose_verdant_leaf_sell_v4,
    compute_blind_shadow_prices,
    decide_in_round_consumable_v4,
    expected_post_blind_value,
    shadow_weights_for_hand_solver,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BELLMAN_PATH = _REPO_ROOT / "balatro_ai" / "solver_v4" / "bellman_combat.py"

_HAND_WEIGHT_KEYS = (
    "end_w",
    "blue_seal_val",
    "gold_card_val",
    "purple_seal_val",
    "mult_val",
    "chips_val",
    "xmult_val",
    "glass_break_cost",
    "deck_trim_val",
)


def _std_deck(exclude_n: int = 0) -> List[PlayingCard]:
    ranks = ("Ace", "King", "Queen", "Jack", "10", "9", "8", "7", "6", "5", "4", "3", "2")
    out: List[PlayingCard] = []
    idx = 100
    for rk in ranks:
        for suit in SUITS:
            out.append(make_card(rk, suit, index=idx, sort_id=idx))
            idx += 1
    return out[exclude_n:]


def _in_round_state(
    *,
    ante: int = 3,
    round_num: int = 7,
    money: int = 12,
    stake: int = 8,
    blind_key: str = "bl_small",
    blind_name: str = "Small Blind",
    chips_needed: int = 1600,
    boss: bool = False,
    hands_left: int = 4,
    discards_left: int = 2,
    hand_size: int = 8,
    deck: str = "b_yellow",
) -> GameState:
    st = base_state(deck=deck, ante=ante, money=money, stake=stake, state_name="SELECTING_HAND")
    st.round = round_num
    st.base_hands = 4
    st.base_discards = 2
    st.hands_left = hands_left
    st.discards_left = discards_left
    st.hands_played = 0
    st.discards_used = 0
    st.hand_size = hand_size
    st.chips = 0.0
    st.blind = BlindInfo(
        key=blind_key,
        name=blind_name,
        chips_needed=chips_needed,
        mult=2.0 if boss else (1.5 if blind_key == "bl_big" else 1.0),
        boss=boss,
    )
    if blind_key == "bl_small":
        st.blind_on_deck = "Small"
        st.blind_choices = {
            "Small": {"state": "Current", "key": "bl_small", "chips_needed": chips_needed},
            "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": int(chips_needed * 1.5)},
            "Boss": {"state": "Upcoming", "key": "bl_hook", "chips_needed": int(chips_needed * 2)},
        }
    elif blind_key == "bl_big":
        st.blind_on_deck = "Big"
        st.blind_choices = {
            "Small": {"state": "Defeated", "key": "bl_small"},
            "Big": {"state": "Current", "key": "bl_big", "chips_needed": chips_needed},
            "Boss": {"state": "Upcoming", "key": "bl_hook", "chips_needed": int(chips_needed * 2)},
        }
    else:
        st.blind_on_deck = "Boss"
        st.blind_choices = {
            "Small": {"state": "Defeated", "key": "bl_small"},
            "Big": {"state": "Defeated", "key": "bl_big"},
            "Boss": {"state": "Current", "key": blind_key, "name": blind_name, "chips_needed": chips_needed},
        }
    return st


def _cons(key: str, index: int = 1, *, sell_cost: Optional[int] = None, edition: Optional[str] = None) -> ConsumableCard:
    cc = _make_cons_card(key, edition=edition)
    cc.index = index
    cc.can_use = True
    if sell_cost is not None:
        cc.sell_cost = sell_cost
    return cc


class _CountingFullModel:
    """Spy wrapper around BootstrapValueV0 that counts exact batched score_full calls."""

    def __init__(self) -> None:
        self._inner = BootstrapValueV0()
        self.full_calls: List[int] = []
        self.fast_calls: List[int] = []

    def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        self.full_calls.append(len(pairs))
        return self._inner.score_full(pairs)

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        self.fast_calls.append(len(states))
        return self._inner.score_fast(states)


class _FastOnlyModel:
    """Model exposing ONLY score_fast (no score_full)."""

    def __init__(self) -> None:
        self._inner = BootstrapValueV0()
        self.fast_calls: List[int] = []

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        self.fast_calls.append(len(states))
        return self._inner.score_fast(states)


class _NotImplFullModel:
    """Model whose score_full raises NotImplementedError, triggering score_fast fallback."""

    def __init__(self) -> None:
        self._inner = BootstrapValueV0()
        self.fast_calls: List[int] = []

    def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        raise NotImplementedError("score_full disabled")

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        self.fast_calls.append(len(states))
        return self._inner.score_fast(states)


# ---------------------------------------------------------------------------
# 1. Isolation & Forbidden Imports
# ---------------------------------------------------------------------------


def test_zero_forbidden_imports_in_bellman_combat() -> None:
    tree = ast.parse(_BELLMAN_PATH.read_text(encoding="utf-8"), filename=str(_BELLMAN_PATH))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for mod in imported:
        for bad in ("balatro_ai.solver", "balatro_ai.train", "balatro_ai.solver_v3"):
            assert mod != bad and not mod.startswith(bad + "."), f"Forbidden import {mod} in bellman_combat.py"


# ---------------------------------------------------------------------------
# 2. ShadowPriceTable, Single-Batch Execution, Caching & Fallbacks
# ---------------------------------------------------------------------------


def test_shadow_prices_single_batched_call_and_per_blind_cache() -> None:
    spy = _CountingFullModel()
    ctx = V2SolverContext(model=spy, n_sim_samples=8)
    st = _in_round_state(ante=3, round_num=7, money=12, blind_key="bl_small", chips_needed=1600)
    st.jokers = [
        make_joker("j_green_joker", index=1, ability={"mult": 10.0}),
        make_joker("j_square", index=2, ability={"extra": {"chips": 40.0}}),
        make_joker("j_constellation", index=3, ability={"x_mult": 1.6}),
    ]

    t1 = compute_blind_shadow_prices(st, ctx)
    assert isinstance(t1, ShadowPriceTable)
    assert t1.used_score_full is True
    assert len(spy.full_calls) == 1
    assert len(spy.fast_calls) == 0
    assert 2 <= spy.full_calls[0] <= 16
    assert t1.batch_size == spy.full_calls[0]
    assert t1.cache_key == (3, 7, "bl_small", 3, 12)
    assert 0.0 < t1.base_v < 1.0

    # Same blind (different hands_left / chips mid-round) MUST hit cache -> 0 new calls!
    st_mid = copy.copy(st)
    st_mid.hands_left = 2
    st_mid.chips = 900.0
    t2 = compute_blind_shadow_prices(st_mid, ctx)
    assert t2 is t1
    assert len(spy.full_calls) == 1

    # Changing money/round/blind/n_jokers misses cache -> executes 1 new batched call.
    st_diff_m = copy.copy(st)
    st_diff_m.money = 20
    t3 = compute_blind_shadow_prices(st_diff_m, ctx)
    assert t3 is not t1
    assert t3.cache_key == (3, 7, "bl_small", 3, 20)
    assert len(spy.full_calls) == 2


def test_shadow_prices_score_fast_fallback_both_modes() -> None:
    st = _in_round_state(ante=3, round_num=7, money=15, blind_key="bl_big", chips_needed=2400)
    st.jokers = [make_joker("j_green_joker", index=1, ability={"mult": 8.0})]

    for m in (_FastOnlyModel(), _NotImplFullModel()):
        ctx = V2SolverContext(model=m, n_sim_samples=8)
        tbl = compute_blind_shadow_prices(st, ctx)
        assert tbl.used_score_full is False
        assert len(m.fast_calls) == 1
        assert tbl.batch_size == m.fast_calls[0]
        assert 0.0 < tbl.base_v < 1.0
        assert tbl.dv_dollar_p5 > 0.0
        assert tbl.dv_planet_p1 > 0.0
        assert tbl.dv_mult_p1 > 0.0


def test_shadow_prices_neural_value_net_single_batch_no_nans() -> None:
    net = BalatroValueNet(d_model=32, nhead=4, dim_ff=64, num_layers=1)
    net.eval()
    ctx = V2SolverContext(model=net, n_sim_samples=8)
    st = _in_round_state(ante=4, round_num=10, money=18, blind_key="bl_big", chips_needed=6000)
    st.jokers = [
        make_joker("j_ride_the_bus", index=1, ability={"mult": 12.0}),
        make_joker("j_hologram", index=2, ability={"x_mult": 2.0}),
    ]
    tbl = compute_blind_shadow_prices(st, ctx)
    assert tbl.used_score_full is True
    assert math.isfinite(tbl.base_v) and 0.0 <= tbl.base_v <= 1.0
    weights = shadow_weights_for_hand_solver(tbl)
    assert set(weights.keys()) == set(_HAND_WEIGHT_KEYS)
    assert all(math.isfinite(v) for v in weights.values())


def test_shadow_prices_interest_cap_cliff_and_rental_bankruptcy() -> None:
    # Gold Stake Small Blind ($0 blind reward):
    #   money=20 -> +$4 interest -> s_win.money == 24 (1 dollar BELOW $25 interest cliff!)
    #   money=21 -> +$4 interest -> s_win.money == 25 (EXACTLY AT $25 interest cliff!)
    #   money=40 -> +$5 interest -> s_win.money == 45 (well ABOVE $25 interest cap!)
    def _tbl_at(m: int, rentals: int = 0) -> ShadowPriceTable:
        st = _in_round_state(ante=3, round_num=7, money=m, stake=8, blind_key="bl_small", chips_needed=1600)
        st.jokers = [
            make_joker("j_joker", index=1, sell_cost=2, rental=(rentals >= 1)),
            make_joker("j_sly", index=2, sell_cost=2, rental=(rentals >= 2)),
        ]
        return compute_blind_shadow_prices(st, V2SolverContext(n_sim_samples=8))

    t_24 = _tbl_at(20)
    t_25 = _tbl_at(21)
    t_45 = _tbl_at(40)

    # Crossing $24 -> $25 jumps an entire interest bracket, worth strictly more than $25 -> $26 or $45 -> $46!
    assert t_24.dv_dollar_p1 > t_25.dv_dollar_p1
    assert t_24.dv_dollar_p1 > t_45.dv_dollar_p1
    assert t_24.dv_dollar_p5 > t_45.dv_dollar_p5

    # Exactly at $25: losing $1 ($25 -> $24) breaks the interest cap cliff -> strictly costlier than gaining $1 ($25 -> $26)!
    assert t_25.dv_dollar_m1 > t_25.dv_dollar_p1

    # Rental bankruptcy cliff: money=4 with 2 Rentals (-$6 rent) -> s_win.money == -2!
    # Check relative dollar urgency (d ln V / d$ and end_w) is strictly higher than above-cap $45!
    t_rent = _tbl_at(4, rentals=2)
    assert t_rent.dv_dollar_p5 > 0.0
    assert t_rent.dv_dollar_m1 > 0.0
    assert (t_rent.dv_dollar_p5 / t_rent.base_v) > (t_45.dv_dollar_p5 / t_45.base_v)
    assert shadow_weights_for_hand_solver(t_rent)["end_w"] > shadow_weights_for_hand_solver(t_45)["end_w"]


def test_shadow_prices_all_14_perturbations_and_glass_joker_physics() -> None:
    st = _in_round_state(ante=4, round_num=10, money=14, blind_key="bl_big", chips_needed=5000)
    st.vouchers = ["v_observatory"]
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=12, played_this_round=0
    )
    st.jokers = [
        make_joker("j_green_joker", index=1, ability={"mult": 12.0}),
        make_joker("j_square", index=2, ability={"extra": {"chips": 48.0}}),
        make_joker("j_constellation", index=3, ability={"x_mult": 1.6}),
        make_joker("j_hologram", index=4, ability={"x_mult": 1.75}),
    ]
    special_cards = [
        make_card("King", "Spades", index=1, sort_id=501, enhancement="m_steel", seal="Blue", edition="polychrome"),
        make_card("Ace", "Hearts", index=2, sort_id=502, enhancement="m_glass", seal="Red"),
    ]
    st.full_deck = special_cards + _std_deck(exclude_n=2)

    tbl = compute_blind_shadow_prices(st, V2SolverContext(n_sim_samples=8))
    # 1 base + all 15 perturbations (money +1/+3/+5/+10/-1, planet, tarot, spectral, mult, chips, xmult, dna, glass, trim, obs_planet)
    assert tbl.batch_size == 16
    assert tbl.dv_dollar_p1 > 0.0
    assert tbl.dv_dollar_p3 > tbl.dv_dollar_p1
    assert tbl.dv_dollar_p5 > tbl.dv_dollar_p3
    assert tbl.dv_dollar_p10 > tbl.dv_dollar_p5
    assert tbl.dv_dollar_m1 > 0.0
    assert tbl.dv_planet_p1 > 0.0
    assert tbl.dv_obs_planet_p1 > tbl.dv_planet_p1  # 1.5x Observatory > +1 level at Pair Lv.5!
    assert tbl.dv_mult_p1 > 0.0
    assert tbl.dv_chips_p10 > 0.0
    assert tbl.dv_xmult_p02 > 0.0
    assert tbl.dv_tarot_p1 > 0.0
    assert tbl.dv_spectral_p1 > 0.0
    assert tbl.dv_dna_clone_p1 > 0.0
    assert tbl.dv_glass_break > 0.0
    assert tbl.dv_deck_trim_m1 > 0.0

    # With j_glass owned (+0.75x on shatter!), glass break cost drops sharply (shattering scales Glass Joker!).
    st_gj = copy.deepcopy(st)
    st_gj.jokers = [
        make_joker("j_glass", index=1, ability={"x_mult": 1.75}),
        make_joker("j_joker", index=2, ability={"mult": 4.0}),
    ]
    tbl_gj = compute_blind_shadow_prices(st_gj, V2SolverContext(n_sim_samples=8))
    assert tbl_gj.dv_glass_break < tbl.dv_glass_break
    assert tbl_gj.dv_glass_break < 0.0  # Net beneficial to shatter Glass with j_glass!


@pytest.mark.parametrize(
    "joker_key,ability,field_name",
    [
        ("j_ride_the_bus", {"mult": 10.0}, "dv_mult_p1"),
        ("j_trousers", {"mult": 12.0}, "dv_mult_p1"),
        ("j_supernova", {}, "dv_mult_p1"),
        ("j_fortune_teller", {"mult": 6.0}, "dv_mult_p1"),
        ("j_wee", {"extra": {"chips": 64.0}}, "dv_chips_p10"),
        ("j_runner", {"extra": {"chips": 60.0}}, "dv_chips_p10"),
        ("j_hiker", {}, "dv_chips_p10"),
        ("j_obelisk", {"x_mult": 2.0}, "dv_xmult_p02"),
        ("j_vampire", {"x_mult": 1.8}, "dv_xmult_p02"),
        ("j_lucky_cat", {"x_mult": 1.75}, "dv_xmult_p02"),
        ("j_caino", {"caino_xmult": 2.0, "x_mult": 2.0}, "dv_xmult_p02"),
    ],
)
def test_shadow_prices_every_scaling_joker_family(
    joker_key: str,
    ability: dict[str, Any],
    field_name: str,
) -> None:
    st = _in_round_state(ante=3, round_num=8, money=15, blind_key="bl_big", chips_needed=2400)
    st.tarots_used = 6
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=10, played_this_round=0
    )
    st.jokers = [make_joker(joker_key, index=1, ability=dict(ability))]
    tbl = compute_blind_shadow_prices(st, V2SolverContext(n_sim_samples=8))
    assert getattr(tbl, field_name) > 0.0, f"{joker_key} expected positive {field_name}, got {getattr(tbl, field_name)}"


def test_shadow_prices_ante8_boss_zeros_all_future_weights() -> None:
    spy = _CountingFullModel()
    ctx = V2SolverContext(model=spy, n_sim_samples=8)
    st = _in_round_state(
        ante=8,
        round_num=24,
        money=15,
        blind_key="bl_final_vessel",
        blind_name="Violet Vessel",
        chips_needed=1200000,
        boss=True,
    )
    st.jokers = [make_joker("j_green_joker", index=1, ability={"mult": 25.0})]

    tbl = compute_blind_shadow_prices(st, ctx)
    assert tbl.is_terminal is True
    assert tbl.base_v == 1.0
    assert tbl.batch_size == 0
    assert len(spy.full_calls) == 0
    assert len(spy.fast_calls) == 0

    # expected_post_blind_value returns pure clear_p regardless of future resource deltas!
    v_term = expected_post_blind_value(tbl, 0.72, {"dollars": 25.0, "planet": 3.0, "xmult": 2.0, "tarot": 2.0})
    assert v_term == pytest.approx(0.72)

    weights = shadow_weights_for_hand_solver(tbl)
    assert set(weights.keys()) == set(_HAND_WEIGHT_KEYS)
    assert all(weights[k] == 0.0 for k in _HAND_WEIGHT_KEYS)


def test_expected_post_blind_value_and_hand_solver_weights_ranges() -> None:
    st = _in_round_state(ante=3, round_num=7, money=12, blind_key="bl_small", chips_needed=1600, deck="b_green")
    st.jokers = [
        make_joker("j_green_joker", index=1, ability={"mult": 10.0}),
        make_joker("j_square", index=2, ability={"extra": {"chips": 40.0}}),
        make_joker("j_constellation", index=3, ability={"x_mult": 1.6}),
    ]
    st.full_deck = [make_card("Ace", "Spades", index=1, sort_id=501, enhancement="m_glass")] + _std_deck(exclude_n=1)
    tbl = compute_blind_shadow_prices(st, V2SolverContext(n_sim_samples=8))

    v_base = expected_post_blind_value(tbl, 0.80)
    assert v_base == pytest.approx(0.80 * tbl.base_v)
    assert expected_post_blind_value(tbl, 0.90) > v_base
    assert expected_post_blind_value(tbl, 0.80, {"dollars": 5.0}) > v_base
    assert expected_post_blind_value(tbl, 0.80, {"hands_saved": 1.0}) > expected_post_blind_value(tbl, 0.80, {"dollars": 1.0})
    assert expected_post_blind_value(tbl, 0.80, {"blue_seal": 1.0}) > v_base
    assert expected_post_blind_value(tbl, 0.80, {"mult": 2.0, "chips": 8.0, "xmult": 0.2}) > v_base
    assert expected_post_blind_value(tbl, 0.80, {"glass_break": 1.0}) < v_base
    assert expected_post_blind_value(tbl, 0.80, {"dollars": -3.0}) < v_base

    w = shadow_weights_for_hand_solver(tbl)
    assert set(w.keys()) == set(_HAND_WEIGHT_KEYS)
    assert 0.001 <= w["end_w"] <= 0.04
    assert 0.0 < w["blue_seal_val"] <= 25.0
    assert 0.0 < w["gold_card_val"] <= 12.0
    assert 0.0 < w["purple_seal_val"] <= 18.0
    assert 0.0 < w["mult_val"] <= 15.0
    assert 0.0 < w["chips_val"] <= 3.0
    assert 0.0 < w["xmult_val"] <= 80.0
    assert -25.0 <= w["glass_break_cost"] <= 25.0 and w["glass_break_cost"] > 0.0
    assert -5.0 <= w["deck_trim_val"] <= 15.0 and w["deck_trim_val"] > 0.0


# ---------------------------------------------------------------------------
# 3. choose_verdant_leaf_sell_v4
# ---------------------------------------------------------------------------


def test_verdant_leaf_ante8_sells_weak_fodder_not_carry_or_eternal() -> None:
    st = _in_round_state(
        ante=8,
        round_num=24,
        money=10,
        blind_key="bl_final_leaf",
        blind_name="Verdant Leaf",
        chips_needed=400000,
        boss=True,
        hands_left=4,
        discards_left=2,
    )
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=20, played_this_round=0
    )
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, eternal=True, can_sell=False),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=3),
        make_joker("j_blueprint", index=3, sort_id=3, sell_cost=5),
        make_joker("j_joker", index=4, sort_id=4, sell_cost=1),
    ]
    hand = [
        make_card("King", "Spades", index=1, sort_id=1, enhancement="m_glass", debuff=True),
        make_card("King", "Hearts", index=2, sort_id=2, enhancement="m_glass", debuff=True),
        make_card("Queen", "Clubs", index=3, sort_id=3, debuff=True),
        make_card("Jack", "Diamonds", index=4, sort_id=4, debuff=True),
        make_card("10", "Spades", index=5, sort_id=5, debuff=True),
        make_card("9", "Hearts", index=6, sort_id=6, debuff=True),
        make_card("8", "Clubs", index=7, sort_id=7, debuff=True),
        make_card("7", "Diamonds", index=8, sort_id=8, debuff=True),
    ]
    rem = _std_deck(exclude_n=8)
    for c in rem:
        c.debuff = True
    st.hand = hand
    st.remaining_deck = list(rem)
    st.full_deck = list(hand) + list(rem)

    sell_idx = choose_verdant_leaf_sell_v4(st, V2SolverContext(n_sim_samples=16))
    assert sell_idx == 4  # Sells weak j_joker (slot 4), keeps Eternal Photo + Chad + Blueprint!


def test_verdant_leaf_already_clears_without_selling_returns_none() -> None:
    st = _in_round_state(
        ante=8,
        round_num=24,
        money=20,
        blind_key="bl_final_leaf",
        blind_name="Verdant Leaf",
        chips_needed=400000,
        boss=True,
        hands_left=4,
    )
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=12, chips=175, mult=13, l_chips=15, l_mult=1, played=30, played_this_round=0
    )
    # Pure joker scoring ignores debuffed cards completely -> already clears 100%!
    st.jokers = [
        make_joker("j_stuntman", index=1, sort_id=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_green_joker", index=2, sort_id=2, ability={"mult": 60.0}),
        make_joker("j_hologram", index=3, sort_id=3, ability={"x_mult": 5.0}),
        make_joker("j_constellation", index=4, sort_id=4, ability={"x_mult": 4.0}),
    ]
    hand = [make_card(r, "Spades", index=i, sort_id=i, debuff=True) for i, r in enumerate(["Ace", "Ace", "King", "Queen", "10", "9", "8", "7"], 1)]
    rem = _std_deck(exclude_n=8)
    for c in rem:
        c.debuff = True
    st.hand = hand
    st.remaining_deck = list(rem)
    st.full_deck = list(hand) + list(rem)

    assert choose_verdant_leaf_sell_v4(st, V2SolverContext(n_sim_samples=16)) is None


def test_verdant_leaf_non_terminal_optimizes_p_times_v_cond_and_swashbuckler_campfire() -> None:
    # Non-terminal Ante 6 Verdant Leaf (already above $25 interest cap at money=35):
    # Both j_egg ($18 sell -> powers Swashbuckler +18 Mult + Temperance!) and j_joker ($1 sell) disable Verdant Leaf;
    # Bellman p_next * V_cond MUST sell weak j_joker (slot 6), keeping Swashbuckler+Egg synergy & Blueprint!
    st = _in_round_state(
        ante=6,
        round_num=18,
        money=35,
        blind_key="bl_final_leaf",
        blind_name="Verdant Leaf",
        chips_needed=85000,
        boss=True,
        hands_left=4,
    )
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=14, played_this_round=0
    )
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, eternal=True, can_sell=False),
        make_joker("j_hanging_chad", index=2, sort_id=2, eternal=True, can_sell=False),
        make_joker("j_swashbuckler", index=3, sort_id=3, eternal=True, can_sell=False, ability={"mult": 22.0}),
        make_joker("j_campfire", index=4, sort_id=4, eternal=True, can_sell=False, ability={"x_mult": 2.0}),
        make_joker("j_blueprint", index=5, sort_id=5, sell_cost=5),
        make_joker("j_joker", index=6, sort_id=6, sell_cost=1),
    ]
    hand = [
        make_card("King", "Spades", index=1, sort_id=1, enhancement="m_glass", debuff=True),
        make_card("King", "Hearts", index=2, sort_id=2, debuff=True),
        make_card("Queen", "Clubs", index=3, sort_id=3, debuff=True),
        make_card("Jack", "Diamonds", index=4, sort_id=4, debuff=True),
        make_card("10", "Spades", index=5, sort_id=5, debuff=True),
        make_card("9", "Hearts", index=6, sort_id=6, debuff=True),
        make_card("8", "Clubs", index=7, sort_id=7, debuff=True),
        make_card("7", "Diamonds", index=8, sort_id=8, debuff=True),
    ]
    rem = _std_deck(exclude_n=8)
    for c in rem:
        c.debuff = True
    st.hand = hand
    st.remaining_deck = list(rem)
    st.full_deck = list(hand) + list(rem)

    sell_idx = choose_verdant_leaf_sell_v4(st, V2SolverContext(n_sim_samples=16))
    assert sell_idx == 6  # Keeps j_egg (Swashbuckler +18 Mult + Campfire +0.25x), sells j_joker!


# ---------------------------------------------------------------------------
# 4. choose_luchador_sell_v4
# ---------------------------------------------------------------------------


def test_luchador_sell_v4_needle_vessel_heart_credit_card_and_harmless_keep() -> None:
    ctx = V2SolverContext(n_sim_samples=16)

    # A. The Needle (hands_left=1, needs 3 hands -> apply_luchador_sell_v4 restores 4 hands!)
    st_needle = _in_round_state(
        ante=5,
        round_num=15,
        money=10,
        blind_key="bl_needle",
        blind_name="The Needle",
        chips_needed=35000,
        boss=True,
        hands_left=1,
    )
    st_needle.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=12, played_this_round=0
    )
    st_needle.jokers = [
        make_joker("j_green_joker", index=1, sort_id=1, ability={"mult": 24.0}),
        make_joker("j_hologram", index=2, sort_id=2, ability={"x_mult": 2.5}),
        make_joker("j_luchador", index=3, sort_id=3, sell_cost=2),
    ]
    st_needle.hand = [make_card(r, "Spades", index=i, sort_id=i) for i, r in enumerate(["Ace", "Ace", "King", "Queen", "10", "9", "8", "7"], 1)]
    st_needle.remaining_deck = _std_deck(exclude_n=8)
    st_needle.full_deck = list(st_needle.hand) + list(st_needle.remaining_deck)
    assert choose_luchador_sell_v4(st_needle, ctx) == 3

    # B. Violet Vessel (Ante 8 6x -> reduced to 2x by apply_luchador_sell_v4!)
    st_ves = copy.deepcopy(st_needle)
    st_ves.ante = 8
    st_ves.round = 24
    st_ves.hands_left = 4
    st_ves.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True)
    st_ves.blind_choices["Boss"] = {"state": "Current", "key": "bl_final_vessel", "chips_needed": 1200000}
    st_ves.jokers = [
        make_joker("j_stuntman", index=1, sort_id=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_green_joker", index=2, sort_id=2, ability={"mult": 40.0}),
        make_joker("j_hologram", index=3, sort_id=3, ability={"x_mult": 4.0}),
        make_joker("j_luchador", index=4, sort_id=4, sell_cost=2),
    ]
    assert choose_luchador_sell_v4(st_ves, ctx) == 4

    # C. Crimson Heart (debuffs main x4 carry -> apply_luchador_sell_v4 un-debuffs it!)
    st_heart = copy.deepcopy(st_ves)
    st_heart.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=400000, mult=2.0, boss=True)
    st_heart.blind_choices["Boss"] = {"state": "Current", "key": "bl_final_heart", "chips_needed": 400000}
    st_heart.jokers[2].debuff = True  # j_hologram x4 debuffed by Crimson Heart!
    assert choose_luchador_sell_v4(st_heart, ctx) == 4

    # C2. Crimson Heart debuffing Luchador ITSELF -> cannot disable Boss!
    st_heart_luch_deb = copy.deepcopy(st_heart)
    st_heart_luch_deb.jokers[2].debuff = False
    st_heart_luch_deb.jokers[3].debuff = True
    assert choose_luchador_sell_v4(st_heart_luch_deb, ctx) is None

    # D. Credit Card negative cash on The Wall (no 0-clamping, sells Luchador cleanly!)
    st_cc = copy.deepcopy(st_needle)
    st_cc.money = -15
    st_cc.bankrupt_at = -20
    st_cc.hands_left = 4
    st_cc.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=120000, mult=4.0, boss=True)
    st_cc.blind_choices["Boss"] = {"state": "Current", "key": "bl_wall", "chips_needed": 120000}
    st_cc.jokers.append(make_joker("j_credit_card", index=4, sort_id=4, sell_cost=1))
    assert choose_luchador_sell_v4(st_cc, ctx) == 3

    # E. Harmless early Boss (Ante 3 The Club with all-Hearts Flush already clearing 100%) -> KEEPS Luchador!
    st_easy = _in_round_state(
        ante=3,
        round_num=9,
        money=18,
        blind_key="bl_club",
        blind_name="The Club",
        chips_needed=5600,
        boss=True,
        hands_left=4,
    )
    st_easy.jokers = [
        make_joker("j_stuntman", index=1, sort_id=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_green_joker", index=2, sort_id=2, ability={"mult": 35.0}),
        make_joker("j_luchador", index=3, sort_id=3, sell_cost=2),
    ]
    st_easy.hand = [make_card(r, "Hearts", index=i, sort_id=i) for i, r in enumerate(["Ace", "King", "Queen", "Jack", "10", "9", "8", "7"], 1)]
    st_easy.remaining_deck = [make_card(r, "Hearts", index=20 + i, sort_id=20 + i) for i, r in enumerate(["Ace", "King", "Queen", "Jack", "10", "9", "8", "7", "6", "5", "4", "3", "2"], 1)] * 2
    st_easy.full_deck = list(st_easy.hand) + list(st_easy.remaining_deck)
    assert choose_luchador_sell_v4(st_easy, ctx) is None


def test_luchador_sell_v4_amber_acorn_known_vs_ambiguous_assignments() -> None:
    ctx = V2SolverContext(n_sim_samples=16)
    st = _in_round_state(
        ante=8,
        round_num=24,
        money=12,
        blind_key="bl_final_acorn",
        blind_name="Amber Acorn",
        chips_needed=340000,
        boss=True,
        hands_left=4,
    )
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=14, played_this_round=0
    )
    # 3 indistinguishable hidden jokers (same sell_cost=4) + uniquely identifiable Luchador (sell_cost=2) in slot 2:
    # keeping leaves {Hologram, Green, Blueprint} randomly shuffled; selling Luchador unhides & unlocks optimal order!
    j_h = make_joker("j_hologram", index=1, sort_id=1, sell_cost=4, ability={"x_mult": 4.0})
    j_l = make_joker("j_luchador", index=2, sort_id=2, sell_cost=2)
    j_g = make_joker("j_green_joker", index=3, sort_id=3, sell_cost=4, ability={"mult": 50.0})
    j_bp = make_joker("j_blueprint", index=4, sort_id=4, sell_cost=4)
    for jx in (j_h, j_l, j_g, j_bp):
        jx.hidden = True
    st.jokers = [j_h, j_l, j_g, j_bp]
    st.hand = [make_card(r, "Spades", index=i, sort_id=i) for i, r in enumerate(["Ace", "Ace", "King", "Queen", "10", "9", "8", "7"], 1)]
    st.remaining_deck = _std_deck(exclude_n=8)
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    # Known slot 2 == Luchador across ALL consistent assignments -> sells slot 2!
    def _vis(j: JokerCard) -> JokerCard:
        c = copy.copy(j)
        c.hidden = False
        return c

    st.acorn_assignments = [
        [_vis(j_h), _vis(j_l), _vis(j_g), _vis(j_bp)],
        [_vis(j_g), _vis(j_l), _vis(j_h), _vis(j_bp)],
    ]
    assert choose_luchador_sell_v4(st, ctx) == 2

    # Ambiguous slot for Luchador (could be slot 1 or slot 2) -> MUST NOT guess!
    st_amb = copy.deepcopy(st)
    st_amb.acorn_assignments = [
        [_vis(j_h), _vis(j_l), _vis(j_g), _vis(j_bp)],
        [_vis(j_l), _vis(j_h), _vis(j_g), _vis(j_bp)],
    ]
    assert choose_luchador_sell_v4(st_amb, ctx) is None


# ---------------------------------------------------------------------------
# 5. decide_in_round_consumable_v4
# ---------------------------------------------------------------------------


def test_in_round_observatory_protection_and_lethal_and_blue_unblock() -> None:
    ctx = V2SolverContext(n_sim_samples=16)

    # A. Standard hold: v_observatory + c_mercury (Pair Lv.6, open slot) -> MUST protect (return None)!
    st_hold = _in_round_state(ante=4, round_num=10, money=15, blind_key="bl_big", chips_needed=6000, hands_left=4)
    st_hold.vouchers = ["v_observatory"]
    st_hold.consumable_slots = 2
    st_hold.consumables = [_cons("c_mercury", index=1)]
    st_hold.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=15, played_this_round=0
    )
    st_hold.jokers = [
        make_joker("j_green_joker", index=1, ability={"mult": 12.0}),
        make_joker("j_square", index=2, ability={"extra": {"chips": 40.0}}),
    ]
    st_hold.hand = [make_card(r, "Spades", index=i, sort_id=i) for i, r in enumerate(["Ace", "Ace", "King", "Queen", "10", "9", "8", "7"], 1)]
    st_hold.remaining_deck = _std_deck(exclude_n=8)
    st_hold.full_deck = list(st_hold.hand) + list(st_hold.remaining_deck)
    assert decide_in_round_consumable_v4(st_hold, ctx) is None

    # B. Immediate lethal flip exception: Lv.1 High Card (5x1 * 1.5 = 7.5 vs Lv.2 15x2 = 30!) on last hand!
    st_leth = _in_round_state(ante=1, round_num=1, money=4, blind_key="bl_small", chips_needed=65, hands_left=1, discards_left=0)
    st_leth.vouchers = ["v_observatory"]
    st_leth.consumable_slots = 2
    st_leth.consumables = [_cons("c_pluto", index=1)]
    st_leth.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=5, played_this_round=0
    )
    st_leth.jokers = [make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 0}})]
    # All distinct ranks, mixed suits -> best hand is High Card Ace (base 11 chips):
    #   With Observatory held: (5 + 11) * (1 * 1.5) = 24 < 65!
    #   Consuming c_pluto (Lv.2 High Card): (15 + 11) * 2 = 52; let's set target=50 so it flips exact lethal!
    st_leth.blind.chips_needed = 50
    st_leth.blind_choices["Small"]["chips_needed"] = 50
    st_leth.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Queen", "Hearts", index=2, sort_id=2),
        make_card("10", "Clubs", index=3, sort_id=3),
        make_card("8", "Diamonds", index=4, sort_id=4),
        make_card("6", "Spades", index=5, sort_id=5),
        make_card("4", "Hearts", index=6, sort_id=6),
        make_card("2", "Clubs", index=7, sort_id=7),
    ]
    st_leth.remaining_deck = _std_deck(exclude_n=7)
    st_leth.full_deck = list(st_leth.hand) + list(st_leth.remaining_deck)
    act_leth = decide_in_round_consumable_v4(st_leth, ctx)
    assert act_leth is not None and act_leth.action == "use" and act_leth.index == 1

    # C. Blue Seal slot-unblock with Observatory: 2/2 [c_mercury, c_mercury], Pair lethal even with 1x c_mercury!
    st_bu = copy.deepcopy(st_hold)
    st_bu.blind.chips_needed = 1200  # Easily 1-shot lethal even after consuming 1 c_mercury!
    st_bu.blind_choices["Big"]["chips_needed"] = 1200
    st_bu.consumables = [_cons("c_mercury", index=1), _cons("c_mercury", index=2)]
    st_bu.hand[7].seal = "Blue"  # Held Blue Seal card (7 of Diamonds, not played in Ace Pair)
    act_bu = decide_in_round_consumable_v4(st_bu, ctx)
    assert act_bu is not None and act_bu.action == "use"

    # D. Blue Seal slot-unblock blocked if consuming c_mercury breaks lethal!
    st_bu_noleth = copy.deepcopy(st_bu)
    imm_with2 = best_hand_imm_score(st_bu_noleth)[0]
    # Set target between 1-mercury score and 2-mercury score so losing 1.5x breaks lethal!
    st_bu_noleth.blind.chips_needed = int(imm_with2 * 0.90)
    st_bu_noleth.blind_choices["Big"]["chips_needed"] = int(imm_with2 * 0.90)
    assert decide_in_round_consumable_v4(st_bu_noleth, ctx) is None


def test_in_round_immolate_sigil_ouija_judgement_v4_branches() -> None:
    ctx = V2SolverContext(n_sim_samples=16)

    # A1. c_immolate on healthy blind with low money ($5 -> $25 interest cap!) -> USES c_immolate!
    st_imm_ok = _in_round_state(ante=2, round_num=5, money=5, blind_key="bl_big", chips_needed=1200, hands_left=4)
    st_imm_ok.consumables = [_cons("c_immolate", index=1)]
    st_imm_ok.jokers = [
        make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_joker", index=2, ability={"mult": 4.0}),
    ]
    st_imm_ok.hand = [make_card(r, s, index=i, sort_id=i) for i, (r, s) in enumerate([
        ("Ace", "Spades"), ("Ace", "Hearts"), ("King", "Clubs"), ("9", "Diamonds"),
        ("7", "Spades"), ("5", "Hearts"), ("3", "Clubs"), ("2", "Diamonds"),
    ], 1)]
    st_imm_ok.remaining_deck = _std_deck(exclude_n=8)
    st_imm_ok.full_deck = list(st_imm_ok.hand) + list(st_imm_ok.remaining_deck)
    act_imm = decide_in_round_consumable_v4(st_imm_ok, ctx)
    assert act_imm is not None and act_imm.action == "use" and act_imm.index == 1

    # A2. c_immolate on last hand needing 5-card Flush (destroying 5 cards leaves 3 cards -> impossible Flush!) -> REFUSES!
    st_imm_die = _in_round_state(ante=3, round_num=8, money=10, blind_key="bl_big", chips_needed=600, hands_left=1, discards_left=0)
    st_imm_die.consumables = [_cons("c_immolate", index=1)]
    st_imm_die.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=8, played_this_round=0
    )
    st_imm_die.jokers = [make_joker("j_tribe", index=1, ability={"x_mult": 2.0})]
    st_imm_die.hand = [
        make_card("Ace", "Hearts", index=1, sort_id=1),
        make_card("King", "Hearts", index=2, sort_id=2),
        make_card("Queen", "Hearts", index=3, sort_id=3),
        make_card("Jack", "Hearts", index=4, sort_id=4),
        make_card("10", "Hearts", index=5, sort_id=5),
        make_card("2", "Clubs", index=6, sort_id=6),
        make_card("3", "Spades", index=7, sort_id=7),
        make_card("4", "Diamonds", index=8, sort_id=8),
    ]
    st_imm_die.remaining_deck = _std_deck(exclude_n=8)
    st_imm_die.full_deck = list(st_imm_die.hand) + list(st_imm_die.remaining_deck)
    assert decide_in_round_consumable_v4(st_imm_die, ctx) is None

    # A3. c_immolate guard when len(hand) <= 5 -> illegal!
    st_imm5 = copy.deepcopy(st_imm_ok)
    st_imm5.hand = st_imm5.hand[:5]
    assert decide_in_round_consumable_v4(st_imm5, ctx) is None

    # B. c_sigil on desperate last-hand Flush build with mixed suits -> 4 uniform branches guarantee Flush -> USES!
    st_sig = _in_round_state(ante=3, round_num=8, money=12, blind_key="bl_big", chips_needed=1200, hands_left=1, discards_left=0)
    st_sig.consumables = [_cons("c_sigil", index=1)]
    st_sig.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=10, played_this_round=0
    )
    st_sig.jokers = [make_joker("j_tribe", index=1, ability={"x_mult": 2.0})]
    st_sig.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("King", "Hearts", index=2, sort_id=2),
        make_card("Queen", "Clubs", index=3, sort_id=3),
        make_card("10", "Diamonds", index=4, sort_id=4),
        make_card("8", "Spades", index=5, sort_id=5),
        make_card("6", "Hearts", index=6, sort_id=6),
        make_card("4", "Clubs", index=7, sort_id=7),
        make_card("2", "Diamonds", index=8, sort_id=8),
    ]
    st_sig.remaining_deck = _std_deck(exclude_n=8)
    st_sig.full_deck = list(st_sig.hand) + list(st_sig.remaining_deck)
    act_sig = decide_in_round_consumable_v4(st_sig, ctx)
    assert act_sig is not None and act_sig.action == "use" and act_sig.index == 1

    # C. c_ouija on safe Flush build -> refuses permanent -1 hand_size!
    st_oui_safe = copy.deepcopy(st_imm_ok)
    st_oui_safe.consumables = [_cons("c_ouija", index=1)]
    assert decide_in_round_consumable_v4(st_oui_safe, ctx) is None

    # C2. c_ouija on desperate last hand (all distinct ranks -> 13 uniform branches give 5-of-a-kind!) -> USES!
    st_oui_save = _in_round_state(ante=2, round_num=5, money=10, blind_key="bl_big", chips_needed=1100, hands_left=1, discards_left=0)
    st_oui_save.consumables = [_cons("c_ouija", index=1)]
    st_oui_save.jokers = [make_joker("j_family", index=1, ability={"x_mult": 4.0})]
    st_oui_save.hand = list(st_sig.hand)
    st_oui_save.remaining_deck = _std_deck(exclude_n=8)
    st_oui_save.full_deck = list(st_oui_save.hand) + list(st_oui_save.remaining_deck)
    act_oui = decide_in_round_consumable_v4(st_oui_save, ctx)
    assert act_oui is not None and act_oui.action == "use" and act_oui.index == 1

    # D1. c_judgement on early 1-joker build (4 empty slots!) -> 20-sample stratified eval USES!
    st_judg = _in_round_state(ante=2, round_num=4, money=10, blind_key="bl_small", chips_needed=800, hands_left=4)
    st_judg.joker_slots = 5
    st_judg.jokers = [make_joker("j_joker", index=1, ability={"mult": 4.0})]
    st_judg.consumables = [_cons("c_judgement", index=1)]
    st_judg.hand = list(st_imm_ok.hand)
    st_judg.remaining_deck = _std_deck(exclude_n=8)
    st_judg.full_deck = list(st_judg.hand) + list(st_judg.remaining_deck)
    act_judg = decide_in_round_consumable_v4(st_judg, ctx)
    assert act_judg is not None and act_judg.action == "use" and act_judg.index == 1

    # D2. c_judgement on j_stencil build with 2/5 jokers -> adding random common drops Stencil xMult -> REFUSES!
    st_sten = _in_round_state(ante=5, round_num=14, money=25, blind_key="bl_big", chips_needed=35000, hands_left=4)
    st_sten.joker_slots = 5
    st_sten.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=18, played_this_round=0
    )
    st_sten.jokers = [
        make_joker("j_stencil", index=1, ability={"x_mult": 5.0}),
        make_joker("j_stencil", index=2, ability={"x_mult": 5.0}),
    ]
    st_sten.consumables = [_cons("c_judgement", index=1)]
    st_sten.hand = list(st_imm_ok.hand)
    st_sten.remaining_deck = _std_deck(exclude_n=8)
    st_sten.full_deck = list(st_sten.hand) + list(st_sten.remaining_deck)
    assert decide_in_round_consumable_v4(st_sten, ctx) is None


def test_in_round_acrobat_wait_justice_keep_vs_empress_pop_and_ox_protection() -> None:
    ctx = V2SolverContext(n_sim_samples=16)

    # A. Acrobat final-hand wait: hands_left=2 with c_justice (non-lethal) -> WAITS! hands_left=1 -> USES!
    st_acr = _in_round_state(ante=4, round_num=11, money=15, blind_key="bl_big", chips_needed=12000, hands_left=2, discards_left=0)
    st_acr.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, played_this_round=0
    )
    st_acr.jokers = [
        make_joker("j_acrobat", index=1, ability={"extra": 3.0}),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_joker", index=3, ability={"mult": 4.0}),
    ]
    st_acr.consumables = [_cons("c_justice", index=1)]
    st_acr.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("10", "Clubs", index=3, sort_id=3),
        make_card("9", "Diamonds", index=4, sort_id=4),
        make_card("7", "Spades", index=5, sort_id=5),
        make_card("5", "Hearts", index=6, sort_id=6),
        make_card("4", "Clubs", index=7, sort_id=7),
        make_card("2", "Diamonds", index=8, sort_id=8),
    ]
    st_acr.remaining_deck = _std_deck(exclude_n=8)
    st_acr.full_deck = list(st_acr.hand) + list(st_acr.remaining_deck)
    assert decide_in_round_consumable_v4(st_acr, ctx) is None

    # On final hand (hands_left == 1), Acrobat 3x fires + c_justice Glass flips lethal -> USES!
    st_acr_fin = copy.deepcopy(st_acr)
    st_acr_fin.hands_left = 1
    st_acr_fin.blind.chips_needed = 4500
    st_acr_fin.blind_choices["Big"]["chips_needed"] = 4500
    act_fin = decide_in_round_consumable_v4(st_acr_fin, ctx)
    assert act_fin is not None and act_fin.action == "use" and act_fin.index == 1

    # B. c_justice keep-baseline vs permanent deck upgrade (c_empress pop_i baseline) on easy Small Blind:
    st_easy = _in_round_state(ante=2, round_num=4, money=15, blind_key="bl_small", chips_needed=600, hands_left=4, discards_left=0)
    st_easy.jokers = [
        make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_green_joker", index=2, ability={"mult": 12.0}),
    ]
    st_easy.hand = list(st_acr.hand)
    st_easy.remaining_deck = []
    st_easy.full_deck = list(st_easy.hand)
    # Holding c_justice on trivial blind -> KEEP for harder boss (keep=True baseline)!
    st_easy.consumables = [_cons("c_justice", index=1)]
    assert decide_in_round_consumable_v4(st_easy, ctx) is None
    # Holding permanent upgrade c_empress with no better cards left in deck -> USES (pop_i baseline)!
    st_easy_emp = copy.deepcopy(st_easy)
    st_easy_emp.consumables = [_cons("c_empress", index=1)]
    act_emp = decide_in_round_consumable_v4(st_easy_emp, ctx)
    assert act_emp is not None and act_emp.action == "use" and act_emp.index == 1

    # C. The Ox cash-wipe protection: NEVER pops c_hermit/c_temperance/c_immolate on bl_ox unless lethal flip!
    st_ox = _in_round_state(
        ante=6,
        round_num=18,
        money=18,
        blind_key="bl_ox",
        blind_name="The Ox",
        chips_needed=40000,
        boss=True,
        hands_left=4,
    )
    st_ox.jokers = [
        make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}, sell_cost=4),
        make_joker("j_hologram", index=2, ability={"x_mult": 4.0}, sell_cost=4),
        make_joker("j_green_joker", index=3, ability={"mult": 30.0}, sell_cost=4),
    ]
    st_ox.hand = list(st_acr.hand)
    st_ox.remaining_deck = _std_deck(exclude_n=8)
    st_ox.full_deck = list(st_ox.hand) + list(st_ox.remaining_deck)
    for cash_key in ("c_hermit", "c_temperance", "c_immolate"):
        st_ox_c = copy.deepcopy(st_ox)
        st_ox_c.consumables = [_cons(cash_key, index=1)]
        assert decide_in_round_consumable_v4(st_ox_c, ctx) is None, f"Must hold {cash_key} on bl_ox"

    # C2. The Ox exception: with j_bull on last hand where c_hermit flips immediate lethal -> USES c_hermit!
    st_ox_bull = _in_round_state(
        ante=6,
        round_num=18,
        money=20,
        blind_key="bl_ox",
        blind_name="The Ox",
        chips_needed=1500,
        boss=True,
        hands_left=1,
        discards_left=0,
    )
    st_ox_bull.jokers = [
        make_joker("j_bull", index=1, ability={"extra": 2}),
        make_joker("j_green_joker", index=2, ability={"mult": 18.0}),
    ]
    st_ox_bull.consumables = [_cons("c_hermit", index=1)]
    st_ox_bull.hand = list(st_acr.hand)
    st_ox_bull.remaining_deck = _std_deck(exclude_n=8)
    st_ox_bull.full_deck = list(st_ox_bull.hand) + list(st_ox_bull.remaining_deck)
    imm_b = best_hand_imm_score(st_ox_bull)[0]
    st_ox_bull.blind.chips_needed = int(imm_b * 1.15)  # +$20 -> +40 chips on Bull flips lethal!
    st_ox_bull.blind_choices["Boss"]["chips_needed"] = st_ox_bull.blind.chips_needed
    act_ox_bull = decide_in_round_consumable_v4(st_ox_bull, ctx)
    assert act_ox_bull is not None and act_ox_bull.action == "use" and act_ox_bull.index == 1


def test_in_round_slot_unblock_blue_sixth_vagabond_with_shadow_prices() -> None:
    ctx = V2SolverContext(n_sim_samples=16)

    # A. Blue Seal slot unblock: full 2/2 slots holding off-hand Planet c_neptune + c_justice, lethal Pair + Blue Seal in hand!
    st_blue = _in_round_state(ante=3, round_num=8, money=15, blind_key="bl_big", chips_needed=1200, hands_left=4)
    st_blue.consumable_slots = 2
    st_blue.consumables = [_cons("c_neptune", index=1, sell_cost=1), _cons("c_justice", index=2, sell_cost=1)]
    st_blue.jokers = [
        make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_green_joker", index=2, ability={"mult": 15.0}),
    ]
    st_blue.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("King", "Clubs", index=3, sort_id=3),
        make_card("10", "Diamonds", index=4, sort_id=4),
        make_card("8", "Spades", index=5, sort_id=5),
        make_card("6", "Hearts", index=6, sort_id=6),
        make_card("4", "Clubs", index=7, sort_id=7),
        make_card("2", "Diamonds", index=8, sort_id=8, seal="Blue"),
    ]
    st_blue.remaining_deck = _std_deck(exclude_n=8)
    st_blue.full_deck = list(st_blue.hand) + list(st_blue.remaining_deck)
    act_blue = decide_in_round_consumable_v4(st_blue, ctx)
    assert act_blue is not None and act_blue.index == 1  # Unblocks slot 1 (c_neptune), preserving c_justice!

    # B. Sixth Sense slot unblock: full 2/2 slots, hands_played==0, a 6 in hand, holding useless c_neptune + c_mars!
    st_sixth = copy.deepcopy(st_blue)
    st_sixth.hand[7].seal = None  # Remove Blue Seal so ONLY Sixth Sense drives unblock
    st_sixth.blind.chips_needed = 8000  # Not 1-shot lethal yet
    st_sixth.blind_choices["Big"]["chips_needed"] = 8000
    st_sixth.jokers.append(make_joker("j_sixth_sense", index=3))
    st_sixth.consumables = [_cons("c_neptune", index=1, sell_cost=1), _cons("c_mars", index=2, sell_cost=1)]
    act_sixth = decide_in_round_consumable_v4(st_sixth, ctx)
    assert act_sixth is not None and act_sixth.index in (1, 2)

    # C. Vagabond money==4 physics: selling a $1 consumable pushes money to $5 (> $4, breaks Vagabond!),
    #    whereas USING c_neptune keeps money at $4 (<= $4) and triggers Vagabond!
    st_vag = copy.deepcopy(st_sixth)
    st_vag.money = 4
    st_vag.jokers[-1] = make_joker("j_vagabond", index=3)
    st_vag.consumables = [_cons("c_neptune", index=1, sell_cost=1), _cons("c_justice", index=2, sell_cost=1)]
    act_vag = decide_in_round_consumable_v4(st_vag, ctx)
    assert act_vag is not None and act_vag.action == "use" and act_vag.index == 1

    # D. Purple Seal unblock on an all-Steel hand (c_empress preview would destroy Steel -> ShadowPriceTable drives unblock!)
    st_purp = copy.deepcopy(st_sixth)
    st_purp.discards_left = 1
    st_purp.jokers = st_purp.jokers[:2]  # No Sixth Sense, only Purple Seal!
    for c in st_purp.hand:
        c.enhancement = "m_steel"
    st_purp.hand[0].seal = "Purple"
    st_purp.consumables = [_cons("c_neptune", index=1, sell_cost=1), _cons("c_justice", index=2, sell_cost=1)]
    act_purp = decide_in_round_consumable_v4(st_purp, ctx)
    assert act_purp is not None and act_purp.index == 1


def test_in_round_dusk_wait_and_luchador_water_manacle_and_misc_guards() -> None:
    from types import SimpleNamespace

    ctx = V2SolverContext(n_sim_samples=16)

    # A. j_dusk final-hand wait: hands_left=2 waits, hands_left=1 uses c_justice!
    st_dusk = _in_round_state(ante=4, round_num=11, money=15, blind_key="bl_big", chips_needed=6000, hands_left=2, discards_left=0)
    st_dusk.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, played_this_round=0
    )
    st_dusk.jokers = [
        make_joker("j_dusk", index=1),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_joker", index=3, ability={"mult": 4.0}),
    ]
    st_dusk.consumables = [_cons("c_justice", index=1)]
    st_dusk.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("10", "Clubs", index=3, sort_id=3),
        make_card("9", "Diamonds", index=4, sort_id=4),
        make_card("7", "Spades", index=5, sort_id=5),
        make_card("5", "Hearts", index=6, sort_id=6),
        make_card("4", "Clubs", index=7, sort_id=7),
        make_card("2", "Diamonds", index=8, sort_id=8),
    ]
    st_dusk.remaining_deck = _std_deck(exclude_n=8)
    st_dusk.full_deck = list(st_dusk.hand) + list(st_dusk.remaining_deck)
    assert decide_in_round_consumable_v4(st_dusk, ctx) is None

    st_dusk_fin = copy.deepcopy(st_dusk)
    st_dusk_fin.hands_left = 1
    st_dusk_fin.blind.chips_needed = 3000
    st_dusk_fin.blind_choices["Big"]["chips_needed"] = 3000
    act_df = decide_in_round_consumable_v4(st_dusk_fin, ctx)
    assert act_df is not None and act_df.action == "use" and act_df.index == 1

    # B. Luchador on The Water (discards_left=0 -> restored to base_discards!) with Straight/Flush build
    st_water = _in_round_state(
        ante=8,
        round_num=24,
        money=12,
        blind_key="bl_water",
        blind_name="The Water",
        chips_needed=120000,
        boss=True,
        hands_left=4,
        discards_left=0,
    )
    st_water.base_discards = 3
    st_water.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=9, chips=155, mult=20, l_chips=15, l_mult=2, played=20, played_this_round=0
    )
    st_water.jokers = [
        make_joker("j_tribe", index=1, sort_id=1, ability={"x_mult": 2.0}),
        make_joker("j_banner", index=2, sort_id=2, ability={"extra": 30}),  # 0 chips at 0 discards, +90 chips at 3 discards!
        make_joker("j_hologram", index=3, sort_id=3, ability={"x_mult": 3.5}),
        make_joker("j_luchador", index=4, sort_id=4, sell_cost=2),
    ]
    st_water.hand = [make_card(r, s, index=i, sort_id=i) for i, (r, s) in enumerate([
        ("Ace", "Spades"), ("King", "Hearts"), ("Queen", "Clubs"), ("Jack", "Diamonds"),
        ("9", "Spades"), ("7", "Hearts"), ("5", "Clubs"), ("3", "Diamonds"),
    ], 1)]
    st_water.remaining_deck = _std_deck(exclude_n=8)
    st_water.full_deck = list(st_water.hand) + list(st_water.remaining_deck)
    assert choose_luchador_sell_v4(st_water, ctx) == 4

    # C. Luchador on The Manacle (hand_size=6 -> restored to 7!) with Baron Kings + Campfire build
    st_man = _in_round_state(
        ante=8,
        round_num=24,
        money=15,
        blind_key="bl_manacle",
        blind_name="The Manacle",
        chips_needed=350000,
        boss=True,
        hands_left=4,
        discards_left=2,
        hand_size=6,
    )
    st_man.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=10, chips=95, mult=10, l_chips=10, l_mult=1, played=20, played_this_round=0
    )
    st_man.jokers = [
        make_joker("j_baron", index=1, sort_id=1, ability={"extra": 1.5}),
        make_joker("j_mime", index=2, sort_id=2),
        make_joker("j_campfire", index=3, sort_id=3, ability={"x_mult": 1.5}),
        make_joker("j_luchador", index=4, sort_id=4, sell_cost=2),
    ]
    kings = [make_card("King", SUITS[i % 4], index=i + 1, sort_id=i + 1) for i in range(20)]
    non_kings = _std_deck(exclude_n=20)
    st_man.hand = kings[:2] + non_kings[:4]
    st_man.remaining_deck = kings[2:] + non_kings[4:]
    st_man.full_deck = list(st_man.hand) + list(st_man.remaining_deck)
    assert choose_luchador_sell_v4(st_man, ctx) == 4

    # D. Verdant Leaf guards: j_chicot disables Verdant Leaf -> None; all-Eternal -> None
    st_leaf = _in_round_state(ante=8, round_num=24, money=10, blind_key="bl_final_leaf", blind_name="Verdant Leaf", chips_needed=400000, boss=True)
    st_leaf.jokers = [make_joker("j_joker", index=1, eternal=True, can_sell=False)]
    assert choose_verdant_leaf_sell_v4(st_leaf, ctx) is None
    st_leaf_ch = copy.deepcopy(st_leaf)
    st_leaf_ch.jokers = [make_joker("j_chicot", index=1), make_joker("j_joker", index=2)]
    assert choose_verdant_leaf_sell_v4(st_leaf_ch, ctx) is None

    # E. Shadow prices with ctx=None, minimal duck-typed ctx, Madness on Small Blind, and Plasma deck
    st_pl = _in_round_state(ante=3, round_num=7, money=14, blind_key="bl_small", chips_needed=3200, deck="b_plasma")
    st_pl.jokers = [
        make_joker("j_madness", index=1, ability={"x_mult": 1.5}, eternal=True, can_sell=False),
        make_joker("j_square", index=2, ability={"extra": {"chips": 60.0}}),
    ]
    t_none = compute_blind_shadow_prices(st_pl, None)
    assert t_none.dv_chips_p10 > 0.0 and t_none.dv_xmult_p02 > 0.0
    duck_ctx = SimpleNamespace(model=_FastOnlyModel())
    t_duck = compute_blind_shadow_prices(st_pl, duck_ctx)
    assert t_duck.used_score_full is False and compute_blind_shadow_prices(st_pl, duck_ctx) is t_duck


# ---------------------------------------------------------------------------
# 6. Review Regression Tests (Fixes #1-#6)
# ---------------------------------------------------------------------------


def test_regression_1_shadow_cache_key_disambiguation_and_512_cap() -> None:
    spy = _CountingFullModel()
    ctx = V2SolverContext(model=spy, n_sim_samples=8)
    st = _in_round_state(ante=3, round_num=7, money=14, blind_key="bl_small", chips_needed=1600)
    st.jokers = [make_joker("j_joker", index=1, ability={"mult": 4.0})]

    t0 = compute_blind_shadow_prices(st, ctx)
    assert t0.cache_key == (3, 7, "bl_small", 1, 14)
    assert len(spy.full_calls) == 1

    # Mid-blind mutations (hands_left / discards_left / chips / hand) MUST still hit cache!
    st_mid = copy.copy(st)
    st_mid.hands_left = 1
    st_mid.discards_left = 0
    st_mid.chips = 1100.0
    st_mid.hand = [make_card("Ace", "Spades", index=1, sort_id=1)]
    assert compute_blind_shadow_prices(st_mid, ctx) is t0
    assert len(spy.full_calls) == 1

    # Same 5-tuple cache_key, different deck / joker / voucher / consumable / hand level / deck len / disabled -> MISS!
    variants: List[GameState] = []
    v_deck = copy.deepcopy(st)
    v_deck.deck = "b_plasma"
    variants.append(v_deck)

    v_joker = copy.deepcopy(st)
    v_joker.jokers = [make_joker("j_hologram", index=1, ability={"x_mult": 2.5})]
    variants.append(v_joker)

    v_vouch = copy.deepcopy(st)
    v_vouch.vouchers = ["v_observatory"]
    variants.append(v_vouch)

    v_cons = copy.deepcopy(st)
    v_cons.consumables = [_cons("c_mercury", index=1)]
    variants.append(v_cons)

    v_lvl = copy.deepcopy(st)
    v_lvl.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=10, played_this_round=0
    )
    variants.append(v_lvl)

    v_dlen = copy.deepcopy(st)
    v_dlen.full_deck = v_dlen.full_deck[:40]
    variants.append(v_dlen)

    v_dis = copy.deepcopy(st)
    v_dis.blind = copy.copy(v_dis.blind)
    v_dis.blind.disabled = True
    variants.append(v_dis)

    prev_calls = len(spy.full_calls)
    for var_st in variants:
        tv = compute_blind_shadow_prices(var_st, ctx)
        assert tv.cache_key == t0.cache_key  # 5-tuple API preserved
        assert tv is not t0
        assert len(spy.full_calls) == prev_calls + 1
        prev_calls += 1

    # Bounded cache cap at 512 entries (evicts oldest cleanly, using fast terminal Ante 8 entries).
    ctx_cap = V2SolverContext(model=_FastOnlyModel(), n_sim_samples=4)
    st_term = _in_round_state(
        ante=8,
        round_num=24,
        money=0,
        blind_key="bl_final_vessel",
        blind_name="Violet Vessel",
        chips_needed=1200000,
        boss=True,
    )
    for m_i in range(_SHADOW_CACHE_MAX + 25):
        s_i = copy.copy(st_term)
        s_i.money = m_i
        compute_blind_shadow_prices(s_i, ctx_cap)
    assert len(ctx_cap._shadow_price_cache) == _SHADOW_CACHE_MAX == 512
    # Oldest entry (money=0) was evicted; newest entry remains!
    cached_moneys = [tbl.cache_key[4] for tbl in ctx_cap._shadow_price_cache.values()]
    assert 0 not in cached_moneys
    assert (_SHADOW_CACHE_MAX + 24) in cached_moneys


def test_regression_2_observatory_and_ouija_never_burned_on_safe_multi_hand_blind() -> None:
    ctx = V2SolverContext(n_sim_samples=16)

    # A. Observatory primary Planet on safe 4-hand blind:
    #    Lv.1 High Card (5x1): Hand 1 with Observatory held = (5+11)*1.5 = 24 (< rem=45),
    #    consuming c_pluto gives (15+11)*2 = 52 (>= rem=45), YET 4 hands easily clear 45 (p_b >= 0.99)!
    #    MUST protect Observatory Planet when NOT in danger!
    st_obs_safe = _in_round_state(
        ante=1,
        round_num=1,
        money=4,
        blind_key="bl_small",
        chips_needed=45,
        hands_left=4,
        discards_left=2,
    )
    st_obs_safe.vouchers = ["v_observatory"]
    st_obs_safe.consumable_slots = 2
    st_obs_safe.consumables = [_cons("c_pluto", index=1)]
    st_obs_safe.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=5, played_this_round=0
    )
    st_obs_safe.jokers = [make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 0}})]
    st_obs_safe.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Queen", "Hearts", index=2, sort_id=2),
        make_card("10", "Clubs", index=3, sort_id=3),
        make_card("8", "Diamonds", index=4, sort_id=4),
        make_card("6", "Spades", index=5, sort_id=5),
        make_card("4", "Hearts", index=6, sort_id=6),
        make_card("2", "Clubs", index=7, sort_id=7),
    ]
    st_obs_safe.remaining_deck = _std_deck(exclude_n=7)
    st_obs_safe.full_deck = list(st_obs_safe.hand) + list(st_obs_safe.remaining_deck)
    assert decide_in_round_consumable_v4(st_obs_safe, ctx) is None

    # Same state on last hand (in danger!) -> MUST consume c_pluto to survive!
    st_obs_danger = copy.deepcopy(st_obs_safe)
    st_obs_danger.hands_left = 1
    st_obs_danger.discards_left = 0
    act_obs = decide_in_round_consumable_v4(st_obs_danger, ctx)
    assert act_obs is not None and act_obs.action == "use" and act_obs.index == 1

    # B. c_ouija on safe 4-hand blind where all 13 branches happen to 1-shot (imm_base < rem, all_br_lethal=True),
    #    YET p_b >= 0.99 across 4 hands -> MUST NOT burn permanent -1 hand_size!
    st_oui_safe = _in_round_state(
        ante=2,
        round_num=5,
        money=12,
        blind_key="bl_big",
        chips_needed=1400,
        hands_left=4,
        discards_left=2,
    )
    st_oui_safe.consumables = [_cons("c_ouija", index=1)]
    st_oui_safe.jokers = [
        make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_joker", index=2, ability={"mult": 4.0}),
    ]
    st_oui_safe.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("King", "Hearts", index=2, sort_id=2),
        make_card("Queen", "Clubs", index=3, sort_id=3),
        make_card("10", "Diamonds", index=4, sort_id=4),
        make_card("8", "Spades", index=5, sort_id=5),
        make_card("6", "Hearts", index=6, sort_id=6),
        make_card("4", "Clubs", index=7, sort_id=7),
        make_card("2", "Diamonds", index=8, sort_id=8),
    ]
    st_oui_safe.remaining_deck = _std_deck(exclude_n=8)
    st_oui_safe.full_deck = list(st_oui_safe.hand) + list(st_oui_safe.remaining_deck)
    assert best_hand_imm_score(st_oui_safe)[0] < 1400  # Takes 2+ hands naturally, while Ouija 5oaK 1-shots!
    assert decide_in_round_consumable_v4(st_oui_safe, ctx) is None

    # Same state on last hand (in danger!) -> MUST use c_ouija to survive!
    st_oui_danger = copy.deepcopy(st_oui_safe)
    st_oui_danger.hands_left = 1
    st_oui_danger.discards_left = 0
    act_oui = decide_in_round_consumable_v4(st_oui_danger, ctx)
    assert act_oui is not None and act_oui.action == "use" and act_oui.index == 1


def test_regression_3_manacle_last_hand_luchador_plus1_draw() -> None:
    ctx = V2SolverContext(n_sim_samples=16)
    # The Manacle on last hand, 0 discards, 7 cards in hand (4 Hearts + 3 off-suit -> NO Flush, guaranteed death!).
    # Remaining deck has 8 Hearts / 16 cards: selling Luchador disables Manacle (+1 hand_size -> draws 1 card!)
    # giving a 50% chance to complete the Heart Flush and clear!
    st = _in_round_state(
        ante=8,
        round_num=24,
        money=10,
        blind_key="bl_manacle",
        blind_name="The Manacle",
        chips_needed=12000,
        boss=True,
        hands_left=1,
        discards_left=0,
        hand_size=7,
    )
    st.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=8, chips=140, mult=18, l_chips=15, l_mult=2, played=18, played_this_round=0
    )
    st.jokers = [
        make_joker("j_tribe", index=1, sort_id=1, ability={"x_mult": 2.0}),
        make_joker("j_hologram", index=2, sort_id=2, ability={"x_mult": 2.5}),
        make_joker("j_luchador", index=3, sort_id=3, sell_cost=2),
    ]
    st.hand = [
        make_card("Ace", "Hearts", index=1, sort_id=1),
        make_card("King", "Hearts", index=2, sort_id=2),
        make_card("Queen", "Hearts", index=3, sort_id=3),
        make_card("10", "Hearts", index=4, sort_id=4),
        make_card("8", "Spades", index=5, sort_id=5),
        make_card("5", "Clubs", index=6, sort_id=6),
        make_card("2", "Diamonds", index=7, sort_id=7),
    ]
    rem_hearts = [make_card(r, "Hearts", index=10 + i, sort_id=10 + i) for i, r in enumerate(["Jack", "9", "8", "7", "6", "5", "4", "3"])]
    rem_other = [make_card(r, "Clubs", index=30 + i, sort_id=30 + i) for i, r in enumerate(["Jack", "9", "7", "6", "4", "3", "2", "10"])]
    st.remaining_deck = rem_hearts + rem_other
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    assert best_hand_imm_score(st)[0] < 12000  # Stale 7-card hand fails lethal!
    assert choose_luchador_sell_v4(st, ctx) == 3  # Sells Luchador for exact +1 draw survival!


def test_regression_4_stochastic_hand_spectrals_familiar_grim_incantation() -> None:
    assert {"c_familiar", "c_grim", "c_incantation"} <= _STOCHASTIC_HAND_CONS
    ctx = V2SolverContext(n_sim_samples=16)

    # Last hand (0 discards) with a guaranteed 5-card Diamonds Flush in hand (scores ~2600 >= 1200):
    # c_familiar destroys 1 random card in hand and spawns S/H/C faces (no Diamonds!):
    # branches destroying a Diamond break the Flush (death!) -> MUST NOT falsely boost or suicide!
    st = _in_round_state(
        ante=3,
        round_num=8,
        money=12,
        blind_key="bl_big",
        chips_needed=1200,
        hands_left=1,
        discards_left=0,
    )
    st.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=8, played_this_round=0
    )
    st.jokers = [make_joker("j_tribe", index=1, ability={"x_mult": 2.0})]
    st.consumables = [_cons("c_familiar", index=1)]
    st.hand = [
        make_card("Ace", "Diamonds", index=1, sort_id=1),
        make_card("King", "Diamonds", index=2, sort_id=2),
        make_card("Queen", "Diamonds", index=3, sort_id=3),
        make_card("Jack", "Diamonds", index=4, sort_id=4),
        make_card("10", "Diamonds", index=5, sort_id=5),
        make_card("2", "Clubs", index=6, sort_id=6),
        make_card("3", "Spades", index=7, sort_id=7),
        make_card("4", "Hearts", index=8, sort_id=8),
    ]
    st.remaining_deck = _std_deck(exclude_n=8)
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    assert decide_in_round_consumable_v4(st, ctx) is None

    # Same with c_grim (spawns 2 Aces: Spades/Hearts, no Diamonds) -> must also NOT risk breaking guaranteed Flush!
    st_grim = copy.deepcopy(st)
    st_grim.consumables = [_cons("c_grim", index=1)]
    assert decide_in_round_consumable_v4(st_grim, ctx) is None


def test_regression_5_per_branch_unblock_survival() -> None:
    # Direct unit checks of _branch_unblock_eligible across all 4 generators.
    st = _in_round_state(ante=3, round_num=8, money=4, blind_key="bl_big", chips_needed=1000, hands_left=4, discards_left=1)
    st.consumable_slots = 2
    st.consumables = [_cons("c_justice", index=1)]  # 1/2 slots open
    st.jokers = [
        make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_sixth_sense", index=2),
        make_joker("j_vagabond", index=3),
    ]
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("6", "Clubs", index=3, sort_id=3),
        make_card("4", "Diamonds", index=4, sort_id=4, seal="Purple"),
        make_card("2", "Spades", index=5, sort_id=5, seal="Blue"),
    ]
    assert _branch_unblock_eligible(st, "blue", 400.0) is True
    assert _branch_unblock_eligible(st, "blue", 50000.0) is False  # Not lethal on branch!
    assert _branch_unblock_eligible(st, "purp", 400.0) is True
    assert _branch_unblock_eligible(st, "sixth", 400.0) is True
    assert _branch_unblock_eligible(st, "vag", 400.0) is True

    # Destroy the 6, Purple Seal, Blue Seal, or raise money > $4 -> ineligible!
    st_no6 = copy.deepcopy(st)
    st_no6.hand[2].rank = "7"
    st_no6.hand[2].rank_id = 7
    assert _branch_unblock_eligible(st_no6, "sixth", 400.0) is False

    st_nopurp = copy.deepcopy(st)
    st_nopurp.hand[3].seal = None
    assert _branch_unblock_eligible(st_nopurp, "purp", 400.0) is False

    st_noblue = copy.deepcopy(st)
    st_noblue.hand[4].seal = None
    assert _branch_unblock_eligible(st_noblue, "blue", 400.0) is False

    st_rich = copy.deepcopy(st)
    st_rich.money = 5
    assert _branch_unblock_eligible(st_rich, "vag", 400.0) is False

    st_full = copy.deepcopy(st)
    st_full.consumables.append(_cons("c_chariot", index=2))
    assert _branch_unblock_eligible(st_full, "sixth", 400.0) is False

    # End-to-end: full 2/2 slots holding [c_ouija, c_justice] with j_sixth_sense & one 6 in hand on safe blind:
    # c_ouija destroys the 6 on 12/13 branches AND costs -1 hand_size -> must NOT fire c_ouija for phantom Sixth Sense unblock!
    st_e2e = copy.deepcopy(st)
    st_e2e.jokers = [
        make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_green_joker", index=2, ability={"mult": 18.0}),
        make_joker("j_sixth_sense", index=3),
    ]
    st_e2e.consumables = [_cons("c_ouija", index=1, sell_cost=2), _cons("c_justice", index=2, sell_cost=1)]
    st_e2e.remaining_deck = _std_deck(exclude_n=5)
    st_e2e.full_deck = list(st_e2e.hand) + list(st_e2e.remaining_deck)
    act_e2e = decide_in_round_consumable_v4(st_e2e, V2SolverContext(n_sim_samples=16))
    assert act_e2e is None or act_e2e.action != "use" or act_e2e.index != 1


def test_regression_6_verdant_leaf_state_name_guard() -> None:
    ctx = V2SolverContext(n_sim_samples=16)
    st = _in_round_state(
        ante=8,
        round_num=24,
        money=10,
        blind_key="bl_final_leaf",
        blind_name="Verdant Leaf",
        chips_needed=400000,
        boss=True,
        hands_left=4,
    )
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, eternal=True, can_sell=False),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_joker", index=3, sort_id=3),
    ]
    st.hand = [make_card("King", "Spades", index=1, sort_id=1, debuff=True)]
    st.full_deck = _std_deck()
    for c in st.full_deck:
        c.debuff = True

    for bad_phase in ("SHOP", "BLIND_SELECT", "ROUND_EVAL", "ARCANA_PACK"):
        st_bad = copy.copy(st)
        st_bad.state_name = bad_phase
        assert choose_verdant_leaf_sell_v4(st_bad, ctx) is None, f"Must return None in {bad_phase}"


# ---------------------------------------------------------------------------
# 7. Wave 14 Pure-Bellman Shadow-Price Floor, A8 Tarot & Held-Steel Death Tests
# ---------------------------------------------------------------------------


def test_shadow_prices_flat_or_negative_dollar_slope_no_ceiling_explosion() -> None:
    # A. Direct ShadowPriceTable with negative/flat dollar slopes (e.g. above $25 cap or noisy value net).
    tbl_neg = ShadowPriceTable(
        cache_key=(5, 14, "bl_big", 4, 48),
        is_terminal=False,
        primary_hand="Pair",
        base_v=0.50,
        dv_dollar_p1=-0.0005,
        dv_dollar_p3=-0.0010,
        dv_dollar_p5=-0.0015,
        dv_dollar_p10=-0.0020,
        dv_dollar_m1=-0.0005,
        dv_planet_p1=0.015,
        dv_mult_p1=0.005,
        dv_chips_p10=0.008,
        dv_xmult_p02=0.012,
        dv_tarot_p1=0.010,
        dv_glass_break=0.010,
        dv_deck_trim_m1=0.004,
    )
    w = shadow_weights_for_hand_solver(tbl_neg)
    assert set(w.keys()) == set(_HAND_WEIGHT_KEYS)
    assert all(math.isfinite(v) for v in w.values())
    assert 0.002 <= w["end_w"] <= 0.025
    assert w["end_w"] == pytest.approx(0.005)
    # Direct base_v normalization: dv_dol_denom = 0.005 * 0.50 = 0.0025 -> ZERO ceiling explosions!
    assert w["blue_seal_val"] == pytest.approx(0.015 / 0.0025) and w["blue_seal_val"] < 25.0
    assert w["purple_seal_val"] == pytest.approx(0.010 / 0.0025) and w["purple_seal_val"] < 18.0
    assert w["mult_val"] == pytest.approx(0.005 / 0.0025) and w["mult_val"] < 15.0
    assert w["chips_val"] == pytest.approx((0.008 / 10.0) / 0.0025) and w["chips_val"] < 3.0
    assert w["xmult_val"] == pytest.approx((0.012 / 0.2) / 0.0025) and w["xmult_val"] < 80.0
    assert w["glass_break_cost"] == pytest.approx(0.010 / 0.0025) and w["glass_break_cost"] < 25.0
    assert w["deck_trim_val"] == pytest.approx(0.004 / 0.0025) and w["deck_trim_val"] < 15.0
    # Gold cards NEVER collapse to 0.0 even when dv_dollar_p3 <= 0!
    assert w["gold_card_val"] > 0.0 and w["gold_card_val"] == pytest.approx(3.0)

    # B. End-to-end compute_blind_shadow_prices with a model whose dollar slope is strictly flat/negative.
    class _FlatMoneyModel:
        def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
            out: List[float] = []
            for s, c in pairs:
                # Strictly flat/slightly negative wrt money, smooth positive wrt power/tarot/trim!
                m_pen = -0.0002 * max(0, int(s.money) - 45)
                pow_term = 0.04 * math.log1p(max(1.0, float(c.mean_next)) / 1000.0)
                t_term = 0.008 * sum(1 for card in s.full_deck if card.enhancement == "m_mult")
                out.append(max(0.05, min(0.95, 0.45 + m_pen + pow_term + t_term)))
            return np.asarray(out, dtype=np.float32)

    st = _in_round_state(ante=5, round_num=14, money=45, blind_key="bl_big", chips_needed=20000)
    st.jokers = [
        make_joker("j_green_joker", index=1, ability={"mult": 20.0}),
        make_joker("j_square", index=2, ability={"extra": {"chips": 80.0}}),
        make_joker("j_hologram", index=3, ability={"x_mult": 2.5}),
    ]
    tbl_e2e = compute_blind_shadow_prices(st, V2SolverContext(model=_FlatMoneyModel(), n_sim_samples=8))
    assert tbl_e2e.dv_dollar_p5 <= 0.0 and tbl_e2e.dv_dollar_p10 <= 0.0
    w_e2e = shadow_weights_for_hand_solver(tbl_e2e)
    assert all(math.isfinite(v) for v in w_e2e.values())
    assert 0.002 <= w_e2e["end_w"] <= 0.025
    assert w_e2e["gold_card_val"] > 0.0
    assert w_e2e["blue_seal_val"] < 25.0
    assert w_e2e["purple_seal_val"] < 18.0
    assert w_e2e["mult_val"] < 15.0
    assert w_e2e["chips_val"] < 3.0
    assert w_e2e["xmult_val"] < 80.0


def test_in_round_ante8_boss_fires_justice_and_magician_without_veto() -> None:
    from balatro_ai.solver_v2.transitions import apply_use_held_consumable, pick_in_round_targets, should_hold_in_round_tarot

    ctx = V2SolverContext(n_sim_samples=16)

    # A. Ante 8 Final Boss (is_term=True) with c_justice, hands_left=3, discards_left=2, and stronger
    #    Polychrome Red Seal Aces still in remaining_deck (old should_hold_in_round_tarot hard-vetoed!).
    st_j = _in_round_state(
        ante=8,
        round_num=24,
        money=20,
        blind_key="bl_final_vessel",
        blind_name="Violet Vessel",
        chips_needed=120000,
        boss=True,
        hands_left=3,
        discards_left=2,
    )
    st_j.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=20, played_this_round=0
    )
    st_j.jokers = [
        make_joker("j_hanging_chad", index=1),
        make_joker("j_hologram", index=2, ability={"x_mult": 4.0}),
        make_joker("j_green_joker", index=3, ability={"mult": 35.0}),
    ]
    st_j.hand = [
        make_card("King", "Spades", index=1, sort_id=1),
        make_card("King", "Hearts", index=2, sort_id=2),
        make_card("9", "Clubs", index=3, sort_id=3),
        make_card("7", "Diamonds", index=4, sort_id=4),
        make_card("5", "Spades", index=5, sort_id=5),
        make_card("4", "Hearts", index=6, sort_id=6),
        make_card("3", "Clubs", index=7, sort_id=7),
        make_card("2", "Diamonds", index=8, sort_id=8),
    ]
    rem_aces = [
        make_card("Ace", "Spades", index=20 + i, sort_id=20 + i, seal="Red", edition="polychrome")
        for i in range(4)
    ]
    st_j.remaining_deck = rem_aces + _std_deck(exclude_n=12)
    st_j.full_deck = list(st_j.hand) + list(st_j.remaining_deck)
    st_j.consumables = [_cons("c_justice", index=1)]

    imm0, bpi, bsc = best_hand_imm_score(st_j)
    t_j = pick_in_round_targets(st_j, "c_justice", bpi, bsc, imm0, 120000.0)[0]
    imm1 = best_hand_imm_score(apply_use_held_consumable(st_j, 0, t_j))[0]
    assert should_hold_in_round_tarot(st_j, "c_justice", t_j, bpi, bsc, imm0, imm1, 120000.0, 0.78) is True
    act_j = decide_in_round_consumable_v4(st_j, ctx)
    assert act_j is not None and act_j.action == "use" and act_j.index == 1

    # B. Ante 8 Final Boss (is_term=True) with c_magician on Flush primary holding Pair + 2 discards left
    #    (old should_hold_in_round_tarot hard-vetoed waiting for a Flush!).
    st_m = copy.deepcopy(st_j)
    st_m.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=9, chips=155, mult=20, l_chips=15, l_mult=2, played=25, played_this_round=0
    )
    st_m.jokers = [
        make_joker("j_lucky_cat", index=1, ability={"x_mult": 2.0}),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_hologram", index=3, ability={"x_mult": 3.5}),
    ]
    st_m.blind.chips_needed = 35000
    st_m.blind_choices["Boss"]["chips_needed"] = 35000
    st_m.consumables = [_cons("c_magician", index=1)]

    imm0_m, bpi_m, bsc_m = best_hand_imm_score(st_m)
    t_m = pick_in_round_targets(st_m, "c_magician", bpi_m, bsc_m, imm0_m, 35000.0)[0]
    imm1_m = best_hand_imm_score(apply_use_held_consumable(st_m, 0, t_m))[0]
    assert should_hold_in_round_tarot(st_m, "c_magician", t_m, bpi_m, bsc_m, imm0_m, imm1_m, 35000.0, 0.85) is True
    act_m = decide_in_round_consumable_v4(st_m, ctx)
    assert act_m is not None and act_m.action == "use" and act_m.index == 1


def test_in_round_death_copies_held_steel_card_over_trash_card() -> None:
    from balatro_ai.solver_v2.transitions import apply_use_held_consumable, pick_in_round_targets

    ctx = V2SolverContext(n_sim_samples=16)
    st = _in_round_state(
        ante=6,
        round_num=17,
        money=20,
        blind_key="bl_big",
        chips_needed=125000,
        hands_left=1,
        discards_left=0,
    )
    st.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=10, chips=95, mult=10, l_chips=10, l_mult=1, played=20, played_this_round=0
    )
    st.jokers = [
        make_joker("j_mime", index=1),
        make_joker("j_baron", index=2, ability={"extra": 1.5}),
        make_joker("j_hologram", index=3, ability={"x_mult": 3.0}),
        make_joker("j_green_joker", index=4, ability={"mult": 30.0}),
    ]
    # Card 1 (played High Card): Polychrome Glass Red Seal Ace -> pick_in_round_targets ONLY proposes [3, 1].
    # Card 2 (held in hand): Steel 3 of Clubs -> copying over trash Card 3 (2 of Diamonds) triggers Mime+Steel!
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1, enhancement="m_glass", seal="Red", edition="polychrome"),
        make_card("3", "Clubs", index=2, sort_id=2, enhancement="m_steel"),
        make_card("2", "Diamonds", index=3, sort_id=3),
        make_card("4", "Hearts", index=4, sort_id=4),
        make_card("5", "Clubs", index=5, sort_id=5),
        make_card("7", "Spades", index=6, sort_id=6),
        make_card("9", "Diamonds", index=7, sort_id=7),
        make_card("10", "Hearts", index=8, sort_id=8),
    ]
    st.remaining_deck = _std_deck(exclude_n=8)
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    st.consumables = [_cons("c_death", index=1)]

    imm0, bpi, bsc = best_hand_imm_score(st)
    base_targets = pick_in_round_targets(st, "c_death", bpi, bsc, imm0, 125000.0)
    assert [3, 2] not in base_targets  # Legacy picker is blind to held Steel card 2!
    imm_played_copy = best_hand_imm_score(apply_use_held_consumable(st, 0, base_targets[0]))[0]
    imm_steel_copy = best_hand_imm_score(apply_use_held_consumable(st, 0, [3, 2]))[0]
    assert imm_played_copy < 125000.0 < imm_steel_copy

    act = decide_in_round_consumable_v4(st, ctx)
    assert act is not None and act.action == "use" and act.index == 1
    assert act.targets == [3, 2]


def test_fast_sim_in_hand_mean_clean_no_live_hand_or_consumable_asymmetry() -> None:
    """In-hand clean Ante-8 score never leaks live-hand draws on disabled Bosses or non-pure upcoming Bosses."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.transitions import apply_use_held_consumable
    from balatro_ai.solver_v4.bellman_combat import apply_luchador_sell_v4

    ctx = V2SolverContext(n_sim_samples=16)

    # 1. Disabled Boss (Luchador sold / Chicot) vs active harmless Boss: bit-identical clean ante8_2x_ratio!
    st_b = _in_round_state(
        ante=3, round_num=9, money=18, blind_key="bl_club", blind_name="The Club", chips_needed=5600, boss=True, hands_left=4
    )
    st_b.jokers = [
        make_joker("j_stuntman", index=1, sort_id=1, ability={"extra": {"chip_mod": 250}}),
        make_joker("j_green_joker", index=2, sort_id=2, ability={"mult": 35.0}),
        make_joker("j_luchador", index=3, sort_id=3, sell_cost=2),
    ]
    st_b.hand = [make_card(r, "Hearts", index=i, sort_id=i) for i, r in enumerate(["Ace", "King", "Queen", "Jack", "10", "9", "8", "7"], 1)]
    st_b.remaining_deck = [make_card(r, "Hearts", index=20 + i, sort_id=20 + i) for i, r in enumerate(["Ace", "King", "Queen", "Jack", "10", "9", "8", "7", "6", "5", "4", "3", "2"], 1)] * 2
    st_b.full_deck = list(st_b.hand) + list(st_b.remaining_deck)
    st_dis = apply_luchador_sell_v4(st_b, 2)
    assert st_dis is not None and st_dis.blind.disabled is True
    c_act = evaluate_combat(st_b, n_samples=16, need_clean=True)
    c_dis = evaluate_combat(st_dis, n_samples=16, need_clean=True)
    assert c_act.ante8_2x_ratio == pytest.approx(c_dis.ante8_2x_ratio, rel=0.0, abs=1e-9)

    # 2. Winning H=1 Big Blind (bl_wall vs bl_head) AND active Boss (bl_head) holding c_justice:
    #    keep a8_2x MUST beat use a8_2x symmetrically and never falsely burn c_justice!
    for bk, is_boss in (("bl_wall", False), ("bl_head", False), ("bl_head", True)):
        st_j = _in_round_state(
            ante=6,
            round_num=(18 if is_boss else 17),
            money=25,
            blind_key=(bk if is_boss else "bl_big"),
            blind_name=(bk if is_boss else "Big Blind"),
            chips_needed=(50000 if is_boss else 35000),
            boss=is_boss,
            hands_left=1,
            discards_left=0,
        )
        st_j.chips = 35000 if is_boss else 25000
        st_j.hands["Pair"] = HandInfo(
            name="Pair", visible=True, level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=20, played_this_round=0
        )
        st_j.blind_choices["Boss"] = {"state": ("Current" if is_boss else "Upcoming"), "key": bk, "chips_needed": 50000}
        st_j.jokers = [
            make_joker("j_photograph", index=1),
            make_joker("j_hanging_chad", index=2),
            make_joker("j_duo", index=3),
            make_joker("j_jolly", index=4),
        ]
        st_j.hand = [
            make_card("King", "Spades", index=1, sort_id=1),
            make_card("King", "Clubs", index=2, sort_id=2),
            make_card("9", "Spades", index=3, sort_id=3),
            make_card("7", "Clubs", index=4, sort_id=4),
            make_card("4", "Diamonds", index=5, sort_id=5),
        ]
        st_j.remaining_deck = _std_deck(exclude_n=5)
        st_j.full_deck = list(st_j.hand) + list(st_j.remaining_deck)
        st_j.consumables = [_cons("c_justice", index=1)]
        su = apply_use_held_consumable(st_j, 0, [1])
        assert su is not None
        c0 = evaluate_combat(st_j, n_samples=16, need_clean=True, probe_next=True)
        c1 = evaluate_combat(su, n_samples=16, need_clean=True, probe_next=True)
        assert c0.ante8_2x_ratio > c1.ante8_2x_ratio
        assert decide_in_round_consumable_v4(st_j, ctx) is None




