"""Wave 18 Batch A pure-physics combat & boss fix regression tests (A1, A2a/b/c, A3a/b/c, A4)."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any, List, Set

import pytest

from balatro_ai.engine import _fast_core as fc_mod
from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, HandInfo
from balatro_ai.engine.py_fast_core import _py_simulate_blind_trajectories
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver.hand_candidates import (
    _candidate_discards,
    _lethal_side_value,
    _screen_candidate_plays,
)
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver_v2.fast_sim import best_hand_imm_score
from balatro_ai.solver_v2.in_round import (
    choose_luchador_sell,
    choose_verdant_leaf_sell,
    decide_in_round_consumable,
)
from balatro_ai.solver_v2.search import V2SolverContext
from balatro_ai.solver_v2.value_model import BootstrapValueV0
from balatro_ai.solver_v4.bellman_combat import (
    _has_lethal_blue_hold,
    decide_in_round_consumable_v4,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS: Set[str] = {"balatro_ai.solver", "balatro_ai.train"}


def _ctx(n_samples: int = 16) -> V2SolverContext:
    return V2SolverContext(model=BootstrapValueV0(), n_sim_samples=n_samples)


def _std_deck(exclude_n: int = 0) -> List[Any]:
    ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"]
    suits = ["Spades", "Hearts", "Clubs", "Diamonds"]
    cards = []
    idx = 100
    for s in suits:
        for r in ranks:
            idx += 1
            cards.append(make_card(r, s, index=idx, sort_id=idx))
    return cards[exclude_n:]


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


# ---------------------------------------------------------------------------
# A1. bl_final_leaf & j_luchador post-sell un-debuff + FC=1 vs FC=0 parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("boss_key", "boss_name"),
    [
        ("bl_final_leaf", "Verdant Leaf"),
        ("bl_plant", "The Plant"),
    ],
)
def test_a1_post_sell_disabled_boss_undebuffs_and_exact_fc_parity(
    boss_key: str, boss_name: str
) -> None:
    """Selling a joker on Verdant Leaf or Luchador on The Plant un-debuffs live hand & draw pool with 0.00e+00 parity."""
    st = base_state(deck="b_yellow", ante=8, money=15, stake=8, state_name="SELECTING_HAND")
    st.round = 24
    st.hands_left = 4
    st.discards_left = 2
    st.blind = BlindInfo(key=boss_key, name=boss_name, chips_needed=60000, mult=2.0, boss=True, disabled=False)
    st.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": boss_key, "state": "Current", "chips_needed": 60000},
    }
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=18, played_this_round=0
    )
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_triboulet", index=3, sort_id=3),
    ]
    # All face cards debuffed by active boss
    st.hand = [
        make_card("King", "Spades", index=1, sort_id=1, debuff=True),
        make_card("King", "Hearts", index=2, sort_id=2, debuff=True),
        make_card("Queen", "Clubs", index=3, sort_id=3, debuff=True),
        make_card("Queen", "Diamonds", index=4, sort_id=4, debuff=True),
        make_card("Jack", "Spades", index=5, sort_id=5, debuff=True),
        make_card("Jack", "Hearts", index=6, sort_id=6, debuff=True),
        make_card("9", "Clubs", index=7, sort_id=7, debuff=(boss_key == "bl_final_leaf")),
        make_card("8", "Diamonds", index=8, sort_id=8, debuff=(boss_key == "bl_final_leaf")),
    ]
    st.remaining_deck = [
        make_card("King", "Clubs", index=10 + i, sort_id=10 + i, debuff=True) for i in range(16)
    ]
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    # Simulate post-sell state: blind.disabled = True, while hand & remaining_deck still carry stale debuff=True!
    s_sold = copy.copy(st)
    s_sold.blind = copy.copy(st.blind)
    s_sold.blind.disabled = True

    tr_act_c, _ = fc_mod.fast_simulate_blind_trajectories(
        st, st.jokers, "Pair", 60000.0, 16, boss_blind=st.blind, hands_override=st.hands_left
    )
    tr_act_py, _ = _py_simulate_blind_trajectories(
        st, st.jokers, "Pair", 60000.0, 16, boss_blind=st.blind, hands_override=st.hands_left
    )
    tr_sold_c, _ = fc_mod.fast_simulate_blind_trajectories(
        s_sold, s_sold.jokers, "Pair", 60000.0, 16, boss_blind=s_sold.blind, hands_override=s_sold.hands_left
    )
    tr_sold_py, _ = _py_simulate_blind_trajectories(
        s_sold, s_sold.jokers, "Pair", 60000.0, 16, boss_blind=s_sold.blind, hands_override=s_sold.hands_left
    )

    # Exact 0.00e+00 parity between Cython (FC=1) and Python (FC=0)
    max_diff_act = max(abs(a - b) for r1, r2 in zip(tr_act_c, tr_act_py) for a, b in zip(r1, r2))
    max_diff_sold = max(abs(a - b) for r1, r2 in zip(tr_sold_c, tr_sold_py) for a, b in zip(r1, r2))
    assert max_diff_act == 0.0
    assert max_diff_sold == 0.0

    # Un-debuffed post-sell trajectory scores massively higher than active debuffed boss!
    mean_act = sum(sum(r) for r in tr_act_c) / len(tr_act_c)
    mean_sold = sum(sum(r) for r in tr_sold_c) / len(tr_sold_c)
    assert mean_sold > mean_act * 5.0


def test_a1_verdant_leaf_and_luchador_sell_decisions_detect_undebuff() -> None:
    """choose_verdant_leaf_sell and choose_luchador_sell trigger when un-debuffing live hand flips survival."""
    ctx = _ctx()
    st_leaf = base_state(deck="b_yellow", ante=8, money=10, stake=8, state_name="SELECTING_HAND")
    st_leaf.round = 24
    st_leaf.hands_left = 4
    st_leaf.discards_left = 2
    st_leaf.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=100000, mult=2.0, boss=True)
    st_leaf.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_leaf", "state": "Current", "chips_needed": 100000},
    }
    st_leaf.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=18, played_this_round=0
    )
    st_leaf.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_triboulet", index=3, sort_id=3),
        make_joker("j_egg", index=4, sort_id=4, sell_cost=5),
    ]
    st_leaf.hand = [
        make_card("King", "Spades", index=1, sort_id=1, debuff=True),
        make_card("King", "Hearts", index=2, sort_id=2, debuff=True),
        make_card("Queen", "Clubs", index=3, sort_id=3, debuff=True),
        make_card("Queen", "Diamonds", index=4, sort_id=4, debuff=True),
        make_card("Jack", "Spades", index=5, sort_id=5, debuff=True),
        make_card("10", "Hearts", index=6, sort_id=6, debuff=True),
        make_card("9", "Clubs", index=7, sort_id=7, debuff=True),
        make_card("8", "Diamonds", index=8, sort_id=8, debuff=True),
    ]
    st_leaf.remaining_deck = [
        make_card("King", "Clubs", index=10 + i, sort_id=10 + i, debuff=True) for i in range(16)
    ]
    st_leaf.full_deck = list(st_leaf.hand) + list(st_leaf.remaining_deck)
    assert choose_verdant_leaf_sell(st_leaf, ctx) == 4

    # Luchador on The Plant with debuffed face hand
    st_luch = copy.deepcopy(st_leaf)
    st_luch.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=100000, mult=2.0, boss=True)
    st_luch.blind_choices["Boss"] = {"key": "bl_plant", "state": "Current", "chips_needed": 100000}
    st_luch.jokers[3] = make_joker("j_luchador", index=4, sort_id=4, sell_cost=2)
    assert choose_luchador_sell(st_luch, ctx) == 4


# ---------------------------------------------------------------------------
# A2a. bl_ox penalty (3.0x money, Vagabond <= 6 skip, debt/zero guard)
# ---------------------------------------------------------------------------


def test_a2a_ox_penalty_physics_vagabond_and_debt() -> None:
    st = base_state(deck="b_yellow", ante=4, money=25, stake=8, state_name="SELECTING_HAND")
    st.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=1000, mult=2.0, boss=True)
    st.hands["Pair"].played = 20
    st.hands["High Card"].played = 2
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("7", "Clubs", index=3, sort_id=3),
    ]
    res_pair = score_hand(st, st.hand[:2], st.hand[2:], st.jokers)
    res_hc = score_hand(st, st.hand[:1], st.hand[1:], st.jokers)

    v_pair = _lethal_side_value(st, st.hand[:2], st.hand[2:], res_pair, "Pair")
    v_hc = _lethal_side_value(st, st.hand[:1], st.hand[1:], res_hc, "Pair")
    # $25 * 3.0 = -75.0 penalty on Ox-hitting Pair
    assert v_hc - v_pair >= 70.0

    # Vagabond at <= $6 skips Ox cash-wipe penalty
    st_vag_low = copy.deepcopy(st)
    st_vag_low.money = 5
    st_vag_low.jokers = [make_joker("j_vagabond", index=1)]
    st_no_vag_low = copy.deepcopy(st)
    st_no_vag_low.money = 5
    v_vag_low = _lethal_side_value(st_vag_low, st_vag_low.hand[:2], st_vag_low.hand[2:], res_pair, "Pair")
    v_novag_low = _lethal_side_value(st_no_vag_low, st_no_vag_low.hand[:2], st_no_vag_low.hand[2:], res_pair, "Pair")
    assert v_vag_low - v_novag_low == pytest.approx(15.0, abs=1e-6)

    # Vagabond at $20 (> $6) STILL applies Ox penalty
    st_vag_hi = copy.deepcopy(st)
    st_vag_hi.money = 20
    st_vag_hi.jokers = [make_joker("j_vagabond", index=1)]
    st_novag_hi = copy.deepcopy(st)
    st_novag_hi.money = 20
    v_vag_hi = _lethal_side_value(st_vag_hi, st_vag_hi.hand[:2], st_vag_hi.hand[2:], res_pair, "Pair")
    v_novag_hi = _lethal_side_value(st_novag_hi, st_novag_hi.hand[:2], st_novag_hi.hand[2:], res_pair, "Pair")
    assert v_vag_hi == pytest.approx(v_novag_hi, abs=1e-6)

    # Debt (Credit Card -$10) and $0 never apply penalty or add positive bonus
    for m in (0, -10):
        st_m = copy.deepcopy(st)
        st_m.money = m
        res_m = score_hand(st_m, st_m.hand[:2], st_m.hand[2:], st_m.jokers)
        v_m = _lethal_side_value(st_m, st_m.hand[:2], st_m.hand[2:], res_m, "Pair")
        assert v_m >= 0.0


# ---------------------------------------------------------------------------
# A2b. Blue Seal + primary_hand lethal screening
# ---------------------------------------------------------------------------


def test_a2b_lethal_primary_hand_holding_blue_seal_is_selected() -> None:
    """When Flush/Full House/Two Pair all lethal-clear, lethal primary_hand (Pair) holding live Blue Seal survives screening."""
    st = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SELECTING_HAND")
    st.hands_left = 3
    st.discards_left = 0
    st.consumable_slots = 2
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=1200, mult=1.0, boss=False)
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=25, played_this_round=0
    )
    st.jokers = [
        make_joker("j_jolly", index=1),
        make_joker("j_cavendish", index=2),
    ]
    # Hand has 5 Spades (Flush, plays or omits Blue Seal), Full House (A-A-A-K-K), Two Pair (A-A-K-K), and Pair (K-K) holding Blue Seal 2C!
    # Also put a Blue Seal on the highest-scoring Flush card (Ace of Spades) AND a live Blue Seal 2 of Clubs so picked[:3] plays Blue Seal!
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1, seal="Blue"),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("Ace", "Clubs", index=3, sort_id=3),
        make_card("King", "Spades", index=4, sort_id=4),
        make_card("King", "Hearts", index=5, sort_id=5),
        make_card("Queen", "Spades", index=6, sort_id=6),
        make_card("Jack", "Spades", index=7, sort_id=7),
        make_card("9", "Spades", index=8, sort_id=8),
    ]
    st.full_deck = list(st.hand) + _std_deck(exclude_n=8)
    st.remaining_deck = _std_deck(exclude_n=8)

    cands = _screen_candidate_plays(st, 1200.0, "Pair")
    assert any(
        res.min_score >= 1200.0
        and res.hand_name == "Pair"
        and 0 not in set(idxs)
        for idxs, _, _, res in cands
    )
    dec = solve_hand(st)
    assert dec.action == "play"
    assert dec.hand_name == "Pair"
    assert 1 not in dec.card_indices  # Blue Seal Ace (index=1) held in hand!


# ---------------------------------------------------------------------------
# A2c. bl_final_bell 1-card forced discard + Trading Card trophy guard
# ---------------------------------------------------------------------------


def test_a2c_cerulean_bell_single_forced_discard_and_trading_guard() -> None:
    def _bell_state(forced_card: Any, *, trading: bool = False, glass_joker: bool = False) -> GameState:
        st = base_state(deck="b_yellow", ante=8, money=10, stake=8, state_name="SELECTING_HAND")
        st.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=100000, mult=2.0, boss=True)
        st.discards_left = 2
        st.discards_used = 0
        if trading:
            st.jokers.append(make_joker("j_trading", index=1))
        if glass_joker:
            st.jokers.append(make_joker("j_glass", index=2))
        forced_card.forced_selection = True
        st.hand = [forced_card] + [
            make_card(r, s, index=i, sort_id=i)
            for i, (r, s) in enumerate(
                [("King", "Spades"), ("King", "Hearts"), ("Queen", "Spades"), ("Queen", "Hearts"), ("Jack", "Spades"), ("10", "Clubs"), ("9", "Diamonds")],
                start=2,
            )
        ]
        st.full_deck = list(st.hand) + _std_deck(exclude_n=8)
        return st

    # 1. Normal Cerulean Bell (no Trading): 1-card forced discard [0] IS generated
    st_plain = _bell_state(make_card("3", "Clubs", index=1, sort_id=1), trading=False)
    assert (0,) in _candidate_discards(st_plain, primary_hand="Pair")

    # 2. Trading Card + plain forced card: 1-card [0] IS allowed (thins +$3 & clears lock)
    st_tc_plain = _bell_state(make_card("3", "Clubs", index=1, sort_id=1), trading=True)
    assert (0,) in _candidate_discards(st_tc_plain, primary_hand="Pair")

    # 3. Trading Card + trophy forced cards: 1-card [0] MUST be blocked!
    trophies = [
        make_card("King", "Clubs", index=1, sort_id=1, enhancement="m_steel"),
        make_card("King", "Clubs", index=1, sort_id=1, enhancement="m_gold"),
        make_card("King", "Clubs", index=1, sort_id=1, seal="Red"),
        make_card("King", "Clubs", index=1, sort_id=1, edition="polychrome"),
        make_card("King", "Clubs", index=1, sort_id=1, enhancement="m_glass"),
    ]
    for tc in trophies:
        st_tr = _bell_state(tc, trading=True, glass_joker=False)
        assert (0,) not in _candidate_discards(st_tr, primary_hand="Pair")

    # 4. Trading Card + Glass forced card + j_glass: allowed!
    st_gj = _bell_state(
        make_card("King", "Clubs", index=1, sort_id=1, enhancement="m_glass"),
        trading=True,
        glass_joker=True,
    )
    assert (0,) in _candidate_discards(st_gj, primary_hand="Pair")


# ---------------------------------------------------------------------------
# A3a. Stage 1b disjoint lethal_plays[:6] + padded econ discard
# ---------------------------------------------------------------------------


def test_a3a_stage1b_disjoint_alt_lethal_and_padded_econ_discard() -> None:
    # 1. Disjoint lethal_plays[1]: lethal_plays[0] is a 5-card Flush using 3 face cards,
    #    while lethal_plays[1] is a lethal Pair of 9s leaving 3 face cards free for Faceless (+$5)!
    st_fl = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st_fl.hands_left = 3
    st_fl.discards_left = 2
    st_fl.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=800, mult=1.0, boss=False)
    st_fl.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=20, played_this_round=0
    )
    st_fl.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=5, played_this_round=0
    )
    st_fl.jokers = [
        make_joker("j_faceless", index=1),
        make_joker("j_cavendish", index=2),
        make_joker("j_joker", index=3),
    ]
    # 5 Spades including K/Q/J (Flush uses all 3 faces), plus Pair of 9s (9H, 9C) + 8D.
    # Flush has primary_hand consolidation + Telescope so lethal_plays[0] is the Flush using K/Q/J!
    st_fl.vouchers = ["v_telescope"]
    st_fl.hand = [
        make_card("King", "Spades", index=1, sort_id=1),
        make_card("Queen", "Spades", index=2, sort_id=2),
        make_card("Jack", "Spades", index=3, sort_id=3),
        make_card("5", "Spades", index=4, sort_id=4),
        make_card("4", "Spades", index=5, sort_id=5),
        make_card("9", "Hearts", index=6, sort_id=6),
        make_card("9", "Clubs", index=7, sort_id=7),
        make_card("2", "Diamonds", index=8, sort_id=8),
    ]
    st_fl.remaining_deck = _std_deck(exclude_n=8)
    st_fl.full_deck = list(st_fl.hand) + list(st_fl.remaining_deck)
    dec_fl = solve_hand(st_fl)
    assert dec_fl.action == "discard"
    assert set(dec_fl.card_indices) == {1, 2, 3}

    # 2. Padded econ discard: 1 Mail target card + dig trash + Gold cards in remaining_deck -> pads up to 5 cards!
    st_pad = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st_pad.hands_left = 3
    st_pad.discards_left = 1
    st_pad.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=500, mult=1.0, boss=False)
    st_pad.targets = {"mail_rank": "7"}
    st_pad.jokers = [
        make_joker("j_mail", index=1),
        make_joker("j_cavendish", index=2),
        make_joker("j_jolly", index=3),
    ]
    st_pad.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("7", "Clubs", index=3, sort_id=3),  # Mail target
        make_card("2", "Diamonds", index=4, sort_id=4),
        make_card("3", "Spades", index=5, sort_id=5),
        make_card("4", "Hearts", index=6, sort_id=6),
        make_card("5", "Clubs", index=7, sort_id=7),
        make_card("6", "Diamonds", index=8, sort_id=8),
    ]
    st_pad.remaining_deck = [
        make_card("10", "Spades", index=20 + i, sort_id=20 + i, enhancement="m_gold") for i in range(6)
    ]
    st_pad.full_deck = list(st_pad.hand) + list(st_pad.remaining_deck)
    dec_pad = solve_hand(st_pad)
    assert dec_pad.action == "discard"
    assert 3 in dec_pad.card_indices
    assert len(dec_pad.card_indices) == 5  # Padded 1 Mail + 4 dig trash!

    # 3. Unpadded 1-card Mail+Trading preserved even when want_free_dig is True!
    st_tc = copy.deepcopy(st_pad)
    st_tc.discards_used = 0
    st_tc.jokers = [
        make_joker("j_mail", index=1),
        make_joker("j_trading", index=2),
        make_joker("j_cavendish", index=3),
        make_joker("j_jolly", index=4),
    ]
    st_tc.remaining_deck = _std_deck(exclude_n=8) + [
        make_card("10", "Spades", index=200, sort_id=200, enhancement="m_gold")
    ]
    st_tc.full_deck = list(st_tc.hand) + list(st_tc.remaining_deck)
    dec_tc = solve_hand(st_tc)
    assert dec_tc.action == "discard"
    assert dec_tc.card_indices == [3]  # 1-card Mail + Trading (+$5 + $3 + trim) beats 5-card low-prob dig!

    # 4. Disjoint Mail discard via lethal_plays[1]: Flush (lethal_plays[0], primary_hand+Telescope) uses Ace of Spades,
    #    while lethal_plays[1] (Pair of Kings) is disjoint from the Mail Ace -> Stage 1b discards Ace of Spades (+$5)!
    st_trap = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st_trap.hands_left = 3
    st_trap.discards_left = 1
    st_trap.vouchers = ["v_telescope"]
    st_trap.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=30, played_this_round=0
    )
    st_trap.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=5, played_this_round=0
    )
    st_trap.jokers = [
        make_joker("j_mail", index=1),
        make_joker("j_jolly", index=2),
        make_joker("j_cavendish", index=3),
    ]
    st_trap.targets = {"mail_rank": "Ace"}
    st_trap.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("3", "Hearts", index=2, sort_id=2),
        make_card("King", "Clubs", index=3, sort_id=3),
        make_card("King", "Diamonds", index=4, sort_id=4),
        make_card("9", "Spades", index=5, sort_id=5),
        make_card("7", "Spades", index=6, sort_id=6),
        make_card("5", "Spades", index=7, sort_id=7),
        make_card("4", "Spades", index=8, sort_id=8),
    ]
    st_trap.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=1500, mult=1.0, boss=False)
    st_trap.remaining_deck = _std_deck(exclude_n=8)
    st_trap.full_deck = list(st_trap.hand) + list(st_trap.remaining_deck)
    dec_trap = solve_hand(st_trap)
    assert dec_trap.action == "discard"
    assert 1 in dec_trap.card_indices  # Discards Mail Ace (index=1) using disjoint Pair of Kings lethal!

    # 5. Exact _push_1ab seen_1ab trap: IDENTICAL d_idxs=[2] (Purple Seal Queen) fails on lethal_plays[0]
    #    (High Card Ace needing Shoot the Moon +13 mult from held Queen) but SUCCEEDS on lethal_plays[1] (Pair of Kings)!
    st_seen = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st_seen.hands_left = 3
    st_seen.discards_left = 1
    st_seen.consumable_slots = 2
    st_seen.vouchers = ["v_telescope"]
    st_seen.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=5, chips=45, mult=5, l_chips=10, l_mult=1, played=30, played_this_round=0
    )
    st_seen.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=5, played_this_round=0
    )
    st_seen.jokers = [
        make_joker("j_shoot_the_moon", index=1),
        make_joker("j_jolly", index=2),
        make_joker("j_cavendish", index=3),
    ]
    # Hand: Ace(0), King(1), King(2), Purple-Seal Queen(3), plain 4..7(4..7)
    # High Card Ace with Q held: (45+11)*(5+13)*3 = 56*18*3 = 3024; WITHOUT Q held: 56*5*3 = 840
    # Pair of Kings WITHOUT Q held: (55+10+10)*(5+8)*3 = 75*13*3 = 2925!
    # Target = 2800 -> High Card Ace is lethal ONLY with Q held (gets +12 Telescope -> lethal_plays[0]!),
    # Pair of Kings is lethal WITHOUT Q held (lethal_plays[1]!) -> identical d_idxs=[3] fails on [0], passes on [1]!
    st_seen.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("King", "Clubs", index=2, sort_id=2),
        make_card("King", "Diamonds", index=3, sort_id=3),
        make_card("Queen", "Hearts", index=4, sort_id=4, seal="Purple"),
        make_card("4", "Spades", index=5, sort_id=5),
        make_card("5", "Hearts", index=6, sort_id=6),
        make_card("6", "Clubs", index=7, sort_id=7),
        make_card("7", "Diamonds", index=8, sort_id=8),
    ]
    st_seen.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=2800, mult=1.0, boss=False)
    st_seen.remaining_deck = _std_deck(exclude_n=8)
    st_seen.full_deck = list(st_seen.hand) + list(st_seen.remaining_deck)
    dec_seen = solve_hand(st_seen)
    assert dec_seen.action == "discard"
    assert 4 in dec_seen.card_indices  # Purple Seal Queen (index=4) discarded safely via lethal_plays[1]!


# ---------------------------------------------------------------------------
# A3b. Stage 1c perishable permanent-output jokers + exact remaining cap
# ---------------------------------------------------------------------------


def test_a3b_stage1c_perishable_permanent_output_and_exact_remaining() -> None:
    # 1. Perishable j_vagabond (perish_tally=1) STILL stall-farms permanent Tarot output!
    st_vag = base_state(deck="b_yellow", ante=3, money=3, stake=8, state_name="SELECTING_HAND")
    st_vag.hands_left = 4
    st_vag.discards_left = 0
    st_vag.consumable_slots = 2
    st_vag.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=800, mult=1.0, boss=False)
    st_vag.jokers = [
        make_joker("j_vagabond", index=1, perishable=True, perish_tally=1),
        make_joker("j_jolly", index=2),
        make_joker("j_cavendish", index=3),
    ]
    st_vag.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("2", "Clubs", index=3, sort_id=3),
        make_card("3", "Diamonds", index=4, sort_id=4),
        make_card("4", "Spades", index=5, sort_id=5),
        make_card("5", "Hearts", index=6, sort_id=6),
        make_card("7", "Clubs", index=7, sort_id=7),
        make_card("8", "Diamonds", index=8, sort_id=8),
    ]
    st_vag.remaining_deck = _std_deck(exclude_n=8)
    st_vag.full_deck = list(st_vag.hand) + list(st_vag.remaining_deck)
    dec_vag = solve_hand(st_vag)
    assert dec_vag.action == "play"
    assert dec_vag.hand_name == "High Card"  # Stalled to farm permanent Tarot from perishable Vagabond!

    # 2. Perishable self-scaling j_green_joker (perish_tally=1) does NOT stall-farm!
    st_grn = copy.deepcopy(st_vag)
    st_grn.money = 20
    st_grn.jokers[0] = make_joker("j_green_joker", index=1, ability={"mult": 10}, perishable=True, perish_tally=1)
    dec_grn = solve_hand(st_grn)
    assert dec_grn.action == "play"
    assert dec_grn.hand_name == "Pair"  # Immediate lethal, no wasted scaling on expiring Green Joker!

    # 3. Exact remaining cap (0.85 * rem < max_score < rem): visible hand stalls, hidden card blocks!
    st_cap = base_state(deck="b_yellow", ante=3, money=3, stake=8, state_name="SELECTING_HAND")
    st_cap.hands_left = 4
    st_cap.discards_left = 0
    st_cap.consumable_slots = 2
    st_cap.jokers = [
        make_joker("j_vagabond", index=1),
        make_joker("j_jolly", index=2),
        make_joker("j_joker", index=3),
    ]
    st_cap.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("2", "Clubs", index=3, sort_id=3),
        make_card("3", "Diamonds", index=4, sort_id=4),
        make_card("4", "Spades", index=5, sort_id=5),
        make_card("5", "Hearts", index=6, sort_id=6),
        make_card("7", "Clubs", index=7, sort_id=7),
        make_card("8", "Diamonds", index=8, sort_id=8),
    ]
    st_cap.remaining_deck = _std_deck(exclude_n=8)
    st_cap.full_deck = list(st_cap.hand) + list(st_cap.remaining_deck)
    hc_sc = score_hand(st_cap, [st_cap.hand[2]], st_cap.hand[:2] + st_cap.hand[3:], st_cap.jokers).max_score
    pair_sc = score_hand(st_cap, st_cap.hand[:2], st_cap.hand[2:], st_cap.jokers).min_score
    # Place remaining right above hc_sc (~1.05x hc_sc, so hc_sc > 0.85 * rem and hc_sc < rem, while Pair is lethal!)
    rem_exact = int(hc_sc * 1.08)
    assert hc_sc > rem_exact * 0.85 and hc_sc < rem_exact and pair_sc >= rem_exact
    st_cap.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=rem_exact, mult=1.0, boss=False)
    dec_vis = solve_hand(st_cap)
    assert dec_vis.action == "play"
    assert dec_vis.hand_name == "High Card"  # Exact cap allows visible 92% stall!

    # Same state with a hidden held card -> conservative 0.85x blocks the 92% stall -> plays lethal Pair!
    st_hid = copy.deepcopy(st_cap)
    st_hid.hand[7].hidden = True
    dec_hid = solve_hand(st_hid)
    assert dec_hid.action == "play"
    assert dec_hid.hand_name == "Pair"


# ---------------------------------------------------------------------------
# A3c. Phase 2 SW clear_p >= 0.995 econ discard hysteresis waiver
# ---------------------------------------------------------------------------


def test_a3c_phase2_sw_waives_hysteresis_on_direct_econ_discard(monkeypatch: pytest.MonkeyPatch) -> None:
    """With shadow_weights + clear_p >= 0.995, direct econ discard (Mail/Purple) waives sw_disc_hyst=0.008."""
    import balatro_ai.solver.hand_solver as hs_mod

    st = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st.hands_left = 3
    st.discards_left = 2
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=3000, mult=1.0, boss=False)
    st.targets = {"mail_rank": "7"}
    st.jokers = [
        make_joker("j_mail", index=1),
        make_joker("j_jolly", index=2),
    ]
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("7", "Clubs", index=3, sort_id=3),  # Mail target (0-based idx 2)
        make_card("2", "Diamonds", index=4, sort_id=4),
        make_card("3", "Spades", index=5, sort_id=5),
        make_card("4", "Hearts", index=6, sort_id=6),
        make_card("5", "Clubs", index=7, sort_id=7),
        make_card("6", "Diamonds", index=8, sort_id=8),
    ]
    st.remaining_deck = _std_deck(exclude_n=8)
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    # Stub rollout so play util = 1.005, Mail discard util = 1.009 (+0.004 margin < 0.008 old hysteresis!),
    # and non-econ discard util = 1.009 (must STILL be blocked by sw_disc_hyst >= 0.008!).
    def _fake_rollout(
        state: Any, action_type: str, p_tuple: Any, d_idxs: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if action_type == "play":
            return (1.005, 1.0, 2000.0, 2200.0, 1.0)
        return (1.009, 1.0, 2000.0, 2200.0, 1.0)

    monkeypatch.setattr(hs_mod, "_rollout_remaining_blind", _fake_rollout)
    sw = {"blue_seal_val": 4.0, "purple_seal_val": 3.0, "gold_card_val": 2.0, "mult_val": 1.0, "chips_val": 0.2, "xmult_val": 15.0}

    # With Mail target in hand -> direct econ discard waives sw_disc_hyst -> chooses discard!
    dec_mail = solve_hand(st, shadow_weights=sw)
    assert dec_mail.action == "discard"
    assert 3 in dec_mail.card_indices

    # Without Mail / Purple / Trading / Faceless / Castle / Yorick -> speculative discard keeps sw_disc_hyst >= 0.008 -> plays!
    st_no_econ = copy.deepcopy(st)
    st_no_econ.targets = {}
    st_no_econ.jokers = [make_joker("j_jolly", index=1)]
    dec_no_econ = solve_hand(st_no_econ, shadow_weights=sw)
    assert dec_no_econ.action == "play"

    # Expiring Castle (perish_tally == 1) MUST NOT waive hysteresis!
    st_exp_cas = copy.deepcopy(st_no_econ)
    st_exp_cas.targets = {"castle_suit": "Clubs"}
    st_exp_cas.jokers = [
        make_joker("j_castle", index=1, perishable=True, perish_tally=1),
        make_joker("j_jolly", index=2),
    ]
    dec_exp_cas = solve_hand(st_exp_cas, shadow_weights=sw)
    assert dec_exp_cas.action == "play"


# ---------------------------------------------------------------------------
# A4. in_round.py (<=120 LOC) & bellman_combat.py (H==1 D>0, should_hold, blue_unb)
# ---------------------------------------------------------------------------


def test_a4_in_round_loc_and_ast_imports() -> None:
    path = _REPO_ROOT / "balatro_ai/solver_v2/in_round.py"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 120, f"in_round.py LOC {len(lines)} > 120 hard cap"
    for mod in _imported_modules(path):
        for bad in _FORBIDDEN_IMPORTS:
            assert mod != bad and not mod.startswith(bad + "."), f"Forbidden import {mod!r}"


def test_a4_h1_d_gt_0_no_premature_nonlethal_burn_and_lethal_fires() -> None:
    """When H==1 and D>0, non-lethal boost is disabled (holds for discards), while 1-shot lethal still fires."""
    ctx = _ctx()
    # Non-lethal c_empress on H=1, D=2 with strong Pair deck (high p_b) and weak High Card hand -> should HOLD!
    st = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SELECTING_HAND")
    st.round = 7
    st.hands_left = 1
    st.discards_left = 2
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=2400, mult=1.0, boss=False)
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, played_this_round=0
    )
    st.jokers = [
        make_joker("j_jolly", index=1),
        make_joker("j_cavendish", index=2),
    ]
    # Current hand has NO pair (all distinct low cards), while remaining_deck has tons of Aces/Kings to easily hit Pair!
    st.hand = [
        make_card("2", "Spades", index=1, sort_id=1),
        make_card("3", "Hearts", index=2, sort_id=2),
        make_card("4", "Clubs", index=3, sort_id=3),
        make_card("5", "Diamonds", index=4, sort_id=4),
        make_card("7", "Spades", index=5, sort_id=5),
        make_card("8", "Hearts", index=6, sort_id=6),
        make_card("9", "Clubs", index=7, sort_id=7),
        make_card("10", "Diamonds", index=8, sort_id=8),
    ]
    st.remaining_deck = (
        [make_card("Ace", s, index=20 + i, sort_id=20 + i) for i, s in enumerate(["Spades", "Hearts", "Clubs", "Diamonds"] * 3)]
        + [make_card("King", s, index=40 + i, sort_id=40 + i) for i, s in enumerate(["Spades", "Hearts", "Clubs", "Diamonds"] * 3)]
    )
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    st.consumables = [
        ConsumableCard(index=1, key="c_empress", set="Tarot", name="The Empress", min_highlighted=1, max_highlighted=2, can_use=True)
    ]
    # Verify c_empress is NOT immediate 1-shot lethal on current High Card hand
    imm0 = best_hand_imm_score(st)[0]
    assert imm0 < 2400.0
    assert decide_in_round_consumable(st, ctx) is None
    assert decide_in_round_consumable_v4(st, ctx) is None

    # Immediate 1-shot lethal with c_empress STILL fires even on H=1, D=2!
    st_leth = copy.deepcopy(st)
    st_leth.blind.chips_needed = int(imm0 * 1.5)  # Empress (+4/+4 mult -> +8 mult * 3x Cavendish) makes current hand lethal!
    act_v2 = decide_in_round_consumable(st_leth, ctx)
    act_v4 = decide_in_round_consumable_v4(st_leth, ctx)
    assert act_v2 is not None and act_v2.action == "use"
    assert act_v4 is not None and act_v4.action == "use"


def test_a4_bellman_v4_should_hold_tarot_and_wait_skipped_blocks_unblock_sell() -> None:
    """On non-terminal blinds, bellman_combat.py holds tarots via should_hold_in_round_tarot & blocks unblock-sell."""
    ctx = _ctx()
    st = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SELECTING_HAND")
    st.round = 10
    st.hands_left = 3
    st.discards_left = 2
    st.consumable_slots = 1  # Full slot + Purple Seal in hand -> would test unblock-sell if wait_skipped didn't block!
    st.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=15000, mult=1.5, boss=False)
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, played_this_round=0
    )
    st.jokers = [
        make_joker("j_acrobat", index=1),
        make_joker("j_jolly", index=2),
        make_joker("j_green_joker", index=3, ability={"mult": 25.0}),
    ]
    st.hand = [
        make_card("2", "Spades", index=1, sort_id=1, seal="Purple"),
        make_card("3", "Hearts", index=2, sort_id=2),
        make_card("4", "Clubs", index=3, sort_id=3),
        make_card("5", "Diamonds", index=4, sort_id=4),
        make_card("7", "Spades", index=5, sort_id=5),
        make_card("8", "Hearts", index=6, sort_id=6),
        make_card("9", "Clubs", index=7, sort_id=7),
        make_card("10", "Diamonds", index=8, sort_id=8),
    ]
    st.remaining_deck = [
        make_card("King", "Spades", index=20 + i, sort_id=20 + i, enhancement="m_glass", edition="polychrome", seal="Red")
        for i in range(4)
    ] + _std_deck(exclude_n=12)
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    st.consumables = [
        ConsumableCard(index=1, key="c_death", set="Tarot", name="Death", min_highlighted=2, max_highlighted=2, can_use=True)
    ]
    # Non-terminal with better Glass Poly Red Seal King in deck + Purple Seal full slot: must HOLD c_death (no use, no unblock-sell)!
    assert decide_in_round_consumable_v4(st, ctx) is None


def test_a4_blue_unb_full_hand_steel_and_blackboard_physics() -> None:
    """blue_unb alt-play scores against FULL state.hand so Steel/Baron Blue Seal counts and Red Blackboard doesn't spoof."""
    ctx = _ctx()

    # 1. Steel Blue Seal King: best_pi is a 5-card Flush using the Steel Blue Seal King,
    #    while an alternate Pair omitting it is lethal ONLY because the Steel Blue Seal King stays held (1.5x)!
    st_steel = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SELECTING_HAND")
    st_steel.round = 7
    st_steel.hands_left = 3
    st_steel.discards_left = 0
    st_steel.consumable_slots = 1
    st_steel.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, played_this_round=0
    )
    st_steel.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=3, played_this_round=0
    )
    st_steel.jokers = [
        make_joker("j_baron", index=1, ability={"extra": 1.5}),
        make_joker("j_joker", index=2),
    ]
    # Hand: Steel Blue Seal King of Spades (index 1) + 4 other Spades (making a big Flush) + Pair of 8s (8S, 8H)
    st_steel.hand = [
        make_card("King", "Spades", index=1, sort_id=1, enhancement="m_steel", seal="Blue"),
        make_card("Ace", "Spades", index=2, sort_id=2),
        make_card("10", "Spades", index=3, sort_id=3),
        make_card("8", "Spades", index=4, sort_id=4),
        make_card("8", "Hearts", index=5, sort_id=5),
        make_card("4", "Spades", index=6, sort_id=6),
        make_card("3", "Clubs", index=7, sort_id=7),
        make_card("2", "Diamonds", index=8, sort_id=8),
    ]
    st_steel.remaining_deck = _std_deck(exclude_n=8)
    st_steel.full_deck = list(st_steel.hand) + list(st_steel.remaining_deck)
    # Compute Pair score WITHOUT Steel+Baron King vs WITH Steel+Baron King held
    sc_pair_no_king = score_hand(st_steel, [st_steel.hand[3], st_steel.hand[4]], [st_steel.hand[i] for i in (1, 2, 5, 6, 7)], st_steel.jokers).expected_score
    sc_pair_with_king = score_hand(st_steel, [st_steel.hand[3], st_steel.hand[4]], [st_steel.hand[i] for i in (0, 1, 2, 5, 6, 7)], st_steel.jokers).expected_score
    sc_flush_with_king = best_hand_imm_score(st_steel)
    assert 0 in sc_flush_with_king[1]  # best_pi plays the Blue Seal King in the Flush!
    assert sc_pair_no_king < sc_pair_with_king
    # Set target strictly between sc_pair_no_king and sc_pair_with_king!
    rem_steel = int((sc_pair_no_king + sc_pair_with_king) * 0.5)
    st_steel.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=rem_steel, mult=1.0, boss=False)
    st_steel.consumables = [
        ConsumableCard(index=1, key="c_mars", set="Planet", name="Mars", can_use=True, sell_cost=1)
    ]

    ok_steel, alt_pi = _has_lethal_blue_hold(st_steel, float(rem_steel))
    assert ok_steel is True
    assert 0 not in alt_pi

    act_v2_s = decide_in_round_consumable(st_steel, ctx)
    act_v4_s = decide_in_round_consumable_v4(st_steel, ctx)
    assert act_v2_s is not None and act_v2_s.action in ("sell", "use")
    assert act_v4_s is not None and act_v4_s.action in ("sell", "use")

    # 2. Blackboard Red Blue Seal: best_pi plays the Heart Blue Seal (clearing all Reds -> 3x Blackboard lethal!),
    #    whereas holding the Heart Blue Seal breaks Blackboard (< rem)! Must NOT falsely report lethal Blue hold!
    st_bb = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SELECTING_HAND")
    st_bb.round = 7
    st_bb.hands_left = 3
    st_bb.discards_left = 0
    st_bb.consumable_slots = 1
    st_bb.jokers = [
        make_joker("j_jolly", index=1),
        make_joker("j_blackboard", index=2),
    ]
    st_bb.hand = [
        make_card("King", "Hearts", index=1, sort_id=1, seal="Blue"),  # ONLY red card!
        make_card("Ace", "Spades", index=2, sort_id=2),
        make_card("Ace", "Clubs", index=3, sort_id=3),
        make_card("9", "Spades", index=4, sort_id=4),
        make_card("7", "Clubs", index=5, sort_id=5),
        make_card("5", "Spades", index=6, sort_id=6),
        make_card("3", "Clubs", index=7, sort_id=7),
        make_card("2", "Spades", index=8, sort_id=8),
    ]
    st_bb.remaining_deck = _std_deck(exclude_n=8)
    st_bb.full_deck = list(st_bb.hand) + list(st_bb.remaining_deck)
    sc_bb_play_red = score_hand(st_bb, [st_bb.hand[0], st_bb.hand[1], st_bb.hand[2]], st_bb.hand[3:], st_bb.jokers).expected_score
    sc_bb_hold_red = score_hand(st_bb, [st_bb.hand[1], st_bb.hand[2]], [st_bb.hand[0]] + st_bb.hand[3:], st_bb.jokers).expected_score
    assert sc_bb_play_red > sc_bb_hold_red * 2.5
    rem_bb = int((sc_bb_hold_red + sc_bb_play_red) * 0.5)
    st_bb.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=rem_bb, mult=1.0, boss=False)

    ok_bb, _ = _has_lethal_blue_hold(st_bb, float(rem_bb))
    assert ok_bb is False
    # With full consumable slot + junk c_lovers, neither V2 nor V4 falsely sells c_lovers for phantom Blue Seal unblock!
    st_bb.consumables = [
        ConsumableCard(index=1, key="c_lovers", set="Tarot", name="The Lovers", min_highlighted=1, max_highlighted=1, can_use=True, sell_cost=1)
    ]
    act_bb_v2 = decide_in_round_consumable(st_bb, ctx)
    act_bb_v4 = decide_in_round_consumable_v4(st_bb, ctx)
    assert act_bb_v2 is None or act_bb_v2.action != "sell"
    assert act_bb_v4 is None or act_bb_v4.action != "sell"


def test_engine_zero_old_backup_files() -> None:
    """Hard CI invariant: ZERO .old* backup files in balatro_ai/engine/."""
    old_files = list((_REPO_ROOT / "balatro_ai/engine").glob("*.old*"))
    assert len(old_files) == 0, f"Unexpected backup files in balatro_ai/engine: {old_files}"


def test_a3a_stage1b_opportunity_cost_blocks_ox_wipe_glass_blue_and_rtb() -> None:
    """Adversarial Stage 1b: never destroy lethal_plays[0] for a downgrade that wipes Ox $30, forfeits Blue+2xGlass, or resets RTB."""
    # 1. Live repro: $30 Ox wipe for ~$1 Gold dig -> MUST keep clean Flush (play or discard only non-Flush cards!)
    st_ox = base_state(deck="b_yellow", ante=4, money=30, stake=8, state_name="SELECTING_HAND")
    st_ox.hands_left = 3
    st_ox.discards_left = 1
    st_ox.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=1200, mult=2.0, boss=True)
    st_ox.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=25, played_this_round=0
    )
    st_ox.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=4, played_this_round=0
    )
    st_ox.jokers = [
        make_joker("j_jolly", index=1),
        make_joker("j_cavendish", index=2),
    ]
    # 5 Spades (clean non-Ox lethal Flush) + Pair of Aces (Ox-wiping lethal Pair, overlaps Ace of Spades)
    # Only 1 Gold card in remaining_deck (~$1 dig EV): discarding Flush Spades for 5-card dig would force Ox-wiping Pair!
    st_ox.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("King", "Spades", index=3, sort_id=3),
        make_card("Queen", "Spades", index=4, sort_id=4),
        make_card("9", "Spades", index=5, sort_id=5),
        make_card("7", "Spades", index=6, sort_id=6),
        make_card("4", "Clubs", index=7, sort_id=7),
        make_card("3", "Diamonds", index=8, sort_id=8),
    ]
    st_ox.remaining_deck = _std_deck(exclude_n=12) + [
        make_card("10", "Hearts", index=250, sort_id=250, enhancement="m_gold")
    ]
    st_ox.full_deck = list(st_ox.hand) + list(st_ox.remaining_deck)
    dec_ox = solve_hand(st_ox)
    if dec_ox.action == "discard":
        # May only discard non-Flush cards ({2, 7, 8}), NEVER break the clean Flush {1, 3, 4, 5, 6}!
        assert set(dec_ox.card_indices).isdisjoint({1, 3, 4, 5, 6})
    else:
        assert dec_ox.hand_name == "Flush"

    # 2. Live repro: Clean Pair holding Blue Seal vs 2x Glass Flush playing the Blue Seal for +$10 Mail!
    st_gb = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st_gb.hands_left = 3
    st_gb.discards_left = 1
    st_gb.consumable_slots = 2
    st_gb.targets = {"mail_rank": "Ace"}
    st_gb.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=1800, mult=1.0, boss=False)
    st_gb.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=25, played_this_round=0
    )
    st_gb.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=3, played_this_round=0
    )
    st_gb.jokers = [
        make_joker("j_mail", index=1),
        make_joker("j_jolly", index=2),
        make_joker("j_cavendish", index=3),
    ]
    # Clean Pair of Aces (indices 1,2) holds Blue Seal 2S (index 3) and scores (70+22)*(6+8)*3 = 3864 >= 1800!
    # Discarding both Mail Aces (+$10) leaves ONLY 5-Spade Flush [3,4,5,6,7] containing Blue Seal 2S + 2x Glass Kings/Queens!
    st_gb.hand = [
        make_card("Ace", "Hearts", index=1, sort_id=1),
        make_card("Ace", "Diamonds", index=2, sort_id=2),
        make_card("2", "Spades", index=3, sort_id=3, seal="Blue"),
        make_card("King", "Spades", index=4, sort_id=4, enhancement="m_glass"),
        make_card("Queen", "Spades", index=5, sort_id=5, enhancement="m_glass"),
        make_card("9", "Spades", index=6, sort_id=6),
        make_card("7", "Spades", index=7, sort_id=7),
        make_card("4", "Clubs", index=8, sort_id=8),
    ]
    st_gb.remaining_deck = _std_deck(exclude_n=8)
    st_gb.full_deck = list(st_gb.hand) + list(st_gb.remaining_deck)
    dec_gb = solve_hand(st_gb)
    assert dec_gb.action == "play"
    assert dec_gb.hand_name == "Pair"
    assert 3 not in dec_gb.card_indices  # Preserves Blue Seal + avoids 2x Glass sacrifice!

    # 3. Hard-reject RTB reset downgrade: clean Pair of 9s (Mail targets +$10) vs face-card Pair of Kings (resets RTB)
    st_rtb = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st_rtb.hands_left = 1
    st_rtb.discards_left = 1
    st_rtb.targets = {"mail_rank": "9"}
    st_rtb.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=1200, mult=1.0, boss=False)
    st_rtb.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=20, played_this_round=0
    )
    st_rtb.jokers = [
        make_joker("j_mail", index=1),
        make_joker("j_ride_the_bus", index=2, ability={"mult": 24.0}),
        make_joker("j_cavendish", index=3),
    ]
    st_rtb.hand = [
        make_card("9", "Spades", index=1, sort_id=1),
        make_card("9", "Hearts", index=2, sort_id=2),
        make_card("King", "Clubs", index=3, sort_id=3),
        make_card("King", "Diamonds", index=4, sort_id=4),
        make_card("4", "Spades", index=5, sort_id=5),
        make_card("5", "Hearts", index=6, sort_id=6),
        make_card("6", "Clubs", index=7, sort_id=7),
        make_card("7", "Diamonds", index=8, sort_id=8),
    ]
    st_rtb.remaining_deck = _std_deck(exclude_n=8)
    st_rtb.full_deck = list(st_rtb.hand) + list(st_rtb.remaining_deck)
    dec_rtb = solve_hand(st_rtb)
    assert dec_rtb.action == "play"
    assert set(dec_rtb.card_indices) == {1, 2}


def test_a2c_cerulean_bell_trading_centralized_guard_blocks_all_single_trophy_paths() -> None:
    """Centralized add_cand guard blocks 1-card trophy forced discard from Mail, Purple, Blackboard, Hit the Road, Castle."""
    base_rest = [
        make_card("King", "Spades", index=2, sort_id=2),
        make_card("Queen", "Spades", index=3, sort_id=3),
        make_card("10", "Clubs", index=4, sort_id=4),
        make_card("9", "Spades", index=5, sort_id=5),
        make_card("8", "Clubs", index=6, sort_id=6),
        make_card("4", "Spades", index=7, sort_id=7),
        make_card("2", "Clubs", index=8, sort_id=8),
    ]

    def _run_case(forced_card: Any, extra_joker: str, targets: dict[str, Any] | None = None) -> List[tuple[int, ...]]:
        st = base_state(deck="b_yellow", ante=8, money=10, stake=8, state_name="SELECTING_HAND")
        st.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=100000, mult=2.0, boss=True)
        st.discards_left = 2
        st.discards_used = 0
        st.consumable_slots = 2
        st.targets = dict(targets or {})
        st.jokers = [
            make_joker("j_trading", index=1),
            make_joker(extra_joker, index=2),
        ]
        fc = copy.copy(forced_card)
        fc.forced_selection = True
        st.hand = [fc] + [copy.copy(c) for c in base_rest]
        st.full_deck = list(st.hand) + _std_deck(exclude_n=8)
        return _candidate_discards(st, primary_hand="Pair")

    # 1. Mail target on forced Steel Ace
    c_mail = _run_case(make_card("Ace", "Spades", index=1, sort_id=1, enhancement="m_steel"), "j_mail", {"mail_rank": "Ace"})
    assert (0,) not in c_mail
    assert any(0 in d and len(d) >= 2 for d in c_mail)

    # 2. Purple Seal on forced card
    c_purp = _run_case(make_card("5", "Clubs", index=1, sort_id=1, seal="Purple"), "j_joker")
    assert (0,) not in c_purp
    assert any(0 in d and len(d) >= 2 for d in c_purp)

    # 3. Blackboard single red card on forced Gold Heart
    c_bb = _run_case(make_card("King", "Hearts", index=1, sort_id=1, enhancement="m_gold"), "j_blackboard")
    assert (0,) not in c_bb
    assert any(0 in d and len(d) >= 2 for d in c_bb)

    # 4. Hit the Road on forced Polychrome Jack
    c_htr = _run_case(make_card("Jack", "Spades", index=1, sort_id=1, edition="polychrome"), "j_hit_the_road")
    assert (0,) not in c_htr
    assert any(0 in d and len(d) >= 2 for d in c_htr)

    # 5. Castle suit on forced Steel Diamond (only Diamond in hand!)
    c_cas = _run_case(make_card("7", "Diamonds", index=1, sort_id=1, enhancement="m_steel"), "j_castle", {"castle_suit": "Diamonds"})
    assert (0,) not in c_cas
    assert any(0 in d and len(d) >= 2 for d in c_cas)


def test_a2b_lethal_tail_ox_vagabond_and_debt_consistency() -> None:
    """Minor polish: lethal_tail ox_penalize matches A2a (skips Vagabond <= $6 and $0/debt)."""
    for money, use_vag in ((5, True), (0, False), (-8, False)):
        st = base_state(deck="b_yellow", ante=4, money=money, stake=8, state_name="SELECTING_HAND")
        st.hands_left = 3
        st.discards_left = 0
        st.consumable_slots = 2
        st.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=1200, mult=2.0, boss=True)
        st.hands["Pair"] = HandInfo(
            name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=25, played_this_round=0
        )
        st.jokers = [
            make_joker("j_jolly", index=1),
            make_joker("j_cavendish", index=2),
        ] + ([make_joker("j_vagabond", index=3)] if use_vag else [])
        st.hand = [
            make_card("Ace", "Spades", index=1, sort_id=1, seal="Blue"),
            make_card("Ace", "Hearts", index=2, sort_id=2),
            make_card("Ace", "Clubs", index=3, sort_id=3),
            make_card("King", "Spades", index=4, sort_id=4),
            make_card("King", "Hearts", index=5, sort_id=5),
            make_card("Queen", "Spades", index=6, sort_id=6),
            make_card("Jack", "Spades", index=7, sort_id=7),
            make_card("9", "Spades", index=8, sort_id=8),
        ]
        st.remaining_deck = _std_deck(exclude_n=8)
        st.full_deck = list(st.hand) + list(st.remaining_deck)
        cands = _screen_candidate_plays(st, 1200.0, "Pair")
        assert any(
            res.min_score >= 1200.0 and res.hand_name == "Pair" and 0 not in set(idxs)
            for idxs, _, _, res in cands
        )
