"""Focused Wave 14 combat physics tests (pure Balatro game physics + Cython/Python 0.00e+00 parity)."""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional

import pytest

from balatro_ai.engine import _fast_core, py_fast_core
from balatro_ai.engine.cards import (
    RANK_BASE_CHIPS,
    RANK_TO_ID,
    BlindInfo,
    GameState,
    HandInfo,
    JokerCard,
    PlayingCard,
)
from balatro_ai.engine.poker import HAND_ORDER
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver import hand_solver
from balatro_ai.solver.hand_candidates import _fast_best_play_on_sim_hand
from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
from balatro_ai.solver.hand_solver import _select_stage2_rollout_k, solve_hand
from balatro_ai.solver.joker_order import (
    optimize_joker_order,
    optimize_lethal_joker_order,
    optimize_play_and_joker_order,
)
from balatro_ai.solver_v2.fast_sim import evaluate_combat


_BASE_HAND_STATS = {
    "Flush Five": (160, 16, 50, 3, False),
    "Flush House": (140, 14, 40, 4, False),
    "Five of a Kind": (120, 12, 35, 3, False),
    "Straight Flush": (100, 8, 40, 4, True),
    "Four of a Kind": (60, 7, 30, 3, True),
    "Full House": (40, 4, 25, 2, True),
    "Flush": (35, 4, 15, 2, True),
    "Straight": (30, 4, 30, 3, True),
    "Three of a Kind": (30, 3, 20, 2, True),
    "Two Pair": (20, 2, 20, 1, True),
    "Pair": (10, 2, 15, 1, True),
    "High Card": (5, 1, 10, 1, True),
}


def _card(
    idx: int,
    rank: str,
    suit: str,
    *,
    enhancement: str = "none",
    edition: Optional[str] = None,
    seal: Optional[str] = None,
    bonus_chips: int = 0,
    debuff: bool = False,
    hidden: bool = False,
    forced_selection: bool = False,
    played_this_ante: bool = False,
) -> PlayingCard:
    rid = RANK_TO_ID[rank]
    return PlayingCard(
        index=idx,
        sort_id=idx,
        rank=rank,
        rank_id=rid,
        suit=suit,
        base_chips=RANK_BASE_CHIPS[rid],
        bonus_chips=bonus_chips,
        enhancement=enhancement,
        edition=edition,
        seal=seal,
        debuff=debuff,
        hidden=hidden,
        forced_selection=forced_selection,
        played_this_ante=played_this_ante,
    )


def _stone(
    idx: int,
    *,
    edition: Optional[str] = None,
    seal: Optional[str] = None,
    bonus_chips: int = 0,
    debuff: bool = False,
) -> PlayingCard:
    return PlayingCard(
        index=idx,
        sort_id=idx,
        rank="2",
        rank_id=2,
        suit="Spades",
        base_chips=0,
        bonus_chips=bonus_chips,
        enhancement="m_stone",
        edition=edition,
        seal=seal,
        debuff=debuff,
    )


def _make_hands(overrides: Optional[Dict[str, tuple[int, int, int]]] = None) -> Dict[str, HandInfo]:
    out: Dict[str, HandInfo] = {}
    ov = overrides or {}
    for hn in HAND_ORDER:
        c, m, lc, lm, vis = _BASE_HAND_STATS[hn]
        if hn in ov:
            lv, ch, mu = ov[hn]
            out[hn] = HandInfo(name=hn, visible=True, level=lv, chips=ch, mult=mu, l_chips=lc, l_mult=lm, played=lv)
        else:
            out[hn] = HandInfo(name=hn, visible=vis, level=1, chips=c, mult=m, l_chips=lc, l_mult=lm, played=0)
    return out


def _make_state(
    *,
    state_name: str = "SELECTING_HAND",
    ante: int = 4,
    rnd: int = 10,
    money: int = 15,
    stake: int = 8,
    hands_left: int = 3,
    discards_left: int = 2,
    hand_size: int = 8,
    chips: int = 0,
    chips_needed: int = 2000,
    blind: Optional[BlindInfo] = None,
    jokers: Optional[List[JokerCard]] = None,
    hand: Optional[List[PlayingCard]] = None,
    remaining_deck: Optional[List[PlayingCard]] = None,
    full_deck: Optional[List[PlayingCard]] = None,
    hand_overrides: Optional[Dict[str, tuple[int, int, int]]] = None,
) -> GameState:
    h_list = list(hand or [])
    r_list = list(remaining_deck or [])
    fd_list = list(full_deck) if full_deck is not None else (h_list + r_list)
    bl = blind if blind is not None else BlindInfo(
        key="bl_big", name="Big Blind", chips_needed=chips_needed, mult=1.5, boss=False
    )
    st = GameState.from_dict({
        "state_name": state_name,
        "ante": ante,
        "round": rnd,
        "money": money,
        "stake": stake,
        "deck": "b_yellow",
        "hands_left": hands_left,
        "discards_left": discards_left,
        "base_hands": 4,
        "base_discards": 2,
        "hand_size": hand_size,
        "chips": chips,
        "profile_name": "HEADLESS",
        "joker_slots": 5,
        "consumable_slots": 2,
    })
    st.blind = bl
    st.jokers = list(jokers or [])
    st.hand = h_list
    st.remaining_deck = r_list
    st.full_deck = fd_list
    st.hands = _make_hands(hand_overrides)
    st.starting_deck_size = len(fd_list) or 52
    st.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": int(chips_needed * 0.7)},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Current", "chips_needed": chips_needed},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": int(chips_needed * 2.5)},
    }
    return st


# ---------------------------------------------------------------------------
# (a) Priority 1: Live-Hand + remaining_deck Conditioning & 0.00e+00 Parity
# ---------------------------------------------------------------------------
def test_live_hand_steel_conditioning_and_exact_fc_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """G8VAL_0012-style: 3 held Steel vs copying 4th Steel jumps p_next dramatically with exact 0.00e+00 FC parity."""
    base_rem = [
        _card(20 + i, r, s)
        for i, (r, s) in enumerate(
            [
                ("2", "Spades"), ("3", "Hearts"), ("4", "Clubs"), ("5", "Diamonds"),
                ("6", "Spades"), ("7", "Hearts"), ("8", "Clubs"), ("9", "Diamonds"),
                ("10", "Spades"), ("2", "Hearts"), ("3", "Clubs"), ("4", "Diamonds"),
                ("5", "Spades"), ("6", "Hearts"), ("7", "Clubs"), ("8", "Diamonds"),
                ("9", "Spades"), ("10", "Hearts"), ("2", "Clubs"), ("3", "Diamonds"),
                ("4", "Spades"), ("5", "Hearts"), ("6", "Clubs"), ("7", "Diamonds"),
            ]
        )
    ]
    hand_3_steel = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs", enhancement="m_steel"),
        _card(4, "Queen", "Diamonds", enhancement="m_steel"),
        _card(5, "Jack", "Spades", enhancement="m_steel"),
        _card(6, "8", "Hearts"),
        _card(7, "6", "Clubs"),
        _card(8, "4", "Diamonds"),
    ]
    hand_4_steel = list(hand_3_steel[:5]) + [
        _card(6, "King", "Hearts", enhancement="m_steel"),
        hand_3_steel[6],
        hand_3_steel[7],
    ]
    jokers = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})]
    h_ov = {"Pair": (5, 70, 6), "High Card": (3, 25, 3)}
    # 1 hand left, chips already scored = 400:
    # Pair of Aces = (70+22) = 92 chips.
    # 3 held Steel: mult = 6 * 1.5^3 + 10 = 30.25 -> score ~ 2783 (+400 = 3183)
    # 4 held Steel: mult = 6 * 1.5^4 + 10 = 40.375 -> score ~ 3714 (+400 = 4114)
    target = 3500
    st3 = _make_state(
        hands_left=1, discards_left=0, chips=400, chips_needed=target,
        jokers=jokers, hand=hand_3_steel, remaining_deck=base_rem, hand_overrides=h_ov,
    )
    st4 = _make_state(
        hands_left=1, discards_left=0, chips=400, chips_needed=target,
        jokers=jokers, hand=hand_4_steel, remaining_deck=base_rem, hand_overrides=h_ov,
    )

    tr3_c, ha3_c = _fast_core.fast_simulate_blind_trajectories(st3, jokers, "Pair", float(target), 16)
    tr3_p, ha3_p = py_fast_core._py_simulate_blind_trajectories(st3, jokers, "Pair", float(target), 16)
    tr4_c, ha4_c = _fast_core.fast_simulate_blind_trajectories(st4, jokers, "Pair", float(target), 16)
    tr4_p, ha4_p = py_fast_core._py_simulate_blind_trajectories(st4, jokers, "Pair", float(target), 16)

    assert ha3_c == ha3_p == 1
    assert ha4_c == ha4_p == 1
    assert tr3_c == tr3_p, f"3-Steel FC=1 vs FC=0 mismatch:\nC={tr3_c[:3]}\nP={tr3_p[:3]}"
    assert tr4_c == tr4_p, f"4-Steel FC=1 vs FC=0 mismatch:\nC={tr4_c[:3]}\nP={tr4_p[:3]}"
    assert tr4_c[0][0] > tr3_c[0][0] + 600.0, f"4th Steel in live hand must jump Hand-0 score: {tr3_c[0][0]} -> {tr4_c[0][0]}"

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    ev3_c = evaluate_combat(st3, n_samples=16)
    ev4_c = evaluate_combat(st4, n_samples=16)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    ev3_p = evaluate_combat(st3, n_samples=16)
    ev4_p = evaluate_combat(st4, n_samples=16)

    assert ev3_c.p_next == ev3_p.p_next
    assert ev4_c.p_next == ev4_p.p_next
    assert ev3_c.mean_next == ev3_p.mean_next
    assert ev4_c.mean_next == ev4_p.mean_next
    assert ev4_c.p_next > ev3_c.p_next + 0.50, f"Copying 4th Steel must jump p_next dramatically: {ev3_c.p_next} -> {ev4_c.p_next}"

    # Verify _fast_sim_ignore_live_hand=True falls back to full-deck shuffling with exact parity
    st4_ign = copy.copy(st4)
    st4_ign._fast_sim_ignore_live_hand = True  # type: ignore[attr-defined]
    tri_c, hai_c = _fast_core.fast_simulate_blind_trajectories(st4_ign, jokers, "Pair", float(target), 12)
    tri_p, hai_p = py_fast_core._py_simulate_blind_trajectories(st4_ign, jokers, "Pair", float(target), 12)
    assert hai_c == hai_p == 4
    assert tri_c == tri_p
    assert tri_c[0][0] != tr4_c[0][0]

    # Verify SHOP state remains 100% full-deck bit-identical even if hand is populated
    st_shop = copy.copy(st4)
    st_shop.state_name = "SHOP"
    st_shop_nohand = copy.copy(st_shop)
    st_shop_nohand.hand = []
    trs1_c, _ = _fast_core.fast_simulate_blind_trajectories(st_shop, jokers, "Pair", float(target), 12)
    trs2_c, _ = _fast_core.fast_simulate_blind_trajectories(st_shop_nohand, jokers, "Pair", float(target), 12)
    trs1_p, _ = py_fast_core._py_simulate_blind_trajectories(st_shop, jokers, "Pair", float(target), 12)
    assert trs1_c == trs2_c == trs1_p


def test_live_hand_manacle_topup_and_empty_remaining_deck_parity() -> None:
    """Mid-round len(hand) < hand_size draws extra cards from shuffled draw_pile; empty remaining_deck never crashes."""
    jokers = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})]
    # Case 1: len(hand) == 7 < hand_size == 8 (e.g. post-Luchador vs The Manacle) with Steel card in draw_pile
    hand7 = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "9", "Clubs"), _card(4, "8", "Diamonds"),
        _card(5, "7", "Spades"), _card(6, "6", "Hearts"), _card(7, "5", "Clubs"),
    ]
    rem_steel = [_card(10 + i, "King", "Diamonds", enhancement="m_steel") for i in range(6)]
    st_man = _make_state(
        hands_left=2, discards_left=0, hand_size=8, chips_needed=3000,
        jokers=jokers, hand=hand7, remaining_deck=rem_steel, hand_overrides={"Pair": (4, 55, 5)},
    )
    st_man7 = copy.deepcopy(st_man)
    st_man7.hand_size = 7
    tr8_c, ha8_c = _fast_core.fast_simulate_blind_trajectories(st_man, jokers, "Pair", 3000.0, 12)
    tr8_p, ha8_p = py_fast_core._py_simulate_blind_trajectories(st_man, jokers, "Pair", 3000.0, 12)
    tr7_c, _ = _fast_core.fast_simulate_blind_trajectories(st_man7, jokers, "Pair", 3000.0, 12)
    assert ha8_c == ha8_p == 2
    assert tr8_c == tr8_p, f"Manacle top-up FC=1 vs FC=0 mismatch:\nC={tr8_c[:3]}\nP={tr8_p[:3]}"
    # Extra drawn Steel card raises Hand-0 score strictly above hand_size=7
    assert tr8_c[0][0] > tr7_c[0][0], f"Expected +1 top-up draw from remaining_deck to raise score: {tr8_c[0][0]} vs {tr7_c[0][0]}"

    # Case 2: Exhausted remaining_deck=[] with hands_left=3, discards_left=2 (must never crash, 0.00e+00 parity)
    st_empty = _make_state(
        hands_left=3, discards_left=2, hand_size=8, chips=200, chips_needed=4000,
        jokers=jokers, hand=hand7[:4], remaining_deck=[], full_deck=hand7[:4],
    )
    tre_c, hae_c = _fast_core.fast_simulate_blind_trajectories(st_empty, jokers, "Pair", 4000.0, 10)
    tre_p, hae_p = py_fast_core._py_simulate_blind_trajectories(st_empty, jokers, "Pair", 4000.0, 10)
    assert hae_c == hae_p == 3
    assert tre_c == tre_p, f"Empty remaining_deck FC=1 vs FC=0 mismatch:\nC={tre_c[:3]}\nP={tre_p[:3]}"
    assert len(tre_c[0]) == 3 and tre_c[0][0] > 0.0


# ---------------------------------------------------------------------------
# (b) Priority 4: Stone Card Attachment + Flush Five/House/SF + H>=2 Lethal
# ---------------------------------------------------------------------------
def test_stone_card_attachment_all_backends_and_half_joker_physics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stone attachment works in _fast_best_play_on_sim_hand, _fast_core, py_fast_core, and respects j_half via pure score_hand."""
    hand_st = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _stone(3),
        _stone(4),
        _card(5, "7", "Clubs"),
        _card(6, "5", "Diamonds"),
        _card(7, "3", "Spades"),
        _card(8, "2", "Hearts"),
    ]
    rem_plain = [_card(20 + i, "4", "Clubs") for i in range(12)]

    # 1. Normal joker: attaches BOTH un-debuffed Stone cards (+100 chips) to Pair of Aces
    j_norm = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})]
    st_norm = _make_state(hands_left=2, discards_left=0, jokers=j_norm, hand=hand_st, remaining_deck=rem_plain)
    best_p, _, best_res = _fast_best_play_on_sim_hand(st_norm, hand_st, j_norm, 5000.0, "Pair")
    assert sum(1 for c in best_p if c.is_stone) == 2 and best_res.hand_name == "Pair", (
        f"Expected Pair + 2 Stones attached, got {[ (c.rank, c.enhancement) for c in best_p ]}"
    )
    bare_res = score_hand(st_norm, hand_st[:2], hand_st[2:], j_norm)
    assert best_res.expected_score > bare_res.expected_score

    # Verify trajectory simulator FC=1 == FC=0 exact parity and Stone attachment gain
    tr_n_c, _ = _fast_core.fast_simulate_blind_trajectories(st_norm, j_norm, "Pair", 5000.0, 10)
    tr_n_p, _ = py_fast_core._py_simulate_blind_trajectories(st_norm, j_norm, "Pair", 5000.0, 10)
    assert tr_n_c == tr_n_p
    assert tr_n_c[0][0] == pytest.approx(float(best_res.expected_score), abs=1e-6)

    # Also verify The Psychic (==5 cards) attaches both Stone cards (+100 chips) with exact FC parity
    st_psy = copy.deepcopy(st_norm)
    st_psy.blind = BlindInfo(key="bl_psychic", name="The Psychic", chips_needed=5000, mult=2.0, debuff={"h_size_ge": 5}, boss=True)
    psy_p, _, psy_res = _fast_best_play_on_sim_hand(st_psy, hand_st, j_norm, 5000.0, "Pair")
    assert len(psy_p) == 5 and sum(1 for c in psy_p if c.is_stone) == 2
    tr_p_c, _ = _fast_core.fast_simulate_blind_trajectories(st_psy, j_norm, "Pair", 5000.0, 8, boss_blind=st_psy.blind)
    tr_p_p, _ = py_fast_core._py_simulate_blind_trajectories(st_psy, j_norm, "Pair", 5000.0, 8, boss_blind=st_psy.blind)
    assert tr_p_c == tr_p_p and tr_p_c[0][0] == pytest.approx(float(psy_res.expected_score), abs=1e-6)

    # 2a. Half Joker (<=3 cards gives +20 mult) on lv1 Pair: pure score_hand physics finds Ace + 2 Stones (116*21=2436 > Pair+1Stone 82*22=1804)!
    j_half = [JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, ability={"extra": {"mult": 20, "size": 3}})]
    st_half_lv1 = _make_state(hands_left=2, discards_left=0, jokers=j_half, hand=hand_st, remaining_deck=rem_plain)
    hp1_p, _, hp1_res = _fast_best_play_on_sim_hand(st_half_lv1, hand_st, j_half, 5000.0, "Pair")
    assert len(hp1_p) == 3 and sum(1 for c in hp1_p if c.is_stone) == 2 and hp1_res.expected_score == pytest.approx(2436.0)
    tr_h1_c, _ = _fast_core.fast_simulate_blind_trajectories(st_half_lv1, j_half, "Pair", 5000.0, 10)
    tr_h1_p, _ = py_fast_core._py_simulate_blind_trajectories(st_half_lv1, j_half, "Pair", 5000.0, 10)
    assert tr_h1_c == tr_h1_p and tr_h1_c[0][0] == pytest.approx(2436.0, abs=1e-6)

    # 2b. Half Joker on lv4 Pair (55x5): pure score_hand physics attaches ONLY 1 Stone to Pair (127*25=3175 > Ace+2Stones=2436 > Pair+2Stones=885)!
    st_half = _make_state(
        hands_left=2, discards_left=0, jokers=j_half, hand=hand_st, remaining_deck=rem_plain,
        hand_overrides={"Pair": (4, 55, 5)},
    )
    hp_p, _, hp_res = _fast_best_play_on_sim_hand(st_half, hand_st, j_half, 5000.0, "Pair")
    assert len(hp_p) == 3 and hp_res.hand_name == "Pair" and sum(1 for c in hp_p if c.is_stone) == 1, (
        f"Half Joker on lv4 Pair must attach exactly 1 Stone (len=3), got {[ (c.rank, c.enhancement) for c in hp_p ]}"
    )
    tr_h_c, _ = _fast_core.fast_simulate_blind_trajectories(st_half, j_half, "Pair", 5000.0, 10)
    tr_h_p, _ = py_fast_core._py_simulate_blind_trajectories(st_half, j_half, "Pair", 5000.0, 10)
    assert tr_h_c == tr_h_p
    assert tr_h_c[0][0] == pytest.approx(float(hp_res.expected_score), abs=1e-6)

    # 3. _rollout_remaining_blind FC=1 vs FC=0 parity with Stone cards + Half Joker
    shufs = _build_crn_shuffles(st_half, 8, allow_fast_cap=False)
    p0_res = score_hand(st_half, [hand_st[4]], [c for i, c in enumerate(hand_st) if i != 4], j_half)
    p0_tup = ((4,), [hand_st[4]], [1], p0_res)
    res_fc = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        res_fc[fc] = _rollout_remaining_blind(
            st_half, "play", p0_tup, None, shufs, "Pair", j_half,
            packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
        )
    assert res_fc["1"][0] == pytest.approx(res_fc["0"][0], abs=1e-9)
    assert res_fc["1"][1] == pytest.approx(res_fc["0"][1], abs=1e-9)
    assert res_fc["1"][2] == pytest.approx(res_fc["0"][2], abs=1e-6)


def test_flush_five_flush_house_straight_flush_detection_and_rollout_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """6+ suited cards in hand must detect Flush Five, Flush House, and Straight Flush in both Python & Cython rollout."""
    j_plain = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})]
    rem = [_card(30 + i, "2", "Clubs") for i in range(10)]

    # 1. Flush House hidden behind Ace of Hearts (6 suited Hearts: A♥, 9♥x3, 5♥x2)
    h_fh = [
        _card(1, "Ace", "Hearts"), _card(2, "9", "Hearts"), _card(3, "9", "Hearts"),
        _card(4, "9", "Hearts"), _card(5, "5", "Hearts"), _card(6, "5", "Hearts"),
        _card(7, "3", "Spades"), _card(8, "2", "Clubs"),
    ]
    st_fh = _make_state(hands_left=2, discards_left=0, jokers=j_plain, hand=h_fh, remaining_deck=rem)
    _, _, res_fh = _fast_best_play_on_sim_hand(st_fh, h_fh, j_plain, 50000.0, "Flush")
    assert res_fh.hand_name == "Flush House", f"Expected Flush House, got {res_fh.hand_name}"

    # 2. Flush Five hidden behind Ace of Hearts (6 suited Hearts: A♥, 7♥x5)
    h_f5 = [
        _card(1, "Ace", "Hearts"), _card(2, "7", "Hearts"), _card(3, "7", "Hearts"),
        _card(4, "7", "Hearts"), _card(5, "7", "Hearts"), _card(6, "7", "Hearts"),
        _card(7, "3", "Spades"), _card(8, "2", "Clubs"),
    ]
    st_f5 = _make_state(hands_left=2, discards_left=0, jokers=j_plain, hand=h_f5, remaining_deck=rem)
    _, _, res_f5 = _fast_best_play_on_sim_hand(st_f5, h_f5, j_plain, 50000.0, "Flush")
    assert res_f5.hand_name == "Flush Five", f"Expected Flush Five, got {res_f5.hand_name}"

    # 3. Straight Flush hidden behind Ace of Hearts (6 suited Hearts: A♥, 9♥, 8♥, 7♥, 6♥, 5♥)
    h_sf = [
        _card(1, "Ace", "Hearts"), _card(2, "9", "Hearts"), _card(3, "8", "Hearts"),
        _card(4, "7", "Hearts"), _card(5, "6", "Hearts"), _card(6, "5", "Hearts"),
        _card(7, "3", "Spades"), _card(8, "2", "Clubs"),
    ]
    st_sf = _make_state(hands_left=2, discards_left=0, jokers=j_plain, hand=h_sf, remaining_deck=rem)
    _, _, res_sf = _fast_best_play_on_sim_hand(st_sf, h_sf, j_plain, 50000.0, "Flush")
    assert res_sf.hand_name == "Straight Flush", f"Expected Straight Flush, got {res_sf.hand_name}"

    # Rollout FC=1 == FC=0 parity on Flush House hand (playing off-card on H=2 leaves Flush House on H=1)
    shufs = _build_crn_shuffles(st_fh, 8, allow_fast_cap=False)
    p0_res = score_hand(st_fh, [h_fh[7]], h_fh[:7], j_plain)
    p0_tup = ((7,), [h_fh[7]], [1], p0_res)
    out_fc = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        out_fc[fc] = _rollout_remaining_blind(
            st_fh, "play", p0_tup, None, shufs, "Flush", j_plain,
            packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
        )
    assert out_fc["1"][0] == pytest.approx(out_fc["0"][0], abs=1e-9)
    assert out_fc["1"][2] == pytest.approx(out_fc["0"][2], abs=1e-6)


def test_h_ge_2_stochastic_lethal_ordering() -> None:
    """On hands_left >= 2, guaranteed min_score >= remaining beats higher-EV stochastic gamble; otherwise maximize EV."""
    j_bp = JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3)
    j_cav = JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3, "odds": 1000}})
    j_bs = JokerCard(index=3, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}})
    hearts5 = [
        _card(1, "Ace", "Hearts"), _card(2, "King", "Hearts"), _card(3, "Queen", "Hearts"),
        _card(4, "Jack", "Hearts"), _card(5, "8", "Hearts"),
    ]
    st = _make_state(
        ante=6, hands_left=3, discards_left=0, chips_needed=14000,
        jokers=[j_bp, j_cav, j_bs], hand=hearts5,
        remaining_deck=[_card(20 + i, "2", "Spades") for i in range(10)],
        hand_overrides={"Flush": (5, 95, 12)},
    )
    r_cav = score_hand(st, hearts5, [], [j_bp, j_cav, j_bs])
    r_bs = score_hand(st, hearts5, [], [j_cav, j_bp, j_bs])
    assert r_bs.expected_score > r_cav.expected_score
    assert r_bs.min_score < 14000 <= r_cav.min_score

    # Guaranteed lethal (14000 <= r_cav.min_score) -> MUST pick BP->Cavendish even with hands_left=3!
    ord_jo, res_jo = optimize_joker_order(st, hearts5, [], target_remaining=14000.0)
    assert res_jo.min_score >= 14000.0, f"H=3 optimize_joker_order missed guaranteed lethal: {ord_jo}, min={res_jo.min_score}"
    _, ord_pjo, res_pjo = optimize_play_and_joker_order(st, hearts5, [], target_remaining=14000.0)
    assert res_pjo.min_score >= 14000.0
    dec = solve_hand(st)
    assert dec.action == "play" and dec.joker_order is not None
    r_dec = score_hand(st, [st.hand[i - 1] for i in dec.card_indices], [], [st.jokers[i - 1] for i in dec.joker_order])
    assert r_dec.min_score >= 14000.0, f"H=3 solve_hand must pick guaranteed 1-shot lethal BP->Cavendish, got {dec}"

    # When NO ordering is guaranteed lethal on H=3 (target = 60000), maximize EV (BP->Bloodstone) rather than gambling
    _, res_ev = optimize_joker_order(st, hearts5, [], target_remaining=60000.0)
    assert res_ev.expected_score == pytest.approx(r_bs.expected_score, abs=1e-6)


# ---------------------------------------------------------------------------
# (c) Priority 5: H=2, D=0 Disjoint-Reserve Continuation Candidate
# ---------------------------------------------------------------------------
def test_h2_d0_disjoint_reserve_saves_queens_for_acrobat_photograph() -> None:
    """With H=2, D=0 and Acrobat (3x H=1) + Photograph (2x face), play disjoint 9s on H=2 to save Queens for H=1."""
    j_acro = JokerCard(index=1, key="j_acrobat", name="Acrobat", rarity=2, ability={"extra": 3})
    j_photo = JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2})
    j_chips = JokerCard(index=3, key="j_sly", name="Sly Joker", rarity=1, ability={"t_chips": 50, "type": "Pair"})
    hand = [
        _card(1, "Queen", "Spades"),
        _card(2, "Queen", "Hearts"),
        _card(3, "9", "Clubs"),
        _card(4, "9", "Diamonds"),
        _card(5, "7", "Spades"),
        _card(6, "6", "Clubs"),
        _card(7, "4", "Diamonds"),
        _card(8, "2", "Spades"),
    ]
    # Non-face draw pile so spending Queens on H=2 cannot redraw a face card
    rem = [
        _card(20 + i, r, s)
        for i, (r, s) in enumerate(
            [
                ("2", "Hearts"), ("3", "Clubs"), ("4", "Hearts"), ("5", "Spades"),
                ("6", "Diamonds"), ("7", "Hearts"), ("8", "Clubs"), ("10", "Diamonds"),
                ("2", "Clubs"), ("3", "Diamonds"), ("5", "Hearts"), ("8", "Spades"),
            ]
        )
    ]
    # Pair lv3: 40 chips, 4 mult (+50 Sly = 90 chips + card chips).
    # H=2 Queens (Photo 2x): (90+20) * (4*2) = 880. H=1 9s (Acrobat 3x): (90+18) * (4*3) = 1296 -> Total = 2176.
    # H=2 9s (no Photo): (90+18) * 4 = 432. H=1 Queens (Photo 2x * Acrobat 3x): (90+20) * (4*2*3) = 2640 -> Total = 3072!
    # Target 2600: playing Queens on H=2 FAILS (2176 < 2600); saving Queens via disjoint reserve CLEARS 100% (3072 >= 2600)!
    st = _make_state(
        ante=3, hands_left=2, discards_left=0, chips_needed=2600,
        jokers=[j_acro, j_photo, j_chips], hand=hand, remaining_deck=rem,
        hand_overrides={"Pair": (3, 40, 4)},
    )
    dec = solve_hand(st)
    assert dec.action == "play"
    assert 1 not in dec.card_indices and 2 not in dec.card_indices, (
        f"Expected H=2 disjoint-reserve play saving Queens (1, 2) for Acrobat*Photograph on H=1, got {dec}"
    )


# ---------------------------------------------------------------------------
# (d) Priority 2b: shadow_weights Discard Hysteresis & Stage-2 Verification
# ---------------------------------------------------------------------------
def test_shadow_weights_discard_hysteresis_and_stage2_verification() -> None:
    """Non-zero discard hysteresis + Stage-2 >=32 verification prevent greedy A1-A3 speculative discards."""
    # 1. _select_stage2_rollout_k MUST NOT return 0 when a discard or stall play competes at 12/12 on non-Boss blinds
    rem20 = [_card(20 + i, str(2 + (i % 8)), ("Spades", "Hearts", "Clubs", "Diamonds")[i % 4]) for i in range(20)]
    st_nb = _make_state(
        ante=2, hands_left=4, discards_left=2, chips_needed=800,
        jokers=[JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})],
        hand=[
            _card(1, "King", "Spades"), _card(2, "King", "Hearts"),
            _card(3, "10", "Clubs"), _card(4, "10", "Diamonds"),
            _card(5, "7", "Spades"), _card(6, "5", "Hearts"),
            _card(7, "4", "Clubs"), _card(8, "2", "Diamonds"),
        ],
        remaining_deck=rem20,
    )
    assert _select_stage2_rollout_k(st_nb, [1.0, 1.0], has_competing_disc=True) == 32
    assert _select_stage2_rollout_k(st_nb, [1.0, 1.0], has_competing_stall=True) == 32

    # 2. Early-ante solid Two Pair with shadow_weights (no Purple/Mail/Burnt): must PLAY, never speculative-discard!
    sw_early = {
        "end_w": 0.018,
        "blue_seal_val": 4.0,
        "gold_card_val": 2.5,
        "purple_seal_val": 3.5,
        "mult_val": 1.0,
        "chips_val": 0.1,
        "xmult_val": 10.0,
        "glass_break_cost": 4.0,
        "deck_trim_val": 0.5,
    }
    dec = solve_hand(st_nb, shadow_weights=sw_early)
    assert dec.action == "play", f"Expected solid Two Pair play (not speculative discard) under shadow_weights, got {dec}"

    # 3. Competing discard scenario on non-Boss hands_left=3 blind (with Purple Seal in hand!) triggers Stage-2 K >= 32
    hand_purp = list(st_nb.hand)
    hand_purp[7] = _card(8, "2", "Diamonds", seal="Purple")
    st_p = _make_state(
        ante=2, hands_left=3, discards_left=2, chips_needed=700,
        jokers=[JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 8})],
        hand=hand_purp, remaining_deck=rem20,
    )
    dec_p = solve_hand(st_p, shadow_weights=dict(sw_early, purple_seal_val=6.0))
    assert dec_p.action == "discard", f"Expected genuine Purple Seal discard to overcome >=0.008 hysteresis, got {dec_p}"
    assert hand_solver.last_rollout_k >= 32, f"Expected Stage-2 K >= 32 verification on competing discard, got K={hand_solver.last_rollout_k}"


# ---------------------------------------------------------------------------
# (e) Priority 6: optimize_lethal_joker_order(..., shadow_weights=...)
# ---------------------------------------------------------------------------
def test_optimize_lethal_joker_order_respects_shadow_weights() -> None:
    """optimize_lethal_joker_order and solve_hand thread shadow_weights into copier target selection."""
    j_bp = JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3)
    j_mime = JokerCard(index=2, key="j_mime", name="Mime", rarity=2)
    j_hiker = JokerCard(index=3, key="j_hiker", name="Hiker", rarity=2, ability={"extra": 5})
    j_carry = JokerCard(index=4, key="j_joker", name="Joker", rarity=1, ability={"mult": 40})
    played = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]
    held = [
        _card(3, "9", "Clubs", seal="Blue"),
        _card(4, "8", "Diamonds"),
        _card(5, "7", "Spades"),
    ]
    st = _make_state(
        ante=4, hands_left=1, discards_left=0, chips_needed=1000,
        jokers=[j_bp, j_mime, j_hiker, j_carry], hand=played + held,
        remaining_deck=[_card(20 + i, "3", "Clubs") for i in range(10)],
        hand_overrides={"Pair": (4, 55, 5)},
    )
    st.consumable_slots = 3  # Crystal Ball: 3 slots so BP->Mime yields a 3rd Blue Seal Planet!
    # Pair of Aces with +40 mult (no BP needed): (55+22)*(5+40) = 3465 >= 1000 (guaranteed lethal regardless of BP target!)
    cur_res = score_hand(st, played, held, [j_carry, j_mime, j_hiker, j_bp])
    assert cur_res.min_score >= 1000.0

    # Default shadow_weights=None works cleanly and copies Mime (Blue Seal +24+25 > Hiker 2*1.5=3)
    sw_none = optimize_lethal_joker_order(
        st, played, held, [4, 2, 3, 1], cur_res, 1000.0, "Pair",
        acorn_hidden=False, is_ante8_final=False,
    )
    assert sw_none is not None
    ord_none = sw_none[0]
    assert ord_none[ord_none.index(1) + 1] == 2, f"Default shadow_weights=None should copy Mime (2), got {ord_none}"

    # High blue_seal_val, low chips_val -> copies Mime (2)
    sw_blue = {"blue_seal_val": 25.0, "chips_val": 0.1, "gold_card_val": 1.0}
    res_blue = optimize_lethal_joker_order(
        st, played, held, [4, 2, 3, 1], cur_res, 1000.0, "Pair",
        acorn_hidden=False, is_ante8_final=False, shadow_weights=sw_blue,
    )
    assert res_blue is not None
    ord_blue = res_blue[0]
    assert ord_blue[ord_blue.index(1) + 1] == 2, f"High blue_seal_val must copy Mime (2), got {ord_blue}"

    # Zero blue_seal_val, very high chips_val -> copies Hiker (3) instead of Mime (2)!
    sw_chips = {"blue_seal_val": 0.0, "chips_val": 15.0, "gold_card_val": 0.0}
    res_chips = optimize_lethal_joker_order(
        st, played, held, [4, 2, 3, 1], cur_res, 1000.0, "Pair",
        acorn_hidden=False, is_ante8_final=False, shadow_weights=sw_chips,
    )
    assert res_chips is not None
    ord_chips = res_chips[0]
    assert ord_chips[ord_chips.index(1) + 1] == 3, f"High chips_val + 0 blue_seal_val must copy Hiker (3), got {ord_chips}"

    # End-to-end solve_hand Phase 1d threads shadow_weights into optimize_lethal_joker_order!
    dec_chips = solve_hand(st, shadow_weights=sw_chips)
    assert dec_chips.action == "play" and dec_chips.joker_order is not None
    bp_pos = dec_chips.joker_order.index(1)
    assert dec_chips.joker_order[bp_pos + 1] == 3, (
        f"solve_hand must pass shadow_weights to optimize_lethal_joker_order (expected BP->Hiker=3), got {dec_chips}"
    )


# ---------------------------------------------------------------------------
# (f) Review Regressions: Future/Clean Blind Isolation + Cache Key Non-Collision
# ---------------------------------------------------------------------------
def test_future_clean_blind_isolation_and_combat_cache_hand_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upcoming Boss & clean ante8_2x_ratio must evaluate fresh full-deck blinds; combat_cache must key on state.hand."""
    deck_52 = [
        _card(1 + i, r, s)
        for i, (s, r) in enumerate(
            (s, r)
            for s in ("Spades", "Hearts", "Clubs", "Diamonds")
            for r in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
        )
    ]
    jokers = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 15})]
    h_ov = {"Pair": (4, 55, 5)}

    # 1. Big Blind H=4 vs upcoming bl_needle: p_boss / mean_boss MUST match fresh 1-hand Needle (FC=0 == FC=1)
    st_big_needle = _make_state(
        ante=4, stake=8, hands_left=4, discards_left=2, chips=0, chips_needed=3000,
        blind=BlindInfo(key="bl_big", name="Big Blind", chips_needed=3000, mult=1.5, boss=False),
        jokers=jokers, hand=deck_52[:8], remaining_deck=deck_52[8:], full_deck=deck_52, hand_overrides=h_ov,
    )
    st_big_needle.blind_choices["Boss"] = {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 2500}
    st_shop_needle = copy.deepcopy(st_big_needle)
    st_shop_needle.state_name = "SHOP"
    st_shop_needle.hand = []
    st_shop_needle.blind_on_deck = "Boss"
    st_shop_needle.blind_choices["Big"]["state"] = "Defeated"
    st_shop_needle.blind_choices["Boss"]["state"] = "Select"

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    ev_bn_c = evaluate_combat(st_big_needle, n_samples=12)
    ev_sn_c = evaluate_combat(st_shop_needle, n_samples=12)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    ev_bn_p = evaluate_combat(st_big_needle, n_samples=12)
    assert ev_bn_c.p_boss == ev_bn_p.p_boss and ev_bn_c.mean_boss == ev_bn_p.mean_boss
    assert ev_bn_c.p_boss == pytest.approx(ev_sn_c.p_boss, abs=1e-9), f"Big H=4 upcoming Needle leaked H=4: {ev_bn_c.p_boss} vs {ev_sn_c.p_boss}"
    assert ev_bn_c.mean_boss == pytest.approx(ev_sn_c.mean_boss, abs=1e-6), f"Big H=4 upcoming Needle mean mismatch: {ev_bn_c.mean_boss} vs {ev_sn_c.mean_boss}"

    # Also verify direct fast_simulate_blind_trajectories diff_boss guard (FC=1 == FC=0)
    needle_b = BlindInfo(key="bl_needle", name="The Needle", chips_needed=2500, mult=1.0, boss=True)
    tr_dn_c, ha_dn_c = _fast_core.fast_simulate_blind_trajectories(st_big_needle, jokers, "Pair", 2500.0, 10, boss_blind=needle_b)
    tr_dn_p, ha_dn_p = py_fast_core._py_simulate_blind_trajectories(st_big_needle, jokers, "Pair", 2500.0, 10, boss_blind=needle_b)
    assert ha_dn_c == ha_dn_p == 1 and tr_dn_c == tr_dn_p

    # 2. Big Blind H=1, D=0, chips=400 vs upcoming bl_wall: p_boss / mean_boss / ante8_2x_ratio MUST match fresh Wall (FC=0 == FC=1)
    st_big_wall = _make_state(
        ante=4, stake=8, hands_left=1, discards_left=0, chips=400, chips_needed=3000,
        blind=BlindInfo(key="bl_big", name="Big Blind", chips_needed=3000, mult=1.5, boss=False),
        jokers=jokers, hand=deck_52[:8], remaining_deck=deck_52[8:], full_deck=deck_52, hand_overrides=h_ov,
    )
    st_big_wall.blind_choices["Boss"] = {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 6000}
    st_shop_wall = copy.deepcopy(st_big_wall)
    st_shop_wall.state_name = "SHOP"
    st_shop_wall.hand = []
    st_shop_wall.chips = 0
    st_shop_wall.hands_left = 4
    st_shop_wall.discards_left = 2
    st_shop_wall.blind_on_deck = "Boss"
    st_shop_wall.blind_choices["Big"]["state"] = "Defeated"
    st_shop_wall.blind_choices["Boss"]["state"] = "Select"

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    ev_bw_c = evaluate_combat(st_big_wall, n_samples=12)
    ev_sw_c = evaluate_combat(st_shop_wall, n_samples=12)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    ev_bw_p = evaluate_combat(st_big_wall, n_samples=12)
    assert ev_bw_c.p_boss == ev_bw_p.p_boss and ev_bw_c.mean_boss == ev_bw_p.mean_boss
    assert ev_bw_c.ante8_2x_ratio == ev_bw_p.ante8_2x_ratio
    assert ev_bw_c.p_boss == pytest.approx(ev_sw_c.p_boss, abs=1e-9)
    assert ev_bw_c.mean_boss == pytest.approx(ev_sw_c.mean_boss, abs=1e-6)
    assert ev_bw_c.ante8_2x_ratio == pytest.approx(ev_sw_c.ante8_2x_ratio, abs=1e-9)

    # 3. Boss Blind H=1, D=0 clean ante8_2x_ratio matches fresh clean blind + combat_cache non-collision on Steel hand placement
    deck_steel = copy.deepcopy(deck_52)
    # Mark indices 0..3 as Steel
    for idx_s in range(4):
        deck_steel[idx_s].enhancement = "m_steel"
    # State A: all 4 Steel cards in hand; State B: identical full_deck, 0 Steel cards in hand (all 4 in remaining_deck)
    # Use bl_head (Ante 4 Boss, 12000 = vanilla_2x) so SHOP reference also runs tr_clean against vanilla_2x=12000!
    st_boss_a = _make_state(
        ante=4, stake=8, hands_left=1, discards_left=0, chips=0, chips_needed=12000,
        blind=BlindInfo(key="bl_head", name="The Head", chips_needed=12000, mult=2.0, debuff={"suit": "Hearts"}, boss=True),
        jokers=jokers, hand=deck_steel[:8], remaining_deck=deck_steel[8:], full_deck=deck_steel, hand_overrides=h_ov,
    )
    st_boss_a.blind_choices["Boss"] = {"key": "bl_head", "name": "The Head", "state": "Current", "chips_needed": 12000}
    st_boss_b = copy.deepcopy(st_boss_a)
    st_boss_b.hand = list(deck_steel[8:16])
    st_boss_b.remaining_deck = list(deck_steel[:8]) + list(deck_steel[16:])
    st_boss_b.full_deck = list(deck_steel)  # identical full_deck!

    st_boss_shop = copy.deepcopy(st_boss_a)
    st_boss_shop.state_name = "SHOP"
    st_boss_shop.hand = []
    st_boss_shop.hands_left = 4
    st_boss_shop.discards_left = 2
    st_boss_shop.blind_on_deck = "Boss"
    st_boss_shop.blind_choices["Boss"]["state"] = "Select"

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    shared_cache: Dict[object, object] = {}
    ev_ba = evaluate_combat(st_boss_a, n_samples=12, cache=shared_cache)
    ev_bb = evaluate_combat(st_boss_b, n_samples=12, cache=shared_cache)
    ev_bs_ref = evaluate_combat(st_boss_shop, n_samples=12)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    ev_ba_p = evaluate_combat(st_boss_a, n_samples=12)
    assert ev_ba.ante8_2x_ratio == ev_ba_p.ante8_2x_ratio
    assert ev_ba.ante8_2x_ratio == pytest.approx(ev_bs_ref.ante8_2x_ratio, abs=1e-9), (
        f"Boss H=1 clean ante8_2x_ratio leaked live H=1 state: {ev_ba.ante8_2x_ratio} vs {ev_bs_ref.ante8_2x_ratio}"
    )
    assert ev_ba.mean_next > ev_bb.mean_next + 500.0, (
        f"combat_cache collided on identical full_deck with different state.hand Steel placement: {ev_ba.mean_next} vs {ev_bb.mean_next}"
    )


# ---------------------------------------------------------------------------
# (g) Wave 17 Batch B: Pure-Physics Boss Fixes (bl_mark, bl_fish, bl_eye, bl_arm)
# ---------------------------------------------------------------------------
def test_w17b_bl_mark_pigeonhole_proxy_suffix_slices_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """bl_mark: Pigeonhole Principle proxy for 4-5 hidden face cards, suffix slices for Baron, zero trash_pen_p double-count, and 0.00e+00 parity."""
    from balatro_ai.solver.hand_candidates import _screen_candidate_plays

    mark_blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=1200, mult=2.0, boss=True)
    # 1. Pigeonhole Principle proxy on masked_hand: 4 hidden face cards + 4 weak visible non-face cards with The Duo + Pair L5
    masked_hand_4 = [
        PlayingCard(index=1, sort_id=1, rank="", rank_id=0, suit="", base_chips=0, hidden=True),
        PlayingCard(index=2, sort_id=2, rank="", rank_id=0, suit="", base_chips=0, hidden=True),
        PlayingCard(index=3, sort_id=3, rank="", rank_id=0, suit="", base_chips=0, hidden=True),
        PlayingCard(index=4, sort_id=4, rank="", rank_id=0, suit="", base_chips=0, hidden=True),
        _card(5, "8", "Spades"),
        _card(6, "6", "Hearts"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    j_duo = JokerCard(index=1, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"})
    st_mark_4 = _make_state(
        ante=4, hands_left=2, discards_left=0, chips_needed=1200,
        blind=mark_blind, jokers=[j_duo], hand=masked_hand_4,
        remaining_deck=[_card(20 + i, "3", "Spades") for i in range(10)],
        hand_overrides={"Pair": (5, 70, 6), "Two Pair": (1, 20, 2), "High Card": (1, 5, 1)},
    )
    p_cards_4, _, p_res_4 = _fast_best_play_on_sim_hand(st_mark_4, masked_hand_4, [j_duo], 1200.0, "Pair")
    assert len(p_cards_4) == 4 and all(c.hidden for c in p_cards_4), (
        f"bl_mark without Pareidolia must play 4 hidden face cards (guaranteed >= Pair via Pigeonhole), got {len(p_cards_4)} cards ({p_res_4.hand_name})"
    )
    assert p_res_4.hand_name == "Pair"

    # With Pareidolia, face-down cards are NOT restricted to {J,Q,K}, so Pigeonhole proxy MUST NOT fire
    j_par = JokerCard(index=2, key="j_pareidolia", name="Pareidolia", rarity=2, ability={})
    st_mark_par = copy.deepcopy(st_mark_4)
    st_mark_par.jokers = [j_duo, j_par]
    _, _, p_res_par = _fast_best_play_on_sim_hand(st_mark_par, masked_hand_4, [j_duo, j_par], 1200.0, "Pair")
    assert p_res_par.hand_name == "High Card", f"Pareidolia must disable bl_mark Pigeonhole proxy, got {p_res_par.hand_name}"

    # 2. 5 hidden face cards with leveled Two Pair: Pigeonhole proxy scores [K, K, Q, Q, J] = Two Pair
    masked_hand_5 = list(masked_hand_4[:4]) + [
        PlayingCard(index=5, sort_id=5, rank="", rank_id=0, suit="", base_chips=0, hidden=True),
        _card(6, "7", "Hearts"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    st_mark_5 = _make_state(
        ante=4, hands_left=2, discards_left=0, chips_needed=2000,
        blind=mark_blind, jokers=[j_duo], hand=masked_hand_5,
        remaining_deck=[_card(20 + i, "3", "Spades") for i in range(10)],
        hand_overrides={"Two Pair": (6, 120, 7), "Pair": (1, 10, 2), "High Card": (1, 5, 1)},
    )
    p_cards_5, _, p_res_5 = _fast_best_play_on_sim_hand(st_mark_5, masked_hand_5, [j_duo], 2000.0, "Two Pair")
    assert len(p_cards_5) == 5 and all(c.hidden for c in p_cards_5) and p_res_5.hand_name == "Two Pair", (
        f"5 hidden bl_mark cards must evaluate as Two Pair via Pigeonhole proxy, got len={len(p_cards_5)} {p_res_5.hand_name}"
    )

    # 3. fast_simulate_blind_trajectories FC=1 == FC=0 exact 0.00e+00 parity on bl_mark with 4-5 hidden face cards
    true_mark_hand = [
        _card(1, "King", "Spades", hidden=True),
        _card(2, "King", "Hearts", hidden=True),
        _card(3, "Queen", "Clubs", hidden=True),
        _card(4, "Queen", "Diamonds", hidden=True),
        _card(5, "Jack", "Spades", hidden=True),
        _card(6, "7", "Hearts"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    rem_mark = [
        _card(20 + i, r, s)
        for i, (r, s) in enumerate([
            ("9", "Spades"), ("8", "Hearts"), ("6", "Clubs"), ("5", "Diamonds"),
            ("3", "Spades"), ("9", "Hearts"), ("8", "Clubs"), ("6", "Diamonds"),
            ("5", "Spades"), ("3", "Hearts"), ("10", "Clubs"), ("Ace", "Diamonds"),
        ])
    ]
    st_sim_mark = _make_state(
        ante=4, hands_left=2, discards_left=0, chips_needed=1500,
        blind=mark_blind, jokers=[j_duo], hand=true_mark_hand,
        remaining_deck=rem_mark, full_deck=true_mark_hand + rem_mark,
        hand_overrides={"Pair": (5, 70, 6), "Two Pair": (5, 100, 6), "High Card": (1, 5, 1)},
    )
    tr_mc, ha_mc = _fast_core.fast_simulate_blind_trajectories(st_sim_mark, [j_duo], "Two Pair", 1500.0, 12, boss_blind=mark_blind)
    tr_mp, ha_mp = py_fast_core._py_simulate_blind_trajectories(st_sim_mark, [j_duo], "Two Pair", 1500.0, 12, boss_blind=mark_blind)
    assert ha_mc == ha_mp == 2
    assert tr_mc == tr_mp, f"bl_mark FC=1 vs FC=0 mismatch:\nC={tr_mc[:3]}\nP={tr_mp[:3]}"
    # Hand 0 actually played 5 hidden face cards -> real Two Pair (K,K,Q,Q) with Duo = (100+40)*6*2 = 1680 (way above High Card!)
    assert tr_mc[0][0] >= 1200.0, f"bl_mark Pigeonhole proxy must choose 4-5 hidden face play (>=1200), got {tr_mc[0][0]}"

    # 4. Suffix hidden slices for Baron (hold leftmost Kings, play rightmost J/Q) + CRN rollout parity & zero trash_pen_p
    j_baron = JokerCard(index=1, key="j_baron", name="Baron", rarity=3, ability={})
    j_flat = JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})
    mark_hand_baron = [
        _card(1, "King", "Spades", hidden=True),
        _card(2, "King", "Hearts", hidden=True),
        _card(3, "Queen", "Clubs", hidden=True),
        _card(4, "Jack", "Diamonds", hidden=True),
        _card(5, "Jack", "Spades", hidden=True),
        _card(6, "9", "Hearts"),
        _card(7, "6", "Clubs"),
        _card(8, "3", "Diamonds"),
    ]
    full_baron = list(mark_hand_baron) + rem_mark
    st_baron = _make_state(
        ante=4, hands_left=3, discards_left=1, chips_needed=1200,
        blind=mark_blind, jokers=[j_baron, j_flat], hand=mark_hand_baron,
        remaining_deck=rem_mark, full_deck=full_baron,
        hand_overrides={"Pair": (4, 55, 5), "High Card": (3, 25, 3)},
    )
    screened = _screen_candidate_plays(st_baron, 1200.0, "Pair")
    screened_idxs = {item[0] for item in screened}
    assert (3, 4) in screened_idxs and (2, 3, 4) in screened_idxs and (1, 2, 3, 4) in screened_idxs, (
        f"bl_mark must include suffix hidden slices (3,4)/(2,3,4)/(1,2,3,4) for Baron, got {sorted(screened_idxs)}"
    )

    # Zero trash_pen_p double-count on bl_mark (no mark_syn_roll, discards_left=1, <=3 hidden cards, add0 < 0.70*pace)
    j_plain = JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 18})
    st_mark_nopen = _make_state(
        ante=3, hands_left=3, discards_left=1, chips_needed=1500,
        blind=BlindInfo(key="bl_mark", name="The Mark", chips_needed=1500, mult=2.0, boss=True),
        jokers=[j_plain], hand=mark_hand_baron,
        remaining_deck=rem_mark, full_deck=full_baron,
        hand_overrides={"Pair": (3, 40, 4), "High Card": (1, 5, 1)},
    )
    shuf_m = _build_crn_shuffles(st_mark_nopen, 10)
    play_2hid = next(item for item in _screen_candidate_plays(st_mark_nopen, 1500.0, "Pair") if item[0] == (0, 1))
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    pack_m = _pack_crn_shuffles(shuf_m)
    u_c, cp_c, ma_c, _, _ = _rollout_remaining_blind(st_mark_nopen, "play", play_2hid, None, shuf_m, "Pair", [j_plain], packed_shuffles=pack_m)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    u_p, cp_p, ma_p, _, _ = _rollout_remaining_blind(st_mark_nopen, "play", play_2hid, None, shuf_m, "Pair", [j_plain], packed_shuffles=None)
    assert cp_c == cp_p and abs(u_c - u_p) < 1e-12 and abs(ma_c - ma_p) < 1e-9, (
        f"bl_mark rollout FC=1 vs FC=0 mismatch: ({u_c}, {cp_c}, {ma_c}) vs ({u_p}, {cp_p}, {ma_p})"
    )
    assert cp_c == 1.0 and (cp_c - u_c) < 0.08, f"bl_mark must not apply 0.28 trash_pen_p fighting exact CRN rollout: cp={cp_c}, u={u_c}"


def test_w17b_bl_fish_no_over_penalty_and_real_hand_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """bl_fish: no 0.45 trash_pen_p demoting clear_p=1.0 plays, and fish_has_real_hand raised to 0.85*pace."""
    from balatro_ai.solver.hand_candidates import _screen_candidate_plays

    fish_blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=3000, mult=2.0, boss=True)
    # 1. fish_has_real_hand threshold raised from 0.40*pace to 0.85*pace at discards_left==0:
    # pace = 3000/3 = 1000. Visible Pair of 10s with Pair L3 (40x4) + Joker(+4m) = (40+20)*8 = 480 (0.48*pace: >0.40, <0.85!)
    hand_fish_d0 = [
        _card(1, "King", "Spades", hidden=True),
        _card(2, "King", "Hearts", hidden=True),
        _card(3, "10", "Clubs"),
        _card(4, "10", "Diamonds"),
        _card(5, "6", "Spades"),
        _card(6, "5", "Hearts"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    rem_fish = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("Ace", "Spades"), ("Ace", "Hearts"), ("Queen", "Clubs"), ("Queen", "Diamonds"),
        ("9", "Spades"), ("8", "Hearts"), ("7", "Clubs"), ("3", "Diamonds"),
    ])]
    j_small = JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})
    st_fish_d0 = _make_state(
        ante=3, hands_left=3, discards_left=0, chips_needed=3000,
        blind=fish_blind, jokers=[j_small], hand=hand_fish_d0,
        remaining_deck=rem_fish, full_deck=hand_fish_d0 + rem_fish,
        hand_overrides={"Pair": (3, 40, 4), "High Card": (1, 5, 1)},
    )
    screened_f = _screen_candidate_plays(st_fish_d0, 3000.0, "Pair")
    # hidden_idxs = [0, 1], vis_fill = [7, 6, 5] (2, 4, 5) -> combo5 = (0, 1, 5, 6, 7) must be included!
    assert any(0 in item[0] and 1 in item[0] and len(item[0]) >= 4 for item in screened_f), (
        f"Sub-0.85*pace visible pair on bl_fish must not block hidden+vis_fill play; got {[item[0] for item in screened_f]}"
    )

    # 2. Remove trash_pen_p = 0.45 on bl_fish: clear_p=1.0 hidden play must not lose 0.45 util (FC=1 == FC=0)
    j_big = JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 30})
    st_fish_d1 = _make_state(
        ante=3, hands_left=2, discards_left=1, chips_needed=1500,
        blind=BlindInfo(key="bl_fish", name="The Fish", chips_needed=1500, mult=2.0, boss=True),
        jokers=[j_big], hand=hand_fish_d0,
        remaining_deck=rem_fish, full_deck=hand_fish_d0 + rem_fish,
        hand_overrides={"Pair": (3, 40, 4), "High Card": (1, 5, 1)},
    )
    shuf_f = _build_crn_shuffles(st_fish_d1, 10)
    play_hid_f = next(item for item in _screen_candidate_plays(st_fish_d1, 1500.0, "Pair") if item[0] == (0, 1))
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    pack_f = _pack_crn_shuffles(shuf_f)
    uf_c, cpf_c, maf_c, _, _ = _rollout_remaining_blind(st_fish_d1, "play", play_hid_f, None, shuf_f, "Pair", [j_big], packed_shuffles=pack_f)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    uf_p, cpf_p, maf_p, _, _ = _rollout_remaining_blind(st_fish_d1, "play", play_hid_f, None, shuf_f, "Pair", [j_big], packed_shuffles=None)
    assert cpf_c == cpf_p == 1.0
    assert abs(uf_c - uf_p) < 1e-12 and abs(maf_c - maf_p) < 1e-9
    assert (cpf_c - uf_c) < 0.10, f"bl_fish must not apply 0.45 trash_pen_p over-penalty: cp={cpf_c}, u={uf_c}"


def test_w17b_bl_eye_followup_lock_distinct_hands_and_debuffed_dump_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """bl_eye: follow-up discard lock awareness, High Card penalty disabled when Pair locked, debuffed 5-card dump guard, and 0.00e+00 parity."""
    from balatro_ai.solver.hand_rollout import _choose_followup_discard

    eye_blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=2500, mult=2.0, boss=True)
    j_plain = JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 12})

    # 1. Follow-up discard lock awareness: Pair & Two Pair locked -> pivot to Flush digging (3 Hearts)
    hand_fl_piv = [
        _card(1, "King", "Hearts"),
        _card(2, "King", "Spades"),  # locked Pair of Kings
        _card(3, "9", "Hearts"),
        _card(4, "5", "Hearts"),
        _card(5, "8", "Clubs"),
        _card(6, "4", "Diamonds"),
        _card(7, "3", "Clubs"),
        _card(8, "2", "Spades"),
    ]
    st_eye_fl = _make_state(
        ante=4, hands_left=2, discards_left=2, chips_needed=2500,
        blind=eye_blind, jokers=[j_plain], hand=hand_fl_piv,
        remaining_deck=[_card(20 + i, "7", "Hearts") for i in range(10)],
    )
    st_eye_fl.hands["Pair"].played_this_round = 1
    st_eye_fl.hands["Two Pair"].played_this_round = 1
    drops_fl = _choose_followup_discard(
        hand_fl_piv, set(), [j_plain], st_eye_fl, 2, 100.0,
        False, False, False, False, "", None, False, False, False, False, None,
        need_now=2500.0, primary_hand="Pair",
    )
    assert len(drops_fl) == 5 and all(c.suit != "Hearts" for c in drops_fl), (
        f"bl_eye with Pair+Two Pair locked & 3 Hearts must pivot to Flush digging (discarding off-Hearts incl. K_Spades), got {[(c.rank, c.suit) for c in drops_fl]}"
    )

    # 2. Follow-up discard lock awareness: all 4 pairs locked (no Flush/Straight pivot) -> break weaker locked pairs even at hl=2
    hand_all_p = [
        _card(1, "King", "Spades"), _card(2, "King", "Hearts"),
        _card(3, "9", "Clubs"), _card(4, "9", "Diamonds"),
        _card(5, "6", "Spades"), _card(6, "6", "Clubs"),
        _card(7, "2", "Hearts"), _card(8, "2", "Diamonds"),
    ]
    st_eye_ap = copy.deepcopy(st_eye_fl)
    st_eye_ap.hand = hand_all_p
    drops_ap = _choose_followup_discard(
        hand_all_p, set(), [j_plain], st_eye_ap, 2, 0.0,
        False, False, False, False, "", None, False, False, False, False, None,
        need_now=2500.0, primary_hand="Pair",
    )
    assert len(drops_ap) >= 4 and all(c.rank_id != 13 for c in drops_ap), (
        f"bl_eye with Pair+Two Pair locked & 4 pairs must break weaker locked pairs while keeping K-K, got {[(c.rank, c.suit) for c in drops_ap]}"
    )

    # 3. High Card penalty disabled when Pair locked + FC=1 == FC=0 parity with follow-up lock pivot
    rem_eye = [
        _card(20 + i, r, s)
        for i, (r, s) in enumerate([
            ("Ace", "Hearts"), ("Queen", "Hearts"), ("Jack", "Hearts"), ("10", "Hearts"),
            ("Ace", "Spades"), ("Queen", "Clubs"), ("7", "Diamonds"), ("3", "Hearts"),
            ("2", "Hearts"), ("4", "Hearts"),
        ])
    ]
    st_eye_hc = _make_state(
        ante=3, hands_left=2, discards_left=1, chips_needed=900,
        blind=BlindInfo(key="bl_eye", name="The Eye", chips_needed=900, mult=2.0, boss=True),
        jokers=[j_plain], hand=hand_fl_piv,
        remaining_deck=rem_eye, full_deck=hand_fl_piv + rem_eye,
    )
    st_eye_hc.hands["Pair"].played_this_round = 1
    st_eye_hc.hands["Two Pair"].played_this_round = 1
    shuf_e = _build_crn_shuffles(st_eye_hc, 10)
    hc_play = ((0,), [hand_fl_piv[0]], None, score_hand(st_eye_hc, [hand_fl_piv[0]], hand_fl_piv[1:], [j_plain]))
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    pack_e = _pack_crn_shuffles(shuf_e)
    ue_c, cpe_c, mae_c, _, _ = _rollout_remaining_blind(st_eye_hc, "play", hc_play, None, shuf_e, "Pair", [j_plain], packed_shuffles=pack_e)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    ue_p, cpe_p, mae_p, _, _ = _rollout_remaining_blind(st_eye_hc, "play", hc_play, None, shuf_e, "Pair", [j_plain], packed_shuffles=None)
    assert cpe_c == cpe_p and abs(ue_c - ue_p) < 1e-12 and abs(mae_c - mae_p) < 1e-9, (
        f"bl_eye rollout FC=1 vs FC=0 mismatch: ({ue_c}, {cpe_c}, {mae_c}) vs ({ue_p}, {cpe_p}, {mae_p})"
    )
    assert (cpe_c - ue_c) < 0.08, f"High Card penalty must be disabled when Pair is already locked on bl_eye: cp={cpe_c}, u={ue_c}"

    # 3b. bl_eye want_disc blind spot: High Card >= pace_now (but < need_now) when Pair is already locked MUST discard to dig!
    # Step 0 plays Two Pair (300 chips -> need_now=1200, hl=2, pace_now=600).
    # Hand 1 has only High Card Ace (~736 >= 600, < 1200) and 3 Hearts + 1 discard; draw_pile has 4 Hearts -> Flush clears >= 1200!
    j_hc_eye = JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 45})
    hand_wd_eye = [
        _card(1, "4", "Spades"), _card(2, "4", "Clubs"),     # step-0 Two Pair (4,4,2,2)
        _card(3, "2", "Clubs"), _card(4, "2", "Diamonds"),
        _card(5, "Ace", "Hearts"),                            # High Card = (5+11)*(1+45) = 736 >= pace_now(600)
        _card(6, "9", "Hearts"),
        _card(7, "6", "Hearts"),
        _card(8, "King", "Spades"),
    ]
    rem_wd_eye = [
        _card(20, "King", "Diamonds"),  # completes Hand 1 (with K_S = locked Pair!)
        _card(21, "10", "Clubs"),
        _card(22, "8", "Diamonds"),
        _card(23, "3", "Spades"),
        _card(24, "Queen", "Hearts"),   # drawn by follow-up discard -> makes Hearts Flush!
        _card(25, "Jack", "Hearts"),
        _card(26, "7", "Hearts"),
        _card(27, "5", "Hearts"),
        _card(28, "3", "Hearts"),
    ]
    st_wd_eye = _make_state(
        ante=4, hands_left=3, discards_left=1, chips_needed=3500,
        blind=BlindInfo(key="bl_eye", name="The Eye", chips_needed=3500, mult=2.0, boss=True),
        jokers=[j_hc_eye], hand=hand_wd_eye,
        remaining_deck=rem_wd_eye, full_deck=hand_wd_eye + rem_wd_eye,
    )
    st_wd_eye.hands["Pair"].played_this_round = 1
    # Step 0 plays Two Pair (4S,4C,2C,2D): (20+12)*(2+45) = 1504 -> need_now = 1996, hl=2, pace_now=998.
    # Wait: make chips_needed=2900 -> need_now = 1396, hl=2, pace_now = 698; High Card Ace = 736 >= 698!
    st_wd_eye.blind.chips_needed = 2900
    s0_tp = ((0, 1, 2, 3), hand_wd_eye[:4], None, score_hand(st_wd_eye, hand_wd_eye[:4], hand_wd_eye[4:], [j_hc_eye]))
    shuf_wd = [(list(rem_wd_eye), {}) for _ in range(4)]
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    pack_wd = _pack_crn_shuffles(shuf_wd)
    uwd_c, cpwd_c, mawd_c, _, _ = _rollout_remaining_blind(st_wd_eye, "play", s0_tp, None, shuf_wd, "Pair", [j_hc_eye], packed_shuffles=pack_wd)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    uwd_p, cpwd_p, mawd_p, _, _ = _rollout_remaining_blind(st_wd_eye, "play", s0_tp, None, shuf_wd, "Pair", [j_hc_eye], packed_shuffles=None)
    assert cpwd_c == cpwd_p == 1.0, (
        f"bl_eye High Card >= pace_now with Pair locked MUST use remaining discard to dig for Flush (clear=1.0), got cp={cpwd_c}, ma={mawd_c}"
    )
    assert abs(uwd_c - uwd_p) < 1e-12 and abs(mawd_c - mawd_p) < 1e-9, (
        f"bl_eye want_disc fix FC=1 vs FC=0 mismatch: ({uwd_c}, {cpwd_c}, {mawd_c}) vs ({uwd_p}, {cpwd_p}, {mawd_p})"
    )

    # 4. Debuffed 5-card dump guard: on Hand 1, m_p_res.debuffed_hand is True while naive sorted_m[:5]
    # ([2S,3S,4S,5H,6S] with Four Fingers) accidentally forms & locks UNPLAYED Straight Flush (2400 < 2800).
    # Guard swaps 6S->6D so Hand 1 stays debuffed, draws A_S..10_S, and Hand 2 scores Royal Flush = 3020 >= 2800!
    j_ff = JokerCard(index=1, key="j_four_fingers", name="Four Fingers", rarity=2, ability={})
    j_pl2 = JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 12})
    h_sf_base = [
        _card(1, "2", "Spades"),
        _card(2, "3", "Spades"),
        _card(3, "4", "Spades"),
        _card(4, "5", "Hearts"),
        _card(5, "6", "Spades"),
        _card(6, "6", "Diamonds", bonus_chips=30),
        _card(7, "King", "Clubs"),
        _card(8, "9", "Clubs"),  # step-0 debuffed High Card dump
    ]
    rem_sf = [
        _card(20, "Queen", "Diamonds"),  # drawn to complete Hand 1 (8 cards)
        _card(21, "Ace", "Spades"),
        _card(22, "King", "Spades"),
        _card(23, "Queen", "Spades"),
        _card(24, "Jack", "Spades"),
        _card(25, "10", "Spades"),
    ]
    st_sf_trap2 = _make_state(
        ante=4, hands_left=3, discards_left=0, chips_needed=2800,
        blind=BlindInfo(key="bl_eye", name="The Eye", chips_needed=2800, mult=2.0, boss=True),
        jokers=[j_ff, j_pl2], hand=h_sf_base,
        remaining_deck=rem_sf, full_deck=h_sf_base + rem_sf,
    )
    for spent_h in ("High Card", "Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Straight", "Flush"):
        st_sf_trap2.hands[spent_h].played_this_round = 1
    shuf_sf = [(list(rem_sf), {}) for _ in range(4)]
    step0_deb = ((7,), [h_sf_base[7]], None, score_hand(st_sf_trap2, [h_sf_base[7]], h_sf_base[:7], [j_ff, j_pl2]))
    assert step0_deb[3].debuffed_hand
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    pack_sf = _pack_crn_shuffles(shuf_sf)
    usf_c, cpsf_c, masf_c, _, _ = _rollout_remaining_blind(st_sf_trap2, "play", step0_deb, None, shuf_sf, "Straight Flush", [j_ff, j_pl2], packed_shuffles=pack_sf)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    usf_p, cpsf_p, masf_p, _, _ = _rollout_remaining_blind(st_sf_trap2, "play", step0_deb, None, shuf_sf, "Straight Flush", [j_ff, j_pl2], packed_shuffles=None)
    assert cpsf_c == cpsf_p == 1.0, f"Debuffed dump guard must preserve Straight Flush for Hand 2 clear (3020>=2800), got cp={cpsf_c}, ma={masf_c}"
    assert masf_c == masf_p == 3020.0 and abs(usf_c - usf_p) < 1e-12, (
        f"bl_eye debuffed dump guard FC=1 vs FC=0 mismatch: ({usf_c}, {cpsf_c}, {masf_c}) vs ({usf_p}, {cpsf_p}, {masf_p})"
    )


def test_w17b_bl_arm_decayed_pace_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """bl_arm: exact multi-hand decayed pace triggers discarding when de-leveling makes flat-pace lethal a mirage, with 0.00e+00 parity."""
    arm_blind = BlindInfo(key="bl_arm", name="The Arm", chips_needed=1850, mult=2.0, boss=True)
    # Pair L5 (chips=70, mult=6, l_chips=15, l_mult=1):
    # Hand 1 scores at L4 (55x5) + 20 card chips + 4 Joker mult = 75 * 9 = 675.
    # Naive 3-hand flat pace = 3 * 675 = 2025 >= 1850 * 1.05 = 1942.5 (would NOT discard!).
    # Exact decayed pace: L4=275, L3=160, L2=75 -> arm_eff = 0.35*3 + 0.65*(510/275) = 2.255 -> 675*2.255 = 1522 < 1942.5 (behind_pace=True -> discards!).
    hand_arm = [
        _card(1, "King", "Spades"),
        _card(2, "King", "Hearts"),
        _card(3, "9", "Clubs"),
        _card(4, "8", "Diamonds"),
        _card(5, "7", "Spades"),
        _card(6, "5", "Hearts"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    rem_arm = [
        _card(20, "King", "Clubs", enhancement="m_glass"),
        _card(21, "King", "Diamonds", enhancement="m_glass"),
        _card(22, "Ace", "Spades", enhancement="m_steel"),
        _card(23, "Ace", "Hearts", enhancement="m_steel"),
        _card(24, "Ace", "Clubs", enhancement="m_steel"),
        _card(25, "10", "Spades"),
        _card(26, "10", "Hearts"),
        _card(27, "6", "Diamonds"),
        _card(28, "3", "Clubs"),
        _card(29, "3", "Spades"),
    ]
    j_green = JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 4, "extra": {"hand_add": 1, "discard_sub": 1}})
    st_arm = _make_state(
        ante=4, hands_left=3, discards_left=2, chips_needed=1850,
        blind=arm_blind, jokers=[j_green], hand=hand_arm,
        remaining_deck=rem_arm, full_deck=hand_arm + rem_arm,
        hand_overrides={"Pair": (5, 70, 6), "Four of a Kind": (2, 90, 10), "Three of a Kind": (2, 50, 5)},
    )
    # 1. fast_simulate_blind_trajectories FC=1 == FC=0 exact 0.00e+00 parity on bl_arm
    tr_ac, ha_ac = _fast_core.fast_simulate_blind_trajectories(st_arm, [j_green], "Pair", 1850.0, 14, boss_blind=arm_blind)
    tr_ap, ha_ap = py_fast_core._py_simulate_blind_trajectories(st_arm, [j_green], "Pair", 1850.0, 14, boss_blind=arm_blind)
    assert ha_ac == ha_ap == 3
    assert tr_ac == tr_ap, f"bl_arm fast_sim FC=1 vs FC=0 mismatch:\nC={tr_ac[:3]}\nP={tr_ap[:3]}"
    # Because decayed pace sets behind_pace=True (even with Green Joker!), Hand 0 discards into Glass Kings / Steel Aces and scores >> 675!
    assert sum(tr_ac[0]) > 1850.0, f"bl_arm decayed pace should trigger discarding to clear 1850, got {tr_ac[0]}"

    # 2. FastRolloutCtx vs pure-Python _rollout_remaining_blind exact 0.00e+00 parity on bl_arm
    shuf_a = _build_crn_shuffles(st_arm, 10)
    play_pair_a = ((0, 1), [hand_arm[0], hand_arm[1]], None, score_hand(st_arm, [hand_arm[0], hand_arm[1]], hand_arm[2:], [j_green]))
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    pack_a = _pack_crn_shuffles(shuf_a)
    ua_c, cpa_c, maa_c, _, _ = _rollout_remaining_blind(st_arm, "play", play_pair_a, None, shuf_a, "Pair", [j_green], packed_shuffles=pack_a)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    ua_p, cpa_p, maa_p, _, _ = _rollout_remaining_blind(st_arm, "play", play_pair_a, None, shuf_a, "Pair", [j_green], packed_shuffles=None)
    assert cpa_c == cpa_p and abs(ua_c - ua_p) < 1e-12 and abs(maa_c - maa_p) < 1e-9, (
        f"bl_arm rollout FC=1 vs FC=0 mismatch: ({ua_c}, {cpa_c}, {maa_c}) vs ({ua_p}, {cpa_p}, {maa_p})"
    )

