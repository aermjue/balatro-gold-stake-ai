"""Wave 13 pure-physics hand combat regression tests (Bugs #2, #3, #4a, #4b)."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Optional

import pytest

from balatro_ai.engine.cards import (
    RANK_BASE_CHIPS,
    RANK_TO_ID,
    BlindInfo,
    ConsumableCard,
    GameState,
    HandInfo,
    JokerCard,
    PlayingCard,
)
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver.hand_candidates import (
    _candidate_discards,
    _fast_best_play_on_sim_hand,
    _keep_value,
    _lethal_side_value,
    _screen_candidate_plays,
    _should_protect_obelisk,
)
from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _rollout_remaining_blind
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.tests.conftest import base_state


def _card(
    index: int,
    rank: str,
    suit: str,
    *,
    enhancement: str = "none",
    edition: Optional[str] = None,
    seal: Optional[str] = None,
    debuff: bool = False,
    hidden: bool = False,
) -> PlayingCard:
    rid = RANK_TO_ID[rank]
    return PlayingCard(
        index=index,
        sort_id=index,
        rank=rank,
        rank_id=rid,
        suit=suit,
        base_chips=RANK_BASE_CHIPS[rid],
        enhancement=enhancement,
        edition=edition,
        seal=seal,
        debuff=debuff,
        hidden=hidden,
    )


def _joker(
    key: str,
    *,
    index: int = 1,
    ability: Optional[dict] = None,
    debuff: bool = False,
    perishable: bool = False,
    perish_tally: Optional[int] = None,
) -> JokerCard:
    return JokerCard(
        index=index,
        key=key,
        name=key,
        rarity=2,
        sell_cost=3,
        ability=dict(ability or {}),
        debuff=debuff,
        perishable=perishable,
        perish_tally=perish_tally,
    )


# ---------------------------------------------------------------------------
# Bug #2: Ante 8 Boss horizon == 0 Seal / Gold / Econ valuation
# ---------------------------------------------------------------------------


def test_w13_bug2_ante8_boss_keep_value_zeroes_future_econ_keeps_combat() -> None:
    """On Ante 8 Boss (horizon == 0), Blue Seal, m_gold, and unscaled Gold Seal have 0 keep value; Steel/Red/Glass and Bull/Bootstraps Gold Seal retain value."""
    st_a8_boss = base_state(deck="b_yellow", ante=8, money=20, stake=8)
    st_a8_boss.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=300000, mult=6.0, boss=True)
    st_a8_boss.consumable_slots = 2
    st_a8_boss.consumables = []
    st_a8_boss.jokers = [_joker("j_joker", index=1, ability={"mult": 4})]

    c_plain = _card(1, "7", "Clubs")
    c_blue = _card(2, "7", "Clubs", seal="Blue")
    c_gold_enh = _card(3, "7", "Clubs", enhancement="m_gold")
    c_gold_seal = _card(4, "7", "Clubs", seal="Gold")
    c_purple = _card(5, "7", "Clubs", seal="Purple")
    c_red = _card(6, "7", "Clubs", seal="Red")
    c_steel = _card(7, "7", "Clubs", enhancement="m_steel")
    c_glass = _card(8, "7", "Clubs", enhancement="m_glass")

    assert _keep_value(c_plain, st_a8_boss) == pytest.approx(0.0)
    assert _keep_value(c_blue, st_a8_boss) == pytest.approx(0.0)
    assert _keep_value(c_gold_enh, st_a8_boss) == pytest.approx(0.0)
    assert _keep_value(c_gold_seal, st_a8_boss) == pytest.approx(0.0)
    assert _keep_value(c_purple, st_a8_boss) == pytest.approx(0.0)
    assert _keep_value(c_red, st_a8_boss) == pytest.approx(6.0)
    assert _keep_value(c_steel, st_a8_boss) == pytest.approx(12.0)
    assert _keep_value(c_glass, st_a8_boss) == pytest.approx(14.0)

    # Gold Seal retains mid-blind $3 value ONLY with active j_bull / j_bootstraps (and m_gold / Blue Seal remain 0)
    for scaler_key in ("j_bull", "j_bootstraps"):
        st_sc = copy.deepcopy(st_a8_boss)
        st_sc.jokers = [_joker(scaler_key, index=1)]
        assert _keep_value(c_gold_seal, st_sc) == pytest.approx(4.0)
        assert _keep_value(c_blue, st_sc) == pytest.approx(0.0)
        assert _keep_value(c_gold_enh, st_sc) == pytest.approx(0.0)

    # Crimson Heart temporarily debuffing j_bull still values Gold Seal (unlike permanently perished j_bull)
    st_ch = copy.deepcopy(st_a8_boss)
    st_ch.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=100000, mult=2.0, boss=True)
    st_ch.jokers = [_joker("j_bull", index=1, debuff=True, perishable=True, perish_tally=2)]
    assert _keep_value(c_gold_seal, st_ch) == pytest.approx(4.0)
    st_ch.jokers = [_joker("j_bull", index=1, debuff=True, perishable=True, perish_tally=0)]
    assert _keep_value(c_gold_seal, st_ch) == pytest.approx(0.0)

    # Reserved Parking face-card $1 keep bonus is zeroed on Ante 8 Boss unless Bull/Bootstraps is owned
    c_king = _card(9, "King", "Spades")
    st_rp = copy.deepcopy(st_a8_boss)
    st_rp.jokers = [_joker("j_reserved_parking", index=1)]
    assert _keep_value(c_king, st_rp) == pytest.approx(0.0)
    st_rp.jokers.append(_joker("j_bootstraps", index=2))
    assert _keep_value(c_king, st_rp) == pytest.approx(5.0)

    # Ante 8 Small/Big Blind and Ante 7 Boss STILL value Blue Seal, m_gold, and Gold Seal normally (future rounds exist!)
    for ante_v, b_key, b_name, is_b in (
        (8, "bl_big", "Big Blind", False),
        (7, "bl_wall", "The Wall", True),
    ):
        st_fut = base_state(deck="b_yellow", ante=ante_v, money=20, stake=8)
        st_fut.blind = BlindInfo(key=b_key, name=b_name, chips_needed=100000, mult=2.0, boss=is_b)
        st_fut.consumable_slots = 2
        st_fut.consumables = []
        assert _keep_value(c_blue, st_fut) == pytest.approx(24.0)
        assert _keep_value(c_gold_enh, st_fut) == pytest.approx(8.0)
        assert _keep_value(c_gold_seal, st_fut) == pytest.approx(4.0)

    # Ante 8 Boss _lethal_side_value gives zero bonus for held Blue Seal / Gold card
    played_l = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]
    held_bg = [_card(3, "5", "Clubs", seal="Blue"), _card(4, "4", "Diamonds", enhancement="m_gold")]
    held_pl = [_card(3, "5", "Clubs"), _card(4, "4", "Diamonds")]
    res_l = score_hand(st_a8_boss, played_l, held_bg, st_a8_boss.jokers)
    assert _lethal_side_value(st_a8_boss, played_l, held_bg, res_l, "Pair") == pytest.approx(
        _lethal_side_value(st_a8_boss, played_l, held_pl, res_l, "Pair")
    )


def test_w13_bug2_ante8_boss_discards_useless_blue_gold_keeps_steel() -> None:
    """On Ante 8 Boss, _candidate_discards freely dumps useless Blue Seal / m_gold cards while protecting Steel."""
    st = base_state(deck="b_yellow", ante=8, money=20, stake=8)
    st.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=300000, mult=6.0, boss=True)
    st.hands_left = 2
    st.discards_left = 1
    st.consumable_slots = 2
    st.consumables = []
    st.jokers = [
        _joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        _joker("j_cavendish", index=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    st.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "2", "Clubs", seal="Blue"),
        _card(4, "3", "Diamonds", enhancement="m_gold"),
        _card(5, "4", "Spades", seal="Gold"),
        _card(6, "5", "Hearts"),
        _card(7, "6", "Clubs"),
        _card(8, "King", "Diamonds", enhancement="m_steel"),
    ]
    st.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("Ace", "Clubs"), ("Ace", "Diamonds"), ("King", "Spades"), ("Queen", "Hearts"),
        ("Jack", "Clubs"), ("10", "Diamonds"), ("9", "Spades"), ("8", "Hearts"),
    ])]
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    dcs = _candidate_discards(st, primary_hand="Pair")
    # Indices 2, 3, 4, 5, 6 are the 5 non-paired non-Steel cards (including Blue Seal, m_gold, Gold Seal)
    assert (2, 3, 4, 5, 6) in dcs, f"Ante 8 Boss must include discarding Blue/Gold non-Steel cards (2,3,4,5,6); got {dcs}"
    assert all(7 not in dc for dc in dcs if len(dc) <= 5 and 2 in dc and 3 in dc), (
        f"Ante 8 Boss must keep Steel King (idx 7) over Blue/Gold cards; got {dcs}"
    )


# ---------------------------------------------------------------------------
# Bug #3: The Eye + j_acrobat / j_dusk reservation & clean filler candidates
# ---------------------------------------------------------------------------


def _make_g8bld_0217_eye_acrobat_state(*, hands_left: int = 2, discards_left: int = 0) -> GameState:
    """Reproduce G8BLD_0217-style A7 The Eye + High Card Lv31 + j_acrobat + Glass Ace."""
    st = base_state(deck="b_yellow", ante=7, money=25, stake=8)
    st.hands_left = hands_left
    st.discards_left = discards_left
    st.chips = 0
    st.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=300000, mult=2.0, boss=True)
    st.hands["High Card"] = HandInfo(
        name="High Card", level=31, chips=305, mult=32, l_chips=10, l_mult=1, played=60, played_this_round=0, visible=True
    )
    st.hands["Pair"] = HandInfo(
        name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=4, played_this_round=0, visible=True
    )
    st.hands["Two Pair"] = HandInfo(
        name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=2, played_this_round=0, visible=True
    )
    st.jokers = [
        _joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        _joker("j_green_joker", index=2, ability={"mult": 28.0}),
        _joker("j_cavendish", index=3, ability={"extra": {"Xmult": 3.0}}),
        _joker("j_acrobat", index=4, ability={"extra": 3.0}),
    ]
    # Glass Ace + plain Ace (forms Glass-burning Pair of Aces!) + clean Pair of 7s + clean Pair of 5s + junk
    st.hand = [
        _card(1, "Ace", "Spades", enhancement="m_glass"),
        _card(2, "Ace", "Hearts"),
        _card(3, "7", "Clubs"),
        _card(4, "7", "Diamonds"),
        _card(5, "5", "Spades"),
        _card(6, "5", "Hearts"),
        _card(7, "3", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    st.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("King", "Spades"), ("Queen", "Hearts"), ("Jack", "Clubs"), ("10", "Diamonds"),
        ("9", "Spades"), ("8", "Hearts"), ("6", "Clubs"), ("4", "Diamonds"),
        ("King", "Hearts"), ("Queen", "Clubs"), ("Jack", "Diamonds"), ("10", "Spades"),
    ])]
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    return st


def test_w13_bug3_eye_acrobat_g8bld_0217_reserves_nuke_and_glass(monkeypatch: pytest.MonkeyPatch) -> None:
    """G8BLD_0217: A7 The Eye + High Card Lv31 + j_acrobat + Glass saves High Card & Glass for H=1 across screening, rollout, and solve_hand."""
    st_h2 = _make_g8bld_0217_eye_acrobat_state(hands_left=2, discards_left=0)

    # Calibrate exact Balatro physics:
    # - High Card Lv31 + Glass Ace at H=2 (1x Acrobat): ~203k < 300k (non-lethal!)
    # - High Card Lv31 + plain Ace at H=1 (3x Acrobat): ~305k vs Glass Ace ~610k — set target=420k so Glass MUST survive!
    r_hc_h2_glass = score_hand(st_h2, [st_h2.hand[0]], st_h2.hand[1:], st_h2.jokers)
    st_h1 = copy.deepcopy(st_h2)
    st_h1.hands_left = 1
    r_hc_h1_glass = score_hand(st_h1, [st_h1.hand[0]], st_h1.hand[1:], st_h1.jokers)
    r_hc_h1_plain = score_hand(st_h1, [st_h1.hand[1]], [st_h1.hand[0]] + st_h1.hand[2:], st_h1.jokers)

    # Pick target strictly between plain H=1 (~305k) and Glass H=1 (~610k), and strictly above Glass H=2 (~203k)
    target = int(0.5 * (r_hc_h1_plain.expected_score + r_hc_h1_glass.expected_score))
    assert r_hc_h2_glass.expected_score < target
    assert r_hc_h1_plain.expected_score < target < r_hc_h1_glass.min_score
    st_h2.blind.chips_needed = target
    st_h1.blind.chips_needed = target

    # 1. _screen_candidate_plays includes clean Glass-free Pair/Two Pair fillers AHEAD of Glass-burning Pair of Aces
    screened = _screen_candidate_plays(st_h2, float(target), "High Card")
    assert screened[0][3].hand_name == "High Card"  # Top raw play still at slot 0 for comparison
    pair_entries = [item for item in screened if item[3].hand_name == "Pair"]
    assert pair_entries, "Expected Pair filler candidates in screened plays"
    assert 0 not in pair_entries[0][0], f"First Pair candidate must be Glass-free (not burning idx 0 Glass Ace); got {pair_entries[0][0]}"
    assert any(item[3].hand_name == "Two Pair" and 0 not in item[0] for item in screened[:6]), (
        f"Clean Glass-free Two Pair filler must rank inside top-6 rollout candidates; got {[ (x[0], x[3].hand_name) for x in screened[:6] ]}"
    )

    # 2. _fast_best_play_on_sim_hand at H=2 and H=3 reserves High Card + Glass Ace; at H=1 unleashes High Card + Glass Ace
    for hl_chk in (3, 2):
        st_sim = copy.deepcopy(st_h2)
        st_sim.hands_left = hl_chk
        p_sim, _, res_sim = _fast_best_play_on_sim_hand(st_sim, st_sim.hand, st_sim.jokers, float(target), "High Card")
        assert res_sim.hand_name != "High Card", f"At H={hl_chk} on The Eye+Acrobat, rollout must reserve High Card Lv31! Got {res_sim.hand_name}"
        assert all(not c.is_glass for c in p_sim), f"At H={hl_chk} on The Eye+Acrobat, filler must preserve Glass Ace! Got {p_sim}"

    p_h1, _, res_h1 = _fast_best_play_on_sim_hand(st_h1, st_h1.hand, st_h1.jokers, float(target), "High Card")
    assert res_h1.hand_name == "High Card" and any(c.is_glass for c in p_h1) and res_h1.min_score >= target

    # 3. solve_hand at H=2 (BOTH FC=0 and FC=1) picks a Glass-free non-High-Card filler to win on H=1!
    for fc_val in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec_h2 = solve_hand(st_h2)
        assert dec_h2.action == "play" and dec_h2.hand_name != "High Card", (
            f"FC={fc_val} H=2 The Eye+Acrobat must save High Card Lv31 for H=1! Got {dec_h2}"
        )
        assert 1 not in dec_h2.card_indices, (
            f"FC={fc_val} H=2 The Eye+Acrobat must NOT burn Glass Ace (card index 1) on filler! Got {dec_h2}"
        )

    # 4. solve_hand at H=3 (BOTH FC=0 and FC=1!) reserves High Card Lv31 + Glass Ace through H=2 -> H=1 with exact rollout parity!
    st_h3 = copy.deepcopy(st_h2)
    st_h3.hands_left = 3
    # Include 3 clean non-Ace pairs (77, 55, 33) so H=3 (Pair) -> H=2 (Two Pair) -> H=1 (High Card + Glass) is 100% deterministic!
    st_h3.hand[7] = _card(8, "3", "Diamonds")
    st_h3.full_deck = list(st_h3.hand) + list(st_h3.remaining_deck)
    decs_h3 = []
    for fc_val in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec_h3 = solve_hand(st_h3)
        decs_h3.append((dec_h3.action, dec_h3.card_indices, dec_h3.hand_name))
        assert dec_h3.action == "play" and dec_h3.hand_name != "High Card" and 1 not in dec_h3.card_indices, (
            f"FC={fc_val} H=3 The Eye+Acrobat must play Glass-free filler and save High Card Lv31 + Glass for H=1! Got {dec_h3}"
        )
    assert decs_h3[0] == decs_h3[1], f"H=3 Eye+Acrobat FC=0 vs FC=1 decision mismatch: {decs_h3}"

    # Verify bit-exact rollout parity (util, clear_p, mean_added) on H=3 Glass-free Pair filler (7C, 7D -> indices 2,3)
    shufs_h3 = _build_crn_shuffles(st_h3, 12, allow_fast_cap=False)
    p7_cards = [st_h3.hand[i] for i in (2, 3)]
    p7_held = [st_h3.hand[i] for i in range(8) if i not in (2, 3)]
    res_p7 = score_hand(st_h3, p7_cards, p7_held, st_h3.jokers)
    roll_h3 = {}
    for fc_val in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        roll_h3[fc_val] = _rollout_remaining_blind(
            st_h3, "play", ((2, 3), p7_cards, None, res_p7), None, shufs_h3, "High Card", st_h3.jokers
        )
    assert roll_h3["0"][1] == pytest.approx(1.0, abs=1e-9), f"H=3 Eye+Acrobat Glass-free filler must clear 100%, got {roll_h3['0']}"
    assert roll_h3["1"][1] == pytest.approx(roll_h3["0"][1], abs=1e-9), f"H=3 Eye+Acrobat clear_p drift: {roll_h3}"
    assert roll_h3["1"][0] == pytest.approx(roll_h3["0"][0], abs=1e-9), f"H=3 Eye+Acrobat util drift: {roll_h3}"
    assert roll_h3["1"][2] == pytest.approx(roll_h3["0"][2], abs=1e-6), f"H=3 Eye+Acrobat mean_added drift: {roll_h3}"


def test_w13_bug3_eye_dusk_pair_nuke_lethal_and_debuffed_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify The Eye + j_dusk Glass preservation, non-High-Card nuke reservation, lethal bypass, and debuffed Acrobat exemption."""
    # 1. j_dusk (no Acrobat) + Glass Ace + High Card Lv20: saves High Card + Glass for Dusk 2x retrigger on H=1
    st_dusk = _make_g8bld_0217_eye_acrobat_state(hands_left=2, discards_left=0)
    st_dusk.jokers = [
        _joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        _joker("j_green_joker", index=2, ability={"mult": 28.0}),
        _joker("j_cavendish", index=3, ability={"extra": {"Xmult": 3.0}}),
        _joker("j_dusk", index=4, ability={"extra": 1}),
    ]
    r_dusk_h2 = score_hand(st_dusk, [st_dusk.hand[0]], st_dusk.hand[1:], st_dusk.jokers)
    st_dusk_h1 = copy.deepcopy(st_dusk)
    st_dusk_h1.hands_left = 1
    r_dusk_h1 = score_hand(st_dusk_h1, [st_dusk_h1.hand[0]], st_dusk_h1.hand[1:], st_dusk_h1.jokers)
    assert r_dusk_h1.min_score > r_dusk_h2.expected_score * 1.5
    # Calibrate strictly above (1x High Card + Two Pair + Pair) and strictly below (H=1 Dusk 2x Glass High Card)
    dusk_target = int(0.85 * r_dusk_h1.min_score)
    assert dusk_target > r_dusk_h2.expected_score + 60000
    st_dusk.blind.chips_needed = dusk_target

    p_d2, _, res_d2 = _fast_best_play_on_sim_hand(st_dusk, st_dusk.hand, st_dusk.jokers, float(dusk_target), "High Card")
    assert res_d2.hand_name != "High Card" and all(not c.is_glass for c in p_d2), (
        f"The Eye + j_dusk at H=2 must play Glass-free filler and save High Card + Glass for Dusk H=1! Got {res_d2.hand_name}, {p_d2}"
    )
    for hl_dusk in (2, 3):
        st_d_hl = copy.deepcopy(st_dusk)
        st_d_hl.hands_left = hl_dusk
        if hl_dusk == 3:
            st_d_hl.hand[7] = _card(8, "3", "Diamonds")
            st_d_hl.full_deck = list(st_d_hl.hand) + list(st_d_hl.remaining_deck)
        decs_dusk = []
        for fc_val in ("0", "1"):
            monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
            dec_dusk = solve_hand(st_d_hl)
            decs_dusk.append((dec_dusk.action, dec_dusk.card_indices, dec_dusk.hand_name))
            assert dec_dusk.action == "play" and dec_dusk.hand_name != "High Card" and 1 not in dec_dusk.card_indices, (
                f"FC={fc_val} solve_hand on The Eye + j_dusk H={hl_dusk} must save High Card + Glass Ace for H=1! Got {dec_dusk}"
            )
        assert decs_dusk[0] == decs_dusk[1], f"H={hl_dusk} Eye+Dusk FC=0 vs FC=1 decision mismatch: {decs_dusk}"

    st_dusk_h3 = copy.deepcopy(st_dusk)
    st_dusk_h3.hands_left = 3
    st_dusk_h3.hand[7] = _card(8, "3", "Diamonds")
    st_dusk_h3.full_deck = list(st_dusk_h3.hand) + list(st_dusk_h3.remaining_deck)
    shufs_d3 = _build_crn_shuffles(st_dusk_h3, 12, allow_fast_cap=False)
    p7_d_cards = [st_dusk_h3.hand[i] for i in (2, 3)]
    p7_d_held = [st_dusk_h3.hand[i] for i in range(8) if i not in (2, 3)]
    res_p7_d = score_hand(st_dusk_h3, p7_d_cards, p7_d_held, st_dusk_h3.jokers)
    roll_d3 = {}
    for fc_val in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        roll_d3[fc_val] = _rollout_remaining_blind(
            st_dusk_h3, "play", ((2, 3), p7_d_cards, None, res_p7_d), None, shufs_d3, "High Card", st_dusk_h3.jokers
        )
    assert roll_d3["0"][1] == pytest.approx(1.0, abs=1e-9), f"H=3 Eye+Dusk Glass-free filler must clear 100%, got {roll_d3['0']}"
    assert roll_d3["1"][1] == pytest.approx(roll_d3["0"][1], abs=1e-9), f"H=3 Eye+Dusk clear_p drift: {roll_d3}"
    assert roll_d3["1"][0] == pytest.approx(roll_d3["0"][0], abs=1e-9), f"H=3 Eye+Dusk util drift: {roll_d3}"
    assert roll_d3["1"][2] == pytest.approx(roll_d3["0"][2], abs=1e-6), f"H=3 Eye+Dusk mean_added drift: {roll_d3}"

    # 2. Pair Lv15 nuke + High Card Lv1 filler on The Eye + Acrobat: plays non-Pair High Card (keeps Kings intact!)
    st_pair = base_state(deck="b_yellow", ante=6, money=20, stake=8)
    st_pair.hands_left = 2
    st_pair.discards_left = 0
    st_pair.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=120000, mult=2.0, boss=True)
    st_pair.hands["Pair"] = HandInfo(name="Pair", level=15, chips=220, mult=16, l_chips=15, l_mult=1, played=35, played_this_round=0, visible=True)
    st_pair.hands["High Card"] = HandInfo(name="High Card", level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=2, played_this_round=0, visible=True)
    st_pair.jokers = [
        _joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        _joker("j_cavendish", index=2, ability={"extra": {"Xmult": 3.0}}),
        _joker("j_acrobat", index=3, ability={"extra": 3.0}),
    ]
    st_pair.hand = [
        _card(1, "King", "Spades"),
        _card(2, "King", "Hearts"),
        _card(3, "9", "Clubs"),
        _card(4, "7", "Diamonds"),
        _card(5, "5", "Spades"),
        _card(6, "4", "Hearts"),
        _card(7, "3", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    p_pr, _, res_pr = _fast_best_play_on_sim_hand(st_pair, st_pair.hand, st_pair.jokers, 120000.0, "Pair")
    assert res_pr.hand_name == "High Card" and all(c.rank != "King" for c in p_pr), (
        f"Pair Lv15 nuke on The Eye+Acrobat H=2 must play non-King High Card filler; got {res_pr.hand_name}, {p_pr}"
    )

    # 3. Immediate lethal bypass: if High Card Lv31 ALREADY clears on H=2, take immediate lethal!
    st_lethal = _make_g8bld_0217_eye_acrobat_state(hands_left=2, discards_left=0)
    st_lethal.blind.chips_needed = 100000
    p_lt, _, res_lt = _fast_best_play_on_sim_hand(st_lethal, st_lethal.hand, st_lethal.jokers, 100000.0, "High Card")
    assert res_lt.hand_name == "High Card" and res_lt.min_score >= 100000

    # 4. Debuffed j_acrobat: NO reservation -> plays strongest hand (High Card Lv31) immediately
    st_deb = _make_g8bld_0217_eye_acrobat_state(hands_left=2, discards_left=0)
    st_deb.blind.chips_needed = 400000
    st_deb.jokers[3].debuff = True
    _, _, res_deb = _fast_best_play_on_sim_hand(st_deb, st_deb.hand, st_deb.jokers, 400000.0, "High Card")
    assert res_deb.hand_name == "High Card", f"Debuffed Acrobat must NOT trigger Eye H=1 reservation; got {res_deb.hand_name}"


# ---------------------------------------------------------------------------
# Bug #4(a): _should_protect_obelisk unscaled 1.0x Obelisk (G8BLD_0068)
# ---------------------------------------------------------------------------


def test_w13_bug4a_obelisk_unscaled_1x_never_sacrifices_high_level_peak_hand() -> None:
    """G8BLD_0068: Unscaled 1.0x Obelisk (x_mult <= 1.05) must NOT sacrifice a high-level peak hand, while preserving scaled (>=1.2x) and low-level/redundant runway protection."""
    st = base_state(deck="b_yellow", ante=6, money=18, stake=8)
    st.hands_left = 4
    st.discards_left = 2
    st.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=45000, mult=1.5, boss=False)
    st.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=25, visible=True)
    st.hands["High Card"] = HandInfo(name="High Card", level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=5, visible=True)
    st.hands["Two Pair"] = HandInfo(name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=4, visible=True)
    st.jokers = [
        _joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        _joker("j_green_joker", index=2, ability={"mult": 25.0}),
        _joker("j_duo", index=3, ability={"Xmult": 2.0, "type": "Pair"}),
        _joker("j_cavendish", index=4, ability={"extra": {"Xmult": 3.0}}),
        _joker("j_obelisk", index=5, ability={"x_mult": 1.0, "extra": 0.2}),
    ]
    st.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "10", "Clubs"),
        _card(4, "8", "Diamonds"),
        _card(5, "6", "Spades"),
        _card(6, "4", "Hearts"),
        _card(7, "3", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    st.remaining_deck = [
        c for c in st.full_deck
        if not any(c.rank == hc.rank and c.suit == hc.suit for hc in st.hand)
    ]

    # 1. Unscaled 1.0x Obelisk with Lv10 Pair peak -> MUST return False and take lethal Pair!
    assert _should_protect_obelisk(st) is False
    res_p = score_hand(st, st.hand[:2], st.hand[2:], st.jokers)
    assert res_p.resets_obelisk is True and res_p.min_score >= 45000
    dec = solve_hand(st)
    assert dec.action == "play" and dec.hand_name == "Pair", (
        f"Unscaled 1.0x Obelisk MUST NOT throw away lethal Lv10 Pair! Got {dec}"
    )

    # 2. Scaled Obelisk (x_mult == 1.2 with runway >= 2, or x_mult >= 1.4) -> STILL protected!
    st_12 = copy.deepcopy(st)
    st_12.jokers[4].ability["x_mult"] = 1.2
    assert _should_protect_obelisk(st_12) is True

    st_14 = copy.deepcopy(st)
    st_14.jokers[4].ability["x_mult"] = 1.4
    st_14.hands["Pair"].played = 5
    st_14.hands["High Card"].played = 4
    assert _should_protect_obelisk(st_14) is True

    # 3. Unscaled 1.0x Obelisk with genuinely low-level (Lv1) or redundant (Flush Lv8 > Pair Lv4) peak hand -> True!
    st_low = copy.deepcopy(st)
    st_low.hands["Pair"].level = 1
    assert _should_protect_obelisk(st_low) is True

    st_red = copy.deepcopy(st)
    st_red.hands["Pair"].level = 4
    st_red.hands["Flush"] = HandInfo(name="Flush", level=8, chips=140, mult=18, l_chips=15, l_mult=2, played=4, visible=True)
    assert _should_protect_obelisk(st_red) is True


def test_w13_bug4a_obelisk_1x_fast_core_rollout_parity_on_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit FC=0 vs FC=1 rollout parity for unscaled 1.0x Obelisk (Pair Lv10 played=12, bl_hook) agreeing to 0.000."""
    st_hk = base_state(deck="b_yellow", ante=6, money=18, stake=8)
    st_hk.hands_left = 3
    st_hk.discards_left = 1
    st_hk.chips = 0
    st_hk.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=120000, mult=2.0, boss=True)
    st_hk.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=12, visible=True)
    st_hk.hands["High Card"] = HandInfo(name="High Card", level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=4, visible=True)
    st_hk.hands["Two Pair"] = HandInfo(name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=3, visible=True)
    st_hk.jokers = [
        _joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
        _joker("j_green_joker", index=2, ability={"mult": 22.0}),
        _joker("j_duo", index=3, ability={"Xmult": 2.0, "type": "Pair"}),
        _joker("j_cavendish", index=4, ability={"extra": {"Xmult": 3.0}}),
        _joker("j_obelisk", index=5, ability={"x_mult": 1.0, "extra": 0.2}),
    ]
    # Unpaired initial hand; remaining_deck has Aces/Kings to form Lv10 Pair on follow-up hands inside rollout!
    st_hk.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "King", "Hearts"),
        _card(3, "Queen", "Clubs"),
        _card(4, "10", "Diamonds"),
        _card(5, "8", "Spades"),
        _card(6, "6", "Hearts"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    st_hk.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("Ace", "Hearts"), ("Ace", "Clubs"), ("King", "Spades"), ("King", "Clubs"),
        ("Queen", "Spades"), ("Queen", "Hearts"), ("10", "Spades"), ("10", "Clubs"),
        ("8", "Hearts"), ("8", "Clubs"), ("6", "Spades"), ("6", "Clubs"),
    ])]
    st_hk.full_deck = list(st_hk.hand) + list(st_hk.remaining_deck)

    shufs = _build_crn_shuffles(st_hk, 16, allow_fast_cap=False)
    # 1. bl_hook discard rollout: follow-up hands are chosen inside Cython/Python rollout -> util, clear_p, max_first, mean_first match to 0.000!
    res_hk_d = {}
    for fc_val in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        res_hk_d[fc_val] = _rollout_remaining_blind(
            st_hk, "discard", None, (4, 5, 6, 7), shufs, "Pair", st_hk.jokers
        )
    assert res_hk_d["1"][0] == pytest.approx(res_hk_d["0"][0], abs=1e-9), f"bl_hook Lv10 1.0x Obelisk util drift: {res_hk_d}"
    assert res_hk_d["1"][1] == pytest.approx(res_hk_d["0"][1], abs=1e-9), f"bl_hook Lv10 1.0x Obelisk clear_p drift: {res_hk_d}"
    assert res_hk_d["1"][3] == pytest.approx(res_hk_d["0"][3], abs=1e-9), f"bl_hook Lv10 1.0x Obelisk max_first drift: {res_hk_d}"
    assert res_hk_d["1"][4] == pytest.approx(res_hk_d["0"][4], abs=1e-9), f"bl_hook Lv10 1.0x Obelisk mean_first drift: {res_hk_d}"
    assert res_hk_d["1"][1] == pytest.approx(1.0, abs=1e-9), f"bl_hook Lv10 1.0x Obelisk must freely play Lv10 Pair to clear 100%; got {res_hk_d['1']}"

    # 2. bl_hook deterministic 4-card hand (after 2-card Pair play, n_held==2 so Hook's 2-card drop is deterministic) -> ALL 5 metrics agree to 0.000!
    st_hk_det = copy.deepcopy(st_hk)
    st_hk_det.hand_size = 4
    st_hk_det.hands_left = 2
    st_hk_det.discards_left = 0
    st_hk_det.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "4", "Clubs"),
        _card(4, "2", "Diamonds"),
    ]
    st_hk_det.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("King", "Spades"), ("King", "Hearts"), ("Queen", "Clubs"), ("Queen", "Diamonds"),
        ("10", "Spades"), ("10", "Hearts"), ("8", "Clubs"), ("8", "Diamonds"),
    ])]
    st_hk_det.full_deck = list(st_hk_det.hand) + list(st_hk_det.remaining_deck)
    shufs_hk_det = _build_crn_shuffles(st_hk_det, 16, allow_fast_cap=False)
    pt_hk_det = (
        (0, 1),
        st_hk_det.hand[:2],
        None,
        score_hand(st_hk_det, st_hk_det.hand[:2], st_hk_det.hand[2:], st_hk_det.jokers),
    )
    res_hk_det = {}
    for fc_val in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        res_hk_det[fc_val] = _rollout_remaining_blind(
            st_hk_det, "play", pt_hk_det, None, shufs_hk_det, "Pair", st_hk_det.jokers
        )
    for fi in range(5):
        assert res_hk_det["1"][fi] == pytest.approx(res_hk_det["0"][fi], abs=1e-9), f"bl_hook det Lv10 1.0x Obelisk idx={fi} drift: {res_hk_det}"
    assert res_hk_det["1"][1] >= 0.50

    # 3. On deterministic-discard bl_wall, BOTH discard and step-0 play match bit-for-bit (0.000) across ALL 5 metrics!
    st_wl = copy.deepcopy(st_hk)
    st_wl.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=120000, mult=4.0, boss=True)
    for act_label, act_type, p_tuple, d_idxs in (
        ("discard_low4", "discard", None, (4, 5, 6, 7)),
        (
            "play_hc_2d",
            "play",
            (
                (7,),
                [st_wl.hand[7]],
                None,
                score_hand(st_wl, [st_wl.hand[7]], st_wl.hand[:7], st_wl.jokers),
            ),
            None,
        ),
    ):
        res_wl = {}
        for fc_val in ("0", "1"):
            monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
            res_wl[fc_val] = _rollout_remaining_blind(
                st_wl, act_type, p_tuple, d_idxs, shufs, "Pair", st_wl.jokers
            )
        for fi in range(5):
            assert res_wl["1"][fi] == pytest.approx(res_wl["0"][fi], abs=1e-9), f"bl_wall {act_label} Lv10 1.0x Obelisk idx={fi} drift: {res_wl}"

    # 4. Verify Lv1 low-level peak hand (Pair Lv1 played=12) keeps exact 0.000 FC=0 vs FC=1 parity when Obelisk IS protected
    st_hk_lv1 = copy.deepcopy(st_wl)
    st_hk_lv1.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=12, visible=True)
    res_lv1 = {}
    for fc_val in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        res_lv1[fc_val] = _rollout_remaining_blind(
            st_hk_lv1, "discard", None, (4, 5, 6, 7), shufs, "Pair", st_hk_lv1.jokers
        )
    for fi in range(5):
        assert res_lv1["1"][fi] == pytest.approx(res_lv1["0"][fi], abs=1e-9), f"Lv1 1.0x Obelisk idx={fi} drift: {res_lv1}"


# ---------------------------------------------------------------------------
# Bug #4(b): The Serpent dominated multi-card discard pruning & exceptions
# ---------------------------------------------------------------------------


def _make_serpent_state() -> GameState:
    st = base_state(deck="b_yellow", ante=5, money=15, stake=8)
    st.hands_left = 3
    st.discards_left = 2
    st.discards_used = 0
    st.consumable_slots = 2
    st.consumables = []
    st.blind = BlindInfo(key="bl_serpent", name="The Serpent", chips_needed=35000, mult=2.0, boss=True)
    st.jokers = [_joker("j_joker", index=1, ability={"mult": 4})]
    st.hand = [
        _card(1, "2", "Spades"),
        _card(2, "2", "Hearts"),
        _card(3, "5", "Clubs"),
        _card(4, "7", "Diamonds"),
        _card(5, "9", "Spades"),
        _card(6, "Jack", "Hearts"),
        _card(7, "Queen", "Clubs"),
        _card(8, "King", "Diamonds"),
    ]
    st.remaining_deck = [
        c for c in st.full_deck
        if not any(c.rank == hc.rank and c.suit == hc.suit for hc in st.hand)
    ]
    return st


def test_w13_bug4b_serpent_prunes_dominated_multi_card_discards() -> None:
    """On The Serpent (always draw 3), dominated k>=2 discards are pruned in favor of archetype-aware 1-card discards."""
    st = _make_serpent_state()
    cands = _candidate_discards(st, primary_hand="Pair")
    assert cands, "Expected 1-card discard candidates on The Serpent"
    assert all(len(c) == 1 for c in cands), f"Plain The Serpent must prune all k>=2 discards; got {cands}"
    # Archetype-aware 1-card discard includes unpaired low card 5C (idx 2), not only breaking Pair of 2s (idx 0, 1)
    assert (2,) in cands, f"Serpent 1-card candidates must include unpaired 5C (idx 2); got {cands}"

    # When solve_hand decides to discard on The Serpent (unpaired hand, Flush archetype), it discards 1 card!
    st_sol = _make_serpent_state()
    st_sol.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=20, visible=True)
    st_sol.jokers = [_joker("j_tribe", index=1, ability={"Xmult": 2.0, "type": "Flush"})]
    st_sol.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "King", "Spades"),
        _card(3, "9", "Spades"),
        _card(4, "5", "Spades"),
        _card(5, "2", "Hearts"),
        _card(6, "4", "Clubs"),
        _card(7, "7", "Diamonds"),
        _card(8, "10", "Hearts"),
    ]
    dec_s = solve_hand(st_sol)
    assert dec_s.action == "discard" and len(dec_s.card_indices) == 1, (
        f"The Serpent 4-Spade Flush draw must discard exactly 1 card (+2 net hand size!); got {dec_s}"
    )

    # Disabled Serpent (Chicot / Luchador): multi-card discards are NOT pruned
    st_dis = _make_serpent_state()
    st_dis.blind.disabled = True
    cands_dis = _candidate_discards(st_dis, primary_hand="Pair")
    assert any(len(c) >= 4 for c in cands_dis), f"Disabled Serpent must keep normal multi-card discards; got {cands_dis}"


def test_w13_bug4b_serpent_preserves_concrete_physics_multi_discards() -> None:
    """Concrete Balatro 1.0.1o multi-card discard triggers on The Serpent are preserved while mixed junk remains pruned."""
    # 1. Multiple Purple Seals (kept when c_slots_rem >= 2, pruned when c_slots_rem == 1)
    st_purp = _make_serpent_state()
    st_purp.hand[2].seal = "Purple"
    st_purp.hand[3].seal = "Purple"
    cands_p2 = _candidate_discards(st_purp, primary_hand="Pair")
    assert (2, 3) in cands_p2, f"2 Purple Seals with 2 slots must be kept on Serpent; got {cands_p2}"
    assert not any(len(c) > 2 for c in cands_p2), f"Mixed Purple+junk >2 discards must still be pruned; got {cands_p2}"
    st_purp.consumables = [ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury")]
    cands_p1 = _candidate_discards(st_purp, primary_hand="Pair")
    assert (2, 3) not in cands_p1 and all(len(c) == 1 for c in cands_p1), (
        f"2 Purple Seals with only 1 free slot must prune (2,3) on Serpent; got {cands_p1}"
    )

    # 2. j_yorick: multi-card discards kept to progress 23-card counter
    st_yor = _make_serpent_state()
    st_yor.jokers = [_joker("j_yorick", index=1, ability={"x_mult": 1.0, "extra": {"discards": 23}})]
    cands_yor = _candidate_discards(st_yor, primary_hand="Pair")
    assert any(len(c) == 5 for c in cands_yor), f"j_yorick must retain 5-card discard on Serpent; got {cands_yor}"

    # 3. j_hit_the_road with 2 Jacks: pure-Jack multi-discard kept
    st_htr = _make_serpent_state()
    st_htr.jokers = [_joker("j_hit_the_road", index=1)]
    st_htr.hand[5] = _card(6, "Jack", "Hearts")
    st_htr.hand[6] = _card(7, "Jack", "Clubs")
    cands_htr = _candidate_discards(st_htr, primary_hand="Pair")
    assert (5, 6) in cands_htr, f"j_hit_the_road must keep pure 2-Jack discard (5,6) on Serpent; got {cands_htr}"
    assert not any(len(c) > 2 for c in cands_htr), f"Non-Jack mixed multi-discards must be pruned; got {cands_htr}"

    # 4. j_mail with 2 matching-rank cards: pure Mail multi-discard kept
    st_mail = _make_serpent_state()
    st_mail.jokers = [_joker("j_mail", index=1)]
    st_mail.targets = {"mail_rank": "2"}
    cands_mail = _candidate_discards(st_mail, primary_hand="Pair")
    assert (0, 1) in cands_mail, f"j_mail must keep pure 2-card Mail discard (0,1) on Serpent; got {cands_mail}"

    # 5. j_faceless with 3 face cards: 3-face discard kept, 2-card pruned
    st_face = _make_serpent_state()
    st_face.jokers = [_joker("j_faceless", index=1)]
    cands_face = _candidate_discards(st_face, primary_hand="Pair")
    assert (5, 6, 7) in cands_face, f"j_faceless must keep 3-face discard (5,6,7) on Serpent; got {cands_face}"
    assert not any(len(c) == 2 for c in cands_face), f"2-card discard doesn't trigger Faceless and must be pruned; got {cands_face}"

    # 6. j_castle with 3 matching-suit cards: pure Castle-suit discard kept
    st_cas = _make_serpent_state()
    st_cas.jokers = [_joker("j_castle", index=1)]
    st_cas.targets = {"castle_suit": "Spades"}
    st_cas.hand[2] = _card(3, "5", "Spades")
    cands_cas = _candidate_discards(st_cas, primary_hand="Pair")
    assert (0, 2, 4) in cands_cas, f"j_castle must keep pure Spades multi-discard (0,2,4) on Serpent; got {cands_cas}"

    # 7. j_blackboard: pure non-Spade/Club red purge kept, mixed red+black pruned
    st_bb = _make_serpent_state()
    st_bb.jokers = [_joker("j_blackboard", index=1)]
    cands_bb = _candidate_discards(st_bb, primary_hand="Pair")
    # Reds are idx 1 (2H), 3 (7D), 5 (JH), 7 (KD)
    assert (1, 3, 5, 7) in cands_bb, f"j_blackboard must keep pure-red purge (1,3,5,7) on Serpent; got {cands_bb}"
    assert all(
        len(c) == 1 or all(st_bb.hand[i].suit in ("Hearts", "Diamonds") for i in c)
        for c in cands_bb
    ), f"j_blackboard on Serpent must prune mixed black+red multi-discards; got {cands_bb}"

    # 8. j_raised_fist: dumping strictly lowest cards (raising min rank) kept
    st_rf = _make_serpent_state()
    st_rf.jokers = [_joker("j_raised_fist", index=1)]
    cands_rf = _candidate_discards(st_rf, primary_hand="Pair")
    assert (0, 1) in cands_rf, f"j_raised_fist must keep dumping pair of 2s (0,1) to raise min rank 2->5; got {cands_rf}"

    # 9. j_burnt (discards_used == 0): Pair level-up discard kept; once discards_used == 1, pruned back to 1-card
    st_br = _make_serpent_state()
    st_br.jokers = [_joker("j_burnt", index=1)]
    cands_br0 = _candidate_discards(st_br, primary_hand="Pair")
    assert (0, 1) in cands_br0, f"j_burnt first discard must keep Pair discard (0,1) on Serpent; got {cands_br0}"
    st_br.discards_used = 1
    cands_br1 = _candidate_discards(st_br, primary_hand="Pair")
    assert all(len(c) == 1 for c in cands_br1), f"j_burnt after first discard must prune multi-card discards on Serpent; got {cands_br1}"

    # 10. j_trading: triggers ONLY on 1-card discard -> all candidates on Serpent are 1-card
    st_tr = _make_serpent_state()
    st_tr.jokers = [_joker("j_trading", index=1)]
    cands_tr = _candidate_discards(st_tr, primary_hand="Pair")
    assert cands_tr and all(len(c) == 1 for c in cands_tr), f"j_trading on Serpent must keep only 1-card discards; got {cands_tr}"


# ---------------------------------------------------------------------------
# Solver 10-module DAG integrity check (0 import cycles)
# ---------------------------------------------------------------------------


def test_w13_solver_dag_has_zero_import_cycles() -> None:
    """Verify balatro_ai/solver/ preserves an acyclic import DAG."""
    solver_dir = Path(__file__).resolve().parents[1] / "solver"
    py_files = sorted(p for p in solver_dir.glob("*.py") if p.name != "__init__.py")
    mods = {p.stem for p in py_files}
    graph: dict[str, set[str]] = {m: set() for m in mods}
    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("balatro_ai.solver."):
                tgt = node.module.split(".")[2]
                if tgt in mods:
                    graph[p.stem].add(tgt)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("balatro_ai.solver."):
                        tgt = alias.name.split(".")[2]
                        if tgt in mods:
                            graph[p.stem].add(tgt)

    # Kahn's topological sort confirms 0 cycles
    in_deg = {m: 0 for m in mods}
    for src, dsts in graph.items():
        for d in dsts:
            in_deg[d] += 1
    queue = [m for m, deg in in_deg.items() if deg == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for nxt in graph[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    assert visited == len(mods), f"Cycle detected in balatro_ai/solver/ DAG: {graph}"
