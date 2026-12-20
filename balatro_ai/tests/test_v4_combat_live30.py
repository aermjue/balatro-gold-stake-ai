"""Stage-1 Pure-Physics Live-30 Combat & Boss Regression Tests (Fixes #1-#5 + FC=0/FC=1 parity)."""
from __future__ import annotations

import copy
import math
from typing import Any, List, Optional

import pytest

from balatro_ai.engine.cards import (
    RANK_BASE_CHIPS,
    RANK_TO_ID,
    SUITS,
    BlindInfo,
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
    _screen_candidate_plays,
)
from balatro_ai.solver.hand_rollout import (
    _build_crn_shuffles,
    _pack_crn_shuffles,
    _rollout_remaining_blind,
)
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver.joker_order import fast_scoring_joker_order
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
    ability: Optional[dict[str, Any]] = None,
    debuff: bool = False,
    rarity: int = 2,
) -> JokerCard:
    return JokerCard(
        index=index,
        key=key,
        name=key,
        rarity=rarity,
        sell_cost=3,
        ability=dict(ability or {}),
        debuff=debuff,
    )


def _std_deck_excluding(excluded: List[PlayingCard]) -> List[PlayingCard]:
    """Build a deterministic 52-card standard deck minus cards matching (rank, suit) in `excluded`."""
    ranks = ("Ace", "King", "Queen", "Jack", "10", "9", "8", "7", "6", "5", "4", "3", "2")
    excl_cnt: dict[tuple[str, str], int] = {}
    for c in excluded:
        if c.rank and c.suit:
            k = (c.rank, c.suit)
            excl_cnt[k] = excl_cnt.get(k, 0) + 1
    out: List[PlayingCard] = []
    idx = 100
    for rk in ranks:
        for s in SUITS:
            k = (rk, s)
            if excl_cnt.get(k, 0) > 0:
                excl_cnt[k] -= 1
                continue
            out.append(_card(idx, rk, s))
            idx += 1
    return out


# ---------------------------------------------------------------------------
# Fix #1: The Fish Partial Observability (W2 G11)
# ---------------------------------------------------------------------------


def test_live30_fix1_fish_w2_g11_discards_face_down_instead_of_blind_play(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W2 G11: On The Fish H=3 D=2 with Photochad+Brainstorm and face-down cards, purge face-down cards to draw face-up."""
    st = base_state(deck="b_yellow", ante=5, money=18, stake=8)
    st.base_hands = 4
    st.base_discards = 2
    st.hands_left = 3
    st.discards_left = 2
    st.hands_played = 1
    st.discards_used = 0
    st.chips = 0.0
    st.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=45000, mult=2.0, boss=True)
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=18, played_this_round=0
    )
    st.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=4, chips=35, mult=4, l_chips=10, l_mult=1, played=6, played_this_round=0
    )
    st.jokers = [
        _joker("j_brainstorm", index=1, rarity=3),
        _joker("j_photograph", index=2, rarity=1),
        _joker("j_hanging_chad", index=3, rarity=1),
        _joker("j_supernova", index=4, rarity=1),
    ]
    # Rank-sorted hand on The Fish after Hand 1 play: 3 visible low cards + 5 face-down cards (all <= 7!)
    st.hand = [
        _card(1, "8", "Spades"),
        _card(2, "7", "Hearts"),
        _card(3, "7", "Clubs"),
        _card(4, "6", "Diamonds", hidden=True),
        _card(5, "5", "Spades", hidden=True),
        _card(6, "4", "Hearts", hidden=True),
        _card(7, "3", "Clubs", hidden=True),
        _card(8, "2", "Diamonds", hidden=True),
    ]
    # Unseen pool for hidden cards + remaining deck rich in face cards (K, Q, J)
    rem = _std_deck_excluding(st.hand)
    st.remaining_deck = list(rem)
    # Put true hidden cards in full_deck (disjoint from remaining_deck)
    st.full_deck = [
        _card(i + 1, c.rank or "2", c.suit or "Spades", hidden=False) for i, c in enumerate(st.hand)
    ] + list(rem)

    # 1. _candidate_discards must generate face-down-purging discard covering all 5 hidden cards
    disc_cands = _candidate_discards(st, primary_hand="Pair")
    assert (3, 4, 5, 6, 7) in disc_cands, f"Expected full 5-hidden purge discard (3,4,5,6,7), got {disc_cands}"

    # 2. solve_hand on BOTH FC=0 and FC=1 must DISCARD face-down cards (NEVER play ['??']!)
    decs = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        dec = solve_hand(st)
        decs[fc] = (dec.action, list(dec.card_indices), dec.hand_name)
        assert dec.action == "discard", f"FC={fc} W2 G11 The Fish H=3 D=2 must discard face-down cards, got {dec}"
        assert set(dec.card_indices) == {4, 5, 6, 7, 8}, (
            f"FC={fc} W2 G11 must purge all 5 face-down cards (1-based 4..8), got {dec.card_indices}"
        )
    assert decs["0"] == decs["1"], f"W2 G11 The Fish FC=0 vs FC=1 mismatch: {decs}"

    # 3. Direct rollout parity (FC=0 == FC=1) for BOTH Step-0 discard AND Step-0 blind play ['??']
    shufs = _build_crn_shuffles(st, 16, allow_fast_cap=False)
    opt_j = fast_scoring_joker_order(st)
    blind1_res = score_hand(st, [st.hand[3]], [c for i, c in enumerate(st.hand) if i != 3], opt_j)
    blind1_tup = ((3,), [st.hand[3]], [j.index for j in opt_j], blind1_res)

    r_disc = {}
    r_play = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        r_disc[fc] = _rollout_remaining_blind(
            st, "discard", None, (3, 4, 5, 6, 7), shufs, "Pair", opt_j,
            packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
        )
        r_play[fc] = _rollout_remaining_blind(
            st, "play", blind1_tup, None, shufs, "Pair", opt_j,
            packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
        )
    for tag, rd in (("fish_discard", r_disc), ("fish_blind_play", r_play)):
        assert rd["1"][0] == pytest.approx(rd["0"][0], abs=1e-9), f"{tag} util drift: {rd}"
        assert rd["1"][1] == pytest.approx(rd["0"][1], abs=1e-9), f"{tag} clear_p drift: {rd}"
        assert rd["1"][2] == pytest.approx(rd["0"][2], abs=1e-6), f"{tag} mean_added drift: {rd}"
    assert r_disc["1"][0] > r_play["1"][0] + 0.10, (
        f"Face-down-purging discard (draws face-up!) must strictly beat blind ['??'] play: disc={r_disc['1']} vs play={r_play['1']}"
    )


def test_live30_fix1_fish_partial_hidden_and_over5_hidden_discards_and_anti_clairvoyance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify The Fish candidate discards for <5 enhanced-visible and >5 hidden hands, plus no follow-up hidden-card clairvoyance."""
    # Case A: 2 hidden cards + 6 enhanced non-face visible cards (keep_val >= 6) with Photochad -> must still emit 5-card face-up dig!
    st_enh = base_state(deck="b_yellow", ante=5, money=15, stake=8)
    st_enh.hands_left = 3
    st_enh.discards_left = 2
    st_enh.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=60000, mult=2.0, boss=True)
    st_enh.jokers = [
        _joker("j_brainstorm", index=1, rarity=3),
        _joker("j_photograph", index=2, rarity=1),
        _joker("j_hanging_chad", index=3, rarity=1),
    ]
    st_enh.hand = [
        _card(1, "9", "Spades", enhancement="m_mult"),
        _card(2, "8", "Hearts", enhancement="m_bonus"),
        _card(3, "7", "Clubs", enhancement="m_lucky"),
        _card(4, "6", "Diamonds", enhancement="m_mult"),
        _card(5, "5", "Spades", enhancement="m_bonus"),
        _card(6, "4", "Hearts", enhancement="m_lucky"),
        _card(7, "3", "Clubs", hidden=True),
        _card(8, "2", "Diamonds", hidden=True),
    ]
    cands_enh = _candidate_discards(st_enh, primary_hand="Pair")
    assert any(len(c) == 5 and 6 in c and 7 in c for c in cands_enh), (
        f"The Fish with 2 hidden + enhanced non-face cards must generate a 5-card hidden+non-face discard; got {cands_enh}"
    )

    # Case B: 6 hidden cards -> emits BOTH leftmost 5 AND rightmost 5 (to keep high-rank left hidden slots!)
    st_6h = copy.deepcopy(st_enh)
    st_6h.hand = [
        _card(1, "Ace", "Spades", hidden=True),
        _card(2, "King", "Hearts", hidden=True),
        _card(3, "10", "Clubs"),
        _card(4, "9", "Diamonds", hidden=True),
        _card(5, "7", "Spades", hidden=True),
        _card(6, "5", "Hearts", hidden=True),
        _card(7, "3", "Clubs", hidden=True),
        _card(8, "2", "Diamonds"),
    ]
    cands_6h = _candidate_discards(st_6h, primary_hand="Pair")
    assert (0, 1, 3, 4, 5) in cands_6h and (1, 3, 4, 5, 6) in cands_6h, (
        f"The Fish with 6 hidden cards must offer both leftmost-5 and rightmost-5 purges; got {cands_6h}"
    )

    # Case C: Anti-clairvoyance — even if all 5 hidden cards in hidden_guess_pool happen to be Kings,
    # on H=2 D=1 (target requires 2 Photochad hands) discarding 5 hidden -> 5 face-up cards beats blind ['??'] play!
    st_ac = base_state(deck="b_yellow", ante=6, money=15, stake=8)
    st_ac.base_hands = 4
    st_ac.base_discards = 2
    st_ac.hands_left = 2
    st_ac.discards_left = 1
    st_ac.hands_played = 2
    st_ac.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=28000, mult=2.0, boss=True)
    st_ac.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=5, chips=45, mult=5, l_chips=10, l_mult=1, played=12, played_this_round=0
    )
    st_ac.jokers = [
        _joker("j_brainstorm", index=1, rarity=3),
        _joker("j_photograph", index=2, rarity=1),
        _joker("j_hanging_chad", index=3, rarity=1),
    ]
    # Single Photochad+Brainstorm King High Card scores ~(45+30)*5*2^6 = ~24k (< 28k target!), so needs 2 hands!
    st_ac.hand = [
        _card(1, "7", "Spades"),
        _card(2, "5", "Hearts"),
        _card(3, "2", "Clubs"),
        _card(4, "King", "Spades", hidden=True),
        _card(5, "King", "Hearts", hidden=True),
        _card(6, "Queen", "Clubs", hidden=True),
        _card(7, "Queen", "Diamonds", hidden=True),
        _card(8, "Jack", "Spades", hidden=True),
    ]
    rem_ac = [_card(100 + i, "King" if i % 2 == 0 else "Queen", SUITS[i % 4]) for i in range(12)]
    st_ac.remaining_deck = list(rem_ac)
    st_ac.full_deck = [
        _card(i + 1, c.rank or "2", c.suit or "Spades", hidden=False) for i, c in enumerate(st_ac.hand)
    ] + list(rem_ac)

    decs_ac = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        d_ac = solve_hand(st_ac)
        decs_ac[fc] = (d_ac.action, list(d_ac.card_indices))
        assert d_ac.action == "discard", f"FC={fc} H=2 D=1 The Fish must discard hidden cards to reveal face-up, got {d_ac}"
    assert decs_ac["0"] == decs_ac["1"]


# ---------------------------------------------------------------------------
# Fix #2: v_telescope Primary-Hand Protection in safe stall/farm (W8 G1)
# ---------------------------------------------------------------------------


def test_live30_fix2_telescope_blocks_high_card_stall_poisoning_w8_g1() -> None:
    """W8 G1: With v_telescope owned, Phase 1c safe stall/farm must NEVER let High Card tie or overtake Pair's played count."""
    def _make_stall_state(*, has_telescope: bool, pair_played: int, hc_played: int, two_pairs_in_hand: bool = False) -> GameState:
        st = base_state(deck="b_yellow", ante=4, money=20, stake=8)
        st.base_hands = 4
        st.base_discards = 2
        st.hands_left = 4
        st.discards_left = 0
        st.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=15000, mult=1.5, boss=False)
        st.hands["Pair"] = HandInfo(
            name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=pair_played
        )
        st.hands["High Card"] = HandInfo(
            name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=hc_played
        )
        if has_telescope:
            st.vouchers = ["v_telescope"]
        st.jokers = [
            _joker("j_green_joker", index=1, ability={"mult": 25.0}),
            _joker("j_ride_the_bus", index=2, ability={"mult": 20.0}),
            _joker("j_duo", index=3, ability={"Xmult": 2.0, "type": "Pair"}),
            _joker("j_cavendish", index=4, ability={"extra": {"Xmult": 3.0}}),
            _joker("j_stuntman", index=5, ability={"extra": {"chip_mod": 250}}),
        ]
        # Stuntman(250)+Pair(55)+20 = 325 chips * (5+25+20=50 mult) * 2 * 3 = 97,500 >> 15,000 (lethal!)
        # Single non-face High Card: (250+5+2)* (1+25+20=46) * 3 = ~35k — wait, calibrate target above High Card and below Pair!
        st.blind.chips_needed = 45000  # High Card ~35k (< 45k*0.85=38.25k!), Pair ~97.5k (>= 45k!)
        if two_pairs_in_hand:
            # Make Pair of Kings lethal (with Glass or higher chips) and Pair of 2s non-lethal safe Pair stall?
            # Use j_photograph on Kings (Pair of Kings = ~195k lethal; Pair of 2s = ~30k non-lethal; High Card 2 = ~11k!)
            st.jokers = [
                _joker("j_green_joker", index=1, ability={"mult": 18.0}),
                _joker("j_photograph", index=2),
                _joker("j_hanging_chad", index=3),
                _joker("j_stuntman", index=4, ability={"extra": {"chip_mod": 250}}),
            ]
            # Pair of 2s: (250+55+4) * (5+18) = 7,107 (< 18k*0.85 = 15.3k!)
            # Pair of Kings w/ Photo+Chad: (250+55+40) * (5*8+18) = ~20,010 (>= 18k lethal!)
            st.blind.chips_needed = 18000
            st.hand = [
                _card(1, "King", "Spades"),
                _card(2, "King", "Hearts"),
                _card(3, "2", "Clubs"),
                _card(4, "2", "Diamonds"),
                _card(5, "9", "Spades"),
                _card(6, "7", "Hearts"),
                _card(7, "5", "Clubs"),
                _card(8, "3", "Diamonds"),
            ]
        else:
            st.hand = [
                _card(1, "9", "Spades"),
                _card(2, "9", "Hearts"),
                _card(3, "8", "Clubs"),
                _card(4, "7", "Diamonds"),
                _card(5, "6", "Spades"),
                _card(6, "5", "Hearts"),
                _card(7, "4", "Clubs"),
                _card(8, "2", "Diamonds"),
            ]
        st.remaining_deck = _std_deck_excluding(st.hand)
        st.full_deck = list(st.hand) + list(st.remaining_deck)
        return st

    # 1. Control: WITHOUT v_telescope, Phase 1c legitimately stalls with High Card to farm Green+RTB
    st_no_tel = _make_stall_state(has_telescope=False, pair_played=12, hc_played=11)
    dec_no_tel = solve_hand(st_no_tel)
    assert dec_no_tel.action == "play" and "safe stall/farm" in dec_no_tel.reason and dec_no_tel.hand_name == "High Card", (
        f"Control without v_telescope must stall with High Card to farm scalers; got {dec_no_tel}"
    )

    # 2. WITH v_telescope: when hc_played + 1 >= pair_played (11 vs 12, 12 vs 12, or 18 vs 12), MUST NOT stall with High Card!
    for hc_p in (11, 12, 18):
        st_tel = _make_stall_state(has_telescope=True, pair_played=12, hc_played=hc_p)
        dec_tel = solve_hand(st_tel)
        assert dec_tel.action == "play" and dec_tel.hand_name == "Pair", (
            f"With v_telescope (Pair={12}, HC={hc_p}), must NOT poison Telescope with High Card stall; got {dec_tel}"
        )

    # 3. WITH v_telescope & a safe disjoint Pair (2C, 2D) available: stalls WITH primary_hand (Pair) instead of High Card!
    st_tel_pr = _make_stall_state(has_telescope=True, pair_played=12, hc_played=11, two_pairs_in_hand=True)
    dec_tel_pr = solve_hand(st_tel_pr)
    assert dec_tel_pr.action == "play" and dec_tel_pr.hand_name == "Pair" and "safe stall/farm" in dec_tel_pr.reason, (
        f"With v_telescope & safe disjoint Pair stall (2C,2D), must stall WITH Pair; got {dec_tel_pr}"
    )
    assert set(dec_tel_pr.card_indices) == {3, 4}, f"Expected disjoint 2-pair stall (indices 3,4), got {dec_tel_pr}"


# ---------------------------------------------------------------------------
# Fix #3: Seeing Double / Duo Made-Hand Discard Preservation (W4 G3 & W8 G1)
# ---------------------------------------------------------------------------


def test_live30_fix3_seeing_double_duo_w4_g3_preserves_club_pair_and_aces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W4 G3: A8 Verdant Leaf (disabled) H=2 D=1 with j_duo + j_seeing_double and AA 10H 10C must NEVER discard 10C."""
    st = base_state(deck="b_yellow", ante=8, money=25, stake=8)
    st.base_hands = 4
    st.base_discards = 2
    st.hands_left = 2
    st.discards_left = 1
    st.hands_played = 2
    st.discards_used = 1
    st.chips = 0.0
    # Verdant Leaf already disabled (joker sold), so cards are live
    st.blind = BlindInfo(
        key="bl_final_leaf", name="Verdant Leaf", chips_needed=380000, mult=2.0, boss=True, disabled=True
    )
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=14, chips=205, mult=15, l_chips=15, l_mult=1, played=40
    )
    st.hands["Two Pair"] = HandInfo(
        name="Two Pair", visible=True, level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=2
    )
    st.jokers = [
        _joker("j_blueprint", index=1, rarity=3),
        _joker("j_duo", index=2, rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
        _joker("j_seeing_double", index=3, rarity=2, ability={"extra": 2.0}),
        _joker("j_cavendish", index=4, rarity=1, ability={"extra": {"Xmult": 3.0}}),
        _joker("j_stuntman", index=5, rarity=3, ability={"extra": {"chip_mod": 250}}),
    ]
    # Hand: made Two Pair AA (no Club!) + 10H 10C (Club + non-Club Seeing Double pair!) + 4 non-Club junk cards
    st.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "10", "Hearts"),
        _card(4, "10", "Clubs"),
        _card(5, "9", "Diamonds"),
        _card(6, "7", "Spades"),
        _card(7, "5", "Diamonds"),
        _card(8, "3", "Hearts"),
    ]
    # Calibrate exact chips_needed so:
    # - Playing 10H+10C (Pair + Duo 2x + BP 2x + Seeing Double 2x + Cavendish 3x = 24x) = (205+250+20)*15*24 = 171,000
    # - Wait: add a +Mult joker or Steel/Glass/level so 2 hands with 10H+10C (~220k) + AA (~190k) >= 380k!
    # Let's check exact score of 10H+10C and AA right now using score_hand!
    st.jokers[4] = _joker("j_green_joker", index=5, rarity=1, ability={"mult": 35.0})
    # Pair 10H+10C: (205+20=225) * (15+35=50) * 2(BP->Cav=3)*3(Cav)*2(Duo)*2(SD) = 225 * 50 * 36 = 405,000!
    # Wait: make it 2-hand kill (NOT 1-hand lethal!) so solve_hand enters Phase 2!
    r_10 = score_hand(st, [st.hand[2], st.hand[3]], [c for i, c in enumerate(st.hand) if i not in (2, 3)], fast_scoring_joker_order(st))
    r_aa = score_hand(st, [st.hand[0], st.hand[1]], [c for i, c in enumerate(st.hand) if i not in (0, 1)], fast_scoring_joker_order(st))
    # r_10 is ~405k (Seeing Double 2x!), r_aa is ~204k (no Club -> 1x!)
    # Set target = int(r_10.expected_score + 0.70 * r_aa.expected_score) (~547k):
    # - Keeping AA + 10H 10C -> 10H+10C (405k) + AA (204k) = ~609k >= 547k -> 100% WIN!
    # - Discarding 10C -> loses Seeing Double 2x -> AA (204k) + lucky 2nd pair without club (204k) = ~408k < 547k -> LOSS!
    target = int(r_10.expected_score + 0.70 * r_aa.expected_score)
    assert r_10.expected_score < target < (r_10.expected_score + r_aa.expected_score)
    st.blind.chips_needed = target
    # Remaining deck with NO Clubs so breaking 10C is genuinely fatal!
    st.remaining_deck = [
        _card(100 + i, rk, s)
        for i, (rk, s) in enumerate([
            ("King", "Hearts"), ("King", "Diamonds"), ("Queen", "Spades"), ("Queen", "Hearts"),
            ("Jack", "Diamonds"), ("Jack", "Spades"), ("8", "Hearts"), ("8", "Diamonds"),
            ("6", "Spades"), ("6", "Hearts"), ("4", "Diamonds"), ("4", "Spades"),
            ("2", "Hearts"), ("2", "Spades"),
        ])
    ]
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    # 1. _keep_value must strongly protect 10C (Seeing Double Club pair), 10H (partner), and AA (Duo high pair)
    kv_as = _keep_value(st.hand[0], st)
    kv_10h = _keep_value(st.hand[2], st)
    kv_10c = _keep_value(st.hand[3], st)
    kv_9d = _keep_value(st.hand[4], st)
    assert kv_10c > kv_10h > kv_9d, f"Expected 10C ({kv_10c}) > 10H ({kv_10h}) > 9D ({kv_9d})"
    assert kv_as > kv_9d + 8.0, f"Expected made Duo Ace pair ({kv_as}) >> junk 9D ({kv_9d})"

    # 2. _candidate_discards must NOT emit any discard breaking 10C (idx 3) or AA (idxs 0,1) on H=2 D=1
    disc_cands = _candidate_discards(st, primary_hand="Pair")
    assert (4, 5, 6, 7) in disc_cands, f"Expected clean 4-junk discard (4,5,6,7); got {disc_cands}"
    for dc in disc_cands:
        assert 3 not in dc, f"Discard candidate {dc} broke Seeing Double Club 10C!"
        assert 0 not in dc and 1 not in dc, f"Discard candidate {dc} broke made Duo AA pair!"

    # 3. solve_hand on BOTH FC=0 and FC=1 must preserve 10C & win (exact parity!)
    decs = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        dec = solve_hand(st)
        decs[fc] = (dec.action, list(dec.card_indices), dec.hand_name)
        if dec.action == "discard":
            assert 4 not in dec.card_indices, f"FC={fc} W4 G3 discarded 10C (index 4)! {dec}"
            assert 1 not in dec.card_indices and 2 not in dec.card_indices, f"FC={fc} W4 G3 broke AA! {dec}"
        else:
            # Playing 10H+10C (indices 3,4) or Two Pair AA+10H+10C while keeping a winning follow-up
            assert 4 in dec.card_indices and 3 in dec.card_indices, (
                f"FC={fc} W4 G3 play must trigger Seeing Double with 10H+10C; got {dec}"
            )
    assert decs["0"] == decs["1"], f"W4 G3 FC=0 vs FC=1 decision mismatch: {decs}"


# ---------------------------------------------------------------------------
# Fix #4: The Eye + j_acrobat / j_dusk Multi-Hand Budgeting with Unused Discards (W8 G6)
# ---------------------------------------------------------------------------


def test_live30_fix4_eye_acrobat_w8_g6_reserves_pair_on_h4_d2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W8 G6: A4 The Eye H=4 D=2 + j_acrobat must NOT burn Pair on H=4; saves Pair for H=1 Acrobat 3x (19.1k >= 18k)."""
    st = base_state(deck="b_yellow", ante=4, money=20, stake=8)
    st.base_hands = 4
    st.base_discards = 2
    st.hands_left = 4
    st.discards_left = 2
    st.hands_played = 0
    st.discards_used = 0
    st.chips = 0.0
    st.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=18000, mult=2.0, boss=True)
    # Calibrate Pair Lv5 (70x6) + j_jolly (+8m on Pair) + j_sly (+50c on Pair) + j_joker (+12m) + j_acrobat (3x on H=1):
    # - Pair on H=4 (1x): (70+50+20=140) * (6+8+12=26) = 3,640
    # - Pair on H=1 (Acrobat 3x): 3,640 * 3 = 10,920!
    # Wait: let's bump Pair slightly so Pair H=1 (3x) ~ 13.6k, Two Pair (1x) ~ 3.5k, High Card (1x) ~ 1.5k -> total ~19.1k >= 18k!
    # While burning Pair on H=4 (~4.5k) leaves only Two Pair (~3.5k) + High Card (~1.5k) + Flush/Trips -> much worse!
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, played_this_round=0
    )
    st.hands["Two Pair"] = HandInfo(
        name="Two Pair", visible=True, level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=2, played_this_round=0
    )
    st.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=2, played_this_round=0
    )
    st.jokers = [
        _joker("j_acrobat", index=1, rarity=2, ability={"extra": 3.0}),
        _joker("j_sly", index=2, rarity=1, ability={"t_chips": 50, "type": "Pair"}),
        _joker("j_jolly", index=3, rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        _joker("j_joker", index=4, rarity=1, ability={"mult": 14}),
        _joker("j_blue_joker", index=5, rarity=1, ability={"extra": 2}),
    ]
    st.hand = [
        _card(1, "Queen", "Spades"),
        _card(2, "Queen", "Hearts"),
        _card(3, "Ace", "Diamonds"),
        _card(4, "10", "Clubs"),
        _card(5, "9", "Spades"),
        _card(6, "7", "Hearts"),
        _card(7, "5", "Clubs"),
        _card(8, "3", "Diamonds"),
    ]
    st.remaining_deck = _std_deck_excluding(st.hand)
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    # Verify calibration: Pair 1x (~6.5k) << 18k, Pair 3x at H=1 (~19.5k) > 18k!
    opt_j = fast_scoring_joker_order(st)
    r_pr_h4 = score_hand(st, [st.hand[0], st.hand[1]], st.hand[2:], opt_j)
    st_h1_chk = copy.deepcopy(st)
    st_h1_chk.hands_left = 1
    r_pr_h1 = score_hand(st_h1_chk, [st.hand[0], st.hand[1]], st.hand[2:], opt_j)
    assert r_pr_h4.expected_score < 18000 < r_pr_h1.expected_score + 5000
    # Calibrate target right above (Pair 1x + Two Pair 1x + High Card 1x) and below (High Card 1x + Two Pair 1x + Pair 3x)
    r_hc_h4 = score_hand(st, [st.hand[2]], [c for i, c in enumerate(st.hand) if i != 2], opt_j)
    st.blind.chips_needed = int(r_pr_h1.expected_score + 0.65 * r_hc_h4.expected_score)

    # 1. solve_hand on BOTH FC=0 and FC=1 must NOT burn Pair on H=4 D=2!
    decs = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        dec = solve_hand(st)
        decs[fc] = (dec.action, list(dec.card_indices), dec.hand_name)
        assert not (dec.action == "play" and dec.hand_name == "Pair"), (
            f"FC={fc} W8 G6 A4 The Eye H=4 D=2 + Acrobat must NOT burn Pair on H=4! Got {dec}"
        )
    assert decs["0"] == decs["1"], f"W8 G6 Eye+Acrobat H=4 D=2 FC=0 vs FC=1 mismatch: {decs}"

    # 2. Direct rollout parity (FC=0 == FC=1) for High Card play, Discard, and burning Pair
    shufs = _build_crn_shuffles(st, 16, allow_fast_cap=False)
    hc_tup = ((2,), [st.hand[2]], [j.index for j in opt_j], r_hc_h4)
    pr_tup = ((0, 1), [st.hand[0], st.hand[1]], [j.index for j in opt_j], r_pr_h4)
    rolls = {}
    for tag, atype, ptup, didxs in (
        ("play_hc", "play", hc_tup, None),
        ("play_pair_burn", "play", pr_tup, None),
        ("disc_singles", "discard", None, (4, 5, 6, 7)),
    ):
        r01 = {}
        for fc in ("0", "1"):
            monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
            r01[fc] = _rollout_remaining_blind(
                st, atype, ptup, didxs, shufs, "Pair", opt_j,
                packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
            )
        assert r01["1"][0] == pytest.approx(r01["0"][0], abs=1e-9), f"{tag} util drift: {r01}"
        assert r01["1"][1] == pytest.approx(r01["0"][1], abs=1e-9), f"{tag} clear_p drift: {r01}"
        assert r01["1"][2] == pytest.approx(r01["0"][2], abs=1e-6), f"{tag} mean_added drift: {r01}"
        rolls[tag] = r01["1"]
    assert max(rolls["play_hc"][1], rolls["disc_singles"][1]) > rolls["play_pair_burn"][1], (
        f"Reserving Pair via High Card or Discard must beat burning Pair on H=4: {rolls}"
    )


def test_live30_fix4_eye_acrobat_dusk_h3_overlapping_two_pair_beats_burning_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When High Card is already locked on The Eye (H=3) with Pair + Two Pair in hand, play Two Pair (NOT Pair!) for both Acrobat and Dusk."""
    for amp_key, amp_ab in (("j_acrobat", {"extra": 3.0}), ("j_dusk", {"extra": 1})):
        st = base_state(deck="b_yellow", ante=5, money=20, stake=8)
        st.base_hands = 4
        st.base_discards = 2
        st.hands_left = 3
        st.discards_left = 1
        st.hands_played = 1
        st.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=60000, mult=2.0, boss=True)
        st.hands["High Card"] = HandInfo(
            name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=5, played_this_round=1
        )
        st.hands["Pair"] = HandInfo(
            name="Pair", visible=True, level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, played_this_round=0
        )
        st.hands["Two Pair"] = HandInfo(
            name="Two Pair", visible=True, level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=1, played_this_round=0
        )
        st.jokers = [
            _joker(amp_key, index=1, rarity=2, ability=amp_ab),
            _joker("j_stuntman", index=2, rarity=3, ability={"extra": {"chip_mod": 250}}),
            _joker("j_joker", index=3, rarity=1, ability={"mult": 15}),
            _joker("j_duo", index=4, rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
        ]
        st.hand = [
            _card(1, "Ace", "Spades"),
            _card(2, "Ace", "Hearts"),
            _card(3, "7", "Clubs"),
            _card(4, "7", "Diamonds"),
            _card(5, "9", "Spades"),
            _card(6, "5", "Hearts"),
            _card(7, "4", "Clubs"),
            _card(8, "2", "Diamonds"),
        ]
        st.remaining_deck = _std_deck_excluding(st.hand)
        st.full_deck = list(st.hand) + list(st.remaining_deck)

        # 1. _fast_best_play_on_sim_hand must play Two Pair (keeping Pair unlocked for H=1!)
        _, _, res_sim = _fast_best_play_on_sim_hand(st, st.hand, st.jokers, 60000.0, "Pair")
        assert res_sim.hand_name == "Two Pair", (
            f"The Eye + {amp_key} at H=3 (HC locked) must play Two Pair over burning Pair; got {res_sim.hand_name}"
        )

        # 2. Exact FC=0 == FC=1 rollout parity on H=3 (where Cython _eval_rollout_best_play_c runs!)
        shufs = _build_crn_shuffles(st, 12, allow_fast_cap=False)
        opt_j = fast_scoring_joker_order(st)
        r01 = {}
        for fc in ("0", "1"):
            monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
            r01[fc] = _rollout_remaining_blind(
                st, "discard", None, (4, 5, 6, 7), shufs, "Pair", opt_j,
                packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
            )
        assert r01["1"][0] == pytest.approx(r01["0"][0], abs=1e-9), f"{amp_key} H=3 util drift: {r01}"
        assert r01["1"][1] == pytest.approx(r01["0"][1], abs=1e-9), f"{amp_key} H=3 clear_p drift: {r01}"
        assert r01["1"][2] == pytest.approx(r01["0"][2], abs=1e-6), f"{amp_key} H=3 mean_added drift: {r01}"


def test_live30_fix4_eye_acrobat_flush_nuke_never_broken_by_overlapping_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case A: bl_eye + j_acrobat with a 5-card Flush nuke (and HC locked) must NEVER break the Flush with an overlapping Pair (FC=0 == FC=1)."""
    st = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st.base_hands = 4
    st.base_discards = 2
    st.hands_left = 2
    st.discards_left = 0
    st.hands_played = 2
    st.chips = 0.0
    st.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=20000, mult=2.0, boss=True)
    st.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=5, played_this_round=1
    )
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=2, played_this_round=0
    )
    st.hands["Two Pair"] = HandInfo(
        name="Two Pair", visible=True, level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=1, played_this_round=0
    )
    st.hands["Flush"] = HandInfo(
        name="Flush", visible=True, level=8, chips=140, mult=18, l_chips=15, l_mult=2, played=25, played_this_round=0
    )
    st.jokers = [
        _joker("j_acrobat", index=1, rarity=2, ability={"extra": 3.0}),
        _joker("j_tribe", index=2, rarity=3, ability={"Xmult": 2.0, "type": "Flush"}),
        _joker("j_stuntman", index=3, rarity=3, ability={"extra": {"chip_mod": 250}}),
        _joker("j_joker", index=4, rarity=1, ability={"mult": 10}),
    ]
    # 5-card Spade Flush (AS, KS, QS, 9S, 4S) + 3 distinct off-suit cards pairing with Flush ranks (KH, 9D, 4C):
    # Every Pair / Two Pair overlaps the 5-card Flush nuke; High Card is already locked out!
    st.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "King", "Spades"),
        _card(3, "Queen", "Spades"),
        _card(4, "9", "Spades"),
        _card(5, "4", "Spades"),
        _card(6, "King", "Hearts"),
        _card(7, "9", "Diamonds"),
        _card(8, "4", "Clubs"),
    ]
    # Remaining deck has NO Spades so breaking the Flush at H=2 cannot re-draw a Flush at H=1!
    st.remaining_deck = [
        _card(100 + i, rk, s)
        for i, (rk, s) in enumerate([
            ("Ace", "Hearts"), ("Queen", "Diamonds"), ("10", "Clubs"), ("10", "Hearts"),
            ("8", "Diamonds"), ("8", "Clubs"), ("6", "Hearts"), ("6", "Diamonds"),
            ("3", "Clubs"), ("3", "Hearts"), ("2", "Diamonds"), ("2", "Clubs"),
        ])
    ]
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    opt_j = fast_scoring_joker_order(st)
    r_fl = score_hand(st, st.hand[:5], st.hand[5:], opt_j)
    # Calibrate chips_needed so 1x Flush at H=2 is non-lethal, while Flush(H=2) + Pair*3x(H=1) clears!
    # Breaking Flush for overlapping Pair at H=2 leaves no Flush on H=1 (no Spades in deck) -> much worse!
    target = int(r_fl.expected_score * 1.18)
    st.blind.chips_needed = target

    # 1. _fast_best_play_on_sim_hand must play the intact 5-card Flush (NOT break it with overlapping Pair/Two Pair!)
    _, _, res_sim = _fast_best_play_on_sim_hand(st, st.hand, opt_j, float(target), "Flush")
    assert res_sim.hand_name == "Flush", (
        f"bl_eye + j_acrobat with 5-card Flush nuke (HC locked) must NOT break Flush with overlapping Pair; got {res_sim.hand_name}"
    )

    # 2. Exact FC=0 == FC=1 rollout parity hitting the exact H=2 state inside Cython _eval_rollout_best_play_c:
    # Start at H=3 D=0 (HC unlocked), play step-0 High Card [2C], draw 4C -> lands directly in H=2 with HC locked & 5-card Flush + overlapping Pairs!
    st_r = copy.deepcopy(st)
    st_r.hands_left = 3
    st_r.hands_played = 1
    st_r.hands["High Card"].played_this_round = 0
    st_r.hand[7] = _card(9, "2", "Clubs")
    st_r.remaining_deck = [_card(8, "4", "Clubs")] + list(st.remaining_deck)
    st_r.full_deck = list(st_r.hand) + list(st_r.remaining_deck)
    p0_hc = score_hand(st_r, [st_r.hand[7]], st_r.hand[:7], opt_j)
    p0_tup = ((7,), [st_r.hand[7]], [j.index for j in opt_j], p0_hc)
    # Use deterministic shuffles whose first drawn card is 4C (and remaining deck has zero Spades)
    shufs = [([_card(8, "4", "Clubs")] + list(st.remaining_deck), {}) for _ in range(8)]
    r01 = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        r01[fc] = _rollout_remaining_blind(
            st_r, "play", p0_tup, None, shufs, "Flush", opt_j,
            packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
        )
    assert r01["1"][0] == pytest.approx(r01["0"][0], abs=1e-9), f"Flush-nuke Eye+Acrobat util drift: {r01}"
    assert r01["1"][1] == pytest.approx(r01["0"][1], abs=1e-9), f"Flush-nuke Eye+Acrobat clear_p drift: {r01}"
    assert r01["1"][2] == pytest.approx(r01["0"][2], abs=1e-6), f"Flush-nuke Eye+Acrobat mean_added drift: {r01}"
    assert r01["1"][2] > r_fl.expected_score, (
        f"Expected rollout to preserve and play Flush ({r_fl.expected_score:.0f}) rather than breaking it with overlapping Pair; got {r01['1']}"
    )


def test_live30_fix4_eye_dusk_glass_ace_not_burned_on_lv1_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case B: bl_eye + j_dusk (no Acrobat) with High Card + Glass Ace must NEVER burn Glass Ace on Lv1 Pair (FC=0 == FC=1)."""
    st = base_state(deck="b_yellow", ante=6, money=20, stake=8)
    st.base_hands = 4
    st.base_discards = 2
    st.hands_left = 2
    st.discards_left = 0
    st.hands_played = 2
    st.chips = 0.0
    st.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=65000, mult=2.0, boss=True)
    st.hands["High Card"] = HandInfo(
        name="High Card", visible=True, level=25, chips=245, mult=25, l_chips=10, l_mult=1, played=40, played_this_round=0
    )
    st.hands["Pair"] = HandInfo(
        name="Pair", visible=True, level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=0, played_this_round=0
    )
    # j_dusk ONLY (no j_acrobat -> acr_cnt_sim == 0)
    st.jokers = [
        _joker("j_dusk", index=1, rarity=2, ability={"extra": 1}),
        _joker("j_stuntman", index=2, rarity=3, ability={"extra": {"chip_mod": 250}}),
        _joker("j_joker", index=3, rarity=1, ability={"mult": 15}),
    ]
    # Glass Ace + plain Ace + 6 distinct non-paired singletons (no Flush, no Straight, no Glass-free Pair!)
    st.hand = [
        _card(1, "Ace", "Spades", enhancement="m_glass"),
        _card(2, "Ace", "Hearts"),
        _card(3, "King", "Diamonds"),
        _card(4, "Queen", "Clubs"),
        _card(5, "9", "Spades"),
        _card(6, "7", "Hearts"),
        _card(7, "5", "Diamonds"),
        _card(8, "3", "Clubs"),
    ]
    # Deck with distinct non-matching low cards so drawing 1 card never forms a non-Glass Pair/Flush/Straight
    st.remaining_deck = [
        _card(100 + i, rk, s)
        for i, (rk, s) in enumerate([
            ("2", "Hearts"), ("2", "Diamonds"), ("2", "Spades"), ("2", "Clubs"),
            ("4", "Hearts"), ("4", "Diamonds"), ("4", "Spades"), ("4", "Clubs"),
        ])
    ]
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    opt_j = fast_scoring_joker_order(st)
    r_hc_glass = score_hand(st, [st.hand[0]], st.hand[1:], opt_j)
    r_pr_glass = score_hand(st, [st.hand[0], st.hand[1]], st.hand[2:], opt_j)
    assert r_hc_glass.expected_score > r_pr_glass.expected_score * 3.0
    target = int(r_hc_glass.expected_score * 1.60)
    st.blind.chips_needed = target

    # 1. _fast_best_play_on_sim_hand must play High Card (NOT burn Glass Ace on Lv1 Pair!)
    p_sim, _, res_sim = _fast_best_play_on_sim_hand(st, st.hand, opt_j, float(target), "High Card")
    assert res_sim.hand_name == "High Card", (
        f"bl_eye + j_dusk (no Acrobat) must NOT burn Glass Ace on Lv1 Pair; got {res_sim.hand_name} ({[c.rank for c in p_sim]})"
    )

    # 2. Exact FC=0 == FC=1 rollout parity hitting the exact H=2 D=0 Glass-only state inside Cython _eval_rollout_best_play_c:
    # Start at H=2 D=1 with 2C in slot 7; step-0 discard (7,) draws 3C -> exact H=2 D=0 Glass-Ace state!
    st_r = copy.deepcopy(st)
    st_r.discards_left = 1
    st_r.hand[7] = _card(9, "2", "Clubs")
    st_r.remaining_deck = [_card(8, "3", "Clubs")] + [c for c in st.remaining_deck if not (c.rank == "2" and c.suit == "Clubs")]
    st_r.full_deck = list(st_r.hand) + list(st_r.remaining_deck)
    shufs = [([_card(8, "3", "Clubs")] + list(st.remaining_deck[:7]), {}) for _ in range(8)]
    r01 = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        r01[fc] = _rollout_remaining_blind(
            st_r, "discard", None, (7,), shufs, "High Card", opt_j,
            packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
        )
    assert r01["1"][0] == pytest.approx(r01["0"][0], abs=1e-9), f"Glass-Ace Eye+Dusk util drift: {r01}"
    assert r01["1"][1] == pytest.approx(r01["0"][1], abs=1e-9), f"Glass-Ace Eye+Dusk clear_p drift: {r01}"
    assert r01["1"][2] == pytest.approx(r01["0"][2], abs=1e-6), f"Glass-Ace Eye+Dusk mean_added drift: {r01}"
    assert r01["1"][2] >= r_hc_glass.expected_score * 0.99, (
        f"Expected rollout to play High Card ({r_hc_glass.expected_score:.0f}) instead of burning Glass Ace on Lv1 Pair; got {r01['1']}"
    )


# ---------------------------------------------------------------------------
# Fix #5: Exact Sort-Interval Belief Filtering + v_petroglyph 0-Discard Fix
# ---------------------------------------------------------------------------


def test_live30_fix5a_sort_interval_belief_filtering_exact_bounds_and_fallbacks() -> None:
    """_build_crn_shuffles constrains face-down cards to [right_vis_rank, left_vis_rank] on rank-sorted hands with clean fallbacks."""
    # 1. The Fish rank-sorted hand: [Ace, King, ??, ??, 10, 7, ??, 3]
    st = base_state(deck="b_yellow", ante=5, money=15, stake=8)
    st.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=30000, mult=2.0, boss=True)
    st.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "King", "Hearts"),
        _card(3, "Queen", "Clubs", hidden=True),
        _card(4, "Jack", "Diamonds", hidden=True),
        _card(5, "10", "Spades"),
        _card(6, "7", "Hearts"),
        _card(7, "5", "Clubs", hidden=True),
        _card(8, "3", "Diamonds"),
    ]
    # Put interleaved cards in remaining_deck so hidden_guess_pool spans ALL ranks 2..14 (including true hidden cards!)
    all52 = _std_deck_excluding([])
    vis_sigs = {(c.rank_id, c.suit) for c in st.hand if not c.hidden}
    hid_sigs = {(c.rank_id, c.suit) for c in st.hand if c.hidden}
    non_vis = [c for c in all52 if (c.rank_id, c.suit) not in vis_sigs]
    st.remaining_deck = [c for i, c in enumerate(non_vis) if i % 2 == 0 and (c.rank_id, c.suit) not in hid_sigs]
    st.full_deck = list(all52)

    shufs = _build_crn_shuffles(st, 64, seed_override=4242, allow_fast_cap=False)
    assert len(shufs) == 64
    for _, hmap in shufs:
        assert set(hmap.keys()) == {2, 3, 6}
        # Slots 2, 3 sit between King(13) and 10(10) -> MUST be in [10, 13] AND monotonic hmap[2] >= hmap[3]!
        assert 10 <= hmap[2].rank_id <= 13, f"Slot 2 violated [10,13]: {hmap[2]}"
        assert 10 <= hmap[3].rank_id <= 13, f"Slot 3 violated [10,13]: {hmap[3]}"
        assert hmap[2].rank_id >= hmap[3].rank_id, f"Adjacent hidden slots not descending: {hmap[2]} vs {hmap[3]}"
        # Slot 6 sits between 7(7) and 3(3) -> MUST be in [3, 7]!
        assert 3 <= hmap[6].rank_id <= 7, f"Slot 6 violated [3,7]: {hmap[6]}"
        # No duplicate card identities across hidden slots
        sigs = [(hmap[i].rank_id, hmap[i].suit) for i in (2, 3, 6)]
        assert len(set(sigs)) == 3, f"Duplicate card sampled across hidden slots: {sigs}"

    # 2. Leftmost & rightmost hidden slots: [??, 10H, 8S, ??, ??]
    st_edge = copy.deepcopy(st)
    st_edge.hand = [
        _card(1, "King", "Spades", hidden=True),
        _card(2, "10", "Hearts"),
        _card(3, "8", "Spades"),
        _card(4, "6", "Clubs", hidden=True),
        _card(5, "4", "Diamonds", hidden=True),
    ]
    st_edge.remaining_deck = [c for i, c in enumerate(non_vis) if i % 2 == 0 and c.rank_id not in (13, 6, 4)]
    shufs_edge = _build_crn_shuffles(st_edge, 48, seed_override=777, allow_fast_cap=False)
    for _, hmap in shufs_edge:
        assert 10 <= hmap[0].rank_id <= 14, f"Leftmost hidden slot violated [10,14]: {hmap[0]}"
        assert 2 <= hmap[3].rank_id <= 8 and 2 <= hmap[4].rank_id <= 8
        assert hmap[3].rank_id >= hmap[4].rank_id

    # 3. The Mark with visible anchors: [Ace, ??, ??, 10, 5] -> face cards in [11, 13], descending!
    st_mk = copy.deepcopy(st)
    st_mk.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=30000, mult=2.0, boss=True)
    st_mk.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "King", "Hearts", hidden=True),
        _card(3, "Jack", "Clubs", hidden=True),
        _card(4, "10", "Diamonds"),
        _card(5, "5", "Spades"),
    ]
    shufs_mk = _build_crn_shuffles(st_mk, 32, seed_override=888, allow_fast_cap=False)
    for _, hmap in shufs_mk:
        assert hmap[1].rank_id in (11, 12, 13) and hmap[2].rank_id in (11, 12, 13)
        assert hmap[1].rank_id >= hmap[2].rank_id
    # Also recognize The Mark by key="bl_mark" even when name is empty/localized
    st_mk_key = copy.deepcopy(st_mk)
    st_mk_key.blind = BlindInfo(key="bl_mark", name="", chips_needed=30000, mult=2.0, boss=True)
    shufs_mk_key = _build_crn_shuffles(st_mk_key, 24, seed_override=889, allow_fast_cap=False)
    for _, hmap in shufs_mk_key:
        assert hmap[1].rank_id in (11, 12, 13) and hmap[2].rank_id in (11, 12, 13)
        assert hmap[1].rank_id >= hmap[2].rank_id

    # 4. Clean fallback on suit-sorted / unsorted hand ([Ace S, 5S, ??, King H, 4H]) and The House (all hidden)
    st_suit = copy.deepcopy(st)
    st_suit.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "5", "Spades"),
        _card(3, "Queen", "Hearts", hidden=True),
        _card(4, "King", "Hearts"),
        _card(5, "4", "Hearts"),
    ]
    shufs_suit = _build_crn_shuffles(st_suit, 16, seed_override=999, allow_fast_cap=False)
    assert len(shufs_suit) == 16 and all(2 in hm for _, hm in shufs_suit)

    st_house = copy.deepcopy(st)
    st_house.blind = BlindInfo(key="bl_house", name="The House", chips_needed=30000, mult=2.0, boss=True)
    for c in st_house.hand:
        c.hidden = True
    shufs_house = _build_crn_shuffles(st_house, 12, seed_override=1001, allow_fast_cap=False)
    assert len(shufs_house) == 12 and all(len(hm) == len(st_house.hand) for _, hm in shufs_house)


def test_live30_fix5b_petroglyph_zero_discards_not_wrapped_fc0_fc1_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix #5B: True base_discards=0 (after v_petroglyph) must stay 0 (NOT wrap back to 2!) in _fast_core, py_fast_core, and rollouts."""
    from balatro_ai.engine import _fast_core, py_fast_core

    # 1. SHOP state with base_hands=4, base_discards=0, stake=8, v_petroglyph + j_banner (+30 Chips per remaining discard):
    #    With High Card Lv10 (95 chips, 10 mult) and deck of plain 2s..9s:
    #    - True 0 discards -> j_banner adds +0 chips -> score = (95 + rank_chips) * 10 <= (95 + 9) * 10 = 1,040!
    #    - Buggy wrap to 2 discards -> j_banner adds +60 chips -> score = (95 + 60 + rank_chips) * 10 >= 1,570!
    deck_low = [
        _card(i + 1, str((i % 8) + 2), SUITS[i % 4]) for i in range(32)
    ]
    st_shop = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st_shop.state_name = "SHOP"
    st_shop.base_hands = 4
    st_shop.base_discards = 0
    st_shop.hands_left = 0
    st_shop.discards_left = 0
    st_shop.vouchers = ["v_petroglyph"]
    st_shop.full_deck = list(deck_low)
    st_shop.remaining_deck = list(deck_low)
    for hn, hi in st_shop.hands.items():
        if hn == "High Card":
            st_shop.hands[hn] = HandInfo(
                name="High Card", visible=True, level=10, chips=95, mult=10, l_chips=10, l_mult=1, played=25
            )
        else:
            st_shop.hands[hn] = HandInfo(
                name=hn, visible=hi.visible, level=1, chips=5, mult=1, l_chips=hi.l_chips, l_mult=hi.l_mult, played=0
            )
    j_ban = [_joker("j_banner", index=1, rarity=1, ability={"extra": 30})]
    st_shop.jokers = list(j_ban)

    tr_c, ha_c = _fast_core.fast_simulate_blind_trajectories(
        st_shop, j_ban, "High Card", 2000.0, 10, None, None, None, None, 0
    )
    tr_p, ha_p = py_fast_core._py_simulate_blind_trajectories(
        st_shop, j_ban, "High Card", 2000.0, 10, None, None, None, None, 0
    )
    assert ha_c == ha_p == 4
    assert tr_c == tr_p, f"v_petroglyph 0-discard FC=1 vs FC=0 mismatch:\nC={tr_c[:3]}\nP={tr_p[:3]}"
    # Verify ZERO Banner chips were added (meaning discards_sim was strictly 0, NOT wrapped to 1 or 2!)
    for traj in tr_c:
        assert traj[0] <= 1100.0, f"Expected true 0 discards (Banner +0 -> <=1100), got {traj[0]} (wrapped to >0 discards!)"

    # Adding j_drunkard (+1 discard) must yield exactly 1 discard (+30 Banner chips -> 1250..1400) in BOTH FC=1 & FC=0!
    j_ban_drunk = j_ban + [_joker("j_drunkard", index=2, rarity=1, ability={"d_size": 1})]
    tr_dc, _ = _fast_core.fast_simulate_blind_trajectories(
        st_shop, j_ban_drunk, "High Card", 2000.0, 10, None, None, None, None, 0
    )
    tr_dp, _ = py_fast_core._py_simulate_blind_trajectories(
        st_shop, j_ban_drunk, "High Card", 2000.0, 10, None, None, None, None, 0
    )
    assert tr_dc == tr_dp
    for traj in tr_dc:
        assert 1250.0 <= traj[0] <= 1400.0, f"Expected exactly 1 discard (+30 Banner chips -> 1250..1400), got {traj[0]}"

    # Legacy unset fixture (base_hands=0, base_discards=0, no v_petroglyph, stake=8) still gets stake=8 fallback (2 discards -> +60 Banner chips)
    st_legacy = copy.deepcopy(st_shop)
    st_legacy.base_hands = 0
    st_legacy.base_discards = 0
    st_legacy.vouchers = []
    st_legacy.raw = {}
    tr_lc, _ = _fast_core.fast_simulate_blind_trajectories(
        st_legacy, j_ban, "High Card", 2000.0, 10, None, None, None, None, 0
    )
    tr_lp, _ = py_fast_core._py_simulate_blind_trajectories(
        st_legacy, j_ban, "High Card", 2000.0, 10, None, None, None, None, 0
    )
    assert tr_lc == tr_lp
    for traj in tr_lc:
        assert 1550.0 <= traj[0] <= 1700.0, f"Legacy unset fixture on stake=8 should get 2 discards (+60 Banner chips), got {traj[0]}"

    # Explicit raw['base_discards'] == 0 even with base_hands=0 stays 0 discards in BOTH FC=1 & FC=0
    st_raw0 = copy.deepcopy(st_legacy)
    st_raw0.raw = {"base_discards": 0}
    tr_rc, _ = _fast_core.fast_simulate_blind_trajectories(
        st_raw0, j_ban, "High Card", 2000.0, 10, None, None, None, None, 0
    )
    tr_rp, _ = py_fast_core._py_simulate_blind_trajectories(
        st_raw0, j_ban, "High Card", 2000.0, 10, None, None, None, None, 0
    )
    assert tr_rc == tr_rp
    for traj in tr_rc:
        assert traj[0] <= 1100.0, f"Explicit raw['base_discards']=0 must stay 0 discards, got {traj[0]}"

    # 2. SELECTING_HAND rollout parity with base_hands=4, base_discards=0, discards_left=0, v_petroglyph
    st_sel = copy.deepcopy(st_shop)
    st_sel.state_name = "SELECTING_HAND"
    st_sel.hands_left = 3
    st_sel.discards_left = 0
    st_sel.discards_used = 0
    st_sel.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=3500, mult=1.5, boss=False)
    st_sel.hand = list(deck_low[:8])
    st_sel.remaining_deck = list(deck_low[8:])
    shufs = _build_crn_shuffles(st_sel, 10, allow_fast_cap=False)
    p0_res = score_hand(st_sel, [st_sel.hand[0]], st_sel.hand[1:], j_ban)
    p0_tup = ((0,), [st_sel.hand[0]], [1], p0_res)
    r_sel = {}
    for fc in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        r_sel[fc] = _rollout_remaining_blind(
            st_sel, "play", p0_tup, None, shufs, "High Card", j_ban,
            packed_shuffles=_pack_crn_shuffles(shufs) if fc == "1" else None,
        )
    assert r_sel["1"][0] == pytest.approx(r_sel["0"][0], abs=1e-9)
    assert r_sel["1"][1] == pytest.approx(r_sel["0"][1], abs=1e-9)
    assert r_sel["1"][2] == pytest.approx(r_sel["0"][2], abs=1e-6)
