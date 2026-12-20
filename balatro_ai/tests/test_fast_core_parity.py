"""Differential parity, Review Focus #3 corner-case, and speedup tests for `engine._fast_core`."""
from __future__ import annotations

import copy
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import pytest

from balatro_ai.engine.cards import (
    HAND_ORDER,
    ID_TO_RANK,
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
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import ScoreResult, score_hand
from balatro_ai.sim.catalog import BLINDS, JOKERS, PLANETS


_ENHANCEMENTS = (
    "none",
    "m_bonus",
    "m_mult",
    "m_wild",
    "m_glass",
    "m_steel",
    "m_stone",
    "m_gold",
    "m_lucky",
)
_CARD_EDITIONS = (None, "foil", "holo", "polychrome")
_JOKER_EDITIONS = (None, "foil", "holo", "polychrome", "negative")
_SEALS = (None, "Gold", "Red", "Blue", "Purple")
_DECKS = ("b_yellow", "b_plasma", "b_checkered", "b_red", "b_blue")
_RANKS = tuple(RANK_TO_ID.keys())
_PLANET_KEYS = tuple(PLANETS.keys())
_ALL_JOKER_KEYS = tuple(sorted(JOKERS.keys()))
_ALL_BOSS_KEYS = tuple(k for k in sorted(BLINDS.keys()) if k not in ("bl_small", "bl_big"))


def _make_card(
    rng: random.Random,
    idx: int,
    *,
    force_hidden: Optional[bool] = None,
    force_debuff: Optional[bool] = None,
) -> PlayingCard:
    rank = rng.choice(_RANKS)
    rid = RANK_TO_ID[rank]
    suit = rng.choice(SUITS)
    return PlayingCard(
        index=idx,
        sort_id=idx + 100,
        hidden=rng.random() < 0.08 if force_hidden is None else force_hidden,
        rank=rank,
        rank_id=rid,
        suit=suit,
        base_chips=RANK_BASE_CHIPS[rid],
        bonus_chips=rng.choice((0, 0, 0, 5, 15, 25)),
        enhancement=rng.choice(_ENHANCEMENTS) if rng.random() < 0.45 else "none",
        edition=rng.choice(_CARD_EDITIONS) if rng.random() < 0.25 else None,
        seal=rng.choice(_SEALS) if rng.random() < 0.25 else None,
        debuff=rng.random() < 0.08 if force_debuff is None else force_debuff,
        played_this_ante=rng.random() < 0.15,
    )


def _make_joker(
    rng: random.Random,
    key: str,
    idx: int,
    *,
    force_debuff: Optional[bool] = None,
    force_hidden: Optional[bool] = None,
) -> JokerCard:
    entry = JOKERS[key]
    cfg = copy.deepcopy(entry.get("config") or {})
    ab: Dict[str, Any] = dict(cfg) if isinstance(cfg, dict) else {}

    # Mix both catalog_data raw schema and env-normalized runtime ability shapes
    if rng.random() < 0.7:
        if "Xmult" in ab and "x_mult" not in ab:
            ab["x_mult"] = float(ab.pop("Xmult"))
        if key in ("j_joker", "j_popcorn", "j_flash", "j_red_card", "j_ceremonial", "j_trousers", "j_ride_the_bus", "j_green_joker"):
            if key == "j_popcorn":
                ab["mult"] = float(rng.choice((4, 8, 12, 16, 20)))
            elif key == "j_joker":
                ab["mult"] = float(ab.get("mult", 4))
            else:
                ab["mult"] = float(rng.choice((0, 2, 6, 12, 24)))
        elif key == "j_swashbuckler":
            ab["mult"] = float(rng.choice((0, 0, 5, 14)))
        elif key in ("j_square", "j_runner", "j_wee", "j_castle"):
            ex = dict(ab.get("extra")) if isinstance(ab.get("extra"), dict) else {}
            ex["chips"] = rng.choice((0, 8, 24, 60))
            ab["extra"] = ex
        elif key in ("j_hologram", "j_constellation", "j_vampire", "j_lucky_cat", "j_madness", "j_glass", "j_obelisk", "j_campfire", "j_yorick", "j_hit_the_road"):
            ab["x_mult"] = float(rng.choice((1.0, 1.25, 1.75, 2.5, 4.0)))
        elif key == "j_caino":
            ab["caino_xmult"] = float(rng.choice((1.0, 2.0, 3.0)))
        elif key == "j_loyalty_card":
            ab["loyalty_remaining"] = rng.choice((None, 0, 1, 3, 5))
            ab["hands_played_at_create"] = rng.randint(0, 4)
        elif key in ("j_selzer", "j_seltzer"):
            ab["extra"] = rng.choice((0, 1, 5, 10))
        elif key == "j_ramen":
            if rng.random() < 0.5:
                ab["x_mult"] = float(rng.choice((1.0, 1.45, 2.0)))
            else:
                ab["Xmult"] = float(rng.choice((1.0, 1.45, 2.0)))
        elif key == "j_stone" and rng.random() < 0.5:
            ab["stone_tally"] = rng.randint(0, 6)
        elif key == "j_steel_joker" and rng.random() < 0.5:
            ab["steel_tally"] = rng.randint(0, 6)
        elif key == "j_drivers_license" and rng.random() < 0.5:
            ab["driver_tally"] = rng.choice((4, 15, 16, 22))
        elif key == "j_todo_list":
            ab["to_do_poker_hand"] = rng.choice(HAND_ORDER)

    perishable = rng.random() < 0.15
    ptally = 0 if (perishable and rng.random() < 0.4) else (rng.randint(1, 5) if perishable else None)
    debuff = (ptally == 0) if force_debuff is None else force_debuff
    if force_debuff is None and not debuff and rng.random() < 0.05:
        debuff = True
    eternal = (not perishable) and (rng.random() < 0.15)
    rental = rng.random() < 0.15
    cost = int(entry.get("cost") or 4)
    sell_cost = 1 if rental else max(1, cost // 2) + rng.randint(0, 4)

    return JokerCard(
        index=idx,
        sort_id=idx + 500,
        hidden=(rng.random() < 0.04) if force_hidden is None else force_hidden,
        key=key,
        name=str(entry.get("name") or key),
        rarity=int(entry.get("rarity") or 1),
        cost=cost,
        sell_cost=sell_cost,
        edition=rng.choice(_JOKER_EDITIONS) if rng.random() < 0.25 else None,
        eternal=eternal,
        perishable=perishable,
        perish_tally=ptally,
        rental=rental,
        debuff=debuff,
        can_sell=not eternal,
        ability=ab,
    )


def _make_base_hands(rng: random.Random) -> Dict[str, HandInfo]:
    base_tbl = [
        ("Flush Five", False, 160, 16, 50, 3),
        ("Flush House", False, 140, 14, 40, 4),
        ("Five of a Kind", False, 120, 12, 35, 3),
        ("Straight Flush", True, 100, 8, 40, 4),
        ("Four of a Kind", True, 60, 7, 30, 3),
        ("Full House", True, 40, 4, 25, 2),
        ("Flush", True, 35, 4, 15, 2),
        ("Straight", True, 30, 4, 30, 3),
        ("Three of a Kind", True, 30, 3, 20, 2),
        ("Two Pair", True, 20, 2, 20, 1),
        ("Pair", True, 10, 2, 15, 1),
        ("High Card", True, 5, 1, 10, 1),
    ]
    out: Dict[str, HandInfo] = {}
    for hname, vis, c0, m0, lc, lm in base_tbl:
        lv = rng.randint(1, 6) if rng.random() < 0.35 else 1
        out[hname] = HandInfo(
            name=hname,
            visible=vis or (lv > 1),
            level=lv,
            chips=c0 + (lv - 1) * lc,
            mult=m0 + (lv - 1) * lm,
            l_chips=lc,
            l_mult=lm,
            played=rng.randint(0, 15) if rng.random() < 0.5 else 0,
            played_this_round=rng.randint(0, 2) if rng.random() < 0.25 else 0,
        )
    return out


def _make_random_case(
    rng: random.Random,
    forced_joker: Optional[str] = None,
    forced_boss: Optional[str] = None,
) -> Tuple[GameState, List[PlayingCard], List[PlayingCard], List[JokerCard]]:
    deck_key = rng.choice(_DECKS)
    n_j = rng.randint(1, 6)
    j_keys: List[str] = [forced_joker] if forced_joker else []
    while len(j_keys) < n_j:
        j_keys.append(rng.choice(_ALL_JOKER_KEYS))
    if rng.random() < 0.25 and n_j >= 2:
        rng.shuffle(j_keys)
    jokers = [_make_joker(rng, jk, idx + 1) for idx, jk in enumerate(j_keys)]

    n_play = rng.randint(1, 5)
    n_held = rng.randint(0, 6)
    played = [_make_card(rng, i + 1) for i in range(n_play)]
    held = [_make_card(rng, n_play + i + 1) for i in range(n_held)]

    # Build blind
    if forced_boss is not None:
        bkey = forced_boss
        is_boss = True
    elif rng.random() < 0.72:
        bkey = rng.choice(_ALL_BOSS_KEYS)
        is_boss = True
    else:
        bkey = rng.choice(("bl_small", "bl_big"))
        is_boss = False
    bdef = BLINDS[bkey]
    disabled = (rng.random() < 0.12) if is_boss else False
    blind = BlindInfo(
        key=bkey,
        name=str(bdef.get("name") or bkey),
        chips_needed=int(300 * float(bdef.get("mult", 1.0) or 1.0)),
        mult=float(bdef.get("mult", 1.0) or 1.0),
        disabled=disabled,
        debuff=copy.deepcopy(bdef.get("debuff") or {}),
        boss=is_boss,
        only_hand=rng.choice(HAND_ORDER) if (bkey == "bl_mouth" and rng.random() < 0.6) else None,
    )

    hands = _make_base_hands(rng)
    full_deck = [_make_card(rng, i + 1, force_hidden=False, force_debuff=False) for i in range(rng.randint(36, 56))]
    rem_deck = full_deck[: rng.randint(0, len(full_deck))]
    vouchers: List[str] = []
    consumables: List[ConsumableCard] = []
    if rng.random() < 0.25:
        vouchers.append("v_observatory")
        for ci in range(rng.randint(1, 3)):
            pk = rng.choice(_PLANET_KEYS)
            consumables.append(ConsumableCard(index=ci + 1, key=pk, set="Planet", name=PLANETS[pk]["name"]))

    targets: Dict[str, Any] = {
        "idol_rank": rng.choice(_RANKS),
        "idol_suit": rng.choice(SUITS),
        "ancient_suit": rng.choice(SUITS),
        "to_do_hand": rng.choice(HAND_ORDER),
    }
    if rng.random() < 0.6:
        targets["most_played_poker_hand"] = rng.choice(HAND_ORDER)

    state_jokers = list(jokers)
    raw_flag: Dict[str, Any] = {}
    if rng.random() < 0.2:
        raw_flag = {"live": True}
        if rng.random() < 0.3:
            # Simulate Amber Acorn hidden state.jokers with inferred unhidden jokers
            state_jokers = [
                JokerCard(index=idx + 1, hidden=True, key="", name="")
                for idx in range(len(jokers))
            ]

    st = GameState(
        raw=raw_flag,
        state=1,
        state_name="SELECTING_HAND",
        stage=0,
        ready=True,
        profile=3,
        profile_name=rng.choice(("AI_BOT", "HEADLESS")),
        profile_streak=0,
        profile_best_streak=0,
        won=False,
        game_over=False,
        seeded=False,
        deck=deck_key,
        stake=rng.choice((1, 3, 5, 8)),
        ante=rng.randint(1, 8),
        round=rng.randint(1, 24),
        money=rng.randint(-15, 80),
        bankrupt_at=-20 if any(j.key == "j_credit_card" for j in jokers) else 0,
        interest_cap=25,
        interest_amount=1,
        skips=rng.randint(0, 6),
        probabilities_normal=rng.choice((1.0, 2.0, 4.0)),
        tarots_used=rng.randint(0, 15),
        starting_deck_size=52,
        chips=0.0,
        round_eval_dollars=0,
        hands_left=rng.randint(1, 5),
        discards_left=rng.randint(0, 4),
        hands_played=rng.randint(0, 3),
        discards_used=rng.randint(0, 3),
        jokers_purchased=0,
        hand_size=8,
        joker_slots=rng.randint(4, 7),
        consumable_slots=2,
        blind_on_deck="Boss" if is_boss else "Small",
        boss_rerolled=False,
        blind=blind,
        blind_choices={},
        hand=played + held,
        jokers=state_jokers,
        consumables=consumables,
        hands=hands,
        hands_played_this_round=[],
        vouchers=vouchers,
        tags=[],
        targets=targets,
        shop_jokers=[],
        shop_vouchers=[],
        shop_boosters=[],
        reroll_cost=5,
        free_rerolls=0,
        pack_cards=[],
        pack_choices_left=0,
        pack_type="",
        remaining_deck=rem_deck,
        full_deck=full_deck,
        total_hands_played=rng.randint(0, 25),
    )
    return st, played, held, jokers


def _assert_score_result_parity(fast_res: ScoreResult, py_res: ScoreResult, label: str = "") -> None:
    assert fast_res.hand_name == py_res.hand_name, f"{label} hand_name {fast_res.hand_name} != {py_res.hand_name}"
    assert fast_res.debuffed_hand == py_res.debuffed_hand, f"{label} debuffed_hand mismatch"
    assert fast_res.min_score == py_res.min_score, f"{label} min_score {fast_res.min_score} != {py_res.min_score}"
    assert fast_res.max_score == py_res.max_score, f"{label} max_score {fast_res.max_score} != {py_res.max_score}"
    assert fast_res.glass_count == py_res.glass_count, f"{label} glass_count {fast_res.glass_count} != {py_res.glass_count}"
    assert fast_res.resets_ride_the_bus == py_res.resets_ride_the_bus, f"{label} resets_rtb mismatch"
    assert fast_res.resets_obelisk == py_res.resets_obelisk, f"{label} resets_obelisk mismatch"
    assert fast_res.expected_score == pytest.approx(py_res.expected_score, rel=1e-6, abs=1e-6), (
        f"{label} expected_score {fast_res.expected_score} != {py_res.expected_score}"
    )
    assert fast_res.expected_dollars == pytest.approx(py_res.expected_dollars, rel=1e-6, abs=1e-6), (
        f"{label} expected_dollars {fast_res.expected_dollars} != {py_res.expected_dollars}"
    )
    assert fast_res.before_mult_gain == pytest.approx(py_res.before_mult_gain, rel=1e-6, abs=1e-6), (
        f"{label} before_mult_gain {fast_res.before_mult_gain} != {py_res.before_mult_gain}"
    )
    assert fast_res.before_chips_gain == pytest.approx(py_res.before_chips_gain, rel=1e-6, abs=1e-6), (
        f"{label} before_chips_gain {fast_res.before_chips_gain} != {py_res.before_chips_gain}"
    )
    assert fast_res.before_xmult_gain == pytest.approx(py_res.before_xmult_gain, rel=1e-6, abs=1e-6), (
        f"{label} before_xmult_gain {fast_res.before_xmult_gain} != {py_res.before_xmult_gain}"
    )
    assert len(fast_res.scoring_cards) == len(py_res.scoring_cards), f"{label} scoring_cards len mismatch"
    for fc, pc in zip(fast_res.scoring_cards, py_res.scoring_cards):
        assert fc.sort_id == pc.sort_id and fc.enhancement == pc.enhancement


def _python_oracle_score(
    monkeypatch: pytest.MonkeyPatch,
    state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    jokers: Optional[List[JokerCard]] = None,
) -> ScoreResult:
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    return score_hand(state, played, held, jokers)


def test_fast_core_importable_and_version() -> None:
    from balatro_ai.engine import _fast_core

    assert isinstance(_fast_core.FAST_CORE_VERSION, int)
    assert _fast_core.FAST_CORE_VERSION >= 1
    assert callable(_fast_core.fast_evaluate_poker_hand)
    assert callable(_fast_core.fast_score_hand)
    assert callable(_fast_core.fast_simulate_blind_trajectories)


def test_fast_evaluate_poker_hand_parity() -> None:
    from balatro_ai.engine._fast_core import fast_evaluate_poker_hand

    rng = random.Random(2026001)
    for idx in range(1000):
        n_play = rng.randint(0, 5)
        played = [_make_card(rng, i + 1) for i in range(n_play)]
        ff = rng.random() < 0.25
        sm = rng.random() < 0.25
        sc = rng.random() < 0.25
        sp = rng.random() < 0.25
        mk = rng.random() < 0.25

        py_name, py_sc, py_res = evaluate_poker_hand(
            played, four_fingers=ff, shortcut=sc, smeared=sm, splash=sp, mark_hidden_faces=mk
        )
        fc_name, fc_sc, fc_res = fast_evaluate_poker_hand(
            played, four_fingers=ff, smeared=sm, shortcut=sc, splash=sp, mark_hidden_faces=mk
        )
        assert fc_name == py_name, f"case={idx}: {fc_name} != {py_name}"
        assert [id(c) for c in fc_sc] == [id(c) for c in py_sc], f"case={idx}: scoring_hand mismatch"
        assert set(fc_res.keys()) == set(py_res.keys())
        for hk in HAND_ORDER:
            assert [[id(c) for c in grp] for grp in fc_res[hk]] == [
                [id(c) for c in grp] for grp in py_res[hk]
            ], f"case={idx} hand={hk}: poker_hands dict mismatch"


def test_fast_core_matches_scorer_on_all_150_jokers_random_10k(monkeypatch: pytest.MonkeyPatch) -> None:
    from balatro_ai.engine._fast_core import fast_score_hand

    assert len(_ALL_JOKER_KEYS) == 150
    assert len(_ALL_BOSS_KEYS) == 28

    rng = random.Random(20261213)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")

    for case_idx in range(10000):
        forced_jk = _ALL_JOKER_KEYS[case_idx % 150] if case_idx < 600 else None
        forced_boss = _ALL_BOSS_KEYS[case_idx % 28] if case_idx < 280 else None
        st, played, held, jokers = _make_random_case(rng, forced_joker=forced_jk, forced_boss=forced_boss)

        py_res = score_hand(st, played, held, jokers)
        fast_res = fast_score_hand(st, played, held, jokers)
        _assert_score_result_parity(fast_res, py_res, label=f"case={case_idx}(jk={forced_jk},boss={forced_boss})")


def test_fast_core_review_focus_cycles_and_retriggers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins Review Focus #3: Blueprint/Brainstorm cycles, PhotoChad+RedSeal+Glass+Sock, Flint+Plasma, Perishable debuff, Chicot/disabled Boss."""
    from balatro_ai.engine._fast_core import fast_score_hand

    rng = random.Random(999)
    base_hands = _make_base_hands(random.Random(1))
    for h in base_hands.values():
        h.level = 1
        h.played = 0
        h.played_this_round = 0

    def _state(jokers: List[JokerCard], deck: str = "b_yellow", blind: Optional[BlindInfo] = None) -> GameState:
        return GameState(
            raw={},
            state=1,
            state_name="SELECTING_HAND",
            stage=0,
            ready=True,
            profile=3,
            profile_name="AI_BOT",
            profile_streak=0,
            profile_best_streak=0,
            won=False,
            game_over=False,
            seeded=False,
            deck=deck,
            stake=8,
            ante=4,
            round=10,
            money=20,
            bankrupt_at=0,
            interest_cap=25,
            interest_amount=1,
            skips=0,
            probabilities_normal=1.0,
            tarots_used=0,
            starting_deck_size=52,
            chips=0.0,
            round_eval_dollars=0,
            hands_left=4,
            discards_left=2,
            hands_played=0,
            discards_used=0,
            jokers_purchased=0,
            hand_size=8,
            joker_slots=5,
            consumable_slots=2,
            blind_on_deck="Boss" if (blind and blind.boss) else "Small",
            boss_rerolled=False,
            blind=blind or BlindInfo(key="bl_small", name="Small Blind", chips_needed=300),
            blind_choices={},
            hand=[],
            jokers=jokers,
            consumables=[],
            hands=copy.deepcopy(base_hands),
            hands_played_this_round=[],
            vouchers=[],
            tags=[],
            targets={},
            shop_jokers=[],
            shop_vouchers=[],
            shop_boosters=[],
            reroll_cost=5,
            free_rerolls=0,
            pack_cards=[],
            pack_choices_left=0,
            pack_type="",
            remaining_deck=[],
            full_deck=[],
        )

    ace_s = PlayingCard(index=1, sort_id=1, rank="Ace", rank_id=14, suit="Spades", base_chips=11)
    king_rg = PlayingCard(
        index=1, sort_id=1, rank="King", rank_id=13, suit="Hearts", base_chips=10, enhancement="m_glass", seal="Red"
    )
    queen_h = PlayingCard(index=2, sort_id=2, rank="Queen", rank_id=12, suit="Hearts", base_chips=10)
    bp = _make_joker(rng, "j_blueprint", 1, force_debuff=False, force_hidden=False)
    bs = _make_joker(rng, "j_brainstorm", 2, force_debuff=False, force_hidden=False)
    cav = JokerCard(key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}})

    # (a) Cyclic Blueprint <-> Brainstorm configurations (must terminate immediately & match oracle)
    cycle_lineups = [
        [copy.copy(bp), copy.copy(bs)],
        [copy.copy(bs), copy.copy(bp)],
        [copy.copy(bs), copy.copy(cav)],
        [copy.copy(bp), copy.copy(bs), copy.copy(cav)],
        [copy.copy(bp)],
        [copy.copy(cav), copy.copy(bp)],
        [copy.copy(bp), copy.copy(bp), copy.copy(bs)],
    ]
    for lineup in cycle_lineups:
        st_c = _state(lineup)
        py_r = _python_oracle_score(monkeypatch, st_c, [ace_s], [], lineup)
        fc_r = fast_score_hand(st_c, [ace_s], [], lineup)
        _assert_score_result_parity(fc_r, py_r, label=f"cycle={[j.key for j in lineup]}")

    # (b) Hanging Chad + Photograph + Sock & Buskin + Red Seal Glass King
    photo = JokerCard(key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2})
    chad = JokerCard(key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2})
    sock = JokerCard(key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, ability={"extra": 1})
    pc_jokers = [copy.copy(bp), photo, chad, sock]
    st_pc = _state(pc_jokers)
    py_pc = _python_oracle_score(monkeypatch, st_pc, [king_rg, queen_h], [], pc_jokers)
    fc_pc = fast_score_hand(st_pc, [king_rg, queen_h], [], pc_jokers)
    _assert_score_result_parity(fc_pc, py_pc, label="photo_chad_sock_red_glass")

    # (c) The Flint + b_plasma (both Lv1 and Lv5)
    flint = BlindInfo(key="bl_flint", name="The Flint", chips_needed=1000, boss=True)
    st_fp = _state([copy.copy(cav)], deck="b_plasma", blind=flint)
    st_fp.hands["Pair"].level = 5
    st_fp.hands["Pair"].chips = 70
    st_fp.hands["Pair"].mult = 6
    pair_cards = [ace_s, PlayingCard(index=2, sort_id=2, rank="Ace", rank_id=14, suit="Hearts", base_chips=11)]
    py_fp = _python_oracle_score(monkeypatch, st_fp, pair_cards, [])
    fc_fp = fast_score_hand(st_fp, pair_cards, [])
    _assert_score_result_parity(fc_fp, py_fp, label="flint_plasma")

    # (d) Perishable debuffed joker (debuff=True) including Uncommon + Baseball Card
    perish_cav = JokerCard(
        key="j_cavendish", name="Cavendish", rarity=2, perishable=True, perish_tally=0, debuff=True,
        ability={"extra": {"Xmult": 3.0}},
    )
    baseball = JokerCard(key="j_baseball", name="Baseball Card", rarity=3, ability={"extra": 1.5})
    st_per = _state([perish_cav, baseball])
    py_per = _python_oracle_score(monkeypatch, st_per, [ace_s], [])
    fc_per = fast_score_hand(st_per, [ace_s], [])
    _assert_score_result_parity(fc_per, py_per, label="perishable_debuff_baseball")
    assert fc_per.min_score == 24  # 16 * 1.5 (Baseball procs on debuffed Uncommon, Cavendish 3x does not)

    # (e) Chicot / disabled Boss blinds
    chicot = JokerCard(key="j_chicot", name="Chicot", rarity=4, ability={})
    for bk in ("bl_flint", "bl_psychic", "bl_hook", "bl_tooth", "bl_ox", "bl_arm", "bl_eye", "bl_mouth", "bl_plant"):
        dis_blind = BlindInfo(
            key=bk,
            name=str(BLINDS[bk]["name"]),
            chips_needed=1000,
            disabled=True,
            debuff=copy.deepcopy(BLINDS[bk].get("debuff") or {}),
            boss=True,
            only_hand="Flush" if bk == "bl_mouth" else None,
        )
        st_dis = _state([chicot, copy.copy(cav)], blind=dis_blind)
        st_dis.hands["Pair"].played_this_round = 2
        py_dis = _python_oracle_score(monkeypatch, st_dis, pair_cards, [queen_h, king_rg, ace_s])
        fc_dis = fast_score_hand(st_dis, pair_cards, [queen_h, king_rg, ace_s])
        _assert_score_result_parity(fc_dis, py_dis, label=f"disabled_boss_{bk}")


def test_fast_core_speedup_over_python(monkeypatch: pytest.MonkeyPatch) -> None:
    from balatro_ai.engine._fast_core import fast_score_hand, fast_simulate_blind_trajectories

    rng = random.Random(777)
    cases = [_make_random_case(rng) for _ in range(100)]

    # Warmup
    for st, pl, hd, jk in cases[:5]:
        fast_score_hand(st, pl, hd, jk)
        _python_oracle_score(monkeypatch, st, pl, hd, jk)

    import gc
    n_iters = 5000
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    py_runs = []
    cy_runs = []
    for _ in range(3):
        gc.collect()
        t0 = time.perf_counter()
        for i in range(n_iters):
            st, pl, hd, jk = cases[i % 100]
            score_hand(st, pl, hd, jk)
        py_runs.append(time.perf_counter() - t0)

        gc.collect()
        t1 = time.perf_counter()
        for i in range(n_iters):
            st, pl, hd, jk = cases[i % 100]
            fast_score_hand(st, pl, hd, jk)
        cy_runs.append(time.perf_counter() - t1)
    py_s = min(py_runs)
    cy_s = min(cy_runs)

    speedup = py_s / max(1e-9, cy_s)
    assert speedup >= 15.0, f"Expected >= 15x speedup over Python, got {speedup:.2f}x (py={py_s:.4f}s, cy={cy_s:.4f}s)"

    # Verify fast_simulate_blind_trajectories n=16 runs in < 2.5ms per blind
    st_sim, _, _, jk_sim = cases[0]
    for _ in range(3):
        fast_simulate_blind_trajectories(st_sim, jk_sim, "Pair", 3000.0, 16)
    t_sim0 = time.perf_counter()
    n_blinds = 20
    for i in range(n_blinds):
        st_b, _, _, jk_b = cases[i]
        fast_simulate_blind_trajectories(st_b, jk_b, "Flush", 10000.0, 16)
    per_blind_ms = (time.perf_counter() - t_sim0) * 1000.0 / n_blinds
    assert per_blind_ms < 2.5, f"Expected < 2.5ms per blind at n=16, got {per_blind_ms:.3f}ms"


def _make_standard_deck() -> List[PlayingCard]:
    deck: List[PlayingCard] = []
    idx = 1
    for s in SUITS:
        for rk in _RANKS:
            rid = RANK_TO_ID[rk]
            deck.append(
                PlayingCard(
                    index=idx,
                    sort_id=idx,
                    rank=rk,
                    rank_id=rid,
                    suit=s,
                    base_chips=RANK_BASE_CHIPS[rid],
                )
            )
            idx += 1
    return deck


def _make_sim_shop_state(
    deck: List[PlayingCard],
    jokers: List[JokerCard],
    hand_map: Dict[str, HandInfo],
    *,
    hands_played: int = 0,
    discards_used: int = 0,
    targets: Optional[Dict[str, Any]] = None,
    base_hands: int = 0,
    base_discards: int = 0,
) -> GameState:
    return GameState(
        raw={},
        state=1,
        state_name="SHOP",
        stage=0,
        ready=True,
        profile=3,
        profile_name="AI_BOT",
        profile_streak=0,
        profile_best_streak=0,
        won=False,
        game_over=False,
        seeded=False,
        deck="b_yellow",
        stake=3,
        ante=4,
        round=10,
        money=20,
        bankrupt_at=0,
        interest_cap=25,
        interest_amount=1,
        skips=0,
        probabilities_normal=1.0,
        tarots_used=0,
        starting_deck_size=52,
        chips=0.0,
        round_eval_dollars=0,
        hands_left=4,
        discards_left=3,
        hands_played=hands_played,
        discards_used=discards_used,
        jokers_purchased=0,
        hand_size=8,
        joker_slots=5,
        consumable_slots=2,
        blind_on_deck="Boss",
        boss_rerolled=False,
        blind=BlindInfo(key="bl_small", name="Small Blind", chips_needed=300),
        blind_choices={},
        hand=[],
        jokers=jokers,
        consumables=[],
        hands=hand_map,
        hands_played_this_round=[],
        vouchers=[],
        tags=[],
        targets={} if targets is None else dict(targets),
        shop_jokers=[],
        shop_vouchers=[],
        shop_boosters=[],
        reroll_cost=5,
        free_rerolls=0,
        pack_cards=[],
        pack_choices_left=0,
        pack_type="",
        remaining_deck=list(deck),
        full_deck=list(deck),
        base_hands=base_hands,
        base_discards=base_discards,
    )


def test_fast_simulate_blind_trajectories_boss_rules_and_crn() -> None:
    from balatro_ai.engine._fast_core import fast_simulate_blind_trajectories

    base_hands = _make_base_hands(random.Random(2))
    for h in base_hands.values():
        h.level = 2
        h.played = 1
        h.played_this_round = 0

    deck = _make_standard_deck()
    photo = JokerCard(key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2})
    chad = JokerCard(key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2})
    jokers = [photo, chad]

    st = _make_sim_shop_state(deck, jokers, base_hands)

    # 1. CRN determinism
    trajs1, ha1 = fast_simulate_blind_trajectories(st, jokers, "Pair", 5000.0, 16)
    trajs2, ha2 = fast_simulate_blind_trajectories(st, jokers, "Pair", 5000.0, 16)
    assert ha1 == 4 and ha2 == 4
    assert len(trajs1) == 16
    assert trajs1 == trajs2

    def _mean_total(trajs: List[List[float]]) -> float:
        return sum(sum(t) for t in trajs) / max(1, len(trajs))

    base_mean = _mean_total(trajs1)

    # 2. bl_needle -> 1 hand
    t_needle, ha_needle = fast_simulate_blind_trajectories(
        st, jokers, "Pair", 5000.0, 16, boss_blind=BlindInfo(key="bl_needle", name="The Needle", mult=1.0, boss=True)
    )
    assert ha_needle == 1
    assert all(len(t) == 1 for t in t_needle)
    assert _mean_total(t_needle) < base_mean

    # 3. bl_water -> 0 discards lowers Flush score vs 3 discards
    t_flush_norm, _ = fast_simulate_blind_trajectories(st, [], "Flush", 5000.0, 16)
    t_water, _ = fast_simulate_blind_trajectories(
        st, [], "Flush", 5000.0, 16, boss_blind=BlindInfo(key="bl_water", name="The Water", mult=2.0, boss=True)
    )
    assert _mean_total(t_water) < _mean_total(t_flush_norm)

    # 4. bl_plant -> debuffs face cards, crippling PhotoChad
    t_plant, _ = fast_simulate_blind_trajectories(
        st, jokers, "Pair", 5000.0, 16, boss_blind=BlindInfo(key="bl_plant", name="The Plant", mult=2.0, boss=True)
    )
    assert _mean_total(t_plant) < base_mean * 0.4

    # 5. bl_wall -> 4x target chips drops clear rate vs 2x
    t_wall, _ = fast_simulate_blind_trajectories(
        st, jokers, "Pair", 20000.0, 16, boss_blind=BlindInfo(key="bl_wall", name="The Wall", mult=4.0, boss=True)
    )
    clear_norm = sum(1 for t in trajs1 if sum(t) >= 5000.0) / 16.0
    clear_wall = sum(1 for t in t_wall if sum(t) >= 20000.0) / 16.0
    assert clear_wall <= clear_norm

    # 6. bl_flint -> halves base chips & mult
    t_flint, _ = fast_simulate_blind_trajectories(
        st, jokers, "Pair", 5000.0, 16, boss_blind=BlindInfo(key="bl_flint", name="The Flint", mult=2.0, boss=True)
    )
    assert _mean_total(t_flint) < base_mean

    # 7. bl_eye -> no repeat hands reduces multi-hand score vs normal
    t_eye, _ = fast_simulate_blind_trajectories(
        st, jokers, "Pair", 5000.0, 16, boss_blind=BlindInfo(key="bl_eye", name="The Eye", mult=2.0, boss=True)
    )
    assert _mean_total(t_eye) < base_mean

    # 8. bl_mouth -> locks to 1 hand type only (even if only_hand is pre-set in mid-round or selected on hand 1)
    st_mouth = copy.copy(st)
    st_mouth.state_name = "SELECTING_HAND"
    st_mouth.hands = {k: copy.copy(v) for k, v in base_hands.items()}
    mouth_b = BlindInfo(key="bl_mouth", name="The Mouth", mult=2.0, boss=True, only_hand="Flush Five")
    t_mouth, _ = fast_simulate_blind_trajectories(
        st_mouth, jokers, "Pair", 5000.0, 16, boss_blind=mouth_b, hands_override=3
    )
    assert _mean_total(t_mouth) == 0.0

    # 9. bl_psychic -> requires 5 cards; if hand_size < 5 (e.g. Stuntman + Manacle), cannot play 5 cards -> 0
    st_small_hand = copy.copy(st)
    st_small_hand.hand_size = 4
    t_psychic, _ = fast_simulate_blind_trajectories(
        st_small_hand, [], "Pair", 5000.0, 16,
        boss_blind=BlindInfo(key="bl_psychic", name="The Psychic", mult=2.0, debuff={"h_size_ge": 5}, boss=True),
    )
    assert _mean_total(t_psychic) == 0.0


def test_scorer_dispatch_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    import balatro_ai.engine.scorer as scorer_mod

    assert getattr(scorer_mod, "_fast_score_hand", None) is not None
    st, played, held, jokers = _make_random_case(random.Random(1234))

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    res_py = score_hand(st, played, held, jokers)

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    res_fast = score_hand(st, played, held, jokers)

    _assert_score_result_parity(res_fast, res_py, label="env_dispatch")

    # Graceful fallback to pure Python when _fast_score_hand is unavailable
    monkeypatch.setattr(scorer_mod, "_fast_score_hand", None)
    res_fallback = score_hand(st, played, held, jokers)
    _assert_score_result_parity(res_fallback, res_py, label="fallback")


def test_fast_simulate_blind_dna_triggers_from_shop_nonzero_hands_played() -> None:
    from balatro_ai.engine._fast_core import fast_simulate_blind_trajectories

    hand_map = _make_base_hands(random.Random(99))
    for h in hand_map.values():
        h.level = 1
        h.played = 0
        h.played_this_round = 0
    hand_map["High Card"] = HandInfo(
        name="High Card",
        visible=True,
        level=12,
        chips=200,
        mult=25,
        l_chips=10,
        l_mult=1,
        played=10,
        played_this_round=0,
    )

    deck = _make_standard_deck()
    dna = JokerCard(key="j_dna", name="DNA", rarity=3, ability={})
    holo = JokerCard(key="j_hologram", name="Hologram", rarity=2, ability={"x_mult": 1.0, "extra": 0.25})
    dummy = JokerCard(key="j_joker", name="Joker", rarity=1, ability={"mult": 0})

    st_shop_hp3 = _make_sim_shop_state(
        deck,
        [dna, holo],
        hand_map,
        hands_played=3,
        discards_used=1,
        base_hands=4,
        base_discards=3,
    )
    st_shop_hp0 = copy.copy(st_shop_hp3)
    st_shop_hp0.hands_played = 0

    st_mid_round_hp3 = copy.copy(st_shop_hp3)
    st_mid_round_hp3.state_name = "SELECTING_HAND"

    trajs_shop_3, ha3 = fast_simulate_blind_trajectories(st_shop_hp3, [dna, holo], "High Card", 10000.0, 8)
    trajs_shop_0, ha0 = fast_simulate_blind_trajectories(st_shop_hp0, [dna, holo], "High Card", 10000.0, 8)
    trajs_no_dna, _ = fast_simulate_blind_trajectories(st_shop_hp3, [dummy, holo], "High Card", 10000.0, 8)
    trajs_mid_hp3, _ = fast_simulate_blind_trajectories(
        st_mid_round_hp3, [dna, holo], "High Card", 10000.0, 8, hands_override=4
    )

    assert ha3 == 4 and ha0 == 4
    assert trajs_shop_3 == trajs_shop_0
    assert all(t3[0] > tnd[0] for t3, tnd in zip(trajs_shop_3, trajs_no_dna))
    assert sum(sum(t) for t in trajs_shop_3) > sum(sum(t) for t in trajs_no_dna) * 1.2
    assert sum(sum(t) for t in trajs_shop_3) > sum(sum(t) for t in trajs_mid_hp3) * 1.2


def test_fast_core_accepts_tuple_sequences(monkeypatch: pytest.MonkeyPatch) -> None:
    from balatro_ai.engine._fast_core import (
        fast_evaluate_poker_hand,
        fast_score_hand,
        fast_simulate_blind_trajectories,
    )

    st, played, held, jokers = _make_random_case(random.Random(2025))
    st_tuple = copy.copy(st)
    st_tuple.jokers = tuple(st.jokers)  # type: ignore[assignment]
    st_tuple.full_deck = tuple(st.full_deck)  # type: ignore[assignment]

    ev_py = evaluate_poker_hand(list(played), four_fingers=True, smeared=True, shortcut=True)
    ev_tuple = fast_evaluate_poker_hand(tuple(played), four_fingers=True, smeared=True, shortcut=True)
    assert ev_tuple[0] == ev_py[0]
    assert [id(c) for c in ev_tuple[1]] == [id(c) for c in ev_py[1]]
    assert set(ev_tuple[2].keys()) == set(ev_py[2].keys())
    for hname in HAND_ORDER:
        assert [[id(c) for c in grp] for grp in ev_tuple[2][hname]] == [
            [id(c) for c in grp] for grp in ev_py[2][hname]
        ]

    res_py = _python_oracle_score(monkeypatch, st, list(played), list(held), list(jokers))
    res_tuple = fast_score_hand(st_tuple, tuple(played), tuple(held), tuple(jokers))
    _assert_score_result_parity(res_tuple, res_py, label="tuple_explicit_jokers")

    res_py_st = _python_oracle_score(monkeypatch, st, list(played), list(held), list(st.jokers))
    res_tuple_none = fast_score_hand(st_tuple, tuple(played), tuple(held))
    _assert_score_result_parity(res_tuple_none, res_py_st, label="tuple_state_jokers")

    trajs_list, ha_list = fast_simulate_blind_trajectories(st, list(jokers), "Pair", 3000.0, 8)
    trajs_tuple, ha_tuple = fast_simulate_blind_trajectories(st_tuple, tuple(jokers), "Pair", 3000.0, 8)
    assert ha_tuple == ha_list
    assert trajs_tuple == trajs_list


def test_fast_core_large_hand_gt_32_cards_no_ub(monkeypatch: pytest.MonkeyPatch) -> None:
    from balatro_ai.engine._fast_core import fast_evaluate_poker_hand, fast_score_hand

    rng = random.Random(3535)
    st, _, held, _ = _make_random_case(rng)
    played_35 = [_make_card(rng, i + 1, force_hidden=False, force_debuff=False) for i in range(35)]
    # Ensure indices >= 32 exercise enhancements/face cards (Vampire & Midas Mask) and Stone cards
    played_35[32] = PlayingCard(index=33, rank="K", rank_id=13, suit="Spades", base_chips=10, enhancement="m_lucky")
    played_35[33] = PlayingCard(index=34, rank="Q", rank_id=12, suit="Hearts", base_chips=10, enhancement="m_glass")
    played_35[34] = PlayingCard(index=35, rank="A", rank_id=14, suit="Clubs", base_chips=11, enhancement="m_stone")

    for splash_flag in (False, True):
        ev_py = evaluate_poker_hand(played_35, four_fingers=True, smeared=True, shortcut=True, splash=splash_flag)
        ev_cy = fast_evaluate_poker_hand(played_35, four_fingers=True, smeared=True, shortcut=True, splash=splash_flag)
        assert ev_cy[0] == ev_py[0]
        assert [id(c) for c in ev_cy[1]] == [id(c) for c in ev_py[1]]
        for hname in HAND_ORDER:
            assert [[id(c) for c in grp] for grp in ev_cy[2][hname]] == [
                [id(c) for c in grp] for grp in ev_py[2][hname]
            ]

    jokers_vamp = [
        JokerCard(key="j_splash", name="Splash", rarity=1, ability={}),
        JokerCard(key="j_midas_mask", name="Midas Mask", rarity=2, ability={}),
        JokerCard(key="j_vampire", name="Vampire", rarity=2, ability={"x_mult": 1.0, "extra": 0.1}),
        JokerCard(key="j_pareidolia", name="Pareidolia", rarity=2, ability={}),
    ]
    res_py_35 = _python_oracle_score(monkeypatch, st, played_35, held, jokers_vamp)
    res_cy_35 = fast_score_hand(st, played_35, held, jokers_vamp)
    _assert_score_result_parity(res_cy_35, res_py_35, label="n35_vamp_midas_splash")
    assert len(res_cy_35.scoring_cards) == 35

    # Also verify > 64 cards boundary works cleanly
    played_65 = played_35 + [_make_card(rng, 36 + i) for i in range(30)]
    res_py_65 = _python_oracle_score(monkeypatch, st, played_65, held, jokers_vamp)
    res_cy_65 = fast_score_hand(st, played_65, held, jokers_vamp)
    _assert_score_result_parity(res_cy_65, res_py_65, label="n65_vamp_midas_splash")


def test_fast_simulate_ancient_joker_rotating_suit() -> None:
    from balatro_ai.engine._fast_core import fast_simulate_blind_trajectories

    hand_map = _make_base_hands(random.Random(101))
    for h in hand_map.values():
        h.level = 1
        h.played = 0
        h.played_this_round = 0

    deck = _make_standard_deck()
    ancient = JokerCard(key="j_ancient", name="Ancient Joker", rarity=3, ability={"extra": 1.5})
    st_rot = _make_sim_shop_state(
        deck,
        [ancient],
        hand_map,
        targets={"ancient_suit": "__ROTATING__"},
        base_hands=4,
        base_discards=3,
    )
    st_none = copy.copy(st_rot)
    st_none.targets = {}

    trajs_rot, ha_rot = fast_simulate_blind_trajectories(st_rot, [ancient], "Flush", 5000.0, 16)
    trajs_base, _ = fast_simulate_blind_trajectories(st_rot, [], "Flush", 5000.0, 16)
    trajs_none, _ = fast_simulate_blind_trajectories(st_none, [ancient], "Flush", 5000.0, 16)

    assert ha_rot == 4 and len(trajs_rot) == 16
    mean_rot = sum(sum(t) for t in trajs_rot) / 16.0
    mean_base = sum(sum(t) for t in trajs_base) / 16.0
    mean_none = sum(sum(t) for t in trajs_none) / 16.0
    assert mean_rot > mean_base * 1.5
    assert mean_rot > mean_none * 1.5


def test_order_preserving_crn_shuffle_52_to_53_and_50(monkeypatch: pytest.MonkeyPatch) -> None:
    """Order-preserving hash-key CRN shuffle keeps relative draw order across 52->53 & 52->50 and matches FC=1 vs FC=0."""
    from balatro_ai.solver_v2.fast_sim import _crn_card_hashes, _crn_order, _run_sim

    deck52 = _make_standard_deck()
    # Standard Pack: append 1 extra card (52 -> 53)
    extra = PlayingCard(index=53, sort_id=53, rank="2", rank_id=2, suit="Clubs", base_chips=2)
    deck53 = list(deck52) + [extra]
    # Hanged Man: remove 2 cards from the middle (52 -> 50)
    removed_ids = {id(deck52[10]), id(deck52[33])}
    deck50 = [c for c in deck52 if id(c) not in removed_ids]

    h52 = _crn_card_hashes(deck52, False)
    h53 = _crn_card_hashes(deck53, False)
    h50 = _crn_card_hashes(deck50, False)

    for s_idx in range(16):
        ord52 = [id(deck52[i]) for i in _crn_order(h52, s_idx)]
        ord53_existing = [id(deck53[i]) for i in _crn_order(h53, s_idx) if id(deck53[i]) != id(extra)]
        assert ord53_existing == ord52, f"52->53 broke relative draw order at sample {s_idx}"

        ord52_surv = [cid for cid in ord52 if cid not in removed_ids]
        ord50 = [id(deck50[i]) for i in _crn_order(h50, s_idx)]
        assert ord50 == ord52_surv, f"52->50 broke relative draw order at sample {s_idx}"

    # Verify exact FC=1 vs FC=0 parity on clean Pair deck (same hash-key shuffle)
    hand_map = _make_base_hands(random.Random(77))
    for h in hand_map.values():
        h.level = 1
        h.played = 0
        h.played_this_round = 0
    hand_map["Pair"] = HandInfo(name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12)
    jokers = [JokerCard(key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"})]
    st52 = _make_sim_shop_state(deck52, jokers, hand_map, base_hands=4, base_discards=2)

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_c, ha_c = _run_sim(st52, jokers, "Pair", 2000.0, 12)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_p, ha_p = _run_sim(st52, jokers, "Pair", 2000.0, 12)
    assert ha_c == ha_p == 4
    assert tr_c == tr_p, f"FC=1 vs FC=0 CRN shuffle parity mismatch:\nC={tr_c[:3]}\nP={tr_p[:3]}"


def test_fast_core_track2_glass_order_mouth_lethal_and_ante8_exemption(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Glass/Polychrome rightmost ordering, The Mouth 1-shot lethal, and Ante 8 Final Boss exemption (FC=1 & FC=0)."""
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver_v2.fast_sim import _run_sim, best_hand_imm_score

    # 1. Glass/Polychrome placed rightmost AFTER +Mult card even without Photo/Chad
    hand_map = _make_base_hands(random.Random(55))
    for h in hand_map.values():
        h.level = 1
        h.played = 0
        h.played_this_round = 0
    st_ord = _make_sim_shop_state(_make_standard_deck(), [], hand_map, base_hands=4, base_discards=2)
    st_ord.state_name = "SELECTING_HAND"
    st_ord.hand = [
        PlayingCard(index=1, rank="Ace", rank_id=14, suit="Spades", base_chips=11, enhancement="m_glass"),
        PlayingCard(index=2, rank="Ace", rank_id=14, suit="Hearts", base_chips=11, enhancement="m_mult"),
        PlayingCard(index=3, rank="2", rank_id=2, suit="Clubs", base_chips=2),
        PlayingCard(index=4, rank="5", rank_id=5, suit="Diamonds", base_chips=5),
    ]
    imm_sc, imm_p, _ = best_hand_imm_score(st_ord)
    assert imm_p == [1, 0], f"best_hand_imm_score must place +Mult (idx 1) BEFORE Glass (idx 0), got {imm_p}"
    # Pair (10+11+11=32) * ((2 + 4) * 2 = 12) = 384 vs Glass-first (2*2 + 4 = 8 -> 256)
    assert imm_sc == pytest.approx(384.0)

    # 2. The Mouth: 1-shot lethal Hand 1 (Flush) is NEVER rejected in favor of weaker repeatable Pair/HC
    st_m = _make_sim_shop_state(_make_standard_deck(), [], hand_map, base_hands=4, base_discards=2)
    st_m.hands["Flush"] = HandInfo(name="Flush", visible=True, level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=1)
    # Build a deck of 16 Spades across 8 distinct non-consecutive ranks so every 8-card hand has a clean Flush
    sp_ranks = [("2", 2, 2), ("4", 4, 4), ("6", 6, 6), ("8", 8, 8), ("10", 10, 10), ("Queen", 12, 10), ("King", 13, 10), ("Ace", 14, 11)]
    st_m.full_deck = [
        PlayingCard(index=i + 1, sort_id=i + 1, rank=sp_ranks[i % 8][0], rank_id=sp_ranks[i % 8][1], suit="Spades", base_chips=sp_ranks[i % 8][2])
        for i in range(16)
    ]
    mouth = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=1000, mult=2.0, boss=True)
    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        tr_m, _ = _run_sim(st_m, [], "Pair", 1000.0, 8, boss_blind=mouth)
        assert all(t[0] >= 1000.0 for t in tr_m), f"FC={fc} The Mouth rejected 1-shot lethal Hand 1: {tr_m}"

    # 3. Ante 8 Final Boss exemption: takes Glass/RTB-resetting lethal King pair (6000) over non-lethal safe 9-pair (1752)
    st_a8 = _make_sim_shop_state(_make_standard_deck(), [], hand_map, base_hands=2, base_discards=0)
    st_a8.ante = 8
    st_a8.state_name = "SELECTING_HAND"
    st_a8.hands_left = 2
    st_a8.discards_left = 0
    st_a8.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=3200, mult=6.0, boss=True)
    st_a8.hands["Pair"] = HandInfo(name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=15)
    st_a8.jokers = [
        JokerCard(index=1, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 18, "extra": 1}),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2}),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2}),
    ]
    st_a8.hand = [
        PlayingCard(index=1, rank="King", rank_id=13, suit="Spades", base_chips=10, enhancement="m_glass"),
        PlayingCard(index=2, rank="King", rank_id=13, suit="Hearts", base_chips=10),
        PlayingCard(index=3, rank="9", rank_id=9, suit="Clubs", base_chips=9),
        PlayingCard(index=4, rank="9", rank_id=9, suit="Diamonds", base_chips=9),
        PlayingCard(index=5, rank="4", rank_id=4, suit="Spades", base_chips=4),
        PlayingCard(index=6, rank="2", rank_id=2, suit="Hearts", base_chips=2),
    ]
    for fc in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc)
        dec = solve_hand(st_a8)
        assert dec.action == "play"
        assert set(dec.card_indices) == {1, 2}, f"FC={fc} Ante 8 Final Boss must take lethal Glass/RTB-reset King pair, got {dec}"


def test_track2_review_m3_m4_cython_python_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M3 (The House Burnt fog-of-war, Ante 8 dead_side & Ante 9 Endless, The Arm formula) and M4 (Crimson Heart, Loyalty Card, bl_water wb_now FC=1 == FC=0 parity)."""
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind, _score_terminal_trajectory
    from balatro_ai.solver.joker_order import fast_scoring_joker_order
    from balatro_ai.solver_v2.fast_sim import _run_sim

    hand_map = _make_base_hands(random.Random(88))
    for h in hand_map.values():
        h.level = 1
        h.played = 0
        h.played_this_round = 0
    hand_map["Pair"] = HandInfo(name="Pair", visible=True, level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=15)

    # M4a: Crimson Heart + Blueprint dynamic re-route exact parity (FC=1 == FC=0)
    deck52 = _make_standard_deck()
    j_heart = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, ability={}),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2, "type": "Pair"}),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_ch = _make_sim_shop_state(deck52, j_heart, hand_map, base_hands=4, base_discards=2)
    boss_ch = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=20000, mult=2.0, boss=True)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_ch_c, _ = _run_sim(st_ch, j_heart, "Pair", 20000.0, 12, boss_blind=boss_ch)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_ch_p, _ = _run_sim(st_ch, j_heart, "Pair", 20000.0, 12, boss_blind=boss_ch)
    assert tr_ch_c == tr_ch_p, f"M4a Crimson Heart FC=1 vs FC=0 mismatch:\nC={tr_ch_c[:3]}\nP={tr_ch_p[:3]}"

    # M4a: Loyalty Card decrement & 4x trigger exact parity (FC=1 == FC=0)
    j_loy = [
        JokerCard(index=1, key="j_loyalty_card", name="Loyalty Card", rarity=2, ability={"extra": {"Xmult": 4, "every": 5}, "loyalty_remaining": 1}),
    ]
    st_loy = _make_sim_shop_state(deck52, j_loy, hand_map, base_hands=4, base_discards=2)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_loy_c, _ = _run_sim(st_loy, j_loy, "Pair", 5000.0, 8)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_loy_p, _ = _run_sim(st_loy, j_loy, "Pair", 5000.0, 8)
    assert tr_loy_c == tr_loy_p, f"M4a Loyalty Card FC=1 vs FC=0 mismatch:\nC={tr_loy_c[:3]}\nP={tr_loy_p[:3]}"
    # Hand 2 (idx 1) triggers 4x Loyalty Card -> strictly much larger than Hand 1 (idx 0)
    assert sum(t[1] for t in tr_loy_c) > sum(t[0] for t in tr_loy_c) * 2.5

    # M4b: bl_water (discards=0) wb_now pre-init exact parity (FC=1 == FC=0)
    st_w = _make_sim_shop_state(deck52, [], _make_base_hands(random.Random(89)), base_hands=4, base_discards=2)
    for h in st_w.hands.values():
        h.level = 1
        h.played = 0
        h.played_this_round = 0
    boss_w = BlindInfo(key="bl_water", name="The Water", chips_needed=1000, mult=2.0, boss=True)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_w_c, _ = _run_sim(st_w, [], "Pair", 1000.0, 8, boss_blind=boss_w)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_w_p, _ = _run_sim(st_w, [], "Pair", 1000.0, 8, boss_blind=boss_w)
    assert tr_w_c == tr_w_p, f"M4b bl_water FC=1 vs FC=0 mismatch:\nC={tr_w_c[:3]}\nP={tr_w_p[:3]}"

    # M3a: The House + Burnt Joker fog-of-war exact parity in follow-up rollout (FC=1 == FC=0)
    st_hb = _make_sim_shop_state(deck52, [JokerCard(index=1, key="j_burnt", name="Burnt Joker", rarity=3, ability={})], hand_map, base_hands=3, base_discards=2)
    st_hb.state_name = "SELECTING_HAND"
    st_hb.hands_left = 3
    st_hb.discards_left = 2
    st_hb.discards_used = 0
    st_hb.blind = BlindInfo(key="bl_house", name="The House", chips_needed=5000, mult=2.0, boss=True)
    st_hb.hand = [copy.copy(c) for c in deck52[:8]]
    for c in st_hb.hand:
        c.hidden = True
    st_hb.remaining_deck = [copy.copy(c) for c in deck52[8:]]
    shuf_hb = _build_crn_shuffles(st_hb, 8, allow_fast_cap=False)
    opt_hb = fast_scoring_joker_order(st_hb)
    p_first = score_hand(st_hb, [st_hb.hand[0]], st_hb.hand[1:], opt_hb)
    p_tup = ((0,), [st_hb.hand[0]], [1], p_first)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_hb_c = _rollout_remaining_blind(st_hb, "play", p_tup, None, shuf_hb, "Pair", opt_hb, packed_shuffles=_pack_crn_shuffles(shuf_hb))
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_hb_p = _rollout_remaining_blind(st_hb, "play", p_tup, None, shuf_hb, "Pair", opt_hb)
    assert r_hb_c[0] == pytest.approx(r_hb_p[0], abs=1e-6), f"M3a House+Burnt FC=1 vs FC=0 mismatch: C={r_hb_c} P={r_hb_p}"

    # M3b & m3: Ante 8 Final Boss zeros dead_side on losing trajectory, while Ante 9 Endless keeps dead_side
    st_a8_loss = _make_sim_shop_state(deck52, [], hand_map, base_hands=2, base_discards=0)
    st_a8_loss.ante = 8
    st_a8_loss.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=100000, mult=6.0, boss=True)
    _, cl8, u8_pen = _score_terminal_trajectory(st_a8_loss, 50000.0, 0.0, 100000.0, 100000.0, 0, 0, 1.0, -10.0, 0.0, 0.0, [], set(), False, 25000.0, False)
    _, _, u8_zero = _score_terminal_trajectory(st_a8_loss, 50000.0, 0.0, 100000.0, 100000.0, 0, 0, 1.0, 0.0, 0.0, 0.0, [], set(), False, 25000.0, False)
    assert cl8 == 0.0 and u8_pen == pytest.approx(u8_zero)
    st_a9_loss = copy.copy(st_a8_loss)
    st_a9_loss.ante = 9
    _, _, u9_pen = _score_terminal_trajectory(st_a9_loss, 50000.0, 0.0, 100000.0, 100000.0, 0, 0, 1.0, -10.0, 0.0, 0.0, [], set(), False, 25000.0, False)
    assert u9_pen < u8_zero, "Ante 9 Endless Boss must retain dead_side penalty"

    # M3c: The Arm delevel penalty exact parity (FC=1 == FC=0)
    st_arm = _make_sim_shop_state(deck52, [JokerCard(index=1, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"})], hand_map, base_hands=3, base_discards=0)
    st_arm.ante = 5
    st_arm.state_name = "SELECTING_HAND"
    st_arm.hands_left = 3
    st_arm.discards_left = 0
    st_arm.blind = BlindInfo(key="bl_arm", name="The Arm", chips_needed=3000, mult=2.0, boss=True)
    st_arm.hand = [copy.copy(c) for c in deck52[:8]]
    st_arm.remaining_deck = [copy.copy(c) for c in deck52[8:]]
    shuf_arm = _build_crn_shuffles(st_arm, 8, allow_fast_cap=False)
    opt_arm = fast_scoring_joker_order(st_arm)
    pa_res = score_hand(st_arm, [st_arm.hand[0]], st_arm.hand[1:], opt_arm)
    pa_tup = ((0,), [st_arm.hand[0]], [1], pa_res)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_arm_c = _rollout_remaining_blind(st_arm, "play", pa_tup, None, shuf_arm, "Pair", opt_arm, packed_shuffles=_pack_crn_shuffles(shuf_arm))
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_arm_p = _rollout_remaining_blind(st_arm, "play", pa_tup, None, shuf_arm, "Pair", opt_arm)
    assert r_arm_c[0] == pytest.approx(r_arm_p[0], abs=1e-6), f"M3c The Arm FC=1 vs FC=0 mismatch: C={r_arm_c} P={r_arm_p}"

    # M4b residual: bl_water (discards=0) + Purple Seal deck must match FC=1 == FC=0 (pre-loop wb_now parity)
    deck_wp = [copy.copy(c) for c in deck52]
    for i in range(0, 52, 4):
        deck_wp[i].seal = "Purple"
    st_wp = _make_sim_shop_state(deck_wp, [], _make_base_hands(random.Random(90)), base_hands=4, base_discards=2)
    for h in st_wp.hands.values():
        h.level = 1
        h.played = 0
        h.played_this_round = 0
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_wp_c, _ = _run_sim(st_wp, [], "Pair", 5000.0, 12, boss_blind=boss_w)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_wp_p, _ = _run_sim(st_wp, [], "Pair", 5000.0, 12, boss_blind=boss_w)
    assert tr_wp_c == tr_wp_p, f"M4b bl_water+PurpleSeal FC=1 vs FC=0 mismatch:\nC={tr_wp_c[:3]}\nP={tr_wp_p[:3]}"

    # M4c residual: j_splash + j_even_steven + Glass cycle-padding card order exact parity (FC=1 == FC=0)
    # 2 Glass 9s + 6 distinct-rank Steel cards + plain even 2/4/6/8s at high Pair/HC Mult forces
    # best_play=[Glass 9(s)] (holding all Steels) + cycle-padding plain evens so Even Steven + Glass order is exercised.
    def _mc(idx: int, rk: str, s: str, enh: str = "none") -> PlayingCard:
        rid = RANK_TO_ID[rk]
        return PlayingCard(index=idx, sort_id=idx, rank=rk, rank_id=rid, suit=s, base_chips=RANK_BASE_CHIPS[rid], enhancement=enh)

    deck_sp = [
        _mc(1, "9", "Spades", "m_glass"),
        _mc(2, "9", "Hearts", "m_glass"),
        _mc(3, "Ace", "Spades", "m_steel"),
        _mc(4, "King", "Hearts", "m_steel"),
        _mc(5, "Queen", "Clubs", "m_steel"),
        _mc(6, "Jack", "Diamonds", "m_steel"),
        _mc(7, "10", "Spades", "m_steel"),
        _mc(8, "7", "Hearts", "m_steel"),
        _mc(9, "2", "Clubs"),
        _mc(10, "4", "Diamonds"),
        _mc(11, "6", "Spades"),
        _mc(12, "8", "Hearts"),
    ]
    hand_map_sp = copy.deepcopy(hand_map)
    hand_map_sp["Pair"] = HandInfo(name="Pair", visible=True, level=25, chips=370, mult=26, l_chips=15, l_mult=1, played=25)
    hand_map_sp["High Card"] = HandInfo(name="High Card", visible=True, level=25, chips=245, mult=25, l_chips=10, l_mult=1, played=25)
    j_sp = [
        JokerCard(index=1, key="j_splash", name="Splash", rarity=1, ability={}),
        JokerCard(index=2, key="j_even_steven", name="Even Steven", rarity=1, ability={"extra": 4}),
    ]
    st_sp = _make_sim_shop_state(deck_sp, j_sp, hand_map_sp, base_hands=4, base_discards=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_sp_c, _ = _run_sim(st_sp, j_sp, "Pair", 5000000.0, 12, discards_override=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_sp_p, _ = _run_sim(st_sp, j_sp, "Pair", 5000000.0, 12, discards_override=0)
    assert tr_sp_c == tr_sp_p, f"M4c Splash+EvenSteven+Glass FC=1 vs FC=0 mismatch:\nC={tr_sp_c[:3]}\nP={tr_sp_p[:3]}"


def test_wave2c_exact_rng_sampling_and_pillar_40pct_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 2C: exact discrete RNG variance on Lucky/Misprint/Bloodstone, deterministic bit-parity, and Pillar 40% + Wild flush_calc=False."""
    from balatro_ai.solver_v2.fast_sim import _run_sim, evaluate_combat

    hand_map = {
        "Flush Five": HandInfo(name="Flush Five", visible=False, level=1, chips=160, mult=16, l_chips=50, l_mult=3),
        "Flush House": HandInfo(name="Flush House", visible=False, level=1, chips=140, mult=14, l_chips=40, l_mult=4),
        "Five of a Kind": HandInfo(name="Five of a Kind", visible=False, level=1, chips=120, mult=12, l_chips=35, l_mult=3),
        "Straight Flush": HandInfo(name="Straight Flush", visible=True, level=1, chips=100, mult=8, l_chips=40, l_mult=4),
        "Four of a Kind": HandInfo(name="Four of a Kind", visible=True, level=1, chips=60, mult=7, l_chips=30, l_mult=3),
        "Full House": HandInfo(name="Full House", visible=True, level=1, chips=40, mult=4, l_chips=25, l_mult=2),
        "Flush": HandInfo(name="Flush", visible=True, level=1, chips=35, mult=4, l_chips=15, l_mult=2),
        "Straight": HandInfo(name="Straight", visible=True, level=1, chips=30, mult=4, l_chips=30, l_mult=3),
        "Three of a Kind": HandInfo(name="Three of a Kind", visible=True, level=1, chips=30, mult=3, l_chips=20, l_mult=2),
        "Two Pair": HandInfo(name="Two Pair", visible=True, level=1, chips=20, mult=2, l_chips=20, l_mult=1),
        "Pair": HandInfo(name="Pair", visible=True, level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=5),
        "High Card": HandInfo(name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1),
    }

    # 1. Lucky cards (G8DIAG_0019-style): real discrete RNG variance (q25 < mean) & bit-exact FC=1 == FC=0
    deck_lk = _make_standard_deck()
    for c in deck_lk:
        c.enhancement = "m_lucky"
    j_lk = [JokerCard(index=1, key="j_stencil", name="Joker Stencil", rarity=2, ability={"x_mult": 5})]
    st_lk = _make_sim_shop_state(deck_lk, j_lk, copy.deepcopy(hand_map), base_hands=4, base_discards=3)
    st_lk.blind_on_deck = "Big"
    st_lk.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 3200},
        "Big": {"state": "Select", "chips_needed": 6000},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 6400},
    }
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_lk_c, _ = _run_sim(st_lk, j_lk, "Pair", 6000.0, 64, discards_override=0)
    ev_lk_c = evaluate_combat(st_lk, n_samples=64)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_lk_p, _ = _run_sim(st_lk, j_lk, "Pair", 6000.0, 64, discards_override=0)
    ev_lk_p = evaluate_combat(st_lk, n_samples=64)
    assert tr_lk_c == tr_lk_p, f"Lucky RNG FC=1 vs FC=0 mismatch:\nC={tr_lk_c[:4]}\nP={tr_lk_p[:4]}"
    tots_lk = [sum(t) for t in tr_lk_c]
    assert min(tots_lk) < max(tots_lk), "Lucky deck must exhibit discrete RNG variance across trajectories"
    assert ev_lk_c.q25_next < ev_lk_c.mean_next * 0.85, f"Lucky q25 should sit well below mean: q25={ev_lk_c.q25_next}, mean={ev_lk_c.mean_next}"
    assert ev_lk_c.p_next == pytest.approx(ev_lk_p.p_next, abs=1e-9)

    # 2. Misprint (G8DIAG_0007-style): continuous U[0..23] mult variance & bit-exact FC=1 == FC=0
    j_mis = [JokerCard(index=1, key="j_misprint", name="Misprint", rarity=1, ability={"extra": {"min": 0, "max": 23}})]
    st_mis = _make_sim_shop_state(_make_standard_deck(), j_mis, copy.deepcopy(hand_map), base_hands=4, base_discards=3)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_mis_c, _ = _run_sim(st_mis, j_mis, "Pair", 3000.0, 64)
    ev_mis_c = evaluate_combat(st_mis, n_samples=64)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_mis_p, _ = _run_sim(st_mis, j_mis, "Pair", 3000.0, 64)
    ev_mis_p = evaluate_combat(st_mis, n_samples=64)
    assert tr_mis_c == tr_mis_p, f"Misprint RNG FC=1 vs FC=0 mismatch:\nC={tr_mis_c[:4]}\nP={tr_mis_p[:4]}"
    tots_mis = [sum(t) for t in tr_mis_c]
    assert min(tots_mis) < ev_mis_c.q25_next < ev_mis_c.mean_next < max(tots_mis)
    assert ev_mis_c.p_next == pytest.approx(ev_mis_p.p_next, abs=1e-9)

    # 3. Bloodstone on Hearts (with and without Oops! All 6s): exact discrete variance & FC=1 == FC=0
    h_ranks = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
    deck_h = [
        PlayingCard(
            index=i + 1, sort_id=i + 1, rank=h_ranks[i % 13], rank_id=RANK_TO_ID[h_ranks[i % 13]],
            suit="Hearts", base_chips=RANK_BASE_CHIPS[RANK_TO_ID[h_ranks[i % 13]]],
        )
        for i in range(26)
    ]
    j_bs = [JokerCard(index=1, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}})]
    hm_bs = copy.deepcopy(hand_map)
    hm_bs["Flush"] = HandInfo(name="Flush", visible=True, level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=10)
    st_bs = _make_sim_shop_state(deck_h, j_bs, hm_bs, base_hands=4, base_discards=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_bs_c, _ = _run_sim(st_bs, j_bs, "Flush", 12000.0, 64, discards_override=0)
    ev_bs_c = evaluate_combat(st_bs, n_samples=64)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_bs_p, _ = _run_sim(st_bs, j_bs, "Flush", 12000.0, 64, discards_override=0)
    assert tr_bs_c == tr_bs_p, f"Bloodstone RNG FC=1 vs FC=0 mismatch:\nC={tr_bs_c[:4]}\nP={tr_bs_p[:4]}"
    assert ev_bs_c.q25_next < ev_bs_c.mean_next * 0.90

    # Adding Oops! All 6s makes Bloodstone 2/2 = 100% deterministic in BOTH FC=1 and FC=0!
    j_bs_oops = j_bs + [JokerCard(index=2, key="j_oops", name="Oops! All 6s", rarity=2, ability={})]
    st_bs_oops = copy.copy(st_bs)
    st_bs_oops.jokers = j_bs_oops
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_bo_c, _ = _run_sim(st_bs_oops, j_bs_oops, "Flush", 12000.0, 16, discards_override=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_bo_p, _ = _run_sim(st_bs_oops, j_bs_oops, "Flush", 12000.0, 16, discards_override=0)
    assert tr_bo_c == tr_bo_p
    assert sum(sum(t) for t in tr_bo_c) > sum(sum(t) for t in tr_bs_c) * (16 / 64) * 1.5

    # 4. Pillar 40% pre-played fallback (i % 5 < 2) vs explicit played_this_ante parity (FC=1 == FC=0) + Wild Card flush_calc=False
    deck_pil = _make_standard_deck()
    j_pil = [JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, ability={"extra": 5})]
    st_pil = _make_sim_shop_state(deck_pil, j_pil, copy.deepcopy(hand_map), base_hands=4, base_discards=0)
    boss_pil = BlindInfo(key="bl_pillar", name="The Pillar", chips_needed=3000, mult=2.0, boss=True)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_pil_c, _ = _run_sim(st_pil, j_pil, "Pair", 3000.0, 16, boss_blind=boss_pil, discards_override=0)
    tr_cln_c, _ = _run_sim(st_pil, j_pil, "Pair", 3000.0, 16, boss_blind=None, discards_override=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_pil_p, _ = _run_sim(st_pil, j_pil, "Pair", 3000.0, 16, boss_blind=boss_pil, discards_override=0)
    assert tr_pil_c == tr_pil_p, f"Pillar 40% fallback FC=1 vs FC=0 mismatch:\nC={tr_pil_c[:3]}\nP={tr_pil_p[:3]}"
    # With 21/52 (40%) debuffed cards, Pillar mean drops cleanly vs clean deck
    assert sum(sum(t) for t in tr_pil_c) < sum(sum(t) for t in tr_cln_c) * 0.85

    # Explicit played_this_ante on only 4/52 cards must NOT trigger the 40% fallback in either FC=1 or FC=0
    deck_pil_pa = [copy.copy(c) for c in deck_pil]
    for idx_pa in range(4):
        deck_pil_pa[idx_pa].played_this_ante = True
    st_pil_pa = _make_sim_shop_state(deck_pil_pa, j_pil, copy.deepcopy(hand_map), base_hands=4, base_discards=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_pa_c, _ = _run_sim(st_pil_pa, j_pil, "Pair", 3000.0, 16, boss_blind=boss_pil, discards_override=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_pa_p, _ = _run_sim(st_pil_pa, j_pil, "Pair", 3000.0, 16, boss_blind=boss_pil, discards_override=0)
    assert tr_pa_c == tr_pa_p, f"Pillar explicit played_this_ante FC=1 vs FC=0 mismatch:\nC={tr_pa_c[:3]}\nP={tr_pa_p[:3]}"
    assert sum(sum(t) for t in tr_pa_c) > sum(sum(t) for t in tr_pil_c)

    # Wild card already debuff=True under bl_head stays debuffed with flush_calc=False in FC=1 & FC=0
    deck_wild = _make_standard_deck()
    for c in deck_wild:
        c.enhancement = "m_wild"
        c.debuff = True
    st_wild = _make_sim_shop_state(deck_wild, j_pil, copy.deepcopy(hand_map), base_hands=4, base_discards=0)
    boss_head = BlindInfo(key="bl_head", name="The Head", chips_needed=3000, mult=2.0, debuff={"suit": "Hearts"}, boss=True)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_w_c2, _ = _run_sim(st_wild, j_pil, "Pair", 3000.0, 8, boss_blind=boss_head, discards_override=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_w_p2, _ = _run_sim(st_wild, j_pil, "Pair", 3000.0, 8, boss_blind=boss_head, discards_override=0)
    assert tr_w_c2 == tr_w_p2


def test_wave2c_score_rng_crn_isolation_heart_and_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Major #2 regression: dedicated score_rng stream isolates stochastic score sampling from Crimson Heart / The Hook CRN (FC=1 == FC=0)."""
    from balatro_ai.solver_v2.fast_sim import _run_sim

    hand_map = {
        "Flush Five": HandInfo(name="Flush Five", visible=False, level=1, chips=160, mult=16, l_chips=50, l_mult=3),
        "Flush House": HandInfo(name="Flush House", visible=False, level=1, chips=140, mult=14, l_chips=40, l_mult=4),
        "Five of a Kind": HandInfo(name="Five of a Kind", visible=False, level=1, chips=120, mult=12, l_chips=35, l_mult=3),
        "Straight Flush": HandInfo(name="Straight Flush", visible=True, level=1, chips=100, mult=8, l_chips=40, l_mult=4),
        "Four of a Kind": HandInfo(name="Four of a Kind", visible=True, level=1, chips=60, mult=7, l_chips=30, l_mult=3),
        "Full House": HandInfo(name="Full House", visible=True, level=1, chips=40, mult=4, l_chips=25, l_mult=2),
        "Flush": HandInfo(name="Flush", visible=True, level=1, chips=35, mult=4, l_chips=15, l_mult=2),
        "Straight": HandInfo(name="Straight", visible=True, level=1, chips=30, mult=4, l_chips=30, l_mult=3),
        "Three of a Kind": HandInfo(name="Three of a Kind", visible=True, level=1, chips=30, mult=3, l_chips=20, l_mult=2),
        "Two Pair": HandInfo(name="Two Pair", visible=True, level=1, chips=20, mult=2, l_chips=20, l_mult=1),
        "Pair": HandInfo(name="Pair", visible=True, level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=25),
        "High Card": HandInfo(name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1),
    }
    deck52 = _make_standard_deck()
    # Compare deterministic j_joker(+0m) vs stochastic j_misprint(U[0..1]m) alongside a 3x Cavendish + 2x Duo:
    # Since Misprint adds at most +1m to Pair Lv10 (11m -> <=1.091x), ANY Crimson Heart victim desync
    # (debuffing 3x Cavendish vs 1x Joker) or Hook discard desync causes immediate >1.5x per-hand divergence!
    j_det = [
        JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=2, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2, "type": "Pair"}),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 0, "type": "Pair"}),
        JokerCard(index=4, key="j_joker", name="Joker", rarity=1, ability={"mult": 0}),
    ]
    j_sto = [
        JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=2, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2, "type": "Pair"}),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 0, "type": "Pair"}),
        JokerCard(index=4, key="j_misprint", name="Misprint", rarity=1, ability={"extra": {"min": 0, "max": 1}}),
    ]
    st_det = _make_sim_shop_state(deck52, j_det, copy.deepcopy(hand_map), base_hands=4, base_discards=0)
    st_sto = _make_sim_shop_state(deck52, j_sto, copy.deepcopy(hand_map), base_hands=4, base_discards=0)

    for bkey, bname in (("bl_final_heart", "Crimson Heart"), ("bl_hook", "The Hook")):
        boss = BlindInfo(key=bkey, name=bname, chips_needed=200000, mult=2.0, boss=True)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        tr_det_c, _ = _run_sim(st_det, j_det, "Pair", 200000.0, 24, boss_blind=boss, discards_override=0)
        tr_sto_c, _ = _run_sim(st_sto, j_sto, "Pair", 200000.0, 24, boss_blind=boss, discards_override=0)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        tr_det_p, _ = _run_sim(st_det, j_det, "Pair", 200000.0, 24, boss_blind=boss, discards_override=0)
        tr_sto_p, _ = _run_sim(st_sto, j_sto, "Pair", 200000.0, 24, boss_blind=boss, discards_override=0)

        assert tr_det_c == tr_det_p, f"{bkey} det FC=1 vs FC=0 mismatch"
        assert tr_sto_c == tr_sto_p, f"{bkey} sto FC=1 vs FC=0 mismatch:\nC={tr_sto_c[:3]}\nP={tr_sto_p[:3]}"
        # Every hand in every trajectory must stay strictly CRN-synchronized (identical Heart victim & Hook discards!)
        for s_i, (td, ts) in enumerate(zip(tr_det_c, tr_sto_c)):
            for h_i, (sd, ss) in enumerate(zip(td, ts)):
                assert sd <= ss + 1e-6 and ss <= sd * 1.25 + 100.0, (
                    f"{bkey} CRN desync at sample={s_i} hand={h_i}: det={sd} vs misprint(0..1)={ss}"
                )
        # Confirm stochastic sampling actually fired (not deterministic fallback)
        assert any(abs(ss - sd) > 1.0 for td, ts in zip(tr_det_c, tr_sto_c) for sd, ss in zip(td, ts))


def test_wave3a_d0_3suit_flush_cycle_and_scoring_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-3A Item 1: dL=0 3-suit Flush-cycle 5-card dump & scoring ordering with bit-exact FC=1 == FC=0 parity."""
    from balatro_ai.solver.hand_candidates import _fast_best_play_on_sim_hand, _screen_candidate_plays
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver.joker_order import fast_scoring_joker_order

    def _card_exact(idx: int, rank: str, suit: str) -> PlayingCard:
        rid = RANK_TO_ID[rank]
        return PlayingCard(index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit, base_chips=RANK_BASE_CHIPS[rid])

    def _fresh_hands() -> Dict[str, HandInfo]:
        hm = _make_base_hands(random.Random(301))
        for h in hm.values():
            h.level = 1
            h.played = 0
            h.played_this_round = 0
        hm["Flush"] = HandInfo(name="Flush", visible=True, level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=20)
        hm["Straight Flush"] = HandInfo(name="Straight Flush", visible=True, level=5, chips=260, mult=24, l_chips=40, l_mult=4, played=10)
        return hm

    deck52 = _make_standard_deck()

    # 1. Direct _eval_rollout_best_play ordering:
    #    (a) 3-suit + 5-dump (2300) > 3-suit + 2-card Pair (1940) > breaking 3-suit (<= max_imm_sc)
    #    tested for primary_hand="Flush", "Straight Flush", and j_tribe with primary_hand="Pair"
    hand_3h_pair = [
        _card_exact(1, "Ace", "Hearts"),
        _card_exact(2, "King", "Hearts"),
        _card_exact(3, "9", "Hearts"),
        _card_exact(4, "2", "Spades"),
        _card_exact(5, "2", "Clubs"),
        _card_exact(6, "4", "Diamonds"),
        _card_exact(7, "6", "Spades"),
        _card_exact(8, "8", "Clubs"),
    ]
    rem_3h = [c for c in deck52 if not any(c.rank == h.rank and c.suit == h.suit for h in hand_3h_pair)]
    for prim_h, j_list in (
        ("Flush", [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})]),
        ("Straight Flush", [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})]),
        ("Pair", [JokerCard(index=1, key="j_tribe", name="The Tribe", rarity=3, ability={"Xmult": 2, "type": "Flush"})]),
    ):
        st1 = _make_sim_shop_state(deck52, j_list, _fresh_hands(), base_hands=3, base_discards=0)
        st1.ante = 5
        st1.state_name = "SELECTING_HAND"
        st1.hands_left = 3
        st1.discards_left = 0
        st1.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=20000, mult=1.5, boss=False)
        st1.hand = list(hand_3h_pair)
        st1.remaining_deck = list(rem_3h)
        p_best, h_kept, _ = _fast_best_play_on_sim_hand(st1, st1.hand, j_list, 20000.0, prim_h)
        assert len(p_best) == 5, f"{prim_h}/{[j.key for j in j_list]} must pick 5-card off-suit dump over 2-card Pair, got {[(c.rank, c.suit) for c in p_best]}"
        assert all(c.suit != "Hearts" for c in p_best), f"must not break 3 Hearts, played {[(c.rank, c.suit) for c in p_best]}"
        assert sum(1 for c in h_kept if c.suit == "Hearts") == 3

        # Step-0 _screen_candidate_plays must also expose the 5-card off-suit dump keeping 3 Hearts
        scr1 = _screen_candidate_plays(st1, 20000.0, prim_h)
        assert any(p[0] == (3, 4, 5, 6, 7) for p in scr1), (
            f"Step-0 _screen_candidate_plays missing 5-card off-suit dump (3,4,5,6,7) for {prim_h}/{[j.key for j in j_list]}"
        )

    #    (b) 4-suit + 4-dump (2580) > 3-suit + 5-dump (2300) when non-Ancient
    hand_4s_3h = [
        _card_exact(1, "Ace", "Spades"),
        _card_exact(2, "Queen", "Spades"),
        _card_exact(3, "9", "Spades"),
        _card_exact(4, "5", "Spades"),
        _card_exact(5, "King", "Hearts"),
        _card_exact(6, "10", "Hearts"),
        _card_exact(7, "4", "Hearts"),
        _card_exact(8, "2", "Clubs"),
    ]
    rem_4s3h = [c for c in deck52 if not any(c.rank == h.rank and c.suit == h.suit for h in hand_4s_3h)]
    st_4v3 = _make_sim_shop_state(deck52, [], _fresh_hands(), base_hands=3, base_discards=0)
    st_4v3.ante = 5
    st_4v3.state_name = "SELECTING_HAND"
    st_4v3.hands_left = 3
    st_4v3.discards_left = 0
    st_4v3.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=20000, mult=1.5, boss=False)
    st_4v3.hand = list(hand_4s_3h)
    st_4v3.remaining_deck = list(rem_4s3h)
    # Also set targets["ancient_suit"] = "Hearts" WITHOUT owning j_ancient -> must NOT boost Hearts!
    st_4v3.targets = {"ancient_suit": "Hearts"}
    p_4v3, h_4v3, _ = _fast_best_play_on_sim_hand(st_4v3, st_4v3.hand, [], 20000.0, "Flush")
    assert len(p_4v3) == 4 and all(c.suit != "Spades" for c in p_4v3), (
        f"Non-Ancient 4-Spades+4-dump must beat 3-Hearts+5-dump even when targets['ancient_suit']=='Hearts' without j_ancient; played {[(c.rank, c.suit) for c in p_4v3]}"
    )
    assert sum(1 for c in h_4v3 if c.suit == "Spades") == 4

    #    (c) Ancient 3-Hearts + 5-dump (2900) > non-Ancient 4-Spades + 4-dump (2580)
    j_anc = [JokerCard(index=1, key="j_ancient", name="Ancient Joker", rarity=2, ability={"extra": 1.5})]
    st_anc = copy.copy(st_4v3)
    st_anc.jokers = j_anc
    p_anc, h_anc, _ = _fast_best_play_on_sim_hand(st_anc, st_anc.hand, j_anc, 20000.0, "Flush")
    assert len(p_anc) == 5 and all(c.suit != "Hearts" for c in p_anc), (
        f"Ancient 3-Hearts+5-dump (2900) must beat non-Ancient 4-Spades+4-dump (2580); played {[(c.rank, c.suit) for c in p_anc]}"
    )
    assert sum(1 for c in h_anc if c.suit == "Hearts") == 3

    # 2. Exact FC=1 == FC=0 rollout parity across all 5 configurations (Flush, Straight Flush, j_tribe, j_ancient, unowned ancient_suit guard)
    parity_configs = [
        ("flush_3h", "Flush", [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})], {}, hand_3h_pair, rem_3h),
        ("sflush_3h", "Straight Flush", [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})], {}, hand_3h_pair, rem_3h),
        ("tribe_pair", "Pair", [JokerCard(index=1, key="j_tribe", name="The Tribe", rarity=3, ability={"Xmult": 2, "type": "Flush"})], {}, hand_3h_pair, rem_3h),
        ("anc_3h_vs_4s", "Flush", j_anc, {"ancient_suit": "Hearts"}, hand_4s_3h, rem_4s3h),
        ("no_anc_guard", "Pair", [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})], {"ancient_suit": "Hearts"}, hand_4s_3h, rem_4s3h),
    ]
    for label, prim_h, j_list, tgt, h_cards, r_deck in parity_configs:
        st_p = _make_sim_shop_state(deck52, j_list, _fresh_hands(), base_hands=4, base_discards=0)
        st_p.ante = 5
        st_p.state_name = "SELECTING_HAND"
        st_p.hands_left = 4
        st_p.discards_left = 0
        st_p.targets = dict(tgt)
        st_p.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=20000, mult=1.5, boss=False)
        st_p.hand = [copy.copy(c) for c in h_cards]
        st_p.remaining_deck = [copy.copy(c) for c in r_deck]
        shufs = _build_crn_shuffles(st_p, 16, allow_fast_cap=False)
        opt_j = fast_scoring_joker_order(st_p)
        # First play is a dummy 1-card play so follow-up hands 2..4 exercise _eval_rollout_best_play / _eval_rollout_best_play_c
        p0_res = score_hand(st_p, [st_p.hand[7]], st_p.hand[:7], opt_j)
        p0_tup = ((7,), [st_p.hand[7]], [j.index for j in opt_j], p0_res)

        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        r_c = _rollout_remaining_blind(st_p, "play", p0_tup, None, shufs, prim_h, opt_j, packed_shuffles=_pack_crn_shuffles(shufs))
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        r_p = _rollout_remaining_blind(st_p, "play", p0_tup, None, shufs, prim_h, opt_j)
        assert r_c[0] == pytest.approx(r_p[0], abs=1e-6), f"{label} util FC=1 vs FC=0 mismatch: C={r_c} P={r_p}"
        assert r_c[1] == pytest.approx(r_p[1], abs=1e-6), f"{label} clear_p FC=1 vs FC=0 mismatch: C={r_c} P={r_p}"
        assert r_c[2] == pytest.approx(r_p[2], abs=1e-6), f"{label} mean_added FC=1 vs FC=0 mismatch: C={r_c} P={r_p}"


def test_wave4a_vampire_preserves_chariot_steel_and_zeros_justice_glass() -> None:
    """Wave-4A Fix 1: j_vampire only drains played Glass (c_justice), never held-in-hand Steel (c_chariot)."""
    from balatro_ai.solver_v2.fast_sim import _consumable_boost_factors

    hm = _make_base_hands(random.Random(401))
    hm["Pair"] = HandInfo(name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12)
    deck52 = _make_standard_deck()
    vamp = JokerCard(index=1, key="j_vampire", name="Vampire", rarity=2, ability={"extra": 0.1, "x_mult": 2.0})
    mime = JokerCard(index=2, key="j_mime", name="Mime", rarity=2, ability={})
    c_just = ConsumableCard(index=1, sort_id=101, key="c_justice", set="Tarot", name="Justice")
    c_char = ConsumableCard(index=2, sort_id=102, key="c_chariot", set="Tarot", name="The Chariot")

    # Vampire + BOTH Justice & Chariot -> Justice zeroed, Chariot preserved
    st_both = _make_sim_shop_state(deck52, [vamp, mime], copy.deepcopy(hm))
    st_both.consumables = [c_just, c_char]
    n_j, jf, n_c, cf = _consumable_boost_factors(st_both, st_both.jokers, "Pair")
    assert n_j == 0 and jf == 1.0, f"j_vampire must zero c_justice Glass boost, got ({n_j}, {jf})"
    assert n_c == 1 and cf > 1.5, f"j_vampire must preserve c_chariot Steel+Mime boost, got ({n_c}, {cf})"

    # Vampire + Justice only -> both zeroed
    st_jonly = copy.copy(st_both)
    st_jonly.consumables = [c_just]
    assert _consumable_boost_factors(st_jonly, st_jonly.jokers, "Pair") == (0, 1.0, 0, 1.0)

    # Debuffed Vampire + BOTH -> both Justice & Chariot active
    vamp_deb = copy.copy(vamp)
    vamp_deb.debuff = True
    n_j2, jf2, n_c2, cf2 = _consumable_boost_factors(st_both, [vamp_deb, mime], "Pair")
    assert n_j2 == 1 and jf2 > 1.25 and n_c2 == 1 and cf2 > 1.5


def test_wave4a_amber_acorn_signature_partition_and_hand2_recovery_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-4A Fix 2: Amber Acorn shuffles ONLY within public-metadata equivalence classes on Hand 1 and restores optimal order + dynamic copiers on Hands 2+, bit-exact FC=1 == FC=0."""
    from balatro_ai.solver_v2.fast_sim import _run_sim, evaluate_combat

    def _fresh_hands() -> Dict[str, HandInfo]:
        hm = _make_base_hands(random.Random(402))
        for h in hm.values():
            h.level = 1
            h.played = 0
            h.played_this_round = 0
        hm["Pair"] = HandInfo(name="Pair", visible=True, level=12, chips=175, mult=13, l_chips=15, l_mult=1, played=30)
        hm["High Card"] = HandInfo(name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=0)
        return hm

    deck52 = _make_standard_deck()
    boss_acorn = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=400000, mult=2.0, boss=True)

    # 1. All-5 public-metadata fields (edition, sell_cost, eternal, perishable, rental) + dynamic Card Sharp + Blueprint/Brainstorm
    j_mixed = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 40}),
        JokerCard(index=2, key="j_jolly", name="Jolly", rarity=1, sell_cost=2, eternal=True, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_sly", name="Sly", rarity=1, sell_cost=2, perishable=True, perish_tally=4, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=4, rental=True, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=4, edition="foil", ability={"extra": {"Xmult": 3}}),
        JokerCard(index=6, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, ability={}),
        JokerCard(index=7, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5, ability={}),
    ]
    # 2. All-identical public signatures (tests full Hand 1 shuffle within single equivalence class + Hand 2+ restoration!)
    j_same_sig = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, sell_cost=3, ability={"mult": 60}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=3, ability={}),
    ]
    # 3. All-unique public signatures (0 shuffling on Hand 1!)
    j_unique = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 60}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=4, edition="holo", ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, ability={}),
    ]

    for label, j_cfg in (("mixed_5meta", j_mixed), ("same_sig", j_same_sig), ("all_unique", j_unique)):
        st_ac = _make_sim_shop_state(deck52, j_cfg, _fresh_hands(), base_hands=4, base_discards=2)
        st_ac.ante = 8
        st_ac.blind_on_deck = "Boss"
        st_ac.blind_choices = {
            "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": 200000},
            "Big": {"key": "bl_big", "name": "Big Blind", "state": "Defeated", "chips_needed": 300000},
            "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 400000},
        }
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        tr_c, ha_c = _run_sim(st_ac, j_cfg, "Pair", 400000.0, 24, boss_blind=boss_acorn)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        tr_p, ha_p = _run_sim(st_ac, j_cfg, "Pair", 400000.0, 24, boss_blind=boss_acorn)
        assert ha_c == ha_p == 4
        assert tr_c == tr_p, f"{label} Amber Acorn FC=1 vs FC=0 mismatch:\nC={tr_c[:3]}\nP={tr_p[:3]}"

    # 4. Blueprint+xMult board calibrated so optimal 4-hand board clears 400k (>0.85), whereas full-blind shuffle fails
    j_bp_x = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 50}),
        JokerCard(index=2, key="j_sly", name="Sly", rarity=1, sell_cost=2, ability={"t_chips": 120, "type": "Pair"}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=4, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, ability={}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2, "type": "Pair"}),
    ]
    st_bp = _make_sim_shop_state(deck52, j_bp_x, _fresh_hands(), base_hands=4, base_discards=2)
    st_bp.ante = 8
    st_bp.blind_on_deck = "Boss"
    st_bp.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": 200000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Defeated", "chips_needed": 300000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 400000},
    }
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    cs_c = evaluate_combat(st_bp, n_samples=24)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    cs_p = evaluate_combat(st_bp, n_samples=24)
    assert cs_c.p_boss == pytest.approx(cs_p.p_boss, abs=1e-9), f"p_boss FC=1 ({cs_c.p_boss}) != FC=0 ({cs_p.p_boss})"
    assert cs_c.p_boss > 0.85, f"Blueprint+xMult board on Amber Acorn must rate >0.85 after signature-partition + Hand 2+ recovery, got {cs_c.p_boss:.3f}"
    # Verify Hand 2+ recovery strictly raises Hands 2..4 scores on all-same-signature board too
    st_rec = _make_sim_shop_state(deck52, j_same_sig, _fresh_hands(), base_hands=4, base_discards=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_rec, _ = _run_sim(st_rec, j_same_sig, "Pair", 400000.0, 24, boss_blind=boss_acorn, discards_override=0)
    h1_mean = sum(t[0] for t in tr_rec) / len(tr_rec)
    h2_mean = sum(t[1] for t in tr_rec) / len(tr_rec)
    assert h2_mean > h1_mean * 1.5, f"Hands 2+ must recover optimal Blueprint+CardSharp order over Hand 1 shuffle (h1={h1_mean:.0f}, h2={h2_mean:.0f})"


def test_wave5a_obelisk_bellman_and_steel_retention_fast_core_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-5A Track A: Bit-exact FC=1 == FC=0 parity for Obelisk Bellman continuation (step0 + followup + A8 boss) and Held-Steel/Mime + The Mark."""
    import math

    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.tests.conftest import base_state

    def _c(idx: int, rank: str, suit: str, *, enh: str = "none", hidden: bool = False) -> PlayingCard:
        rmap = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14}
        cmap = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "Jack": 10, "Queen": 10, "King": 10, "Ace": 11}
        if hidden:
            return PlayingCard(index=idx, sort_id=idx, rank=None, rank_id=0, suit=None, base_chips=0, hidden=True)
        return PlayingCard(index=idx, sort_id=idx, rank=rank, rank_id=rmap[rank], suit=suit, base_chips=cmap[rank], enhancement=enh)

    def _make_base_combat_state(*, ante: int, boss_key: str, boss_name: str, boss: bool, chips_needed: int, hl: int, dl: int) -> GameState:
        st = base_state(deck="b_yellow", ante=ante, money=14, stake=8)
        st.round = ante * 3
        st.hand_size = 8
        st.hands_left = hl
        st.discards_left = dl
        st.base_hands = 4
        st.base_discards = 2
        st.chips = 0
        st.blind = BlindInfo(key=boss_key, name=boss_name, chips_needed=chips_needed, mult=2.0 if boss else 1.0, boss=boss)
        return st

    # 1. Obelisk Bellman continuation parity (G8BLD_0025 A6 The Fish 3.80x: step0 reset, followup multi-hand, and A8 Boss exemption)
    st_ob = _make_base_combat_state(ante=6, boss_key="bl_fish", boss_name="The Fish", boss=True, chips_needed=90000, hl=4, dl=2)
    st_ob.hands["Pair"] = HandInfo(name="Pair", visible=True, level=12, chips=175, mult=13, l_chips=15, l_mult=1, played=22)
    st_ob.hands["High Card"] = HandInfo(name="High Card", visible=True, level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=8)
    st_ob.hands["Two Pair"] = HandInfo(name="Two Pair", visible=True, level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=5)
    st_ob.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4, ability={"extra": {"chip_mod": 250}}),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 20.0}),
        JokerCard(index=3, key="j_obelisk", name="Obelisk", rarity=3, sell_cost=4, ability={"x_mult": 3.8, "extra": 0.2}),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=5, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=4, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_ob.hand = [
        _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"), _c(3, "10", "Clubs"), _c(4, "9", "Diamonds"),
        _c(5, "8", "Spades"), _c(6, "6", "Hearts"), _c(7, "4", "Clubs"), _c(8, "2", "Diamonds"),
    ]
    st_ob.full_deck = _make_standard_deck()
    st_ob.remaining_deck = [c for c in st_ob.full_deck if not any(c.rank == h.rank and c.suit == h.suit for h in st_ob.hand)]

    shufs_ob = _build_crn_shuffles(st_ob, 12)
    pack_ob = _pack_crn_shuffles(shufs_ob)
    res_ob_pair = score_hand(st_ob, st_ob.hand[:2], st_ob.hand[2:], st_ob.jokers)
    res_ob_hc = score_hand(st_ob, [st_ob.hand[0]], st_ob.hand[1:], st_ob.jokers)

    for lbl, act, pt, di in (
        ("ob_step0_reset_lethal", "play", ((0, 1), st_ob.hand[:2], None, res_ob_pair), None),
        ("ob_nonreset_multihand", "play", ((0,), [st_ob.hand[0]], None, res_ob_hc), None),
        ("ob_discard_followup", "discard", None, (4, 5, 6, 7)),
    ):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        r_c = _rollout_remaining_blind(st_ob, act, pt, di, shufs_ob, "High Card", st_ob.jokers, packed_shuffles=pack_ob)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        r_p = _rollout_remaining_blind(st_ob, act, pt, di, shufs_ob, "High Card", st_ob.jokers, packed_shuffles=None)
        for k_i in range(5):
            assert r_c[k_i] == pytest.approx(r_p[k_i], abs=1e-9), f"{lbl}[{k_i}] FC=1 ({r_c[k_i]}) != FC=0 ({r_p[k_i]})"

    # Follow-up Obelisk reset inside multi-hand trajectory (start with High Card -> follow-up must reset on final hand to survive!)
    st_ob_fu = _make_base_combat_state(ante=6, boss_key="bl_big", boss_name="Big Blind", boss=False, chips_needed=165000, hl=2, dl=0)
    st_ob_fu.hands = dict(st_ob.hands)
    st_ob_fu.jokers = list(st_ob.jokers)
    st_ob_fu.hand = list(st_ob.hand)
    st_ob_fu.full_deck = list(st_ob.full_deck)
    # Use singleton non-matching deck so Hand 2 cannot draw a non-resetting Two Pair/Trips/Flush and MUST take resetting lethal Pair
    st_ob_fu.remaining_deck = [_c(30 + i, r, s) for i, (r, s) in enumerate([
        ("3", "Spades"), ("5", "Hearts"), ("7", "Clubs"), ("Jack", "Diamonds"), ("Queen", "Spades"),
    ])]
    shufs_fu = _build_crn_shuffles(st_ob_fu, 12)
    pack_fu = _pack_crn_shuffles(shufs_fu)
    res_fu_hc = score_hand(st_ob_fu, [st_ob_fu.hand[2]], [c for i, c in enumerate(st_ob_fu.hand) if i != 2], st_ob_fu.jokers)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    fu_c = _rollout_remaining_blind(st_ob_fu, "play", ((2,), [st_ob_fu.hand[2]], None, res_fu_hc), None, shufs_fu, "High Card", st_ob_fu.jokers, packed_shuffles=pack_fu)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    fu_p = _rollout_remaining_blind(st_ob_fu, "play", ((2,), [st_ob_fu.hand[2]], None, res_fu_hc), None, shufs_fu, "High Card", st_ob_fu.jokers, packed_shuffles=None)
    for k_i in range(5):
        assert fu_c[k_i] == pytest.approx(fu_p[k_i], abs=1e-9), f"ob_followup_reset[{k_i}] FC=1 ({fu_c[k_i]}) != FC=0 ({fu_p[k_i]})"
    # On A6 Big Blind (ob_horizon=1.0), after step0 High Card grows Obelisk 3.8->4.0, follow-up resetting lethal yields cont_mult = 1 / (1 + 0.35 * ln(4.0) * 1.0)
    assert fu_c[1] == pytest.approx(1.0 / (1.0 + 0.35 * math.log(4.0) * 1.0), abs=1e-9)

    # 2. Held-Steel + Mime + Blueprint + The Mark parity (G8BLD_0003, both dL=1 and dL=0)
    st_st = _make_base_combat_state(ante=6, boss_key="bl_mark", boss_name="The Mark", boss=True, chips_needed=70000, hl=3, dl=1)
    st_st.hands["Pair"] = HandInfo(name="Pair", visible=True, level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=24)
    st_st.hands["High Card"] = HandInfo(name="High Card", visible=True, level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=4)
    st_st.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2, ability={"extra": 2}),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 24.0}),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, ability={}),
        JokerCard(index=4, key="j_mime", name="Mime", rarity=2, sell_cost=3, ability={}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_st.hand = [
        _c(1, "Ace", "Spades", enh="m_steel"),
        _c(2, "Ace", "Hearts", enh="m_steel"),
        _c(3, "9", "Clubs"),
        _c(4, "7", "Diamonds"),
        _c(5, "5", "Spades"),
        _c(6, "2", "Hearts"),
        _c(7, "", "", hidden=True),
        _c(8, "", "", hidden=True),
    ]
    st_st.remaining_deck = [
        _c(20 + i, r, s)
        for i, (r, s) in enumerate([
            ("9", "Hearts"), ("9", "Spades"), ("9", "Diamonds"),
            ("7", "Spades"), ("7", "Hearts"), ("7", "Clubs"),
            ("5", "Hearts"), ("5", "Diamonds"), ("5", "Clubs"),
            ("10", "Spades"), ("10", "Hearts"), ("10", "Clubs"),
            ("8", "Spades"), ("8", "Hearts"), ("8", "Diamonds"), ("8", "Clubs"),
            ("6", "Spades"), ("6", "Hearts"), ("6", "Diamonds"), ("6", "Clubs"),
        ])
    ]
    st_st.full_deck = list(st_st.hand[:6]) + [
        _c(90, "Jack", "Spades"), _c(91, "Queen", "Hearts"),
        _c(92, "King", "Clubs"), _c(93, "Jack", "Diamonds"),
    ] + list(st_st.remaining_deck)

    shufs_st = _build_crn_shuffles(st_st, 12)
    pack_st = _pack_crn_shuffles(shufs_st)
    res_st_pair = score_hand(st_st, st_st.hand[:2], st_st.hand[2:], st_st.jokers)
    res_st_cyc = score_hand(st_st, st_st.hand[2:6], st_st.hand[:2] + st_st.hand[6:], st_st.jokers)

    for lbl, act, pt, di in (
        ("steel_mark_disc", "discard", None, (3, 4, 5, 6, 7)),
        ("steel_mark_burn_pair", "play", ((0, 1), st_st.hand[:2], None, res_st_pair), None),
        ("steel_mark_hold_cycle", "play", ((2, 3, 4, 5), st_st.hand[2:6], None, res_st_cyc), None),
    ):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        r_c = _rollout_remaining_blind(st_st, act, pt, di, shufs_st, "Pair", st_st.jokers, packed_shuffles=pack_st)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        r_p = _rollout_remaining_blind(st_st, act, pt, di, shufs_st, "Pair", st_st.jokers, packed_shuffles=None)
        for k_i in range(5):
            assert r_c[k_i] == pytest.approx(r_p[k_i], abs=1e-9), f"{lbl}[{k_i}] FC=1 ({r_c[k_i]}) != FC=0 ({r_p[k_i]})"

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    d_st_c = solve_hand(st_st)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    d_st_p = solve_hand(st_st)
    assert (d_st_c.action, d_st_c.card_indices, d_st_c.hand_name) == (d_st_p.action, d_st_p.card_indices, d_st_p.hand_name)
    assert d_st_c.action == "discard" and 1 not in d_st_c.card_indices and 2 not in d_st_c.card_indices

    # 3. Wave-5A P2 Bug 1a/1b parity: dL=0 Steel Pair + Clean Pair 5-card cycle padding AND near-lethal (>=0.65 remaining) at hL=2
    st_cln = _make_base_combat_state(ante=6, boss_key="bl_small", boss_name="Small Blind", boss=False, chips_needed=80000, hl=4, dl=0)
    st_cln.hands["Pair"] = HandInfo(name="Pair", visible=True, level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=24)
    st_cln.hands["High Card"] = HandInfo(name="High Card", visible=True, level=6, chips=55, mult=6, l_chips=10, l_mult=1, played=8)
    st_cln.jokers = [
        JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1, sell_cost=2, ability={}),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 24.0}),
        JokerCard(index=3, key="j_mime", name="Mime", rarity=2, sell_cost=3, ability={}),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_cln.hand = [
        _c(1, "Ace", "Spades", enh="m_steel"),
        _c(2, "Ace", "Hearts", enh="m_steel"),
        _c(3, "9", "Clubs"),
        _c(4, "9", "Diamonds"),
        _c(5, "7", "Spades"),
        _c(6, "5", "Hearts"),
        _c(7, "2", "Clubs"),
        _c(8, "10", "Diamonds"),
    ]
    st_cln.remaining_deck = list(st_st.remaining_deck)
    st_cln.full_deck = list(st_cln.hand) + list(st_cln.remaining_deck)
    for lbl_cln, target_c, hl_c in (
        ("steel_clean_pair_cand5_h4", 80000, 4),
        ("steel_near_lethal_h3", 30000, 3),
    ):
        st_cln.blind.chips_needed = target_c
        st_cln.hands_left = hl_c
        shufs_cln = _build_crn_shuffles(st_cln, 12)
        pack_cln = _pack_crn_shuffles(shufs_cln)
        res_cln_hc = score_hand(st_cln, [st_cln.hand[7]], [c for i, c in enumerate(st_cln.hand) if i != 7], st_cln.jokers)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        rc_cln = _rollout_remaining_blind(st_cln, "play", ((7,), [st_cln.hand[7]], None, res_cln_hc), None, shufs_cln, "Pair", st_cln.jokers, packed_shuffles=pack_cln)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        rp_cln = _rollout_remaining_blind(st_cln, "play", ((7,), [st_cln.hand[7]], None, res_cln_hc), None, shufs_cln, "Pair", st_cln.jokers, packed_shuffles=None)
        for k_i in range(5):
            assert rc_cln[k_i] == pytest.approx(rp_cln[k_i], abs=1e-9), f"{lbl_cln}[{k_i}] FC=1 ({rc_cln[k_i]}) != FC=0 ({rp_cln[k_i]})"


def test_track_l2_live_parity_and_combat_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track L2 regressions:
    1) Stale driver_tally/steel_tally/stone_tally overridden by live state.full_deck (empty full_deck fallback preserved)
    2) Live j_turtle_bean ability={"h_size": 0, "extra": {"h_size": 5}} hand-size parity
    3) j_splash 6-tier card ranking parity (G8VAL_0014: Glass/Poly, Holo/Foil/Enh/Red, Steel/Gold/Blue)
    4) Debuffed face cards on j_ride_the_bus / j_photograph (ignore_debuff=False)
    5) j_blackboard + j_seeing_double trips + red dump pb_variants parity
    6) Crimson Heart dynamic has_sd_fd in followup discard & j_selzer empty/None extra -> 10 hands
    """
    from balatro_ai.engine._fast_core import fast_score_hand, fast_simulate_blind_trajectories
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.tests.conftest import base_state

    def _c(
        idx: int,
        rank: str,
        suit: str,
        *,
        enh: str = "none",
        ed: Optional[str] = None,
        seal: Optional[str] = None,
        debuff: bool = False,
        bonus: int = 0,
    ) -> PlayingCard:
        rid = RANK_TO_ID[rank]
        return PlayingCard(
            index=idx,
            sort_id=idx,
            rank=rank,
            rank_id=rid,
            suit=suit,
            base_chips=RANK_BASE_CHIPS[rid],
            bonus_chips=bonus,
            enhancement=enh,
            edition=ed,
            seal=seal,
            debuff=debuff,
        )

    # ------------------------------------------------------------------
    # 1. Stale driver_tally / steel_tally / stone_tally vs full_deck
    # ------------------------------------------------------------------
    st_t = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_t.full_deck = _make_standard_deck()
    # Mutate full_deck hypothetically (like c_chariot / c_empress / c_tower): 3 steel, 2 stone, 12 mult = 17 enhanced
    for i in range(3):
        st_t.full_deck[i].enhancement = "m_steel"
    for i in range(3, 5):
        st_t.full_deck[i].enhancement = "m_stone"
    for i in range(5, 17):
        st_t.full_deck[i].enhancement = "m_mult"
    j_dl_stale = JokerCard(index=1, key="j_drivers_license", name="Driver's License", rarity=3, sell_cost=4, ability={"extra": 3, "driver_tally": 15})
    j_st_stale = JokerCard(index=2, key="j_steel_joker", name="Steel Joker", rarity=2, sell_cost=3, ability={"extra": 0.2, "steel_tally": 0, "x_mult": 1.0})
    j_sn_stale = JokerCard(index=3, key="j_stone", name="Stone Joker", rarity=2, sell_cost=3, ability={"extra": 25, "stone_tally": 0})
    st_t.jokers = [j_sn_stale, j_st_stale, j_dl_stale]
    played_t = [_c(1, "Ace", "Spades")]

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    res_t_py = score_hand(st_t, played_t, [], st_t.jokers)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    res_t_c = fast_score_hand(st_t, played_t, [], st_t.jokers)
    assert res_t_py == res_t_c
    # High Card Lv1 (5c, 1m) + Ace (11c) + Stone (2*25=50c) = 66c; Mult = 1 * 1.6 (3 steel) * 3.0 (17 enh) = 4.8 -> floor(66 * 4.8) = 316
    assert res_t_c.min_score == 316

    # Reverse stale direction: full_deck has 0 enhanced cards while stale ab claims 16 / 4 / 3
    st_t_zero = copy.deepcopy(st_t)
    for c_z in st_t_zero.full_deck:
        c_z.enhancement = "none"
    st_t_zero.jokers = [
        JokerCard(index=1, key="j_stone", name="Stone Joker", rarity=2, sell_cost=3, ability={"extra": 25, "stone_tally": 3}),
        JokerCard(index=2, key="j_steel_joker", name="Steel Joker", rarity=2, sell_cost=3, ability={"extra": 0.2, "steel_tally": 4, "x_mult": 1.8}),
        JokerCard(index=3, key="j_drivers_license", name="Driver's License", rarity=3, sell_cost=4, ability={"extra": 3, "driver_tally": 16}),
    ]
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    res_z_py = score_hand(st_t_zero, played_t, [], st_t_zero.jokers)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    res_z_c = fast_score_hand(st_t_zero, played_t, [], st_t_zero.jokers)
    assert res_z_py == res_z_c
    # Must ignore stale ability tallies -> (5 + 11) * 1 = 16
    assert res_z_c.min_score == 16

    # Empty full_deck fallback must still read ability tallies identically in Python & Cython
    st_t_empty = copy.deepcopy(st_t_zero)
    st_t_empty.full_deck = []
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    res_e_py = score_hand(st_t_empty, played_t, [], st_t_empty.jokers)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    res_e_c = fast_score_hand(st_t_empty, played_t, [], st_t_empty.jokers)
    assert res_e_py == res_e_c
    # (5 + 11 + 75) * (1 * 1.8 * 3.0) = 91 * 5.4 = 491.4 -> 491
    assert res_e_c.min_score == 491

    # Combat sim Blueprint + stale Driver's License (15 in ability, 17 in full_deck): Blueprint must copy 3x DL identically
    st_dl_sim = copy.deepcopy(st_t)
    st_dl_sim.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, ability={}),
        JokerCard(index=2, key="j_drivers_license", name="Driver's License", rarity=3, sell_cost=4, ability={"extra": 3, "driver_tally": 15}),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 4}),
    ]
    tr_stale, _ = fast_simulate_blind_trajectories(st_dl_sim, st_dl_sim.jokers, "Pair", 2000.0, 8)
    st_dl_fresh = copy.deepcopy(st_dl_sim)
    st_dl_fresh.jokers[1].ability["driver_tally"] = 17
    tr_fresh, _ = fast_simulate_blind_trajectories(st_dl_fresh, st_dl_fresh.jokers, "Pair", 2000.0, 8)
    assert tr_stale == tr_fresh

    # ------------------------------------------------------------------
    # 2. Live j_turtle_bean ability={"h_size": 0, "extra": {"h_size": 5}}
    # ------------------------------------------------------------------
    st_tb_live = base_state(deck="b_yellow", ante=3, money=10, stake=8)
    st_tb_live.full_deck = _make_standard_deck()
    st_tb_live.hand_size = 13  # base 8 + Turtle Bean +5
    st_tb_live.jokers = [
        JokerCard(index=1, key="j_turtle_bean", name="Turtle Bean", rarity=2, sell_cost=3, ability={"h_size": 0, "extra": {"h_size": 5, "h_mod": 1}}),
        JokerCard(index=2, key="j_baron", name="Baron", rarity=3, sell_cost=4, ability={"extra": 1.5}),
    ]
    st_tb_clean = copy.deepcopy(st_tb_live)
    st_tb_clean.jokers[0].ability = {"extra": {"h_size": 5, "h_mod": 1}}
    st_tb_empty = copy.deepcopy(st_tb_live)
    st_tb_empty.jokers[0].ability = {}

    tr_tb_live, _ = fast_simulate_blind_trajectories(st_tb_live, st_tb_live.jokers, "High Card", 5000.0, 12)
    tr_tb_clean, _ = fast_simulate_blind_trajectories(st_tb_clean, st_tb_clean.jokers, "High Card", 5000.0, 12)
    tr_tb_empty, _ = fast_simulate_blind_trajectories(st_tb_empty, st_tb_empty.jokers, "High Card", 5000.0, 12)
    assert tr_tb_live == tr_tb_clean
    assert tr_tb_live == tr_tb_empty

    # Verify live Turtle Bean scores strictly higher than a dummy 8-card hand (proves hand_size wasn't penalized by -5!)
    st_tb_no = copy.deepcopy(st_tb_live)
    st_tb_no.hand_size = 8
    st_tb_no.jokers[0] = JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=2, ability={"extra": 3})
    tr_tb_no, _ = fast_simulate_blind_trajectories(st_tb_no, st_tb_no.jokers, "High Card", 5000.0, 12)
    assert sum(sum(t) for t in tr_tb_live) > sum(sum(t) for t in tr_tb_no)

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    ev_tb_live_c = evaluate_combat(st_tb_live, n_samples=16)
    ev_tb_clean_c = evaluate_combat(st_tb_clean, n_samples=16)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    ev_tb_live_p = evaluate_combat(st_tb_live, n_samples=16)
    assert ev_tb_live_c.mean_next == pytest.approx(ev_tb_clean_c.mean_next, abs=1e-9)
    assert ev_tb_live_c.p_next == pytest.approx(ev_tb_clean_c.p_next, abs=1e-9)
    assert ev_tb_live_c.mean_next == pytest.approx(ev_tb_live_p.mean_next, rel=0.15)

    # Verify other hand-size jokers (j_juggler, j_troubadour, j_stuntman, j_merry_andy) remain unaffected
    for hs_key, hs_delta in (("j_juggler", 1), ("j_troubadour", 2), ("j_stuntman", -2), ("j_merry_andy", -1)):
        st_hs = base_state(deck="b_yellow", ante=2, money=10, stake=8)
        st_hs.full_deck = _make_standard_deck()
        st_hs.hand_size = 8 + hs_delta
        st_hs.jokers = [JokerCard(index=1, key=hs_key, name=hs_key, rarity=2, sell_cost=3, ability={})]
        tr_hs, _ = fast_simulate_blind_trajectories(st_hs, st_hs.jokers, "Pair", 1500.0, 6)
        assert len(tr_hs) == 6 and all(t[-1] > 0 for t in tr_hs)

    # ------------------------------------------------------------------
    # 3. j_splash 6-tier card ranking parity (G8VAL_0014)
    # ------------------------------------------------------------------
    st_sp = base_state(deck="b_yellow", ante=5, money=12, stake=8)
    st_sp.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=60000, mult=1.5, boss=False)
    st_sp.hand_size = 8
    st_sp.hands_left = 2
    st_sp.discards_left = 0
    st_sp.jokers = [
        JokerCard(index=1, key="j_splash", name="Splash", rarity=1, sell_cost=2, ability={}),
        JokerCard(index=2, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=2, ability={"mult": 18.0, "extra": 1}),
    ]
    st_sp.hand = [
        _c(1, "Ace", "Spades", enh="m_steel"),
        _c(2, "King", "Hearts", enh="m_gold"),
        _c(3, "Ace", "Diamonds", seal="Blue"),
        _c(4, "2", "Clubs", enh="m_glass"),
        _c(5, "3", "Hearts", ed="polychrome"),
        _c(6, "4", "Spades", ed="holo"),
        _c(7, "5", "Diamonds", seal="Red"),
        _c(8, "9", "Clubs"),
    ]
    st_sp.remaining_deck = [
        _c(20, "6", "Hearts", enh="m_mult"),
        _c(21, "7", "Spades", ed="foil"),
        _c(22, "8", "Clubs", enh="m_bonus"),
        _c(23, "10", "Diamonds", enh="m_lucky"),
        _c(24, "Queen", "Spades", debuff=True),
        _c(25, "Ace", "Clubs", debuff=True),
    ]
    st_sp.full_deck = list(st_sp.hand) + list(st_sp.remaining_deck)
    shufs_sp = _build_crn_shuffles(st_sp, 10)
    pack_sp = _pack_crn_shuffles(shufs_sp)
    res_sp0 = score_hand(st_sp, [st_sp.hand[7]], st_sp.hand[:7], st_sp.jokers)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_sp_c = _rollout_remaining_blind(st_sp, "play", ((7,), [st_sp.hand[7]], None, res_sp0), None, shufs_sp, "High Card", st_sp.jokers, packed_shuffles=pack_sp)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_sp_p = _rollout_remaining_blind(st_sp, "play", ((7,), [st_sp.hand[7]], None, res_sp0), None, shufs_sp, "High Card", st_sp.jokers, packed_shuffles=None)
    for k_i in range(5):
        assert r_sp_c[k_i] == pytest.approx(r_sp_p[k_i], abs=1e-9), f"splash_6tier[{k_i}] FC=1 ({r_sp_c[k_i]}) != FC=0 ({r_sp_p[k_i]})"

    # ------------------------------------------------------------------
    # 4. Debuffed face cards on j_ride_the_bus / j_photograph (ignore_debuff=False)
    # ------------------------------------------------------------------
    st_df = base_state(deck="b_yellow", ante=5, money=12, stake=8)
    st_df.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=45000, mult=2.0, boss=True)
    st_df.hand_size = 8
    st_df.hands_left = 2
    st_df.discards_left = 0
    st_df.hands["Flush"] = HandInfo(name="Flush", visible=True, level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=8)
    st_df.jokers = [
        JokerCard(index=1, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=2, ability={"mult": 22.0, "extra": 1}),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, ability={"extra": 2}),
        JokerCard(index=3, key="j_splash", name="Splash", rarity=1, sell_cost=2, ability={}),
    ]
    st_df.hand = [
        _c(1, "King", "Spades", debuff=True),
        _c(2, "Queen", "Spades", debuff=True),
        _c(3, "Jack", "Spades", debuff=True),
        _c(4, "10", "Spades"),
        _c(5, "9", "Spades"),
        _c(6, "King", "Hearts", debuff=True),
        _c(7, "4", "Clubs"),
        _c(8, "2", "Diamonds"),
    ]
    st_df.remaining_deck = [
        _c(20, "8", "Spades"),
        _c(21, "7", "Spades"),
        _c(22, "Queen", "Hearts", debuff=True),
        _c(23, "Jack", "Clubs", debuff=True),
        _c(24, "6", "Spades"),
        _c(25, "3", "Spades"),
    ]
    st_df.full_deck = list(st_df.hand) + list(st_df.remaining_deck)
    shufs_df = _build_crn_shuffles(st_df, 10)
    pack_df = _pack_crn_shuffles(shufs_df)
    res_df0 = score_hand(st_df, [st_df.hand[7]], st_df.hand[:7], st_df.jokers)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_df_c = _rollout_remaining_blind(st_df, "play", ((7,), [st_df.hand[7]], None, res_df0), None, shufs_df, "Flush", st_df.jokers, packed_shuffles=pack_df)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_df_p = _rollout_remaining_blind(st_df, "play", ((7,), [st_df.hand[7]], None, res_df0), None, shufs_df, "Flush", st_df.jokers, packed_shuffles=None)
    for k_i in range(5):
        assert r_df_c[k_i] == pytest.approx(r_df_p[k_i], abs=1e-9), f"debuff_face[{k_i}] FC=1 ({r_df_c[k_i]}) != FC=0 ({r_df_p[k_i]})"

    # ------------------------------------------------------------------
    # 5. j_blackboard + j_seeing_double Trips + Red Dump pb_variants parity
    # ------------------------------------------------------------------
    st_bb = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_bb.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=80000, mult=1.5, boss=False)
    st_bb.hand_size = 8
    st_bb.hands_left = 2
    st_bb.discards_left = 0
    st_bb.hands["Pair"] = HandInfo(name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=12)
    st_bb.jokers = [
        JokerCard(index=1, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=2, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 16.0}),
    ]
    st_bb.hand = [
        _c(1, "Ace", "Clubs"),
        _c(2, "Ace", "Hearts"),
        _c(3, "Ace", "Diamonds"),
        _c(4, "9", "Hearts"),
        _c(5, "7", "Diamonds"),
        _c(6, "5", "Spades"),
        _c(7, "4", "Clubs"),
        _c(8, "2", "Hearts"),
    ]
    st_bb.remaining_deck = [
        _c(20, "King", "Spades"),
        _c(21, "Queen", "Clubs"),
        _c(22, "10", "Spades"),
        _c(23, "8", "Clubs"),
        _c(24, "6", "Hearts"),
        _c(25, "3", "Diamonds"),
    ]
    st_bb.full_deck = list(st_bb.hand) + list(st_bb.remaining_deck)
    shufs_bb = _build_crn_shuffles(st_bb, 10)
    pack_bb = _pack_crn_shuffles(shufs_bb)
    res_bb0 = score_hand(st_bb, [st_bb.hand[7]], st_bb.hand[:7], st_bb.jokers)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_bb_c = _rollout_remaining_blind(st_bb, "play", ((7,), [st_bb.hand[7]], None, res_bb0), None, shufs_bb, "Pair", st_bb.jokers, packed_shuffles=pack_bb)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_bb_p = _rollout_remaining_blind(st_bb, "play", ((7,), [st_bb.hand[7]], None, res_bb0), None, shufs_bb, "Pair", st_bb.jokers, packed_shuffles=None)
    for k_i in range(5):
        assert r_bb_c[k_i] == pytest.approx(r_bb_p[k_i], abs=1e-9), f"bb_sd_trips[{k_i}] FC=1 ({r_bb_c[k_i]}) != FC=0 ({r_bb_p[k_i]})"

    # ------------------------------------------------------------------
    # 6a. Crimson Heart dynamic has_sd_fd in followup discard
    # ------------------------------------------------------------------
    for sd_debuff_init in (True, False):
        st_ch = base_state(deck="b_yellow", ante=8, money=12, stake=8)
        st_ch.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=180000, mult=2.0, boss=True)
        st_ch.hand_size = 8
        st_ch.hands_left = 3
        st_ch.discards_left = 2
        st_ch.hands["Pair"] = HandInfo(name="Pair", visible=True, level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=18)
        st_ch.jokers = [
            JokerCard(index=1, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, debuff=sd_debuff_init, ability={"extra": 2}),
            JokerCard(index=2, key="j_joker", name="Joker", rarity=1, sell_cost=2, debuff=(not sd_debuff_init), ability={"mult": 20}),
            JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=4, ability={"extra": {"Xmult": 3.0}}),
        ]
        # No paired Club; one high live Club (Ace Clubs) so Seeing Double Club protection toggles dynamically on Crimson Heart
        st_ch.hand = [
            _c(1, "Ace", "Clubs"),
            _c(2, "King", "Hearts"),
            _c(3, "Queen", "Diamonds"),
            _c(4, "10", "Spades"),
            _c(5, "8", "Hearts"),
            _c(6, "6", "Diamonds"),
            _c(7, "4", "Spades"),
            _c(8, "2", "Hearts"),
        ]
        st_ch.remaining_deck = [
            _c(20 + i, r, s)
            for i, (r, s) in enumerate([
                ("Ace", "Spades"), ("King", "Clubs"), ("Queen", "Spades"), ("Jack", "Hearts"),
                ("9", "Diamonds"), ("7", "Spades"), ("5", "Hearts"), ("3", "Diamonds"),
                ("10", "Hearts"), ("8", "Spades"), ("6", "Spades"), ("4", "Hearts"),
            ])
        ]
        st_ch.full_deck = list(st_ch.hand) + list(st_ch.remaining_deck)
        shufs_ch = _build_crn_shuffles(st_ch, 12)
        pack_ch = _pack_crn_shuffles(shufs_ch)
        res_ch0 = score_hand(st_ch, [st_ch.hand[7]], st_ch.hand[:7], st_ch.jokers)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        r_ch_c = _rollout_remaining_blind(st_ch, "play", ((7,), [st_ch.hand[7]], None, res_ch0), None, shufs_ch, "Pair", st_ch.jokers, packed_shuffles=pack_ch)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        r_ch_p = _rollout_remaining_blind(st_ch, "play", ((7,), [st_ch.hand[7]], None, res_ch0), None, shufs_ch, "Pair", st_ch.jokers, packed_shuffles=None)
        for k_i in range(5):
            assert r_ch_c[k_i] == pytest.approx(r_ch_p[k_i], abs=1e-9), (
                f"crimson_has_sd_fd(init_deb={sd_debuff_init})[{k_i}] FC=1 ({r_ch_c[k_i]}) != FC=0 ({r_ch_p[k_i]})"
            )

    # ------------------------------------------------------------------
    # 6b. j_selzer empty / None extra defaults to 10 hands (not 1!)
    # ------------------------------------------------------------------
    for sz_ab in ({}, {"extra": None}):
        st_sz = base_state(deck="b_yellow", ante=5, money=10, stake=8)
        st_sz.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=90000, mult=1.5, boss=False)
        st_sz.hand_size = 8
        st_sz.hands_left = 3
        st_sz.discards_left = 0
        st_sz.jokers = [
            JokerCard(index=1, key="j_selzer", name="Seltzer", rarity=2, sell_cost=3, ability=dict(sz_ab)),
            JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, ability={"extra": 2}),
            JokerCard(index=3, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 10}),
        ]
        st_sz.hand = [
            _c(1, "King", "Spades"), _c(2, "King", "Hearts"), _c(3, "Queen", "Clubs"), _c(4, "Queen", "Diamonds"),
            _c(5, "Jack", "Spades"), _c(6, "Jack", "Hearts"), _c(7, "9", "Clubs"), _c(8, "2", "Diamonds"),
        ]
        st_sz.remaining_deck = [
            _c(20, "King", "Clubs"), _c(21, "Queen", "Spades"), _c(22, "Jack", "Diamonds"),
            _c(23, "Ace", "Spades"), _c(24, "10", "Hearts"), _c(25, "8", "Clubs"),
        ]
        st_sz.full_deck = list(st_sz.hand) + list(st_sz.remaining_deck)
        shufs_sz = _build_crn_shuffles(st_sz, 10)
        pack_sz = _pack_crn_shuffles(shufs_sz)
        res_sz0 = score_hand(st_sz, [st_sz.hand[7]], st_sz.hand[:7], st_sz.jokers)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        r_sz_c = _rollout_remaining_blind(st_sz, "play", ((7,), [st_sz.hand[7]], None, res_sz0), None, shufs_sz, "Pair", st_sz.jokers, packed_shuffles=pack_sz)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        r_sz_p = _rollout_remaining_blind(st_sz, "play", ((7,), [st_sz.hand[7]], None, res_sz0), None, shufs_sz, "Pair", st_sz.jokers, packed_shuffles=None)
        for k_i in range(5):
            assert r_sz_c[k_i] == pytest.approx(r_sz_p[k_i], abs=1e-9), f"selzer({sz_ab})[{k_i}] FC=1 ({r_sz_c[k_i]}) != FC=0 ({r_sz_p[k_i]})"

        # Also check trajectory simulator: empty/None extra == explicit extra=10 and strictly > extra=1
        tr_sz_def, _ = fast_simulate_blind_trajectories(st_sz, st_sz.jokers, "Pair", 90000.0, 8)
        st_sz10 = copy.deepcopy(st_sz)
        st_sz10.jokers[0].ability = {"extra": 10}
        tr_sz_10, _ = fast_simulate_blind_trajectories(st_sz10, st_sz10.jokers, "Pair", 90000.0, 8)
        st_sz1 = copy.deepcopy(st_sz)
        st_sz1.jokers[0].ability = {"extra": 1}
        tr_sz_1, _ = fast_simulate_blind_trajectories(st_sz1, st_sz1.jokers, "Pair", 90000.0, 8)
        assert tr_sz_def == tr_sz_10
        assert sum(sum(t) for t in tr_sz_def) > sum(sum(t) for t in tr_sz_1)


def test_w1b_track1_and_track2_fast_core_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bit-exact FC=1 == FC=0 (abs=1e-9) differential parity for W1-B Track #1 and Track #2:
    1) Multi-Blue Seal + Crystal Ball + Mime + Blueprint (+ perishable tally=1 Mime) + Red Seal Gold + primary vs off-hand finish
    2) Follow-up discard Purple Seal + j_mail + Blueprint (c_slots_rem=0/1/2, live vs debuffed card, Crimson Heart debuffing j_mail)
    3) The Hook n_held==2 deterministic Purple Seal + j_mail drop
    4) RTB follow-up reset (+30m -> +31m) continuous Bellman parity
    5) The Eye follow-up debuffed cycle smart sort parity
    6) The Mouth locked 3oak / Straight / Pair followup discard & debuffed cycle parity
    7) The Fish follow-up 2-hidden + 6-visible padding to 5 parity
    """
    import math

    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver.joker_order import fast_scoring_joker_order
    from balatro_ai.tests.conftest import base_state

    def _c(
        idx: int,
        rank: str,
        suit: str,
        *,
        enh: str = "none",
        seal: Optional[str] = None,
        debuff: bool = False,
        hidden: bool = False,
    ) -> PlayingCard:
        if hidden:
            return PlayingCard(index=idx, sort_id=idx, rank=None, rank_id=0, suit=None, base_chips=0, hidden=True)
        rid = RANK_TO_ID[rank]
        return PlayingCard(
            index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit,
            base_chips=RANK_BASE_CHIPS[rid], enhancement=enh, seal=seal, debuff=debuff,
        )

    def _assert_parity(label: str, st: GameState, act: str, pt: Any, di: Any, prim: str, n_shuf: int = 10) -> Tuple[float, float, float, float, float]:
        shufs = _build_crn_shuffles(st, n_shuf)
        pack = _pack_crn_shuffles(shufs)
        opt_j = fast_scoring_joker_order(st)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        rc = _rollout_remaining_blind(st, act, pt, di, shufs, prim, opt_j, packed_shuffles=pack)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        rp = _rollout_remaining_blind(st, act, pt, di, shufs, prim, opt_j, packed_shuffles=None)
        for k_i in range(5):
            assert rc[k_i] == pytest.approx(rp[k_i], abs=1e-9), f"{label}[{k_i}] FC=1 ({rc[k_i]}) != FC=0 ({rp[k_i]})"
        return rc

    # 1. Multi-Blue Seal + Crystal Ball (3 slots) + Mime + Blueprint + Red Seal Gold + Perishable tally=1 Mime
    for perish_mime, finish_prim in ((False, True), (False, False), (True, True)):
        st_m = base_state(deck="b_yellow", ante=5, money=15, stake=8)
        st_m.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=180, mult=1.5, boss=False)
        st_m.hand_size = 8
        st_m.hands_left = 3
        st_m.discards_left = 1
        st_m.consumable_slots = 3
        st_m.jokers = [
            JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
            JokerCard(index=2, key="j_mime", name="Mime", rarity=2, perishable=perish_mime, perish_tally=1 if perish_mime else None),
            JokerCard(index=3, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        ]
        st_m.hand = [
            _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"),
            _c(3, "9", "Clubs", seal="Blue"), _c(4, "8", "Diamonds", seal="Blue", enh="m_gold"),
            _c(5, "7", "Spades", enh="m_gold", seal="Red"), _c(6, "4", "Clubs", seal="Blue", debuff=True),
            _c(7, "3", "Hearts"), _c(8, "2", "Diamonds"),
        ]
        st_m.remaining_deck = [_c(20 + i, r, s) for i, (r, s) in enumerate([
            ("King", "Spades"), ("Queen", "Hearts"), ("Jack", "Clubs"), ("10", "Diamonds"),
        ])]
        st_m.full_deck = list(st_m.hand) + list(st_m.remaining_deck)
        opt_m = fast_scoring_joker_order(st_m)
        r0_m = score_hand(st_m, st_m.hand[:2], st_m.hand[2:], opt_m)
        prim_m = "Pair" if finish_prim else "Flush"
        _assert_parity(f"track1_mime_perish{perish_mime}_prim{finish_prim}", st_m, "play", ((0, 1), st_m.hand[:2], None, r0_m), None, prim_m)

    # 2. Follow-up discard Purple Seal + j_mail + Blueprint (c_slots_rem=0/1/2 + Crimson Heart debuffing j_mail)
    for cs_held, is_ch in ((0, False), (1, False), (2, False), (0, True)):
        st_pm = base_state(deck="b_yellow", ante=5, money=10, stake=8)
        st_pm.blind = BlindInfo(
            key="bl_final_heart" if is_ch else "bl_big",
            name="Crimson Heart" if is_ch else "Big Blind",
            chips_needed=4000, mult=2.0 if is_ch else 1.5, boss=is_ch,
        )
        st_pm.hand_size = 8
        st_pm.hands_left = 3
        st_pm.discards_left = 2
        st_pm.consumable_slots = 2
        st_pm.consumables = [ConsumableCard(index=i + 1, key="c_mercury", set="Planet", name="Mercury") for i in range(cs_held)]
        st_pm.targets = {"mail_rank": "7"}
        st_pm.jokers = [
            JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
            JokerCard(index=2, key="j_mail", name="Mail-In Rebate", rarity=1, debuff=is_ch),
            JokerCard(index=3, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 16, "type": "Pair"}),
            JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
        ]
        st_pm.hand = [
            _c(1, "7", "Spades", seal="Purple"), _c(2, "7", "Hearts", seal="Purple"),
            _c(3, "7", "Clubs", debuff=True), _c(4, "5", "Diamonds"),
            _c(5, "4", "Spades"), _c(6, "3", "Hearts"), _c(7, "2", "Clubs"), _c(8, "9", "Diamonds"),
        ]
        st_pm.remaining_deck = [_c(20 + i, r, s) for i, (r, s) in enumerate([
            ("Ace", "Spades"), ("Ace", "Hearts"), ("King", "Clubs"), ("King", "Diamonds"),
            ("Queen", "Spades"), ("Queen", "Hearts"), ("Jack", "Clubs"), ("Jack", "Diamonds"),
            ("10", "Spades"), ("10", "Hearts"), ("8", "Clubs"), ("6", "Diamonds"),
        ])]
        st_pm.full_deck = list(st_pm.hand) + list(st_pm.remaining_deck)
        opt_pm = fast_scoring_joker_order(st_pm)
        r0_pm = score_hand(st_pm, [st_pm.hand[7]], st_pm.hand[:7], opt_pm)
        _assert_parity(f"track1_fu_purple_mail_cs{cs_held}_ch{is_ch}", st_pm, "play", ((7,), [st_pm.hand[7]], None, r0_pm), None, "Pair")

    # 3. The Hook deterministic n_held == 2 drop holding Purple Seal + j_mail target
    st_hk = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_hk.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=600, mult=2.0, boss=True)
    st_hk.hand_size = 7
    st_hk.hands_left = 2
    st_hk.discards_left = 0
    st_hk.consumable_slots = 2
    st_hk.targets = {"mail_rank": "8"}
    st_hk.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_mail", name="Mail-In Rebate", rarity=1),
        JokerCard(index=3, key="j_bull", name="Bull", rarity=2),
        JokerCard(index=4, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 10, "type": "Pair"}),
    ]
    st_hk.hand = [
        _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"),
        _c(3, "5", "Clubs"), _c(4, "4", "Diamonds"), _c(5, "2", "Spades"),
        _c(6, "8", "Hearts", seal="Purple"), _c(7, "8", "Clubs"),
    ]
    st_hk.remaining_deck = [_c(20 + i, r, s) for i, (r, s) in enumerate([
        ("King", "Spades"), ("King", "Hearts"), ("Queen", "Clubs"), ("Queen", "Diamonds"),
        ("Jack", "Spades"), ("Jack", "Hearts"), ("10", "Clubs"),
    ])]
    st_hk.full_deck = list(st_hk.hand) + list(st_hk.remaining_deck)
    opt_hk = fast_scoring_joker_order(st_hk)
    r0_hk = score_hand(st_hk, st_hk.hand[:5], st_hk.hand[5:], opt_hk)
    _assert_parity("track1_hook_nheld2_purple_mail", st_hk, "play", ((0, 1, 2, 3, 4), st_hk.hand[:5], None, r0_hk), None, "Pair", n_shuf=8)

    # 4. RTB follow-up reset parity (H=2 D=0: step0 non-face play grows +30m -> +31m, hand 2 MUST reset using 31.0!)
    st_rtb_fu = base_state(deck="b_yellow", ante=5, money=15, stake=8)
    st_rtb_fu.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=1, mult=1.5, boss=False)
    st_rtb_fu.hand_size = 7
    st_rtb_fu.hands_left = 2
    st_rtb_fu.discards_left = 0
    st_rtb_fu.hands["Pair"] = HandInfo(name="Pair", visible=True, level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=20)
    st_rtb_fu.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, ability={"extra": {"chip_mod": 250}}),
        JokerCard(index=2, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 30.0}),
        JokerCard(index=3, key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2}),
        JokerCard(index=4, key="j_hanging_chad", name="Hanging Chad", rarity=1),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_rtb_fu.hand = [
        _c(1, "King", "Spades"), _c(2, "King", "Hearts"),
        _c(3, "Ace", "Clubs"), _c(4, "10", "Diamonds"), _c(5, "7", "Spades"),
        _c(6, "4", "Hearts"), _c(7, "2", "Clubs"),
    ]
    st_rtb_fu.remaining_deck = [_c(20, "9", "Spades")]
    st_rtb_fu.full_deck = list(st_rtb_fu.hand) + list(st_rtb_fu.remaining_deck)
    r_hc0 = score_hand(st_rtb_fu, [st_rtb_fu.hand[6]], st_rtb_fu.hand[:6], st_rtb_fu.jokers)
    r_kp_after = score_hand(st_rtb_fu, st_rtb_fu.hand[:2], st_rtb_fu.hand[2:], st_rtb_fu.jokers)
    st_rtb_fu.blind.chips_needed = int(r_hc0.min_score + r_kp_after.min_score * 0.85)
    r_rtb_fu = _assert_parity("track2_rtb_followup_reset", st_rtb_fu, "play", ((6,), [st_rtb_fu.hand[6]], None, r_hc0), None, "Pair")
    assert r_rtb_fu[1] == pytest.approx(1.0 / (1.0 + 0.08 * math.log1p(31.0 / 8.0) * 1.0), abs=1e-9)
    # Sub-threshold RTB (+14m -> +15m < 18.0) must NOT apply cont_mult and must keep exact FC=1 == FC=0 parity
    st_rtb_sub = copy.deepcopy(st_rtb_fu)
    st_rtb_sub.jokers[1].ability["mult"] = 14.0
    r_hc0_sub = score_hand(st_rtb_sub, [st_rtb_sub.hand[6]], st_rtb_sub.hand[:6], st_rtb_sub.jokers)
    r_kp_sub = score_hand(st_rtb_sub, st_rtb_sub.hand[:2], st_rtb_sub.hand[2:], st_rtb_sub.jokers)
    st_rtb_sub.blind.chips_needed = int(r_hc0_sub.min_score + r_kp_sub.min_score * 0.85)
    r_rtb_fu_sub = _assert_parity("track2_rtb_followup_sub18", st_rtb_sub, "play", ((6,), [st_rtb_sub.hand[6]], None, r_hc0_sub), None, "Pair")
    assert r_rtb_fu_sub[1] == pytest.approx(1.0, abs=1e-9)

    # 5. The Eye follow-up debuffed cycle smart sort parity (Blue/Steel + unplayed Pair outs preserved)
    st_eye = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_eye.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=20000, mult=2.0, boss=True)
    st_eye.hand_size = 8
    st_eye.hands_left = 3
    st_eye.discards_left = 0
    for hn in ("High Card", "Pair", "Two Pair"):
        st_eye.hands[hn].played_this_round = 1
    st_eye.jokers = [
        JokerCard(index=1, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 10, "type": "Pair"}),
        JokerCard(index=2, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_eye.hand = [
        _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"),
        _c(3, "King", "Clubs", enh="m_steel"), _c(4, "Queen", "Diamonds", seal="Blue"),
        _c(5, "9", "Hearts"), _c(6, "7", "Hearts"), _c(7, "4", "Hearts"), _c(8, "2", "Clubs"),
    ]
    st_eye.remaining_deck = [_c(20 + i, r, s) for i, (r, s) in enumerate([
        ("Ace", "Clubs"), ("10", "Hearts"), ("8", "Hearts"), ("6", "Hearts"),
        ("5", "Spades"), ("3", "Diamonds"), ("Jack", "Spades"), ("9", "Clubs"),
    ])]
    st_eye.full_deck = list(st_eye.hand) + list(st_eye.remaining_deck)
    r0_eye = score_hand(st_eye, [st_eye.hand[7]], st_eye.hand[:7], st_eye.jokers)
    _assert_parity("track2_eye_debuffed_cycle", st_eye, "play", ((7,), [st_eye.hand[7]], None, r0_eye), None, "Pair")

    # 6. The Mouth locked to 3oak (D=0) & locked to Straight (over Blackboard) & locked to Pair (Ante<=2)
    for m_oh, m_dl, m_ante, m_bb in (("Three of a Kind", 0, 5, False), ("Straight", 2, 4, True), ("Pair", 2, 2, False)):
        st_mth = base_state(deck="b_yellow", ante=m_ante, money=10, stake=8)
        st_mth.blind = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=15000, mult=2.0, boss=True, only_hand=m_oh)
        st_mth.hand_size = 8
        st_mth.hands_left = 3
        st_mth.discards_left = m_dl
        st_mth.jokers = [JokerCard(index=1, key="j_blackboard", name="Blackboard", rarity=2)] if m_bb else []
        st_mth.hand = [
            _c(1, "10", "Hearts"), _c(2, "9", "Hearts"), _c(3, "8", "Hearts"), _c(4, "5", "Hearts"),
            _c(5, "5", "Spades"), _c(6, "3", "Clubs"), _c(7, "2", "Diamonds"), _c(8, "King", "Spades"),
        ]
        st_mth.remaining_deck = [_c(20 + i, r, s) for i, (r, s) in enumerate([
            ("5", "Clubs"), ("Jack", "Spades"), ("7", "Clubs"), ("6", "Spades"),
            ("Queen", "Diamonds"), ("Ace", "Spades"), ("4", "Clubs"), ("2", "Spades"),
        ])]
        st_mth.full_deck = list(st_mth.hand) + list(st_mth.remaining_deck)
        r0_mth = score_hand(st_mth, [st_mth.hand[7]], st_mth.hand[:7], st_mth.jokers)
        _assert_parity(f"track2_mouth_{m_oh}", st_mth, "play", ((7,), [st_mth.hand[7]], None, r0_mth), None, "Pair")

    # 7. The Fish follow-up 2-hidden + 6-visible padding to 5 parity
    st_fp = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_fp.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=18000, mult=2.0, boss=True)
    st_fp.hand_size = 8
    st_fp.hands_left = 3
    st_fp.discards_left = 2
    st_fp.jokers = [
        JokerCard(index=1, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 10, "type": "Pair"}),
        JokerCard(index=2, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_fp.hand = [
        _c(1, "", "", hidden=True), _c(2, "", "", hidden=True),
        _c(3, "Ace", "Spades"), _c(4, "Ace", "Hearts"),
        _c(5, "9", "Clubs"), _c(6, "7", "Diamonds"), _c(7, "4", "Spades"), _c(8, "2", "Hearts", enh="m_steel"),
    ]
    st_fp.remaining_deck = [_c(20 + i, r, s) for i, (r, s) in enumerate([
        ("King", "Spades"), ("King", "Hearts"), ("Queen", "Clubs"), ("Queen", "Diamonds"),
        ("Jack", "Spades"), ("10", "Hearts"), ("8", "Clubs"), ("6", "Diamonds"), ("5", "Spades"), ("3", "Hearts"),
    ])]
    st_fp.full_deck = list(st_fp.hand[2:]) + [_c(90, "10", "Clubs"), _c(91, "8", "Diamonds")] + list(st_fp.remaining_deck)
    r0_fp = score_hand(st_fp, [st_fp.hand[4]], [c for i, c in enumerate(st_fp.hand) if i != 4], st_fp.jokers)
    _assert_parity("track2_fish_hidden_pad5", st_fp, "play", ((4,), [st_fp.hand[4]], None, r0_fp), None, "Pair")


def test_wave5b_p1_crimson_heart_markov_nonrepeat_and_perish_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-5B Part 1: True Crimson Heart non-repeating Markov transition, perished/expired-food
    exclusion, N_live==1 fallback, Play-vs-Discard CRN coupling, and bit-exact FC=1 == FC=0 parity."""
    from balatro_ai.solver.hand_rollout import (
        _build_crn_shuffles,
        _crimson_next_victim,
        _pack_crn_shuffles,
        _rollout_remaining_blind,
    )
    from balatro_ai.solver.joker_order import fast_scoring_joker_order
    from balatro_ai.tests.conftest import base_state

    def _c(
        idx: int,
        rank: str,
        suit: str,
        *,
        enh: str = "none",
        debuff: bool = False,
        hidden: bool = False,
    ) -> PlayingCard:
        if hidden:
            return PlayingCard(index=idx, sort_id=idx, rank=None, rank_id=0, suit=None, base_chips=0, hidden=True)
        rid = RANK_TO_ID[rank]
        return PlayingCard(
            index=idx,
            sort_id=idx,
            rank=rank,
            rank_id=rid,
            suit=suit,
            base_chips=RANK_BASE_CHIPS[rid],
            enhancement=enh,
            debuff=debuff,
        )

    def _assert_parity(
        label: str,
        st: GameState,
        act: str,
        pt: Any,
        di: Any,
        prim: str,
        n_shuf: int = 12,
        sample_idx_offset: int = 0,
    ) -> Tuple[float, float, float, float, float]:
        shufs = _build_crn_shuffles(st, n_shuf)
        pack = _pack_crn_shuffles(shufs)
        opt_j = fast_scoring_joker_order(st)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        rc = _rollout_remaining_blind(
            st, act, pt, di, shufs, prim, opt_j,
            packed_shuffles=pack, sample_idx_offset=sample_idx_offset,
        )
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        rp = _rollout_remaining_blind(
            st, act, pt, di, shufs, prim, opt_j,
            packed_shuffles=None, sample_idx_offset=sample_idx_offset,
        )
        for k_i in range(5):
            assert rc[k_i] == pytest.approx(rp[k_i], abs=1e-9), (
                f"{label}[{k_i}] FC=1 ({rc[k_i]}) != FC=0 ({rp[k_i]})"
            )
        return rc

    # 1. Direct unit checks on _crimson_next_victim
    # 1a. Non-repeat + exact stratification on Hand 1 -> Hand 2 (hl == base_hands_left - 1)
    #     and SplitMix64 non-repeat on Hand 2 -> Hand 3 (hl <= base_hands_left - 2)
    h2_victims: List[int] = []
    for s_i in range(12):
        jks = [
            JokerCard(index=k + 1, key="j_joker", name=f"J{k}", rarity=1, debuff=(k == 1))
            for k in range(4)
        ]
        _crimson_next_victim(jks, [False, False, False, False], s_i, hl=3, base_hands_left=4)
        v2 = [k for k, j in enumerate(jks) if j.debuff]
        assert len(v2) == 1 and v2[0] != 1
        h2_victims.append(v2[0])
        _crimson_next_victim(jks, [False, False, False, False], s_i, hl=2, base_hands_left=4)
        v3 = [k for k, j in enumerate(jks) if j.debuff]
        assert len(v3) == 1 and v3[0] != v2[0]
    # Exact stratification across [0, 2, 3]
    assert h2_victims == [0, 2, 3, 0, 2, 3, 0, 2, 3, 0, 2, 3]

    # 1b. Permanently perished joker excluded; N_live == 1 fallback re-debuffs sole live joker
    for s_i in range(6):
        jks_p = [
            JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, debuff=True),
            JokerCard(index=2, key="j_joker", name="Perished", rarity=1, debuff=True, perishable=True, perish_tally=0),
        ]
        _crimson_next_victim(jks_p, [False, True], s_i, hl=2, base_hands_left=3)
        assert jks_p[0].debuff is True and jks_p[1].debuff is True

    # 1c. n_j == 1 single joker fallback
    jks_solo = [JokerCard(index=1, key="j_joker", name="Solo", rarity=1, debuff=True)]
    _crimson_next_victim(jks_solo, [False], 0, hl=2, base_hands_left=3)
    assert jks_solo[0].debuff is True

    # 1d. Expired mid-rollout j_ice_cream & j_selzer treated as dead (not prev_v, never picked)
    jks_food = [
        JokerCard(index=1, key="j_ice_cream", name="Ice Cream", rarity=1, debuff=True, ability={"extra": {"chips": 0, "chip_mod": 5}}),
        JokerCard(index=2, key="j_selzer", name="Seltzer", rarity=2, debuff=True, ability={"extra": 0}),
        JokerCard(index=3, key="j_triboulet", name="Triboulet", rarity=4, debuff=True),
        JokerCard(index=4, key="j_joker", name="Support", rarity=1, debuff=False, ability={"mult": 4}),
    ]
    _crimson_next_victim(jks_food, [False, False, False, False], 0, hl=2, base_hands_left=3)
    assert jks_food[0].debuff is True   # expired ice cream stays dead
    assert jks_food[1].debuff is True   # expired selzer stays dead
    assert jks_food[2].debuff is False  # prev_v (Triboulet) guaranteed un-debuffed
    assert jks_food[3].debuff is True   # sole other live joker debuffed

    # Live Crimson-debuffed Seltzer (extra=5 > 0) IS eligible & recognized as prev_v
    jks_live_sz = [
        JokerCard(index=1, key="j_selzer", name="Seltzer", rarity=2, debuff=True, ability={"extra": 5}),
        JokerCard(index=2, key="j_joker", name="Support", rarity=1, debuff=False, ability={"mult": 4}),
    ]
    _crimson_next_victim(jks_live_sz, [False, False], 0, hl=2, base_hands_left=3)
    assert jks_live_sz[0].debuff is False and jks_live_sz[1].debuff is True

    # 2. Whole-blind rollout FC=1 == FC=0 parity (abs=1e-9)
    # 2a. N_live == 2 + 1 permanently perished joker (4 hands, Play + Discard + offset)
    st_ch2 = base_state(deck="b_yellow", ante=8, money=12, stake=8)
    st_ch2.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=12000, mult=2.0, boss=True)
    st_ch2.hand_size = 8
    st_ch2.hands_left = 4
    st_ch2.discards_left = 1
    st_ch2.hands["Pair"] = HandInfo(name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=12)
    st_ch2.hands["Two Pair"] = HandInfo(name="Two Pair", visible=True, level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=10)
    st_ch2.jokers = [
        JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, debuff=True),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, debuff=False, ability={"mult": 10}),
        JokerCard(index=3, key="j_cavendish", name="Perished Cav", rarity=1, debuff=True, perishable=True, perish_tally=0, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_ch2.hand = [
        _c(1, "King", "Spades"), _c(2, "King", "Hearts"),
        _c(3, "Queen", "Clubs"), _c(4, "Queen", "Diamonds"),
        _c(5, "9", "Clubs"), _c(6, "7", "Spades"), _c(7, "5", "Diamonds"), _c(8, "2", "Hearts"),
    ]
    st_ch2.remaining_deck = [
        _c(20 + i, r, s)
        for i, (r, s) in enumerate([
            ("Ace", "Spades"), ("10", "Hearts"), ("8", "Clubs"), ("6", "Diamonds"),
            ("4", "Spades"), ("3", "Hearts"), ("Jack", "Clubs"), ("9", "Diamonds"),
            ("7", "Hearts"), ("5", "Spades"), ("4", "Clubs"), ("3", "Diamonds"),
        ])
    ]
    st_ch2.full_deck = list(st_ch2.hand) + list(st_ch2.remaining_deck)
    opt_ch2 = fast_scoring_joker_order(st_ch2)
    r0_ch2 = score_hand(st_ch2, [st_ch2.hand[7]], st_ch2.hand[:7], opt_ch2)
    # Deterministic step0 play -> Cython run_batch_step0_invariant (Site 4 + Site 3) vs Python (Site 1 + Site 2)
    rc_play = _assert_parity(
        "wave5b_ch_perish_play", st_ch2, "play",
        ((7,), [st_ch2.hand[7]], None, r0_ch2), None, "Two Pair", n_shuf=12, sample_idx_offset=7,
    )
    # Guaranteed non-repeat onto Joker means Triboulet MUST un-debuff on Hand 2 -> clears 12k (2^4=16x Two Pair KKQQ = 13,440) on 100% of samples
    assert rc_play[1] == pytest.approx(1.0, abs=1e-9)
    # Discard step0 -> Hand 1 -> Hand 2 transition inside follow-up (Site 3 vs Site 2)
    _assert_parity(
        "wave5b_ch_perish_discard", st_ch2, "discard",
        None, (4, 5, 6, 7), "Two Pair", n_shuf=12, sample_idx_offset=7,
    )

    # 2b. N_live == 1 + 1 permanently perished joker (Triboulet MUST stay debuffed — never un-debuffed by hitting perished)
    st_ch1 = copy.deepcopy(st_ch2)
    st_ch1.hands_left = 3
    st_ch1.discards_left = 0
    st_ch1.jokers = [
        JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, debuff=True),
        JokerCard(index=2, key="j_joker", name="Perished", rarity=1, debuff=True, perishable=True, perish_tally=0, ability={"mult": 10}),
    ]
    opt_ch1 = fast_scoring_joker_order(st_ch1)
    r0_ch1 = score_hand(st_ch1, [st_ch1.hand[7]], st_ch1.hand[:7], opt_ch1)
    rc_nlive1 = _assert_parity("wave5b_ch_nlive1_perish", st_ch1, "play", ((7,), [st_ch1.hand[7]], None, r0_ch1), None, "Two Pair", n_shuf=10)
    assert rc_nlive1[1] == pytest.approx(0.0, abs=1e-9)

    # 2c. n_j == 1 single joker parity
    st_ch_solo = copy.deepcopy(st_ch1)
    st_ch_solo.jokers = [JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, debuff=True)]
    opt_solo = fast_scoring_joker_order(st_ch_solo)
    r0_solo = score_hand(st_ch_solo, [st_ch_solo.hand[7]], st_ch_solo.hand[:7], opt_solo)
    _assert_parity("wave5b_ch_solo_joker", st_ch_solo, "play", ((7,), [st_ch_solo.hand[7]], None, r0_solo), None, "Two Pair", n_shuf=8)

    # 2d. Mid-rollout food expiration (j_ice_cream & j_selzer) on BOTH step0 AND follow-up, plus non-deterministic step0 (Site 1 + run_followup_sample)
    for food_chips, sz_rem, use_hid in ((5, 1, False), (10, 2, False), (5, 1, True)):
        st_fd = copy.deepcopy(st_ch2)
        st_fd.blind.chips_needed = 120000
        st_fd.hands_left = 4
        st_fd.discards_left = 1
        st_fd.jokers = [
            JokerCard(index=1, key="j_ice_cream", name="Ice Cream", rarity=1, debuff=False, ability={"extra": {"chips": food_chips, "chip_mod": 5}}),
            JokerCard(index=2, key="j_selzer", name="Seltzer", rarity=2, debuff=False, ability={"extra": sz_rem}),
            JokerCard(index=3, key="j_triboulet", name="Triboulet", rarity=4, debuff=True),
            JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, debuff=False, ability={"extra": {"Xmult": 3.0}}),
            JokerCard(index=5, key="j_joker", name="Joker", rarity=1, debuff=False, ability={"mult": 12}),
        ]
        if use_hid:
            # Forces step0_play_deterministic=False so FC=1 exercises Site 1 (Python step0) + run_followup_sample + Site 3 (Cython follow-up)
            st_fd.hand[7] = _c(8, "", "", hidden=True)
            st_fd.full_deck = list(st_fd.hand[:7]) + [_c(99, "2", "Hearts")] + list(st_fd.remaining_deck)
        opt_fd = fast_scoring_joker_order(st_fd)
        r0_fd = score_hand(st_fd, [st_fd.hand[7]], st_fd.hand[:7], opt_fd)
        _assert_parity(
            f"wave5b_ch_food_ic{food_chips}_sz{sz_rem}_hid{use_hid}_play",
            st_fd, "play", ((7,), [st_fd.hand[7]], None, r0_fd), None, "Two Pair", n_shuf=10,
        )
        if not use_hid:
            _assert_parity(
                f"wave5b_ch_food_ic{food_chips}_sz{sz_rem}_disc",
                st_fd, "discard", None, (4, 5, 6, 7), "Two Pair", n_shuf=10,
            )


def test_wave5b_p1_crimson_heart_keep_vals_preservation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-5B Part 1: Temporary Crimson Heart debuff high-keep_vals preservation candidates in
    hand_candidates.py + rollout_plays injection in hand_solver.py, with FC=1 == FC=0 parity."""
    from balatro_ai.solver.hand_candidates import _keep_value, _screen_candidate_plays
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.tests.conftest import base_state

    def _c(idx: int, rank: str, suit: str) -> PlayingCard:
        rid = RANK_TO_ID[rank]
        return PlayingCard(index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit, base_chips=RANK_BASE_CHIPS[rid])

    # 1. _keep_value perish_tally hardening on Crimson Heart
    st_kv = base_state(deck="b_yellow", ante=8, money=12, stake=8)
    st_kv.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=100000, mult=2.0, boss=True)
    king_c = _c(1, "King", "Spades")
    # Temporarily debuffed (perishable tally=2 > 0) -> high keep_value (>= 22.0)
    st_kv.jokers = [JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, debuff=True, perishable=True, perish_tally=2)]
    assert _keep_value(king_c, st_kv) >= 22.0
    # Permanently perished (perishable tally=0) -> NO Triboulet synergy keep_value
    st_kv.jokers = [JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, debuff=True, perishable=True, perish_tally=0)]
    assert _keep_value(king_c, st_kv) < 8.0
    # Non-perishable temp debuffed (perish_tally=None) -> high keep_value (>= 22.0)
    st_kv.jokers = [JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, debuff=True, perishable=False, perish_tally=None)]
    assert _keep_value(king_c, st_kv) >= 22.0

    # 2. _screen_candidate_plays preservation candidates (no Steel/Blue/Gold/Baron/STM -> ONLY heart_keep_idxs!)
    st_pres = base_state(deck="b_yellow", ante=8, money=12, stake=8)
    st_pres.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=15000, mult=2.0, boss=True)
    st_pres.hand_size = 8
    st_pres.hands_left = 2
    st_pres.discards_left = 0
    st_pres.hands["Two Pair"] = HandInfo(name="Two Pair", visible=True, level=6, chips=120, mult=7, l_chips=20, l_mult=1, played=15)
    st_pres.hands["Pair"] = HandInfo(name="Pair", visible=True, level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=10)
    st_pres.jokers = [
        JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, debuff=True),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, debuff=False, ability={"mult": 10}),
    ]
    # Indices 0..3 are K, K, Q, Q (keep_vals >= 22 via temp-debuffed Triboulet); indices 4..7 are 9, 7, 5, 2 (keep_vals == 0)
    st_pres.hand = [
        _c(1, "King", "Spades"), _c(2, "King", "Hearts"),
        _c(3, "Queen", "Clubs"), _c(4, "Queen", "Diamonds"),
        _c(5, "9", "Clubs"), _c(6, "7", "Spades"), _c(7, "5", "Diamonds"), _c(8, "2", "Hearts"),
    ]
    st_pres.remaining_deck = [
        _c(20, "3", "Spades"), _c(21, "4", "Hearts"), _c(22, "6", "Clubs"),
        _c(23, "8", "Diamonds"), _c(24, "10", "Spades"), _c(25, "2", "Clubs"),
    ]
    st_pres.full_deck = list(st_pres.hand) + list(st_pres.remaining_deck)

    cands = _screen_candidate_plays(st_pres, 15000.0, "Two Pair")
    carry_set = {0, 1, 2, 3}
    zero_inter = [idxs for idxs, _, _, _ in cands if not (carry_set & set(idxs))]
    assert any(len(idxs) >= 3 for idxs in zero_inter), f"Expected len>=3 trash-cycle preserve in {cands}"
    assert any(len(idxs) == 1 for idxs in zero_inter), f"Expected len==1 1-card preserve in {cands}"

    # Verify j_half suppresses trash-cycle (len>=3) while still providing 1-card preserve
    st_half = copy.deepcopy(st_pres)
    st_half.jokers.append(JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, debuff=False, ability={"extra": {"mult": 20, "size": 3}}))
    cands_half = _screen_candidate_plays(st_half, 15000.0, "Two Pair")
    zero_inter_half = [idxs for idxs, _, _, _ in cands_half if not (carry_set & set(idxs))]
    assert any(len(idxs) == 1 for idxs in zero_inter_half)

    # 3. End-to-end solve_hand: MUST preserve K, K, Q, Q on Hand 1 while Triboulet is debuffed,
    #    then unleash 16x Triboulet Two Pair (17,920 >= 15,000) on Hand 2 for 100% clear (exact FC=1 == FC=0 parity!)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    dec_c = solve_hand(st_pres)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    dec_p = solve_hand(st_pres)

    assert dec_c.action == "play" and dec_p.action == "play"
    assert dec_c.card_indices == dec_p.card_indices
    assert dec_c.reason == dec_p.reason
    assert "clear=100%" in dec_c.reason
    # 1-based card_indices for K, K, Q, Q are {1, 2, 3, 4} -> NONE of them may be burned on Hand 1!
    assert not ({1, 2, 3, 4} & set(dec_c.card_indices)), (
        f"Burned Triboulet K/Q carry cards while Triboulet was Crimson-debuffed: {dec_c}"
    )


def _assert_fast_sim_parity(
    monkeypatch: pytest.MonkeyPatch,
    tag: str,
    state: GameState,
    jokers: List[JokerCard],
    prim_hand: str,
    target_chips: float,
    n_samples: int,
    boss_blind: Optional[BlindInfo] = None,
    *,
    money_override: Optional[int] = None,
    hands_override: Optional[int] = None,
    discards_override: Optional[int] = None,
) -> Tuple[List[List[float]], int]:
    from balatro_ai.solver_v2.fast_sim import _run_sim

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_c, ha_c = _run_sim(
        state, jokers, prim_hand, target_chips, n_samples, boss_blind=boss_blind,
        money_override=money_override, hands_override=hands_override, discards_override=discards_override,
    )
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_p, ha_p = _run_sim(
        state, jokers, prim_hand, target_chips, n_samples, boss_blind=boss_blind,
        money_override=money_override, hands_override=hands_override, discards_override=discards_override,
    )
    assert ha_c == ha_p, f"[{tag}] hands_avail mismatch: FC=1={ha_c} vs FC=0={ha_p}"
    assert len(tr_c) == len(tr_p) == n_samples, f"[{tag}] traj count mismatch"
    for s_i, (hc, hp) in enumerate(zip(tr_c, tr_p)):
        assert len(hc) == len(hp), f"[{tag}] sample {s_i} len mismatch: {hc} vs {hp}"
        for h_i, (vc, vp) in enumerate(zip(hc, hp)):
            assert math.isclose(vc, vp, rel_tol=1e-9, abs_tol=1e-6), (
                f"[{tag}] sample {s_i} hand {h_i} mismatch: FC=1={vc} vs FC=0={vp} | full_c={hc} full_p={hp}"
            )
    return tr_c, ha_c


def test_wave5b_p2_eye_mouth_heart_needle_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-5B Part 2 Fix 2.1: The Eye, The Mouth, Crimson Heart, The Needle & Blueprint+Card Sharp."""
    from balatro_ai.solver.joker_order import fast_scoring_joker_order
    from balatro_ai.tests.conftest import base_state

    def _c(idx: int, rank: str, suit: str, **kw: Any) -> PlayingCard:
        rid = RANK_TO_ID[rank]
        return PlayingCard(index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit, base_chips=RANK_BASE_CHIPS[rid], **kw)

    # 1. Blueprint + Card Sharp must NOT copy Card Sharp on The Eye or The Needle
    for bkey, bname in (("bl_eye", "The Eye"), ("bl_needle", "The Needle")):
        st_cs = base_state(deck="b_yellow", ante=5, money=12)
        st_cs.state_name = "SELECTING_HAND"
        st_cs.blind = BlindInfo(key=bkey, name=bname, chips_needed=20000, mult=2.0, boss=True)
        st_cs.hands["Pair"].played_this_round = 1
        st_cs.hand = [_c(i + 1, "Ace", "Spades") for i in range(5)]
        st_cs.jokers = [
            JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
            JokerCard(index=2, key="j_card_sharp", name="Card Sharp", rarity=2, ability={"extra": {"Xmult": 3.0}}),
            JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
        ]
        ordered = fast_scoring_joker_order(st_cs)
        bp_idx = next(i for i, j in enumerate(ordered) if j.key == "j_blueprint")
        assert bp_idx + 1 < len(ordered) and ordered[bp_idx + 1].key == "j_cavendish", (
            f"Blueprint must not copy dead Card Sharp on {bname}: {[j.key for j in ordered]}"
        )

    # 2. The Eye: RTB non-debuffed filter + locked Flush/Pair discard + last-discard protection + 5-card debuffed cycle
    deck_eye = _make_standard_deck()
    deck_eye[0].enhancement = "m_steel"
    st_eye = _make_sim_shop_state(deck_eye, [], _make_base_hands(random.Random(101)), base_hands=4, base_discards=3)
    st_eye.state_name = "SELECTING_HAND"
    st_eye.hands["Pair"].played_this_round = 1
    st_eye.hands["Flush"].played_this_round = 1
    st_eye.hands["High Card"].played_this_round = 1
    st_eye.hands["Two Pair"] = HandInfo(name="Two Pair", visible=True, level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=12)
    boss_eye = BlindInfo(key="bl_eye", name="The Eye", chips_needed=30000, mult=2.0, boss=True)
    st_eye.blind = boss_eye
    j_eye = [
        JokerCard(index=1, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 14, "extra": 1}),
        JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=4, key="j_obelisk", name="Obelisk", rarity=3, ability={"x_mult": 2.4, "extra": 0.2}),
    ]
    tr_eye, _ = _assert_fast_sim_parity(
        monkeypatch, "eye_rtb_ob_cs", st_eye, j_eye, "Flush", 30000.0, 12, boss_eye, hands_override=3, discards_override=1,
    )
    assert sum(sum(h) for h in tr_eye) > 0.0

    # Eye 5-card debuffed cycle-play when all non-Flush hands already played
    st_eye_cyc = copy.deepcopy(st_eye)
    for hn in ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Full House", "Four of a Kind"):
        st_eye_cyc.hands[hn].played_this_round = 1
    st_eye_cyc.hands["Flush"].played_this_round = 0
    _assert_fast_sim_parity(
        monkeypatch, "eye_cycle", st_eye_cyc, [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})],
        "Flush", 5000.0, 12, boss_eye, hands_override=3, discards_override=0,
    )

    # 3. The Mouth: locked discard target + 5-card debuffed cycle-play
    boss_mouth_fl = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=12000, mult=2.0, boss=True, only_hand="Flush")
    st_mouth = _make_sim_shop_state(_make_standard_deck(), [], _make_base_hands(random.Random(102)), base_hands=4, base_discards=3)
    st_mouth.state_name = "SELECTING_HAND"
    st_mouth.blind = boss_mouth_fl
    j_mouth = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 15}),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10, "extra": {"hand_add": 1, "discard_sub": 1}}),
    ]
    _assert_fast_sim_parity(
        monkeypatch, "mouth_locked_fl_disc", st_mouth, j_mouth, "Pair", 12000.0, 12, boss_mouth_fl, hands_override=3, discards_override=2,
    )
    tr_mc, _ = _assert_fast_sim_parity(
        monkeypatch, "mouth_locked_fl_cycle", st_mouth, j_mouth, "Pair", 12000.0, 12, boss_mouth_fl, hands_override=3, discards_override=0,
    )
    assert any(h[1] > 0.0 or h[2] > 0.0 for h in tr_mc if h[0] == 0.0) or any(sum(h) > 0.0 for h in tr_mc)

    # 4. Crimson Heart: mid_round_eval preserves exact Hand-0 victim (never double-debuffs) + dynamic per-hand passive flags
    boss_heart = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=25000, mult=2.0, boss=True)
    st_ch = _make_sim_shop_state(
        _make_standard_deck(), [], _make_base_hands(random.Random(103)),
        targets={"mail_rank": "Ace", "castle_suit": "Spades"}, base_hands=4, base_discards=3,
    )
    st_ch.state_name = "SELECTING_HAND"
    st_ch.blind = boss_heart
    j_ch_mid = [
        JokerCard(index=1, key="j_burnt", name="Burnt Joker", rarity=3, debuff=True),
        JokerCard(index=2, key="j_mail", name="Mail-In Rebate", rarity=1, debuff=False),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, debuff=False, ability={"mult": 100}),
    ]
    tr_ch1, _ = _assert_fast_sim_parity(
        monkeypatch, "heart_mid_h0_single_victim", st_ch, j_ch_mid, "Pair", 25000.0, 12, boss_heart, hands_override=1, discards_override=1,
    )
    # On Hand 0, j_burnt is the sole real victim -> j_joker (+100 mult) MUST stay live in EVERY sample (> 2000 chips/hand)!
    assert all(hs[0] >= 2000.0 for hs in tr_ch1), f"Crimson Heart double-debuffed j_joker on Hand 0: {tr_ch1}"
    # Multi-hand mid-round: j_burnt recovers on Hand 2+ and passive flags recompute cleanly
    _assert_fast_sim_parity(
        monkeypatch, "heart_mid_multi", st_ch, j_ch_mid, "Pair", 25000.0, 12, boss_heart, hands_override=3, discards_override=2,
    )
    # Full SHOP Crimson Heart with passive discard/prob jokers
    st_ch_shop = copy.deepcopy(st_ch)
    st_ch_shop.state_name = "SHOP"
    st_ch_shop.blind = BlindInfo()
    j_ch_shop = [
        JokerCard(index=1, key="j_burnt", name="Burnt Joker", rarity=3),
        JokerCard(index=2, key="j_mail", name="Mail-In Rebate", rarity=1),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, ability={"Xmult": 2.0, "x_mult": 2.0}),
        JokerCard(index=4, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 1.0, "yorick_discards": 5, "extra": {"xmult": 1.0}}),
        JokerCard(index=5, key="j_oops", name="Oops! All 6s", rarity=2),
        JokerCard(index=6, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
    ]
    _assert_fast_sim_parity(
        monkeypatch, "heart_shop_passives", st_ch_shop, j_ch_shop, "Flush", 40000.0, 12, boss_heart,
    )

    # 5. The Needle: eff_hl == 1 lets Green/Ramen dig in Case 3c on the sole hand
    boss_needle = BlindInfo(key="bl_needle", name="The Needle", chips_needed=10000, mult=1.0, boss=True)
    st_ndl = _make_sim_shop_state(_make_standard_deck(), [], _make_base_hands(random.Random(104)), base_hands=4, base_discards=3)
    st_ndl.hands["Pair"] = HandInfo(name="Pair", visible=True, level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=8)
    j_ndl = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 12, "extra": {"hand_add": 1, "discard_sub": 1}}),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2}),
    ]
    tr_ndl_d3, _ = _assert_fast_sim_parity(
        monkeypatch, "needle_green_d3", st_ndl, j_ndl, "Pair", 10000.0, 16, boss_needle, hands_override=1, discards_override=3,
    )
    tr_ndl_d0, _ = _assert_fast_sim_parity(
        monkeypatch, "needle_green_d0", st_ndl, j_ndl, "Pair", 10000.0, 16, boss_needle, hands_override=1, discards_override=0,
    )
    assert sum(h[0] for h in tr_ndl_d3) > sum(h[0] for h in tr_ndl_d0), (
        "The Needle with Green Joker must allow digging on the sole hand to find face/Pair outs"
    )


def test_wave5b_p2_plant_club_fish_bell_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-5B Part 2 Fix 2.2: Plant/Club/Head debuff reset & copier reroute, Fish/House probe, Cerulean Bell."""
    def _c(idx: int, rank: str, suit: str, **kw: Any) -> PlayingCard:
        rid = RANK_TO_ID[rank]
        return PlayingCard(index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit, base_chips=RANK_BASE_CHIPS[rid], **kw)

    # 1. Unconditional debuff reset on clean counterfactual (boss_blind=None) even when full_deck is pre-debuffed
    deb_deck = _make_standard_deck()
    for c in deb_deck:
        c.debuff = True
    st_deb = _make_sim_shop_state(deb_deck, [], _make_base_hands(random.Random(201)), base_hands=4, base_discards=2)
    st_deb.state_name = "SELECTING_HAND"
    st_deb.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=10000, mult=2.0, boss=True)
    j_plain = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})]
    tr_clean, _ = _assert_fast_sim_parity(
        monkeypatch, "uncond_debuff_reset_clean", st_deb, j_plain, "Pair", 10000.0, 10, boss_blind=None,
    )
    tr_leaf, _ = _assert_fast_sim_parity(
        monkeypatch, "leaf_debuffed", st_deb, j_plain, "Pair", 10000.0, 10, boss_blind=st_deb.blind,
    )
    assert sum(sum(h) for h in tr_clean) > sum(sum(h) for h in tr_leaf) * 1.15

    # 2. The Plant, The Head, The Club: live cards outrank debuffed + Blueprint dynamic rerouting
    st_boss = _make_sim_shop_state(_make_standard_deck(), [], _make_base_hands(random.Random(202)), base_hands=4, base_discards=2)
    boss_plant = BlindInfo(key="bl_plant", name="The Plant", chips_needed=15000, mult=2.0, boss=True)
    j_plant = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 20}),
    ]
    _assert_fast_sim_parity(monkeypatch, "plant_bp_reroute", st_boss, j_plant, "Pair", 15000.0, 12, boss_plant)

    boss_head = BlindInfo(key="bl_head", name="The Head", chips_needed=15000, mult=2.0, boss=True, debuff={"suit": "Hearts"})
    j_head = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
    ]
    _assert_fast_sim_parity(monkeypatch, "head_bp_bloodstone_reroute", st_boss, j_head, "Flush", 15000.0, 12, boss_head)

    boss_club = BlindInfo(key="bl_club", name="The Club", chips_needed=15000, mult=2.0, boss=True, debuff={"suit": "Clubs"})
    j_club = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_onyx_agate", name="Onyx Agate", rarity=2, ability={"extra": 7}),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 20}),
    ]
    _assert_fast_sim_parity(monkeypatch, "club_bp_onyx", st_boss, j_club, "Flush", 15000.0, 12, boss_club)

    # 3. The Fish & The House: multi-card hidden probe (normal / Half / Square) + hidden discarding + 0-visible copier order
    boss_fish = BlindInfo(key="bl_fish", name="The Fish", chips_needed=20000, mult=2.0, boss=True)
    boss_house = BlindInfo(key="bl_house", name="The House", chips_needed=20000, mult=2.0, boss=True)
    tr_fish_0, _ = _assert_fast_sim_parity(
        monkeypatch, "fish_probe_d0", st_boss, j_plain, "Pair", 20000.0, 14, boss_fish, discards_override=0,
    )
    _assert_fast_sim_parity(
        monkeypatch, "fish_probe_d2", st_boss, j_plain, "Pair", 20000.0, 14, boss_fish, discards_override=2,
    )
    # All-Aces-of-Spades deck on The House (all 8 cards hidden on Hand 1):
    # 5-card hidden probe hits Flush Five / 5oaK (>> 1-card High Card = 176), Half caps at 3 (3oaK), Square caps at 4 (4oaK)
    ace_sp_deck = [_c(i, "Ace", "Spades") for i in range(1, 13)]
    st_hid_probe = _make_sim_shop_state(ace_sp_deck, [], {
        k: HandInfo(name=k, visible=True, level=1, chips=c, mult=m, l_chips=lc, l_mult=lm, played=0)
        for k, (c, m, lc, lm) in {
            "High Card": (5, 1, 10, 1), "Pair": (10, 2, 15, 1), "Two Pair": (20, 2, 20, 1),
            "Three of a Kind": (30, 3, 20, 2), "Straight": (30, 4, 30, 3), "Flush": (35, 4, 15, 2),
            "Full House": (40, 4, 25, 2), "Four of a Kind": (60, 7, 30, 3), "Straight Flush": (100, 8, 40, 4),
            "Five of a Kind": (120, 12, 35, 3), "Flush House": (140, 14, 40, 4), "Flush Five": (160, 16, 50, 3),
        }.items()
    }, base_hands=4, base_discards=0)
    tr_hp5, _ = _assert_fast_sim_parity(
        monkeypatch, "house_5card_probe", st_hid_probe, j_plain, "Pair", 20000.0, 4, boss_house, hands_override=1, discards_override=0,
    )
    assert tr_hp5[0][0] > 4000.0, f"5-card face-down probe should hit Flush Five, got {tr_hp5[0][0]}"
    tr_hp3, _ = _assert_fast_sim_parity(
        monkeypatch, "house_half_3card_probe", st_hid_probe,
        [JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, ability={"extra": {"mult": 20, "size": 3}})],
        "Pair", 20000.0, 4, boss_house, hands_override=1, discards_override=0,
    )
    assert math.isclose(tr_hp3[0][0], (30.0 + 33.0) * (3.0 + 20.0), rel_tol=1e-6)
    tr_hp4, _ = _assert_fast_sim_parity(
        monkeypatch, "house_sq_4card_probe", st_hid_probe,
        [JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 32, "chip_mod": 4}})],
        "Pair", 20000.0, 4, boss_house, hands_override=1, discards_override=0,
    )
    assert math.isclose(tr_hp4[0][0], (60.0 + 44.0 + 36.0) * 7.0, rel_tol=1e-6)

    for tag_cap, jk_cap in (
        ("fish_half_3card", [JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, ability={"extra": {"mult": 20, "size": 3}})]),
        ("fish_sq_4card", [JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 32, "chip_mod": 4}})]),
    ):
        _assert_fast_sim_parity(monkeypatch, tag_cap, st_boss, jk_cap, "Pair", 20000.0, 12, boss_fish, discards_override=0)

    # House with 0 visible cards on Hand 1 + Blueprint + Photograph: preserves deck-level copier order (FC=1 == FC=0)
    j_house_cp = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 10}),
    ]
    _assert_fast_sim_parity(
        monkeypatch, "house_0vis_copier_preserve", st_boss, j_house_cp, "Pair", 20000.0, 12, boss_house, discards_override=0,
    )

    # 4. Cerulean Bell: surgical forced-card discard + Flush & Straight seeding
    boss_bell = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=20000, mult=2.0, boss=True)
    bell_deck = [
        _c(1, "Ace", "Spades"), _c(2, "King", "Spades"), _c(3, "Queen", "Spades"),
        _c(4, "Jack", "Spades"), _c(5, "10", "Spades"), _c(6, "9", "Spades"),
        _c(7, "8", "Spades"), _c(8, "7", "Spades"), _c(9, "6", "Hearts"),
        _c(10, "5", "Diamonds"), _c(11, "4", "Clubs"), _c(12, "3", "Hearts"),
        _c(13, "2", "Spades"), _c(14, "10", "Clubs"), _c(15, "9", "Clubs"), _c(16, "8", "Diamonds"),
    ]
    st_bell = _make_sim_shop_state(bell_deck, [], _make_base_hands(random.Random(203)), base_hands=4, base_discards=2)
    st_bell.hands["Flush"] = HandInfo(name="Flush", visible=True, level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=10)
    st_bell.hands["Straight"] = HandInfo(name="Straight", visible=True, level=5, chips=150, mult=16, l_chips=30, l_mult=3, played=10)
    for tag_b, prim_b, jk_b, do_b in (
        ("bell_flush_d2", "Flush", j_plain, 2),
        ("bell_flush_d0", "Flush", j_plain, 0),
        ("bell_str_d2", "Straight", [JokerCard(index=1, key="j_shortcut", name="Shortcut", rarity=2)], 2),
        ("bell_str_d0", "Straight", [JokerCard(index=1, key="j_shortcut", name="Shortcut", rarity=2)], 0),
        ("bell_bb_d2", "Pair", [JokerCard(index=1, key="j_blackboard", name="Blackboard", rarity=2, ability={"extra": 3.0})], 2),
    ):
        _assert_fast_sim_parity(monkeypatch, tag_b, st_bell, jk_b, prim_b, 20000.0, 14, boss_bell, discards_override=do_b)


def test_wave5b_p2_consumable_phase_and_plant_bounds() -> None:
    """Wave-5B Part 2 Fix 2.3: Phase-2 vs Phase-3 separation, Plant/Leaf/Flint/Seltzer/Dusk/Hook/Needle bounds."""
    from balatro_ai.solver_v2.fast_sim import _apply_consumable_boost, _consumable_boost_factors
    from balatro_ai.tests.conftest import base_state

    st = base_state(deck="b_yellow", ante=5, money=12)
    st.hands["Pair"] = HandInfo(name="Pair", visible=True, level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=10)
    st.consumables = [
        ConsumableCard(index=1, key="c_justice", name="Justice", set="Tarot"),
        ConsumableCard(index=2, key="c_chariot", name="The Chariot", set="Tarot"),
    ]
    j_flat = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 20})]
    _, jf_base, _, cf_base = _consumable_boost_factors(st, j_flat, "Pair")

    # 1. Phase-3 held-in-hand (STM / Raised Fist) boosts Steel (char_f) WITHOUT inflating Glass (just_f)
    for hk in ("j_shoot_the_moon", "j_raised_fist"):
        _, jf_h, _, cf_h = _consumable_boost_factors(st, j_flat + [JokerCard(index=2, key=hk, name=hk, rarity=1)], "Pair")
        assert cf_h > cf_base, f"{hk} must raise Phase-3 Steel char_f ({cf_h} vs {cf_base})"
        assert jf_h <= jf_base, f"{hk} must NOT inflate Phase-2 Glass just_f ({jf_h} vs {jf_base})"

    # Raised Fist must NOT be double-counted in flat_jm: with ONLY j_raised_fist (flat_jm == 0), char_f == 1.5 exact!
    _, jf_rf, _, cf_rf = _consumable_boost_factors(st, [JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1)], "Pair")
    assert math.isclose(cf_rf, 1.5, rel_tol=1e-9), f"Raised Fist double-counted in flat_jm: char_f={cf_rf}"
    assert math.isclose(jf_rf, (6.0 * 2.0 + 12.0) / (6.0 + 12.0), rel_tol=1e-9), f"Unexpected Raised Fist just_f={jf_rf}"

    # Phase-2 j_photograph DOES raise just_f
    _, jf_ph, _, _ = _consumable_boost_factors(st, j_flat + [JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1)], "Pair")
    assert jf_ph > jf_base

    # 2. Boss awareness: Leaf, Plant+Pareidolia, Plant stripping face jokers, Flint halving base_m, Seltzer None->10
    assert _consumable_boost_factors(st, j_flat, "Pair", boss_key="bl_final_leaf") == (0, 1.0, 0, 1.0)
    assert _consumable_boost_factors(
        st, j_flat + [JokerCard(index=2, key="j_pareidolia", name="Pareidolia", rarity=2)], "Pair", boss_key="bl_plant"
    ) == (0, 1.0, 0, 1.0)

    face_j = j_flat + [
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1),
        JokerCard(index=3, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, ability={"extra": 1}),
        JokerCard(index=4, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1),
    ]
    assert _consumable_boost_factors(st, face_j, "Pair", boss_key="bl_plant") == (1, jf_base, 1, cf_base)

    st_fl = copy.deepcopy(st)
    st_fl.hands["Pair"] = HandInfo(name="Pair", visible=True, level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=15)
    j_fl10 = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})]
    _, jf_fl_clean, _, _ = _consumable_boost_factors(st_fl, j_fl10, "Pair", boss_key="")
    _, jf_flint, _, _ = _consumable_boost_factors(st_fl, j_fl10, "Pair", boss_key="bl_flint")
    assert jf_flint < jf_fl_clean, f"bl_flint must halve base_m and reduce just_f ({jf_flint} vs {jf_fl_clean})"

    # Seltzer with extra=None defaults to 10 > 0
    _, jf_sz, _, _ = _consumable_boost_factors(
        st, j_flat + [JokerCard(index=2, key="j_selzer", name="Seltzer", rarity=2, ability={"extra": None})], "Pair"
    )
    assert jf_sz > jf_base

    # 3. Dusk peak-hand-only split, Hook 0.2 non-peak weight, Needle 2x Glass on 1 hand
    b_dusk = _apply_consumable_boost([[100.0, 100.0, 100.0]], 2, 4.0, 0, 1.0, just_f_rest=2.0)
    assert b_dusk == [[400.0, 200.0, 100.0]]
    b_hook = _apply_consumable_boost([[100.0, 100.0]], 0, 1.0, 1, 2.0, boss_key="bl_hook")
    b_norm = _apply_consumable_boost([[100.0, 100.0]], 0, 1.0, 1, 2.0, boss_key="")
    assert math.isclose(b_hook[0][1], 120.0, rel_tol=1e-9) and math.isclose(b_norm[0][1], 140.0, rel_tol=1e-9)
    b_needle = _apply_consumable_boost([[100.0]], 2, 2.0, 0, 1.0, boss_key="bl_needle")
    assert math.isclose(b_needle[0][0], 400.0, rel_tol=1e-9)


def test_wave5b_p2_hook_prescore_and_vessel_psychic_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-5B Part 2 Fixes 2.4 & 2.5: Hook pre-score & triggers, Vessel/Card Sharp, Bean/Seltzer decay,
    Heart+Luchador blend, Amber Acorn SELECTING_HAND unwrap, Psychic filler & 5oaK parity."""
    from balatro_ai.solver_v2.fast_sim import _boss_jokers_after_perish, evaluate_combat

    def _c(idx: int, rank: str, suit: str, **kw: Any) -> PlayingCard:
        rid = RANK_TO_ID[rank]
        return PlayingCard(index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit, base_chips=RANK_BASE_CHIPS[rid], **kw)

    # 1. The Hook pre-score discard & triggers (Baron/Steel/Lucky/Green/Ramen/Yorick/HTR/Castle/Mail/DNA)
    hook_deck = [
        _c(i, "King", "Spades", enhancement="m_steel") for i in range(1, 9)
    ] + [
        _c(i, "Jack", "Spades", enhancement="m_lucky") for i in range(9, 17)
    ] + [
        _c(i, "Ace", "Hearts", enhancement="m_lucky") for i in range(17, 25)
    ]
    boss_hook = BlindInfo(key="bl_hook", name="The Hook", chips_needed=25000, mult=2.0, boss=True)
    st_hook = _make_sim_shop_state(
        hook_deck, [], _make_base_hands(random.Random(301)),
        targets={"mail_rank": "Jack", "castle_suit": "Spades"}, base_hands=4, base_discards=1,
    )
    j_hook = [
        JokerCard(index=1, key="j_baron", name="Baron", rarity=3),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10, "extra": {"hand_add": 1, "discard_sub": 1}}),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, ability={"Xmult": 2.0, "x_mult": 2.0}),
        JokerCard(index=4, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 1.0, "yorick_discards": 2, "extra": {"xmult": 1.0}}),
        JokerCard(index=5, key="j_hit_the_road", name="Hit the Road", rarity=3, ability={"x_mult": 1.0, "extra": 0.5}),
        JokerCard(index=6, key="j_castle", name="Castle", rarity=2, ability={"extra": {"chips": 10, "chip_mod": 3}}),
        JokerCard(index=7, key="j_mail", name="Mail-In Rebate", rarity=1),
        JokerCard(index=8, key="j_dna", name="DNA", rarity=3),
    ]
    _assert_fast_sim_parity(monkeypatch, "hook_prescore_all_triggers", st_hook, j_hook, "High Card", 25000.0, 14, boss_hook)

    # Exact pre-score Hook verification: 1 plain 2C + 7 Steel Kings + Baron + Green(10) + Lv10 High Card
    # Plays 2C (High Card), Hook discards 2 of 7 Steel Kings -> EXACTLY 5 Steel Kings held & Green 10->9 pre-score!
    k8_deck = [_c(1, "2", "Clubs")] + [_c(i, "King", "Spades", enhancement="m_steel") for i in range(2, 9)]
    lv1_hands = {
        k: HandInfo(name=k, visible=True, level=1, chips=c, mult=m, l_chips=lc, l_mult=lm, played=0)
        for k, (c, m, lc, lm) in {
            "High Card": (100, 10, 10, 1), "Pair": (10, 2, 15, 1), "Two Pair": (20, 2, 20, 1),
            "Three of a Kind": (30, 3, 20, 2), "Straight": (30, 4, 30, 3), "Flush": (35, 4, 15, 2),
            "Full House": (40, 4, 25, 2), "Four of a Kind": (60, 7, 30, 3), "Straight Flush": (100, 8, 40, 4),
            "Five of a Kind": (120, 12, 35, 3), "Flush House": (140, 14, 40, 4), "Flush Five": (160, 16, 50, 3),
        }.items()
    }
    lv1_hands["High Card"].level = 10
    st_hk8 = _make_sim_shop_state(k8_deck, [], lv1_hands, base_hands=1, base_discards=0)
    j_hk8 = [
        JokerCard(index=1, key="j_baron", name="Baron", rarity=3),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10, "extra": {"hand_add": 1, "discard_sub": 1}}),
    ]
    tr_hk8, _ = _assert_fast_sim_parity(
        monkeypatch, "hook_exact_baron_green", st_hk8, j_hk8, "High Card", 100000.0, 4, boss_hook, hands_override=1, discards_override=0,
    )
    # 1 played 2C -> chips = 100 + 2 = 102; mult = (10 * 1.5^10) + 10 (Green 10->9 pre-score Hook, then +1 on play; 5 Steel Kings held)
    expected_hk8 = round(102.0 * (10.0 * (1.5 ** 10) + 10.0))
    assert math.isclose(tr_hk8[0][0], expected_hk8, rel_tol=1e-4), f"Hook pre-score Baron+Green mismatch: {tr_hk8[0][0]} vs {expected_hk8}"

    # 2. Violet Vessel Small-shop lookahead with Card Sharp: must NOT reuse 1x clean_trajs
    vv_hands = copy.deepcopy(lv1_hands)
    vv_hands["High Card"] = HandInfo(name="High Card", visible=True, level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=0)
    vv_hands["Pair"] = HandInfo(name="Pair", visible=True, level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=25)
    vv_hands["Two Pair"] = HandInfo(name="Two Pair", visible=True, level=10, chips=200, mult=11, l_chips=20, l_mult=1, played=2)
    vv_hands["Three of a Kind"] = HandInfo(name="Three of a Kind", visible=True, level=10, chips=210, mult=21, l_chips=20, l_mult=2, played=2)
    st_vv = _make_sim_shop_state(_make_standard_deck(), [], vv_hands, base_hands=4, base_discards=2)
    st_vv.ante = 8
    st_vv.stake = 1
    st_vv.blind_on_deck = "Small"
    st_vv.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 40000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 60000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_vv.jokers = [
        JokerCard(index=1, key="j_card_sharp", name="Card Sharp", rarity=2, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 60}),
    ]
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    cs_vv_c = evaluate_combat(st_vv, n_samples=12)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    cs_vv_p = evaluate_combat(st_vv, n_samples=12)
    assert math.isclose(cs_vv_c.mean_boss, cs_vv_p.mean_boss, rel_tol=1e-9, abs_tol=1e-5)
    assert math.isclose(cs_vv_c.p_boss, cs_vv_p.p_boss, rel_tol=1e-9, abs_tol=1e-6)
    assert cs_vv_c.mean_boss > cs_vv_c.mean_next + 1000.0, (
        f"Violet Vessel + Card Sharp must re-sim at 6x target (priming Pair for 3x Card Sharp): mean_boss={cs_vv_c.mean_boss} vs mean_next={cs_vv_c.mean_next}"
    )

    # 3. Turtle Bean & Seltzer decay in _boss_jokers_after_perish + evaluate_combat parity
    j_decay = [
        JokerCard(index=1, key="j_turtle_bean", name="Turtle Bean", rarity=2, ability={"extra": {"h_size": 2, "h_mod": 1}}),
        JokerCard(index=2, key="j_turtle_bean", name="Turtle Bean", rarity=2, ability={"extra": {"h_size": 4, "h_mod": 1}}),
        JokerCard(index=3, key="j_selzer", name="Seltzer", rarity=2, ability={"extra": 6}),
        JokerCard(index=4, key="j_selzer", name="Seltzer", rarity=2, ability={"extra": 7}),
    ]
    dec_sm, ch_sm = _boss_jokers_after_perish(j_decay, "Small")
    assert ch_sm
    assert dec_sm[0].debuff is True and dec_sm[0].ability["extra"]["h_size"] == 0
    assert dec_sm[1].debuff is False and dec_sm[1].ability["extra"]["h_size"] == 2
    assert dec_sm[2].debuff is True and dec_sm[2].ability["extra"] == 0
    assert dec_sm[3].debuff is False and dec_sm[3].ability["extra"] == 1

    st_bs = _make_sim_shop_state(_make_standard_deck(), [], _make_base_hands(random.Random(304)), base_hands=4, base_discards=1)
    st_bs.blind_on_deck = "Big"
    st_bs.blind_choices = {
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 6000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 16000},
    }
    st_bs.jokers = [
        JokerCard(index=1, key="j_turtle_bean", name="Turtle Bean", rarity=2, ability={"extra": {"h_size": 3, "h_mod": 1}}),
        JokerCard(index=2, key="j_selzer", name="Seltzer", rarity=2, ability={"extra": 4}),
        JokerCard(index=3, key="j_photograph", name="Photograph", rarity=1),
    ]
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    cs_bs_c = evaluate_combat(st_bs, n_samples=10)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    cs_bs_p = evaluate_combat(st_bs, n_samples=10)
    assert math.isclose(cs_bs_c.mean_boss, cs_bs_p.mean_boss, rel_tol=1e-9, abs_tol=1e-5)
    assert math.isclose(cs_bs_c.p_boss, cs_bs_p.p_boss, rel_tol=1e-9, abs_tol=1e-6)

    # 4. Crimson Heart + Luchador (N-1)/N probability blend (and 1.0 with 2x Luchador or live in SELECTING_HAND)
    st_hl = _make_sim_shop_state(_make_standard_deck(), [], _make_base_hands(random.Random(305)), base_hands=4, base_discards=1)
    st_hl.blind_on_deck = "Boss"
    st_hl.blind_choices = {"Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 14000}}
    st_hl.jokers = [
        JokerCard(index=1, key="j_luchador", name="Luchador", rarity=2, sell_cost=3, can_sell=True),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 60}),
    ]
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    cs_hl1_c = evaluate_combat(st_hl, n_samples=12)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    cs_hl1_p = evaluate_combat(st_hl, n_samples=12)
    assert math.isclose(cs_hl1_c.p_boss, cs_hl1_p.p_boss, rel_tol=1e-9, abs_tol=1e-6)
    st_hl2 = copy.deepcopy(st_hl)
    st_hl2.jokers.append(JokerCard(index=3, key="j_luchador", name="Luchador", rarity=2, sell_cost=3, can_sell=True))
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    cs_hl2 = evaluate_combat(st_hl2, n_samples=12)
    assert cs_hl2.p_boss >= cs_hl1_c.p_boss - 1e-9

    # 5. Amber Acorn SELECTING_HAND unwrap via _effective_eval_state
    st_ac = _make_sim_shop_state(_make_standard_deck(), [], _make_base_hands(random.Random(306)), base_hands=4, base_discards=1)
    st_ac.state_name = "SELECTING_HAND"
    st_ac.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=12000, mult=2.0, boss=True)
    real_j1 = JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 40})
    real_j2 = JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}})
    st_ac.jokers = [
        JokerCard(index=1, key="j_unknown", name="Unknown", rarity=1, hidden=True),
        JokerCard(index=2, key="j_unknown", name="Unknown", rarity=1, hidden=True),
    ]
    st_ac.acorn_assignments = [[real_j1, real_j2], [real_j2, real_j1]]
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    cs_ac_c = evaluate_combat(st_ac, n_samples=10)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    cs_ac_p = evaluate_combat(st_ac, n_samples=10)
    assert math.isclose(cs_ac_c.mean_next, cs_ac_p.mean_next, rel_tol=1e-9, abs_tol=1e-5)
    assert cs_ac_c.p_next > 0.85, f"Amber Acorn SELECTING_HAND unwrap failed to evaluate hidden jokers: {cs_ac_c}"

    # 6. Five of a Kind candidate + The Psychic filler pair/flush-suit avoidance parity
    boss_psy = BlindInfo(key="bl_psychic", name="The Psychic", chips_needed=10000, mult=2.0, boss=True)
    deck_5oak = [_c(i + 1, "Ace", SUITS[i % 4]) for i in range(12)]
    st_5oak = _make_sim_shop_state(deck_5oak, [], _make_base_hands(random.Random(307)), base_hands=2, base_discards=0)
    st_5oak.hands["Five of a Kind"] = HandInfo(name="Five of a Kind", visible=True, level=5, chips=260, mult=24, l_chips=35, l_mult=3, played=5)
    tr_5oak, _ = _assert_fast_sim_parity(
        monkeypatch, "five_of_a_kind_cand", st_5oak, [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})],
        "Five of a Kind", 10000.0, 6, None, hands_override=1, discards_override=0,
    )
    assert tr_5oak[0][0] >= (260.0 + 55.0) * (24.0 + 10.0) - 1e-3

    # Psychic Lv10 Pair filler: hand has AA + 55 + 2/3/4/6 off-suit -> filler MUST avoid pairing 55 (which upgrades Pair -> Two Pair Lv1!)
    deck_psy = [
        _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"),
        _c(3, "5", "Clubs"), _c(4, "5", "Diamonds"),
        _c(5, "2", "Spades"), _c(6, "3", "Hearts"), _c(7, "4", "Clubs"), _c(8, "6", "Diamonds"),
    ]
    st_psy = _make_sim_shop_state(deck_psy, [], _make_base_hands(random.Random(308)), base_hands=1, base_discards=0)
    st_psy.hands["Pair"] = HandInfo(name="Pair", visible=True, level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=20)
    st_psy.hands["Two Pair"] = HandInfo(name="Two Pair", visible=True, level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=0)
    tr_psy, _ = _assert_fast_sim_parity(
        monkeypatch, "psychic_lv10_pair_filler", st_psy, [], "Pair", 5000.0, 4, boss_psy, hands_override=1, discards_override=0,
    )
    # Lv10 Pair (AA) scores (145 + 22) * 11 = 1837; Lv1 Two Pair (AA55) would only score (20 + 32) * 2 = 104!
    assert tr_psy[0][0] >= 1800.0, f"Psychic filler accidentally upgraded Lv10 Pair into Lv1 Two Pair: {tr_psy[0][0]}"


def test_w10_bosssim_review_fixes_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """W10-BossSim-Fix regression tests covering all 6 review findings + Wheel+Oops parity."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat

    def _c(idx: int, rank: str, suit: str, **kw: Any) -> PlayingCard:
        rid = RANK_TO_ID[rank]
        return PlayingCard(index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit, base_chips=RANK_BASE_CHIPS[rid], **kw)

    def _lv_hands(hc_lvl: int = 1, hc_c: int = 5, hc_m: int = 1, pr_lvl: int = 1, pr_c: int = 10, pr_m: int = 2) -> Dict[str, HandInfo]:
        base = {
            "High Card": (hc_c, hc_m, 10, 1, hc_lvl),
            "Pair": (pr_c, pr_m, 15, 1, pr_lvl),
            "Two Pair": (20, 2, 20, 1, 1),
            "Three of a Kind": (30, 3, 20, 2, 1),
            "Straight": (30, 4, 30, 3, 1),
            "Flush": (35, 4, 15, 2, 1),
            "Full House": (40, 4, 25, 2, 1),
            "Four of a Kind": (60, 7, 30, 3, 1),
            "Straight Flush": (100, 8, 40, 4, 1),
            "Five of a Kind": (120, 12, 35, 3, 1),
            "Flush House": (140, 14, 40, 4, 1),
            "Flush Five": (160, 16, 50, 3, 1),
        }
        return {k: HandInfo(name=k, visible=True, level=lv, chips=c, mult=m, l_chips=lc, l_mult=lm, played=0) for k, (c, m, lc, lm, lv) in base.items()}

    boss_hook = BlindInfo(key="bl_hook", name="The Hook", chips_needed=200000, mult=2.0, boss=True)

    # 1a. Fix 1: The Hook + Matador exact score (NO double-discard) + $8 Matador credit before scoring (Bull sees $18)
    k8_deck = [_c(1, "2", "Clubs")] + [_c(i, "King", "Spades", enhancement="m_steel") for i in range(2, 9)]
    st_hm = _make_sim_shop_state(k8_deck, [], _lv_hands(hc_lvl=10, hc_c=100, hc_m=10), base_hands=1, base_discards=0)
    st_hm.money = 10
    j_hm = [
        JokerCard(index=1, key="j_baron", name="Baron", rarity=3),
        JokerCard(index=2, key="j_matador", name="Matador", rarity=2, ability={"extra": 8}),
        JokerCard(index=3, key="j_bull", name="Bull", rarity=2, ability={"extra": 2}),
    ]
    tr_hm, _ = _assert_fast_sim_parity(
        monkeypatch, "hook_matador_no_double_and_bull", st_hm, j_hm, "High Card", 200000.0, 4, boss_hook, hands_override=1, discards_override=0,
    )
    # 1 played 2C -> chips = 100 + 2 + 2*(10+8) = 138; 5 Steel Kings held -> mult = 10 * 1.5^10
    exp_hm = round(138.0 * 10.0 * (1.5 ** 10))
    assert math.isclose(tr_hm[0][0], exp_hm, rel_tol=1e-4), f"Hook+Matador+Bull mismatch: {tr_hm[0][0]} vs {exp_hm}"

    # 1b. Fix 1: Blueprint copying Matador credits +$16 before scoring (Bull sees $16 -> +32 chips)
    plain8 = [_c(i + 1, r, SUITS[i % 4]) for i, r in enumerate(("2", "3", "5", "7", "9", "Jack", "King", "Ace"))]
    st_bp_mat = _make_sim_shop_state(plain8, [], _lv_hands(), base_hands=1, base_discards=0)
    st_bp_mat.money = 0
    # 4th hidden joker preserves exact [Blueprint, Matador, Bull, hidden] order so Blueprint resolves to Matador
    j_bp_mat = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_matador", name="Matador", rarity=2, ability={"extra": 8}),
        JokerCard(index=3, key="j_bull", name="Bull", rarity=2, ability={"extra": 2}),
        JokerCard(index=4, key="j_joker", name="Hidden", rarity=1, hidden=True),
    ]
    tr_bpm, _ = _assert_fast_sim_parity(
        monkeypatch, "hook_blueprint_matador_bull", st_bp_mat, j_bp_mat, "High Card", 5000.0, 4, boss_hook, hands_override=1, discards_override=0,
    )
    # Plays Ace (no straight/pair/flush possible) -> chips = 5 + 11 + 2*(0+8+8) = 48; mult = 1 -> 48.0
    assert math.isclose(tr_bpm[0][0], 48.0, rel_tol=1e-6), f"Hook+Blueprint+Matador+Bull mismatch: {tr_bpm[0][0]} vs 48.0"

    # 2. Fix 2: The Hook + Yorick with player discards (1 Burnt discard: 3->2, then Hook 2 discards: 2->0 -> 2x on Hand 0!)
    # 12 distinct singletons -> no pairs so Burnt discards 1 card, leaving yorick_discards=2 before Hook's 2 discards
    yor_deck = [
        _c(1, "2", "Spades"), _c(2, "3", "Hearts"), _c(3, "4", "Clubs"), _c(4, "5", "Diamonds"),
        _c(5, "7", "Spades"), _c(6, "8", "Hearts"), _c(7, "9", "Clubs"), _c(8, "10", "Diamonds"),
        _c(9, "Jack", "Spades"), _c(10, "Queen", "Hearts"), _c(11, "King", "Clubs"), _c(12, "Ace", "Diamonds"),
    ]
    st_hy = _make_sim_shop_state(yor_deck, [], _lv_hands(), base_hands=2, base_discards=1)
    j_hy = [
        JokerCard(index=1, key="j_burnt", name="Burnt Joker", rarity=3),
        JokerCard(index=2, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 1.0, "yorick_discards": 3, "extra": {"xmult": 1.0}}),
    ]
    tr_hy, _ = _assert_fast_sim_parity(
        monkeypatch, "hook_yorick_player_discard", st_hy, j_hy, "Pair", 50000.0, 12, boss_hook, hands_override=2, discards_override=1,
    )
    # Compare against Yorick starting at yorick_discards=10 (never triggers on Hand 0): Hand 0 must be strictly doubled!
    j_hy_no = [
        JokerCard(index=1, key="j_burnt", name="Burnt Joker", rarity=3),
        JokerCard(index=2, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 1.0, "yorick_discards": 10, "extra": {"xmult": 1.0}}),
    ]
    tr_hy_no, _ = _assert_fast_sim_parity(
        monkeypatch, "hook_yorick_control", st_hy, j_hy_no, "Pair", 50000.0, 12, boss_hook, hands_override=2, discards_override=1,
    )
    assert any(tr_hy[s][0] > tr_hy_no[s][0] * 1.5 for s in range(len(tr_hy))), (
        f"Hook+Yorick failed to trigger 2x on Hand 0 after player discard: {tr_hy[:3]} vs {tr_hy_no[:3]}"
    )

    # 3. Fix 3: Crimson Heart mid-round & SHOP play-selection flag refresh + Square Joker wakeup scaling
    boss_heart = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=30000, mult=2.0, boss=True)
    ch_hands = _make_base_hands(random.Random(401))
    ch_hands["Pair"].played = 20
    st_ch_shop = _make_sim_shop_state(_make_standard_deck(), [], ch_hands, base_hands=4, base_discards=1)
    j_ch_flags = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 48, "chip_mod": 4}}),
        JokerCard(index=2, key="j_pareidolia", name="Pareidolia", rarity=2),
        JokerCard(index=3, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 14, "extra": 1}),
        JokerCard(index=4, key="j_obelisk", name="Obelisk", rarity=3, ability={"x_mult": 2.4, "extra": 0.2}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1),
        JokerCard(index=6, key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2}),
        JokerCard(index=7, key="j_raised_fist", name="Raised Fist", rarity=1),
        JokerCard(index=8, key="j_half", name="Half Joker", rarity=1, ability={"extra": {"mult": 20, "size": 3}}),
    ]
    _assert_fast_sim_parity(monkeypatch, "crimson_heart_shop_play_flags", st_ch_shop, j_ch_flags, "Pair", 30000.0, 14, boss_heart)

    # Mid-round SELECTING_HAND where Square Joker starts debuffed by Crimson Heart on Hand 0 and wakes up on Hand 1+
    st_ch_mid = copy.deepcopy(st_ch_shop)
    st_ch_mid.state_name = "SELECTING_HAND"
    st_ch_mid.blind = copy.copy(boss_heart)
    j_ch_mid = copy.deepcopy(j_ch_flags)
    j_ch_mid[0].debuff = True  # Square Joker is Hand 0 Crimson Heart victim
    _assert_fast_sim_parity(
        monkeypatch, "crimson_heart_midround_square_wakeup", st_ch_mid, j_ch_mid, "Pair", 30000.0, 14, boss_heart, hands_override=4, discards_override=1,
    )

    # 4. Fix 4: Debuffed Steel/Blue/Gold/paired safe 5-card cycle-padding across Plant, Window, Verdant Leaf
    pad_deck = [
        _c(1, "7", "Clubs"), _c(2, "7", "Spades"),
        _c(3, "8", "Clubs"), _c(4, "8", "Spades"),
        _c(5, "King", "Hearts", enhancement="m_steel"), _c(6, "King", "Diamonds", enhancement="m_steel"),
        _c(7, "Queen", "Diamonds", seal="Blue"), _c(8, "Queen", "Hearts", seal="Blue"),
        _c(9, "Jack", "Diamonds", enhancement="m_gold"), _c(10, "Jack", "Clubs", enhancement="m_gold"),
        _c(11, "5", "Diamonds", enhancement="m_steel"), _c(12, "5", "Diamonds", seal="Blue"),
        _c(13, "4", "Clubs"), _c(14, "6", "Hearts"), _c(15, "9", "Spades"), _c(16, "10", "Diamonds"),
        _c(17, "2", "Hearts"), _c(18, "3", "Clubs"), _c(19, "Ace", "Spades"), _c(20, "Ace", "Clubs"),
    ]
    pad_hands = _lv_hands(pr_lvl=5, pr_c=70, pr_m=6)
    st_pad = _make_sim_shop_state(pad_deck, [], pad_hands, base_hands=3, base_discards=0)
    j_pad = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10})]
    for bk, bname, bdeb in (
        ("bl_plant", "The Plant", {"is_face": True}),
        ("bl_window", "The Window", {"suit": "Diamonds"}),
        ("bl_final_leaf", "Verdant Leaf", {}),
        ("bl_head", "The Head", {"suit": "Hearts"}),
        ("bl_goad", "The Goad", {"suit": "Spades"}),
        ("bl_pillar", "The Pillar", {}),
    ):
        bb = BlindInfo(key=bk, name=bname, chips_needed=20000, mult=2.0, debuff=bdeb, boss=True)
        _assert_fast_sim_parity(monkeypatch, f"debuffed_cycle_pad_{bk}", st_pad, j_pad, "Pair", 20000.0, 12, bb, hands_override=3, discards_override=0)

    # 5. Fix 5: Small Blind SELECTING_HAND upcoming Crimson Heart + Luchador must apply (N-1)/N blend (not 1.0)
    st_sm_ch = _make_sim_shop_state(_make_standard_deck(), [], _make_base_hands(random.Random(405)), base_hands=4, base_discards=3)
    st_sm_ch.ante = 8
    st_sm_ch.stake = 1
    st_sm_ch.state_name = "SELECTING_HAND"
    st_sm_ch.hands_left = 4
    st_sm_ch.discards_left = 3
    st_sm_ch.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=5000, mult=1.0, boss=False)
    st_sm_ch.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Current", "chips_needed": 5000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 7500},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Upcoming", "chips_needed": 16000},
    }
    st_sm_ch.jokers = [
        JokerCard(index=1, key="j_luchador", name="Luchador", rarity=2, sell_cost=3, can_sell=True),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 60}),
    ]
    st_shop_ch = copy.deepcopy(st_sm_ch)
    st_shop_ch.state_name = "SHOP"
    st_shop_ch.blind_on_deck = "Small"
    st_shop_ch.blind_choices["Small"]["state"] = "Select"

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    cs_sm_c = evaluate_combat(st_sm_ch, n_samples=12)
    cs_shop_c = evaluate_combat(st_shop_ch, n_samples=12)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    cs_sm_p = evaluate_combat(st_sm_ch, n_samples=12)
    assert math.isclose(cs_sm_c.p_boss, cs_sm_p.p_boss, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(cs_sm_c.mean_boss, cs_sm_p.mean_boss, rel_tol=1e-9, abs_tol=1e-5)
    # Small SELECTING_HAND upcoming Crimson Heart must match SHOP (both use (N-1)/N = 0.5 blend!)
    assert math.isclose(cs_sm_c.p_boss, cs_shop_c.p_boss, rel_tol=1e-9, abs_tol=1e-6), (
        f"Small SELECTING_HAND Crimson Heart+Luchador skipped (N-1)/N blend: {cs_sm_c.p_boss} vs SHOP {cs_shop_c.p_boss}"
    )
    # In contrast, when actually IN Crimson Heart SELECTING_HAND with live Luchador, p_lu == 1.0 -> strictly higher mean_boss
    st_in_ch = copy.deepcopy(st_sm_ch)
    st_in_ch.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=16000, mult=2.0, boss=True)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    cs_in_ch = evaluate_combat(st_in_ch, n_samples=12)
    assert cs_in_ch.mean_boss > cs_sm_c.mean_boss + 100.0, (
        f"Expected live Crimson Heart Luchador (p_lu=1.0) > Small lookahead (p_lu=0.5): {cs_in_ch.mean_boss} vs {cs_sm_c.mean_boss}"
    )

    # 6a. Fix 6: Dict-form j_selzer {"hands": 0} dead preservation on mid-round Crimson Heart (matches int-form extra=0)
    st_sz_dead = _make_sim_shop_state(_make_standard_deck(), [], _lv_hands(), base_hands=3, base_discards=0)
    st_sz_dead.state_name = "SELECTING_HAND"
    st_sz_dead.blind = copy.copy(boss_heart)
    j_sz_dict0 = [
        JokerCard(index=1, key="j_selzer", name="Seltzer", rarity=2, debuff=True, ability={"extra": {"hands": 0}}),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 20}),
    ]
    j_sz_int0 = [
        JokerCard(index=1, key="j_selzer", name="Seltzer", rarity=2, debuff=True, ability={"extra": 0}),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 20}),
    ]
    tr_sz_d0, _ = _assert_fast_sim_parity(
        monkeypatch, "selzer_dict0_dead_heart", st_sz_dead, j_sz_dict0, "Pair", 50000.0, 10, boss_heart, hands_override=3, discards_override=0,
    )
    tr_sz_i0, _ = _assert_fast_sim_parity(
        monkeypatch, "selzer_int0_dead_heart", st_sz_dead, j_sz_int0, "Pair", 50000.0, 10, boss_heart, hands_override=3, discards_override=0,
    )
    for si in range(len(tr_sz_d0)):
        for hi in range(len(tr_sz_d0[si])):
            assert math.isclose(tr_sz_d0[si][hi], tr_sz_i0[si][hi], rel_tol=1e-9, abs_tol=1e-6)

    # 6b. Fix 6: Live dict-form j_selzer {"hands": 1} retriggers Hand 0, then decrements to 0 & debuffs for Hand 1-2
    aces12 = [_c(i + 1, "Ace", SUITS[i % 4]) for i in range(12)]
    st_sz1 = _make_sim_shop_state(aces12, [], _lv_hands(), base_hands=3, base_discards=0)
    # 12 Aces -> High Card only if forced or single-rank? Wait: 4-of-a-kind/5-of-a-kind beats High Card!
    # Use 12 distinct singletons with High Card Lv10 so Hand 0 plays Ace (11 chips) -> (100+22)*10=1220, Hand 1 plays King (10 chips) -> (100+10)*10=1100!
    st_sz1 = _make_sim_shop_state(yor_deck, [], _lv_hands(hc_lvl=10, hc_c=100, hc_m=10), base_hands=3, base_discards=0)
    j_sz_dict1 = [JokerCard(index=1, key="j_selzer", name="Seltzer", rarity=2, ability={"extra": {"hands": 1}})]
    tr_sz_d1, _ = _assert_fast_sim_parity(
        monkeypatch, "selzer_dict1_decrement", st_sz1, j_sz_dict1, "High Card", 50000.0, 6, None, hands_override=3, discards_override=0,
    )
    j_sz_int1 = [JokerCard(index=1, key="j_selzer", name="Seltzer", rarity=2, ability={"extra": 1})]
    tr_sz_i1, _ = _assert_fast_sim_parity(
        monkeypatch, "selzer_int1_decrement", st_sz1, j_sz_int1, "High Card", 50000.0, 6, None, hands_override=3, discards_override=0,
    )
    for si in range(len(tr_sz_d1)):
        # Hand 0 has +1 Seltzer retrigger (> 1100), Hand 1-2 have 0 retriggers (<= 1110 and strictly < Hand 0 when same rank)
        assert tr_sz_d1[si][0] > 1110.0 and tr_sz_d1[si][1] <= 1110.0 and tr_sz_d1[si][2] <= 1110.0
        for hi in range(3):
            assert math.isclose(tr_sz_d1[si][hi], tr_sz_i1[si][hi], rel_tol=1e-9, abs_tol=1e-6)

    # 7. Fix 7: bl_wheel + j_oops parity regardless of state.raw / profile_name
    boss_wheel = BlindInfo(key="bl_wheel", name="The Wheel", chips_needed=10000, mult=2.0, boss=True)
    st_wh = _make_sim_shop_state(_make_standard_deck(), [], _make_base_hands(random.Random(407)), base_hands=4, base_discards=1)
    st_wh.raw = {}
    st_wh.profile_name = ""
    st_wh.probabilities_normal = 1.0
    j_wh = [
        JokerCard(index=1, key="j_oops", name="Oops! All 6s", rarity=2),
        JokerCard(index=2, key="j_oops", name="Oops! All 6s", rarity=2),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 10}),
    ]
    tr_wh_plain, _ = _assert_fast_sim_parity(
        monkeypatch, "wheel_oops_non_headless", st_wh, j_wh, "Pair", 10000.0, 16, boss_wheel,
    )
    st_wh_hl = copy.deepcopy(st_wh)
    st_wh_hl.profile_name = "HEADLESS"
    st_wh_hl.probabilities_normal = 4.0
    st_wh_hl.jokers = copy.deepcopy(j_wh)
    tr_wh_hl, _ = _assert_fast_sim_parity(
        monkeypatch, "wheel_oops_headless", st_wh_hl, j_wh, "Pair", 10000.0, 16, boss_wheel,
    )
    for si in range(len(tr_wh_plain)):
        for hi in range(len(tr_wh_plain[si])):
            assert math.isclose(tr_wh_plain[si][hi], tr_wh_hl[si][hi], rel_tol=1e-9, abs_tol=1e-6)


def test_w10_bosssim_all_bosses_differential_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """28-Boss x 6-Joker-Set differential FC=1 == FC=0 fuzz sweep across all Balatro bosses."""
    from balatro_ai.solver_v2.fast_sim import _run_sim

    deck: List[PlayingCard] = []
    idx = 1
    for s in SUITS:
        for r in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"):
            rid = RANK_TO_ID[r]
            enh = "m_steel" if (r == "King" and s in ("Spades", "Hearts")) else (
                "m_gold" if (r == "Jack" and s == "Spades") else (
                    "m_glass" if (r == "Ace" and s == "Hearts") else (
                        "m_lucky" if (r == "5" and s == "Clubs") else (
                            "m_wild" if (r == "3" and s == "Diamonds") else (
                                "m_stone" if (r == "2" and s == "Spades") else "none"
                            )
                        )
                    )
                )
            )
            ed = "polychrome" if (r == "10" and s == "Hearts") else ("holo" if (r == "9" and s == "Clubs") else ("foil" if (r == "8" and s == "Spades") else None))
            seal = "Blue" if (r == "Queen" and s in ("Diamonds", "Clubs")) else None
            deck.append(PlayingCard(
                index=idx, sort_id=idx, rank=r, rank_id=rid, suit=s, base_chips=RANK_BASE_CHIPS[rid],
                enhancement=enh, edition=ed, seal=seal, played_this_ante=(idx % 4 == 0),
            ))
            idx += 1

    base_h = {
        "High Card": (10, 2, 10, 1), "Pair": (25, 3, 15, 1), "Two Pair": (40, 3, 20, 1),
        "Three of a Kind": (50, 5, 20, 2), "Straight": (60, 7, 30, 3), "Flush": (50, 6, 15, 2),
        "Full House": (65, 6, 25, 2), "Four of a Kind": (90, 10, 30, 3), "Straight Flush": (140, 12, 40, 4),
        "Five of a Kind": (155, 15, 35, 3), "Flush House": (180, 18, 40, 4), "Flush Five": (210, 19, 50, 3),
    }
    joker_sets: List[Tuple[str, str, List[JokerCard]]] = [
        ("hook_matador_yorick_baron", "High Card", [
            JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
            JokerCard(index=2, key="j_matador", name="Matador", rarity=2, ability={"extra": 8}),
            JokerCard(index=3, key="j_bull", name="Bull", rarity=2, ability={"extra": 2}),
            JokerCard(index=4, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 1.0, "yorick_discards": 3, "extra": {"xmult": 1.0}}),
            JokerCard(index=5, key="j_baron", name="Baron", rarity=3),
            JokerCard(index=6, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 8, "extra": {"hand_add": 1, "discard_sub": 1}}),
        ]),
        ("heart_play_flags", "Pair", [
            JokerCard(index=1, key="j_pareidolia", name="Pareidolia", rarity=2),
            JokerCard(index=2, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 12, "extra": 1}),
            JokerCard(index=3, key="j_obelisk", name="Obelisk", rarity=3, ability={"x_mult": 2.2, "extra": 0.2}),
            JokerCard(index=4, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 40, "chip_mod": 4}}),
            JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1),
            JokerCard(index=6, key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2}),
            JokerCard(index=7, key="j_raised_fist", name="Raised Fist", rarity=1),
        ]),
        ("selzer_dict_oops_blood_trib", "Flush", [
            JokerCard(index=1, key="j_selzer", name="Seltzer", rarity=2, ability={"extra": {"hands": 2}}),
            JokerCard(index=2, key="j_oops", name="Oops! All 6s", rarity=2),
            JokerCard(index=3, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
            JokerCard(index=4, key="j_triboulet", name="Triboulet", rarity=4),
            JokerCard(index=5, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, ability={"extra": 1}),
            JokerCard(index=6, key="j_dusk", name="Dusk", rarity=2, ability={"extra": 1}),
        ]),
        ("flush_str_bb_cs_dna", "Straight", [
            JokerCard(index=1, key="j_smeared", name="Smeared Joker", rarity=2),
            JokerCard(index=2, key="j_four_fingers", name="Four Fingers", rarity=2),
            JokerCard(index=3, key="j_shortcut", name="Shortcut", rarity=2),
            JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, ability={"extra": 3}),
            JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, ability={"extra": {"Xmult": 3}}),
            JokerCard(index=6, key="j_dna", name="DNA", rarity=3),
        ]),
        ("discard_scalers_food", "Pair", [
            JokerCard(index=1, key="j_ramen", name="Ramen", rarity=2, ability={"Xmult": 2.0, "x_mult": 2.0}),
            JokerCard(index=2, key="j_hit_the_road", name="Hit the Road", rarity=3, ability={"x_mult": 1.0, "extra": 0.5}),
            JokerCard(index=3, key="j_castle", name="Castle", rarity=2, ability={"extra": {"chips": 15, "chip_mod": 3}}),
            JokerCard(index=4, key="j_mail", name="Mail-In Rebate", rarity=1),
            JokerCard(index=5, key="j_trading", name="Trading Card", rarity=2),
            JokerCard(index=6, key="j_burnt", name="Burnt Joker", rarity=3),
            JokerCard(index=7, key="j_ice_cream", name="Ice Cream", rarity=1, ability={"extra": {"chips": 20, "chip_mod": 10}}),
        ]),
        ("half_stm_splash_misprint_acorn", "Two Pair", [
            JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, sell_cost=3, ability={"extra": {"mult": 20, "size": 3}}),
            JokerCard(index=2, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=3),
            JokerCard(index=3, key="j_splash", name="Splash", rarity=1, sell_cost=3),
            JokerCard(index=4, key="j_banner", name="Banner", rarity=1, sell_cost=3, ability={"extra": 30}),
            JokerCard(index=5, key="j_misprint", name="Misprint", rarity=1, sell_cost=3, ability={"extra": {"min": 0, "max": 23}}),
            JokerCard(index=6, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        ]),
    ]
    assert len(_ALL_BOSS_KEYS) >= 26
    for bk in _ALL_BOSS_KEYS:
        bmeta = BLINDS[bk]
        boss = BlindInfo(
            key=bk, name=bmeta["name"], chips_needed=25000,
            mult=float(bmeta.get("mult", 2.0) or 2.0), debuff=dict(bmeta.get("debuff") or {}), boss=True,
        )
        for jname, prim, jks in joker_sets:
            hands = {k: HandInfo(name=k, visible=True, level=2, chips=c, mult=m, l_chips=lc, l_mult=lm, played=(12 if k == "Pair" else 2)) for k, (c, m, lc, lm) in base_h.items()}
            st = _make_sim_shop_state(
                copy.deepcopy(deck), [], hands,
                targets={"mail_rank": "Jack", "castle_suit": "Spades", "most_played_poker_hand": "Pair"},
                base_hands=4, base_discards=2,
            )
            st.money = 12
            monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
            tr_c, ha_c = _run_sim(st, copy.deepcopy(jks), prim, 25000.0, 4, boss_blind=copy.copy(boss))
            monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
            tr_p, ha_p = _run_sim(st, copy.deepcopy(jks), prim, 25000.0, 4, boss_blind=copy.copy(boss))
            assert ha_c == ha_p, f"{bk}/{jname} hands_avail {ha_c} != {ha_p}"
            assert len(tr_c) == len(tr_p)
            for si, (hc, hp) in enumerate(zip(tr_c, tr_p)):
                assert len(hc) == len(hp), f"{bk}/{jname} s{si} len {len(hc)} != {len(hp)}"
                for hi, (vc, vp) in enumerate(zip(hc, hp)):
                    assert math.isclose(vc, vp, rel_tol=1e-7, abs_tol=1e-4), (
                        f"{bk}/{jname} s{si} h{hi}: C={vc} vs Py={vp}"
                    )


def test_wave1b_fast_core_calibration_and_engine_fixes_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 1B bit-exact FC=1 == FC=0 parity & behavior: Vampire+Obelisk, Hologram+DNA+BP, Juggle, Mystic Summit, RTB/Obelisk override, Wheel/Fish/Eye, Seeing Double & Flower Pot."""
    from balatro_ai.solver_v2.fast_sim import _run_sim

    def _c(idx: int, rank: str, suit: str, enhancement: str = "none", edition: Optional[str] = None, seal: Optional[str] = None) -> PlayingCard:
        rid = RANK_TO_ID[rank]
        return PlayingCard(index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit, base_chips=RANK_BASE_CHIPS[rid], enhancement=enhancement, edition=edition, seal=seal)

    def _lv_hands(hc_lvl: int = 1, hc_c: float = 5, hc_m: float = 1, pr_lvl: int = 1, pr_c: float = 10, pr_m: float = 2, pr_pl: int = 0) -> Dict[str, HandInfo]:
        base = {
            "High Card": (hc_c, hc_m, 10, 1, hc_lvl, 0),
            "Pair": (pr_c, pr_m, 15, 1, pr_lvl, pr_pl),
            "Two Pair": (20, 2, 20, 1, 1, 0),
            "Three of a Kind": (30, 3, 20, 2, 1, 0),
            "Straight": (30, 4, 30, 3, 1, 0),
            "Flush": (35, 4, 15, 2, 1, 0),
            "Full House": (40, 4, 25, 2, 1, 0),
            "Four of a Kind": (60, 7, 30, 3, 1, 0),
            "Straight Flush": (100, 8, 40, 4, 1, 0),
            "Five of a Kind": (120, 12, 35, 3, 1, 0),
            "Flush House": (140, 14, 40, 4, 1, 0),
            "Flush Five": (160, 16, 50, 3, 1, 0),
        }
        return {k: HandInfo(name=k, visible=True, level=lv, chips=c, mult=m, l_chips=lc, l_mult=lm, played=pl) for k, (c, m, lc, lm, lv, pl) in base.items()}

    # 1. Vampire + Obelisk isolation: plain unenhanced cards MUST NOT leak Obelisk's +0.2x into Vampire!
    plain_singletons = [_c(i + 1, r, SUITS[i % 4]) for i, r in enumerate(["Ace", "King", "Queen", "Jack", "10", "9", "8", "7", "6", "5", "4", "3", "2"])]
    st_vo = _make_sim_shop_state(
        plain_singletons, [], _lv_hands(hc_lvl=8, hc_c=75, hc_m=8, pr_pl=15),
        targets={"most_played_poker_hand": "Pair"}, base_hands=3, base_discards=0,
    )
    j_ob_only = [JokerCard(index=1, key="j_obelisk", name="Obelisk", rarity=3, ability={"x_mult": 1.0, "extra": 0.2})]
    j_ob_vamp = [
        JokerCard(index=1, key="j_obelisk", name="Obelisk", rarity=3, ability={"x_mult": 1.0, "extra": 0.2}),
        JokerCard(index=2, key="j_vampire", name="Vampire", rarity=2, ability={"x_mult": 1.0, "extra": 0.1}),
    ]
    tr_ob, _ = _assert_fast_sim_parity(monkeypatch, "obelisk_only_plain", st_vo, j_ob_only, "High Card", 50000.0, 6, None, hands_override=3, discards_override=0)
    tr_ov, _ = _assert_fast_sim_parity(monkeypatch, "obelisk_vamp_plain_noleak", st_vo, j_ob_vamp, "High Card", 50000.0, 6, None, hands_override=3, discards_override=0)
    for si in range(len(tr_ob)):
        for hi in range(3):
            assert math.isclose(tr_ob[si][hi], tr_ov[si][hi], rel_tol=1e-9, abs_tol=1e-6), (
                f"Obelisk +0.2x leaked into Vampire on plain unenhanced cards (s{si} h{hi}): ob={tr_ob[si][hi]} vs ob+vamp={tr_ov[si][hi]}"
            )
    # With enhanced (m_bonus) cards, Vampire DOES gain +0.1x per scored enhanced card!
    enh_singletons = [_c(i + 1, r, SUITS[i % 4], enhancement="m_bonus") for i, r in enumerate(["Ace", "King", "Queen", "Jack", "10", "9", "8", "7", "6", "5", "4", "3", "2"])]
    st_vo_e = _make_sim_shop_state(
        enh_singletons, [], _lv_hands(hc_lvl=8, hc_c=75, hc_m=8, pr_pl=15),
        targets={"most_played_poker_hand": "Pair"}, base_hands=3, base_discards=0,
    )
    tr_ov_e, _ = _assert_fast_sim_parity(monkeypatch, "obelisk_vamp_enh", st_vo_e, j_ob_vamp, "High Card", 50000.0, 6, None, hands_override=3, discards_override=0)
    for si in range(len(tr_ov)):
        # Compared against plain-deck Obelisk+Vampire (1.0x), enhanced deck scales Vampire to 1.1x -> 1.2x -> 1.3x!
        assert 1.18 <= tr_ov_e[si][1] / tr_ov[si][1] <= 1.22, (
            f"Vampire Hand 2 scaling expected ~1.20x vs plain, got {tr_ov_e[si][1]} / {tr_ov[si][1]}"
        )
        assert 1.28 <= tr_ov_e[si][2] / tr_ov[si][2] <= 1.32, (
            f"Vampire Hand 3 scaling expected ~1.30x vs plain, got {tr_ov_e[si][2]} / {tr_ov[si][2]}"
        )

    # 2. j_hologram + j_dna + j_blueprint: Hand-1 1-card play adds 2 copies -> Hologram scales +0.50x (1.0 -> 1.50x vs 1.25x without BP)
    st_hd = _make_sim_shop_state(plain_singletons, [], _lv_hands(hc_lvl=10, hc_c=100, hc_m=10), base_hands=2, base_discards=0)
    j_hd_only = [
        JokerCard(index=1, key="j_dna", name="DNA", rarity=3),
        JokerCard(index=2, key="j_hologram", name="Hologram", rarity=2, ability={"x_mult": 1.0, "extra": 0.25}),
    ]
    j_hd_bp = [
        JokerCard(index=1, key="j_dna", name="DNA", rarity=3),
        JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=3, key="j_hologram", name="Hologram", rarity=2, ability={"x_mult": 1.0, "extra": 0.25}),
    ]
    tr_hd_only, _ = _assert_fast_sim_parity(monkeypatch, "hologram_dna_only", st_hd, j_hd_only, "High Card", 50000.0, 6, None, hands_override=2, discards_override=0)
    tr_hd_bp, _ = _assert_fast_sim_parity(monkeypatch, "hologram_dna_bp", st_hd, j_hd_bp, "High Card", 50000.0, 6, None, hands_override=2, discards_override=0)
    for si in range(len(tr_hd_bp)):
        # Hand 1: BP copies DNA -> Hologram 1.0 -> 1.50x (vs 1.25x without BP).
        # Hand 2: dynamic copier retargets BP onto Hologram -> 1.50x * 1.50x = 2.25x -> exact 2.25 / 1.25 = 1.80x!
        assert 1.79 <= tr_hd_bp[si][1] / tr_hd_only[si][1] <= 1.81, (
            f"Expected Hologram+DNA+BP Hand 2 ratio ~1.80x (2.25/1.25), got {tr_hd_bp[si][1]} / {tr_hd_only[si][1]}"
        )

    # 3. hand_size_bonus (tag_juggle) bit-exact FC=1 == FC=0 parity
    steel_k_deck = [_c(i + 1, "King", SUITS[i % 4], enhancement="m_steel") if i < 12 else _c(i + 1, str((i % 8) + 2), SUITS[i % 4]) for i in range(36)]
    st_hs = _make_sim_shop_state(steel_k_deck, [], _lv_hands(hc_lvl=4, hc_c=35, hc_m=4), base_hands=3, base_discards=0)
    j_baron = [JokerCard(index=1, key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5})]
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    tr_hs_c, _ = _run_sim(st_hs, copy.deepcopy(j_baron), "High Card", 50000.0, 10, hand_size_bonus=3)
    tr_hs0_c, _ = _run_sim(st_hs, copy.deepcopy(j_baron), "High Card", 50000.0, 10, hand_size_bonus=0)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    tr_hs_p, _ = _run_sim(st_hs, copy.deepcopy(j_baron), "High Card", 50000.0, 10, hand_size_bonus=3)
    for si in range(10):
        for hi in range(3):
            assert math.isclose(tr_hs_c[si][hi], tr_hs_p[si][hi], rel_tol=1e-7, abs_tol=1e-4)
    assert sum(sum(h) for h in tr_hs_c) > sum(sum(h) for h in tr_hs0_c) * 1.25

    # 4. j_mystic_summit burn to 0 discards + j_banner preservation parity
    st_ms = _make_sim_shop_state(_make_standard_deck(), [], _lv_hands(pr_lvl=2, pr_c=25, pr_m=3), base_hands=3, base_discards=2)
    j_ms = [JokerCard(index=1, key="j_mystic_summit", name="Mystic Summit", rarity=1, ability={"extra": {"mult": 15, "d_remaining": 0}})]
    j_none = [JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 0})]
    tr_ms, _ = _assert_fast_sim_parity(monkeypatch, "mystic_summit_burn", st_ms, j_ms, "Pair", 5000.0, 10, None, hands_override=3, discards_override=2)
    tr_no, _ = _assert_fast_sim_parity(monkeypatch, "mystic_summit_base", st_ms, j_none, "Pair", 5000.0, 10, None, hands_override=3, discards_override=2)
    assert sum(h[0] for h in tr_ms) > sum(h[0] for h in tr_no) * 2.5, "Mystic Summit must burn discards to 0 for +15 Mult"
    j_ms_ban = j_ms + [JokerCard(index=2, key="j_banner", name="Banner", rarity=1, ability={"extra": 30})]
    _assert_fast_sim_parity(monkeypatch, "mystic_summit_banner_guard", st_ms, j_ms_ban, "Pair", 500.0, 10, None, hands_override=3, discards_override=2)

    # 5. Pace-gated discard dig (j_family / behind-pace Green override) + immediate lethal break parity
    tri_deck = [_c(i + 1, "Ace" if i < 12 else ("King" if i < 20 else str((i % 7) + 2)), SUITS[i % 4]) for i in range(32)]
    st_fam = _make_sim_shop_state(tri_deck, [], _lv_hands(pr_lvl=2, pr_c=25, pr_m=3), base_hands=3, base_discards=2)
    j_fam_gr = [
        JokerCard(index=1, key="j_family", name="The Family", rarity=3, ability={"Xmult": 4, "type": "Four of a Kind"}),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10, "extra": {"hand_add": 1, "discard_sub": 1}}),
    ]
    _assert_fast_sim_parity(monkeypatch, "family_behind_pace_dig", st_fam, j_fam_gr, "Pair", 12000.0, 12, None, hands_override=3, discards_override=2)
    # Lethal immediate break saves Green mult when target is already beaten
    tr_gr_easy, _ = _assert_fast_sim_parity(monkeypatch, "green_lethal_stop_d2", st_fam, [j_fam_gr[1]], "Pair", 100.0, 8, None, hands_override=3, discards_override=2)
    tr_gr_d0, _ = _assert_fast_sim_parity(monkeypatch, "green_lethal_stop_d0", st_fam, [j_fam_gr[1]], "Pair", 100.0, 8, None, hands_override=3, discards_override=0)
    for si in range(8):
        assert math.isclose(tr_gr_easy[si][0], tr_gr_d0[si][0], rel_tol=1e-9, abs_tol=1e-6), "Immediate lethal must stop discarding to preserve Green mult"

    # 6. RTB (threshold 14.0 + lethal override) & Obelisk lethal override parity
    rtb_deck = [_c(i + 1, "King" if i < 10 else str((i % 7) + 2), SUITS[i % 4]) for i in range(28)]
    st_rtb = _make_sim_shop_state(rtb_deck, [], _lv_hands(pr_lvl=3, pr_c=40, pr_m=4, pr_pl=15), targets={"most_played_poker_hand": "Pair"}, base_hands=2, base_discards=0)
    j_rtb_10 = [
        JokerCard(index=1, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 10, "extra": 1}),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1),
    ]
    j_rtb_18 = [
        JokerCard(index=1, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 18, "extra": 1}),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1),
    ]
    _assert_fast_sim_parity(monkeypatch, "rtb_10_below_14", st_rtb, j_rtb_10, "Pair", 600.0, 10, None, hands_override=2, discards_override=0)
    _assert_fast_sim_parity(monkeypatch, "rtb_18_lethal_override", st_rtb, j_rtb_18, "Pair", 500.0, 10, None, hands_override=2, discards_override=0)
    j_ob_hi = [JokerCard(index=1, key="j_obelisk", name="Obelisk", rarity=3, ability={"x_mult": 3.0, "extra": 0.2})]
    _assert_fast_sim_parity(monkeypatch, "obelisk_lethal_override", st_rtb, j_ob_hi, "High Card", 250.0, 10, None, hands_override=1, discards_override=0)

    # 7. bl_wheel (hidden discard + hidden kicker pad), bl_fish (5-card junk-padded hidden discard + pad), bl_eye (pad + Flush/Straight switch)
    st_wfe = _make_sim_shop_state(_make_standard_deck(), [], _lv_hands(pr_lvl=4, pr_c=55, pr_m=5), base_hands=4, base_discards=2)
    j_wfe = [
        JokerCard(index=1, key="j_oops", name="Oops! All 6s", rarity=2),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 12}),
    ]
    for bk, bname in (("bl_wheel", "The Wheel"), ("bl_fish", "The Fish"), ("bl_eye", "The Eye"), ("bl_house", "The House")):
        bb = BlindInfo(key=bk, name=bname, chips_needed=25000, mult=2.0, boss=True)
        _assert_fast_sim_parity(monkeypatch, f"w1b_{bk}_physics", st_wfe, j_wfe, "Pair", 25000.0, 14, bb, hands_override=4, discards_override=2)

    # 8. Synergy _card_play_rank_c + j_seeing_double + j_flower_pot parity & trigger activation
    sd_deck = [
        _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"),
        _c(3, "10", "Clubs"), _c(4, "10", "Diamonds"),
        _c(5, "5", "Spades"), _c(6, "4", "Hearts"), _c(7, "3", "Diamonds"), _c(8, "2", "Hearts"),
    ]
    st_sd = _make_sim_shop_state(sd_deck, [], _lv_hands(pr_lvl=4, pr_c=55, pr_m=5), base_hands=1, base_discards=0)
    j_sd = [JokerCard(index=1, key="j_seeing_double", name="Seeing Double", rarity=2, ability={"extra": 2})]
    tr_sd, _ = _assert_fast_sim_parity(monkeypatch, "seeing_double_pair", st_sd, j_sd, "Pair", 5000.0, 4, None, hands_override=1, discards_override=0)
    # Pair of 10C+10D with Seeing Double 2x = (55+20)*5*2 = 750 > Ace Pair (55+22)*5 = 385!
    assert tr_sd[0][0] >= 740.0, f"Seeing Double must select Club+non-Club Pair (750) over Ace Pair (385), got {tr_sd[0][0]}"

    fp_deck = [
        _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"),
        _c(3, "9", "Clubs"), _c(4, "9", "Diamonds"),
        _c(5, "King", "Spades"), _c(6, "King", "Hearts"), _c(7, "2", "Spades"), _c(8, "3", "Hearts"),
    ]
    st_fp = _make_sim_shop_state(fp_deck, [], _lv_hands(), base_hands=1, base_discards=0)
    j_fp = [JokerCard(index=1, key="j_flower_pot", name="Flower Pot", rarity=2, ability={"extra": 3})]
    tr_fp, _ = _assert_fast_sim_parity(monkeypatch, "flower_pot_4suit", st_fp, j_fp, "Two Pair", 5000.0, 4, None, hands_override=1, discards_override=0)
    # 4-suit Two Pair (AS+AH+9C+9D): (20+11+11+9+9)*2*3 = 360 > 2-suit AA+KK (20+42)*2 = 124!
    assert tr_fp[0][0] >= 355.0, f"Flower Pot must select 4-suit Two Pair (360) over 2-suit AA+KK (124), got {tr_fp[0][0]}"

    j_syn = [
        JokerCard(index=1, key="j_scholar", name="Scholar", rarity=1),
        JokerCard(index=2, key="j_walkie_talkie", name="Walkie Talkie", rarity=1),
        JokerCard(index=3, key="j_fibonacci", name="Fibonacci", rarity=2),
        JokerCard(index=4, key="j_odd_todd", name="Odd Todd", rarity=1),
        JokerCard(index=5, key="j_even_steven", name="Even Steven", rarity=1),
        JokerCard(index=6, key="j_wee", name="Wee Joker", rarity=3, ability={"extra": {"chips": 16, "chip_mod": 8}}),
        JokerCard(index=7, key="j_arrowhead", name="Arrowhead", rarity=2),
        JokerCard(index=8, key="j_onyx_agate", name="Onyx Agate", rarity=2),
    ]
    _assert_fast_sim_parity(monkeypatch, "synergy_rank_suit_weights", st_wfe, j_syn, "Pair", 15000.0, 12, None, hands_override=3, discards_override=1)

    # 9. Wave 1B Review Regression Fixes 1–3:
    # 9a. Fix 1: High-level Pair (has_higher_hand_up=False) behind pace must NOT lock 2nd junk pair when digging
    hi_pr_deck = [
        _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"),
        _c(3, "3", "Clubs"), _c(4, "3", "Diamonds"),
        _c(5, "4", "Spades"), _c(6, "5", "Hearts"), _c(7, "6", "Clubs"), _c(8, "7", "Diamonds"),
    ] + [_c(9 + i, "King", SUITS[i % 4], enhancement="m_steel") for i in range(12)]
    st_hipr = _make_sim_shop_state(hi_pr_deck, [], _lv_hands(pr_lvl=12, pr_c=175, pr_m=13), base_hands=3, base_discards=2)
    j_hipr = [JokerCard(index=1, key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5})]
    _assert_fast_sim_parity(monkeypatch, "rev_fix1_want_two_pr_hi_pair", st_hipr, j_hipr, "Pair", 80000.0, 12, None, hands_override=3, discards_override=2)

    # 9b. Fix 2: tag_juggle (hand_size_bonus > 0) + copiers (Blueprint/Brainstorm + Baron + Duo) bit-exact FC=1 == FC=0
    j_jug_cp = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2, "type": "Pair"}),
        JokerCard(index=4, key="j_brainstorm", name="Brainstorm", rarity=3),
    ]
    for hsb in (3, 6):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        tr_jc, ha_jc = _run_sim(st_hs, copy.deepcopy(j_jug_cp), "Pair", 100000.0, 10, hand_size_bonus=hsb)
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        tr_jp, ha_jp = _run_sim(st_hs, copy.deepcopy(j_jug_cp), "Pair", 100000.0, 10, hand_size_bonus=hsb)
        assert ha_jc == ha_jp
        for si in range(10):
            for hi in range(len(tr_jc[si])):
                assert math.isclose(tr_jc[si][hi], tr_jp[si][hi], rel_tol=1e-9, abs_tol=1e-6), (
                    f"tag_juggle+{hsb} copiers mismatch s{si} h{hi}: C={tr_jc[si][hi]} vs Py={tr_jp[si][hi]}"
                )

    # 9c. Fix 3: j_square + j_flower_pot candidate ordering bit-exact FC=1 == FC=0 parity
    sq_fp_deck = [
        _c(1, "Ace", "Spades"), _c(2, "Ace", "Hearts"),
        _c(3, "10", "Clubs"), _c(4, "10", "Diamonds"),
        _c(5, "9", "Spades"), _c(6, "8", "Hearts"), _c(7, "7", "Clubs"), _c(8, "6", "Diamonds"),
        _c(9, "5", "Spades"), _c(10, "4", "Hearts"), _c(11, "3", "Clubs"), _c(12, "2", "Diamonds"),
    ]
    st_sqfp = _make_sim_shop_state(sq_fp_deck, [], _lv_hands(pr_lvl=4, pr_c=55, pr_m=5), base_hands=3, base_discards=1)
    j_sqfp = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 40, "chip_mod": 4}}),
        JokerCard(index=2, key="j_flower_pot", name="Flower Pot", rarity=2, ability={"extra": 3}),
    ]
    _assert_fast_sim_parity(monkeypatch, "rev_fix3_square_flower_pot", st_sqfp, j_sqfp, "Pair", 20000.0, 12, None, hands_override=3, discards_override=1)
    j_sqfp_sp = j_sqfp + [JokerCard(index=3, key="j_splash", name="Splash", rarity=1)]
    _assert_fast_sim_parity(monkeypatch, "rev_fix3_square_flower_pot_splash", st_sqfp, j_sqfp_sp, "Pair", 20000.0, 12, None, hands_override=3, discards_override=1)












