"""Comprehensive Balatro 1.0.1o Sim-to-Real parity tests for balatro_ai/sim/env.py."""
from __future__ import annotations

import copy
import math
from typing import List

import pytest

from balatro_ai.engine.cards import PlayingCard, ShopItem
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import score_hand
from balatro_ai.sim.env import HeadlessBalatroClient


_RANK_IDS = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
    "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
}


def _card(
    idx: int,
    rank: str,
    suit: str,
    enhancement: str = "none",
    edition: str | None = None,
    seal: str | None = None,
) -> PlayingCard:
    rid = _RANK_IDS[rank]
    bchips = 11 if rank == "Ace" else (10 if rid >= 10 else rid)
    return PlayingCard(
        index=idx,
        sort_id=5000 + idx,
        rank=rank,
        rank_id=rid,
        suit=suit,
        base_chips=bchips,
        enhancement=enhancement,
        edition=edition,
        seal=seal,
    )


def test_crimson_heart_hand1_no_debuff_and_post_play_rotation() -> None:
    """blind.lua:211-213, 488-493, 588-602: Hand 1 has zero Crimson Heart joker debuff; debuff triggers only after play."""
    c = HeadlessBalatroClient(seed="CH_PARITY_01")
    c.start_run(deck="b_yellow", stake=8, seed="CH_PARITY_01")
    c._ante = 8
    c._blind_ante = 8
    c._blind_choices["Boss"] = {
        "key": "bl_final_heart",
        "name": "Crimson Heart",
        "state": "Select",
        "chips_needed": 1_000_000,
    }
    c._blind_on_deck = "Boss"
    c._add_joker("j_joker")
    c._add_joker("j_greedy_joker")
    c._add_joker("j_lusty_joker")

    st1 = c.select_blind()
    assert st1.blind.key == "bl_final_heart"
    # Hand 1: ZERO jokers debuffed by Crimson Heart
    assert all(not j.debuff for j in st1.jokers)

    # Discarding on Hand 1 must NOT trigger Crimson Heart debuff
    st_after_d1 = c.discard([1])
    assert all(not j.debuff for j in st_after_d1.jokers)

    # Play Hand 1 (non-lethal) -> Hand 2 debuffs exactly 1 joker
    st2 = c.play([1])
    deb2 = [j.sort_id for j in st2.jokers if j.debuff]
    assert len(deb2) == 1

    # Discarding on Hand 2 must NOT rotate the Crimson Heart debuffed joker
    st_after_d2 = c.discard([1])
    assert [j.sort_id for j in st_after_d2.jokers if j.debuff] == deb2

    # Play Hand 2 (non-lethal) -> Hand 3 rotates debuff to a DIFFERENT joker
    st3 = c.play([1])
    deb3 = [j.sort_id for j in st3.jokers if j.debuff]
    assert len(deb3) == 1
    assert deb3[0] != deb2[0]

    # Perished joker stays debuffed on Hand 1 while live jokers remain active
    c2 = HeadlessBalatroClient(seed="CH_PERISH_01")
    c2.start_run(deck="b_yellow", stake=8, seed="CH_PERISH_01")
    c2._blind_choices["Boss"] = {
        "key": "bl_final_heart",
        "name": "Crimson Heart",
        "state": "Select",
        "chips_needed": 1_000_000,
    }
    c2._blind_on_deck = "Boss"
    jp = c2._add_joker("j_joker", perishable=True, perish_tally=0)
    assert jp is not None
    jp.debuff = True
    c2._add_joker("j_cavendish")
    st_p1 = c2.select_blind()
    assert st_p1.jokers[0].debuff is True
    assert st_p1.jokers[1].debuff is False


def test_round_end_and_cash_out_hand_deck_counters_and_shop_legality() -> None:
    """state_events.lua:237,250 & button_callbacks.lua:2928-2930: clear hand, refill draw_pile, reset counters."""
    c = HeadlessBalatroClient(seed="CLEAN_SHOP_01")
    st_init = c.start_run(deck="b_yellow", stake=8, seed="CLEAN_SHOP_01")
    # Gold Stake starts with 4 hands, 2 discards, 0 jokers_purchased, empty hand, full remaining_deck
    assert st_init.hands_left == 4
    assert st_init.discards_left == 2
    assert st_init.jokers_purchased == 0
    assert st_init.hand == []
    assert len(st_init.remaining_deck) == len(st_init.full_deck) == 52

    c._add_joker("j_acrobat")
    c._add_joker("j_mystic_summit")
    c._add_joker("j_blue_joker")
    c._add_consumable("c_empress")  # hand-only Tarot
    c._add_consumable("c_immolate")  # hand-only Spectral

    st_round = c.select_blind()
    assert len(st_round.hand) == 8
    assert len(st_round.remaining_deck) == 52 - 8
    assert st_round.consumables[0].can_use is True

    # Spend all discards and win on last hand
    c.discard([1])
    c.discard([1])
    assert c._discards_left == 0
    c._hands_left = 1
    c._chips = float(c._blind.chips_needed)
    c._finish_blind_win()

    st_eval = c.get_state()
    assert st_eval.state_name == "ROUND_EVAL"
    assert st_eval.hand == []
    assert len(st_eval.remaining_deck) == len(st_eval.full_deck) == 52

    st_shop = c.cash_out()
    assert st_shop.state_name == "SHOP"
    assert st_shop.hand == []
    assert len(st_shop.remaining_deck) == len(st_shop.full_deck) == 52
    assert st_shop.hands_left == st_shop.base_hands == 4
    assert st_shop.discards_left == st_shop.base_discards == 2
    assert st_shop.jokers_purchased == 0

    # Held hand-only consumables MUST NOT be marked usable in SHOP
    assert st_shop.consumables[0].can_use is False
    assert st_shop.consumables[1].can_use is False

    # Shop hand-only Tarots/Spectrals MUST NOT be marked can_buy_and_use in SHOP
    c._shop_jokers = [
        ShopItem(index=1, sort_id=9001, key="c_chariot", set="Tarot", name="The Chariot", cost=3),
        ShopItem(index=2, sort_id=9002, key="c_immolate", set="Spectral", name="Immolate", cost=4),
        ShopItem(index=3, sort_id=9003, key="c_hermit", set="Tarot", name="The Hermit", cost=3),
    ]
    st_shop2 = c.get_state()
    assert st_shop2.shop_jokers[0].can_buy_and_use is False
    assert st_shop2.shop_jokers[1].can_buy_and_use is False
    assert st_shop2.shop_jokers[2].can_buy_and_use is True

    # Non-hand packs (Buffoon, Celestial, Standard) keep hand=[] and full remaining_deck
    for bkey in ("p_buffoon_normal_1", "p_celestial_normal_1", "p_standard_normal_1"):
        c._open_booster(bkey)
        st_pk = c.get_state()
        assert st_pk.hand == []
        assert len(st_pk.remaining_deck) == len(st_pk.full_deck)
        if bkey == "p_standard_normal_1":
            prev_len = len(st_pk.full_deck)
            st_after = c.pack_select(1)
            assert st_after.hand == []
            assert len(st_after.full_deck) == prev_len + 1
            assert len(st_after.remaining_deck) == prev_len + 1
        else:
            c.pack_skip()

    # Arcana Pack draws pack hand, and closing it clears hand and refills remaining_deck
    c._open_booster("p_arcana_normal_1")
    st_arc = c.get_state()
    assert len(st_arc.hand) == 8
    assert len(st_arc.remaining_deck) == len(st_arc.full_deck) - 8
    st_back = c.pack_skip()
    assert st_back.state_name == "SHOP"
    assert st_back.hand == []
    assert len(st_back.remaining_deck) == len(st_back.full_deck)

    # Buying a playing card in SHOP keeps remaining_deck == full_deck
    c._money = 50
    extra_c = _card(99, "Ace", "Spades", enhancement="m_steel")
    c._shop_jokers = [
        ShopItem(index=1, sort_id=9100, key="m_steel", set="Enhanced", name="Ace of Spades", cost=1, card=extra_c)
    ]
    st_bought = c.buy_card("jokers", 1)
    assert len(st_bought.remaining_deck) == len(st_bought.full_deck)


def test_sell_cost_on_edition_gains_and_clearance_liquidation() -> None:
    """card.lua:369-385, 461, 1917-1924: edition gains & Clearance/Liquidation update sell_cost while preserving extra_value and rental."""
    c = HeadlessBalatroClient(seed="SELL_COST_01")
    c.start_run(deck="b_yellow", stake=8, seed="SELL_COST_01")
    c._state_name = "SHOP"

    # 1. Edition gains via Wheel of Fortune (Foil/Holo/Poly), Ectoplasm (Negative), Hex (Polychrome)
    j_bp = c._add_joker("j_blueprint")  # base cost 10 -> sell 5
    j_sw = c._add_joker("j_swashbuckler")  # base cost 4 -> sell 2
    assert j_bp is not None and j_sw is not None
    assert j_bp.sell_cost == 5
    assert c.get_state().jokers[1].ability["mult"] == 5.0

    # Force Wheel of Fortune -> Polychrome (+5 cost -> 15 -> sell 7)
    j_sw.edition = "foil"  # make j_bp the sole editionless candidate
    c._recalc_joker_cost_and_sell(j_sw)  # 4+2=6 -> sell 3
    assert j_sw.sell_cost == 3
    orig_rand = c._rng.random
    orig_choices = c._rng.choices
    c._rng.random = lambda: 0.0  # type: ignore[assignment]
    c._rng.choices = lambda pop, weights=None, k=1: ["polychrome"]  # type: ignore[assignment]
    try:
        c._apply_consumable_effect("c_wheel_of_fortune")
    finally:
        c._rng.random = orig_rand  # type: ignore[assignment]
        c._rng.choices = orig_choices  # type: ignore[assignment]
    assert j_bp.edition == "polychrome"
    assert j_bp.cost == 15 and j_bp.sell_cost == 7
    assert c.get_state().jokers[1].ability["mult"] == 7.0

    # Ectoplasm -> Negative (+5 cost) updates sell_cost; rental keeps sell_cost = 1
    j_jk = c._add_joker("j_joker")  # base cost 2 -> sell 1
    j_rent = c._add_joker("j_cavendish", rental=True)  # cost 1 -> sell 1
    assert j_jk is not None and j_rent is not None
    j_rent.edition = "foil"  # make j_jk sole editionless candidate for Ectoplasm
    c._recalc_joker_cost_and_sell(j_rent)
    assert j_rent.cost == 1 and j_rent.sell_cost == 1
    c._apply_consumable_effect("c_ectoplasm")
    assert j_jk.edition == "negative"
    assert j_jk.cost == 7 and j_jk.sell_cost == 3

    # Hex -> Polychrome (+5 cost) updates sell_cost (on non-rental) and keeps rental sell_cost = 1
    c_hex = HeadlessBalatroClient(seed="SELL_HEX_01")
    c_hex.start_run(deck="b_yellow", stake=8, seed="SELL_HEX_01")
    j_h = c_hex._add_joker("j_duo")  # base cost 8 -> +5 = 13 -> sell 6
    assert j_h is not None and j_h.sell_cost == 4
    c_hex._apply_consumable_effect("c_hex")
    assert j_h.edition == "polychrome"
    assert j_h.cost == 13 and j_h.sell_cost == 6

    c_hex_r = HeadlessBalatroClient(seed="SELL_HEX_R")
    c_hex_r.start_run(deck="b_yellow", stake=8, seed="SELL_HEX_R")
    j_hr = c_hex_r._add_joker("j_duo", rental=True)
    assert j_hr is not None and j_hr.sell_cost == 1
    c_hex_r._apply_consumable_effect("c_hex")
    assert j_hr.edition == "polychrome"
    assert j_hr.cost == 1 and j_hr.sell_cost == 1

    # 2. Clearance Sale (25% off) & Liquidation (50% off) discount sell_cost while preserving Egg/Gift extra_value & rental
    c_v = HeadlessBalatroClient(seed="SELL_VOUCH_01")
    c_v.start_run(deck="b_yellow", stake=8, seed="SELL_VOUCH_01")
    c_v._state_name = "SHOP"
    jv_bp = c_v._add_joker("j_blueprint")  # cost 10 -> sell 5
    jv_egg = c_v._add_joker("j_egg")  # cost 4 -> sell 2
    jv_rent = c_v._add_joker("j_duo", rental=True)  # cost 1 -> sell 1
    jv_sw = c_v._add_joker("j_swashbuckler")  # cost 4 -> sell 2
    cv_spec = c_v._add_consumable("c_hex")  # cost 4 -> sell 2
    assert jv_bp and jv_egg and jv_rent and jv_sw and cv_spec

    # Tick Egg (+3) and Gift (+1 via direct extra_value check) across 2 rounds
    c_v._blind_on_deck = "Small"
    c_v._finish_blind_win()
    c_v._finish_blind_win()
    assert jv_egg.ability["extra_value"] == 6
    assert jv_egg.sell_cost == 2 + 6 == 8

    # Also test Gift Card adding +1 extra_value to rental joker & spectral consumable
    jv_gift = c_v._add_joker("j_gift")
    assert jv_gift is not None
    c_v._finish_blind_win()
    assert jv_egg.ability["extra_value"] == 10  # 6 + 3 (egg) + 1 (gift)
    assert jv_egg.sell_cost == 2 + 10 == 12
    assert jv_rent.ability["extra_value"] == 1
    assert jv_rent.sell_cost == 1 + 1 == 2
    assert cv_spec.sell_cost == 2 + 1 == 3

    # Buy Clearance Sale (25% off)
    c_v._apply_voucher("v_clearance_sale")
    # Blueprint: floor(10.5 * 0.75) = 7 -> sell 3 + 1(gift) = 4
    assert jv_bp.cost == 7 and jv_bp.sell_cost == 4
    # Egg: floor(4.5 * 0.75) = 3 -> base sell 1 + 10(extra_value) = 11
    assert jv_egg.cost == 3 and jv_egg.sell_cost == 11
    # Rental Duo: cost stays 1 -> base sell 1 + 1(gift) = 2
    assert jv_rent.cost == 1 and jv_rent.sell_cost == 2
    # Spectral c_hex: floor(4.5 * 0.75) = 3 -> base sell 1 + 1(gift) = 2
    assert cv_spec.cost == 3 and cv_spec.sell_cost == 2
    # Swashbuckler synced immediately
    expected_sw = sum(j.sell_cost for j in c_v._jokers if j is not jv_sw)
    assert jv_sw.ability["mult"] == float(expected_sw)

    # Buy Liquidation (50% off)
    c_v._apply_voucher("v_liquidation")
    # Blueprint: floor(10.5 * 0.50) = 5 -> base sell 2 + 1(gift) = 3
    assert jv_bp.cost == 5 and jv_bp.sell_cost == 3
    # Egg: floor(4.5 * 0.50) = 2 -> base sell 1 + 10(extra_value) = 11
    assert jv_egg.cost == 2 and jv_egg.sell_cost == 11
    # Rental Duo unchanged
    assert jv_rent.cost == 1 and jv_rent.sell_cost == 2


def test_dna_clones_before_scoring_for_steel_baron_hologram_no_double_count() -> None:
    """card.lua:3501-3522: j_dna clones before scoring so Steel/Baron/Hologram/Steel Joker count clone ONCE."""
    c = HeadlessBalatroClient(seed="DNA_BEFORE_01")
    c.start_run(deck="b_yellow", stake=8, seed="DNA_BEFORE_01")
    c._add_joker("j_dna")
    c._add_joker("j_baron")
    j_holo = c._add_joker("j_hologram")
    assert j_holo is not None and j_holo.ability["x_mult"] == 1.0
    c.select_blind()
    c._blind.chips_needed = 100_000

    steel_king = _card(1, "King", "Spades", enhancement="m_steel")
    filler = _card(2, "3", "Clubs")
    c._hand = [steel_king, filler]

    st = c.play([1])
    # Clone in hand triggers Steel (1.5x) & Baron (1.5x); Hologram scales 1.0 -> 1.25x BEFORE scoring!
    # High Card King Lv1: chips = 5 + 10 = 15, mult = 1 * 1.5 * 1.5 * 1.25 = 2.8125 -> floor(42.1875) = 42
    assert st.chips == 42.0
    assert j_holo.ability["x_mult"] == 1.25
    assert len(c._full_deck) == 53

    # Also verify Steel Joker sees the newly cloned Steel card in full_deck on Hand 1
    c2 = HeadlessBalatroClient(seed="DNA_STEELJ_01")
    c2.start_run(deck="b_yellow", stake=8, seed="DNA_STEELJ_01")
    c2._add_joker("j_dna")
    c2._add_joker("j_steel_joker")
    c2.select_blind()
    c2._blind.chips_needed = 100_000
    sk2 = _card(1, "Ace", "Hearts", enhancement="m_steel")
    c2._full_deck[0] = sk2
    c2._hand = [sk2, _card(2, "4", "Clubs")]
    st2 = c2.play([1])
    # 2 Steel cards in full_deck -> Steel Joker x1.4, plus held Steel clone x1.5
    # High Card Ace Lv1: chips = 5 + 11 = 16, mult = 1 * 1.5 * 1.4 = 2.1 -> floor(33.6) = 33
    assert st2.chips == 33.0


def test_magic_trick_illusion_playing_card_cost() -> None:
    """card.lua:335, 369-375: Magic Trick / Illusion shop playing cards cost $1 + edition extra."""
    c = HeadlessBalatroClient(seed="MAGIC_COST_01")
    c.start_run(deck="b_yellow", stake=8, seed="MAGIC_COST_01")
    c._vouchers.extend(["v_magic_trick", "v_illusion"])
    c._shop_category_weights = lambda: (0.0, 0.0, 0.0, 1.0, 0.0)  # type: ignore[method-assign]
    c._state_name = "SHOP"

    ed_expected = {None: 1, "foil": 3, "holo": 4, "polychrome": 6}
    seen_eds = set()
    for _ in range(150):
        it = c._roll_shop_slot(1)
        assert it.set in ("Default", "Enhanced")
        assert it.cost == ed_expected[it.edition], f"Edition {it.edition} expected ${ed_expected[it.edition]}, got ${it.cost}"
        seen_eds.add(it.edition)
    assert None in seen_eds and "foil" in seen_eds

    # Repricing under Clearance Sale (25% off) & Liquidation (50% off) uses base $1 + ed_extra
    c._shop_jokers = [
        ShopItem(index=1, sort_id=9301, key="c_base", set="Default", name="Ace of Spades", cost=1, edition=None, card=_card(1, "Ace", "Spades")),
        ShopItem(index=2, sort_id=9302, key="c_base", set="Default", name="King of Hearts", cost=6, edition="polychrome", card=_card(2, "King", "Hearts", edition="polychrome")),
    ]
    c._apply_voucher("v_clearance_sale")
    assert c._shop_jokers[0].cost == 1
    assert c._shop_jokers[1].cost == 4  # floor((6 + 0.5) * 0.75) = 4
    c._apply_voucher("v_liquidation")
    assert c._shop_jokers[0].cost == 1
    assert c._shop_jokers[1].cost == 3  # floor((6 + 0.5) * 0.50) = 3


def test_familiar_grim_incantation_random_non_stone_enhancements() -> None:
    """card.lua:1330-1336: Familiar/Grim/Incantation assign random 1-of-7 non-Stone enhancements."""
    valid_enh = {"m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_gold", "m_lucky"}
    for spec_key, expected_cnt, rank_set in (
        ("c_familiar", 3, {11, 12, 13}),
        ("c_grim", 2, {14}),
        ("c_incantation", 4, set(range(2, 11))),
    ):
        c = HeadlessBalatroClient(seed=f"SPEC_{spec_key}")
        c.start_run(deck="b_yellow", stake=8, seed=f"SPEC_{spec_key}")
        seen_enh = set()
        for _ in range(40):
            c._hand = [_card(1, "5", "Spades"), _card(2, "7", "Hearts")]
            before_n = len(c._full_deck)
            c._apply_consumable_effect(spec_key)
            added = c._full_deck[before_n:]
            assert len(added) == expected_cnt
            for nc in added:
                assert nc.rank_id in rank_set
                assert nc.enhancement in valid_enh
                assert nc.enhancement != "m_stone"
                seen_enh.add(nc.enhancement)
        assert seen_enh == valid_enh, f"{spec_key} missed enhancements: {valid_enh - seen_enh}"


def test_lucky_cat_independent_triggers_and_all_copies() -> None:
    """card.lua:988, 1076, 3076: Lucky +20 Mult & +$20 roll independently; ALL Lucky Cat copies scale (+0.25x once per hit rep)."""
    # 1. Forced double-hit (both +20 Mult AND +$20 hit on the same rep) with 2 Lucky Cats
    c = HeadlessBalatroClient(seed="LCAT_BOTH_01")
    c.start_run(deck="b_yellow", stake=8, seed="LCAT_BOTH_01")
    lc1 = c._add_joker("j_lucky_cat")
    lc2 = c._add_joker("j_lucky_cat")
    assert lc1 is not None and lc2 is not None
    c.select_blind()
    c._blind.chips_needed = 100_000
    c._money = 10
    c._hand = [_card(1, "Ace", "Spades", enhancement="m_lucky"), _card(2, "3", "Clubs")]

    orig_rand = c._rng.random
    c._rng.random = lambda: 0.01  # < 1/15 AND < 1/5 -> both hit! # type: ignore[assignment]
    try:
        st = c.play([1])
    finally:
        c._rng.random = orig_rand  # type: ignore[assignment]
    # Money gained +$20 (10 -> 30), BOTH Lucky Cats scaled 1.0 -> 1.25 (once for this rep),
    # AND Stage 5 scored with +20 mult AND 1.25 * 1.25!
    # chips = 5 + 11 = 16; mult = (1 + 20) * 1.25 * 1.25 = 32.8125; floor(16 * 32.8125) = 525
    assert st.money == 30
    assert lc1.ability["x_mult"] == 1.25
    assert lc2.ability["x_mult"] == 1.25
    assert st.chips == 525.0

    # 2. Statistical check: both +20 Mult and +$20 CAN occur on the same play (impossible under elif!)
    c_stat = HeadlessBalatroClient(seed="LCAT_STAT_01")
    c_stat.start_run(deck="b_yellow", stake=8, seed="LCAT_STAT_01")
    c_stat._add_joker("j_oops")  # p_mult = 2/5, p_dol = 2/15 -> both-hit rate = 4/75 (~5.3%)
    c_stat._add_joker("j_lucky_cat")
    c_stat._add_joker("j_lucky_cat")
    both_hits = 0
    mult_only = 0
    money_only = 0
    misses = 0
    for _ in range(400):
        c_stat.select_blind()
        c_stat._blind.chips_needed = 1_000_000
        c_stat._money = 0
        c_stat._jokers[1].ability["x_mult"] = 1.0
        c_stat._jokers[2].ability["x_mult"] = 1.0
        c_stat._hand = [_card(1, "Ace", "Spades", enhancement="m_lucky"), _card(2, "3", "Clubs")]
        st_s = c_stat.play([1])
        got_money = st_s.money == 20
        got_mult = st_s.chips >= 400.0
        if got_mult and got_money:
            both_hits += 1
            assert c_stat._jokers[1].ability["x_mult"] == 1.25
            assert c_stat._jokers[2].ability["x_mult"] == 1.25
        elif got_mult:
            mult_only += 1
            assert c_stat._jokers[1].ability["x_mult"] == 1.25
            assert c_stat._jokers[2].ability["x_mult"] == 1.25
        elif got_money:
            money_only += 1
            assert c_stat._jokers[1].ability["x_mult"] == 1.25
            assert c_stat._jokers[2].ability["x_mult"] == 1.25
        else:
            misses += 1
            assert st_s.chips == 16.0
            assert c_stat._jokers[1].ability["x_mult"] == 1.0
            assert c_stat._jokers[2].ability["x_mult"] == 1.0
    assert both_hits >= 5, f"Expected independent double-hits (~21/400), got {both_hits}"
    assert mult_only >= 50 and money_only >= 5 and misses >= 100


def test_ox_tooth_money_before_score_and_vagabond_after_card_money() -> None:
    """bl_ox / bl_tooth update money BEFORE score_hand (for Bull/Bootstraps); j_vagabond checks $<=4 AFTER card-scoring money."""
    # 1. bl_ox zeroes $20 BEFORE scoring -> Bull (+0 chips) & Bootstraps (+0 mult), AND Vagabond triggers!
    c_ox = HeadlessBalatroClient(seed="OX_VAG_01")
    c_ox.start_run(deck="b_yellow", stake=8, seed="OX_VAG_01")
    c_ox._blind_choices["Boss"] = {"key": "bl_ox", "name": "The Ox", "state": "Select", "chips_needed": 100_000}
    c_ox._blind_on_deck = "Boss"
    c_ox._add_joker("j_bull")
    c_ox._add_joker("j_bootstraps")
    c_ox._add_joker("j_vagabond")
    c_ox._targets["most_played_poker_hand"] = "High Card"
    c_ox.select_blind()
    c_ox._money = 20
    c_ox._hand = [_card(1, "Ace", "Spades"), _card(2, "3", "Clubs")]
    st_ox = c_ox.play([1])
    assert st_ox.money == 0
    assert st_ox.chips == 16.0  # (5 + 11 + 0) * (1 + 0) = 16!
    assert len(st_ox.consumables) == 1  # Vagabond saw $0 <= $4

    # 2. bl_tooth subtracts -$5 on 5-card play BEFORE scoring -> Bull sees $5 (+10 chips), NOT $10 and NOT $0!
    c_t = HeadlessBalatroClient(seed="TOOTH_BULL_01")
    c_t.start_run(deck="b_yellow", stake=8, seed="TOOTH_BULL_01")
    c_t._blind_choices["Boss"] = {"key": "bl_tooth", "name": "The Tooth", "state": "Select", "chips_needed": 100_000}
    c_t._blind_on_deck = "Boss"
    c_t._add_joker("j_bull")
    c_t._add_joker("j_vagabond")
    c_t.select_blind()
    c_t._money = 8  # playing 5 cards -> $3 (Bull +6 chips; Vagabond sees $3 <= $4 -> +1 Tarot!)
    c_t._hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "9", "Hearts"),
        _card(3, "7", "Clubs"),
        _card(4, "5", "Diamonds"),
        _card(5, "2", "Spades"),
        _card(6, "3", "Hearts"),
    ]
    st_t = c_t.play([1, 2, 3, 4, 5])
    assert st_t.money == 3
    # High Card Ace Lv1 + Bull($3 -> +6 chips) = (5 + 11 + 6) * 1 = 22
    assert st_t.chips == 22.0
    assert len(st_t.consumables) == 1

    # 3. Vagabond at $3 playing a Gold Seal (+$3 -> $6) must NOT trigger!
    c_vg = HeadlessBalatroClient(seed="VAG_GOLDSEAL_01")
    c_vg.start_run(deck="b_yellow", stake=8, seed="VAG_GOLDSEAL_01")
    c_vg._add_joker("j_vagabond")
    c_vg.select_blind()
    c_vg._blind.chips_needed = 100_000
    c_vg._money = 3
    c_vg._hand = [_card(1, "Ace", "Spades", seal="Gold"), _card(2, "3", "Clubs")]
    st_vg = c_vg.play([1])
    assert st_vg.money == 6
    assert len(st_vg.consumables) == 0

    # 4. Vagabond at $2 with matching To Do List (+$4 -> $6) must NOT trigger!
    c_td = HeadlessBalatroClient(seed="VAG_TODO_01")
    c_td.start_run(deck="b_yellow", stake=8, seed="VAG_TODO_01")
    j_td = c_td._add_joker("j_todo_list")
    c_td._add_joker("j_vagabond")
    assert j_td is not None
    c_td.select_blind()
    c_td._blind.chips_needed = 100_000
    j_td.ability["to_do_poker_hand"] = "High Card"
    c_td._targets["to_do_hand"] = "High Card"
    c_td._money = 2
    c_td._hand = [_card(1, "Ace", "Spades"), _card(2, "3", "Clubs")]
    st_td = c_td.play([1])
    assert st_td.money == 6
    assert len(st_td.consumables) == 0


def test_cloud_9_skips_stone_cards_and_trousers_includes_flush_house() -> None:
    """card.lua:958, 4194 (Cloud 9 skips Stone) and card.lua:3412 (Spare Trousers scales on Flush House)."""
    # 1. Cloud 9 skips Stone cards even if underlying rank_id == 9
    c = HeadlessBalatroClient(seed="CLOUD9_STONE_01")
    c.start_run(deck="b_yellow", stake=8, seed="CLOUD9_STONE_01")
    c._add_joker("j_cloud_9")
    # Convert 2 of the four 9s to Stone cards -> only 2 non-Stone 9s remain
    nines = [card for card in c._full_deck if card.rank_id == 9]
    assert len(nines) == 4
    nines[0].enhancement = "m_stone"
    nines[1].enhancement = "m_stone"
    c._blind_on_deck = "Small"
    c._money = 0
    c._hands_left = 0
    c._discards_left = 0
    c._finish_blind_win()
    # Stake 8 Small Blind reward = $0, hands = $0, interest = $0 -> Cloud 9 pays exactly $2 (NOT $4!)
    assert c._round_eval_dollars == 2

    # 2. Spare Trousers scales +2 mult on Two Pair, Full House, AND Flush House
    c2 = HeadlessBalatroClient(seed="TROUSERS_FH_01")
    c2.start_run(deck="b_yellow", stake=8, seed="TROUSERS_FH_01")
    jt = c2._add_joker("j_trousers")
    assert jt is not None and jt.ability["mult"] == 0.0
    c2.select_blind()
    c2._blind.chips_needed = 10_000_000
    c2._hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Spades"),
        _card(3, "Ace", "Spades"),
        _card(4, "King", "Spades"),
        _card(5, "King", "Spades"),
        _card(6, "2", "Clubs"),
    ]
    c2.play([1, 2, 3, 4, 5])  # Flush House!
    assert jt.ability["mult"] == 2.0


def test_chicot_mid_blind_disables_boss_and_luchador_manacle_draws_one() -> None:
    """card.lua:596-600 (Chicot mid-blind disable) & blind.lua:386-390 (Manacle disable draws +1 card)."""
    # 1. Gaining Chicot mid-blind on The Manacle disables Boss & draws +1 card immediately
    c = HeadlessBalatroClient(seed="CHICOT_MID_01")
    c.start_run(deck="b_yellow", stake=8, seed="CHICOT_MID_01")
    c._blind_choices["Boss"] = {"key": "bl_manacle", "name": "The Manacle", "state": "Select", "chips_needed": 50_000}
    c._blind_on_deck = "Boss"
    st0 = c.select_blind()
    assert st0.blind.disabled is False
    assert len(st0.hand) == 7
    assert st0.hand_size == 7

    c._add_joker("j_chicot")
    st1 = c.get_state()
    assert st1.blind.disabled is True
    assert st1.hand_size == 8
    assert len(st1.hand) == 8

    # 2. Gaining Chicot mid-blind on The Wall halves chips_needed and wins immediately if chips >= 2x
    c_wall = HeadlessBalatroClient(seed="CHICOT_WALL_01")
    c_wall.start_run(deck="b_yellow", stake=8, seed="CHICOT_WALL_01")
    c_wall._blind_choices["Boss"] = {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 1200}
    c_wall._blind_on_deck = "Boss"
    c_wall.select_blind()
    c_wall._chips = 700.0  # >= 600 (2x Ante 1), < 1200 (4x Ante 1)
    c_wall._add_joker("j_chicot")
    st_w = c_wall.get_state()
    assert st_w.blind.disabled is True
    assert st_w.blind.chips_needed == 600
    assert st_w.state_name == "ROUND_EVAL"

    # 3. Selling Luchador on The Manacle disables Boss & draws +1 card immediately
    c_luch = HeadlessBalatroClient(seed="LUCH_MANACLE_01")
    c_luch.start_run(deck="b_yellow", stake=8, seed="LUCH_MANACLE_01")
    c_luch._blind_choices["Boss"] = {"key": "bl_manacle", "name": "The Manacle", "state": "Select", "chips_needed": 50_000}
    c_luch._blind_on_deck = "Boss"
    c_luch._add_joker("j_luchador")
    st_l0 = c_luch.select_blind()
    assert len(st_l0.hand) == 7 and st_l0.hand_size == 7
    st_l1 = c_luch.sell_joker(1)
    assert st_l1.blind.disabled is True
    assert st_l1.hand_size == 8
    assert len(st_l1.hand) == 8


def test_stochastic_scoring_exact_discrete_lucky_bloodstone_misprint_and_parity() -> None:
    """Verify exact discrete Bernoulli/integer scoring for Lucky, Bloodstone, Misprint, Business+Bull, and 100% deterministic parity."""
    # 1. Lucky card: score MUST belong strictly to {16.0, 336.0} (never compressed Uniform intermediates!)
    c_lk = HeadlessBalatroClient(seed="STOCH_LUCKY_01")
    c_lk.start_run(deck="b_yellow", stake=8, seed="STOCH_LUCKY_01")
    lucky_scores: List[float] = []
    for _ in range(500):
        c_lk.select_blind()
        c_lk._blind.chips_needed = 1_000_000
        c_lk._hand = [_card(1, "Ace", "Spades", enhancement="m_lucky"), _card(2, "3", "Clubs")]
        st = c_lk.play([1])
        lucky_scores.append(st.chips)
    assert set(lucky_scores) == {16.0, 336.0}, f"Impossible Lucky scores: {set(lucky_scores)}"
    hit_rate = sum(1 for s in lucky_scores if s == 336.0) / len(lucky_scores)
    assert 0.14 <= hit_rate <= 0.26, f"Lucky mult hit rate {hit_rate:.3f} outside ~0.20"

    # 2. Bloodstone (5 Hearts Flush): score MUST belong strictly to the 6 exact binomial levels k=0..5 (and reach k=0 and k=5!)
    c_bs = HeadlessBalatroClient(seed="STOCH_BLOOD_01")
    c_bs.start_run(deck="b_yellow", stake=8, seed="STOCH_BLOOD_01")
    c_bs._add_joker("j_bloodstone")
    # Flush Lv1 (35 chips, 4 mult) + A(11)+K(10)+Q(10)+9(9)+7(7) = 82 chips
    exact_levels = {float(math.floor(82.0 * (4.0 * (1.5 ** k)))) for k in range(6)}
    bs_scores: List[float] = []
    for _ in range(600):
        c_bs.select_blind()
        c_bs._blind.chips_needed = 1_000_000
        c_bs._hand = [
            _card(1, "Ace", "Hearts"),
            _card(2, "King", "Hearts"),
            _card(3, "Queen", "Hearts"),
            _card(4, "9", "Hearts"),
            _card(5, "7", "Hearts"),
            _card(6, "2", "Clubs"),
        ]
        st = c_bs.play([1, 2, 3, 4, 5])
        bs_scores.append(st.chips)
    assert set(bs_scores).issubset(exact_levels), f"Impossible Bloodstone scores: {set(bs_scores) - exact_levels}"
    assert min(exact_levels) in bs_scores and max(exact_levels) in bs_scores, "Must reach both 0-hit min and 5-hit max!"
    expected_bs = 82.0 * 4.0 * (1.25 ** 5)
    mean_bs = sum(bs_scores) / len(bs_scores)
    assert abs(mean_bs - expected_bs) / expected_bs < 0.08

    # 3. Misprint: score MUST be exact integer multiples of 16 for m in 0..23
    c_mp = HeadlessBalatroClient(seed="STOCH_MISP_01")
    c_mp.start_run(deck="b_yellow", stake=8, seed="STOCH_MISP_01")
    c_mp._add_joker("j_misprint")
    valid_mp = {float(16 * (1 + m)) for m in range(24)}
    mp_scores = set()
    for _ in range(400):
        c_mp.select_blind()
        c_mp._blind.chips_needed = 1_000_000
        c_mp._hand = [_card(1, "Ace", "Spades"), _card(2, "3", "Clubs")]
        mp_scores.add(c_mp.play([1]).chips)
    assert mp_scores.issubset(valid_mp)
    assert 16.0 in mp_scores and float(16 * 24) in mp_scores

    # 4. Business Card + Bull correlation: scored Bull chips ALWAYS match exact money gained on that play!
    c_bb = HeadlessBalatroClient(seed="STOCH_BIZBULL_01")
    c_bb.start_run(deck="b_yellow", stake=8, seed="STOCH_BIZBULL_01")
    c_bb._add_joker("j_business")
    c_bb._add_joker("j_bull")
    biz_hits = 0
    for _ in range(100):
        c_bb.select_blind()
        c_bb._blind.chips_needed = 1_000_000
        c_bb._money = 10
        c_bb._hand = [_card(1, "King", "Spades"), _card(2, "3", "Clubs")]
        st = c_bb.play([1])
        # High Card King Lv1: chips = 5 + 10 + 2 * final_money
        assert st.chips == float(15 + 2 * st.money)
        if st.money == 12:
            biz_hits += 1
    assert 20 <= biz_hits <= 80

    # 5. Deterministic bit-for-bit parity between _score_hand_sampled() and score_hand()
    c_det = HeadlessBalatroClient(seed="STOCH_DET_PARITY")
    c_det.start_run(deck="b_plasma", stake=8, seed="STOCH_DET_PARITY")
    c_det._vouchers.append("v_observatory")
    c_det._add_consumable("c_mercury")
    c_det._add_joker("j_blueprint", edition="foil")
    c_det._add_joker("j_baron", edition="holo")
    c_det._add_joker("j_baseball", edition="polychrome")
    c_det._add_joker("j_mime")
    c_det._add_joker("j_bull")
    c_det._money = 30
    c_det.select_blind()
    played = [_card(1, "Queen", "Spades", enhancement="m_glass", seal="Red"), _card(2, "Queen", "Hearts", edition="foil")]
    held = [_card(3, "King", "Clubs", enhancement="m_steel", seal="Red"), _card(4, "2", "Diamonds")]
    st_det = c_det.get_state(_reveal_hidden=True)
    hname, sc_cards, p_hands = evaluate_poker_hand(played)
    sr_ref = score_hand(st_det, played, held, st_det.jokers)
    pts_samp, _ = c_det._score_hand_sampled(
        st_det, played, held, st_det.jokers, hname, sc_cards, p_hands, post_blind_money=st_det.money, boss_triggered=False
    )
    assert sr_ref.min_score == sr_ref.max_score
    assert pts_samp == float(sr_ref.min_score)


def test_balatro_101o_verified_quirks_and_keyed_rng_contracts() -> None:
    """Verify 1.0.1o Lua-confirmed rules (not_allowed ticks Ice Cream/Seltzer/Loyalty, tag_boss sets boss_rerolled, keyed_rng contracts)."""
    # 1. not_allowed hand on The Psychic still ticks Ice Cream, Seltzer, and Loyalty Card (state_events.lua:523, 1068-1075)
    c = HeadlessBalatroClient(seed="NOT_ALLOWED_TICK_01")
    c.start_run(deck="b_yellow", stake=8, seed="NOT_ALLOWED_TICK_01")
    c._blind_choices["Boss"] = {"key": "bl_psychic", "name": "The Psychic", "state": "Select", "chips_needed": 100_000}
    c._blind_on_deck = "Boss"
    j_lc = c._add_joker("j_loyalty_card")
    j_sz = c._add_joker("j_selzer")
    j_ic = c._add_joker("j_ice_cream")
    assert j_lc and j_sz and j_ic
    c.select_blind()
    c._hand = [_card(1, "Ace", "Spades"), _card(2, "King", "Hearts")]
    st = c.play([1])  # < 5 cards on Psychic -> not_allowed!
    assert st.chips == 0.0
    assert j_lc.ability["loyalty_remaining"] == 4
    assert j_sz.ability["extra"] == 9
    assert j_ic.ability["extra"]["chips"] == 95

    # 2. keyed_rng=True isolates Ante 2 shop & boss even when Ante 1 plays stochastic Lucky/Bloodstone hands differently
    seed = "KEYED_STOCH_ISO_01"
    c1 = HeadlessBalatroClient(seed=seed, keyed_rng=True)
    c2 = HeadlessBalatroClient(seed=seed, keyed_rng=True)
    c1.start_run(deck="b_yellow", stake=1, seed=seed)
    c2.start_run(deck="b_yellow", stake=1, seed=seed)
    c1._add_joker("j_bloodstone")
    c2._add_joker("j_bloodstone")
    c1.select_blind()
    c2.select_blind()
    # Diverge combat RNG in c1 by playing a Bloodstone/Lucky hand, whereas c2 skips directly to win
    c1._hand = [_card(1, "Ace", "Hearts", enhancement="m_lucky"), _card(2, "2", "Clubs")]
    c1.play([1])
    c1._chips = 999999.0
    c1._finish_blind_win()
    c2._chips = 999999.0
    c2._finish_blind_win()
    s1 = c1.cash_out()
    s2 = c2.cash_out()
    assert [it.key for it in s1.shop_jokers] == [it.key for it in s2.shop_jokers]
    assert [b.key for b in s1.shop_boosters] == [b.key for b in s2.shop_boosters]
