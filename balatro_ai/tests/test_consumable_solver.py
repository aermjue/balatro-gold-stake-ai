"""Domain tests for `consumable_solver` (in-round, shop, and booster pack decisions)."""
from __future__ import annotations

import itertools
from typing import List, Optional

from balatro_ai.engine.cards import BlindInfo, GameState, HandInfo, JokerCard, PlayingCard, ShopItem
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver.consumable_solver import infer_primary_hand_and_suit, solve_pack
from balatro_ai.solver.deck_sim import _synth_standard_deck
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver.joker_order import optimize_play_and_joker_order
from balatro_ai.solver.shop_solver import _weakest_sellable_joker, solve_blind_select, solve_shop
from balatro_ai.tests.conftest import _base_state, _card, base_state, make_card, make_joker


def test_solve_pack_bug_fixes() -> None:
    from balatro_ai.engine.cards import ConsumableCard

    # 1. Hermit scales with cash ($0/$2 -> pick Chariot over Hermit; $18 -> pick Hermit)
    st = _base_state(ante=2, money=2)
    st.state_name = "TAROT_PACK"
    st.pack_type = "TAROT_PACK"
    st.hand = [_card(1, "King", "Spades"), _card(2, "9", "Hearts"), _card(3, "4", "Clubs")]
    st.pack_cards = [
        {"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "min_highlighted": 0, "max_highlighted": 0},
        {"index": 2, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "min_highlighted": 1, "max_highlighted": 1},
    ]
    assert solve_pack(st).index == 2
    st.money = 0
    st.pack_cards = [{"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "min_highlighted": 0, "max_highlighted": 0}]
    assert solve_pack(st).action == "pack_skip"
    st.money = 18
    st.pack_cards = [
        {"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "min_highlighted": 0, "max_highlighted": 0},
        {"index": 2, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "min_highlighted": 1, "max_highlighted": 1},
    ]
    assert solve_pack(st).index == 1

    # 2. Temperance at 0 sell cost skips instead of empty-spinning
    st_t = _base_state(ante=1, money=5)
    st_t.state_name = "TAROT_PACK"
    st_t.pack_type = "TAROT_PACK"
    st_t.pack_cards = [{"index": 1, "key": "c_temperance", "set": "Tarot", "name": "Temperance", "min_highlighted": 0, "max_highlighted": 0}]
    assert solve_pack(st_t).action == "pack_skip"

    # 3. Full-slot The Soul sells weakest non-Eternal < rarity 4 joker; skips when all Eternal
    st_soul = _base_state(ante=3, money=10)
    st_soul.state_name = "SPECTRAL_PACK"
    st_soul.pack_type = "SPECTRAL_PACK"
    st_soul.jokers = [
        JokerCard(index=1, sort_id=1, key="j_hologram", name="Hologram", rarity=2, eternal=True),
        JokerCard(index=2, sort_id=2, key="j_constellation", name="Constellation", rarity=2, eternal=True),
        JokerCard(index=3, sort_id=3, key="j_green_joker", name="Green Joker", rarity=1, eternal=True),
        JokerCard(index=4, sort_id=4, key="j_square", name="Square Joker", rarity=1, eternal=True),
        JokerCard(index=5, sort_id=5, key="j_joker", name="Joker", rarity=1, eternal=False, can_sell=True),
    ]
    st_soul.pack_cards = [
        {"index": 1, "key": "c_soul", "set": "Spectral", "name": "The Soul", "min_highlighted": 0, "max_highlighted": 0, "can_select": False, "can_use": False}
    ]
    dec_soul = solve_pack(st_soul)
    assert dec_soul.action == "sell_joker" and dec_soul.index == 5
    st_soul.jokers[4].eternal = True
    assert solve_pack(st_soul).action == "pack_skip"

    # Negative non-Eternal joker at 6/6 must NOT be sold for slot-freeing swap (frees 0 slots)
    st_soul.jokers.append(
        JokerCard(index=6, sort_id=6, key="j_sly", name="Sly Joker", rarity=1, edition="negative", eternal=False, can_sell=True)
    )
    st_soul.joker_slots = 6
    assert solve_pack(st_soul).action == "pack_skip"

    # 3b. Real HeadlessBalatroClient 5/5 The Soul round-trip: sell_joker refreshes c_soul can_select -> Legendary created
    from balatro_ai.sim.env import HeadlessBalatroClient

    hc = HeadlessBalatroClient(seed="SOUL_RT_01")
    hc.start_run(deck="b_yellow", stake=8, seed="SOUL_RT_01")
    for jk in ("j_hologram", "j_constellation", "j_green_joker", "j_square", "j_joker"):
        hc._add_joker(jk)
    hc._state_name = "SPECTRAL_PACK"
    hc._pack_type = "SPECTRAL_PACK"
    hc._pack_choices_left = 1
    hc._return_state_after_pack = "SHOP"
    hc._pack_cards = [
        {"index": 1, "sort_id": 9901, "key": "c_soul", "set": "Spectral", "name": "The Soul", "min_highlighted": 0, "max_highlighted": 0, "can_select": False, "can_use": False}
    ]
    dec_rt1 = solve_pack(hc.get_state())
    assert dec_rt1.action == "sell_joker" and dec_rt1.index == 5
    st_rt2 = hc.sell_joker(dec_rt1.index)
    assert st_rt2.pack_cards[0]["can_select"] is True
    dec_rt2 = solve_pack(st_rt2)
    assert dec_rt2.action == "pack_select" and dec_rt2.index == 1
    st_rt3 = hc.pack_select(dec_rt2.index, dec_rt2.targets)
    assert any(j.rarity == 4 for j in st_rt3.jokers)

    # 4. Full-slot consumable/joker generators skip instead of wasting pack
    st_full = _base_state(ante=2, money=10)
    st_full.state_name = "TAROT_PACK"
    st_full.pack_type = "TAROT_PACK"
    st_full.consumables = [
        ConsumableCard(index=1, sort_id=11, key="c_pluto", set="Planet", name="Pluto"),
        ConsumableCard(index=2, sort_id=12, key="c_mercury", set="Planet", name="Mercury"),
    ]
    st_full.jokers = [JokerCard(index=i, sort_id=i, key="j_joker", name="Joker", rarity=1) for i in range(1, 6)]
    st_full.last_tarot_planet = "c_hermit"
    st_full.pack_cards = [
        {"index": 1, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "min_highlighted": 0, "max_highlighted": 0},
        {"index": 2, "key": "c_high_priestess", "set": "Tarot", "name": "The High Priestess", "min_highlighted": 0, "max_highlighted": 0},
        {"index": 3, "key": "c_fool", "set": "Tarot", "name": "The Fool", "min_highlighted": 0, "max_highlighted": 0},
        {"index": 4, "key": "c_judgement", "set": "Tarot", "name": "Judgement", "min_highlighted": 0, "max_highlighted": 0},
    ]
    assert solve_pack(st_full).action == "pack_skip"

    # 5. Ankh skips junk/perishable single joker, accepts worthy core joker
    st_ankh = _base_state(ante=2, money=10)
    st_ankh.state_name = "SPECTRAL_PACK"
    st_ankh.pack_type = "SPECTRAL_PACK"
    st_ankh.pack_cards = [{"index": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "min_highlighted": 0, "max_highlighted": 0}]
    st_ankh.jokers = [JokerCard(index=1, sort_id=1, key="j_joker", name="Joker", rarity=1)]
    assert solve_pack(st_ankh).action == "pack_skip"
    st_ankh.jokers = [JokerCard(index=1, sort_id=1, key="j_hologram", name="Hologram", rarity=2, perishable=True)]
    assert solve_pack(st_ankh).action == "pack_skip"
    st_ankh.jokers = [JokerCard(index=1, sort_id=1, key="j_hologram", name="Hologram", rarity=2, perishable=False)]
    assert solve_pack(st_ankh).action == "pack_select"


def test_module2_consumable_and_pack_upgrades() -> None:
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import _pick_targets_for_consumable, decide_in_round_consumable

    # 1. c_chariot lands on held card (never the planned Pair play!); c_hermit pops for Bull score deficit
    st = _base_state(ante=2, money=10)
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=200)
    st.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "4", "Clubs"), _card(4, "7", "Diamonds"),
    ]
    st.consumables = [
        ConsumableCard(index=1, sort_id=101, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True)
    ]
    dec_ch = decide_in_round_consumable(st)
    assert dec_ch is not None and dec_ch.action == "use" and dec_ch.targets is not None
    assert dec_ch.targets[0] in (3, 4)

    st_bull = _base_state(ante=2, money=10)
    st_bull.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=150)
    st_bull.hands_left = 1
    st_bull.discards_left = 0
    st_bull.jokers = [JokerCard(index=1, key="j_bull", name="Bull", rarity=2, ability={"extra": 2})]
    st_bull.hand = [_card(1, "King", "Spades"), _card(2, "Queen", "Hearts"), _card(3, "9", "Clubs"), _card(4, "4", "Diamonds")]
    st_bull.consumables = [
        ConsumableCard(index=1, sort_id=102, key="c_hermit", set="Tarot", name="The Hermit", min_highlighted=0, max_highlighted=0, can_use=True)
    ]
    dec_bull = decide_in_round_consumable(st_bull)
    assert dec_bull is not None and dec_bull.action == "use" and dec_bull.index == 1

    # 2. c_medium targets card about to be discarded when solve_hand chooses discard
    st_med = _base_state(ante=2, money=10)
    st_med.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=900)
    st_med.hands_left = 1
    st_med.discards_left = 1
    st_med.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Spades"), _card(3, "Queen", "Spades"), _card(4, "9", "Spades"),
        _card(5, "2", "Clubs"), _card(6, "4", "Diamonds"), _card(7, "6", "Hearts"), _card(8, "8", "Clubs"),
    ]
    hdec_med = solve_hand(st_med)
    assert hdec_med.action == "discard"
    st_med.consumables = [
        ConsumableCard(index=1, sort_id=103, key="c_medium", set="Spectral", name="Medium", min_highlighted=1, max_highlighted=1, can_use=True)
    ]
    dec_med = decide_in_round_consumable(st_med)
    assert dec_med is not None and dec_med.targets is not None and dec_med.targets[0] in set(hdec_med.card_indices)

    # 3. _pick_targets_for_consumable protects Wee 2s from Hanged Man; Standard Pack selects m_lucky for Lucky Cat
    st_wee = _base_state(ante=2, money=10)
    st_wee.jokers = [JokerCard(index=1, key="j_wee", name="Wee Joker", rarity=3)]
    st_wee.hand = [_card(1, "2", "Spades"), _card(2, "7", "Hearts"), _card(3, "8", "Clubs")]
    hm_tgts = _pick_targets_for_consumable("c_hanged_man", 1, 2, st_wee)
    assert hm_tgts is not None and 1 not in hm_tgts

    st_lc = _base_state(ante=3, money=10)
    st_lc.state_name = "STANDARD_PACK"
    st_lc.pack_type = "STANDARD_PACK"
    st_lc.jokers = [JokerCard(index=1, key="j_lucky_cat", name="Lucky Cat", rarity=2)]
    st_lc.pack_cards = [
        {"index": 1, "set": "Enhanced", "key": "m_lucky", "rank": "King", "suit": "Spades", "enhancement": "m_lucky", "can_select": True}
    ]
    assert solve_pack(st_lc).action == "pack_select"


def test_consumable_rank_tiebreaker_prefers_k_q_over_j_10() -> None:
    from balatro_ai.solver.consumable_solver import _card_copy_quality, _pick_targets_for_consumable

    st = _base_state(deck="b_yellow", ante=6, money=50)
    c10 = _card(1, "10", "Hearts")
    cj = _card(2, "Jack", "Hearts")
    cq = _card(3, "Queen", "Hearts")
    ck = _card(4, "King", "Hearts")
    ck_red = _card(4, "King", "Spades", seal="Red")
    c2 = _card(5, "2", "Clubs")
    st.hand = [c10, cj, cq, ck, c2]

    assert _card_copy_quality(ck, st, "Hearts") > _card_copy_quality(cq, st, "Hearts")
    assert _card_copy_quality(cq, st, "Hearts") > _card_copy_quality(cj, st, "Hearts")
    assert _card_copy_quality(cj, st, "Hearts") > _card_copy_quality(c10, st, "Hearts")

    emp = _pick_targets_for_consumable("c_empress", 1, 2, st)
    assert emp == [ck.index, cq.index]

    st.hand = [c10, cj, cq, ck_red, c2]
    death = _pick_targets_for_consumable("c_death", 2, 2, st)
    assert death == [c2.index, ck_red.index]


def test_phase_a_pillars_pack_swap_and_headless_parity() -> None:
    from balatro_ai.sim.env import run_headless_game
    from balatro_ai.solver.shop_solver import _count_pillars, evaluate_pack_joker_swap

    assert callable(run_headless_game)

    # 1. 1-steel j_steel_joker (1.2x) is NOT counted as an xmult pillar; 2-steel (1.4x) IS
    st_st = _base_state(ante=5, money=20)
    sj = JokerCard(index=1, key="j_steel_joker", name="Steel Joker", rarity=2, ability={"extra": 0.2})
    st_st.jokers = [sj]
    st_st.full_deck[0].enhancement = "m_steel"
    assert _count_pillars(st_st.jokers, "Pair", ante=5, state=st_st)["xmult"] == 0
    st_st.full_deck[1].enhancement = "m_steel"
    assert _count_pillars(st_st.jokers, "Pair", ante=5, state=st_st)["xmult"] == 1

    # 2. 5/5 Buffoon Pack swaps weakest non-core joker cleanly and never trades Acrobat for Swashbuckler
    st_bp = _base_state(ante=5, money=40)
    st_bp.stake = 1
    st_bp.state_name = "BUFFOON_PACK"
    st_bp.pack_type = "BUFFOON_PACK"
    st_bp.hands["Pair"] = HandInfo(name="Pair", level=10, chips=155, mult=11, l_chips=15, l_mult=1, played=14, visible=True)
    st_bp.jokers = [
        JokerCard(index=1, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, sell_cost=1, ability={"mult": 4}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 12}),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
    ]
    swash_card = {"index": 1, "key": "j_swashbuckler", "name": "Swashbuckler", "rarity": 1, "set": "Joker", "can_select": True}
    cav_card = {"index": 2, "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "set": "Joker", "can_select": True, "ability": {"extra": {"Xmult": 3}}}
    d_sw, v_sw = evaluate_pack_joker_swap(swash_card, st_bp)
    assert v_sw is None or v_sw.index != 1 or d_sw < 0.0
    d_cv, v_cv = evaluate_pack_joker_swap(cav_card, st_bp)
    assert v_cv is not None and v_cv.index == 2 and d_cv > 0.0


def test_green_stake_g10_root_cause_fixes() -> None:
    """Regression suite for G10 fixes (Stencil open-slot Buffoon swap, A8 Violet Vessel Director's Cut save/buy, Bull imminent-death Big Blind reroll, Ancient never downgraded to Clever, Caino Hanged Man face targeting, Red Card never skips Temperance)."""
    from balatro_ai.solver.consumable_solver import _pick_targets_for_consumable, solve_pack
    from balatro_ai.solver.shop_solver import solve_shop

    # 1. [031227] Joker Stencil with 2 open slots in Buffoon Pack swaps Seeing Double -> Blackboard instead of skipping!
    st_stbb = _base_state(deck="b_yellow", ante=7, money=40)
    st_stbb.stake = 3
    st_stbb.state_name = "BUFFOON_PACK"
    st_stbb.pack_type = "BUFFOON_PACK"
    st_stbb.pack_choices_left = 1
    st_stbb.joker_slots = 5
    st_stbb.blind_on_deck = "Small"
    st_stbb.hands["Two Pair"] = HandInfo(name="Two Pair", level=10, chips=200, mult=11, l_chips=20, l_mult=1, played=25, visible=True)
    st_stbb.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 60000},
        "Big": {"state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 180000},
    }
    st_stbb.jokers = [
        JokerCard(index=1, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 40}),
        JokerCard(index=2, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4, ability={"x_mult": 3}),
        JokerCard(index=3, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
    ]
    st_stbb.pack_cards = [
        {"index": 1, "key": "j_burglar", "set": "Joker", "name": "Burglar", "rarity": 2, "cost": 6, "can_select": True},
        {"index": 2, "key": "j_riff_raff", "set": "Joker", "name": "Riff-raff", "rarity": 1, "cost": 6, "can_select": True},
        {"index": 3, "key": "j_blackboard", "set": "Joker", "name": "Blackboard", "rarity": 2, "cost": 6, "ability": {"extra": 3}, "can_select": True},
    ]
    pdec_stbb = solve_pack(st_stbb)
    assert pdec_stbb.action in ("sell_joker", "pack_select"), f"Stencil+Trousers+SeeingDouble must take/swap into Blackboard instead of skipping! Got {pdec_stbb}"

    # 2. [030705] A8 Violet Vessel (600k) with Director's Cut ($10) on shelf & 240k build: save at $8, buy at $12!
    st_vv_save = _base_state(deck="b_yellow", ante=8, money=8)
    st_vv_save.stake = 3
    st_vv_save.state_name = "SHOP"
    st_vv_save.reroll_cost = 5
    st_vv_save.blind_on_deck = "Small"
    st_vv_save.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=40, visible=True)
    st_vv_save.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 100000},
        "Big": {"state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000},
    }
    st_vv_save.jokers = [
        JokerCard(index=1, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 23}),
        JokerCard(index=2, key="j_half", name="Half Joker", edition="foil", rarity=1, sell_cost=4, ability={"mult": 20}),
        JokerCard(index=3, key="j_duo", name="The Duo", edition="negative", rarity=3, sell_cost=4, ability={"Xmult": 2, "type": "Pair"}),
        JokerCard(index=4, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_vv_save.shop_jokers = [ShopItem(index=1, sort_id=995, key="j_abstract", set="Joker", name="Abstract Joker", cost=4, rarity=1)]
    st_vv_save.shop_vouchers = [ShopItem(index=1, sort_id=996, key="v_directors_cut", set="Voucher", name="Director's Cut", cost=10)]
    dec_vv8 = solve_shop(st_vv_save)
    assert dec_vv8.action == "next_round", f"At $8 in A8 facing 600k Violet Vessel with Director's Cut ($10) on shelf, must save cash! Got {dec_vv8}"
    st_vv_save.money = 12
    dec_vv12 = solve_shop(st_vv_save)
    assert dec_vv12.action == "buy_voucher", f"At $12 in A8 facing 600k Violet Vessel with Director's Cut ($10) on shelf, must buy voucher immediately! Got {dec_vv12}"

    # 3. [031800] A8 Big Blind (150k) with Bull at $50 cash and 0% survival (60k/150k) MUST reroll instead of dying with $50!
    st_b8 = _base_state(deck="b_yellow", ante=8, money=50)
    st_b8.stake = 3
    st_b8.state_name = "SHOP"
    st_b8.reroll_cost = 8
    st_b8.blind_on_deck = "Big"
    st_b8.hands["Pair"] = HandInfo(name="Pair", level=11, chips=160, mult=12, l_chips=15, l_mult=1, played=32, visible=True)
    st_b8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Select", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000},
    }
    st_b8.jokers = [
        JokerCard(index=1, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 70, "chip_mod": 5}}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.92, "extra": 0.01}),
        JokerCard(index=5, key="j_even_steven", name="Even Steven", rarity=1, sell_cost=2),
    ]
    dec_b8 = solve_shop(st_b8)
    assert dec_b8.action == "reroll", f"A8 Big Blind with Bull at $50 & 0% survival must reroll instead of dying hoarding $50! Got {dec_b8}"

    # 4. [025430] Canio + c_hanged_man MUST target Face cards (K/Q) to scale Canio +1x each!
    st_cn = _base_state(deck="b_yellow", ante=4, money=20)
    st_cn.stake = 3
    st_cn.jokers = [JokerCard(index=1, key="j_caino", name="Canio", rarity=4, sell_cost=10, ability={"caino_xmult": 1.0, "extra": 1.0})]
    st_cn.hand = [
        _card(1, "2", "Clubs"),
        _card(2, "3", "Diamonds"),
        _card(3, "King", "Hearts"),
        _card(4, "Queen", "Spades"),
        _card(5, "7", "Clubs"),
    ]
    hm_tgts = _pick_targets_for_consumable("c_hanged_man", 1, 2, st_cn)
    assert hm_tgts is not None and set(hm_tgts) == {3, 4}, f"Canio + Hanged Man must destroy King & Queen! Got {hm_tgts}"

    # 5. [031751] Red Card (+12 mult) in A5 Arcana Pack MUST take Temperance (+$15+) instead of skipping for +3 Mult!
    st_rc_t = _base_state(deck="b_yellow", ante=5, money=12)
    st_rc_t.stake = 3
    st_rc_t.state_name = "ARCANA_PACK"
    st_rc_t.pack_type = "ARCANA_PACK"
    st_rc_t.pack_choices_left = 1
    st_rc_t.jokers = [
        JokerCard(index=1, key="j_red_card", name="Red Card", rarity=1, sell_cost=3, ability={"mult": 12}),
        JokerCard(index=2, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=3),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=3),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=4, ability={"x_mult": 1.9}),
    ]
    st_rc_t.pack_cards = [
        {"index": 1, "key": "c_star", "set": "Tarot", "name": "The Star", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
        {"index": 2, "key": "c_temperance", "set": "Tarot", "name": "Temperance", "can_select": True},
    ]
    pdec_rct = solve_pack(st_rc_t)
    assert pdec_rct.action == "pack_select" and pdec_rct.index == 2, f"Red Card (+12) must take +$18 Temperance over +3 Mult skip! Got {pdec_rct}"


def test_green_stake_g27_root_cause_fixes() -> None:
    """Regression suite for G27 2-step ban leak, Bootstraps paralysis, Invisible Joker, A2 Campfire/reroll, and A4 Hologram."""
    from balatro_ai.solver.consumable_solver import solve_pack

    # 1. [G26-08] A7 R18 Square+Supernova+CardSharp+Duo+Acrobat MUST NOT swap Acrobat -> Popcorn even via 2-step knapsack!
    st_ac08 = _base_state(deck="b_yellow", ante=7, money=54)
    st_ac08.stake = 3
    st_ac08.round = 18
    st_ac08.state_name = "SHOP"
    st_ac08.reroll_cost = 5
    st_ac08.vouchers = ["v_telescope"]
    st_ac08.hands["Pair"] = HandInfo(name="Pair", level=11, chips=160, mult=12, l_chips=15, l_mult=1, played=34, visible=True)
    st_ac08.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 60000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Upcoming", "chips_needed": 120000},
    }
    st_ac08.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 100, "chip_mod": 4}}),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3.0}),
    ]
    st_ac08.shop_jokers = [
        ShopItem(index=1, sort_id=9701, key="j_popcorn", set="Joker", name="Popcorn", cost=5, rarity=1, ability={"mult": 20}),
        ShopItem(index=2, sort_id=9702, key="c_mercury", set="Planet", name="Mercury", cost=3),
    ]
    dec_ac08 = solve_shop(st_ac08)
    assert not (dec_ac08.action == "sell_joker" and dec_ac08.index == 5 and dec_ac08.buy_after_sell_key == "j_popcorn"), (
        f"2-step knapsack MUST NOT bypass ban and swap permanent 3x Acrobat -> melting Popcorn! Got {dec_ac08}"
    )

    # 2. [G26-14] A2 R3 $4 holding Campfire + overkill board (4.8k vs 1.8k Boss) MUST NOT cycle $3 Neptune down to $2!
    st_cf14 = _base_state(deck="b_yellow", ante=2, money=4)
    st_cf14.stake = 3
    st_cf14.round = 3
    st_cf14.state_name = "SHOP"
    st_cf14.reroll_cost = 5
    st_cf14.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_manacle", "name": "The Manacle", "state": "Upcoming", "chips_needed": 1800},
    }
    st_cf14.jokers = [
        JokerCard(index=1, key="j_arrowhead", name="Arrowhead", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_faceless", name="Faceless Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_droll", name="Droll Joker", rarity=1, sell_cost=2, ability={"t_mult": 10, "type": "Flush"}),
        JokerCard(index=4, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 6}),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.0}),
    ]
    st_cf14.shop_jokers = [
        ShopItem(index=1, sort_id=9703, key="c_neptune", set="Planet", name="Neptune", cost=3),
    ]
    dec_cf14 = solve_shop(st_cf14)
    assert "Campfire" not in (dec_cf14.reason or ""), (
        f"A2 overkill board at $4 MUST NOT burn seed money cycling temporary Campfire! Got {dec_cf14}"
    )

    # 3. [G26-06] A2 R3 $9 holding Scholar+Sock+Mad+Vampire MUST NOT paid-reroll $5 down to $4!
    st_rr06 = _base_state(deck="b_yellow", ante=2, money=9)
    st_rr06.stake = 3
    st_rr06.round = 3
    st_rr06.state_name = "SHOP"
    st_rr06.reroll_cost = 5
    st_rr06.hands["Two Pair"] = HandInfo(name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=4, visible=True)
    st_rr06.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 1800},
    }
    st_rr06.jokers = [
        JokerCard(index=1, key="j_scholar", name="Scholar", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_mad", name="Mad Joker", rarity=1, sell_cost=2, ability={"t_mult": 10, "type": "Two Pair"}),
        JokerCard(index=4, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.0}),
    ]
    st_rr06.shop_jokers = []
    dec_rr06 = solve_shop(st_rr06)
    assert dec_rr06.action != "reroll", (
        f"A2 R3 at $9 MUST NOT paid-reroll $5 into $4 (unable to buy a $5/$6 Joker)! Got {dec_rr06}"
    )

    # 4. [G26-20] A5 R13 $56 Buffoon Pack [Shortcut, Invisible Joker] holding Business Card + Card Sharp + Ramen MUST take Invisible Joker!
    st_inv20 = _base_state(deck="b_yellow", ante=5, money=52)
    st_inv20.stake = 3
    st_inv20.round = 13
    st_inv20.state_name = "BUFFOON_PACK"
    st_inv20.pack_type = "BUFFOON_PACK"
    st_inv20.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=14, visible=True)
    st_inv20.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_water", "name": "The Water", "state": "Upcoming", "chips_needed": 40000},
    }
    st_inv20.jokers = [
        JokerCard(index=1, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Flush"}),
        JokerCard(index=2, key="j_business", name="Business Card", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.85}),
    ]
    st_inv20.pack_cards = [
        {"index": 1, "key": "j_shortcut", "set": "Joker", "name": "Shortcut", "rarity": 2, "cost": 7, "can_select": False},
        {"index": 2, "key": "j_invisible", "set": "Joker", "name": "Invisible Joker", "rarity": 3, "cost": 8, "can_select": False},
    ]
    pdec_inv20 = solve_pack(st_inv20)
    assert pdec_inv20.action == "sell_joker" and pdec_inv20.index in (1, 2), (
        f"A5 Buffoon Pack with Card Sharp+Ramen+Bootstraps MUST swap Business/Crafty -> Invisible Joker! Got {pdec_inv20}"
    )

    # 5. [G26-03] A5 R14 $45 Bootstraps+Blueprint+Ramen+Photograph facing 40k Boss (pwr=25k) MUST reroll instead of freezing!
    st_bs03 = _base_state(deck="b_yellow", ante=5, money=45)
    st_bs03.stake = 3
    st_bs03.round = 14
    st_bs03.state_name = "SHOP"
    st_bs03.reroll_cost = 5
    st_bs03.vouchers = ["v_overstock_norm", "v_grabber"]
    st_bs03.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_arm", "name": "The Arm", "state": "Select", "chips_needed": 40000},
    }
    st_bs03.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
    ]
    st_bs03.shop_jokers = []
    dec_bs03 = solve_shop(st_bs03)
    assert dec_bs03.action == "reroll", (
        f"A5 Pre-Boss threatened Bootstraps build at $45 MUST reroll $5 instead of freezing! Got {dec_bs03}"
    )

    # 6. [G26-13] A4 R11 $7 (0 strong xMult, The Needle 8k, overkill pwr=24k) MUST buy $5 j_hologram!
    st_hl13 = _base_state(deck="b_yellow", ante=4, money=7)
    st_hl13.stake = 3
    st_hl13.round = 11
    st_hl13.state_name = "SHOP"
    st_hl13.reroll_cost = 6
    st_hl13.vouchers = ["v_clearance_sale"]
    st_hl13.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=18, visible=True)
    st_hl13.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 8000},
    }
    st_hl13.jokers = [
        JokerCard(index=1, key="j_even_steven", name="Even Steven", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_riff_raff", name="Riff-raff", rarity=1, edition="foil", sell_cost=4),
        JokerCard(index=3, key="j_ice_cream", name="Ice Cream", rarity=1, edition="negative", sell_cost=3, ability={"extra": {"chips": 80, "chip_mod": 5}}),
        JokerCard(index=4, key="j_joker", name="Joker", rarity=1, sell_cost=1),
        JokerCard(index=5, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=6, key="j_odd_todd", name="Odd Todd", rarity=1, edition="holo", sell_cost=3),
    ]
    st_hl13.joker_slots = 6
    st_hl13.shop_jokers = [
        ShopItem(index=1, sort_id=9704, key="j_hologram", set="Joker", name="Hologram", cost=5, rarity=2, ability={"x_mult": 1.0, "extra": 0.25}),
    ]
    dec_hl13 = solve_shop(st_hl13)
    assert dec_hl13.action == "sell_joker" and dec_hl13.buy_after_sell_key == "j_hologram", (
        f"A4 Pre-Boss Needle (0 strong xMult, overkill board) MUST buy $5 Hologram! Got {dec_hl13}"
    )


def test_consumable_solver_phase1_to_3_regressions() -> None:
    """Phase 1-3 consumable_solver regressions:
    1. Cerulean Bell + c_justice forced-card guard
    2. Mega Pack + Red Card Pick-1 value (doesn't misattribute skip across whole pack)
    """
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable

    # 1. Cerulean Bell + c_justice forced-card guard
    st_cb_cons = base_state(deck="b_yellow", ante=8, money=10, stake=3)
    st_cb_cons.hands_left = 2
    st_cb_cons.discards_left = 0
    st_cb_cons.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=8000, boss=True)
    st_cb_cons.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
    st_cb_cons.jokers = [make_joker("j_green_joker", index=1, ability={"mult": 20})]
    st_cb_cons.hand = [
        make_card("3", "Clubs", index=1, forced_selection=True),
        _card(2, "Ace", "Spades"), _card(3, "Ace", "Hearts"), _card(4, "7", "Diamonds"),
        _card(5, "9", "Clubs"), _card(6, "10", "Hearts"), _card(7, "Jack", "Spades"), _card(8, "2", "Diamonds"),
    ]
    st_cb_cons.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    cdec_cb = decide_in_round_consumable(st_cb_cons)
    if cdec_cb is not None and cdec_cb.action == "use":
        assert cdec_cb.targets == [1], f"Cerulean Bell + c_justice must ONLY target forced card [1], got {cdec_cb}"

    # 2. Mega Pack + Red Card: Pick 1 (pack_choices_left=2) takes high-value Hermit (+$20) instead of skipping whole pack
    st_mr = base_state(deck="b_yellow", ante=4, money=20, stake=3, state_name="ARCANA_PACK")
    st_mr.pack_type = "ARCANA_PACK"
    st_mr.pack_choices_left = 2
    st_mr.jokers = [
        make_joker("j_red_card", index=1, sell_cost=3, ability={"mult": 12}),
        make_joker("j_cavendish", index=2, sell_cost=2),
    ]
    st_mr.pack_cards = [
        {"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
        {"index": 2, "key": "c_star", "set": "Tarot", "name": "The Star", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
        {"index": 3, "key": "c_moon", "set": "Tarot", "name": "The Moon", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
        {"index": 4, "key": "c_sun", "set": "Tarot", "name": "The Sun", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
    ]
    pdec_mr = solve_pack(st_mr)
    assert pdec_mr.action == "pack_select" and pdec_mr.index == 1, (
        f"Mega Pack + Red Card Pick 1 MUST select +$20 Hermit (can still skip Pick 2)! Got {pdec_mr}"
    )


def test_consumable_solver_gate2_edge_cases() -> None:
    """Gate 2 regressions:
    1. j_vagabond (money=3, ante=3, stake=3) holding c_hermit must NOT use c_hermit in shop.
    2. j_drivers_license (15 enhanced cards) + j_red_card with c_empress in pack must pick c_empress.
    3. decide_shop_consumable sells a filler consumable when $1 short of shelf j_blueprint (open slot).
    """
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_shop_consumable

    # 1. Vagabond protection: money=3 <= $4 -> never use Hermit in shop
    st_vag = base_state(deck="b_yellow", ante=3, money=3, stake=3, state_name="SHOP")
    st_vag.jokers = [
        make_joker("j_vagabond", index=1),
        make_joker("j_green_joker", index=2, ability={"mult": 18}),
    ]
    st_vag.consumables = [
        ConsumableCard(index=1, sort_id=9101, key="c_hermit", set="Tarot", name="The Hermit", sell_cost=1, can_use=True),
    ]
    cdec_vag = decide_shop_consumable(st_vag)
    assert cdec_vag is None or cdec_vag.action != "use", f"Vagabond at $3 must NOT use c_hermit! Got {cdec_vag}"

    # 2. Driver's License (15/16 enhanced) + Red Card in Arcana Pack picks c_empress (15 -> 17 enhanced = 3x!)
    st_dl = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="ARCANA_PACK")
    st_dl.pack_type = "ARCANA_PACK"
    st_dl.pack_choices_left = 1
    for i in range(15):
        st_dl.full_deck[i].enhancement = "m_mult"
    st_dl.hand = list(st_dl.full_deck[15:23])
    for idx_h, hc in enumerate(st_dl.hand, start=1):
        hc.index = idx_h
        hc.sort_id = 100 + idx_h
    st_dl.jokers = [
        make_joker("j_drivers_license", index=1, ability={"driver_tally": 15}),
        make_joker("j_red_card", index=2, ability={"mult": 12}),
    ]
    st_dl.pack_cards = [
        {"index": 1, "key": "c_empress", "set": "Tarot", "name": "The Empress", "min_highlighted": 1, "max_highlighted": 2, "can_select": True},
        {"index": 2, "key": "c_star", "set": "Tarot", "name": "The Star", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
    ]
    pdec_dl = solve_pack(st_dl)
    assert pdec_dl.action == "pack_select" and pdec_dl.index == 1, (
        f"Driver's License at 15/16 enhanced MUST pick c_empress over Red Card skip! Got {pdec_dl}"
    )

    # 3. Sell filler consumable when $1 short of shelf j_blueprint with open joker slot
    st_sell = base_state(deck="b_yellow", ante=4, money=9, stake=3, state_name="SHOP")
    st_sell.joker_slots = 5
    st_sell.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_sell.jokers = [
        make_joker("j_green_joker", index=1, ability={"mult": 24}),
        make_joker("j_cavendish", index=2),
    ]
    st_sell.consumables = [
        ConsumableCard(index=1, sort_id=9102, key="c_lovers", set="Tarot", name="The Lovers", sell_cost=1, min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    st_sell.shop_jokers = [
        ShopItem(index=1, sort_id=9103, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
    ]
    cdec_sell = decide_shop_consumable(st_sell)
    assert cdec_sell is not None and cdec_sell.action == "sell" and cdec_sell.index == 1, (
        f"Must sell filler consumable ($1) when $9 cash is $1 short of $10 Blueprint! Got {cdec_sell}"
    )


def test_g34_soul_open_slot_stencil_guard_and_troubadour_pack_block() -> None:
    """G34 regressions:
    1. [Loss #17] Ante 8 4/5 slots with Joker Stencil (2.0x) winning run MUST NOT pick c_soul into open 5th slot!
    2. [Loss #1] 4/5 slots Two Pair build in BUFFOON_PACK MUST skip j_troubadour (-1 Hand)!
    """
    st_st8 = base_state(deck="b_yellow", ante=8, money=20, stake=3, state_name="ARCANA_PACK")
    st_st8.pack_type = "ARCANA_PACK"
    st_st8.pack_choices_left = 1
    st_st8.blind_on_deck = "Big"
    st_st8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 150000},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Upcoming", "chips_needed": 200000},
    }
    st_st8.hands["Pair"] = HandInfo(name="Pair", level=13, chips=190, mult=14, l_chips=15, l_mult=1, played=35, visible=True)
    st_st8.jokers = [
        make_joker("j_chicot", index=1, sell_cost=10),
        make_joker("j_green_joker", index=2, sell_cost=2, ability={"mult": 54}),
        make_joker("j_stencil", index=3, sell_cost=4, ability={"x_mult": 2.0}),
        make_joker("j_constellation", index=4, sell_cost=3, ability={"x_mult": 2.1}),
    ]
    st_st8.pack_cards = [
        {"index": 1, "key": "c_soul", "set": "Spectral", "name": "The Soul", "can_select": True},
        {"index": 2, "key": "c_star", "set": "Tarot", "name": "The Star", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
    ]
    st_st8.hand = list(st_st8.full_deck[:8])
    for idx_h, hc in enumerate(st_st8.hand, start=1):
        hc.index = idx_h
    pdec_st8 = solve_pack(st_st8)
    assert not (pdec_st8.action == "pack_select" and pdec_st8.index == 1), (
        f"Ante 8 winning Stencil (2.0x) build at 4/5 slots MUST NOT pick c_soul (60%+ chance of 1.0x Legendary halving score)! Got {pdec_st8}"
    )

    st_trb = base_state(deck="b_yellow", ante=4, money=20, stake=3, state_name="BUFFOON_PACK")
    st_trb.pack_type = "BUFFOON_PACK"
    st_trb.pack_choices_left = 1
    st_trb.hands["Two Pair"] = HandInfo(name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=14, visible=True)
    st_trb.jokers = [
        make_joker("j_trousers", index=1, sell_cost=3, ability={"mult": 20}),
        make_joker("j_clever", index=2, sell_cost=2),
    ]
    st_trb.pack_cards = [
        {"index": 1, "key": "j_troubadour", "set": "Joker", "name": "Troubadour", "rarity": 2, "sell_cost": 3, "can_select": True},
    ]
    pdec_trb = solve_pack(st_trb)
    assert pdec_trb.action == "pack_skip", f"Two Pair build MUST skip -1 Hand Troubadour in Buffoon Pack! Got {pdec_trb}"


def test_g36_pack_seeing_double_and_green_joker_vs_hit_the_road_guards() -> None:
    # 1. [G35 Loss #1] Ante 5 5/5 Buffoon Pack with [To Do List(foil), Abstract, Half, Acrobat, Seeing Double]
    #    taking Hologram MUST NOT sell active 2.0x Seeing Double while non-xMult fillers exist!
    st_sd = base_state(deck="b_yellow", ante=5, money=41, stake=3, state_name="BUFFOON_PACK")
    st_sd.pack_type = "BUFFOON_PACK"
    st_sd.pack_choices_left = 1
    st_sd.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=16, visible=True)
    st_sd.blind_on_deck = "Small"
    st_sd.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 40000},
    }
    st_sd.jokers = [
        make_joker("j_todo_list", index=1, sell_cost=3, edition="foil"),
        make_joker("j_abstract", index=2, sell_cost=2),
        make_joker("j_half", index=3, sell_cost=2, ability={"mult": 20}),
        make_joker("j_acrobat", index=4, sell_cost=3),
        make_joker("j_seeing_double", index=5, sell_cost=3),
    ]
    st_sd.pack_cards = [
        {"index": 1, "key": "j_hologram", "set": "Joker", "name": "Hologram", "rarity": 2, "sell_cost": 3, "ability": {"extra": 0.25, "x_mult": 1.0}, "can_select": False},
    ]
    pdec_sd = solve_pack(st_sd)
    assert not (pdec_sd.action == "sell_joker" and pdec_sd.index == 5), (
        f"Must NEVER dump active 2.0x Seeing Double (index 5) for 1.0x Hologram when To Do List / Abstract exist! Got {pdec_sd}"
    )

    # 2. [G35 Loss #12] Ante 6 Pre-Boss Buffoon Pack facing 144k The Wall MUST NOT dump scaled Green Joker (+26m) for 1.0x Hit the Road!
    st_htr = base_state(deck="b_yellow", ante=6, money=32, stake=3, state_name="BUFFOON_PACK")
    st_htr.pack_type = "BUFFOON_PACK"
    st_htr.pack_choices_left = 1
    st_htr.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=13, visible=True)
    st_htr.blind_on_deck = "Boss"
    st_htr.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 144000},
    }
    st_htr.jokers = [
        make_joker("j_shoot_the_moon", index=1, sell_cost=3, edition="foil"),
        make_joker("j_odd_todd", index=2, sell_cost=3, edition="foil"),
        make_joker("j_abstract", index=3, sell_cost=2),
        make_joker("j_green_joker", index=4, sell_cost=2, ability={"mult": 26}),
        make_joker("j_seeing_double", index=5, sell_cost=3),
    ]
    st_htr.pack_cards = [
        {"index": 1, "key": "j_hit_the_road", "set": "Joker", "name": "Hit the Road", "rarity": 3, "sell_cost": 4, "edition": "holo", "ability": {"extra": 0.5, "x_mult": 1.0}, "can_select": False},
    ]
    pdec_htr = solve_pack(st_htr)
    assert not (pdec_htr.action == "sell_joker" and pdec_htr.index == 4), (
        f"Must NEVER dump scaled Green Joker (+26m, index 4) for 1.0x Hit the Road before 144k The Wall! Got {pdec_htr}"
    )


def test_g37_buffoon_pack_campfire_charged_projection_and_hit_the_road_open_block() -> None:
    # 1. [G36 Loss #9] Open-slot Buffoon Pack in Ante 5 Small shop at $34 cash MUST pick Campfire (projected 1.50x+) over expiring Popcorn!
    st_cf = base_state(deck="b_yellow", ante=5, money=34, stake=3, state_name="BUFFOON_PACK")
    st_cf.pack_type = "BUFFOON_PACK"
    st_cf.pack_choices_left = 1
    st_cf.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=16, visible=True)
    st_cf.blind_on_deck = "Small"
    st_cf.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 40000},
    }
    st_cf.jokers = [
        make_joker("j_blue_joker", index=1, sell_cost=2),
        make_joker("j_supernova", index=2, sell_cost=2),
        make_joker("j_half", index=3, sell_cost=2, ability={"mult": 20}),
        make_joker("j_duo", index=4, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_cf.pack_cards = [
        {"index": 1, "key": "j_popcorn", "set": "Joker", "name": "Popcorn", "rarity": 1, "sell_cost": 2, "ability": {"mult": 20, "extra": 4}, "can_select": True},
        {"index": 2, "key": "j_campfire", "set": "Joker", "name": "Campfire", "rarity": 3, "sell_cost": 4, "ability": {"extra": 0.25, "x_mult": 1.0}, "can_select": True},
    ]
    pdec_cf = solve_pack(st_cf)
    assert pdec_cf.action == "pack_select" and pdec_cf.index == 2, (
        f"At $34 cash in Ante 5, Buffoon Pack MUST pick Campfire (index 2) over expiring Popcorn (index 1)! Got {pdec_cf}"
    )

    # 2. [G36 Loss #9] Open-slot Buffoon Pack in Ante 5 with standard 4-Jack deck MUST NOT keep Hit the Road!
    st_htr_o = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="BUFFOON_PACK")
    st_htr_o.pack_type = "BUFFOON_PACK"
    st_htr_o.pack_choices_left = 1
    st_htr_o.jokers = [make_joker("j_stencil", index=1, sell_cost=4)]
    st_htr_o.pack_cards = [
        {"index": 1, "key": "j_hit_the_road", "set": "Joker", "name": "Hit the Road", "rarity": 3, "sell_cost": 4, "ability": {"extra": 0.5, "x_mult": 1.0}, "can_select": True},
    ]
    assert solve_pack(st_htr_o).action == "pack_skip", "Must skip un-trimmed 4-Jack Hit the Road in Ante 5!"


def test_g39_late_vampire_and_troubadour_stm_buffoon_pack_blocks() -> None:
    # 1. [G38 Loss #6] Ante 7 5/5 Buffoon Pack MUST NEVER swap Holo Blue Joker (+10m +104c) -> unscaled 1.0x Vampire!
    st_vp = base_state(deck="b_yellow", ante=7, money=22, stake=3, state_name="BUFFOON_PACK")
    st_vp.pack_type = "BUFFOON_PACK"
    st_vp.pack_choices_left = 1
    st_vp.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=22, visible=True)
    st_vp.blind_on_deck = "Boss"
    st_vp.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 240000},
    }
    st_vp.jokers = [
        make_joker("j_baseball", index=1, sell_cost=4),
        make_joker("j_blackboard", index=2, sell_cost=3),
        make_joker("j_card_sharp", index=3, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_green_joker", index=4, sell_cost=2, ability={"mult": 26}),
        make_joker("j_blue_joker", index=5, sell_cost=4, edition="holo"),
    ]
    st_vp.jokers[1].rarity = 2
    st_vp.jokers[2].rarity = 2
    st_vp.pack_cards = [
        {"index": 1, "key": "j_vampire", "set": "Joker", "name": "Vampire", "rarity": 2, "sell_cost": 3, "ability": {"extra": 0.1, "x_mult": 1.0}, "can_select": False},
    ]
    assert solve_pack(st_vp).action == "pack_skip", f"Ante 7 Buffoon Pack MUST skip unscaled 1.0x Vampire! Got {solve_pack(st_vp)}"

    # 2. [G38 Loss #8] Open-slot Buffoon Pack on Pair with standard 4-Queen Shoot the Moon (no Mime) MUST skip Troubadour!
    st_tr = base_state(deck="b_yellow", ante=4, money=20, stake=3, state_name="BUFFOON_PACK")
    st_tr.pack_type = "BUFFOON_PACK"
    st_tr.pack_choices_left = 1
    st_tr.jokers = [make_joker("j_shoot_the_moon", index=1, sell_cost=2)]
    st_tr.pack_cards = [
        {"index": 1, "key": "j_troubadour", "set": "Joker", "name": "Troubadour", "rarity": 2, "sell_cost": 3, "edition": "foil", "can_select": True},
    ]
    assert solve_pack(st_tr).action == "pack_skip", "Standard 4-Queen Shoot the Moon without Mime MUST skip Troubadour in Buffoon Pack!"


def test_g40_buffoon_pack_full_slot_splash_and_pair_seeing_double_blocks() -> None:
    # 1. [G39 Loss #29] 5/5 full-slot Buffoon Pack on Pair owning Flower Pot + Abstract MUST NEVER swap Abstract -> 0-Mult Splash!
    st_sp = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="BUFFOON_PACK")
    st_sp.pack_type = "BUFFOON_PACK"
    st_sp.pack_choices_left = 1
    st_sp.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=16, visible=True)
    st_sp.jokers = [
        make_joker("j_banner", index=1, sell_cost=2),
        make_joker("j_abstract", index=2, sell_cost=2),
        make_joker("j_gros_michel", index=3, sell_cost=2),
        make_joker("j_half", index=4, sell_cost=2, ability={"mult": 20}),
        make_joker("j_flower_pot", index=5, sell_cost=3, edition="holo"),
    ]
    st_sp.pack_cards = [
        {"index": 1, "key": "j_splash", "set": "Joker", "name": "Splash", "rarity": 1, "sell_cost": 1, "can_select": False},
    ]
    assert solve_pack(st_sp).action == "pack_skip", f"5/5 Buffoon Pack MUST NOT swap scoring joker for 0-Mult Splash! Got {solve_pack(st_sp)}"

    # 2. [G39 Loss #6/#11] Ante 5 open-slot Buffoon Pack on Pair MUST skip Seeing Double and solo Photograph!
    st_sd = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="BUFFOON_PACK")
    st_sd.pack_type = "BUFFOON_PACK"
    st_sd.pack_choices_left = 1
    st_sd.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=16, visible=True)
    st_sd.jokers = [
        make_joker("j_square", index=1, sell_cost=2, ability={"extra": {"chips": 72}}),
        make_joker("j_half", index=2, sell_cost=2, ability={"mult": 20}),
    ]
    st_sd.pack_cards = [
        {"index": 1, "key": "j_seeing_double", "set": "Joker", "name": "Seeing Double", "rarity": 2, "sell_cost": 3, "can_select": True},
        {"index": 2, "key": "j_photograph", "set": "Joker", "name": "Photograph", "rarity": 1, "sell_cost": 2, "can_select": True},
    ]
    assert solve_pack(st_sd).action == "pack_skip", f"Ante 5 Pair open-slot Buffoon Pack MUST skip Seeing Double & solo Photograph! Got {solve_pack(st_sd)}"


def test_g41_standard_pack_feeds_vampire_and_arcana_fool_feeds_campfire() -> None:
    # 1. [G40 Loss #8] Standard Pack with enhanced card (m_bonus) MUST select it when owning Vampire (no Red Card)!
    st_vstd = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="STANDARD_PACK")
    st_vstd.pack_type = "STANDARD_PACK"
    st_vstd.pack_choices_left = 1
    st_vstd.jokers = [
        make_joker("j_supernova", index=1, sell_cost=2),
        make_joker("j_vampire", index=2, sell_cost=3, ability={"extra": 0.1, "x_mult": 1.2}),
        make_joker("j_card_sharp", index=3, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_vstd.pack_cards = [
        {"index": 1, "key": "c_base", "set": "Default", "name": "5 of Clubs", "rank": "5", "id": 5, "suit": "Clubs", "enhancement": "none", "can_select": True},
        {"index": 2, "key": "m_bonus", "set": "Enhanced", "name": "3 of Spades", "rank": "3", "id": 3, "suit": "Spades", "enhancement": "m_bonus", "can_select": True},
    ]
    dec_vstd = solve_pack(st_vstd)
    assert dec_vstd.action == "pack_select" and dec_vstd.index == 2, (
        f"Standard Pack owning Vampire MUST take m_bonus enhanced card to feed +0.1x Vampire! Got {dec_vstd}"
    )

    # 2. [G40 Loss #18] Ante 8 Arcana Pack owning Blueprint + 1.25x Campfire with last_tarot_planet='c_moon' MUST pick The Fool to cycle +0.25x Campfire!
    st_fcf = base_state(deck="b_yellow", ante=8, money=27, stake=3, state_name="TAROT_PACK")
    st_fcf.pack_type = "TAROT_PACK"
    st_fcf.pack_choices_left = 1
    st_fcf.last_tarot_planet = "c_moon"
    st_fcf.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=30, visible=True)
    st_fcf.jokers = [
        make_joker("j_blueprint", index=1, sell_cost=5),
        make_joker("j_stuntman", index=2, sell_cost=3),
        make_joker("j_bootstraps", index=3, sell_cost=3),
        make_joker("j_acrobat", index=4, sell_cost=3, ability={"extra": 3.0}),
        make_joker("j_campfire", index=5, sell_cost=4, ability={"x_mult": 1.25}),
    ]
    st_fcf.pack_cards = [
        {"index": 1, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": True},
        {"index": 2, "key": "c_magician", "set": "Tarot", "name": "The Magician", "min_highlighted": 1, "max_highlighted": 2, "can_select": True},
    ]
    dec_fcf = solve_pack(st_fcf)
    assert dec_fcf.action == "pack_select" and dec_fcf.index == 1, (
        f"Ante 8 Blueprint + Campfire build MUST pick The Fool in Arcana Pack to cycle +0.25x Campfire! Got {dec_fcf}"
    )


def test_g44_stencil_buffoon_pack_never_sells_foil_photograph_for_popcorn() -> None:
    # [G43 Loss #8] Ante 6 Buffoon Pack with Joker Stencil + Photograph(foil) at open slots MUST NOT sell Photograph(foil) for expiring Popcorn!
    st_p8 = base_state(deck="b_yellow", ante=6, money=12, stake=3, state_name="BUFFOON_PACK")
    st_p8.pack_type = "BUFFOON_PACK"
    st_p8.pack_choices_left = 1
    st_p8.hands["High Card"] = HandInfo(name="High Card", level=12, chips=115, mult=12, l_chips=10, l_mult=1, played=28, visible=True)
    st_p8.blind_on_deck = "Big"
    st_p8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 72000},
    }
    st_p8.jokers = [
        make_joker("j_half", index=1, sell_cost=2, ability={"mult": 20}),
        make_joker("j_stencil", index=2, sell_cost=4, ability={"x_mult": 2.0}),
        make_joker("j_square", index=3, sell_cost=4, edition="polychrome", ability={"extra": {"chips": 120}}),
        make_joker("j_photograph", index=4, sell_cost=3, edition="foil"),
    ]
    st_p8.pack_cards = [
        {"index": 1, "key": "j_popcorn", "set": "Joker", "name": "Popcorn", "rarity": 1, "sell_cost": 2, "ability": {"mult": 20, "extra": 4}, "can_select": True},
    ]
    dec_p8 = solve_pack(st_p8)
    assert not (dec_p8.action == "sell_joker" and dec_p8.index == 4), (
        f"Stencil in-pack swap MUST NEVER sell Photograph(foil) (index 4) for expiring Popcorn! Got {dec_p8}"
    )


def test_g47_stencil_pack_never_sells_joker_when_sold_only_stencil_beats_pack_cards() -> None:
    # [G46 Loss #24] Ante 2 Buffoon Pack with [Ice Cream, Droll, Stencil(2x), Constellation] and pack=[Fortune Teller(0m), Mail]
    # MUST NOT sell Ice Cream under "in-pack Stencil swap" when 3/5 Stencil(3x) would immediately skip Fortune Teller on next tick!
    st_p24 = base_state(deck="b_yellow", ante=2, money=12, stake=3, state_name="BUFFOON_PACK")
    st_p24.pack_type = "BUFFOON_PACK"
    st_p24.pack_choices_left = 1
    st_p24.tarots_used = 0
    st_p24.blind_on_deck = "Big"
    st_p24.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 1350},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 1800},
    }
    st_p24.jokers = [
        make_joker("j_ice_cream", index=1, sell_cost=2, ability={"extra": {"chips": 90, "chip_mod": 5}}),
        make_joker("j_droll", index=2, sell_cost=2, ability={"mult": 10}),
        make_joker("j_stencil", index=3, sell_cost=4, ability={"x_mult": 2.0}),
        make_joker("j_constellation", index=4, sell_cost=3, ability={"extra": 0.1, "x_mult": 1.0}),
    ]
    st_p24.pack_cards = [
        {"index": 1, "key": "j_fortune_teller", "set": "Joker", "name": "Fortune Teller", "rarity": 1, "sell_cost": 3, "ability": {"mult": 0}, "can_select": True},
        {"index": 2, "key": "j_mail", "set": "Joker", "name": "Mail-In Rebate", "rarity": 1, "sell_cost": 2, "can_select": True},
    ]
    dec_p24 = solve_pack(st_p24)
    if dec_p24.action == "sell_joker":
        # If it ever sells a joker, the post-sale state MUST actually select a card from the pack (never pack_skip)!
        sold_idx = dec_p24.index
        post_st = base_state(deck="b_yellow", ante=2, money=14, stake=3, state_name="BUFFOON_PACK")
        post_st.pack_type = "BUFFOON_PACK"
        post_st.pack_choices_left = 1
        post_st.tarots_used = 0
        post_st.blind_on_deck = "Big"
        post_st.blind_choices = st_p24.blind_choices
        post_st.jokers = [j for j in st_p24.jokers if j.index != sold_idx]
        for j in post_st.jokers:
            if j.key == "j_stencil":
                j.ability = {"x_mult": 3.0}
        post_st.pack_cards = st_p24.pack_cards
        next_dec = solve_pack(post_st)
        assert next_dec.action == "pack_select", (
            f"In-pack Stencil swap sold index={sold_idx} ({dec_p24}) and then immediately skipped the pack ({next_dec})!"
        )


def test_g48_zero_xmult_full_slots_takes_the_soul_in_jumbo_arcana() -> None:
    """[G47 Loss #03] 5/5 0-strong-xMult Ante 4 Pre-Boss 1-pick Jumbo Arcana Pack MUST sell redundant flat filler for The Soul over Chariot!"""
    st_s3 = base_state(deck="b_yellow", ante=4, money=12, stake=3, state_name="TAROT_PACK")
    st_s3.pack_type = "TAROT_PACK"
    st_s3.pack_choices_left = 1
    st_s3.blind_on_deck = "Boss"
    st_s3.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=12, visible=True)
    st_s3.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 6000},
        "Big": {"state": "Defeated", "chips_needed": 9000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Select", "chips_needed": 12000},
    }
    st_s3.jokers = [
        make_joker("j_smiley", index=1, sell_cost=2),
        make_joker("j_raised_fist", index=2, sell_cost=2),
        make_joker("j_arrowhead", index=3, sell_cost=3),
        make_joker("j_dusk", index=4, sell_cost=2),
        make_joker("j_photograph", index=5, sell_cost=2),
    ]
    st_s3.pack_cards = [
        {"index": 1, "key": "c_soul", "set": "Spectral", "name": "The Soul", "min_highlighted": 0, "max_highlighted": 0, "can_select": False},
        {"index": 2, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "min_highlighted": 1, "max_highlighted": 1, "can_select": True},
    ]
    dec_s3 = solve_pack(st_s3)
    assert dec_s3.action == "sell_joker", (
        f"0-strong-xMult 5/5 Ante 4 build MUST sell redundant flat filler for Legendary The Soul over Chariot! Got {dec_s3}"
    )










