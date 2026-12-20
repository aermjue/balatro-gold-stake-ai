"""Domain tests for `shop_solver` and `state_eval`."""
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


def test_consumable_and_slim_shop_baseline() -> None:
    st = _base_state(ante=1, money=14)
    st.hands["Pair"].level = 4
    st.hands["Pair"].played = 8
    prim, _ = infer_primary_hand_and_suit(st)
    assert prim == "Pair"

    st.state_name = "SHOP"
    st.shop_jokers = [
        ShopItem(index=1, sort_id=11, key="j_half", set="Joker", name="Half Joker", cost=5, rarity=1),
    ]
    dec = solve_shop(st)
    assert dec.action == "buy_joker" and dec.index == 1

    st.money = 1
    st.shop_boosters = []
    st.shop_vouchers = []
    assert solve_shop(st).action == "next_round"

    st.blind_on_deck = "Boss"
    st.vouchers = ["v_directors_cut"]
    st.money = 20
    st.jokers = [JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1)]
    st.blind_choices["Boss"] = {"key": "bl_plant", "chips_needed": 2000}
    assert solve_blind_select(st).action == "reroll_boss"
    assert _weakest_sellable_joker(st) is not None

    st.state_name = "CELESTIAL_PACK"
    st.pack_type = "CELESTIAL_PACK"
    st.pack_cards = [
        {"index": 1, "key": "c_saturn", "set": "Planet", "name": "Saturn"},
        {"index": 2, "key": "c_mercury", "set": "Planet", "name": "Mercury"},
    ]
    pdec = solve_pack(st)
    assert pdec.action == "pack_select" and pdec.index == 2


def test_verdant_leaf_protects_bootstraps_and_picks_fodder() -> None:
    from balatro_ai.solver.shop_solver import choose_verdant_leaf_sell

    st_vl = _base_state(deck="b_yellow", ante=8, money=150)
    st_vl.stake = 1
    st_vl.blind = BlindInfo(name="Verdant Leaf", key="bl_final_leaf", chips_needed=100000, boss=True, disabled=False, debuff={})
    st_vl.hands["Two Pair"] = HandInfo(
        name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=18, visible=True
    )
    st_vl.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=3, ability={"extra": {"chips": 80}}),
        JokerCard(index=2, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=4),
        JokerCard(index=3, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=4, key="j_egg", name="Egg", rarity=1, sell_cost=6, ability={"extra": 3}),
    ]
    st_vl.hand = [
        _card(1, "King", "Spades", enhancement="m_bonus"),
        _card(2, "King", "Hearts", enhancement="m_mult"),
        _card(3, "Queen", "Clubs", enhancement="m_bonus"),
        _card(4, "Queen", "Diamonds", enhancement="m_mult"),
        _card(5, "Ace", "Spades", enhancement="m_steel"),
        _card(6, "Ace", "Hearts"),
        _card(7, "10", "Clubs"),
        _card(8, "9", "Diamonds"),
    ]
    for c in st_vl.hand:
        c.debuff = True
    for c in st_vl.full_deck:
        c.enhancement = "m_bonus" if c.rank_id >= 12 else c.enhancement
        c.debuff = True
    for c in st_vl.remaining_deck:
        c.debuff = True
    assert choose_verdant_leaf_sell(st_vl) == 4

    # When 4 combat jokers exist with no fodder, never sell Bootstraps ($150 -> +60 mult) over weaker joker
    st_vl2 = _base_state(deck="b_yellow", ante=8, money=150)
    st_vl2.stake = 1
    st_vl2.blind = BlindInfo(name="Verdant Leaf", key="bl_final_leaf", chips_needed=100000, boss=True, disabled=False, debuff={})
    st_vl2.hands["Two Pair"] = HandInfo(
        name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=18, visible=True
    )
    st_vl2.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=3, ability={"extra": {"chips": 80}}),
        JokerCard(index=2, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=3, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=4),
        JokerCard(index=4, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_vl2.hand = list(st_vl.hand)
    st_vl2.full_deck = list(st_vl.full_deck)
    st_vl2.remaining_deck = list(st_vl.remaining_deck)
    sold_idx = choose_verdant_leaf_sell(st_vl2)
    assert sold_idx is None or sold_idx != 3


def test_ante8_boss_shop_override_spends_cash_and_buys_fodder() -> None:
    from balatro_ai.solver.shop_solver import choose_ante8_boss_shop_override

    st_leaf = _base_state(deck="b_yellow", ante=8, money=150)
    st_leaf.state_name = "SHOP"
    st_leaf.blind_on_deck = "Boss"
    st_leaf.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "chips_needed": 100000, "state": "Select"},
    }
    st_leaf.joker_slots = 5
    st_leaf.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 120}}),
        JokerCard(index=2, key="j_bootstraps", name="Bootstraps", rarity=2),
        JokerCard(index=3, key="j_acrobat", name="Acrobat", rarity=2, ability={"extra": 3}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, ability={"x_mult": 1.9}),
    ]
    st_leaf.shop_jokers = [
        ShopItem(index=1, sort_id=601, key="j_joker", set="Joker", name="Joker", cost=2, rarity=1),
    ]
    st_leaf.shop_vouchers = [
        ShopItem(index=1, sort_id=701, key="v_grabber", set="Voucher", name="Grabber", cost=10),
    ]
    dec_leaf = choose_ante8_boss_shop_override(st_leaf)
    assert dec_leaf is not None and dec_leaf.action == "buy_joker" and dec_leaf.index == 1

    st_vess = _base_state(deck="b_yellow", ante=8, money=150)
    st_vess.state_name = "SHOP"
    st_vess.blind_on_deck = "Boss"
    st_vess.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "chips_needed": 300000, "state": "Select"},
    }
    st_vess.joker_slots = 4
    st_vess.jokers = st_leaf.jokers
    st_vess.shop_vouchers = [
        ShopItem(index=1, sort_id=701, key="v_grabber", set="Voucher", name="Grabber", cost=10),
    ]
    dec_v = choose_ante8_boss_shop_override(st_vess)
    assert dec_v is not None and dec_v.action == "buy_voucher"


def test_shop_loyalty_acrobat_econ_swap_and_death_hold() -> None:
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable

    # 1. Reproduce A2 R4: solve_shop NEVER swaps Acrobat (x3) for Loyalty Card
    st_a2 = _base_state(deck="b_yellow", ante=2, money=39)
    st_a2.stake = 1
    st_a2.state_name = "SHOP"
    st_a2.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Select", "chips_needed": 1200},
        "Boss": {"key": "bl_psychic", "name": "The Psychic", "chips_needed": 1600, "state": "Upcoming"},
    }
    st_a2.jokers = [
        JokerCard(index=1, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 6}),
        JokerCard(index=4, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"extra": {"mult": 15}}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_a2.shop_jokers = [
        ShopItem(
            index=1,
            sort_id=801,
            key="j_loyalty_card",
            set="Joker",
            name="Loyalty Card",
            cost=5,
            rarity=2,
            ability={"loyalty_remaining": 5, "extra": {"Xmult": 4, "every": 5}},
        ),
    ]
    dec_a2 = solve_shop(st_a2)
    assert not (dec_a2.action == "sell_joker" and dec_a2.index == 5)
    assert dec_a2.buy_after_sell_key != "j_loyalty_card"

    # 2. Reproduce A5 R12 underpowered ($5 cash, 5/5 slots): swaps out Loyalty Card or Mail-In Rebate for $5 Supernova
    st_a5 = _base_state(deck="b_yellow", ante=5, money=5)
    st_a5.stake = 1
    st_a5.state_name = "SHOP"
    st_a5.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_a5.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 11000},
        "Big": {"state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_head", "name": "The Head", "chips_needed": 22000, "state": "Upcoming"},
    }
    st_a5.jokers = [
        JokerCard(index=1, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 27}),
        JokerCard(index=3, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 8}),
        JokerCard(index=4, key="j_loyalty_card", name="Loyalty Card", rarity=2, sell_cost=2, ability={"loyalty_remaining": 4, "extra": {"Xmult": 4, "every": 5}}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, ability={"extra": 2}),
    ]
    st_a5.shop_jokers = [
        ShopItem(index=1, sort_id=901, key="j_supernova", set="Joker", name="Supernova", cost=5, rarity=1),
    ]
    dec_a5 = solve_shop(st_a5)
    assert dec_a5.action == "sell_joker" and dec_a5.index in (1, 4) and dec_a5.buy_after_sell_key == "j_supernova"

    # 3. Reproduce 3-1 Death patience: hold Death on plain 9S when King/Steel remains in remaining_deck
    st_d = _base_state(deck="b_yellow", ante=3, money=20)
    st_d.state_name = "SELECTING_HAND"
    st_d.blind = BlindInfo(name="Small Blind", key="bl_small", chips_needed=2000, boss=False)
    st_d.hands_left = 4
    st_d.discards_left = 3
    st_d.consumable_slots = 2
    st_d.consumables = [
        ConsumableCard(index=1, sort_id=101, key="c_death", name="Death", set="Tarot", min_highlighted=2, max_highlighted=2, can_use=True)
    ]
    st_d.hand = [
        _card(1, "9", "Spades"),
        _card(2, "2", "Hearts"),
        _card(3, "4", "Clubs"),
        _card(4, "5", "Diamonds"),
    ]
    st_d.remaining_deck = [_card(10, "King", "Spades")]
    assert decide_in_round_consumable(st_d) is None

    st_d.hand.append(_card(5, "King", "Spades"))
    act_d = decide_in_round_consumable(st_d)
    assert act_d is not None and act_d.action == "use" and act_d.targets is not None and act_d.targets[1] == 5


def test_live_overhaul_shop_blind_targets_and_solver_guards() -> None:
    from pathlib import Path
    from balatro_ai.solver.shop_solver import (
        _active_boss_key,
        _count_pillars,
        _effective_boss_target,
        _effective_role_value,
        _next_blind_target,
        choose_ante8_boss_shop_override,
    )

    # 1. Verify bot_bridge.lua fixes: mail_card.rank, idol_card.rank, NOSAVE_MODE, fast_subticks
    lua_src = Path("balatro_ai/mod/bot_bridge.lua").read_text(encoding="utf-8")
    assert "cr.mail_card.rank" in lua_src and "cr.idol_card.rank" in lua_src
    assert "G.SAVE_MANAGER.channel = { push = function() end }" in lua_src
    assert "fast_subticks = 6" in lua_src

    # 2. Live SHOP blind_states: Post-Small ('Defeated', 'Upcoming', 'Upcoming') -> Big (NOT Boss!)
    st_ps = _base_state(deck="b_yellow", ante=5, money=40)
    st_ps.stake = 1
    st_ps.state_name = "SHOP"
    st_ps.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": 11000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_pillar", "name": "The Pillar", "state": "Upcoming", "chips_needed": 22000},
    }
    assert _next_blind_target(st_ps) == ("Big", 16500.0)
    assert _active_boss_key(st_ps) == "bl_pillar"

    # 3. Live Post-Boss SHOP ('Defeated' across all 3, ante already incremented to A+1, stale dead Wall Boss!)
    st_pb = _base_state(deck="b_yellow", ante=5, money=70)
    st_pb.stake = 1
    st_pb.state_name = "SHOP"
    st_pb.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 5000},
        "Big": {"key": "bl_big", "state": "Defeated", "chips_needed": 7500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Defeated", "chips_needed": 20000},
    }
    assert _next_blind_target(st_pb) == ("Small", 11000.0)
    assert _active_boss_key(st_pb) == ""
    assert _effective_boss_target(st_pb) == 22000.0

    # At Ante 8 Post-Ante-7-Boss shop, choose_ante8_boss_shop_override must NOT fire early before Small Blind!
    st_pb8 = _base_state(deck="b_yellow", ante=8, money=100)
    st_pb8.stake = 1
    st_pb8.state_name = "SHOP"
    st_pb8.blind_choices = dict(st_pb.blind_choices)
    assert choose_ante8_boss_shop_override(st_pb8) is None

    # 4. Bootstraps $70 cash protection: never emergency-rerolls down to $6 in A5 R12!
    st_pb.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_scary_face", name="Scary Face", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 6}),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
    ]
    st_pb.shop_jokers = [
        ShopItem(index=1, sort_id=911, key="j_chaos", set="Joker", name="Chaos the Clown", cost=4, rarity=1),
    ]
    dec_boot = solve_shop(st_pb)
    assert dec_boot.action == "next_round"

    # 5. Seed Money refused when post-purchase cash < $20; Ante 7 0-stack Green Joker has 0 future bonus
    st_sm = _base_state(deck="b_yellow", ante=3, money=25)
    st_sm.stake = 1
    st_sm.state_name = "SHOP"
    st_sm.jokers = [JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3}})]
    st_sm.shop_vouchers = [ShopItem(index=1, sort_id=921, key="v_seed_money", set="Voucher", name="Seed Money", cost=10)]
    assert solve_shop(st_sm).action != "buy_voucher"

    assert _effective_role_value("j_green_joker", 7) == 0.0
    st_a7 = _base_state(deck="b_yellow", ante=7, money=9)
    st_a7.stake = 1
    st_a7.state_name = "SHOP"
    st_a7.blind_choices = {
        "Small": {"state": "Upcoming", "chips_needed": 35000},
        "Big": {"state": "Upcoming", "chips_needed": 52500},
        "Boss": {"key": "bl_serpent", "state": "Upcoming", "chips_needed": 70000},
    }
    st_a7.jokers = [
        JokerCard(index=1, key="j_even_steven", name="Even Steven", rarity=1, sell_cost=2, ability={"extra": 4}),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"extra": 2}),
    ]
    st_a7.shop_jokers = [
        ShopItem(index=1, sort_id=931, key="j_green_joker", set="Joker", name="Green Joker", cost=4, rarity=1),
    ]
    dec_a7 = solve_shop(st_a7)
    assert dec_a7.buy_after_sell_key != "j_green_joker"

    # 6. Dying Popcorn (+4 Mult left) at A6 R16 swaps cleanly into $6 Acrobat (x3)!
    st_pop = _base_state(deck="b_yellow", ante=6, money=13)
    st_pop.stake = 1
    st_pop.state_name = "SHOP"
    st_pop.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=20, visible=True)
    st_pop.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_mouth", "state": "Upcoming", "chips_needed": 40000},
    }
    st_pop.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_popcorn", name="Popcorn", rarity=1, sell_cost=2, ability={"mult": 4}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"extra": 2}),
    ]
    st_pop.shop_jokers = [
        ShopItem(index=1, sort_id=941, key="j_acrobat", set="Joker", name="Acrobat", cost=6, rarity=2, ability={"extra": 3}),
    ]
    dec_pop = solve_shop(st_pop)
    assert dec_pop.action == "sell_joker" and dec_pop.index == 3 and dec_pop.buy_after_sell_key == "j_acrobat"

    # 7. Ancient Joker is only counted as reliable xmult pillar in Flush archetypes, not Pair!
    anc = JokerCard(index=1, key="j_ancient", name="Ancient Joker", rarity=3)
    assert _count_pillars([anc], primary_hand="Pair")["xmult"] == 0
    assert _count_pillars([anc], primary_hand="Flush")["xmult"] == 1


def test_live_trace_four_algorithm_upgrades() -> None:
    # --- Upgrade 1: Boss Reroll Closed Loop (Violet Vessel 094006 reproduction) ---
    st_vv = _base_state(deck="b_yellow", ante=8, money=40)
    st_vv.stake = 1
    st_vv.state_name = "BLIND_SELECT"
    st_vv.blind_on_deck = "Small"
    st_vv.vouchers = ["v_directors_cut"]
    st_vv.boss_rerolled = False
    st_vv.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 50000},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_vv.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1),
        JokerCard(index=2, key="j_swashbuckler", name="Swashbuckler", rarity=1, ability={"mult": 13}),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, ability={"mult": 20}),
        JokerCard(index=4, key="j_seeing_double", name="Seeing Double", rarity=2),
    ]
    # Must immediately reroll Violet Vessel on 8-1 Small instead of waiting until 8-3!
    assert solve_blind_select(st_vv).action == "reroll_boss"

    # At 8-3 Boss with exact $10 (< $14), must STILL reroll Violet Vessel!
    st_vv_10 = _base_state(deck="b_yellow", ante=8, money=10)
    st_vv_10.stake = 1
    st_vv_10.state_name = "BLIND_SELECT"
    st_vv_10.blind_on_deck = "Boss"
    st_vv_10.vouchers = ["v_directors_cut"]
    st_vv_10.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 300000},
    }
    assert solve_blind_select(st_vv_10).action == "reroll_boss"

    # In 8-2 SHOP owning Director's Cut with $16, NEVER spend below the $10 Boss-reroll reserve!
    st_vv_shop = _base_state(deck="b_yellow", ante=8, money=16)
    st_vv_shop.stake = 1
    st_vv_shop.state_name = "SHOP"
    st_vv_shop.reroll_cost = 7
    st_vv_shop.vouchers = ["v_directors_cut"]
    st_vv_shop.boss_rerolled = False
    st_vv_shop.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_vv_shop.jokers = list(st_vv.jokers)
    assert solve_shop(st_vv_shop).action == "next_round"

    # Without Director's Cut on 8-2 Big with tag_boss vs Violet Vessel, take tag_boss when strong enough for 100k Boss!
    st_vv_tag = _base_state(deck="b_yellow", ante=8, money=30)
    st_vv_tag.stake = 1
    st_vv_tag.state_name = "BLIND_SELECT"
    st_vv_tag.blind_on_deck = "Big"
    st_vv_tag.hands["Pair"] = HandInfo(name="Pair", level=14, chips=205, mult=15, l_chips=15, l_mult=1, played=40, visible=True)
    st_vv_tag.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"key": "bl_big", "state": "Select", "tag_key": "tag_boss", "chips_needed": 75000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_vv_tag.jokers = list(st_vv.jokers) + [JokerCard(index=5, key="j_supernova", name="Supernova", rarity=1)]
    assert solve_blind_select(st_vv_tag).action == "skip_blind"

    # --- Upgrade 2: 8-2 Terminal Spend-Down vs Bootstraps*2 Principal Protection (093929) ---
    st_rich8 = _base_state(deck="b_yellow", ante=8, money=200)
    st_rich8.stake = 1
    st_rich8.state_name = "SHOP"
    st_rich8.reroll_cost = 18
    st_rich8.hands["Pair"] = HandInfo(name="Pair", level=15, chips=220, mult=16, l_chips=15, l_mult=1, played=35, visible=True)
    st_rich8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Upcoming", "chips_needed": 100000},
    }
    st_rich8.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"extra": 2}),
    ]
    # Even when already >=99% lethal vs 8-3 Boss, non-cash-scaler must keep spending down $200 instead of hoarding!
    dec_rich8 = solve_shop(st_rich8, shop_actions_taken=8)
    assert dec_rich8.action == "reroll"

    # Conversely, Bootstraps + Brainstorm ($226, 093929) MUST NOT burn principal past rcost=8!
    st_boot2 = _base_state(deck="b_yellow", ante=8, money=195)
    st_boot2.stake = 1
    st_boot2.state_name = "SHOP"
    st_boot2.reroll_cost = 8
    st_boot2.hands["Two Pair"] = HandInfo(name="Two Pair", level=9, chips=180, mult=10, l_chips=20, l_mult=1, played=15, visible=True)
    st_boot2.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_boot2.jokers = [
        JokerCard(index=1, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
    ]
    assert solve_shop(st_boot2, shop_actions_taken=3).action == "next_round"

    # --- Upgrade 3: 0-Stack Dormant xMult Trap + $62 Rich Emergency Reroll (093833 4-2 loss) ---
    st_42 = _base_state(deck="b_yellow", ante=4, money=62)
    st_42.stake = 1
    st_42.state_name = "SHOP"
    st_42.reroll_cost = 6
    st_42.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 5000},
        "Big": {"state": "Upcoming", "chips_needed": 7500},
        "Boss": {"key": "bl_club", "state": "Upcoming", "chips_needed": 10000},
    }
    st_42.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_mad", name="Mad Joker", rarity=1, sell_cost=2, ability={"t_mult": 10}),
        JokerCard(index=3, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.1}),
        JokerCard(index=4, key="j_glass", name="Glass Joker", rarity=2, sell_cost=3, ability={"x_mult": 1.0}),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 1.25}),
    ]
    # 3a: When Even Steven ($4) is offered and deck has 0 glass cards, swap out dead Glass Joker!
    st_42.shop_jokers = [
        ShopItem(index=1, sort_id=951, key="j_even_steven", set="Joker", name="Even Steven", cost=4, rarity=1, ability={"extra": 4}),
    ]
    dec_42_swap = solve_shop(st_42)
    assert dec_42_swap.action == "sell_joker" and dec_42_swap.index == 4 and dec_42_swap.buy_after_sell_key == "j_even_steven"

    # 3b: When shop only has junk at rcost=$6 with $62 cash and cur_pwr < 7500, MUST emergency reroll instead of dying with $62!
    st_42.shop_jokers = [
        ShopItem(index=1, sort_id=952, key="j_delayed_grat", set="Joker", name="Delayed Gratification", cost=4, rarity=1),
    ]
    dec_42_rr = solve_shop(st_42)
    assert dec_42_rr.action == "reroll"

    # --- Upgrade 4: The Soul (c_soul) Blind-Sell Suicide Guard Before The Wall (093309 4-3 loss) ---
    st_soul = _base_state(deck="b_yellow", ante=4, money=30)
    st_soul.stake = 1
    st_soul.state_name = "TAROT_PACK"
    st_soul.pack_type = "TAROT_PACK"
    st_soul.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
    st_soul.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 5000},
        "Big": {"state": "Defeated", "chips_needed": 7500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 20000},
    }
    st_soul.jokers = [
        JokerCard(index=1, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.0}),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2, ability={"extra": 3}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=5, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
    ]
    st_soul.pack_cards = [
        {"index": 1, "key": "c_soul", "set": "Spectral", "name": "The Soul", "can_select": True, "min_highlighted": 0, "max_highlighted": 0},
        {"index": 2, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True, "min_highlighted": 0, "max_highlighted": 0},
    ]
    # Must NOT sell sole +Mult pillar (Abstract/Constellation) right before 20,000 The Wall! Pick Hermit instead!
    dec_soul_wall = solve_pack(st_soul)
    assert dec_soul_wall.action == "pack_select" and dec_soul_wall.index == 2

    # Conversely, when holding a pure 0-score economy joker (Golden Joker) at 4-1, still sells Golden Joker for The Soul!
    st_soul_econ = _base_state(deck="b_yellow", ante=4, money=30)
    st_soul_econ.stake = 1
    st_soul_econ.state_name = "TAROT_PACK"
    st_soul_econ.pack_type = "TAROT_PACK"
    st_soul_econ.blind_choices = {
        "Small": {"state": "Upcoming", "chips_needed": 5000},
        "Big": {"state": "Upcoming", "chips_needed": 7500},
        "Boss": {"key": "bl_club", "state": "Upcoming", "chips_needed": 10000},
    }
    st_soul_econ.jokers = [
        JokerCard(index=1, key="j_golden", name="Golden Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2, ability={"extra": 3}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
        JokerCard(index=5, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
    ]
    st_soul_econ.pack_cards = list(st_soul.pack_cards)
    dec_soul_econ = solve_pack(st_soul_econ)
    assert dec_soul_econ.action == "sell_joker" and dec_soul_econ.index == 1


def test_unified_knapsack_eliminates_rule_collisions() -> None:
    # 1. Shelf Knapsack Collision: $10 budget at 8-2 with Mercury ($3) AND Blueprint ($10) on shelf!
    # Old Priority 3>4 waterfall bought $3 Mercury first ($10 -> $7) and bricked $10 Blueprint.
    st_knap = _base_state(deck="b_yellow", ante=8, money=10)
    st_knap.stake = 1
    st_knap.state_name = "SHOP"
    st_knap.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_knap.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Upcoming", "chips_needed": 100000},
    }
    st_knap.joker_slots = 5
    st_knap.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_knap.shop_jokers = [
        ShopItem(index=1, sort_id=971, key="c_mercury", set="Planet", name="Mercury", cost=3, can_buy_and_use=True),
        ShopItem(index=2, sort_id=972, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
    ]
    dec_knap = solve_shop(st_knap)
    assert dec_knap.action == "buy_joker" and dec_knap.index == 2  # Picks $10 Blueprint over $3 Mercury!

    # 2. $10 Boss-Reroll Option vs Boss-Crushing $10 Blueprint when holding $15 + Director's Cut vs The Wall!
    # Old $10 reserve lock capped budget at $5 and refused to buy $10 Blueprint that crushes The Wall directly!
    st_opt = _base_state(deck="b_yellow", ante=5, money=15)
    st_opt.stake = 1
    st_opt.state_name = "SHOP"
    st_opt.vouchers = ["v_directors_cut"]
    st_opt.boss_rerolled = False
    st_opt.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=18, visible=True)
    st_opt.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Defeated", "chips_needed": 16500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 44000},
    }
    st_opt.joker_slots = 5
    st_opt.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_opt.shop_jokers = [
        ShopItem(index=1, sort_id=981, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
    ]
    dec_opt = solve_shop(st_opt)
    assert dec_opt.action == "buy_joker" and dec_opt.index == 1  # Buys $10 Blueprint instead of deadlocking $10 reserve!

    # 3. 2-Step Cash-Unlock Knapsack: $8 cash with Hermit ($3 -> +$5 -> $10) + Blueprint ($10)!
    st_unlock = _base_state(deck="b_yellow", ante=6, money=8)
    st_unlock.stake = 1
    st_unlock.state_name = "SHOP"
    st_unlock.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=20, visible=True)
    st_unlock.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_mouth", "state": "Upcoming", "chips_needed": 40000},
    }
    st_unlock.jokers = list(st_knap.jokers)
    st_unlock.shop_jokers = [
        ShopItem(index=1, sort_id=991, key="c_hermit", set="Tarot", name="The Hermit", cost=3, can_buy_and_use=True),
        ShopItem(index=2, sort_id=992, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
    ]
    dec_u1 = solve_shop(st_unlock)
    assert dec_u1.action == "buy_and_use" and dec_u1.index == 1  # Uses Hermit first ($8 - $3 + $5 = $10)!
    st_unlock.money = 10
    st_unlock.shop_jokers = [st_unlock.shop_jokers[1]]
    dec_u2 = solve_shop(st_unlock)
    assert dec_u2.action == "buy_joker" and dec_u2.index == 2  # Then buys $10 Blueprint!


def test_v11_four_losses_forensic_fixes() -> None:
    """Verify unified mathematical fixes for all 4 v10 real-game losses (W5 G5, W5 G4, W3 G6, W1 G8)."""
    from balatro_ai.solver.consumable_solver import solve_pack

    # 1. [W5 G4] 8-1 shop at $38 with Campfire + v_reroll_surplus MUST NOT sell Campfire for Mr. Bones (which pops on 8-1 Small)!
    st_w5g4 = _base_state(deck="b_yellow", ante=8, money=38)
    st_w5g4.stake = 1
    st_w5g4.round = 21
    st_w5g4.state_name = "SHOP"
    st_w5g4.vouchers = ["v_reroll_surplus", "v_overstock_norm"]
    st_w5g4.reroll_cost = 3
    st_w5g4.hands["High Card"] = HandInfo(name="High Card", level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=19, visible=True)
    st_w5g4.hands["Two Pair"] = HandInfo(name="Two Pair", level=2, chips=40, mult=3, l_chips=20, l_mult=1, played=7, visible=True)
    st_w5g4.blind_on_deck = "Small"
    st_w5g4.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 50000},
        "Big": {"state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Upcoming", "chips_needed": 100000},
    }
    st_w5g4.jokers = [
        JokerCard(index=1, key="j_fibonacci", name="Fibonacci", rarity=2, sell_cost=4, ability={"extra": 8}),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2, ability={"extra": 2}),
        JokerCard(index=3, key="j_bull", name="Bull", rarity=2, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, edition="foil", sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.0}),
    ]
    st_w5g4.shop_jokers = [
        ShopItem(index=1, sort_id=901, key="j_mr_bones", set="Joker", name="Mr. Bones", cost=5, rarity=2),
    ]
    dec_w5g4 = solve_shop(st_w5g4)
    assert not (dec_w5g4.action == "sell_joker" and getattr(dec_w5g4, "buy_after_sell_key", None) == "j_mr_bones"), (
        f"Must NOT sell Campfire for Mr. Bones in 8-1 when Bones pops on 8-1 Small, got {dec_w5g4}"
    )

    # 2. [W5 G4] 8-2 shop (dev_rounds == 1) endangered before 75k Big Blind MUST NOT buy pure interest joker To the Moon ($5)!
    st_w5g4_82 = _base_state(deck="b_yellow", ante=8, money=42)
    st_w5g4_82.stake = 1
    st_w5g4_82.round = 22
    st_w5g4_82.state_name = "SHOP"
    st_w5g4_82.reroll_cost = 3
    st_w5g4_82.blind_on_deck = "Big"
    st_w5g4_82.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Select", "chips_needed": 75000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Upcoming", "chips_needed": 100000},
    }
    st_w5g4_82.jokers = st_w5g4.jokers[:4]
    st_w5g4_82.shop_jokers = [
        ShopItem(index=1, sort_id=902, key="j_to_the_moon", set="Joker", name="To the Moon", cost=5, rarity=2),
    ]
    dec_82 = solve_shop(st_w5g4_82)
    assert not (dec_82.action == "buy_joker" and dec_82.index == 1), f"Must NOT buy To the Moon in 8-2, got {dec_82}"

    # 3. [W5 G5] A1 R1 shop at $7 with Egg and full 52/52 deck MUST NOT spend $6 ($7 -> $1) on 0-Mult Erosion!
    st_ero = _base_state(deck="b_yellow", ante=1, money=7)
    st_ero.stake = 1
    st_ero.round = 1
    st_ero.state_name = "SHOP"
    st_ero.reroll_cost = 6
    st_ero.blind_on_deck = "Big"
    st_ero.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 600},
    }
    st_ero.jokers = [JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=5)]
    st_ero.shop_jokers = [
        ShopItem(index=1, sort_id=903, key="j_erosion", set="Joker", name="Erosion", cost=6, rarity=2, ability={"extra": 4}),
    ]
    dec_ero = solve_shop(st_ero)
    assert dec_ero.action != "buy_joker", f"Must NOT bankrupt to $1 in A1 R1 for 0-Mult 52/52 Erosion, got {dec_ero}"

    # 4a. [W5 G5] A2 R4 shop at $4 facing 1200 Big Blind with 0-Mult board & matured $11 Egg at 3/5 slots MUST crack (sell) Egg!
    st_egg = _base_state(deck="b_yellow", ante=2, money=4)
    st_egg.stake = 1
    st_egg.round = 4
    st_egg.state_name = "SHOP"
    st_egg.reroll_cost = 5
    st_egg.blind_on_deck = "Big"
    st_egg.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 800},
        "Big": {"state": "Select", "chips_needed": 1200},
        "Boss": {"key": "bl_fish", "name": "The Fish", "state": "Upcoming", "chips_needed": 1600},
    }
    st_egg.jokers = [
        JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=11),
        JokerCard(index=2, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_erosion", name="Erosion", rarity=2, sell_cost=3, ability={"extra": 4}),
    ]
    st_egg.shop_jokers = [
        ShopItem(index=1, sort_id=904, key="j_gros_michel", set="Joker", name="Gros Michel", cost=5, rarity=1, ability={"extra": {"mult": 15}}),
    ]
    dec_egg = solve_shop(st_egg)
    assert dec_egg.action == "sell_joker" and dec_egg.index == 1, f"Must crack $11 Egg at 3/5 slots to afford Gros Michel and survive 1200 Big Blind, got {dec_egg}"

    # 4b. [W5 G5] Endangered A2 R4 Buffoon Pack ($4 broke cash, p_next < 0.35) picks Ride the Bus over 0-Mult Red Card!
    st_pk_rc = _base_state(deck="b_yellow", ante=2, money=4)
    st_pk_rc.stake = 1
    st_pk_rc.round = 4
    st_pk_rc.state_name = "BUFFOON_PACK"
    st_pk_rc.pack_type = "BUFFOON_PACK"
    st_pk_rc.pack_choices_left = 1
    st_pk_rc.blind_on_deck = "Big"
    st_pk_rc.blind_choices = st_egg.blind_choices
    st_pk_rc.jokers = [
        JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=5),
        JokerCard(index=2, key="j_erosion", name="Erosion", rarity=2, sell_cost=3, ability={"extra": 4}),
    ]
    st_pk_rc.pack_cards = [
        {"index": 1, "key": "j_ride_the_bus", "set": "Joker", "name": "Ride the Bus", "rarity": 1, "ability": {"mult": 0}, "can_select": True},
        {"index": 2, "key": "j_red_card", "set": "Joker", "name": "Red Card", "rarity": 1, "ability": {"mult": 0}, "can_select": True},
    ]
    pdec_a2 = solve_pack(st_pk_rc)
    assert pdec_a2.action == "pack_select" and pdec_a2.index == 1, f"Endangered broke A2 pack must pick Ride the Bus over 0-Mult Red Card, got {pdec_a2}"

    # 5. [W3 G6] A6 R14 shop at $11 facing known Boss The Needle (p_boss < 0.05) MUST NOT bankrupt on v_nacho_tong ($10)!
    st_ndl = _base_state(deck="b_yellow", ante=6, money=11)
    st_ndl.stake = 1
    st_ndl.round = 14
    st_ndl.state_name = "SHOP"
    st_ndl.vouchers = ["v_grabber"]
    st_ndl.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=16, visible=True)
    st_ndl.blind_on_deck = "Small"
    st_ndl.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 20000},
    }
    st_ndl.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 28, "chip_mod": 4}}),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, sell_cost=2, ability={"extra": 30}),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2, ability={"extra": 3}),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
    ]
    st_ndl.shop_vouchers = [
        ShopItem(index=1, sort_id=905, key="v_nacho_tong", set="Voucher", name="Nacho Tong", cost=10),
    ]
    dec_ndl = solve_shop(st_ndl)
    assert dec_ndl.action != "buy_voucher", f"Must NOT bankrupt $11 -> $1 on v_nacho_tong when Boss is The Needle, got {dec_ndl}"

    # 6. [W1 G8] Flush Lv7-9 build MUST NOT swap Flush Mult jokers (Gluttonous / Droll) for off-archetype Sly Joker,
    #    and on [Crafty, Sly, Droll, Michel, Abstract] before The Wall MUST NEVER sell Droll ahead of Sly!
    st_fl_r12 = _base_state(deck="b_yellow", ante=5, money=16)
    st_fl_r12.stake = 1
    st_fl_r12.round = 12
    st_fl_r12.state_name = "SHOP"
    st_fl_r12.discards_left = 3
    st_fl_r12.vouchers = ["v_overstock_norm", "v_telescope"]
    st_fl_r12.hands["Flush"] = HandInfo(name="Flush", level=7, chips=125, mult=16, l_chips=15, l_mult=2, played=10, visible=True)
    for c_m in st_fl_r12.full_deck[:3]:
        c_m.suit = "Clubs"
    st_fl_r12.remaining_deck = list(st_fl_r12.full_deck)
    st_fl_r12.blind_on_deck = "Small"
    st_fl_r12.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 11000},
        "Big": {"state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 44000},
    }
    st_fl_r12.jokers = [
        JokerCard(index=1, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Flush"}),
        JokerCard(index=2, key="j_droll", name="Droll Joker", rarity=1, sell_cost=2, ability={"t_mult": 10, "type": "Flush"}),
        JokerCard(index=3, key="j_gluttenous_joker", name="Gluttonous Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"extra": {"mult": 15}}),
        JokerCard(index=5, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2, ability={"extra": 3}),
    ]
    st_fl_r12.shop_jokers = [
        ShopItem(index=1, sort_id=907, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1, ability={"t_chips": 50, "type": "Pair"}),
    ]
    dec_fl_r12 = solve_shop(st_fl_r12)
    assert dec_fl_r12.action != "sell_joker", f"16-Club Flush Lv7 build must NOT swap Flush Mult jokers for Sly Joker, got {dec_fl_r12}"

    # And on W1 G8's exact A5 R14 board [Crafty, Sly, Droll, Michel, Abstract] (or without Gluttonous), NEVER sell Droll!
    st_fl_sly = _base_state(deck="b_yellow", ante=5, money=3)
    st_fl_sly.stake = 1
    st_fl_sly.round = 14
    st_fl_sly.state_name = "SHOP"
    st_fl_sly.discards_left = 3
    st_fl_sly.vouchers = ["v_overstock_norm", "v_telescope"]
    st_fl_sly.hands["Flush"] = HandInfo(name="Flush", level=9, chips=155, mult=20, l_chips=15, l_mult=2, played=12, visible=True)
    st_fl_sly.blind_on_deck = "Boss"
    st_fl_sly.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Defeated", "chips_needed": 16500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 44000},
    }
    st_fl_sly.jokers = [
        JokerCard(index=1, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Flush"}),
        JokerCard(index=2, key="j_sly", name="Sly Joker", rarity=1, sell_cost=1, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=3, key="j_droll", name="Droll Joker", rarity=1, sell_cost=2, ability={"t_mult": 10, "type": "Flush"}),
        JokerCard(index=4, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"extra": {"mult": 15}}),
        JokerCard(index=5, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2, ability={"extra": 3}),
    ]
    st_fl_sly.shop_jokers = [
        ShopItem(index=1, sort_id=906, key="j_hanging_chad", set="Joker", name="Hanging Chad", cost=4, rarity=1, ability={"extra": 2}),
    ]
    dec_fl_sly = solve_shop(st_fl_sly)
    assert not (dec_fl_sly.action == "sell_joker" and dec_fl_sly.index != 2), f"Must NEVER sell Droll/Crafty/Michel/Abstract ahead of off-archetype Sly, got {dec_fl_sly}"


def test_green_stake_g2_root_cause_fixes() -> None:
    """Green Stake G2 regression tests covering all diagnosed G1 loss root causes."""
    from balatro_ai.solver.shop_solver import _is_counter_boss, _project_state_to_ante8

    # 1. Bull/Bootstraps at A8 final shop with $118 cash & lagging power (142k/200k Amber Acorn) MUST keep rerolling at $8!
    st_a8_bs = _base_state(deck="b_yellow", ante=8, money=118)
    st_a8_bs.stake = 3
    st_a8_bs.state_name = "SHOP"
    st_a8_bs.reroll_cost = 8
    st_a8_bs.blind_on_deck = "Boss"
    st_a8_bs.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 200000},
    }
    st_a8_bs.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=20, visible=True)
    st_a8_bs.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120}}),
        JokerCard(index=2, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Flush"}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3, ability={"extra": {"mult": 2, "dollars": 5}}),
        JokerCard(index=5, key="j_tribe", name="The Tribe", edition="holo", rarity=3, sell_cost=4, ability={"Xmult": 2, "type": "Flush"}),
    ]
    dec_a8_bs = solve_shop(st_a8_bs)
    assert dec_a8_bs.action == "reroll", f"Bootstraps with $118 lagging behind 200k Amber Acorn must keep rerolling at $8, got {dec_a8_bs}"

    # 2. Luchador in 8-2 shop facing Violet Vessel (600k) MUST be bought (pure_chip_boss must NOT ignore j_luchador)!
    st_lv = _base_state(deck="b_yellow", ante=8, money=12)
    st_lv.stake = 3
    st_lv.state_name = "SHOP"
    st_lv.reroll_cost = 12
    st_lv.blind_on_deck = "Big"
    st_lv.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000},
    }
    st_lv.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=28, visible=True)
    st_lv.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_half", name="Half Joker", edition="holo", rarity=1, sell_cost=3, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 40}),
        JokerCard(index=4, key="j_crazy", name="Crazy Joker", edition="polychrome", rarity=1, sell_cost=3),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 2.75}),
    ]
    st_lv.shop_jokers = [
        ShopItem(index=1, sort_id=971, key="j_luchador", set="Joker", name="Luchador", cost=4, rarity=2),
    ]
    dec_lv = solve_shop(st_lv)
    assert dec_lv.action == "sell_joker" and dec_lv.buy_after_sell_key == "j_luchador", (
        f"Must buy Luchador in 8-2 shop to cut 600k Violet Vessel to 200k, got {dec_lv}"
    )

    # 3. Ante 8 Crimson Heart (200k) when genuinely crushing Crimson Heart (p_cur >= 0.85) MUST NOT reroll into 25% Violet Vessel (600k)!
    st_ch = _base_state(deck="b_yellow", ante=8, money=20)
    st_ch.stake = 3
    st_ch.vouchers = ["v_directors_cut"]
    st_ch.blind_on_deck = "Boss"
    st_ch.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000},
    }
    st_ch.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=30, visible=True)
    st_ch.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", edition="holo", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 45}),
        JokerCard(index=3, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 3.0}),
        JokerCard(index=4, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 3.5}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2, "type": "Pair"}),
        JokerCard(index=6, key="j_dusk", name="Dusk", edition="negative", rarity=2, sell_cost=3),
    ]
    assert not _is_counter_boss(st_ch, "bl_final_heart"), "Must NOT reroll comfortably winning Crimson Heart into Violet Vessel roulette!"

    # 4. Buying v_directors_cut at A6 Small leaving $14 MUST NOT block buying The Duo ($8) (Small+Big earn $10+ before Boss)!
    st_dc = _base_state(deck="b_yellow", ante=6, money=14)
    st_dc.stake = 3
    st_dc.state_name = "SHOP"
    st_dc.reroll_cost = 10
    st_dc.vouchers = ["v_directors_cut"]
    st_dc.blind_on_deck = "Small"
    st_dc.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 36000},
        "Big": {"state": "Upcoming", "chips_needed": 54000},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Upcoming", "chips_needed": 72000},
    }
    st_dc.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=22, visible=True)
    st_dc.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 100}}),
        JokerCard(index=2, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"extra": {"mult": 15}}),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_dc.shop_jokers = [ShopItem(index=1, sort_id=972, key="j_duo", set="Joker", name="The Duo", cost=8, rarity=3)]
    dec_dc = solve_shop(st_dc)
    assert dec_dc.action == "sell_joker" and dec_dc.buy_after_sell_key == "j_duo", (
        f"Must buy The Duo ($8) on A6 Small even with Director's Cut at $14, got {dec_dc}"
    )

    # 5. j_dna with 0 Steel cards in deck MUST NOT hallucinate phantom Steel cards in _project_state_to_ante8!
    st_dna = _base_state(deck="b_yellow", ante=4, money=25)
    st_dna.stake = 3
    st_dna.jokers = [JokerCard(index=1, key="j_dna", name="DNA", rarity=3, sell_cost=4)]
    proj_dna, _, _ = _project_state_to_ante8(st_dna, "Pair", dev_rounds=12, shops_left=10)
    assert sum(1 for c in proj_dna.full_deck if c.is_steel) == 0, "DNA with 0 Steel cards must NOT conjure phantom Steel cards!"

    # 6. Never buy v_seed_money in Ante 8!
    st_sm8 = _base_state(deck="b_yellow", ante=8, money=112)
    st_sm8.stake = 3
    st_sm8.state_name = "SHOP"
    st_sm8.reroll_cost = 20
    st_sm8.blind_on_deck = "Small"
    st_sm8.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 100000},
        "Big": {"state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 200000},
    }
    st_sm8.jokers = [JokerCard(index=1, key="j_bull", name="Bull", rarity=2, sell_cost=3)]
    st_sm8.shop_vouchers = [ShopItem(index=1, sort_id=973, key="v_seed_money", set="Voucher", name="Seed Money", cost=10)]
    assert solve_shop(st_sm8).action != "buy_voucher", "Must NEVER buy v_seed_money in Ante 8!"

    # 7. Never delay a life-saving Mr. Bones ($5) at $8 cash for a $4 Spectral Pack!
    st_mb = _base_state(deck="b_yellow", ante=7, money=8)
    st_mb.stake = 3
    st_mb.state_name = "SHOP"
    st_mb.reroll_cost = 10
    st_mb.blind_on_deck = "Boss"
    st_mb.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 60000},
        "Big": {"state": "Defeated", "chips_needed": 90000},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 60000},
    }
    st_mb.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_mb.jokers = [
        JokerCard(index=1, key="j_even_steven", name="Even Steven", edition="foil", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=3, key="j_flash", name="Flash Card", rarity=2, sell_cost=3, ability={"mult": 24}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
    ]
    st_mb.shop_jokers = [ShopItem(index=1, sort_id=974, key="j_mr_bones", set="Joker", name="Mr. Bones", cost=5, rarity=2)]
    st_mb.shop_boosters = [ShopItem(index=1, sort_id=975, key="p_spectral_normal_1", set="Booster", name="Spectral Pack", cost=4)]
    dec_mb = solve_shop(st_mb)
    assert dec_mb.action == "sell_joker" and dec_mb.buy_after_sell_key == "j_mr_bones", (
        f"Must take guaranteed Mr. Bones bailout before The Needle instead of gambling Spectral Pack at $8, got {dec_mb}"
    )


def test_green_stake_g3_root_cause_fixes() -> None:
    """Green Stake G3 regression tests fixing G2 econ regressions + tactical bugs."""
    from balatro_ai.solver.shop_solver import evaluate_state_utility

    # 1. Ante 2 shop with $6 cash MUST NOT buy Luchador ($5) leaving $1 cash for phantom Ante 8 Violet Vessel credit!
    st_l2 = _base_state(deck="b_yellow", ante=2, money=6)
    st_l2.stake = 3
    st_l2.state_name = "SHOP"
    st_l2.reroll_cost = 6
    st_l2.blind_on_deck = "Small"
    st_l2.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 900},
        "Big": {"state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_mouth", "name": "The Mouth", "state": "Upcoming", "chips_needed": 1800},
    }
    st_l2.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=5, visible=True)
    st_l2.jokers = [
        JokerCard(index=1, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_shortcut", name="Shortcut", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
    ]
    st_l2.shop_jokers = [ShopItem(index=1, sort_id=981, key="j_luchador", set="Joker", name="Luchador", cost=5, rarity=2)]
    assert solve_shop(st_l2).action != "buy_joker", "Must NOT buy Luchador in Ante 2 leaving $1 cash!"

    # 2. A8 R22 Spectral Pack [c_immolate, c_ankh] at $0 cash facing 600k Violet Vessel MUST pick c_immolate (+$20)!
    st_im8 = _base_state(deck="b_yellow", ante=8, money=0)
    st_im8.stake = 3
    st_im8.state_name = "SPECTRAL_PACK"
    st_im8.hand_size = 10
    st_im8.vouchers = ["v_paint_brush", "v_palette", "v_telescope"]
    st_im8.blind_on_deck = "Big"
    st_im8.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Select", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000},
    }
    st_im8.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=35, visible=True)
    st_im8.jokers = [
        JokerCard(index=1, key="j_even_steven", name="Even Steven", edition="holo", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 160}}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
    ]
    st_im8.pack_cards = [
        {"index": 1, "key": "c_immolate", "set": "Spectral", "name": "Immolate"},
        {"index": 2, "key": "c_ankh", "set": "Spectral", "name": "Ankh"},
    ]
    p_im8 = solve_pack(st_im8)
    assert p_im8.action == "pack_select" and p_im8.index == 1, f"Must take Immolate (+$20) at $0 cash in A8 R22, got {p_im8}"

    # 3. Bootstraps at $105 in A8 R19 facing 600k Violet Vessel MUST reroll instead of hoarding into a wipe!
    st_bs8 = _base_state(deck="b_yellow", ante=8, money=105)
    st_bs8.stake = 3
    st_bs8.state_name = "SHOP"
    st_bs8.reroll_cost = 5
    st_bs8.vouchers = ["v_seed_money", "v_money_tree"]
    st_bs8.blind_on_deck = "Small"
    st_bs8.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 100000},
        "Big": {"state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000},
    }
    st_bs8.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=35, visible=True)
    st_bs8.jokers = [
        JokerCard(index=1, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120}}),
        JokerCard(index=3, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3),
    ]
    dec_bs8 = solve_shop(st_bs8)
    assert dec_bs8.action == "reroll", f"Bootstraps with $105 facing 600k Violet Vessel must reroll in 8-1 shop, got {dec_bs8}"

    # 4. Yellow Deck A1 Small ($14 start) MUST NOT skip for tag_coupon!
    st_yc = _base_state(deck="b_yellow", ante=1, money=14)
    st_yc.stake = 3
    st_yc.state_name = "BLIND_SELECT"
    st_yc.blind_on_deck = "Small"
    st_yc.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 300, "tag_key": "tag_coupon"},
        "Big": {"state": "Upcoming", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    dec_yc = solve_blind_select(st_yc)
    assert dec_yc.action == "select_blind", f"Yellow Deck ($14 start) must NOT skip A1 Small for tag_coupon, got {dec_yc}"

    # 5. Ante 5 shop at $23 cash MUST NOT break $25 interest cap to buy luxury voucher v_wasteful ($10)!
    st_w5 = _base_state(deck="b_yellow", ante=5, money=23)
    st_w5.stake = 3
    st_w5.state_name = "SHOP"
    st_w5.reroll_cost = 10
    st_w5.blind_on_deck = "Small"
    st_w5.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 40000},
    }
    st_w5.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_w5.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120}}),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3),
    ]
    st_w5.shop_vouchers = [ShopItem(index=1, sort_id=982, key="v_wasteful", set="Voucher", name="Wasteful", cost=10)]
    assert solve_shop(st_w5).action != "buy_voucher", "Must NOT break $25 interest cap in Ante 5 for luxury voucher v_wasteful!"

    # 6. Blackboard + Ramen + Half: swapping into Blackboard must keep Ramen (2x) and sell a flat filler, NOT sell Ramen!
    st_bb = _base_state(deck="b_yellow", ante=5, money=38)
    st_bb.stake = 3
    st_bb.state_name = "SHOP"
    st_bb.hand_size = 9
    st_bb.reroll_cost = 7
    st_bb.vouchers = ["v_paint_brush", "v_telescope"]
    st_bb.blind_on_deck = "Boss"
    st_bb.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Defeated", "chips_needed": 30000},
        "Boss": {"key": "bl_pillar", "name": "The Pillar", "state": "Select", "chips_needed": 40000},
    }
    st_bb.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=20, visible=True)
    st_bb.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 100}}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.95}),
        JokerCard(index=5, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
    ]
    st_bb.shop_jokers = [ShopItem(index=1, sort_id=983, key="j_blackboard", set="Joker", name="Blackboard", cost=6, rarity=2)]
    dec_bb = solve_shop(st_bb)
    assert dec_bb.action == "sell_joker" and dec_bb.buy_after_sell_key == "j_blackboard" and dec_bb.index != 4, (
        f"Must buy Blackboard by selling flat filler (not 1.95x Ramen!), got {dec_bb}"
    )


def test_green_stake_g4_root_cause_fixes() -> None:
    """Green Stake G4 regression tests: Bull/Flash reroll safety, $25 econ engine, A1 skips, Stencil/Andy/BlueSeal/Burnt."""
    # 1. Winning Bull + Brainstorm at $110 in A8 (223554) and Bull at $55 in A7 with $10 reroll MUST NOT self-destruct!
    st_bull = _base_state(deck="b_yellow", ante=8, money=110)
    st_bull.stake = 3
    st_bull.state_name = "SHOP"
    st_bull.reroll_cost = 10
    st_bull.blind_on_deck = "Boss"
    st_bull.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000},
    }
    st_bull.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=35, visible=True)
    st_bull.jokers = [
        JokerCard(index=1, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_supernova", name="Supernova", edition="polychrome", rarity=1, sell_cost=4),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
    ]
    assert solve_shop(st_bull).action != "reroll", "Must NOT self-destruct winning Bull ($110) on $10 reroll!"
    import copy as _copy
    st_bull_a7 = _copy.deepcopy(st_bull)
    st_bull_a7.ante = 7
    st_bull_a7.money = 55
    st_bull_a7.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 60000},
        "Big": {"state": "Defeated", "chips_needed": 90000},
        "Boss": {"key": "bl_goad", "name": "The Goad", "state": "Select", "chips_needed": 120000},
    }
    assert solve_shop(st_bull_a7).action != "reroll", "Must NOT self-destruct Ante 7 Bull ($55) on $10 reroll!"

    # 2. Flash Card at $7 cash (reroll $6 leaves $1) MUST NOT burn last $6 on a paid reroll!
    st_fl = _base_state(deck="b_yellow", ante=4, money=7)
    st_fl.stake = 3
    st_fl.state_name = "SHOP"
    st_fl.reroll_cost = 6
    st_fl.blind_on_deck = "Small"
    st_fl.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 8000},
        "Big": {"state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_goad", "name": "The Goad", "state": "Upcoming", "chips_needed": 16000},
    }
    st_fl.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_fl.jokers = [
        JokerCard(index=1, key="j_flash", name="Flash Card", rarity=2, sell_cost=3, ability={"mult": 14}),
        JokerCard(index=2, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3),
    ]
    assert solve_shop(st_fl).action != "reroll", "Flash Card at $7 must NOT pay $6 reroll leaving $1!"

    # 3. Ante 1 ($12) and Ante 4 ($15) MUST NOT drain principal below $15/$12 on v_telescope ($10)!
    st_v1 = _base_state(deck="b_yellow", ante=1, money=12)
    st_v1.stake = 3
    st_v1.state_name = "SHOP"
    st_v1.reroll_cost = 8
    st_v1.jokers = [
        JokerCard(index=1, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
    ]
    st_v1.shop_vouchers = [ShopItem(index=1, sort_id=984, key="v_telescope", set="Voucher", name="Telescope", cost=10)]
    assert solve_shop(st_v1).action != "buy_voucher", "Must NOT buy $10 Telescope in Ante 1 leaving $2!"

    st_v4 = _base_state(deck="b_yellow", ante=4, money=15)
    st_v4.stake = 3
    st_v4.state_name = "SHOP"
    st_v4.reroll_cost = 8
    st_v4.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 100}}),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3),
    ]
    st_v4.shop_vouchers = [ShopItem(index=1, sort_id=985, key="v_telescope", set="Voucher", name="Telescope", cost=10)]
    assert solve_shop(st_v4).action != "buy_voucher", "Must NOT buy $10 Telescope in Ante 4 leaving $5!"

    # 4. Yellow Deck A1 Small ($14, 0 jokers) MUST NOT skip for tag_economy; A1 Big ($4, 1 joker) MUST NOT skip for tag_rare!
    st_ec1 = _base_state(deck="b_yellow", ante=1, money=14)
    st_ec1.stake = 3
    st_ec1.state_name = "BLIND_SELECT"
    st_ec1.blind_on_deck = "Small"
    st_ec1.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 300, "tag_key": "tag_economy"},
        "Big": {"state": "Upcoming", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    assert solve_blind_select(st_ec1).action == "select_blind", "Must NOT skip A1 Small naked for tag_economy!"

    st_r1b = _base_state(deck="b_yellow", ante=1, money=4)
    st_r1b.stake = 3
    st_r1b.state_name = "BLIND_SELECT"
    st_r1b.jokers = [JokerCard(index=1, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2)]
    st_r1b.blind_on_deck = "Big"
    st_r1b.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"state": "Select", "chips_needed": 450, "tag_key": "tag_rare"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    assert solve_blind_select(st_r1b).action == "select_blind", "Must NOT skip A1 Big for tag_rare!"

    # 5. Ante 1 R2 shop before The Hook with [Certificate, The Trio] MUST NOT buy -1 hand size Merry Andy ($7)!
    st_ma = _base_state(deck="b_yellow", ante=1, money=19)
    st_ma.stake = 3
    st_ma.state_name = "SHOP"
    st_ma.reroll_cost = 5
    st_ma.blind_on_deck = "Boss"
    st_ma.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"state": "Defeated", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 600},
    }
    st_ma.jokers = [
        JokerCard(index=1, key="j_certificate", name="Certificate", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_trio", name="The Trio", rarity=3, sell_cost=4, ability={"Xmult": 3.0, "type": "Three of a Kind"}),
    ]
    st_ma.shop_jokers = [ShopItem(index=1, sort_id=986, key="j_merry_andy", set="Joker", name="Merry Andy", cost=7, rarity=2)]
    assert solve_shop(st_ma).action != "buy_joker", "Must NOT buy -1 hand size Merry Andy in A1 before The Hook!"

    # 6. Standard Pack with Hologram + Blackboard MUST pick 9D+Blue+m_wild over plain KingS+m_bonus!
    st_bs = _base_state(deck="b_yellow", ante=5, money=12)
    st_bs.stake = 3
    st_bs.state_name = "STANDARD_PACK"
    st_bs.pack_type = "STANDARD_PACK"
    st_bs.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_bs.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=2, key="j_flash", name="Flash Card", rarity=2, sell_cost=3, ability={"mult": 18}),
        JokerCard(index=3, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 1.75}),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
    ]
    st_bs.pack_cards = [
        {"index": 1, "set": "Enhanced", "rank": "King", "suit": "Spades", "enhancement": "m_bonus", "name": "KingS+m_bonus"},
        {"index": 2, "set": "Enhanced", "rank": "9", "suit": "Diamonds", "enhancement": "m_wild", "seal": "Blue", "name": "9D+Blue+m_wild"},
        {"index": 3, "set": "Default", "rank": "Queen", "suit": "Diamonds", "name": "QueenD"},
    ]
    p_bs = solve_pack(st_bs)
    assert p_bs.action == "pack_select" and p_bs.index == 2, f"Must pick 9D+Blue+m_wild over KingS+m_bonus, got {p_bs}"

    # 7. Ante 5 Small Blind shop (pwr >> Small) MUST NOT sell Burnt Joker for decaying Ice Cream!
    st_bi = _base_state(deck="b_yellow", ante=5, money=36)
    st_bi.stake = 3
    st_bi.state_name = "SHOP"
    st_bi.reroll_cost = 6
    st_bi.blind_on_deck = "Small"
    st_bi.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Upcoming", "chips_needed": 40000},
    }
    st_bi.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=25, visible=True)
    st_bi.jokers = [
        JokerCard(index=1, key="j_burnt", name="Burnt Joker", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 24}),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3),
    ]
    st_bi.shop_jokers = [ShopItem(index=1, sort_id=987, key="j_ice_cream", set="Joker", name="Ice Cream", cost=5, rarity=1, ability={"extra": {"chips": 100, "chip_mod": 5}})]
    dec_bi = solve_shop(st_bi)
    assert not (dec_bi.action == "sell_joker" and dec_bi.index == 1 and dec_bi.buy_after_sell_key == "j_ice_cream"), (
        f"Must NOT sell Burnt Joker for decaying Ice Cream in A5 Small shop, got {dec_bi}"
    )

    # 8. Joker Stencil at 4/5 slots (1 open slot) with weak filler MUST be able to swap filler -> xMult keeping empty slot!
    st_st = _base_state(deck="b_yellow", ante=7, money=95)
    st_st.stake = 3
    st_st.state_name = "SHOP"
    st_st.reroll_cost = 5
    st_st.blind_on_deck = "Boss"
    st_st.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 52500},
        "Big": {"state": "Defeated", "chips_needed": 78750},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Select", "chips_needed": 105000},
    }
    st_st.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_st.jokers = [
        JokerCard(index=1, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 140}}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 26}),
        JokerCard(index=4, key="j_joker", name="Joker", rarity=1, sell_cost=1, ability={"mult": 4}),
    ]
    st_st.shop_jokers = [ShopItem(index=1, sort_id=988, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1, ability={"extra": {"Xmult": 3.0}})]
    dec_st = solve_shop(st_st)
    assert dec_st.action == "sell_joker" and dec_st.index == 4 and dec_st.buy_after_sell_key == "j_cavendish", (
        f"With Joker Stencil at 4/5, must swap +4 Joker -> Cavendish keeping open slot (2x Stencil * 3x Cavendish = 6x!), got {dec_st}"
    )


def test_green_stake_g5_root_cause_fixes() -> None:
    """Green Stake G5 regression tests: A1 investment skip, Red Card A8 skips, Bootstraps final shop, Mouth Acrobat, Constellation, Soul, Blackboard, House."""
    # 1. Yellow Deck ($14) A1 Small on Green Stake MUST NOT skip naked for tag_investment (prevents instant A1 Big wipe)!
    st_inv3 = _base_state(deck="b_yellow", ante=1, money=14)
    st_inv3.stake = 3
    st_inv3.state_name = "BLIND_SELECT"
    st_inv3.blind_on_deck = "Small"
    st_inv3.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 300, "tag_key": "tag_investment"},
        "Big": {"state": "Upcoming", "chips_needed": 450},
        "Boss": {"key": "bl_goad", "name": "The Goad", "state": "Upcoming", "chips_needed": 600},
    }
    assert solve_blind_select(st_inv3).action == "select_blind", "Yellow Deck $14 Green Stake must NOT skip A1 Small for tag_investment!"

    # 2. Ante 8 with Red Card MUST NOT skip Glass card or Chariot (Steel) for +3 Mult!
    st_rc8 = _base_state(deck="b_yellow", ante=8, money=55)
    st_rc8.stake = 3
    st_rc8.state_name = "STANDARD_PACK"
    st_rc8.pack_type = "STANDARD_PACK"
    st_rc8.blind_on_deck = "Boss"
    st_rc8.blind_choices["Boss"] = {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000}
    st_rc8.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=30, visible=True)
    st_rc8.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 48}),
        JokerCard(index=4, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.85}),
    ]
    st_rc8.pack_cards = [
        {"index": 1, "set": "Enhanced", "rank": "Queen", "suit": "Hearts", "enhancement": "m_stone", "name": "QueenH+m_stone"},
        {"index": 2, "set": "Enhanced", "rank": "8", "suit": "Hearts", "enhancement": "m_glass", "name": "8H+m_glass"},
        {"index": 3, "set": "Default", "rank": "5", "suit": "Clubs", "name": "5C"},
    ]
    p_rc8 = solve_pack(st_rc8)
    assert p_rc8.action == "pack_select" and p_rc8.index == 2, f"Ante 8 Red Card must take Glass over +3 Mult skip, got {p_rc8}"

    # 3. Final shop (dev_rounds == 0) with Bootstraps at $55 facing 600k Violet Vessel (0% win chance) MUST reroll even at rc=$8!
    st_vv = _base_state(deck="b_yellow", ante=8, money=55)
    st_vv.stake = 3
    st_vv.state_name = "SHOP"
    st_vv.reroll_cost = 8
    st_vv.blind_on_deck = "Boss"
    st_vv.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000},
    }
    st_vv.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=25, visible=True)
    st_vv.jokers = [
        JokerCard(index=1, key="j_lusty_joker", name="Lusty Joker", edition="foil", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_smeared", name="Smeared Joker", edition="holo", rarity=2, sell_cost=4),
        JokerCard(index=3, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
    ]
    assert solve_shop(st_vv).action == "reroll", "Bootstraps at $55 with 0% win chance on final 600k Violet Vessel MUST reroll!"

    # 4. Ante 4 shop MUST NOT sell Constellation for To the Moon(foil) when Certificate filler exists!
    st_con = _base_state(deck="b_yellow", ante=4, money=41)
    st_con.stake = 3
    st_con.state_name = "SHOP"
    st_con.reroll_cost = 6
    st_con.blind_on_deck = "Boss"
    st_con.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 8000},
        "Big": {"state": "Defeated", "chips_needed": 12000},
        "Boss": {"key": "bl_psychic", "name": "The Psychic", "state": "Select", "chips_needed": 16000},
    }
    st_con.jokers = [
        JokerCard(index=1, key="j_runner", name="Runner", edition="foil", rarity=1, sell_cost=3, ability={"extra": {"chips": 75}}),
        JokerCard(index=2, key="j_certificate", name="Certificate", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_mystic_summit", name="Mystic Summit", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.0}),
    ]
    st_con.shop_jokers = [ShopItem(index=1, sort_id=990, key="j_to_the_moon", set="Joker", name="To the Moon", cost=7, rarity=2, edition="foil")]
    dec_con = solve_shop(st_con)
    assert not (dec_con.action == "sell_joker" and dec_con.index == 5), f"Must NOT sell Constellation when Certificate exists, got {dec_con}"

    # 5. Full 5/5 Arcana Pack with c_soul and weak +4 Joker at ~60% immediate survival MUST sell filler for The Soul!
    st_sl = _base_state(deck="b_yellow", ante=3, money=15)
    st_sl.stake = 3
    st_sl.state_name = "ARCANA_PACK"
    st_sl.pack_type = "ARCANA_PACK"
    st_sl.blind_on_deck = "Big"
    st_sl.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 2600},
        "Big": {"state": "Select", "chips_needed": 3900},
        "Boss": {"key": "bl_window", "name": "The Window", "state": "Upcoming", "chips_needed": 5200},
    }
    st_sl.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=8, visible=True)
    st_sl.jokers = [
        JokerCard(index=1, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_mystic_summit", name="Mystic Summit", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_joker", name="Joker", rarity=1, sell_cost=1, ability={"mult": 4}),
    ]
    st_sl.pack_cards = [
        {"index": 1, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "min_highlighted": 1, "max_highlighted": 1},
        {"index": 2, "key": "c_soul", "set": "Spectral", "name": "The Soul"},
        {"index": 3, "key": "c_strength", "set": "Tarot", "name": "Strength", "min_highlighted": 1, "max_highlighted": 2},
    ]
    p_sl = solve_pack(st_sl)
    assert p_sl.action == "sell_joker" and p_sl.index in (4, 5), f"Must sell weak filler for The Soul in Ante 3, got {p_sl}"

    # 6. High Card build at $14 facing The House MUST NOT burn $10 rerolling The House!
    st_hs = _base_state(deck="b_yellow", ante=5, money=14)
    st_hs.stake = 3
    st_hs.state_name = "BLIND_SELECT"
    st_hs.vouchers = ["v_directors_cut"]
    st_hs.blind_on_deck = "Boss"
    st_hs.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Defeated", "chips_needed": 30000},
        "Boss": {"key": "bl_house", "name": "The House", "state": "Select", "chips_needed": 40000},
    }
    st_hs.hands["High Card"] = HandInfo(name="High Card", level=4, chips=35, mult=4, l_chips=10, l_mult=1, played=25, visible=True)
    st_hs.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 1.25}),
    ]
    assert solve_blind_select(st_hs).action == "select_blind", "High Card build at $14 must NOT burn $10 rerolling The House!"

    # 7. High Card build in A7 Buffoon Pack [Ice Cream, Blackboard] MUST swap for 3x Blackboard!
    st_bb7 = _base_state(deck="b_yellow", ante=7, money=7)
    st_bb7.stake = 3
    st_bb7.state_name = "BUFFOON_PACK"
    st_bb7.pack_type = "BUFFOON_PACK"
    st_bb7.blind_on_deck = "Small"
    st_bb7.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 60000},
        "Big": {"state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_arm", "name": "The Arm", "state": "Upcoming", "chips_needed": 120000},
    }
    st_bb7.hands["High Card"] = HandInfo(name="High Card", level=5, chips=45, mult=5, l_chips=10, l_mult=1, played=35, visible=True)
    st_bb7.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 1.75}),
    ]
    st_bb7.pack_cards = [
        {"index": 1, "key": "j_ice_cream", "set": "Joker", "name": "Ice Cream", "rarity": 1, "can_select": True},
        {"index": 2, "key": "j_blackboard", "set": "Joker", "name": "Blackboard", "rarity": 2, "can_select": True},
    ]
    p_bb7 = solve_pack(st_bb7)
    assert p_bb7.action == "sell_joker" and p_bb7.index in (1, 2, 3, 4), f"High Card build in A7 must take 3x Blackboard, got {p_bb7}"

    # 8. Ante 7 with 0 xMult at $20 MUST NOT buy luxury voucher v_wasteful ($10) leaving $10 facing The Needle!
    st_w7 = _base_state(deck="b_yellow", ante=7, money=20)
    st_w7.stake = 3
    st_w7.state_name = "SHOP"
    st_w7.reroll_cost = 5
    st_w7.blind_on_deck = "Small"
    st_w7.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 60000},
        "Big": {"state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 60000},
    }
    st_w7.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=30, visible=True)
    st_w7.jokers = [
        JokerCard(index=1, key="j_fibonacci", name="Fibonacci", edition="foil", rarity=2, sell_cost=4),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_sly", name="Sly Joker", edition="foil", rarity=1, sell_cost=3, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
    ]
    st_w7.shop_vouchers = [ShopItem(index=1, sort_id=991, key="v_wasteful", set="Voucher", name="Wasteful", cost=10)]
    assert solve_shop(st_w7).action != "buy_voucher", "Ante 7 with 0 xMult at $20 must NOT buy v_wasteful ($10)!"


def test_green_stake_g11_root_cause_fixes() -> None:
    """Verify G11 structural fixes from G10 80-game forensic audit."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_shop_consumable

    # 1. [034145] On The Mark, every face-down card IS a face card (10 chips + Photograph*HangingChad = 8x)!
    st_mk = _base_state(deck="b_yellow", ante=5, money=2)
    st_mk.stake = 3
    st_mk.state_name = "SELECTING_HAND"
    st_mk.hands_left = 2
    st_mk.discards_left = 0
    st_mk.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=40000, boss=True, disabled=False)
    st_mk.hands["High Card"] = HandInfo(name="High Card", level=4, chips=35, mult=4, l_chips=10, l_mult=1, played=10, visible=True)
    st_mk.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    hid_face = PlayingCard(index=1, sort_id=1, hidden=True, rank="??", rank_id=0, suit="??", base_chips=0)
    vis_ace = _card(2, "Ace", "Clubs")
    res_hid = score_hand(st_mk, [hid_face], [vis_ace], st_mk.jokers)
    res_ace = score_hand(st_mk, [vis_ace], [hid_face], st_mk.jokers)
    assert res_hid.expected_score > res_ace.expected_score * 4.0, (
        f"The Mark hidden card must trigger PhotoChad (8x) + 10 chips: hid={res_hid.expected_score} vs ace={res_ace.expected_score}"
    )

    # 2. [034253] PhotoChad facing The Mark MUST NEVER sell Photograph for 0-mult Spare Trousers!
    st_pc_mk = _base_state(deck="b_yellow", ante=5, money=7)
    st_pc_mk.stake = 3
    st_pc_mk.state_name = "SHOP"
    st_pc_mk.reroll_cost = 12
    st_pc_mk.blind_on_deck = "Boss"
    st_pc_mk.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_mark", "name": "The Mark", "state": "Select", "chips_needed": 40000},
    }
    st_pc_mk.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=12, visible=True)
    st_pc_mk.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_pc_mk.shop_jokers = [
        ShopItem(index=1, sort_id=9101, key="j_trousers", set="Joker", name="Spare Trousers", cost=6, rarity=2, ability={"mult": 0}),
    ]
    dec_pc_mk = solve_shop(st_pc_mk)
    assert not (dec_pc_mk.action == "sell_joker" and dec_pc_mk.index == 5), f"Must NEVER sell Photograph out of PhotoChad for Spare Trousers on The Mark: {dec_pc_mk}"

    # 3. [034827] Hanging Chad(holo) + Odd Todd + Ramen facing The Fish MUST buy $5 Photograph (PhotoChad)!
    st_pc_f = _base_state(deck="b_yellow", ante=6, money=16)
    st_pc_f.stake = 3
    st_pc_f.state_name = "SHOP"
    st_pc_f.hands_left = 5
    st_pc_f.reroll_cost = 5
    st_pc_f.blind_on_deck = "Big"
    st_pc_f.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_fish", "name": "The Fish", "state": "Upcoming", "chips_needed": 72000},
    }
    st_pc_f.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=25, visible=True)
    st_pc_f.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", edition="holo", rarity=1, sell_cost=4),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
    ]
    st_pc_f.shop_jokers = [
        ShopItem(index=1, sort_id=9102, key="j_photograph", set="Joker", name="Photograph", cost=5, rarity=1),
    ]
    dec_pc_f = solve_shop(st_pc_f)
    assert dec_pc_f.action == "sell_joker" and dec_pc_f.buy_after_sell_key == "j_photograph" and dec_pc_f.index == 2, (
        f"Must swap Odd Todd -> Photograph to complete PhotoChad on The Fish! Got {dec_pc_f}"
    )

    # 4. [033405] Card Sharp on The Eye with Abstract Joker MUST NOT sell Card Sharp for Blue Joker!
    st_cs_e = _base_state(deck="b_yellow", ante=6, money=25)
    st_cs_e.stake = 3
    st_cs_e.state_name = "SHOP"
    st_cs_e.reroll_cost = 10
    st_cs_e.blind_on_deck = "Small"
    st_cs_e.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 36000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 54000},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Upcoming", "chips_needed": 72000},
    }
    st_cs_e.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=24, visible=True)
    st_cs_e.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 34}),
        JokerCard(index=2, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.85}),
        JokerCard(index=4, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_cs_e.shop_jokers = [
        ShopItem(index=1, sort_id=9103, key="j_blue_joker", set="Joker", name="Blue Joker", cost=5, rarity=1),
    ]
    dec_cs_e = solve_shop(st_cs_e)
    assert not (dec_cs_e.action == "sell_joker" and dec_cs_e.index == 5), f"Must NOT sell Card Sharp for Blue Joker on The Eye: {dec_cs_e}"

    # 5. [030656/035156] 2-step knapsack with v_telescope MUST NOT piggyback swap Ancient Joker -> Popcorn in a Flush build!
    st_anc_tel = _base_state(deck="b_yellow", ante=5, money=30)
    st_anc_tel.stake = 3
    st_anc_tel.state_name = "SHOP"
    st_anc_tel.reroll_cost = 10
    st_anc_tel.blind_on_deck = "Big"
    st_anc_tel.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 80000},
    }
    st_anc_tel.hands["Flush"] = HandInfo(name="Flush", level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=22, visible=True)
    st_anc_tel.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", edition="foil", rarity=1, sell_cost=4, ability={"mult": 32}),
        JokerCard(index=5, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_anc_tel.shop_jokers = [
        ShopItem(index=1, sort_id=9104, key="j_popcorn", set="Joker", name="Popcorn", cost=5, rarity=1, ability={"mult": 20}),
    ]
    st_anc_tel.shop_vouchers = [
        ShopItem(index=1, sort_id=9105, key="v_telescope", set="Voucher", name="Telescope", cost=10),
    ]
    dec_anc_tel = solve_shop(st_anc_tel)
    assert not (dec_anc_tel.action == "sell_joker" and dec_anc_tel.index == 5), f"2-step knapsack must NOT piggyback Ancient -> Popcorn onto Telescope: {dec_anc_tel}"

    # 6. [034123] Campfire in Ante 5 MUST USE Blue Seal primary Planet (Mercury) instead of selling it!
    st_cf_pl = _base_state(deck="b_yellow", ante=5, money=24)
    st_cf_pl.stake = 3
    st_cf_pl.state_name = "SHOP"
    st_cf_pl.blind_on_deck = "Big"
    st_cf_pl.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_flint", "name": "The Flint", "state": "Upcoming", "chips_needed": 40000},
    }
    st_cf_pl.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=14, visible=True)
    st_cf_pl.jokers = [
        JokerCard(index=1, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.25}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_raised_fist", name="Raised Fist", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_mime", name="Mime", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_photograph", name="Photograph", edition="foil", rarity=1, sell_cost=4),
    ]
    st_cf_pl.consumables = [ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury", can_use=True, sell_cost=1)]
    cdec_cf = decide_shop_consumable(st_cf_pl)
    assert cdec_cf is not None and cdec_cf.action == "use", f"Campfire in Ante 5 must USE primary Mercury planet, not sell it: {cdec_cf}"

    # 7. [034827] Ante 8 Verdant Leaf (200k) with held Justice + Hanging Chad + expendable Ice Cream MUST NOT reroll into Violet Vessel!
    st_vl_j = _base_state(deck="b_yellow", ante=8, money=17)
    st_vl_j.stake = 3
    st_vl_j.state_name = "BLIND_SELECT"
    st_vl_j.hands_left = 5
    st_vl_j.blind_on_deck = "Boss"
    st_vl_j.vouchers = ["v_directors_cut"]
    st_vl_j.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Select", "chips_needed": 200000},
    }
    st_vl_j.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=33, visible=True)
    st_vl_j.jokers = [
        JokerCard(index=1, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 65, "chip_mod": 5}}),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", edition="holo", rarity=1, sell_cost=4),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=5, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_vl_j.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", can_use=True, sell_cost=1)]
    bdec_vl = solve_blind_select(st_vl_j)
    assert bdec_vl.action == "select_blind", f"Must NOT reroll free Verdant Leaf (with Ice Cream + Justice + Chad) into Violet Vessel: {bdec_vl}"

    # 8. [034123] free_rerolls > 0 MUST NOT wipe $6 Ramen off the shelf before buying/swapping it!
    st_fr_rm = _base_state(deck="b_yellow", ante=2, money=9)
    st_fr_rm.stake = 3
    st_fr_rm.state_name = "SHOP"
    st_fr_rm.free_rerolls = 1
    st_fr_rm.reroll_cost = 5
    st_fr_rm.blind_on_deck = "Small"
    st_fr_rm.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 1800},
    }
    st_fr_rm.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_scary_face", name="Scary Face", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_chaos", name="Chaos the Clown", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 0}),
    ]
    st_fr_rm.shop_jokers = [
        ShopItem(index=1, sort_id=9106, key="j_ramen", set="Joker", name="Ramen", cost=6, rarity=2, ability={"x_mult": 2.0}),
    ]
    st_fr_rm.shop_boosters = [
        ShopItem(index=1, sort_id=9107, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4),
    ]
    dec_fr_rm = solve_shop(st_fr_rm)
    assert dec_fr_rm.action != "reroll", f"Free reroll MUST NOT wipe Ramen off the shelf: {dec_fr_rm}"

    # 9. [034200] Safe Ante 2 build at $20 cash MUST NOT paid-reroll below $25 interest cap!
    st_a2_rr = _base_state(deck="b_yellow", ante=2, money=20)
    st_a2_rr.stake = 3
    st_a2_rr.state_name = "SHOP"
    st_a2_rr.reroll_cost = 5
    st_a2_rr.blind_on_deck = "Small"
    st_a2_rr.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_mark", "name": "The Mark", "state": "Upcoming", "chips_needed": 1800},
    }
    st_a2_rr.jokers = [
        JokerCard(index=1, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Two Pair"}),
        JokerCard(index=2, key="j_cloud_9", name="Cloud 9", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_a2_rr.shop_jokers = [
        ShopItem(index=1, sort_id=9108, key="j_8_ball", set="Joker", name="8 Ball", cost=5, rarity=1),
    ]
    dec_a2_rr = solve_shop(st_a2_rr)
    assert dec_a2_rr.action != "reroll", f"Safe Ante 2 build at $20 must protect $25 interest cap and NOT reroll: {dec_a2_rr}"


def test_green_stake_g16_root_cause_fixes() -> None:
    # 1. [071730] Ante 4 Big Blind owning Blueprint MUST buy Constellation instead of zero_tempo_scaler deleting it!
    st_cb4 = _base_state(deck="b_yellow", ante=4, money=14)
    st_cb4.stake = 3
    st_cb4.round = 10
    st_cb4.state_name = "SHOP"
    st_cb4.reroll_cost = 5
    st_cb4.blind_on_deck = "Big"
    st_cb4.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_cb4.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=14, visible=True)
    st_cb4.jokers = [
        JokerCard(index=1, key="j_runner", name="Runner", rarity=1, sell_cost=2, ability={"extra": {"chips": 75}}),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_wily", name="Wily Joker", rarity=1, sell_cost=2, ability={"t_chips": 100, "type": "Three of a Kind"}),
        JokerCard(index=4, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=5, key="j_fortune_teller", name="Fortune Teller", rarity=1, sell_cost=2, ability={"mult": 12}),
    ]
    st_cb4.shop_jokers = [
        ShopItem(index=1, sort_id=9601, key="j_constellation", set="Joker", name="Constellation", cost=6, rarity=2, ability={"x_mult": 1.0}),
    ]
    dec_cb4 = solve_shop(st_cb4)
    assert dec_cb4.action == "sell_joker" and getattr(dec_cb4, "buy_after_sell_key", None) == "j_constellation", (
        f"A4 Big Blind with Blueprint must buy Constellation instead of blocking/rerolling over it: {dec_cb4}"
    )

    # 2. [072749] Ante 5 rich ($62) with 0 strong xMults MUST buy Baseball Card even with 0 current Uncommons!
    st_bb5 = _base_state(deck="b_yellow", ante=5, money=62)
    st_bb5.stake = 3
    st_bb5.round = 12
    st_bb5.state_name = "SHOP"
    st_bb5.reroll_cost = 20
    st_bb5.blind_on_deck = "Small"
    st_bb5.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_bb5.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_bb5.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_golden", name="Golden Joker", rarity=1, edition="holo", sell_cost=4),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_odd_todd", name="Odd Todd", rarity=1, edition="foil", sell_cost=4),
    ]
    st_bb5.shop_jokers = [
        ShopItem(index=1, sort_id=9602, key="j_baseball", set="Joker", name="Baseball Card", cost=8, rarity=3),
    ]
    dec_bb5 = solve_shop(st_bb5)
    assert dec_bb5.action == "sell_joker" and getattr(dec_bb5, "buy_after_sell_key", None) == "j_baseball", (
        f"Rich ($62) A5 build with 0 strong xMults must buy Baseball Card: {dec_bb5}"
    )

    # 3. [071142] Below-$25 principal ($12) in A5 safe for next blind MUST NOT bleed cash on $4 non-Telescope Celestial Pack!
    st_c5 = _base_state(deck="b_yellow", ante=5, money=12)
    st_c5.stake = 3
    st_c5.round = 13
    st_c5.state_name = "SHOP"
    st_c5.reroll_cost = 20
    st_c5.blind_on_deck = "Big"
    st_c5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_c5.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_c5.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2, "type": "Pair"}),
    ]
    st_c5.shop_boosters = [
        ShopItem(index=1, sort_id=9603, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4),
    ]
    dec_c5 = solve_shop(st_c5)
    assert dec_c5.action != "buy_booster", f"Below-$25 ($12) safe A5 build must preserve $25 interest instead of opening non-Telescope Celestial Pack: {dec_c5}"

    # 4. [072014] Ante 5 Big Blind Buffoon Pack MUST NOT sell Mr. Bones for Shortcut when Boss survival is shaky!
    st_bn_pk = _base_state(deck="b_yellow", ante=5, money=16)
    st_bn_pk.stake = 3
    st_bn_pk.round = 13
    st_bn_pk.state_name = "BUFFOON_PACK"
    st_bn_pk.pack_type = "BUFFOON_PACK"
    st_bn_pk.pack_choices_left = 1
    st_bn_pk.blind_on_deck = "Big"
    st_bn_pk.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 40000},
    }
    st_bn_pk.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=14, visible=True)
    st_bn_pk.jokers = [
        JokerCard(index=1, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 12}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 75, "chip_mod": 5}}),
        JokerCard(index=4, key="j_mr_bones", name="Mr. Bones", rarity=2, sell_cost=2),
        JokerCard(index=5, key="j_swashbuckler", name="Swashbuckler", rarity=1, edition="foil", sell_cost=4, ability={"mult": 12}),
    ]
    st_bn_pk.pack_cards = [
        {"index": 1, "key": "j_shortcut", "set": "Joker", "name": "Shortcut", "rarity": 2, "cost": 7, "ability": {}, "can_select": True},
        {"index": 2, "key": "j_joker", "set": "Joker", "name": "Joker", "rarity": 1, "cost": 2, "ability": {"mult": 4}, "can_select": True},
    ]
    pdec_bn = solve_pack(st_bn_pk)
    assert not (pdec_bn.action == "sell_joker" and pdec_bn.index == 4), (
        f"Ante 5 Buffoon Pack must NOT sell Mr. Bones for Shortcut when shaky vs Boss: {pdec_bn}"
    )

    # 5. [073018] Ante 2 MUST NOT swap Square Joker -> Loyalty Card!
    st_lc2 = _base_state(deck="b_yellow", ante=2, money=28)
    st_lc2.stake = 3
    st_lc2.round = 4
    st_lc2.state_name = "SHOP"
    st_lc2.reroll_cost = 20
    st_lc2.blind_on_deck = "Big"
    st_lc2.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 1350},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 1800},
    }
    st_lc2.jokers = [
        JokerCard(index=1, key="j_devious", name="Devious Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_business", name="Business Card", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_trading", name="Trading Card", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 12, "chip_mod": 4}}),
        JokerCard(index=5, key="j_mystic_summit", name="Mystic Summit", rarity=1, sell_cost=2, ability={"mult": 15}),
    ]
    st_lc2.shop_jokers = [
        ShopItem(index=1, sort_id=9604, key="j_loyalty_card", set="Joker", name="Loyalty Card", cost=5, rarity=2),
    ]
    dec_lc2 = solve_shop(st_lc2)
    assert not (dec_lc2.action == "sell_joker" and getattr(dec_lc2, "buy_after_sell_key", None) == "j_loyalty_card"), (
        f"Ante 2 must NEVER swap Square Joker for Loyalty Card: {dec_lc2}"
    )


def test_green_stake_g22_root_cause_fixes() -> None:
    """Verify G22 fixes from G21 21-loss audit (Pareidolia+Mark reroll/sell, 0% Eye Director's Cut bailout, scaled Supernova/Trousers protection, A6 Foil econ block, A5 Rocket pack guard)."""
    from balatro_ai.runner import _find_plant_pareidolia_sell_index
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.shop_solver import solve_blind_select, solve_shop

    # 1. [113746] Pareidolia + Blackboard + Card Sharp facing A7 The Mark with Director's Cut & $39 MUST reroll The Mark (and if stuck inside, sell Pareidolia)!
    st_pm = _base_state(deck="b_yellow", ante=7, money=39)
    st_pm.stake = 3
    st_pm.state_name = "BLIND_SELECT"
    st_pm.blind_on_deck = "Boss"
    st_pm.vouchers = ["v_directors_cut", "v_grabber"]
    st_pm.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=19, visible=True)
    st_pm.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_mark", "name": "The Mark", "state": "Select", "chips_needed": 120000},
    }
    st_pm.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_pareidolia", name="Pareidolia", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    dec_pm = solve_blind_select(st_pm)
    assert dec_pm.action == "reroll_boss", f"Pareidolia + Blackboard + Card Sharp facing The Mark with $39 + Director's Cut MUST reroll! Got {dec_pm}"
    st_pm_in = _base_state(deck="b_yellow", ante=7, money=29)
    st_pm_in.stake = 3
    st_pm_in.state_name = "SELECTING_HAND"
    st_pm_in.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=120000, boss=True, disabled=False)
    st_pm_in.jokers = list(st_pm.jokers)
    assert _find_plant_pareidolia_sell_index(st_pm_in) == 2, "If entering The Mark with Pareidolia+Blackboard, must sell Pareidolia!"

    # 2. [111908] Ante 6 Boss shop MUST NOT swap Gros Michel for Foil Delayed Gratification!
    st_dg = _base_state(deck="b_yellow", ante=6, money=20)
    st_dg.stake = 3
    st_dg.state_name = "SHOP"
    st_dg.reroll_cost = 20
    st_dg.blind_on_deck = "Boss"
    st_dg.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Select", "chips_needed": 72000},
    }
    st_dg.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=4, key="j_bull", name="Bull", edition="polychrome", rarity=2, sell_cost=4),
        JokerCard(index=5, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"mult": 15}),
    ]
    st_dg.shop_jokers = [
        ShopItem(index=1, sort_id=996, key="j_delayed_grat", set="Joker", name="Delayed Gratification", edition="foil", cost=6, rarity=1),
    ]
    dec_dg = solve_shop(st_dg)
    assert dec_dg.action != "sell_joker", f"Ante 6 MUST NOT swap Gros Michel for Foil Delayed Gratification! Got {dec_dg}"

    # 3. [113104] Ante 5 shop MUST NOT sacrifice scaled Supernova for Burglar when Raised Fist is sellable!
    st_sn = _base_state(deck="b_yellow", ante=5, money=25)
    st_sn.stake = 3
    st_sn.state_name = "SHOP"
    st_sn.reroll_cost = 20
    st_sn.blind_on_deck = "Small"
    st_sn.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=28, visible=True)
    st_sn.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_sn.jokers = [
        JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.95}),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_sn.shop_jokers = [
        ShopItem(index=1, sort_id=997, key="j_burglar", set="Joker", name="Burglar", cost=6, rarity=2),
    ]
    dec_sn = solve_shop(st_sn)
    assert not (dec_sn.action == "sell_joker" and dec_sn.index == 4), f"MUST NOT dump scaled Supernova (+28 Mult) instead of Raised Fist for Burglar! Got {dec_sn}"

    # 4. [112024] Ante 5 Buffoon Pack MUST NOT sell Rocket for +4 Mult Jimbo (j_joker)!
    st_rk = _base_state(deck="b_yellow", ante=5, money=25)
    st_rk.stake = 3
    st_rk.state_name = "SMODS_BOOSTER_OPENED"
    st_rk.blind_on_deck = "Small"
    st_rk.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=25, visible=True)
    st_rk.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_rk.jokers = [
        JokerCard(index=1, key="j_rocket", name="Rocket", rarity=2, sell_cost=3, ability={"extra": {"dollars": 5}}),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_square", name="Square Joker", edition="foil", rarity=1, sell_cost=3, ability={"extra": {"chips": 140}}),
        JokerCard(index=5, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
    ]
    st_rk.pack_cards = [
        {"index": 1, "key": "j_joker", "name": "Joker", "set": "Joker", "rarity": 1, "cost": 2, "ability": {"mult": 4}},
        {"index": 2, "key": "j_juggler", "name": "Juggler", "set": "Joker", "rarity": 1, "cost": 4, "ability": {}},
    ]
    dec_rk = solve_pack(st_rk)
    assert not (dec_rk.action == "sell_joker" and dec_rk.index == 1), f"Ante 5 Buffoon Pack MUST NOT sell Rocket for +4 Mult Joker! Got {dec_rk}"


def test_green_stake_g25_root_cause_fixes() -> None:
    """Regression suite for G25 Green Stake xMult acquisition and tactical fixes."""
    # 1. [G24-02/12] A4 Pre-Boss with $26 + Standard Pack on shelf + j_hologram MUST buy j_hologram instead of rerolling it away!
    st_h12 = _base_state(deck="b_yellow", ante=4, money=26)
    st_h12.stake = 3
    st_h12.round = 11
    st_h12.state_name = "SHOP"
    st_h12.reroll_cost = 5
    st_h12.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
    st_h12.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 8000},
    }
    st_h12.jokers = [
        JokerCard(index=1, key="j_greedy_joker", name="Greedy Joker", rarity=1, edition="holo", sell_cost=4),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=5, key="j_fortune_teller", name="Fortune Teller", rarity=1, sell_cost=2, ability={"mult": 14}),
    ]
    st_h12.shop_jokers = [
        ShopItem(index=1, sort_id=9501, key="j_hologram", set="Joker", name="Hologram", cost=5, rarity=2, ability={"x_mult": 1.0, "extra": 0.25}),
    ]
    st_h12.shop_boosters = [
        ShopItem(index=1, sort_id=9502, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=3),
    ]
    dec_h12 = solve_shop(st_h12)
    assert dec_h12.action == "sell_joker" and dec_h12.buy_after_sell_key == "j_hologram", (
        f"A4 Pre-Boss with 0 XM, $26, and Standard Pack MUST buy Hologram instead of wiping it! Got {dec_h12}"
    )

    # 2. [G24-08] A5 $61 with Baseball + Fibonacci (sole +Mult!) + Blackboard + Ramen + Ancient MUST swap Ancient -> Hologram!
    st_h08 = _base_state(deck="b_yellow", ante=5, money=61)
    st_h08.stake = 3
    st_h08.round = 12
    st_h08.state_name = "SHOP"
    st_h08.reroll_cost = 6
    st_h08.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=10, visible=True)
    st_h08.hands["Two Pair"] = HandInfo(name="Two Pair", level=2, chips=40, mult=3, l_chips=20, l_mult=1, played=12, visible=True)
    st_h08.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_h08.jokers = [
        JokerCard(index=1, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_fibonacci", name="Fibonacci", rarity=2, sell_cost=4),
        JokerCard(index=3, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
        JokerCard(index=5, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_h08.shop_jokers = [
        ShopItem(index=1, sort_id=9503, key="j_hologram", set="Joker", name="Hologram", cost=7, rarity=2, ability={"x_mult": 1.0, "extra": 0.25}),
    ]
    dec_h08 = solve_shop(st_h08)
    assert dec_h08.action == "sell_joker" and dec_h08.buy_after_sell_key == "j_hologram" and dec_h08.index != 2, (
        f"Must upgrade Ancient/Ramen -> Hologram without treating sole +Mult Fibonacci as disposable filler! Got {dec_h08}"
    )

    # 3. [G24-02] A4 $37 holding Brainstorm + Vampire (1.2x) MUST NOT sell Vampire for Smeared Joker!
    st_v02 = _base_state(deck="b_yellow", ante=4, money=37)
    st_v02.stake = 3
    st_v02.state_name = "SHOP"
    st_v02.reroll_cost = 20
    st_v02.hands["Flush"] = HandInfo(name="Flush", level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=8, visible=True)
    st_v02.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_flint", "name": "The Flint", "state": "Upcoming", "chips_needed": 16000},
    }
    st_v02.jokers = [
        JokerCard(index=1, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_droll", name="Droll Joker", rarity=1, edition="foil", sell_cost=4, ability={"t_mult": 10, "type": "Flush"}),
        JokerCard(index=5, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.2}),
    ]
    st_v02.shop_jokers = [
        ShopItem(index=1, sort_id=9504, key="j_smeared", set="Joker", name="Smeared Joker", cost=7, rarity=2),
    ]
    dec_v02 = solve_shop(st_v02)
    assert not (dec_v02.action == "sell_joker" and dec_v02.index == 5 and dec_v02.buy_after_sell_key == "j_smeared"), (
        f"Must NOT dump Vampire (1.2x) next to Brainstorm for Smeared Joker! Got {dec_v02}"
    )

    # 4. [G24-03] A8 Pre-Boss Crimson Heart with Stencil + Blackboard + Director's Cut ($24) MUST NOT buy $3 Splash decoy!
    st_dc03 = _base_state(deck="b_yellow", ante=8, money=24)
    st_dc03.stake = 3
    st_dc03.round = 22
    st_dc03.state_name = "SHOP"
    st_dc03.reroll_cost = 20
    st_dc03.vouchers = ["v_directors_cut"]
    st_dc03.hands["Pair"] = HandInfo(name="Pair", level=15, chips=220, mult=16, l_chips=15, l_mult=1, played=42, visible=True)
    st_dc03.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000},
    }
    st_dc03.jokers = [
        JokerCard(index=1, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4),
        JokerCard(index=2, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_dc03.shop_jokers = [
        ShopItem(index=1, sort_id=9505, key="j_splash", set="Joker", name="Splash", cost=3, rarity=1),
    ]
    dec_dc03 = solve_shop(st_dc03)
    assert not (dec_dc03.action == "buy_joker" and dec_dc03.index == 1), (
        f"Stencil + Director's Cut must NOT buy $3 Splash decoy before rerolling Crimson Heart! Got {dec_dc03}"
    )

    # 5. [G24-15] A4 $45 with 1 strong xMult MUST reroll $5 surplus above $25 cap!
    st_r15 = _base_state(deck="b_yellow", ante=4, money=45)
    st_r15.stake = 3
    st_r15.round = 10
    st_r15.state_name = "SHOP"
    st_r15.reroll_cost = 5
    st_r15.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=14, visible=True)
    st_r15.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_r15.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 16}),
        JokerCard(index=3, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
    ]
    st_r15.shop_jokers = []
    dec_r15 = solve_shop(st_r15)
    assert dec_r15.action == "reroll", f"A4 with $45 ($20 idle above $25 cap!) and only 1 strong xMult must reroll $5: {dec_r15}"


def test_shop_solver_phase1_to_3_regressions() -> None:
    """Phase 1-3 shop_solver regressions:
    1. v_seed_money eff_cap principal floor ($25, not $50)
    2. j_chaos free_rerolls > 0 protection
    3. Multi-sale Blueprint liquidation in shop
    """
    from balatro_ai.solver.shop_solver import _principal_floor

    # 1. v_seed_money eff_cap: principal floor must be 25 (not 50!) so $32 cash isn't frozen
    st_sm = base_state(deck="b_yellow", ante=4, money=32, stake=3, state_name="SHOP")
    st_sm.vouchers = ["v_seed_money"]
    st_sm.interest_cap = 50
    assert _principal_floor(st_sm) == 25, f"v_seed_money principal floor must be 25, got {_principal_floor(st_sm)}"
    st_sm.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_sm.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=12, visible=True)
    st_sm.jokers = [
        make_joker("j_green_joker", index=1, sell_cost=2, ability={"mult": 22}),
        make_joker("j_blue_joker", index=2, sell_cost=2),
        make_joker("j_cavendish", index=3, sell_cost=2),
    ]
    st_sm.shop_boosters = [
        ShopItem(index=1, sort_id=9501, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4),
    ]
    dec_sm = solve_shop(st_sm)
    assert dec_sm.action == "buy_booster", f"$32 cash with v_seed_money & open joker slots must buy $4 Buffoon Pack! Got {dec_sm}"

    # 2. j_chaos free_rerolls > 0 protection: never sell Chaos the Clown while free reroll is available
    st_ch = base_state(deck="b_yellow", ante=3, money=12, stake=3, state_name="SHOP")
    st_ch.free_rerolls = 1
    st_ch.reroll_cost = 0
    st_ch.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 2600},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 3900},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 5200},
    }
    st_ch.jokers = [
        make_joker("j_chaos", index=1, sell_cost=2),
        make_joker("j_banner", index=2, sell_cost=2),
        make_joker("j_half", index=3, sell_cost=2, ability={"mult": 20}),
        make_joker("j_blue_joker", index=4, sell_cost=2),
        make_joker("j_jolly", index=5, sell_cost=2),
    ]
    st_ch.shop_jokers = [
        ShopItem(index=1, sort_id=9502, key="j_abstract", name="Abstract Joker", set="Joker", cost=4, rarity=1),
    ]
    dec_ch = solve_shop(st_ch)
    assert not (dec_ch.action == "sell_joker" and dec_ch.index == 1), f"Must NOT sell j_chaos while free_rerolls > 0! Got {dec_ch}"

    # 3. Multi-sale Blueprint liquidation: $3 cash + two sellable fillers ($4 each) affords $10 Blueprint
    st_ml = base_state(deck="b_yellow", ante=4, money=3, stake=3, state_name="SHOP")
    st_ml.reroll_cost = 20
    st_ml.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_ml.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=16, visible=True)
    st_ml.jokers = [
        make_joker("j_green_joker", index=1, sell_cost=2, ability={"mult": 34}),
        make_joker("j_cavendish", index=2, sell_cost=2),
        make_joker("j_blue_joker", index=3, sell_cost=2),
        make_joker("j_joker", index=4, sell_cost=4),
        make_joker("j_greedy_joker", index=5, sell_cost=4),
    ]
    st_ml.shop_jokers = [
        ShopItem(index=1, sort_id=9503, key="j_blueprint", name="Blueprint", set="Joker", cost=10, rarity=3),
    ]
    dec_ml = solve_shop(st_ml)
    assert dec_ml.action == "sell_joker" and dec_ml.index in (4, 5), (
        f"Must sell weak filler to liquidate toward $10 Blueprint! Got {dec_ml}"
    )


def test_g34_credit_card_polychrome_guard_and_flower_pot_block() -> None:
    """G34 regressions:
    1. [Loss #23] Ante 8 pre-Boss shop MUST NEVER swap a Polychrome joker for $1 Credit Card!
    2. [Losses #11, #25] Pair build without Splash MUST NOT buy Flower Pot!
    """
    st_cc = base_state(deck="b_yellow", ante=8, money=3, stake=3, state_name="SHOP")
    st_cc.reroll_cost = 20
    st_cc.blind_on_deck = "Boss"
    st_cc.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 200000},
    }
    st_cc.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=30, visible=True)
    st_cc.jokers = [
        make_joker("j_green_joker", index=1, sell_cost=2, ability={"mult": 40}),
        make_joker("j_bootstraps", index=2, sell_cost=3, ability={"extra": {"mult": 2, "dollars": 5}}),
        make_joker("j_cavendish", index=3, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_card_sharp", index=4, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=5, key="j_sixth_sense", name="Sixth Sense", edition="polychrome", rarity=2, sell_cost=5),
    ]
    st_cc.shop_jokers = [
        ShopItem(index=1, sort_id=9801, key="j_credit_card", name="Credit Card", set="Joker", cost=1, rarity=1),
    ]
    dec_cc = solve_shop(st_cc)
    assert dec_cc.action == "next_round", (
        f"Ante 8 final shop MUST NEVER sell Polychrome Sixth Sense for Credit Card! Got {dec_cc}"
    )

    st_fp = base_state(deck="b_yellow", ante=4, money=25, stake=3, state_name="SHOP")
    st_fp.reroll_cost = 20
    st_fp.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_fp.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=14, visible=True)
    st_fp.jokers = [
        make_joker("j_green_joker", index=1, sell_cost=2, ability={"mult": 18}),
        make_joker("j_blue_joker", index=2, sell_cost=2),
    ]
    st_fp.shop_jokers = [
        ShopItem(index=1, sort_id=9802, key="j_flower_pot", name="Flower Pot", set="Joker", cost=6, rarity=2),
    ]
    dec_fp = solve_shop(st_fp)
    assert dec_fp.action == "next_round", f"Pair build without Splash must NOT buy Flower Pot! Got {dec_fp}"


def test_g35_warchest_openslot_and_trap_fixes() -> None:
    """G35 regressions from G34 forensic autopsy:
    1. [Loss #3] 4/5 open slots at $5 cash with spent Chaos ($2 sell) MUST swap/sell Chaos to afford $6 Ride the Bus!
    2. [Loss #4] Facing The Wall (32k), MUST NEVER sell Polychrome Mr. Bones for Foil Zany Joker!
    3. [Loss #12] PhotoSock + Burglar MUST NOT sell Sock and Buskin for Sly, nor buy Ancient Joker with 0 discards!
    4. [Loss #9] Standard 52-card deck MUST NOT buy Foil Idol!
    5. [Loss #1] $30 cash owning Constellation MUST open $4 Celestial Pack!
    """
    # 1. Open-slot short-cash swap: 4/5 jokers, $5 cash, free_rerolls=0 -> sell Chaos (+$2) to buy Ride the Bus ($6)
    st_os = base_state(deck="b_yellow", ante=2, money=5, stake=3, state_name="SHOP")
    st_os.free_rerolls = 0
    st_os.reroll_cost = 5
    st_os.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_fish", "name": "The Fish", "state": "Upcoming", "chips_needed": 1800},
    }
    st_os.jokers = [
        make_joker("j_chaos", index=1, sell_cost=2),
        make_joker("j_wee", index=2, sell_cost=4, ability={"extra": {"chips": 40}}),
        make_joker("j_castle", index=3, sell_cost=3, ability={"extra": {"chips": 21}}),
        make_joker("j_bloodstone", index=4, sell_cost=3),
    ]
    st_os.shop_jokers = [
        ShopItem(index=1, sort_id=9901, key="j_ride_the_bus", name="Ride the Bus", set="Joker", cost=6, rarity=1),
    ]
    dec_os = solve_shop(st_os)
    assert dec_os.action == "sell_joker" and dec_os.index == 1, (
        f"4/5 open slots at $5 cash with 0-Mult lineup MUST sell spent Chaos (+$2) for $6 Ride the Bus! Got {dec_os}"
    )

    # 2. Polychrome Mr. Bones before The Wall (32k) MUST NOT be sold for Foil Zany Joker!
    st_bn4 = base_state(deck="b_yellow", ante=4, money=3, stake=3, state_name="SHOP")
    st_bn4.reroll_cost = 20
    st_bn4.blind_on_deck = "Big"
    st_bn4.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 32000},
    }
    st_bn4.jokers = [
        make_joker("j_smiley", index=1, sell_cost=2),
        make_joker("j_gluttenous_joker", index=2, sell_cost=2),
        make_joker("j_swashbuckler", index=3, sell_cost=2, ability={"mult": 9}),
        make_joker("j_supernova", index=4, sell_cost=2),
        JokerCard(index=5, key="j_mr_bones", name="Mr. Bones", edition="polychrome", rarity=2, sell_cost=5),
    ]
    st_bn4.shop_jokers = [
        ShopItem(index=1, sort_id=9902, key="j_zany", name="Zany Joker", set="Joker", cost=6, rarity=1, edition="foil"),
    ]
    dec_bn4 = solve_shop(st_bn4)
    assert not (dec_bn4.action == "sell_joker" and dec_bn4.index == 5), (
        f"Must NEVER sell Polychrome Mr. Bones for Foil Zany when Boss is 32k The Wall! Got {dec_bn4}"
    )

    # 3. PhotoSock + Burglar: never sell Sock for Sly, never buy Ancient Joker with 0 discards!
    st_ps = base_state(deck="b_yellow", ante=5, money=63, stake=3, state_name="SHOP")
    st_ps.reroll_cost = 20
    st_ps.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=18, visible=True)
    st_ps.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_arm", "name": "The Arm", "state": "Upcoming", "chips_needed": 40000},
    }
    st_ps.jokers = [
        make_joker("j_sock_and_buskin", index=1, sell_cost=3),
        make_joker("j_burglar", index=2, sell_cost=3),
        make_joker("j_bootstraps", index=3, sell_cost=3),
        make_joker("j_photograph", index=4, sell_cost=2),
        make_joker("j_swashbuckler", index=5, sell_cost=2, ability={"mult": 12}),
    ]
    st_ps.shop_jokers = [
        ShopItem(index=1, sort_id=9903, key="j_sly", name="Sly Joker", set="Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=9904, key="j_ancient", name="Ancient Joker", set="Joker", cost=8, rarity=3),
    ]
    dec_ps = solve_shop(st_ps)
    assert not (dec_ps.action == "sell_joker" and dec_ps.index == 1), f"PhotoSock must NEVER sell Sock for Sly! Got {dec_ps}"
    assert not (dec_ps.action == "sell_joker" and dec_ps.buy_after_sell_key == "j_ancient"), (
        f"Burglar (0 discards) must NOT buy Ancient Joker on non-Checkered deck! Got {dec_ps}"
    )

    # 4. Standard 52-card deck MUST NOT buy Foil Idol!
    st_id = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="SHOP")
    st_id.reroll_cost = 20
    st_id.jokers = [make_joker("j_half", index=1, sell_cost=2, ability={"mult": 20})]
    st_id.shop_jokers = [
        ShopItem(index=1, sort_id=9905, key="j_idol", name="The Idol", set="Joker", cost=8, rarity=2, edition="foil"),
    ]
    assert solve_shop(st_id).action == "next_round", "52-card un-homogenized deck must NOT buy Foil Idol!"

    # 5. $30 cash owning Constellation MUST open $4 Celestial Pack!
    st_cel = base_state(deck="b_yellow", ante=6, money=30, stake=3, state_name="SHOP")
    st_cel.reroll_cost = 20
    st_cel.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=20, visible=True)
    st_cel.blind_on_deck = "Big"
    st_cel.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_psychic", "name": "The Psychic", "state": "Upcoming", "chips_needed": 72000},
    }
    st_cel.jokers = [
        make_joker("j_stuntman", index=1, sell_cost=3),
        make_joker("j_half", index=2, sell_cost=2, ability={"mult": 20}),
        make_joker("j_ramen", index=3, sell_cost=3, ability={"x_mult": 1.94}),
        make_joker("j_constellation", index=4, sell_cost=3, ability={"x_mult": 1.2}),
        make_joker("j_card_sharp", index=5, sell_cost=3),
    ]
    st_cel.shop_boosters = [
        ShopItem(index=1, sort_id=9906, key="p_celestial_normal_1", name="Celestial Pack", set="Booster", cost=4),
    ]
    dec_cel = solve_shop(st_cel)
    assert dec_cel.action == "buy_booster" and dec_cel.index == 1, (
        f"$30 cash owning Constellation MUST buy $4 Celestial Pack (+0.1x guaranteed)! Got {dec_cel}"
    )


def test_g36_invisible_a7_projection_and_photograph_bar_mult_unlock() -> None:
    # 1. [G35 Loss #4] Ante 7 Small shop ($29 cash) with Ramen(1.86x) + Scholar(polychrome) + Ride the Bus(+78) + Green(+55) + Chad
    #    MUST buy $4 Invisible Joker (swapping out Hanging Chad)!
    st_inv7 = base_state(deck="b_yellow", ante=7, money=29, stake=3, state_name="SHOP")
    st_inv7.round = 18
    st_inv7.reroll_cost = 5
    st_inv7.vouchers = ["v_grabber", "v_liquidation"]
    st_inv7.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=24, visible=True)
    st_inv7.blind_on_deck = "Small"
    st_inv7.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 60000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 120000},
    }
    st_inv7.jokers = [
        make_joker("j_hanging_chad", index=1, sell_cost=2),
        make_joker("j_green_joker", index=2, sell_cost=2, ability={"mult": 55}),
        make_joker("j_ride_the_bus", index=3, sell_cost=3, ability={"mult": 78}),
        make_joker("j_scholar", index=4, sell_cost=4, edition="polychrome"),
        make_joker("j_ramen", index=5, sell_cost=3, ability={"x_mult": 1.86}),
    ]
    st_inv7.shop_jokers = [
        ShopItem(index=1, sort_id=9911, key="j_invisible", name="Invisible Joker", set="Joker", cost=4, rarity=3),
    ]
    dec_inv7 = solve_shop(st_inv7)
    assert dec_inv7.action == "sell_joker" and dec_inv7.buy_after_sell_key == "j_invisible", (
        f"Ante 7 Small shop MUST swap Hanging Chad -> $4 Invisible Joker to clone Ramen/Polychrome/Bus! Got {dec_inv7}"
    )

    # 2. [G35 Loss #11] Ante 8 Small shop facing 600k Violet Vessel with High Card Lv4 (x36) + Green(+40) + Blueprint + Ramen + Photograph
    #    MUST swap dead +4m Photograph for $5 Supernova (+36 Mult) instead of rerolling past it!
    st_vv = base_state(deck="b_yellow", ante=8, money=27, stake=3, state_name="SHOP")
    st_vv.round = 21
    st_vv.reroll_cost = 4
    st_vv.hands["High Card"] = HandInfo(name="High Card", level=4, chips=40, mult=4, l_chips=10, l_mult=1, played=36, visible=True)
    st_vv.blind_on_deck = "Small"
    st_vv.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 100000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000},
    }
    st_vv.jokers = [
        make_joker("j_stuntman", index=1, sell_cost=3),
        make_joker("j_green_joker", index=2, sell_cost=2, ability={"mult": 40}),
        make_joker("j_blueprint", index=3, sell_cost=5),
        make_joker("j_ramen", index=4, sell_cost=3, ability={"x_mult": 1.9}),
        make_joker("j_photograph", index=5, sell_cost=2),
    ]
    st_vv.shop_jokers = [
        ShopItem(index=1, sort_id=9912, key="j_supernova", name="Supernova", set="Joker", cost=5, rarity=1),
    ]
    dec_vv = solve_shop(st_vv)
    assert dec_vv.action == "sell_joker" and dec_vv.index == 5 and dec_vv.buy_after_sell_key == "j_supernova", (
        f"Must swap dead Photograph (index 5) -> Supernova (+36m) facing 600k Violet Vessel! Got {dec_vv}"
    )

    # 3. [G35 Loss #2/#13] Must NEVER buy Burglar when facing The Fish!
    st_bg = base_state(deck="b_yellow", ante=6, money=20, stake=3, state_name="SHOP")
    st_bg.reroll_cost = 20
    st_bg.blind_on_deck = "Small"
    st_bg.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 36000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 54000},
        "Boss": {"key": "bl_fish", "name": "The Fish", "state": "Upcoming", "chips_needed": 72000},
    }
    st_bg.jokers = [make_joker("j_supernova", index=1, sell_cost=2)]
    st_bg.shop_jokers = [
        ShopItem(index=1, sort_id=9913, key="j_burglar", name="Burglar", set="Joker", cost=6, rarity=2),
    ]
    assert solve_shop(st_bg).action == "next_round", "Must NEVER buy 0-discard Burglar into The Fish!"


def test_g37_zero_mult_collapse_full_slot_stencil_and_a5_big_bones_needle() -> None:
    # 1. [G36 Loss #10] Ante 6 Small shop with [Burglar, Hanging Chad, Bull, Abstract, Blackboard] (Pair Lv3, +4 base mult)
    #    MUST NOT sell last +Mult joker Abstract + Bull into Baseball + 1.0x Constellation zero-mult collapse!
    st_zm = base_state(deck="b_yellow", ante=6, money=36, stake=3, state_name="SHOP")
    st_zm.round = 15
    st_zm.reroll_cost = 20
    st_zm.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=22, visible=True)
    st_zm.blind_on_deck = "Small"
    st_zm.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 36000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 54000},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 72000},
    }
    st_zm.jokers = [
        make_joker("j_burglar", index=1, sell_cost=3),
        make_joker("j_hanging_chad", index=2, sell_cost=2),
        make_joker("j_bull", index=3, sell_cost=3),
        make_joker("j_abstract", index=4, sell_cost=2),
        make_joker("j_blackboard", index=5, sell_cost=3),
    ]
    st_zm.jokers[0].rarity = 2
    st_zm.jokers[2].rarity = 2
    st_zm.jokers[4].rarity = 2
    st_zm.shop_jokers = [
        ShopItem(index=1, sort_id=9921, key="j_baseball", name="Baseball Card", set="Joker", cost=8, rarity=3),
        ShopItem(index=2, sort_id=9922, key="j_constellation", name="Constellation", set="Joker", cost=6, rarity=2, ability={"extra": 0.1, "x_mult": 1.0}),
    ]
    dec_zm = solve_shop(st_zm)
    assert not (dec_zm.action == "sell_joker" and dec_zm.index == 4), (
        f"Must NEVER sell last +Mult joker Abstract (index 4) on Pair Lv3 into zero-base-mult collapse! Got {dec_zm}"
    )

    # 2. [G36 Loss #8] At 6/6 slots (5 non-negative + 1 negative) with $30 cash, MUST NEVER buy $10 Foil Joker Stencil (= 1.0x)!
    st_st = base_state(deck="b_yellow", ante=4, money=30, stake=3, state_name="SHOP")
    st_st.joker_slots = 6
    st_st.reroll_cost = 20
    st_st.blind_on_deck = "Small"
    st_st.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 16000},
    }
    st_st.jokers = [
        make_joker("j_banner", index=1, sell_cost=2),
        make_joker("j_blue_joker", index=2, sell_cost=2),
        make_joker("j_half", index=3, sell_cost=2, ability={"mult": 20}),
        make_joker("j_abstract", index=4, sell_cost=2),
        make_joker("j_supernova", index=5, sell_cost=2),
        make_joker("j_chaos", index=6, sell_cost=2, edition="negative"),
    ]
    st_st.shop_jokers = [
        ShopItem(index=1, sort_id=9923, key="j_stencil", name="Joker Stencil", set="Joker", cost=10, rarity=2, edition="foil"),
    ]
    dec_st = solve_shop(st_st)
    assert not (dec_st.action == "sell_joker" and dec_st.buy_after_sell_key == "j_stencil"), (
        f"Must NEVER buy 1.0x Foil Joker Stencil at 5/5 full base slots! Got {dec_st}"
    )

    # 3. [G36 Loss #23] Ante 5 Big Blind shop facing The Needle (20k, 1 hand) with safe Big Blind clear MUST buy $5 Mr. Bones!
    st_bn = base_state(deck="b_yellow", ante=5, money=29, stake=3, state_name="SHOP")
    st_bn.round = 13
    st_bn.reroll_cost = 20
    st_bn.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
    st_bn.blind_on_deck = "Big"
    st_bn.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 20000},
    }
    st_bn.jokers = [
        make_joker("j_even_steven", index=1, sell_cost=2),
        make_joker("j_oops", index=2, sell_cost=3, edition="foil"),
        make_joker("j_blue_joker", index=3, sell_cost=2),
        make_joker("j_mystic_summit", index=4, sell_cost=2, ability={"mult": 15}),
        make_joker("j_blackboard", index=5, sell_cost=3),
    ]
    st_bn.shop_jokers = [
        ShopItem(index=1, sort_id=9924, key="j_mr_bones", name="Mr. Bones", set="Joker", cost=5, rarity=2),
    ]
    dec_bn = solve_shop(st_bn)
    assert dec_bn.action == "sell_joker" and dec_bn.buy_after_sell_key == "j_mr_bones", (
        f"Ante 5 Big Blind shop facing risky 1-hand The Needle MUST take $5 Mr. Bones! Got {dec_bn}"
    )


def test_g38_early_voucher_drain_solo_photo_trap_and_zero_tempo_guards() -> None:
    # 1. [G37 Loss #2/#23] Ante 3 Small shop at $22 cash MUST NOT buy $10 v_directors_cut down to $12!
    st_dc = base_state(deck="b_yellow", ante=3, money=22, stake=3, state_name="SHOP")
    st_dc.reroll_cost = 20
    st_dc.blind_on_deck = "Small"
    st_dc.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 2600},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 3900},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 5200},
    }
    st_dc.jokers = [
        make_joker("j_half", index=1, sell_cost=2, ability={"mult": 20}),
        make_joker("j_blue_joker", index=2, sell_cost=2),
    ]
    st_dc.shop_vouchers = [
        ShopItem(index=1, sort_id=9931, key="v_directors_cut", name="Director's Cut", set="Voucher", cost=10),
    ]
    assert solve_shop(st_dc).action != "buy_voucher", "Ante 3 at $22 cash must preserve $25 interest path instead of buying $10 v_directors_cut!"

    # 2. [G37 Loss #13/#25] Ante 1 Small shop with 0 scoring jokers (Chaos only) and $14 cash MUST NOT buy 0-Uncommon Baseball ($8) or naked Brainstorm ($10)!
    st_a1 = base_state(deck="b_yellow", ante=1, money=14, stake=3, state_name="SHOP")
    st_a1.reroll_cost = 20
    st_a1.blind_on_deck = "Big"
    st_a1.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    st_a1.jokers = [make_joker("j_chaos", index=1, sell_cost=2)]
    st_a1.shop_jokers = [
        ShopItem(index=1, sort_id=9932, key="j_baseball", name="Baseball Card", set="Joker", cost=8, rarity=3),
        ShopItem(index=2, sort_id=9933, key="j_brainstorm", name="Brainstorm", set="Joker", cost=10, rarity=3),
    ]
    assert solve_shop(st_a1).action == "next_round", f"Ante 1 with 0 scoring jokers MUST NOT spend $8-$10 on 0-tempo Baseball/Brainstorm! Got {solve_shop(st_a1)}"

    # 3. [G37 Loss #1] Ante 4 Boss shop on Pair Lv1 (+2 base mult) owning Blueprint + Abstract (+15m) MUST NOT swap Abstract -> solo Photograph!
    st_ph = base_state(deck="b_yellow", ante=4, money=25, stake=3, state_name="SHOP")
    st_ph.reroll_cost = 20
    st_ph.blind_on_deck = "Boss"
    st_ph.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Select", "chips_needed": 16000},
    }
    st_ph.jokers = [
        make_joker("j_square", index=1, sell_cost=2, ability={"chips": 64}),
        make_joker("j_abstract", index=2, sell_cost=2),
        make_joker("j_blueprint", index=3, sell_cost=5),
        make_joker("j_banner", index=4, sell_cost=2),
        make_joker("j_sly", index=5, sell_cost=1),
    ]
    st_ph.shop_jokers = [
        ShopItem(index=1, sort_id=9934, key="j_photograph", name="Photograph", set="Joker", cost=5, rarity=1),
    ]
    dec_ph = solve_shop(st_ph)
    assert not (dec_ph.action == "sell_joker" and dec_ph.index == 2), (
        f"Must NEVER swap Abstract (+15m, index 2) -> solo Photograph on Pair Lv1 before The Eye! Got {dec_ph}"
    )

    # 4. [G37 Loss #5] Ante 4 Boss shop owning Bootstraps ($43 cash, 0 xMults) + expiring Popcorn MUST take $6 Constellation instead of $7 rerolling past it!
    st_bs = base_state(deck="b_yellow", ante=4, money=43, stake=3, state_name="SHOP")
    st_bs.reroll_cost = 7
    st_bs.hands["Two Pair"] = HandInfo(name="Two Pair", level=2, chips=40, mult=3, l_chips=20, l_mult=1, played=12, visible=True)
    st_bs.blind_on_deck = "Boss"
    st_bs.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Select", "chips_needed": 16000},
    }
    st_bs.jokers = [
        make_joker("j_square", index=1, sell_cost=2, ability={"chips": 64}),
        make_joker("j_swashbuckler", index=2, sell_cost=2, ability={"mult": 12}),
        make_joker("j_bootstraps", index=3, sell_cost=3),
        make_joker("j_supernova", index=4, sell_cost=2),
        make_joker("j_popcorn", index=5, sell_cost=2, ability={"mult": 12, "extra": 4}),
    ]
    st_bs.shop_jokers = [
        ShopItem(index=1, sort_id=9935, key="j_constellation", name="Constellation", set="Joker", cost=6, rarity=2, ability={"extra": 0.1, "x_mult": 1.0}),
    ]
    dec_bs = solve_shop(st_bs)
    assert dec_bs.action == "sell_joker" and dec_bs.buy_after_sell_key == "j_constellation", (
        f"$43 Bootstraps build with 0 xMults MUST swap expiring Popcorn -> $6 Constellation instead of $7 rerolling past it! Got {dec_bs}"
    )


def test_g39_voucher_interest_shield_stencil_photo_baseball_and_same_shop_churn() -> None:
    # 1. [G38 Loss #8/#16/#18] At $28 cash with <2 xMults in Ante 4 (or Ante 6 Pre-Boss at $33), MUST NOT drain below $25 interest on $10 Paint Brush / Overstock!
    st_v4 = base_state(deck="b_yellow", ante=4, money=28, stake=3, state_name="SHOP")
    st_v4.reroll_cost = 20
    st_v4.blind_on_deck = "Small"
    st_v4.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_v4.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
    st_v4.jokers = [
        make_joker("j_square", index=1, sell_cost=2, ability={"extra": {"chips": 64}}),
        make_joker("j_green_joker", index=2, sell_cost=2, ability={"mult": 16}),
        make_joker("j_duo", index=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_v4.shop_vouchers = [
        ShopItem(index=1, sort_id=9941, key="v_paint_brush", name="Paint Brush", set="Voucher", cost=10),
        ShopItem(index=2, sort_id=9942, key="v_reroll_surplus", name="Reroll Surplus", set="Voucher", cost=10),
    ]
    assert solve_shop(st_v4).action != "buy_voucher", "Ante 4 at $28 with <2 xMults must preserve $25 interest cap instead of buying $10 vouchers!"

    st_v6 = base_state(deck="b_yellow", ante=6, money=33, stake=3, state_name="SHOP")
    st_v6.reroll_cost = 20
    st_v6.blind_on_deck = "Boss"
    st_v6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_serpent", "name": "The Serpent", "state": "Select", "chips_needed": 72000},
    }
    st_v6.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
    st_v6.jokers = [
        make_joker("j_blue_joker", index=1, sell_cost=2),
        make_joker("j_green_joker", index=2, sell_cost=2, ability={"mult": 24}),
        make_joker("j_duo", index=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        make_joker("j_cavendish", index=4, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_v6.shop_vouchers = [
        ShopItem(index=1, sort_id=9943, key="v_overstock_norm", name="Overstock", set="Voucher", cost=10),
    ]
    assert solve_shop(st_v6).action != "buy_voucher", "Ante 6 Pre-Boss shop MUST NEVER waste $10 on payback-horizon v_overstock_norm!"

    # 2. [G38 Loss #13] Joker Stencil at 3/5 slots (3.0x) + Duo + Abstract MUST NOT open-slot buy solo Photograph (diluting Stencil 3.0x -> 2.0x)!
    st_st = base_state(deck="b_yellow", ante=4, money=25, stake=3, state_name="SHOP")
    st_st.reroll_cost = 20
    st_st.blind_on_deck = "Big"
    st_st.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_st.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=10, visible=True)
    st_st.jokers = [
        make_joker("j_stencil", index=1, sell_cost=4),
        make_joker("j_abstract", index=2, sell_cost=2),
        make_joker("j_duo", index=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_st.shop_jokers = [
        ShopItem(index=1, sort_id=9944, key="j_photograph", name="Photograph", set="Joker", cost=5, rarity=1),
    ]
    assert solve_shop(st_st).action != "buy_joker", f"3.0x Joker Stencil at 3/5 slots MUST NOT open-buy solo Photograph! Got {solve_shop(st_st)}"

    # 3. [G38 Loss #6/#10] Owning Baseball Card MUST NOT buy/swap into 0-trigger Mime or Ante 7 Merry Andy!
    st_bb = base_state(deck="b_yellow", ante=5, money=30, stake=3, state_name="SHOP")
    st_bb.reroll_cost = 20
    st_bb.blind_on_deck = "Small"
    st_bb.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_bb.jokers = [
        make_joker("j_baseball", index=1, sell_cost=4),
        make_joker("j_blackboard", index=2, sell_cost=3),
        make_joker("j_green_joker", index=3, sell_cost=2, ability={"mult": 20}),
        make_joker("j_ice_cream", index=4, sell_cost=2, ability={"extra": {"chips": 85, "chip_mod": 5}}),
    ]
    st_bb.jokers[1].rarity = 2
    st_bb.shop_jokers = [
        ShopItem(index=1, sort_id=9945, key="j_mime", name="Mime", set="Joker", cost=5, rarity=2),
        ShopItem(index=2, sort_id=9946, key="j_merry_andy", name="Merry Andy", set="Joker", cost=7, rarity=2),
        ShopItem(index=3, sort_id=9947, key="j_vampire", name="Vampire", set="Joker", cost=7, rarity=2, ability={"extra": 0.1, "x_mult": 1.0}),
    ]
    st_bb.ante = 6
    assert solve_shop(st_bb).action == "next_round", f"Ante 6 Baseball build MUST NOT buy 0-trigger Mime, Merry Andy, or 1.0x Vampire! Got {solve_shop(st_bb)}"

    # 4. [G38 Loss #8 & #26] Standard 4-Queen Shoot the Moon MUST NOT buy Troubadour (-1 Hand), and same-shop newly-bought joker MUST NOT churn into flat joker!
    st_tr = base_state(deck="b_yellow", ante=4, money=30, stake=3, state_name="SHOP")
    st_tr.reroll_cost = 20
    st_tr.jokers = [make_joker("j_shoot_the_moon", index=1, sell_cost=2)]
    st_tr.shop_jokers = [
        ShopItem(index=1, sort_id=9948, key="j_troubadour", name="Troubadour", set="Joker", cost=8, rarity=2, edition="foil"),
    ]
    assert solve_shop(st_tr).action == "next_round", "Standard 4-Queen Shoot the Moon without Mime MUST NOT buy Troubadour (-1 Hand)!"

    st_ch = base_state(deck="b_yellow", ante=4, money=25, stake=3, state_name="SHOP")
    st_ch.reroll_cost = 20
    st_ch.raw["_shop_bought_keys"] = ["j_turtle_bean"]
    st_ch.jokers = [
        make_joker("j_green_joker", index=1, sell_cost=2, ability={"mult": 18}),
        make_joker("j_square", index=2, sell_cost=2, ability={"extra": {"chips": 72}}),
        make_joker("j_duo", index=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        make_joker("j_cavendish", index=4, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_turtle_bean", index=5, sell_cost=3, ability={"extra": {"h_size": 5, "h_mod": 1}}),
    ]
    st_ch.shop_jokers = [
        ShopItem(index=1, sort_id=9949, key="j_abstract", name="Abstract Joker", set="Joker", cost=4, rarity=1),
    ]
    dec_ch = solve_shop(st_ch)
    assert not (dec_ch.action == "sell_joker" and dec_ch.index == 5), (
        f"Must NOT churn newly-bought same-shop Turtle Bean (index 5) into flat Abstract! Got {dec_ch}"
    )


def test_g40_stencil_negative_clone_reroll_floor_and_core_xmult_protection() -> None:
    # 1. [G39 Loss #20] Overkill 3.0x Joker Stencil + Negative Banner (joker_slots=6, 4 jokers) MUST NOT inflate Stencil to 4.0x in s_cash_paid and burn rerolls at cost=0.000!
    st_neg = base_state(deck="b_yellow", ante=6, money=32, stake=3, state_name="SHOP")
    st_neg.joker_slots = 6
    st_neg.reroll_cost = 6
    st_neg.vouchers = ["v_reroll_surplus"]
    st_neg.blind_on_deck = "Big"
    st_neg.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_tooth", "name": "The Tooth", "state": "Upcoming", "chips_needed": 72000},
    }
    st_neg.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=26, visible=True)
    st_neg.jokers = [
        make_joker("j_banner", index=1, sell_cost=2, edition="negative"),
        make_joker("j_green_joker", index=2, sell_cost=2, ability={"mult": 45}),
        make_joker("j_stencil", index=3, sell_cost=4, ability={"x_mult": 3.0}),
        make_joker("j_blackboard", index=4, sell_cost=3),
    ]
    dec_neg = solve_shop(st_neg)
    assert dec_neg.action == "next_round", (
        f"Overkill 3.0x Stencil + Negative Banner + Blackboard + +45m Green Joker MUST NOT burn $6 reroll! Got {dec_neg}"
    )

    # 2. [G39 Loss #2 & #12] Full-slot build owning 3.0x Acrobat + Blueprint MUST NEVER swap Acrobat -> Invisible Joker or Swashbuckler!
    st_acr = base_state(deck="b_yellow", ante=6, money=20, stake=3, state_name="SHOP")
    st_acr.reroll_cost = 20
    st_acr.blind_on_deck = "Big"
    st_acr.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 144000},
    }
    st_acr.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_acr.jokers = [
        make_joker("j_constellation", index=1, sell_cost=3, ability={"extra": 0.1, "x_mult": 1.6}),
        make_joker("j_blueprint", index=2, sell_cost=5),
        make_joker("j_card_sharp", index=3, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_duo", index=4, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        make_joker("j_acrobat", index=5, sell_cost=3, ability={"extra": 3.0}),
    ]
    st_acr.shop_jokers = [
        ShopItem(index=1, sort_id=9961, key="j_invisible", name="Invisible Joker", set="Joker", cost=8, rarity=3),
        ShopItem(index=2, sort_id=9962, key="j_swashbuckler", name="Swashbuckler", set="Joker", cost=4, rarity=1, ability={"mult": 15}),
    ]
    dec_acr = solve_shop(st_acr)
    assert not (dec_acr.action == "sell_joker" and dec_acr.index == 5), (
        f"Must NEVER cannibalize 3.0x Acrobat (index 5) for Invisible Joker or Swashbuckler! Got {dec_acr}"
    )

    # 3. [G39 Loss #1/#11/#13] Ante 5 Pair build MUST NOT buy solo Photograph or Pair Seeing Double, or spend $10 on v_tarot_merchant at 0 xMult ($32 cash)!
    st_traps = base_state(deck="b_yellow", ante=5, money=32, stake=3, state_name="SHOP")
    st_traps.reroll_cost = 20
    st_traps.blind_on_deck = "Small"
    st_traps.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_traps.jokers = [
        make_joker("j_square", index=1, sell_cost=2, ability={"extra": {"chips": 80}}),
        make_joker("j_half", index=2, sell_cost=2, ability={"mult": 20}),
        make_joker("j_supernova", index=3, sell_cost=2),
    ]
    st_traps.shop_jokers = [
        ShopItem(index=1, sort_id=9963, key="j_photograph", name="Photograph", set="Joker", cost=5, rarity=1),
        ShopItem(index=2, sort_id=9964, key="j_seeing_double", name="Seeing Double", set="Joker", cost=6, rarity=2),
    ]
    st_traps.shop_vouchers = [
        ShopItem(index=1, sort_id=9965, key="v_tarot_merchant", name="Tarot Merchant", set="Voucher", cost=10),
    ]
    assert solve_shop(st_traps).action == "next_round", (
        f"Ante 5 Pair build at $32 with 0 xMult MUST skip solo Photograph, Pair Seeing Double, and v_tarot_merchant! Got {solve_shop(st_traps)}"
    )


def test_g41_acorn_6jokers_campfire_no_liquidation_trio_and_constellation_protection() -> None:
    from balatro_ai.solver.joker_order import choose_acorn_slot_order, init_acorn_assignments

    # 1. [G40 Loss #5] Amber Acorn with n=6 jokers (Negative 0-mult Ceremonial + Brainstorm + 2x Holo Card Sharp + Ramen + Juggler)
    # MUST NOT place 0-mult Ceremonial or Juggler in slot 0 for Brainstorm to copy!
    st_ac = base_state(deck="b_yellow", ante=8, money=9, stake=3, state_name="SELECTING_HAND")
    st_ac.hands["Two Pair"] = HandInfo(name="Two Pair", level=7, chips=140, mult=8, l_chips=20, l_mult=1, played=21, visible=True)
    known_6 = [
        make_joker("j_card_sharp", index=1, sell_cost=4, edition="holo", ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_ceremonial", index=2, sell_cost=4, edition="negative", ability={"mult": 0}),
        make_joker("j_card_sharp", index=3, sell_cost=4, edition="holo", ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_ramen", index=4, sell_cost=3, ability={"x_mult": 2.0, "extra": 0.01}),
        make_joker("j_brainstorm", index=5, sell_cost=5),
        make_joker("j_juggler", index=6, sell_cost=2),
    ]
    # Simulate Amber Acorn shuffling Negative Ceremonial to slot 1 and Juggler to slot 2 face-down
    shuffled_real = [known_6[1], known_6[5], known_6[0], known_6[2], known_6[3], known_6[4]]
    st_ac.jokers = [
        JokerCard(index=idx + 1, key="", name="", sell_cost=jr.sell_cost, edition=jr.edition, hidden=True)
        for idx, jr in enumerate(shuffled_real)
    ]
    assns = init_acorn_assignments(st_ac.jokers, known_6)
    ord_ac = choose_acorn_slot_order(st_ac, assns)
    assert ord_ac is not None, "Amber Acorn with 6 jokers must reorder away from slot-0 0-mult Ceremonial!"
    first_slot_orig = ord_ac[0] - 1
    assert shuffled_real[first_slot_orig].key in ("j_card_sharp", "j_ramen"), (
        f"Slot 0 on 6-joker Amber Acorn MUST be Card Sharp or Ramen for Brainstorm, got {shuffled_real[first_slot_orig].key} via {ord_ac}"
    )

    # 2. [G40 Loss #3] Ante 8 Small shop at $3 cash with 1.0x reset Campfire MUST NEVER liquidate Campfire for To Do List / Overstock / Celestial Pack!
    st_cf = base_state(deck="b_yellow", ante=8, money=3, stake=3, state_name="SHOP")
    st_cf.reroll_cost = 5
    st_cf.blind_on_deck = "Small"
    st_cf.hands["Two Pair"] = HandInfo(name="Two Pair", level=6, chips=120, mult=7, l_chips=20, l_mult=1, played=20, visible=True)
    st_cf.jokers = [
        make_joker("j_blue_joker", index=1, sell_cost=2),
        make_joker("j_clever", index=2, sell_cost=2),
        make_joker("j_trousers", index=3, sell_cost=3, ability={"mult": 24}),
        make_joker("j_campfire", index=4, sell_cost=4, ability={"x_mult": 1.0}),
        make_joker("j_hologram", index=5, sell_cost=3, ability={"extra": 0.25, "x_mult": 1.75}),
    ]
    st_cf.shop_jokers = [
        ShopItem(index=1, sort_id=9971, key="j_todo_list", name="To Do List", set="Joker", cost=4, rarity=1),
    ]
    st_cf.shop_boosters = [
        ShopItem(index=1, sort_id=9972, key="p_celestial_jumbo_1", name="Jumbo Celestial Pack", set="Booster", cost=6),
    ]
    st_cf.shop_vouchers = [
        ShopItem(index=1, sort_id=9973, key="v_overstock_norm", name="Overstock", set="Voucher", cost=10),
    ]
    dec_cf = solve_shop(st_cf)
    assert not (dec_cf.action == "sell_joker" and dec_cf.index == 4), (
        f"Must NEVER liquidate 1.0x reset Campfire in Ante 8 Small shop! Got {dec_cf}"
    )

    # 3. [G40 Loss #19] Ante 4 Two Pair Lv3 build owning 3.0x The Trio MUST NOT swap The Trio -> Banner ($5)!
    st_trio = base_state(deck="b_yellow", ante=4, money=12, stake=3, state_name="SHOP")
    st_trio.reroll_cost = 20
    st_trio.blind_on_deck = "Big"
    st_trio.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=10, visible=True)
    st_trio.jokers = [
        make_joker("j_blue_joker", index=1, sell_cost=2),
        make_joker("j_shortcut", index=2, sell_cost=3, edition="foil"),
        make_joker("j_supernova", index=3, sell_cost=2),
        make_joker("j_half", index=4, sell_cost=2, ability={"mult": 20}),
        make_joker("j_trio", index=5, sell_cost=4, ability={"Xmult": 3.0, "type": "Three of a Kind"}),
    ]
    st_trio.shop_jokers = [
        ShopItem(index=1, sort_id=9974, key="j_banner", name="Banner", set="Joker", cost=5, rarity=1),
    ]
    dec_trio = solve_shop(st_trio)
    assert not (dec_trio.action == "sell_joker" and dec_trio.index == 5), (
        f"Must NEVER dump owned 3.0x The Trio for flat Banner in Ante 4! Got {dec_trio}"
    )

    # 4. [G40 Loss #17] Ante 7 shop with Celestial Pack on shelf MUST NOT swap 1.1x Constellation -> Swashbuckler (+12m)!
    st_cn = base_state(deck="b_yellow", ante=7, money=6, stake=3, state_name="SHOP")
    st_cn.reroll_cost = 20
    st_cn.blind_on_deck = "Big"
    st_cn.hands["Two Pair"] = HandInfo(name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=24, visible=True)
    st_cn.jokers = [
        make_joker("j_card_sharp", index=1, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_square", index=2, sell_cost=2, ability={"extra": {"chips": 120}}),
        make_joker("j_abstract", index=3, sell_cost=2),
        make_joker("j_brainstorm", index=4, sell_cost=5),
        make_joker("j_constellation", index=5, sell_cost=3, ability={"extra": 0.1, "x_mult": 1.1}),
    ]
    st_cn.shop_jokers = [
        ShopItem(index=1, sort_id=9975, key="j_swashbuckler", name="Swashbuckler", set="Joker", cost=4, rarity=1, ability={"mult": 12}),
    ]
    st_cn.shop_boosters = [
        ShopItem(index=1, sort_id=9976, key="p_celestial_normal_1", name="Celestial Pack", set="Booster", cost=4),
    ]
    dec_cn = solve_shop(st_cn)
    assert not (dec_cn.action == "sell_joker" and dec_cn.index == 5), (
        f"Must NEVER swap Constellation -> flat Swashbuckler when Celestial Pack is on the shelf! Got {dec_cn}"
    )


def test_g42_smeared_ancient_splash_seeing_double_mime_and_a8_telescope() -> None:
    """[G41 Losses #1, #9, #18, #22, #23] Protect Smeared+Ancient against Space Joker, Splash+Seeing Double against Ice Cream, Supernova against 2-Steel Mime, and block A8 Telescope."""
    # 1. [G41 Loss #23] Ante 7 owning Smeared + Ancient + Constellation MUST NOT swap Smeared Joker -> Space Joker!
    st_sa = base_state(deck="b_yellow", ante=7, money=18, stake=3, state_name="SHOP")
    st_sa.reroll_cost = 20
    st_sa.blind_on_deck = "Boss"
    st_sa.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=20, visible=True)
    st_sa.jokers = [
        make_joker("j_smiley", index=1, sell_cost=2),
        make_joker("j_square", index=2, sell_cost=2, ability={"extra": {"chips": 96}}),
        make_joker("j_smeared", index=3, sell_cost=3),
        make_joker("j_constellation", index=4, sell_cost=3, ability={"extra": 0.1, "x_mult": 2.1}),
        make_joker("j_ancient", index=5, sell_cost=4),
    ]
    st_sa.shop_jokers = [
        ShopItem(index=1, sort_id=9981, key="j_space", name="Space Joker", set="Joker", cost=5, rarity=2),
    ]
    dec_sa = solve_shop(st_sa)
    assert not (dec_sa.action == "sell_joker" and dec_sa.buy_after_sell_key == "j_space"), (
        f"Must NEVER swap Smeared Joker -> Space Joker in Ante 7! Got {dec_sa}"
    )

    # 2. [G41 Loss #9] Ante 6 Pair Lv9 build owning Splash + Seeing Double MUST NOT dump Splash -> Ice Cream!
    st_sp = base_state(deck="b_yellow", ante=6, money=12, stake=3, state_name="SHOP")
    st_sp.reroll_cost = 20
    st_sp.blind_on_deck = "Boss"
    st_sp.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=28, visible=True)
    st_sp.jokers = [
        make_joker("j_splash", index=1, sell_cost=1),
        make_joker("j_faceless", index=2, sell_cost=3, edition="holo"),
        make_joker("j_flash", index=3, sell_cost=3, edition="foil", ability={"mult": 16}),
        make_joker("j_seeing_double", index=4, sell_cost=3, ability={"extra": 2.0}),
        make_joker("j_acrobat", index=5, sell_cost=3, ability={"extra": 3.0}),
    ]
    st_sp.shop_jokers = [
        ShopItem(index=1, sort_id=9982, key="j_ice_cream", name="Ice Cream", set="Joker", cost=5, rarity=1, ability={"extra": {"chips": 100, "chip_mod": 5}}),
    ]
    dec_sp = solve_shop(st_sp)
    assert not (dec_sp.action == "sell_joker" and dec_sp.index == 1), (
        f"Must NEVER dump Splash enabling Seeing Double on Pair Lv9 for expiring Ice Cream! Got {dec_sp}"
    )

    # 3. [G41 Loss #22] Ante 4 full-slot build with 2 Steel + 1 Gold card (0 Baron / 0 Shoot the Moon) MUST NOT swap Supernova -> Mime!
    st_mm = base_state(deck="b_yellow", ante=4, money=9, stake=3, state_name="SHOP")
    st_mm.reroll_cost = 20
    st_mm.blind_on_deck = "Boss"
    st_mm.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=12, visible=True)
    st_mm.full_deck[0].enhancement = "m_steel"
    st_mm.full_deck[1].enhancement = "m_steel"
    st_mm.full_deck[2].enhancement = "m_gold"
    st_mm.jokers = [
        make_joker("j_gluttenous_joker", index=1, sell_cost=3, edition="holo"),
        make_joker("j_fibonacci", index=2, sell_cost=4),
        make_joker("j_banner", index=3, sell_cost=2),
        make_joker("j_perkeo", index=4, sell_cost=10),
        make_joker("j_supernova", index=5, sell_cost=2),
    ]
    st_mm.shop_jokers = [
        ShopItem(index=1, sort_id=9983, key="j_mime", name="Mime", set="Joker", cost=5, rarity=2),
    ]
    dec_mm = solve_shop(st_mm)
    assert not (dec_mm.action == "sell_joker" and dec_mm.buy_after_sell_key == "j_mime"), (
        f"Must NEVER swap Supernova -> Mime at 5/5 slots with only 2 Steels + 1 Gold! Got {dec_mm}"
    )

    # 4. [G41 Loss #1] Ante 8 Small shop at $37 MUST NOT waste $10 on v_telescope!
    st_tel = base_state(deck="b_yellow", ante=8, money=37, stake=3, state_name="SHOP")
    st_tel.reroll_cost = 20
    st_tel.blind_on_deck = "Small"
    st_tel.hands["Pair"] = HandInfo(name="Pair", level=11, chips=160, mult=12, l_chips=15, l_mult=1, played=38, visible=True)
    st_tel.jokers = [
        make_joker("j_blue_joker", index=1, sell_cost=2),
        make_joker("j_supernova", index=2, sell_cost=2),
        make_joker("j_abstract", index=3, sell_cost=2),
        make_joker("j_blueprint", index=4, sell_cost=5),
        make_joker("j_ramen", index=5, sell_cost=3, ability={"x_mult": 1.85}),
    ]
    st_tel.shop_vouchers = [
        ShopItem(index=1, sort_id=9984, key="v_telescope", name="Telescope", set="Voucher", cost=10),
    ]
    dec_tel = solve_shop(st_tel)
    assert dec_tel.action != "buy_voucher", f"Must NEVER waste $10 on Telescope in Ante 8! Got {dec_tel}"


def test_g43_baseball_steel_a8_cert_erosion_oops_bloodstone_stencil_order_and_econ_guards() -> None:
    """[G42 Losses #1, #2, #6, #7, #8, #12, #13, #15, #17] G43 shop & archetype forensic regressions."""
    from balatro_ai.solver.archetype import infer_primary_hand_and_suit

    # 1. [G42 Loss #7] Ante 7 Pre-Boss owning Baseball Card + 1 Steel card MUST swap flat +12m Swashbuckler -> Steel Joker (1.80x) instead of rerolling past it!
    st_bb7 = base_state(deck="b_yellow", ante=7, money=16, stake=3, state_name="SHOP")
    st_bb7.reroll_cost = 5
    st_bb7.blind_on_deck = "Boss"
    st_bb7.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 240000},
    }
    st_bb7.hands["Two Pair"] = HandInfo(name="Two Pair", level=9, chips=180, mult=10, l_chips=20, l_mult=1, played=22, visible=True)
    st_bb7.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=18, visible=True)
    st_bb7.full_deck[0].enhancement = "m_steel"
    for idx_m in range(1, 5):
        st_bb7.full_deck[idx_m].enhancement = "m_mult"
    st_bb7.jokers = [
        JokerCard(index=1, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 12}),
        JokerCard(index=2, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=3, edition="foil", ability={"extra": {"chips": 80, "chip_mod": 4}}),
        JokerCard(index=4, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.5}),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"extra": 0.25, "x_mult": 1.5}),
    ]
    st_bb7.shop_jokers = [
        ShopItem(index=1, sort_id=9991, key="j_steel_joker", name="Steel Joker", set="Joker", cost=7, rarity=2, ability={"extra": 0.2}),
    ]
    dec_bb7 = solve_shop(st_bb7)
    assert dec_bb7.action == "sell_joker" and dec_bb7.buy_after_sell_key == "j_steel_joker", (
        f"Baseball Card build with 1 Steel card MUST buy Uncommon Steel Joker (1.80x) over Raised Fist! Got {dec_bb7}"
    )

    # 2. [G42 Loss #8] Ante 8 Small shop MUST NOT swap Hanging Chad -> Certificate or swap into 50-card Erosion (+8m)!
    st_a8 = base_state(deck="b_yellow", ante=8, money=4, stake=3, state_name="SHOP")
    st_a8.reroll_cost = 20
    st_a8.blind_on_deck = "Small"
    st_a8.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=35, visible=True)
    st_a8.full_deck = st_a8.full_deck[:50]
    st_a8.full_deck[0].enhancement = "m_glass"
    st_a8.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5, edition="holo"),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3.0}),
    ]
    st_a8.shop_jokers = [
        ShopItem(index=1, sort_id=9992, key="j_certificate", name="Certificate", set="Joker", cost=6, rarity=2),
        ShopItem(index=2, sort_id=9993, key="j_erosion", name="Erosion", set="Joker", cost=6, rarity=2),
    ]
    dec_a8 = solve_shop(st_a8)
    assert dec_a8.action != "sell_joker", f"Ante 8 MUST NOT dump Hanging Chad/Half/Acrobat for Certificate or 50-card Erosion! Got {dec_a8}"

    # 3. [G42 Loss #12] Bloodstone + Oops! All 6s (13 Hearts, Flush Lv2) MUST infer Flush(Hearts) and MUST NOT sell Oops for Raised Fist!
    st_ob = base_state(deck="b_yellow", ante=7, money=8, stake=3, state_name="SHOP")
    st_ob.reroll_cost = 20
    st_ob.blind_on_deck = "Small"
    st_ob.blind_choices["Boss"] = {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 120000}
    st_ob.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=8, visible=True)
    st_ob.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=12, visible=True)
    st_ob.probabilities_normal = 2.0
    st_ob.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=3, edition="foil"),
        JokerCard(index=2, key="j_arrowhead", name="Arrowhead", rarity=2, sell_cost=4, edition="foil"),
        JokerCard(index=3, key="j_oops", name="Oops! All 6s", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_bloodstone", name="Bloodstone", rarity=2, sell_cost=4),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    assert infer_primary_hand_and_suit(st_ob) == ("Flush", "Hearts")
    st_ob.shop_jokers = [
        ShopItem(index=1, sort_id=9994, key="j_raised_fist", name="Raised Fist", set="Joker", cost=5, rarity=1),
    ]
    dec_ob = solve_shop(st_ob)
    assert not (dec_ob.action == "sell_joker" and dec_ob.index == 3), f"Must NEVER dump Oops! All 6s paired with Bloodstone for Raised Fist! Got {dec_ob}"

    # 4. [G42 Loss #15] 4/5 Stencil Pair build holding off-archetype The Order MUST sell The Order (not Odd Todd / Fortune Teller) for The Duo!
    st_st15 = base_state(deck="b_yellow", ante=5, money=10, stake=3, state_name="SHOP")
    st_st15.reroll_cost = 20
    st_st15.blind_on_deck = "Boss"
    st_st15.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=16, visible=True)
    st_st15.tarots_used = 14
    st_st15.jokers = [
        JokerCard(index=1, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_fortune_teller", name="Fortune Teller", rarity=1, sell_cost=3, ability={"mult": 14}),
        JokerCard(index=3, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4, ability={"x_mult": 2.0}),
        JokerCard(index=4, key="j_order", name="The Order", rarity=3, sell_cost=4, ability={"Xmult": 3.0, "type": "Straight"}),
    ]
    st_st15.shop_jokers = [
        ShopItem(index=1, sort_id=9995, key="j_duo", name="The Duo", set="Joker", cost=8, rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    dec_st15 = solve_shop(st_st15)
    assert dec_st15.action == "sell_joker" and dec_st15.index == 4, (
        f"4/5 Stencil Pair build MUST sell bricked off-archetype The Order (index 4) for The Duo! Got {dec_st15}"
    )

    # 5. [G42 Loss #2, #6, #13, #17] Block Burglar+Blackboard, under-pace scoring->Mail-In Rebate, pre-Wheel $20 Director's Cut, and A4 Big $21 0-xMult Paint Brush!
    st_bb_burg = base_state(deck="b_yellow", ante=4, money=15, stake=3, state_name="SHOP")
    st_bb_burg.reroll_cost = 20
    st_bb_burg.jokers = [JokerCard(index=1, key="j_burglar", name="Burglar", rarity=2, sell_cost=3)]
    st_bb_burg.shop_jokers = [ShopItem(index=1, sort_id=9996, key="j_blackboard", name="Blackboard", set="Joker", cost=6, rarity=2)]
    assert solve_shop(st_bb_burg).action == "next_round", "Must NOT buy Blackboard when owning 0-discard Burglar on standard deck!"

    st_u6 = base_state(deck="b_yellow", ante=4, money=8, stake=3, state_name="SHOP")
    st_u6.reroll_cost = 20
    st_u6.blind_on_deck = "Small"
    st_u6.blind_choices["Small"] = {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000}
    st_u6.jokers = [
        JokerCard(index=1, key="j_mystic_summit", name="Mystic Summit", rarity=1, sell_cost=2, ability={"extra": {"mult": 15, "d_remaining": 0}}),
        JokerCard(index=2, key="j_sly", name="Sly Joker", rarity=1, sell_cost=1),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1),
        JokerCard(index=4, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
    ]
    st_u6.shop_jokers = [ShopItem(index=1, sort_id=9997, key="j_mail", name="Mail-In Rebate", set="Joker", cost=4, rarity=1)]
    assert solve_shop(st_u6).action != "sell_joker", "Under-pace Ante 4 build MUST NOT swap live scoring joker -> 0-score Mail-In Rebate!"

    st_v13 = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="SHOP")
    st_v13.reroll_cost = 20
    st_v13.blind_on_deck = "Boss"
    st_v13.blind_choices["Boss"] = {"key": "bl_wheel", "name": "The Wheel", "state": "Select", "chips_needed": 40000}
    st_v13.jokers = [make_joker("j_half", index=1, ability={"mult": 20})]
    st_v13.shop_vouchers = [ShopItem(index=1, sort_id=9998, key="v_directors_cut", name="Director's Cut", set="Voucher", cost=10)]
    assert solve_shop(st_v13).action != "buy_voucher", "Pre-Boss at $20 facing The Wheel MUST NOT waste $10 on Director's Cut!"

    st_v17 = base_state(deck="b_yellow", ante=4, money=21, stake=3, state_name="SHOP")
    st_v17.reroll_cost = 20
    st_v17.blind_on_deck = "Big"
    st_v17.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 32000},
    }
    st_v17.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=10, visible=True)
    st_v17.jokers = [
        make_joker("j_half", index=1, ability={"mult": 20}),
        make_joker("j_blue_joker", index=2),
        make_joker("j_abstract", index=3),
    ]
    st_v17.shop_vouchers = [ShopItem(index=1, sort_id=9999, key="v_paint_brush", name="Paint Brush", set="Voucher", cost=10)]
    assert solve_shop(st_v17).action != "buy_voucher", "Ante 4 Big shop at $21 with 0 xMult MUST NOT blow interest principal on Paint Brush!"


def test_g44_chicot_rocket_protection_ante1_zero_joker_reroll_and_full_slot_buffoon_pack() -> None:
    # 1. [G43 Loss #17] Ante 4 Small shop with [Clever, Rocket, Jolly, Joker, Chicot] MUST NOT sell Chicot or Rocket for Misprint ($4) / Vampire ($7)!
    st_ch = base_state(deck="b_yellow", ante=4, money=42, stake=3, state_name="SHOP")
    st_ch.reroll_cost = 6
    st_ch.blind_on_deck = "Small"
    st_ch.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 16000},
    }
    st_ch.jokers = [
        JokerCard(index=1, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_rocket", name="Rocket", rarity=2, sell_cost=3, ability={"extra": {"dollars": 5, "increase": 2}}),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1),
        JokerCard(index=4, key="j_joker", name="Joker", rarity=1, sell_cost=1, ability={"mult": 4}),
        JokerCard(index=5, key="j_chicot", name="Chicot", rarity=4, sell_cost=10),
    ]
    st_ch.shop_jokers = [
        ShopItem(index=1, sort_id=10001, key="j_misprint", name="Misprint", set="Joker", cost=4, rarity=1),
        ShopItem(index=2, sort_id=10002, key="j_vampire", name="Vampire", set="Joker", cost=7, rarity=2, ability={"extra": 0.1, "x_mult": 1.0}),
    ]
    dec_ch = solve_shop(st_ch)
    assert not (dec_ch.action == "sell_joker" and dec_ch.index in (2, 5)), (
        f"Must NEVER dump Rocket (2) or Chicot (5) when basic flat fodder Joker (+4m, 4) is sellable! Got {dec_ch}"
    )

    # 2. [G43 Loss #15] Ante 1 shop with 0 jokers, $15 cash, empty shelf, and $5 reroll MUST reroll instead of entering A1 Big Blind naked!
    st_a1 = base_state(deck="b_yellow", ante=1, money=15, stake=3, state_name="SHOP")
    st_a1.reroll_cost = 5
    st_a1.blind_on_deck = "Big"
    st_a1.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    st_a1.jokers = []
    st_a1.shop_jokers = []
    st_a1.shop_boosters = []
    dec_a1 = solve_shop(st_a1)
    assert dec_a1.action == "reroll", f"Ante 1 with 0 jokers and $15 cash MUST reroll ($5) instead of walking naked into Big Blind! Got {dec_a1}"

    # 3. [G43 Loss #12 / #14] Ante 4 5/5 slots owning Golden Joker + 4 flat jokers (0 xMults) at $34 cash MUST open $6 Jumbo Buffoon Pack!
    st_bp4 = base_state(deck="b_yellow", ante=4, money=34, stake=3, state_name="SHOP")
    st_bp4.reroll_cost = 20
    st_bp4.blind_on_deck = "Small"
    st_bp4.jokers = [
        JokerCard(index=1, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 64}}),
        JokerCard(index=4, key="j_misprint", name="Misprint", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1),
    ]
    st_bp4.shop_boosters = [
        ShopItem(index=1, sort_id=10003, key="p_buffoon_jumbo_1", name="Jumbo Buffoon Pack", set="Booster", cost=6),
    ]
    dec_bp4 = solve_shop(st_bp4)
    assert dec_bp4.action == "buy_booster", f"Ante 4 0-xMult 5/5 flat lineup with Golden Joker MUST open $6 Jumbo Buffoon Pack! Got {dec_bp4}"


def test_g45_full_slot_buffoon_principal_guard_voucher_discipline_and_copier_constellation() -> None:
    # 1. [G44 Loss #04 / #09] 5/5 slots at $19 cash ($15 < $25 principal post-buy) MUST NOT spam $4 Normal Buffoon Pack!
    st_bp_low = base_state(deck="b_yellow", ante=4, money=19, stake=3, state_name="SHOP")
    st_bp_low.reroll_cost = 20
    st_bp_low.blind_on_deck = "Small"
    st_bp_low.jokers = [
        JokerCard(index=1, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 64}}),
        JokerCard(index=4, key="j_misprint", name="Misprint", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1),
    ]
    st_bp_low.shop_boosters = [
        ShopItem(index=1, sort_id=10101, key="p_buffoon_normal_1", name="Buffoon Pack", set="Booster", cost=4),
    ]
    assert solve_shop(st_bp_low).action != "buy_booster", "Below-$25 5/5 Normal Buffoon Pack must NOT bleed principal!"

    # 2. [G44 Loss #01 & #25] Green Stake Ante 1 at $22 MUST NOT buy Overstock ($10), and Ante 5 Bull MUST NOT buy Seed Money ($10)!
    st_ov1 = base_state(deck="b_yellow", ante=1, money=22, stake=3, state_name="SHOP")
    st_ov1.reroll_cost = 20
    st_ov1.jokers = [JokerCard(index=1, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1)]
    st_ov1.shop_vouchers = [ShopItem(index=1, sort_id=10102, key="v_overstock_norm", name="Overstock", set="Voucher", cost=10)]
    assert solve_shop(st_ov1).action != "buy_voucher", "Green Stake Ante 1 at $22 MUST NOT drain to $12 on Overstock!"

    st_sm_bull = base_state(deck="b_yellow", ante=5, money=40, stake=3, state_name="SHOP")
    st_sm_bull.reroll_cost = 20
    st_sm_bull.jokers = [
        JokerCard(index=1, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 24}),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_sm_bull.shop_vouchers = [ShopItem(index=1, sort_id=10103, key="v_seed_money", name="Seed Money", set="Voucher", cost=10)]
    assert solve_shop(st_sm_bull).action != "buy_voucher", "Green Stake Ante 5 Bull build MUST NOT waste $10 on Seed Money!"

    # 3. [G44 Loss #27] Ante 6 Pre-Boss with Blueprint + Brainstorm + 0 xMults at $28 MUST swap Half Joker -> Constellation ($6)!
    st_c27 = base_state(deck="b_yellow", ante=6, money=28, stake=3, state_name="SHOP")
    st_c27.reroll_cost = 5
    st_c27.blind_on_deck = "Boss"
    st_c27.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_pillar", "name": "The Pillar", "state": "Select", "chips_needed": 72000},
    }
    st_c27.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=26, visible=True)
    st_c27.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 32}),
        JokerCard(index=5, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
    ]
    st_c27.shop_jokers = [
        ShopItem(index=1, sort_id=10104, key="j_constellation", name="Constellation", set="Joker", cost=6, rarity=2, ability={"extra": 0.1, "x_mult": 1.0}),
    ]
    dec_c27 = solve_shop(st_c27)
    assert dec_c27.action == "sell_joker" and dec_c27.buy_after_sell_key == "j_constellation", (
        f"2-Copier 0-xMult build at $28 MUST swap into Constellation ($6)! Got {dec_c27}"
    )


def test_g46_a1_copier_unfixed_baron_ancient_needle_card_sharp_and_eye_planets() -> None:
    """[G45 Losses #1, #6, #11, #18, #19, #21] Verify G46 shop, Boss adaptation, and deck-support fixes."""
    # 1. [G45 Loss #18] A1 R1 shop at $14 owning Riff-raff MUST buy Brainstorm ($10) before A1 Big Blind (450)!
    st_bs1 = base_state(deck="b_yellow", ante=1, money=14, stake=3, state_name="SHOP")
    st_bs1.reroll_cost = 20
    st_bs1.blind_on_deck = "Big"
    st_bs1.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    st_bs1.jokers = [JokerCard(index=1, key="j_riff_raff", name="Riff-raff", rarity=1, sell_cost=3)]
    st_bs1.shop_jokers = [
        ShopItem(index=1, sort_id=10201, key="j_brainstorm", name="Brainstorm", set="Joker", cost=10, rarity=3),
    ]
    dec_bs1 = solve_shop(st_bs1)
    assert dec_bs1.action == "buy_joker" and dec_bs1.index == 1, f"A1 R1 with Riff-raff at $14 MUST buy Brainstorm ($10)! Got {dec_bs1}"

    # 2. [G45 Loss #18] A6 0-strong-xMult build MUST NOT sell solo Photograph for a 3rd/4th flat +Mult (Fortune Teller)!
    st_ph6 = base_state(deck="b_yellow", ante=6, money=12, stake=3, state_name="SHOP")
    st_ph6.reroll_cost = 20
    st_ph6.tarots_used = 14
    st_ph6.blind_on_deck = "Big"
    st_ph6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 144000},
    }
    st_ph6.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_ph6.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, ability={"extra": 2.0}),
        JokerCard(index=5, key="j_popcorn", name="Popcorn", rarity=1, sell_cost=2, ability={"mult": 12}),
    ]
    st_ph6.shop_jokers = [
        ShopItem(index=1, sort_id=10202, key="j_fortune_teller", name="Fortune Teller", set="Joker", cost=6, rarity=1),
    ]
    dec_ph6 = solve_shop(st_ph6)
    assert not (dec_ph6.action == "sell_joker" and dec_ph6.index == 4), (
        f"0-strong-xMult build MUST NOT sell solo Photograph for Fortune Teller! Got {dec_ph6}"
    )

    # 3. [G45 Loss #01] Ante 5 52-card 4-King Pair build MUST NOT swap into Baron ($8)!
    st_bar5 = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="SHOP")
    st_bar5.reroll_cost = 20
    st_bar5.blind_on_deck = "Boss"
    st_bar5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 40000},
    }
    st_bar5.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=18, visible=True)
    st_bar5.jokers = [
        JokerCard(index=1, key="j_burnt", name="Burnt Joker", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1),
        JokerCard(index=5, key="j_raised_fist", name="Raised Fist", rarity=1, sell_cost=2),
    ]
    st_bar5.shop_jokers = [
        ShopItem(index=1, sort_id=10203, key="j_baron", name="Baron", set="Joker", cost=8, rarity=3),
    ]
    dec_bar5 = solve_shop(st_bar5)
    assert dec_bar5.buy_after_sell_key != "j_baron", f"4-King deck in Ante 5 MUST NOT swap into Baron! Got {dec_bar5}"

    # 4. [G45 Loss #11] Pre-Boss facing A7 The Needle (60k) with 0% 1-hand survival MUST swap dead 1.0x Card Sharp -> Half Joker ($5)!
    st_ndl = base_state(deck="b_yellow", ante=7, money=25, stake=3, state_name="SHOP")
    st_ndl.reroll_cost = 20
    st_ndl.blind_on_deck = "Boss"
    st_ndl.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 60000},
    }
    st_ndl.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=28, visible=True)
    st_ndl.jokers = [
        JokerCard(index=1, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_square", name="Square Joker", edition="polychrome", rarity=1, sell_cost=3, ability={"extra": {"chips": 64}}),
    ]
    st_ndl.shop_jokers = [
        ShopItem(index=1, sort_id=10204, key="j_half", name="Half Joker", set="Joker", cost=5, rarity=1, ability={"extra": {"mult": 20, "size": 3}}),
    ]
    dec_ndl = solve_shop(st_ndl)
    assert dec_ndl.action == "sell_joker" and dec_ndl.index == 4 and dec_ndl.buy_after_sell_key == "j_half", (
        f"Dying pre-Boss A7 The Needle build MUST swap dead 1.0x Card Sharp -> Half Joker ($5)! Got {dec_ndl}"
    )

    # 5. [G45 Loss #06] Pre-Boss facing A6 The Eye (72k) with $7 cash and Pair Lv7 MUST buy secondary shelf Planet (Pluto/Earth $3) instead of leaving shop!
    st_eye = base_state(deck="b_yellow", ante=6, money=7, stake=3, state_name="SHOP")
    st_eye.reroll_cost = 20
    st_eye.blind_on_deck = "Boss"
    st_eye.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Select", "chips_needed": 72000},
    }
    st_eye.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=22, visible=True)
    st_eye.hands["High Card"] = HandInfo(name="High Card", level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=3, visible=True)
    st_eye.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"extra": 0.25, "x_mult": 2.25}),
    ]
    st_eye.shop_jokers = [
        ShopItem(index=1, sort_id=10205, key="c_pluto", name="Pluto", set="Planet", cost=3, can_buy_and_use=True),
        ShopItem(index=2, sort_id=10206, key="c_earth", name="Earth", set="Planet", cost=3, can_buy_and_use=True),
    ]
    dec_eye = solve_shop(st_eye)
    assert dec_eye.action == "buy_and_use", (
        f"Pre-Boss A6 The Eye build with $7 cash MUST buy_and_use secondary backup Planet! Got {dec_eye}"
    )

    # 6. [G45 Loss #19] Ante 5 unfixed 4-suit Flush Lv2 deck with [Ancient, Fibonacci, Abstract, Swashbuckler, Supernova] MUST swap into Card Sharp ($6)!
    st_cs19 = base_state(deck="b_yellow", ante=5, money=22, stake=3, state_name="SHOP")
    st_cs19.reroll_cost = 20
    st_cs19.blind_on_deck = "Small"
    st_cs19.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_cs19.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=5, visible=True)
    st_cs19.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=14, visible=True)
    st_cs19.jokers = [
        JokerCard(index=1, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_fibonacci", name="Fibonacci", rarity=2, sell_cost=4),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 12}),
        JokerCard(index=5, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
    ]
    st_cs19.shop_jokers = [
        ShopItem(index=1, sort_id=10207, key="j_card_sharp", name="Card Sharp", set="Joker", cost=6, rarity=2, ability={"extra": {"Xmult": 3}}),
    ]
    dec_cs19 = solve_shop(st_cs19)
    assert dec_cs19.action == "sell_joker" and dec_cs19.buy_after_sell_key == "j_card_sharp", (
        f"Unfixed 4-suit Ancient + 4 flat +Mult build MUST swap into Card Sharp ($6)! Got {dec_cs19}"
    )


def test_g47_campfire_liquidation_drivers_license_hologram_red_card_and_2for1_copier() -> None:
    # 1. [G46 Loss #11] Campfire build at $3 cash MUST NOT standalone-liquidate holo Smiley Face as fodder!
    st_cf11 = base_state(deck="b_yellow", ante=5, money=3, stake=3, state_name="SHOP")
    st_cf11.reroll_cost = 5
    st_cf11.blind_on_deck = "Big"
    st_cf11.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_cf11.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", edition="holo", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_droll", name="Droll Joker", edition="foil", rarity=1, sell_cost=3, ability={"mult": 10}),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.0}),
    ]
    st_cf11.shop_boosters = [
        ShopItem(index=1, sort_id=10301, key="p_buffoon_normal_1", name="Buffoon Pack", set="Booster", cost=4),
    ]
    dec_cf11 = solve_shop(st_cf11)
    assert dec_cf11.action != "sell_joker", (
        f"Campfire build MUST NEVER standalone-liquidate holo Smiley Face (or foil Droll) for a $4 Buffoon Pack! Got {dec_cf11}"
    )

    # 2. [G46 Loss #22] Ante 1 at $16 cash MUST NOT buy $9 Campfire (strands cash at $7 and kills interest ramp)!
    st_cf_a1 = base_state(deck="b_yellow", ante=1, money=16, stake=3, state_name="SHOP")
    st_cf_a1.reroll_cost = 20
    st_cf_a1.blind_on_deck = "Boss"
    st_cf_a1.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_mystic_summit", name="Mystic Summit", rarity=1, sell_cost=2, ability={"extra": {"mult": 15, "d_remaining": 0}}),
    ]
    st_cf_a1.shop_jokers = [
        ShopItem(index=1, sort_id=10302, key="j_campfire", name="Campfire", set="Joker", cost=9, rarity=3, ability={"x_mult": 1.0}),
    ]
    assert solve_shop(st_cf_a1).action != "buy_joker", "Ante 1 at $16 cash MUST NOT buy $9 Campfire!"

    # 3. [G46 Loss #10] Ante 7 facing The Plant with <13 enhanced cards MUST NOT sell active Vampire for 1.0x Driver's License!
    st_dl10 = base_state(deck="b_yellow", ante=7, money=17, stake=3, state_name="SHOP")
    st_dl10.reroll_cost = 20
    st_dl10.blind_on_deck = "Small"
    st_dl10.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 60000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 120000},
    }
    for i in range(6):
        st_dl10.full_deck[i].enhancement = "m_mult"
    st_dl10.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"extra": 0.1, "x_mult": 1.8}),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"extra": 0.1, "x_mult": 2.0}),
        JokerCard(index=5, key="j_photograph", name="Photograph", edition="foil", rarity=1, sell_cost=3),
    ]
    st_dl10.shop_jokers = [
        ShopItem(index=1, sort_id=10303, key="j_drivers_license", name="Driver's License", set="Joker", cost=7, rarity=3, ability={"extra": 3}),
    ]
    dec_dl10 = solve_shop(st_dl10)
    assert dec_dl10.action != "sell_joker", (
        f"Ante 7 with only 6 enhanced cards MUST NOT dump active Vampire for inactive 1.0x Driver's License! Got {dec_dl10}"
    )

    # 4. [G46 Loss #01] Ante 5 Small shop at $9 cash (0 xMult) MUST swap Jolly Joker (+8m) -> Hologram ($7)!
    st_holo1 = base_state(deck="b_yellow", ante=5, money=9, stake=3, state_name="SHOP")
    st_holo1.reroll_cost = 20
    st_holo1.blind_on_deck = "Small"
    st_holo1.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 40000},
    }
    st_holo1.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=22, visible=True)
    st_holo1.jokers = [
        JokerCard(index=1, key="j_even_steven", name="Even Steven", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1, ability={"mult": 8}),
        JokerCard(index=5, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 24}),
    ]
    st_holo1.shop_jokers = [
        ShopItem(index=1, sort_id=10304, key="j_hologram", name="Hologram", set="Joker", cost=7, rarity=2, ability={"extra": 0.25, "x_mult": 1.0}),
    ]
    dec_holo1 = solve_shop(st_holo1)
    assert dec_holo1.action == "sell_joker" and dec_holo1.buy_after_sell_key == "j_hologram", (
        f"Ante 5 Small shop at $9 cash with 0 xMult MUST swap Jolly Joker -> Hologram ($7)! Got {dec_holo1}"
    )

    # 5. [G46 Loss #07] Ante 7 scaled Red Card (+27m) MUST NOT be dumped for Fibonacci ($8) when score drops!
    st_rc7 = base_state(deck="b_yellow", ante=7, money=12, stake=3, state_name="SHOP")
    st_rc7.reroll_cost = 20
    st_rc7.blind_on_deck = "Small"
    st_rc7.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=26, visible=True)
    st_rc7.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 27}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_rc7.shop_jokers = [
        ShopItem(index=1, sort_id=10305, key="j_fibonacci", name="Fibonacci", set="Joker", cost=8, rarity=2),
    ]
    dec_rc7 = solve_shop(st_rc7)
    assert not (dec_rc7.action == "sell_joker" and dec_rc7.index == 4), (
        f"Ante 7 scaled Red Card (+27m) MUST NOT be dumped for Fibonacci ($8)! Got {dec_rc7}"
    )

    # 6. [G46 Loss #18] Under-pace Ante 5 Small shop at $6 MUST NOT 2-for-1 liquidate Blue Joker + Lusty Joker into Brainstorm ($10) crashing survival!
    st_bs18 = base_state(deck="b_yellow", ante=5, money=6, stake=3, state_name="SHOP")
    st_bs18.reroll_cost = 20
    st_bs18.blind_on_deck = "Small"
    st_bs18.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Upcoming", "chips_needed": 40000},
    }
    st_bs18.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=20, visible=True)
    st_bs18.jokers = [
        JokerCard(index=1, key="j_lusty_joker", name="Lusty Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 76}}),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3.0}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_bs18.shop_jokers = [
        ShopItem(index=1, sort_id=10306, key="j_brainstorm", name="Brainstorm", set="Joker", cost=10, rarity=3),
    ]
    dec_bs18 = solve_shop(st_bs18)
    assert dec_bs18.action != "sell_joker", (
        f"Under-pace Ante 5 build at $6 MUST NOT 2-for-1 liquidate Blue+Lusty into Brainstorm ($10) crashing Small Blind survival! Got {dec_bs18}"
    )


def test_g48_egg_swashbuckler_voi_reroll_popcorn_guard_second_copier_and_mystic_needle() -> None:
    """[G47 Losses #04, #08, #12, #14] Rich Egg+Swashbuckler VOI reroll, Bootstraps->Popcorn block, 2nd unpaired copier block, and Mystic Summit Needle D=0."""
    from balatro_ai.solver.state_eval import _eval_blind_survival

    # 1. [G47 Loss #14] Ante 7 Pre-Boss shop at $57 cash facing 120k The Water with Egg($25)+Swashbuckler+Blackboard+Vampire(1.5x)+Acrobat MUST reroll!
    st_w14 = base_state(deck="b_yellow", ante=7, money=57, stake=3, state_name="SHOP")
    st_w14.reroll_cost = 5
    st_w14.blind_on_deck = "Boss"
    st_w14.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_water", "name": "The Water", "state": "Select", "chips_needed": 120000},
    }
    st_w14.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=22, visible=True)
    st_w14.jokers = [
        JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=25),
        JokerCard(index=2, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 34}),
        JokerCard(index=3, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3.0}),
        JokerCard(index=4, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"extra": 0.1, "x_mult": 1.5}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3.0}),
    ]
    dec_w14 = solve_shop(st_w14)
    assert dec_w14.action == "reroll", f"$57 cash Egg+Swashbuckler build facing dangerous 120k The Water MUST reroll instead of leaving! Got {dec_w14}"

    # 2. [G47 Loss #12] Ante 7 Small shop at $47 cash MUST NOT swap scaled Bootstraps (+18m permanent) -> decaying Popcorn (+20m)!
    st_pop12 = base_state(deck="b_yellow", ante=7, money=47, stake=3, state_name="SHOP")
    st_pop12.reroll_cost = 20
    st_pop12.blind_on_deck = "Small"
    st_pop12.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 60000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 120000},
    }
    st_pop12.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=26, visible=True)
    st_pop12.jokers = [
        JokerCard(index=1, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_pop12.shop_jokers = [
        ShopItem(index=1, sort_id=10801, key="j_popcorn", name="Popcorn", set="Joker", cost=5, rarity=1, ability={"mult": 20, "extra": 4}),
    ]
    dec_pop12 = solve_shop(st_pop12)
    assert not (dec_pop12.action == "sell_joker" and dec_pop12.index == 1), (
        f"Ante 7 at $47 cash MUST NOT dump permanent Bootstraps (+18m) for decaying Popcorn (+20m)! Got {dec_pop12}"
    )

    # 3. [G47 Loss #04] Ante 4 at $11 cash already owning unpaired Blueprint + 0 xMults MUST NOT go broke swapping into a 2nd unpaired Brainstorm ($10)!
    st_cp4 = base_state(deck="b_yellow", ante=4, money=11, stake=3, state_name="SHOP")
    st_cp4.reroll_cost = 20
    st_cp4.blind_on_deck = "Big"
    st_cp4.hands["Two Pair"] = HandInfo(name="Two Pair", level=2, chips=40, mult=3, l_chips=20, l_mult=1, played=10, visible=True)
    st_cp4.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 14}),
        JokerCard(index=3, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1, ability={"mult": 8}),
        JokerCard(index=5, key="j_reserved_parking", name="Reserved Parking", rarity=1, sell_cost=3),
    ]
    st_cp4.shop_jokers = [
        ShopItem(index=1, sort_id=10802, key="j_brainstorm", name="Brainstorm", set="Joker", cost=10, rarity=3),
    ]
    dec_cp4 = solve_shop(st_cp4)
    assert not (dec_cp4.action == "sell_joker" and dec_cp4.buy_after_sell_key == "j_brainstorm"), (
        f"0-xMult Ante 4 build at $11 already holding Blueprint MUST NOT go broke buying a 2nd targetless Brainstorm! Got {dec_cp4}"
    )

    # 4. [G47 Loss #08] On The Needle (H=1, D=3), deck_sim MUST burn remaining discards so Mystic Summit (+15m at D=0) activates!
    st_ndl8 = base_state(deck="b_yellow", ante=5, money=10, stake=3)
    st_ndl8.hands["Two Pair"] = HandInfo(name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=16, visible=True)
    bb_ndl8 = BlindInfo(key="bl_needle", name="The Needle", chips_needed=20000, boss=True, disabled=False)
    st_ndl8.jokers = [
        JokerCard(index=1, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    _, m_no_ms, _ = _eval_blind_survival(st_ndl8, 20000.0, "Two Pair", boss_blind=bb_ndl8, n_samples=8)
    st_ndl8_ms = base_state(deck="b_yellow", ante=5, money=10, stake=3)
    st_ndl8_ms.hands["Two Pair"] = st_ndl8.hands["Two Pair"]
    st_ndl8_ms.jokers = list(st_ndl8.jokers) + [
        JokerCard(index=3, key="j_mystic_summit", name="Mystic Summit", rarity=1, sell_cost=2, ability={"extra": {"mult": 15, "d_remaining": 0}}),
    ]
    _, m_with_ms, _ = _eval_blind_survival(st_ndl8_ms, 20000.0, "Two Pair", boss_blind=bb_ndl8, n_samples=8)
    assert m_with_ms > m_no_ms * 1.45, f"Mystic Summit MUST fire at D=0 on The Needle! Got {m_with_ms:.0f} vs {m_no_ms:.0f}"


def test_g49_slot_lockout_unlock_a1_card_sharp_and_a6_hologram_pack_synergy() -> None:
    """[G48 Losses #08, #26 & 5/5 Slot-Lockout] Buy A1 Card Sharp naked, buy A6 Hologram with Jumbo Standard Pack + Brainstorm, and swap slot 4/5 past 3 protected econ/retrigger jokers."""
    # 1. [G48 Loss #26] Ante 1 Round 1 at $15 cash with Owned=[] and Card Sharp ($6) on shelf MUST buy Card Sharp, NEVER reroll over it!
    st_cs1 = base_state(deck="b_yellow", ante=1, money=15, stake=3, state_name="SHOP")
    st_cs1.reroll_cost = 5
    st_cs1.blind_on_deck = "Big"
    st_cs1.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    st_cs1.jokers = []
    st_cs1.shop_jokers = [
        ShopItem(index=1, sort_id=10901, key="j_card_sharp", name="Card Sharp", set="Joker", cost=6, rarity=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    dec_cs1 = solve_shop(st_cs1)
    assert dec_cs1.action == "buy_joker" and dec_cs1.index == 1, (
        f"Ante 1 at $15 cash with empty slots MUST buy Card Sharp ($6) instead of rerolling over it! Got {dec_cs1}"
    )

    # 2. [G48 Loss #08] Ante 6 Big shop at $17 cash with Brainstorm + Acrobat + Half + Crazy(foil) + Chad and Hologram ($7) + Jumbo Standard Pack ($6) MUST take Hologram!
    st_h6 = base_state(deck="b_yellow", ante=6, money=17, stake=3, state_name="SHOP")
    st_h6.reroll_cost = 20
    st_h6.blind_on_deck = "Big"
    st_h6.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 36000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_tooth", "name": "The Tooth", "state": "Upcoming", "chips_needed": 72000},
    }
    st_h6.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=22, visible=True)
    st_h6.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=4, key="j_crazy", name="Crazy Joker", edition="foil", rarity=1, sell_cost=3, ability={"mult": 12}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3.0}),
    ]
    st_h6.shop_jokers = [
        ShopItem(index=1, sort_id=10902, key="j_hologram", name="Hologram", set="Joker", cost=7, rarity=2, ability={"extra": 0.25, "x_mult": 1.0}),
    ]
    st_h6.shop_boosters = [
        ShopItem(index=1, sort_id=10903, key="p_standard_jumbo_1", name="Jumbo Standard Pack", set="Booster", cost=6),
    ]
    dec_h6 = solve_shop(st_h6)
    assert dec_h6.action == "sell_joker" and dec_h6.buy_after_sell_key == "j_hologram", (
        f"Ante 6 at $17 owning Brainstorm with Hologram ($7) + Jumbo Standard Pack ($6) on shelf MUST swap into Hologram! Got {dec_h6}"
    )

    # 2b. [G49 Double-Count Cleanup] Once 1.0x Hologram IS owned with $22 cash and $4 Standard Packs on shelf, MUST open Standard Pack!
    st_h11 = base_state(deck="b_yellow", ante=6, money=22, stake=3, state_name="SHOP")
    st_h11.reroll_cost = 8
    st_h11.blind_on_deck = "Boss"
    st_h11.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_water", "name": "The Water", "state": "Select", "chips_needed": 72000},
    }
    st_h11.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=38, visible=True)
    st_h11.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_vagabond", name="Vagabond", edition="polychrome", rarity=3, sell_cost=5),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"extra": 0.25, "x_mult": 1.0}),
    ]
    st_h11.shop_boosters = [
        ShopItem(index=1, sort_id=10911, key="p_standard_normal_1", name="Standard Pack", set="Booster", cost=4),
        ShopItem(index=2, sort_id=10912, key="p_standard_normal_2", name="Standard Pack", set="Booster", cost=4),
    ]
    dec_h11 = solve_shop(st_h11)
    assert dec_h11.action == "buy_booster" and dec_h11.index in (1, 2), (
        f"$22 cash owning 1.0x Hologram MUST open $4 Standard Pack (+0.25x guaranteed) instead of leaving shop! Got {dec_h11}"
    )

    # 3. [5/5 Slot-Lockout Fix] Ante 2 at $24 cash owning 3 protected 0-score econ/retrigger jokers + 2 flat commons MUST swap a flat common for Blueprint ($10)!
    st_lock = base_state(deck="b_yellow", ante=2, money=24, stake=3, state_name="SHOP")
    st_lock.reroll_cost = 20
    st_lock.blind_on_deck = "Small"
    st_lock.jokers = [
        JokerCard(index=1, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1, ability={"mult": 8}),
        JokerCard(index=5, key="j_sly", name="Sly Joker", rarity=1, sell_cost=1),
    ]
    st_lock.shop_jokers = [
        ShopItem(index=1, sort_id=10904, key="j_blueprint", name="Blueprint", set="Joker", cost=10, rarity=3),
    ]
    dec_lock = solve_shop(st_lock)
    assert dec_lock.action == "sell_joker" and dec_lock.index in (4, 5) and dec_lock.buy_after_sell_key == "j_blueprint", (
        f"5/5 board with 3 protected econ/retrigger jokers MUST swap slot 4/5 flat common for Blueprint ($10)! Got {dec_lock}"
    )















