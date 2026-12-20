"""Domain tests for `hand_solver`, `hand_candidates`, `hand_rollout`, `joker_order`, and `deck_sim`."""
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


def test_hand_solver_lethal_blue_seal_and_rtb() -> None:
    st = _base_state(ante=1)
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=60)
    st.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "3", "Clubs", seal="Blue"), _card(4, "5", "Diamonds"),
        _card(5, "7", "Clubs"), _card(6, "8", "Diamonds"),
    ]
    dec = solve_hand(st)
    assert dec.action == "play"
    assert 3 not in dec.card_indices  # Blue Seal held in hand on lethal!

    # Ride the Bus protects non-face scoring over a face pair when close
    st2 = _base_state(ante=2)
    st2.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100)
    st2.jokers = [JokerCard(index=1, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 15.0})]
    st2.hand = [
        _card(1, "King", "Spades"), _card(2, "King", "Hearts"),
        _card(3, "5", "Clubs"), _card(4, "5", "Diamonds"),
        _card(5, "9", "Spades"), _card(6, "2", "Hearts"),
    ]
    dec2 = solve_hand(st2)
    assert dec2.action == "play"
    assert 1 not in dec2.card_indices and 2 not in dec2.card_indices


def test_hand_solver_guaranteed_loss_discard_and_the_fish() -> None:
    st = _base_state(ante=3)
    st.hands_left = 1
    st.discards_left = 2
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=600)
    st.hand = [
        _card(1, "4", "Spades"), _card(2, "4", "Hearts"), _card(3, "Ace", "Spades"), _card(4, "King", "Spades"),
        _card(5, "Queen", "Spades"), _card(6, "7", "Clubs"), _card(7, "8", "Diamonds"), _card(8, "2", "Hearts"),
    ]
    dec = solve_hand(st)
    assert dec.action == "discard"

    st_fish = _base_state(ante=4)
    st_fish.hands_left = 3
    st_fish.discards_left = 2
    st_fish.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=9000, boss=True)
    st_fish.jokers = [JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10.0})]
    st_fish.hand = [
        PlayingCard(index=1, hidden=True), PlayingCard(index=2, hidden=True),
        _card(3, "Ace", "Spades"), _card(4, "9", "Hearts"), _card(5, "5", "Clubs"), _card(6, "2", "Diamonds"),
    ]
    dec_fish = solve_hand(st_fish)
    assert dec_fish.action == "discard"
    assert any(idx in dec_fish.card_indices for idx in (1, 2))


def test_joker_order_fast_path_parity() -> None:
    st = _base_state(ante=4)
    st.hands["Pair"].played = 17
    st.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1),
        JokerCard(index=4, key="j_stuntman", name="Stuntman", rarity=2, ability={"extra": {"chip_mod": 250}}),
    ]
    played = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]
    held = [_card(3, "King", "Clubs", enhancement="m_steel")]
    _, j_order, res = optimize_play_and_joker_order(st, played, held)

    best_bf = -1.0
    for perm in itertools.permutations(range(len(st.jokers))):
        st_p = _base_state(ante=4)
        st_p.hands["Pair"].played = 17
        st_p.jokers = [st.jokers[i] for i in perm]
        r_p = score_hand(st_p, played, held)
        if r_p.expected_score > best_bf:
            best_bf = r_p.expected_score
    assert abs(res.expected_score - best_bf) < 1e-6
    assert len(j_order) == 4


def test_module1_play_discard_and_joker_order_upgrades() -> None:
    from balatro_ai.solver.joker_order import optimize_joker_order

    # 1. optimize_play_and_joker_order places +Mult cards before Triboulet Kings, but King leftmost with Hanging Chad
    st = _base_state(ante=4)
    trib = JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, ability={"extra": 2})
    st.jokers = [trib]
    flush_cards = [
        _card(1, "King", "Hearts"),
        _card(2, "5", "Hearts", enhancement="m_mult"),
        _card(3, "4", "Hearts", enhancement="m_mult"),
        _card(4, "7", "Hearts"),
        _card(5, "9", "Hearts"),
    ]
    ord_no_chad, _, res_no_chad = optimize_play_and_joker_order(st, flush_cards, [])
    assert ord_no_chad[-1].rank == "King"
    assert res_no_chad.min_score > score_hand(st, flush_cards, []).min_score

    chad = JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2})
    st.jokers = [trib, chad]
    ord_chad, _, _ = optimize_play_and_joker_order(st, flush_cards, [])
    assert ord_chad[0].rank == "King"

    # 2. Raised Fist placed before Baron; Midas Mask placed before Vampire even when n > 5 (6 jokers)
    rf = JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1)
    baron = JokerCard(index=2, key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5})
    st_rf = _base_state(ante=3)
    st_rf.jokers = [baron, rf]
    j_ord_rf, res_rf = optimize_joker_order(st_rf, [_card(1, "Ace", "Spades")], [_card(2, "2", "Clubs"), _card(3, "King", "Diamonds")])
    assert j_ord_rf == [2, 1]
    assert res_rf.min_score == 120  # 16 * ((1 + 4) * 1.5)

    st_mv6 = _base_state(ante=5)
    st_mv6.jokers = [
        JokerCard(index=1, key="j_vampire", name="Vampire", rarity=2, ability={"extra": 0.1, "x_mult": 1.5}),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 4}),
        JokerCard(index=3, key="j_stuntman", name="Stuntman", rarity=2, ability={"extra": {"chip_mod": 250}}),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=1, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_abstract", name="Abstract Joker", rarity=1, ability={"extra": 3}),
        JokerCard(index=6, key="j_midas_mask", name="Midas Mask", rarity=2, edition="polychrome"),
    ]
    j_ord_mv6, _ = optimize_joker_order(st_mv6, [_card(1, "King", "Spades")], [])
    assert j_ord_mv6.index(6) < j_ord_mv6.index(1)

    # 3. The Ox avoids losing $25 by playing Two Pair instead of Pair; The Eye picks unplayed Three of a Kind
    st_ox = _base_state(ante=3, money=25)
    st_ox.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=60, boss=True)
    st_ox.targets["most_played_poker_hand"] = "Pair"
    st_ox.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs"), _card(4, "King", "Diamonds"),
    ]
    dec_ox = solve_hand(st_ox)
    assert dec_ox.action == "play" and dec_ox.hand_name == "Two Pair"

    st_eye = _base_state(ante=3, money=10)
    st_eye.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=200, boss=True)
    st_eye.hands_left = 2
    st_eye.discards_left = 0
    st_eye.hands["Pair"].played_this_round = 1
    st_eye.hands["High Card"].played_this_round = 1
    st_eye.hands["Two Pair"].played_this_round = 1
    st_eye.hand = [
        _card(1, "7", "Spades"), _card(2, "7", "Hearts"), _card(3, "7", "Clubs"),
        _card(4, "9", "Diamonds"), _card(5, "2", "Spades"),
    ]
    dec_eye = solve_hand(st_eye)
    assert dec_eye.action == "play" and dec_eye.hand_name == "Three of a Kind"


def test_green_stake_g9_root_cause_fixes() -> None:
    """Regression suite for G9 fixes (The Mark face-down Ride the Bus, Ancient low-suit discard + Square guard, Blackboard D=0 red flush, never reroll past shelf xMult/Buffoon, The Ox Bootstraps wipe, Brainstorm vs Flower Pot)."""
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.hand_solver import _candidate_discards, solve_hand
    from balatro_ai.solver.shop_solver import solve_shop

    # 1. [022844] On The Mark, hidden face-down card MUST trigger resets_ride_the_bus=True!
    st_mk = _base_state(deck="b_yellow", ante=7, money=66)
    st_mk.stake = 3
    st_mk.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=120000, boss=True, disabled=False)
    st_mk.jokers = [
        JokerCard(index=1, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=2, ability={"mult": 35}),
        JokerCard(index=2, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4),
    ]
    hid_c = _card(1, "Queen", "Spades")
    hid_c.hidden = True
    res_mk = score_hand(st_mk, [hid_c], [_card(2, "9", "Hearts")], st_mk.jokers)
    assert res_mk.resets_ride_the_bus is True, "Face-down card on The Mark is guaranteed a face card and must reset Ride the Bus!"

    # 2. [021410] j_ancient with only 1 target-suit card in hand MUST still generate target-suit discard and discard instead of 4-card Square trash!
    st_anc = _base_state(deck="b_yellow", ante=6, money=43)
    st_anc.stake = 3
    st_anc.hands_left = 4
    st_anc.discards_left = 3
    st_anc.targets = {"ancient_suit": "Clubs"}
    st_anc.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=54000, boss=False, disabled=False)
    st_anc.hands["Flush"] = HandInfo(name="Flush", level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=10, visible=True)
    st_anc.jokers = [
        JokerCard(index=1, key="j_scholar", name="Scholar", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", edition="polychrome", rarity=1, sell_cost=2, ability={"extra": {"chips": 48, "chip_mod": 4}}),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=4, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_anc.hand = [
        _card(1, "King", "Hearts"),
        _card(2, "Queen", "Diamonds"),
        _card(3, "9", "Spades"),
        _card(4, "7", "Hearts"),
        _card(5, "5", "Clubs"),
        _card(6, "4", "Spades"),
        _card(7, "3", "Diamonds"),
        _card(8, "2", "Hearts"),
    ]
    cands_anc = _candidate_discards(st_anc, primary_hand="Flush")
    assert any(4 not in dc and len(dc) == 5 for dc in cands_anc), f"Ancient with 1 Club must still generate 5-card non-Club discard! Got {cands_anc}"
    hdec_anc = solve_hand(st_anc)
    assert hdec_anc.action == "discard", f"Ancient+Blueprint on 54k Big Blind must discard for Clubs Flush instead of playing 4-card Square trash! Got {hdec_anc}"

    # 3. [021402] solve_shop MUST NEVER reroll away a positive-utility xMult (j_card_sharp) or positive Buffoon Pack!
    st_cs = _base_state(deck="b_yellow", ante=5, money=12)
    st_cs.stake = 3
    st_cs.state_name = "SHOP"
    st_cs.reroll_cost = 6
    st_cs.blind_on_deck = "Small"
    st_cs.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 40000},
    }
    st_cs.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 15}),
        JokerCard(index=5, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
    ]
    st_cs.shop_jokers = [
        ShopItem(index=1, sort_id=991, key="j_card_sharp", set="Joker", name="Card Sharp", cost=6, rarity=2, ability={"extra": {"Xmult": 3}}),
    ]
    dec_cs = solve_shop(st_cs)
    assert dec_cs.action != "reroll", f"Must NEVER reroll away positive-dU Card Sharp ($6) on shelf! Got {dec_cs}"

    # 4. [022646] A5 Buffoon Pack with j_brainstorm vs j_flower_pot MUST swap into j_brainstorm!
    st_bs5 = _base_state(deck="b_yellow", ante=5, money=26)
    st_bs5.stake = 3
    st_bs5.state_name = "BUFFOON_PACK"
    st_bs5.pack_type = "BUFFOON_PACK"
    st_bs5.pack_choices_left = 1
    st_bs5.blind_on_deck = "Boss"
    st_bs5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_water", "name": "The Water", "state": "Select", "chips_needed": 40000},
    }
    st_bs5.jokers = [
        JokerCard(index=1, key="j_smeared", name="Smeared Joker", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_arrowhead", name="Arrowhead", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"extra": {"mult": 15}}),
        JokerCard(index=5, key="j_flower_pot", name="Flower Pot", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_bs5.pack_cards = [
        {"index": 1, "key": "j_brainstorm", "set": "Joker", "name": "Brainstorm", "rarity": 3, "cost": 10, "can_select": True},
        {"index": 2, "key": "j_scary_face", "set": "Joker", "name": "Scary Face", "rarity": 1, "cost": 4, "can_select": True},
    ]
    pdec_bs5 = solve_pack(st_bs5)
    assert pdec_bs5.action == "sell_joker", f"A5 Buffoon Pack must swap into Brainstorm instead of skipping! Got {pdec_bs5}"


def test_green_stake_g14_root_cause_fixes() -> None:
    """Regression suite for G14 Green Stake losses and 90% push."""
    # 1. [054934] Flush God-Run (The Tribe + Crafty + Constellation + Bloodstone, Flush Lv6) MUST discard for 1-shot Flush instead of playing 5.9k Two Pair!
    st_fl5 = _base_state(deck="b_yellow", ante=5, money=38)
    st_fl5.stake = 3
    st_fl5.round = 14
    st_fl5.state_name = "SELECTING_HAND"
    st_fl5.hands_left = 4
    st_fl5.discards_left = 2
    st_fl5.chips = 0
    st_fl5.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=30000, boss=False)
    st_fl5.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=7, visible=True)
    st_fl5.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=12, visible=True)
    st_fl5.jokers = [
        JokerCard(index=1, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Flush"}),
        JokerCard(index=2, key="j_fortune_teller", name="Fortune Teller", rarity=1, edition="holo", sell_cost=4),
        JokerCard(index=3, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Flush"}),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.8, "extra": 0.1}),
        JokerCard(index=5, key="j_bloodstone", name="Bloodstone", rarity=2, edition="polychrome", sell_cost=5),
    ]
    st_fl5.hand = [
        _card(1, "10", "Spades"), _card(2, "10", "Hearts"),
        _card(3, "4", "Clubs"), _card(4, "4", "Diamonds"),
        _card(5, "King", "Hearts"), _card(6, "Queen", "Hearts"),
        _card(7, "7", "Hearts"), _card(8, "2", "Clubs"),
    ]
    fl_ids = {(c.rank, c.suit) for c in st_fl5.hand}
    st_fl5.remaining_deck = [c for c in st_fl5.full_deck if (c.rank, c.suit) not in fl_ids]
    hdec_fl5 = solve_hand(st_fl5)
    assert hdec_fl5.action == "discard", f"Flush Lv6 + Tribe + Bloodstone with 4 Hearts and 2 discards MUST discard for 1-shot Flush, got {hdec_fl5}"

    # 2. [055200] Ante 3 holding Splash + Greedy + Blackboard MUST NEVER sell Blackboard for Odd Todd (foil)!
    st_bb3 = _base_state(deck="b_yellow", ante=3, money=36)
    st_bb3.stake = 3
    st_bb3.round = 6
    st_bb3.state_name = "SHOP"
    st_bb3.blind_on_deck = "Big"
    st_bb3.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 3900},
        "Boss": {"key": "bl_mouth", "name": "The Mouth", "state": "Upcoming", "chips_needed": 5200},
    }
    st_bb3.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=8, visible=True)
    st_bb3.jokers = [
        JokerCard(index=1, key="j_greedy_joker", name="Greedy Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_splash", name="Splash", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_bb3.shop_jokers = [
        ShopItem(index=1, sort_id=9401, key="j_odd_todd", set="Joker", name="Odd Todd", cost=6, rarity=1, edition="foil"),
    ]
    dec_bb3 = solve_shop(st_bb3)
    assert not (dec_bb3.action == "sell_joker" and dec_bb3.index == 4), (
        f"Ante 3 MUST NEVER sell Blackboard for Odd Todd (foil) when Splash/Greedy exist: {dec_bb3}"
    )

    # 3. [060918] Ante 5 shaky Big Blind MUST NOT sell Fibonacci for zero-score Gift Card!
    st_gf5 = _base_state(deck="b_yellow", ante=5, money=5)
    st_gf5.stake = 3
    st_gf5.round = 13
    st_gf5.state_name = "SHOP"
    st_gf5.blind_on_deck = "Big"
    st_gf5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 40000},
    }
    st_gf5.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=16, visible=True)
    st_gf5.jokers = [
        JokerCard(index=1, key="j_fibonacci", name="Fibonacci", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 16}),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 8}),
        JokerCard(index=5, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
    ]
    st_gf5.shop_jokers = [
        ShopItem(index=1, sort_id=9402, key="j_gift", set="Joker", name="Gift Card", cost=6, rarity=2),
    ]
    dec_gf5 = solve_shop(st_gf5)
    assert not (dec_gf5.action == "sell_joker" and getattr(dec_gf5, "buy_after_sell_key", None) == "j_gift"), (
        f"Ante 5 with shaky Big Blind must NOT sell Fibonacci for zero-score Gift Card: {dec_gf5}"
    )

    # 4. [055817] Rich Bull ($75 cash) in Ante 5 with only 1 strong xMult MUST reroll surplus above $55!
    st_bull5 = _base_state(deck="b_yellow", ante=5, money=75)
    st_bull5.stake = 3
    st_bull5.round = 12
    st_bull5.state_name = "SHOP"
    st_bull5.reroll_cost = 5
    st_bull5.blind_on_deck = "Big"
    st_bull5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_bull5.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=15, visible=True)
    st_bull5.jokers = [
        JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 80, "chip_mod": 4}}),
        JokerCard(index=4, key="j_riff_raff", name="Riff-raff", rarity=1, edition="holo", sell_cost=4),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
    ]
    st_bull5.shop_jokers = []
    dec_bull5 = solve_shop(st_bull5)
    assert dec_bull5.action == "reroll", f"Rich Bull ($75) in A5 with only 1 strong xMult must reroll for 2nd xMult: {dec_bull5}"

    # 5. [061348] Ante 1 R2 crushing Boss ($19 cash) MUST buy $10 Clearance Sale!
    st_clr1 = _base_state(deck="b_yellow", ante=1, money=19)
    st_clr1.stake = 3
    st_clr1.round = 2
    st_clr1.state_name = "SHOP"
    st_clr1.blind_on_deck = "Boss"
    st_clr1.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 600},
    }
    st_clr1.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 6}),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, edition="holo", sell_cost=4),
    ]
    st_clr1.shop_vouchers = [
        ShopItem(index=1, sort_id=9403, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10),
    ]
    dec_clr1 = solve_shop(st_clr1)
    assert dec_clr1.action == "buy_voucher", f"A1 R2 crushing Boss at $19 must buy $10 Clearance Sale: {dec_clr1}"

    # 6. [055233] Ante 4 rich ($32 cash) with 0 strong xMult MUST reroll surplus above $25!
    st_a4_hunt = _base_state(deck="b_yellow", ante=4, money=32)
    st_a4_hunt.stake = 3
    st_a4_hunt.round = 10
    st_a4_hunt.state_name = "SHOP"
    st_a4_hunt.reroll_cost = 5
    st_a4_hunt.blind_on_deck = "Big"
    st_a4_hunt.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_a4_hunt.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=14, visible=True)
    st_a4_hunt.jokers = [
        JokerCard(index=1, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 64, "chip_mod": 4}}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3),
    ]
    st_a4_hunt.shop_jokers = []
    dec_a4_hunt = solve_shop(st_a4_hunt)
    assert dec_a4_hunt.action == "reroll", f"A4 rich ($32) build with 0 strong xMult must start surplus xMult hunt above $25: {dec_a4_hunt}"


def test_green_stake_g15_root_cause_fixes() -> None:
    # 1. [065153] Ante 6 MUST NOT sell Brainstorm -> The Duo when non-core fillers (Banner/Abstract/Supernova) are affordable!
    st_bs6 = _base_state(deck="b_yellow", ante=6, money=24)
    st_bs6.stake = 3
    st_bs6.round = 16
    st_bs6.state_name = "SHOP"
    st_bs6.reroll_cost = 20
    st_bs6.blind_on_deck = "Big"
    st_bs6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 72000},
    }
    st_bs6.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=25, visible=True)
    st_bs6.jokers = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 2.0}),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
    ]
    st_bs6.shop_jokers = [
        ShopItem(index=1, sort_id=9501, key="j_duo", set="Joker", name="The Duo", cost=8, rarity=3, ability={"Xmult": 2, "type": "Pair"}),
    ]
    dec_bs6 = solve_shop(st_bs6)
    assert not (dec_bs6.action == "sell_joker" and dec_bs6.index in (1, 2)), (
        f"Must NEVER cannibalize Brainstorm/Campfire for The Duo when fillers exist: {dec_bs6}"
    )

    # 2. [065343] Ante 4 MUST NEVER sell Legendary Triboulet -> Blueprint even when Triboulet is the only affordable victim!
    st_trib4 = _base_state(deck="b_yellow", ante=4, money=4)
    st_trib4.stake = 3
    st_trib4.round = 10
    st_trib4.state_name = "SHOP"
    st_trib4.reroll_cost = 20
    st_trib4.blind_on_deck = "Big"
    st_trib4.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_trib4.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=12, visible=True)
    st_trib4.jokers = [
        JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, sell_cost=10),
        JokerCard(index=2, key="j_raised_fist", name="Raised Fist", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 48}}),
        JokerCard(index=4, key="j_flash", name="Flash Card", rarity=2, sell_cost=3, ability={"mult": 10}),
        JokerCard(index=5, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2),
    ]
    st_trib4.shop_jokers = [
        ShopItem(index=1, sort_id=9502, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
    ]
    dec_trib4 = solve_shop(st_trib4)
    assert not (dec_trib4.action == "sell_joker" and dec_trib4.index == 1), (
        f"Must NEVER sell Legendary Triboulet for Blueprint: {dec_trib4}"
    )

    # 3. [065548] Ante 6 Pre-Plant with Cavendish+Brainstorm+PhotoChad+Banner MUST NOT dismantle PhotoChad for Even Steven!
    st_pc6 = _base_state(deck="b_yellow", ante=6, money=25)
    st_pc6.stake = 3
    st_pc6.round = 17
    st_pc6.state_name = "SHOP"
    st_pc6.reroll_cost = 20
    st_pc6.blind_on_deck = "Boss"
    st_pc6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 72000},
    }
    st_pc6.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_pc6.jokers = [
        JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_pc6.shop_jokers = [
        ShopItem(index=1, sort_id=9503, key="j_even_steven", set="Joker", name="Even Steven", cost=4, rarity=1),
    ]
    dec_pc6 = solve_shop(st_pc6)
    assert not (dec_pc6.action == "sell_joker" and dec_pc6.index in (4, 5)), (
        f"Must NEVER dismantle PhotoChad for Even Steven on The Plant when Banner exists and Cavendish+Brainstorm clear: {dec_pc6}"
    )

    # 4. [065316] Ante 2 MUST NOT sell Burglar -> Banner when Smiley/Greedy filler exists!
    st_bg2 = _base_state(deck="b_yellow", ante=2, money=18)
    st_bg2.stake = 3
    st_bg2.round = 5
    st_bg2.state_name = "SHOP"
    st_bg2.reroll_cost = 20
    st_bg2.blind_on_deck = "Big"
    st_bg2.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 1350},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 1800},
    }
    st_bg2.jokers = [
        JokerCard(index=1, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_greedy_joker", name="Greedy Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=2, ability={"mult": 4}),
    ]
    st_bg2.shop_jokers = [
        ShopItem(index=1, sort_id=9504, key="j_banner", set="Joker", name="Banner", cost=5, rarity=1),
    ]
    dec_bg2 = solve_shop(st_bg2)
    assert not (dec_bg2.action == "sell_joker" and dec_bg2.index == 1), (
        f"Must NEVER sell Burglar for Banner in Ante 2 when fillers exist: {dec_bg2}"
    )

    # 5. [064024] The Needle H=1 D=1 with Blackboard + Mystic Summit + Red Pair (5H, 5D) + 2 non-paired Reds MUST keep the Pair!
    st_ndl = _base_state(deck="b_yellow", ante=4, money=25)
    st_ndl.stake = 3
    st_ndl.state_name = "SELECTING_HAND"
    st_ndl.hands_left = 1
    st_ndl.discards_left = 1
    st_ndl.chips = 0
    st_ndl.blind = BlindInfo(key="bl_needle", name="The Needle", chips_needed=8000, boss=True, disabled=False)
    st_ndl.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=14, visible=True)
    st_ndl.jokers = [
        JokerCard(index=1, key="j_mystic_summit", name="Mystic Summit", rarity=1, sell_cost=2, ability={"mult": 15}),
        JokerCard(index=2, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 3}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=5, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_ndl.hand = [
        _card(1, "10", "Hearts"),
        _card(2, "9", "Hearts"),
        _card(3, "5", "Hearts"),
        _card(4, "5", "Diamonds"),
        _card(5, "Queen", "Clubs"),
        _card(6, "8", "Spades"),
        _card(7, "7", "Clubs"),
        _card(8, "3", "Spades"),
    ]
    st_ndl.remaining_deck = [
        _card(i + 1, r, s)
        for i, (r, s) in enumerate([
            ("King", "Spades"), ("Ace", "Clubs"), ("Jack", "Spades"), ("6", "Clubs"),
            ("4", "Spades"), ("2", "Clubs"), ("King", "Hearts"), ("4", "Diamonds"),
        ])
    ]
    hdec_ndl = solve_hand(st_ndl)
    assert hdec_ndl.action == "discard" and 3 not in hdec_ndl.card_indices and 4 not in hdec_ndl.card_indices, (
        f"The Needle H=1 D=1 Blackboard+Mystic Summit must keep Pair of 5s (3,4) and discard non-paired reds! Got {hdec_ndl}"
    )

    # 6. [064545] Banner with Two Pair Lv9 holding 247-chip Pair (<25% pace) and D=2 MUST discard to dig for Two Pair!
    st_bn5 = _base_state(deck="b_yellow", ante=5, money=6)
    st_bn5.stake = 3
    st_bn5.state_name = "SELECTING_HAND"
    st_bn5.hands_left = 3
    st_bn5.discards_left = 2
    st_bn5.chips = 510
    st_bn5.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=20000, boss=False, disabled=False)
    st_bn5.hands["Two Pair"] = HandInfo(name="Two Pair", level=9, chips=180, mult=10, l_chips=20, l_mult=1, played=12, visible=True)
    st_bn5.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=3, visible=True)
    st_bn5.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_drunkard", name="Drunkard", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_space", name="Space Joker", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_luchador", name="Luchador", rarity=2, sell_cost=3),
    ]
    st_bn5.hand = [
        _card(1, "Queen", "Spades", enhancement="glass"),
        _card(2, "9", "Spades"),
        _card(3, "9", "Diamonds"),
        _card(4, "8", "Clubs"),
        _card(5, "7", "Hearts"),
        _card(6, "5", "Clubs"),
        _card(7, "3", "Hearts"),
        _card(8, "2", "Diamonds"),
    ]
    st_bn5.remaining_deck = [
        _card(i + 1, r, s, enhancement=("glass" if i == 0 else "none"))
        for i, (r, s) in enumerate([
            ("Queen", "Hearts"), ("Queen", "Diamonds"), ("8", "Spades"), ("8", "Diamonds"),
            ("7", "Spades"), ("5", "Hearts"), ("King", "Clubs"), ("King", "Hearts"),
            ("Ace", "Spades"), ("Ace", "Diamonds"), ("10", "Clubs"), ("10", "Hearts"),
        ])
    ]
    hdec_bn5 = solve_hand(st_bn5)
    assert hdec_bn5.action == "discard", f"Banner with Two Pair Lv9 holding tiny Pair (<25% pace) must discard to dig for Two Pair! Got {hdec_bn5}"


def test_green_stake_g17_root_cause_fixes() -> None:
    # 1. [080106] Pre-Needle shop at $12 owning v_directors_cut MUST reserve $10 for Boss reroll instead of buying $4 pack / $5 reroll!
    st_dc_n = _base_state(deck="b_yellow", ante=5, money=12)
    st_dc_n.stake = 3
    st_dc_n.round = 14
    st_dc_n.state_name = "SHOP"
    st_dc_n.reroll_cost = 5
    st_dc_n.vouchers = ["v_directors_cut"]
    st_dc_n.blind_on_deck = "Boss"
    st_dc_n.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 20000},
    }
    st_dc_n.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=20, visible=True)
    st_dc_n.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=2, ability={"mult": 22}),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_dc_n.shop_boosters = [
        ShopItem(index=1, sort_id=9701, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4),
    ]
    dec_dc_n = solve_shop(st_dc_n)
    assert dec_dc_n.action == "next_round", (
        f"Must reserve $10 for Director's Cut Boss reroll before lethal The Needle (Card Sharp dead on Needle!): {dec_dc_n}"
    )

    # 2. [080103] Rich Bull ($54) in A6 with only Acrobat (0 Strong xMult!) MUST reroll to hunt a Strong xMult!
    st_b6 = _base_state(deck="b_yellow", ante=6, money=54)
    st_b6.stake = 3
    st_b6.round = 16
    st_b6.state_name = "SHOP"
    st_b6.reroll_cost = 5
    st_b6.blind_on_deck = "Big"
    st_b6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Upcoming", "chips_needed": 72000},
    }
    st_b6.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=25, visible=True)
    st_b6.jokers = [
        JokerCard(index=1, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_b6.shop_jokers = []
    dec_b6 = solve_shop(st_b6)
    assert dec_b6.action == "reroll", f"Rich Bull ($54) in A6 with 0 Strong xMult must reroll (Acrobat must not lock $60 principal!): {dec_b6}"

    # 3. [075327] Ante 5 owning Hanging Chad + Misprint MUST NOT sell Hanging Chad for Gros Michel!
    st_hc5 = _base_state(deck="b_yellow", ante=5, money=25)
    st_hc5.stake = 3
    st_hc5.round = 13
    st_hc5.state_name = "SHOP"
    st_hc5.reroll_cost = 20
    st_hc5.blind_on_deck = "Big"
    st_hc5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_hc5.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_hc5.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_misprint", name="Misprint", rarity=1, sell_cost=2),
    ]
    st_hc5.shop_jokers = [
        ShopItem(index=1, sort_id=9702, key="j_gros_michel", set="Joker", name="Gros Michel", cost=5, rarity=1, ability={"mult": 15}),
    ]
    dec_hc5 = solve_shop(st_hc5)
    assert not (dec_hc5.action == "sell_joker" and dec_hc5.index == 4), (
        f"Must NEVER sell Hanging Chad for Gros Michel when Misprint/Sly filler exists: {dec_hc5}"
    )

    # 4. [081121] The Eye H=3 D=2 with Pair played and High Card non-lethal (31k/71k) MUST NOT burn High Card!
    st_eye7 = _base_state(deck="b_yellow", ante=7, money=47)
    st_eye7.stake = 3
    st_eye7.state_name = "SELECTING_HAND"
    st_eye7.hands_left = 3
    st_eye7.discards_left = 2
    st_eye7.chips = 48960
    st_eye7.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=120000, boss=True, disabled=False)
    st_eye7.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=30, played_this_round=1, visible=True)
    st_eye7.hands["High Card"] = HandInfo(name="High Card", level=3, chips=25, mult=3, l_chips=10, l_mult=1, played=5, played_this_round=0, visible=True)
    st_eye7.hands["Two Pair"] = HandInfo(name="Two Pair", level=2, chips=40, mult=3, l_chips=20, l_mult=1, played=4, played_this_round=0, visible=True)
    st_eye7.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 34}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 3.0}),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 2.0}),
    ]
    st_eye7.hand = [
        _card(1, "Ace", "Clubs"),
        _card(2, "Jack", "Clubs"),
        _card(3, "9", "Hearts"),
        _card(4, "7", "Spades"),
        _card(5, "5", "Diamonds"),
        _card(6, "4", "Diamonds"),
        _card(7, "3", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    st_eye7.remaining_deck = [
        _card(i + 1, r, s)
        for i, (r, s) in enumerate([
            ("Ace", "Spades"), ("Ace", "Hearts"), ("Jack", "Hearts"), ("9", "Clubs"),
            ("7", "Hearts"), ("5", "Clubs"), ("4", "Clubs"), ("King", "Clubs"),
            ("Queen", "Clubs"), ("10", "Clubs"), ("8", "Clubs"), ("6", "Clubs"),
        ])
    ]
    hdec_eye = solve_hand(st_eye7)
    assert not (hdec_eye.action == "play" and hdec_eye.hand_name == "High Card"), (
        f"On The Eye H=3 D=2 with non-lethal High Card, MUST discard instead of burning guaranteed High Card finisher! Got {hdec_eye}"
    )

    # 5. [080834] The Tooth with Ancient Joker + Ramen at H=2 D=4 holding High Card (1.8k/55k) MUST discard for Flush!
    st_t6 = _base_state(deck="b_yellow", ante=6, money=57)
    st_t6.stake = 3
    st_t6.state_name = "SELECTING_HAND"
    st_t6.hands_left = 2
    st_t6.discards_left = 4
    st_t6.chips = 16129
    st_t6.blind = BlindInfo(key="bl_tooth", name="The Tooth", chips_needed=72000, boss=True, disabled=False)
    st_t6.targets = {"ancient_suit": "Diamonds"}
    st_t6.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=18, visible=True)
    st_t6.jokers = [
        JokerCard(index=1, key="j_even_steven", name="Even Steven", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.95}),
        JokerCard(index=4, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=5, key="j_scary_face", name="Scary Face", rarity=1, sell_cost=2),
    ]
    st_t6.hand = [
        _card(1, "Ace", "Diamonds"),
        _card(2, "9", "Diamonds"),
        _card(3, "6", "Diamonds"),
        _card(4, "King", "Hearts"),
        _card(5, "Jack", "Clubs"),
        _card(6, "7", "Hearts"),
        _card(7, "4", "Spades"),
        _card(8, "3", "Spades"),
    ]
    st_t6.remaining_deck = [
        _card(i + 1, r, s)
        for i, (r, s) in enumerate([
            ("King", "Diamonds"), ("Queen", "Diamonds"), ("10", "Diamonds"), ("5", "Diamonds"),
            ("3", "Diamonds"), ("2", "Diamonds"), ("Queen", "Spades"), ("8", "Clubs"),
            ("5", "Hearts"), ("2", "Clubs"),
        ])
    ]
    hdec_t6 = solve_hand(st_t6)
    assert hdec_t6.action == "discard", (
        f"The Tooth with Ancient Joker + Ramen holding High Card at H=2 D=4 must discard to hit 1-shot Flush! Got {hdec_t6}"
    )


def test_green_stake_g20_root_cause_fixes() -> None:
    """Verify G20 fixes from G19 + pooled 400-game forensic audit (Mr. Bones 25% win, VOI phantom victim/broke reroll, Stencil sells, Ticket/Econ protection, Amber Acorn interval filter)."""
    import copy
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.joker_order import filter_acorn_assignments_after_play
    from balatro_ai.solver.shop_solver import solve_shop

    # 1. [095941] Ante 8 Violet Vessel (600k) with live j_mr_bones MUST play guaranteed >= 150k winning hand instead of discarding chasing 600k!
    st_mb = _base_state(deck="b_yellow", ante=8, money=2)
    st_mb.stake = 3
    st_mb.state_name = "SELECTING_HAND"
    st_mb.hands_left = 4
    st_mb.discards_left = 2
    st_mb.chips = 90000
    st_mb.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=600000, boss=True, disabled=False)
    st_mb.hands["Full House"] = HandInfo(name="Full House", level=4, chips=115, mult=10, l_chips=25, l_mult=2, played=12, visible=True)
    st_mb.hands["Full House"].played_this_round = 1
    st_mb.jokers = [
        JokerCard(index=1, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_fibonacci", name="Fibonacci", rarity=2, sell_cost=4),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_mr_bones", name="Mr. Bones", rarity=2, sell_cost=2),
    ]
    st_mb.hand = [
        _card(1, "5", "Spades"), _card(2, "5", "Hearts"), _card(3, "5", "Clubs"),
        _card(4, "3", "Diamonds"), _card(5, "3", "Spades"),
        _card(6, "King", "Hearts"), _card(7, "9", "Clubs"), _card(8, "6", "Diamonds"),
    ]
    st_mb.remaining_deck = st_mb.full_deck[8:]
    dec_mb = solve_hand(st_mb)
    assert dec_mb.action == "play" and "mr_bones" in dec_mb.reason, f"Violet Vessel + Mr. Bones at 90k/600k with 150k+ Full House MUST take mr_bones_win! Got {dec_mb}"

    # 2. [100035] Owning Perkeo ($10 sell) with $6 cash and $5 Ice Cream on shelf MUST NOT reroll $6 -> $0!
    st_pk = _base_state(deck="b_yellow", ante=4, money=6)
    st_pk.stake = 3
    st_pk.state_name = "SHOP"
    st_pk.reroll_cost = 6
    st_pk.blind_on_deck = "Big"
    st_pk.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_pillar", "name": "The Pillar", "state": "Upcoming", "chips_needed": 16000},
    }
    st_pk.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Two Pair"}),
        JokerCard(index=3, key="j_perkeo", name="Perkeo", rarity=4, sell_cost=10),
        JokerCard(index=4, key="j_mad", name="Mad Joker", rarity=1, sell_cost=2, ability={"t_mult": 10, "type": "Two Pair"}),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
    ]
    st_pk.shop_jokers = [
        ShopItem(index=1, sort_id=991, key="j_ice_cream", set="Joker", name="Ice Cream", cost=5, rarity=1, ability={"extra": {"chips": 100, "chip_mod": 5}}),
    ]
    dec_pk = solve_shop(st_pk)
    assert dec_pk.action != "reroll", f"Must NEVER pay $6 to reroll down to $0 past Ice Cream using phantom Perkeo refund! Got {dec_pk}"

    # 3. [100738 / 095612] Owning Joker Stencil MUST NEVER standalone-sell Triboulet or Campfire!
    st_st = _base_state(deck="b_yellow", ante=7, money=17)
    st_st.stake = 3
    st_st.state_name = "SHOP"
    st_st.reroll_cost = 20
    st_st.blind_on_deck = "Small"
    st_st.hands["High Card"] = HandInfo(name="High Card", level=8, chips=75, mult=8, l_chips=10, l_mult=1, played=27, visible=True)
    st_st.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 60000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 240000},
    }
    st_st.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", edition="negative", rarity=1, sell_cost=4),
        JokerCard(index=2, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"mult": 15}),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=4, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4, ability={"x_mult": 2}),
        JokerCard(index=5, key="j_triboulet", name="Triboulet", rarity=4, sell_cost=10, ability={"extra": 2}),
    ]
    st_st.shop_jokers = []
    dec_st = solve_shop(st_st)
    assert not (dec_st.action == "sell_joker" and dec_st.index == 5), f"Stencil MUST NEVER standalone-sell Triboulet! Got {dec_st}"

    # 4. [095547] Ante 6 Boss shop MUST NOT swap Supernova for Golden Ticket!
    st_gt = _base_state(deck="b_yellow", ante=6, money=16)
    st_gt.stake = 3
    st_gt.state_name = "SHOP"
    st_gt.reroll_cost = 20
    st_gt.blind_on_deck = "Boss"
    st_gt.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=28, visible=True)
    st_gt.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Select", "chips_needed": 72000},
    }
    st_gt.jokers = [
        JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_splash", name="Splash", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_glass", name="Glass Joker", rarity=2, sell_cost=3, ability={"x_mult": 1.75}),
    ]
    for ci in range(4):
        st_gt.full_deck[ci].enhancement = "m_gold"
    st_gt.shop_jokers = [
        ShopItem(index=1, sort_id=992, key="j_ticket", set="Joker", name="Golden Ticket", cost=5, rarity=1),
    ]
    dec_gt = solve_shop(st_gt)
    assert dec_gt.action != "sell_joker", f"Ante 6 Boss shop MUST NOT swap Supernova for Golden Ticket! Got {dec_gt}"

    # 5. [101501] Ante 4 safe build MUST NOT swap Mail-In Rebate for flat Sly Joker!
    st_ec = _base_state(deck="b_yellow", ante=4, money=24)
    st_ec.stake = 3
    st_ec.state_name = "SHOP"
    st_ec.reroll_cost = 20
    st_ec.blind_on_deck = "Small"
    st_ec.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=14, visible=True)
    st_ec.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_ec.jokers = [
        JokerCard(index=1, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120}}),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_ec.shop_jokers = [
        ShopItem(index=1, sort_id=993, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1, ability={"t_chips": 50, "type": "Pair"}),
    ]
    dec_ec = solve_shop(st_ec)
    assert not (dec_ec.action == "sell_joker" and dec_ec.index == 1), f"Ante 4 safe build MUST NOT dump Mail-In Rebate for Sly Joker! Got {dec_ec}"

    # 6. [101726] Amber Acorn filter MUST narrow assignments using interval containment even with a Lucky card!
    st_ac = _base_state(deck="b_yellow", ante=8, money=10)
    st_ac.stake = 3
    st_ac.state_name = "SELECTING_HAND"
    st_ac.chips = 0
    j_bs = JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5, hidden=True)
    j_rm = JokerCard(index=2, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 2.0}, hidden=True)
    j_ah = JokerCard(index=3, key="j_arrowhead", name="Arrowhead", rarity=2, sell_cost=3, hidden=True)
    st_ac.jokers = [j_bs, j_rm, j_ah]
    st_ac.hand = [
        _card(1, "King", "Hearts", enhancement="m_lucky"),
        _card(2, "9", "Clubs"),
    ]
    a_good = (copy.copy(j_rm), copy.copy(j_bs), copy.copy(j_ah))   # Ramen leftmost -> Brainstorm copies 2x -> 4x!
    a_bad = (copy.copy(j_ah), copy.copy(j_bs), copy.copy(j_rm))    # Arrowhead leftmost -> Brainstorm copies Arrowhead (0 on Hearts) -> only 2x!
    st_ac_after = copy.copy(st_ac)
    # With 1 King of Hearts (m_lucky): High Card Lv1 (5+10=15 chips, 1 mult). If Lucky misses: a_bad = 15*2 = 30, a_good = 15*4 = 60.
    st_ac_after.chips = 30
    kept = filter_acorn_assignments_after_play(st_ac, [1], None, st_ac_after, [a_good, a_bad])
    assert len(kept) == 1 and kept[0][0].key == "j_arrowhead", f"Amber Acorn interval filter must eliminate a_good even with Lucky card! Kept={kept}"


def test_green_stake_g29_root_cause_fixes() -> None:
    """G29 live80 forensic regressions:
    1. [G28-10] The House + Burglar (D=0) + scaled Ride the Bus: play 1 hidden card, NOT 5 hidden cards!
    2. [G28-19] The Tooth at $0 cash + Triboulet+Brainstorm with non-face hand: dump 5 trash cards to dig for K/Q!
    3. [G28-07] _best_eye_cycle_play on The Eye holding 4-Heart flush in 8-card hand keeps ALL 4 Hearts and dumps 4 non-Hearts!
    4. [G28-09] Green Stake Ante 2 with 4 hands & Campfire MUST skip v_hieroglyph (-1 hand forever)!
    5. [G28-09] Photograph + $30 cash MUST NOT reroll past Sock and Buskin!
    6. [G28-04/14] Must NOT sell Vampire ($24) for Blue Joker or Glass Joker (1 Glass) for Splash when non-core fillers exist!
    7. [G28-03] Must NOT buy Mr. Bones into 5th open Stencil slot on A8 Small Blind (halves Stencil 2x->1x)!
    8. [G28-06] 2-pick Mega Arcana Pack with The Soul at 5/5 jokers MUST sell non-xMult filler for Legendary!
    """
    from balatro_ai.solver.hand_solver import _best_eye_cycle_play

    # 1. [G28-10] The House + Burglar (D=0, H=7) + Ride the Bus (+25 Mult): never play 5 hidden cards!
    st_rtb_h = _base_state(deck="b_yellow", ante=5, money=30)
    st_rtb_h.stake = 3
    st_rtb_h.round = 15
    st_rtb_h.hands_left = 7
    st_rtb_h.discards_left = 0
    st_rtb_h.blind = BlindInfo(name="The House", key="bl_house", chips_needed=40000, boss=True, disabled=False, debuff={})
    st_rtb_h.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=21, visible=True)
    st_rtb_h.jokers = [
        JokerCard(index=1, key="j_runner", name="Runner", rarity=1, sell_cost=2, ability={"extra": {"chips": 75}}),
        JokerCard(index=2, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=2, ability={"mult": 25}),
        JokerCard(index=4, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 2.0}),
        JokerCard(index=5, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
    ]
    st_rtb_h.hand = [
        PlayingCard(index=i, rank="", rank_id=0, suit="", base_chips=0, hidden=True)
        for i in range(1, 9)
    ]
    hdec_rtb = solve_hand(st_rtb_h)
    assert hdec_rtb.action == "play" and len(hdec_rtb.card_indices) <= 2, (
        f"The House + Burglar + Ride the Bus (+25 Mult) MUST play 1-2 hidden cards to preserve Ride the Bus, NOT {len(hdec_rtb.card_indices)}! Got {hdec_rtb}"
    )

    # 2. [G28-19] The Tooth at $0 cash + Triboulet+Brainstorm with no K/Q in hand MUST dump 5 cards to dig for K/Q!
    st_tooth0 = _base_state(deck="b_yellow", ante=6, money=0)
    st_tooth0.stake = 3
    st_tooth0.round = 18
    st_tooth0.hands_left = 2
    st_tooth0.discards_left = 0
    st_tooth0.chips = 40639
    st_tooth0.blind = BlindInfo(name="The Tooth", key="bl_tooth", chips_needed=72000, boss=True, disabled=False, debuff={})
    st_tooth0.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=19, visible=True)
    st_tooth0.jokers = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_triboulet", name="Triboulet", rarity=4, sell_cost=10, ability={"extra": 2}),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_gluttenous_joker", name="Gluttonous Joker", rarity=1, sell_cost=2),
    ]
    st_tooth0.hand = [
        _card(1, "Jack", "Hearts"), _card(2, "9", "Hearts"), _card(3, "9", "Diamonds"),
        _card(4, "7", "Clubs"), _card(5, "6", "Spades"), _card(6, "4", "Spades"),
        _card(7, "4", "Clubs"), _card(8, "2", "Hearts"),
    ]
    hdec_tooth0 = solve_hand(st_tooth0)
    assert hdec_tooth0.action == "play" and len(hdec_tooth0.card_indices) == 5, (
        f"The Tooth at $0 cash with Triboulet+Brainstorm and 0 K/Q MUST dump 5 cards to dig for K/Q! Got {hdec_tooth0}"
    )

    # 3. [G28-07] _best_eye_cycle_play holding 4 Hearts in 8-card hand keeps ALL 4 Hearts and dumps the 4 non-Hearts!
    st_eye4 = _base_state(deck="b_yellow", ante=6, money=25)
    st_eye4.stake = 3
    st_eye4.blind = BlindInfo(name="The Eye", key="bl_eye", chips_needed=72000, boss=True, disabled=False, debuff={})
    st_eye4.hands["Pair"].played_this_round = 1
    st_eye4.hands["Two Pair"].played_this_round = 1
    st_eye4.hands["High Card"].played_this_round = 1
    st_eye4.hand = [
        _card(1, "Ace", "Hearts"), _card(2, "9", "Hearts"), _card(3, "6", "Hearts"), _card(4, "2", "Hearts"),
        _card(5, "King", "Spades"), _card(6, "10", "Clubs"), _card(7, "7", "Diamonds"), _card(8, "3", "Spades"),
    ]
    eye_cyc_idxs = _best_eye_cycle_play(st_eye4)
    assert eye_cyc_idxs is not None and set(eye_cyc_idxs) == {5, 6, 7, 8}, (
        f"_best_eye_cycle_play MUST preserve all 4 Hearts for unplayed Flush and dump {{5,6,7,8}}! Got {eye_cyc_idxs}"
    )

    # 4. [G28-09] Green Stake Ante 2 with 4 hands & Campfire MUST NOT buy v_hieroglyph!
    st_hiero = _base_state(deck="b_yellow", ante=2, money=22)
    st_hiero.stake = 3
    st_hiero.round = 3
    st_hiero.state_name = "SHOP"
    st_hiero.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_window", "name": "The Window", "state": "Upcoming", "chips_needed": 1800},
    }
    st_hiero.jokers = [
        JokerCard(index=1, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_popcorn", name="Popcorn", rarity=1, sell_cost=2, ability={"mult": 16}),
        JokerCard(index=3, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.0}),
    ]
    st_hiero.shop_vouchers = [ShopItem(index=1, sort_id=9901, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10)]
    dec_hiero = solve_shop(st_hiero)
    assert not (dec_hiero.action == "buy_voucher"), (
        f"Green Stake Ante 2 with 4 hands & Campfire MUST NOT buy v_hieroglyph (-1 hand forever)! Got {dec_hiero}"
    )

    # 5. [G28-09] Photograph + $30 cash MUST NOT reroll past Sock and Buskin!
    st_sock = _base_state(deck="b_yellow", ante=4, money=30)
    st_sock.stake = 3
    st_sock.round = 13
    st_sock.state_name = "SHOP"
    st_sock.reroll_cost = 3
    st_sock.vouchers = ["v_reroll_surplus"]
    st_sock.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=12, visible=True)
    st_sock.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_flint", "name": "The Flint", "state": "Upcoming", "chips_needed": 16000},
    }
    st_sock.jokers = [
        JokerCard(index=1, key="j_walkie_talkie", name="Walkie Talkie", rarity=1, sell_cost=3, edition="foil"),
        JokerCard(index=2, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=3, edition="holo", ability={"mult": 20}),
        JokerCard(index=4, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.0}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_sock.shop_jokers = [
        ShopItem(index=1, sort_id=9902, key="j_sock_and_buskin", set="Joker", name="Sock and Buskin", cost=6, rarity=2),
    ]
    dec_sock = solve_shop(st_sock)
    assert dec_sock.action == "sell_joker" and dec_sock.buy_after_sell_key == "j_sock_and_buskin", (
        f"Photograph + $30 cash MUST buy Sock and Buskin instead of rerolling past it! Got {dec_sock}"
    )

    # 6. [G28-04 & G28-14] Must NOT sell Vampire ($24) for Blue Joker OR Glass Joker (1 Glass) for Splash!
    st_vamp = _base_state(deck="b_yellow", ante=4, money=24)
    st_vamp.stake = 3
    st_vamp.round = 11
    st_vamp.state_name = "SHOP"
    st_vamp.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=14, visible=True)
    st_vamp.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Select", "chips_needed": 16000},
    }
    st_vamp.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.0}),
        JokerCard(index=5, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"mult": 15}),
    ]
    st_vamp.shop_jokers = [
        ShopItem(index=1, sort_id=9903, key="j_blue_joker", set="Joker", name="Blue Joker", cost=5, rarity=1),
    ]
    dec_vamp = solve_shop(st_vamp)
    assert not (dec_vamp.action == "sell_joker" and dec_vamp.index == 4), (
        f"Must NOT sell sole scaling Vampire ($24) for flat Blue Joker when Banner/Shoot the Moon exist! Got {dec_vamp}"
    )

    st_glass = _base_state(deck="b_yellow", ante=5, money=25)
    st_glass.stake = 3
    st_glass.round = 13
    st_glass.state_name = "SHOP"
    st_glass.full_deck[0].enhancement = "m_glass"
    st_glass.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_fish", "name": "The Fish", "state": "Upcoming", "chips_needed": 40000},
    }
    st_glass.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_scary_face", name="Scary Face", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_glass", name="Glass Joker", rarity=2, sell_cost=3, ability={"x_mult": 1.0}),
    ]
    st_glass.shop_jokers = [
        ShopItem(index=1, sort_id=9904, key="j_splash", set="Joker", name="Splash", cost=3, rarity=1),
    ]
    dec_glass = solve_shop(st_glass)
    assert not (dec_glass.action == "sell_joker" and dec_glass.index == 5), (
        f"Must NOT sell Glass Joker (with Glass card in deck) for Splash! Got {dec_glass}"
    )

    # 7. [G28-03] A8 Small Blind with 4/5 Stencil (2x) MUST NOT buy Mr. Bones into 5th open slot (halves Stencil!)
    st_st_mb = _base_state(deck="b_yellow", ante=8, money=19)
    st_st_mb.stake = 3
    st_st_mb.round = 21
    st_st_mb.state_name = "SHOP"
    st_st_mb.joker_slots = 5
    st_st_mb.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=24, visible=True)
    st_st_mb.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 100000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Upcoming", "chips_needed": 200000},
    }
    st_st_mb.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=3, edition="foil", ability={"mult": 20}),
        JokerCard(index=3, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
    ]
    st_st_mb.shop_jokers = [
        ShopItem(index=1, sort_id=9905, key="j_mr_bones", set="Joker", name="Mr. Bones", cost=5, rarity=2),
    ]
    dec_st_mb = solve_shop(st_st_mb)
    assert not (dec_st_mb.action == "buy_joker" and dec_st_mb.index == 1), (
        f"A8 Small Blind with 4/5 Stencil MUST NOT buy Mr. Bones into 5th open slot (cuts Stencil 2x->1x)! Got {dec_st_mb}"
    )

    # 8. [G28-06] 2-pick Mega Arcana Pack with The Soul at 5/5 jokers MUST sell filler for Legendary!
    st_soul = _base_state(deck="b_yellow", ante=5, money=42)
    st_soul.stake = 3
    st_soul.round = 12
    st_soul.state_name = "SMODS_BOOSTER_OPENED"
    st_soul.pack_choices_left = 2
    st_soul.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=14, visible=True)
    st_soul.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 20000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 80000},
    }
    st_soul.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 56}}),
        JokerCard(index=2, key="j_misprint", name="Misprint", rarity=1, sell_cost=3, edition="holo"),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
        JokerCard(index=5, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
    ]
    st_soul.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Hearts"), _card(3, "Queen", "Clubs"),
        _card(4, "Jack", "Diamonds"), _card(5, "9", "Spades"), _card(6, "7", "Hearts"),
    ]
    st_soul.pack_cards = [
        {"index": 1, "key": "c_justice", "set": "Tarot", "name": "Justice", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
        {"index": 2, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
        {"index": 3, "key": "c_soul", "set": "Spectral", "name": "The Soul", "can_select": True},
        {"index": 4, "key": "c_devil", "set": "Tarot", "name": "The Devil", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
    ]
    pdec_soul = solve_pack(st_soul)
    assert pdec_soul.action == "sell_joker", (
        f"2-pick Mega Arcana Pack with The Soul at 5/5 jokers MUST sell a non-xMult filler to take The Soul! Got {pdec_soul}"
    )


def test_hand_solver_phase1_to_3_regressions() -> None:
    """Phase 1-3 hand_solver regressions:
    1. Bloodstone binomial rollout (exact per-trigger CRN sampling, not 2-point Bernoulli collapse)
    2. Cerulean Bell 5-card discard preservation
    3. best_rank_key[1] immutable snapshot (weak partial discard doesn't lock out 4-card Flush dig)
    """
    from balatro_ai.solver.hand_solver import (
        _build_crn_shuffles,
        _candidate_discards,
        _rollout_remaining_blind,
    )

    # 1. Bloodstone binomial rollout: 5 Hearts Flush (base 72c, 4m) vs 600 target needs >=2/5 hits (~81.25%, not 50% collapse)
    st_bs = base_state(deck="b_yellow", ante=3, money=10, stake=3)
    st_bs.hands_left = 1
    st_bs.discards_left = 0
    st_bs.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=600)
    st_bs.jokers = [make_joker("j_bloodstone", index=1)]
    st_bs.hand = [
        _card(1, "Ace", "Hearts"), _card(2, "King", "Hearts"), _card(3, "9", "Hearts"),
        _card(4, "5", "Hearts"), _card(5, "2", "Hearts"),
        _card(6, "7", "Clubs"), _card(7, "4", "Diamonds"), _card(8, "3", "Spades"),
    ]
    shuffles_bs = _build_crn_shuffles(st_bs, 32, seed_override="BLOOD_BINOM")
    bs_play_cards = st_bs.hand[:5]
    bs_res = score_hand(st_bs, bs_play_cards, st_bs.hand[5:])
    _, clear_bs, _, _, _ = _rollout_remaining_blind(
        st_bs, "play", ((0, 1, 2, 3, 4), bs_play_cards, [1], bs_res), None, shuffles_bs, "Flush", st_bs.jokers
    )
    assert 0.65 < clear_bs < 0.96, f"Bloodstone binomial rollout should give ~81% clear, got {clear_bs:.3f}"

    # 2. Cerulean Bell 5-card discard preservation
    st_cb = base_state(deck="b_yellow", ante=8, money=10, stake=3)
    st_cb.hands_left = 1
    st_cb.discards_left = 1
    st_cb.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=50000, boss=True)
    st_cb.hand = [
        make_card("2", "Clubs", index=1, forced_selection=True),
        _card(2, "3", "Diamonds"), _card(3, "4", "Hearts"), _card(4, "6", "Clubs"),
        _card(5, "7", "Diamonds"), _card(6, "8", "Hearts"), _card(7, "9", "Clubs"), _card(8, "Jack", "Diamonds"),
    ]
    cands_cb = _candidate_discards(st_cb, st_cb.hand)
    assert any(len(c) == 5 for c in cands_cb), f"Cerulean Bell must preserve 5-card discard candidates! Got {cands_cb}"

    # 3. best_rank_key[1] immutable snapshot: weak partial discard must not prevent 4/5-card Flush dig
    st_snap = base_state(deck="b_yellow", ante=3, money=10, stake=3)
    st_snap.hands_left = 1
    st_snap.discards_left = 1
    st_snap.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=1500)
    st_snap.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=10, visible=True)
    st_snap.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Spades"), _card(3, "Queen", "Spades"), _card(4, "10", "Spades"),
        _card(5, "2", "Hearts"), _card(6, "3", "Diamonds"), _card(7, "4", "Clubs"), _card(8, "5", "Hearts"),
    ]
    snap_ids = {(c.rank, c.suit) for c in st_snap.hand}
    st_snap.remaining_deck = [c for c in st_snap.full_deck if (c.rank, c.suit) not in snap_ids]
    dec_snap = solve_hand(st_snap)
    assert dec_snap.action == "discard" and set(dec_snap.card_indices) == {5, 6, 7, 8}, (
        f"Must dig all 4 off-suit cards for guaranteed Flush instead of locking out on partial discard! Got {dec_snap}"
    )


def test_hand_solver_fish_100_clear_play_beats_discard() -> None:
    """Gate 2 regression: bl_fish with H=2, D=1, 8 hidden cards and 100%-clear play must never lose to <78% discard."""
    st_fish = base_state(deck="b_yellow", ante=5, money=10, stake=3)
    st_fish.hands_left = 2
    st_fish.discards_left = 1
    st_fish.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=16500, boss=True)
    st_fish.jokers = [
        make_joker("j_stuntman", index=1),
        make_joker("j_half", index=2),
        make_joker("j_green_joker", index=3, ability={"mult": 10}),
        make_joker("j_banner", index=4),
    ]
    st_fish.hand = [PlayingCard(index=i, sort_id=i, hidden=True) for i in range(1, 9)]
    dec = solve_hand(st_fish)
    assert dec.action == "play", (
        f"100%-clear play on The Fish (H=2, D=1, 8 hidden) must beat discard! Got {dec}"
    )


def test_g34_ox_lethal_flush_and_triboulet_copier_priority() -> None:
    """G34 regressions:
    1. [Loss #26] _fast_best_play_on_sim_hand on The Ox ($38 cash) MUST play lethal Flush over non-lethal High Card/Pair!
    2. [Loss #4] solve_hand with [Card Sharp, Triboulet, Photograph, Brainstorm] playing Pair of Queens puts Triboulet in slot 0!
    """
    from balatro_ai.solver.hand_candidates import _fast_best_play_on_sim_hand

    # 1. The Ox lethal Flush must NEVER get Tier-1 ranked below Tier-2 non-lethal trash!
    st_ox = base_state(deck="b_yellow", ante=7, money=38, stake=3)
    st_ox.hands_left = 1
    st_ox.discards_left = 0
    st_ox.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=120000, boss=True)
    st_ox.targets = {"most_played_poker_hand": "Flush", "ancient_suit": "Hearts"}
    st_ox.hands["Flush"] = HandInfo(name="Flush", level=8, chips=140, mult=18, l_chips=15, l_mult=2, played=25, visible=True)
    st_ox.jokers = [
        make_joker("j_blueprint", index=1),
        make_joker("j_ancient", index=2),
        make_joker("j_ramen", index=3, ability={"x_mult": 2.0}),
        make_joker("j_hanging_chad", index=4),
    ]
    st_ox.hand = [
        _card(1, "Ace", "Hearts"), _card(2, "King", "Hearts"), _card(3, "Queen", "Hearts"),
        _card(4, "Jack", "Hearts"), _card(5, "9", "Hearts"),
        _card(6, "4", "Clubs"), _card(7, "3", "Spades"), _card(8, "2", "Diamonds"),
    ]
    p_cards, _, p_res = _fast_best_play_on_sim_hand(st_ox, st_ox.hand, st_ox.jokers, 120000.0, "Flush")
    assert p_res.hand_name == "Flush" and p_res.min_score >= 120000, (
        f"The Ox rollout play selector MUST play lethal 1.5M Heart Flush instead of dying to save $38! Got {p_res.hand_name} ({p_res.expected_score})"
    )

    # 2. Triboulet (4.0x on Pair of Queens) beats Card Sharp (3.0x) for Brainstorm slot-0!
    st_tr = base_state(deck="b_yellow", ante=8, money=20, stake=3)
    st_tr.hands_left = 3
    st_tr.discards_left = 0
    st_tr.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=600000, boss=True)
    st_tr.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=30, played_this_round=1, visible=True)
    st_tr.jokers = [
        make_joker("j_card_sharp", index=1, ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_triboulet", index=2, ability={"extra": 2}),
        make_joker("j_photograph", index=3),
        make_joker("j_brainstorm", index=4),
    ]
    st_tr.hand = [
        _card(1, "Queen", "Spades"), _card(2, "Queen", "Hearts"),
        _card(3, "8", "Clubs"), _card(4, "6", "Diamonds"), _card(5, "3", "Spades"),
    ]
    dec_tr = solve_hand(st_tr)
    assert dec_tr.action == "play" and dec_tr.joker_order is not None and dec_tr.joker_order[0] == 2, (
        f"Brainstorm MUST copy Triboulet (index 2, 4.0x) over Card Sharp (index 1, 3.0x) on Pair of Queens! Got {dec_tr}"
    )


def test_g36_fish_zero_discard_cycle_and_stacked_rank_kicker_retention() -> None:
    # 1. [G35 Loss #13] The Fish with Burglar (D=0, H=6), Pair Lv8 + Duo + Seeing Double + Ramen,
    #    7 unpaired face-up singletons + 1 face-down card MUST cycle >=4 cards instead of playing 1-card ['??']!
    st_f13 = base_state(deck="b_yellow", ante=7, money=29, stake=3)
    st_f13.hands_left = 6
    st_f13.discards_left = 0
    st_f13.chips = 305
    st_f13.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=120000, boss=True)
    st_f13.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=39, visible=True)
    st_f13.jokers = [
        make_joker("j_burglar", index=1),
        make_joker("j_supernova", index=2),
        make_joker("j_duo", index=3, ability={"Xmult": 2.0, "type": "Pair"}),
        make_joker("j_seeing_double", index=4),
        make_joker("j_ramen", index=5, ability={"x_mult": 1.96}),
    ]
    st_f13.hand = [
        PlayingCard(index=1, hidden=True),
        _card(2, "Queen", "Hearts"), _card(3, "Jack", "Clubs"), _card(4, "10", "Spades"),
        _card(5, "8", "Diamonds"), _card(6, "6", "Hearts"), _card(7, "4", "Clubs"), _card(8, "2", "Spades"),
    ]
    dec_f13 = solve_hand(st_f13)
    assert dec_f13.action == "play" and len(dec_f13.card_indices) >= 4, (
        f"The Fish with D=0 and 0 visible Pairs MUST cycle >=4 cards instead of 1-card ['??'] loop! Got {dec_f13}"
    )

    # 2. [G35 Loss #6] Pair play with Half Joker + Hanging Chad + Blueprint MUST NOT dump an enhanced
    #    stacked-rank 4S (m_bonus, 6 copies of 4s in deck) as an unscored 3rd-card kicker!
    st_h6 = base_state(deck="b_yellow", ante=7, money=6, stake=3)
    st_h6.hands_left = 4
    st_h6.discards_left = 0
    st_h6.blind = BlindInfo(key="bl_house", name="The House", chips_needed=120000, boss=True)
    st_h6.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=21, visible=True)
    st_h6.jokers = [
        make_joker("j_hanging_chad", index=1),
        make_joker("j_blue_joker", index=2),
        make_joker("j_banner", index=3),
        make_joker("j_blueprint", index=4),
        make_joker("j_half", index=5, ability={"mult": 20}),
    ]
    st_h6.full_deck.extend([
        _card(60, "4", "Hearts", enhancement="m_bonus"),
        _card(61, "4", "Clubs", enhancement="m_glass"),
    ])
    st_h6.hand = [
        _card(1, "Ace", "Hearts"), _card(2, "Ace", "Diamonds"),
        _card(3, "4", "Spades", enhancement="m_bonus"),
        _card(4, "King", "Spades"), _card(5, "10", "Clubs"), _card(6, "7", "Diamonds"),
    ]
    dec_h6 = solve_hand(st_h6)
    assert dec_h6.action == "play" and 3 not in dec_h6.card_indices, (
        f"Must NOT dump enhanced stacked-rank 4S (index 3) as unscored kicker on Pair of Aces! Got {dec_h6}"
    )


def test_g37_last_hand_preserves_trips_and_pair_and_yorick_five_card_farm() -> None:
    from balatro_ai.solver.hand_candidates import _candidate_discards

    # 1. [G36 Loss #23 / #5] On The Needle (hands_left == 1) with Pair Lv4 + Flush Lv2 + Blackboard,
    #    holding Three of a Kind 7s MUST NEVER generate a discard candidate throwing away ['7S', '7H', '7D']!
    st_nd = base_state(deck="b_yellow", ante=5, money=11, stake=3)
    st_nd.hands_left = 1
    st_nd.discards_left = 3
    st_nd.chips = 0
    st_nd.blind = BlindInfo(key="bl_needle", name="The Needle", chips_needed=20000, boss=True)
    st_nd.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
    st_nd.hands["Flush"] = HandInfo(name="Flush", level=2, chips=55, mult=6, l_chips=15, l_mult=2, played=5, visible=True)
    st_nd.jokers = [
        make_joker("j_oops", index=1, edition="foil"),
        make_joker("j_blue_joker", index=2),
        make_joker("j_mystic_summit", index=3, ability={"mult": 15}),
        make_joker("j_blackboard", index=4),
        make_joker("j_supernova", index=5),
    ]
    st_nd.hand = [
        _card(1, "7", "Spades"), _card(2, "7", "Hearts"), _card(3, "7", "Diamonds"),
        _card(4, "King", "Spades"), _card(5, "Queen", "Hearts"), _card(6, "Jack", "Hearts"),
        _card(7, "10", "Clubs"), _card(8, "8", "Diamonds"),
    ]
    cands_nd = _candidate_discards(st_nd, primary_hand="Pair")
    assert not any({0, 1, 2}.issubset(set(dc)) for dc in cands_nd), (
        f"Must NEVER discard made Three of a Kind 7s (0,1,2) on hands_left == 1! Got {cands_nd}"
    )

    # 2. [G36 Loss #19] Yorick pre-lethal discard MUST pack a full 5 non-lethal-hand cards even when stacked-rank _keep_value > 3.5!
    st_yr = base_state(deck="b_yellow", ante=5, money=3, stake=3)
    st_yr.hands_left = 1
    st_yr.discards_left = 3
    st_yr.chips = 25389
    st_yr.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=30000, boss=False)
    st_yr.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=15, visible=True)
    st_yr.jokers = [
        make_joker("j_swashbuckler", index=1, ability={"mult": 18}),
        make_joker("j_abstract", index=2),
        make_joker("j_half", index=3, ability={"mult": 20}),
        make_joker("j_yorick", index=4, ability={"x_mult": 1.0, "yorick_discards": 10}),
    ]
    st_yr.full_deck.extend([_card(70, "8", "Clubs", enhancement="m_bonus"), _card(71, "8", "Diamonds", enhancement="m_bonus")])
    st_yr.hand = [
        _card(1, "Ace", "Hearts"), _card(2, "Ace", "Clubs"),
        _card(3, "8", "Spades"), _card(4, "7", "Diamonds"), _card(5, "6", "Spades"),
        _card(6, "10", "Hearts"), _card(7, "King", "Clubs"), _card(8, "2", "Hearts"),
    ]
    dec_yr = solve_hand(st_yr)
    assert dec_yr.action == "discard" and len(dec_yr.card_indices) == 5, (
        f"Yorick pre-lethal discard MUST farm a full 5 cards per discard! Got {dec_yr}"
    )


def test_g39_ramen_photochad_discards_instead_of_sub_8pct_waste_play() -> None:
    # [G38 Loss #23] On H=2 D=1 needing 22,806 chips with PhotoChad + Ramen (1.47x) + Ancient (Hearts),
    # holding zero face cards and zero Hearts (best play = Pair of 7s for ~387 chips < 2% of target!)
    # MUST use D=1 to discard 5 dead cards and draw a winning face/Heart hand instead of burning H=2 -> H=1!
    st_rm = base_state(deck="b_yellow", ante=6, money=52, stake=3)
    st_rm.hands_left = 2
    st_rm.discards_left = 1
    st_rm.chips = 13194
    st_rm.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=36000, boss=False)
    st_rm.targets["ancient_suit"] = "Hearts"
    st_rm.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=16, visible=True)
    st_rm.hands["Flush"] = HandInfo(name="Flush", level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=10, visible=True)
    st_rm.jokers = [
        make_joker("j_hanging_chad", index=1, ability={"extra": 2}),
        make_joker("j_baseball", index=2, ability={"extra": 1.5}),
        make_joker("j_ramen", index=3, ability={"x_mult": 1.47, "extra": 0.01}),
        make_joker("j_photograph", index=4, ability={"extra": 2}),
        make_joker("j_ancient", index=5, ability={"extra": 1.5}),
    ]
    st_rm.jokers[2].rarity = 2
    st_rm.hand = [
        _card(1, "7", "Spades"), _card(2, "7", "Clubs"),
        _card(3, "2", "Spades"), _card(4, "4", "Diamonds"),
        _card(5, "5", "Clubs"), _card(6, "8", "Spades"),
        _card(7, "9", "Diamonds"), _card(8, "10", "Clubs"),
    ]
    st_rm.remaining_deck = [
        c for c in st_rm.full_deck
        if not any(c.rank == hc.rank and c.suit == hc.suit for hc in st_rm.hand)
    ]
    dec_rm = solve_hand(st_rm)
    assert dec_rm.action == "discard", (
        f"On H=2 D=1 with <2% trash Pair of 7s (~387/22,806) and healthy 1.47x Ramen, MUST discard to draw Faces/Hearts! Got {dec_rm}"
    )


def test_g40_the_mark_pigeonhole_four_hidden_faces_play() -> None:
    # [G39 Loss #3] On The Mark (H=3, D=0, 0/120000), 4 face-down '??' cards are 100% guaranteed to be {J, Q, K}^4
    # (100% Pigeonhole Face Pair+ triggering PhotoChad + Sock = 32x!), whereas playing 1 '??' + 4 mismatched visible numbers is guaranteed High Card!
    st_mk = base_state(deck="b_yellow", ante=7, money=10, stake=3)
    st_mk.hands_left = 3
    st_mk.discards_left = 0
    st_mk.chips = 0
    st_mk.blind = BlindInfo(name="The Mark", key="bl_mark", chips_needed=120000, boss=True)
    st_mk.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_mk.jokers = [
        JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3, ability={"extra": 1}),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2, ability={"extra": 2}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.85}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, ability={"extra": 2.0}),
    ]
    hid_cards = [
        PlayingCard(index=i, sort_id=i, rank="", rank_id=0, suit="", base_chips=0, hidden=True)
        for i in range(1, 5)
    ]
    vis_cards = [
        _card(5, "10", "Hearts"),
        _card(6, "8", "Diamonds"),
        _card(7, "5", "Clubs"),
        _card(8, "3", "Spades"),
    ]
    st_mk.hand = hid_cards + vis_cards
    st_mk.remaining_deck = [
        c for c in st_mk.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in vis_cards)
    ][:30]
    dec_mk = solve_hand(st_mk)
    hid_played = sum(1 for ci in dec_mk.card_indices if ci in (1, 2, 3, 4))
    assert dec_mk.action == "play" and hid_played >= 3, (
        f"On The Mark with PhotoChad+Sock and 4 face-down faces, MUST play >=3-4 '??' face cards together for guaranteed Face Pair+! Got {dec_mk}"
    )


def test_g42_last_hand_never_plays_visible_guaranteed_death_with_discards() -> None:
    """[G41 Loss #8] On H=1 D=3 facing The Mark with 1 face-down card in hand and Glass/Steel outs in deck, never play a visible 0%-clear Pair."""
    st_m8 = base_state(deck="b_yellow", ante=6, money=8, stake=3)
    st_m8.hands_left = 1
    st_m8.discards_left = 3
    st_m8.chips = 49820
    st_m8.blind = BlindInfo(name="The Mark", key="bl_mark", chips_needed=72000, boss=True)
    st_m8.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=20, visible=True)
    st_m8.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 33}),
        JokerCard(index=4, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"mult": 15}),
        JokerCard(index=5, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
    ]
    st_m8.hand = [
        PlayingCard(index=1, sort_id=1, rank="", rank_id=0, suit="", base_chips=0, hidden=True),
        _card(2, "5", "Hearts"),
        _card(3, "5", "Clubs"),
        _card(4, "2", "Spades"),
        _card(5, "4", "Diamonds"),
        _card(6, "7", "Clubs"),
        _card(7, "9", "Spades"),
        _card(8, "10", "Diamonds"),
    ]
    rem_dk = [
        c for c in st_m8.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_m8.hand if not vc.hidden)
    ][:24]
    rem_dk[0].enhancement = "m_glass"
    rem_dk[1].enhancement = "m_steel"
    st_m8.remaining_deck = rem_dk
    dec_m8 = solve_hand(st_m8)
    assert dec_m8.action == "discard", (
        f"On H=1 D=3 with 15.6k/22.2k visible Pair and Glass/Steel outs in deck, MUST discard to dig instead of guaranteed death! Got {dec_m8}"
    )


def test_g43_square_never_disables_half_joker_in_nonlethal_rollout_and_scholar_keeps_ace() -> None:
    """[G42 Loss #18 & Loss #3] Square Joker +4c bonus must not turn off Half Joker (+20m) in non-lethal rollout, and Scholar protects Aces in A1-A3."""
    from balatro_ai.solver.hand_candidates import _keep_value

    # 1. [G42 Loss #18] Non-lethal rollout with Square Joker + Half Joker MUST play <=3-card Pair (preserving +20m Half Joker), NOT 4-card Pair!
    st_sq = base_state(deck="b_yellow", ante=6, money=12, stake=3)
    st_sq.hands_left = 3
    st_sq.discards_left = 0
    st_sq.chips = 0
    st_sq.blind = BlindInfo(name="Small Blind", key="bl_small", chips_needed=36000, boss=False)
    st_sq.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_sq.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 80, "chip_mod": 4}}),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
    ]
    st_sq.hand = [
        _card(1, "King", "Hearts"),
        _card(2, "King", "Diamonds"),
        _card(3, "10", "Diamonds"),
        _card(4, "3", "Diamonds"),
        _card(5, "8", "Spades"),
        _card(6, "6", "Clubs"),
        _card(7, "4", "Hearts"),
        _card(8, "2", "Spades"),
    ]
    st_sq.remaining_deck = [
        c for c in st_sq.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_sq.hand)
    ]
    dec_sq = solve_hand(st_sq)
    assert dec_sq.action == "play" and len(dec_sq.card_indices) <= 3, (
        f"Square + Half Joker non-lethal Pair play MUST stay <=3 cards to keep Half Joker +20m active! Got {dec_sq}"
    )

    # 2. [G42 Loss #3] Ante 2 owning Scholar values Ace far above unenhanced Jack/Queen when choosing discard targets!
    st_sc = base_state(deck="b_yellow", ante=2, money=22, stake=3)
    st_sc.jokers = [JokerCard(index=1, key="j_scholar", name="Scholar", rarity=1, sell_cost=2)]
    ace_kv = _keep_value(_card(1, "Ace", "Hearts"), st_sc, "Hearts")
    jack_kv = _keep_value(_card(2, "Jack", "Hearts"), st_sc, "Hearts")
    assert ace_kv >= jack_kv + 12.0, f"Scholar Ace keep_value ({ace_kv}) must strongly exceed non-Ace ({jack_kv}) in Ante 2!"


def test_g44_violet_vessel_under_pace_digs_for_steel_and_glass() -> None:
    # [G43 Loss #7 / #8 / #9] On 600k Violet Vessel at H=5, D=3 with plain ~85k Pair (5 * 85k = 425k < 600k)
    # and undrawn Steel/Glass cards in remaining_deck, MUST discard early to dig multipliers while H=5!
    st_vv = base_state(deck="b_yellow", ante=8, money=10, stake=3)
    st_vv.hands_left = 5
    st_vv.discards_left = 3
    st_vv.blind = BlindInfo(name="Violet Vessel", key="bl_final_vessel", chips_needed=600000, boss=True)
    st_vv.hands["Pair"] = HandInfo(name="Pair", level=18, chips=265, mult=19, l_chips=15, l_mult=1, played=40, visible=True)
    st_vv.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 26}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_steel_joker", name="Steel Joker", rarity=2, sell_cost=3, ability={"extra": 0.2, "x_mult": 1.6}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_vv.hand = [
        _card(1, "Ace", "Hearts"),
        _card(2, "Ace", "Diamonds"),
        _card(3, "7", "Spades"),
        _card(4, "7", "Clubs"),
        _card(5, "5", "Diamonds"),
        _card(6, "4", "Spades"),
        _card(7, "3", "Hearts"),
        _card(8, "2", "Clubs"),
    ]
    rem_vv = [
        c for c in st_vv.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_vv.hand)
    ]
    for k_st in range(3):
        rem_vv[k_st].enhancement = "m_steel"
    rem_vv[3].enhancement = "m_glass"
    st_vv.remaining_deck = rem_vv
    st_vv.full_deck = list(st_vv.hand) + list(rem_vv)
    dec_vv = solve_hand(st_vv)
    assert dec_vv.action == "discard" and len(dec_vv.card_indices) >= 3, (
        f"On 600k Violet Vessel with 0%-clear plain Pair and 3 Steels + 1 Glass in deck, MUST discard >=3 cards at H=5 D=3! Got {dec_vv}"
    )


def test_g45_card_sharp_small_pair_primer_and_crimson_heart_triboulet_dig() -> None:
    # 1. [G44 Loss #20] Unprimed Card Sharp + Half Joker + Hanging Chad at H=7, D=0 holding Glass Pair (8C, 8C) + plain Pair (5H, 5H)
    # MUST play plain Pair (5H, 5H) first to prime Card Sharp 3x before firing Glass Pair (8C, 8C)!
    st_cs = base_state(deck="b_yellow", ante=7, money=2, stake=3)
    st_cs.hands_left = 7
    st_cs.discards_left = 0
    st_cs.blind = BlindInfo(name="Big Blind", key="bl_big", chips_needed=90000, boss=False)
    st_cs.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=25, played_this_round=0, visible=True)
    st_cs.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=4, played_this_round=0, visible=True)
    st_cs.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, edition="foil", sell_cost=3),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_cs.hand = [
        _card(1, "8", "Clubs", enhancement="m_glass"),
        _card(2, "8", "Diamonds", enhancement="m_mult"),
        _card(3, "5", "Hearts"),
        _card(4, "5", "Spades"),
        _card(5, "2", "Clubs"),
        _card(6, "3", "Diamonds"),
        _card(7, "10", "Clubs"),
        _card(8, "6", "Hearts"),
    ]
    st_cs.remaining_deck = [
        c for c in st_cs.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_cs.hand)
    ]
    dec_cs = solve_hand(st_cs)
    assert dec_cs.action == "play" and set(dec_cs.card_indices).issuperset({3, 4}) and 1 not in dec_cs.card_indices, (
        f"Must prime Card Sharp with plain Pair (5H, 5S) first instead of wasting Glass 8C unprimed! Got {dec_cs}"
    )

    # 2. [G44 Loss #14] Crimson Heart at H=3, D=3 with live Triboulet + Sock + Card Sharp (Square debuffed)
    # holding 3 useless non-KQ pairs (AA, JJ, 44, 9, 6) MUST break non-KQ pairs and discard 5 full cards to dig K/Q!
    st_ch14 = base_state(deck="b_yellow", ante=8, money=0, stake=3)
    st_ch14.hands_left = 3
    st_ch14.discards_left = 3
    st_ch14.blind = BlindInfo(name="Crimson Heart", key="bl_final_heart", chips_needed=200000, boss=True)
    st_ch14.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=28, played_this_round=1, visible=True)
    st_ch14.jokers = [
        JokerCard(index=1, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, edition="holo", sell_cost=3, debuff=True, ability={"extra": {"chips": 80}}),
        JokerCard(index=3, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_triboulet", name="Triboulet", rarity=4, sell_cost=10, debuff=False, ability={"extra": 2}),
    ]
    st_ch14.hand = [
        _card(1, "Ace", "Hearts"),
        _card(2, "Ace", "Clubs"),
        _card(3, "Jack", "Spades"),
        _card(4, "Jack", "Diamonds"),
        _card(5, "4", "Spades"),
        _card(6, "4", "Hearts"),
        _card(7, "9", "Spades"),
        _card(8, "6", "Clubs"),
    ]
    st_ch14.remaining_deck = [
        c for c in st_ch14.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_ch14.hand)
    ]
    dec_ch14 = solve_hand(st_ch14)
    assert dec_ch14.action == "discard" and len(dec_ch14.card_indices) == 5, (
        f"Crimson Heart with live Triboulet+Sock and 3 non-KQ pairs MUST break non-KQ pairs and discard 5 cards! Got {dec_ch14}"
    )


def test_g47_ramen_guaranteed_death_last_hand_dig_tooth_kicker_tax_and_todo_list_safety() -> None:
    # 1. [G46 Loss #06] H=1, D=1 with Ramen where current best play is 100% guaranteed death (max_score < remaining)
    # MUST discard to dig for outs instead of suiciding via final-hand play!
    st_rm = base_state(deck="b_yellow", ante=8, money=0, stake=3)
    st_rm.hands_left = 1
    st_rm.discards_left = 1
    st_rm.chips = 107486
    st_rm.blind = BlindInfo(name="Crimson Heart", key="bl_final_heart", chips_needed=200000, boss=True)
    st_rm.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=30, played_this_round=2, visible=True)
    st_rm.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, debuff=True),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"extra": 0.01, "x_mult": 1.85}),
        JokerCard(index=4, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3.0}),
    ]
    st_rm.hand = [
        _card(1, "2", "Spades"),
        _card(2, "2", "Clubs"),
        _card(3, "4", "Hearts"),
        _card(4, "6", "Diamonds"),
        _card(5, "7", "Spades"),
        _card(6, "9", "Clubs"),
        _card(7, "10", "Hearts"),
        _card(8, "Jack", "Diamonds"),
    ]
    st_rm.remaining_deck = [
        _card(20 + i, "King", "Spades", enhancement="m_steel") for i in range(4)
    ] + [
        c for c in st_rm.full_deck[:20]
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_rm.hand)
    ]
    dec_rm = solve_hand(st_rm)
    assert dec_rm.action == "discard", (
        f"H=1, D=1 with Ramen and 0% lethal play in hand MUST discard to dig rather than final-hand suicide! Got {dec_rm}"
    )

    # 2. [G46 Loss #23 & #24] On The Tooth (-$1 per card played) at $2 cash with discards available, Pair build (even with Raised Fist) MUST NOT stuff extra non-scoring kickers!
    st_th = base_state(deck="b_yellow", ante=5, money=2, stake=3)
    st_th.hands_left = 4
    st_th.discards_left = 3
    st_th.blind = BlindInfo(name="The Tooth", key="bl_tooth", chips_needed=40000, boss=True)
    st_th.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=25, visible=True)
    st_th.jokers = [
        JokerCard(index=1, key="j_raised_fist", name="Raised Fist", edition="holo", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"extra": 0.1, "x_mult": 2.4}),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_th.hand = [
        _card(1, "Queen", "Spades"),
        _card(2, "Queen", "Hearts"),
        _card(3, "10", "Spades"),
        _card(4, "10", "Hearts"),
        _card(5, "2", "Diamonds"),
        _card(6, "3", "Clubs"),
        _card(7, "5", "Spades"),
        _card(8, "7", "Hearts"),
    ]
    st_th.remaining_deck = [
        c for c in st_th.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_th.hand)
    ]
    dec_th = solve_hand(st_th)
    assert dec_th.action == "play" and len(dec_th.card_indices) == 2, (
        f"On The Tooth at $2 cash, Pair build MUST play clean 2-card Pair instead of paying -$3 extra for kickers! Got {dec_th}"
    )


def test_g48_the_eye_high_card_dig_and_ancient_green_joker_flush_dig() -> None:
    """[G47 Losses #09 & #20] Never waste High Card + hand on The Eye with discards left, and never let Green Joker starve Ancient Joker Flush digging."""
    # 1. [G47 Loss #09] On The Eye (Pair & Two Pair already used, H=2, D=2, needing 5,401), holding 4 Spades + High Card MUST discard to draw Flush/3oak!
    st_eye = base_state(deck="b_yellow", ante=4, money=10, stake=3)
    st_eye.hands_left = 2
    st_eye.discards_left = 2
    st_eye.chips = 10599
    st_eye.blind = BlindInfo(name="The Eye", key="bl_eye", chips_needed=16000, boss=True)
    st_eye.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=12, played_this_round=1, visible=True)
    st_eye.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=6, played_this_round=1, visible=True)
    st_eye.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=3, played_this_round=0, visible=True)
    st_eye.jokers = [
        JokerCard(index=1, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_eye.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Queen", "Spades"),
        _card(3, "9", "Spades"),
        _card(4, "5", "Spades"),
        _card(5, "King", "Hearts"),
        _card(6, "10", "Clubs"),
        _card(7, "7", "Diamonds"),
        _card(8, "3", "Hearts"),
    ]
    st_eye.remaining_deck = [
        c for c in st_eye.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_eye.hand)
    ]
    dec_eye = solve_hand(st_eye)
    assert dec_eye.action == "discard", f"On The Eye at H=2 D=2 with 4 Spades, MUST discard for Flush instead of throwing High Card! Got {dec_eye}"

    # 2. [G47 Loss #20] Ancient Joker (Diamonds) + Green Joker(+18) + Trousers(+16) + Chad at H=4 D=3 on 54k Big Blind MUST discard off-suit cards!
    st_anc = base_state(deck="b_yellow", ante=6, money=16, stake=3)
    st_anc.hands_left = 4
    st_anc.discards_left = 3
    st_anc.chips = 0
    st_anc.targets = {"ancient_suit": "Diamonds"}
    st_anc.blind = BlindInfo(name="Big Blind", key="bl_big", chips_needed=54000, boss=False)
    st_anc.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=14, visible=True)
    st_anc.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=8, visible=True)
    st_anc.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 16}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=4, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_anc.hand = [
        _card(1, "Ace", "Diamonds"),
        _card(2, "10", "Diamonds"),
        _card(3, "7", "Diamonds"),
        _card(4, "King", "Clubs"),
        _card(5, "9", "Spades"),
        _card(6, "6", "Hearts"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Spades"),
    ]
    st_anc.remaining_deck = [
        c for c in st_anc.full_deck
        if not any(c.rank == vc.rank and c.suit == vc.suit for vc in st_anc.hand)
    ]
    dec_anc = solve_hand(st_anc)
    assert dec_anc.action == "discard", f"Ancient Joker + Green Joker at H=4 D=3 with 3 Diamonds MUST discard for one-shot Diamonds Flush! Got {dec_anc}"


def test_r11a2_blind_select_dagger_eternal_interleaving_and_discard_ev() -> None:
    """R11-A2.2/A2.3 + GM-7: Pure-Bellman Dagger, multi-Dagger Eternal interleaving, full-slot Cartomancer/Riff-Raff, Discard EV, and Polychrome/2-BP ordering."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.joker_order import (
        choose_blind_select_joker_order,
        choose_discard_joker_order,
        fast_scoring_joker_order,
        optimize_joker_order,
    )

    # 1. Pure-Bellman Dagger: eats fodder when dagger_eval_fn prefers eat, pins rightmost to protect Cavendish when keep wins
    st_dag = base_state(deck="b_yellow", ante=3, money=15, stake=8)
    st_dag.jokers = [
        JokerCard(index=1, key="j_ceremonial", name="Ceremonial Dagger", rarity=2, sell_cost=3, ability={"mult": 0}),
        JokerCard(index=2, key="j_egg", name="Egg", rarity=1, sell_cost=12),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    ord_eat = choose_blind_select_joker_order(
        st_dag,
        dagger_eval_fn=lambda sts: [
            0.50 if len(s.jokers) == 3 else (0.75 if any(j.key == "j_cavendish" for j in s.jokers) else 0.20)
            for s in sts
        ],
    )
    assert ord_eat is not None
    keys_eat = [st_dag.jokers[i - 1].key for i in ord_eat]
    assert keys_eat.index("j_ceremonial") + 1 == keys_eat.index("j_egg"), f"Dagger MUST sit left of Egg to feed: {keys_eat}"

    # When keep is better than eating any joker -> Dagger pinned rightmost!
    ord_keep = choose_blind_select_joker_order(
        st_dag,
        dagger_eval_fn=lambda sts: [0.80 if len(s.jokers) == 3 else 0.60 for s in sts],
    )
    assert ord_keep is not None and st_dag.jokers[ord_keep[-1] - 1].key == "j_ceremonial", (
        f"Dagger MUST pin rightmost when keep wins: {[st_dag.jokers[i - 1].key for i in ord_keep]}"
    )

    # V1 fallback (dagger_eval_fn=None): eats $12 Egg, protects Cavendish!
    ord_v1_egg = choose_blind_select_joker_order(st_dag, dagger_eval_fn=None)
    assert ord_v1_egg is not None
    keys_v1_egg = [st_dag.jokers[i - 1].key for i in ord_v1_egg]
    assert keys_v1_egg.index("j_ceremonial") + 1 == keys_v1_egg.index("j_egg")

    st_dag_cav = base_state(deck="b_yellow", ante=3, money=15, stake=8)
    st_dag_cav.jokers = [
        JokerCard(index=1, key="j_ceremonial", name="Ceremonial Dagger", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    ord_v1_cav = choose_blind_select_joker_order(st_dag_cav, dagger_eval_fn=None)
    assert ord_v1_cav == [2, 1], f"V1 fallback MUST protect Cavendish by pinning Dagger rightmost: {ord_v1_cav}"

    # 2. GM-7 Multi-Dagger Eternal interleaving: 2 Daggers + 1 Eternal -> [..., dag1, eternal, dag2] so dag1 NEVER eats dag2!
    st_2dag = base_state(deck="b_yellow", ante=4, money=15, stake=8)
    st_2dag.jokers = [
        JokerCard(index=1, key="j_ceremonial", name="Ceremonial Dagger", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_ceremonial", name="Ceremonial Dagger", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, eternal=True, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2),
    ]
    ord_2dag = choose_blind_select_joker_order(st_2dag, dagger_eval_fn=None)
    assert ord_2dag is not None
    j_2dag = [st_2dag.jokers[i - 1] for i in ord_2dag]
    for pos, j in enumerate(j_2dag[:-1]):
        if j.key == "j_ceremonial":
            assert j_2dag[pos + 1].eternal, f"Multi-Dagger MUST interleave Eternal right of Dagger! Got {[(x.key, x.eternal) for x in j_2dag]}"

    # 3. Capacity-aware Blind-Select: full-slot Cartomancer falls through to Certificate; Dagger feeds BEFORE Riff-Raff at free_j==0!
    st_cap = base_state(deck="b_yellow", ante=3, money=15, stake=8)
    st_cap.consumable_slots = 2
    st_cap.consumables = [
        ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury"),
        ConsumableCard(index=2, key="c_venus", set="Planet", name="Venus"),
    ]
    st_cap.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_cartomancer", name="Cartomancer", rarity=2),
        JokerCard(index=3, key="j_certificate", name="Certificate", rarity=2),
    ]
    ord_cap = choose_blind_select_joker_order(st_cap)
    assert ord_cap is not None
    keys_cap = [st_cap.jokers[i - 1].key for i in ord_cap]
    assert keys_cap[keys_cap.index("j_blueprint") + 1] == "j_certificate", (
        f"Full-slot Cartomancer MUST fall through to Certificate! Got {keys_cap}"
    )

    st_riff = base_state(deck="b_yellow", ante=2, money=10, stake=8)
    st_riff.joker_slots = 3
    st_riff.jokers = [
        JokerCard(index=1, key="j_riff_raff", name="Riff-Raff", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_ceremonial", name="Ceremonial Dagger", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, sell_cost=2, debuff=True),
    ]
    ord_riff = choose_blind_select_joker_order(st_riff, dagger_eval_fn=None)
    assert ord_riff is not None
    keys_riff = [st_riff.jokers[i - 1].key for i in ord_riff]
    assert keys_riff.index("j_ceremonial") + 1 == keys_riff.index("j_joker") < keys_riff.index("j_riff_raff"), (
        f"At free_j==0, [Dagger, fodder] MUST precede Riff-Raff to free slot first! Got {keys_riff}"
    )

    # 4. choose_discard_joker_order: 3x Mail ($15) beats Lv1 High Card Burnt ($2)
    st_disc = base_state(deck="b_yellow", ante=3, money=20, stake=8)
    st_disc.discards_used = 0
    st_disc.targets = {"mail_rank": "7"}
    st_disc.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_burnt", name="Burnt Joker", rarity=3),
        JokerCard(index=3, key="j_mail", name="Mail-In Rebate", rarity=1),
    ]
    st_disc.hand = [_card(1, "7", "Spades"), _card(2, "7", "Hearts"), _card(3, "7", "Clubs")]
    ord_dm = choose_discard_joker_order(st_disc, [0, 1, 2], "Pair")
    assert ord_dm is not None
    keys_dm = [st_disc.jokers[i - 1].key for i in ord_dm]
    assert keys_dm[keys_dm.index("j_blueprint") + 1] == "j_mail", f"3x Mail MUST beat off-primary Burnt! Got {keys_dm}"

    # 5. GM-7 Polychrome Blueprint at slot 0 fix (fast_scoring_joker_order) & 2-BP edition asymmetry (optimize_joker_order)
    st_pbp = base_state(deck="b_yellow", ante=3, money=15, stake=8)
    st_pbp.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, edition="polychrome"),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1),
        JokerCard(index=4, key="j_brainstorm", name="Brainstorm", rarity=3),
    ]
    pair_cards = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]
    fast_ord = fast_scoring_joker_order(st_pbp)
    assert fast_ord[0].key != "j_blueprint", f"Polychrome BP MUST NOT sit at slot 0 before +Mult jokers: {[j.key for j in fast_ord]}"
    sc_new = score_hand(st_pbp, pair_cards, [], fast_ord).expected_score
    sc_old = score_hand(st_pbp, pair_cards, [], [st_pbp.jokers[0], st_pbp.jokers[1], st_pbp.jokers[2], st_pbp.jokers[3]]).expected_score
    assert sc_new > sc_old, f"New Polychrome BP order ({sc_new}) must strictly beat slot-0 order ({sc_old})!"

    st_2bp = base_state(deck="b_yellow", ante=4, money=15, stake=8)
    st_2bp.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, edition="polychrome"),
        JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3, edition="holo"),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
    ]
    opt_2bp_ord, opt_2bp_res = optimize_joker_order(st_2bp, pair_cards, [])
    opt_2bp_j = [st_2bp.jokers[i - 1] for i in opt_2bp_ord]
    ed_positions = {j.edition: pos for pos, j in enumerate(opt_2bp_j) if j.key == "j_blueprint"}
    assert ed_positions["holo"] < ed_positions["polychrome"], (
        f"Holo BP (+10m) MUST sit left of Polychrome BP (1.5x)! Got {[(j.key, j.edition) for j in opt_2bp_j]} score={opt_2bp_res.expected_score}"
    )












