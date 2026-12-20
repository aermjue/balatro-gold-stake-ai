"""Domain tests for `blind_solver` (`solve_blind_select`, boss rerolls, and skip tags)."""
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


def test_module3_blind_select_skip_and_env_tags() -> None:
    from balatro_ai.sim.env import HeadlessBalatroClient

    # 1. Ante 1 Small Blind skip tiers & anti-double-skip & round-scaler protection
    st_inv = _base_state(ante=1, money=14)
    st_inv.blind_on_deck = "Small"
    st_inv.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": "tag_investment"}
    st_inv.blind_choices["Big"] = {"state": "Upcoming", "chips_needed": 450, "tag_key": "tag_garbage"}
    assert solve_blind_select(st_inv).action == "skip_blind"

    st_holo = _base_state(ante=1, money=14)
    st_holo.stake = 8
    st_holo.blind_on_deck = "Small"
    st_holo.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": "tag_holo"}
    assert solve_blind_select(st_holo).action == "skip_blind"

    st_rare = _base_state(ante=1, money=14)
    st_rare.stake = 8
    st_rare.blind_on_deck = "Small"
    st_rare.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": "tag_rare"}
    assert solve_blind_select(st_rare).action == "select_blind"

    # Anti-double-skip on Big Blind after Small was Skipped
    st_dbl = _base_state(ante=3, money=30)
    st_dbl.blind_on_deck = "Big"
    st_dbl.blind_choices["Small"] = {"state": "Skipped", "chips_needed": 2800}
    st_dbl.blind_choices["Big"] = {"state": "Select", "chips_needed": 4200, "tag_key": "tag_investment"}
    assert solve_blind_select(st_dbl).action == "select_blind"

    # Do NOT skip mid-game when holding a round-scaler (Green Joker)
    st_gj = _base_state(ante=2, money=20)
    st_gj.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10}),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_gj.blind_on_deck = "Small"
    st_gj.blind_choices["Small"] = {"state": "Select", "chips_needed": 800, "tag_key": "tag_investment"}
    assert solve_blind_select(st_gj).action == "select_blind"

    # Emergency tag_boss skip against The Plant when holding Photograph without Director's Cut
    st_tboss = _base_state(ante=2, money=10)
    st_tboss.jokers = [JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1)]
    st_tboss.blind_on_deck = "Small"
    st_tboss.blind_choices["Small"] = {"state": "Select", "chips_needed": 800, "tag_key": "tag_boss"}
    st_tboss.blind_choices["Boss"] = {"key": "bl_plant", "chips_needed": 1600}
    assert solve_blind_select(st_tboss).action == "skip_blind"

    # 2. HeadlessBalatroClient.skip_blind() parity for tag_buffoon, tag_holo, tag_top_up
    c_buf = HeadlessBalatroClient(seed="SKIP_TAG_BUF")
    c_buf.start_run(deck="b_yellow", stake=8, seed="SKIP_TAG_BUF")
    c_buf._blind_choices["Small"]["tag_key"] = "tag_buffoon"
    st_bpack = c_buf.skip_blind()
    assert st_bpack.state_name == "BUFFOON_PACK"
    assert st_bpack.blind_on_deck == "Big"
    st_back = c_buf.pack_skip()
    assert st_back.state_name == "BLIND_SELECT" and st_back.blind_on_deck == "Big"

    c_holo = HeadlessBalatroClient(seed="SKIP_TAG_HOLO")
    c_holo.start_run(deck="b_yellow", stake=8, seed="SKIP_TAG_HOLO")
    c_holo._blind_choices["Small"]["tag_key"] = "tag_holo"
    c_holo.skip_blind()
    c_holo.select_blind()
    c_holo._chips = float(c_holo._blind.chips_needed)
    c_holo._finish_blind_win()
    st_shop = c_holo.cash_out()
    assert any(it.set == "Joker" and it.edition == "holo" and it.cost == 0 for it in st_shop.shop_jokers)

    c_top = HeadlessBalatroClient(seed="SKIP_TAG_TOPUP")
    c_top.start_run(deck="b_yellow", stake=8, seed="SKIP_TAG_TOPUP")
    c_top._blind_choices["Small"]["tag_key"] = "tag_top_up"
    st_top = c_top.skip_blind()
    assert len(st_top.jokers) == 2 and all(j.rarity == 1 for j in st_top.jokers)


def test_route1_pack_xmult_protection_and_s1_skip() -> None:
    # 1. At Ante 5 with Pair Lv12 and Acrobat as sole xMult, Buffoon Pack must NOT sell Acrobat for Swashbuckler/etc.
    st_pack = _base_state(ante=5, money=49)
    st_pack.stake = 1
    st_pack.state_name = "BUFFOON_PACK"
    st_pack.pack_type = "BUFFOON_PACK"
    st_pack.hands["Pair"] = HandInfo(name="Pair", level=12, chips=175, mult=13, l_chips=15, l_mult=1, played=16, visible=True)
    st_pack.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_burnt", name="Burnt Joker", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=3),
        JokerCard(index=4, key="j_gros_michel", name="Gros Michel", rarity=1, ability={"extra": {"mult": 15}}, sell_cost=3),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, ability={"extra": 3}, sell_cost=3),
    ]
    st_pack.pack_cards = [
        {"index": 1, "key": "j_four_fingers", "name": "Four Fingers", "rarity": 2, "set": "Joker", "can_select": True},
        {"index": 2, "key": "j_swashbuckler", "name": "Swashbuckler", "rarity": 1, "set": "Joker", "can_select": True},
        {"index": 3, "key": "j_abstract", "name": "Abstract Joker", "rarity": 1, "set": "Joker", "can_select": True},
        {"index": 4, "key": "j_credit_card", "name": "Credit Card", "rarity": 1, "set": "Joker", "can_select": True},
    ]
    pdec = solve_pack(st_pack)
    assert not (pdec.action == "sell_joker" and pdec.index == 5)

    # 2. Stake 1 Ante 1 Small Blind plays delayed shop tags; $14 Yellow S1 plays investment (keeps Small $ & Shop 1), $4 Blue S1 skips investment;
    #    Stake 8 skips polychrome/holo/coupon and plays foil (too bricky on 2 discards)
    for delayed_tag in ("tag_polychrome", "tag_holo", "tag_coupon"):
        st_s1 = _base_state(ante=1, money=14)
        st_s1.stake = 1
        st_s1.blind_on_deck = "Small"
        st_s1.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": delayed_tag}
        assert solve_blind_select(st_s1).action == "select_blind"

        st_s8 = _base_state(ante=1, money=14)
        st_s8.stake = 8
        st_s8.blind_on_deck = "Small"
        st_s8.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": delayed_tag}
        assert solve_blind_select(st_s8).action == "skip_blind"

    st_y_inv = _base_state(deck="b_yellow", ante=1, money=14)
    st_y_inv.stake = 1
    st_y_inv.blind_on_deck = "Small"
    st_y_inv.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": "tag_investment"}
    assert solve_blind_select(st_y_inv).action == "select_blind"

    st_b_inv = _base_state(deck="b_blue", ante=1, money=4)
    st_b_inv.stake = 1
    st_b_inv.blind_on_deck = "Small"
    st_b_inv.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": "tag_investment"}
    assert solve_blind_select(st_b_inv).action == "skip_blind"

    st_s8_foil = _base_state(ante=1, money=4)
    st_s8_foil.stake = 8
    st_s8_foil.blind_on_deck = "Small"
    st_s8_foil.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": "tag_foil"}
    assert solve_blind_select(st_s8_foil).action == "select_blind"

    st_s1_buf = _base_state(ante=1, money=14)
    st_s1_buf.stake = 1
    st_s1_buf.blind_on_deck = "Small"
    st_s1_buf.blind_choices["Small"] = {"state": "Select", "chips_needed": 300, "tag_key": "tag_buffoon"}
    assert solve_blind_select(st_s1_buf).action == "skip_blind"


def test_blind_solver_all_missing_skip_tags() -> None:
    """Cover all 10 previously uncovered skip tags via solve_blind_select and _evaluate_blind_skip_utility_delta."""
    import math
    from balatro_ai.solver.blind_solver import _evaluate_blind_skip_utility_delta

    uncovered_tags = (
        "tag_charm",
        "tag_d_six",
        "tag_double",
        "tag_ethereal",
        "tag_handy",
        "tag_meteor",
        "tag_skip",
        "tag_standard",
        "tag_uncommon",
        "tag_voucher",
    )
    for tkey in uncovered_tags:
        st_tg = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="BLIND_SELECT")
        st_tg.blind_on_deck = "Small"
        st_tg.total_hands_played = 12
        st_tg.skips = 1
        st_tg.blind_choices = {
            "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 2600, "tag_key": tkey},
            "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 3900},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 5200},
        }
        du, p_next = _evaluate_blind_skip_utility_delta(st_tg, "Small", tkey, "Pair", 4)
        assert math.isfinite(du) and 0.0 <= p_next <= 1.0, f"Invalid skip delta for {tkey}: du={du}, p={p_next}"
        bdec = solve_blind_select(st_tg)
        assert bdec.action in ("select_blind", "skip_blind"), f"Unexpected decision for {tkey}: {bdec}"

    # Directional sanity assertions across cash / slot / ante context
    def _mk_skip_st(ante: int, money: int, tag_key: str, *, hands_played: int = 0, skips: int = 0, tags: Optional[List[str]] = None) -> GameState:
        st_x = base_state(deck="b_yellow", ante=ante, money=money, stake=3, state_name="BLIND_SELECT")
        st_x.blind_on_deck = "Small"
        st_x.total_hands_played = hands_played
        st_x.skips = skips
        st_x.tags = list(tags or [])
        st_x.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
        st_x.jokers = [
            make_joker("j_green_joker", index=1, ability={"mult": 22}),
            make_joker("j_cavendish", index=2),
            make_joker("j_blue_joker", index=3),
        ]
        st_x.blind_choices = {
            "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000 if ante == 4 else 100000, "tag_key": tag_key},
            "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000 if ante == 4 else 150000},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000 if ante == 4 else 200000},
        }
        return st_x

    # tag_handy scales positively with total_hands_played and tag_double
    du_handy_0, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_handy", hands_played=0), "Small", "tag_handy", "Pair", 4)
    du_handy_25, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_handy", hands_played=25), "Small", "tag_handy", "Pair", 4)
    du_handy_dbl, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_handy", hands_played=25, tags=["tag_double"]), "Small", "tag_handy", "Pair", 4)
    assert du_handy_25 > du_handy_0, f"tag_handy(25 hands)={du_handy_25} must exceed tag_handy(0)={du_handy_0}"
    assert du_handy_dbl > du_handy_25, f"tag_double must boost tag_handy: {du_handy_dbl} vs {du_handy_25}"

    # tag_skip scales positively with skips count
    du_skip_0, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_skip", skips=0), "Small", "tag_skip", "Pair", 4)
    du_skip_5, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_skip", skips=5), "Small", "tag_skip", "Pair", 4)
    assert du_skip_5 > du_skip_0, f"tag_skip(5 skips)={du_skip_5} must exceed tag_skip(0)={du_skip_0}"

    # tag_ethereal & tag_charm are valued higher in A4 (open slots) than A8, and exceed unboosted fallback tags (tag_uncommon/tag_voucher)
    du_eth_a4, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_ethereal"), "Small", "tag_ethereal", "Pair", 4)
    du_eth_a8, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(8, 25, "tag_ethereal"), "Small", "tag_ethereal", "Pair", 4)
    assert du_eth_a4 > du_eth_a8, f"tag_ethereal A4={du_eth_a4} must exceed A8={du_eth_a8}"

    du_chm_a4, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_charm"), "Small", "tag_charm", "Pair", 4)
    du_chm_a8, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(8, 25, "tag_charm"), "Small", "tag_charm", "Pair", 4)
    assert du_chm_a4 > du_chm_a8, f"tag_charm A4={du_chm_a4} must exceed A8={du_chm_a8}"

    du_unc_a4, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_uncommon"), "Small", "tag_uncommon", "Pair", 4)
    du_vou_a4, _ = _evaluate_blind_skip_utility_delta(_mk_skip_st(4, 25, "tag_voucher"), "Small", "tag_voucher", "Pair", 4)
    assert du_eth_a4 > du_vou_a4 and du_chm_a4 > du_unc_a4
    assert du_unc_a4 < 0.0 and du_vou_a4 < 0.0


def test_g42_a8_crimson_heart_reroll_and_cerulean_bell_hold() -> None:
    """[G41 Loss #19 & Loss #2] Director's Cut must reroll lethal Crimson Heart even when vanilla >250k, and must NOT reroll winnable Cerulean Bell into Heart/Vessel."""
    # 1. [G41 Loss #19] Fragile Baseball multi-xMult chain (>250k vanilla, crippled by Crimson Heart) with $12 + Director's Cut MUST reroll Crimson Heart!
    st_ch = base_state(deck="b_yellow", ante=8, money=12, stake=3, state_name="BLIND_SELECT")
    st_ch.vouchers = ["v_directors_cut"]
    st_ch.blind_on_deck = "Boss"
    st_ch.hands["Two Pair"] = HandInfo(name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=18, visible=True)
    st_ch.jokers = [
        JokerCard(index=1, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"mult": 15}),
        JokerCard(index=3, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"extra": 0.25, "x_mult": 2.75}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"extra": 0.01, "x_mult": 1.75}),
        JokerCard(index=5, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3.0}),
    ]
    st_ch.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000},
    }
    dec_ch = solve_blind_select(st_ch)
    assert dec_ch.action == "reroll_boss", f"Must reroll lethal Crimson Heart with Director's Cut + $12! Got {dec_ch}"

    # 2. [G41 Loss #2] Winnable Cerulean Bell (both ~220k Pair Lv5/Flush Lv2 AND Flush Lv7 Photo+Chad+Ancient) without Retcon MUST NOT gamble into Vessel/Heart!
    st_cb = base_state(deck="b_yellow", ante=8, money=15, stake=3, state_name="BLIND_SELECT")
    st_cb.vouchers = ["v_directors_cut"]
    st_cb.blind_on_deck = "Boss"
    st_cb.targets = {"ancient_suit": "Hearts"}
    st_cb.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_cb.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=9, visible=True)
    st_cb.jokers = [
        make_joker("j_hanging_chad", index=1, sell_cost=2),
        make_joker("j_odd_todd", index=2, sell_cost=2),
        make_joker("j_ice_cream", index=3, sell_cost=2, ability={"extra": {"chips": 75, "chip_mod": 5}}),
        make_joker("j_ancient", index=4, sell_cost=4),
        make_joker("j_photograph", index=5, sell_cost=2, ability={"extra": 2.0}),
    ]
    st_cb.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Select", "chips_needed": 200000},
    }
    dec_cb = solve_blind_select(st_cb)
    assert dec_cb.action == "select_blind", f"Must NOT suicidally reroll winnable Cerulean Bell into Vessel/Heart! Got {dec_cb}"
    st_cb.hands["Flush"] = HandInfo(name="Flush", level=7, chips=125, mult=16, l_chips=15, l_mult=2, played=22, visible=True)
    assert solve_blind_select(st_cb).action == "select_blind", "High-level Flush must also clear Cerulean Bell cleanly after discarding off-suit forced card!"


def test_g43_shop_scaler_and_economy_garbage_skip_discipline() -> None:
    """[G42 Losses #1, #8, #20] Never starve Hologram/Constellation on $11 Economy Tag, 0-xMult $24 Economy Tag, or A6 Garbage Tag."""
    # 1. [G42 Loss #20] Ante 3 Small Blind at $11 owning Hologram MUST play blind (visit shop for packs/cards), NOT skip for +$11 Economy Tag!
    st_holo = base_state(deck="b_yellow", ante=3, money=11, stake=3, state_name="BLIND_SELECT")
    st_holo.blind_on_deck = "Small"
    st_holo.jokers = [
        JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=2, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"extra": 0.25, "x_mult": 1.5}),
    ]
    st_holo.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 2600, "tag_key": "tag_economy"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 3900},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 5200},
    }
    assert solve_blind_select(st_holo).action == "select_blind", "Must NOT skip A3 Small at $11 for Economy Tag when owning Hologram!"

    # 2. [G42 Loss #1] Ante 3 Small Blind at $24 with 0 strong xMult MUST play blind to see shop jokers, NOT skip for Economy Tag!
    st_ec24 = base_state(deck="b_yellow", ante=3, money=24, stake=3, state_name="BLIND_SELECT")
    st_ec24.blind_on_deck = "Small"
    st_ec24.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=8, visible=True)
    st_ec24.jokers = [
        JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
    ]
    st_ec24.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 2600, "tag_key": "tag_economy"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 3900},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 5200},
    }
    assert solve_blind_select(st_ec24).action == "select_blind", "0-xMult Ante 3 build already at $24 MUST visit shop instead of skipping for Economy Tag!"

    # 3. [G42 Loss #8] Ante 6 Big Blind with 1 strong xMult and 14 unused discards MUST NOT forfeit pre-Boss shop for marginal Garbage Tag!
    st_gb = base_state(deck="b_yellow", ante=6, money=18, stake=3, state_name="BLIND_SELECT")
    st_gb.blind_on_deck = "Big"
    st_gb.raw["unused_discards"] = 14
    st_gb.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=24, visible=True)
    st_gb.jokers = [
        JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_gb.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 36000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000, "tag_key": "tag_garbage"},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 72000},
    }
    assert solve_blind_select(st_gb).action == "select_blind", "Ante 6 Big Blind with 1 xMult MUST NOT skip pre-Boss shop for $14 Garbage Tag!"


def test_g46_off_archetype_flush_orbital_skip_and_manacle_archetype_guard() -> None:
    """[G45 Losses #08, #15, #16] Block off-archetype unfixed Flush tag_orbital, premature Small tag_boss vs Flint, and Manacle unfixed Flush flip."""
    from balatro_ai.solver.archetype import infer_primary_hand_and_suit

    # 1. [G45 Loss #16] Green Stake A2 Small on unfixed Yellow Deck MUST NOT skip shop for off-archetype Flush Orbital Tag!
    st_orb = base_state(deck="b_yellow", ante=2, money=17, stake=3, state_name="BLIND_SELECT")
    st_orb.blind_on_deck = "Small"
    st_orb.jokers = [
        JokerCard(index=1, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=1),
        JokerCard(index=2, key="j_even_steven", name="Even Steven", rarity=1, sell_cost=2),
    ]
    st_orb.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900, "tag_key": "tag_orbital", "orbital_hand": "Flush"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_mark", "name": "The Mark", "state": "Upcoming", "chips_needed": 1800},
    }
    assert solve_blind_select(st_orb).action == "select_blind", "Unfixed Yellow Deck Pair build MUST NOT skip Small Blind for Flush tag_orbital!"

    # 2. [G45 Loss #16] On The Manacle (hand_size=7) with Card Sharp + unfixed 52-card deck, Flush Lv6 vs Pair Lv1 MUST keep primary_hand == 'Pair'!
    st_man = base_state(deck="b_yellow", ante=6, money=20, stake=3, state_name="SELECTING_HAND")
    st_man.hand_size = 7
    st_man.blind = BlindInfo(key="bl_manacle", name="The Manacle", chips_needed=72000, boss=True, disabled=False)
    st_man.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=4, visible=True)
    st_man.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=12, visible=True)
    st_man.jokers = [
        JokerCard(index=1, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 60}}),
        JokerCard(index=2, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 12}),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", edition="polychrome", rarity=1, sell_cost=3),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    ph_man, _ = infer_primary_hand_and_suit(st_man)
    assert ph_man == "Pair", f"Unfixed deck with Card Sharp on 7-card The Manacle MUST stay on Pair, NOT Flush! Got {ph_man}"


def test_g48_crimson_heart_reroll_and_green_stake_skip_discipline() -> None:
    """[G47 Losses #13, #17, #18, #20, #21] Reroll crippled Crimson Heart on 1-xMult builds and block Green Stake A1 Big investment / rich A3 orbital skips."""
    # 1. [G47 Loss #21] Smeared + Tribe + Bull + Crafty + Green(+51) ($33 cash, Director's Cut) facing 200k Crimson Heart MUST reroll!
    st_ch21 = base_state(deck="b_yellow", ante=8, money=33, stake=3, state_name="BLIND_SELECT")
    st_ch21.vouchers = ["v_directors_cut", "v_grabber"]
    st_ch21.blind_on_deck = "Boss"
    st_ch21.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=20, visible=True)
    st_ch21.jokers = [
        JokerCard(index=1, key="j_smeared", name="Smeared Joker", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 51}),
        JokerCard(index=5, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Flush"}),
    ]
    st_ch21.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000},
    }
    assert solve_blind_select(st_ch21).action == "reroll_boss", "Single-point-of-failure Smeared+Tribe build MUST reroll Crimson Heart!"

    # 2. [G47 Loss #13] 0%-clear 1-xMult Pair+Burglar+Bull build ($40 cash, Director's Cut) facing 200k Crimson Heart MUST reroll!
    st_ch13 = base_state(deck="b_yellow", ante=8, money=40, stake=3, state_name="BLIND_SELECT")
    st_ch13.vouchers = ["v_directors_cut"]
    st_ch13.blind_on_deck = "Boss"
    st_ch13.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=30, visible=True)
    st_ch13.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_ch13.blind_choices = dict(st_ch21.blind_choices)
    assert solve_blind_select(st_ch13).action == "reroll_boss", "0%-clear 1-xMult Burglar+Bull+Duo build at $40 MUST reroll Crimson Heart!"

    # 3. [G47 Losses #17/#18/#20] Green Stake A1 Big Blind MUST NOT skip Shop 2 + $6-$8 income for single tag_investment!
    st_a1_big = base_state(deck="b_yellow", ante=1, money=4, stake=3, state_name="BLIND_SELECT")
    st_a1_big.blind_on_deck = "Big"
    st_a1_big.jokers = [JokerCard(index=1, key="j_reserved_parking", name="Reserved Parking", rarity=1, sell_cost=3)]
    st_a1_big.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 450, "tag_key": "tag_investment"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    assert solve_blind_select(st_a1_big).action == "select_blind", "Green Stake A1 Big Blind MUST NOT skip Shop 2 for tag_investment!"

    # 4. [G47 Loss #21] Green Stake A3 Small Blind at $41 cash with only 1 xMult MUST visit shop instead of skipping for tag_orbital!
    st_orb41 = base_state(deck="b_yellow", ante=3, money=41, stake=3, state_name="BLIND_SELECT")
    st_orb41.blind_on_deck = "Small"
    st_orb41.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=10, visible=True)
    st_orb41.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 12}),
        JokerCard(index=2, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_orb41.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 2800, "tag_key": "tag_orbital", "orbital_hand": "Pair"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 4200},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 5600},
    }
    assert solve_blind_select(st_orb41).action == "select_blind", "Rich $41 1-xMult Green Stake run MUST visit shop for 2nd xMult instead of skipping for Orbital Tag!"





