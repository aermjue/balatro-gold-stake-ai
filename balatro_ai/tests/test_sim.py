"""Tests and sanity checks for the headless Balatro Gold Stake simulator."""
from __future__ import annotations

from balatro_ai.engine.cards import PlayingCard
from balatro_ai.sim.catalog import (
    BASE_HANDS,
    BLINDS,
    BOOSTERS,
    JOKERS,
    PLANETS,
    SPECTRALS,
    TAGS,
    TAROTS,
    VOUCHERS,
)
from balatro_ai.sim.env import HeadlessBalatroClient, run_headless_game


_RANK_IDS = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
    "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
}


def _sim_card(
    idx: int,
    rank: str,
    suit: str,
    enhancement: str = "none",
    edition: str | None = None,
    seal: str | None = None,
) -> PlayingCard:
    rid = _RANK_IDS[rank]
    chip_val = 11 if rank == "Ace" else (10 if rid >= 10 else rid)
    return PlayingCard(
        index=idx, sort_id=idx, rank=rank, rank_id=rid, suit=suit,
        enhancement=enhancement, edition=edition, seal=seal,
        base_chips=chip_val,
    )


def test_catalog_counts_and_fields() -> None:
    assert len(JOKERS) == 150
    assert len(VOUCHERS) == 32
    assert len(TAROTS) == 22
    assert len(PLANETS) == 12
    assert len(SPECTRALS) == 18
    assert len(BOOSTERS) == 32
    assert len(BLINDS) == 30
    assert len(TAGS) == 24
    assert len(BASE_HANDS) == 12
    assert BLINDS["bl_wall"]["mult"] == 4
    assert BLINDS["bl_final_vessel"]["mult"] == 6


def test_headless_gold_stake_mechanics() -> None:
    client = HeadlessBalatroClient(seed="UNIT_SIM_01")
    st_y = client.start_run(deck="b_yellow", stake=8, seed="UNIT_SIM_01")
    assert st_y.money == 14
    assert st_y.stake == 8
    assert st_y.state_name == "BLIND_SELECT"
    assert len(st_y.full_deck) == 52

    st_hand = client.select_blind()
    assert st_hand.state_name == "SELECTING_HAND"
    assert st_hand.hands_left == 4
    assert st_hand.discards_left == 2  # Gold Stake base discards
    assert len(st_hand.hand) == 8

    # Blue deck gets +1 hand
    client_b = HeadlessBalatroClient(seed="UNIT_SIM_01")
    client_b.start_run(deck="b_blue", stake=8, seed="UNIT_SIM_01")
    st_hb = client_b.select_blind()
    assert st_hb.money == 4
    assert st_hb.hands_left == 5
    assert st_hb.discards_left == 2


def test_headless_scaling_jokers_and_seals() -> None:
    client = HeadlessBalatroClient(seed="SCALE_01")
    client.start_run(deck="b_yellow", stake=8, seed="SCALE_01")
    client._add_joker("j_green_joker")
    client._add_joker("j_square")
    client._add_joker("j_invisible")
    st = client.select_blind()
    # Play 4 cards to trigger both Green Joker (+1 mult) and Square Joker (+4 chips)
    st2 = client.play([1, 2, 3, 4])
    gj = next(j for j in st2.jokers if j.key == "j_green_joker")
    sq = next(j for j in st2.jokers if j.key == "j_square")
    assert gj.ability["mult"] >= 1.0
    assert sq.ability["extra"]["chips"] >= 4.0

    duo = client._add_joker("j_duo")
    assert duo is not None and duo.ability["x_mult"] == 2.0

    # Verify first shop guarantees a Buffoon Pack
    c_shop = HeadlessBalatroClient(seed="FIRST_BUFFOON")
    c_shop.start_run(deck="b_yellow", stake=8, seed="FIRST_BUFFOON")
    c_shop.select_blind()
    st_shop = c_shop.play([1, 2, 3, 4, 5])
    if st_shop.state_name == "ROUND_EVAL":
        st_s = c_shop.cash_out()
        assert any("Buffoon" in b.name for b in st_s.shop_boosters)

    # Discarding reduces Green Joker mult by 1 (floor 0) if still in blind
    if st2.state_name == "SELECTING_HAND" and st2.discards_left > 0:
        st3 = client.discard([1])
        gj3 = next(j for j in st3.jokers if j.key == "j_green_joker")
        assert gj3.ability["mult"] == max(0.0, gj.ability["mult"] - 1.0)


def test_headless_full_runs_deterministic() -> None:
    rec1, _ = run_headless_game(deck="b_yellow", stake=8, seed="DET_CHECK_1")
    rec2, _ = run_headless_game(deck="b_yellow", stake=8, seed="DET_CHECK_1")
    det1 = {k: v for k, v in rec1.items() if k != "shop_ms"}
    det2 = {k: v for k, v in rec2.items() if k != "shop_ms"}
    assert det1 == det2
    assert len(rec1["shop_ms"]) == len(rec2["shop_ms"])
    assert 1 <= rec1["ante"] <= 9

    rec_b, _ = run_headless_game(deck="b_blue", stake=8, seed="DET_CHECK_2")
    assert 1 <= rec_b["ante"] <= 9


def test_headless_cash_out_advances_blinds_and_ante() -> None:
    """cash_out() must mark defeated blind Defeated and expose next blind/Ante right inside SHOP."""
    client = HeadlessBalatroClient(seed="PARITY_CASH_01")
    st0 = client.start_run(deck="b_yellow", stake=8, seed="PARITY_CASH_01")
    assert st0.blind_on_deck == "Small"
    assert st0.blind_choices["Small"]["state"] == "Select"

    # Beat Small Blind -> cash_out() -> SHOP sees Small Defeated & Big Select
    client.select_blind()
    client._chips = 999999.0
    client._finish_blind_win()
    st_shop1 = client.cash_out()
    assert st_shop1.state_name == "SHOP"
    assert st_shop1.blind_on_deck == "Big"
    assert st_shop1.blind_choices["Small"]["state"] == "Defeated"
    assert st_shop1.blind_choices["Big"]["state"] == "Select"

    # Beat Big Blind -> cash_out() -> SHOP sees Big Defeated & Boss Select
    client.next_round()
    client.select_blind()
    client._chips = 999999.0
    client._finish_blind_win()
    st_shop2 = client.cash_out()
    assert st_shop2.blind_on_deck == "Boss"
    assert st_shop2.blind_choices["Big"]["state"] == "Defeated"
    assert st_shop2.blind_choices["Boss"]["state"] == "Select"

    # Beat Boss Blind -> cash_out() -> SHOP enters Ante 2 Small Select
    client.next_round()
    client.select_blind()
    client._chips = 999999.0
    client._finish_blind_win()
    st_shop3 = client.cash_out()
    assert st_shop3.ante == 2
    assert st_shop3.blind_on_deck == "Small"
    assert st_shop3.blind_choices["Small"]["state"] == "Select"


def test_headless_ceremonial_wee_retriggers_perkeo_and_enhanced_shop_cards() -> None:
    """Verify Ceremonial Dagger guard, Wee Joker retriggers, Perkeo+Blueprint, and Enhanced shop playing cards."""
    from balatro_ai.engine.cards import ShopItem
    from balatro_ai.sim.env import _maybe_reorder_utility as sim_reorder
    from balatro_ai.train.shop_transformer import ACT_BUY_BASE, ACT_SELL_BASE, ShopStateTokenizer

    # 1. Ceremonial Dagger moves rightmost on blind select even without Blueprint/Brainstorm
    c_dag = HeadlessBalatroClient(seed="DAG_SIM_01")
    c_dag.start_run(deck="b_yellow", stake=8, seed="DAG_SIM_01")
    c_dag._add_joker("j_ceremonial")
    c_dag._add_joker("j_cavendish")
    sim_reorder(c_dag, c_dag.get_state(), ["j_burglar"])
    st_after = c_dag.select_blind()
    assert [j.key for j in st_after.jokers] == ["j_cavendish", "j_ceremonial"]

    # 2. Wee Joker counts Red Seal + Hanging Chad + Hack retriggers (+56 chips on [2(Red), 2])
    c_wee = HeadlessBalatroClient(seed="WEE_SIM_01")
    c_wee.start_run(deck="b_yellow", stake=8, seed="WEE_SIM_01")
    c_wee._add_joker("j_wee")
    c_wee._add_joker("j_hanging_chad")
    c_wee._add_joker("j_hack")
    c_wee.select_blind()
    c_wee._hand = [
        _sim_card(1, "2", "Spades", seal="Red"),
        _sim_card(2, "2", "Hearts"),
        _sim_card(3, "5", "Clubs"),
        _sim_card(4, "8", "Diamonds"),
        _sim_card(5, "9", "Spades"),
    ]
    st_wee = c_wee.play([1, 2])
    wee = next(j for j in st_wee.jokers if j.key == "j_wee")
    assert wee.ability["extra"]["chips"] == 56.0

    # 3. Perkeo + Blueprint duplicates 2 Negative consumables on next_round()
    c_pk = HeadlessBalatroClient(seed="PERKEO_SIM_01")
    c_pk.start_run(deck="b_yellow", stake=8, seed="PERKEO_SIM_01")
    c_pk._state_name = "SHOP"
    c_pk._add_joker("j_blueprint")
    c_pk._add_joker("j_perkeo")
    c_pk._add_consumable("c_mercury")
    st_pk = c_pk.next_round()
    assert len(st_pk.consumables) == 3
    assert sum(1 for c in st_pk.consumables if c.edition == "negative") == 2

    # 4. Enhanced shop playing card buys into full_deck & ShopStateTokenizer handles Enhanced + Negative
    c_enh = HeadlessBalatroClient(seed="ENH_SIM_01")
    c_enh.start_run(deck="b_yellow", stake=8, seed="ENH_SIM_01")
    c_enh._state_name = "SHOP"
    c_enh._add_joker("j_green_joker")
    c_enh._add_joker("j_sly", edition="negative")
    steel_ace = _sim_card(99, "Ace", "Spades", enhancement="m_steel")
    c_enh._shop_jokers = [
        ShopItem(index=1, sort_id=501, key="m_steel", set="Enhanced", name="Ace of Spades", cost=4, card=steel_ace)
    ]
    st_shop = c_enh.get_state()
    obs = ShopStateTokenizer.encode(st_shop)
    assert bool(obs["legal_mask"][ACT_BUY_BASE + 0]) is True
    assert bool(obs["legal_mask"][ACT_SELL_BASE + 1]) is True  # Free action space allows selling non-eternal Negative joker

    deck_before = len(st_shop.full_deck)
    cons_before = len(st_shop.consumables)
    st_bought = c_enh.buy_card("jokers", 1)
    assert len(st_bought.full_deck) == deck_before + 1
    assert len(st_bought.consumables) == cons_before


def test_sim_hidden_flip_amber_acorn_and_post_boss_cleanup() -> None:
    """Verify face-down cards flip on play, Amber Acorn scores hidden jokers, and defeated Boss clears debuffs/hidden."""
    from balatro_ai.engine.cards import ShopItem

    # 1. Face-down cards flip face-up on play() and score full Pair chips
    c_flip = HeadlessBalatroClient(seed="FLIP_SIM_01")
    c_flip.start_run(deck="b_yellow", stake=8, seed="FLIP_SIM_01")
    c_flip.select_blind()
    a1 = _sim_card(1, "Ace", "Spades")
    a2 = _sim_card(2, "Ace", "Hearts")
    a1.hidden = True
    a2.hidden = True
    c_flip._hand = [a1, a2, _sim_card(3, "4", "Clubs"), _sim_card(4, "7", "Diamonds")]
    st_flip = c_flip.play([1, 2])
    assert st_flip.chips >= 60.0  # Pair of Aces = (10 + 11 + 11) * 2 = 64

    # 2. Amber Acorn hides jokers (stripped in get_state()) all blind, still scores full xMult, and reveals on defeat!
    c_acorn = HeadlessBalatroClient(seed="ACORN_SIM_01")
    c_acorn.start_run(deck="b_yellow", stake=8, seed="ACORN_SIM_01")
    c_acorn._ante = 8
    c_acorn._blind_ante = 8
    c_acorn._blind_choices["Boss"] = {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 400000}
    c_acorn._blind_on_deck = "Boss"
    c_acorn._add_joker("j_cavendish")  # x3 Mult
    st_acorn_start = c_acorn.select_blind()
    assert st_acorn_start.jokers[0].hidden is True
    assert st_acorn_start.jokers[0].key == ""
    assert st_acorn_start.jokers[0].ability == {}
    c_acorn._hand = [_sim_card(1, "Ace", "Spades"), _sim_card(2, "Ace", "Hearts"), _sim_card(3, "3", "Clubs")]
    st_acorn_play = c_acorn.play([1, 2])
    assert st_acorn_play.chips >= 180.0  # 32 * (2 * 3) = 192 > 64!
    # Real Balatro 1.0.1o: Amber Acorn keeps jokers face-down throughout the entire blind.
    assert st_acorn_play.jokers[0].hidden is True
    assert st_acorn_play.jokers[0].key == ""
    # Defeating Amber Acorn unhides jokers and restores key/ability in get_state()
    c_acorn._chips = 400000.0
    c_acorn._finish_blind_win()
    st_acorn_win = c_acorn.get_state()
    assert st_acorn_win.jokers[0].hidden is False
    assert st_acorn_win.jokers[0].key == "j_cavendish"

    # 3. Defeating a debuff/flip Boss cleans all full_deck debuff/hidden flags before Shop & Arcana Pack
    c_clean = HeadlessBalatroClient(seed="CLEAN_SIM_01")
    c_clean.start_run(deck="b_yellow", stake=8, seed="CLEAN_SIM_01")
    c_clean._blind_choices["Boss"] = {"key": "bl_club", "name": "The Club", "state": "Select", "chips_needed": 50}
    c_clean._blind_on_deck = "Boss"
    c_clean.select_blind()
    for card in c_clean._full_deck:
        if card.suit == "Clubs":
            assert card.debuff is True
    c3_deb = _sim_card(3, "5", "Clubs")
    c3_deb.debuff = True
    c_clean._hand = [_sim_card(1, "Ace", "Spades"), _sim_card(2, "Ace", "Hearts"), c3_deb]
    st_win = c_clean.play([1, 2])
    assert st_win.state_name == "ROUND_EVAL"
    st_shop = c_clean.cash_out()
    assert all(not c.debuff and not c.hidden for c in st_shop.full_deck)
    c_clean._shop_boosters = [ShopItem(index=1, sort_id=888, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=0, choose=1, extra=3)]
    st_pack = c_clean.buy_card("boosters", 1)
    assert "PACK" in st_pack.state_name
    assert len(st_pack.hand) > 0 and all(not c.debuff and not c.hidden for c in st_pack.hand)


def test_sim_consumable_legality_and_voucher_reindex() -> None:
    """Verify held Tarot flips can_use in hand, Immolate/Judgement rules in shop, and dual vouchers re-index."""
    from balatro_ai.engine.cards import ShopItem
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable

    c = HeadlessBalatroClient(seed="CONS_LEGAL_01")
    c.start_run(deck="b_yellow", stake=8, seed="CONS_LEGAL_01")
    c._state_name = "SHOP"
    c._money = 30
    c._shop_jokers = [
        ShopItem(index=1, sort_id=901, key="c_empress", set="Tarot", name="The Empress", cost=3),
        ShopItem(index=2, sort_id=902, key="c_immolate", set="Spectral", name="Immolate", cost=4),
        ShopItem(index=3, sort_id=903, key="c_judgement", set="Tarot", name="Judgement", cost=3),
    ]
    for _ in range(5):
        c._add_joker("j_joker")

    st_shop = c.get_state()
    assert st_shop.shop_jokers[0].can_buy_and_use is False
    assert st_shop.shop_jokers[1].can_buy_and_use is False  # c_immolate requires hand
    assert st_shop.shop_jokers[2].can_buy_and_use is False  # 5/5 jokers full

    # Attempting buy_and_use on c_immolate in SHOP must NOT grant free $20
    money_before = c._money
    c.buy_card("jokers", 2, buy_and_use=True)
    assert c._money == money_before

    # Buy c_empress into consumable slot -> starts can_use=False in SHOP, flips True in SELECTING_HAND
    st_held = c.buy_card("jokers", 1, buy_and_use=False)
    assert len(st_held.consumables) == 1
    assert st_held.consumables[0].can_use is False

    # Dual vouchers re-index after buying voucher 1
    c._shop_vouchers = [
        ShopItem(index=1, sort_id=911, key="v_grabber", set="Voucher", name="Grabber", cost=10),
        ShopItem(index=2, sort_id=912, key="v_wasteful", set="Voucher", name="Wasteful", cost=10),
    ]
    st_v1 = c.buy_card("vouchers", 1)
    assert len(st_v1.shop_vouchers) == 1 and st_v1.shop_vouchers[0].index == 1
    st_v2 = c.buy_card("vouchers", 1)
    assert len(st_v2.shop_vouchers) == 0
    assert "v_grabber" in st_v2.vouchers and "v_wasteful" in st_v2.vouchers

    c.next_round()
    st_hand = c.select_blind()
    assert st_hand.consumables[0].can_use is True
    cact = decide_in_round_consumable(st_hand)
    assert cact is not None and cact.action == "use" and cact.index == 1


def test_sim_ectoplasm_escalating_and_rental_chaos_diet_cola() -> None:
    """Verify c_ectoplasm reduces hand_size by -1, -2, ... and j_chaos grants/revokes free_rerolls."""
    from balatro_ai.engine.cards import ShopItem
    from balatro_ai.solver.shop_solver import solve_shop

    c = HeadlessBalatroClient(seed="ECTO_CHAOS_01")
    c.start_run(deck="b_yellow", stake=8, seed="ECTO_CHAOS_01")
    c._add_joker("j_joker")
    c._add_joker("j_half")
    c._apply_consumable_effect("c_ectoplasm")
    assert c._hand_size == 7
    c._apply_consumable_effect("c_ectoplasm")
    assert c._hand_size == 5  # -1 then -2 = -3

    # $1 rental Chaos micro-play: buy -> free reroll -> sell for $1
    c._state_name = "SHOP"
    c._money = 10
    c._free_rerolls = 0
    c._shop_jokers = [
        ShopItem(index=1, sort_id=951, key="j_chaos", set="Joker", name="Chaos the Clown", cost=1, rarity=1, rental=True),
    ]
    d1 = solve_shop(c.get_state())
    assert d1.action == "buy_joker" and d1.index == 1
    st_after_buy = c.buy_card("jokers", 1)
    assert st_after_buy.free_rerolls == 1
    d2 = solve_shop(st_after_buy)
    assert d2.action == "reroll"
    st_after_rr = c.reroll_shop()
    assert st_after_rr.free_rerolls == 0
    d3 = solve_shop(st_after_rr)
    assert d3.action == "sell_joker"

    # $1 rental Diet Cola micro-play: buy -> sell -> tag_double
    c._jokers = [j for j in c._jokers if j.key != "j_chaos"]
    c._tags = []
    c._shop_jokers = [
        ShopItem(index=1, sort_id=952, key="j_diet_cola", set="Joker", name="Diet Cola", cost=1, rarity=2, rental=True),
    ]
    dc1 = solve_shop(c.get_state())
    assert dc1.action == "buy_joker"
    st_dc = c.buy_card("jokers", 1)
    dc2 = solve_shop(st_dc)
    assert dc2.action == "sell_joker"
    st_dc2 = c.sell_joker(dc2.index)
    assert "tag_double" in st_dc2.tags


def test_sim_audit_voucher_joker_parity() -> None:
    """Verify immediate clearance/overstock/hieroglyph effects, cash_out telescope target, Gift, Astronomer, and Chicot+Ceremonial."""
    from balatro_ai.engine.cards import ConsumableCard, JokerCard, ShopItem

    c = HeadlessBalatroClient(seed="SIM_AUD_01")
    c.start_run(deck="b_yellow", stake=8, seed="SIM_AUD_01")

    # 1. cash_out updates most_played_poker_hand immediately for shop Telescope
    c._hands["Pair"].played = 5
    c._blind_on_deck = "Small"
    st_shop = c.cash_out()
    assert st_shop.targets.get("most_played_poker_hand") == "Pair"

    # 2. Clearance Sale immediately discounts current shop items; Overstock immediately adds 1 slot
    c._money = 50
    c._shop_jokers = [
        ShopItem(index=1, sort_id=1001, key="j_joker", set="Joker", name="Joker", cost=4, rarity=1),
        ShopItem(index=2, sort_id=1002, key="c_hermit", set="Tarot", name="The Hermit", cost=3),
    ]
    c._shop_vouchers = [
        ShopItem(index=1, sort_id=1003, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10),
    ]
    st_cs = c.buy_card("vouchers", 1)
    assert st_cs.shop_jokers[0].cost < 4
    assert st_cs.shop_jokers[1].cost < 3

    n_before = len(c._shop_jokers)
    c._shop_vouchers = [
        ShopItem(index=1, sort_id=1004, key="v_overstock_norm", set="Voucher", name="Overstock", cost=10),
    ]
    st_ov = c.buy_card("vouchers", 1)
    assert len(st_ov.shop_jokers) == n_before + 1

    # 3. Hieroglyph immediately rescales remaining blind targets in current Ante
    c._ante = 3
    c._blind_ante = 3
    c._roll_ante_blinds(3)
    big_before = c._blind_choices["Big"]["chips_needed"]
    c._blind_on_deck = "Big"
    c._blind_choices["Small"]["state"] = "Defeated"
    c._blind_choices["Big"]["state"] = "Select"
    c._apply_voucher("v_hieroglyph")
    assert c._ante == 2
    assert c._blind_choices["Big"]["chips_needed"] < big_before

    # 4. Gift Card & Astronomer & Chicot + Ceremonial Dagger
    c._jokers = [
        JokerCard(index=1, sort_id=2001, key="j_gift", name="Gift Card", sell_cost=3),
        JokerCard(index=2, sort_id=2002, key="j_astronomer", name="Astronomer", sell_cost=4),
    ]
    c._consumables = [ConsumableCard(index=1, sort_id=2003, key="c_mercury", set="Planet", name="Mercury", sell_cost=1)]
    c._populate_shop(is_reroll=False)
    p_item = c._make_shop_consumable(1, cset="Planet")
    assert p_item.cost == 0
    for b in c._shop_boosters:
        if "Celestial" in b.name:
            assert b.cost == 0
    c._blind_on_deck = "Small"
    c._finish_blind_win()
    assert c._jokers[0].sell_cost == 4
    assert c._consumables[0].sell_cost == 2

    # Chicot disabling Boss Blind must not prevent Ceremonial Dagger from triggering
    c._blind_on_deck = "Boss"
    c._jokers = [
        JokerCard(index=1, sort_id=3001, key="j_chicot", name="Chicot", rarity=4),
        JokerCard(index=2, sort_id=3002, key="j_ceremonial", name="Ceremonial Dagger", ability={"mult": 0.0}),
        JokerCard(index=3, sort_id=3003, key="j_joker", name="Joker", sell_cost=3),
    ]
    st_ch = c.select_blind()
    dag = next(j for j in st_ch.jokers if j.key == "j_ceremonial")
    assert dag.ability["mult"] == 6.0

    # 5. Mid-shop Astronomer buy/sell reprices Planet & Celestial pack while preserving Coupon Tag free items
    c_as = HeadlessBalatroClient(seed="SIM_AST_01")
    c_as.start_run(deck="b_yellow", stake=8, seed="SIM_AST_01")
    c_as._state_name = "SHOP"
    c_as._money = 50
    c_as._coupon_free = False
    c_as._coupon_sort_ids = {9102}
    c_as._shop_jokers = [
        ShopItem(index=1, sort_id=9101, key="j_astronomer", set="Joker", name="Astronomer", cost=8, rarity=2),
        ShopItem(index=2, sort_id=9102, key="c_mercury", set="Planet", name="Mercury", cost=0),  # Coupon-tagged
        ShopItem(index=3, sort_id=9103, key="c_venus", set="Planet", name="Venus", cost=3),
    ]
    c_as._shop_boosters = [
        ShopItem(index=1, sort_id=9104, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=2),
    ]
    st_b_ast = c_as.buy_card("jokers", 1)
    assert st_b_ast.shop_jokers[1].cost == 0  # c_venus became $0 on buying Astronomer
    assert st_b_ast.shop_boosters[0].cost == 0  # Celestial Pack became $0
    st_s_ast = c_as.sell_joker(1)
    assert st_s_ast.shop_jokers[0].cost == 0  # Coupon-tagged Mercury remains $0
    assert st_s_ast.shop_jokers[1].cost == 3  # Non-coupon Venus restored to $3
    assert st_s_ast.shop_boosters[0].cost == 4  # Celestial Pack restored to $4

    # 6. Hieroglyph at Ante 1 drops Ante to 0 (base 100 blind)
    c_h0 = HeadlessBalatroClient(seed="SIM_H0_01")
    c_h0.start_run(deck="b_yellow", stake=8, seed="SIM_H0_01")
    c_h0._ante = 1
    c_h0._blind_ante = 1
    c_h0._roll_ante_blinds(1)
    c_h0._apply_voucher("v_hieroglyph")
    assert c_h0._ante == 0 and c_h0._blind_choices["Big"]["chips_needed"] == 150

    # 7. Rocket stores/increments extra.dollars, Ramen has no stale Xmult, and reroll_cost=0 is preserved in from_dict
    from balatro_ai.engine.cards import GameState

    c_rk = HeadlessBalatroClient(seed="SIM_RK_01")
    c_rk.start_run(deck="b_yellow", stake=8, seed="SIM_RK_01")
    rk = c_rk._add_joker("j_rocket")
    rm = c_rk._add_joker("j_ramen")
    assert rk is not None and rm is not None
    assert "Xmult" not in rm.ability and rm.ability["x_mult"] == 2.0
    assert rk.ability["extra"]["dollars"] == 1
    c_rk._blind_on_deck = "Boss"
    c_rk._money = 0
    c_rk._finish_blind_win()
    assert rk.ability["extra"]["dollars"] == 3
    assert c_rk._round_eval_dollars >= 3

    st_rc0 = GameState.from_dict({"state_name": "SHOP", "ante": 0, "round": 1, "shop": {"reroll_cost": 0, "free_rerolls": 0}})
    assert st_rc0.ante == 0 and st_rc0.reroll_cost == 0

    # 8. Selling ready Invisible Joker in pack refreshes c_soul can_select AFTER duplication; Astronomer gained in-pack reprices underlying shop
    c_inv = HeadlessBalatroClient(seed="SIM_INV_01")
    c_inv.start_run(deck="b_yellow", stake=8, seed="SIM_INV_01")
    for jk in ("j_joker", "j_green_joker", "j_hologram", "j_constellation"):
        c_inv._add_joker(jk, eternal=True)
    c_inv._add_joker("j_invisible", ability={"invis_rounds": 2, "extra": 2})
    c_inv._state_name = "SPECTRAL_PACK"
    c_inv._pack_type = "SPECTRAL_PACK"
    c_inv._return_state_after_pack = "SHOP"
    c_inv._pack_choices_left = 1
    c_inv._pack_cards = [{"index": 1, "sort_id": 9201, "key": "c_soul", "set": "Spectral", "name": "The Soul", "can_select": False, "can_use": False}]
    st_inv = c_inv.sell_joker(5)
    assert len(st_inv.jokers) == 5
    assert st_inv.pack_cards[0]["can_select"] is False

    c_inv._shop_jokers = [ShopItem(index=1, sort_id=9202, key="c_venus", set="Planet", name="Venus", cost=3)]
    c_inv._shop_boosters = [ShopItem(index=1, sort_id=9203, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=2)]
    c_inv._add_joker("j_astronomer", edition="negative")
    assert c_inv._shop_jokers[0].cost == 0 and c_inv._shop_boosters[0].cost == 0


def test_sim_phase0_parity_fixes() -> None:
    """Verify Swashbuckler scaling, merchant/tycoon weights, Clearance Sale rounding, base_hands/discards/ecto_minus, Chaos stacking, Telescope played=0, Hanged Man Glass, Hack+Stone, Perishable/Rental end-of-round order, and Pack soulable/capacity rules."""
    # 1. Swashbuckler initializes mult=0.0 and scores sum(other.sell_cost), NOT stuck at +1 Mult
    c_sw = HeadlessBalatroClient(seed="SWASH_PARITY_1")
    c_sw.start_run(deck="b_yellow", stake=3, seed="SWASH_PARITY_1")
    sw = c_sw._add_joker("j_swashbuckler")
    assert sw is not None and sw.ability["mult"] == 0.0
    c_sw._add_joker("j_blueprint", cost=10)  # sell_cost = 5
    c_sw._add_joker("j_egg", cost=4)  # sell_cost = 2
    assert sw.ability["mult"] == 7.0
    c_sw.select_blind()
    c_sw._hand = [_sim_card(1, "2", "Spades"), _sim_card(2, "5", "Hearts"), _sim_card(3, "8", "Clubs")]
    st_sw = c_sw.play([1])
    # High Card 2 lvl 1 = (5 + 2) * (1 + 7) = 56 (not 7 * 2 = 14)
    assert st_sw.chips == 56.0

    # 2. Tarot/Planet Merchant (9.6) and Tycoon (32.0) weights match Balatro 1.0.1o config.extra (2.4x / 8.0x)
    c_w = HeadlessBalatroClient(seed="WEIGHTS_1")
    c_w.start_run(deck="b_yellow", stake=3, seed="WEIGHTS_1")
    c_w._vouchers.append("v_tarot_merchant")
    c_w._vouchers.append("v_planet_tycoon")
    jw, tw, pw, plw, spw = c_w._shop_category_weights()
    assert jw == 20.0
    assert abs(tw - 9.6) < 1e-6
    assert abs(pw - 32.0) < 1e-6

    # 3. Clearance Sale rounding uses floor((cost + 0.5) * (100 - d) / 100)
    c_w._discount_percent = 25
    assert c_w._discounted_cost(5) == 4
    assert c_w._discounted_cost(9) == 7

    # 4. base_hands, base_discards, and ecto_minus match live bot_bridge.lua fields
    st_s3 = HeadlessBalatroClient(seed="BASE_S3").start_run(deck="b_yellow", stake=3, seed="BASE_S3")
    assert st_s3.base_hands == 4 and st_s3.base_discards == 3 and st_s3.ecto_minus == 1
    c_s8 = HeadlessBalatroClient(seed="BASE_S8")
    st_s8 = c_s8.start_run(deck="b_yellow", stake=8, seed="BASE_S8")
    assert st_s8.base_hands == 4 and st_s8.base_discards == 2 and st_s8.ecto_minus == 1
    c_s8._add_joker("j_joker")
    c_s8._apply_consumable_effect("c_ectoplasm")
    assert c_s8.get_state().ecto_minus == 2

    # 5. Multiple Chaos the Clown copies grant multiple free rerolls on cash_out
    c_ch = HeadlessBalatroClient(seed="CHAOS2_1")
    c_ch.start_run(deck="b_yellow", stake=3, seed="CHAOS2_1")
    c_ch._add_joker("j_chaos")
    c_ch._add_joker("j_chaos")
    st_ch = c_ch.cash_out()
    assert st_ch.free_rerolls == 2

    # 6. Telescope with 0 hands played does not force c_eris (Flush Five)
    c_tel = HeadlessBalatroClient(seed="TELE_0_1")
    c_tel.start_run(deck="b_nebula", stake=3, seed="TELE_0_1")
    c_tel._open_booster("p_celestial_normal_1")
    assert all(pc["key"] != "c_eris" for pc in c_tel._pack_cards)

    # 7. Hanged Man destroying a Glass card triggers Glass Joker (+0.75x)
    c_hm = HeadlessBalatroClient(seed="HM_GLASS_1")
    c_hm.start_run(deck="b_yellow", stake=3, seed="HM_GLASS_1")
    gj = c_hm._add_joker("j_glass")
    assert gj is not None
    c_hm._hand = [_sim_card(1, "Ace", "Spades", enhancement="m_glass")]
    c_hm._apply_consumable_effect("c_hanged_man", targets=[1])
    assert abs(gj.ability["x_mult"] - 1.75) < 1e-6

    # 8. Hack does not retrigger Stone cards even when underlying rank_id is 2..5
    c_hk = HeadlessBalatroClient(seed="HACK_STONE_1")
    c_hk.start_run(deck="b_yellow", stake=3, seed="HACK_STONE_1")
    c_hk._add_joker("j_hack")
    stone_two = _sim_card(1, "2", "Spades", enhancement="m_stone")
    assert c_hk._scoring_card_reps(0, stone_two, is_last_hand=False) == 1

    # 9. Stake 8 Perishable countdown debuffs Mime and Rental -$3 runs BEFORE held Gold payouts
    c_p = HeadlessBalatroClient(seed="PERISH_ORDER_1")
    c_p.start_run(deck="b_yellow", stake=8, seed="PERISH_ORDER_1")
    jm = c_p._add_joker("j_mime", perishable=True, perish_tally=1, rental=True)
    assert jm is not None
    c_p._hand = [_sim_card(1, "Ace", "Spades", enhancement="m_gold")]
    c_p._money = 10
    c_p._blind_on_deck = "Small"
    c_p._finish_blind_win()
    assert jm.debuff is True
    assert c_p._money == 10  # 10 - 3 (rental) + 3 (gold, no Mime retrigger)

    # 10. Arcana Pack respects full consumable slots on c_emperor and can roll c_soul (0.3%)
    c_pk = HeadlessBalatroClient(seed="PACK_SOUL_1")
    c_pk.start_run(deck="b_yellow", stake=3, seed="PACK_SOUL_1")
    c_pk._add_consumable("c_hermit")
    c_pk._add_consumable("c_temperance")
    assert c_pk._make_pack_consumable_entry(1, "c_emperor", "Tarot")["can_select"] is False
    c_pk2 = HeadlessBalatroClient(seed="PACK_SOUL_2")
    c_pk2.start_run(deck="b_yellow", stake=3, seed="PACK_SOUL_2")
    orig_random = c_pk2._rng.random
    c_pk2._rng.random = lambda: 0.001  # type: ignore[assignment]
    try:
        c_pk2._open_booster("p_arcana_normal_1")
    finally:
        c_pk2._rng.random = orig_random  # type: ignore[assignment]
    assert c_pk2._pack_cards[0]["key"] == "c_soul"


def test_sim_track3_bug1_shop_dedup_and_reroll_clearance() -> None:
    """BUG-1: Without Showman, shop slots never duplicate Jokers/Tarots/Planets; reroll clears prior roll."""
    from balatro_ai.sim.catalog import JOKERS_BY_RARITY

    c = HeadlessBalatroClient(seed="TRACK3_BUG1")
    c.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG1")
    c._vouchers.extend(["v_overstock_norm", "v_overstock_plus"])
    c._money = 10000
    c._state_name = "SHOP"
    for i in range(50):
        if i % 2 == 0:
            c._populate_shop(is_reroll=False)
        else:
            c.reroll_shop()
        keys = [it.key for it in c._shop_jokers if it.set in ("Joker", "Tarot", "Planet", "Spectral")]
        assert len(keys) == len(set(keys)), f"Duplicate shop item on roll {i}: {keys}"

    # Verify reroll clears previous shop roll rather than excluding it:
    # Own all Common/Uncommon/Rare jokers (including j_joker) except j_jolly (and without Showman).
    # Without BUG-1 fix, reroll would see j_jolly in old _shop_jokers and fall back to j_joker!
    c2 = HeadlessBalatroClient(seed="TRACK3_BUG1_REROLL")
    c2.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG1_REROLL")
    c2._joker_slots = 300
    for rar in (1, 2, 3):
        for k in JOKERS_BY_RARITY[rar]:
            if k not in ("j_jolly", "j_ring_master", "j_showman"):
                c2._add_joker(k)
    c2._shop_category_weights = lambda: (1.0, 0.0, 0.0, 0.0, 0.0)  # type: ignore[method-assign]
    c2._money = 100
    c2._state_name = "SHOP"
    c2._populate_shop(is_reroll=False)
    assert c2._shop_jokers[0].key == "j_jolly"
    # Slot 2 sees Slot 1 (j_jolly) in _shop_jokers so it cannot duplicate j_jolly!
    assert c2._shop_jokers[1].key != "j_jolly"
    st_rr = c2.reroll_shop()
    # Reroll cleared old _shop_jokers BEFORE rolling, so Slot 1 can roll j_jolly again!
    assert st_rr.shop_jokers[0].key == "j_jolly"


def test_sim_track3_bug3_hidden_stripping_and_amber_acorn() -> None:
    """BUG-3: get_state() strips hidden PlayingCard/JokerCard fields; Amber Acorn stays hidden until win/Luchador."""
    # 1. Hidden PlayingCard on The House strips identity fields while keeping debuff/played_this_ante and full_deck intact
    c_house = HeadlessBalatroClient(seed="TRACK3_BUG3_HOUSE")
    c_house.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG3_HOUSE")
    c_house._blind_choices["Boss"] = {"key": "bl_house", "name": "The House", "state": "Select", "chips_needed": 1000}
    c_house._blind_on_deck = "Boss"
    for dc in c_house._full_deck:
        dc.enhancement = "m_gold"
        dc.edition = "foil"
        dc.seal = "Blue"
        dc.played_this_ante = True
    st_h = c_house.select_blind()
    assert len(st_h.hand) > 0
    for hc in st_h.hand:
        assert hc.hidden is True
        assert hc.rank is None and hc.rank_id == 0 and hc.suit is None
        assert hc.base_chips == 0 and hc.bonus_chips == 0
        assert hc.enhancement == "none" and hc.edition is None and hc.seal is None
        assert hc.played_this_ante is True
    # full_deck remains unstripped (matches bot_bridge.lua allow_hidden_check=false)
    assert all(dc.rank is not None and dc.suit is not None and dc.enhancement == "m_gold" for dc in st_h.full_deck)

    # 2. Amber Acorn stays hidden through Hand 1 & Hand 2, preserves visible metadata, reveals on Luchador sell
    c_ac = HeadlessBalatroClient(seed="TRACK3_BUG3_ACORN")
    c_ac.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG3_ACORN")
    c_ac._blind_choices["Boss"] = {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 50000}
    c_ac._blind_on_deck = "Boss"
    c_ac._add_joker("j_cavendish", edition="foil", eternal=True)
    c_ac._add_joker("j_luchador")
    st0 = c_ac.select_blind()
    assert all(j.hidden and j.key == "" and j.name == "" and j.rarity == 0 and j.cost == 0 and j.ability == {} for j in st0.jokers)
    assert any(j.edition == "foil" and j.eternal is True and j.can_sell is False for j in st0.jokers)
    c_ac._hand = [_sim_card(1, "Ace", "Spades"), _sim_card(2, "2", "Hearts"), _sim_card(3, "4", "Clubs"), _sim_card(4, "7", "Diamonds")]
    st1 = c_ac.play([1])
    assert st1.chips >= 40.0 and all(j.hidden and j.key == "" for j in st1.jokers)
    c_ac._hand = [_sim_card(1, "Ace", "Hearts"), _sim_card(2, "3", "Spades")]
    st2 = c_ac.play([1])
    assert all(j.hidden and j.key == "" for j in st2.jokers)
    luch_idx = next(i for i, j in enumerate(c_ac._jokers, start=1) if j.key == "j_luchador")
    st_luch = c_ac.sell_joker(luch_idx)
    assert st_luch.blind.disabled is True
    assert len(st_luch.jokers) == 1 and st_luch.jokers[0].hidden is False and st_luch.jokers[0].key == "j_cavendish"


def test_sim_track3_bug4_base_hands_discards_and_interest_amount() -> None:
    """BUG-4: get_state() exports joker-adjusted base_hands/base_discards/interest_amount without payout double-count."""
    c = HeadlessBalatroClient(seed="TRACK3_BUG4")
    st0 = c.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG4")
    assert st0.base_hands == 4 and st0.base_discards == 2 and st0.interest_amount == 1

    j_dr = c._add_joker("j_drunkard")
    j_ma = c._add_joker("j_merry_andy")
    j_tr = c._add_joker("j_troubadour")
    j_ttm = c._add_joker("j_to_the_moon")
    assert j_dr and j_ma and j_tr and j_ttm
    st1 = c.get_state()
    assert st1.base_hands == 3  # 4 - 1 (Troubadour)
    assert st1.base_discards == 6  # 2 + 1 (Drunkard) + 3 (Merry Andy)
    assert st1.interest_amount == 2  # 1 + 1 (To the Moon)

    # Verify _finish_blind_win() does NOT double-count To the Moon interest
    c._blind_on_deck = "Small"
    c._money = 25
    c._hands_left = 0
    c._discards_left = 0
    c._finish_blind_win()
    # Small blind stake 8 = $0 blind reward + $0 hands + 5 * $2 interest = $10 (NOT $15!)
    assert c._round_eval_dollars == 10

    # Debuffing reverts base_hands / base_discards / interest_amount
    j_dr.debuff = True
    j_ma.debuff = True
    j_tr.debuff = True
    j_ttm.debuff = True
    st_deb = c.get_state()
    assert st_deb.base_hands == 4 and st_deb.base_discards == 2 and st_deb.interest_amount == 1


def test_sim_track3_bug5_played_this_ante_tracking_and_reset() -> None:
    """BUG-5: Played cards set played_this_ante=True, DNA clone keeps played_this_ante=False, Pillar debuffs, Ante resets."""
    c = HeadlessBalatroClient(seed="TRACK3_BUG5")
    c.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG5")
    c._add_joker("j_dna")
    st_s = c.select_blind()
    played_sid = st_s.hand[0].sort_id
    other_sid = st_s.hand[1].sort_id
    c.play([1])
    st_after = c.get_state()
    by_sid = {dc.sort_id: dc for dc in st_after.full_deck}
    clone_card = c._full_deck[-1]
    assert clone_card.sort_id != played_sid and clone_card.played_this_ante is False
    assert by_sid[played_sid].played_this_ante is True
    assert by_sid[other_sid].played_this_ante is False

    # Enter The Pillar boss in same Ante -> played card is debuffed, DNA clone is NOT debuffed
    c._blind_choices["Boss"] = {"key": "bl_pillar", "name": "The Pillar", "state": "Select", "chips_needed": 100}
    c._blind_on_deck = "Boss"
    c.select_blind()
    by_sid_pillar = {dc.sort_id: dc for dc in c._full_deck}
    assert by_sid_pillar[played_sid].debuff is True
    assert by_sid_pillar[clone_card.sort_id].debuff is False
    assert by_sid_pillar[other_sid].debuff is False

    # Defeating Boss and cashing out advances Ante and resets played_this_ante across full_deck
    c._chips = 100.0
    c._finish_blind_win()
    st_next = c.cash_out()
    assert st_next.ante == 2
    assert all(dc.played_this_ante is False for dc in st_next.full_deck)


def test_sim_track3_bug6_round_targets_timing_stone_and_todo() -> None:
    """BUG-6: Targets reroll on _finish_blind_win() (not select_blind()), exclude Stone & prev to_do_hand, sync j_todo_list."""
    c = HeadlessBalatroClient(seed="TRACK3_BUG6")
    c.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG6")
    j_td = c._add_joker("j_todo_list")
    assert j_td is not None
    assert j_td.ability["to_do_poker_hand"] == c._targets["to_do_hand"]

    # 1. _finish_blind_win() rerolls targets before Shop; select_blind() preserves them
    prev_todo = c._targets["to_do_hand"]
    prev_anc = c._targets["ancient_suit"]
    c.select_blind()
    c._chips = float(c._blind.chips_needed)
    c._finish_blind_win()
    st_shop = c.cash_out()
    assert st_shop.targets["to_do_hand"] != prev_todo
    assert st_shop.targets["ancient_suit"] != prev_anc
    assert j_td.ability["to_do_poker_hand"] == st_shop.targets["to_do_hand"]
    shop_targets = {
        k: st_shop.targets[k]
        for k in ("mail_rank", "idol_rank", "idol_suit", "ancient_suit", "castle_suit", "to_do_hand")
    }
    c.next_round()
    st_blind = c.select_blind()
    for k, v in shop_targets.items():
        assert st_blind.targets[k] == v, f"select_blind() unexpectedly changed target {k}: {v} -> {st_blind.targets[k]}"

    # 2. Per-joker to_do_poker_hand matching on play()
    c._money = 10
    c._targets["to_do_hand"] = "Flush"
    j_td.ability["to_do_poker_hand"] = "High Card"
    c._hand = [_sim_card(1, "Ace", "Spades"), _sim_card(2, "4", "Clubs")]
    c.play([1])
    assert c._money == 14  # +$4 matched j_td.ability["to_do_poker_hand"]

    # 3. Exclude previous to_do_hand across 20 rolls
    for _ in range(20):
        old_t = c._targets["to_do_hand"]
        c._roll_round_targets()
        assert c._targets["to_do_hand"] != old_t
        assert j_td.ability["to_do_poker_hand"] == c._targets["to_do_hand"]

    # 4. Stone exclusion: 51 Stone 2-Clubs + 1 non-Stone Ace-Hearts must always pick Ace-Hearts
    stones = [_sim_card(i, "2", "Clubs", enhancement="m_stone") for i in range(1, 52)]
    sole = _sim_card(52, "Ace", "Hearts")
    c._full_deck = stones + [sole]
    for _ in range(10):
        c._roll_round_targets()
        assert c._targets["mail_rank"] == "Ace" and c._targets["mail_rank_id"] == 14
        assert c._targets["idol_rank"] == "Ace" and c._targets["idol_suit"] == "Hearts"
        assert c._targets["castle_suit"] == "Hearts"

    # 5. All-Stone deck falls back cleanly to Ace / Spades
    c._full_deck = stones
    c._roll_round_targets()
    assert c._targets["mail_rank"] == "Ace" and c._targets["mail_rank_id"] == 14
    assert c._targets["idol_rank"] == "Ace" and c._targets["idol_suit"] == "Spades"
    assert c._targets["castle_suit"] == "Spades"


def test_sim_track3_bug7_debuffed_diet_cola_and_luchador() -> None:
    """BUG-7: Selling a debuffed/perished Luchador or Diet Cola does NOT fire its sell trigger."""
    c = HeadlessBalatroClient(seed="TRACK3_BUG7")
    c.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG7")
    c._blind_choices["Boss"] = {"key": "bl_head", "name": "The Head", "state": "Select", "chips_needed": 1000}
    c._blind_on_deck = "Boss"
    j_luch = c._add_joker("j_luchador", perishable=True, perish_tally=0)
    j_cola = c._add_joker("j_diet_cola", perishable=True, perish_tally=0)
    assert j_luch and j_cola
    j_luch.debuff = True
    j_cola.debuff = True
    c.select_blind()
    assert c._blind.disabled is False

    st1 = c.sell_joker(1)  # debuffed Luchador
    assert st1.blind.disabled is False
    st2 = c.sell_joker(1)  # debuffed Diet Cola
    assert "tag_double" not in st2.tags

    # Non-debuffed copies still trigger normally
    c._add_joker("j_luchador")
    c._add_joker("j_diet_cola")
    st3 = c.sell_joker(1)
    assert st3.blind.disabled is True
    st4 = c.sell_joker(1)
    assert "tag_double" in st4.tags


def test_sim_track3_bug8_wild_card_stays_debuffed_across_refreshes() -> None:
    """BUG-8: Wild Card under a suit-debuff Boss stays debuffed across consecutive _refresh_card_debuffs() calls."""
    c = HeadlessBalatroClient(seed="TRACK3_BUG8")
    c.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG8")
    c._blind_choices["Boss"] = {"key": "bl_head", "name": "The Head", "state": "Select", "chips_needed": 1000}
    c._blind_on_deck = "Boss"
    wild_5s = _sim_card(99, "5", "Spades", enhancement="m_wild")
    c._full_deck.append(wild_5s)
    c.select_blind()
    assert wild_5s.debuff is True
    c._refresh_card_debuffs()
    assert wild_5s.debuff is True
    # Using a Tarot during SELECTING_HAND triggers _refresh_card_debuffs(); Wild Card must stay debuffed
    c._add_consumable("c_hermit")
    c.use_consumable(1)
    assert wild_5s.debuff is True


def test_sim_track3_bug10_tags_parity() -> None:
    """BUG-10: Edition tags wait for base Joker (incl. reroll), Rare/Uncommon tags, 2x Double+Charm, 2x Voucher, Boss Tag."""
    from balatro_ai.sim.catalog import JOKERS_BY_RARITY

    # 1. tag_holo never converts non-Jokers, stays in tags until a base-edition Joker appears (including on reroll)
    c1 = HeadlessBalatroClient(seed="TRACK3_BUG10_HOLO")
    c1.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG10_HOLO")
    c1._tags.append("tag_holo")
    c1._shop_category_weights = lambda: (0.0, 1.0, 0.0, 0.0, 0.0)  # type: ignore[method-assign]
    c1._state_name = "SHOP"
    c1._money = 100
    c1._populate_shop(is_reroll=False)
    assert all(it.set == "Tarot" for it in c1._shop_jokers)
    assert "tag_holo" in c1._tags
    # Reroll with Joker-only weights and no natural edition -> consumes tag_holo on slot 1
    c1._shop_category_weights = lambda: (1.0, 0.0, 0.0, 0.0, 0.0)  # type: ignore[method-assign]
    c1._roll_edition = lambda is_joker=True, rate_mult=1.0: None  # type: ignore[method-assign]
    st_rr = c1.reroll_shop()
    assert "tag_holo" not in st_rr.tags
    assert st_rr.shop_jokers[0].set == "Joker" and st_rr.shop_jokers[0].edition == "holo" and st_rr.shop_jokers[0].cost == 0
    assert st_rr.shop_jokers[0].sort_id in c1._coupon_sort_ids

    # 2. tag_rare + tag_polychrome stack on slot 1; tag_rare with all rares owned is consumed (nope)
    c2 = HeadlessBalatroClient(seed="TRACK3_BUG10_RARE")
    c2.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG10_RARE")
    c2._roll_edition = lambda is_joker=True, rate_mult=1.0: None  # type: ignore[method-assign]
    c2._tags.extend(["tag_rare", "tag_polychrome"])
    c2._populate_shop(is_reroll=False)
    assert c2._shop_jokers[0].rarity == 3 and c2._shop_jokers[0].edition == "polychrome" and c2._shop_jokers[0].cost == 0
    assert "tag_rare" not in c2._tags and "tag_polychrome" not in c2._tags

    c2b = HeadlessBalatroClient(seed="TRACK3_BUG10_RARE_NOPE")
    c2b.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG10_RARE_NOPE")
    c2b._joker_slots = 100
    for rk in JOKERS_BY_RARITY[3]:
        c2b._add_joker(rk)
    c2b._shop_category_weights = lambda: (0.0, 1.0, 0.0, 0.0, 0.0)  # type: ignore[method-assign]
    c2b._tags.append("tag_rare")
    c2b._populate_shop(is_reroll=False)
    assert "tag_rare" not in c2b._tags
    assert all(it.set == "Tarot" for it in c2b._shop_jokers)

    # 3. 2x tag_double + tag_charm consumes BOTH Double Tags and opens 3 Mega Arcana Packs sequentially
    c3 = HeadlessBalatroClient(seed="TRACK3_BUG10_DBL_PACK")
    c3.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG10_DBL_PACK")
    c3._tags.extend(["tag_double", "tag_double"])
    c3._blind_choices["Small"]["tag_key"] = "tag_charm"
    st_p1 = c3.skip_blind()
    assert st_p1.state_name == "TAROT_PACK" and st_p1.pack_choices_left == 2
    assert "tag_double" not in st_p1.tags and st_p1.tags.count("tag_charm") == 2
    st_p2 = c3.pack_skip()
    assert st_p2.state_name == "TAROT_PACK" and st_p2.tags.count("tag_charm") == 1
    st_p3 = c3.pack_skip()
    assert st_p3.state_name == "TAROT_PACK" and st_p3.tags.count("tag_charm") == 0
    st_done = c3.pack_skip()
    assert st_done.state_name == "BLIND_SELECT" and not st_done.tags

    # 4. 2x tag_double + tag_orbital levels the same hand 3x (+9)
    c4 = HeadlessBalatroClient(seed="TRACK3_BUG10_DBL_ORB")
    c4.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG10_DBL_ORB")
    c4._tags.extend(["tag_double", "tag_double"])
    c4._blind_choices["Small"]["tag_key"] = "tag_orbital"
    c4._blind_choices["Small"]["orbital_hand"] = "Pair"
    st_orb = c4.skip_blind()
    assert st_orb.hands["Pair"].level == 10 and "tag_double" not in st_orb.tags

    # 5. 2x tag_voucher adds 2 distinct extra vouchers in the same shop
    c5 = HeadlessBalatroClient(seed="TRACK3_BUG10_VOUCH")
    c5.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG10_VOUCH")
    c5._tags.extend(["tag_voucher", "tag_voucher"])
    c5._populate_shop(is_reroll=False)
    assert "tag_voucher" not in c5._tags
    vkeys = [v.key for v in c5._shop_vouchers]
    assert len(vkeys) == 3 and len(set(vkeys)) == 3

    # 6. False-alarm regression guard: tag_boss keeps boss_rerolled=True
    c6 = HeadlessBalatroClient(seed="TRACK3_BUG10_BOSS")
    c6.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG10_BOSS")
    c6._blind_choices["Small"]["tag_key"] = "tag_boss"
    st_boss = c6.skip_blind()
    assert st_boss.boss_rerolled is True


def test_sim_track3_bug11_generated_jokers_and_consumable_dedup() -> None:
    """BUG-11: c_wraith fallback j_joker, j_riff_raff gate & Showman, edition rolls without stickers, Tarot dedup."""
    from balatro_ai.sim.catalog import JOKERS_BY_RARITY, TAROT_KEYS

    # 1. c_wraith with all Rare jokers owned falls back to j_joker (instead of spawning nothing)
    c1 = HeadlessBalatroClient(seed="TRACK3_BUG11_WRAITH")
    c1.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG11_WRAITH")
    c1._joker_slots = 100
    for rk in JOKERS_BY_RARITY[3]:
        c1._add_joker(rk)
    n_before = len(c1._jokers)
    c1._money = 50
    c1._apply_consumable_effect("c_wraith")
    assert c1._money == 0
    assert len(c1._jokers) == n_before + 1
    assert c1._jokers[-1].key == "j_joker"
    assert not c1._jokers[-1].eternal and not c1._jokers[-1].perishable and not c1._jokers[-1].rental

    # 2. j_riff_raff obeys _joker_gate_ok (never spawns j_ticket without Gold card) and Showman
    c2 = HeadlessBalatroClient(seed="TRACK3_BUG11_RIFF")
    c2.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG11_RIFF")
    c2._joker_slots = 100
    # Own every Common joker EXCEPT j_ticket (gated on m_gold) and j_joker (j_riff_raff is already Common)
    for ck in JOKERS_BY_RARITY[1]:
        if ck not in ("j_ticket", "j_joker"):
            c2._add_joker(ck)
    n_c2_before = len(c2._jokers)
    c2.select_blind()
    new_keys = [j.key for j in c2._jokers[n_c2_before:]]
    assert len(new_keys) == 2
    assert "j_ticket" not in new_keys
    assert new_keys[0] == "j_joker"

    # With Showman + all Common jokers owned (including j_riff_raff), j_riff_raff can duplicate owned non-j_joker Commons
    c2s = HeadlessBalatroClient(seed="TRACK3_BUG11_SHOWMAN")
    c2s.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG11_SHOWMAN")
    c2s._joker_slots = 200
    for ck in JOKERS_BY_RARITY[1]:
        c2s._add_joker(ck)
    c2s._add_joker("j_ring_master")
    n_show_before = len(c2s._jokers)
    c2s.select_blind()
    spawned = [j.key for j in c2s._jokers[n_show_before:]]
    assert len(spawned) == 2
    assert any(k != "j_joker" for k in spawned)

    # 3. Generated jokers (c_judgement, c_wraith, c_soul, j_riff_raff) roll editions and never get Gold Stake stickers
    for src in ("c_judgement", "c_wraith", "c_soul", "j_riff_raff"):
        ce = HeadlessBalatroClient(seed=f"TRACK3_BUG11_ED_{src}")
        ce.start_run(deck="b_yellow", stake=8, seed=f"TRACK3_BUG11_ED_{src}")
        ce._roll_edition = lambda is_joker=True, rate_mult=1.0: "polychrome"  # type: ignore[method-assign]
        if src == "j_riff_raff":
            ce._add_joker("j_riff_raff")
            ce.select_blind()
            gen = ce._jokers[-1]
        else:
            ce._apply_consumable_effect(src)
            gen = ce._jokers[-1]
        assert gen.edition == "polychrome", f"{src} failed to roll edition"
        assert not gen.eternal and not gen.perishable and not gen.rental, f"{src} illegally applied Gold Stake sticker"

    # 4. Consumable Tarot dedup across j_cartomancer, j_vagabond, Purple Seal, c_emperor
    missing_tarot = TAROT_KEYS[-1]
    held_tarots = TAROT_KEYS[:-1]
    for mode in ("cartomancer", "vagabond", "purple", "emperor"):
        ct = HeadlessBalatroClient(seed=f"TRACK3_BUG11_T_{mode}")
        ct.start_run(deck="b_yellow", stake=8, seed=f"TRACK3_BUG11_T_{mode}")
        ct._consumable_slots = 30
        for tk in held_tarots:
            ct._add_consumable(tk)
        if mode == "cartomancer":
            ct._add_joker("j_cartomancer")
            ct.select_blind()
        elif mode == "vagabond":
            ct._add_joker("j_vagabond")
            ct.select_blind()
            ct._money = 2
            ct.play([1])
        elif mode == "purple":
            ct.select_blind()
            ct._hand = [_sim_card(1, "Ace", "Spades", seal="Purple"), _sim_card(2, "2", "Hearts")]
            ct.discard([1])
        else:
            ct._apply_consumable_effect("c_emperor")
        assert ct._consumables[len(held_tarots)].key == missing_tarot, f"{mode} failed Tarot dedup"


def test_sim_track3_bug12_mega_pack_pick2_legality_refresh() -> None:
    """BUG-12: Mega Pack pick #1 refreshes pick #2 legality (c_fool, Buffoon Joker slots) and sell_consumable refreshes too."""
    # 1. Mega Arcana Pack: pick #1 c_empress enables pick #2 c_fool
    c1 = HeadlessBalatroClient(seed="TRACK3_BUG12_ARC")
    c1.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG12_ARC")
    c1._open_booster("p_arcana_mega_1")
    c1._pack_cards = [
        c1._make_pack_consumable_entry(1, "c_empress", "Tarot"),
        c1._make_pack_consumable_entry(2, "c_fool", "Tarot"),
    ]
    assert c1._pack_cards[1]["can_select"] is False
    st_after1 = c1.pack_select(1, targets=[1])
    assert st_after1.pack_choices_left == 1
    assert st_after1.pack_cards[0]["key"] == "c_fool"
    assert st_after1.pack_cards[0]["can_select"] is True and st_after1.pack_cards[0]["can_use"] is True

    # 2. Mega Buffoon Pack: pick #1 fills 5th slot -> non-Negative pick #2 becomes False, Negative stays True
    c2 = HeadlessBalatroClient(seed="TRACK3_BUG12_BUF")
    c2.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG12_BUF")
    for k in ("j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker"):
        c2._add_joker(k)
    c2._open_booster("p_buffoon_mega_1")
    c2._pack_cards = [
        {"index": 1, "sort_id": 9501, "key": "j_gluttenous_joker", "set": "Joker", "name": "Gluttonous Joker", "rarity": 1, "cost": 5, "edition": None, "can_select": True, "can_use": False},
        {"index": 2, "sort_id": 9502, "key": "j_jolly", "set": "Joker", "name": "Jolly Joker", "rarity": 1, "cost": 3, "edition": None, "can_select": True, "can_use": False},
        {"index": 3, "sort_id": 9503, "key": "j_zany", "set": "Joker", "name": "Zany Joker", "rarity": 1, "cost": 4, "edition": "negative", "can_select": True, "can_use": False},
    ]
    st_b1 = c2.pack_select(1)
    assert len(st_b1.jokers) == 5 and st_b1.pack_choices_left == 1
    assert st_b1.pack_cards[0]["can_select"] is False  # non-Negative blocked at 5/5
    assert st_b1.pack_cards[1]["can_select"] is True   # Negative still legal at 5/5

    # 3. Selling a consumable in-pack refreshes c_emperor can_select from False to True
    c3 = HeadlessBalatroClient(seed="TRACK3_BUG12_SELLC")
    c3.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG12_SELLC")
    c3._add_consumable("c_hermit")
    c3._add_consumable("c_temperance")
    c3._open_booster("p_arcana_normal_1")
    c3._pack_cards = [c3._make_pack_consumable_entry(1, "c_emperor", "Tarot")]
    assert c3._pack_cards[0]["can_select"] is False
    st_sc = c3.sell_consumable(1)
    assert st_sc.pack_cards[0]["can_select"] is True and st_sc.pack_cards[0]["can_use"] is True

    # 4. Using a held consumable inside an open pack refreshes remaining pack card legality (c_fool)
    c4 = HeadlessBalatroClient(seed="TRACK3_BUG12_USEC")
    c4.start_run(deck="b_yellow", stake=8, seed="TRACK3_BUG12_USEC")
    c4._add_consumable("c_hermit")
    c4._open_booster("p_arcana_normal_1")
    c4._pack_cards = [c4._make_pack_consumable_entry(1, "c_fool", "Tarot")]
    assert c4._pack_cards[0]["can_select"] is False
    st_uc = c4.use_consumable(1)
    assert st_uc.pack_cards[0]["can_select"] is True and st_uc.pack_cards[0]["can_use"] is True


def test_sim_track3_amber_acorn_hidden_copier_and_utility_jokers() -> None:
    """MAJOR #1: Hidden Amber Acorn jokers still trigger Blueprint/To Do List/Mail/DNA internally while stripped in get_state()."""
    c = HeadlessBalatroClient(seed="TRACK3_ACORN_UTIL")
    c.start_run(deck="b_yellow", stake=8, seed="TRACK3_ACORN_UTIL")
    c._blind_choices["Boss"] = {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 100000}
    c._blind_on_deck = "Boss"
    j_bp = c._add_joker("j_blueprint")
    j_td = c._add_joker("j_todo_list")
    j_ml = c._add_joker("j_mail")
    j_dna = c._add_joker("j_dna")
    assert j_bp and j_td and j_ml and j_dna
    c.select_blind()
    # Arrange deterministic [BP, ToDo, Mail, DNA] order while keeping all 4 hidden (Amber Acorn shuffles on entry)
    c._jokers = [j_bp, j_td, j_ml, j_dna]
    c._reindex_areas()
    assert all(j.hidden for j in c._jokers)
    j_td.ability["to_do_poker_hand"] = "High Card"
    c._targets["to_do_hand"] = "High Card"
    c._targets["mail_rank_id"] = 14
    c._targets["mail_rank"] = "Ace"
    c._money = 10
    c._hand = [
        _sim_card(1, "Ace", "Spades"),
        _sim_card(2, "Ace", "Hearts"),
        _sim_card(3, "3", "Clubs"),
    ]

    st0 = c.get_state()
    assert all(j.hidden and j.key == "" for j in st0.jokers)

    # Hand 1 single-card play: hidden j_dna clones (+1 full_deck), hidden BP+ToDo pays +$8
    st1 = c.play([1])
    assert len(c._full_deck) == 53
    assert c._money == 18
    assert all(j.hidden and j.key == "" for j in st1.jokers)

    # Discard Ace while hidden: hidden j_mail pays +$5
    ace_idx = next(i for i, hc in enumerate(c._hand, start=1) if hc.rank_id == 14)
    st2 = c.discard([ace_idx])
    assert c._money == 23
    assert all(j.hidden and j.key == "" for j in st2.jokers)

    # Circular hidden [Brainstorm, Blueprint] terminates cleanly without infinite loop
    j_bs = c._add_joker("j_brainstorm")
    assert j_bs is not None
    j_bs.hidden = True
    c._jokers = [j_bs, j_bp]
    c._reindex_areas()
    assert c._count_joker_copies("j_dna") == 0


def test_sim_track3_negative_cash_free_reroll_and_raw_fields() -> None:
    """Subagent-6 extra fixes: $0 free reroll succeeds under negative cash; raw exposes unused_discards & gros_michel_extinct."""
    # 1. Negative-cash $0 free reroll succeeds (prevents infinite loop), paid reroll remains blocked
    c = HeadlessBalatroClient(seed="TRACK3_FREE_REROLL_NEG")
    c.start_run(deck="b_yellow", stake=8, seed="TRACK3_FREE_REROLL_NEG")
    c._add_joker("j_chaos")
    c.cash_out()
    c._money = -12
    c._bankrupt_at = 0
    assert c._free_rerolls == 1
    old_ids = [it.sort_id for it in c._shop_jokers]
    st_free = c.reroll_shop()
    assert st_free.free_rerolls == 0
    assert st_free.money == -12
    assert [it.sort_id for it in st_free.shop_jokers] != old_ids
    # Subsequent paid reroll is blocked at money=-12, bankrupt_at=0
    after_free_ids = [it.sort_id for it in st_free.shop_jokers]
    st_paid = c.reroll_shop()
    assert [it.sort_id for it in st_paid.shop_jokers] == after_free_ids
    assert st_paid.money == -12

    # 2. get_state().raw exposes unused_discards and gros_michel_extinct
    c2 = HeadlessBalatroClient(seed="TRACK3_RAW_FIELDS")
    st0 = c2.start_run(deck="b_yellow", stake=8, seed="TRACK3_RAW_FIELDS")
    assert st0.raw["unused_discards"] == 0
    assert st0.raw["gros_michel_extinct"] is False
    c2._add_joker("j_gros_michel")
    c2.select_blind()
    c2._discards_left = 2
    orig_rand = c2._rng.random
    c2._rng.random = lambda: 0.01  # type: ignore[assignment]
    try:
        c2._finish_blind_win()
    finally:
        c2._rng.random = orig_rand  # type: ignore[assignment]
    st1 = c2.get_state()
    assert st1.raw["unused_discards"] == 2
    assert st1.raw["gros_michel_extinct"] is True


def test_sim_wave1d_balatro_101o_physics_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 1D: 8 Balatro 1.0.1o physics fixes in sim/env.py."""
    from balatro_ai.engine.cards import BlindInfo, ShopItem
    import balatro_ai.sim.env as env_mod

    # 1. Double tag_coupon grants 2 consecutive free shops (reroll inside shop 1 stays paid; shop 3 normal)
    c_cp = HeadlessBalatroClient(seed="W1D_COUPON_2X")
    c_cp.start_run(deck="b_yellow", stake=8, seed="W1D_COUPON_2X")
    c_cp._tags.append("tag_double")
    c_cp._blind_choices["Small"]["tag_key"] = "tag_coupon"
    st_sk = c_cp.skip_blind()
    assert st_sk.tags.count("tag_coupon") == 2

    st_sh1 = c_cp.cash_out()
    assert st_sh1.tags.count("tag_coupon") == 1
    assert all(it.cost == 0 for it in st_sh1.shop_jokers)
    assert all(b.cost == 0 for b in st_sh1.shop_boosters)
    assert all(v.cost > 0 for v in st_sh1.shop_vouchers)

    c_cp._money = 50
    st_rr1 = c_cp.reroll_shop()
    assert st_rr1.tags.count("tag_coupon") == 1
    assert any(it.cost > 0 for it in st_rr1.shop_jokers)

    st_sh2 = c_cp.cash_out()
    assert st_sh2.tags.count("tag_coupon") == 0
    assert all(it.cost == 0 for it in st_sh2.shop_jokers)
    assert all(b.cost == 0 for b in st_sh2.shop_boosters)

    st_sh3 = c_cp.cash_out()
    assert any(it.cost > 0 for it in st_sh3.shop_jokers)
    assert all(b.cost > 0 for b in st_sh3.shop_boosters)

    # 2. j_glass scales +0.75x on Hanged Man, Immolate, Trading Card, and combat shatter (zero double-counting!)
    c_gl = HeadlessBalatroClient(seed="W1D_GLASS")
    c_gl.start_run(deck="b_yellow", stake=3, seed="W1D_GLASS")
    gj = c_gl._add_joker("j_glass")
    assert gj is not None and gj.ability["x_mult"] == 1.0

    g1 = _sim_card(1, "Ace", "Spades", enhancement="m_glass")
    c_gl._hand = [g1]
    c_gl._apply_consumable_effect("c_hanged_man", targets=[1])
    assert abs(gj.ability["x_mult"] - 1.75) < 1e-6

    g2 = _sim_card(1, "King", "Hearts", enhancement="m_glass")
    c_gl._hand = [g2]
    c_gl._apply_consumable_effect("c_immolate")
    assert abs(gj.ability["x_mult"] - 2.50) < 1e-6

    c_gl._add_joker("j_trading")
    c_gl._discards_used = 0
    c_gl._discards_left = 2
    g3 = _sim_card(1, "Queen", "Clubs", enhancement="m_glass")
    c_gl._hand = [g3]
    c_gl.discard([1])
    assert abs(gj.ability["x_mult"] - 3.25) < 1e-6

    g4 = _sim_card(1, "Jack", "Diamonds", enhancement="m_glass")
    c_gl._apply_play_money_and_deck_effects([g4], [], [g4], glass_shat=1, allow_scoring=True)
    assert abs(gj.ability["x_mult"] - 4.00) < 1e-6

    # 3. bl_wheel respects j_oops via min(1.0, _prob_mult() / 7.0)
    c_wh = HeadlessBalatroClient(seed="W1D_WHEEL")
    c_wh.start_run(deck="b_yellow", stake=3, seed="W1D_WHEEL")
    c_wh._blind = BlindInfo(key="bl_wheel", name="The Wheel", chips_needed=600, boss=True)
    orig_wh_rand = c_wh._rng.random
    c_wh._rng.random = lambda: 0.20  # type: ignore[assignment]  # between 1/7 (0.143) and 2/7 (0.286)
    try:
        c_wh._hand = []
        c_wh._draw_to_hand(exact_cards=2)
        assert all(not c.hidden for c in c_wh._hand)
        c_wh._add_joker("j_oops")
        c_wh._hand = []
        c_wh._draw_to_hand(exact_cards=2)
        assert all(c.hidden for c in c_wh._hand)
    finally:
        c_wh._rng.random = orig_wh_rand  # type: ignore[assignment]

    # 4. Negative shop consumable allowed at full slots; non-negative still blocked
    c_nc = HeadlessBalatroClient(seed="W1D_NEG_CONS")
    c_nc.start_run(deck="b_yellow", stake=8, seed="W1D_NEG_CONS")
    c_nc._state_name = "SHOP"
    c_nc._money = 30
    c_nc._add_consumable("c_hermit")
    c_nc._add_consumable("c_temperance")
    assert len(c_nc._consumables) == c_nc._effective_consumable_slots() == 2
    c_nc._shop_jokers = [
        ShopItem(index=1, sort_id=9801, key="c_death", set="Tarot", name="Death", cost=3, edition=None),
        ShopItem(index=2, sort_id=9802, key="c_chariot", set="Tarot", name="The Chariot", cost=3, edition="negative"),
    ]
    st_blk = c_nc.buy_card("jokers", 1, buy_and_use=False)
    assert len(st_blk.consumables) == 2
    st_neg = c_nc.buy_card("jokers", 2, buy_and_use=False)
    assert len(st_neg.consumables) == 3
    assert st_neg.consumables[-1].key == "c_chariot" and st_neg.consumables[-1].edition == "negative"
    assert st_neg.consumable_slots == 3

    # 5. c_ankh 5/5 matches Balatro.exe (blocked at full slots or eff_slots <= 1)
    c_ak = HeadlessBalatroClient(seed="W1D_ANKH")
    c_ak.start_run(deck="b_yellow", stake=8, seed="W1D_ANKH")
    for jk in ("j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker"):
        c_ak._add_joker(jk)
    assert c_ak._can_use_consumable_key("c_ankh", "Spectral") is True
    c_ak._add_joker("j_gluttenous_joker")
    assert len(c_ak._jokers) == 5
    assert c_ak._can_use_consumable_key("c_ankh", "Spectral") is False
    c_ak._joker_slots = 1
    c_ak._jokers = c_ak._jokers[:1]
    assert c_ak._can_use_consumable_key("c_ankh", "Spectral") is False

    # 6. v_illusion gives ~20% edition (10% Foil / 7% Holo / 3% Poly), independent of v_glow_up, 0% seals
    for vouchers in (["v_magic_trick", "v_illusion"], ["v_magic_trick", "v_illusion", "v_hone", "v_glow_up"]):
        c_il = HeadlessBalatroClient(seed="W1D_ILLUSION")
        c_il.start_run(deck="b_yellow", stake=3, seed="W1D_ILLUSION")
        c_il._vouchers = list(vouchers)
        cards = [c_il._roll_standard_playing_card(force_magic_trick=True, in_pack=False) for _ in range(2000)]
        ed_rate = sum(1 for c in cards if c.edition is not None) / len(cards)
        assert 0.16 <= ed_rate <= 0.24, f"v_illusion edition rate {ed_rate:.3f} out of ~20% range for {vouchers}"
        assert all(c.seal is None for c in cards)

    # 7. _maybe_reorder_utility fixes early-return indentation AND never leaves j_ceremonial left of a keeper
    c_dag = HeadlessBalatroClient(seed="W1D_DAGGER")
    c_dag.start_run(deck="b_yellow", stake=8, seed="W1D_DAGGER")
    c_dag._add_joker("j_ceremonial")
    c_dag._add_joker("j_blueprint")
    c_dag._add_joker("j_burglar")
    monkeypatch.setattr(env_mod, "utility_joker_order", lambda st, tk: [1, 2, 3] if tk == "j_burglar" else None)
    env_mod._maybe_reorder_utility(c_dag, c_dag.get_state(), ["j_burglar"])
    assert c_dag._jokers[-1].key == "j_ceremonial"

    c_fb = HeadlessBalatroClient(seed="W1D_FALLBACK")
    c_fb.start_run(deck="b_yellow", stake=8, seed="W1D_FALLBACK")
    c_fb._add_joker("j_burglar")
    c_fb._add_joker("j_cartomancer")
    c_fb._add_joker("j_blueprint")
    monkeypatch.setattr(env_mod, "utility_joker_order", lambda st, tk: None if tk == "j_burglar" else [3, 2, 1])
    env_mod._maybe_reorder_utility(c_fb, c_fb.get_state(), ["j_burglar", "j_cartomancer"])
    assert [j.key for j in c_fb._jokers] == ["j_blueprint", "j_cartomancer", "j_burglar"]




