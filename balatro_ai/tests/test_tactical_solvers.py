"""Cross-solver E2E / multi-module regression suites, catalog factory checks, and solver import-DAG verification."""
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


def test_twelve_audit_bug_fixes(monkeypatch) -> None:
    from balatro_ai.client import BalatroClient
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.solver.consumable_solver import _pick_targets_for_consumable, decide_in_round_consumable
    from balatro_ai.solver.hand_solver import _build_crn_shuffles

    # Bug 1: BalatroClient.skip_blind allows pack states opened by skip tags
    cli = BalatroClient()
    called_reqs = []
    monkeypatch.setattr(cli, "call", lambda payload: {"ok": True})

    def _fake_wait_ready(require_states=None, timeout=15.0):
        called_reqs.append(require_states)
        return _base_state()

    monkeypatch.setattr(cli, "wait_ready", _fake_wait_ready)
    cli.skip_blind()
    assert called_reqs and {"BLIND_SELECT", "BUFFOON_PACK", "TAROT_PACK", "PLANET_PACK", "SPECTRAL_PACK", "STANDARD_PACK"}.issubset(called_reqs[0])

    # Bug 2: Tag-discounted $0 shop joker sort_id is tracked in _coupon_sort_ids
    c_cpn = HeadlessBalatroClient(seed="BUG2_COUPON")
    c_cpn.start_run(deck="b_yellow", stake=8, seed="BUG2_COUPON")
    c_cpn._tags.append("tag_holo")
    c_cpn._populate_shop(is_reroll=False)
    free_holo = [it for it in c_cpn._shop_jokers if it.edition == "holo" and it.cost == 0]
    assert free_holo and free_holo[0].sort_id in c_cpn._coupon_sort_ids

    # Bug 3: sim/env pre-play hands_left (Dusk/Acrobat), DNA stays in hand, Blueprint+ToDo/Hiker
    c_dusk = HeadlessBalatroClient(seed="BUG3_DUSK")
    c_dusk.start_run(deck="b_yellow", stake=8, seed="BUG3_DUSK")
    c_dusk.select_blind()
    c_dusk._jokers = [JokerCard(index=1, key="j_acrobat", name="Acrobat", rarity=2, ability={"extra": 3})]
    c_dusk._hands_left = 2
    c_dusk._hand = [_card(1, "Ace", "Spades"), _card(2, "2", "Hearts"), _card(3, "4", "Clubs"), _card(4, "7", "Diamonds"), _card(5, "9", "Spades")]
    c_dusk.play([1])
    # High Card Ace lvl 1 = (5+11)*1 = 16; Acrobat must NOT trigger on hands_left == 2
    assert c_dusk._chips == 16.0
    c_dusk._chips = 0.0
    c_dusk._hand = [_card(1, "Ace", "Spades"), _card(2, "2", "Hearts")]
    c_dusk.play([1])
    # Final hand (pre-play hands_left == 1): Acrobat x3 MUST trigger -> 16 * 3 = 48
    assert c_dusk._chips == 48.0

    c_dna = HeadlessBalatroClient(seed="BUG3_DNA")
    c_dna.start_run(deck="b_yellow", stake=8, seed="BUG3_DNA")
    c_dna.select_blind()
    c_dna._jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_todo_list", name="To Do List", rarity=1),
        JokerCard(index=3, key="j_hiker", name="Hiker", rarity=2, ability={"extra": 5}),
        JokerCard(index=4, key="j_dna", name="DNA", rarity=3),
    ]
    c_dna._targets["to_do_hand"] = "High Card"
    c_dna._money = 10
    ace_play = _card(1, "Ace", "Spades")
    c_dna._hand = [ace_play, _card(2, "3", "Hearts"), _card(3, "5", "Clubs")]
    c_dna._draw_pile = []
    st_dna = c_dna.play([1])
    assert c_dna._money == 18  # +$4 * 2 from Blueprint + To Do List
    assert ace_play.bonus_chips == 5  # Hiker not copied by Blueprint (Blueprint is on To Do List)
    assert any(hc.rank == "Ace" and hc.suit == "Spades" for hc in st_dna.hand)  # DNA copy stays in hand

    # Bug 4: j_wee populates before_chips_gain
    st_wee = _base_state(ante=1)
    wee_j = JokerCard(index=1, key="j_wee", name="Wee Joker", rarity=3, ability={"extra": {"chips": 0, "chip_mod": 8}})
    st_wee.jokers = [wee_j]
    sr_wee = score_hand(st_wee, [_card(1, "2", "Hearts")], [], [wee_j])
    assert sr_wee.before_chips_gain >= 8.0

    # Bug 5: _build_crn_shuffles allow_fast_cap
    st_crn = _base_state(ante=1)
    st_crn.hand = [_card(i + 1, "2", "Spades") for i in range(8)]
    monkeypatch.setenv("BALATRO_AI_RL_FAST", "1")
    monkeypatch.delenv("BALATRO_AI_FAST_SIM", raising=False)
    assert len(_build_crn_shuffles(st_crn, 22, allow_fast_cap=True)) == 8
    assert len(_build_crn_shuffles(st_crn, 22, allow_fast_cap=False)) == 22
    monkeypatch.delenv("BALATRO_AI_RL_FAST", raising=False)
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    assert len(_build_crn_shuffles(st_crn, 24, allow_fast_cap=True)) == 10
    assert len(_build_crn_shuffles(st_crn, 24, allow_fast_cap=False)) == 24
    monkeypatch.delenv("BALATRO_AI_FAST_SIM", raising=False)

    # Bug 6: The Serpent draws full hand initially, then exact 3 on play/discard
    c_serp = HeadlessBalatroClient(seed="BUG6_SERP")
    c_serp.start_run(deck="b_yellow", stake=8, seed="BUG6_SERP")
    c_serp._blind_on_deck = "Boss"
    c_serp._blind_choices["Boss"]["key"] = "bl_serpent"
    st_serp = c_serp.select_blind()
    assert len(st_serp.hand) == 8
    st_serp_after_play = c_serp.play([1, 2, 3, 4, 5])
    assert len(st_serp_after_play.hand) == 6  # 8 - 5 + 3 = 6
    st_serp_after_disc = c_serp.discard([1])
    assert len(st_serp_after_disc.hand) == 8  # 6 - 1 + 3 = 8

    # Bug 7: The Hook discards 2 held cards BEFORE scoring & applies discard jokers
    c_hook = HeadlessBalatroClient(seed="BUG7_HOOK")
    c_hook.start_run(deck="b_yellow", stake=8, seed="BUG7_HOOK")
    c_hook._blind_on_deck = "Boss"
    c_hook._blind_choices["Boss"]["key"] = "bl_hook"
    c_hook.select_blind()
    gj = JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 5, "extra": {"hand_add": 1, "disc_sub": 1}})
    c_hook._jokers = [gj]
    c_hook._blind.chips_needed = 100000
    c_hook._hand = [_card(1, "Ace", "Spades"), _card(2, "King", "Hearts", enhancement="m_steel"), _card(3, "Queen", "Diamonds", enhancement="m_steel")]
    c_hook._draw_pile = []
    st_hook = c_hook.play([1])
    # Hook discards both held Steel Kings/Queens BEFORE scoring -> held Steel cannot boost score, and GJ +1 -1 = 5
    assert c_hook._chips == 96.0  # (5+11) Chips * (1 + 5) Mult = 96; without Steel x1.5^2
    assert gj.ability["mult"] == 5.0
    assert len(st_hook.hand) == 0

    # Bug 8 & 11: tag_juggle temporary +3 hand size & tag_garbage cumulative unused discards
    c_tags = HeadlessBalatroClient(seed="BUG8_11")
    c_tags.start_run(deck="b_yellow", stake=8, seed="BUG8_11")
    c_tags._blind_choices["Small"]["tag_key"] = "tag_juggle"
    c_tags.skip_blind()
    st_jug = c_tags.select_blind()
    assert len(st_jug.hand) == 11
    c_tags._discards_left = 2
    c_tags._chips = float(c_tags._blind.chips_needed)
    c_tags._finish_blind_win()
    assert c_tags._unused_discards == 2
    assert c_tags._effective_hand_size() == 8
    c_tags.cash_out()
    c_tags.next_round()
    c_tags._discards_left = 0
    c_tags._money = 10
    c_tags._apply_skip_tag("tag_garbage")
    assert c_tags._money == 12

    # Bug 9: Raised Fist rf_dummy prevents risky Burnt discard & Crimson Heart blocks stalling
    st_rf = _base_state(ante=1)
    st_rf.blind = BlindInfo(name="Small Blind", key="bl_small", chips_needed=100, boss=False)
    rf_j = JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1)
    br_j = JokerCard(index=2, key="j_burnt", name="Burnt Joker", rarity=3)
    st_rf.jokers = [rf_j, br_j]
    st_rf.hands_left = 2
    st_rf.discards_left = 1
    st_rf.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Queen", "Hearts"),
        _card(3, "3", "Clubs"),
    ]
    st_rf.remaining_deck = [_card(99, "2", "Spades")]
    # Wait: Ace High Card with Queen held => (5+11)*(1+24) = 400 >= 100, IF discarding Queen could draw a 2 => (5+11)*(1+4) = 80 < 100
    dec_rf = solve_hand(st_rf)
    assert dec_rf.action == "play"

    st_ch = _base_state(ante=8)
    st_ch.blind = BlindInfo(name="Crimson Heart", key="bl_final_heart", chips_needed=150, boss=True)
    st_ch.hands_left = 4
    st_ch.money = 0
    st_ch.jokers = [
        JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1),
        JokerCard(index=2, key="j_vagabond", name="Vagabond", rarity=3),
    ]
    st_ch.hand = [
        _card(1, "2", "Clubs"),
        _card(2, "3", "Spades"),
        _card(3, "King", "Hearts"),
        _card(4, "Ace", "Diamonds"),
    ]
    dec_ch = solve_hand(st_ch)
    assert "stall/farm" not in dec_ch.reason
    st_ch.blind = BlindInfo(name="Small Blind", key="bl_small", chips_needed=150, boss=False)
    dec_sm = solve_hand(st_ch)
    assert "stall/farm" in dec_sm.reason

    # Bug 10: joker_order puts non-xMult Mult card BEFORE plain Photograph face card
    st_po = _base_state(ante=1)
    st_po.jokers = [JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2})]
    c_mult = _card(1, "5", "Spades", enhancement="m_mult")
    c_5h = _card(2, "5", "Hearts")
    c_ks = _card(3, "King", "Spades")
    c_kh = _card(4, "King", "Hearts")
    best_cards, _, best_res = optimize_play_and_joker_order(st_po, [c_ks, c_kh, c_mult, c_5h], [])
    assert best_cards.index(c_mult) < best_cards.index(c_ks) and best_cards.index(c_mult) < best_cards.index(c_kh)
    assert best_res.expected_score == 600.0  # +4 Mult before x2 Photograph: (20+5+5+10+10)*(2+4)*2 = 600

    # Bug 12: c_chariot falls back onto non-Steel/non-Glass enhanced cards; decide_in_round_consumable cleanly skips forced_selection
    st_con = _base_state(ante=1)
    st_con.hand = [_card(1, "King", "Spades", enhancement="m_mult"), _card(2, "2", "Hearts")]
    assert _pick_targets_for_consumable("c_chariot", 1, 1, st_con, {2}) == [1]

    st_con2 = _base_state(ante=8)
    st_con2.blind = BlindInfo(name="Cerulean Bell", key="bl_final_bell", chips_needed=100, boss=True)
    fc = _card(1, "Ace", "Spades")
    fc.forced_selection = True
    st_con2.hand = [fc, _card(2, "King", "Hearts")]
    st_con2.consumables = [ConsumableCard(index=1, key="c_chariot", name="The Chariot", set="Tarot", min_highlighted=1, max_highlighted=1, can_use=True)]
    assert decide_in_round_consumable(st_con2) is None
    st_con2.money = 20
    st_con2.consumables = [ConsumableCard(index=1, key="c_hermit", name="The Hermit", set="Tarot", min_highlighted=0, max_highlighted=0, can_use=True)]
    c_act = decide_in_round_consumable(st_con2)
    assert c_act is not None and c_act.action == "use"


def test_audit_batch1b_sim_and_solver_fixes() -> None:
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.solver.hand_solver import _build_crn_shuffles
    from balatro_ai.solver.shop_solver import evaluate_joker_value

    # 1. Chicot on bl_needle keeps 1x chips_needed; Luchador lowers bl_wall & restores hands
    c_need = HeadlessBalatroClient(seed="CHICOT_NEEDLE")
    c_need.start_run(deck="b_yellow", stake=1, seed="CHICOT_NEEDLE")
    c_need._blind_on_deck = "Boss"
    c_need._blind_choices["Boss"] = {"key": "bl_needle", "name": "The Needle", "chips_needed": 300, "state": "Select"}
    c_need._jokers = [JokerCard(index=1, key="j_chicot", name="Chicot", rarity=4)]
    st_need = c_need.select_blind()
    assert st_need.blind.disabled and st_need.blind.chips_needed == 300

    c_luch = HeadlessBalatroClient(seed="LUCH_WALL")
    c_luch.start_run(deck="b_yellow", stake=1, seed="LUCH_WALL")
    c_luch._blind_on_deck = "Boss"
    c_luch._blind_choices["Boss"] = {"key": "bl_wall", "name": "The Wall", "chips_needed": 1200, "state": "Select"}
    c_luch.select_blind()
    c_luch._jokers = [JokerCard(index=1, sort_id=901, key="j_luchador", name="Luchador", rarity=2, sell_cost=3)]
    c_luch._chips = 700.0
    st_luch = c_luch.sell_joker(1)
    assert st_luch.blind.chips_needed == 600 and st_luch.state_name == "ROUND_EVAL"

    # 2. Burglar + Brainstorm->Blueprint chain, j_hit_the_road reset, b_green $2/hand, j_space no double-score
    c_bg = HeadlessBalatroClient(seed="BURGLAR_GREEN")
    c_bg.start_run(deck="b_green", stake=1, seed="BURGLAR_GREEN")
    c_bg._jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_burglar", name="Burglar", rarity=2),
        JokerCard(index=3, key="j_brainstorm", name="Brainstorm", rarity=3),
        JokerCard(index=4, key="j_hit_the_road", name="Hit the Road", rarity=3, ability={"x_mult": 3.0}),
    ]
    st_bg = c_bg.select_blind()
    assert st_bg.hands_left == 13 and st_bg.discards_left == 0  # 4 + 3*3 = 13 hands
    c_bg._chips = float(c_bg._blind.chips_needed)
    c_bg._money = 10
    c_bg._finish_blind_win()
    assert c_bg._jokers[3].ability["x_mult"] == 1.0
    c_bg.cash_out()
    assert c_bg._money == 10 + 3 + 2 * 13  # blind $3 + Green Deck $2 * 13 hands

    # 3. _build_crn_shuffles does NOT shrink remaining_deck when filling hidden cards; Obelisk safe proof updates played
    st_hid = _base_state(ante=3)
    st_hid.hand = [_card(i + 1, "Ace" if i < 2 else "King", "Spades") for i in range(4)]
    st_hid.hand[0].hidden = True
    st_hid.remaining_deck = [_card(10 + i, "2", "Clubs") for i in range(6)]
    shufs = _build_crn_shuffles(st_hid, 4)
    assert all(len(pile) == 6 and 0 in hid_map for pile, hid_map in shufs)

    st_ob = _base_state(ante=5)
    st_ob.blind = BlindInfo(name="Small Blind", key="bl_small", chips_needed=100, boss=False)
    st_ob.hands_left = 2
    st_ob.hands["Pair"].played = 5
    st_ob.hands["High Card"].played = 4  # Next High Card brings it to 5 -> 2nd High Card resets Obelisk!
    st_ob.jokers = [
        JokerCard(index=1, key="j_obelisk", name="Obelisk", rarity=3, ability={"extra": 0.2, "x_mult": 5.0}),
        JokerCard(index=2, key="j_vagabond", name="Vagabond", rarity=3),
    ]
    st_ob.money = 0
    st_ob.hand = [_card(1, "2", "Clubs"), _card(2, "Ace", "Spades"), _card(3, "3", "Diamonds")]
    dec_ob = solve_hand(st_ob)
    assert "stall/farm" not in dec_ob.reason  # Playing High Card would reset Obelisk on follow-up High Card!

    # 4. shop_solver j_ticket key spelling & Credit Card swap budget
    st_tk = _base_state(ante=3, money=20)
    tk = JokerCard(index=1, key="j_ticket", name="Golden Ticket", rarity=1, sell_cost=2)
    assert evaluate_joker_value(tk, st_tk, price=0) > 15.0

    st_cc = _base_state(ante=3, money=-5)
    st_cc.bankrupt_at = -20
    st_cc.jokers = [JokerCard(index=1, key="j_credit_card", name="Credit Card", rarity=1, sell_cost=1, can_sell=True)]
    for idx_j in range(2, 6):
        st_cc.jokers.append(JokerCard(index=idx_j, key="j_blueprint", name="Blueprint", rarity=3, eternal=True, sell_cost=5))
    st_cc.shop_jokers = [ShopItem(index=1, sort_id=501, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    dec_cc = solve_shop(st_cc)
    assert not (dec_cc.action == "sell_joker" and dec_cc.index == 1)  # Avail cash 15 - 20 = -5 < 4!


def test_fake_win_guard_game_over_beats_won() -> None:
    from balatro_ai.client import BalatroClient

    st_over_both = GameState.from_dict({"state_name": "GAME_OVER", "won": True, "game_over": True, "ready": True})
    assert st_over_both.game_over is True and st_over_both.won is False

    st_over_name = GameState.from_dict({"state_name": "GAME_OVER", "won": True, "game_over": False, "ready": True})
    assert st_over_name.game_over is True and st_over_name.won is False

    st_real_win = GameState.from_dict({"state_name": "ROUND_EVAL", "won": True, "game_over": False, "ready": True})
    assert st_real_win.won is True and st_real_win.game_over is False

    cli = BalatroClient()
    fake_win = _base_state(ante=8)
    fake_win.state_name = "GAME_OVER"
    fake_win.won = True
    fake_win.game_over = True
    cli.get_state = lambda: fake_win  # type: ignore[method-assign]
    out_st = cli.wait_ready(timeout=1.0)
    assert out_st.game_over is True


def test_carbon_audit_15_solver_sim_and_bridge_fixes() -> None:
    from pathlib import Path
    from balatro_ai.client import BalatroClient
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable, solve_pack
    from balatro_ai.solver.shop_solver import (
        choose_verdant_leaf_sell,
        evaluate_joker_value,
        evaluate_pack_joker_swap,
    )

    # [P0-3] wait_ready returns immediately once st.won is True (bot_bridge.lua already gates won on G.OVERLAY_MENU ~= nil)
    lua_txt = Path("balatro_ai/mod/bot_bridge.lua").read_text(encoding="utf-8")
    assert "G.OVERLAY_MENU ~= nil" in lua_txt
    cli = BalatroClient()
    st_settled = _base_state(ante=9)
    st_settled.state_name = "ROUND_EVAL"
    st_settled.won = True
    st_settled.ready = False
    cli.get_state = lambda: st_settled  # type: ignore[method-assign]
    out_w = cli.wait_ready(timeout=1.0, poll_interval=0.001)
    assert out_w.won is True

    # [P0-4] Eternal Egg heavily penalized without Swashbuckler; 5/5 Buffoon Pack never sells into a 4/5 pack_skip
    st_et = _base_state(ante=4, money=20)
    et_egg = JokerCard(index=1, key="j_egg", name="Egg", rarity=1, eternal=True, cost=4, sell_cost=2)
    assert evaluate_joker_value(et_egg, st_et, price=4) < -15.0
    st_et.jokers = [
        JokerCard(index=i, key="j_joker", name="Joker", rarity=1, sell_cost=1, ability={"mult": 4})
        for i in range(1, 6)
    ]
    d_egg, _ = evaluate_pack_joker_swap(
        {"index": 1, "key": "j_egg", "name": "Egg", "rarity": 1, "set": "Joker", "eternal": True},
        st_et,
    )
    assert d_egg < 0.0

    # 5/5 Buffoon Pack with Red Card (min_accept=60 -> eff_min_45=35): mediocre upgrade (<35 score) must NOT sell!
    st_rc = _base_state(ante=4, money=20)
    st_rc.state_name = "BUFFOON_PACK"
    st_rc.pack_type = "BUFFOON_PACK"
    st_rc.jokers = [
        JokerCard(index=1, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=2, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 10}),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
    ]
    st_rc.pack_cards = [
        {"index": 1, "key": "j_abstract", "name": "Abstract Joker", "rarity": 1, "set": "Joker", "cost": 4, "can_select": False},
    ]
    act_rc = solve_pack(st_rc)
    if act_rc.action == "sell_joker":
        post_rc = _base_state(ante=4, money=22)
        post_rc.state_name = "BUFFOON_PACK"
        post_rc.pack_type = "BUFFOON_PACK"
        post_rc.jokers = [j for j in st_rc.jokers if j.index != act_rc.index]
        post_rc.pack_cards = [{**st_rc.pack_cards[0], "can_select": True}]
        assert solve_pack(post_rc).action == "pack_select"

    # [P1-3] Blackboard lethal guard blocks c_death red overwrite & c_tower Stone; full-slot c_death waits when discards > 0
    st_bb = _base_state(ante=4, money=10)
    st_bb.state_name = "SELECTING_HAND"
    st_bb.blind = BlindInfo(name="Small Blind", key="bl_small", chips_needed=200, boss=False)
    st_bb.hands_left = 2
    st_bb.discards_left = 0
    st_bb.jokers = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 20}),
        JokerCard(index=2, key="j_blackboard", name="Blackboard", rarity=2, ability={"extra": 3}),
    ]
    st_bb.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Clubs"),
        _card(3, "2", "Spades"),
        _card(4, "King", "Hearts"),  # Played in Pair+kickers or held? Play [1, 2, 4] leaves [3] black -> Blackboard 3x lethal!
    ]
    st_bb.consumables = [
        ConsumableCard(index=1, sort_id=201, key="c_death", name="Death", set="Tarot", min_highlighted=2, max_highlighted=2, can_use=True),
        ConsumableCard(index=2, sort_id=202, key="c_tower", name="The Tower", set="Tarot", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    assert decide_in_round_consumable(st_bb) is None

    st_full_d = _base_state(ante=4, money=10)
    st_full_d.state_name = "SELECTING_HAND"
    st_full_d.blind = BlindInfo(name="Big Blind", key="bl_big", chips_needed=8000, boss=False)
    st_full_d.hands_left = 4
    st_full_d.discards_left = 2
    st_full_d.consumable_slots = 2
    st_full_d.consumables = [
        ConsumableCard(index=1, sort_id=211, key="c_death", name="Death", set="Tarot", min_highlighted=2, max_highlighted=2, can_use=True),
        ConsumableCard(index=2, sort_id=212, key="c_mercury", name="Mercury", set="Planet", can_use=False),
    ]
    st_full_d.hand = [_card(1, "King", "Spades"), _card(2, "2", "Clubs"), _card(3, "4", "Hearts")]
    st_full_d.remaining_deck = [_card(10, "King", "Spades", enhancement="m_steel", edition="polychrome", seal="Red")]
    assert decide_in_round_consumable(st_full_d) is None

    # [P1-4] choose_verdant_leaf_sell respects hands_left=1, discards_left=0 in SELECTING_HAND
    st_vl1 = _base_state(deck="b_yellow", ante=8, money=20)
    st_vl1.state_name = "SELECTING_HAND"
    st_vl1.hands_left = 1
    st_vl1.discards_left = 0
    st_vl1.chips = 85000
    st_vl1.blind = BlindInfo(name="Verdant Leaf", key="bl_final_leaf", chips_needed=100000, boss=True, disabled=False)
    st_vl1.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=15, visible=True)
    st_vl1.jokers = [
        JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, ability={"extra": 2}),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2, ability={"extra": 2}),
        JokerCard(index=3, key="j_triboulet", name="Triboulet", rarity=4, sell_cost=10),
        JokerCard(index=4, key="j_egg", name="Egg", rarity=1, sell_cost=6),
    ]
    st_vl1.hand = [_card(1, "King", "Spades"), _card(2, "King", "Hearts"), _card(3, "2", "Clubs")]
    for hc in st_vl1.hand:
        hc.debuff = True
    for fc in st_vl1.full_deck:
        fc.debuff = True
    assert choose_verdant_leaf_sell(st_vl1) == 4

    # [P2-1] Amber Acorn Hand 1 still optimizes played card left-to-right order (PhotoChad face lead) while keeping joker_order=None
    st_ac = _base_state(ante=8, money=20)
    st_ac.state_name = "SELECTING_HAND"
    st_ac.hands_left = 1
    st_ac.discards_left = 0
    st_ac.blind = BlindInfo(name="Amber Acorn", key="bl_final_acorn", chips_needed=1000, boss=True, disabled=False)
    st_ac.jokers = [
        JokerCard(index=1, sort_id=301, key="j_photograph", name="Photograph", rarity=1, hidden=True, ability={"extra": 2}),
        JokerCard(index=2, sort_id=302, key="j_hanging_chad", name="Hanging Chad", rarity=1, hidden=True, ability={"extra": 2}),
    ]
    st_ac.known_jokers = [
        JokerCard(index=1, sort_id=301, key="j_photograph", name="Photograph", rarity=1, hidden=False, ability={"extra": 2}),
        JokerCard(index=2, sort_id=302, key="j_hanging_chad", name="Hanging Chad", rarity=1, hidden=False, ability={"extra": 2}),
    ]
    st_ac.hand = [
        _card(1, "9", "Spades"),
        _card(2, "10", "Diamonds"),
        _card(3, "Jack", "Clubs"),
        _card(4, "Queen", "Hearts"),
        _card(5, "King", "Spades", enhancement="m_glass"),
    ]
    dec_ac = solve_hand(st_ac)
    assert dec_ac.action == "play" and dec_ac.joker_order is None
    assert dec_ac.card_indices[0] == 5  # Glass King placed leftmost for Chad + Photograph!

    # [P1-1, P1-5, P2-2, P2-4] HeadlessBalatroClient 5 side-effect jokers, debuff refresh, free-tag sell_cost, Satellite, Faceless, Mr. Bones
    sim = HeadlessBalatroClient(seed="AUDIT_SIM_ALL")
    sim.start_run(deck="b_yellow", stake=1, seed="AUDIT_SIM_ALL")
    j_free = sim._add_joker("j_baron", edition="polychrome", cost=0)
    assert j_free is not None and j_free.sell_cost == 6  # (8 + 5) // 2 = 6, not 1!
    sim._jokers.clear()

    # Sixth Sense (not Blueprint-compatible) + Matador + Blueprint on bl_club
    sim._state_name = "SELECTING_HAND"
    sim._blind = BlindInfo(key="bl_club", name="The Club", boss=True, chips_needed=100000, disabled=False)
    sim._hands_left = 4
    sim._hands_played = 0
    sim._money = 10
    sim._consumable_slots = 3
    sim._jokers = [
        JokerCard(index=1, sort_id=401, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, sort_id=402, key="j_sixth_sense", name="Sixth Sense", rarity=2),
        JokerCard(index=3, sort_id=403, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=4, sort_id=404, key="j_matador", name="Matador", rarity=2),
    ]
    c6 = sim._make_card(6, "Clubs")
    c6.debuff = True
    sim._full_deck = [c6, sim._make_card(2, "Spades"), sim._make_card(3, "Hearts")]
    sim._draw_pile = []
    sim._hand = [c6, sim._full_deck[1], sim._full_deck[2]]
    sim._reindex_areas()
    sim.play([1])
    assert c6 not in sim._full_deck
    assert len(sim._consumables) == 1 and sim._consumables[0].set == "Spectral"  # Only 1 Spectral (Blueprint ignored)
    assert sim._money == 10 + 16  # Matador + Blueprint = $16 on debuffed Club play!

    # 8 Ball + Superposition + Seance
    sim._consumables.clear()
    sim._consumable_slots = 5
    sim._jokers = [
        JokerCard(index=1, sort_id=411, key="j_8_ball", name="8 Ball", rarity=1),
        JokerCard(index=2, sort_id=412, key="j_oops", name="Oops! All 6s", rarity=2),
        JokerCard(index=3, sort_id=413, key="j_oops", name="Oops! All 6s", rarity=2),
        JokerCard(index=4, sort_id=414, key="j_superposition", name="Superposition", rarity=1),
        JokerCard(index=5, sort_id=415, key="j_seance", name="Seance", rarity=2),
    ]
    c8 = sim._make_card(8, "Spades")
    sf_cards = [sim._make_card(r, "Spades") for r in (14, 13, 12, 11, 10)]
    sim._hand = [c8] + sf_cards
    sim._full_deck = list(sim._hand)
    sim._reindex_areas()
    sim.play([1])
    assert len(sim._consumables) == 1 and sim._consumables[0].set == "Tarot"
    sim.play([1, 2, 3, 4, 5])  # Royal / Straight Flush with Ace -> +1 Tarot (Superposition) + 1 Spectral (Seance)
    sets_after = [c.set for c in sim._consumables]
    assert sets_after.count("Tarot") == 2 and sets_after.count("Spectral") == 1

    # [P1-5] Tarot suit change mid-blind refreshes c.debuff immediately under bl_club
    sim._consumables.clear()
    sim._hands_left = 3
    ks = sim._make_card(13, "Spades")
    kc = sim._make_card(13, "Clubs")
    kc.debuff = True
    sim._hand = [ks, kc]
    sim._full_deck = [ks, kc]
    sim._reindex_areas()
    sim._add_consumable("c_moon")
    sim._add_consumable("c_world")
    sim.use_consumable(1, targets=[1])  # Spades -> Clubs on bl_club => debuff=True!
    assert ks.suit == "Clubs" and ks.debuff is True
    sim.use_consumable(1, targets=[2])  # Clubs -> Spades on bl_club => debuff=False!
    assert kc.suit == "Spades" and kc.debuff is False

    # [P2-4] Faceless + Blueprint ($10), Satellite unique planets ($1 not $2), Mr. Bones 0 blind_dollars
    sim._jokers = [
        JokerCard(index=1, sort_id=421, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, sort_id=422, key="j_faceless", name="Faceless Joker", rarity=1),
        JokerCard(index=3, sort_id=423, key="j_satellite", name="Satellite", rarity=2),
        JokerCard(index=4, sort_id=424, key="j_mr_bones", name="Mr. Bones", rarity=2),
    ]
    sim._money = 0
    sim._discards_left = 1
    sim._hand = [sim._make_card(13, "Spades"), sim._make_card(12, "Hearts"), sim._make_card(11, "Diamonds"), sim._make_card(2, "Spades")]
    sim._full_deck = list(sim._hand)
    sim._reindex_areas()
    sim.discard([1, 2, 3])
    assert sim._money == 10  # Faceless + Blueprint = $10
    sim._apply_consumable_effect("c_mercury")
    sim._apply_consumable_effect("c_mercury")  # Same planet used twice -> still 1 unique planet!
    sim._level_hand("High Card", 2)  # Non-planet level up (e.g. Space Joker) -> 0 planets!
    sim._money = 0
    sim._blind_on_deck = "Boss"
    sim._ante = 3
    sim._blind = BlindInfo(key="bl_club", name="The Club", boss=True, chips_needed=1000, disabled=False)
    sim._chips = 300.0  # >= 25% of 1000 for Mr. Bones!
    sim._hands_left = 1
    sim._discards_left = 0
    sim._hand = [sim._make_card(2, "Spades")]
    sim._reindex_areas()
    st_bones = sim.play([1])
    assert st_bones.state_name == "ROUND_EVAL"
    # Blind dollars = 0 (saved by Mr. Bones), hands_left = 0, Satellite = $1 (only c_mercury unique), interest = $0 -> total = $1!
    assert sim._round_eval_dollars == 1


def test_carbon_high_audit_p0_p1_unification_and_speed() -> None:
    import time
    from pathlib import Path
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.solver.consumable_solver import decide_shop_consumable, solve_pack
    from balatro_ai.solver.deck_sim import _fast_joker_order, simulate_blind_survival_prob
    from balatro_ai.solver.hand_solver import _rollout_remaining_blind
    from balatro_ai.solver.shop_solver import (
        _XMULT_KEYS,
        _MULT_KEYS,
        _is_legal_payment,
        _clone_state_with_mods,
        _project_state_to_ante8,
        evaluate_state_utility,
    )

    # [P0-1] solve_shop MUST NOT mutate state.hands[prim_hand].played in place!
    st_mut = _base_state(deck="b_yellow", ante=4, money=25)
    st_mut.state_name = "SHOP"
    st_mut.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=5, visible=True)
    st_mut.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 6000},
        "Big": {"state": "Upcoming", "chips_needed": 9000},
        "Boss": {"key": "bl_club", "state": "Upcoming", "chips_needed": 12000},
    }
    st_mut.jokers = [JokerCard(index=1, key="j_supernova", name="Supernova", rarity=1, sell_cost=2)]
    st_mut.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_banner", set="Joker", name="Banner", cost=5, rarity=1),
        ShopItem(index=2, sort_id=102, key="j_jolly", set="Joker", name="Jolly Joker", cost=4, rarity=1),
    ]
    _ = solve_shop(st_mut)
    assert st_mut.hands["Pair"].played == 5

    # [P0-2] Gate 3 models 8-3 Showdown Boss distribution (300k Violet Vessel risk), valuing Director's Cut / xMult even at ~160k additive ceiling!
    st_show = _base_state(deck="b_yellow", ante=6, money=45)
    st_show.stake = 1
    st_show.state_name = "SHOP"
    st_show.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_show.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_wall", "state": "Upcoming", "chips_needed": 80000},
    }
    st_show.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 45}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_show.shop_vouchers = [ShopItem(index=1, sort_id=201, key="v_directors_cut", set="Voucher", name="Director's Cut", cost=10)]
    dec_show = solve_shop(st_show)
    assert dec_show.action == "buy_voucher"

    # [P0-3] Open-slot (2/5) Buffoon Pack MUST select free DNA / Diet Cola / Invisible / Egg instead of pack_skip!
    for free_jk in ("j_dna", "j_diet_cola", "j_invisible", "j_egg", "j_luchador"):
        st_bp = _base_state(deck="b_yellow", ante=3, money=12)
        st_bp.state_name = "BUFFOON_PACK"
        st_bp.pack_type = "BUFFOON_PACK"
        st_bp.pack_choices_left = 1
        st_bp.joker_slots = 5
        st_bp.jokers = [
            JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 12}),
            JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        ]
        st_bp.pack_cards = [{"index": 1, "key": free_jk, "set": "Joker", "name": free_jk, "rarity": 2, "cost": 0, "sell_cost": 3, "can_select": True}]
        assert solve_pack(st_bp).action == "pack_select", f"Unexpectedly skipped free {free_jk} in 2/5 Buffoon Pack!"

    # [P0-4] 2-Step Knapsack order at $12 wallet with Hermit ($3) + Blueprint ($10) MUST execute Hermit FIRST!
    st_ord = _base_state(deck="b_yellow", ante=6, money=12)
    st_ord.stake = 1
    st_ord.state_name = "SHOP"
    st_ord.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=20, visible=True)
    st_ord.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_mouth", "state": "Upcoming", "chips_needed": 40000},
    }
    st_ord.jokers = list(st_show.jokers)
    st_ord.shop_jokers = [
        ShopItem(index=1, sort_id=301, key="c_hermit", set="Tarot", name="The Hermit", cost=3, can_buy_and_use=True),
        ShopItem(index=2, sort_id=302, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
    ]
    dec_ord = solve_shop(st_ord)
    assert dec_ord.action == "buy_and_use" and dec_ord.index == 1

    # [P0-5] 5/5 Eternal + 2/2 full consumables with no usable planets MUST NOT hallucinate CRN-mismatch VoI reroll!
    st_et5 = _base_state(deck="b_yellow", ante=5, money=40)
    st_et5.state_name = "SHOP"
    st_et5.joker_slots = 5
    st_et5.consumable_slots = 2
    st_et5.jokers = [
        JokerCard(index=i + 1, key="j_order" if i < 2 else "j_runner", name="Eternal", rarity=2, eternal=True, can_sell=False, ability={"Xmult": 3, "chips": 80})
        for i in range(5)
    ]
    st_et5.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", sell_cost=1),
        ConsumableCard(index=2, key="c_chariot", set="Tarot", name="Chariot", sell_cost=1),
    ]
    st_et5.hands["Straight"] = HandInfo(name="Straight", level=4, chips=120, mult=13, l_chips=30, l_mult=3, played=15, visible=True)
    st_et5.full_deck = st_et5.full_deck[:48]
    dec_et5 = solve_shop(st_et5)
    assert dec_et5.action != "reroll"

    # [P0-6] 8-2 before Verdant Leaf with 4 Eternal + 1 expired Perishable MUST keep sole sellable fodder!
    st_leaf = _base_state(deck="b_yellow", ante=8, money=2)
    st_leaf.stake = 8
    st_leaf.state_name = "SHOP"
    st_leaf.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Upcoming", "chips_needed": 400000},
    }
    st_leaf.jokers = [
        JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, eternal=True, can_sell=False),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, eternal=True, can_sell=False),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, eternal=True, can_sell=False),
        JokerCard(index=4, key="j_blueprint", name="Blueprint", rarity=3, eternal=True, can_sell=False),
        JokerCard(index=5, key="j_banner", name="Banner", rarity=1, perishable=True, perish_tally=0, debuff=True, sell_cost=2, can_sell=True),
    ]
    assert solve_shop(st_leaf).action == "next_round"

    # [P0-7] $0 cash + $1 victim swapping into $6 Credit Card MUST NOT pre-borrow -$20!
    st_cc = _base_state(ante=3, money=0)
    vict_cc = JokerCard(index=1, key="j_jolly", name="Jolly", rarity=1, sell_cost=1)
    cand_cc = JokerCard(index=1, key="j_credit_card", name="Credit Card", rarity=1, edition="polychrome", cost=6, sell_cost=3)
    st_cc.jokers = [vict_cc]
    after_cc = _clone_state_with_mods(st_cc, [cand_cc], money=0 + 1 - 6, vouchers=[])
    assert _is_legal_payment(st_cc, after_cc, 6, sold_joker=vict_cc) is False

    # [P0-8] 8-2 TAROT_PACK with Baseball Card + Blueprint + Uncommon Cloud 9 MUST NOT sell Cloud 9 for The Soul!
    st_bb_soul = _base_state(deck="b_yellow", ante=8, money=25)
    st_bb_soul.state_name = "TAROT_PACK"
    st_bb_soul.pack_type = "TAROT_PACK"
    st_bb_soul.pack_choices_left = 1
    st_bb_soul.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=30, visible=True)
    st_bb_soul.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_bb_soul.joker_slots = 5
    st_bb_soul.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, eternal=True, can_sell=False),
        JokerCard(index=2, key="j_baseball", name="Baseball Card", rarity=3, eternal=True, can_sell=False),
        JokerCard(index=3, key="j_constellation", name="Constellation", rarity=2, eternal=True, can_sell=False, ability={"x_mult": 2.4}),
        JokerCard(index=4, key="j_hologram", name="Hologram", rarity=2, eternal=True, can_sell=False, ability={"x_mult": 2.0}),
        JokerCard(index=5, key="j_cloud_9", name="Cloud 9", rarity=2, sell_cost=3, can_sell=True),
    ]
    st_bb_soul.pack_cards = [
        {"index": 1, "key": "c_soul", "set": "Spectral", "name": "The Soul", "can_select": True},
        {"index": 2, "key": "c_mercury", "set": "Planet", "name": "Mercury", "can_select": True},
    ]
    assert solve_pack(st_bb_soul).action != "sell_joker"

    # [P1-1..7] Active The Fool on shelf is bought/used; 8-1 Campfire 3.0x preserved; Needle 25k NOT falsely rerolled;
    #           ready Invisible sold to duplicate Blueprint; Flower Pot ordered AFTER Green Joker!
    st_fool = _base_state(deck="b_yellow", ante=4, money=20)
    st_fool.state_name = "SHOP"
    st_fool.last_tarot_planet = "c_hermit"
    st_fool.shop_jokers = [ShopItem(index=1, sort_id=401, key="c_fool", set="Tarot", name="The Fool", cost=3, can_buy_and_use=True)]
    dec_fool = solve_shop(st_fool)
    assert dec_fool.action in ("buy_and_use", "buy_joker") and dec_fool.index == 1

    st_cf = _base_state(deck="b_yellow", ante=8, money=25)
    st_cf.state_name = "SHOP"
    st_cf.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_bell", "state": "Upcoming", "chips_needed": 100000},
    }
    st_cf.jokers = [JokerCard(index=1, key="j_campfire", name="Campfire", rarity=3, ability={"x_mult": 3.0})]
    proj_cf, _, _ = _project_state_to_ante8(st_cf, "Pair", 1, 1)
    assert float(proj_cf.jokers[0].ability.get("x_mult", 1.0)) >= 3.0

    st_need = _base_state(deck="b_yellow", ante=5, money=30)
    st_need.stake = 1
    st_need.state_name = "BLIND_SELECT"
    st_need.blind_on_deck = "Boss"
    st_need.vouchers = ["v_directors_cut"]
    st_need.boss_rerolled = False
    st_need.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=25, visible=True)
    st_need.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 40}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2}),
    ]
    st_need.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 11000},
    }
    assert solve_blind_select(st_need).action == "select_blind"

    st_inv_ready = _base_state(deck="b_yellow", ante=6, money=15)
    st_inv_ready.state_name = "SHOP"
    st_inv_ready.joker_slots = 5
    st_inv_ready.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, eternal=True, can_sell=False),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, eternal=True, can_sell=False, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=3, key="j_invisible", name="Invisible Joker", rarity=3, sell_cost=4, can_sell=True, ability={"invis_rounds": 2, "extra": 2}),
    ]
    dec_inv_r = solve_shop(st_inv_ready)
    assert dec_inv_r.action == "sell_joker" and dec_inv_r.index == 3

    fp_ord = _fast_joker_order(
        [
            JokerCard(index=1, key="j_flower_pot", name="Flower Pot", rarity=2, ability={"extra": 3}),
            JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 35}),
        ],
        _XMULT_KEYS,
        _MULT_KEYS,
    )
    assert [j.key for j in fp_ord] == ["j_green_joker", "j_flower_pot"]

    # [P1 Unification]
    # (a) 8-2 at $247 cash in Arcana Pack picks Death (copying Steel card) over $20 Hermit!
    st_p247 = _base_state(deck="b_yellow", ante=8, money=247)
    st_p247.state_name = "TAROT_PACK"
    st_p247.pack_type = "TAROT_PACK"
    st_p247.pack_choices_left = 1
    st_p247.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_p247.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_p247.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 50}),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2}),
    ]
    st_p247.hand = st_p247.full_deck[:8]
    for idx_h, ch in enumerate(st_p247.hand, start=1):
        ch.index = idx_h
    st_p247.hand[0].enhancement = "m_steel"
    st_p247.pack_cards = [
        {"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "min_highlighted": 0, "max_highlighted": 0, "can_select": True},
        {"index": 2, "key": "c_death", "set": "Tarot", "name": "Death", "min_highlighted": 2, "max_highlighted": 2, "can_select": True},
    ]
    dec_p247 = solve_pack(st_p247)
    assert dec_p247.action == "pack_select" and dec_p247.index == 2

    # (b) Mega Arcana Pack (choose=2) with plain hand + [Death, Chariot] picks Chariot FIRST so Death copies the new Steel card!
    st_mega = _base_state(deck="b_yellow", ante=5, money=25)
    st_mega.state_name = "TAROT_PACK"
    st_mega.pack_type = "TAROT_PACK"
    st_mega.pack_choices_left = 2
    st_mega.jokers = list(st_p247.jokers)
    st_mega.full_deck = _base_state(deck="b_yellow", ante=5, money=25).full_deck
    st_mega.hand = st_mega.full_deck[:8]
    for idx_h, ch in enumerate(st_mega.hand, start=1):
        ch.index = idx_h
    st_mega.pack_cards = [
        {"index": 1, "key": "c_death", "set": "Tarot", "name": "Death", "min_highlighted": 2, "max_highlighted": 2, "can_select": True},
        {"index": 2, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "min_highlighted": 1, "max_highlighted": 1, "can_select": True},
    ]
    dec_mega = solve_pack(st_mega)
    assert dec_mega.action == "pack_select" and dec_mega.index == 2

    # (c) Held Hermit at $10 defers when $3 Temperance (+$18 sell value) is on the shop shelf!
    st_def = _base_state(deck="b_yellow", ante=4, money=10)
    st_def.state_name = "SHOP"
    st_def.jokers = [
        JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=14),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=4, ability={"mult": 15}),
    ]
    st_def.consumables = [ConsumableCard(index=1, key="c_hermit", set="Tarot", name="The Hermit", can_use=True, sell_cost=1)]
    st_def.shop_jokers = [ShopItem(index=1, sort_id=501, key="c_temperance", set="Tarot", name="Temperance", cost=3, can_buy_and_use=True)]
    assert decide_shop_consumable(st_def) is None

    # (d) solve_blind_select with Burglar + Supernova plays Ante 5 Big Blind instead of skipping for tag_negative!
    st_burg = _base_state(deck="b_yellow", ante=5, money=25)
    st_burg.state_name = "BLIND_SELECT"
    st_burg.blind_on_deck = "Big"
    st_burg.jokers = [
        JokerCard(index=1, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2}),
    ]
    st_burg.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=35, visible=True)
    st_burg.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Select", "chips_needed": 16500, "tag_key": "tag_negative"},
        "Boss": {"key": "bl_mouth", "state": "Upcoming", "chips_needed": 22000},
    }
    assert solve_blind_select(st_burg).action == "select_blind"

    # [Cross-layer] hand_solver cross-shuffle ability={} reset, Burglar vs Needle = 4 hands, bot_bridge pack guard, & <120ms speed!
    st_hs = _base_state(deck="b_yellow", ante=2, money=10)
    st_hs.state_name = "SELECTING_HAND"
    st_hs.hands_left = 4
    st_hs.discards_left = 2
    st_hs.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=5000, boss=False)
    st_hs.jokers = [JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={})]
    st_hs.hand = st_hs.full_deck[:8]
    rem_pile = st_hs.full_deck[8:30]
    _, _, mean_1, _, _ = _rollout_remaining_blind(st_hs, "discard", None, (0, 1), [(list(rem_pile), {})], "Pair", st_hs.jokers)
    _, _, mean_8, _, _ = _rollout_remaining_blind(st_hs, "discard", None, (0, 1), [(list(rem_pile), {}) for _ in range(8)], "Pair", st_hs.jokers)
    assert abs(mean_8 - mean_1) < 1e-6

    c_bn = HeadlessBalatroClient(seed="BURG_NEEDLE_TEST")
    c_bn.start_run(deck="b_yellow", stake=1, seed="BURG_NEEDLE_TEST")
    c_bn._add_joker("j_burglar")
    c_bn._blind_on_deck = "Boss"
    c_bn._blind_choices["Boss"] = {"key": "bl_needle", "name": "The Needle", "chips_needed": 600, "state": "Select"}
    st_bn = c_bn.select_blind()
    assert st_bn.hands_left == 4

    lua_src = Path("balatro_ai/mod/bot_bridge.lua").read_text(encoding="utf-8")
    assert "TAROT_PACK" in lua_src and "is_shop_or_pack" in lua_src

    st_spd = _base_state(deck="b_yellow", ante=6, money=55)
    st_spd.state_name = "SHOP"
    st_spd.joker_slots = 5
    st_spd.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 24}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
    ]
    st_spd.shop_jokers = [
        ShopItem(index=1, sort_id=601, key="j_photograph", set="Joker", name="Photograph", cost=5, rarity=1),
        ShopItem(index=2, sort_id=602, key="c_hermit", set="Tarot", name="The Hermit", cost=3, can_buy_and_use=True),
    ]
    st_spd.shop_boosters = [
        ShopItem(index=1, sort_id=603, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4),
        ShopItem(index=2, sort_id=604, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4),
    ]
    st_spd.shop_vouchers = [ShopItem(index=1, sort_id=605, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)]
    _ = solve_shop(st_spd)  # warm up cache/imports
    st_spd.money = 54
    t0 = time.perf_counter()
    _ = solve_shop(st_spd)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 140.0, f"solve_shop too slow: {dt_ms:.1f} ms"


def test_live80_22_losses_six_unified_modules() -> None:
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_shop_consumable, solve_pack
    from balatro_ai.solver.deck_sim import simulate_blind_survival_prob, simulate_lineup_stats
    from balatro_ai.solver.shop_solver import (
        _MULT_KEYS,
        _XMULT_KEYS,
        _project_state_to_ante8,
    )

    # --- Module 1 (P0-1): Live G.pack_cards `can_sell=False` + Ante 1 0->1 Joker Flush smoothness (#01,#03,#07,#09,#13,#18,#21) ---
    for free_key in ("j_brainstorm", "j_constellation", "j_golden", "j_lusty_joker", "j_cloud_9"):
        st_a1p = _base_state(deck="b_yellow", ante=1, money=10)
        st_a1p.stake = 1
        st_a1p.state_name = "BUFFOON_PACK"
        st_a1p.pack_type = "BUFFOON_PACK"
        st_a1p.pack_choices_left = 1
        st_a1p.joker_slots = 5
        st_a1p.jokers = []
        st_a1p.blind_choices = {
            "Small": {"state": "Defeated", "chips_needed": 300},
            "Big": {"state": "Upcoming", "chips_needed": 450},
            "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 600},
        }
        st_a1p.pack_cards = [
            {
                "index": 1,
                "key": free_key,
                "set": "Joker",
                "name": free_key,
                "rarity": 3 if free_key == "j_brainstorm" else (2 if free_key in ("j_constellation", "j_cloud_9") else 1),
                "cost": 0,
                "sell_cost": 4 if free_key == "j_brainstorm" else 2,
                "can_sell": False,  # Authentic Balatro.exe G.pack_cards serialization!
                "can_select": True,
            }
        ]
        dec_a1p = solve_pack(st_a1p)
        assert dec_a1p.action == "pack_select", f"Skipped free {free_key} in Ante 1 0-joker Buffoon Pack!"

    # Ante 1 naked survival vs 600-chip suit-debuff Boss (`bl_window`) chases the 3 live suits instead of debuffed Diamonds!
    st_win = _base_state(deck="b_yellow", ante=1, money=10)
    st_win.stake = 1
    p_win, _, mean_win, _ = simulate_blind_survival_prob(
        st_win, [], 600.0, "Pair", _XMULT_KEYS, _MULT_KEYS, n_samples=8,
        boss_blind=BlindInfo(key="bl_window", name="The Window", chips_needed=600, boss=True),
    )
    assert p_win >= 0.55 and mean_win >= 580.0

    # --- Module 2 (P0-2): Pre-Boss crisis spend-down (#05,#22) + Campfire fueling (#14,#20) + Free reroll before Pack (#12) ---
    # (2a) #22: 5-2 shop before 5-3 The Wall (44,000), $15 cash, ~38k knife-edge additive lineup + $8 Mega Arcana Pack on shelf
    st_w22 = _base_state(deck="b_yellow", ante=5, money=15)
    st_w22.stake = 1
    st_w22.state_name = "SHOP"
    st_w22.reroll_cost = 20  # Isolate booster decision cleanly
    st_w22.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=22, visible=True)
    st_w22.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Defeated", "chips_needed": 16500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 44000},
    }
    st_w22.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_runner", name="Runner", rarity=1, sell_cost=2, ability={"extra": {"chips": 30}}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 17}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2, ability={"extra": 3}),
        JokerCard(index=5, key="j_misprint", name="Misprint", edition="foil", rarity=1, sell_cost=2, ability={"extra": {"min": 0, "max": 23}}),
    ]
    st_w22.shop_boosters = [
        ShopItem(index=1, sort_id=701, key="p_arcana_mega_1", set="Booster", name="Mega Arcana Pack", cost=8),
    ]
    dec_w22 = solve_shop(st_w22)
    assert dec_w22.action == "buy_booster" and dec_w22.index == 1

    # (2b) #14 / #20: Pre-Boss shop with $36 cash + Campfire (1.25x) buys $3 off-hand Planet to sell for +0.25x!
    st_cf20 = _base_state(deck="b_yellow", ante=6, money=36)
    st_cf20.stake = 1
    st_cf20.state_name = "SHOP"
    st_cf20.reroll_cost = 18
    st_cf20.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
    st_cf20.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Defeated", "chips_needed": 30000},
        "Boss": {"key": "bl_mark", "name": "The Mark", "state": "Upcoming", "chips_needed": 40000},
    }
    st_cf20.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, eternal=True, can_sell=False, ability={"mult": 22}),
        JokerCard(index=3, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, eternal=True, can_sell=False, ability={"x_mult": 1.25}),
    ]
    st_cf20.joker_slots = 3
    st_cf20.shop_jokers = [
        ShopItem(index=1, sort_id=711, key="c_neptune", set="Planet", name="Neptune", cost=3, can_buy_and_use=True),
    ]
    dec_cf_buy = solve_shop(st_cf20)
    assert dec_cf_buy.action == "buy_joker" and dec_cf_buy.index == 1
    st_cf20.money = 33
    st_cf20.shop_jokers = []
    st_cf20.consumables = [ConsumableCard(index=1, key="c_neptune", set="Planet", name="Neptune", can_use=True, sell_cost=1)]
    dec_cf_sell = decide_shop_consumable(st_cf20)
    assert dec_cf_sell is not None and dec_cf_sell.action == "sell"

    # (2c) #12: $9 wallet with `free_rerolls=1` (Chaos) + $6 Jumbo Buffoon Pack on shelf takes $0 reroll FIRST!
    st_ch12 = _base_state(deck="b_yellow", ante=3, money=9)
    st_ch12.stake = 1
    st_ch12.state_name = "SHOP"
    st_ch12.free_rerolls = 1
    st_ch12.reroll_cost = 5
    st_ch12.joker_slots = 5
    st_ch12.jokers = [
        JokerCard(index=1, key="j_chaos", name="Chaos the Clown", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2),
    ]
    st_ch12.shop_boosters = [
        ShopItem(index=1, sort_id=721, key="p_buffoon_jumbo_1", set="Booster", name="Jumbo Buffoon Pack", cost=6),
    ]
    assert solve_shop(st_ch12).action == "reroll"

    # --- Module 3 (P0-3): `v_hieroglyph` late/Straight guard (#09,#10,#19) + `7-3 The Ox` pre-spend & reroll (#08,#09,#15) ---
    # (3a) #09: Inside Ante 8 (8-1 defeated), NEVER buy `v_hieroglyph`!
    st_h8 = _base_state(deck="b_yellow", ante=8, money=30)
    st_h8.stake = 1
    st_h8.state_name = "SHOP"
    st_h8.reroll_cost = 25
    st_h8.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 100000},
    }
    st_h8.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 35}),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3}}),
    ]
    st_h8.shop_vouchers = [ShopItem(index=1, sort_id=731, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10)]
    assert solve_shop(st_h8).action != "buy_voucher"

    # (3b) #15: 7-2 shop before 7-3 The Ox (where Pair is most_played_poker_hand) with $72 cash spends down instead of hoarding!
    st_ox7 = _base_state(deck="b_yellow", ante=7, money=72)
    st_ox7.stake = 1
    st_ox7.state_name = "SHOP"
    st_ox7.reroll_cost = 5
    st_ox7.targets = {"most_played_poker_hand": "Pair"}
    st_ox7.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=30, visible=True)
    st_ox7.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 35000},
        "Big": {"state": "Defeated", "chips_needed": 52500},
        "Boss": {"key": "bl_ox", "name": "The Ox", "state": "Upcoming", "chips_needed": 70000},
    }
    st_ox7.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 32}),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    assert solve_shop(st_ox7).action == "reroll"
    # And if owning Director's Cut with $45 at 7-3 BLIND_SELECT, rerolls The Ox to save $35!
    st_ox_bs = _base_state(deck="b_yellow", ante=7, money=45)
    st_ox_bs.stake = 1
    st_ox_bs.state_name = "BLIND_SELECT"
    st_ox_bs.blind_on_deck = "Boss"
    st_ox_bs.vouchers = ["v_directors_cut"]
    st_ox_bs.targets = {"most_played_poker_hand": "Pair"}
    st_ox_bs.hands["Pair"] = st_ox7.hands["Pair"]
    st_ox_bs.jokers = list(st_ox7.jokers)
    st_ox_bs.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_ox", "name": "The Ox", "state": "Select", "chips_needed": 70000},
    }
    assert solve_blind_select(st_ox_bs).action == "reroll_boss"

    # --- Module 4 (P1-1): Psychic 5-card Half-Joker zeroing (#10), pre-A8 Mr. Bones (#16), Photo+Chad (#17), Burglar+Burnt (#02), Crimson Heart (#15) ---
    # (4a) #10: Before `bl_psychic` (even with `name=""` & `debuff={}`), Half Joker gives 0 Mult on 5-card hands and is swapped for Abstract Joker!
    st_psy = _base_state(deck="b_yellow", ante=7, money=20)
    st_psy.stake = 1
    st_psy.state_name = "SHOP"
    st_psy.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=12, visible=True)
    st_psy.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 35000},
        "Big": {"state": "Defeated", "chips_needed": 52500},
        "Boss": {"key": "bl_psychic", "name": "", "state": "Upcoming", "chips_needed": 70000},
    }
    st_psy.joker_slots = 5
    st_psy.jokers = [
        JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, eternal=True, can_sell=False, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, eternal=True, can_sell=False, ability={"Xmult": 2}),
    ]
    st_psy.shop_jokers = [
        ShopItem(index=1, sort_id=741, key="j_abstract", set="Joker", name="Abstract Joker", cost=4, rarity=1, ability={"extra": 3}),
    ]
    dec_psy = solve_shop(st_psy)
    assert dec_psy.action == "sell_joker" and dec_psy.index == 1 and dec_psy.buy_after_sell_key == "j_abstract"

    # (4b) #16: Right before lethal 7-3 The Needle (35,000), NEVER sell Holo Mr. Bones when scoring ~12,000 (>= 25% = 8,750)!
    st_bones7 = _base_state(deck="b_yellow", ante=7, money=10)
    st_bones7.stake = 1
    st_bones7.state_name = "SHOP"
    st_bones7.reroll_cost = 15
    st_bones7.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_bones7.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 35000},
        "Big": {"state": "Defeated", "chips_needed": 52500},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 35000},
    }
    st_bones7.joker_slots = 5
    st_bones7.jokers = [
        JokerCard(index=1, key="j_mr_bones", name="Mr. Bones", rarity=2, edition="holo", sell_cost=3),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, eternal=True, can_sell=False, ability={"mult": 25}),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, eternal=True, can_sell=False, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, eternal=True, can_sell=False, ability={"Xmult": 2}),
    ]
    st_bones7.shop_jokers = [
        ShopItem(index=1, sort_id=751, key="j_banner", set="Joker", name="Banner", cost=5, rarity=1),
    ]
    assert solve_shop(st_bones7).action != "sell_joker"

    # (4c) #17: Pair Lv10 + Photograph + Hanging Chad (8x on face pair!) MUST NOT swap Photograph out for Foil Mad Joker!
    st_pc17 = _base_state(deck="b_yellow", ante=6, money=12)
    st_pc17.stake = 1
    st_pc17.state_name = "SHOP"
    st_pc17.reroll_cost = 15
    st_pc17.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=30, visible=True)
    st_pc17.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 80000},
    }
    st_pc17.joker_slots = 5
    st_pc17.jokers = [
        JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, eternal=True, can_sell=False, ability={"Xmult": 2}),
    ]
    st_pc17.shop_jokers = [
        ShopItem(index=1, sort_id=761, key="j_mad", set="Joker", name="Mad Joker", edition="foil", cost=6, rarity=1, ability={"t_mult": 10}),
    ]
    assert solve_shop(st_pc17).action != "sell_joker"

    # (4d) #02: Burglar sets discards=0, so Burnt Joker gets 0 projected Pair level-ups!
    st_bb02 = _base_state(deck="b_yellow", ante=3, money=10)
    st_bb02.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=10, visible=True)
    st_bb02.jokers = [
        JokerCard(index=1, key="j_burglar", name="Burglar", rarity=2),
        JokerCard(index=2, key="j_burnt", name="Burnt Joker", rarity=3),
    ]
    proj_bb02, _, _ = _project_state_to_ante8(st_bb02, "Pair", dev_rounds=10, shops_left=5)
    assert proj_bb02.hands["Pair"].level <= 5  # Only passive shop planet ~0.6, NOT +8.5 Burnt levels!

    # (4e) #15: Crimson Heart (`bl_final_heart`) with 5 jokers actually rotates debuff onto slot 5 (`j_cavendish`)!
    st_ch5 = _base_state(deck="b_yellow", ante=8, money=10)
    st_ch5.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1),
        JokerCard(index=2, key="j_jolly", name="Jolly", rarity=1),
        JokerCard(index=3, key="j_sly", name="Sly", rarity=1),
        JokerCard(index=4, key="j_green_joker", name="Green", rarity=1, ability={"mult": 20}),
        JokerCard(index=5, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 10}}),
    ]
    m_clean, _ = simulate_lineup_stats(st_ch5, st_ch5.jokers, "Pair", _XMULT_KEYS, _MULT_KEYS, n_samples=4, boss_blind=None)
    m_heart, _ = simulate_lineup_stats(
        st_ch5, st_ch5.jokers, "Pair", _XMULT_KEYS, _MULT_KEYS, n_samples=4,
        boss_blind=BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=100000, boss=True),
    )
    assert m_heart < m_clean * 0.90

    # --- Module 5 (P1-2): Combat tactics on The Mark 5x`??` + Seeing Double (#20), The House (#06), and DNA vs The Wall (#03) ---
    # (5a) #20: 6-3 The Mark with D=0, H=2, 1 visible '2D' + 5 face-down `??` cards plays the 5 `??` cards (guaranteed TwoPair/Trips/FH)!
    st_m20 = _base_state(deck="b_yellow", ante=6, money=10)
    st_m20.state_name = "SELECTING_HAND"
    st_m20.hands_left = 2
    st_m20.discards_left = 0
    st_m20.chips = 22000
    st_m20.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=40000, boss=True)
    st_m20.jokers = [
        JokerCard(index=1, key="j_runner", name="Runner", rarity=1, ability={"extra": {"chips": 60}}),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, edition="polychrome", ability={"mult": 4}),
        JokerCard(index=3, key="j_seeing_double", name="Seeing Double", rarity=2, ability={"extra": 2}),
    ]
    st_m20.hand = [
        PlayingCard(index=1, rank="2", rank_id=2, suit="Diamonds", base_chips=2, hidden=False),
        PlayingCard(index=2, hidden=True),
        PlayingCard(index=3, hidden=True),
        PlayingCard(index=4, hidden=True),
        PlayingCard(index=5, hidden=True),
        PlayingCard(index=6, hidden=True),
    ]
    st_m20.remaining_deck = [c for c in st_m20.full_deck if not c.is_face()][:20]
    dec_m20 = solve_hand(st_m20)
    assert dec_m20.action == "play" and len(dec_m20.card_indices) >= 4

    # (5b) #06: 5-3 The House Hand 1 (all 8 cards `??`, D=3) discards 5 `??` cards instead of blind-playing!
    st_h06 = _base_state(deck="b_yellow", ante=5, money=10)
    st_h06.state_name = "SELECTING_HAND"
    st_h06.hands_left = 4
    st_h06.discards_left = 3
    st_h06.blind = BlindInfo(key="bl_house", name="The House", chips_needed=22000, boss=True)
    st_h06.jokers = [
        JokerCard(index=1, key="j_abstract", name="Abstract", rarity=1, ability={"extra": 3}),
        JokerCard(index=2, key="j_jolly", name="Jolly", rarity=1),
    ]
    st_h06.hand = [PlayingCard(index=i + 1, hidden=True) for i in range(8)]
    st_h06.remaining_deck = list(st_h06.full_deck[:36])
    dec_h06 = solve_hand(st_h06)
    assert dec_h06.action == "discard" and len(dec_h06.card_indices) == 5

    # (5c) #03: 2-3 The Wall (3,200) Hand 1 with DNA + plain unenhanced cards MUST NOT waste Hand 1 playing a 1-card plain High Card!
    st_dna3 = _base_state(deck="b_yellow", ante=2, money=4)
    st_dna3.state_name = "SELECTING_HAND"
    st_dna3.hands_left = 4
    st_dna3.hands_played = 0
    st_dna3.discards_left = 0
    st_dna3.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=3200, boss=True)
    st_dna3.jokers = [
        JokerCard(index=1, key="j_dna", name="DNA", rarity=3),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1),
        JokerCard(index=3, key="j_zany", name="Zany Joker", rarity=1),
    ]
    st_dna3.hand = [
        PlayingCard(index=1, rank="Queen", rank_id=12, suit="Spades", base_chips=10),
        PlayingCard(index=2, rank="10", rank_id=10, suit="Hearts", base_chips=10),
        PlayingCard(index=3, rank="10", rank_id=10, suit="Clubs", base_chips=10),
        PlayingCard(index=4, rank="10", rank_id=10, suit="Diamonds", base_chips=10),
        PlayingCard(index=5, rank="7", rank_id=7, suit="Spades", base_chips=7),
        PlayingCard(index=6, rank="7", rank_id=7, suit="Hearts", base_chips=7),
        PlayingCard(index=7, rank="4", rank_id=4, suit="Clubs", base_chips=4),
        PlayingCard(index=8, rank="2", rank_id=2, suit="Diamonds", base_chips=2),
    ]
    st_dna3.remaining_deck = list(st_dna3.full_deck[8:36])
    dec_dna3 = solve_hand(st_dna3)
    assert dec_dna3.action == "play" and len(dec_dna3.card_indices) >= 3

    # --- Module 6 (P2-1): Ante 1 `tag_boss` unified onto `U(s)` — plays 1-1 Small instead of skipping vs 600-chip suit boss (#03,#06,#09) ---
    st_tb1 = _base_state(deck="b_yellow", ante=1, money=14)
    st_tb1.stake = 1
    st_tb1.state_name = "BLIND_SELECT"
    st_tb1.blind_on_deck = "Small"
    st_tb1.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 300, "tag_key": "tag_boss"},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 450},
        "Boss": {"key": "bl_window", "name": "The Window", "state": "Upcoming", "chips_needed": 600},
    }
    assert solve_blind_select(st_tb1).action == "select_blind"


def test_v2_audit_and_10_losses_four_modules() -> None:
    from pathlib import Path
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_shop_consumable, solve_pack
    from balatro_ai.solver.deck_sim import _build_traj_cache_key, simulate_lineup_stats
    from balatro_ai.solver.shop_solver import (
        _MULT_KEYS,
        _XMULT_KEYS,
        _clone_state_with_mods,
        _count_pillars,
        _project_state_to_ante8,
    )

    # --- Module A: [P0-1] Joker Stencil `liq_st` protection & standalone `sell_fodder` shop cleanup (#02, #09) ---
    st_sten = _base_state(deck="b_yellow", ante=6, money=10)
    st_sten.stake = 1
    st_sten.state_name = "BUFFOON_PACK"
    st_sten.pack_type = "BUFFOON_PACK"
    st_sten.joker_slots = 5
    st_sten.hands["High Card"] = HandInfo(name="High Card", level=10, chips=105, mult=10, l_chips=10, l_mult=1, played=25, visible=True)
    st_sten.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 20000},
    }
    st_sten.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=4, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4, ability={"x_mult": 2.0}),
    ]
    st_sten.pack_cards = [
        {"index": 1, "key": "j_flash", "set": "Joker", "name": "Flash Card", "rarity": 2, "sell_cost": 2, "can_sell": False, "can_select": True, "ability": {"mult": 0}},
    ]
    # Must NOT grab 0-mult Flash Card into slot 5 when Stencil is giving 2x!
    assert solve_pack(st_sten).action == "pack_skip"

    # And if 0-mult Flash Card IS already clogging slot 5 in SHOP (#09), `sell_fodder` immediately sells it to restore 2x Stencil!
    st_sten_shop = _clone_state_with_mods(
        st_sten,
        list(st_sten.jokers) + [JokerCard(index=5, key="j_flash", name="Flash Card", rarity=2, sell_cost=2, ability={"mult": 0})],
        money=10,
        vouchers=[],
    )
    st_sten_shop.state_name = "SHOP"
    st_sten_shop.reroll_cost = 15
    dec_sten_clean = solve_shop(st_sten_shop)
    assert dec_sten_clean.action == "sell_joker" and dec_sten_clean.index == 5

    # [P1-2] `campfire_cycle` buy -> sell handoff MUST NOT deadlock on `_held_consumable_combat_bonus` (even at 8-2)!
    st_cf8 = _base_state(deck="b_yellow", ante=8, money=12)
    st_cf8.stake = 1
    st_cf8.state_name = "SHOP"
    st_cf8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Upcoming", "chips_needed": 100000},
    }
    st_cf8.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 25}),
        JokerCard(index=3, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.5}),
    ]
    st_cf8.consumables = [ConsumableCard(index=1, key="c_empress", set="Tarot", name="The Empress", sell_cost=1, can_use=False)]
    act_cf = decide_shop_consumable(st_cf8)
    assert act_cf is not None and act_cf.action == "sell" and act_cf.index == 1

    # [P1-7] `_clone_state_with_mods` syncs `joker_slots` when adding a Negative joker!
    st_neg0 = _base_state(deck="b_yellow", ante=4, money=20)
    st_neg0.joker_slots = 5
    st_neg1 = _clone_state_with_mods(
        st_neg0,
        [JokerCard(index=1, key="j_jolly", name="Jolly", rarity=1, edition="negative", sell_cost=3)],
        money=20,
        vouchers=[],
    )
    assert st_neg1.joker_slots == 6

    # --- Module B: [P0-2] Red Card skip-addiction cap (#06) & Needle-compatible VoI reroll probe ---
    st_rc6 = _base_state(deck="b_yellow", ante=5, money=14)
    st_rc6.stake = 1
    st_rc6.state_name = "SHOP"
    st_rc6.reroll_cost = 15
    st_rc6.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=15, visible=True)
    st_rc6.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_club", "state": "Upcoming", "chips_needed": 22000},
    }
    st_rc6.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_red_card", name="Red Card", edition="holo", rarity=1, sell_cost=3, ability={"mult": 36}),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
    ]
    st_rc6.shop_boosters = [
        ShopItem(index=1, sort_id=801, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4),
    ]
    # Must preserve interest seed below $25 instead of draining cash on Standard Pack for flat Red Card mult!
    assert solve_shop(st_rc6).action == "next_round"

    # --- Module C: [P0-3] `m_wild` vs `m_gold` cache isolation, `j_oops` scaling, `Flower Pot` (#10), & `Ancient` (#03) ---
    st_hash = _base_state(deck="b_yellow", ante=3, money=10)
    d_wild = [ PlayingCard(index=c.index, sort_id=c.sort_id, rank=c.rank, rank_id=c.rank_id, suit=c.suit, base_chips=c.base_chips, enhancement=("m_wild" if i == 0 else c.enhancement)) for i, c in enumerate(st_hash.full_deck) ]
    d_gold = [ PlayingCard(index=c.index, sort_id=c.sort_id, rank=c.rank, rank_id=c.rank_id, suit=c.suit, base_chips=c.base_chips, enhancement=("m_gold" if i == 0 else c.enhancement)) for i, c in enumerate(st_hash.full_deck) ]
    k_wild = _build_traj_cache_key(st_hash, [], d_wild, "Flush", _XMULT_KEYS, _MULT_KEYS, 4, 0, 0.0, None, None, None, None)
    k_gold = _build_traj_cache_key(st_hash, [], d_gold, "Flush", _XMULT_KEYS, _MULT_KEYS, 4, 0, 0.0, None, None, None, None)
    assert k_wild != k_gold

    # `j_oops` (`Oops! All 6s`) doubles `Bloodstone` trigger rate in `deck_sim`!
    st_oops = _base_state(deck="b_checkered", ante=5, money=20)
    st_oops.probabilities_normal = 1.0
    j_bs = [JokerCard(index=1, key="j_bloodstone", name="Bloodstone", rarity=2, sell_cost=3)]
    j_bs_oops = j_bs + [JokerCard(index=2, key="j_oops", name="Oops! All 6s", rarity=2, sell_cost=3)]
    m_no_oops, _ = simulate_lineup_stats(st_oops, j_bs, "Flush", _XMULT_KEYS, _MULT_KEYS, n_samples=8)
    m_with_oops, _ = simulate_lineup_stats(st_oops, j_bs_oops, "Flush", _XMULT_KEYS, _MULT_KEYS, n_samples=8)
    assert m_with_oops > m_no_oops * 1.25

    # `Flower Pot` (#10) has 0 xMult pillar credit on Pair without Splash, and 1 with Splash or Two Pair!
    fp_j = [JokerCard(index=1, key="j_flower_pot", name="Flower Pot", rarity=2, ability={"extra": 3})]
    assert _count_pillars(fp_j, "Pair", ante=5, state=st_hash)["xmult"] == 0
    assert _count_pillars(fp_j, "Two Pair", ante=5, state=st_hash)["xmult"] == 1

    # `The Idol` (#08) on a 52-card rainbow deck does NOT project lucky 1-round `idol_rank`/`idol_suit` into Ante 8!
    st_idol = _base_state(deck="b_yellow", ante=5, money=20)
    st_idol.targets = {"idol_rank": "Ace", "idol_suit": "Spades"}
    st_idol.jokers = [JokerCard(index=1, key="j_idol", name="The Idol", rarity=2)]
    proj_id, _, _ = _project_state_to_ante8(st_idol, "Pair", dev_rounds=8, shops_left=4)
    assert proj_id.targets.get("idol_rank") == "NONE"

    # `Ancient Joker` + `Hanging Chad` (#03) switches primary hand to `Flush` and MUST NOT be sold for a 0-stack Holo Green Joker!
    st_anc = _base_state(deck="b_yellow", ante=6, money=8)
    st_anc.stake = 1
    st_anc.state_name = "SHOP"
    st_anc.reroll_cost = 15
    st_anc.targets = {"ancient_suit": "Hearts"}
    st_anc.hands["Flush"] = HandInfo(name="Flush", level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=8, visible=True)
    st_anc.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_pillar", "name": "The Pillar", "state": "Upcoming", "chips_needed": 40000},
    }
    st_anc.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=3, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, eternal=True, can_sell=False, ability={"extra": {"mult": 15}}),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, eternal=True, can_sell=False, ability={"mult": 9}),
        JokerCard(index=5, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_anc.shop_jokers = [
        ShopItem(index=1, sort_id=821, key="j_green_joker", set="Joker", name="Green Joker", edition="holo", cost=6, rarity=1, ability={"mult": 0}),
    ]
    assert solve_shop(st_anc).action != "sell_joker"

    # --- Module D: [P1-6] The Fish Hand-1 face-up discard (#07), The House 5-card flip w/ Ramen (#10), & Lua anti-hang ---
    st_fish7 = _base_state(deck="b_yellow", ante=6, money=10)
    st_fish7.state_name = "SELECTING_HAND"
    st_fish7.hands_left = 4
    st_fish7.discards_left = 3
    st_fish7.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=40000, boss=True)
    st_fish7.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_fish7.jokers = [
        JokerCard(index=1, key="j_square", name="Square", rarity=1, ability={"extra": {"chips": 64}}),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1),
        JokerCard(index=3, key="j_fortune_teller", name="Fortune Teller", rarity=1, ability={"mult": 18}),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, ability={"x_mult": 1.6}),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, ability={"x_mult": 1.89}),
    ]
    st_fish7.hand = [
        PlayingCard(index=1, rank="Ace", rank_id=14, suit="Hearts", base_chips=11),
        PlayingCard(index=2, rank="Queen", rank_id=12, suit="Clubs", base_chips=10),
        PlayingCard(index=3, rank="10", rank_id=10, suit="Spades", base_chips=10),
        PlayingCard(index=4, rank="8", rank_id=8, suit="Diamonds", base_chips=8),
        PlayingCard(index=5, rank="7", rank_id=7, suit="Hearts", base_chips=7),
        PlayingCard(index=6, rank="6", rank_id=6, suit="Spades", base_chips=6),
        PlayingCard(index=7, rank="4", rank_id=4, suit="Clubs", base_chips=4),
        PlayingCard(index=8, rank="2", rank_id=2, suit="Diamonds", base_chips=2),
    ]
    st_fish7.remaining_deck = list(st_fish7.full_deck[8:40])
    dec_fish7 = solve_hand(st_fish7)
    assert dec_fish7.action == "discard"

    # The House (#10) with Ramen and 8 `??` cards STILL flips full 5 `??` cards instead of partial 2 `??` cards!
    st_house10 = _base_state(deck="b_yellow", ante=6, money=54)
    st_house10.state_name = "SELECTING_HAND"
    st_house10.hands_left = 4
    st_house10.discards_left = 3
    st_house10.blind = BlindInfo(key="bl_house", name="The House", chips_needed=40000, boss=True)
    st_house10.jokers = list(st_fish7.jokers)
    st_house10.hand = [PlayingCard(index=i + 1, hidden=True) for i in range(8)]
    st_house10.remaining_deck = list(st_house10.full_deck[:36])
    dec_house10 = solve_hand(st_house10)
    assert dec_house10.action == "discard" and len(dec_house10.card_indices) == 5

    lua_src = Path("balatro_ai/mod/bot_bridge.lua").read_text(encoding="utf-8")
    assert "settle_frames >= 25" in lua_src
    assert 'cons.key == "c_aura"' in lua_src
    assert "SMODS_BOOSTER_OPENED" in lua_src


def test_v3_14_losses_five_unified_modules() -> None:
    """Verify all 5 unified root-cause modules from the v3 14-loss forensic postmortem."""
    from pathlib import Path
    from balatro_ai.runner import _find_luchador_sell_index
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.shop_solver import _luchador_identifiable_on_acorn, solve_blind_select

    # --- Module 1: Showdown Boss reroll mixture (#06), deferred pre-Boss reroll (#13), & Amber Acorn Luchador (#01) ---
    st_ac6 = _base_state(deck="b_yellow", ante=8, money=28)
    st_ac6.stake = 1
    st_ac6.state_name = "BLIND_SELECT"
    st_ac6.blind_on_deck = "Small"
    st_ac6.vouchers = ["v_directors_cut"]
    st_ac6.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=25, visible=True)
    st_ac6.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 50000},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 100000},
    }
    st_ac6.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_swashbuckler", name="Swashbuckler", edition="foil", rarity=1, sell_cost=4, ability={"mult": 12}),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 52}),
        JokerCard(index=5, key="j_wily", name="Wily Joker", edition="polychrome", rarity=1, sell_cost=4),
    ]
    # Must NOT reroll an already-beatable Amber Acorn into a 25% Violet Vessel (300k)!
    assert solve_blind_select(st_ac6).action == "select_blind"

    # Non-Ante-8 counter-boss reroll (#13) defers from Small Blind until Boss Blind
    st_nd13 = _base_state(deck="b_yellow", ante=5, money=38)
    st_nd13.stake = 1
    st_nd13.state_name = "BLIND_SELECT"
    st_nd13.blind_on_deck = "Small"
    st_nd13.vouchers = ["v_directors_cut"]
    st_nd13.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 11000},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 22000},
    }
    st_nd13.jokers = [JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1, sell_cost=2)]
    assert solve_blind_select(st_nd13).action == "select_blind"
    st_nd13.blind_on_deck = "Boss"
    assert solve_blind_select(st_nd13).action == "reroll_boss"

    # Amber Acorn face-down Luchador identifiability & runner sell index (#01)
    j_ambig = [
        JokerCard(index=1, key="j_luchador", name="Luchador", rarity=2, sell_cost=2, can_sell=True),
        JokerCard(index=2, key="j_abstract", name="Abstract", rarity=1, sell_cost=2, can_sell=True),
    ]
    assert _luchador_identifiable_on_acorn(j_ambig) is False
    j_uniq_known = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, can_sell=True),
        JokerCard(index=2, key="j_luchador", name="Luchador", rarity=2, sell_cost=2, can_sell=True),
        JokerCard(index=3, key="j_obelisk", name="Obelisk", edition="polychrome", rarity=3, sell_cost=6, can_sell=True),
    ]
    assert _luchador_identifiable_on_acorn(j_uniq_known) is True
    st_ac_live = _base_state(ante=8, money=10)
    st_ac_live.state_name = "SELECTING_HAND"
    st_ac_live.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=100000, boss=True, disabled=False)
    st_ac_live.known_jokers = j_uniq_known
    st_ac_live.jokers = [
        JokerCard(index=1, hidden=True, edition="polychrome", sell_cost=6, can_sell=True),
        JokerCard(index=2, hidden=True, edition=None, sell_cost=5, can_sell=True),
        JokerCard(index=3, hidden=True, edition=None, sell_cost=2, can_sell=True),
    ]
    assert _find_luchador_sell_index(st_ac_live) == 3

    # --- Module 2: Obelisk play-count sync (#09) & Crimson Heart Hand-1 Ramen preservation (#04) ---
    st_ob9 = _base_state(deck="b_yellow", ante=7, money=14)
    st_ob9.state_name = "SELECTING_HAND"
    st_ob9.hands_left = 4
    st_ob9.discards_left = 2
    st_ob9.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=70000, boss=True, disabled=True)
    st_ob9.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=6, visible=True)
    st_ob9.hands["High Card"] = HandInfo(name="High Card", level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=6, visible=True)
    st_ob9.hands["Two Pair"] = HandInfo(name="Two Pair", level=2, chips=40, mult=3, l_chips=20, l_mult=1, played=6, visible=True)
    st_ob9.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=1, visible=True)
    st_ob9.jokers = [
        JokerCard(index=1, key="j_abstract", name="Abstract", rarity=1, ability={"mult": 15}),
        JokerCard(index=2, key="j_obelisk", name="Obelisk", edition="holo", rarity=3, ability={"extra": 0.2, "x_mult": 3.4}),
    ]
    # Hand has Two Pair (Ks + 9s) AND 4 Spades: playing Two Pair/Pair/High Card resets Obelisk (6 -> 7 > 6), so discard to complete Spade Flush!
    st_ob9.hand = [
        _card(1, "King", "Spades"),
        _card(2, "King", "Hearts"),
        _card(3, "9", "Spades"),
        _card(4, "9", "Diamonds"),
        _card(5, "Ace", "Spades"),
        _card(6, "Jack", "Spades"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Hearts"),
    ]
    st_ob9.remaining_deck = [_card(20 + i, r, "Spades") for i, r in enumerate(("10", "8", "7", "6", "5", "3"))] + list(st_ob9.full_deck[:20])
    dec_ob9 = solve_hand(st_ob9)
    assert dec_ob9.action == "discard"

    # Crimson Heart (#04): Stuntman debuffed on Hand 1 (H=4, D=3) with Ramen — must PLAY High Card immediately instead of burning Ramen discards!
    st_ch4 = _base_state(deck="b_yellow", ante=8, money=5)
    st_ch4.state_name = "SELECTING_HAND"
    st_ch4.hands_left = 4
    st_ch4.discards_left = 3
    st_ch4.hand_size = 6
    st_ch4.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=100000, boss=True, disabled=False)
    st_ch4.hands["High Card"] = HandInfo(name="High Card", level=5, chips=55, mult=5, l_chips=10, l_mult=1, played=35, visible=True)
    st_ch4.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, debuff=True),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, ability={"x_mult": 1.96, "extra": 0.01}),
        JokerCard(index=5, key="j_blackboard", name="Blackboard", rarity=2),
    ]
    st_ch4.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "King", "Clubs"),
        _card(3, "10", "Spades"),
        _card(4, "8", "Clubs"),
        _card(5, "5", "Spades"),
        _card(6, "3", "Clubs"),
    ]
    st_ch4.remaining_deck = [_card(30 + i, "King", "Spades") for i in range(20)]
    dec_ch4 = solve_hand(st_ch4)
    assert dec_ch4.action == "play"

    # --- Module 3: White-Stake Madness rejection (#02), Card Sharp retention (#14), & CRN Glass Standard Pack (#05) ---
    st_mad2 = _base_state(deck="b_yellow", ante=1, money=14)
    st_mad2.stake = 1
    st_mad2.state_name = "SHOP"
    st_mad2.reroll_cost = 50
    st_mad2.jokers = []
    st_mad2.shop_jokers = [ShopItem(index=1, sort_id=951, key="j_madness", set="Joker", name="Madness", cost=7, rarity=2)]
    assert solve_shop(st_mad2).action != "buy_joker"

    st_cs14 = _base_state(deck="b_yellow", ante=2, money=6)
    st_cs14.stake = 1
    st_cs14.state_name = "SHOP"
    st_cs14.reroll_cost = 50
    st_cs14.jokers = [
        JokerCard(index=1, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=3, key="j_zany", name="Zany Joker", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=4, key="j_joker", name="Joker", rarity=1, sell_cost=1, eternal=True, can_sell=False),
        JokerCard(index=5, key="j_banner", name="Banner", rarity=1, sell_cost=2, eternal=True, can_sell=False),
    ]
    st_cs14.shop_jokers = [ShopItem(index=1, sort_id=952, key="j_todo_list", set="Joker", name="To Do List", cost=4, rarity=1)]
    assert solve_shop(st_cs14).action != "sell_joker"

    # Standard Pack Glass card (#05) before 300k Violet Vessel is selected via deck-size-invariant CRN!
    st_pk5 = _base_state(deck="b_yellow", ante=8, money=15)
    st_pk5.stake = 1
    st_pk5.state_name = "SMODS_BOOSTER_OPENED"
    st_pk5.pack_type = "STANDARD_PACK"
    st_pk5.pack_choices_left = 1
    st_pk5.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=30, visible=True)
    st_pk5.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_pk5.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_square", name="Square", rarity=1, sell_cost=2, ability={"extra": {"chips": 88}}),
        JokerCard(index=4, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=5, key="j_onyx_agate", name="Onyx Agate", rarity=2, sell_cost=3),
    ]
    st_pk5.pack_cards = [
        {"index": 1, "set": "Enhanced", "rank": "King", "rank_id": 13, "suit": "Clubs", "base_chips": 10, "enhancement": "m_glass", "can_select": True},
        {"index": 2, "set": "Default", "rank": "3", "rank_id": 3, "suit": "Hearts", "base_chips": 3, "enhancement": "none", "can_select": True},
    ]
    dec_pk5 = solve_pack(st_pk5)
    assert dec_pk5.action == "pack_select" and dec_pk5.index == 1

    # --- Module 4: $105 idle hoard VoI reroll (#03) & The Order Pair preservation (#03) ---
    st_rr3 = _base_state(deck="b_yellow", ante=7, money=105)
    st_rr3.stake = 1
    st_rr3.state_name = "SHOP"
    st_rr3.reroll_cost = 6
    st_rr3.jokers = [
        JokerCard(index=1, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_pareidolia", name="Pareidolia", edition="holo", rarity=2, sell_cost=4),
        JokerCard(index=3, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_order", name="The Order", edition="foil", rarity=3, sell_cost=5),
    ]
    assert solve_shop(st_rr3).action == "reroll"

    st_ord3 = _base_state(deck="b_yellow", ante=7, money=97)
    st_ord3.state_name = "SELECTING_HAND"
    st_ord3.hands_left = 4
    st_ord3.discards_left = 3
    st_ord3.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=35000, boss=False)
    st_ord3.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=25, visible=True)
    st_ord3.jokers = list(st_rr3.jokers)
    st_ord3.hand = [
        _card(1, "King", "Spades"),
        _card(2, "King", "Hearts"),
        _card(3, "10", "Clubs"),
        _card(4, "9", "Diamonds"),
        _card(5, "8", "Spades"),
        _card(6, "6", "Hearts"),
        _card(7, "3", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    st_ord3.remaining_deck = list(st_ord3.full_deck[:36])
    # Must NOT discard away the made King Pair chasing a gutshot Straight!
    dec_ord3 = solve_hand(st_ord3)
    if dec_ord3.action == "discard":
        assert 1 not in dec_ord3.card_indices and 2 not in dec_ord3.card_indices

    # --- Module 5: Shoot the Moon blocked into revealed The Plant (#10) & v_hieroglyph blocked at A5 (#11) ---
    st_pl10 = _base_state(deck="b_yellow", ante=6, money=12)
    st_pl10.stake = 1
    st_pl10.state_name = "SHOP"
    st_pl10.reroll_cost = 50
    st_pl10.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 40000},
    }
    st_pl10.jokers = [
        JokerCard(index=1, key="j_mime", name="Mime", edition="foil", rarity=2, sell_cost=4, eternal=True, can_sell=False),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=3, key="j_abstract", name="Abstract", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2, eternal=True, can_sell=False),
        JokerCard(index=5, key="j_banner", name="Banner", rarity=1, sell_cost=2),
    ]
    st_pl10.shop_jokers = [ShopItem(index=1, sort_id=961, key="j_shoot_the_moon", set="Joker", name="Shoot the Moon", cost=4, rarity=1)]
    assert solve_shop(st_pl10).action != "sell_joker"

    st_hi11 = _base_state(deck="b_yellow", ante=5, money=35)
    st_hi11.stake = 1
    st_hi11.state_name = "SHOP"
    st_hi11.reroll_cost = 50
    st_hi11.jokers = [JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 24})]
    st_hi11.shop_vouchers = [ShopItem(index=1, sort_id=962, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10)]
    assert solve_shop(st_hi11).action != "buy_voucher"

    lua_src_v4 = Path("balatro_ai/mod/bot_bridge.lua").read_text(encoding="utf-8")
    assert "hidden = true,\n            can_sell = can_sell," in lua_src_v4


def test_v4_8_losses_five_unified_modules() -> None:
    """Verify all 5 unified modules addressing the 8 v4 live benchmark losses."""
    from pathlib import Path
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable, solve_pack
    from balatro_ai.solver.hand_solver import _keep_value, solve_hand
    from balatro_ai.solver.shop_solver import _eval_blind_survival, solve_blind_select, solve_shop

    # --- M1: Paid-Pack Non-Skip Dominance & Ante 1 Flush Opening Smoothness (W3 G1, W7 G2, W4 G3) ---
    st_w3 = _base_state(deck="b_yellow", ante=1, money=10)
    st_w3.stake = 1
    st_w3.state_name = "PLANET_PACK"
    st_w3.pack_type = "PLANET_PACK"
    st_w3.pack_choices_left = 2
    st_w3.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"state": "Upcoming", "chips_needed": 450},
        "Boss": {"key": "bl_goad", "name": "The Goad", "state": "Upcoming", "chips_needed": 600},
    }
    st_w3.jokers = [JokerCard(index=1, key="j_faceless", name="Faceless Joker", rarity=1, sell_cost=2)]
    st_w3.pack_cards = [
        {"index": 1, "key": "c_venus", "set": "Planet", "name": "Venus", "can_select": True},
        {"index": 2, "key": "c_mercury", "set": "Planet", "name": "Mercury", "can_select": True},
        {"index": 3, "key": "c_jupiter", "set": "Planet", "name": "Jupiter", "can_select": True},
        {"index": 4, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True},
        {"index": 5, "key": "c_earth", "set": "Planet", "name": "Earth", "can_select": True},
    ]
    dec_w3 = solve_pack(st_w3)
    assert dec_w3.action == "pack_select" and dec_w3.index in (2, 3, 5)

    st_aura = _base_state(deck="b_yellow", ante=7, money=3)
    st_aura.stake = 1
    st_aura.state_name = "SPECTRAL_PACK"
    st_aura.pack_type = "SPECTRAL_PACK"
    st_aura.hand = [_card(1, "Ace", "Spades"), _card(2, "King", "Clubs"), _card(3, "7", "Hearts")]
    st_aura.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 64}}),
        JokerCard(index=3, key="j_smeared", name="Smeared Joker", edition="holo", rarity=2, sell_cost=4),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 36}),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
    ]
    st_aura.pack_cards = [
        {"index": 1, "key": "c_aura", "set": "Spectral", "name": "Aura", "min_highlighted": 1, "max_highlighted": 1, "can_select": True},
        {"index": 2, "key": "c_soul", "set": "Spectral", "name": "The Soul", "min_highlighted": 0, "max_highlighted": 0, "can_select": False},
    ]
    dec_aura = solve_pack(st_aura)
    assert dec_aura.action in ("pack_select", "sell_joker")

    lua_src_v5 = Path("balatro_ai/mod/bot_bridge.lua").read_text(encoding="utf-8")
    assert "is_smods_pack" in lua_src_v5 and "needs_hand" in lua_src_v5

    # --- M2: Cerulean Bell Legal Forced-Selection Tarots & Simulation Physics (W5 G6) ---
    st_bell = _base_state(deck="b_yellow", ante=8, money=5)
    st_bell.stake = 1
    st_bell.state_name = "SELECTING_HAND"
    st_bell.hand_size = 6
    st_bell.hands_left = 2
    st_bell.discards_left = 1
    st_bell.chips = 50432
    st_bell.blind = BlindInfo(name="Cerulean Bell", key="bl_final_bell", chips_needed=100000, boss=True)
    st_bell.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=16, visible=True)
    st_bell.jokers = [
        JokerCard(index=1, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=3),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    c_forced = _card(4, "8", "Spades")
    c_forced.forced_selection = True
    st_bell.hand = [
        _card(1, "Queen", "Clubs"),
        _card(2, "Jack", "Spades"),
        _card(3, "10", "Clubs"),
        c_forced,
        _card(5, "4", "Clubs"),
        _card(6, "Ace", "Hearts"),
    ]
    st_bell.consumables = [
        ConsumableCard(index=1, key="c_strength", name="Strength", set="Tarot", min_highlighted=1, max_highlighted=2, can_use=True)
    ]
    cact_bell = decide_in_round_consumable(st_bell)
    assert cact_bell is not None and cact_bell.action == "use" and cact_bell.targets == [4, 3]

    bell_info = BlindInfo(name="Cerulean Bell", key="bl_final_bell", chips_needed=160000, boss=True)
    _, mean_bell_on, _ = _eval_blind_survival(st_bell, 160000.0, "Pair", boss_blind=bell_info, n_samples=8, is_ante8_final=True)
    _, mean_bell_off, _ = _eval_blind_survival(st_bell, 160000.0, "Pair", boss_blind=None, n_samples=8, is_ante8_final=True)
    assert mean_bell_off >= mean_bell_on

    # --- M3: The Mouth Locked-Flush Pseudo-Discard & Ancient+Onyx Retention (W7 G2, W1 G8) ---
    st_mouth = _base_state(deck="b_yellow", ante=7, money=30)
    st_mouth.stake = 1
    st_mouth.state_name = "SELECTING_HAND"
    st_mouth.hand_size = 9
    st_mouth.hands_left = 3
    st_mouth.discards_left = 0
    st_mouth.chips = 27846
    st_mouth.blind = BlindInfo(name="The Mouth", key="bl_mouth", chips_needed=70000, boss=True, only_hand="Flush")
    st_mouth.hands["Flush"] = HandInfo(name="Flush", level=12, chips=200, mult=26, l_chips=15, l_mult=2, played=19, visible=True)
    st_mouth.hands["Flush"].played_this_round = 1
    st_mouth.jokers = [
        JokerCard(index=1, key="j_walkie_talkie", name="Walkie Talkie", rarity=1),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1),
    ]
    st_mouth.hand = [
        _card(1, "Ace", "Diamonds"),
        _card(2, "9", "Hearts"),
        _card(3, "6", "Hearts"),
        _card(4, "3", "Hearts"),
        _card(5, "2", "Hearts"),
        _card(6, "Queen", "Spades"),
        _card(7, "8", "Diamonds"),
        _card(8, "4", "Clubs"),
        _card(9, "3", "Spades"),
    ]
    st_mouth.remaining_deck = (
        [c for c in st_mouth.full_deck if c.suit == "Hearts"][-6:]
        + [c for c in st_mouth.full_deck if c.suit == "Clubs"][:10]
        + [c for c in st_mouth.full_deck if c.suit == "Diamonds"][:10]
    )
    dec_mouth = solve_hand(st_mouth)
    assert dec_mouth.action == "play"
    # Must NOT throw away the 4 Hearts (indices 2, 3, 4, 5) on a 0-score debuffed hand!
    for h_idx in (2, 3, 4, 5):
        assert h_idx not in dec_mouth.card_indices

    st_anc = _base_state(deck="b_yellow", ante=3, money=0)
    st_anc.targets = {"ancient_suit": "Clubs"}
    st_anc.jokers = [
        JokerCard(index=1, key="j_onyx_agate", name="Onyx Agate", rarity=2),
        JokerCard(index=2, key="j_ancient", name="Ancient Joker", rarity=3),
        JokerCard(index=3, key="j_photograph", name="Photograph", rarity=1),
    ]
    assert _keep_value(_card(1, "King", "Clubs"), st_anc) >= 35.0

    # --- M4: Pre-Boss Overstock Guard (W4 G3) & Ante 8 Low-Cash Boss Reroll Deferral (W7 G5) ---
    st_wall = _base_state(deck="b_yellow", ante=7, money=16)
    st_wall.stake = 1
    st_wall.state_name = "SHOP"
    st_wall.reroll_cost = 5
    st_wall.blind_on_deck = "Boss"
    st_wall.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 35000},
        "Big": {"state": "Defeated", "chips_needed": 52500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 140000},
    }
    st_wall.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=9, visible=True)
    st_wall.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_smeared", name="Smeared Joker", edition="holo", rarity=2, sell_cost=4),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 40}),
        JokerCard(index=4, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 95, "chip_mod": 5}}),
    ]
    st_wall.shop_vouchers = [ShopItem(index=1, sort_id=971, key="v_overstock_norm", set="Voucher", name="Overstock", cost=10)]
    assert solve_shop(st_wall).action != "buy_voucher"

    st_a8_low = _base_state(deck="b_yellow", ante=8, money=12)
    st_a8_low.stake = 1
    st_a8_low.state_name = "BLIND_SELECT"
    st_a8_low.blind_on_deck = "Small"
    st_a8_low.vouchers = ["v_directors_cut"]
    st_a8_low.boss_rerolled = False
    st_a8_low.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 50000},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_a8_low.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, ability={"mult": 20}),
        JokerCard(index=3, key="j_stencil", name="Joker Stencil", rarity=2),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2),
    ]
    assert solve_blind_select(st_a8_low).action == "select_blind"

    # --- M5: Sparse Held-Rank Tail-Risk Enabler Purchase (W2 G2 $43 0-Queen Brick) ---
    st_stm = _base_state(deck="b_yellow", ante=4, money=43)
    st_stm.stake = 1
    st_stm.state_name = "SHOP"
    st_stm.reroll_cost = 50
    st_stm.vouchers = ["v_seed_money"]
    st_stm.interest_cap = 50
    st_stm.blind_on_deck = "Big"
    st_stm.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 5000},
        "Big": {"state": "Upcoming", "chips_needed": 7500},
        "Boss": {"key": "bl_tooth", "name": "The Tooth", "state": "Upcoming", "chips_needed": 10000},
    }
    st_stm.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_mime", name="Mime", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_todo_list", name="To Do List", edition="foil", rarity=1, sell_cost=3),
        JokerCard(index=5, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50}),
    ]
    st_stm.shop_jokers = [ShopItem(index=1, sort_id=981, key="c_chariot", set="Tarot", name="The Chariot", cost=3)]
    st_stm.shop_boosters = [ShopItem(index=1, sort_id=982, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4)]
    dec_stm = solve_shop(st_stm)
    assert dec_stm.action in ("buy_joker", "buy_booster")


def test_v5_6_losses_five_unified_modules() -> None:
    """Verify all 5 unified v6 upgrades derived from the 6 White-Stake v5 losses."""
    import copy
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_shop_consumable, infer_primary_hand_and_suit, solve_pack
    from balatro_ai.solver.joker_order import (
        choose_acorn_slot_order,
        filter_acorn_assignments_after_play,
        init_acorn_assignments,
        permute_acorn_assignments,
    )
    from balatro_ai.solver.shop_solver import solve_shop

    # 1. Loss #1 (W1 G1 $45 at A6 R16 Big Blind): must NOT leave shop with $45 & Jumbo Celestial Pack ($6) unopened on razor-thin Campfire 1.25x!
    st_cf45 = _base_state(deck="b_yellow", ante=6, money=45)
    st_cf45.stake = 1
    st_cf45.state_name = "SHOP"
    st_cf45.reroll_cost = 5
    st_cf45.blind_on_deck = "Big"
    st_cf45.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_wheel", "name": "The Wheel", "state": "Upcoming", "chips_needed": 40000},
    }
    st_cf45.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=18, visible=True)
    st_cf45.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=9, visible=True)
    st_cf45.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=2, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3, ability={"extra": {"mult": 2, "dollars": 5}}),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.25}),
    ]
    st_cf45.shop_boosters = [ShopItem(index=1, sort_id=901, key="p_celestial_jumbo_1", set="Booster", name="Jumbo Celestial Pack", cost=6)]
    dec_cf45 = solve_shop(st_cf45)
    assert dec_cf45.action in ("buy_booster", "reroll"), f"Expected pre-blind prep with $45, got {dec_cf45}"

    # 2. Loss #2 (W6 G6): Held High Priestess / Emperor with Campfire MUST be USED (spawns 2 cards = +0.50x + $2), NEVER sold unused!
    st_hp = _base_state(deck="b_yellow", ante=6, money=13)
    st_hp.stake = 1
    st_hp.state_name = "SHOP"
    st_hp.consumable_slots = 2
    st_hp.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.0}),
    ]
    st_hp.consumables = [
        ConsumableCard(index=1, sort_id=801, key="c_high_priestess", set="Tarot", name="The High Priestess", sell_cost=1, can_use=True)
    ]
    cdec_hp = decide_shop_consumable(st_hp)
    assert cdec_hp is not None and cdec_hp.action == "use", f"Expected using High Priestess for 2 cards, got {cdec_hp}"

    # 3. Loss #3 (W7 G9): White-Stake A1 R1 with Telescope & Pair Lv1 must NOT pick Madness over normal joker;
    #    and at A6 R14 before Small Blind with Madness + Telescope, must open $4 Celestial Pack over feeding $5 Space Joker!
    st_mad_a1 = _base_state(deck="b_yellow", ante=1, money=8)
    st_mad_a1.stake = 1
    st_mad_a1.state_name = "BUFFOON_PACK"
    st_mad_a1.pack_type = "BUFFOON_PACK"
    st_mad_a1.vouchers = ["v_telescope"]
    st_mad_a1.pack_cards = [
        {"index": 1, "key": "j_8_ball", "set": "Joker", "name": "8 Ball", "rarity": 1, "sell_cost": 2, "can_select": True},
        {"index": 2, "key": "j_madness", "set": "Joker", "name": "Madness", "rarity": 2, "sell_cost": 3, "ability": {"x_mult": 1.0}, "can_select": True},
    ]
    pdec_mad = solve_pack(st_mad_a1)
    assert not (pdec_mad.action == "pack_select" and pdec_mad.index == 2), f"Should not pick Lv1 White-Stake Madness: {pdec_mad}"

    st_mad_a6 = _base_state(deck="b_yellow", ante=6, money=15)
    st_mad_a6.stake = 1
    st_mad_a6.state_name = "SHOP"
    st_mad_a6.vouchers = ["v_telescope"]
    st_mad_a6.blind_on_deck = "Small"
    st_mad_a6.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 40000},
    }
    st_mad_a6.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_mad_a6.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=3, key="j_madness", name="Madness", rarity=2, sell_cost=3, ability={"x_mult": 5.0}),
    ]
    st_mad_a6.shop_jokers = [ShopItem(index=1, sort_id=911, key="j_space", set="Joker", name="Space Joker", cost=5, rarity=2)]
    st_mad_a6.shop_boosters = [ShopItem(index=1, sort_id=912, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4)]
    dec_mad_a6 = solve_shop(st_mad_a6)
    assert dec_mad_a6.action == "buy_booster", f"Expected opening Telescope Celestial Pack over feeding Space Joker to Madness, got {dec_mad_a6}"

    # 4. Loss #4 (W6 G2): Burglar 54-card deck must stay anchored on Pair over accidental Lv5 Three of a Kind,
    #    AND Amber Acorn public-signature bucket ordering places $3 Seeing Double + Burglar RIGHT of $2 additive jokers!
    st_ac4 = _base_state(deck="b_yellow", ante=8, money=9)
    st_ac4.stake = 1
    st_ac4.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=23, visible=True)
    st_ac4.hands["Three of a Kind"] = HandInfo(name="Three of a Kind", level=5, chips=110, mult=11, l_chips=20, l_mult=2, played=4, visible=True)
    known_ac4 = [
        JokerCard(index=1, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 28}),
        JokerCard(index=4, key="j_mystic_summit", name="Mystic Summit", rarity=1, sell_cost=2, ability={"extra": {"mult": 15, "d_remaining": 0}}),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
    ]
    st_ac4.jokers = known_ac4
    prim_ac4, _ = infer_primary_hand_and_suit(st_ac4)
    assert prim_ac4 == "Pair", f"Expected Pair anchor under 0-discard Burglar, got {prim_ac4}"

    # Simulate Amber Acorn shuffling Seeing Double ($3) to slot 1 before $2 +Mult jokers:
    st_ac_combat = _base_state(deck="b_yellow", ante=8, money=4)
    st_ac_combat.state_name = "SELECTING_HAND"
    st_ac_combat.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=100000, boss=True, disabled=False)
    st_ac_combat.known_jokers = known_ac4
    st_ac_combat.jokers = [
        JokerCard(index=1, hidden=True, sell_cost=3, can_sell=True),  # e.g. Seeing Double!
        JokerCard(index=2, hidden=True, sell_cost=2, can_sell=True),
        JokerCard(index=3, hidden=True, sell_cost=3, can_sell=True),  # e.g. Burglar
        JokerCard(index=4, hidden=True, sell_cost=2, can_sell=True),
        JokerCard(index=5, hidden=True, sell_cost=2, can_sell=True),
    ]
    assns = init_acorn_assignments(st_ac_combat.jokers, known_ac4)
    assert len(assns) == 12
    ord_ac = choose_acorn_slot_order(st_ac_combat, assns)
    assert ord_ac is not None
    # Slots 1 and 3 ($3 bucket containing Seeing Double + Burglar) MUST move to positions 4 and 5!
    assert set(ord_ac[3:]) == {1, 3}, f"Expected $3 xMult bucket rightmost, got {ord_ac}"
    assns_after = permute_acorn_assignments(assns, ord_ac)
    st_ac_reordered = copy.copy(st_ac_combat)
    st_ac_reordered.jokers = [st_ac_combat.jokers[i - 1] for i in ord_ac]
    assert choose_acorn_slot_order(st_ac_reordered, assns_after) is None

    # Also verify post-play deterministic score delta disambiguation between [$3 Green Joker, $3 Seeing Double]:
    st_2j = _base_state(deck="b_yellow", ante=8, money=4)
    st_2j.state_name = "SELECTING_HAND"
    st_2j.hands_left = 4
    st_2j.discards_left = 0
    known_2j = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=3, ability={"mult": 20}),
        JokerCard(index=2, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
    ]
    st_2j.jokers = [
        JokerCard(index=1, hidden=True, sell_cost=3, can_sell=True),
        JokerCard(index=2, hidden=True, sell_cost=3, can_sell=True),
    ]
    st_2j.hand = [_card(1, "King", "Clubs"), _card(2, "King", "Spades"), _card(3, "4", "Diamonds")]
    assns_2j = init_acorn_assignments(st_2j.jokers, known_2j)
    assert len(assns_2j) == 2
    # Suppose true board is [Seeing Double, Green Joker] (suboptimal): Green Joker gains +1 pre-score (21m) -> 30 * ((2 * 2) + 21) = 750
    st_2j_after = copy.copy(st_2j)
    st_2j_after.chips = 750.0
    filtered_2j = filter_acorn_assignments_after_play(st_2j, [1, 2], None, st_2j_after, assns_2j)
    assert len(filtered_2j) == 1 and filtered_2j[0][0].key == "j_seeing_double"
    assert choose_acorn_slot_order(st_2j, filtered_2j) == [2, 1]

    # 5. Loss #5 (W6 G9 $129 before Violet Vessel) & Loss #6 (W7 G1 Small-Blind interest-cap protection):
    st_vv129 = _base_state(deck="b_yellow", ante=8, money=129)
    st_vv129.stake = 1
    st_vv129.state_name = "SHOP"
    st_vv129.reroll_cost = 5
    st_vv129.blind_on_deck = "Boss"
    st_vv129.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Defeated", "chips_needed": 75000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 300000},
    }
    st_vv129.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=20, visible=True)
    st_vv129.jokers = [
        JokerCard(index=1, key="j_bull", name="Bull", rarity=2, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=2, key="j_egg", name="Egg", rarity=1, sell_cost=29),
        JokerCard(index=3, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 37}),
        JokerCard(index=4, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=5, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_vv129.shop_boosters = [ShopItem(index=1, sort_id=951, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4)]
    dec_vv129 = solve_shop(st_vv129)
    assert dec_vv129.action in ("reroll", "buy_booster"), f"Must NOT walk into Violet Vessel at $129 with 0 actions: {dec_vv129}"

    # Loss #6 (W7 G1 A5 R12 Small Blind shop): at $25 with $7 reroll and comfortable Small Blind power,
    # must NOT suicide-reroll below $25 interest cap 2 full rounds before The Wall!
    st_sb25 = _base_state(deck="b_yellow", ante=5, money=25)
    st_sb25.stake = 1
    st_sb25.state_name = "SHOP"
    st_sb25.reroll_cost = 7
    st_sb25.blind_on_deck = "Small"
    st_sb25.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 11000},
        "Big": {"state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 44000},
    }
    st_sb25.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=12, visible=True)
    st_sb25.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_misprint", name="Misprint", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 8}),
        JokerCard(index=5, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 18}),
    ]
    assert solve_shop(st_sb25, shop_actions_taken=2).action == "next_round"


def test_v6_11_losses_five_v7_modules() -> None:
    """Verify all 5 unified v7 modules derived from the 11 White-Stake v6 losses."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.runner import _find_luchador_sell_index
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable, infer_primary_hand_and_suit
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.shop_solver import solve_blind_select, solve_shop

    # 1. V7-M1 (W1 G2): Ancient Joker 4-suit rotation must NEVER swap Hanging Chad for $2 Splash
    #    even if Spades is over-stacked in deck, AND must NOT leak cost=0.000 rerolls above $45!
    st_anc_god = _base_state(deck="b_yellow", ante=7, money=52)
    st_anc_god.stake = 1
    st_anc_god.state_name = "SHOP"
    st_anc_god.reroll_cost = 6
    st_anc_god.blind_on_deck = "Small"
    st_anc_god.targets = {"ancient_suit": "Spades"}
    st_anc_god.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=18, visible=True)
    # Over-stack Spades at the expense of Hearts (simulating the W1 G2 trap):
    for c_i, c_card in enumerate(st_anc_god.full_deck):
        if c_card.suit == "Hearts" and c_i % 2 == 0:
            c_card.suit = "Spades"
    st_anc_god.jokers = [
        JokerCard(index=1, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_mime", name="Mime", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=5, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
    ]
    st_anc_god.shop_jokers = [ShopItem(index=1, sort_id=701, key="j_splash", set="Joker", name="Splash", cost=2, rarity=1)]
    dec_anc_god = solve_shop(st_anc_god)
    assert not (dec_anc_god.action == "sell_joker" and dec_anc_god.index == 3), f"Must NEVER swap Hanging Chad for Splash: {dec_anc_god}"
    assert dec_anc_god.action == "next_round", f"God run at $52 must not burn $6 reroll with cost=0.000 leak: {dec_anc_god}"

    # In combat with Ancient Joker on Clubs, The Sun (Hearts) must NOT paint cards away from Clubs:
    st_anc_sun = _base_state(deck="b_yellow", ante=7, money=45)
    st_anc_sun.state_name = "SELECTING_HAND"
    st_anc_sun.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=35000, boss=False, disabled=False)
    st_anc_sun.targets = {"ancient_suit": "Clubs"}
    st_anc_sun.jokers = list(st_anc_god.jokers)
    st_anc_sun.hand = [_card(1, "Ace", "Clubs"), _card(2, "King", "Clubs"), _card(3, "Queen", "Spades"), _card(4, "Jack", "Diamonds")]
    st_anc_sun.consumables = [ConsumableCard(index=1, sort_id=702, key="c_sun", set="Tarot", name="The Sun", sell_cost=1, can_use=True)]
    cdec_sun = decide_in_round_consumable(st_anc_sun)
    assert not (cdec_sun is not None and cdec_sun.action == "use"), f"Must not use The Sun (Hearts) during Clubs Ancient round: {cdec_sun}"

    # 2. V7-M2 (W5 G3, W2 G4, W3 G7): Luchador sells on The Head when Hearts debuff hurts Shoot the Moon + Odd Todd;
    #    Amber Acorn at 8-1 Small is NOT rerolled into 300k Violet Vessel; easy A4 The Needle preserves $10!
    st_luch_head = _base_state(deck="b_yellow", ante=5, money=1)
    st_luch_head.state_name = "SELECTING_HAND"
    st_luch_head.blind = BlindInfo(key="bl_head", name="The Head", chips_needed=22000, boss=True, disabled=False, debuff={"suit": "Hearts"})
    for c_h in st_luch_head.full_deck:
        if c_h.suit == "Hearts":
            c_h.debuff = True
    st_luch_head.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 10}),
        JokerCard(index=5, key="j_luchador", name="Luchador", rarity=2, sell_cost=2, can_sell=True),
    ]
    assert _find_luchador_sell_index(st_luch_head) == 5

    st_w2g4 = _base_state(deck="b_yellow", ante=8, money=41)
    st_w2g4.stake = 1
    st_w2g4.state_name = "BLIND_SELECT"
    st_w2g4.blind_on_deck = "Small"
    st_w2g4.vouchers = ["v_directors_cut"]
    st_w2g4.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=28, visible=True)
    st_w2g4.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 50000},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 100000},
    }
    st_w2g4.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 36}),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    assert solve_blind_select(st_w2g4).action == "select_blind"

    st_w3g7 = _base_state(deck="b_yellow", ante=4, money=11)
    st_w3g7.stake = 1
    st_w3g7.state_name = "BLIND_SELECT"
    st_w3g7.blind_on_deck = "Boss"
    st_w3g7.vouchers = ["v_directors_cut"]
    st_w3g7.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=14, visible=True)
    st_w3g7.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 5000},
    }
    st_w3g7.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    assert solve_blind_select(st_w3g7).action == "select_blind"

    # 3. V7-M3 (W3 G3): 0-Gold deck at Ante 7 before The Needle must NEVER swap Fibonacci for Golden Ticket (holo)!
    st_w3g3 = _base_state(deck="b_yellow", ante=7, money=12)
    st_w3g3.stake = 1
    st_w3g3.state_name = "SHOP"
    st_w3g3.reroll_cost = 20
    st_w3g3.blind_on_deck = "Boss"
    st_w3g3.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=16, visible=True)
    st_w3g3.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 35000},
        "Big": {"state": "Defeated", "chips_needed": 52500},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 35000},
    }
    st_w3g3.jokers = [
        JokerCard(index=1, key="j_fibonacci", name="Fibonacci", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
    ]
    st_w3g3.shop_jokers = [
        ShopItem(index=1, sort_id=731, key="j_ticket", set="Joker", name="Golden Ticket", cost=6, rarity=1, edition="holo")
    ]
    dec_w3g3 = solve_shop(st_w3g3)
    assert not (dec_w3g3.action == "sell_joker" and dec_w3g3.index == 1), f"Must not swap Fibonacci for Golden Ticket: {dec_w3g3}"

    # 4. V7-M4 (W8 G1 & W7 G9): $2 Pluto on shelf with High Card Lv6 (played=20) before The Needle is bought & used;
    #    and Ante-1 sole j_crafty is recognized as Flush!
    st_w8g1 = _base_state(deck="b_yellow", ante=7, money=22)
    st_w8g1.stake = 1
    st_w8g1.state_name = "SHOP"
    st_w8g1.reroll_cost = 6
    st_w8g1.blind_on_deck = "Boss"
    st_w8g1.hands["High Card"] = HandInfo(name="High Card", level=6, chips=60, mult=6, l_chips=10, l_mult=1, played=20, visible=True)
    st_w8g1.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=13, visible=True)
    st_w8g1.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 35000},
        "Big": {"state": "Defeated", "chips_needed": 52500},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 35000},
    }
    st_w8g1.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 64}}),
        JokerCard(index=3, key="j_half", name="Half Joker", edition="holo", rarity=1, sell_cost=3, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 41}),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", edition="foil", rarity=2, sell_cost=4, ability={"extra": {"Xmult": 3}}),
    ]
    st_w8g1.shop_jokers = [
        ShopItem(index=1, sort_id=741, key="c_pluto", set="Planet", name="Pluto", cost=2, can_buy_and_use=True)
    ]
    dec_w8g1 = solve_shop(st_w8g1)
    assert dec_w8g1.action == "buy_and_use", f"Must buy & use $2 Pluto before The Needle: {dec_w8g1}"

    st_w7g9 = _base_state(deck="b_yellow", ante=1, money=13)
    st_w7g9.jokers = [
        JokerCard(index=1, key="j_crafty", name="Crafty Joker", rarity=1, ability={"t_chips": 80, "type": "Flush"}),
        JokerCard(index=2, key="j_to_the_moon", name="To the Moon", rarity=2),
    ]
    assert infer_primary_hand_and_suit(st_w7g9)[0] == "Flush"

    # 5. V7-M5 (W1 G1): Ante 1 Small Blind at H=4 D=1 (0/300) with sub-pace 60-chip Pair uses free discard instead of burning a Hand!
    st_w1g1 = _base_state(deck="b_yellow", ante=1, money=14)
    st_w1g1.state_name = "SELECTING_HAND"
    st_w1g1.hands_left = 4
    st_w1g1.discards_left = 1
    st_w1g1.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, boss=False, disabled=False)
    st_w1g1.hand = [
        _card(1, "Ace", "Diamonds"),
        _card(2, "Queen", "Clubs"),
        _card(3, "Jack", "Spades"),
        _card(4, "Jack", "Clubs"),
        _card(5, "7", "Diamonds"),
        _card(6, "9", "Hearts"),
        _card(7, "4", "Spades"),
        _card(8, "2", "Diamonds"),
    ]
    st_w1g1.remaining_deck = [c for c in st_w1g1.full_deck if (c.rank, c.suit) not in {(x.rank, x.suit) for x in st_w1g1.hand}]
    assert solve_hand(st_w1g1).action == "discard"


def test_v7_ante1_and_early_game_v8_fixes() -> None:
    """Verify all unified v8 fixes for the Ante 1-2 losses, Pareidolia+Plant, and terminal Hermit."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.runner import _find_plant_pareidolia_sell_index
    from balatro_ai.solver.consumable_solver import decide_shop_consumable, solve_pack
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.shop_solver import evaluate_joker_value, solve_shop

    # 1. Unscored kicker retention: playing a Pair on descending G.hand must dump low trash (2/3/4), NOT Ace/King!
    st_kick = _base_state(deck="b_yellow", ante=1, money=14)
    st_kick.state_name = "SELECTING_HAND"
    st_kick.hands_left = 3
    st_kick.discards_left = 0
    st_kick.chips = 180.0
    st_kick.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, boss=False, disabled=False)
    st_kick.hand = [
        _card(1, "Ace", "Hearts"),
        _card(2, "King", "Spades"),
        _card(3, "9", "Clubs"),
        _card(4, "9", "Diamonds"),
        _card(5, "7", "Hearts"),
        _card(6, "4", "Spades"),
        _card(7, "3", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    dec_kick = solve_hand(st_kick)
    assert dec_kick.action == "play"
    # Ace (1) and King (2) must be kept in hand rather than dumped as unscored kickers!
    assert 1 not in dec_kick.card_indices and 2 not in dec_kick.card_indices

    # 2. W3 G7 Line 28: Spare Trousers holding made Two Pair on A1 R2 Big Blind plays Two Pair instead of smashing it!
    st_tr = _base_state(deck="b_yellow", ante=1, money=3)
    st_tr.state_name = "SELECTING_HAND"
    st_tr.hands_left = 4
    st_tr.discards_left = 3
    st_tr.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=450, boss=False, disabled=False)
    st_tr.jokers = [
        JokerCard(index=1, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_tr.hand = [
        _card(1, "10", "Spades"),
        _card(2, "8", "Hearts"),
        _card(3, "5", "Clubs"),
        _card(4, "5", "Diamonds"),
        _card(5, "4", "Spades"),
        _card(6, "3", "Diamonds"),
        _card(7, "2", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    dec_tr = solve_hand(st_tr)
    assert dec_tr.action == "play" and dec_tr.hand_name == "Two Pair"

    # 3. W7 G1: A1 R1 shop with 0 immediate scoring must NOT spend $10 on v_grabber leaving $3!
    st_v_a1 = _base_state(deck="b_yellow", ante=1, money=13)
    st_v_a1.stake = 1
    st_v_a1.state_name = "SHOP"
    st_v_a1.reroll_cost = 5
    st_v_a1.blind_on_deck = "Big"
    st_v_a1.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 600},
    }
    st_v_a1.jokers = [
        JokerCard(index=1, key="j_red_card", name="Red Card", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_runner", name="Runner", rarity=1, sell_cost=2),
    ]
    st_v_a1.shop_jokers = [
        ShopItem(index=1, sort_id=811, key="j_devious", set="Joker", name="Devious Joker", cost=4, rarity=1, ability={"t_chips": 100, "type": "Straight"})
    ]
    st_v_a1.shop_vouchers = [ShopItem(index=1, sort_id=812, key="v_grabber", set="Voucher", name="Grabber", cost=10)]
    dec_v_a1 = solve_shop(st_v_a1)
    assert dec_v_a1.action != "buy_voucher", f"Must not wipe bankroll on $10 voucher at A1 with 0 tempo: {dec_v_a1}"

    # And A1 R1 Buffoon Pack picks permanent Holo scoring joker over 0-tempo Red Card when board has 0 scoring!
    st_pk_a1 = _base_state(deck="b_yellow", ante=1, money=17)
    st_pk_a1.stake = 1
    st_pk_a1.state_name = "BUFFOON_PACK"
    st_pk_a1.pack_type = "BUFFOON_PACK"
    st_pk_a1.blind_on_deck = "Big"
    st_pk_a1.blind_choices = st_v_a1.blind_choices
    st_pk_a1.pack_cards = [
        {"index": 1, "key": "j_greedy_joker", "set": "Joker", "name": "Greedy Joker", "rarity": 1, "edition": "holo", "sell_cost": 3, "ability": {"extra": {"s_mult": 3, "suit": "Diamonds"}}, "can_select": True},
        {"index": 2, "key": "j_red_card", "set": "Joker", "name": "Red Card", "rarity": 1, "sell_cost": 2, "ability": {"mult": 0}, "can_select": True},
    ]
    assert solve_pack(st_pk_a1).index == 1

    # 4. W7 G2: Owning [j_crafty] with Flush Lv2 must NOT give -500 jv to every non-Flush joker (monotonicity)!
    st_cr2 = _base_state(deck="b_yellow", ante=2, money=31)
    st_cr2.stake = 1
    st_cr2.state_name = "SHOP"
    st_cr2.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=5, visible=True)
    st_cr2.jokers = [JokerCard(index=1, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Flush"})]
    cand_wt = JokerCard(index=2, key="j_walkie_talkie", name="Walkie Talkie", rarity=1, sell_cost=2)
    assert evaluate_joker_value(cand_wt, st_cr2, price=4) > 0.0

    # 5. W1 G3 & W4 G3: Pareidolia auto-sells on The Plant; Hermit is used in terminal 8-3 shop!
    st_par = _base_state(deck="b_yellow", ante=6, money=21)
    st_par.state_name = "SELECTING_HAND"
    st_par.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=40000, boss=True, disabled=False)
    st_par.jokers = [
        JokerCard(index=1, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_pareidolia", name="Pareidolia", rarity=2, sell_cost=2, can_sell=True),
    ]
    assert _find_plant_pareidolia_sell_index(st_par) == 2

    st_hm8 = _base_state(deck="b_yellow", ante=8, money=20)
    st_hm8.state_name = "SHOP"
    st_hm8.blind_on_deck = "Boss"
    st_hm8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 300000},
    }
    st_hm8.consumables = [ConsumableCard(index=1, sort_id=851, key="c_hermit", set="Tarot", name="The Hermit", sell_cost=1, can_use=True)]
    cdec_hm8 = decide_shop_consumable(st_hm8)
    assert cdec_hm8 is not None and cdec_hm8.action == "use"


def test_v8_full_audit_16_bugs() -> None:
    from balatro_ai.engine.cards import ConsumableCard, GameState
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.deck_sim import simulate_blind_survival_prob
    from balatro_ai.solver.joker_order import fast_scoring_joker_order, init_acorn_assignments
    from balatro_ai.solver.shop_solver import _XMULT_KEYS, _MULT_KEYS, _clone_state_with_mods, solve_blind_select

    # 1. [P0-1 / W8 G1] Director's Cut at Ante 8 with $20 must NOT double-reroll hallucinate against beatable Crimson Heart!
    st_dc8 = _base_state(deck="b_yellow", ante=8, money=20)
    st_dc8.stake = 1
    st_dc8.state_name = "BLIND_SELECT"
    st_dc8.blind_on_deck = "Boss"
    st_dc8.vouchers = ["v_directors_cut"]
    st_dc8.boss_rerolled = False
    st_dc8.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=28, visible=True)
    st_dc8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 100000},
    }
    st_dc8.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 26}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2, "type": "Pair"}),
    ]
    bdec_dc8 = solve_blind_select(st_dc8)
    assert bdec_dc8.action == "select_blind", f"Must NOT suicide-reroll Crimson Heart into 25% Violet Vessel: {bdec_dc8}"

    # 2. [P0-2 / W4 G3] Seltzer (j_selzer) with extra=0 gives 0 retriggers, and extra=1 decays after Hand 1 in deck_sim!
    st_sz = _base_state(deck="b_yellow", ante=8, money=10)
    st_sz.jokers = [
        JokerCard(index=1, key="j_scholar", name="Scholar", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_selzer", name="Seltzer", rarity=2, sell_cost=3, ability={"extra": 0}),
    ]
    p_ace = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]
    res_sz0 = score_hand(st_sz, p_ace, [], st_sz.jokers)
    st_sz.jokers[1].ability["extra"] = 1
    res_sz1 = score_hand(st_sz, p_ace, [], st_sz.jokers)
    assert res_sz1.expected_score > res_sz0.expected_score
    _, _, mean_sz1, _ = simulate_blind_survival_prob(st_sz, st_sz.jokers, 50000, "Pair", _XMULT_KEYS, _MULT_KEYS, n_samples=8)
    st_sz.jokers[1].ability["extra"] = 10
    _, _, mean_sz10, _ = simulate_blind_survival_prob(st_sz, st_sz.jokers, 50000, "Pair", _XMULT_KEYS, _MULT_KEYS, n_samples=8)
    assert mean_sz10 > mean_sz1 * 1.15

    # 3. [P0-3 / W4 G3] Terminal 8-2 shop buys & uses $2 Hermit immediately (never holds unused over cash)!
    st_82h = _base_state(deck="b_yellow", ante=8, money=14)
    st_82h.stake = 1
    st_82h.state_name = "SHOP"
    st_82h.blind_on_deck = "Boss"
    st_82h.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Select", "chips_needed": 100000},
    }
    st_82h.jokers = [JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20})]
    st_82h.shop_jokers = [
        ShopItem(index=1, sort_id=911, key="c_hermit", set="Tarot", name="The Hermit", cost=2, can_buy_and_use=True),
    ]
    dec_82h = solve_shop(st_82h)
    assert dec_82h.action == "buy_and_use" and dec_82h.index == 1

    # 4. [P0-4] To Do List resolves from joker.ability["to_do_poker_hand"] even when targets["to_do_hand"] is None!
    st_td = _base_state(deck="b_yellow", ante=2, money=10)
    st_td.targets = {"to_do_hand": None}
    st_td.jokers = [JokerCard(index=1, key="j_todo_list", name="To Do List", rarity=1, sell_cost=2, ability={"to_do_poker_hand": "Pair"})]
    assert st_td.get_todo_hand() == "Pair"
    raw_td = {"ante": 2, "jokers": [{"index": 1, "key": "j_todo_list", "name": "To Do List", "ability": {"to_do_poker_hand": "Flush"}}]}
    assert GameState.from_dict(raw_td).get_todo_hand() == "Flush"

    # 5. [P1-1 / W6 G6] Orbital Tag on off-archetype High Card with $50 cash does NOT blind-skip Small Blind!
    st_orb = _base_state(deck="b_yellow", ante=5, money=50)
    st_orb.stake = 1
    st_orb.state_name = "BLIND_SELECT"
    st_orb.blind_on_deck = "Small"
    st_orb.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
    st_orb.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 16}),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_orb.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "tag_key": "tag_orbital", "orbital_hand": "High Card", "chips_needed": 11000},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_club", "state": "Upcoming", "chips_needed": 22000},
    }
    assert solve_blind_select(st_orb).action == "select_blind"

    # 6. [P1-2 / W3 G6] The Mouth on Hand 1 with 3 discards refuses to lock into doomed Lv1 Pair when Lv5 Straight deck exists!
    st_mth = _base_state(deck="b_yellow", ante=6, money=15)
    st_mth.state_name = "SELECTING_HAND"
    st_mth.hands_left = 4
    st_mth.discards_left = 3
    st_mth.blind = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=22000, boss=True, disabled=False, only_hand=None)
    st_mth.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=2, visible=True)
    st_mth.hands["Straight"] = HandInfo(name="Straight", level=5, chips=150, mult=16, l_chips=30, l_mult=3, played=12, visible=True)
    st_mth.jokers = [
        JokerCard(index=1, key="j_order", name="The Order", rarity=3, sell_cost=4, ability={"Xmult": 3, "type": "Straight"}),
        JokerCard(index=2, key="j_runner", name="Runner", rarity=1, sell_cost=2, ability={"extra": {"chips": 150, "chip_mod": 15}}),
    ]
    st_mth.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "King", "Hearts"),
        _card(3, "Queen", "Clubs"),
        _card(4, "Jack", "Diamonds"),
        _card(5, "4", "Spades"),
        _card(6, "4", "Hearts"),
        _card(7, "2", "Clubs"),
        _card(8, "7", "Diamonds"),
    ]
    st_mth.remaining_deck = [_card(20 + i, "10", "Spades") for i in range(8)] + [_card(30 + i, "9", "Hearts") for i in range(8)]
    st_mth.full_deck = list(st_mth.hand) + list(st_mth.remaining_deck)
    hdec_mth = solve_hand(st_mth)
    assert hdec_mth.action == "discard", f"Must dig for Straight on The Mouth instead of locking doomed Pair: {hdec_mth}"

    # 7. [P1-5 / P1-6 / P1-7 / P2-2 / P2-3] Acorn unequal length, Matador debuffed hand, Vampire Wild strip, Driver's License debuff tally, Astronomer sell, Ectoplasm ecto_minus
    known_ac = [
        JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=2, key="j_selzer", name="Seltzer", rarity=2, sell_cost=3, ability={"extra": 1}),
    ]
    live_ac = [JokerCard(index=1, key="", name="", rarity=1, sell_cost=2, hidden=True)]
    assn_ac = init_acorn_assignments(live_ac, known_ac)
    assert len(assn_ac) >= 1 and assn_ac[0][0].key == "j_cavendish" and not assn_ac[0][0].hidden

    st_mat = _base_state(deck="b_yellow", ante=3, money=5)
    st_mat.blind = BlindInfo(key="bl_psychic", name="The Psychic", chips_needed=2000, boss=True, disabled=False)
    st_mat.jokers = [JokerCard(index=1, key="j_matador", name="Matador", rarity=2, sell_cost=3, ability={"extra": 8})]
    res_mat = score_hand(st_mat, [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")], [], st_mat.jokers)
    assert res_mat.debuffed_hand and res_mat.expected_dollars == 8.0

    st_vmp = _base_state(deck="b_yellow", ante=4, money=5)
    c_wild_sp = _card(1, "Ace", "Spades", enhancement="m_wild")
    c_sp2 = _card(2, "Ace", "Spades")
    st_vmp.jokers = [
        JokerCard(index=1, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.0, "extra": 0.1}),
        JokerCard(index=2, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
    ]
    res_vmp = score_hand(st_vmp, [c_wild_sp, c_sp2], [], st_vmp.jokers)
    assert c_wild_sp.enhancement == "m_wild"  # Live card unmutated!
    # Vampire stripped Wild on Ace of Spades -> two Spades (0 Clubs) -> Seeing Double x2 must NOT proc!
    st_vmp_no_sd = _base_state(deck="b_yellow", ante=4, money=5)
    st_vmp_no_sd.jokers = [st_vmp.jokers[0]]
    assert res_vmp.expected_score == score_hand(st_vmp_no_sd, [c_wild_sp, c_sp2], [], st_vmp_no_sd.jokers).expected_score

    st_dl = _base_state(deck="b_yellow", ante=6, money=10)
    st_dl.full_deck = []
    for i in range(16):
        cd = _card(i + 1, "Ace", "Hearts", enhancement="m_mult")
        cd.debuff = True
        st_dl.full_deck.append(cd)
    st_dl.jokers = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, sell_cost=1, ability={"mult": 4}),
        JokerCard(index=2, key="j_drivers_license", name="Driver's License", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
    ]
    ord_dl = fast_scoring_joker_order(st_dl)
    assert [j.key for j in ord_dl].index("j_blueprint") + 1 == [j.key for j in ord_dl].index("j_drivers_license")

    st_ast = _base_state(deck="b_yellow", ante=3, money=5)
    st_ast.jokers = [JokerCard(index=1, key="j_astronomer", name="Astronomer", rarity=2, sell_cost=4)]
    st_ast.shop_jokers = [ShopItem(index=1, sort_id=921, key="c_mercury", set="Planet", name="Mercury", cost=0, can_buy_and_use=True)]
    sim_no_ast = _clone_state_with_mods(st_ast, [], money=9, vouchers=[])
    assert sim_no_ast.shop_jokers[0].cost == 3

    st_ecto = _base_state(deck="b_yellow", ante=5, money=20)
    st_ecto.state_name = "SPECTRAL_PACK"
    st_ecto.pack_type = "SPECTRAL_PACK"
    st_ecto.hand_size = 8
    st_ecto.ecto_minus = 3
    st_ecto.jokers = [
        JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 15}),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
    ]
    st_ecto.pack_cards = [{"index": 1, "key": "c_ectoplasm", "set": "Spectral", "name": "Ectoplasm", "can_select": True}]
    assert solve_pack(st_ecto).action == "pack_skip"


def test_v9_seven_losses_forensic_fixes() -> None:
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.shop_solver import solve_blind_select

    # 1. [W8 G1] A1 0-scoring-joker Jumbo Arcana picks Empress/Justice over Chariot, refuses 2nd pure-econ Rocket, and plays Two Pair at D=0!
    st_w8g1_pk = _base_state(deck="b_yellow", ante=1, money=11)
    st_w8g1_pk.state_name = "TAROT_PACK"
    st_w8g1_pk.pack_type = "TAROT_PACK"
    st_w8g1_pk.jokers = [JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=2)]
    st_w8g1_pk.hand = [_card(i + 1, r, "Spades") for i, r in enumerate(["Ace", "King", "Queen", "Jack", "10", "9", "8", "7"])]
    st_w8g1_pk.pack_cards = [
        {"index": 1, "key": "c_empress", "set": "Tarot", "name": "The Empress", "can_select": True, "min_highlighted": 1, "max_highlighted": 2},
        {"index": 2, "key": "c_justice", "set": "Tarot", "name": "Justice", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
        {"index": 3, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
    ]
    pdec_w8g1 = solve_pack(st_w8g1_pk)
    assert pdec_w8g1.action == "pack_select" and pdec_w8g1.index in (1, 2), f"Must not pick Chariot on Lv1 0-mult A1: {pdec_w8g1}"

    st_w8g1_sh = _base_state(deck="b_yellow", ante=1, money=11)
    st_w8g1_sh.state_name = "SHOP"
    st_w8g1_sh.blind_on_deck = "Big"
    st_w8g1_sh.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_head", "state": "Upcoming", "chips_needed": 600},
    }
    st_w8g1_sh.jokers = [JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=2)]
    st_w8g1_sh.shop_jokers = [
        ShopItem(index=1, sort_id=931, key="j_rocket", set="Joker", name="Rocket", cost=6, rarity=2, ability={"extra": {"dollars": 1, "increase": 2}}),
    ]
    assert solve_shop(st_w8g1_sh).action != "buy_joker"

    st_w8g1_h = _base_state(deck="b_yellow", ante=1, money=5)
    st_w8g1_h.state_name = "SELECTING_HAND"
    st_w8g1_h.hands_left = 4
    st_w8g1_h.discards_left = 0
    st_w8g1_h.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=450, boss=False)
    st_w8g1_h.hand = [
        _card(1, "King", "Clubs"),
        _card(2, "Queen", "Spades"),
        _card(3, "Jack", "Hearts"),
        _card(4, "9", "Hearts"),
        _card(5, "7", "Spades"),
        _card(6, "7", "Diamonds"),
        _card(7, "4", "Hearts"),
        _card(8, "4", "Clubs"),
    ]
    hdec_w8g1 = solve_hand(st_w8g1_h)
    assert hdec_w8g1.action == "play" and hdec_w8g1.hand_name == "Two Pair"

    # 2. [W6 G5] Must NOT sell Hanging Chad / Mime at Ante 6 for one-shot Mr. Bones when crippled 4/5 board dies on 7-1!
    st_w6g5 = _base_state(deck="b_yellow", ante=6, money=9)
    st_w6g5.stake = 1
    st_w6g5.state_name = "SHOP"
    st_w6g5.blind_on_deck = "Boss"
    st_w6g5.hands["High Card"] = HandInfo(name="High Card", level=6, chips=60, mult=6, l_chips=10, l_mult=1, played=20, visible=True)
    st_w6g5.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Defeated", "chips_needed": 30000},
        "Boss": {"key": "bl_ox", "name": "The Ox", "state": "Select", "chips_needed": 40000},
    }
    st_w6g5.jokers = [
        JokerCard(index=1, key="j_business", name="Business Card", rarity=1, edition="foil", sell_cost=3),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, edition="holo", sell_cost=6),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.2}),
    ]
    st_w6g5.shop_jokers = [
        ShopItem(index=1, sort_id=941, key="j_mr_bones", set="Joker", name="Mr. Bones", cost=5, rarity=2),
    ]
    dec_w6g5 = solve_shop(st_w6g5)
    assert not (dec_w6g5.action == "sell_joker" and dec_w6g5.buy_after_sell_key == "j_mr_bones"), f"Must not suicide-swap keeper for Mr. Bones at A6: {dec_w6g5}"

    # 3. [W3 G6] Banner + Green Joker + Brainstorm + Card Sharp + Acrobat on Violet Vessel keeps D=3 intact when Pair is ready!
    st_w3g6 = _base_state(deck="b_yellow", ante=8, money=3)
    st_w3g6.state_name = "SELECTING_HAND"
    st_w3g6.chips = 23100
    st_w3g6.hands_left = 3
    st_w3g6.discards_left = 3
    st_w3g6.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=300000, boss=True, disabled=False)
    st_w3g6.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=29, played_this_round=1, visible=True)
    st_w3g6.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 48}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_w3g6.hand = [
        _card(1, "10", "Clubs"),
        _card(2, "10", "Diamonds"),
        _card(3, "King", "Diamonds"),
        _card(4, "Queen", "Hearts"),
        _card(5, "9", "Clubs"),
        _card(6, "4", "Hearts"),
        _card(7, "4", "Clubs"),
        _card(8, "2", "Spades"),
    ]
    hdec_w3g6 = solve_hand(st_w3g6)
    assert hdec_w3g6.action == "play" and hdec_w3g6.hand_name == "Pair", f"Must not burn Banner discards when Pair is ready: {hdec_w3g6}"

    # 4. [W3 G4 & W4 G1] 8-2 shop with $18 opens $6 Jumbo Arcana Pack; 8-3 shop with $8 + Glass Joker opens $6 Jumbo Arcana over $3 Empress!
    st_w3g4 = _base_state(deck="b_yellow", ante=8, money=18)
    st_w3g4.stake = 1
    st_w3g4.state_name = "SHOP"
    st_w3g4.blind_on_deck = "Big"
    st_w3g4.hand_size = 6
    st_w3g4.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=23, visible=True)
    st_w3g4.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Select", "chips_needed": 75000},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Upcoming", "chips_needed": 100000},
    }
    st_w3g4.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 11}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_w3g4.shop_boosters = [
        ShopItem(index=1, sort_id=951, key="p_arcana_jumbo_1", set="Booster", name="Jumbo Arcana Pack", cost=6, choose=1, extra=5),
    ]
    assert solve_shop(st_w3g4).action == "buy_booster"

    st_w4g1 = _base_state(deck="b_yellow", ante=8, money=8)
    st_w4g1.stake = 1
    st_w4g1.state_name = "SHOP"
    st_w4g1.blind_on_deck = "Boss"
    st_w4g1.hands["Pair"] = HandInfo(name="Pair", level=11, chips=160, mult=12, l_chips=15, l_mult=1, played=36, visible=True)
    st_w4g1.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 300000},
    }
    st_w4g1.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 140, "chip_mod": 4}}),
        JokerCard(index=3, key="j_erosion", name="Erosion", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 43}),
        JokerCard(index=5, key="j_glass", name="Glass Joker", rarity=2, sell_cost=3, ability={"x_mult": 1.75}),
    ]
    st_w4g1.shop_jokers = [ShopItem(index=1, sort_id=961, key="c_empress", set="Tarot", name="The Empress", cost=3)]
    st_w4g1.shop_boosters = [ShopItem(index=1, sort_id=962, key="p_arcana_jumbo_1", set="Booster", name="Jumbo Arcana Pack", cost=6, choose=1, extra=5)]
    assert solve_shop(st_w4g1).action == "buy_booster"

    # 5. [W8 G4] Pre-Boss 5/5 Buffoon Pack with $0 cash must NOT swap active Joker (+4m) for unscaled 1.0x Constellation!
    st_w8g4 = _base_state(deck="b_yellow", ante=6, money=0)
    st_w8g4.stake = 1
    st_w8g4.state_name = "BUFFOON_PACK"
    st_w8g4.pack_type = "BUFFOON_PACK"
    st_w8g4.blind_on_deck = "Boss"
    st_w8g4.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=26, visible=True)
    st_w8g4.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Select", "chips_needed": 40000},
    }
    st_w8g4.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_flash", name="Flash Card", rarity=2, sell_cost=3, ability={"mult": 6}),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=4, key="j_joker", name="Joker", rarity=1, sell_cost=1, ability={"mult": 4}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, ability={"extra": 2}),
    ]
    st_w8g4.pack_cards = [
        {"index": 1, "key": "j_constellation", "set": "Joker", "name": "Constellation", "rarity": 2, "sell_cost": 3, "ability": {"x_mult": 1.0}, "can_select": True},
    ]
    assert solve_pack(st_w8g4).action == "pack_skip"

    # And A6 $14 poverty shop does NOT spend $10 on v_reroll_surplus over $5 Popcorn!
    st_w8g4_v = _base_state(deck="b_yellow", ante=6, money=14)
    st_w8g4_v.stake = 1
    st_w8g4_v.state_name = "SHOP"
    st_w8g4_v.blind_on_deck = "Small"
    st_w8g4_v.hands["Pair"] = st_w8g4.hands["Pair"]
    st_w8g4_v.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 40000},
    }
    st_w8g4_v.jokers = list(st_w8g4.jokers)
    st_w8g4_v.shop_jokers = [ShopItem(index=1, sort_id=971, key="j_popcorn", set="Joker", name="Popcorn", cost=5, rarity=1, ability={"mult": 20})]
    st_w8g4_v.shop_vouchers = [ShopItem(index=1, sort_id=972, key="v_reroll_surplus", set="Voucher", name="Reroll Surplus", cost=10)]
    assert solve_shop(st_w8g4_v).action != "buy_voucher"

    # 6. [W3 G10] H=1 last-hand dig NEVER discards a Glass card!
    st_w3g10 = _base_state(deck="b_yellow", ante=8, money=4)
    st_w3g10.state_name = "SELECTING_HAND"
    st_w3g10.hands_left = 1
    st_w3g10.discards_left = 2
    st_w3g10.chips = 144942
    st_w3g10.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=300000, boss=True, disabled=False)
    st_w3g10.hands["High Card"] = HandInfo(name="High Card", level=16, chips=160, mult=17, l_chips=10, l_mult=1, played=23, visible=True)
    st_w3g10.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
    ]
    st_w3g10.hand = [
        _card(1, "King", "Spades", enhancement="m_glass"),
        _card(2, "Jack", "Clubs"),
        _card(3, "Jack", "Diamonds"),
        _card(4, "9", "Spades"),
        _card(5, "5", "Hearts"),
        _card(6, "2", "Clubs"),
    ]
    hdec_w3g10 = solve_hand(st_w3g10)
    if hdec_w3g10.action == "discard":
        assert 1 not in hdec_w3g10.card_indices, f"Must NEVER discard the Glass card on H=1: {hdec_w3g10}"


def test_v10_eight_losses_forensic_fixes() -> None:
    from balatro_ai.solver.consumable_solver import infer_primary_hand_and_suit, solve_pack
    from balatro_ai.solver.joker_order import optimize_play_and_joker_order
    from balatro_ai.solver.hand_solver import _should_protect_obelisk
    from balatro_ai.solver.shop_solver import _project_state_to_ante8, solve_blind_select

    # 1. [W2 G5] 8-2 terminal shop at $195 with Bootstraps + Photograph facing 300k Violet Vessel MUST keep rerolling at rcost=$8!
    st_w2g5 = _base_state(deck="b_yellow", ante=8, money=195)
    st_w2g5.stake = 1
    st_w2g5.state_name = "SHOP"
    st_w2g5.reroll_cost = 8
    st_w2g5.blind_on_deck = "Boss"
    st_w2g5.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Defeated", "chips_needed": 75000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 300000},
    }
    st_w2g5.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, edition="foil", sell_cost=5),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_bootstraps", name="Bootstraps", rarity=2, edition="foil", sell_cost=5, ability={"mult": 2}),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, edition="holo", sell_cost=4, ability={"mult": 12}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, edition="foil", sell_cost=4),
    ]
    st_w2g5.shop_jokers = [
        ShopItem(index=1, sort_id=801, key="j_drunkard", set="Joker", name="Drunkard", cost=4, rarity=1),
    ]
    dec_w2g5 = solve_shop(st_w2g5)
    assert dec_w2g5.action == "reroll", f"Expected VOI reroll at $195 before 300k Violet Vessel, got {dec_w2g5}"

    # 2. [W4 G5] The Mark places hidden face card (??) FIRST for Hanging Chad + Smiley, and plays Pigeonhole multi-?? face hands!
    st_mark = _base_state(deck="b_yellow", ante=6, money=42)
    st_mark.state_name = "SELECTING_HAND"
    st_mark.hands_left = 2
    st_mark.discards_left = 0
    st_mark.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=40000, boss=True, disabled=False)
    st_mark.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_four_fingers", name="Four Fingers", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_mr_bones", name="Mr. Bones", rarity=2, sell_cost=2),
    ]
    hid1 = _card(2, "King", "Hearts")
    hid1.hidden = True
    ace_c = _card(1, "Ace", "Clubs")
    two_d = _card(3, "2", "Diamonds")
    opt_p, _, _ = optimize_play_and_joker_order(st_mark, [ace_c, hid1, two_d], [])
    assert opt_p[0] is hid1, f"Hidden face card on The Mark MUST be placed at index 0 for Hanging Chad, got {[c.index for c in opt_p]}"

    # 5 hidden cards on The Mark on final hand (100% Pigeonhole Two Pair/Trips/Full House of faces) beat playing 1 Ace High Card!
    st_mark.hands_left = 1
    st_mark.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=5, visible=True)
    st_mark.hands["Two Pair"] = HandInfo(name="Two Pair", level=4, chips=80, mult=5, l_chips=20, l_mult=1, played=7, visible=True)
    hid_five = []
    for hi_idx in range(1, 6):
        hc = _card(hi_idx, "Jack", "Spades")
        hc.hidden = True
        hid_five.append(hc)
    st_mark.hand = hid_five + [_card(6, "Ace", "Clubs"), _card(7, "4", "Diamonds"), _card(8, "2", "Hearts")]
    hdec_mark = solve_hand(st_mark)
    assert hdec_mark.action == "play" and sum(1 for idx in hdec_mark.card_indices if idx <= 5) >= 4, f"Expected multi-hidden face play on The Mark, got {hdec_mark}"

    # 3. [W4 G5 / W3 G3] Certificate projects realistic deck bloat and never inflates +11 levels in Ante 4!
    st_cert = _base_state(deck="b_yellow", ante=4, money=20)
    st_cert.jokers = [JokerCard(index=1, key="j_certificate", name="Certificate", rarity=2, sell_cost=3)]
    proj_cert, _, _ = _project_state_to_ante8(st_cert, "Pair", dev_rounds=12, shops_left=12)
    assert len(proj_cert.full_deck) >= len(st_cert.full_deck) + 10
    assert proj_cert.hands["Pair"].level <= st_cert.hands["Pair"].level + 6

    # 4. [W2 G2] Yorick farms pre-lethal discards even when co-owned with Ramen!
    st_yor = _base_state(deck="b_yellow", ante=4, money=25)
    st_yor.state_name = "SELECTING_HAND"
    st_yor.hands_left = 4
    st_yor.discards_left = 3
    st_yor.chips = 0
    st_yor.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=600, boss=False, disabled=False)
    st_yor.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, visible=True)
    st_yor.jokers = [
        JokerCard(index=1, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.95}),
        JokerCard(index=3, key="j_yorick", name="Yorick", rarity=4, sell_cost=10, ability={"x_mult": 1.0, "yorick_discards": 23}),
    ]
    st_yor.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "2", "Clubs"),
        _card(4, "3", "Diamonds"),
        _card(5, "4", "Spades"),
        _card(6, "6", "Hearts"),
        _card(7, "7", "Clubs"),
    ]
    dec_yor = solve_hand(st_yor)
    assert dec_yor.action == "discard", f"Yorick MUST farm spare discards before lethal even with Ramen, got {dec_yor}"

    # 5. [W1 G3] Obelisk does NOT trigger water-filling reset lock when flat (Pair=3, Two Pair=3, x_mult=1.0),
    #    and DOES protect Obelisk once runway is established (Pair=12, Two Pair=5) or x_mult >= 1.4!
    st_ob = _base_state(deck="b_yellow", ante=2, money=10)
    st_ob.jokers = [JokerCard(index=1, key="j_obelisk", name="Obelisk", rarity=3, sell_cost=4, ability={"x_mult": 1.0})]
    st_ob.hands["Pair"].played = 3
    st_ob.hands["Two Pair"].played = 3
    assert not _should_protect_obelisk(st_ob)
    st_ob.hands["Pair"].played = 12
    st_ob.hands["Two Pair"].played = 5
    assert _should_protect_obelisk(st_ob)

    # 6. [W8 G4] Stuntman does NOT override Lv8 Two Pair with Lv2 High Card in infer_primary_hand_and_suit!
    st_stunt = _base_state(deck="b_yellow", ante=5, money=42)
    st_stunt.hand_size = 6
    st_stunt.hands["Pair"].level = 1
    st_stunt.hands["High Card"] = HandInfo(name="High Card", level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=5, visible=True)
    st_stunt.hands["Two Pair"] = HandInfo(name="Two Pair", level=8, chips=160, mult=9, l_chips=20, l_mult=1, played=19, visible=True)
    st_stunt.jokers = [JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4)]
    prim_h_st, _ = infer_primary_hand_and_suit(st_stunt)
    assert prim_h_st == "Two Pair", f"Lv8 Two Pair must not be overridden by Lv2 High Card with Stuntman, got {prim_h_st}"

    # 7. [W7 G4] Stacked Red Card (+36m) at $14 cash takes Hermit (+$14) in Arcana Pack instead of skipping for +3m!
    st_rc = _base_state(deck="b_yellow", ante=6, money=14)
    st_rc.stake = 1
    st_rc.state_name = "ARCANA_PACK"
    st_rc.pack_type = "ARCANA_PACK"
    st_rc.pack_choices_left = 1
    st_rc.vouchers = ["v_directors_cut", "v_paint_brush"]
    st_rc.hands["Flush"] = HandInfo(name="Flush", level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=18, visible=True)
    st_rc.blind_on_deck = "Boss"
    st_rc.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"state": "Defeated", "chips_needed": 30000},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Select", "chips_needed": 40000},
    }
    st_rc.jokers = [
        JokerCard(index=1, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 50, "chip_mod": 5}}),
        JokerCard(index=2, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 36}),
        JokerCard(index=3, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=4, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_rc.pack_cards = [
        {"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
    ]
    pdec_rc = solve_pack(st_rc)
    assert pdec_rc.action == "pack_select" and pdec_rc.index == 1, f"Expected Hermit (+$10) over +3m Red Card skip, got {pdec_rc}"

    # 8. [W1 G8] Pre-Boss shop with $9 (<$4 post-swap) does NOT swap active Shoot the Moon for 0-trigger clean Loyalty Card!
    st_loy = _base_state(deck="b_yellow", ante=5, money=9)
    st_loy.stake = 1
    st_loy.state_name = "SHOP"
    st_loy.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=8, visible=True)
    st_loy.blind_on_deck = "Boss"
    st_loy.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Defeated", "chips_needed": 16500},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 44000},
    }
    st_loy.jokers = [
        JokerCard(index=1, key="j_wrathful_joker", name="Wrathful Joker", rarity=1, edition="holo", sell_cost=4),
        JokerCard(index=2, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2, ability={"extra": 13}),
        JokerCard(index=3, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 11}),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.94}),
    ]
    st_loy.shop_jokers = [
        ShopItem(index=1, sort_id=851, key="j_loyalty_card", set="Joker", name="Loyalty Card", cost=6, rarity=2),
    ]
    dec_loy = solve_shop(st_loy)
    assert not (dec_loy.action == "sell_joker" and getattr(dec_loy, "buy_after_sell_key", None) == "j_loyalty_card")


def test_v12_four_losses_forensic_fixes() -> None:
    """Exact reproductions of all 4 losses in the v11 80-game live benchmark (W2 G9, W8 G5, W6 G4, W3 G8)."""
    import copy
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.hand_solver import _candidate_discards, solve_hand
    from balatro_ai.solver.shop_solver import _project_state_to_ante8

    # 1a. [W2 G9] A5 R14 shop right before Boss: The Needle (11,000, 1 hand) MUST NOT swap Acrobat (100% x3 on Needle) -> Hack!
    st_w2 = _base_state(deck="b_yellow", ante=5, money=40)
    st_w2.stake = 1
    st_w2.round = 14
    st_w2.state_name = "SHOP"
    st_w2.vouchers = ["v_telescope"]
    st_w2.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=15, visible=True)
    st_w2.hands["High Card"] = HandInfo(name="High Card", level=3, chips=25, mult=3, l_chips=10, l_mult=1, played=6, visible=True)
    st_w2.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=6, visible=True)
    st_w2.blind_on_deck = "Boss"
    st_w2.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Defeated", "chips_needed": 16500},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 11000},
    }
    st_w2.targets = {"ancient_suit": "Diamonds"}
    st_w2.jokers = [
        JokerCard(index=1, key="j_even_steven", name="Even Steven", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 36}}),
        JokerCard(index=3, key="j_ancient", name="Ancient Joker", rarity=3, edition="holo", sell_cost=5),
        JokerCard(index=4, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, ability={"extra": 2}),
    ]
    st_w2.shop_jokers = [
        ShopItem(index=1, sort_id=951, key="j_hack", set="Joker", name="Hack", cost=6, rarity=2),
    ]
    st_w2.shop_boosters = [
        ShopItem(index=1, sort_id=952, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4),
        ShopItem(index=2, sort_id=953, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4),
    ]
    dec_w2 = solve_shop(st_w2)
    assert not (dec_w2.action == "sell_joker" and dec_w2.index == 4), f"Must NOT sell Acrobat (x3 on The Needle) for Hack right before The Needle, got {dec_w2}"

    # 1b. [W2 G9] A5 R14 Arcana Pack at $33 cash right before The Needle picks combat Tarot (Justice / World) over Hermit!
    st_w2_pk = copy.deepcopy(st_w2)
    st_w2_pk.state_name = "TAROT_PACK"
    st_w2_pk.pack_type = "TAROT_PACK"
    st_w2_pk.pack_choices_left = 1
    st_w2_pk.money = 33
    st_w2_pk.jokers[3] = JokerCard(index=4, key="j_hack", name="Hack", rarity=2, sell_cost=3)
    st_w2_pk.hand = st_w2_pk.full_deck[:8]
    for i_h, ch_o in enumerate(st_w2_pk.hand, start=1):
        ch_o.index = i_h
    st_w2_pk.pack_cards = [
        {"index": 1, "key": "c_hermit", "name": "The Hermit", "set": "Tarot", "can_select": True},
        {"index": 2, "key": "c_justice", "name": "Justice", "set": "Tarot", "min_highlighted": 1, "max_highlighted": 1, "can_select": True},
        {"index": 3, "key": "c_world", "name": "The World", "set": "Tarot", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
    ]
    pdec_w2 = solve_pack(st_w2_pk)
    assert pdec_w2.action == "pack_select" and pdec_w2.index in (2, 3), f"At $33 right before The Needle, must pick Justice/World over Hermit, got {pdec_w2}"

    # 2a. [W8 G5] A8 R21 shop with Flush Lv11 + Constellation + Ancient + Photograph MUST NOT swap Smiley Face -> Shortcut!
    st_w8 = _base_state(deck="b_yellow", ante=8, money=62)
    st_w8.stake = 1
    st_w8.round = 21
    st_w8.state_name = "SHOP"
    st_w8.hand_size = 9
    st_w8.reroll_cost = 4
    st_w8.vouchers = ["v_telescope", "v_paint_brush", "v_clearance_sale", "v_reroll_surplus"]
    st_w8.hands["Flush"] = HandInfo(name="Flush", level=11, chips=185, mult=24, l_chips=15, l_mult=2, played=14, visible=True)
    st_w8.hands["Straight"] = HandInfo(name="Straight", level=2, chips=60, mult=7, l_chips=30, l_mult=3, played=1, visible=True)
    st_w8.hands["Straight Flush"] = HandInfo(name="Straight Flush", level=5, chips=260, mult=24, l_chips=40, l_mult=4, played=0, visible=True)
    st_w8.full_deck = [c for c in st_w8.full_deck if not (c.rank_id in (2, 4, 6) and c.suit in ("Spades", "Clubs"))][:47]
    st_w8.remaining_deck = list(st_w8.full_deck)
    st_w8.consumables = [ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot", sell_cost=1, min_highlighted=1, max_highlighted=1, can_use=False)]
    st_w8.blind_on_deck = "Small"
    st_w8.blind_choices = {
        "Small": {"state": "Upcoming", "chips_needed": 50000},
        "Big": {"state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 100000},
    }
    st_w8.targets = {"ancient_suit": "Clubs"}
    st_w8.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 3.5}),
        JokerCard(index=4, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_w8.shop_jokers = [
        ShopItem(index=1, sort_id=954, key="j_shortcut", set="Joker", name="Shortcut", cost=5, rarity=2),
        ShopItem(index=2, sort_id=955, key="c_neptune", set="Planet", name="Neptune", cost=2, can_buy_and_use=True),
    ]
    dec_w8 = solve_shop(st_w8)
    assert dec_w8.action != "sell_joker", f"Flush Lv11 monster in A8 R21 must NOT sell Smiley Face for Shortcut, got {dec_w8}"

    # 3a. [W6 G4] Non-Boss A5 R12 shop at $9 cash MUST NOT burn $5 VOI reroll into $4 broke cash!
    st_w6_rr = _base_state(deck="b_yellow", ante=5, money=9)
    st_w6_rr.stake = 1
    st_w6_rr.round = 12
    st_w6_rr.state_name = "SHOP"
    st_w6_rr.reroll_cost = 5
    st_w6_rr.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=10, visible=True)
    st_w6_rr.hands["Flush"] = HandInfo(name="Flush", level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=5, visible=True)
    st_w6_rr.hands["Straight"] = HandInfo(name="Straight", level=4, chips=120, mult=13, l_chips=30, l_mult=3, played=2, visible=True)
    st_w6_rr.blind_on_deck = "Big"
    st_w6_rr.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Upcoming", "chips_needed": 11000},
    }
    st_w6_rr.jokers = [
        JokerCard(index=1, key="j_dusk", name="Dusk", rarity=2, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    dec_w6_rr = solve_shop(st_w6_rr)
    assert dec_w6_rr.action != "reroll", f"Must NOT VOI-reroll $9 -> $4 on non-Boss shop, got {dec_w6_rr}"

    # 3b. [W6 G4] On H=1 The Needle (11,000) where Pair Lv3 (~5,040) is doomed and Straight Lv4 (~24,000) / Flush Lv3 (~15,000) clear,
    #     _candidate_discards MUST generate Straight-draw (dropping duplicate KingC) and 3-Spade Flush-draw candidates!
    st_w6_play = _base_state(deck="b_yellow", ante=5, money=3)
    st_w6_play.state_name = "SELECTING_HAND"
    st_w6_play.hands_left = 1
    st_w6_play.discards_left = 3
    st_w6_play.hands = copy.deepcopy(st_w6_rr.hands)
    st_w6_play.blind = BlindInfo(key="bl_needle", name="The Needle", chips_needed=11000, boss=True)
    st_w6_play.jokers = copy.deepcopy(st_w6_rr.jokers)

    def _pick_card(dk, rk, st_ch):
        return next(c for c in dk if c.rank == rk and c.suit[0] == st_ch)

    h_w6 = [
        _pick_card(st_w6_play.full_deck, "King", "S"),
        _pick_card(st_w6_play.full_deck, "King", "C"),
        _pick_card(st_w6_play.full_deck, "Jack", "D"),
        _pick_card(st_w6_play.full_deck, "10", "C"),
        _pick_card(st_w6_play.full_deck, "9", "H"),
        _pick_card(st_w6_play.full_deck, "6", "S"),
        _pick_card(st_w6_play.full_deck, "4", "S"),
        _pick_card(st_w6_play.full_deck, "2", "H"),
    ]
    for i_c, co in enumerate(h_w6, start=1):
        co.index = i_c
    st_w6_play.hand = h_w6
    h_w6_ids = {(c.rank, c.suit) for c in h_w6}
    st_w6_play.remaining_deck = [c for c in st_w6_play.full_deck if (c.rank, c.suit) not in h_w6_ids]
    cands_w6 = _candidate_discards(st_w6_play)
    has_straight_dig = any((0 in dc) != (1 in dc) and 2 not in dc and 3 not in dc and 4 not in dc for dc in cands_w6)
    has_spade_flush_dig = any(0 not in dc and 5 not in dc and 6 not in dc and 1 in dc for dc in cands_w6)
    assert has_straight_dig and has_spade_flush_dig, f"H=1 doomed Pair must generate Straight & 3-Flush ceiling digs, got {cands_w6}"

    # 4a. [W3 G8] A2 R3 shop owning ONLY decaying Popcorn MUST NOT buy v_hieroglyph ($10, permanent -1 Hand)!
    st_w3_h = _base_state(deck="b_yellow", ante=2, money=28)
    st_w3_h.stake = 1
    st_w3_h.round = 3
    st_w3_h.state_name = "SHOP"
    st_w3_h.blind_on_deck = "Small"
    st_w3_h.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 800},
        "Big": {"state": "Upcoming", "chips_needed": 1200},
        "Boss": {"key": "bl_pillar", "name": "The Pillar", "state": "Upcoming", "chips_needed": 1600},
    }
    st_w3_h.jokers = [
        JokerCard(index=1, key="j_popcorn", name="Popcorn", rarity=1, sell_cost=2, ability={"mult": 12, "extra": 4}),
    ]
    st_w3_h.shop_vouchers = [
        ShopItem(index=1, sort_id=956, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10),
    ]
    dec_w3_h = solve_shop(st_w3_h)
    assert dec_w3_h.action != "buy_voucher", f"Bare decaying Popcorn in A2 must NOT buy v_hieroglyph (-1 Hand), got {dec_w3_h}"

    # 4b. [W3 G8] Space Joker 5-card Flush projection respects ~1 Flush/round rate, and H=2 D=0 preserves 4-Club Face Flush draw!
    st_sp = _base_state(deck="b_yellow", ante=4, money=12)
    st_sp.jokers = [JokerCard(index=1, key="j_space", name="Space Joker", rarity=2, sell_cost=2)]
    proj_sp, _, _ = _project_state_to_ante8(st_sp, "Flush", dev_rounds=10, shops_left=0)
    assert proj_sp.hands["Flush"].level <= 3, f"Space Joker alone over 10 rounds without shops cannot project > +2 Flush levels, got Lv{proj_sp.hands['Flush'].level}"

    st_w3_p = _base_state(deck="b_yellow", ante=5, money=6)
    st_w3_p.state_name = "SELECTING_HAND"
    st_w3_p.chips = 8200.0
    st_w3_p.hands_left = 2
    st_w3_p.discards_left = 0
    st_w3_p.hands["Flush"] = HandInfo(name="Flush", level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=10, visible=True)
    st_w3_p.hands["Straight"] = HandInfo(name="Straight", level=3, chips=90, mult=10, l_chips=30, l_mult=3, played=0, visible=True)
    st_w3_p.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=16500, boss=False)
    st_w3_p.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_space", name="Space Joker", rarity=2, sell_cost=2),
        JokerCard(index=4, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Flush"}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    h_w3 = [
        _pick_card(st_w3_p.full_deck, "Queen", "C"),
        _pick_card(st_w3_p.full_deck, "Jack", "C"),
        _pick_card(st_w3_p.full_deck, "8", "C"),
        _pick_card(st_w3_p.full_deck, "7", "C"),
        _pick_card(st_w3_p.full_deck, "4", "S"),
        _pick_card(st_w3_p.full_deck, "9", "H"),
        _pick_card(st_w3_p.full_deck, "8", "D"),
        _pick_card(st_w3_p.full_deck, "7", "H"),
    ]
    for i_c, co in enumerate(h_w3, start=1):
        co.index = i_c
    st_w3_p.hand = h_w3
    burned_w3 = {("Ace", "Clubs"), ("4", "Clubs"), ("King", "Clubs"), ("5", "Clubs"), ("2", "Clubs")}
    h_w3_ids = {(c.rank, c.suit) for c in h_w3}
    st_w3_p.remaining_deck = [c for c in st_w3_p.full_deck if (c.rank, c.suit) not in burned_w3 and (c.rank, c.suit) not in h_w3_ids]
    hdec_w3 = solve_hand(st_w3_p)
    assert hdec_w3.action == "play" and all(idx >= 5 for idx in hdec_w3.card_indices) and len(hdec_w3.card_indices) >= 3, (
        f"H=2 D=0 needing 8300 must cycle >=3 off-Club trash cards while keeping 4-Club Face Flush draw intact, got {hdec_w3}"
    )


def test_v13_five_losses_forensic_fixes() -> None:
    """Exact reproductions of all 5 losses in the v12 80-game live benchmark (W8 G1, W6 G6, W8 G8, W6 G4, W3 G1)."""
    import copy
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_shop_consumable, infer_primary_hand_and_suit, solve_pack
    from balatro_ai.solver.hand_solver import _candidate_discards, solve_hand
    from balatro_ai.solver.shop_solver import evaluate_state_utility

    _suit_map = {"S": "Spades", "H": "Hearts", "C": "Clubs", "D": "Diamonds"}

    def _pick_card(dk: list[PlayingCard], rk: str, sl: str) -> PlayingCard:
        s_full = _suit_map.get(sl, sl)
        return copy.copy(next(c for c in dk if c.rank == rk and c.suit == s_full))

    # 1. [W8 G1] A7 R21 The Serpent (bl_serpent): every play/discard draws 3 cards -> MUST generate & prefer 1-card discard (+2 hand size)!
    st_serp = _base_state(deck="b_yellow", ante=7, money=3)
    st_serp.stake = 1
    st_serp.round = 21
    st_serp.state_name = "SELECTING_HAND"
    st_serp.hand_size = 9
    st_serp.hands_left = 4
    st_serp.discards_left = 3
    st_serp.vouchers = ["v_paint_brush"]
    st_serp.blind = BlindInfo(key="bl_serpent", name="The Serpent", chips_needed=70000, boss=True)
    st_serp.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=22, visible=True)
    st_serp.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"extra": {"mult": 15}}),
        JokerCard(index=4, key="j_selzer", name="Seltzer", rarity=2, sell_cost=3, ability={"extra": 6}),
        JokerCard(index=5, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
    ]
    for st_idx in (10, 20, 30):
        st_serp.full_deck[st_idx].enhancement = "m_steel"
    h_serp = [
        _pick_card(st_serp.full_deck, "Ace", "S"),
        _pick_card(st_serp.full_deck, "King", "H"),
        _pick_card(st_serp.full_deck, "Jack", "C"),
        _pick_card(st_serp.full_deck, "9", "D"),
        _pick_card(st_serp.full_deck, "7", "S"),
        _pick_card(st_serp.full_deck, "6", "C"),
        _pick_card(st_serp.full_deck, "5", "H"),
        _pick_card(st_serp.full_deck, "4", "D"),
        _pick_card(st_serp.full_deck, "2", "H"),
    ]
    for idx_s, cs in enumerate(h_serp, start=1):
        cs.index = idx_s
    st_serp.hand = h_serp
    h_serp_ids = {(c.rank, c.suit) for c in h_serp}
    st_serp.remaining_deck = [c for c in st_serp.full_deck if (c.rank, c.suit) not in h_serp_ids]
    cands_serp = _candidate_discards(st_serp, "Pair")
    assert any(len(cd) == 1 for cd in cands_serp), f"The Serpent must generate 1-card discard candidates (+2 net hand size), got {cands_serp}"
    hdec_serp = solve_hand(st_serp)
    assert hdec_serp.action == "discard" and len(hdec_serp.card_indices) == 1, (
        f"On The Serpent with rainbow unmade hand, must discard 1 weakest card (+2 hand size), got {hdec_serp}"
    )

    # 2a. [W6 G6] A5 R13 SHOP: Blueprint + Half Joker (<=3 cards) MUST NOT buy Square Joker (==4 cards)!
    st_w6g6 = _base_state(deck="b_yellow", ante=5, money=12)
    st_w6g6.stake = 1
    st_w6g6.round = 13
    st_w6g6.state_name = "SHOP"
    st_w6g6.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=16, visible=True)
    st_w6g6.blind_on_deck = "Big"
    st_w6g6.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 11000},
        "Big": {"state": "Upcoming", "chips_needed": 16500},
        "Boss": {"key": "bl_tooth", "name": "The Tooth", "state": "Upcoming", "chips_needed": 22000},
    }
    st_w6g6.jokers = [
        JokerCard(index=1, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
    ]
    st_w6g6.shop_jokers = [
        ShopItem(index=1, sort_id=961, key="j_square", set="Joker", name="Square Joker", cost=4, rarity=1),
    ]
    dec_w6g6_sq = solve_shop(st_w6g6)
    assert dec_w6g6_sq.action != "buy_joker", f"Blueprint + Half Joker (<=3 cards) must NOT buy mutually exclusive Square Joker (==4 cards), got {dec_w6g6_sq}"

    # 2b. [W6 G6] A5 R14 SHOP before The Tooth: spending $6 -> $0 incurs severe post-Boss negative debt penalty!
    st_tooth_6 = copy.deepcopy(st_w6g6)
    st_tooth_6.round = 14
    st_tooth_6.money = 6
    st_tooth_6.blind_on_deck = "Boss"
    st_tooth_6.blind_choices["Big"]["state"] = "Defeated"
    st_tooth_0 = copy.deepcopy(st_tooth_6)
    st_tooth_0.money = 0
    st_plain_6 = copy.deepcopy(st_tooth_6)
    st_plain_6.blind_choices["Boss"] = {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 22000}
    st_plain_0 = copy.deepcopy(st_plain_6)
    st_plain_0.money = 0
    tooth_cash_drop = evaluate_state_utility(st_tooth_6, n_samples=4) - evaluate_state_utility(st_tooth_0, n_samples=4)
    plain_cash_drop = evaluate_state_utility(st_plain_6, n_samples=4) - evaluate_state_utility(st_plain_0, n_samples=4)
    assert tooth_cash_drop > plain_cash_drop + 0.08, (
        f"Spending $6->$0 right before The Tooth (entering A6 in -$4 debt) must carry extra debt penalty: tooth={tooth_cash_drop:.3f} vs plain={plain_cash_drop:.3f}"
    )

    # 3a. [W8 G8] A8 R21 SHOP: Flush Lv8 + The Tribe + Bloodstone + Bull ($125, hand_size=9) MUST NOT buy Stuntman (-2 hand size)!
    st_w8g8 = _base_state(deck="b_yellow", ante=8, money=125)
    st_w8g8.stake = 1
    st_w8g8.round = 21
    st_w8g8.state_name = "SHOP"
    st_w8g8.hand_size = 9
    st_w8g8.vouchers = ["v_paint_brush"]
    st_w8g8.hands["Flush"] = HandInfo(name="Flush", level=8, chips=140, mult=18, l_chips=15, l_mult=2, played=17, visible=True)
    st_w8g8.blind_on_deck = "Small"
    st_w8g8.blind_choices = {
        "Small": {"state": "Upcoming", "chips_needed": 50000},
        "Big": {"state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Upcoming", "chips_needed": 100000},
    }
    st_w8g8.jokers = [
        JokerCard(index=1, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Flush"}),
        JokerCard(index=2, key="j_bloodstone", name="Bloodstone", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_cloud_9", name="Cloud 9", rarity=2, edition="holo", sell_cost=4),
    ]
    st_w8g8.shop_jokers = [
        ShopItem(index=1, sort_id=962, key="j_stuntman", set="Joker", name="Stuntman", cost=10, rarity=3, edition="holo"),
    ]
    dec_w8g8 = solve_shop(st_w8g8)
    assert dec_w8g8.action != "sell_joker", f"Flush Lv8 + Tribe + Bloodstone build must NOT swap into Stuntman (-2 hand size), got {dec_w8g8}"

    # 3b & 3c. [W8 G8] A8 R23 before 8-3 Crimson Heart ($95): Arcana Pack picks Justice over Hermit, and $90 shop rerolls past dead Tribe!
    st_w8g8_83 = copy.deepcopy(st_w8g8)
    st_w8g8_83.round = 23
    st_w8g8_83.money = 95
    st_w8g8_83.hand_size = 7
    st_w8g8_83.reroll_cost = 8
    st_w8g8_83.blind_on_deck = "Boss"
    st_w8g8_83.blind_choices["Small"]["state"] = "Defeated"
    st_w8g8_83.blind_choices["Big"]["state"] = "Defeated"
    st_w8g8_83.jokers = [
        JokerCard(index=1, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Flush"}),
        JokerCard(index=2, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_stuntman", name="Stuntman", rarity=3, edition="holo", sell_cost=5),
        JokerCard(index=5, key="j_cloud_9", name="Cloud 9", rarity=2, edition="holo", sell_cost=4),
    ]
    assert infer_primary_hand_and_suit(st_w8g8_83)[0] != "Flush", "At hand_size=7 on unshaped deck without Bloodstone/Smeared/4Fingers, primary hand must not stay Flush"
    st_w8g8_pk = copy.deepcopy(st_w8g8_83)
    st_w8g8_pk.state_name = "TAROT_PACK"
    st_w8g8_pk.pack_type = "TAROT_PACK"
    st_w8g8_pk.pack_choices_left = 1
    st_w8g8_pk.hand = st_w8g8_pk.full_deck[:7]
    for i_pk, c_pk in enumerate(st_w8g8_pk.hand, start=1):
        c_pk.index = i_pk
    st_w8g8_pk.pack_cards = [
        {"index": 1, "key": "c_hermit", "name": "The Hermit", "set": "Tarot", "can_select": True},
        {"index": 2, "key": "c_justice", "name": "Justice", "set": "Tarot", "min_highlighted": 1, "max_highlighted": 1, "can_select": True},
    ]
    pdec_83 = solve_pack(st_w8g8_pk)
    assert pdec_83.action == "pack_select" and pdec_83.index == 2, f"At $95 before 8-3 Crimson Heart, must pick Justice over Hermit, got {pdec_83}"
    st_w8g8_83.money = 90
    st_w8g8_83.shop_jokers = []
    dec_83_rr = solve_shop(st_w8g8_83)
    assert dec_83_rr.action == "reroll", f"At $90 before 8-3 Crimson Heart with dead Tribe, must reroll instead of leaving $90 unspent, got {dec_83_rr}"

    # 4a & 4b. [W6 G4] Off-archetype Planets clear clogged consumable slots, and A8 R22 ($126) holds c_justice ($3) BEFORE rerolling!
    st_w6g4 = _base_state(deck="b_yellow", ante=8, money=126)
    st_w6g4.stake = 1
    st_w6g4.round = 22
    st_w6g4.state_name = "SHOP"
    st_w6g4.reroll_cost = 6
    st_w6g4.discards_left = 7
    st_w6g4.vouchers = ["v_seed_money", "v_overstock_norm", "v_wasteful"]
    st_w6g4.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=28, visible=True)
    st_w6g4.blind_on_deck = "Big"
    st_w6g4.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Upcoming", "chips_needed": 75000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 300000},
    }
    st_w6g4.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_merry_andy", name="Merry Andy", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=5, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3, ability={"extra": {"mult": 2, "dollars": 5}}),
    ]
    st_w6g4_clog = copy.deepcopy(st_w6g4)
    st_w6g4_clog.consumables = [
        ConsumableCard(index=1, key="c_venus", set="Planet", name="Venus", sell_cost=1, can_use=True),
        ConsumableCard(index=2, key="c_mars", set="Planet", name="Mars", sell_cost=1, can_use=True),
    ]
    cdec_clog = decide_shop_consumable(st_w6g4_clog)
    assert cdec_clog is not None and cdec_clog.action in ("use", "sell"), f"Clogged off-archetype Planets must be used/sold to free slots, got {cdec_clog}"

    st_w6g4.consumables = []
    st_w6g4.shop_jokers = [
        ShopItem(index=1, sort_id=963, key="c_justice", set="Tarot", name="Justice", cost=3),
    ]
    dec_w6g4_just = solve_shop(st_w6g4)
    assert dec_w6g4_just.action == "buy_joker" and dec_w6g4_just.index == 1, (
        f"At $126 facing 300k Violet Vessel with 0 xMult, must buy/hold Justice ($3) BEFORE rerolling over it, got {dec_w6g4_just}"
    )

    # 5a & 5b. [W3 G1] Campfire in SHOP does NOT self-credit imaginary unpurchased xMult, and A3 Crafty + Flush Lv2 keeps 4-Spade Flush draw!
    st_w3 = _base_state(deck="b_yellow", ante=3, money=24)
    st_w3.stake = 1
    st_w3.round = 6
    st_w3.state_name = "SHOP"
    st_w3.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=4, visible=True)
    st_w3.hands["Two Pair"] = HandInfo(name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=6, visible=True)
    st_w3.hands["Flush"] = HandInfo(name="Flush", level=2, chips=50, mult=6, l_chips=15, l_mult=2, played=3, visible=True)
    st_w3.blind_on_deck = "Big"
    st_w3.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 2000},
        "Big": {"state": "Upcoming", "chips_needed": 3000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 4000},
    }
    st_w3.jokers = [
        JokerCard(index=1, key="j_even_steven", name="Even Steven", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_runner", name="Runner", rarity=1, sell_cost=2, ability={"extra": {"chips": 0, "chip_mod": 15}}),
        JokerCard(index=4, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.25}),
        JokerCard(index=5, key="j_reserved_parking", name="Reserved Parking", rarity=1, sell_cost=3),
    ]
    st_w3_play = copy.deepcopy(st_w3)
    st_w3_play.state_name = "SELECTING_HAND"
    st_w3_play.round = 7
    st_w3_play.hands_left = 2
    st_w3_play.discards_left = 1
    st_w3_play.chips = 1620
    st_w3_play.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=3000, boss=False)
    st_w3_play.jokers[3].ability["x_mult"] = 1.5
    h_w3_a3 = [
        _pick_card(st_w3_play.full_deck, "Ace", "H"),
        _pick_card(st_w3_play.full_deck, "Ace", "D"),
        _pick_card(st_w3_play.full_deck, "King", "D"),
        _pick_card(st_w3_play.full_deck, "Jack", "S"),
        _pick_card(st_w3_play.full_deck, "9", "S"),
        _pick_card(st_w3_play.full_deck, "6", "S"),
        _pick_card(st_w3_play.full_deck, "4", "S"),
        _pick_card(st_w3_play.full_deck, "3", "C"),
    ]
    for i_w3, cw3 in enumerate(h_w3_a3, start=1):
        cw3.index = i_w3
    st_w3_play.hand = h_w3_a3
    h_w3_a3_ids = {(c.rank, c.suit) for c in h_w3_a3}
    st_w3_play.remaining_deck = [c for c in st_w3_play.full_deck if (c.rank, c.suit) not in h_w3_a3_ids]
    cands_w3 = _candidate_discards(st_w3_play, "Two Pair")
    assert (0, 1, 2, 7) in [tuple(sorted(cd)) for cd in cands_w3], (
        f"A3 R7 with Crafty + Flush Lv2 and doomed 180-chip Pair must generate 4-Spade Flush draw candidate, got {cands_w3}"
    )
    hdec_w3_a3 = solve_hand(st_w3_play)
    assert hdec_w3_a3.action == "discard" and sorted(hdec_w3_a3.card_indices) == [1, 2, 3, 8], (
        f"A3 R7 needing 1380 in 2 hands must keep 4 Spades for Crafty Flush instead of doomed Pair, got {hdec_w3_a3}"
    )

    # 6. [W1 G1] Delayed Gratification + Droll in A1 R2 Big Blind (450): Step 0 vs Step 1+ discard symmetry MUST NOT procrastinate into 56-chip Pairs!
    st_dg = _base_state(deck="b_yellow", ante=1, money=4)
    st_dg.stake = 1
    st_dg.round = 2
    st_dg.state_name = "SELECTING_HAND"
    st_dg.hands_left = 4
    st_dg.discards_left = 3
    st_dg.discards_used = 0
    st_dg.chips = 0
    st_dg.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=450, boss=False)
    st_dg.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=0, visible=True)
    st_dg.hands["Flush"] = HandInfo(name="Flush", level=1, chips=35, mult=4, l_chips=15, l_mult=2, played=0, visible=True)
    st_dg.jokers = [
        JokerCard(index=1, key="j_faceless", name="Faceless Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_delayed_grat", name="Delayed Gratification", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_droll", name="Droll Joker", rarity=1, sell_cost=2, ability={"mult": 10}),
    ]
    h_dg = [
        _pick_card(st_dg.full_deck, "Queen", "H"),
        _pick_card(st_dg.full_deck, "9", "S"),
        _pick_card(st_dg.full_deck, "9", "C"),
        _pick_card(st_dg.full_deck, "4", "H"),
        _pick_card(st_dg.full_deck, "3", "H"),
        _pick_card(st_dg.full_deck, "7", "D"),
        _pick_card(st_dg.full_deck, "6", "D"),
        _pick_card(st_dg.full_deck, "2", "C"),
    ]
    for i_dg, cdg in enumerate(h_dg, start=1):
        cdg.index = i_dg
    st_dg.hand = h_dg
    dg_ids = {(c.rank, c.suit) for c in h_dg}
    st_dg.remaining_deck = [c for c in st_dg.full_deck if (c.rank, c.suit) not in dg_ids]
    hdec_dg = solve_hand(st_dg)
    assert hdec_dg.action == "discard", (
        f"With Droll (+10m Flush = 1120 chips) and 3 Hearts in A1 R2 Big Blind, Delayed Gratification must NOT procrastinate by playing 56-chip Pair, got {hdec_dg}"
    )

    # 7. [W1 G9] Held Justice (Glass x2) on 8-3 Boss with 0 discards (Burglar H=7) MUST NOT fire on a High Card trash-cycle hand!
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable
    st_just_cyc = _base_state(deck="b_yellow", ante=8, money=94)
    st_just_cyc.stake = 1
    st_just_cyc.round = 24
    st_just_cyc.state_name = "SELECTING_HAND"
    st_just_cyc.hands_left = 7
    st_just_cyc.discards_left = 0
    st_just_cyc.chips = 0
    st_just_cyc.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=100000, boss=True, disabled=True)
    st_just_cyc.hands["Two Pair"] = HandInfo(name="Two Pair", level=6, chips=120, mult=7, l_chips=20, l_mult=1, played=25, visible=True)
    st_just_cyc.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_clever", name="Clever Joker", rarity=1, edition="holo", sell_cost=3),
        JokerCard(index=4, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
    ]
    st_just_cyc.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", sell_cost=1, can_use=True, min_highlighted=1, max_highlighted=1),
    ]
    h_jc = [
        _pick_card(st_just_cyc.full_deck, "Ace", "S"),
        _pick_card(st_just_cyc.full_deck, "King", "H"),
        _pick_card(st_just_cyc.full_deck, "Queen", "D"),
        _pick_card(st_just_cyc.full_deck, "Jack", "S"),
        _pick_card(st_just_cyc.full_deck, "7", "D"),
        _pick_card(st_just_cyc.full_deck, "6", "C"),
        _pick_card(st_just_cyc.full_deck, "4", "S"),
        _pick_card(st_just_cyc.full_deck, "3", "C"),
    ]
    for i_jc, cjc in enumerate(h_jc, start=1):
        cjc.index = i_jc
    st_just_cyc.hand = h_jc
    jc_ids = {(c.rank, c.suit) for c in h_jc}
    st_just_cyc.remaining_deck = [c for c in st_just_cyc.full_deck if (c.rank, c.suit) not in jc_ids]
    cdec_jc = decide_in_round_consumable(st_just_cyc)
    assert cdec_jc is None, f"At H=7 D=0 with rainbow unmade hand on Two Pair build, must hold Justice instead of burning Glass on High Card trash cycle, got {cdec_jc}"

    # 8. [W3 G10] Ante 1-2 owning Cloud 9 + naked Acrobat (no flat scoring) MUST NOT stack a 2nd pure econ joker (Reserved Parking)!
    st_a1_ec = _base_state(deck="b_yellow", ante=1, money=7)
    st_a1_ec.stake = 1
    st_a1_ec.round = 2
    st_a1_ec.state_name = "SHOP"
    st_a1_ec.blind_on_deck = "Boss"
    st_a1_ec.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 300},
        "Big": {"state": "Defeated", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    st_a1_ec.jokers = [
        JokerCard(index=1, key="j_cloud_9", name="Cloud 9", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_a1_ec.shop_jokers = [
        ShopItem(index=1, sort_id=971, key="j_reserved_parking", set="Joker", name="Reserved Parking", cost=6, rarity=1),
    ]
    dec_a1_ec = solve_shop(st_a1_ec)
    assert dec_a1_ec.action != "buy_joker", f"Owning Cloud 9 + naked Acrobat in A1 must NOT buy a 2nd zero-scoring econ joker Reserved Parking, got {dec_a1_ec}"

    # 9. [W3 G8 & W4 G1] Acrobat holds Justice until H=1, and Director's Cut does NOT reroll winnable Pillar/Ox into Wall/Eye!
    st_acr_just = _base_state(deck="b_yellow", ante=7, money=20)
    st_acr_just.stake = 1
    st_acr_just.round = 21
    st_acr_just.state_name = "SELECTING_HAND"
    st_acr_just.hands_left = 4
    st_acr_just.discards_left = 3
    st_acr_just.chips = 0
    st_acr_just.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=140000, boss=True)
    st_acr_just.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=30, visible=True)
    st_acr_just.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 24}),
        JokerCard(index=4, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_acr_just.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", sell_cost=1, can_use=True, min_highlighted=1, max_highlighted=1),
    ]
    h_aj = [
        _pick_card(st_acr_just.full_deck, "Queen", "C"),
        _pick_card(st_acr_just.full_deck, "8", "H"),
        _pick_card(st_acr_just.full_deck, "8", "D"),
        _pick_card(st_acr_just.full_deck, "7", "S"),
        _pick_card(st_acr_just.full_deck, "4", "H"),
        _pick_card(st_acr_just.full_deck, "3", "C"),
        _pick_card(st_acr_just.full_deck, "2", "D"),
        _pick_card(st_acr_just.full_deck, "Ace", "S"),
    ]
    for i_aj, caj in enumerate(h_aj, start=1):
        caj.index = i_aj
    st_acr_just.hand = h_aj
    assert decide_in_round_consumable(st_acr_just) is None, "Owning Acrobat at H=4 must save Justice (Glass x2) for H=1 (x3 * x2 = x6)"

    # 10. [W4 G5] 8-3 Verdant Leaf Buffoon Pack MUST NOT sell Swashbuckler(holo) for zero-scoring Sixth Sense!
    st_vl_pk = _base_state(deck="b_yellow", ante=8, money=8)
    st_vl_pk.stake = 1
    st_vl_pk.round = 22
    st_vl_pk.state_name = "BUFFOON_PACK"
    st_vl_pk.pack_type = "BUFFOON_PACK"
    st_vl_pk.pack_choices_left = 1
    st_vl_pk.blind_on_deck = "Boss"
    st_vl_pk.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Defeated", "chips_needed": 75000},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Upcoming", "chips_needed": 100000},
    }
    st_vl_pk.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, edition="holo", sell_cost=4, ability={"mult": 12}),
        JokerCard(index=5, key="j_steel_joker", name="Steel Joker", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
    ]
    st_vl_pk.pack_cards = [
        {"index": 1, "key": "j_sixth_sense", "name": "Sixth Sense", "set": "Joker", "rarity": 2, "cost": 6, "can_select": True},
        {"index": 2, "key": "j_mad", "name": "Mad Joker", "set": "Joker", "rarity": 1, "cost": 4, "can_select": True},
    ]
    pdec_vl = solve_pack(st_vl_pk)
    assert pdec_vl.action != "sell_joker", f"On 8-3 Verdant Leaf, must NOT sell Swashbuckler(holo) in Buffoon Pack for zero-scoring Sixth Sense, got {pdec_vl}"

    # 11. Guard against global side effects: Merry Andy / Manacle hand_size=7 keeps Tribe Flush, and 1/2 off-archetype Planet does NOT overwrite last_tarot_planet!
    from balatro_ai.solver.consumable_solver import infer_primary_hand_and_suit
    st_merry = _base_state(deck="b_yellow", ante=5, money=20)
    st_merry.hand_size = 7
    st_merry.discards_left = 6
    st_merry.hands["Flush"] = HandInfo(name="Flush", level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=8, visible=True)
    st_merry.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=2, visible=True)
    st_merry.jokers = [
        JokerCard(index=1, key="j_merry_andy", name="Merry Andy", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4),
    ]
    assert infer_primary_hand_and_suit(st_merry)[0] == "Flush", "Merry Andy (hand_size=7 without Stuntman) must NOT flip Tribe Flush build to Pair"
    st_stunt_tri = copy.deepcopy(st_merry)
    st_stunt_tri.jokers[0] = JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4)
    assert infer_primary_hand_and_suit(st_stunt_tri)[0] == "Pair", "Stuntman (hand_size=7 with Paint Brush) MUST pivot away from unshaped Flush"

    st_unclog = copy.deepcopy(st_w6g4)
    st_unclog.consumable_slots = 2
    st_unclog.last_tarot_planet = "c_mercury"
    st_unclog.consumables = [
        ConsumableCard(index=1, key="c_mars", set="Planet", name="Mars", sell_cost=1, can_use=True),
    ]
    assert decide_shop_consumable(st_unclog) is None, "1/2 unclogged off-archetype Planet must NOT auto-use and overwrite last_tarot_planet"

    # 12. [W4 G3 & W5 G6] Blueprint + Acrobat switches copier target on final hand (eff_hl=1 -> x9), and Campfire is NOT dumped for Misprint!
    from balatro_ai.solver.shop_solver import _eval_blind_survival
    st_bp_acr = _base_state(deck="b_yellow", ante=8, money=9)
    st_bp_acr.stake = 1
    st_bp_acr.round = 22
    st_bp_acr.state_name = "SHOP"
    st_bp_acr.hand_size = 6
    st_bp_acr.hands["High Card"] = HandInfo(name="High Card", level=4, chips=35, mult=4, l_chips=10, l_mult=1, played=28, visible=True)
    st_bp_acr.blind_on_deck = "Boss"
    st_bp_acr.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Defeated", "chips_needed": 75000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Upcoming", "chips_needed": 100000},
    }
    st_bp_acr.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    _, mean_bp_acr, _ = _eval_blind_survival(st_bp_acr, 100000.0, "High Card", boss_blind=None, n_samples=4, is_ante8_final=True)
    assert mean_bp_acr >= 150000.0, f"Blueprint + Supernova + Acrobat must dynamically copy Supernova on H>1 and Acrobat (x9) on H=1 (~180k+), got {mean_bp_acr}"


def test_green_stake_g1_root_cause_fixes() -> None:
    """Green Stake G1 regression tests covering all diagnosed baseline loss patterns."""
    import copy
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_shop_consumable, solve_pack
    from balatro_ai.solver.shop_solver import choose_verdant_leaf_sell

    # 1. Campfire has NO phantom immediate credit: at A7 Small (60k) with $51 and 1.0x Campfire, must spend/reroll/cycle instead of leaving!
    st_cf = _base_state(deck="b_yellow", ante=7, money=51)
    st_cf.stake = 3
    st_cf.state_name = "SHOP"
    st_cf.reroll_cost = 5
    st_cf.blind_on_deck = "Small"
    st_cf.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 60000},
        "Big": {"state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 120000},
    }
    st_cf.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_cf.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 26}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.0}),
        JokerCard(index=5, key="j_gros_michel", name="Gros Michel", rarity=1, sell_cost=2, ability={"extra": {"mult": 15}}),
    ]
    st_cf.shop_jokers = [
        ShopItem(index=1, sort_id=951, key="c_earth", set="Planet", name="Earth", cost=3, can_buy_and_use=True),
    ]
    dec_cf = solve_shop(st_cf)
    assert dec_cf.action != "next_round", f"Campfire at 1.0x with $51 must prep/cycle/reroll before 60k Small Blind, got {dec_cf}"

    # 1b. Off-archetype Planet (Earth) held with Campfire on Pair build MUST be SOLD for Campfire +0.25x, never used!
    st_cf_c = copy.deepcopy(st_cf)
    st_cf_c.consumables = [
        ConsumableCard(index=1, sort_id=952, key="c_earth", set="Planet", name="Earth", sell_cost=1, can_use=True)
    ]
    cdec_cf = decide_shop_consumable(st_cf_c)
    assert cdec_cf is not None and cdec_cf.action == "sell" and cdec_cf.index == 1, f"Expected selling Earth for Campfire, got {cdec_cf}"

    # 2. Verdant Leaf H=1 mid-round: MUST preserve played_this_round for Card Sharp & never sell when hand is already lethal!
    st_vl = _base_state(deck="b_yellow", ante=8, money=12)
    st_vl.stake = 3
    st_vl.state_name = "SELECTING_HAND"
    st_vl.hands_left = 1
    st_vl.discards_left = 0
    st_vl.chips = 160512
    st_vl.blind = BlindInfo(name="Verdant Leaf", key="bl_final_leaf", chips_needed=200000, boss=True, disabled=False)
    st_vl.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=30, played_this_round=3, visible=True)
    st_vl.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 140}}),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 55}),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_vl.hand = [
        PlayingCard(index=1, sort_id=1, rank="King", rank_id=13, suit="Spades", base_chips=10, debuff=True),
        PlayingCard(index=2, sort_id=2, rank="King", rank_id=13, suit="Hearts", base_chips=10, debuff=True),
        PlayingCard(index=3, sort_id=3, rank="9", rank_id=9, suit="Clubs", base_chips=9, debuff=True),
        PlayingCard(index=4, sort_id=4, rank="4", rank_id=4, suit="Diamonds", base_chips=4, debuff=True),
    ]
    assert choose_verdant_leaf_sell(st_vl) is None, "Must NOT sell Card Sharp on H=1 when Pair already deterministically beats Verdant Leaf!"

    # 3. Green Stake Ante 4 principal preservation: crushing Boss (60k vs 16k) at $15 with $7 reroll must NOT burn cash below $25!
    st_ec = _base_state(deck="b_yellow", ante=4, money=15)
    st_ec.stake = 3
    st_ec.state_name = "SHOP"
    st_ec.reroll_cost = 7
    st_ec.blind_on_deck = "Boss"
    st_ec.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 8000},
        "Big": {"state": "Defeated", "chips_needed": 12000},
        "Boss": {"key": "bl_flint", "name": "The Flint", "state": "Upcoming", "chips_needed": 16000},
    }
    st_ec.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=14, visible=True)
    st_ec.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 22}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
    ]
    st_ec.shop_jokers = []
    st_ec.shop_boosters = [ShopItem(index=1, sort_id=955, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4)]
    dec_ec = solve_shop(st_ec)
    assert dec_ec.action == "next_round", f"Crushing A4 Boss at $15 with $7 reroll must protect interest cap, got {dec_ec}"

    # 3b. Early $10 non-econ voucher at $12 on Green Stake Ante 2 must NOT wipe cash to $2!
    st_v2 = _base_state(deck="b_yellow", ante=2, money=12)
    st_v2.stake = 3
    st_v2.state_name = "SHOP"
    st_v2.reroll_cost = 5
    st_v2.blind_on_deck = "Big"
    st_v2.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 900},
        "Big": {"state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 1800},
    }
    st_v2.jokers = [
        JokerCard(index=1, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
    ]
    st_v2.shop_vouchers = [ShopItem(index=1, sort_id=956, key="v_wasteful", set="Voucher", name="Wasteful", cost=10)]
    dec_v2 = solve_shop(st_v2)
    assert dec_v2.action != "buy_voucher", f"Must not drain $12 -> $2 on Wasteful voucher in A2 Green Stake, got {dec_v2}"

    # 4. Red Card (+30 Mult) MUST NOT skip $20 Hermit in an Arcana Pack just for +3 Mult!
    st_rc = _base_state(deck="b_yellow", ante=5, money=25)
    st_rc.stake = 3
    st_rc.state_name = "TAROT_PACK"
    st_rc.pack_type = "ARCANA_PACK"
    st_rc.pack_choices_left = 1
    st_rc.jokers = [
        JokerCard(index=1, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 30}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_rc.pack_cards = [
        {"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
        {"index": 2, "key": "c_lovers", "set": "Tarot", "name": "The Lovers", "can_select": True},
    ]
    pdec_rc = solve_pack(st_rc)
    assert pdec_rc.action == "pack_select" and pdec_rc.index == 1, f"Red Card must take +$20 Hermit over +3 Mult skip, got {pdec_rc}"

    # 5. Bootstraps + Acrobat at $77 cash lagging behind Green Stake A6 Boss (72k) MUST reroll instead of hoarding!
    st_bs = _base_state(deck="b_yellow", ante=6, money=77)
    st_bs.stake = 3
    st_bs.state_name = "SHOP"
    st_bs.reroll_cost = 5
    st_bs.blind_on_deck = "Boss"
    st_bs.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 36000},
        "Big": {"state": "Defeated", "chips_needed": 54000},
        "Boss": {"key": "bl_goad", "name": "The Goad", "state": "Upcoming", "chips_needed": 72000},
    }
    st_bs.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=16, visible=True)
    st_bs.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3, ability={"extra": {"mult": 2, "dollars": 5}}),
        JokerCard(index=3, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
    ]
    dec_bs = solve_shop(st_bs)
    assert dec_bs.action == "reroll", f"Bootstraps + Acrobat at $77 lagging behind 72k A6 Boss must reroll, got {dec_bs}"

    # 6. tag_boss on A5 Big MUST NOT skip when current Boss (The Goad) is already comfortably beaten!
    st_tb = _base_state(deck="b_yellow", ante=5, money=25)
    st_tb.stake = 3
    st_tb.blind_on_deck = "Big"
    st_tb.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 20000},
        "Big": {"key": "bl_big", "state": "Select", "chips_needed": 30000, "tag_key": "tag_boss"},
        "Boss": {"key": "bl_goad", "name": "The Goad", "state": "Upcoming", "chips_needed": 40000},
    }
    st_tb.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=22, visible=True)
    st_tb.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 32}),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    assert solve_blind_select(st_tb).action == "select_blind", "Must NOT skip A5 Big for tag_boss when The Goad is already comfortably winnable!"

    # 7. The Wheel boss handicap is physically modeled in deck_sim (Flush/face builds score strictly lower vs The Wheel than vanilla)
    from balatro_ai.solver.deck_sim import simulate_blind_survival_prob
    from balatro_ai.solver.shop_solver import _MULT_KEYS, _XMULT_KEYS
    st_wh = _base_state(deck="b_yellow", ante=6, money=14)
    st_wh.stake = 3
    st_wh.targets = {"ancient_suit": "Hearts"}
    st_wh.jokers = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120}}),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=5, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3),
    ]
    _, _, m_van, _ = simulate_blind_survival_prob(st_wh, st_wh.jokers, 72000.0, "Flush", _XMULT_KEYS, _MULT_KEYS, n_samples=6, boss_blind=None)
    _, _, m_whl, _ = simulate_blind_survival_prob(
        st_wh, st_wh.jokers, 72000.0, "Flush", _XMULT_KEYS, _MULT_KEYS, n_samples=6,
        boss_blind=BlindInfo(name="The Wheel", key="bl_wheel", chips_needed=72000, boss=True),
    )
    assert m_whl < m_van * 0.92, f"The Wheel must discount Flush/face builds vs vanilla ({m_whl:.0f} vs {m_van:.0f})"


def test_green_stake_g6_root_cause_fixes() -> None:
    """Verify G6 Green Stake fixes from G5 80-game forensic audit (Boss reroll suicides, Stencil+Judgement, Pre-Boss swaps, Needle Justice, Cerulean Bell)."""
    import copy
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable, decide_shop_consumable, solve_pack
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.shop_solver import solve_blind_select, solve_shop

    # 1. [235751] Ante 8 Crimson Heart (200k) with 280k build at $10 cash MUST NOT reroll into Violet Vessel (600k)!
    st_ch8 = _base_state(deck="b_yellow", ante=8, money=10)
    st_ch8.stake = 3
    st_ch8.state_name = "BLIND_SELECT"
    st_ch8.blind_on_deck = "Boss"
    st_ch8.vouchers = ["v_directors_cut"]
    st_ch8.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=38, visible=True)
    st_ch8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000},
    }
    st_ch8.jokers = [
        JokerCard(index=1, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=15, ability={"mult": 73}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=18),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=18),
        JokerCard(index=4, key="j_gift", name="Gift Card", rarity=2, sell_cost=18),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", edition="foil", rarity=2, sell_cost=19, ability={"extra": {"Xmult": 3}}),
    ]
    assert solve_blind_select(st_ch8).action == "select_blind", "Must NOT reroll 280k Crimson Heart into Violet Vessel!"

    # 2. [000542 / 000639 / 001235] Ante 5 The Hook (Two Pair) & The Fish ($10->$0) MUST NOT reroll into The Wall / Tooth!
    st_hk5 = _base_state(deck="b_yellow", ante=5, money=22)
    st_hk5.stake = 3
    st_hk5.state_name = "BLIND_SELECT"
    st_hk5.blind_on_deck = "Boss"
    st_hk5.vouchers = ["v_directors_cut"]
    st_hk5.hands["Two Pair"] = HandInfo(name="Two Pair", level=4, chips=80, mult=5, l_chips=20, l_mult=1, played=19, visible=True)
    st_hk5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 40000},
    }
    st_hk5.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Two Pair"}),
        JokerCard(index=4, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 30}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    assert solve_blind_select(st_hk5).action == "select_blind", "Must NOT reroll The Hook on Two Pair into The Wall!"

    st_f5 = _base_state(deck="b_yellow", ante=5, money=10)
    st_f5.stake = 3
    st_f5.state_name = "BLIND_SELECT"
    st_f5.blind_on_deck = "Boss"
    st_f5.vouchers = ["v_directors_cut"]
    st_f5.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_f5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_fish", "name": "The Fish", "state": "Select", "chips_needed": 40000},
    }
    st_f5.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_photograph", name="Photograph", edition="polychrome", rarity=1, sell_cost=4),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
    ]
    assert solve_blind_select(st_f5).action == "select_blind", "Must NOT spend last $10 rerolling The Fish!"

    # 3. [235951_A7] Holding c_judgement with Joker Stencil MUST NEVER use Judgement in-round or in-shop!
    st_js = _base_state(deck="b_yellow", ante=7, money=10)
    st_js.stake = 3
    st_js.state_name = "SELECTING_HAND"
    st_js.joker_slots = 5
    st_js.hands_left = 4
    st_js.discards_left = 3
    st_js.blind = BlindInfo(key="bl_psychic", name="The Psychic", chips_needed=120000, boss=True, disabled=False)
    st_js.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=30, visible=True)
    st_js.jokers = [
        JokerCard(index=1, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120}}),
        JokerCard(index=4, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4, ability={"x_mult": 2}),
    ]
    st_js.consumables = [ConsumableCard(index=1, key="c_judgement", set="Tarot", name="Judgement", can_use=True, sell_cost=1)]
    st_js.hand = [_card(i, r, s) for i, (r, s) in enumerate([("Ace", "Spades"), ("Ace", "Hearts"), ("King", "Clubs"), ("9", "Diamonds"), ("7", "Spades"), ("5", "Hearts"), ("3", "Clubs"), ("2", "Diamonds")], 1)]
    assert decide_in_round_consumable(st_js) is None, "Must NEVER use Judgement in-round when owning Joker Stencil!"
    st_js_shop = copy.copy(st_js)
    st_js_shop.state_name = "SHOP"
    st_js_shop.blind_on_deck = "Boss"
    st_js_shop.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_psychic", "name": "The Psychic", "state": "Select", "chips_needed": 120000}}
    dec_js_shop = decide_shop_consumable(st_js_shop)
    assert dec_js_shop is not None and dec_js_shop.action == "sell", f"Shop should sell Judgement to protect Stencil, got {dec_js_shop}"

    # 4. [001326] Ante 6 pre-Boss shop MUST NOT swap Reserved Parking(holo +10 Mult) -> 1.0x Hologram!
    st_holo6 = _base_state(deck="b_yellow", ante=6, money=8)
    st_holo6.stake = 3
    st_holo6.state_name = "SHOP"
    st_holo6.reroll_cost = 20
    st_holo6.blind_on_deck = "Boss"
    st_holo6.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=25, visible=True)
    st_holo6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_window", "name": "The Window", "state": "Select", "chips_needed": 72000},
    }
    st_holo6.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 140}}),
        JokerCard(index=2, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=2, ability={"mult": 26}),
        JokerCard(index=3, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 11}),
        JokerCard(index=4, key="j_reserved_parking", name="Reserved Parking", edition="holo", rarity=1, sell_cost=4),
        JokerCard(index=5, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.5}),
    ]
    st_holo6.shop_jokers = [
        ShopItem(index=1, sort_id=981, key="j_hologram", set="Joker", name="Hologram", cost=7, rarity=2, ability={"x_mult": 1.0}),
    ]
    dec_h6 = solve_shop(st_holo6)
    assert dec_h6.action != "sell_joker", f"Must NOT swap Reserved Parking(holo) for 1.0x Hologram right before A6 Boss: {dec_h6}"

    # 5. [001917] Unfed 1.0x Vampire with 0 enhanced cards MUST NOT be swap-locked in A3!
    st_v3 = _base_state(deck="b_yellow", ante=3, money=12)
    st_v3.stake = 3
    st_v3.state_name = "SHOP"
    st_v3.reroll_cost = 20
    st_v3.blind_on_deck = "Boss"
    st_v3.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 5200},
    }
    st_v3.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.0}),
    ]
    st_v3.shop_jokers = [
        ShopItem(index=1, sort_id=982, key="j_gros_michel", set="Joker", name="Gros Michel", cost=5, rarity=1, ability={"mult": 15}),
    ]
    dec_v3 = solve_shop(st_v3)
    assert dec_v3.action == "sell_joker" and dec_v3.index == 5, f"Unfed 1.0x Vampire with 0 enhanced cards must be swappable: {dec_v3}"

    # 6. [235903] The Needle (H=1 D=2, 20k) holding Justice MUST use Glass for immediate lethal instead of discarding!
    st_nj = _base_state(deck="b_yellow", ante=5, money=4)
    st_nj.stake = 3
    st_nj.state_name = "SELECTING_HAND"
    st_nj.hands_left = 1
    st_nj.discards_left = 2
    st_nj.chips = 0
    st_nj.blind = BlindInfo(key="bl_needle", name="The Needle", chips_needed=20000, boss=True, disabled=False)
    st_nj.hands["Flush"] = HandInfo(name="Flush", level=7, chips=125, mult=16, l_chips=15, l_mult=2, played=12, visible=True)
    st_nj.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 21}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_egg", name="Egg", edition="foil", rarity=1, sell_cost=6),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_nj.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True, sell_cost=1)]
    st_nj.hand = [
        _card(1, "Ace", "Diamonds"),
        _card(2, "King", "Diamonds"),
        _card(3, "Jack", "Diamonds"),
        _card(4, "10", "Diamonds"),
        _card(5, "4", "Diamonds"),
        _card(6, "9", "Clubs"),
        _card(7, "5", "Spades"),
        _card(8, "2", "Hearts"),
    ]
    cdec_nj = decide_in_round_consumable(st_nj)
    assert cdec_nj is not None and cdec_nj.action == "use" and cdec_nj.index == 1 and cdec_nj.targets and cdec_nj.targets[0] in (1, 2, 3, 4, 5), (
        f"The Needle H=1 holding Justice must glass a Flush card for lethal instead of discarding! Got {cdec_nj}"
    )

    # 7. [001337] Standard Pack with Red Seal+Holo & Glass on 52-card deck with Red Card MUST pick instead of skipping!
    st_sp = _base_state(deck="b_yellow", ante=5, money=25)
    st_sp.stake = 3
    st_sp.state_name = "STANDARD_PACK"
    st_sp.pack_type = "STANDARD_PACK"
    st_sp.pack_choices_left = 1
    st_sp.blind_on_deck = "Boss"
    st_sp.hands["Two Pair"] = HandInfo(name="Two Pair", level=4, chips=80, mult=5, l_chips=20, l_mult=1, played=20, visible=True)
    st_sp.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_wheel", "name": "The Wheel", "state": "Select", "chips_needed": 40000},
    }
    st_sp.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 24}),
        JokerCard(index=4, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 2.0}),
    ]
    st_sp.pack_cards = [
        {"index": 1, "key": "c_jack_d", "set": "Enhanced", "rank": "Jack", "suit": "Diamonds", "enhancement": "m_gold", "seal": "Red", "edition": "holo", "can_select": True},
        {"index": 2, "key": "c_ace_s", "set": "Default", "rank": "Ace", "suit": "Spades", "enhancement": "none", "seal": None, "edition": None, "can_select": True},
        {"index": 3, "key": "c_ace_s_g", "set": "Enhanced", "rank": "Ace", "suit": "Spades", "enhancement": "m_glass", "seal": None, "edition": None, "can_select": True},
    ]
    pdec_sp = solve_pack(st_sp)
    assert pdec_sp.action == "pack_select" and pdec_sp.index in (1, 3), f"Must NOT skip Red Seal/Glass Standard Pack: {pdec_sp}"

    # 8. [001928] Cerulean Bell Flush build (Smeared + Tribe + Seeing Double + Green +72) with D=3 discards must discard instead of wasting High Card!
    st_cb = _base_state(deck="b_yellow", ante=8, money=3)
    st_cb.stake = 3
    st_cb.state_name = "SELECTING_HAND"
    st_cb.hands_left = 4
    st_cb.discards_left = 3
    st_cb.chips = 0
    st_cb.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=200000, boss=True, disabled=False)
    st_cb.hands["Flush"] = HandInfo(name="Flush", level=7, chips=125, mult=16, l_chips=15, l_mult=2, played=30, visible=True)
    st_cb.hands["High Card"] = HandInfo(name="High Card", level=3, chips=25, mult=3, l_chips=10, l_mult=1, played=29, visible=True)
    st_cb.jokers = [
        JokerCard(index=1, key="j_smeared", name="Smeared Joker", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", edition="holo", rarity=1, sell_cost=3),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 72}),
        JokerCard(index=4, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4, ability={"Xmult": 2}),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", edition="foil", rarity=2, sell_cost=4, ability={"extra": 2}),
    ]
    # 4 black + 4 red cards, forced card is 7C (no Flush in hand!)
    st_cb.hand = [
        _card(1, "7", "Clubs"),
        _card(2, "9", "Spades"),
        _card(3, "Ace", "Spades"),
        _card(4, "5", "Clubs"),
        _card(5, "Queen", "Hearts"),
        _card(6, "8", "Diamonds"),
        _card(7, "4", "Hearts"),
        _card(8, "2", "Diamonds"),
    ]
    st_cb.hand[0].forced_selection = True
    hdec_cb = solve_hand(st_cb)
    assert hdec_cb.action == "discard", f"Cerulean Bell Flush build with Green(+72) and D=3 must discard instead of wasting High Card! Got {hdec_cb}"


def test_green_stake_g7_root_cause_fixes() -> None:
    """Verify G7 Green Stake fixes from G6 80-game forensic audit (Ride the Bus 0-mult, Needle Justice/Arcana, A8 Temperance, Director's Cut $0, Riff-raff 5/5, Cavendish A2, Verdant Leaf, Reserved Parking/Tooth)."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.shop_solver import (
        _clone_state_with_mods,
        _eval_blind_survival,
        _expected_joker_econ_per_round,
        choose_verdant_leaf_sell,
        evaluate_state_utility,
        solve_shop,
    )

    # 1. [010554] A1 R1 0-mult Ride the Bus MUST NOT crash Big Blind(450) survival from 86% to 30%!
    st_rtb = _base_state(deck="b_yellow", ante=1, money=17)
    st_rtb.stake = 3
    st_rtb.state_name = "SHOP"
    st_rtb.blind_on_deck = "Big"
    st_rtb.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_manacle", "name": "The Manacle", "state": "Upcoming", "chips_needed": 600},
    }
    rtb_j = JokerCard(index=1, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=3, ability={"mult": 0})
    st_rtb_with = _clone_state_with_mods(st_rtb, [rtb_j], money=11, vouchers=[])
    p_base_rtb = _eval_blind_survival(st_rtb, 450, "Pair", n_samples=6)[0]
    p_with_rtb = _eval_blind_survival(st_rtb_with, 450, "Pair", n_samples=6)[0]
    assert p_with_rtb >= p_base_rtb - 0.08, f"0-mult Ride the Bus must not tank A1 survival: base={p_base_rtb:.2f}, with={p_with_rtb:.2f}"
    assert evaluate_state_utility(st_rtb_with, n_samples=4) > evaluate_state_utility(st_rtb, n_samples=4), "A1 R1 Ride the Bus ($6) must have positive utility!"

    # 2. [005845] A7 pre-Needle shop offering $3 Justice MUST buy Justice to survive The Needle!
    st_nj7 = _base_state(deck="b_yellow", ante=7, money=16)
    st_nj7.stake = 3
    st_nj7.state_name = "SHOP"
    st_nj7.reroll_cost = 20
    st_nj7.blind_on_deck = "Boss"
    st_nj7.hands["Two Pair"] = HandInfo(name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=25, visible=True)
    st_nj7.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 60000},
    }
    st_nj7.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 140}}),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 36}),
        JokerCard(index=4, key="j_crazy", name="Crazy Joker", edition="polychrome", rarity=1, sell_cost=4),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 2.0}),
    ]
    st_nj7.shop_jokers = [
        ShopItem(index=1, sort_id=971, key="c_justice", set="Tarot", name="Justice", cost=3, can_buy_and_use=False),
    ]
    dec_nj7 = solve_shop(st_nj7)
    assert dec_nj7.action == "buy_joker" and dec_nj7.index == 1, f"Must buy $3 Justice before lethal A7 The Needle! Got {dec_nj7}"

    # 3. [005430] A8 R23 shop at $8 with Egg ($35 sell) and $3 Temperance + $4 Celestial Pack MUST use Temperance FIRST!
    st_tp8 = _base_state(deck="b_yellow", ante=8, money=8)
    st_tp8.stake = 3
    st_tp8.state_name = "SHOP"
    st_tp8.blind_on_deck = "Boss"
    st_tp8.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=32, visible=True)
    st_tp8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 200000},
    }
    st_tp8.jokers = [
        JokerCard(index=1, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=3, ability={"mult": 50}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=3),
        JokerCard(index=4, key="j_egg", name="Egg", rarity=1, sell_cost=38),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
    ]
    st_tp8.shop_jokers = [
        ShopItem(index=1, sort_id=972, key="c_temperance", set="Tarot", name="Temperance", cost=3, can_buy_and_use=True),
    ]
    st_tp8.shop_boosters = [
        ShopItem(index=1, sort_id=973, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4),
    ]
    dec_tp8 = solve_shop(st_tp8)
    assert dec_tp8.action == "buy_and_use" and dec_tp8.index == 1, f"Must cash in $3->$50 Temperance BEFORE opening packs in A8 R23! Got {dec_tp8}"

    # 4. [010620 & 011401] Never buy Director's Cut leaving $0 before A6 Boss; never buy v_recyclomancy leaving $4 in A8 when dying!
    st_dc6 = _base_state(deck="b_yellow", ante=6, money=10)
    st_dc6.stake = 3
    st_dc6.state_name = "SHOP"
    st_dc6.reroll_cost = 20
    st_dc6.blind_on_deck = "Boss"
    st_dc6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_water", "name": "The Water", "state": "Select", "chips_needed": 72000},
    }
    st_dc6.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 24}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_dc6.shop_vouchers = [ShopItem(index=1, sort_id=974, key="v_directors_cut", set="Voucher", name="Director's Cut", cost=10)]
    assert solve_shop(st_dc6).action != "buy_voucher", "Must NEVER buy Director's Cut for last $10 leaving $0 before Boss!"

    st_rec8 = _base_state(deck="b_yellow", ante=8, money=14)
    st_rec8.stake = 3
    st_rec8.state_name = "SHOP"
    st_rec8.reroll_cost = 20
    st_rec8.blind_on_deck = "Small"
    st_rec8.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 100000},
        "Big": {"state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Upcoming", "chips_needed": 200000},
    }
    st_rec8.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_popcorn", name="Popcorn", edition="holo", rarity=1, sell_cost=2, ability={"mult": 8}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_rec8.shop_vouchers = [ShopItem(index=1, sort_id=975, key="v_recyclomancy", set="Voucher", name="Recyclomancy", cost=10)]
    assert solve_shop(st_rec8).action != "buy_voucher", "Must NOT blow last $14->$4 on v_recyclomancy in A8 when dying to Boss!"

    # 5. [011041 & 010110] Riff-raff at 5/5 full slots generates $0 econ; A2 Buffoon Pack picks Cavendish over Abstract when A2 is safe!
    st_rr5 = _base_state(deck="b_yellow", ante=2, money=15)
    st_rr5.stake = 3
    st_rr5.joker_slots = 5
    st_rr5.jokers = [
        JokerCard(index=1, key="j_riff_raff", name="Riff-raff", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 6}),
        JokerCard(index=3, key="j_popcorn", name="Popcorn", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
    ]
    assert _expected_joker_econ_per_round(st_rr5.jokers[0], st_rr5, "Pair") == 0.0, "Riff-raff at 5/5 full slots produces $0!"

    st_cav2 = _base_state(deck="b_yellow", ante=2, money=12)
    st_cav2.stake = 3
    st_cav2.state_name = "BUFFOON_PACK"
    st_cav2.pack_type = "BUFFOON_PACK"
    st_cav2.pack_choices_left = 1
    st_cav2.blind_on_deck = "Small"
    st_cav2.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 900},
        "Big": {"state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 1800},
    }
    st_cav2.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_todo_list", name="To Do List", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_walkie_talkie", name="Walkie Talkie", rarity=1, sell_cost=2),
    ]
    st_cav2.pack_cards = [
        {"index": 1, "key": "j_cavendish", "set": "Joker", "name": "Cavendish", "rarity": 1, "cost": 4, "ability": {"extra": {"Xmult": 3, "odds": 1000}}, "can_select": True},
        {"index": 2, "key": "j_abstract", "set": "Joker", "name": "Abstract Joker", "rarity": 1, "cost": 4, "ability": {"extra": 3}, "can_select": True},
    ]
    pdec_cav = solve_pack(st_cav2)
    assert pdec_cav.action == "pack_select" and pdec_cav.index == 1, f"A2 Buffoon Pack must pick 3x Cavendish over Abstract! Got {pdec_cav}"

    # 6. [010640 & 005200] Block A5 Photo -> 1.0x Hologram at $11 AND A5 Photo -> Bull at $14!
    st_ph5 = _base_state(deck="b_yellow", ante=5, money=11)
    st_ph5.stake = 3
    st_ph5.state_name = "SHOP"
    st_ph5.reroll_cost = 20
    st_ph5.blind_on_deck = "Big"
    st_ph5.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_ph5.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Select", "chips_needed": 30000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 40000},
    }
    st_ph5.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120}}),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2, "type": "Pair"}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_ph5.shop_jokers = [
        ShopItem(index=1, sort_id=976, key="j_hologram", set="Joker", name="Hologram", cost=7, rarity=2, ability={"x_mult": 1.0}),
    ]
    dec_ph5 = solve_shop(st_ph5)
    assert not (dec_ph5.action == "sell_joker" and dec_ph5.index == 5), f"Must NOT swap live Photograph -> 1.0x Hologram at $11 in A5! Got {dec_ph5}"

    # 7. [011138] Verdant Leaf H=4 owning Negative Wrathful Joker + held Chariot MUST sell Negative Wrathful on Hand 1!
    st_vl = _base_state(deck="b_yellow", ante=8, money=2)
    st_vl.stake = 3
    st_vl.state_name = "SELECTING_HAND"
    st_vl.hands_left = 4
    st_vl.hands_played = 0
    st_vl.discards_left = 3
    st_vl.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=200000, boss=True, disabled=False)
    st_vl.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=35, visible=True)
    for cd in st_vl.full_deck:
        cd.debuff = True
    st_vl.jokers = [
        JokerCard(index=1, key="j_wrathful_joker", name="Wrathful Joker", edition="negative", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=4, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, ability={"mult": 16}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=6, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_vl.consumables = [ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot", can_use=True, sell_cost=1)]
    st_vl.hand = [_card(i, r, s) for i, (r, s) in enumerate([("King", "Hearts"), ("King", "Clubs"), ("9", "Diamonds"), ("8", "Spades"), ("7", "Hearts"), ("5", "Diamonds"), ("3", "Clubs"), ("2", "Hearts")], 1)]
    for hc in st_vl.hand:
        hc.debuff = True
    assert choose_verdant_leaf_sell(st_vl) == 1, f"Must sell Negative Wrathful on H=4 of Verdant Leaf! Got {choose_verdant_leaf_sell(st_vl)}"

    # 8. [004853] Flush-only build on The Tooth (H=4 D=3) MUST discard instead of burning Hand 1 on 516-pt Pair!
    st_t5 = _base_state(deck="b_yellow", ante=5, money=12)
    st_t5.stake = 3
    st_t5.state_name = "SELECTING_HAND"
    st_t5.hands_left = 4
    st_t5.discards_left = 3
    st_t5.chips = 0
    st_t5.blind = BlindInfo(key="bl_tooth", name="The Tooth", chips_needed=40000, boss=True, disabled=False)
    st_t5.hands["Flush"] = HandInfo(name="Flush", level=7, chips=125, mult=16, l_chips=15, l_mult=2, played=25, visible=True)
    st_t5.jokers = [
        JokerCard(index=1, key="j_droll", name="Droll Joker", rarity=1, sell_cost=2, ability={"t_mult": 10, "type": "Flush"}),
        JokerCard(index=2, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4, ability={"x_mult": 4}),
    ]
    st_t5.hand = [
        _card(1, "Queen", "Spades"),
        _card(2, "8", "Spades"),
        _card(3, "5", "Spades"),
        _card(4, "9", "Hearts"),
        _card(5, "9", "Clubs"),
        _card(6, "Ace", "Hearts"),
        _card(7, "Jack", "Clubs"),
        _card(8, "4", "Diamonds"),
    ]
    hdec_t5 = solve_hand(st_t5)
    assert hdec_t5.action == "discard", f"Flush-only build on The Tooth H=4 D=3 must discard instead of playing 516-pt Pair! Got {hdec_t5}"


def test_green_stake_g8_root_cause_fixes() -> None:
    """Regression suite for G8 structural fixes (strong-xMult capital allocation, A1 unscaled guard, Crimson Heart K/Q keep, Lucky RNG final-hand rollout, A4 Justice vs Wheel, A8 overkill swap lock)."""
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.hand_solver import _keep_value, solve_hand
    from balatro_ai.solver.shop_solver import _count_strong_xmult, solve_shop

    # 1. _count_strong_xmult excludes solo Photograph, Acrobat, Dusk, Seeing Double, and 1.0x unscaled scalers
    st_cnt = _base_state(deck="b_yellow", ante=5, money=25)
    st_cnt.stake = 3
    j_solo_weak = [
        JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=3, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.0}),
        JokerCard(index=4, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3, ability={"extra": 2}),
    ]
    assert _count_strong_xmult(j_solo_weak, "Pair", state=st_cnt) == 0
    j_two_strong = [
        JokerCard(index=1, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
    ]
    assert _count_strong_xmult(j_two_strong, "Pair", state=st_cnt) == 2

    # 2. [015233] Ante 1 R1 with 0 scoring jokers must NOT pick 1.0x Constellation/Obelisk over immediate +Mult Joker!
    st_a1 = _base_state(deck="b_yellow", ante=1, money=12)
    st_a1.stake = 3
    st_a1.state_name = "SHOP"
    st_a1.blind_on_deck = "Big"
    st_a1.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Select", "chips_needed": 450},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    st_a1.jokers = []
    st_a1.shop_jokers = [
        ShopItem(index=1, sort_id=981, key="j_constellation", set="Joker", name="Constellation", cost=6, rarity=2, ability={"x_mult": 1.0, "extra": 0.1}),
        ShopItem(index=2, sort_id=982, key="j_abstract", set="Joker", name="Abstract Joker", cost=4, rarity=1, ability={"extra": 3}),
    ]
    dec_a1 = solve_shop(st_a1)
    assert dec_a1.action == "buy_joker" and dec_a1.index == 2, f"A1 R1 must stabilize with Abstract (+Mult) before 1.0x Constellation! Got {dec_a1}"

    # 3. [014914] Crimson Heart temporarily debuffing Triboulet must STILL value Kings & Queens in _keep_value!
    st_ch_t = _base_state(deck="b_yellow", ante=8, money=20)
    st_ch_t.stake = 3
    st_ch_t.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=200000, boss=True, disabled=False)
    st_ch_t.jokers = [
        JokerCard(index=1, key="j_triboulet", name="Triboulet", rarity=4, sell_cost=10, debuff=True, ability={"extra": 2}),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
    ]
    king_h = _card(1, "King", "Hearts")
    eight_c = _card(2, "8", "Clubs")
    assert _keep_value(king_h, st_ch_t) >= _keep_value(eight_c, st_ch_t) + 20.0, "Debuffed Triboulet on Crimson Heart must still protect Kings!"

    # 4. [014533] Final hand (H=1, D=4) with Lucky card whose min_score < remaining (80% death!) MUST discard for guaranteed Pair!
    st_lk = _base_state(deck="b_yellow", ante=8, money=6)
    st_lk.stake = 3
    st_lk.hands_left = 1
    st_lk.discards_left = 4
    st_lk.chips = 175248
    st_lk.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=200000, boss=True, disabled=False)
    st_lk.hands["Pair"] = HandInfo(name="Pair", level=11, chips=160, mult=12, l_chips=15, l_mult=1, played=27, visible=True)
    st_lk.hands["High Card"] = HandInfo(name="High Card", level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=8, visible=True)
    st_lk.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2, ability={"extra": 30}),
        JokerCard(index=2, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2, ability={"extra": 3}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 3.0, "extra": 0.25}),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 2.0, "extra": 0.01}),
    ]
    st_lk.hand = [
        _card(1, "2", "Clubs", enhancement="m_lucky"),
        _card(2, "9", "Spades", enhancement="m_steel"),
        _card(3, "4", "Hearts"),
        _card(4, "6", "Diamonds"),
        _card(5, "8", "Clubs"),
        _card(6, "10", "Spades"),
        _card(7, "Queen", "Hearts"),
        _card(8, "Ace", "Diamonds"),
    ]
    st_lk.remaining_deck = [
        _card(10, "Ace", "Clubs"),
        _card(11, "Ace", "Hearts"),
        _card(12, "Queen", "Spades"),
        _card(13, "Queen", "Diamonds"),
        _card(14, "10", "Hearts"),
        _card(15, "8", "Diamonds"),
        _card(16, "6", "Clubs"),
        _card(17, "4", "Spades"),
    ]
    hdec_lk = solve_hand(st_lk)
    assert hdec_lk.action == "discard", f"H=1 D=4 with 80%-death Lucky 2C (min 23k < 24.7k) must discard for Pair! Got {hdec_lk}"

    # 5. [013528] Ante 4 pre-Boss (The Water) Arcana Pack picks c_justice over c_wheel_of_fortune!
    st_jw = _base_state(deck="b_yellow", ante=4, money=16)
    st_jw.stake = 3
    st_jw.state_name = "ARCANA_PACK"
    st_jw.pack_type = "ARCANA_PACK"
    st_jw.pack_choices_left = 1
    st_jw.blind_on_deck = "Boss"
    st_jw.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_water", "name": "The Water", "state": "Select", "chips_needed": 20000},
    }
    st_jw.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
    ]
    st_jw.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs"),
        _card(4, "7", "Diamonds"),
        _card(5, "5", "Spades"),
        _card(6, "4", "Hearts"),
        _card(7, "3", "Clubs"),
        _card(8, "2", "Diamonds"),
    ]
    st_jw.pack_cards = [
        {"index": 1, "key": "c_wheel_of_fortune", "set": "Tarot", "name": "The Wheel of Fortune", "can_select": True},
        {"index": 2, "key": "c_justice", "set": "Tarot", "name": "Justice", "min_highlighted": 1, "max_highlighted": 1, "can_select": True},
    ]
    pdec_jw = solve_pack(st_jw)
    assert pdec_jw.action == "pack_select" and pdec_jw.index == 2, f"A4 pre-Boss Arcana Pack must pick Justice over Wheel of Fortune! Got {pdec_jw}"

    # 6. [Mid-game capital allocation] A5 with 0 strong xMult and $32 cash prefers $5 reroll over non-Telescope $6 Jumbo Celestial Pack!
    st_cap5 = _base_state(deck="b_yellow", ante=5, money=32)
    st_cap5.stake = 3
    st_cap5.state_name = "SHOP"
    st_cap5.reroll_cost = 5
    st_cap5.blind_on_deck = "Small"
    st_cap5.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_cap5.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"key": "bl_club", "name": "The Club", "state": "Upcoming", "chips_needed": 40000},
    }
    st_cap5.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 24}),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_cap5.shop_boosters = [
        ShopItem(index=1, sort_id=985, key="p_celestial_jumbo_1", set="Booster", name="Jumbo Celestial Pack", cost=6, choose=1, extra=5),
    ]
    dec_cap5 = solve_shop(st_cap5)
    assert dec_cap5.action == "reroll", f"A5 with 0 strong xMult & $32 surplus must reroll for xMult instead of buying non-Telescope $6 Jumbo Celestial! Got {dec_cap5}"


def test_green_stake_g12_root_cause_fixes() -> None:
    """Regression suite for G12 Green Stake live benchmark losses."""
    import copy
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.deck_sim import simulate_blind_survival_prob
    from balatro_ai.solver.shop_solver import _XMULT_KEYS, _MULT_KEYS, _eval_blind_survival
    # 1. [043003] 5/5 Buffoon Pack in A8 MUST NEVER sell Campfire (sole xMult) for Certificate!
    st_pk_cf = _base_state(deck="b_yellow", ante=8, money=20)
    st_pk_cf.stake = 3
    st_pk_cf.round = 21
    st_pk_cf.state_name = "BUFFOON_PACK"
    st_pk_cf.pack_type = "BUFFOON_PACK"
    st_pk_cf.pack_choices_left = 1
    st_pk_cf.blind_on_deck = "Big"
    st_pk_cf.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Upcoming", "chips_needed": 200000},
    }
    st_pk_cf.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=40, visible=True)
    st_pk_cf.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 40}),
        JokerCard(index=2, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120, "chip_mod": 4}}),
        JokerCard(index=4, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.25}),
        JokerCard(index=5, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
    ]
    st_pk_cf.pack_cards = [
        {"index": 1, "key": "j_certificate", "name": "Certificate", "set": "Joker", "rarity": 2, "can_select": True},
        {"index": 2, "key": "j_splash", "name": "Splash", "set": "Joker", "rarity": 1, "can_select": True},
    ]
    pdec_cf = solve_pack(st_pk_cf)
    assert not (pdec_cf.action == "sell_joker" and pdec_cf.index == 4), (
        f"5/5 Buffoon Pack MUST NEVER sell Campfire for Certificate/Splash: {pdec_cf}"
    )

    # 2. [042738] Blackboard + Green Joker MUST discard unpaired red cards in deck_sim so Blackboard 3x scores > Banner!
    st_bb_gr = _base_state(deck="b_yellow", ante=7, money=25)
    st_bb_gr.stake = 3
    st_bb_gr.round = 20
    st_bb_gr.state_name = "SHOP"
    st_bb_gr.blind_on_deck = "Boss"
    st_bb_gr.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 240000},
    }
    st_bb_gr.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=45, visible=True)
    j_green = JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 48})
    j_const = JokerCard(index=2, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 2.6, "extra": 0.1})
    j_bb = JokerCard(index=3, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3})
    j_ban = JokerCard(index=4, key="j_banner", name="Banner", rarity=1, sell_cost=2)
    j_bs = JokerCard(index=5, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5)
    _, _, mean_with_bb, _ = simulate_blind_survival_prob(
        st_bb_gr, [j_green, j_const, j_bb, j_bs], 240000, "Pair", _XMULT_KEYS, _MULT_KEYS, n_samples=10
    )
    _, _, mean_with_ban, _ = simulate_blind_survival_prob(
        st_bb_gr, [j_green, j_const, j_ban, j_bs], 240000, "Pair", _XMULT_KEYS, _MULT_KEYS, n_samples=10
    )
    assert mean_with_bb > mean_with_ban * 1.4, (
        f"Green+Blackboard must discard reds and crush Green+Banner: bb={mean_with_bb:.0f} vs ban={mean_with_ban:.0f}"
    )

    # 3. [043104] Ante 7 Small Blind with Mr. Bones MUST NOT sell Mr. Bones for flat common (Splash/Turtle Bean)!
    st_bn7 = _base_state(deck="b_yellow", ante=7, money=25)
    st_bn7.stake = 3
    st_bn7.round = 19
    st_bn7.state_name = "SHOP"
    st_bn7.blind_on_deck = "Small"
    st_bn7.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 60000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 240000},
    }
    st_bn7.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=30, visible=True)
    st_bn7.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 25}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=4, key="j_mr_bones", name="Mr. Bones", rarity=2, sell_cost=2),
        JokerCard(index=5, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
    ]
    st_bn7.shop_jokers = [
        ShopItem(index=1, sort_id=9201, key="j_turtle_bean", set="Joker", name="Turtle Bean", cost=6, rarity=2, ability={"extra": {"h_size": 5, "h_mod": 1}}),
    ]
    dec_bn7 = solve_shop(st_bn7)
    assert not (dec_bn7.action == "sell_joker" and dec_bn7.index == 4), (
        f"Must NOT sell Mr. Bones in A7 before The Wall for Turtle Bean: {dec_bn7}"
    )

    # 4. [044450] Pre-Boss The Plant at $14 cash (cannot safely reroll Boss) MUST NOT swap holo scoring joker for Shoot the Moon!
    st_plt = _base_state(deck="b_yellow", ante=7, money=14)
    st_plt.stake = 3
    st_plt.round = 20
    st_plt.state_name = "SHOP"
    st_plt.vouchers = ["v_directors_cut"]
    st_plt.blind_on_deck = "Boss"
    st_plt.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 120000},
    }
    st_plt.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=35, visible=True)
    st_plt.jokers = [
        JokerCard(index=1, key="j_midas_mask", name="Midas Mask", rarity=2, edition="holo", sell_cost=4),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 22}),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
    ]
    st_plt.shop_jokers = [
        ShopItem(index=1, sort_id=9202, key="j_shoot_the_moon", set="Joker", name="Shoot the Moon", cost=5, rarity=1),
    ]
    dec_plt = solve_shop(st_plt)
    assert not (dec_plt.action == "sell_joker" and getattr(dec_plt, "buy_after_sell_key", None) == "j_shoot_the_moon"), (
        f"Must NOT swap holo Midas Mask for Plant-debuffed Shoot the Moon right before The Plant at $14: {dec_plt}"
    )

    # 5. [042826] Vampire strips Glass in Stage 1: held Justice MUST NOT grant fake 2x survival boost in _eval_blind_survival!
    st_vj = _base_state(deck="b_yellow", ante=8, money=20)
    st_vj.stake = 3
    st_vj.jokers = [
        JokerCard(index=1, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 2.0}),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 25}),
    ]
    bb_vv = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=600000, boss=True)
    _, mean_no_j, _ = _eval_blind_survival(st_vj, 600000.0, "Pair", boss_blind=bb_vv, n_samples=4, is_ante8_final=True)
    st_vj_with = copy.deepcopy(st_vj)
    st_vj_with.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", sell_cost=1)]
    _, mean_with_j, _ = _eval_blind_survival(st_vj_with, 600000.0, "Pair", boss_blind=bb_vv, n_samples=4, is_ante8_final=True)
    assert mean_with_j <= mean_no_j * 1.05, (
        f"With Vampire active, held Justice must NOT add fake 2x/8x Glass boost: no={mean_no_j:.0f}, with={mean_with_j:.0f}"
    )

    # 6. [043338 / 043335] Rich Ante 4 run ($35) with Pair Lv1 MUST open $4 Normal Arcana / Celestial Pack!
    st_rich_pk = _base_state(deck="b_yellow", ante=4, money=35)
    st_rich_pk.stake = 3
    st_rich_pk.round = 10
    st_rich_pk.state_name = "SHOP"
    st_rich_pk.blind_on_deck = "Big"
    st_rich_pk.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_rich_pk.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=12, visible=True)
    st_rich_pk.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
    ]
    st_rich_pk.shop_jokers = []
    st_rich_pk.shop_boosters = [
        ShopItem(index=1, sort_id=9203, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4),
        ShopItem(index=2, sort_id=9204, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4),
    ]
    dec_rpk = solve_shop(st_rich_pk)
    assert dec_rpk.action == "buy_booster", f"Rich $35 A4 run with Pair Lv1 must open $4 Arcana/Celestial Pack, got {dec_rpk}"

    # 7. [042853] Ante 4 Pre-Boss MUST NOT sell scoring holo joker for zero-score Egg!
    st_egg4 = _base_state(deck="b_yellow", ante=4, money=25)
    st_egg4.stake = 3
    st_egg4.round = 11
    st_egg4.state_name = "SHOP"
    st_egg4.blind_on_deck = "Boss"
    st_egg4.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_tooth", "name": "The Tooth", "state": "Upcoming", "chips_needed": 16000},
    }
    st_egg4.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=12, visible=True)
    st_egg4.jokers = [
        JokerCard(index=1, key="j_sixth_sense", name="Sixth Sense", rarity=2, edition="holo", sell_cost=4),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
    ]
    st_egg4.shop_jokers = [
        ShopItem(index=1, sort_id=9205, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1),
    ]
    dec_egg4 = solve_shop(st_egg4)
    assert not (dec_egg4.action == "sell_joker" and getattr(dec_egg4, "buy_after_sell_key", None) == "j_egg"), (
        f"A4 Pre-Boss with shaky survival must NOT sell holo Sixth Sense for Egg: {dec_egg4}"
    )

    # 8. [042853] Desperate on The Tooth ($25 cash, D=0, H=2, no Pair in hand) MUST cycle 5 cards instead of 1-2 card High Card!
    st_tooth = _base_state(deck="b_yellow", ante=4, money=25)
    st_tooth.stake = 3
    st_tooth.round = 12
    st_tooth.state_name = "SELECTING_HAND"
    st_tooth.hands_left = 2
    st_tooth.discards_left = 0
    st_tooth.chips = 13200
    st_tooth.blind = BlindInfo(key="bl_tooth", name="The Tooth", chips_needed=16000, boss=True)
    st_tooth.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=18, visible=True)
    st_tooth.hands["High Card"] = HandInfo(name="High Card", level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=2, visible=True)
    st_tooth.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    h_tooth = [
        _card(1, "King", "Spades"),
        _card(2, "Queen", "Hearts"),
        _card(3, "Jack", "Diamonds"),
        _card(4, "9", "Clubs"),
        _card(5, "7", "Spades"),
        _card(6, "5", "Hearts"),
        _card(7, "3", "Diamonds"),
        _card(8, "2", "Clubs"),
    ]
    st_tooth.hand = h_tooth
    h_tooth_ids = {(c.rank, c.suit) for c in h_tooth}
    st_tooth.remaining_deck = [c for c in st_tooth.full_deck if (c.rank, c.suit) not in h_tooth_ids]
    hdec_tooth = solve_hand(st_tooth)
    assert hdec_tooth.action == "play" and len(hdec_tooth.card_indices) >= 4, (
        f"Desperate on The Tooth with $25 and no Pair must cycle 4-5 cards to dig for Pair, got {hdec_tooth}"
    )


def test_green_stake_g13_root_cause_fixes() -> None:
    """Regression suite for G13 Green Stake econ/xMult/tactical upgrades."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable
    from balatro_ai.solver.shop_solver import _count_strong_xmult

    # 1. [052058] Temporarily Crimson-Heart-debuffed Blackboard MUST STILL block The Star (Diamonds)!
    st_bb_ch = _base_state(deck="b_yellow", ante=8, money=140)
    st_bb_ch.stake = 3
    st_bb_ch.round = 24
    st_bb_ch.state_name = "SELECTING_HAND"
    st_bb_ch.hands_left = 7
    st_bb_ch.discards_left = 0
    st_bb_ch.chips = 0
    st_bb_ch.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=200000, boss=True)
    st_bb_ch.jokers = [
        JokerCard(index=1, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_runner", name="Runner", rarity=1, sell_cost=2, ability={"extra": {"chips": 135}}),
        JokerCard(index=3, key="j_bootstraps", name="Bootstraps", rarity=2, edition="holo", sell_cost=4, ability={"extra": {"mult": 2, "dollars": 5}}),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, debuff=True),
        JokerCard(index=5, key="j_lucky_cat", name="Lucky Cat", rarity=2, sell_cost=3, ability={"x_mult": 1.5}),
    ]
    st_bb_ch.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Queen", "Clubs"), _card(3, "Jack", "Spades"),
        _card(4, "10", "Clubs"), _card(5, "8", "Spades"), _card(6, "6", "Clubs"),
        _card(7, "4", "Spades"), _card(8, "2", "Clubs"),
    ]
    st_bb_ch.consumables = [
        ConsumableCard(index=1, key="c_star", set="Tarot", name="The Star", sell_cost=1, can_use=True, min_highlighted=1, max_highlighted=3),
    ]
    cdec_bb_ch = decide_in_round_consumable(st_bb_ch)
    assert cdec_bb_ch is None or cdec_bb_ch.action != "use", (
        f"Temporarily Crimson-Heart-debuffed Blackboard MUST still block The Star (Diamonds): {cdec_bb_ch}"
    )

    # 2. [051347] Ante 8 MUST NEVER swap Blue Joker (+104 chips) for Burnt Joker!
    st_b8 = _base_state(deck="b_yellow", ante=8, money=13)
    st_b8.stake = 3
    st_b8.round = 21
    st_b8.state_name = "SHOP"
    st_b8.blind_on_deck = "Small"
    st_b8.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 100000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Upcoming", "chips_needed": 200000},
    }
    st_b8.hands["Pair"] = HandInfo(name="Pair", level=7, chips=100, mult=8, l_chips=15, l_mult=1, played=40, visible=True)
    st_b8.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 48}),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
    ]
    st_b8.shop_jokers = [
        ShopItem(index=1, sort_id=9301, key="j_burnt", set="Joker", name="Burnt Joker", cost=8, rarity=3),
    ]
    dec_b8 = solve_shop(st_b8)
    assert not (dec_b8.action == "sell_joker" and getattr(dec_b8, "buy_after_sell_key", None) == "j_burnt"), (
        f"Ante 8 must NEVER swap Blue Joker for Burnt Joker: {dec_b8}"
    )

    # 3. [051311] Ante 6 MUST NOT sell Hologram for Seeing Double when non-xMult fillers exist!
    st_holo6 = _base_state(deck="b_yellow", ante=6, money=12)
    st_holo6.stake = 3
    st_holo6.round = 16
    st_holo6.state_name = "SHOP"
    st_holo6.blind_on_deck = "Big"
    st_holo6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 72000},
    }
    st_holo6.hands["Two Pair"] = HandInfo(name="Two Pair", level=10, chips=200, mult=11, l_chips=20, l_mult=1, played=20, visible=True)
    st_holo6.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 30}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 1.0, "extra": 0.25}),
    ]
    st_holo6.shop_jokers = [
        ShopItem(index=1, sort_id=9302, key="j_seeing_double", set="Joker", name="Seeing Double", cost=6, rarity=2),
    ]
    dec_holo6 = solve_shop(st_holo6)
    assert not (dec_holo6.action == "sell_joker" and dec_holo6.index == 5), (
        f"Ante 6 must NOT sell Hologram for Seeing Double when Abstract/Chad exist: {dec_holo6}"
    )

    # 4. [051658] Ante 6 MUST NOT sell Acrobat (3x) for melting Ice Cream when Banner is sellable!
    st_acr6 = _base_state(deck="b_yellow", ante=6, money=50)
    st_acr6.stake = 3
    st_acr6.round = 17
    st_acr6.state_name = "SHOP"
    st_acr6.blind_on_deck = "Boss"
    st_acr6.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 72000},
    }
    st_acr6.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=18, visible=True)
    st_acr6.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_red_card", name="Red Card", rarity=1, edition="holo", sell_cost=4, ability={"mult": 24}),
        JokerCard(index=3, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3, ability={"extra": {"mult": 2, "dollars": 5}}),
        JokerCard(index=4, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.5}),
    ]
    st_acr6.shop_jokers = [
        ShopItem(index=1, sort_id=9303, key="j_ice_cream", set="Joker", name="Ice Cream", cost=7, rarity=1, edition="foil", ability={"extra": {"chips": 100, "chip_mod": 5}}),
    ]
    dec_acr6 = solve_shop(st_acr6)
    assert not (dec_acr6.action == "sell_joker" and dec_acr6.index == 4), (
        f"Ante 6 must NOT sell Acrobat for melting Ice Cream when Banner is sellable: {dec_acr6}"
    )

    # 5. Stencil at 3/5 (3x) is NOT counted as a strong solo xMult engine (must keep hunting for 2+ real xMults!)
    st_sten = _base_state(deck="b_yellow", ante=6, money=30)
    st_sten.stake = 3
    st_sten.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 40}),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4, ability={"x_mult": 3.0}),
    ]
    assert _count_strong_xmult(st_sten.jokers, "Pair", state=st_sten) == 0, "3x Stencil at 3/5 must not count as strong xMult"

    # 6. [052301] Square Joker with comfortable Two Pair + 1 trash MUST play 4 cards (not 5!) to farm Square +4 chips!
    st_sq = _base_state(deck="b_yellow", ante=8, money=20)
    st_sq.stake = 3
    st_sq.round = 24
    st_sq.state_name = "SELECTING_HAND"
    st_sq.hands_left = 4
    st_sq.discards_left = 1
    st_sq.chips = 0
    st_sq.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=300000, boss=False)
    st_sq.hands["Two Pair"] = HandInfo(name="Two Pair", level=6, chips=120, mult=7, l_chips=20, l_mult=1, played=26, visible=True)
    st_sq.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 204, "chip_mod": 4}}),
        JokerCard(index=2, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 60}),
        JokerCard(index=4, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 42}),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
    ]
    st_sq.hand = [
        _card(1, "Ace", "Hearts"), _card(2, "Ace", "Diamonds"),
        _card(3, "Queen", "Hearts"), _card(4, "Queen", "Clubs"),
        _card(5, "10", "Diamonds"), _card(6, "7", "Spades"),
        _card(7, "5", "Clubs"), _card(8, "2", "Spades"),
    ]
    sq_ids = {(c.rank, c.suit) for c in st_sq.hand}
    st_sq.remaining_deck = [c for c in st_sq.full_deck if (c.rank, c.suit) not in sq_ids]
    hdec_sq = solve_hand(st_sq)
    assert hdec_sq.action == "play" and len(hdec_sq.card_indices) == 4, (
        f"Square Joker Two Pair MUST play 4 cards (not tack on unscored 5th card!), got {hdec_sq}"
    )

    # 7. [051658 / 052545] Ante 3 with 0 econ jokers MUST snap up $4 Mail-In Rebate over weak flat common!
    st_mail3 = _base_state(deck="b_yellow", ante=3, money=30)
    st_mail3.stake = 3
    st_mail3.round = 6
    st_mail3.state_name = "SHOP"
    st_mail3.blind_on_deck = "Small"
    st_mail3.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 2600},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 3900},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 5200},
    }
    st_mail3.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=8, visible=True)
    st_mail3.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"extra": {"mult": 20, "size": 3}}),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, sell_cost=2, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=5, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
    ]
    st_mail3.shop_jokers = [
        ShopItem(index=1, sort_id=9304, key="j_mail", set="Joker", name="Mail-In Rebate", cost=4, rarity=1),
    ]
    dec_mail3 = solve_shop(st_mail3)
    assert dec_mail3.action == "sell_joker" and getattr(dec_mail3, "buy_after_sell_key", None) == "j_mail", (
        f"Safe Ante 3 build with 0 econ jokers must swap weak common for $4 Mail-In Rebate, got {dec_mail3}"
    )


def test_green_stake_g18_root_cause_fixes() -> None:
    """Regression suite for G18 live Green Stake fixes:
    1. [083733] Blueprint+Brainstorm+Card Sharp ordering (debuffed Blueprint must not break Brainstorm;
       Brainstorm must not split Blueprint->Card Sharp) -> A8 R21 MUST swap Merry Andy for Blueprint!
    2. [083141/085210] Arcana Pack butterfly-effect clamp: Temperance/Hermit/Chariot MUST beat Lovers/Hierophant on Pair builds!
    3. [083303] Red Card in Ante 2 MUST NOT skip $20 Hermit for +3 Mult!
    4. [084227] Runner (+105 chips) MUST NOT hijack Pair Lv8 + Square + Supernova build into Straight!
    5. [084749] Ante 8 single-use Director's Cut MUST NOT reroll a winnable 200k Crimson Heart into 25% 600k Violet Vessel wipe!
    6. [085521] The Tooth at D=0 H=3 with $40 cash on Flush build MUST cycle 4-5 off-suit cards instead of 1-card play!
    7. [083519] Ante 6 MUST NOT swap a scoring joker for zero-combat Cloud 9 ($7)!
    """
    from balatro_ai.solver.deck_sim import _fast_joker_order
    from balatro_ai.solver.joker_order import fast_scoring_joker_order
    from balatro_ai.solver.shop_solver import _XMULT_KEYS, _MULT_KEYS

    # 1. [083733] Blueprint+Brainstorm+Card Sharp on Crimson Heart & shop purchase
    st_bp = _base_state(deck="b_yellow", ante=8, money=33)
    st_bp.stake = 3
    st_bp.state_name = "SHOP"
    st_bp.round = 21
    st_bp.discards_left = 6
    st_bp.hand_size = 9
    st_bp.reroll_cost = 7
    st_bp.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=25, visible=True)
    st_bp.hands["High Card"] = HandInfo(name="High Card", level=5, chips=45, mult=5, l_chips=10, l_mult=1, played=10, visible=True)
    st_bp.blind_on_deck = "Big"
    st_bp.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Select", "chips_needed": 150000},
        "Boss": {"state": "Upcoming", "key": "bl_final_heart", "name": "Crimson Heart", "chips_needed": 200000},
    }
    st_bp.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 48}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_merry_andy", name="Merry Andy", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3),
    ]
    st_bp.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="c_mercury", name="Mercury", set="Planet", cost=3, can_buy_and_use=True),
        ShopItem(index=2, sort_id=102, key="j_blueprint", name="Blueprint", set="Joker", cost=10, rarity=3),
    ]
    dec_bp = solve_shop(st_bp)
    assert dec_bp.action == "sell_joker" and dec_bp.buy_after_sell_key == "j_blueprint", (
        f"A8 R21 with Brainstorm+Card Sharp+Merry Andy MUST buy Blueprint ($10)! Got {dec_bp}"
    )
    # Debuffed Blueprint must never occupy slot 0 and break Brainstorm!
    bp_deb = JokerCard(index=6, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, debuff=True)
    js_deb = [st_bp.jokers[0], st_bp.jokers[1], st_bp.jokers[2], st_bp.jokers[4], bp_deb]
    ord_sim = _fast_joker_order(js_deb, _XMULT_KEYS, _MULT_KEYS, state=st_bp)
    assert ord_sim[0] is not bp_deb, f"Debuffed Blueprint must not sit at slot 0! Got {[j.key for j in ord_sim]}"
    st_bp.jokers = js_deb
    ord_fast = fast_scoring_joker_order(st_bp)
    assert ord_fast[0] is not bp_deb, f"fast_scoring_joker_order must not put debuffed Blueprint at slot 0! Got {[j.key for j in ord_fast]}"

    # 2. [083141] Arcana Pack butterfly-effect noise clamp: Temperance MUST beat Lovers & Hierophant!
    import random
    st_pk = _base_state(deck="b_yellow", ante=5, money=9)
    st_pk.stake = 3
    st_pk.state_name = "TAROT_PACK"
    st_pk.round = 11
    st_pk.discards_left = 3
    st_pk.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=18, visible=True)
    st_pk.blind_on_deck = "Small"
    st_pk.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 20000},
        "Big": {"state": "Upcoming", "chips_needed": 30000},
        "Boss": {"state": "Upcoming", "key": "bl_tooth", "name": "The Tooth", "chips_needed": 40000},
    }
    st_pk.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_misprint", name="Misprint", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_red_card", name="Red Card", rarity=1, sell_cost=3, ability={"mult": 18}),
        JokerCard(index=5, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
    ]
    st_pk.hand = random.Random(42).sample(st_pk.full_deck, 8)
    for hi_i, hc in enumerate(st_pk.hand, 1):
        hc.index = hi_i
    st_pk.pack_cards = [
        {"index": 1, "key": "c_temperance", "set": "Tarot", "name": "Temperance", "can_select": True, "min_highlighted": 0, "max_highlighted": 0},
        {"index": 2, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
        {"index": 3, "key": "c_lovers", "set": "Tarot", "name": "The Lovers", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
        {"index": 4, "key": "c_heirophant", "set": "Tarot", "name": "The Hierophant", "can_select": True, "min_highlighted": 1, "max_highlighted": 2},
    ]
    st_pk.pack_choices_left = 1
    pdec = solve_pack(st_pk)
    assert pdec.action == "pack_select" and pdec.index == 1, f"Temperance must crush Lovers/Hierophant! Got {pdec}"

    # 3. [083303] Red Card in Ante 2 MUST take +$20 Hermit over +3 Mult skip!
    st_rc2 = _base_state(deck="b_yellow", ante=2, money=34)
    st_rc2.stake = 3
    st_rc2.state_name = "TAROT_PACK"
    st_rc2.round = 3
    st_rc2.blind_on_deck = "Big"
    st_rc2.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 900},
        "Big": {"state": "Select", "chips_needed": 1350},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "name": "The Hook", "chips_needed": 1800},
    }
    st_rc2.jokers = [
        JokerCard(index=1, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_red_card", name="Red Card", rarity=1, sell_cost=3, ability={"mult": 3}),
    ]
    st_rc2.hand = st_rc2.full_deck[:8]
    st_rc2.pack_cards = [
        {"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True, "min_highlighted": 0, "max_highlighted": 0},
        {"index": 2, "key": "c_moon", "set": "Tarot", "name": "The Moon", "can_select": True, "min_highlighted": 1, "max_highlighted": 3},
    ]
    st_rc2.pack_choices_left = 1
    pdec_rc = solve_pack(st_rc2)
    assert pdec_rc.action == "pack_select" and pdec_rc.index == 1, f"Ante 2 Red Card must take +$20 Hermit! Got {pdec_rc}"

    # 4. [084227] Runner (+105 chips) must NOT hijack Pair Lv8 + Square + Supernova into Straight!
    st_rn = _base_state(deck="b_yellow", ante=8, money=13)
    st_rn.stake = 3
    st_rn.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    st_rn.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 160}}),
        JokerCard(index=2, key="j_runner", name="Runner", rarity=1, sell_cost=3, edition="holo", ability={"extra": {"chips": 105}}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=3),
    ]
    ph_rn, _ = infer_primary_hand_and_suit(st_rn)
    assert ph_rn == "Pair", f"Runner must not hijack Pair Lv8 + Square + Supernova into Straight! Got {ph_rn}"

    # 5. [084749] Ante 8 single-use Director's Cut must NOT reroll winnable Crimson Heart into 25% Violet Vessel!
    st_ch = _base_state(deck="b_yellow", ante=8, money=81)
    st_ch.stake = 3
    st_ch.state_name = "BLIND_SELECT"
    st_ch.vouchers = ["v_directors_cut"]
    st_ch.hands["Two Pair"] = HandInfo(name="Two Pair", level=9, chips=180, mult=10, l_chips=20, l_mult=1, played=24, visible=True)
    st_ch.blind_on_deck = "Boss"
    st_ch.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"state": "Select", "key": "bl_final_heart", "name": "Crimson Heart", "chips_needed": 200000},
    }
    st_ch.jokers = [
        JokerCard(index=1, key="j_bull", name="Bull", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 40}),
        JokerCard(index=3, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 2.75}),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 2.1}),
        JokerCard(index=5, key="j_bloodstone", name="Bloodstone", rarity=2, sell_cost=4, edition="foil"),
    ]
    bdec_ch = solve_blind_select(st_ch)
    assert bdec_ch.action == "select_blind", f"Must NOT gamble winnable 200k Crimson Heart into 600k Violet Vessel! Got {bdec_ch}"

    # 6. [085521] The Tooth at D=0 H=3 with $40 cash on Flush build MUST cycle 4 off-suit cards!
    st_t5 = _base_state(deck="b_yellow", ante=5, money=40)
    st_t5.stake = 3
    st_t5.state_name = "SELECTING_HAND"
    st_t5.hands_left = 3
    st_t5.discards_left = 0
    st_t5.chips = 0
    st_t5.blind = BlindInfo(key="bl_tooth", name="The Tooth", chips_needed=40000, boss=True, disabled=False)
    st_t5.hands["Flush"] = HandInfo(name="Flush", level=7, chips=125, mult=16, l_chips=15, l_mult=2, played=14, visible=True)
    st_t5.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4),
        JokerCard(index=3, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4),
    ]
    st_t5.hand = [
        _card(1, "Ace", "Diamonds"),
        _card(2, "King", "Diamonds"),
        _card(3, "9", "Diamonds"),
        _card(4, "6", "Diamonds"),
        _card(5, "Jack", "Clubs"),
        _card(6, "8", "Spades"),
        _card(7, "5", "Hearts"),
        _card(8, "2", "Clubs"),
    ]
    st_t5.remaining_deck = [
        _card(i + 1, r, s)
        for i, (r, s) in enumerate([
            ("Queen", "Diamonds"), ("10", "Diamonds"), ("7", "Diamonds"), ("4", "Diamonds"),
            ("3", "Diamonds"), ("2", "Diamonds"), ("King", "Spades"), ("9", "Clubs"),
            ("7", "Hearts"), ("4", "Spades"), ("3", "Hearts"), ("10", "Clubs"),
        ])
    ]
    hdec_t5 = solve_hand(st_t5)
    assert hdec_t5.action == "play" and len(hdec_t5.card_indices) == 4 and set(hdec_t5.card_indices) == {5, 6, 7, 8}, (
        f"The Tooth at D=0 H=3 with $40 cash holding 4 Diamonds MUST dump all 4 off-suit cards! Got {hdec_t5}"
    )

    # 7. [083519] Ante 6 MUST NOT swap a scoring joker for zero-combat Cloud 9 ($7)!
    st_c9 = _base_state(deck="b_yellow", ante=6, money=37)
    st_c9.stake = 3
    st_c9.state_name = "SHOP"
    st_c9.round = 15
    st_c9.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
    st_c9.blind_on_deck = "Small"
    st_c9.blind_choices = {
        "Small": {"state": "Select", "chips_needed": 36000},
        "Big": {"state": "Upcoming", "chips_needed": 54000},
        "Boss": {"state": "Upcoming", "key": "bl_wheel", "name": "The Wheel", "chips_needed": 72000},
    }
    st_c9.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 4}),
    ]
    st_c9.shop_jokers = [
        ShopItem(index=1, sort_id=401, key="c_death", name="Death", set="Tarot", cost=3),
        ShopItem(index=2, sort_id=402, key="j_cloud_9", name="Cloud 9", set="Joker", cost=7, rarity=2),
    ]
    dec_c9 = solve_shop(st_c9)
    assert not (dec_c9.action == "sell_joker" and dec_c9.buy_after_sell_key == "j_cloud_9"), (
        f"Ante 6 must NOT swap Green Joker for zero-combat Cloud 9 ($7)! Got {dec_c9}"
    )


def test_green_stake_g19_root_cause_fixes() -> None:
    """Regression suite for G19 live Green Stake fixes:
    1. [092313] Verdant Leaf with live Mr. Bones + >=26% debuffed score MUST keep Mr. Bones (return None -> 100% win)!
    2. [092308] Ante 8 Final Boss shop with $69 cash & v_grabber ($10) MUST buy v_grabber instead of rerolling!
    3. [093617] Ante 8 Final Boss shop MUST NOT swap live Baseball Card for flat Raised Fist!
    4. [091915] Ante 6 MUST protect Seeing Double (2x) from being swapped for Shoot the Moon!
    5. [092649] _count_strong_xmult MUST NOT count Blueprint+Photograph on Pair Lv3 as 2 strong xMults!
    6. [091651] infer_primary_hand_and_suit MUST keep Pair when The Duo is owned and Flush is only Lv5 on unfixed deck!
    7. [093753] infer_primary_hand_and_suit MUST keep Flush for Ancient Joker when Pair is Lv4 and Flush is Lv1 (gap <= 4)!
    8. [092458] The House at H=4 D=3 with 8 face-down cards & PhotoChad MUST discard 5 cards instead of blind-playing!
    """
    from balatro_ai.solver.shop_solver import choose_verdant_leaf_sell, _count_strong_xmult

    # 1. [092313] Verdant Leaf MUST NOT sell Mr. Bones!
    st_vl = _base_state(deck="b_yellow", ante=8, money=0)
    st_vl.stake = 3
    st_vl.state_name = "SELECTING_HAND"
    st_vl.hands_left = 6
    st_vl.discards_left = 3
    st_vl.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=200000, boss=True, disabled=False)
    st_vl.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=25, visible=True)
    for c in st_vl.full_deck:
        c.debuff = True
    st_vl.hand = st_vl.full_deck[:8]
    st_vl.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_wee", name="Wee Joker", rarity=3, sell_cost=4, edition="foil", ability={"extra": {"chips": 320}}),
        JokerCard(index=3, key="j_mr_bones", name="Mr. Bones", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 55}),
        JokerCard(index=5, key="j_half", name="Half Joker", rarity=1, sell_cost=2),
    ]
    vl_idx = choose_verdant_leaf_sell(st_vl)
    assert vl_idx is None, f"Verdant Leaf with live Mr. Bones scoring 150k/200k (>26%) MUST return None! Got sell idx={vl_idx}"

    # 2. [092308] Ante 8 Boss shop with $60 cash & v_grabber ($10) MUST buy v_grabber!
    st_gr = _base_state(deck="b_yellow", ante=8, money=60)
    st_gr.stake = 3
    st_gr.state_name = "SHOP"
    st_gr.round = 23
    st_gr.reroll_cost = 3
    st_gr.vouchers = ["v_overstock_norm", "v_paint_brush", "v_reroll_surplus"]
    st_gr.hands["Flush"] = HandInfo(name="Flush", level=9, chips=155, mult=20, l_chips=15, l_mult=2, played=22, visible=True)
    st_gr.blind_on_deck = "Boss"
    st_gr.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"state": "Select", "key": "bl_final_acorn", "name": "Amber Acorn", "chips_needed": 200000},
    }
    st_gr.jokers = [
        JokerCard(index=1, key="j_crafty", name="Crafty Joker", rarity=1, sell_cost=3, edition="foil"),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4),
        JokerCard(index=4, key="j_bloodstone", name="Bloodstone", rarity=2, sell_cost=4, edition="foil"),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_gr.shop_vouchers = [ShopItem(index=1, sort_id=601, key="v_grabber", name="Grabber", set="Voucher", cost=10)]
    st_gr.shop_jokers = [
        ShopItem(index=1, sort_id=602, key="j_swashbuckler", name="Swashbuckler", set="Joker", cost=4, rarity=1),
    ]
    dec_gr = solve_shop(st_gr)
    assert dec_gr.action == "buy_voucher" and dec_gr.index == 1, f"A8 Boss shop with $60 MUST buy $10 v_grabber! Got {dec_gr}"

    # 3. [093617] Ante 8 Boss shop MUST NOT swap Baseball Card for Raised Fist!
    st_bb8 = _base_state(deck="b_yellow", ante=8, money=11)
    st_bb8.stake = 3
    st_bb8.state_name = "SHOP"
    st_bb8.round = 23
    st_bb8.hands["Flush"] = HandInfo(name="Flush", level=7, chips=125, mult=16, l_chips=15, l_mult=2, played=18, visible=True)
    st_bb8.blind_on_deck = "Boss"
    st_bb8.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"state": "Select", "key": "bl_final_bell", "name": "Cerulean Bell", "chips_needed": 200000},
    }
    st_bb8.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=5, edition="polychrome"),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_bb8.shop_jokers = [
        ShopItem(index=1, sort_id=701, key="j_raised_fist", name="Raised Fist", set="Joker", cost=5, rarity=1),
    ]
    dec_bb8 = solve_shop(st_bb8)
    assert not (dec_bb8.action == "sell_joker" and dec_bb8.buy_after_sell_key == "j_raised_fist"), (
        f"A8 Boss shop must NOT dump Baseball Card for flat Raised Fist! Got {dec_bb8}"
    )

    # 4. [091915] Ante 6 MUST NOT swap Seeing Double (2x) for Shoot the Moon!
    st_sd6 = _base_state(deck="b_yellow", ante=6, money=25)
    st_sd6.stake = 3
    st_sd6.state_name = "SHOP"
    st_sd6.round = 16
    st_sd6.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=18, visible=True)
    st_sd6.blind_on_deck = "Big"
    st_sd6.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 36000},
        "Big": {"state": "Select", "chips_needed": 54000},
        "Boss": {"state": "Upcoming", "key": "bl_arm", "name": "The Arm", "chips_needed": 72000},
    }
    st_sd6.jokers = [
        JokerCard(index=1, key="j_half", name="Half Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    st_sd6.shop_jokers = [
        ShopItem(index=1, sort_id=801, key="j_shoot_the_moon", name="Shoot the Moon", set="Joker", cost=4, rarity=1),
    ]
    dec_sd6 = solve_shop(st_sd6)
    assert not (dec_sd6.action == "sell_joker" and dec_sd6.index == 4 and dec_sd6.buy_after_sell_key == "j_shoot_the_moon"), (
        f"Ante 6 must NOT dump Seeing Double (2x) for Shoot the Moon! Got {dec_sd6}"
    )

    # 5. [092649] Blueprint + Photograph on Pair Lv3 MUST count as <2 strong xMults!
    st_bp_p = _base_state(deck="b_yellow", ante=5, money=35)
    st_bp_p.stake = 3
    st_bp_p.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=14, visible=True)
    st_bp_p.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, sell_cost=3, edition="holo"),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 30}),
    ]
    assert _count_strong_xmult(st_bp_p.jokers, "Pair", state=st_bp_p) <= 1, (
        "Blueprint + Photograph on Pair Lv3 must NOT shut off Stage-5 xMult hunt!"
    )

    # 6. [091651] The Duo on unfixed deck with Flush Lv5 & Pair Lv1 MUST keep Pair!
    st_duo_fl = _base_state(deck="b_yellow", ante=5, money=42)
    st_duo_fl.stake = 3
    st_duo_fl.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=8, visible=True)
    st_duo_fl.jokers = [JokerCard(index=1, key="j_duo", name="The Duo", rarity=3, sell_cost=4)]
    assert infer_primary_hand_and_suit(st_duo_fl)[0] == "Pair", "The Duo on unfixed deck must stay on Pair!"

    # 7. [093753] Ancient Joker with Pair Lv4 & Flush Lv1 MUST stay on Flush!
    st_anc_fl = _base_state(deck="b_yellow", ante=7, money=22)
    st_anc_fl.stake = 3
    st_anc_fl.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, visible=True)
    st_anc_fl.targets = {"ancient_suit": "Hearts"}
    st_anc_fl.jokers = [
        JokerCard(index=1, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
    ]
    assert infer_primary_hand_and_suit(st_anc_fl)[0] == "Flush", "Ancient Joker with Pair Lv4/Flush Lv1 must stay on Flush!"

    # 8. [092458] The House at H=4 D=3 with 8 face-down cards & PhotoChad MUST discard!
    st_hs = _base_state(deck="b_yellow", ante=7, money=0)
    st_hs.stake = 3
    st_hs.state_name = "SELECTING_HAND"
    st_hs.hands_left = 4
    st_hs.discards_left = 3
    st_hs.blind = BlindInfo(key="bl_house", name="The House", chips_needed=120000, boss=True, disabled=False)
    st_hs.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
    st_hs.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 26}),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_hs.hand = [
        PlayingCard(index=i, sort_id=i, rank="Ace", rank_id=14, suit="Spades", base_chips=11, hidden=True)
        for i in range(1, 9)
    ]
    st_hs.remaining_deck = st_hs.full_deck[8:]
    hdec_hs = solve_hand(st_hs)
    assert hdec_hs.action == "discard", f"The House H=4 D=3 with 8 face-down cards & PhotoChad MUST discard! Got {hdec_hs}"


def test_green_stake_g21_root_cause_fixes() -> None:
    """Verify G21 fixes from G20 forensic audit (Crimson Heart debuffed-carry discard guard, Blackboard+PhotoChad/Water, j_tribe unfixed Flush trap, Buffoon A4 Econ, Constellation A4 protection, Vampire rich_premier_scaler)."""
    from balatro_ai.solver.consumable_solver import infer_primary_hand_and_suit, solve_pack
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.shop_solver import solve_shop

    # 1. [104422] On Crimson Heart with Photograph currently debuffed & H=4 D=3, MUST play to rotate debuff off Photograph instead of burning discards!
    st_ch = _base_state(deck="b_yellow", ante=8, money=3)
    st_ch.stake = 3
    st_ch.state_name = "SELECTING_HAND"
    st_ch.hands_left = 4
    st_ch.discards_left = 3
    st_ch.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=200000, boss=True, disabled=False)
    st_ch.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=23, visible=True)
    st_ch.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 2.1}),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 2.6}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2, debuff=True),
    ]
    st_ch.hand = [
        _card(1, "Queen", "Hearts"), _card(2, "Queen", "Clubs"),
        _card(3, "9", "Hearts"), _card(4, "7", "Diamonds"), _card(5, "6", "Spades"),
        _card(6, "4", "Clubs"), _card(7, "3", "Spades"), _card(8, "2", "Hearts"),
    ]
    st_ch.remaining_deck = st_ch.full_deck[8:]
    dec_ch = solve_hand(st_ch)
    assert dec_ch.action == "play", f"Crimson Heart with Photograph debuffed & H=4 MUST play to rotate debuff instead of burning discards! Got {dec_ch}"

    # 2. [103732] j_tribe on unfixed 52-card deck with Flush Lv1 MUST NOT hijack primary_hand away from Pair!
    st_tr = _base_state(deck="b_yellow", ante=3, money=40)
    st_tr.stake = 3
    st_tr.jokers = [
        JokerCard(index=1, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4),
        JokerCard(index=4, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}}),
    ]
    prim_tr, _ = infer_primary_hand_and_suit(st_tr)
    assert prim_tr != "Flush", f"Unfixed 52-card deck with Lv1 Flush + j_tribe MUST NOT hijack primary_hand to Flush! Got {prim_tr}"

    # 3. [105938] The Water (D=0) with Blackboard + Pair Lv8: holding 5 Spades + 2 Red + 9H (pairs with 9S!) MUST clear all Red cards for Blackboard 3x instead of playing 5-Spade Flush!
    st_bw = _base_state(deck="b_yellow", ante=6, money=25)
    st_bw.stake = 3
    st_bw.state_name = "SELECTING_HAND"
    st_bw.hands_left = 3
    st_bw.discards_left = 0
    st_bw.chips = 16000
    st_bw.blind = BlindInfo(key="bl_water", name="The Water", chips_needed=72000, boss=True, disabled=False)
    st_bw.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=20, visible=True)
    st_bw.jokers = [
        JokerCard(index=1, key="j_misprint", name="Misprint", edition="holo", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_stencil", name="Joker Stencil", edition="negative", rarity=2, sell_cost=4, ability={"x_mult": 3}),
    ]
    st_bw.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Queen", "Spades"), _card(3, "10", "Spades"),
        _card(4, "9", "Spades"), _card(5, "8", "Spades"),
        _card(6, "King", "Diamonds"), _card(7, "9", "Hearts"), _card(8, "3", "Diamonds"),
    ]
    st_bw.remaining_deck = st_bw.full_deck[8:]
    dec_bw = solve_hand(st_bw)
    assert dec_bw.action == "play" and {6, 7, 8}.issubset(set(dec_bw.card_indices)), f"The Water with Blackboard MUST play all 3 Red cards [6,7,8] to trigger Blackboard 3x! Got {dec_bw}"

    # 4. [105756] Ante 4 shop MUST NOT swap Constellation (1.1x) for Scary Face when cash is $12!
    st_c4 = _base_state(deck="b_yellow", ante=4, money=12)
    st_c4.stake = 3
    st_c4.state_name = "SHOP"
    st_c4.reroll_cost = 20
    st_c4.blind_on_deck = "Small"
    st_c4.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 32000},
    }
    st_c4.jokers = [
        JokerCard(index=1, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 80}}),
        JokerCard(index=2, key="j_mystic_summit", name="Mystic Summit", edition="holo", rarity=1, sell_cost=3, ability={"mult": 15}),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.1}),
    ]
    st_c4.shop_jokers = [
        ShopItem(index=1, sort_id=994, key="j_scary_face", set="Joker", name="Scary Face", cost=4, rarity=1),
    ]
    dec_c4 = solve_shop(st_c4)
    assert not (dec_c4.action == "sell_joker" and dec_c4.index == 5), f"Ante 4 MUST NOT dump Constellation for Scary Face! Got {dec_c4}"

    # 5. Exercise Vampire rich_premier_scaler path in Ante 5 (ensures zero NameError on enh_cnt_ops!)
    st_vp = _base_state(deck="b_yellow", ante=5, money=35)
    st_vp.stake = 3
    st_vp.state_name = "SHOP"
    st_vp.reroll_cost = 20
    st_vp.blind_on_deck = "Boss"
    st_vp.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 40000},
    }
    st_vp.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=20, visible=True)
    st_vp.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
    ]
    st_vp.shop_jokers = [
        ShopItem(index=1, sort_id=995, key="j_vampire", set="Joker", name="Vampire", cost=7, rarity=2, ability={"x_mult": 1.0}),
    ]
    dec_vp = solve_shop(st_vp)
    assert dec_vp is not None

    # 6. [104556] Ante 4 Buffoon Pack MUST NOT sell Golden Joker for flat Odd Todd when already safe!
    st_bp4 = _base_state(deck="b_yellow", ante=4, money=24)
    st_bp4.stake = 3
    st_bp4.state_name = "SMODS_BOOSTER_OPENED"
    st_bp4.blind_on_deck = "Small"
    st_bp4.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=18, visible=True)
    st_bp4.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 8000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_bp4.jokers = [
        JokerCard(index=1, key="j_golden", name="Golden Joker", rarity=1, sell_cost=3),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 120}}),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
    ]
    st_bp4.pack_cards = [
        {"index": 1, "key": "j_odd_todd", "name": "Odd Todd", "set": "Joker", "rarity": 1, "cost": 4, "ability": {}},
        {"index": 2, "key": "j_scary_face", "name": "Scary Face", "set": "Joker", "rarity": 1, "cost": 4, "ability": {}},
    ]
    dec_bp4 = solve_pack(st_bp4)
    assert not (dec_bp4.action == "sell_joker" and dec_bp4.index == 1), f"Ante 4 Buffoon Pack MUST NOT sell Golden Joker for Odd Todd when safe! Got {dec_bp4}"


def test_green_stake_g23_root_cause_fixes() -> None:
    """G23 root-cause regression suite from G22 80-game forensic audit (Needle Justice+BlueSeal, Crimson Swashbuckler, RideTheBus->PhotoChad, Paid-Reroll Shelf-Wipe, A6 Certificate, Orphan Sock, A2-A5 Anti-Churn)."""
    from balatro_ai.engine.cards import ConsumableCard
    from balatro_ai.solver.consumable_solver import decide_in_round_consumable
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.shop_solver import solve_shop

    # 1. [G22-07] The Needle (H=1 D=2) holding c_justice with a Blue Seal in remaining_deck MUST use c_justice immediately for guaranteed lethal instead of discarding the winning Pair!
    st_nj = _base_state(deck="b_yellow", ante=7, money=15)
    st_nj.stake = 3
    st_nj.state_name = "SELECTING_HAND"
    st_nj.hands_left = 1
    st_nj.discards_left = 2
    st_nj.blind = BlindInfo(key="bl_needle", name="The Needle", chips_needed=60000, boss=True, disabled=False)
    st_nj.hands["Pair"] = HandInfo(name="Pair", level=13, chips=190, mult=14, l_chips=15, l_mult=1, played=36, visible=True)
    st_nj.jokers = [
        JokerCard(index=1, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 2.25}),
        JokerCard(index=3, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 100, "chip_mod": 5}}),
    ]
    st_nj.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Clubs"),
        _card(3, "8", "Diamonds"),
        _card(4, "7", "Diamonds"),
        _card(5, "5", "Diamonds"),
        _card(6, "4", "Clubs"),
        _card(7, "3", "Spades"),
        _card(8, "2", "Hearts"),
    ]
    st_nj.remaining_deck = [_card(20, "King", "Hearts", seal="Blue")] + [
        c for c in st_nj.full_deck if (c.rank, c.suit) not in {(x.rank, x.suit) for x in st_nj.hand}
    ]
    st_nj.consumables = [
        ConsumableCard(index=1, sort_id=910, key="c_justice", set="Tarot", name="Justice", sell_cost=1, can_use=True, min_highlighted=1, max_highlighted=1)
    ]
    cdec_nj = decide_in_round_consumable(st_nj)
    assert cdec_nj is not None and cdec_nj.action == "use" and cdec_nj.index == 1 and cdec_nj.targets in ([1], [2]), (
        f"The Needle H=1 with held c_justice + Blue Seal in deck MUST use Justice on Ace Pair for guaranteed lethal! Got {cdec_nj}"
    )

    # 2. [G22-21] Crimson Heart H=3 D=3 when j_swashbuckler (+55 Mult) is debuffed MUST play a hand to rotate debuff instead of wasting discards!
    st_ch = _base_state(deck="b_yellow", ante=8, money=56)
    st_ch.stake = 3
    st_ch.state_name = "SELECTING_HAND"
    st_ch.hands_left = 3
    st_ch.discards_left = 3
    st_ch.chips = 72905.0
    st_ch.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=200000, boss=True, disabled=False)
    st_ch.hands["High Card"] = HandInfo(name="High Card", level=8, chips=75, mult=8, l_chips=10, l_mult=1, played=20, played_this_round=2, visible=True)
    st_ch.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=22, visible=True)
    st_ch.jokers = [
        JokerCard(index=1, key="j_egg", name="Egg", rarity=1, sell_cost=45),
        JokerCard(index=2, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4, ability={"extra": {"chip_mod": 250}}),
        JokerCard(index=3, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=2, debuff=True, ability={"mult": 55}),
        JokerCard(index=4, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3}}),
        JokerCard(index=5, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 3.5}),
    ]
    st_ch.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "9", "Clubs"),
        _card(3, "9", "Diamonds"),
        _card(4, "8", "Diamonds"),
        _card(5, "5", "Spades"),
        _card(6, "3", "Diamonds"),
    ]
    st_ch.remaining_deck = [c for c in st_ch.full_deck if (c.rank, c.suit) not in {(x.rank, x.suit) for x in st_ch.hand}]
    hdec_ch = solve_hand(st_ch)
    assert hdec_ch.action == "play", f"Crimson Heart with debuffed Swashbuckler MUST play to rotate debuff, not waste discards! Got {hdec_ch}"

    # 3. [G22-22] Ante 4 owning Hanging Chad + scaled Ride the Bus (+18) + Odd Todd + Half, offered Photograph ($5): MUST allow anti-synergy swap Ride the Bus -> Photograph!
    st_rtb = _base_state(deck="b_yellow", ante=4, money=33)
    st_rtb.stake = 3
    st_rtb.state_name = "SHOP"
    st_rtb.reroll_cost = 3
    st_rtb.vouchers = ["v_reroll_surplus", "v_telescope"]
    st_rtb.hands["High Card"] = HandInfo(name="High Card", level=5, chips=45, mult=5, l_chips=10, l_mult=1, played=20, visible=True)
    st_rtb.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_tooth", "name": "The Tooth", "state": "Upcoming", "chips_needed": 16000},
    }
    st_rtb.jokers = [
        JokerCard(index=1, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=3, ability={"mult": 18}),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
    ]
    st_rtb.shop_jokers = [ShopItem(index=1, sort_id=921, key="j_photograph", set="Joker", name="Photograph", cost=5, rarity=1)]
    dec_rtb = solve_shop(st_rtb)
    assert dec_rtb.action == "sell_joker" and dec_rtb.index == 3 and dec_rtb.buy_after_sell_key == "j_photograph", (
        f"Must swap anti-synergistic Ride the Bus -> Photograph to unlock PhotoChad! Got {dec_rtb}"
    )

    # 4. [G22-08] Paid reroll MUST NEVER wipe a positive shelf xMult (Constellation) when a persistent pack is also on shelf!
    st_cw = _base_state(deck="b_yellow", ante=6, money=23)
    st_cw.stake = 3
    st_cw.state_name = "SHOP"
    st_cw.reroll_cost = 3
    st_cw.vouchers = ["v_telescope", "v_reroll_surplus"]
    st_cw.hands["Straight"] = HandInfo(name="Straight", level=10, chips=300, mult=31, l_chips=30, l_mult=3, played=24, visible=True)
    st_cw.hands["Two Pair"] = HandInfo(name="Two Pair", level=4, chips=80, mult=5, l_chips=20, l_mult=1, played=12, visible=True)
    st_cw.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_manacle", "name": "The Manacle", "state": "Upcoming", "chips_needed": 72000},
    }
    st_cw.jokers = [
        JokerCard(index=1, key="j_fibonacci", name="Fibonacci", rarity=2, sell_cost=4),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_shortcut", name="Shortcut", rarity=2, sell_cost=4, edition="negative"),
        JokerCard(index=4, key="j_odd_todd", name="Odd Todd", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=6, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3),
    ]
    st_cw.shop_jokers = [ShopItem(index=1, sort_id=922, key="j_constellation", set="Joker", name="Constellation", cost=6, rarity=2)]
    st_cw.shop_boosters = [ShopItem(index=1, sort_id=923, key="p_arcana_normal_1", name="Arcana Pack", set="Booster", cost=4)]
    dec_cw = solve_shop(st_cw)
    assert dec_cw.action != "reroll", f"Paid reroll MUST NEVER wipe positive shelf Constellation! Got {dec_cw}"

    # 5. [G22-14] Ante 6 Pre-Boss MUST NOT swap live Photograph for zero-scoring Certificate!
    st_cert = _base_state(deck="b_yellow", ante=6, money=40)
    st_cert.stake = 3
    st_cert.state_name = "SHOP"
    st_cert.reroll_cost = 20
    st_cert.hands["Straight"] = HandInfo(name="Straight", level=6, chips=180, mult=19, l_chips=30, l_mult=3, played=12, visible=True)
    st_cert.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_house", "name": "The House", "state": "Select", "chips_needed": 72000},
    }
    st_cert.jokers = [
        JokerCard(index=1, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_wily", name="Wily Joker", edition="foil", rarity=1, sell_cost=3),
        JokerCard(index=3, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_cert.shop_jokers = [ShopItem(index=1, sort_id=924, key="j_certificate", set="Joker", name="Certificate", cost=4, rarity=2)]
    dec_cert = solve_shop(st_cert)
    assert not (dec_cert.action == "sell_joker" and dec_cert.index == 4 and dec_cert.buy_after_sell_key == "j_certificate"), (
        f"Ante 6 Pre-Boss MUST NOT swap live Photograph -> Certificate! Got {dec_cert}"
    )

    # 6. [G22-13] Ante 5 Pre-Boss MUST NOT swap core Blue Joker for orphan Sock and Buskin with zero face-scoring jokers!
    st_sock = _base_state(deck="b_yellow", ante=5, money=38)
    st_sock.stake = 3
    st_sock.state_name = "SHOP"
    st_sock.reroll_cost = 20
    st_sock.targets = {"ancient_suit": "Diamonds"}
    st_sock.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=14, visible=True)
    st_sock.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_window", "name": "The Window", "state": "Select", "chips_needed": 40000},
    }
    st_sock.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 2.0}),
        JokerCard(index=4, key="j_steel_joker", name="Steel Joker", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
        JokerCard(index=5, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_sock.shop_jokers = [ShopItem(index=1, sort_id=925, key="j_sock_and_buskin", set="Joker", name="Sock and Buskin", cost=6, rarity=2)]
    dec_sock = solve_shop(st_sock)
    assert not (dec_sock.action == "sell_joker" and dec_sock.index == 1 and dec_sock.buy_after_sell_key == "j_sock_and_buskin"), (
        f"Must NOT dump core Blue Joker for orphan Sock and Buskin with zero face-scoring jokers! Got {dec_sock}"
    )


def test_green_stake_g24_root_cause_fixes() -> None:
    """Regression suite for G24 Green Stake root-cause fixes."""
    # 1. [G23-12] A8 Pre-Boss Cerulean Bell with Trousers + Blueprint + Stencil (3/5) MUST NOT buy $3 Scary Face into open slot!
    st_st12 = _base_state(deck="b_yellow", ante=8, money=12)
    st_st12.stake = 3
    st_st12.round = 23
    st_st12.state_name = "SHOP"
    st_st12.reroll_cost = 20
    st_st12.hands["Two Pair"] = HandInfo(name="Two Pair", level=6, chips=120, mult=7, l_chips=20, l_mult=1, played=29, visible=True)
    st_st12.hands["High Card"] = HandInfo(name="High Card", level=6, chips=55, mult=6, l_chips=10, l_mult=1, played=5, visible=True)
    st_st12.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Select", "chips_needed": 200000},
    }
    st_st12.jokers = [
        JokerCard(index=1, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 58}),
        JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_stencil", name="Joker Stencil", rarity=2, sell_cost=4),
    ]
    st_st12.shop_jokers = [
        ShopItem(index=1, sort_id=9411, key="j_scary_face", set="Joker", name="Scary Face", cost=3, rarity=1),
    ]
    dec_st12 = solve_shop(st_st12)
    assert not (dec_st12.action == "buy_joker" and dec_st12.index == 1), (
        f"Must NOT buy Scary Face into open Joker Stencil slot before Crimson Heart (cuts Blueprint+Stencil 9x->4x)! Got {dec_st12}"
    )

    # 2. [G23-13] MUST NOT swap Photograph -> Credit Card (holo), and MUST NOT sell charging Invisible Joker for Lusty Joker!
    st_cc13 = _base_state(deck="b_yellow", ante=4, money=25)
    st_cc13.stake = 3
    st_cc13.state_name = "SHOP"
    st_cc13.reroll_cost = 20
    st_cc13.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=10, visible=True)
    st_cc13.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_cc13.jokers = [
        JokerCard(index=1, key="j_golden", name="Golden Joker", rarity=1, edition="foil", sell_cost=4),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_reserved_parking", name="Reserved Parking", rarity=1, edition="holo", sell_cost=4),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
        JokerCard(index=5, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
    ]
    st_cc13.shop_jokers = [
        ShopItem(index=1, sort_id=9412, key="j_credit_card", set="Joker", name="Credit Card", cost=4, rarity=1, edition="holo"),
    ]
    dec_cc13 = solve_shop(st_cc13)
    assert not (dec_cc13.action == "sell_joker" and dec_cc13.index == 5 and dec_cc13.buy_after_sell_key == "j_credit_card"), (
        f"Must NOT swap Photograph -> Credit Card (holo)! Got {dec_cc13}"
    )

    st_inv13 = _base_state(deck="b_yellow", ante=7, money=18)
    st_inv13.stake = 3
    st_inv13.state_name = "SHOP"
    st_inv13.reroll_cost = 20
    st_inv13.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=22, visible=True)
    st_inv13.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 90000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 120000},
    }
    st_inv13.jokers = [
        JokerCard(index=1, key="j_supernova", name="Supernova", rarity=1, edition="foil", sell_cost=4),
        JokerCard(index=2, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, edition="foil", sell_cost=5, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=4, key="j_reserved_parking", name="Reserved Parking", rarity=1, edition="holo", sell_cost=4),
        JokerCard(index=5, key="j_invisible", name="Invisible Joker", rarity=3, sell_cost=4, ability={"invis_rounds": 1, "extra": 2}),
    ]
    st_inv13.shop_jokers = [
        ShopItem(index=1, sort_id=9413, key="j_lusty_joker", set="Joker", name="Lusty Joker", cost=5, rarity=1),
    ]
    dec_inv13 = solve_shop(st_inv13)
    assert not (dec_inv13.action == "sell_joker" and dec_inv13.index == 5 and dec_inv13.buy_after_sell_key == "j_lusty_joker"), (
        f"Must NOT sell charging Invisible Joker for Lusty Joker! Got {dec_inv13}"
    )

    # 3. [G23-13] Ante 8 with Ice Cream + 1 Glass MUST NOT swap Ice Cream -> orphan Hanging Chad!
    st_ch13 = _base_state(deck="b_yellow", ante=8, money=12)
    st_ch13.stake = 3
    st_ch13.state_name = "SHOP"
    st_ch13.reroll_cost = 20
    st_ch13.full_deck[0].enhancement = "m_glass"
    st_ch13.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=28, visible=True)
    st_ch13.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Select", "chips_needed": 200000},
    }
    st_ch13.jokers = [
        JokerCard(index=1, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 95, "chip_mod": 5}}),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, edition="foil", sell_cost=4),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.85}),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, edition="foil", sell_cost=5, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=5, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
    ]
    st_ch13.shop_jokers = [
        ShopItem(index=1, sort_id=9414, key="j_hanging_chad", set="Joker", name="Hanging Chad", cost=4, rarity=1),
    ]
    dec_ch13 = solve_shop(st_ch13)
    assert not (dec_ch13.action == "sell_joker" and dec_ch13.index == 1 and dec_ch13.buy_after_sell_key == "j_hanging_chad"), (
        f"Must NOT swap Ice Cream (95 Chips) -> orphan Hanging Chad in A8! Got {dec_ch13}"
    )

    # 4. [G23-07] The Fish with D=2 and face-down cards MUST discard ?? instead of blind-playing them for 90 chips!
    st_f07 = _base_state(deck="b_yellow", ante=4, money=6)
    st_f07.stake = 3
    st_f07.state_name = "SELECTING_HAND"
    st_f07.hands_left = 2
    st_f07.discards_left = 2
    st_f07.chips = 9878
    st_f07.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=16000, boss=True)
    st_f07.jokers = [
        JokerCard(index=1, key="j_greedy_joker", name="Greedy Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_clever", name="Clever Joker", rarity=1, sell_cost=2, ability={"t_chips": 80, "type": "Two Pair"}),
        JokerCard(index=3, key="j_red_card", name="Red Card", rarity=1, sell_cost=2, ability={"mult": 18}),
        JokerCard(index=4, key="j_steel_joker", name="Steel Joker", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
    ]
    hid_cards = [
        PlayingCard(index=i, rank="2", rank_id=2, suit="Clubs", base_chips=2, hidden=True)
        for i in range(1, 6)
    ]
    st_f07.hand = hid_cards + [_card(6, "King", "Spades"), _card(7, "8", "Hearts"), _card(8, "3", "Diamonds")]
    st_f07.remaining_deck = list(st_f07.full_deck[:30])
    hdec_f07 = solve_hand(st_f07)
    assert hdec_f07.action == "discard", f"The Fish with D=2 and 5 face-down cards MUST discard ??, got {hdec_f07}"

    # 5. [G23-03] _best_eye_cycle_play with Photo+Sock MUST protect QueenC face card!
    from balatro_ai.solver.hand_solver import _best_eye_cycle_play
    st_ec03 = _base_state(deck="b_yellow", ante=7, money=5)
    st_ec03.stake = 3
    st_ec03.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=120000, boss=True)
    st_ec03.hands["Pair"].played_this_round = 1
    st_ec03.hands["High Card"].played_this_round = 1
    st_ec03.hands["Straight"].played_this_round = 1
    st_ec03.jokers = [
        JokerCard(index=1, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_sock_and_buskin", name="Sock and Buskin", rarity=2, sell_cost=3),
    ]
    st_ec03.hand = [
        _card(1, "4", "Hearts"), _card(2, "7", "Hearts"), _card(3, "3", "Diamonds"),
        _card(4, "Ace", "Diamonds"), _card(5, "Queen", "Clubs"), _card(6, "9", "Spades"),
        _card(7, "5", "Clubs"), _card(8, "2", "Spades"),
    ]
    ec_idxs = _best_eye_cycle_play(st_ec03)
    assert ec_idxs is not None and 5 not in ec_idxs, f"Eye cycle with Photo+Sock MUST keep QueenC (idx=5), got {ec_idxs}"

    # 6. [G23-20] Ante 4 at $18 MUST NOT spend $10 on Retcon luxury voucher!
    st_ret20 = _base_state(deck="b_yellow", ante=4, money=18)
    st_ret20.stake = 3
    st_ret20.state_name = "SHOP"
    st_ret20.reroll_cost = 20
    st_ret20.vouchers = ["v_directors_cut"]
    st_ret20.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 12000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 16000},
    }
    st_ret20.jokers = [
        JokerCard(index=1, key="j_fibonacci", name="Fibonacci", rarity=2, sell_cost=3),
        JokerCard(index=2, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.3}),
    ]
    st_ret20.shop_vouchers = [
        ShopItem(index=1, sort_id=9415, key="v_retcon", set="Voucher", name="Retcon", cost=10),
    ]
    dec_ret20 = solve_shop(st_ret20)
    assert dec_ret20.action != "buy_voucher", f"A4 at $18 must NOT drain cash on $10 Retcon voucher! Got {dec_ret20}"

    # 7. [G23-05] Buffoon Pack in-pack swap MUST NOT dump active Banner for flat Odd Todd!
    st_bp05 = _base_state(deck="b_yellow", ante=5, money=12)
    st_bp05.stake = 3
    st_bp05.state_name = "BUFFOON_PACK"
    st_bp05.pack_type = "BUFFOON_PACK"
    st_bp05.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=13, visible=True)
    st_bp05.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 40000},
    }
    st_bp05.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 22}),
        JokerCard(index=3, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.5}),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.8}),
        JokerCard(index=5, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
    ]
    st_bp05.pack_cards = [
        {"index": 1, "key": "j_odd_todd", "name": "Odd Todd", "set": "Joker", "rarity": 1, "sell_cost": 2, "can_select": True, "ability": {"extra": 31}},
        {"index": 2, "key": "j_joker", "name": "Joker", "set": "Joker", "rarity": 1, "sell_cost": 1, "can_select": True, "ability": {"mult": 4}},
    ]
    pdec_bp05 = solve_pack(st_bp05)
    assert not (pdec_bp05.action == "sell_joker" and pdec_bp05.index == 1), (
        f"Buffoon Pack must NOT dump Banner for marginal flat Odd Todd! Got {pdec_bp05}"
    )


def test_green_stake_g26_root_cause_fixes() -> None:
    """Regression suite for G26 Director's Cut, Tarot engine, Seeing Double upgrade, and Ox priming fixes."""
    from balatro_ai.solver.shop_solver import solve_blind_select

    # 1. [G25-16] A6 Pre-Boss The Flint (32k vs 72k) with $10 and Director's Cut MUST reroll Boss instead of dying with $10!
    st_fl16 = _base_state(deck="b_yellow", ante=6, money=10)
    st_fl16.stake = 3
    st_fl16.round = 17
    st_fl16.state_name = "BLIND_SELECT"
    st_fl16.vouchers = ["v_directors_cut"]
    st_fl16.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=13, visible=True)
    st_fl16.hands["Flush"] = HandInfo(name="Flush", level=4, chips=80, mult=10, l_chips=15, l_mult=2, played=6, visible=True)
    st_fl16.blind_on_deck = "Boss"
    st_fl16.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_flint", "name": "The Flint", "state": "Select", "chips_needed": 72000},
    }
    st_fl16.jokers = [
        JokerCard(index=1, key="j_lusty_joker", name="Lusty Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, sell_cost=2, ability={"extra": {"chips": 64, "chip_mod": 4}}),
        JokerCard(index=3, key="j_hologram", name="Hologram", rarity=2, edition="holo", sell_cost=4, ability={"x_mult": 2.25, "extra": 0.25}),
        JokerCard(index=4, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=5, key="j_vampire", name="Vampire", rarity=2, sell_cost=3, ability={"x_mult": 1.6}),
    ]
    bdec_fl16 = solve_blind_select(st_fl16)
    assert bdec_fl16.action == "reroll_boss", f"A6 lethal The Flint with $10 + Director's Cut MUST reroll Boss! Got {bdec_fl16}"

    # 2. [G25-19] A6 Two Pair build with Seeing Double + Ice Cream + Bootstraps + Campfire + Constellation MUST buy Ramen ($6)!
    st_rm19 = _base_state(deck="b_yellow", ante=6, money=30)
    st_rm19.stake = 3
    st_rm19.round = 16
    st_rm19.state_name = "SHOP"
    st_rm19.reroll_cost = 5
    st_rm19.hands["Two Pair"] = HandInfo(name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=24, visible=True)
    st_rm19.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_ox", "name": "The Ox", "state": "Upcoming", "chips_needed": 72000},
    }
    st_rm19.jokers = [
        JokerCard(index=1, key="j_ice_cream", name="Ice Cream", rarity=1, sell_cost=2, ability={"extra": {"chips": 75, "chip_mod": 5}}),
        JokerCard(index=2, key="j_bootstraps", name="Bootstraps", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_campfire", name="Campfire", rarity=3, sell_cost=4, ability={"x_mult": 1.75}),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 1.4}),
        JokerCard(index=5, key="j_seeing_double", name="Seeing Double", rarity=2, sell_cost=3),
    ]
    st_rm19.shop_jokers = [
        ShopItem(index=1, sort_id=9601, key="j_ramen", set="Joker", name="Ramen", cost=6, rarity=2, ability={"x_mult": 2.0}),
    ]
    dec_rm19 = solve_shop(st_rm19)
    assert dec_rm19.action == "sell_joker" and dec_rm19.buy_after_sell_key == "j_ramen", (
        f"A6 Two Pair build with $30 MUST upgrade Seeing Double/Ice Cream -> Ramen ($6)! Got {dec_rm19}"
    )

    # 3. [G25-Tarot] Shelf $3 c_chariot (Steel) / c_justice (Glass) MUST NOT be paid-rerolled away when consumable slot is open!
    st_tar = _base_state(deck="b_yellow", ante=6, money=38)
    st_tar.stake = 3
    st_tar.state_name = "SHOP"
    st_tar.reroll_cost = 5
    st_tar.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20, visible=True)
    st_tar.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 54000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 72000},
    }
    st_tar.jokers = [
        JokerCard(index=1, key="j_banner", name="Banner", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
    ]
    st_tar.shop_jokers = [
        ShopItem(index=1, sort_id=9602, key="c_chariot", set="Tarot", name="The Chariot", cost=3),
    ]
    dec_tar = solve_shop(st_tar)
    assert dec_tar.action == "buy_joker" and dec_tar.index == 1, (
        f"Must buy & hold $3 The Chariot (Steel) instead of paid-rerolling it away! Got {dec_tar}"
    )

    # 4. [G25-10] Flush Lv6 + Ancient + Bloodstone + Card Sharp on The Ox (H=4 D=3) MUST discard for Flush instead of wasting H=4 on High Card!
    st_ox10 = _base_state(deck="b_yellow", ante=7, money=24)
    st_ox10.stake = 3
    st_ox10.state_name = "SELECTING_HAND"
    st_ox10.hands_left = 4
    st_ox10.discards_left = 3
    st_ox10.chips = 0
    st_ox10.targets = {"ancient_suit": "Hearts", "most_played_poker_hand": "High Card"}
    st_ox10.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=120000, boss=True)
    st_ox10.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=18, visible=True)
    st_ox10.hands["High Card"] = HandInfo(name="High Card", level=5, chips=45, mult=5, l_chips=10, l_mult=1, played=19, visible=True)
    st_ox10.jokers = [
        JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=4, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
        JokerCard(index=5, key="j_bloodstone", name="Bloodstone", rarity=2, sell_cost=3),
    ]
    st_ox10.hand = [
        _card(1, "Jack", "Hearts"), _card(2, "9", "Hearts"), _card(3, "4", "Hearts"),
        _card(4, "Ace", "Spades"), _card(5, "9", "Clubs"), _card(6, "7", "Clubs"),
        _card(7, "4", "Spades"), _card(8, "2", "Diamonds"),
    ]
    ox_ids = {(c.rank, c.suit) for c in st_ox10.hand}
    st_ox10.remaining_deck = [c for c in st_ox10.full_deck if (c.rank, c.suit) not in ox_ids]
    hdec_ox10 = solve_hand(st_ox10)
    assert hdec_ox10.action == "discard", (
        f"Flush Lv6 + Ancient + Bloodstone + Card Sharp on The Ox (H=4 D=3, 3 Hearts) MUST discard for Flush, got {hdec_ox10}"
    )

    # 5. [G25-14] A8 Small Blind facing winnable Crimson Heart (200k) MUST NOT skip for tag_boss (25% Violet Vessel suicide)!
    st_tb14 = _base_state(deck="b_yellow", ante=8, money=88)
    st_tb14.stake = 3
    st_tb14.round = 21
    st_tb14.state_name = "BLIND_SELECT"
    st_tb14.blind_on_deck = "Small"
    st_tb14.hands["Two Pair"] = HandInfo(name="Two Pair", level=8, chips=160, mult=9, l_chips=20, l_mult=1, played=17, visible=True)
    st_tb14.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 100000, "tag_key": "tag_boss"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Upcoming", "chips_needed": 200000},
    }
    st_tb14.jokers = [
        JokerCard(index=1, key="j_bootstraps", name="Bootstraps", rarity=2, edition="holo", sell_cost=4),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 3.5, "extra": 0.25}),
    ]
    bdec_tb14 = solve_blind_select(st_tb14)
    assert bdec_tb14.action == "select_blind", (
        f"Winnable A8 Crimson Heart MUST play Small Blind instead of skipping for tag_boss (25% Violet Vessel)! Got {bdec_tb14}"
    )

    # 6. [G25-14] A8 Pre-Boss Violet Vessel ($98) with Hologram + Brainstorm MUST open $4 Standard Pack instead of reroll-spamming!
    st_std14 = _base_state(deck="b_yellow", ante=8, money=98)
    st_std14.stake = 3
    st_std14.round = 22
    st_std14.state_name = "SHOP"
    st_std14.reroll_cost = 3
    st_std14.vouchers = ["v_overstock_norm", "v_reroll_surplus"]
    st_std14.hands["Two Pair"] = HandInfo(name="Two Pair", level=5, chips=100, mult=6, l_chips=20, l_mult=1, played=17, visible=True)
    st_std14.blind_choices = {
        "Small": {"state": "Skipped"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000},
    }
    st_std14.jokers = [
        JokerCard(index=1, key="j_bootstraps", name="Bootstraps", rarity=2, edition="holo", sell_cost=4),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
        JokerCard(index=5, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"x_mult": 2.25, "extra": 0.25}),
    ]
    st_std14.shop_jokers = [
        ShopItem(index=1, sort_id=9610, key="c_moon", set="Tarot", name="The Moon", cost=3),
    ]
    st_std14.shop_boosters = [
        ShopItem(index=1, sort_id=9611, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4),
    ]
    dec_std14 = solve_shop(st_std14)
    assert dec_std14.action == "buy_booster" and dec_std14.index == 1, (
        f"Hologram + Brainstorm at $98 MUST open $4 Standard Pack (+0.25x x2!) instead of rerolling! Got {dec_std14}"
    )


def test_green_stake_g28_breakthrough_fixes() -> None:
    """Regression suite for G28 To Do List greed, Violet Vessel Glass vs Temperance, Invisible Joker selectivity, and 2->3 XM surplus hunt."""
    from balatro_ai.solver.consumable_solver import solve_pack

    # 1. [G27-01] A1 Big Blind with Ancient Joker + To Do List (Pair) at H=3 D=3 (chips=60/450) MUST discard for Flush instead of farming a 60-chip Pair!
    st_td01 = _base_state(deck="b_yellow", ante=1, money=4)
    st_td01.stake = 3
    st_td01.round = 2
    st_td01.state_name = "SELECTING_HAND"
    st_td01.hands_left = 3
    st_td01.discards_left = 3
    st_td01.chips = 60
    st_td01.targets = {"ancient_suit": "Clubs", "to_do_hand": "Pair"}
    st_td01.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=450, boss=False)
    st_td01.jokers = [
        JokerCard(index=1, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_todo_list", name="To Do List", rarity=1, sell_cost=2, ability={"to_do_poker_hand": "Pair", "extra": {"dollars": 4}}),
        JokerCard(index=3, key="j_ancient", name="Ancient Joker", rarity=3, sell_cost=4),
    ]
    st_td01.hand = [
        _card(1, "Ace", "Clubs"), _card(2, "9", "Clubs"), _card(3, "5", "Clubs"),
        _card(4, "10", "Spades"), _card(5, "10", "Diamonds"), _card(6, "7", "Hearts"),
        _card(7, "3", "Spades"), _card(8, "2", "Hearts"),
    ]
    td_ids = {(c.rank, c.suit) for c in st_td01.hand}
    st_td01.remaining_deck = [c for c in st_td01.full_deck if (c.rank, c.suit) not in td_ids]
    hdec_td01 = solve_hand(st_td01)
    assert hdec_td01.action == "discard", (
        f"A1 Big Blind with Ancient (3 Clubs) + To Do List (Pair) at H=3 MUST discard for Flush instead of 60-chip Pair greed! Got {hdec_td01}"
    )

    # 2. [G27-18] A8 R21 $61 facing 600k Violet Vessel (0 Glass) MUST pick c_justice (2.0x Glass) over c_temperance in Arcana Pack!
    st_vv05 = _base_state(deck="b_yellow", ante=8, money=61)
    st_vv05.stake = 3
    st_vv05.round = 22
    st_vv05.state_name = "SMODS_BOOSTER_OPENED"
    st_vv05.pack_type = "ARCANA_PACK"
    st_vv05.hands["Pair"] = HandInfo(name="Pair", level=15, chips=220, mult=16, l_chips=15, l_mult=1, played=25, visible=True)
    st_vv05.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000},
    }
    st_vv05.jokers = [
        JokerCard(index=1, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.85}),
        JokerCard(index=4, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"x_mult": 2.4}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_vv05.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Hearts"), _card(3, "Queen", "Clubs"),
        _card(4, "Jack", "Diamonds"), _card(5, "9", "Spades"), _card(6, "7", "Hearts"),
    ]
    st_vv05.pack_cards = [
        {"index": 1, "key": "c_justice", "set": "Tarot", "name": "Justice", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
        {"index": 2, "key": "c_temperance", "set": "Tarot", "name": "Temperance", "can_select": True},
        {"index": 3, "key": "c_devil", "set": "Tarot", "name": "The Devil", "can_select": True, "min_highlighted": 1, "max_highlighted": 1},
    ]
    pdec_vv05 = solve_pack(st_vv05)
    assert pdec_vv05.action == "pack_select" and pdec_vv05.index == 1, (
        f"A8 facing 600k Violet Vessel at $63 with 0 Glass MUST pick Justice (2x Glass) over Temperance! Got {pdec_vv05}"
    )

    # 3. [G27-12] A3 with 0 Strong XM (Raised Fist + Smiley + Rough Gem + Photograph) MUST NOT buy Invisible Joker!
    st_inv12 = _base_state(deck="b_yellow", ante=3, money=32)
    st_inv12.stake = 3
    st_inv12.round = 8
    st_inv12.state_name = "SHOP"
    st_inv12.reroll_cost = 5
    st_inv12.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 10400},
    }
    st_inv12.jokers = [
        JokerCard(index=1, key="j_raised_fist", name="Raised Fist", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_smiley", name="Smiley Face", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_rough_gem", name="Rough Gem", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_banner", name="Banner", rarity=1, sell_cost=2),
    ]
    st_inv12.shop_jokers = [
        ShopItem(index=1, sort_id=9801, key="j_invisible", set="Joker", name="Invisible Joker", cost=8, rarity=3),
    ]
    dec_inv12 = solve_shop(st_inv12)
    assert not (dec_inv12.action == "sell_joker" and dec_inv12.buy_after_sell_key == "j_invisible"), (
        f"0 Strong XM board MUST NOT buy $8 Invisible Joker to duplicate commons/Rough Gem! Got {dec_inv12}"
    )

    # 4. [G28-3XM] A6 $48 holding 2 Strong XM (Ramen+Duo) + weak Sly MUST reroll $5 idle surplus above $25 to hunt 3rd strong xMult!
    st_3xm = _base_state(deck="b_yellow", ante=6, money=48)
    st_3xm.stake = 3
    st_3xm.round = 15
    st_3xm.state_name = "SHOP"
    st_3xm.reroll_cost = 5
    st_3xm.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=26, visible=True)
    st_3xm.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 36000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 54000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 72000},
    }
    st_3xm.jokers = [
        JokerCard(index=1, key="j_sly", name="Sly Joker", rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_supernova", name="Supernova", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_ramen", name="Ramen", rarity=2, sell_cost=3, ability={"x_mult": 1.9}),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_3xm.shop_jokers = []
    dec_3xm = solve_shop(st_3xm)
    assert dec_3xm.action == "reroll", (
        f"A6 with $48 idle surplus ($23 above $25 cap) and 2 Strong XM + weak Sly MUST reroll $5 to hunt 3rd strong xMult! Got {dec_3xm}"
    )


def test_green_stake_g30_macro_and_tactical_fixes() -> None:
    """G30 live80 macro-economy + tactical regressions:
    1. [G29-13] A6 Pre-Boss lethal The Needle (17% clear) MUST buy $4 Mr. Bones instead of leaving shop to die!
    2. [G29-18] A2 at $26 cash MUST NOT break $25 interest engine to buy $10 v_telescope ($26->$16) or Standard Pack without Hologram!
    3. [G29-20] A5 Pre-Boss Arcana Pack with Blueprint + 0 Strong XM MUST sell Abstract Joker for The Soul, NOT pick The World!
    4. [G29-09] A6 Big Blind with Duo + Blueprint + D=3 discards and no Pair MUST discard instead of playing High Card!
    5. [G29-04] A4 with Brainstorm + 0 Strong XM + $32 cash MUST continue rerolling ($6) to hunt 1st xMult target!
    """
    # 1. [G29-13] A6 Pre-Boss The Needle (17% clear) MUST buy $4 Mr. Bones!
    st_nb = _base_state(deck="b_yellow", ante=6, money=5)
    st_nb.stake = 3
    st_nb.round = 16
    st_nb.state_name = "SHOP"
    st_nb.reroll_cost = 5
    st_nb.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=26, visible=True)
    st_nb.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_needle", "name": "The Needle", "state": "Select", "chips_needed": 36000},
    }
    st_nb.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_ride_the_bus", name="Ride the Bus", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=3, key="j_swashbuckler", name="Swashbuckler", rarity=1, sell_cost=3, edition="holo", ability={"mult": 12}),
        JokerCard(index=4, key="j_half", name="Half Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
        JokerCard(index=5, key="j_blackboard", name="Blackboard", rarity=2, sell_cost=3),
    ]
    st_nb.shop_jokers = [
        ShopItem(index=1, sort_id=9911, key="j_mr_bones", set="Joker", name="Mr. Bones", cost=4, rarity=2),
    ]
    dec_nb = solve_shop(st_nb)
    assert dec_nb.action == "sell_joker" and dec_nb.buy_after_sell_key == "j_mr_bones", (
        f"Facing 17%-clear A6 The Needle, MUST swap for $4 Mr. Bones to survive! Got {dec_nb}"
    )

    # 2. [G29-18] A2 at $26 cash MUST preserve $25 compounding interest against non-Telescope junk (Standard Pack without Hologram)
    st_a2e = _base_state(deck="b_yellow", ante=2, money=26)
    st_a2e.stake = 3
    st_a2e.round = 3
    st_a2e.state_name = "SHOP"
    st_a2e.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_head", "name": "The Head", "state": "Upcoming", "chips_needed": 1800},
    }
    st_a2e.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_popcorn", name="Popcorn", rarity=1, sell_cost=2, ability={"mult": 20}),
    ]
    st_a2e.shop_vouchers = []
    st_a2e.shop_boosters = [ShopItem(index=1, sort_id=9913, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4)]
    dec_a2e = solve_shop(st_a2e)
    assert dec_a2e.action == "next_round", (
        f"A2 at $26 MUST preserve $25 compounding interest instead of opening Standard Pack ($22) without Hologram! Got {dec_a2e}"
    )
    # Unpinned from G30 regression: when v_telescope ($10) is offered in A2, it is evaluated freely without hardcoded pin
    st_a2e_tel = _base_state(deck="b_yellow", ante=2, money=26)
    st_a2e_tel.stake = 3
    st_a2e_tel.round = 3
    st_a2e_tel.state_name = "SHOP"
    st_a2e_tel.blind_choices = st_a2e.blind_choices
    st_a2e_tel.jokers = list(st_a2e.jokers)
    st_a2e_tel.shop_vouchers = [ShopItem(index=1, sort_id=9912, key="v_telescope", set="Voucher", name="Telescope", cost=10)]
    dec_a2e_tel = solve_shop(st_a2e_tel)
    assert dec_a2e_tel.action in ("buy_voucher", "next_round"), f"Unexpected Telescope decision: {dec_a2e_tel}"

    # 3. [G29-20] A5 Pre-Boss Arcana Pack with Blueprint + 0 Strong XM MUST sell Abstract for The Soul!
    st_bp_soul = _base_state(deck="b_yellow", ante=5, money=17)
    st_bp_soul.stake = 3
    st_bp_soul.round = 14
    st_bp_soul.state_name = "SMODS_BOOSTER_OPENED"
    st_bp_soul.pack_choices_left = 1
    st_bp_soul.hands["Two Pair"] = HandInfo(name="Two Pair", level=4, chips=80, mult=5, l_chips=20, l_mult=1, played=12, visible=True)
    st_bp_soul.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_psychic", "name": "The Psychic", "state": "Select", "chips_needed": 40000},
    }
    st_bp_soul.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 24}),
        JokerCard(index=4, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_arrowhead", name="Arrowhead", rarity=2, sell_cost=4, edition="polychrome"),
    ]
    st_bp_soul.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Hearts"), _card(3, "Queen", "Clubs"),
        _card(4, "Jack", "Diamonds"), _card(5, "9", "Spades"), _card(6, "7", "Hearts"),
    ]
    st_bp_soul.pack_cards = [
        {"index": 1, "key": "c_soul", "set": "Spectral", "name": "The Soul", "can_select": True},
        {"index": 2, "key": "c_star", "set": "Tarot", "name": "The Star", "can_select": True, "min_highlighted": 1, "max_highlighted": 3},
        {"index": 3, "key": "c_world", "set": "Tarot", "name": "The World", "can_select": True, "min_highlighted": 1, "max_highlighted": 3},
    ]
    pdec_bp_soul = solve_pack(st_bp_soul)
    assert pdec_bp_soul.action == "sell_joker", (
        f"A5 Pre-Boss with Blueprint + 0 Strong XM MUST sell filler for The Soul instead of picking The World! Got {pdec_bp_soul}"
    )

    # 4. [G29-09] A6 Big Blind (54k) with Duo + Blueprint + D=3 discards and no Pair MUST discard, NOT play High Card!
    st_duo_d = _base_state(deck="b_yellow", ante=6, money=28)
    st_duo_d.stake = 3
    st_duo_d.round = 17
    st_duo_d.hands_left = 4
    st_duo_d.discards_left = 3
    st_duo_d.blind = BlindInfo(name="Big Blind", key="bl_big", chips_needed=54000, boss=False)
    st_duo_d.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=18, visible=True)
    st_duo_d.jokers = [
        JokerCard(index=1, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4),
        JokerCard(index=2, key="j_stuntman", name="Stuntman", rarity=3, sell_cost=4),
        JokerCard(index=3, key="j_trousers", name="Spare Trousers", rarity=2, sell_cost=3, ability={"mult": 16}),
        JokerCard(index=4, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_duo_d.hand = [
        _card(1, "10", "Clubs"), _card(2, "9", "Hearts"), _card(3, "8", "Clubs"),
        _card(4, "4", "Spades"), _card(5, "3", "Hearts"), _card(6, "2", "Diamonds"),
    ]
    hdec_duo = solve_hand(st_duo_d)
    assert hdec_duo.action == "discard", (
        f"A6 Big Blind with Duo + Blueprint + D=3 discards and 0 Pairs MUST discard for Pair instead of burning High Card! Got {hdec_duo}"
    )

    # 5. [G29-04] A4 with Brainstorm + 0 Strong XM + $32 cash MUST reroll $6 to hunt 1st xMult target!
    st_bs4 = _base_state(deck="b_yellow", ante=4, money=32)
    st_bs4.stake = 3
    st_bs4.round = 11
    st_bs4.state_name = "SHOP"
    st_bs4.reroll_cost = 6
    st_bs4.vouchers = ["v_overstock_norm"]
    st_bs4.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Select", "chips_needed": 16000},
    }
    st_bs4.jokers = [
        JokerCard(index=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, sell_cost=2),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=3, key="j_mail", name="Mail-In Rebate", rarity=1, sell_cost=2),
        JokerCard(index=4, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2),
        JokerCard(index=5, key="j_banner", name="Banner", rarity=1, sell_cost=2),
    ]
    st_bs4.shop_jokers = []
    dec_bs4 = solve_shop(st_bs4)
    assert dec_bs4.action == "reroll", (
        f"A4 with Brainstorm + 0 Strong XM + $32 cash MUST take $6 reroll ($26 left) to hunt 1st xMult target! Got {dec_bs4}"
    )

from pathlib import Path


def test_conftest_catalog_factories() -> None:
    """Verify catalog_data.json-backed factories enforce canonical keys and schemas."""
    import pytest

    j_td = make_joker("j_todo_list", index=2, ability={"to_do_poker_hand": "Pair"})
    assert j_td.name == "To Do List"
    assert j_td.ability["to_do_poker_hand"] == "Pair"
    assert j_td.ability["extra"]["dollars"] == 4

    j_sz = make_joker("j_selzer", index=1)
    assert j_sz.ability["extra"] == 10

    with pytest.raises(KeyError):
        make_joker("j_seltzer")
    with pytest.raises(KeyError):
        make_joker("j_showman")
    with pytest.raises(ValueError):
        make_joker("j_supernova", ability={"mult": 18})

    st = base_state(deck="b_yellow", ante=3, money=25, stake=3)
    assert st.stake == 3
    assert st.base_hands == 4 and st.base_discards == 2


def test_solver_import_dag_zero_cycles() -> None:
    """Verify strict 6-layer DAG across all 10 balatro_ai.solver modules with zero circular or local cycle imports."""
    import ast
    import subprocess
    import sys

    layer_map = {
        "archetype": 2,
        "joker_order": 2,
        "deck_sim": 2,
        "hand_candidates": 3,
        "hand_rollout": 3,
        "hand_solver": 3,
        "state_eval": 4,
        "consumable_solver": 5,
        "blind_solver": 6,
        "shop_solver": 6,
    }
    solver_dir = Path("balatro_ai/solver")
    found_mods = {p.stem for p in solver_dir.glob("*.py") if p.stem != "__init__"}
    assert found_mods == set(layer_map.keys()), f"Unexpected solver modules: {found_mods ^ set(layer_map)}"

    for mod_name, my_layer in layer_map.items():
        mod_path = solver_dir / f"{mod_name}.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        # 1. Zero function-local solver imports anywhere in AST
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod_ref = getattr(node, "module", "") or ""
                if "balatro_ai.solver" in mod_ref and node.col_offset > 0:
                    raise AssertionError(f"Function-local solver import in {mod_path}:{node.lineno}: {mod_ref}")
        # 2. Strict DAG direction on top-level solver imports
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("balatro_ai.solver."):
                dep = node.module.split(".")[-1]
                dep_layer = layer_map[dep]
                assert dep_layer <= my_layer, f"Layer violation: {mod_name}(L{my_layer}) imports {dep}(L{dep_layer})"
                if mod_name == "archetype":
                    raise AssertionError(f"Layer-2 archetype must not import solver module {dep}")
                if mod_name == "blind_solver" and dep == "shop_solver":
                    raise AssertionError("blind_solver must not import shop_solver")

    ordered = [
        "balatro_ai.solver.archetype",
        "balatro_ai.solver.joker_order",
        "balatro_ai.solver.deck_sim",
        "balatro_ai.solver.hand_candidates",
        "balatro_ai.solver.hand_rollout",
        "balatro_ai.solver.hand_solver",
        "balatro_ai.solver.state_eval",
        "balatro_ai.solver.consumable_solver",
        "balatro_ai.solver.blind_solver",
        "balatro_ai.solver.shop_solver",
    ]
    for seq in (ordered, list(reversed(ordered))):
        code = "; ".join(f"import {m}" for m in seq)
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert res.returncode == 0, f"Circular import detected for order {seq}: {res.stderr}"


def test_luchador_debuffed_not_sold() -> None:
    """Debuffed Luchador (Crimson Heart or perished Perishable) must not be sold for $0 Boss disable."""
    from balatro_ai.solver.shop_solver import _find_luchador_sell_index

    # 1. Crimson Heart debuffs visible Luchador -> wait 1 hand instead of selling!
    st_ch = _base_state(ante=8, money=10)
    st_ch.state_name = "SELECTING_HAND"
    st_ch.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=100000, boss=True, disabled=False)
    st_ch.jokers = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, sell_cost=1, can_sell=True),
        JokerCard(index=2, key="j_luchador", name="Luchador", rarity=2, sell_cost=2, can_sell=True, debuff=True),
    ]
    assert _find_luchador_sell_index(st_ch) is None

    # 2. Once Crimson Heart rotates off Luchador (debuff=False) -> sell returns 1-based index 2!
    st_ch.jokers[1].debuff = False
    assert _find_luchador_sell_index(st_ch) == 2

    # 3. Perished Perishable Luchador on The Plant -> must not sell!
    st_per = _base_state(ante=5, money=10)
    st_per.state_name = "SELECTING_HAND"
    st_per.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=20000, boss=True, disabled=False)
    st_per.jokers = [
        JokerCard(index=1, key="j_luchador", name="Luchador", rarity=2, sell_cost=2, can_sell=True, perishable=True, debuff=True),
    ]
    assert _find_luchador_sell_index(st_per) is None

    # 4. Amber Acorn hidden Luchador: debuffed in known_jokers or live slot -> None; healthy -> index!
    st_ac = _base_state(ante=8, money=10)
    st_ac.state_name = "SELECTING_HAND"
    st_ac.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=100000, boss=True, disabled=False)
    st_ac.known_jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, can_sell=True),
        JokerCard(index=2, key="j_luchador", name="Luchador", rarity=2, sell_cost=2, can_sell=True, perishable=True, debuff=True),
    ]
    st_ac.jokers = [
        JokerCard(index=1, hidden=True, sell_cost=5, can_sell=True),
        JokerCard(index=2, hidden=True, sell_cost=2, can_sell=True, perishable=True, debuff=True),
    ]
    assert _find_luchador_sell_index(st_ac) is None
    st_ac.known_jokers[1].debuff = False
    assert _find_luchador_sell_index(st_ac) is None  # live slot still debuffed
    st_ac.jokers[1].debuff = False
    assert _find_luchador_sell_index(st_ac) == 2


def test_game_state_from_dict_top_level_reroll_fallback() -> None:
    """GameState.from_dict falls back to top-level reroll_cost/free_rerolls outside SHOP and prefers shop.* when present."""
    st_no_shop = GameState.from_dict({"state_name": "BLIND_SELECT", "reroll_cost": 0, "free_rerolls": 2})
    assert st_no_shop.reroll_cost == 0 and st_no_shop.free_rerolls == 2

    st_with_shop = GameState.from_dict({
        "state_name": "SHOP",
        "reroll_cost": 5,
        "free_rerolls": 1,
        "shop": {"reroll_cost": 3, "free_rerolls": 0},
    })
    assert st_with_shop.reroll_cost == 3 and st_with_shop.free_rerolls == 0

    st_default = GameState.from_dict({"state_name": "SELECTING_HAND"})
    assert st_default.reroll_cost == 5 and st_default.free_rerolls == 0
