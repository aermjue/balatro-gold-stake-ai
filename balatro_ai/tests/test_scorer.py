"""Unit tests for Balatro 1.0.1o poker hand evaluator and exact scoring engine."""
from __future__ import annotations

import pytest

from balatro_ai.engine.cards import BlindInfo, GameState, HandInfo, JokerCard, PlayingCard
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import score_hand


def make_card(
    rank: str,
    suit: str,
    enhancement: str = "none",
    edition: str | None = None,
    seal: str | None = None,
    debuff: bool = False,
    bonus_chips: int = 0,
) -> PlayingCard:
    r_map = {
        "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
        "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
    }
    rid = r_map[rank]
    nom = 11 if rid == 14 else (10 if rid >= 10 else rid)
    return PlayingCard(
        rank=rank,
        rank_id=rid,
        suit=suit,
        base_chips=nom,
        bonus_chips=bonus_chips,
        enhancement=enhancement,
        edition=edition,
        seal=seal,
        debuff=debuff,
    )


def make_state(
    jokers: list[JokerCard] | None = None,
    blind: BlindInfo | None = None,
    hands_left: int = 4,
    discards_left: int = 2,
    money: int = 10,
    deck: str = "b_checkered",
) -> GameState:
    base_hands = {
        "High Card": HandInfo("High Card", True, 1, 5, 1, 10, 1),
        "Pair": HandInfo("Pair", True, 1, 10, 2, 15, 1),
        "Two Pair": HandInfo("Two Pair", True, 1, 20, 2, 20, 1),
        "Three of a Kind": HandInfo("Three of a Kind", True, 1, 30, 3, 20, 2),
        "Straight": HandInfo("Straight", True, 1, 30, 4, 30, 3),
        "Flush": HandInfo("Flush", True, 1, 35, 4, 15, 2),
        "Full House": HandInfo("Full House", True, 1, 40, 4, 25, 2),
        "Four of a Kind": HandInfo("Four of a Kind", True, 1, 60, 7, 30, 3),
        "Straight Flush": HandInfo("Straight Flush", True, 1, 100, 8, 40, 4),
        "Five of a Kind": HandInfo("Five of a Kind", False, 1, 120, 12, 35, 3),
        "Flush House": HandInfo("Flush House", False, 1, 140, 14, 40, 4),
        "Flush Five": HandInfo("Flush Five", False, 1, 160, 16, 50, 3),
    }
    return GameState(
        raw={},
        state=1,
        state_name="SELECTING_HAND",
        stage=2,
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
        ante=1,
        round=1,
        money=money,
        bankrupt_at=0,
        interest_cap=25,
        interest_amount=1,
        skips=0,
        probabilities_normal=1.0,
        tarots_used=0,
        starting_deck_size=52,
        chips=0.0,
        round_eval_dollars=0,
        hands_left=hands_left,
        discards_left=discards_left,
        hands_played=0,
        discards_used=0,
        jokers_purchased=0,
        hand_size=8,
        joker_slots=5,
        consumable_slots=2,
        blind_on_deck="Small",
        boss_rerolled=False,
        blind=blind or BlindInfo(key="bl_small", name="Small Blind", chips_needed=300),
        blind_choices={},
        hand=[],
        jokers=jokers or [],
        consumables=[],
        hands=base_hands,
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


def test_poker_hands_basic_and_modifiers() -> None:
    flush = [make_card("2", "Spades"), make_card("5", "Spades"), make_card("9", "Spades"), make_card("Jack", "Spades"), make_card("Ace", "Spades")]
    name, sc, _ = evaluate_poker_hand(flush)
    assert name == "Flush"
    assert len(sc) == 5

    # Four Fingers flush
    name, sc, _ = evaluate_poker_hand(flush[:4], four_fingers=True)
    assert name == "Flush"
    assert len(sc) == 4

    # Shortcut straight
    shortcut_hand = [make_card("2", "Spades"), make_card("4", "Hearts"), make_card("6", "Clubs"), make_card("7", "Diamonds"), make_card("9", "Spades")]
    name, _, _ = evaluate_poker_hand(shortcut_hand, shortcut=True)
    assert name == "Straight"

    # Stone card included in scoring hand alongside Pair
    pair_stone = [make_card("King", "Hearts"), make_card("King", "Spades"), make_card("3", "Clubs", enhancement="m_stone")]
    name, sc, _ = evaluate_poker_hand(pair_stone)
    assert name == "Pair"
    assert len(sc) == 3

    # Full house contains Pair and Three of a Kind
    fh = [make_card("Ace", "Spades"), make_card("Ace", "Hearts"), make_card("Ace", "Clubs"), make_card("4", "Diamonds"), make_card("4", "Spades")]
    name, _, parts = evaluate_poker_hand(fh)
    assert name == "Full House"
    assert parts["Three of a Kind"]
    assert parts["Pair"]
    assert parts["Two Pair"]


def test_exact_scoring_flush_and_photo_chad() -> None:
    # Base Flush: 35 chips, 4 mult + A(11), K(10), 9(9), 5(5), 2(2) = 72 * 4 = 288
    cards = [make_card("Ace", "Spades"), make_card("King", "Spades"), make_card("9", "Spades"), make_card("5", "Spades"), make_card("2", "Spades")]
    st = make_state()
    res = score_hand(st, cards, [])
    assert res.min_score == 288

    # Photograph + Hanging Chad with King FIRST:
    # Base: 35 chips, 4 mult.
    # King triggers 3 times (1 + 2 from Chad): +10*3 = +30 chips, *2 *2 *2 = *8 mult -> 32 mult
    # Remaining 9, 5, 2, Ace: +27 chips -> 35+30+27 = 92 chips, 32 mult -> 2944
    cards_k_first = [make_card("King", "Spades"), make_card("Ace", "Spades"), make_card("9", "Spades"), make_card("5", "Spades"), make_card("2", "Spades")]
    jokers = [
        JokerCard(key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2}),
        JokerCard(key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2}),
    ]
    res2 = score_hand(make_state(jokers=jokers), cards_k_first, [])
    assert res2.min_score == 2944


def test_joker_order_baseball_and_editions() -> None:
    # Uncommon Joker (rarity=2) + Baseball Card (x1.5) + Polychrome
    # High card Ace(11): base 5+11=16 chips, mult=1
    # Joker 1 (Abstract, Uncommon? no, Blackboard rarity=2, say Blackboard active with empty held -> x3):
    # Stage 5:
    #   j0: Blackboard (rarity=2, foil=+50 chips -> 66 chips), x3 mult -> 3 mult; Baseball Card triggers x1.5 -> 4.5 mult; Polychrome -> x1.5 -> 6.75 mult
    #   j1: Baseball Card (rarity=3, no effect on self)
    jokers = [
        JokerCard(key="j_blackboard", name="Blackboard", rarity=2, edition="polychrome", ability={"extra": 3}),
        JokerCard(key="j_baseball", name="Baseball Card", rarity=3, ability={"extra": 1.5}),
    ]
    # Add Foil on Baseball? No, let's keep plain: 16 * 6.75 = 108
    res = score_hand(make_state(jokers=jokers), [make_card("Ace", "Spades")], [])
    assert res.min_score == 108


def test_steel_mime_baron_and_blueprint() -> None:
    # King held in hand with Steel + Red Seal + Mime + Blueprint copying Mime + Baron
    # Base High Card 2(2): 5+2=7 chips, 1 mult
    # Held King: reps = 1 + 1(Red) + 1(Mime) + 1(Blueprint->Mime) = 4 reps
    # Each rep: Steel (*1.5) + Baron (*1.5) = *2.25 => 2.25^4 = 25.62890625
    # 7 * 25.62890625 = 179.402 -> floor 179
    jokers = [
        JokerCard(key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(key="j_mime", name="Mime", rarity=2, ability={"extra": 1}),
        JokerCard(key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5}),
    ]
    played = [make_card("2", "Hearts")]
    held = [make_card("King", "Spades", enhancement="m_steel", seal="Red")]
    res = score_hand(make_state(jokers=jokers), played, held)
    assert res.min_score == 179


def test_boss_blinds_flint_psychic_eye_mouth() -> None:
    st_flint = make_state(blind=BlindInfo(key="bl_flint", name="The Flint", chips_needed=1000, boss=True))
    res = score_hand(st_flint, [make_card("Ace", "Spades"), make_card("Ace", "Hearts")], [])
    # Pair base: 10 chips, 2 mult -> Flint halves: 5 chips, 1 mult -> +22 chips = 27 * 1 = 27
    assert res.min_score == 27

    st_psychic = make_state(blind=BlindInfo(key="bl_psychic", name="The Psychic", chips_needed=1000, boss=True, debuff={"h_size_ge": 5}))
    res_p = score_hand(st_psychic, [make_card("Ace", "Spades"), make_card("Ace", "Hearts")], [])
    assert res_p.debuffed_hand is True
    assert res_p.min_score == 0


def test_audit_scorer_fixes() -> None:
    # 1. j_selzer retriggers played cards once
    selz = JokerCard(key="j_selzer", name="Seltzer", rarity=2, ability={"extra": 10})
    st_s = make_state(jokers=[selz])
    res_s = score_hand(st_s, [make_card("Ace", "Spades")], [])
    # High Card Ace: base 5 + 11*2 = 27 chips * 1 mult = 27
    assert res_s.min_score == 27

    # 2. j_todo_list grants expected_dollars on matching hand
    todo = JokerCard(key="j_todo_list", name="To Do List", rarity=1, ability={"to_do_poker_hand": "Pair", "extra": {"dollars": 4}})
    res_td = score_hand(make_state(jokers=[todo]), [make_card("7", "Spades"), make_card("7", "Hearts")], [])
    assert res_td.expected_dollars == 4.0

    # 3. j_oops scales probability even when state.raw is populated (shop sim)
    blood = JokerCard(key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}})
    oops = JokerCard(key="j_oops", name="Oops! All 6s", rarity=2, ability={})
    st_oops = make_state(jokers=[blood])
    st_oops.raw = {"live": True}
    st_oops.probabilities_normal = 1.0
    res_oops = score_hand(st_oops, [make_card("Ace", "Hearts")], [], [blood, oops])
    assert res_oops.min_score == res_oops.max_score  # 2/2 = guaranteed 1.5x

    # 4. Debuffed face card before live face card does NOT steal Photograph first-face trigger
    photo = JokerCard(key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2})
    deb_k = make_card("King", "Spades", debuff=True)
    live_k = make_card("King", "Hearts")
    res_ph = score_hand(make_state(jokers=[photo]), [deb_k, live_k], [])
    # Pair K(debuff)+K(live): base 10+10(live K) = 20 chips; 2 * 2(Photo on live K) = 4 mult -> 80
    assert res_ph.min_score == 80

    # 5. Blueprint copying Baseball Card triggers x1.5 on uncommon jokers
    bp = JokerCard(key="j_blueprint", name="Blueprint", rarity=3)
    bb_card = JokerCard(key="j_baseball", name="Baseball Card", rarity=3, ability={"extra": 1.5})
    unc = JokerCard(key="j_stencil", name="Joker Stencil", rarity=2, ability={"x_mult": 1.0})
    st_bb = make_state(jokers=[bp, bb_card, unc])
    st_bb.joker_slots = 3
    res_bb = score_hand(st_bb, [make_card("Ace", "Spades")], [])
    # High Card Ace (16 chips, 1 mult): Baseball x1.5 + Blueprint->Baseball x1.5 = x2.25 -> floor(36)
    assert res_bb.min_score == 36

    # 6. j_loyalty_card uses total_hands_played (6th hand after create triggers) and respects live loyalty_remaining == 0
    loy = JokerCard(key="j_loyalty_card", name="Loyalty Card", rarity=2, ability={"hands_played_at_create": 0, "extra": {"every": 5, "Xmult": 4}})
    st_loy = make_state(jokers=[loy])
    st_loy.hands_played = 0
    st_loy.total_hands_played = 4
    assert score_hand(st_loy, [make_card("Ace", "Spades")], []).min_score == 16
    st_loy.total_hands_played = 5
    assert score_hand(st_loy, [make_card("Ace", "Spades")], []).min_score == 64

    loy_live = JokerCard(key="j_loyalty_card", name="Loyalty Card", rarity=2, ability={"loyalty_remaining": 0, "hands_played_at_create": 0, "extra": {"every": 5, "Xmult": 4}})
    st_loy.jokers = [loy_live]
    st_loy.total_hands_played = 2
    assert score_hand(st_loy, [make_card("Ace", "Spades")], []).min_score == 64
    loy_live.ability["loyalty_remaining"] = 1
    assert score_hand(st_loy, [make_card("Ace", "Spades")], []).min_score == 16


def test_p4_hook_and_tooth_scoring():
    """Verify The Hook Green Joker / Ramen / Shoot the Moon / Blackboard interactions, The Tooth -$1/card, and To Do List fallback."""
    # 1. The Hook with Green Joker (mult=1) + held cards gives max(0, 1-1)+1 = 1 Mult -> 54 * 3 = 162 (not 216)
    green = JokerCard(key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 1, "extra": {"hand_add": 1}})
    st_hook = make_state(jokers=[green], blind=BlindInfo(key="bl_hook", name="The Hook", boss=True))
    played_tp = [
        make_card("Ace", "Spades"),
        make_card("Ace", "Diamonds"),
        make_card("6", "Clubs"),
        make_card("6", "Diamonds"),
        make_card("10", "Spades"),
    ]
    held_3 = [make_card("King", "Spades"), make_card("7", "Hearts"), make_card("4", "Clubs")]
    res_hook_gj = score_hand(st_hook, played_tp, held_3)
    assert res_hook_gj.min_score == 162

    # 2. The Hook with Ramen (x_mult=2.0) + 2 held cards loses 0.02x -> 1.98x
    ramen = JokerCard(key="j_ramen", name="Ramen", rarity=2, ability={"x_mult": 2.0})
    st_hook.jokers = [ramen]
    res_hook_ramen = score_hand(st_hook, [make_card("Ace", "Spades")], [make_card("7", "Hearts"), make_card("4", "Clubs")])
    assert res_hook_ramen.min_score == 31  # floor(16 * 1.98) = 31

    # 3. The Hook with Shoot the Moon: <=2 held gives 0 bonus; 4 held gives min < expected < max
    stm = JokerCard(key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, ability={"extra": 13})
    st_hook.jokers = [stm]
    res_stm_2 = score_hand(st_hook, [make_card("Ace", "Spades")], [make_card("Queen", "Hearts"), make_card("Queen", "Spades")])
    assert res_stm_2.min_score == 16 and res_stm_2.max_score == 16

    held_4 = [
        make_card("Queen", "Hearts"),
        make_card("7", "Spades"),
        make_card("5", "Clubs"),
        make_card("3", "Diamonds"),
    ]
    res_stm_4 = score_hand(st_hook, [make_card("Ace", "Spades")], held_4)
    assert res_stm_4.min_score == 16
    assert res_stm_4.min_score < res_stm_4.expected_score < res_stm_4.max_score

    # 4. The Tooth sets expected_dollars = -len(played), and To Do List falls back to state.targets["to_do_hand"]
    todo = JokerCard(key="j_todo_list", name="To Do List", rarity=1, ability={"extra": {"dollars": 4}})
    st_tooth = make_state(jokers=[todo], blind=BlindInfo(key="bl_tooth", name="The Tooth", boss=True))
    st_tooth.targets["to_do_hand"] = "Pair"
    res_t = score_hand(st_tooth, [make_card("Ace", "Spades"), make_card("Ace", "Hearts"), make_card("King", "Clubs")], [])
    assert res_t.expected_dollars == 1.0  # +4 - 3 played cards


def test_throwback_skips_scoring() -> None:
    tb = JokerCard(key="j_throwback", name="Throwback", rarity=2, ability={"extra": 0.25, "x_mult": 1.0})
    st0 = make_state(jokers=[tb])
    st0.skips = 0
    # High Card Ace: 16 * 1 = 16
    assert score_hand(st0, [make_card("Ace", "Spades")], []).min_score == 16

    st4 = make_state(jokers=[tb])
    st4.skips = 4
    # skips=4 => 1 + 0.25*4 = x2.0 -> 16 * 2 = 32
    assert score_hand(st4, [make_card("Ace", "Spades")], []).min_score == 32


def test_stone_card_suppresses_rank_jokers() -> None:
    """Stone Card (m_stone) has no rank or suit unless Vampire strips its enhancement first."""
    scholar = JokerCard(key="j_scholar", name="Scholar", rarity=1, ability={"extra": {"chips": 20, "mult": 4}})
    fib = JokerCard(key="j_fibonacci", name="Fibonacci", rarity=2, ability={"extra": 8})
    stm = JokerCard(key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, ability={"extra": 13})
    baron = JokerCard(key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5})

    stone_ace = make_card("Ace", "Spades", enhancement="m_stone")
    stone_queen = make_card("Queen", "Hearts", enhancement="m_stone")
    stone_king = make_card("King", "Clubs", enhancement="m_stone")

    st = make_state(jokers=[scholar, fib, stm, baron])
    res = score_hand(st, [stone_ace], [stone_queen, stone_king])
    # High Card Lv1 (5 chips, 1 mult) + Stone (+50 chips) = 55 * 1 = 55 (ZERO Scholar/Fib/STM/Baron triggers!)
    assert res.min_score == 55
    assert res.expected_score == 55

    # If Vampire precedes Scholar, Vampire strips m_stone -> Ace rank returns and triggers Scholar (+20c, +4m)
    vamp = JokerCard(key="j_vampire", name="Vampire", rarity=2, ability={"extra": 0.1, "x_mult": 1.0})
    st_v = make_state(jokers=[vamp, scholar])
    res_v = score_hand(st_v, [make_card("Ace", "Spades", enhancement="m_stone")], [])
    # Base 5 + 11 (Ace) + 20 (Scholar) = 36 chips; (1 + 4 Scholar) * 1.1 (Vampire) = 5.5 -> floor(198) = 198
    assert res_v.min_score == 198


def test_pure_math_scorer_precision_fixes() -> None:
    """Verify live_money, Midas/Vampire order, Lucky Cat/Wee isolation, Raised Fist Hook, Stencil, Flower Pot, and env alignment."""
    # 1a. Mid-hand money updates live_money for Bull & Bootstraps under The Tooth / The Ox / Golden Ticket / Business Card
    bull = JokerCard(key="j_bull", name="Bull", rarity=2, ability={"extra": 2})
    tooth = BlindInfo(key="bl_tooth", name="The Tooth", boss=True)
    st_tb = make_state(jokers=[bull], blind=tooth, money=20)
    res_tb = score_hand(
        st_tb,
        [make_card("Ace", "Spades"), make_card("Ace", "Hearts"), make_card("King", "Clubs")],
        [],
    )
    # Pair Lv1 (10c, 2m) + 22c (Aces); live_money = 20 - 3 = 17 => Bull +34c -> 66 * 2 = 132
    assert res_tb.expected_dollars == -3.0
    assert res_tb.min_score == 132

    # 1b. HeadlessBalatroClient.play() passes pre-play money to scorer so The Tooth does not double-deduct Bull
    from balatro_ai.sim.env import HeadlessBalatroClient

    client = HeadlessBalatroClient(seed="TOOTH_BULL_TEST")
    client.start_run(deck="b_red", stake=1, seed="TOOTH_BULL_TEST")
    client.select_blind()
    client._blind = BlindInfo(key="bl_tooth", name="The Tooth", chips_needed=1000, boss=True)
    client._money = 20
    client._jokers = [bull]
    client._hand = [
        make_card("Ace", "Spades"),
        make_card("Ace", "Hearts"),
        make_card("King", "Clubs"),
        make_card("2", "Diamonds"),
    ]
    for idx, c in enumerate(client._hand, start=1):
        c.index = idx
        c.sort_id = idx
    st_after = client.play([1, 2, 3])
    assert st_after.money == 17
    assert int(st_after.chips) == 132

    # 1c. The Ox resets live_money to 0 for Bootstraps; To Do List + Golden Ticket add before Bull/Bootstraps
    boot = JokerCard(key="j_bootstraps", name="Bootstraps", rarity=2, ability={"extra": {"dollars": 5, "mult": 2}})
    ox = BlindInfo(key="bl_ox", name="The Ox", boss=True)
    st_ox = make_state(jokers=[boot], blind=ox, money=15)
    st_ox.targets["most_played_poker_hand"] = "Pair"
    res_ox = score_hand(st_ox, [make_card("Ace", "Spades"), make_card("Ace", "Hearts")], [])
    assert res_ox.expected_dollars == -15.0
    assert res_ox.min_score == 64  # (10 + 22) * 2

    ticket = JokerCard(key="j_ticket", name="Golden Ticket", rarity=1, ability={"extra": 4})
    st_tk_bull = make_state(jokers=[ticket, bull], money=6)
    res_tk = score_hand(st_tk_bull, [make_card("King", "Spades", enhancement="m_gold")], [])
    # High Card (5c, 1m) + 10c (King); live_money = 6 + 4 = 10 -> Bull +20c -> 35 * 1 = 35
    assert res_tk.min_score == 35

    biz = JokerCard(key="j_business", name="Business Card", rarity=1, ability={"extra": 2})
    st_biz_bull = make_state(jokers=[biz, bull], money=10)
    res_biz = score_hand(st_biz_bull, [make_card("King", "Spades")], [])
    # 15 chips + Bull(10->20, EV 11->22, max 12->24) => min=35, exp=37, max=39
    assert res_biz.min_score == 35
    assert res_biz.expected_score == pytest.approx(37.0)
    assert res_biz.max_score == 39

    # 2. Midas Mask <-> Vampire bidirectional Stage-1 ordering
    midas = JokerCard(key="j_midas_mask", name="Midas Mask", rarity=2, ability={})
    vamp = JokerCard(key="j_vampire", name="Vampire", rarity=2, ability={"extra": 0.1, "x_mult": 1.0})
    # [Midas Mask, Vampire] on plain King -> Midas gilds King, Vampire strips it -> +0.1x, no Gold left for Ticket
    st_mv = make_state(jokers=[midas, vamp, ticket])
    res_mv = score_hand(st_mv, [make_card("King", "Spades")], [])
    assert res_mv.expected_dollars == 0.0
    assert res_mv.min_score == 16  # floor((5 + 10) * 1.1)

    # [Vampire, Midas Mask] on plain King -> Vampire gets 0, Midas gilds King -> Ticket triggers (+4$)
    st_vm = make_state(jokers=[vamp, midas, ticket])
    res_vm = score_hand(st_vm, [make_card("King", "Spades")], [])
    assert res_vm.expected_dollars == 4.0
    assert res_vm.min_score == 15

    # [Vampire, Midas Mask] on Bonus King -> Vampire strips Bonus (+0.1x, no +30c), Midas gilds King (+4$ Ticket)
    st_vm_bonus = make_state(jokers=[vamp, midas, ticket])
    res_vm_bonus = score_hand(st_vm_bonus, [make_card("King", "Spades", enhancement="m_bonus")], [])
    assert res_vm_bonus.expected_dollars == 4.0
    assert res_vm_bonus.min_score == 16

    # 3. Duplicate Wee Joker isolation + Blueprint, and Lucky Cat isolation + p_any union probability
    w1 = JokerCard(key="j_wee", name="Wee Joker", rarity=3, ability={"extra": {"chips": 0, "chip_mod": 8}})
    w2 = JokerCard(key="j_wee", name="Wee Joker", rarity=3, ability={"extra": {"chips": 100, "chip_mod": 8}})
    bp = JokerCard(key="j_blueprint", name="Blueprint", rarity=3, ability={})
    st_2wee = make_state(jokers=[w1, w2])
    # 5 + 2 + (0+8) + (100+8) = 123 (must NOT pool both +8 increments into both copies!)
    assert score_hand(st_2wee, [make_card("2", "Spades")], []).min_score == 123
    st_bp_wee = make_state(jokers=[bp, w1, w2])
    # Blueprint copies w1 (8c) + w1 (8c) + w2 (108c) + 7 base = 131
    assert score_hand(st_bp_wee, [make_card("2", "Spades")], []).min_score == 131

    lc1 = JokerCard(key="j_lucky_cat", name="Lucky Cat", rarity=2, ability={"extra": 0.25, "x_mult": 1.0})
    lc2 = JokerCard(key="j_lucky_cat", name="Lucky Cat", rarity=2, ability={"extra": 0.25, "x_mult": 1.0})
    st_1lc = make_state(jokers=[lc1])
    res_1lc = score_hand(st_1lc, [make_card("Ace", "Spades", enhancement="m_lucky")], [])
    p_any = 1.0 - (1.0 - 0.2) * (1.0 - 1.0 / 15.0)
    expected_1lc_score = 16.0 * 5.0 * (1.0 + 0.25 * p_any)
    assert res_1lc.expected_score == pytest.approx(expected_1lc_score)

    st_2lc = make_state(jokers=[lc1, lc2])
    res_2lc = score_hand(st_2lc, [make_card("Ace", "Spades", enhancement="m_lucky")], [])
    # max_score: each Lucky Cat hits 1.25x independently -> 16 * 21 * 1.25 * 1.25 = 525
    assert res_2lc.max_score == 525

    # 4. Raised Fist under The Hook uses hook_keep_prob in expected_score
    rf = JokerCard(key="j_raised_fist", name="Raised Fist", rarity=1, ability={})
    hook = BlindInfo(key="bl_hook", name="The Hook", boss=True)
    st_hook_rf = make_state(jokers=[rf], blind=hook)
    held_hook = [
        make_card("2", "Spades"),
        make_card("5", "Hearts"),
        make_card("8", "Clubs"),
        make_card("10", "Diamonds"),
    ]
    res_hook_rf = score_hand(st_hook_rf, [make_card("Ace", "Spades")], held_hook)
    assert res_hook_rf.min_score == 80  # keep [2, 10] -> +4m -> 16 * 5 = 80
    assert res_hook_rf.expected_score == pytest.approx(144.0)  # (3*4 + 2*10 + 1*16)/6 = +8m -> 16 * 9 = 144
    assert res_hook_rf.max_score == 272  # drop [2, 5] -> +16m -> 16 * 17 = 272

    # 5. Stencil ignores stale ability["x_mult"]
    stencil_stale = JokerCard(key="j_stencil", name="Joker Stencil", rarity=2, ability={"x_mult": 1.0})
    st_stencil = make_state(jokers=[stencil_stale])  # joker_slots=5 -> x5
    assert score_hand(st_stencil, [make_card("Ace", "Spades")], []).min_score == 80

    # 6. Flower Pot ignores debuff on non-Wild cards (is_suit bypass_debuff=true), but skips debuffed Wild Cards
    fp = JokerCard(key="j_flower_pot", name="Flower Pot", rarity=2, ability={"extra": 3})
    st_fp = make_state(jokers=[fp])
    res_fp = score_hand(
        st_fp,
        [
            make_card("Ace", "Hearts"),
            make_card("Ace", "Diamonds"),
            make_card("King", "Clubs"),
            make_card("King", "Spades", debuff=True),
        ],
        [],
    )
    # Two Pair (20c, 2m) + 22 (Aces) + 10 (King Clubs) = 52 Chips; debuffed non-Wild King still counts -> x3 -> 312
    assert res_fp.min_score == 312

    res_fp_wild_deb = score_hand(
        st_fp,
        [
            make_card("Ace", "Hearts"),
            make_card("Ace", "Diamonds"),
            make_card("King", "Clubs"),
            make_card("King", "Spades", enhancement="m_wild", debuff=True),
        ],
        [],
    )
    # Debuffed Wild Card is NOT counted -> 52 * 2 = 104
    assert res_fp_wild_deb.min_score == 104

    # 7. Deterministic expected_score equals floor(chips * mult) with fractional xMult
    sj = JokerCard(key="j_steel_joker", name="Steel Joker", rarity=2, ability={"extra": 0.2, "steel_tally": 1, "x_mult": 1.2})
    st_sj = make_state(jokers=[sj])
    res_sj = score_hand(st_sj, [make_card("7", "Spades")], [])
    # High Card Lv1 (5+7=12 chips, 1*1.2=1.2 mult) -> 12 * 1.2 = 14.4 -> floor = 14
    assert res_sj.min_score == 14
    assert res_sj.expected_score == 14.0

    # 8. Matador triggers +$8 into live_money for Bull to its right when boss blind triggers
    mat = JokerCard(key="j_matador", name="Matador", rarity=2, ability={"extra": 8})
    st_mat = make_state(jokers=[mat, bull], blind=BlindInfo(key="bl_flint", name="The Flint", boss=True), money=10)
    res_mat = score_hand(st_mat, [make_card("Ace", "Spades")], [])
    assert res_mat.expected_dollars == 8.0
    # The Flint halves High Card Lv1 (5c, 1m) -> round(2.5)->3c (wait math.floor(5*0.5+0.5)=3), max(1, round(0.5))=1m; Ace +11c; Bull (10+8)*2=36c -> (3+11+36)*1 = 50
    assert res_mat.min_score == 50


def test_audit_batch1a_scorer_and_suit_fixes() -> None:
    # 1. Oops! All 6s on HEADLESS state does NOT square probabilities_normal (2**k, not 4**k)
    oops = JokerCard(key="j_oops", name="Oops! All 6s", rarity=2)
    space = JokerCard(key="j_space", name="Space Joker", rarity=2, ability={"extra": 4})
    st_hl = make_state(jokers=[oops, space])
    st_hl.profile_name = "HEADLESS"
    st_hl.probabilities_normal = 2.0
    st_hl.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1)
    # 2x Oops -> p = 2/4 = 0.5 (not 4/4 = 1.0!): expected < max
    res_hl = score_hand(st_hl, [make_card("Ace", "Spades"), make_card("Ace", "Hearts")], [])
    assert res_hl.min_score < res_hl.expected_score < res_hl.max_score

    # 2. The Hook + Blackboard enforces min <= expected <= max; max_score drops 2 Steel cards
    bb = JokerCard(key="j_blackboard", name="Blackboard", rarity=2, ability={"extra": 3})
    st_bb = make_state(jokers=[bb], blind=BlindInfo(key="bl_hook", name="The Hook", boss=True))
    held_bb = [
        make_card("2", "Hearts"),
        make_card("3", "Spades"),
        make_card("4", "Clubs"),
        make_card("5", "Spades"),
    ]
    res_bb = score_hand(st_bb, [make_card("Ace", "Spades")], held_bb)
    assert res_bb.min_score == 16  # High Card Ace = 16 * 1
    assert res_bb.expected_score == pytest.approx(32.0)  # p=0.5 * 3x + 0.5 * 1x = 2.0x -> 32
    assert res_bb.max_score == 48

    st_steel = make_state(jokers=[], blind=BlindInfo(key="bl_hook", name="The Hook", boss=True))
    held_st = [make_card(r, "Spades", enhancement="m_steel") for r in ("2", "3", "4", "5")]
    res_st = score_hand(st_steel, [make_card("Ace", "Spades")], held_st)
    # At most 2 Steel cards survive Hook discard -> floor(16 * 1.5^2) = 36 (not 16 * 1.5^4 = 81!)
    assert res_st.max_score == 36

    # 3. Seeing Double two-pass: [Wild, Club] triggers x2
    sd = JokerCard(key="j_seeing_double", name="Seeing Double", rarity=2, ability={"extra": 2})
    res_sd = score_hand(
        make_state(jokers=[sd]),
        [make_card("Ace", "Hearts", enhancement="m_wild"), make_card("Ace", "Clubs")],
        [],
    )
    # Pair Lv1 (10+22) * (2 * 2) = 128
    assert res_sd.min_score == 128

    # 4. Baseball Card still procs on debuffed Uncommon Joker
    base = JokerCard(key="j_baseball", name="Baseball Card", rarity=3, ability={"extra": 1.5})
    deb_unc = JokerCard(key="j_oops", name="Oops! All 6s", rarity=2, debuff=True)
    res_base = score_hand(make_state(jokers=[base, deb_unc]), [make_card("Ace", "Spades")], [])
    assert res_base.min_score == 24  # 16 * 1.5 = 24

    # 5. Debuffed Wild Card loses wild suit in Flush detection (default flush_calc=True)
    #    but stays wild for Boss suit-debuff checks (ignore_debuff=True, flush_calc=False)
    c_deb_wild = make_card("King", "Hearts", enhancement="m_wild", debuff=True)
    assert c_deb_wild.is_suit("Spades", ignore_debuff=True) is False
    assert c_deb_wild.is_suit("Spades", ignore_debuff=True, flush_calc=False) is True
    assert c_deb_wild.is_suit("Hearts", ignore_debuff=True) is True


def test_card_editions_enhancements_and_brainstorm() -> None:
    """Verify Foil/Holo/Polychrome/Bonus/Mult/Glass cards and Brainstorm chaining/self-silence."""
    # Foil (+50c), Holo (+10m), Polychrome (*1.5m), Bonus (+30c), Mult (+4m), Glass (*2m)
    # High Card Ace(11) Foil: (5 + 11 + 50) * 1 = 66
    assert score_hand(make_state(), [make_card("Ace", "Spades", edition="foil")], []).min_score == 66
    # High Card Ace(11) Holo: (5 + 11) * (1 + 10) = 176
    assert score_hand(make_state(), [make_card("Ace", "Spades", edition="holo")], []).min_score == 176
    # High Card Ace(11) Glass + Polychrome: 16 * (1 * 2.0 * 1.5) = 48, glass_count = 1
    res_gp = score_hand(make_state(), [make_card("Ace", "Spades", enhancement="m_glass", edition="polychrome")], [])
    assert res_gp.min_score == 48
    assert res_gp.glass_count == 1
    # Bonus (+30c) + Mult (+4m) Pair of Aces: (10 + 22 + 30) * (2 + 4) = 62 * 6 = 372
    res_bm = score_hand(
        make_state(),
        [make_card("Ace", "Spades", enhancement="m_bonus"), make_card("Ace", "Hearts", enhancement="m_mult")],
        [],
    )
    assert res_bm.min_score == 372

    # Brainstorm copies leftmost joker (Cavendish 3x -> 3x * 3x = 9x)
    cav = JokerCard(key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}})
    bs = JokerCard(key="j_brainstorm", name="Brainstorm", rarity=3)
    bp = JokerCard(key="j_blueprint", name="Blueprint", rarity=3)
    # [Cavendish, Brainstorm]: 16 * 9 = 144
    assert score_hand(make_state(jokers=[cav, bs]), [make_card("Ace", "Spades")], []).min_score == 144
    # [Blueprint, Cavendish, Brainstorm]: Blueprint->Cavendish(3x), Cavendish(3x), Brainstorm->Blueprint->Cavendish(3x) = 27x -> 432
    assert score_hand(make_state(jokers=[bp, cav, bs]), [make_card("Ace", "Spades")], []).min_score == 432
    # [Brainstorm, Cavendish]: Brainstorm at index 0 forms self-cycle -> None -> only Cavendish(3x) -> 48
    assert score_hand(make_state(jokers=[bs, cav]), [make_card("Ace", "Spades")], []).min_score == 48


def test_dna_stage1_blackboard_hologram_and_triggers() -> None:
    """Verify j_dna Stage-1 cloning into held, Hologram +0.25x, Blackboard interaction, and Steel/Red Seal copy triggers."""
    dna = JokerCard(key="j_dna", name="DNA", rarity=3)
    holo = JokerCard(key="j_hologram", name="Hologram", rarity=2, ability={"x_mult": 1.0, "extra": 0.25})
    bb = JokerCard(key="j_blackboard", name="Blackboard", rarity=2, ability={"extra": 3})

    # 1. hands_played == 0, len(played) == 1: DNA clones Ace of Hearts -> Hologram gains +0.25x, Hearts copy blocks Blackboard!
    st_heart = make_state(jokers=[dna, holo, bb])
    st_heart.hands_played = 0
    res_h = score_hand(st_heart, [make_card("Ace", "Hearts")], [make_card("2", "Spades")])
    # High Card Ace: 16 * 1.25 = 20 (Blackboard blocked by cloned Heart!)
    assert res_h.min_score == 20
    assert res_h.before_xmult_gain == pytest.approx(0.25)

    # 2. Cloning Ace of Spades keeps Blackboard active (3x) AND Hologram gains +0.25x -> 1.25 * 3 = 3.75x -> floor(16 * 3.75) = 60
    res_s = score_hand(st_heart, [make_card("Ace", "Spades")], [make_card("2", "Clubs")])
    assert res_s.min_score == 60
    assert res_s.before_xmult_gain == pytest.approx(0.25)

    # 3. Cloning Steel + Red Seal King plays King twice (5+10+10=25c) and triggers held Steel twice (1.5^2=2.25x) -> floor(25 * 2.25) = 56
    st_steel = make_state(jokers=[dna])
    st_steel.hands_played = 0
    res_st = score_hand(st_steel, [make_card("King", "Spades", enhancement="m_steel", seal="Red")], [])
    assert res_st.min_score == 56

    # 4. hands_played > 0 or len(played) > 1: DNA does NOT trigger
    st_later = make_state(jokers=[dna, holo])
    st_later.hands_played = 1
    res_later = score_hand(st_later, [make_card("Ace", "Spades")], [])
    assert res_later.min_score == 16
    assert res_later.before_xmult_gain == 0.0

    st_pair = make_state(jokers=[dna, holo])
    st_pair.hands_played = 0
    res_pair = score_hand(st_pair, [make_card("Ace", "Spades"), make_card("Ace", "Hearts")], [])
    assert res_pair.before_xmult_gain == 0.0


def test_seeing_double_smeared_and_amber_acorn_oops() -> None:
    """Verify 4-bucket Seeing Double + Smeared Joker and Amber Acorn + Oops! non-doubling."""
    sd = JokerCard(key="j_seeing_double", name="Seeing Double", rarity=2, ability={"extra": 2})
    smear = JokerCard(key="j_smeared", name="Smeared Joker", rarity=2)

    # [Spade, Club] with Smeared: mutually exclusive buckets assign Spade + Club -> 2x triggers!
    # Pair of 2s: (10 + 4) * (2 * 2) = 56
    res_sc = score_hand(
        make_state(jokers=[sd, smear]),
        [make_card("2", "Spades"), make_card("2", "Clubs")],
        [],
    )
    assert res_sc.min_score == 56

    # Single Club with Smeared must NOT satisfy both Club and other suit -> 1x (5+11)*1 = 16
    res_1c = score_hand(make_state(jokers=[sd, smear]), [make_card("Ace", "Clubs")], [])
    assert res_1c.min_score == 16

    # Debuffed Club (e.g. Verdant Leaf or The Club) must NOT trigger Seeing Double 2x -> Pair 2s: (10 + 2) * 2 = 24
    deb_c = make_card("2", "Clubs")
    deb_c.debuff = True
    res_deb_sd = score_hand(make_state(jokers=[sd]), [make_card("2", "Spades"), deb_c], [])
    assert res_deb_sd.min_score == 24

    # Two Wild cards with Seeing Double -> 2x triggers! Pair 2s: 14 * 4 = 56
    res_ww = score_hand(
        make_state(jokers=[sd]),
        [make_card("2", "Hearts", enhancement="m_wild"), make_card("2", "Diamonds", enhancement="m_wild")],
        [],
    )
    assert res_ww.min_score == 56

    # Amber Acorn + Oops!: state.jokers has hidden=True, inferred jokers has unhidden Oops! + Space Joker.
    # state.probabilities_normal=2.0 already reflects Oops!, so p=2/4=0.5 (not 4/4=1.0!).
    oops = JokerCard(key="j_oops", name="Oops! All 6s", rarity=2)
    space = JokerCard(key="j_space", name="Space Joker", rarity=2, ability={"extra": 4})
    st_acorn = make_state(
        jokers=[JokerCard(key="", hidden=True), JokerCard(key="", hidden=True)],
    )
    st_acorn.raw = {"live": True}
    st_acorn.probabilities_normal = 2.0
    res_ac = score_hand(st_acorn, [make_card("Ace", "Spades")], [], [oops, space])
    assert res_ac.min_score < res_ac.expected_score < res_ac.max_score


def test_boss_blinds_mark_eye_mouth_hook_arm_plant() -> None:
    """Verify The Mark has_rng, The Eye, The Mouth, The Hook+Raised Fist, The Arm, and The Plant."""
    # 1. The Mark has_rng with Triboulet / Baron / Shoot the Moon / Raised Fist on hidden cards
    st_mark = make_state(blind=BlindInfo(key="bl_mark", name="The Mark", chips_needed=1000, boss=True))
    st_mark.jokers = [JokerCard(key="j_triboulet", name="Triboulet", rarity=4, ability={"extra": 2})]
    hid_play = PlayingCard(index=1, rank="Ace", rank_id=14, suit="Spades", base_chips=11, hidden=True)
    res_mt = score_hand(st_mark, [hid_play], [])
    assert res_mt.min_score < res_mt.expected_score < res_mt.max_score

    hid_held = PlayingCard(index=2, rank="2", rank_id=2, suit="Clubs", base_chips=2, hidden=True)
    for jk in (
        JokerCard(key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5}),
        JokerCard(key="j_shoot_the_moon", name="Shoot the Moon", rarity=1, ability={"extra": 13}),
    ):
        st_mark.jokers = [jk]
        res_mh = score_hand(st_mark, [make_card("Ace", "Spades")], [hid_held])
        assert res_mh.min_score < res_mh.expected_score < res_mh.max_score

    # Raised Fist with hidden held card on The House/Fish has min < expected < max (2..11 base_chips); on The Mark all hidden are J/Q/K (10)
    st_house = make_state(
        jokers=[JokerCard(key="j_raised_fist", name="Raised Fist", rarity=1)],
        blind=BlindInfo(key="bl_house", name="The House", chips_needed=1000, boss=True),
    )
    res_rf_h = score_hand(st_house, [make_card("Ace", "Spades")], [hid_held])
    assert res_rf_h.min_score < res_rf_h.expected_score < res_rf_h.max_score

    # 2. The Eye debuffs repeat hand types in same round
    st_eye = make_state(blind=BlindInfo(key="bl_eye", name="The Eye", chips_needed=1000, boss=True))
    st_eye.hands["Pair"].played_this_round = 1
    res_eye_rep = score_hand(st_eye, [make_card("Ace", "Spades"), make_card("Ace", "Hearts")], [])
    assert res_eye_rep.debuffed_hand is True and res_eye_rep.min_score == 0
    res_eye_new = score_hand(st_eye, [make_card("Ace", "Spades")], [])
    assert res_eye_new.debuffed_hand is False and res_eye_new.min_score == 16

    # 3. The Mouth locks to only_hand
    st_mouth = make_state(blind=BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=1000, boss=True, only_hand="Pair"))
    res_m_bad = score_hand(st_mouth, [make_card("Ace", "Spades")], [])
    assert res_m_bad.debuffed_hand is True and res_m_bad.min_score == 0
    res_m_ok = score_hand(st_mouth, [make_card("Ace", "Spades"), make_card("Ace", "Hearts")], [])
    assert res_m_ok.debuffed_hand is False and res_m_ok.min_score == 64

    # 4. The Hook + Raised Fist with 3 held cards [2, 5, King]: max drops [2, 5] -> King(10) gives +20 mult -> 16*21=336
    st_hrf = make_state(
        jokers=[JokerCard(key="j_raised_fist", name="Raised Fist", rarity=1)],
        blind=BlindInfo(key="bl_hook", name="The Hook", boss=True),
    )
    res_hrf = score_hand(
        st_hrf,
        [make_card("Ace", "Spades")],
        [make_card("2", "Spades"), make_card("5", "Hearts"), make_card("King", "Diamonds")],
    )
    assert res_hrf.min_score == 80   # keep 2 -> +4m -> 16 * 5 = 80
    assert res_hrf.max_score == 336  # drop [2, 5], keep King(10) -> +20m -> 16 * 21 = 336
    assert res_hrf.min_score <= res_hrf.expected_score <= res_hrf.max_score

    # 5. The Arm lowers Pair Lv3 (40c, 4m) -> Lv2 (25c, 3m) before scoring: (25 + 22) * 3 = 141
    st_arm = make_state(blind=BlindInfo(key="bl_arm", name="The Arm", chips_needed=1000, boss=True))
    st_arm.hands["Pair"] = HandInfo("Pair", True, 3, 40, 4, 15, 1)
    res_arm = score_hand(st_arm, [make_card("Ace", "Spades"), make_card("Ace", "Hearts")], [])
    assert res_arm.min_score == 141

    # 6. The Plant with debuffed face cards triggers Matador (+$8) and scores only base hand chips/mult
    st_plant = make_state(
        jokers=[JokerCard(key="j_matador", name="Matador", rarity=2, ability={"extra": 8})],
        blind=BlindInfo(key="bl_plant", name="The Plant", chips_needed=1000, boss=True),
    )
    res_plant = score_hand(
        st_plant,
        [make_card("King", "Spades", debuff=True), make_card("King", "Hearts", debuff=True)],
        [],
    )
    assert res_plant.min_score == 20  # Pair Lv1: 10 * 2 (Kings debuffed)
    assert res_plant.expected_dollars == 8.0


def test_missing_jokers_comprehensive() -> None:
    """Cover j_selzer, j_dusk, j_caino, j_yorick, j_hologram, j_constellation, j_obelisk, and other core jokers."""
    ace = make_card("Ace", "Spades")

    # j_selzer (extra > 0 retriggers; extra == 0 does not)
    assert score_hand(make_state(jokers=[JokerCard(key="j_selzer", ability={"extra": 5})]), [ace], []).min_score == 27
    assert score_hand(make_state(jokers=[JokerCard(key="j_selzer", ability={"extra": 0})]), [ace], []).min_score == 16

    # j_dusk (hands_left <= 1 retriggers; hands_left == 2 does not)
    dusk = JokerCard(key="j_dusk", ability={"extra": 1})
    assert score_hand(make_state(jokers=[dusk], hands_left=1), [ace], []).min_score == 27
    assert score_hand(make_state(jokers=[dusk], hands_left=2), [ace], []).min_score == 16

    # j_caino, j_yorick, j_hologram, j_constellation
    assert score_hand(make_state(jokers=[JokerCard(key="j_caino", ability={"caino_xmult": 3.0})]), [ace], []).min_score == 48
    assert score_hand(make_state(jokers=[JokerCard(key="j_yorick", ability={"x_mult": 5.0})]), [ace], []).min_score == 80
    assert score_hand(make_state(jokers=[JokerCard(key="j_hologram", ability={"x_mult": 2.25, "extra": 0.25})]), [ace], []).min_score == 36
    assert score_hand(make_state(jokers=[JokerCard(key="j_constellation", ability={"x_mult": 1.8, "extra": 0.1})]), [ace], []).min_score == 28

    # j_obelisk: playing non-most-played hand increments +0.2x; playing most-played resets to 1.0x
    ob = JokerCard(key="j_obelisk", ability={"x_mult": 1.4, "extra": 0.2})
    st_ob = make_state(jokers=[ob])
    st_ob.hands["Pair"].played = 5
    st_ob.hands["High Card"].played = 2
    res_ob_keep = score_hand(st_ob, [ace], [])
    assert res_ob_keep.resets_obelisk is False
    assert res_ob_keep.before_xmult_gain == pytest.approx(0.2)
    assert res_ob_keep.min_score == 25  # floor(16 * 1.6) = 25

    res_ob_rst = score_hand(st_ob, [ace, make_card("Ace", "Hearts")], [])
    assert res_ob_rst.resets_obelisk is True
    assert res_ob_rst.min_score == 64  # (10 + 22) * 2 * 1.0 = 64

    # j_card_sharp, j_acrobat, j_mystic_summit, j_banner, j_stuntman
    st_cs = make_state(jokers=[JokerCard(key="j_card_sharp", ability={"extra": {"Xmult": 3}})])
    assert score_hand(st_cs, [ace], []).min_score == 16
    st_cs.hands["High Card"].played_this_round = 1
    assert score_hand(st_cs, [ace], []).min_score == 48

    acro = JokerCard(key="j_acrobat", ability={"extra": 3})
    assert score_hand(make_state(jokers=[acro], hands_left=2), [ace], []).min_score == 16
    assert score_hand(make_state(jokers=[acro], hands_left=1), [ace], []).min_score == 48

    ms = JokerCard(key="j_mystic_summit", ability={"extra": {"mult": 15, "d_remaining": 0}})
    assert score_hand(make_state(jokers=[ms], discards_left=1), [ace], []).min_score == 16
    assert score_hand(make_state(jokers=[ms], discards_left=0), [ace], []).min_score == 256  # 16 * (1+15)

    assert score_hand(make_state(jokers=[JokerCard(key="j_banner", ability={"extra": 30})], discards_left=2), [ace], []).min_score == 76
    assert score_hand(make_state(jokers=[JokerCard(key="j_stuntman", ability={"extra": {"chip_mod": 250}})]), [ace], []).min_score == 266

    # j_erosion, j_stone, j_drivers_license, v_observatory, b_plasma
    st_er = make_state(jokers=[JokerCard(key="j_erosion", ability={"extra": 4})])
    st_er.starting_deck_size = 52
    st_er.full_deck = [make_card("2", "Spades") for _ in range(48)]
    assert score_hand(st_er, [ace], []).min_score == 272  # 16 * (1 + 4*4)

    assert score_hand(make_state(jokers=[JokerCard(key="j_stone", ability={"extra": 25, "stone_tally": 3})]), [ace], []).min_score == 91
    assert score_hand(make_state(jokers=[JokerCard(key="j_drivers_license", ability={"extra": 3, "driver_tally": 16})]), [ace], []).min_score == 48
    assert score_hand(make_state(jokers=[JokerCard(key="j_drivers_license", ability={"extra": 3, "driver_tally": 15})]), [ace], []).min_score == 16

    from balatro_ai.engine.cards import ConsumableCard
    st_obs = make_state()
    st_obs.vouchers = ["v_observatory"]
    st_obs.consumables = [ConsumableCard(key="c_pluto", set="Planet", name="Pluto")]
    assert score_hand(st_obs, [ace], []).min_score == 24  # floor(16 * 1.5)

    st_plasma = make_state(deck="b_plasma")
    # High Card Ace: 16c, 1m -> avg = 8.5 -> 8.5 * 8.5 = 72.25 -> floor 72
    assert score_hand(st_plasma, [ace], []).min_score == 72


def test_hook_raised_fist_hidden_held_and_dna_stone() -> None:
    """Gate 2 regression: The Hook + Raised Fist with hidden held card & DNA + Stone card."""
    rf = JokerCard(key="j_raised_fist", name="Raised Fist", rarity=1)
    hook = BlindInfo(key="bl_hook", name="The Hook", boss=True)

    # 1. bl_hook, j_raised_fist, played=[10S], held=[3C, 4H(hidden=True), KD]
    hid_4h = PlayingCard(index=2, sort_id=2, rank="4", rank_id=4, suit="Hearts", base_chips=4, hidden=True)
    held_mix = [make_card("3", "Clubs"), hid_4h, make_card("King", "Diamonds")]
    st_hook = make_state(jokers=[rf], blind=hook)
    res_1 = score_hand(st_hook, [make_card("10", "Spades")], held_mix)
    assert res_1.min_score > 0
    assert res_1.min_score <= res_1.expected_score <= res_1.max_score

    # 2. Same setup with j_dna + played=[2C(m_stone)] on hands_played == 0
    dna = JokerCard(key="j_dna", name="DNA", rarity=3)
    st_dna = make_state(jokers=[dna, rf], blind=hook)
    st_dna.hands_played = 0
    res_2 = score_hand(st_dna, [make_card("2", "Clubs", enhancement="m_stone")], held_mix)
    assert res_2.min_score > 0
    assert res_2.min_score <= res_2.expected_score <= res_2.max_score




