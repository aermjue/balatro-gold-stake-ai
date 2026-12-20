"""TDD tests for V2 Task 5: solver_v2.transitions (pure virtual transitions & stratified samplers)."""
from __future__ import annotations

import ast
import copy
import math
import time
from pathlib import Path
from typing import Set

import pytest

from balatro_ai.engine.cards import (
    BlindInfo,
    ConsumableCard,
    GameState,
    HandInfo,
    JokerCard,
    PlayingCard,
    ShopItem,
)
from balatro_ai.sim.catalog import JOKERS
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS: Set[str] = {
    "balatro_ai.train",
    "balatro_ai.solver",
}


def _imported_modules(py_path: Path) -> Set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_transitions_zero_legacy_imports() -> None:
    """AST-check transitions.py has zero imports from balatro_ai.train or V1 solver modules."""
    fpath = _REPO_ROOT / "balatro_ai/solver_v2/transitions.py"
    assert fpath.exists(), f"Missing module {fpath}"
    mods = _imported_modules(fpath)
    for mod in mods:
        for bad in _FORBIDDEN_IMPORTS:
            assert mod != bad and not mod.startswith(bad + "."), (
                f"Forbidden import {mod!r} found in solver_v2/transitions.py"
            )


def _snapshot_state(st: GameState) -> tuple:
    return (
        st.money,
        st.bankrupt_at,
        st.joker_slots,
        st.consumable_slots,
        st.hand_size,
        st.skips,
        st.tarots_used,
        st.last_tarot_planet,
        st.boss_rerolled,
        copy.deepcopy(st.jokers),
        copy.deepcopy(st.consumables),
        copy.deepcopy(st.hands),
        copy.deepcopy(st.full_deck),
        copy.deepcopy(st.hand),
        copy.deepcopy(st.vouchers),
        copy.deepcopy(st.tags),
        copy.deepcopy(st.shop_jokers),
        copy.deepcopy(st.shop_vouchers),
        copy.deepcopy(st.blind_choices),
        copy.deepcopy(st.blind),
    )


def test_transitions_do_not_mutate_input_state() -> None:
    """All transitions must be strictly side-effect-free on input GameState and nested objects."""
    from balatro_ai.solver_v2.transitions import (
        apply_boss_reroll,
        apply_buy_and_use_consumable,
        apply_buy_joker,
        apply_buy_playing_card,
        apply_buy_voucher,
        apply_hold_consumable,
        apply_pack_card,
        apply_pack_skip,
        apply_sell_consumable,
        apply_sell_joker,
        apply_skip_blind,
        apply_use_held_consumable,
    )

    st = base_state(deck="b_yellow", ante=2, money=50, stake=8, state_name="SHOP")
    st.jokers = [
        make_joker("j_campfire", index=1, sort_id=11),
        make_joker("j_swashbuckler", index=2, sort_id=12, ability={"mult": 2}),
        make_joker("j_stencil", index=3, sort_id=13),
        make_joker("j_hologram", index=4, sort_id=14),
    ]
    st.consumables = [
        ConsumableCard(index=1, sort_id=21, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=22, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2, can_use=True),
    ]
    st.hand = [
        make_card("2", "Clubs", index=1, sort_id=st.full_deck[0].sort_id),
        make_card("King", "Spades", index=2, sort_id=st.full_deck[11].sort_id, enhancement="m_steel", seal="Blue"),
        make_card("5", "Hearts", index=3, sort_id=st.full_deck[16].sort_id),
    ]
    st.vouchers = ["v_directors_cut"]
    st.tags = ["tag_double"]
    j_item = ShopItem(index=1, sort_id=101, key="j_juggler", set="Joker", name="Juggler", cost=4, rarity=1)
    p_item = ShopItem(index=2, sort_id=102, key="c_pluto", set="Planet", name="Pluto", cost=3)
    t_item = ShopItem(index=3, sort_id=103, key="c_hermit", set="Tarot", name="The Hermit", cost=3)
    pc_item = ShopItem(
        index=4, sort_id=104, key="m_lucky", set="Enhanced", name="Ace of Spades", cost=4,
        card=make_card("Ace", "Spades", index=0, sort_id=501, enhancement="m_lucky"),
    )
    v_item = ShopItem(index=1, sort_id=201, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)
    st.shop_jokers = [j_item, p_item, t_item, pc_item]
    st.shop_vouchers = [v_item]
    st.pack_cards = [{"index": 1, "key": "c_jupiter", "set": "Planet", "name": "Jupiter", "can_select": True}]
    st.pack_choices_left = 1

    before = _snapshot_state(st)

    assert apply_buy_joker(st, j_item) is not None
    assert apply_buy_joker(st, j_item, sell_victim_idx=1) is not None
    assert apply_sell_joker(st, 1) is not None
    assert apply_buy_and_use_consumable(st, p_item) is not None
    assert apply_buy_and_use_consumable(st, t_item) is not None
    st_room = copy.copy(st)
    st_room.consumable_slots = 4
    assert apply_hold_consumable(st_room, t_item) is not None
    assert apply_use_held_consumable(st, 0) is not None
    assert apply_use_held_consumable(st, 1, targets=[1, 2]) is not None
    assert apply_sell_consumable(st, 0) is not None
    assert apply_buy_voucher(st, v_item) is not None
    assert apply_buy_playing_card(st, pc_item) is not None
    nxt_p, _ = apply_pack_card(st, st.pack_cards[0])
    assert nxt_p is not None
    assert apply_pack_skip(st) is not None
    assert apply_skip_blind(st, "Small", "tag_economy") is not None
    assert apply_boss_reroll(st, "bl_hook") is not None

    assert _snapshot_state(st) == before


def test_review_focus_eternal_negative_credit_card_rental_legality() -> None:
    """Pinned Review Focus #2: Eternal, Negative, Credit Card, and $1 Rental legality."""
    from balatro_ai.solver_v2.transitions import (
        apply_buy_joker,
        apply_sell_joker,
        is_legal_payment,
        item_to_joker_card,
    )

    # 1. Eternal jokers are strictly unsellable & cannot be swap victims
    st = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    st.joker_slots = 2
    st.jokers = [
        make_joker("j_joker", index=1, sort_id=1, eternal=True),
        make_joker("j_greedy_joker", index=2, sort_id=2, eternal=True),
    ]
    assert apply_sell_joker(st, 0) is None
    normal_item = ShopItem(index=1, sort_id=99, key="j_abstract", set="Joker", name="Abstract Joker", cost=4, rarity=1)
    assert apply_buy_joker(st, normal_item) is None  # full slots
    assert apply_buy_joker(st, normal_item, sell_victim_idx=0) is None  # Eternal victim illegal

    # 2. Buying Negative shop joker ALLOWED when len(jokers) == joker_slots & all Eternal
    neg_item = ShopItem(
        index=2, sort_id=100, key="j_stencil", set="Joker", name="Joker Stencil",
        cost=13, edition="negative", rarity=2,
    )
    bought_neg = apply_buy_joker(st, neg_item)
    assert bought_neg is not None
    assert len(bought_neg.jokers) == 3
    assert bought_neg.joker_slots == 3
    assert bought_neg.jokers[2].edition == "negative"
    assert bought_neg.money == 7

    # 3. Credit Card negative balance legality
    st_cc = base_state(ante=2, money=-10, stake=8, state_name="SHOP")
    st_cc.bankrupt_at = -20
    st_cc.jokers = [make_joker("j_credit_card", index=1, sort_id=10)]
    assert is_legal_payment(st_cc, 6) is True
    assert is_legal_payment(st_cc, 10) is True
    assert is_legal_payment(st_cc, 11) is False

    six_item = ShopItem(index=1, sort_id=101, key="j_trousers", set="Joker", name="Spare Trousers", cost=6, rarity=2)
    st_cc_ok = apply_buy_joker(st_cc, six_item)
    assert st_cc_ok is not None
    assert st_cc_ok.money == -16
    assert is_legal_payment(st_cc_ok, 6) is False
    too_exp = ShopItem(index=2, sort_id=102, key="j_campfire", set="Joker", name="Campfire", cost=6, rarity=3)
    assert apply_buy_joker(st_cc_ok, too_exp) is None  # -16 - 6 = -22 < -20

    # Selling Credit Card removes the -$20 debt buffer
    st_cc_sold = apply_sell_joker(st_cc, 0)
    assert st_cc_sold is not None
    assert st_cc_sold.bankrupt_at == 0
    assert apply_buy_joker(st_cc, six_item, sell_victim_idx=0) is None

    # 4. $1 Rental buy + immediate sell scales Campfire +0.25x
    st_rent = base_state(ante=3, money=5, stake=8, state_name="SHOP")
    st_rent.jokers = [make_joker("j_campfire", index=1, sort_id=20)]
    rental_item = ShopItem(
        index=1, sort_id=103, key="j_joker", set="Joker", name="Joker",
        cost=1, rarity=1, rental=True, perishable=True, perish_tally=None,
    )
    jc = item_to_joker_card(rental_item)
    assert jc is not None
    assert jc.sell_cost == 1
    assert jc.perish_tally == 5
    assert jc.can_sell is True

    st_after_buy = apply_buy_joker(st_rent, rental_item)
    assert st_after_buy is not None
    assert st_after_buy.money == 4
    assert len(st_after_buy.jokers) == 2

    st_after_sell = apply_sell_joker(st_after_buy, 1)
    assert st_after_sell is not None
    assert st_after_sell.money == 5
    assert len(st_after_sell.jokers) == 1
    assert math.isclose(st_after_sell.jokers[0].ability["x_mult"], 1.25, abs_tol=1e-6)


def test_synergy_triggers_hologram_constellation_campfire_red_card_glass() -> None:
    """Verify exact scaling triggers across Hologram, Constellation, Campfire, Red Card, Glass, Canio, Fortune Teller."""
    from balatro_ai.solver_v2.transitions import (
        apply_buy_and_use_consumable,
        apply_buy_playing_card,
        apply_pack_card,
        apply_pack_skip,
        apply_sell_consumable,
        apply_use_held_consumable,
    )

    st = base_state(ante=4, money=30, stake=3, state_name="SHOP")
    st.jokers = [
        make_joker("j_hologram", index=1, sort_id=1),
        make_joker("j_constellation", index=2, sort_id=2),
        make_joker("j_campfire", index=3, sort_id=3),
        make_joker("j_red_card", index=4, sort_id=4),
        make_joker("j_glass", index=5, sort_id=5),
    ]
    st.joker_slots = 7
    st.jokers.append(make_joker("j_caino", index=6, sort_id=6))
    st.jokers.append(make_joker("j_fortune_teller", index=7, sort_id=7))

    # Hologram +0.25x from buying PlayingCard and picking Standard Pack card
    pc_item = ShopItem(
        index=1, sort_id=101, key="c_base", set="Default", name="Ace of Hearts", cost=4,
        card=make_card("Ace", "Hearts", index=0, sort_id=501),
    )
    st1 = apply_buy_playing_card(st, pc_item)
    assert st1 is not None
    assert math.isclose(st1.jokers[0].ability["x_mult"], 1.25, abs_tol=1e-6)
    assert len(st1.full_deck) == len(st.full_deck) + 1

    std_pack_card = {
        "index": 1, "sort_id": 601, "set": "Enhanced", "rank": "King", "rank_id": 13,
        "suit": "Spades", "base_chips": 10, "enhancement": "m_steel", "can_select": True,
    }
    st2, _ = apply_pack_card(st1, std_pack_card)
    assert st2 is not None
    assert math.isclose(st2.jokers[0].ability["x_mult"], 1.50, abs_tol=1e-6)

    # Constellation +0.1x + Hand Level +1 + last_tarot_planet
    planet_item = ShopItem(index=2, sort_id=102, key="c_mercury", set="Planet", name="Mercury", cost=3)
    st3 = apply_buy_and_use_consumable(st2, planet_item)
    assert st3 is not None
    assert math.isclose(st3.jokers[1].ability["x_mult"], 1.1, abs_tol=1e-6)
    assert st3.hands["Pair"].level == 2
    assert st3.last_tarot_planet == "c_mercury"

    # Campfire +0.25x on selling consumable
    st3.consumables = [
        ConsumableCard(index=1, sort_id=201, key="c_pluto", set="Planet", name="Pluto", cost=3, sell_cost=1),
        ConsumableCard(index=2, sort_id=202, key="c_hanged_man", set="Tarot", name="The Hanged Man", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=2, can_use=True),
    ]
    st4 = apply_sell_consumable(st3, 0)
    assert st4 is not None
    assert math.isclose(st4.jokers[2].ability["x_mult"], 1.25, abs_tol=1e-6)

    # Red Card +3 Mult on pack skip
    st5 = apply_pack_skip(st4)
    assert math.isclose(st5.jokers[3].ability["mult"], 3.0, abs_tol=1e-6)

    # Hanged Man on Glass + Face destroys card, scales Glass Joker +0.75x, Canio +1.0x, Fortune Teller +1
    glass_queen = make_card("Queen", "Hearts", index=1, sort_id=st5.full_deck[10].sort_id, enhancement="m_glass")
    st5.hand = [glass_queen, make_card("2", "Clubs", index=2, sort_id=st5.full_deck[0].sort_id)]
    st6 = apply_use_held_consumable(st5, 0, targets=[1])  # c_hanged_man is now index 0
    assert st6 is not None
    assert math.isclose(st6.jokers[4].ability["x_mult"], 1.75, abs_tol=1e-6)
    assert math.isclose(st6.jokers[5].ability["caino_xmult"], 2.0, abs_tol=1e-6)
    assert st6.tarots_used == 1
    assert math.isclose(st6.jokers[6].ability["mult"], 1.0, abs_tol=1e-6)
    assert st6.last_tarot_planet == "c_hanged_man"


def test_booster_and_shop_samplers_stake_stickers_and_weights() -> None:
    """Verify deterministic samplers, weight=1.0, Stake 3 vs Stake 8 stickers, Telescope, Overstock, Clearance Sale."""
    from balatro_ai.solver_v2.transitions import (
        apply_buy_voucher,
        sample_booster_outcomes,
        sample_shop_refreshes,
    )

    # Stake 3 vs Stake 8 sticker rates
    st3 = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="SHOP")
    st8 = base_state(deck="b_yellow", ante=3, money=25, stake=8, state_name="SHOP")
    buffoon_mega = ShopItem(index=1, sort_id=301, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4)

    out3_a = sample_booster_outcomes(st3, buffoon_mega, n_draws=16)
    out3_b = sample_booster_outcomes(st3, buffoon_mega, n_draws=16)
    assert out3_a == out3_b  # deterministic
    assert math.isclose(sum(w for w, _ in out3_a), 1.0, abs_tol=1e-9)
    jokers_s3 = [c for _, cards in out3_a for c in cards]
    assert len(jokers_s3) == 16 * 4
    assert all(not c["eternal"] and not c["perishable"] and not c["rental"] for c in jokers_s3)

    out8 = sample_booster_outcomes(st8, buffoon_mega, n_draws=16)
    assert math.isclose(sum(w for w, _ in out8), 1.0, abs_tol=1e-9)
    jokers_s8 = [c for _, cards in out8 for c in cards]
    assert any(c["eternal"] for c in jokers_s8)
    assert any(c["perishable"] for c in jokers_s8)
    assert any(c["rental"] for c in jokers_s8)
    assert all(not (c["eternal"] and c["perishable"]) for c in jokers_s8)
    for c in jokers_s8:
        if c["eternal"]:
            assert JOKERS[c["key"]].get("eternal_compat", True)
        if c["perishable"]:
            assert JOKERS[c["key"]].get("perishable_compat", True)
        if c["rental"]:
            assert c["cost"] == 1

    # Celestial + v_telescope guarantees most-played visible hand
    st_tele = base_state(deck="b_yellow", ante=2, money=20, stake=3, state_name="SHOP")
    st_tele.vouchers = ["v_telescope"]
    st_tele.hands["Flush"].played = 7
    cel_norm = ShopItem(index=1, sort_id=302, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=3)
    cel_out = sample_booster_outcomes(st_tele, cel_norm)
    assert math.isclose(sum(w for w, _ in cel_out), 1.0, abs_tol=1e-9)
    assert all(len(cards) == 3 and any(c["key"] == "c_jupiter" for c in cards) for _, cards in cel_out)

    # Overstock Norm / Plus shop slot counts & Clearance Sale rounding ($5 -> $4, $9 -> $7)
    st_shop = base_state(deck="b_yellow", ante=3, money=30, stake=8, state_name="SHOP")
    st_shop.vouchers = ["v_overstock_norm"]
    ref3 = sample_shop_refreshes(st_shop, n_draws=20)
    assert math.isclose(sum(w for w, _ in ref3), 1.0, abs_tol=1e-9)
    assert all(len(items) == 3 for _, items in ref3)

    st_shop_plus = copy.copy(st_shop)
    st_shop_plus.vouchers = ["v_overstock_norm", "v_overstock_plus", "v_clearance_sale"]
    ref4 = sample_shop_refreshes(st_shop_plus, n_draws=20)
    assert all(len(items) == 4 for _, items in ref4)
    shop_jokers_s8 = [it for _, items in ref4 for it in items if it.set == "Joker"]
    assert any(it.eternal for it in shop_jokers_s8)
    assert any(it.rental for it in shop_jokers_s8)

    # Clearance Sale exact repricing on existing shop items ($5 -> $4, $9 -> $7)
    st_disc = base_state(deck="b_yellow", ante=3, money=30, stake=3, state_name="SHOP")
    st_disc.shop_jokers = [
        ShopItem(index=1, sort_id=1, key="j_red_card", set="Joker", name="Red Card", cost=5, rarity=1),
        ShopItem(index=2, sort_id=2, key="j_campfire", set="Joker", name="Campfire", cost=9, rarity=3),
    ]
    cs_voucher = ShopItem(index=1, sort_id=10, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)
    st_disc_after = apply_buy_voucher(st_disc, cs_voucher)
    assert st_disc_after is not None
    assert st_disc_after.shop_jokers[0].cost == 4
    assert st_disc_after.shop_jokers[1].cost == 7


def test_pick_best_consumable_targets_and_boss_reroll() -> None:
    """Verify Death [left_to_overwrite, right_to_copy], Hanged Man junk priority, and Boss Reroll."""
    from balatro_ai.solver_v2.transitions import (
        apply_boss_reroll,
        apply_use_held_consumable,
        pick_best_consumable_targets,
    )

    st = base_state(ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    # Hand: plain 2 of Clubs (pos 1), Steel Blue-Seal King of Spades (pos 2), Glass Ace (pos 3)
    c1 = make_card("2", "Clubs", index=0, sort_id=st.full_deck[0].sort_id)
    c2 = make_card("King", "Spades", index=0, sort_id=st.full_deck[11].sort_id, enhancement="m_steel", seal="Blue")
    c3 = make_card("Ace", "Hearts", index=0, sort_id=st.full_deck[25].sort_id, enhancement="m_glass")
    st.hand = [c1, c2, c3]

    # Death must return [left_target_to_transform=1, right_card_to_copy=2]
    death_targets = pick_best_consumable_targets(st, "c_death", st.hand)
    assert death_targets == [1, 2]

    st.consumables = [
        ConsumableCard(index=1, sort_id=301, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2, can_use=True),
    ]
    st_death = apply_use_held_consumable(st, 0, targets=death_targets)
    assert st_death is not None
    assert st_death.hand[0].rank == "King"
    assert st_death.hand[0].suit == "Spades"
    assert st_death.hand[0].enhancement == "m_steel"
    assert st_death.hand[0].seal == "Blue"

    # Hanged Man must target plain 2 of Clubs (1), not Steel Blue Seal (2) or Glass Ace (3)
    hm_targets = pick_best_consumable_targets(st, "c_hanged_man", st.hand)
    assert hm_targets == [1]

    # Boss reroll legality & update
    st_boss = base_state(ante=4, money=15, stake=8, state_name="BLIND_SELECT")
    st_boss.blind_on_deck = "Boss"
    st_boss.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=18000, mult=2.0, boss=True)
    st_boss.blind_choices["Boss"] = {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 18000}

    assert apply_boss_reroll(st_boss, "bl_hook") is None  # missing voucher
    st_boss.vouchers = ["v_directors_cut"]
    st_boss_low = copy.copy(st_boss)
    st_boss_low.money = 9
    assert apply_boss_reroll(st_boss_low, "bl_hook") is None  # < $10

    st_rerolled = apply_boss_reroll(st_boss, "bl_hook")
    assert st_rerolled is not None
    assert st_rerolled.money == 5
    assert st_rerolled.boss_rerolled is True
    assert st_rerolled.blind_choices["Boss"]["key"] == "bl_hook"
    assert st_rerolled.blind.key == "bl_hook"
    assert apply_boss_reroll(st_rerolled, "bl_goad") is None  # Director's Cut once per Ante


def test_transitions_latency_under_50us() -> None:
    """Copy-on-write state transitions must average < 0.05ms per transition."""
    from balatro_ai.solver_v2.transitions import (
        apply_buy_joker,
        apply_buy_voucher,
        apply_sell_joker,
    )

    st = base_state(ante=3, money=50, stake=8, state_name="SHOP")
    st.jokers = [make_joker("j_campfire", index=1, sort_id=1), make_joker("j_joker", index=2, sort_id=2)]
    item = ShopItem(index=1, sort_id=50, key="j_greedy_joker", set="Joker", name="Greedy Joker", cost=5, rarity=1)
    v_item = ShopItem(index=1, sort_id=51, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)
    st.shop_jokers = [item]
    st.shop_vouchers = [v_item]

    n_iters = 500
    t0 = time.perf_counter()
    for _ in range(n_iters):
        s1 = apply_buy_joker(st, item)
        s2 = apply_sell_joker(s1, 1)  # type: ignore[arg-type]
        _ = apply_buy_voucher(s2, v_item)  # type: ignore[arg-type]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_transition_ms = elapsed_ms / (n_iters * 3)
    assert per_transition_ms < 0.05, f"Transition too slow: {per_transition_ms:.4f}ms/op"


def test_joker_lifecycle_invisible_cola_luchador_hand_size_swash_stencil() -> None:
    """Verify Invisible readiness, Diet Cola, Luchador, Hand Size deltas, Swashbuckler & Stencil."""
    from balatro_ai.solver_v2.transitions import apply_buy_joker, apply_sell_joker, item_to_joker_card

    st = base_state(ante=4, money=40, stake=3, state_name="SELECTING_HAND")
    st.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=24000, mult=4.0, boss=True)
    st.joker_slots = 5
    st.jokers = [
        make_joker("j_invisible", index=1, sort_id=1, ability={"invis_rounds": 0, "extra": 2}),
        make_joker("j_blueprint", index=2, sort_id=2, edition="negative", sell_cost=5),
        make_joker("j_diet_cola", index=3, sort_id=3, sell_cost=3),
        make_joker("j_luchador", index=4, sort_id=4, sell_cost=2),
    ]
    st.joker_slots = 6  # includes 1 negative joker

    # Unready Invisible must NOT clone
    st_unready = apply_sell_joker(st, 0)
    assert st_unready is not None
    assert len(st_unready.jokers) == 3

    # Ready Invisible (invis_rounds=2) MUST clone best non-invisible & strip Negative edition
    st.jokers[0].ability["invis_rounds"] = 2
    st_ready = apply_sell_joker(st, 0)
    assert st_ready is not None
    assert len(st_ready.jokers) == 4
    assert st_ready.jokers[-1].key == "j_blueprint"
    assert st_ready.jokers[-1].edition is None

    # Diet Cola adds tag_double; Luchador disables bl_wall & halves chips_needed
    st_cola = apply_sell_joker(st, 2)
    assert st_cola is not None and "tag_double" in st_cola.tags
    st_luch = apply_sell_joker(st, 3)
    assert st_luch is not None and st_luch.blind.disabled is True
    assert st_luch.blind.chips_needed == 16000  # ante 4 stake 3 base=8000 * 2x

    # Swashbuckler starts at 0 mult via item_to_joker_card, updates dynamically on buy/sell; Stencil tracks slots
    st_sw = base_state(ante=2, money=30, stake=3, state_name="SHOP")
    sw_item = ShopItem(index=1, sort_id=61, key="j_swashbuckler", set="Joker", name="Swashbuckler", cost=4, rarity=1, ability={"mult": 1})
    assert item_to_joker_card(sw_item).ability["mult"] == 0.0  # type: ignore[union-attr]
    st_sw1 = apply_buy_joker(st_sw, sw_item)
    assert st_sw1 is not None and st_sw1.jokers[0].ability["mult"] == 0.0
    st_sw2 = apply_buy_joker(st_sw1, ShopItem(index=2, sort_id=62, key="j_stencil", set="Joker", name="Joker Stencil", cost=8, rarity=2))
    assert st_sw2 is not None
    assert st_sw2.jokers[0].ability["mult"] == 4.0  # stencil sell_cost=4
    assert st_sw2.jokers[1].ability["x_mult"] == 4.0  # (5 - 2) + 1 = 4

    # Hand Size deltas for Juggler, Troubadour, Stuntman, Merry Andy, Turtle Bean
    for jkey, delta in (("j_juggler", 1), ("j_troubadour", 2), ("j_stuntman", -2), ("j_merry_andy", -1), ("j_turtle_bean", 5)):
        sit = ShopItem(index=1, sort_id=70, key=jkey, set="Joker", name=jkey, cost=5, rarity=2)
        sb = apply_buy_joker(st_sw, sit)
        assert sb is not None and sb.hand_size == max(1, 8 + delta)
        ss = apply_sell_joker(sb, 0)
        assert ss is not None and ss.hand_size == 8


def test_all_consumables_and_sort_id_zero_sync() -> None:
    """Verify hold/use consumables, Spectrals, shop usability rules, and sort_id=0 sync."""
    from balatro_ai.solver_v2.transitions import (
        apply_buy_and_use_consumable,
        apply_hold_consumable,
        apply_sell_consumable,
        apply_use_held_consumable,
    )

    st = base_state(ante=3, money=15, stake=3, state_name="SHOP")
    st.consumable_slots = 1
    st.jokers = [make_joker("j_joker", index=1, sort_id=1), make_joker("j_greedy_joker", index=2, sort_id=2, eternal=True)]
    hermit = ShopItem(index=1, sort_id=10, key="c_hermit", set="Tarot", name="The Hermit", cost=3)
    st_h = apply_hold_consumable(st, hermit)
    assert st_h is not None and len(st_h.consumables) == 1
    assert apply_hold_consumable(st_h, hermit) is None  # slot full

    # Negative consumable allowed when slots full and decrements slots on sell
    neg_cons = ShopItem(index=2, sort_id=11, key="c_pluto", set="Planet", name="Pluto", cost=8, edition="negative")
    st_neg = apply_hold_consumable(st_h, neg_cons)
    assert st_neg is not None and st_neg.consumable_slots == 2 and len(st_neg.consumables) == 2
    st_neg_sold = apply_sell_consumable(st_neg, 1)
    assert st_neg_sold is not None and st_neg_sold.consumable_slots == 1

    # Hand-targeted Tarot rejected in empty-hand Shop
    assert apply_buy_and_use_consumable(st, ShopItem(index=3, sort_id=12, key="c_justice", set="Tarot", name="Justice", cost=3)) is None

    # Hermit, Temperance, Fool, Black Hole, Wraith, Soul, Ectoplasm, Hex, Ankh
    st_hermit = apply_buy_and_use_consumable(st, hermit)
    assert st_hermit is not None and st_hermit.money == 24 and st_hermit.last_tarot_planet == "c_hermit"
    st_fool = apply_buy_and_use_consumable(st_hermit, ShopItem(index=4, sort_id=13, key="c_fool", set="Tarot", name="The Fool", cost=3))
    assert st_fool is not None and len(st_fool.consumables) == 1 and st_fool.consumables[0].key == "c_hermit"

    st_bh = apply_buy_and_use_consumable(st, ShopItem(index=5, sort_id=14, key="c_black_hole", set="Spectral", name="Black Hole", cost=4))
    assert st_bh is not None and st_bh.hands["Pair"].level == 2 and st_bh.hands["Flush"].level == 2

    st_wr = apply_buy_and_use_consumable(st, ShopItem(index=6, sort_id=15, key="c_wraith", set="Spectral", name="Wraith", cost=4))
    assert st_wr is not None and st_wr.money == 0 and len(st_wr.jokers) == 3 and st_wr.jokers[2].rarity == 3

    st_ecto = apply_buy_and_use_consumable(st, ShopItem(index=7, sort_id=16, key="c_ectoplasm", set="Spectral", name="Ectoplasm", cost=4))
    assert st_ecto is not None and st_ecto.joker_slots == 6 and st_ecto.hand_size == 7 and st_ecto.ecto_minus == 2

    st_hex = apply_buy_and_use_consumable(st, ShopItem(index=8, sort_id=17, key="c_hex", set="Spectral", name="Hex", cost=4))
    assert st_hex is not None and len(st_hex.jokers) == 2  # Eternal j_greedy_joker survives + kept joker gets polychrome
    assert any(j.edition == "polychrome" for j in st_hex.jokers)

    st_ankh = apply_buy_and_use_consumable(st, ShopItem(index=9, sort_id=18, key="c_ankh", set="Spectral", name="Ankh", cost=4))
    assert st_ankh is not None and len(st_ankh.jokers) == 3  # kept + Eternal survivor + clone

    # sort_id=0 deck sync + Immolate Glass+Face (pack state) + Cryptid Hologram
    st_round = base_state(ante=3, money=10, stake=3, state_name="PACK")
    st_round.jokers = [make_joker("j_glass", index=1, sort_id=1), make_joker("j_caino", index=2, sort_id=2), make_joker("j_hologram", index=3, sort_id=3)]
    c_zero = PlayingCard(rank="King", rank_id=13, suit="Spades", base_chips=10, enhancement="m_glass", sort_id=0)
    st_round.full_deck = [
        c_zero,
        PlayingCard(rank="2", rank_id=2, suit="Clubs", base_chips=2, sort_id=0),
        PlayingCard(rank="3", rank_id=3, suit="Diamonds", base_chips=3, sort_id=0),
    ]
    st_round.hand = [
        PlayingCard(rank="King", rank_id=13, suit="Spades", base_chips=10, enhancement="m_glass", sort_id=0),
        PlayingCard(rank="2", rank_id=2, suit="Clubs", base_chips=2, sort_id=0),
    ]
    st_round.consumables = [
        ConsumableCard(index=1, sort_id=20, key="c_immolate", set="Spectral", name="Immolate", can_use=True),
        ConsumableCard(index=2, sort_id=21, key="c_cryptid", set="Spectral", name="Cryptid", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    st_imm = apply_use_held_consumable(st_round, 0)
    assert st_imm is not None and st_imm.money == 30
    assert math.isclose(st_imm.jokers[0].ability["x_mult"], 1.75, abs_tol=1e-6)
    assert math.isclose(st_imm.jokers[1].ability["caino_xmult"], 2.0, abs_tol=1e-6)
    assert len(st_imm.full_deck) == 1

    st_round2 = copy.copy(st_round)
    st_round2.hand = [PlayingCard(rank="King", rank_id=13, suit="Spades", base_chips=10, enhancement="m_glass", sort_id=0)]
    st_cryp = apply_use_held_consumable(st_round2, 1, targets=[1])
    assert st_cryp is not None and len(st_cryp.full_deck) == 5
    assert math.isclose(st_cryp.jokers[2].ability["x_mult"], 1.50, abs_tol=1e-6)


def test_vouchers_skip_blind_tags_and_samplers_coverage() -> None:
    """Verify vouchers, skip blind tags (incl. Double/Orbital/Boss/Investment), and sampler edge cases."""
    from balatro_ai.solver_v2.transitions import (
        apply_boss_reroll,
        apply_buy_voucher,
        apply_pack_card,
        apply_skip_blind,
        sample_booster_outcomes,
        sample_shop_refreshes,
    )

    # Vouchers: Antimatter, Hieroglyph, Money Tree, Reroll Surplus
    st = base_state(ante=4, money=60, stake=8, state_name="SHOP")
    st.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 9000, "tag_key": "tag_orbital", "orbital_hand": "Flush"},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 13500, "tag_key": "tag_investment"},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 18000},
    }
    st_v1 = apply_buy_voucher(st, ShopItem(index=1, sort_id=1, key="v_antimatter", set="Voucher", name="Antimatter", cost=10))
    assert st_v1 is not None and st_v1.joker_slots == 6
    st_v2 = apply_buy_voucher(st_v1, ShopItem(index=1, sort_id=2, key="v_hieroglyph", set="Voucher", name="Hieroglyph", cost=10))
    assert st_v2 is not None and st_v2.ante == 3 and st_v2.base_hands == 3 and st_v2.blind_choices["Small"]["chips_needed"] == 3200

    # Skip Small for Orbital (levels Flush +3), Skip Big for Double+Economy / Investment
    st_sk1 = apply_skip_blind(st, "Small", "tag_orbital")
    assert st_sk1.skips == 1 and st_sk1.blind_on_deck == "Big" and st_sk1.hands["Flush"].level == 4
    st_sk_inv = apply_skip_blind(st_sk1, "Big", "tag_investment")
    assert st_sk_inv.money == 60 and "tag_investment" in st_sk_inv.tags
    st_sk_boss = apply_skip_blind(st, "Small", "tag_boss")
    assert st_sk_boss.boss_rerolled is True and st_sk_boss.blind_choices["Boss"]["key"] == ""

    # Double tag doubles Economy tag
    st_dbl = copy.copy(st)
    st_dbl.money = 10
    st_dbl.tags = ["tag_double"]
    st_dbl_after = apply_skip_blind(st_dbl, "Small", "tag_economy")
    assert st_dbl_after.money == 40 and "tag_double" not in st_dbl_after.tags

    # Telescope still guarantees primary Planet even if player holds that Planet
    st_tele = base_state(ante=2, money=20, stake=3, state_name="SHOP")
    st_tele.vouchers = ["v_telescope"]
    st_tele.hands["Flush"].played = 5
    st_tele.consumables = [ConsumableCard(index=1, sort_id=1, key="c_jupiter", set="Planet", name="Jupiter")]
    cel_out = sample_booster_outcomes(st_tele, ShopItem(index=1, sort_id=2, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4))
    assert all(any(c["key"] == "c_jupiter" for c in cards) for _, cards in cel_out)

    # Standard pack seals (~20%) & Arcana Omen Globe (Spectrals present) & Magic Trick + Tycoon
    std_out = sample_booster_outcomes(st_tele, ShopItem(index=1, sort_id=3, key="p_standard_mega_1", set="Booster", name="Mega Standard Pack", cost=8), n_draws=20)
    std_cards = [c for _, cards in std_out for c in cards]
    assert {c["seal"] for c in std_cards if c["seal"]} == {"Gold", "Red", "Blue", "Purple"}
    assert any(c["enhancement"] != "none" for c in std_cards)

    st_og = copy.copy(st_tele)
    st_og.vouchers = ["v_omen_globe", "v_tarot_tycoon", "v_magic_trick"]
    arc_out = sample_booster_outcomes(st_og, ShopItem(index=1, sort_id=4, key="p_arcana_mega_1", set="Booster", name="Mega Arcana Pack", cost=8), n_draws=16)
    assert any(c["set"] == "Spectral" for _, cards in arc_out for c in cards)
    shop_out = sample_shop_refreshes(st_og, n_draws=20)
    assert any(it.set in ("Default", "Enhanced") for _, items in shop_out for it in items)
    assert any(it.set == "Tarot" for _, items in shop_out for it in items)

    # Shop pack evaluation of hand-targeted Tarot (`c_chariot`) works cleanly when state.hand is empty
    st_pack_eval, chosen = apply_pack_card(st_tele, {"index": 1, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "can_select": True})
    assert st_pack_eval is not None and chosen is not None and len(chosen) == 1
    assert sum(1 for c in st_pack_eval.full_deck if c.is_steel) == 1

    # Retcon allows unlimited Boss rerolls
    st_ret = base_state(ante=4, money=30, stake=8, state_name="BLIND_SELECT")
    st_ret.vouchers = ["v_retcon"]
    st_ret1 = apply_boss_reroll(st_ret, "bl_hook")
    assert st_ret1 is not None
    st_ret2 = apply_boss_reroll(st_ret1, "bl_goad")
    assert st_ret2 is not None and st_ret2.blind_choices["Boss"]["key"] == "bl_goad"


def test_round1_immutability_celestial_dedup_and_blind_select_pack() -> None:
    """Round 1 regression tests: Critical #1 and Important #1-#3."""
    from balatro_ai.solver_v2.transitions import (
        apply_pack_card,
        apply_sell_consumable,
        apply_use_held_consumable,
        sample_booster_outcomes,
    )

    # Critical #1: card-removing consumables (c_hanged_man, c_immolate, c_familiar) must NOT mutate shifted state.hand[*].index
    for cons_key, extra_kw in (
        ("c_hanged_man", {"min_highlighted": 1, "max_highlighted": 2}),
        ("c_immolate", {}),
        ("c_familiar", {}),
    ):
        st_h = base_state(ante=3, money=10, stake=3, state_name="SELECTING_HAND")
        h0 = make_card("2", "Clubs", index=1, sort_id=st_h.full_deck[0].sort_id)
        h1 = make_card("Ace", "Spades", index=2, sort_id=st_h.full_deck[25].sort_id, enhancement="m_steel", seal="Blue")
        h2 = make_card("King", "Hearts", index=3, sort_id=st_h.full_deck[11].sort_id, enhancement="m_glass", edition="polychrome")
        st_h.hand = [h0, h1, h2]
        if cons_key == "c_immolate":
            st_h.hand.extend([
                make_card("3", "Diamonds", index=4, sort_id=st_h.full_deck[1].sort_id),
                make_card("4", "Clubs", index=5, sort_id=st_h.full_deck[2].sort_id),
                make_card("5", "Hearts", index=6, sort_id=st_h.full_deck[3].sort_id),
            ])
        orig_idxs = [c.index for c in st_h.hand]
        st_h.consumables = [
            ConsumableCard(index=1, sort_id=501, key=cons_key, set="Tarot" if cons_key == "c_hanged_man" else "Spectral", name=cons_key, can_use=True, **extra_kw),
        ]
        nxt_h = apply_use_held_consumable(st_h, 0, targets=[1] if cons_key == "c_hanged_man" else None)
        assert nxt_h is not None
        assert [c.index for c in st_h.hand] == orig_idxs
        assert h0.index == 1 and h1.index == 2 and h2.index == 3
        assert [c.index for c in nxt_h.hand] == list(range(1, len(nxt_h.hand) + 1))

    # Important #1: _pop_consumable via apply_use_held_consumable & apply_sell_consumable with cons_idx > 0 and prior stale/zero index
    st_pop = base_state(ante=3, money=10, stake=3, state_name="SHOP")
    c_zero_idx = ConsumableCard(index=0, sort_id=1, key="c_pluto", set="Planet", name="Pluto", cost=3, sell_cost=1, can_use=True)
    c_target_use = ConsumableCard(index=2, sort_id=2, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=2, can_use=True)
    st_pop.consumables = [c_zero_idx, c_target_use]
    nxt_use = apply_use_held_consumable(st_pop, 1)
    assert nxt_use is not None
    assert c_zero_idx.index == 0 and st_pop.consumables[0].index == 0
    assert nxt_use.consumables[0].index == 1
    nxt_sell = apply_sell_consumable(st_pop, 1)
    assert nxt_sell is not None
    assert c_zero_idx.index == 0 and st_pop.consumables[0].index == 0
    assert nxt_sell.consumables[0].index == 1

    # Important #2: Jumbo/Mega Celestial with v_telescope + 2-3 held/shop Planets never emits duplicate Planet keys without Showman
    for pack_key, pack_name in (
        ("p_celestial_jumbo_1", "Jumbo Celestial Pack"),
        ("p_celestial_mega_1", "Mega Celestial Pack"),
    ):
        for n_blocked in (2, 3, 6):
            st_cel = base_state(ante=3, money=20, stake=3, state_name="SHOP")
            st_cel.vouchers = ["v_telescope"]
            st_cel.hands["Flush"].played = 9
            blocked = ["c_pluto", "c_mercury", "c_uranus", "c_venus", "c_saturn", "c_earth"][:n_blocked]
            st_cel.consumables = [ConsumableCard(index=i + 1, sort_id=i + 1, key=pk, set="Planet", name=pk) for i, pk in enumerate(blocked[:2])]
            st_cel.shop_jokers = [ShopItem(index=i + 1, sort_id=100 + i, key=pk, set="Planet", name=pk, cost=3) for i, pk in enumerate(blocked[2:])]
            outcomes = sample_booster_outcomes(st_cel, ShopItem(index=1, sort_id=900, key=pack_key, set="Booster", name=pack_name, cost=6))
            assert math.isclose(sum(w for w, _ in outcomes), 1.0, abs_tol=1e-9)
            for _, cards in outcomes:
                keys = [c["key"] for c in cards]
                assert len(keys) == 5
                assert len(set(keys)) == 5, f"Duplicate planets in {pack_name} with {n_blocked} blocked: {keys}"
                assert "c_jupiter" in keys

    # Important #3: apply_pack_card works on hand-targeted Tarots/Spectrals in BLIND_SELECT with hand=[] and non-empty full_deck
    st_bs = base_state(ante=2, money=15, stake=8, state_name="BLIND_SELECT")
    st_bs.hand = []
    st_bs.pack_choices_left = 2
    assert len(st_bs.full_deck) >= 52

    arc_outcomes = sample_booster_outcomes(st_bs, ShopItem(index=1, sort_id=910, key="p_arcana_mega_1", set="Booster", name="Mega Arcana Pack", cost=8), n_draws=4)
    targeted_cards = [c for _, cards in arc_outcomes for c in cards if c.get("min_highlighted", 0) > 0]
    assert targeted_cards and all(c["can_select"] for c in targeted_cards)

    nxt_tarot, chosen_t = apply_pack_card(st_bs, {"index": 1, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "can_select": True})
    assert nxt_tarot is not None and chosen_t is not None and len(chosen_t) == 1
    assert nxt_tarot.pack_choices_left == 1
    assert sum(1 for c in nxt_tarot.full_deck if c.is_steel) == 1

    nxt_death, chosen_d = apply_pack_card(st_bs, {"index": 2, "key": "c_death", "set": "Tarot", "name": "Death", "can_select": True})
    assert nxt_death is not None and chosen_d is not None and len(chosen_d) == 2

    nxt_spec, chosen_s = apply_pack_card(st_bs, {"index": 1, "key": "c_trance", "set": "Spectral", "name": "Trance", "can_select": True})
    assert nxt_spec is not None and chosen_s is not None and len(chosen_s) == 1
    assert sum(1 for c in nxt_spec.full_deck if c.seal == "Blue") == 1

    nxt_imm, chosen_i = apply_pack_card(st_bs, {"index": 2, "key": "c_immolate", "set": "Spectral", "name": "Immolate", "can_select": True})
    assert nxt_imm is not None and chosen_i is None
    assert nxt_imm.money == 35 and len(nxt_imm.full_deck) == len(st_bs.full_deck) - 5


def test_pick_targets_skips_debuffed_cards_on_the_head() -> None:
    """Task 9 regression: targeted Tarots/Spectrals & Death never pick/copy debuffed Hearts on The Head."""
    from balatro_ai.solver_v2.transitions import pick_best_consumable_targets

    st = base_state(ante=4, money=20, stake=3, state_name="SELECTING_HAND")
    st.blind = BlindInfo(key="bl_head", name="The Head", chips_needed=12000, mult=2.0, debuff={"suit": "Hearts"}, boss=True)
    # Debuffed Queen of Hearts has Red Seal so without debuff guard it would outrank plain King of Spades
    q_deb = make_card("Queen", "Hearts", index=1, sort_id=st.full_deck[0].sort_id, seal="Red", debuff=True)
    k_live = make_card("King", "Spades", index=2, sort_id=st.full_deck[1].sort_id, debuff=False)
    c_low = make_card("7", "Clubs", index=3, sort_id=st.full_deck[2].sort_id, debuff=False)
    st.hand = [q_deb, k_live, c_low]

    for ckey in ("c_justice", "c_aura"):
        picked = pick_best_consumable_targets(st, ckey, st.hand)
        assert picked == [2], f"{ckey} must target live King of Spades (2), not debuffed Queen of Hearts (1), got {picked}"
    # Held enhancements (c_chariot / c_trance) prefer live low-rank 7 of Clubs (3) over King (2) so Kings stay playable, never debuffed Heart (1)
    for ckey in ("c_chariot", "c_trance"):
        picked = pick_best_consumable_targets(st, ckey, st.hand)
        assert picked == [3], f"{ckey} must target live held 7 of Clubs (3), not debuffed Queen of Hearts (1), got {picked}"

    # c_death must NOT copy a debuffed Steel Blue-Seal card, AND must overwrite plain 7 (3), NOT destroy the permanent Steel Heart (1)
    q_deb_steel = make_card("Queen", "Hearts", index=1, sort_id=st.full_deck[0].sort_id, enhancement="m_steel", seal="Blue", debuff=True)
    death_t = pick_best_consumable_targets(st, "c_death", [q_deb_steel, k_live, c_low])
    assert death_t == [3, 2], f"c_death must overwrite plain 7 (3) with live King (2), preserving debuffed Steel Heart (1), got {death_t}"

    # Pure permanent _card_copy_q: c_world CAN un-debuff the high-value debuffed Red-Seal Heart (1), and c_hanged_man destroys plain 7 (3)
    assert pick_best_consumable_targets(st, "c_world", st.hand)[0] == 1
    q_deb_gold = make_card("Queen", "Hearts", index=1, sort_id=st.full_deck[0].sort_id, enhancement="m_gold", debuff=True)
    assert pick_best_consumable_targets(st, "c_hanged_man", [q_deb_gold, k_live, c_low])[0] == 3


def test_sample_shop_refreshes_jokers_without_replacement() -> None:
    """Task 9 regression: Joker sampling draws without replacement within each rarity tier until pool exhaustion."""
    from balatro_ai.solver_v2.transitions import sample_booster_outcomes, sample_shop_refreshes, sample_tag_jokers

    st = base_state(deck="b_yellow", ante=2, money=20, stake=3, state_name="SHOP")
    ref = sample_shop_refreshes(st, n_draws=20)
    commons_shop = [it.key for _, items in ref for it in items if it.set == "Joker" and it.rarity == 1]
    assert len(commons_shop) >= 12
    assert len(commons_shop) == len(set(commons_shop)), f"Duplicate Common jokers before pool exhaustion: {commons_shop}"

    buff = ShopItem(index=1, sort_id=99, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4)
    b_out = sample_booster_outcomes(st, buff, n_draws=10)
    commons_pack = [c["key"] for _, cards in b_out for c in cards if c["rarity"] == 1]
    assert len(commons_pack) >= 15
    assert len(commons_pack) == len(set(commons_pack)), f"Duplicate Common Buffoon jokers before exhaustion: {commons_pack}"

    # Tag joker sampler: deterministic, free ($0), exact rarity/edition, without replacement
    rares = sample_tag_jokers(st, "tag_rare", rar_ovr=3, n_draws=6)
    assert rares == sample_tag_jokers(st, "tag_rare", rar_ovr=3, n_draws=6)
    assert len(rares) == 6 and all(it.cost == 0 and it.rarity == 3 for it in rares)
    assert len({it.key for it in rares}) == 6
    negs = sample_tag_jokers(st, "tag_negative", ed_ovr="negative", n_draws=6)
    assert len(negs) == 6 and all(it.cost == 0 and it.edition == "negative" for it in negs)


def test_orbital_tag_sim_parity_and_no_silent_primary_fallback() -> None:
    """Task 9 regression: sim/env pre-picks orbital_hand into blind_choices and levels it on skip; transitions never silently falls back to primary hand."""
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.solver_v2.transitions import apply_skip_blind

    # (a) HeadlessBalatroClient pre-picks orbital_hand matching bot_bridge.lua and skip_blind levels that exact hand
    client = HeadlessBalatroClient(seed="ORB_PARITY_01")
    client.start_run(deck="b_yellow", stake=3, seed="ORB_PARITY_01")
    orig_pick = client._pick_tag
    try:
        seq = iter(["tag_orbital", "tag_foil"])
        client._pick_tag = lambda ante: next(seq)  # type: ignore[method-assign]
        client._roll_ante_blinds(2)
        st = client.get_state()
        assert st.blind_choices["Small"]["tag_key"] == "tag_orbital"
        orb_h = st.blind_choices["Small"].get("orbital_hand")
        assert isinstance(orb_h, str) and orb_h in st.hands and st.hands[orb_h].visible
        assert "orbital_hand" not in st.blind_choices["Big"]
        st_after = client.skip_blind()
        assert st_after.hands[orb_h].level == 4
        assert all(st_after.hands[h].level == 1 for h in st.hands if h != orb_h)

        # Double tag + tag_orbital levels the exact pre-picked orbital_hand twice (+6)
        client._pick_tag = lambda ante: "tag_orbital"  # type: ignore[method-assign]
        client._roll_ante_blinds(2)
        client._tags.append("tag_double")
        st2 = client.get_state()
        orb_h2 = st2.blind_choices["Small"]["orbital_hand"]
        prev_lvl = st2.hands[orb_h2].level
        st2_after = client.skip_blind()
        assert st2_after.hands[orb_h2].level == prev_lvl + 6
    finally:
        client._pick_tag = orig_pick  # type: ignore[method-assign]

    # (b) transitions.apply_skip_blind("tag_orbital") without orbital_hand does NOT silently level infer_primary_hand
    st_t = base_state(ante=6, money=20, stake=3, state_name="BLIND_SELECT")
    st_t.hands["Pair"].level = 10
    st_t.hands["Pair"].chips = 145
    st_t.hands["Pair"].mult = 11
    st_t.hands["Pair"].played = 40
    st_t.blind_on_deck = "Small"
    st_t.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 36000, "tag_key": "tag_orbital"},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 54000},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 72000},
    }
    st_no_oh = apply_skip_blind(st_t, "Small", "tag_orbital")
    assert all(st_no_oh.hands[h].level == st_t.hands[h].level for h in st_t.hands)

    st_t.blind_choices["Small"]["orbital_hand"] = "Straight Flush"
    st_sf = apply_skip_blind(st_t, "Small", "tag_orbital")
    assert st_sf.hands["Straight Flush"].level == 4 and st_sf.hands["Pair"].level == 10

    st_t.blind_choices["Small"].pop("orbital_hand")
    st_t.targets = {"orbital_hand": "Flush"}
    st_fl = apply_skip_blind(st_t, "Small", "tag_orbital")
    assert st_fl.hands["Flush"].level == 4 and st_fl.hands["Pair"].level == 10

    # Invalid orbital_hand string must NOT mutate state.hands
    st_t.targets = {}
    st_t.blind_choices["Small"]["orbital_hand"] = "NotAHand"
    st_bad = apply_skip_blind(st_t, "Small", "tag_orbital")
    assert all(st_bad.hands[h].level == st_t.hands[h].level for h in st_t.hands)


def test_wave2b_bug4_passives_and_tag_samplers() -> None:
    """Wave 2B: BUG-4 joker passives, 12-draw salted sample_tag_jokers, tag_top_up/tag_voucher/2x tag_double."""
    from balatro_ai.solver_v2.transitions import (
        apply_buy_joker, apply_sell_joker, apply_skip_blind,
        sample_tag_jokers, sample_tag_voucher_states, sample_top_up_states,
    )

    # 1. BUG-4 passives on buy & sell (and zero-guard when base_* == 0)
    st = base_state(ante=3, money=30, stake=8, state_name="SHOP")
    st.base_hands, st.base_discards, st.interest_amount = 4, 2, 1
    for jk, attr, delta in (("j_to_the_moon", "interest_amount", 1), ("j_troubadour", "base_hands", -1), ("j_drunkard", "base_discards", 1), ("j_merry_andy", "base_discards", 3)):
        it = ShopItem(index=1, sort_id=50, key=jk, set="Joker", name=jk, cost=4)
        s_buy = apply_buy_joker(st, it, None)
        assert s_buy is not None and getattr(s_buy, attr) == getattr(st, attr) + delta
        s_sell = apply_sell_joker(s_buy, len(s_buy.jokers) - 1)
        assert s_sell is not None and getattr(s_sell, attr) == getattr(st, attr)

    st_zero = base_state(ante=3, money=30, stake=8, state_name="SHOP")
    st_zero.base_hands, st_zero.base_discards = 0, 0
    s_z_dr = apply_buy_joker(st_zero, ShopItem(index=1, sort_id=51, key="j_drunkard", set="Joker", name="Drunkard", cost=4), None)
    s_z_tr = apply_buy_joker(st_zero, ShopItem(index=1, sort_id=52, key="j_troubadour", set="Joker", name="Troubadour", cost=4), None)
    assert s_z_dr is not None and s_z_dr.base_discards == 0
    assert s_z_tr is not None and s_z_tr.base_hands == 0

    # 2. sample_tag_jokers: default n_draws=12 includes a Rare for edition tags and varies with boss_key/money
    st_a1a = base_state(ante=1, money=14, stake=8, state_name="BLIND_SELECT")
    st_a1a.blind_choices = {"Small": {"state": "Select"}, "Big": {"state": "Upcoming"}, "Boss": {"key": "bl_hook", "state": "Upcoming"}}
    st_a1b = copy.deepcopy(st_a1a)
    st_a1b.blind_choices["Boss"]["key"] = "bl_club"
    its_a, its_b = sample_tag_jokers(st_a1a, "tag_foil", ed_ovr="foil"), sample_tag_jokers(st_a1b, "tag_foil", ed_ovr="foil")
    assert len(its_a) == 12 and any(it.rarity == 3 for it in its_a), "12-draw edition tag must include Rare quantile >=0.95"
    assert [it.key for it in its_a] != [it.key for it in its_b], "sample_tag_jokers seed must salt with boss_key"

    # 3. tag_top_up no longer hardcodes jokers in apply_skip_blind; sample_top_up_states draws 8 clean Common pairs
    st_tu = apply_skip_blind(st_a1a, "Small", "tag_top_up")
    assert len(st_tu.jokers) == 0, "apply_skip_blind(tag_top_up) must defer to multi-sample evaluation"
    tu_states = sample_top_up_states(st_tu, reps=1, n_draws=8)
    assert len(tu_states) == 8 and all(len(s.jokers) == 2 for s in tu_states)
    assert all(j.rarity == 1 and not j.eternal and not j.perishable and not j.rental for s in tu_states for j in s.jokers)
    assert len({tuple(j.key for j in s.jokers) for s in tu_states}) >= 6

    # 4. 2x tag_double consumes ALL Double Tags and triggers 3x
    st_d2 = copy.deepcopy(st_a1a)
    st_d2.money = 10
    st_d2.tags = ["tag_double", "tag_double"]
    st_d2_after = apply_skip_blind(st_d2, "Small", "tag_skip")
    assert "tag_double" not in st_d2_after.tags and st_d2_after.money == 10 + 3 * 5

    # 5. sample_tag_voucher_states respects affordability & ownership
    st_v_rich = base_state(ante=2, money=15, stake=8, state_name="BLIND_SELECT")
    st_v_poor = copy.deepcopy(st_v_rich); st_v_poor.money = 4
    v_states = sample_tag_voucher_states(st_v_rich, n_draws=6)
    assert len(v_states) == 6 and all(len(s.vouchers) == 1 and s.money == 5 for s in v_states)
    assert sample_tag_voucher_states(st_v_poor, n_draws=6) == []


def test_wave2f_hidden_cards_and_hidden_jokers_consumable_safety() -> None:
    """Wave 2F: stripped face-down cards (bl_house/bl_mark/bl_wheel/bl_fish) & hidden jokers (bl_final_acorn) never crash or corrupt full_deck."""
    from balatro_ai.solver_v2.features import encode_owned_states_batch
    from balatro_ai.solver_v2.search import decide_in_round_consumable
    from balatro_ai.solver_v2.transitions import (
        apply_use_held_consumable,
        pick_best_consumable_targets,
        pick_in_round_targets,
    )
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    def _strip_card(c: PlayingCard, idx: int, forced: bool = False) -> PlayingCard:
        return PlayingCard(
            index=idx, sort_id=c.sort_id, hidden=True,
            rank=None, rank_id=0, suit=None, base_chips=0, bonus_chips=0,
            enhancement="none", edition=None, seal=None, debuff=c.debuff,
            forced_selection=forced,
        )

    def _assert_deck_uncorrupted(deck: list[PlayingCard]) -> None:
        for dc in deck:
            assert not dc.hidden, f"full_deck card corrupted with hidden=True: {dc}"
            if not dc.is_stone:
                assert dc.rank is not None and 2 <= dc.rank_id <= 14, f"full_deck card corrupted rank: {dc}"
                assert dc.suit in ("Spades", "Hearts", "Clubs", "Diamonds"), f"full_deck card corrupted suit: {dc}"
                assert dc.base_chips > 0, f"full_deck card corrupted base_chips: {dc}"

    def _make_cons(ckey: str) -> ConsumableCard:
        cset = "Spectral" if ckey in ("c_cryptid", "c_aura", "c_trance", "c_sigil", "c_ouija", "c_immolate", "c_familiar", "c_grim", "c_incantation", "c_ankh", "c_hex", "c_ectoplasm") else "Tarot"
        hl = {"c_death": (2, 2), "c_strength": (1, 2), "c_hanged_man": (1, 2), "c_moon": (1, 3), "c_justice": (1, 1), "c_chariot": (1, 1), "c_cryptid": (1, 1), "c_aura": (1, 1), "c_trance": (1, 1), "c_tower": (1, 1)}.get(ckey, (0, 0))
        return ConsumableCard(index=1, sort_id=701, key=ckey, set=cset, name=ckey, cost=3, sell_cost=1, min_highlighted=hl[0], max_highlighted=hl[1], can_use=True)

    targeted_keys = ("c_strength", "c_death", "c_cryptid", "c_justice", "c_chariot", "c_hanged_man", "c_moon", "c_aura", "c_trance", "c_tower")
    hand_spec_keys = ("c_sigil", "c_ouija", "c_immolate", "c_familiar", "c_grim", "c_incantation")

    # (A) All-hidden hand (bl_house Hand 1) with real unstripped full_deck (including a Red Seal Polychrome card)
    st_house = base_state(ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_house.blind = BlindInfo(key="bl_house", name="The House", chips_needed=18000, mult=2.0, boss=True)
    st_house.full_deck[0].seal = "Red"
    st_house.full_deck[0].edition = "polychrome"
    st_house.hand = [_strip_card(st_house.full_deck[i], i + 1) for i in range(8)]
    orig_rank0, orig_suit0 = st_house.full_deck[0].rank, st_house.full_deck[0].suit

    for tk in targeted_keys:
        assert pick_best_consumable_targets(st_house, tk, st_house.hand) == [], f"{tk} must return [] on all-hidden bl_house hand"
        assert pick_in_round_targets(st_house, tk, [0], [0], 10.0, 18000.0) == [], f"in-round {tk} must return [] on all-hidden hand"
        st_c = copy.deepcopy(st_house)
        st_c.consumables = [_make_cons(tk)]
        assert apply_use_held_consumable(st_c, 0, targets=None) is None

        # Explicit targets on hidden cards must never crash or corrupt full_deck
        exp_t = [1, 2] if tk == "c_death" else [1]
        nxt = apply_use_held_consumable(st_c, 0, targets=exp_t)
        if tk in ("c_death", "c_cryptid"):
            assert nxt is None, f"{tk} must reject hidden copy source"
        elif nxt is not None:
            _assert_deck_uncorrupted(nxt.full_deck)
            if tk != "c_hanged_man":
                c0 = next(c for c in nxt.full_deck if c.sort_id == st_house.full_deck[0].sort_id)
                assert c0.rank == orig_rank0
                assert c0.seal == ("Blue" if tk == "c_trance" else "Red")
                assert c0.edition == ("foil" if tk == "c_aura" else "polychrome")
                if tk == "c_justice":
                    assert c0.enhancement == "m_glass"
                elif tk == "c_chariot":
                    assert c0.enhancement == "m_steel"
                elif tk == "c_moon":
                    assert c0.suit == "Clubs"

    # Hand spectrals on all-hidden bl_house hand must never crash or corrupt full_deck
    for sk in hand_spec_keys:
        st_s = copy.deepcopy(st_house)
        st_s.consumables = [_make_cons(sk)]
        nxt = apply_use_held_consumable(st_s, 0)
        assert nxt is not None, f"{sk} should succeed on non-empty hand"
        _assert_deck_uncorrupted(nxt.full_deck)
        if sk == "c_sigil":
            c0 = next(c for c in nxt.full_deck if c.sort_id == st_house.full_deck[0].sort_id)
            assert c0.rank == orig_rank0 and c0.seal == "Red" and c0.edition == "polychrome"
        elif sk == "c_ouija":
            c0 = next(c for c in nxt.full_deck if c.sort_id == st_house.full_deck[0].sort_id)
            assert c0.rank == "Queen" and c0.rank_id == 12 and c0.suit == orig_suit0 and c0.seal == "Red"

    # (B) Mixed hidden + visible hand (bl_mark / bl_wheel / bl_fish)
    st_mix = base_state(ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_mix.blind = BlindInfo(key="bl_wheel", name="The Wheel", chips_needed=18000, mult=2.0, boss=True)
    vis_pos = {2, 5, 7}  # 0-based -> 1-based {3, 6, 8}
    vis_1b = {3, 6, 8}
    st_mix.hand = [
        copy.copy(st_mix.full_deck[i]) if i in vis_pos else _strip_card(st_mix.full_deck[i], i + 1)
        for i in range(8)
    ]
    for i, c in enumerate(st_mix.hand, start=1):
        c.index = i

    for tk in targeted_keys:
        pt = pick_best_consumable_targets(st_mix, tk, st_mix.hand)
        assert pt and set(pt).issubset(vis_1b), f"{tk} picked hidden card: {pt}"
        # Even when best_sc_pi points to hidden index 0 (e.g. bl_mark) and imm_base < rem
        irt = pick_in_round_targets(st_mix, tk, [0], [0], 10.0, 18000.0)
        for cand in irt:
            assert set(cand).issubset(vis_1b), f"in-round {tk} leaked hidden card: {cand}"
        st_c = copy.deepcopy(st_mix)
        st_c.consumables = [_make_cons(tk)]
        nxt = apply_use_held_consumable(st_c, 0, targets=pt)
        assert nxt is not None
        _assert_deck_uncorrupted(nxt.full_deck)

    for sk in hand_spec_keys:
        st_s = copy.deepcopy(st_mix)
        st_s.consumables = [_make_cons(sk)]
        nxt = apply_use_held_consumable(st_s, 0)
        assert nxt is not None
        _assert_deck_uncorrupted(nxt.full_deck)

    # Single visible card + 7 hidden: c_death must return [] (needs 2 visible cards)
    st_one = copy.deepcopy(st_house)
    st_one.hand[3] = copy.copy(st_one.full_deck[3])
    st_one.hand[3].index = 4
    assert pick_best_consumable_targets(st_one, "c_death", st_one.hand) == []
    assert pick_in_round_targets(st_one, "c_death", [3], [3], 10.0, 18000.0) == []

    # Forced selection on a hidden card: pick_in_round_targets must return [] for all targeted keys
    st_fh = copy.deepcopy(st_mix)
    st_fh.hand[0].forced_selection = True  # index 1 is hidden!
    for tk in targeted_keys:
        assert pick_in_round_targets(st_fh, tk, [2], [2], 10.0, 18000.0) == [], f"forced hidden card leaked for {tk}"

    # Forced selection on the ONLY visible card + 7 hidden: c_death returns [], c_justice picks [4]
    st_one.hand[3].forced_selection = True
    assert pick_in_round_targets(st_one, "c_death", [3], [3], 10.0, 18000.0) == []
    assert pick_in_round_targets(st_one, "c_justice", [3], [3], 10.0, 18000.0) == [[4]]

    # Stone card with rank_id=0 + c_strength: never crashes ID_TO_RANK[1]
    st_stone = copy.deepcopy(st_house)
    st_stone.hand = [PlayingCard(index=1, sort_id=st_stone.full_deck[0].sort_id, hidden=False, rank=None, rank_id=0, suit=None, base_chips=0, enhancement="m_stone")]
    st_stone.full_deck[0].enhancement = "m_stone"
    assert pick_best_consumable_targets(st_stone, "c_strength", st_stone.hand) == []
    st_stone.consumables = [_make_cons("c_strength")]
    nxt_st = apply_use_held_consumable(st_stone, 0, targets=[1])
    assert nxt_st is not None

    # (C) Hidden jokers (bl_final_acorn) + all-hidden hand through decide_in_round_consumable, features, value_model
    st_acorn = copy.deepcopy(st_house)
    st_acorn.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=200000, mult=2.0, boss=True)
    st_acorn.jokers = [
        JokerCard(index=1, sort_id=901, hidden=True, key="", name="", rarity=0, cost=0, sell_cost=3, edition=None, ability={}),
        JokerCard(index=2, sort_id=902, hidden=True, key="", name="", rarity=0, cost=0, sell_cost=4, edition="foil", eternal=True, ability={}),
    ]
    st_acorn.consumables = [_make_cons("c_strength"), _make_cons("c_death")]
    assert decide_in_round_consumable(st_acorn) is None
    st_acorn.consumables = [_make_cons("c_sigil"), _make_cons("c_ouija")]
    _ = decide_in_round_consumable(st_acorn)
    enc = encode_owned_states_batch([st_acorn])
    assert enc["joker_ids"].shape[0] == 1 and int(enc["joker_ids"][0, 0]) == 0
    v_fast = BootstrapValueV0().score_fast([st_acorn])
    assert len(v_fast) == 1 and math.isfinite(float(v_fast[0]))


def test_wave3b_standard_pack_qmc_joint_stratification() -> None:
    """Wave 3B: 1D Cranley-Patterson QMC shift + joint (u_ep, u_sl) streams for Standard Packs & shop Playing Cards."""
    import random

    from balatro_ai.solver_v2.transitions import (
        _ENH_POOL,
        _SEALS,
        _strat,
        sample_booster_outcomes,
        sample_shop_refreshes,
    )

    # shift=False preserves exact midpoint stratification (bit-identical for Buffoon packs & shop Jokers)
    mid_vals = _strat(16, random.Random(12345), shift=False)
    assert sorted(mid_vals) == [(i + 0.5) / 16 for i in range(16)]
    assert mid_vals == _strat(16, random.Random(12345))

    configs = (
        (ShopItem(index=1, sort_id=401, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3), 8, 24),
        (ShopItem(index=1, sort_id=402, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3), 16, 48),
        (ShopItem(index=1, sort_id=403, key="p_standard_jumbo_1", set="Booster", name="Jumbo Standard Pack", cost=6, choose=1, extra=5), 8, 40),
        (ShopItem(index=1, sort_id=404, key="p_standard_mega_1", set="Booster", name="Mega Standard Pack", cost=8, choose=2, extra=5), 16, 80),
    )

    # 400 seeds (>=100; at mt=24, 1-sigma SE is 0.083% so +/-0.35% is 4.2-sigma)
    n_seeds = 400
    st = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    for pack, n_draws, mt in configs:
        lo, hi = math.floor(mt * 0.05), math.ceil(mt * 0.05)
        seal_totals = {s: 0 for s in _SEALS}
        enh_totals = {e: 0 for e in ("m_steel", "m_glass")}
        poly_total = 0

        for r in range(1, n_seeds + 1):
            st.round = r
            outcomes = sample_booster_outcomes(st, pack, n_draws=n_draws)
            if r == 1:
                assert outcomes == sample_booster_outcomes(st, pack, n_draws=n_draws), "strict determinism failed"
            assert math.isclose(sum(w for w, _ in outcomes), 1.0, abs_tol=1e-9)
            cards = [c for _, pack_cards in outcomes for c in pack_cards]
            assert len(cards) == mt

            for seal in _SEALS:
                cnt = sum(1 for c in cards if c["seal"] == seal)
                assert lo <= cnt <= hi, f"{pack.key} mt={mt} seed={r} seal={seal}: got {cnt}, expected [{lo}, {hi}]"
                seal_totals[seal] += cnt

            for enh in _ENH_POOL:
                cnt = sum(1 for c in cards if c["enhancement"] == enh)
                assert lo <= cnt <= hi, f"{pack.key} mt={mt} seed={r} enh={enh}: got {cnt}, expected [{lo}, {hi}]"
                if enh in enh_totals:
                    enh_totals[enh] += cnt

            poly_total += sum(1 for c in cards if c["edition"] == "polychrome")

        denom = n_seeds * mt
        for seal, tot in seal_totals.items():
            rate = tot / denom
            assert abs(rate - 0.05) <= 0.0035, f"{pack.key} mt={mt} seal={seal} mean rate {rate:.4%} outside 5.0% +/- 0.35%"
        for enh, tot in enh_totals.items():
            rate = tot / denom
            assert abs(rate - 0.05) <= 0.0035, f"{pack.key} mt={mt} enh={enh} mean rate {rate:.4%} outside 5.0% +/- 0.35%"
        assert poly_total > 0, f"{pack.key} mt={mt} must produce Polychrome cards (got 0 over {n_seeds} seeds)"

    # Shop Playing Cards with v_magic_trick + v_illusion: deterministic, enhanced/editioned, never sealed
    st_ill = base_state(deck="b_yellow", ante=4, money=30, stake=8, state_name="SHOP")
    st_ill.vouchers = ["v_magic_trick", "v_illusion", "v_overstock_norm", "v_overstock_plus"]
    shop_a = sample_shop_refreshes(st_ill, n_draws=40)
    shop_b = sample_shop_refreshes(st_ill, n_draws=40)
    assert shop_a == shop_b
    pcards = [it.card for _, items in shop_a for it in items if it.card is not None]
    assert len(pcards) >= 10
    assert all(pc.seal is None for pc in pcards)
    assert any(pc.enhancement != "none" for pc in pcards)


def test_wave4a_hieroglyph_petroglyph_ante8_env_parity() -> None:
    """Wave-4A Fix 4: Verify apply_buy_voucher matches HeadlessBalatroClient._apply_voucher 100% on Ante 8."""
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.solver_v2.transitions import apply_buy_voucher

    for vk, vname in (("v_hieroglyph", "Hieroglyph"), ("v_petroglyph", "Petroglyph")):
        cli = HeadlessBalatroClient(seed=4208)
        cli.start_run(deck="b_yellow", stake=8)
        cli._ante = 8
        cli._blind_ante = 8
        cli._round = 22
        cli._money = 30
        cli._state_name = "SHOP"
        cli._blind_on_deck = "Big"
        base8 = cli._blind_amount(8)
        cli._blind_choices = {
            "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": base8},
            "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": int(base8 * 1.5)},
            "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": int(base8 * 6.0)},
        }
        v_item = ShopItem(index=1, sort_id=9001, key=vk, set="Voucher", name=vname, cost=10)
        cli._shop_vouchers = [v_item]
        st_before = cli.get_state()

        st_tr = apply_buy_voucher(st_before, v_item)
        assert st_tr is not None
        cli._money -= v_item.cost
        cli._shop_vouchers.clear()
        cli._apply_voucher(vk)
        st_env = cli.get_state()

        assert st_tr.ante == st_env.ante == 7
        assert st_tr.round == st_env.round == 22
        assert st_tr.money == st_env.money == 20
        assert st_tr.base_hands == st_env.base_hands
        assert st_tr.base_discards == st_env.base_discards
        assert st_tr.blind.key == st_env.blind.key
        assert st_tr.blind_choices == st_env.blind_choices
        assert st_tr.blind_choices["Big"]["chips_needed"] == int(cli._blind_amount(7) * 1.5)
        assert st_tr.blind_choices["Boss"]["chips_needed"] == int(cli._blind_amount(7) * 6.0)


def test_w11_block1_hypergeom_preview_and_optimal_stopping() -> None:
    """Wave 2A Block 1: _hypergeom_hit, 2-branch expand_hand_preview_branches, and should_wait_for_better_target."""
    from balatro_ai.solver_v2.transitions import (
        _hypergeom_hit,
        apply_buy_and_use_consumable,
        expand_consumable_eval_branches,
        expand_hand_preview_branches,
        preview_hand_consumable,
        should_wait_for_better_target,
    )

    # 1. Exact hypergeometric probabilities
    assert _hypergeom_hit(52, 0, 8) == 0.0
    assert _hypergeom_hit(52, 1, 8) == pytest.approx(8.0 / 52.0, abs=1e-9)
    assert _hypergeom_hit(52, 1, 22) == pytest.approx(22.0 / 52.0, abs=1e-9)
    assert _hypergeom_hit(52, 2, 8) == pytest.approx(1.0 - (44.0 / 52.0) * (43.0 / 51.0), abs=1e-9)
    assert _hypergeom_hit(52, 30, 25) == 1.0

    # 2. Plain deck: 1-branch fast path for c_death and c_hanged_man
    st_plain = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    st_plain.hand = []
    it_death = ShopItem(index=1, sort_id=601, key="c_death", set="Tarot", name="Death", cost=3)
    br_plain = expand_hand_preview_branches(st_plain, "c_death", "Tarot", item=it_death, in_pack=False)
    assert len(br_plain) == 1 and br_plain[0][0] == pytest.approx(1.0)
    assert preview_hand_consumable(st_plain, it_death) is not None

    # 3. 1 Blue Seal Steel King in 52-card deck -> 2-branch top-tail with exact pack (8/52) vs shop (22/52) weights
    st_top = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SHOP")
    st_top.hand = []
    st_top.base_hands, st_top.base_discards, st_top.hand_size = 4, 2, 8
    st_top.full_deck[-1] = make_card("King", "Spades", enhancement="m_steel", seal="Blue", sort_id=9801)
    br_pk = expand_hand_preview_branches(st_top, "c_death", "Tarot", in_pack=True)
    assert len(br_pk) == 2 and br_pk[0][0] == pytest.approx(8.0 / 52.0, abs=1e-9)
    assert sum(w for w, _ in br_pk) == pytest.approx(1.0, abs=1e-9)
    assert sum(1 for c in br_pk[0][1].full_deck if c.seal == "Blue" and c.is_steel) == 2
    assert sum(1 for c in br_pk[1][1].full_deck if c.seal == "Blue" and c.is_steel) == 1

    br_sh = expand_hand_preview_branches(st_top, "c_death", "Tarot", item=it_death, in_pack=False)
    assert len(br_sh) == 2 and br_sh[0][0] == pytest.approx(22.0 / 52.0, abs=1e-9)
    assert br_sh[0][1].money == 17 and br_sh[1][1].money == 17
    assert sum(1 for c in br_sh[0][1].full_deck if c.seal == "Blue" and c.is_steel) == 2

    # c_fool -> c_death wired into expand_consumable_eval_branches emits 2 branches on empty-hand shop state
    st_top.last_tarot_planet = "c_death"
    it_fool = ShopItem(index=2, sort_id=602, key="c_fool", set="Tarot", name="The Fool", cost=3)
    s_fool = apply_buy_and_use_consumable(st_top, it_fool)
    assert s_fool is not None
    br_fool = expand_consumable_eval_branches(st_top, "c_fool", s_fool, spawned_k=1)
    assert len(br_fool) == 2 and br_fool[0][0] == pytest.approx(22.0 / 52.0, abs=1e-9)

    # 4. Bottom-tail 2-branch mixture for c_hanged_man (1 Red card in Blackboard black deck)
    st_bot = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SHOP")
    st_bot.hand = []
    st_bot.jokers = [make_joker("j_blackboard", index=1, sort_id=1)]
    st_bot.full_deck = [make_card("Queen", "Spades", sort_id=7000 + i) for i in range(51)] + [
        make_card("2", "Hearts", sort_id=7999)
    ]
    br_hm = expand_hand_preview_branches(st_bot, "c_hanged_man", "Tarot", in_pack=True)
    assert len(br_hm) == 2 and br_hm[0][0] == pytest.approx(8.0 / 52.0, abs=1e-9)
    assert not any(c.suit == "Hearts" for c in br_hm[0][1].full_deck)

    # 5. should_wait_for_better_target: within-blind wait, fire-now, c_justice=False, cross-blind open vs full/A8
    st_w = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_w.jokers = [make_joker("j_baron", index=1, sort_id=1)]
    st_w.hand = [make_card(r, "Clubs", index=i + 1, sort_id=100 + i) for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "9"])]
    king_bs = make_card("King", "Spades", seal="Blue", sort_id=500)
    st_w.remaining_deck = [king_bs] + [make_card("4", "Diamonds", sort_id=200 + i) for i in range(19)]
    st_w.full_deck = list(st_w.hand) + list(st_w.remaining_deck)
    st_w.discards_left, st_w.hands_left = 2, 4
    assert should_wait_for_better_target(st_w, "c_death", [1, 8], [7, 8]) is True
    assert should_wait_for_better_target(st_w, "c_chariot", [1], [7, 8]) is True
    assert should_wait_for_better_target(st_w, "c_justice", [8], [7, 8]) is False

    # When Blue Seal King is already in hand and targeted, fire immediately
    king_in_h = make_card("King", "Spades", seal="Blue", index=8, sort_id=500)
    st_now = copy.copy(st_w)
    st_now.hand = [*st_w.hand[:7], king_in_h]
    st_now.remaining_deck = list(st_w.remaining_deck[1:])
    assert should_wait_for_better_target(st_now, "c_death", [1, 8], [1]) is False

    # Cross-blind wait: remaining_deck empty, open slot & ante < 8 waits; full slots or ante >= 8 fires now
    st_cb = copy.copy(st_w)
    st_cb.remaining_deck = []
    st_cb.discards_left, st_cb.hands_left = 0, 1
    st_cb.consumables = [ConsumableCard(index=1, sort_id=1, key="c_chariot", set="Tarot", name="The Chariot")]
    st_cb.consumable_slots = 2
    assert should_wait_for_better_target(st_cb, "c_chariot", [1], [7]) is True
    st_cb_full = copy.copy(st_cb)
    st_cb_full.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_chariot", set="Tarot", name="The Chariot"),
        ConsumableCard(index=2, sort_id=2, key="c_devil", set="Tarot", name="The Devil"),
    ]
    assert should_wait_for_better_target(st_cb_full, "c_chariot", [1], [7]) is False
    st_cb_a8 = copy.copy(st_cb)
    st_cb_a8.ante = 8
    assert should_wait_for_better_target(st_cb_a8, "c_chariot", [1], [7]) is False


def test_w11_block2_devil_in_round_and_7_targeting_fixes() -> None:
    """Wave 2A Block 2: c_devil in-round targeting + all 7 exact card targeting & synergy fixes."""
    from balatro_ai.solver_v2.transitions import _card_copy_q, pick_best_consumable_targets, pick_in_round_targets

    # 1. c_devil in pick_in_round_targets: held target without j_ticket vs played target with j_ticket
    st = base_state(ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st.hand = [
        make_card("Ace", "Spades", seal="Red", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("King", "Spades", seal="Blue", index=3, sort_id=3),
        make_card("7", "Diamonds", index=4, sort_id=4),
    ]
    t_held = pick_in_round_targets(st, "c_devil", best_pi=[0, 1], best_sc_pi=[0, 1], imm_base=500.0, rem=1000.0)
    assert t_held == [[3]], f"c_devil without j_ticket must target held Blue Seal card [3], got {t_held}"
    st_tk = copy.copy(st)
    st_tk.jokers = [make_joker("j_ticket", index=1, sort_id=10)]
    t_play = pick_in_round_targets(st_tk, "c_devil", best_pi=[0, 1], best_sc_pi=[0, 1], imm_base=500.0, rem=1000.0)
    assert t_play == [[1]], f"c_devil with j_ticket must target played Red Seal Ace [1], got {t_play}"

    # 2. c_aura & c_talisman routed via _enh_target_q (avoid Blue Seal); c_talisman also avoids m_glass (-35); c_justice penalizes Gold seal
    pool_at = [
        make_card("Ace", "Spades", seal="Blue", index=1, sort_id=1),
        make_card("King", "Spades", enhancement="m_glass", index=2, sort_id=2),
        make_card("Queen", "Spades", index=3, sort_id=3),
    ]
    assert pick_best_consumable_targets(st, "c_aura", pool_at) == [2]
    assert pick_best_consumable_targets(st, "c_talisman", pool_at) == [3]

    st_oops = copy.copy(st)
    st_oops.jokers = [make_joker("j_oops", index=1, sort_id=11)]
    st_oops.probabilities_normal = 2.0
    pool_jus = [
        make_card("Ace", "Spades", seal="Gold", index=1, sort_id=1),
        make_card("King", "Spades", index=2, sort_id=2),
    ]
    assert pick_best_consumable_targets(st_oops, "c_justice", pool_jus) == [2]

    # 3. Suit Tarots Blackboard red-first & off-suit [:1] minimal damage cap
    st_bb = copy.copy(st)
    st_bb.jokers = [make_joker("j_blackboard", index=1, sort_id=12)]
    pool_bb = [
        make_card("Ace", "Spades", seal="Blue", index=1, sort_id=1),
        make_card("7", "Hearts", index=2, sort_id=2),
        make_card("5", "Diamonds", index=3, sort_id=3),
        make_card("9", "Clubs", index=4, sort_id=4),
    ]
    t_moon = pick_best_consumable_targets(st_bb, "c_moon", pool_bb)
    assert set(t_moon[:2]) == {2, 3}, f"c_moon with Blackboard must convert Hearts/Diamonds first, got {t_moon}"
    t_sun_off = pick_best_consumable_targets(st_bb, "c_sun", pool_bb)
    assert len(t_sun_off) == 1 and t_sun_off[0] == 3, f"Off-suit c_sun must cap to 1 non-black card, got {t_sun_off}"

    # 4. c_strength protects Baron K, STM Q, Ace, Wee 2, RTB 10->J and filters delta > 0
    st_str = copy.copy(st)
    st_str.jokers = [make_joker("j_baron", index=1, sort_id=13), make_joker("j_wee", index=2, sort_id=14)]
    st_str.full_deck = [
        make_card("King", "Spades", index=1, sort_id=1),
        make_card("Queen", "Hearts", index=2, sort_id=2),
        make_card("2", "Clubs", index=3, sort_id=3),
        make_card("Ace", "Diamonds", index=4, sort_id=4),
    ]
    # Queen->King (+25 Baron) and Ace->2 (+25 Wee) gain; King->Ace (-25) and 2->3 (-25) lose
    t_str = pick_best_consumable_targets(st_str, "c_strength", st_str.full_deck)
    assert set(t_str) == {2, 4}, f"c_strength must upgrade Q->K & A->2 while protecting K & 2, got {t_str}"
    st_rtb = copy.copy(st)
    st_rtb.jokers = [make_joker("j_ride_the_bus", index=1, sort_id=15)]
    pool_rtb = [make_card("10", "Spades", index=1, sort_id=1), make_card("8", "Clubs", index=2, sort_id=2)]
    assert pick_best_consumable_targets(st_rtb, "c_strength", pool_rtb) == [2]

    # 5. c_hanged_man protects Gold/Seals/Editions/Baron/Bonus, allows Glass w/ j_glass & Face w/ j_caino
    st_hm = copy.copy(st)
    st_hm.jokers = [make_joker("j_baron", index=1, sort_id=16)]
    all_prec = [
        make_card("King", "Spades", index=1, sort_id=1),
        make_card("7", "Hearts", enhancement="m_gold", index=2, sort_id=2),
        make_card("6", "Clubs", enhancement="m_bonus", index=3, sort_id=3),
        make_card("5", "Diamonds", seal="Red", index=4, sort_id=4),
    ]
    assert pick_best_consumable_targets(st_hm, "c_hanged_man", all_prec) == []
    st_gl = copy.copy(st)
    st_gl.jokers = [make_joker("j_glass", index=1, sort_id=17)]
    pool_gl = [
        make_card("9", "Spades", enhancement="m_glass", index=1, sort_id=1),
        make_card("4", "Clubs", index=2, sort_id=2),
    ]
    assert pick_best_consumable_targets(st_gl, "c_hanged_man", pool_gl)[0] == 1
    st_cn = copy.copy(st)
    st_cn.jokers = [make_joker("j_caino", index=1, sort_id=18)]
    pool_cn = [
        make_card("Jack", "Hearts", enhancement="m_bonus", index=1, sort_id=1),
        make_card("3", "Clubs", index=2, sort_id=2),
    ]
    assert pick_best_consumable_targets(st_cn, "c_hanged_man", pool_cn)[0] == 1

    # 6. Soft enh penalty allows c_chariot to upgrade Blue-Seal Bonus over plain card; c_tower uses _trash
    pool_soft = [
        make_card("5", "Spades", enhancement="m_bonus", seal="Blue", index=1, sort_id=1),
        make_card("5", "Hearts", index=2, sort_id=2),
    ]
    assert pick_best_consumable_targets(st, "c_chariot", pool_soft) == [1]
    st_tw = copy.copy(st)
    st_tw.jokers = [make_joker("j_wee", index=1, sort_id=19)]
    pool_tw = [make_card("2", "Spades", index=1, sort_id=1), make_card("7", "Hearts", index=2, sort_id=2)]
    assert pick_best_consumable_targets(st_tw, "c_tower", pool_tw) == [2]

    # 7. Blue Seal _card_copy_q = 78.0 priority + synergies (j_mime, j_idol, j_cloud_9, j_hit_the_road, b_plasma)
    c_blue = make_card("4", "Clubs", seal="Blue")
    c_foil_steel = make_card("King", "Spades", enhancement="m_steel", edition="foil")
    assert _card_copy_q(c_blue, st, "Pair", "Spades") > _card_copy_q(c_foil_steel, st, "Pair", "Spades")
    st_syn = base_state(deck="b_plasma", ante=4, money=20, stake=8, state_name="SHOP")
    st_syn.jokers = [
        make_joker("j_mime", index=1, sort_id=1),
        make_joker("j_idol", index=2, sort_id=2),
        make_joker("j_cloud_9", index=3, sort_id=3),
        make_joker("j_hit_the_road", index=4, sort_id=4),
        make_joker("j_bloodstone", index=5, sort_id=5),
    ]
    st_syn.targets = {"idol_rank": "Queen", "idol_suit": "Hearts"}
    assert _card_copy_q(make_card("2", "Clubs", enhancement="m_stone"), st_syn, "Pair", "Spades") >= 18.0
    assert _card_copy_q(make_card("Queen", "Hearts"), st_syn, "Pair", "Spades") >= 44.0
    assert _card_copy_q(make_card("9", "Clubs"), st_syn, "Pair", "Spades") > _card_copy_q(make_card("8", "Clubs"), st_syn, "Pair", "Spades") + 9.0
    assert _card_copy_q(make_card("Jack", "Clubs"), st_syn, "Pair", "Spades") > _card_copy_q(make_card("10", "Clubs"), st_syn, "Pair", "Spades") + 10.0


def test_w11_block3_fool_hermit_empty_hand_luchador_perkeo_and_gm10() -> None:
    """Wave 2A Block 3: c_fool->c_hermit <$20, _state_sig, _can_hold_targetless, empty-hand guard, Luchador, Perkeo, GM-10 fixes."""
    from balatro_ai.solver_v2.transitions import (
        _can_hold_targetless,
        _can_use_consumable,
        _sample_pcard,
        _state_sig,
        apply_buy_and_use_consumable,
        apply_buy_voucher,
        apply_perkeo_shop_exit,
        apply_sell_joker,
        apply_use_held_consumable,
        expand_consumable_eval_branches,
        pick_best_consumable_targets,
        pick_in_round_targets,
    )

    # 1. c_fool -> c_hermit unlocked at $10 (money >= 2), blocked at $1 and with j_vagabond
    st = base_state(ante=3, money=13, stake=8, state_name="SHOP")
    st.last_tarot_planet = "c_hermit"
    it_f = ShopItem(index=1, sort_id=1, key="c_fool", set="Tarot", name="The Fool", cost=3)
    s_f = apply_buy_and_use_consumable(st, it_f)
    assert s_f is not None and s_f.money == 10
    br_10 = expand_consumable_eval_branches(st, "c_fool", s_f, spawned_k=1)
    assert len(br_10) == 1 and br_10[0][1].money == 20 and len(br_10[0][1].consumables) == 0

    st_low = copy.copy(st)
    st_low.money = 4  # $1 left after $3 Fool
    s_fl = apply_buy_and_use_consumable(st_low, it_f)
    assert s_fl is not None
    assert expand_consumable_eval_branches(st_low, "c_fool", s_fl, spawned_k=1)[0][1].money == 1

    st_vag = copy.copy(st)
    st_vag.jokers = [make_joker("j_vagabond", index=1, sort_id=1)]
    s_fv = apply_buy_and_use_consumable(st_vag, it_f)
    assert s_fv is not None
    assert expand_consumable_eval_branches(st_vag, "c_fool", s_fv, spawned_k=1)[0][1].money == 10

    # 2. last_tarot_planet in _state_sig & _can_hold_targetless (Campfire, Temperance, affordable Observatory, Fool Hermit False)
    st_s1 = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    st_s2 = copy.copy(st_s1)
    st_s1.last_tarot_planet, st_s2.last_tarot_planet = "c_hermit", "c_mercury"
    assert _state_sig(st_s1) != _state_sig(st_s2)

    assert _can_hold_targetless(st_s1, "c_fool", "Tarot") is False  # preserves test_v2_search:2897
    st_cf = copy.copy(st_s1)
    st_cf.jokers = [make_joker("j_campfire", index=1, sort_id=1)]
    assert _can_hold_targetless(st_cf, "c_neptune", "Planet") is True
    assert _can_hold_targetless(st_s1, "c_temperance", "Tarot") is True  # < joker_slots & sell sum < 12
    st_obs = copy.copy(st_s1)
    st_obs.hands["Pair"].level = 5
    st_obs.shop_vouchers = [ShopItem(index=1, sort_id=9, key="v_observatory", set="Voucher", name="Observatory", cost=10)]
    assert _can_hold_targetless(st_obs, "c_mercury", "Planet") is True

    # 3. GM-10 empty-hand live crash guard (SELECTING_HAND even with non-empty 30-card remaining_deck; pack allowed)
    st_eh = base_state(ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_eh.remaining_deck = list(st_eh.full_deck[:30])
    assert len(st_eh.remaining_deck) == 30
    st_eh.hand = [make_card(r, "Spades", index=i + 1, sort_id=10 + i) for i, r in enumerate(["2", "3", "4", "5", "6"])]
    assert _can_use_consumable(st_eh, "c_immolate", "Spectral") is False
    st_eh.consumables = [ConsumableCard(index=1, sort_id=1, key="c_immolate", set="Spectral", name="Immolate")]
    assert apply_use_held_consumable(st_eh, 0) is None
    st_eh6 = copy.copy(st_eh)
    st_eh6.hand = [*st_eh.hand, make_card("7", "Clubs", index=6, sort_id=16)]
    assert _can_use_consumable(st_eh6, "c_immolate", "Spectral") is True
    assert apply_use_held_consumable(st_eh6, 0) is not None
    # Hanged Man on 2-card SELECTING_HAND caps to 1 target, rejects explicit 2 targets, and caps Cerulean Bell forced
    st_eh2 = copy.copy(st_eh)
    st_eh2.hand = st_eh.hand[:2]
    st_eh2.consumables = [ConsumableCard(index=1, sort_id=2, key="c_hanged_man", set="Tarot", name="The Hanged Man")]
    assert len(pick_best_consumable_targets(st_eh2, "c_hanged_man", st_eh2.hand)) == 1
    assert apply_use_held_consumable(st_eh2, 0, targets=[1, 2]) is None
    assert apply_use_held_consumable(st_eh2, 0, targets=[1]) is not None
    st_cb2 = copy.copy(st_eh2)
    c_f0 = copy.copy(st_eh2.hand[0]); c_f0.forced_selection = True
    st_cb2.hand = [c_f0, st_eh2.hand[1]]
    cb_ts = pick_in_round_targets(st_cb2, "c_hanged_man", [0], [0], 100.0, 5000.0)
    assert all(len(t) == 1 and t[0] == 1 for t in cb_ts) and len(cb_ts) == 1
    st_eh1 = copy.copy(st_eh)
    st_eh1.hand = st_eh.hand[:1]
    assert _can_use_consumable(st_eh1, "c_hanged_man", "Tarot") is False
    # Pack state (state_name != SELECTING_HAND) allows both 5-card c_immolate and 2-target c_hanged_man
    st_pk_im = copy.copy(st_eh); st_pk_im.state_name = "PACK"
    assert _can_use_consumable(st_pk_im, "c_immolate", "Spectral") is True and apply_use_held_consumable(st_pk_im, 0) is not None
    st_pk_hm = copy.copy(st_eh2); st_pk_hm.state_name = "PACK"
    assert len(pick_best_consumable_targets(st_pk_hm, "c_hanged_man", st_pk_hm.hand)) == 2
    assert apply_use_held_consumable(st_pk_hm, 0, targets=[1, 2]) is not None

    # 4. GM-10 j_luchador restore (bl_water, bl_needle, bl_manacle, bl_mouth, card un-debuff + immutability)
    for bkey, setup_fn, check_fn in (
        ("bl_water", lambda s: (setattr(s, "base_discards", 3), setattr(s, "discards_left", 0)), lambda nxt: nxt.discards_left == 3),
        ("bl_needle", lambda s: (setattr(s, "base_hands", 4), setattr(s, "hands_left", 1), setattr(s, "hands_played", 1)), lambda nxt: nxt.hands_left == 3),
        ("bl_manacle", lambda s: setattr(s, "hand_size", 7), lambda nxt: nxt.hand_size == 8),
        ("bl_mouth", lambda s: setattr(s.blind, "only_hand", "Pair"), lambda nxt: nxt.blind.only_hand is None),
    ):
        sl = base_state(ante=5, money=20, stake=3, state_name="SELECTING_HAND")
        sl.blind = BlindInfo(key=bkey, name=bkey, chips_needed=20000, mult=2.0, boss=True, disabled=False)
        sl.jokers = [make_joker("j_luchador", index=1, sort_id=1)]
        c_deb = make_card("King", "Hearts", index=1, sort_id=1, debuff=True, hidden=True)
        sl.hand = [c_deb]
        sl.full_deck = [copy.copy(c_deb)]
        sl.remaining_deck = [copy.copy(c_deb)]
        setup_fn(sl)
        sn = apply_sell_joker(sl, 0)
        assert sn is not None and sn.blind.disabled and check_fn(sn)
        assert not sn.hand[0].debuff and not sn.hand[0].hidden
        assert not sn.full_deck[0].debuff and not sn.remaining_deck[0].debuff
        assert sl.hand[0].debuff and sl.full_deck[0].debuff  # input immutability

    # 5. GM-10 apply_perkeo_shop_exit
    sp = base_state(ante=5, money=20, stake=8, state_name="SHOP")
    sp.jokers = [make_joker("j_perkeo", index=1, sort_id=1), make_joker("j_blueprint", index=2, sort_id=2)]
    sp.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_hermit", set="Tarot", name="The Hermit"),
        ConsumableCard(index=2, sort_id=2, key="c_hermit", set="Tarot", name="The Hermit"),
        ConsumableCard(index=3, sort_id=3, key="c_death", set="Tarot", name="Death"),
    ]
    sp.consumable_slots = 3
    p_br = apply_perkeo_shop_exit(sp)
    assert len(p_br) == 2 and sum(w for w, _ in p_br) == pytest.approx(1.0)
    by_added = {s.consumables[-1].key: (w, s) for w, s in p_br}
    assert by_added["c_hermit"][0] == pytest.approx(2.0 / 3.0) and by_added["c_death"][0] == pytest.approx(1.0 / 3.0)
    assert by_added["c_hermit"][1].consumable_slots == 5
    assert [c.edition for c in by_added["c_hermit"][1].consumables[-2:]] == ["negative", "negative"]
    assert [c.index for c in by_added["c_hermit"][1].consumables] == [1, 2, 3, 4, 5]

    # 6. GM-10 small fixes: v_wasteful base_discards=0 -> 1, v_illusion 20% [50/35/15] & 0% seals, j_invisible clone reset
    sw = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    sw.base_discards, sw.discards_left = 0, 0
    sw_n = apply_buy_voucher(sw, ShopItem(index=1, sort_id=90, key="v_wasteful", set="Voucher", name="Wasteful", cost=10))
    assert sw_n is not None and sw_n.base_discards == 1 and sw_n.discards_left == 1

    si = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    si.vouchers = ["v_magic_trick", "v_illusion", "v_glow_up"]
    eds = [_sample_pcard(si, 0.5, 0.5, 0.5, (i + 0.5) / 100.0, 0.01, False) for i in range(100)]
    assert all(c.seal is None for c in eds)
    assert sum(c.edition == "polychrome" for c in eds) == 3
    assert sum(c.edition == "holo" for c in eds) == 7
    assert sum(c.edition == "foil" for c in eds) == 10

    st_inv = base_state(ante=4, money=20, stake=8, state_name="SHOP")
    st_inv.jokers = [
        make_joker("j_invisible", index=1, sort_id=1, ability={"invis_rounds": 2, "extra": 2}),
        make_joker("j_invisible", index=2, sort_id=2, ability={"invis_rounds": 2, "extra": 2}),
    ]
    st_inv2 = apply_sell_joker(st_inv, 0)
    assert st_inv2 is not None and len(st_inv2.jokers) == 2 and st_inv2.jokers[-1].ability["invis_rounds"] == 0
    st_inv_nest = base_state(ante=4, money=20, stake=8, state_name="SHOP")
    st_inv_nest.jokers = [
        make_joker("j_invisible", index=1, sort_id=1, ability={"invis_rounds": 2, "extra": 2}),
        make_joker("j_square", index=2, sort_id=2, ability={"extra": {"chips": 64}}),
    ]
    st_inv_nest2 = apply_sell_joker(st_inv_nest, 0)
    assert st_inv_nest2 is not None and st_inv_nest2.jokers[-1].ability["extra"] is not st_inv_nest.jokers[1].ability["extra"]


def test_w11_block4_stochastic_previews() -> None:
    """Wave 2A Block 4: c_judgement 11-br, c_sigil, c_ouija, c_immolate/incantation, c_aura, c_emperor, c_high_priestess, c_ectoplasm, c_wheel."""
    from balatro_ai.engine.cards import SUITS
    from balatro_ai.sim.catalog import JOKERS
    from balatro_ai.solver_v2.transitions import (
        apply_buy_and_use_consumable,
        apply_use_held_consumable,
        expand_consumable_eval_branches,
    )

    st = base_state(ante=4, money=20, stake=8, state_name="SHOP")
    st.jokers = [make_joker("j_campfire", index=1, sort_id=1, ability={"x_mult": 1.0})]

    # 1. c_judgement 11 branches (n_common=4) & optional n_common=1 -> 8 branches
    s_j = apply_buy_and_use_consumable(st, ShopItem(index=1, sort_id=1, key="c_judgement", set="Tarot", name="Judgement", cost=3))
    assert s_j is not None
    br11 = expand_consumable_eval_branches(st, "c_judgement", s_j)
    assert len(br11) == 11 and sum(w for w, _ in br11) == pytest.approx(1.0, abs=1e-6)
    rw = {1: 0.0, 2: 0.0, 3: 0.0}
    for w, bs in br11:
        rw[int(JOKERS[bs.jokers[-1].key]["rarity"])] += w
    assert rw[1] == pytest.approx(0.70, abs=1e-5) and rw[2] == pytest.approx(0.25, abs=1e-5) and rw[3] == pytest.approx(0.05, abs=1e-5)
    assert len(expand_consumable_eval_branches(st, "c_judgement", s_j, n_common=1)) == 8

    # 2. c_sigil (4 suits x 0.25) & c_ouija (7 rank categories summing to 13/13)
    st_h = base_state(ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_h.hand = [make_card(r, SUITS[i % 4], index=i + 1, sort_id=st_h.full_deck[i].sort_id) for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "King"])]
    st_h.consumables = [ConsumableCard(index=1, sort_id=1, key="c_sigil", set="Spectral", name="Sigil")]
    s_sig = apply_use_held_consumable(st_h, 0)
    assert s_sig is not None
    br_sig = expand_consumable_eval_branches(st_h, "c_sigil", s_sig)
    assert len(br_sig) == 4 and all(w == pytest.approx(0.25) for w, _ in br_sig)
    assert {s.hand[0].suit for _, s in br_sig} == set(SUITS)

    st_ou = copy.copy(st_h)
    st_ou.consumables = [ConsumableCard(index=1, sort_id=1, key="c_ouija", set="Spectral", name="Ouija")]
    s_ou = apply_use_held_consumable(st_ou, 0)
    assert s_ou is not None
    br_ou = expand_consumable_eval_branches(st_ou, "c_ouija", s_ou)
    assert len(br_ou) == 7 and sum(w for w, _ in br_ou) == pytest.approx(1.0, abs=1e-9)
    assert {s.hand[0].rank_id for _, s in br_ou} == {13, 12, 11, 14, 2, 4, 7}
    assert all(s.hand_size == st_ou.hand_size - 1 for _, s in br_ou)

    # 3. c_immolate 4-branch hypergeometric top-2 destroy risk & c_incantation ranks/enhancements
    st_im = copy.copy(st_h)
    st_im.hand = [
        *[make_card(r, "Clubs", index=i + 1, sort_id=st_im.full_deck[i].sort_id) for i, r in enumerate(["2", "3", "4", "5", "6", "7"])],
        make_card("Queen", "Spades", seal="Red", index=7, sort_id=st_im.full_deck[6].sort_id),
        make_card("King", "Spades", seal="Blue", enhancement="m_steel", index=8, sort_id=st_im.full_deck[7].sort_id),
    ]
    st_im.consumables = [ConsumableCard(index=1, sort_id=1, key="c_immolate", set="Spectral", name="Immolate")]
    s_im = apply_use_held_consumable(st_im, 0)
    assert s_im is not None
    br_im = expand_consumable_eval_branches(st_im, "c_immolate", s_im)
    assert len(br_im) == 4 and sum(w for w, _ in br_im) == pytest.approx(1.0, abs=1e-9)
    top_sid = st_im.hand[7].sort_id
    p_top_dead = sum(w for w, s in br_im if all(c.sort_id != top_sid for c in s.hand))
    assert p_top_dead == pytest.approx(5.0 / 8.0, abs=1e-9)

    st_inc = copy.copy(st_im)
    st_inc.consumables = [ConsumableCard(index=1, sort_id=1, key="c_incantation", set="Spectral", name="Incantation")]
    s_inc = apply_use_held_consumable(st_inc, 0)
    assert s_inc is not None
    br_inc = expand_consumable_eval_branches(st_inc, "c_incantation", s_inc)
    assert len(br_inc) == 3 and sum(w for w, _ in br_inc) == pytest.approx(1.0, abs=1e-9)
    spawned = br_inc[0][1].hand[-4:]
    assert [c.rank_id for c in spawned] == [3, 6, 8, 10]
    assert [c.enhancement for c in spawned] == ["m_bonus", "m_mult", "m_lucky", "m_wild"]

    # 4. c_aura 50/35/15 edition branches
    st_au = copy.copy(st_h)
    st_au.consumables = [ConsumableCard(index=1, sort_id=1, key="c_aura", set="Spectral", name="Aura")]
    s_au = apply_use_held_consumable(st_au, 0)
    assert s_au is not None
    br_au = expand_consumable_eval_branches(st_au, "c_aura", s_au)
    assert len(br_au) == 3 and [(w, next(c.edition for c in s.hand if c.edition)) for w, s in br_au] == [
        (0.50, "foil"), (0.35, "holo"), (0.15, "polychrome"),
    ]

    # 5. c_emperor 6-draw econ-stratified exact P(hermit)=2/21 + Campfire; c_high_priestess Showman & Campfire
    st_emp = copy.copy(st)
    st_emp.money = 10
    s_emp = apply_buy_and_use_consumable(st_emp, ShopItem(index=1, sort_id=2, key="c_emperor", set="Tarot", name="The Emperor", cost=3))
    assert s_emp is not None
    br_emp = expand_consumable_eval_branches(st_emp, "c_emperor", s_emp, spawned_k=2)
    assert len(br_emp) == 6 and sum(w for w, _ in br_emp) == pytest.approx(1.0, abs=1e-9)
    assert sum(w for w, s in br_emp if s.money >= 14) == pytest.approx(2.0 / 21.0, abs=1e-6)
    assert any(float(s.jokers[0].ability["x_mult"]) > 1.0 for _, s in br_emp)

    st_hp = copy.copy(st)
    st_hp.hands["Pair"].level = 5
    st_hp.consumables = [ConsumableCard(index=1, sort_id=1, key="c_mercury", set="Planet", name="Mercury")]
    st_hp.consumable_slots = 3
    s_hp = apply_buy_and_use_consumable(st_hp, ShopItem(index=1, sort_id=3, key="c_high_priestess", set="Tarot", name="The High Priestess", cost=3))
    assert s_hp is not None
    br_hp = expand_consumable_eval_branches(st_hp, "c_high_priestess", s_hp, spawned_k=2)
    # c_mercury held without Showman -> excluded, so only off-build branch selling 2 planets -> Campfire +0.5x
    assert len(br_hp) == 1 and float(br_hp[0][1].jokers[0].ability["x_mult"]) == pytest.approx(1.5)

    # 6. c_ectoplasm distinct sticker classes & c_wheel_of_fortune debuffed denominator
    st_ec = base_state(ante=4, money=20, stake=8, state_name="SHOP")
    st_ec.jokers = [
        make_joker("j_joker", index=1, sort_id=1, eternal=True),
        make_joker("j_jolly", index=2, sort_id=2, rental=True),
        make_joker("j_sly", index=3, sort_id=3, rental=True),
    ]
    s_ec = apply_buy_and_use_consumable(st_ec, ShopItem(index=1, sort_id=4, key="c_ectoplasm", set="Spectral", name="Ectoplasm", cost=4))
    assert s_ec is not None
    br_ec = expand_consumable_eval_branches(st_ec, "c_ectoplasm", s_ec)
    assert len(br_ec) == 2 and sorted(round(w, 6) for w, _ in br_ec) == [round(1.0 / 3.0, 6), round(2.0 / 3.0, 6)]
    assert all(j.edition is None for j in st_ec.jokers)  # input untouched

    st_wh = base_state(ante=4, money=20, stake=8, state_name="SHOP")
    st_wh.jokers = [
        make_joker("j_joker", index=1, sort_id=1, debuff=False),
        make_joker("j_jolly", index=2, sort_id=2, debuff=True),
    ]
    s_wh = apply_buy_and_use_consumable(st_wh, ShopItem(index=1, sort_id=5, key="c_wheel_of_fortune", set="Tarot", name="Wheel of Fortune", cost=3))
    assert s_wh is not None
    br_wh = expand_consumable_eval_branches(st_wh, "c_wheel_of_fortune", s_wh)
    # 1 live / 2 eligible -> p_live = 0.25 * 0.5 = 0.125 -> p_miss = 0.875
    assert br_wh[0][0] == pytest.approx(0.875, abs=1e-9) and sum(w for w, _ in br_wh) == pytest.approx(1.0, abs=1e-9)


def test_w11_block5_win_transition_blue_seal_and_boss_rr_cash() -> None:
    """Wave 2A Block 5: Gold payout, 1-round joker growth/decay, blind_win_blue_seal_branch, _boss_rr_min_cash/_preview."""
    from balatro_ai.solver_v2.transitions import (
        _blind_win_payout,
        _boss_rr_feasible,
        _boss_rr_min_cash,
        _preview_boss_reroll_future,
        apply_blind_win_transition,
        blind_win_blue_seal_branch,
    )

    # 1. Gold card payout in _blind_win_payout (+ Mime)
    st_g = base_state(ante=4, money=10, stake=8, state_name="BLIND_SELECT")
    p0 = _blind_win_payout(st_g, "Big", 1.0)
    st_g.full_deck = [make_card("King", "Spades", enhancement="m_gold", sort_id=i + 1) for i in range(16)] + st_g.full_deck[16:]
    p1 = _blind_win_payout(st_g, "Big", 1.0)
    st_g.jokers = [make_joker("j_mime", index=1, sort_id=1)]
    p2 = _blind_win_payout(st_g, "Big", 1.0)
    assert p1 > p0 and p2 > p1

    # 2. 1-round joker growth, Swashbuckler sync, honest decay & strict input immutability
    st = base_state(ante=4, money=20, stake=8, state_name="BLIND_SELECT")
    st.base_hands, st.base_discards, st.hand_size = 4, 2, 13
    st.hands["Pair"].level = 4
    st.hands["Pair"].played = 5
    st.jokers = [
        make_joker("j_green_joker", index=1, sort_id=1, ability={"mult": 5.0}),
        make_joker("j_square", index=2, sort_id=2, ability={"extra": {"chips": 20}}),
        make_joker("j_burnt", index=3, sort_id=3),
        make_joker("j_egg", index=4, sort_id=4, sell_cost=4, ability={"extra": 3}),
        make_joker("j_gift", index=5, sort_id=5, sell_cost=3),
        make_joker("j_swashbuckler", index=6, sort_id=6, sell_cost=2, ability={"mult": 0.0}),
        make_joker("j_invisible", index=7, sort_id=7, ability={"invis_rounds": 1, "extra": 2}),
        make_joker("j_dna", index=8, sort_id=8),
        make_joker("j_hologram", index=9, sort_id=9, ability={"x_mult": 1.0}),
        make_joker("j_supernova", index=10, sort_id=10),
        make_joker("j_popcorn", index=11, sort_id=11, ability={"mult": 4.0}),
        make_joker("j_turtle_bean", index=12, sort_id=12, ability={"h_size": 2, "extra": {"h_size": 2, "h_mod": 1}}),
        make_joker("j_jolly", index=13, sort_id=13, perishable=True, perish_tally=1),
    ]
    st.joker_slots = 15
    st.consumables = [ConsumableCard(index=1, sort_id=1, key="c_death", set="Tarot", name="Death", sell_cost=1)]
    st.consumable_slots = 2
    s_win = apply_blind_win_transition(st, "Small", hands_saved=1.0)  # h_used = 3
    by_k = {j.key: j for j in s_win.jokers}
    assert by_k["j_green_joker"].ability["mult"] == 7.0
    assert by_k["j_square"].ability["extra"]["chips"] == 32
    assert s_win.hands["Pair"].level == 5 and s_win.hands["Pair"].played == 8
    assert by_k["j_egg"].sell_cost == 8  # +3 Egg +1 Gift
    assert s_win.consumables[0].sell_cost == 2  # +1 Gift
    assert by_k["j_invisible"].ability["invis_rounds"] == 2
    assert by_k["j_hologram"].ability["x_mult"] == pytest.approx(1.25)
    assert "j_popcorn" not in by_k  # 4 - 4 <= 0 expired
    assert by_k["j_turtle_bean"].ability["h_size"] == 1 and s_win.hand_size == 12
    assert by_k["j_jolly"].perish_tally == 0 and by_k["j_jolly"].debuff is True
    assert by_k["j_swashbuckler"].ability["mult"] == sum(j.sell_cost for j in s_win.jokers if j.key != "j_swashbuckler")
    # Input immutability
    assert st.jokers[0].ability["mult"] == 5.0 and st.jokers[3].sell_cost == 4 and st.hands["Pair"].level == 4

    # 3. blind_win_blue_seal_branch (+ Mime + Constellation; None when slots full)
    st_bs = base_state(ante=4, money=20, stake=8, state_name="BLIND_SELECT")
    st_bs.full_deck[0] = make_card("King", "Spades", seal="Blue", sort_id=st_bs.full_deck[0].sort_id)
    st_bs.jokers = [
        make_joker("j_mime", index=1, sort_id=1),
        make_joker("j_constellation", index=2, sort_id=2, ability={"x_mult": 1.0}),
    ]
    st_bs.consumable_slots = 2
    sw_bs = apply_blind_win_transition(st_bs, "Small", 1.0)
    res_bs = blind_win_blue_seal_branch(st_bs, sw_bs)
    assert res_bs is not None
    p_bs, s_bs = res_bs
    assert 0.35 < p_bs < 0.50
    assert s_bs.hands["Pair"].level == sw_bs.hands["Pair"].level + 2  # 1 + 1 Mime
    assert s_bs.jokers[1].ability["x_mult"] == pytest.approx(1.2)
    st_bs_full = copy.copy(st_bs)
    st_bs_full.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_death", set="Tarot", name="Death"),
        ConsumableCard(index=2, sort_id=2, key="c_chariot", set="Tarot", name="The Chariot"),
    ]
    assert blind_win_blue_seal_branch(st_bs_full, sw_bs) is None

    # 4. _boss_rr_min_cash, _boss_rr_feasible & _preview_boss_reroll_future
    st_dc = base_state(ante=8, money=6, stake=8, state_name="SHOP")
    st_dc.vouchers = ["v_directors_cut"]
    assert _boss_rr_min_cash(st_dc, "Boss", 2.0) == 10
    assert _boss_rr_feasible(st_dc, "Boss", 2.0) is False
    # Big blind (0 rentals, hs=2 -> Big pays >=$5) -> min_cash <= 5 -> feasible at $6!
    mc_big = _boss_rr_min_cash(st_dc, "Big", 2.0)
    assert 0 <= mc_big <= 6 and _boss_rr_feasible(st_dc, "Big", 2.0) is True
    # Big blind with 2 Rentals (-$6/rnd, hs=1.5 -> eff 1 -> Big pays -$1) -> min_cash == 11 -> infeasible at $6!
    st_rent = copy.copy(st_dc)
    st_rent.jokers = [make_joker("j_joker", index=1, sort_id=1, rental=True), make_joker("j_jolly", index=2, sort_id=2, rental=True)]
    assert _boss_rr_min_cash(st_rent, "Big", 1.5) == 11 and _boss_rr_feasible(st_rent, "Big", 1.5) is False
    # Credit Card shifts floor by -$20
    st_cc = copy.copy(st_dc)
    st_cc.bankrupt_at = -20
    assert _boss_rr_min_cash(st_cc, "Boss", 2.0) == -10 and _boss_rr_feasible(st_cc, "Boss", 2.0) is True
    # _preview_boss_reroll_future works even below $10 cash (for future Small/Big shop previews)
    sp_rr = _preview_boss_reroll_future(st_dc, "bl_hook")
    assert sp_rr is not None and sp_rr.money == -4 and sp_rr.boss_rerolled is True
    assert sp_rr.blind_choices["Boss"]["key"] == "bl_hook"
    assert _preview_boss_reroll_future(sp_rr, "bl_ox") is None  # already rerolled without v_retcon
    sp_rr.vouchers = ["v_directors_cut", "v_retcon"]
    assert _preview_boss_reroll_future(sp_rr, "bl_ox") is not None


def test_w11_block6_expand_visible_followup() -> None:
    """Wave 2A Block 6: expand_visible_followup covers vouchers, open/swap jokers, consumables, playing cards, affordability."""
    from balatro_ai.solver_v2.transitions import expand_visible_followup

    st = base_state(ante=3, money=12, stake=8, state_name="SHOP")
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2), make_joker("j_blueprint", index=2, sort_id=2, eternal=True, sell_cost=5)]
    st.joker_slots = 2
    v_aff = ShopItem(index=1, sort_id=10, key="v_grabber", set="Voucher", name="Grabber", cost=10)
    v_exp = ShopItem(index=2, sort_id=11, key="v_antimatter", set="Voucher", name="Antimatter", cost=15)
    j_aff = ShopItem(index=1, sort_id=20, key="j_cavendish", set="Joker", name="Cavendish", cost=4)
    c_pl = ShopItem(index=2, sort_id=21, key="c_mercury", set="Planet", name="Mercury", cost=3)
    c_hd = ShopItem(index=3, sort_id=22, key="c_chariot", set="Tarot", name="The Chariot", cost=3)
    pc_it = ShopItem(index=4, sort_id=23, key="m_steel", set="Enhanced", name="King of Spades", cost=4, card=make_card("King", "Spades", enhancement="m_steel"))

    out = expand_visible_followup(st, [j_aff, c_pl, c_hd, pc_it], [v_aff, v_exp])
    labels = [lbl for lbl, _ in out]
    assert "voucher v_grabber" in labels and "voucher v_antimatter" not in labels
    assert "swap j_joker->j_cavendish" in labels
    assert not any("j_blueprint->" in lbl for lbl in labels)  # eternal never swapped
    assert "use c_mercury" in labels and "hold c_chariot" in labels and "buy card King of Spades" in labels


def test_w11_block7_qmc1_qmc2_variance_and_unbiasedness() -> None:
    """Wave 2A Block 7: QMC1 consumable deck queue + QMC2 5-role Bresenham joker queue, 6-cell stickers, shifted u_ed."""
    import random
    from balatro_ai.sim.catalog import JOKERS_BY_RARITY
    from balatro_ai.solver_v2.transitions import (
        _JOKER_ROLE,
        _build_strat_jqueue,
        _strat,
        _strat_stickers_by_rar,
        sample_booster_outcomes,
        sample_shop_refreshes,
    )

    # 1. QMC1: Arcana & Spectral packs have zero within-pack duplicates and exact full-cycle coverage across draws
    st = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    arc = ShopItem(index=1, sort_id=501, key="p_arcana_mega_1", set="Booster", name="Mega Arcana Pack", cost=8, choose=2, extra=5)
    out_a = sample_booster_outcomes(st, arc, n_draws=11)  # 55 cards over 22 Tarots -> each tarot appears 2 or 3 times!
    assert math.isclose(sum(w for w, _ in out_a), 1.0, abs_tol=1e-9)
    counts_a: Dict[str, int] = {}
    for _, cards in out_a:
        keys = [c["key"] for c in cards]
        assert len(keys) == len(set(keys)), f"Within-pack Arcana duplicate: {keys}"
        for k in keys:
            counts_a[k] = counts_a.get(k, 0) + 1
    assert len(counts_a) == 22 and min(counts_a.values()) >= 2 and max(counts_a.values()) <= 3

    spec = ShopItem(index=2, sort_id=502, key="p_spectral_mega_1", set="Booster", name="Mega Spectral Pack", cost=8, choose=2, extra=4)
    out_s = sample_booster_outcomes(st, spec, n_draws=8)  # 32 cards over 16 non-Soul/BH spectrals -> exact 2 each!
    counts_s: Dict[str, int] = {}
    for _, cards in out_s:
        keys = [c["key"] for c in cards]
        assert len(keys) == len(set(keys))
        for k in keys:
            counts_s[k] = counts_s.get(k, 0) + 1
    assert len(counts_s) == 16 and set(counts_s.values()) == {2}

    # 2. QMC2: 5-role Bresenham _build_strat_jqueue preserves exact set without duplicates and balances roles
    commons = list(JOKERS_BY_RARITY[1])
    q = _build_strat_jqueue(commons, random.Random(42))
    assert len(q) == len(commons) and set(q) == set(commons)
    # First 15 commons should cover >= 4 distinct semantic roles
    assert len({_JOKER_ROLE[k] for k in q[:15]}) >= 4

    # 3. QMC2: Per-rarity 6-cell sticker stratification matches exact (40/30/30 x 70/30) rates within each rarity
    u_r = _strat(100, random.Random(99))
    st_p = _strat_stickers_by_rar(u_r, seed=777)
    r1_pairs = [st_p[i] for i, u in enumerate(u_r) if u < 0.70]  # 70 commons
    assert len(r1_pairs) == 70
    et_cnt = sum(1 for uep, _ in r1_pairs if uep > 0.70)
    pe_cnt = sum(1 for uep, _ in r1_pairs if 0.40 < uep <= 0.70)
    rt_cnt = sum(1 for _, urt in r1_pairs if urt > 0.70)
    assert abs(et_cnt / 70.0 - 0.30) <= 0.03
    assert abs(pe_cnt / 70.0 - 0.30) <= 0.03
    assert abs(rt_cnt / 70.0 - 0.30) <= 0.03

    # 4. QMC2: Buffoon/Shop u_ed shift=True produces Polychrome/Negative over seeds while _strat default stays shift=False
    assert sorted(_strat(16, random.Random(7))) == [(i + 0.5) / 16 for i in range(16)]
    buf = ShopItem(index=1, sort_id=503, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4)
    rare_eds = set()
    for r in range(1, 120):
        st.round = r
        for _, cards in sample_booster_outcomes(st, buf, n_draws=8):
            for c in cards:
                if c["edition"] in ("polychrome", "negative"):
                    rare_eds.add(c["edition"])
        if rare_eds == {"polychrome", "negative"}:
            break
    assert rare_eds == {"polychrome", "negative"}, f"Shifted u_ed must emit Polychrome & Negative, got {rare_eds}"
    # Shop refreshes also emit without error and remain deterministic
    sh1 = sample_shop_refreshes(st, n_draws=20)
    assert sh1 == sample_shop_refreshes(st, n_draws=20) and math.isclose(sum(w for w, _ in sh1), 1.0, abs_tol=1e-9)









