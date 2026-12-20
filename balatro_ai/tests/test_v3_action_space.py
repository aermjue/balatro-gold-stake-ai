"""Unit tests for V3 canonical macro action space, feature encoder, and transposition keys."""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
from typing import Set

import numpy as np
import pytest

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, PlayingCard, ShopItem
from balatro_ai.solver_v2.fast_sim import CombatStats
from balatro_ai.solver_v2.features import CONS_VOCAB, CONS_VOCAB_SIZE, JOKER_VOCAB, JOKER_VOCAB_SIZE
from balatro_ai.solver_v2.transitions import BlindDecision, ConsumableAction, ShopDecision, _state_sig
from balatro_ai.solver_v3 import action_space as asp
from balatro_ai.solver_v3.action_space import (
    ACT_INTS,
    ACT_NUMS,
    ACT_TYPE_MAP,
    A_MAX,
    BOOSTER_KIND_MAP,
    DEC_CTX_DIM,
    ED_ID_MAP,
    ENH_ID_MAP,
    HAND_ID_MAP,
    N_ACT_TYPES,
    N_BOOSTER_KINDS,
    N_EDITIONS,
    N_ENH,
    N_HAND_IDS,
    N_RARITIES,
    N_SEALS,
    N_STICKERS,
    N_SUITS,
    N_TAGS,
    N_VOUCHERS,
    RAR_ID_MAP,
    SEAL_ID_MAP,
    STK_ID_MAP,
    SUIT_ID_MAP,
    TAG_ID_MAP,
    VOUCHER_ID_MAP,
    ActionSlot,
    encode_decision_and_actions,
    enumerate_macro_actions,
    find_exit_slot_idx,
    pack_cards_sig,
    shop_shelf_sig,
    tree_state_sig,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MOD_PATH = _REPO_ROOT / "balatro_ai/solver_v3/action_space.py"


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


def _assert_act_ints_in_bounds(act_ints: np.ndarray) -> None:
    limits = [
        N_ACT_TYPES, JOKER_VOCAB_SIZE, N_EDITIONS, N_RARITIES, N_STICKERS,
        CONS_VOCAB_SIZE, N_VOUCHERS, N_BOOSTER_KINDS, N_TAGS, N_ENH,
        N_SEALS, N_SUITS, 9, 5, N_HAND_IDS, 16,
    ]
    assert act_ints.shape == (A_MAX, ACT_INTS)
    assert act_ints.dtype == np.int32
    for col, lim in enumerate(limits):
        vals = act_ints[:, col]
        assert int(vals.min()) >= 0, f"col {col} negative: {vals.min()}"
        assert int(vals.max()) < lim, f"col {col} out of bounds: {vals.max()} >= {lim}"


def test_zero_legacy_imports_and_loc_cap() -> None:
    assert _MOD_PATH.exists()
    lines = _MOD_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 400, f"action_space.py exceeded 400 LOC ({len(lines)})"
    mods = _imported_modules(_MOD_PATH)
    for mod in mods:
        for bad in ("balatro_ai.solver", "balatro_ai.train"):
            assert mod != bad and not mod.startswith(bad + "."), f"Forbidden import: {mod}"


def test_pinned_constants_and_vocab_maps() -> None:
    assert (A_MAX, DEC_CTX_DIM, ACT_INTS, ACT_NUMS) == (32, 16, 16, 24)
    assert (N_ACT_TYPES, N_VOUCHERS, N_BOOSTER_KINDS, N_TAGS) == (18, 33, 6, 25)
    expected_acts = [
        "PAD", "next_round", "reroll", "buy_joker", "swap_joker", "buy_voucher",
        "buy_booster", "buy_and_use_cons", "hold_cons", "buy_playing_card",
        "use_held_cons", "sell_held_cons", "sell_joker", "pack_select",
        "pack_skip", "select_blind", "skip_blind", "reroll_boss",
    ]
    for idx, name in enumerate(expected_acts):
        assert ACT_TYPE_MAP[name] == idx
    assert len(ACT_TYPE_MAP) == N_ACT_TYPES
    assert len(VOUCHER_ID_MAP) == N_VOUCHERS - 1 and set(VOUCHER_ID_MAP.values()) == set(range(1, N_VOUCHERS))
    assert BOOSTER_KIND_MAP == {"Arcana": 1, "Celestial": 2, "Standard": 3, "Buffoon": 4, "Spectral": 5}
    assert len(TAG_ID_MAP) == N_TAGS - 1 and set(TAG_ID_MAP.values()) == set(range(1, N_TAGS))
    assert set(ENH_ID_MAP.values()) == set(range(1, 9))
    assert set(SEAL_ID_MAP.values()) == set(range(1, 5))
    assert set(SUIT_ID_MAP.values()) == set(range(1, 5))
    assert ED_ID_MAP == {"foil": 1, "holo": 2, "polychrome": 3, "negative": 4}
    assert RAR_ID_MAP == {1: 1, 2: 2, 3: 3, 4: 4}
    assert STK_ID_MAP == {"none": 0, "eternal": 1, "perishable": 2, "rental": 4, "debuff": 8}
    assert set(HAND_ID_MAP.values()) == set(range(1, 13))


def test_shop_unified_enumeration_and_visibility() -> None:
    st = base_state(ante=2, money=12, stake=8, state_name="SHOP")
    st.reroll_cost = 5
    st.joker_slots = 5
    st.consumable_slots = 2
    st.jokers = [
        make_joker("j_joker", index=1, sort_id=101, sell_cost=2),
        make_joker("j_perkeo", index=2, sort_id=102, sell_cost=10),
        make_joker("j_invisible", index=3, sort_id=103, sell_cost=5, ability={"invis_rounds": 2, "extra": 2}),
    ]
    st.consumables = [
        ConsumableCard(index=1, sort_id=201, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=202, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=301, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
        ShopItem(index=2, sort_id=302, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=20, choose=2, extra=4),
    ]
    st.shop_vouchers = [
        ShopItem(index=1, sort_id=311, key="v_seed_money", set="Voucher", name="Seed Money", cost=10),
        ShopItem(index=2, sort_id=312, key="v_antimatter", set="Voucher", name="Antimatter", cost=25),
    ]
    pcard = make_card("Ace", "Spades", enhancement="m_steel", seal="Blue", edition="foil")
    st.shop_jokers = [
        ShopItem(index=1, sort_id=401, key="j_greedy_joker", set="Joker", name="Greedy Joker", cost=5, rarity=1, edition="holo"),
        ShopItem(index=2, sort_id=402, key="j_blueprint", set="Joker", name="Blueprint", cost=30, rarity=3),
        ShopItem(index=3, sort_id=403, key="c_hermit", set="Tarot", name="The Hermit", cost=3),
        ShopItem(index=4, sort_id=404, key="m_steel", set="Enhanced", name="Ace of Spades", cost=4, card=pcard),
    ]

    prot_in = {"c_death": 1}
    st_snap = copy.deepcopy(st)
    slots = enumerate_macro_actions(st, bought_keys={"j_joker"}, prot_cons=prot_in)

    assert prot_in == {"c_death": 1}
    assert st.money == st_snap.money and len(st.jokers) == len(st_snap.jokers)
    assert len(slots) <= A_MAX
    assert len({s.key for s in slots}) == len(slots)
    assert [s.slot_idx for s in slots] == list(range(len(slots)))
    assert find_exit_slot_idx(slots) == 0

    by_key = {s.key: s for s in slots}
    # Perkeo with 2 distinct consumables -> next_round is stochastic with 2 branches
    nr = by_key["next_round"]
    assert nr.legal and nr.visible and nr.is_chance
    assert nr.branches is not None and len(nr.branches) == 2
    assert isinstance(nr.decision, ShopDecision) and nr.decision.action == "next_round"

    # Reroll affordable at $12 vs $5
    assert by_key["reroll"].legal and by_key["reroll"].visible and by_key["reroll"].is_chance

    # Boosters: affordable + unaffordable both visible
    assert by_key["buy_booster:1:p_arcana_normal_1"].legal and by_key["buy_booster:1:p_arcana_normal_1"].is_chance
    assert not by_key["buy_booster:2:p_buffoon_mega_1"].legal and by_key["buy_booster:2:p_buffoon_mega_1"].visible

    # Vouchers: affordable + unaffordable both visible
    assert by_key["buy_voucher:1:v_seed_money"].legal and by_key["buy_voucher:1:v_seed_money"].next_state is not None
    assert not by_key["buy_voucher:2:v_antimatter"].legal and by_key["buy_voucher:2:v_antimatter"].visible

    # Jokers: affordable direct buy + unaffordable visible Blueprint
    assert by_key["buy_joker:1:j_greedy_joker"].legal
    assert not by_key["buy_joker:2:j_blueprint"].legal and by_key["buy_joker:2:j_blueprint"].visible

    # Consumable: Hermit can buy_and_use (and hold_cons since money<20 & Perkeo, though cons_slots=2 is full -> only buy_and_use!)
    assert by_key["buy_use_cons:3:c_hermit"].legal

    # Playing card
    assert by_key["buy_card:4:m_steel"].legal and by_key["buy_card:4:m_steel"].act_type == ACT_TYPE_MAP["buy_playing_card"]

    # Held consumables: Mercury can use & sell; Death is protected by prot_cons so NOT sellable
    assert by_key["use_cons:0:c_mercury"].legal
    assert by_key["sell_cons:0:c_mercury"].legal
    assert "sell_cons:1:c_death" not in by_key

    # Owned jokers: j_joker skipped due to bought_keys; j_invisible ready with 2 remaining jokers -> is_chance=True with 2 branches!
    assert "sell_joker:0:j_joker" not in by_key
    invis = by_key["sell_joker:2:j_invisible"]
    assert invis.legal and invis.is_chance and invis.branches is not None and len(invis.branches) == 2


def test_shop_full_slots_swaps_unaffordable_and_afford_cons_swap() -> None:
    st = base_state(ante=3, money=2, stake=8, state_name="SHOP")
    st.reroll_cost = 5
    st.joker_slots = 2
    st.jokers = [
        make_joker("j_joker", index=1, sort_id=11, sell_cost=3, eternal=False),
        make_joker("j_banner", index=2, sort_id=12, sell_cost=4, eternal=True),
    ]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=501, key="j_constellation", set="Joker", name="Constellation", cost=5, rarity=2),
        ShopItem(index=2, sort_id=502, key="j_photograph", set="Joker", name="Photograph", cost=2, rarity=1, edition="negative"),
        ShopItem(index=3, sort_id=503, key="c_mercury", set="Planet", name="Mercury", cost=4),
    ]
    slots = enumerate_macro_actions(st)
    by_key = {s.key: s for s in slots}

    # Unaffordable reroll still visible
    assert not by_key["reroll"].legal and by_key["reroll"].visible

    # Full slots + $2 -> selling j_joker (+$3 => $5) affords j_constellation ($5)
    sw = by_key["swap_joker:0->1:j_constellation"]
    assert sw.legal and sw.act_type == ACT_TYPE_MAP["swap_joker"]
    assert sw.decision.action == "sell_joker" and sw.decision.buy_after_sell_key == "j_constellation"
    assert sw.decision.buy_after_sell_sort_id == 501
    # Eternal victim j_banner cannot be swapped
    assert "swap_joker:1->1:j_constellation" not in by_key

    # Negative shop joker fits even with full slots!
    assert by_key["buy_joker:2:j_photograph"].legal

    # Afford-swap for targetless shop consumable c_mercury ($4 vs $2 + $3 sell)
    sw_c = by_key["swap_use_cons:0->3:c_mercury"]
    assert sw_c.legal and sw_c.act_type == ACT_TYPE_MAP["swap_joker"]
    assert getattr(sw_c.decision, "buy_after_sell_use", False) is True

    # All-eternal full-slots shop still exposes shelf joker as visible=True, legal=False
    st2 = copy.deepcopy(st)
    st2.jokers[0].eternal = True
    st2.jokers[0].can_sell = False
    slots2 = enumerate_macro_actions(st2)
    by_key2 = {s.key: s for s in slots2}
    assert "buy_joker:1:j_constellation" in by_key2
    assert not by_key2["buy_joker:1:j_constellation"].legal and by_key2["buy_joker:1:j_constellation"].visible


def test_shop_a_max_32_cap_and_victim_priority() -> None:
    st = base_state(ante=4, money=25, stake=8, state_name="SHOP")
    st.joker_slots = 5
    st.consumable_slots = 2
    st.jokers = [
        make_joker("j_blueprint", index=1, sort_id=1, sell_cost=5),
        make_joker("j_joker", index=2, sort_id=2, sell_cost=2, debuff=True),
        make_joker("j_constellation", index=3, sort_id=3, sell_cost=4),
        make_joker("j_diet_cola", index=4, sort_id=4, sell_cost=3),
        make_joker("j_banner", index=5, sort_id=5, sell_cost=1, rental=True),
    ]
    st.consumables = [
        ConsumableCard(index=1, sort_id=51, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=52, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=61, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
        ShopItem(index=2, sort_id=62, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=3),
    ]
    st.shop_vouchers = [
        ShopItem(index=1, sort_id=71, key="v_overstock_norm", set="Voucher", name="Overstock", cost=10),
        ShopItem(index=2, sort_id=72, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10),
    ]
    # 5 full-slot jokers x 5 owned victims = 25 swap pairs + 16 core actions = 41 > A_MAX(32)
    st.shop_jokers = [
        ShopItem(index=k, sort_id=80 + k, key=jk, set="Joker", name=jk, cost=5, rarity=1)
        for k, jk in enumerate(["j_sly", "j_wily", "j_clever", "j_devious", "j_crafty"], start=1)
    ]

    slots = enumerate_macro_actions(st)
    assert len(slots) == A_MAX
    assert len({s.key for s in slots}) == A_MAX

    # All core actions must be retained before swaps
    keys = {s.key for s in slots}
    for must_have in (
        "next_round", "reroll",
        "buy_booster:1:p_arcana_normal_1", "buy_booster:2:p_celestial_normal_1",
        "buy_voucher:1:v_overstock_norm", "buy_voucher:2:v_clearance_sale",
        "use_cons:0:c_mercury", "sell_cons:0:c_mercury",
        "use_cons:1:c_hermit", "sell_cons:1:c_hermit",
        "sell_joker:0:j_blueprint", "sell_joker:1:j_joker", "sell_joker:4:j_banner",
    ):
        assert must_have in keys

    swap_slots = [s for s in slots if s.act_type == ACT_TYPE_MAP["swap_joker"]]
    assert len(swap_slots) > 0
    # Priority victims (debuffed idx=1, rental idx=4, diet_cola idx=3) must precede rare non-debuffed idx=0
    first_victims = [s.meta["victim_idx"] for s in swap_slots[:10]]
    assert set(first_victims).issubset({1, 3, 4})


def test_shop_hand_only_tarots_preview_and_allow_sells_flag() -> None:
    st = base_state(ante=2, money=15, stake=8, state_name="SHOP")
    st.jokers = [make_joker("j_joker", index=1, sort_id=11, sell_cost=2)]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=21, key="c_justice", set="Tarot", name="Justice", cost=3),
        ShopItem(index=2, sort_id=22, key="c_death", set="Tarot", name="Death", cost=3),
    ]
    slots = enumerate_macro_actions(st, allow_sells=False)
    by_key = {s.key: s for s in slots}
    assert not any(s.act_type == ACT_TYPE_MAP["sell_joker"] for s in slots)
    # Justice held directly in consumables
    j_slot = by_key["hold_cons:1:c_justice"]
    assert j_slot.legal and j_slot.next_state is not None
    assert any(c.key == "c_justice" for c in j_slot.next_state.consumables)
    # Death uses hand preview (does not require non-empty hand)
    d_slot = by_key["hold_cons:2:c_death"]
    assert d_slot.legal and (d_slot.next_state is not None or d_slot.branches is not None)


def test_pack_enumeration_buffoon_swap_and_fool_cons_prep() -> None:
    # Case 1: Full-slots Buffoon pack -> pack_select legal=False, visible=True + sell_joker prep
    st_buf = base_state(ante=2, money=10, stake=8, state_name="BUFFOON_PACK")
    st_buf.pack_type = "p_buffoon_normal_1"
    st_buf.pack_choices_left = 1
    st_buf.joker_slots = 1
    st_buf.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2)]
    st_buf.pack_cards = [
        {"index": 1, "key": "j_constellation", "set": "Joker", "name": "Constellation", "rarity": 2, "cost": 6, "can_select": False},
        {"index": 2, "key": "j_photograph", "set": "Joker", "name": "Photograph", "rarity": 1, "cost": 5, "edition": "negative", "can_select": True},
    ]
    slots_b = enumerate_macro_actions(st_buf)
    assert find_exit_slot_idx(slots_b) == 0
    by_kb = {s.key: s for s in slots_b}
    assert by_kb["pack_skip"].legal and isinstance(by_kb["pack_skip"].decision, ConsumableAction)
    assert not by_kb["pack_select:1:j_constellation"].legal and by_kb["pack_select:1:j_constellation"].visible
    assert by_kb["pack_select:2:j_photograph"].legal
    assert by_kb["sell_joker:0:j_joker"].legal and by_kb["sell_joker:0:j_joker"].decision.action == "sell_joker"

    # Case 2: Arcana pack with empty hand + full consumables + c_fool + c_death
    st_arc = base_state(ante=2, money=10, stake=8, state_name="TAROT_PACK")
    st_arc.pack_type = "p_arcana_normal_1"
    st_arc.pack_choices_left = 1
    st_arc.consumable_slots = 1
    st_arc.last_tarot_planet = "c_hermit"
    st_arc.consumables = [
        ConsumableCard(index=1, sort_id=9, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
    ]
    st_arc.pack_cards = [
        {"index": 1, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": False},
        {"index": 2, "key": "c_death", "set": "Tarot", "name": "Death", "can_select": True},
    ]
    slots_a = enumerate_macro_actions(st_arc)
    by_ka = {s.key: s for s in slots_a}
    assert by_ka["pack_select:2:c_death"].legal
    assert by_ka["use_cons:0:c_mercury"].legal and by_ka["use_cons:0:c_mercury"].decision.action == "use_consumable"
    assert by_ka["sell_cons:0:c_mercury"].legal and by_ka["sell_cons:0:c_mercury"].decision.action == "sell_consumable"


def test_blind_select_enumeration_small_and_boss_reroll() -> None:
    # Small blind with Orbital Tag
    st_sm = base_state(ante=2, money=10, stake=8, state_name="BLIND_SELECT")
    st_sm.blind_on_deck = "Small"
    st_sm.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 1000, "tag_key": "tag_orbital", "orbital_hand": "Pair"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 1500, "tag_key": "tag_economy"},
        "Boss": {"state": "Upcoming", "key": "bl_plant", "chips_needed": 2000},
    }
    slots_sm = enumerate_macro_actions(st_sm)
    assert find_exit_slot_idx(slots_sm) == 0
    assert len(slots_sm) == 2
    assert slots_sm[0].act_type == ACT_TYPE_MAP["select_blind"] and isinstance(slots_sm[0].decision, BlindDecision)
    assert slots_sm[1].act_type == ACT_TYPE_MAP["skip_blind"] and slots_sm[1].is_chance
    assert slots_sm[1].meta["tag_key"] == "tag_orbital"
    assert slots_sm[1].meta["target_hand_idx"] == HAND_ID_MAP["Pair"]

    # Boss blind with Director's Cut affordable vs unaffordable
    st_boss = base_state(ante=3, money=15, stake=8, state_name="BLIND_SELECT")
    st_boss.blind_on_deck = "Boss"
    st_boss.vouchers = ["v_directors_cut"]
    st_boss.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small"},
        "Big": {"state": "Defeated", "key": "bl_big"},
        "Boss": {"state": "Select", "key": "bl_plant", "chips_needed": 6400},
    }
    slots_b1 = enumerate_macro_actions(st_boss)
    assert len(slots_b1) == 2
    rr1 = slots_b1[1]
    assert rr1.act_type == ACT_TYPE_MAP["reroll_boss"] and rr1.legal and rr1.visible and rr1.is_chance
    assert rr1.branches is not None and len(rr1.branches) > 1

    st_boss.money = 4
    slots_b2 = enumerate_macro_actions(st_boss)
    assert len(slots_b2) == 2
    assert not slots_b2[1].legal and slots_b2[1].visible

    # Already rerolled with DC only -> hidden; with Retcon -> legal again at $15
    st_boss.money = 15
    st_boss.boss_rerolled = True
    assert len(enumerate_macro_actions(st_boss)) == 1
    st_boss.vouchers.append("v_retcon")
    slots_b3 = enumerate_macro_actions(st_boss)
    assert len(slots_b3) == 2 and slots_b3[1].legal


def test_feature_encoder_shapes_ranges_finiteness_and_values() -> None:
    st = base_state(ante=3, money=25, stake=8, state_name="SHOP")
    st.reroll_cost = 5
    st.free_rerolls = 1
    st.joker_slots = 2
    st.bankrupt_at = -20  # Credit Card debt test
    st.jokers = [make_joker("j_credit_card", index=1, sort_id=1, sell_cost=2, eternal=True)]
    pcard = make_card("King", "Hearts", enhancement="m_glass", seal="Red", edition="polychrome")
    st.shop_jokers = [
        ShopItem(index=1, sort_id=10, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1, perishable=True, rental=True),
        ShopItem(index=2, sort_id=11, key="c_jupiter", set="Planet", name="Jupiter", cost=3),
        ShopItem(index=3, sort_id=12, key="m_glass", set="Enhanced", name="King of Hearts", cost=30, card=pcard),
    ]
    st.shop_boosters = [ShopItem(index=1, sort_id=20, key="p_celestial_mega_1", set="Booster", name="Mega Celestial Pack", cost=8, choose=2, extra=5)]
    st.shop_vouchers = [ShopItem(index=1, sort_id=30, key="v_seed_money", set="Voucher", name="Seed Money", cost=10)]
    st.consumables = [ConsumableCard(index=1, sort_id=40, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True)]

    slots = enumerate_macro_actions(st)
    combat = CombatStats(0.85, 5000.0, 7000.0, 2.0, 0.60, 8000.0, 10000.0, 0.4, 0.1, True, 3200.0, 6400.0)
    dv_in = [0.05, float("nan"), float("inf")] + [-0.02] * max(0, len(slots) - 3)
    dec_ctx, act_ints, act_nums = encode_decision_and_actions(st, slots, shop_steps=3, combat=combat, delta_v_fast=dv_in)

    assert dec_ctx.shape == (DEC_CTX_DIM,) and dec_ctx.dtype == np.float32
    assert act_nums.shape == (A_MAX, ACT_NUMS) and act_nums.dtype == np.float32
    assert np.isfinite(dec_ctx).all() and np.isfinite(act_nums).all()
    _assert_act_ints_in_bounds(act_ints)

    # Check dec_ctx exact slots
    assert dec_ctx[0] == 1.0 and dec_ctx[1] == 0.0 and dec_ctx[2] == 0.0
    assert dec_ctx[3] == 0.0  # free_rerolls=1 -> live_rc=0
    assert math.isclose(float(dec_ctx[4]), 1.0 / 3.0, rel_tol=1e-5)
    assert math.isclose(float(dec_ctx[11]), 0.3, rel_tol=1e-5)
    assert dec_ctx[12] == 1.0 and math.isclose(float(dec_ctx[13]), 0.85, rel_tol=1e-5)
    assert math.isclose(float(dec_ctx[14]), 0.60, rel_tol=1e-5) and dec_ctx[15] == 1.0

    by_idx = {s.key: s.slot_idx for s in slots}
    # Cavendish: fills last slot (1/2 -> 2/2), perishable+rental stickers, live_xmult > 0, crosses interest bracket ($25->$21)
    ci = by_idx["buy_joker:1:j_cavendish"]
    assert act_ints[ci, 0] == ACT_TYPE_MAP["buy_joker"]
    assert act_ints[ci, 1] == JOKER_VOCAB["j_cavendish"]
    assert act_ints[ci, 4] == (STK_ID_MAP["perishable"] | STK_ID_MAP["rental"])
    assert act_ints[ci, 15] == (1 | 2 | 4)  # legal | visible | is_shop_shelf
    assert act_nums[ci, 4] == 1.0  # crosses interest bracket
    assert act_nums[ci, 6] == 1.0  # fills_last_joker_slot
    assert act_nums[ci, 12] == 1.0 and act_nums[ci, 13] == 1.0  # perishable, rental
    assert act_nums[ci, 16] > 0.0  # live_xmult_log for Cavendish 3x

    # Jupiter: target_hand_idx == Flush
    ji = by_idx["buy_use_cons:2:c_jupiter"]
    assert act_ints[ji, 5] == CONS_VOCAB["c_jupiter"]
    assert act_ints[ji, 14] == HAND_ID_MAP["Flush"]

    # Playing card King of Hearts Glass Red Polychrome ($30 at $25 with Credit Card -> goes_negative!)
    ki = by_idx["buy_card:3:m_glass"]
    assert act_ints[ki, 2] == ED_ID_MAP["polychrome"]
    assert act_ints[ki, 9] == ENH_ID_MAP["m_glass"]
    assert act_ints[ki, 10] == SEAL_ID_MAP["Red"]
    assert act_ints[ki, 11] == SUIT_ID_MAP["Hearts"]
    assert act_nums[ki, 5] == 1.0  # goes_negative ($25 - $30 = -$5)
    assert math.isclose(float(act_nums[ki, 19]), 13.0 / 14.0, rel_tol=1e-5)
    assert act_nums[ki, 20] == 1.0 and act_nums[ki, 21] == 0.0

    # Mega Celestial Pack: booster_kind=2, choose/2=1.0, extra/5=1.0
    bi = by_idx["buy_booster:1:p_celestial_mega_1"]
    assert act_ints[bi, 7] == BOOSTER_KIND_MAP["Celestial"]
    assert act_nums[bi, 17] == 1.0 and act_nums[bi, 18] == 1.0

    # Voucher
    vi = by_idx["buy_voucher:1:v_seed_money"]
    assert act_ints[vi, 6] == VOUCHER_ID_MAP["v_seed_money"]

    # Held cons idx (1-based)
    hi = by_idx["use_cons:0:c_hermit"]
    assert act_ints[hi, 13] == 1

    # delta_v_fast handling: finite -> has_delta_v=1, NaN/Inf -> 0
    assert act_nums[0, 23] == 1.0 and math.isclose(float(act_nums[0, 22]), 0.05, rel_tol=1e-5)
    assert act_nums[1, 23] == 0.0 and act_nums[1, 22] == 0.0
    assert act_nums[2, 23] == 0.0 and act_nums[2, 22] == 0.0

    # Padded rows strictly zero
    assert (act_ints[len(slots):] == 0).all()
    assert (act_nums[len(slots):] == 0.0).all()


def test_pack_and_blind_feature_encoding_bounds() -> None:
    st_p = base_state(ante=2, money=10, stake=8, state_name="STANDARD_PACK")
    st_p.pack_type = "p_standard_normal_1"
    st_p.pack_choices_left = 1
    st_p.pack_cards = [
        {"index": 1, "set": "Default", "rank": "Ace", "rank_id": 14, "suit": "Spades", "enhancement": "none", "seal": "Blue", "can_select": True},
        {"index": 2, "set": "Enhanced", "rank": "5", "rank_id": 5, "suit": "Clubs", "enhancement": "m_stone", "can_select": True},
    ]
    sl_p = enumerate_macro_actions(st_p)
    dc_p, ai_p, an_p = encode_decision_and_actions(st_p, sl_p)
    _assert_act_ints_in_bounds(ai_p)
    assert np.isfinite(dc_p).all() and np.isfinite(an_p).all()
    assert dc_p[1] == 1.0 and dc_p[8] == 1.0  # PACK + Standard pack_kind_oh
    # Ace of Spades Blue Seal (slot 1)
    assert ai_p[1, 15] == (1 | 2 | 8)  # legal | visible | is_pack_card
    assert an_p[1, 21] == 1.0 and an_p[1, 20] == 0.0  # is_ace=1, is_face=0
    # Stone card (slot 2): rank_f=0
    assert ai_p[2, 9] == ENH_ID_MAP["m_stone"] and an_p[2, 19] == 0.0

    st_b = base_state(ante=2, money=10, stake=8, state_name="BLIND_SELECT")
    st_b.blind_on_deck = "Small"
    st_b.blind_choices = {"Small": {"state": "Select", "key": "bl_small", "chips_needed": 1000, "tag_key": "tag_negative"}}
    sl_b = enumerate_macro_actions(st_b)
    dc_b, ai_b, an_b = encode_decision_and_actions(st_b, sl_b)
    _assert_act_ints_in_bounds(ai_b)
    assert dc_b[2] == 1.0 and ai_b[1, 8] == TAG_ID_MAP["tag_negative"]


def test_two_level_transposition_signatures() -> None:
    st1 = base_state(ante=2, money=15, stake=8, state_name="SHOP")
    st1.shop_jokers = [ShopItem(index=1, sort_id=1, key="j_joker", set="Joker", name="Joker", cost=2)]
    st1.shop_boosters = [ShopItem(index=1, sort_id=2, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3)]

    st2 = copy.deepcopy(st1)
    dc: dict = {}
    assert tree_state_sig(st1, dc) == tree_state_sig(st2, dc)
    assert hash(tree_state_sig(st1, dc)) == hash(tree_state_sig(st2, dc))

    # Same owned state, different shop shelf -> _state_sig equal, tree_state_sig distinct!
    st2.shop_jokers = [ShopItem(index=1, sort_id=3, key="j_banner", set="Joker", name="Banner", cost=5)]
    assert _state_sig(st1, dc) == _state_sig(st2, dc)
    assert shop_shelf_sig(st1) != shop_shelf_sig(st2)
    assert tree_state_sig(st1, dc) != tree_state_sig(st2, dc)

    # Same owned state, different pack cards -> pack_cards_sig & tree_state_sig distinct!
    st3 = base_state(ante=2, money=15, stake=8, state_name="TAROT_PACK")
    st3.pack_type = "p_arcana_normal_1"
    st3.pack_choices_left = 1
    st3.pack_cards = [{"index": 1, "key": "c_hermit", "set": "Tarot", "can_select": True}]
    st4 = copy.deepcopy(st3)
    st4.pack_cards = [{"index": 1, "key": "c_temperance", "set": "Tarot", "can_select": True}]
    assert _state_sig(st3, dc) == _state_sig(st4, dc)
    assert pack_cards_sig(st3) != pack_cards_sig(st4)
    assert tree_state_sig(st3, dc) != tree_state_sig(st4, dc)

    # Different state_name -> different tree_state_sig
    st5 = copy.deepcopy(st1)
    st5.state_name = "BLIND_SELECT"
    assert tree_state_sig(st1, dc) != tree_state_sig(st5, dc)


def test_campfire_bypasses_prot_cons_and_bought_keys() -> None:
    st = base_state(ante=2, money=10, stake=8, state_name="SHOP")
    st.jokers = [
        make_joker("j_campfire", index=1, sort_id=1, sell_cost=4),
        make_joker("j_joker", index=2, sort_id=2, sell_cost=2),
    ]
    st.consumables = [
        ConsumableCard(index=1, sort_id=11, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2),
    ]
    by_k = {s.key: s for s in enumerate_macro_actions(st, bought_keys={"j_joker"}, prot_cons={"c_death": 1})}
    assert "sell_joker:1:j_joker" in by_k and by_k["sell_joker:1:j_joker"].legal
    assert "sell_cons:0:c_death" in by_k and by_k["sell_cons:0:c_death"].legal


def test_pack_ankh_multi_joker_and_fool_prep_non_full() -> None:
    # Multi-joker Spectral pack with c_ankh (slots not full) triggers sell_joker prep
    st_sp = base_state(ante=2, money=10, stake=8, state_name="SPECTRAL_PACK")
    st_sp.pack_type = "p_spectral_normal_1"
    st_sp.pack_choices_left = 1
    st_sp.joker_slots = 5
    st_sp.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2),
        make_joker("j_banner", index=2, sort_id=2, sell_cost=2),
    ]
    st_sp.pack_cards = [{"index": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "can_select": True}]
    by_ks = {s.key: s for s in enumerate_macro_actions(st_sp)}
    assert by_ks["pack_select:1:c_ankh"].legal and by_ks["pack_select:1:c_ankh"].is_chance
    assert "sell_joker:0:j_joker" in by_ks and "sell_joker:1:j_banner" in by_ks

    # Non-full consumables with c_fool in pack -> strong held cons (c_hermit, c_death w/ hand) usable before c_fool
    st_fl = base_state(ante=2, money=10, stake=8, state_name="TAROT_PACK")
    st_fl.pack_type = "p_arcana_normal_1"
    st_fl.pack_choices_left = 1
    st_fl.consumable_slots = 3
    st_fl.hand = [make_card("King", "Spades", index=1), make_card("2", "Hearts", index=2)]
    st_fl.consumables = [
        ConsumableCard(index=1, sort_id=21, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=22, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2),
    ]
    st_fl.pack_cards = [{"index": 1, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": False}]
    by_kf = {s.key: s for s in enumerate_macro_actions(st_fl)}
    assert by_kf["use_cons:0:c_hermit"].legal
    assert by_kf["use_cons:1:c_death"].legal and by_kf["use_cons:1:c_death"].decision.targets is not None
    # Not full consumables -> should NOT emit sell_held_cons
    assert "sell_cons:0:c_hermit" not in by_kf


def test_end_to_end_with_policy_value_net_cpu() -> None:
    from balatro_ai.solver_v2.value_model import BalatroValueNet
    from balatro_ai.solver_v3.policy_value_net import BalatroPolicyValueNet

    st_shop = base_state(ante=2, money=4, stake=8, state_name="SHOP")
    st_shop.shop_jokers = [
        ShopItem(index=1, sort_id=1, key="j_joker", set="Joker", name="Joker", cost=2),
        ShopItem(index=2, sort_id=2, key="j_blueprint", set="Joker", name="Blueprint", cost=10),
    ]
    st_pack = base_state(ante=2, money=10, stake=8, state_name="CELESTIAL_PACK")
    st_pack.pack_type = "p_celestial_normal_1"
    st_pack.pack_choices_left = 1
    st_pack.pack_cards = [{"index": 1, "key": "c_mercury", "set": "Planet", "name": "Mercury", "can_select": True}]
    st_blind = base_state(ante=2, money=10, stake=8, state_name="BLIND_SELECT")
    st_blind.blind_on_deck = "Small"
    st_blind.blind_choices = {"Small": {"state": "Select", "key": "bl_small", "chips_needed": 1000, "tag_key": "tag_economy"}}

    states = [st_shop, st_pack, st_blind]
    dcs, ais, ans, all_slots = [], [], [], []
    for s in states:
        sl = enumerate_macro_actions(s)
        dc, ai, an = encode_decision_and_actions(s, sl)
        dcs.append(dc); ais.append(ai); ans.append(an); all_slots.append(sl)

    vn = BalatroValueNet(d_model=64, nhead=4, dim_ff=128, num_layers=2)
    pv = BalatroPolicyValueNet(vn, num_pol_layers=1).eval()
    logits, q_prior, v_fast, v_shop = pv.score_policy_and_value(
        states, np.stack(dcs), np.stack(ais), np.stack(ans),
    )
    assert logits.shape == (3, A_MAX) and q_prior.shape == (3, A_MAX)
    assert v_fast.shape == (3,) and v_shop.shape == (3,)
    assert np.isfinite(logits).all() and np.isfinite(q_prior).all()
    assert np.isfinite(v_fast).all() and np.isfinite(v_shop).all()
    assert (v_fast >= 0.0).all() and (v_fast <= 1.0).all()
    assert (v_shop >= 0.0).all() and (v_shop <= 1.0).all()
    # Unaffordable Blueprint in st_shop must be masked to -1e4 while legal next_round is unmasked!
    bp_idx = next(s.slot_idx for s in all_slots[0] if s.key == "buy_joker:2:j_blueprint")
    assert logits[0, 0] > -100.0
    assert logits[0, bp_idx] <= -9999.0
    assert logits[0, len(all_slots[0])] <= -9999.0


def test_review_fix1_pack_kind_aliases_and_no_stale_shop_leak() -> None:
    assert asp._booster_kind_name("TAROT_PACK") == "Arcana"
    assert asp._booster_kind_name("PLANET_PACK") == "Celestial"

    st_t = base_state(ante=2, money=10, stake=8, state_name="TAROT_PACK")
    st_t.pack_type, st_t.pack_choices_left = "TAROT_PACK", 1
    st_t.pack_cards = []
    dc_t, _, _ = encode_decision_and_actions(st_t, enumerate_macro_actions(st_t))
    assert dc_t[1] == 1.0 and dc_t[6] == 1.0 and float(dc_t[6:11].sum()) == 1.0

    st_p = base_state(ante=2, money=10, stake=8, state_name="PLANET_PACK")
    st_p.pack_type, st_p.pack_choices_left = "PLANET_PACK", 1
    st_p.pack_cards = []
    dc_p, _, _ = encode_decision_and_actions(st_p, enumerate_macro_actions(st_p))
    assert dc_p[1] == 1.0 and dc_p[7] == 1.0 and float(dc_p[6:11].sum()) == 1.0

    # Stale pack_type must NOT leak into SHOP or BLIND_SELECT dec_ctx[6:11]
    st_shop = base_state(ante=2, money=10, stake=8, state_name="SHOP")
    st_shop.pack_type = "TAROT_PACK"
    dc_s, _, _ = encode_decision_and_actions(st_shop, enumerate_macro_actions(st_shop))
    assert dc_s[0] == 1.0 and float(dc_s[6:11].sum()) == 0.0

    st_bl = base_state(ante=2, money=10, stake=8, state_name="BLIND_SELECT")
    st_bl.pack_type = "p_buffoon_mega_1"
    dc_b, _, _ = encode_decision_and_actions(st_bl, enumerate_macro_actions(st_bl))
    assert dc_b[2] == 1.0 and float(dc_b[6:11].sum()) == 0.0


def test_review_fix2_perkeo_single_distinct_consumable_not_chance() -> None:
    st = base_state(ante=2, money=10, stake=8, state_name="SHOP")
    st.jokers = [make_joker("j_perkeo", index=1, sort_id=1, sell_cost=10)]
    st.consumables = [
        ConsumableCard(index=1, sort_id=11, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=12, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
    ]
    nr = enumerate_macro_actions(st)[0]
    assert nr.key == "next_round" and nr.legal and nr.visible
    assert not nr.is_chance and nr.branches is None and nr.next_state is not None
    assert len(nr.next_state.consumables) == 3 and nr.next_state.consumables[-1].edition == "negative"


def test_review_fix3_pack_card_refresh_and_invisible_frees_slot() -> None:
    # 1. Mega Buffoon Pack pick 1 of 2 removes picked card, reindexes, and refreshes can_select
    st_mega = base_state(ante=2, money=10, stake=8, state_name="BUFFOON_PACK")
    st_mega.pack_type, st_mega.pack_choices_left, st_mega.joker_slots = "p_buffoon_mega_1", 2, 1
    st_mega.pack_cards = [
        {"index": 1, "key": "j_joker", "set": "Joker", "name": "Joker", "rarity": 1, "cost": 2, "can_select": True},
        {"index": 2, "key": "j_banner", "set": "Joker", "name": "Banner", "rarity": 1, "cost": 5, "can_select": True},
        {"index": 3, "key": "j_photograph", "set": "Joker", "name": "Photograph", "rarity": 1, "cost": 5, "edition": "negative", "can_select": True},
    ]
    by_km = {s.key: s for s in enumerate_macro_actions(st_mega)}
    ns1 = by_km["pack_select:1:j_joker"].next_state
    assert ns1 is not None and ns1.pack_choices_left == 1
    assert [c["key"] for c in ns1.pack_cards] == ["j_banner", "j_photograph"]
    assert [c["index"] for c in ns1.pack_cards] == [1, 2]
    assert ns1.pack_cards[0]["can_select"] is False and ns1.pack_cards[1]["can_select"] is True
    # Input pack_cards unmutated
    assert len(st_mega.pack_cards) == 3 and st_mega.pack_cards[1]["can_select"] is True
    # Picking 2nd card closes pack cleanly
    by_km2 = {s.key: s for s in enumerate_macro_actions(ns1)}
    ns2 = by_km2["pack_select:2:j_photograph"].next_state
    assert ns2 is not None and ns2.pack_choices_left == 0 and ns2.pack_cards == [] and ns2.pack_type == ""

    # 2. PACK sell_joker refreshes can_select=True on previously blocked Buffoon Joker
    st_full = base_state(ante=2, money=10, stake=8, state_name="BUFFOON_PACK")
    st_full.pack_type, st_full.pack_choices_left, st_full.joker_slots = "p_buffoon_normal_1", 1, 1
    st_full.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2)]
    st_full.pack_cards = [{"index": 1, "key": "j_constellation", "set": "Joker", "name": "Constellation", "rarity": 2, "cost": 6, "can_select": False}]
    by_kf = {s.key: s for s in enumerate_macro_actions(st_full)}
    assert not by_kf["pack_select:1:j_constellation"].legal
    ns_sell = by_kf["sell_joker:0:j_joker"].next_state
    assert ns_sell is not None and ns_sell.pack_cards[0]["can_select"] is True
    assert st_full.pack_cards[0]["can_select"] is False
    assert {s.key: s for s in enumerate_macro_actions(ns_sell)}["pack_select:1:j_constellation"].legal

    # 3. PACK use_held_cons & sell_held_cons refresh c_fool can_select=True
    st_arc = base_state(ante=2, money=10, stake=8, state_name="TAROT_PACK")
    st_arc.pack_type, st_arc.pack_choices_left, st_arc.consumable_slots = "TAROT_PACK", 1, 1
    st_arc.last_tarot_planet = "c_temperance"
    st_arc.consumables = [ConsumableCard(index=1, sort_id=9, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True)]
    st_arc.pack_cards = [{"index": 1, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": False}]
    by_ka = {s.key: s for s in enumerate_macro_actions(st_arc)}
    assert by_ka["use_cons:0:c_hermit"].next_state.pack_cards[0]["can_select"] is True
    assert by_ka["sell_cons:0:c_hermit"].next_state.pack_cards[0]["can_select"] is True

    # 4. Multi-branch ready j_invisible must have frees_joker_slot == 0.0 (clone refills slot)
    st_inv = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_inv.joker_slots = 5
    st_inv.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2),
        make_joker("j_banner", index=2, sort_id=2, sell_cost=2),
        make_joker("j_invisible", index=3, sort_id=3, sell_cost=5, ability={"invis_rounds": 2, "extra": 2}),
    ]
    sl_inv = enumerate_macro_actions(st_inv)
    _, _, an_inv = encode_decision_and_actions(st_inv, sl_inv)
    by_ki = {s.key: s for s in sl_inv}
    inv_sl, jok_sl = by_ki["sell_joker:2:j_invisible"], by_ki["sell_joker:0:j_joker"]
    assert inv_sl.is_chance and inv_sl.next_state is None and inv_sl.branches is not None
    assert an_inv[inv_sl.slot_idx, 7] == 0.0  # frees_joker_slot == 0.0
    assert an_inv[jok_sl.slot_idx, 7] == 1.0  # normal sell frees a slot
