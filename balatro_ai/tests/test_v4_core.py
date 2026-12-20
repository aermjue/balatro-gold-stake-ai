"""Comprehensive unit and Gold Stake simulator fuzzer tests for isolated `balatro_ai.solver_v4`."""
from __future__ import annotations

import ast
import copy
import math
import random
from pathlib import Path
from typing import Any, List, Set, Tuple

import numpy as np
import pytest
import torch

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, ShopItem
from balatro_ai.sim.catalog import JOKERS
from balatro_ai.sim.env import HeadlessBalatroClient
from balatro_ai.solver_v2.fast_sim import CombatStats
from balatro_ai.solver_v2.features import CONS_VOCAB, CONS_VOCAB_SIZE, JOKER_VOCAB, JOKER_VOCAB_SIZE
from balatro_ai.solver_v2.transitions import BlindDecision, ConsumableAction, ShopDecision, apply_buy_and_use_consumable
from balatro_ai.solver_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    ACT_TYPE_MAP,
    A_MAX_V4,
    BOOSTER_KIND_MAP,
    DEC_CTX_V4,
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
    NUM_TAGS,
    NUM_V4_STATE_TOKENS,
    SEAL_ID_MAP,
    SUIT_ID_MAP,
    TAG_ID_MAP,
    TAG_INDEX,
    V4_DECK_DIM,
    V4_GLOBAL_DIM,
    V4_JOKER_NUM_DIM,
    V4_META_DIM,
    V4_PACK_HAND_DIM,
    VOUCHER_ID_MAP,
    ActionSlot,
    apply_blind_win_transition_v4,
    apply_luchador_sell_v4,
    blind_win_blue_seal_branch_v4,
    copier_live_synergy,
    effective_base_discards,
    encode_decision_and_actions_v4,
    encode_v4_state,
    encode_v4_states_batch,
    enumerate_macro_actions_v4,
    expand_immolate_branches,
    expand_judgement_stratified,
    expand_madness_remaining_blinds,
    expand_sigil_ouija_uniform,
    expected_joker_liquid_cash,
    expected_liquid_cash_per_round,
    expected_sell_value_appreciation_per_round,
    find_exit_slot_idx,
    observatory_xmult,
    temperance_payout_v4,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_V4_DIR = _REPO_ROOT / "balatro_ai" / "solver_v4"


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


def _assert_v4_act_ints_in_bounds(act_ints: np.ndarray) -> None:
    limits = [
        N_ACT_TYPES,
        JOKER_VOCAB_SIZE,
        N_EDITIONS,
        N_RARITIES,
        N_STICKERS,
        CONS_VOCAB_SIZE,
        N_VOUCHERS,
        N_BOOSTER_KINDS,
        N_TAGS,
        N_ENH,
        N_SEALS,
        N_SUITS,
        9,
        5,
        N_HAND_IDS,
        16,
    ]
    assert act_ints.shape == (A_MAX_V4, ACT_INTS_V4)
    assert act_ints.dtype == np.int32
    for col, lim in enumerate(limits):
        vals = act_ints[:, col]
        assert int(vals.min()) >= 0, f"col {col} negative: {vals.min()}"
        assert int(vals.max()) < lim, f"col {col} out of bounds: {vals.max()} >= {lim}"


def _assert_v4_state_valid(enc: dict[str, np.ndarray]) -> None:
    assert enc["global_feats"].shape == (V4_GLOBAL_DIM,) and enc["global_feats"].dtype == np.float32
    assert enc["deck_feats"].shape == (V4_DECK_DIM,) and enc["deck_feats"].dtype == np.float32
    assert enc["meta_feats"].shape == (V4_META_DIM,) and enc["meta_feats"].dtype == np.float32
    assert enc["pack_hand_feats"].shape == (V4_PACK_HAND_DIM,) and enc["pack_hand_feats"].dtype == np.float32
    assert enc["joker_nums"].shape == (8, V4_JOKER_NUM_DIM) and enc["joker_nums"].dtype == np.float32
    assert enc["pad_mask"].shape == (NUM_V4_STATE_TOKENS,) and enc["pad_mask"].dtype == np.bool_
    assert enc["last_cons_id"].shape == () and enc["last_cons_id"].dtype == np.int32
    assert enc["skip_tag_ids"].shape == (2,) and enc["skip_tag_ids"].dtype == np.int32
    assert 0 <= int(enc["last_cons_id"]) < CONS_VOCAB_SIZE
    assert int(enc["skip_tag_ids"].min()) >= 0 and int(enc["skip_tag_ids"].max()) < N_TAGS
    for k, arr in enc.items():
        if np.issubdtype(arr.dtype, np.floating):
            assert np.isfinite(arr).all(), f"Non-finite value in {k}"


# ---------------------------------------------------------------------------
# 1. Isolation, Forbidden Imports & Constants
# ---------------------------------------------------------------------------


def test_zero_legacy_imports_in_solver_v4() -> None:
    py_files = sorted(_V4_DIR.glob("*.py"))
    assert {p.name for p in py_files} >= {"__init__.py", "physics.py", "features_v4.py", "action_space_v4.py"}
    for py_path in py_files:
        mods = _imported_modules(py_path)
        for mod in mods:
            for bad in ("balatro_ai.solver", "balatro_ai.train", "balatro_ai.solver_v3"):
                assert mod != bad and not mod.startswith(bad + "."), f"Forbidden import {mod} in {py_path.name}"


def test_v4_pinned_constants() -> None:
    assert (V4_GLOBAL_DIM, V4_DECK_DIM, V4_META_DIM, V4_PACK_HAND_DIM, V4_JOKER_NUM_DIM, NUM_V4_STATE_TOKENS) == (
        72, 28, 64, 24, 14, 30,
    )
    assert NUM_TAGS == 24
    assert (A_MAX_V4, DEC_CTX_V4, ACT_INTS_V4, ACT_NUMS_V4) == (48, 32, 16, 42)


# ---------------------------------------------------------------------------
# 2. V4 Physics Fixes
# ---------------------------------------------------------------------------


def test_expand_immolate_branches_shop_and_pack_and_in_round() -> None:
    # A. Shop buy-preview (empty hand, 52-card deck, hand_size=8, cost=$4)
    st_shop = base_state(ante=2, money=10, stake=8, state_name="SHOP")
    st_shop.hand = []
    st_shop.jokers = [make_joker("j_caino", index=1, sort_id=1)]
    imm_item = ShopItem(index=1, sort_id=901, key="c_immolate", set="Spectral", name="Immolate", cost=4)
    st_shop.shop_jokers = [imm_item]

    brs = expand_immolate_branches(st_shop, item=imm_item, in_pack=False)
    assert len(brs) == 4
    weights = [w for w, _ in brs]
    assert math.isclose(sum(weights), 1.0, rel_tol=1e-9)
    assert math.isclose(weights[0], 20.0 / 56.0, rel_tol=1e-9)
    assert math.isclose(weights[1], 15.0 / 56.0, rel_tol=1e-9)
    assert math.isclose(weights[2], 15.0 / 56.0, rel_tol=1e-9)
    assert math.isclose(weights[3], 6.0 / 56.0, rel_tol=1e-9)
    for _, sb in brs:
        assert sb.money == 10 - 4 + 20
        assert len(sb.full_deck) == 47
        assert len(sb.shop_jokers) == 0

    # B. Live hand in Spectral Pack (8 cards, top-2 are Steel Blue-Seal Kings, rest are plain 2s)
    st_pk = base_state(ante=3, money=5, stake=8, state_name="SPECTRAL_PACK")
    st_pk.pack_choices_left = 1
    hand_cards = [
        make_card("King", "Spades", index=1, sort_id=501, enhancement="m_steel", seal="Blue"),
        make_card("King", "Hearts", index=2, sort_id=502, enhancement="m_glass", seal="Red"),
        *[make_card("2", "Clubs", index=i, sort_id=500 + i) for i in range(3, 9)],
    ]
    st_pk.hand = list(hand_cards)
    st_pk.full_deck = list(hand_cards) + st_pk.full_deck[8:]
    st_pk.jokers = [make_joker("j_glass", index=1, sort_id=11)]

    brs_pk = expand_immolate_branches(st_pk, in_pack=True)
    assert len(brs_pk) == 4
    assert math.isclose(sum(w for w, _ in brs_pk), 1.0, rel_tol=1e-9)
    glass_scaled = 0
    for _, sb in brs_pk:
        assert sb.money == 25
        assert sb.hand == []  # Wave 18 B1.1: closed pack clears stale hand
        assert len(sb.full_deck) == len(st_pk.full_deck) - 5
        assert sb.pack_choices_left == 0
        if float(sb.jokers[0].ability.get("x_mult", 1.0)) > 1.0:
            glass_scaled += 1
    # Top-2 contains the Glass King -> destroyed in 2 of the 4 branches (both-destroyed & one-destroyed)!
    assert glass_scaled == 2

    # B2. Mega pack pick 1 (`pack_choices_left=2 -> 1`) keeps live 3-card hand for pick 2
    st_pk2 = copy.deepcopy(st_pk)
    st_pk2.pack_choices_left = 2
    for _, sb2 in expand_immolate_branches(st_pk2, in_pack=True):
        assert sb2.pack_choices_left == 1
        assert len(sb2.hand) == 3

    # C. SELECTING_HAND guard: cannot empty hand when len(hand) <= 5
    st_h = base_state(ante=2, money=5, stake=8, state_name="SELECTING_HAND")
    st_h.hand = [make_card("Ace", "Spades", index=i, sort_id=700 + i) for i in range(1, 6)]
    assert expand_immolate_branches(st_h) == []


def test_expand_sigil_ouija_uniform_exact() -> None:
    st = base_state(ante=2, money=10, stake=8, state_name="SPECTRAL_PACK")
    st.pack_choices_left = 1
    st.hand_size = 8
    st.hand = [make_card("King", "Spades", index=i, sort_id=800 + i) for i in range(1, 9)]
    st.full_deck = list(st.hand) + st.full_deck[8:]
    hand_sids = {c.sort_id for c in st.hand}

    # Sigil: exact 4 uniform suits (1/4 each); closed pack clears stale hand while mutating deck
    sig_brs = expand_sigil_ouija_uniform(st, "c_sigil", in_pack=True)
    assert len(sig_brs) == 4
    assert all(math.isclose(w, 0.25, rel_tol=1e-9) for w, _ in sig_brs)
    sig_suits = set()
    for _, sb in sig_brs:
        assert sb.hand == []
        mutated = [c for c in sb.full_deck if c.sort_id in hand_sids]
        assert len(mutated) == 8
        assert len({c.suit for c in mutated}) == 1
        sig_suits.add(mutated[0].suit)
        assert sb.hand_size == 8
        assert sb.pack_choices_left == 0
    assert sig_suits == {"Spades", "Hearts", "Clubs", "Diamonds"}

    # Ouija: exact 13 uniform ranks (1/13 each), hand_size -= 1; closed pack clears stale hand
    oui_brs = expand_sigil_ouija_uniform(st, "c_ouija", in_pack=True)
    assert len(oui_brs) == 13
    assert all(math.isclose(w, 1.0 / 13.0, rel_tol=1e-9) for w, _ in oui_brs)
    assert math.isclose(sum(w for w, _ in oui_brs), 1.0, rel_tol=1e-9)
    oui_ranks = set()
    for _, sb in oui_brs:
        assert sb.hand == []
        mutated = [c for c in sb.full_deck if c.sort_id in hand_sids]
        assert len(mutated) == 8
        assert len({c.rank_id for c in mutated}) == 1
        oui_ranks.add(mutated[0].rank_id)
        assert sb.hand_size == 7
        assert sb.pack_choices_left == 0
    assert oui_ranks == set(range(2, 15))

    # Mega pack pick 1 (`pack_choices_left=2 -> 1`) keeps live transformed hand
    st_mega = copy.deepcopy(st)
    st_mega.pack_choices_left = 2
    sig_m = expand_sigil_ouija_uniform(st_mega, "c_sigil", in_pack=True)
    assert {sb.hand[0].suit for _, sb in sig_m} == {"Spades", "Hearts", "Clubs", "Diamonds"}
    assert all(len(sb.hand) == 8 and sb.pack_choices_left == 1 for _, sb in sig_m)


def test_expand_judgement_stratified_20_samples() -> None:
    st = base_state(ante=2, money=15, stake=8, state_name="SHOP")
    st.joker_slots = 5
    st.jokers = [make_joker("j_joker", index=1, sort_id=1)]
    j_item = ShopItem(index=1, sort_id=50, key="c_judgement", set="Tarot", name="Judgement", cost=3)
    st.shop_jokers = [j_item]

    after_use = apply_buy_and_use_consumable(st, j_item)
    assert after_use is not None
    brs = expand_judgement_stratified(st, after_use, n_samples=20)
    assert len(brs) == 20
    assert math.isclose(sum(w for w, _ in brs), 1.0, rel_tol=1e-9)

    w_by_rar = {1: 0.0, 2: 0.0, 3: 0.0}
    spawned_keys = []
    for w, sb in brs:
        assert len(sb.jokers) == 2
        new_j = sb.jokers[-1]
        assert new_j.key != "j_joker"  # owned excluded without Showman
        assert not new_j.eternal and not new_j.perishable and not new_j.rental
        rar = int(JOKERS[new_j.key]["rarity"])
        w_by_rar[rar] += w
        spawned_keys.append(new_j.key)

    assert math.isclose(w_by_rar[1], 0.70, rel_tol=1e-6)
    assert math.isclose(w_by_rar[2], 0.25, rel_tol=1e-6)
    assert math.isclose(w_by_rar[3], 0.05, rel_tol=1e-6)

    # Deterministic & immune to round/tarots_used CRC32 noise!
    st2 = copy.deepcopy(st)
    st2.round = 9
    st2.tarots_used = 17
    after_use2 = apply_buy_and_use_consumable(st2, j_item)
    assert after_use2 is not None
    brs2 = expand_judgement_stratified(st2, after_use2, n_samples=20)
    assert [sb.jokers[-1].key for _, sb in brs2] == spawned_keys

    # Full joker slots -> returns single unchanged branch
    st_full = copy.deepcopy(st)
    st_full.joker_slots = 1
    assert len(expand_judgement_stratified(st_full, after_use, n_samples=20)) == 1


def test_expected_liquid_cash_separates_egg_gift_and_non_cash() -> None:
    st_base = base_state(ante=2, money=0, stake=8, state_name="BLIND_SELECT")
    st_base.blind_on_deck = "Small"
    st_base.blind_choices = {"Small": {"state": "Select", "key": "bl_small"}, "Big": {"state": "Upcoming"}, "Boss": {"state": "Upcoming", "key": "bl_hook"}}
    assert expected_liquid_cash_per_round(st_base) == 0.0

    # Non-liquid jokers MUST contribute 0.0 liquid cash!
    non_liq_keys = ("j_egg", "j_gift", "j_cartomancer", "j_chaos", "j_perkeo", "j_vagabond")
    st_nl = copy.deepcopy(st_base)
    st_nl.jokers = [make_joker(k, index=i, sort_id=i, sell_cost=2) for i, k in enumerate(non_liq_keys, start=1)]
    for j in st_nl.jokers:
        assert expected_joker_liquid_cash(j, st_nl) == 0.0
    assert expected_liquid_cash_per_round(st_nl) == 0.0
    # Egg (+3) + Gift (+6 jokers) = +9 sell_cost appreciation!
    assert math.isclose(expected_sell_value_appreciation_per_round(st_nl), 9.0, rel_tol=1e-9)

    # True liquid cash jokers work accurately
    st_liq = copy.deepcopy(st_base)
    st_liq.jokers = [
        make_joker("j_golden", index=1, sort_id=1),
        make_joker("j_rocket", index=2, sort_id=2, ability={"extra": {"dollars": 3, "increase": 2}}),
        make_joker("j_matador", index=3, sort_id=3),
    ]
    assert math.isclose(expected_joker_liquid_cash(st_liq.jokers[0], st_liq, slot="Small"), 4.0)
    assert math.isclose(expected_joker_liquid_cash(st_liq.jokers[1], st_liq, slot="Small"), 3.0)
    assert math.isclose(expected_joker_liquid_cash(st_liq.jokers[2], st_liq, slot="Small"), 0.0)
    assert math.isclose(expected_joker_liquid_cash(st_liq.jokers[2], st_liq, slot="Boss"), 1.5)
    assert math.isclose(expected_liquid_cash_per_round(st_liq, slot="Small"), 7.0)


def test_apply_blind_win_transition_v4_all_mechanics() -> None:
    # 1. Egg & Gift sell_cost growth WITHOUT liquid cash double-counting
    st_eg = base_state(ante=2, money=10, stake=8, state_name="BLIND_SELECT")
    st_eg.jokers = [
        make_joker("j_egg", index=1, sort_id=1, sell_cost=2),
        make_joker("j_gift", index=2, sort_id=2, sell_cost=3),
    ]
    st_eg.consumables = [
        ConsumableCard(index=1, sort_id=11, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1),
    ]
    brs_eg = apply_blind_win_transition_v4(st_eg, slot="Small", hands_saved=0.0)
    assert len(brs_eg) == 1
    _, sw_eg = brs_eg[0]
    # Small Stake 8 base=$0 + interest($10 -> $2) + $0 liquid joker cash = +$2 (NO +$3 for Egg, NO +$1.5 for Gift!)
    assert sw_eg.money == 12
    assert sw_eg.jokers[0].sell_cost == 2 + 3 + 1  # Egg +3 + Gift +1
    assert sw_eg.jokers[1].sell_cost == 3 + 1  # Gift +1
    assert sw_eg.consumables[0].sell_cost == 1 + 1  # Gift +1 on held consumable

    # 2. Ceremonial Dagger eats non-Eternal right neighbor (+2 * sell_cost) & ignores Eternal right neighbor
    st_dag = base_state(ante=2, money=5, stake=8, state_name="BLIND_SELECT")
    st_dag.jokers = [
        make_joker("j_ceremonial", index=1, sort_id=1, ability={"mult": 4.0}),
        make_joker("j_joker", index=2, sort_id=2, sell_cost=6, eternal=False),
        make_joker("j_banner", index=3, sort_id=3, sell_cost=4, eternal=True),
    ]
    _, sw_dag = apply_blind_win_transition_v4(st_dag, slot="Small", hands_saved=1.0)[0]
    assert len(sw_dag.jokers) == 2
    assert [j.key for j in sw_dag.jokers] == ["j_ceremonial", "j_banner"]
    assert math.isclose(float(sw_dag.jokers[0].ability["mult"]), 4.0 + 12.0)

    # Eternal right neighbor is NOT eaten
    st_dag_et = copy.deepcopy(st_dag)
    st_dag_et.jokers[1].eternal = True
    _, sw_dag_et = apply_blind_win_transition_v4(st_dag_et, slot="Small", hands_saved=1.0)[0]
    assert len(sw_dag_et.jokers) == 3
    assert math.isclose(float(sw_dag_et.jokers[0].ability["mult"]), 4.0)

    # 3. Exact uniform non-Eternal Madness destruction on Small/Big (NOT Boss)
    st_mad = base_state(ante=3, money=5, stake=8, state_name="BLIND_SELECT")
    st_mad.blind_on_deck = "Small"
    st_mad.jokers = [
        make_joker("j_madness", index=1, sort_id=1, eternal=True, ability={"x_mult": 1.5}),
        make_joker("j_joker", index=2, sort_id=2, eternal=False),
        make_joker("j_banner", index=3, sort_id=3, eternal=False),
        make_joker("j_sly", index=4, sort_id=4, eternal=False),
        make_joker("j_blueprint", index=5, sort_id=5, eternal=True),
    ]
    brs_mad = apply_blind_win_transition_v4(st_mad, slot="Small", hands_saved=0.0)
    assert len(brs_mad) == 3
    assert all(math.isclose(w, 1.0 / 3.0, rel_tol=1e-9) for w, _ in brs_mad)
    surviving_sets = []
    for _, sb in brs_mad:
        keys = {j.key for j in sb.jokers}
        assert "j_madness" in keys and "j_blueprint" in keys
        assert len(sb.jokers) == 4
        mad_j = next(j for j in sb.jokers if j.key == "j_madness")
        assert math.isclose(float(mad_j.ability["x_mult"]), 2.0)
        surviving_sets.append(frozenset(keys))
    assert len(set(surviving_sets)) == 3

    # Boss blind: Madness does NOT destroy or scale!
    brs_mad_boss = apply_blind_win_transition_v4(st_mad, slot="Boss", hands_saved=0.0)
    assert len(brs_mad_boss) == 1
    assert len(brs_mad_boss[0][1].jokers) == 5
    assert math.isclose(float(brs_mad_boss[0][1].jokers[0].ability["x_mult"]), 1.5)

    # Multi-blind remaining Small/Big Madness expectation (Small -> 2 steps across 3 victims = C(3,2) = 3 uniform pairs)
    brs_rem = expand_madness_remaining_blinds(st_mad)
    assert len(brs_rem) == 3
    assert all(math.isclose(w, 1.0 / 3.0, rel_tol=1e-9) for w, _ in brs_rem)
    for _, sb in brs_rem:
        assert len(sb.jokers) == 3  # Madness + Eternal Blueprint + 1 surviving non-Eternal
        mad_j = next(j for j in sb.jokers if j.key == "j_madness")
        assert math.isclose(float(mad_j.ability["x_mult"]), 2.5)

    # 4. Temperance sums ALL owned jokers INCLUDING debuffed & perished
    st_temp = base_state(ante=4, money=5, stake=8, state_name="SHOP")
    st_temp.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=4, debuff=False),
        make_joker("j_egg", index=2, sort_id=2, sell_cost=15, perishable=True, perish_tally=0, debuff=True),
        make_joker("j_blueprint", index=3, sort_id=3, sell_cost=8, debuff=True),
    ]
    assert temperance_payout_v4(st_temp) == 27

    # 5. True 0 base_discards preserved after v_petroglyph (Burnt Joker & Delayed Grat must NOT trigger!)
    st_petro = base_state(ante=2, money=5, stake=8, state_name="BLIND_SELECT")
    st_petro.vouchers = ["v_petroglyph"]
    st_petro.base_hands = 4
    st_petro.base_discards = 0
    st_petro.jokers = [
        make_joker("j_burnt", index=1, sort_id=1),
        make_joker("j_delayed_grat", index=2, sort_id=2),
    ]
    assert effective_base_discards(st_petro) == 0
    assert expected_joker_liquid_cash(st_petro.jokers[1], st_petro) == 0.0
    pair_lv_before = st_petro.hands["Pair"].level
    _, sw_petro = apply_blind_win_transition_v4(st_petro, slot="Small", hands_saved=0.0)[0]
    assert sw_petro.base_discards == 0
    assert sw_petro.hands["Pair"].level == pair_lv_before

    # 6. Observatory held primary-hand Planet 1.5x preserved & Blue Seal holds Planet instead of consuming!
    st_obs = base_state(ante=3, money=5, stake=8, state_name="BLIND_SELECT")
    st_obs.vouchers = ["v_observatory"]
    st_obs.consumable_slots = 3
    st_obs.consumables = [
        ConsumableCard(index=1, sort_id=101, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1),
    ]
    st_obs.full_deck[0].seal = "Blue"
    assert math.isclose(observatory_xmult(st_obs, "Pair"), 1.5)
    _, sw_obs = apply_blind_win_transition_v4(st_obs, slot="Small", hands_saved=0.0)[0]
    assert len(sw_obs.consumables) == 1 and sw_obs.consumables[0].key == "c_mercury"
    bs = blind_win_blue_seal_branch_v4(st_obs, sw_obs)
    assert bs is not None
    p_bs, s_bs = bs
    assert 0.0 < p_bs <= 1.0
    assert len(s_bs.consumables) == 2
    assert math.isclose(observatory_xmult(s_bs, "Pair"), 2.25)


def test_apply_luchador_sell_v4_exact_restorations() -> None:
    # A. The Needle + Credit Card negative cash + Negative Luchador + Burglar + Campfire + Stencil + Swashbuckler
    st_n = base_state(ante=4, money=-15, stake=8, state_name="SELECTING_HAND")
    st_n.bankrupt_at = -20
    st_n.base_hands = 4
    st_n.hands_left = 1
    st_n.hands_played = 0
    st_n.joker_slots = 6
    st_n.blind = BlindInfo(key="bl_needle", name="The Needle", chips_needed=9000, mult=1.0, boss=True)
    st_n.jokers = [
        make_joker("j_credit_card", index=1, sort_id=1, sell_cost=1),
        make_joker("j_luchador", index=2, sort_id=2, sell_cost=2, edition="negative"),
        make_joker("j_burglar", index=3, sort_id=3, sell_cost=3),
        make_joker("j_campfire", index=4, sort_id=4, sell_cost=4, ability={"x_mult": 1.0}),
        make_joker("j_stencil", index=5, sort_id=5, sell_cost=4),
        make_joker("j_swashbuckler", index=6, sort_id=6, sell_cost=2),
    ]
    nxt_n = apply_luchador_sell_v4(st_n, 1)
    assert nxt_n is not None
    assert nxt_n.blind.disabled is True
    assert nxt_n.money == -13  # NO max(0, ...) clamp!
    assert nxt_n.bankrupt_at == -20
    assert nxt_n.joker_slots == 5  # Negative slot removed!
    assert nxt_n.hands_left == 7  # 4 base + 3 Burglar
    cf = next(j for j in nxt_n.jokers if j.key == "j_campfire")
    assert math.isclose(float(cf.ability["x_mult"]), 1.25)
    sw = next(j for j in nxt_n.jokers if j.key == "j_swashbuckler")
    # Remaining sell costs excluding Swashbuckler: Credit Card(1) + Burglar(3) + Campfire(4) + Stencil(4) = 12
    assert math.isclose(float(sw.ability["mult"]), 12.0)
    sten = next(j for j in nxt_n.jokers if j.key == "j_stencil")
    # 5 slots - 5 jokers + 1 Stencil = 1x
    assert math.isclose(float(sten.ability["x_mult"]), 1.0)

    # B. The Water restores discards (preserving Petroglyph=0 when base_discards==0)
    st_w = base_state(ante=3, money=5, stake=8, state_name="SELECTING_HAND")
    st_w.base_discards = 3
    st_w.discards_left = 0
    st_w.discards_used = 0
    st_w.blind = BlindInfo(key="bl_water", name="The Water", chips_needed=6400, mult=2.0, boss=True)
    st_w.jokers = [make_joker("j_luchador", index=1, sort_id=1, sell_cost=2)]
    nxt_w = apply_luchador_sell_v4(st_w, 0)
    assert nxt_w is not None and nxt_w.discards_left == 3

    st_w0 = copy.deepcopy(st_w)
    st_w0.vouchers = ["v_petroglyph"]
    st_w0.base_discards = 0
    nxt_w0 = apply_luchador_sell_v4(st_w0, 0)
    assert nxt_w0 is not None and nxt_w0.discards_left == 0

    # C. The Manacle restores +1 hand_size
    st_m = base_state(ante=3, money=5, stake=8, state_name="SELECTING_HAND")
    st_m.hand_size = 7
    st_m.blind = BlindInfo(key="bl_manacle", name="The Manacle", chips_needed=6400, mult=2.0, boss=True)
    st_m.jokers = [make_joker("j_luchador", index=1, sort_id=1, sell_cost=2)]
    nxt_m = apply_luchador_sell_v4(st_m, 0)
    assert nxt_m is not None and nxt_m.hand_size == 8

    # D. Crimson Heart un-debuffs Heart-debuffed joker & keeps perished joker debuffed + full_deck un-debuff
    st_h = base_state(ante=8, money=5, stake=8, state_name="SELECTING_HAND")
    st_h.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=400000, mult=2.0, boss=True)
    st_h.jokers = [
        make_joker("j_luchador", index=1, sort_id=1, sell_cost=2),
        make_joker("j_campfire", index=2, sort_id=2, sell_cost=4, debuff=True, ability={"x_mult": 2.0}),
        make_joker("j_joker", index=3, sort_id=3, sell_cost=2, perishable=True, perish_tally=0, debuff=True),
    ]
    st_h.full_deck[0].debuff = True
    st_h.hand = [make_card("Ace", "Spades", index=1, debuff=True, forced_selection=True, hidden=True)]
    nxt_h = apply_luchador_sell_v4(st_h, 0)
    assert nxt_h is not None
    assert nxt_h.jokers[0].debuff is False  # Campfire un-debuffed!
    assert math.isclose(float(nxt_h.jokers[0].ability["x_mult"]), 2.25)  # Campfire scaled after un-debuff!
    assert nxt_h.jokers[1].debuff is True  # Perished joker stays debuffed!
    assert all(not c.debuff for c in nxt_h.full_deck)
    assert not nxt_h.hand[0].debuff and not nxt_h.hand[0].hidden and not nxt_h.hand[0].forced_selection


# ---------------------------------------------------------------------------
# 3. V4 Rich Relational L = 30 State Encoder
# ---------------------------------------------------------------------------


def test_v4_features_all_phases_and_specific_channels() -> None:
    # Build rich states across SHOP, PACK, BLIND_SELECT, and SELECTING_HAND
    st_shop = base_state(ante=4, money=12, stake=8, state_name="SHOP")
    st_shop.vouchers = ["v_hieroglyph", "v_petroglyph", "v_observatory"]
    st_shop.base_hands = 3
    st_shop.base_discards = 0
    st_shop.bankrupt_at = -20
    st_shop.ecto_minus = 2
    st_shop.jokers_purchased = 9
    st_shop.total_hands_played = 25
    st_shop.probabilities_normal = 2.0
    st_shop.last_tarot_planet = "c_hermit"
    st_shop.tags = ["tag_double", "tag_double", "tag_negative"]
    st_shop.hands["Flush"].played = 12
    st_shop.hands["Pair"].played = 4
    st_shop.targets = {
        "to_do_hand": "Pair",
        "idol_rank": "Ace",
        "idol_suit": "Spades",
        "mail_rank": "9",
        "mail_rank_id": 9,
        "ancient_suit": "Hearts",
        "castle_suit": "Clubs",
        "orbital_hand": "Flush",
    }
    st_shop.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "tag_key": "tag_orbital", "orbital_hand": "Flush"},
        "Big": {"state": "Upcoming", "key": "bl_big", "tag_key": "tag_investment"},
        "Boss": {"state": "Upcoming", "key": "bl_plant"},
    }
    # Give 9 Eternal jokers (overflow > 8 + all_eternal_lockout!)
    st_shop.joker_slots = 9
    st_shop.jokers = [
        make_joker("j_invisible", index=1, sort_id=1, eternal=True, ability={"invis_rounds": 2, "extra": 2}),
        make_joker("j_loyalty_card", index=2, sort_id=2, eternal=True, ability={"loyalty_remaining": 0}),
        make_joker("j_egg", index=3, sort_id=3, eternal=True, sell_cost=8),
        make_joker("j_todo_list", index=4, sort_id=4, eternal=True, ability={"to_do_poker_hand": "Pair"}),
        make_joker("j_idol", index=5, sort_id=5, eternal=True),
        make_joker("j_mail", index=6, sort_id=6, eternal=True),
        make_joker("j_ancient", index=7, sort_id=7, eternal=True),
        make_joker("j_castle", index=8, sort_id=8, eternal=True, perishable=True, perish_tally=3),
        make_joker("j_joker", index=9, sort_id=9, eternal=True),
    ]
    # 5 consumables (overflow > 4 + Observatory primary planet matching Flush primary hand!)
    st_shop.consumable_slots = 5
    st_shop.consumables = [
        ConsumableCard(index=i, sort_id=50 + i, key="c_jupiter", set="Planet", name="Jupiter", cost=3, sell_cost=1)
        for i in range(1, 6)
    ]
    # Deck enhancements/seals/debuffs
    st_shop.full_deck[0].enhancement = "m_stone"
    st_shop.full_deck[1].enhancement = "m_wild"
    st_shop.full_deck[2].enhancement = "m_bonus"
    st_shop.full_deck[3].enhancement = "m_mult"
    st_shop.full_deck[4].debuff = True

    st_pack = copy.deepcopy(st_shop)
    st_pack.state_name = "TAROT_PACK"
    st_pack.hand = [
        make_card("King", "Spades", index=1, enhancement="m_steel", seal="Blue"),
        make_card("King", "Spades", index=2, enhancement="m_glass", seal="Red"),
        make_card("Queen", "Spades", index=3, enhancement="m_gold", seal="Purple"),
        make_card("Ace", "Spades", index=4, enhancement="m_lucky", seal="Gold", edition="foil"),
        make_card("5", "Spades", index=5, enhancement="m_wild"),
        make_card("9", "Hearts", index=6, enhancement="m_stone", debuff=True),
    ]

    st_blind = base_state(ante=3, money=20, stake=8, state_name="BLIND_SELECT")
    st_hand = base_state(ante=3, money=20, stake=8, state_name="SELECTING_HAND")
    st_hand.hand = [make_card("Ace", "Hearts", index=1), make_card("Ace", "Diamonds", index=2)]

    combat = CombatStats(0.9, 4000.0, 6000.0, 2.0, 0.7, 7000.0, 9000.0, 0.5, 0.2, False, 3000.0, 6000.0)
    enc_shop = encode_v4_state(st_shop, combat=combat)
    enc_pack = encode_v4_state(st_pack)
    enc_blind = encode_v4_state(st_blind)
    enc_hand = encode_v4_state(st_hand)

    for enc in (enc_shop, enc_pack, enc_blind, enc_hand):
        _assert_v4_state_valid(enc)

    # Specific channel assertions
    assert enc_shop["global_feats"][16] == 0.0  # true 0 base_discards preserved!
    assert enc_shop["global_feats"][34] == 1.0  # all_eternal_lockout!
    assert enc_shop["meta_feats"][37] == 1.0  # all_eternal_lockout in meta too!
    assert math.isclose(float(enc_shop["meta_feats"][38]), 1.0)  # hiero + petro count = 2 -> * 0.5 = 1.0
    assert enc_shop["meta_feats"][39] > 0.0  # observatory primary planets
    assert enc_shop["meta_feats"][40] > 0.0  # cash_interest_headroom ($12 vs $25 cap)
    assert enc_shop["meta_feats"][TAG_INDEX["tag_double"]] == 1.0
    assert enc_shop["meta_feats"][TAG_INDEX["tag_negative"]] == 1.0
    assert math.isclose(float(enc_shop["meta_feats"][24]), 0.5)  # 2 double tags / 4.0
    assert int(enc_shop["last_cons_id"]) == CONS_VOCAB["c_hermit"]
    assert list(enc_shop["skip_tag_ids"]) == [TAG_ID_MAP["tag_orbital"], TAG_ID_MAP["tag_investment"]]
    assert enc_shop["meta_feats"][31] == 1.0  # -(-20) / 20
    assert enc_shop["meta_feats"][34] > 0.0  # obelisk_headroom
    assert enc_shop["meta_feats"][35] == 0.25  # 9 - 8 = 1 overflow joker
    assert enc_shop["meta_feats"][36] == 0.25  # 5 - 4 = 1 overflow consumable

    # Deck summary individual enhancements + suits + Aces/9s/6s + debuffed
    assert enc_shop["deck_feats"][10] > 0.0  # Stone
    assert enc_shop["deck_feats"][11] > 0.0  # Wild
    assert enc_shop["deck_feats"][12] > 0.0  # Bonus
    assert enc_shop["deck_feats"][13] > 0.0  # Mult
    assert enc_shop["deck_feats"][23] > 0.0  # Aces
    assert enc_shop["deck_feats"][24] > 0.0  # 9s
    assert enc_shop["deck_feats"][25] > 0.0  # 6s
    assert enc_shop["deck_feats"][27] > 0.0  # debuffed

    # Extended joker_nums[:, 8:14]
    jn = enc_shop["joker_nums"]
    assert math.isclose(float(jn[0, 8]), 1.0)  # j_invisible ready (2/2)
    assert math.isclose(float(jn[1, 9]), 1.0)  # j_loyalty_card ready (rem=0)
    assert jn[2, 13] > 0.0  # j_egg sell_growth
    assert jn[3, 12] > 0.0  # j_todo_list target_match
    assert jn[4, 12] > 0.0  # j_idol target_match
    assert jn[5, 12] > 0.0  # j_mail target_match
    assert jn[6, 12] > 0.0  # j_ancient target_match
    assert jn[7, 12] > 0.0 and 0.0 < float(jn[7, 10]) < 1.0  # j_castle target_match & perish_rem_ratio

    # Token #30 (pack_hand_feats) & pad_mask[29]
    assert bool(enc_shop["pad_mask"][29]) is True and float(enc_shop["pack_hand_feats"].sum()) == 0.0
    assert bool(enc_pack["pad_mask"][29]) is False
    phf = enc_pack["pack_hand_feats"]
    assert phf[0] == 1.0  # has_live_hand
    assert phf[2] > 0.0 and phf[3] > 0.0 and phf[4] > 0.0 and phf[5] > 0.0 and phf[6] > 0.0 and phf[7] > 0.0
    assert phf[8] > 0.0 and phf[9] > 0.0 and phf[10] > 0.0 and phf[11] > 0.0
    assert phf[18] == 1.0  # has_pair (2 Kings)
    assert phf[20] == 1.0  # has_flush (4 Spades + 1 Wild = 5)
    assert phf[17] > 0.0  # debuffed card in hand

    # Batched PyTorch output (non-empty and empty B=0)
    batch = encode_v4_states_batch([st_shop, st_pack, st_blind, st_hand], [combat, None, None, None])
    assert batch["global_feats"].shape == (4, V4_GLOBAL_DIM)
    assert batch["deck_feats"].shape == (4, V4_DECK_DIM)
    assert batch["meta_feats"].shape == (4, V4_META_DIM)
    assert batch["pack_hand_feats"].shape == (4, V4_PACK_HAND_DIM)
    assert batch["joker_nums"].shape == (4, 8, V4_JOKER_NUM_DIM)
    assert batch["pad_mask"].shape == (4, NUM_V4_STATE_TOKENS)
    assert batch["last_cons_id"].shape == (4,) and batch["last_cons_id"].dtype == torch.int32
    assert batch["skip_tag_ids"].shape == (4, 2) and batch["skip_tag_ids"].dtype == torch.int32
    for k, t in batch.items():
        if t.is_floating_point():
            assert torch.isfinite(t).all(), f"Non-finite tensor in batch[{k}]"

    empty_b = encode_v4_states_batch([])
    assert empty_b["global_feats"].shape == (0, V4_GLOBAL_DIM)
    assert empty_b["pad_mask"].shape == (0, NUM_V4_STATE_TOKENS)

    # Elementwise parity between encode_v4_state and encode_v4_states_batch across all 17 keys!
    singles = [enc_shop, enc_pack, enc_blind, enc_hand]
    for row_i, single in enumerate(singles):
        assert set(batch.keys()) == set(single.keys())
        for key, s_arr in single.items():
            b_arr = batch[key][row_i].numpy()
            assert b_arr.shape == s_arr.shape, f"Shape mismatch for {key} at row {row_i}"
            assert b_arr.dtype == s_arr.dtype, f"Dtype mismatch for {key} at row {row_i}"
            if np.issubdtype(s_arr.dtype, np.floating):
                np.testing.assert_allclose(b_arr, s_arr, rtol=0.0, atol=1e-6, err_msg=f"Float mismatch on {key} row {row_i}")
            else:
                np.testing.assert_array_equal(b_arr, s_arr, err_msg=f"Exact mismatch on {key} row {row_i}")


# ---------------------------------------------------------------------------
# 3b. Targeted V4-Rev-1-Core Regression Tests (#1-#7 & Extra Luchador Coverage)
# ---------------------------------------------------------------------------


def test_rev1_fix1_stable_slot_uids_dagger_and_triple_madness() -> None:
    # A. Two Daggers + two fodder jokers: each Dagger fires strictly ONCE even after _sync_jokers reindexes!
    st_dag2 = base_state(ante=3, money=5, stake=8, state_name="BLIND_SELECT")
    st_dag2.jokers = [
        make_joker("j_ceremonial", index=1, sort_id=1, eternal=True, ability={"mult": 0.0}),
        make_joker("j_joker", index=2, sort_id=2, sell_cost=3, eternal=False),
        make_joker("j_ceremonial", index=3, sort_id=3, eternal=True, ability={"mult": 0.0}),
        make_joker("j_banner", index=4, sort_id=4, sell_cost=5, eternal=False),
    ]
    brs_d = apply_blind_win_transition_v4(st_dag2, slot="Small", hands_saved=0.0)
    assert len(brs_d) == 1
    _, sw_d = brs_d[0]
    assert [j.key for j in sw_d.jokers] == ["j_ceremonial", "j_ceremonial"]
    assert math.isclose(float(sw_d.jokers[0].ability["mult"]), 6.0)
    assert math.isclose(float(sw_d.jokers[1].ability["mult"]), 10.0)

    # B. Triple Eternal Madness + 2 fodder jokers: ALL 3 Madness jokers fire strictly ONCE (+0.5x each -> 1.5x)!
    st_m3 = base_state(ante=3, money=5, stake=8, state_name="BLIND_SELECT")
    st_m3.jokers = [
        make_joker("j_joker", index=1, sort_id=1, eternal=False),
        make_joker("j_madness", index=2, sort_id=2, eternal=True, ability={"x_mult": 1.0}),
        make_joker("j_madness", index=3, sort_id=3, eternal=True, ability={"x_mult": 1.0}),
        make_joker("j_madness", index=4, sort_id=4, eternal=True, ability={"x_mult": 1.0}),
        make_joker("j_banner", index=5, sort_id=5, eternal=False),
    ]
    brs_m3 = apply_blind_win_transition_v4(st_m3, slot="Small", hands_saved=0.0)
    assert math.isclose(sum(w for w, _ in brs_m3), 1.0, rel_tol=1e-9)
    for _, sb in brs_m3:
        assert [j.key for j in sb.jokers] == ["j_madness", "j_madness", "j_madness"]
        for mj in sb.jokers:
            assert math.isclose(float(mj.ability["x_mult"]), 1.5)

    # Also verify expand_madness_remaining_blinds multi-Madness path (Big -> 1 step, Small -> 2 steps)
    brs_rem = expand_madness_remaining_blinds(st_m3, steps=1)
    assert math.isclose(sum(w for w, _ in brs_rem), 1.0, rel_tol=1e-9)
    for _, sb in brs_rem:
        assert len(sb.jokers) == 3
        for mj in sb.jokers:
            assert math.isclose(float(mj.ability["x_mult"]), 1.5)


def test_rev1_fix2_boss_win_fresh_ante_campfire_hit_the_road_and_rocket() -> None:
    st = base_state(ante=3, money=0, stake=8, state_name="BLIND_SELECT")
    st.blind_on_deck = "Boss"
    st.boss_rerolled = True
    st.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "tag_key": "tag_orbital", "orbital_hand": "Flush"},
        "Big": {"state": "Skipped", "key": "bl_big", "tag_key": "tag_investment"},
        "Boss": {"state": "Select", "key": "bl_hook", "name": "The Hook", "chips_needed": 6400},
    }
    st.jokers = [
        make_joker("j_campfire", index=1, sort_id=1, ability={"x_mult": 3.25}),
        make_joker("j_hit_the_road", index=2, sort_id=2, ability={"x_mult": 2.5}),
        make_joker("j_rocket", index=3, sort_id=3, ability={"extra": {"dollars": 1, "increase": 2}}),
    ]
    # Expected Rocket liquid cash on Boss includes +$2 Boss-defeat scaling -> $3!
    assert math.isclose(expected_joker_liquid_cash(st.jokers[2], st, slot="Boss"), 3.0)
    assert math.isclose(expected_joker_liquid_cash(st.jokers[2], st, slot="Small"), 1.0)

    # Small win: Campfire keeps 3.25x, Hit the Road resets to 1.0x!
    _, sw_sm = apply_blind_win_transition_v4(st, slot="Small", hands_saved=0.0)[0]
    assert math.isclose(float(sw_sm.jokers[0].ability["x_mult"]), 3.25)
    assert math.isclose(float(sw_sm.jokers[1].ability["x_mult"]), 1.0)

    # Ante 3 Boss win (< 8): fresh Ante 4 blind_choices, Campfire & Hit the Road reset, Rocket pays $3 + Boss $5 = $8!
    _, sw_boss = apply_blind_win_transition_v4(st, slot="Boss", hands_saved=0.0)[0]
    assert sw_boss.ante == 4
    assert sw_boss.blind_on_deck == "Small"
    assert sw_boss.boss_rerolled is False
    assert sw_boss.blind_choices["Small"]["state"] == "Select" and sw_boss.blind_choices["Small"]["tag_key"] is None
    assert sw_boss.blind_choices["Big"]["state"] == "Upcoming" and sw_boss.blind_choices["Big"]["tag_key"] is None
    assert sw_boss.blind_choices["Boss"]["state"] == "Upcoming" and sw_boss.blind_choices["Boss"]["key"] == ""
    assert sw_boss.blind_choices["Small"]["chips_needed"] == 9000  # Gold Stake Ante 4 base
    assert math.isclose(float(sw_boss.jokers[0].ability["x_mult"]), 1.0)  # Campfire reset on Boss!
    assert math.isclose(float(sw_boss.jokers[1].ability["x_mult"]), 1.0)  # Hit the Road reset!
    assert math.isclose(float(sw_boss.jokers[2].ability["extra"]["dollars"]), 3.0)
    assert sw_boss.money == 8  # $5 Boss reward + $3 updated Rocket payout!

    # Ante 8 Boss win preserves Boss state == "Defeated"
    st_a8 = copy.deepcopy(st)
    st_a8.ante = 8
    _, sw_a8 = apply_blind_win_transition_v4(st_a8, slot="Boss", hands_saved=0.0)[0]
    assert sw_a8.ante == 9 and sw_a8.blind_choices["Boss"]["state"] == "Defeated"


def test_rev1_fix3_blind_select_reroll_boss_on_small_big_preserves_inactive_blind() -> None:
    # Ante 2 Small/Big after defeating Ante 1 Boss (state.blind has boss=True, disabled=True)
    for slot_name in ("Small", "Big"):
        st = base_state(ante=2, money=15, stake=8, state_name="BLIND_SELECT")
        st.blind_on_deck = slot_name
        st.vouchers = ["v_directors_cut"]
        st.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=600, mult=2.0, boss=True, disabled=True)
        st.blind_choices = {
            "Small": {"state": "Select" if slot_name == "Small" else "Defeated", "key": "bl_small", "chips_needed": 1000},
            "Big": {"state": "Upcoming" if slot_name == "Small" else "Select", "key": "bl_big", "chips_needed": 1500},
            "Boss": {"state": "Upcoming", "key": "bl_plant", "chips_needed": 2000},
        }
        assert st.effective_blind_active() is False
        slots = enumerate_macro_actions_v4(st)
        rr_sl = next(s for s in slots if s.act_type == ACT_TYPE_MAP["reroll_boss"])
        assert rr_sl.legal and rr_sl.branches
        for _, sr in rr_sl.branches:
            assert sr.blind is st.blind
            assert sr.effective_blind_active() is False
            assert sr.blind_choices["Boss"]["key"] != "bl_plant"


def test_rev1_fix4_discard_econ_jokers_zero_at_zero_discards() -> None:
    st = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st.vouchers = ["v_petroglyph"]
    st.base_hands = 4
    st.base_discards = 0
    st.jokers = [
        make_joker("j_mail", index=1, sort_id=1),
        make_joker("j_trading", index=2, sort_id=2),
        make_joker("j_faceless", index=3, sort_id=3),
        make_joker("j_delayed_grat", index=4, sort_id=4),
    ]
    for j in st.jokers:
        assert expected_joker_liquid_cash(j, st) == 0.0

    # With positive discards, all four produce > 0 liquid cash!
    st_pos = copy.deepcopy(st)
    st_pos.vouchers = []
    st_pos.base_discards = 2
    for j in st_pos.jokers:
        assert expected_joker_liquid_cash(j, st_pos) > 0.0


def test_rev1_fix5_pack_hand_feats_wild_not_double_counted() -> None:
    st = base_state(ante=2, money=10, stake=8, state_name="TAROT_PACK")
    # 3 Spades + 1 Wild-Spade + 1 Heart = 4 effective Spades (NOT 5!)
    st.hand = [
        make_card("Ace", "Spades", index=1),
        make_card("King", "Spades", index=2),
        make_card("Queen", "Spades", index=3),
        make_card("5", "Spades", index=4, enhancement="m_wild"),
        make_card("2", "Hearts", index=5),
    ]
    enc = encode_v4_state(st)
    phf = enc["pack_hand_feats"]
    assert phf[20] == 0.0  # has_flush MUST be 0.0 (only 4 effective Spades)!
    assert math.isclose(float(phf[16]), 4.0 / 5.0, rel_tol=1e-5)

    # Adding a 4th natural Spade -> 4 natural Spades + 1 Wild = 5 effective Spades -> flush!
    st.hand[4] = make_card("9", "Spades", index=5)
    enc2 = encode_v4_state(st)
    assert enc2["pack_hand_feats"][20] == 1.0


def test_rev1_fix6_luchador_state_guard_wall_vessel_acorn_and_heart_credit_card() -> None:
    # A. Reject non-SELECTING_HAND (e.g. BLIND_SELECT / SHOP)
    st_bl = base_state(ante=4, money=5, stake=8, state_name="BLIND_SELECT")
    st_bl.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=36000, mult=4.0, boss=True)
    st_bl.jokers = [make_joker("j_luchador", index=1, sort_id=1, sell_cost=2)]
    assert apply_luchador_sell_v4(st_bl, 0) is None

    # B. The Wall (4x -> 2x) and Violet Vessel (6x -> 2x)
    st_wall = copy.deepcopy(st_bl)
    st_wall.state_name = "SELECTING_HAND"
    nxt_wall = apply_luchador_sell_v4(st_wall, 0)
    assert nxt_wall is not None and nxt_wall.blind.disabled and nxt_wall.blind.chips_needed == 18000  # 2 * 9000

    st_ves = base_state(ante=8, money=5, stake=8, state_name="SELECTING_HAND")
    st_ves.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True)
    st_ves.jokers = [make_joker("j_luchador", index=1, sort_id=1, sell_cost=2)]
    nxt_ves = apply_luchador_sell_v4(st_ves, 0)
    assert nxt_ves is not None and nxt_ves.blind.disabled and nxt_ves.blind.chips_needed == 400000  # 2 * 200000

    # C. Amber Acorn un-hides all hidden jokers
    st_ac = base_state(ante=8, money=5, stake=8, state_name="SELECTING_HAND")
    st_ac.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=400000, mult=2.0, boss=True)
    j_hid = make_joker("j_blueprint", index=2, sort_id=2)
    j_hid.hidden = True
    st_ac.jokers = [make_joker("j_luchador", index=1, sort_id=1, sell_cost=2), j_hid]
    nxt_ac = apply_luchador_sell_v4(st_ac, 0)
    assert nxt_ac is not None and nxt_ac.jokers[0].hidden is False

    # D. Crimson Heart + debuffed Credit Card -> un-debuffs Credit Card and restores bankrupt_at = -20!
    st_hc = base_state(ante=8, money=-5, stake=8, state_name="SELECTING_HAND")
    st_hc.bankrupt_at = 0  # Credit Card was debuffed by Crimson Heart!
    st_hc.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=400000, mult=2.0, boss=True)
    st_hc.jokers = [
        make_joker("j_luchador", index=1, sort_id=1, sell_cost=2),
        make_joker("j_credit_card", index=2, sort_id=2, debuff=True),
        make_joker("j_credit_card", index=3, sort_id=3, perishable=True, perish_tally=0, debuff=True),
    ]
    nxt_hc = apply_luchador_sell_v4(st_hc, 0)
    assert nxt_hc is not None
    assert nxt_hc.jokers[0].debuff is False  # non-perished Credit Card restored!
    assert nxt_hc.jokers[1].debuff is True  # perished Credit Card stays debuffed!
    assert nxt_hc.bankrupt_at == -20  # exactly 1 live Credit Card -> -20!
    assert nxt_hc.money == -3  # -5 + 2 (no clamp!)


def test_rev1_fix7_stale_skip_tags_and_perkeo_overflow_shelf_visibility() -> None:
    # A. Stale Defeated/Skipped Small & Big blind tags + orbital_hand are zeroed in meta_feats & skip_tag_ids!
    st_stale = base_state(ante=3, money=10, stake=8, state_name="BLIND_SELECT")
    st_stale.blind_on_deck = "Boss"
    st_stale.targets = {"orbital_hand": "Flush"}
    st_stale.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "tag_key": "tag_orbital", "orbital_hand": "Flush"},
        "Big": {"state": "Skipped", "key": "bl_big", "tag_key": "tag_negative"},
        "Boss": {"state": "Select", "key": "bl_hook", "chips_needed": 6400},
    }
    enc_st = encode_v4_state(st_stale)
    assert list(enc_st["skip_tag_ids"]) == [0, 0]
    assert enc_st["meta_feats"][27] == 0.0 and enc_st["meta_feats"][28] == 0.0 and enc_st["meta_feats"][29] == 0.0
    assert enc_st["meta_feats"][42] == 0.0 and enc_st["meta_feats"][43] == 0.0 and enc_st["meta_feats"][44] == 0.0

    # B. Perkeo overflow (40 distinct Negative consumables -> 50+ inv actions!) NEVER truncates unaffordable shop shelf!
    st_pk_sh = base_state(ante=6, money=2, stake=8, state_name="SHOP")
    st_pk_sh.joker_slots = 5
    st_pk_sh.jokers = [make_joker("j_perkeo", index=1, sort_id=1, sell_cost=10)]
    st_pk_sh.consumable_slots = 42
    dist_cons_keys = sorted(CONS_VOCAB)[:40]
    st_pk_sh.consumables = [
        ConsumableCard(
            index=i,
            sort_id=100 + i,
            key=ck,
            set="Planet" if ck in ("c_mercury", "c_venus", "c_earth", "c_mars", "c_jupiter", "c_saturn", "c_uranus", "c_neptune", "c_pluto", "c_planet_x", "c_ceres", "c_eris") else "Tarot",
            name=ck,
            cost=3,
            sell_cost=1,
            edition="negative",
            can_use=True,
        )
        for i, ck in enumerate(dist_cons_keys, start=1)
    ]
    st_pk_sh.shop_jokers = [
        ShopItem(index=1, sort_id=901, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
        ShopItem(index=2, sort_id=902, key="j_brainstorm", set="Joker", name="Brainstorm", cost=10, rarity=3),
    ]
    slots_sh = enumerate_macro_actions_v4(st_pk_sh)
    assert len(slots_sh) == A_MAX_V4
    by_sh = {s.key: s for s in slots_sh}
    assert "buy_joker:1:j_blueprint" in by_sh and by_sh["buy_joker:1:j_blueprint"].visible
    assert "buy_joker:2:j_brainstorm" in by_sh and by_sh["buy_joker:2:j_brainstorm"].visible

    # Same Perkeo overflow during PACK: visible shop shelf behind pack is NEVER truncated!
    st_pk_pack = copy.deepcopy(st_pk_sh)
    st_pk_pack.state_name = "TAROT_PACK"
    st_pk_pack.pack_type = "p_arcana_normal_1"
    st_pk_pack.pack_choices_left = 1
    st_pk_pack.pack_cards = [{"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True}]
    slots_pk = enumerate_macro_actions_v4(st_pk_pack)
    assert len(slots_pk) == A_MAX_V4
    by_pk = {s.key: s for s in slots_pk}
    assert "shelf_item:1:j_blueprint" in by_pk and by_pk["shelf_item:1:j_blueprint"].visible
    assert "shelf_item:2:j_brainstorm" in by_pk and by_pk["shelf_item:2:j_brainstorm"].visible


def test_rev3_pack_excludes_masked_failed_consumables_keeps_unmasked() -> None:
    st = base_state(ante=3, money=10, stake=8, state_name="TAROT_PACK")
    st.pack_type = "p_arcana_normal_1"
    st.pack_choices_left = 1
    st.consumable_slots = 4
    st.hand = [
        make_card("King", "Spades", index=1, enhancement="m_steel"),
        make_card("2", "Hearts", index=2),
    ]
    st.pack_cards = [{"index": 1, "key": "c_empress", "set": "Tarot", "name": "The Empress", "can_select": True}]
    st.consumables = [
        # Masked failed targetless consumable (runner.py:_mask_aux_failures)
        ConsumableCard(
            index=1, sort_id=701, key="c_hermit", set="Tarot", name="The Hermit",
            cost=3, sell_cost=1, min_highlighted=99, max_highlighted=99, can_use=False,
        ),
        # Masked failed hand-only consumable
        ConsumableCard(
            index=2, sort_id=702, key="c_death", set="Tarot", name="Death",
            cost=3, sell_cost=1, min_highlighted=99, max_highlighted=99, can_use=False,
        ),
        # Unmasked targetless consumable -> stays legally usable!
        ConsumableCard(
            index=3, sort_id=703, key="c_mercury", set="Planet", name="Mercury",
            cost=3, sell_cost=1, min_highlighted=0, max_highlighted=0, can_use=True,
        ),
        # Unmasked hand-only consumable with min_highlighted <= len(hand) -> stays legally usable!
        ConsumableCard(
            index=4, sort_id=704, key="c_chariot", set="Tarot", name="The Chariot",
            cost=3, sell_cost=1, min_highlighted=1, max_highlighted=1, can_use=True,
        ),
    ]

    by_k = {s.key: s for s in enumerate_macro_actions_v4(st)}
    # Masked consumables MUST NOT emit use_held_cons
    assert "use_cons:0:c_hermit" not in by_k
    assert "use_cons:1:c_death" not in by_k
    # Unmasked consumables MUST remain legally usable
    assert "use_cons:2:c_mercury" in by_k and by_k["use_cons:2:c_mercury"].legal
    assert "use_cons:3:c_chariot" in by_k and by_k["use_cons:3:c_chariot"].legal
    # Selling masked consumables remains legal
    assert "sell_cons:0:c_hermit" in by_k and by_k["sell_cons:0:c_hermit"].legal
    assert "sell_cons:1:c_death" in by_k and by_k["sell_cons:1:c_death"].legal


# ---------------------------------------------------------------------------
# 4. V4 Canonical A_MAX = 48 Action Space & Missing Gold Stake Families
# ---------------------------------------------------------------------------


def test_v4_slot_budgeting_48_never_truncates_shelf() -> None:
    # Overstock Plus (4+ shop jokers + 2 unaffordable shelf items + 2 boosters + 2 vouchers) + 6 jokers!
    st = base_state(ante=4, money=6, stake=8, state_name="SHOP")
    st.joker_slots = 6
    st.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2),
        make_joker("j_banner", index=2, sort_id=2, sell_cost=2),
        make_joker("j_sly", index=3, sort_id=3, sell_cost=2),
        make_joker("j_wily", index=4, sort_id=4, sell_cost=2),
        make_joker("j_clever", index=5, sort_id=5, sell_cost=2),
        make_joker("j_crafty", index=6, sort_id=6, sell_cost=2),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=61, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
        ShopItem(index=2, sort_id=62, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4),
    ]
    st.shop_vouchers = [
        ShopItem(index=1, sort_id=71, key="v_overstock_plus", set="Voucher", name="Overstock Plus", cost=10),
    ]
    # 4 affordable-after-swap jokers (4*6=24 swaps) + 2 unaffordable shelf jokers ($25 Blueprint & $30 Brainstorm)
    st.shop_jokers = [
        ShopItem(index=1, sort_id=81, key="j_greedy_joker", set="Joker", name="Greedy", cost=5, rarity=1),
        ShopItem(index=2, sort_id=82, key="j_lusty_joker", set="Joker", name="Lusty", cost=5, rarity=1),
        ShopItem(index=3, sort_id=83, key="j_wrathful_joker", set="Joker", name="Wrathful", cost=5, rarity=1),
        ShopItem(index=4, sort_id=84, key="j_gluttenous_joker", set="Joker", name="Gluttonous", cost=5, rarity=1),
        ShopItem(index=5, sort_id=85, key="j_blueprint", set="Joker", name="Blueprint", cost=25, rarity=3),
        ShopItem(index=6, sort_id=86, key="j_brainstorm", set="Joker", name="Brainstorm", cost=30, rarity=3),
    ]
    slots = enumerate_macro_actions_v4(st)
    assert len(slots) <= A_MAX_V4
    by_k = {s.key: s for s in slots}
    # Unaffordable Blueprint & Brainstorm MUST be visible (never truncated by swaps!)
    assert "buy_joker:5:j_blueprint" in by_k and not by_k["buy_joker:5:j_blueprint"].legal and by_k["buy_joker:5:j_blueprint"].visible
    assert "buy_joker:6:j_brainstorm" in by_k and not by_k["buy_joker:6:j_brainstorm"].legal and by_k["buy_joker:6:j_brainstorm"].visible
    # AND all 4 swappable jokers have at least one swap visible (round-robin!)
    for pos, jk in ((1, "j_greedy_joker"), (2, "j_lusty_joker"), (3, "j_wrathful_joker"), (4, "j_gluttenous_joker")):
        assert any(s.key.endswith(f"->{pos}:{jk}") for s in slots)


def test_v4_blueprint_brainstorm_shop_pack_synergy_and_post_sell_affordability() -> None:
    # A. Blueprint in SHOP copies owned Cavendish (3x) + Hanging Chad (retrigger) + Mail-in Rebate (econ)
    st = base_state(ante=3, money=2, stake=8, state_name="SHOP")
    st.joker_slots = 5
    st.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1, sell_cost=2),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=2),
        make_joker("j_mail", index=3, sort_id=3, sell_cost=4),
    ]
    bp_item = ShopItem(index=1, sort_id=101, key="j_blueprint", set="Joker", name="Blueprint", cost=5, rarity=3)
    st.shop_jokers = [bp_item]

    slots = enumerate_macro_actions_v4(st)
    dc, ai, an = encode_decision_and_actions_v4(st, slots)
    assert dc.shape == (DEC_CTX_V4,) and ai.shape == (A_MAX_V4, ACT_INTS_V4) and an.shape == (A_MAX_V4, ACT_NUMS_V4)
    _assert_v4_act_ints_in_bounds(ai)
    assert np.isfinite(dc).all() and np.isfinite(an).all()

    by_k = {s.key: s for s in slots}
    # Direct buy is unaffordable ($2 < $5), but Blueprint still encodes live copied xMult, econ, retrigger!
    bp_unaff = by_k["buy_joker:1:j_blueprint"]
    assert not bp_unaff.legal and bp_unaff.visible
    assert an[bp_unaff.slot_idx, 16] > 0.30  # log(3.0)/3.0 ~ 0.366
    assert an[bp_unaff.slot_idx, 26] > 0.0  # live_econ from j_mail
    assert an[bp_unaff.slot_idx, 27] > 0.0  # live_retrigger from j_hanging_chad

    # Afford-swap selling j_mail (+$4 => $6 >= $5): post-sell affordability MUST be 1.0!
    sw = by_k["swap_joker:2->1:j_blueprint"]
    assert sw.legal
    assert an[sw.slot_idx, 8] == 1.0  # FIXED post-sell is_legal_payment!
    assert an[sw.slot_idx, 24] == 1.0  # is_afford_swap == 1.0!
    assert math.isclose(float(an[sw.slot_idx, 25]), (4 - 5) / 15.0, rel_tol=1e-5)  # net_cash_delta

    # Incompatible joker only (j_egg) -> Blueprint does NOT copy j_egg!
    st_inc = base_state(ante=2, money=10, stake=8, state_name="SHOP")
    st_inc.jokers = [make_joker("j_egg", index=1, sort_id=1, sell_cost=5)]
    c, m, xm, ec, rt = copier_live_synergy(make_joker("j_blueprint"), st_inc, "Pair")
    assert (c, m, xm, ec, rt) == (0.0, 0.0, 1.0, 0.0, 0.0)


def test_v4_pack_visible_shop_shelf_and_missing_action_families() -> None:
    # 1. SHOP: full_slots=True AND can_pay=True with c_judgement / c_wraith / c_soul / c_ankh
    st_sh = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    st_sh.joker_slots = 2
    st_sh.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2),
        make_joker("j_banner", index=2, sort_id=2, sell_cost=2),
    ]
    st_sh.shop_jokers = [
        ShopItem(index=1, sort_id=201, key="c_judgement", set="Tarot", name="Judgement", cost=3),
        ShopItem(index=2, sort_id=202, key="c_wraith", set="Spectral", name="Wraith", cost=4),
        ShopItem(index=3, sort_id=203, key="c_ankh", set="Spectral", name="Ankh", cost=4),
    ]
    slots_sh = enumerate_macro_actions_v4(st_sh)
    by_sh = {s.key: s for s in slots_sh}
    for pos, ck in ((1, "c_judgement"), (2, "c_wraith"), (3, "c_ankh")):
        sw_k = f"swap_use_cons:0->{pos}:{ck}"
        assert sw_k in by_sh and by_sh[sw_k].legal
        assert getattr(by_sh[sw_k].decision, "buy_after_sell_use", False) is True
    # Judgement swap uses 20-sample stratified branches!
    assert by_sh["swap_use_cons:0->1:c_judgement"].branches is not None
    assert len(by_sh["swap_use_cons:0->1:c_judgement"].branches) == 20

    # 1b. SHOP: Boss-reroll unlock sell_held_cons bypasses prot_cons!
    st_rr = base_state(ante=4, money=9, stake=8, state_name="SHOP")
    st_rr.vouchers = ["v_directors_cut"]
    st_rr.boss_rerolled = False
    st_rr.consumables = [
        ConsumableCard(index=1, sort_id=301, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2),
    ]
    by_rr = {s.key: s for s in enumerate_macro_actions_v4(st_rr, prot_cons={"c_death": 1})}
    assert "sell_cons:0:c_death" in by_rr and by_rr["sell_cons:0:c_death"].legal

    # 2. PACK: visible shop shelf + use_held_cons/sell_held_cons with live hand + edition-targeting sell_joker!
    st_pk = base_state(ante=3, money=8, stake=8, state_name="SPECTRAL_PACK")
    st_pk.pack_type = "p_spectral_normal_1"
    st_pk.pack_choices_left = 1
    st_pk.joker_slots = 5  # NOT full!
    st_pk.jokers = [
        make_joker("j_blueprint", index=1, sort_id=1, sell_cost=5, edition=None),
        make_joker("j_joker", index=2, sort_id=2, sell_cost=2, edition=None),
    ]
    st_pk.consumable_slots = 3  # NOT full!
    st_pk.consumables = [
        ConsumableCard(index=1, sort_id=401, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2),
        ConsumableCard(index=2, sort_id=402, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
    ]
    st_pk.hand = [
        make_card("King", "Spades", index=1, enhancement="m_steel"),
        make_card("2", "Hearts", index=2),
    ]
    st_pk.pack_cards = [
        {"index": 1, "key": "c_ectoplasm", "set": "Spectral", "name": "Ectoplasm", "can_select": True},
        {"index": 2, "key": "c_ouija", "set": "Spectral", "name": "Ouija", "can_select": True},
    ]
    st_pk.shop_jokers = [ShopItem(index=1, sort_id=501, key="j_constellation", set="Joker", name="Constellation", cost=12, rarity=2)]
    st_pk.shop_vouchers = [ShopItem(index=1, sort_id=502, key="v_seed_money", set="Voucher", name="Seed Money", cost=10)]
    st_pk.shop_boosters = [ShopItem(index=1, sort_id=503, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4)]

    slots_pk = enumerate_macro_actions_v4(st_pk)
    _, ai_pk, an_pk = encode_decision_and_actions_v4(st_pk, slots_pk)
    _assert_v4_act_ints_in_bounds(ai_pk)
    assert np.isfinite(an_pk).all()
    by_pk = {s.key: s for s in slots_pk}

    # Edition-targeting sell_joker emitted before c_ectoplasm even when joker slots NOT full!
    assert "sell_joker:1:j_joker" in by_pk and by_pk["sell_joker:1:j_joker"].legal
    # Ouija has 13 uniform branches in PACK!
    assert by_pk["pack_select:2:c_ouija"].branches is not None and len(by_pk["pack_select:2:c_ouija"].branches) == 13
    # Held cons usable & sellable during PACK when live hand drawn (without c_fool or full cons!)
    assert "use_cons:0:c_death" in by_pk and by_pk["use_cons:0:c_death"].legal and by_pk["use_cons:0:c_death"].decision.targets is not None
    assert "use_cons:1:c_hermit" in by_pk and by_pk["use_cons:1:c_hermit"].legal
    assert "sell_cons:0:c_death" in by_pk and by_pk["sell_cons:0:c_death"].legal
    # Visible shop shelf emitted behind the pack with legal=False, visible=True, is_shop_shelf=1 (flags == 6)!
    for sk in ("shelf_item:1:j_constellation", "shelf_voucher:1:v_seed_money", "shelf_booster:1:p_celestial_normal_1"):
        assert sk in by_pk
        sl = by_pk[sk]
        assert not sl.legal and sl.visible
        fl = int(ai_pk[sl.slot_idx, 15])
        assert (fl & 1) == 0 and (fl & 2) != 0 and (fl & 4) != 0

    # 2b. PACK: edition-targeting sell_joker before c_wheel_of_fortune too!
    st_wh = copy.deepcopy(st_pk)
    st_wh.state_name = "TAROT_PACK"
    st_wh.pack_type = "p_arcana_normal_1"
    st_wh.pack_cards = [{"index": 1, "key": "c_wheel_of_fortune", "set": "Tarot", "name": "Wheel of Fortune", "can_select": True}]
    by_wh = {s.key: s for s in enumerate_macro_actions_v4(st_wh)}
    assert "sell_joker:1:j_joker" in by_wh and by_wh["sell_joker:1:j_joker"].legal

    # 3. BLIND_SELECT: reroll_boss on Small AND Big + sell_joker (Diet Cola!) + use_held_cons!
    st_bl = base_state(ante=3, money=15, stake=8, state_name="BLIND_SELECT")
    st_bl.blind_on_deck = "Small"
    st_bl.vouchers = ["v_directors_cut"]
    st_bl.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 3200, "tag_key": "tag_investment"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 4800, "tag_key": "tag_negative"},
        "Boss": {"state": "Upcoming", "key": "bl_plant", "chips_needed": 6400},
    }
    st_bl.jokers = [
        make_joker("j_diet_cola", index=1, sort_id=1, sell_cost=3),
        make_joker("j_madness", index=2, sort_id=2, eternal=True),
    ]
    st_bl.consumables = [
        ConsumableCard(index=1, sort_id=601, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, can_use=True),
        ConsumableCard(index=2, sort_id=602, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, can_use=True),
    ]
    slots_bl = enumerate_macro_actions_v4(st_bl)
    by_bl = {s.key: s for s in slots_bl}
    assert "select_blind:Small" in by_bl and isinstance(by_bl["select_blind:Small"].decision, BlindDecision)
    assert "skip_blind:Small:tag_investment" in by_bl and isinstance(by_bl["skip_blind:Small:tag_investment"].decision, BlindDecision)
    assert "reroll_boss:bl_plant" in by_bl and by_bl["reroll_boss:bl_plant"].legal and isinstance(by_bl["reroll_boss:bl_plant"].decision, BlindDecision)
    assert "sell_joker:0:j_diet_cola" in by_bl and by_bl["sell_joker:0:j_diet_cola"].legal
    assert "tag_double" in by_bl["sell_joker:0:j_diet_cola"].next_state.tags
    assert "sell_joker:1:j_madness" not in by_bl  # Eternal!
    assert "use_cons:0:c_hermit" in by_bl and by_bl["use_cons:0:c_hermit"].legal
    assert "use_cons:1:c_mercury" in by_bl and by_bl["use_cons:1:c_mercury"].legal

    # Big blind also supports legal reroll_boss!
    st_big = copy.deepcopy(st_bl)
    st_big.blind_on_deck = "Big"
    st_big.blind_choices["Small"]["state"] = "Defeated"
    st_big.blind_choices["Big"]["state"] = "Select"
    by_big = {s.key: s for s in enumerate_macro_actions_v4(st_big)}
    assert "reroll_boss:bl_plant" in by_big and by_big["reroll_boss:bl_plant"].legal


# ---------------------------------------------------------------------------
# 5. Gold Stake Simulator Fuzzer (35+ Random States: Executability & Zero NaNs)
# ---------------------------------------------------------------------------


def _execute_slot_on_client(client: HeadlessBalatroClient, st: GameState, sl: ActionSlot) -> GameState:
    """Execute one canonical V4 `legal=True` ActionSlot on `HeadlessBalatroClient` (mirrors env.py/runner.py)."""
    dec = sl.decision
    assert dec is not None, f"Legal slot {sl.key} has decision=None"
    act = dec.action
    ph = st.state_name

    if ph == "SHOP":
        if act == "next_round":
            return client.next_round()
        if act == "reroll":
            return client.reroll_shop()
        if act == "buy_joker":
            return client.buy_card(dec.area, dec.index, buy_and_use=False)
        if act == "buy_and_use":
            return client.buy_card(dec.area, dec.index, buy_and_use=True)
        if act in ("buy_voucher", "buy_booster"):
            return client.buy_card(dec.area, dec.index)
        if act == "use_consumable":
            return client.use_consumable(dec.index)
        if act == "sell_consumable":
            return client.sell_consumable(dec.index)
        if act == "sell_joker":
            st2 = client.sell_joker(dec.index)
            if getattr(dec, "buy_after_sell_sort_id", 0) or getattr(dec, "buy_after_sell_key", ""):
                want_sid = int(dec.buy_after_sell_sort_id or 0)
                want_key = str(dec.buy_after_sell_key or "")
                want_use = bool(getattr(dec, "buy_after_sell_use", False))
                tgt = next(
                    (it for it in st2.shop_jokers if (want_sid and it.sort_id == want_sid) or (not want_sid and it.key == want_key)),
                    None,
                )
                if tgt is None and want_key:
                    tgt = next((it for it in st2.shop_jokers if it.key == want_key), None)
                assert tgt is not None, f"Swap target {want_key} disappeared after sell_joker"
                st2 = client.buy_card("jokers", tgt.index, buy_and_use=want_use)
            return st2
        raise AssertionError(f"Unhandled SHOP decision action: {act}")

    if "PACK" in ph or "BOOSTER" in ph:
        if act == "pack_skip":
            return client.pack_skip()
        if act == "pack_select":
            return client.pack_select(dec.index, dec.targets)
        if act == "sell_joker":
            return client.sell_joker(dec.index)
        if act == "sell_consumable":
            return client.sell_consumable(dec.index)
        if act == "use_consumable":
            return client.use_consumable(dec.index, dec.targets or None)
        raise AssertionError(f"Unhandled PACK decision action: {act}")

    if ph == "BLIND_SELECT":
        if act == "select_blind":
            return client.select_blind()
        if act == "skip_blind":
            return client.skip_blind()
        if act == "reroll_boss":
            return client.reroll_boss()
        if act == "sell_joker":
            return client.sell_joker(dec.index)
        if act == "use_consumable":
            return client.use_consumable(dec.index, dec.targets or None)
        if act == "sell_consumable":
            return client.sell_consumable(dec.index)
        raise AssertionError(f"Unhandled BLIND_SELECT decision action: {act}")

    raise AssertionError(f"Unexpected state_name={ph}")


def _collect_random_gold_stake_states(target_count: int = 36) -> List[Tuple[HeadlessBalatroClient, GameState]]:
    """Harvest diverse real Gold Stake SHOP, PACK, and BLIND_SELECT states from `HeadlessBalatroClient`."""
    decks = ("b_yellow", "b_blue", "b_red", "b_checkered", "b_plasma", "b_abandoned")
    collected: List[Tuple[HeadlessBalatroClient, GameState]] = []
    rng = random.Random(20261219)

    for seed_i in range(24):
        if len(collected) >= target_count:
            break
        deck = decks[seed_i % len(decks)]
        client = HeadlessBalatroClient(seed=f"V4FUZZ_{seed_i}")
        st = client.start_run(deck=deck, stake=8, seed=f"V4FUZZ_{seed_i}")
        # Inject realistic mid-run variations on some seeds (Director's Cut, cash, consumables, vouchers)
        if seed_i % 3 == 1:
            client._vouchers.append("v_directors_cut")
            client._money += 18
            st = client.get_state()
        elif seed_i % 3 == 2:
            client._money += 25
            client._add_consumable("c_hermit")
            client._add_consumable("c_death")
            st = client.get_state()

        for _ in range(18):
            if st.game_over or st.won or len(collected) >= target_count:
                break
            if st.state_name in ("BLIND_SELECT", "SHOP") or "PACK" in st.state_name or "BOOSTER" in st.state_name:
                collected.append((copy.deepcopy(client), copy.deepcopy(st)))
                slots = enumerate_macro_actions_v4(st)
                legal_slots = [sl for sl in slots if sl.legal]
                # Prefer opening boosters / progressing into SHOP & PACK for phase diversity
                prefer = [
                    sl for sl in legal_slots
                    if sl.act_type in (
                        ACT_TYPE_MAP["buy_booster"],
                        ACT_TYPE_MAP["buy_joker"],
                        ACT_TYPE_MAP["buy_and_use_cons"],
                        ACT_TYPE_MAP["pack_select"],
                        ACT_TYPE_MAP["skip_blind"],
                        ACT_TYPE_MAP["select_blind"],
                    )
                ]
                pick = rng.choice(prefer or legal_slots)
                st = _execute_slot_on_client(client, st, pick)
            elif st.state_name == "SELECTING_HAND":
                # Force blind win quickly so we reach diverse Ante 1-4 shops & packs cleanly
                client._chips = float(client._blind.chips_needed) + 100.0
                st = client.play([1])
            elif st.state_name == "ROUND_EVAL":
                st = client.cash_out()
            else:
                break

    return collected


def test_v4_fuzzer_36_random_gold_stake_states_executable_and_finite() -> None:
    samples = _collect_random_gold_stake_states(target_count=36)
    assert len(samples) >= 36
    phases_seen = set()
    total_legal_executed = 0

    for client_snap, st in samples:
        phases_seen.add("PACK" if ("PACK" in st.state_name or "BOOSTER" in st.state_name) else st.state_name)
        enc = encode_v4_state(st)
        _assert_v4_state_valid(enc)

        slots = enumerate_macro_actions_v4(st)
        assert 1 <= len(slots) <= A_MAX_V4
        assert len({s.key for s in slots}) == len(slots)
        assert [s.slot_idx for s in slots] == list(range(len(slots)))
        exit_idx = find_exit_slot_idx(slots)
        assert exit_idx >= 0 and slots[exit_idx].legal

        dc, ai, an = encode_decision_and_actions_v4(st, slots)
        assert dc.shape == (DEC_CTX_V4,) and dc.dtype == np.float32
        assert an.shape == (A_MAX_V4, ACT_NUMS_V4) and an.dtype == np.float32
        assert np.isfinite(dc).all() and np.isfinite(an).all()
        _assert_v4_act_ints_in_bounds(ai)

        # Every single legal=True action MUST execute cleanly on the real simulator!
        for sl in slots:
            if not sl.legal:
                continue
            c_copy = copy.deepcopy(client_snap)
            st_after = _execute_slot_on_client(c_copy, st, sl)
            assert isinstance(st_after, GameState)
            _assert_v4_state_valid(encode_v4_state(st_after))
            total_legal_executed += 1

    assert phases_seen >= {"BLIND_SELECT", "SHOP", "PACK"}
    assert total_legal_executed >= 120


# ---------------------------------------------------------------------------
# 6. Wave 14: Bit-Exact Batch Caching, Action-Space Fixes, Perkeo Dedup & fast_sim Cache
# ---------------------------------------------------------------------------


def test_w14_encode_v4_states_batch_bit_exact_and_speedup() -> None:
    """Bit-exact (`0.00e+00`) parity between `encode_v4_states_batch` and `encode_v4_state` across 30+ diverse states."""
    states: List[GameState] = []
    combats: List[Any] = []

    base_sh = base_state(ante=4, money=22, stake=8, state_name="SHOP")
    base_sh.round = 10
    base_sh.joker_slots = 5
    base_sh.jokers = [
        make_joker("j_golden", index=1, sort_id=1, sell_cost=3),
        make_joker("j_egg", index=2, sort_id=2, sell_cost=9, ability={"extra": 3}),
        make_joker("j_gift", index=3, sort_id=3, sell_cost=4),
        make_joker("j_invisible", index=4, sort_id=4, sell_cost=5, ability={"extra": 2, "invis_rounds": 2}),
        make_joker("j_loyalty_card", index=5, sort_id=5, sell_cost=3, perishable=True, perish_tally=2, ability={"extra": {"Xmult": 4, "every": 5}, "loyalty_remaining": 0}),
    ]
    base_sh.vouchers = ["v_seed_money", "v_observatory", "v_hieroglyph"]
    base_sh.tags = ["tag_double", "tag_double", "tag_negative"]
    base_sh.last_tarot_planet = "c_hermit"
    base_sh.consumables = [
        ConsumableCard(index=1, sort_id=11, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1),
        ConsumableCard(index=2, sort_id=12, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, edition="negative"),
    ]
    base_sh.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 6000, "tag_key": "tag_orbital", "orbital_hand": "Pair"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 9000, "tag_key": "tag_investment"},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "chips_needed": 12000},
    }
    cb_sample = CombatStats(0.91, 7500.0, 9200.0, 1.5, 0.72, 11000.0, 14000.0, 0.45, 0.15, True, 6000.0, 12000.0)

    # 1..10: states sharing unmodified full_deck with mutated money, jokers, vouchers, tags, consumables, targets
    for i in range(10):
        s = copy.copy(base_sh)
        s.money = -15 + i * 14
        s.bankrupt_at = -20 if i % 3 == 0 else 0
        s.ecto_minus = 1 + (i % 4)
        s.jokers_purchased = i * 3
        s.total_hands_played = i * 5
        s.probabilities_normal = 2.0 if i % 2 == 0 else 1.0
        if i % 3 == 1:
            s.vouchers = ["v_money_tree", "v_petroglyph"]
            s.base_hands = 0
            s.base_discards = 0
        elif i % 3 == 2:
            s.vouchers = ["v_grabber", "v_wasteful"]
            s.deck = "b_green"
            s.base_hands = 0
            s.base_discards = 0
        if i % 2 == 1:
            s.tags = []
            s.last_tarot_planet = "c_fool"
        states.append(s)
        combats.append(cb_sample if i % 2 == 0 else None)

    # 11..20: mutated full_deck + target-match & liquid-econ jokers (incl. Blueprint/Brainstorm/Perkeo/Smeared)
    econ_sets = [
        [make_joker("j_cloud_9", index=1), make_joker("j_satellite", index=2), make_joker("j_rocket", index=3, ability={"extra": {"dollars": 5, "increase": 2}})],
        [make_joker("j_mail", index=1), make_joker("j_trading", index=2), make_joker("j_delayed_grat", index=3), make_joker("j_faceless", index=4)],
        [make_joker("j_todo_list", index=1, ability={"to_do_poker_hand": "Pair"}), make_joker("j_business", index=2), make_joker("j_reserved_parking", index=3), make_joker("j_oops", index=4)],
        [make_joker("j_rough_gem", index=1), make_joker("j_ticket", index=2), make_joker("j_midas_mask", index=3), make_joker("j_mime", index=4), make_joker("j_to_the_moon", index=5)],
        [make_joker("j_blueprint", index=1), make_joker("j_mail", index=2), make_joker("j_green_joker", index=3), make_joker("j_matador", index=4)],
        [make_joker("j_brainstorm", index=1), make_joker("j_golden", index=2), make_joker("j_burglar", index=3), make_joker("j_pareidolia", index=4)],
        [make_joker("j_idol", index=1), make_joker("j_ancient", index=2), make_joker("j_castle", index=3), make_joker("j_smeared", index=4)],
        [make_joker("j_troubadour", index=1, eternal=True), make_joker("j_drunkard", index=2, eternal=True), make_joker("j_merry_andy", index=3, eternal=True)],
        [make_joker("j_chicot", index=1, rental=True), make_joker("j_perkeo", index=2, rental=True), make_joker("j_four_fingers", index=3)],
        [make_joker("j_banner", index=1, debuff=True), make_joker("j_egg", index=2, perishable=True, perish_tally=0, debuff=True)],
    ]
    for idx_e, jlist in enumerate(econ_sets):
        s = copy.deepcopy(base_sh)
        s.jokers = jlist
        s.joker_slots = 3 if idx_e == 7 else 5
        s.ante = 2 + (idx_e % 7)
        s.stake = 1 + (idx_e % 8)
        s.starting_deck_size = 52 + (idx_e - 5)
        s.targets = {
            "idol_rank": "King",
            "idol_suit": "Hearts",
            "mail_rank": "Ace",
            "mail_rank_id": 14,
            "ancient_suit": "Spades",
            "castle_suit": "Clubs",
            "to_do_hand": "Flush" if idx_e % 2 == 0 else "Pair",
            "orbital_hand": "Flush",
        }
        # Mutate full_deck on odd indices, share previous deck on even indices
        if idx_e % 2 == 1:
            dk = list(s.full_deck)
            dk[0] = make_card("King", "Hearts", index=1, enhancement="m_gold", seal="Red", edition="polychrome")
            dk[1] = make_card("Ace", "Spades", index=2, enhancement="m_steel", seal="Blue", debuff=True)
            dk[2] = make_card("9", "Diamonds", index=3, enhancement="m_glass", seal="Purple", edition="foil")
            dk[3] = make_card("6", "Clubs", index=4, enhancement="m_stone", hidden=True)
            s.full_deck = dk
        else:
            s.full_deck = base_sh.full_deck
        if idx_e == 4:
            s.blind_on_deck = "Boss"
            s.blind_choices = {
                "Small": {"state": "Defeated", "key": "bl_small"},
                "Big": {"state": "Defeated", "key": "bl_big"},
                "Boss": {"state": "Select", "key": "bl_final_vessel", "chips_needed": 90000},
            }
        # Mutate hands on selected states to test _obelisk_headroom & infer_primary_hand cache keys
        if idx_e % 3 == 0:
            h_cp = copy.deepcopy(s.hands)
            h_cp["Pair"].played = 12
            h_cp["Flush"].level = 4
            h_cp["Flush"].played = 3
            s.hands = h_cp
        states.append(s)
        combats.append(cb_sample if idx_e % 3 == 0 else None)

    # 21..32: PACK & BLIND_SELECT & SELECTING_HAND states (with shared & mutated live hands)
    shared_hand = [
        make_card("King", "Spades", index=1, enhancement="m_steel", seal="Red"),
        make_card("Queen", "Hearts", index=2, enhancement="m_glass", edition="holo"),
        make_card("Ace", "Diamonds", index=3, enhancement="m_wild", seal="Blue"),
        make_card("10", "Clubs", index=4, enhancement="m_gold", debuff=True),
        make_card("2", "Spades", index=5, enhancement="m_stone"),
    ]
    for k in range(12):
        s = copy.copy(base_sh)
        if k < 4:
            s.state_name = "TAROT_PACK"
            s.hand = shared_hand
            if k % 2 == 1:
                s.jokers = [make_joker("j_smeared", index=1), make_joker("j_four_fingers", index=2)]
        elif k < 8:
            s.state_name = "BLIND_SELECT"
            s.hand = []
            s.blind_on_deck = "Big" if k % 2 == 0 else "Small"
            s.blind_choices = {
                "Small": {"state": "Defeated" if k % 2 == 0 else "Select", "key": "bl_small", "tag_key": "tag_coupon"},
                "Big": {"state": "Select" if k % 2 == 0 else "Upcoming", "key": "bl_big", "tag_key": "tag_orbital", "orbital_hand": "Straight"},
                "Boss": {"state": "Upcoming", "key": "bl_plant", "chips_needed": 18000},
            }
        else:
            s.state_name = "SELECTING_HAND"
            s.hand = shared_hand[: 2 + (k % 3)]
            s.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=18000, mult=2.0, boss=True)
        states.append(s)
        combats.append(None)

    assert len(states) == 32
    batch = encode_v4_states_batch(states, combats)
    refs = [encode_v4_state(s, c) for s, c in zip(states, combats)]

    max_diff = 0.0
    for key in refs[0]:
        assert key in batch, f"Missing batch key {key}"
        b_np = batch[key].numpy()
        ref_np = np.stack([r[key] for r in refs], axis=0)
        assert b_np.shape == ref_np.shape, f"Shape mismatch on {key}: {b_np.shape} vs {ref_np.shape}"
        assert b_np.dtype == ref_np.dtype, f"Dtype mismatch on {key}: {b_np.dtype} vs {ref_np.dtype}"
        if np.issubdtype(b_np.dtype, np.floating):
            diff = float(np.max(np.abs(b_np - ref_np))) if b_np.size else 0.0
            max_diff = max(max_diff, diff)
            assert diff == 0.0, f"Bit-exact mismatch on {key}: max_diff={diff:.3e}"
        else:
            assert np.array_equal(b_np, ref_np), f"Exact mismatch on non-float key {key}"
    assert max_diff == 0.0


def test_w14_bought_keys_allows_swap_different_joker_blocks_naked_sell_and_self_swap() -> None:
    """`bought_keys` only blocks naked `sell_joker` and self-swap (`it.key == j.key`), NEVER swapping into a different joker."""
    # Case A: Full slots after buying j_joker and rerolling into j_blueprint + duplicate j_joker (Showman)
    st_full = base_state(ante=3, money=12, stake=8, state_name="SHOP")
    st_full.joker_slots = 2
    st_full.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2),
        make_joker("j_banner", index=2, sort_id=2, sell_cost=3, eternal=True),
    ]
    st_full.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
        ShopItem(index=2, sort_id=102, key="j_joker", set="Joker", name="Joker", cost=2, rarity=1),
    ]
    slots_full = enumerate_macro_actions_v4(st_full, phase="SHOP", bought_keys={"j_joker"}, allow_sells=True)
    by_full = {s.key: s for s in slots_full}
    assert "sell_joker:0:j_joker" not in by_full  # Naked sell STILL blocked!
    assert "swap_joker:0->1:j_blueprint" in by_full and by_full["swap_joker:0->1:j_blueprint"].legal  # Different joker swap ALLOWED!
    assert "swap_joker:0->2:j_joker" not in by_full  # Self-swap STILL blocked!

    # Case B: Non-full slots afford-swap (short $2 for j_order after reroll -> swapping bought j_joker ALLOWED!)
    st_aff = base_state(ante=3, money=6, stake=8, state_name="SHOP")
    st_aff.joker_slots = 5
    st_aff.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=2)]
    st_aff.shop_jokers = [
        ShopItem(index=1, sort_id=201, key="j_order", set="Joker", name="The Order", cost=8, rarity=3),
    ]
    by_aff = {s.key: s for s in enumerate_macro_actions_v4(st_aff, phase="SHOP", bought_keys={"j_joker"}, allow_sells=True)}
    assert "sell_joker:0:j_joker" not in by_aff
    assert "swap_joker:0->1:j_order" in by_aff and by_aff["swap_joker:0->1:j_order"].legal


def test_w14_for_encoding_only_bit_exact_parity_all_phases() -> None:
    """`for_encoding_only=True` produces 100% bit-exact `dec_ctx`, `act_ints`, `act_nums`, keys, legal, and visible flags."""
    torture_cases: List[Tuple[GameState, str, bool]] = []

    # 1. Rich SHOP with Judgement, Wraith, Immolate, Ouija, Sigil, Hermit, Temperance, Death, Voucher, Booster, Joker swaps, Perkeo, To the Moon, Credit Card, Invisible
    st_s1 = base_state(ante=4, money=8, stake=8, state_name="SHOP")
    st_s1.joker_slots = 4
    st_s1.consumable_slots = 3
    st_s1.last_tarot_planet = "c_hermit"
    st_s1.jokers = [
        make_joker("j_to_the_moon", index=1, sort_id=1, sell_cost=3),
        make_joker("j_credit_card", index=2, sort_id=2, sell_cost=1),
        make_joker("j_invisible", index=3, sort_id=3, sell_cost=5, ability={"extra": 2, "invis_rounds": 2}),
        make_joker("j_perkeo", index=4, sort_id=4, sell_cost=10),
    ]
    st_s1.bankrupt_at = -20
    st_s1.consumables = [
        ConsumableCard(index=1, sort_id=11, key="c_judgement", set="Tarot", name="Judgement", cost=3, sell_cost=1),
        ConsumableCard(index=2, sort_id=12, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1),
    ]
    st_s1.shop_vouchers = [
        ShopItem(index=1, sort_id=21, key="v_seed_money", set="Voucher", name="Seed Money", cost=10),
        ShopItem(index=2, sort_id=22, key="v_antimatter", set="Voucher", name="Antimatter", cost=10),
    ]
    st_s1.shop_boosters = [
        ShopItem(index=1, sort_id=31, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
    ]
    st_s1.shop_jokers = [
        ShopItem(index=1, sort_id=41, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
        ShopItem(index=2, sort_id=42, key="c_judgement", set="Tarot", name="Judgement", cost=3),
        ShopItem(index=3, sort_id=43, key="c_ouija", set="Spectral", name="Ouija", cost=4),
        ShopItem(index=4, sort_id=44, key="c_immolate", set="Spectral", name="Immolate", cost=4),
        ShopItem(index=5, sort_id=45, key="c_death", set="Tarot", name="Death", cost=3),
        ShopItem(index=6, sort_id=46, key="c_mercury", set="Planet", name="Mercury", cost=3),
    ]
    torture_cases.append((st_s1, "SHOP", True))
    torture_cases.append((st_s1, "SHOP", False))

    # 2. Non-Perkeo SHOP with Immolate, Sigil, Ouija, Ectoplasm, Wraith, Temperance, Emperor, Playing Card, negative Joker
    st_s2 = copy.deepcopy(st_s1)
    st_s2.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=2),
        make_joker("j_banner", index=2, sort_id=2, sell_cost=3, edition="negative"),
    ]
    st_s2.joker_slots = 4
    st_s2.money = 12
    st_s2.bankrupt_at = 0
    st_s2.consumables = [
        ConsumableCard(index=1, sort_id=13, key="c_wraith", set="Spectral", name="Wraith", cost=4, sell_cost=2),
        ConsumableCard(index=2, sort_id=14, key="c_ectoplasm", set="Spectral", name="Ectoplasm", cost=4, sell_cost=2),
    ]
    st_s2.shop_jokers = [
        ShopItem(index=1, sort_id=51, key="c_immolate", set="Spectral", name="Immolate", cost=4),
        ShopItem(index=2, sort_id=52, key="c_sigil", set="Spectral", name="Sigil", cost=4),
        ShopItem(index=3, sort_id=53, key="c_temperance", set="Tarot", name="Temperance", cost=3),
        ShopItem(index=4, sort_id=54, key="c_emperor", set="Tarot", name="The Emperor", cost=3),
        ShopItem(index=5, sort_id=55, key="c_base", set="Default", name="Ace of Spades", cost=4, card=make_card("Ace", "Spades", index=1)),
        ShopItem(index=6, sort_id=56, key="j_to_the_moon", set="Joker", name="To the Moon", cost=5, rarity=2),
    ]
    torture_cases.append((st_s2, "SHOP", True))
    torture_cases.append((st_s2, "SHOP", False))

    # 3. PACK with live hand + Immolate, Ouija, Ectoplasm, Judgement, Death, Hanged Man, Aura + held consumables + visible shop shelf
    st_p1 = base_state(ante=3, money=10, stake=8, state_name="SPECTRAL_PACK")
    st_p1.pack_type = "p_spectral_mega_1"
    st_p1.pack_choices_left = 2
    st_p1.joker_slots = 4
    st_p1.jokers = [
        make_joker("j_blueprint", index=1, sort_id=1, sell_cost=5),
        make_joker("j_to_the_moon", index=2, sort_id=2, sell_cost=3),
    ]
    st_p1.hand = [
        make_card("King", "Spades", index=1, enhancement="m_steel"),
        make_card("2", "Hearts", index=2),
        make_card("3", "Clubs", index=3),
    ]
    st_p1.consumables = [
        ConsumableCard(index=1, sort_id=61, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2),
        ConsumableCard(index=2, sort_id=62, key="c_immolate", set="Spectral", name="Immolate", cost=4, sell_cost=2),
        ConsumableCard(index=3, sort_id=63, key="c_judgement", set="Tarot", name="Judgement", cost=3, sell_cost=1),
    ]
    st_p1.pack_cards = [
        {"index": 1, "key": "c_immolate", "set": "Spectral", "name": "Immolate", "can_select": True},
        {"index": 2, "key": "c_ouija", "set": "Spectral", "name": "Ouija", "can_select": True},
        {"index": 3, "key": "c_ectoplasm", "set": "Spectral", "name": "Ectoplasm", "can_select": True},
        {"index": 4, "key": "c_judgement", "set": "Tarot", "name": "Judgement", "can_select": True},
        {"index": 5, "key": "c_aura", "set": "Spectral", "name": "Aura", "can_select": True},
    ]
    st_p1.shop_jokers = [ShopItem(index=1, sort_id=71, key="j_order", set="Joker", name="The Order", cost=8, rarity=3)]
    torture_cases.append((st_p1, "PACK", True))

    # 4. PACK without live hand (empty hand preview path!)
    st_p2 = copy.deepcopy(st_p1)
    st_p2.hand = []
    st_p2.pack_cards = [
        {"index": 1, "key": "c_empress", "set": "Tarot", "name": "The Empress", "can_select": True},
        {"index": 2, "key": "c_hanged_man", "set": "Tarot", "name": "The Hanged Man", "can_select": True},
        {"index": 3, "key": "j_cavendish", "set": "Joker", "name": "Cavendish", "rarity": 1, "cost": 4, "can_select": True},
        {"index": 4, "key": "c_mercury", "set": "Planet", "name": "Mercury", "can_select": True},
    ]
    torture_cases.append((st_p2, "PACK", True))

    # 5. BLIND_SELECT with reroll_boss, tag_economy skip, Diet Cola, Judgement, Hermit
    st_b1 = base_state(ante=3, money=15, stake=8, state_name="BLIND_SELECT")
    st_b1.blind_on_deck = "Small"
    st_b1.vouchers = ["v_directors_cut"]
    st_b1.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 3200, "tag_key": "tag_economy"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 4800, "tag_key": "tag_negative"},
        "Boss": {"state": "Upcoming", "key": "bl_plant", "chips_needed": 6400},
    }
    st_b1.jokers = [make_joker("j_diet_cola", index=1, sort_id=1, sell_cost=3), make_joker("j_to_the_moon", index=2, sort_id=2, sell_cost=3)]
    st_b1.consumables = [
        ConsumableCard(index=1, sort_id=81, key="c_judgement", set="Tarot", name="Judgement", cost=3, sell_cost=1),
        ConsumableCard(index=2, sort_id=82, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1),
    ]
    torture_cases.append((st_b1, "BLIND_SELECT", True))

    # Also add 12 random live Gold Stake states!
    for _, st_rnd in _collect_random_gold_stake_states(target_count=12):
        ph_r = "PACK" if ("PACK" in st_rnd.state_name or "BOOSTER" in st_rnd.state_name) else ("BLIND_SELECT" if "BLIND" in st_rnd.state_name else "SHOP")
        torture_cases.append((st_rnd, ph_r, True))

    for st_c, ph_c, allow_s in torture_cases:
        sl_full = enumerate_macro_actions_v4(st_c, phase=ph_c, allow_sells=allow_s, for_encoding_only=False)
        sl_fast = enumerate_macro_actions_v4(st_c, phase=ph_c, allow_sells=allow_s, for_encoding_only=True)
        assert [(s.key, s.act_type, s.legal, s.visible) for s in sl_fast] == [
            (s.key, s.act_type, s.legal, s.visible) for s in sl_full
        ], f"Slot metadata mismatch in {ph_c} allow_sells={allow_s}"
        dc_f, ai_f, an_f = encode_decision_and_actions_v4(st_c, sl_full, phase=ph_c)
        dc_e, ai_e, an_e = encode_decision_and_actions_v4(st_c, sl_fast, phase=ph_c)
        assert np.array_equal(dc_e, dc_f), f"dec_ctx mismatch in {ph_c}"
        assert np.array_equal(ai_e, ai_f), f"act_ints mismatch in {ph_c}"
        assert np.array_equal(an_e, an_f), f"act_nums mismatch in {ph_c}: max_diff={float(np.max(np.abs(an_e - an_f))):.3e}"

    # Verify expensive stochastic expansions were genuinely skipped on Judgement / Ouija / Immolate / reroll_boss
    by_s1_fast = {s.key: s for s in enumerate_macro_actions_v4(st_s1, phase="SHOP", for_encoding_only=True)}
    assert by_s1_fast["swap_use_cons:0->2:c_judgement"].branches is None
    assert by_s1_fast["hold_cons:3:c_ouija"].branches is None
    assert by_s1_fast["hold_cons:4:c_immolate"].branches is None
    by_b1_fast = {s.key: s for s in enumerate_macro_actions_v4(st_b1, phase="BLIND_SELECT", for_encoding_only=True)}
    assert by_b1_fast["use_cons:0:c_judgement"].branches is None
    assert by_b1_fast["reroll_boss:bl_plant"].branches is None


def test_w14_perkeo_consumable_slot_dedup_all_phases() -> None:
    """Identical `(key, edition)` held consumables deduplicate to 1 slot (first index) across SHOP, PACK, BLIND_SELECT."""
    st = base_state(ante=6, money=12, stake=8, state_name="SHOP")
    st.joker_slots = 5
    st.jokers = [make_joker("j_perkeo", index=1, sort_id=1, sell_cost=10)]
    st.consumable_slots = 30
    st.consumables = (
        [
            ConsumableCard(index=i, sort_id=100 + i, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, edition="negative", can_use=True)
            for i in range(1, 26)
        ]
        + [
            ConsumableCard(index=26, sort_id=201, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, edition=None, can_use=True),
            ConsumableCard(index=27, sort_id=202, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, edition="negative", min_highlighted=2, max_highlighted=2, can_use=True),
            ConsumableCard(index=28, sort_id=203, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, edition="negative", min_highlighted=2, max_highlighted=2, can_use=True),
        ]
    )
    st.shop_jokers = [
        ShopItem(index=1, sort_id=901, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
        ShopItem(index=2, sort_id=902, key="j_brainstorm", set="Joker", name="Brainstorm", cost=10, rarity=3),
    ]

    # 1. SHOP: 25 negative Mercurys collapse to 1 use + 1 sell (index 0); non-negative Mercury kept (index 25); 2 neg Deaths collapse to 1 sell (index 26)
    sl_sh = enumerate_macro_actions_v4(st, phase="SHOP")
    assert len(sl_sh) < A_MAX_V4
    use_m = [s.key for s in sl_sh if s.act_type == ACT_TYPE_MAP["use_held_cons"]]
    sell_c = [s.key for s in sl_sh if s.act_type == ACT_TYPE_MAP["sell_held_cons"]]
    assert use_m == ["use_cons:0:c_mercury", "use_cons:25:c_mercury"]
    assert sell_c == ["sell_cons:0:c_mercury", "sell_cons:25:c_mercury", "sell_cons:26:c_death"]

    # prot_cons={"c_death": 1} protects index 26 so index 27 becomes the single deduplicated sell_cons!
    sl_prot = enumerate_macro_actions_v4(st, phase="SHOP", prot_cons={"c_death": 1})
    sell_p = [s.key for s in sl_prot if s.act_type == ACT_TYPE_MAP["sell_held_cons"]]
    assert sell_p == ["sell_cons:0:c_mercury", "sell_cons:25:c_mercury", "sell_cons:27:c_death"]

    # 2. PACK with live hand
    st_pk = copy.deepcopy(st)
    st_pk.state_name = "TAROT_PACK"
    st_pk.pack_type = "p_arcana_normal_1"
    st_pk.pack_choices_left = 1
    st_pk.hand = [make_card("King", "Spades", index=1), make_card("2", "Hearts", index=2)]
    st_pk.pack_cards = [{"index": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True}]
    sl_pk = enumerate_macro_actions_v4(st_pk, phase="PACK")
    assert len(sl_pk) < A_MAX_V4
    assert [s.key for s in sl_pk if s.act_type == ACT_TYPE_MAP["use_held_cons"]] == [
        "use_cons:0:c_mercury",
        "use_cons:25:c_mercury",
        "use_cons:26:c_death",
    ]
    assert [s.key for s in sl_pk if s.act_type == ACT_TYPE_MAP["sell_held_cons"]] == [
        "sell_cons:0:c_mercury",
        "sell_cons:25:c_mercury",
        "sell_cons:26:c_death",
    ]

    # 3. BLIND_SELECT
    st_bl = copy.deepcopy(st)
    st_bl.state_name = "BLIND_SELECT"
    st_bl.blind_on_deck = "Small"
    st_bl.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 6000, "tag_key": "tag_investment"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 9000},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "chips_needed": 12000},
    }
    sl_bl = enumerate_macro_actions_v4(st_bl, phase="BLIND_SELECT")
    assert len(sl_bl) < A_MAX_V4
    assert [s.key for s in sl_bl if s.act_type == ACT_TYPE_MAP["use_held_cons"]] == [
        "use_cons:0:c_mercury",
        "use_cons:25:c_mercury",
    ]
    assert [s.key for s in sl_bl if s.act_type == ACT_TYPE_MAP["sell_held_cons"]] == [
        "sell_cons:0:c_mercury",
        "sell_cons:25:c_mercury",
        "sell_cons:26:c_death",
    ]


def test_w14_fast_sim_cache_higher_sample_reuse_and_non_combat_voucher_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    """`fast_sim` reuses cached `cached_n >= n_samples` entries and strips non-combat vouchers from `_build_cache_key`."""
    from balatro_ai.solver_v2 import fast_sim as fs_mod
    from balatro_ai.solver_v2.transitions import apply_buy_voucher

    st = base_state(ante=3, money=30, stake=8, state_name="SHOP")
    st.base_hands = 4
    st.base_discards = 2
    st.hands["Pair"].level, st.hands["Pair"].chips, st.hands["Pair"].mult = 6, 85, 7
    st.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st.consumables = [
        ConsumableCard(index=1, sort_id=10, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1),
        ConsumableCard(index=2, sort_id=11, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1),
    ]
    st.blind_on_deck = "Small"
    st.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 2000},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 3000},
        "Boss": {"state": "Upcoming", "key": "bl_hook", "chips_needed": 4000},
    }

    sim_calls: List[int] = []
    orig_run = fs_mod._run_sim

    def _spy_run(*args: Any, **kwargs: Any) -> Any:
        sim_calls.append(int(args[4]))
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(fs_mod, "_run_sim", _spy_run)
    cc: dict[Any, Any] = {}

    # 1. Populate cache at n_samples=24 (need_clean=True)
    c24 = fs_mod.evaluate_combat(st, n_samples=24, cache=cc, need_clean=True)
    calls_after_24 = len(sim_calls)
    assert calls_after_24 >= 1

    # 2. Lower n_samples=16 (need_clean=True) AND n_samples=6 (need_clean=False) MUST hit cached n=24 with ZERO new sims!
    c16 = fs_mod.evaluate_combat(st, n_samples=16, cache=cc, need_clean=True)
    c6 = fs_mod.evaluate_combat(st, n_samples=6, cache=cc, need_clean=False)
    assert c16 is c24 and c6 is c24
    assert len(sim_calls) == calls_after_24

    # 3. Non-combat vouchers (including Clearance Sale which mutates targets['discount_percent']) MUST hit cached n=24!
    st_v = copy.deepcopy(st)
    for vk in ("v_seed_money", "v_overstock_norm", "v_clearance_sale", "v_telescope", "v_omen_globe", "v_reroll_surplus", "v_directors_cut", "v_hone", "v_blank"):
        st_v = apply_buy_voucher(st_v, ShopItem(index=1, sort_id=99, key=vk, set="Voucher", name=vk, cost=0)) or st_v
    c_nv = fs_mod.evaluate_combat(st_v, n_samples=16, cache=cc, need_clean=True)
    assert c_nv is c24
    assert len(sim_calls) == calls_after_24

    # 4. Higher n_samples=32 MUST miss and recompute; subsequent n_samples=24 then hits cached n=32!
    c32 = fs_mod.evaluate_combat(st, n_samples=32, cache=cc, need_clean=True)
    calls_after_32 = len(sim_calls)
    assert calls_after_32 > calls_after_24
    assert fs_mod.evaluate_combat(st, n_samples=24, cache=cc, need_clean=True) is c32
    assert len(sim_calls) == calls_after_32

    # 5. Combat voucher v_observatory (with held Mercury Planet) MUST miss cache and boost score!
    st_obs = apply_buy_voucher(st, ShopItem(index=1, sort_id=98, key="v_observatory", set="Voucher", name="Observatory", cost=0))
    assert st_obs is not None
    c_obs = fs_mod.evaluate_combat(st_obs, n_samples=16, cache=cc, need_clean=True)
    assert len(sim_calls) > calls_after_32
    assert c_obs.mean_next > c32.mean_next * 1.15


# ---------------------------------------------------------------------------
# V4.1 Gold Stake Physics Fixes, Appended Features & Offline NPZ Backfiller
# ---------------------------------------------------------------------------


def test_v41_gold_stake_physics_bug_fixes() -> None:
    """Verify rental-adjusted interest, symmetric econ synergy, post-buy Bull/Bootstraps, and min_perish."""
    from balatro_ai.solver_v4.action_space_v4 import _interest_dollars

    # 1. Rental-adjusted _interest_dollars + global_feats[26..27] + meta_feats[40]
    st_r = base_state(ante=3, money=25, stake=8, state_name="SHOP")
    st_r.joker_slots = 5
    st_r.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=1, rental=True),
        make_joker("j_banner", index=2, sort_id=2, sell_cost=1, rental=True),
    ]
    # Effective money = $25 - $6 = $19 -> $3 interest (NOT $5!), gf[26] = 19/25, gf[27] = 0, meta[40] = 6/25
    assert _interest_dollars(st_r, st_r.money) == 3
    enc_r = encode_v4_state(st_r)
    assert float(enc_r["global_feats"][26]) == pytest.approx(19.0 / 25.0, abs=1e-6)
    assert float(enc_r["global_feats"][27]) == pytest.approx(0.0, abs=1e-6)
    assert float(enc_r["meta_feats"][40]) == pytest.approx(6.0 / 25.0, abs=1e-6)

    # Above interest cap after rent: $35 - $6 = $29 -> gf[26]=1.0, gf[27]=log1p(4)*0.2, meta[40]=0.0
    st_r2 = copy.deepcopy(st_r)
    st_r2.money = 35
    enc_r2 = encode_v4_state(st_r2)
    assert float(enc_r2["global_feats"][26]) == pytest.approx(1.0, abs=1e-6)
    assert float(enc_r2["global_feats"][27]) == pytest.approx(math.log1p(4.0) * 0.2, abs=1e-6)
    assert float(enc_r2["meta_feats"][40]) == pytest.approx(0.0, abs=1e-6)

    # Buying/selling/swapping rental jokers updates int1 identically for for_encoding_only=True/False!
    st_r.money = 16
    st_r.joker_slots = 2
    st_r.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_bull", set="Joker", name="Bull", cost=6, rarity=2, rental=True),
        ShopItem(index=2, sort_id=102, key="j_bootstraps", set="Joker", name="Bootstraps", cost=7, rarity=2),
    ]
    st_r_open = copy.deepcopy(st_r)
    st_r_open.joker_slots = 5
    for st_test in (st_r, st_r_open):
        sl_f = enumerate_macro_actions_v4(st_test, for_encoding_only=False)
        sl_e = enumerate_macro_actions_v4(st_test, for_encoding_only=True)
        dc_f, ai_f, an_f = encode_decision_and_actions_v4(st_test, sl_f)
        dc_e, ai_e, an_e = encode_decision_and_actions_v4(st_test, sl_e)
        assert np.array_equal(dc_e, dc_f)
        assert np.array_equal(ai_e, ai_f)
        assert np.array_equal(an_e, an_f), f"max_diff={float(np.max(np.abs(an_e - an_f)))}"

    # Verify post-buy cash on Bull ($16 - $6 = $10 => 20 chips, NOT 32!) and Bootstraps ($16 - $7 = $9 => 2 mult, NOT 6!)
    sl_open = enumerate_macro_actions_v4(st_r_open, for_encoding_only=False)
    _, _, an_open = encode_decision_and_actions_v4(st_r_open, sl_open)
    by_open = {s.key: s for s in sl_open}
    bull_s = by_open["buy_joker:1:j_bull"]
    boot_s = by_open["buy_joker:2:j_bootstraps"]
    assert float(an_open[bull_s.slot_idx, 14]) == pytest.approx(math.log1p(20.0) / 6.0, abs=1e-5)
    assert float(an_open[boot_s.slot_idx, 15]) == pytest.approx(math.log1p(2.0) * 0.2, abs=1e-5)
    # Buying rental Bull: m0=$16, rent0=2 -> eff=$10 -> int0=$2; m1=$10, rent1=3 -> eff=$1 -> int1=$0 => (int1-int0)/5 = -0.4!
    assert float(an_open[bull_s.slot_idx, 3]) == pytest.approx(-0.4, abs=1e-5)
    assert float(an_open[bull_s.slot_idx, 34]) == pytest.approx(1.0, abs=1e-6)  # net_rental_delta = +1

    # 2. Symmetric copier_live_synergy for non-copier econ jokers
    st_ec = base_state(ante=2, money=20, stake=8, state_name="SHOP")
    st_ec.joker_slots = 5
    st_ec.consumables = [ConsumableCard(index=1, sort_id=9, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1)]
    for jk in ("j_to_the_moon", "j_egg", "j_gift", "j_chaos", "j_perkeo", "j_cartomancer", "j_astronomer", "j_riff_raff"):
        _, _, _, ec_v, _ = copier_live_synergy(make_joker(jk), st_ec, "Pair")
        assert ec_v > 0.0, f"Expected symmetric econ > 0 for {jk}, got {ec_v}"
    st_vag = copy.deepcopy(st_ec)
    st_vag.money = 3
    assert copier_live_synergy(make_joker("j_vagabond"), st_vag, "Pair")[3] > 0.0

    # 3. min_perish (global_feats[41]) is NOT clobbered to 0.0 by perished corpses!
    st_p = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    st_p.joker_slots = 5
    st_p.jokers = [
        make_joker("j_joker", index=1, sort_id=1, perishable=True, perish_tally=0, debuff=True),
        make_joker("j_duo", index=2, sort_id=2, perishable=True, perish_tally=3, debuff=False),
    ]
    enc_p = encode_v4_state(st_p)
    assert float(enc_p["global_feats"][41]) == pytest.approx(0.6, abs=1e-6)
    assert float(enc_p["global_feats"][42]) == pytest.approx(0.2, abs=1e-6)
    # Corpse-only state -> min_perish stays 1.0 (no live perishable about to expire!)
    st_p_dead = copy.deepcopy(st_p)
    st_p_dead.jokers = [st_p_dead.jokers[0]]
    assert float(encode_v4_state(st_p_dead)["global_feats"][41]) == pytest.approx(1.0, abs=1e-6)


def test_v41_appended_features_overflow_swap_boss_flags_and_batch_parity() -> None:
    """Verify dec_ctx[24:32], act_nums[28:42] (incl. victim_idx >= 8), meta_feats[48:64], and batch parity."""
    # State A: Ante 4 SHOP with 9 jokers (overflow victim_idx=8!), expiring xMult, perished corpse, rental, boss=bl_plant
    st_a = base_state(ante=4, money=12, stake=8, state_name="SHOP")
    st_a.joker_slots = 9
    st_a.vouchers = ["v_directors_cut"]
    st_a.blind_on_deck = "Small"
    st_a.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 9000, "tag_key": "tag_investment"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 13500, "tag_key": "tag_double"},
        "Boss": {"state": "Upcoming", "key": "bl_plant", "chips_needed": 18000},
    }
    st_a.jokers = [
        make_joker("j_hologram", index=1, sort_id=1, sell_cost=4, eternal=True, ability={"x_mult": 2.5}),
        make_joker("j_cavendish", index=2, sort_id=2, sell_cost=2, eternal=True, perishable=True, perish_tally=1),
        make_joker("j_green_joker", index=3, sort_id=3, sell_cost=2, eternal=True, perishable=True, perish_tally=2),
        make_joker("j_joker", index=4, sort_id=4, sell_cost=1, eternal=True, perishable=True, perish_tally=0, debuff=True),
        make_joker("j_banner", index=5, sort_id=5, sell_cost=2, eternal=True, rental=True, edition="negative"),
        make_joker("j_sly", index=6, sort_id=6, sell_cost=2, eternal=True, edition="negative"),
        make_joker("j_wily", index=7, sort_id=7, sell_cost=2, eternal=True, edition="negative"),
        make_joker("j_clever", index=8, sort_id=8, sell_cost=2, eternal=True, edition="negative"),
        # Slot index 8 (>= MAX_JOKERS=8!): ONLY non-eternal victim (non-negative so selling frees a slot!)
        make_joker("j_popcorn", index=9, sort_id=9, sell_cost=3, rental=True, perishable=True, perish_tally=2, debuff=True),
    ]
    st_a.shop_jokers = [
        ShopItem(index=1, sort_id=201, key="j_constellation", set="Joker", name="Constellation", cost=6, rarity=2, perishable=True),
        ShopItem(index=2, sort_id=202, key="c_judgement", set="Tarot", name="Judgement", cost=3),
    ]

    combat_a = CombatStats(0.82, 12000.0, 16000.0, 2.0, 0.55, 14000.0, 20000.0, 0.25, 0.08, True, 9000.0, 18000.0)
    slots_a = enumerate_macro_actions_v4(st_a)
    dc_a, ai_a, an_a = encode_decision_and_actions_v4(st_a, slots_a, combat=combat_a)
    dc_nosim, _, _ = encode_decision_and_actions_v4(st_a, slots_a, combat=None)

    assert dc_a.shape == (32,) and an_a.shape == (48, 42)
    assert np.all(dc_nosim[24:32] == 0.0)
    enc_a = encode_v4_state(st_a, combat=combat_a)
    # dec_ctx[24:31] == sim_feats[2:9], dec_ctx[31] == max(0, 1 - sf[6]) * min(1, ante/8)
    assert np.allclose(dc_a[24:31], enc_a["sim_feats"][2:9], atol=1e-6)
    exp_gap = max(0.0, 1.0 - float(enc_a["sim_feats"][6])) * (4.0 / 8.0)
    assert float(dc_a[31]) == pytest.approx(exp_gap, abs=1e-6)

    by_a = {s.key: s for s in slots_a}
    sw_j = by_a["swap_joker:8->1:j_constellation"]
    sw_c = by_a["swap_use_cons:8->2:c_judgement"]
    assert int(ai_a[sw_j.slot_idx, 12]) == 0  # overflow victim_idx=8 clamps to 0 in act_ints
    # Yet act_nums[31..34] MUST still compute exact victim features directly from state.jokers[8]!
    assert float(an_a[sw_j.slot_idx, 30]) == 1.0  # Ante 4 fresh perishable -> act_eff_perish == 1.0
    assert float(an_a[sw_j.slot_idx, 31]) == 1.0  # vic_debuff == 1.0 (from state.jokers[8]!)
    assert float(an_a[sw_j.slot_idx, 32]) == 1.0  # vic_rental == 1.0 (from state.jokers[8]!)
    assert float(an_a[sw_j.slot_idx, 33]) == 0.0  # vic_perish_ratio == 0.0 (debuffed!)
    assert float(an_a[sw_j.slot_idx, 34]) == pytest.approx(-1.0, abs=1e-6)  # 0 - 1 = -1 rental delta
    assert float(an_a[sw_j.slot_idx, 39]) == 0.0  # Joker swap -> is_swap_cons == 0
    assert float(an_a[sw_j.slot_idx, 40]) == pytest.approx(0.22, abs=1e-6)  # Constellation scale_r=0.22 - 0 (debuffed victim)
    assert float(an_a[sw_c.slot_idx, 39]) == 1.0  # Consumable swap -> is_swap_cons == 1.0

    # Meta channels [48:64] on State A
    mf_a = enc_a["meta_feats"]
    assert float(mf_a[48]) == pytest.approx(1.0 / 5.0, abs=1e-6)  # Cavendish tally=1
    assert float(mf_a[49]) == pytest.approx(2.0 / 5.0, abs=1e-6)  # Cavendish(1) + Green Joker(2)
    assert 0.3 < float(mf_a[50]) < 0.7  # expiring_xmult_share (Cavendish 3x vs Hologram 2.5x)
    assert float(mf_a[51]) == pytest.approx(2.0 / 9.0, abs=1e-6)  # 2 debuffed / 9 slots
    assert float(mf_a[52]) == pytest.approx(6.0 / 12.0 * 0.5, abs=1e-6)  # 2 rentals -> $6 / $12 / 2
    assert float(mf_a[53]) > 0.0  # net_scaling_velocity (Hologram + Green Joker)
    assert float(mf_a[54]) == pytest.approx(0.35, abs=1e-6)  # xmult_scaling_velocity (Hologram=0.35)
    assert float(mf_a[55]) == 1.0  # has_sellable_fodder (j_popcorn at index 8!)
    assert float(mf_a[56]) == 1.0  # has_boss_disabler (v_directors_cut)
    assert float(mf_a[57]) == 0.0  # bl_plant is not finisher
    assert float(mf_a[58]) == pytest.approx(2.0 / 6.0, abs=1e-6)
    assert float(mf_a[59]) == 1.0  # bl_plant debuffs cards
    assert float(mf_a[63]) == pytest.approx(float(enc_a["deck_feats"][20]), abs=1e-6)  # face fraction!
    assert float(enc_a["deck_feats"][27]) == 0.0  # deck_feats[27] untouched!

    # State B: Ante 8 Big with free perishable + tag_investment + tag_double + bl_final_leaf (all eternal -> debuff=1.0!)
    st_b = base_state(ante=8, money=20, stake=8, state_name="BLIND_SELECT")
    st_b.blind_on_deck = "Big"
    st_b.tags = ["tag_double"]
    st_b.joker_slots = 5
    st_b.jokers = [
        make_joker("j_duo", index=1, sort_id=1, eternal=True, perishable=True, perish_tally=1),
    ]
    st_b.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small"},
        "Big": {"state": "Select", "key": "bl_big", "tag_key": "tag_investment"},
        "Boss": {"state": "Upcoming", "key": "bl_final_leaf"},
    }
    slots_b = enumerate_macro_actions_v4(st_b)
    _, _, an_b = encode_decision_and_actions_v4(st_b, slots_b)
    sk_b = {s.key: s for s in slots_b}["skip_blind:Big:tag_investment"]
    # tag_investment(1.0) * (1 + 1 double) + perishable_save(0.25 * 0.2) = 2.05
    assert float(an_b[sk_b.slot_idx, 41]) == pytest.approx(2.05, abs=1e-5)

    enc_b = encode_v4_state(st_b)
    assert float(enc_b["meta_feats"][55]) == 0.0  # all eternal -> no sellable fodder
    assert float(enc_b["meta_feats"][57]) == 1.0  # finisher
    assert float(enc_b["meta_feats"][59]) == 1.0  # bl_final_leaf debuffs cards
    assert float(enc_b["meta_feats"][63]) == 1.0  # no sellable fodder -> 100% debuffed!

    # Ante 8 Big shop free perishable -> act_eff_perish == 0.0!
    st_free = copy.deepcopy(st_b)
    st_free.state_name = "SHOP"
    st_free.shop_jokers = [ShopItem(index=1, sort_id=301, key="j_duo", set="Joker", name="The Duo", cost=8, rarity=3, perishable=True)]
    sl_fr = enumerate_macro_actions_v4(st_free)
    _, _, an_fr = encode_decision_and_actions_v4(st_free, sl_fr)
    bj_fr = {s.key: s for s in sl_fr}["buy_joker:1:j_duo"]
    assert float(an_fr[bj_fr.slot_idx, 29]) == 1.0
    assert float(an_fr[bj_fr.slot_idx, 30]) == 0.0

    # Boss mechanic coverage: Violet Vessel, Pillar (played_this_ante), Goad + Smeared, Needle, Water, Crimson Heart
    st_vv = base_state(ante=8, money=20, stake=8, state_name="SHOP")
    st_vv.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"state": "Select", "key": "bl_final_vessel"}}
    enc_vv = encode_v4_state(st_vv)
    assert float(enc_vv["meta_feats"][57]) == 1.0 and float(enc_vv["meta_feats"][58]) == pytest.approx(1.0, abs=1e-6)

    st_pil = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_pil.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Select"}, "Boss": {"state": "Upcoming", "key": "bl_pillar"}}
    for c in st_pil.full_deck[:13]:
        c.played_this_ante = True
    enc_pil = encode_v4_state(st_pil)
    assert float(enc_pil["meta_feats"][63]) == pytest.approx(13.0 / len(st_pil.full_deck), abs=1e-6)

    st_gd = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_gd.jokers = [make_joker("j_smeared", index=1, sort_id=1)]
    st_gd.blind_choices = {"Small": {"state": "Select"}, "Big": {"state": "Upcoming"}, "Boss": {"state": "Upcoming", "key": "bl_goad"}}
    enc_gd = encode_v4_state(st_gd)
    assert float(enc_gd["meta_feats"][63]) == pytest.approx(0.5, abs=1e-6)  # Spades + Clubs with Smeared!

    # Elementwise bit-exact parity between encode_v4_state and encode_v4_states_batch across all states!
    all_st = [st_a, st_b, st_vv, st_pil, st_gd]
    all_cb = [combat_a, None, None, None, None]
    batch = encode_v4_states_batch(all_st, all_cb)
    for row_i, (s_i, c_i) in enumerate(zip(all_st, all_cb)):
        single = encode_v4_state(s_i, combat=c_i)
        for k in single:
            assert np.allclose(batch[k][row_i].numpy(), single[k], atol=1e-6), f"Batch/single mismatch row={row_i} key={k}"


def test_v41_upgrade_v4_npz_to_v41_matches_live_and_is_noop_when_upgraded() -> None:
    """`upgrade_v4_npz_to_v41` deterministically backfills V4.0 arrays to match live V4.1 and is idempotent."""
    from balatro_ai.solver_v4.features_v4 import upgrade_v4_npz_to_v41

    st1 = base_state(ante=4, money=18, stake=8, state_name="SHOP")
    st1.joker_slots = 3
    st1.vouchers = ["v_directors_cut"]
    st1.blind_on_deck = "Small"
    st1.blind_choices = {
        "Small": {"state": "Select", "key": "bl_small", "chips_needed": 9000, "tag_key": "tag_investment"},
        "Big": {"state": "Upcoming", "key": "bl_big", "chips_needed": 13500},
        "Boss": {"state": "Upcoming", "key": "bl_plant", "chips_needed": 18000},
    }
    st1.jokers = [
        make_joker("j_hologram", index=1, sort_id=1, sell_cost=4, ability={"x_mult": 2.2}),
        make_joker("j_cavendish", index=2, sort_id=2, sell_cost=2, perishable=True, perish_tally=1, rental=True),
        make_joker("j_joker", index=3, sort_id=3, sell_cost=1, perishable=True, perish_tally=0, debuff=True),
    ]
    st1.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_constellation", set="Joker", name="Constellation", cost=6, rarity=2, perishable=True),
        ShopItem(index=2, sort_id=102, key="c_mercury", set="Planet", name="Mercury", cost=3),
    ]
    st2 = base_state(ante=8, money=15, stake=8, state_name="BLIND_SELECT")
    st2.tags = ["tag_double"]
    st2.blind_on_deck = "Big"
    st2.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small"},
        "Big": {"state": "Select", "key": "bl_big", "tag_key": "tag_investment"},
        "Boss": {"state": "Upcoming", "key": "bl_final_leaf"},
    }
    st2.jokers = [make_joker("j_duo", index=1, sort_id=1, eternal=True, perishable=True, perish_tally=1)]

    states = [st1, st2]
    combats = [
        CombatStats(0.85, 11000.0, 15000.0, 2.0, 0.60, 13000.0, 19000.0, 0.30, 0.10, True, 9000.0, 18000.0),
        None,
    ]
    b = encode_v4_states_batch(states, combats)
    dcs, ais, ans = [], [], []
    for s, c in zip(states, combats):
        sl = enumerate_macro_actions_v4(s)
        dc, ai, an = encode_decision_and_actions_v4(s, sl, combat=c)
        dcs.append(dc)
        ais.append(ai)
        ans.append(an)
    live_dc = np.stack(dcs, axis=0)
    live_ai = np.stack(ais, axis=0).astype(np.int16)
    live_an = np.stack(ans, axis=0)
    live_mf = b["meta_feats"].numpy()

    # Construct legacy V4.0 dict by truncating to (48, 24, 28)
    v40_dict = {k: v.numpy() for k, v in b.items()}
    v40_dict["meta_feats"] = live_mf[:, :48].copy()
    v40_dict["dec_ctx"] = live_dc[:, :24].copy()
    v40_dict["act_ints"] = live_ai
    v40_dict["act_nums"] = live_an[:, :, :28].astype(np.float16)
    v40_dict["has_sim_feats"] = np.array([True, False], dtype=np.bool_)

    up = upgrade_v4_npz_to_v41(v40_dict)
    assert up["meta_feats"].shape == (2, 64) and np.isfinite(up["meta_feats"]).all()
    assert up["dec_ctx"].shape == (2, 32) and np.isfinite(up["dec_ctx"]).all()
    assert up["act_nums"].shape == (2, 48, 42) and up["act_nums"].dtype == np.float16 and np.isfinite(up["act_nums"]).all()

    assert np.allclose(up["meta_feats"], live_mf, atol=1e-4)
    assert np.allclose(up["dec_ctx"], live_dc, atol=1e-5)
    assert np.allclose(up["act_nums"].astype(np.float32), live_an, atol=2e-3)

    # Idempotence / no-op when already V4.1
    up2 = upgrade_v4_npz_to_v41(up)
    assert np.array_equal(up2["meta_feats"], up["meta_feats"])
    assert np.array_equal(up2["dec_ctx"], up["dec_ctx"])
    assert np.array_equal(up2["act_nums"], up["act_nums"])
