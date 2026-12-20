"""Comprehensive unit tests for Track L1 live-parity bugfixes (#1-#6)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pytest

from conftest import base_state, make_card, make_joker

from balatro_ai.engine.cards import ConsumableCard, GameState, HandInfo, JokerCard, PlayingCard, ShopItem


def _make_live_deck_state(state_name: str = "SELECTING_HAND") -> GameState:
    """Reproduce live Balatro.exe serialization: hand sort_id>0, full_deck & remaining_deck sort_id==0 with duplicates."""
    st = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name=state_name)
    # Hand cards (sort_id > 0, already drawn out of G.deck.cards)
    h0 = make_card("King", "Spades", index=1, sort_id=101, bonus_chips=20)
    h1 = make_card("2", "Clubs", index=2, sort_id=102)
    h2 = make_card("5", "Hearts", index=3, sort_id=103)
    h3 = make_card("7", "Diamonds", index=4, sort_id=104)
    h4 = make_card("9", "Clubs", index=5, sort_id=105)
    h5 = make_card("Jack", "Hearts", index=6, sort_id=106)
    st.hand = [h0, h1, h2, h3, h4, h5]
    # Undrawn remaining_deck (sort_id == 0), deliberately containing duplicates of hand cards!
    rem = [
        PlayingCard(rank="King", rank_id=13, suit="Spades", base_chips=10, bonus_chips=20, sort_id=0),
        PlayingCard(rank="King", rank_id=13, suit="Spades", base_chips=10, bonus_chips=0, sort_id=0),
        PlayingCard(rank="King", rank_id=13, suit="Spades", base_chips=10, bonus_chips=20, edition="foil", sort_id=0),
        PlayingCard(rank="2", rank_id=2, suit="Clubs", base_chips=2, sort_id=0),
        PlayingCard(rank="5", rank_id=5, suit="Hearts", base_chips=5, sort_id=0),
        PlayingCard(rank="Ace", rank_id=14, suit="Spades", base_chips=11, sort_id=0),
    ]
    # full_deck = hand cards stripped to sort_id=0 + remaining_deck
    hand_stripped = [
        PlayingCard(
            rank=c.rank, rank_id=c.rank_id, suit=c.suit, base_chips=c.base_chips,
            bonus_chips=c.bonus_chips, enhancement=c.enhancement, edition=c.edition, seal=c.seal, sort_id=0,
        )
        for c in st.hand
    ]
    st.remaining_deck = rem
    st.full_deck = hand_stripped + [copy.copy(c) for c in rem]
    return st


def _deck_multiset(cards: List[PlayingCard]) -> List[tuple]:
    return sorted(
        (int(c.rank_id or 0), c.suit or "", c.enhancement or "none", c.edition or "", c.seal or "", int(c.bonus_chips or 0))
        for c in cards
    )


def test_fix1_sync_deck_edits_live_sort_id_mismatch_and_remaining_deck_guard() -> None:
    """Fix #1: live hand (sort_id>0) edits/deletions sync to full_deck (sort_id==0) without corrupting remaining_deck."""
    from balatro_ai.solver_v2.transitions import (
        apply_pack_card,
        apply_use_held_consumable,
        preview_hand_consumable,
    )

    # 1. c_trance (Blue seal) on King of Spades (+20 bonus_chips, sort_id=101)
    st = _make_live_deck_state()
    rem_before = _deck_multiset(st.remaining_deck)
    fd_before = _deck_multiset(st.full_deck)
    st.consumables = [ConsumableCard(index=1, sort_id=501, key="c_trance", set="Spectral", name="Trance", min_highlighted=1, max_highlighted=1, can_use=True)]
    nxt_tr = apply_use_held_consumable(st, 0, targets=[1])
    assert nxt_tr is not None
    assert nxt_tr.hand[0].seal == "Blue"
    assert sum(1 for c in nxt_tr.full_deck if c.rank_id == 13 and c.suit == "Spades" and c.bonus_chips == 20 and c.edition is None and c.seal == "Blue") == 1
    # Sibling King of Spades (bonus_chips=0 and edition="foil") must remain untouched
    assert sum(1 for c in nxt_tr.full_deck if c.rank_id == 13 and c.suit == "Spades" and c.bonus_chips == 0 and c.seal is None) == 1
    assert sum(1 for c in nxt_tr.full_deck if c.rank_id == 13 and c.suit == "Spades" and c.edition == "foil" and c.seal is None) == 1
    # CRITICAL SAFETY GUARD: duplicate King of Spades in remaining_deck must NOT be mutated!
    assert _deck_multiset(nxt_tr.remaining_deck) == rem_before
    # Input state untouched
    assert _deck_multiset(st.full_deck) == fd_before

    # 2. c_chariot (Steel) via apply_pack_card on live SPECTRAL/TAROT_PACK state
    st_pk = _make_live_deck_state(state_name="TAROT_PACK")
    st_pk.pack_choices_left = 1
    rem_pk_before = _deck_multiset(st_pk.remaining_deck)
    nxt_ch, ch_t = apply_pack_card(st_pk, {"index": 1, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "can_select": True})
    assert nxt_ch is not None and ch_t is not None and len(ch_t) == 1
    assert sum(1 for c in nxt_ch.full_deck if c.enhancement == "m_steel") == 1
    assert _deck_multiset(nxt_ch.remaining_deck) == rem_pk_before

    # 3. c_hanged_man destroys 2 of Clubs (sort_id=102) in full_deck while preserving duplicate 2 of Clubs in remaining_deck
    st_hm = _make_live_deck_state()
    rem_hm_before = _deck_multiset(st_hm.remaining_deck)
    st_hm.consumables = [ConsumableCard(index=1, sort_id=502, key="c_hanged_man", set="Tarot", name="The Hanged Man", min_highlighted=1, max_highlighted=2, can_use=True)]
    nxt_hm = apply_use_held_consumable(st_hm, 0, targets=[2])
    assert nxt_hm is not None
    assert len(nxt_hm.full_deck) == len(st_hm.full_deck) - 1
    assert sum(1 for c in nxt_hm.full_deck if c.rank_id == 2 and c.suit == "Clubs") == 1
    assert _deck_multiset(nxt_hm.remaining_deck) == rem_hm_before

    # 4. c_death overwrites 2 of Clubs (102) -> King of Spades (101, +20 bonus_chips) in full_deck, remaining_deck untouched
    st_dt = _make_live_deck_state()
    rem_dt_before = _deck_multiset(st_dt.remaining_deck)
    st_dt.consumables = [ConsumableCard(index=1, sort_id=503, key="c_death", set="Tarot", name="Death", min_highlighted=2, max_highlighted=2, can_use=True)]
    nxt_dt = apply_use_held_consumable(st_dt, 0, targets=[2, 1])
    assert nxt_dt is not None
    assert len(nxt_dt.full_deck) == len(st_dt.full_deck)
    assert sum(1 for c in nxt_dt.full_deck if c.rank_id == 2 and c.suit == "Clubs") == 1
    assert sum(1 for c in nxt_dt.full_deck if c.rank_id == 13 and c.suit == "Spades" and c.bonus_chips == 20 and c.edition is None) == 3
    assert _deck_multiset(nxt_dt.remaining_deck) == rem_dt_before

    # 5. c_immolate removes 5 hand cards from full_deck (+$20), remaining_deck duplicates completely intact
    st_im = _make_live_deck_state()
    rem_im_before = _deck_multiset(st_im.remaining_deck)
    st_im.consumables = [ConsumableCard(index=1, sort_id=504, key="c_immolate", set="Spectral", name="Immolate", can_use=True)]
    nxt_im = apply_use_held_consumable(st_im, 0)
    assert nxt_im is not None
    assert nxt_im.money == st_im.money + 20
    assert len(nxt_im.hand) == len(st_im.hand) - 5
    assert len(nxt_im.full_deck) == len(st_im.full_deck) - 5
    assert _deck_multiset(nxt_im.remaining_deck) == rem_im_before

    # 6. Chained edits on same live hand card (c_chariot -> c_trance) must NEVER double-edit a duplicate sort_id=0 card
    st_chain = _make_live_deck_state()
    # Add an already-Steel King of Spades (+20) with sort_id=0 in full_deck to test a_sids guard
    st_chain.full_deck.append(PlayingCard(rank="King", rank_id=13, suit="Spades", base_chips=10, bonus_chips=20, enhancement="m_steel", sort_id=0))
    st_chain.consumables = [
        ConsumableCard(index=1, sort_id=505, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True),
        ConsumableCard(index=2, sort_id=506, key="c_trance", set="Spectral", name="Trance", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    s_step1 = apply_use_held_consumable(st_chain, 0, targets=[1])
    assert s_step1 is not None
    s_step2 = apply_use_held_consumable(s_step1, 0, targets=[1])
    assert s_step2 is not None
    assert sum(1 for c in s_step2.full_deck if c.seal == "Blue") == 1
    assert sum(1 for c in s_step2.full_deck if c.enhancement == "m_steel" and c.seal is None) == 1

    # 7. SHOP synthetic temp_hand preview (hand=[]): syncs BOTH full_deck and remaining_deck when both have sort_id=0
    st_sh = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    st_sh.hand = []
    for c in st_sh.full_deck:
        c.sort_id = 0
    st_sh.remaining_deck = [copy.copy(c) for c in st_sh.full_deck]
    ch_item = ShopItem(index=1, sort_id=701, key="c_chariot", set="Tarot", name="The Chariot", cost=3)
    st_sh.shop_jokers = [ch_item]
    nxt_prev = preview_hand_consumable(st_sh, ch_item)
    assert nxt_prev is not None
    assert sum(1 for c in nxt_prev.full_deck if c.enhancement == "m_steel") == 1
    assert sum(1 for c in nxt_prev.remaining_deck if c.enhancement == "m_steel") == 1

    # 8. Headless sim/env parity (sort_id>0 everywhere, disjoint remaining_deck): c_cryptid does not leak into remaining_deck
    st_hl = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st_hl.hand = [copy.copy(st_hl.full_deck[i]) for i in range(5)]
    for i, c in enumerate(st_hl.hand, start=1):
        c.index = i
    st_hl.remaining_deck = list(st_hl.full_deck[5:])
    st_hl.consumables = [ConsumableCard(index=1, sort_id=507, key="c_cryptid", set="Spectral", name="Cryptid", min_highlighted=1, max_highlighted=1, can_use=True)]
    nxt_cr = apply_use_held_consumable(st_hl, 0, targets=[1])
    assert nxt_cr is not None
    assert len(nxt_cr.full_deck) == len(st_hl.full_deck) + 2
    assert len(nxt_cr.remaining_deck) == len(st_hl.remaining_deck)


def test_fix2_ankh_full_joker_slots_blocked_and_presell_unlock() -> None:
    """Fix #2: c_ankh blocked at full slots (or joker_slots<=1); solve_pack unlocks via pre-sell, never direct pick."""
    from balatro_ai.solver_v2.search import V2SolverContext, solve_pack
    from balatro_ai.solver_v2.transitions import (
        _can_use_consumable,
        apply_buy_and_use_consumable,
        apply_pack_card,
        apply_use_held_consumable,
    )
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 1. transitions.py: 5/5 non-eternal jokers MUST block c_ankh everywhere
    st5 = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SPECTRAL_PACK")
    st5.joker_slots = 5
    st5.pack_choices_left = 1
    st5.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=1),
        make_joker("j_cavendish", index=2, sort_id=2, sell_cost=2, eternal=True),
        make_joker("j_duo", index=3, sort_id=3, sell_cost=4, eternal=True),
        make_joker("j_hanging_chad", index=4, sort_id=4, sell_cost=2, eternal=True),
        make_joker("j_photograph", index=5, sort_id=5, sell_cost=2, eternal=True),
    ]
    st5.consumables = [ConsumableCard(index=1, sort_id=51, key="c_ankh", set="Spectral", name="Ankh", can_use=True)]
    ankh_shop = ShopItem(index=1, sort_id=52, key="c_ankh", set="Spectral", name="Ankh", cost=4)
    st5.shop_jokers = [ankh_shop]
    assert not _can_use_consumable(st5, "c_ankh", "Spectral")
    assert apply_use_held_consumable(st5, 0) is None
    assert apply_buy_and_use_consumable(st5, ankh_shop) is None
    assert apply_pack_card(st5, {"index": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "can_select": True}) == (None, None)

    # joker_slots <= 1 also blocks c_ankh
    st1 = base_state(deck="b_yellow", ante=2, money=10, stake=8, state_name="SHOP")
    st1.joker_slots = 1
    st1.jokers = [make_joker("j_joker", index=1, sort_id=1)]
    assert not _can_use_consumable(st1, "c_ankh", "Spectral")

    # 2. solve_pack at 5/5 slots: NEVER direct pack_select(c_ankh), DOES unlock via sell_joker
    class _AnkhValueModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array(
                [0.95 if sum(1 for j in s.jokers if j.key in ("j_cavendish", "j_duo", "j_hanging_chad", "j_photograph")) >= 5 else 0.40 for s, _ in states],
                dtype=np.float32,
            )

    ctx = V2SolverContext(model=_AnkhValueModel(), n_sim_samples=8)
    for bridge_flag in (False, True):
        st5.pack_cards = [{"index": 1, "sort_id": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "can_select": bridge_flag}]
        dec = solve_pack(st5, ctx=ctx)
        assert dec.action == "sell_joker" and dec.index == 1, f"5/5 c_ankh (can_select={bridge_flag}) must sell weak joker 1, got {dec}"

    # 3. 5/5 ALL-eternal jokers: cannot pre-sell and cannot direct pick -> pack_skip
    st5_et = copy.deepcopy(st5)
    st5_et.jokers[0].eternal = True
    st5_et.jokers[0].can_sell = False
    st5_et.pack_cards = [{"index": 1, "sort_id": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "can_select": True}]
    dec_et = solve_pack(st5_et, ctx=ctx)
    assert dec_et.action == "pack_skip", f"5/5 all-eternal c_ankh must pack_skip, got {dec_et}"

    # 4. bot_bridge.lua structural verification: can_use_ankh + card:check_use guards
    lua_src = (Path(__file__).resolve().parents[1] / "mod" / "bot_bridge.lua").read_text(encoding="utf-8")
    assert "joker_slots <= 1 or #G.jokers.cards >= joker_slots" in lua_src
    assert lua_src.count("pcall(card.check_use, card)") >= 3


def test_fix3_j_oops_passives_and_branch_reset() -> None:
    """Fix #3: j_oops updates probabilities_normal on buy/sell and resets cleanly in consumable branch expansion."""
    from balatro_ai.solver_v2.transitions import (
        apply_buy_joker,
        apply_sell_joker,
        apply_use_held_consumable,
        expand_consumable_eval_branches,
        _joker_spawn_branches,
    )

    st = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    st.probabilities_normal = 1.0
    st.raw = {"live": True}
    oops_it = ShopItem(index=1, sort_id=91, key="j_oops", set="Joker", name="Oops! All 6s", cost=4, rarity=2)
    st.shop_jokers = [oops_it]

    # Buy 1st and 2nd j_oops -> 1.0 -> 2.0 -> 4.0
    s1 = apply_buy_joker(st, oops_it)
    assert s1 is not None and math.isclose(s1.probabilities_normal, 2.0, abs_tol=1e-9)
    assert math.isclose(st.probabilities_normal, 1.0, abs_tol=1e-9)

    oops_it2 = ShopItem(index=1, sort_id=92, key="j_oops", set="Joker", name="Oops! All 6s", cost=4, rarity=2)
    s1.shop_jokers = [oops_it2]
    s2 = apply_buy_joker(s1, oops_it2)
    assert s2 is not None and math.isclose(s2.probabilities_normal, 4.0, abs_tol=1e-9)

    # Sell one -> 2.0, sell second -> 1.0
    s1_back = apply_sell_joker(s2, 1)
    assert s1_back is not None and math.isclose(s1_back.probabilities_normal, 2.0, abs_tol=1e-9)
    s0_back = apply_sell_joker(s1_back, 0)
    assert s0_back is not None and math.isclose(s0_back.probabilities_normal, 1.0, abs_tol=1e-9)

    # Debuffed j_oops does not alter probabilities_normal
    st_deb = copy.deepcopy(st)
    st_deb.jokers = [make_joker("j_oops", index=1, sort_id=93, debuff=True)]
    s_deb_sold = apply_sell_joker(st_deb, 0)
    assert s_deb_sold is not None and math.isclose(s_deb_sold.probabilities_normal, 1.0, abs_tol=1e-9)

    # expand_consumable_eval_branches for c_ankh with [j_oops, j_joker] resets probabilities_normal per branch
    st_ak = base_state(deck="b_yellow", ante=4, money=15, stake=3, state_name="SHOP")
    st_ak.probabilities_normal = 2.0
    st_ak.jokers = [
        make_joker("j_oops", index=1, sort_id=1),
        make_joker("j_joker", index=2, sort_id=2),
    ]
    st_ak.consumables = [ConsumableCard(index=1, sort_id=60, key="c_ankh", set="Spectral", name="Ankh", can_use=True)]
    nxt_ak = apply_use_held_consumable(st_ak, 0)
    assert nxt_ak is not None
    brs_ak = expand_consumable_eval_branches(st_ak, "c_ankh", nxt_ak)
    assert len(brs_ak) == 2
    p_by_keys = {tuple(j.key for j in s.jokers): s.probabilities_normal for _, s in brs_ak}
    assert math.isclose(p_by_keys[("j_oops", "j_oops")], 4.0, abs_tol=1e-9)
    assert math.isclose(p_by_keys[("j_joker", "j_joker")], 1.0, abs_tol=1e-9)

    # _joker_spawn_branches resets nxt_raw.probabilities_normal before adding spawned jokers
    st_sp = base_state(deck="b_yellow", ante=3, money=10, stake=3, state_name="SHOP")
    st_sp.probabilities_normal = 1.0
    nxt_fake = copy.copy(st_sp)
    nxt_fake.jokers = [make_joker("j_oops", index=1, sort_id=99)]
    nxt_fake.probabilities_normal = 2.0
    sp_brs = _joker_spawn_branches(st_sp, nxt_fake, [(0.5, "j_joker"), (0.5, "j_oops")])
    sp_map = {s.jokers[-1].key: s.probabilities_normal for _, s in sp_brs}
    assert math.isclose(sp_map["j_joker"], 1.0, abs_tol=1e-9)
    assert math.isclose(sp_map["j_oops"], 2.0, abs_tol=1e-9)


def test_fix4_switch_profile_nosave_mode_lua() -> None:
    """Fix #4: switch_profile calls G:load_profile(prof_idx) unconditionally while keeping save_progress gated."""
    lua_src = (Path(__file__).resolve().parents[1] / "mod" / "bot_bridge.lua").read_text(encoding="utf-8")
    idx_start = lua_src.index('elseif action == "switch_profile" then')
    idx_end = lua_src.index('elseif action == "start_run" then', idx_start)
    block = lua_src[idx_start:idx_end]
    # G:load_profile must execute unconditionally before any NOSAVE_MODE check for save_progress
    assert "G.SETTINGS.profile = prof_idx\n        G:load_profile(prof_idx)" in block
    assert "if not NOSAVE_MODE then\n            G:save_progress()" in block


def test_fix5_c_aura_edition_legality_and_hand_spectrals_min2() -> None:
    """Fix #5: c_aura rejects all-edition hands & Cerulean Bell forced edition; _HAND_SPECTRALS require >=2 cards."""
    from balatro_ai.solver_v2.transitions import (
        _HAND_SPECTRALS,
        _can_use_consumable,
        apply_pack_card,
        apply_use_held_consumable,
        pick_best_consumable_targets,
        pick_in_round_targets,
    )

    # 1. _HAND_SPECTRALS on 1-card hand vs 2-card hand
    for sk in sorted(_HAND_SPECTRALS):
        st1 = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
        st1.hand = [make_card("King", "Spades", index=1, sort_id=st1.full_deck[0].sort_id)]
        st1.consumables = [ConsumableCard(index=1, sort_id=801, key=sk, set="Spectral", name=sk, can_use=True)]
        assert not _can_use_consumable(st1, sk, "Spectral"), f"{sk} must require >=2 hand cards"
        assert apply_use_held_consumable(st1, 0) is None
        assert apply_pack_card(st1, {"index": 1, "key": sk, "set": "Spectral", "name": sk, "can_select": True}) == (None, None)

        st2 = copy.deepcopy(st1)
        st2.hand.append(make_card("2", "Clubs", index=2, sort_id=st2.full_deck[1].sort_id))
        if sk == "c_immolate":
            # Wave 2A: c_immolate requires >5 cards in SELECTING_HAND (Balatro 1.0.1o empty-hand guard)
            assert not _can_use_consumable(st2, sk, "Spectral"), "c_immolate must be blocked on <=5-card SELECTING_HAND"
            for extra_i in range(2, 6):
                st2.hand.append(make_card(str(extra_i + 1), "Hearts", index=extra_i + 1, sort_id=st2.full_deck[extra_i].sort_id))
            assert _can_use_consumable(st2, sk, "Spectral"), "c_immolate must be usable on 6-card SELECTING_HAND"
        else:
            assert _can_use_consumable(st2, sk, "Spectral"), f"{sk} must be usable on 2-card hand"
        assert apply_use_held_consumable(st2, 0) is not None

    # 2. c_aura on all-edition hand: blocked everywhere, NEVER falls back to editioned cards
    st_ed = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st_ed.hand = [
        make_card("King", "Spades", index=1, sort_id=st_ed.full_deck[0].sort_id, edition="foil"),
        make_card("Queen", "Hearts", index=2, sort_id=st_ed.full_deck[1].sort_id, edition="holo"),
        make_card("Ace", "Clubs", index=3, sort_id=st_ed.full_deck[2].sort_id, edition="polychrome"),
    ]
    st_ed.consumables = [ConsumableCard(index=1, sort_id=802, key="c_aura", set="Spectral", name="Aura", min_highlighted=1, max_highlighted=1, can_use=True)]
    assert not _can_use_consumable(st_ed, "c_aura", "Spectral")
    assert pick_best_consumable_targets(st_ed, "c_aura", st_ed.hand) == []
    assert pick_in_round_targets(st_ed, "c_aura", [0], [0], 10.0, 5000.0) == []
    assert apply_use_held_consumable(st_ed, 0) is None
    assert apply_use_held_consumable(st_ed, 0, targets=[1]) is None
    assert apply_pack_card(st_ed, {"index": 1, "key": "c_aura", "set": "Spectral", "name": "Aura", "can_select": True}) == (None, None)

    # 3. c_aura mixed hand: explicit target on editioned card rejected; editionless card succeeds
    st_mix = copy.deepcopy(st_ed)
    st_mix.hand[2].edition = None
    assert _can_use_consumable(st_mix, "c_aura", "Spectral")
    assert pick_best_consumable_targets(st_mix, "c_aura", st_mix.hand) == [3]
    assert apply_use_held_consumable(st_mix, 0, targets=[1]) is None
    nxt_au = apply_use_held_consumable(st_mix, 0, targets=[3])
    assert nxt_au is not None and nxt_au.hand[2].edition == "foil"

    # 4. Cerulean Bell forced_selection on already-editioned card rejects c_aura; forced on editionless card allows it
    st_bell = copy.deepcopy(st_mix)
    st_bell.hand[0].forced_selection = True  # foil King forced!
    assert pick_in_round_targets(st_bell, "c_aura", [0], [0], 10.0, 5000.0) == []
    st_bell.hand[0].forced_selection = False
    st_bell.hand[2].forced_selection = True  # editionless Ace forced!
    assert pick_in_round_targets(st_bell, "c_aura", [2], [2], 10.0, 5000.0) == [[3]]


def test_fix6_runner_and_acorn_joker_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix #6: runner $0 debt swap & SHOP BridgeError recovery; Amber Acorn Brainstorm non-Pair order & face-up spawn."""
    import balatro_ai.runner as runner_mod
    from balatro_ai.solver.joker_order import (
        _acorn_mult_register_rank,
        choose_acorn_slot_order,
        init_acorn_assignments,
    )
    from balatro_ai.solver_v2.search import ConsumableAction, ShopDecision

    BridgeError = runner_mod.BridgeError

    # 1. _acorn_mult_register_rank for j_brainstorm is +0.50
    assert _acorn_mult_register_rank(make_joker("j_brainstorm")) == pytest.approx(0.50)

    # 2. Amber Acorn non-Pair builds: j_brainstorm MUST NOT default to Slot 0 copying itself
    # 2a. Flush build [j_brainstorm, j_crafty, j_tribe] (neither Crafty nor Tribe triggers on Pair probe!)
    st_fl = base_state(deck="b_yellow", ante=8, money=10, stake=8, state_name="SELECTING_HAND")
    st_fl.hands["Flush"] = HandInfo(name="Flush", level=8, chips=140, mult=18, l_chips=15, l_mult=2, played=25, visible=True)
    known_fl = [
        make_joker("j_brainstorm", index=1, sort_id=1, sell_cost=5),
        make_joker("j_crafty", index=2, sort_id=2, sell_cost=2),
        make_joker("j_tribe", index=3, sort_id=3, sell_cost=4),
    ]
    st_fl.jokers = [
        JokerCard(index=i + 1, sort_id=j.sort_id, key="", name="", sell_cost=j.sell_cost, edition=j.edition, hidden=True)
        for i, j in enumerate(known_fl)
    ]
    assns_fl = init_acorn_assignments(st_fl.jokers, known_fl)
    ord_fl = choose_acorn_slot_order(st_fl, assns_fl)
    assert ord_fl is not None and ord_fl[0] != 1, f"Brainstorm must NOT stay in Slot 0 on Flush build, got {ord_fl}"

    # 2b. Pure non-Pair xMult + Brainstorm: [j_brainstorm, j_tribe] -> must put j_tribe in Slot 0!
    st_tr = copy.deepcopy(st_fl)
    known_tr = [known_fl[0], known_fl[2]]
    st_tr.jokers = [
        JokerCard(index=1, sort_id=1, key="", name="", sell_cost=5, hidden=True),
        JokerCard(index=2, sort_id=3, key="", name="", sell_cost=4, hidden=True),
    ]
    assns_tr = init_acorn_assignments(st_tr.jokers, known_tr)
    ord_tr = choose_acorn_slot_order(st_tr, assns_tr)
    assert ord_tr == [2, 1], f"Pure non-Pair [Brainstorm, Tribe] must reorder to [2, 1], got {ord_tr}"

    # 2c. Flush Lv8 (base_mult=18) +Mult + xMult + Brainstorm:
    # [Tribe(x2), Droll(+10), Brainstorm(copies Tribe x2)] gives (18*2 + 10)*2 = 92 mult,
    # strictly dominating [Droll(+10), Brainstorm(copies Droll +10), Tribe(x2)] = (18 + 10 + 10)*2 = 76 mult.
    st_dr = copy.deepcopy(st_fl)
    known_dr = [
        make_joker("j_brainstorm", index=1, sort_id=1, sell_cost=5),
        make_joker("j_droll", index=2, sort_id=2, sell_cost=2),
        make_joker("j_tribe", index=3, sort_id=3, sell_cost=4),
    ]
    st_dr.jokers = [
        JokerCard(index=i + 1, sort_id=j.sort_id, key="", name="", sell_cost=j.sell_cost, hidden=True)
        for i, j in enumerate(known_dr)
    ]
    ord_dr = choose_acorn_slot_order(st_dr, init_acorn_assignments(st_dr.jokers, known_dr))
    assert ord_dr == [3, 2, 1], f"Expected [Tribe(3), Droll(2), Brainstorm(1)] (92 > 76 mult), got {ord_dr}"

    # 3. init_acorn_assignments: face-up Riff-Raff spawned jokers must NOT steal hidden slots' known_jokers
    known_rr = [
        make_joker("j_riff_raff", index=1, sort_id=10, sell_cost=3),
        make_joker("j_cavendish", index=2, sort_id=11, sell_cost=2),
    ]
    live_rr = [
        make_joker("j_greedy_joker", index=1, sort_id=50, sell_cost=2),
        JokerCard(index=2, sort_id=11, key="", name="", sell_cost=2, hidden=True),
        make_joker("j_lusty_joker", index=3, sort_id=51, sell_cost=2),
        JokerCard(index=4, sort_id=10, key="", name="", sell_cost=3, hidden=True),
    ]
    assns_rr = init_acorn_assignments(live_rr, known_rr)
    assert len(assns_rr) == 1
    assert [j.key for j in assns_rr[0]] == ["j_greedy_joker", "j_cavendish", "j_lusty_joker", "j_riff_raff"]

    # Duplicate-key face-up spawn (e.g. Showman + Riff-Raff spawns j_joker while original j_joker is face-down)
    known_dup = [
        make_joker("j_riff_raff", index=1, sort_id=10, sell_cost=3),
        make_joker("j_joker", index=2, sort_id=11, sell_cost=1),
    ]
    live_dup = [
        JokerCard(index=1, sort_id=10, key="", name="", sell_cost=3, hidden=True),
        JokerCard(index=2, sort_id=11, key="", name="", sell_cost=1, hidden=True),
        make_joker("j_joker", index=3, sort_id=77, sell_cost=1),
    ]
    assns_dup = init_acorn_assignments(live_dup, known_dup)
    assert len(assns_dup) == 1
    assert [j.key for j in assns_dup[0]] == ["j_riff_raff", "j_joker", "j_joker"]

    # Dagger destroys 1 known joker + Judgement spawns 1 face-up joker (n == m == 3, DFS path)
    known_dj = [
        make_joker("j_ceremonial", index=1, sort_id=10, sell_cost=3),
        make_joker("j_joker", index=2, sort_id=11, sell_cost=1),
        make_joker("j_cavendish", index=3, sort_id=12, sell_cost=2),
    ]
    live_dj = [
        make_joker("j_blueprint", index=1, sort_id=88, sell_cost=2),
        JokerCard(index=2, sort_id=12, key="", name="", sell_cost=2, hidden=True),
        JokerCard(index=3, sort_id=10, key="", name="", sell_cost=3, hidden=True),
    ]
    assns_dj = init_acorn_assignments(live_dj, known_dj)
    assert len(assns_dj) == 1
    assert [j.key for j in assns_dj[0]] == ["j_blueprint", "j_cavendish", "j_ceremonial"]

    # 4. runner.py: $0 pending_swap_buy while in debt + SHOP BridgeError on use_consumable recovered cleanly
    st_debt = base_state(deck="b_yellow", ante=3, money=-5, stake=8, state_name="SHOP")
    st_debt.bankrupt_at = 0
    st_debt.joker_slots = 2
    st_debt.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=0),
        make_joker("j_greedy_joker", index=2, sort_id=2, sell_cost=2),
    ]
    free_cav = ShopItem(index=1, sort_id=301, key="j_cavendish", set="Joker", name="Cavendish", cost=0, rarity=1)
    st_debt.shop_jokers = [free_cav]
    st_debt.consumables = [ConsumableCard(index=1, sort_id=401, key="c_ankh", set="Spectral", name="Ankh", can_use=True)]

    class _FakeClient:
        def __init__(self, st0: GameState) -> None:
            self.st = copy.deepcopy(st0)
            self.actions: List[tuple] = []
            self.cons_calls = 0

        def set_speed(self, mode: str) -> None:
            pass

        def start_run(self, deck: str, stake: int, seed: Optional[str] = None) -> GameState:
            return copy.deepcopy(self.st)

        def get_state(self) -> GameState:
            return copy.deepcopy(self.st)

        def use_consumable(self, index: int, targets: Optional[List[int]] = None) -> GameState:
            self.cons_calls += 1
            self.actions.append(("use_consumable", index))
            raise BridgeError("consumable blocked by check_use")

        def sell_joker(self, index: int) -> GameState:
            self.actions.append(("sell_joker", index))
            self.st.jokers.pop(index - 1)
            return copy.deepcopy(self.st)

        def buy_card(self, area: str, index: int, buy_and_use: bool = False) -> GameState:
            self.actions.append(("buy_card", area, index, buy_and_use))
            self.st.shop_jokers.pop(index - 1)
            self.st.jokers.append(make_joker("j_cavendish", index=2, sort_id=301))
            self.st.won = True
            return copy.deepcopy(self.st)

        def dismiss_win(self) -> None:
            pass

        def next_round(self) -> GameState:
            self.actions.append(("next_round",))
            self.st.won = True
            return copy.deepcopy(self.st)

    fake = _FakeClient(st_debt)
    shop_calls = {"n": 0}

    def _fake_cons_dec(st: GameState, *_a: Any, **_kw: Any) -> Optional[ConsumableAction]:
        return ConsumableAction("use", 1, reason="use c_ankh") if fake.cons_calls == 0 else None

    def _fake_shop_dec(st: GameState, *_a: Any, **_kw: Any) -> ShopDecision:
        shop_calls["n"] += 1
        if shop_calls["n"] == 1:
            return ShopDecision("use_consumable", "", 1, "use c_ankh")
        if shop_calls["n"] == 2:
            return ShopDecision("sell_joker", "", 1, "swap j_joker->j_cavendish", 301, "j_cavendish")
        return ShopDecision("next_round", reason="done")

    import balatro_ai.solver_v2.search as v2_search_mod

    monkeypatch.setattr(v2_search_mod, "decide_shop_consumable", _fake_cons_dec)
    monkeypatch.setattr(v2_search_mod, "solve_shop", _fake_shop_dec)
    monkeypatch.setattr(runner_mod, "_maybe_reorder_utility", lambda *_a, **_kw: None)

    res = runner_mod.run_one_game(fake, deck="b_yellow", stake=8, verbose=False, solver="v2")
    assert res["won"] is True
    assert ("use_consumable", 1) in fake.actions
    assert ("sell_joker", 1) in fake.actions
    assert ("buy_card", "jokers", 1, False) in fake.actions


def test_wave1d_env_headless_v2_dispatch_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 1D: run_headless_game V2 mirrors runner.py for BLIND_SELECT, SELECTING_HAND, SHOP, and PACK."""
    import balatro_ai.sim.env as env_mod
    import balatro_ai.solver.joker_order as joker_order_mod
    import balatro_ai.solver_v2.search as v2_search_mod
    from balatro_ai.solver_v2.transitions import BlindDecision, ConsumableAction, ShopDecision

    class _FakeHeadless:
        def __init__(self, seed: Optional[str] = None) -> None:
            self.actions: List[tuple] = []
            self.st = base_state(deck="b_yellow", ante=3, money=-4, stake=8, state_name="SELECTING_HAND")
            self.st.bankrupt_at = 0
            self.st.blind.key = "bl_wall"
            self.st.blind.name = "The Wall"
            self.st.blind.boss = True
            self.st.joker_slots = 2
            self.st.jokers = [
                make_joker("j_luchador", index=1, sort_id=1, sell_cost=2),
                make_joker("j_joker", index=2, sort_id=2, sell_cost=1),
            ]
            self.st.hand = [make_card("Ace", "Spades", index=1, sort_id=11)]
            self.st.consumables = [
                ConsumableCard(index=1, sort_id=501, key="c_lovers", set="Tarot", name="The Lovers", can_use=True),
            ]

        def start_run(self, deck: str = "b_yellow", stake: int = 8, seed: Optional[str] = None) -> GameState:
            return copy.deepcopy(self.st)

        def get_state(self) -> GameState:
            return copy.deepcopy(self.st)

        def sell_consumable(self, index: int) -> GameState:
            self.actions.append(("sell_consumable", self.st.state_name, index))
            if self.st.consumables:
                self.st.consumables.pop(0)
            return copy.deepcopy(self.st)

        def use_consumable(self, index: int, targets: Optional[List[int]] = None) -> GameState:
            self.actions.append(("use_consumable", self.st.state_name, index, targets))
            if self.st.consumables:
                self.st.consumables.pop(0)
            return copy.deepcopy(self.st)

        def play(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
            self.actions.append(("play",))
            self.st.state_name = "ARCANA_PACK"
            self.st.pack_choices_left = 1
            self.st.pack_cards = [{"index": 1, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "can_select": True}]
            self.st.consumables = [
                ConsumableCard(index=1, sort_id=502, key="c_fool", set="Tarot", name="The Fool", can_use=True),
            ]
            return copy.deepcopy(self.st)

        def pack_select(self, index: int, targets: Optional[List[int]] = None) -> GameState:
            self.actions.append(("pack_select", index))
            self.st.state_name = "SHOP"
            self.st.pack_cards = []
            self.st.consumables = [
                ConsumableCard(index=1, sort_id=503, key="c_hermit", set="Tarot", name="The Hermit", can_use=True),
                ConsumableCard(index=2, sort_id=504, key="c_lovers", set="Tarot", name="The Lovers", can_use=True),
            ]
            # $0 debt swap_buy for Spectral c_ankh
            self.st.shop_jokers = [
                ShopItem(index=1, sort_id=601, key="c_ankh", set="Spectral", name="Ankh", cost=0, can_buy_and_use=True),
            ]
            return copy.deepcopy(self.st)

        def pack_skip(self) -> GameState:
            self.actions.append(("pack_skip",))
            self.st.game_over = True
            return copy.deepcopy(self.st)

        def sell_joker(self, index: int) -> GameState:
            self.actions.append(("sell_joker", self.st.state_name, index))
            self.st.jokers.pop(index - 1)
            return copy.deepcopy(self.st)

        def buy_card(self, area: str, index: int, buy_and_use: bool = False) -> GameState:
            self.actions.append(("buy_card", area, index, buy_and_use))
            self.st.won = True
            return copy.deepcopy(self.st)

        def reorder_jokers(self, order: List[int]) -> None:
            self.actions.append(("reorder_jokers", list(order)))

        def next_round(self) -> GameState:
            self.actions.append(("next_round",))
            self.st.won = True
            return copy.deepcopy(self.st)

    holder: List[_FakeHeadless] = []

    def _make_fake(seed: Optional[str] = None) -> _FakeHeadless:
        f = _FakeHeadless(seed=seed)
        holder.append(f)
        return f

    in_round_n = {"n": 0}
    pack_n = {"n": 0}
    shop_n = {"n": 0}
    pol_counts: List[int] = []

    monkeypatch.setattr(env_mod, "HeadlessBalatroClient", _make_fake)
    monkeypatch.setattr(env_mod, "_maybe_reorder_utility", lambda *_a, **_kw: None)
    monkeypatch.setattr(joker_order_mod, "choose_discard_joker_order", lambda *_a, **_kw: None, raising=False)
    monkeypatch.setattr(v2_search_mod, "choose_luchador_sell", lambda st, ctx=None: None, raising=False)
    monkeypatch.setattr(v2_search_mod, "choose_verdant_leaf_sell", lambda st, ctx=None: None)
    monkeypatch.setattr(v2_search_mod, "_SHOP_CONS_MERGED", True, raising=False)
    monkeypatch.setattr(v2_search_mod, "solve_blind_select", lambda st, ctx=None: BlindDecision("select_blind", "play"))

    def _fake_in_round(st: GameState, ctx: Any = None) -> Optional[ConsumableAction]:
        in_round_n["n"] += 1
        return ConsumableAction("sell", 1, reason="clear slot") if in_round_n["n"] == 1 else None

    def _fake_pack(st: GameState, ctx: Any = None) -> ConsumableAction:
        pack_n["n"] += 1
        if pack_n["n"] == 1:
            return ConsumableAction("sell_consumable", 1, reason="free slot")
        return ConsumableAction("pack_select", 1, reason="pick emperor")

    def _fake_shop(st: GameState, ctx: Any = None, shop_actions_taken: int = 0) -> ShopDecision:
        shop_n["n"] += 1
        pol_counts.append(shop_actions_taken)
        if shop_n["n"] == 1:
            return ShopDecision("use_consumable", "", 1, "use c_hermit")
        if shop_n["n"] == 2:
            return ShopDecision("sell_consumable", "", 1, "sell c_lovers")
        if shop_n["n"] == 3:
            return ShopDecision("sell_joker", "", 2, "swap->c_ankh", 601, "c_ankh")
        return ShopDecision("next_round", reason="done")

    monkeypatch.setattr(v2_search_mod, "decide_in_round_consumable", _fake_in_round)
    monkeypatch.setattr(v2_search_mod, "solve_pack", _fake_pack)
    monkeypatch.setattr(v2_search_mod, "solve_shop", _fake_shop)

    rec, _ = env_mod.run_headless_game(deck="b_yellow", stake=8, seed="W1D_ENV_V2", solver="v2")
    fake = holder[0]
    assert rec["won"] is True
    assert ("sell_consumable", "SELECTING_HAND", 1) in fake.actions
    assert ("sell_consumable", "ARCANA_PACK", 1) in fake.actions
    assert ("pack_skip",) not in fake.actions
    assert ("use_consumable", "SHOP", 1, None) in fake.actions
    assert ("sell_consumable", "SHOP", 1) in fake.actions
    assert ("buy_card", "jokers", 1, True) in fake.actions
    assert pol_counts == [0, 0, 0]
