"""Targeted unit tests for Wave 18 Batch B (Shop Tree, Booster BSYM, Paired V_shop, Pack/Tarot/Copier Physics)."""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, PlayingCard, ShopItem
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver.joker_order import _lethal_side_value_core
from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat
from balatro_ai.solver_v2.transitions import (
    _FIN_HAND_BUFF_TAROTS,
    _card_copy_q,
    apply_buy_and_use_consumable,
    apply_pack_card,
    apply_pack_skip,
    expand_consumable_eval_branches,
    expand_hand_preview_branches,
    pick_best_consumable_targets,
    pick_in_round_targets,
    should_hold_in_round_tarot,
)
from balatro_ai.solver_v2.value_model import BootstrapValueV0
from balatro_ai.solver_v4 import search_v4
from balatro_ai.solver_v4.action_space_v4 import A_MAX_V4, _refresh_pack_state
from balatro_ai.solver_v4.physics import (
    apply_blind_win_transition_v4,
    blind_win_blue_seal_branch_v4,
    expand_consumable_eval_branches_v4,
    expand_immolate_branches,
    expand_sigil_ouija_uniform,
    expected_joker_liquid_cash,
    expected_liquid_cash_per_round,
)
from balatro_ai.solver_v4.search_v4 import (
    V4SolverContext,
    _eval_j_full_batch_v4,
    _score_v_shop_batch,
    solve_pack_v4,
    solve_shop_v4,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker


class _FixedV4Model:
    """Controllable duck-typed V4 model with independent `v_fast` and `v_shop` heads."""

    def __init__(self, v_fast_fn: Any, v_shop_fn: Any) -> None:
        self.v_fast_fn = v_fast_fn
        self.v_shop_fn = v_shop_fn
        self.base = BootstrapValueV0()

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        return np.array([float(self.v_fast_fn(s)) for s in states], dtype=np.float32)

    def score_full(self, pairs: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        return np.asarray(self.base.score_full(pairs), dtype=np.float32)

    def score_policy_q_value(
        self,
        states: Sequence[GameState],
        dec_ctxs: np.ndarray,
        act_ints: np.ndarray,
        act_nums: np.ndarray,
        combats: Optional[Sequence[Optional[CombatStats]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        b = len(states)
        pol = np.full((b, A_MAX_V4), -1e4, dtype=np.float32)
        qp = np.zeros((b, A_MAX_V4), dtype=np.float32)
        vf = np.array([float(self.v_fast_fn(s)) for s in states], dtype=np.float32)
        vs = np.array([float(self.v_shop_fn(s)) for s in states], dtype=np.float32)
        for bi in range(b):
            legal = (act_ints[bi, :, 15] & 1) != 0
            pol[bi, legal] = 0.0
        return pol, qp, vf, vs, vf.copy()


# ---------------------------------------------------------------------------
# B1. Stale Pack Hand Fix, Tarot Physics, & Copier-Invariant Physics
# ---------------------------------------------------------------------------


def test_b1_stale_pack_hand_cleared_on_close_preserved_on_mega_pick1() -> None:
    """Pack close clears `hand=[]` when `pack_choices_left <= 0`, while Mega Pick-1 preserves live `hand`."""
    st = base_state(ante=3, money=15, stake=8, state_name="ARCANA_PACK")
    st.hand = [make_card(r, "Spades", index=i + 1, sort_id=st.full_deck[i].sort_id) for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "King"])]
    st.pack_cards = [
        {"index": 1, "key": "c_empress", "set": "Tarot", "name": "The Empress", "can_select": True},
        {"index": 2, "key": "c_aura", "set": "Spectral", "name": "Aura", "can_select": True},
    ]

    # 1. Single-choice pack close (pack_choices_left: 1 -> 0) clears hand across all transitions
    st1 = copy.copy(st)
    st1.pack_choices_left = 1
    s_skip = apply_pack_skip(st1)
    assert s_skip.hand == [] and s_skip.pack_choices_left == 0

    s_emp, _ = apply_pack_card(st1, st.pack_cards[0])
    assert s_emp is not None and s_emp.pack_choices_left == 0 and s_emp.hand == []

    # c_aura expansion after pack close must still expand 3 editions and keep hand==[]
    s_au, _ = apply_pack_card(st1, st.pack_cards[1])
    assert s_au is not None and s_au.hand == []
    br_au = expand_consumable_eval_branches(st1, "c_aura", s_au)
    assert len(br_au) == 3 and all(sb.hand == [] for _, sb in br_au)

    # Joker & Playing Card pack acquisitions clear hand when closing
    s_jk, _ = apply_pack_card(st1, {"index": 1, "key": "j_joker", "set": "Joker", "name": "Joker", "cost": 2, "rarity": 1, "can_select": True})
    assert s_jk is not None and s_jk.pack_choices_left == 0 and s_jk.hand == []
    s_pc, _ = apply_pack_card(st1, {"index": 1, "set": "Default", "rank": "Ace", "rank_id": 14, "suit": "Hearts", "base_chips": 11, "enhancement": "none", "can_select": True})
    assert s_pc is not None and s_pc.pack_choices_left == 0 and s_pc.hand == []

    # Immolate, Sigil, Ouija, and _refresh_pack_state clear hand on pack close
    br_im = expand_immolate_branches(st1, in_pack=True)
    assert len(br_im) == 4 and all(sb.pack_choices_left == 0 and sb.hand == [] for _, sb in br_im)
    br_sig = expand_sigil_ouija_uniform(st1, "c_sigil", in_pack=True)
    assert len(br_sig) == 4 and all(sb.pack_choices_left == 0 and sb.hand == [] for _, sb in br_sig)
    br_oui = expand_sigil_ouija_uniform(st1, "c_ouija", in_pack=True)
    assert len(br_oui) == 13 and all(sb.pack_choices_left == 0 and sb.hand == [] for _, sb in br_oui)
    s_ref_close = copy.copy(st1)
    s_ref_close.pack_choices_left = 0
    assert _refresh_pack_state(s_ref_close).hand == []

    # 2. Mega Pick-1 (pack_choices_left: 2 -> 1) MUST preserve live hand for Pick-2!
    st2 = copy.copy(st)
    st2.pack_choices_left = 2
    s_m1, _ = apply_pack_card(st2, st.pack_cards[0])
    assert s_m1 is not None and s_m1.pack_choices_left == 1 and len(s_m1.hand) == 8
    br_m_im = expand_immolate_branches(st2, in_pack=True)
    assert len(br_m_im) == 4 and all(sb.pack_choices_left == 1 and len(sb.hand) == 3 for _, sb in br_m_im)
    br_m_sig = expand_sigil_ouija_uniform(st2, "c_sigil", in_pack=True)
    assert len(br_m_sig) == 4 and all(sb.pack_choices_left == 1 and len(sb.hand) == 8 for _, sb in br_m_sig)
    assert len(_refresh_pack_state(s_m1, drop_idx=0).hand) == 8

    # 3. SELECTING_HAND never clears hand on skip
    st_sel = copy.copy(st1)
    st_sel.state_name = "SELECTING_HAND"
    assert len(apply_pack_skip(st_sel).hand) == 8


def test_b1_tarot_physics_chariot_justice_hanged_man_death_fool_emperor() -> None:
    """Verify c_chariot L650/L659, c_justice replace0=False, c_hanged_man non-empty pack, c_death taper/synergy, c_fool/c_emperor hold."""
    # 1. c_chariot in _FIN_HAND_BUFF_TAROTS: holds before discards (D>0) when hand < primary, does NOT block H>1 D==0 Acrobat/Dusk
    assert "c_chariot" in _FIN_HAND_BUFF_TAROTS
    st_ch = base_state(ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_ch.hands["Flush"].level = 6
    st_ch.hands["Flush"].played = 20
    st_ch.jokers = [make_joker("j_tribe", index=1, sort_id=1), make_joker("j_acrobat", index=2, sort_id=2)]
    st_ch.hand = [
        make_card("King", "Spades", index=1, sort_id=1),
        make_card("9", "Hearts", index=2, sort_id=2),
        make_card("7", "Clubs", index=3, sort_id=3),
        make_card("4", "Diamonds", index=4, sort_id=4),
        make_card("2", "Spades", index=5, sort_id=5),
    ]
    st_ch.remaining_deck = list(st_ch.full_deck[:15])
    st_ch.hands_left = 3
    st_ch.discards_left = 2
    assert should_hold_in_round_tarot(st_ch, "c_chariot", [5], [0], [0], 200.0, 300.0, 5000.0, 0.5) is True

    # With D==0 and H>1 + Acrobat: L650 must NOT hold c_chariot (while still holding c_justice)
    st_ch0 = copy.copy(st_ch)
    st_ch0.discards_left = 0
    st_ch0.remaining_deck = [make_card("King", "Spades", index=0, sort_id=999)]  # dominant suit King is a worse Steel target than off-suit 7C
    assert should_hold_in_round_tarot(st_ch0, "c_chariot", [3], [0], [0], 200.0, 300.0, 5000.0, 0.5) is False
    assert should_hold_in_round_tarot(st_ch0, "c_justice", [1], [0], [0], 200.0, 300.0, 5000.0, 0.5) is True

    # 2. c_justice replace0=False: returns BOTH deck-optimal target (Red Seal King) and best_sc_pi target (plain 8)
    st_jus = base_state(ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_jus.jokers = [make_joker("j_photograph", index=1, sort_id=1), make_joker("j_hanging_chad", index=2, sort_id=2)]
    st_jus.hand = [
        make_card("8", "Clubs", index=1, sort_id=1),
        make_card("8", "Diamonds", index=2, sort_id=2),
        make_card("King", "Spades", seal="Red", index=3, sort_id=3),
    ]
    jus_opts = pick_in_round_targets(st_jus, "c_justice", best_pi=[0, 1], best_sc_pi=[0, 1], imm_base=500.0, rem=5000.0)
    assert [3] in jus_opts and [1] in jus_opts, f"Expected both deck-optimal [3] and best_sc_pi [1], got {jus_opts}"

    # 3. c_hanged_man in PACK: never returns [] even on all dominant-suit Checkered Flush or all-trophy hands
    st_chk = base_state(deck="b_checkered", ante=3, money=15, stake=8, state_name="ARCANA_PACK")
    st_chk.pack_choices_left = 1
    st_chk.hand = [make_card(r, "Spades", index=i + 1, sort_id=100 + i) for i, r in enumerate(["2", "3", "4", "5", "9", "King"])]
    hm_chk = pick_best_consumable_targets(st_chk, "c_hanged_man", st_chk.hand)
    assert len(hm_chk) == 2 and set(hm_chk) == {1, 2}, f"Expected 2 lowest non-trophy Spades, got {hm_chk}"

    st_tr = copy.copy(st_chk)
    st_tr.hand = [
        make_card("King", "Spades", enhancement="m_steel", seal="Red", edition="polychrome", index=1, sort_id=201),
        make_card("2", "Hearts", enhancement="m_gold", index=2, sort_id=202),
    ]
    hm_tr = pick_best_consumable_targets(st_tr, "c_hanged_man", st_tr.hand)
    assert hm_tr == [2], f"All-trophy pack c_hanged_man must pick least valuable card [2], got {hm_tr}"

    # 4. c_death: Ante 7 Boss / Ante 8 Small-Big taper Blue Seal below Polychrome Glass & Red Seal Steel; rk_cnt & Red*Steel synergy
    c_blue2 = make_card("2", "Clubs", seal="Blue", index=1, sort_id=1)
    c_poly_glass = make_card("King", "Spades", enhancement="m_glass", edition="polychrome", index=2, sort_id=2)
    c_red_steel = make_card("5", "Hearts", enhancement="m_steel", seal="Red", index=3, sort_id=3)
    c_plain = make_card("3", "Diamonds", index=4, sort_id=4)

    for ante, slot_on in ((7, "Boss"), (8, "Small"), (8, "Big")):
        st_late = base_state(ante=ante, money=20, stake=8, state_name="ARCANA_PACK")
        st_late.blind_on_deck = slot_on
        st_late.blind_choices = {
            "Small": {"state": "Select" if slot_on == "Small" else "Defeated"},
            "Big": {"state": "Select" if slot_on == "Big" else ("Upcoming" if slot_on == "Small" else "Defeated")},
            "Boss": {"state": "Select" if slot_on == "Boss" else "Upcoming", "key": "bl_final_vessel"},
        }
        assert _card_copy_q(c_poly_glass, st_late, "Pair", "Spades") > _card_copy_q(c_blue2, st_late, "Pair", "Spades")
        assert _card_copy_q(c_red_steel, st_late, "Pair", "Spades") > _card_copy_q(c_blue2, st_late, "Pair", "Spades")
        st_late.hand = [c_blue2, c_poly_glass, c_plain]
        assert pick_best_consumable_targets(st_late, "c_death", st_late.hand) == [4, 2]

    # Stacked rank-frequency synergy (`rk_cnt`): 10 Jacks in 4oaK deck beats plain Ace
    st_rk = base_state(ante=4, money=20, stake=8, state_name="ARCANA_PACK")
    st_rk.hands["Four of a Kind"].level = 6
    st_rk.hands["Four of a Kind"].played = 15
    st_rk.full_deck = [make_card("Jack", "Spades", index=0, sort_id=300 + i) for i in range(10)] + st_rk.full_deck[:30]
    hand_rk = [
        make_card("2", "Clubs", index=1, sort_id=401),
        make_card("Jack", "Hearts", index=2, sort_id=402),
        make_card("Ace", "Diamonds", index=3, sort_id=403),
    ]
    assert pick_best_consumable_targets(st_rk, "c_death", hand_rk) == [1, 2]

    # 5. c_fool & c_emperor hold c_hermit / c_temperance at low cash/sell_sum with open slot
    st_fh = base_state(ante=3, money=7, stake=8, state_name="SHOP")
    st_fh.last_tarot_planet = "c_hermit"
    it_fool = ShopItem(index=1, sort_id=1, key="c_fool", set="Tarot", name="The Fool", cost=3)
    s_fh = apply_buy_and_use_consumable(st_fh, it_fool)
    assert s_fh is not None and s_fh.money == 4
    br_v4_4 = expand_consumable_eval_branches_v4(st_fh, "c_fool", s_fh, spawned_k=1)
    assert len(br_v4_4) == 1 and br_v4_4[0][1].money == 4 and [c.key for c in br_v4_4[0][1].consumables] == ["c_hermit"]
    br_v2_4 = expand_consumable_eval_branches(st_fh, "c_fool", s_fh, spawned_k=1)
    assert len(br_v2_4) == 1 and br_v2_4[0][1].money == 4 and [c.key for c in br_v2_4[0][1].consumables] == ["c_hermit"]

    # V4 c_fool also holds c_hermit at $10 (<12) and c_temperance at sell_sum=4 (<10)
    st_fh10 = copy.copy(st_fh)
    st_fh10.money = 13  # -> $10 after $3 Fool
    s_fh10 = apply_buy_and_use_consumable(st_fh10, it_fool)
    assert s_fh10 is not None
    br_v4_10 = expand_consumable_eval_branches_v4(st_fh10, "c_fool", s_fh10, spawned_k=1)
    assert br_v4_10[0][1].money == 10 and [c.key for c in br_v4_10[0][1].consumables] == ["c_hermit"]

    st_ft = base_state(ante=3, money=20, stake=8, state_name="SHOP")
    st_ft.last_tarot_planet = "c_temperance"
    st_ft.jokers = [make_joker("j_joker", index=1, sort_id=1, sell_cost=4)]
    s_ft = apply_buy_and_use_consumable(st_ft, it_fool)
    assert s_ft is not None
    br_v4_t = expand_consumable_eval_branches_v4(st_ft, "c_fool", s_ft, spawned_k=1)
    assert br_v4_t[0][1].money == 17 and [c.key for c in br_v4_t[0][1].consumables] == ["c_temperance"]

    # c_emperor at $7 ($4 after $3 cost) holds spawned c_hermit in open slot instead of $4->$8
    st_emp4 = base_state(ante=3, money=7, stake=8, state_name="SHOP")
    s_emp4 = apply_buy_and_use_consumable(st_emp4, ShopItem(index=1, sort_id=2, key="c_emperor", set="Tarot", name="The Emperor", cost=3))
    assert s_emp4 is not None and s_emp4.money == 4
    br_emp4 = expand_consumable_eval_branches(st_emp4, "c_emperor", s_emp4, spawned_k=2)
    assert any(any(c.key == "c_hermit" for c in s.consumables) for _, s in br_emp4)


def test_b1_copier_invariant_physics() -> None:
    """Blueprint/Brainstorm appended on the right match optimal order in liquid cash, Mime, Burnt, DNA/Certificate."""
    # 1. expected_joker_liquid_cash order-invariance for j_mail (compatible) and 0.0 for j_golden (incompatible)
    st_mail_r = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_mail_r.jokers = [make_joker("j_mail", index=1, sort_id=1), make_joker("j_blueprint", index=2, sort_id=2)]
    st_mail_l = copy.deepcopy(st_mail_r)
    st_mail_l.jokers = [st_mail_l.jokers[1], st_mail_l.jokers[0]]
    assert math.isclose(
        expected_joker_liquid_cash(st_mail_r.jokers[1], st_mail_r),
        expected_joker_liquid_cash(st_mail_l.jokers[0], st_mail_l),
        rel_tol=1e-9,
    )
    assert expected_joker_liquid_cash(st_mail_r.jokers[1], st_mail_r) > 0.0

    st_gold = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_gold.jokers = [make_joker("j_golden", index=1, sort_id=1), make_joker("j_blueprint", index=2, sort_id=2)]
    assert expected_joker_liquid_cash(st_gold.jokers[1], st_gold) == 0.0

    # 2. j_mime Gold card & Blue Seal multipliers invariant to newly bought right-side Blueprint
    st_m_r = base_state(ante=3, money=0, stake=8, state_name="SHOP")
    st_m_r.consumable_slots = 4
    for i in range(6):
        st_m_r.full_deck[i].enhancement = "m_gold"
        st_m_r.full_deck[i].seal = "Blue"
    st_m_r.jokers = [make_joker("j_mime", index=1, sort_id=1), make_joker("j_blueprint", index=2, sort_id=2)]
    st_m_l = copy.deepcopy(st_m_r)
    st_m_l.jokers = [st_m_l.jokers[1], st_m_l.jokers[0]]
    st_m_no = copy.deepcopy(st_m_r)
    st_m_no.jokers = [st_m_no.jokers[0]]

    assert math.isclose(
        expected_liquid_cash_per_round(st_m_r, slot="Big"),
        expected_liquid_cash_per_round(st_m_l, slot="Big"),
        rel_tol=1e-9,
    )
    assert expected_liquid_cash_per_round(st_m_r, slot="Big") > expected_liquid_cash_per_round(st_m_no, slot="Big")

    bs_r = blind_win_blue_seal_branch_v4(st_m_r, copy.copy(st_m_r))
    bs_l = blind_win_blue_seal_branch_v4(st_m_l, copy.copy(st_m_l))
    assert bs_r is not None and bs_l is not None
    assert bs_r[1].hands["Pair"].level == bs_l[1].hands["Pair"].level == st_m_r.hands["Pair"].level + 3

    # 3. j_burnt & j_dna/j_certificate + j_hologram order-invariant to right-side Blueprint/Brainstorm
    st_b_r = base_state(ante=3, money=10, stake=8, state_name="SHOP")
    st_b_r.base_discards = 2
    st_b_r.jokers = [
        make_joker("j_burnt", index=1, sort_id=1),
        make_joker("j_dna", index=2, sort_id=2),
        make_joker("j_hologram", index=3, sort_id=3, ability={"x_mult": 1.0}),
        make_joker("j_blueprint", index=4, sort_id=4),
    ]
    sw_r = apply_blind_win_transition_v4(st_b_r, "Small", 1.0)[0][1]
    assert sw_r.hands["Pair"].level == st_b_r.hands["Pair"].level + 2
    assert math.isclose(float(sw_r.jokers[2].ability["x_mult"]), 1.5, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# B2. Additive Booster BSYM + j_hallucination Expectation
# ---------------------------------------------------------------------------


def test_b2_additive_booster_bsym_and_hallucination(monkeypatch: pytest.MonkeyPatch) -> None:
    """Additive booster BSYM lets +EV packs beat bare rerolling, caps Wraith/Buffoon lifts, and values j_hallucination."""
    cav_shop = ShopItem(index=1, sort_id=901, key="j_cavendish", set="Joker", name="Cavendish", cost=6, rarity=1)
    whiff_shop = ShopItem(index=1, sort_id=902, key="j_8_ball", set="Joker", name="8 Ball", cost=4, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(0.45, [cav_shop]), (0.55, [whiff_shop])])

    # +EV Celestial Pack with primary hand Planet (`c_mercury`) at $45 cash
    merc_cards = [
        {"index": 1, "sort_id": 0, "key": "c_mercury", "set": "Planet", "name": "Mercury", "can_select": True},
        {"index": 2, "sort_id": 0, "key": "c_pluto", "set": "Planet", "name": "Pluto", "can_select": True},
    ]
    monkeypatch.setattr(search_v4, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, merc_cards)])

    st = base_state(ante=3, money=45, stake=8, state_name="SHOP")
    st.round = 7
    st.reroll_cost = 5
    st.hands["Pair"].level = 2
    st.hands["Pair"].played = 10
    st.jokers = [
        make_joker("j_jolly", index=1, sort_id=1, eternal=True),
        make_joker("j_sly", index=2, sort_id=2, eternal=True),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=501, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=3),
    ]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0)
    jf, jfi, cs = _eval_j_full_batch_v4([st], ctx, 8, shop_batch=True)
    b_vals, j_rr = search_v4._eval_boosters_and_reroll_v4(
        st, ctx, 14, jf[0], jfi[0], {}, allow_reroll=True,
        p_next_stay=float(cs[0].p_next), p_boss_stay=float(cs[0].p_boss), hs_stay=float(cs[0].hands_saved),
    )
    assert j_rr is not None and b_vals[1] > j_rr, f"Additive BSYM must let +EV Celestial Pack beat reroll: {b_vals[1]:.5f} vs {j_rr:.5f}"

    # Buffoon pack filling the last joker slot attenuates lift_i to 0.35 * lift_0 (vs Celestial Pack keeping slot open!)
    buff_cards = [
        {"index": 1, "sort_id": 0, "key": "j_joker", "set": "Joker", "name": "Joker", "cost": 2, "rarity": 1, "can_select": True},
    ]
    st_last = copy.deepcopy(st)
    st_last.joker_slots = 3  # 2/3 jokers -> Buffoon pack fills 3/3!
    st_last.shop_boosters = [
        ShopItem(index=1, sort_id=503, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
    ]
    monkeypatch.setattr(search_v4, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, buff_cards)])
    jf_l, jfi_l, cs_l = _eval_j_full_batch_v4([st_last], ctx, 8, shop_batch=True)
    b_buf, j_rr_buf = search_v4._eval_boosters_and_reroll_v4(
        st_last, ctx, 14, jf_l[0], jfi_l[0], {}, allow_reroll=True,
        p_next_stay=float(cs_l[0].p_next), p_boss_stay=float(cs_l[0].p_boss), hs_stay=float(cs_l[0].hands_saved),
    )
    assert j_rr_buf is not None and b_buf[1] < j_rr_buf, "Mediocre last-slot Buffoon pack must stay < reroll under 0.35 attenuation"

    # c_wraith wiping cash below post-pack cash gets lift_i == 0.0 (no phantom post-pack reroll lift)
    wraith_cards = [{"index": 1, "sort_id": 0, "key": "c_wraith", "set": "Spectral", "name": "Wraith", "can_select": True}]
    monkeypatch.setattr(search_v4, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, wraith_cards)])
    st_wr = copy.deepcopy(st)
    st_wr.shop_boosters = [
        ShopItem(index=1, sort_id=504, key="p_spectral_normal_1", set="Booster", name="Spectral Pack", cost=4, choose=1, extra=2),
    ]
    b_wr, j_rr_wr = search_v4._eval_boosters_and_reroll_v4(
        st_wr, ctx, 14, jf[0], jfi[0], {}, allow_reroll=True,
        p_next_stay=float(cs[0].p_next), p_boss_stay=float(cs[0].p_boss), hs_stay=float(cs[0].hands_saved),
    )
    assert j_rr_wr is not None and b_wr[1] < j_rr_wr, "Wraith cash-wipe draw must not claim phantom post-pack reroll lift"

    # j_hallucination (and + j_blueprint) strictly raises booster pack EV when a consumable slot is open, 0 when full
    worthless_cards = [
        {"index": 1, "sort_id": 0, "set": "Default", "rank": "2", "rank_id": 2, "suit": "Clubs",
         "base_chips": 2, "bonus_chips": 0, "enhancement": "none", "edition": None, "seal": None, "can_select": True}
    ]
    monkeypatch.setattr(search_v4, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, worthless_cards)])
    st_h = base_state(ante=2, money=12, stake=3, state_name="SHOP")
    st_h.round = 4
    st_h.reroll_cost = 99
    st_h.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1, eternal=True),
        make_joker("j_sly", index=2, sort_id=2, eternal=True),
        make_joker("j_hallucination", index=3, sort_id=3, eternal=True),
        make_joker("j_blueprint", index=4, sort_id=4, eternal=True),
    ]
    st_h.shop_boosters = [
        ShopItem(index=1, sort_id=502, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3),
    ]
    st_h_full = copy.deepcopy(st_h)
    st_h_full.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_pluto", set="Planet", name="Pluto"),
        ConsumableCard(index=2, sort_id=2, key="c_pluto", set="Planet", name="Pluto"),
    ]
    jf_h, jfi_h, cs_h = _eval_j_full_batch_v4([st_h, st_h_full], ctx, 8, shop_batch=True)
    bv_open, _ = search_v4._eval_boosters_and_reroll_v4(
        st_h, ctx, 14, jf_h[0], jfi_h[0], {}, allow_reroll=False,
        p_next_stay=float(cs_h[0].p_next), p_boss_stay=float(cs_h[0].p_boss), hs_stay=float(cs_h[0].hands_saved),
    )
    bv_full, _ = search_v4._eval_boosters_and_reroll_v4(
        st_h_full, ctx, 14, jf_h[1], jfi_h[1], {}, allow_reroll=False,
        p_next_stay=float(cs_h[1].p_next), p_boss_stay=float(cs_h[1].p_boss), hs_stay=float(cs_h[1].hands_saved),
    )
    assert (bv_open[1] - jf_h[0]) > (bv_full[1] - jf_h[1]) + 1e-4, "Hallucination + open slot must lift booster pack delta"


# ---------------------------------------------------------------------------
# B3. Bit-Exact rr_states Deduplication Parity
# ---------------------------------------------------------------------------


def test_b3_rr_states_dedup_bit_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_eval_j_full_batch_v4` deduplicates identical reroll states with bit-exact parity to un-deduped evaluation."""
    st = base_state(ante=5, money=14, stake=8, state_name="SHOP")
    st.round = 14
    st.vouchers = ["v_directors_cut"]
    st.boss_rerolled = False
    st.blind_on_deck = "Boss"
    st.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000},
        "Big": {"state": "Defeated", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500},
        "Boss": {"state": "Select", "key": "bl_eye", "name": "The Eye", "chips_needed": 25000},
    }
    st.hands["Pair"].level = 10
    st.hands["Pair"].chips = 160
    st.hands["Pair"].mult = 12
    st.jokers = [
        make_joker("j_sly", index=1, sort_id=1, eternal=True),
        make_joker("j_card_sharp", index=2, sort_id=2, eternal=True),
        make_joker("j_jolly", index=3, sort_id=3, eternal=True),
    ]
    # 4 states: 3 duplicates of st + 1 slightly richer variant (so dedup shrinks 16 -> 8!)
    st_dup1 = copy.deepcopy(st)
    st_dup2 = copy.deepcopy(st)
    st_rich = copy.deepcopy(st)
    st_rich.money = 18
    batch = [st, st_dup1, st_dup2, st_rich]

    orig_fight = search_v4._eval_j_fight_batch_v4
    seen_rr_lens: List[int] = []

    def _spy_fight(states_in, ctx, n_eff, probe_cons=False, sig_cache=None):
        seen_rr_lens.append(len(states_in))
        return orig_fight(states_in, ctx, n_eff, probe_cons=probe_cons, sig_cache=sig_cache)

    monkeypatch.setattr(search_v4, "_eval_j_fight_batch_v4", _spy_fight)
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8)
    dc_dedup: Dict[Any, Any] = {}
    jf_d, jfi_d, cs_d = _eval_j_full_batch_v4(batch, ctx, 8, sig_cache=dc_dedup, shop_batch=True)
    # First call is batch (len 4), second call is rr_uniq (len 8 instead of 16!)
    assert len(seen_rr_lens) == 2 and seen_rr_lens[0] == 4 and seen_rr_lens[1] == 8

    # Bit-exact parity against individual single-state calls (same rr_sims via shop_batch=True on 2-element ref)
    jf_ref, jfi_ref, cs_ref = _eval_j_full_batch_v4([st, st_rich], ctx, 8, sig_cache={}, shop_batch=True)
    assert jf_d[0] == jf_d[1] == jf_d[2] == jf_ref[0]
    assert jf_d[3] == jf_ref[1]
    assert jfi_d[0] == jfi_ref[0] and jfi_d[3] == jfi_ref[1]
    assert cs_d[0].p_next == cs_ref[0].p_next and cs_d[3].p_next == cs_ref[1].p_next


# ---------------------------------------------------------------------------
# B4. Paired _v_shop_leaf_val Combat-Blindness Leak Fix
# ---------------------------------------------------------------------------


def test_b4_paired_v_shop_leaf_val_combat_blindness_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Paired `_v_shop_leaf_val` cancels combat-blind `v_fast` bias and `_score_v_shop_batch` uses `allow_sells=True`."""
    # 1. _score_v_shop_batch passes allow_sells=True
    seen_allow_sells: List[bool] = []
    orig_enum = search_v4.enumerate_macro_actions_v4

    def _spy_enum(st_in, *args, **kwargs):
        seen_allow_sells.append(bool(kwargs.get("allow_sells", False)))
        return orig_enum(st_in, *args, **kwargs)

    monkeypatch.setattr(search_v4, "enumerate_macro_actions_v4", _spy_enum)
    st0 = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    m_fixed = _FixedV4Model(v_fast_fn=lambda _s: 0.60, v_shop_fn=lambda _s: 0.62)
    _score_v_shop_batch([st0], V4SolverContext(model=m_fixed), shop_steps=2)
    assert seen_allow_sells == [True]

    # 2. Combat-blind high V_fast=0.60, V_shop=0.62 (+0.02 true shop delta) on weak-combat Ante 4 shop MUST NOT leak +0.25!
    st = base_state(ante=4, money=20, stake=8, state_name="SHOP")
    st.round = 10
    st.reroll_cost = 5
    st.jokers = [make_joker("j_joker", index=1, sort_id=1, eternal=True)]
    st.shop_vouchers = [ShopItem(index=1, sort_id=101, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)]
    st.shop_jokers = [ShopItem(index=1, sort_id=102, key="j_sly", set="Joker", name="Sly Joker", cost=3, rarity=1)]
    st.shop_boosters = [ShopItem(index=1, sort_id=103, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]

    # Root has vs=0.58, leaf has vf=0.60 and vs=0.62 -> max paired lift <= 0.50 * 1.0 * 0.02 = 0.01!
    model_cb = _FixedV4Model(
        v_fast_fn=lambda _s: 0.60,
        v_shop_fn=lambda s: 0.62 if "v_clearance_sale" in s.vouchers else 0.58,
    )
    ctx_off = V4SolverContext(model=model_cb, n_sim_samples=6, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.0)
    solve_shop_v4(st, ctx_off)
    assert ctx_off.last_result is not None
    v_slot = next(sl.slot_idx for sl in ctx_off.last_result.slots if sl.key.startswith("buy_voucher:") and sl.legal)
    q_off = float(ctx_off.last_result.q_tree[v_slot])

    ctx_on = V4SolverContext(model=model_cb, n_sim_samples=6, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0, v_shop_leaf_weight=0.50)
    solve_shop_v4(st, ctx_on)
    assert ctx_on.last_result is not None
    q_on = float(ctx_on.last_result.q_tree[v_slot])
    assert (q_on - q_off) <= 0.01 + 1e-4, f"Combat-blindness leak detected: lift={q_on - q_off:.5f} > 0.01"


# ---------------------------------------------------------------------------
# B5. Rich Multi-Roll, BSYM Shell State, Hermit hh_i, & c_fool Step-3 Root
# ---------------------------------------------------------------------------


def test_b5_rich_multiroll_bsym_shell_hermit_hh_and_fool_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify rich/free multi-roll unblock, BSYM shell state for c_death/c_emperor, Hermit hold vs full-slot, and c_fool Step-3 root."""
    cav_shop = ShopItem(index=1, sort_id=901, key="j_cavendish", set="Joker", name="Cavendish", cost=6, rarity=1)
    whiff_shop = ShopItem(index=1, sort_id=902, key="j_8_ball", set="Joker", name="8 Ball", cost=4, rarity=1)
    monkeypatch.setattr(search_v4, "sample_shop_refreshes", lambda s, n_draws=8: [(0.40, [cav_shop]), (0.60, [whiff_shop])])

    # 1. Rich multi-roll unblocked even when j_stay >= 0.85 (and with free reroll rc == 0)
    st_rich = base_state(ante=3, money=60, stake=8, state_name="SHOP")
    st_rich.round = 7
    st_rich.reroll_cost = 5
    st_rich.free_rerolls = 1
    st_rich.jokers = [
        make_joker("j_chaos", index=1, sort_id=1, eternal=True),
        make_joker("j_cavendish", index=2, sort_id=2, eternal=True),
    ]
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0)
    dc_r: Dict[Any, Any] = {}
    search_v4._eval_boosters_and_reroll_v4(
        st_rich, ctx, 14, 0.92, 0.92, dc_r, allow_reroll=True, p_next_stay=1.0, p_boss_stay=1.0, hs_stay=3.0,
    )
    assert "_rr_sym" in dc_r and len(dc_r["_rr_sym"][0]) >= 2, "Expected multi-roll BSYM even with jx>=0.85 and rc==0"

    # 2. BSYM shell state gives $3 c_death and $3 c_emperor (c.state is None) post-purchase reroll continuation
    st_bs = base_state(ante=3, money=45, stake=8, state_name="SHOP")
    st_bs.round = 7
    st_bs.reroll_cost = 5
    st_bs.jokers = [make_joker("j_jolly", index=1, sort_id=1, eternal=True)]
    st_bs.full_deck[0].enhancement = "m_steel"
    st_bs.full_deck[0].seal = "Blue"
    st_bs.shop_jokers = [
        ShopItem(index=1, sort_id=201, key="c_death", set="Tarot", name="Death", cost=3),
        ShopItem(index=2, sort_id=202, key="c_emperor", set="Tarot", name="The Emperor", cost=3),
    ]
    dec_bs = solve_shop_v4(st_bs, ctx)
    res_bs = ctx.last_result
    assert res_bs is not None
    rr_idx = next(sl.slot_idx for sl in res_bs.slots if sl.key == "reroll")
    death_idx = next(sl.slot_idx for sl in res_bs.slots if "c_death" in sl.key and sl.legal)
    emp_idx = next(sl.slot_idx for sl in res_bs.slots if "c_emperor" in sl.key and sl.legal)
    assert float(res_bs.q_tree[death_idx]) > float(res_bs.q_tree[rr_idx]), (
        f"$3 c_death with BSYM shell must beat bare reroll: {res_bs.q_tree[death_idx]:.5f} vs {res_bs.q_tree[rr_idx]:.5f}"
    )
    assert float(res_bs.q_tree[emp_idx]) > float(res_bs.q_tree[0]), "c_emperor must beat next_round"
    assert dec_bs.action != "reroll", f"Must buy $3 Tarot before rerolling, got {dec_bs}"

    # 3. Shop c_hermit at $8: open slot chooses hold c_hermit; full slots (2/2) chooses buy_and_use c_hermit!
    st_ho = base_state(ante=3, money=8, stake=8, state_name="SHOP")
    st_ho.round = 7
    st_ho.reroll_cost = 99
    st_ho.jokers = [make_joker("j_jolly", index=1, sort_id=1, eternal=True), make_joker("j_sly", index=2, sort_id=2, eternal=True)]
    st_ho.shop_jokers = [ShopItem(index=1, sort_id=301, key="c_hermit", set="Tarot", name="The Hermit", cost=3)]
    dec_ho = solve_shop_v4(st_ho, ctx)
    assert dec_ho.action == "buy_joker" and "hold c_hermit" in dec_ho.reason, f"Open slot at $8 must hold c_hermit, got {dec_ho}"

    st_hf = copy.deepcopy(st_ho)
    st_hf.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_justice", set="Tarot", name="Justice"),
        ConsumableCard(index=2, sort_id=2, key="c_chariot", set="Tarot", name="The Chariot"),
    ]
    dec_hf = solve_shop_v4(st_hf, ctx)
    assert dec_hf.action == "buy_and_use", f"Full slot at $8 must buy_and_use c_hermit, got {dec_hf}"

    # 3b. Shop c_temperance: $8 + $20 Temperance MUST buy_and_use (never bleed $4 interest!); $18 + $4 Temperance + j_egg holds!
    st_t_big = base_state(ante=3, money=8, stake=8, state_name="SHOP")
    st_t_big.round = 7
    st_t_big.reroll_cost = 99
    st_t_big.jokers = [
        make_joker("j_jolly", index=1, sort_id=1, sell_cost=5, eternal=True),
        make_joker("j_sly", index=2, sort_id=2, sell_cost=5, eternal=True),
        make_joker("j_duo", index=3, sort_id=3, sell_cost=5, eternal=True),
        make_joker("j_egg", index=4, sort_id=4, sell_cost=5, eternal=True, ability={"extra": 3}),
    ]
    st_t_big.shop_jokers = [ShopItem(index=1, sort_id=302, key="c_temperance", set="Tarot", name="Temperance", cost=3)]
    dec_t_big = solve_shop_v4(st_t_big, ctx)
    assert dec_t_big.action == "buy_and_use", f"$8 + $20 Temperance must buy_and_use instead of bleeding $4 interest, got {dec_t_big}"

    st_t_egg = base_state(ante=3, money=18, stake=8, state_name="SHOP")
    st_t_egg.round = 7
    st_t_egg.reroll_cost = 99
    st_t_egg.jokers = [
        make_joker("j_sly", index=1, sort_id=1, sell_cost=2, eternal=True),
        make_joker("j_egg", index=2, sort_id=2, sell_cost=2, eternal=True, ability={"extra": 3}),
    ]
    st_t_egg.shop_jokers = [ShopItem(index=1, sort_id=303, key="c_temperance", set="Tarot", name="Temperance", cost=3)]
    dec_t_egg = solve_shop_v4(st_t_egg, ctx)
    assert dec_t_egg.action == "buy_joker" and "hold c_temperance" in dec_t_egg.reason, (
        f"$18 + $4 Temperance + j_egg must hold c_temperance, got {dec_t_egg}"
    )

    # 4. c_fool Step-3 root fires held c_fool (last=c_death) BEFORE opening an affordable Arcana Pack!
    arc_cards = [
        {"index": 1, "sort_id": 0, "key": "c_empress", "set": "Tarot", "name": "The Empress", "can_select": True},
        {"index": 2, "sort_id": 0, "key": "c_heirophant", "set": "Tarot", "name": "The Hierophant", "can_select": True},
    ]
    monkeypatch.setattr(search_v4, "sample_booster_outcomes", lambda s, b, n_draws=8: [(1.0, arc_cards)])
    st_fr = base_state(ante=3, money=12, stake=8, state_name="SHOP")
    st_fr.round = 7
    st_fr.reroll_cost = 99
    st_fr.last_tarot_planet = "c_death"
    st_fr.full_deck[0].enhancement = "m_steel"
    st_fr.full_deck[0].seal = "Blue"
    st_fr.jokers = [make_joker("j_jolly", index=1, sort_id=1, eternal=True)]
    st_fr.consumables = [ConsumableCard(index=1, sort_id=401, key="c_fool", set="Tarot", name="The Fool", can_use=True)]
    st_fr.shop_boosters = [
        ShopItem(index=1, sort_id=402, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
    ]
    dec_fr = solve_shop_v4(st_fr, ctx)
    assert dec_fr.action == "use_consumable" and dec_fr.index == 1, f"Must use c_fool before Arcana Pack, got {dec_fr}"


# ---------------------------------------------------------------------------
# B6. Pack Close sp.hand=[], Mega Arcana Pick-2, & Perishable Shadow Urgency
# ---------------------------------------------------------------------------


def test_b6_pack_close_hand_mega_pick2_and_perishable_shadow_urgency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify closed-pack post-pack uses clean sp (hand=[]), Mega Pick-2 stochastic + c_fool, and perishable urgency."""
    # 1. Pack close passes sp (state_name="SHOP", hand=[]) to _expand_shop_items_v4 & apply_buy_voucher
    seen_exp_states: List[Tuple[str, int]] = []
    seen_v_states: List[Tuple[str, int]] = []
    orig_exp = search_v4._expand_shop_items_v4
    orig_bv = search_v4.apply_buy_voucher

    def _spy_exp(st_in, items, sb, emit_dec):
        seen_exp_states.append((str(st_in.state_name), len(st_in.hand)))
        return orig_exp(st_in, items, sb, emit_dec)

    def _spy_bv(st_in, v):
        seen_v_states.append((str(st_in.state_name), len(st_in.hand)))
        return orig_bv(st_in, v)

    monkeypatch.setattr(search_v4, "_expand_shop_items_v4", _spy_exp)
    monkeypatch.setattr(search_v4, "apply_buy_voucher", _spy_bv)

    st_pk = base_state(ante=3, money=8, stake=8, state_name="ARCANA_PACK")
    st_pk.round = 7
    st_pk.pack_choices_left = 1
    st_pk.jokers = [make_joker("j_jolly", index=1, sort_id=1, eternal=True), make_joker("j_sly", index=2, sort_id=2, eternal=True)]
    st_pk.hand = [make_card(r, "Spades", index=i + 1, sort_id=st_pk.full_deck[i].sort_id) for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "King"])]
    st_pk.pack_cards = [
        {"index": 1, "sort_id": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
    ]
    ctx_pk = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0)
    ctx_pk._shop_id = (0, 7)
    ctx_pk._shop_rem_jokers = (ShopItem(index=1, sort_id=501, key="c_death", set="Tarot", name="Death", cost=3),)
    ctx_pk._shop_rem_vouchers = (ShopItem(index=1, sort_id=502, key="v_grabber", set="Voucher", name="Grabber", cost=10),)
    solve_pack_v4(st_pk, ctx_pk)
    assert seen_exp_states and all(sn == "SHOP" and hl == 0 for sn, hl in seen_exp_states), f"Bad _expand_shop_items_v4 states: {seen_exp_states}"
    assert seen_v_states and all(sn == "SHOP" and hl == 0 for sn, hl in seen_v_states), f"Bad apply_buy_voucher states: {seen_v_states}"

    # 2. Mega Arcana Pick-2: stochastic sub1 (c_emperor) + c_judgement expands Pick-2 with judgement_samples=6 (<=36 states)
    seen_j_samps: List[int] = []
    orig_exp_cons = search_v4.expand_consumable_eval_branches_v4

    def _spy_exp_cons(base_s, key, nxt_raw, spawned_k=0, depth=0, judgement_samples=20):
        if key == "c_judgement":
            seen_j_samps.append(int(judgement_samples))
        return orig_exp_cons(base_s, key, nxt_raw, spawned_k, depth, judgement_samples=judgement_samples)

    monkeypatch.setattr(search_v4, "expand_consumable_eval_branches_v4", _spy_exp_cons)
    st_m2 = base_state(ante=3, money=15, stake=8, state_name="ARCANA_PACK")
    st_m2.round = 8
    st_m2.pack_choices_left = 2
    st_m2.jokers = [make_joker("j_jolly", index=1, sort_id=1, eternal=True)]
    st_m2.pack_cards = [
        {"index": 1, "sort_id": 1, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "can_select": True},
        {"index": 2, "sort_id": 2, "key": "c_judgement", "set": "Tarot", "name": "Judgement", "can_select": True},
    ]
    dec_m2 = solve_pack_v4(st_m2, V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, q_weight=0.0, pol_weight=0.0))
    assert dec_m2.action == "pack_select"
    assert 6 in seen_j_samps, f"Expected stochastic Mega Pick-2 to expand c_judgement with judgement_samples=6, got {seen_j_samps}"

    # Mega Arcana _eval_mega_2nd_v4 with fast_c=True keeps c_fool even when ranked past c2_all[:2]
    st_mf = base_state(ante=3, money=12, stake=8, state_name="SHOP")
    st_mf.round = 8
    st_mf.vouchers = ["v_seed_money"]
    st_mf.interest_cap = 50
    st_mf.last_tarot_planet = ""
    st_mf.jokers = [make_joker("j_jolly", index=1, sort_id=1, eternal=True)]
    sp_mf = copy.copy(st_mf)
    sp_mf.pack_choices_left = 2
    cards_mf = [
        {"index": 1, "sort_id": 0, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
        {"index": 2, "sort_id": 0, "key": "c_lovers", "set": "Tarot", "name": "The Lovers", "can_select": True},
        {"index": 3, "sort_id": 0, "key": "c_sun", "set": "Tarot", "name": "The Sun", "can_select": True},
        {"index": 4, "sort_id": 0, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": False},
    ]
    synth_mf: List[GameState] = [st_mf]
    sig_mf: Dict[Any, int] = {}
    dc_mf: Dict[Any, Any] = {}
    ctx_mf = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=6, q_weight=0.0, pol_weight=0.0)
    rows_mf, _ = search_v4._sample_pack_rows_v4(
        sp_mf,
        ShopItem(index=1, sort_id=1, key="p_arcana_mega_1", set="Booster", name="Mega Arcana Pack", cost=8, choose=2, extra=5),
        1,
        synth_mf,
        sig_mf,
        ctx_mf,
        dc_mf,
        14,
        False,
        draws_ovr=[(1.0, cards_mf)],
    )
    sc_mf = search_v4._score_synth_v4(synth_mf, ctx_mf, 14, False, dc_mf)
    m_states_mf: Dict[Tuple[int, int], GameState] = {}
    search_v4._eval_mega_2nd_v4(
        [(0, 2, rows_mf, 0)], synth_mf, sc_mf, ctx_mf, 14, False, True, False, dc_mf, out_states=m_states_mf
    )
    # Pick-1 c_hermit ($12->$24) + Pick-2 c_fool -> c_hermit ($24->$44) beats c_lovers/c_sun even under fast_c=True!
    assert (0, 0) in m_states_mf and m_states_mf[(0, 0)].money == 44, (
        f"Expected fast_c=True Mega Pick-2 to keep c_fool ($44), got money={m_states_mf.get((0, 0)).money if (0, 0) in m_states_mf else None}"
    )

    # 3. Perishable perish_tally <= 2 shadow combat urgency feeds min(p_b0, c_per.p_boss) into booster/reroll without mutating j_stay/p_eff_shop
    captured_pb: List[float] = []
    orig_ebr = search_v4._eval_boosters_and_reroll_v4

    def _spy_ebr(s_in, *args, **kwargs):
        captured_pb.append(float(kwargs.get("p_boss_stay", 1.0)))
        return orig_ebr(s_in, *args, **kwargs)

    monkeypatch.setattr(search_v4, "_eval_boosters_and_reroll_v4", _spy_ebr)

    st_per = base_state(ante=5, money=25, stake=8, state_name="SHOP")
    st_per.round = 13
    st_per.reroll_cost = 5
    st_per.blind_on_deck = "Big"
    st_per.blind_choices = {
        "Small": {"state": "Defeated", "key": "bl_small", "name": "Small Blind", "chips_needed": 11000},
        "Big": {"state": "Select", "key": "bl_big", "name": "Big Blind", "chips_needed": 16500},
        "Boss": {"state": "Upcoming", "key": "bl_wall", "name": "The Wall", "chips_needed": 44000},
    }
    st_per.hands["Pair"].level = 6
    st_per.hands["Pair"].chips = 100
    st_per.hands["Pair"].mult = 8
    st_per.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1, perishable=True, perish_tally=1),
        make_joker("j_cavendish", index=2, sort_id=2, perishable=True, perish_tally=1),
        make_joker("j_sly", index=3, sort_id=3, eternal=True),
    ]
    st_nonper = copy.deepcopy(st_per)
    for j in st_nonper.jokers[:2]:
        j.perishable = False
        j.perish_tally = None

    ctx_per = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=4, reroll_draws=4, q_weight=0.0, pol_weight=0.0)
    captured_pb.clear()
    solve_shop_v4(st_nonper, ctx_per)
    pb_nonper = captured_pb[0]

    captured_pb.clear()
    solve_shop_v4(st_per, ctx_per)
    pb_per = captured_pb[0]
    assert pb_nonper > 0.80 and pb_per < 0.25, f"Expected perishable shadow urgency pb_per < 0.25 vs nonper {pb_nonper:.3f}, got {pb_per:.3f}"
    # Verify c0 / state itself was NOT mutated (jokers remain undebuffed and perish_tally==1)
    assert all(not j.debuff and j.perish_tally == 1 for j in st_per.jokers[:2])


# ---------------------------------------------------------------------------
# B7. joker_order.py Mirror ox_hit Fix
# ---------------------------------------------------------------------------


def test_b7_joker_order_ox_hit_parity() -> None:
    """`joker_order._lethal_side_value_core` penalizes The Ox by `money * 3.0`, exempted for `j_vagabond` at `money <= 6`."""
    def _mk_ox_state(boss_key: str, money: int, jokers: List[Any]) -> GameState:
        st = base_state(ante=4, money=money, stake=8, state_name="SELECTING_HAND")
        st.blind = BlindInfo(key=boss_key, name="The Ox" if boss_key == "bl_ox" else "The Hook", chips_needed=100, mult=2.0, boss=True)
        st.hands["Pair"].played = 25
        st.hands["High Card"].played = 1
        st.jokers = jokers
        return st

    played = [make_card("King", "Spades", index=1, sort_id=1), make_card("King", "Hearts", index=2, sort_id=2)]
    held = [make_card("4", "Clubs", index=3, sort_id=3)]

    # 1. Without Vagabond at $20 vs $10: L1318 ox_hit penalty slope == money * 3.0 (separate from res.expected_dollars * 3.0)
    st_ox20 = _mk_ox_state("bl_ox", 20, [make_joker("j_joker", index=1, sort_id=1)])
    st_ox10 = _mk_ox_state("bl_ox", 10, [make_joker("j_joker", index=1, sort_id=1)])
    res20 = score_hand(st_ox20, played, held)
    res10 = score_hand(st_ox10, played, held)
    ox_pen20 = _lethal_side_value_core(st_ox20, played, held, res20, "Pair") - res20.expected_dollars * 3.0
    ox_pen10 = _lethal_side_value_core(st_ox10, played, held, res10, "Pair") - res10.expected_dollars * 3.0
    assert math.isclose(ox_pen20, -60.0, abs_tol=1e-6), f"Expected -60.0 ox_hit penalty at $20, got {ox_pen20:.4f}"
    assert math.isclose(ox_pen10, -30.0, abs_tol=1e-6), f"Expected -30.0 ox_hit penalty at $10, got {ox_pen10:.4f}"

    # 2. With Vagabond at $5/$6 (<= 6): 0 extra ox_hit penalty; at $20 (> 6): -60.0 penalty!
    st_v5 = _mk_ox_state("bl_ox", 5, [make_joker("j_vagabond", index=1, sort_id=1)])
    st_v6 = _mk_ox_state("bl_ox", 6, [make_joker("j_vagabond", index=1, sort_id=1)])
    st_v20 = _mk_ox_state("bl_ox", 20, [make_joker("j_vagabond", index=1, sort_id=1)])
    rv5, rv6, rv20 = score_hand(st_v5, played, held), score_hand(st_v6, played, held), score_hand(st_v20, played, held)
    pv5 = _lethal_side_value_core(st_v5, played, held, rv5, "Pair") - rv5.expected_dollars * 3.0
    pv6 = _lethal_side_value_core(st_v6, played, held, rv6, "Pair") - rv6.expected_dollars * 3.0
    pv20 = _lethal_side_value_core(st_v20, played, held, rv20, "Pair") - rv20.expected_dollars * 3.0
    assert math.isclose(pv5, 0.0, abs_tol=1e-6) and math.isclose(pv6, 0.0, abs_tol=1e-6), f"Vagabond <=$6 must have 0 ox_hit penalty: {pv5}, {pv6}"
    assert math.isclose(pv20, -60.0, abs_tol=1e-6), f"Vagabond at $20 (>6) must incur -60.0 ox_hit penalty: {pv20}"
