"""Unified Physics-Projected Utility & Shelf-Knapsack Shop Solver (Layer 6)."""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from balatro_ai.engine.cards import (
    BlindInfo,
    ConsumableCard,
    GameState,
    JokerCard,
    PlayingCard,
    ShopItem,
    base_blind_amount,
)
from balatro_ai.engine.joker_metadata import (
    LATE_ECON_FODDER_KEYS as _LATE_ECON_FODDER_KEYS,
    TIER1_ECON_KEEP_KEYS as _TIER1_ECON_KEEP_KEYS,
    WEAK_SOLO_XMULT_KEYS as _WEAK_SOLO_XMULT_KEYS,
)
from balatro_ai.solver.archetype import (
    PLANET_HAND_MAP,
    SUIT_TAROTS,
    _HOLDABLE_TAROTS,
    _PLANET_BY_HAND,
    infer_primary_hand_and_suit,
)
from balatro_ai.solver.blind_solver import (
    BlindDecision,
    _evaluate_blind_skip_utility_delta,
    _is_counter_boss,
    solve_blind_select,
)
from balatro_ai.solver.deck_sim import simulate_blind_survival_prob
from balatro_ai.solver.state_eval import (
    JOKER_FUTURE_ROLES,
    ShopDecision,
    _FIXED_JOKER_ECON,
    _HANDLIST_ORDER,
    _MULT_KEYS,
    _ShelfOp,
    _THROWBACK_POSITIVE_TAGS,
    _XMULT_KEYS,
    _active_boss_key,
    _best_joker_delta_u,
    _build_consumable_and_pack_ops,
    _build_joker_and_swap_ops,
    _build_liquidation_ops,
    _build_shelf_ops,
    _build_voucher_ops,
    _clone_state_with_mods,
    _count_pillars,
    _count_strong_xmult,
    _effective_boss_target,
    _effective_interest_cap,
    _effective_role_value,
    _eval_ante8_showdown_mixture,
    _eval_blind_survival,
    _expected_joker_econ_per_round,
    _find_joker_by_op,
    _held_consumable_combat_bonus,
    _is_active_xmult_joker,
    _is_ancient_deck_supported,
    _is_legal_payment,
    _is_post_boss_shop,
    _is_ready_invisible,
    _is_xmult_archetype_compatible,
    _item_to_joker_card,
    _joker_hand_size_contrib,
    _joker_raw_xmult,
    _luchador_identifiable_on_acorn,
    _next_blind_target,
    _principal_floor,
    _project_state_to_ante8,
    _rank_sellable_victims,
    _raw_boss_target,
    _remaining_horizon,
    _should_reroll_boss_common,
    _telescope_target_hand,
    _weakest_sellable_joker,
    choose_verdant_leaf_sell,
    estimate_build_power,
    estimate_build_power_for_jokers,
    evaluate_joker_value,
    evaluate_pack_joker_swap,
    evaluate_state_utility,
    project_ante8_power,
    score_lineup_for_shop,
)


def _apply_booster_expected_utility(
    state: GameState,
    b: ShopItem,
    prim_hand: str,
    u_paid: float,
    ns: int,
    weak_victim: Optional[JokerCard] = None,
) -> float:
    """Compute stochastic expected utility `E[U(after_pack)]` at post-payment state on uniform `ns`."""
    bname = b.name or ""
    paid_st = _clone_state_with_mods(state, state.jokers, money=int(state.money) - int(b.cost), vouchers=state.vouchers)
    is_mega = "Mega" in bname
    is_jumbo = "Jumbo" in bname
    picks = 2 if is_mega else 1
    red_fb = 0.0
    if state.has_joker("j_red_card"):
        rc_jokers = [copy.copy(j) for j in paid_st.jokers]
        rc_cur_mult = 0.0
        for j in rc_jokers:
            if not j.debuff and j.key == "j_red_card":
                j.ability = copy.deepcopy(j.ability)
                rc_cur_mult = float(j.ability.get("mult", 0.0) or 0.0)
                j.ability["mult"] = rc_cur_mult + 3.0
        rc_st = _clone_state_with_mods(paid_st, rc_jokers, money=paid_st.money, vouchers=paid_st.vouchers)
        red_fb = max(0.0, evaluate_state_utility(rc_st, n_samples=ns) - u_paid)
        p_floor_rc = _principal_floor(state)
        if (
            state.ante >= 3
            and (int(paid_st.money) < p_floor_rc + 6 or rc_cur_mult >= 9.0 or int(b.cost) >= 6 or "Standard" in bname)
        ):
            # Never burn $40+ opening packs solely to skip for marginal Red Card +3 Mult!
            red_fb *= 0.10

    if "Celestial" in bname:
        sec_hand = "Two Pair" if prim_hand == "Pair" else "Pair"
        tel_win_h = _telescope_target_hand(state)
        tel_hits_prim = state.has_voucher("v_telescope") and (tel_win_h == prim_hand)
        p_prim = (
            1.0
            if tel_hits_prim
            else (
                (0.50 if (is_jumbo or is_mega) else 0.25)
                if state.has_voucher("v_telescope")
                else (0.556 if (is_jumbo or is_mega) else 0.333)
            )
        )
        j_pl = [copy.copy(j) for j in paid_st.jokers]
        for j in j_pl:
            if not j.debuff and j.key == "j_constellation":
                j.ability = copy.deepcopy(j.ability)
                j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10 * picks
        hit_deltas = {prim_hand: 1, sec_hand: 1} if is_mega else {prim_hand: 1}
        hit_st = _clone_state_with_mods(paid_st, j_pl, money=paid_st.money, vouchers=paid_st.vouchers, hand_lv_deltas=hit_deltas)
        du_hit = max(red_fb, evaluate_state_utility(hit_st, n_samples=ns) - u_paid)
        p_floor_cel = _principal_floor(state)
        prim_lv_cel = state.hands[prim_hand].level if prim_hand in state.hands else 1
        sec_lv_cel = state.hands[sec_hand].level if sec_hand in state.hands else 1
        has_cash_sc_cel = state.has_joker("j_bull") or state.has_joker("j_bootstraps")
        poly_xm_cel = sum(1 for j in paid_st.jokers if not j.debuff and not j.hidden and j.edition == "polychrome") // 2
        strong_xm_cel = _count_strong_xmult(paid_st.jokers, prim_hand, state=paid_st) + poly_xm_cel
        has_stage3_base_amp = (
            (state.has_joker("j_photograph") and (state.has_joker("j_hanging_chad") or state.has_joker("j_sock_and_buskin")))
            or state.has_joker("j_triboulet")
            or state.has_joker("j_baron")
        )
        has_const_cel = any(not j.debuff and not j.hidden and j.key == "j_constellation" for j in paid_st.jokers)
        const_cel_bonus = (
            ((0.095 if int(paid_st.money) >= p_floor_cel else 0.055) * float(picks))
            if (has_const_cel and (int(paid_st.money) >= min(p_floor_cel, 15) or is_mega))
            else 0.0
        )
        surp_cel_ok = (
            int(paid_st.money) >= (45 if has_cash_sc_cel else p_floor_cel)
            or (int(b.cost) <= 3 and not has_cash_sc_cel and int(paid_st.money) >= 12)
        )
        surp_cel_hit = (
            (0.085 if (prim_lv_cel <= 4 or has_stage3_base_amp or tel_hits_prim) else 0.045)
            if (state.ante >= 3 and surp_cel_ok and (prim_lv_cel <= (10 if (state.ante >= 7 or int(b.cost) <= 3) else 6) or has_stage3_base_amp or tel_hits_prim))
            else 0.0
        )
        if (
            state.ante >= 3
            and (prim_lv_cel <= 4 or (tel_hits_prim and prim_lv_cel <= 6))
            and (not has_cash_sc_cel or (prim_lv_cel <= 2 and (has_stage3_base_amp or int(paid_st.money) >= 25)))
            and (state.ante <= 4 or strong_xm_cel >= 2 or tel_hits_prim or (prim_lv_cel <= 2 and (strong_xm_cel >= 1 or has_stage3_base_amp)))
            and (int(paid_st.money) >= (18 if (prim_lv_cel <= 2 and has_stage3_base_amp) else (p_floor_cel + 2)) or (tel_hits_prim and int(paid_st.money) >= 16))
        ):
            # Permanent slot-free base scaling (critical for Pair Lv1-Lv2, PhotoChad/Triboulet, and A4-A6 Telescope!)
            amp_cel = 1.45 if (prim_lv_cel <= 2 and has_stage3_base_amp) else 1.0
            du_hit += amp_cel * 0.065 * max(1.0, float(5 - min(4, prim_lv_cel))) / 4.0
        du_hit += const_cel_bonus + surp_cel_hit
        a8_pb_cel_boost = 0.0
        if state.ante == 8 and _next_blind_target(state)[0] == "Boss" and int(paid_st.money) >= (10 if has_cash_sc_cel else 0):
            bk_cel_a8 = _active_boss_key(state)
            rt_cel_a8 = _raw_boss_target(state)
            bb_cel_a8 = BlindInfo(name=bk_cel_a8, key=bk_cel_a8, chips_needed=int(rt_cel_a8), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_cel_a8 else None
            p_cel_a8 = _eval_blind_survival(paid_st, rt_cel_a8, prim_hand, boss_blind=bb_cel_a8, n_samples=2, is_ante8_final=True)[0]
            if p_cel_a8 < 0.88:
                a8_pb_cel_boost = 0.055
                du_hit += a8_pb_cel_boost
        if p_prim >= 0.999:
            return u_paid + du_hit
        sec_st = _clone_state_with_mods(paid_st, j_pl, money=paid_st.money, vouchers=paid_st.vouchers, hand_lv_deltas={sec_hand: 1})
        miss_st = _clone_state_with_mods(paid_st, j_pl, money=paid_st.money, vouchers=paid_st.vouchers)
        du_sec = max(red_fb, evaluate_state_utility(sec_st, n_samples=ns) - u_paid) + const_cel_bonus + (0.035 if surp_cel_hit > 0.0 else 0.0) + (0.020 if a8_pb_cel_boost > 0.0 else 0.0)
        if state.ante >= 4 and sec_lv_cel <= 2 and not has_cash_sc_cel and (state.ante <= 4 or strong_xm_cel >= 2) and int(paid_st.money) >= p_floor_cel + 4:
            du_sec += 0.015
        du_miss = max(red_fb, evaluate_state_utility(miss_st, n_samples=ns) - u_paid) + const_cel_bonus
        p_sec_cond = 1.0 if (is_mega or (state.has_voucher("v_telescope") and tel_win_h == sec_hand)) else (0.50 if is_jumbo else 0.33)
        return u_paid + p_prim * du_hit + (1.0 - p_prim) * (p_sec_cond * du_sec + (1.0 - p_sec_cond) * du_miss)

    if "Arcana" in bname:
        dev_r_arc, _ = _remaining_horizon(state)
        is_pre_boss_arc = (_next_blind_target(state)[0] == "Boss")
        p_floor_arc = _principal_floor(state)
        strong_xm_arc = _count_strong_xmult(paid_st.jokers, prim_hand, state=paid_st)
        rich_arc_ok = int(paid_st.money) >= p_floor_arc and (state.ante <= 4 or strong_xm_arc >= 2)
        hermit_gain = min(20, max(0, int(paid_st.money)))
        temp_gain = min(50, sum(j.sell_cost for j in paid_st.jokers))
        hi_ec, lo_ec = max(hermit_gain, temp_gain), min(hermit_gain, temp_gain)
        econ_gain = int(round(0.60 * hi_ec + 0.40 * lo_ec)) if lo_ec > 0 else hi_ec
        st_econ = _clone_state_with_mods(paid_st, paid_st.jokers, money=paid_st.money + econ_gain, vouchers=paid_st.vouchers)
        has_vamp_arc = state.has_joker("j_vampire")
        j_arc = [copy.copy(j) for j in paid_st.jokers]
        for j in j_arc:
            if not j.debuff and j.key == "j_glass":
                j.ability = copy.deepcopy(j.ability)
                j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.75 * (0.35 if (is_jumbo or is_mega) else 0.20)
            elif not j.debuff and j.key == "j_vampire":
                j.ability = copy.deepcopy(j.ability)
                j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + (0.20 if is_mega else 0.12)
        st_deck = _clone_state_with_mods(
            paid_st,
            j_arc,
            money=paid_st.money,
            vouchers=paid_st.vouchers,
            deck_cards_delta=-2 if is_mega else -1,
            extra_steel=1 if (is_jumbo or is_mega or rich_arc_ok) else 0,
            extra_glass=0 if has_vamp_arc else (1 if (dev_r_arc <= 2 or is_pre_boss_arc) else 0),
            extra_mult_cards=2 if is_mega else 1,
        )
        # Realistic Hermit/Temperance EV without draining sub-$25 interest or A5-A7 xMult-hunt cash on Normal Arcana Packs!
        mid_xm_hunt_arc = (4 <= state.ante <= 6 and strong_xm_arc < 2 and not state.has_joker("j_glass") and not state.has_joker("j_vampire"))
        if mid_xm_hunt_arc:
            p_econ = 0.36 if is_mega else (0.31 if is_jumbo else 0.20)
            p_deck = 0.48 if is_mega else (0.42 if is_jumbo else 0.32)
        else:
            p_econ = 0.43 if is_mega else (0.38 if is_jumbo else 0.24)
            p_deck = 0.56 if is_mega else (0.48 if is_jumbo else 0.38)
        if state.ante == 2 and not is_pre_boss_arc and int(paid_st.money) < 14 and len(paid_st.jokers) <= 2:
            bk_a2_arc = _active_boss_key(state)
            if bk_a2_arc in ("bl_wall", "bl_manacle", "bl_needle", "bl_flint"):
                p_econ *= 0.60
                p_deck *= 0.65
        du_ec = max(red_fb, evaluate_state_utility(st_econ, n_samples=ns) - u_paid)
        du_dk = max(red_fb, evaluate_state_utility(st_deck, n_samples=ns) - u_paid)
        if (is_pre_boss_arc or dev_r_arc <= 1) and p_deck > 0 and not has_vamp_arc:
            # In-pack targeted Tarot (Justice/Empress/Chariot/Strength/Death) lands on top ranks;
            # add held-equivalent immediate combat reliability when draw sample count is small
            probe_k = "c_justice" if (is_jumbo or is_mega) else "c_chariot"
            cc_probe = ConsumableCard(index=9, key=probe_k, set="Tarot", name=probe_k, sell_cost=1)
            du_dk = max(du_dk, 0.58 * _held_consumable_combat_bonus(
                _clone_state_with_mods(paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers, consumables=[cc_probe]),
                prim_hand,
                dev_rounds=dev_r_arc,
            ))
        bk_arc = _active_boss_key(state)
        if is_pre_boss_arc and bk_arc and not has_vamp_arc:
            rt_arc = _raw_boss_target(state)
            bb_arc = BlindInfo(name=bk_arc, key=bk_arc, chips_needed=int(rt_arc), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
            p_arc_b = _eval_blind_survival(paid_st, rt_arc, prim_hand, boss_blind=bb_arc, n_samples=2, is_ante8_final=(state.ante == 8))[0]
            arc_thresh = 0.78 if (state.ante == 8 or state.has_joker("j_glass")) else (0.58 if bk_arc == "bl_needle" else 0.50)
            if p_arc_b < arc_thresh:
                # Facing a genuinely threatened imminent Boss (or Ante 8 Final Boss / Glass Joker), hitting Justice/Chariot/Empress in Arcana is life-saving!
                cc_j_arc = ConsumableCard(index=len(paid_st.consumables) + 1, key="c_justice", set="Tarot", name="Justice", sell_cost=1)
                st_j_arc = _clone_state_with_mods(
                    paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers,
                    consumables=list(paid_st.consumables) + [cc_j_arc],
                )
                du_j_arc = max(red_fb, evaluate_state_utility(st_j_arc, n_samples=ns) - u_paid)
                p_j_hit = 0.30 if is_mega else (0.24 if is_jumbo else 0.15)
                du_dk = max(du_dk, (p_j_hit / max(0.15, p_deck)) * du_j_arc + 0.55 * du_dk)
        deck_mega_mult = ((1.36 if mid_xm_hunt_arc else 1.58) if is_pre_boss_arc else (1.26 if mid_xm_hunt_arc else 1.45)) if is_mega else 1.0
        return u_paid + p_econ * du_ec + deck_mega_mult * p_deck * du_dk + max(0.0, 1.0 - p_econ - p_deck) * red_fb

    if "Buffoon" in bname:
        has_open_slot_bp = len(paid_st.jokers) < paid_st.joker_slots
        strong_xm_bp = _count_strong_xmult(paid_st.jokers, prim_hand, state=paid_st)
        has_cash_sc_bp = state.has_joker("j_bull") or state.has_joker("j_bootstraps")
        eff_bp_victim = weak_victim
        if not has_open_slot_bp:
            cand_v_list = [weak_victim] if weak_victim is not None else []
            eff_bp_victim = _pick_voi_swappable_victim(paid_st, cand_v_list, prim_hand) if cand_v_list else None
            if eff_bp_victim is None and paid_st.ante >= 4 and strong_xm_bp == 0:
                eff_bp_victim = _pick_voi_swappable_victim(paid_st, _rank_sellable_victims(paid_st, n_samples=2), prim_hand)
            if eff_bp_victim is not None and not eff_bp_victim.debuff and not eff_bp_victim.rental:
                if has_cash_sc_bp and int(paid_st.money) < (34 if strong_xm_bp == 0 else 48) and state.ante < 8:
                    eff_bp_victim = None
                elif state.stake >= 3 and int(paid_st.money) < _principal_floor(state) and state.ante < 8:
                    allow_sub_cap_bp = (
                        state.ante >= 6 and strong_xm_bp == 0 and (is_jumbo or is_mega) and int(paid_st.money) >= 16
                    )
                    if not allow_sub_cap_bp and _next_blind_target(state)[0] == "Boss" and state.ante >= 4:
                        bk_bp_f = _active_boss_key(state)
                        rt_bp_f = _raw_boss_target(state)
                        bb_bp_f = BlindInfo(name=bk_bp_f, key=bk_bp_f, chips_needed=int(rt_bp_f), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_bp_f else None
                        p_bp_f = _eval_blind_survival(paid_st, rt_bp_f, prim_hand, boss_blind=bb_bp_f, n_samples=2, is_ante8_final=False)[0]
                        allow_sub_cap_bp = p_bp_f < (0.68 if strong_xm_bp == 0 else 0.45)
                    if not allow_sub_cap_bp:
                        eff_bp_victim = None
        can_take = has_open_slot_bp or eff_bp_victim is not None
        if not can_take:
            return u_paid + red_fb
        owned_keys_bp = {j.key for j in paid_st.jokers if not j.hidden}
        c1_key = "j_green_joker" if "j_abstract" in owned_keys_bp else "j_abstract"
        c2_key = "j_sly" if "j_blue_joker" in owned_keys_bp else "j_blue_joker"
        if "j_cavendish" not in owned_keys_bp:
            xm_probe = JokerCard(index=99, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=3, ability={"extra": {"Xmult": 2.25, "odds": 1000}})
        elif "j_duo" not in owned_keys_bp:
            xm_probe = JokerCard(index=99, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"})
        else:
            xm_probe = JokerCard(index=99, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"extra": 0.25, "x_mult": 2.25})
        p_c1 = JokerCard(index=99, key=c1_key, name=c1_key, rarity=1, sell_cost=2, ability={"mult": 10} if c1_key == "j_green_joker" else {})
        p_c2 = JokerCard(index=99, key=c2_key, name=c2_key, rarity=1, sell_cost=2, ability={"t_chips": 50, "type": "Pair"} if c2_key == "j_sly" else {})
        mult_pillars_bp = _count_pillars(paid_st.jokers, prim_hand, paid_st.ante, state=paid_st)["mult"]
        allow_flat_bp_full = has_open_slot_bp or paid_st.ante <= 3 or mult_pillars_bp == 0 or (eff_bp_victim is not None and eff_bp_victim.debuff)
        g_c1 = max(red_fb, _best_joker_delta_u(p_c1, paid_st, price=0, u_now_cached=u_paid, fast_single_victim=eff_bp_victim, n_samples=ns)) if allow_flat_bp_full else red_fb
        g_c2 = max(red_fb, _best_joker_delta_u(p_c2, paid_st, price=0, u_now_cached=u_paid, fast_single_victim=eff_bp_victim, n_samples=ns)) if allow_flat_bp_full else red_fb
        g_xm = max(red_fb, _best_joker_delta_u(xm_probe, paid_st, price=0, u_now_cached=u_paid, fast_single_victim=eff_bp_victim, n_samples=ns))
        if is_jumbo or is_mega:
            mega_f = 1.25 if (is_mega and len(paid_st.jokers) + 2 <= paid_st.joker_slots) else 1.0
            if has_open_slot_bp:
                exp_du = mega_f * (0.33 * g_xm + 0.28 * g_c1 + 0.22 * g_c2) + 0.17 * red_fb
            elif strong_xm_bp == 0:
                w_xm_j = 0.21 if paid_st.ante >= 4 else 0.18
                w_c1_j = 0.08 if allow_flat_bp_full else 0.0
                w_c2_j = 0.06 if allow_flat_bp_full else 0.0
                exp_du = w_xm_j * g_xm + w_c1_j * g_c1 + w_c2_j * g_c2 + max(0.0, 1.0 - w_xm_j - w_c1_j - w_c2_j) * red_fb
            elif strong_xm_bp == 1 and paid_st.ante >= 3:
                w_c1_j = 0.06 if allow_flat_bp_full else 0.0
                w_c2_j = 0.04 if allow_flat_bp_full else 0.0
                exp_du = 0.125 * g_xm + w_c1_j * g_c1 + w_c2_j * g_c2 + max(0.0, 0.875 - w_c1_j - w_c2_j) * red_fb
            else:
                exp_du = 0.04 * g_xm + 0.96 * red_fb
        else:
            if has_open_slot_bp:
                exp_du = 0.24 * g_xm + 0.26 * g_c1 + 0.22 * g_c2 + 0.28 * red_fb
            elif strong_xm_bp == 0:
                w_xm_n = 0.120 if paid_st.ante >= 4 else 0.12
                w_c1_n = 0.06 if allow_flat_bp_full else 0.0
                w_c2_n = 0.04 if allow_flat_bp_full else 0.0
                exp_du = w_xm_n * g_xm + w_c1_n * g_c1 + w_c2_n * g_c2 + max(0.0, 1.0 - w_xm_n - w_c1_n - w_c2_n) * red_fb
            elif strong_xm_bp == 1 and paid_st.ante >= 3:
                w_c1_n = 0.04 if allow_flat_bp_full else 0.0
                w_c2_n = 0.03 if allow_flat_bp_full else 0.0
                exp_du = 0.072 * g_xm + w_c1_n * g_c1 + w_c2_n * g_c2 + max(0.0, 0.928 - w_c1_n - w_c2_n) * red_fb
            else:
                exp_du = 0.02 * g_xm + 0.98 * red_fb
        bk_bp = _active_boss_key(state)
        if state.ante >= 4 and bk_bp and (_next_blind_target(state)[0] == "Boss" or bk_bp in ("bl_plant", "bl_wall", "bl_needle")):
            rt_bp = _raw_boss_target(state)
            bb_bp = BlindInfo(name=bk_bp, key=bk_bp, chips_needed=int(rt_bp), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
            p_bp_b = _eval_blind_survival(paid_st, rt_bp, prim_hand, boss_blind=bb_bp, n_samples=2, is_ante8_final=(state.ante == 8))[0]
            if p_bp_b < (0.45 if _next_blind_target(state)[0] == "Boss" else 0.35):
                bail_du = 0.0
                if "j_luchador" not in owned_keys_bp:
                    pr_l = JokerCard(index=99, key="j_luchador", name="Luchador", rarity=2, sell_cost=2, can_sell=True)
                    bail_du = max(bail_du, _best_joker_delta_u(pr_l, paid_st, price=0, u_now_cached=u_paid, fast_single_victim=eff_bp_victim, n_samples=ns))
                if "j_mr_bones" not in owned_keys_bp and _next_blind_target(state)[0] == "Boss":
                    pr_b = JokerCard(index=99, key="j_mr_bones", name="Mr. Bones", rarity=2, sell_cost=2, can_sell=True)
                    bail_du = max(bail_du, _best_joker_delta_u(pr_b, paid_st, price=0, u_now_cached=u_paid, fast_single_victim=eff_bp_victim, n_samples=ns))
                exp_du += (0.085 if (is_jumbo or is_mega) else 0.045) * max(0.0, bail_du)
        return u_paid + exp_du

    if "Standard" in bname:
        if any(not j.debuff and j.key == "j_hologram" for j in paid_st.jokers):
            j_holo = [copy.copy(j) for j in paid_st.jokers]
            for j in j_holo:
                if not j.debuff and j.key == "j_hologram":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25 * picks
            holo_st = _clone_state_with_mods(paid_st, j_holo, money=paid_st.money, vouchers=paid_st.vouchers)
            return u_paid + max(red_fb, evaluate_state_utility(holo_st, n_samples=ns) - u_paid)
        dev_r, _ = _remaining_horizon(state)
        is_pre_boss_std = (_next_blind_target(state)[0] == "Boss")
        bs_owned = sum(1 for c in paid_st.full_deck if c.seal == "Blue")
        p_floor_std = _principal_floor(state)
        strong_xm_std = _count_strong_xmult(paid_st.jokers, prim_hand, state=paid_st)
        pre_boss_crisis_std = False
        if is_pre_boss_std:
            bk_std = _active_boss_key(state)
            if bk_std:
                rt_std = _raw_boss_target(state)
                bb_std = BlindInfo(name=bk_std, key=bk_std, chips_needed=int(rt_std), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
                p_std_b = _eval_blind_survival(paid_st, rt_std, prim_hand, boss_blind=bb_std, n_samples=2, is_ante8_final=(state.ante == 8))[0]
                pre_boss_crisis_std = p_std_b < 0.65
        elif state.ante >= 4:
            _, nt_std_imm = _next_blind_target(state)
            p_std_imm = _eval_blind_survival(paid_st, nt_std_imm, prim_hand, boss_blind=None, n_samples=2, is_ante8_final=False)[0]
            pre_boss_crisis_std = p_std_imm < 0.55
        cheap_std_disc = int(b.cost) <= 3
        std_bs_hunt_ok = (
            not pre_boss_crisis_std
            and dev_r >= 5
            and bs_owned < 3
            and (
                (state.ante <= 2 and bs_owned < 2 and int(paid_st.money) >= max(25, p_floor_std))
                or (
                    state.ante >= 3
                    and (
                        (
                            bs_owned == 0
                            and dev_r >= 6
                            and int(paid_st.money) >= (
                                min(p_floor_std, 16) if cheap_std_disc else (min(p_floor_std, 19) if (is_jumbo or is_mega) else min(p_floor_std, 21))
                            )
                        )
                        or (
                            bs_owned == 1
                            and int(paid_st.money) >= (
                                min(p_floor_std, 19) if cheap_std_disc else (min(p_floor_std, 21) if (is_jumbo or is_mega) else min(p_floor_std, 23))
                            )
                        )
                        or (
                            bs_owned == 2
                            and dev_r >= 6
                            and (is_jumbo or is_mega or cheap_std_disc)
                            and int(paid_st.money) >= min(p_floor_std, 24)
                        )
                    )
                )
            )
        )
        mega_std_m = 1.45 if is_mega else 1.0
        # Model Red/Purple Seal + Edition value in Standard Packs alongside Blue Seal & Steel
        has_red_syn = any(
            not j.debuff and not j.hidden and j.key in ("j_photograph", "j_triboulet", "j_baron", "j_mime", "j_wee", "j_bloodstone", "j_glass")
            for j in paid_st.jokers
        ) or sum(1 for c in paid_st.full_deck if c.is_steel or c.is_glass) >= 2
        has_purp_syn = (not state.has_joker("j_burglar")) and dev_r >= 5
        p_rp_std = 0.22 if (is_jumbo or is_mega) else 0.14
        du_rp_std = 0.0
        if has_red_syn or has_purp_syn:
            rp_card = PlayingCard(
                index=997,
                rank="King" if has_red_syn else "10",
                rank_id=13 if has_red_syn else 10,
                suit="Spades",
                base_chips=10,
                seal="Red" if has_red_syn else "Purple",
                edition="polychrome" if (is_jumbo or is_mega) else None,
            )
            rp_st = _clone_state_with_mods(paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers)
            rp_st.full_deck = [copy.copy(c) for c in paid_st.full_deck] + [rp_card]
            du_rp_std = max(red_fb, evaluate_state_utility(rp_st, n_samples=ns) - u_paid)
            if has_purp_syn and len(paid_st.consumables) < paid_st.consumable_slots:
                du_rp_std = max(du_rp_std, 0.028)
        if dev_r >= 4 and prim_hand in ("High Card", "Pair", "Two Pair"):
            seal_st = _clone_state_with_mods(paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers, extra_steel=1)
            du_s = max(red_fb, evaluate_state_utility(seal_st, n_samples=ns) - u_paid)
            p_hit_std = 0.11 if (is_jumbo or is_mega) else 0.07
            u_std_ev = u_paid + mega_std_m * (p_hit_std * du_s + p_rp_std * 0.45 * du_rp_std) + max(0.0, 1.0 - p_hit_std - p_rp_std * 0.45) * red_fb
            if std_bs_hunt_ok:
                bs_st = _clone_state_with_mods(paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers)
                bs_deck = [copy.copy(c) for c in paid_st.full_deck]
                plain_idx = next((i_c for i_c, c_b in enumerate(bs_deck) if not c_b.debuff and c_b.seal is None), None)
                if plain_idx is not None:
                    bs_deck[plain_idx].seal = "Blue"
                else:
                    bs_deck.append(PlayingCard(index=999, rank="10", rank_id=10, suit="Spades", base_chips=10, seal="Blue"))
                bs_st.full_deck = bs_deck
                bs_floor = ((0.52 if bs_owned == 0 else 0.36) * min(1.0, float(dev_r) / 9.0)) if (bs_owned < 2 and dev_r >= 6) else 0.0
                du_bs = min(1.05, max(red_fb, bs_floor, evaluate_state_utility(bs_st, n_samples=ns) - u_paid))
                p_bs = 0.226 if (is_jumbo or is_mega) else 0.143
                u_std_ev = max(
                    u_std_ev,
                    u_paid + mega_std_m * (p_bs * du_bs + p_hit_std * 0.5 * du_s + p_rp_std * 0.35 * du_rp_std) + max(0.0, 1.0 - p_bs - 0.5 * p_hit_std - 0.35 * p_rp_std) * red_fb,
                )
            return u_std_ev
        if std_bs_hunt_ok:
            bs_st = _clone_state_with_mods(paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers)
            bs_deck = [copy.copy(c) for c in paid_st.full_deck]
            plain_idx = next((i_c for i_c, c_b in enumerate(bs_deck) if not c_b.debuff and c_b.seal is None), None)
            if plain_idx is not None:
                bs_deck[plain_idx].seal = "Blue"
            else:
                bs_deck.append(PlayingCard(index=999, rank="10", rank_id=10, suit="Spades", base_chips=10, seal="Blue"))
            bs_st.full_deck = bs_deck
            bs_floor = ((0.52 if bs_owned == 0 else 0.36) * min(1.0, float(dev_r) / 9.0)) if (bs_owned < 2 and dev_r >= 6) else 0.0
            du_bs = min(1.05, max(red_fb, bs_floor, evaluate_state_utility(bs_st, n_samples=ns) - u_paid))
            p_bs = 0.226 if (is_jumbo or is_mega) else 0.143
            return u_paid + mega_std_m * (p_bs * du_bs + p_rp_std * 0.35 * du_rp_std) + max(0.0, 1.0 - p_bs - 0.35 * p_rp_std) * red_fb
        if dev_r <= 3 and (dev_r == 0 or state.ante == 8 or is_pre_boss_std) and len(paid_st.full_deck) < (64 if state.ante == 8 else 55):
            enh_st = _clone_state_with_mods(
                paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers,
                extra_glass=1, extra_steel=1 if is_mega else 0,
            )
            du_e = max(red_fb, evaluate_state_utility(enh_st, n_samples=ns) - u_paid)
            if state.ante == 8 and is_pre_boss_std and pre_boss_crisis_std and int(paid_st.money) >= (10 if (state.has_joker("j_bull") or state.has_joker("j_bootstraps")) else 0):
                du_e = max(du_e, 0.095)
            p_hit_late = (0.28 if (is_jumbo or is_mega) else 0.20) if (state.ante == 8 and pre_boss_crisis_std) else (0.24 if (is_jumbo or is_mega) else 0.16)
            return u_paid + mega_std_m * p_hit_late * du_e + (1.0 - p_hit_late) * red_fb
        if du_rp_std > red_fb:
            return u_paid + mega_std_m * p_rp_std * du_rp_std + (1.0 - p_rp_std) * red_fb
        return u_paid + red_fb

    if "Spectral" in bname:
        mega_sp_m = 1.45 if is_mega else 1.0
        st_immo = _clone_state_with_mods(
            paid_st, paid_st.jokers, money=paid_st.money + 20, vouchers=paid_st.vouchers, deck_cards_delta=-5
        )
        st_seal = _clone_state_with_mods(
            paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers, extra_steel=1
        )
        du_im = max(red_fb, evaluate_state_utility(st_immo, n_samples=ns) - u_paid)
        du_sl = max(red_fb, evaluate_state_utility(st_seal, n_samples=ns) - u_paid)
        bk_sp = _active_boss_key(state)
        if bk_sp and _next_blind_target(state)[0] == "Boss":
            rt_sp = _raw_boss_target(state)
            bb_sp = BlindInfo(name=bk_sp, key=bk_sp, chips_needed=int(rt_sp), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
            p_sp_b = _eval_blind_survival(paid_st, rt_sp, prim_hand, boss_blind=bb_sp, n_samples=2, is_ante8_final=(state.ante == 8))[0]
            if p_sp_b < (0.58 if bk_sp == "bl_needle" else 0.50):
                # When genuinely threatened by the imminent Boss (e.g. The Needle), Hex/Aura/Deja Vu/Wraith offer real survival rescue!
                cc_sp_j = ConsumableCard(index=len(paid_st.consumables) + 1, key="c_justice", set="Tarot", name="Justice", sell_cost=1)
                st_sp_burst = _clone_state_with_mods(
                    paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers,
                    consumables=list(paid_st.consumables) + [cc_sp_j], extra_steel=1,
                )
                du_sl = max(du_sl, 0.72 * (evaluate_state_utility(st_sp_burst, n_samples=ns) - u_paid))
        p_immo = 0.20 if (is_jumbo or is_mega) else 0.11
        full_slots_sp = len(paid_st.jokers) >= paid_st.joker_slots
        p_seal = (0.32 if (is_jumbo or is_mega) else 0.22) if full_slots_sp else (0.40 if (is_jumbo or is_mega) else 0.30)
        dev_r_sp, _ = _remaining_horizon(state)
        bs_owned_sp = sum(1 for c in paid_st.full_deck if c.seal == "Blue")
        if dev_r_sp >= 6 and bs_owned_sp < 2 and int(paid_st.money) >= 20:
            # Spectral Pack also offers Trance (guaranteed Blue Seal = +8..12 free primary Planet levels!)
            bs_sp_st = _clone_state_with_mods(paid_st, paid_st.jokers, money=paid_st.money, vouchers=paid_st.vouchers)
            bs_sp_st.full_deck = [copy.copy(c) for c in paid_st.full_deck] + [
                PlayingCard(index=998, rank="10", rank_id=10, suit="Spades", base_chips=10, seal="Blue")
            ]
            du_trance = max(red_fb, evaluate_state_utility(bs_sp_st, n_samples=ns) - u_paid)
            p_trance = 0.21 if (is_jumbo or is_mega) else 0.11
            rem_p_seal = max(0.0, p_seal - p_trance * 0.5)
            return (
                u_paid
                + mega_sp_m * (p_immo * du_im + p_trance * du_trance + rem_p_seal * du_sl)
                + max(0.0, 1.0 - p_immo - p_trance - rem_p_seal) * red_fb
            )
        return u_paid + mega_sp_m * (p_immo * du_im + p_seal * du_sl) + max(0.0, 1.0 - p_immo - p_seal) * red_fb

    return u_paid + red_fb


def _must_reserve_boss_reroll_cash(state: GameState, prim_hand: str) -> Tuple[bool, float, Optional[BlindInfo]]:
    """Return `(reserve_10, raw_boss_tgt, boss_blind)` when owning Director's Cut/Retcon before a lethal counter-Boss."""
    if _next_blind_target(state)[0] != "Boss":
        return False, 0.0, None
    has_dc = (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon")) and (
        not state.boss_rerolled or state.has_voucher("v_retcon")
    )
    if not has_dc or state.has_joker("j_chicot"):
        return False, 0.0, None
    avail_c = int(state.money) - int(state.bankrupt_at)
    if avail_c < 10:
        return False, 0.0, None
    bk = _active_boss_key(state)
    if not bk:
        return False, 0.0, None
    rt = _raw_boss_target(state)
    bb = BlindInfo(name=bk, key=bk, chips_needed=int(rt), boss=True, disabled=False, debuff={})
    is_a8 = (state.ante == 8)
    ns_dc_chk = 12 if bk == "bl_needle" else (8 if bk == "bl_final_heart" else 4)
    p_cur = _eval_blind_survival(state, rt, prim_hand, boss_blind=bb, n_samples=ns_dc_chk, is_ante8_final=is_a8)[0]
    if is_a8 and bk != "bl_final_vessel" and not state.has_voucher("v_retcon"):
        if bk == "bl_final_heart":
            if p_cur >= 0.64:
                return False, rt, bb
        else:
            # With single-use Director's Cut on Ante 8 against Bell/Acorn/Leaf, never reserve $10 to gamble into 25% 600k Violet Vessel + 25% Crimson Heart unless desperate!
            if p_cur >= 0.42:
                return False, rt, bb
    elif p_cur >= (0.96 if bk == "bl_final_vessel" else 0.78):
        return False, rt, bb
    rr_st = _clone_state_with_mods(state, state.jokers, money=int(state.money) - 10, vouchers=state.vouchers)
    rr_st.boss_rerolled = True
    if is_a8:
        p_alt = _eval_ante8_showdown_mixture(
            rr_st, prim_hand, 4, known_a8_boss_key="", exclude_boss_key=bk, use_real_heart=True, allow_luchador_a8=True
        )[0]
    else:
        gen_t = float(base_blind_amount(state.ante, state.stake)) * (4.0 if state.deck == "b_plasma" else 2.0)
        p_alt = _eval_blind_survival(rr_st, gen_t * 1.18, prim_hand, boss_blind=None, n_samples=4, is_ante8_final=False)[0]
    if bk == "bl_final_vessel" and p_cur < 0.96:
        return (p_alt >= p_cur + 0.02 or p_cur < 0.78), rt, bb
    return (p_alt >= p_cur + 0.10 or (p_cur < 0.35 and p_alt > p_cur + 0.06)), rt, bb


def _apply_op_after_op1(op1: _ShelfOp, op2: _ShelfOp, s1: GameState) -> Optional[GameState]:
    if (
        op1.kind in ("sell_fodder", "sell_invis")
        and op2.sold_joker_sort_id == 0
        and op1.sold_joker_idx > 0
        and op2.sold_joker_idx > op1.sold_joker_idx
    ):
        adj_op2 = copy.copy(op2)
        adj_op2.sold_joker_idx = op2.sold_joker_idx - 1
        return adj_op2.apply_fn(s1)
    return op2.apply_fn(s1)


def _solve_shelf_knapsack(
    state: GameState,
    u_stay: float,
    prim_hand: str,
    ns: int,
    weak_victim: Optional[JokerCard] = None,
    top_victims: Optional[Sequence[JokerCard]] = None,
    out_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Optional[ShopDecision]]:
    """Find globally optimal multi-item bundle on the visible shelf and return its exact first step."""
    ops = _build_shelf_ops(state, prim_hand, top_victims=top_victims)
    avail_cash = int(state.money) - int(state.bankrupt_at)
    reserve_dc_10, dc_rt, dc_bb = _must_reserve_boss_reroll_cash(state, prim_hand)
    hiero_pen_val = (
        0.55
        if (state.stake >= 3 and (_count_strong_xmult(state.jokers, prim_hand, state=state) == 0 or int(state.base_hands or state.hands_left or 4) <= 4))
        else 0.38
    )

    evaluated_single: List[Tuple[float, _ShelfOp, GameState]] = []
    for op in ops:
        s1 = op.apply_fn(state)
        if s1 is None:
            continue
        if (
            reserve_dc_10
            and (int(s1.money) - int(s1.bankrupt_at)) < 10
            and op.kind not in ("hermit", "temp", "fool", "sell_fodder", "sell_invis")
            and not (op.item is not None and op.item.key in ("j_luchador", "j_mr_bones", "j_chicot"))
        ):
            # Never spend below $10 before a lethal counter-Boss when Director's Cut can save us — unless this purchase itself beats or strongly improves vs the Boss!
            p_s1_dc = _eval_blind_survival(s1, dc_rt, prim_hand, boss_blind=dc_bb, n_samples=4, is_ante8_final=(state.ante == 8))[0]
            is_premier_copier_xm = op.cand_joker is not None and JOKER_FUTURE_ROLES.get(op.cand_joker.key, (6.0, "util"))[1] in ("copier", "xmult")
            p_cur_dc_ref = _eval_blind_survival(state, dc_rt, prim_hand, boss_blind=dc_bb, n_samples=4, is_ante8_final=(state.ante == 8))[0] if is_premier_copier_xm else 1.0
            if p_s1_dc < 0.82 and not (is_premier_copier_xm and p_s1_dc > p_cur_dc_ref + 0.10):
                continue
        u1 = evaluate_state_utility(s1, n_samples=ns)
        if op.kind == "wheel":
            u1 += 0.035 * min(2.0, float(state.probabilities_normal or 1.0))
        elif op.kind == "spectral" and op.item is not None and op.item.key == "c_high_priestess" and not state.has_joker("j_campfire"):
            free_hp = int(state.consumable_slots) - len(state.consumables)
            p_hp = 0.42 if free_hp >= 2 else 0.22
            s1_hp_hit = _clone_state_with_mods(s1, s1.jokers, money=max(0, int(s1.money) - 1), vouchers=s1.vouchers, hand_lv_deltas={prim_hand: 1})
            u1 += p_hp * max(0.0, evaluate_state_utility(s1_hp_hit, n_samples=ns) - u1)
        elif op.kind == "voucher" and op.item is not None and op.item.key in ("v_hieroglyph", "v_petroglyph"):
            # Account for the extra Ante's 3-blind attrition hazard inserted by dropping an Ante (and -1 Hand on Green Stake+!)
            u1 -= hiero_pen_val if op.item.key == "v_hieroglyph" else 0.22
        elif op.kind == "campfire_cycle" and state.ante >= 5 and int(s1.money) >= 15:
            min_cf_kn = min(
                (max(1.0, (_joker_raw_xmult(j_c) or 1.0)) for j_c in state.jokers if not j_c.debuff and j_c.key == "j_campfire"),
                default=2.0,
            )
            block_bull_cf_kn = (
                state.ante < 8
                and _next_blind_target(state)[0] != "Boss"
                and (state.has_joker("j_bull") or state.has_joker("j_bootstraps"))
                and (
                    min_cf_kn > 1.50
                    or _eval_blind_survival(state, _next_blind_target(state)[1], prim_hand, boss_blind=None, n_samples=2)[0] >= 0.80
                )
            )
            if not block_bull_cf_kn and (min_cf_kn < 1.50 or int(s1.money) >= 30 or (min_cf_kn <= 1.50 and int(s1.money) >= 20)):
                u1 += 0.035
        evaluated_single.append((u1, op, s1))

    best_u = u_stay
    best_first_dec: Optional[ShopDecision] = None
    best_booster_cand: Optional[Tuple[float, Any, ShopDecision]] = None

    p_next_pk_cached: Optional[float] = None
    nslot_kn, ntgt_kn = _next_blind_target(state)
    p_floor_pk = _principal_floor(state)
    for b in state.shop_boosters:
        if b.cost > 0 and b.cost > avail_cash:
            continue
        if reserve_dc_10 and int(b.cost) > 0 and (avail_cash - int(b.cost)) < 10:
            # Keep $10 reserved for Director's Cut Boss reroll before a lethal counter-Boss (The Needle/Plant/Water/Vessel)!
            continue
        post_b_cash = int(state.money) - int(b.cost)
        if int(b.cost) > 0 and post_b_cash < 0:
            # Enforce cash floor even with Credit Card: never go into negative debt for Arcana/Standard/Celestial packs before Ante 8 Final Boss!
            if p_next_pk_cached is None:
                bk_pk = _active_boss_key(state)
                rt_pk = _raw_boss_target(state)
                bb_pk = BlindInfo(name=bk_pk, key=bk_pk, chips_needed=int(rt_pk), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_pk else None
                p_next_pk_cached = _eval_blind_survival(
                    state, rt_pk if nslot_kn == "Boss" else ntgt_kn, prim_hand,
                    boss_blind=(bb_pk if nslot_kn == "Boss" else None), n_samples=2, is_ante8_final=(state.ante == 8 and nslot_kn == "Boss"),
                )[0]
            allow_debt_pack = (
                (state.ante == 8 and nslot_kn == "Boss" and p_next_pk_cached < 0.65)
                or (
                    "Buffoon" in str(b.name or "")
                    and (len(state.jokers) < state.joker_slots or weak_victim is not None)
                    and nslot_kn == "Boss"
                    and p_next_pk_cached < 0.45
                )
            )
            if not allow_debt_pack:
                continue
        paid_st = _clone_state_with_mods(state, state.jokers, money=post_b_cash, vouchers=state.vouchers)
        u_paid = evaluate_state_utility(paid_st, n_samples=ns)
        u_pack = _apply_booster_expected_utility(state, b, prim_hand, u_paid, ns=ns, weak_victim=weak_victim)
        dec_b = ShopDecision(action="buy_booster", area="boosters", index=b.index, reason=f"open {b.name} (${b.cost})")
        if best_booster_cand is None or u_pack > best_booster_cand[0]:
            best_booster_cand = (u_pack, b, dec_b)
        if u_pack > best_u + 0.002:
            best_u = u_pack
            best_first_dec = dec_b

    if not evaluated_single:
        if out_meta is not None:
            out_meta["banned_op_ids"] = set()
            out_meta["reserve_dc_10"] = reserve_dc_10
            out_meta["dc_rt"] = dc_rt
            out_meta["dc_bb"] = dc_bb
        return best_u, best_first_dec

    evaluated_single.sort(key=lambda x: x[0], reverse=True)
    op_min_edge_map: Dict[str, float] = {}
    banned_op_ids: set[str] = set()
    op_solo_u_map: Dict[str, float] = {op_e.op_id: u_e for u_e, op_e, _ in evaluated_single}
    _tier1_econ_keep = _TIER1_ECON_KEEP_KEYS
    _prim_bm_kn = float(state.hands[prim_hand].mult) if prim_hand in state.hands else 2.0
    _has_big_bar_mult_kn = any(
        not jm_k.debuff and not jm_k.hidden
        and jm_k.key in ("j_green_joker", "j_ride_the_bus", "j_supernova", "j_trousers", "j_bootstraps", "j_red_card", "j_flash")
        and (float((jm_k.ability or {}).get("mult", 0.0) or 0.0) >= 20.0 or (jm_k.key == "j_supernova" and int(state.hands[prim_hand].played if prim_hand in state.hands else 0) >= 18))
        for jm_k in state.jokers
    )
    _photo_partners_kn = (
        {"j_hanging_chad", "j_sock_and_buskin", "j_blueprint", "j_brainstorm"}
        if (_prim_bm_kn >= 8.0 and not _has_big_bar_mult_kn)
        else {"j_hanging_chad", "j_sock_and_buskin"}
    )
    _chad_partners_kn = {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"}
    owned_live_keys_kn = {j.key for j in state.jokers if not j.debuff and not j.hidden}
    mult_pillar_cnt_kn = _count_pillars(state.jokers, prim_hand, ante=state.ante, state=state)["mult"]
    prim_lv_kn = int(state.hands[prim_hand].level) if prim_hand in state.hands else 1
    p_next_swap_chk: Optional[float] = None
    p_next_wo_bones_chk: Optional[float] = None
    a8_overkill_lock: Optional[bool] = None
    for u1, op1, s1_chk in evaluated_single:
        if op1.kind == "sell_fodder":
            min_edge = 0.015 if op1.require_second_step else 0.010
        elif op1.kind == "swap_joker" and op1.cand_joker is not None:
            cand_role = JOKER_FUTURE_ROLES.get(op1.cand_joker.key, (6.0, "util"))[1]
            sold_obj = _find_joker_by_op(state.jokers, op1.sold_joker_sort_id, op1.sold_joker_idx)
            same_shop_bought_keys = set((state.raw or {}).get("_shop_bought_keys") or ()) if isinstance(state.raw, dict) else set()
            if (
                sold_obj is not None
                and not sold_obj.debuff
                and not sold_obj.rental
                and sold_obj.key != "j_diet_cola"
                and sold_obj.key in same_shop_bought_keys
            ):
                if (
                    cand_role not in ("xmult", "copier")
                    and op1.cand_joker.edition != "polychrome"
                    and op1.cand_joker.key not in ("j_luchador", "j_mr_bones", "j_chicot", "j_blueprint", "j_brainstorm")
                ):
                    # Never churn a joker just bought earlier in the exact same shop visit into another flat/utility card!
                    banned_op_ids.add(op1.op_id)
                    continue
            _splash_enables_xm_kn = state.has_joker("j_flower_pot") or (
                state.has_joker("j_seeing_double") and prim_hand in ("High Card", "Pair") and not state.has_joker("j_smeared")
            )
            _fodder_swap_ok = {
                "j_8_ball", "j_seance", "j_loyalty_card", "j_credit_card",
                "j_riff_raff", "j_ring_master", "j_matador", "j_diet_cola",
                "j_delayed_grat", "j_todo_list", "j_faceless", "j_juggler", "j_drunkard",
            }
            if state.ante >= 4 and prim_hand not in ("Straight", "Straight Flush"):
                _fodder_swap_ok.add("j_superposition")
            if not _splash_enables_xm_kn:
                _fodder_swap_ok.add("j_splash")
            if state.ante >= 5 and not state.has_joker("j_oops"):
                _fodder_swap_ok.add("j_space")
            _econ_fodder_late = _LATE_ECON_FODDER_KEYS
            sold_is_expiring_or_fodder = (
                sold_obj is None
                or sold_obj.debuff
                or sold_obj.rental
                or (sold_obj.key in _fodder_swap_ok and sold_obj.edition not in ("foil", "holo", "polychrome"))
                or (state.ante >= 5 and sold_obj.key in _econ_fodder_late and sold_obj.edition not in ("foil", "holo", "polychrome"))
                or (
                    cand_role != "econ"
                    and sold_obj.key in ("j_vampire", "j_obelisk", "j_glass", "j_lucky_cat", "j_steel_joker", "j_drivers_license", "j_hit_the_road", "j_campfire")
                    and (_joker_raw_xmult(sold_obj) or 1.0) <= 1.05
                    and not _is_active_xmult_joker(sold_obj, state=state)
                )
                or (sold_obj.key == "j_popcorn" and float(sold_obj.ability.get("mult", 20.0) or 20.0) <= 8.0)
                or (sold_obj.key == "j_ice_cream" and float((sold_obj.ability.get("extra") or {}).get("chips", 100.0) if isinstance(sold_obj.ability.get("extra"), dict) else 100.0) <= 40.0)
                or (sold_obj.key == "j_selzer" and int(sold_obj.ability.get("extra", 10) or 10) <= 3)
            )
            cur_econ_kn = sum(
                1 for j in state.jokers
                if not j.debuff and not j.hidden and j.key in (_tier1_econ_keep | {"j_chaos", "j_egg", "j_gift", "j_satellite"})
            )
            is_early_s_tier_econ_buy = (
                state.ante <= 3
                and cur_econ_kn <= 1
                and op1.cand_joker.key in (_tier1_econ_keep | {"j_chaos"})
            )
            _real_engine_cands_kn = {
                "j_burglar", "j_stuntman", "j_bull", "j_bootstraps", "j_green_joker",
                "j_ride_the_bus", "j_trousers", "j_supernova", "j_square", "j_wee",
                "j_runner", "j_burnt", "j_luchador", "j_mr_bones",
            }
            if state.ante <= 5:
                _real_engine_cands_kn.add("j_hanging_chad")
            cand_triggers_baseball_kn = (
                state.has_joker("j_baseball")
                and int(op1.cand_joker.rarity or 1) == 2
                and op1.cand_joker.key != "j_baseball"
                and (sold_obj is None or (sold_obj.key != "j_baseball" and int(sold_obj.rarity or 1) != 2))
            )
            lateral_churn = (
                cand_role not in ("xmult", "copier")
                and not cand_triggers_baseball_kn
                and not is_early_s_tier_econ_buy
                and op1.cand_joker.edition != "polychrome"
                and op1.cand_joker.key not in _real_engine_cands_kn
                and not sold_is_expiring_or_fodder
            )
            sold_is_core_xm = (
                sold_obj is not None
                and not sold_obj.debuff
                and (
                    sold_obj.key in (
                        "j_blueprint", "j_brainstorm",
                        "j_duo", "j_blackboard", "j_cavendish", "j_campfire", "j_burglar",
                        "j_triboulet", "j_chicot",
                    )
                    or (sold_obj.key == "j_ancient" and (state.ante <= 3 or _is_ancient_deck_supported(state)))
                    or (
                        sold_obj.key == "j_card_sharp"
                        and not (
                            nslot_kn == "Boss"
                            and _active_boss_key(state) in ("bl_needle", "bl_eye")
                            and not state.has_joker("j_chicot")
                            and not (
                                (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon"))
                                and (not state.boss_rerolled or state.has_voucher("v_retcon"))
                                and (int(state.money) - int(state.bankrupt_at)) >= 10
                            )
                            and _eval_blind_survival(
                                state,
                                _raw_boss_target(state),
                                prim_hand,
                                boss_blind=BlindInfo(
                                    name=_active_boss_key(state),
                                    key=_active_boss_key(state),
                                    chips_needed=int(_raw_boss_target(state)),
                                    boss=True,
                                    disabled=False,
                                    debuff={},
                                ),
                                n_samples=4,
                            )[0] < 0.55
                        )
                    )
                    or (sold_obj.key == "j_yorick" and ((_joker_raw_xmult(sold_obj) or 1.0) >= 1.50 or state.ante <= 5 or not state.has_joker("j_burglar")))
                    or (
                        sold_obj.key == "j_caino"
                        and (
                            (_joker_raw_xmult(sold_obj) or 1.0) >= 2.0
                            or state.ante <= 4
                            or state.has_joker("j_trading")
                            or any(c_ck.key in ("c_hanged_man", "c_immolate") for c_ck in state.consumables)
                        )
                    )
                    or (sold_obj.key == "j_perkeo" and (state.has_voucher("v_observatory") or any(c_pk.key == "c_cryptid" for c_pk in state.consumables)))
                    or (sold_obj.key == "j_smeared" and bool(owned_live_keys_kn & {"j_ancient", "j_bloodstone", "j_tribe"}))
                    or (sold_obj.key == "j_splash" and _splash_enables_xm_kn)
                    or (
                        sold_obj.key == "j_bloodstone"
                        and (
                            prim_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                            or bool(owned_live_keys_kn & {"j_oops", "j_smeared", "j_hanging_chad", "j_hack", "j_sock_and_buskin", "j_baseball"})
                        )
                    )
                    or (sold_obj.key == "j_oops" and bool(owned_live_keys_kn & {"j_bloodstone", "j_lucky_cat"}))
                    or (
                        sold_obj.edition == "polychrome"
                        and not (
                            sold_obj.key in _fodder_swap_ok
                            and (cand_role in ("xmult", "copier") or op1.cand_joker.key in _real_engine_cands_kn)
                        )
                    )
                    or (sold_obj.key in ("j_trio", "j_family", "j_order", "j_tribe") and _is_xmult_archetype_compatible(sold_obj.key, prim_hand, state=state))
                    or (sold_obj.key == "j_photograph" and bool(owned_live_keys_kn & _photo_partners_kn))
                    or (sold_obj.key == "j_hanging_chad" and bool(owned_live_keys_kn & _chad_partners_kn))
                    or (sold_obj.key == "j_acrobat" and state.ante >= 4 and not state.has_joker("j_burglar"))
                    or (sold_obj.key == "j_burnt" and state.ante <= 7 and prim_hand in ("High Card", "Pair") and not state.has_joker("j_burglar"))
                    or (
                        sold_obj.key == "j_constellation"
                        and (
                            (_joker_raw_xmult(sold_obj) or 1.0) >= 1.10
                            or state.ante <= 6
                            or any("Celestial" in str(b_kn.name or "") for b_kn in state.shop_boosters)
                            or any(sj_kn.set == "Planet" for sj_kn in state.shop_jokers)
                        )
                    )
                    or (sold_obj.key == "j_hologram" and ((_joker_raw_xmult(sold_obj) or 1.0) >= 1.20 or state.ante <= 6))
                    or (sold_obj.key == "j_steel_joker" and sum(1 for c_sk in state.full_deck if c_sk.is_steel) >= 1)
                    or (
                        sold_obj.key == "j_dusk"
                        and state.ante >= 5
                        and not state.has_joker("j_burglar")
                        and (sold_obj.edition in ("holo", "foil", "polychrome") or prim_hand != "High Card")
                    )
                    or _count_strong_xmult([sold_obj], prim_hand, state=state) >= 1
                )
            )
            if sold_is_core_xm and op1.cand_joker.key == "j_invisible":
                banned_op_ids.add(op1.op_id)
                continue
            is_expiring_food_cand = (
                op1.cand_joker.key in ("j_ice_cream", "j_popcorn", "j_turtle_bean", "j_gros_michel")
                and op1.cand_joker.edition != "polychrome"
            )
            has_non_core_filler_kn = any(
                j is not sold_obj
                and not j.debuff
                and not j.eternal
                and j.can_sell
                and j.edition != "negative"
                and (
                    JOKER_FUTURE_ROLES.get(j.key, (6.0, "util"))[1] not in ("xmult", "copier")
                    or not _is_xmult_archetype_compatible(j.key, prim_hand, state=state)
                )
                and j.key not in ("j_burglar", "j_mr_bones")
                and not (j.key == "j_oops" and bool(owned_live_keys_kn & {"j_bloodstone", "j_lucky_cat"}))
                for j in state.jokers
            )
            if sold_is_core_xm and is_expiring_food_cand and not (state.ante == 8 and nslot_kn == "Boss"):
                if has_non_core_filler_kn:
                    banned_op_ids.add(op1.op_id)
                    continue
                p_cur_fd_chk = _eval_blind_survival(
                    state,
                    _raw_boss_target(state) if nslot_kn == "Boss" else ntgt_kn,
                    prim_hand,
                    boss_blind=(
                        BlindInfo(name=_active_boss_key(state), key=_active_boss_key(state), chips_needed=int(_raw_boss_target(state)), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
                        if (nslot_kn == "Boss" and _active_boss_key(state))
                        else None
                    ),
                    n_samples=2,
                    is_ante8_final=False,
                )[0]
                if p_cur_fd_chk >= 0.55:
                    banned_op_ids.add(op1.op_id)
                    continue
            if (
                op1.cand_joker.key == "j_splash"
                and op1.cand_joker.edition != "polychrome"
                and not state.has_joker("j_flower_pot")
                and sold_obj is not None
                and not sold_obj.debuff
                and (
                    (JOKER_FUTURE_ROLES.get(sold_obj.key, (6.0, "util"))[1] == "mult" and (mult_pillar_cnt_kn <= 1 and prim_lv_kn <= 3 or state.ante >= 4))
                    or (state.ante >= 4 and sold_obj.key in ("j_square", "j_wee", "j_runner", "j_blue_joker", "j_stuntman", "j_bull", "j_misprint"))
                )
            ):
                # Never dump +Mult or scaled +Chips engines for 0-Mult Splash!
                banned_op_ids.add(op1.op_id)
                continue
            if (
                op1.cand_joker.key == "j_luchador"
                and nslot_kn != "Boss"
                and s1_chk is not None
                and sold_obj is not None
                and not sold_obj.debuff
            ):
                p_cur_lu = _eval_blind_survival(state, ntgt_kn, prim_hand, boss_blind=None, n_samples=2, is_ante8_final=False)[0]
                p_aft_lu = _eval_blind_survival(s1_chk, ntgt_kn, prim_hand, boss_blind=None, n_samples=2, is_ante8_final=False)[0]
                if p_aft_lu < 0.80 and p_aft_lu < p_cur_lu - 0.10:
                    # Never sacrifice Small/Big Blind survival to hold a 0-scoring Luchador for an upcoming Boss!
                    banned_op_ids.add(op1.op_id)
                    continue
            if (
                state.ante >= 5
                and op1.cand_joker.key == "j_trousers"
                and prim_hand != "Two Pair"
                and float((op1.cand_joker.ability or {}).get("mult", 0.0) or 0.0) <= 2.0
                and s1_chk is not None
                and sold_obj is not None
                and not sold_obj.debuff
                and sold_obj.key in ("j_ride_the_bus", "j_green_joker", "j_supernova", "j_red_card")
            ):
                p_cur_tr = _eval_blind_survival(state, ntgt_kn, prim_hand, boss_blind=None, n_samples=2, is_ante8_final=False)[0]
                p_aft_tr = _eval_blind_survival(s1_chk, ntgt_kn, prim_hand, boss_blind=None, n_samples=2, is_ante8_final=False)[0]
                if p_aft_tr < 0.80 and p_aft_tr < p_cur_tr - 0.08:
                    # Never dump a scaled +Mult engine in A5+ for a 0-Mult Spare Trousers in a non-Two-Pair build!
                    banned_op_ids.add(op1.op_id)
                    continue
            is_flat_cand = (
                cand_role not in ("xmult", "copier")
                and op1.cand_joker.edition != "polychrome"
                and op1.cand_joker.key not in ("j_luchador", "j_mr_bones")
            )
            protect_bones_swap = False
            if sold_obj is not None and not sold_obj.debuff and sold_obj.key == "j_mr_bones" and is_flat_cand:
                if p_next_wo_bones_chk is None:
                    bk_bn = _active_boss_key(state)
                    rt_bn = _raw_boss_target(state)
                    bb_bn = BlindInfo(name=bk_bn, key=bk_bn, chips_needed=int(rt_bn), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_bn else None
                    wo_bn = _clone_state_with_mods(state, [j for j in state.jokers if j is not sold_obj], money=state.money, vouchers=state.vouchers)
                    check_boss_bn = (
                        nslot_kn == "Boss"
                        or state.ante >= 6
                        or JOKER_FUTURE_ROLES.get(op1.cand_joker.key, (6.0, "util"))[0] <= 12.0
                    )
                    p_next_wo_bones_chk = _eval_blind_survival(
                        wo_bn, rt_bn if check_boss_bn else ntgt_kn, prim_hand,
                        boss_blind=(bb_bn if check_boss_bn else None), n_samples=2, is_ante8_final=(state.ante == 8 and check_boss_bn),
                    )[0]
                protect_bones_swap = p_next_wo_bones_chk < (0.90 if (state.ante >= 6 or JOKER_FUTURE_ROLES.get(op1.cand_joker.key, (6.0, "util"))[0] <= 12.0) else 0.85)
            protect_econ_swap = False
            if (
                sold_obj is not None
                and not sold_obj.debuff
                and 1 <= state.ante <= 4
                and state.stake >= 3
                and (sold_obj.key in _tier1_econ_keep or (state.ante <= 3 and sold_obj.key == "j_todo_list"))
                and is_flat_cand
            ):
                if p_next_swap_chk is None:
                    bk_ec = _active_boss_key(state)
                    rt_ec = _raw_boss_target(state)
                    bb_ec = BlindInfo(name=bk_ec, key=bk_ec, chips_needed=int(rt_ec), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_ec else None
                    p_next_swap_chk = _eval_blind_survival(
                        state, rt_ec if nslot_kn == "Boss" else ntgt_kn, prim_hand,
                        boss_blind=(bb_ec if nslot_kn == "Boss" else None), n_samples=2, is_ante8_final=False,
                    )[0]
                protect_econ_swap = p_next_swap_chk >= 0.82
            sold_is_scaled_engine = False
            if sold_obj is not None and not sold_obj.debuff and state.ante <= 6:
                ab_se = sold_obj.ability if isinstance(sold_obj.ability, dict) else {}
                ex_se = ab_se.get("extra") if isinstance(ab_se.get("extra"), dict) else {}
                se_m = float(ab_se.get("mult", 0.0) or 0.0)
                se_c = float(ex_se.get("chips", ab_se.get("chips", 0.0)) or 0.0)
                if (
                    (sold_obj.key in ("j_green_joker", "j_ride_the_bus", "j_trousers") and se_m >= 8.0)
                    or (sold_obj.key == "j_square" and se_c >= 32.0)
                    or (sold_obj.key == "j_wee" and se_c >= 48.0)
                    or (sold_obj.key == "j_runner" and se_c >= 45.0)
                    or (sold_obj.key == "j_supernova" and prim_hand in state.hands and state.hands[prim_hand].played >= 12)
                ):
                    sold_is_scaled_engine = True
            if sold_is_core_xm and is_flat_cand and not (state.ante == 8 and nslot_kn == "Boss"):
                # Never dump a core xMult/copier/PhotoChad (e.g. Ancient, Card Sharp, PhotoChad, Duo) for a flat common!
                min_edge = 0.50
            elif protect_bones_swap:
                min_edge = 0.42
            elif protect_econ_swap:
                min_edge = 0.40 if (p_next_swap_chk is not None and p_next_swap_chk >= 0.88) else 0.24
            elif sold_is_scaled_engine and is_flat_cand and op1.cand_joker.key not in ("j_green_joker", "j_ride_the_bus", "j_trousers", "j_supernova", "j_bull", "j_bootstraps", "j_wee", "j_square", "j_stuntman"):
                # Never churn a scaled permanent engine (Green Joker / Square / Trousers / Supernova) into an unscaled flat common (Scary Face/Even Steven/Banner)!
                min_edge = 0.35
            elif lateral_churn:
                if state.stake >= 3 and 2 <= state.ante <= 5:
                    if p_next_swap_chk is None:
                        bk_lc = _active_boss_key(state)
                        rt_lc = _raw_boss_target(state)
                        bb_lc = BlindInfo(name=bk_lc, key=bk_lc, chips_needed=int(rt_lc), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_lc else None
                        p_next_swap_chk = _eval_blind_survival(
                            state, rt_lc if nslot_kn == "Boss" else ntgt_kn, prim_hand,
                            boss_blind=(bb_lc if nslot_kn == "Boss" else None), n_samples=2, is_ante8_final=False,
                        )[0]
                    post_lc_cash = int(state.money) + (int(sold_obj.sell_cost) if sold_obj is not None else 0) - (int(op1.item.cost) if op1.item is not None else 0)
                    if nslot_kn != "Boss" and _active_boss_key(state) == "bl_flint" and mult_pillar_cnt_kn == 0 and op1.cand_joker is not None and (op1.cand_joker.key in _MULT_KEYS or op1.cand_joker.edition == "holo"):
                        min_edge = 0.035
                    elif p_next_swap_chk >= 0.85:
                        # Protect $25 compounding interest and eliminate wasteful A2-A5 flat-common churn when already >=85% safe!
                        min_edge = 0.35 if post_lc_cash < min(25, p_floor_pk) else 0.22
                    else:
                        min_edge = 0.10
                else:
                    if nslot_kn == "Boss" or state.ante >= 7:
                        if p_next_swap_chk is None:
                            bk_lc6 = _active_boss_key(state)
                            rt_lc6 = _raw_boss_target(state)
                            bb_lc6 = BlindInfo(name=bk_lc6, key=bk_lc6, chips_needed=int(rt_lc6), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_lc6 else None
                            p_next_swap_chk = _eval_blind_survival(
                                state, rt_lc6 if nslot_kn == "Boss" else ntgt_kn, prim_hand,
                                boss_blind=(bb_lc6 if nslot_kn == "Boss" else None), n_samples=2, is_ante8_final=(state.ante == 8 and nslot_kn == "Boss"),
                            )[0]
                        min_edge = 0.012 if p_next_swap_chk < 0.78 else 0.055
                    else:
                        min_edge = 0.055
            else:
                min_edge = 0.002
            if state.ante == 8 and nslot_kn == "Boss" and op1.cand_joker.key not in ("j_luchador", "j_mr_bones", "j_chicot"):
                if a8_overkill_lock is None:
                    bk_ok = _active_boss_key(state)
                    rt_ok = _raw_boss_target(state)
                    bb_ok = BlindInfo(name=bk_ok, key=bk_ok, chips_needed=int(rt_ok), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_ok else None
                    p_ok, mean_ok, _ = _eval_blind_survival(state, rt_ok, prim_hand, boss_blind=bb_ok, n_samples=ns, is_ante8_final=True)
                    if bk_ok == "bl_final_heart":
                        distinct_xm_ok = len({
                            j.key for j in state.jokers
                            if not j.debuff and not j.hidden
                            and (JOKER_FUTURE_ROLES.get(j.key, (0.0, "util"))[1] in ("xmult", "copier") or j.edition == "polychrome")
                            and (_is_active_xmult_joker(j, state) or j.edition == "polychrome")
                        })
                        a8_overkill_lock = (p_ok >= 0.98 and distinct_xm_ok >= 3 and mean_ok >= rt_ok * 3.20)
                    else:
                        a8_overkill_lock = (p_ok >= 0.96 and mean_ok >= rt_ok * 1.60)
                if a8_overkill_lock:
                    min_edge = max(min_edge, 0.08)
        else:
            min_edge = 0.002
        op_min_edge_map[op1.op_id] = min_edge
        if not op1.require_second_step and u1 > best_u + min_edge:
            best_u = u1
            best_first_dec = op1.decision

    # Deduplicate top_pool by shelf_token and prevent guarded swaps from crowding out vouchers/planets!
    top_pool: List[Tuple[float, _ShelfOp, GameState]] = []
    seen_ids: set[str] = set()
    seen_tokens: set[str] = set()
    for entry in evaluated_single:
        op_e = entry[1]
        if op_e.op_id in banned_op_ids:
            continue
        if op_min_edge_map.get(op_e.op_id, 0.002) >= 0.20:
            continue
        if op_e.shelf_token in seen_tokens:
            continue
        top_pool.append(entry)
        seen_ids.add(op_e.op_id)
        seen_tokens.add(op_e.shelf_token)
        if len(top_pool) >= 8:
            break
    for entry in evaluated_single:
        op_e = entry[1]
        if op_e.op_id in banned_op_ids or op_e.op_id in seen_ids:
            continue
        is_unlock_e = op_e.kind in ("hermit", "temp", "fool", "sell_invis", "sell_fodder", "voucher", "planet") or "v_antimatter" in op_e.op_id
        if is_unlock_e:
            top_pool.append(entry)
            seen_ids.add(op_e.op_id)

    if out_meta is not None:
        out_meta["banned_op_ids"] = banned_op_ids
        out_meta["reserve_dc_10"] = reserve_dc_10
        out_meta["dc_rt"] = dc_rt
        out_meta["dc_bb"] = dc_bb

    second_candidates = [x[1] for x in top_pool if x[1].op_id not in banned_op_ids]
    for u1, op1, s1 in top_pool:
        if op1.op_id in banned_op_ids:
            continue
        is_unlocker = op1.kind in ("hermit", "temp", "fool", "sell_invis", "sell_fodder") or "v_antimatter" in op1.op_id
        cand_op2_list = ops if is_unlocker else second_candidates
        edge1 = op_min_edge_map.get(op1.op_id, 0.002)
        for op2 in cand_op2_list:
            if op2.op_id in banned_op_ids or op1.op_id == op2.op_id or op1.shelf_token == op2.shelf_token:
                continue
            if (op1.sold_joker_sort_id and op1.sold_joker_sort_id == op2.sold_joker_sort_id) or (
                op1.sold_joker_idx and op1.sold_joker_idx == op2.sold_joker_idx
            ):
                continue
            if op1.require_second_step and op2.kind == "sell_fodder":
                continue
            if op1.kind == "sell_fodder" and op1.require_second_step:
                if op2.apply_fn(state) is not None:
                    continue
                if op2.kind == "voucher":
                    if op2.item is None or op2.item.key not in ("v_antimatter", "v_directors_cut", "v_retcon", "v_grabber", "v_nacho_tong", "v_telescope", "v_clearance_sale", "v_overstock_norm"):
                        continue
                elif op2.kind in ("buy_joker", "swap_joker") and op2.cand_joker is not None:
                    c2_role = JOKER_FUTURE_ROLES.get(op2.cand_joker.key, (6.0, "util"))[1]
                    c2_hi = (
                        c2_role in ("xmult", "copier")
                        or op2.cand_joker.edition == "polychrome"
                        or op2.cand_joker.key in ("j_luchador", "j_mr_bones", "j_chicot")
                        or (state.ante <= 5 and op2.cand_joker.key in ("j_ride_the_bus", "j_green_joker", "j_supernova", "j_trousers", "j_burglar", "j_stuntman"))
                        or (op2.cand_joker.key == "j_sock_and_buskin" and bool(owned_live_keys_kn & {"j_photograph", "j_triboulet", "j_smiley", "j_scary_face"}))
                        or (op2.cand_joker.key == "j_hanging_chad" and bool(owned_live_keys_kn & _chad_partners_kn))
                    )
                    if not c2_hi:
                        continue
                else:
                    continue
            s12 = _apply_op_after_op1(op1, op2, s1)
            if s12 is None:
                continue
            if (
                state.ante >= 3
                and (
                    (op1.kind == "swap_joker" and op2.kind == "swap_joker")
                    or (op1.kind == "sell_fodder" and op2.kind in ("buy_joker", "swap_joker"))
                )
                and not (op1.item is not None and op1.item.key in ("j_luchador", "j_mr_bones", "j_chicot"))
                and not (op2.item is not None and op2.item.key in ("j_luchador", "j_mr_bones", "j_chicot"))
            ):
                bk_12 = _active_boss_key(state)
                rt_12 = _raw_boss_target(state)
                bb_12 = BlindInfo(name=bk_12, key=bk_12, chips_needed=int(rt_12), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_12 else None
                tgt_12 = rt_12 if nslot_kn == "Boss" else ntgt_kn
                ns_12_chk = max(4, ns) if op1.kind == "sell_fodder" else 2
                p_s12_imm, m_s12_imm, q25_s12_imm = _eval_blind_survival(
                    s12, tgt_12, prim_hand, boss_blind=(bb_12 if nslot_kn == "Boss" else None),
                    n_samples=ns_12_chk, is_ante8_final=(state.ante == 8 and nslot_kn == "Boss"),
                )
                if p_s12_imm < 0.72:
                    p_cur_12, m_cur_12, q25_cur_12 = _eval_blind_survival(
                        state, tgt_12, prim_hand, boss_blind=(bb_12 if nslot_kn == "Boss" else None),
                        n_samples=ns_12_chk, is_ante8_final=(state.ante == 8 and nslot_kn == "Boss"),
                    )
                    if (
                        p_s12_imm < p_cur_12 - (0.12 if op1.kind == "sell_fodder" else 0.15)
                        or (
                            op1.kind == "sell_fodder"
                            and (
                                (p_s12_imm < 0.65 and m_s12_imm < m_cur_12 * 0.92)
                                or (
                                    p_cur_12 < 0.55
                                    and p_s12_imm < p_cur_12 + 0.15
                                    and not (m_s12_imm >= m_cur_12 * 1.18 and q25_s12_imm >= q25_cur_12 * 1.05)
                                )
                            )
                        )
                    ):
                        continue
            if (
                reserve_dc_10
                and (int(s12.money) - int(s12.bankrupt_at)) < 10
                and op2.kind not in ("hermit", "temp", "fool", "sell_fodder", "sell_invis")
                and not (op1.item is not None and op1.item.key in ("j_luchador", "j_mr_bones", "j_chicot"))
                and not (op2.item is not None and op2.item.key in ("j_luchador", "j_mr_bones", "j_chicot"))
            ):
                p_s12_dc = _eval_blind_survival(s12, dc_rt, prim_hand, boss_blind=dc_bb, n_samples=4, is_ante8_final=(state.ante == 8))[0]
                if p_s12_dc < 0.82:
                    continue
            u12 = evaluate_state_utility(s12, n_samples=ns)
            if op1.kind == "wheel" or op2.kind == "wheel":
                u12 += 0.035 * min(2.0, float(state.probabilities_normal or 1.0))
            if op1.kind == "voucher" and op1.item is not None and op1.item.key in ("v_hieroglyph", "v_petroglyph"):
                u12 -= hiero_pen_val if op1.item.key == "v_hieroglyph" else 0.22
            if op2.kind == "voucher" and op2.item is not None and op2.item.key in ("v_hieroglyph", "v_petroglyph"):
                u12 -= hiero_pen_val if op2.item.key == "v_hieroglyph" else 0.22
            edge2 = op_min_edge_map.get(op2.op_id, 0.002)
            req_edge_12 = max(0.004, edge1, edge2)
            if edge1 >= 0.02:
                # Never let a guarded or lateral swap (e.g. Ancient->Popcorn or Green Joker->Cloud 9) piggyback on a good voucher/pack/planet/tarot!
                u2_solo = op_solo_u_map.get(op2.op_id, u_stay)
                if u12 <= u2_solo + edge1:
                    continue
            if u12 > best_u + req_edge_12:
                best_u = u12
                best_first_dec = op1.decision
        is_scaler_pack_pair = (
            op1.kind in ("buy_joker", "swap_joker")
            and op1.cand_joker is not None
            and op1.cand_joker.key in ("j_constellation", "j_hologram", "j_vampire")
        )
        if op1.kind in ("hermit", "temp", "sell_fodder") or is_scaler_pack_pair:
            avail_s1 = int(s1.money) - int(s1.bankrupt_at)
            for b_u in state.shop_boosters:
                b_name_u = str(b_u.name or "")
                scaler_matches_b = is_scaler_pack_pair and op1.cand_joker is not None and (
                    (op1.cand_joker.key == "j_constellation" and "Celestial" in b_name_u)
                    or (op1.cand_joker.key == "j_hologram" and "Standard" in b_name_u)
                    or (op1.cand_joker.key == "j_vampire" and ("Arcana" in b_name_u or "Standard" in b_name_u))
                )
                if (int(b_u.cost) > avail_cash or scaler_matches_b) and 0 < int(b_u.cost) <= avail_s1:
                    if reserve_dc_10 and (avail_s1 - int(b_u.cost)) < 10:
                        continue
                    paid_b12 = _clone_state_with_mods(s1, s1.jokers, money=int(s1.money) - int(b_u.cost), vouchers=s1.vouchers)
                    u_paid_b12 = evaluate_state_utility(paid_b12, n_samples=ns)
                    u_pack_12 = _apply_booster_expected_utility(s1, b_u, prim_hand, u_paid_b12, ns=ns, weak_victim=weak_victim)
                    req_pk_12 = 0.015 if op1.require_second_step else (max(0.004, edge1) if scaler_matches_b else 0.008)
                    if u_pack_12 > best_u + req_pk_12:
                        best_u = u_pack_12
                        best_first_dec = op1.decision
            if op1.kind == "sell_fodder" and not op1.require_second_step and avail_cash < int(state.reroll_cost) + 4 and avail_s1 >= int(state.reroll_cost) + 4:
                u_rr12, dec_rr12 = _evaluate_voi_reroll(s1, u1, prim_hand, 1, ns=ns, weak_victim=weak_victim)
                if dec_rr12 is not None and u_rr12 > best_u + 0.012:
                    best_u = u_rr12
                    best_first_dec = op1.decision

    if (
        best_first_dec is not None
        and best_first_dec.action == "sell_joker"
        and best_first_dec.buy_after_sell_key in ("j_mr_bones", "j_luchador")
        and best_booster_cand is not None
    ):
        u_pk_c, b_c, dec_b_c = best_booster_cand
        bname_c = str(b_c.name or "")
        # Never delay a life-saving Mr. Bones / Luchador for a Spectral Pack (Ectoplasm can block sell-funding!)
        # and always keep full sticker price available so we cannot strand ourselves $1 short!
        if any(k in bname_c for k in ("Celestial", "Arcana", "Buffoon")):
            bail_it = next((it for it in state.shop_jokers if it.key == best_first_dec.buy_after_sell_key), None)
            if bail_it is not None:
                if avail_cash >= int(b_c.cost) + int(bail_it.cost) and u_pk_c >= u_stay - 0.025:
                    return max(best_u, u_pk_c), dec_b_c

    return best_u, best_first_dec


def _pick_voi_swappable_victim(
    state: GameState,
    ranked_victims: Sequence[JokerCard],
    prim_hand: str,
) -> Optional[JokerCard]:
    """Pick the weakest ACTUALLY swappable victim for VOI reroll estimation (never pretend to sell protected Perkeo/Legendaries/Copiers/live xMults!)."""
    if not ranked_victims:
        return None
    if state.ante == 8 and _next_blind_target(state)[0] == "Boss":
        return ranked_victims[0]
    owned_keys = {j.key for j in state.jokers if not j.debuff and not j.hidden}
    bk_vp = _active_boss_key(state)
    is_pre_boss_vp = _next_blind_target(state)[0] == "Boss"
    plant_debuffs_face_vp = (
        is_pre_boss_vp
        and bk_vp == "bl_plant"
        and not state.has_joker("j_chicot")
        and not ((state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon")) and (int(state.money) - int(state.bankrupt_at)) >= 10)
    )
    _voi_s_econ = {"j_mail", "j_rocket", "j_golden", "j_cloud_9", "j_to_the_moon", "j_trading", "j_reserved_parking"}
    cur_mult_j_vp = sum(
        1 for jm_v in state.jokers
        if not jm_v.debuff and not jm_v.hidden and (jm_v.key in _MULT_KEYS or jm_v.edition == "holo")
    )
    prim_pl_vp = int(state.hands[prim_hand].played) if prim_hand in state.hands else 0
    for vj in ranked_victims:
        if vj.edition == "negative":
            continue
        if vj.debuff:
            return vj
        if "j_swashbuckler" in owned_keys and vj.key in ("j_egg", "j_gift") and int(vj.sell_cost) >= 10:
            continue
        if plant_debuffs_face_vp and vj.key in ("j_shoot_the_moon", "j_baron", "j_smiley", "j_scary_face", "j_photograph", "j_sock_and_buskin"):
            return vj
        if cur_mult_j_vp <= 1 and (
            (
                vj.key in ("j_green_joker", "j_ride_the_bus", "j_trousers", "j_red_card", "j_flash")
                and float((vj.ability or {}).get("mult", 0.0) or 0.0) >= 18.0
            )
            or (vj.key == "j_supernova" and prim_pl_vp >= 18)
        ):
            continue
        if vj.key in ("j_triboulet", "j_chicot", "j_blueprint", "j_brainstorm", "j_burglar"):
            continue
        if vj.key == "j_yorick" and ((_joker_raw_xmult(vj) or 1.0) >= 1.50 or state.ante <= 5 or not state.has_joker("j_burglar")):
            continue
        if vj.key == "j_caino" and (
            (_joker_raw_xmult(vj) or 1.0) >= 2.0
            or state.ante <= 4
            or state.has_joker("j_trading")
            or any(c_cv.key in ("c_hanged_man", "c_immolate") for c_cv in state.consumables)
        ):
            continue
        if vj.key == "j_perkeo" and (state.has_voucher("v_observatory") or any(c_pv.key == "c_cryptid" for c_pv in state.consumables)):
            continue
        if vj.key == "j_smeared" and bool(owned_keys & {"j_ancient", "j_bloodstone", "j_tribe"}):
            continue
        if vj.key == "j_splash" and ("j_flower_pot" in owned_keys or ("j_seeing_double" in owned_keys and prim_hand in ("High Card", "Pair") and "j_smeared" not in owned_keys)):
            continue
        if vj.key == "j_bloodstone" and not (is_pre_boss_vp and bk_vp == "bl_head") and (
            prim_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
            or bool(owned_keys & {"j_oops", "j_smeared", "j_hanging_chad", "j_hack", "j_sock_and_buskin", "j_baseball"})
        ):
            continue
        if vj.key in ("j_blackboard", "j_card_sharp", "j_cavendish", "j_campfire", "j_baseball"):
            continue
        if vj.key == "j_acrobat" and not state.has_joker("j_burglar"):
            continue
        if vj.key == "j_stencil" and ((_joker_raw_xmult(vj) or 1.0) >= 2.0 or (int(state.joker_slots) - len(state.jokers) + 1) >= 2):
            continue
        if vj.key == "j_burnt" and state.ante <= 7 and prim_hand in ("High Card", "Pair") and not state.has_joker("j_burglar"):
            continue
        if vj.key in ("j_trio", "j_family", "j_order", "j_tribe", "j_ancient") and _is_xmult_archetype_compatible(vj.key, prim_hand, state=state):
            continue
        if vj.key == "j_photograph" and not plant_debuffs_face_vp:
            prim_bm_vp = float(state.hands[prim_hand].mult) if prim_hand in state.hands else 2.0
            if bool(owned_keys & {"j_hanging_chad", "j_sock_and_buskin"}) or (
                bool(owned_keys & {"j_blueprint", "j_brainstorm"}) and prim_bm_vp >= 8.0
            ):
                continue
        if vj.key == "j_hanging_chad" and (
            state.ante <= 5
            or bool(owned_keys & {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"})
            or (state.ante <= 7 and (any(c_jv.key == "c_justice" for c_jv in state.consumables) or any(not c_gv.debuff and c_gv.is_glass for c_gv in state.full_deck)))
        ):
            continue
        if vj.key in ("j_constellation", "j_hologram", "j_vampire", "j_ramen", "j_duo", "j_seeing_double", "j_drivers_license", "j_steel_joker", "j_glass", "j_dusk"):
            if vj.key == "j_glass" and state.ante >= 5 and (_joker_raw_xmult(vj) or 1.0) <= 1.05:
                return vj
            if vj.key == "j_seeing_double" and prim_hand in ("High Card", "Pair") and "j_smeared" not in owned_keys and "j_splash" not in owned_keys:
                return vj
            if vj.key == "j_steel_joker" and sum(1 for c_sv in state.full_deck if c_sv.is_steel) >= 1:
                continue
            if vj.key == "j_dusk" and state.ante >= 5 and not state.has_joker("j_burglar") and (vj.edition in ("holo", "foil", "polychrome") or prim_hand != "High Card"):
                continue
            if (
                _is_active_xmult_joker(vj, state=state)
                or (vj.key in ("j_constellation", "j_hologram") and (state.ante <= 6 or (_joker_raw_xmult(vj) or 1.0) >= 1.10))
            ):
                continue
        if state.ante <= 4 and vj.key in _voi_s_econ and not (vj.key in ("j_mail", "j_trading") and "j_burglar" in owned_keys):
            continue
        return vj
    if 4 <= state.ante <= 7 and is_pre_boss_vp and bk_vp:
        rt_vp = _raw_boss_target(state)
        bb_vp = BlindInfo(name=bk_vp, key=bk_vp, chips_needed=int(rt_vp), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
        p_boss_vp = _eval_blind_survival(state, rt_vp, prim_hand, boss_blind=bb_vp, n_samples=2, is_ante8_final=False)[0]
        if p_boss_vp < 0.65:
            non_egg_sw = [
                v_fb for v_fb in ranked_victims
                if v_fb.edition != "negative"
                and not ("j_swashbuckler" in owned_keys and v_fb.key in ("j_egg", "j_gift") and int(v_fb.sell_cost) >= 10)
            ]
            return non_egg_sw[0] if non_egg_sw else ranked_victims[0]
    return None


def _evaluate_voi_reroll(
    state: GameState,
    u_stay: float,
    prim_hand: str,
    shop_actions_taken: int,
    ns: int,
    weak_victim: Optional[JokerCard] = None,
) -> Tuple[float, Optional[ShopDecision]]:
    """Return `(expected_reroll_utility, reroll_decision)` on uniform `ns` (exact CRN cancellation)."""
    dev_rounds, _ = _remaining_horizon(state)
    max_actions = 30 if dev_rounds == 0 else 18
    if shop_actions_taken >= max_actions:
        return u_stay, None

    _surv_cache: Dict[Tuple[float, str, bool], Tuple[int, Tuple[float, float, float]]] = {}

    def _eval_surv_cached(
        tgt: float,
        bb: Optional[BlindInfo] = None,
        n_s: int = 2,
        is_a8: bool = False,
    ) -> Tuple[float, float, float]:
        bk_c = bb.key if (bb is not None and not bb.disabled) else ""
        ck = (float(tgt), bk_c, bool(is_a8))
        cached = _surv_cache.get(ck)
        if cached is not None and cached[0] >= n_s:
            return cached[1]
        res = _eval_blind_survival(
            state, tgt, prim_hand, boss_blind=bb, n_samples=n_s, is_ante8_final=is_a8
        )
        _surv_cache[ck] = (int(n_s), res)
        return res

    avail_cash = int(state.money) - int(state.bankrupt_at)
    rcost = 0 if state.free_rerolls > 0 else int(state.reroll_cost)
    can_buy_any = (
        len(state.jokers) < state.joker_slots
        or weak_victim is not None
        or len(state.consumables) < state.consumable_slots
        or state.has_joker("j_constellation")
        or state.has_joker("j_campfire")
    )
    if rcost == 0 and not can_buy_any and not state.has_joker("j_flash"):
        return u_stay, None

    if rcost > avail_cash:
        return u_stay, None

    disc_mult = 0.50 if state.has_voucher("v_liquidation") else (0.75 if state.has_voucher("v_clearance_sale") else 1.0)
    p_cons = 0 if state.has_joker("j_astronomer") else max(1, int(3 * disc_mult))
    p_comm = max(1, int(4 * disc_mult))
    p_unc = max(1, int(6 * disc_mult))

    post_avail = avail_cash - rcost
    victim_refund = (
        int(weak_victim.sell_cost)
        if (len(state.jokers) >= state.joker_slots and weak_victim is not None)
        else 0
    )
    joker_post_avail = post_avail + victim_refund
    if rcost > 0 and dev_rounds > 0 and post_avail <= 0 and victim_refund < p_comm:
        return u_stay, None
    if joker_post_avail < min(p_cons if p_cons > 0 else 1, p_comm):
        if rcost == 0:
            return u_stay + 0.004, ShopDecision(action="reroll", reason="free reroll")
        return u_stay, None
    if (
        rcost > 0
        and dev_rounds > 0
        and not state.has_joker("j_constellation")
        and not (state.has_joker("j_campfire") and _next_blind_target(state)[0] == "Boss")
        and joker_post_avail < (p_comm + 1)
    ):
        ns_af, nt_af = _next_blind_target(state)
        bk_af = _active_boss_key(state)
        rt_af = _raw_boss_target(state)
        bb_af = BlindInfo(name=bk_af, key=bk_af, chips_needed=int(rt_af), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_af else None
        p_imm_af = _eval_surv_cached(
            rt_af if ns_af == "Boss" else nt_af,
            bb=(bb_af if ns_af == "Boss" else None), n_s=2, is_a8=False
        )[0]
        if p_imm_af >= (0.50 if state.ante <= 3 else 0.35):
            # Never burn $5+ on a paid reroll that leaves <$5 unable to even buy a rolled $5 Joker!
            return u_stay, None

    s_cash_paid = _clone_state_with_mods(state, state.jokers, money=int(state.money) - rcost, vouchers=state.vouchers)
    u_cash_paid = evaluate_state_utility(s_cash_paid, n_samples=ns)
    cost_of_reroll = max(0.0, u_stay - u_cash_paid)
    cost_discounted_rr = False
    if state.has_joker("j_flash"):
        paid_jokers = [copy.copy(j) for j in state.jokers]
        for j in paid_jokers:
            if not j.debuff and j.key == "j_flash":
                j.ability = copy.deepcopy(j.ability)
                j.ability["mult"] = float(j.ability.get("mult", 0.0) or 0.0) + 2.0
        s_paid = _clone_state_with_mods(state, paid_jokers, money=int(state.money) - rcost, vouchers=state.vouchers)
        u_paid = evaluate_state_utility(s_paid, n_samples=ns)
        flash_gain = max(0.0, u_paid - u_cash_paid)
        if rcost > 0 and int(s_paid.money) < _principal_floor(state):
            flash_gain *= 0.35
    else:
        s_paid = s_cash_paid
        u_paid = u_cash_paid
        flash_gain = 0.0

    shop_slots = 4 if state.has_voucher("v_overstock_plus") else (3 if state.has_voucher("v_overstock_norm") else 2)
    slot_scale = shop_slots / 2.0

    exp_gain = flash_gain
    has_planet_merch = state.has_voucher("v_planet_merchant") or state.has_voucher("v_planet_tycoon")
    is_ox_pre_boss_rr = (_next_blind_target(state)[0] == "Boss" and _active_boss_key(state) == "bl_ox" and not state.has_joker("j_chicot"))
    has_cash_sc_rr = (state.has_joker("j_bootstraps") or state.has_joker("j_bull")) and not is_ox_pre_boss_rr
    xm_pillars_now = _count_pillars(state.jokers, prim_hand, state.ante, state=state)["xmult"]
    strong_xm_now = _count_strong_xmult(state.jokers, prim_hand, state=state)
    stage3_xm_now = strong_xm_now
    cash_sc_safe_term = False
    p_term_rr = 1.0
    mean_term_rr = 0.0
    rt_term_rr = 1.0
    if dev_rounds == 0:
        bk_rr = _active_boss_key(state)
        rt_rr = _raw_boss_target(state)
        rt_term_rr = rt_rr
        bb_rr = BlindInfo(name=bk_rr, key=bk_rr, chips_needed=int(rt_rr), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_rr else None
        p_term_rr, mean_term_rr, _ = _eval_surv_cached(rt_rr, bb=bb_rr, n_s=ns, is_a8=True)
        has_copier_cash_sc = has_cash_sc_rr and (state.has_joker("j_brainstorm") or state.has_joker("j_blueprint"))
        if has_cash_sc_rr and rcost >= 8 and (
            stage3_xm_now >= 1
            or p_term_rr >= 0.90
            or (has_copier_cash_sc and int(state.money) >= 150 and p_term_rr >= 0.25)
        ):
            cash_sc_safe_term = (
                p_term_rr >= 0.90
                or (p_term_rr >= 0.85 and mean_term_rr >= rt_rr * 1.40)
                or (has_copier_cash_sc and int(state.money) >= 150)
            )
            if cash_sc_safe_term:
                return u_stay, None
    if post_avail >= p_cons:
        has_constell = state.has_joker("j_constellation")
        locked_non_constell = (
            dev_rounds > 0
            and len(s_paid.jokers) >= s_paid.joker_slots
            and weak_victim is None
            and len(s_paid.consumables) >= s_paid.consumable_slots
            and not has_constell
            and not state.has_joker("j_astronomer")
        )
        if not locked_non_constell:
            j_pl = [copy.copy(j) for j in s_paid.jokers]
            for j in j_pl:
                if not j.debuff and j.key == "j_constellation":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10
            st_pl = _clone_state_with_mods(
                s_paid, j_pl, money=int(s_paid.money) - p_cons, vouchers=s_paid.vouchers, hand_lv_deltas={prim_hand: 1}
            )
            # Balatro shop weights: 20 Joker : 4 Tarot : 4 Planet -> 14.3% Planet/slot * 1/9 exact hand = ~3.2% per 2 slots
            pl_mult_w = 0.11 if state.has_voucher("v_planet_tycoon") else (0.068 if state.has_voucher("v_planet_merchant") else 0.032)
            prim_pl_prob = min(0.22, pl_mult_w * slot_scale)
            exp_gain += prim_pl_prob * max(0.0, evaluate_state_utility(st_pl, n_samples=ns) - u_paid)
            if has_constell:
                st_off_pl = _clone_state_with_mods(s_paid, j_pl, money=int(s_paid.money) - p_cons, vouchers=s_paid.vouchers)
                off_pl_prob = min(0.45, (0.38 if has_planet_merch else 0.22) * slot_scale)
                exp_gain += off_pl_prob * max(0.0, evaluate_state_utility(st_off_pl, n_samples=ns) - u_paid)

            if (
                len(s_paid.consumables) < s_paid.consumable_slots
                and state.has_joker("j_campfire")
                and (
                    _next_blind_target(state)[0] == "Boss"
                    or int(s_paid.money) >= 16
                    or _eval_surv_cached(_next_blind_target(state)[1], n_s=2)[0] < 0.88
                )
            ):
                cf_rr_skip_reset = False
                cf_rate_scale = 1.0
                if state.ante < 8 and _next_blind_target(state)[0] == "Boss":
                    bk_cf = _active_boss_key(state)
                    rt_cf = _raw_boss_target(state)
                    bb_cf = BlindInfo(name=bk_cf, key=bk_cf, chips_needed=int(rt_cf), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_cf else None
                    p_cf_b, _, q25_cf_b = _eval_surv_cached(rt_cf, bb=bb_cf, n_s=2)
                    cf_rr_skip_reset = (p_cf_b >= 0.92 and q25_cf_b >= rt_cf * 1.10)
                elif state.ante < 8 and _next_blind_target(state)[0] != "Boss":
                    p_cf_nb = _eval_surv_cached(_next_blind_target(state)[1], n_s=2)[0]
                    if p_cf_nb >= (0.78 if has_cash_sc_rr else 0.88):
                        if has_cash_sc_rr and int(s_paid.money) < 48:
                            cf_rr_skip_reset = True
                        else:
                            cf_rate_scale = 0.25
                if not cf_rr_skip_reset:
                    j_cf_r = [copy.copy(j) for j in s_paid.jokers]
                    for j in j_cf_r:
                        if not j.debuff and j.key == "j_campfire":
                            j.ability = copy.deepcopy(j.ability)
                            j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25
                    net_cf_c = max(1, int(3 * disc_mult)) - max(1, int(3 * disc_mult) // 2)
                    st_cf_r = _clone_state_with_mods(
                        s_paid, j_cf_r, money=int(s_paid.money) - net_cf_c, vouchers=s_paid.vouchers
                    )
                    has_cons_merch = has_planet_merch or state.has_voucher("v_tarot_merchant") or state.has_voucher("v_tarot_tycoon")
                    cf_rate = (0.68 if has_cons_merch else 0.49) * cf_rate_scale
                    exp_gain += min(0.88, cf_rate * slot_scale) * max(0.0, evaluate_state_utility(st_cf_r, n_samples=ns) - u_paid)
                    p_floor_cf_rr = _principal_floor(state)
                    min_cf_x = min(
                        (max(1.0, (_joker_raw_xmult(j) or 1.0)) for j in state.jokers if not j.debuff and j.key == "j_campfire"),
                        default=2.0,
                    )
                    if (
                        state.ante >= 5
                        and cf_rate_scale >= 0.99
                        and min_cf_x < (1.50 if state.ante == 5 else 1.75)
                        and rcost <= 8
                        and int(s_paid.money) >= min(14, p_floor_cf_rr)
                        and not has_cash_sc_rr
                    ):
                        # Uncharged Campfire (<1.5x A5 / <1.75x A6-A8) with $14+ left: actively charge before fighting (without burning Bootstraps/Bull mult!)
                        cost_of_reroll *= 0.65
                        cost_discounted_rr = True
                elif state.ante < 8 and _next_blind_target(state)[0] == "Boss" and int(s_paid.money) < 14:
                    # Campfire resets to 1.0x after the Boss: preserve >=$14 to recharge it in the next Ante's Small Blind shop!
                    cost_of_reroll += 0.15

        if len(s_paid.consumables) < s_paid.consumable_slots:
            cc_just = ConsumableCard(index=len(s_paid.consumables) + 1, key="c_justice", set="Tarot", name="__probe__", sell_cost=1)
            st_tr = _clone_state_with_mods(
                s_paid, s_paid.jokers, money=int(s_paid.money) - max(1, int(3 * disc_mult)), vouchers=s_paid.vouchers, consumables=list(s_paid.consumables) + [cc_just]
            )
            tr_rate = (0.14 if p_term_rr < 0.92 else 0.09) if dev_rounds == 0 else 0.065
            exp_gain += min(0.24, tr_rate * slot_scale) * max(0.0, evaluate_state_utility(st_tr, n_samples=ns) - u_paid)

        cb_hermit = min(20, max(0, int(s_paid.money) - p_cons))
        cb_temp = min(50, sum(j.sell_cost for j in s_paid.jokers))
        cb_best = max(cb_hermit, cb_temp)
        if cb_best >= 12 and dev_rounds >= 1:
            st_cb = _clone_state_with_mods(
                s_paid, s_paid.jokers, money=int(s_paid.money) - p_cons + cb_best, vouchers=s_paid.vouchers
            )
            tarot_cb_w = 0.052 if state.has_voucher("v_tarot_tycoon") else (0.036 if state.has_voucher("v_tarot_merchant") else 0.022)
            exp_gain += min(0.08, tarot_cb_w * slot_scale) * max(0.0, evaluate_state_utility(st_cb, n_samples=ns) - u_paid)

    stencil_locks_open_slots = (
        state.has_joker("j_stencil")
        and len(s_paid.jokers) >= 2
        and len(s_paid.jokers) < s_paid.joker_slots
    )
    can_take_joker = len(s_paid.jokers) < s_paid.joker_slots or weak_victim is not None
    eff_xm_p = 0 if stage3_xm_now == 0 else min(strong_xm_now, xm_pillars_now)
    has_off_arch_slot = (
        len(s_paid.jokers) >= s_paid.joker_slots
        and any(
            not j.eternal
            and j.can_sell
            and not j.hidden
            and j.edition != "negative"
            and JOKER_FUTURE_ROLES.get(j.key, (6.0, "util"))[1] == "xmult"
            and not _is_xmult_archetype_compatible(j.key, prim_hand, state=state)
            for j in s_paid.jokers
        )
    )
    if can_take_joker and joker_post_avail >= p_comm and not (stencil_locks_open_slots and weak_victim is None):
        if avail_cash >= 60 and eff_xm_p <= 1 and state.has_joker("j_photograph") and not state.has_joker("j_hanging_chad"):
            probe_comm = JokerCard(index=99, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2)
        elif state.deck == "b_plasma":
            probe_comm = JokerCard(index=99, key="j_blue_joker", name="Blue Joker", rarity=1, sell_cost=2)
        elif state.has_joker("j_abstract"):
            probe_comm = JokerCard(index=99, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 12})
        else:
            probe_comm = JokerCard(index=99, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2)
        du_comm = _best_joker_delta_u(probe_comm, s_paid, price=p_comm, u_now_cached=u_paid, fast_single_victim=weak_victim, n_samples=ns)
        if du_comm <= 0.0 and len(s_paid.jokers) >= s_paid.joker_slots and (has_off_arch_slot or (avail_cash >= 60 and eff_xm_p <= 1)):
            du_comm = _best_joker_delta_u(probe_comm, s_paid, price=p_comm, u_now_cached=u_paid, fast_single_victim=None, n_samples=ns)
        mult_pillars_now = _count_pillars(state.jokers, prim_hand, state.ante, state=state)["mult"]
        a1_naked_zero_j_rr = (
            state.ante == 1
            and len(s_paid.jokers) == 0
            and not stencil_locks_open_slots
            and rcost <= 5
            and int(s_paid.money) >= 8
        )
        early_slot_fill_rr = a1_naked_zero_j_rr or (
            2 <= state.ante <= 3
            and len(s_paid.jokers) <= 2
            and not stencil_locks_open_slots
            and rcost <= 5
            and int(s_paid.money) >= 17
        )
        comm_base_prob = (
            0.24
            if a1_naked_zero_j_rr
            else (
                0.16
                if early_slot_fill_rr
                else (0.10 if (len(s_paid.jokers) < s_paid.joker_slots and not stencil_locks_open_slots) else (0.09 if (state.ante >= 4 and mult_pillars_now == 0) else 0.035))
            )
        )
        if early_slot_fill_rr and not has_cash_sc_rr:
            cost_of_reroll *= (0.45 if a1_naked_zero_j_rr else 0.60)
            cost_discounted_rr = True
        if state.ante == 1 and rcost > 0 and joker_post_avail < max(5, p_comm + 1):
            # Stranding at $4 after an A1 reroll cannot afford $5 Commons (Banner/Blue/Even Steven/Gros Michel) or $6 Uncommons!
            comm_base_prob *= 0.35
        exp_gain += min(0.24, comm_base_prob * slot_scale) * min(1.85, max(0.0, du_comm))

    if can_take_joker and joker_post_avail >= p_unc and (dev_rounds == 0 or post_avail >= max(4, p_unc - 1)):
        full_joker_slots = len(s_paid.jokers) >= s_paid.joker_slots or stencil_locks_open_slots
        eff_cap_xm_rr = _principal_floor(state)
        has_copier_zero_xm_rr = (state.has_joker("j_blueprint") or state.has_joker("j_brainstorm")) and stage3_xm_now == 0
        if state.stake >= 3 and 4 <= state.ante <= 7 and eff_xm_p <= 1 and not has_cash_sc_rr:
            if state.ante == 7:
                eff_cap_xm_rr = min(eff_cap_xm_rr, 15)
            elif state.ante == 6:
                # Ante 6 with <=1 strong xMult is our #1 death zone: dip to $15-$18 (costs $1-$2 interest) to find 2nd xMult!
                eff_cap_xm_rr = min(eff_cap_xm_rr, 15 if eff_xm_p == 0 else 18)
            elif state.ante == 5:
                # Ante 5 with 0-1 strong xMult: dip to $16-$19 ($1-$2 interest) on cheap rerolls to acquire 2nd xMult before A5-A6 Boss cliff!
                eff_cap_xm_rr = min(eff_cap_xm_rr, 16 if eff_xm_p == 0 else 19)
            elif state.ante == 4 and has_copier_zero_xm_rr and rcost <= 7:
                # Ante 4 with Blueprint/Brainstorm and 0 xMult targets: hitting 1st xMult instantly gives 2 Strong XM (6.25x)!
                eff_cap_xm_rr = min(eff_cap_xm_rr, 18)
            elif state.ante == 4 and eff_xm_p == 0 and rcost <= 6:
                # Ante 4 with 0 strong xMult: cheap $5-$6 rerolls down to $20 ($1 interest) unlock +6-10 joker rolls before A5!
                eff_cap_xm_rr = min(eff_cap_xm_rr, 20)
            else:
                # Preserve $25 interest cap in A4 (1 XM) while immediately deploying idle $26+ surplus cash!
                eff_cap_xm_rr = min(eff_cap_xm_rr, 25)
        if dev_rounds == 0:
            if cash_sc_safe_term:
                xm_base_prob = 0.080 if xm_pillars_now == 0 else (0.045 if xm_pillars_now == 1 else 0.025)
            else:
                xm_base_prob = 0.095 if eff_xm_p == 0 else (0.075 if eff_xm_p == 1 else 0.060)
        elif state.stake >= 3 and 5 <= state.ante <= 7 and not has_cash_sc_rr and int(s_paid.money) >= eff_cap_xm_rr:
            # Green Stake+ A5-A7 surplus cash above cap earns $0 extra interest: convert into 2-3+ strong xMults without blowing $7-$8 on non-Boss overkill!
            is_pb_xm_rr = (_next_blind_target(state)[0] == "Boss")
            if eff_xm_p == 0:
                xm_base_prob = (0.145 if has_copier_zero_xm_rr else 0.130) if rcost <= 8 else 0.065
                if rcost <= (8 if (is_pb_xm_rr or int(s_paid.money) >= 28) else 7):
                    cost_of_reroll *= (0.58 if has_copier_zero_xm_rr else 0.65)
                    cost_discounted_rr = True
            elif eff_xm_p == 1:
                xm_base_prob = 0.105 if rcost <= 7 else 0.050
                if rcost <= (7 if (is_pb_xm_rr or int(s_paid.money) >= 25) else 6):
                    cost_of_reroll *= 0.70
                    cost_discounted_rr = True
            elif eff_xm_p == 2 and (weak_victim is not None or not full_joker_slots) and int(s_paid.money) >= max(28, eff_cap_xm_rr + 3) and rcost <= 7:
                # 2 Strong XM -> 3+ Strong XM (95%+ WR): convert idle $0-interest surplus ($28+) into a 3rd strong xMult / Copier!
                xm_base_prob = 0.062
                cost_of_reroll *= 0.74
                cost_discounted_rr = True
            else:
                xm_base_prob = 0.032
        elif state.stake >= 3 and state.ante == 4 and not has_cash_sc_rr and int(s_paid.money) >= eff_cap_xm_rr:
            # In A4 with <2 strong xMults and surplus cash, take cheap $5-$7 rerolls to build 2+xMult early!
            if has_copier_zero_xm_rr and int(s_paid.money) >= 18 and rcost <= 7:
                xm_base_prob = 0.140
                cost_of_reroll *= 0.60
                cost_discounted_rr = True
            elif eff_xm_p == 0 and int(s_paid.money) >= 20 and (rcost <= 6 or (rcost <= 7 and int(s_paid.money) >= 28)):
                xm_base_prob = 0.125
                cost_of_reroll *= 0.66
                cost_discounted_rr = True
            elif eff_xm_p == 1 and int(s_paid.money) >= 25 and (rcost <= 6 or (rcost <= 7 and int(s_paid.money) >= 34)):
                xm_base_prob = 0.092
                cost_of_reroll *= 0.72
                cost_discounted_rr = True
            else:
                xm_base_prob = 0.045 if eff_xm_p == 1 else 0.025
        elif state.stake >= 3 and 4 <= state.ante <= 7 and has_cash_sc_rr and int(s_paid.money) >= (28 if eff_xm_p == 0 else (38 if eff_xm_p == 1 else 52)) and eff_xm_p <= 2 and rcost <= (7 if eff_xm_p <= 1 else 6):
            # Rich Bull/Bootstraps ($28-$52+ post-reroll cash): convert cheap $5-$7 excess into 1st/2nd/3rd xMult instead of dying with $37-$57 unspent!
            xm_base_prob = 0.100 if eff_xm_p == 0 else (0.075 if eff_xm_p == 1 else 0.045)
            cost_of_reroll *= 0.72
            cost_discounted_rr = True
        elif full_joker_slots:
            xm_base_prob = 0.052 if eff_xm_p == 0 else (0.036 if eff_xm_p == 1 else 0.018)
        else:
            xm_base_prob = 0.074 if eff_xm_p == 0 else (0.048 if eff_xm_p == 1 else 0.028)
        cash_sc_urgent_hunt = False
        nslot_imm_rr, ntgt_imm_rr = _next_blind_target(state)
        is_pre_boss_rr = (nslot_imm_rr == "Boss")
        p_pre_b_rr = p_term_rr
        mean_pre_b_rr = mean_term_rr
        rt_pre_b_rr = rt_term_rr
        if dev_rounds > 0:
            if is_pre_boss_rr:
                bk_pb_rr = _active_boss_key(state)
                rt_pre_b_rr = _raw_boss_target(state)
                bb_pb_rr = BlindInfo(name=bk_pb_rr, key=bk_pb_rr, chips_needed=int(rt_pre_b_rr), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_pb_rr else None
                p_pre_b_rr, mean_pre_b_rr, _ = _eval_surv_cached(
                    rt_pre_b_rr, bb=bb_pb_rr, n_s=(16 if bk_pb_rr == "bl_needle" else 4), is_a8=False
                )
            else:
                rt_pre_b_rr = ntgt_imm_rr
                p_pre_b_rr, mean_pre_b_rr, _ = _eval_surv_cached(
                    rt_pre_b_rr, bb=None, n_s=4, is_a8=False
                )
        imminent_wipe_cash_sc = (
            (
                dev_rounds == 0
                and joker_post_avail >= p_unc
                and (
                    (p_term_rr < 0.25 and mean_term_rr < rt_term_rr * 0.90 and int(s_paid.money) >= 6)
                    or (p_term_rr < 0.12 and mean_term_rr < rt_term_rr * 0.72 and int(s_paid.money) >= 4)
                )
            )
            or (
                dev_rounds > 0
                and p_pre_b_rr < 0.18
                and mean_pre_b_rr < rt_pre_b_rr * 0.85
                and joker_post_avail >= p_unc
                and int(s_paid.money) >= (6 if is_pre_boss_rr else 14)
            )
        )
        cash_sc_hopeless_term = (
            has_cash_sc_rr
            and not cash_sc_safe_term
            and (
                (imminent_wipe_cash_sc and rcost <= ((9 if int(s_paid.money) >= 45 else 8) if dev_rounds == 0 else (9 if is_pre_boss_rr else 8)))
                or (
                    rcost <= 6
                    and eff_xm_p <= 1
                    and int(s_paid.money) >= 16
                    and (
                        (dev_rounds > 0 and is_pre_boss_rr and state.ante >= 4 and (p_pre_b_rr < 0.10 or (p_pre_b_rr < 0.25 and mean_pre_b_rr < rt_pre_b_rr * 0.85)))
                        or (dev_rounds > 0 and is_pre_boss_rr and _active_boss_key(state) == "bl_needle" and p_pre_b_rr < 0.45 and int(s_paid.money) >= 20)
                        or (dev_rounds > 0 and p_pre_b_rr < 0.20 and mean_pre_b_rr < rt_pre_b_rr * 0.78)
                    )
                )
            )
        )
        if cash_sc_hopeless_term:
            # Imminent guaranteed wipe (<15-22% next-blind survival) or low-xMult emergency on Bull/Bootstraps: never die hoarding cash!
            cash_sc_urgent_hunt = True
            if imminent_wipe_cash_sc:
                cost_of_reroll = min(cost_of_reroll * 0.42, 0.06)
            else:
                cost_of_reroll *= 0.60
            xm_base_prob *= 1.35
        elif is_pre_boss_rr and state.ante >= 4 and (p_pre_b_rr < (0.80 if state.ante >= 5 else 0.72) or (state.ante >= 5 and mean_pre_b_rr < rt_pre_b_rr * 1.12)) and rcost <= 8 and joker_post_avail >= 4 and not has_cash_sc_rr:
            # Pre-Boss in Ante 4-8 with shaky survival (<72%): convert unspent cash into Boss survival instead of dying with $15-$29 in pocket!
            pb_disc_f = 0.42 if p_pre_b_rr < 0.30 else (0.58 if p_pre_b_rr < 0.52 else 0.75)
            cost_of_reroll *= (max(0.75, pb_disc_f) if cost_discounted_rr else pb_disc_f)
            cost_discounted_rr = True
            if p_pre_b_rr < 0.42 and state.has_joker("j_campfire"):
                cost_of_reroll = min(cost_of_reroll, 0.08)
            if eff_xm_p <= 1:
                xm_base_prob = max(xm_base_prob, 0.105 if p_pre_b_rr < 0.52 else 0.085)
        elif (state.ante >= 4 or is_pre_boss_rr) and p_pre_b_rr < 0.42 and rcost <= 8 and joker_post_avail >= 4 and not has_cash_sc_rr:
            # Facing high death risk (<42% survival) in A4+ Small/Big or A1-A3 Boss: spend cash to survive instead of dying with cash unspent!
            im_disc_f = 0.42 if p_pre_b_rr < 0.25 else 0.60
            cost_of_reroll *= (max(0.75, im_disc_f) if cost_discounted_rr else im_disc_f)
            cost_discounted_rr = True
            if p_pre_b_rr < 0.35 and state.has_joker("j_campfire"):
                cost_of_reroll = min(cost_of_reroll, 0.08)
            if eff_xm_p <= 1:
                xm_base_prob = max(xm_base_prob, 0.105)
        elif has_cash_sc_rr and not cash_sc_safe_term and rcost <= 8 and (
            (state.ante >= 5 and stage3_xm_now == 0 and int(s_paid.money) >= 26 and rcost <= 7)
            or (state.ante >= 5 and int(s_paid.money) >= 24 and p_pre_b_rr < 0.55 and rcost <= 7)
            or (state.ante >= 5 and is_pre_boss_rr and int(s_paid.money) >= 32 and p_pre_b_rr < 0.68 and rcost <= 7)
            or (state.ante >= 6 and eff_xm_p <= 1 and int(s_paid.money) >= 38 and p_pre_b_rr < 0.58 and rcost <= 7)
            or (state.ante >= 5 and _active_boss_key(state) == "bl_needle" and int(s_paid.money) >= 32 and rcost <= 8)
            or (state.ante == 8 and eff_xm_p <= 2 and int(s_paid.money) >= (45 if _active_boss_key(state) == "bl_final_vessel" else 70) and (_active_boss_key(state) == "bl_final_vessel" or rcost <= 6))
        ):
            bk_cs_u = _active_boss_key(state)
            rt_cs_u = _raw_boss_target(state)
            bb_cs_u = BlindInfo(name=bk_cs_u, key=bk_cs_u, chips_needed=int(rt_cs_u), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_cs_u else None
            p_boss_cs_u = _eval_surv_cached(
                rt_cs_u, bb=bb_cs_u, n_s=(16 if bk_cs_u == "bl_needle" else 2), is_a8=(state.ante == 8)
            )[0]
            a8_big_cs_hunt = (
                state.ante == 8
                and int(s_paid.money) >= (45 if bk_cs_u == "bl_final_vessel" else 70)
                and (
                    (bk_cs_u == "bl_final_vessel" and p_boss_cs_u < 0.80)
                    or (rcost <= 6 and p_boss_cs_u < 0.35)
                )
            )
            needle_cs_hunt = (
                state.ante >= 5
                and bk_cs_u == "bl_needle"
                and int(s_paid.money) >= 32
                and rcost <= 8
                and p_boss_cs_u < (0.88 if int(s_paid.money) >= 48 else 0.78)
            )
            if a8_big_cs_hunt or needle_cs_hunt or (rcost <= 7 and int(s_paid.money) >= 24 and (p_boss_cs_u < 0.58 or p_pre_b_rr < 0.55)):
                cash_sc_urgent_hunt = True
                if a8_big_cs_hunt or needle_cs_hunt:
                    cost_of_reroll = min(cost_of_reroll * 0.48, 0.14)
                else:
                    cost_of_reroll *= 0.65
                xm_base_prob = max(xm_base_prob * 1.35, 0.095)
        if dev_rounds > 0 and has_cash_sc_rr and int(state.money) <= 65 and stage3_xm_now >= 1 and not cash_sc_urgent_hunt:
            nslot_cs, ntgt_cs = _next_blind_target(state)
            bk_cs = _active_boss_key(state)
            rt_cs = _raw_boss_target(state)
            bb_cs = BlindInfo(name=bk_cs, key=bk_cs, chips_needed=int(rt_cs), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_cs else None
            p_cs_next = _eval_surv_cached(
                rt_cs if nslot_cs == "Boss" else ntgt_cs,
                bb=(bb_cs if nslot_cs == "Boss" else None), n_s=2, is_a8=(state.ante == 8 and nslot_cs == "Boss")
            )[0]
            if p_cs_next >= 0.88:
                xm_base_prob *= 0.55
        elif dev_rounds > 0 and avail_cash >= 90 and stage3_xm_now == 0 and (state.has_joker("j_brainstorm") or state.has_joker("j_blueprint")):
            xm_base_prob *= 1.45
        if has_cash_sc_rr and rcost > 0 and dev_rounds > 0 and not cash_sc_urgent_hunt and int(s_paid.money) < 25:
            cost_of_reroll += 0.08 + (0.06 if int(s_paid.money) < 15 else 0.0)
        if has_cash_sc_rr and rcost >= 8 and (not cash_sc_hopeless_term or (dev_rounds > 0 and int(s_paid.money) < 28 and p_pre_b_rr >= 0.05)) and (int(s_paid.money) < 55 or (dev_rounds > 0 and int(s_paid.money) < 70)):
            cost_of_reroll += 0.14 * float(rcost - 7)
        if joker_post_avail <= p_unc:
            xm_base_prob *= 0.55
        if stencil_locks_open_slots and weak_victim is None:
            # Open-slot buys dilute Stencil (3x -> 2x): only Cavendish/Blueprint/Brainstorm/Stencil (~1.5% pool) improve utility!
            xm_base_prob *= 0.28
        bk_probe_xm = _active_boss_key(state)
        cs_countered_xm = bk_probe_xm in ("bl_eye", "bl_needle") and not state.has_joker("j_chicot")
        if bk_probe_xm == "bl_needle" and not state.has_joker("j_chicot") and not state.has_joker("j_acrobat"):
            probe_xm = JokerCard(index=99, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3})
        elif not state.has_joker("j_cavendish"):
            probe_xm = JokerCard(index=99, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=3, ability={"extra": {"Xmult": 2.25, "odds": 1000}})
        elif not cs_countered_xm and not state.has_joker("j_card_sharp") and prim_hand in ("High Card", "Pair", "Two Pair"):
            probe_xm = JokerCard(index=99, key="j_card_sharp", name="Card Sharp", rarity=2, sell_cost=3, ability={"extra": {"Xmult": 2.5}})
        elif not state.has_joker("j_duo") and prim_hand in ("Pair", "Two Pair", "Three of a Kind", "Full House"):
            probe_xm = JokerCard(index=99, key="j_duo", name="The Duo", rarity=3, sell_cost=4, ability={"Xmult": 2.0, "type": "Pair"})
        elif not state.has_joker("j_hologram"):
            probe_xm = JokerCard(index=99, key="j_hologram", name="Hologram", rarity=2, sell_cost=3, ability={"extra": 0.25, "x_mult": 2.25})
        else:
            probe_xm = JokerCard(index=99, key="j_constellation", name="Constellation", rarity=2, sell_cost=3, ability={"extra": 0.1, "x_mult": 2.25})
        du_xm = _best_joker_delta_u(probe_xm, s_paid, price=p_unc, u_now_cached=u_paid, fast_single_victim=weak_victim, n_samples=ns)
        if du_xm <= 0.0 and len(s_paid.jokers) >= s_paid.joker_slots and (has_off_arch_slot or (avail_cash >= 60 and eff_xm_p <= 1)):
            du_xm = _best_joker_delta_u(probe_xm, s_paid, price=p_unc, u_now_cached=u_paid, fast_single_victim=None, n_samples=ns)
        du_xm_cap = 5.50 if (dev_rounds == 0 or (is_pre_boss_rr and p_pre_b_rr < 0.65) or p_pre_b_rr < 0.45) else 3.25
        exp_gain += min(0.24, xm_base_prob * slot_scale) * min(du_xm_cap, max(0.0, du_xm))

        if (_next_blind_target(state)[0] == "Boss" or (state.ante == 8 and cash_sc_urgent_hunt)) and not cash_sc_safe_term and not (dev_rounds > 0 and has_cash_sc_rr and rcost >= 8 and int(state.money) < 85 and not cash_sc_urgent_hunt):
            if not state.has_joker("j_luchador") and _active_boss_key(state):
                probe_luch = JokerCard(index=99, key="j_luchador", name="Luchador", rarity=2, sell_cost=2, can_sell=True)
                du_luch = _best_joker_delta_u(probe_luch, s_paid, price=p_unc, u_now_cached=u_paid, fast_single_victim=weak_victim, n_samples=ns)
                exp_gain += min(0.045, 0.015 * slot_scale) * max(0.0, du_luch)
            if not state.has_joker("j_mr_bones"):
                probe_bones = JokerCard(index=99, key="j_mr_bones", name="Mr. Bones", rarity=2, sell_cost=2, can_sell=True)
                du_bones = _best_joker_delta_u(probe_bones, s_paid, price=p_unc, u_now_cached=u_paid, fast_single_victim=weak_victim, n_samples=ns)
                exp_gain += min(0.045, 0.015 * slot_scale) * max(0.0, du_bones)

    if rcost == 0:
        return u_stay + max(0.006, exp_gain), ShopDecision(action="reroll", reason="free reroll")
    if (int(s_paid.money) - int(s_paid.bankrupt_at)) < 10:
        reserve_dc_rr, _, _ = _must_reserve_boss_reroll_cash(state, prim_hand)
        if reserve_dc_rr:
            return u_stay, None
    if dev_rounds >= 2:
        nslot_rr, ntgt_rr = _next_blind_target(state)
        base_rc = max(1, 5 - (2 if state.has_voucher("v_reroll_surplus") else 0) - (2 if state.has_voucher("v_reroll_glut") else 0))
        over_rc = max(0, rcost - base_rc)
        eff_cap_rr = _principal_floor(state)
        if state.ante == 8 and _active_boss_key(state) == "bl_final_vessel" and not has_cash_sc_rr:
            # In Ante 8 facing 600k Violet Vessel, 1-2 rounds of $1 interest loss is irrelevant vs hunting xMult/Luchador!
            eff_cap_rr = min(eff_cap_rr, 15)
        elif state.stake >= 3 and state.ante == 7 and strong_xm_now <= 1 and not has_cash_sc_rr:
            # In Ante 7 with <=1 strong xMult, dipping from $25->$15 only costs ~$4 total interest vs finding a game-winning 2nd xMult!
            eff_cap_rr = min(eff_cap_rr, 15)
        elif state.stake >= 3 and state.ante == 6 and strong_xm_now <= 1 and not has_cash_sc_rr:
            eff_cap_rr = min(eff_cap_rr, 15 if strong_xm_now == 0 else 18)
        elif state.stake >= 3 and state.ante == 5 and strong_xm_now <= 1 and not has_cash_sc_rr and over_rc <= 2:
            eff_cap_rr = min(eff_cap_rr, 16 if strong_xm_now == 0 else 19)
        elif state.stake >= 3 and state.ante == 4 and strong_xm_now == 0 and not has_cash_sc_rr and over_rc <= 1:
            eff_cap_rr = min(eff_cap_rr, 18 if (state.has_joker("j_blueprint") or state.has_joker("j_brainstorm")) else 20)
        elif state.stake >= 3 and 5 <= state.ante <= 7 and not has_cash_sc_rr and over_rc <= 1:
            bk_th_rr = _active_boss_key(state)
            rt_th_rr = _raw_boss_target(state)
            bb_th_rr = BlindInfo(name=bk_th_rr, key=bk_th_rr, chips_needed=int(rt_th_rr), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_th_rr else None
            p_th_rr = _eval_surv_cached(
                rt_th_rr if nslot_rr == "Boss" else ntgt_rr,
                bb=(bb_th_rr if nslot_rr == "Boss" else None), n_s=2, is_a8=False
            )[0]
            if p_th_rr < 0.72:
                eff_cap_rr = min(eff_cap_rr, 18)
        early_sparse_slots_rr = (
            state.ante == 1
            and over_rc == 0
            and rcost <= 5
            and len(s_paid.jokers) == 0
            and not stencil_locks_open_slots
            and not has_cash_sc_rr
            and int(s_paid.money) >= 8
        )
        if (
            not early_sparse_slots_rr
            and 2 <= state.ante <= 3
            and over_rc == 0
            and rcost <= 5
            and len(s_paid.jokers) <= 2
            and not stencil_locks_open_slots
            and not has_cash_sc_rr
            and int(s_paid.money) >= 17
        ):
            pil_e3 = _count_pillars(s_paid.jokers, prim_hand, state.ante, state=s_paid)
            tot_pil_e3 = pil_e3["mult"] + pil_e3["chips"] + pil_e3["xmult"]
            bk_sp3 = _active_boss_key(state)
            rt_sp3 = _raw_boss_target(state)
            bb_sp3 = BlindInfo(name=bk_sp3, key=bk_sp3, chips_needed=int(rt_sp3), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_sp3 else None
            p_boss_sp3 = _eval_surv_cached(rt_sp3, bb=bb_sp3, n_s=4, is_a8=False)[0]
            early_sparse_slots_rr = len(s_paid.jokers) <= 1 or (tot_pil_e3 <= 2 and p_boss_sp3 < 0.92)
        if state.stake >= 3 and state.ante <= 3 and not has_cash_sc_rr and not early_sparse_slots_rr:
            # Save early surplus warchest for A5-A7 deep xMult hunts instead of burning $5-$7 on premature A2-A3 rerolls when already safe!
            bk_e3 = _active_boss_key(state)
            rt_e3 = _raw_boss_target(state)
            bb_e3 = BlindInfo(name=bk_e3, key=bk_e3, chips_needed=int(rt_e3), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_e3 else None
            tgt_e3_imm = rt_e3 if nslot_rr == "Boss" else ntgt_rr
            p_e3_imm, mean_e3_imm, _ = _eval_surv_cached(
                tgt_e3_imm,
                bb=(bb_e3 if nslot_rr == "Boss" else None), n_s=4, is_a8=False
            )
            if p_e3_imm >= 0.78 or (p_e3_imm >= 0.50 and mean_e3_imm >= tgt_e3_imm * 1.18):
                if state.ante <= 2 and int(s_paid.money) < max(25, eff_cap_rr) + (0 if over_rc == 0 else 10):
                    return u_stay, None
                if state.ante == 3 and (int(s_paid.money) < min(25, eff_cap_rr) or (over_rc >= 1 and int(s_paid.money) < eff_cap_rr + 15)):
                    return u_stay, None
        if over_rc >= 4 and state.ante <= 7:
            p_ov_chk = _eval_surv_cached(
                _raw_boss_target(state) if nslot_rr == "Boss" else ntgt_rr,
                bb=(BlindInfo(name=_active_boss_key(state), key=_active_boss_key(state), chips_needed=int(_raw_boss_target(state)), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if (nslot_rr == "Boss" and _active_boss_key(state)) else None),
                n_s=2, is_a8=False,
            )[0]
            if p_ov_chk >= 0.75:
                exp_gain /= 1.0 + 0.55 * float(over_rc - 3)
        if state.ante <= 7 and not has_cash_sc_rr and not (state.has_joker("j_campfire") and nslot_rr == "Boss"):
            bk_wc = _active_boss_key(state)
            rt_wc = _raw_boss_target(state)
            bb_wc = BlindInfo(name=bk_wc, key=bk_wc, chips_needed=int(rt_wc), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_wc else None
            tgt_wc_imm = rt_wc if nslot_rr == "Boss" else ntgt_rr
            p_wc_imm, mean_wc_imm, _ = _eval_surv_cached(
                tgt_wc_imm,
                bb=(bb_wc if nslot_rr == "Boss" else None), n_s=2, is_a8=False
            )
            if (p_wc_imm >= 0.45 or mean_wc_imm >= tgt_wc_imm * 1.15) and (joker_post_avail < 6 or int(s_paid.money) < 5):
                # Never burn cash on a reroll when post-roll purchasing power (<$6) cannot even buy an Uncommon/Rare xMult and survival is not desperate!
                return u_stay, None
            if state.stake >= 3 and 4 <= state.ante <= 7 and over_rc >= 1:
                if nslot_rr != "Boss" and over_rc >= 3 and int(s_paid.money) < 12:
                    return u_stay, None
                a6_xm_hunt_disc = 3 if (state.ante >= 6 and strong_xm_now == 0 and p_wc_imm < 0.80) else 0
                if nslot_rr != "Boss" and (p_wc_imm >= 0.62 or (p_wc_imm >= 0.48 and mean_wc_imm >= tgt_wc_imm * 1.25)):
                    min_wc_sb = (24 if over_rc >= 2 else 19) - a6_xm_hunt_disc
                    if int(s_paid.money) < min_wc_sb:
                        return u_stay, None
                elif nslot_rr == "Boss" and (p_wc_imm >= 0.78 or (p_wc_imm >= 0.48 and mean_wc_imm >= tgt_wc_imm * 1.30)):
                    min_wc_pb = (22 if over_rc >= 2 else 16) - a6_xm_hunt_disc
                    if int(s_paid.money) < min_wc_pb:
                        return u_stay, None
        if int(s_paid.money) < max(1, eff_cap_rr) and not (state.has_joker("j_campfire") and nslot_rr == "Boss"):
            bk_rr2 = _active_boss_key(state)
            rt_rr2 = _raw_boss_target(state)
            bb_rr2 = BlindInfo(name=bk_rr2, key=bk_rr2, chips_needed=int(rt_rr2), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_rr2 else None
            tgt_rr2 = rt_rr2 if nslot_rr == "Boss" else ntgt_rr
            p_imm_rr, mean_imm_rr, _ = _eval_surv_cached(
                tgt_rr2,
                bb=(bb_rr2 if nslot_rr == "Boss" else None), n_s=4, is_a8=False
            )
            if int(s_paid.money) < 0 and p_imm_rr >= (0.55 if nslot_rr == "Boss" else 0.35):
                return u_stay, None
            if (
                state.stake >= 3
                and state.ante == 4
                and not has_cash_sc_rr
                and int(s_paid.money) < (23 if over_rc >= 1 else 20)
                and (p_imm_rr >= 0.75 or (p_imm_rr >= 0.50 and mean_imm_rr >= tgt_rr2 * 1.18))
            ):
                p_b4_rr, m_b4_rr, _ = _eval_surv_cached(rt_rr2, bb=bb_rr2, n_s=4, is_a8=False)
                if p_b4_rr >= 0.72 or m_b4_rr >= rt_rr2 * 1.12:
                    return u_stay, None
            if state.has_joker("j_flash") and flash_gain > 0.0 and int(s_paid.money) < min(25, eff_cap_rr):
                # Prevent Flash Card +2 Mult from treating below-interest-cap paid rerolls as $0 cost!
                if p_imm_rr >= 0.78:
                    exp_gain = max(0.0, exp_gain - 0.80 * flash_gain)
                    cost_of_reroll = max(cost_of_reroll, 0.025 * float(rcost))
                else:
                    exp_gain = max(0.0, exp_gain - 0.40 * flash_gain)
                    cost_of_reroll = max(cost_of_reroll, 0.012 * float(rcost))
            if (
                state.stake >= 2
                and 1 <= state.ante <= 3
                and int(s_paid.money) < min(25, eff_cap_rr)
                and not has_cash_sc_rr
                and not early_sparse_slots_rr
                and p_imm_rr >= (
                    (0.88 if (len(state.jokers) < state.joker_slots and int(s_paid.money) >= 12) else 0.78)
                    if nslot_rr == "Boss"
                    else (0.68 if state.ante <= 2 else 0.72)
                )
            ):
                # Hard $25 interest-cap principal guard in Antes 1-3: never burn compounding seed gold on paid rerolls when safe!
                return u_stay, None
            if nslot_rr != "Boss":
                if state.ante <= 6 and over_rc >= 3 and int(s_paid.money) < 12:
                    # Stop burning $8-$10 on a 4th+ reroll in A4-A6 Small/Big shops that strands cash below $12!
                    exp_gain *= 0.45
                if over_rc > 0 and p_imm_rr >= 0.85:
                    if over_rc >= 2:
                        surch_k = 1.15 if nslot_rr == "Small" else 0.78
                    else:
                        surch_k = 0.85 if nslot_rr == "Small" else 0.38
                    exp_gain /= 1.0 + surch_k * float(over_rc)
                    if int(s_paid.money) < 10 and state.ante >= 3:
                        exp_gain *= 0.45
                elif state.stake >= 2 and state.ante <= 2 and not early_sparse_slots_rr and p_imm_rr >= 0.88 and int(s_paid.money) < min(25, eff_cap_rr):
                    # In Antes 1-2 with 1-2 free shops left before Boss, never burn compounding principal below $25 when already safe!
                    exp_gain *= 0.32
                elif state.stake >= 2 and 3 <= state.ante <= 6 and p_imm_rr >= 0.90:
                    p_boss_rr = _eval_surv_cached(rt_rr2, bb=bb_rr2, n_s=2, is_a8=False)[0]
                    if p_boss_rr >= 0.85:
                        # Protect $25 compounding principal below cap in A3-A6 when already safe!
                        if strong_xm_now == 0:
                            exp_gain *= 0.46
                        elif strong_xm_now == 1:
                            exp_gain *= 0.38
                        else:
                            exp_gain *= 0.30
                if int(s_paid.money) < 6 and state.ante >= 3 and p_imm_rr >= 0.85:
                    exp_gain *= 0.30
            else:
                if p_imm_rr >= 0.90:
                    if over_rc > 0:
                        exp_gain /= 1.0 + 0.55 * float(over_rc)
                    elif state.stake >= 2 and state.ante <= 2 and int(s_paid.money) < min(25, eff_cap_rr):
                        exp_gain *= 0.32
                    elif state.stake >= 2 and 3 <= state.ante <= 6:
                        exp_gain *= 0.48 if strong_xm_now == 0 else (0.42 if strong_xm_now == 1 else 0.34)
                    if int(s_paid.money) < 10 and state.ante >= 3:
                        exp_gain *= 0.50
    if state.ante >= 4 and not has_cash_sc_rr:
        base_rc_surp = max(1, 5 - (2 if state.has_voucher("v_reroll_surplus") else 0) - (2 if state.has_voucher("v_reroll_glut") else 0))
        over_rc_surp = max(0, rcost - base_rc_surp)
        surp_floor = (
            (6 if (_next_blind_target(state)[0] == "Boss") else (10 if _active_boss_key(state) == "bl_final_vessel" else 12))
            if state.ante == 8
            else max(20, _principal_floor(state))
        )
        if int(s_paid.money) >= surp_floor and over_rc_surp <= (3 if state.ante >= 7 else 2) and not cost_discounted_rr:
            # Avoid double-counting `cum_excess` future-shop spend penalty when converting actual surplus cash above principal into A4-A8 rerolls!
            cost_of_reroll *= (0.48 if (eff_xm_p <= 2 or state.ante >= 7) else 0.65)
    if rcost > 0:
        base_rc_fl = max(1, 5 - (2 if state.has_voucher("v_reroll_surplus") else 0) - (2 if state.has_voucher("v_reroll_glut") else 0))
        over_rc_fl = max(0, rcost - base_rc_fl)
        nslot_fl, ntgt_fl = _next_blind_target(state)
        bk_fl = _active_boss_key(state)
        rt_fl = _raw_boss_target(state)
        bb_fl = BlindInfo(name=bk_fl, key=bk_fl, chips_needed=int(rt_fl), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if bk_fl else None
        p_urg_fl = (
            p_term_rr
            if dev_rounds == 0
            else _eval_surv_cached(
                rt_fl if nslot_fl == "Boss" else ntgt_fl,
                bb=(bb_fl if nslot_fl == "Boss" else None),
                n_s=2,
                is_a8=False,
            )[0]
        )
        if nslot_fl != "Boss" and bk_fl in ("bl_plant", "bl_wall", "bl_needle", "bl_flint", "bl_eye", "bl_arm"):
            p_boss_fl = _eval_surv_cached(rt_fl, bb=bb_fl, n_s=2, is_a8=(state.ante == 8))[0]
            p_urg_fl = min(p_urg_fl, p_boss_fl)
        is_campfire_charge_fl = state.has_joker("j_campfire") and (nslot_fl == "Boss" or state.ante == 8)
        if dev_rounds == 0:
            if has_cash_sc_rr:
                if p_urg_fl < 0.08 and int(s_paid.money) >= 36 and rcost <= 9:
                    min_rr_cost = 0.004 * float(rcost)
                else:
                    min_rr_cost = (
                        0.009 * float(rcost)
                        + 0.015 * float(over_rc_fl)
                        + (0.055 if (int(s_paid.money) < 35 and over_rc_fl >= 2) else 0.0)
                    )
            else:
                min_rr_cost = 0.0
        elif has_cash_sc_rr:
            if p_urg_fl >= 0.68 and int(s_paid.money) < 25:
                return u_stay, None
            urg_cs_mult = 0.45 if p_urg_fl < 0.35 else (0.72 if p_urg_fl < 0.65 else 1.0)
            min_rr_cost = urg_cs_mult * (0.013 * float(rcost) + (0.07 if int(s_paid.money) < 25 else 0.0))
        elif is_campfire_charge_fl:
            min_rr_cost = 0.003 * float(rcost)
        else:
            int_cap_fl = 0 if state.deck == "b_green" else min(25, max(0, _principal_floor(state)))
            urg_mult_fl = 0.42 if p_urg_fl < 0.45 else (0.68 if p_urg_fl < 0.72 else 1.0)
            if int(s_paid.money) >= int_cap_fl:
                min_rr_cost = urg_mult_fl * (0.0050 * float(rcost) + 0.0075 * float(max(0, over_rc_fl - 1)))
            else:
                b_before = min(int_cap_fl // 5, max(0, int(state.money)) // 5)
                b_after = min(int_cap_fl // 5, max(0, int(s_paid.money)) // 5)
                tiers_lost_fl = max(0, b_before - b_after)
                horizon_f_fl = min(3.0, max(0.75, float(dev_rounds) / 2.2))
                min_rr_cost = urg_mult_fl * (
                    0.0070 * float(rcost)
                    + 0.016 * float(tiers_lost_fl) * horizon_f_fl
                    + 0.011 * float(over_rc_fl)
                )
        cost_of_reroll = max(cost_of_reroll, min_rr_cost)
    if exp_gain > cost_of_reroll + 0.002:
        u_reroll = u_stay + (exp_gain - cost_of_reroll - 0.002)
        return u_reroll, ShopDecision(
            action="reroll",
            reason=f"voi reroll (${rcost}, gain={exp_gain:.3f} > cost={cost_of_reroll:.3f})",
        )
    return u_stay, None


def solve_shop(state: GameState, shop_actions_taken: int = 0) -> ShopDecision:
    boss_key = _active_boss_key(state)
    non_eternal_cnt = sum(1 for x in state.jokers if not x.eternal and x.can_sell and not x.hidden)
    protect_leaf_fodder = state.ante == 8 and boss_key == "bl_final_leaf" and non_eternal_cnt <= 1

    avail_cash = int(state.money) - int(state.bankrupt_at)
    if not protect_leaf_fodder:
        for j in state.jokers:
            if j.debuff and not j.eternal and j.can_sell and not j.hidden:
                if j.key == "j_chaos" and state.free_rerolls > 0:
                    continue
                return ShopDecision(action="sell_joker", index=j.index, reason=f"sell expired {j.name}")
        has_temp_shelf_or_held = not (state.has_joker("j_vagabond") and int(state.money) <= 4) and (
            any(
                it.key == "c_temperance" and it.can_buy_and_use and 0 <= int(it.cost) <= avail_cash
                for it in state.shop_jokers
            )
            or any(c.key == "c_temperance" for c in state.consumables)
        )
        for j in state.jokers:
            if j.eternal or not j.can_sell or j.hidden:
                continue
            if j.key == "j_credit_card" and int(state.money) < 0:
                continue
            if j.key == "j_diet_cola" and not (state.ante == 8 and boss_key == "bl_final_leaf"):
                if has_temp_shelf_or_held:
                    sell_sum_no_cola = sum(max(0, int(jx.sell_cost)) for jx in state.jokers if jx is not j)
                    if sell_sum_no_cola < 50:
                        continue
                return ShopDecision(action="sell_joker", index=j.index, reason="sell Diet Cola for Double Tag")
            if j.key == "j_chaos" and j.rental and state.free_rerolls == 0 and not state.has_joker("j_flash"):
                return ShopDecision(action="sell_joker", index=j.index, reason="sell rental Chaos after free reroll")
            if (
                state.has_joker("j_campfire")
                and j.rental
                and j.key != "j_campfire"
                and j.edition is None
                and JOKER_FUTURE_ROLES.get(j.key, (6.0, "util"))[0] <= 10.0
                and not (j.key == "j_chaos" and state.free_rerolls > 0)
            ):
                return ShopDecision(action="sell_joker", index=j.index, reason=f"sell rental fodder {j.name} for Campfire")
    if len(state.jokers) < state.joker_slots and avail_cash >= 1:
        for it in state.shop_jokers:
            if it.set != "Joker" or it.eternal or it.cost > 1 or not it.rental:
                continue
            if it.key == "j_diet_cola" and not (state.ante == 8 and boss_key == "bl_final_leaf"):
                return ShopDecision(action="buy_joker", area="jokers", index=it.index, reason="buy $1 rental Diet Cola freebie")
            if it.key == "j_chaos" and state.free_rerolls == 0 and not state.has_joker("j_chaos"):
                return ShopDecision(action="buy_joker", area="jokers", index=it.index, reason="buy $1 rental Chaos free reroll")
            if (
                state.has_joker("j_campfire")
                and state.ante >= 5
                and it.edition is None
                and it.key != "j_campfire"
                and JOKER_FUTURE_ROLES.get(it.key, (6.0, "util"))[0] <= 10.0
            ):
                return ShopDecision(action="buy_joker", area="jokers", index=it.index, reason=f"buy $1 rental fodder {it.name} for Campfire")

    # Strictly dominant free-money Tarots (Temperance / Hermit): always cash in BEFORE spending or rerolling!
    if not (state.has_joker("j_vagabond") and int(state.money) <= 4):
        temp_item = next(
            (it for it in state.shop_jokers if it.key == "c_temperance" and it.can_buy_and_use and 0 <= int(it.cost) <= avail_cash),
            None,
        )
        if temp_item is not None:
            sell_sum_tp = min(50, sum(max(0, int(j.sell_cost)) for j in state.jokers))
            dev_r_tp, _ = _remaining_horizon(state)
            has_open_buyable_j = len(state.jokers) < state.joker_slots and any(
                it.set == "Joker" and 0 <= int(it.cost) <= avail_cash for it in state.shop_jokers
            )
            if sell_sum_tp >= int(temp_item.cost) + 3 and (
                sell_sum_tp >= 48 or not has_open_buyable_j or int(state.money) < 15 or dev_r_tp <= 0
            ):
                return ShopDecision(
                    action="buy_and_use", area="jokers", index=temp_item.index,
                    reason=f"use Temperance (${temp_item.cost})",
                )
        herm_item = next(
            (it for it in state.shop_jokers if it.key == "c_hermit" and it.can_buy_and_use and 0 <= int(it.cost) <= avail_cash),
            None,
        )
        if herm_item is not None and temp_item is None:
            post_m_hm = int(state.money) - int(herm_item.cost)
            if min(20, max(0, post_m_hm)) >= int(herm_item.cost) + 3:
                return ShopDecision(
                    action="buy_and_use", area="jokers", index=herm_item.index,
                    reason=f"use Hermit (${herm_item.cost})",
                )

    fast_env = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    ns = 2 if fast_env else (6 if state.ante >= 5 else 4)
    prim_hand, _ = infer_primary_hand_and_suit(state)

    # Ante 8 Violet Vessel (600k) Director's Cut save-and-buy win button:
    # If our build already beats a normal 200k Final Boss but loses to 600k Violet Vessel and Director's Cut is on the shelf,
    # buy it immediately (or save cash across R21-R22 so we afford $10 voucher + $10 Boss reroll for a guaranteed win!).
    if (
        state.ante == 8
        and boss_key == "bl_final_vessel"
        and not state.has_voucher("v_directors_cut")
        and not state.has_voucher("v_retcon")
    ):
        dc_vv = next((v for v in state.shop_vouchers if v.key in ("v_directors_cut", "v_retcon")), None)
        if dc_vv is not None:
            dev_vv, _ = _remaining_horizon(state)
            ns_vv, nt_vv = _next_blind_target(state)
            gen_a8_t = float(base_blind_amount(8, state.stake)) * (4.0 if state.deck == "b_plasma" else 2.0)
            p_200k_vv = _eval_blind_survival(state, gen_a8_t, prim_hand, boss_blind=None, n_samples=2, is_ante8_final=False)[0]
            p_600k_vv = _eval_blind_survival(state, _raw_boss_target(state), prim_hand, boss_blind=None, n_samples=2, is_ante8_final=True)[0]
            p_cur_vv = 1.0 if ns_vv == "Boss" else _eval_blind_survival(state, nt_vv, prim_hand, boss_blind=None, n_samples=2, is_ante8_final=False)[0]
            if p_cur_vv >= 0.85 and p_200k_vv >= 0.78 and p_600k_vv < 0.96 and p_200k_vv > p_600k_vv + 0.06:
                need_total_vv = int(dc_vv.cost) + 10
                if avail_cash >= int(dc_vv.cost) and (dev_vv >= 1 or avail_cash >= need_total_vv):
                    return ShopDecision(
                        action="buy_voucher", area="vouchers", index=dc_vv.index,
                        reason=f"buy {dc_vv.key} to reroll Violet Vessel (${dc_vv.cost})",
                    )
                if dev_vv >= 1 and avail_cash < need_total_vv and p_600k_vv < 0.78:
                    return ShopDecision(
                        action="next_round",
                        reason=f"save ${avail_cash} for Director's Cut + Violet Vessel reroll",
                    )

    u_stay = evaluate_state_utility(state, n_samples=ns)
    ranked_victims = (
        _rank_sellable_victims(state, n_samples=(2 if fast_env else 4))
        if (len(state.jokers) >= state.joker_slots or state.has_joker("j_stencil") or state.has_joker("j_campfire"))
        else []
    )
    weak_victim = ranked_victims[0] if ranked_victims else None
    voi_victim = _pick_voi_swappable_victim(state, ranked_victims, prim_hand)
    top_victims_sh = ranked_victims[: (3 if state.ante >= 3 else 2)]
    kn_meta: Dict[str, Any] = {}
    u_shelf, shelf_dec = _solve_shelf_knapsack(
        state, u_stay, prim_hand, ns=ns, weak_victim=weak_victim, top_victims=top_victims_sh, out_meta=kn_meta
    )
    banned_ops_sh: set[str] = kn_meta.get("banned_op_ids", set())
    reserve_dc_10_sh: bool = bool(kn_meta.get("reserve_dc_10", False))
    dc_rt_sh: float = float(kn_meta.get("dc_rt", 0.0) or 0.0)
    dc_bb_sh: Optional[BlindInfo] = kn_meta.get("dc_bb")
    u_rr, rr_dec = _evaluate_voi_reroll(state, u_stay, prim_hand, shop_actions_taken=shop_actions_taken, ns=ns, weak_victim=voi_victim)

    if shelf_dec is not None:
        if rr_dec is not None:
            # Booster Packs and Vouchers persist across shop rerolls: a $0 free reroll is strictly dominant first,
            # EXCEPT when an affordable non-persistent shelf Joker/Planet/Tarot/Card would be wiped out by rerolling!
            if state.free_rerolls > 0 and shelf_dec.action in ("buy_booster", "buy_voucher"):
                best_wipe_du = 0.0
                best_wipe_dec: Optional[ShopDecision] = None
                fr_ops = _build_shelf_ops(state, prim_hand, top_victims=top_victims_sh)
                for fop in fr_ops:
                    if fop.op_id in banned_ops_sh or fop.kind in ("voucher", "sell_fodder", "sell_invis", "campfire_cycle"):
                        continue
                    if fop.kind == "swap_joker" and fop.sold_joker_idx:
                        sv_fr = _find_joker_by_op(state.jokers, fop.sold_joker_sort_id, fop.sold_joker_idx)
                        if sv_fr is not None and sv_fr.key == "j_chaos" and not sv_fr.debuff:
                            continue
                    fs1 = fop.apply_fn(state)
                    if fs1 is None:
                        continue
                    if (
                        reserve_dc_10_sh
                        and (int(fs1.money) - int(fs1.bankrupt_at)) < 10
                        and fop.kind not in ("hermit", "temp", "fool")
                        and not (fop.item is not None and fop.item.key in ("j_luchador", "j_mr_bones", "j_chicot"))
                    ):
                        p_fs1_dc = _eval_blind_survival(fs1, dc_rt_sh, prim_hand, boss_blind=dc_bb_sh, n_samples=4, is_ante8_final=(state.ante == 8))[0]
                        if p_fs1_dc < 0.82:
                            continue
                    du_fr = evaluate_state_utility(fs1, n_samples=ns) - u_stay
                    if fop.kind in ("buy_joker", "swap_joker") and fop.cand_joker is not None:
                        _, fr_role = JOKER_FUTURE_ROLES.get(fop.cand_joker.key, (6.0, "util"))
                        if fop.kind == "buy_joker":
                            req_fr_du = 0.03
                        else:
                            req_fr_du = 0.04 if (fr_role in ("xmult", "copier") or fop.cand_joker.edition == "polychrome") else 0.14
                    elif fop.kind in ("hermit", "temp", "fool"):
                        req_fr_du = 0.002
                    elif fop.kind == "planet" and (fop.planet_hand == prim_hand or state.has_joker("j_constellation")):
                        req_fr_du = 0.004
                    elif fop.kind in ("hold_tarot", "hold_cons", "spectral", "playing_card"):
                        req_fr_du = 0.008
                    else:
                        continue
                    if du_fr > max(req_fr_du, best_wipe_du):
                        best_wipe_du = du_fr
                        best_wipe_dec = fop.decision
                if best_wipe_dec is not None:
                    return best_wipe_dec
                return rr_dec
            is_free_econ_op = any(
                kw in (shelf_dec.reason or "")
                for kw in ("Hermit", "Temperance", "Fool", "Immolate", "Diet Cola", "Chaos")
            )
            # Never pay to reroll away a real positive-utility xMult/copier/econ/polychrome/bailout Joker,
            # a positive Buffoon Pack (cheaper per joker than reroll!), or a positive primary-hand Planet on the shelf!
            shelf_buy_item = None
            if shelf_dec.action in ("buy_joker", "buy_and_use") and shelf_dec.index is not None:
                shelf_buy_item = next((sj for sj in state.shop_jokers if sj.index == shelf_dec.index), None)
            elif shelf_dec.action == "sell_joker" and getattr(shelf_dec, "buy_after_sell_key", None):
                shelf_buy_item = next((sj for sj in state.shop_jokers if sj.key == shelf_dec.buy_after_sell_key), None)
            is_premier_shelf_take = False
            if (
                shelf_dec.action == "buy_voucher"
                and state.ante >= 8
                and any(
                    vk in (shelf_dec.reason or "")
                    for vk in ("v_grabber", "v_nacho_tong", "v_paint_brush", "v_palette", "v_wasteful", "v_recyclomancy", "v_antimatter")
                )
            ):
                # Never reroll away a combat Voucher (+1 Hand / +1 Hand Size / +1 Discard / +1 Joker Slot) in Ante 8!
                is_premier_shelf_take = True
            live_k_sh_take = {j.key for j in state.jokers if not j.debuff and not j.hidden}
            if shelf_buy_item is not None and (u_shelf - u_stay) >= 0.008:
                if shelf_buy_item.set == "Joker":
                    _, sb_role = JOKER_FUTURE_ROLES.get(shelf_buy_item.key, (6.0, "util"))
                    sb_is_syn_retrig = (
                        (shelf_buy_item.key == "j_sock_and_buskin" and bool(live_k_sh_take & {"j_photograph", "j_triboulet", "j_smiley", "j_scary_face"}))
                        or (shelf_buy_item.key == "j_hanging_chad" and (bool(live_k_sh_take & {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"}) or (state.ante <= 4 and _count_strong_xmult(state.jokers, prim_hand, state=state) <= 1)))
                        or (shelf_buy_item.key == "j_photograph" and bool(live_k_sh_take & {"j_hanging_chad", "j_sock_and_buskin"}))
                    )
                    if (
                        sb_role in ("xmult", "copier", "econ")
                        or sb_is_syn_retrig
                        or shelf_buy_item.edition == "polychrome"
                        or shelf_buy_item.key in ("j_luchador", "j_mr_bones")
                        or (shelf_buy_item.key == "j_invisible" and _count_strong_xmult(state.jokers, prim_hand, state=state) >= 1)
                        or (u_shelf - u_stay) >= 0.15
                        or (_next_blind_target(state)[0] == "Boss" and (u_shelf - u_stay) >= 0.075)
                    ):
                        is_premier_shelf_take = True
                elif shelf_dec.action == "buy_and_use" and shelf_buy_item.set == "Planet":
                    is_premier_shelf_take = True
                elif (
                    shelf_dec.action == "buy_joker"
                    and shelf_buy_item.key in ("c_justice", "c_chariot", "c_death", "c_hanged_man", "c_devil", "c_trance", "c_deja_vu")
                ):
                    # Never pay to reroll away a positive $3 Steel/Glass/Death/Hanged Man/Gold/Seal Tarot on the shelf!
                    is_premier_shelf_take = True
            elif (
                shelf_buy_item is not None
                and shelf_dec.action == "buy_and_use"
                and shelf_buy_item.set == "Planet"
                and (u_shelf - u_stay) >= 0.002
                and (PLANET_HAND_MAP.get(shelf_buy_item.key) == prim_hand or state.has_joker("j_constellation"))
            ):
                is_premier_shelf_take = True
            if (
                shelf_dec.action == "buy_booster"
                and "Standard" in (shelf_dec.reason or "")
                and state.has_joker("j_hologram")
                and (u_shelf - u_stay) >= 0.008
            ):
                # Never paid-reroll away guaranteed +0.25x/+0.50x Hologram Standard Packs (especially with Bootstraps/Brainstorm)!
                is_premier_shelf_take = True
            if (
                shelf_dec.action == "buy_booster"
                and "Arcana" in (shelf_dec.reason or "")
                and state.ante == 8
                and boss_key == "bl_final_vessel"
                and (u_shelf - u_stay) >= 0.008
                and sum(1 for c in state.full_deck if c.is_glass) < 2
            ):
                # Facing 600k Violet Vessel with <2 Glass cards: never paid-reroll away Arcana Packs hunting 2.0x Justice!
                is_premier_shelf_take = True
            is_pos_buffoon = (
                shelf_dec.action == "buy_booster"
                and "Buffoon" in (shelf_dec.reason or "")
                and (u_shelf - u_stay) >= 0.005
            )
            is_pos_pack = shelf_dec.action == "buy_booster" and any(
                pk in (shelf_dec.reason or "") for pk in ("Celestial", "Arcana", "Spectral", "Standard")
            )
            is_solid_shelf_up = (
                (
                    shelf_dec.action in ("buy_joker", "sell_joker")
                    and (u_shelf - u_stay) >= 0.035
                    and (
                        shelf_dec.action == "buy_joker"
                        or bool(getattr(shelf_dec, "buy_after_sell_key", None))
                    )
                )
                or (
                    shelf_dec.action == "buy_joker"
                    and (shelf_dec.reason or "").startswith("hold ")
                    and (u_shelf - u_stay) >= 0.010
                )
                or (shelf_dec.action == "buy_and_use" and (u_shelf - u_stay) >= 0.012)
            )
            shelf_cost_est = 0
            if shelf_dec.action in ("buy_joker", "buy_and_use") and shelf_dec.index is not None:
                for sj in state.shop_jokers:
                    if sj.index == shelf_dec.index:
                        shelf_cost_est = int(sj.cost)
                        break
            elif shelf_dec.action == "sell_joker" and getattr(shelf_dec, "buy_after_sell_key", None):
                sold_sc = next((int(j.sell_cost) for j in state.jokers if j.index == shelf_dec.index), 0)
                buy_c = next((int(sj.cost) for sj in state.shop_jokers if sj.key == shelf_dec.buy_after_sell_key), 5)
                shelf_cost_est = max(0, buy_c - sold_sc)
            can_reroll_after_joker = is_solid_shelf_up and (avail_cash - shelf_cost_est) >= int(state.reroll_cost)
            strong_xm_rr_cmp = _count_strong_xmult(state.jokers, prim_hand, state=state)
            low_pri_pack_hunt = (
                is_pos_pack
                and state.ante >= 5
                and strong_xm_rr_cmp < 2
                and not state.has_joker("j_campfire")
                and not ("Celestial" in (shelf_dec.reason or "") and (state.has_voucher("v_telescope") or state.has_joker("j_constellation")))
                and not ("Arcana" in (shelf_dec.reason or "") and state.has_joker("j_vampire"))
                and "Spectral" not in (shelf_dec.reason or "")
            )
            rr_edge_req = (
                0.085
                if is_solid_shelf_up
                else (
                    0.085
                    if low_pri_pack_hunt
                    else (0.14 if (is_pos_pack and (u_shelf - u_stay) >= 0.015) else (0.065 if is_pos_pack else 0.004))
                )
            )
            cheapest_pack_cost = min((int(b.cost) for b in state.shop_boosters if int(b.cost) > 0), default=4)
            eff_pack_floor = 10 if reserve_dc_10_sh else (0 if state.ante == 8 else min(20, _principal_floor(state)))
            if is_pos_pack and (u_shelf - u_stay) >= 0.015 and (avail_cash - int(state.reroll_cost) - cheapest_pack_cost) < eff_pack_floor:
                rr_edge_req = max(rr_edge_req, 0.18)
            pack_starved = is_pos_pack and (avail_cash - int(state.reroll_cost)) < cheapest_pack_cost
            if (
                not is_free_econ_op
                and not is_premier_shelf_take
                and not is_pos_buffoon
                and not pack_starved
                and not can_reroll_after_joker
                and shelf_dec.action in ("sell_joker", "buy_booster", "buy_joker", "buy_and_use")
                and u_rr > u_shelf + rr_edge_req
            ):
                # Paid reroll WIPES non-persistent shelf Jokers: if a pack/voucher/consumable beat a positive xMult/Copier/Polychrome/Bailout Joker
                # on the shelf and VOI reroll now overrides it, TAKE the shelf Joker instead of paying to delete it!
                if shelf_dec.action in ("buy_booster", "buy_voucher", "buy_and_use"):
                    wipe_ops_pr = _build_shelf_ops(state, prim_hand, top_victims=top_victims_sh)
                    best_pr_du = 0.0
                    best_pr_dec: Optional[ShopDecision] = None
                    for wop in wipe_ops_pr:
                        if wop.op_id in banned_ops_sh or wop.kind not in ("buy_joker", "swap_joker") or wop.cand_joker is None:
                            continue
                        _, w_role = JOKER_FUTURE_ROLES.get(wop.cand_joker.key, (6.0, "util"))
                        w_syn_retrig = (
                            (wop.cand_joker.key == "j_sock_and_buskin" and bool(live_k_sh_take & {"j_photograph", "j_triboulet", "j_smiley", "j_scary_face"}))
                            or (wop.cand_joker.key == "j_hanging_chad" and bool(live_k_sh_take & {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"}))
                            or (wop.cand_joker.key == "j_photograph" and bool(live_k_sh_take & {"j_hanging_chad", "j_sock_and_buskin"}))
                        )
                        is_hi_val_w = (
                            (w_role in ("xmult", "copier") and wop.cand_joker.key not in _WEAK_SOLO_XMULT_KEYS)
                            or (wop.cand_joker.key == "j_hanging_chad" and state.ante <= 4 and strong_xm_rr_cmp <= 1)
                            or w_syn_retrig
                            or wop.cand_joker.edition == "polychrome"
                            or wop.cand_joker.key in ("j_luchador", "j_mr_bones")
                            or (wop.cand_joker.key == "j_invisible" and strong_xm_rr_cmp >= 1)
                        )
                        if not is_hi_val_w:
                            continue
                        ws1 = wop.apply_fn(state)
                        if ws1 is None:
                            continue
                        if (
                            reserve_dc_10_sh
                            and (int(ws1.money) - int(ws1.bankrupt_at)) < 10
                            and wop.cand_joker.key not in ("j_luchador", "j_mr_bones", "j_chicot")
                        ):
                            p_ws1_dc = _eval_blind_survival(ws1, dc_rt_sh, prim_hand, boss_blind=dc_bb_sh, n_samples=4, is_ante8_final=(state.ante == 8))[0]
                            if p_ws1_dc < 0.82:
                                continue
                        w_du = evaluate_state_utility(ws1, n_samples=ns) - u_stay
                        req_w_pr = 0.004 if (strong_xm_rr_cmp == 0 or wop.cand_joker.key in ("j_constellation", "j_hologram", "j_vampire")) else 0.020
                        if w_du > max(req_w_pr, best_pr_du):
                            best_pr_du = w_du
                            best_pr_dec = wop.decision
                    if best_pr_dec is not None:
                        return best_pr_dec
                return rr_dec
        return shelf_dec

    if rr_dec is not None:
        if int(state.reroll_cost) > 0:
            wipe_ops_rr = _build_shelf_ops(state, prim_hand, top_victims=top_victims_sh)
            best_rr_du = 0.0
            best_rr_dec: Optional[ShopDecision] = None
            strong_xm_rr_w2 = _count_strong_xmult(state.jokers, prim_hand, state=state)
            for wop in wipe_ops_rr:
                if wop.op_id in banned_ops_sh or wop.kind not in ("buy_joker", "swap_joker") or wop.cand_joker is None:
                    continue
                _, w_role = JOKER_FUTURE_ROLES.get(wop.cand_joker.key, (6.0, "util"))
                live_k_rr_w = {j.key for j in state.jokers if not j.debuff and not j.hidden}
                w_syn_retrig2 = (
                    (wop.cand_joker.key == "j_sock_and_buskin" and bool(live_k_rr_w & {"j_photograph", "j_triboulet", "j_smiley", "j_scary_face"}))
                    or (wop.cand_joker.key == "j_hanging_chad" and bool(live_k_rr_w & {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"}))
                    or (wop.cand_joker.key == "j_photograph" and bool(live_k_rr_w & {"j_hanging_chad", "j_sock_and_buskin"}))
                )
                if not (
                    (w_role in ("xmult", "copier") and wop.cand_joker.key not in _WEAK_SOLO_XMULT_KEYS)
                    or (wop.cand_joker.key == "j_hanging_chad" and state.ante <= 4 and strong_xm_rr_w2 <= 1)
                    or w_syn_retrig2
                    or wop.cand_joker.edition == "polychrome"
                    or wop.cand_joker.key in ("j_luchador", "j_mr_bones")
                ):
                    continue
                ws1 = wop.apply_fn(state)
                if ws1 is None:
                    continue
                if (
                    reserve_dc_10_sh
                    and (int(ws1.money) - int(ws1.bankrupt_at)) < 10
                    and wop.cand_joker.key not in ("j_luchador", "j_mr_bones", "j_chicot")
                ):
                    p_ws1_dc = _eval_blind_survival(ws1, dc_rt_sh, prim_hand, boss_blind=dc_bb_sh, n_samples=4, is_ante8_final=(state.ante == 8))[0]
                    if p_ws1_dc < 0.82:
                        continue
                w_du = evaluate_state_utility(ws1, n_samples=ns) - u_stay
                req_w_rr = 0.004 if (strong_xm_rr_w2 == 0 or wop.cand_joker.key in ("j_constellation", "j_hologram", "j_vampire")) else 0.045
                if w_du > max(req_w_rr, best_rr_du):
                    best_rr_du = w_du
                    best_rr_dec = wop.decision
            if best_rr_dec is not None:
                return best_rr_dec
        return rr_dec

    return ShopDecision(action="next_round", reason="leave shop")


def choose_ante8_boss_shop_override(
    state: GameState,
    shop_actions_taken: int = 0,
) -> Optional[ShopDecision]:
    """Delegate Ante 8 pre-Boss override directly to the unified `solve_shop` utility planner."""
    if state.ante != 8 or _next_blind_target(state)[0] != "Boss" or shop_actions_taken >= 32:
        return None
    dec = solve_shop(state, shop_actions_taken=shop_actions_taken)
    return None if dec.action == "next_round" else dec


def _find_luchador_sell_index(state: GameState) -> Optional[int]:
    """Return 1-based index of j_luchador to sell to disable the active Boss Blind, or None."""
    if not state.effective_blind_active():
        return None
    bname = state.blind.name
    bkey = state.blind.key

    luch_idx: Optional[int] = None
    for j in state.jokers:
        if not j.hidden and not j.debuff and not j.eternal and j.can_sell and j.key == "j_luchador":
            luch_idx = j.index
            break
    if luch_idx is None and (bkey == "bl_final_acorn" or bname == "Amber Acorn") and getattr(state, "known_jokers", None):
        known_luchs = [
            kj for kj in state.known_jokers
            if kj.key == "j_luchador" and not kj.debuff and not kj.eternal and kj.can_sell
        ]
        for kj in known_luchs:
            sig = (kj.edition, int(kj.sell_cost), bool(kj.eternal), bool(kj.perishable), bool(kj.rental))
            matches = [
                j for j in state.jokers
                if not j.debuff
                and not j.eternal
                and (j.can_sell or not j.eternal)
                and (j.edition, int(j.sell_cost), bool(j.eternal), bool(j.perishable), bool(j.rental)) == sig
            ]
            if len(matches) == 1:
                luch_idx = matches[0].index
                break
    if luch_idx is None:
        return None

    worth_disabling = bname in (
        "The Plant", "The Flint", "The Needle", "Violet Vessel", "The Wall",
        "The Eye", "The Mouth", "Verdant Leaf", "Crimson Heart", "Amber Acorn",
        "The Water", "The Psychic",
    )
    if not worth_disabling and bname == "The Ox" and int(state.money) >= 8:
        worth_disabling = True
    if not worth_disabling:
        prim_h, dom_suit = infer_primary_hand_and_suit(state)
        debuff_suit = state.blind.debuff.get("suit")
        if debuff_suit and debuff_suit == dom_suit:
            worth_disabling = True
        else:
            rem_tgt = max(1.0, float(state.blind.chips_needed) - float(state.chips))
            p_keep, _, mean_keep, _ = simulate_blind_survival_prob(
                state, state.jokers, rem_tgt, prim_h, _XMULT_KEYS, _MULT_KEYS,
                n_samples=6, boss_blind=state.blind,
            )
            st_sold = copy.copy(state)
            st_sold.blind = copy.copy(state.blind)
            st_sold.blind.disabled = True
            if state.full_deck:
                clean_deck = []
                for cd in state.full_deck:
                    cc = copy.copy(cd)
                    cc.debuff = False
                    clean_deck.append(cc)
                st_sold.full_deck = clean_deck
            j_sold = [j for j in state.jokers if j.index != luch_idx]
            p_sold, _, mean_sold, _ = simulate_blind_survival_prob(
                st_sold, j_sold, rem_tgt, prim_h, _XMULT_KEYS, _MULT_KEYS,
                n_samples=6, boss_blind=None,
            )
            worth_disabling = (p_sold > p_keep + 1e-4) or (p_keep < 0.99 and mean_sold > mean_keep * 1.03)
    return luch_idx if worth_disabling else None


def _find_plant_pareidolia_sell_index(state: GameState) -> Optional[int]:
    """Return 1-based index of j_pareidolia to sell on The Plant / The Mark, or None."""
    if not state.effective_blind_active():
        return None
    is_plant = state.blind.key == "bl_plant" or state.blind.name == "The Plant"
    is_mark = state.blind.key == "bl_mark" or state.blind.name == "The Mark"
    if not is_plant and not is_mark:
        return None
    if is_mark:
        # On The Mark, Pareidolia flips 100% of drawn cards face-down; sell Pareidolia if deck needs visible ranks/suits!
        needs_vis = (
            state.has_joker("j_blackboard")
            or state.has_joker("j_card_sharp")
            or state.has_joker("j_duo")
            or state.has_joker("j_trio")
            or state.has_joker("j_family")
            or state.has_joker("j_trousers")
            or sum(1 for c in state.hand if c.hidden) >= max(4, len(state.hand) - 1)
        )
        if not needs_vis:
            return None
    for j in state.jokers:
        if not j.hidden and not j.eternal and j.can_sell and j.key == "j_pareidolia":
            return j.index
    return None
