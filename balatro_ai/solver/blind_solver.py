"""Blind select, skip tag, and Boss reroll solver (Layer 6)."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

from balatro_ai.engine.cards import BlindInfo, GameState, JokerCard, base_blind_amount
from balatro_ai.engine.joker_metadata import (
    ROLE_MULT_KEYS as _MULT_KEYS,
    ROLE_XMULT_KEYS as _XMULT_KEYS,
    ROUND_SCALER_JOKER_KEYS as _ROUND_SCALER_JOKERS,
)
from balatro_ai.solver.archetype import infer_primary_hand_and_suit
from balatro_ai.solver.deck_sim import simulate_blind_survival_prob
from balatro_ai.solver.state_eval import (
    _active_boss_key,
    _clone_state_with_mods,
    _count_strong_xmult,
    _eval_ante8_showdown_mixture,
    _eval_blind_survival,
    _expected_joker_econ_per_round,
    _joker_raw_xmult,
    _next_blind_target,
    _project_state_to_ante8,
    _raw_boss_target,
    _should_reroll_boss_common,
    evaluate_state_utility,
)


@dataclass
class BlindDecision:
    action: str  # "select_blind", "skip_blind", "reroll_boss"
    reason: str = ""


def _is_counter_boss(state: GameState, boss_key: str) -> bool:
    """Return True if rerolling `boss_key` improves survival against this Ante's Boss."""
    if not boss_key or state.has_joker("j_chicot"):
        return False
    prim_hand, dom_suit = infer_primary_hand_and_suit(state)
    raw_boss_tgt = _raw_boss_target(state)
    boss_blind = BlindInfo(name=boss_key, key=boss_key, chips_needed=int(raw_boss_tgt), boss=True, disabled=False, debuff={})
    p_cur, mean_cur, _ = _eval_blind_survival(
        state, raw_boss_tgt, prim_hand, boss_blind=boss_blind, n_samples=8, is_ante8_final=(state.ante == 8)
    )
    if boss_key == "bl_final_vessel":
        return mean_cur < raw_boss_tgt * 1.50 or p_cur < 0.96

    rerolled_st = _clone_state_with_mods(state, state.jokers, money=max(0, int(state.money) - 10), vouchers=state.vouchers)
    rerolled_st.boss_rerolled = True
    if state.ante == 8:
        p_alt, mean_alt, _, alt_tgt = _eval_ante8_showdown_mixture(
            rerolled_st, prim_hand, ns=8, known_a8_boss_key="", exclude_boss_key=boss_key, use_real_heart=True, allow_luchador_a8=True
        )
    else:
        alt_tgt = float(base_blind_amount(state.ante, state.stake)) * (4.0 if state.deck == "b_plasma" else 2.0)
        # Realistic Boss pool: mild Bosses carry ~8% attrition overhead (suit/pillar/arm), plus lethal Bosses!
        p_van, mean_van, _ = _eval_blind_survival(
            rerolled_st, alt_tgt * 1.08, prim_hand, boss_blind=None, n_samples=6, is_ante8_final=False
        )
        alt_parts: List[Tuple[float, float, float]] = [(0.36, p_van, mean_van)]
        if state.ante >= 2 and boss_key != "bl_wall":
            bb_wall = BlindInfo(name="The Wall", key="bl_wall", chips_needed=int(alt_tgt * 2.0), boss=True, disabled=False, debuff={})
            pw, mw, _ = _eval_blind_survival(rerolled_st, alt_tgt * 2.0, prim_hand, boss_blind=bb_wall, n_samples=4, is_ante8_final=False)
            alt_parts.append((0.10, pw, mw * 0.5))
        if state.ante >= 3 and boss_key != "bl_eye":
            bb_eye = BlindInfo(name="The Eye", key="bl_eye", chips_needed=int(alt_tgt), boss=True, disabled=False, debuff={})
            pe, me, _ = _eval_blind_survival(rerolled_st, alt_tgt, prim_hand, boss_blind=bb_eye, n_samples=4, is_ante8_final=False)
            alt_parts.append((0.10, pe, me))
        if state.ante >= 2 and boss_key != "bl_water":
            bb_wat = BlindInfo(name="The Water", key="bl_water", chips_needed=int(alt_tgt), boss=True, disabled=False, debuff={})
            pwt, mwt, _ = _eval_blind_survival(rerolled_st, alt_tgt, prim_hand, boss_blind=bb_wat, n_samples=4, is_ante8_final=False)
            alt_parts.append((0.09, pwt, mwt))
        if state.ante >= 2 and boss_key != "bl_needle":
            bb_ndl = BlindInfo(name="The Needle", key="bl_needle", chips_needed=int(alt_tgt * 0.5), boss=True, disabled=False, debuff={})
            pnd, mnd, _ = _eval_blind_survival(rerolled_st, alt_tgt * 0.5, prim_hand, boss_blind=bb_ndl, n_samples=4, is_ante8_final=False)
            alt_parts.append((0.09, pnd, mnd * 2.0))
        if state.ante >= 2 and boss_key != "bl_flint":
            bb_flt = BlindInfo(name="The Flint", key="bl_flint", chips_needed=int(alt_tgt), boss=True, disabled=False, debuff={})
            pfl, mfl, _ = _eval_blind_survival(rerolled_st, alt_tgt, prim_hand, boss_blind=bb_flt, n_samples=4, is_ante8_final=False)
            alt_parts.append((0.07, pfl, mfl))
        if state.ante >= 1 and boss_key != "bl_hook":
            bb_hk = BlindInfo(name="The Hook", key="bl_hook", chips_needed=int(alt_tgt), boss=True, disabled=False, debuff={})
            phk, mhk, _ = _eval_blind_survival(rerolled_st, alt_tgt, prim_hand, boss_blind=bb_hk, n_samples=4, is_ante8_final=False)
            alt_parts.append((0.07, phk, mhk))
        if state.ante >= 4 and boss_key != "bl_plant":
            bb_plt = BlindInfo(name="The Plant", key="bl_plant", chips_needed=int(alt_tgt), boss=True, disabled=False, debuff={})
            ppl, mpl, _ = _eval_blind_survival(rerolled_st, alt_tgt, prim_hand, boss_blind=bb_plt, n_samples=4, is_ante8_final=False)
            alt_parts.append((0.06, ppl, mpl))
        if state.ante >= 4 and boss_key != "bl_mark":
            bb_mk = BlindInfo(name="The Mark", key="bl_mark", chips_needed=int(alt_tgt), boss=True, disabled=False, debuff={})
            pmk, mmk, _ = _eval_blind_survival(rerolled_st, alt_tgt, prim_hand, boss_blind=bb_mk, n_samples=4, is_ante8_final=False)
            alt_parts.append((0.06, pmk, mmk))
        owned_cb_keys = {j.key for j in rerolled_st.jokers if not j.debuff and not j.hidden}
        suit_hazards: set[str] = set()
        if owned_cb_keys & {"j_onyx_agate", "j_gluttenous_joker", "j_gluttonous_joker", "j_blackboard", "j_seeing_double"}:
            suit_hazards.add("bl_club")
        if owned_cb_keys & {"j_arrowhead", "j_wrathful_joker", "j_blackboard"}:
            suit_hazards.add("bl_goad")
        if owned_cb_keys & {"j_bloodstone", "j_lusty_joker"}:
            suit_hazards.add("bl_head")
        if owned_cb_keys & {"j_greedy_joker", "j_rough_gem"}:
            suit_hazards.add("bl_window")
        if prim_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five") or "j_ancient" in owned_cb_keys:
            dom_map_cb = {"Clubs": "bl_club", "Spades": "bl_goad", "Hearts": "bl_head", "Diamonds": "bl_window"}
            if dom_suit in dom_map_cb:
                suit_hazards.add(dom_map_cb[dom_suit])
        for sb_k in sorted(suit_hazards):
            if sb_k != boss_key:
                bb_suit = BlindInfo(name=sb_k, key=sb_k, chips_needed=int(alt_tgt), boss=True, disabled=False, debuff={})
                psb, msb, _ = _eval_blind_survival(rerolled_st, alt_tgt, prim_hand, boss_blind=bb_suit, n_samples=4, is_ante8_final=False)
                alt_parts.append((0.06, psb, msb))
        w_sum_alt = sum(w for w, _, _ in alt_parts)
        p_alt = sum(w * pa for w, pa, _ in alt_parts) / w_sum_alt
        mean_alt = sum(w * ma for w, _, ma in alt_parts) / w_sum_alt
    most_played_ox_cb = str((state.targets or {}).get("most_played_poker_hand") or "") or (
        max(state.hands.items(), key=lambda kv: kv[1].played)[0] if state.hands else ""
    )
    avail_cb = int(state.money) - int(state.bankrupt_at)
    has_cash_sc_cb = state.has_joker("j_bootstraps") or state.has_joker("j_bull")
    ox_hits_cb = (
        most_played_ox_cb == prim_hand
        or (state.has_joker("j_burglar") and most_played_ox_cb in ("High Card", "Pair") and prim_hand in ("High Card", "Pair", "Two Pair"))
    )
    ox_w = state.ante >= 3 and boss_key == "bl_ox" and ox_hits_cb and avail_cb >= (15 if has_cash_sc_cb else 22)
    return _should_reroll_boss_common(
        state, prim_hand, boss_key, p_cur, mean_cur, raw_boss_tgt, p_alt, mean_alt, alt_tgt, avail_cb, ox_w
    )


def _evaluate_blind_skip_utility_delta(state: GameState, slot: str, tag_key: str, prim_hand: str, ns: int) -> Tuple[float, float]:
    """Return `(u_skip - u_play, p_next_after_skip)` on the unified `U(s)` scale."""
    next_slot = "Big" if slot == "Small" else "Boss"
    boss_key = str((state.blind_choices.get("Boss") or {}).get("key") or "")
    raw_boss_tgt = _raw_boss_target(state)
    generic_boss_tgt = float(base_blind_amount(state.ante, state.stake)) * (4.0 if state.deck == "b_plasma" else 2.0)
    is_tag_boss = (tag_key == "tag_boss")
    # Rerolled non-Ante-8 Boss carries ~20% risk of rolling The Wall/Water/Needle/counter instead of a vanilla 2x blind.
    rerolled_boss_tgt = generic_boss_tgt * 1.15
    next_after_skip_tgt = (
        (rerolled_boss_tgt if is_tag_boss else raw_boss_tgt)
        if next_slot == "Boss"
        else float((state.blind_choices.get("Big") or {}).get("chips_needed") or _next_blind_target(state)[1])
    )
    boss_blind = (
        BlindInfo(name=boss_key, key=boss_key, chips_needed=int(raw_boss_tgt), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
        if (next_slot == "Boss" and boss_key and not is_tag_boss)
        else None
    )
    if state.ante == 8 and next_slot == "Boss" and is_tag_boss:
        p_after_skip, _, _, _ = _eval_ante8_showdown_mixture(
            state, prim_hand, ns, known_a8_boss_key="", exclude_boss_key=boss_key, use_real_heart=True, allow_luchador_a8=True
        )
    else:
        p_after_skip, _, _ = _eval_blind_survival(
            state, next_after_skip_tgt, prim_hand, boss_blind=boss_blind, n_samples=ns, is_ante8_final=(state.ante == 8 and next_slot == "Boss")
        )
    if is_tag_boss and boss_key:
        cur_boss_b = BlindInfo(name=boss_key, key=boss_key, chips_needed=int(raw_boss_tgt), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
        p_cur_boss_tb, _, _ = _eval_blind_survival(
            state, raw_boss_tgt, prim_hand, boss_blind=cur_boss_b, n_samples=ns, is_ante8_final=(state.ante == 8)
        )
        # Never skip a shop for tag_boss in Ante < 8 unless the Boss is an unwinnable structural counter-boss and reroll survival is strong!
        if state.ante < 8:
            small_premature_tb = (
                slot == "Small"
                and state.stake >= 3
                and state.ante >= 3
                and (boss_key in ("bl_flint", "bl_wall") or p_cur_boss_tb >= 0.10)
            )
            if (
                small_premature_tb
                or not _is_counter_boss(state, boss_key)
                or p_cur_boss_tb >= 0.25
                or p_after_skip < max(0.65, p_cur_boss_tb + 0.28)
            ):
                return -0.50, p_after_skip
        if state.ante == 8:
            p_reroll_a8_tb = (
                p_after_skip
                if next_slot == "Boss"
                else _eval_ante8_showdown_mixture(
                    state, prim_hand, ns, known_a8_boss_key="", exclude_boss_key=boss_key, use_real_heart=True, allow_luchador_a8=True
                )[0]
            )
            # On Ante 8, rerolling any non-Vessel Boss carries 25% Violet Vessel (600k) instant-death risk AND sacrifices an Ante 8 shop!
            has_rechargeable_cf_a8 = state.has_joker("j_campfire") and int(state.money) >= 8 and slot == "Big"
            if boss_key != "bl_final_vessel" and (
                has_rechargeable_cf_a8
                or p_cur_boss_tb >= 0.15
                or p_reroll_a8_tb <= p_cur_boss_tb + 0.25
            ):
                return -0.50, p_after_skip
            if p_cur_boss_tb >= 0.72 or p_reroll_a8_tb <= p_cur_boss_tb + 0.15:
                return -0.50, p_after_skip
        else:
            boss_req_p = 0.45 if (slot == "Small" and state.ante <= 7 and not _is_counter_boss(state, boss_key)) else 0.72
            if p_cur_boss_tb >= boss_req_p or (next_slot == "Boss" and p_after_skip <= p_cur_boss_tb + 0.15):
                return -0.50, p_after_skip

    _, cur_slot_tgt = _next_blind_target(state)
    _, exp_saved_hands, _, _ = simulate_blind_survival_prob(
        state, state.jokers, cur_slot_tgt, prim_hand, _XMULT_KEYS, _MULT_KEYS, n_samples=ns
    )
    vset = set(state.vouchers)
    eff_cap = 0 if state.deck == "b_green" else (100 if "v_money_tree" in vset else (50 if "v_seed_money" in vset else int(state.interest_cap or 25)))
    interest_mult = 1 + sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
    interest = 0.0 if state.deck == "b_green" else float(min(eff_cap // 5, max(0, int(state.money)) // 5) * interest_mult)
    base_blind_dollars = 0.0 if state.deck == "b_green" else ((3.0 if state.stake == 1 else 0.0) if slot == "Small" else 4.0)
    hand_dollars = (2.0 if state.deck == "b_green" else 1.0) * max(1.0, exp_saved_hands)
    econ_j = sum(_expected_joker_econ_per_round(j, state, prim_hand) for j in state.jokers)
    rent_j = 3.0 * sum(1 for j in state.jokers if not j.hidden and j.rental)
    net_round_cash = base_blind_dollars + hand_dollars + interest + econ_j - rent_j

    s_play_1, _, _ = _project_state_to_ante8(state, prim_hand, dev_rounds=1, shops_left=1)
    s_play = _clone_state_with_mods(
        state,
        s_play_1.jokers,
        money=max(0, int(round(float(state.money) + net_round_cash))),
        vouchers=state.vouchers,
    )
    s_play.hands = s_play_1.hands
    s_play.tarots_used = s_play_1.tarots_used
    s_play.blind_on_deck = next_slot
    s_play.blind_choices = {k: (dict(v) if isinstance(v, dict) else v) for k, v in state.blind_choices.items()}
    if slot in s_play.blind_choices and isinstance(s_play.blind_choices[slot], dict):
        s_play.blind_choices[slot]["state"] = "Defeated"
    if next_slot in s_play.blind_choices and isinstance(s_play.blind_choices[next_slot], dict):
        s_play.blind_choices[next_slot]["state"] = "Select"

    open_slots = max(0, int(state.joker_slots) - len(state.jokers))
    shop_clean = 1.0 if state.stake <= 3 else (0.72 if state.stake <= 6 else 0.48)
    if state.ante == 1 and open_slots >= 2:
        wallet_voi = 0.28 if int(s_play.money) >= 18 else (0.16 if int(s_play.money) >= 12 else 0.08)
        shop_visit_voi = wallet_voi * shop_clean
    else:
        booster_voi = 0.12 if int(s_play.money) >= 16 else 0.05
        shop_visit_voi = 0.09 * shop_clean + booster_voi
    _shop_scaler_keys = {
        "j_hologram", "j_constellation", "j_vampire", "j_red_card", "j_flash", "j_lucky_cat", "j_fortune_teller",
    }
    n_scalers = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key in _ROUND_SCALER_JOKERS)
    n_shop_scalers = sum(
        1 for j in state.jokers
        if not j.debuff and not j.hidden and j.key in _shop_scaler_keys and j.key not in _ROUND_SCALER_JOKERS
    )
    scaler_bonus = 0.28 * min(2, n_scalers) + 0.18 * min(2, n_shop_scalers)
    u_play = evaluate_state_utility(s_play, n_samples=ns) + shop_visit_voi + scaler_bonus

    mult_tags = 1 + sum(1 for t in (state.tags or []) if t == "tag_double")
    skip_jokers = [copy.copy(j) for j in state.jokers]
    for j in skip_jokers:
        j.ability = copy.deepcopy(j.ability) if isinstance(j.ability, dict) else {}
        if not j.debuff and j.key == "j_throwback":
            j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or (1.0 + 0.25 * state.skips))) + 0.25

    tag_cash = 0
    tag_lv_deltas: Optional[dict[str, int]] = None
    tag_extra_u = 0.0
    if (
        state.has_joker("j_throwback")
        and state.ante >= 2
        and tag_key not in ("tag_investment", "tag_economy", "tag_negative", "tag_boss")
    ):
        # Never let Throwback +0.25x skip 3+ shops for weak tags (Meteor/Skip/Standard) and starve 2+xMult scaling!
        tag_extra_u -= 0.14
    sticker_survival = 0.42 if state.stake >= 7 else (0.68 if state.stake >= 4 else 1.0)

    strong_xm_skip = _count_strong_xmult(state.jokers, prim_hand, state=state)
    if tag_key == "tag_investment":
        if state.ante == 1 and slot == "Big" and state.stake >= 3 and mult_tags == 1:
            return -0.50, p_after_skip
        if state.ante == 2 and slot == "Small" and state.stake >= 2 and len(state.jokers) >= 1:
            # On Red/Green+ Stake, Small Blind pays $0 base blind reward, while Investment Tag pays +$25 after Boss Blind!
            tag_cash = int(round(20.0 * mult_tags))
            if state.stake < 3 or (int(state.money) < 12 and n_scalers == 0):
                tag_extra_u += (0.12 if state.stake >= 3 else 0.18) * mult_tags
            elif state.stake >= 3 and (int(state.money) >= 15 or n_scalers >= 1):
                tag_extra_u -= 0.12
        elif state.ante <= 5:
            # Investment Tag pays $25 AFTER Boss Blind (earns $0 extra interest on Big & Boss Blinds -> ~$18 pre-Big PV)
            tag_cash = int(round(18.0 * mult_tags))
            if state.ante >= 3 and state.stake >= 3 and mult_tags == 1 and (strong_xm_skip < 2 or int(state.money) >= 20):
                tag_extra_u -= 0.28
        elif state.ante <= 7:
            tag_cash = int(round((16.0 if state.ante == 6 else 13.0) * mult_tags))
            if state.stake >= 3 and mult_tags == 1 and (strong_xm_skip < 2 or int(state.money) >= 20):
                tag_extra_u -= 0.28
    elif tag_key == "tag_economy":
        tag_cash = min(40, max(0, int(state.money))) * mult_tags
        if state.ante == 1 and slot == "Small" and len(state.jokers) == 0:
            # Never skip A1 Small naked on Yellow Deck for Economy Tag: skipping Shop 1 risks instant A1 Big wipe!
            tag_extra_u -= 0.28
        elif state.ante >= 2 and tag_cash < (22 if state.stake >= 3 else 18):
            tag_extra_u -= 0.28 if state.stake >= 3 else 0.24
        elif state.ante >= 3 and state.stake >= 3 and strong_xm_skip == 0 and int(state.money) >= 18:
            tag_extra_u -= 0.24
    elif tag_key == "tag_handy":
        tag_cash = max(0, int(state.total_hands_played)) * mult_tags
    elif tag_key == "tag_skip":
        tag_cash = 5 * (int(state.skips) + 1) * mult_tags
    elif tag_key == "tag_garbage":
        raw_unused = state.raw.get("unused_discards") if isinstance(state.raw, dict) else None
        est_garbage = int(raw_unused) if isinstance(raw_unused, (int, float)) else max(2, int(state.round or 1) * (1 if state.has_joker("j_burglar") else 2))
        if state.ante >= 5:
            tag_cash = min(25, max(0, est_garbage)) * mult_tags
            if tag_cash < 20 or strong_xm_skip <= 1:
                tag_extra_u -= 0.10
        else:
            tag_cash = min(12, max(0, est_garbage)) * mult_tags
            tag_extra_u -= 0.08
    elif tag_key == "tag_coupon":
        if state.ante <= 5:
            # Coupon Tag gives free items in the NEXT shop (0 interest earned on Big Blind; ~1/3 of shop items are junk).
            tag_cash = int(round((11.0 if state.ante == 1 else 10.0) * (0.85 if state.stake >= 7 else 1.0)))
            if state.ante == 1 and slot == "Small" and state.stake >= 5:
                tag_extra_u += 0.24
            elif state.ante == 1 and slot == "Small" and state.stake >= 2 and int(state.money) < 12:
                tag_extra_u += 0.14
            elif state.ante == 1 and (slot != "Small" or state.stake == 1):
                tag_extra_u -= 0.18
    elif tag_key == "tag_buffoon":
        if open_slots >= 1 and state.ante == 1:
            rep_b = JokerCard(index=99, key="j_abstract", name="Abstract Joker", rarity=1, sell_cost=2)
            skip_jokers.append(rep_b)
            tag_extra_u += 0.22 * mult_tags
        elif open_slots >= 1:
            tag_extra_u += 0.04 * mult_tags
    elif tag_key == "tag_polychrome":
        # Edition tags fire in the shop AFTER the next blind — never credit them before the upcoming blind!
        if open_slots >= 1 and state.ante == 1 and slot == "Small" and (state.stake >= 5 or (state.stake >= 2 and int(state.money) < 12)):
            tag_extra_u += 0.38 if state.stake >= 5 else 0.24
        else:
            tag_extra_u -= 0.15
    elif tag_key == "tag_holo":
        if open_slots >= 1 and state.ante == 1 and slot == "Small" and (state.stake >= 5 or (state.stake >= 2 and int(state.money) < 12)):
            tag_extra_u += 0.36 if state.stake >= 5 else 0.22
        else:
            tag_extra_u -= 0.15
    elif tag_key == "tag_foil":
        if open_slots >= 1 and state.ante == 1 and slot == "Small" and 2 <= state.stake <= 4 and int(state.money) < 12:
            tag_extra_u += 0.16
        else:
            tag_extra_u -= 0.18
    elif tag_key == "tag_rare":
        if open_slots >= 1 and state.ante == 1 and slot == "Small" and 2 <= state.stake <= 4 and int(state.money) < 12:
            tag_extra_u += 0.22
        elif 4 <= state.ante <= 7 and strong_xm_skip < 2:
            tag_extra_u += (0.12 if open_slots >= 1 else 0.04) * sticker_survival * mult_tags
        else:
            tag_extra_u -= 0.18
    elif tag_key == "tag_charm":
        if state.ante == 1 and slot == "Small" and 2 <= state.stake <= 4 and int(state.money) < 12:
            tag_cash = 4
            tag_extra_u += 0.04
        elif 4 <= state.ante <= 7:
            tag_extra_u += (0.08 if len(state.consumables) < state.consumable_slots else 0.04) * mult_tags
        else:
            tag_extra_u -= 0.10
    elif tag_key == "tag_ethereal":
        bs_skip = sum(1 for c in state.full_deck if c.seal == "Blue")
        if 2 <= state.ante <= 7:
            tag_extra_u += (0.14 if (open_slots >= 1 or bs_skip == 0) else 0.08) * mult_tags
        else:
            tag_extra_u -= 0.10
    elif tag_key == "tag_top_up" and state.ante == 1 and slot == "Small" and 2 <= state.stake <= 4 and int(state.money) < 12:
        tag_cash = 4
        tag_extra_u += 0.04
    elif tag_key == "tag_negative":
        if state.ante >= 2 and len(state.jokers) >= max(4, state.joker_slots - 1):
            tag_extra_u += 0.16 * sticker_survival * mult_tags
        else:
            tag_extra_u -= 0.12
    elif tag_key == "tag_orbital":
        if (
            state.stake >= 3
            and mult_tags == 1
            and not state.has_joker("j_throwback")
            and strong_xm_skip <= 1
            and int(state.money) >= 30
            and state.ante <= 6
        ):
            return -0.50, p_after_skip
        cur_choice_orb = state.blind_choices.get(slot) or {}
        orb_hand = str(cur_choice_orb.get("orbital_hand") or "") if isinstance(cur_choice_orb, dict) else ""
        if orb_hand:
            unfixed_5card_orb = (
                orb_hand != prim_hand
                and orb_hand in ("Flush", "Straight", "Three of a Kind", "Four of a Kind", "Full House", "Straight Flush")
                and state.deck != "b_checkered"
                and not state.has_joker("j_smeared")
                and not state.has_joker("j_four_fingers")
            )
            if unfixed_5card_orb and state.stake >= 3:
                return -0.50, p_after_skip
            tag_lv_deltas = {orb_hand: 3 * mult_tags}
            if orb_hand != prim_hand:
                tag_extra_u -= 0.22 if unfixed_5card_orb else 0.08
            elif state.stake >= 3 and mult_tags == 1 and not state.has_joker("j_throwback") and strong_xm_skip <= 1 and (int(state.money) >= 22 or slot == "Big" or int(state.skips) >= 1):
                tag_extra_u -= 0.20
        else:
            tag_extra_u += 0.04 * mult_tags
    elif tag_key == "tag_boss":
        has_v_rr = (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon")) and (
            not state.boss_rerolled or state.has_voucher("v_retcon")
        ) and (int(state.money) - int(state.bankrupt_at)) >= 10
        tag_extra_u += -0.20 if has_v_rr else 0.0
    else:
        tag_extra_u -= 0.20

    s_skip = _clone_state_with_mods(
        state,
        skip_jokers,
        money=int(state.money) + tag_cash,
        vouchers=state.vouchers,
        hand_lv_deltas=tag_lv_deltas,
    )
    s_skip.skips = int(state.skips) + 1
    s_skip.blind_on_deck = next_slot
    s_skip.blind_choices = {k: (dict(v) if isinstance(v, dict) else v) for k, v in state.blind_choices.items()}
    if slot in s_skip.blind_choices and isinstance(s_skip.blind_choices[slot], dict):
        s_skip.blind_choices[slot]["state"] = "Skipped"
    if next_slot in s_skip.blind_choices and isinstance(s_skip.blind_choices[next_slot], dict):
        s_skip.blind_choices[next_slot]["state"] = "Select"
    if tag_key == "tag_boss":
        s_skip.blind_choices["Boss"] = {
            "key": "",
            "name": "Boss Blind",
            "state": "Select" if next_slot == "Boss" else "Upcoming",
            "chips_needed": int(rerolled_boss_tgt),
        }

    u_skip = evaluate_state_utility(s_skip, n_samples=ns) + tag_extra_u
    return float(u_skip - u_play), p_after_skip


def solve_blind_select(state: GameState) -> BlindDecision:
    boss_dict = state.blind_choices.get("Boss") or {}
    boss_key = str(boss_dict.get("key") or "")
    has_reroll = state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon")
    avail_cash = int(state.money) - int(state.bankrupt_at)
    if (
        has_reroll
        and (not state.boss_rerolled or state.has_voucher("v_retcon"))
        and avail_cash >= 10
        and _is_counter_boss(state, boss_key)
    ):
        eff_cap_bs = 0 if state.deck == "b_green" else (
            100 if state.has_voucher("v_money_tree") else (50 if state.has_voucher("v_seed_money") else int(state.interest_cap or 25))
        )
        zero_interest_loss_a8 = (
            state.ante >= 8
            and boss_key == "bl_final_vessel"
            and (avail_cash - 10) >= max(20, min(25, eff_cap_bs))
        )
        if state.blind_on_deck == "Boss" or zero_interest_loss_a8:
            return BlindDecision(action="reroll_boss", reason=f"reroll counter boss {boss_key}")

    if state.blind_on_deck in ("Small", "Big"):
        slot = state.blind_on_deck
        choice = state.blind_choices.get(slot) or {}
        tag_key = str(choice.get("tag_key") or "")
        if tag_key:
            prim_hand, _ = infer_primary_hand_and_suit(state)
            can_voucher_reroll = has_reroll and (not state.boss_rerolled or state.has_voucher("v_retcon")) and avail_cash >= 10
            if state.ante >= 8 and not (tag_key == "tag_boss" and not can_voucher_reroll):
                return BlindDecision(action="select_blind", reason=f"play {slot}")

            small_already_skipped = (state.blind_choices.get("Small") or {}).get("state") == "Skipped"
            if small_already_skipped and not state.has_joker("j_throwback") and tag_key != "tag_boss":
                return BlindDecision(action="select_blind", reason=f"play {slot} (avoid double skip)")

            fast_env = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
            ns = 2 if fast_env else 4
            du_skip, p_after_skip = _evaluate_blind_skip_utility_delta(state, slot, tag_key, prim_hand, ns=ns)
            if tag_key == "tag_boss":
                min_safe_p = 0.25 if state.ante >= 8 else 0.65
            elif state.ante == 1 and slot == "Small":
                min_safe_p = 0.78 if (2 <= state.stake <= 4 and tag_key not in ("tag_buffoon", "tag_investment")) else 0.55
            else:
                min_safe_p = 0.94 if small_already_skipped else 0.88
            req_du_skip = (
                0.12
                if (state.ante >= 4 and state.stake >= 3 and tag_key not in ("tag_boss", "tag_negative") and not state.has_joker("j_throwback"))
                else (
                    0.09
                    if (state.ante >= 4 and tag_key not in ("tag_boss", "tag_negative"))
                    else (
                        0.09
                        if (state.stake >= 3 and state.ante >= 2 and tag_key not in ("tag_boss", "tag_negative") and not state.has_joker("j_throwback"))
                        else 0.02
                    )
                )
            )
            if p_after_skip >= min_safe_p and du_skip > req_du_skip:
                return BlindDecision(action="skip_blind", reason=f"skip {slot} for {tag_key} (dU={du_skip:+.3f})")

    return BlindDecision(action="select_blind", reason=f"play {state.blind_on_deck}")
