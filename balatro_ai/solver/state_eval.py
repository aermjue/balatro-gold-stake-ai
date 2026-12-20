"""Unified State Utility U(s), Forward Projector, Joker/Swap Evaluators & Shelf Ops (Layer 4)."""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from balatro_ai.engine.cards import (
    BlindInfo,
    ConsumableCard,
    GameState,
    HandInfo,
    JokerCard,
    PlayingCard,
    ShopItem,
    base_blind_amount,
)
from balatro_ai.engine.joker_metadata import (
    CRIMSON_ZERO_SCORING_KEYS as _CRIMSON_ZERO_SCORING_KEYS,
    HAND_LOCKED_XMULT as _HAND_LOCKED_XMULT,
    JOKER_FUTURE_ROLES,
    LATE_ECON_FODDER_KEYS as _LATE_ECON_FODDER_KEYS,
    MID_SCALING_ROLES as _MID_SCALING_ROLES,
    PASSIVE_ECON_KEYS as _PASSIVE_ECON_KEYS,
    ROLE_MULT_KEYS as _MULT_KEYS,
    ROLE_XMULT_KEYS as _XMULT_KEYS,
    ROUND_END_ECON_KEYS as _ROUND_END_ECON_KEYS,
    ROUND_SCALER_JOKER_KEYS as _ROUND_SCALER_JOKERS,
    SCALING_COND_XMULT as _SCALING_COND_XMULT,
    SCALING_JOKER_KEYS as SCALING_KEYS,
    SCALING_XMULT_THRESHOLD_KEYS as _SCALING_XMULT_THRESHOLD_KEYS,
    SLOW_SCALING_ROLES as _SLOW_SCALING_ROLES,
    TIER1_ECON_KEEP_KEYS as _TIER1_ECON_KEEP_KEYS,
    WEAK_SOLO_XMULT_KEYS as _WEAK_SOLO_XMULT_KEYS,
)
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver.archetype import (
    PLANET_HAND_MAP,
    _HOLDABLE_TAROTS,
    _PLANET_BY_HAND,
    infer_primary_hand_and_suit,
)
from balatro_ai.solver.deck_sim import simulate_blind_survival_prob, simulate_lineup_stats
from balatro_ai.solver.hand_solver import solve_hand


@dataclass
class ShopDecision:
    action: str  # "buy_joker", "buy_voucher", "buy_booster", "buy_and_use", "sell_joker", "reroll", "next_round"
    area: str = ""
    index: int = 0
    reason: str = ""
    buy_after_sell_sort_id: int = 0
    buy_after_sell_key: str = ""


_HANDLIST_ORDER: Tuple[str, ...] = (
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
)

_THROWBACK_POSITIVE_TAGS = {
    "tag_investment", "tag_coupon", "tag_economy", "tag_negative",
    "tag_polychrome", "tag_holo", "tag_foil", "tag_rare", "tag_uncommon",
    "tag_charm", "tag_buffoon", "tag_meteor", "tag_ethereal", "tag_voucher",
    "tag_d_six", "tag_orbital", "tag_skip", "tag_handy",
}


def _telescope_target_hand(state: GameState) -> Optional[str]:
    """Return the exact poker hand Telescope forces (strict > played along G.handlist order, visible=True)."""
    best_h: Optional[str] = None
    best_p = 0
    for hk in _HANDLIST_ORDER:
        h = state.hands.get(hk)
        if h is not None and getattr(h, "visible", True) and int(h.played) > best_p:
            best_p = int(h.played)
            best_h = hk
    return best_h


def _effective_interest_cap(state: GameState) -> int:
    if state.deck == "b_green":
        return 0
    vset = set(state.vouchers)
    if "v_money_tree" in vset:
        return max(int(state.interest_cap or 25), 100)
    if "v_seed_money" in vset:
        return max(int(state.interest_cap or 25), 50)
    return int(state.interest_cap or 25)


def _principal_floor(state: GameState) -> int:
    """Standard $25 interest principal floor for pack/reroll gates (unaffected by Seed Money / Money Tree)."""
    if state.deck == "b_green":
        return 0
    return min(25, _effective_interest_cap(state))


# ---------------------------------------------------------------------------
# Section 1: Blind Targets, Horizon & Structural Pillar Introspection
# ---------------------------------------------------------------------------

def _effective_role_value(key: str, ante: int) -> float:
    role_val, _ = JOKER_FUTURE_ROLES.get(key, (6.0, "util"))
    if role_val <= 0.0:
        return role_val
    dev_antes = max(0.0, float(6 - ante)) / 4.0 if key in _SLOW_SCALING_ROLES else 1.0
    if key in _SLOW_SCALING_ROLES:
        return role_val * min(1.0, max(0.0, dev_antes if ante < 7 else 0.0))
    if key in _MID_SCALING_ROLES and ante >= 6:
        return role_val * (0.65 if ante == 6 else 0.35)
    return role_val


def _max_idol_rank_suit_copies(state: Optional[GameState]) -> Tuple[int, int]:
    if state is None or not state.full_deck:
        return 1, 52
    live_ns = [c for c in state.full_deck if not c.is_stone and not c.debuff]
    if not live_ns:
        return 1, max(1, len(state.full_deck))
    counts: Dict[Tuple[str, str], int] = {}
    for c in live_ns:
        k_rs = (str(c.rank), str(c.suit))
        counts[k_rs] = counts.get(k_rs, 0) + 1
    return max(counts.values(), default=1), len(live_ns)


def _is_ancient_deck_supported(state: Optional[GameState]) -> bool:
    if state is None:
        return True
    if state.deck == "b_checkered" or state.has_joker("j_smeared") or state.has_joker("j_four_fingers"):
        return True
    fl_lv = state.hands["Flush"].level if "Flush" in state.hands else 1
    if fl_lv >= 5:
        return True
    if state.full_deck and sum(1 for c in state.full_deck if not c.debuff and c.is_wild) >= 3:
        return True
    return False


def _is_xmult_archetype_compatible(key: str, primary_hand: str, state: Optional[GameState] = None) -> bool:
    if key == "j_idol":
        max_dup, total_ns = _max_idol_rank_suit_copies(state)
        return max_dup >= 6 or (total_ns > 0 and (float(max_dup) / float(total_ns)) >= 0.25)
    if key == "j_seeing_double":
        if primary_hand == "High Card" and not (state is not None and state.has_joker("j_splash")):
            return False
        if (
            primary_hand == "Pair"
            and state is not None
            and not state.has_joker("j_smeared")
            and not (state.has_joker("j_splash") and not state.has_joker("j_half"))
            and (state.ante >= 5 or state.has_joker("j_half"))
        ):
            return False
        return True
    if key == "j_flower_pot":
        if primary_hand in ("High Card", "Pair", "Three of a Kind", "Flush", "Straight Flush", "Flush House", "Flush Five") and not (
            state is not None and state.has_joker("j_splash")
        ):
            return False
        return True
    if key == "j_ancient":
        if state is not None and state.has_joker("j_burglar") and state.deck != "b_checkered" and not state.has_joker("j_smeared"):
            return False
        if primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five"):
            return True
        if state is not None:
            pair_lv = state.hands["Pair"].level if "Pair" in state.hands else 1
            fl_lv = state.hands["Flush"].level if "Flush" in state.hands else 1
            if pair_lv <= fl_lv + 2:
                return True
        return False
    if key == "j_duo":
        if primary_hand in _HAND_LOCKED_XMULT["j_duo"]:
            return True
        if state is not None and primary_hand == "High Card":
            hc_lv = state.hands["High Card"].level if "High Card" in state.hands else 1
            pair_lv = state.hands["Pair"].level if "Pair" in state.hands else 1
            tp_lv = state.hands["Two Pair"].level if "Two Pair" in state.hands else 1
            if max(pair_lv, tp_lv) >= 2 and hc_lv <= max(pair_lv, tp_lv) + 2:
                return True
        return False
    if key == "j_trio":
        if primary_hand in _HAND_LOCKED_XMULT["j_trio"]:
            return True
        if state is not None and primary_hand in ("Pair", "Two Pair"):
            ph_lv_tr = state.hands[primary_hand].level if primary_hand in state.hands else 1
            if state.ante <= 5 and ph_lv_tr <= 4 and not state.has_joker("j_burglar"):
                return True
            if state.full_deck:
                rk_tr: Dict[int, int] = {}
                for c_tr in state.full_deck:
                    if not c_tr.debuff and not c_tr.is_stone:
                        rk_tr[c_tr.rank_id] = rk_tr.get(c_tr.rank_id, 0) + 1
                if max(rk_tr.values(), default=4) >= 5:
                    return True
        return False
    allowed = _HAND_LOCKED_XMULT.get(key)
    return True if allowed is None else (primary_hand in allowed)


def _joker_raw_xmult(j: JokerCard) -> Optional[float]:
    ab = j.ability if isinstance(j.ability, dict) else {}
    ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
    for cand in (ab.get("x_mult"), ab.get("Xmult"), ab.get("caino_xmult"), ex.get("x_mult"), ex.get("Xmult")):
        if isinstance(cand, (int, float)) and not isinstance(cand, bool):
            return float(cand)
    return None


def _is_active_xmult_joker(j: JokerCard, state: Optional[GameState] = None) -> bool:
    if state is not None and j.key in _HAND_LOCKED_XMULT:
        ph_chk, _ = infer_primary_hand_and_suit(state)
        if not _is_xmult_archetype_compatible(j.key, ph_chk, state=state):
            return False
    raw_xm = _joker_raw_xmult(j)
    xm = raw_xm if raw_xm is not None else 1.0
    if j.key in _SCALING_COND_XMULT:
        if state is not None:
            if j.key == "j_steel_joker":
                xm = max(xm, 1.0 + 0.2 * sum(1 for c in state.full_deck if c.is_steel))
            elif j.key == "j_drivers_license":
                xm = 3.0 if sum(1 for c in state.full_deck if c.enhancement != "none") >= 16 else 1.0
            elif j.key == "j_throwback":
                xm = max(xm, 1.0 + 0.25 * float(state.skips))
            elif j.key == "j_baron":
                k_kings_b = sum(1 for c in state.full_deck if not c.debuff and not c.is_stone and c.rank_id == 13)
                if state.ante >= 4:
                    return k_kings_b >= 6 or (k_kings_b >= 5 and state.has_joker("j_mime"))
                return k_kings_b >= 3
        elif j.key == "j_baron":
            return True
        return xm >= 1.35
    if j.key in ("j_ramen", "j_vampire", "j_madness") and raw_xm is not None and raw_xm < 1.25:
        return False
    if j.key == "j_vampire" and raw_xm is None:
        return False
    return True


def _count_pillars(
    jokers: Sequence[JokerCard],
    primary_hand: str = "Pair",
    ante: int = 1,
    state: Optional[GameState] = None,
) -> Dict[str, int]:
    pillars = {"chips": 0, "mult": 0, "xmult": 0, "econ": 0}
    copiers = 0
    copyable_xmult = 0
    for j in jokers:
        if j.debuff or j.hidden:
            continue
        _, role = JOKER_FUTURE_ROLES.get(j.key, (0.0, "util"))
        if role == "copier":
            copiers += 1
        elif role == "xmult":
            if _is_xmult_archetype_compatible(j.key, primary_hand, state=state) and _is_active_xmult_joker(j, state=state):
                pillars["xmult"] += 1
                copyable_xmult += 1
        elif role in pillars:
            if j.key == "j_erosion" and state is not None and len(state.full_deck) >= int(state.starting_deck_size or 52):
                pass
            else:
                pillars[role] += 1
        if j.edition == "polychrome" and role not in ("xmult", "copier"):
            pillars["xmult"] += 1
        elif j.edition == "holo" and role != "mult":
            pillars["mult"] += 1
        elif j.edition == "foil" and role != "chips":
            pillars["chips"] += 1
    if copiers > 0:
        if copyable_xmult > 0:
            pillars["xmult"] += copiers
        elif pillars["mult"] > 0:
            pillars["mult"] += copiers
        elif pillars["chips"] > 0:
            pillars["chips"] += copiers
    return pillars


def _count_strong_xmult(
    jokers: Sequence[JokerCard],
    primary_hand: str = "Pair",
    state: Optional[GameState] = None,
) -> int:
    """Count reliable strong xMult engines."""
    live_keys = {j.key for j in jokers if not j.debuff and not j.hidden}
    has_photo_retrig = bool(live_keys & {"j_hanging_chad", "j_sock_and_buskin"})
    has_photo_copier = bool(live_keys & {"j_blueprint", "j_brainstorm"})
    prim_bm = float(state.hands[primary_hand].mult) if (state is not None and primary_hand in state.hands) else 2.0
    stage5_strong = 0
    photo_strong = 0
    copiers = 0
    for j in jokers:
        if j.debuff or j.hidden:
            continue
        _, role = JOKER_FUTURE_ROLES.get(j.key, (0.0, "util"))
        if role == "copier":
            copiers += 1
            continue
        if role != "xmult":
            continue
        if j.key in _WEAK_SOLO_XMULT_KEYS:
            continue
        if j.key == "j_photograph":
            if has_photo_retrig or (has_photo_copier and prim_bm >= 8.0):
                photo_strong += 1
            continue
        if not (_is_xmult_archetype_compatible(j.key, primary_hand, state=state) and _is_active_xmult_joker(j, state=state)):
            continue
        if j.key == "j_stencil":
            vis_st_cnt = sum(1 for js_v in jokers if not js_v.hidden)
            st_self_cnt = sum(1 for js_s in jokers if not js_s.hidden and js_s.key == "j_stencil")
            eff_st_slots = max(int(state.joker_slots) if state is not None else 5, vis_st_cnt)
            st_x = _joker_raw_xmult(j) or float(max(1, eff_st_slots - vis_st_cnt + st_self_cnt))
            has_non_stencil_xm = any(
                o_st is not j
                and not o_st.debuff
                and not o_st.hidden
                and o_st.key != "j_stencil"
                and o_st.key not in _WEAK_SOLO_XMULT_KEYS
                and JOKER_FUTURE_ROLES.get(o_st.key, (0.0, "util"))[1] in ("xmult", "copier")
                for o_st in jokers
            )
            if st_x < (3.0 if has_non_stencil_xm else 4.0):
                continue
        if j.key == "j_baseball":
            uncomm_partners = sum(
                1 for o in jokers
                if o is not j and not o.debuff and not o.hidden and int(o.rarity or 1) == 2
            )
            if uncomm_partners < (2 if (state is not None and state.ante >= 5) else 1):
                continue
        if j.key == "j_ancient" and state is not None and state.ante >= 4 and not _is_ancient_deck_supported(state):
            continue
        if j.key == "j_baron" and state is not None and state.full_deck:
            k_kings = sum(1 for c in state.full_deck if not c.debuff and not c.is_stone and c.rank_id == 13)
            has_mime_b = "j_mime" in live_keys
            if not (k_kings >= 7 or (k_kings >= 5 and has_mime_b)):
                continue
        if j.key == "j_seeing_double":
            if primary_hand in ("High Card", "Pair") and "j_smeared" not in live_keys and "j_splash" not in live_keys:
                continue
        if j.key == "j_bloodstone":
            has_oops_b = "j_oops" in live_keys
            has_retrig_b = bool(live_keys & {"j_hanging_chad", "j_hack", "j_sock_and_buskin", "j_dusk", "j_selzer"})
            if primary_hand in ("High Card", "Pair", "Two Pair") and not has_oops_b and not has_retrig_b:
                continue
        if j.key in _SCALING_XMULT_THRESHOLD_KEYS:
            raw_xm = _joker_raw_xmult(j)
            if raw_xm is None or raw_xm < 1.25:
                continue
        stage5_strong += 1
    strong = stage5_strong + min(1, photo_strong)
    if copiers > 0:
        if stage5_strong > 0 or (photo_strong > 0 and has_photo_retrig and prim_bm >= 6.0):
            strong += copiers
        elif photo_strong > 0:
            strong = max(strong, 1)
    return strong


def _is_post_boss_shop(state: GameState) -> bool:
    if state.state_name != "SHOP" and "PACK" not in state.state_name and "BOOSTER" not in state.state_name:
        return False
    boss_bc = state.blind_choices.get("Boss") or {}
    return str(boss_bc.get("state") or "") in ("Defeated", "Skipped")


def _active_boss_key(state: GameState) -> str:
    if _is_post_boss_shop(state):
        return ""
    bc = state.blind_choices.get("Boss") or {}
    return str(bc.get("key") or "")


def _next_blind_target(state: GameState) -> Tuple[str, float]:
    base = float(base_blind_amount(state.ante, state.stake))
    if state.deck == "b_plasma":
        base *= 2.0
    if _is_post_boss_shop(state):
        return "Small", max(100.0, base * 1.0)
    for slot, mult in (("Small", 1.0), ("Big", 1.5), ("Boss", 2.0)):
        bc = state.blind_choices.get(slot) or {}
        if bc.get("state", "Select") in ("Select", "Current", ""):
            tgt = float(bc.get("chips_needed") or (base * mult))
            return slot, max(100.0, tgt)
    for slot, mult in (("Small", 1.0), ("Big", 1.5), ("Boss", 2.0)):
        bc = state.blind_choices.get(slot) or {}
        if bc.get("state") == "Upcoming":
            tgt = float(bc.get("chips_needed") or (base * mult))
            return slot, max(100.0, tgt)
    return "Boss", max(100.0, base * 2.0)


def _raw_boss_target(state: GameState) -> float:
    """Return exact uninflated Boss `chips_needed` (used when `boss_blind` already applies `bl_needle` 1-hand rule)."""
    base = float(base_blind_amount(state.ante, state.stake)) * (2.0 if state.deck == "b_plasma" else 1.0)
    if _is_post_boss_shop(state):
        return max(300.0, base * 2.0)
    bc = state.blind_choices.get("Boss") or {}
    tgt = float(bc.get("chips_needed") or (base * 2.0))
    if state.has_joker("j_chicot") and str(bc.get("key") or "") in ("bl_wall", "bl_final_vessel"):
        tgt = min(tgt, base * 2.0)
    return max(300.0, tgt)


def _is_ready_invisible(j: JokerCard) -> bool:
    if j.key != "j_invisible" or j.debuff or j.hidden:
        return False
    ab = j.ability if isinstance(j.ability, dict) else {}
    return int(ab.get("invis_rounds", 0) or 0) >= int(ab.get("extra", 2) or 2)


def _joker_hand_size_contrib(jokers: Sequence[JokerCard]) -> int:
    total = 0
    for j in jokers:
        if j.debuff or j.hidden:
            continue
        if j.key == "j_juggler":
            total += 1
        elif j.key == "j_troubadour":
            total += 2
        elif j.key == "j_stuntman":
            total -= 2
        elif j.key == "j_merry_andy":
            total -= 1
        elif j.key == "j_turtle_bean":
            ab = j.ability if isinstance(j.ability, dict) else {}
            ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
            total += int(ab.get("h_size", ex.get("h_size", 5)) or 0)
    return total


def _effective_boss_target(state: GameState) -> float:
    base = float(base_blind_amount(state.ante, state.stake)) * (2.0 if state.deck == "b_plasma" else 1.0)
    if _is_post_boss_shop(state):
        return max(300.0, base * 2.0)
    bc = state.blind_choices.get("Boss") or {}
    tgt = float(bc.get("chips_needed") or (base * 2.0))
    has_chicot_bt = state.has_joker("j_chicot")
    if has_chicot_bt and str(bc.get("key") or "") in ("bl_wall", "bl_final_vessel"):
        tgt = min(tgt, base * 2.0)
    if bc.get("key") == "bl_needle" and not has_chicot_bt:
        sname_bt = str(state.state_name or "")
        in_non_round = sname_bt in ("SHOP", "BLIND_SELECT") or "PACK" in sname_bt or "BOOSTER" in sname_bt
        if in_non_round or state.hands_left <= 0:
            base_h = int(getattr(state, "base_hands", 0) or 0)
            if base_h > 0:
                exp_hands = (
                    base_h
                    + 3 * sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_burglar")
                    - sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_troubadour")
                )
            else:
                exp_hands = (
                    4
                    + (1 if state.deck == "b_blue" else 0)
                    - (1 if state.deck == "b_black" else 0)
                    + (1 if state.has_voucher("v_grabber") else 0)
                    + (1 if state.has_voucher("v_nacho_tong") else 0)
                    + 3 * sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_burglar")
                    - sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_troubadour")
                )
            hands = max(2, exp_hands)
        else:
            hands = max(2, state.hands_left)
        tgt *= max(1.5, float(hands) * 0.75)
    return max(300.0, tgt)


def _remaining_horizon(state: GameState) -> Tuple[int, int]:
    """Return (dev_rounds_before_8_3, future_shops_after_current_shop)."""
    if state.ante > 8:
        return 0, 0
    next_slot, _ = _next_blind_target(state)
    future_antes = max(0, 8 - int(state.ante))
    blinds_in_ante = {"Small": 3, "Big": 2, "Boss": 1}.get(next_slot, 1)
    total_blinds = blinds_in_ante + 3 * future_antes
    dev_rounds = max(0, total_blinds - 1)
    return dev_rounds, dev_rounds


def _item_to_joker_card(item: Any) -> Optional[JokerCard]:
    if isinstance(item, JokerCard):
        return item
    if isinstance(item, ShopItem):
        return JokerCard(
            index=item.index,
            sort_id=item.sort_id,
            key=item.key,
            name=item.name,
            cost=item.cost,
            sell_cost=1 if item.rental else max(1, item.cost // 2),
            edition=item.edition,
            rarity=item.rarity,
            eternal=item.eternal,
            perishable=item.perishable,
            perish_tally=item.perish_tally if item.perish_tally is not None else (5 if item.perishable else None),
            rental=item.rental,
            can_sell=not item.eternal,
            ability=copy.deepcopy(item.ability) if isinstance(item.ability, dict) else {},
        )
    if isinstance(item, dict):
        jc = JokerCard.from_dict(item)
        jc.can_sell = not jc.eternal
        if jc.sell_cost <= 0:
            default_sc = 4 if jc.rarity >= 3 else (3 if jc.rarity == 2 else 2)
            jc.sell_cost = 1 if jc.rental else max(1, jc.cost // 2 if jc.cost > 0 else default_sc)
        return jc
    return None


def estimate_build_power_for_jokers(
    state: GameState,
    jokers: Sequence[JokerCard],
    money_override: Optional[int] = None,
) -> Tuple[float, Dict[str, int]]:
    prim_hand, _ = infer_primary_hand_and_suit(state)
    mean_s, p25_s = simulate_lineup_stats(
        state, jokers, prim_hand, _XMULT_KEYS, _MULT_KEYS, n_samples=4, money_override=money_override
    )
    power = 0.5 * mean_s + 0.5 * p25_s
    return float(power), _count_pillars(jokers, prim_hand, ante=state.ante, state=state)


def estimate_build_power(state: GameState) -> Tuple[float, Dict[str, int]]:
    return estimate_build_power_for_jokers(state, state.jokers)


# ---------------------------------------------------------------------------
# Section 2: Physical Forward Projector & Unified State Utility U(s)
# ---------------------------------------------------------------------------

_FIXED_JOKER_ECON = {
    "j_golden": 4.0, "j_mail": 6.2, "j_trading": 3.2, "j_delayed_grat": 2.4,
    "j_faceless": 2.0, "j_cartomancer": 2.6, "j_chaos": 3.6,
}


def _expected_joker_econ_per_round(j: JokerCard, state: GameState, prim_hand: str) -> float:
    """Expected passive dollar generation per blind of a Joker from game rules."""
    if j.debuff or j.hidden:
        return 0.0
    k = j.key
    if k == "j_perkeo":
        if any(c.key in ("c_hermit", "c_temperance") for c in state.consumables):
            return 7.5
        if state.has_voucher("v_observatory"):
            return 2.0
        if state.consumables:
            return 3.2
        return 1.8
    if k in ("j_mail", "j_trading", "j_delayed_grat", "j_faceless") and any(
        not o.debuff and not o.hidden and o.key == "j_burglar" for o in state.jokers
    ):
        return 0.0
    if k == "j_mail" and any(not o.debuff and not o.hidden and o.key in ("j_green_joker", "j_banner") for o in state.jokers):
        return 3.0
    if k in _FIXED_JOKER_ECON:
        return _FIXED_JOKER_ECON[k]
    if k == "j_rocket":
        ex = j.ability.get("extra") if isinstance(j.ability, dict) and isinstance(j.ability.get("extra"), dict) else {}
        return float(ex.get("dollars", 1) or 1) + 0.8 * max(0, 8 - int(state.ante))
    if k == "j_satellite":
        return float(max(2, sum(1 for h in state.hands.values() if h.level > 1) + 2))
    if k == "j_cloud_9":
        return float(max(2, sum(1 for c in state.full_deck if not c.debuff and c.rank_id == 9)))
    if k == "j_todo_list":
        tdh = str(state.get_todo_hand() or "")
        return 3.2 if tdh in ("High Card", "Pair", "Two Pair", prim_hand, "") else 0.8
    if k in ("j_business", "j_reserved_parking"):
        faces = sum(1 for c in state.full_deck if not c.debuff and c.is_face())
        mult = (2.0 if state.has_joker("j_oops") else 1.0) if k == "j_business" else 1.0
        return min(4.0, (0.22 if k == "j_business" else 0.20) * faces) * mult
    if k == "j_rough_gem":
        return min(4.0, 0.16 * sum(1 for c in state.full_deck if not c.debuff and c.suit == "Diamonds"))
    if k == "j_ticket":
        gold_cards = sum(1 for c in state.full_deck if not c.debuff and c.is_gold)
        opt_tail = (
            2.65 * min(1.0, max(0.0, float(6 - int(state.ante))) / 3.0)
            if len(state.jokers) < state.joker_slots
            else 0.0
        )
        return min(8.0, 0.95 * float(gold_cards) + opt_tail)
    if k == "j_midas_mask":
        return 2.4 if state.has_joker("j_ticket") else 1.0
    if k == "j_riff_raff":
        free_rr = max(0, int(state.joker_slots) - len(state.jokers))
        if free_rr <= 0:
            return 0.0
        return (2.8 if free_rr >= 2 else 1.5) if state.ante <= 3 else (0.8 if free_rr >= 2 else 0.4)
    if k == "j_vagabond":
        return 0.6 if state.money <= 4 else 0.0
    return 0.0


def _clone_state_with_mods(
    state: GameState,
    jokers: Sequence[JokerCard],
    money: int,
    vouchers: Sequence[str],
    hand_lv_deltas: Optional[Dict[str, int]] = None,
    consumables: Optional[Sequence[ConsumableCard]] = None,
    deck_cards_delta: int = 0,
    extra_steel: int = 0,
    extra_glass: int = 0,
    extra_mult_cards: int = 0,
    hiker_bonus_chips: int = 0,
) -> GameState:
    sim = copy.copy(state)
    sim.jokers = [copy.copy(j) for j in jokers]
    for idx, j in enumerate(sim.jokers, start=1):
        j.index = idx
        j.ability = copy.deepcopy(j.ability) if isinstance(j.ability, dict) else {}
    old_tot_sell = sum(max(0, int(j.sell_cost)) for j in state.jokers)
    new_tot_sell = sum(max(0, int(j.sell_cost)) for j in sim.jokers)
    if not any(j.hidden for j in sim.jokers) and any(not j.debuff and j.key == "j_swashbuckler" for j in sim.jokers):
        old_sw = next((oj for oj in state.jokers if not oj.hidden and oj.key == "j_swashbuckler"), None)
        for j in sim.jokers:
            if not j.debuff and j.key == "j_swashbuckler":
                if old_sw is not None:
                    old_other = old_tot_sell - max(0, int(old_sw.sell_cost))
                    new_other = new_tot_sell - max(0, int(j.sell_cost))
                    if len(sim.jokers) != len(state.jokers) or new_other != old_other:
                        j.ability["mult"] = max(0.0, float(j.ability.get("mult", 0) or 0) + float(new_other - old_other))
                else:
                    j.ability["mult"] = float(max(0, new_tot_sell - max(0, int(j.sell_cost))))
    old_oops = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_oops")
    new_oops = sum(1 for j in sim.jokers if not j.hidden and not j.debuff and j.key == "j_oops")
    if new_oops != old_oops:
        sim.probabilities_normal = float(state.probabilities_normal or 1.0) * (2.0 ** (new_oops - old_oops))
    sim.money = int(money)
    cc_cnt = sum(1 for j in sim.jokers if not j.debuff and not j.hidden and j.key == "j_credit_card")
    sim.bankrupt_at = -20 * cc_cnt
    v_list = list(dict.fromkeys(vouchers))
    sim.vouchers = v_list
    if "v_money_tree" in v_list:
        sim.interest_cap = max(int(state.interest_cap), 100)
    elif "v_seed_money" in v_list:
        sim.interest_cap = max(int(state.interest_cap), 50)

    old_v = set(state.vouchers)
    new_v = set(v_list)
    h_add = (1 if ("v_grabber" in new_v and "v_grabber" not in old_v) else 0) + (
        1 if ("v_nacho_tong" in new_v and "v_nacho_tong" not in old_v) else 0
    ) - (1 if ("v_hieroglyph" in new_v and "v_hieroglyph" not in old_v) else 0)
    d_add = (1 if ("v_wasteful" in new_v and "v_wasteful" not in old_v) else 0) + (
        1 if ("v_recyclomancy" in new_v and "v_recyclomancy" not in old_v) else 0
    ) - (1 if ("v_petroglyph" in new_v and "v_petroglyph" not in old_v) else 0)
    hs_add = (1 if ("v_paint_brush" in new_v and "v_paint_brush" not in old_v) else 0) + (
        1 if ("v_palette" in new_v and "v_palette" not in old_v) else 0
    )
    js_add = 1 if ("v_antimatter" in new_v and "v_antimatter" not in old_v) else 0
    cs_add = 1 if ("v_crystal_ball" in new_v and "v_crystal_ball" not in old_v) else 0
    ante_drop = (1 if ("v_hieroglyph" in new_v and "v_hieroglyph" not in old_v) else 0) + (
        1 if ("v_petroglyph" in new_v and "v_petroglyph" not in old_v) else 0
    )
    rr_drop = (2 if ("v_reroll_surplus" in new_v and "v_reroll_surplus" not in old_v) else 0) + (
        2 if ("v_reroll_glut" in new_v and "v_reroll_glut" not in old_v) else 0
    )
    if h_add:
        sim.hands_left = max(1, int(state.hands_left) + h_add)
        if int(getattr(state, "base_hands", 0) or 0) > 0:
            sim.base_hands = max(1, int(state.base_hands) + h_add)
    if d_add:
        sim.discards_left = max(0, int(state.discards_left) + d_add)
        if int(getattr(state, "base_discards", 0) or 0) > 0:
            sim.base_discards = max(0, int(state.base_discards) + d_add)
    tot_hs_delta = hs_add + (_joker_hand_size_contrib(sim.jokers) - _joker_hand_size_contrib(state.jokers))
    if tot_hs_delta:
        sim.hand_size = max(1, int(state.hand_size) + tot_hs_delta)
    old_negs = sum(1 for j in state.jokers if not j.hidden and j.edition == "negative")
    new_negs = sum(1 for j in sim.jokers if not j.hidden and j.edition == "negative")
    neg_delta = new_negs - old_negs
    if js_add or neg_delta:
        sim.joker_slots = max(1, int(state.joker_slots) + js_add + neg_delta)
    if any(not j.hidden and j.key == "j_stencil" for j in sim.jokers):
        vis_j_sim = sum(1 for j in sim.jokers if not j.hidden)
        st_count_sim = sum(1 for j in sim.jokers if not j.hidden and j.key == "j_stencil")
        eff_slots_sim = max(int(sim.joker_slots), vis_j_sim)
        st_slots_sim = float(max(1, eff_slots_sim - vis_j_sim + st_count_sim))
        for j in sim.jokers:
            if not j.hidden and j.key == "j_stencil":
                j.ability["x_mult"] = st_slots_sim
                if "Xmult" in j.ability:
                    j.ability["Xmult"] = st_slots_sim
    if cs_add:
        sim.consumable_slots = int(state.consumable_slots) + cs_add
    if rr_drop:
        sim.reroll_cost = max(0, int(state.reroll_cost) - rr_drop)
    if ante_drop:
        sim.ante = max(1, int(state.ante) - ante_drop)
        new_base = float(base_blind_amount(sim.ante, sim.stake)) * (2.0 if sim.deck == "b_plasma" else 1.0)
        old_base = max(1.0, float(base_blind_amount(state.ante, state.stake)) * (2.0 if state.deck == "b_plasma" else 1.0))
        scale_f = new_base / old_base
        sim.blind_choices = {
            slot: (
                {**bc, "chips_needed": max(100, int(round(float(bc.get("chips_needed") or 0) * scale_f)))}
                if isinstance(bc, dict) and bc.get("chips_needed")
                else dict(bc) if isinstance(bc, dict) else bc
            )
            for slot, bc in (state.blind_choices or {}).items()
        }

    had_astro = any(not j.hidden and not j.debuff and j.key == "j_astronomer" for j in state.jokers)
    has_astro = any(not j.hidden and not j.debuff and j.key == "j_astronomer" for j in sim.jokers)
    if ("v_liquidation" in new_v and "v_liquidation" not in old_v) or (
        "v_clearance_sale" in new_v and "v_clearance_sale" not in old_v
    ):
        disc_ratio = 0.50 if "v_liquidation" in new_v else 0.75
        old_ratio = 0.75 if ("v_clearance_sale" in old_v and "v_liquidation" not in old_v) else 1.0
        rel_disc = disc_ratio / old_ratio
        sim.shop_jokers = [copy.copy(it) for it in state.shop_jokers]
        for it in sim.shop_jokers:
            if it.cost > 1:
                it.cost = max(1, int(it.cost * rel_disc))
        sim.shop_boosters = [copy.copy(b) for b in state.shop_boosters]
        for b in sim.shop_boosters:
            if b.cost > 1:
                b.cost = max(1, int(b.cost * rel_disc))
    if had_astro != has_astro:
        cur_disc = 0.50 if "v_liquidation" in new_v else (0.75 if "v_clearance_sale" in new_v else 1.0)
        sim.shop_jokers = [copy.copy(it) for it in sim.shop_jokers]
        for it in sim.shop_jokers:
            if it.set == "Planet":
                it.cost = 0 if has_astro else max(1, int(3 * cur_disc))
        sim.shop_boosters = [copy.copy(b) for b in sim.shop_boosters]
        for b in sim.shop_boosters:
            if "Celestial" in str(b.name or "") or "celestial" in str(b.key or ""):
                b.cost = 0 if has_astro else max(1, int(4 * cur_disc))

    new_hands = {k: copy.copy(v) for k, v in state.hands.items()}
    if hand_lv_deltas:
        for hname, dlv in hand_lv_deltas.items():
            if dlv == 0 or hname not in new_hands:
                continue
            hi = new_hands[hname]
            hi.level = max(1, hi.level + dlv)
            hi.chips = max(5, hi.chips + hi.l_chips * dlv)
            hi.mult = max(1, hi.mult + hi.l_mult * dlv)
    sim.hands = new_hands

    if consumables is not None:
        sim.consumables = list(consumables)

    if (
        extra_steel > 0
        or extra_glass > 0
        or extra_mult_cards > 0
        or deck_cards_delta != 0
        or hiker_bonus_chips > 0
    ) and state.full_deck:
        deck_cp = [copy.copy(c) for c in state.full_deck]
        if deck_cards_delta < 0 and len(deck_cp) > 20:
            deck_cp.sort(key=lambda c: (0 if (c.enhancement == "none" and not c.seal) else 1, c.rank_id))
            drop_n = min(abs(deck_cards_delta), len(deck_cp) - 20)
            deck_cp = deck_cp[drop_n:]
        elif deck_cards_delta > 0:
            _bloat_suits = ("Spades", "Hearts", "Clubs", "Diamonds")
            _bloat_ranks = (("3", 3, 3), ("6", 6, 6), ("8", 8, 8), ("9", 9, 9))
            for bi in range(min(18, deck_cards_delta)):
                rk_s, rk_i, rk_c = _bloat_ranks[bi % 4]
                deck_cp.append(
                    PlayingCard(
                        index=800 + bi,
                        sort_id=800 + bi,
                        rank=rk_s,
                        rank_id=rk_i,
                        suit=_bloat_suits[(bi + (bi // 4)) % 4],
                        base_chips=rk_c,
                    )
                )
        if hiker_bonus_chips > 0 and deck_cp:
            top_cards = sorted([c for c in deck_cp if not c.debuff], key=lambda x: -x.rank_id)[:10]
            if top_cards:
                per_card = max(5, hiker_bonus_chips // len(top_cards))
                for tc in top_cards:
                    tc.bonus_chips = int(tc.bonus_chips) + per_card
        plain_high = [c for c in sorted(deck_cp, key=lambda x: -x.rank_id) if c.enhancement == "none" and not c.debuff]
        ptr = 0
        for _ in range(extra_glass):
            if ptr < len(plain_high):
                plain_high[ptr].enhancement = "m_glass"
                ptr += 1
        for _ in range(extra_mult_cards):
            if ptr < len(plain_high):
                plain_high[ptr].enhancement = "m_mult"
                ptr += 1
        for _ in range(extra_steel):
            if ptr < len(plain_high):
                plain_high[ptr].enhancement = "m_steel"
                ptr += 1
        sim.full_deck = deck_cp
        for j in sim.jokers:
            if j.key in ("j_steel_joker", "j_drivers_license", "j_stone") and isinstance(j.ability, dict):
                j.ability.pop("steel_tally", None)
                j.ability.pop("driver_tally", None)
                j.ability.pop("stone_tally", None)
    return sim


def _project_state_to_ante8(
    state: GameState,
    prim_hand: str,
    dev_rounds: int,
    shops_left: int,
) -> Tuple[GameState, float, float]:
    """Physically evolve `state` across `dev_rounds` blinds to the 8-3 Final Boss.

    Returns `(projected_ante8_state, cum_excess_cash, slot_quality_delta)`.
    """
    if dev_rounds <= 0:
        return state, 0.0, 0.0

    vset = set(state.vouchers)
    eff_cap = 0 if state.deck == "b_green" else (100 if "v_money_tree" in vset else (50 if "v_seed_money" in vset else int(state.interest_cap or 25)))
    interest_mult = 1 + sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
    econ_income = sum(_expected_joker_econ_per_round(j, state, prim_hand) for j in state.jokers)
    if not state.has_joker("j_ticket") and state.full_deck:
        gold_cnt_dk = sum(1 for c in state.full_deck if not c.debuff and c.is_gold)
        if gold_cnt_dk > 0:
            econ_income += min(4.5, 0.85 * gold_cnt_dk)
    rental_drain = 3.0 * sum(1 for j in state.jokers if not j.hidden and j.rental)
    has_cash_scaler = any(not j.debuff and not j.hidden and j.key in ("j_bootstraps", "j_bull") for j in state.jokers)

    non_neg_used = sum(1 for j in state.jokers if not j.hidden and j.edition != "negative")
    dead_off_arch_cnt = sum(
        1 for j in state.jokers
        if not j.hidden and j.edition != "negative" and not j.eternal
        and JOKER_FUTURE_ROLES.get(j.key, (6.0, "util"))[1] == "xmult"
        and not _is_xmult_archetype_compatible(j.key, prim_hand, state=state)
    )
    base_slots = int(state.joker_slots) - sum(1 for j in state.jokers if not j.hidden and j.edition == "negative")
    open_slots = max(0, base_slots - non_neg_used)
    spend_open_slots = min(base_slots, open_slots + dead_off_arch_cnt)

    buying_power_mult = (
        1.65 if "v_liquidation" in vset else (1.28 if "v_clearance_sale" in vset else 1.0)
    ) * (
        1.34 if "v_reroll_glut" in vset else (1.18 if "v_reroll_surplus" in vset else 1.0)
    ) * (
        1.38 if "v_overstock_plus" in vset else (1.20 if "v_overstock_norm" in vset else 1.0)
    )
    burglar_extra_cash = 3.0 * sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_burglar")
    hand_econ_mod = (
        (1.0 if "v_grabber" in vset else 0.0)
        + (1.0 if "v_nacho_tong" in vset else 0.0)
        - (1.0 if "v_hieroglyph" in vset else 0.0)
    )
    raw_m = float(state.money)
    excess_threshold = float(eff_cap) + 20.0
    if has_cash_scaler:
        m = (95.0 + 35.0 * math.log1p((raw_m - 95.0) / 35.0)) if raw_m > 95.0 else raw_m
    elif raw_m <= excess_threshold:
        m = raw_m
    else:
        m = excess_threshold + 14.0 * math.log1p((raw_m - excess_threshold) / 14.0)
    cum_excess = 0.0
    reinvest_need = 4.2 + 1.1 * spend_open_slots
    strong_xm_now_proj = _count_strong_xmult(state.jokers, prim_hand, state=state)
    keep_principal = (
        max(float(eff_cap), 35.0 if (state.ante >= 5 and strong_xm_now_proj <= 1) else 55.0)
        if has_cash_scaler
        else float(eff_cap)
    )
    base_round_inc = 5.2 if state.stake <= 1 else (4.8 if state.stake == 2 else 4.5)
    slot_disc_f = 0.50 if "v_liquidation" in vset else (0.75 if "v_clearance_sale" in vset else 1.0)
    clr_save_inc = 1.40 if "v_liquidation" in vset else (0.75 if "v_clearance_sale" in vset else 0.0)
    max_slot_steps = min(dev_rounds, 2 * spend_open_slots)
    for step_i in range(dev_rounds):
        horizon_w = (0.65 + 0.70 * ((dev_rounds - step_i) / max(1.0, float(dev_rounds)))) * buying_power_mult
        interest = 0.0 if state.deck == "b_green" else float(min(eff_cap // 5, max(0, int(m)) // 5) * interest_mult)
        m += max(0.0, base_round_inc + hand_econ_mod) + burglar_extra_cash + interest + econ_income + clr_save_inc - rental_drain
        if spend_open_slots > 0 and step_i < max_slot_steps and m >= 6.0:
            slot_spend = min(m - 4.0, (2.2 + 0.9 * spend_open_slots) * slot_disc_f)
            m -= slot_spend
            cum_excess += 0.65 * horizon_w * slot_spend
        if m > keep_principal + 2.0:
            spend = min(m - keep_principal, reinvest_need + 0.35 * (m - keep_principal))
            m -= spend
            eff_spend = spend if spend <= 10.0 else (10.0 + 0.45 * (spend - 10.0))
            cum_excess += horizon_w * eff_spend
        elif not has_cash_scaler and open_slots == 0 and m > 8.0:
            necessary_spend = min(m - 6.0, 1.2)
            m -= necessary_spend
            cum_excess += 0.5 * horizon_w * necessary_spend

    enh_cnt = sum(1 for c in state.full_deck if c.enhancement != "none")
    glass_cnt = sum(1 for c in state.full_deck if not c.debuff and c.is_glass)
    steel_cnt = sum(1 for c in state.full_deck if not c.debuff and c.is_steel)
    lucky_cnt = sum(1 for c in state.full_deck if not c.debuff and c.is_lucky)
    blue_seals = sum(1 for c in state.full_deck if not c.debuff and c.seal == "Blue")
    twos_cnt = sum(1 for c in state.full_deck if not c.debuff and c.rank_id == 2)

    keys_owned = {j.key for j in state.jokers if not j.debuff and not j.hidden}
    has_burglar_proj = "j_burglar" in keys_owned
    same_ante_before_boss = (not _is_post_boss_shop(state)) and dev_rounds <= (
        2 if _next_blind_target(state)[0] == "Small" else 1
    )
    has_oops = "j_oops" in keys_owned
    has_chad = "j_hanging_chad" in keys_owned
    has_hack = "j_hack" in keys_owned
    tarot_gen = (
        (1.0 if "j_cartomancer" in keys_owned else 0.0)
        + (1.2 if "j_vagabond" in keys_owned and int(state.money) <= 6 else 0.0)
        + (0.5 if "j_hallucination" in keys_owned else 0.0)
        + (0.8 if "j_perkeo" in keys_owned else 0.0)
        + 0.35
    )
    cards_added_rate = (
        (1.0 if "j_marble" in keys_owned else 0.0)
        + ((1.0 if (dev_rounds >= 4 or "j_hologram" in keys_owned) else 0.0) if "j_certificate" in keys_owned else 0.0)
        + (0.9 if "j_dna" in keys_owned else 0.0)
        + ((0.85 if int(state.money) >= 22 else 0.65) if "j_hologram" in keys_owned else 0.20)
    )

    proj_jokers: List[JokerCard] = []
    rc_pack_spend = 0.0
    for j in state.jokers:
        jc = copy.copy(j)
        jc.ability = copy.deepcopy(j.ability) if isinstance(j.ability, dict) else {}
        if jc.perishable:
            tally = jc.perish_tally if jc.perish_tally is not None else 5
            if dev_rounds >= tally:
                if not jc.eternal and jc.can_sell:
                    m += 1.0
                    continue
                jc.debuff = True
        if jc.debuff or jc.hidden:
            proj_jokers.append(jc)
            continue

        ab = jc.ability
        ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
        k = jc.key

        if k == "j_popcorn":
            init_pm = float(ab.get("mult", 20.0) or 20.0)
            active_rds = min(float(dev_rounds), max(0.0, init_pm / 4.0))
            if active_rds > 0 and state.ante <= 2:
                m += 1.2 * min(4.0, active_rds)
                cum_excess += 1.2 * min(4.0, active_rds)
            rem_m = max(0.0, init_pm - 4.0 * dev_rounds)
            ab["mult"] = rem_m
            if rem_m <= 0.0:
                if not jc.eternal and jc.can_sell:
                    m += 1.0
                    continue
                jc.debuff = True
        elif k == "j_ice_cream":
            cur_c = float(ex.get("chips", ab.get("chips", 100.0)) if isinstance(ex, dict) else ab.get("chips", 100.0))
            rem_c = max(0.0, cur_c - 12.0 * dev_rounds)
            if isinstance(ex, dict):
                ex["chips"] = rem_c
                ab["extra"] = ex
            if "chips" in ab:
                ab["chips"] = rem_c
            if rem_c <= 0.0:
                if not jc.eternal and jc.can_sell:
                    m += 1.0
                    continue
                jc.debuff = True
        elif k == "j_selzer":
            rem_h = int(ab.get("extra", 10) or 10) - 2 * dev_rounds
            if rem_h <= 0:
                if not jc.eternal and jc.can_sell:
                    m += 1.0
                    continue
                jc.debuff = True
            else:
                ab["extra"] = rem_h
        elif k == "j_turtle_bean":
            cur_hs = int(ab.get("h_size", ex.get("h_size", 5) if isinstance(ex, dict) else 5) or 5)
            rem_hs = cur_hs - dev_rounds
            if rem_hs <= 0:
                if not jc.eternal and jc.can_sell:
                    m += 1.0
                    continue
                jc.debuff = True
            else:
                ab["h_size"] = rem_hs
                if isinstance(ex, dict):
                    ex["h_size"] = rem_hs
                    ab["extra"] = ex

        elif k in ("j_green_joker", "j_ride_the_bus"):
            stall_factor = 1.7 if state.ante <= 3 else (1.1 if state.ante <= 5 else 0.5)
            ab["mult"] = float(ab.get("mult", 0.0) or 0.0) + stall_factor * dev_rounds
        elif k == "j_trousers":
            rate = 2.6 if prim_hand in ("Two Pair", "Full House") else 0.6
            ab["mult"] = float(ab.get("mult", 0.0) or 0.0) + rate * dev_rounds
        elif k == "j_red_card":
            cur_rc_m = float(ab.get("mult", 0.0) or 0.0)
            broke_rc_delay = 2.5 if (cur_rc_m <= 0.0 and int(state.money) < 6) else 0.0
            rc_eff_shops = max(0.0, float(shops_left) - (3.0 if state.ante == 1 else (1.5 if state.ante == 2 else 0.0)) - broke_rc_delay)
            rc_mult_add = 0.72 * rc_eff_shops
            ab["mult"] = cur_rc_m + rc_mult_add
            rc_pack_spend += 1.35 * rc_mult_add
        elif k == "j_flash":
            rate = 1.6 if ("v_reroll_surplus" in vset or "j_chaos" in keys_owned) else 0.7
            ab["mult"] = float(ab.get("mult", 0.0) or 0.0) + rate * shops_left
        elif k == "j_fortune_teller":
            ab["mult"] = float(ab.get("mult", state.tarots_used) or 0.0) + tarot_gen * dev_rounds
        elif k == "j_erosion":
            thinned = (0.9 * dev_rounds if ("j_trading" in keys_owned and not has_burglar_proj) else 0.0) + 0.10 * tarot_gen * dev_rounds
            est_sz = max(20.0, float(len(state.full_deck)) - thinned)
            ab["mult"] = max(0.0, float(state.starting_deck_size) - est_sz) * 4.0
        elif k == "j_square":
            sq_rate = (
                0.4
                if "j_half" in keys_owned
                else (1.5 if (prim_hand in ("Flush", "Straight") or int(state.hand_size or 8) < 4) else 6.5)
            )
            cur_c = float(ex.get("chips", ab.get("chips", 0.0)) or 0.0) + sq_rate * dev_rounds
            if isinstance(ex, dict):
                ex["chips"] = cur_c
                ab["extra"] = ex
            else:
                ab["chips"] = cur_c
        elif k == "j_runner":
            rate = 14.0 if prim_hand in ("Straight", "Straight Flush") else 1.5
            cur_c = float(ex.get("chips", ab.get("chips", 0.0)) or 0.0) + rate * dev_rounds
            if isinstance(ex, dict):
                ex["chips"] = cur_c
                ab["extra"] = ex
            else:
                ab["chips"] = cur_c
        elif k == "j_wee":
            retrig_mult = 1.0 + (1.0 if has_hack else 0.0) + (0.8 if has_chad else 0.0)
            twos_per_rd = max(0.4, (twos_cnt / max(20.0, float(len(state.full_deck)))) * 6.0) * retrig_mult
            cur_c = float(ex.get("chips", ab.get("chips", 0.0)) or 0.0) + 8.0 * twos_per_rd * dev_rounds
            if isinstance(ex, dict):
                ex["chips"] = cur_c
                ab["extra"] = ex
            else:
                ab["chips"] = cur_c
        elif k == "j_castle":
            cur_c = float(ex.get("chips", ab.get("chips", 0.0)) or 0.0) + (0.0 if has_burglar_proj else 4.5 * dev_rounds)
            if isinstance(ex, dict):
                ex["chips"] = cur_c
                ab["extra"] = ex
            else:
                ab["chips"] = cur_c
        elif k == "j_hiker":
            ab["chips"] = float(ab.get("chips", 0.0) or 0.0) + 7.5 * dev_rounds
        elif k == "j_egg":
            jc.sell_cost = int(jc.sell_cost) + 3 * dev_rounds
        elif k == "j_constellation":
            const_cash_boost = (0.45 if int(state.money) >= 22 else (0.22 if int(state.money) >= 14 else 0.0)) + (
                0.25 if ("v_clearance_sale" in vset or "v_overstock_norm" in vset) else 0.0
            )
            pl_rate = 0.65 + const_cash_boost + (0.45 if "v_telescope" in vset or "j_astronomer" in keys_owned else 0.0) + 0.55 * min(3, blue_seals)
            ab["x_mult"] = max(1.0, (_joker_raw_xmult(jc) or 1.0)) + 0.10 * pl_rate * dev_rounds
        elif k == "j_hologram":
            ab["x_mult"] = max(1.0, (_joker_raw_xmult(jc) or 1.0)) + 0.25 * cards_added_rate * dev_rounds
        elif k == "j_vampire":
            has_vamp_feeder = "j_midas_mask" in keys_owned or "j_marble" in keys_owned
            held_vamp_enh = sum(
                (0.20 if c_vh.key in ("c_empress", "c_heirophant", "c_magician") else 0.10)
                for c_vh in state.consumables
                if c_vh.key in ("c_empress", "c_heirophant", "c_magician", "c_lovers", "c_chariot", "c_devil", "c_justice", "c_tower")
            )
            vamp_funded = int(state.money) >= 16 or enh_cnt >= 2 or held_vamp_enh >= 0.10 or has_vamp_feeder or "j_cartomancer" in keys_owned
            if has_vamp_feeder:
                vamp_active_feed = (0.50 * tarot_gen + (0.42 if int(state.money) >= 22 else 0.18)) if (dev_rounds >= 3 and vamp_funded) else 0.0
                enh_feed = (1.4 if "j_midas_mask" in keys_owned else 0.0) + (0.8 if "j_marble" in keys_owned else 0.0) + min(1.0, enh_cnt / 12.0) * 0.6 + 0.12 + vamp_active_feed
                vamp_gain = held_vamp_enh + 0.10 * enh_feed * dev_rounds
            else:
                vamp_active_feed = (0.40 * tarot_gen + (0.32 if int(state.money) >= 22 else (0.20 if int(state.money) >= 12 else 0.08))) if (dev_rounds >= 3 and vamp_funded) else 0.0
                enh_feed = min(1.0, enh_cnt / 8.0) * 0.55 + (0.20 if vamp_funded else 0.12) + vamp_active_feed
                vamp_gain = held_vamp_enh + min(1.20, 0.10 * enh_feed * dev_rounds)
            ab["x_mult"] = max(1.0, (_joker_raw_xmult(jc) or 1.0)) + vamp_gain
        elif k == "j_glass":
            glass_rate = (min(1.2, glass_cnt / 3.0) * 0.30) if glass_cnt > 0 else 0.0
            ab["x_mult"] = max(1.0, (_joker_raw_xmult(jc) or 1.0)) + 0.75 * glass_rate * dev_rounds
        elif k == "j_lucky_cat":
            lucky_rate = (min(1.5, lucky_cnt * 0.30) * (2.0 if has_oops else 1.0) * (1.5 if has_chad else 1.0)) if lucky_cnt > 0 else 0.0
            ab["x_mult"] = max(1.0, (_joker_raw_xmult(jc) or 1.0)) + 0.25 * lucky_rate * dev_rounds
        elif k == "j_obelisk":
            ob_p_sorted = sorted((h.played for h in state.hands.values()), reverse=True)
            max_p = ob_p_sorted[0] if ob_p_sorted else 0
            sec_p = ob_p_sorted[1] if len(ob_p_sorted) > 1 else 0
            ob_runway = max(0, max_p - sec_p)
            cur_ob_x = max(1.0, (_joker_raw_xmult(jc) or 1.0))
            if (max_p >= 9 and ob_runway >= 3) or cur_ob_x >= 1.4:
                eff_ob_rds = min(float(dev_rounds), max(2.0, float(ob_runway) / 1.5)) if ob_runway < 6 else float(dev_rounds)
                ab["x_mult"] = cur_ob_x + 0.22 * eff_ob_rds
        elif k == "j_yorick":
            disc_rate_y = 0.0 if has_burglar_proj else (0.62 + 0.18 * ("v_wasteful" in vset or "j_drunkard" in keys_owned))
            if "j_banner" in keys_owned:
                disc_rate_y *= 0.20
            elif "j_green_joker" in keys_owned:
                disc_rate_y *= 0.35
            elif "j_delayed_grat" in keys_owned:
                disc_rate_y *= 0.65
            ab["x_mult"] = max(1.0, (_joker_raw_xmult(jc) or 1.0)) + disc_rate_y * dev_rounds
        elif k == "j_caino":
            caino_rate = 0.18 if "j_trading" in keys_owned else (0.06 * tarot_gen)
            held_destroy_c = 1.0 if any(c.key in ("c_hanged_man", "c_immolate") for c in state.consumables) else 0.0
            new_cx = max(1.0, (_joker_raw_xmult(jc) or 1.0)) + held_destroy_c + caino_rate * dev_rounds
            ab["caino_xmult"] = new_cx
            ab["x_mult"] = new_cx
        elif k == "j_campfire":
            if same_ante_before_boss or (state.ante == 8 and not _is_post_boss_shop(state)):
                cur_cf = max(1.0, (_joker_raw_xmult(jc) or 1.0))
                nslot_cf, _ = _next_blind_target(state)
                rem_cf_shops = 2 if nslot_cf == "Small" else (1 if nslot_cf == "Big" else 0)
                cf_disc_bonus = 1.35 if ("v_reroll_surplus" in vset or "v_overstock_norm" in vset or "v_clearance_sale" in vset) else 1.0
                if rem_cf_shops <= 0:
                    ab["x_mult"] = cur_cf + (min(0.75, 0.025 * cf_disc_bonus * max(0.0, float(state.money) - 12.0)) if float(state.money) >= 16.0 else 0.0)
                elif rem_cf_shops == 1:
                    ab["x_mult"] = cur_cf + min(0.75, 0.020 * cf_disc_bonus * max(0.0, float(state.money) - 8.0))
                else:
                    ab["x_mult"] = cur_cf + min(1.50, 0.032 * cf_disc_bonus * max(0.0, float(state.money) - 8.0))
            else:
                ab["x_mult"] = 1.0 + min(2.25, 0.25 + 0.03 * max(0.0, m - 8.0))
        elif k == "j_madness":
            is_a8_post_boss = state.ante == 8 and _is_post_boss_shop(state)
            sb_blinds = 2 if is_a8_post_boss else int(round(dev_rounds * (2.0 / 3.0)))
            ab["x_mult"] = max(1.0, (_joker_raw_xmult(jc) or 1.0)) + 0.50 * sb_blinds
        elif k == "j_luchador":
            if dev_rounds >= 3 and not (state.ante >= 8 or (state.ante == 7 and _is_post_boss_shop(state))):
                if not jc.eternal and jc.can_sell:
                    m += max(1.0, float(jc.sell_cost))
                    continue

        proj_jokers.append(jc)

    if rc_pack_spend > 0.0:
        cum_excess = max(0.0, cum_excess - rc_pack_spend)
    if "j_gift" in keys_owned:
        for pj in proj_jokers:
            if not pj.hidden:
                pj.sell_cost = int(pj.sell_cost) + dev_rounds

    liquidation_bonus = (
        0
        if "j_swashbuckler" in keys_owned
        else sum(
            max(0, int(pj.sell_cost) - 2)
            for pj in proj_jokers
            if not pj.eternal and pj.can_sell and not pj.hidden and pj.key == "j_egg"
        )
    )
    if "j_gift" in keys_owned:
        liquidation_bonus += int(1.5 * dev_rounds)
    if liquidation_bonus > 0:
        m += 0.65 * liquidation_bonus
        cum_excess += 0.75 * liquidation_bonus

    mad_cnt = sum(1 for pj in proj_jokers if not pj.debuff and not pj.hidden and pj.key == "j_madness")
    mad_killed_keepers = 0
    if mad_cnt > 0:
        is_a8_post_boss = state.ante == 8 and _is_post_boss_shop(state)
        sb_blinds = (2 if is_a8_post_boss else int(round(dev_rounds * (2.0 / 3.0)))) * mad_cnt
        killable = [pj for pj in proj_jokers if not pj.eternal and not pj.hidden and pj.key != "j_madness"]
        killable.sort(key=lambda x: JOKER_FUTURE_ROLES.get(x.key, (6.0, "util"))[0], reverse=True)
        kills = min(len(killable), sb_blinds)
        for dead_j in killable[:kills]:
            dead_j.debuff = True
            if JOKER_FUTURE_ROLES.get(dead_j.key, (6.0, "util"))[0] >= 18.0:
                mad_killed_keepers += 1
        if state.stake < 4 and sb_blinds >= 2:
            cum_excess *= 0.25

    surviving_keys = {pj.key for pj in proj_jokers if not pj.debuff and not pj.hidden}
    mad_fragile_rds = min(float(dev_rounds), 1.2)
    cert_rds = float(dev_rounds) if "j_certificate" in surviving_keys else (mad_fragile_rds if "j_certificate" in keys_owned else 0.0)
    burnt_rds = float(dev_rounds) if "j_burnt" in surviving_keys else (mad_fragile_rds if "j_burnt" in keys_owned else 0.0)
    space_rds = float(dev_rounds) if "j_space" in surviving_keys else (mad_fragile_rds if "j_space" in keys_owned else 0.0)
    cert_eff_rds = max(0.0, cert_rds - 2.0)
    cert_seals_bonus = 0.06 * cert_eff_rds
    tel_hits_prim_proj = "v_telescope" in vset and (_telescope_target_hand(state) in (prim_hand, None))
    tel_rate = ((0.20 if (mad_cnt > 0 and state.stake < 4) else 0.45) if tel_hits_prim_proj else 0.22) if "v_telescope" in vset else 0.12
    space_base_rate = 0.38 if prim_hand in ("High Card", "Pair") else (0.28 if prim_hand == "Two Pair" else 0.20)
    burnt_rate = 0.0 if has_burglar_proj else (0.45 if "j_banner" in surviving_keys else (0.60 if "j_green_joker" in surviving_keys else 0.85))
    has_perkeo_pl_seed = "v_observatory" in vset or any(c.set == "Planet" for c in state.consumables)
    perkeo_lv_gain = ((0.40 if has_perkeo_pl_seed else 0.14) * float(shops_left)) if "j_perkeo" in surviving_keys else 0.0
    lv_gain = (
        burnt_rate * burnt_rds
        + space_base_rate * (2.0 if has_oops else 1.0) * space_rds
        + 0.62 * min(3.5, float(blue_seals)) * dev_rounds
        + 0.18 * min(1.5, cert_seals_bonus) * cert_eff_rds
        + tel_rate * shops_left
        + perkeo_lv_gain
    )
    dlv_int = int(lv_gain)
    dlv_frac = lv_gain - dlv_int
    deck_thin = -int(
        round(
            (0.9 * dev_rounds if ("j_trading" in keys_owned and not has_burglar_proj) else 0.0)
            + (0.5 * dev_rounds if "j_sixth_sense" in keys_owned else 0.0)
            + (0.10 * tarot_gen * dev_rounds if "j_erosion" in keys_owned else 0.0)
        )
    )
    deck_bloat = int(
        round(
            cert_rds
            + (float(dev_rounds) if ("j_marble" in surviving_keys and "j_vampire" not in surviving_keys and "j_hologram" not in surviving_keys) else 0.0)
        )
    )
    dna_steel_bonus = (
        min(4, int(round(0.18 * min(3, steel_cnt) * dev_rounds / 2.0)))
        if ("j_dna" in keys_owned and steel_cnt >= 1)
        else 0
    )
    proj_steel = (int(round(0.15 * dev_rounds)) if steel_cnt > 0 else 0) + dna_steel_bonus
    proj_enh_added = int(round(0.45 * tarot_gen * dev_rounds)) + dna_steel_bonus
    hiker_chips = int(round(7.5 * dev_rounds)) if "j_hiker" in keys_owned else 0

    invis_cloned_proj = False
    has_live_invis_proj = any(not pj.debuff and not pj.hidden and not pj.eternal and pj.key == "j_invisible" for pj in proj_jokers)
    has_ready_invis_proj = any(not pj.debuff and not pj.hidden and not pj.eternal and _is_ready_invisible(pj) for pj in proj_jokers)
    if (dev_rounds >= 2 or has_ready_invis_proj) and has_live_invis_proj:
        _invis_skip = {"j_invisible", "j_diet_cola", "j_luchador", "j_mr_bones", "j_egg", "j_gift", "j_credit_card", "j_splash"}
        other_non_invis = [o for o in proj_jokers if not o.debuff and not o.hidden and o.key not in _invis_skip]
        strong_xm_invis = _count_strong_xmult(other_non_invis, prim_hand, state=state)
        strong_invis_pool = [
            o for o in other_non_invis
            if (
                (
                    JOKER_FUTURE_ROLES.get(o.key, (0.0, "util"))[1] in ("xmult", "copier")
                    and o.key not in _WEAK_SOLO_XMULT_KEYS
                    and (_count_strong_xmult([o], prim_hand, state=state) >= 1 or JOKER_FUTURE_ROLES.get(o.key, (0.0, "util"))[1] == "copier")
                )
                or (
                    strong_xm_invis >= 1
                    and (
                        o.edition == "polychrome"
                        or float((o.ability or {}).get("mult", 0.0) or 0.0) >= 35.0
                    )
                )
            )
        ]
        if (strong_xm_invis >= 1 and len(strong_invis_pool) >= 2) or (strong_xm_invis >= 1 and len(other_non_invis) <= 2 and strong_invis_pool):
            strong_invis_pool.sort(key=lambda o: JOKER_FUTURE_ROLES.get(o.key, (6.0, "util"))[0], reverse=True)
            clone_src = strong_invis_pool[1] if len(strong_invis_pool) >= 2 else strong_invis_pool[0]
            new_proj_inv: List[JokerCard] = []
            for pj_i in proj_jokers:
                if not invis_cloned_proj and not pj_i.debuff and not pj_i.hidden and not pj_i.eternal and pj_i.key == "j_invisible":
                    cl = copy.copy(clone_src)
                    cl.ability = copy.deepcopy(clone_src.ability) if isinstance(clone_src.ability, dict) else {}
                    cl.edition = None
                    new_proj_inv.append(cl)
                    invis_cloned_proj = True
                else:
                    new_proj_inv.append(pj_i)
            proj_jokers = new_proj_inv

    proj_state = _clone_state_with_mods(
        state,
        proj_jokers,
        money=max(0, int(round(m))),
        vouchers=list(vset),
        hand_lv_deltas={prim_hand: dlv_int} if dlv_int > 0 else None,
        deck_cards_delta=deck_thin + deck_bloat,
        extra_steel=proj_steel,
        hiker_bonus_chips=hiker_chips,
    )
    proj_state.ante = 8
    if int(state.ante) < 8:
        proj_state.boss_rerolled = False
    proj_state.tarots_used = int(state.tarots_used) + int(round(tarot_gen * dev_rounds))
    if "j_idol" in keys_owned and dev_rounds >= 1 and state.full_deck:
        live_non_stone = [c for c in state.full_deck if not c.is_stone and not c.debuff]
        if live_non_stone:
            rs_counts: Dict[Tuple[str, str], int] = {}
            for c_id in live_non_stone:
                k_rs = (str(c_id.rank), str(c_id.suit))
                rs_counts[k_rs] = rs_counts.get(k_rs, 0) + 1
            best_rs, best_rs_cnt = max(rs_counts.items(), key=lambda kv: kv[1])
            if best_rs_cnt / float(len(live_non_stone)) >= 0.45:
                proj_state.targets = {**(state.targets or {}), "idol_rank": best_rs[0], "idol_suit": best_rs[1]}
            else:
                proj_state.targets = {**(state.targets or {}), "idol_rank": "NONE", "idol_suit": "NONE"}
    if "j_ancient" in keys_owned and dev_rounds >= 1:
        proj_state.targets = {**(proj_state.targets or state.targets or {}), "ancient_suit": "__ROTATING__"}
    if prim_hand in proj_state.hands:
        ph = copy.copy(proj_state.hands[prim_hand])
        ph.played += int(round(1.8 * dev_rounds))
        if dlv_frac > 1e-4:
            ph.chips = round(float(ph.chips) + float(ph.l_chips) * dlv_frac, 2)
            ph.mult = round(float(ph.mult) + float(ph.l_mult) * dlv_frac, 2)
        proj_state.hands[prim_hand] = ph
    if "j_drivers_license" in keys_owned:
        tot_enh = enh_cnt + (proj_enh_added if enh_cnt >= 14 else int(0.60 * proj_enh_added))
        for pj in proj_state.jokers:
            if pj.key == "j_drivers_license":
                pj.ability["driver_tally"] = tot_enh
                if tot_enh >= 16:
                    pj.ability["extra"] = 3.0
                    pj.ability["x_mult"] = 3.0

    slot_fill_factor = min(1.0, shops_left / 3.5)
    proj_non_neg_used = sum(1 for pj in proj_jokers if not pj.hidden and pj.edition != "negative")
    proj_open_slots = max(0, base_slots - proj_non_neg_used)
    reversible_non_neg = sum(
        1 for pj in proj_jokers if not pj.hidden and pj.edition != "negative" and not pj.eternal and pj.can_sell
    )
    eff_future_slots = proj_open_slots + 0.72 * reversible_non_neg
    eff_open_slots = (0.0 if state.stake < 4 else 0.30 * proj_open_slots) if mad_cnt > 0 else float(eff_future_slots)
    slot_quality_delta = 0.14 * eff_open_slots * slot_fill_factor - 0.55 * mad_killed_keepers
    if mad_cnt > 0 and state.stake < 4 and dev_rounds >= 3:
        prim_lv_mad = state.hands[prim_hand].level if prim_hand in state.hands else 1
        if prim_lv_mad < 4:
            slot_quality_delta -= 7.5 * min(1.0, float(dev_rounds) / 6.0)
        elif prim_lv_mad < 6 and "v_telescope" not in vset and blue_seals < 3:
            slot_quality_delta -= 2.5 * min(1.0, float(dev_rounds) / 6.0)
        else:
            slot_quality_delta -= 0.45 * min(1.0, float(dev_rounds) / 8.0)
    proj_pillars = _count_pillars(proj_jokers, prim_hand, ante=8, state=proj_state)
    proj_strong_xm = _count_strong_xmult(proj_jokers, prim_hand, state=proj_state)
    cur_pillars = _count_pillars(state.jokers, prim_hand, ante=state.ante, state=state)
    cur_strong_xm = _count_strong_xmult(state.jokers, prim_hand, state=state)
    a1_unscaled_only = (
        state.ante == 1
        and cur_strong_xm == 0
        and cur_pillars["mult"] == 0
        and cur_pillars["chips"] == 0
    )
    if proj_pillars["xmult"] >= 1 and dev_rounds >= 3 and not (mad_cnt > 0 and state.stake < 4) and not a1_unscaled_only:
        slot_quality_delta += 0.24 * min(1.0, float(dev_rounds) / 6.0)
        if 1 <= state.ante <= 3 and dev_rounds >= 10:
            best_clean_xm = 1.0
            for pj_xm in state.jokers:
                if pj_xm.hidden or pj_xm.debuff:
                    continue
                if pj_xm.key in ("j_cavendish", "j_card_sharp", "j_blackboard"):
                    best_clean_xm = max(best_clean_xm, 3.0)
                elif pj_xm.key in ("j_tribe", "j_duo", "j_order") and _is_xmult_archetype_compatible(pj_xm.key, prim_hand, state=state):
                    best_clean_xm = max(best_clean_xm, 3.0 if pj_xm.key == "j_order" else 2.0)
                elif pj_xm.key == "j_baseball":
                    uncomm_early_bb = sum(
                        1 for o_bb in state.jokers
                        if o_bb is not pj_xm and not o_bb.hidden and not o_bb.debuff and int(o_bb.rarity or 1) == 2
                    )
                    if uncomm_early_bb >= 2:
                        best_clean_xm = max(best_clean_xm, min(3.375, 1.5 ** uncomm_early_bb))
                elif pj_xm.key == "j_triboulet":
                    best_clean_xm = max(best_clean_xm, 3.0)
                elif pj_xm.key in ("j_ramen", "j_yorick", "j_caino", "j_stencil", "j_drivers_license"):
                    raw_xm_p = _joker_raw_xmult(pj_xm) or 1.0
                    if raw_xm_p >= 1.75:
                        best_clean_xm = max(best_clean_xm, min(4.0, raw_xm_p))
            if best_clean_xm >= 1.8:
                slot_quality_delta += 0.45 * math.log(best_clean_xm) * min(1.0, float(dev_rounds) / 10.0)
        if state.ante >= 3 and proj_strong_xm >= 2 and dev_rounds >= 2 and state.stake >= 3:
            slot_quality_delta += 0.30 * min(1.0, float(dev_rounds) / 4.0)
            if state.ante >= 4 and proj_strong_xm >= 3:
                slot_quality_delta += 0.16 * min(1.0, float(dev_rounds) / 4.0)
    if "j_baseball" in keys_owned:
        uncomm_now_bb = sum(
            1 for pj in proj_jokers
            if not pj.hidden and not pj.debuff and pj.key != "j_baseball" and int(pj.rarity or 1) == 2
        )
        if state.ante <= 5 and dev_rounds >= 6 and uncomm_now_bb < 2 and (state.ante >= 2 or cur_pillars["mult"] + cur_pillars["chips"] + cur_pillars["xmult"] >= 1) and (uncomm_now_bb >= 1 or int(state.money) >= 22):
            bb_opt_w = 0.38 if int(state.money) >= 35 else (0.16 if int(state.money) >= 18 else 0.04)
            slot_quality_delta += bb_opt_w * float(2 - uncomm_now_bb) * min(1.0, float(dev_rounds) / 10.0)
        if uncomm_now_bb == 0 and (state.ante >= 6 or (state.ante == 5 and int(state.money) < 25)):
            slot_quality_delta -= 0.25 * max(0.75, slot_fill_factor)
    photo_cnt_proj = sum(1 for pj in proj_jokers if not pj.hidden and not pj.debuff and pj.key == "j_photograph")
    _prim_bm_proj = float(state.hands[prim_hand].mult) if prim_hand in state.hands else 2.0
    _has_big_bar_mult_proj = any(
        not jm_pj.debuff and not jm_pj.hidden
        and jm_pj.key in ("j_green_joker", "j_ride_the_bus", "j_supernova", "j_trousers", "j_bootstraps", "j_red_card", "j_flash")
        and (
            float((jm_pj.ability or {}).get("mult", 0.0) or 0.0) >= 20.0
            or (jm_pj.key == "j_supernova" and int(state.hands[prim_hand].played if prim_hand in state.hands else 0) >= 18)
        )
        for jm_pj in state.jokers
    )
    has_photo_partner_p = (
        "j_hanging_chad" in keys_owned
        or "j_sock_and_buskin" in keys_owned
        or (
            _prim_bm_proj >= 8.0
            and not _has_big_bar_mult_proj
            and ("j_blueprint" in keys_owned or "j_brainstorm" in keys_owned)
        )
    )
    has_scoring_base_p = (
        state.ante >= 2
        or (cur_pillars["mult"] + cur_pillars["chips"] + cur_pillars["xmult"] >= 1)
        or (_next_blind_target(state)[0] != "Boss")
    )
    rtb_mult_p = max(
        (float(j.ability.get("mult", 0.0) or 0.0) for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_ride_the_bus"),
        default=0.0,
    )
    if photo_cnt_proj >= 1 and not has_photo_partner_p and (rtb_mult_p >= 6.0 or (state.ante >= 5 and proj_strong_xm >= 2)):
        slot_quality_delta -= 0.30 if rtb_mult_p >= 6.0 else 0.14
    elif photo_cnt_proj >= 1 and has_photo_partner_p and dev_rounds >= 2:
        slot_quality_delta += 0.48 * min(3, photo_cnt_proj) * min(1.0, float(dev_rounds) / 5.0)
    elif photo_cnt_proj >= 1 and not has_photo_partner_p and state.ante <= 4 and not _has_big_bar_mult_proj and shops_left >= 4 and dev_rounds >= 5:
        face_cnt_p = sum(1 for c in state.full_deck if not c.debuff and not c.is_stone and c.rank_id in (11, 12, 13)) if state.full_deck else 12
        if face_cnt_p >= 10:
            photo_opt_b = 0.10 if has_scoring_base_p else 0.05
            slot_quality_delta += photo_opt_b * min(1.0, float(shops_left) / 6.0)
    elif "j_hanging_chad" in keys_owned and photo_cnt_proj == 0 and state.ante <= 6 and shops_left >= 3 and dev_rounds >= 4:
        chad_opt_b = (0.22 if (state.ante <= 5 and strong_xm_now_proj <= 1) else 0.15) if has_scoring_base_p else 0.09
        slot_quality_delta += chad_opt_b * min(1.0, float(shops_left) / 6.0)
    if state.stake >= 3 and state.ante <= 5 and dev_rounds >= 6 and has_scoring_base_p:
        _s_tier_ec_p = {
            "j_mail", "j_rocket", "j_golden", "j_to_the_moon", "j_cloud_9",
            "j_trading", "j_chaos", "j_burglar", "j_egg", "j_business", "j_reserved_parking",
        }
        gold_cnt_p = sum(1 for c in state.full_deck if not c.debuff and c.is_gold) if state.full_deck else 0
        _all_ec_p = _s_tier_ec_p | {"j_todo_list", "j_satellite", "j_cartomancer"}
        if open_slots >= 1 or gold_cnt_p >= 1:
            _all_ec_p = _all_ec_p | {"j_ticket"}
        ec_eng_cnt = 0
        s_ec_eng_cnt = 0
        for pj_ec in proj_jokers:
            if pj_ec.hidden or pj_ec.debuff:
                continue
            if has_burglar_proj and pj_ec.key in ("j_mail", "j_trading", "j_faceless", "j_delayed_grat"):
                continue
            if pj_ec.key in _all_ec_p or (pj_ec.key == "j_riff_raff" and state.ante <= 2 and open_slots >= 1):
                ec_eng_cnt += 1
                if pj_ec.key in _s_tier_ec_p:
                    s_ec_eng_cnt += 1
        if ec_eng_cnt >= 1:
            ec_w_p = min(1.0, float(dev_rounds) / 13.0) * (0.75 if state.ante == 1 else (1.0 if state.ante <= 4 else (0.70 if int(state.money) < 48 else 0.35)))
            slot_quality_delta += (0.36 if s_ec_eng_cnt >= 1 else 0.28) * ec_w_p
            if ec_eng_cnt >= 2 and s_ec_eng_cnt >= 1 and state.ante <= 4 and (state.ante >= 2 or cur_pillars["mult"] + cur_pillars["chips"] + cur_pillars["xmult"] >= 1):
                slot_quality_delta += 0.15 * ec_w_p
    _flat_chip_crutch_keys = {
        "j_blue_joker", "j_banner", "j_sly", "j_wily", "j_clever",
        "j_devious", "j_crafty", "j_odd_todd", "j_scary_face", "j_arrowhead", "j_ice_cream",
    }
    if state.deck != "b_plasma" and dev_rounds >= 2 and proj_pillars["chips"] >= 2:
        flat_chip_crutch_cnt = sum(
            1 for pj_ch in proj_jokers
            if not pj_ch.hidden and not pj_ch.debuff and pj_ch.edition != "negative" and pj_ch.key in _flat_chip_crutch_keys
        )
        scaled_chip_cnt = max(0, proj_pillars["chips"] - flat_chip_crutch_cnt)
        redundant_flat_chips = max(0, flat_chip_crutch_cnt - (0 if scaled_chip_cnt >= 1 else 1))
        if redundant_flat_chips >= 1:
            per_crutch_pen = 0.12 if (proj_pillars["chips"] >= 3 and cur_strong_xm <= 1) else 0.08
            slot_quality_delta -= per_crutch_pen * float(redundant_flat_chips) * slot_fill_factor
    if "j_ancient" in surviving_keys and state.ante >= 4 and not _is_ancient_deck_supported(state) and dev_rounds >= 2:
        slot_quality_delta -= 0.26 * min(1.0, float(dev_rounds) / 6.0)
    if "j_baron" in surviving_keys and state.ante >= 4 and dev_rounds >= 2 and state.full_deck:
        k_kings_sq = sum(1 for c_kb in state.full_deck if not c_kb.debuff and not c_kb.is_stone and c_kb.rank_id == 13)
        if not (k_kings_sq >= 6 or (k_kings_sq >= 5 and "j_mime" in surviving_keys)):
            slot_quality_delta -= 0.22 * min(1.0, float(dev_rounds) / 6.0)
    _flat_mult_crutch_keys = {
        "j_joker", "j_abstract", "j_raised_fist", "j_misprint", "j_gros_michel",
        "j_popcorn", "j_swashbuckler", "j_fortune_teller", "j_jolly", "j_zany",
        "j_mad", "j_crazy", "j_droll", "j_lusty_joker", "j_wrathful_joker",
        "j_greedy_joker", "j_gluttenous_joker", "j_even_steven", "j_smiley",
        "j_walkie_talkie", "j_scholar", "j_shoot_the_moon", "j_half", "j_mystic_summit",
    }
    if state.ante >= 3 and dev_rounds >= 2 and proj_pillars["mult"] >= 4 and proj_strong_xm <= 1:
        flat_mult_crutch_cnt = sum(
            1 for pj_m in proj_jokers
            if not pj_m.hidden and not pj_m.debuff and pj_m.edition not in ("negative", "polychrome") and pj_m.key in _flat_mult_crutch_keys
        )
        redundant_flat_mult = min(flat_mult_crutch_cnt, max(0, proj_pillars["mult"] - 3))
        if redundant_flat_mult >= 1:
            per_mult_crutch_pen = 0.16 if (state.ante >= 4 and proj_strong_xm == 0) else 0.10
            slot_quality_delta -= per_mult_crutch_pen * float(redundant_flat_mult) * slot_fill_factor
    copier_seen_sq = 0
    for pj in proj_jokers:
        if pj.hidden or pj.edition == "negative":
            continue
        _, role = JOKER_FUTURE_ROLES.get(pj.key, (6.0, "util"))
        rv = JOKER_FUTURE_ROLES.get(pj.key, (6.0, "util"))[0]
        if pj.key in ("j_blueprint", "j_brainstorm") and shops_left >= 2:
            best_target_xm_sq = 1.0
            has_strong_target = False
            for o in proj_jokers:
                if (
                    o is not pj
                    and not o.debuff
                    and o.key not in _WEAK_SOLO_XMULT_KEYS
                    and JOKER_FUTURE_ROLES.get(o.key, (0.0, "util"))[1] == "xmult"
                    and _is_active_xmult_joker(o, proj_state)
                ):
                    has_strong_target = True
                    ox_raw = _joker_raw_xmult(o) or 1.0
                    if ox_raw > 1.01:
                        ox_est = ox_raw
                    elif o.key in ("j_cavendish", "j_card_sharp", "j_blackboard", "j_trio", "j_order", "j_drivers_license", "j_acrobat"):
                        ox_est = 3.0
                    elif o.key in ("j_baseball", "j_ancient", "j_bloodstone", "j_triboulet", "j_photograph"):
                        ox_est = 2.25
                    else:
                        ox_est = 2.0
                    if ox_est > best_target_xm_sq:
                        best_target_xm_sq = ox_est
            if not has_strong_target:
                unpaired_base_sq = 0.74 if copier_seen_sq == 0 else (0.08 if (state.stake >= 3 and int(state.money) < 30) else 0.35)
                slot_quality_delta += unpaired_base_sq * min(1.0, float(shops_left) / 5.0)
            else:
                upside_bridge_sq = max(0.0, (2.8 - min(2.8, best_target_xm_sq)) / 1.8) * 0.36 * min(1.0, float(shops_left) / 5.0)
                slot_quality_delta += 0.48 * min(1.0, float(shops_left) / 4.0) + upside_bridge_sq
            copier_seen_sq += 1
        elif pj.key == "j_invisible" and not pj.debuff and not pj.eternal:
            has_keeper = any(
                o is not pj and not o.debuff and JOKER_FUTURE_ROLES.get(o.key, (6.0, "util"))[0] >= 20.0
                for o in proj_jokers
            )
            slot_quality_delta += (0.10 if invis_cloned_proj else (0.28 if has_keeper else 0.12))
        elif pj.key == "j_diet_cola" and not pj.debuff and not pj.eternal:
            slot_quality_delta += 0.10
        elif pj.key == "j_perkeo" and not pj.debuff:
            if "v_observatory" in vset or any(c.key in ("c_cryptid", "c_hermit", "c_temperance") for c in state.consumables):
                slot_quality_delta += 0.26 * min(1.0, float(shops_left) / 4.0)
            elif state.ante >= 5 and cur_strong_xm <= 1:
                slot_quality_delta -= 0.12 * max(0.75, slot_fill_factor)
        elif pj.key == "j_space" and not pj.debuff and state.ante >= 5 and not has_oops and dev_rounds <= 9:
            slot_quality_delta -= 0.16 * max(0.75, slot_fill_factor)
        elif pj.key == "j_dna" and not pj.debuff and dev_rounds >= 3:
            has_dna_target = (steel_cnt + glass_cnt + blue_seals >= 1) or ("j_hologram" in surviving_keys)
            slot_quality_delta += (0.024 if has_dna_target else 0.005) * min(8.0, float(dev_rounds))
        elif pj.key == "j_banner" and not pj.debuff:
            if "j_yorick" in surviving_keys:
                slot_quality_delta -= 0.28
            elif "j_burglar" in surviving_keys:
                slot_quality_delta -= 0.24
            elif "j_green_joker" in surviving_keys and "j_blue_joker" in surviving_keys:
                slot_quality_delta -= 0.14
        elif (
            pj.key == "j_obelisk"
            and not pj.debuff
            and state.ante <= 2
            and max((h.played for h in state.hands.values()), default=0) < 7
            and (_joker_raw_xmult(pj) or 1.0) <= 1.05
        ):
            slot_quality_delta -= 0.22
        elif (
            pj.key == "j_erosion"
            and not pj.debuff
            and len(state.full_deck) >= int(state.starting_deck_size or 52)
            and "j_trading" not in keys_owned
            and not any(c.key in ("c_hanged_man", "c_immolate") for c in state.consumables)
        ):
            slot_quality_delta -= 0.22 * min(1.0, float(dev_rounds) / 6.0)
        elif (
            pj.key == "j_red_card"
            and not pj.debuff
            and state.ante <= 3
            and float(pj.ability.get("mult", 0.0) or 0.0) <= 0.0
            and int(state.money) < 6
        ):
            slot_quality_delta -= 0.22
        elif role == "retrigger" and not pj.debuff and dev_rounds >= 2:
            has_strong_card_trig = any(
                k_on in surviving_keys
                for k_on in ("j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_hiker", "j_lucky_cat", "j_idol")
            )
            has_face_trig = any(
                k_f in surviving_keys for k_f in ("j_photograph", "j_triboulet", "j_smiley", "j_scary_face", "j_business")
            )
            has_strong_low_trig = any(
                k_l in surviving_keys for k_l in ("j_wee", "j_fibonacci", "j_hiker", "j_lucky_cat", "j_bloodstone", "j_idol")
            )
            has_minor_low_trig = any(
                k_l in surviving_keys for k_l in ("j_walkie_talkie", "j_odd_todd", "j_even_steven")
            )
            if pj.key == "j_hanging_chad":
                rt_rate = 0.024 if has_strong_card_trig else 0.010
                slot_quality_delta += rt_rate * min(6.0, float(shops_left))
            elif pj.key == "j_sock_and_buskin":
                rt_rate = 0.028 if has_face_trig else 0.004
                slot_quality_delta += rt_rate * min(8.0, float(shops_left))
            elif pj.key == "j_hack":
                rt_rate = 0.028 if has_strong_low_trig else (0.008 if has_minor_low_trig else 0.004)
                slot_quality_delta += rt_rate * min(8.0, float(shops_left))
            else:
                slot_quality_delta += 0.008 * min(6.0, float(shops_left))
        elif pj.key == "j_photograph" and has_photo_partner_p and not pj.debuff and dev_rounds >= 2:
            slot_quality_delta += 0.015 * min(8.0, float(dev_rounds))
        elif pj.key == "j_oops" and not pj.debuff and ("j_bloodstone" in surviving_keys or "j_lucky_cat" in surviving_keys):
            slot_quality_delta += 0.18

        if not pj.eternal and pj.debuff:
            slot_quality_delta -= 0.20
        elif pj.key == "j_loyalty_card":
            slot_quality_delta -= 0.85 * max(0.70, slot_fill_factor)
        elif pj.key == "j_credit_card" and int(state.money) >= 4:
            slot_quality_delta -= 0.45 * max(0.75, slot_fill_factor)
        elif pj.key == "j_throwback" and not pj.debuff and (_joker_raw_xmult(pj) or 1.0) <= 1.05:
            slot_quality_delta -= 0.25 * max(0.75, slot_fill_factor)
        if pj.eternal:
            if pj.debuff or pj.key in ("j_diet_cola", "j_luchador", "j_invisible", "j_mr_bones"):
                slot_quality_delta -= 0.45
            elif pj.key == "j_egg" and "j_swashbuckler" not in keys_owned:
                slot_quality_delta -= 0.42
            elif rv < 15.0 and pj.edition not in ("polychrome",):
                slot_quality_delta -= 0.24
        elif rv < 0.0 or (role == "xmult" and not _is_xmult_archetype_compatible(pj.key, prim_hand, state=proj_state)):
            incompat_xm_pen = 0.35 if (role == "xmult" and not _is_xmult_archetype_compatible(pj.key, prim_hand, state=proj_state)) else 0.22
            slot_quality_delta -= incompat_xm_pen * slot_fill_factor
            if pj.key in ("j_trio", "j_family") and len(state.full_deck) >= 44:
                rk_cnts_sq: Dict[int, int] = {}
                for c_rk in state.full_deck:
                    if not c_rk.debuff and not c_rk.is_stone:
                        rk_cnts_sq[c_rk.rank_id] = rk_cnts_sq.get(c_rk.rank_id, 0) + 1
                if max(rk_cnts_sq.values(), default=4) <= 4:
                    extra_tf_pen = 0.06 if pj.key == "j_trio" else 0.16
                    slot_quality_delta -= extra_tf_pen * max(0.75, slot_fill_factor)
        if not pj.debuff and pj.key == "j_square" and "j_half" in surviving_keys:
            slot_quality_delta -= 0.28 * max(0.75, slot_fill_factor)
        elif (
            not pj.debuff
            and pj.key == "j_stuntman"
            and int(proj_state.hand_size or 8) <= 7
            and state.deck != "b_checkered"
            and "j_four_fingers" not in surviving_keys
            and "j_smeared" not in surviving_keys
            and (
                (state.hands["Flush"].level if "Flush" in state.hands else 1) >= 6
                or (state.hands["Straight"].level if "Straight" in state.hands else 1) >= 6
                or any(k5 in surviving_keys for k5 in ("j_tribe", "j_order", "j_ancient", "j_bloodstone"))
            )
        ):
            slot_quality_delta -= 0.48
        elif (
            not pj.debuff
            and pj.key == "j_merry_andy"
            and not any(k_dy in surviving_keys for k_dy in ("j_yorick", "j_castle", "j_mail", "j_hit_the_road", "j_trading"))
        ):
            bk_ma = _active_boss_key(state)
            if state.ante <= 2 or bk_ma in ("bl_hook", "bl_manacle"):
                slot_quality_delta -= 0.55
            elif int(proj_state.hand_size or 8) <= 7:
                slot_quality_delta -= 0.32
        elif (
            not pj.debuff
            and pj.key == "j_shoot_the_moon"
            and state.full_deck
            and (state.hands[prim_hand].level if prim_hand in state.hands else 1) <= 3
        ):
            k_q_stm = sum(1 for c in state.full_deck if not c.debuff and not c.is_stone and c.rank_id == 12)
            has_reliable_mult = any(
                o is not pj
                and not o.debuff
                and not o.hidden
                and o.key in _MULT_KEYS
                and o.key not in ("j_shoot_the_moon", "j_raised_fist")
                for o in proj_jokers
            )
            if k_q_stm <= 5 and not has_reliable_mult:
                slot_quality_delta -= 0.24
        elif (
            not pj.debuff
            and pj.key == "j_shortcut"
            and prim_hand not in ("Straight", "Straight Flush")
            and state.hands.get(prim_hand) is not None
            and state.hands[prim_hand].level >= 5
            and (state.hands["Straight"].level if "Straight" in state.hands else 1) + 3 <= state.hands[prim_hand].level
        ):
            slot_quality_delta -= 0.45 * max(0.75, slot_fill_factor)
        elif (
            not pj.debuff
            and state.hands.get(prim_hand) is not None
            and state.hands[prim_hand].level >= 4
            and (
                (pj.key in ("j_jolly", "j_sly") and prim_hand in ("Flush", "Straight", "High Card"))
                or (pj.key in ("j_zany", "j_wily") and prim_hand in ("High Card", "Pair", "Two Pair", "Flush", "Straight"))
                or (pj.key in ("j_mad", "j_clever") and prim_hand in ("High Card", "Pair", "Flush", "Straight"))
                or (pj.key in ("j_crazy", "j_devious") and prim_hand not in ("Straight", "Straight Flush"))
                or (pj.key in ("j_droll", "j_crafty") and prim_hand not in ("Flush", "Straight Flush", "Flush House", "Flush Five"))
            )
        ):
            slot_quality_delta -= 0.16 * slot_fill_factor
        elif pj.key == "j_blackboard" and not pj.debuff and state.full_deck:
            red_cnt = sum(1 for c in state.full_deck if not c.is_stone and not c.is_wild and c.suit in ("Hearts", "Diamonds"))
            red_ratio = red_cnt / max(1.0, float(len(state.full_deck)))
            if "j_burglar" in surviving_keys and red_ratio > 0.25:
                slot_quality_delta -= 0.34
            elif red_ratio > 0.45 and "j_green_joker" in keys_owned:
                slot_quality_delta -= 0.10
            elif red_ratio > 0.48 and dev_rounds <= 2:
                slot_quality_delta -= 0.06
        elif pj.key == "j_tribe" and not pj.debuff and state.deck != "b_checkered" and "j_smeared" not in keys_owned and "j_four_fingers" not in keys_owned:
            fl_lv_tr = state.hands["Flush"].level if "Flush" in state.hands else 1
            max_suit_tr = max(
                (sum(1 for c in state.full_deck if not c.debuff and not c.is_stone and c.suit == s_tr) for s_tr in ("Spades", "Hearts", "Clubs", "Diamonds")),
                default=13,
            )
            if max_suit_tr < 18 and fl_lv_tr < 4:
                slot_quality_delta -= 0.32 * max(0.75, slot_fill_factor)
        elif pj.key == "j_smeared" and not pj.debuff and prim_hand in ("High Card", "Pair", "Two Pair"):
            fl_lv_sm = state.hands["Flush"].level if "Flush" in state.hands else 1
            has_flush_syn_sm = any(
                k_fs in surviving_keys
                for k_fs in (
                    "j_tribe", "j_bloodstone", "j_ancient", "j_arrowhead", "j_onyx_agate",
                    "j_lusty_joker", "j_wrathful_joker", "j_greedy_joker", "j_gluttenous_joker",
                    "j_flower_pot", "j_seeing_double",
                )
            )
            if fl_lv_sm < 4 and not has_flush_syn_sm:
                slot_quality_delta -= 0.28 * max(0.75, slot_fill_factor)
        elif (
            pj.key == "j_seeing_double"
            and not pj.debuff
            and prim_hand == "Pair"
            and "j_smeared" not in surviving_keys
            and "j_splash" not in surviving_keys
        ):
            slot_quality_delta -= 0.12 * max(0.75, slot_fill_factor)

    if state.ante == 8 and _active_boss_key(state) == "bl_final_heart":
        distinct_xm_ch = len({
            pj.key for pj in proj_jokers
            if not pj.hidden and not pj.debuff
            and (JOKER_FUTURE_ROLES.get(pj.key, (0.0, "util"))[1] in ("xmult", "copier") or pj.edition == "polychrome")
            and (_is_active_xmult_joker(pj, proj_state) or pj.edition == "polychrome")
        })
        if distinct_xm_ch >= 2:
            slot_quality_delta += 0.12 * min(3, distinct_xm_ch)

    return proj_state, cum_excess, slot_quality_delta


def _held_consumable_combat_bonus(state: GameState, prim_hand: str, dev_rounds: int = 1) -> float:
    """Immediate log-score combat/economy utility of held consumables in `state.consumables`."""
    bonus = 0.0
    has_obs = state.has_voucher("v_observatory")
    has_cf = state.has_joker("j_campfire")
    for c in state.consumables:
        k = c.key
        if has_obs and c.set == "Planet" and PLANET_HAND_MAP.get(k) == prim_hand:
            bonus += 0.35
        elif k == "c_justice":
            if state.has_joker("j_vampire"):
                bonus += 0.08
            else:
                bk_hc = _active_boss_key(state)
                if c.name == "__probe__":
                    bonus += 0.26 if (int(state.ante) >= 4 and bk_hc in ("bl_final_vessel", "bl_wall", "bl_needle", "bl_flint")) else 0.18
                elif int(state.ante) >= 8:
                    xm_cnt_hc = _count_pillars(state.jokers, prim_hand, state.ante, state=state)["xmult"]
                    bonus += 0.42 if (xm_cnt_hc <= 1 or bk_hc in ("bl_final_vessel", "bl_wall", "bl_needle")) else 0.32
                elif int(state.ante) >= 4 and bk_hc in ("bl_final_vessel", "bl_wall", "bl_needle", "bl_flint"):
                    bonus += 0.36
                elif int(state.ante) >= 6 and sum(1 for dc_g in state.full_deck if dc_g.is_glass) < 3:
                    bonus += 0.32
                else:
                    bonus += 0.22
        elif k in ("c_trance", "c_deja_vu"):
            bonus += 0.18
        elif k == "c_chariot":
            if state.has_joker("j_vampire"):
                bonus += 0.10
            else:
                st_cnt_hc = sum(1 for dc_s in state.full_deck if dc_s.is_steel)
                bonus += 0.26 if (state.has_joker("j_mime") or state.has_joker("j_baron") or (int(state.ante) >= 5 and st_cnt_hc < 4)) else 0.20
        elif k in ("c_death", "c_cryptid"):
            has_copy_gem = any(
                (dc_d.seal in ("Blue", "Red")) or dc_d.is_steel or dc_d.is_glass or dc_d.edition == "polychrome"
                for dc_d in state.full_deck
            )
            bonus += 0.24 if has_copy_gem else 0.14
        elif k == "c_hanged_man" and not has_cf:
            no_thin_j = state.has_joker("j_blue_joker") or state.has_joker("j_hologram")
            bonus += 0.17 if (len(state.full_deck) >= 42 and not no_thin_j) else 0.13
        elif k == "c_immolate" and len(state.full_deck) > 25:
            bonus += 0.06 if dev_rounds <= 0 else 0.18
        elif k in ("c_hermit", "c_temperance"):
            if dev_rounds > 0:
                realizable = (
                    min(20, max(0, int(state.money)))
                    if k == "c_hermit"
                    else min(50, sum(max(0, int(j.sell_cost)) for j in state.jokers))
                )
                bonus += 0.006 * float(realizable)
        elif k in ("c_emperor", "c_high_priestess"):
            bonus += 0.04
        elif not has_cf and k in ("c_empress", "c_heirophant", "c_strength", "c_devil", "c_fool"):
            if k == "c_devil":
                if int(state.ante) >= 5 and not state.has_joker("j_vampire"):
                    bonus += 0.02
                elif int(state.money) >= 12 or state.has_joker("j_vampire"):
                    bonus += 0.14
                else:
                    bonus += 0.05
            elif k == "c_empress" and any(
                not j.debuff and not j.hidden and j.key in ("j_photograph", "j_triboulet", "j_bloodstone", "j_ancient", "j_idol", "j_glass")
                for j in state.jokers
            ):
                has_retrig_emp = any(
                    not j.debuff and not j.hidden and j.key in ("j_hanging_chad", "j_sock_and_buskin", "j_hack", "j_dusk")
                    for j in state.jokers
                )
                bonus += 0.32 if has_retrig_emp else 0.22
            elif k in ("c_empress", "c_heirophant") and state.ante >= 6:
                bonus += 0.045
            elif state.stake >= 3 and state.ante <= 6 and int(state.money) < 22 and not state.has_joker("j_vampire"):
                bonus += 0.035
            else:
                bonus += 0.09
    return bonus


def _luchador_identifiable_on_acorn(jokers: Sequence[JokerCard]) -> bool:
    """Return True if a non-eternal Luchador can be uniquely identified face-down on Amber Acorn."""
    luch = next((j for j in jokers if not j.hidden and not j.eternal and j.can_sell and j.key == "j_luchador"), None)
    if luch is None:
        return False
    if len(jokers) == 1:
        return True
    sig = (luch.edition, int(luch.sell_cost), bool(luch.eternal), bool(luch.perishable), bool(luch.rental))
    return sum(
        1 for j in jokers
        if (j.edition, int(j.sell_cost), bool(j.eternal), bool(j.perishable), bool(j.rental)) == sig
    ) == 1


def _eval_blind_survival(
    state: GameState,
    target_chips: float,
    prim_hand: str,
    boss_blind: Optional[BlindInfo] = None,
    n_samples: int = 4,
    is_ante8_final: bool = False,
) -> Tuple[float, float, float]:
    """Evaluate `(p_clear, mean_score, p25_score)` incorporating exact Luchador, Verdant Leaf, & Mr. Bones rules."""
    p_base, _, mean_b, p25_b = simulate_blind_survival_prob(
        state, state.jokers, target_chips, prim_hand, _XMULT_KEYS, _MULT_KEYS, n_samples=n_samples, boss_blind=boss_blind
    )
    best_p, best_mean, best_p25 = p_base, mean_b, p25_b

    if boss_blind is not None and not boss_blind.disabled:
        luch = next((j for j in state.jokers if not j.hidden and not j.eternal and j.can_sell and j.key == "j_luchador"), None)
        acorn_ok = boss_blind.key != "bl_final_acorn" or _luchador_identifiable_on_acorn(state.jokers)
        if luch is not None and acorn_ok:
            wo_luch = [j for j in state.jokers if j is not luch]
            dis_tgt = target_chips / 3.0 if boss_blind.key == "bl_final_vessel" else (
                target_chips / 2.0 if boss_blind.key == "bl_wall" else target_chips
            )
            pl, _, ml, q25l = simulate_blind_survival_prob(
                state, wo_luch, dis_tgt, prim_hand, _XMULT_KEYS, _MULT_KEYS,
                n_samples=n_samples, boss_blind=None, money_override=max(0, int(state.money) + int(luch.sell_cost)),
            )
            luch_scale = target_chips / max(1.0, dis_tgt)
            ml_eff = ml * luch_scale
            q25l_eff = q25l * luch_scale
            if (pl, q25l_eff, ml_eff) > (best_p, best_p25, best_mean):
                best_p, best_mean, best_p25 = pl, ml_eff, q25l_eff

        n_just_eb = sum(1 for c in state.consumables if c.key == "c_justice" and c.name != "__probe__")
        has_vamp_eb = any(not j.debuff and not j.hidden and j.key == "j_vampire" for j in state.jokers)
        eff_just_factor = 1.0
        if n_just_eb >= 1 and not has_vamp_eb:
            h_bm_j = float(state.hands[prim_hand].mult) if prim_hand in state.hands else 4.0
            has_chad_j = any(not j.debuff and not j.hidden and j.key == "j_hanging_chad" for j in state.jokers)
            has_sock_j = any(not j.debuff and not j.hidden and j.key in ("j_sock_and_buskin", "j_hack", "j_dusk") for j in state.jokers)
            retrig_j = min(4, 1 + (2 if has_chad_j else 0) + (1 if has_sock_j else 0))
            glass_x_j = min(8.0, 2.0 ** min(3, min(2, n_just_eb) * retrig_j))
            flat_jm = 0.0
            for j_m in state.jokers:
                if j_m.debuff or j_m.hidden:
                    continue
                ab_jm = j_m.ability if isinstance(j_m.ability, dict) else {}
                flat_jm += float(ab_jm.get("mult") or ab_jm.get("t_mult") or 0.0)
                if j_m.key == "j_abstract":
                    flat_jm += 3.0 * len(state.jokers)
                elif j_m.key == "j_supernova" and prim_hand in state.hands:
                    flat_jm += float(state.hands[prim_hand].played + 1)
                elif j_m.key == "j_fortune_teller":
                    flat_jm += float(state.tarots_used)
                elif j_m.key == "j_bootstraps":
                    flat_jm += 2.0 * (max(0, int(state.money)) // 5)
                if j_m.edition == "holo":
                    flat_jm += 10.0
            card_phase_m = h_bm_j + (10.0 if any(not j.debuff and j.key in ("j_smiley", "j_fibonacci", "j_onyx_agate") for j in state.jokers) else 0.0)
            hand_mult_boost = max(1.16 if n_just_eb == 1 else 1.32, (card_phase_m * glass_x_j + flat_jm) / max(1.0, card_phase_m + flat_jm))
            hand_mult_boost = min(4.0, hand_mult_boost)
            eff_just_factor = hand_mult_boost if boss_blind.key == "bl_needle" else (3.0 + hand_mult_boost) / 4.0

        if boss_blind.key == "bl_final_leaf" and best_p < 0.99:
            sellables = [j for j in state.jokers if not j.hidden and not j.eternal and j.can_sell]
            sellables.sort(key=lambda x: (JOKER_FUTURE_ROLES.get(x.key, (4.0, "util"))[0], x.sell_cost))
            for sj in sellables:
                wo_sj = [j for j in state.jokers if j is not sj]
                leaf_tgt = target_chips / max(1.0, eff_just_factor)
                pv, _, mv, q25v = simulate_blind_survival_prob(
                    state, wo_sj, leaf_tgt, prim_hand, _XMULT_KEYS, _MULT_KEYS,
                    n_samples=n_samples, boss_blind=None, money_override=max(0, int(state.money) + int(sj.sell_cost)),
                )
                mv_eff = mv * max(1.0, eff_just_factor)
                q25v_eff = q25v * max(1.0, eff_just_factor)
                if (pv, q25v_eff, mv_eff) > (best_p, best_p25, best_mean):
                    best_p, best_mean, best_p25 = pv, mv_eff, q25v_eff

        if n_just_eb >= 1 and best_p < 0.96 and boss_blind.key != "bl_final_leaf":
            pj, _, mj, q25j = simulate_blind_survival_prob(
                state, state.jokers, target_chips / max(1.0, eff_just_factor), prim_hand, _XMULT_KEYS, _MULT_KEYS,
                n_samples=n_samples, boss_blind=boss_blind,
            )
            if (pj, q25j * eff_just_factor, mj * eff_just_factor) > (best_p, best_p25, best_mean):
                best_p, best_mean, best_p25 = pj, mj * eff_just_factor, q25j * eff_just_factor

    if best_p < 0.99 and any(not j.hidden and not j.debuff and j.key == "j_mr_bones" for j in state.jokers):
        pb, _, _, _ = simulate_blind_survival_prob(
            state, state.jokers, target_chips * 0.26, prim_hand, _XMULT_KEYS, _MULT_KEYS, n_samples=n_samples, boss_blind=boss_blind
        )
        if boss_blind is not None and not boss_blind.disabled and n_just_eb >= 1 and not has_vamp_eb and boss_blind.key != "bl_final_leaf" and eff_just_factor > 1.0:
            pb_j, _, _, _ = simulate_blind_survival_prob(
                state, state.jokers, (target_chips * 0.26) / max(1.0, eff_just_factor),
                prim_hand, _XMULT_KEYS, _MULT_KEYS, n_samples=n_samples, boss_blind=boss_blind,
            )
            pb = max(pb, pb_j)
        if pb > best_p:
            if is_ante8_final:
                best_p = pb
            elif boss_blind is None:
                best_p = best_p + 0.18 * (pb - best_p)
            else:
                wo_b_cur = [j for j in state.jokers if j.key != "j_mr_bones"]
                nxt_sb_t = float(base_blind_amount(min(8, int(state.ante) + 1), state.stake)) * (
                    2.0 if state.deck == "b_plasma" else 1.0
                )
                p_nxt_sb, _, _, _ = simulate_blind_survival_prob(
                    state, wo_b_cur, nxt_sb_t, prim_hand, _XMULT_KEYS, _MULT_KEYS, n_samples=max(2, n_samples // 2), boss_blind=None
                )
                bones_w = 0.25 + 0.60 * p_nxt_sb
                if (
                    boss_blind.key in (
                        "bl_needle", "bl_wall", "bl_plant", "bl_eye", "bl_water",
                        "bl_flint", "bl_psychic", "bl_mark", "bl_pillar",
                        "bl_club", "bl_goad", "bl_head", "bl_window", "bl_mouth",
                        "bl_arm", "bl_manacle",
                    )
                    and best_p < 0.35
                    and pb >= 0.85
                ):
                    bones_w = max(bones_w, 0.72)
                best_p = best_p + bones_w * (pb - best_p)

    has_stm_eb = any(not j.hidden and not j.debuff and j.key == "j_shoot_the_moon" for j in state.jokers)
    has_bar_eb = any(not j.hidden and not j.debuff and j.key == "j_baron" for j in state.jokers)
    if (
        (has_stm_eb or has_bar_eb)
        and best_p > 0.50
        and len(state.full_deck) >= 34
        and not any(not j.hidden and not j.debuff and j.key == "j_mr_bones" for j in state.jokers)
        and not (boss_blind is not None and not boss_blind.disabled and boss_blind.key == "bl_plant")
    ):
        k_targets = sum(
            1 for c in state.full_deck
            if not c.debuff and (
                c.is_steel
                or (has_stm_eb and not c.is_stone and c.rank_id == 12)
                or (has_bar_eb and not c.is_stone and c.rank_id == 13)
            )
        )
        if 0 < k_targets <= 7:
            probe_p8 = [
                PlayingCard(index=991, sort_id=991, rank="8", rank_id=8, suit="Spades", base_chips=8),
                PlayingCard(index=992, sort_id=992, rank="8", rank_id=8, suit="Clubs", base_chips=8),
            ]
            plain_res = score_hand(state, probe_p8, [], list(state.jokers))
            hands_est = 4 + (1 if "v_grabber" in state.vouchers else 0) + (1 if "v_nacho_tong" in state.vouchers else 0) - (1 if "v_hieroglyph" in state.vouchers else 0)
            if float(max(1, hands_est)) * float(plain_res.expected_score) < target_chips * 0.85:
                n_dk = len(state.full_deck)
                is_water_eb = boss_blind is not None and not boss_blind.disabled and boss_blind.key == "bl_water"
                is_manacle_eb = boss_blind is not None and not boss_blind.disabled and boss_blind.key == "bl_manacle"
                disc_cards_seen = 0 if (state.has_joker("j_burglar") or is_water_eb) else (
                    15 if ("v_wasteful" in state.vouchers or state.has_joker("j_drunkard")) else 11
                )
                hs_eb = max(6, int(state.hand_size or 8) - (1 if is_manacle_eb else 0))
                m_seen = min(n_dk, hs_eb + disc_cards_seen + 3 * max(0, hands_est - 1))
                if n_dk - m_seen >= k_targets:
                    p_zero = math.comb(n_dk - m_seen, k_targets) / math.comb(n_dk, k_targets)
                    p_brick = p_zero
                    if float(max(1, hands_est)) * float(plain_res.expected_score) < target_chips * 0.45 and m_seen >= 1:
                        t_rank = "Queen" if has_stm_eb else "King"
                        t_rid = 12 if has_stm_eb else 13
                        probe_t1 = [PlayingCard(index=993, sort_id=993, rank=t_rank, rank_id=t_rid, suit="Hearts", base_chips=10)]
                        one_t_res = score_hand(state, probe_p8, probe_t1, list(state.jokers))
                        if float(one_t_res.expected_score) + float(max(0, hands_est - 1)) * float(plain_res.expected_score) < target_chips * 0.85:
                            p_one = (
                                math.comb(k_targets, 1) * math.comb(n_dk - k_targets, m_seen - 1) / math.comb(n_dk, m_seen)
                                if (n_dk - k_targets >= m_seen - 1)
                                else 0.0
                            )
                            p_brick = min(0.85, p_zero + 0.70 * p_one)
                    best_p = min(best_p, max(0.05, 1.0 - p_brick))

    return best_p, best_mean, best_p25


def _eval_ante8_showdown_mixture(
    proj_83: GameState,
    prim_hand: str,
    ns: int,
    known_a8_boss_key: str = "",
    exclude_boss_key: str = "",
    inter_bosses: int = 0,
    cur_boss_intact_prob: float = 1.0,
    use_real_heart: bool = False,
    allow_luchador_a8: bool = True,
) -> Tuple[float, float, float, float]:
    """Evaluate exact survival `(p_83, mean_83, p25_83, eff_target_83)` over Ante 8's 5 Showdown Bosses."""
    t_norm = float(base_blind_amount(8, proj_83.stake)) * (4.0 if proj_83.deck == "b_plasma" else 2.0)
    has_chicot = any(not j.hidden and not j.debuff and j.key == "j_chicot" for j in proj_83.jokers)
    can_reroll_a8 = (
        ("v_directors_cut" in proj_83.vouchers or "v_retcon" in proj_83.vouchers)
        and (not proj_83.boss_rerolled or "v_retcon" in proj_83.vouchers)
        and (int(proj_83.money) - int(proj_83.bankrupt_at)) >= 10
    )

    if known_a8_boss_key:
        t_known = t_norm * 3.0 if known_a8_boss_key == "bl_final_vessel" else t_norm
        b_info = BlindInfo(name=known_a8_boss_key, key=known_a8_boss_key, chips_needed=int(t_known), boss=True, disabled=has_chicot, debuff={})
        pk, mk, qk = _eval_blind_survival(proj_83, t_known, prim_hand, boss_blind=b_info, n_samples=ns, is_ante8_final=True)
        if any(not j.hidden and not j.debuff and j.key == "j_mr_bones" for j in proj_83.jokers) and cur_boss_intact_prob < 0.999:
            wo_b_kn = _clone_state_with_mods(
                proj_83, [j for j in proj_83.jokers if j.key != "j_mr_bones"], money=proj_83.money, vouchers=proj_83.vouchers
            )
            pk_wo = _eval_blind_survival(wo_b_kn, t_known, prim_hand, boss_blind=b_info, n_samples=max(2, ns // 2), is_ante8_final=False)[0]
            pk = float(cur_boss_intact_prob) * pk + (1.0 - float(cur_boss_intact_prob)) * pk_wo
        if can_reroll_a8 and not has_chicot:
            rerolled = _clone_state_with_mods(proj_83, proj_83.jokers, money=int(proj_83.money) - 10, vouchers=proj_83.vouchers)
            rerolled.boss_rerolled = True
            pr, mr, qr, tr = _eval_ante8_showdown_mixture(
                rerolled, prim_hand, ns, known_a8_boss_key="", exclude_boss_key=known_a8_boss_key, inter_bosses=inter_bosses, cur_boss_intact_prob=cur_boss_intact_prob,
                use_real_heart=True, allow_luchador_a8=allow_luchador_a8,
            )
            if pr > pk + 0.01:
                return pr, mr, qr, tr
        return max(1e-4, min(0.998, pk)), mk, qk, t_known

    p_norm, mean_norm, p25_norm = _eval_blind_survival(proj_83, t_norm, prim_hand, boss_blind=None, n_samples=ns, is_ante8_final=True)
    if has_chicot:
        return p_norm, mean_norm, p25_norm, t_norm

    has_copier = any(not j.hidden and not j.debuff and j.key in ("j_blueprint", "j_brainstorm") for j in proj_83.jokers)
    p_acorn = _eval_blind_survival(proj_83, t_norm * (1.18 if has_copier else 1.0), prim_hand, boss_blind=None, n_samples=ns, is_ante8_final=True)[0]

    has_luch = allow_luchador_a8 and any(not j.hidden and not j.eternal and j.can_sell and j.key == "j_luchador" for j in proj_83.jokers)
    vessel_b = (
        BlindInfo(name="Violet Vessel", key="bl_final_vessel", chips_needed=int(t_norm * 3.0), boss=True, disabled=False, debuff={})
        if has_luch
        else None
    )
    p_vessel, _, _ = _eval_blind_survival(proj_83, t_norm * 3.0, prim_hand, boss_blind=vessel_b, n_samples=ns, is_ante8_final=True)

    all_eternal_or_single = sum(1 for j in proj_83.jokers if not j.hidden and not j.eternal and j.can_sell) == 0
    if proj_83.jokers and (all_eternal_or_single or bool(exclude_boss_key)):
        leaf_b = BlindInfo(name="Verdant Leaf", key="bl_final_leaf", chips_needed=int(t_norm), boss=True, disabled=False, debuff={})
        p_leaf, _, _ = _eval_blind_survival(proj_83, t_norm, prim_hand, boss_blind=leaf_b, n_samples=ns, is_ante8_final=True)
    else:
        p_leaf = p_norm

    if use_real_heart:
        heart_b = BlindInfo(name="Crimson Heart", key="bl_final_heart", chips_needed=int(t_norm), boss=True, disabled=False, debuff={})
        p_heart = _eval_blind_survival(proj_83, t_norm, prim_hand, boss_blind=heart_b, n_samples=ns, is_ante8_final=True)[0]
    else:
        p_heart = _eval_blind_survival(proj_83, t_norm * 1.35, prim_hand, boss_blind=None, n_samples=ns, is_ante8_final=True)[0]
    bell_b = BlindInfo(name="Cerulean Bell", key="bl_final_bell", chips_needed=int(t_norm), boss=True, disabled=False, debuff={})
    p_bell, _, _ = _eval_blind_survival(proj_83, t_norm, prim_hand, boss_blind=bell_b, n_samples=ns, is_ante8_final=True)

    keyed_probs = [
        ("bl_final_bell", p_bell),
        ("bl_final_acorn", p_acorn),
        ("bl_final_vessel", p_vessel),
        ("bl_final_leaf", p_leaf),
        ("bl_final_heart", p_heart),
    ]
    boss_probs = [pb for bk, pb in keyed_probs if bk != exclude_boss_key] or [p_norm]
    n_bp = len(boss_probs)
    if "v_retcon" in proj_83.vouchers and can_reroll_a8:
        p_mix = max(boss_probs)
        eff_tgt = t_norm
    elif can_reroll_a8 and n_bp >= 2:
        tot_b = sum(boss_probs)
        p_mix = (1.0 / n_bp) * sum(max(pb, (tot_b - pb) / (n_bp - 1)) for pb in boss_probs)
        eff_tgt = t_norm * (1.0 if exclude_boss_key == "bl_final_vessel" else 1.08)
    else:
        p_mix = sum(boss_probs) / n_bp
        eff_tgt = t_norm * (1.05 if exclude_boss_key == "bl_final_vessel" else 1.50)

    if any(not j.hidden and not j.debuff and j.key == "j_mr_bones" for j in proj_83.jokers):
        wo_bones = _clone_state_with_mods(
            proj_83, [j for j in proj_83.jokers if j.key != "j_mr_bones"], money=proj_83.money, vouchers=proj_83.vouchers
        )
        t_82_big = float(base_blind_amount(8, proj_83.stake)) * (3.0 if proj_83.deck == "b_plasma" else 1.5)
        p_intact_82 = _eval_blind_survival(wo_bones, t_82_big, prim_hand, boss_blind=None, n_samples=ns, is_ante8_final=False)[0]
        p_intact = float(cur_boss_intact_prob) * (p_intact_82 ** (1.0 + 0.45 * max(0, inter_bosses))) * (0.82 ** max(0, inter_bosses))
        p_no_bones = _eval_blind_survival(wo_bones, eff_tgt, prim_hand, boss_blind=None, n_samples=ns, is_ante8_final=False)[0]
        p_mix = p_intact * p_mix + (1.0 - p_intact) * p_no_bones

    return max(1e-4, min(0.998, p_mix)), mean_norm, p25_norm, eff_tgt


def _should_reroll_boss_common(
    state: GameState,
    prim_hand: str,
    boss_key: str,
    p_cur: float,
    mean_cur: float,
    raw_boss_tgt: float,
    p_alt: float,
    mean_alt: float,
    alt_boss_tgt: float,
    avail_cash: int,
    ox_threatens_wallet: bool,
) -> bool:
    if not boss_key or state.has_joker("j_chicot"):
        return False
    if boss_key == "bl_final_vessel":
        return mean_cur < raw_boss_tgt * 1.50 or p_cur < 0.96
    if state.ante == 8:
        if p_cur >= 0.72 or (p_cur >= 0.58 and mean_cur >= raw_boss_tgt * 1.15):
            return False
        if p_cur <= 0.08 and (p_alt >= 0.04 or mean_alt > mean_cur * 1.15):
            return True
        if not state.has_voucher("v_retcon"):
            p_ves_chk, _, _ = _eval_blind_survival(state, raw_boss_tgt * 3.0, prim_hand, boss_blind=None, n_samples=4, is_ante8_final=True)
            if boss_key == "bl_final_heart":
                if p_ves_chk < 0.35 and (
                    p_cur >= 0.58
                    or (p_cur >= 0.50 and mean_cur >= raw_boss_tgt * 1.10)
                ):
                    return False
                return p_alt > p_cur + 0.10
            if p_ves_chk < 0.35 and (
                p_cur >= 0.45
                or (p_cur >= 0.32 and mean_cur >= raw_boss_tgt * 1.02)
            ):
                return False
            return p_alt > p_cur + 0.16
        return p_alt > p_cur + 0.10
    if ox_threatens_wallet and (avail_cash >= 22 or ((state.has_joker("j_bull") or state.has_joker("j_bootstraps")) and avail_cash >= 15)):
        xm_p_ox = _count_pillars(state.jokers, prim_hand, state.ante, state=state)["xmult"]
        has_cash_sc_ox = state.has_joker("j_bull") or state.has_joker("j_bootstraps")
        if state.ante >= 5 and not has_cash_sc_ox and p_cur >= 0.88 and p_alt < (0.72 if avail_cash >= 32 else 0.86):
            return False
        sharp_sole_xm = state.has_joker("j_card_sharp") and xm_p_ox <= 1 and state.ante >= 5 and avail_cash < 65
        if sharp_sole_xm and p_cur >= 0.85:
            return False
        if avail_cash >= 32 and p_alt >= 0.72:
            return True
        return p_alt >= p_cur - (0.12 if (has_cash_sc_ox and p_alt >= 0.65) else 0.05)
    face_cnt = sum(1 for c in state.full_deck if c.is_face())
    face_joker = any(
        state.has_joker(k)
        for k in (
            "j_photograph", "j_triboulet", "j_baron", "j_shoot_the_moon", "j_sock_and_buskin",
            "j_scary_face", "j_smiley", "j_pareidolia",
        )
    )
    mark_joker = any(
        state.has_joker(k)
        for k in (
            "j_baron", "j_shoot_the_moon", "j_photograph",
            "j_triboulet", "j_sock_and_buskin", "j_blackboard",
            "j_smiley", "j_scary_face", "j_pareidolia",
        )
    )
    if boss_key == "bl_mark" and state.has_joker("j_pareidolia") and (
        state.has_joker("j_blackboard") or state.has_joker("j_card_sharp") or prim_hand != "High Card"
    ):
        if p_alt > p_cur + 0.06 or p_cur < 0.75:
            return True
    if (boss_key == "bl_plant" and (face_joker or face_cnt >= 10)) or (boss_key == "bl_mark" and mark_joker):
        if state.ante < 8 and p_cur >= 0.80 and mean_cur >= raw_boss_tgt * 1.12:
            return False
        if (p_cur < 0.85 or mean_cur < raw_boss_tgt * 1.35) and p_alt > p_cur + 0.10:
            return True
    if boss_key == "bl_eye":
        prim_lvl = state.hands[prim_hand].level if prim_hand in state.hands else 1
        broke_eye = state.ante < 8 and (avail_cash - 10) < 8
        if (
            prim_hand in ("Pair", "High Card")
            and prim_lvl >= 4
            and (
                (broke_eye and p_cur < 0.50 and p_alt > p_cur + 0.14)
                or (not broke_eye and p_cur < 0.85 and p_alt > p_cur + 0.10)
            )
        ) or (not broke_eye and avail_cash >= 22 and p_cur < 0.65 and p_alt > p_cur + 0.14):
            return True
    if state.ante < 8 and boss_key == "bl_house" and prim_hand == "High Card" and not any(
        state.has_joker(k) for k in ("j_shoot_the_moon", "j_baron", "j_blackboard")
    ):
        return False
    if state.ante < 8 and (p_cur >= 0.80 or (p_cur >= 0.72 and mean_cur >= raw_boss_tgt * 1.12)):
        return False
    if state.stake >= 3 and state.ante <= 3 and (avail_cash - 10) < 25 and (p_cur >= 0.45 or (p_cur >= 0.32 and mean_cur >= raw_boss_tgt * 1.05)):
        return False
    if state.ante < 8 and (avail_cash - 10) < 12:
        ratio_cur_b = mean_cur / max(1.0, raw_boss_tgt)
        ratio_alt_b = mean_alt / max(1.0, alt_boss_tgt)
        broke_p_cap = 0.58 if state.ante >= 6 else 0.45
        return p_cur < broke_p_cap and (p_alt > p_cur + 0.08 or (p_cur < 0.15 and ratio_alt_b > ratio_cur_b * 1.22))
    if state.ante < 8 and (
        boss_key in (
            "bl_pillar", "bl_hook", "bl_fish", "bl_house", "bl_wheel",
            "bl_club", "bl_goad", "bl_head", "bl_window", "bl_arm", "bl_tooth", "bl_manacle",
        )
        or (boss_key == "bl_water" and prim_hand in ("High Card", "Pair"))
    ):
        return p_cur < (0.60 if state.ante >= 6 else 0.48) and p_alt > p_cur + 0.10
    if state.ante < 8 and (avail_cash - 10) < 15 and p_cur >= 0.65 and mean_cur >= raw_boss_tgt * 1.25:
        return False
    if state.ante < 8 and (avail_cash - 10) < 8 and state.has_joker("j_ancient") and p_cur >= 0.35:
        return p_alt > p_cur + 0.18
    ratio_cur = mean_cur / max(1.0, raw_boss_tgt)
    ratio_alt = mean_alt / max(1.0, alt_boss_tgt)
    if p_cur < 0.42 and ratio_alt > ratio_cur * 1.25 and (p_alt > p_cur + 0.12 or (p_cur <= 0.01 and ratio_alt > ratio_cur * 1.35)):
        return True
    req_gain = 0.22 if (state.ante < 8 and (avail_cash - 10) < 12) else (0.16 if (state.ante < 8 and (avail_cash - 10) < 20) else 0.12)
    return p_alt > p_cur + req_gain


def evaluate_state_utility(state: GameState, n_samples: Optional[int] = None) -> float:
    """Compute unified scalar log-utility `log U(s)` for any shop/pack state across Antes 1-8."""
    fast_env = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    ns = n_samples if n_samples is not None else (2 if fast_env else 4)
    prim_hand, _ = infer_primary_hand_and_suit(state)
    next_slot, next_tgt = _next_blind_target(state)
    boss_key = _active_boss_key(state)
    raw_boss_tgt = _raw_boss_target(state)
    boss_tgt = _effective_boss_target(state)
    boss_dict = state.blind_choices.get("Boss") or {}
    boss_blind = (
        BlindInfo(
            name=str(boss_dict.get("name") or ""),
            key=boss_key,
            chips_needed=int(raw_boss_tgt),
            boss=True,
            disabled=any(not j.hidden and not j.debuff and j.key == "j_chicot" for j in state.jokers),
            debuff={},
        )
        if boss_key
        else None
    )
    dev_rounds, shops_left = _remaining_horizon(state)
    is_final_boss_next = state.ante == 8 and next_slot == "Boss"

    avail_cash = int(state.money) - int(state.bankrupt_at)
    has_boss_reroll_v = (
        (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon"))
        and (not state.boss_rerolled or state.has_voucher("v_retcon"))
    )
    can_reroll_boss = has_boss_reroll_v and avail_cash >= 10

    gate1_tgt = raw_boss_tgt if next_slot == "Boss" else next_tgt
    is_needle_next_shop = (
        not fast_env
        and next_slot == "Boss"
        and boss_key == "bl_needle"
        and (state.state_name == "SHOP" or "PACK" in str(state.state_name or ""))
    )
    if is_needle_next_shop:
        ns_imm = max(ns, 16)
    elif (
        not fast_env
        and n_samples is None
        and next_slot == "Boss"
        and state.state_name == "SHOP"
        and state.full_deck
        and 0 < sum(1 for c in state.full_deck if not c.debuff and c.is_glass) <= 3
    ):
        ns_imm = max(ns, 6)
    else:
        ns_imm = ns
    has_mad_next = (
        next_slot in ("Small", "Big")
        and state.state_name != "SELECTING_HAND"
        and any(not j.hidden and not j.debuff and j.key == "j_madness" for j in state.jokers)
    )
    most_played_ox_pre = str((state.targets or {}).get("most_played_poker_hand") or "") or (
        max(state.hands.items(), key=lambda kv: kv[1].played)[0] if state.hands else ""
    )
    if has_mad_next:
        mad_j_base = [copy.copy(j) for j in state.jokers]
        for mj in mad_j_base:
            if not mj.hidden and not mj.debuff and mj.key == "j_madness":
                mj.ability = copy.deepcopy(mj.ability) if isinstance(mj.ability, dict) else {}
                mj.ability["x_mult"] = max(1.0, (_joker_raw_xmult(mj) or 1.0)) + 0.50
        killable_m = [mj for mj in mad_j_base if not mj.hidden and not mj.eternal and mj.key != "j_madness"]
        if not killable_m:
            st_m0 = _clone_state_with_mods(state, mad_j_base, money=int(state.money), vouchers=state.vouchers)
            p_next, mean_next, p25_next = _eval_blind_survival(
                st_m0, gate1_tgt, prim_hand, boss_blind=None, n_samples=ns_imm, is_ante8_final=False
            )
        elif len(killable_m) == 1:
            st_m1 = _clone_state_with_mods(
                state, [mj for mj in mad_j_base if mj is not killable_m[0]], money=int(state.money), vouchers=state.vouchers
            )
            p_next, mean_next, p25_next = _eval_blind_survival(
                st_m1, gate1_tgt, prim_hand, boss_blind=None, n_samples=ns_imm, is_ante8_final=False
            )
        else:
            killable_m.sort(key=lambda x: JOKER_FUTURE_ROLES.get(x.key, (6.0, "util"))[0], reverse=True)
            st_ma = _clone_state_with_mods(
                state, [mj for mj in mad_j_base if mj is not killable_m[0]], money=int(state.money), vouchers=state.vouchers
            )
            st_mb = _clone_state_with_mods(
                state, [mj for mj in mad_j_base if mj is not killable_m[-1]], money=int(state.money), vouchers=state.vouchers
            )
            pa, ma, qa = _eval_blind_survival(st_ma, gate1_tgt, prim_hand, boss_blind=None, n_samples=ns_imm, is_ante8_final=False)
            pb, mb, qb = _eval_blind_survival(st_mb, gate1_tgt, prim_hand, boss_blind=None, n_samples=ns_imm, is_ante8_final=False)
            p_next, mean_next, p25_next = 0.5 * (pa + pb), 0.5 * (ma + mb), 0.5 * (qa + qb)
    else:
        ox_hits_build = (
            most_played_ox_pre == prim_hand
            or (state.has_joker("j_burglar") and most_played_ox_pre in ("High Card", "Pair") and prim_hand in ("High Card", "Pair", "Two Pair"))
        )
        ox_zero_cash_sc = (
            next_slot == "Boss"
            and boss_key == "bl_ox"
            and not state.has_joker("j_chicot")
            and ox_hits_build
            and int(state.money) > 0
            and (state.has_joker("j_bootstraps") or state.has_joker("j_bull"))
        )
        eval_imm_st = (
            _clone_state_with_mods(state, state.jokers, money=0, vouchers=state.vouchers)
            if ox_zero_cash_sc
            else state
        )
        p_next, mean_next, p25_next = _eval_blind_survival(
            eval_imm_st,
            gate1_tgt,
            prim_hand,
            boss_blind=boss_blind if next_slot == "Boss" else None,
            n_samples=ns_imm,
            is_ante8_final=is_final_boss_next,
        )
    ox_hits_wallet = (
        most_played_ox_pre == prim_hand
        or (state.has_joker("j_burglar") and most_played_ox_pre in ("High Card", "Pair") and prim_hand in ("High Card", "Pair", "Two Pair"))
    )
    ox_threatens_wallet = (
        state.ante >= 3
        and boss_key == "bl_ox"
        and not state.has_joker("j_chicot")
        and ox_hits_wallet
        and avail_cash >= (15 if (state.has_joker("j_bootstraps") or state.has_joker("j_bull")) else 22)
    )
    generic_boss_tgt = float(base_blind_amount(state.ante, state.stake)) * (4.0 if state.deck == "b_plasma" else 2.0)
    if next_slot == "Boss" and can_reroll_boss and boss_key:
        rerolled_state = _clone_state_with_mods(state, state.jokers, money=int(state.money) - 10, vouchers=state.vouchers)
        rerolled_state.boss_rerolled = True
        if is_final_boss_next:
            pr, mr, q25r, alt_tgt_r = _eval_ante8_showdown_mixture(
                rerolled_state, prim_hand, ns, known_a8_boss_key="", exclude_boss_key=boss_key, use_real_heart=True, allow_luchador_a8=True
            )
        else:
            alt_tgt_r = generic_boss_tgt * 1.18
            pr, mr, q25r = _eval_blind_survival(
                rerolled_state, alt_tgt_r, prim_hand, boss_blind=None, n_samples=ns, is_ante8_final=False
            )
        if _should_reroll_boss_common(
            state, prim_hand, boss_key, p_next, mean_next, gate1_tgt, pr, mr, alt_tgt_r, avail_cash, ox_threatens_wallet
        ):
            p_next, mean_next, p25_next = pr, mr, q25r

    cons_bonus = _held_consumable_combat_bonus(state, prim_hand, dev_rounds=dev_rounds)

    if dev_rounds <= 0:
        eff_tgt = generic_boss_tgt if (next_slot == "Boss" and can_reroll_boss and boss_key == "bl_final_vessel") else gate1_tgt
        margin = 0.22 * math.log(max(1e-4, p25_next / max(1.0, eff_tgt))) + 0.12 * math.log(
            max(1e-4, mean_next / max(1.0, eff_tgt))
        )
        term_surv_u = 1.85 * p_next + 0.75 * math.log(max(0.16, p_next))
        term_shop_cash = 0.0
        if state.state_name == "SHOP" or "PACK" in str(state.state_name or ""):
            has_term_cash_sc = state.has_joker("j_bull") or state.has_joker("j_bootstraps") or state.has_joker("j_campfire")
            if has_term_cash_sc:
                cash_w_term = 0.0040 if p_next < 0.88 else (0.0030 if p_next < 0.985 else 0.0010)
            else:
                cash_w_term = 0.00010 if p_next < 0.96 else 0.00004
            term_shop_cash = cash_w_term * min(60.0, float(max(0, int(state.money))))
        return term_surv_u + margin + cons_bonus + term_shop_cash

    log_boss_term = 0.0
    p_boss_val = 1.0
    bones_intact_to_cur_boss = 1.0
    if next_slot != "Boss" and any(not j.hidden and not j.debuff and j.key == "j_mr_bones" for j in state.jokers):
        wo_b_sb = _clone_state_with_mods(
            state, [j for j in state.jokers if j.key != "j_mr_bones"], money=state.money, vouchers=state.vouchers
        )
        ns_b_sb = max(2, ns // 2)
        p_wo_first = _eval_blind_survival(wo_b_sb, gate1_tgt, prim_hand, boss_blind=None, n_samples=ns_b_sb, is_ante8_final=False)[0]
        if next_slot == "Small":
            big_t_cur = float(base_blind_amount(state.ante, state.stake)) * (3.0 if state.deck == "b_plasma" else 1.5)
            p_wo_big = _eval_blind_survival(wo_b_sb, big_t_cur, prim_hand, boss_blind=None, n_samples=ns_b_sb, is_ante8_final=False)[0]
            bones_intact_to_cur_boss = p_wo_first * p_wo_big
        else:
            bones_intact_to_cur_boss = p_wo_first
    if next_slot != "Boss":
        blinds_to_boss = 2 if next_slot == "Small" else 1
        has_expiring_soon = any(
            not j.hidden and not j.debuff and (
                (j.perishable and (j.perish_tally if j.perish_tally is not None else 5) <= blinds_to_boss)
                or (j.key == "j_popcorn" and float(j.ability.get("mult", 20.0) or 20.0) <= 4.0 * blinds_to_boss)
                or (j.key == "j_selzer" and int(j.ability.get("extra", 10) or 10) <= 2 * blinds_to_boss)
            )
            for j in state.jokers
        )
        pure_chip_boss = (
            boss_key in ("", "bl_wall", "bl_final_vessel")
            and not (state.ante == 8 and boss_key == "")
            and not has_expiring_soon
            and not any(not j.hidden and not j.debuff and j.key in ("j_mr_bones", "j_luchador") for j in state.jokers)
        )
        _a8_reused_proj: Optional[Tuple[GameState, float, float]] = None
        _a8_reused_mix: Optional[Tuple[float, float, float, float]] = None
        if pure_chip_boss:
            p25_b_base = max(1.0, float(p25_next))
            cap_m_next = min(float(mean_next), p25_b_base * 2.5 + math.sqrt(max(0.0, float(mean_next) - p25_b_base * 2.5) * p25_b_base))
            est_boss_cum = (0.55 * cap_m_next + 0.45 * p25_next) * (1.0 + 0.04 * blinds_to_boss)
            boss_ratio_val = est_boss_cum / max(1.0, boss_tgt)
            zb = max(-12.0, min(12.0, math.log(max(1e-4, boss_ratio_val)) / 0.27))
            p_boss = max(1e-4, min(0.998, 1.0 / (1.0 + math.exp(-zb))))
            if has_boss_reroll_v and (avail_cash + 4 * blinds_to_boss) >= 10 and boss_key:
                rr_ratio_val = est_boss_cum / max(1.0, generic_boss_tgt * 1.15)
                zr = max(-12.0, min(12.0, math.log(max(1e-4, rr_ratio_val)) / 0.27))
                pr_chip = max(1e-4, min(0.998, 1.0 / (1.0 + math.exp(-zr))))
                if pr_chip > p_boss:
                    p_boss = pr_chip
                    boss_ratio_val = max(boss_ratio_val, rr_ratio_val)
        else:
            boss_proj_st, boss_cum_ex, boss_slot_d = _project_state_to_ante8(state, prim_hand, blinds_to_boss, blinds_to_boss)
            boss_proj_st.ante = state.ante
            if state.ante == 8:
                _a8_reused_proj = (boss_proj_st, boss_cum_ex, boss_slot_d)
                _a8_reused_mix = _eval_ante8_showdown_mixture(
                    boss_proj_st, prim_hand, ns, known_a8_boss_key=boss_key,
                    inter_bosses=0, cur_boss_intact_prob=max(0.01, bones_intact_to_cur_boss),
                    use_real_heart=True, allow_luchador_a8=True,
                )
                p_boss, mean_boss_v, _, a8_t_v = _a8_reused_mix
                boss_ratio_val = mean_boss_v / max(1.0, a8_t_v)
            else:
                p_boss, mean_boss_v, _ = _eval_blind_survival(
                    boss_proj_st, raw_boss_tgt, prim_hand, boss_blind=boss_blind, n_samples=ns, is_ante8_final=False
                )
                boss_ratio_val = mean_boss_v / max(1.0, raw_boss_tgt)
                if bones_intact_to_cur_boss < 0.999 and any(not j.hidden and not j.debuff and j.key == "j_mr_bones" for j in boss_proj_st.jokers):
                    wo_b_bp = _clone_state_with_mods(
                        boss_proj_st, [j for j in boss_proj_st.jokers if j.key != "j_mr_bones"], money=boss_proj_st.money, vouchers=boss_proj_st.vouchers
                    )
                    p_boss_wo = _eval_blind_survival(
                        wo_b_bp, raw_boss_tgt, prim_hand, boss_blind=boss_blind, n_samples=max(2, ns // 2), is_ante8_final=False
                    )[0]
                    p_boss = bones_intact_to_cur_boss * p_boss + (1.0 - bones_intact_to_cur_boss) * p_boss_wo
                can_reroll_boss_proj = has_boss_reroll_v and (int(boss_proj_st.money) - int(boss_proj_st.bankrupt_at)) >= 10
                if can_reroll_boss_proj and boss_key:
                    rerolled_state = _clone_state_with_mods(
                        boss_proj_st, boss_proj_st.jokers, money=max(0, int(boss_proj_st.money) - 10), vouchers=boss_proj_st.vouchers
                    )
                    rerolled_state.boss_rerolled = True
                    alt_tgt_b = generic_boss_tgt * 1.15
                    pr_b, mr_b, _ = _eval_blind_survival(
                        rerolled_state, alt_tgt_b, prim_hand, boss_blind=None, n_samples=ns, is_ante8_final=False
                    )
                    if _should_reroll_boss_common(
                        boss_proj_st, prim_hand, boss_key, p_boss, mean_boss_v, raw_boss_tgt, pr_b, mr_b, alt_tgt_b, int(boss_proj_st.money), ox_threatens_wallet
                    ):
                        p_boss = max(p_boss, pr_b)
                        boss_ratio_val = max(boss_ratio_val, mr_b / max(1.0, alt_tgt_b))
        p_boss_val = p_boss
        boss_w = (1.85 if state.ante <= 2 else 1.35) if p_boss_val < 0.88 else 0.75
        boss_crisis_grad = 0.75 * min(0.0, math.log(max(1e-3, boss_ratio_val)) + 1.85)
        log_boss_term = boss_w * math.log(max(1e-4, p_boss)) + boss_crisis_grad

    most_played_ox = str((state.targets or {}).get("most_played_poker_hand") or "") or (
        max(state.hands.items(), key=lambda kv: kv[1].played)[0] if state.hands else ""
    )
    ox_wipes_wallet = (
        state.ante >= 3
        and next_slot == "Boss"
        and boss_key == "bl_ox"
        and not state.has_joker("j_chicot")
        and not can_reroll_boss
        and most_played_ox == prim_hand
    )
    tooth_drains_wallet = (
        state.ante >= 2
        and next_slot == "Boss"
        and boss_key == "bl_tooth"
        and not state.has_joker("j_chicot")
        and not can_reroll_boss
    )
    tooth_tax = (8 if prim_hand in ("High Card", "Pair") else 12) if tooth_drains_wallet else 0
    if ox_wipes_wallet and int(state.money) > 0:
        has_cash_sc_ox = any(not j.debuff and not j.hidden and j.key in ("j_bull", "j_bootstraps") for j in state.jokers)
        ox_keep_frac = 0.35 if has_cash_sc_ox else 0.15
        proj_input_st = _clone_state_with_mods(state, state.jokers, money=int(round(float(state.money) * ox_keep_frac)), vouchers=state.vouchers)
    elif tooth_drains_wallet:
        proj_input_st = _clone_state_with_mods(state, state.jokers, money=int(state.money) - tooth_tax, vouchers=state.vouchers)
    else:
        proj_input_st = state
    if next_slot != "Boss" and state.ante == 8 and proj_input_st is state and _a8_reused_proj is not None and _a8_reused_mix is not None:
        proj_83, cum_excess, slot_delta = _a8_reused_proj
        p_83, mean_83, p25_83, target_83 = _a8_reused_mix
    else:
        proj_83, cum_excess, slot_delta = _project_state_to_ante8(proj_input_st, prim_hand, dev_rounds, shops_left)
        known_a8_key = boss_key if (state.ante == 8 and not _is_post_boss_shop(state)) else ""
        inter_bosses = max(0, 8 - int(state.ante)) + (1 if (state.ante < 8 and _is_post_boss_shop(state)) else 0)
        cur_bones_intact = 1.0
        if not _is_post_boss_shop(state) and any(not j.hidden and not j.debuff and j.key == "j_mr_bones" for j in state.jokers):
            if state.ante == 8:
                cur_bones_intact = max(0.01, bones_intact_to_cur_boss)
            else:
                wo_b_now = [j for j in state.jokers if j.key != "j_mr_bones"]
                p_raw_wo_b, _, _, _ = simulate_blind_survival_prob(
                    state, wo_b_now, raw_boss_tgt, prim_hand, _XMULT_KEYS, _MULT_KEYS, n_samples=2, boss_blind=boss_blind
                )
                cur_bones_intact = max(0.05, bones_intact_to_cur_boss * p_raw_wo_b)
        allow_luch_a8 = state.ante >= 8 or (state.ante == 7 and _is_post_boss_shop(state))
        p_83, mean_83, p25_83, target_83 = _eval_ante8_showdown_mixture(
            proj_83, prim_hand, ns, known_a8_boss_key=known_a8_key, inter_bosses=inter_bosses, cur_boss_intact_prob=cur_bones_intact,
            use_real_heart=(state.ante >= 6), allow_luchador_a8=allow_luch_a8,
        )

    in_shop_ctx = state.state_name == "SHOP" or "PACK" in state.state_name or "BOOSTER" in state.state_name
    if in_shop_ctx:
        gate_next = min(1.0, max(0.08, (p_next / 0.88) ** 2.5)) if p_next < 0.88 else 1.0
        if next_slot == "Boss":
            gate_boss = gate_next
        elif next_slot == "Big":
            gate_boss = min(1.0, max(0.45, (p_boss_val / 0.85) ** 1.5)) if p_boss_val < 0.85 else 1.0
        else:
            gate_boss = min(1.0, max(0.75, p_boss_val / 0.80)) if p_boss_val < 0.80 else 1.0
        imm_survival_gate = min(gate_next, gate_boss)
    else:
        imm_survival_gate = 1.0
    proj_strong_xm_83 = _count_strong_xmult(proj_83.jokers, prim_hand, state=proj_83)
    shop_upgrade_mult = (1.0 + 0.032 * (cum_excess * imm_survival_gate)) ** 0.78
    future_v_gate = imm_survival_gate * min(1.0, max(0.0, float(shops_left)) / 4.0)
    v_future_bonus = 0.0
    voucher_meta_u = 0.0
    if "v_overstock_norm" in proj_83.vouchers:
        v_future_bonus += 0.14
        voucher_meta_u += 0.10
    if "v_overstock_plus" in proj_83.vouchers:
        v_future_bonus += 0.10
        voucher_meta_u += 0.10
    if "v_liquidation" in proj_83.vouchers:
        v_future_bonus += 0.14
        voucher_meta_u += 0.12
    elif "v_clearance_sale" in proj_83.vouchers:
        v_future_bonus += 0.10
        voucher_meta_u += 0.09
    if "v_reroll_glut" in proj_83.vouchers:
        v_future_bonus += 0.12
        voucher_meta_u += 0.10
    elif "v_reroll_surplus" in proj_83.vouchers:
        v_future_bonus += 0.10
        voucher_meta_u += 0.09
    if "v_seed_money" in proj_83.vouchers and state.ante <= 5:
        voucher_meta_u += 0.07
    if "v_antimatter" in proj_83.vouchers:
        voucher_meta_u += 0.16
    if ("v_directors_cut" in proj_83.vouchers or "v_retcon" in proj_83.vouchers) and state.ante >= 6:
        voucher_meta_u += 0.07 if p_83 < 0.95 else 0.025
        if "v_retcon" in proj_83.vouchers and p_83 < 0.92:
            voucher_meta_u += 0.03
    if "v_hone" in proj_83.vouchers:
        voucher_meta_u += 0.05
    if "v_glow_up" in proj_83.vouchers:
        voucher_meta_u += 0.07
    if "v_planet_merchant" in proj_83.vouchers:
        voucher_meta_u += 0.08 if (proj_83.has_joker("j_constellation") or "v_telescope" in proj_83.vouchers) else 0.045
    if "v_tarot_merchant" in proj_83.vouchers:
        has_tarot_syn = any(
            proj_83.has_joker(k_tm) for k_tm in ("j_fortune_teller", "j_campfire", "j_vampire", "j_glass")
        )
        voucher_meta_u += 0.07 if has_tarot_syn else 0.045
    if "v_crystal_ball" in proj_83.vouchers:
        voucher_meta_u += 0.09 if (proj_83.has_joker("j_perkeo") or "v_observatory" in proj_83.vouchers) else 0.05
    if not proj_83.has_joker("j_burglar"):
        has_disc_syn = any(
            proj_83.has_joker(k_ds) for k_ds in ("j_yorick", "j_mail", "j_castle", "j_hit_the_road", "j_trading")
        ) or prim_hand in ("Flush", "Straight", "Full House", "Four of a Kind")
        if "v_wasteful" in proj_83.vouchers:
            voucher_meta_u += 0.075 if has_disc_syn else 0.045
        if "v_recyclomancy" in proj_83.vouchers:
            voucher_meta_u += 0.075 if has_disc_syn else 0.045
    if "v_magic_trick" in proj_83.vouchers:
        voucher_meta_u += 0.06 if proj_83.has_joker("j_hologram") else -0.04
    if "v_omen_globe" in proj_83.vouchers:
        voucher_meta_u += 0.075 if (proj_83.has_joker("j_hologram") or state.ante <= 5) else 0.045
    if state.stake >= 3 and state.ante < 8:
        if state.ante >= 6:
            v_future_bonus *= 0.45
        if state.ante >= 3 and proj_strong_xm_83 == 0:
            v_future_bonus *= 0.55
            if "v_antimatter" not in proj_83.vouchers:
                voucher_meta_u *= 0.55
        elif state.ante >= 5 and proj_strong_xm_83 == 1:
            v_future_bonus *= 0.72
            if "v_antimatter" not in proj_83.vouchers:
                voucher_meta_u *= 0.75
    if v_future_bonus > 0.0:
        shop_upgrade_mult *= 1.0 + v_future_bonus * future_v_gate

    p25_83_base = max(1.0, float(p25_83))
    cap_m_83 = min(float(mean_83), p25_83_base * 2.5 + math.sqrt(max(0.0, float(mean_83) - p25_83_base * 2.5) * p25_83_base))
    eff_83_ratio = max(1e-4, (0.55 * cap_m_83 + 0.45 * p25_83) * shop_upgrade_mult / max(1.0, target_83))
    proj_xm_83 = _count_pillars(proj_83.jokers, prim_hand, ante=8, state=proj_83)["xmult"]
    if dev_rounds >= 3 and shops_left >= 2 and imm_survival_gate > 0.15:
        z_83_up = max(-12.0, min(12.0, math.log(eff_83_ratio) / 0.30))
        p_83_up = max(1e-4, min(0.998, 1.0 / (1.0 + math.exp(-z_83_up))))
        up_base = 0.35 if (proj_xm_83 >= 1 or state.ante <= 4) else (0.15 if (state.stake >= 3 and proj_strong_xm_83 == 0) else 0.24)
        up_w = up_base * imm_survival_gate
        p_83_eff = max(p_83, (1.0 - up_w) * p_83 + up_w * p_83_up)
    else:
        p_83_eff = p_83
    capped_83_ratio = eff_83_ratio if eff_83_ratio <= 40.0 else (40.0 + math.log1p(eff_83_ratio - 40.0))
    voucher_horizon_w = imm_survival_gate * (0.40 + 0.11 * min(18.0, float(shops_left))) if shops_left >= 2 else 0.0
    log_83_term = 0.95 * math.log(max(1e-4, p_83_eff)) + 0.50 * math.log(capped_83_ratio) + voucher_meta_u * voucher_horizon_w

    eff_cap_u = _effective_interest_cap(state)
    liquid_cap = float(eff_cap_u) + 15.0
    m_pos_u = max(0.0, float(state.money))
    principal_cap = float(_principal_floor(state))
    stake_econ_w = 1.0 if state.stake <= 1 else 1.55
    raw_p_zone = (
        1.0 + 0.65 * stake_econ_w * min(1.0, max(0.0, float(shops_left - 2)) / 6.0)
        if principal_cap > 0.0
        else 1.0
    )
    p_zone_mult = raw_p_zone if p_next >= 0.72 else (1.0 + (raw_p_zone - 1.0) * max(0.0, p_next / 0.72))
    principal_m = min(principal_cap, m_pos_u)
    above_p_m = max(0.0, min(liquid_cap, m_pos_u) - principal_cap)
    tail_m = max(0.0, m_pos_u - liquid_cap)
    has_cash_sc_u = state.has_joker("j_bull") or state.has_joker("j_bootstraps")
    above_p_w = (
        (0.55 if has_cash_sc_u else 0.18)
        if (state.ante == 8 and not state.has_joker("j_campfire"))
        else (
            (0.65 if has_cash_sc_u else 0.42)
            if (state.ante >= 5 and state.stake >= 3 and not state.has_joker("j_campfire"))
            else 1.0
        )
    )
    eff_liq_m = p_zone_mult * principal_m + above_p_w * above_p_m + 0.35 * tail_m
    late_urgent_spend = 0.42 if (dev_rounds <= 1 and (p_83_eff < 0.94 or p_next < 0.97)) else 1.0
    ox_liq_scale = 0.25 if ox_wipes_wallet else 1.0
    rescue_cash_opt = (
        0.014 * min(25.0, m_pos_u) * (1.0 - p_83_eff)
        if (1 <= shops_left <= 2 and dev_rounds <= 2 and p_83_eff < 0.85 and not ox_wipes_wallet)
        else 0.0
    )
    liquid_opt = (
        0.010 * eff_liq_m * min(1.0, shops_left / 4.0) * imm_survival_gate * late_urgent_spend * ox_liq_scale + rescue_cash_opt
        if shops_left > 0
        else 0.0
    )

    if tooth_drains_wallet and shops_left > 0:
        post_tooth_cash = int(state.money) + 5 - tooth_tax
        if post_tooth_cash < 4:
            liquid_opt -= 0.028 * float(4 - post_tooth_cash) * max(0.60, min(1.0, p_next / 0.75))

    p25_ratio_next = max(1e-3, p25_next / max(1.0, gate1_tgt))
    p25_safety_term = 0.24 * min(0.18, math.log(p25_ratio_next))
    mean_ratio_next = max(1e-3, mean_next / max(1.0, gate1_tgt))
    next_crisis_grad = 0.85 * min(0.0, math.log(mean_ratio_next) + 1.85)
    log_next_term = (
        1.75 * math.log(max(1e-4, p_next))
        + p25_safety_term
        + 0.08 * min(1.2, math.log(mean_ratio_next))
        + next_crisis_grad
    )

    return float(log_next_term + log_boss_term + log_83_term + slot_delta + liquid_opt + 0.55 * cons_bonus)


def score_lineup_for_shop(
    state: GameState,
    jokers: Sequence[JokerCard],
    money_override: Optional[int] = None,
) -> Tuple[float, Dict[str, int], float]:
    pwr, pillars = estimate_build_power_for_jokers(state, jokers, money_override=money_override)
    cand_st = _clone_state_with_mods(
        state, jokers, money=state.money if money_override is None else money_override, vouchers=state.vouchers
    )
    ev = evaluate_state_utility(cand_st, n_samples=2) * 20.0
    return pwr, pillars, ev


def project_ante8_power(
    state: GameState,
    jokers: Sequence[JokerCard],
    money_override: Optional[int] = None,
) -> float:
    prim_hand, _ = infer_primary_hand_and_suit(state)
    dev_rounds, shops_left = _remaining_horizon(state)
    base_st = _clone_state_with_mods(
        state, jokers, money=state.money if money_override is None else money_override, vouchers=state.vouchers
    )
    proj_st, cum_excess, _ = _project_state_to_ante8(base_st, prim_hand, dev_rounds, shops_left)
    pwr_83, _ = estimate_build_power_for_jokers(proj_st, proj_st.jokers, money_override=proj_st.money)
    return float(pwr_83 * (1.0 + 0.015 * min(120.0, cum_excess)))


# ---------------------------------------------------------------------------
# Section 3: Unified Public Joker / Swap / Verdant-Leaf Evaluators
# ---------------------------------------------------------------------------

def _rank_sellable_victims(state: GameState, n_samples: Optional[int] = None) -> List[JokerCard]:
    sellable = [
        j for j in state.jokers
        if not j.eternal and j.can_sell and not j.hidden and j.edition != "negative" and not _is_ready_invisible(j)
    ]
    if len(sellable) <= 1:
        return sellable
    _basic_flat_fodder_v = {
        "j_joker", "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty",
        "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
        "j_8_ball", "j_seance", "j_ring_master", "j_matador", "j_loyalty_card",
    }
    has_flat_fodder_v = any(
        not j.debuff and j.edition not in ("polychrome", "holo", "foil") and j.key in _basic_flat_fodder_v
        for j in sellable
    )
    scored_v: List[Tuple[float, JokerCard]] = []
    for vj in sellable:
        rem = [j for j in state.jokers if j is not vj]
        rem_st = _clone_state_with_mods(
            state, rem, money=int(state.money) + int(vj.sell_cost), vouchers=state.vouchers
        )
        u_rem = evaluate_state_utility(rem_st, n_samples=n_samples) + (0.50 if vj.debuff else 0.0)
        if not vj.debuff:
            if vj.key == "j_chicot":
                u_rem -= 0.35
            elif state.ante <= 4 and has_flat_fodder_v and vj.key in ("j_rocket", "j_mail", "j_golden", "j_trading") and not (vj.key in ("j_mail", "j_trading") and state.has_joker("j_burglar")):
                u_rem -= 0.22
        scored_v.append((u_rem, vj))
    scored_v.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored_v]


def _weakest_sellable_joker(state: GameState, n_samples: Optional[int] = None) -> Optional[JokerCard]:
    ranked = _rank_sellable_victims(state, n_samples=n_samples)
    return ranked[0] if ranked else None


def _best_joker_delta_u(
    jc: JokerCard,
    state: GameState,
    price: int = 0,
    u_now_cached: Optional[float] = None,
    fast_single_victim: Optional[JokerCard] = None,
    n_samples: int = 2,
) -> float:
    """Return exact marginal `log U(state + jc - price) - log U(state)` on uniform `n_samples`."""
    u_now = u_now_cached if u_now_cached is not None else evaluate_state_utility(state, n_samples=n_samples)
    slots_open = len(state.jokers) < state.joker_slots or jc.edition == "negative"
    if slots_open:
        cand_st = _clone_state_with_mods(
            state, list(state.jokers) + [jc], money=int(state.money) - int(price), vouchers=state.vouchers
        )
        u_keep = evaluate_state_utility(cand_st, n_samples=n_samples)
        if (
            price <= 0
            and not jc.eternal
            and not jc.rental
            and jc.can_sell
            and int(jc.sell_cost) > 0
            and state.state_name == "SHOP"
            and (not state.has_joker("j_stencil") or jc.key == "j_diet_cola")
        ):
            liq_st = _clone_state_with_mods(
                state, state.jokers, money=int(state.money) + max(1, int(jc.sell_cost)), vouchers=state.vouchers
            )
            u_keep = max(u_keep, evaluate_state_utility(liq_st, n_samples=n_samples))
        best_open_du = float(u_keep - u_now)
        if jc.edition != "negative" and state.has_joker("j_stencil") and len(state.jokers) >= 2:
            st_victims = [
                j for j in state.jokers
                if not j.eternal and j.can_sell and not j.hidden and j.edition != "negative"
                and not _is_ready_invisible(j) and j.key != "j_stencil"
                and int(j.rarity or 1) < 4
                and JOKER_FUTURE_ROLES.get(j.key, (6.0, "util"))[1] not in ("xmult", "copier")
            ]
            for vj in st_victims:
                swapped = [jc if (j is vj or (vj.index > 0 and j.index == vj.index)) else j for j in state.jokers]
                sw_st = _clone_state_with_mods(
                    state, swapped, money=int(state.money) + int(vj.sell_cost) - int(price), vouchers=state.vouchers
                )
                du_sw = float(evaluate_state_utility(sw_st, n_samples=n_samples) - u_now)
                if du_sw > best_open_du:
                    best_open_du = du_sw
        return best_open_du

    if fast_single_victim is not None:
        sellables = [fast_single_victim]
    else:
        sellables = [
            j for j in state.jokers
            if not j.eternal and j.can_sell and not j.hidden and j.edition != "negative" and not _is_ready_invisible(j)
        ]
    if not sellables:
        return -0.50
    best_du = -1e9
    for vj in sellables:
        swapped = [jc if (j is vj or (vj.index > 0 and j.index == vj.index)) else j for j in state.jokers]
        cand_st = _clone_state_with_mods(
            state, swapped, money=int(state.money) + int(vj.sell_cost) - int(price), vouchers=state.vouchers
        )
        du = evaluate_state_utility(cand_st, n_samples=n_samples) - u_now
        if du > best_du:
            best_du = du
    return float(best_du)


def evaluate_joker_value(
    item_or_dict: Any,
    state: GameState,
    price: int = 0,
    base_power: Optional[float] = None,
) -> float:
    """Return marginal utility scaled to `[0..150]` unit scale."""
    jc = _item_to_joker_card(item_or_dict)
    if jc is None:
        return -50.0
    return float(_best_joker_delta_u(jc, state, price=price, n_samples=2) * 140.0)


def evaluate_pack_joker_swap(
    card_dict: Dict[str, Any],
    state: GameState,
    n_samples: Optional[int] = None,
) -> Tuple[float, Optional[JokerCard]]:
    sellables = [
        j for j in state.jokers
        if not j.eternal and j.can_sell and not j.hidden and j.edition != "negative" and not _is_ready_invisible(j)
    ]
    if not sellables:
        return -100.0, None
    cand = _item_to_joker_card(card_dict)
    if cand is None:
        return -100.0, None
    if n_samples is not None:
        ns_swap = n_samples
    else:
        ns_swap = 6 if (len(state.full_deck) > 54 or any(j.key == "j_smeared" for j in state.jokers)) else 4
    u_now = evaluate_state_utility(state, n_samples=ns_swap)
    best_delta = -1e9
    best_victim: Optional[JokerCard] = None
    for vj in sellables:
        swapped = [cand if j is vj else j for j in state.jokers]
        cand_st = _clone_state_with_mods(
            state, swapped, money=int(state.money) + int(vj.sell_cost), vouchers=state.vouchers
        )
        delta = (evaluate_state_utility(cand_st, n_samples=ns_swap) - u_now) * 140.0
        if delta > best_delta:
            best_delta = delta
            best_victim = vj
    return float(best_delta), best_victim


def choose_verdant_leaf_sell(state: GameState) -> Optional[int]:
    """Choose optimal Joker 1-based index to sell against Verdant Leaf, or None to keep all."""
    if not state.effective_blind_active() or state.blind.name != "Verdant Leaf":
        return None
    for j in state.jokers:
        if j.key == "j_luchador" and not j.eternal and j.can_sell:
            return j.index
    sellables = [j for j in state.jokers if not j.eternal and j.can_sell and not j.hidden]
    if not sellables:
        return None

    need = float(max(1.0, state.blind.chips_needed - state.chips))
    if state.state_name == "SELECTING_HAND" and state.hand and state.hands_left > 0:
        cur_dec = solve_hand(state)
        if cur_dec.action == "play" and cur_dec.card_indices:
            idx_set = set(cur_dec.card_indices)
            played_vl = [c for c in state.hand if c.index in idx_set]
            held_vl = [c for c in state.hand if c.index not in idx_set]
            j_ord_vl = state.jokers
            if cur_dec.joker_order:
                by_ji = {j.index: j for j in state.jokers}
                ordered_vl = [by_ji[i] for i in cur_dec.joker_order if i in by_ji]
                if len(ordered_vl) == len(state.jokers):
                    j_ord_vl = ordered_vl
            if played_vl:
                res_vl = score_hand(state, played_vl, held_vl, j_ord_vl)
                if not res_vl.debuffed_hand and res_vl.min_score >= need:
                    return None
    prim_hand, _ = infer_primary_hand_and_suit(state)
    h_ov = max(1, int(state.hands_left)) if state.state_name == "SELECTING_HAND" and state.hands_left > 0 else None
    d_ov = max(0, int(state.discards_left)) if state.state_name == "SELECTING_HAND" else None
    has_live_bones_vl = any(not j.debuff and not j.hidden and j.key == "j_mr_bones" for j in state.jokers)
    if has_live_bones_vl:
        p_bones_vl, _, _, _ = simulate_blind_survival_prob(
            state, state.jokers, need * 0.26, prim_hand, _XMULT_KEYS, _MULT_KEYS,
            n_samples=10, hands_override=h_ov, discards_override=d_ov,
        )
        if p_bones_vl >= 0.90:
            return None
        non_bones_sell = [j for j in sellables if j.key != "j_mr_bones"]
        if non_bones_sell:
            sellables = non_bones_sell
    cur_p, _, cur_mean, cur_p25 = simulate_blind_survival_prob(
        state, state.jokers, need, prim_hand, _XMULT_KEYS, _MULT_KEYS, n_samples=10, hands_override=h_ov, discards_override=d_ov
    )
    if cur_p >= 0.99 and cur_p25 >= need * 1.15:
        return None

    sim_clean = copy.copy(state)
    sim_clean.blind = copy.copy(state.blind)
    sim_clean.blind.disabled = True
    sim_clean.full_deck = [copy.copy(c) for c in state.full_deck]
    for c in sim_clean.full_deck:
        c.debuff = False
    sim_clean.hand = [copy.copy(c) for c in state.hand]
    for c in sim_clean.hand:
        c.debuff = False
    sim_clean.remaining_deck = [copy.copy(c) for c in state.remaining_deck]
    for c in sim_clean.remaining_deck:
        c.debuff = False

    best_j: Optional[JokerCard] = None
    best_tuple = (-1.0, -1.0, -1.0)
    for sj in sellables:
        wo_jokers = [j for j in state.jokers if j is not sj]
        post_money = max(0, int(state.money) + int(sj.sell_cost))
        wo_p, _, wo_mean, wo_p25 = simulate_blind_survival_prob(
            sim_clean, wo_jokers, need, prim_hand, _XMULT_KEYS, _MULT_KEYS,
            n_samples=10, money_override=post_money, hands_override=h_ov, discards_override=d_ov,
        )
        key_tuple = (wo_p, wo_p25, wo_mean)
        if key_tuple > best_tuple:
            best_tuple = key_tuple
            best_j = sj

    best_p, _, best_mean = best_tuple
    if best_j is not None:
        if state.state_name == "SELECTING_HAND" and state.hands_left == 1 and state.hand and best_p <= cur_p + 0.06:
            dec_cur_vl = solve_hand(state)
            if dec_cur_vl.action == "play" and dec_cur_vl.card_indices:
                p_cur_vl = [c for c in state.hand if c.index in set(dec_cur_vl.card_indices)]
                h_cur_vl = [c for c in state.hand if c.index not in set(dec_cur_vl.card_indices)]
                sc_cur_vl = score_hand(state, p_cur_vl, h_cur_vl, state.jokers).expected_score if p_cur_vl else 0.0
                st_wo_h1 = copy.copy(sim_clean)
                st_wo_h1.jokers = [j for j in state.jokers if j is not best_j]
                st_wo_h1.money = max(0, int(state.money) + int(best_j.sell_cost))
                dec_wo_vl = solve_hand(st_wo_h1)
                if dec_wo_vl.action == "play" and dec_wo_vl.card_indices:
                    p_wo_vl = [c for c in st_wo_h1.hand if c.index in set(dec_wo_vl.card_indices)]
                    h_wo_vl = [c for c in st_wo_h1.hand if c.index not in set(dec_wo_vl.card_indices)]
                    sc_wo_vl = score_hand(st_wo_h1, p_wo_vl, h_wo_vl, st_wo_h1.jokers).expected_score if p_wo_vl else 0.0
                    if sc_wo_vl < sc_cur_vl * 0.99 and sc_wo_vl < need:
                        return None
        _vl_easy_fodder = (
            best_j.edition == "negative"
            or best_j.key in (
                "j_golden", "j_rocket", "j_cloud_9", "j_delayed_grat", "j_mail", "j_todo_list",
                "j_business", "j_reserved_parking", "j_faceless", "j_egg", "j_gift", "j_satellite",
                "j_to_the_moon", "j_chaos", "j_riff_raff", "j_drunkard", "j_juggler", "j_credit_card",
                "j_wrathful_joker", "j_lusty_joker", "j_greedy_joker", "j_gluttenous_joker",
            )
        )
        has_held_card_buff = any(c.key in ("c_justice", "c_chariot", "c_empress", "c_heirophant") for c in state.consumables)
        mean_ratio_req = 1.010 if (state.hands_played == 0 and (_vl_easy_fodder or has_held_card_buff)) else 1.04
        if (
            best_p > cur_p + 0.05
            or (best_p >= cur_p - 0.01 and best_mean > cur_mean * mean_ratio_req and (cur_p < 0.98 or cur_p25 < need * 1.12))
            or (state.hands_played == 0 and best_j.edition == "negative" and _vl_easy_fodder and has_held_card_buff and best_mean >= cur_mean * 0.98)
        ):
            return best_j.index
    return None


def _find_joker_by_op(
    jokers: Sequence[JokerCard],
    sort_id: int,
    index: int,
) -> Optional[JokerCard]:
    if sort_id:
        return next((j for j in jokers if j.sort_id == sort_id), None)
    return next((j for j in jokers if j.index == index), None)


@dataclass
class _ShelfOp:
    op_id: str
    kind: str
    decision: ShopDecision
    item: Optional[ShopItem]
    shelf_token: str
    sold_joker_idx: int = 0
    sold_joker_sort_id: int = 0
    cand_joker: Optional[JokerCard] = None
    planet_hand: str = ""
    require_second_step: bool = False

    def apply_fn(self, st: GameState) -> Optional[GameState]:
        if self.kind == "sell_invis":
            vict = _find_joker_by_op(st.jokers, self.sold_joker_sort_id, self.sold_joker_idx)
            if vict is None or not _is_ready_invisible(vict):
                return None
            others = [x for x in st.jokers if x is not vict and not x.hidden]
            if not others:
                return None
            s_others = sorted(others, key=lambda o: JOKER_FUTURE_ROLES.get(o.key, (8.0, "util"))[0])
            best_rep = s_others[len(s_others) // 2]
            dup = copy.copy(best_rep)
            dup.ability = copy.deepcopy(best_rep.ability) if isinstance(best_rep.ability, dict) else {}
            if dup.edition == "negative":
                dup.edition = None
            return _clone_state_with_mods(st, others + [dup], money=int(st.money) + int(vict.sell_cost), vouchers=st.vouchers)

        if self.kind == "sell_fodder":
            vj = _find_joker_by_op(st.jokers, self.sold_joker_sort_id, self.sold_joker_idx)
            if vj is None or vj.eternal or not vj.can_sell or (vj.key == "j_credit_card" and int(st.money) < 0):
                return None
            rem_j = [copy.copy(j) for j in st.jokers if j is not vj]
            if st.has_joker("j_campfire"):
                for j in rem_j:
                    if not j.debuff and j.key == "j_campfire":
                        j.ability = copy.deepcopy(j.ability)
                        j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25
            return _clone_state_with_mods(st, rem_j, money=int(st.money) + int(vj.sell_cost), vouchers=st.vouchers)

        if self.item is None:
            return None
        cost = int(self.item.cost)
        avail = int(st.money) - int(st.bankrupt_at)
        if self.kind == "buy_joker" and self.cand_joker is not None:
            if not (len(st.jokers) < st.joker_slots or self.cand_joker.edition == "negative"):
                return None
            nxt = _clone_state_with_mods(st, list(st.jokers) + [self.cand_joker], money=int(st.money) - cost, vouchers=st.vouchers)
            return nxt if _is_legal_payment(st, nxt, cost) else None
        if self.kind == "swap_joker" and self.cand_joker is not None:
            vict = _find_joker_by_op(st.jokers, self.sold_joker_sort_id, self.sold_joker_idx)
            if vict is None or _is_ready_invisible(vict):
                return None
            swapped = [self.cand_joker if x is vict else x for x in st.jokers]
            nxt = _clone_state_with_mods(st, swapped, money=int(st.money) + int(vict.sell_cost) - cost, vouchers=st.vouchers)
            return nxt if _is_legal_payment(st, nxt, cost, sold_joker=vict) else None
        if cost > 0 and cost > avail:
            return None
        if self.kind == "hermit":
            post_buy = int(st.money) - cost
            gain = min(20, max(0, post_buy))
            if gain <= cost:
                return None
            nxt = _clone_state_with_mods(st, st.jokers, money=post_buy + gain, vouchers=st.vouchers)
            nxt.tarots_used = int(st.tarots_used) + 1
            nxt.last_tarot_planet = "c_hermit"
            return nxt
        if self.kind == "temp":
            gain = min(50, sum(j.sell_cost for j in st.jokers))
            if gain <= cost:
                return None
            nxt = _clone_state_with_mods(st, st.jokers, money=int(st.money) - cost + gain, vouchers=st.vouchers)
            nxt.tarots_used = int(st.tarots_used) + 1
            nxt.last_tarot_planet = "c_temperance"
            return nxt
        if self.kind == "fool":
            last_tp = st.last_tarot_planet or ""
            post_buy = int(st.money) - cost
            if last_tp == "c_hermit":
                if len(st.consumables) >= st.consumable_slots:
                    return None
                gain = min(20, max(0, post_buy))
                nxt = _clone_state_with_mods(st, st.jokers, money=post_buy + gain, vouchers=st.vouchers)
                nxt.tarots_used = int(st.tarots_used) + 2
                return nxt
            if last_tp == "c_temperance":
                if len(st.consumables) >= st.consumable_slots:
                    return None
                gain = min(50, sum(j.sell_cost for j in st.jokers))
                nxt = _clone_state_with_mods(st, st.jokers, money=post_buy + gain, vouchers=st.vouchers)
                nxt.tarots_used = int(st.tarots_used) + 2
                return nxt
            if last_tp in PLANET_HAND_MAP:
                if len(st.consumables) >= st.consumable_slots:
                    return None
                ph_name = PLANET_HAND_MAP[last_tp]
                j_list = [copy.copy(j) for j in st.jokers]
                for j in j_list:
                    if not j.debuff and j.key == "j_constellation":
                        j.ability = copy.deepcopy(j.ability)
                        j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10
                nxt = _clone_state_with_mods(st, j_list, money=post_buy, vouchers=st.vouchers, hand_lv_deltas={ph_name: 1})
                nxt.tarots_used = int(st.tarots_used) + 1
                return nxt
            if last_tp in _HOLDABLE_TAROTS and len(st.consumables) < st.consumable_slots:
                cc = ConsumableCard(index=len(st.consumables) + 1, key=last_tp, set="Tarot", name=last_tp, sell_cost=1)
                nxt = _clone_state_with_mods(st, st.jokers, money=post_buy, vouchers=st.vouchers, consumables=list(st.consumables) + [cc])
                nxt.tarots_used = int(st.tarots_used) + 1
                return nxt
            return None
        if self.kind == "planet":
            j_list = [copy.copy(j) for j in st.jokers]
            for j in j_list:
                if not j.debuff and j.key == "j_constellation":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10
            nxt = _clone_state_with_mods(st, j_list, money=int(st.money) - cost, vouchers=st.vouchers, hand_lv_deltas={self.planet_hand: 1})
            nxt.last_tarot_planet = self.item.key
            return nxt
        if self.kind == "wheel":
            nxt = _clone_state_with_mods(st, st.jokers, money=int(st.money) - cost, vouchers=st.vouchers)
            nxt.tarots_used = int(st.tarots_used) + 1
            nxt.last_tarot_planet = "c_wheel_of_fortune"
            return nxt
        if self.kind == "spectral":
            sk = self.item.key
            post_buy = int(st.money) - cost
            if sk == "c_immolate" and len(st.full_deck) > 25:
                return _clone_state_with_mods(st, st.jokers, money=post_buy + 20, vouchers=st.vouchers, deck_cards_delta=-5)
            if sk == "c_black_hole":
                all_dlv = {hk: 1 for hk in st.hands}
                return _clone_state_with_mods(st, st.jokers, money=post_buy, vouchers=st.vouchers, hand_lv_deltas=all_dlv)
            if sk == "c_judgement" and len(st.jokers) < st.joker_slots:
                rep_j = JokerCard(
                    index=len(st.jokers) + 1, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 4}
                )
                nxt = _clone_state_with_mods(st, list(st.jokers) + [rep_j], money=post_buy, vouchers=st.vouchers)
                nxt.tarots_used = int(st.tarots_used) + 1
                nxt.last_tarot_planet = "c_judgement"
                return nxt
            if sk in ("c_emperor", "c_high_priestess") and len(st.consumables) < st.consumable_slots:
                spawn_n = min(2, max(1, int(st.consumable_slots) - len(st.consumables)))
                if st.has_joker("j_campfire"):
                    j_cf = [copy.copy(j) for j in st.jokers]
                    for j in j_cf:
                        if not j.debuff and j.key == "j_campfire":
                            j.ability = copy.deepcopy(j.ability)
                            j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25 * spawn_n
                    nxt = _clone_state_with_mods(st, j_cf, money=post_buy + spawn_n, vouchers=st.vouchers)
                    nxt.tarots_used = int(st.tarots_used) + 1
                    nxt.last_tarot_planet = sk
                    return nxt
                if sk == "c_emperor":
                    cc = ConsumableCard(index=len(st.consumables) + 1, key="c_empress", set="Tarot", name="c_empress", sell_cost=1)
                    nxt = _clone_state_with_mods(
                        st, st.jokers, money=post_buy + max(0, spawn_n - 1), vouchers=st.vouchers, consumables=list(st.consumables) + [cc]
                    )
                    nxt.tarots_used = int(st.tarots_used) + 1
                    nxt.last_tarot_planet = "c_emperor"
                    return nxt
                j_pl = [copy.copy(j) for j in st.jokers]
                for j in j_pl:
                    if not j.debuff and j.key == "j_constellation":
                        j.ability = copy.deepcopy(j.ability)
                        j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10 * spawn_n
                nxt = _clone_state_with_mods(st, j_pl, money=post_buy + spawn_n, vouchers=st.vouchers)
                nxt.tarots_used = int(st.tarots_used) + 1
                nxt.last_tarot_planet = "c_high_priestess"
                return nxt
            return None
        if self.kind == "campfire_cycle":
            if self.item.set == "Joker":
                if len(st.jokers) >= st.joker_slots or self.item.eternal:
                    return None
            elif len(st.consumables) >= st.consumable_slots:
                return None
            refund = 1 if self.item.rental else max(1, cost // 2)
            j_cf = [copy.copy(j) for j in st.jokers]
            for j in j_cf:
                if not j.debuff and j.key == "j_campfire":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25
            return _clone_state_with_mods(st, j_cf, money=int(st.money) - cost + refund, vouchers=st.vouchers)
        if self.kind in ("hold_tarot", "hold_cons"):
            if len(st.consumables) >= st.consumable_slots:
                return None
            cc = ConsumableCard(index=len(st.consumables) + 1, sort_id=self.item.sort_id, key=self.item.key, set=self.item.set, name=self.item.name, sell_cost=max(1, cost // 2))
            return _clone_state_with_mods(st, st.jokers, money=int(st.money) - cost, vouchers=st.vouchers, consumables=list(st.consumables) + [cc])
        if self.kind == "playing_card" and self.item.card is not None:
            j_list = [copy.copy(j) for j in st.jokers]
            for j in j_list:
                if not j.debuff and j.key == "j_hologram":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25
            nxt = _clone_state_with_mods(st, j_list, money=int(st.money) - cost, vouchers=st.vouchers)
            nxt.full_deck = [copy.copy(c) for c in st.full_deck] + [copy.copy(self.item.card)]
            for j in nxt.jokers:
                if j.key in ("j_steel_joker", "j_drivers_license", "j_stone") and isinstance(j.ability, dict):
                    j.ability.pop("steel_tally", None)
                    j.ability.pop("driver_tally", None)
                    j.ability.pop("stone_tally", None)
            return nxt
        if self.kind == "voucher":
            if self.item.key in st.vouchers:
                return None
            return _clone_state_with_mods(st, st.jokers, money=int(st.money) - cost, vouchers=list(st.vouchers) + [self.item.key])
        return None


def _is_legal_payment(state_before: GameState, state_after: GameState, item_cost: int, sold_joker: Optional[JokerCard] = None) -> bool:
    if item_cost <= 0:
        return True
    avail_before = int(state_before.money) - int(state_before.bankrupt_at)
    if sold_joker is None:
        return item_cost <= avail_before
    mid_cc = sum(
        1 for j in state_before.jokers
        if j is not sold_joker and not j.debuff and not j.hidden and j.key == "j_credit_card"
    )
    mid_bankrupt_at = -20 * mid_cc
    mid_money = int(state_before.money) + int(sold_joker.sell_cost)
    return item_cost <= mid_money - mid_bankrupt_at


def _build_liquidation_ops(
    state: GameState,
    prim_hand: str,
    base_victims: Sequence[JokerCard],
    all_sellables: Sequence[JokerCard],
    boss_k_ops: str,
    avail_base: int,
    ops: List[_ShelfOp],
) -> None:
    """Append ready-Invisible, standalone fodder, and multi-sale liquidation ops."""
    for j in state.jokers:
        if not j.eternal and j.can_sell and _is_ready_invisible(j):
            dec_inv = ShopDecision(action="sell_joker", index=j.index, reason="sell ready Invisible Joker to duplicate")
            ops.append(_ShelfOp(f"sell_invis_{j.index}", "sell_invis", dec_inv, None, f"invis_{j.index}", sold_joker_idx=j.index, sold_joker_sort_id=j.sort_id))

    protect_leaf_ops = state.ante == 8 and boss_k_ops == "bl_final_leaf" and len(all_sellables) <= 1
    if protect_leaf_ops:
        return

    has_campfire_fod = state.has_joker("j_campfire")
    has_stencil_fod = state.has_joker("j_stencil")
    _no_standalone_fodder = {
        "j_stencil", "j_campfire", "j_triboulet", "j_yorick", "j_caino", "j_perkeo", "j_chicot",
        "j_blueprint", "j_brainstorm", "j_cavendish", "j_card_sharp", "j_blackboard", "j_duo",
        "j_hologram", "j_constellation", "j_vampire", "j_baseball", "j_ramen", "j_drivers_license",
        "j_steel_joker", "j_glass", "j_lucky_cat", "j_obelisk", "j_seeing_double", "j_burglar",
        "j_mr_bones", "j_luchador", "j_stuntman", "j_supernova", "j_green_joker", "j_ride_the_bus",
        "j_trousers", "j_wee", "j_square", "j_bull", "j_bootstraps",
    }
    _no_standalone_econ_a14 = {"j_mail", "j_rocket", "j_golden", "j_cloud_9", "j_to_the_moon", "j_trading", "j_reserved_parking"}
    added_sf_idx: set[int] = set()
    for vj_f in base_victims:
        if vj_f.key == "j_credit_card" and int(state.money) < 0:
            continue
        if vj_f.key == "j_chaos" and state.free_rerolls > 0 and not vj_f.debuff:
            continue
        _vj_ab_fod = vj_f.ability if isinstance(vj_f.ability, dict) else {}
        _vj_ex_fod = _vj_ab_fod.get("extra") if isinstance(_vj_ab_fod.get("extra"), dict) else {}
        _vj_zero_scaler = (
            (vj_f.key in ("j_flash", "j_red_card", "j_green_joker", "j_ride_the_bus", "j_trousers") and float(_vj_ab_fod.get("mult", 0) or 0) <= 0.0)
            or (vj_f.key in ("j_square", "j_runner", "j_castle", "j_wee") and float(_vj_ex_fod.get("chips", _vj_ab_fod.get("chips", 0)) or 0) <= 0.0)
        )
        _splash_live_syn_fod = state.has_joker("j_flower_pot") or (
            state.has_joker("j_seeing_double") and prim_hand in ("High Card", "Pair") and not state.has_joker("j_smeared")
        )
        _vj_off_arch_xm_fod = (
            JOKER_FUTURE_ROLES.get(vj_f.key, (6.0, "util"))[1] == "xmult"
            and vj_f.key != "j_stencil"
            and not _is_xmult_archetype_compatible(vj_f.key, prim_hand, state=state)
        )
        _vj_zero_score_clogger = vj_f.edition is None and (
            _vj_zero_scaler
            or _vj_off_arch_xm_fod
            or vj_f.key in ("j_8_ball", "j_seance", "j_ring_master", "j_matador")
            or (vj_f.key == "j_splash" and not _splash_live_syn_fod)
            or (state.ante >= 5 and vj_f.key == "j_space" and not state.has_joker("j_oops"))
            or (state.ante >= 5 and vj_f.key in (_PASSIVE_ECON_KEYS | {"j_sixth_sense", "j_hallucination", "j_riff_raff"}))
            or (
                state.ante >= 5
                and vj_f.key in ("j_juggler", "j_drunkard")
                and not (
                    vj_f.key == "j_juggler"
                    and (state.has_joker("j_baron") or state.has_joker("j_shoot_the_moon") or state.has_joker("j_stuntman"))
                )
            )
            or (state.ante == 8 and _next_blind_target(state)[0] == "Boss" and vj_f.key in _ROUND_END_ECON_KEYS)
        )
        stencil_safe_fodder = (
            not vj_f.debuff
            and (vj_f.key not in _no_standalone_fodder or _vj_off_arch_xm_fod)
            and not (state.ante <= 4 and vj_f.key in _no_standalone_econ_a14)
            and ((has_campfire_fod or has_stencil_fod) and _vj_zero_score_clogger)
        )
        if (
            stencil_safe_fodder
            or vj_f.rental
            or vj_f.debuff
            or (vj_f.key == "j_pareidolia" and boss_k_ops == "bl_plant" and _next_blind_target(state)[0] == "Boss")
            or (vj_f.key == "j_madness" and state.stake < 4 and (state.hands[prim_hand].level if prim_hand in state.hands else 1) < 4)
            or JOKER_FUTURE_ROLES.get(vj_f.key, (6.0, "util"))[0] < 0.0
        ):
            dec_sf = ShopDecision(action="sell_joker", index=vj_f.index, reason=f"sell {vj_f.name} (+${vj_f.sell_cost})")
            ops.append(_ShelfOp(f"sell_fodder_{vj_f.index}", "sell_fodder", dec_sf, None, f"sell_fodder_{vj_f.index}", sold_joker_idx=vj_f.index, sold_joker_sort_id=vj_f.sort_id))
            added_sf_idx.add(vj_f.index)
    if not state.has_joker("j_swashbuckler"):
        for vj_egg in all_sellables:
            if vj_egg.key == "j_egg" and vj_egg.index not in added_sf_idx and int(vj_egg.sell_cost) >= 7:
                if avail_base < 12 or state.ante >= 5 or _eval_blind_survival(state, _next_blind_target(state)[1], prim_hand, n_samples=2)[0] < 0.85:
                    dec_egg = ShopDecision(action="sell_joker", index=vj_egg.index, reason=f"sell matured Egg (+${vj_egg.sell_cost})")
                    ops.append(_ShelfOp(f"sell_fodder_{vj_egg.index}", "sell_fodder", dec_egg, None, f"sell_fodder_{vj_egg.index}", sold_joker_idx=vj_egg.index, sold_joker_sort_id=vj_egg.sort_id))
                    added_sf_idx.add(vj_egg.index)
    has_ready_invis_ops = any(_is_ready_invisible(j) for j in state.jokers)
    max_2_sell = sum(sorted((int(s.sell_cost) for s in all_sellables if not (s.key == "j_chaos" and state.free_rerolls > 0 and not s.debuff)), reverse=True)[:2])
    live_k_liq = {j.key for j in state.jokers if not j.debuff and not j.hidden}
    unaffordable_hi_target = any(
        it.set == "Joker"
        and avail_base < int(it.cost) <= avail_base + max_2_sell
        and (
            JOKER_FUTURE_ROLES.get(it.key, (6.0, "util"))[1] in ("xmult", "copier")
            or it.edition == "polychrome"
            or it.key == "j_luchador"
            or (it.key == "j_mr_bones" and (state.ante >= 6 or _next_blind_target(state)[0] == "Boss"))
            or (it.key in ("j_ride_the_bus", "j_green_joker", "j_supernova", "j_trousers", "j_burglar", "j_stuntman") and state.ante <= 5)
            or (it.key == "j_sock_and_buskin" and bool(live_k_liq & {"j_photograph", "j_triboulet", "j_smiley", "j_scary_face"}))
            or (it.key == "j_hanging_chad" and bool(live_k_liq & {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"}))
        )
        for it in state.shop_jokers
    ) or any(
        v.key not in state.vouchers
        and avail_base < int(v.cost) <= avail_base + max_2_sell
        and (
            v.key in ("v_antimatter", "v_directors_cut", "v_retcon", "v_grabber", "v_nacho_tong")
            or (state.ante <= 4 and v.key in ("v_telescope", "v_clearance_sale", "v_overstock_norm"))
        )
        for v in state.shop_vouchers
    )
    _never_liquidate_xm = {
        "j_campfire", "j_constellation", "j_hologram", "j_vampire", "j_steel_joker",
        "j_glass", "j_lucky_cat", "j_stencil", "j_acrobat", "j_dusk", "j_ramen",
        "j_card_sharp", "j_blackboard", "j_cavendish", "j_duo", "j_trio", "j_family",
        "j_order", "j_tribe", "j_ancient", "j_baseball", "j_drivers_license", "j_burglar",
    }
    if has_ready_invis_ops or unaffordable_hi_target:
        for vj_liq in all_sellables:
            if vj_liq.index in added_sf_idx:
                continue
            if vj_liq.key == "j_credit_card" and int(state.money) < 0:
                continue
            if vj_liq.key == "j_chaos" and state.free_rerolls > 0 and not vj_liq.debuff:
                continue
            if int(vj_liq.rarity or 1) >= 4 or vj_liq.key in ("j_blueprint", "j_brainstorm"):
                continue
            _, liq_role = JOKER_FUTURE_ROLES.get(vj_liq.key, (6.0, "util"))
            _liq_off_arch_xm = (
                liq_role == "xmult"
                and vj_liq.key in ("j_duo", "j_trio", "j_family", "j_order", "j_tribe")
                and not _is_xmult_archetype_compatible(vj_liq.key, prim_hand, state=state)
            )
            _zero_score_poly_liq_ok = (
                not has_ready_invis_ops
                and vj_liq.key in ("j_8_ball", "j_seance", "j_loyalty_card", "j_credit_card", "j_juggler", "j_drunkard")
                and any(
                    it_x.set == "Joker"
                    and avail_base < int(it_x.cost) <= avail_base + max_2_sell
                    and JOKER_FUTURE_ROLES.get(it_x.key, (6.0, "util"))[1] in ("xmult", "copier")
                    for it_x in state.shop_jokers
                )
            )
            if not vj_liq.debuff and (
                (vj_liq.edition == "polychrome" and not _zero_score_poly_liq_ok)
                or (vj_liq.key in _never_liquidate_xm and not _liq_off_arch_xm)
                or (liq_role == "xmult" and _is_active_xmult_joker(vj_liq, state=state) and not _liq_off_arch_xm)
                or (not has_ready_invis_ops and vj_liq.key in ("j_stuntman", "j_four_fingers", "j_shortcut"))
            ):
                continue
            if has_ready_invis_ops and JOKER_FUTURE_ROLES.get(vj_liq.key, (6.0, "util"))[0] >= 18.0 and not (vj_liq.key in _PASSIVE_ECON_KEYS):
                continue
            if not has_ready_invis_ops and int(vj_liq.sell_cost) <= 0:
                continue
            dec_liq = ShopDecision(action="sell_joker", index=vj_liq.index, reason=f"liquidate {vj_liq.name} (+${vj_liq.sell_cost})")
            ops.append(_ShelfOp(
                f"sell_fodder_{vj_liq.index}", "sell_fodder", dec_liq, None,
                f"sell_fodder_{vj_liq.index}", sold_joker_idx=vj_liq.index,
                sold_joker_sort_id=vj_liq.sort_id, require_second_step=True,
            ))
            added_sf_idx.add(vj_liq.index)


def _build_joker_and_swap_ops(
    state: GameState,
    prim_hand: str,
    base_victims: Sequence[JokerCard],
    all_sellables: Sequence[JokerCard],
    boss_k_ops: str,
    raw_boss_t_ops: float,
    boss_b_ops: Optional[BlindInfo],
    avail_base: int,
    dev_r_ops: int,
    is_pre_boss_ops: bool,
    pb_cache: Dict[str, Optional[float]],
    ops: List[_ShelfOp],
) -> None:
    """Append buy-joker and swap-joker shelf operations for visible Joker shop items."""
    _pure_zero_econ = _PASSIVE_ECON_KEYS
    _round_end_only_econ = _ROUND_END_ECON_KEYS
    for it in state.shop_jokers:
        if it.set != "Joker":
            continue
        tok = f"j_{it.index}_{it.sort_id or it.key}"
        cand = _item_to_joker_card(it)
        if cand is None:
            continue
        post_cf_buy_cash = avail_base - int(it.cost)
        if (
            cand.key == "j_campfire"
            and (_joker_raw_xmult(cand) or 1.0) <= 1.05
            and (
                (state.ante == 8 and post_cf_buy_cash >= 12)
                or (5 <= state.ante <= 7 and post_cf_buy_cash >= 28)
                or (state.ante <= 4 and post_cf_buy_cash >= 32)
            )
        ):
            cand.ability = copy.deepcopy(cand.ability) if isinstance(cand.ability, dict) else {}
            cand.ability["x_mult"] = 1.50 if (post_cf_buy_cash >= (16 if state.ante == 8 else 32) and (not is_pre_boss_ops or state.ante == 8)) else 1.25
        if (
            dev_r_ops <= 1
            and int(it.cost) >= 2
            and not state.has_joker("j_campfire")
            and cand.edition not in ("foil", "holo", "polychrome", "negative")
            and (cand.key in _round_end_only_econ or (dev_r_ops == 0 and cand.key in _pure_zero_econ))
        ):
            continue
        if (
            state.ante <= 2
            and cand.key in _pure_zero_econ
            and cand.edition not in ("foil", "holo", "polychrome", "negative")
        ):
            _non_standalone_a1 = _pure_zero_econ | {
                "j_acrobat", "j_blueprint", "j_brainstorm", "j_oops",
                "j_ring_master", "j_pareidolia", "j_hanging_chad", "j_sock_and_buskin",
                "j_square", "j_runner", "j_wee", "j_ceremonial", "j_vampire",
                "j_constellation", "j_hologram", "j_obelisk", "j_superposition", "j_hack",
            }
            if boss_k_ops == "bl_club":
                _non_standalone_a1 = _non_standalone_a1 | {"j_seeing_double"}
            has_real_sc = any(
                not j.hidden and not j.debuff and (j.key not in _non_standalone_a1 or j.edition in ("foil", "holo", "polychrome"))
                for j in state.jokers
            )
            if not has_real_sc and any(not j.hidden and j.key in _pure_zero_econ for j in state.jokers):
                continue
            if (
                not has_real_sc
                and int(it.cost) >= 4
                and (int(state.money) - int(it.cost)) <= 2
                and cand.key in ("j_egg", "j_gift", "j_satellite", "j_to_the_moon")
            ):
                p_next_ec_a12 = _eval_blind_survival(
                    state,
                    raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1],
                    prim_hand,
                    boss_blind=(boss_b_ops if is_pre_boss_ops else None),
                    n_samples=2,
                )[0]
                if p_next_ec_a12 < 0.90:
                    continue
        if (
            cand.key == "j_splash"
            and cand.edition not in ("holo", "polychrome", "negative")
            and not state.has_joker("j_flower_pot")
            and not state.has_joker("j_seeing_double")
        ):
            continue
        if (
            cand.key == "j_flower_pot"
            and cand.edition not in ("holo", "polychrome", "negative")
            and not state.has_joker("j_splash")
            and sum(1 for c in state.full_deck if not c.debuff and c.enhancement == "m_wild") < 5
        ):
            continue
        if (
            cand.key == "j_troubadour"
            and cand.edition not in ("polychrome", "negative")
            and prim_hand in ("High Card", "Pair", "Two Pair")
        ):
            has_scaled_held_tr = (
                (
                    state.has_joker("j_baron")
                    and (
                        state.has_joker("j_mime")
                        or sum(1 for c_tr in state.full_deck if not c_tr.debuff and not c_tr.is_stone and c_tr.rank_id == 13) >= 7
                    )
                )
                or (
                    state.has_joker("j_shoot_the_moon")
                    and (
                        state.has_joker("j_mime")
                        or sum(1 for c_tr in state.full_deck if not c_tr.debuff and not c_tr.is_stone and c_tr.rank_id == 12) >= 7
                    )
                )
            )
            if not has_scaled_held_tr:
                continue
        if (
            cand.key == "j_campfire"
            and cand.edition not in ("polychrome", "negative")
            and (_joker_raw_xmult(cand) or 1.0) <= 1.05
            and state.ante <= 4
            and post_cf_buy_cash < (16 if state.ante <= 3 else 18)
            and not (
                state.ante == 4
                and post_cf_buy_cash >= 10
                and (state.has_joker("j_vagabond") or state.has_joker("j_cartomancer") or state.has_voucher("v_clearance_sale"))
            )
        ):
            continue
        if (
            cand.key == "j_drivers_license"
            and cand.edition not in ("polychrome", "negative")
            and state.ante >= 5
            and sum(1 for c_dl in state.full_deck if c_dl.enhancement != "none") < (13 if state.ante >= 7 else (11 if state.ante == 6 else 8))
        ):
            continue
        if (
            cand.key == "j_vampire"
            and cand.edition not in ("polychrome", "negative")
            and (_joker_raw_xmult(cand) or 1.0) <= 1.05
            and state.ante >= 6
            and not state.has_joker("j_midas_mask")
        ):
            allow_a6_zero_xm_vamp = (
                state.ante == 6
                and not is_pre_boss_ops
                and _count_strong_xmult(state.jokers, prim_hand, state=state) == 0
                and (
                    sum(1 for c_vp in state.full_deck if c_vp.enhancement != "none") >= 2
                    or (int(state.money) - int(it.cost)) >= 16
                )
            )
            if not allow_a6_zero_xm_vamp:
                continue
        if (
            cand.key == "j_photograph"
            and cand.edition not in ("polychrome", "negative")
            and state.ante >= 4
        ):
            _prim_bm_ph_chk = float(state.hands[prim_hand].mult) if prim_hand in state.hands else 2.0
            _has_big_bar_ph_chk = any(
                not jm_ph.debuff and not jm_ph.hidden
                and jm_ph.key in ("j_green_joker", "j_ride_the_bus", "j_supernova", "j_trousers", "j_bootstraps", "j_red_card", "j_flash")
                and (
                    float((jm_ph.ability or {}).get("mult", 0.0) or 0.0) >= 18.0
                    or (jm_ph.key == "j_supernova" and int(state.hands[prim_hand].played if prim_hand in state.hands else 0) >= 16)
                )
                for jm_ph in state.jokers
            )
            _max_2_sell_ph = sum(sorted((int(s.sell_cost) for s in all_sellables), reverse=True)[:2])
            _has_co_shelf_photo_retrig = any(
                sj_pr.set == "Joker"
                and sj_pr.index != it.index
                and sj_pr.key in ("j_hanging_chad", "j_sock_and_buskin")
                and (int(it.cost) + int(sj_pr.cost)) <= avail_base + _max_2_sell_ph
                for sj_pr in state.shop_jokers
            )
            has_live_photo_syn = (
                state.has_joker("j_hanging_chad")
                or state.has_joker("j_sock_and_buskin")
                or _has_co_shelf_photo_retrig
                or (
                    boss_k_ops not in ("bl_plant", "bl_mark")
                    and (state.has_joker("j_ancient") or state.has_joker("j_bloodstone"))
                )
                or (
                    state.ante <= 5
                    and _prim_bm_ph_chk >= 8.0
                    and not _has_big_bar_ph_chk
                    and (state.has_joker("j_blueprint") or state.has_joker("j_brainstorm"))
                )
                or (
                    state.ante <= 6
                    and boss_k_ops not in ("bl_plant", "bl_mark")
                    and not state.has_joker("j_ride_the_bus")
                    and not _has_big_bar_ph_chk
                    and _count_strong_xmult(state.jokers, prim_hand, state=state) == 0
                    and (
                        _prim_bm_ph_chk >= (5.0 if state.ante == 4 else 8.0)
                        or (state.ante == 4 and cand.edition in ("foil", "holo"))
                        or state.has_joker("j_smiley")
                        or (state.ante == 4 and not is_pre_boss_ops and len(state.jokers) < state.joker_slots)
                    )
                )
            )
            if not has_live_photo_syn:
                continue
        if (
            cand.key == "j_baron"
            and cand.edition not in ("polychrome", "negative")
            and state.ante >= 4
        ):
            k_kings_ops = sum(1 for c_kb in state.full_deck if not c_kb.debuff and not c_kb.is_stone and c_kb.rank_id == 13) if state.full_deck else 4
            has_baron_engine_ops = (
                state.has_joker("j_mime")
                or state.has_joker("j_dna")
                or any(c_kb.key in ("c_cryptid", "c_death", "c_strength") for c_kb in state.consumables)
            )
            allow_baron_ops = (
                k_kings_ops >= 6
                or (k_kings_ops >= 5 and (has_baron_engine_ops or (state.ante == 4 and len(state.jokers) < state.joker_slots)))
            )
            if not allow_baron_ops:
                continue
        if (
            cand.key == "j_riff_raff"
            and cand.edition not in ("polychrome", "negative")
            and state.ante >= 4
            and len(state.jokers) >= state.joker_slots
            and not state.has_joker("j_campfire")
        ):
            continue
        if (
            cand.key == "j_seeing_double"
            and cand.edition not in ("polychrome", "negative")
            and state.ante >= 5
            and prim_hand in ("High Card", "Pair")
            and not state.has_joker("j_smeared")
            and not (state.has_joker("j_splash") and not state.has_joker("j_half"))
        ):
            continue
        if (
            cand.key == "j_splash"
            and cand.edition not in ("holo", "polychrome", "negative")
            and state.ante >= 4
            and (
                len(state.jokers) >= state.joker_slots
                or state.has_joker("j_half")
                or (
                    not state.has_joker("j_seeing_double")
                    and not (state.has_joker("j_flower_pot") and prim_hand not in ("High Card", "Pair"))
                )
            )
        ):
            continue
        if (
            cand.key == "j_invisible"
            and cand.edition != "negative"
            and (state.ante >= 7 or (state.ante == 6 and is_pre_boss_ops))
        ):
            p_inv_imm = _eval_blind_survival(
                state,
                raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1],
                prim_hand,
                boss_blind=(boss_b_ops if is_pre_boss_ops else None),
                n_samples=4,
                is_ante8_final=(state.ante == 8 and is_pre_boss_ops),
            )[0]
            if p_inv_imm < 0.90 or state.ante >= 8:
                continue
        if (
            state.ante >= 4
            and cand.edition not in ("holo", "polychrome", "negative")
            and (
                cand.key in ("j_loyalty_card", "j_seance")
                or (
                    cand.key == "j_merry_andy"
                    and (
                        state.ante >= 5
                        or state.has_joker("j_burglar")
                        or not any(state.has_joker(k_ma) for k_ma in ("j_yorick", "j_castle", "j_hit_the_road", "j_mail"))
                    )
                )
                or (
                    cand.key == "j_pareidolia"
                    and not any(
                        state.has_joker(k_pa)
                        for k_pa in ("j_photograph", "j_sock_and_buskin", "j_smiley", "j_scary_face", "j_midas_mask", "j_caino", "j_business", "j_reserved_parking")
                    )
                )
                or (
                    cand.key == "j_mime"
                    and not state.has_joker("j_baron")
                    and not state.has_joker("j_shoot_the_moon")
                    and (
                        sum(1 for c_mm in state.full_deck if not c_mm.debuff and c_mm.is_steel) < 4
                        if len(state.jokers) >= state.joker_slots
                        else sum(1 for c_mm in state.full_deck if not c_mm.debuff and (c_mm.is_steel or c_mm.seal == "Blue")) <= 2
                    )
                )
                or (
                    state.ante >= 5
                    and cand.key == "j_space"
                    and not (state.ante == 5 and not is_pre_boss_ops and len(state.jokers) < state.joker_slots and state.has_joker("j_oops"))
                )
                or (state.ante >= 5 and cand.key == "j_obelisk" and (_joker_raw_xmult(cand) or 1.0) <= 1.05)
                or (state.ante >= 5 and cand.key == "j_glass" and (_joker_raw_xmult(cand) or 1.0) <= 1.05 and sum(1 for c_gl in state.full_deck if c_gl.is_glass) == 0)
            )
        ):
            continue
        if (
            cand.key == "j_credit_card"
            and cand.edition not in ("polychrome", "negative")
            and (
                (state.ante >= 3 and int(state.money) >= 15)
                or (cand.edition != "holo" and state.ante >= 8 and is_pre_boss_ops and int(state.money) >= 4)
            )
        ):
            continue
        if (
            cand.key == "j_baseball"
            and cand.edition not in ("polychrome", "negative")
        ):
            uncomm_live_ops = sum(
                1 for j_bb in state.jokers
                if not j_bb.hidden and not j_bb.debuff and j_bb.key != "j_baseball" and int(j_bb.rarity or 1) == 2
            )
            post_bb_open = int(state.money) - int(it.cost)
            rich_a45_bb_seed = (
                4 <= state.ante <= 5
                and not is_pre_boss_ops
                and post_bb_open >= 35
                and _count_strong_xmult(state.jokers, prim_hand, state=state) == 0
            )
            if uncomm_live_ops == 0 and not rich_a45_bb_seed:
                continue
            sxm_open_bb = _count_strong_xmult(state.jokers, prim_hand, state=state)
            if uncomm_live_ops == 1 and cand.edition != "holo" and (
                (state.ante >= 6 and sxm_open_bb >= 2)
                or (is_pre_boss_ops and state.ante >= 4 and sxm_open_bb >= 1)
                or (
                    state.stake >= 3
                    and state.ante < 8
                    and post_bb_open < (
                        6
                        if (state.ante <= 3 and len(state.jokers) < state.joker_slots)
                        else (12 if sxm_open_bb <= 1 else 20)
                    )
                )
            ):
                continue
        if state.ante <= 2 and cand.edition not in ("foil", "holo", "polychrome", "negative"):
            _early_zero_sc_keys = _CRIMSON_ZERO_SCORING_KEYS | {
                "j_acrobat", "j_blueprint", "j_brainstorm", "j_oops",
                "j_ring_master", "j_pareidolia", "j_hanging_chad", "j_sock_and_buskin",
                "j_square", "j_runner", "j_wee", "j_ceremonial", "j_vampire",
                "j_constellation", "j_hologram", "j_obelisk", "j_superposition", "j_hack",
                "j_baseball", "j_campfire", "j_mime",
            }
            has_live_early_sc = any(
                not j_es.hidden
                and not j_es.debuff
                and (
                    j_es.edition in ("foil", "holo", "polychrome")
                    or (j_es.key == "j_riff_raff" and len(state.jokers) < state.joker_slots)
                    or (j_es.key == "j_fortune_teller" and int(state.tarots_used) >= 3)
                    or (j_es.key != "j_fortune_teller" and j_es.key not in _early_zero_sc_keys)
                    or float((j_es.ability or {}).get("mult", 0) or 0) >= 4.0
                    or float((j_es.ability or {}).get("chips", 0) or 0) >= 20.0
                    or (_joker_raw_xmult(j_es) or 1.0) >= 1.25
                )
                for j_es in state.jokers
            )
            if not has_live_early_sc:
                if cand.key in ("j_blueprint", "j_brainstorm") and (int(state.money) - int(it.cost)) < 10:
                    has_co_shelf_sc = any(
                        sj_co.set == "Joker"
                        and sj_co.index != it.index
                        and sj_co.key not in _early_zero_sc_keys
                        and sj_co.key != "j_fortune_teller"
                        and (int(it.cost) + int(sj_co.cost)) <= avail_base
                        for sj_co in state.shop_jokers
                    ) or (
                        state.ante == 1
                        and not is_pre_boss_ops
                        and any(
                            "Buffoon" in str(bp_co.name or "")
                            and (int(it.cost) + int(bp_co.cost)) <= avail_base - 4
                            for bp_co in state.shop_boosters
                        )
                    )
                    if not has_co_shelf_sc:
                        continue
                if state.ante == 1 and cand.key == "j_fortune_teller" and int(state.tarots_used) <= 1 and (int(state.money) - int(it.cost)) < 8:
                    continue
        if (
            state.stake >= 3
            and state.ante >= 3
            and cand.key in ("j_blueprint", "j_brainstorm")
            and cand.edition not in ("polychrome", "negative")
            and (state.has_joker("j_blueprint") or state.has_joker("j_brainstorm"))
            and _count_strong_xmult(state.jokers, prim_hand, state=state) == 0
            and (int(state.money) - int(it.cost)) < 20
        ):
            continue
        if (
            cand.key == "j_idol"
            and cand.edition not in ("polychrome", "negative")
        ):
            max_dup_id, tot_ns_id = _max_idol_rank_suit_copies(state)
            if max_dup_id < 5 and (tot_ns_id <= 0 or (float(max_dup_id) / float(tot_ns_id)) < 0.22):
                continue
        if (
            cand.key == "j_ancient"
            and cand.edition not in ("polychrome", "negative")
            and state.has_joker("j_burglar")
            and state.deck != "b_checkered"
            and not state.has_joker("j_smeared")
        ):
            continue
        if (
            cand.key == "j_burglar"
            and boss_k_ops == "bl_fish"
            and not state.has_joker("j_chicot")
            and not (
                (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon"))
                and (not state.boss_rerolled or state.has_voucher("v_retcon"))
                and (avail_base - int(it.cost)) >= 10
            )
        ):
            continue
        if (
            cand.key in ("j_bull", "j_bootstraps")
            and cand.edition not in ("polychrome", "negative")
            and state.ante >= 4
            and (int(state.money) - int(it.cost)) < 15
        ):
            continue
        if (
            cand.key == "j_hit_the_road"
            and cand.edition not in ("polychrome", "negative")
            and state.ante >= 4
            and (
                state.has_joker("j_burglar")
                or sum(1 for c_htr in state.full_deck if not c_htr.debuff and not c_htr.is_stone and c_htr.rank_id == 11) <= 5
            )
        ):
            continue
        if (
            cand.key == "j_stencil"
            and cand.edition not in ("polychrome", "negative")
            and not state.has_joker("j_stencil")
            and state.ante >= 3
        ):
            owned_negs_st = sum(1 for j_st in state.jokers if not j_st.hidden and j_st.edition == "negative")
            non_neg_owned_st = sum(1 for j_st in state.jokers if not j_st.hidden and j_st.edition != "negative")
            base_slots_st = max(1, int(state.joker_slots) - owned_negs_st)
            if non_neg_owned_st >= base_slots_st:
                # At 5/5 full non-negative slots, buying/swapping into Joker Stencil yields 1.0x (pure dead slot)!
                continue
            if state.ante >= 5 and non_neg_owned_st >= max(3, base_slots_st - 1) and int(it.cost) >= 6:
                continue
        if (
            state.ante >= 5
            and len(state.jokers) >= state.joker_slots
            and cand.key in ("j_four_fingers", "j_shortcut")
            and cand.edition not in ("holo", "polychrome", "negative")
            and not any(
                state.has_joker(k_fs_l)
                for k_fs_l in ("j_runner", "j_order", "j_tribe", "j_ancient", "j_superposition", "j_bloodstone", "j_smeared")
            )
        ):
            continue
        if (
            cand.key == "j_mr_bones"
            and cand.edition not in ("holo", "polychrome", "negative")
            and state.ante <= 6
        ):
            if state.ante <= 5 and not is_pre_boss_ops:
                allow_a5_big_bones = False
                if (
                    state.ante == 5
                    and _next_blind_target(state)[0] == "Big"
                    and boss_k_ops in ("bl_needle", "bl_wall", "bl_flint")
                ):
                    p_big_bn = _eval_blind_survival(state, _next_blind_target(state)[1], prim_hand, n_samples=2)[0]
                    p_boss_bn = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)[0]
                    allow_a5_big_bones = (p_big_bn >= 0.85 and p_boss_bn < 0.68)
                if not allow_a5_big_bones:
                    continue
            if is_pre_boss_ops:
                if pb_cache["p_pre_boss_ops"] is None:
                    pb_cache["p_pre_boss_ops"] = _eval_blind_survival(
                        state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=(8 if boss_k_ops == "bl_needle" else 4)
                    )[0]
                if pb_cache["p_pre_boss_ops"] >= (0.72 if boss_k_ops == "bl_needle" else 0.48):
                    continue
        if (
            state.ante <= 3
            and cand.key in ("j_four_fingers", "j_shortcut")
            and cand.edition not in ("holo", "polychrome", "negative")
            and not any(
                state.has_joker(k_fs_e)
                for k_fs_e in ("j_runner", "j_order", "j_tribe", "j_ancient", "j_superposition", "j_bloodstone")
            )
            and (int(state.money) - int(it.cost)) < 20
        ):
            if pb_cache["p_pre_boss_ops"] is None:
                pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
            if pb_cache["p_pre_boss_ops"] < 0.88:
                continue
        if len(state.jokers) < state.joker_slots or cand.edition == "negative":
            allow_open_buy = True
            if (
                cand.edition not in ("polychrome", "negative")
                and (
                    (cand.key == "j_blackboard" and state.has_joker("j_burglar"))
                    or (cand.key == "j_burglar" and state.has_joker("j_blackboard"))
                )
                and sum(1 for c_rb in state.full_deck if not c_rb.is_stone and not c_rb.is_wild and c_rb.suit in ("Hearts", "Diamonds")) > max(10, len(state.full_deck) // 4)
            ):
                allow_open_buy = False
            if (
                cand.edition != "negative"
                and state.has_joker("j_stencil")
                and len(state.jokers) >= 2
                and cand.key not in ("j_luchador", "j_chicot")
                and not (cand.key == "j_mr_bones" and is_pre_boss_ops)
                and not (
                    cand.key in ("j_blueprint", "j_brainstorm", "j_cavendish", "j_triboulet")
                    or (cand.key == "j_photograph" and (state.has_joker("j_hanging_chad") or state.has_joker("j_sock_and_buskin")))
                )
                and (state.ante >= 4 or is_pre_boss_ops)
            ):
                can_reroll_heart_st = (
                    boss_k_ops == "bl_final_heart"
                    and (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon"))
                    and (not state.boss_rerolled or state.has_voucher("v_retcon"))
                    and (avail_base - int(it.cost)) >= 10
                )
                st_chk_tgt = raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1]
                st_chk_bb = None if can_reroll_heart_st else (boss_b_ops if is_pre_boss_ops else None)
                _, m_st_cur, _ = _eval_blind_survival(state, st_chk_tgt, prim_hand, boss_blind=st_chk_bb, n_samples=8, is_ante8_final=(state.ante == 8 and is_pre_boss_ops and not can_reroll_heart_st))
                st_buy_sim = _clone_state_with_mods(state, list(state.jokers) + [cand], money=max(0, int(state.money) - int(it.cost)), vouchers=state.vouchers)
                _, m_st_aft, _ = _eval_blind_survival(st_buy_sim, st_chk_tgt, prim_hand, boss_blind=st_chk_bb, n_samples=8, is_ante8_final=(state.ante == 8 and is_pre_boss_ops and not can_reroll_heart_st))
                if m_st_aft < m_st_cur * 0.96:
                    allow_open_buy = False
            if allow_open_buy:
                dec = ShopDecision(action="buy_joker", area="jokers", index=it.index, reason=f"buy {it.name} (${it.cost})")
                ops.append(_ShelfOp(f"buy_{tok}", "buy_joker", dec, it, tok, cand_joker=cand))
            if cand.edition != "negative" and state.has_joker("j_stencil") and len(state.jokers) >= 2:
                cand_role_st = JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1]
                st_victims = [
                    sv for sv in all_sellables
                    if (sv.key != "j_stencil" or cand_role_st in ("xmult", "copier"))
                    and int(sv.rarity or 1) < 4
                    and (
                        JOKER_FUTURE_ROLES.get(sv.key, (6.0, "util"))[1] not in ("xmult", "copier")
                        or not _is_xmult_archetype_compatible(sv.key, prim_hand, state=state)
                    )
                    and sv.key not in ("j_hanging_chad", "j_sock_and_buskin", "j_hack", "j_burglar", "j_supernova", "j_green_joker", "j_ride_the_bus", "j_trousers", "j_square", "j_wee", "j_stuntman")
                ]
                for vj in st_victims:
                    dec_st = ShopDecision(
                        action="sell_joker", index=vj.index, reason=f"swap {vj.name} -> {it.name} (${it.cost})",
                        buy_after_sell_sort_id=it.sort_id, buy_after_sell_key=it.key,
                    )
                    ops.append(_ShelfOp(f"swap_{tok}_v{vj.index}", "swap_joker", dec_st, it, tok, cand_joker=cand, sold_joker_idx=vj.index, sold_joker_sort_id=vj.sort_id))
            elif cand.edition != "negative" and avail_base < int(it.cost) and not state.has_joker("j_stencil"):
                # Open-slot short-cash atomic swap: sell 1 weak filler (e.g. spent Chaos in A2) to afford a strong shelf joker!
                short_victims = [
                    sv for sv in all_sellables
                    if avail_base + int(sv.sell_cost) >= int(it.cost)
                    and int(sv.rarity or 1) < 4
                    and sv.edition != "polychrome"
                    and not (sv.key == "j_chaos" and state.free_rerolls > 0 and not sv.debuff)
                    and (
                        JOKER_FUTURE_ROLES.get(sv.key, (6.0, "util"))[1] not in ("xmult", "copier")
                        or not _is_xmult_archetype_compatible(sv.key, prim_hand, state=state)
                    )
                    and sv.key not in ("j_burglar", "j_mr_bones", "j_stuntman", "j_supernova", "j_green_joker", "j_ride_the_bus", "j_trousers")
                ]
                for vj in short_victims:
                    dec_sh = ShopDecision(
                        action="sell_joker", index=vj.index, reason=f"swap {vj.name} -> {it.name} (${it.cost})",
                        buy_after_sell_sort_id=it.sort_id, buy_after_sell_key=it.key,
                    )
                    ops.append(_ShelfOp(f"swap_{tok}_v{vj.index}", "swap_joker", dec_sh, it, tok, cand_joker=cand, sold_joker_idx=vj.index, sold_joker_sort_id=vj.sort_id))
        else:
            cand_victims = list(base_victims)
            seen_v_idx = {v.index for v in cand_victims}
            for sv_off in all_sellables:
                if (
                    sv_off.index not in seen_v_idx
                    and JOKER_FUTURE_ROLES.get(sv_off.key, (6.0, "util"))[1] == "xmult"
                    and not _is_xmult_archetype_compatible(sv_off.key, prim_hand, state=state)
                ):
                    cand_victims.append(sv_off)
                    seen_v_idx.add(sv_off.index)
            cand_role_ops = JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1]
            live_k_ops_v = {j.key for j in state.jokers if not j.debuff and not j.hidden}
            cand_is_syn_retrig_ops = (
                (cand.key == "j_sock_and_buskin" and bool(live_k_ops_v & {"j_photograph", "j_triboulet", "j_smiley", "j_scary_face"}))
                or (cand.key == "j_hanging_chad" and bool(live_k_ops_v & {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"}))
            )
            if cand_role_ops in ("xmult", "copier") or cand_is_syn_retrig_ops or cand.key in ("j_mr_bones", "j_luchador"):
                for sv_all in all_sellables:
                    if sv_all.index not in seen_v_idx and (
                        cand.key in ("j_mr_bones", "j_luchador")
                        or JOKER_FUTURE_ROLES.get(sv_all.key, (6.0, "util"))[1] not in ("xmult", "copier")
                    ):
                        cand_victims.append(sv_all)
                        seen_v_idx.add(sv_all.index)
            if cand.key not in ("j_mr_bones", "j_luchador", "j_certificate"):
                for sv_sp in all_sellables:
                    if sv_sp.index not in seen_v_idx and sv_sp.key in ("j_mr_bones", "j_certificate"):
                        cand_victims.append(sv_sp)
                        seen_v_idx.add(sv_sp.index)
            for sv in all_sellables:
                if sv.index not in seen_v_idx and avail_base + int(sv.sell_cost) >= int(it.cost):
                    cand_victims.append(sv)
                    seen_v_idx.add(sv.index)
                    break
            zero_tempo_scaler = (
                (
                    (cand.edition is None or (state.ante >= 5 and is_pre_boss_ops and cand.edition != "polychrome"))
                    and (
                        (
                            cand.key in (
                                "j_constellation", "j_flash", "j_red_card", "j_vampire",
                                "j_glass", "j_hologram", "j_lucky_cat", "j_obelisk",
                                "j_green_joker", "j_ride_the_bus", "j_trousers", "j_ceremonial",
                            )
                            and (_joker_raw_xmult(cand) or 1.0) <= 1.05
                            and float(cand.ability.get("mult", 0) or 0) <= 0.0
                        )
                        or (
                            cand.key == "j_fortune_teller"
                            and int(state.tarots_used) <= 2
                        )
                        or (
                            cand.key == "j_campfire"
                            and (_joker_raw_xmult(cand) or 1.0) <= 1.05
                            and (int(state.money) - int(it.cost)) < (12 if state.ante == 8 else 28)
                        )
                        or (
                            cand.key == "j_drivers_license"
                            and sum(1 for c_dl_z in state.full_deck if c_dl_z.enhancement != "none") < 16
                        )
                        or (
                            cand.key in ("j_square", "j_runner", "j_castle", "j_wee")
                            and float((cand.ability.get("extra") or {}).get("chips", 0) if isinstance(cand.ability.get("extra"), dict) else (cand.ability.get("chips", 0) or 0)) <= 0.0
                        )
                        or cand.key in ("j_burnt", "j_space", "j_certificate")
                        or (
                            cand.key == "j_erosion"
                            and len(state.full_deck) > max(40, int(state.starting_deck_size or 52) - (4 if state.ante >= 6 else 2))
                        )
                        or (
                            cand.key == "j_mime"
                            and not state.has_joker("j_baron")
                            and not state.has_joker("j_shoot_the_moon")
                            and sum(1 for c in state.full_deck if not c.debuff and c.is_steel) < 4
                        )
                    )
                )
                or cand.key == "j_loyalty_card"
            )
            p_needle_cur_ops: Optional[float] = None
            p_boss_6_cur_ops: Optional[Tuple[float, float]] = None
            enh_cnt_ops = sum(1 for c in state.full_deck if c.enhancement != "none")
            lucky_cnt_ops = sum(1 for c in state.full_deck if c.is_lucky)
            has_vamp_feeder_ops = state.has_joker("j_midas_mask") or state.has_joker("j_marble") or enh_cnt_ops >= 5
            has_cat_feeder_ops = state.has_joker("j_oops") or lucky_cnt_ops >= 4
            for vj in cand_victims:
                vj_is_pure_zero_econ = vj.key in _pure_zero_econ and vj.edition is None
                if (
                    is_pre_boss_ops
                    and boss_k_ops == "bl_needle"
                    and vj.key in ("j_acrobat", "j_dusk")
                    and not vj.debuff
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                ):
                    if p_needle_cur_ops is None:
                        p_needle_cur_ops = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=16)[0]
                    swapped_ndl_st = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    p_needle_after_ops = _eval_blind_survival(swapped_ndl_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=16)[0]
                    if p_needle_after_ops < p_needle_cur_ops - 0.01 and p_needle_after_ops < 0.96:
                        continue
                if (
                    state.ante == 8
                    and boss_k_ops == "bl_final_heart"
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                    and (
                        cand.key in ("j_dusk", "j_acrobat")
                        or (
                            is_pre_boss_ops
                            and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier")
                            and cand.edition != "polychrome"
                        )
                    )
                ):
                    _, m_ch_cur, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6, is_ante8_final=True)
                    sw_ch_st = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    _, m_ch_aft, _ = _eval_blind_survival(sw_ch_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6, is_ante8_final=True)
                    if m_ch_aft < m_ch_cur * 0.92:
                        continue
                if (
                    is_pre_boss_ops
                    and cand.key == "j_card_sharp"
                    and boss_k_ops in ("bl_needle", "bl_eye")
                    and not state.has_joker("j_chicot")
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                ):
                    can_rr_cs = (
                        (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon"))
                        and (not state.boss_rerolled or state.has_voucher("v_retcon"))
                        and (avail_base + int(vj.sell_cost) - int(it.cost)) >= 10
                    )
                    p_cs_pre = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                    if not (can_rr_cs and p_cs_pre < 0.72):
                        continue
                if (
                    cand.key == "j_baseball"
                    and cand.edition not in ("polychrome", "negative")
                ):
                    uncomm_sw_bb = sum(
                        1 for j_sw_b in state.jokers
                        if j_sw_b is not vj and not j_sw_b.hidden and not j_sw_b.debuff and j_sw_b.key != "j_baseball" and int(j_sw_b.rarity or 1) == 2
                    )
                    post_sw_bb = int(state.money) + int(vj.sell_cost) - int(it.cost)
                    rich_a45_sw_bb = (
                        4 <= state.ante <= 5
                        and not is_pre_boss_ops
                        and post_sw_bb >= 35
                        and _count_strong_xmult(state.jokers, prim_hand, state=state) == 0
                    )
                    if uncomm_sw_bb == 0 and not rich_a45_sw_bb:
                        continue
                    sxm_sw_bb = _count_strong_xmult(state.jokers, prim_hand, state=state)
                    if uncomm_sw_bb == 1 and cand.edition != "holo" and (
                        (state.ante >= 6 and sxm_sw_bb >= 2)
                        or (is_pre_boss_ops and state.ante >= 5 and sxm_sw_bb >= 1)
                        or (state.stake >= 3 and state.ante < 8 and post_sw_bb < (8 if (state.ante <= 5 and sxm_sw_bb == 0) else 12))
                    ):
                        continue
                    if (
                        not vj.debuff
                        and (JOKER_FUTURE_ROLES.get(vj.key, (6.0, "util"))[1] == "mult" or vj.edition == "holo")
                        and _count_pillars([jx for jx in state.jokers if jx is not vj], prim_hand, ante=state.ante, state=state)["mult"] == 0
                        and (float(state.hands[prim_hand].mult) if prim_hand in state.hands else 2.0) <= 7.0
                    ):
                        continue
                _vamp_enh_tarots = {"c_empress", "c_heirophant", "c_magician", "c_lovers", "c_chariot", "c_devil", "c_justice", "c_tower"}
                _post_vamp_cash_chk = int(state.money) + int(vj.sell_cost) - int(it.cost)
                _has_vamp_imm_feed = (
                    any(c_vt.key in _vamp_enh_tarots for c_vt in state.consumables)
                    or any(sj_vt.key in _vamp_enh_tarots and int(sj_vt.cost) <= max(0, _post_vamp_cash_chk - int(state.bankrupt_at)) for sj_vt in state.shop_jokers)
                    or any("Arcana" in str(b_vt.name or "") and int(b_vt.cost) <= max(0, _post_vamp_cash_chk - int(state.bankrupt_at)) for b_vt in state.shop_boosters)
                )
                _cand_triggers_baseball = (
                    int(cand.rarity or 1) == 2
                    and cand.key != "j_baseball"
                    and any(
                        j_b is not vj and not j_b.hidden and not j_b.debuff and j_b.key == "j_baseball"
                        for j_b in state.jokers
                    )
                )
                _erosion_min_thin = (
                    4
                    if (
                        state.ante >= 6
                        and not state.has_joker("j_trading")
                        and not any(c_er.key in ("c_hanged_man", "c_immolate") for c_er in state.consumables)
                    )
                    else 2
                )
                if (
                    state.ante >= 6
                    and cand.key == "j_erosion"
                    and cand.edition not in ("polychrome", "negative")
                    and not _cand_triggers_baseball
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                    and len(state.full_deck) > max(40, int(state.starting_deck_size or 52) - _erosion_min_thin)
                ):
                    continue
                dead_zero_output_cand = (
                    cand.edition not in ("holo", "polychrome", "negative")
                    and (
                        (cand.key == "j_erosion" and len(state.full_deck) > max(40, int(state.starting_deck_size or 52) - _erosion_min_thin))
                        or (cand.key == "j_glass" and (_joker_raw_xmult(cand) or 1.0) <= 1.05 and sum(1 for c in state.full_deck if c.is_glass) == 0)
                        or (
                            cand.key == "j_vampire"
                            and (_joker_raw_xmult(cand) or 1.0) <= 1.05
                            and enh_cnt_ops <= (0 if _cand_triggers_baseball else 1)
                            and not _has_vamp_imm_feed
                            and not ((state.ante <= 4 and _post_vamp_cash_chk >= 10) or (state.ante == 5 and _post_vamp_cash_chk >= 16))
                        )
                        or (
                            cand.key == "j_mime"
                            and (
                                (
                                    not state.has_joker("j_baron")
                                    and not state.has_joker("j_shoot_the_moon")
                                    and sum(1 for c in state.full_deck if not c.debuff and c.is_steel) < 4
                                )
                                or (
                                    is_pre_boss_ops
                                    and sum(
                                        1 for c in state.full_deck
                                        if not c.debuff and (
                                            c.is_steel
                                            or (state.has_joker("j_shoot_the_moon") and not c.is_stone and c.rank_id == 12)
                                            or (state.has_joker("j_baron") and not c.is_stone and c.rank_id == 13)
                                        )
                                    ) <= 5
                                )
                            )
                        )
                        or (
                            cand.key == "j_baseball"
                            and sum(
                                1 for j_sw_b in state.jokers
                                if j_sw_b is not vj and not j_sw_b.hidden and not j_sw_b.debuff and j_sw_b.key != "j_baseball" and int(j_sw_b.rarity or 1) == 2
                            ) == 0
                        )
                        or (cand.key == "j_obelisk" and (_joker_raw_xmult(cand) or 1.0) <= 1.05)
                        or (cand.key == "j_drivers_license" and enh_cnt_ops < 16)
                        or (cand.key == "j_lucky_cat" and (_joker_raw_xmult(cand) or 1.0) <= 1.05 and lucky_cnt_ops <= (0 if _cand_triggers_baseball else 1))
                        or (cand.key == "j_steel_joker" and sum(1 for c in state.full_deck if c.is_steel) <= (0 if _cand_triggers_baseball else (2 if state.ante >= 7 else 1)))
                    )
                )
                if (
                    state.ante >= 4
                    and cand.key in ("j_juggler", "j_drunkard")
                    and cand.edition not in ("holo", "polychrome", "negative")
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                    and vj.key not in ("j_8_ball", "j_seance", "j_ring_master", "j_matador", "j_splash", "j_loyalty_card")
                    and not (
                        cand.key == "j_juggler"
                        and (state.has_joker("j_baron") or state.has_joker("j_shoot_the_moon") or state.has_joker("j_stuntman"))
                    )
                ):
                    continue
                if (
                    state.ante >= 5
                    and cand.key == "j_campfire"
                    and cand.edition != "negative"
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                ):
                    cf_imm_tgt = raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1]
                    cf_imm_bb = boss_b_ops if is_pre_boss_ops else None
                    p_cf_sw_cur, m_cf_sw_cur, _ = _eval_blind_survival(state, cf_imm_tgt, prim_hand, boss_blind=cf_imm_bb, n_samples=4)
                    sw_cf_imm = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    p_cf_sw_aft, m_cf_sw_aft, _ = _eval_blind_survival(sw_cf_imm, cf_imm_tgt, prim_hand, boss_blind=cf_imm_bb, n_samples=4)
                    if (p_cf_sw_aft < 0.72 and p_cf_sw_aft < p_cf_sw_cur - 0.12) or (
                        m_cf_sw_aft < cf_imm_tgt * 0.85 and m_cf_sw_cur >= cf_imm_tgt * 0.95
                    ):
                        continue
                if (
                    dead_zero_output_cand
                    and state.ante >= 2
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                ):
                    _, nt_dz = _next_blind_target(state)
                    dz_tgt = raw_boss_t_ops if is_pre_boss_ops else nt_dz
                    dz_bb = boss_b_ops if is_pre_boss_ops else None
                    p_cur_dz, m_cur_dz, _ = _eval_blind_survival(state, dz_tgt, prim_hand, boss_blind=dz_bb, n_samples=4)
                    sw_dz_st = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    p_aft_dz, m_aft_dz, _ = _eval_blind_survival(sw_dz_st, dz_tgt, prim_hand, boss_blind=dz_bb, n_samples=4)
                    if (p_aft_dz < 0.88 and p_aft_dz < p_cur_dz - 0.04) or (m_aft_dz < dz_tgt * 1.02 and m_cur_dz >= dz_tgt * 1.08):
                        continue
                if (
                    state.ante >= 5
                    and zero_tempo_scaler
                    and not vj.debuff
                    and cand.edition not in ("holo", "polychrome", "negative")
                    and (
                        cand.key in (
                            "j_green_joker", "j_ride_the_bus", "j_trousers", "j_red_card", "j_flash",
                            "j_square", "j_runner", "j_castle", "j_wee", "j_space", "j_certificate",
                        )
                        and not _cand_triggers_baseball
                        or (
                            cand.key == "j_burnt"
                            and not (
                                state.ante == 5
                                and not is_pre_boss_ops
                                and prim_hand in ("High Card", "Pair")
                                and not state.has_joker("j_burglar")
                                and not state.has_joker("j_green_joker")
                            )
                        )
                    )
                ):
                    continue
                if (
                    zero_tempo_scaler
                    and not _cand_triggers_baseball
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                    and (is_pre_boss_ops or state.ante >= 4)
                ):
                    post_zt_cash = int(state.money) + int(vj.sell_cost) - int(it.cost)
                    strong_xm_zt = _count_strong_xmult(state.jokers, prim_hand, state=state)
                    has_copier_no_xm_zt = (state.has_joker("j_blueprint") or state.has_joker("j_brainstorm")) and strong_xm_zt == 0
                    cand_zt_sim = cand
                    holo_add_zt = 0.0
                    const_add_zt = 0.0
                    if cand.key == "j_hologram":
                        std_boost = [b_zt for b_zt in state.shop_boosters if "Standard" in str(b_zt.name or "") and int(b_zt.cost) <= max(0, post_zt_cash - int(state.bankrupt_at))]
                        holo_add_zt = sum(0.50 if "Mega" in str(b_zt.name or "") else 0.25 for b_zt in std_boost)
                        if holo_add_zt <= 0.0 and has_copier_no_xm_zt and state.ante <= 6 and post_zt_cash >= 10:
                            holo_add_zt = 0.25
                        if holo_add_zt > 0.0:
                            cand_zt_sim = copy.copy(cand)
                            cand_zt_sim.ability = copy.deepcopy(cand.ability) if isinstance(cand.ability, dict) else {}
                            cand_zt_sim.ability["x_mult"] = 1.0 + min(0.75, holo_add_zt)
                    elif cand.key == "j_constellation":
                        cel_boost = [b_zt for b_zt in state.shop_boosters if "Celestial" in str(b_zt.name or "") and int(b_zt.cost) <= max(0, post_zt_cash - int(state.bankrupt_at))]
                        pl_boost = [sj_zt for sj_zt in state.shop_jokers if sj_zt.set == "Planet" and int(sj_zt.cost) <= max(0, post_zt_cash - int(state.bankrupt_at))]
                        bs_zt_cnt = sum(1 for c_zt in state.full_deck if c_zt.seal == "Blue")
                        const_add_zt = (
                            sum(0.20 if "Mega" in str(b_zt.name or "") else 0.10 for b_zt in cel_boost)
                            + 0.10 * len(pl_boost)
                            + (0.10 * min(2, bs_zt_cnt) if not is_pre_boss_ops else 0.0)
                        )
                        if const_add_zt <= 0.0 and has_copier_no_xm_zt and state.ante <= 6 and post_zt_cash >= 10:
                            const_add_zt = 0.20 if post_zt_cash >= 18 else 0.10
                        if const_add_zt > 0.0:
                            cand_zt_sim = copy.copy(cand)
                            cand_zt_sim.ability = copy.deepcopy(cand.ability) if isinstance(cand.ability, dict) else {}
                            cand_zt_sim.ability["x_mult"] = 1.0 + min(0.50, const_add_zt)
                    elif cand.key == "j_vampire":
                        arc_boost = [b_zt for b_zt in state.shop_boosters if "Arcana" in str(b_zt.name or "") and int(b_zt.cost) <= max(0, post_zt_cash - int(state.bankrupt_at))]
                        tr_boost = [sj_zt for sj_zt in state.shop_jokers if sj_zt.key in _vamp_enh_tarots and int(sj_zt.cost) <= max(0, post_zt_cash - int(state.bankrupt_at))]
                        held_enh_tr = sum(1 for c_vt in state.consumables if c_vt.key in _vamp_enh_tarots)
                        vamp_add_zt = (
                            sum(0.20 if "Mega" in str(b_zt.name or "") else 0.10 for b_zt in arc_boost)
                            + 0.10 * min(2, len(tr_boost) + held_enh_tr)
                            + (0.10 if enh_cnt_ops >= 3 else (0.05 if enh_cnt_ops >= 1 else 0.0))
                        )
                        if vamp_add_zt > 0.0:
                            cand_zt_sim = copy.copy(cand)
                            cand_zt_sim.ability = copy.deepcopy(cand.ability) if isinstance(cand.ability, dict) else {}
                            cand_zt_sim.ability["x_mult"] = 1.0 + min(0.40, vamp_add_zt)
                    if not is_pre_boss_ops and state.ante >= 5:
                        _, nt_z5 = _next_blind_target(state)
                        p_cur_z5, m_cur_z5, _ = _eval_blind_survival(state, nt_z5, prim_hand, n_samples=4)
                        sw_z5_st = _clone_state_with_mods(
                            state,
                            [cand_zt_sim if jx is vj else jx for jx in state.jokers],
                            money=max(0, post_z5_cash if False else post_zt_cash),
                            vouchers=state.vouchers,
                        )
                        p_aft_z5, m_aft_z5, _ = _eval_blind_survival(sw_z5_st, nt_z5, prim_hand, n_samples=4)
                        if (p_aft_z5 < 0.85 and p_aft_z5 < p_cur_z5 - 0.06) or (m_aft_z5 < nt_z5 * 0.98 and m_cur_z5 >= nt_z5 * 1.05):
                            continue
                    if state.ante >= 5 or (state.ante == 4 and is_pre_boss_ops):
                        if p_boss_6_cur_ops is None:
                            pb6, mb6, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)
                            p_boss_6_cur_ops = (pb6, mb6)
                        sw_zt_st = _clone_state_with_mods(
                            state,
                            [cand_zt_sim if jx is vj else jx for jx in state.jokers],
                            money=max(0, post_zt_cash),
                            vouchers=state.vouchers,
                        )
                        pb6_aft, mb6_aft, _ = _eval_blind_survival(sw_zt_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)
                        has_cash_sc_zt = state.has_joker("j_bootstraps") or state.has_joker("j_bull")
                        pre_boss_zt_min_p = (
                            min(0.55, p_boss_6_cur_ops[0] - 0.16)
                            if (has_copier_no_xm_zt and state.ante <= 6 and post_zt_cash >= 10 and cand.key in ("j_constellation", "j_hologram"))
                            else min(0.75, p_boss_6_cur_ops[0] - 0.06)
                        )
                        has_imm_pack_feed_zt = (cand.key == "j_hologram" and holo_add_zt >= 0.25) or (cand.key == "j_constellation" and const_add_zt >= 0.10)
                        rich_premier_scaler = (
                            (not has_cash_sc_zt or post_zt_cash >= (28 if strong_xm_zt == 0 else 36))
                            and not (is_pre_boss_ops and state.ante >= 5 and pb6_aft < pre_boss_zt_min_p)
                            and (
                                (
                                    cand.key in ("j_constellation", "j_hologram")
                                    and (
                                        (state.ante == 4 and (strong_xm_zt == 0 or has_imm_pack_feed_zt))
                                        or (
                                            state.ante <= 5
                                            and post_zt_cash >= (
                                                0
                                                if (has_imm_pack_feed_zt or (not is_pre_boss_ops and (strong_xm_zt == 0 or (cand.key == "j_hologram" and strong_xm_zt <= 1))))
                                                else (8 if strong_xm_zt == 0 else 14)
                                            )
                                        )
                                        or (
                                            state.ante == 6
                                            and (not is_pre_boss_ops or strong_xm_zt == 0 or has_imm_pack_feed_zt)
                                            and (has_imm_pack_feed_zt or post_zt_cash >= (6 if (strong_xm_zt == 0 or has_copier_no_xm_zt) else 12))
                                        )
                                        or (state.ante == 7 and not is_pre_boss_ops and (has_imm_pack_feed_zt or (strong_xm_zt == 0 and post_zt_cash >= 22)))
                                    )
                                )
                                or (
                                    cand.key == "j_vampire"
                                    and (has_vamp_feeder_ops or enh_cnt_ops >= 2 or _has_vamp_imm_feed or post_zt_cash >= 18 or has_copier_no_xm_zt)
                                    and (
                                        (state.ante <= 5 and (post_zt_cash >= 14 or (strong_xm_zt <= 1 and (_has_vamp_imm_feed or enh_cnt_ops >= 2) and post_zt_cash >= 2)))
                                        or (state.ante == 6 and not is_pre_boss_ops and strong_xm_zt == 0 and (enh_cnt_ops >= 2 or post_zt_cash >= 16))
                                    )
                                )
                            )
                        )
                        if rich_premier_scaler:
                            if cand.key in ("j_hologram", "j_constellation") and (strong_xm_zt == 0 or has_copier_no_xm_zt):
                                if pb6_aft < (0.55 if post_zt_cash < 14 else 0.35) and pb6_aft < p_boss_6_cur_ops[0] - (0.20 if post_zt_cash < 14 else 0.25):
                                    continue
                            elif pb6_aft < p_boss_6_cur_ops[0] - 0.12 and pb6_aft < 0.68:
                                continue
                        elif (pb6_aft < p_boss_6_cur_ops[0] - 0.04 and pb6_aft < 0.90) or (
                            mb6_aft < p_boss_6_cur_ops[1] * 0.92 and pb6_aft < 0.92
                        ):
                            continue
                    elif state.ante == 4:
                        _, nt_z4 = _next_blind_target(state)
                        p_cur_z4 = _eval_blind_survival(state, nt_z4, prim_hand, n_samples=2)[0]
                        if p_cur_z4 < 0.78:
                            sw_z4_st = _clone_state_with_mods(
                                state,
                                [cand if jx is vj else jx for jx in state.jokers],
                                money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                                vouchers=state.vouchers,
                            )
                            p_aft_z4 = _eval_blind_survival(sw_z4_st, nt_z4, prim_hand, n_samples=2)[0]
                            if cand.key in ("j_constellation", "j_hologram"):
                                if p_aft_z4 < 0.35 and p_aft_z4 < p_cur_z4 - 0.15:
                                    continue
                            elif p_aft_z4 < p_cur_z4 - 0.03:
                                continue
                    elif (avail_base + int(vj.sell_cost) - int(it.cost)) < 4:
                        if pb_cache["p_pre_boss_ops"] is None:
                            pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
                        if pb_cache["p_pre_boss_ops"] < 0.94:
                            continue
                if (
                    state.ante >= 4
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                    and (
                        (is_pre_boss_ops and cand.key == "j_blackboard" and boss_k_ops in ("bl_wheel", "bl_fish", "bl_house", "bl_mark"))
                        or (cand.key in ("j_bootstraps", "j_bull") and (int(state.money) + int(vj.sell_cost) - int(it.cost)) < (30 if is_pre_boss_ops else 25))
                    )
                ):
                    if p_boss_6_cur_ops is None:
                        pb6, mb6, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)
                        p_boss_6_cur_ops = (pb6, mb6)
                    sw_c_st = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    pb6_c, mb6_c, _ = _eval_blind_survival(sw_c_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)
                    if (pb6_c < p_boss_6_cur_ops[0] - 0.04 and pb6_c < 0.90) or (
                        mb6_c < p_boss_6_cur_ops[1] * 0.90 and pb6_c < 0.92
                    ):
                        continue
                if (
                    state.ante >= 5
                    and (
                        (
                            cand.key in ("j_hologram", "j_constellation", "j_vampire", "j_lucky_cat")
                            and (_joker_raw_xmult(cand) or 1.0) <= 1.05
                            and (int(state.money) + int(vj.sell_cost) - int(it.cost)) < 18
                        )
                        or (cand.key == "j_drivers_license" and enh_cnt_ops < 16)
                    )
                    and not vj.debuff
                    and JOKER_FUTURE_ROLES.get(vj.key, (0.0, "util"))[1] == "xmult"
                    and _is_active_xmult_joker(vj, state)
                ):
                    continue
                if (
                    is_pre_boss_ops
                    and state.ante >= 5
                    and not vj.debuff
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                    and (
                        cand.key == "j_stuntman"
                        or (
                            JOKER_FUTURE_ROLES.get(vj.key, (0.0, "util"))[1] == "xmult"
                            and _is_active_xmult_joker(vj, state)
                        )
                    )
                ):
                    p_xm_cur_b = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)[0]
                    sw_xm_st = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    p_xm_after_b = _eval_blind_survival(sw_xm_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)[0]
                    req_drop_tol = 0.04 if cand.key == "j_stuntman" else 0.08
                    if p_xm_after_b < p_xm_cur_b - req_drop_tol and p_xm_after_b < 0.88:
                        continue
                if (
                    is_pre_boss_ops
                    and boss_k_ops == "bl_plant"
                    and not state.has_joker("j_chicot")
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                    and cand.edition != "polychrome"
                    and cand.key in (
                        "j_photograph", "j_sock_and_buskin", "j_smiley", "j_scary_face",
                        "j_pareidolia", "j_business", "j_reserved_parking", "j_faceless",
                        "j_midas_mask", "j_shoot_the_moon", "j_baron", "j_triboulet", "j_hanging_chad",
                    )
                ):
                    can_rr_pl = (
                        (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon"))
                        and (not state.boss_rerolled or state.has_voucher("v_retcon"))
                        and (avail_base + int(vj.sell_cost) - int(it.cost)) >= 10
                    )
                    if not can_rr_pl:
                        p_pl_cur, m_pl_cur, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                        if cand.key != "j_hanging_chad" and p_pl_cur < 0.90:
                            continue
                        sw_pl_st = _clone_state_with_mods(
                            state,
                            [cand if jx is vj else jx for jx in state.jokers],
                            money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                            vouchers=state.vouchers,
                        )
                        p_pl_aft, m_pl_aft, _ = _eval_blind_survival(sw_pl_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                        if p_pl_cur < 0.90 and (p_pl_aft < p_pl_cur - 0.02 or m_pl_aft < m_pl_cur * 0.97):
                            continue
                if (
                    not vj.debuff
                    and vj.key == "j_mr_bones"
                    and cand.key not in ("j_luchador", "j_chicot")
                    and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier")
                    and cand.edition != "polychrome"
                ):
                    sw_bn_chk = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    p_boss_wo_bn, m_boss_wo_bn, _ = _eval_blind_survival(
                        sw_bn_chk, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4, is_ante8_final=(state.ante == 8)
                    )
                    if p_boss_wo_bn < 0.75 and m_boss_wo_bn >= raw_boss_t_ops * 0.25:
                        continue
                owned_live_keys_ops = {j.key for j in state.jokers if not j.debuff and not j.hidden}
                vj_xm_now = _joker_raw_xmult(vj) or 1.0
                vj_is_scoring_legendary = (
                    vj.key in ("j_triboulet", "j_chicot")
                    or (vj.key == "j_yorick" and (vj_xm_now >= 1.50 or state.ante <= 5 or not state.has_joker("j_burglar")))
                    or (
                        vj.key == "j_caino"
                        and (
                            vj_xm_now >= 2.0
                            or state.ante <= 4
                            or state.has_joker("j_trading")
                            or any(c_ca.key in ("c_hanged_man", "c_immolate") for c_ca in state.consumables)
                        )
                    )
                )
                _prim_bm_ops = float(state.hands[prim_hand].mult) if prim_hand in state.hands else 2.0
                _has_big_bar_mult_ops = any(
                    not jm_o.debuff and not jm_o.hidden
                    and jm_o.key in ("j_green_joker", "j_ride_the_bus", "j_supernova", "j_trousers", "j_bootstraps", "j_red_card", "j_flash")
                    and (float((jm_o.ability or {}).get("mult", 0.0) or 0.0) >= 20.0 or (jm_o.key == "j_supernova" and int(state.hands[prim_hand].played if prim_hand in state.hands else 0) >= 18))
                    for jm_o in state.jokers
                )
                _photo_copier_valid_ops = (_prim_bm_ops >= 8.0) and (not _has_big_bar_mult_ops)
                _has_glass_or_just_ops = any(c_ju.key == "c_justice" for c_ju in state.consumables) or any(not c_gl.debuff and c_gl.is_glass for c_gl in state.full_deck)
                _splash_enables_xm_ops = state.has_joker("j_flower_pot") or (
                    state.has_joker("j_seeing_double") and prim_hand in ("High Card", "Pair") and not state.has_joker("j_smeared")
                )
                vj_is_photochad = (
                    (
                        vj.key == "j_photograph"
                        and (
                            bool(owned_live_keys_ops & {"j_hanging_chad", "j_sock_and_buskin"})
                            or (_photo_copier_valid_ops and bool(owned_live_keys_ops & {"j_blueprint", "j_brainstorm"}))
                        )
                    )
                    or (
                        vj.key == "j_hanging_chad"
                        and (
                            bool(owned_live_keys_ops & {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"})
                            or (_has_glass_or_just_ops and state.ante <= 7)
                        )
                    )
                    or (vj.key == "j_sock_and_buskin" and bool(owned_live_keys_ops & {"j_photograph", "j_triboulet", "j_bloodstone", "j_ancient"}))
                )
                vj_is_live_premier_xm = (
                    vj_is_scoring_legendary
                    or vj.edition == "polychrome"
                    or vj.key in ("j_blueprint", "j_brainstorm", "j_blackboard", "j_card_sharp", "j_cavendish", "j_campfire", "j_baseball")
                    or (vj.key == "j_acrobat" and not state.has_joker("j_burglar"))
                    or (vj.key == "j_stencil" and vj_xm_now >= 2.0)
                    or (vj.key == "j_burglar" and not (boss_k_ops == "bl_fish" and not state.has_joker("j_chicot")))
                    or (vj.key == "j_burnt" and state.ante <= 7 and prim_hand in ("High Card", "Pair") and not state.has_joker("j_burglar"))
                    or (vj.key == "j_perkeo" and (state.has_voucher("v_observatory") or any(c_pk.key == "c_cryptid" for c_pk in state.consumables)))
                    or (vj.key == "j_smeared" and bool(owned_live_keys_ops & {"j_ancient", "j_bloodstone", "j_tribe"}))
                    or (vj.key == "j_splash" and _splash_enables_xm_ops)
                    or (
                        vj.key == "j_bloodstone"
                        and not (is_pre_boss_ops and boss_k_ops == "bl_head")
                        and (
                            prim_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                            or bool(owned_live_keys_ops & {"j_oops", "j_smeared", "j_hanging_chad", "j_hack", "j_sock_and_buskin", "j_baseball"})
                        )
                    )
                    or (vj.key == "j_oops" and bool(owned_live_keys_ops & {"j_bloodstone", "j_lucky_cat"}))
                    or (
                        vj.key == "j_invisible"
                        and state.ante <= 7
                        and (
                            _count_strong_xmult(state.jokers, prim_hand, state=state) >= 1
                            or any(not jx.debuff and not jx.hidden and jx.edition == "polychrome" for jx in state.jokers)
                        )
                    )
                    or vj_is_photochad
                    or (vj.key in ("j_duo", "j_trio", "j_family", "j_ancient", "j_tribe", "j_order") and _is_xmult_archetype_compatible(vj.key, prim_hand, state=state))
                    or (vj.key == "j_drivers_license" and _is_active_xmult_joker(vj, state=state))
                    or (vj.key == "j_ramen" and vj_xm_now >= 1.50)
                    or (
                        vj.key == "j_constellation"
                        and (
                            vj_xm_now >= 1.10
                            or state.ante <= 6
                            or any("Celestial" in str(b_c.name or "") for b_c in state.shop_boosters)
                            or any(sj_c.set == "Planet" for sj_c in state.shop_jokers)
                        )
                    )
                    or (
                        vj.key == "j_hologram"
                        and (
                            vj_xm_now >= 1.20
                            or state.ante <= 6
                            or any("Standard" in str(b_s.name or "") for b_s in state.shop_boosters)
                        )
                    )
                    or (vj.key == "j_steel_joker" and sum(1 for c_st in state.full_deck if c_st.is_steel) >= 1)
                    or (
                        vj.key == "j_dusk"
                        and state.ante >= 5
                        and not state.has_joker("j_burglar")
                        and (vj.edition in ("holo", "foil", "polychrome") or prim_hand != "High Card")
                    )
                    or (
                        vj.key == "j_vampire"
                        and (
                            vj_xm_now >= 1.20
                            or has_vamp_feeder_ops
                            or (
                                state.ante <= 5
                                and (
                                    int(state.money) >= 16
                                    or enh_cnt_ops >= 2
                                    or bool(owned_live_keys_ops & {"j_blueprint", "j_brainstorm"})
                                )
                            )
                        )
                    )
                    or (vj.key == "j_glass" and (vj_xm_now >= 1.50 or (state.ante <= 4 and sum(1 for c in state.full_deck if c.is_glass) >= 1)))
                    or (vj.key == "j_obelisk" and (vj_xm_now >= 1.50 or (vj.edition == "holo" and vj_xm_now >= 1.20)))
                    or (vj.key == "j_lucky_cat" and (vj_xm_now >= 1.50 or has_cat_feeder_ops))
                )
                if (
                    state.stake >= 3
                    and state.ante >= 3
                    and cand.key in ("j_blueprint", "j_brainstorm")
                    and cand.edition not in ("polychrome", "negative")
                    and vj.key not in ("j_blueprint", "j_brainstorm")
                    and bool(owned_live_keys_ops & {"j_blueprint", "j_brainstorm"})
                    and _count_strong_xmult(state.jokers, prim_hand, state=state) == 0
                    and (int(state.money) + int(vj.sell_cost) - int(it.cost)) < 20
                ):
                    continue
                if (
                    cand.key == "j_invisible"
                    and not vj.debuff
                    and (
                        vj_is_live_premier_xm
                        or (JOKER_FUTURE_ROLES.get(vj.key, (6.0, "util"))[1] in ("xmult", "copier") and _is_active_xmult_joker(vj, state))
                    )
                ):
                    continue
                if (
                    cand.key == "j_credit_card"
                    and not vj.debuff
                    and (
                        vj_is_live_premier_xm
                        or vj.edition in ("polychrome", "holo", "foil")
                        or (state.ante >= 7 and not vj_is_pure_zero_econ)
                        or vj.key == "j_photograph"
                        or JOKER_FUTURE_ROLES.get(vj.key, (6.0, "util"))[1] in ("xmult", "copier", "retrigger")
                    )
                ):
                    continue
                if (
                    vj_is_scoring_legendary
                    and not vj.debuff
                    and not (state.ante == 8 and is_pre_boss_ops)
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                ):
                    continue
                if (
                    state.ante == 8
                    and is_pre_boss_ops
                    and not vj.debuff
                    and vj_is_live_premier_xm
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                    and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier")
                    and cand.edition != "polychrome"
                ):
                    p_a8_c, m_a8_c, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=8, is_ante8_final=True)
                    sw_a8_st = _clone_state_with_mods(
                        state, [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)), vouchers=state.vouchers,
                    )
                    p_a8_a, m_a8_a, _ = _eval_blind_survival(sw_a8_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=8, is_ante8_final=True)
                    if not (p_a8_a >= p_a8_c + 0.06 and m_a8_a >= m_a8_c * 1.12):
                        continue
                if (
                    cand.key == "j_luchador"
                    and not vj.debuff
                    and vj_is_live_premier_xm
                    and any(
                        sv_l is not vj
                        and not sv_l.debuff
                        and int(sv_l.rarity or 1) < 4
                        and JOKER_FUTURE_ROLES.get(sv_l.key, (6.0, "util"))[1] not in ("xmult", "copier")
                        and sv_l.edition != "polychrome"
                        and avail_base + int(sv_l.sell_cost) >= int(it.cost)
                        for sv_l in all_sellables
                    )
                ):
                    continue
                if (
                    not (state.ante == 8 and is_pre_boss_ops)
                    and not vj.debuff
                    and vj_is_live_premier_xm
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                ):
                    cur_mult_j_ops = sum(
                        1 for j_m in state.jokers
                        if not j_m.debuff and not j_m.hidden and (j_m.key in _MULT_KEYS or j_m.edition == "holo")
                    )
                    cand_is_xm_or_cop_ops = JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] in ("xmult", "copier")
                    _non_core_alts = [
                        sv_alt for sv_alt in all_sellables
                        if sv_alt is not vj
                        and not sv_alt.debuff
                        and int(sv_alt.rarity or 1) < 4
                        and sv_alt.key not in ("j_burglar", "j_mr_bones")
                        and (
                            JOKER_FUTURE_ROLES.get(sv_alt.key, (6.0, "util"))[1] not in ("xmult", "copier")
                            or not _is_xmult_archetype_compatible(sv_alt.key, prim_hand, state=state)
                        )
                        and not (
                            cand_is_xm_or_cop_ops
                            and cur_mult_j_ops <= 1
                            and (sv_alt.key in _MULT_KEYS or sv_alt.edition == "holo")
                        )
                        and not (
                            (sv_alt.key == "j_photograph" and bool(owned_live_keys_ops & {"j_hanging_chad", "j_sock_and_buskin", "j_blueprint", "j_brainstorm"}))
                            or (sv_alt.key == "j_hanging_chad" and bool(owned_live_keys_ops & {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"}))
                            or (sv_alt.key == "j_sock_and_buskin" and bool(owned_live_keys_ops & {"j_photograph", "j_triboulet", "j_bloodstone", "j_ancient"}))
                            or (sv_alt.key == "j_oops" and bool(owned_live_keys_ops & {"j_bloodstone", "j_lucky_cat"}))
                        )
                    ]
                    cand_is_flat_or_weak_xm = (
                        (not cand_is_xm_or_cop_ops and cand.edition != "polychrome")
                        or cand.key in _WEAK_SOLO_XMULT_KEYS
                    )
                    vj_is_upgradeable_xm = (
                        cand_is_xm_or_cop_ops
                        and cand.key not in _WEAK_SOLO_XMULT_KEYS
                        and (
                            (vj.key == "j_ancient" and (not _is_ancient_deck_supported(state) or prim_hand != "Flush" or (state.hands["Flush"].level if "Flush" in state.hands else 1) < 4))
                            or (
                                vj.key == "j_baron"
                                and sum(1 for c_kb in state.full_deck if not c_kb.debuff and not c_kb.is_stone and c_kb.rank_id == 13) < 6
                                and not state.has_joker("j_mime")
                            )
                            or vj.key in ("j_seeing_double", "j_throwback", "j_flower_pot")
                            or (vj.key in ("j_order", "j_trio", "j_family") and not _is_xmult_archetype_compatible(vj.key, prim_hand, state=state))
                            or (vj.key == "j_ramen" and vj_xm_now < 1.45)
                            or (vj.key == "j_acrobat" and state.has_joker("j_burglar"))
                        )
                    )
                    if not vj_is_upgradeable_xm:
                        if cand_is_flat_or_weak_xm:
                            allow_plant_pc_bailout = False
                            if (
                                is_pre_boss_ops
                                and boss_k_ops == "bl_plant"
                                and not state.has_joker("j_chicot")
                                and (vj_is_photochad or vj.key in ("j_photograph", "j_triboulet", "j_baron"))
                            ):
                                aff_alts_pl = [sv_a for sv_a in _non_core_alts if avail_base + int(sv_a.sell_cost) >= int(it.cost)]
                                if not aff_alts_pl:
                                    p_pc_cur = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                                    allow_plant_pc_bailout = p_pc_cur < 0.45
                            elif (
                                is_pre_boss_ops
                                and boss_k_ops in ("bl_needle", "bl_eye")
                                and not state.has_joker("j_chicot")
                                and vj.key == "j_card_sharp"
                            ):
                                can_rr_ndl = (
                                    (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon"))
                                    and (not state.boss_rerolled or state.has_voucher("v_retcon"))
                                    and (avail_base + int(vj.sell_cost) - int(it.cost)) >= 10
                                )
                                if not can_rr_ndl:
                                    p_ndl_cs, m_ndl_cs, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)
                                    if p_ndl_cs < 0.55:
                                        sw_ndl_cs = _clone_state_with_mods(
                                            state, [cand if jx is vj else jx for jx in state.jokers],
                                            money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)), vouchers=state.vouchers,
                                        )
                                        p_ndl_aft, m_ndl_aft, _ = _eval_blind_survival(sw_ndl_cs, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)
                                        allow_plant_pc_bailout = (p_ndl_aft >= p_ndl_cs + 0.08) or (p_ndl_cs < 0.20 and m_ndl_aft >= m_ndl_cs * 1.18)
                            elif not _non_core_alts and state.ante >= 6:
                                tgt_xm_f = raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1]
                                bb_xm_f = boss_b_ops if is_pre_boss_ops else None
                                p_xm_f_cur = _eval_blind_survival(state, tgt_xm_f, prim_hand, boss_blind=bb_xm_f, n_samples=4)[0]
                                if p_xm_f_cur < 0.65:
                                    sw_xm_f = _clone_state_with_mods(
                                        state, [cand if jx is vj else jx for jx in state.jokers],
                                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)), vouchers=state.vouchers,
                                    )
                                    p_xm_f_aft = _eval_blind_survival(sw_xm_f, tgt_xm_f, prim_hand, boss_blind=bb_xm_f, n_samples=4)[0]
                                    allow_plant_pc_bailout = p_xm_f_aft >= p_xm_f_cur + 0.08
                            if not allow_plant_pc_bailout:
                                continue
                        elif _non_core_alts and any(avail_base + int(sv_alt.sell_cost) >= int(it.cost) for sv_alt in _non_core_alts):
                            continue
                if (
                    state.ante >= 3
                    and not vj.debuff
                    and _prim_bm_ops <= 6.0
                    and (vj.key in _MULT_KEYS or vj.edition == "holo")
                    and cand.key not in _MULT_KEYS
                    and cand.edition not in ("holo", "polychrome")
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                ):
                    rem_mult_j_ops = sum(
                        1 for jm_rem in state.jokers
                        if jm_rem is not vj and not jm_rem.debuff and not jm_rem.hidden and (jm_rem.key in _MULT_KEYS or jm_rem.edition == "holo")
                    )
                    if rem_mult_j_ops == 0:
                        tgt_nm_chk = raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1]
                        bb_nm_chk = boss_b_ops if is_pre_boss_ops else None
                        p_nm_cur = _eval_blind_survival(state, tgt_nm_chk, prim_hand, boss_blind=bb_nm_chk, n_samples=4)[0]
                        sw_nm_st = _clone_state_with_mods(
                            state,
                            [cand if jx is vj else jx for jx in state.jokers],
                            money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                            vouchers=state.vouchers,
                        )
                        p_nm_aft = _eval_blind_survival(sw_nm_st, tgt_nm_chk, prim_hand, boss_blind=bb_nm_chk, n_samples=4)[0]
                        if p_nm_aft < 0.88 and p_nm_aft < p_nm_cur - 0.08:
                            continue
                        if not is_pre_boss_ops and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier"):
                            p_nmb_cur, m_nmb_cur, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                            p_nmb_aft, m_nmb_aft, _ = _eval_blind_survival(sw_nm_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                            if p_nmb_aft < 0.85 and (p_nmb_aft < p_nmb_cur - 0.06 or m_nmb_aft < m_nmb_cur * 0.88):
                                continue
                _vj_ab_sc = vj.ability if isinstance(vj.ability, dict) else {}
                _vj_ex_sc = _vj_ab_sc.get("extra") if isinstance(_vj_ab_sc.get("extra"), dict) else {}
                _vj_mult_sc = float(_vj_ab_sc.get("mult", 0.0) or 0.0)
                _vj_chips_sc = float(_vj_ex_sc.get("chips", _vj_ab_sc.get("chips", 0.0)) or 0.0)
                _prim_played_sc = int(state.hands[prim_hand].played) if prim_hand in state.hands else 0
                _max_played_sc = max((int(h.played) for h in state.hands.values()), default=0)
                _ox_hand_sc = str((state.targets or {}).get("most_played_poker_hand") or "") or (
                    max(state.hands.items(), key=lambda kv: kv[1].played)[0] if state.hands else ""
                )
                _ox_zeroes_cash_sc = (
                    is_pre_boss_ops
                    and boss_k_ops == "bl_ox"
                    and not state.has_joker("j_chicot")
                    and _ox_hand_sc == prim_hand
                )
                vj_is_scaled_core = (
                    not vj.debuff
                    and (
                        (vj.key == "j_supernova" and (_prim_played_sc >= 8 or _max_played_sc >= 10 or (state.has_joker("j_burglar") and _prim_played_sc >= 5)))
                        or (vj.key in ("j_trousers", "j_green_joker", "j_ride_the_bus", "j_red_card") and _vj_mult_sc >= 14.0)
                        or (vj.key in ("j_square", "j_wee", "j_runner") and _vj_chips_sc >= 80.0)
                        or (vj.key in ("j_bull", "j_bootstraps") and int(state.money) >= 18 and not _ox_zeroes_cash_sc)
                        or vj.key == "j_stuntman"
                    )
                )
                if (
                    vj.key == "j_photograph"
                    and not vj.debuff
                    and boss_k_ops not in ("bl_plant", "bl_mark")
                    and not state.has_joker("j_ride_the_bus")
                    and _count_strong_xmult(state.jokers, prim_hand, state=state) == 0
                    and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier")
                    and cand.edition != "polychrome"
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot", "j_hanging_chad", "j_sock_and_buskin")
                ):
                    has_flat_alt_ph = any(
                        sv_ph is not vj
                        and not sv_ph.debuff
                        and sv_ph.key != "j_photograph"
                        and int(sv_ph.rarity or 1) < 4
                        and JOKER_FUTURE_ROLES.get(sv_ph.key, (6.0, "util"))[1] not in ("xmult", "copier")
                        and avail_base + int(sv_ph.sell_cost) >= int(it.cost)
                        for sv_ph in all_sellables
                    )
                    if has_flat_alt_ph and _count_pillars(state.jokers, prim_hand, ante=state.ante, state=state)["mult"] >= 2:
                        continue
                if (
                    vj_is_scaled_core
                    and not (state.ante == 8 and is_pre_boss_ops)
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                ):
                    _flat_trash_pool = {
                        "j_raised_fist", "j_juggler", "j_joker", "j_sly", "j_wily", "j_clever",
                        "j_devious", "j_crafty", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
                        "j_scary_face", "j_smiley", "j_odd_todd", "j_even_steven", "j_walkie_talkie",
                        "j_misprint", "j_abstract", "j_lusty_joker", "j_wrathful_joker", "j_greedy_joker", "j_gluttenous_joker",
                    }
                    if not _splash_enables_xm_ops:
                        _flat_trash_pool.add("j_splash")
                    if cand.key in _flat_trash_pool and cand.edition != "polychrome":
                        continue
                    if (
                        state.ante >= 6
                        and (
                            (vj.key == "j_supernova" and _prim_played_sc >= 18)
                            or (vj.key in ("j_trousers", "j_green_joker", "j_ride_the_bus", "j_red_card") and _vj_mult_sc >= 18.0)
                            or (vj.key == "j_bootstraps" and int(state.money) >= 25 and not _ox_zeroes_cash_sc)
                        )
                        and cand.edition != "polychrome"
                        and cand.key in ("j_fibonacci", "j_shoot_the_moon", "j_swashbuckler", "j_fortune_teller", "j_half", "j_erosion")
                    ):
                        _, m_van_sn_cur, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=None, n_samples=4)
                        sw_van_sn = _clone_state_with_mods(
                            state, [cand if jx is vj else jx for jx in state.jokers],
                            money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)), vouchers=state.vouchers,
                        )
                        _, m_van_sn_aft, _ = _eval_blind_survival(sw_van_sn, raw_boss_t_ops, prim_hand, boss_blind=None, n_samples=4)
                        if m_van_sn_aft < m_van_sn_cur * 0.94:
                            continue
                    is_antisynergy_swap = (
                        (vj.key == "j_ride_the_bus" and cand.key in ("j_photograph", "j_triboulet", "j_sock_and_buskin", "j_pareidolia"))
                        or (vj.key == "j_square" and cand.key == "j_half")
                        or (vj.key == "j_green_joker" and cand.key == "j_yorick")
                    )
                    _expiring_food_alt_sc = {"j_ice_cream", "j_popcorn", "j_gros_michel", "j_turtle_bean", "j_selzer"}
                    has_trash_alt_sc = (not is_antisynergy_swap) and any(
                        sv_t is not vj
                        and not sv_t.debuff
                        and sv_t.key in (_flat_trash_pool | _expiring_food_alt_sc)
                        and sv_t.edition != "polychrome"
                        and avail_base + int(sv_t.sell_cost) >= int(it.cost)
                        for sv_t in all_sellables
                    )
                    if has_trash_alt_sc:
                        continue
                if (
                    cand.edition not in ("polychrome", "negative")
                    and (
                        (cand.key == "j_blackboard" and state.has_joker("j_burglar") and vj.key != "j_burglar")
                        or (cand.key == "j_burglar" and state.has_joker("j_blackboard") and vj.key != "j_blackboard")
                    )
                    and sum(1 for c_rb in state.full_deck if not c_rb.is_stone and not c_rb.is_wild and c_rb.suit in ("Hearts", "Diamonds")) > max(10, len(state.full_deck) // 4)
                ):
                    continue
                if (
                    state.ante >= 5
                    and cand.key == "j_certificate"
                    and cand.edition != "polychrome"
                    and not vj.debuff
                    and (
                        (state.ante >= 6 and not vj_is_pure_zero_econ and not (state.ante == 6 and state.has_joker("j_hologram") and vj.key in ("j_8_ball", "j_seance", "j_ring_master", "j_matador", "j_splash")))
                        or JOKER_FUTURE_ROLES.get(vj.key, (6.0, "util"))[1] in ("xmult", "copier")
                        or vj.edition == "polychrome"
                    )
                ):
                    continue
                if (
                    state.ante >= 4
                    and cand.edition != "polychrome"
                    and not vj.debuff
                    and vj.key in ("j_blue_joker", "j_square", "j_stuntman", "j_banner", "j_supernova", "j_green_joker", "j_trousers", "j_ride_the_bus")
                    and (
                        (cand.key == "j_sock_and_buskin" and not bool(owned_live_keys_ops & {"j_photograph", "j_triboulet", "j_smiley", "j_scary_face", "j_business"}))
                        or (cand.key == "j_hack" and not bool(owned_live_keys_ops & {"j_wee", "j_fibonacci", "j_hiker", "j_lucky_cat", "j_bloodstone", "j_idol"}))
                    )
                ):
                    continue
                if (
                    (
                        state.ante <= 5
                        or (
                            state.ante <= 7
                            and (
                                _has_glass_or_just_ops
                                or bool(owned_live_keys_ops & {"j_odd_todd", "j_fibonacci", "j_scholar"})
                            )
                            and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[0] <= 14.0
                        )
                    )
                    and not vj.debuff
                    and vj.key == "j_hanging_chad"
                    and cand.edition != "polychrome"
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                    and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier", "econ")
                    and cand.key not in ("j_green_joker", "j_ride_the_bus", "j_trousers", "j_supernova", "j_bull", "j_bootstraps", "j_wee", "j_square", "j_stuntman")
                    and (
                        _has_glass_or_just_ops
                        or bool(owned_live_keys_ops & {"j_odd_todd", "j_fibonacci", "j_scholar"})
                        or any(
                            sv_c is not vj and not sv_c.debuff and sv_c.key not in ("j_burglar", "j_mr_bones")
                            and JOKER_FUTURE_ROLES.get(sv_c.key, (6.0, "util"))[1] not in ("xmult", "copier")
                            for sv_c in all_sellables
                        )
                    )
                ):
                    continue
                if (
                    cand.key == "j_burnt"
                    and cand.edition != "polychrome"
                    and not vj.debuff
                    and vj.key not in _pure_zero_econ
                ):
                    if state.ante >= 8 or state.has_joker("j_burglar") or (state.ante == 7 and (state.has_joker("j_banner") or state.has_joker("j_green_joker"))):
                        continue
                    if state.ante >= 6 and vj.key not in ("j_8_ball", "j_seance", "j_ring_master", "j_matador", "j_splash", "j_loyalty_card"):
                        if vj_is_scaled_core:
                            continue
                        p_brn_boss = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                        if p_brn_boss < 0.90:
                            continue
                if (
                    not is_pre_boss_ops
                    and state.ante <= 8
                    and (cand.key in ("j_ice_cream", "j_popcorn", "j_turtle_bean") or (cand.key == "j_gros_michel" and state.ante >= 4))
                    and cand.edition != "polychrome"
                    and not vj.debuff
                    and (
                        vj_is_live_premier_xm
                        or vj_is_scaled_core
                        or (state.ante >= 6 and vj.edition in ("foil", "holo") and vj.key not in _pure_zero_econ)
                        or vj.key in ("j_burnt", "j_constellation", "j_hologram", "j_wee", "j_green_joker", "j_ride_the_bus", "j_square", "j_dusk", "j_steel_joker", "j_supernova", "j_trousers", "j_bootstraps", "j_bull")
                    )
                ):
                    p_food_next = _eval_blind_survival(
                        state, _next_blind_target(state)[1], prim_hand, boss_blind=None, n_samples=2
                    )[0]
                    if p_food_next >= (0.72 if state.ante >= 6 else 0.85):
                        continue
                if (
                    is_pre_boss_ops
                    and 6 <= state.ante <= 7
                    and cand.key in ("j_ice_cream", "j_popcorn")
                    and cand.edition != "polychrome"
                    and not vj.debuff
                    and vj_is_scaled_core
                ):
                    p_food_b = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                    if p_food_b >= 0.72:
                        continue
                if (
                    not is_pre_boss_ops
                    and cand.key == "j_luchador"
                    and cand.edition != "polychrome"
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                    and vj.key not in ("j_8_ball", "j_seance", "j_ring_master", "j_matador", "j_splash", "j_loyalty_card")
                ):
                    nslot_lu_ops = _next_blind_target(state)[0]
                    p_lu_boss_ops = _eval_blind_survival(
                        state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4, is_ante8_final=(state.ante == 8)
                    )[0]
                    if p_lu_boss_ops >= (0.55 if nslot_lu_ops == "Small" else 0.78):
                        continue
                if (
                    state.ante >= 6
                    and not vj.debuff
                    and not vj_is_pure_zero_econ
                    and not state.has_joker("j_campfire")
                    and cand.edition not in ("polychrome", "negative")
                    and cand.key in _pure_zero_econ
                ):
                    continue
                _s_tier_keep_econ = {"j_mail", "j_rocket", "j_golden", "j_cloud_9", "j_to_the_moon", "j_trading", "j_reserved_parking", "j_chaos"}
                _core_keep_cand = {
                    "j_supernova", "j_green_joker", "j_ride_the_bus", "j_trousers", "j_square", "j_wee",
                    "j_stuntman", "j_bull", "j_bootstraps", "j_hanging_chad", "j_burglar", "j_mr_bones", "j_luchador", "j_chicot",
                }
                cand_is_feederless_vamp_ops = (
                    cand.key == "j_vampire"
                    and (_joker_raw_xmult(cand) or 1.0) <= 1.05
                    and not has_vamp_feeder_ops
                )
                if (
                    state.stake >= 3
                    and (state.ante <= 4 or (state.ante == 5 and not is_pre_boss_ops and int(state.money) < 42))
                    and not vj.debuff
                    and vj.key in _s_tier_keep_econ
                    and not (vj.key in ("j_mail", "j_trading") and state.has_joker("j_burglar"))
                    and cand.edition != "polychrome"
                    and cand.key not in _core_keep_cand
                    and not cand_is_syn_retrig_ops
                    and (
                        JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier", "econ")
                        or cand_is_feederless_vamp_ops
                    )
                ):
                    has_flat_non_ec_alt = any(
                        sv_e is not vj
                        and not sv_e.debuff
                        and sv_e.key not in _s_tier_keep_econ
                        and sv_e.key not in _core_keep_cand
                        and int(sv_e.rarity or 1) < 4
                        and JOKER_FUTURE_ROLES.get(sv_e.key, (6.0, "util"))[1] not in ("xmult", "copier")
                        and avail_base + int(sv_e.sell_cost) >= int(it.cost)
                        for sv_e in all_sellables
                    )
                    if has_flat_non_ec_alt:
                        continue
                    p_ec_cur = _eval_blind_survival(
                        state, raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1],
                        prim_hand, boss_blind=(boss_b_ops if is_pre_boss_ops else None), n_samples=2,
                    )[0]
                    if p_ec_cur >= 0.80:
                        continue
                if (
                    state.ante >= 3
                    and cand.key in (_pure_zero_econ | {"j_egg", "j_gift"})
                    and cand.edition not in ("holo", "polychrome", "negative")
                    and not vj.debuff
                    and not (vj.edition is None and vj.key in (_pure_zero_econ | {"j_8_ball", "j_seance", "j_ring_master", "j_matador", "j_loyalty_card", "j_credit_card"}))
                    and not (cand.key not in ("j_egg", "j_gift") and state.ante == 3 and not is_pre_boss_ops and vj.key == "j_splash" and not _splash_enables_xm_ops)
                ):
                    if is_pre_boss_ops and state.ante >= 4 and vj.edition in ("holo", "foil", "polychrome"):
                        continue
                    tgt_ec_sw = raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1]
                    bb_ec_sw = boss_b_ops if is_pre_boss_ops else None
                    p_egg_next = _eval_blind_survival(
                        state, tgt_ec_sw, prim_hand, boss_blind=bb_ec_sw, n_samples=4
                    )[0]
                    if p_egg_next < 0.85:
                        continue
                    sw_ec_chk = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    p_egg_aft = _eval_blind_survival(
                        sw_ec_chk, tgt_ec_sw, prim_hand, boss_blind=bb_ec_sw, n_samples=4
                    )[0]
                    if p_egg_aft < 0.80:
                        continue
                if (
                    is_pre_boss_ops
                    and boss_k_ops == "bl_plant"
                    and not state.has_joker("j_chicot")
                    and cand.key in ("j_shoot_the_moon", "j_baron", "j_photograph", "j_smiley", "j_scary_face", "j_sock_and_buskin")
                    and not vj.debuff
                    and not (state.has_voucher("v_directors_cut") and (int(state.money) - int(state.bankrupt_at)) >= 22)
                ):
                    p_pl_cur = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                    sw_pl_st = _clone_state_with_mods(
                        state,
                        [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)),
                        vouchers=state.vouchers,
                    )
                    p_pl_aft = _eval_blind_survival(sw_pl_st, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                    if p_pl_aft < p_pl_cur - 0.04 and p_pl_aft < 0.90:
                        continue
                if (
                    state.ante < 8
                    and boss_k_ops == "bl_eye"
                    and vj.key == "j_card_sharp"
                    and not vj.debuff
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                    and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier")
                ):
                    has_non_xm_alt = any(
                        sv_e is not vj
                        and not sv_e.debuff
                        and JOKER_FUTURE_ROLES.get(sv_e.key, (6.0, "util"))[1] not in ("xmult", "copier")
                        for sv_e in all_sellables
                    )
                    p_eye_cs = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                    if p_eye_cs >= (0.55 if has_non_xm_alt else 0.88):
                        continue
                if (
                    state.ante < 8
                    and boss_k_ops == "bl_eye"
                    and not state.has_joker("j_chicot")
                    and vj.key == "j_half"
                    and not vj.debuff
                    and prim_hand == "High Card"
                    and (state.hands["Pair"].level if "Pair" in state.hands else 1) <= 4
                    and cand.key not in ("j_mr_bones", "j_luchador", "j_chicot")
                    and cand.edition != "polychrome"
                    and JOKER_FUTURE_ROLES.get(cand.key, (6.0, "util"))[1] not in ("xmult", "copier")
                ):
                    p_eye_hj, m_eye_hj, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                    sw_eye_hj = _clone_state_with_mods(
                        state, [cand if jx is vj else jx for jx in state.jokers],
                        money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)), vouchers=state.vouchers,
                    )
                    p_eye_hj_a, m_eye_hj_a, _ = _eval_blind_survival(sw_eye_hj, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                    if p_eye_hj_a <= p_eye_hj + 0.03 and m_eye_hj_a <= m_eye_hj * 1.05:
                        continue
                if (
                    is_pre_boss_ops
                    and state.ante >= 5
                    and vj.key == "j_half"
                    and not vj.debuff
                    and cand.key == "j_supernova"
                    and cand.edition != "polychrome"
                    and _prim_played_sc < 18
                ):
                    p_hj_sn, m_hj_sn, _ = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                    if p_hj_sn < 0.92:
                        sw_hj_sn = _clone_state_with_mods(
                            state, [cand if jx is vj else jx for jx in state.jokers],
                            money=max(0, int(state.money) + int(vj.sell_cost) - int(it.cost)), vouchers=state.vouchers,
                        )
                        p_hj_sn_a, m_hj_sn_a, _ = _eval_blind_survival(sw_hj_sn, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                        if p_hj_sn_a <= p_hj_sn + 0.01 or m_hj_sn_a <= m_hj_sn:
                            continue
                dec = ShopDecision(
                    action="sell_joker", index=vj.index, reason=f"swap {vj.name} -> {it.name} (${it.cost})",
                    buy_after_sell_sort_id=it.sort_id, buy_after_sell_key=it.key,
                )
                ops.append(_ShelfOp(f"swap_{vj.index}_{tok}", "swap_joker", dec, it, tok, sold_joker_idx=vj.index, sold_joker_sort_id=vj.sort_id, cand_joker=cand))


def _build_consumable_and_pack_ops(
    state: GameState,
    prim_hand: str,
    raw_boss_t_ops: float,
    boss_b_ops: Optional[BlindInfo],
    is_pre_boss_ops: bool,
    ops: List[_ShelfOp],
) -> None:
    """Append shelf Planet, Tarot, Spectral, Campfire-cycle, and Playing-Card ops."""
    for it in state.shop_jokers:
        if it.set == "Joker":
            continue
        tok = f"j_{it.index}_{it.sort_id or it.key}"
        if it.set in ("Planet", "Tarot", "Spectral"):
            if it.can_buy_and_use:
                if it.key == "c_hermit":
                    ops.append(_ShelfOp(f"use_hermit_{tok}", "hermit", ShopDecision(action="buy_and_use", area="jokers", index=it.index, reason=f"use Hermit (${it.cost})"), it, tok))
                elif it.key == "c_temperance":
                    ops.append(_ShelfOp(f"use_temp_{tok}", "temp", ShopDecision(action="buy_and_use", area="jokers", index=it.index, reason=f"use Temperance (${it.cost})"), it, tok))
                elif it.key == "c_fool":
                    ops.append(_ShelfOp(f"use_fool_{tok}", "fool", ShopDecision(action="buy_and_use", area="jokers", index=it.index, reason=f"use The Fool (${it.cost})"), it, tok))
                elif it.set == "Planet" and it.key in PLANET_HAND_MAP:
                    th = PLANET_HAND_MAP[it.key]
                    held_carry_backup = (
                        th in ("Pair", "High Card")
                        and state.hands.get(th) is not None
                        and state.hands[th].level <= 2
                        and (state.has_joker("j_shoot_the_moon") or state.has_joker("j_baron") or state.has_joker("j_mime"))
                    )
                    leveled_alt_hand = (
                        th in ("Pair", "High Card", "Two Pair")
                        and state.hands.get(th) is not None
                        and (state.hands[th].level >= 3 or state.hands[th].played >= 8)
                    )
                    eye_backup_planet = (
                        is_pre_boss_ops
                        and boss_b_ops is not None
                        and boss_b_ops.key == "bl_eye"
                        and not state.has_joker("j_chicot")
                        and th in ("High Card", "Pair", "Two Pair", "Three of a Kind", "Full House", "Flush", "Straight")
                    )
                    if th == prim_hand or state.has_joker("j_constellation") or held_carry_backup or leveled_alt_hand or eye_backup_planet:
                        ops.append(_ShelfOp(f"use_pl_{tok}", "planet", ShopDecision(action="buy_and_use", area="jokers", index=it.index, reason=f"use {it.name} (${it.cost})"), it, tok, planet_hand=th))
                elif it.key == "c_wheel_of_fortune" and any(j.edition is None for j in state.jokers):
                    ops.append(_ShelfOp(f"use_wheel_{tok}", "wheel", ShopDecision(action="buy_and_use", area="jokers", index=it.index, reason=f"use Wheel (${it.cost})"), it, tok))
                elif it.key in ("c_immolate", "c_black_hole", "c_judgement", "c_emperor", "c_high_priestess"):
                    if it.key == "c_judgement" and state.has_joker("j_stencil") and len(state.jokers) >= 2:
                        continue
                    ops.append(_ShelfOp(f"use_sp_{tok}", "spectral", ShopDecision(action="buy_and_use", area="jokers", index=it.index, reason=f"use {it.name} (${it.cost})"), it, tok, planet_hand=prim_hand))
            if len(state.consumables) < state.consumable_slots:
                if it.set == "Tarot" and it.key in _HOLDABLE_TAROTS:
                    ops.append(_ShelfOp(f"hold_{tok}", "hold_tarot", ShopDecision(action="buy_joker", area="jokers", index=it.index, reason=f"hold {it.name} (${it.cost})"), it, tok))
                elif it.set == "Spectral" and it.key in ("c_cryptid", "c_trance", "c_deja_vu", "c_immolate"):
                    ops.append(_ShelfOp(f"hold_sp_{tok}", "hold_cons", ShopDecision(action="buy_joker", area="jokers", index=it.index, reason=f"hold {it.name} (${it.cost})"), it, tok))
                elif (
                    it.set == "Planet"
                    and PLANET_HAND_MAP.get(it.key) == prim_hand
                    and (state.has_voucher("v_observatory") or state.has_joker("j_perkeo"))
                ):
                    ops.append(_ShelfOp(f"hold_pl_{tok}", "hold_cons", ShopDecision(action="buy_joker", area="jokers", index=it.index, reason=f"hold {it.name} (${it.cost})"), it, tok))
                if (
                    state.has_joker("j_campfire")
                    and it.key not in ("c_justice", "c_chariot", "c_death", "c_hermit", "c_temperance")
                    and not (it.key in ("c_emperor", "c_high_priestess") and it.can_buy_and_use)
                    and not (state.has_voucher("v_observatory") and it.set == "Planet" and PLANET_HAND_MAP.get(it.key) == prim_hand)
                    and not (state.ante < 8 and it.set == "Planet" and PLANET_HAND_MAP.get(it.key) == prim_hand)
                ):
                    cf_pre_boss_overkill = False
                    if state.ante < 8:
                        p_cf_ok, _, q25_cf_ok = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)
                        post_cf_m = int(state.money) - int(it.cost) + 1
                        cf_next_tgt = raw_boss_t_ops if is_pre_boss_ops else _next_blind_target(state)[1]
                        if is_pre_boss_ops:
                            p_cf_next, q25_cf_next = p_cf_ok, q25_cf_ok
                        else:
                            p_cf_next, _, q25_cf_next = _eval_blind_survival(state, cf_next_tgt, prim_hand, boss_blind=None, n_samples=4)
                        if state.ante <= 4:
                            cf_pre_boss_overkill = (
                                (post_cf_m < 28 and p_cf_ok >= 0.92 and q25_cf_ok >= raw_boss_t_ops * 1.20)
                                or (post_cf_m < 25 and (p_cf_ok >= 0.78 or (not is_pre_boss_ops and p_cf_next >= 0.85 and q25_cf_next >= cf_next_tgt * 1.12)))
                            )
                        else:
                            has_cash_sc_cf = state.has_joker("j_bull") or state.has_joker("j_bootstraps")
                            cf_pre_boss_overkill = (
                                (
                                    not is_pre_boss_ops
                                    and post_cf_m < (48 if has_cash_sc_cf else 25)
                                    and p_cf_next >= (0.85 if has_cash_sc_cf else 0.88)
                                    and q25_cf_next >= cf_next_tgt * 1.15
                                )
                                or (is_pre_boss_ops and post_cf_m < 25 and p_cf_ok >= 0.90 and q25_cf_ok >= raw_boss_t_ops * 1.15)
                                or (is_pre_boss_ops and post_cf_m < 32 and p_cf_ok >= 0.96 and q25_cf_ok >= raw_boss_t_ops * 1.30)
                            )
                    if not cf_pre_boss_overkill:
                        ops.append(
                            _ShelfOp(
                                f"cf_cyc_{tok}",
                                "campfire_cycle",
                                ShopDecision(action="buy_joker", area="jokers", index=it.index, reason=f"buy {it.name} (${it.cost}) to cycle for Campfire"),
                                it,
                                tok,
                            )
                        )
        elif it.set in ("Default", "Enhanced") and it.card is not None:
            pc = it.card
            if state.has_joker("j_hologram") or pc.seal in ("Blue", "Red", "Purple") or pc.is_steel or pc.is_glass or pc.edition == "polychrome":
                ops.append(_ShelfOp(f"card_{tok}", "playing_card", ShopDecision(action="buy_joker", area="jokers", index=it.index, reason=f"buy card {it.name} (${it.cost})"), it, tok))


def _build_voucher_ops(
    state: GameState,
    prim_hand: str,
    boss_k_ops: str,
    raw_boss_t_ops: float,
    boss_b_ops: Optional[BlindInfo],
    avail_base: int,
    is_pre_boss_ops: bool,
    pb_cache: Dict[str, Optional[float]],
    ops: List[_ShelfOp],
) -> None:
    """Append legal voucher purchase ops with survival-aware cash floors."""
    strong_xm_v_ops = _count_strong_xmult(state.jokers, prim_hand, state=state)
    tel_win_v_ops = _telescope_target_hand(state)
    for v in state.shop_vouchers:
        if v.key in state.vouchers:
            continue
        if avail_base < int(v.cost):
            continue
        real_post_v_cash = int(state.money) - int(v.cost)
        is_survival_v = v.key in (
            "v_grabber", "v_nacho_tong", "v_paint_brush", "v_palette",
            "v_directors_cut", "v_retcon", "v_antimatter", "v_wasteful", "v_recyclomancy",
        )
        if real_post_v_cash < 0 and state.ante < 8:
            if not is_survival_v or (is_pre_boss_ops and v.key in ("v_directors_cut", "v_retcon") and (avail_base - int(v.cost)) < 10):
                continue
            if pb_cache["p_pre_boss_ops"] is None:
                pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
            if pb_cache["p_pre_boss_ops"] >= 0.72:
                continue
        has_cash_sc_v_ops = state.has_joker("j_bootstraps") or state.has_joker("j_bull")
        if v.key in ("v_seed_money", "v_money_tree"):
            if state.ante >= (5 if state.stake >= 3 else 7):
                continue
            if has_cash_sc_v_ops and (state.stake >= 3 or real_post_v_cash < 35):
                continue
            if state.stake >= 3 and real_post_v_cash < 25:
                continue
            if state.ante >= 5 and (
                (v.key == "v_seed_money" and real_post_v_cash < 25)
                or (v.key == "v_money_tree" and real_post_v_cash < 50)
            ):
                continue
        if state.stake >= 3 and v.key in ("v_overstock_norm", "v_overstock_plus"):
            if has_cash_sc_v_ops:
                continue
            if state.ante <= 3 and real_post_v_cash < 25:
                continue
            if state.ante >= 4 and (real_post_v_cash < 28 or (strong_xm_v_ops == 0 and real_post_v_cash < 36)):
                continue
        if state.ante == 1 and real_post_v_cash < (15 if state.stake >= 2 else 14):
            if state.stake >= 2:
                a1_min_post = 8 if state.stake >= 3 else 7
                a1_allow_keys = (
                    ("v_clearance_sale",)
                    if state.stake >= 3
                    else ("v_clearance_sale", "v_overstock_norm", "v_grabber", "v_reroll_surplus", "v_telescope", "v_seed_money")
                )
                if v.key in a1_allow_keys and real_post_v_cash >= a1_min_post:
                    if pb_cache["p_pre_boss_ops"] is None:
                        pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
                    if pb_cache["p_pre_boss_ops"] < (0.95 if state.stake >= 3 else 0.92):
                        continue
                else:
                    continue
            else:
                pwr_a1_v, _ = estimate_build_power(state)
                if pwr_a1_v < 1050.0:
                    continue
        elif (
            state.stake >= 3
            and state.ante <= 5
            and strong_xm_v_ops == 0
            and v.key in ("v_directors_cut", "v_retcon")
            and real_post_v_cash < (35 if state.ante <= 3 else 42)
        ):
            if is_pre_boss_ops and state.ante >= 3 and (avail_base - int(v.cost)) >= 10:
                if pb_cache["p_pre_boss_ops"] is None:
                    pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                if pb_cache["p_pre_boss_ops"] >= 0.30:
                    continue
            else:
                continue
        elif (
            state.stake >= 3
            and state.ante <= 7
            and v.key in ("v_grabber", "v_nacho_tong")
            and real_post_v_cash < 25
            and (
                boss_k_ops == "bl_tooth"
                or (state.ante >= 6 and not is_pre_boss_ops and strong_xm_v_ops <= 1)
            )
        ):
            continue
        elif (
            state.stake >= 3
            and (
                (state.ante <= 7 and v.key in ("v_directors_cut", "v_retcon"))
                or (state.ante == 6 and v.key == "v_retcon")
            )
            and real_post_v_cash < 25
        ):
            if not is_pre_boss_ops or boss_k_ops in ("bl_wheel", "bl_serpent"):
                continue
            p_dc_early = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=6)[0]
            pb_cache["p_pre_boss_ops"] = p_dc_early
            hard_counter_dc = boss_k_ops in ("bl_needle", "bl_plant", "bl_wall", "bl_flint", "bl_eye", "bl_mouth", "bl_arm", "bl_water")
            min_dc_post = 10 if (hard_counter_dc and p_dc_early < 0.45) else 14
            req_dc_p = 0.38 if (real_post_v_cash - 10) < 10 else 0.65
            if p_dc_early >= req_dc_p or (avail_base - int(v.cost)) < min_dc_post:
                continue
        elif (
            state.stake >= 3
            and state.ante <= 7
            and (state.has_joker("j_bootstraps") or state.has_joker("j_bull"))
            and v.key != "v_antimatter"
            and real_post_v_cash < 25
        ):
            if pb_cache["p_pre_boss_ops"] is None:
                pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
            if not (is_pre_boss_ops and v.key in ("v_grabber", "v_nacho_tong", "v_paint_brush", "v_palette") and pb_cache["p_pre_boss_ops"] < 0.65):
                continue
        if (
            v.key in ("v_grabber", "v_nacho_tong")
            and state.has_joker("j_burglar")
            and state.ante < 8
            and real_post_v_cash < 30
        ):
            continue
        _payback_meta_vouchers = {
            "v_clearance_sale", "v_liquidation", "v_overstock_norm", "v_overstock_plus",
            "v_reroll_surplus", "v_reroll_glut", "v_tarot_merchant", "v_tarot_tycoon",
            "v_planet_merchant", "v_planet_tycoon", "v_magic_trick", "v_illusion",
            "v_hone", "v_glow_up", "v_blank", "v_telescope",
        }
        if (
            state.stake >= 3
            and state.ante >= 6
            and v.key in _payback_meta_vouchers
            and (
                state.ante >= 7
                or is_pre_boss_ops
                or real_post_v_cash < 28
                or strong_xm_v_ops < 2
            )
        ):
            continue
        if (
            state.stake >= 2
            and 2 <= state.ante <= 7
            and (
                real_post_v_cash < (
                    (
                        45
                        if (state.ante >= 4 and strong_xm_v_ops == 0)
                        else (35 if (v.key in ("v_wasteful", "v_recyclomancy") and strong_xm_v_ops < 2 and not state.has_joker("j_yorick")) else 25)
                    )
                    if state.stake >= 3
                    else 15
                )
                or (state.ante == 7 and real_post_v_cash < 25 and strong_xm_v_ops <= 1)
            )
            and v.key in (
                "v_wasteful", "v_recyclomancy", "v_hone", "v_glow_up", "v_magic_trick", "v_illusion",
                "v_crystal_ball", "v_planet_merchant", "v_planet_tycoon", "v_tarot_merchant", "v_tarot_tycoon",
                "v_blank", "v_omen_globe",
            )
        ):
            if (
                v.key in ("v_wasteful", "v_recyclomancy")
                and is_pre_boss_ops
                and real_post_v_cash >= 4
                and (state.has_joker("j_yorick") or prim_hand in ("Flush", "Straight", "Four of a Kind"))
            ):
                if pb_cache["p_pre_boss_ops"] is None:
                    pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
                if pb_cache["p_pre_boss_ops"] >= 0.68:
                    continue
            else:
                continue
        elif 2 <= state.ante <= 7:
            if state.stake >= 3 and v.key != "v_antimatter":
                if state.ante >= 3 and strong_xm_v_ops == 0:
                    min_floor_v = 40 if state.ante >= 5 else 35
                elif state.ante >= 5 and strong_xm_v_ops == 1 and v.key in ("v_paint_brush", "v_palette", "v_nacho_tong", "v_wasteful", "v_recyclomancy"):
                    min_floor_v = 34
                else:
                    min_floor_v = 25
            elif state.stake >= 2 and 2 <= state.ante <= 4:
                if v.key == "v_antimatter":
                    min_floor_v = 5
                elif v.key in ("v_clearance_sale", "v_liquidation"):
                    min_floor_v = 14 if state.stake >= 3 else 10
                elif v.key in ("v_telescope", "v_paint_brush") and state.ante <= 3:
                    min_floor_v = 15 if (v.key == "v_telescope" and tel_win_v_ops == prim_hand) else 17
                else:
                    min_floor_v = 15 if state.stake >= 3 else 12
            else:
                min_floor_v = 12
            if real_post_v_cash < min_floor_v:
                if v.key in ("v_directors_cut", "v_retcon", "v_grabber", "v_nacho_tong", "v_paint_brush", "v_palette", "v_antimatter"):
                    if pb_cache["p_pre_boss_ops"] is None:
                        pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
                    is_dc_v = v.key in ("v_directors_cut", "v_retcon")
                    is_hand_v = v.key in ("v_grabber", "v_nacho_tong")
                    if is_dc_v and is_pre_boss_ops:
                        min_rescue_cash = 10
                    elif v.key == "v_antimatter" or (is_hand_v and is_pre_boss_ops and boss_k_ops != "bl_needle"):
                        min_rescue_cash = 0
                    elif is_hand_v:
                        min_rescue_cash = 6
                    else:
                        min_rescue_cash = 6
                    eff_post_rescue = (avail_base - int(v.cost)) if (is_dc_v and is_pre_boss_ops) else real_post_v_cash
                    rescue_thresh = (
                        (0.68 if is_pre_boss_ops else 0.52)
                        if state.stake >= 3
                        else (0.78 if state.ante >= 5 else 0.72)
                    )
                    if v.key in ("v_paint_brush", "v_palette") and state.ante <= 3 and not is_pre_boss_ops and (state.stake >= 3 or len(state.jokers) <= 2):
                        continue
                    if (
                        state.stake >= 3
                        and state.ante == 2
                        and not is_pre_boss_ops
                        and v.key in ("v_grabber", "v_nacho_tong")
                        and real_post_v_cash < 22
                    ):
                        continue
                    if (
                        state.stake >= 3
                        and state.ante >= 4
                        and not is_pre_boss_ops
                        and v.key != "v_antimatter"
                    ):
                        if is_dc_v or (strong_xm_v_ops == 0 and real_post_v_cash < 25) or (state.ante >= 5 and strong_xm_v_ops <= 1 and v.key in ("v_paint_brush", "v_palette", "v_nacho_tong")):
                            continue
                        p_sb_v = _eval_blind_survival(state, _next_blind_target(state)[1], prim_hand, boss_blind=None, n_samples=2)[0]
                        if p_sb_v >= 0.72:
                            continue
                    if is_dc_v and is_pre_boss_ops and boss_k_ops in ("bl_wheel", "bl_serpent"):
                        continue
                    if pb_cache["p_pre_boss_ops"] >= rescue_thresh or eff_post_rescue < min_rescue_cash:
                        continue
                else:
                    if pb_cache["p_pre_boss_ops"] is None:
                        pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
                    allow_early_tel = (
                        v.key == "v_telescope"
                        and tel_win_v_ops == prim_hand
                        and (
                            (state.stake < 3 and real_post_v_cash >= 12 and pb_cache["p_pre_boss_ops"] < 0.88)
                            or (state.stake >= 3 and state.ante <= 3 and real_post_v_cash >= 18 and pb_cache["p_pre_boss_ops"] < 0.82)
                        )
                    )
                    if not allow_early_tel:
                        continue
        if is_pre_boss_ops and v.key in ("v_directors_cut", "v_retcon") and (avail_base - int(v.cost)) < 10:
            continue
        if state.ante == 8 and v.key == "v_telescope" and real_post_v_cash < 45:
            continue
        if (
            state.ante == 8
            and (
                (real_post_v_cash < 15 and v.key not in ("v_grabber", "v_nacho_tong", "v_antimatter", "v_paint_brush", "v_palette", "v_observatory", "v_directors_cut", "v_retcon"))
                or (real_post_v_cash < 10 and v.key in ("v_paint_brush", "v_palette"))
            )
        ):
            p_a8_v = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2, is_ante8_final=True)[0]
            if p_a8_v < (0.70 if v.key in ("v_paint_brush", "v_palette") else 0.85):
                continue
        if (
            2 <= state.ante <= 7
            and v.key in ("v_directors_cut", "v_retcon")
            and not is_pre_boss_ops
        ):
            p_next_v = _eval_blind_survival(state, _next_blind_target(state)[1], prim_hand, boss_blind=None, n_samples=2)[0]
            if p_next_v < 0.88:
                continue
            if state.stake >= 2 and real_post_v_cash < 12:
                if pb_cache["p_pre_boss_ops"] is None:
                    pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
                if pb_cache["p_pre_boss_ops"] >= 0.72:
                    continue
        if (
            4 <= state.ante <= 7
            and is_pre_boss_ops
            and v.key not in ("v_directors_cut", "v_retcon", "v_grabber", "v_nacho_tong", "v_antimatter", "v_hieroglyph")
        ):
            if pb_cache["p_pre_boss_ops"] is None:
                pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=2)[0]
            if pb_cache["p_pre_boss_ops"] < 0.72:
                continue
        if v.key in ("v_hieroglyph", "v_petroglyph"):
            if state.ante >= 8:
                continue
            _hiero_engines = {
                "j_hologram", "j_constellation", "j_lucky_cat", "j_vampire", "j_wee",
                "j_yorick", "j_caino", "j_runner", "j_castle", "j_trousers", "j_red_card",
                "j_flash", "j_green_joker", "j_ride_the_bus", "j_square", "j_hiker",
                "j_madness", "j_rocket", "j_perkeo", "j_dna", "j_burnt", "j_certificate",
            }
            has_hiero_engine = (
                any(not j.hidden and not j.debuff and j.key in _hiero_engines for j in state.jokers)
                or sum(1 for c in state.full_deck if c.seal in ("Blue", "Purple")) >= 2
            )
            can_dc_reroll_h = (
                (state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon"))
                and (not state.boss_rerolled or state.has_voucher("v_retcon"))
                and (avail_base - int(v.cost)) >= 10
            )
            if is_pre_boss_ops and state.ante <= 6 and not can_dc_reroll_h:
                if pb_cache["p_pre_boss_ops"] is None:
                    pb_cache["p_pre_boss_ops"] = _eval_blind_survival(state, raw_boss_t_ops, prim_hand, boss_blind=boss_b_ops, n_samples=4)[0]
                boss_desperate = pb_cache["p_pre_boss_ops"] < 0.35
            else:
                boss_desperate = False
            if not has_hiero_engine and not boss_desperate:
                continue
            if v.key == "v_hieroglyph":
                base_h_ops = int(getattr(state, "base_hands", 0) or 0)
                if base_h_ops > 0:
                    est_h_round = (
                        base_h_ops
                        + 3 * sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_burglar")
                        - sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_troubadour")
                    )
                else:
                    est_h_round = (
                        4
                        + (1 if state.deck == "b_blue" else 0)
                        - (1 if state.deck == "b_black" else 0)
                        + (1 if state.has_voucher("v_grabber") else 0)
                        + (1 if state.has_voucher("v_nacho_tong") else 0)
                        + 3 * sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_burglar")
                        - sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_troubadour")
                        - (1 if state.has_voucher("v_hieroglyph") else 0)
                    )
                if (
                    state.ante >= 6
                    or est_h_round <= 3
                    or (state.stake >= 3 and est_h_round <= 4 and (state.ante >= 4 or not boss_desperate))
                    or (
                        est_h_round <= 4
                        and not boss_desperate
                        and (
                            state.ante >= 4
                            or state.has_joker("j_green_joker")
                            or state.has_joker("j_ride_the_bus")
                            or state.has_joker("j_square")
                            or prim_hand in ("Straight", "Flush", "Four of a Kind", "Full House")
                        )
                    )
                ):
                    continue
        vtok = f"v_{v.index}_{v.key}"
        ops.append(_ShelfOp(f"voucher_{vtok}", "voucher", ShopDecision(action="buy_voucher", area="vouchers", index=v.index, reason=f"voucher {v.key} (${v.cost})"), v, vtok))


def _build_shelf_ops(state: GameState, prim_hand: str, top_victims: Optional[Sequence[JokerCard]] = None) -> List[_ShelfOp]:
    """Build all legal atomic shelf operations on the current visible shop state."""
    ops: List[_ShelfOp] = []
    all_sellables = [
        j for j in state.jokers
        if not j.eternal and j.can_sell and not j.hidden and j.edition != "negative" and not _is_ready_invisible(j)
    ]
    base_victims = list(top_victims) if top_victims is not None else all_sellables

    boss_k_ops = _active_boss_key(state)
    raw_boss_t_ops = _raw_boss_target(state)
    boss_b_ops = (
        BlindInfo(
            name=boss_k_ops,
            key=boss_k_ops,
            chips_needed=int(raw_boss_t_ops),
            boss=True,
            disabled=state.has_joker("j_chicot"),
            debuff={},
        )
        if boss_k_ops
        else None
    )
    avail_base = int(state.money) - int(state.bankrupt_at)
    dev_r_ops, _ = _remaining_horizon(state)
    is_pre_boss_ops = _next_blind_target(state)[0] == "Boss"
    pb_cache: Dict[str, Optional[float]] = {"p_pre_boss_ops": None}

    _build_liquidation_ops(state, prim_hand, base_victims, all_sellables, boss_k_ops, avail_base, ops)
    _build_joker_and_swap_ops(
        state, prim_hand, base_victims, all_sellables, boss_k_ops,
        raw_boss_t_ops, boss_b_ops, avail_base, dev_r_ops, is_pre_boss_ops, pb_cache, ops,
    )
    _build_consumable_and_pack_ops(
        state, prim_hand, raw_boss_t_ops, boss_b_ops, is_pre_boss_ops, ops,
    )
    _build_voucher_ops(
        state, prim_hand, boss_k_ops, raw_boss_t_ops, boss_b_ops, avail_base, is_pre_boss_ops, pb_cache, ops,
    )
    return ops
