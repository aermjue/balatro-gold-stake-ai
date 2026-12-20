"""Smart consumable & booster-pack solver for Balatro AI."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, JokerCard, PlayingCard
from balatro_ai.engine.joker_metadata import (
    EPHEMERAL_OR_JUNK_JOKERS,
    EXPIRING_FOOD_KEYS,
    HIGH_VALUE_COPY_JOKERS,
)
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver.archetype import (
    PLANET_HAND_MAP,
    SUIT_TAROTS,
    _HOLDABLE_TAROTS,
    _PLANET_BY_HAND,
    _dominant_suit,
    infer_primary_hand_and_suit,
)
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver.state_eval import (
    JOKER_FUTURE_ROLES,
    _MULT_KEYS,
    _active_boss_key,
    _build_shelf_ops,
    _clone_state_with_mods,
    _count_pillars,
    _count_strong_xmult,
    _eval_blind_survival,
    _is_active_xmult_joker,
    _is_ready_invisible,
    _is_xmult_archetype_compatible,
    _item_to_joker_card,
    _joker_raw_xmult,
    _next_blind_target,
    _rank_sellable_victims,
    _raw_boss_target,
    _remaining_horizon,
    _weakest_sellable_joker,
    evaluate_pack_joker_swap,
    evaluate_state_utility,
)


@dataclass
class ConsumableAction:
    action: str  # "use", "pack_select", "pack_skip", "sell_joker", "none"
    index: int = 0
    targets: Optional[List[int]] = None
    reason: str = ""


def _card_copy_quality(c: PlayingCard, state: GameState, dom_suit: str) -> float:
    if c.hidden:
        return -10.0
    q = float(c.base_chips) * 0.4
    if c.seal == "Blue":
        q += 85.0
    elif c.seal == "Red":
        q += 45.0
    elif c.seal == "Purple":
        q += 20.0
    elif c.seal == "Gold":
        q += 15.0
    if c.is_steel:
        q += 25.0
    if c.is_glass:
        q += 22.0
    if c.edition == "polychrome":
        q += 30.0
    elif c.edition in ("holo", "foil"):
        q += (30.0 if (state.deck == "b_plasma" and c.edition == "foil") else 14.0)
    if state.deck == "b_plasma":
        if c.is_stone:
            q += 32.0
        elif c.is_bonus:
            q += 22.0
    if c.is_gold:
        q += 10.0
    if c.suit == dom_suit:
        q += 6.0
    if not c.is_stone and c.rank_id == 13 and state.has_joker("j_baron"):
        q += 25.0
    if not c.is_stone and c.rank_id == 12 and state.has_joker("j_shoot_the_moon"):
        q += 18.0
    if c.is_face() and state.has_joker("j_photograph"):
        q += 12.0
    if not c.is_stone and c.rank_id in (12, 13) and state.has_joker("j_triboulet"):
        q += 38.0
    if not c.is_stone and c.rank_id == 14 and state.has_joker("j_scholar"):
        q += 15.0
    if not c.is_stone and c.rank_id == 2 and (state.has_joker("j_wee") or state.has_joker("j_hack")):
        q += 14.0
    if state.deck == "b_checkered" and c.suit not in ("Spades", "Hearts") and c.seal != "Blue" and not c.is_steel:
        q -= 32.0
    if not c.is_stone:
        if c.rank_id == 13:
            q += 0.35
        elif c.rank_id == 12:
            q += 0.25
        elif c.rank_id == 14:
            q += 0.20
        elif c.rank_id == 11:
            q += 0.10
    return q


def _card_trash_quality(c: PlayingCard, state: GameState, dom_suit: str) -> float:
    """Higher = better target to destroy (Hanged Man) or overwrite (Death left)."""
    if c.hidden:
        return -50.0
    if c.seal or c.edition or c.enhancement != "none":
        return -40.0 - _card_copy_quality(c, state, dom_suit)
    t = 20.0 - float(c.base_chips) * 0.5
    if state.has_joker("j_ride_the_bus") and c.is_face():
        t += 35.0
    if state.has_joker("j_blackboard") and c.suit in ("Hearts", "Diamonds"):
        t += 20.0
    if c.suit != dom_suit and state.deck == "b_checkered":
        t += 5.0
    if not c.is_stone and c.rank_id == 2 and (state.has_joker("j_wee") or state.has_joker("j_hack")):
        t -= 25.0
    if not c.is_stone and c.rank_id == 13 and state.has_joker("j_baron"):
        t -= 28.0
    if not c.is_stone and c.rank_id == 12 and state.has_joker("j_shoot_the_moon"):
        t -= 22.0
    if not c.is_stone and c.rank_id in (12, 13) and state.has_joker("j_triboulet"):
        t -= 32.0
    if c.is_face() and state.has_joker("j_photograph"):
        t -= 18.0
    if not c.is_stone and c.rank_id == 14 and state.has_joker("j_scholar"):
        t -= 15.0
    return t


def _active_debuffed_suits(state: GameState) -> set[str]:
    """Return suits currently debuffed by an active Boss Blind (accounting for Smeared Joker)."""
    if not state.effective_blind_active():
        return set()
    deb_s = str(state.blind.debuff.get("suit") or "")
    if not deb_s:
        suit_boss_map = {
            "bl_head": "Hearts",
            "The Head": "Hearts",
            "bl_goad": "Spades",
            "The Goad": "Spades",
            "bl_window": "Diamonds",
            "The Window": "Diamonds",
            "bl_club": "Clubs",
            "The Club": "Clubs",
        }
        deb_s = suit_boss_map.get(str(state.blind.key or ""), "") or suit_boss_map.get(str(state.blind.name or ""), "")
    if not deb_s:
        return set()
    if state.has_joker("j_smeared"):
        if deb_s in ("Hearts", "Diamonds"):
            return {"Hearts", "Diamonds"}
        if deb_s in ("Spades", "Clubs"):
            return {"Spades", "Clubs"}
    return {deb_s}


def _has_suit_tarot_synergy(state: GameState, target_suit: str, primary_hand: str) -> bool:
    return bool(
        primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
        or state.deck == "b_checkered"
        or (state.has_joker("j_blackboard") and target_suit in ("Spades", "Clubs"))
        or (target_suit == "Hearts" and state.has_joker("j_bloodstone"))
        or (target_suit == "Spades" and state.has_joker("j_arrowhead"))
        or (target_suit == "Clubs" and (state.has_joker("j_onyx_agate") or state.has_joker("j_seeing_double")))
        or (target_suit == "Diamonds" and state.has_joker("j_rough_gem"))
        or (state.has_joker("j_ancient") and str((state.targets or {}).get("ancient_suit") or "") == target_suit)
    )


def _ox_most_played_hand(state: GameState) -> Optional[str]:
    if not (state.effective_blind_active() and (state.blind.key == "bl_ox" or state.blind.name == "The Ox")):
        return None
    mp = (state.targets or {}).get("most_played_poker_hand")
    if mp:
        return str(mp)
    if state.hands:
        return max(state.hands.items(), key=lambda kv: kv[1].played)[0]
    return None


def _pick_targets_for_consumable(
    key: str,
    min_h: int,
    max_h: int,
    state: GameState,
    protected_indices: Optional[set[int]] = None,
    preferred_indices: Optional[set[int]] = None,
) -> Optional[List[int]]:
    prot = protected_indices or set()
    pref = preferred_indices or set()
    all_forced = [c for c in state.hand if c.forced_selection]
    if any(fc.hidden for fc in all_forced):
        return None
    hand = [c for c in state.hand if not c.hidden]
    if len(hand) < min_h:
        return None
    in_pack = ("PACK" in str(state.state_name or "")) or ("BOOSTER" in str(state.state_name or ""))
    debuffed_suits = set() if in_pack else _active_debuffed_suits(state)
    # On Cerulean Bell, forced_selection remains in G.hand.highlighted; any legal targeted consumable
    # MUST include all forced_selection cards within max_h and respect protected_indices!
    forced_cards = [c for c in hand if c.forced_selection]
    if forced_cards:
        if len(forced_cards) > max_h or any(fc.index in prot for fc in forced_cards):
            return None
        fc = forced_cards[0]
        _, dom_s_f = infer_primary_hand_and_suit(state)
        if key == "c_death":
            if len(hand) < 2 or max_h < 2:
                return None
            others_f = [c for c in hand if c.index != fc.index and c.index not in prot]
            if not others_f:
                return None
            best_other_f = max(others_f, key=lambda c: _card_copy_quality(c, state, dom_s_f))
            worst_other_f = max(others_f, key=lambda c: _card_trash_quality(c, state, dom_s_f))
            if _card_copy_quality(best_other_f, state, dom_s_f) > _card_copy_quality(fc, state, dom_s_f) + 2.0:
                return [fc.index, best_other_f.index]
            if _card_copy_quality(fc, state, dom_s_f) > _card_copy_quality(worst_other_f, state, dom_s_f) + 4.0:
                return [worst_other_f.index, fc.index]
            return None
        if key == "c_hanged_man":
            if fc.is_steel or fc.is_glass or fc.seal or _card_trash_quality(fc, state, dom_s_f) < -4.0:
                return None
            others_hm = sorted(
                [
                    c for c in hand
                    if c.index != fc.index and c.index not in prot and not c.is_steel and not c.is_glass and not c.seal
                ],
                key=lambda c: _card_trash_quality(c, state, dom_s_f),
                reverse=True,
            )
            out_hm = [fc.index]
            if max_h >= 2 and others_hm and _card_trash_quality(others_hm[0], state, dom_s_f) > 0:
                out_hm.append(others_hm[0].index)
            return out_hm if len(out_hm) >= min_h else None
        if key == "c_strength":
            avoid_10_j = (
                (state.effective_blind_active() and state.blind.name == "The Plant")
                or state.has_joker("j_ride_the_bus")
            )
            allow_a2 = state.has_joker("j_wee") or state.has_joker("j_hack")
            avoid_qk = state.has_joker("j_shoot_the_moon") and not state.has_joker("j_baron")
            if (
                fc.is_stone
                or (fc.rank_id >= 14 and not allow_a2)
                or (avoid_10_j and fc.rank_id == 10)
                or (avoid_qk and fc.rank_id == 12)
            ):
                return None
            rset_f = {c.rank_id for c in hand if not c.is_stone}
            fc_next = 2 if fc.rank_id == 14 else fc.rank_id + 1
            fc_helps = (
                fc_next in rset_f
                or (fc.rank_id == 11 and (state.has_joker("j_shoot_the_moon") or state.has_joker("j_triboulet")))
                or (fc.rank_id == 12 and (state.has_joker("j_baron") or state.has_joker("j_triboulet")))
                or (fc.rank_id == 10 and state.has_joker("j_photograph"))
            )
            if max_h >= 2:
                other_st = [
                    c for c in hand
                    if c.index != fc.index
                    and not c.is_stone
                    and c.index not in prot
                    and (c.rank_id < 14 or allow_a2)
                    and not (avoid_10_j and c.rank_id == 10)
                    and not (avoid_qk and c.rank_id == 12)
                ]
                best_partner = None
                best_p_sc = -1.0
                for oc in other_st:
                    onxt = 2 if oc.rank_id == 14 else oc.rank_id + 1
                    rem_ranks = {c.rank_id for c in hand if not c.is_stone and c.index not in (fc.index, oc.index)} | {fc_next}
                    psc = 0.0
                    if onxt in rem_ranks:
                        psc += 25.0 + (15.0 if (onxt >= 11 and state.has_joker("j_photograph")) else 0.0)
                    if oc.rank_id == 10 and state.has_joker("j_photograph"):
                        psc += 12.0
                    if oc.rank_id == 11 and (state.has_joker("j_shoot_the_moon") or state.has_joker("j_triboulet")):
                        psc += 18.0
                    if oc.rank_id == 12 and (state.has_joker("j_baron") or state.has_joker("j_triboulet")):
                        psc += 18.0
                    if psc > best_p_sc:
                        best_p_sc = psc
                        best_partner = oc
                if best_partner is not None and best_p_sc > 0.0:
                    return [fc.index, best_partner.index]
            return [fc.index] if fc_helps else None
        if key == "c_justice":
            if not fc.is_steel and not fc.is_glass and not fc.debuff and (not pref or fc.index in pref):
                return [fc.index]
            return None
        if key in ("c_empress", "c_heirophant", "c_magician"):
            if fc.is_steel or fc.is_glass:
                return None
            others_em = [
                c for c in hand
                if c.index != fc.index and not c.is_steel and not c.is_glass and not c.debuff and c.index not in prot
            ]
            others_em.sort(key=lambda c: (25.0 if c.index in pref else 0.0, c.base_chips), reverse=True)
            return ([fc.index] + [c.index for c in others_em[: max(0, max_h - 1)]])[:max_h]
        if key in SUIT_TAROTS:
            ts_f = SUIT_TAROTS[key]
            owns_bb_any = any(j.key == "j_blackboard" for j in state.jokers)
            if fc.is_stone or ts_f in debuffed_suits or (owns_bb_any and ts_f in ("Hearts", "Diamonds")):
                return None
            others_su = [c for c in hand if c.index != fc.index and c.suit != ts_f and not c.is_stone and c.index not in prot]
            others_su.sort(key=lambda c: _card_copy_quality(c, state, dom_s_f), reverse=True)
            res_su = [fc.index] + [c.index for c in others_su[: max(0, max_h - 1)]]
            return res_su if (fc.suit != ts_f or len(res_su) > 1) else None
        return None
    _, dom_suit = infer_primary_hand_and_suit(state)

    if key == "c_death":
        if len(hand) < 2:
            return None
        # Death transforms LEFT card into RIGHT card!
        # Best card to copy = highest _card_copy_quality; worst card to overwrite = highest _card_trash_quality
        best_right = max(hand, key=lambda c: _card_copy_quality(c, state, dom_suit))
        if (
            prot
            and any(j.key == "j_blackboard" for j in state.jokers)
            and best_right.suit in ("Hearts", "Diamonds")
            and not best_right.is_wild
            and not best_right.is_stone
        ):
            return None
        others = [c for c in hand if c is not best_right and c.index not in prot]
        if not others:
            return None
        worst_left = max(others, key=lambda c: _card_trash_quality(c, state, dom_suit))
        # Only use Death if right is meaningfully better than left
        if _card_copy_quality(best_right, state, dom_suit) <= _card_copy_quality(worst_left, state, dom_suit) + 4.0:
            return None
        return [worst_left.index, best_right.index]

    if key == "c_hanged_man":
        pool = [
            c for c in hand
            if c.index not in prot and not c.is_steel and not c.is_glass and not c.seal
        ]
        if len(pool) < min_h:
            return None
        has_caino_hm = state.has_joker("j_caino")
        pareid_hm = state.has_joker("j_pareidolia")

        def _hm_score(c: PlayingCard) -> float:
            sc = _card_trash_quality(c, state, dom_suit)
            if has_caino_hm and not c.hidden and c.is_face(pareidolia=pareid_hm) and not c.seal and not c.is_steel and not c.is_glass:
                sc += 80.0
            return sc

        cands = sorted(pool, key=_hm_score, reverse=True)
        chosen = [c.index for c in cands[:min(max_h, 2)] if _hm_score(c) > 0]
        return chosen if len(chosen) >= min_h else None

    if key in SUIT_TAROTS:
        target_suit = SUIT_TAROTS[key]
        if target_suit in debuffed_suits:
            return None
        # Only convert cards NOT already of target_suit (and never disrupt already-lethal protected plays)
        non_target = [c for c in hand if c.suit != target_suit and not c.is_stone and c.index not in prot]
        if len(non_target) < min_h:
            return None
        # Only convert if target_suit aligns with our build or Checkered/Blackboard/Flush
        if state.deck == "b_checkered" and target_suit not in ("Spades", "Hearts"):
            # Only use Moon/Star if desperate for Flush inside round? Usually avoid diluting Checkered!
            if state.state_name != "TAROT_PACK":
                return None
        if state.deck == "b_checkered" and target_suit in ("Spades", "Hearts"):
            other_suit = "Hearts" if target_suit == "Spades" else "Spades"
            other_count = sum(1 for c in state.full_deck if c.suit == other_suit and not c.is_stone)
            boss_safe = state.has_joker("j_chicot") or state.has_voucher("v_directors_cut") or state.has_voucher("v_retcon")
            if not boss_safe and state.ante <= 7:
                # Keep at least 15 cards of the other suit so The Head / The Goad stay beatable
                max_conv = max(0, min(max_h, other_count - 15))
                if max_conv < min_h:
                    return None
                max_h = max_conv
        # Check ALL owned jokers (including temporarily Crimson-Heart-debuffed Blackboard!) so red Suit Tarots never brick Blackboard!
        if any(j.key == "j_blackboard" for j in state.jokers) and target_suit in ("Hearts", "Diamonds"):
            return None
        if state.has_joker("j_ancient"):
            anc_cur = str((state.targets or {}).get("ancient_suit") or "")
            suit_counts_anc = {
                s_a: sum(1 for c in state.full_deck if not c.is_stone and c.suit == s_a)
                for s_a in ("Spades", "Hearts", "Clubs", "Diamonds")
            } if state.full_deck else {"Spades": 13, "Hearts": 13, "Clubs": 13, "Diamonds": 13}
            avg_suit_anc = max(9, sum(suit_counts_anc.values()) // 4)
            if state.effective_blind_active():
                if not anc_cur or anc_cur == "__ROTATING__" or target_suit != anc_cur:
                    return None
                non_target = [
                    c for c in non_target
                    if suit_counts_anc.get(c.suit, 13) >= max(9, avg_suit_anc - 1)
                ]
                if len(non_target) < min_h:
                    return None
            else:
                if suit_counts_anc.get(target_suit, 13) >= avg_suit_anc:
                    return None
                max_h = min(max_h, max(0, avg_suit_anc + 1 - suit_counts_anc.get(target_suit, 13)))
                non_target = [
                    c for c in non_target
                    if suit_counts_anc.get(c.suit, 13) >= avg_suit_anc + 1
                ]
                if max_h < min_h or len(non_target) < min_h:
                    return None
        non_target.sort(key=lambda c: _card_copy_quality(c, state, dom_suit), reverse=True)
        return [c.index for c in non_target[:max_h]]

    if key == "c_chariot":
        # Make best non-enhanced card Steel (prefer Red Seal, Baron King, Blue Seal, Shoot the Moon Queen, Blackboard)
        cands = [c for c in hand if c.enhancement == "none" and c.index not in prot]
        if not cands:
            cands = [
                c for c in hand
                if c.enhancement not in ("m_steel", "m_glass") and not c.seal and c.index not in prot
            ]
        if not cands and not prot:
            cands = (
                [c for c in hand if c.enhancement == "none"]
                or [c for c in hand if c.enhancement not in ("m_steel", "m_glass") and not c.seal]
            )
        if not cands:
            return None
        has_bb_ch = state.has_joker("j_blackboard")
        cands.sort(
            key=lambda c: (
                35.0 if c.seal == "Red" else 0.0,
                30.0 if (not c.is_stone and c.rank_id == 13 and state.has_joker("j_baron")) else 0.0,
                25.0 if c.seal == "Blue" else 0.0,
                20.0 if (not c.is_stone and c.rank_id == 12 and state.has_joker("j_shoot_the_moon")) else 0.0,
                12.0 if (has_bb_ch and c.suit in ("Spades", "Clubs")) else 0.0,
                -c.base_chips,
            ),
            reverse=True,
        )
        return [cands[0].index]

    if key == "c_devil":
        has_ticket = state.has_joker("j_ticket")
        cands = [c for c in hand if c.enhancement == "none" and (has_ticket or c.index not in prot)]
        if not cands:
            cands = [
                c for c in hand
                if c.enhancement not in ("m_steel", "m_glass") and not c.seal and (has_ticket or c.index not in prot)
            ]
        if not cands and (has_ticket or not prot):
            cands = (
                [c for c in hand if c.enhancement == "none"]
                or [c for c in hand if c.enhancement not in ("m_steel", "m_glass") and not c.seal]
            )
        if not cands:
            return None
        has_bb_dv = state.has_joker("j_blackboard")
        if has_ticket:
            cands.sort(
                key=lambda c: (
                    25.0 if c.index in pref else 0.0,
                    20.0 if c.seal == "Red" else 0.0,
                    15.0 if c.suit == dom_suit else 0.0,
                    c.base_chips,
                ),
                reverse=True,
            )
        else:
            cands.sort(
                key=lambda c: (
                    22.0 if c.seal == "Red" else 0.0,
                    15.0 if c.seal == "Blue" else 0.0,
                    10.0 if (has_bb_dv and c.suit in ("Spades", "Clubs")) else 0.0,
                    -c.base_chips,
                ),
                reverse=True,
            )
        return [cands[0].index]

    if key == "c_justice":
        # Glass on strong scoring card (prefer cards in the active play hand + Idol/Triboulet/Photo/Hack/Wee synergies!)
        cands = [c for c in hand if c.enhancement == "none" and not c.debuff]
        if not cands:
            cands = [c for c in hand if not c.is_steel and not c.is_glass and not c.debuff and not (c.index in prot and (c.is_wild or c.is_stone))]
        if not cands:
            cands = [c for c in hand if not c.is_steel and not c.is_glass and not (c.index in prot and (c.is_wild or c.is_stone))]
        if not cands:
            return None
        smeared_j = state.has_joker("j_smeared")
        has_idol_j = state.has_joker("j_idol")
        idol_rj = state.targets.get("idol_rank") if has_idol_j else None
        idol_sj = state.targets.get("idol_suit") if has_idol_j else None
        has_trib_j = state.has_joker("j_triboulet")
        has_photo_j = state.has_joker("j_photograph")
        has_hack_j = state.has_joker("j_hack")
        has_wee_j = state.has_joker("j_wee")
        cands.sort(
            key=lambda c: (
                35.0 if c.index in pref else 0.0,
                30.0 if (has_idol_j and idol_rj and idol_sj and not c.is_stone and c.rank == idol_rj and c.is_suit(idol_sj, smeared=smeared_j)) else 0.0,
                25.0 if (has_trib_j and not c.is_stone and c.rank_id in (12, 13)) else 0.0,
                20.0 if c.seal == "Red" else 0.0,
                20.0 if (has_photo_j and c.is_face()) else 0.0,
                18.0 if (has_hack_j and not c.is_stone and 2 <= c.rank_id <= 5) else 0.0,
                15.0 if (has_wee_j and not c.is_stone and c.rank_id == 2) else 0.0,
                15.0 if c.is_face() else 0.0,
                10.0 if c.suit == dom_suit else 0.0,
                c.base_chips,
                0 if c.is_stone else c.rank_id,
            ),
            reverse=True,
        )
        return [cands[0].index]

    if key in ("c_empress", "c_heirophant", "c_lovers", "c_magician"):
        if key == "c_lovers" and state.effective_blind_active() and state.blind.debuff.get("suit"):
            return None
        cands = [c for c in hand if c.enhancement == "none" and not c.debuff and (key != "c_lovers" or c.index not in prot)]
        if not cands:
            cands = [
                c for c in hand
                if not c.is_steel
                and not c.is_glass
                and (key != "c_lovers" or (c.index not in prot and not c.seal))
                and not (c.index in prot and (c.is_wild or c.is_stone))
            ]
        if len(cands) < min_h:
            return None
        cands.sort(
            key=lambda c: (
                25.0 if (key != "c_lovers" and c.index in pref) else 0.0,
                15.0 if c.suit == dom_suit else 0.0,
                10.0 if c.seal == "Red" else 0.0,
                c.base_chips,
                0 if c.is_stone else c.rank_id,
            ),
            reverse=True,
        )
        return [c.index for c in cands[:max_h]]

    if key == "c_tower":
        if prot and state.has_joker("j_blackboard"):
            return None
        pool = [c for c in hand if c.index not in prot and not c.is_steel and not c.is_glass and not c.seal]
        if len(pool) < min_h:
            return None
        cands = sorted(pool, key=lambda c: _card_trash_quality(c, state, dom_suit), reverse=True)
        if _card_trash_quality(cands[0], state, dom_suit) <= -20.0:
            return None
        return [cands[0].index]

    if key == "c_strength":
        # Upgrade Queens->Kings (Baron), Ace->2 (Wee/Hack), or form Pairs in hand; avoid turning 10->Jack into The Plant / Ride the Bus!
        avoid_ten_to_jack = (
            (state.effective_blind_active() and state.blind.name == "The Plant")
            or state.has_joker("j_ride_the_bus")
        )
        allow_ace_to_two = state.has_joker("j_wee") or state.has_joker("j_hack")
        avoid_queen_to_king = state.has_joker("j_shoot_the_moon") and not state.has_joker("j_baron")
        cands = [
            c for c in hand
            if not c.is_stone
            and (c.rank_id < 14 or allow_ace_to_two)
            and c.index not in prot
            and not (avoid_ten_to_jack and c.rank_id == 10)
        ]
        if not cands and not prot:
            cands = [c for c in hand if not c.is_stone and c.index not in prot and not (avoid_ten_to_jack and c.rank_id == 10)]
        if len(cands) < min_h:
            return None
        rank_set = {c.rank_id for c in hand}
        has_stm_s = state.has_joker("j_shoot_the_moon")
        has_baron_s = state.has_joker("j_baron")
        has_trib_s = state.has_joker("j_triboulet")
        has_sch_s = state.has_joker("j_scholar")
        has_fib_s = state.has_joker("j_fibonacci")

        def _strength_score(c: PlayingCard) -> Tuple[float, ...]:
            next_r = 2 if c.rank_id == 14 else c.rank_id + 1
            return (
                20.0 if (next_r in rank_set) else 0.0,
                18.0 if (c.rank_id == 11 and (has_stm_s or has_trib_s)) else 0.0,
                18.0 if (c.rank_id == 12 and (has_baron_s or has_trib_s)) else 0.0,
                18.0 if (c.rank_id == 14 and allow_ace_to_two) else 0.0,
                14.0 if (c.rank_id == 13 and (has_sch_s or has_fib_s)) else 0.0,
                12.0 if (c.rank_id in (4, 7) and has_fib_s) else 0.0,
                -15.0 if (avoid_queen_to_king and c.rank_id == 12) else 0.0,
                c.base_chips,
            )

        cands.sort(key=_strength_score, reverse=True)
        first = cands[0]
        chosen = [first.index]
        if max_h >= 2 and len(cands) >= 2:
            for second in cands[1:]:
                sec_next = 2 if second.rank_id == 14 else second.rank_id + 1
                if (
                    (second.rank_id == 12 and (has_baron_s or has_trib_s))
                    or (second.rank_id == 11 and (has_stm_s or has_trib_s))
                    or second.rank_id == first.rank_id
                    or (
                        sec_next in rank_set
                        and sec_next != first.rank_id
                        and (2 if first.rank_id == 14 else first.rank_id + 1) != second.rank_id
                    )
                ):
                    chosen.append(second.index)
                    break
        return chosen

    if key in ("c_trance", "c_deja_vu", "c_talisman", "c_medium"):
        # Blue / Red / Gold / Purple seal on best unsealed card
        cands = [c for c in hand if c.seal is None and c.index not in prot]
        if not cands:
            cands = [c for c in hand if c.seal not in ("Blue", "Red") and c.index not in prot]
        if not cands and not prot:
            cands = [c for c in hand if c.seal is None] or [c for c in hand if c.seal not in ("Blue", "Red")]
        if not cands:
            return None
        if key == "c_trance":
            # Blue Seal: put on card we're happy to hold (or Blackboard black suit / dominant suit)
            has_bb_tr = state.has_joker("j_blackboard")
            cands.sort(
                key=lambda c: (
                    20.0 if (c.is_steel or c.is_gold) else 0.0,
                    15.0 if (has_bb_tr and c.suit in ("Spades", "Clubs")) else 0.0,
                    5.0 if c.suit == dom_suit else 0.0,
                    -c.base_chips,
                ),
                reverse=True,
            )
        elif key == "c_deja_vu":
            # Red Seal: put on high-value retrigger synergy / scoring / held card
            smeared_dv = state.has_joker("j_smeared")
            has_idol_dv = state.has_joker("j_idol")
            idol_rdv = state.targets.get("idol_rank") if has_idol_dv else None
            idol_sdv = state.targets.get("idol_suit") if has_idol_dv else None
            has_trib_dv = state.has_joker("j_triboulet")
            has_baron_dv = state.has_joker("j_baron")
            has_wee_dv = state.has_joker("j_wee")
            has_photo_dv = state.has_joker("j_photograph")
            cands.sort(
                key=lambda c: (
                    30.0 if (has_idol_dv and idol_rdv and idol_sdv and not c.is_stone and c.rank == idol_rdv and c.is_suit(idol_sdv, smeared=smeared_dv)) else 0.0,
                    28.0 if (has_trib_dv and not c.is_stone and c.rank_id in (12, 13)) else 0.0,
                    25.0 if (has_baron_dv and not c.is_stone and c.rank_id == 13) else 0.0,
                    20.0 if (has_wee_dv and not c.is_stone and c.rank_id == 2) else 0.0,
                    18.0 if (has_photo_dv and c.is_face()) else 0.0,
                    18.0 if (c.is_glass or c.is_steel or c.is_face()) else 0.0,
                    c.base_chips,
                ),
                reverse=True,
            )
        elif key == "c_medium":
            cands.sort(
                key=lambda c: (
                    30.0 if c.index in pref else 0.0,
                    10.0 if c.suit == dom_suit else 0.0,
                    c.base_chips,
                ),
                reverse=True,
            )
        else:
            cands.sort(key=lambda c: (10.0 if c.suit == dom_suit else 0.0, c.base_chips), reverse=True)
        return [cands[0].index]

    if key == "c_aura":
        cands = [c for c in hand if c.edition is None and c.index not in prot]
        if not cands and not prot:
            cands = [c for c in hand if c.edition is None]
        if not cands:
            return None
        cands.sort(key=lambda c: _card_copy_quality(c, state, dom_suit), reverse=True)
        return [cands[0].index]

    if key == "c_cryptid":
        cands = [c for c in hand if c.index not in prot] or list(hand)
        cands.sort(key=lambda c: _card_copy_quality(c, state, dom_suit), reverse=True)
        return [cands[0].index]

    return None


_EPHEMERAL_OR_JUNK_JOKERS = EPHEMERAL_OR_JUNK_JOKERS
_HIGH_VALUE_COPY_JOKERS = HIGH_VALUE_COPY_JOKERS


def _is_worthy_copy_joker(joker: Any, state: GameState) -> bool:
    """Return True if duplicating `joker` via Ankh is worthwhile on Gold Stake."""
    if joker.perishable and state.ante < 6:
        return False
    if joker.rental and joker.key not in _HIGH_VALUE_COPY_JOKERS:
        return False
    return joker.key not in _EPHEMERAL_OR_JUNK_JOKERS


def should_use_hex(state: GameState) -> bool:
    """Return True if using Hex right now safely applies Polychrome to a worthy keeper Joker."""
    if not state.jokers:
        return False
    non_eternal = [j for j in state.jokers if not j.eternal]
    if len(state.jokers) > 1 and len(non_eternal) > 0:
        return False
    target = state.jokers[0] if len(state.jokers) == 1 else next((j for j in state.jokers if j.edition is None), None)
    if target is None or target.edition is not None:
        return False
    if target.perishable and state.ante < 6:
        return False
    return target.key not in _EPHEMERAL_OR_JUNK_JOKERS


def decide_in_round_consumable(state: GameState) -> Optional[ConsumableAction]:
    """Decide if we should use a held consumable during SELECTING_HAND right now."""
    if not state.consumables:
        return None

    remaining = max(0.0, float(state.blind.chips_needed) - float(state.chips))
    primary_hand, dom_suit = infer_primary_hand_and_suit(state)
    has_blue_seal_deck = any(not hc.hidden and hc.seal == "Blue" for hc in state.full_deck)
    slots_full_for_blue = has_blue_seal_deck and len(state.consumables) >= state.consumable_slots

    _cached_hand_dec = None

    def _get_hand_dec():
        nonlocal _cached_hand_dec
        if _cached_hand_dec is None:
            _cached_hand_dec = solve_hand(state)
        return _cached_hand_dec

    burst_keys = {"c_justice", "c_empress", "c_heirophant", "c_magician", "c_strength"} | set(SUIT_TAROTS.keys())
    has_burst = any(c.can_use and c.key in burst_keys for c in state.consumables)
    already_comfortable = True
    if has_burst and not state.blind.boss:
        hand_dec = _get_hand_dec()
        already_comfortable = (
            "clear=100%" in hand_dec.reason
            or (hand_dec.action == "play" and hand_dec.expected_score >= remaining)
            or (state.hands_left >= 2 and hand_dec.expected_score >= remaining * 0.60)
        )
    elif has_burst and state.blind.boss:
        hand_dec = _get_hand_dec()
        already_comfortable = (
            (hand_dec.action == "play" and hand_dec.expected_score >= remaining)
            or ("clear=100%" in hand_dec.reason and state.hands_left >= 3)
        )

    forced_all = [hc for hc in state.hand if hc.forced_selection]
    forced_idx_set = {hc.index for hc in forced_all}
    ox_mp = _ox_most_played_hand(state)
    vagabond_low = state.has_joker("j_vagabond") and int(state.money) <= 4

    def _scoring_indices_for_play(hd_obj: Any) -> set[int]:
        if not hd_obj.card_indices:
            return set()
        idx_set_p = set(hd_obj.card_indices)
        if state.effective_blind_active() and (state.blind.key == "bl_psychic" or state.blind.name == "The Psychic"):
            return idx_set_p
        if state.has_joker("j_square") and len(idx_set_p) == 4:
            return idx_set_p
        p_objs = [hc for hc in state.hand if hc.index in idx_set_p]
        if p_objs:
            _, sc_objs, _ = evaluate_poker_hand(
                p_objs,
                four_fingers=state.has_joker("j_four_fingers"),
                shortcut=state.has_joker("j_shortcut"),
                smeared=state.has_joker("j_smeared"),
                splash=state.has_joker("j_splash"),
            )
            return {sc.index for sc in sc_objs} or idx_set_p
        return idx_set_p

    def _ox_blocks_cash() -> bool:
        if not ox_mp:
            return False
        hd_ox = _get_hand_dec()
        is_ox_lethal = hd_ox.action == "play" and ("lethal" in hd_ox.reason or hd_ox.expected_score >= remaining)
        return not (is_ox_lethal and hd_ox.hand_name != ox_mp)

    def _legal_forced_targets(c_obj: ConsumableCard, tgts: Optional[List[int]]) -> Optional[List[int]]:
        if not tgts:
            return None
        if not forced_idx_set:
            return tgts
        max_h_c = max(1, int(c_obj.max_highlighted or 1))
        if any(hc.hidden for hc in forced_all) or len(forced_idx_set) > max_h_c:
            return None
        if not forced_idx_set.issubset(set(tgts)) or len(tgts) > max_h_c:
            return None
        return tgts

    for c in state.consumables:
        if not c.can_use:
            continue
        # 1. Planet cards: always use immediately (unless Observatory matches our primary hand!)
        if c.set == "Planet":
            if state.has_voucher("v_observatory") and PLANET_HAND_MAP.get(c.key) == primary_hand:
                continue
            return ConsumableAction(action="use", index=c.index, reason=f"use planet {c.name}")

        # 2. Economy & Ghost-Deck Hex (including emergency Bull/Bootstraps score pop)
        need_money_score = False
        if c.key in ("c_temperance", "c_hermit") and (state.has_joker("j_bull") or state.has_joker("j_bootstraps")):
            hd_m = _get_hand_dec()
            need_money_score = hd_m.action != "play" or hd_m.expected_score < remaining
        if c.key == "c_hex" and should_use_hex(state):
            return ConsumableAction(action="use", index=c.index, reason="use Hex on worthy Joker")
        if c.key == "c_temperance":
            sell_sum = sum(j.sell_cost for j in state.jokers)
            if not _ox_blocks_cash() and (need_money_score or not vagabond_low):
                if (need_money_score and sell_sum > 0) or sell_sum >= 12 or state.money < 20 or len(state.consumables) >= state.consumable_slots or slots_full_for_blue:
                    return ConsumableAction(action="use", index=c.index, reason="use Temperance")
        if c.key == "c_hermit":
            if not _ox_blocks_cash() and (need_money_score or not vagabond_low):
                if (need_money_score and state.money > 0) or state.money >= 20 or ((state.money >= 14 or slots_full_for_blue) and len(state.consumables) >= state.consumable_slots):
                    return ConsumableAction(action="use", index=c.index, reason="use Hermit")

        # 3. Hand-modifying Tarots & Spectrals in-round (hand-aware protection & Purple Seal discard alignment!)
        if c.key in ("c_death", "c_hanged_man", "c_chariot", "c_devil", "c_trance", "c_deja_vu", "c_talisman", "c_medium", "c_aura", "c_cryptid", "c_immolate"):
            hd = _get_hand_dec()
            is_cur_lethal = hd.action == "play" and ("lethal" in hd.reason or hd.expected_score >= remaining)
            prot_idxs: Optional[set[int]] = set(hd.card_indices) if is_cur_lethal else None
            if not is_cur_lethal and c.key in ("c_death", "c_hanged_man") and hd.action == "play" and hd.card_indices:
                prot_idxs = _scoring_indices_for_play(hd)
            pref_idxs_s3: Optional[set[int]] = None
            if c.key == "c_chariot" or (c.key == "c_devil" and not state.has_joker("j_ticket")):
                if hd.card_indices:
                    prot_idxs = set(hd.card_indices)
            elif c.key == "c_devil" and state.has_joker("j_ticket") and hd.action == "play" and hd.card_indices:
                pref_idxs_s3 = set(hd.card_indices)
                prot_idxs = None
            elif c.key == "c_medium" and hd.action == "discard" and hd.card_indices:
                pref_idxs_s3 = set(hd.card_indices)
                prot_idxs = None
            elif c.key in ("c_trance", "c_deja_vu", "c_talisman", "c_aura", "c_cryptid"):
                if hd.action == "discard" and hd.card_indices:
                    prot_idxs = set(hd.card_indices)
                elif c.key == "c_trance" and hd.action == "play" and hd.card_indices:
                    prot_idxs = set(hd.card_indices)
            if c.min_highlighted == 0 and c.max_highlighted == 0:
                if c.key == "c_immolate":
                    high_val_hand_cnt = sum(
                        1 for hc in state.hand
                        if not hc.hidden and (hc.is_steel or hc.is_glass or hc.seal in ("Blue", "Red"))
                    )
                    safe_immo = (
                        len(state.full_deck) > 25
                        and int(state.hand_size or 8) >= 6
                        and len(state.hand) >= 7
                        and not is_cur_lethal
                        and not (state.hands_left <= 1 and state.discards_left == 0)
                        and not (len(state.hand) <= 7 and high_val_hand_cnt >= 3)
                        and not _ox_blocks_cash()
                        and not vagabond_low
                    )
                    if safe_immo:
                        return ConsumableAction(action="use", index=c.index, reason="use Immolate")
                continue
            targets = _legal_forced_targets(
                c,
                _pick_targets_for_consumable(
                    c.key,
                    c.min_highlighted,
                    c.max_highlighted,
                    state,
                    protected_indices=prot_idxs,
                    preferred_indices=pref_idxs_s3,
                ),
            )
            if targets:
                if (
                    c.key == "c_death"
                    and not slots_full_for_blue
                    and (
                        len(state.consumables) < state.consumable_slots
                        or (state.discards_left > 0 and not is_cur_lethal)
                    )
                    and not (state.hands_left <= 1 and not is_cur_lethal)
                ):
                    right_c = next((hc for hc in state.hand if hc.index == targets[1]), None)
                    if (
                        right_c is not None
                        and right_c.seal is None
                        and right_c.edition is None
                        and right_c.enhancement == "none"
                    ):
                        is_syn_rank = (
                            (right_c.rank_id == 13 and state.has_joker("j_baron"))
                            or (right_c.rank_id == 12 and state.has_joker("j_shoot_the_moon"))
                            or (right_c.rank_id in (12, 13) and state.has_joker("j_triboulet"))
                            or (right_c.rank_id == 2 and (state.has_joker("j_wee") or state.has_joker("j_hack")))
                        )
                        if not is_syn_rank:
                            rq = _card_copy_quality(right_c, state, dom_suit)
                            if (
                                right_c.rank_id <= 11
                                and any(
                                    not rc.hidden and _card_copy_quality(rc, state, dom_suit) > rq + 0.2
                                    for rc in state.remaining_deck
                                )
                            ) or any(
                                not rc.hidden and _card_copy_quality(rc, state, dom_suit) > rq + 12.0
                                for rc in state.remaining_deck
                            ):
                                continue
                return ConsumableAction(action="use", index=c.index, targets=targets, reason=f"use {c.name} on {targets}")

        # 4. Burst Tarots (Justice/Empress/Hierophant/Magician/Strength/Suit):
        # Use immediately if we need help winning this blind OR if consumable slots are full / blocking Blue Seals;
        # otherwise save Justice for tough Boss blinds if slots allow!
        if c.key in ("c_justice", "c_empress", "c_heirophant", "c_magician", "c_strength", "c_tower") or c.key in SUIT_TAROTS:
            upcoming_boss_key = str((state.blind_choices.get("Boss") or {}).get("key") or "")
            slots_full = len(state.consumables) >= state.consumable_slots or slots_full_for_blue
            has_vamp_cons = state.has_joker("j_vampire")
            # Glass (c_justice) has 25% shatter risk and is our #1 Boss-breaker: never burn on safe Small/Big blinds!
            # Exception: Vampire strips Glass in Stage 1 for permanent +0.1x, so feed Vampire instead of hoarding fake 2x!
            if c.key == "c_justice" and not state.blind.boss and not slots_full_for_blue and not has_vamp_cons:
                hd_j = _get_hand_dec()
                desperate_non_boss = (
                    (state.hands_left == 1 and hd_j.expected_score < remaining)
                    or ("clear=0%" in hd_j.reason and state.discards_left == 0 and state.hands_left <= 2)
                )
                if not desperate_non_boss:
                    continue
            hold_for_boss = (
                c.key == "c_justice"
                and not has_vamp_cons
                and not state.blind.boss
                and already_comfortable
                and len(state.consumables) < state.consumable_slots
                and not slots_full_for_blue
                and upcoming_boss_key in ("bl_needle", "bl_wall", "bl_final_vessel", "bl_flint")
            )
            need_help = (not already_comfortable) or (state.blind.boss and not already_comfortable)
            if not hold_for_boss and (need_help or (slots_full and c.key != "c_justice") or (has_vamp_cons and c.key == "c_justice") or c.key in ("c_empress", "c_heirophant", "c_magician") or (c.key == "c_tower" and state.deck == "b_plasma")):
                hd = _get_hand_dec()
                is_cur_lethal = hd.action == "play" and ("lethal" in hd.reason or hd.expected_score >= remaining)
                purple_blocked_now = (
                    slots_full
                    and hd.action == "discard"
                    and any(not hc.hidden and not hc.debuff and hc.seal == "Purple" and hc.index in set(hd.card_indices or []) for hc in state.hand)
                )
                if (
                    c.key in ("c_empress", "c_heirophant", "c_magician")
                    and hd.action == "discard"
                    and state.discards_left > 0
                    and not purple_blocked_now
                ):
                    # Wait until hd.action == "play" so card enhancements land on the actual scoring play hand (not pre-discard fodder)!
                    continue
                if c.key == "c_justice" and not has_vamp_cons:
                    if is_cur_lethal and not slots_full_for_blue:
                        continue
                    if hd.action == "discard" and state.discards_left > 0 and not purple_blocked_now:
                        if state.hands_left == 1 and state.hand:
                            # On final hand (e.g. The Needle), check if Glass (2x) makes a current play IMMEDIATELY guaranteed-lethal before discarding!
                            # On Cerulean Bell (forced_selection), only target the forced card itself when max_highlighted == 1.
                            max_h_j = max(1, int(c.max_highlighted or 1))
                            if forced_all and (len(forced_all) > max_h_j or any(fc.hidden for fc in forced_all)):
                                cand_j_pool = []
                            elif forced_all:
                                cand_j_pool = [
                                    hc for hc in forced_all
                                    if not hc.hidden and not hc.debuff and not hc.is_glass and not hc.is_stone
                                ]
                            else:
                                cand_j_pool = [
                                    hc for hc in state.hand
                                    if not hc.hidden and not hc.debuff and not hc.is_glass and not hc.is_stone
                                ]
                            for cand_g in sorted(
                                cand_j_pool,
                                key=lambda x: (1 if x.is_face() else 0, x.base_chips),
                                reverse=True,
                            ):
                                orig_enh = cand_g.enhancement
                                cand_g.enhancement = "m_glass"
                                try:
                                    hd_g = solve_hand(state)
                                finally:
                                    cand_g.enhancement = orig_enh
                                if "lethal" in hd_g.reason:
                                    return ConsumableAction(
                                        action="use",
                                        index=c.index,
                                        targets=[cand_g.index],
                                        reason=f"use {c.name} on [{cand_g.index}] for lethal",
                                    )
                        continue
                    if (
                        state.hands_left > 1
                        and (state.has_joker("j_acrobat") or state.has_joker("j_dusk"))
                        and not state.has_joker("j_glass")
                    ):
                        continue
                    if hd.action == "play" and state.hands_left > 1 and primary_hand != "High Card" and hd.card_indices:
                        j_idx_set = set(hd.card_indices)
                        j_p_objs = [hc for hc in state.hand if hc.index in j_idx_set]
                        if j_p_objs:
                            j_hname, _, _ = evaluate_poker_hand(
                                j_p_objs,
                                four_fingers=state.has_joker("j_four_fingers"),
                                shortcut=state.has_joker("j_shortcut"),
                                smeared=state.has_joker("j_smeared"),
                                splash=state.has_joker("j_splash"),
                            )
                            if j_hname == "High Card":
                                continue
                if is_cur_lethal:
                    prot_idxs = set(hd.card_indices)
                elif c.key == "c_strength" and hd.action == "play" and hd.card_indices:
                    prot_idxs = _scoring_indices_for_play(hd)
                else:
                    prot_idxs = None
                pref_idxs: Optional[set[int]] = None
                if hd.action == "play" and not is_cur_lethal and hd.card_indices:
                    idx_set_play = set(hd.card_indices)
                    played_objs = [hc for hc in state.hand if hc.index in idx_set_play]
                    if played_objs:
                        _, scoring_objs, _ = evaluate_poker_hand(
                            played_objs,
                            four_fingers=state.has_joker("j_four_fingers"),
                            shortcut=state.has_joker("j_shortcut"),
                            smeared=state.has_joker("j_smeared"),
                            splash=state.has_joker("j_splash"),
                        )
                        pref_idxs = {sc.index for sc in scoring_objs} or idx_set_play
                targets = _legal_forced_targets(
                    c,
                    _pick_targets_for_consumable(
                        c.key, c.min_highlighted, c.max_highlighted, state,
                        protected_indices=prot_idxs, preferred_indices=pref_idxs,
                    ),
                )
                if targets:
                    return ConsumableAction(action="use", index=c.index, targets=targets, reason=f"use {c.name} on {targets}")

        # 5. The Fool / Wheel of Fortune / High Priestess / Emperor / Judgement
        if c.key == "c_fool":
            last_tp = state.last_tarot_planet or ""
            if last_tp == "c_hermit" and (int(state.money) <= 0 or _ox_blocks_cash() or vagabond_low):
                continue
            if last_tp == "c_temperance" and (sum(j.sell_cost for j in state.jokers) <= 0 or _ox_blocks_cash() or vagabond_low):
                continue
            good_fool_tarots = {
                "c_hermit", "c_temperance", "c_death", "c_hanged_man",
                "c_chariot", "c_justice", "c_devil", "c_emperor", "c_high_priestess",
            }
            if last_tp in good_fool_tarots or PLANET_HAND_MAP.get(last_tp) == primary_hand:
                return ConsumableAction(action="use", index=c.index, reason=f"use The Fool ({last_tp})")
            continue
        if c.key == "c_wheel_of_fortune":
            if any(j.edition is None for j in state.jokers):
                return ConsumableAction(action="use", index=c.index, reason="use Wheel of Fortune")
        if c.key in ("c_emperor", "c_high_priestess") and len(state.consumables) <= state.consumable_slots:
            return ConsumableAction(action="use", index=c.index, reason=f"use {c.name}")
        if c.key == "c_judgement" and len(state.jokers) < state.joker_slots and not state.has_joker("j_stencil"):
            return ConsumableAction(action="use", index=c.index, reason="use Judgement")

    return None


def _mutate_targeted_cards_in_state(
    state: GameState,
    key: str,
    targets: Sequence[int],
    primary_hand: str,
    dom_suit: str,
) -> Optional[GameState]:
    """Return a cloned `GameState` with targeted Tarot/Spectral card transformations physically applied."""
    hand_cp = [copy.copy(c) for c in state.hand]
    deck_cp = [copy.copy(c) for c in state.full_deck]

    def _find_deck_pos(hc: PlayingCard, used_pos: set[int]) -> int:
        if hc.sort_id:
            for di, dc in enumerate(deck_cp):
                if di not in used_pos and dc.sort_id == hc.sort_id:
                    return di
        for di, dc in enumerate(deck_cp):
            if (
                di not in used_pos
                and dc.rank_id == hc.rank_id
                and dc.suit == hc.suit
                and dc.enhancement == hc.enhancement
                and dc.seal == hc.seal
            ):
                return di
        for di, dc in enumerate(deck_cp):
            if di not in used_pos and dc.rank_id == hc.rank_id and dc.suit == hc.suit:
                return di
        # Fallback for synthetic unit-test hands whose cards were constructed separately from `full_deck`
        deck_cp.append(copy.copy(hc))
        return len(deck_cp) - 1

    sel_hand_objs: List[PlayingCard] = []
    sel_deck_idxs: List[int] = []
    used_d: set[int] = set()
    for tidx in targets:
        ho = next((c for c in hand_cp if c.index == tidx), None)
        if ho is None and 1 <= tidx <= len(hand_cp):
            ho = hand_cp[tidx - 1]
        if ho is None:
            return None
        di = _find_deck_pos(ho, used_d)
        used_d.add(di)
        sel_hand_objs.append(ho)
        sel_deck_idxs.append(di)

    enh_map = {
        "c_chariot": "m_steel",
        "c_justice": "m_glass",
        "c_empress": "m_mult",
        "c_heirophant": "m_bonus",
        "c_magician": "m_lucky",
        "c_devil": "m_gold",
        "c_tower": "m_stone",
        "c_lovers": "m_wild",
    }
    seal_map = {
        "c_trance": "Blue",
        "c_deja_vu": "Red",
        "c_talisman": "Gold",
        "c_medium": "Purple",
    }

    j_list = [copy.copy(j) for j in state.jokers]
    for j in j_list:
        j.ability = copy.deepcopy(j.ability) if isinstance(j.ability, dict) else {}

    if key in enh_map:
        new_enh = enh_map[key]
        for ho, di in zip(sel_hand_objs, sel_deck_idxs):
            ho.enhancement = new_enh
            deck_cp[di].enhancement = new_enh
    elif key in seal_map:
        new_seal = seal_map[key]
        for ho, di in zip(sel_hand_objs, sel_deck_idxs):
            ho.seal = new_seal
            deck_cp[di].seal = new_seal
    elif key == "c_strength":
        rank_names = {
            2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8",
            9: "9", 10: "10", 11: "Jack", 12: "Queen", 13: "King", 14: "Ace",
        }
        chip_by_r = {2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 10, 12: 10, 13: 10, 14: 11}
        for ho, di in zip(sel_hand_objs, sel_deck_idxs):
            nr = 2 if ho.rank_id >= 14 else max(2, ho.rank_id + 1)
            for co in (ho, deck_cp[di]):
                co.rank_id = nr
                co.rank = rank_names.get(nr, str(nr))
                co.base_chips = chip_by_r.get(nr, 10)
    elif key in SUIT_TAROTS:
        tsuit = SUIT_TAROTS[key]
        has_suit_syn = (
            primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
            or state.deck == "b_checkered"
            or (state.has_joker("j_blackboard") and tsuit in ("Spades", "Clubs"))
            or (tsuit == "Hearts" and state.has_joker("j_bloodstone"))
            or (tsuit == "Spades" and state.has_joker("j_arrowhead"))
            or (tsuit == "Clubs" and (state.has_joker("j_onyx_agate") or state.has_joker("j_seeing_double")))
            or (tsuit == "Diamonds" and state.has_joker("j_rough_gem"))
        )
        if not (has_suit_syn or tsuit == dom_suit):
            return None
        for ho, di in zip(sel_hand_objs, sel_deck_idxs):
            ho.suit = tsuit
            deck_cp[di].suit = tsuit
    elif key == "c_hanged_man":
        drop_set = set(sel_deck_idxs)
        for ho in sel_hand_objs:
            if ho.is_face():
                for j in j_list:
                    if not j.debuff and j.key == "j_caino":
                        cx = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 1.0
                        j.ability["caino_xmult"] = cx
                        j.ability["x_mult"] = cx
        deck_cp = [c for di, c in enumerate(deck_cp) if di not in drop_set]
        hand_cp = [c for c in hand_cp if c not in sel_hand_objs]
    elif key == "c_death" and len(sel_hand_objs) >= 2:
        src = sel_hand_objs[-1]
        dst_h, dst_di = sel_hand_objs[0], sel_deck_idxs[0]
        for dst in (dst_h, deck_cp[dst_di]):
            dst.rank = src.rank
            dst.rank_id = src.rank_id
            dst.suit = src.suit
            dst.base_chips = src.base_chips
            dst.bonus_chips = src.bonus_chips
            dst.enhancement = src.enhancement
            dst.edition = src.edition
            dst.seal = src.seal
    elif key == "c_aura":
        for ho, di in zip(sel_hand_objs, sel_deck_idxs):
            ho.edition = "holo"
            deck_cp[di].edition = "holo"
    elif key == "c_cryptid":
        src = sel_hand_objs[0]
        for _ in range(2):
            hand_cp.append(copy.copy(src))
            deck_cp.append(copy.copy(src))
        for j in j_list:
            if not j.debuff and j.key == "j_hologram":
                j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.50
    else:
        return None

    for idx_h, hc in enumerate(hand_cp, start=1):
        hc.index = idx_h
    for j in j_list:
        if j.key in ("j_steel_joker", "j_drivers_license", "j_stone") and isinstance(j.ability, dict):
            j.ability.pop("steel_tally", None)
            j.ability.pop("driver_tally", None)
            j.ability.pop("stone_tally", None)
    nxt = _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers)
    nxt.hand = hand_cp
    nxt.full_deck = deck_cp
    if key.startswith("c_") and key not in ("c_trance", "c_deja_vu", "c_talisman", "c_medium", "c_aura", "c_cryptid"):
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = key
    return nxt


def _apply_pack_card_to_state(
    card: Dict[str, Any],
    state: GameState,
    primary_hand: str,
    dom_suit: str,
    ns: int,
) -> Tuple[Optional[GameState], Optional[List[int]], float]:
    """Construct exact post-selection `GameState` & tiny structural tie-break on the `log U(s)` scale."""
    key = str(card.get("key") or "")
    cset = str(card.get("set") or "")
    if not bool(card.get("can_select", True)):
        return None, None, -1e9

    dev_rounds, _ = _remaining_horizon(state)
    cons_full = len(state.consumables) >= state.consumable_slots

    # 1. Planet Cards
    if cset == "Planet":
        hname = PLANET_HAND_MAP.get(key, "")
        if not hname:
            return None, None, -1e9
        j_list = [copy.copy(j) for j in state.jokers]
        for j in j_list:
            if not j.debuff and j.key == "j_constellation":
                j.ability = copy.deepcopy(j.ability)
                j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10
        nxt = _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers, hand_lv_deltas={hname: 1})
        nxt.last_tarot_planet = key
        # Small backup-hand tie-breaker so off-hand Planets don't tie at exact 0.0 when no Red Card
        tie_u = 0.025 if hname == primary_hand else (0.012 if hname in ("High Card", "Pair", "Two Pair") else 0.003)
        return nxt, None, tie_u

    # 2. Standard Pack Playing Cards
    if cset in ("Default", "Enhanced"):
        pc = PlayingCard.from_dict(card)
        has_holo = state.has_joker("j_hologram")
        has_vamp = state.has_joker("j_vampire") and pc.enhancement != "none"
        plasma_chip = state.deck == "b_plasma" and (pc.edition == "foil" or pc.is_stone or pc.is_bonus)
        lucky_syn = pc.is_lucky and state.has_joker("j_lucky_cat")
        high_val_card = (
            pc.seal in ("Blue", "Purple", "Red", "Gold")
            or pc.edition in ("polychrome", "holo", "foil")
            or pc.is_steel
            or pc.is_glass
            or plasma_chip
            or lucky_syn
            or has_holo
            or has_vamp
        )
        if not high_val_card:
            return None, None, -0.25
        j_list = [copy.copy(j) for j in state.jokers]
        for j in j_list:
            if not j.debuff and j.key == "j_hologram":
                j.ability = copy.deepcopy(j.ability)
                j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25
            elif has_vamp and not j.debuff and j.key == "j_vampire":
                j.ability = copy.deepcopy(j.ability) if isinstance(j.ability, dict) else {}
                j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.08
            elif j.key in ("j_steel_joker", "j_drivers_license", "j_stone") and isinstance(j.ability, dict):
                j.ability = copy.deepcopy(j.ability)
                j.ability.pop("steel_tally", None)
                j.ability.pop("driver_tally", None)
                j.ability.pop("stone_tally", None)
        nxt = _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers)
        nxt.full_deck = [copy.copy(c) for c in state.full_deck] + [pc]
        seal_bonus = 0.0
        if has_vamp and not has_holo:
            seal_bonus += 0.065
        if pc.seal == "Purple" and dev_rounds >= 2:
            seal_bonus += 0.09
        elif pc.seal == "Red":
            seal_bonus += 0.11
        elif pc.seal == "Blue" and dev_rounds >= 1:
            seal_bonus += 0.24 if dev_rounds >= 3 else 0.14
        elif pc.seal == "Gold" and dev_rounds >= 2:
            seal_bonus += 0.04
        if lucky_syn:
            seal_bonus += 0.045
        if pc.is_glass:
            xm_cnt_g = _count_pillars(state.jokers, primary_hand, state.ante, state=state)["xmult"]
            seal_bonus += 0.085 if (state.ante >= 7 or xm_cnt_g <= 1) else 0.045
        elif pc.is_steel or pc.edition in ("polychrome", "holo"):
            seal_bonus += 0.040
        return nxt, None, seal_bonus

    # 3. Buffoon Pack Jokers (open slot or Negative)
    if cset == "Joker":
        jc = _item_to_joker_card(card)
        if jc is None:
            return None, None, -1e9
        if len(state.jokers) >= state.joker_slots and jc.edition != "negative":
            return None, None, -1e9
        if (
            jc.key == "j_splash"
            and jc.edition not in ("holo", "polychrome", "negative")
            and (
                state.has_joker("j_half")
                or (
                    not state.has_joker("j_seeing_double")
                    and not (state.has_joker("j_flower_pot") and primary_hand not in ("High Card", "Pair"))
                )
            )
        ):
            return None, None, -0.50
        if (
            jc.key == "j_photograph"
            and jc.edition not in ("polychrome", "negative")
            and state.ante >= 4
        ):
            _prim_bm_pk_o = float(state.hands[primary_hand].mult) if primary_hand in state.hands else 2.0
            _has_big_bar_pk_o = any(
                not jm_po.debuff and not jm_po.hidden
                and jm_po.key in ("j_green_joker", "j_ride_the_bus", "j_supernova", "j_trousers", "j_bootstraps", "j_red_card", "j_flash")
                and (
                    float((jm_po.ability or {}).get("mult", 0.0) or 0.0) >= 18.0
                    or (jm_po.key == "j_supernova" and int(state.hands[primary_hand].played if primary_hand in state.hands else 0) >= 16)
                )
                for jm_po in state.jokers
            )
            if not (
                state.has_joker("j_hanging_chad")
                or state.has_joker("j_sock_and_buskin")
                or (
                    state.ante == 4
                    and _next_blind_target(state)[0] != "Boss"
                    and _prim_bm_pk_o >= 8.0
                    and (state.has_joker("j_blueprint") or state.has_joker("j_brainstorm"))
                )
                or (
                    state.ante == 4
                    and _next_blind_target(state)[0] != "Boss"
                    and _active_boss_key(state) != "bl_plant"
                    and not state.has_joker("j_ride_the_bus")
                    and not _has_big_bar_pk_o
                    and _count_strong_xmult(state.jokers, primary_hand, state=state) == 0
                    and (_prim_bm_pk_o >= 5.0 or state.has_joker("j_smiley") or len(state.jokers) < state.joker_slots)
                )
            ):
                return None, None, -0.50
        if (
            jc.key == "j_seeing_double"
            and jc.edition not in ("polychrome", "negative")
            and state.ante >= 5
            and primary_hand in ("High Card", "Pair")
            and not state.has_joker("j_smeared")
            and not (state.has_joker("j_splash") and not state.has_joker("j_half"))
        ):
            return None, None, -0.50
        if (
            jc.key == "j_flower_pot"
            and jc.edition not in ("holo", "polychrome", "negative")
            and not state.has_joker("j_splash")
            and sum(1 for c in state.full_deck if not c.debuff and c.enhancement == "m_wild") < 5
        ):
            return None, None, -0.50
        if (
            jc.key == "j_troubadour"
            and jc.edition not in ("polychrome", "negative")
            and primary_hand in ("High Card", "Pair", "Two Pair")
        ):
            has_scaled_held_pk = (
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
            if not has_scaled_held_pk:
                return None, None, -0.50
        if (
            jc.key == "j_vampire"
            and jc.edition not in ("polychrome", "negative")
            and (_joker_raw_xmult(jc) or 1.0) <= 1.05
            and state.ante >= 6
            and not state.has_joker("j_midas_mask")
        ):
            allow_a6_vamp_pk = (
                state.ante == 6
                and _next_blind_target(state)[0] != "Boss"
                and _count_strong_xmult(state.jokers, primary_hand, state=state) == 0
                and (sum(1 for c_vpk in state.full_deck if c_vpk.enhancement != "none") >= 3 or int(state.money) >= 20)
            )
            if not allow_a6_vamp_pk:
                return None, None, -0.50
        if (
            jc.key == "j_baseball"
            and jc.edition not in ("polychrome", "negative")
        ):
            uncomm_pk_bb = sum(
                1 for j_bb_p in state.jokers
                if not j_bb_p.hidden and not j_bb_p.debuff and j_bb_p.key != "j_baseball" and int(j_bb_p.rarity or 1) == 2
            )
            is_pre_boss_pk_bb = _next_blind_target(state)[0] == "Boss"
            if uncomm_pk_bb == 0 and not (4 <= state.ante <= 5 and not is_pre_boss_pk_bb and int(state.money) >= 35 and _count_strong_xmult(state.jokers, primary_hand, state=state) == 0):
                return None, None, -0.50
            if uncomm_pk_bb == 1 and jc.edition != "holo" and (state.ante >= 6 or (is_pre_boss_pk_bb and state.ante >= 5)):
                return None, None, -0.50
        if jc.key == "j_idol" and jc.edition not in ("polychrome", "negative"):
            live_ns_pk = [c for c in state.full_deck if not c.is_stone and not c.debuff]
            rs_c_pk: Dict[Tuple[str, str], int] = {}
            for c_pk in live_ns_pk:
                k_pk = (str(c_pk.rank), str(c_pk.suit))
                rs_c_pk[k_pk] = rs_c_pk.get(k_pk, 0) + 1
            max_dup_pk = max(rs_c_pk.values(), default=1)
            if max_dup_pk < 5 and (not live_ns_pk or (float(max_dup_pk) / float(len(live_ns_pk))) < 0.22):
                return None, None, -0.50
        if (
            jc.key == "j_ancient"
            and jc.edition not in ("polychrome", "negative")
            and state.has_joker("j_burglar")
            and state.deck != "b_checkered"
            and not state.has_joker("j_smeared")
        ):
            return None, None, -0.50
        if (
            jc.key == "j_hit_the_road"
            and jc.edition not in ("polychrome", "negative")
            and state.ante >= 4
            and (
                state.has_joker("j_burglar")
                or sum(1 for c_htr in state.full_deck if not c_htr.debuff and not c_htr.is_stone and c_htr.rank_id == 11) <= 5
            )
        ):
            return None, None, -0.50
        if (
            jc.key == "j_campfire"
            and (_joker_raw_xmult(jc) or 1.0) <= 1.05
            and (
                (state.ante == 8 and int(state.money) >= 12)
                or (5 <= state.ante <= 7 and int(state.money) >= 28)
                or (state.ante <= 4 and int(state.money) >= 32)
            )
        ):
            jc.ability = copy.deepcopy(jc.ability) if isinstance(jc.ability, dict) else {}
            jc.ability["x_mult"] = 1.50 if (int(state.money) >= (16 if state.ante == 8 else 32) and (_next_blind_target(state)[0] != "Boss" or state.ante == 8)) else 1.25
        cand_st = _clone_state_with_mods(state, list(state.jokers) + [jc], money=int(state.money), vouchers=state.vouchers)
        u_base = evaluate_state_utility(state, n_samples=ns)
        u_keep = evaluate_state_utility(cand_st, n_samples=ns)
        du = u_keep - u_base
        if (jc.eternal and jc.rental and du < 0.10) or (jc.eternal and du < 0.04):
            return None, None, -0.60
        # Non-eternal, non-rental free Joker can be liquidated in SHOP ONLY if pack actually returns to SHOP,
        # keeping it in an open slot does not actively harm the build (solve_shop only auto-sells Diet Cola),
        # and temporarily occupying the slot cannot brick Joker Stencil!
        sm_st = str((state.blind_choices.get("Small") or {}).get("state") or "")
        bg_st = str((state.blind_choices.get("Big") or {}).get("state") or "")
        bs_st = str((state.blind_choices.get("Boss") or {}).get("state") or "")
        opened_from_skip = (sm_st == "Skipped" and bg_st in ("Select", "Upcoming", "")) or (
            bg_st == "Skipped" and bs_st in ("Select", "Upcoming", "")
        )
        allow_liq = (
            not opened_from_skip
            and not jc.eternal
            and not jc.rental
            and jc.can_sell
            and jc.key != "j_madness"
            and (jc.key == "j_diet_cola" or (not state.has_joker("j_stencil") and du >= -0.02))
        )
        if allow_liq:
            liq_st = _clone_state_with_mods(
                state, state.jokers, money=int(state.money) + max(1, int(jc.sell_cost)), vouchers=state.vouchers
            )
            u_liq = evaluate_state_utility(liq_st, n_samples=ns) + (0.06 if jc.key == "j_diet_cola" else 0.008)
            if u_liq > u_keep:
                return liq_st, None, (0.06 if jc.key == "j_diet_cola" else 0.008)
        if du <= -0.02:
            return None, None, -0.35
        return cand_st, None, 0.01

    # 4. Targeted Arcana / Spectral Cards
    min_h = int(card.get("min_highlighted") or 0)
    max_h = int(card.get("max_highlighted") or 0)
    if min_h > 0:
        targets = _pick_targets_for_consumable(key, min_h, max_h, state)
        if not targets:
            return None, None, -1.0
        nxt = _mutate_targeted_cards_in_state(state, key, targets, primary_hand, dom_suit)
        if nxt is None:
            return None, None, -0.30
        extra_u = 0.0
        draw_p = min(0.60, 16.0 / max(20.0, float(len(nxt.full_deck) or 52)))
        prim_base_m = float(state.hands[primary_hand].mult if primary_hand in state.hands else 2.0)
        has_mult_j_pack = any(not j.debuff and not j.hidden and j.key in _MULT_KEYS for j in state.jokers)
        low_base_mult_early = state.ante <= 2 and not has_mult_j_pack and prim_base_m <= 4.0
        has_vamp_pack = any(not j.debuff and not j.hidden and j.key == "j_vampire" for j in state.jokers)
        if key == "c_deja_vu":
            extra_u += 0.12
        elif key == "c_trance" and dev_rounds >= 1:
            extra_u += 0.20 if dev_rounds >= 3 else 0.11
        elif key == "c_medium" and dev_rounds >= 2:
            extra_u += 0.09
        elif key == "c_talisman" and dev_rounds >= 2:
            extra_u += 0.04
        elif key == "c_chariot":
            steel_now_pk = sum(1 for c in state.full_deck if c.is_steel)
            ch_w = 0.015 if has_vamp_pack else (0.035 if low_base_mult_early else (0.24 if (steel_now_pk < 3 and dev_rounds >= 3) else 0.18))
            extra_u += ch_w * draw_p
        elif key == "c_justice":
            is_boss_next_j = (_next_blind_target(state)[0] == "Boss")
            bk_j_pk = _active_boss_key(state)
            is_vessel_a8 = int(state.ante) >= 8 and bk_j_pk == "bl_final_vessel"
            is_pre_lethal_boss = is_boss_next_j and (
                int(state.ante) >= 8
                or bk_j_pk in ("bl_needle", "bl_wall", "bl_final_vessel", "bl_flint")
            )
            is_pre_mid_boss = is_boss_next_j and int(state.ante) >= 4
            glass_now_pk = sum(1 for c in state.full_deck if c.is_glass)
            if is_vessel_a8 and glass_now_pk < 2 and not has_vamp_pack:
                # 600k Violet Vessel: a 2.0x Glass card beats +$10-$20 Temperance/Hermit when we already have $30+!
                extra_u += 0.48 * draw_p + (1.25 if int(state.money) >= 30 else 0.45)
            else:
                extra_u += (0.48 if is_pre_lethal_boss else (0.30 if is_pre_mid_boss else 0.18)) * draw_p
        elif key in SUIT_TAROTS:
            anc_t = str((state.targets or {}).get("ancient_suit") or "") if state.has_joker("j_ancient") else ""
            if anc_t and SUIT_TAROTS.get(key) == anc_t and _next_blind_target(state)[0] == "Boss":
                extra_u += 0.22 * draw_p
        elif key == "c_aura":
            extra_u += 0.055 * draw_p
        elif key == "c_devil":
            extra_u += (0.055 * draw_p if has_vamp_pack else 0.0) + (0.035 if dev_rounds >= 1 else 0.008)
        elif key == "c_empress":
            extra_u += (0.145 if low_base_mult_early else (0.090 if has_vamp_pack else 0.035)) * draw_p
        elif key == "c_heirophant":
            extra_u += (0.090 if low_base_mult_early else (0.085 if has_vamp_pack else 0.030)) * draw_p
        elif key == "c_magician":
            extra_u += (0.080 if has_vamp_pack else 0.025) * draw_p
        elif key == "c_lovers":
            lovers_syn = has_vamp_pack or state.has_joker("j_ancient") or state.has_joker("j_flower_pot")
            extra_u += (0.050 if has_vamp_pack else (0.010 if lovers_syn else -0.025)) * draw_p
        elif key == "c_strength":
            extra_u += 0.020 * draw_p
        elif key == "c_hanged_man":
            if len(state.full_deck) > 26:
                extra_u += (
                    0.085
                    if (primary_hand in ("Straight", "Four of a Kind", "Full House") and len(state.full_deck) > 40)
                    else 0.045
                )
        elif key in ("c_death", "c_cryptid"):
            src_idx = targets[-1] if key == "c_death" else targets[0]
            src_c = next((c for c in state.hand if c.index == src_idx), None)
            n_cp = 2.0 if key == "c_cryptid" else 1.0
            if src_c is not None:
                if src_c.is_steel or src_c.is_glass:
                    extra_u += n_cp * 0.09 * draw_p
                if src_c.seal == "Blue" and dev_rounds >= 3:
                    extra_u += n_cp * 0.20
                elif src_c.seal in ("Red", "Blue", "Purple") or src_c.edition in ("polychrome", "holo"):
                    extra_u += n_cp * 0.09 * draw_p
                if extra_u == 0.0:
                    extra_u += n_cp * 0.015 * draw_p
        return nxt, targets, extra_u

    # 5. Non-targeted Tarots & Spectrals
    if key == "c_hermit":
        gain = min(20, max(0, int(state.money)))
        if gain <= 0:
            return None, None, -0.25
        nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money) + gain, vouchers=state.vouchers)
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = "c_hermit"
        liq_rec = (0.12 * min(1.8, float(gain) / 10.0)) if (dev_rounds >= 2 and gain >= 10 and int(state.money) < 20) else 0.0
        return nxt, None, liq_rec

    if key == "c_temperance":
        sell_sum = min(50, sum(j.sell_cost for j in state.jokers))
        if sell_sum <= 0:
            return None, None, -0.25
        nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money) + sell_sum, vouchers=state.vouchers)
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = "c_temperance"
        liq_rec_t = (0.12 * min(1.8, float(sell_sum) / 10.0)) if (dev_rounds >= 2 and sell_sum >= 10 and int(state.money) < 20) else 0.0
        return nxt, None, liq_rec_t

    if key == "c_fool":
        if cons_full:
            return None, None, -0.50
        last_tp = state.last_tarot_planet or ""
        if not last_tp or last_tp == "c_fool":
            return None, None, -0.10
        if last_tp == "c_hermit":
            gain = min(20, max(0, int(state.money)))
            if gain <= 0:
                return None, None, -0.25
            nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money) + gain, vouchers=state.vouchers)
            nxt.tarots_used = int(state.tarots_used) + 2
            liq_rec_f = (0.12 * min(1.8, float(gain) / 10.0)) if (dev_rounds >= 2 and gain >= 10 and int(state.money) < 20) else 0.01
            return nxt, None, liq_rec_f
        if last_tp == "c_temperance":
            sell_sum = min(50, sum(j.sell_cost for j in state.jokers))
            if sell_sum <= 0:
                return None, None, -0.25
            nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money) + sell_sum, vouchers=state.vouchers)
            nxt.tarots_used = int(state.tarots_used) + 2
            liq_rec_ft = (0.12 * min(1.8, float(sell_sum) / 10.0)) if (dev_rounds >= 2 and sell_sum >= 10 and int(state.money) < 20) else 0.01
            return nxt, None, liq_rec_ft
        if last_tp in PLANET_HAND_MAP:
            ph_n = PLANET_HAND_MAP[last_tp]
            if state.has_joker("j_campfire") and not cons_full and (ph_n != primary_hand or state.ante >= 8):
                j_cf_fl = [copy.copy(j) for j in state.jokers]
                for j in j_cf_fl:
                    if not j.debuff and j.key == "j_campfire":
                        j.ability = copy.deepcopy(j.ability)
                        j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25
                nxt_cf_fl = _clone_state_with_mods(state, j_cf_fl, money=int(state.money) + 1, vouchers=state.vouchers)
                nxt_cf_fl.tarots_used = int(state.tarots_used) + 1
                if ph_n != primary_hand:
                    return nxt_cf_fl, None, 0.02
                j_pl_fl = [copy.copy(j) for j in state.jokers]
                for j in j_pl_fl:
                    if not j.debuff and j.key == "j_constellation":
                        j.ability = copy.deepcopy(j.ability)
                        j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10
                nxt_pl_fl = _clone_state_with_mods(state, j_pl_fl, money=int(state.money), vouchers=state.vouchers, hand_lv_deltas={ph_n: 1})
                nxt_pl_fl.tarots_used = int(state.tarots_used) + 1
                if evaluate_state_utility(nxt_cf_fl, n_samples=ns) >= evaluate_state_utility(nxt_pl_fl, n_samples=ns):
                    return nxt_cf_fl, None, 0.02
                return nxt_pl_fl, None, 0.025
            j_list = [copy.copy(j) for j in state.jokers]
            for j in j_list:
                if not j.debuff and j.key == "j_constellation":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10
            nxt = _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers, hand_lv_deltas={ph_n: 1})
            nxt.tarots_used = int(state.tarots_used) + 1
            tie_u_f = 0.025 if ph_n == primary_hand else (0.012 if ph_n in ("High Card", "Pair", "Two Pair") else 0.003)
            return nxt, None, tie_u_f
        extra_fool_tarots = {"c_emperor", "c_high_priestess", "c_wheel_of_fortune", "c_judgement", "c_magician", "c_lovers", "c_tower"} | set(SUIT_TAROTS.keys())
        if last_tp in _HOLDABLE_TAROTS or last_tp in extra_fool_tarots:
            if state.has_joker("j_campfire") and not cons_full and last_tp not in ("c_justice", "c_chariot", "c_death"):
                j_cf_t = [copy.copy(j) for j in state.jokers]
                for j in j_cf_t:
                    if not j.debuff and j.key == "j_campfire":
                        j.ability = copy.deepcopy(j.ability)
                        j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25
                nxt_cf_t = _clone_state_with_mods(state, j_cf_t, money=int(state.money) + 1, vouchers=state.vouchers)
                nxt_cf_t.tarots_used = int(state.tarots_used) + 1
                return nxt_cf_t, None, 0.025
            cc = ConsumableCard(index=len(state.consumables) + 1, key=last_tp, set="Tarot", name=last_tp, sell_cost=1)
            nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money), vouchers=state.vouchers, consumables=list(state.consumables) + [cc])
            nxt.tarots_used = int(state.tarots_used) + 1
            f_ext = 0.01
            if last_tp == "c_wheel_of_fortune":
                f_ext = (0.026 * min(2.0, float(state.probabilities_normal or 1.0))) if any(j.edition is None for j in state.jokers) else -0.05
            elif last_tp == "c_judgement":
                f_ext = 0.02 if (len(state.jokers) < state.joker_slots and not state.has_joker("j_stencil")) else -0.05
            elif last_tp in SUIT_TAROTS:
                f_ext = 0.025 if _has_suit_tarot_synergy(state, SUIT_TAROTS[last_tp], primary_hand) else 0.002
            elif last_tp == "c_magician":
                f_ext = 0.03 if (state.has_joker("j_lucky_cat") or state.has_joker("j_vampire")) else 0.01
            return nxt, None, f_ext
        return None, None, -0.05

    if key == "c_soul":
        if len(state.jokers) >= state.joker_slots:
            return None, None, -0.50
        all_legs = [
            JokerCard(index=99, key="j_triboulet", name="Triboulet", rarity=4, sell_cost=10, ability={"extra": 2}),
            JokerCard(index=99, key="j_chicot", name="Chicot", rarity=4, sell_cost=10),
            JokerCard(index=99, key="j_perkeo", name="Perkeo", rarity=4, sell_cost=10),
            JokerCard(index=99, key="j_caino", name="Canio", rarity=4, sell_cost=10, ability={"caino_xmult": 1.0, "extra": 1.0}),
            JokerCard(index=99, key="j_yorick", name="Yorick", rarity=4, sell_cost=10, ability={"x_mult": 1.0}),
        ]
        owned_leg_keys = {j.key for j in state.jokers if not j.hidden}
        legs = [lg for lg in all_legs if lg.key not in owned_leg_keys] or all_legs
        u_base = evaluate_state_utility(state, n_samples=ns)
        du_legs = [
            evaluate_state_utility(
                _clone_state_with_mods(state, list(state.jokers) + [lg], money=int(state.money), vouchers=state.vouchers),
                n_samples=ns,
            ) - u_base
            for lg in legs
        ]
        avg_du = sum(du_legs) / float(len(du_legs))
        worst_du = min(du_legs)
        if state.has_joker("j_stencil") or state.ante >= 7:
            if avg_du <= 0.04 or (state.has_joker("j_stencil") and state.ante >= 6 and worst_du < -0.18):
                return None, None, -0.50
            eff_soul_du = avg_du
        else:
            eff_soul_du = max(0.18, avg_du)
        rep_leg = legs[min(2, len(legs) - 1)]
        rep_st = _clone_state_with_mods(state, list(state.jokers) + [rep_leg], money=int(state.money), vouchers=state.vouchers)
        u_rep = evaluate_state_utility(rep_st, n_samples=ns)
        return rep_st, None, (u_base + eff_soul_du - u_rep)

    if key == "c_immolate":
        if len(state.full_deck) <= 22 or int(state.hand_size or 8) <= 4:
            return None, None, -0.20
        size_sensitive = state.has_joker("j_erosion") or state.has_joker("j_blue_joker") or state.has_joker("j_caino")
        nxt = _clone_state_with_mods(
            state, state.jokers, money=int(state.money) + 20, vouchers=state.vouchers,
            deck_cards_delta=-5 if size_sensitive else 0,
        )
        return nxt, None, 0.04 if (not size_sensitive and len(state.full_deck) >= 30) else 0.01

    if key == "c_black_hole":
        all_dlv = {hk: 1 for hk in state.hands}
        nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money), vouchers=state.vouchers, hand_lv_deltas=all_dlv)
        return nxt, None, 0.05

    if key == "c_wheel_of_fortune":
        if not any(j.edition is None for j in state.jokers):
            return None, None, -0.20
        nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money), vouchers=state.vouchers)
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = "c_wheel_of_fortune"
        return nxt, None, 0.026 * min(2.0, float(state.probabilities_normal or 1.0))

    if key in ("c_high_priestess", "c_emperor"):
        if cons_full:
            return None, None, -0.50
        spawn_n = min(2, max(1, int(state.consumable_slots) - len(state.consumables)))
        if state.has_joker("j_campfire"):
            j_cf = [copy.copy(j) for j in state.jokers]
            for j in j_cf:
                if not j.debuff and j.key == "j_campfire":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25 * spawn_n
            nxt = _clone_state_with_mods(state, j_cf, money=int(state.money) + spawn_n, vouchers=state.vouchers)
            nxt.tarots_used = int(state.tarots_used) + 1
            nxt.last_tarot_planet = key
            return nxt, None, 0.02 * spawn_n
        if key == "c_high_priestess":
            j_list = [copy.copy(j) for j in state.jokers]
            for j in j_list:
                if not j.debuff and j.key == "j_constellation":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10 * spawn_n
            nxt = _clone_state_with_mods(state, j_list, money=int(state.money) + spawn_n, vouchers=state.vouchers)
            nxt.tarots_used = int(state.tarots_used) + 1
            nxt.last_tarot_planet = key
            return nxt, None, 0.03 * spawn_n
        cc = ConsumableCard(index=len(state.consumables) + 1, key="c_empress", set="Tarot", name="c_empress", sell_cost=1)
        nxt = _clone_state_with_mods(
            state, state.jokers, money=int(state.money) + max(0, spawn_n - 1), vouchers=state.vouchers, consumables=list(state.consumables) + [cc]
        )
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = key
        return nxt, None, 0.02 * spawn_n

    if key == "c_judgement":
        if len(state.jokers) >= state.joker_slots or (state.has_joker("j_stencil") and len(state.jokers) >= 2):
            return None, None, -0.50
        rep_j = JokerCard(index=len(state.jokers) + 1, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 4})
        nxt = _clone_state_with_mods(state, list(state.jokers) + [rep_j], money=int(state.money), vouchers=state.vouchers)
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = "c_judgement"
        return nxt, None, 0.02

    if key == "c_wraith":
        if len(state.jokers) >= state.joker_slots or int(state.money) > 6 or (state.has_joker("j_stencil") and len(state.jokers) >= 2 and int(state.money) >= 3):
            return None, None, -0.35
        rep_r = JokerCard(index=len(state.jokers) + 1, key="j_joker", name="Rare Proxy", rarity=3, sell_cost=4, ability={"mult": 10})
        nxt = _clone_state_with_mods(state, list(state.jokers) + [rep_r], money=0, vouchers=state.vouchers)
        return nxt, None, 0.04

    if key == "c_ectoplasm":
        ecto_pen = max(1, int(getattr(state, "ecto_minus", 1) or 1))
        min_post_hs = 7 if primary_hand in ("Straight", "Flush", "Full House") else 6
        safe_hand = ecto_pen <= 2 and (int(state.hand_size) - ecto_pen) >= min_post_hs
        has_perm_target = any(
            j.edition is None and not j.perishable and j.key not in EXPIRING_FOOD_KEYS
            for j in state.jokers
        )
        has_perish_bait = any(j.edition is None and j.perishable for j in state.jokers)
        if not (state.ante >= 4 and len(state.jokers) >= 4 and safe_hand and has_perm_target and not has_perish_bait):
            return None, None, -0.80
        j_list = [copy.copy(j) for j in state.jokers]
        for j in j_list:
            if j.edition is None and not j.perishable:
                j.edition = "negative"
                break
        nxt = _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers)
        nxt.hand_size = max(1, int(state.hand_size) - ecto_pen)
        nxt.ecto_minus = ecto_pen + 1
        return nxt, None, 0.08

    if key == "c_ankh":
        all_eternal = bool(state.jokers) and all(j.eternal for j in state.jokers)
        copy_target: Optional[JokerCard] = None
        if len(state.jokers) == 1 and len(state.jokers) < state.joker_slots and _is_worthy_copy_joker(state.jokers[0], state):
            copy_target = state.jokers[0]
        elif all_eternal and len(state.jokers) < state.joker_slots:
            copy_target = next((j for j in state.jokers if j.key in _HIGH_VALUE_COPY_JOKERS), None)
        if copy_target is None:
            return None, None, -0.80
        dup = copy.copy(copy_target)
        dup.ability = copy.deepcopy(copy_target.ability) if isinstance(copy_target.ability, dict) else {}
        if dup.edition == "negative":
            dup.edition = None
        nxt = _clone_state_with_mods(state, list(state.jokers) + [dup], money=int(state.money), vouchers=state.vouchers)
        return nxt, None, 0.08

    if key == "c_hex":
        if not should_use_hex(state):
            return None, None, -0.80
        j_list = [copy.copy(j) for j in state.jokers]
        for j in j_list:
            if j.edition is None:
                j.edition = "polychrome"
                break
        nxt = _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers)
        return nxt, None, 0.05

    if key == "c_sigil":
        if primary_hand == "Flush" and state.ante <= 4 and state.deck != "b_checkered" and not state.has_joker("j_blackboard"):
            return _clone_state_with_mods(state, state.jokers, money=int(state.money), vouchers=state.vouchers), None, 0.05
        return None, None, -0.40

    if key in ("c_grim", "c_familiar", "c_incantation"):
        if state.has_joker("j_hologram"):
            j_list = [copy.copy(j) for j in state.jokers]
            for j in j_list:
                if not j.debuff and j.key == "j_hologram":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.50
            return _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers), None, 0.02
        if state.has_joker("j_vampire"):
            return _clone_state_with_mods(state, state.jokers, money=int(state.money), vouchers=state.vouchers, extra_mult_cards=1), None, 0.02
        return None, None, -0.20

    return None, None, -0.40


def _score_pack_option(card: Dict[str, Any], state: GameState, primary_hand: str, dom_suit: str) -> Tuple[float, Optional[List[int]]]:
    """Score a single card inside an opened Booster Pack on the unified `U(s)` scale."""
    fast_env = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    is_std_card = str(card.get("set") or "") in ("Default", "Enhanced")
    ns = 2 if fast_env else (8 if is_std_card else 4)
    nxt, targets, extra_u = _apply_pack_card_to_state(card, state, primary_hand, dom_suit, ns=ns)
    if nxt is None:
        return float(extra_u * 140.0), None
    u_base = evaluate_state_utility(state, n_samples=ns)
    u_after = evaluate_state_utility(nxt, n_samples=ns) + extra_u
    return float((u_after - u_base) * 140.0), targets


def solve_pack(state: GameState) -> ConsumableAction:
    """Unified `U(s)` Booster Pack solver with 2-card Mega Pack sequential knapsack planning."""
    if not state.pack_cards:
        return ConsumableAction(action="pack_skip", reason="empty pack")

    fast_env = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    has_std_cards = any(str(c.get("set") or "") in ("Default", "Enhanced") for c in state.pack_cards)
    is_tarot_or_spec_pack = any(str(c.get("set") or "") in ("Tarot", "Spectral") for c in state.pack_cards)
    ns = 2 if fast_env else (8 if (has_std_cards or is_tarot_or_spec_pack) else 4)
    primary_hand, dom_suit = infer_primary_hand_and_suit(state)
    u_now = evaluate_state_utility(state, n_samples=ns)

    # Exact utility of `pack_skip` (physically includes Red Card +3 Mult per skip click if owned!)
    def _eval_red_card_skip_bonus(st_rc: GameState, u_base_rc: float) -> Tuple[float, float]:
        if not st_rc.has_joker("j_red_card"):
            return 0.0, 0.0
        rc_cur = 0.0
        rc_jokers = [copy.copy(j) for j in st_rc.jokers]
        for j in rc_jokers:
            if not j.debuff and j.key == "j_red_card":
                j.ability = copy.deepcopy(j.ability)
                rc_cur = float(j.ability.get("mult", 0.0) or 0.0)
                j.ability["mult"] = rc_cur + 3.0
        rc_st = _clone_state_with_mods(st_rc, rc_jokers, money=int(st_rc.money), vouchers=st_rc.vouchers)
        raw_rc = max(0.0, evaluate_state_utility(rc_st, n_samples=ns) - u_base_rc)
        if st_rc.ante >= 7 or rc_cur >= 21.0:
            raw_rc *= 0.20
        elif rc_cur >= 9.0 and st_rc.ante >= 3:
            raw_rc *= 0.35
        if st_rc.ante >= 7:
            raw_rc = min(raw_rc, 0.045)
        elif rc_cur >= 15.0:
            raw_rc = min(raw_rc, 0.065)
        return raw_rc, rc_cur

    raw_rc_du, rc_cur_m = _eval_red_card_skip_bonus(state, u_now)
    u_skip = u_now + raw_rc_du

    is_buffoon_pack = (
        state.pack_type == "BUFFOON_PACK"
        or state.state_name == "BUFFOON_PACK"
        or all(str(c.get("set") or "") == "Joker" for c in state.pack_cards)
    )

    # 1. Full 5/5 Buffoon Pack: unified swap vs skip on `U(s)`
    if is_buffoon_pack and len(state.jokers) >= state.joker_slots:
        best_neg_idx = -1
        best_neg_u = u_skip
        for card in state.pack_cards:
            if card.get("edition") == "negative":
                nxt_n, _, ext_n = _apply_pack_card_to_state(card, state, primary_hand, dom_suit, ns=ns)
                if nxt_n is not None:
                    un = evaluate_state_utility(nxt_n, n_samples=ns) + ext_n
                    if un > best_neg_u + 0.005:
                        best_neg_u = un
                        best_neg_idx = int(card.get("index") or 0)
        if best_neg_idx > 0:
            return ConsumableAction(
                action="pack_select",
                index=best_neg_idx,
                reason=f"pack select Negative idx={best_neg_idx} (dU={best_neg_u - u_now:+.3f})",
            )

        best_swap_delta = -1e9
        best_victim = None
        best_card_name = ""
        req_swap = max(5.0, (u_skip - u_now) * 140.0 + 2.0)
        sellables_pack = [
            j for j in state.jokers
            if not j.eternal and j.can_sell and not j.hidden and j.edition != "negative" and not _is_ready_invisible(j)
        ]
        # Exact post-sell argmax verification: after selling `vj`, `solve_pack` at 4/5 will deterministically
        # select whichever pack card maximizes 4/5 utility on identical `ns` — zero hijack or Mega-pack churn possible!
        is_pre_boss_pack = _next_blind_target(state)[0] == "Boss"
        p_cur_boss_pk = 1.0
        boss_b_pk = None
        raw_boss_pk = 0.0
        if is_pre_boss_pack:
            bk_pk = _active_boss_key(state)
            raw_boss_pk = _raw_boss_target(state)
            boss_b_pk = (
                BlindInfo(name=bk_pk, key=bk_pk, chips_needed=int(raw_boss_pk), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
                if bk_pk
                else None
            )
            p_cur_boss_pk, _, _ = _eval_blind_survival(
                state, raw_boss_pk, primary_hand, boss_blind=boss_b_pk, n_samples=ns, is_ante8_final=(state.ante == 8)
            )
        _JFR_PK, _csx_pk = JOKER_FUTURE_ROLES, _count_strong_xmult
        owned_live_pk = {j.key for j in state.jokers if not j.debuff and not j.hidden}
        _prim_bm_pk_p = float(state.hands[primary_hand].mult) if primary_hand in state.hands else 2.0
        _has_big_bar_mult_pk = any(
            not jm_p.debuff and not jm_p.hidden
            and jm_p.key in ("j_green_joker", "j_ride_the_bus", "j_supernova", "j_trousers", "j_bootstraps", "j_red_card", "j_flash")
            and (float((jm_p.ability or {}).get("mult", 0.0) or 0.0) >= 20.0 or (jm_p.key == "j_supernova" and int(state.hands[primary_hand].played if primary_hand in state.hands else 0) >= 18))
            for jm_p in state.jokers
        )
        _photo_p_pk = (
            {"j_hanging_chad", "j_sock_and_buskin", "j_blueprint", "j_brainstorm"}
            if (_prim_bm_pk_p >= 8.0 and not _has_big_bar_mult_pk)
            else {"j_hanging_chad", "j_sock_and_buskin"}
        )
        _chad_p_pk = {"j_photograph", "j_triboulet", "j_ancient", "j_bloodstone", "j_wee", "j_lucky_cat"}
        bk_pk_all = _active_boss_key(state)
        raw_boss_pk_all = _raw_boss_target(state)
        boss_b_pk_all = (
            BlindInfo(name=bk_pk_all, key=bk_pk_all, chips_needed=int(raw_boss_pk_all), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
            if bk_pk_all
            else None
        )
        for vj in sellables_pack:
            post_st = _clone_state_with_mods(
                state,
                [j for j in state.jokers if j is not vj],
                money=int(state.money) + int(vj.sell_cost),
                vouchers=state.vouchers,
            )
            win_u_45 = -1e9
            win_card: Optional[Dict[str, Any]] = None
            for card in state.pack_cards:
                if card.get("edition") == "negative":
                    continue
                cand_c = dict(card)
                cand_c["can_select"] = True
                c_nxt, _, c_ext = _apply_pack_card_to_state(cand_c, post_st, primary_hand, dom_suit, ns=ns)
                if c_nxt is None:
                    continue
                cu = evaluate_state_utility(c_nxt, n_samples=ns) + c_ext
                if cu > win_u_45:
                    win_u_45 = cu
                    win_card = cand_c
            if win_card is None:
                continue
            win_jc = _item_to_joker_card(win_card)
            if win_jc is None:
                continue
            if (
                win_jc.key == "j_splash"
                and win_jc.edition not in ("polychrome", "negative")
                and not vj.debuff
                and state.ante >= 4
            ):
                continue
            if (
                win_jc.key == "j_invisible"
                and not vj.debuff
                and (
                    _JFR_PK.get(vj.key, (6.0, "util"))[1] in ("xmult", "copier")
                    or vj.edition == "polychrome"
                )
            ):
                continue
            post_sw_cash_pk = int(state.money) + int(vj.sell_cost)
            if (
                win_jc.key == "j_campfire"
                and (_joker_raw_xmult(win_jc) or 1.0) <= 1.05
                and (
                    (state.ante == 8 and post_sw_cash_pk >= 12)
                    or (5 <= state.ante <= 7 and post_sw_cash_pk >= 28)
                    or (state.ante <= 4 and post_sw_cash_pk >= 32)
                )
            ):
                win_jc.ability = copy.deepcopy(win_jc.ability) if isinstance(win_jc.ability, dict) else {}
                win_jc.ability["x_mult"] = 1.50 if (post_sw_cash_pk >= (16 if state.ante == 8 else 32) and (not is_pre_boss_pack or state.ante == 8)) else 1.25
            realized_st = _clone_state_with_mods(
                state,
                [win_jc if j is vj else j for j in state.jokers],
                money=post_sw_cash_pk,
                vouchers=state.vouchers,
            )
            win_role_pk = _JFR_PK.get(win_jc.key, (6.0, "util"))[1]
            _htr_weak_pk = (
                win_jc.key == "j_hit_the_road"
                and state.ante >= 5
                and (
                    state.has_joker("j_burglar")
                    or sum(1 for c_j in state.full_deck if not c_j.debuff and c_j.rank_id == 11) <= 6
                )
            )
            cand_is_flat_pk = (
                (win_role_pk not in ("xmult", "copier") or _htr_weak_pk)
                and win_jc.edition != "polychrome"
                and win_jc.key not in ("j_luchador", "j_mr_bones", "j_chicot")
            )
            _has_glass_or_just_pk = any(c_jp.key == "c_justice" for c_jp in state.consumables) or any(not c_gp.debuff and c_gp.is_glass for c_gp in state.full_deck)
            _splash_enables_xm_pk = state.has_joker("j_flower_pot") or (
                state.has_joker("j_seeing_double") and primary_hand in ("High Card", "Pair") and not state.has_joker("j_smeared")
            )
            vj_is_core_pk = (
                not vj.debuff
                and (
                    vj.key in (
                        "j_blueprint", "j_brainstorm", "j_ancient", "j_card_sharp",
                        "j_duo", "j_blackboard", "j_cavendish", "j_campfire",
                        "j_baseball", "j_triboulet",
                    )
                    or (vj.key == "j_yorick" and ((_joker_raw_xmult(vj) or 1.0) >= 1.50 or state.ante <= 5 or not state.has_joker("j_burglar")))
                    or (
                        vj.key == "j_caino"
                        and (
                            (_joker_raw_xmult(vj) or 1.0) >= 2.0
                            or state.ante <= 4
                            or state.has_joker("j_trading")
                            or any(c_cp.key in ("c_hanged_man", "c_immolate") for c_cp in state.consumables)
                        )
                    )
                    or (vj.key == "j_burglar" and not (bk_pk_all == "bl_fish" and not state.has_joker("j_chicot")))
                    or (vj.key == "j_perkeo" and (state.has_voucher("v_observatory") or any(c_pp.key == "c_cryptid" for c_pp in state.consumables)))
                    or (vj.key == "j_smeared" and bool(owned_live_pk & {"j_ancient", "j_bloodstone", "j_tribe"}))
                    or (vj.key == "j_splash" and _splash_enables_xm_pk)
                    or (
                        vj.key == "j_bloodstone"
                        and not (is_pre_boss_pack and bk_pk_all == "bl_head")
                        and (
                            primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                            or bool(owned_live_pk & {"j_oops", "j_smeared", "j_hanging_chad", "j_hack", "j_sock_and_buskin", "j_baseball"})
                        )
                    )
                    or (vj.key == "j_oops" and bool(owned_live_pk & {"j_bloodstone", "j_lucky_cat"}))
                    or (
                        vj.key == "j_invisible"
                        and state.ante <= 7
                        and (
                            _csx_pk(state.jokers, primary_hand, state=state) >= 1
                            or any(not jx.debuff and not jx.hidden and jx.edition == "polychrome" for jx in state.jokers)
                        )
                    )
                    or (vj.key == "j_photograph" and bool(owned_live_pk & _photo_p_pk))
                    or (vj.key == "j_hanging_chad" and (bool(owned_live_pk & _chad_p_pk) or (_has_glass_or_just_pk and state.ante <= 7)))
                    or (vj.key == "j_sock_and_buskin" and bool(owned_live_pk & {"j_photograph", "j_triboulet", "j_bloodstone", "j_ancient"}))
                    or vj.edition == "polychrome"
                    or (vj.key == "j_seeing_double" and state.ante >= 4 and _is_active_xmult_joker(vj, state))
                    or (vj.key == "j_acrobat" and state.ante >= 4 and not state.has_joker("j_burglar"))
                    or (vj.key == "j_burnt" and state.ante <= 6 and not state.has_joker("j_burglar"))
                    or (vj.key in ("j_constellation", "j_hologram") and (state.ante <= 6 or (_joker_raw_xmult(vj) or 1.0) >= 1.10))
                    or (vj.key == "j_steel_joker" and sum(1 for c_spk in state.full_deck if c_spk.is_steel) >= 1)
                    or (
                        vj.key == "j_dusk"
                        and state.ante >= 5
                        and not state.has_joker("j_burglar")
                        and (vj.edition in ("holo", "foil", "polychrome") or primary_hand != "High Card")
                    )
                    or _csx_pk([vj], primary_hand, state=state) >= 1
                )
            )
            if (
                win_jc.key == "j_credit_card"
                and not vj.debuff
                and (
                    vj_is_core_pk
                    or vj.edition in ("polychrome", "holo", "foil")
                    or state.ante >= 7
                    or vj.key == "j_photograph"
                    or _JFR_PK.get(vj.key, (6.0, "util"))[1] in ("xmult", "copier", "retrigger")
                )
            ):
                continue
            _vj_ab_pk = vj.ability if isinstance(vj.ability, dict) else {}
            _vj_ex_pk = _vj_ab_pk.get("extra") if isinstance(_vj_ab_pk.get("extra"), dict) else {}
            _vj_mult_pk = float(_vj_ab_pk.get("mult", 0.0) or 0.0)
            _vj_chips_pk = float(_vj_ex_pk.get("chips", _vj_ab_pk.get("chips", 0.0)) or 0.0)
            _prim_pl_pk = int(state.hands[primary_hand].played) if primary_hand in state.hands else 0
            _max_pl_pk = max((int(h.played) for h in state.hands.values()), default=0)
            vj_is_scaled_core_pk = (
                not vj.debuff
                and (
                    (vj.key == "j_supernova" and (_prim_pl_pk >= 8 or _max_pl_pk >= 10 or (state.has_joker("j_burglar") and _prim_pl_pk >= 5)))
                    or (vj.key in ("j_trousers", "j_green_joker", "j_ride_the_bus", "j_red_card") and _vj_mult_pk >= 14.0)
                    or (vj.key in ("j_square", "j_wee", "j_runner") and _vj_chips_pk >= 80.0)
                    or (vj.key in ("j_bull", "j_bootstraps") and int(state.money) >= 18)
                    or vj.key == "j_stuntman"
                )
            )
            if (
                vj_is_scaled_core_pk
                and not (state.ante == 8 and is_pre_boss_pack)
                and cand_is_flat_pk
                and win_jc.key not in ("j_burglar", "j_stuntman", "j_supernova", "j_trousers", "j_green_joker", "j_ride_the_bus", "j_square", "j_wee", "j_bull", "j_bootstraps")
            ):
                continue
            if (
                state.ante >= 4
                and win_jc.edition != "polychrome"
                and not vj.debuff
                and vj.key in ("j_blue_joker", "j_square", "j_stuntman", "j_banner", "j_supernova", "j_green_joker", "j_trousers", "j_ride_the_bus")
                and (
                    (win_jc.key == "j_sock_and_buskin" and not bool(owned_live_pk & {"j_photograph", "j_triboulet", "j_smiley", "j_scary_face", "j_business"}))
                    or (win_jc.key == "j_hack" and not bool(owned_live_pk & {"j_wee", "j_fibonacci", "j_hiker", "j_lucky_cat", "j_bloodstone", "j_idol"}))
                    or (state.ante >= 6 and win_jc.key == "j_hanging_chad" and not bool(owned_live_pk & _chad_p_pk))
                )
            ):
                continue
            has_non_core_pk_alt = any(
                sv_p is not vj
                and not sv_p.debuff
                and int(sv_p.rarity or 1) < 4
                and sv_p.key not in ("j_burglar", "j_mr_bones")
                and (
                    _JFR_PK.get(sv_p.key, (6.0, "util"))[1] not in ("xmult", "copier")
                    or not _is_xmult_archetype_compatible(sv_p.key, primary_hand, state=state)
                )
                and not (
                    (sv_p.key == "j_photograph" and bool(owned_live_pk & _photo_p_pk))
                    or (sv_p.key == "j_hanging_chad" and bool(owned_live_pk & _chad_p_pk))
                    or (sv_p.key == "j_sock_and_buskin" and bool(owned_live_pk & {"j_photograph", "j_triboulet", "j_bloodstone", "j_ancient"}))
                    or (sv_p.key == "j_oops" and bool(owned_live_pk & {"j_bloodstone", "j_lucky_cat"}))
                    or sv_p.edition == "polychrome"
                )
                for sv_p in sellables_pack
            )
            if (
                state.ante >= 8
                and not vj.debuff
                and (vj.key == "j_campfire" or not state.has_joker("j_campfire") or is_pre_boss_pack)
                and win_jc.edition not in ("foil", "holo", "polychrome", "negative")
                and win_jc.key in (
                    "j_sixth_sense", "j_trading", "j_dna", "j_certificate", "j_cartomancer",
                    "j_riff_raff", "j_egg", "j_rocket", "j_golden", "j_cloud_9", "j_satellite",
                    "j_to_the_moon", "j_delayed_grat", "j_mail", "j_faceless", "j_todo_list",
                    "j_gift", "j_reserved_parking", "j_business", "j_hallucination", "j_8_ball", "j_seance",
                )
            ):
                continue
            if (
                vj_is_core_pk
                and not (state.ante == 8 and is_pre_boss_pack)
                and win_jc.key not in ("j_luchador", "j_mr_bones", "j_chicot")
                and (
                    cand_is_flat_pk
                    or has_non_core_pk_alt
                    or vj.key in ("j_triboulet", "j_chicot")
                    or (vj.key == "j_yorick" and ((_joker_raw_xmult(vj) or 1.0) >= 1.50 or state.ante <= 5))
                    or (vj.key == "j_caino" and ((_joker_raw_xmult(vj) or 1.0) >= 2.0 or state.ante <= 4 or state.has_joker("j_trading")))
                )
            ):
                # Never sell a core xMult / active Legendary / Campfire / Burglar / Copier inside a Buffoon Pack for flat/utility or while a non-core filler exists!
                continue
            if not vj.debuff and vj.key == "j_mr_bones" and cand_is_flat_pk and (state.ante >= 5 or is_pre_boss_pack):
                p_wo_bn_pk = _eval_blind_survival(
                    post_st, raw_boss_pk_all, primary_hand, boss_blind=boss_b_pk_all, n_samples=2, is_ante8_final=(state.ante == 8)
                )[0]
                if p_wo_bn_pk < 0.90:
                    continue
            if (
                (
                    state.ante <= 5
                    or (
                        state.ante <= 7
                        and (_has_glass_or_just_pk or bool(owned_live_pk & {"j_odd_todd", "j_fibonacci", "j_scholar"}))
                        and _JFR_PK.get(win_jc.key, (6.0, "util"))[0] <= 14.0
                    )
                )
                and not vj.debuff
                and vj.key == "j_hanging_chad"
                and cand_is_flat_pk
                and win_jc.key not in ("j_green_joker", "j_ride_the_bus", "j_trousers", "j_supernova", "j_bull", "j_bootstraps", "j_wee", "j_square", "j_stuntman")
                and (has_non_core_pk_alt or _has_glass_or_just_pk or bool(owned_live_pk & {"j_odd_todd", "j_fibonacci", "j_scholar"}))
            ):
                # Never dump Hanging Chad in Antes 1-7 Buffoon Pack for a flat/expiring common (Sly/Jolly/Gros Michel/Drunkard)!
                continue
            if (
                state.stake >= 3
                and (
                    state.ante <= 4
                    or (state.ante == 5 and _JFR_PK.get(win_jc.key, (6.0, "util"))[0] <= 10.0)
                )
                and not vj.debuff
                and vj.key in ("j_mail", "j_rocket", "j_to_the_moon", "j_golden", "j_cloud_9", "j_trading", "j_business", "j_reserved_parking", "j_egg", "j_chaos")
                and cand_is_flat_pk
                and win_jc.key not in ("j_supernova", "j_green_joker", "j_ride_the_bus", "j_trousers", "j_square", "j_wee", "j_stuntman", "j_bull", "j_bootstraps", "j_hanging_chad", "j_burglar", "j_mr_bones", "j_luchador")
            ):
                ns_ec_pk, nt_ec_pk = _next_blind_target(state)
                p_ec_pk = _eval_blind_survival(
                    state, raw_boss_pk_all if ns_ec_pk == "Boss" else nt_ec_pk, primary_hand,
                    boss_blind=(boss_b_pk_all if ns_ec_pk == "Boss" else None), n_samples=2, is_ante8_final=False
                )[0]
                if p_ec_pk >= (0.85 if state.ante <= 4 else 0.72):
                    continue
            if (
                is_pre_boss_pack
                and p_cur_boss_pk < 0.95
                and (int(realized_st.money) - int(realized_st.bankrupt_at)) < 4
                and not vj.debuff
            ):
                p_real_b, _, _ = _eval_blind_survival(
                    realized_st, raw_boss_pk, primary_hand, boss_blind=boss_b_pk, n_samples=ns, is_ante8_final=(state.ante == 8)
                )
                if p_real_b < p_cur_boss_pk - 0.03:
                    continue
            realized_delta = (evaluate_state_utility(realized_st, n_samples=ns) - u_now) * 140.0
            eternal = bool(win_card.get("eternal", False))
            rental = bool(win_card.get("rental", False))
            if (eternal and rental and realized_delta < 16.0) or (eternal and realized_delta < 7.0):
                continue
            _pk_fodder = {
                "j_8_ball", "j_seance", "j_loyalty_card", "j_credit_card",
                "j_riff_raff", "j_ring_master", "j_matador", "j_diet_cola",
                "j_delayed_grat", "j_todo_list", "j_faceless", "j_juggler", "j_drunkard",
                "j_egg", "j_gift", "j_golden", "j_cloud_9", "j_rocket", "j_satellite",
                "j_to_the_moon", "j_mail", "j_business", "j_reserved_parking", "j_chaos", "j_trading",
            }
            if not _splash_enables_xm_pk:
                _pk_fodder.add("j_splash")
            if state.ante >= 5 and not state.has_joker("j_oops"):
                _pk_fodder.add("j_space")
            vj_is_active_flat_pk = (
                not vj.debuff
                and not vj.rental
                and vj.key not in _pk_fodder
                and vj.key not in EXPIRING_FOOD_KEYS
                and _JFR_PK.get(vj.key, (6.0, "util"))[1] not in ("econ", "util")
            )
            eff_req_swap = (
                max(req_swap, 18.0 if state.ante <= 5 else 14.0)
                if (cand_is_flat_pk and vj_is_active_flat_pk and win_role_pk not in ("econ",))
                else req_swap
            )
            if realized_delta >= eff_req_swap and realized_delta > best_swap_delta:
                best_swap_delta = realized_delta
                best_victim = vj
                best_card_name = str(win_card.get("name") or win_card.get("key") or "Joker")

        if best_victim is not None and best_swap_delta >= req_swap:
            return ConsumableAction(
                action="sell_joker",
                index=best_victim.index,
                reason=f"in-pack swap sell {best_victim.name} for {best_card_name} (dV={best_swap_delta:+.1f})",
            )
        return ConsumableAction(action="pack_skip", reason=f"skip 5/5 Buffoon (best_dV={best_swap_delta:+.1f})")

    # 2. Full 5/5 `The Soul` (`c_soul`): unified expected Legendary U(s) + worst-case 0-score Perkeo survival guard!
    has_soul = any(c.get("key") == "c_soul" for c in state.pack_cards)
    if has_soul and len(state.jokers) >= state.joker_slots:
        soul_victims = [
            v for v in _rank_sellable_victims(state, n_samples=ns)
            if v.rarity < 4 and v.key not in ("j_blueprint", "j_brainstorm") and not _is_ready_invisible(v)
        ]
        if soul_victims:
            next_slot, next_tgt = _next_blind_target(state)
            boss_key = _active_boss_key(state)
            raw_boss_tgt = _raw_boss_target(state)
            gate_tgt = raw_boss_tgt if next_slot == "Boss" else next_tgt
            boss_b = (
                BlindInfo(name=boss_key, key=boss_key, chips_needed=int(raw_boss_tgt), boss=True, disabled=state.has_joker("j_chicot"), debuff={})
                if (next_slot == "Boss" and boss_key)
                else None
            )
            p_cur_next, _, _ = _eval_blind_survival(
                state, gate_tgt, primary_hand, boss_blind=boss_b, n_samples=ns, is_ante8_final=(state.ante == 8 and next_slot == "Boss")
            )
            # Compare against best alternative selectable card in the current pack (e.g., Hermit),
            # never letting Red Card +3 Mult skip block a Legendary Joker!
            best_other_u = u_now
            for oc in state.pack_cards:
                if oc.get("key") == "c_soul":
                    continue
                o_nxt, _, o_ext = _apply_pack_card_to_state(oc, state, primary_hand, dom_suit, ns=ns)
                if o_nxt is not None:
                    best_other_u = max(best_other_u, evaluate_state_utility(o_nxt, n_samples=ns) + o_ext)

            _JFR_SOUL = JOKER_FUTURE_ROLES
            best_soul_pick: Optional[Tuple[float, JokerCard]] = None
            for victim in soul_victims:
                blank_leg = JokerCard(index=victim.index, key="j_perkeo", name="Perkeo", rarity=4, sell_cost=10)
                worst_st = _clone_state_with_mods(
                    state,
                    [blank_leg if j is victim else j for j in state.jokers],
                    money=int(state.money) + int(victim.sell_cost),
                    vouchers=state.vouchers,
                )
                p_worst_next, _, _ = _eval_blind_survival(
                    worst_st, gate_tgt, primary_hand, boss_blind=boss_b, n_samples=ns, is_ante8_final=(state.ante == 8 and next_slot == "Boss")
                )
                legs = [
                    JokerCard(index=victim.index, key="j_triboulet", name="Triboulet", rarity=4, sell_cost=10, ability={"extra": 2}),
                    JokerCard(index=victim.index, key="j_chicot", name="Chicot", rarity=4, sell_cost=10),
                    blank_leg,
                    JokerCard(index=victim.index, key="j_caino", name="Canio", rarity=4, sell_cost=10, ability={"caino_xmult": 1.0, "extra": 1.0}),
                    JokerCard(index=victim.index, key="j_yorick", name="Yorick", rarity=4, sell_cost=10, ability={"x_mult": 1.0}),
                ]
                victim_is_core_xm = (
                    _JFR_SOUL.get(victim.key, (6.0, "util"))[1] in ("xmult", "copier")
                    or victim.edition == "polychrome"
                )
                _csx_soul = _count_strong_xmult
                cur_sxm_soul = _csx_soul(state.jokers, primary_hand, state=state)
                has_copier_zero_xm_soul = (
                    (state.has_joker("j_blueprint") or state.has_joker("j_brainstorm"))
                    and cur_sxm_soul == 0
                )
                rem_mult_soul = sum(
                    1 for jm_s in state.jokers
                    if jm_s is not victim and not jm_s.debuff and not jm_s.hidden and (jm_s.key in _MULT_KEYS or jm_s.edition == "holo")
                )
                zero_xm_redundant_filler_soul = (
                    state.ante <= 5
                    and cur_sxm_soul == 0
                    and not victim_is_core_xm
                    and victim.key != "j_photograph"
                    and (
                        rem_mult_soul >= 1
                        or float(state.hands[primary_hand].mult if primary_hand in state.hands else 2.0) >= 8.0
                    )
                    and int(state.money) + int(victim.sell_cost) + 10 >= 18
                    and p_worst_next >= min(0.20, p_cur_next - 0.10)
                )
                can_liq_soul = (
                    state.ante <= 6
                    and not victim_is_core_xm
                    and int(state.money) + int(victim.sell_cost) + 10 >= (12 if zero_xm_redundant_filler_soul else 16)
                    and (next_slot != "Boss" or p_worst_next >= 0.45 or has_copier_zero_xm_soul or zero_xm_redundant_filler_soul)
                )
                leg_us = []
                for lg in legs:
                    u_lg = evaluate_state_utility(
                        _clone_state_with_mods(
                            state,
                            [lg if j is victim else j for j in state.jokers],
                            money=int(state.money) + int(victim.sell_cost),
                            vouchers=state.vouchers,
                        ),
                        n_samples=ns,
                    )
                    if can_liq_soul:
                        # Option value: a low-tempo Legendary (Perkeo/0-stack Canio) liquidates for +$10 right back in the shop before Boss!
                        u_lg = max(u_lg, u_now - (0.08 if zero_xm_redundant_filler_soul else 0.15))
                    leg_us.append(u_lg)
                avg_u_leg = sum(leg_us) / 5.0
                safe_immediate = (
                    zero_xm_redundant_filler_soul
                    or (
                        (p_worst_next >= (0.45 if has_copier_zero_xm_soul else max(0.75, p_cur_next - 0.06)))
                        if next_slot == "Boss"
                        else (p_worst_next >= max(0.62, p_cur_next - 0.14))
                    )
                    or (p_cur_next < 0.15 and p_worst_next >= p_cur_next - 0.02)
                )
                breaks_baseball = state.has_joker("j_baseball") and victim.rarity == 2 and not victim.debuff
                if (
                    state.ante <= 6
                    and next_slot != "Boss"
                    and not victim_is_core_xm
                    and p_cur_next < 0.70
                    and p_worst_next >= p_cur_next - 0.14
                ):
                    # Behind in A1-A6 Small/Big with a non-xMult filler: 4/5 Legendaries win the run and even Perkeo liquidates for $10!
                    safe_immediate = True
                if victim.debuff and not (state.ante == 8 and boss_key == "bl_final_leaf"):
                    allow_soul_sell = True
                elif breaks_baseball and state.ante >= 6:
                    allow_soul_sell = False
                elif state.ante <= 6 and not victim_is_core_xm and not (state.ante == 6 and int(state.pack_choices_left or 1) <= 1 and p_cur_next >= 0.85):
                    # In 2-pick Mega Arcana/Spectral packs, taking The Soul does NOT forfeit the 2nd card (compare vs u_now, not best_other_u!),
                    # and add a small saturation margin so a high-p8 run still upgrades a non-xMult filler into a Legendary Joker!
                    soul_ref_u = u_now if int(state.pack_choices_left or 1) >= 2 else best_other_u
                    soul_margin = 0.22 if zero_xm_redundant_filler_soul else 0.08
                    allow_soul_sell = safe_immediate and (avg_u_leg + soul_margin > soul_ref_u - 0.02)
                else:
                    soul_ref_u = u_now if int(state.pack_choices_left or 1) >= 2 else best_other_u
                    allow_soul_sell = safe_immediate and (avg_u_leg > soul_ref_u + (0.01 if state.ante <= 6 else 0.03))
                if allow_soul_sell and (best_soul_pick is None or avg_u_leg > best_soul_pick[0]):
                    best_soul_pick = (avg_u_leg, victim)

            if best_soul_pick is not None:
                return ConsumableAction(
                    action="sell_joker",
                    index=best_soul_pick[1].index,
                    reason=f"in-pack sell {best_soul_pick[1].name} for The Soul",
                )

    # 3. Single-card & 2-card Mega Pack (`pack_choices_left >= 2`) sequential optimization on `U(s)`
    _MK_PK, _rh_pk = _MULT_KEYS, _remaining_horizon
    _dev_r_pk, _ = _rh_pk(state)
    _has_vamp_pk = state.has_joker("j_vampire")
    _has_dl_pk = state.has_joker("j_drivers_license")
    _enh_cnt_pk = sum(1 for c in state.full_deck if c.enhancement != "none")
    _has_cat_pk = state.has_joker("j_lucky_cat")
    _has_caino_pk = state.has_joker("j_caino")
    _has_mult_j_pk = any(not j.debuff and not j.hidden and j.key in _MK_PK for j in state.jokers)
    _prim_bm_pk = float(state.hands[primary_hand].mult if primary_hand in state.hands else 2.0)
    _low_mult_early_pk = state.ante <= 2 and not _has_mult_j_pk and _prim_bm_pk <= 4.0

    def _clamp_targeted_deck_delta(card_d: Dict[str, Any], raw_du: float) -> float:
        """Bound 1-2 card deck-mutation butterfly-effect MC noise so minor Tarots never beat Hermit/Temperance/Steel/Glass!"""
        ck_c = str(card_d.get("key") or "")
        if int(card_d.get("min_highlighted") or 0) <= 0:
            return raw_du
        add_cap_c = 2 if int(card_d.get("max_highlighted") or 1) >= 2 else 1
        crosses_dl_16 = _has_dl_pk and _enh_cnt_pk < 16 <= _enh_cnt_pk + add_cap_c
        if (
            (ck_c in ("c_lovers", "c_tower", "c_devil", "c_heirophant", "c_empress", "c_magician", "c_chariot", "c_justice", "c_death", "c_cryptid") or ck_c in SUIT_TAROTS)
            and ((crosses_dl_16 and raw_du >= 0.20) or ((_has_dl_pk or _has_vamp_pk) and raw_du >= 0.25))
        ):
            return raw_du
        if ck_c == "c_lovers":
            lov_syn = _has_vamp_pk or state.has_joker("j_ancient") or state.has_joker("j_flower_pot") or primary_hand == "Flush"
            return max(-0.04, min(0.05 if lov_syn else 0.005, raw_du))
        if ck_c == "c_tower":
            return max(-0.03, min(0.05 if (state.deck == "b_plasma" or _has_vamp_pk) else 0.015, raw_du))
        if ck_c == "c_devil":
            return max(-0.02, min(0.04 if (_dev_r_pk >= 2 or _has_vamp_pk) else 0.012, raw_du))
        if ck_c in ("c_heirophant", "c_empress", "c_magician"):
            hi_cap = 0.11 if (_low_mult_early_pk or _has_vamp_pk or (ck_c == "c_magician" and _has_cat_pk)) else 0.045
            return max(-0.02, min(hi_cap, raw_du))
        if ck_c in SUIT_TAROTS:
            ts_c = SUIT_TAROTS[ck_c]
            s_syn = (
                primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                or state.deck == "b_checkered"
                or (state.has_joker("j_blackboard") and ts_c in ("Spades", "Clubs"))
                or (ts_c == "Hearts" and state.has_joker("j_bloodstone"))
                or (ts_c == "Spades" and state.has_joker("j_arrowhead"))
                or (ts_c == "Clubs" and (state.has_joker("j_onyx_agate") or state.has_joker("j_seeing_double")))
                or (ts_c == "Diamonds" and state.has_joker("j_rough_gem"))
                or (state.has_joker("j_ancient") and str((state.targets or {}).get("ancient_suit") or "") == ts_c)
            )
            return max(-0.02, min(0.12 if s_syn else 0.02, raw_du))
        if ck_c == "c_strength":
            return max(-0.02, min(0.05, raw_du))
        if ck_c == "c_hanged_man":
            return raw_du if _has_caino_pk else max(-0.02, min(0.10, raw_du))
        if ck_c in ("c_trance", "c_deja_vu", "c_medium", "c_talisman", "c_aura"):
            return max(-0.01, min(0.06, raw_du))
        if ck_c in ("c_chariot", "c_justice", "c_death"):
            return max(-0.01, min(0.16, raw_du))
        return raw_du

    single_evals: List[Tuple[float, int, Optional[List[int]], GameState, Dict[str, Any], float, float]] = []
    for card in state.pack_cards:
        idx = int(card.get("index") or 0)
        if idx <= 0:
            continue
        nxt, targets, extra_u = _apply_pack_card_to_state(card, state, primary_hand, dom_suit, ns=ns)
        if nxt is None:
            continue
        u1_raw = evaluate_state_utility(nxt, n_samples=ns)
        cset_p = str(card.get("set") or "")
        if (
            cset_p in ("Default", "Enhanced")
            and extra_u >= 0.04
            and len(state.full_deck) < 58
            and not state.has_joker("j_erosion")
            and not state.has_joker("j_idol")
        ):
            # Clamp single-card CRN shuffle index-shift noise so Glass/Steel/Red/Blue/Purple Seal cards aren't falsely rejected!
            u1_raw = max(u1_raw, u_now - 0.03)
        u1_eff = u_now + _clamp_targeted_deck_delta(card, u1_raw - u_now)
        u1 = u1_eff + extra_u
        single_evals.append((u1, idx, targets, nxt, card, extra_u, u1_raw))

    _stencil_pack_protected = {
        "j_stencil", "j_triboulet", "j_yorick", "j_caino", "j_perkeo", "j_chicot",
        "j_blueprint", "j_brainstorm", "j_cavendish", "j_card_sharp", "j_blackboard",
        "j_duo", "j_hologram", "j_constellation", "j_vampire", "j_campfire", "j_baseball",
        "j_ramen", "j_drivers_license", "j_burglar", "j_mr_bones", "j_stuntman",
        "j_supernova", "j_green_joker", "j_ride_the_bus", "j_trousers", "j_wee", "j_square",
        "j_photograph", "j_hanging_chad", "j_sock_and_buskin", "j_hack", "j_mime",
        "j_bloodstone", "j_ancient", "j_glass", "j_steel_joker", "j_lucky_cat", "j_acrobat",
        "j_tribe", "j_family", "j_order", "j_trio", "j_bull", "j_bootstraps",
    }
    _stencil_pack_econ = {"j_mail", "j_rocket", "j_golden", "j_cloud_9", "j_to_the_moon", "j_trading"}
    if not single_evals:
        if is_buffoon_pack and state.has_joker("j_stencil") and len(state.jokers) >= 2:
            # With Joker Stencil and open slots, still evaluate swapping an existing non-Stencil filler for a pack xMult (e.g. Blackboard)!
            st_best_du = 0.015
            st_best_v: Optional[JokerCard] = None
            st_best_nm = ""
            p_cur_st_pk: Optional[float] = None
            for vj_st in state.jokers:
                vj_st_role = JOKER_FUTURE_ROLES.get(vj_st.key, (6.0, "util"))[1]
                if (
                    vj_st.key in _stencil_pack_protected
                    or (vj_st.key == "j_baron" and _is_active_xmult_joker(vj_st, state=state))
                    or (vj_st.edition in ("polychrome", "holo", "foil") and vj_st_role in ("xmult", "copier", "retrigger", "mult"))
                    or (state.ante <= 4 and vj_st.key in _stencil_pack_econ)
                    or vj_st.eternal
                    or not vj_st.can_sell
                    or vj_st.hidden
                    or vj_st.edition == "negative"
                ):
                    continue
                sold_only_st = _clone_state_with_mods(
                    state, [j for j in state.jokers if j is not vj_st],
                    money=int(state.money) + int(vj_st.sell_cost), vouchers=state.vouchers,
                )
                u_sold_only = evaluate_state_utility(sold_only_st, n_samples=ns)
                st_req_base = max(u_now, u_skip, u_sold_only + 0.015)
                for card_st in state.pack_cards:
                    jc_st = _item_to_joker_card(card_st)
                    if jc_st is None or jc_st.edition == "negative":
                        continue
                    if jc_st.key in EXPIRING_FOOD_KEYS and jc_st.edition != "polychrome":
                        if p_cur_st_pk is None:
                            ns_st_pk, nt_st_pk = _next_blind_target(state)
                            bk_st_pk = _active_boss_key(state)
                            rt_st_pk = _raw_boss_target(state)
                            bb_st_pk = BlindInfo(name=bk_st_pk, key=bk_st_pk, chips_needed=int(rt_st_pk), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if (ns_st_pk == "Boss" and bk_st_pk) else None
                            p_cur_st_pk = _eval_blind_survival(state, rt_st_pk if ns_st_pk == "Boss" else nt_st_pk, primary_hand, boss_blind=bb_st_pk, n_samples=2)[0]
                        if p_cur_st_pk >= 0.72:
                            continue
                    sw_st = _clone_state_with_mods(
                        state, [jc_st if j is vj_st else j for j in state.jokers],
                        money=int(state.money) + int(vj_st.sell_cost), vouchers=state.vouchers,
                    )
                    du_st = evaluate_state_utility(sw_st, n_samples=ns) - st_req_base
                    if du_st > st_best_du:
                        st_best_du = du_st
                        st_best_v = vj_st
                        st_best_nm = jc_st.name or jc_st.key
            if st_best_v is not None:
                return ConsumableAction(
                    action="sell_joker",
                    index=st_best_v.index,
                    reason=f"in-pack Stencil swap sell {st_best_v.name} for {st_best_nm} (dU={st_best_du:+.3f})",
                )
        return ConsumableAction(action="pack_skip", reason="skip pack (no positive option)")

    single_evals.sort(key=lambda x: x[0], reverse=True)
    best_u, best_idx, best_targets, _, _, _, _ = single_evals[0]

    non_neg_j_cnt = sum(1 for j in state.jokers if j.edition != "negative")
    if is_buffoon_pack and state.has_joker("j_stencil") and non_neg_j_cnt >= max(3, state.joker_slots - 1) and len(state.jokers) < state.joker_slots:
        st_floor = max(u_skip, best_u)
        st_best_du2 = 0.018
        st_best_v2: Optional[JokerCard] = None
        st_best_nm2 = ""
        p_cur_st_pk2: Optional[float] = None
        for vj_st in state.jokers:
            vj_st_role = JOKER_FUTURE_ROLES.get(vj_st.key, (6.0, "util"))[1]
            if (
                vj_st.key in _stencil_pack_protected
                or (vj_st.edition in ("polychrome", "holo", "foil") and vj_st_role in ("xmult", "copier", "retrigger", "mult"))
                or (state.ante <= 4 and vj_st.key in _stencil_pack_econ)
                or vj_st.eternal
                or not vj_st.can_sell
                or vj_st.hidden
                or vj_st.edition == "negative"
            ):
                continue
            sold_only_st2 = _clone_state_with_mods(
                state, [j for j in state.jokers if j is not vj_st],
                money=int(state.money) + int(vj_st.sell_cost), vouchers=state.vouchers,
            )
            u_sold_only2 = evaluate_state_utility(sold_only_st2, n_samples=ns)
            st_req_base2 = max(st_floor, u_sold_only2 + 0.015)
            for card_st in state.pack_cards:
                jc_st = _item_to_joker_card(card_st)
                if jc_st is None or jc_st.edition == "negative":
                    continue
                if jc_st.key in EXPIRING_FOOD_KEYS and jc_st.edition != "polychrome":
                    if p_cur_st_pk2 is None:
                        ns_st_pk2, nt_st_pk2 = _next_blind_target(state)
                        bk_st_pk2 = _active_boss_key(state)
                        rt_st_pk2 = _raw_boss_target(state)
                        bb_st_pk2 = BlindInfo(name=bk_st_pk2, key=bk_st_pk2, chips_needed=int(rt_st_pk2), boss=True, disabled=state.has_joker("j_chicot"), debuff={}) if (ns_st_pk2 == "Boss" and bk_st_pk2) else None
                        p_cur_st_pk2 = _eval_blind_survival(state, rt_st_pk2 if ns_st_pk2 == "Boss" else nt_st_pk2, primary_hand, boss_blind=bb_st_pk2, n_samples=2)[0]
                    if p_cur_st_pk2 >= 0.72:
                        continue
                sw_st = _clone_state_with_mods(
                    state, [jc_st if j is vj_st else j for j in state.jokers],
                    money=int(state.money) + int(vj_st.sell_cost), vouchers=state.vouchers,
                )
                du_st = evaluate_state_utility(sw_st, n_samples=ns) - st_req_base2
                if du_st > st_best_du2:
                    st_best_du2 = du_st
                    st_best_v2 = vj_st
                    st_best_nm2 = jc_st.name or jc_st.key
        if st_best_v2 is not None:
            return ConsumableAction(
                action="sell_joker",
                index=st_best_v2.index,
                reason=f"in-pack Stencil swap sell {st_best_v2.name} for {st_best_nm2} (dU={st_best_du2:+.3f})",
            )

    # Mega Pack 2-step sequential lookahead: naturally discovers Chariot -> Death & Hermit -> Fool!
    # On Pick 1 with Red Card, picking a high-value Pick 1 leaves Pick 2 available to skip (+3 Mult),
    # so only compare Pick 1 + Pick 2 against Pick 1 + Skip 2 (never credit immediate pack_skip across both picks).
    if int(state.pack_choices_left or 1) >= 2 and len(state.pack_cards) >= 2:
        best_pair_u = -1e9
        best_pair_first: Optional[Tuple[int, Optional[List[int]], float]] = None
        has_red_card_pk = state.has_joker("j_red_card")
        for u1, idx1, targets1, s1, card1, ext1, u1_raw_s1 in single_evals[:6]:
            rc_du_1 = _eval_red_card_skip_bonus(s1, u1_raw_s1)[0] if has_red_card_pk else 0.0
            # Picking card1 and skipping Pick 2 strictly dominates immediate skip whenever u1 > u_now + 0.005.
            u1_then_skip = (
                max(u1 + rc_du_1, u_skip + (u1 - u_now))
                if (has_red_card_pk and u1 > u_now + 0.005)
                else u1
            )
            if u1_then_skip > best_pair_u:
                best_pair_u = u1_then_skip
                best_pair_first = (idx1, targets1, u1_then_skip)
            for card2 in state.pack_cards:
                idx2 = int(card2.get("index") or 0)
                if idx2 <= 0 or idx2 == idx1:
                    continue
                s12, _, ext2 = _apply_pack_card_to_state(card2, s1, primary_hand, dom_suit, ns=ns)
                if s12 is None:
                    continue
                u12_raw = evaluate_state_utility(s12, n_samples=ns)
                du_step2 = _clamp_targeted_deck_delta(card2, u12_raw - u1_raw_s1)
                u12 = u1 + du_step2 + ext2
                if u12 > best_pair_u + 1e-6:
                    best_pair_u = u12
                    best_pair_first = (idx1, targets1, u12)
        if best_pair_first is not None:
            best_idx, best_targets, best_u = best_pair_first

    if best_u <= u_skip + 0.002:
        if state.has_joker("j_red_card"):
            # Never skip high-impact economy/seal/glass/steel/primary-planet/legendary pack cards for marginal Red Card +3 Mult!
            rc_never_skip = {"c_soul", "c_black_hole", "c_immolate", "c_trance", "c_deja_vu", "c_justice", "c_chariot", "c_death"}
            for u_cand, idx_cand, tgt_cand, _, card_cand, _, _ in single_evals:
                ck_cand = str(card_cand.get("key") or "")
                eff_ck = (state.last_tarot_planet or "") if ck_cand == "c_fool" else ck_cand
                cset_cand = str(card_cand.get("set") or "")
                eff_cset = "Planet" if (ck_cand == "c_fool" and eff_ck in PLANET_HAND_MAP) else cset_cand
                is_big_econ = (
                    (eff_ck == "c_hermit" and int(state.money) >= (5 if int(state.money) < 15 else 6))
                    or (eff_ck == "c_temperance" and sum(j.sell_cost for j in state.jokers) >= 8)
                )
                is_prim_planet = eff_cset == "Planet" and PLANET_HAND_MAP.get(eff_ck) == primary_hand and (rc_cur_m >= 6.0 or state.ante >= 3)
                is_high_std = cset_cand in ("Default", "Enhanced") and (
                    card_cand.get("enhancement") in ("m_glass", "m_steel")
                    or card_cand.get("seal") in ("Blue", "Red", "Purple")
                    or card_cand.get("edition") == "polychrome"
                )
                is_always_take = eff_ck in ("c_soul", "c_black_hole", "c_immolate", "c_trance", "c_deja_vu") or is_big_econ
                is_mid_take = (rc_cur_m >= 6.0 or state.ante >= 3) and (eff_ck in rc_never_skip or is_prim_planet or is_high_std)
                if (is_always_take or is_mid_take) and u_cand > u_now + 0.006:
                    return ConsumableAction(
                        action="pack_select",
                        index=idx_cand,
                        targets=tgt_cand,
                        reason=f"pack select high-value over Red Card idx={idx_cand} (dU={u_cand - u_now:+.3f})",
                    )
        if not state.has_joker("j_red_card"):
            harmless_keys = {
                "c_aura", "c_chariot", "c_devil", "c_empress", "c_heirophant",
                "c_magician", "c_trance", "c_deja_vu", "c_medium", "c_talisman",
                "c_black_hole", "c_hermit", "c_temperance",
            }
            for u_cand, idx_cand, tgt_cand, _, card_cand, _, _ in single_evals:
                ck_cand = str(card_cand.get("key") or "")
                cset_cand = str(card_cand.get("set") or "")
                if cset_cand == "Planet" or ck_cand in harmless_keys or (
                    ck_cand == "c_immolate"
                    and len(state.full_deck) >= 30
                    and int(state.money) < 25
                    and not state.has_joker("j_blue_joker")
                    and not state.has_joker("j_hologram")
                ):
                    return ConsumableAction(
                        action="pack_select",
                        index=idx_cand,
                        targets=tgt_cand,
                        reason=f"pack select non-skip upgrade idx={idx_cand} (dU={u_cand - u_now:+.3f})",
                    )
        return ConsumableAction(action="pack_skip", reason=f"skip pack (best_dU={best_u - u_skip:+.3f})")

    return ConsumableAction(
        action="pack_select",
        index=best_idx,
        targets=best_targets,
        reason=f"pack select idx={best_idx} (dU={best_u - u_now:+.3f})",
    )


def _apply_held_shop_consumable(state: GameState, cons: ConsumableCard, primary_hand: str) -> Optional[GameState]:
    """Simulate using a held non-hand consumable `cons` inside the SHOP."""
    if not cons.can_use:
        return None
    rem_cons = [c for c in state.consumables if c is not cons]
    k = cons.key

    if cons.set == "Planet" and k in PLANET_HAND_MAP:
        if state.has_voucher("v_observatory") and PLANET_HAND_MAP[k] == primary_hand:
            return None
        hname = PLANET_HAND_MAP[k]
        j_list = [copy.copy(j) for j in state.jokers]
        for j in j_list:
            if not j.debuff and j.key == "j_constellation":
                j.ability = copy.deepcopy(j.ability)
                j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10
        nxt = _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers, hand_lv_deltas={hname: 1}, consumables=rem_cons)
        nxt.last_tarot_planet = k
        return nxt

    if k == "c_hermit":
        gain = min(20, max(0, int(state.money)))
        if gain <= 0:
            return None
        nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money) + gain, vouchers=state.vouchers, consumables=rem_cons)
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = "c_hermit"
        return nxt

    if k == "c_temperance":
        sell_sum = min(50, sum(j.sell_cost for j in state.jokers))
        if sell_sum <= 0:
            return None
        nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money) + sell_sum, vouchers=state.vouchers, consumables=rem_cons)
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = "c_temperance"
        return nxt

    if k == "c_fool":
        last_tp = state.last_tarot_planet or ""
        if not last_tp or last_tp == "c_fool":
            return None
        if last_tp == "c_hermit":
            gain = min(20, max(0, int(state.money)))
            nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money) + gain, vouchers=state.vouchers, consumables=rem_cons)
            nxt.tarots_used = int(state.tarots_used) + 2
            return nxt
        if last_tp == "c_temperance":
            sell_sum = min(50, sum(j.sell_cost for j in state.jokers))
            nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money) + sell_sum, vouchers=state.vouchers, consumables=rem_cons)
            nxt.tarots_used = int(state.tarots_used) + 2
            return nxt
        if last_tp in PLANET_HAND_MAP:
            ph_n = PLANET_HAND_MAP[last_tp]
            j_list = [copy.copy(j) for j in state.jokers]
            for j in j_list:
                if not j.debuff and j.key == "j_constellation":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10
            nxt = _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers, hand_lv_deltas={ph_n: 1}, consumables=rem_cons)
            nxt.tarots_used = int(state.tarots_used) + 1
            return nxt
        extra_fool_tarots_sh = {"c_emperor", "c_high_priestess", "c_wheel_of_fortune", "c_judgement", "c_magician"} | set(SUIT_TAROTS.keys())
        if last_tp in _HOLDABLE_TAROTS or last_tp in extra_fool_tarots_sh:
            cc = ConsumableCard(index=len(rem_cons) + 1, key=last_tp, set="Tarot", name=last_tp, sell_cost=1)
            nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money), vouchers=state.vouchers, consumables=rem_cons + [cc])
            nxt.tarots_used = int(state.tarots_used) + 1
            return nxt
        return None

    if k == "c_hex" and should_use_hex(state):
        j_list = [copy.copy(j) for j in state.jokers]
        for j in j_list:
            if j.edition is None:
                j.edition = "polychrome"
                break
        return _clone_state_with_mods(state, j_list, money=int(state.money), vouchers=state.vouchers, consumables=rem_cons)

    if k == "c_immolate" and len(state.full_deck) > 25 and int(state.hand_size or 8) >= 6:
        return _clone_state_with_mods(state, state.jokers, money=int(state.money) + 20, vouchers=state.vouchers, consumables=rem_cons, deck_cards_delta=-5)

    if k == "c_judgement" and len(state.jokers) < state.joker_slots and not state.has_joker("j_stencil"):
        rep_j = JokerCard(index=len(state.jokers) + 1, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 4})
        nxt = _clone_state_with_mods(state, list(state.jokers) + [rep_j], money=int(state.money), vouchers=state.vouchers, consumables=rem_cons)
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = "c_judgement"
        return nxt

    if k in ("c_emperor", "c_high_priestess") and len(rem_cons) < state.consumable_slots:
        spawn_n = min(2, max(1, int(state.consumable_slots) - len(rem_cons)))
        if state.has_joker("j_campfire"):
            j_cf = [copy.copy(j) for j in state.jokers]
            for j in j_cf:
                if not j.debuff and j.key == "j_campfire":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25 * spawn_n
            nxt = _clone_state_with_mods(state, j_cf, money=int(state.money) + spawn_n, vouchers=state.vouchers, consumables=rem_cons)
            nxt.tarots_used = int(state.tarots_used) + 1
            nxt.last_tarot_planet = k
            return nxt
        if k == "c_high_priestess":
            j_list = [copy.copy(j) for j in state.jokers]
            for j in j_list:
                if not j.debuff and j.key == "j_constellation":
                    j.ability = copy.deepcopy(j.ability)
                    j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.10 * spawn_n
            nxt = _clone_state_with_mods(state, j_list, money=int(state.money) + spawn_n, vouchers=state.vouchers, consumables=rem_cons)
            nxt.tarots_used = int(state.tarots_used) + 1
            nxt.last_tarot_planet = k
            return nxt
        cc = ConsumableCard(index=len(rem_cons) + 1, key="c_empress", set="Tarot", name="c_empress", sell_cost=1)
        nxt = _clone_state_with_mods(
            state, state.jokers, money=int(state.money) + max(0, spawn_n - 1), vouchers=state.vouchers, consumables=rem_cons + [cc]
        )
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = k
        return nxt

    if k == "c_wheel_of_fortune" and any(j.edition is None for j in state.jokers):
        nxt = _clone_state_with_mods(state, state.jokers, money=int(state.money), vouchers=state.vouchers, consumables=rem_cons)
        nxt.tarots_used = int(state.tarots_used) + 1
        nxt.last_tarot_planet = "c_wheel_of_fortune"
        return nxt

    return None


def decide_shop_consumable(state: GameState) -> Optional[ConsumableAction]:
    """Unified `U(s)` shop consumable planner with 1-step shelf order lookahead (e.g. Temperance -> Hermit)."""
    if not state.consumables:
        return None

    fast_env = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    ns = 2 if fast_env else 4
    prim_hand, _ = infer_primary_hand_and_suit(state)
    u_now = evaluate_state_utility(state, n_samples=ns)

    perkeo_keep_slot = state.has_joker("j_perkeo") and len(state.consumables) == 1
    perkeo_dup_keys = {
        "c_hermit", "c_temperance", "c_death", "c_hanged_man",
        "c_chariot", "c_justice", "c_trance", "c_deja_vu", "c_cryptid",
    }

    shelf_ops = _build_shelf_ops(state, prim_hand)
    best_act: Optional[ConsumableAction] = None
    best_gain = 0.002
    has_seal_gen = any(
        not hc.hidden and hc.seal in ("Blue", "Purple")
        for hc in state.full_deck
    ) or state.has_joker("j_sixth_sense") or state.has_joker("j_seance") or state.has_joker("j_cartomancer")
    slots_full_cons = len(state.consumables) >= state.consumable_slots
    vagabond_exact_4 = state.has_joker("j_vagabond") and int(state.money) == 4
    vagabond_shop_guard = state.ante < 8 and state.has_joker("j_vagabond") and int(state.money) <= 4

    def _shop_use_bonus(st_b: GameState, c_obj: ConsumableCard, st_a: GameState) -> float:
        b = 0.0
        if c_obj.key == "c_wheel_of_fortune":
            b += 0.035 * min(2.0, float(st_b.probabilities_normal or 1.0))
        elif c_obj.key == "c_high_priestess" and not st_b.has_joker("j_campfire"):
            b += 0.045
        if (
            c_obj.set == "Planet"
            and PLANET_HAND_MAP.get(c_obj.key) in ("High Card", "Pair", "Two Pair", prim_hand)
            and not (st_b.has_joker("j_campfire") and PLANET_HAND_MAP.get(c_obj.key) != prim_hand)
        ):
            b += 0.015
        is_cash_cons = (
            c_obj.key in ("c_hermit", "c_temperance")
            or (c_obj.key == "c_fool" and (st_b.last_tarot_planet or "") in ("c_hermit", "c_temperance"))
        )
        if is_cash_cons and int(st_a.money) > int(st_b.money):
            delta_m = int(st_a.money) - int(st_b.money)
            if not (st_b.has_joker("j_vagabond") and int(st_b.money) <= 4 and delta_m < 10):
                b += (0.14 if int(st_b.ante) >= 8 else 0.08) + 0.004 * float(delta_m)
        return b

    def _is_dead_non_campfire_consumable(c_obj: ConsumableCard) -> Optional[str]:
        k = c_obj.key
        if k == "c_lovers":
            if not (state.has_joker("j_vampire") or state.has_joker("j_ancient") or state.has_joker("j_flower_pot")):
                return "sell dead Lovers to free consumable slot"
            return None
        if k in ("c_ouija", "c_familiar", "c_grim", "c_incantation"):
            return f"sell unplayable Spectral {c_obj.name} to free slot"
        if k == "c_sigil":
            if not (prim_hand == "Flush" and state.ante <= 4 and state.deck != "b_checkered" and not state.has_joker("j_blackboard")):
                return "sell dead Sigil to free slot"
            return None
        if k == "c_ectoplasm":
            ecto_pen = max(1, int(getattr(state, "ecto_minus", 1) or 1))
            min_post_hs = 7 if prim_hand in ("Straight", "Flush", "Full House") else 6
            safe_hand = ecto_pen <= 2 and (int(state.hand_size) - ecto_pen) >= min_post_hs
            has_perm = any(j.edition is None and not j.perishable and j.key not in EXPIRING_FOOD_KEYS for j in state.jokers)
            has_perish = any(j.edition is None and j.perishable for j in state.jokers)
            if not (state.ante >= 4 and len(state.jokers) >= 4 and safe_hand and has_perm and not has_perish) or not c_obj.can_use:
                return "sell unplayable Ectoplasm to free slot"
            return None
        if k == "c_ankh":
            can_ankh = (
                len(state.jokers) == 1
                and len(state.jokers) < state.joker_slots
                and _is_worthy_copy_joker(state.jokers[0], state)
            )
            if not can_ankh:
                return "sell unplayable Ankh to free slot"
            return None
        if k == "c_hex":
            if not should_use_hex(state):
                return "sell unplayable Hex to free slot"
            return None
        if k == "c_wraith":
            if len(state.jokers) >= state.joker_slots or int(state.money) > 6 or (state.has_joker("j_stencil") and len(state.jokers) >= 2):
                return "sell unplayable Wraith to free slot"
            return None
        if k == "c_immolate":
            if (
                len(state.full_deck) <= 25
                or int(state.hand_size or 8) <= 5
                or state.has_joker("j_erosion")
                or state.has_joker("j_blue_joker")
            ):
                return "sell unplayable Immolate to free slot"
            return None
        if k == "c_wheel_of_fortune":
            if not any(j.edition is None for j in state.jokers):
                return "sell dead Wheel of Fortune (all jokers have editions)"
            return None
        if k == "c_judgement":
            if state.has_joker("j_stencil"):
                return "sell Judgement to protect Joker Stencil"
            if len(state.jokers) >= state.joker_slots and (slots_full_cons or has_seal_gen):
                return "sell unplayable Judgement (joker slots full)"
            return None
        if k in SUIT_TAROTS:
            ts = SUIT_TAROTS[k]
            if any(j.key == "j_blackboard" for j in state.jokers) and ts in ("Hearts", "Diamonds"):
                return f"sell Blackboard-bricking {c_obj.name} to free slot"
            if state.deck == "b_checkered" and ts not in ("Spades", "Hearts"):
                return f"sell off-deck {c_obj.name} to free slot"
            if (slots_full_cons or has_seal_gen) and not _has_suit_tarot_synergy(state, ts, prim_hand):
                return f"sell dead suit Tarot {c_obj.name} to free slot"
            return None
        if k == "c_tower":
            if state.has_joker("j_blackboard"):
                return "sell Tower (Blackboard) to free slot"
            if (
                (slots_full_cons or has_seal_gen)
                and not state.has_joker("j_vampire")
                and not state.has_joker("j_stone")
                and state.deck != "b_plasma"
            ):
                return "sell dead Tower to free slot"
            return None
        if (
            c_obj.set == "Planet"
            and PLANET_HAND_MAP.get(k) not in ("High Card", "Pair", "Two Pair", prim_hand)
            and not state.has_voucher("v_observatory")
            and not state.has_joker("j_constellation")
            and slots_full_cons
        ):
            return f"sell off-archetype {c_obj.name} to free slot"
        return None

    for cons in state.consumables:
        if perkeo_keep_slot and not (
            state.has_joker("j_campfire")
            and cons.key not in ("c_hermit", "c_temperance", "c_cryptid", "c_death", "c_justice", "c_chariot")
        ) and (
            cons.key in perkeo_dup_keys
            or (cons.set == "Planet" and PLANET_HAND_MAP.get(cons.key) == prim_hand)
        ):
            continue

        # Candidate A: Use `cons` now (unless a visible shelf purchase FIRST yields strictly higher joint U(s)!)
        cf_sell_off_planet = (
            state.has_joker("j_campfire")
            and cons.set == "Planet"
            and PLANET_HAND_MAP.get(cons.key) != prim_hand
            and not state.has_joker("j_constellation")
            and not state.has_voucher("v_observatory")
        )
        s_use = None if cf_sell_off_planet else _apply_held_shop_consumable(state, cons, prim_hand)
        is_cash_cons_shop = (
            cons.key in ("c_hermit", "c_temperance", "c_immolate")
            or (cons.key == "c_fool" and (state.last_tarot_planet or "") in ("c_hermit", "c_temperance"))
        )
        if s_use is not None and vagabond_shop_guard and is_cash_cons_shop and int(s_use.money) > 4:
            s_use = None
        if s_use is not None:
            use_bonus_a = _shop_use_bonus(state, cons, s_use)
            u_use = evaluate_state_utility(s_use, n_samples=ns) + use_bonus_a

            # Symmetric single-step lookahead against immediate shelf actions (e.g. shelf Temperance/Constellation BEFORE held Hermit/Planet!)
            best_use_then_shelf = u_use
            for op in _build_shelf_ops(s_use, prim_hand):
                s_us = op.apply_fn(s_use)
                if s_us is not None:
                    best_use_then_shelf = max(best_use_then_shelf, evaluate_state_utility(s_us, n_samples=ns) + use_bonus_a)

            defer_for_shelf = False
            for op in shelf_ops:
                s_sh = op.apply_fn(state)
                if s_sh is None:
                    continue
                if (
                    op.item is not None
                    and op.item.key == "v_observatory"
                    and cons.set == "Planet"
                    and PLANET_HAND_MAP.get(cons.key) == prim_hand
                    and evaluate_state_utility(s_sh, n_samples=ns) > best_use_then_shelf + 0.001
                ):
                    defer_for_shelf = True
                    break
                if (
                    op.cand_joker is not None
                    and op.cand_joker.key == "j_perkeo"
                    and len(state.consumables) == 1
                    and (cons.key in perkeo_dup_keys or (cons.set == "Planet" and PLANET_HAND_MAP.get(cons.key) == prim_hand))
                    and evaluate_state_utility(s_sh, n_samples=ns) > best_use_then_shelf + 0.001
                ):
                    defer_for_shelf = True
                    break
                cons_in_sh = next((c for c in s_sh.consumables if c.key == cons.key), None)
                if cons_in_sh is None:
                    continue
                s_su = _apply_held_shop_consumable(s_sh, cons_in_sh, prim_hand)
                if s_su is not None:
                    u_su = evaluate_state_utility(s_su, n_samples=ns) + _shop_use_bonus(s_sh, cons_in_sh, s_su)
                    if u_su > best_use_then_shelf + 0.001:
                        defer_for_shelf = True
                        break

            if not defer_for_shelf and (u_use - u_now) > best_gain:
                best_gain = u_use - u_now
                best_act = ConsumableAction(action="use", index=cons.index, reason=f"use {cons.name} in shop")

        # Candidate B: Sell useless consumable for Campfire (+0.25x) or dead-slot clearance
        never_sell_unused = {"c_justice", "c_chariot", "c_death", "c_hermit", "c_temperance"}
        if cons.can_use and (len(state.consumables) - 1) < state.consumable_slots:
            never_sell_unused.update(("c_emperor", "c_high_priestess"))
        if state.has_joker("j_campfire") and cons.key not in never_sell_unused:
            pl_hand_cf = PLANET_HAND_MAP.get(cons.key) if cons.set == "Planet" else None
            is_core_planet_cf = bool(
                pl_hand_cf
                and (
                    pl_hand_cf == prim_hand
                    or (state.hands.get(pl_hand_cf) is not None and (state.hands[pl_hand_cf].level >= 3 or state.hands[pl_hand_cf].played >= 8))
                )
            )
            protect_blue_seal_pl = (
                is_core_planet_cf
                and state.ante < 8
                and not state.has_voucher("v_observatory")
                and cons.can_use
            )
            if not (state.has_voucher("v_observatory") and cons.set == "Planet" and PLANET_HAND_MAP.get(cons.key) == prim_hand) and not protect_blue_seal_pl:
                rem_c = [c for c in state.consumables if c is not cons]
                j_cf = [copy.copy(j) for j in state.jokers]
                for j in j_cf:
                    if not j.debuff and j.key == "j_campfire":
                        j.ability = copy.deepcopy(j.ability)
                        j.ability["x_mult"] = max(1.0, (_joker_raw_xmult(j) or 1.0)) + 0.25
                s_sell = _clone_state_with_mods(
                    state, j_cf, money=int(state.money) + max(1, int(cons.sell_cost)), vouchers=state.vouchers, consumables=rem_c
                )
                u_sell = evaluate_state_utility(s_sell, n_samples=ns)
                if (u_sell - u_now) > best_gain:
                    best_gain = u_sell - u_now
                    best_act = ConsumableAction(action="sell", index=cons.index, reason=f"sell {cons.name} for Campfire")
        else:
            dead_reason = _is_dead_non_campfire_consumable(cons)
            if dead_reason is not None and not (vagabond_exact_4 and not slots_full_cons):
                rem_c_d = [c for c in state.consumables if c is not cons]
                s_sell_d = _clone_state_with_mods(
                    state, state.jokers, money=int(state.money) + max(1, int(cons.sell_cost)), vouchers=state.vouchers, consumables=rem_c_d
                )
                slot_bonus_d = 0.014 if (slots_full_cons or has_seal_gen) else 0.008
                u_sell_d = evaluate_state_utility(s_sell_d, n_samples=ns) + slot_bonus_d
                if (u_sell_d - u_now) > best_gain:
                    best_gain = u_sell_d - u_now
                    best_act = ConsumableAction(action="sell", index=cons.index, reason=dead_reason)

    if best_act is None:
        avail_cash = int(state.money) - int(state.bankrupt_at)
        key_vouchers_bridge = {
            "v_antimatter", "v_directors_cut", "v_retcon",
            "v_telescope", "v_grabber", "v_nacho_tong",
        }
        best_bridge_du = 0.03
        for cons in state.consumables:
            sell_c = max(1, int(cons.sell_cost))
            if cons.key in ("c_hermit", "c_temperance"):
                continue
            if state.has_voucher("v_observatory") and cons.set == "Planet" and PLANET_HAND_MAP.get(cons.key) == prim_hand:
                continue
            rem_c_br = [c for c in state.consumables if c is not cons]
            for it in state.shop_jokers:
                if it.set != "Joker":
                    continue
                if len(state.jokers) >= state.joker_slots and it.edition != "negative":
                    continue
                role_v, role_nm = JOKER_FUTURE_ROLES.get(it.key, (0.0, "util"))
                is_hi_joker = (
                    it.key in ("j_blueprint", "j_brainstorm")
                    or (role_nm in ("xmult", "copier") and role_v >= 18.0)
                )
                if not is_hi_joker:
                    continue
                cost_it = int(it.cost)
                if not (avail_cash < cost_it <= avail_cash + sell_c):
                    continue
                if cons.key in ("c_justice", "c_trance") and it.key not in ("j_blueprint", "j_brainstorm"):
                    continue
                if vagabond_shop_guard and (int(state.money) + sell_c - cost_it) > 4:
                    continue
                jc_br = _item_to_joker_card(it)
                if jc_br is None:
                    continue
                s_br = _clone_state_with_mods(
                    state,
                    list(state.jokers) + [jc_br],
                    money=int(state.money) + sell_c - cost_it,
                    vouchers=state.vouchers,
                    consumables=rem_c_br,
                )
                du_br = evaluate_state_utility(s_br, n_samples=ns) - u_now
                if du_br > best_bridge_du:
                    best_bridge_du = du_br
                    best_act = ConsumableAction(
                        action="sell",
                        index=cons.index,
                        reason=f"sell {cons.name} (+${sell_c}) to afford {it.name} (dU={du_br:+.3f})",
                    )
            for v in state.shop_vouchers:
                if v.key in state.vouchers or v.key not in key_vouchers_bridge:
                    continue
                cost_v = int(v.cost)
                v_cash_base = int(state.money) if state.ante < 8 else avail_cash
                if not (v_cash_base < cost_v <= v_cash_base + sell_c):
                    continue
                if cons.key in ("c_justice", "c_trance") and v.key not in ("v_antimatter", "v_directors_cut"):
                    continue
                if vagabond_shop_guard and (int(state.money) + sell_c - cost_v) > 4:
                    continue
                s_br_v = _clone_state_with_mods(
                    state,
                    state.jokers,
                    money=int(state.money) + sell_c - cost_v,
                    vouchers=list(state.vouchers) + [v.key],
                    consumables=rem_c_br,
                )
                du_br_v = evaluate_state_utility(s_br_v, n_samples=ns) - u_now
                if du_br_v > best_bridge_du:
                    best_bridge_du = du_br_v
                    best_act = ConsumableAction(
                        action="sell",
                        index=cons.index,
                        reason=f"sell {cons.name} (+${sell_c}) to afford {v.name} (dU={du_br_v:+.3f})",
                    )

    return best_act
