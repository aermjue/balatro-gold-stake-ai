"""V4 Tactical in-round solver: deterministic lethal check + Whole-Blind CRN Rollout."""
from __future__ import annotations

import copy
import itertools
import math
import os
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from balatro_ai.engine.cards import GameState, JokerCard, PlayingCard
from balatro_ai.engine.joker_metadata import (
    CRIMSON_ZERO_SCORING_KEYS,
    JOKER_FUTURE_ROLES,
    NON_SCORING_EARLY_JOKERS,
)
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import ScoreResult, score_hand
from balatro_ai.solver.archetype import infer_primary_hand_and_suit
from balatro_ai.solver.hand_candidates import (
    _NON_SCORING_EARLY_JOKERS,
    _best_eye_cycle_play,
    _candidate_discards,
    _consumable_slots_rem,
    _effective_eval_state,
    _expected_lucky_cat_xmult_gain,
    _fast_best_play_on_sim_hand,
    _has_live_mark_face_synergy,
    _is_worthy_dna_clone,
    _keep_value,
    _lethal_side_value,
    _marginal_dollar_mult,
    _marginal_hand_cost,
    _ox_target_hand,
    _quick_best_hand_score,
    _rtb_hidden_face_prob,
    _run_horizon_factor,
    _screen_candidate_plays,
    _should_protect_obelisk,
    _subset_obeys_forced,
    _unknown_mark_face_pool,
)
from balatro_ai.solver.hand_rollout import (
    _build_crn_shuffles,
    _estimate_discard_ev,
    _evaluate_discard_stats,
    _pack_crn_shuffles,
    _rollout_remaining_blind,
    _sample_rollout_score,
)
from balatro_ai.solver.joker_order import (
    _count_joker_key_copies,
    _is_end_round_live_joker,
    _resolve_order_target_1b,
    choose_discard_joker_order,
    fast_scoring_joker_order,
    optimize_lethal_joker_order,
    optimize_play_and_joker_order,
    stalling_joker_order,
    utility_joker_order,
)


@dataclass
class HandDecision:
    action: str  # "play" or "discard"
    card_indices: List[int]  # 1-based indices into state.hand (left-to-right order for play)
    joker_order: Optional[List[int]] = None
    expected_score: float = 0.0
    hand_name: str = ""
    reason: str = ""


last_rollout_k: int = 0


def _select_stage2_rollout_k(
    eval_state: GameState,
    stage1_cps: List[float],
    *,
    has_competing_disc: bool = False,
    has_competing_stall: bool = False,
) -> int:
    """Return Stage-2 CRN sample count (24 or 32) when adaptive precision triggers, else 0."""
    boss_active = eval_state.effective_blind_active()
    uncertain = any(0.02 < cp < 0.99 for cp in stage1_cps)
    if has_competing_disc:
        return 32
    if has_competing_stall:
        if boss_active or uncertain or eval_state.discards_left > 0 or len(eval_state.remaining_deck) > 8:
            return 32
        return 24
    if eval_state.hands_left <= 2 or boss_active or uncertain:
        return 32 if (eval_state.hands_left <= 1 or boss_active) else 24
    return 0


def _is_guarded_sub10_high_card(
    eval_state: GameState,
    opt_cards: List[PlayingCard],
    opt_res: ScoreResult,
    clear_p: float,
    remaining: float,
    primary_hand: str,
    max_non_hc_exp: float,
    *,
    has_draw_pool: bool,
) -> bool:
    """Guard against premature visible High Card plays scoring <10% of remaining when discards remain."""
    if eval_state.discards_left <= 0 or not has_draw_pool:
        return False
    if any(c.hidden for c in opt_cards) or opt_res.debuffed_hand:
        return False
    if opt_res.hand_name != "High Card" or opt_res.expected_score >= remaining * 0.10:
        return False

    boss_active = eval_state.effective_blind_active()
    bname = eval_state.blind.name if boss_active else ""
    bkey = eval_state.blind.key if boss_active else ""
    is_mouth = bkey == "bl_mouth" or bname == "The Mouth"
    is_eye = bkey == "bl_eye" or bname == "The Eye"
    is_crimson = boss_active and (bkey == "bl_final_heart" or bname == "Crimson Heart")

    if is_crimson and eval_state.hands_left >= 2:
        return False

    has_rtb = eval_state.has_joker("j_ride_the_bus")
    if (
        primary_hand == "High Card"
        and eval_state.hands_left >= 2
        and clear_p >= 0.99
        and not (has_rtb and opt_res.resets_ride_the_bus)
    ):
        return False

    if is_mouth:
        if eval_state.blind.only_hand == "High Card":
            return False
        if eval_state.blind.only_hand is None and primary_hand == "High Card" and clear_p >= 0.95:
            return False

    if (
        eval_state.hands_played == 0
        and len(opt_cards) == 1
        and eval_state.has_joker("j_dna")
        and _is_worthy_dna_clone(opt_cards[0], eval_state)
        and (clear_p >= 0.90 or not boss_active)
    ):
        return False

    if (
        eval_state.hands_played == 0
        and len(opt_cards) == 1
        and not opt_cards[0].is_stone
        and opt_cards[0].rank_id == 6
        and eval_state.has_joker("j_sixth_sense")
        and len(eval_state.consumables) < eval_state.consumable_slots
        and clear_p >= 0.90
        and not boss_active
    ):
        return False

    hc_info = eval_state.hands.get("High Card")
    if (
        eval_state.has_joker("j_card_sharp")
        and eval_state.hands_left >= 2
        and primary_hand == "High Card"
        and not is_eye
        and (hc_info is None or hc_info.played_this_round == 0)
        and clear_p >= 0.95
    ):
        return False

    if (
        is_eye
        and eval_state.hands_left >= 2
        and (
            eval_state.has_joker("j_acrobat")
            or eval_state.has_joker("j_dusk")
            or (clear_p >= 0.99 and (primary_hand == "High Card" or max_non_hc_exp >= remaining * 0.45))
        )
    ):
        return False

    if (
        eval_state.hands_left >= 3
        and clear_p >= 0.99
        and not (has_rtb and opt_res.resets_ride_the_bus)
        and (primary_hand == "High Card" or max_non_hc_exp >= remaining * 0.45)
        and (
            eval_state.has_joker("j_space")
            or eval_state.has_joker("j_green_joker")
            or eval_state.has_joker("j_supernova")
            or has_rtb
            or (eval_state.has_joker("j_square") and len(opt_cards) == 4)
        )
    ):
        return False

    return True


def _best_safe_mime_joker_order(
    eval_state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    cur_j_order: Optional[List[int]],
    cur_res: ScoreResult,
    remaining: float,
    primary_hand: str,
    *,
    acorn_hidden: bool,
    is_ante8_final: bool,
    shadow_weights: Optional[Dict[str, float]] = None,
) -> Optional[Tuple[List[int], ScoreResult]]:
    """Backward-compatible wrapper delegating to `optimize_lethal_joker_order`."""
    return optimize_lethal_joker_order(
        eval_state, played, held, cur_j_order, cur_res, remaining, primary_hand,
        acorn_hidden=acorn_hidden, is_ante8_final=is_ante8_final, shadow_weights=shadow_weights,
    )


def _find_burnt_discard_subset(
    eval_state: GameState,
    pool_idxs: List[int],
    target_hand: str,
) -> Optional[Tuple[int, ...]]:
    """Find lowest-keep-value subset of `pool_idxs` evaluating to `target_hand` (all 6 primary hands)."""
    hand = eval_state.hand
    vis = [i for i in pool_idxs if not hand[i].hidden]
    if not vis:
        return None
    ff = eval_state.has_joker("j_four_fingers")
    sc = eval_state.has_joker("j_shortcut")
    sm = eval_state.has_joker("j_smeared")
    sp = eval_state.has_joker("j_splash")
    kv = {i: _keep_value(hand[i], eval_state) for i in vis}

    def _eval_name(idxs: Tuple[int, ...]) -> str:
        return evaluate_poker_hand([hand[i] for i in idxs], ff, sc, sm, sp)[0]

    if target_hand == "High Card":
        best_i = min(vis, key=lambda i: (kv[i], hand[i].base_chips))
        return (best_i,)

    by_rank: Dict[int, List[int]] = {}
    for i in vis:
        if not hand[i].is_stone:
            by_rank.setdefault(hand[i].rank_id, []).append(i)
    for r_list in by_rank.values():
        r_list.sort(key=lambda i: (kv[i], hand[i].base_chips))

    if target_hand == "Pair":
        best_pr: Optional[Tuple[float, Tuple[int, ...]]] = None
        for r_list in by_rank.values():
            if len(r_list) >= 2:
                cand = (r_list[0], r_list[1])
                if _eval_name(cand) == "Pair":
                    cost = kv[cand[0]] + kv[cand[1]]
                    if best_pr is None or cost < best_pr[0]:
                        best_pr = (cost, cand)
        return best_pr[1] if best_pr is not None else None

    if target_hand == "Two Pair":
        pair_ranks = [
            (kv[r_list[0]] + kv[r_list[1]], (r_list[0], r_list[1]))
            for r_list in by_rank.values()
            if len(r_list) >= 2
        ]
        pair_ranks.sort(key=lambda x: x[0])
        if len(pair_ranks) >= 2:
            cand = tuple(sorted(pair_ranks[0][1] + pair_ranks[1][1]))
            if _eval_name(cand) == "Two Pair":
                return cand
        return None

    if target_hand == "Three of a Kind":
        best_3: Optional[Tuple[float, Tuple[int, ...]]] = None
        for r_list in by_rank.values():
            if len(r_list) >= 3:
                cand = (r_list[0], r_list[1], r_list[2])
                if _eval_name(cand) == "Three of a Kind":
                    cost = kv[cand[0]] + kv[cand[1]] + kv[cand[2]]
                    if best_3 is None or cost < best_3[0]:
                        best_3 = (cost, cand)
        return best_3[1] if best_3 is not None else None

    if target_hand == "Flush":
        need_fl = 4 if ff else 5
        best_fl: Optional[Tuple[float, Tuple[int, ...]]] = None
        for suit in ("Spades", "Hearts", "Clubs", "Diamonds"):
            s_cards = sorted(
                (i for i in vis if hand[i].is_suit(suit, smeared=sm, ignore_debuff=True)),
                key=lambda i: (kv[i], hand[i].base_chips),
            )
            if len(s_cards) < need_fl:
                continue
            cand = tuple(sorted(s_cards[:need_fl]))
            hname = _eval_name(cand)
            if hname != "Flush" and len(s_cards) > need_fl:
                for alt_c in itertools.combinations(s_cards[:min(len(s_cards), 7)], need_fl):
                    if _eval_name(alt_c) == "Flush":
                        cand = tuple(sorted(alt_c))
                        hname = "Flush"
                        break
            if hname == "Flush":
                cost = sum(kv[i] for i in cand)
                if best_fl is None or cost < best_fl[0]:
                    best_fl = (cost, cand)
        return best_fl[1] if best_fl is not None else None

    if target_hand == "Straight":
        need_st = 4 if ff else 5
        rank_map: Dict[int, List[int]] = {rk: list(lst) for rk, lst in by_rank.items()}
        if 14 in rank_map:
            rank_map[1] = list(rank_map[14])
        avail_rks = sorted(rank_map.keys())
        best_st: Optional[Tuple[float, Tuple[int, ...]]] = None
        if len(avail_rks) >= need_st:
            windows: List[Tuple[int, ...]] = []
            if not sc:
                for start_r in range(1, 15 - need_st + 1):
                    w = tuple(range(start_r, start_r + need_st))
                    if all(r in rank_map for r in w):
                        windows.append(w)
            else:
                for w in itertools.combinations(avail_rks, need_st):
                    if 1 in w and 14 in w:
                        continue
                    if all(w[k + 1] - w[k] <= 2 for k in range(need_st - 1)):
                        windows.append(w)
            for w in windows:
                cand_list = [rank_map[r][0] for r in w]
                cand = tuple(sorted(cand_list))
                hname = _eval_name(cand)
                if hname != "Straight":
                    # Try swapping one duplicate-rank card to avoid accidental Straight Flush
                    for pos_w, rw in enumerate(w):
                        if len(rank_map[rw]) > 1:
                            for alt_i in rank_map[rw][1:]:
                                alt_list = list(cand_list)
                                alt_list[pos_w] = alt_i
                                alt_t = tuple(sorted(alt_list))
                                if _eval_name(alt_t) == "Straight":
                                    cand = alt_t
                                    hname = "Straight"
                                    break
                        if hname == "Straight":
                            break
                if hname == "Straight":
                    cost = sum(kv[i] for i in cand)
                    if best_st is None or cost < best_st[0]:
                        best_st = (cost, cand)
        return best_st[1] if best_st is not None else None

    return None


def solve_hand(state: GameState, shadow_weights: Optional[Dict[str, float]] = None) -> HandDecision:
    """Choose optimal Play or Discard action via deterministic lethal fast-path + Whole-Blind CRN Rollout."""
    global last_rollout_k
    last_rollout_k = 0
    eval_state, acorn_hidden = _effective_eval_state(state)
    acorn_assns = getattr(state, "acorn_assignments", None) or []
    acorn_unique = (
        acorn_hidden
        and len(acorn_assns) == 1
        and len(acorn_assns[0]) == len(state.jokers)
    )
    acorn_reorder_locked = acorn_hidden and not acorn_unique
    remaining = max(1.0, float(eval_state.blind.chips_needed) - float(eval_state.chips))
    primary_hand, _ = infer_primary_hand_and_suit(eval_state)

    plays = _screen_candidate_plays(eval_state, remaining, primary_hand, acorn_hidden=acorn_reorder_locked)
    if not plays:
        return HandDecision(action="play", card_indices=[1], reason="fallback")

    card_to_hand_idx = {id(c): c.index for c in eval_state.hand}
    smeared_active = eval_state.has_joker("j_smeared")
    has_red_in_deck = any(
        not c.hidden
        and not (c.is_suit("Clubs", smeared=smeared_active, ignore_debuff=True) or c.is_suit("Spades", smeared=smeared_active, ignore_debuff=True))
        for c in eval_state.remaining_deck
    )
    red_dummy = PlayingCard(index=999, rank="2", rank_id=2, suit="Hearts", base_chips=2)
    bb_draw_hazard = has_red_in_deck or (
        eval_state.effective_blind_active() and eval_state.blind.name in ("The Wheel", "The Mark")
    )
    rf_debuff = any(c.debuff and not c.is_stone for c in eval_state.remaining_deck) or (
        not eval_state.remaining_deck
        and not eval_state.full_deck
        and eval_state.effective_blind_active()
        and eval_state.blind.key in ("bl_head", "bl_goad", "bl_window", "bl_club", "bl_plant", "bl_pillar", "bl_final_leaf")
    )
    rf_dummy = PlayingCard(index=998, rank="2", rank_id=2, suit="Spades", base_chips=2, debuff=rf_debuff)
    rf_draw_hazard = bool(eval_state.remaining_deck or not eval_state.full_deck) or (
        eval_state.effective_blind_active() and eval_state.blind.name in ("The Wheel", "The Mark")
    )

    # --- Phase 1: Guaranteed 1-Hand Lethal Fast Path ---
    has_acorn_assns = acorn_hidden and bool(acorn_assns) and len(acorn_assns[0]) == len(state.jokers)
    is_ante8_final = (eval_state.ante == 8 and eval_state.blind.boss)
    if is_ante8_final:
        shadow_weights = None
    has_rtb_hid_l = eval_state.has_joker("j_ride_the_bus") and any(c.hidden for c in eval_state.hand) and (eval_state.discards_left > 0 or eval_state.hands_left > 1)
    protect_ob_lethal = (
        not is_ante8_final
        and _should_protect_obelisk(eval_state)
        and (eval_state.hands_left >= 2 or eval_state.discards_left > 0)
    )
    rtb_mult_l = sum(
        float(j.ability.get("mult", 0) or 0)
        for j in eval_state.jokers
        if not j.debuff and not j.hidden and j.key == "j_ride_the_bus"
    )
    protect_rtb_lethal = (
        not is_ante8_final
        and rtb_mult_l >= 18.0
        and eval_state.hands_left >= 2
    )
    lethal_plays = [
        p for p in plays
        if not p[3].debuffed_hand
        and p[3].min_score >= remaining
        and not (has_rtb_hid_l and not p[3].resets_ride_the_bus and _rtb_hidden_face_prob(eval_state, p[1], p[3]) > 0.0)
        and not (protect_ob_lethal and p[3].resets_obelisk)
        and not (protect_rtb_lethal and p[3].resets_ride_the_bus)
    ]
    if acorn_reorder_locked and has_acorn_assns and lethal_plays:
        dedup_assns: List[List[JokerCard]] = []
        seen_assn_keys: set[Tuple[Tuple[str, Optional[str], bool], ...]] = set()
        for assn in acorn_assns:
            synced_a: List[JokerCard] = []
            sig_list: List[Tuple[str, Optional[str], bool]] = []
            for pos_a, kj_a in enumerate(assn):
                jc_a = copy.copy(kj_a)
                jc_a.hidden = False
                jc_a.debuff = bool(state.jokers[pos_a].debuff)
                jc_a.ability = dict(kj_a.ability) if isinstance(kj_a.ability, dict) else {}
                synced_a.append(jc_a)
                sig_list.append((jc_a.key, jc_a.edition, jc_a.debuff))
            sig_t = tuple(sig_list)
            if sig_t not in seen_assn_keys:
                seen_assn_keys.add(sig_t)
                dedup_assns.append(synced_a)

        verified_acorn_lethal: List[Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]] = []
        for p_cand in lethal_plays:
            p_set_a = set(p_cand[0])
            held_a = [eval_state.hand[i] for i in range(len(eval_state.hand)) if i not in p_set_a]
            worst_min_a = p_cand[3].min_score
            all_ok = True
            for synced_a in dedup_assns:
                res_a = score_hand(eval_state, p_cand[1], held_a, synced_a)
                if res_a.debuffed_hand or res_a.min_score < remaining:
                    all_ok = False
                    break
                if res_a.min_score < worst_min_a:
                    worst_min_a = res_a.min_score
            if all_ok:
                verified_acorn_lethal.append(p_cand)
        lethal_plays = verified_acorn_lethal

    mr_bones_a8_win = (
        eval_state.has_joker("j_mr_bones")
        and eval_state.ante == 8
        and eval_state.blind.boss
        and ((eval_state.blind.key != "bl_final_heart" and eval_state.blind.name != "Crimson Heart") or eval_state.hands_left == 1)
    )
    if not lethal_plays and mr_bones_a8_win and not acorn_reorder_locked:
        bones_rem_a8 = float(math.ceil(float(eval_state.blind.chips_needed) * 0.25)) - float(eval_state.chips)
        if bones_rem_a8 <= 0.0:
            best_win_p = max(plays, key=lambda p: (0 if p[3].debuffed_hand else 1, p[3].expected_score))
            return HandDecision(
                action="play",
                card_indices=[card_to_hand_idx[id(c)] for c in best_win_p[1]],
                joker_order=best_win_p[2],
                expected_score=best_win_p[3].expected_score,
                hand_name=best_win_p[3].hand_name,
                reason=f"mr_bones_win_locked ({best_win_p[3].hand_name} exp={best_win_p[3].expected_score:.0f})",
            )
        bones_lethal = [p for p in plays if not p[3].debuffed_hand and p[3].min_score >= bones_rem_a8]
        if bones_lethal:
            best_b_p = max(bones_lethal, key=lambda p: p[3].expected_score)
            return HandDecision(
                action="play",
                card_indices=[card_to_hand_idx[id(c)] for c in best_b_p[1]],
                joker_order=best_b_p[2],
                expected_score=best_b_p[3].expected_score,
                hand_name=best_b_p[3].hand_name,
                reason=f"mr_bones_win ({best_b_p[3].hand_name} min={best_b_p[3].min_score} >= {int(bones_rem_a8)})",
            )
    if lethal_plays and (not acorn_reorder_locked or has_acorn_assns):
        lethal_plays.sort(
            key=lambda p: (
                round(
                    _lethal_side_value(
                        eval_state,
                        p[1],
                        [eval_state.hand[i] for i in range(len(eval_state.hand)) if i not in set(p[0])],
                        p[3],
                        primary_hand,
                        jokers_override=([eval_state.jokers[idx - 1] for idx in p[2]] if p[2] else None),
                        shadow_weights=shadow_weights,
                    ),
                    2,
                ),
                1 if (not protect_ob_lethal and p[3].hand_name == primary_hand) else 0,
                -len(p[1]),
                p[3].expected_score,
            ),
            reverse=True,
        )
        best_idxs, best_cards, best_j_order, best_res = lethal_plays[0]
        best_play_indices = [card_to_hand_idx[id(c)] for c in best_cards]
        if acorn_reorder_locked:
            return HandDecision(
                action="play",
                card_indices=best_play_indices,
                joker_order=None,
                expected_score=best_res.expected_score,
                hand_name=best_res.hand_name,
                reason=f"lethal ({best_res.hand_name} min={best_res.min_score} >= {int(remaining)})",
            )
        opt_sim_jokers = (
            [eval_state.jokers[i - 1] for i in best_j_order]
            if best_j_order
            else fast_scoring_joker_order(eval_state)
        )
        best_set = set(best_idxs)

        # 1a + 1b. Unified Pre-Lethal Discard Extraction (Burnt, Trading+Caino/Glass, Faceless, Mail/Purple/Castle/Yorick, Dig)
        has_live_yorick = any(not j.debuff and not j.hidden and j.key == "j_yorick" for j in eval_state.jokers)
        has_live_ramen = eval_state.has_joker("j_ramen")
        min_ramen_xm = min(
            (float(j.ability.get("x_mult", 2.0)) for j in eval_state.jokers if not j.debuff and not j.hidden and j.key == "j_ramen"),
            default=2.0,
        )
        if (
            not is_ante8_final
            and eval_state.discards_left > 0
            and not any(c.forced_selection for c in eval_state.hand)
            and not (eval_state.effective_blind_active() and eval_state.blind.name == "The Mark" and eval_state.has_joker("j_ride_the_bus"))
        ):
            hr_1b = _run_horizon_factor(eval_state)
            lam_1b = _marginal_dollar_mult(eval_state)
            sw_1b = shadow_weights
            if sw_1b is not None:
                lam_1b_eff = 1.0
                blue_1b_w = float(sw_1b["blue_seal_val"]) if "blue_seal_val" in sw_1b else (6.0 * hr_1b)
                gold_1b_w = float(sw_1b["gold_card_val"]) if "gold_card_val" in sw_1b else (3.0 * lam_1b)
                purp_1b_w = float(sw_1b["purple_seal_val"]) if "purple_seal_val" in sw_1b else (4.2 * hr_1b)
                mult_1b_w = float(sw_1b["mult_val"]) if "mult_val" in sw_1b else (1.85 * hr_1b)
                chips_1b_w = float(sw_1b["chips_val"]) if "chips_val" in sw_1b else (0.36 * hr_1b)
                xmult_1b_w = float(sw_1b["xmult_val"]) if "xmult_val" in sw_1b else (28.0 * hr_1b)
                trim_1b_w = float(sw_1b["deck_trim_val"]) if "deck_trim_val" in sw_1b else (1.5 * hr_1b)
            else:
                lam_1b_eff = lam_1b
                blue_1b_w = 6.0 * hr_1b
                gold_1b_w = 3.0 * lam_1b
                purp_1b_w = 4.2 * hr_1b
                mult_1b_w = 1.85 * hr_1b
                chips_1b_w = 0.36 * hr_1b
                xmult_1b_w = 28.0 * hr_1b
                trim_1b_w = 1.5 * hr_1b
            c_slots_rem_1b = _consumable_slots_rem(eval_state)
            ramen_strict_1b = has_live_ramen and not has_live_yorick
            pareid_d = eval_state.has_joker("j_pareidolia")
            is_serpent_1b = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_serpent" or eval_state.blind.name == "The Serpent")
            n_green_1b = sum(1 for j in eval_state.jokers if not j.debuff and not j.hidden and j.key == "j_green_joker")
            has_dg_1b = eval_state.has_joker("j_delayed_grat") and eval_state.discards_used == 0
            n_ramen_1b = sum(1 for j in eval_state.jokers if not j.debuff and not j.hidden and j.key == "j_ramen")
            n_caino_1b = sum(1 for j in eval_state.jokers if not j.debuff and not j.hidden and j.key == "j_caino")
            n_glass_j_1b = sum(1 for j in eval_state.jokers if not j.debuff and not j.hidden and j.key == "j_glass")
            has_live_caino_1b = n_caino_1b > 0
            has_live_glass_j_1b = n_glass_j_1b > 0
            ff_1b = eval_state.has_joker("j_four_fingers")
            sc_1b = eval_state.has_joker("j_shortcut")
            sm_1b = eval_state.has_joker("j_smeared")
            sp_1b = eval_state.has_joker("j_splash")
            has_burnt_1b = eval_state.has_joker("j_burnt") and eval_state.discards_used == 0 and bool(eval_state.remaining_deck)
            target_burnt = "Flush" if (eval_state.deck == "b_checkered" and primary_hand == "Flush") else primary_hand
            mail_target = (eval_state.targets or {}).get("mail_rank") if eval_state.has_joker("j_mail") else None
            castle_suit = (eval_state.targets or {}).get("castle_suit") if eval_state.has_joker("j_castle") else None
            cas_mod_1b = sum(
                float((j.ability.get("extra") or {}).get("chip_mod", 3.0) if isinstance(j.ability.get("extra"), dict) else 3.0)
                for j in eval_state.jokers
                if not j.debuff and not j.hidden and j.key == "j_castle"
            )
            n_yor_1b = sum(1 for j in eval_state.jokers if not j.debuff and not j.hidden and j.key == "j_yorick")
            mime_reps_1b = _count_joker_key_copies(opt_sim_jokers, "j_mime", exclude_expiring=True)

            def _c_disc_1b(n_cards: int) -> float:
                c = 0.0
                if n_green_1b > 0:
                    c += (mult_1b_w if sw_1b is not None else (1.85 * hr_1b)) * float(n_green_1b)
                if has_dg_1b:
                    c += 2.0 * float(eval_state.discards_left) * lam_1b_eff
                if n_ramen_1b > 0:
                    c += 0.01 * float(n_cards) * (xmult_1b_w if sw_1b is not None else (25.0 * hr_1b)) * float(n_ramen_1b)
                if eval_state.deck == "b_green":
                    c += 1.0 * lam_1b_eff
                return c

            def _safe_discard_keeps_lethal_for(
                disc_idxs: List[int],
                play_t: Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult],
            ) -> bool:
                if not disc_idxs or len(disc_idxs) > 5:
                    return False
                if has_live_ramen and (min_ramen_xm - 0.01 * len(disc_idxs) <= 1.05):
                    return False
                p_set_chk = set(play_t[0])
                d_s = set(disc_idxs)
                if not d_s.isdisjoint(p_set_chk):
                    return False
                kept_h_chk = [eval_state.hand[i] for i in range(len(eval_state.hand)) if i not in p_set_chk and i not in d_s]
                if eval_state.has_joker("j_blackboard") and bb_draw_hazard:
                    kept_h_chk = kept_h_chk + [red_dummy]
                if eval_state.has_joker("j_raised_fist") and rf_draw_hazard:
                    kept_h_chk = kept_h_chk + [rf_dummy]
                st_chk = copy.copy(eval_state)
                st_chk.discards_left = max(0, eval_state.discards_left - 1)
                n_dr = 3 if is_serpent_1b else len(disc_idxs)
                if eval_state.remaining_deck:
                    st_chk.remaining_deck = eval_state.remaining_deck[min(len(eval_state.remaining_deck), n_dr):]
                base_j_chk = (
                    [eval_state.jokers[idx - 1] for idx in play_t[2]]
                    if play_t[2]
                    else opt_sim_jokers
                )
                j_chk_list = [copy.copy(j) for j in base_j_chk]
                for jc_k in j_chk_list:
                    jc_k.ability = dict(jc_k.ability)
                    if not jc_k.debuff and not jc_k.hidden:
                        if jc_k.key == "j_green_joker":
                            jc_k.ability["mult"] = max(0.0, float(jc_k.ability.get("mult", 0.0)) - 1.0)
                        elif jc_k.key == "j_ramen":
                            jc_k.ability["x_mult"] = max(1.0, float(jc_k.ability.get("x_mult", 2.0)) - 0.01 * len(disc_idxs))
                st_chk.jokers = j_chk_list
                res_chk = score_hand(st_chk, play_t[1], kept_h_chk, j_chk_list)
                return (not res_chk.debuffed_hand) and (res_chk.min_score >= remaining)

            def _safe_discard_keeps_lethal(disc_idxs: List[int]) -> bool:
                return _safe_discard_keeps_lethal_for(disc_idxs, lethal_plays[0])

            def _is_trading_card_destroy_safe(c_tc: PlayingCard) -> bool:
                if c_tc.hidden:
                    return False
                if c_tc.seal is not None or c_tc.edition is not None:
                    return False
                if has_live_caino_1b and c_tc.is_face(pareidolia=pareid_d, ignore_debuff=True) and not c_tc.is_steel:
                    return True
                if has_live_glass_j_1b and c_tc.is_glass:
                    return True
                return c_tc.enhancement == "none" and _keep_value(c_tc, eval_state) <= 2.0

            has_baron_b1 = eval_state.has_joker("j_baron")
            has_stm_b1 = eval_state.has_joker("j_shoot_the_moon")

            def _is_burnt_protected(idx_b: int) -> bool:
                cb = eval_state.hand[idx_b]
                if cb.hidden:
                    return False
                if not cb.debuff and cb.seal == "Blue":
                    return True
                if not cb.debuff and (
                    cb.is_steel or cb.is_gold
                    or (not cb.is_stone and not cb.is_glass and ((has_baron_b1 and cb.rank_id == 13) or (has_stm_b1 and cb.rank_id == 12)))
                ):
                    return True
                return False

            # Collect candidate discards: (disc_idxs, check_play_tuple, reason_str, allow_dig_ev)
            cand_1ab: List[Tuple[List[int], Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult], str, bool]] = []
            seen_1ab: set[Tuple[int, ...]] = set()

            def _push_1ab(
                idxs: List[int],
                play_t: Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult],
                reason_s: str,
                allow_dig_ev: bool = True,
            ) -> None:
                if not idxs or len(idxs) > 5:
                    return
                key_t = tuple(sorted(set(idxs)))
                if not key_t or len(key_t) > 5 or key_t in seen_1ab:
                    return
                if not _safe_discard_keeps_lethal_for(list(key_t), play_t):
                    return
                seen_1ab.add(key_t)
                cand_1ab.append((list(key_t), play_t, reason_s, allow_dig_ev))

            def _lethal_held(idx: int) -> int:
                c = eval_state.hand[idx]
                if c.debuff:
                    return 0
                if c.is_steel:
                    return 1
                if has_baron_b1 and not c.is_stone and c.rank_id == 13:
                    return 1
                if has_stm_b1 and not c.is_stone and c.rank_id == 12:
                    return 1
                return 0

            _has_rem_blue_1b = any(not c.hidden and not c.debuff and c.seal == "Blue" for c in eval_state.remaining_deck)
            _has_rem_gold_1b = any(not c.hidden and not c.debuff and c.is_gold for c in eval_state.remaining_deck)
            _has_rem_purp_1b = (
                eval_state.discards_left >= 2
                and c_slots_rem_1b > 0
                and any(not c.hidden and not c.debuff and c.seal == "Purple" for c in eval_state.remaining_deck)
            )
            _has_rem_mail_1b = (
                eval_state.discards_left >= 2
                and mail_target is not None
                and any(not c.hidden and not c.debuff and not c.is_stone and c.rank == mail_target for c in eval_state.remaining_deck)
            )
            _dig_base_ok_1b = (
                not ramen_strict_1b
                and bool(eval_state.remaining_deck)
                and (
                    eval_state.deck != "b_green"
                    or len(eval_state.remaining_deck) <= 12
                    or (sw_1b is not None and (blue_1b_w > 2.0 or gold_1b_w > 2.0))
                )
            )

            def _want_free_dig(p_set_w: set[int]) -> bool:
                if not _dig_base_ok_1b:
                    return False
                if _has_rem_gold_1b or _has_rem_purp_1b or _has_rem_mail_1b:
                    return True
                if c_slots_rem_1b > 0 and _has_rem_blue_1b:
                    hb_w = sum(
                        (1 + mime_reps_1b)
                        for i, c in enumerate(eval_state.hand)
                        if i not in p_set_w and not c.hidden and not c.debuff and c.seal == "Blue"
                    )
                    if hb_w < c_slots_rem_1b:
                        return True
                return False

            # Candidate 1: Burnt Joker (all 6 primary hands + alternate lethal fallback)
            if has_burnt_1b:
                safe_rem_0 = [i for i in range(len(eval_state.hand)) if i not in best_set and not _is_burnt_protected(i)]
                burnt_dc = _find_burnt_discard_subset(eval_state, safe_rem_0, target_burnt)
                burnt_play_t = lethal_plays[0]
                if burnt_dc is not None and not _safe_discard_keeps_lethal_for(list(burnt_dc), burnt_play_t):
                    burnt_dc = None
                if burnt_dc is None and len(lethal_plays) > 1:
                    for alt_p in lethal_plays[1:6]:
                        alt_set = set(alt_p[0])
                        alt_safe_rem = [i for i in range(len(eval_state.hand)) if i not in alt_set and not _is_burnt_protected(i)]
                        alt_dc = _find_burnt_discard_subset(eval_state, alt_safe_rem, target_burnt)
                        if alt_dc is not None and _safe_discard_keeps_lethal_for(list(alt_dc), alt_p):
                            burnt_dc = alt_dc
                            burnt_play_t = alt_p
                            break
                if burnt_dc is None and safe_rem_0 and (target_burnt in ("Pair", "High Card") or _c_disc_1b(1) == 0.0):
                    for fb_h in (("Pair", "High Card") if target_burnt != "High Card" else ("High Card",)):
                        fb_dc = _find_burnt_discard_subset(eval_state, safe_rem_0, fb_h)
                        if fb_dc is not None and _safe_discard_keeps_lethal_for(list(fb_dc), burnt_play_t):
                            burnt_dc = fb_dc
                            break
                if burnt_dc is not None:
                    _push_1ab(list(burnt_dc), burnt_play_t, f"burnt level-up ({target_burnt})", allow_dig_ev=True)

            # Candidate 2: Trading Card (GM-10: prioritizes Caino Face & allows/prioritizes Glass Joker!)
            min_tc_deck = 10 if (has_live_caino_1b or has_live_glass_j_1b) else 22
            if eval_state.has_joker("j_trading") and eval_state.discards_used == 0 and len(eval_state.full_deck) > min_tc_deck:
                for play_t in lethal_plays[:6]:
                    p_set = set(play_t[0])
                    trash_pool = [
                        i for i in range(len(eval_state.hand))
                        if i not in p_set and _is_trading_card_destroy_safe(eval_state.hand[i])
                    ]
                    if trash_pool:
                        trash_pool.sort(
                            key=lambda i: (
                                -100.0 if (has_live_caino_1b and eval_state.hand[i].is_face(pareidolia=pareid_d, ignore_debuff=True)) else 0.0,
                                -80.0 if (has_live_glass_j_1b and eval_state.hand[i].is_glass) else 0.0,
                                -20.0 if (eval_state.has_joker("j_ride_the_bus") and eval_state.hand[i].is_face(pareidolia=pareid_d)) else 0.0,
                                -12.0 if (eval_state.has_joker("j_blackboard") and not eval_state.hand[i].is_wild and eval_state.hand[i].suit in ("Hearts", "Diamonds")) else 0.0,
                                _keep_value(eval_state.hand[i], eval_state),
                                eval_state.hand[i].base_chips,
                            )
                        )
                        for tc_i in trash_pool:
                            if _safe_discard_keeps_lethal_for([tc_i], play_t):
                                _push_1ab([tc_i], play_t, "Trading Card thin +$3 before lethal", allow_dig_ev=True)
                                break

            # Candidate 3: Faceless Joker
            if eval_state.has_joker("j_faceless"):
                for play_t in lethal_plays[:6]:
                    p_set = set(play_t[0])
                    face_disc = sorted(
                        [
                            i for i in range(len(eval_state.hand))
                            if i not in p_set and not eval_state.hand[i].hidden
                            and eval_state.hand[i].is_face(pareidolia=pareid_d, ignore_debuff=True)
                            and _keep_value(eval_state.hand[i], eval_state) <= 8.0
                        ],
                        key=lambda i: (_keep_value(eval_state.hand[i], eval_state), eval_state.hand[i].base_chips),
                    )
                    if len(face_disc) >= 3:
                        _push_1ab(face_disc[:3], play_t, "Faceless +$5 discard before lethal", allow_dig_ev=True)

            # Candidate 4: Mail / Purple / Castle / Yorick econ combo (+ optional safe dig padding)
            for play_t in lethal_plays[:6]:
                p_set = set(play_t[0])
                econ_disc: List[int] = []
                purple_slots_1b = c_slots_rem_1b
                yorick_extra_pool: List[Tuple[float, int]] = []
                for i, c in enumerate(eval_state.hand):
                    if i in p_set or c.hidden:
                        continue
                    is_purple = (not c.debuff and c.seal == "Purple" and purple_slots_1b > 0)
                    is_mail = (not c.debuff and mail_target is not None and not c.is_stone and c.rank == mail_target and not c.is_steel and not c.is_gold and c.seal != "Blue")
                    is_castle = (not ramen_strict_1b and castle_suit is not None and c.is_suit(castle_suit, smeared=smeared_active, ignore_debuff=True) and _keep_value(c, eval_state) <= 4.0)
                    if is_purple or is_mail or is_castle:
                        econ_disc.append(i)
                        if is_purple:
                            purple_slots_1b -= 1
                    elif has_live_yorick and not c.is_steel and not c.is_gold and not (not c.debuff and c.seal == "Blue" and c_slots_rem_1b > 0):
                        yorick_extra_pool.append((_keep_value(c, eval_state) + c.base_chips * 0.1, i))
                    if len(econ_disc) >= 5:
                        break
                core_econ_disc = list(econ_disc)
                if has_live_yorick and len(econ_disc) < 5 and yorick_extra_pool:
                    yorick_extra_pool.sort(key=lambda x: x[0])
                    for _, yi in yorick_extra_pool:
                        if len(econ_disc) >= 5:
                            break
                        econ_disc.append(yi)
                if core_econ_disc:
                    _push_1ab(core_econ_disc, play_t, "safe econ/castle/purple discard before lethal", allow_dig_ev=True)
                if econ_disc and len(econ_disc) != len(core_econ_disc):
                    _push_1ab(econ_disc, play_t, "safe econ/castle/purple discard before lethal", allow_dig_ev=True)
                if econ_disc and len(econ_disc) < 5 and _want_free_dig(p_set):
                    econ_set = set(econ_disc)
                    dig_pad_pool = sorted(
                        [
                            i for i in range(len(eval_state.hand))
                            if i not in p_set
                            and i not in econ_set
                            and not eval_state.hand[i].hidden
                            and _lethal_held(i) == 0
                            and not (eval_state.hand[i].seal == "Blue" and not eval_state.hand[i].debuff and c_slots_rem_1b > 0)
                            and not (eval_state.hand[i].is_gold and not eval_state.hand[i].debuff)
                        ],
                        key=lambda i: (_keep_value(eval_state.hand[i], eval_state), eval_state.hand[i].base_chips),
                    )
                    if dig_pad_pool:
                        padded_econ = econ_disc + dig_pad_pool[: 5 - len(econ_disc)]
                        _push_1ab(padded_econ, play_t, "safe econ/castle/purple discard + dig before lethal", allow_dig_ev=True)

            # Candidate 5: Pre-lethal Blue Seal / Gold / Purple / Rebate dig (blocked under Ramen without Yorick)
            for play_t in lethal_plays[:6]:
                p_set = set(play_t[0])
                if not _want_free_dig(p_set):
                    continue
                dig_pool = sorted(
                    [
                        i for i in range(len(eval_state.hand))
                        if i not in p_set
                        and not eval_state.hand[i].hidden
                        and not (eval_state.hand[i].seal == "Blue" and not eval_state.hand[i].debuff and c_slots_rem_1b > 0)
                        and not (eval_state.hand[i].is_gold and not eval_state.hand[i].debuff)
                    ],
                    key=lambda i: (_lethal_held(i), eval_state.hand[i].base_chips),
                )
                dig_idxs = dig_pool[:5]
                if dig_idxs and not _safe_discard_keeps_lethal_for(dig_idxs, play_t):
                    non_lh = [i for i in dig_idxs if _lethal_held(i) == 0]
                    dig_idxs = non_lh if (non_lh and _safe_discard_keeps_lethal_for(non_lh, play_t)) else []
                if dig_idxs:
                    _push_1ab(dig_idxs, play_t, "dig for Blue Seal / Gold / Rebate before lethal", allow_dig_ev=True)

            # Unified EV scoring across all legal 1a/1b discard candidates
            best_1ab: Optional[Tuple[float, List[int], Optional[List[int]], str, ScoreResult]] = None
            R_1b = len(eval_state.remaining_deck)
            n_blue_rem_1b = sum(1 for c in eval_state.remaining_deck if not c.hidden and not c.debuff and c.seal == "Blue")
            n_gold_rem_1b = sum(1 for c in eval_state.remaining_deck if not c.hidden and not c.debuff and c.is_gold)
            n_purp_rem_1b = sum(1 for c in eval_state.remaining_deck if not c.hidden and not c.debuff and c.seal == "Purple")
            n_mail_rem_1b = (
                sum(1 for c in eval_state.remaining_deck if not c.hidden and not c.debuff and not c.is_stone and c.rank == mail_target)
                if mail_target is not None else 0
            )
            ox_h_1b = _ox_target_hand(eval_state)
            is_arm_1b = (
                eval_state.effective_blind_active()
                and (eval_state.blind.key == "bl_arm" or eval_state.blind.name == "The Arm")
                and not (eval_state.ante == 8 and eval_state.blind.boss)
            )
            prim_played_1b = int(eval_state.hands[primary_hand].played) if primary_hand in eval_state.hands else 0

            def _consol_tiebreak_1b(
                p_t: Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult],
            ) -> float:
                if eval_state.ante == 8 and eval_state.blind.boss:
                    return 0.0
                hn_c = p_t[3].hand_name
                if hn_c != primary_hand:
                    return 0.0
                j_ov = [eval_state.jokers[idx - 1] for idx in p_t[2]] if p_t[2] else eval_state.jokers
                if _should_protect_obelisk(eval_state, jokers_override=j_ov):
                    return 0.0
                if ox_h_1b and hn_c == ox_h_1b and eval_state.money > 0:
                    return 0.0
                if is_arm_1b and hn_c in eval_state.hands and eval_state.hands[hn_c].level > 1:
                    return 0.0
                if eval_state.has_voucher("v_telescope"):
                    return 12.0 * hr_1b
                if any(not j.debuff and not j.hidden and j.key == "j_supernova" for j in j_ov):
                    return 6.0 * hr_1b
                return 2.5 * hr_1b

            for d_idxs, play_t, r_str, allow_dig_ev in cand_1ab:
                # Trading Card 1-card Guard B: never destroy a valuable card unintentionally
                if eval_state.has_joker("j_trading") and eval_state.discards_used == 0 and len(d_idxs) == 1:
                    if not _is_trading_card_destroy_safe(eval_state.hand[d_idxs[0]]):
                        continue
                if not _safe_discard_keeps_lethal_for(d_idxs, play_t):
                    continue
                lost_best0 = (play_t is not lethal_plays[0]) and (not _safe_discard_keeps_lethal_for(d_idxs, lethal_plays[0]))
                if lost_best0:
                    if (play_t[3].resets_ride_the_bus and not best_res.resets_ride_the_bus) or (
                        play_t[3].resets_obelisk and not best_res.resets_obelisk
                    ):
                        continue
                j_ord_d = None if acorn_reorder_locked else choose_discard_joker_order(eval_state, d_idxs, primary_hand)
                j_list_d = [eval_state.jokers[idx - 1] for idx in j_ord_d] if j_ord_d else eval_state.jokers
                dc = [eval_state.hand[i] for i in d_idxs]
                p_set_ev = set(play_t[0])
                d_set_ev = set(d_idxs)
                v_d = 0.0
                if lost_best0:
                    j_ov_0 = [eval_state.jokers[idx - 1] for idx in lethal_plays[0][2]] if lethal_plays[0][2] else None
                    j_ov_p = [eval_state.jokers[idx - 1] for idx in play_t[2]] if play_t[2] else None
                    held_0_ex = [eval_state.hand[i] for i in range(len(eval_state.hand)) if i not in best_set and i not in d_set_ev]
                    held_p_ex = [eval_state.hand[i] for i in range(len(eval_state.hand)) if i not in p_set_ev and i not in d_set_ev]
                    sv0_real = _lethal_side_value(
                        eval_state, lethal_plays[0][1], held_0_ex, best_res, primary_hand,
                        jokers_override=j_ov_0, shadow_weights=sw_1b,
                    )
                    svp_real = _lethal_side_value(
                        eval_state, play_t[1], held_p_ex, play_t[3], primary_hand,
                        jokers_override=j_ov_p, shadow_weights=sw_1b,
                    )
                    other_p_1b = int(eval_state.hands[play_t[3].hand_name].played) if play_t[3].hand_name in eval_state.hands else 0
                    tel_threatened = (
                        eval_state.has_voucher("v_telescope")
                        and play_t[3].hand_name != primary_hand
                        and (other_p_1b + 1 >= prim_played_1b)
                    )
                    if not tel_threatened:
                        sv0_real -= _consol_tiebreak_1b(lethal_plays[0])
                        svp_real -= _consol_tiebreak_1b(play_t)
                    v_d -= max(0.0, (sv0_real - svp_real) / 3.0) * (1.0 if sw_1b is not None else lam_1b_eff)
                if has_burnt_1b and not any(c.hidden for c in dc):
                    b_copies = _count_joker_key_copies(j_list_d, "j_burnt")
                    if b_copies > 0:
                        b_hname, _, _ = evaluate_poker_hand(dc, ff_1b, sc_1b, sm_1b, sp_1b)
                        if sw_1b is not None and "blue_seal_val" in sw_1b:
                            b_w_eff = blue_1b_w if b_hname == target_burnt else (0.40 * blue_1b_w if (target_burnt in ("Pair", "High Card") and b_hname in ("Pair", "High Card")) else 0.15 * blue_1b_w)
                            v_d += float(b_copies) * b_w_eff
                        else:
                            b_w = 4.8 if b_hname == target_burnt else (2.0 if (target_burnt in ("Pair", "High Card") and b_hname in ("Pair", "High Card")) else 0.8)
                            v_d += float(b_copies) * b_w * hr_1b
                if eval_state.has_joker("j_trading") and eval_state.discards_used == 0 and len(dc) == 1:
                    v_d += 3.0 * lam_1b_eff + (trim_1b_w if len(eval_state.full_deck) > 22 else 0.0)
                    if has_live_caino_1b and not dc[0].hidden and dc[0].is_face(pareidolia=pareid_d, ignore_debuff=True):
                        v_d += xmult_1b_w * float(n_caino_1b)
                    if has_live_glass_j_1b and not dc[0].hidden and dc[0].is_glass:
                        v_d += (0.75 * xmult_1b_w if sw_1b is not None else (21.0 * hr_1b)) * float(n_glass_j_1b)
                if eval_state.has_joker("j_faceless"):
                    n_f_d = sum(1 for c in dc if not c.hidden and c.is_face(pareidolia=pareid_d, ignore_debuff=True))
                    if n_f_d >= 3:
                        fl_c = _count_joker_key_copies(j_list_d, "j_faceless")
                        v_d += 5.0 * float(fl_c) * lam_1b_eff
                if mail_target is not None:
                    n_m_d = sum(1 for c in dc if not c.hidden and not c.debuff and not c.is_stone and c.rank == mail_target)
                    if n_m_d > 0:
                        m_c = _count_joker_key_copies(j_list_d, "j_mail")
                        v_d += 5.0 * float(n_m_d * m_c) * lam_1b_eff
                if c_slots_rem_1b > 0:
                    n_p_d = min(c_slots_rem_1b, sum(1 for c in dc if not c.hidden and not c.debuff and c.seal == "Purple"))
                    v_d += purp_1b_w * float(n_p_d)
                if castle_suit is not None and cas_mod_1b > 0.0:
                    n_c_d = sum(1 for c in dc if not c.hidden and not c.debuff and c.is_suit(str(castle_suit), smeared=smeared_active))
                    v_d += float(n_c_d) * cas_mod_1b * chips_1b_w
                if n_yor_1b > 0:
                    v_d += float(n_yor_1b) * (xmult_1b_w / 23.0) * float(len(dc))
                if allow_dig_ev and R_1b > 0 and not ramen_strict_1b:
                    n_draw_1b = min(3 if is_serpent_1b else len(dc), R_1b)
                    held_blue_trigs_ev = sum(
                        (1 + mime_reps_1b)
                        for i, c in enumerate(eval_state.hand)
                        if i not in p_set_ev and i not in d_set_ev and not c.hidden and not c.debuff and c.seal == "Blue"
                    )
                    blue_open_1b = max(0, c_slots_rem_1b - held_blue_trigs_ev)
                    if blue_open_1b > 0 and n_blue_rem_1b > 0:
                        p_hb = (1.0 - math.comb(R_1b - n_blue_rem_1b, n_draw_1b) / float(math.comb(R_1b, n_draw_1b))) if n_draw_1b <= R_1b - n_blue_rem_1b else 1.0
                        v_d += p_hb * float(min(blue_open_1b, 1 + mime_reps_1b)) * blue_1b_w
                    if n_gold_rem_1b > 0:
                        v_d += (float(n_draw_1b) / float(R_1b)) * float(n_gold_rem_1b) * gold_1b_w * float(1 + mime_reps_1b)
                    if eval_state.discards_left >= 2:
                        if c_slots_rem_1b > 0 and n_purp_rem_1b > 0:
                            v_d += (float(n_draw_1b) / float(R_1b)) * float(n_purp_rem_1b) * ((0.85 * purp_1b_w) if sw_1b is not None else (3.5 * hr_1b))
                        if n_mail_rem_1b > 0:
                            v_d += (float(n_draw_1b) / float(R_1b)) * float(n_mail_rem_1b) * 4.0 * lam_1b_eff
                # Deduct lost held Blue/Gold if any were discarded
                for c in dc:
                    if not c.hidden and not c.debuff:
                        if c.seal == "Blue" and c_slots_rem_1b > 0:
                            v_d -= ((1.08 * blue_1b_w) if sw_1b is not None else (6.5 * hr_1b)) * float(1 + mime_reps_1b)
                        if c.is_gold:
                            v_d -= gold_1b_w * float(1 + (1 if c.seal == "Red" else 0) + mime_reps_1b)
                net_d = v_d - _c_disc_1b(len(dc))
                if net_d > 0.25 and (best_1ab is None or net_d > best_1ab[0] + 1e-6):
                    best_1ab = (net_d, d_idxs, j_ord_d, r_str, play_t[3])

            if best_1ab is not None:
                _, ch_d_idxs, ch_j_ord_d, ch_r_str, ch_p_res = best_1ab
                return HandDecision(
                    action="discard",
                    card_indices=[eval_state.hand[i].index for i in ch_d_idxs],
                    joker_order=ch_j_ord_d,
                    expected_score=ch_p_res.expected_score,
                    reason=ch_r_str,
                )

        # 1c. Unified $-Equivalent Stalling & Scaling Farm Engine
        is_a8_showdown = is_ante8_final or (
            eval_state.effective_blind_active()
            and (
                str(eval_state.blind.key).startswith("bl_final_")
                or eval_state.blind.name in ("Violet Vessel", "Verdant Leaf", "Amber Acorn", "Cerulean Bell", "Crimson Heart")
            )
        )
        boss_bc_1c = (eval_state.blind_choices or {}).get("Boss")
        upcoming_pillar_1c = (
            not eval_state.blind.boss
            and isinstance(boss_bc_1c, dict)
            and (str(boss_bc_1c.get("key") or "") == "bl_pillar" or str(boss_bc_1c.get("name") or "") == "The Pillar")
        )
        hard_boss_hazard = is_a8_showdown or (
            eval_state.effective_blind_active()
            and (
                eval_state.blind.key in (
                    "bl_needle", "bl_hook", "bl_fish", "bl_house",
                    "bl_mark", "bl_wheel", "bl_final_bell", "bl_final_heart",
                )
                or eval_state.blind.name in (
                    "The Needle", "The Hook", "The Fish", "The House",
                    "The Mark", "The Wheel", "Cerulean Bell", "Crimson Heart",
                )
            )
        )
        loy_rems_1c: List[int] = []
        for jl_1c in eval_state.jokers:
            if not jl_1c.debuff and not jl_1c.hidden and jl_1c.key == "j_loyalty_card":
                if jl_1c.ability.get("loyalty_remaining") is not None:
                    loy_rems_1c.append(int(jl_1c.ability.get("loyalty_remaining")))
                else:
                    ex_l = jl_1c.ability.get("extra") if isinstance(jl_1c.ability.get("extra"), dict) else {}
                    ev_l = int(ex_l.get("every", 5) or 5)
                    at_c = int(jl_1c.ability.get("hands_played_at_create", 0) or 0)
                    rem_raw = (ev_l - 1 - (eval_state.total_hands_played - at_c)) % (ev_l + 1)
                    loy_rems_1c.append(0 if rem_raw == ev_l else rem_raw + 1)
        loy_block_1c = any(r == 0 for r in loy_rems_1c)
        if (
            eval_state.hands_left >= 2
            and not hard_boss_hazard
            and not acorn_reorder_locked
            and not loy_block_1c
        ):
            _SELF_SCALING_FARM_JOKERS = frozenset((
                "j_trousers", "j_green_joker", "j_ride_the_bus",
                "j_wee", "j_runner", "j_square",
                "j_vampire", "j_obelisk", "j_hologram", "j_lucky_cat",
                "j_supernova",
            ))

            def _farm_ok(jk_f: str) -> bool:
                chk_perish = jk_f in _SELF_SCALING_FARM_JOKERS
                return any(
                    not j.debuff and not j.hidden and j.key == jk_f
                    and not (chk_perish and j.perishable and j.perish_tally is not None and j.perish_tally <= 2)
                    for j in eval_state.jokers
                )

            hr_1c = _run_horizon_factor(eval_state)
            lam_1c = _marginal_dollar_mult(eval_state)
            c_hand_1c = _marginal_hand_cost(eval_state)
            sw_1c = shadow_weights
            if sw_1c is not None:
                lam_1c_eff = 1.0
                c_hand_1c = 2.0 if eval_state.deck == "b_green" else 1.0
                blue_1c_w = float(sw_1c["blue_seal_val"]) if "blue_seal_val" in sw_1c else (6.0 * hr_1c)
                gold_1c_w = float(sw_1c["gold_card_val"]) if "gold_card_val" in sw_1c else (3.0 * lam_1c)
                purp_1c_w = float(sw_1c["purple_seal_val"]) if "purple_seal_val" in sw_1c else (4.2 * hr_1c)
                mult_1c_w = float(sw_1c["mult_val"]) if "mult_val" in sw_1c else (1.85 * hr_1c)
                chips_1c_w = float(sw_1c["chips_val"]) if "chips_val" in sw_1c else (0.36 * hr_1c)
                xmult_1c_w = float(sw_1c["xmult_val"]) if "xmult_val" in sw_1c else (28.0 * hr_1c)
                trim_1c_w = float(sw_1c["deck_trim_val"]) if "deck_trim_val" in sw_1c else 0.0
            else:
                lam_1c_eff = lam_1c
                blue_1c_w = 6.0 * hr_1c
                gold_1c_w = 3.0 * lam_1c
                purp_1c_w = 4.2 * hr_1c
                mult_1c_w = 1.85 * hr_1c
                chips_1c_w = 0.36 * hr_1c
                xmult_1c_w = 28.0 * hr_1c
                trim_1c_w = 0.0
            c_slots_1c = _consumable_slots_rem(eval_state)
            has_cons_sp_f = c_slots_1c > 0
            pareid_f = eval_state.has_joker("j_pareidolia")
            todo_f = eval_state.get_todo_hand() if _farm_ok("j_todo_list") else None
            pn_1c = max(1.0, float(eval_state.probabilities_normal or 1.0))
            is_tooth_1c = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_tooth" or eval_state.blind.name == "The Tooth")
            is_arm_1c = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_arm" or eval_state.blind.name == "The Arm")
            is_eye_1c = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_eye" or eval_state.blind.name == "The Eye")
            is_mouth_1c = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_mouth" or eval_state.blind.name == "The Mouth")
            is_psychic_1c = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_psychic" or eval_state.blind.name == "The Psychic")
            is_serpent_1c = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_serpent" or eval_state.blind.name == "The Serpent")
            ox_h_1c = _ox_target_hand(eval_state)
            n_selz_1c = sum(1 for j in eval_state.jokers if not j.debuff and not j.hidden and j.key == "j_selzer")
            n_ice_1c = sum(1 for j in eval_state.jokers if not j.debuff and not j.hidden and j.key == "j_ice_cream")
            mime_1c = _count_joker_key_copies(opt_sim_jokers, "j_mime", exclude_expiring=True)
            R_1c = len(eval_state.remaining_deck)
            n_blue_rem_1c = sum(1 for c in eval_state.remaining_deck if not c.hidden and not c.debuff and c.seal == "Blue")
            n_gold_rem_1c = sum(1 for c in eval_state.remaining_deck if not c.hidden and not c.debuff and c.is_gold)
            can_zero_disc_dig = (
                eval_state.discards_left == 0
                and R_1c > 0
                and ((c_slots_1c > 0 and n_blue_rem_1c > 0) or n_gold_rem_1c > 0)
            )
            has_mult_scaler_farm = any(_farm_ok(k) for k in ("j_trousers", "j_green_joker", "j_ride_the_bus"))
            has_chips_scaler_farm = any(_farm_ok(k) for k in ("j_wee", "j_runner", "j_square"))
            has_xmult_scaler_farm = any(_farm_ok(k) for k in ("j_vampire", "j_obelisk", "j_hologram", "j_lucky_cat"))
            has_telescope_1c = (
                eval_state.has_voucher("v_telescope")
                and not is_ante8_final
                and not _should_protect_obelisk(eval_state)
                and bool(primary_hand)
                and primary_hand in eval_state.hands
            )
            prim_played_1c = int(eval_state.hands[primary_hand].played) if has_telescope_1c else 0
            has_any_1c_reason = (
                (eval_state.hands_played == 0 and _farm_ok("j_dna"))
                or (eval_state.hands_played == 0 and _farm_ok("j_sixth_sense") and has_cons_sp_f)
                or (_farm_ok("j_vagabond") and eval_state.money <= 4 and has_cons_sp_f)
                or has_mult_scaler_farm
                or has_chips_scaler_farm
                or has_xmult_scaler_farm
                or any(
                    _farm_ok(k)
                    for k in (
                        "j_hiker", "j_midas_mask", "j_todo_list", "j_ticket", "j_rough_gem", "j_business",
                        "j_reserved_parking", "j_supernova", "j_space", "j_8_ball", "j_superposition", "j_seance",
                    )
                )
                or any(not c.hidden and not c.debuff and (c.seal == "Gold" or c.is_lucky) for c in eval_state.hand)
                or can_zero_disc_dig
                or (not eval_state.blind.boss and any(r == 1 for r in loy_rems_1c))
            )
            if has_any_1c_reason:
                # Augment `plays` with disjoint stall candidates directly from `rem_pool` (cures disjointness starvation!)
                hand_1c = eval_state.hand
                n_h_1c = len(hand_1c)
                kv_1c = [_keep_value(c, eval_state) for c in hand_1c]
                rem_pool = [i for i in range(n_h_1c) if i not in best_set]
                rem_sorted = sorted(rem_pool, key=lambda i: (kv_1c[i], hand_1c[i].base_chips))
                seen_1c_idxs: set[Tuple[int, ...]] = {p[0] for p in plays}
                stall_cands: List[Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]] = list(plays)
                stall_cache: Dict[Optional[str], Tuple[List[int], List[JokerCard]]] = {}

                def _get_stall_order(pref_k: Optional[str]) -> Tuple[List[int], List[JokerCard]]:
                    res_s = stall_cache.get(pref_k)
                    if res_s is None:
                        res_s = stalling_joker_order(eval_state, prefer_copy_key=pref_k)
                        stall_cache[pref_k] = res_s
                    return res_s

                def _add_extra_stall(idxs_seq: List[int]) -> None:
                    if not idxs_seq or len(idxs_seq) > 5:
                        return
                    t_i = tuple(sorted(set(idxs_seq)))
                    if not (1 <= len(t_i) <= 5) or t_i in seen_1c_idxs:
                        return
                    if not _subset_obeys_forced(hand_1c, t_i):
                        return
                    if is_psychic_1c and n_h_1c >= 5 and len(t_i) < 5:
                        return
                    seen_1c_idxs.add(t_i)
                    fc_e = [hand_1c[i] for i in t_i]
                    t_set = set(t_i)
                    fh_e = [hand_1c[i] for i in range(n_h_1c) if i not in t_set]
                    s_ord_0, s_jok_0 = _get_stall_order(None)
                    fr_e = score_hand(eval_state, fc_e, fh_e, s_jok_0)
                    stall_cands.append((t_i, fc_e, s_ord_0, fr_e))

                has_rtb_1c = eval_state.has_joker("j_ride_the_bus")
                if rem_sorted:
                    _add_extra_stall([rem_sorted[0]])
                    if has_rtb_1c:
                        nf_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].is_face(pareidolia=pareid_f)]
                        if nf_rem:
                            _add_extra_stall([nf_rem[0]])
                    if _farm_ok("j_square"):
                        if len(rem_sorted) >= 4:
                            _add_extra_stall(rem_sorted[:4])
                            if has_rtb_1c:
                                nf4 = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].is_face(pareidolia=pareid_f)]
                                if len(nf4) >= 4:
                                    _add_extra_stall(nf4[:4])
                        elif n_h_1c >= 4:
                            best_fill = sorted(best_set, key=lambda i: (kv_1c[i], hand_1c[i].base_chips))
                            _add_extra_stall(rem_sorted + best_fill[:4 - len(rem_sorted)])
                    if _farm_ok("j_wee"):
                        twos_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].is_stone and hand_1c[i].rank_id == 2]
                        if twos_rem:
                            lim_w = 4 if _farm_ok("j_square") else 5
                            _add_extra_stall(twos_rem[:lim_w])
                            if _farm_ok("j_square") and len(twos_rem) < 4 and len(rem_sorted) >= 4:
                                pad_w = [i for i in rem_sorted if i not in twos_rem]
                                _add_extra_stall(twos_rem + pad_w[:4 - len(twos_rem)])
                    if _farm_ok("j_vampire"):
                        vamp_rem = [
                            i for i in rem_sorted
                            if not hand_1c[i].hidden and not hand_1c[i].debuff
                            and hand_1c[i].enhancement not in ("none", "m_steel", "m_glass")
                        ]
                        if vamp_rem:
                            vamp_rem.sort(key=lambda i: (0 if hand_1c[i].enhancement in ("m_bonus", "m_mult", "m_wild") else 1, -hand_1c[i].base_chips))
                            _add_extra_stall([vamp_rem[0]])
                            if len(vamp_rem) >= 2:
                                _add_extra_stall(vamp_rem[:min(5, len(vamp_rem))])
                    if _farm_ok("j_lucky_cat") or any(not hand_1c[i].hidden and not hand_1c[i].debuff and hand_1c[i].is_lucky for i in rem_sorted):
                        lk_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].debuff and hand_1c[i].is_lucky]
                        if lk_rem:
                            _add_extra_stall([lk_rem[0]])
                            if len(lk_rem) >= 2:
                                _add_extra_stall(lk_rem[:min(5, len(lk_rem))])
                    if _farm_ok("j_ticket"):
                        gd_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].debuff and hand_1c[i].is_gold]
                        if gd_rem:
                            _add_extra_stall([gd_rem[0]])
                            if len(gd_rem) >= 2:
                                _add_extra_stall(gd_rem[:min(5, len(gd_rem))])
                    if _farm_ok("j_midas_mask"):
                        mm_rem = [i for i in rem_sorted if not hand_1c[i].hidden and hand_1c[i].enhancement == "none" and hand_1c[i].is_face(pareidolia=pareid_f)]
                        if mm_rem:
                            _add_extra_stall([mm_rem[0]])
                            if len(mm_rem) >= 2:
                                _add_extra_stall(mm_rem[:min(5, len(mm_rem))])
                    if _farm_ok("j_business"):
                        bf_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].debuff and hand_1c[i].is_face(pareidolia=pareid_f)]
                        if bf_rem:
                            _add_extra_stall([bf_rem[0]])
                            if len(bf_rem) >= 2:
                                _add_extra_stall(bf_rem[:min(5, len(bf_rem))])
                    if _farm_ok("j_rough_gem"):
                        rg_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].debuff and hand_1c[i].is_suit("Diamonds", smeared=smeared_active)]
                        if rg_rem:
                            _add_extra_stall([rg_rem[0]])
                            if len(rg_rem) >= 2:
                                _add_extra_stall(rg_rem[:min(5, len(rg_rem))])
                    gs_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].debuff and hand_1c[i].seal == "Gold"]
                    if gs_rem:
                        _add_extra_stall([gs_rem[0]])
                    if _farm_ok("j_8_ball") and has_cons_sp_f:
                        e8_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].debuff and not hand_1c[i].is_stone and hand_1c[i].rank_id == 8]
                        if e8_rem:
                            _add_extra_stall([e8_rem[0]])
                            if len(e8_rem) >= 2:
                                _add_extra_stall(e8_rem[:min(5, len(e8_rem))])
                    if _farm_ok("j_hiker") or (has_telescope_1c and primary_hand in ("Pair", "Two Pair")):
                        if _farm_ok("j_hiker") and eval_state.has_joker("j_splash") and len(rem_sorted) >= 2:
                            _add_extra_stall(rem_sorted[:min(5, len(rem_sorted))])
                        else:
                            # Pair / Two Pair / High Card in rem_pool
                            r_map_hk: Dict[int, List[int]] = {}
                            for ri in rem_sorted:
                                if not hand_1c[ri].hidden and not hand_1c[ri].is_stone:
                                    r_map_hk.setdefault(hand_1c[ri].rank_id, []).append(ri)
                            hk_pairs = [rl[:2] for rl in r_map_hk.values() if len(rl) >= 2]
                            if len(hk_pairs) >= 2:
                                _add_extra_stall(hk_pairs[0] + hk_pairs[1])
                                if has_telescope_1c and primary_hand == "Pair":
                                    _add_extra_stall(hk_pairs[0])
                            elif hk_pairs:
                                _add_extra_stall(hk_pairs[0])
                    if can_zero_disc_dig:
                        cyc_pool = [
                            i for i in rem_sorted
                            if not hand_1c[i].hidden
                            and not (not hand_1c[i].debuff and ((hand_1c[i].seal == "Blue" and has_cons_sp_f) or hand_1c[i].is_gold))
                        ]
                        k_cyc = 4 if _farm_ok("j_square") else (3 if eval_state.has_joker("j_half") else 5)
                        if cyc_pool:
                            _add_extra_stall(cyc_pool[:min(k_cyc, len(cyc_pool))])
                            if has_rtb_1c:
                                cyc_nf = [i for i in cyc_pool if not hand_1c[i].is_face(pareidolia=pareid_f)]
                                if cyc_nf:
                                    _add_extra_stall(cyc_nf[:min(k_cyc, len(cyc_nf))])
                    if eval_state.hands_played == 0 and _farm_ok("j_sixth_sense") and has_cons_sp_f:
                        six_rem = [i for i in rem_sorted if not hand_1c[i].hidden and not hand_1c[i].is_stone and hand_1c[i].rank_id == 6]
                        if six_rem:
                            _add_extra_stall([six_rem[0]])
                if eval_state.hands_played == 0 and _farm_ok("j_dna"):
                    dna_elig = [i for i in range(n_h_1c) if _is_worthy_dna_clone(hand_1c[i], eval_state)]
                    if dna_elig:
                        best_dna_i = max(dna_elig, key=lambda i: (kv_1c[i], hand_1c[i].base_chips))
                        _add_extra_stall([best_dna_i])

                best_farm_choice: Optional[Tuple[Tuple[float, float, int], List[PlayingCard], Optional[List[int]], ScoreResult]] = None
                has_copier_1c = any(not j.debuff and not j.hidden and j.key in ("j_blueprint", "j_brainstorm") for j in eval_state.jokers)

                for f_idxs, f_cards, f_j_order, f_res_opt in stall_cands:
                    if f_res_opt.debuffed_hand or f_res_opt.resets_ride_the_bus or f_res_opt.resets_obelisk:
                        continue
                    f_set = set(f_idxs)
                    f_held = [hand_1c[i] for i in range(n_h_1c) if i not in f_set]

                    pref_k_f: Optional[str] = None
                    if has_copier_1c:
                        if eval_state.hands_played == 0 and len(f_cards) == 1 and _farm_ok("j_dna") and _is_worthy_dna_clone(f_cards[0], eval_state):
                            pref_k_f = "j_dna"
                        elif _farm_ok("j_vagabond") and eval_state.money <= 4 and has_cons_sp_f:
                            pref_k_f = "j_vagabond"
                        elif _farm_ok("j_seance") and has_cons_sp_f and f_res_opt.hand_name in ("Straight Flush", "Royal Flush"):
                            pref_k_f = "j_seance"
                        elif _farm_ok("j_superposition") and has_cons_sp_f and f_res_opt.hand_name in ("Straight", "Straight Flush", "Royal Flush") and any(not c.hidden and not c.is_stone and c.rank_id == 14 for c in f_cards):
                            pref_k_f = "j_superposition"
                        elif todo_f and f_res_opt.hand_name == todo_f:
                            pref_k_f = "j_todo_list"
                        elif _farm_ok("j_reserved_parking") and any(not hc.hidden and not hc.debuff and hc.is_face(pareidolia=pareid_f) for hc in f_held):
                            pref_k_f = "j_reserved_parking"
                        elif _farm_ok("j_space") and f_res_opt.hand_name == primary_hand:
                            pref_k_f = "j_space"

                    stall_order_f, stall_jokers_f = _get_stall_order(pref_k_f)
                    f_res_st = score_hand(eval_state, f_cards, f_held, stall_jokers_f)
                    if not f_res_st.debuffed_hand and not f_res_st.resets_ride_the_bus and not f_res_st.resets_obelisk:
                        use_order: Optional[List[int]] = stall_order_f
                        used_j_f = stall_jokers_f
                        f_res = f_res_st
                    else:
                        use_order = f_j_order
                        used_j_f = [eval_state.jokers[idx - 1] for idx in f_j_order] if f_j_order else eval_state.jokers
                        f_res = f_res_opt

                    has_hidden_1c = (
                        any(c.hidden for c in f_cards)
                        or any(c.hidden for c in f_held)
                        or any(j.hidden for j in used_j_f)
                    )
                    stall_cap_1c = (remaining * 0.85) if has_hidden_1c else remaining
                    if f_res.glass_count > 0 or f_res.max_score >= stall_cap_1c:
                        continue
                    if is_arm_1c and f_res.hand_name in eval_state.hands and eval_state.hands[f_res.hand_name].level > 1:
                        continue
                    if ox_h_1c and f_res.hand_name == ox_h_1c and eval_state.money > 0:
                        continue
                    if is_eye_1c and f_res.hand_name == best_res.hand_name:
                        continue
                    if is_mouth_1c and (f_res.hand_name != best_res.hand_name or eval_state.blind.only_hand not in (None, best_res.hand_name)):
                        continue
                    tel_non_prim_gap: Optional[int] = None
                    if has_telescope_1c and f_res.hand_name != primary_hand:
                        other_played_1c = int(eval_state.hands[f_res.hand_name].played) if f_res.hand_name in eval_state.hands else 0
                        if other_played_1c + 1 >= prim_played_1c:
                            continue
                        tel_non_prim_gap = prim_played_1c - (other_played_1c + 1)

                    # Unified $-equivalent valuation: V_gain + V_dig - C_cards - c_hand > 0.15
                    chad_f = 2 * _count_joker_key_copies(used_j_f, "j_hanging_chad")
                    sock_f = _count_joker_key_copies(used_j_f, "j_sock_and_buskin")
                    hack_f = _count_joker_key_copies(used_j_f, "j_hack")
                    selz_f = _count_joker_key_copies(used_j_f, "j_selzer")
                    sc_trigs_f = 0
                    sc_8_trigs_f = 0
                    for idx_s, pc in enumerate(f_res.scoring_cards):
                        if pc.debuff:
                            continue
                        reps_f = 1 + (1 if pc.seal == "Red" else 0) + (chad_f if idx_s == 0 else 0) + selz_f
                        if sock_f and pc.is_face(pareidolia=pareid_f):
                            reps_f += sock_f
                        if hack_f and not pc.is_stone and not pc.hidden and 2 <= pc.rank_id <= 5:
                            reps_f += hack_f
                        sc_trigs_f += reps_f
                        if not pc.hidden and not pc.is_stone and pc.rank_id == 8:
                            sc_8_trigs_f += reps_f

                    c_slots_f = c_slots_1c
                    v_gain = 0.0
                    if has_mult_scaler_farm and f_res.before_mult_gain > 0:
                        v_gain += f_res.before_mult_gain * mult_1c_w
                    if has_chips_scaler_farm and f_res.before_chips_gain > 0:
                        v_gain += f_res.before_chips_gain * chips_1c_w
                    lc_xm_f = _expected_lucky_cat_xmult_gain(eval_state, used_j_f, f_res) if _farm_ok("j_lucky_cat") else 0.0
                    if has_xmult_scaler_farm and (f_res.before_xmult_gain > 0 or lc_xm_f > 0):
                        v_gain += (f_res.before_xmult_gain + lc_xm_f) * xmult_1c_w

                    tooth_loss_f = float(len(f_cards)) if is_tooth_1c else 0.0
                    pos_dol_f = max(0.0, f_res.expected_dollars + tooth_loss_f)
                    v_gain += pos_dol_f * lam_1c_eff

                    if _farm_ok("j_supernova") and f_res.hand_name == primary_hand:
                        v_gain += (mult_1c_w if (sw_1c is not None and "mult_val" in sw_1c) else (1.45 * hr_1c))
                    if has_telescope_1c and f_res.hand_name == primary_hand:
                        v_gain += 1.5 * hr_1c
                    if _farm_ok("j_space"):
                        sp_c_f = _count_joker_key_copies(used_j_f, "j_space")
                        if sw_1c is not None and "blue_seal_val" in sw_1c:
                            sp_w_f = blue_1c_w if f_res.hand_name == primary_hand else (0.30 * blue_1c_w)
                        else:
                            sp_w_f = (5.0 if f_res.hand_name == primary_hand else 1.5) * hr_1c
                        v_gain += float(sp_c_f) * min(1.0, pn_1c / 4.0) * sp_w_f
                    is_dna_h1_f = (eval_state.hands_played == 0 and len(f_cards) == 1 and _farm_ok("j_dna"))
                    if is_dna_h1_f:
                        dna_c_f = _count_joker_key_copies(used_j_f, "j_dna")
                        if _is_worthy_dna_clone(f_cards[0], eval_state):
                            v_gain += float(dna_c_f) * (6.5 + 0.15 * max(0.0, kv_1c[f_idxs[0]])) * hr_1c
                        else:
                            v_gain -= 6.0
                    if (
                        eval_state.hands_played == 0
                        and len(f_cards) == 1
                        and not f_cards[0].hidden
                        and not f_cards[0].is_stone
                        and f_cards[0].rank_id == 6
                        and _farm_ok("j_sixth_sense")
                        and c_slots_f > 0
                    ):
                        v_gain += 7.0 * hr_1c + max(0.0, trim_1c_w)
                        c_slots_f -= 1
                    if _farm_ok("j_vagabond") and eval_state.money <= 4 and c_slots_f > 0:
                        vag_t = min(c_slots_f, _count_joker_key_copies(used_j_f, "j_vagabond"))
                        v_gain += float(vag_t) * purp_1c_w
                        c_slots_f -= vag_t
                    if (
                        _farm_ok("j_superposition")
                        and c_slots_f > 0
                        and f_res.hand_name in ("Straight", "Straight Flush", "Royal Flush")
                        and any(not pc.hidden and not pc.is_stone and pc.rank_id == 14 for pc in f_cards)
                    ):
                        sup_t = min(c_slots_f, _count_joker_key_copies(used_j_f, "j_superposition"))
                        v_gain += float(sup_t) * purp_1c_w
                        c_slots_f -= sup_t
                    if _farm_ok("j_seance") and c_slots_f > 0 and f_res.hand_name in ("Straight Flush", "Royal Flush"):
                        sea_t = min(c_slots_f, _count_joker_key_copies(used_j_f, "j_seance"))
                        v_gain += float(sea_t) * 7.0 * hr_1c
                        c_slots_f -= sea_t
                    if _farm_ok("j_8_ball") and sc_8_trigs_f > 0 and c_slots_f > 0:
                        eb_c_f = _count_joker_key_copies(used_j_f, "j_8_ball")
                        eb_ev_f = min(float(c_slots_f), float(eb_c_f * sc_8_trigs_f) * min(1.0, pn_1c / 4.0))
                        v_gain += eb_ev_f * (purp_1c_w if (sw_1c is not None and "purple_seal_val" in sw_1c) else (4.0 * hr_1c))
                        c_slots_f = max(0, c_slots_f - int(eb_ev_f))
                    if _farm_ok("j_hiker") and sc_trigs_f > 0:
                        hk_c_f = _count_joker_key_copies(used_j_f, "j_hiker")
                        v_gain += float(hk_c_f * sc_trigs_f) * ((1.5 * chips_1c_w) if (sw_1c is not None and "chips_val" in sw_1c) else (0.55 * hr_1c))
                    if _farm_ok("j_midas_mask"):
                        gilded = sum(1 for pc in f_res.scoring_cards if not pc.hidden and pc.enhancement == "none" and pc.is_face(pareidolia=pareid_f))
                        v_gain += ((0.75 * gold_1c_w) if (sw_1c is not None and "gold_card_val" in sw_1c) else (2.2 * hr_1c)) * float(gilded)
                    if not eval_state.blind.boss and any(r == 1 for r in loy_rems_1c):
                        v_gain += 1.0

                    # 0-Discard Seal / Gold dig EV (exact hypergeometric)
                    v_dig = 0.0
                    if can_zero_disc_dig:
                        n_draw_f = min(3 if is_serpent_1c else len(f_cards), R_1c)
                        held_blue_f = sum((1 + mime_1c) for hc in f_held if not hc.hidden and not hc.debuff and hc.seal == "Blue")
                        blue_open_f = max(0, c_slots_f - held_blue_f)
                        if blue_open_f > 0 and n_blue_rem_1c > 0:
                            p_hb_f = (1.0 - math.comb(R_1c - n_blue_rem_1c, n_draw_f) / float(math.comb(R_1c, n_draw_f))) if n_draw_f <= R_1c - n_blue_rem_1c else 1.0
                            v_dig += p_hb_f * float(min(blue_open_f, 1 + mime_1c)) * blue_1c_w
                        if n_gold_rem_1c > 0:
                            v_dig += (float(n_draw_f) / float(R_1c)) * float(n_gold_rem_1c) * gold_1c_w * float(1 + mime_1c)

                    # Exact card, blind, decay, and Vampire-strip costs
                    c_cards = tooth_loss_f * lam_1c_eff + 2.5 * float(n_selz_1c) + 1.0 * float(n_ice_1c)
                    has_ticket_1c = eval_state.has_joker("j_ticket")
                    for idx_pc, pc in zip(f_idxs, f_cards):
                        if pc.hidden:
                            continue
                        if not pc.debuff and pc.seal == "Blue" and c_slots_1c > 0:
                            c_cards += ((1.08 * blue_1c_w) if sw_1c is not None else (6.5 * hr_1c)) * float(1 + mime_1c)
                        if not pc.debuff and pc.is_gold and not has_ticket_1c:
                            c_cards += gold_1c_w * float(1 + (1 if pc.seal == "Red" else 0) + mime_1c)
                        if not pc.debuff and pc.is_steel:
                            c_cards += 1.0
                        if upcoming_pillar_1c and not getattr(pc, "played_this_ante", False):
                            c_cards += 0.35 * max(1.0, kv_1c[idx_pc])
                    # Map f_res.scoring_cards back to pre-Vampire original cards in f_cards (scorer.py strips enhancement on copies!)
                    used_orig_pos: set[int] = set()
                    orig_scoring_f: List[PlayingCard] = []
                    for pc in f_res.scoring_cards:
                        matched_o: Optional[PlayingCard] = None
                        for oi, oc in enumerate(f_cards):
                            if oi not in used_orig_pos and id(oc) == id(pc):
                                used_orig_pos.add(oi)
                                matched_o = oc
                                break
                        if matched_o is None:
                            for oi, oc in enumerate(f_cards):
                                if (
                                    oi not in used_orig_pos
                                    and oc.index == pc.index
                                    and oc.sort_id == pc.sort_id
                                    and oc.rank_id == pc.rank_id
                                    and oc.suit == pc.suit
                                ):
                                    used_orig_pos.add(oi)
                                    matched_o = oc
                                    break
                        orig_scoring_f.append(matched_o if matched_o is not None else pc)

                    if _farm_ok("j_vampire"):
                        for pc in orig_scoring_f:
                            if pc.debuff or pc.hidden or pc.enhancement == "none":
                                continue
                            if pc.enhancement in ("m_bonus", "m_mult", "m_wild"):
                                c_cards += 0.5
                            elif pc.enhancement in ("m_lucky", "m_gold"):
                                c_cards += 1.2
                            elif pc.enhancement in ("m_steel", "m_glass"):
                                c_cards += 2.5

                    if tel_non_prim_gap is not None:
                        c_cards += (2.5 if tel_non_prim_gap <= 1 else (1.5 if tel_non_prim_gap <= 3 else 0.75)) * hr_1c

                    net_stall = v_gain + v_dig - c_cards - c_hand_1c
                    if net_stall <= 0.15:
                        continue

                    # Exact next-hand safety check (cloned deterministic joker/deck/money updates + O(1) disjoint fast-path + exact 1.00x)
                    next_eval_state = copy.copy(eval_state)
                    if is_tooth_1c:
                        next_eval_state.money = int(eval_state.money) - len(f_cards)
                    if eval_state.remaining_deck:
                        n_dr_s = 3 if is_serpent_1c else len(f_cards)
                        next_eval_state.remaining_deck = eval_state.remaining_deck[min(len(eval_state.remaining_deck), n_dr_s):]
                    if eval_state.hands:
                        nh = {}
                        for hk, hv in eval_state.hands.items():
                            if hk == f_res.hand_name:
                                hvc = copy.copy(hv)
                                hvc.played += 1
                                hvc.played_this_round += 1
                                nh[hk] = hvc
                            else:
                                nh[hk] = hv
                        next_eval_state.hands = nh
                    next_eval_state.hands_played += 1
                    next_eval_state.total_hands_played += 1
                    next_eval_state.hands_left = max(1, eval_state.hands_left - 1)
                    if is_mouth_1c and next_eval_state.blind.only_hand is None:
                        next_eval_state.blind = copy.copy(eval_state.blind)
                        next_eval_state.blind.only_hand = f_res.hand_name

                    dna_c_next = _count_joker_key_copies(used_j_f, "j_dna") if (eval_state.hands_played == 0 and len(f_cards) == 1) else 0
                    vamp_pos_f = next((pos for pos, j in enumerate(used_j_f) if not j.debuff and not j.hidden and j.key == "j_vampire"), None)
                    dna_pos_f = next((pos for pos, j in enumerate(used_j_f) if not j.debuff and not j.hidden and j.key == "j_dna"), None)
                    dna_clone_card: Optional[PlayingCard] = None
                    if dna_c_next > 0:
                        dna_clone_card = copy.copy(f_cards[0])
                        if (
                            vamp_pos_f is not None
                            and (dna_pos_f is None or vamp_pos_f < dna_pos_f)
                            and not dna_clone_card.debuff
                            and not dna_clone_card.hidden
                            and dna_clone_card.enhancement != "none"
                        ):
                            dna_clone_card.enhancement = "none"

                    vamp_stripped_cards = (
                        [pc for pc in orig_scoring_f if not pc.debuff and not pc.hidden and pc.enhancement != "none"]
                        if vamp_pos_f is not None
                        else []
                    )
                    is_sixth_destroy_next = (
                        eval_state.hands_played == 0
                        and len(f_cards) == 1
                        and not f_cards[0].hidden
                        and not f_cards[0].is_stone
                        and f_cards[0].rank_id == 6
                        and any(not j.debuff and not j.hidden and j.key == "j_sixth_sense" for j in used_j_f)
                    )
                    if eval_state.full_deck and (vamp_stripped_cards or is_sixth_destroy_next or dna_c_next > 0):
                        new_fd = list(eval_state.full_deck)
                        matched_fd: set[int] = set()

                        def _find_fd_idx(target_c: PlayingCard) -> Optional[int]:
                            tid = id(target_c)
                            for fi, dc in enumerate(new_fd):
                                if fi not in matched_fd and id(dc) == tid:
                                    return fi
                            if getattr(target_c, "sort_id", 0):
                                for fi, dc in enumerate(new_fd):
                                    if fi not in matched_fd and dc.sort_id == target_c.sort_id:
                                        return fi
                            sig = (target_c.rank_id, target_c.suit, target_c.enhancement, target_c.edition, target_c.seal)
                            for fi, dc in enumerate(new_fd):
                                if fi not in matched_fd and (dc.rank_id, dc.suit, dc.enhancement, dc.edition, dc.seal) == sig:
                                    return fi
                            return None

                        for vp_c in vamp_stripped_cards:
                            fi_v = _find_fd_idx(vp_c)
                            if fi_v is not None:
                                matched_fd.add(fi_v)
                                cp_v = copy.copy(new_fd[fi_v])
                                cp_v.enhancement = "none"
                                new_fd[fi_v] = cp_v
                        if is_sixth_destroy_next:
                            fi_6 = _find_fd_idx(f_cards[0])
                            if fi_6 is not None:
                                new_fd.pop(fi_6)
                        if dna_c_next > 0 and dna_clone_card is not None:
                            for _ in range(dna_c_next):
                                new_fd.append(copy.copy(dna_clone_card))
                        next_eval_state.full_deck = new_fd

                    twos_trigs_next = sum(
                        1 + (1 if pc.seal == "Red" else 0) + (chad_f if idx_s == 0 else 0) + selz_f + (hack_f if not pc.is_stone else 0)
                        for idx_s, pc in enumerate(f_res.scoring_cards)
                        if not pc.debuff and not pc.hidden and not pc.is_stone and pc.rank_id == 2
                    )
                    vamp_cnt_next = len(vamp_stripped_cards)
                    vamp_done_next = False
                    next_sim_jokers: List[JokerCard] = []
                    for j_orig in opt_sim_jokers:
                        jn = copy.copy(j_orig)
                        jn.ability = dict(j_orig.ability)
                        if not jn.debuff and not jn.hidden:
                            jk = jn.key
                            if jk == "j_green_joker":
                                jn.ability["mult"] = float(jn.ability.get("mult", 0.0) or 0.0) + 1.0
                            elif jk == "j_ride_the_bus" and not f_res.resets_ride_the_bus:
                                jn.ability["mult"] = float(jn.ability.get("mult", 0.0) or 0.0) + 1.0
                            elif jk == "j_square" and len(f_cards) == 4:
                                exs = dict(jn.ability.get("extra", {})) if isinstance(jn.ability.get("extra"), dict) else {}
                                exs["chips"] = float(exs.get("chips", 0.0) or 0.0) + 4.0
                                jn.ability["extra"] = exs
                            elif jk == "j_trousers" and f_res.hand_name in ("Two Pair", "Full House"):
                                jn.ability["mult"] = float(jn.ability.get("mult", 0.0) or 0.0) + 2.0
                            elif jk == "j_runner" and f_res.hand_name in ("Straight", "Straight Flush"):
                                exr = dict(jn.ability.get("extra", {})) if isinstance(jn.ability.get("extra"), dict) else {}
                                exr["chips"] = float(exr.get("chips", 0.0) or 0.0) + 15.0
                                jn.ability["extra"] = exr
                            elif jk == "j_obelisk" and not f_res.resets_obelisk:
                                dob = float(jn.ability.get("extra", 0.2) if not isinstance(jn.ability.get("extra"), dict) else 0.2)
                                jn.ability["x_mult"] = float(jn.ability.get("x_mult", 1.0) or 1.0) + dob
                            elif jk == "j_vampire" and vamp_cnt_next > 0 and not vamp_done_next:
                                vamp_done_next = True
                                dv = float(jn.ability.get("extra", 0.1) if not isinstance(jn.ability.get("extra"), dict) else 0.1)
                                jn.ability["x_mult"] = float(jn.ability.get("x_mult", 1.0) or 1.0) + dv * float(vamp_cnt_next)
                            elif jk == "j_wee" and twos_trigs_next > 0:
                                exw = dict(jn.ability.get("extra", {})) if isinstance(jn.ability.get("extra"), dict) else {}
                                exw["chips"] = float(exw.get("chips", 0.0) or 0.0) + 8.0 * float(twos_trigs_next)
                                jn.ability["extra"] = exw
                            elif jk == "j_hologram" and dna_c_next > 0:
                                dh = float(jn.ability.get("extra", 0.25) if not isinstance(jn.ability.get("extra"), dict) else 0.25)
                                jn.ability["x_mult"] = float(jn.ability.get("x_mult", 1.0) or 1.0) + dh * float(dna_c_next)
                            elif jk == "j_ice_cream" and isinstance(jn.ability.get("extra"), dict):
                                exi = dict(jn.ability["extra"])
                                rem_ic = max(0, int(exi.get("chips", 100)) - int(exi.get("chip_mod", 5)))
                                exi["chips"] = rem_ic
                                jn.ability["extra"] = exi
                                if rem_ic <= 0:
                                    continue
                            elif jk == "j_selzer":
                                ex_sz = jn.ability.get("extra")
                                if isinstance(ex_sz, dict):
                                    exs_z = dict(ex_sz)
                                    rem_sz = max(0, int(exs_z.get("hands", 10)) - 1)
                                    exs_z["hands"] = rem_sz
                                    jn.ability["extra"] = exs_z
                                else:
                                    rem_sz = max(0, int(10 if ex_sz is None else ex_sz) - 1)
                                    jn.ability["extra"] = rem_sz
                                if rem_sz <= 0:
                                    continue
                            elif jk == "j_loyalty_card" and jn.ability.get("loyalty_remaining") is not None:
                                ex_l = jn.ability.get("extra") if isinstance(jn.ability.get("extra"), dict) else {}
                                ev_l = int(ex_l.get("every", 5) or 5)
                                rem_l = int(jn.ability.get("loyalty_remaining") or 0) - 1
                                jn.ability["loyalty_remaining"] = ev_l if rem_l < 0 else rem_l
                        next_sim_jokers.append(jn)
                    next_eval_state.jokers = next_sim_jokers

                    rem_h = list(f_held)
                    if dna_c_next > 0 and dna_clone_card is not None:
                        for _ in range(dna_c_next):
                            rem_h.append(copy.copy(dna_clone_card))
                    rem_need = remaining - f_res.min_score
                    guaranteed = False

                    # O(1) fast-path when stall play is disjoint from best lethal play
                    if f_set.isdisjoint(best_set):
                        sub_h_fast = [hand_1c[i] for i in range(n_h_1c) if i not in f_set and i not in best_set]
                        if dna_c_next > 0 and dna_clone_card is not None:
                            for _ in range(dna_c_next):
                                sub_h_fast.append(copy.copy(dna_clone_card))
                        if eval_state.has_joker("j_blackboard") and bb_draw_hazard:
                            sub_h_fast = sub_h_fast + [red_dummy]
                        if eval_state.has_joker("j_raised_fist") and rf_draw_hazard:
                            sub_h_fast = sub_h_fast + [rf_dummy]
                        sub_r_fast = score_hand(next_eval_state, best_cards, sub_h_fast, next_sim_jokers)
                        if (
                            not sub_r_fast.debuffed_hand
                            and not sub_r_fast.resets_ride_the_bus
                            and not sub_r_fast.resets_obelisk
                            and sub_r_fast.min_score >= rem_need
                        ):
                            guaranteed = True

                    if not guaranteed:
                        for k_sub in range(1, min(5, len(rem_h)) + 1):
                            if is_psychic_1c and len(rem_h) >= 5 and k_sub < 5:
                                continue
                            for sub_idxs in itertools.combinations(range(len(rem_h)), k_sub):
                                sub_p = [rem_h[i] for i in sub_idxs]
                                sub_h = [rem_h[i] for i in range(len(rem_h)) if i not in sub_idxs]
                                if eval_state.has_joker("j_blackboard") and bb_draw_hazard:
                                    sub_h = sub_h + [red_dummy]
                                if eval_state.has_joker("j_raised_fist") and rf_draw_hazard:
                                    sub_h = sub_h + [rf_dummy]
                                sub_r = score_hand(next_eval_state, sub_p, sub_h, next_sim_jokers)
                                if (
                                    not sub_r.debuffed_hand
                                    and not sub_r.resets_ride_the_bus
                                    and not sub_r.resets_obelisk
                                    and sub_r.min_score >= rem_need
                                ):
                                    guaranteed = True
                                    break
                            if guaranteed:
                                break
                    if guaranteed:
                        farm_key = (round(net_stall, 3), -f_res.expected_score, -len(f_cards))
                        if best_farm_choice is None or farm_key > best_farm_choice[0]:
                            best_farm_choice = (farm_key, f_cards, use_order, f_res)

                if best_farm_choice is not None:
                    _, ch_cards, ch_order, ch_res = best_farm_choice
                    return HandDecision(
                        action="play",
                        card_indices=[card_to_hand_idx[id(c)] for c in ch_cards],
                        joker_order=ch_order,
                        expected_score=ch_res.expected_score,
                        hand_name=ch_res.hand_name,
                        reason=f"safe stall/farm ({ch_res.hand_name} exp={int(ch_res.expected_score)})",
                    )

        # 1d. Unified Constrained Lethal/Overkill Copier Optimizer (DNA, Mime, RP, Vagabond, Todo, Space, Business, Ticket, Hiker, 8-Ball, etc.)
        held_cards = [eval_state.hand[i] for i in range(len(eval_state.hand)) if i not in best_set]
        cop_swap = optimize_lethal_joker_order(
            eval_state, best_cards, held_cards, best_j_order, best_res, remaining, primary_hand,
            acorn_hidden=acorn_reorder_locked, is_ante8_final=is_ante8_final, shadow_weights=shadow_weights,
        )
        if cop_swap is not None:
            best_j_order, best_res = cop_swap

        return HandDecision(
            action="play",
            card_indices=best_play_indices,
            joker_order=None if acorn_reorder_locked else best_j_order,
            expected_score=best_res.expected_score,
            hand_name=best_res.hand_name,
            reason=f"lethal ({best_res.hand_name} min={best_res.min_score} >= {int(remaining)})",
        )

    def _pick_final_hand_play(
        play_pool: List[Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]],
    ) -> Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult, float, float]:
        mr_bones_fh = eval_state.has_joker("j_mr_bones")
        is_ante8_final_fh = (eval_state.ante == 8 and eval_state.blind.boss)
        bones_thresh_fh = float(eval_state.blind.chips_needed) * 0.25
        any_can_clear_fh = any(not p[3].debuffed_hand and p[3].max_score >= remaining for p in play_pool)
        if not any_can_clear_fh and not mr_bones_fh:
            bp = max(play_pool, key=lambda p: (0 if p[3].debuffed_hand else 1, p[3].expected_score))
            return bp[0], bp[1], bp[2], bp[3], 0.0, 0.0

        base_seed_fh = 20261218 + eval_state.ante * 131 + eval_state.round * 37
        best_tuple = None
        best_fh_key = (-1, -1.0, -1.0, -1, -1e18)
        best_pc = 0.0
        best_pb = 0.0
        for p_cand in play_pool:
            p_idxs_c, opt_c, opt_jo, opt_r = p_cand
            if opt_r.debuffed_hand:
                p_clear = 0.0
                p_bones = 1.0 if (mr_bones_fh and float(eval_state.chips) >= bones_thresh_fh) else 0.0
            elif opt_r.min_score >= opt_r.expected_score or opt_r.max_score <= opt_r.min_score + 0.5:
                p_clear = 1.0 if float(opt_r.expected_score) >= remaining else 0.0
                p_bones = 1.0 if (mr_bones_fh and float(eval_state.chips) + float(opt_r.expected_score) >= bones_thresh_fh) else 0.0
            else:
                jokers_fh = (
                    [eval_state.jokers[idx - 1] for idx in opt_jo]
                    if (not acorn_reorder_locked and opt_jo and len(opt_jo) == len(eval_state.jokers))
                    else eval_state.jokers
                )
                rng_fh = random.Random(base_seed_fh)
                c_hits = 0
                b_hits = 0
                for _ in range(64):
                    sc_fh = _sample_rollout_score(eval_state, jokers_fh, opt_r, rng_fh, smeared_active)
                    if sc_fh >= remaining:
                        c_hits += 1
                    if mr_bones_fh and float(eval_state.chips) + sc_fh >= bones_thresh_fh:
                        b_hits += 1
                p_clear = float(c_hits) / 64.0
                p_bones = (float(b_hits) / 64.0) if mr_bones_fh else 0.0
            if mr_bones_fh:
                primary_surv = p_bones if is_ante8_final_fh else (p_clear + 0.65 * max(0.0, p_bones - p_clear))
                sec_surv = p_clear
                can_reach_fh = 1 if (
                    not opt_r.debuffed_hand
                    and (opt_r.max_score >= remaining or float(eval_state.chips) + opt_r.max_score >= bones_thresh_fh)
                ) else 0
            else:
                primary_surv = p_clear
                sec_surv = 0.0
                can_reach_fh = 1 if (not opt_r.debuffed_hand and opt_r.max_score >= remaining) else 0
            fh_key = (
                0 if opt_r.debuffed_hand else 1,
                round(primary_surv, 6),
                round(sec_surv, 6),
                can_reach_fh,
                float(opt_r.expected_score),
            )
            if best_tuple is None or fh_key > best_fh_key:
                best_fh_key = fh_key
                best_tuple = p_cand
                best_pc = p_clear
                best_pb = p_bones
        assert best_tuple is not None
        return best_tuple[0], best_tuple[1], best_tuple[2], best_tuple[3], best_pc, best_pb

    # --- Phase 2: Whole-Blind CRN Rollout across candidate plays & discards ---
    has_draw_pool = bool(eval_state.remaining_deck or not eval_state.full_deck)
    if eval_state.hands_left <= 1 and (eval_state.discards_left <= 0 or not has_draw_pool) and not any(c.hidden for c in eval_state.hand):
        _, bp_cards, bp_jord, bp_res, bp_pc, bp_pb = _pick_final_hand_play(plays)
        return HandDecision(
            action="play",
            card_indices=[card_to_hand_idx[id(c)] for c in bp_cards],
            joker_order=None if acorn_reorder_locked else bp_jord,
            expected_score=bp_res.expected_score,
            hand_name=bp_res.hand_name,
            reason=(
                f"final-hand play ({bp_res.hand_name} p_clear={bp_pc:.0%}"
                + (f", p_bones={bp_pb:.0%}" if bp_pb > 0.0 else "")
                + f", exp={bp_res.expected_score:.0f}/{int(remaining)})"
            ),
        )

    fast_sim = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    rl_fast = os.environ.get("BALATRO_AI_RL_FAST") == "1"
    opt_sim_jokers = fast_scoring_joker_order(eval_state) if not acorn_reorder_locked else list(eval_state.jokers)
    top_play_exp = max((0.0 if p[3].debuffed_hand else p[3].expected_score for p in plays), default=0.0)
    top_non_hv_exp = max(
        (
            0.0
            if (
                p[3].debuffed_hand
                or (
                    eval_state.hands_left >= 2
                    and p[3].min_score < remaining
                    and any(
                        not eval_state.hand[i].hidden
                        and not eval_state.hand[i].debuff
                        and eval_state.hand[i].is_steel
                        for i in p[0]
                    )
                )
            )
            else p[3].expected_score
            for p in plays
        ),
        default=0.0,
    )
    max_non_hc_exp = max(
        (0.0 if (p[3].debuffed_hand or p[3].hand_name == "High Card") else p[3].expected_score for p in plays),
        default=0.0,
    )
    pace_per_hand = remaining / max(1, eval_state.hands_left)
    is_crisis_rollout = (
        (eval_state.hands_left == 1 and eval_state.discards_left > 0)
        or (top_play_exp < pace_per_hand * 0.85)
    )
    has_any_hid_hand = any(c.hidden for c in eval_state.hand)
    if not fast_sim and not rl_fast:
        n_rollouts = 12
        allow_fast_cap = False
    elif eval_state.hands_left == 1 and eval_state.discards_left > 0:
        n_rollouts = 22 if rl_fast else 24
        allow_fast_cap = not is_crisis_rollout
    elif top_play_exp >= pace_per_hand * 0.70 and eval_state.hands_left >= 3:
        n_rollouts = 12
        allow_fast_cap = not is_crisis_rollout
    else:
        n_rollouts = 16
        allow_fast_cap = not is_crisis_rollout
    shuffles = _build_crn_shuffles(eval_state, n_rollouts, allow_fast_cap=allow_fast_cap)
    can_fast_pack = len(eval_state.hand) <= 30 and len(opt_sim_jokers) <= 32
    packed_shuffles_s1 = _pack_crn_shuffles(shuffles) if can_fast_pack else None
    stage1_k = len(shuffles)
    last_rollout_k = stage1_k
    base_play_k = 4 if rl_fast else 6
    max_rollout_plays = (12 if rl_fast else 16) if has_any_hid_hand else (10 if rl_fast else 14)
    rollout_plays = plays[:base_play_k]
    seen_hnames = {p[3].hand_name for p in rollout_plays}
    seen_p_idxs = {p[0] for p in rollout_plays}
    seen_hid_lens: set[int] = {
        sum(1 for i in p[0] if eval_state.hand[i].hidden)
        for p in rollout_plays
        if sum(1 for i in p[0] if eval_state.hand[i].hidden) >= 1
    }
    has_photo_or_chad_r = eval_state.has_joker("j_photograph") or eval_state.has_joker("j_hanging_chad")
    has_sq_r = eval_state.has_joker("j_square")
    has_bb_r = eval_state.has_joker("j_blackboard")
    ox_hand_r = _ox_target_hand(eval_state)
    has_dna_r = eval_state.hands_played == 0 and eval_state.has_joker("j_dna")
    has_sixth_r = (
        eval_state.hands_played == 0
        and eval_state.has_joker("j_sixth_sense")
        and len(eval_state.consumables) < eval_state.consumable_slots
    )
    pareid_r = eval_state.has_joker("j_pareidolia")
    unprimed_cs_hands = (
        {
            hn_cs for hn_cs in (primary_hand, "Pair", "High Card")
            if hn_cs and eval_state.hands.get(hn_cs) is not None and eval_state.hands[hn_cs].played_this_round == 0
        }
        if (eval_state.has_joker("j_card_sharp") and eval_state.hands_left >= 2)
        else set()
    )
    is_tooth_r = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_tooth" or eval_state.blind.name == "The Tooth")
    is_eye_r = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_eye" or eval_state.blind.name == "The Eye")
    is_arm_r = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_arm" or eval_state.blind.name == "The Arm")
    is_mark_r = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_mark" or eval_state.blind.name == "The Mark")
    mark_suffix_targets: set[Tuple[int, ...]] = set()
    if is_mark_r:
        _mark_hid_idxs = [i for i, c in enumerate(eval_state.hand) if c.hidden]
        for _k_ms in (2, 3, 4):
            if len(_mark_hid_idxs) > _k_ms:
                mark_suffix_targets.add(tuple(sorted(_mark_hid_idxs[-_k_ms:])))
    kept_photo_chad = False
    kept_glass_r = False
    kept_sq_4 = False
    kept_non_ox = False
    kept_dna_r = False
    kept_sixth_r = False
    kept_cs_primer = False
    kept_brick_dig = False
    kept_tooth_short: set[str] = set()
    brick_dig_target: Optional[Tuple[int, ...]] = None
    bd_blind_active = eval_state.effective_blind_active()
    bd_bkey = eval_state.blind.key if bd_blind_active else ""
    bd_bname = eval_state.blind.name if bd_blind_active else ""
    bd_excluded = (
        (bd_bkey == "bl_psychic" or bd_bname == "The Psychic")
        or is_tooth_r
        or (bd_bkey == "bl_serpent" or bd_bname == "The Serpent")
        or (bd_bkey == "bl_mouth" or bd_bname == "The Mouth")
        or (bd_bkey == "bl_eye" or bd_bname == "The Eye")
        or (bd_bkey == "bl_fish" or bd_bname == "The Fish")
    )
    if (
        eval_state.discards_left == 0
        and eval_state.hands_left >= 2
        and len(eval_state.hand) >= 5
        and not bd_excluded
        and top_play_exp < pace_per_hand * 0.35
    ):
        rc_bd = Counter(
            c.rank_id for c in eval_state.hand if not c.hidden and not c.debuff and not c.is_stone
        )
        bd_pool = [
            p for p in plays
            if not p[3].debuffed_hand and not p[3].resets_ride_the_bus and len(p[0]) == 5
        ]
        if bd_pool:
            is_mark_bd = bd_bkey == "bl_mark" or bd_bname == "The Mark"
            mark_syn_bd = _has_live_mark_face_synergy(eval_state) if is_mark_bd else False
            keep_vals_bd = [_keep_value(c, eval_state, mark_face_synergy=mark_syn_bd) for c in eval_state.hand]
            protect_ob_bd = _should_protect_obelisk(eval_state)

            def _bd_key(
                p: Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult],
            ) -> Tuple[int, int, int, float, float]:
                idxs_b = p[0]
                idxs_set_b = set(idxs_b)
                sc_ids_b = {id(c) for c in p[3].scoring_cards}
                sb_cnt = sum(
                    1 for i in idxs_b
                    if not eval_state.hand[i].hidden and (eval_state.hand[i].is_steel or eval_state.hand[i].seal == "Blue")
                )
                bp_cnt = sum(
                    1 for i in idxs_b
                    if not eval_state.hand[i].hidden
                    and not eval_state.hand[i].debuff
                    and not eval_state.hand[i].is_stone
                    and rc_bd[eval_state.hand[i].rank_id] >= 2
                    and (
                        id(eval_state.hand[i]) not in sc_ids_b
                        or any(
                            j not in idxs_set_b
                            and not eval_state.hand[j].hidden
                            and not eval_state.hand[j].debuff
                            and not eval_state.hand[j].is_stone
                            and eval_state.hand[j].rank_id == eval_state.hand[i].rank_id
                            for j in range(len(eval_state.hand))
                        )
                    )
                )
                return (
                    0 if (protect_ob_bd and p[3].resets_obelisk) else 1,
                    -sb_cnt,
                    -bp_cnt,
                    -sum(keep_vals_bd[i] for i in idxs_b),
                    float(p[3].expected_score),
                )

            brick_dig_target = max(bd_pool, key=_bd_key)[0]
    for p in plays[base_play_k:]:
        hid_cnt_p = sum(1 for i in p[0] if eval_state.hand[i].hidden)
        is_new_hid_probe = hid_cnt_p >= 1 and hid_cnt_p not in seen_hid_lens and len(seen_hid_lens) < 5
        is_half_short_p = eval_state.has_joker("j_half") and len(p[0]) <= 3
        is_tooth_short_p = (
            is_tooth_r
            and not p[3].debuffed_hand
            and len(p[0]) == len(p[3].scoring_cards)
            and p[3].hand_name not in kept_tooth_short
        )
        is_photo_chad_p = (
            has_photo_or_chad_r
            and not kept_photo_chad
            and not p[3].debuffed_hand
            and any(
                not eval_state.hand[i].hidden
                and not eval_state.hand[i].debuff
                and (eval_state.hand[i].is_face(pareidolia=pareid_r) or eval_state.hand[i].is_glass or eval_state.hand[i].edition == "polychrome")
                for i in p[0]
            )
        )
        is_glass_p = (
            not kept_glass_r
            and not p[3].debuffed_hand
            and p[3].glass_count > 0
            and p[3].expected_score >= top_play_exp * 0.35
        )
        is_sq_4_p = (
            has_sq_r
            and not kept_sq_4
            and not p[3].debuffed_hand
            and not p[3].resets_ride_the_bus
            and len(p[0]) == 4
            and not (eval_state.has_joker("j_half") and p[3].expected_score < top_play_exp * 0.88)
        )
        is_bb_red_flush = (
            has_bb_r
            and eval_state.hands_left >= 2
            and p[0] not in seen_p_idxs
            and all(
                not eval_state.hand[i].hidden
                and not (
                    eval_state.hand[i].is_suit("Clubs", smeared=smeared_active, ignore_debuff=True)
                    or eval_state.hand[i].is_suit("Spades", smeared=smeared_active, ignore_debuff=True)
                )
                for i in p[0]
            )
            and not any(
                i not in set(p[0])
                and not eval_state.hand[i].hidden
                and not (
                    eval_state.hand[i].is_suit("Clubs", smeared=smeared_active, ignore_debuff=True)
                    or eval_state.hand[i].is_suit("Spades", smeared=smeared_active, ignore_debuff=True)
                )
                for i in range(len(eval_state.hand))
            )
        )
        is_non_ox_p = (
            ox_hand_r is not None
            and eval_state.money >= 8
            and not kept_non_ox
            and not p[3].debuffed_hand
            and p[3].hand_name != ox_hand_r
        )
        is_dna_p = (
            has_dna_r
            and not kept_dna_r
            and not p[3].debuffed_hand
            and len(p[0]) == 1
            and (_is_worthy_dna_clone(eval_state.hand[p[0][0]], eval_state) or eval_state.has_joker("j_hologram"))
        )
        is_sixth_p = (
            has_sixth_r
            and not kept_sixth_r
            and not p[3].debuffed_hand
            and len(p[0]) == 1
            and not eval_state.hand[p[0][0]].hidden
            and not eval_state.hand[p[0][0]].is_stone
            and eval_state.hand[p[0][0]].rank_id == 6
        )
        is_cs_primer_p = (
            bool(unprimed_cs_hands)
            and not kept_cs_primer
            and p[0] not in seen_p_idxs
            and not p[3].debuffed_hand
            and not p[3].resets_ride_the_bus
            and p[3].hand_name in unprimed_cs_hands
            and len(p[0]) <= (3 if p[3].hand_name == "Pair" else (2 if p[3].hand_name == "High Card" else 5))
            and p[3].glass_count == 0
        )
        is_cycle_probe = (
            eval_state.hands_left >= 2
            and p[0] not in seen_p_idxs
            and not (eval_state.discards_left == 0 and top_play_exp >= pace_per_hand * 1.65 and p[3].expected_score < top_play_exp * 0.55)
            and (
                (eval_state.ante <= 2 and p[3].expected_score >= top_play_exp * 0.55)
                or (eval_state.discards_left == 0 and top_play_exp < pace_per_hand * 1.40)
                or (eval_state.discards_left == 0 and eval_state.effective_blind_active() and eval_state.blind.name == "The Eye")
                or (eval_state.effective_blind_active() and eval_state.blind.name == "The Mouth" and eval_state.blind.only_hand is not None)
            )
        )
        is_brick_dig_p = (
            not kept_brick_dig
            and brick_dig_target is not None
            and p[0] == brick_dig_target
        )
        is_boss_distinct_h_p = (
            (is_eye_r or is_arm_r)
            and p[0] not in seen_p_idxs
            and not p[3].debuffed_hand
            and p[3].hand_name not in seen_hnames
        )
        is_mark_suffix_p = (
            bool(mark_suffix_targets)
            and p[0] in mark_suffix_targets
            and p[0] not in seen_p_idxs
        )
        is_special_p = (
            is_new_hid_probe or is_photo_chad_p or is_glass_p or is_sq_4_p or is_tooth_short_p
            or is_bb_red_flush or is_non_ox_p or is_dna_p or is_sixth_p or is_cs_primer_p
            or is_brick_dig_p or is_boss_distinct_h_p or is_mark_suffix_p
        )
        if len(rollout_plays) >= max_rollout_plays and not is_special_p:
            continue
        if (
            p[3].hand_name not in seen_hnames
            or is_new_hid_probe
            or is_half_short_p
            or is_tooth_short_p
            or is_cycle_probe
            or is_special_p
        ):
            seen_hnames.add(p[3].hand_name)
            seen_p_idxs.add(p[0])
            if is_tooth_short_p:
                kept_tooth_short.add(p[3].hand_name)
            if hid_cnt_p >= 1:
                seen_hid_lens.add(hid_cnt_p)
            if is_photo_chad_p:
                kept_photo_chad = True
            if is_glass_p:
                kept_glass_r = True
            if is_sq_4_p:
                kept_sq_4 = True
            if is_non_ox_p:
                kept_non_ox = True
            if is_dna_p:
                kept_dna_r = True
            if is_sixth_p:
                kept_sixth_r = True
            if is_cs_primer_p:
                kept_cs_primer = True
            if is_brick_dig_p:
                kept_brick_dig = True
            rollout_plays.append(p)
            if len(rollout_plays) >= max_rollout_plays + (10 if (is_eye_r or is_arm_r or is_mark_r) else 6):
                break
    if brick_dig_target is not None and not kept_brick_dig and brick_dig_target not in seen_p_idxs:
        for p in plays[base_play_k:]:
            if p[0] == brick_dig_target:
                seen_p_idxs.add(p[0])
                rollout_plays.append(p)
                break

    # Step-0 Hand-1 DNA copier utility candidate (allowed even on Ante 8 Boss / Violet Vessel when cloning beats direct play!)
    dna_step0_orders: set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
    if (
        has_dna_r
        and eval_state.hands_left >= 2
        and not acorn_reorder_locked
        and (eval_state.has_joker("j_blueprint") or eval_state.has_joker("j_brainstorm"))
    ):
        dna_u_ord_s0 = utility_joker_order(eval_state, "j_dna")
        if dna_u_ord_s0 is not None:
            dna_u_j_s0 = [eval_state.jokers[idx - 1] for idx in dna_u_ord_s0]
            dna_u_copies_s0 = _count_joker_key_copies(dna_u_j_s0, "j_dna")
            dna_pool_s0 = [
                p for p in plays
                if len(p[0]) == 1
                and not p[3].debuffed_hand
                and (_is_worthy_dna_clone(eval_state.hand[p[0][0]], eval_state) or eval_state.has_joker("j_hologram"))
            ]
            dna_added_s0 = 0
            for p_dna in dna_pool_s0:
                if dna_added_s0 >= 2:
                    break
                cur_j_s0 = [eval_state.jokers[idx - 1] for idx in p_dna[2]] if p_dna[2] else eval_state.jokers
                if _count_joker_key_copies(cur_j_s0, "j_dna") >= dna_u_copies_s0:
                    continue
                held_d_s0 = [eval_state.hand[i] for i in range(len(eval_state.hand)) if i != p_dna[0][0]]
                res_d_s0 = score_hand(eval_state, p_dna[1], held_d_s0, dna_u_j_s0)
                if not res_d_s0.debuffed_hand:
                    rollout_plays.append((p_dna[0], p_dna[1], dna_u_ord_s0, res_d_s0))
                    dna_step0_orders.add((p_dna[0], tuple(dna_u_ord_s0)))
                    dna_added_s0 += 1

    if protect_ob_lethal:
        ob_reset_lethals = [
            p for p in plays
            if not p[3].debuffed_hand and p[3].resets_obelisk and p[3].min_score >= remaining
        ]
        if ob_reset_lethals:
            best_ob_l = max(ob_reset_lethals, key=lambda p: p[3].expected_score)
            if best_ob_l[0] not in seen_p_idxs:
                seen_p_idxs.add(best_ob_l[0])
                rollout_plays.append(best_ob_l)
    if protect_rtb_lethal:
        rtb_reset_lethals = [
            p for p in plays
            if not p[3].debuffed_hand and p[3].resets_ride_the_bus and p[3].min_score >= remaining
        ]
        if rtb_reset_lethals:
            best_rtb_l = max(rtb_reset_lethals, key=lambda p: p[3].expected_score)
            if best_rtb_l[0] not in seen_p_idxs:
                seen_p_idxs.add(best_rtb_l[0])
                rollout_plays.append(best_rtb_l)

    # Inject best play holding Steel/Blue/Gold/Baron-K/STM-Q when top plays consume a held-value card and are non-lethal
    is_heart_hv_r = eval_state.effective_blind_active() and (
        eval_state.blind.key == "bl_final_heart" or eval_state.blind.name == "Crimson Heart"
    )
    has_baron_hv_r = eval_state.has_joker("j_baron") or (is_heart_hv_r and any(not j.hidden and j.key == "j_baron" for j in eval_state.jokers))
    has_stm_hv_r = eval_state.has_joker("j_shoot_the_moon") or (is_heart_hv_r and any(not j.hidden and j.key == "j_shoot_the_moon" for j in eval_state.jokers))
    c_slots_hv_r = _consumable_slots_rem(eval_state)
    hv_idxs_r = {
        i for i, c in enumerate(eval_state.hand)
        if not c.hidden and not c.debuff and (
            (c.seal == "Blue" and c_slots_hv_r > 0)
            or c.is_steel
            or c.is_gold
            or (not c.is_stone and not c.is_glass and ((has_baron_hv_r and c.rank_id == 13) or (has_stm_hv_r and c.rank_id == 12)))
        )
    }
    if hv_idxs_r and rollout_plays and any((hv_idxs_r & set(p[0])) and not p[3].debuffed_hand and p[3].min_score < remaining for p in rollout_plays[:2]):
        top_hv_c = len(hv_idxs_r & set(rollout_plays[0][0]))
        hold_cands_r = [
            p for p in plays
            if not p[3].debuffed_hand and not p[3].resets_ride_the_bus and len(hv_idxs_r & set(p[0])) == 0
        ]
        if not hold_cands_r and top_hv_c > 0:
            hold_cands_r = [
                p for p in plays
                if not p[3].debuffed_hand and not p[3].resets_ride_the_bus and len(hv_idxs_r & set(p[0])) < top_hv_c
            ]
        if hold_cands_r:
            best_hold_hv = max(hold_cands_r, key=lambda p: (-len(hv_idxs_r & set(p[0])), p[3].expected_score))
            if best_hold_hv[0] not in seen_p_idxs:
                seen_p_idxs.add(best_hold_hv[0])
                rollout_plays.append(best_hold_hv)
            is_serp_hv_r = eval_state.effective_blind_active() and (
                eval_state.blind.key == "bl_serpent" or eval_state.blind.name == "The Serpent"
            )
            is_psy_hv_r = (
                eval_state.effective_blind_active()
                and (eval_state.blind.key == "bl_psychic" or eval_state.blind.name == "The Psychic")
                and len(eval_state.hand) >= 5
            )
            if (
                eval_state.hands_left >= 2
                and not is_tooth_r
                and not is_serp_hv_r
                and not is_psy_hv_r
                and not eval_state.has_joker("j_half")
            ):
                hold_cyc_r = [
                    p for p in hold_cands_r
                    if len(hv_idxs_r & set(p[0])) == 0 and len(p[0]) >= 3
                ]
                if hold_cyc_r:
                    is_mk_hv_r = eval_state.effective_blind_active() and (
                        eval_state.blind.key == "bl_mark" or eval_state.blind.name == "The Mark"
                    )
                    mk_syn_hv_r = _has_live_mark_face_synergy(eval_state) if is_mk_hv_r else False
                    kv_hv_r = [_keep_value(c, eval_state, mark_face_synergy=mk_syn_hv_r) for c in eval_state.hand]
                    best_cyc_hv = max(
                        hold_cyc_r,
                        key=lambda p: (len(p[0]), -sum(kv_hv_r[i] for i in p[0]), p[3].expected_score),
                    )
                    if best_cyc_hv[0] not in seen_p_idxs:
                        seen_p_idxs.add(best_cyc_hv[0])
                        rollout_plays.append(best_cyc_hv)

    has_temp_heart_deb_r = (
        is_heart_hv_r
        and eval_state.hands_left >= 2
        and any(
            j.debuff
            and not j.hidden
            and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
            for j in eval_state.jokers
        )
    )
    if has_temp_heart_deb_r and rollout_plays:
        kv_heart_r = [_keep_value(c, eval_state, mark_face_synergy=False) for c in eval_state.hand]
        heart_keep_idxs_r = {i for i in range(len(eval_state.hand)) if kv_heart_r[i] >= 8.0}
        if (
            heart_keep_idxs_r
            and any(
                (heart_keep_idxs_r & set(p[0]))
                and not p[3].debuffed_hand
                and p[3].min_score < remaining
                for p in rollout_plays[:3]
            )
        ):
            heart_cands_r = [
                p for p in plays
                if not p[3].debuffed_hand and not p[3].resets_ride_the_bus
            ]
            if heart_cands_r:
                best_heart_pres = max(
                    heart_cands_r,
                    key=lambda p: (
                        -sum(kv_heart_r[i] for i in p[0] if i in heart_keep_idxs_r),
                        p[3].expected_score,
                        -sum(kv_heart_r[i] for i in p[0]),
                        len(p[0]),
                    ),
                )
                if best_heart_pres[0] not in seen_p_idxs:
                    seen_p_idxs.add(best_heart_pres[0])
                    rollout_plays.append(best_heart_pres)
                heart_zero_r = [p for p in heart_cands_r if not (heart_keep_idxs_r & set(p[0]))]
                if heart_zero_r:
                    if not eval_state.has_joker("j_half"):
                        heart_cyc_r = [p for p in heart_zero_r if len(p[0]) >= 3]
                        if heart_cyc_r:
                            best_heart_cyc = max(
                                heart_cyc_r,
                                key=lambda p: (
                                    len(p[0]),
                                    -sum(kv_heart_r[i] for i in p[0]),
                                    p[3].expected_score,
                                ),
                            )
                            if best_heart_cyc[0] not in seen_p_idxs:
                                seen_p_idxs.add(best_heart_cyc[0])
                                rollout_plays.append(best_heart_cyc)
                    heart_one_r = [p for p in heart_zero_r if len(p[0]) == 1]
                    if heart_one_r:
                        best_heart_one = max(
                            heart_one_r,
                            key=lambda p: (-kv_heart_r[p[0][0]], p[3].expected_score),
                        )
                        if best_heart_one[0] not in seen_p_idxs:
                            seen_p_idxs.add(best_heart_one[0])
                            rollout_plays.append(best_heart_one)

    # Generic H=2, D=0 disjoint-reserve continuation candidate (zero joker if-else):
    # inject best play formed from hand \ top_play_idxs so CRN rollout naturally discovers saving peak cards for H=1.
    if (
        eval_state.hands_left == 2
        and eval_state.discards_left == 0
        and plays
    ):
        top_live_h2 = next((p for p in plays if not p[3].debuffed_hand), None)
        if top_live_h2 is not None:
            top_h2_set = set(top_live_h2[0])
            forced_in_top_h2 = any(eval_state.hand[i].forced_selection for i in top_h2_set)
            disj_h2_idxs = [i for i in range(len(eval_state.hand)) if i not in top_h2_set]
            is_psy_h2 = (
                eval_state.effective_blind_active()
                and (eval_state.blind.key == "bl_psychic" or eval_state.blind.name == "The Psychic")
                and len(eval_state.hand) >= 5
            )
            if disj_h2_idxs and not forced_in_top_h2 and (not is_psy_h2 or len(disj_h2_idxs) >= 5):
                disj_best_p: Optional[Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]] = None
                disj_from_plays = [
                    p for p in plays
                    if not p[3].debuffed_hand and set(p[0]).isdisjoint(top_h2_set)
                ]
                if disj_from_plays:
                    disj_best_p = max(
                        disj_from_plays,
                        key=lambda p: (
                            0 if (protect_rtb_lethal and p[3].resets_ride_the_bus) else 1,
                            0 if (protect_ob_lethal and p[3].resets_obelisk) else 1,
                            p[3].expected_score,
                        ),
                    )
                h_h2 = eval_state.hand
                d_vis = [i for i in disj_h2_idxs if not h_h2[i].hidden]
                d_sub_cands: List[Tuple[int, ...]] = []
                d_seen_sub: set[Tuple[int, ...]] = set()

                def _add_d_sub(sub: Sequence[int]) -> None:
                    if not sub:
                        return
                    s_list = list(sub[:5])
                    if is_psy_h2 and len(s_list) < 5:
                        sset = set(s_list)
                        pad_d = sorted([i for i in disj_h2_idxs if i not in sset], key=lambda idx: h_h2[idx].base_chips)
                        s_list.extend(pad_d[: 5 - len(s_list)])
                    tk = tuple(sorted(s_list))
                    if tk not in d_seen_sub:
                        d_seen_sub.add(tk)
                        d_sub_cands.append(tk)

                ff_h2 = eval_state.has_joker("j_four_fingers")
                sc_h2 = eval_state.has_joker("j_shortcut")
                sm_h2 = eval_state.has_joker("j_smeared")
                req_f_h2 = 4 if ff_h2 else 5
                d_by_r: Dict[int, List[int]] = {}
                for i_d in sorted(
                    d_vis,
                    key=lambda idx: (0 if h_h2[idx].debuff else 1, h_h2[idx].base_chips + h_h2[idx].bonus_chips),
                    reverse=True,
                ):
                    if not h_h2[i_d].is_stone and 2 <= h_h2[i_d].rank_id <= 14:
                        d_by_r.setdefault(h_h2[i_d].rank_id, []).append(i_d)
                d_grps = sorted(d_by_r.values(), key=lambda g: (len(g), h_h2[g[0]].rank_id), reverse=True)
                for s_h2 in ("Spades", "Hearts", "Clubs", "Diamonds"):
                    s_d = [i_d for i_d in d_vis if h_h2[i_d].is_suit(s_h2, smeared=sm_h2, ignore_debuff=True)]
                    if len(s_d) >= req_f_h2:
                        s_d.sort(
                            key=lambda idx: (0 if h_h2[idx].debuff else 1, h_h2[idx].base_chips + h_h2[idx].bonus_chips),
                            reverse=True,
                        )
                        _add_d_sub(s_d[:5])
                if d_grps:
                    for g_d in d_grps[:2]:
                        for k_g in (2, 3, 4, 5):
                            if len(g_d) >= k_g:
                                _add_d_sub(g_d[:k_g])
                    if len(d_grps) >= 2 and len(d_grps[0]) >= 2 and len(d_grps[1]) >= 2:
                        _add_d_sub(d_grps[0][:2] + d_grps[1][:2])
                        if len(d_grps[0]) >= 3:
                            _add_d_sub(d_grps[0][:3] + d_grps[1][:2])
                if len(d_by_r) >= req_f_h2:
                    max_gap_h2 = 2 if sc_h2 else 1
                    rpool_h2 = sorted(d_by_r.keys(), reverse=True) + ([1] if 14 in d_by_r else [])
                    seq_h2: List[int] = []
                    last_r_h2: Optional[int] = None
                    for r_v in rpool_h2:
                        ci_r = d_by_r[14 if r_v == 1 else r_v][0]
                        if last_r_h2 is None or 1 <= (last_r_h2 - r_v) <= max_gap_h2:
                            seq_h2.append(ci_r)
                            last_r_h2 = r_v
                            if len(seq_h2) == req_f_h2:
                                _add_d_sub(seq_h2)
                                break
                        else:
                            seq_h2 = [ci_r]
                            last_r_h2 = r_v
                if d_vis:
                    best_d_hc = max(
                        d_vis,
                        key=lambda idx: (0 if h_h2[idx].debuff else 1, h_h2[idx].base_chips + h_h2[idx].bonus_chips),
                    )
                    _add_d_sub([best_d_hc])
                elif disj_h2_idxs:
                    _add_d_sub([disj_h2_idxs[0]])
                d_stones = [i_d for i_d in d_vis if not h_h2[i_d].debuff and h_h2[i_d].is_stone]
                if d_stones:
                    base_ds_n = len(d_sub_cands)
                    for k_st in range(1, min(5, len(d_stones)) + 1):
                        _add_d_sub(d_stones[:k_st])
                    for di_s in range(base_ds_n):
                        sub_s = d_sub_cands[di_s]
                        if len(sub_s) < 5:
                            av_ds = [si for si in d_stones if si not in sub_s]
                            for k_st in range(1, min(len(av_ds), 5 - len(sub_s)) + 1):
                                _add_d_sub(list(sub_s) + av_ds[:k_st])
                best_synth_idxs: Optional[Tuple[int, ...]] = None
                best_synth_key: Tuple[int, int, float] = (-1, -1, -1e18)
                for sub_tk in d_sub_cands:
                    sub_p_cards = [h_h2[i_d] for i_d in sub_tk]
                    sub_h_cards = [h_h2[i_d] for i_d in range(len(h_h2)) if i_d not in sub_tk]
                    sub_r = score_hand(eval_state, sub_p_cards, sub_h_cards, opt_sim_jokers)
                    if sub_r.debuffed_hand:
                        continue
                    s_key = (
                        0 if (protect_rtb_lethal and sub_r.resets_ride_the_bus) else 1,
                        0 if (protect_ob_lethal and sub_r.resets_obelisk) else 1,
                        float(sub_r.expected_score),
                    )
                    if s_key > best_synth_key:
                        best_synth_key = s_key
                        best_synth_idxs = sub_tk
                if best_synth_idxs is not None and (disj_best_p is None or best_synth_idxs != disj_best_p[0]):
                    sub_p_opt = [h_h2[i_d] for i_d in best_synth_idxs]
                    sub_h_opt = [h_h2[i_d] for i_d in range(len(h_h2)) if i_d not in best_synth_idxs]
                    t_rem_h2 = remaining if remaining > 0.0 else None
                    if acorn_reorder_locked:
                        opt_dc, _, opt_dr = optimize_play_and_joker_order(
                            eval_state, sub_p_opt, sub_h_opt, fixed_joker_order=True, target_remaining=t_rem_h2
                        )
                        opt_dj: Optional[List[int]] = None
                    else:
                        opt_dc, opt_dj, opt_dr = optimize_play_and_joker_order(
                            eval_state, sub_p_opt, sub_h_opt, target_remaining=t_rem_h2
                        )
                    synth_key_opt = (
                        0 if (protect_rtb_lethal and opt_dr.resets_ride_the_bus) else 1,
                        0 if (protect_ob_lethal and opt_dr.resets_obelisk) else 1,
                        float(opt_dr.expected_score),
                    )
                    if not opt_dr.debuffed_hand and (
                        disj_best_p is None
                        or synth_key_opt > (
                            0 if (protect_rtb_lethal and disj_best_p[3].resets_ride_the_bus) else 1,
                            0 if (protect_ob_lethal and disj_best_p[3].resets_obelisk) else 1,
                            float(disj_best_p[3].expected_score),
                        )
                    ):
                        disj_best_p = (best_synth_idxs, opt_dc, opt_dj, opt_dr)
                if disj_best_p is not None and disj_best_p[0] not in seen_p_idxs:
                    seen_p_idxs.add(disj_best_p[0])
                    rollout_plays.append(disj_best_p)

    # V4 Bellman safe 2-hand stalling/farming candidate injection when shadow_weights is provided
    if (
        shadow_weights is not None
        and eval_state.hands_left >= 2
        and not is_ante8_final
        and not acorn_reorder_locked
    ):
        sw_farm_jokers = {
            "j_green_joker", "j_ride_the_bus", "j_trousers", "j_wee", "j_runner", "j_square",
            "j_vampire", "j_obelisk", "j_hologram", "j_lucky_cat", "j_hiker", "j_midas_mask",
            "j_todo_list", "j_ticket", "j_rough_gem", "j_business", "j_reserved_parking",
            "j_supernova", "j_space", "j_8_ball", "j_superposition", "j_seance", "j_vagabond",
        }
        has_sw_farm = (
            any(not j.debuff and not j.hidden and j.key in sw_farm_jokers for j in eval_state.jokers)
            or any(not c.hidden and not c.debuff and (c.seal == "Gold" or c.is_lucky) for c in eval_state.hand)
            or (
                eval_state.discards_left == 0
                and any(
                    not c.hidden and not c.debuff and ((c.seal == "Blue" and c_slots_hv_r > 0) or c.is_gold)
                    for c in eval_state.remaining_deck
                )
            )
        )
        if has_sw_farm:
            sw_p2_cands: List[Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]] = []
            has_telescope_p2 = (
                eval_state.has_voucher("v_telescope")
                and not is_ante8_final
                and not _should_protect_obelisk(eval_state)
                and bool(primary_hand)
                and primary_hand in eval_state.hands
            )
            prim_played_p2 = int(eval_state.hands[primary_hand].played) if has_telescope_p2 else 0
            sw_valid_p = [
                p for p in plays
                if not p[3].debuffed_hand
                and not p[3].resets_ride_the_bus
                and not p[3].resets_obelisk
                and p[3].glass_count == 0
                and p[0] not in seen_p_idxs
                and not (
                    has_telescope_p2
                    and p[3].hand_name != primary_hand
                    and (int(eval_state.hands[p[3].hand_name].played) if p[3].hand_name in eval_state.hands else 0) + 1 >= prim_played_p2
                )
            ]
            if sw_valid_p:
                # 1) Best scaling/econ play that avoids consuming held Blue Seal/Gold/Steel
                sw_scale_p = [
                    p for p in sw_valid_p
                    if (
                        p[3].before_mult_gain > 0
                        or p[3].before_chips_gain > 0
                        or p[3].before_xmult_gain > 0
                        or p[3].expected_dollars > 0
                    )
                ]
                if sw_scale_p:
                    # Low-score stall version (allows extra farm hand before killing) + high-gain version
                    sw_p2_cands.append(
                        min(
                            sw_scale_p,
                            key=lambda p: (
                                len(hv_idxs_r & set(p[0])),
                                -(p[3].before_mult_gain + 0.2 * p[3].before_chips_gain + 15.0 * p[3].before_xmult_gain + p[3].expected_dollars),
                                p[3].expected_score,
                            ),
                        )
                    )
                    sw_p2_cands.append(
                        min(
                            sw_scale_p,
                            key=lambda p: (
                                len(hv_idxs_r & set(p[0])),
                                p[3].expected_score,
                                len(p[0]),
                            ),
                        )
                    )
                # 2) Clean low-scoring 1-card stall (e.g. Green Joker / RTB / Blue Seal hold)
                sw_low_p = [p for p in sw_valid_p if len(hv_idxs_r & set(p[0])) == 0]
                if sw_low_p:
                    sw_p2_cands.append(min(sw_low_p, key=lambda p: (p[3].expected_score, len(p[0]))))
                    if eval_state.discards_left == 0 and any(
                        not c.hidden and not c.debuff and ((c.seal == "Blue" and c_slots_hv_r > 0) or c.is_gold)
                        for c in eval_state.remaining_deck
                    ):
                        sw_cyc_p = [p for p in sw_low_p if len(p[0]) >= 4]
                        if sw_cyc_p:
                            sw_p2_cands.append(max(sw_cyc_p, key=lambda p: (len(p[0]), -p[3].expected_score)))
            for p_sw in sw_p2_cands:
                if p_sw[0] not in seen_p_idxs:
                    seen_p_idxs.add(p_sw[0])
                    rollout_plays.append(p_sw)

    mr_bones_live = eval_state.has_joker("j_mr_bones")
    bones_thresh = float(eval_state.blind.chips_needed) * 0.25
    any_play_can_survive = (
        eval_state.hands_left > 1
        or eval_state.discards_left <= 0
        or not has_draw_pool
        or any(
            not p[3].debuffed_hand
            and (
                p[3].max_score >= remaining
                or any(c.hidden for c in p[1])
                or (mr_bones_live and float(eval_state.chips) + p[3].min_score >= bones_thresh)
            )
            for p in plays
        )
    )

    is_crimson_rk = (
        eval_state.effective_blind_active()
        and (eval_state.blind.key == "bl_final_heart" or eval_state.blind.name == "Crimson Heart")
    )
    is_fish_rk = (
        eval_state.effective_blind_active()
        and (eval_state.blind.key == "bl_fish" or eval_state.blind.name == "The Fish")
    )
    has_hidden_rk = any(c.hidden for c in eval_state.hand)
    is_ante8_final_rk = (eval_state.ante == 8 and eval_state.blind.boss)
    is_eye_rk = eval_state.effective_blind_active() and (eval_state.blind.key == "bl_eye" or eval_state.blind.name == "The Eye")

    def _rank_rollout_key(
        clear_p_val: float,
        eff_util_val: float,
        mean_added_val: float,
        *,
        is_sub8_vis_play: bool = False,
        imm_prog: float = 0.0,
        stage2_confirmed: bool = False,
    ) -> Tuple[float, float, float, float, float]:
        if is_ante8_final_rk:
            surv_tier = 10.0 if clear_p_val >= 0.999 else 0.0
            return (surv_tier + round(clear_p_val, 4), round(clear_p_val, 4), round(eff_util_val, 4), round(eff_util_val, 4), mean_added_val)
        if eval_state.hands_left == 1:
            surv_tier = 10.0 if clear_p_val >= 0.99 else 0.0
            clamp_h1 = 0.03 if clear_p_val >= 0.999 else 0.012
            adj = max(-clamp_h1, min(clamp_h1, eff_util_val - clear_p_val))
            return (surv_tier + round(clear_p_val + adj, 4), round(clear_p_val, 4), round(eff_util_val, 4), round(eff_util_val, 4), mean_added_val)
        if shadow_weights is not None and clear_p_val >= 0.995:
            # Safe 2-hand stalling/farming tier: guaranteed clear_p >= 0.995 beats unsafe plays.
            # Keep board-progress safety tiebreak active unless Stage-2 confirmed clear_p >= 0.995 (Wilson LCB safe).
            if stage2_confirmed:
                return (1.0, round(eff_util_val, 5), round(clear_p_val, 4), round(eff_util_val, 5), mean_added_val)
            imm_w_sw = 0.0025 if eval_state.ante >= 5 else 0.008
            eff_sw = eff_util_val + (imm_w_sw * imm_prog if not is_sub8_vis_play else 0.0)
            return (1.0, round(eff_sw, 5), round(clear_p_val, 4), round(eff_util_val, 5), mean_added_val)
        pen_gap = clear_p_val - eff_util_val
        if pen_gap > 0.08:
            max_surv_drop = 0.025 if (eval_state.ante >= 5 or is_eye_rk) else 0.18
            eff_rank = max(eff_util_val, clear_p_val - max_surv_drop)
        elif clear_p_val >= 0.999:
            eff_rank = max(eff_util_val, clear_p_val - 0.025) if (eval_state.ante >= 5 or is_eye_rk) else eff_util_val
        else:
            eff_rank = clear_p_val + max(-0.012, min(0.012, eff_util_val - clear_p_val))
        imm_w = 0.0025 if eval_state.ante >= 5 else 0.008
        if clear_p_val >= 0.999 and not is_sub8_vis_play and (eval_state.hands_left <= 2 or pen_gap <= 0.08):
            eff_rank += 0.025 + imm_w * imm_prog
        elif clear_p_val >= 0.95 and not is_sub8_vis_play and pen_gap <= 0.08:
            eff_rank += imm_w * imm_prog
        return (0.0, round(eff_rank, 4), round(clear_p_val, 4), round(eff_util_val, 4), mean_added_val)

    play_records: List[Dict[str, object]] = []

    if any_play_can_survive:
        for p_tuple in rollout_plays:
            p_idxs, opt_cards, opt_j_order, opt_res = p_tuple
            if (
                eval_state.hands_left == 1
                and eval_state.discards_left > 0
                and has_draw_pool
                and not opt_res.debuffed_hand
                and not any(c.hidden for c in opt_cards)
                and opt_res.max_score < remaining
                and not (mr_bones_live and float(eval_state.chips) + opt_res.min_score >= bones_thresh)
            ):
                continue
            util, clear_p, mean_added, max_hit, _ = _rollout_remaining_blind(
                eval_state, "play", p_tuple, None, shuffles, primary_hand, opt_sim_jokers,
                packed_shuffles=packed_shuffles_s1, shadow_weights=shadow_weights,
            )
            if (
                eval_state.hands_left == 1
                and eval_state.discards_left > 0
                and has_draw_pool
                and clear_p <= 0.0
                and any(c.hidden for c in opt_cards)
            ):
                continue
            is_blind_fish_play = (
                is_fish_rk
                and eval_state.discards_left >= 1
                and any(eval_state.hand[i].hidden for i in p_idxs)
            )
            sub8_vis = (
                not is_crimson_rk
                and not has_hidden_rk
                and eval_state.discards_left >= 1
                and opt_res.expected_score < remaining * 0.08
            )
            guarded = _is_guarded_sub10_high_card(
                eval_state, opt_cards, opt_res, clear_p, remaining, primary_hand, max_non_hc_exp,
                has_draw_pool=has_draw_pool,
            )
            imm_prog = min(1.0, float(opt_res.expected_score) / max(1.0, remaining))
            rk = _rank_rollout_key(
                clear_p, util, mean_added,
                is_sub8_vis_play=(sub8_vis or is_blind_fish_play), imm_prog=imm_prog,
            )
            play_records.append({
                "p_tuple": p_tuple,
                "util": float(util),
                "clear_p": float(clear_p),
                "mean_added": float(mean_added),
                "max_hit": float(max_hit),
                "sub8_vis": sub8_vis,
                "guarded": guarded,
                "imm_prog": imm_prog,
                "rk": rk,
            })

    disc_records: List[Dict[str, object]] = []
    burnt_first = False
    under_pace_multiplier_dig = False
    flush_one_shot_dig = False
    crimson_carry_debuffed = False
    allow_disc_pen_dig = False
    has_disc_pen_joker = False
    steel_or_glass_outs = 0
    rem_has_steel_or_glass = False
    crimson_hand_unready = False
    top_play_res = rollout_plays[0][3] if rollout_plays else plays[0][3]
    has_early_scoring_joker = False
    has_early_two_pair_after_disc = False
    naked_a1_dig = False
    made_big_play = False
    anc_under_25_dig = False
    mail_target = None
    obs_disc = int(eval_state.base_discards or 0)
    if obs_disc <= 0:
        obs_disc = int(eval_state.discards_left or 0) + int(eval_state.discards_used or 0)
    if obs_disc > 0:
        eff_base_disc = obs_disc
    elif (
        int(eval_state.base_hands or 0) > 0
        or eval_state.has_voucher("v_petroglyph")
        or eval_state.has_joker("j_burglar")
        or (eval_state.effective_blind_active() and (eval_state.blind.key == "bl_water" or eval_state.blind.name == "The Water"))
    ):
        eff_base_disc = 0
    else:
        eff_base_disc = 2 if eval_state.stake >= 5 else 3
    disc_multi_thr = 1 if eff_base_disc <= 2 else 2

    if eval_state.discards_left > 0 and has_draw_pool:
        disc_cands = _candidate_discards(eval_state, primary_hand=primary_hand)
        if rl_fast and len(disc_cands) > 6:
            disc_cands = disc_cands[:5] + [disc_cands[-1]]
        burnt_first = eval_state.has_joker("j_burnt") and eval_state.discards_used == 0
        has_early_scoring_joker = any(
            not j.debuff and not j.hidden and j.key not in _NON_SCORING_EARLY_JOKERS
            for j in eval_state.jokers
        )
        has_early_two_pair_after_disc = (
            eval_state.ante == 1
            and eval_state.discards_used >= 1
            and any(not p[3].debuffed_hand and p[3].hand_name == "Two Pair" and p[3].expected_score >= 80.0 for p in rollout_plays)
        )
        naked_a1_dig = (
            eval_state.ante == 1
            and top_play_exp < pace_per_hand * 0.85
            and not has_early_scoring_joker
            and not has_early_two_pair_after_disc
        )
        made_big_play = (
            eval_state.hands_left >= 2
            and (
                top_non_hv_exp >= max(pace_per_hand * 1.45, remaining * 0.65)
                or has_early_two_pair_after_disc
                or (
                    eval_state.has_joker("j_trousers")
                    and top_non_hv_exp >= pace_per_hand * 1.10
                    and any(not p[3].debuffed_hand and p[3].hand_name in ("Two Pair", "Full House") for p in rollout_plays)
                )
            )
        )
        anc_under_25_dig = (
            eval_state.has_joker("j_ancient")
            and eval_state.discards_left >= disc_multi_thr
            and top_play_exp < remaining * 0.25
            and not eval_state.has_joker("j_banner")
        )
        flush_one_shot_dig = (
            eval_state.hands_left >= 2
            and eval_state.discards_left >= 1
            and top_play_exp < remaining * 0.35
            and (
                primary_hand == "Flush"
                or any(
                    not j.debuff and not j.hidden and j.key in ("j_tribe", "j_crafty", "j_bloodstone", "j_ancient")
                    for j in eval_state.jokers
                )
            )
            and (
                anc_under_25_dig
                or (
                    not any(
                        not p[3].debuffed_hand and p[3].hand_name in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                        for p in rollout_plays
                    )
                    and not any(
                        not j.debuff and not j.hidden and j.key in ("j_banner", "j_green_joker")
                        for j in eval_state.jokers
                    )
                )
            )
        )
        steel_or_glass_outs = sum(
            1
            for c in eval_state.remaining_deck
            if not c.hidden and not c.debuff and (c.is_steel or (c.is_glass and top_play_res.glass_count == 0))
        )
        rem_has_steel_or_glass = steel_or_glass_outs >= (1 if len(eval_state.remaining_deck) <= 18 else 2)
        has_disc_pen_joker = eval_state.has_joker("j_green_joker") or eval_state.has_joker("j_ramen")
        live_trib_ch = eval_state.has_joker("j_triboulet")
        live_photo_ch = eval_state.has_joker("j_photograph")
        has_kq_pair_ch = any(
            sum(1 for c in eval_state.hand if not c.hidden and not c.debuff and not c.is_stone and c.rank_id == rk) >= 2
            for rk in (12, 13)
        )
        has_live_face_ch = any(
            not c.hidden and not c.debuff and not c.is_stone and c.is_face(pareidolia=pareid_r)
            for c in eval_state.hand
        )
        crimson_hand_unready = (
            (live_trib_ch and not has_kq_pair_ch and any(not c.hidden and not c.debuff and not c.is_stone and c.rank_id in (12, 13) for c in eval_state.remaining_deck))
            or (live_photo_ch and not has_live_face_ch and any(not c.hidden and not c.debuff and not c.is_stone and c.is_face(pareidolia=pareid_r) for c in eval_state.remaining_deck))
            or (
                not has_disc_pen_joker
                and not eval_state.has_joker("j_banner")
                and primary_hand != "High Card"
                and top_play_res.hand_name == "High Card"
                and not any(j.debuff and j.key in ("j_triboulet", "j_photograph") for j in eval_state.jokers)
            )
        )
        crimson_carry_debuffed = (
            eval_state.effective_blind_active()
            and (eval_state.blind.key == "bl_final_heart" or eval_state.blind.name == "Crimson Heart")
            and eval_state.hands_left >= 2
            and eval_state.discards_left <= max(1, eval_state.hands_left - 1)
            and not burnt_first
            and not crimson_hand_unready
            and any_play_can_survive
            and any(
                j.debuff
                and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
                and (
                    j.edition == "polychrome"
                    or JOKER_FUTURE_ROLES.get(j.key, (6.0, "util"))[1] in ("xmult", "copier", "retrigger")
                    or j.key in ("j_photograph", "j_triboulet", "j_baron", "j_bloodstone", "j_ancient")
                )
                for j in eval_state.jokers
            )
        )
        mail_target = eval_state.targets.get("mail_rank") if eval_state.has_joker("j_mail") else None

        for dc in disc_cands:
            util, clear_p, mean_added, max_hit, _ = _rollout_remaining_blind(
                eval_state, "discard", None, dc, shuffles, primary_hand, opt_sim_jokers,
                packed_shuffles=packed_shuffles_s1, shadow_weights=shadow_weights,
            )
            disc_records.append({
                "dc": dc,
                "util": float(util),
                "clear_p": float(clear_p),
                "mean_added": float(mean_added),
                "max_hit": float(max_hit),
            })

    def _compute_best_play_clear_p(p_pool: List[Dict[str, object]], d_pool: List[Dict[str, object]]) -> float:
        max_disc_cp = max((float(d["clear_p"]) for d in d_pool), default=0.0)
        unready_crimson_guard = (
            is_crimson_rk
            and crimson_hand_unready
            and not has_disc_pen_joker
            and eval_state.hands_left >= 3
            and eval_state.discards_left >= disc_multi_thr
            and bool(d_pool)
        )
        dom_zero_scaler_dig = (
            flush_one_shot_dig
            and eval_state.discards_left >= 2
            and eval_state.hands_left >= 3
            and has_draw_pool
            and not is_crimson_rk
            and not has_hidden_rk
            and not has_disc_pen_joker
            and not eval_state.has_joker("j_banner")
            and not eval_state.has_joker("j_delayed_grat")
            and not eval_state.has_joker("j_card_sharp")
            and not eval_state.has_joker("j_dna")
            and not eval_state.has_joker("j_blackboard")
            and not eval_state.has_joker("j_vagabond")
            and max_disc_cp > 0.0
        )
        best_cp = 0.0
        for p_rec in p_pool:
            cp = float(p_rec["clear_p"])
            p_res = p_rec["p_tuple"][3]
            is_dom_trash = (
                dom_zero_scaler_dig
                and not p_res.debuffed_hand
                and p_res.hand_name != primary_hand
                and p_res.expected_score < remaining * 0.02
                and p_res.before_mult_gain <= 0.0
                and p_res.before_chips_gain <= 0.0
                and p_res.before_xmult_gain <= 0.0
                and p_res.expected_dollars <= 0.0
            )
            sw_safe_farm_ok = (
                shadow_weights is not None
                and not is_ante8_final_rk
                and eval_state.hands_left >= 2
                and cp >= 0.995
                and float(p_rec["util"]) > cp + 1e-6
            )
            is_dis = (
                (bool(p_rec["guarded"]) and not sw_safe_farm_ok and (cp <= max_disc_cp + 1e-6 if d_pool else False))
                or (is_dom_trash and not sw_safe_farm_ok)
                or (
                    unready_crimson_guard
                    and not p_res.debuffed_hand
                    and p_res.expected_score < remaining * 0.08
                    and cp <= max_disc_cp + 0.15
                )
            )
            p_rec["disallowed"] = is_dis
            if not is_dis and cp > best_cp:
                best_cp = cp
        return best_cp

    def _annotate_discard_ranks(
        d_pool: List[Dict[str, object]],
        best_play_cp: float,
        *,
        stage2_confirmed: bool = False,
    ) -> None:
        if not d_pool:
            return
        protect_acro = (
            eval_state.hands_left >= 2
            and eval_state.discards_left == 1
            and not burnt_first
            and (eval_state.has_joker("j_acrobat") or eval_state.has_joker("j_dusk"))
            and best_play_cp >= 0.70
        )
        allow_pen_dig = (
            eval_state.ante == 8
            and eval_state.effective_blind_active()
            and eval_state.blind.boss
            and steel_or_glass_outs >= 2
            and best_play_cp < 0.08
        )
        under_pace_dig = (
            eval_state.hands_left >= 2
            and eval_state.discards_left >= 1
            and best_play_cp < 0.18
            and float(eval_state.hands_left) * top_play_exp < remaining * 0.88
            and not (eval_state.has_joker("j_banner") and top_play_exp >= pace_per_hand * 0.80)
            and (not has_disc_pen_joker or allow_pen_dig)
            and (
                rem_has_steel_or_glass
                or (top_play_res.hand_name == "High Card" and primary_hand != "High Card")
                or ((primary_hand == "Straight" or eval_state.has_joker("j_runner")) and top_play_res.hand_name in ("High Card", "Pair"))
            )
        )
        hysteresis = (
            0.0
            if (
                burnt_first
                or naked_a1_dig
                or flush_one_shot_dig
                or under_pace_dig
                or (is_fish_rk and not made_big_play)
                or eval_state.hands_left == 1
                or top_non_hv_exp < pace_per_hand * 0.72
                or (best_play_cp < 0.25 and top_non_hv_exp < pace_per_hand * 0.96)
            )
            else (
                (0.012 if made_big_play else 0.0025)
                if eval_state.ante >= 5
                else (0.040 if made_big_play else 0.010)
            )
        )
        if protect_acro:
            hysteresis = max(hysteresis, 0.015)
        if has_early_two_pair_after_disc and eval_state.discards_left == 1 and eval_state.hands_left >= 3 and not burnt_first:
            hysteresis = max(hysteresis, 0.095)
        elif (
            eval_state.ante == 1
            and eval_state.discards_left == 1
            and eval_state.discards_used >= max(1, eff_base_disc - 1)
            and eval_state.hands_left >= 3
            and not burnt_first
            and not has_early_scoring_joker
            and 350.0 <= remaining <= 650.0
            and top_play_exp >= 60.0
            and best_play_cp >= 0.72
        ):
            hysteresis = max(hysteresis, 0.085)
        if crimson_carry_debuffed:
            hysteresis = max(hysteresis, 0.22)

        c_slots_rk = _consumable_slots_rem(eval_state)
        has_trading_rk = eval_state.has_joker("j_trading") and eval_state.discards_used == 0
        has_caino_rk = eval_state.has_joker("j_caino")
        has_glass_j_rk = eval_state.has_joker("j_glass")
        has_faceless_rk = eval_state.has_joker("j_faceless")
        smeared_rk = eval_state.has_joker("j_smeared")
        castle_suit_rk = (
            str((eval_state.targets or {}).get("castle_suit") or "")
            if any(
                not j.debuff and not j.hidden and j.key == "j_castle"
                and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 1)
                for j in eval_state.jokers
            )
            else ""
        )
        has_live_yorick_rk = any(
            not j.debuff and not j.hidden and j.key == "j_yorick"
            and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 1)
            for j in eval_state.jokers
        )

        for d_rec in d_pool:
            dc = d_rec["dc"]
            util = float(d_rec["util"])
            clear_p = float(d_rec["clear_p"])
            mean_added = float(d_rec["mean_added"])
            max_hit = float(d_rec["max_hit"])
            ramen_skip = (
                eval_state.hands_left == 1
                and any_play_can_survive
                and eval_state.has_joker("j_ramen")
                and not burnt_first
                and clear_p <= 0.0
                and max_hit < remaining
                and mean_added <= top_play_exp * 1.03
            )
            d_rec["ramen_skip"] = ramen_skip
            if (
                shadow_weights is not None
                and not is_ante8_final_rk
                and eval_state.hands_left >= 2
                and clear_p >= 0.995
                and not crimson_carry_debuffed
                and not protect_acro
            ):
                dc_cards = [eval_state.hand[i] for i in dc]
                is_safe_trading_dc = (
                    has_trading_rk
                    and len(dc_cards) == 1
                    and not dc_cards[0].hidden
                    and dc_cards[0].seal is None
                    and dc_cards[0].edition is None
                    and (
                        (has_caino_rk and dc_cards[0].is_face(pareidolia=pareid_r, ignore_debuff=True) and not dc_cards[0].is_steel)
                        or (has_glass_j_rk and dc_cards[0].is_glass)
                        or (dc_cards[0].enhancement == "none" and _keep_value(dc_cards[0], eval_state) <= 2.0)
                    )
                )
                is_direct_econ_dc = (
                    (c_slots_rk > 0 and any(not c.hidden and not c.debuff and c.seal == "Purple" for c in dc_cards))
                    or (mail_target is not None and any(not c.hidden and not c.debuff and not c.is_stone and c.rank == mail_target for c in dc_cards))
                    or is_safe_trading_dc
                    or (has_faceless_rk and sum(1 for c in dc_cards if not c.hidden and c.is_face(pareidolia=pareid_r, ignore_debuff=True)) >= 3)
                    or (bool(castle_suit_rk) and any(not c.hidden and not c.debuff and c.is_suit(castle_suit_rk, smeared=smeared_rk) for c in dc_cards))
                    or has_live_yorick_rk
                )
                # Keep a non-zero rollout-variance hysteresis buffer (>= 0.008) on discards
                # so noisy small hands_saved fluctuations never trigger speculative discards.
                sw_disc_hyst = 0.0 if (burnt_first or is_direct_econ_dc) else max(0.008, hysteresis)
                eff_util = util - sw_disc_hyst
            else:
                eff_util = util - hysteresis
            if (
                under_pace_dig
                and not crimson_carry_debuffed
                and not protect_acro
                and clear_p >= best_play_cp - 0.01
                and (len(dc) >= 3 or clear_p > best_play_cp + 0.01 or mean_added > float(eval_state.hands_left) * top_play_exp * 1.02)
            ):
                eff_util += 0.018
            if flush_one_shot_dig and max_hit >= remaining and clear_p >= best_play_cp - 0.01:
                eff_util += 0.030
            if eval_state.hands_left == 1 and best_play_cp <= 0.0 and max_hit >= remaining:
                eff_util = max(eff_util, 0.35 + clear_p)
            if not any_play_can_survive:
                rk = (round(clear_p, 4), float(1 if max_hit >= remaining else 0) + round(eff_util, 4), round(eff_util, 4), round(eff_util, 4), max_hit * 0.7 + mean_added * 0.3)
            else:
                rk = _rank_rollout_key(clear_p, eff_util, mean_added, stage2_confirmed=stage2_confirmed)
            d_rec["rk"] = rk

    best_play_cp_s1 = _compute_best_play_clear_p(play_records, disc_records)
    _annotate_discard_ranks(disc_records, best_play_cp_s1, stage2_confirmed=False)

    active_plays = play_records
    active_discs = disc_records
    stage2_confirmed_final = False
    if not fast_sim and not rl_fast and (play_records or disc_records):
        top_plays = sorted(
            play_records,
            key=lambda p: (0 if p["disallowed"] else 1, p["rk"]),
            reverse=True,
        )[:4]
        if brick_dig_target is not None and all(p["p_tuple"][0] != brick_dig_target for p in top_plays):
            bd_rec = next((p for p in play_records if p["p_tuple"][0] == brick_dig_target and not p["disallowed"]), None)
            if bd_rec is not None:
                top_plays.append(bd_rec)
        top_discs = sorted(
            disc_records,
            key=lambda d: (0 if d.get("ramen_skip") else 1, d["rk"]),
            reverse=True,
        )[:4]
        top_cps = [float(p["clear_p"]) for p in top_plays] + [float(d["clear_p"]) for d in top_discs]
        ok_plays_s1 = [p for p in top_plays if not p["disallowed"]]
        ok_discs_s1 = [d for d in top_discs if not d.get("ramen_skip")]
        has_competing_disc_s1 = False
        if ok_plays_s1 and ok_discs_s1:
            p0_dchk = ok_plays_s1[0]
            if float(p0_dchk["clear_p"]) >= 0.95 and any(
                float(d["clear_p"]) >= 0.95
                and (d["rk"] >= p0_dchk["rk"] or float(d["util"]) >= float(p0_dchk["util"]) - 0.015)
                for d in ok_discs_s1
            ):
                has_competing_disc_s1 = True
        has_competing_stall_s1 = False
        if len(ok_plays_s1) >= 2:
            p0 = ok_plays_s1[0]
            e0 = float(p0["p_tuple"][3].expected_score)
            if float(p0["clear_p"]) >= 0.95 and any(
                float(p1["clear_p"]) >= 0.95
                and (
                    float(p1["p_tuple"][3].expected_score) > 1.5 * max(1.0, e0)
                    or (
                        float(p0["clear_p"]) >= 0.99
                        and float(p1["clear_p"]) >= 0.99
                        and abs(float(p0["util"]) - float(p1["util"])) <= 0.015
                        and max(e0, float(p1["p_tuple"][3].expected_score)) > 1.5 * max(1.0, min(e0, float(p1["p_tuple"][3].expected_score)))
                    )
                )
                for p1 in ok_plays_s1[1:]
            ):
                has_competing_stall_s1 = True
        stage2_k = _select_stage2_rollout_k(
            eval_state,
            top_cps,
            has_competing_disc=has_competing_disc_s1,
            has_competing_stall=has_competing_stall_s1,
        )
        if stage2_k > stage1_k:
            shuffles_s2_full = _build_crn_shuffles(eval_state, stage2_k, allow_fast_cap=False)
            last_rollout_k = len(shuffles_s2_full)
            shuffles_s2_tail = shuffles_s2_full[stage1_k:]
            if shuffles_s2_tail:
                stage2_confirmed_final = last_rollout_k >= 24
                packed_s2 = _pack_crn_shuffles(shuffles_s2_tail) if can_fast_pack else None
                w1 = float(stage1_k)
                w2 = float(len(shuffles_s2_tail))
                inv_tot = 1.0 / (w1 + w2)
                for p_rec in top_plays:
                    p_tuple = p_rec["p_tuple"]
                    u2, cp2, ma2, mh2, _ = _rollout_remaining_blind(
                        eval_state, "play", p_tuple, None, shuffles_s2_tail, primary_hand, opt_sim_jokers,
                        packed_shuffles=packed_s2, sample_idx_offset=stage1_k, shadow_weights=shadow_weights,
                    )
                    p_rec["util"] = (w1 * float(p_rec["util"]) + w2 * float(u2)) * inv_tot
                    p_rec["clear_p"] = (w1 * float(p_rec["clear_p"]) + w2 * float(cp2)) * inv_tot
                    p_rec["mean_added"] = (w1 * float(p_rec["mean_added"]) + w2 * float(ma2)) * inv_tot
                    p_rec["max_hit"] = max(float(p_rec["max_hit"]), float(mh2))
                    p_rec["guarded"] = _is_guarded_sub10_high_card(
                        eval_state, p_tuple[1], p_tuple[3], float(p_rec["clear_p"]), remaining, primary_hand, max_non_hc_exp,
                        has_draw_pool=has_draw_pool,
                    )
                    p_rec["rk"] = _rank_rollout_key(
                        float(p_rec["clear_p"]), float(p_rec["util"]), float(p_rec["mean_added"]),
                        is_sub8_vis_play=bool(p_rec["sub8_vis"]), imm_prog=float(p_rec["imm_prog"]),
                        stage2_confirmed=stage2_confirmed_final,
                    )
                for d_rec in top_discs:
                    u2, cp2, ma2, mh2, _ = _rollout_remaining_blind(
                        eval_state, "discard", None, d_rec["dc"], shuffles_s2_tail, primary_hand, opt_sim_jokers,
                        packed_shuffles=packed_s2, sample_idx_offset=stage1_k, shadow_weights=shadow_weights,
                    )
                    d_rec["util"] = (w1 * float(d_rec["util"]) + w2 * float(u2)) * inv_tot
                    d_rec["clear_p"] = (w1 * float(d_rec["clear_p"]) + w2 * float(cp2)) * inv_tot
                    d_rec["mean_added"] = (w1 * float(d_rec["mean_added"]) + w2 * float(ma2)) * inv_tot
                    d_rec["max_hit"] = max(float(d_rec["max_hit"]), float(mh2))
            active_plays = top_plays
            active_discs = top_discs

    best_play_clear_p = _compute_best_play_clear_p(active_plays, active_discs)
    _annotate_discard_ranks(active_discs, best_play_clear_p, stage2_confirmed=stage2_confirmed_final)

    best_decision: Optional[HandDecision] = None
    best_rank_key: Tuple[float, float, float, float, float] = (-1e18, -1e18, -1e18, -1e18, -1e18)
    best_play_clear_sel = 0.0
    best_play_mean_sel = 0.0
    best_is_dna_step0 = False

    is_eye_or_locked_mouth = (
        eval_state.effective_blind_active()
        and (
            (eval_state.blind.key == "bl_eye" or eval_state.blind.name == "The Eye")
            or (
                (eval_state.blind.key == "bl_mouth" or eval_state.blind.name == "The Mouth")
                and bool(eval_state.blind.only_hand)
            )
        )
    )

    for p_rec in active_plays:
        if p_rec["disallowed"]:
            continue
        p_idxs, opt_cards, opt_j_order, opt_res = p_rec["p_tuple"]
        util = float(p_rec["util"])
        clear_p = float(p_rec["clear_p"])
        rk = p_rec["rk"]
        if best_decision is None or rk > best_rank_key:
            best_rank_key = rk
            best_play_clear_sel = clear_p
            best_play_mean_sel = float(p_rec["mean_added"])
            best_is_dna_step0 = bool(opt_j_order is not None and (p_idxs, tuple(opt_j_order)) in dna_step0_orders)
            used_eye_cyc = False
            if opt_res.debuffed_hand and is_eye_or_locked_mouth and len(eval_state.hand) >= 3:
                eye_cyc = _best_eye_cycle_play(eval_state)
                if eye_cyc:
                    p_indices = eye_cyc
                    used_eye_cyc = True
                else:
                    p_indices = [card_to_hand_idx[id(c)] for c in opt_cards]
            else:
                p_indices = [card_to_hand_idx[id(c)] for c in opt_cards]
            play_label = f"eye cycle {opt_res.hand_name}" if used_eye_cyc else f"rollout play {opt_res.hand_name}"
            best_decision = HandDecision(
                action="play",
                card_indices=p_indices,
                joker_order=None if acorn_reorder_locked else opt_j_order,
                expected_score=opt_res.expected_score,
                hand_name=opt_res.hand_name,
                reason=f"{play_label} (clear={clear_p:.0%}, u={util:.3f}, exp={opt_res.expected_score:.0f}/{int(remaining)})",
            )

    for d_rec in active_discs:
        if d_rec.get("ramen_skip"):
            continue
        dc = d_rec["dc"]
        clear_p = float(d_rec["clear_p"])
        mean_added = float(d_rec["mean_added"])
        max_hit = float(d_rec["max_hit"])
        rk = d_rec["rk"]
        if best_decision is None or rk > best_rank_key:
            best_rank_key = rk
            best_is_dna_step0 = False
            j_ord_disc = None if acorn_reorder_locked else choose_discard_joker_order(eval_state, dc, primary_hand)
            disc_tag = "last-hand dig" if eval_state.hands_left == 1 else "rollout discard"
            best_decision = HandDecision(
                action="discard",
                card_indices=[eval_state.hand[i].index for i in dc],
                joker_order=j_ord_disc,
                expected_score=mean_added,
                reason=f"{disc_tag} (clear={clear_p:.0%}, max={max_hit:.0f}, ev={mean_added:.0f}/{int(remaining)})",
            )

    if best_decision is None:
        _, bp_cards, bp_jord, bp_res, bp_pc, bp_pb = _pick_final_hand_play(plays)
        return HandDecision(
            action="play",
            card_indices=[card_to_hand_idx[id(c)] for c in bp_cards],
            joker_order=None if acorn_reorder_locked else bp_jord,
            expected_score=bp_res.expected_score,
            hand_name=bp_res.hand_name,
            reason=(
                f"final-hand play ({bp_res.hand_name} p_clear={bp_pc:.0%}"
                + (f", p_bones={bp_pb:.0%}" if bp_pb > 0.0 else "")
                + f", exp={bp_res.expected_score:.0f}/{int(remaining)})"
            ),
        )
    if (
        best_decision.action == "play"
        and not acorn_reorder_locked
        and len(eval_state.jokers) >= 2
        and not best_decision.reason.startswith("eye cycle")
    ):
        idx_to_card = {c.index: c for c in eval_state.hand}
        chosen_played = [idx_to_card[ci] for ci in best_decision.card_indices if ci in idx_to_card]
        if len(chosen_played) == len(best_decision.card_indices):
            chosen_ids = {id(c) for c in chosen_played}
            chosen_held = [c for c in eval_state.hand if id(c) not in chosen_ids]
            if not best_is_dna_step0:
                exact_cards, exact_j_order, exact_res = optimize_play_and_joker_order(
                    eval_state,
                    chosen_played,
                    chosen_held,
                    target_remaining=(remaining if remaining > 0.0 else None),
                )
                take_exact = not exact_res.debuffed_hand and (
                    exact_res.expected_score >= best_decision.expected_score - 0.5
                    or exact_res.min_score >= remaining
                    or (eval_state.hands_left <= 1 and exact_res.max_score >= remaining)
                )
                if take_exact:
                    best_decision.card_indices = [card_to_hand_idx[id(c)] for c in exact_cards]
                    best_decision.joker_order = exact_j_order
                    best_decision.expected_score = exact_res.expected_score
                    best_decision.hand_name = exact_res.hand_name
                final_played_p2 = exact_cards if take_exact else chosen_played
                cur_ord_p2 = best_decision.joker_order
                cur_res_p2 = (
                    exact_res
                    if final_played_p2 is exact_cards
                    else score_hand(
                        eval_state,
                        final_played_p2,
                        chosen_held,
                        [eval_state.jokers[idx - 1] for idx in cur_ord_p2] if cur_ord_p2 else eval_state.jokers,
                    )
                )
            else:
                final_played_p2 = chosen_played
                cur_ord_p2 = best_decision.joker_order
                cur_res_p2 = score_hand(
                    eval_state,
                    final_played_p2,
                    chosen_held,
                    [eval_state.jokers[idx - 1] for idx in cur_ord_p2] if cur_ord_p2 else eval_state.jokers,
                )
            if cur_res_p2.min_score >= remaining:
                cop_swap_p2 = optimize_lethal_joker_order(
                    eval_state, final_played_p2, chosen_held, cur_ord_p2, cur_res_p2, remaining, primary_hand,
                    acorn_hidden=acorn_reorder_locked, is_ante8_final=is_ante8_final_rk, shadow_weights=shadow_weights,
                )
                if cop_swap_p2 is not None:
                    best_decision.joker_order, m_res_p2 = cop_swap_p2
                    best_decision.expected_score = m_res_p2.expected_score
                    best_decision.hand_name = m_res_p2.hand_name
            elif (
                not best_is_dna_step0
                and eval_state.hands_played == 0
                and eval_state.hands_left >= 2
                and len(final_played_p2) == 1
                and eval_state.has_joker("j_dna")
                and (eval_state.has_joker("j_blueprint") or eval_state.has_joker("j_brainstorm"))
                and (_is_worthy_dna_clone(final_played_p2[0], eval_state) or eval_state.has_joker("j_hologram"))
            ):
                # Phase-2 non-lethal Hand-1 DNA: test all-copiers AND single-BP/BS splits under dna_safe!
                jk_p2 = eval_state.jokers
                n_j_p2 = len(jk_p2)
                cur_eff_p2 = list(cur_ord_p2) if (cur_ord_p2 and len(cur_ord_p2) == n_j_p2) else list(range(1, n_j_p2 + 1))
                dna_cands_p2: List[List[int]] = []
                all_dna_p2 = utility_joker_order(eval_state, "j_dna")
                if all_dna_p2 is not None:
                    dna_cands_p2.append(all_dna_p2)
                dna_i_p2 = next((i for i, j in enumerate(jk_p2) if not j.debuff and not j.hidden and j.key == "j_dna"), None)
                live_bps_p2 = [i + 1 for i, j in enumerate(jk_p2) if not j.debuff and not j.hidden and j.key == "j_blueprint"]
                live_bss_p2 = [i + 1 for i, j in enumerate(jk_p2) if not j.debuff and not j.hidden and j.key == "j_brainstorm"]
                if dna_i_p2 is not None and (len(live_bps_p2) + len(live_bss_p2) >= 2):
                    dna_1_p2 = dna_i_p2 + 1
                    for bp_1 in live_bps_p2:
                        sp_o = [idx for idx in cur_eff_p2 if idx != bp_1]
                        sp_o.insert(sp_o.index(dna_1_p2), bp_1)
                        if sp_o not in dna_cands_p2:
                            dna_cands_p2.append(sp_o)
                    if live_bss_p2:
                        bp_s_p2, bs_s_p2 = set(live_bps_p2), set(live_bss_p2)
                        bp_tgts_p2 = {
                            idx_1: _resolve_order_target_1b(cur_eff_p2, jk_p2, pos_c)
                            for pos_c, idx_1 in enumerate(cur_eff_p2)
                            if idx_1 in bp_s_p2
                        }
                        mid_p2 = [idx for idx in cur_eff_p2 if idx != dna_1_p2 and idx not in bp_s_p2 and idx not in bs_s_p2]
                        for bp_1 in live_bps_p2:
                            ot = bp_tgts_p2.get(bp_1)
                            if ot is not None and ot in mid_p2:
                                mid_p2.insert(mid_p2.index(ot), bp_1)
                            else:
                                mid_p2.append(bp_1)
                        bs_sp_o = [dna_1_p2] + mid_p2 + live_bss_p2
                        if bs_sp_o not in dna_cands_p2:
                            dna_cands_p2.append(bs_sp_o)
                base_dna_copies = _count_joker_key_copies([jk_p2[idx - 1] for idx in cur_eff_p2], "j_dna")
                best_dna_p2: Optional[Tuple[Tuple[int, float], List[int], ScoreResult]] = None
                for cand_d_ord in dna_cands_p2:
                    cand_d_j = [jk_p2[idx - 1] for idx in cand_d_ord]
                    d_copies = _count_joker_key_copies(cand_d_j, "j_dna")
                    if d_copies <= base_dna_copies:
                        continue
                    res_d = score_hand(eval_state, final_played_p2, chosen_held, cand_d_j)
                    if res_d.debuffed_hand:
                        continue
                    score_loss = max(0.0, best_decision.expected_score - res_d.expected_score)
                    dna_safe = (
                        res_d.min_score >= remaining
                        or res_d.expected_score >= best_decision.expected_score * 0.90
                        or (
                            best_play_clear_sel >= 0.99
                            and (best_play_mean_sel - score_loss) >= remaining * 1.15
                        )
                    )
                    if dna_safe:
                        dk = (d_copies, res_d.expected_score)
                        if best_dna_p2 is None or dk > best_dna_p2[0]:
                            best_dna_p2 = (dk, cand_d_ord, res_d)
                if best_dna_p2 is not None:
                    _, best_decision.joker_order, res_d_win = best_dna_p2
                    best_decision.expected_score = res_d_win.expected_score
                    best_decision.hand_name = res_d_win.hand_name
    return best_decision


__all__ = [
    "HandDecision",
    "solve_hand",
    "_NON_SCORING_EARLY_JOKERS",
    "_effective_eval_state",
    "_subset_obeys_forced",
    "_unknown_mark_face_pool",
    "_has_live_mark_face_synergy",
    "_keep_value",
    "_ox_target_hand",
    "_is_worthy_dna_clone",
    "_lethal_side_value",
    "_should_protect_obelisk",
    "_screen_candidate_plays",
    "_candidate_discards",
    "_quick_best_hand_score",
    "_fast_best_play_on_sim_hand",
    "_best_eye_cycle_play",
    "_sample_rollout_score",
    "_rollout_remaining_blind",
    "_build_crn_shuffles",
    "_evaluate_discard_stats",
    "_estimate_discard_ev",
]
