"""Whole-blind Common-Random-Numbers (CRN) rollout evaluator (Layer 3)."""
from __future__ import annotations

import copy
import math
import os
import random
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from balatro_ai.engine.cards import HAND_ORDER, GameState, HandInfo, JokerCard, PlayingCard, RANK_TO_ID
from balatro_ai.engine.joker_metadata import (
    CRIMSON_ZERO_SCORING_KEYS,
    NON_SCORING_EARLY_JOKERS,
)
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import ScoreResult, score_hand
from balatro_ai.solver.archetype import infer_primary_hand_and_suit
from balatro_ai.solver.deck_sim import _synth_standard_deck
from balatro_ai.solver.hand_candidates import (
    _consumable_slots_rem,
    _effective_eval_state,
    _expected_lucky_cat_xmult_gain,
    _fast_best_play_on_sim_hand,
    _has_live_mark_face_synergy,
    _is_worthy_dna_clone,
    _ox_target_hand,
    _rtb_hidden_face_prob,
    _run_horizon_factor,
    _should_protect_obelisk,
    _unknown_mark_face_pool,
)
from balatro_ai.solver.joker_order import (
    _count_joker_key_copies,
    choose_discard_joker_order,
    fast_scoring_joker_order,
)

try:
    from balatro_ai.engine._fast_core import (
        FastRolloutCtx as _FastRolloutCtx,
        FastShufflePack as _FastShufflePack,
    )
except ImportError:
    _FastRolloutCtx = None
    _FastShufflePack = None

_HAND_NAME_TO_ID_ROLL: Dict[str, int] = {name: i for i, name in enumerate(HAND_ORDER)}
_SUIT_TO_ID_ROLL: Dict[str, int] = {"Spades": 1, "Hearts": 2, "Clubs": 3, "Diamonds": 4}


def _pack_crn_shuffles(
    shuffles: List[Tuple[List[PlayingCard], Dict[int, PlayingCard]]],
) -> Optional[Any]:
    """Pre-pack CRN shuffles into a Cython FastShufflePack when enabled."""
    if _FastShufflePack is None or os.environ.get("BALATRO_AI_USE_FAST_CORE", "1") == "0":
        return None
    return _FastShufflePack(shuffles)


def _sample_rollout_score(
    sim_st: GameState,
    jokers: List[JokerCard],
    res: ScoreResult,
    rng: random.Random,
    has_sm: bool,
) -> float:
    """Exact per-trigger CRN score sampler for Bloodstone, Lucky, Space, Misprint, and fallback RNG."""
    if res.debuffed_hand:
        return 0.0
    if res.min_score >= res.expected_score or res.max_score <= res.min_score + 0.5:
        return float(res.expected_score)

    prob_normal = float(sim_st.probabilities_normal or 1.0)
    has_vamp = any(not j.debuff and not j.hidden and j.key == "j_vampire" for j in jokers)

    bs_instances = 0
    bs_odds = 2.0
    bs_xm = 1.5
    has_misprint = False
    has_space = False
    sock_extra = 0
    chad_extra = 0
    dusk_extra = 0
    selzer_extra = 0
    hack_extra = 0
    pareid = False

    n_j = len(jokers)
    for idx_j, j in enumerate(jokers):
        if j.debuff or j.hidden:
            continue
        if j.key == "j_pareidolia":
            pareid = True
        eff_j: Optional[JokerCard] = j
        if j.key in ("j_blueprint", "j_brainstorm"):
            visited = {idx_j}
            cur = idx_j + 1 if j.key == "j_blueprint" else 0
            eff_j = None
            while 0 <= cur < n_j and cur not in visited:
                visited.add(cur)
                cj = jokers[cur]
                if cj.debuff or cj.hidden:
                    break
                if cj.key == "j_blueprint":
                    cur = cur + 1
                elif cj.key == "j_brainstorm":
                    cur = 0
                else:
                    eff_j = cj
                    break
        if eff_j is None:
            continue
        if eff_j.key == "j_bloodstone":
            bs_instances += 1
            ex = eff_j.ability.get("extra", {}) if isinstance(eff_j.ability.get("extra"), dict) else {}
            bs_odds = float(ex.get("odds", 2) or 2)
            bs_xm = float(ex.get("Xmult", 1.5) or 1.5)
        elif eff_j.key == "j_misprint":
            has_misprint = True
        elif eff_j.key == "j_space":
            has_space = True
        elif eff_j.key == "j_sock_and_buskin":
            sock_extra += int(eff_j.ability.get("extra", 1) or 1)
        elif eff_j.key == "j_hanging_chad":
            chad_extra += int(eff_j.ability.get("extra", 2) or 2)
        elif eff_j.key == "j_dusk" and sim_st.hands_left <= 1:
            dusk_extra += int(eff_j.ability.get("extra", 1) or 1)
        elif eff_j.key in ("j_selzer", "j_seltzer"):
            ex_sz = eff_j.ability.get("extra")
            sz_rem = int(1 if ex_sz is None else (ex_sz.get("hands", 1) if isinstance(ex_sz, dict) else ex_sz))
            if sz_rem > 0:
                selzer_extra += 1
        elif eff_j.key == "j_hack":
            hack_extra += int(eff_j.ability.get("extra", 1) or 1)

    n_bs_trigs = 0
    n_lk_trigs = 0
    for sc_i, card in enumerate(res.scoring_cards):
        if card.debuff:
            continue
        reps = 1 + (1 if card.seal == "Red" else 0)
        if sock_extra and card.is_face(pareidolia=pareid):
            reps += sock_extra
        if chad_extra and sc_i == 0:
            reps += chad_extra
        if dusk_extra and sim_st.hands_left <= 1:
            reps += dusk_extra
        if selzer_extra:
            reps += selzer_extra
        if hack_extra and not card.is_stone and not card.hidden and card.rank_id in (2, 3, 4, 5):
            reps += hack_extra
        if bs_instances > 0 and card.is_suit("Hearts", smeared=has_sm):
            n_bs_trigs += reps * bs_instances
        if not has_vamp and card.is_lucky:
            n_lk_trigs += reps

    if n_bs_trigs > 0 and n_lk_trigs == 0 and not has_misprint and not has_space:
        p_bs = min(1.0, prob_normal / max(1.0, bs_odds))
        k_bs = sum(1 for _ in range(n_bs_trigs) if rng.random() < p_bs)
        denom = (bs_xm ** n_bs_trigs) - 1.0
        frac = ((bs_xm ** k_bs) - 1.0) / denom if denom > 1e-9 else 0.0
        if sim_st.deck == "b_plasma":
            s0 = math.sqrt(max(0.0, float(res.min_score)))
            s1 = math.sqrt(max(0.0, float(res.max_score)))
            val_sq = s0 + (s1 - s0) * frac
            return val_sq * val_sq
        return float(res.min_score) + (float(res.max_score) - float(res.min_score)) * frac

    if n_lk_trigs > 0 and n_bs_trigs == 0 and not has_misprint and not has_space:
        p_lk_m = min(1.0, prob_normal / 5.0)
        k_lk_m = sum(1 for _ in range(n_lk_trigs) if rng.random() < p_lk_m)
        frac = float(k_lk_m) / float(n_lk_trigs)
        return float(res.min_score) + (float(res.max_score) - float(res.min_score)) * frac

    if n_bs_trigs > 0 and n_lk_trigs > 0:
        p_bs = min(1.0, prob_normal / max(1.0, bs_odds))
        p_lk_m = min(1.0, prob_normal / 5.0)
        k_bs = sum(1 for _ in range(n_bs_trigs) if rng.random() < p_bs)
        k_lk_m = sum(1 for _ in range(n_lk_trigs) if rng.random() < p_lk_m)
        denom = (bs_xm ** n_bs_trigs) - 1.0
        frac_bs = ((bs_xm ** k_bs) - 1.0) / denom if denom > 1e-9 else 0.0
        frac_lk = float(k_lk_m) / float(n_lk_trigs)
        frac = 0.75 * frac_bs + 0.25 * frac_lk
        return float(res.min_score) + (float(res.max_score) - float(res.min_score)) * frac

    if has_misprint and n_bs_trigs == 0 and n_lk_trigs == 0 and not has_space:
        return float(res.min_score) + rng.random() * (float(res.max_score) - float(res.min_score))

    p_hi = max(0.0, min(1.0, (float(res.expected_score) - float(res.min_score)) / (float(res.max_score) - float(res.min_score))))
    return float(res.max_score) if rng.random() < p_hi else float(res.min_score)


def _draw_cards_into_hand(
    cur_hand: List[PlayingCard],
    draw_pile: List[PlayingCard],
    draw_idx: int,
    draw_n: int,
    blind_hid_ids: set[int],
    *,
    is_fish: bool = False,
    is_mark: bool = False,
    is_wheel: bool = False,
    pareidolia: bool = False,
    wheel_prob: float = 0.0,
    wheel_rng_r: Optional[random.Random] = None,
) -> int:
    """Draw `draw_n` cards from `draw_pile` starting at `draw_idx`, applying Fish/Mark/Wheel face-down flips."""
    if draw_n <= 0:
        return draw_idx
    drawn = draw_pile[draw_idx : draw_idx + draw_n]
    draw_idx += draw_n
    if is_fish:
        for dc in drawn:
            blind_hid_ids.add(id(dc))
    elif is_mark:
        for dc in drawn:
            if dc.is_face(pareidolia=pareidolia, ignore_debuff=True):
                blind_hid_ids.add(id(dc))
    elif is_wheel and wheel_rng_r is not None:
        for dc in drawn:
            if wheel_rng_r.random() < wheel_prob:
                blind_hid_ids.add(id(dc))
    cur_hand.extend(drawn)
    return draw_idx


def _apply_hook_discard(
    cur_hand: List[PlayingCard],
    sim_jokers: List[JokerCard],
    hook_rng_r: random.Random,
    *,
    c_slots_rem: int = 0,
    mail_rank: Optional[str] = None,
    sim_st: Optional[GameState] = None,
    is_ante8_boss: bool = False,
    blind_hid_ids: Optional[set[int]] = None,
    castle_suit: Optional[str] = None,
    has_sm: bool = False,
    purple_val: float = 3.5,
) -> Tuple[List[PlayingCard], float]:
    """Simulate The Hook's random 2-card held discard, Purple/Mail triggers, and discard-scaling jokers."""
    hk_n = min(2, len(cur_hand))
    hk_idxs = set(hook_rng_r.sample(range(len(cur_hand)), hk_n))
    hk_disc_cards = [cur_hand[idx_hk] for idx_hk in sorted(hk_idxs)]
    hook_side = 0.0
    c_slots_hk = max(0, int(c_slots_rem))
    mail_copies_hk = _count_joker_key_copies(sim_jokers, "j_mail") if mail_rank else 0
    for dc in hk_disc_cards:
        if dc.hidden or (blind_hid_ids and id(dc) in blind_hid_ids) or dc.debuff:
            continue
        if dc.seal == "Purple" and c_slots_hk > 0:
            if not is_ante8_boss:
                hook_side += purple_val
            c_slots_hk -= 1
        if mail_copies_hk > 0 and mail_rank and not dc.is_stone and dc.rank == mail_rank:
            if sim_st is not None:
                sim_st.money += 5 * mail_copies_hk
            if not is_ante8_boss:
                hook_side += 5.0 * float(mail_copies_hk)
    new_hand = [c for idx_hk, c in enumerate(cur_hand) if idx_hk not in hk_idxs]
    for j_hk in sim_jokers:
        if j_hk.debuff or j_hk.hidden:
            continue
        if j_hk.key == "j_green_joker":
            j_hk.ability["mult"] = max(0.0, float(j_hk.ability.get("mult", 0.0)) - 1.0)
        elif j_hk.key == "j_ramen":
            j_hk.ability["x_mult"] = max(1.0, float(j_hk.ability.get("x_mult", 2.0)) - 0.01 * hk_n)
        elif j_hk.key == "j_hit_the_road":
            n_jk_hk = sum(
                1 for dc in hk_disc_cards
                if not dc.hidden and not (blind_hid_ids and id(dc) in blind_hid_ids) and not dc.debuff and not dc.is_stone and dc.rank_id == 11
            )
            if n_jk_hk > 0:
                htr_s_hk = float(j_hk.ability.get("extra", 0.5) if not isinstance(j_hk.ability.get("extra"), dict) else 0.5)
                j_hk.ability["x_mult"] = float(j_hk.ability.get("x_mult", 1.0) or 1.0) + htr_s_hk * float(n_jk_hk)
        elif j_hk.key == "j_castle" and castle_suit:
            n_cs_hk = sum(
                1 for dc in hk_disc_cards
                if not dc.hidden and not (blind_hid_ids and id(dc) in blind_hid_ids) and not dc.debuff and dc.is_suit(str(castle_suit), smeared=has_sm)
            )
            if n_cs_hk > 0:
                exc_hk = dict(j_hk.ability.get("extra", {})) if isinstance(j_hk.ability.get("extra"), dict) else {}
                exc_hk["chips"] = float(exc_hk.get("chips", 0.0) or 0.0) + float(exc_hk.get("chip_mod", 3.0) or 3.0) * float(n_cs_hk)
                j_hk.ability["extra"] = exc_hk
        elif j_hk.key == "j_yorick":
            exy_hk = j_hk.ability.get("extra", {}) if isinstance(j_hk.ability.get("extra"), dict) else {}
            y_per_hk = max(1, int(exy_hk.get("discards", 23) or 23))
            y_step_hk = float(exy_hk.get("xmult", 1.0) or 1.0)
            y_rem_hk = int(j_hk.ability.get("yorick_discards", y_per_hk) or y_per_hk) - hk_n
            while y_rem_hk <= 0:
                j_hk.ability["x_mult"] = float(j_hk.ability.get("x_mult", 1.0) or 1.0) + y_step_hk
                y_rem_hk += y_per_hk
            j_hk.ability["yorick_discards"] = y_rem_hk
    return new_hand, hook_side


def _apply_play_joker_and_hand_updates(
    sim_st: GameState,
    sim_jokers: List[JokerCard],
    res: ScoreResult,
    played_cards: List[PlayingCard],
    *,
    is_mouth: bool,
    is_arm: bool,
    ante: int,
    discards_left_base: int,
    remaining_total: float,
    add_score: float,
    is_step0: bool,
    primary_hand: str = "",
    used_jokers: Optional[List[JokerCard]] = None,
) -> Tuple[float, int, Optional[PlayingCard]]:
    """Update hands_played, hand levels, and scaling/expiring jokers after a play; return (extra_side_val, dna_copies, dna_clone)."""
    extra_side_val = 0.0
    pre_hands_played = int(sim_st.hands_played)
    sim_st.hands_played += 1
    sim_st.total_hands_played += 1
    if res.debuffed_hand:
        return extra_side_val, 0, None
    if res.hand_name in sim_st.hands:
        sim_st.hands[res.hand_name].played += 1
        sim_st.hands[res.hand_name].played_this_round += 1
    if is_mouth and sim_st.blind.only_hand is None:
        sim_st.blind.only_hand = res.hand_name
    if is_arm and res.hand_name in sim_st.hands and sim_st.hands[res.hand_name].level > 1:
        hi_a = sim_st.hands[res.hand_name]
        hi_a.level -= 1
        hi_a.chips = max(0, hi_a.chips - hi_a.l_chips)
        hi_a.mult = max(1, hi_a.mult - hi_a.l_mult)
        if not (ante == 8 and sim_st.blind.boss):
            extra_side_val -= (3.5 + 0.5 * min(4, hi_a.level)) if res.hand_name == primary_hand else (1.2 + 0.25 * min(4, hi_a.level))

    u_jokers = used_jokers if used_jokers is not None else sim_jokers
    pareid_u = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in u_jokers)
    is_mark_u = sim_st.effective_blind_active() and (sim_st.blind.key == "bl_mark" or sim_st.blind.name == "The Mark")

    # Left-to-right Stage-1 Midas Mask / Vampire / DNA interaction
    # Use unstripped scoring subset from played_cards (scorer strips res.scoring_cards copies).
    dna_copies = 0
    dna_clone: Optional[PlayingCard] = None
    if pre_hands_played == 0 and len(played_cards) == 1:
        dna_copies = _count_joker_key_copies(u_jokers, "j_dna")
    has_vamp_or_midas = any(
        not j.debuff and not j.hidden and j.key in ("j_vampire", "j_midas_mask")
        for j in u_jokers
    )
    if has_vamp_or_midas:
        has_ff_u = any(not j.debuff and not j.hidden and j.key == "j_four_fingers" for j in u_jokers)
        has_sc_u = any(not j.debuff and not j.hidden and j.key == "j_shortcut" for j in u_jokers)
        has_sm_u = any(not j.debuff and not j.hidden and j.key == "j_smeared" for j in u_jokers)
        has_sp_u = any(not j.debuff and not j.hidden and j.key == "j_splash" for j in u_jokers)
        _, scoring_orig_u, _ = evaluate_poker_hand(
            played_cards,
            four_fingers=has_ff_u,
            shortcut=has_sc_u,
            smeared=has_sm_u,
            splash=has_sp_u,
        )
    else:
        scoring_orig_u = res.scoring_cards
    vampired_ids: set[int] = set()
    gold_masked_ids: set[int] = set()
    for jp_o in u_jokers:
        if jp_o.debuff or jp_o.hidden:
            continue
        jk_o = jp_o.key
        if jk_o == "j_midas_mask":
            for c in scoring_orig_u:
                if c.is_face(pareidolia=pareid_u) or (is_mark_u and c.hidden and not c.debuff):
                    gold_masked_ids.add(id(c))
                    vampired_ids.discard(id(c))
        elif jk_o == "j_vampire":
            cnt_v = 0
            for c in scoring_orig_u:
                has_enh = (c.enhancement != "none" and id(c) not in vampired_ids) or (id(c) in gold_masked_ids)
                if has_enh and not c.debuff:
                    vampired_ids.add(id(c))
                    gold_masked_ids.discard(id(c))
                    cnt_v += 1
            if cnt_v > 0:
                dv = float(jp_o.ability.get("extra", 0.1) if not isinstance(jp_o.ability.get("extra"), dict) else 0.1)
                jp_o.ability["x_mult"] = float(jp_o.ability.get("x_mult", 1.0) or 1.0) + dv * float(cnt_v)
        elif jk_o == "j_dna" and dna_copies > 0 and dna_clone is None:
            dc_src = played_cards[0]
            dna_clone = copy.copy(dc_src)
            dna_clone.forced_selection = False
            dna_clone.hidden = False
            if id(dc_src) in vampired_ids:
                dna_clone.enhancement = "none"
            elif id(dc_src) in gold_masked_ids:
                dna_clone.enhancement = "m_gold"
    if dna_copies > 0 and dna_clone is None:
        dna_clone = copy.copy(played_cards[0])
        dna_clone.forced_selection = False
        dna_clone.hidden = False

    # Exact Wee retrigger count (with Blueprint/Brainstorm copies of retriggers)
    has_wee_u = any(not j.debuff and not j.hidden and j.key == "j_wee" for j in sim_jokers)
    twos_trigs = 0
    if has_wee_u:
        chad_e = 2 * _count_joker_key_copies(u_jokers, "j_hanging_chad")
        sock_e = _count_joker_key_copies(u_jokers, "j_sock_and_buskin")
        hack_e = _count_joker_key_copies(u_jokers, "j_hack")
        dusk_e = _count_joker_key_copies(u_jokers, "j_dusk") if sim_st.hands_left <= 1 else 0
        selz_e = _count_joker_key_copies(u_jokers, "j_selzer")
        for idx_s, c in enumerate(res.scoring_cards):
            if c.debuff or c.hidden or c.is_stone or c.rank_id != 2:
                continue
            reps = 1 + (1 if c.seal == "Red" else 0) + (chad_e if idx_s == 0 else 0) + dusk_e + selz_e + hack_e
            if sock_e and pareid_u:
                reps += sock_e
            twos_trigs += reps

    # Expected Lucky Cat xMult gain across active Lucky Cats
    active_cats = [j for j in sim_jokers if not j.debuff and not j.hidden and j.key == "j_lucky_cat"]
    lc_total_gain = _expected_lucky_cat_xmult_gain(sim_st, u_jokers, res) if active_cats else 0.0
    lc_extra_sum = sum(float(j.ability.get("extra", 0.25) or 0.25) for j in active_cats) if lc_total_gain > 0.0 else 0.0

    for jp in sim_jokers:
        if jp.debuff or jp.hidden:
            continue
        if jp.key == "j_green_joker":
            jp.ability["mult"] = float(jp.ability.get("mult", 0.0)) + 1.0
        elif jp.key == "j_ride_the_bus" and not res.resets_ride_the_bus:
            jp.ability["mult"] = float(jp.ability.get("mult", 0.0)) + 1.0
        elif jp.key == "j_obelisk" and not res.resets_obelisk:
            delta_ob = float(jp.ability.get("extra", 0.2) if not isinstance(jp.ability.get("extra"), dict) else 0.2)
            jp.ability["x_mult"] = float(jp.ability.get("x_mult", 1.0)) + delta_ob
        elif jp.key == "j_trousers" and res.hand_name in ("Two Pair", "Full House"):
            jp.ability["mult"] = float(jp.ability.get("mult", 0.0)) + 2.0
        elif jp.key == "j_square" and len(played_cards) == 4:
            exs = dict(jp.ability.get("extra", {})) if isinstance(jp.ability.get("extra"), dict) else {}
            exs["chips"] = float(exs.get("chips", 0.0)) + 4.0
            jp.ability["extra"] = exs
            has_live_half = any(not jh.debuff and not jh.hidden and jh.key == "j_half" for jh in sim_jokers)
            if not is_step0 and (not has_live_half or add_score >= remaining_total * 0.65):
                extra_side_val += 0.65
        elif jp.key == "j_runner" and res.hand_name in ("Straight", "Straight Flush"):
            exr = dict(jp.ability.get("extra", {})) if isinstance(jp.ability.get("extra"), dict) else {}
            exr["chips"] = float(exr.get("chips", 0.0)) + 15.0
            jp.ability["extra"] = exr
        elif jp.key == "j_wee" and twos_trigs > 0:
            exw = dict(jp.ability.get("extra", {})) if isinstance(jp.ability.get("extra"), dict) else {}
            exw["chips"] = float(exw.get("chips", 0.0) or 0.0) + float(exw.get("chip_mod", 8.0) or 8.0) * float(twos_trigs)
            jp.ability["extra"] = exw
        elif jp.key == "j_hologram" and dna_copies > 0:
            dh = float(jp.ability.get("extra", 0.25) if not isinstance(jp.ability.get("extra"), dict) else 0.25)
            jp.ability["x_mult"] = float(jp.ability.get("x_mult", 1.0) or 1.0) + dh * float(dna_copies)
        elif jp.key == "j_lucky_cat" and lc_total_gain > 0.0 and lc_extra_sum > 0.0:
            cat_share = float(jp.ability.get("extra", 0.25) or 0.25) / lc_extra_sum
            jp.ability["x_mult"] = float(jp.ability.get("x_mult", 1.0) or 1.0) + lc_total_gain * cat_share
        elif jp.key == "j_ice_cream" and isinstance(jp.ability.get("extra"), dict):
            exi = dict(jp.ability["extra"])
            rem_ic = max(0, int(exi.get("chips", 100)) - int(exi.get("chip_mod", 5)))
            exi["chips"] = rem_ic
            jp.ability["extra"] = exi
            if rem_ic <= 0:
                jp.debuff = True
        elif jp.key in ("j_selzer", "j_seltzer"):
            ex_sz = jp.ability.get("extra")
            if isinstance(ex_sz, dict):
                exs_z = dict(ex_sz)
                rem_sz = max(0, int(exs_z.get("hands", 10)) - 1)
                exs_z["hands"] = rem_sz
                jp.ability["extra"] = exs_z
            else:
                rem_sz = max(0, int(10 if ex_sz is None else ex_sz) - 1)
                jp.ability["extra"] = rem_sz
            if rem_sz <= 0:
                jp.debuff = True
            if is_step0 and ante >= 7 and add_score < remaining_total * 0.25 and rem_sz <= 2 and discards_left_base > 0:
                extra_side_val -= 8.0
        elif jp.key == "j_loyalty_card" and jp.ability.get("loyalty_remaining") is not None:
            ex_l = jp.ability.get("extra") if isinstance(jp.ability.get("extra"), dict) else {}
            ev_l = int(ex_l.get("every", 5) or 5)
            rem_l = int(jp.ability.get("loyalty_remaining") or 0) - 1
            jp.ability["loyalty_remaining"] = ev_l if rem_l < 0 else rem_l
    return extra_side_val, dna_copies, dna_clone


_MASK64 = 0xFFFFFFFFFFFFFFFF


def _crimson_next_victim(
    jokers: List[JokerCard],
    perm_debuff: List[bool],
    rng_sample_idx: int,
    hl: int,
    base_hands_left: int,
) -> None:
    """Apply true non-repeating Crimson Heart Markov transition (bit-exact with Cython)."""
    n_j = len(jokers)
    if n_j <= 0:
        return
    is_dead: List[bool] = [False] * n_j
    prev_v = -1
    for i in range(n_j):
        j = jokers[i]
        dead_i = bool(perm_debuff[i])
        if not dead_i and j.debuff:
            if j.key == "j_ice_cream":
                ex_i = j.ability.get("extra")
                if isinstance(ex_i, dict):
                    chips_i = ex_i.get("chips")
                    if float(0.0 if chips_i is None else chips_i) <= 0.0:
                        dead_i = True
            elif j.key in ("j_selzer", "j_seltzer"):
                ex_s = j.ability.get("extra")
                if ex_s is not None and not isinstance(ex_s, dict) and float(ex_s) <= 0.0:
                    dead_i = True
        is_dead[i] = dead_i
        if prev_v < 0 and j.debuff and not dead_i and not j.hidden:
            prev_v = i

    pool = [i for i in range(n_j) if not is_dead[i] and not jokers[i].hidden and i != prev_v]
    if not pool:
        pool = [i for i in range(n_j) if not is_dead[i] and not jokers[i].hidden]
    if not pool:
        return

    if hl == base_hands_left - 1:
        pick_idx = rng_sample_idx % len(pool)
    else:
        z = (
            ((rng_sample_idx + 1) & _MASK64) * 0x9E3779B97F4A7C15
            + ((hl + 1) & _MASK64) * 0x517CC1B727220A95
        ) & _MASK64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        z = (z ^ (z >> 31)) & _MASK64
        pick_idx = (z >> 16) % len(pool)

    chosen = pool[pick_idx]
    for i in range(n_j):
        jokers[i].debuff = bool(is_dead[i] or i == chosen)


def _mask_hidden_hand_cards(
    cur_hand: List[PlayingCard],
    blind_hid_ids: set[int],
    bell_fc: Optional[PlayingCard],
) -> Tuple[List[PlayingCard], Dict[int, int], Optional[PlayingCard]]:
    """Build masked hand copies hiding face-down card identities during infoset play selection."""
    if blind_hid_ids or any(c.hidden for c in cur_hand):
        masked_hand: List[PlayingCard] = []
        mask_to_pos: Dict[int, int] = {}
        masked_bell_fc: Optional[PlayingCard] = None
        for pos_m, c_m in enumerate(cur_hand):
            if c_m.hidden or id(c_m) in blind_hid_ids:
                mc = PlayingCard(
                    index=c_m.index,
                    sort_id=c_m.sort_id,
                    hidden=True,
                    rank=None,
                    rank_id=0,
                    suit=None,
                    base_chips=0,
                    bonus_chips=0,
                    enhancement="none",
                    edition=None,
                    seal=None,
                    debuff=c_m.debuff,
                    forced_selection=c_m.forced_selection,
                )
                masked_hand.append(mc)
                mask_to_pos[id(mc)] = pos_m
                if c_m is bell_fc:
                    masked_bell_fc = mc
            else:
                masked_hand.append(c_m)
                mask_to_pos[id(c_m)] = pos_m
                if c_m is bell_fc:
                    masked_bell_fc = c_m
        return masked_hand, mask_to_pos, masked_bell_fc
    return cur_hand, {id(c_m): pos_m for pos_m, c_m in enumerate(cur_hand)}, bell_fc


def _choose_followup_discard(
    cur_hand: List[PlayingCard],
    blind_hid_ids: set[int],
    sim_jokers: List[JokerCard],
    sim_st: GameState,
    hl: int,
    p_sc: float,
    flush_arch: bool,
    has_bb: bool,
    has_sm: bool,
    pareidolia: bool,
    anc_suit_roll: str,
    debuff_suit_roll: Optional[str],
    is_fish: bool,
    is_house: bool,
    is_wheel: bool,
    is_serpent: bool,
    bell_fc: Optional[PlayingCard],
    need_now: Optional[float] = None,
    primary_hand: str = "",
    disc_used: int = 1,
    c_slots_rem: int = 1,
) -> List[PlayingCard]:
    """Select cards to discard during follow-up rollout steps."""
    vis_now = [c for c in cur_hand if not c.hidden and id(c) not in blind_hid_ids]
    hid_now = [c for c in cur_hand if c.hidden or id(c) in blind_hid_ids]
    live_jk = {j.key for j in sim_jokers if not j.debuff and not j.hidden}
    has_baron_fd = "j_baron" in live_jk
    has_stm_fd = "j_shoot_the_moon" in live_jk
    has_photo_fd = "j_photograph" in live_jk
    has_trib_fd = "j_triboulet" in live_jk
    has_runner_fd = "j_runner" in live_jk
    has_order_fd = "j_order" in live_jk
    has_sc_fd = "j_shortcut" in live_jk
    has_ff_fd = "j_four_fingers" in live_jk
    has_htr_fd = "j_hit_the_road" in live_jk
    has_mail_fd = "j_mail" in live_jk
    has_castle_fd = "j_castle" in live_jk
    has_burnt_fd = "j_burnt" in live_jk
    has_blood_fd = "j_bloodstone" in live_jk
    has_arrow_fd = "j_arrowhead" in live_jk
    has_onyx_fd = "j_onyx_agate" in live_jk
    mail_rk_fd = RANK_TO_ID.get(str((sim_st.targets or {}).get("mail_rank") or ""), 0) if has_mail_fd else 0
    cast_s_fd = str((sim_st.targets or {}).get("castle_suit") or "") if has_castle_fd else ""

    prot_face_ids: set[int] = set()
    if (has_photo_fd or has_trib_fd) and not flush_arch:
        f_pool = [
            c for c in vis_now
            if not c.debuff and not c.is_stone and (
                (c.rank_id in (12, 13)) if (has_trib_fd and not has_photo_fd) else c.is_face(pareidolia=pareidolia)
            )
            and (not has_bb or c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
        ]
        f_pool.sort(
            key=lambda c: (
                1 if (has_bb and (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))) else 0,
                1 if c.is_glass else 0,
                c.rank_id,
                c.base_chips,
            ),
            reverse=True,
        )
        prot_face_ids = {id(c) for c in f_pool[:2]}

    def _is_prot_fd(c: PlayingCard) -> bool:
        if c.hidden or id(c) in blind_hid_ids:
            return False
        if c.debuff:
            return False
        if c.seal == "Blue":
            return True
        if c.is_steel or c.is_gold or c.is_glass:
            return True
        if not c.is_stone:
            if has_baron_fd and c.rank_id == 13:
                return True
            if has_stm_fd and c.rank_id == 12:
                return True
        if id(c) in prot_face_ids:
            return True
        return False

    def _disc_pri_fd(c: PlayingCard) -> int:
        if c.hidden or id(c) in blind_hid_ids:
            return 0
        if c.debuff:
            return -20
        sc_p = c.base_chips
        if has_mail_fd and mail_rk_fd and not c.is_stone and c.rank_id == mail_rk_fd:
            sc_p -= 60
        if has_htr_fd and not c.is_stone and c.rank_id == 11:
            sc_p -= 50
        if has_castle_fd and cast_s_fd and c.is_suit(cast_s_fd, smeared=has_sm, ignore_debuff=False):
            sc_p -= 40
        if c.seal == "Purple" and c_slots_rem > 0:
            sc_p -= 30
        return sc_p

    is_eye_fd = sim_st.effective_blind_active() and (sim_st.blind.key == "bl_eye" or sim_st.blind.name == "The Eye")
    eye_flush_spent = is_eye_fd and sim_st.hands.get("Flush") is not None and sim_st.hands["Flush"].played_this_round > 0
    eye_straight_spent = is_eye_fd and sim_st.hands.get("Straight") is not None and sim_st.hands["Straight"].played_this_round > 0
    pr_lk = is_eye_fd and sim_st.hands.get("Pair") is not None and sim_st.hands["Pair"].played_this_round > 0
    tp_lk = is_eye_fd and sim_st.hands.get("Two Pair") is not None and sim_st.hands["Two Pair"].played_this_round > 0
    tk_lk = is_eye_fd and sim_st.hands.get("Three of a Kind") is not None and sim_st.hands["Three of a Kind"].played_this_round > 0
    fh_lk = is_eye_fd and sim_st.hands.get("Full House") is not None and sim_st.hands["Full House"].played_this_round > 0
    fk_lk = is_eye_fd and sim_st.hands.get("Four of a Kind") is not None and sim_st.hands["Four of a Kind"].played_this_round > 0
    is_mouth_fd = sim_st.effective_blind_active() and (sim_st.blind.key == "bl_mouth" or sim_st.blind.name == "The Mouth")
    mouth_oh_fd = sim_st.blind.only_hand if is_mouth_fd else None
    mouth_force_flush = mouth_oh_fd in ("Flush", "Straight Flush", "Flush House", "Flush Five")
    mouth_force_straight = mouth_oh_fd in ("Straight", "Straight Flush")
    mouth_block_flush = (mouth_oh_fd is not None) and not mouth_force_flush
    mouth_block_straight = (mouth_oh_fd is not None) and not mouth_force_straight
    has_ready_pr_eye = True
    eye_fl_sw = False
    eye_st_sw = False
    eff_str_base_fd = (not eye_straight_spent) and (not mouth_block_straight) and (primary_hand == "Straight" or has_runner_fd or has_order_fd or has_sc_fd)
    if is_eye_fd and pr_lk and tp_lk:
        rc_eye = Counter(c.rank_id for c in vis_now if not c.is_stone and not c.debuff and 2 <= c.rank_id <= 14)
        max_pair_eye = max(rc_eye.values(), default=0)
        n_pairs_eye = sum(1 for v in rc_eye.values() if v >= 2)
        max_suit_eye = 0
        for s_e in ("Spades", "Hearts", "Clubs", "Diamonds"):
            if debuff_suit_roll and s_e == debuff_suit_roll:
                continue
            cnt_e = sum(1 for c in vis_now if not c.debuff and c.is_suit(s_e, smeared=has_sm, ignore_debuff=True))
            if cnt_e > max_suit_eye:
                max_suit_eye = cnt_e
        has_ready_pr_eye = (
            (max_pair_eye >= 2 and not pr_lk)
            or (n_pairs_eye >= 2 and not tp_lk)
            or (max_pair_eye >= 3 and not tk_lk)
            or (max_pair_eye >= 3 and n_pairs_eye >= 2 and not fh_lk)
            or (max_pair_eye >= 4 and not fk_lk)
        )
        eye_fl_sw = (
            (not has_ready_pr_eye)
            and (not flush_arch) and (not eff_str_base_fd) and (not has_bb)
            and (not eye_flush_spent) and max_suit_eye >= 3
        )
        eye_st_sw = (
            (not has_ready_pr_eye)
            and (not flush_arch) and (not eff_str_base_fd) and (not has_bb)
            and (not eye_fl_sw) and (not eye_straight_spent)
        )
    eff_flush_fd = mouth_force_flush or ((flush_arch or eye_fl_sw) and not eye_flush_spent and not mouth_block_flush)

    drop_c: List[PlayingCard] = []
    if (is_fish or is_house or is_wheel) and len(hid_now) >= (3 if is_wheel else 1):
        drop_c = list(hid_now[:5])
        if is_fish and len(drop_c) < 5 and vis_now:
            rc_f = Counter(c.rank_id for c in vis_now if not c.is_stone and not c.debuff and 2 <= c.rank_id <= 14)
            best_sf, best_sf_cnt = "", 0
            if eff_flush_fd:
                for s_f in ("Spades", "Hearts", "Clubs", "Diamonds"):
                    if debuff_suit_roll and s_f == debuff_suit_roll:
                        continue
                    cnt_sf = sum(1 for c in vis_now if not c.debuff and c.is_suit(s_f, smeared=has_sm, ignore_debuff=True))
                    if cnt_sf > best_sf_cnt:
                        best_sf_cnt, best_sf = cnt_sf, s_f
            pad_f = sorted(
                [
                    c for c in vis_now
                    if not _is_prot_fd(c)
                    and (
                        c.debuff
                        or (
                            (c.is_stone or rc_f.get(c.rank_id, 0) < 2)
                            and not (eff_flush_fd and best_sf_cnt >= 3 and c.is_suit(best_sf, smeared=has_sm, ignore_debuff=True))
                        )
                    )
                ],
                key=_disc_pri_fd,
            )
            drop_c.extend(pad_f[: 5 - len(drop_c)])
    elif has_burnt_fd and disc_used == 0 and vis_now:
        unprot_v = [c for c in vis_now if not _is_prot_fd(c)]
        if primary_hand == "High Card" and unprot_v:
            drop_c = [min(unprot_v, key=_disc_pri_fd)]
        elif primary_hand == "Pair":
            rc_bu: Dict[int, List[PlayingCard]] = {}
            for c in unprot_v:
                if not c.is_stone and 2 <= c.rank_id <= 14:
                    rc_bu.setdefault(c.rank_id, []).append(c)
            pr_bu = sorted((g for g in rc_bu.values() if len(g) >= 2), key=lambda g: (len(g), g[0].rank_id))
            if pr_bu and (len(pr_bu) >= 2 or hl >= 2):
                drop_c = pr_bu[0][:2]
        elif flush_arch and hl >= 2:
            req_bu = 4 if has_ff_fd else 5
            for s_bu in ("Spades", "Hearts", "Clubs", "Diamonds"):
                sc_bu = [c for c in unprot_v if c.is_suit(s_bu, smeared=has_sm, ignore_debuff=True)]
                if len(sc_bu) >= req_bu:
                    drop_c = sc_bu[:5]
                    break
    if not drop_c and eff_flush_fd:
        fl_lv_roll = sim_st.hands["Flush"].level if "Flush" in sim_st.hands else 1
        anc_w_roll = 1.5 if fl_lv_roll >= 6 else 2.5
        best_s = max(
            ("Spades", "Hearts", "Clubs", "Diamonds"),
            key=lambda s: (
                sum(1 for c in vis_now if c.is_suit(s, smeared=has_sm, ignore_debuff=True))
                - (10.0 if (debuff_suit_roll and s == debuff_suit_roll) else 0.0)
                + (anc_w_roll if (anc_suit_roll and anc_suit_roll != "__ROTATING__" and s == anc_suit_roll and s != debuff_suit_roll) else 0.0)
                + (1.2 if (has_blood_fd and s == "Hearts" and s != debuff_suit_roll) else 0.0)
                + (1.0 if (has_onyx_fd and s == "Clubs" and s != debuff_suit_roll) else 0.0)
                + (0.8 if (has_arrow_fd and s == "Spades" and s != debuff_suit_roll) else 0.0)
            ),
        )
        off_fl = [c for c in cur_hand if c.hidden or id(c) in blind_hid_ids or not c.is_suit(best_s, smeared=has_sm, ignore_debuff=True)]
        unprot_fl = [c for c in off_fl if not _is_prot_fd(c)]
        pool_fl = unprot_fl if unprot_fl else off_fl
        drop_c = sorted(pool_fl, key=_disc_pri_fd)[:5]
    elif not drop_c and has_bb and not mouth_force_straight:
        reds_c = [c for c in vis_now if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))]
        has_face_xm_r = has_photo_fd or has_trib_fd
        if reds_c and has_face_xm_r:
            black_faces_r = [c for c in vis_now if c not in reds_c and not c.debuff and c.is_face(pareidolia=pareidolia)]
            red_faces_r = [c for c in reds_c if not c.debuff and c.is_face(pareidolia=pareidolia)]
            if not black_faces_r and red_faces_r:
                keep_rf = max(red_faces_r, key=lambda c: (c.is_glass, c.base_chips, c.rank_id))
                reds_c = [c for c in reds_c if c is not keep_rf]
        if reds_c:
            unprot_r = [c for c in reds_c if not _is_prot_fd(c)]
            pool_r = unprot_r if unprot_r else reds_c
            drop_c = sorted(pool_r, key=_disc_pri_fd)[:5]
            if hl == 1 and len(drop_c) < 4:
                rc_bb = Counter(c.rank_id for c in vis_now if not c.is_stone and not c.debuff)
                if max(rc_bb.values(), default=0) < 2:
                    d_set_bb = {id(x) for x in drop_c}
                    extra_bb = sorted(
                        [c for c in vis_now if id(c) not in d_set_bb and not _is_prot_fd(c)],
                        key=_disc_pri_fd,
                    )
                    drop_c.extend(extra_bb[: min(5 - len(drop_c), max(0, len(vis_now) - len(drop_c) - 3))])
    if not drop_c and (mouth_force_straight or ((not eff_flush_fd) and (not has_bb) and (not eye_straight_spent) and (not mouth_block_straight) and (primary_hand == "Straight" or has_runner_fd or has_order_fd or has_sc_fd or eye_st_sw))):
        rc_st = Counter(c.rank_id for c in vis_now if not c.is_stone and not c.debuff and 2 <= c.rank_id <= 14)
        req_st = 4 if has_ff_fd else 5
        has_str_now = False
        s_len_fd, s_skip_fd = 0, False
        for r_st in range(1, 15):
            if rc_st.get(14 if r_st == 1 else r_st, 0) > 0:
                s_len_fd += 1
                s_skip_fd = False
                if s_len_fd >= req_st:
                    has_str_now = True
                    break
            elif has_sc_fd and not s_skip_fd and r_st != 14:
                s_skip_fd = True
            else:
                s_len_fd = 0
                s_skip_fd = False
        if not has_str_now:
            w_span_fd = 7 if has_sc_fd else 5
            best_cov_fd, best_hi_fd = -1, 14
            for hi_fd in range(14, 4, -1):
                lo_fd = max(1, hi_fd - w_span_fd + 1)
                cov_fd = sum(1 for r_it in range(lo_fd, hi_fd + 1) if rc_st.get(14 if r_it == 1 else r_it, 0) > 0)
                if cov_fd > best_cov_fd:
                    best_cov_fd, best_hi_fd = cov_fd, hi_fd
            if best_cov_fd >= (2 if mouth_force_straight else 3):
                lo_fd = max(1, best_hi_fd - w_span_fd + 1)
                win_rks_fd = {14 if r_it == 1 else r_it for r_it in range(lo_fd, best_hi_fd + 1)}
                keep_st_ids: set[int] = set()
                for rk_w in win_rks_fd:
                    cand_rk = [c for c in vis_now if not c.is_stone and c.rank_id == rk_w]
                    if cand_rk:
                        best_crk = max(cand_rk, key=lambda c: (0 if c.debuff else 100) - (50 if _is_prot_fd(c) else 0) + c.base_chips)
                        keep_st_ids.add(id(best_crk))
                off_st = [c for c in cur_hand if id(c) not in keep_st_ids and not _is_prot_fd(c)]
                if off_st:
                    drop_c = sorted(off_st, key=_disc_pri_fd)[:5]
    if not drop_c and not eye_flush_spent and not mouth_block_flush and sim_st.ante <= 2 and not any(
        not j.debuff and not j.hidden and j.key not in NON_SCORING_EARLY_JOKERS
        for j in sim_jokers
    ):
        min_suit_keep = 3 if (sim_st.ante == 1 and p_sc < 95.0) else 4
        best_s0 = max(
            ("Spades", "Hearts", "Clubs", "Diamonds"),
            key=lambda s: (
                sum(1 for c in vis_now if not c.debuff and c.is_suit(s, smeared=has_sm, ignore_debuff=True)),
                sum(c.base_chips for c in vis_now if not c.debuff and c.is_suit(s, smeared=has_sm, ignore_debuff=True)),
            ),
        )
        if sum(1 for c in vis_now if not c.debuff and c.is_suit(best_s0, smeared=has_sm, ignore_debuff=True)) >= min_suit_keep:
            off_a1 = [c for c in cur_hand if id(c) in blind_hid_ids or c.debuff or not c.is_suit(best_s0, smeared=has_sm, ignore_debuff=True)]
            unprot_a1 = [c for c in off_a1 if not _is_prot_fd(c)]
            pool_a1 = unprot_a1 if unprot_a1 else off_a1
            drop_c = sorted(pool_a1, key=_disc_pri_fd)[:5]
    if not drop_c:
        is_mark_keep_hid = (
            sim_st.effective_blind_active()
            and (sim_st.blind.key == "bl_mark" or sim_st.blind.name == "The Mark")
            and any(
                not j.debuff and not j.hidden and j.key in ("j_photograph", "j_triboulet", "j_baron", "j_shoot_the_moon", "j_sock_and_buskin")
                for j in sim_jokers
            )
        )
        rc = Counter(c.rank_id for c in vis_now if not c.is_stone and not c.debuff)
        max_pair_c = max(rc.values(), default=0)
        if has_htr_fd:
            jacks_fd = [c for c in vis_now if not c.debuff and not c.is_stone and c.rank_id == 11 and not _is_prot_fd(c)]
            if jacks_fd:
                j_ids_fd = {id(x) for x in jacks_fd}
                drop_c = list(jacks_fd[:5])
                if len(drop_c) < 5:
                    pad_htr = sorted(
                        [
                            c for c in cur_hand
                            if id(c) not in j_ids_fd
                            and not _is_prot_fd(c)
                            and (c.debuff or ((c.hidden or id(c) in blind_hid_ids) and not is_mark_keep_hid) or (not c.hidden and id(c) not in blind_hid_ids and rc[c.rank_id] < 2))
                        ],
                        key=_disc_pri_fd,
                    )
                    drop_c.extend(pad_htr[: 5 - len(drop_c)])
        owns_trib_fd = any(
            not j.hidden and j.key == "j_triboulet" and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
            for j in sim_jokers
        )
        trib_missing_kq_pair = owns_trib_fd and rc.get(12, 0) < 2 and rc.get(13, 0) < 2
        if not drop_c and trib_missing_kq_pair:
            non_kq = [
                c for c in cur_hand
                if c.debuff
                or ((c.hidden or id(c) in blind_hid_ids) and not is_mark_keep_hid)
                or (
                    not c.hidden
                    and id(c) not in blind_hid_ids
                    and (c.is_stone or c.rank_id not in (12, 13))
                    and not _is_prot_fd(c)
                )
            ]
            non_kq.sort(key=lambda c: (0 if c.debuff else 1, 0 if rc.get(c.rank_id, 0) < 2 else 1, _disc_pri_fd(c)))
            if non_kq:
                drop_c = non_kq[: min(5, len(non_kq))]
        if not drop_c:
            has_sd_fd = any(not j.debuff and not j.hidden and j.key == "j_seeing_double" for j in sim_jokers)
            protect_sd_id: Optional[int] = None
            if has_sd_fd and not flush_arch and not has_bb:
                pair_has_club = any(
                    not c.debuff and not c.is_stone and rc.get(c.rank_id, 0) >= 2 and c.is_suit("Clubs", smeared=has_sm, ignore_debuff=False)
                    for c in vis_now
                )
                if not pair_has_club:
                    live_clubs = [
                        c for c in vis_now
                        if not c.debuff and not c.is_stone and c.is_suit("Clubs", smeared=has_sm, ignore_debuff=False)
                    ]
                    if live_clubs:
                        protect_sd_card = max(live_clubs, key=lambda c: (c.base_chips, c.rank_id))
                        protect_sd_id = id(protect_sd_card)
            non_p = [
                c for c in cur_hand
                if (
                    c.debuff
                    or ((c.hidden or id(c) in blind_hid_ids) and not is_mark_keep_hid)
                    or (not c.hidden and id(c) not in blind_hid_ids and rc[c.rank_id] < 2)
                )
                and id(c) != protect_sd_id
            ]
            if not non_p and protect_sd_id is not None:
                non_p = [c for c in cur_hand if id(c) == protect_sd_id]
            unprot_np = [c for c in non_p if not _is_prot_fd(c)]
            if unprot_np:
                unprot_np.sort(
                    key=lambda c: (
                        0 if c.debuff else (1 if ((c.hidden or id(c) in blind_hid_ids) and is_mark_keep_hid) else 0),
                        10 if ((c.hidden or id(c) in blind_hid_ids) and is_mark_keep_hid) else _disc_pri_fd(c),
                    )
                )
                allow_5 = (hl == 1) or (
                    need_now is not None
                    and (p_sc * hl < need_now or (max_pair_c < 2 and p_sc < need_now * 0.35))
                ) or (is_eye_fd and pr_lk and tp_lk and not has_ready_pr_eye)
                drop_c = unprot_np[: min(5 if allow_5 else 4, len(unprot_np))]
            elif (hl == 1 or mouth_oh_fd in ("Three of a Kind", "Four of a Kind", "Five of a Kind") or (is_eye_fd and pr_lk and tp_lk)) and not non_p:
                def _all_paired_keep_rk(r_ap: int) -> Tuple[int, int, int]:
                    sd_rk_hit = 0
                    if has_sd_fd and rc[r_ap] >= 2:
                        r_live = [c for c in vis_now if not c.debuff and not c.is_stone and c.rank_id == r_ap]
                        for ca in r_live:
                            if ca.is_suit("Clubs", smeared=has_sm, ignore_debuff=False):
                                if any(
                                    cb is not ca and (
                                        cb.is_suit("Hearts", smeared=has_sm, ignore_debuff=False)
                                        or cb.is_suit("Diamonds", smeared=has_sm, ignore_debuff=False)
                                        or cb.is_suit("Spades", smeared=has_sm, ignore_debuff=False)
                                    )
                                    for cb in r_live
                                ):
                                    sd_rk_hit = 1
                                    break
                    return (rc[r_ap], sd_rk_hit, r_ap)
                best_r = max(rc.keys(), key=_all_paired_keep_rk) if rc else -1
                cand_d = [
                    c for c in cur_hand
                    if ((c.hidden or id(c) in blind_hid_ids) and not is_mark_keep_hid)
                    or (not c.hidden and id(c) not in blind_hid_ids and c.rank_id != best_r and not _is_prot_fd(c))
                ]
                drop_c = cand_d[: min(5, len(cand_d))]
            elif non_p:
                non_p.sort(key=lambda c: (0 if c.debuff else 1, _disc_pri_fd(c)))
                drop_c = non_p[: min(5 if hl == 1 else 4, len(non_p))]
    if is_serpent:
        if has_bb and len(drop_c) > 3:
            drop_c = drop_c[:3]
        elif not has_bb and len(drop_c) > 1:
            drop_c = drop_c[:1]
    if bell_fc is not None and drop_c and all(c is not bell_fc for c in drop_c):
        if len(drop_c) < 5:
            drop_c = list(drop_c) + [bell_fc]
        else:
            drop_c = list(drop_c[:-1]) + [bell_fc]
    return drop_c


def _score_terminal_trajectory(
    base_state: GameState,
    cur_chips: float,
    start_chips: float,
    target_chips: float,
    remaining_total: float,
    hl: int,
    dl: int,
    dollar_per_hand: float,
    side_val: float,
    win_only_dol_val: float,
    trash_hand_pen: float,
    cur_hand: List[PlayingCard],
    blind_hid_ids: set[int],
    mr_bones_roll: bool,
    bones_target_roll: float,
    is_crimson: bool,
    cont_mult: float = 1.0,
    c_slots_rem: Optional[int] = None,
    mime_reps: int = 0,
    last_hand_name: Optional[str] = None,
    primary_hand: str = "",
    shadow_weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, float]:
    """Compute `(added_score, clear_inc, util_inc)` for a single finished rollout trajectory."""
    added_score = max(0.0, cur_chips - start_chips)
    if cur_chips >= target_chips:
        if base_state.ante == 8 and base_state.blind.boss:
            return added_score, 1.0, 1.0 - trash_hand_pen
        if shadow_weights is not None:
            hand_dol = hl * dollar_per_hand
            end_bonus = hand_dol + side_val + win_only_dol_val
            if base_state.deck == "b_green":
                end_bonus += float(dl)
            sw_b = float(shadow_weights["blue_seal_val"]) if "blue_seal_val" in shadow_weights else None
            sw_g = float(shadow_weights["gold_card_val"]) if "gold_card_val" in shadow_weights else None
            c_slots_end = _consumable_slots_rem(base_state) if c_slots_rem is None else max(0, int(c_slots_rem))
            for hc in cur_hand:
                if id(hc) in blind_hid_ids or hc.hidden:
                    continue
                if not hc.debuff and hc.seal == "Blue" and c_slots_end > 0:
                    b_trigs = min(c_slots_end, 1 + mime_reps)
                    if sw_b is not None:
                        b_val = sw_b if (last_hand_name and last_hand_name == primary_hand) else (0.45 * sw_b if last_hand_name else 0.70 * sw_b)
                    else:
                        b_val = 6.5 if (last_hand_name and last_hand_name == primary_hand) else (3.0 if last_hand_name else 4.5)
                    end_bonus += b_val * float(b_trigs)
                    c_slots_end -= b_trigs
                if hc.is_gold and not hc.debuff:
                    g_trigs = 1 + (1 if hc.seal == "Red" else 0) + mime_reps
                    g_val = sw_g if sw_g is not None else 3.0
                    end_bonus += g_val * float(g_trigs)
            end_w = float(shadow_weights["end_w"]) if "end_w" in shadow_weights else (0.005 if base_state.ante >= 5 else 0.018)
            util_inc = cont_mult + end_w * max(-40.0, min(80.0, end_bonus)) - trash_hand_pen
            return added_score, cont_mult, util_inc
        hand_dol = hl * dollar_per_hand * (0.55 if base_state.ante <= 2 else 1.0)
        end_bonus = hand_dol + side_val + win_only_dol_val
        if base_state.deck == "b_green":
            end_bonus += dl * (0.55 if base_state.ante <= 2 else 1.0)
        c_slots_end = _consumable_slots_rem(base_state) if c_slots_rem is None else max(0, int(c_slots_rem))
        for hc in cur_hand:
            if id(hc) in blind_hid_ids or hc.hidden:
                continue
            if not hc.debuff and hc.seal == "Blue" and c_slots_end > 0:
                b_trigs = min(c_slots_end, 1 + mime_reps)
                b_val = 6.5 if (last_hand_name and last_hand_name == primary_hand) else (3.0 if last_hand_name else 4.5)
                end_bonus += b_val * float(b_trigs)
                c_slots_end -= b_trigs
            if hc.is_gold and not hc.debuff:
                g_trigs = 1 + (1 if hc.seal == "Red" else 0) + mime_reps
                end_bonus += 3.0 * float(g_trigs)
        end_w = 0.005 if base_state.ante >= 5 else 0.018
        util_inc = cont_mult + end_w * max(-30.0, min(45.0, end_bonus)) - trash_hand_pen
        return added_score, cont_mult, util_inc
    if mr_bones_roll and cur_chips >= bones_target_roll:
        prog_b = min(0.99, added_score / remaining_total)
        if base_state.ante == 8 and base_state.blind.boss and not is_crimson:
            return added_score, 1.0, 0.995 + 0.010 * prog_b - trash_hand_pen
        return added_score, 0.65, 0.65 + 0.08 * prog_b - trash_hand_pen
    prog = min(0.99, added_score / remaining_total)
    prog_w = 0.02 if base_state.hands_left == 1 else 0.24
    dead_side = 0.0 if (base_state.ante == 8 and base_state.blind.boss) else min(0.0, side_val)
    util_inc = prog_w * (prog * prog) + 0.005 * max(-14.0, dead_side) - trash_hand_pen
    return added_score, 0.0, util_inc


def _rollout_remaining_blind(
    base_state: GameState,
    action_type: str,
    play_tuple: Optional[Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]],
    discard_idxs: Optional[Tuple[int, ...]],
    shuffles: List[Tuple[List[PlayingCard], Dict[int, PlayingCard]]],
    primary_hand: str,
    opt_sim_jokers: List[JokerCard],
    packed_shuffles: Optional[Any] = None,
    sample_idx_offset: int = 0,
    shadow_weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, float, float, float]:
    """Simulate full remaining blind across K CRN shuffles.

    Returns (mean_utility, clear_prob, mean_total_added_score, max_first_score, mean_first_score).
    """
    is_ante8_boss = (base_state.ante == 8 and base_state.blind.boss)
    sw_r = None if is_ante8_boss else shadow_weights
    sw_end_w_r: float = (
        float(sw_r["end_w"])
        if (sw_r is not None and "end_w" in sw_r)
        else (0.005 if base_state.ante >= 5 else 0.018)
    )
    sw_blue_r: Optional[float] = float(sw_r["blue_seal_val"]) if (sw_r is not None and "blue_seal_val" in sw_r) else None
    sw_gold_r: Optional[float] = float(sw_r["gold_card_val"]) if (sw_r is not None and "gold_card_val" in sw_r) else None
    sw_purp_r: Optional[float] = float(sw_r["purple_seal_val"]) if (sw_r is not None and "purple_seal_val" in sw_r) else None
    sw_mult_r: Optional[float] = float(sw_r["mult_val"]) if (sw_r is not None and "mult_val" in sw_r) else None
    sw_chips_r: Optional[float] = float(sw_r["chips_val"]) if (sw_r is not None and "chips_val" in sw_r) else None
    sw_xmult_r: Optional[float] = float(sw_r["xmult_val"]) if (sw_r is not None and "xmult_val" in sw_r) else None
    sw_glass_r: Optional[float] = float(sw_r["glass_break_cost"]) if (sw_r is not None and "glass_break_cost" in sw_r) else None
    sw_trim_r: Optional[float] = float(sw_r["deck_trim_val"]) if (sw_r is not None and "deck_trim_val" in sw_r) else None
    hr_sw_r: float = _run_horizon_factor(base_state) if sw_r is not None else 0.0
    has_telescope_sw_r: bool = (
        sw_r is not None
        and base_state.has_voucher("v_telescope")
        and not _should_protect_obelisk(base_state, jokers_override=opt_sim_jokers)
        and bool(primary_hand)
        and primary_hand in base_state.hands
    )
    target_chips = float(base_state.blind.chips_needed)
    start_chips = float(base_state.chips)
    remaining_total = max(1.0, target_chips - start_chips)
    mr_bones_roll = base_state.has_joker("j_mr_bones")
    bones_target_roll = float(math.ceil(target_chips * 0.25))
    hand = base_state.hand
    h_size = max(1, base_state.hand_size)
    boss_active = base_state.effective_blind_active()
    boss_name = base_state.blind.name if boss_active else ""
    boss_key = base_state.blind.key if boss_active else ""
    is_serpent = boss_active and (boss_key == "bl_serpent" or boss_name == "The Serpent")
    is_hook = boss_active and (boss_key == "bl_hook" or boss_name == "The Hook")
    is_fish = boss_active and (boss_key == "bl_fish" or boss_name == "The Fish")
    is_house = boss_active and (boss_key == "bl_house" or boss_name == "The House")
    is_mouth = boss_active and (boss_key == "bl_mouth" or boss_name == "The Mouth")
    is_eye = boss_active and (boss_key == "bl_eye" or boss_name == "The Eye")
    is_arm = boss_active and (boss_key == "bl_arm" or boss_name == "The Arm")
    is_tooth = boss_active and (boss_key == "bl_tooth" or boss_name == "The Tooth")
    is_mark = boss_active and (boss_key == "bl_mark" or boss_name == "The Mark")
    is_wheel = boss_active and (boss_key == "bl_wheel" or boss_name == "The Wheel")
    is_crimson = boss_active and (boss_key == "bl_final_heart" or boss_name == "Crimson Heart")
    is_bell = boss_active and (boss_key == "bl_final_bell" or boss_name == "Cerulean Bell")
    ob_horizon = (
        0.0
        if is_ante8_boss
        else min(1.0, float(max(0, 8 - base_state.ante) + (0 if base_state.blind.boss else 1)) / 3.0)
    )
    obs_disc_r = int(base_state.base_discards or 0)
    if obs_disc_r <= 0:
        obs_disc_r = int(base_state.discards_left or 0) + int(base_state.discards_used or 0)
    if obs_disc_r > 0:
        eff_base_disc_r = obs_disc_r
    elif (
        int(base_state.base_hands or 0) > 0
        or base_state.has_voucher("v_petroglyph")
        or base_state.has_joker("j_burglar")
        or (boss_active and (boss_key == "bl_water" or boss_name == "The Water"))
    ):
        eff_base_disc_r = 0
    else:
        eff_base_disc_r = 2 if base_state.stake >= 5 else 3
    disc_multi_thr_r = 1 if eff_base_disc_r <= 2 else 2
    ox_hand = _ox_target_hand(base_state)
    mark_syn_roll = _has_live_mark_face_synergy(base_state) if is_mark else False

    has_ff = base_state.has_joker("j_four_fingers")
    has_sc = base_state.has_joker("j_shortcut")
    has_sm = base_state.has_joker("j_smeared")
    has_sp = base_state.has_joker("j_splash")
    pareidolia = base_state.has_joker("j_pareidolia")
    has_bb = base_state.has_joker("j_blackboard")
    has_burnt = base_state.has_joker("j_burnt")
    has_green = base_state.has_joker("j_green_joker")
    has_ramen = base_state.has_joker("j_ramen")
    has_banner = base_state.has_joker("j_banner")
    has_rtb = base_state.has_joker("j_ride_the_bus")
    has_delayed = base_state.has_joker("j_delayed_grat")
    has_trading = base_state.has_joker("j_trading")
    has_mail = base_state.has_joker("j_mail") or (
        is_crimson
        and any(
            not j.hidden and j.key == "j_mail" and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
            for j in base_state.jokers
        )
    )
    has_glass_joker = base_state.has_joker("j_glass")
    mail_rank = (base_state.targets or {}).get("mail_rank") if has_mail else None
    base_c_slots_rem = _consumable_slots_rem(base_state)
    castle_suit = (base_state.targets or {}).get("castle_suit") if base_state.has_joker("j_castle") else None
    todo_hand = base_state.get_todo_hand() if base_state.has_joker("j_todo_list") else None
    flush_arch = (
        primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
        or base_state.deck == "b_checkered"
        or base_state.has_joker("j_tribe")
        or (
            base_state.has_joker("j_ancient")
            and not base_state.has_joker("j_card_sharp")
            and not base_state.has_joker("j_duo")
            and (
                primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                or (base_state.hands[primary_hand].level if primary_hand in base_state.hands else 1) <= (base_state.hands["Flush"].level if "Flush" in base_state.hands else 1) + 3
            )
            and not (
                primary_hand == "Two Pair"
                and (base_state.hands["Two Pair"].level if "Two Pair" in base_state.hands else 1) >= 5
                and has_ramen
            )
        )
        or has_sm
        or has_ff
        or (
            base_state.ante <= 2
            and (base_state.has_joker("j_crafty") or base_state.has_joker("j_droll"))
            and (base_state.hands["Pair"].level if "Pair" in base_state.hands else 1) <= (base_state.hands["Flush"].level if "Flush" in base_state.hands else 1)
        )
    )
    anc_suit_roll = str((base_state.targets or {}).get("ancient_suit") or "") if base_state.has_joker("j_ancient") else ""
    debuff_suit_roll = base_state.blind.debuff.get("suit") if boss_active else None
    dollar_per_hand = 2.0 if base_state.deck == "b_green" else 1.0
    wheel_prob = min(1.0, float(base_state.probabilities_normal or 1.0) / 7.0) if is_wheel else 0.0

    sim_st = copy.copy(base_state)
    sim_jokers = [copy.copy(j) for j in opt_sim_jokers]
    for j in sim_jokers:
        j.ability = dict(j.ability)
    orig_to_sim = {id(oj): sj for oj, sj in zip(opt_sim_jokers, sim_jokers)}
    has_copier_sim = any(not j.debuff and not j.hidden and j.key in ("j_blueprint", "j_brainstorm") for j in sim_jokers)
    has_any_copier_sim = any(
        not j.hidden
        and j.key in ("j_blueprint", "j_brainstorm")
        and not (j.debuff and j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
        for j in sim_jokers
    )
    has_dyn_copier_tgt = (is_crimson and has_any_copier_sim) or (
        has_copier_sim
        and any(
            not j.debuff and not j.hidden and j.key in (
                "j_card_sharp", "j_acrobat", "j_dusk",
                "j_triboulet", "j_photograph", "j_baron", "j_sock_and_buskin", "j_hanging_chad",
                "j_mime", "j_loyalty_card", "j_bloodstone", "j_ancient", "j_idol", "j_selzer", "j_seltzer",
                "j_blackboard", "j_obelisk", "j_vampire", "j_hologram",
                "j_duo", "j_trio", "j_family", "j_order", "j_tribe",
            )
            for j in sim_jokers
        )
    )
    saved_ab = [
        (
            j.ability.get("mult"),
            j.ability.get("x_mult"),
            dict(j.ability["extra"]) if isinstance(j.ability.get("extra"), dict) else j.ability.get("extra"),
            j.ability.get("loyalty_remaining"),
            j.ability.get("yorick_discards"),
        )
        for j in sim_jokers
    ]
    saved_debuff = [bool(j.debuff) for j in sim_jokers]
    perm_debuff = [
        bool(j.debuff and j.perishable and (j.perish_tally is not None and j.perish_tally <= 0))
        for j in sim_jokers
    ]

    base_hands = base_state.hands
    work_hands = dict(base_hands)
    dirty_hands: set[str] = set()
    base_only_hand = base_state.blind.only_hand
    sim_st.blind = copy.copy(base_state.blind)

    def _reset_sample_state() -> None:
        for ji, j_obj in enumerate(sim_jokers):
            j_obj.debuff = saved_debuff[ji]
            m0, x0, ex0, loy0, yor0 = saved_ab[ji]
            if m0 is not None:
                j_obj.ability["mult"] = m0
            else:
                j_obj.ability.pop("mult", None)
            if x0 is not None:
                j_obj.ability["x_mult"] = x0
            else:
                j_obj.ability.pop("x_mult", None)
            if ex0 is not None:
                j_obj.ability["extra"] = dict(ex0) if isinstance(ex0, dict) else ex0
            else:
                j_obj.ability.pop("extra", None)
            if loy0 is not None:
                j_obj.ability["loyalty_remaining"] = loy0
            else:
                j_obj.ability.pop("loyalty_remaining", None)
            if yor0 is not None:
                j_obj.ability["yorick_discards"] = yor0
            else:
                j_obj.ability.pop("yorick_discards", None)
        if dirty_hands:
            for dh in dirty_hands:
                work_hands[dh] = base_hands[dh]
            dirty_hands.clear()
        sim_st.jokers = sim_jokers
        sim_st.money = base_state.money
        sim_st.hands_played = base_state.hands_played
        sim_st.total_hands_played = base_state.total_hands_played
        sim_st.hands = work_hands
        sim_st.blind.only_hand = base_only_hand

    def _mark_hand_mutable(hname: str) -> None:
        if hname in work_hands and hname not in dirty_hands:
            work_hands[hname] = copy.copy(base_hands[hname])
            dirty_hands.add(hname)

    def _step0_discard(cur_hand_ref: List[PlayingCard]) -> Tuple[float, Optional[str]]:
        assert discard_idxs is not None
        side_val_d = 0.0
        mod_h: Optional[str] = None
        hr_s0 = _run_horizon_factor(base_state)
        disc_cards_vis = [hand[i] for i in discard_idxs]
        disc_cards_real = [cur_hand_ref[i] for i in discard_idxs]
        c_slots_d = base_c_slots_rem
        j_ord_s0_d = (
            None
            if any(j.hidden for j in sim_jokers)
            else choose_discard_joker_order(base_state, discard_idxs, primary_hand)
        )
        j_list_s0_d = (
            [base_state.jokers[i - 1] for i in j_ord_s0_d]
            if j_ord_s0_d is not None
            else sim_jokers
        )
        mail_copies_s0 = _count_joker_key_copies(j_list_s0_d, "j_mail") if mail_rank else 0
        hid_d_cnt = sum(1 for c in disc_cards_vis if c.hidden)
        if hid_d_cnt > 0:
            if is_mark and mark_syn_roll:
                has_mk_hard_carry = (
                    base_state.has_joker("j_triboulet")
                    or base_state.has_joker("j_baron")
                    or base_state.has_joker("j_shoot_the_moon")
                )
                rem_hid_mk = sum(1 for c in hand if c.hidden) - hid_d_cnt
                if has_mk_hard_carry or (base_state.has_joker("j_photograph") and rem_hid_mk < 1):
                    side_val_d -= 2.5 * hid_d_cnt
            elif not is_mark:
                side_val_d += 0.25 * hid_d_cnt
        for cv in disc_cards_vis:
            if cv.hidden or cv.debuff:
                continue
            if cv.seal == "Purple" and c_slots_d > 0:
                if not is_ante8_boss:
                    side_val_d += sw_purp_r if sw_purp_r is not None else 3.5
                c_slots_d -= 1
            if mail_copies_s0 > 0 and mail_rank and not cv.is_stone and cv.rank == mail_rank:
                sim_st.money += 5 * mail_copies_s0
                if not is_ante8_boss:
                    side_val_d += 5.0 * float(mail_copies_s0)
        if base_state.has_joker("j_faceless"):
            n_faces_s0 = sum(
                1 for cv in disc_cards_vis
                if not cv.hidden and cv.is_face(pareidolia=pareidolia, ignore_debuff=True)
            )
            if n_faces_s0 >= 3:
                fl_copies_s0 = _count_joker_key_copies(j_list_s0_d, "j_faceless")
                if fl_copies_s0 > 0:
                    sim_st.money += 5 * fl_copies_s0
                    if not is_ante8_boss:
                        side_val_d += 5.0 * float(fl_copies_s0)
        if has_trading and base_state.discards_used == 0 and len(discard_idxs) == 1:
            side_val_d += (3.0 + sw_trim_r) if sw_trim_r is not None else 4.5
            sim_st.money += 3
        if has_burnt and base_state.discards_used == 0 and not any(c.hidden for c in disc_cards_vis):
            b_name, _, _ = evaluate_poker_hand(disc_cards_real, has_ff, has_sc, has_sm, has_sp)
            if b_name in sim_st.hands:
                burnt_copies_s0 = max(1, _count_joker_key_copies(j_list_s0_d, "j_burnt"))
                _mark_hand_mutable(b_name)
                hi_b = sim_st.hands[b_name]
                hi_b.level += burnt_copies_s0
                hi_b.chips += hi_b.l_chips * burnt_copies_s0
                hi_b.mult += hi_b.l_mult * burnt_copies_s0
                mod_h = b_name
                if not is_ante8_boss:
                    if sw_blue_r is not None:
                        side_val_d += float(burnt_copies_s0) * (sw_blue_r if b_name == primary_hand else 0.30 * sw_blue_r)
                    else:
                        side_val_d += float(burnt_copies_s0) * (4.8 if b_name == primary_hand else 1.5) * hr_s0
        if has_delayed and base_state.discards_used == 0 and not is_ante8_boss:
            side_val_d -= 2.0 * base_state.discards_left
        if base_state.deck == "b_green" and not is_ante8_boss:
            side_val_d -= 1.0
        for jd in sim_jokers:
            if jd.debuff or jd.hidden:
                continue
            if jd.key == "j_green_joker":
                jd.ability["mult"] = max(0.0, float(jd.ability.get("mult", 0.0)) - 1.0)
                if not is_ante8_boss:
                    side_val_d -= sw_mult_r if sw_mult_r is not None else 0.8
            elif jd.key == "j_ramen":
                jd.ability["x_mult"] = max(1.0, float(jd.ability.get("x_mult", 2.0)) - 0.01 * len(discard_idxs))
                if not is_ante8_boss:
                    side_val_d -= (0.01 * sw_xmult_r * len(discard_idxs)) if sw_xmult_r is not None else (0.35 * len(discard_idxs))
            elif jd.key == "j_banner":
                if not is_ante8_boss:
                    side_val_d -= 2.5 if primary_hand in ("High Card", "Pair") else 0.6
            elif jd.key == "j_hit_the_road":
                n_jacks = sum(
                    1 for cv in disc_cards_vis if not cv.hidden and not cv.debuff and not cv.is_stone and cv.rank_id == 11
                )
                if n_jacks > 0:
                    htr_step = float(jd.ability.get("extra", 0.5) if not isinstance(jd.ability.get("extra"), dict) else 0.5)
                    jd.ability["x_mult"] = float(jd.ability.get("x_mult", 1.0)) + htr_step * n_jacks
                    side_val_d += 3.5 * n_jacks
            elif jd.key == "j_castle" and castle_suit:
                n_cas = sum(
                    1 for cv in disc_cards_vis
                    if not cv.hidden and not cv.debuff and cv.is_suit(str(castle_suit), smeared=has_sm)
                )
                if n_cas > 0:
                    exc = dict(jd.ability.get("extra", {})) if isinstance(jd.ability.get("extra"), dict) else {}
                    c_mod = float(exc.get("chip_mod", 3.0))
                    exc["chips"] = float(exc.get("chips", 0.0)) + c_mod * n_cas
                    jd.ability["extra"] = exc
                    side_val_d += (c_mod * float(n_cas) * sw_chips_r) if sw_chips_r is not None else (0.6 * n_cas)
            elif jd.key == "j_yorick":
                exy = jd.ability.get("extra", {}) if isinstance(jd.ability.get("extra"), dict) else {}
                y_per = max(1, int(exy.get("discards", 23) or 23))
                y_step = float(exy.get("xmult", 1.0) or 1.0)
                y_rem = int(jd.ability.get("yorick_discards", y_per) or y_per) - len(discard_idxs)
                y_procs = 0
                while y_rem <= 0:
                    jd.ability["x_mult"] = float(jd.ability.get("x_mult", 1.0) or 1.0) + y_step
                    y_rem += y_per
                    y_procs += 1
                jd.ability["yorick_discards"] = y_rem
                y_w_s0 = sw_xmult_r if sw_xmult_r is not None else (28.0 * hr_s0)
                if y_procs > 0:
                    if not is_ante8_boss:
                        side_val_d += y_w_s0 * float(y_procs)
                elif not is_ante8_boss:
                    side_val_d += (y_w_s0 / float(y_per)) * float(len(discard_idxs))
        return side_val_d, mod_h

    step0_jokers_list: Optional[List[JokerCard]] = None
    p_idxs_s0: Tuple[int, ...] = ()
    p_set_idx_s0: set[int] = set()
    opt_cards_s0: List[PlayingCard] = []
    idx_lookup_s0: Dict[int, int] = {}
    hoisted_res0: Optional[ScoreResult] = None
    step0_play_deterministic = False
    any_hid_map = any(hm for _, hm in shuffles)
    p_rtb_step0 = 0.0

    if action_type == "play":
        assert play_tuple is not None
        p_idxs_s0, opt_cards_s0, opt_j_order_s0, _ = play_tuple
        if has_rtb and any(hand[i].hidden and not hand[i].debuff for i in p_idxs_s0):
            p_rtb_step0 = _rtb_hidden_face_prob(base_state, [hand[i] for i in p_idxs_s0], play_tuple[3])
        p_set_idx_s0 = set(p_idxs_s0)
        idx_lookup_s0 = {id(hand[i]): i for i in p_idxs_s0}
        step0_jokers_list = (
            [orig_to_sim[id(base_state.jokers[i - 1])] for i in opt_j_order_s0]
            if (
                opt_j_order_s0
                and len(opt_j_order_s0) == len(base_state.jokers)
                and all(id(base_state.jokers[i - 1]) in orig_to_sim for i in opt_j_order_s0)
            )
            else sim_jokers
        )
        if not is_hook and not any_hid_map and shuffles:
            sim_played0 = [hand[idx_lookup_s0[id(c)]] for c in opt_cards_s0]
            sim_held0 = [hand[i] for i in range(len(hand)) if i not in p_set_idx_s0]
            sim_st.jokers = step0_jokers_list
            sim_st.hands_left = base_state.hands_left
            sim_st.discards_left = base_state.discards_left
            sim_st.remaining_deck = shuffles[0][0]
            hoisted_res0 = score_hand(sim_st, sim_played0, sim_held0, step0_jokers_list)
            step0_play_deterministic = (
                hoisted_res0.debuffed_hand
                or hoisted_res0.min_score >= hoisted_res0.expected_score
                or hoisted_res0.max_score <= hoisted_res0.min_score + 0.5
            )

    def _step0_play(
        cur_hand_ref: List[PlayingCard],
        draw_pile_ref: List[PlayingCard],
        hook_rng_r: Optional[random.Random],
        roll_rng: Optional[random.Random],
        blind_hid_ids_ref: Optional[set[int]] = None,
    ) -> Tuple[float, ScoreResult, float, int, float, float, float, float, bool, Optional[str], List[PlayingCard], int, Optional[PlayingCard]]:
        assert step0_jokers_list is not None
        sim_played = [cur_hand_ref[idx_lookup_s0[id(c)]] for c in opt_cards_s0]
        sim_held = [cur_hand_ref[i] for i in range(len(cur_hand_ref)) if i not in p_set_idx_s0]
        hook_pre_applied0 = False
        hook_side0 = 0.0
        if hoisted_res0 is not None:
            res0 = hoisted_res0
        else:
            if is_hook and sim_held and hook_rng_r is not None:
                sim_held, hook_side0 = _apply_hook_discard(
                    sim_held, sim_jokers, hook_rng_r,
                    c_slots_rem=base_c_slots_rem, mail_rank=mail_rank,
                    sim_st=sim_st, is_ante8_boss=is_ante8_boss, blind_hid_ids=blind_hid_ids_ref,
                    castle_suit=castle_suit, has_sm=has_sm,
                    purple_val=(sw_purp_r if sw_purp_r is not None else 3.5),
                )
                hook_pre_applied0 = True
            sim_st.hands_left = base_state.hands_left
            sim_st.discards_left = base_state.discards_left
            sim_st.remaining_deck = draw_pile_ref
            if hook_pre_applied0:
                prev_b_dis0 = sim_st.blind.disabled
                sim_st.blind.disabled = True
                res0 = score_hand(sim_st, sim_played, sim_held, step0_jokers_list)
                sim_st.blind.disabled = prev_b_dis0
                mat_c0 = _count_joker_key_copies(step0_jokers_list, "j_matador")
                if mat_c0 > 0:
                    mat_dol0 = 8.0 * float(mat_c0)
                    res0 = copy.copy(res0)
                    res0.expected_dollars = float(res0.expected_dollars) + mat_dol0
                    sim_st.money += int(mat_dol0)
            else:
                res0 = score_hand(sim_st, sim_played, sim_held, step0_jokers_list)

        if res0.debuffed_hand:
            add0 = 0.0
        elif res0.min_score >= res0.expected_score or res0.max_score <= res0.min_score + 0.5:
            add0 = float(res0.expected_score)
        else:
            assert roll_rng is not None
            add0 = _sample_rollout_score(sim_st, step0_jokers_list, res0, roll_rng, has_sm)

        cur_chips_p = start_chips + add0
        hl_p = base_state.hands_left - 1
        side_val_p = hook_side0
        win_only_dol_p = 0.0
        trash_pen_p = 0.0
        cont_mult_p = 1.0

        step0_pace = remaining_total / max(1, base_state.hands_left)
        hr_s0 = _run_horizon_factor(base_state)
        dol_w_s0 = 0.85 if (boss_active and base_state.money >= 30 and add0 < step0_pace) else 1.0
        ox_loss0 = float(sim_st.money) if (ox_hand and res0.hand_name == ox_hand and sim_st.money > 0) else 0.0
        tooth_loss0 = float(len(sim_played)) if is_tooth else 0.0
        pos_dol0 = res0.expected_dollars + ox_loss0 + tooth_loss0
        ox_pen_cap = 8.0 if (base_state.ante >= 5 and not (base_state.has_joker("j_bull") or base_state.has_joker("j_bootstraps"))) else 14.0
        lc_xm0 = 0.0
        if not is_ante8_boss:
            lc_xm0 = _expected_lucky_cat_xmult_gain(base_state, step0_jokers_list, res0)
            win_only_dol_p -= (min(ox_loss0, ox_pen_cap) + tooth_loss0)
            w_m_s0 = sw_mult_r if sw_mult_r is not None else (1.85 * hr_s0)
            w_c_s0 = sw_chips_r if sw_chips_r is not None else (0.36 * hr_s0)
            w_x_s0 = sw_xmult_r if sw_xmult_r is not None else (28.0 * hr_s0)
            side_val_p += (
                dol_w_s0 * pos_dol0
                + res0.before_mult_gain * w_m_s0
                + res0.before_chips_gain * w_c_s0
                + (res0.before_xmult_gain + lc_xm0) * w_x_s0
            )
            if (
                not _should_protect_obelisk(base_state, jokers_override=step0_jokers_list)
                and not res0.debuffed_hand
                and res0.hand_name == primary_hand
                and not (ox_hand and res0.hand_name == ox_hand)
            ):
                if base_state.has_joker("j_supernova") and sw_mult_r is not None:
                    side_val_p += sw_mult_r
                else:
                    side_val_p += (
                        0.45 if base_state.has_voucher("v_telescope")
                        else (1.45 if base_state.has_joker("j_supernova") else 0.35)
                    ) * hr_s0
            elif (
                sw_r is not None
                and base_state.has_voucher("v_telescope")
                and not _should_protect_obelisk(base_state, jokers_override=step0_jokers_list)
                and not res0.debuffed_hand
                and primary_hand in base_state.hands
                and res0.hand_name != primary_hand
            ):
                prim_p0 = int(base_state.hands[primary_hand].played)
                oth_p0 = int(base_state.hands[res0.hand_name].played) if res0.hand_name in base_state.hands else 0
                tel_gap0 = prim_p0 - (oth_p0 + 1)
                if tel_gap0 <= 0:
                    side_val_p -= max(12.0, 2.0 * (sw_blue_r if sw_blue_r is not None else (6.0 * hr_s0)))
                elif tel_gap0 <= 1:
                    side_val_p -= 2.5 * hr_s0
                elif tel_gap0 <= 3:
                    side_val_p -= 1.5 * hr_s0
                else:
                    side_val_p -= 0.75 * hr_s0
            if res0.glass_count > 0:
                p_brk0 = min(1.0, float(sim_st.probabilities_normal or 1.0) / 4.0)
                if sw_glass_r is not None:
                    win_only_dol_p -= sw_glass_r * p_brk0 * float(res0.glass_count)
                elif not has_glass_joker:
                    win_only_dol_p -= 4.0 * p_brk0 * float(res0.glass_count)
        has_sharp_for_prime = base_state.has_joker("j_card_sharp") or (
            is_crimson
            and any(
                not j.hidden and j.key == "j_card_sharp"
                and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
                for j in base_state.jokers
            )
        )
        priming_sharp = (
            has_sharp_for_prime
            and base_state.hands_left >= 2
            and not res0.debuffed_hand
            and not res0.resets_ride_the_bus
            and (
                res0.hand_name == primary_hand
                or (
                    not flush_arch
                    and (
                        res0.hand_name == "Pair"
                        or (res0.hand_name == "High Card" and add0 >= remaining_total * 0.03)
                    )
                )
            )
            and base_state.hands.get(res0.hand_name) is not None
            and base_state.hands[res0.hand_name].played_this_round == 0
            and not is_eye
        )
        dna_worthy_step0 = (
            base_state.hands_played == 0
            and len(sim_played) == 1
            and base_state.has_joker("j_dna")
            and _is_worthy_dna_clone(sim_played[0], base_state)
        )
        bb_red_dump_step0 = False
        if has_bb and base_state.hands_left >= 2 and not res0.debuffed_hand:
            red_in_play = sum(
                1 for c_bb in sim_played
                if not c_bb.hidden
                and not (c_bb.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c_bb.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
            )
            if red_in_play >= 1:
                red_in_held = sum(
                    1 for c_bb in sim_held
                    if not c_bb.hidden
                    and not (c_bb.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c_bb.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
                )
                bb_red_dump_step0 = (red_in_held == 0) or (red_in_play >= 2)
        sixth_sense_step0 = (
            base_state.hands_played == 0
            and len(sim_played) == 1
            and not sim_played[0].hidden
            and not sim_played[0].is_stone
            and sim_played[0].rank_id == 6
            and base_state.has_joker("j_sixth_sense")
            and base_c_slots_rem > 0
            and not res0.debuffed_hand
        )
        vagabond_step0 = (
            base_state.has_joker("j_vagabond")
            and base_state.money <= 4
            and base_c_slots_rem > 0
            and not res0.debuffed_hand
        )
        if (
            (is_fish or is_house or is_mark or is_wheel)
            and base_state.discards_left > 0
            and add0 < remaining_total
            and (
                (any(hand[i].hidden for i in p_idxs_s0) and ((is_fish or is_house) or add0 < step0_pace * 0.88))
                or ((is_fish or is_house) and sum(1 for c in hand if c.hidden) >= 2 and add0 < step0_pace * 0.85)
                or (
                    is_fish
                    and not any(c.hidden for c in hand)
                    and base_state.discards_left >= disc_multi_thr_r
                    and add0 < step0_pace * 0.35
                    and not priming_sharp
                    and not dna_worthy_step0
                    and not bb_red_dump_step0
                )
            )
            and not (
                base_state.has_joker("j_banner")
                and all(c.hidden for c in hand)
                and add0 >= step0_pace
                and not base_state.has_joker("j_photograph")
                and not base_state.has_joker("j_triboulet")
            )
        ):
            side_val_p -= 5.0 if is_fish else (1.0 if is_mark else 15.0)
            if any(hand[i].hidden for i in p_idxs_s0):
                if is_house and (
                    base_state.has_joker("j_photograph")
                    or base_state.has_joker("j_triboulet")
                    or primary_hand != "High Card"
                    or add0 < step0_pace * 0.70
                ):
                    trash_pen_p = max(trash_pen_p, 0.35)
        elif (
            is_fish
            and base_state.discards_left == 0
            and base_state.hands_left >= 3
            and add0 < remaining_total
            and res0.hand_name in ("High Card", "Pair")
            and (res0.hand_name != "High Card" or primary_hand == "High Card" or add0 >= step0_pace * 0.40)
            and len(p_idxs_s0) >= len(res0.scoring_cards) + 2
            and sum(1 for i in p_idxs_s0 if not hand[i].hidden) >= 4
        ):
            side_val_p -= 4.0 * float(len(p_idxs_s0) - len(res0.scoring_cards))
        elif (
            res0.debuffed_hand
            and base_state.discards_left > 0
            and add0 < remaining_total
        ):
            side_val_p -= 18.0
        elif (
            is_eye
            and base_state.hands_left >= 2
            and not res0.debuffed_hand
            and res0.hand_name == "High Card"
            and primary_hand != "High Card"
            and not (base_state.hands.get("Pair") is not None and base_state.hands["Pair"].played_this_round > 0)
            and add0 < remaining_total
            and base_state.discards_left > 0
            and not (base_state.has_joker("j_acrobat") or base_state.has_joker("j_dusk"))
        ):
            side_val_p -= 14.0
            if add0 < step0_pace * 0.65:
                trash_pen_p = max(trash_pen_p, 0.18)
        elif (
            is_eye
            and base_state.hands_left >= 3
            and not res0.debuffed_hand
            and add0 < remaining_total * 0.30
            and res0.hand_name in ("Straight", "Flush", "Two Pair", "Three of a Kind", "Full House")
            and (base_state.has_joker("j_photograph") or base_state.has_joker("j_triboulet"))
            and (base_state.has_joker("j_sock_and_buskin") or base_state.has_joker("j_hanging_chad"))
            and not any(
                not c.debuff and c.is_face(pareidolia=base_state.has_joker("j_pareidolia"))
                for c in res0.scoring_cards
            )
        ):
            side_val_p -= 10.0
            trash_pen_p = max(trash_pen_p, 0.14)
        elif (
            is_eye
            and base_state.hands_left >= 2
            and not res0.debuffed_hand
            and res0.hand_name == "Two Pair"
            and base_state.has_joker("j_half")
            and add0 < remaining_total * 0.22
            and (base_state.hands.get("Three of a Kind") is None or base_state.hands["Three of a Kind"].played_this_round == 0)
        ):
            side_val_p -= 14.0
            trash_pen_p = max(trash_pen_p, 0.16)
        elif (
            base_state.has_joker("j_ancient")
            and bool(anc_suit_roll)
            and not base_state.has_joker("j_card_sharp")
            and not base_state.has_joker("j_duo")
            and base_state.hands_left >= 2
            and base_state.discards_left >= disc_multi_thr_r
            and not priming_sharp
            and not dna_worthy_step0
            and not bb_red_dump_step0
            and add0 < min(step0_pace * 0.55, remaining_total * 0.24)
        ):
            side_val_p -= 14.0
            if not is_crimson and not any(c.hidden for c in hand):
                trash_pen_p = max(trash_pen_p, 0.16)
        elif (
            base_state.hands_left >= 2
            and base_state.discards_left > 0
            and not (
                is_eye
                and not res0.debuffed_hand
                and (
                    (res0.hand_name != primary_hand and (base_state.has_joker("j_acrobat") or base_state.has_joker("j_dusk")))
                    or (res0.hand_name == "High Card" and base_state.hands.get("Pair") is not None and base_state.hands["Pair"].played_this_round > 0)
                )
            )
            and add0 < step0_pace * (
                0.85
                if base_state.ante <= 2
                else (
                    0.82
                    if (
                        res0.hand_name == "High Card"
                        and primary_hand != "High Card"
                        and base_state.discards_left >= disc_multi_thr_r
                        and any(
                            not j.debuff and not j.hidden and j.key in ("j_duo", "j_trio", "j_family", "j_tribe", "j_order")
                            for j in base_state.jokers
                        )
                    )
                    else (
                        0.72
                        if (boss_active and (flush_arch or primary_hand in ("Flush", "Straight")) and res0.hand_name in ("High Card", "Pair"))
                        else 0.52
                    )
                )
            )
            and not (
                (has_green and not (
                    (boss_active or flush_arch)
                    and add0 < step0_pace * 0.45
                    and sum(float(j.ability.get("mult", 0.0) or 0.0) for j in base_state.jokers if not j.debuff and j.key == "j_green_joker") >= 20.0
                ))
                or (has_ramen and add0 >= step0_pace * 0.35 and not flush_arch)
                or (has_delayed and add0 >= step0_pace * 0.35 and not flush_arch)
                or (base_state.has_joker("j_banner") and add0 >= step0_pace * 0.25)
            )
            and not priming_sharp
            and not dna_worthy_step0
            and not bb_red_dump_step0
            and not sixth_sense_step0
            and not vagabond_step0
            and not (todo_hand and not res0.debuffed_hand and res0.hand_name == todo_hand and add0 >= step0_pace * 0.55)
            and not (
                sw_r is not None
                and not is_ante8_boss
                and (
                    res0.before_mult_gain > 0
                    or res0.before_chips_gain > 0
                    or res0.before_xmult_gain > 0
                    or lc_xm0 > 0
                    or pos_dol0 >= 2.0
                )
            )
            and (res0.before_mult_gain <= 0 or (res0.before_mult_gain <= 1.0 and add0 < step0_pace * 0.45 and base_state.ante <= 2))
            and (res0.before_chips_gain <= 0 or (res0.before_chips_gain <= 4.0 and (flush_arch or add0 < step0_pace * 0.45)))
            and res0.before_xmult_gain <= 0
        ):
            side_val_p -= 12.0
            protect_final_hand_disc = (
                base_state.discards_left == 1
                and (base_state.has_joker("j_acrobat") or base_state.has_joker("j_dusk"))
            )
            low_ramen_floor = any(
                not jr_m.debuff and not jr_m.hidden and jr_m.key == "j_ramen"
                and float((jr_m.ability or {}).get("x_mult", 2.0) or 2.0) <= 1.20
                for jr_m in base_state.jokers
            )
            if not is_crimson and not any(c.hidden for c in hand) and (
                (base_state.discards_left >= 2 and add0 < remaining_total * 0.08)
                or (base_state.discards_left == 1 and not protect_final_hand_disc and not low_ramen_floor and add0 < remaining_total * 0.08)
            ):
                trash_pen_p = 0.18
            elif (
                base_state.discards_left >= disc_multi_thr_r
                and (base_state.discards_left >= 2 or (not protect_final_hand_disc and not low_ramen_floor))
                and add0 < remaining_total * 0.05
                and not is_crimson
            ):
                trash_pen_p = 0.18
        if dna_worthy_step0:
            dna_c0 = max(1, _count_joker_key_copies(step0_jokers_list, "j_dna"))
            side_val_p += float(dna_c0) * 6.0 * hr_s0
        elif (
            base_state.hands_played == 0
            and len(sim_played) == 1
            and base_state.has_joker("j_dna")
            and not _is_worthy_dna_clone(sim_played[0], base_state)
        ):
            side_val_p -= 9.0
        if not is_ante8_boss and not res0.debuffed_hand:
            c_slots_p0 = base_c_slots_rem
            pn_s0 = max(1.0, float(base_state.probabilities_normal or 1.0))
            if sixth_sense_step0 and c_slots_p0 > 0:
                side_val_p += 7.0 * hr_s0 + (max(0.0, sw_trim_r) if sw_trim_r is not None else 0.0)
                c_slots_p0 -= 1
            if vagabond_step0 and c_slots_p0 > 0:
                vag_c0 = max(1, _count_joker_key_copies(step0_jokers_list, "j_vagabond"))
                vag_t0 = min(c_slots_p0, vag_c0)
                side_val_p += float(vag_t0) * (sw_purp_r if sw_purp_r is not None else (4.2 * hr_s0))
                c_slots_p0 -= vag_t0
            if (
                c_slots_p0 > 0
                and res0.hand_name in ("Straight", "Straight Flush", "Royal Flush")
                and any(not pc.hidden and not pc.is_stone and pc.rank_id == 14 for pc in sim_played)
            ):
                sup_c0 = _count_joker_key_copies(step0_jokers_list, "j_superposition")
                if sup_c0 > 0:
                    sup_t0 = min(c_slots_p0, sup_c0)
                    side_val_p += float(sup_t0) * (sw_purp_r if sw_purp_r is not None else (4.2 * hr_s0))
                    c_slots_p0 -= sup_t0
            if c_slots_p0 > 0 and res0.hand_name in ("Straight Flush", "Royal Flush"):
                sea_c0 = _count_joker_key_copies(step0_jokers_list, "j_seance")
                if sea_c0 > 0:
                    sea_t0 = min(c_slots_p0, sea_c0)
                    side_val_p += float(sea_t0) * 7.0 * hr_s0
                    c_slots_p0 -= sea_t0
            if c_slots_p0 > 0:
                eb_c0 = _count_joker_key_copies(step0_jokers_list, "j_8_ball")
                if eb_c0 > 0:
                    n8_s0 = sum(1 for pc in res0.scoring_cards if not pc.hidden and not pc.debuff and not pc.is_stone and pc.rank_id == 8)
                    if n8_s0 > 0:
                        side_val_p += min(float(c_slots_p0), float(eb_c0 * n8_s0) * min(1.0, pn_s0 / 4.0)) * (sw_purp_r if sw_purp_r is not None else (4.0 * hr_s0))
            sp_c0 = _count_joker_key_copies(step0_jokers_list, "j_space")
            if sp_c0 > 0:
                if sw_blue_r is not None:
                    sp_w0 = sw_blue_r if res0.hand_name == primary_hand else (0.30 * sw_blue_r)
                else:
                    sp_w0 = (5.0 if res0.hand_name == primary_hand else 1.5) * hr_s0
                side_val_p += float(sp_c0) * min(1.0, pn_s0 / 4.0) * sp_w0
        if (
            base_state.ante <= 2
            and base_state.discards_left == 0
            and base_state.hands_left >= 2
            and not base_state.has_joker("j_half")
            and res0.hand_name in ("High Card", "Pair")
            and add0 < 65.0
            and add0 < remaining_total
        ):
            live_p_cnt = sum(
                1
                for cnt in Counter(
                    c.rank_id for c in hand if not c.hidden and not c.debuff and not c.is_stone
                ).values()
                if cnt >= 2
            )
            if live_p_cnt >= 2:
                side_val_p -= 4.5
        if is_serpent and hl_p >= 1 and cur_chips_p < target_chips:
            if has_bb:
                if len(sim_played) <= 2 and len(sim_held) >= 6 and add0 < step0_pace * 0.40:
                    side_val_p -= 14.0
            else:
                unscored_n = max(0, len(sim_played) - len(res0.scoring_cards))
                side_val_p -= float(unscored_n) * 2.5
        if todo_hand and not res0.debuffed_hand and res0.hand_name == todo_hand:
            sim_st.money += 4
        if is_tooth:
            if (
                not is_ante8_boss
                and add0 < remaining_total
                and not base_state.has_joker("j_square")
                and (base_state.discards_left > 0 or add0 >= step0_pace * 0.65)
            ):
                unscored_tooth = max(0, len(sim_played) - len(res0.scoring_cards))
                if unscored_tooth > 0 and not (
                    has_bb
                    and all(
                        not c_tp.is_wild and c_tp.suit in ("Hearts", "Diamonds")
                        for c_tp in sim_played
                        if c_tp not in res0.scoring_cards
                    )
                ):
                    post_tooth_m0 = int(sim_st.money) - len(sim_played)
                    side_val_p -= float(unscored_tooth) * (2.6 if post_tooth_m0 < 4 else 1.2)
            sim_st.money -= len(sim_played)
        if ox_hand and res0.hand_name == ox_hand and sim_st.money > 0:
            sim_st.money = 0
        if res0.resets_ride_the_bus:
            has_live_rtb = False
            rtb_cur = 0.0
            for jr in sim_jokers:
                if jr.key == "j_ride_the_bus" and not jr.debuff and not jr.hidden:
                    has_live_rtb = True
                    rtb_cur += float(jr.ability.get("mult", 0.0) or 0.0)
                    jr.ability["mult"] = 0.0
            if not is_ante8_boss and has_live_rtb:
                if rtb_cur >= 18.0 and ob_horizon > 0.0:
                    cont_mult_p *= 1.0 / (1.0 + 0.08 * math.log1p(rtb_cur / 8.0) * ob_horizon)
                else:
                    side_val_p -= (rtb_cur * 1.2 + 3.0)
        if (
            not is_ante8_boss
            and has_rtb
            and p_rtb_step0 > 0.0
            and (p_rtb_step0 >= 0.15 or is_mark or pareidolia)
        ):
            rtb_cur_hid = sum(
                float(j.ability.get("mult", 0))
                for j in base_state.jokers
                if not j.debuff and not j.hidden and j.key == "j_ride_the_bus"
            )
            if rtb_cur_hid >= 4.0:
                side_val_p -= p_rtb_step0 * (rtb_cur_hid * 0.6 + 8.0)
                if base_state.discards_left > 0 or base_state.hands_left >= 2:
                    trash_pen_p = max(trash_pen_p, min(0.30, p_rtb_step0 * (0.12 + 0.004 * min(50.0, rtb_cur_hid))))
        if res0.resets_obelisk:
            has_live_ob0 = False
            ob_prod0 = 1.0
            for jo in sim_jokers:
                if jo.key == "j_obelisk":
                    if not jo.debuff and not jo.hidden:
                        has_live_ob0 = True
                        jx0 = float(jo.ability.get("x_mult", 1.0) or 1.0)
                        if jx0 > 1.0:
                            ob_prod0 *= jx0
                    jo.ability["x_mult"] = 1.0
            if not is_ante8_boss and has_live_ob0:
                if ob_prod0 > 1.0 and ob_horizon > 0.0:
                    cont_mult_p *= 1.0 / (1.0 + 0.35 * math.log(ob_prod0) * ob_horizon)
                elif ob_prod0 <= 1.0:
                    p_cnts0 = sorted((h.played for h in sim_st.hands.values()), reverse=True)
                    max_p_ob0 = p_cnts0[0] if p_cnts0 else 0
                    sec_p_ob0 = p_cnts0[1] if len(p_cnts0) > 1 else 0
                    if max_p_ob0 >= 9 and (max_p_ob0 - sec_p_ob0) >= 3:
                        side_val_p -= 2.0
        if is_mouth and sim_st.blind.only_hand is None and add0 < remaining_total:
            unrep = {
                "Straight Flush", "Four of a Kind", "Full House", "Five of a Kind",
                "Flush House", "Flush Five", "Straight", "Three of a Kind",
            }
            tp_lv_mouth = base_state.hands["Two Pair"].level if "Two Pair" in base_state.hands else 1
            if not (
                (base_state.has_joker("j_trousers") and tp_lv_mouth >= 3)
                or (primary_hand == "Two Pair" and base_state.discards_left >= 1 and tp_lv_mouth >= 2)
            ):
                unrep.add("Two Pair")
            if not flush_arch:
                unrep.add("Flush")
            has_acr_m = any(not j.debuff and not j.hidden and j.key == "j_acrobat" for j in sim_jokers)
            has_dsk_m = any(not j.debuff and not j.hidden and j.key == "j_dusk" for j in sim_jokers)
            eff_mouth_h = (
                float(max(1, base_state.hands_left))
                + (2.0 if (has_acr_m and base_state.hands_left >= 2) else 0.0)
                + (0.8 if (has_dsk_m and base_state.hands_left >= 2) else 0.0)
            )
            mouth_ceil = (
                (add0 + res0.before_mult_gain * 35.0 + res0.before_chips_gain * 1.5)
                * eff_mouth_h
                * (2.25 if priming_sharp else 1.0)
            )
            if base_state.discards_left > 0 and mouth_ceil < remaining_total * 0.88:
                if base_state.discards_left == 1 and res0.hand_name in (primary_hand, "Flush", "Two Pair") and add0 >= remaining_total * 0.14:
                    side_val_p -= 2.0
                else:
                    side_val_p -= 16.0
            elif res0.hand_name in unrep and add0 * min(2.0, float(max(1, base_state.hands_left))) < remaining_total * 0.90:
                side_val_p -= 14.0

        mod_h: Optional[str] = None
        if not res0.debuffed_hand and res0.hand_name in work_hands:
            _mark_hand_mutable(res0.hand_name)
            mod_h = res0.hand_name
        extra_sv0, dna_copies0, dna_clone0 = _apply_play_joker_and_hand_updates(
            sim_st, sim_jokers, res0, sim_played,
            is_mouth=is_mouth, is_arm=is_arm, ante=base_state.ante,
            discards_left_base=base_state.discards_left, remaining_total=remaining_total,
            add_score=add0, is_step0=True, primary_hand=primary_hand,
            used_jokers=step0_jokers_list,
        )
        side_val_p += extra_sv0
        return add0, res0, cur_chips_p, hl_p, side_val_p, win_only_dol_p, trash_pen_p, cont_mult_p, hook_pre_applied0, mod_h, sim_held, dna_copies0, dna_clone0

    use_fast_rollout = (
        _FastRolloutCtx is not None
        and _FastShufflePack is not None
        and os.environ.get("BALATRO_AI_USE_FAST_CORE", "1") != "0"
        and len(shuffles) > 0
        and len(hand) <= 30
        and len(opt_sim_jokers) <= 32
    )
    ctx_c: Optional[Any] = None
    pack_c: Optional[Any] = None
    if use_fast_rollout:
        pack_c = packed_shuffles if isinstance(packed_shuffles, _FastShufflePack) else _FastShufflePack(shuffles)
        if sw_r is not None:
            ctx_c = _FastRolloutCtx(
                base_state,
                opt_sim_jokers,
                primary_hand,
                flush_arch,
                _SUIT_TO_ID_ROLL.get(anc_suit_roll, 0) if anc_suit_roll else 0,
                _SUIT_TO_ID_ROLL.get(str(debuff_suit_roll), 0) if debuff_suit_roll else 0,
                int(RANK_TO_ID.get(str(mail_rank), 0)) if mail_rank else 0,
                _SUIT_TO_ID_ROLL.get(str(castle_suit), 0) if castle_suit else 0,
                _HAND_NAME_TO_ID_ROLL.get(ox_hand, -1) if ox_hand else -1,
                has_dyn_copier_tgt,
                1,
                sw_end_w_r,
                sw_blue_r if sw_blue_r is not None else -1.0,
                sw_gold_r if sw_gold_r is not None else 3.0,
                sw_purp_r if sw_purp_r is not None else 3.5,
                sw_mult_r if sw_mult_r is not None else (1.85 * hr_sw_r),
                sw_chips_r if sw_chips_r is not None else (0.36 * hr_sw_r),
                sw_xmult_r if sw_xmult_r is not None else (28.0 * hr_sw_r),
                sw_glass_r if sw_glass_r is not None else (0.0 if has_glass_joker else 4.0),
                has_telescope_sw_r,
                hr_sw_r,
            )
        else:
            ctx_c = _FastRolloutCtx(
                base_state,
                opt_sim_jokers,
                primary_hand,
                flush_arch,
                _SUIT_TO_ID_ROLL.get(anc_suit_roll, 0) if anc_suit_roll else 0,
                _SUIT_TO_ID_ROLL.get(str(debuff_suit_roll), 0) if debuff_suit_roll else 0,
                int(RANK_TO_ID.get(str(mail_rank), 0)) if mail_rank else 0,
                _SUIT_TO_ID_ROLL.get(str(castle_suit), 0) if castle_suit else 0,
                _HAND_NAME_TO_ID_ROLL.get(ox_hand, -1) if ox_hand else -1,
                has_dyn_copier_tgt,
            )
        if action_type == "discard":
            assert discard_idxs is not None
            dc_set = set(discard_idxs)
            _reset_sample_state()
            side_val_inv, mod_h_inv = _step0_discard(hand)
            kept_mask_d = 0
            for idx_k in range(len(hand)):
                if idx_k not in dc_set:
                    kept_mask_d |= (1 << idx_k)
            return ctx_c.run_batch_step0_invariant(
                True,
                pack_c,
                kept_mask_d,
                len(discard_idxs),
                int(sim_st.money),
                int(sim_st.hands_played),
                int(sim_st.total_hands_played),
                _HAND_NAME_TO_ID_ROLL.get(sim_st.blind.only_hand, -1) if sim_st.blind.only_hand else -1,
                mod_h_inv,
                work_hands.get(mod_h_inv) if mod_h_inv is not None else None,
                sim_jokers,
                start_chips,
                base_state.hands_left,
                base_state.discards_left - 1,
                base_state.discards_used + 1,
                side_val_inv,
                0.0,
                0.0,
                0.0,
                sample_idx_offset=sample_idx_offset,
            )
        step0_has_dna = (
            action_type == "play"
            and base_state.hands_played == 0
            and len(p_idxs_s0) == 1
            and step0_jokers_list is not None
            and _count_joker_key_copies(step0_jokers_list, "j_dna") > 0
        )
        if step0_play_deterministic and not step0_has_dna:
            _reset_sample_state()
            add0_inv, res0_inv, cur_chips_inv, hl_inv, side_val_inv, win_dol_inv, trash_inv, cont_mult_inv, _, mod_h_inv, _, _, _ = _step0_play(
                hand, shuffles[0][0], None, None
            )
            kept_mask_p = 0
            for idx_k in range(len(hand)):
                if idx_k not in p_set_idx_s0:
                    kept_mask_p |= (1 << idx_k)
            return ctx_c.run_batch_step0_invariant(
                False,
                pack_c,
                kept_mask_p,
                0,
                int(sim_st.money),
                int(sim_st.hands_played),
                int(sim_st.total_hands_played),
                _HAND_NAME_TO_ID_ROLL.get(sim_st.blind.only_hand, -1) if sim_st.blind.only_hand else -1,
                mod_h_inv,
                work_hands.get(mod_h_inv) if mod_h_inv is not None else None,
                sim_jokers,
                cur_chips_inv,
                hl_inv,
                base_state.discards_left,
                base_state.discards_used,
                side_val_inv,
                win_dol_inv,
                trash_inv,
                add0_inv,
                sample_idx_offset=sample_idx_offset,
                cont_mult=cont_mult_inv,
                last_hand_id=_HAND_NAME_TO_ID_ROLL.get(res0_inv.hand_name, -1),
            )

    total_util = 0.0
    clears = 0.0
    total_added_scores = 0.0
    total_first_hits = 0.0
    max_first_hit = 0.0
    n_shuf = max(1, len(shuffles))

    for sample_idx, (draw_pile, hid_map) in enumerate(shuffles):
        rng_sample_idx = sample_idx + sample_idx_offset
        _reset_sample_state()
        wheel_rng_r = random.Random(700003 + rng_sample_idx) if is_wheel else None
        hook_rng_r = random.Random(500009 + rng_sample_idx) if is_hook else None
        need_roll_rng = (not use_fast_rollout) or (not step0_play_deterministic)
        roll_rng = random.Random(800009 + rng_sample_idx) if need_roll_rng else None

        cur_hand = [hid_map.get(i, hand[i]) for i in range(len(hand))] if hid_map else list(hand)
        blind_hid_ids: set[int] = {id(cur_hand[i]) for i in hid_map} if hid_map else set()
        draw_idx = 0
        hl = base_state.hands_left
        dl = base_state.discards_left
        disc_used = base_state.discards_used
        cur_chips = start_chips
        side_val = 0.0
        win_only_dol_val = 0.0
        trash_hand_pen = 0.0
        cont_mult = 1.0
        mod_h_step0: Optional[str] = None
        last_hand_name: Optional[str] = None

        # --- Execute Step 0 candidate action ---
        if action_type == "discard":
            assert discard_idxs is not None
            dc_set = set(discard_idxs)
            side_val, mod_h_step0 = _step0_discard(cur_hand)
            cur_hand = [cur_hand[i] for i in range(len(cur_hand)) if i not in dc_set]
            draw_n = min(3 if is_serpent else len(discard_idxs), len(draw_pile) - draw_idx)
            draw_idx = _draw_cards_into_hand(
                cur_hand, draw_pile, draw_idx, draw_n, blind_hid_ids,
                is_fish=False, is_mark=is_mark, is_wheel=is_wheel,
                pareidolia=pareidolia, wheel_prob=wheel_prob, wheel_rng_r=wheel_rng_r,
            )
            dl -= 1
            disc_used += 1
        else:
            add0, res0, cur_chips, hl, side_val, win_only_dol_val, trash_hand_pen, cont_mult, hook_pre_applied0, mod_h_step0, sim_held, dna_copies0, dna_clone0 = _step0_play(
                cur_hand, draw_pile, hook_rng_r, roll_rng, blind_hid_ids
            )
            last_hand_name = res0.hand_name
            if add0 > max_first_hit:
                max_first_hit = add0
            total_first_hits += add0

            if is_crimson and cur_chips < target_chips and hl > 0 and len(sim_jokers) >= 1:
                _crimson_next_victim(sim_jokers, perm_debuff, rng_sample_idx, hl, base_state.hands_left)

            cur_hand = list(sim_held)
            if cur_chips < target_chips and hl > 0:
                if is_hook and not hook_pre_applied0 and cur_hand and hook_rng_r is not None:
                    cur_hand, hk_sv0 = _apply_hook_discard(
                        cur_hand, sim_jokers, hook_rng_r,
                        c_slots_rem=base_c_slots_rem, mail_rank=mail_rank,
                        sim_st=sim_st, is_ante8_boss=is_ante8_boss, blind_hid_ids=blind_hid_ids,
                        castle_suit=castle_suit, has_sm=has_sm,
                        purple_val=(sw_purp_r if sw_purp_r is not None else 3.5),
                    )
                    side_val += hk_sv0
                if dna_copies0 > 0 and dna_clone0 is not None:
                    for _ in range(dna_copies0):
                        cur_hand.append(copy.copy(dna_clone0))
                ref_n = (
                    min(3, len(draw_pile) - draw_idx)
                    if is_serpent
                    else min(max(0, h_size - len(cur_hand)), len(draw_pile) - draw_idx)
                )
                draw_idx = _draw_cards_into_hand(
                    cur_hand, draw_pile, draw_idx, ref_n, blind_hid_ids,
                    is_fish=is_fish, is_mark=is_mark, is_wheel=is_wheel,
                    pareidolia=pareidolia, wheel_prob=wheel_prob, wheel_rng_r=wheel_rng_r,
                )
            elif dna_copies0 > 0 and dna_clone0 is not None:
                for _ in range(dna_copies0):
                    cur_hand.append(copy.copy(dna_clone0))

        if ctx_c is not None and pack_c is not None:
            added_sc, clear_inc, util_inc, f_inc = ctx_c.run_followup_sample(
                sample_idx,
                action_type == "discard",
                pack_c,
                draw_idx,
                cur_hand,
                blind_hid_ids,
                int(sim_st.money),
                int(sim_st.hands_played),
                int(sim_st.total_hands_played),
                _HAND_NAME_TO_ID_ROLL.get(sim_st.blind.only_hand, -1) if sim_st.blind.only_hand else -1,
                mod_h_step0,
                work_hands.get(mod_h_step0) if mod_h_step0 is not None else None,
                sim_jokers,
                cur_chips,
                hl,
                dl,
                disc_used,
                side_val,
                win_only_dol_val,
                trash_hand_pen,
                sample_idx_offset=sample_idx_offset,
                cont_mult=cont_mult,
                last_hand_id=_HAND_NAME_TO_ID_ROLL.get(last_hand_name, -1) if last_hand_name else -1,
            )
            if action_type == "discard":
                total_first_hits += f_inc
                if f_inc > max_first_hit:
                    max_first_hit = f_inc
            total_added_scores += added_sc
            clears += clear_inc
            total_util += util_inc
            continue

        # --- Roll forward remaining hands & discards (pure-Python fallback) ---
        assert roll_rng is not None
        first_followup = True
        term_jokers = sim_jokers
        while cur_chips < target_chips and hl > 0 and cur_hand:
            sim_st.hands_left = hl
            sim_st.discards_left = dl
            sim_st.remaining_deck = draw_pile[draw_idx:]
            need_now = target_chips - cur_chips
            bell_fc: Optional[PlayingCard] = (
                cur_hand[(rng_sample_idx + hl * 7 + dl * 3) % len(cur_hand)]
                if (is_bell and cur_hand)
                else None
            )
            masked_hand, mask_to_pos, masked_bell_fc = _mask_hidden_hand_cards(cur_hand, blind_hid_ids, bell_fc)

            active_sim_jokers = sim_jokers
            if has_dyn_copier_tgt and not any(j.hidden for j in sim_jokers):
                sim_st.jokers = sim_jokers
                sim_st.hand = masked_hand
                active_sim_jokers = fast_scoring_joker_order(sim_st)

            m_p_cards, _, m_p_res = _fast_best_play_on_sim_hand(
                sim_st, masked_hand, active_sim_jokers, need_now, primary_hand, blind_hidden_ids=None, forced_card=masked_bell_fc
            )
            if m_p_res.debuffed_hand and is_eye and len(masked_hand) >= 3:
                orig_m_p_cards = m_p_cards
                want_p_ec = any(
                    h in sim_st.hands and sim_st.hands[h].played_this_round == 0
                    for h in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind")
                )
                want_f_ec = ("Flush" in sim_st.hands and sim_st.hands["Flush"].played_this_round == 0)
                rc_ec = Counter(c.rank_id for c in masked_hand if not c.hidden and not c.debuff and not c.is_stone and 2 <= c.rank_id <= 14)
                best_s_ec, best_s_cnt_ec = "", 0
                if want_f_ec:
                    for s_ec in ("Spades", "Hearts", "Clubs", "Diamonds"):
                        cnt_ec = sum(1 for c in masked_hand if not c.hidden and not c.debuff and c.is_suit(s_ec, smeared=has_sm, ignore_debuff=True))
                        if cnt_ec > best_s_cnt_ec:
                            best_s_cnt_ec, best_s_ec = cnt_ec, s_ec
                def _eye_cyc_key(c_e: PlayingCard) -> Tuple[int, int, int, int, int]:
                    if c_e.hidden:
                        return (0, 0, 0, 0 if c_e.debuff else 1, 0)
                    is_prot_e = 1 if (not c_e.debuff and (c_e.seal == "Blue" or c_e.is_steel or c_e.is_gold)) else 0
                    is_out_e = 0
                    if not c_e.debuff:
                        if want_f_ec and best_s_cnt_ec >= (3 if has_ff else 4) and c_e.is_suit(best_s_ec, smeared=has_sm, ignore_debuff=True):
                            is_out_e = 2
                        elif (want_p_ec and not c_e.is_stone and rc_ec.get(c_e.rank_id, 0) >= 2) or (want_f_ec and best_s_cnt_ec >= 3 and c_e.is_suit(best_s_ec, smeared=has_sm, ignore_debuff=True)):
                            is_out_e = 1
                    return (is_prot_e, is_out_e, 1, 0 if c_e.debuff else 1, c_e.base_chips)
                sorted_eye_m = sorted(masked_hand, key=_eye_cyc_key)
                sorted_eye_prot = [_eye_cyc_key(c_e)[0] for c_e in sorted_eye_m]
                dump_n_py = min(5, len(sorted_eye_m))
                if want_f_ec and best_s_cnt_ec >= (3 if has_ff else 4) and (len(sorted_eye_m) - best_s_cnt_ec) >= 2:
                    dump_n_py = min(dump_n_py, len(sorted_eye_m) - best_s_cnt_ec)

                def _is_deb_eye_py(c_sub: List[PlayingCard]) -> bool:
                    hn_chk = evaluate_poker_hand(c_sub, has_ff, has_sc, has_sm, has_sp)[0]
                    return hn_chk in sim_st.hands and sim_st.hands[hn_chk].played_this_round > 0

                cand_dump = sorted_eye_m[:dump_n_py]
                if _is_deb_eye_py(cand_dump):
                    m_p_cards = cand_dump
                else:
                    found_dump: Optional[List[PlayingCard]] = None
                    for dp in range(dump_n_py - 1, -1, -1):
                        if found_dump is not None:
                            break
                        for dr in range(dump_n_py, len(sorted_eye_m)):
                            if sorted_eye_prot[dr] != 0:
                                continue
                            try_d = [sorted_eye_m[dr] if ii == dp else sorted_eye_m[ii] for ii in range(dump_n_py)]
                            if _is_deb_eye_py(try_d):
                                found_dump = try_d
                                break
                    if found_dump is None and dump_n_py >= 2:
                        for dp in range(dump_n_py - 1, -1, -1):
                            try_d = [sorted_eye_m[ii] for ii in range(dump_n_py) if ii != dp]
                            if _is_deb_eye_py(try_d):
                                found_dump = try_d
                                break
                    if found_dump is None and dump_n_py >= 4:
                        for da in range(dump_n_py - 1, 0, -1):
                            if found_dump is not None:
                                break
                            for db in range(da - 1, -1, -1):
                                try_d = [sorted_eye_m[ii] for ii in range(dump_n_py) if ii != da and ii != db]
                                if _is_deb_eye_py(try_d):
                                    found_dump = try_d
                                    break
                    m_p_cards = found_dump if found_dump is not None else orig_m_p_cards
            p_idxs_real = [mask_to_pos[id(mc)] for mc in m_p_cards]
            p_set_real = set(p_idxs_real)
            p_cards = [cur_hand[idx_r] for idx_r in p_idxs_real]
            h_cards = [cur_hand[idx_r] for idx_r in range(len(cur_hand)) if idx_r not in p_set_real]
            p_res = score_hand(sim_st, p_cards, h_cards, active_sim_jokers)
            p_sc = _sample_rollout_score(sim_st, active_sim_jokers, p_res, roll_rng, has_sm)
            if first_followup and action_type == "discard":
                total_first_hits += p_sc
                if p_sc > max_first_hit:
                    max_first_hit = p_sc
            first_followup = False

            acr_cnt_r = 0
            has_dsk_r = False
            for idx_rj, rj in enumerate(sim_jokers):
                if rj.debuff or rj.hidden:
                    continue
                if rj.key == "j_acrobat":
                    acr_cnt_r += 1
                elif rj.key == "j_dusk":
                    has_dsk_r = True
                elif rj.key == "j_blueprint" and idx_rj + 1 < len(sim_jokers) and sim_jokers[idx_rj + 1].key == "j_acrobat" and not sim_jokers[idx_rj + 1].debuff:
                    acr_cnt_r += 1
                elif rj.key == "j_brainstorm" and idx_rj > 0 and sim_jokers[0].key == "j_acrobat" and not sim_jokers[0].debuff:
                    acr_cnt_r += 1
            any_hid_now = any(c.hidden or id(c) in blind_hid_ids for c in cur_hand)
            obs_p_sc = (0.0 if m_p_res.debuffed_hand else float(m_p_res.expected_score)) if any_hid_now else p_sc
            obs_p_deb = bool(m_p_res.debuffed_hand) if any_hid_now else bool(p_res.debuffed_hand)
            obs_p_hname = m_p_res.hand_name if any_hid_now else p_res.hand_name
            final_x_r = (3.0 ** min(2, acr_cnt_r)) * (1.8 if has_dsk_r else 1.0)
            eff_hl_pace = (float(max(1, hl - 1)) + final_x_r) if (hl >= 2 and final_x_r > 1.01) else float(max(1, hl))
            if is_arm and hl >= 2 and not obs_p_deb and obs_p_hname in sim_st.hands and sim_st.hands[obs_p_hname].level > 1:
                arm_h_r = sim_st.hands[obs_p_hname]
                arm_lv_r = arm_h_r.level
                arm_ch_r, arm_mu_r = float(arm_h_r.chips), float(arm_h_r.mult)
                arm_lc_r, arm_lm_r = float(arm_h_r.l_chips), float(arm_h_r.l_mult)
                arm_den_r = max(1.0, max(0.0, arm_ch_r - arm_lc_r) * max(1.0, arm_mu_r - arm_lm_r))
                arm_sum_r = 0.0
                for arm_t_r in range(hl):
                    arm_st_r = (arm_t_r + 1) if (arm_t_r + 1) < (arm_lv_r - 1) else (arm_lv_r - 1)
                    arm_sum_r += max(0.0, arm_ch_r - float(arm_st_r) * arm_lc_r) * max(1.0, arm_mu_r - float(arm_st_r) * arm_lm_r)
                arm_eff_r = max(1.0, 0.35 * float(hl) + 0.65 * (arm_sum_r / arm_den_r))
                if arm_eff_r < eff_hl_pace:
                    eff_hl_pace = arm_eff_r
            pace_now = need_now / eff_hl_pace
            has_photo_r = any(not rj.debuff and not rj.hidden and rj.key in ("j_photograph", "j_triboulet") for rj in sim_jokers)
            banner_pair_ready = (
                has_banner
                and not any_hid_now
                and primary_hand in ("High Card", "Pair")
                and not obs_p_deb
                and (primary_hand == "High Card" or obs_p_hname in ("Pair", "Two Pair", "Three of a Kind"))
                and obs_p_sc >= max(12000.0, pace_now * (0.95 if has_photo_r else 0.90))
            )
            eye_amp_r = is_eye and hl >= 2 and final_x_r >= 1.75
            eye_playing_filler_r = eye_amp_r and not obs_p_deb and obs_p_hname != primary_hand
            eye_forced_primary_r = eye_amp_r and not obs_p_deb and obs_p_hname == primary_hand
            save_disc_for_final_x = (
                (eye_playing_filler_r and dl <= max(1, hl - 1))
                or (
                    final_x_r >= 2.5
                    and hl >= 2
                    and dl <= 1
                    and (
                        (is_mouth and sim_st.blind.only_hand in ("Two Pair", "Flush", "Full House", "Straight", "Three of a Kind"))
                        or (primary_hand in ("Flush", "Straight", "Two Pair", "Full House") and not obs_p_deb)
                    )
                )
            )
            live_trib_r = any(not jc_t.debuff and not jc_t.hidden and jc_t.key == "j_triboulet" for jc_t in sim_jokers)
            live_photo_r = any(not jc_p.debuff and not jc_p.hidden and jc_p.key == "j_photograph" for jc_p in sim_jokers)
            crimson_unready_r = is_crimson and (
                (
                    live_trib_r
                    and not any(
                        sum(1 for c_ch in cur_hand if not c_ch.hidden and id(c_ch) not in blind_hid_ids and not c_ch.debuff and not c_ch.is_stone and c_ch.rank_id == rk_ch) >= 2
                        for rk_ch in (12, 13)
                    )
                )
                or (
                    live_photo_r
                    and not any(
                        not c_ch.hidden and id(c_ch) not in blind_hid_ids and not c_ch.debuff and not c_ch.is_stone and c_ch.is_face(pareidolia=pareidolia)
                        for c_ch in cur_hand
                    )
                )
                or (
                    not (has_ramen or has_green or has_banner)
                    and primary_hand != "High Card"
                    and obs_p_hname == "High Card"
                    and not any(jc_d.debuff and not perm_debuff[ci_d] and jc_d.key in ("j_triboulet", "j_photograph") for ci_d, jc_d in enumerate(sim_jokers))
                )
            )
            crimson_carry_deb_r = (
                is_crimson
                and not crimson_unready_r
                and hl >= 2
                and dl <= max(1, hl - 1)
                and any(
                    jc_c.debuff
                    and not perm_debuff[ci_c]
                    and (
                        jc_c.edition == "polychrome"
                        or jc_c.key in (
                            "j_blueprint", "j_brainstorm", "j_photograph", "j_triboulet",
                            "j_hanging_chad", "j_sock_and_buskin", "j_baron", "j_bloodstone", "j_ancient",
                            "j_cavendish", "j_card_sharp", "j_duo", "j_trio", "j_family",
                            "j_order", "j_tribe", "j_blackboard", "j_hologram", "j_constellation",
                            "j_vampire", "j_campfire", "j_obelisk", "j_drivers_license",
                        )
                    )
                    for ci_c, jc_c in enumerate(sim_jokers)
                )
            )
            banner_disc_thr = 0.78 if (has_photo_r or (primary_hand == "Pair" and obs_p_hname == "High Card")) else 0.55
            sharp_flush_primed_r = (
                flush_arch
                and obs_p_hname != "Flush"
                and any(not rj.debuff and not rj.hidden and rj.key == "j_card_sharp" for rj in sim_jokers)
                and sim_st.hands.get("Flush") is not None
                and sim_st.hands["Flush"].played_this_round >= 1
            )
            rem_has_mult_out_r = (
                base_state.ante == 8
                and base_state.effective_blind_active()
                and base_state.blind.boss
                and obs_p_sc * float(hl) < need_now * 0.82
                and sum(1 for c_ro in draw_pile[draw_idx:] if not c_ro.hidden and not c_ro.debuff and (c_ro.is_steel or c_ro.is_glass)) >= 2
            )
            non_banner_disc_thr = 0.92 if (sharp_flush_primed_r or not (has_green or has_ramen)) else (0.88 if rem_has_mult_out_r else 0.75)
            dl_plenty = (dl >= hl) or (eff_base_disc_r <= 2 and dl >= max(1, hl - 1))
            if not has_banner and not any_hid_now:
                if not has_green and not has_ramen and obs_p_sc * eff_hl_pace < need_now * 0.98:
                    non_banner_disc_thr = max(non_banner_disc_thr, 0.99)
                elif obs_p_sc * eff_hl_pace < need_now * (0.95 if dl_plenty else 0.90):
                    non_banner_disc_thr = max(non_banner_disc_thr, 0.94 if dl_plenty else 0.92)
            elif not has_banner and obs_p_sc * eff_hl_pace < need_now * 0.90 and non_banner_disc_thr < 0.92:
                non_banner_disc_thr = 0.92
            want_disc = (
                dl > 0
                and draw_idx < len(draw_pile)
                and obs_p_sc < need_now
                and not banner_pair_ready
                and not save_disc_for_final_x
                and not crimson_carry_deb_r
                and (
                    (hl == 1 and obs_p_sc < need_now)
                    or eye_forced_primary_r
                    or (is_eye and (not obs_p_deb) and obs_p_hname == "High Card" and sim_st.hands.get("Pair") is not None and sim_st.hands["Pair"].played_this_round > 0)
                    or (obs_p_sc < pace_now * (banner_disc_thr if has_banner else non_banner_disc_thr))
                    or ((is_fish or is_house or is_mark or is_wheel) and any_hid_now and obs_p_sc < pace_now * 1.15)
                )
            )
            if want_disc:
                drop_c = _choose_followup_discard(
                    cur_hand, blind_hid_ids, sim_jokers, sim_st, hl, obs_p_sc,
                    flush_arch, has_bb, has_sm, pareidolia, anc_suit_roll, debuff_suit_roll,
                    is_fish, is_house, is_wheel, is_serpent, bell_fc, need_now=need_now,
                    primary_hand=primary_hand, disc_used=disc_used, c_slots_rem=base_c_slots_rem,
                )
                if drop_c:
                    if has_burnt and disc_used == 0 and not any(c.hidden or id(c) in blind_hid_ids for c in drop_c):
                        bf_name, _, _ = evaluate_poker_hand(drop_c, has_ff, has_sc, has_sm, has_sp)
                        if bf_name in sim_st.hands:
                            _mark_hand_mutable(bf_name)
                            hi_bf = sim_st.hands[bf_name]
                            hi_bf.level += 1
                            hi_bf.chips += hi_bf.l_chips
                            hi_bf.mult += hi_bf.l_mult
                    c_slots_fd = base_c_slots_rem
                    mail_copies_fd = _count_joker_key_copies(sim_jokers, "j_mail") if mail_rank else 0
                    for cd in drop_c:
                        if cd.hidden or id(cd) in blind_hid_ids or cd.debuff:
                            continue
                        if cd.seal == "Purple" and c_slots_fd > 0:
                            if not is_ante8_boss:
                                side_val += sw_purp_r if sw_purp_r is not None else 3.5
                            c_slots_fd -= 1
                        if mail_copies_fd > 0 and mail_rank and not cd.is_stone and cd.rank == mail_rank:
                            sim_st.money += 5 * mail_copies_fd
                            if not is_ante8_boss:
                                side_val += 5.0 * float(mail_copies_fd)
                    d_ids = {id(c) for c in drop_c}
                    cur_hand = [c for c in cur_hand if id(c) not in d_ids]
                    dn = min(3 if is_serpent else len(drop_c), len(draw_pile) - draw_idx)
                    draw_idx = _draw_cards_into_hand(
                        cur_hand, draw_pile, draw_idx, dn, blind_hid_ids,
                        is_fish=False, is_mark=is_mark, is_wheel=is_wheel,
                        pareidolia=pareidolia, wheel_prob=wheel_prob, wheel_rng_r=wheel_rng_r,
                    )
                    if has_delayed and disc_used == 0 and not is_ante8_boss:
                        side_val -= 2.0 * dl
                    dl -= 1
                    disc_used += 1
                    for jd in sim_jokers:
                        if jd.debuff or jd.hidden:
                            continue
                        if jd.key == "j_green_joker":
                            jd.ability["mult"] = max(0.0, float(jd.ability.get("mult", 0.0)) - 1.0)
                        elif jd.key == "j_ramen":
                            jd.ability["x_mult"] = max(1.0, float(jd.ability.get("x_mult", 2.0)) - 0.01 * len(drop_c))
                        elif jd.key == "j_hit_the_road":
                            n_jk2 = sum(
                                1 for cd in drop_c
                                if not cd.hidden and id(cd) not in blind_hid_ids and not cd.debuff and not cd.is_stone and cd.rank_id == 11
                            )
                            if n_jk2 > 0:
                                htr_s2 = float(jd.ability.get("extra", 0.5) if not isinstance(jd.ability.get("extra"), dict) else 0.5)
                                jd.ability["x_mult"] = float(jd.ability.get("x_mult", 1.0)) + htr_s2 * n_jk2
                        elif jd.key == "j_castle" and castle_suit:
                            n_cs2 = sum(
                                1 for cd in drop_c
                                if not cd.hidden and id(cd) not in blind_hid_ids and not cd.debuff and cd.is_suit(str(castle_suit), smeared=has_sm)
                            )
                            if n_cs2 > 0:
                                exc2 = dict(jd.ability.get("extra", {})) if isinstance(jd.ability.get("extra"), dict) else {}
                                exc2["chips"] = float(exc2.get("chips", 0.0)) + float(exc2.get("chip_mod", 3.0)) * n_cs2
                                jd.ability["extra"] = exc2
                        elif jd.key == "j_yorick":
                            exy2 = jd.ability.get("extra", {}) if isinstance(jd.ability.get("extra"), dict) else {}
                            y_per2 = max(1, int(exy2.get("discards", 23) or 23))
                            y_step2 = float(exy2.get("xmult", 1.0) or 1.0)
                            y_rem2 = int(jd.ability.get("yorick_discards", y_per2) or y_per2) - len(drop_c)
                            while y_rem2 <= 0:
                                jd.ability["x_mult"] = float(jd.ability.get("x_mult", 1.0) or 1.0) + y_step2
                                y_rem2 += y_per2
                            jd.ability["yorick_discards"] = y_rem2
                    continue

            # Play chosen hand
            hook_pre_applied_f = False
            if is_hook and h_cards and hook_rng_r is not None:
                h_cards, hk_sv_f = _apply_hook_discard(
                    h_cards, sim_jokers, hook_rng_r,
                    c_slots_rem=base_c_slots_rem, mail_rank=mail_rank,
                    sim_st=sim_st, is_ante8_boss=is_ante8_boss, blind_hid_ids=blind_hid_ids,
                    castle_suit=castle_suit, has_sm=has_sm,
                    purple_val=(sw_purp_r if sw_purp_r is not None else 3.5),
                )
                side_val += hk_sv_f
                hook_pre_applied_f = True
                prev_b_dis_f = sim_st.blind.disabled
                sim_st.blind.disabled = True
                p_res = score_hand(sim_st, p_cards, h_cards, active_sim_jokers)
                sim_st.blind.disabled = prev_b_dis_f
                mat_cf = _count_joker_key_copies(active_sim_jokers, "j_matador")
                if mat_cf > 0:
                    mat_dol_f = 8.0 * float(mat_cf)
                    sim_st.money += int(mat_dol_f)
                    if not is_ante8_boss:
                        side_val += mat_dol_f
                p_sc = _sample_rollout_score(sim_st, active_sim_jokers, p_res, roll_rng, has_sm)
            last_hand_name = p_res.hand_name
            term_jokers = active_sim_jokers
            cur_chips += p_sc
            hl -= 1
            if sw_r is not None and not is_ante8_boss:
                ox_loss_f = float(sim_st.money) if (ox_hand and p_res.hand_name == ox_hand and sim_st.money > 0) else 0.0
                tooth_loss_f = float(len(p_cards)) if is_tooth else 0.0
                pos_dol_f = max(0.0, float(p_res.expected_dollars) + ox_loss_f + tooth_loss_f)
                lc_xm_fu = _expected_lucky_cat_xmult_gain(sim_st, active_sim_jokers, p_res)
                w_m_fu = sw_mult_r if sw_mult_r is not None else (1.85 * hr_sw_r)
                w_c_fu = sw_chips_r if sw_chips_r is not None else (0.36 * hr_sw_r)
                w_x_fu = sw_xmult_r if sw_xmult_r is not None else (28.0 * hr_sw_r)
                side_val += (
                    pos_dol_f
                    + p_res.before_mult_gain * w_m_fu
                    + p_res.before_chips_gain * w_c_fu
                    + (p_res.before_xmult_gain + lc_xm_fu) * w_x_fu
                )
                if has_telescope_sw_r and not p_res.debuffed_hand and p_res.hand_name != primary_hand:
                    prim_pf = int(sim_st.hands[primary_hand].played) if primary_hand in sim_st.hands else 0
                    oth_pf = int(sim_st.hands[p_res.hand_name].played) if p_res.hand_name in sim_st.hands else 0
                    tel_gap_f = prim_pf - (oth_pf + 1)
                    if tel_gap_f <= 0:
                        side_val -= max(12.0, 2.0 * (sw_blue_r if sw_blue_r is not None else (6.0 * hr_sw_r)))
                    elif tel_gap_f <= 1:
                        side_val -= 2.5 * hr_sw_r
                    elif tel_gap_f <= 3:
                        side_val -= 1.5 * hr_sw_r
                    else:
                        side_val -= 0.75 * hr_sw_r
            if not is_ante8_boss and p_res.glass_count > 0:
                p_brk_f = min(1.0, float(sim_st.probabilities_normal or 1.0) / 4.0)
                if sw_glass_r is not None:
                    win_only_dol_val -= sw_glass_r * p_brk_f * float(p_res.glass_count)
                elif not has_glass_joker:
                    win_only_dol_val -= 4.0 * p_brk_f * float(p_res.glass_count)
            if is_tooth:
                if not is_ante8_boss:
                    win_only_dol_val -= float(len(p_cards))
                sim_st.money -= len(p_cards)
            if ox_hand and p_res.hand_name == ox_hand and sim_st.money > 0:
                if not is_ante8_boss:
                    ox_pen_cap2 = 8.0 if (base_state.ante >= 5 and not (base_state.has_joker("j_bull") or base_state.has_joker("j_bootstraps"))) else 14.0
                    win_only_dol_val -= min(float(sim_st.money), ox_pen_cap2)
                sim_st.money = 0
            if p_res.resets_ride_the_bus:
                has_live_rtb2 = False
                rtb_cur2 = 0.0
                for jr2 in sim_jokers:
                    if jr2.key == "j_ride_the_bus" and not jr2.debuff and not jr2.hidden:
                        has_live_rtb2 = True
                        rtb_cur2 += float(jr2.ability.get("mult", 0.0) or 0.0)
                        jr2.ability["mult"] = 0.0
                if not is_ante8_boss and has_live_rtb2:
                    if rtb_cur2 >= 18.0 and ob_horizon > 0.0:
                        cont_mult *= 1.0 / (1.0 + 0.08 * math.log1p(rtb_cur2 / 8.0) * ob_horizon)
                    else:
                        side_val -= (rtb_cur2 * 1.2 + 3.0)
            if p_res.resets_obelisk:
                has_live_ob2 = False
                ob_prod2 = 1.0
                for jo2 in sim_jokers:
                    if jo2.key == "j_obelisk":
                        if not jo2.debuff and not jo2.hidden:
                            has_live_ob2 = True
                            jx2 = float(jo2.ability.get("x_mult", 1.0) or 1.0)
                            if jx2 > 1.0:
                                ob_prod2 *= jx2
                        jo2.ability["x_mult"] = 1.0
                if not is_ante8_boss and has_live_ob2:
                    if ob_prod2 > 1.0 and ob_horizon > 0.0:
                        cont_mult *= 1.0 / (1.0 + 0.35 * math.log(ob_prod2) * ob_horizon)
                    elif ob_prod2 <= 1.0:
                        p_cnts2 = sorted((h.played for h in sim_st.hands.values()), reverse=True)
                        max_p_ob2 = p_cnts2[0] if p_cnts2 else 0
                        sec_p_ob2 = p_cnts2[1] if len(p_cnts2) > 1 else 0
                        if max_p_ob2 >= 9 and (max_p_ob2 - sec_p_ob2) >= 3:
                            side_val -= 2.0
            if not p_res.debuffed_hand and p_res.hand_name in work_hands:
                _mark_hand_mutable(p_res.hand_name)
            extra_sv_f, dna_copies_f, dna_clone_f = _apply_play_joker_and_hand_updates(
                sim_st, sim_jokers, p_res, p_cards,
                is_mouth=is_mouth, is_arm=is_arm, ante=base_state.ante,
                discards_left_base=base_state.discards_left, remaining_total=remaining_total,
                add_score=p_sc, is_step0=False, primary_hand=primary_hand,
                used_jokers=active_sim_jokers,
            )
            side_val += extra_sv_f

            if is_crimson and cur_chips < target_chips and hl > 0 and len(sim_jokers) >= 1:
                _crimson_next_victim(sim_jokers, perm_debuff, rng_sample_idx, hl, base_state.hands_left)

            cur_hand = list(h_cards)
            if cur_chips < target_chips and hl > 0:
                if is_hook and not hook_pre_applied_f and cur_hand and hook_rng_r is not None:
                    cur_hand, hk_sv_f2 = _apply_hook_discard(
                        cur_hand, sim_jokers, hook_rng_r,
                        c_slots_rem=base_c_slots_rem, mail_rank=mail_rank,
                        sim_st=sim_st, is_ante8_boss=is_ante8_boss, blind_hid_ids=blind_hid_ids,
                        castle_suit=castle_suit, has_sm=has_sm,
                        purple_val=(sw_purp_r if sw_purp_r is not None else 3.5),
                    )
                    side_val += hk_sv_f2
                if dna_copies_f > 0 and dna_clone_f is not None:
                    for _ in range(dna_copies_f):
                        cur_hand.append(copy.copy(dna_clone_f))
                ref_n = (
                    min(3, len(draw_pile) - draw_idx)
                    if is_serpent
                    else min(max(0, h_size - len(cur_hand)), len(draw_pile) - draw_idx)
                )
                draw_idx = _draw_cards_into_hand(
                    cur_hand, draw_pile, draw_idx, ref_n, blind_hid_ids,
                    is_fish=is_fish, is_mark=is_mark, is_wheel=is_wheel,
                    pareidolia=pareidolia, wheel_prob=wheel_prob, wheel_rng_r=wheel_rng_r,
                )
            elif dna_copies_f > 0 and dna_clone_f is not None:
                for _ in range(dna_copies_f):
                    cur_hand.append(copy.copy(dna_clone_f))

        mime_reps_end = _count_joker_key_copies(term_jokers, "j_mime", exclude_expiring=True)
        added_sc, clear_inc, util_inc = _score_terminal_trajectory(
            base_state, cur_chips, start_chips, target_chips, remaining_total,
            hl, dl, dollar_per_hand, side_val, win_only_dol_val, trash_hand_pen,
            cur_hand, blind_hid_ids, mr_bones_roll, bones_target_roll, is_crimson,
            cont_mult=cont_mult,
            c_slots_rem=base_c_slots_rem,
            mime_reps=mime_reps_end,
            last_hand_name=last_hand_name,
            primary_hand=primary_hand,
            shadow_weights=sw_r,
        )
        total_added_scores += added_sc
        clears += clear_inc
        total_util += util_inc

    return (
        total_util / n_shuf,
        clears / n_shuf,
        total_added_scores / n_shuf,
        max_first_hit,
        total_first_hits / n_shuf,
    )


def _build_crn_shuffles(
    state: GameState,
    n_samples: int,
    seed_override: Optional[int] = None,
    allow_fast_cap: bool = True,
) -> List[Tuple[List[PlayingCard], Dict[int, PlayingCard]]]:
    """Build K fair CRN shuffles of unseen cards and any face-down hand cards."""
    if allow_fast_cap:
        if os.environ.get("BALATRO_AI_RL_FAST") == "1" and n_samples > 8:
            n_samples = 8
        elif os.environ.get("BALATRO_AI_FAST_SIM") == "1" and n_samples > 10:
            n_samples = 10
    seed_val = (
        seed_override
        if seed_override is not None
        else (202604 + state.ante * 131 + state.round * 37 + state.hands_left * 11 + state.discards_left * 5)
    )
    rng = random.Random(seed_val)
    hidden_hand_idxs = [i for i, c in enumerate(state.hand) if c.hidden]
    is_mark = state.effective_blind_active() and (state.blind.key == "bl_mark" or state.blind.name == "The Mark")
    mark_pool = _unknown_mark_face_pool(state) if (is_mark and hidden_hand_idxs) else []

    if state.remaining_deck:
        base_rem = list(state.remaining_deck)
    elif not state.full_deck:
        vis_used = Counter((c.rank_id, c.suit) for c in state.hand if not c.hidden)
        base_rem = []
        for sc in _synth_standard_deck(state.deck):
            k_rs = (sc.rank_id, sc.suit)
            if vis_used[k_rs] > 0:
                vis_used[k_rs] -= 1
                continue
            base_rem.append(sc)
    else:
        base_rem = []

    hidden_guess_pool: List[PlayingCard] = []
    if hidden_hand_idxs and state.full_deck:
        rem_counts = Counter((c.rank_id, c.suit, c.enhancement, c.edition, c.seal) for c in base_rem)
        vis_counts = Counter((c.rank_id, c.suit, c.enhancement, c.edition, c.seal) for c in state.hand if not c.hidden)
        used_counts = rem_counts + vis_counts
        for fc in state.full_deck:
            sig = (fc.rank_id, fc.suit, fc.enhancement, fc.edition, fc.seal)
            if used_counts[sig] > 0:
                used_counts[sig] -= 1
                continue
            hidden_guess_pool.append(fc)

    def _card_sort_rank(c_sr: PlayingCard) -> int:
        return 0 if c_sr.is_stone else int(c_sr.rank_id)

    sort_intervals: Optional[Dict[int, Tuple[int, int]]] = None
    if hidden_hand_idxs:
        vis_anchors = [
            (i, _card_sort_rank(c))
            for i, c in enumerate(state.hand)
            if not c.hidden and (c.is_stone or 2 <= c.rank_id <= 14)
        ]
        if vis_anchors and all(
            vis_anchors[k][1] >= vis_anchors[k + 1][1] for k in range(len(vis_anchors) - 1)
        ):
            sort_intervals = {}
            for h_pos in hidden_hand_idxs:
                hi_r = 14
                lo_r = 0
                for v_pos, v_rk in vis_anchors:
                    if v_pos < h_pos:
                        hi_r = v_rk
                    elif v_pos > h_pos:
                        lo_r = v_rk
                        break
                sort_intervals[h_pos] = (lo_r, hi_r)

    def _sample_sort_interval_map(src_pool: List[PlayingCard]) -> Optional[Dict[int, PlayingCard]]:
        if sort_intervals is None or len(src_pool) < len(hidden_hand_idxs):
            return None
        pool_rks = [_card_sort_rank(c) for c in src_pool]
        slot_elig_cnts = {
            h_pos: sum(1 for rk in pool_rks if sort_intervals[h_pos][0] <= rk <= sort_intervals[h_pos][1])
            for h_pos in hidden_hand_idxs
        }
        if any(cnt <= 0 for cnt in slot_elig_cnts.values()):
            return None
        slot_order = sorted(hidden_hand_idxs, key=lambda h_pos: (slot_elig_cnts[h_pos], h_pos))
        for _ in range(4):
            used_pi: set[int] = set()
            assigned: Dict[int, PlayingCard] = {}
            ok = True
            for h_pos in slot_order:
                lo_r, hi_r = sort_intervals[h_pos]
                elig = [
                    pi for pi, rk in enumerate(pool_rks)
                    if pi not in used_pi and lo_r <= rk <= hi_r
                ]
                if not elig:
                    ok = False
                    break
                pick_pi = rng.choice(elig)
                used_pi.add(pick_pi)
                assigned[h_pos] = src_pool[pick_pi]
            if ok:
                # Enforce descending rank order within adjacent hidden blocks sharing the same interval
                grp_start = 0
                m_h = len(hidden_hand_idxs)
                while grp_start < m_h:
                    iv0 = sort_intervals[hidden_hand_idxs[grp_start]]
                    grp_end = grp_start + 1
                    while grp_end < m_h and sort_intervals[hidden_hand_idxs[grp_end]] == iv0:
                        grp_end += 1
                    if grp_end - grp_start > 1:
                        grp_slots = hidden_hand_idxs[grp_start:grp_end]
                        grp_cards = sorted(
                            (assigned[sp] for sp in grp_slots),
                            key=_card_sort_rank,
                            reverse=True,
                        )
                        for sp, sc_a in zip(grp_slots, grp_cards):
                            assigned[sp] = sc_a
                    grp_start = grp_end
                return {h_pos: copy.copy(assigned[h_pos]) for h_pos in hidden_hand_idxs}
        return None

    out: List[Tuple[List[PlayingCard], Dict[int, PlayingCard]]] = []
    for _ in range(max(1, n_samples)):
        pile = list(base_rem)
        rng.shuffle(pile)
        hid_map: Dict[int, PlayingCard] = {}
        if hidden_hand_idxs:
            if is_mark and mark_pool:
                iv_map = _sample_sort_interval_map(mark_pool) if len(mark_pool) >= len(hidden_hand_idxs) else None
                if iv_map is not None:
                    hid_map = iv_map
                else:
                    if len(mark_pool) >= len(hidden_hand_idxs):
                        samp = rng.sample(mark_pool, len(hidden_hand_idxs))
                    else:
                        samp = list(mark_pool) + [
                            PlayingCard(index=900 + k, rank="Jack", rank_id=11, suit="Spades", base_chips=10)
                            for k in range(len(hidden_hand_idxs) - len(mark_pool))
                        ]
                    hid_map = dict(zip(hidden_hand_idxs, [copy.copy(c) for c in samp]))
            else:
                src_pool = hidden_guess_pool if len(hidden_guess_pool) >= len(hidden_hand_idxs) else pile
                if src_pool:
                    iv_map = _sample_sort_interval_map(src_pool)
                    if iv_map is not None:
                        hid_map = iv_map
                    else:
                        if len(src_pool) >= len(hidden_hand_idxs):
                            samp = rng.sample(src_pool, len(hidden_hand_idxs))
                        else:
                            samp = [rng.choice(src_pool) for _ in range(len(hidden_hand_idxs))]
                        hid_map = dict(zip(hidden_hand_idxs, [copy.copy(c) for c in samp]))
        out.append((pile, hid_map))
    return out


def _evaluate_discard_stats(
    state: GameState,
    discard_idxs: Tuple[int, ...],
    remaining: float,
    samples: int = 24,
    ignore_penalties: bool = False,
    sim_jokers: Optional[List[JokerCard]] = None,
) -> Tuple[float, float, float]:
    """Compatibility wrapper returning (ev_score_equiv, win_prob, max_hit) via whole-blind rollout."""
    eval_st, _ = _effective_eval_state(state)
    eval_st = copy.copy(eval_st)
    eval_st.blind = copy.copy(eval_st.blind)
    eval_st.blind.chips_needed = max(1, int(round(float(eval_st.chips) + max(1.0, float(remaining)))))
    primary_hand, _ = infer_primary_hand_and_suit(eval_st)
    jokers_use = list(sim_jokers) if sim_jokers is not None else fast_scoring_joker_order(eval_st)
    disc_seed = 202604 + eval_st.ante * 131 + eval_st.round * 37 + eval_st.discards_left * 5 + len(discard_idxs) * 19
    shuffles = _build_crn_shuffles(eval_st, samples, seed_override=disc_seed)
    util, clear_p, mean_added, max_first, mean_first = _rollout_remaining_blind(
        eval_st, "discard", None, discard_idxs, shuffles, primary_hand, jokers_use
    )
    pen = 0.0
    if not ignore_penalties:
        if eval_st.has_joker("j_green_joker"):
            gm = max(10.0, sum(float(j.ability.get("mult", 0)) for j in eval_st.jokers if not j.hidden and not j.debuff and j.key == "j_green_joker") + 15.0)
            pen += min(2800.0, max(120.0, float(remaining) * min(0.04, 1.2 / gm)))
        if eval_st.has_joker("j_ramen"):
            pen += len(discard_idxs) * min(400.0, max(60.0, float(remaining) * 0.02))
        if eval_st.has_joker("j_banner"):
            pen += 110.0
    ev_equiv = mean_first - pen + (clear_p * float(remaining) * 0.5 if eval_st.hands_left == 1 else 0.0)
    return ev_equiv, clear_p, max_first


def _estimate_discard_ev(
    state: GameState,
    discard_idxs: Tuple[int, ...],
    remaining: float,
    samples: int = 24,
    sim_jokers: Optional[List[JokerCard]] = None,
) -> float:
    return _evaluate_discard_stats(state, discard_idxs, remaining, samples=samples, sim_jokers=sim_jokers)[0]
