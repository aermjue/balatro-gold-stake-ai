"""Exact Balatro 1.0.1o scoring engine matching functions/state_events.lua and card.lua."""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from balatro_ai.engine.cards import GameState, JokerCard, PlayingCard
from balatro_ai.engine.joker_metadata import BLUEPRINT_INCOMPATIBLE_KEYS
from balatro_ai.engine.poker import evaluate_poker_hand


ENHANCEMENT_BONUS_CHIPS = {
    "m_bonus": 30,
    "m_stone": 50,
}

ENHANCEMENT_MULT = {
    "m_mult": 4,
}

ENHANCEMENT_X_MULT = {
    "m_glass": 2.0,
}

ENHANCEMENT_H_X_MULT = {
    "m_steel": 1.5,
}

_ALL_SUITS: Tuple[str, ...] = ("Hearts", "Diamonds", "Spades", "Clubs")

_SUIT_JOKER_MAP: Dict[str, str] = {
    "j_greedy_joker": "Diamonds",
    "j_lusty_joker": "Hearts",
    "j_wrathful_joker": "Spades",
    "j_gluttenous_joker": "Clubs",
}

_HAND_XM_MAP: Dict[str, Tuple[str, float]] = {
    "j_duo": ("Pair", 2.0),
    "j_trio": ("Three of a Kind", 3.0),
    "j_family": ("Four of a Kind", 4.0),
    "j_order": ("Straight", 3.0),
    "j_tribe": ("Flush", 2.0),
}

_PLANET_TO_HAND: Dict[str, str] = {
    "c_pluto": "High Card",
    "c_mercury": "Pair",
    "c_uranus": "Two Pair",
    "c_venus": "Three of a Kind",
    "c_saturn": "Straight",
    "c_jupiter": "Flush",
    "c_earth": "Full House",
    "c_mars": "Four of a Kind",
    "c_neptune": "Straight Flush",
    "c_planet_x": "Five of a Kind",
    "c_ceres": "Flush House",
    "c_eris": "Flush Five",
}


@dataclass
class ScoreResult:
    hand_name: str
    min_score: int
    expected_score: float
    max_score: int
    debuffed_hand: bool = False
    scoring_cards: List[PlayingCard] = field(default_factory=list)
    expected_dollars: float = 0.0
    glass_count: int = 0
    resets_ride_the_bus: bool = False
    resets_obelisk: bool = False
    before_mult_gain: float = 0.0
    before_chips_gain: float = 0.0
    before_xmult_gain: float = 0.0


try:
    from balatro_ai.engine._fast_core import fast_score_hand as _fast_score_hand
except ImportError:
    _fast_score_hand = None


def _joker_active(j: JokerCard) -> bool:
    return (not j.hidden) and (not j.debuff)


def _resolve_blueprint_target(
    jokers: List[JokerCard],
    idx: int,
) -> Optional[JokerCard]:
    """Resolve Blueprint/Brainstorm chain starting at jokers[idx], returning target Joker or None."""
    visited: Set[int] = set()
    cur_idx = idx
    while True:
        if cur_idx in visited or cur_idx < 0 or cur_idx >= len(jokers):
            return None
        visited.add(cur_idx)
        j = jokers[cur_idx]
        if not _joker_active(j):
            return None
        if j.key == "j_blueprint":
            cur_idx = cur_idx + 1
        elif j.key == "j_brainstorm":
            cur_idx = 0
        else:
            if j.key in BLUEPRINT_INCOMPATIBLE_KEYS:
                return None
            return j


def _blind_debuffs_hand(
    state: GameState,
    played: List[PlayingCard],
    poker_hands: Dict[str, List[List[PlayingCard]]],
    hand_name: str,
) -> bool:
    if not state.effective_blind_active():
        return False
    b = state.blind
    deb = b.debuff
    if deb.get("hand") and poker_hands.get(deb["hand"]):
        return True
    h_ge = deb.get("h_size_ge")
    if h_ge and len(played) < int(h_ge):
        return True
    h_le = deb.get("h_size_le")
    if h_le and len(played) > int(h_le):
        return True
    if (b.key == "bl_psychic" or b.name == "The Psychic") and len(played) < 5:
        return True
    if b.key == "bl_eye" or b.name == "The Eye":
        hinfo = state.hands.get(hand_name)
        if hinfo and hinfo.played_this_round > 0:
            return True
    if b.key == "bl_mouth" or b.name == "The Mouth":
        if b.only_hand and b.only_hand != hand_name:
            return True
    return False


def _simulate_once(
    state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    jokers: List[JokerCard],
    rng_mode: str = "expected",  # "min" | "expected" | "max"
    hook_rf_drop: bool = False,
) -> ScoreResult:
    n_jokers = len(jokers)
    active_list: List[bool] = [False] * n_jokers
    eff_list: List[Optional[JokerCard]] = [None] * n_jokers
    eff_idx_list: List[int] = list(range(n_jokers))
    joker_obj_to_idx: Dict[int, int] = {id(j): i for i, j in enumerate(jokers)}
    eff_keys: Set[str] = set()
    active_keys: Set[str] = set()
    oops_mult = 1
    for i, j in enumerate(jokers):
        if (not j.hidden) and (not j.debuff):
            active_list[i] = True
            jk_raw = j.key
            active_keys.add(jk_raw)
            if jk_raw == "j_oops":
                oops_mult *= 2
            if jk_raw in ("j_blueprint", "j_brainstorm"):
                ej = _resolve_blueprint_target(jokers, i)
                eff_list[i] = ej
                if ej is not None:
                    eff_keys.add(ej.key)
                    eff_idx_list[i] = joker_obj_to_idx.get(id(ej), i)
            else:
                eff_list[i] = j
                eff_keys.add(jk_raw)

    four_fingers = "j_four_fingers" in active_keys
    shortcut = "j_shortcut" in active_keys
    smeared = "j_smeared" in active_keys
    splash = "j_splash" in active_keys
    pareidolia = "j_pareidolia" in active_keys
    if state.raw or state.profile_name == "HEADLESS":
        if any(j.hidden for j in state.jokers) and not any(j.hidden for j in jokers):
            # Inferred unhidden Amber Acorn assignment: state.probabilities_normal already reflects live Oops!
            prob_normal = state.probabilities_normal
        else:
            live_oops = 2 ** sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_oops")
            prob_normal = state.probabilities_normal * (oops_mult / max(1, live_oops))
    else:
        prob_normal = state.probabilities_normal * oops_mult

    is_mark_for_eval = state.effective_blind_active() and (
        state.blind.key == "bl_mark" or state.blind.name == "The Mark"
    )
    hand_name, scoring_hand, poker_hands = evaluate_poker_hand(
        played,
        four_fingers=four_fingers,
        shortcut=shortcut,
        smeared=smeared,
        splash=splash,
        mark_hidden_faces=(is_mark_for_eval and not pareidolia),
    )

    debuffed_hand = _blind_debuffs_hand(state, played, poker_hands, hand_name)
    if debuffed_hand:
        debuff_dollars = 0.0
        if state.effective_blind_active() and state.blind.boss:
            for idx in range(n_jokers):
                if active_list[idx] and eff_list[idx] is not None and eff_list[idx].key == "j_matador":
                    debuff_dollars += float(eff_list[idx].ability.get("extra", 8))
        return ScoreResult(
            hand_name=hand_name,
            min_score=0,
            expected_score=0.0,
            max_score=0,
            debuffed_hand=True,
            scoring_cards=scoring_hand,
            expected_dollars=debuff_dollars,
        )

    hinfo = state.hands.get(hand_name)
    base_chips = float(hinfo.chips if hinfo else 10)
    base_mult = float(hinfo.mult if hinfo else 1)
    level = int(hinfo.level if hinfo else 1)
    played_total = int(hinfo.played if hinfo else 0)
    played_this_round = int(hinfo.played_this_round if hinfo else 0)

    blind_triggered = False
    boss_active = state.effective_blind_active() and state.blind.boss
    bname = state.blind.name if boss_active else ""
    bkey = state.blind.key if boss_active else ""

    # The Arm lowers level by 1 before scoring if level > 1
    if state.effective_blind_active() and (state.blind.key == "bl_arm" or state.blind.name == "The Arm") and level > 1:
        l_chips = float(hinfo.l_chips if hinfo else 10)
        l_mult = float(hinfo.l_mult if hinfo else 1)
        base_chips = max(0.0, base_chips - l_chips)
        base_mult = max(1.0, base_mult - l_mult)
        level -= 1
        blind_triggered = True

    if boss_active:
        if bkey == "bl_flint" or bname == "The Flint":
            blind_triggered = True
        elif (bkey == "bl_psychic" or bname == "The Psychic") and len(played) < 5:
            blind_triggered = True
        elif (
            bkey in ("bl_head", "bl_goad", "bl_window", "bl_club", "bl_plant", "bl_pillar", "bl_final_leaf")
            or bname in ("The Head", "The Goad", "The Window", "The Club", "The Plant", "The Pillar", "Verdant Leaf")
        ):
            if any(c.debuff for c in played):
                blind_triggered = True

    # Stage 1: context.before Jokers (do NOT mutate live state objects!)
    joker_temp_mult: Dict[int, float] = {}
    joker_temp_chips: Dict[int, float] = {}
    joker_temp_xmult: Dict[int, float] = {}
    resets_rtb = False
    resets_obelisk = False
    before_mult_gain = 0.0
    before_chips_gain = 0.0
    before_xmult_gain = 0.0
    expected_dollars = 0.0
    live_money = float(state.money)
    is_hook = state.effective_blind_active() and (state.blind.key == "bl_hook" or state.blind.name == "The Hook") and len(held) > 0
    if is_hook and boss_active:
        blind_triggered = True
    hook_drop = min(2, len(held)) if is_hook else 0
    if state.effective_blind_active() and (state.blind.key == "bl_ox" or state.blind.name == "The Ox"):
        most_played = (state.targets or {}).get("most_played_poker_hand") or (
            max(state.hands.items(), key=lambda kv: kv[1].played)[0] if state.hands else None
        )
        if most_played and hand_name == most_played:
            if boss_active:
                blind_triggered = True
            if live_money != 0.0:
                expected_dollars -= live_money
                live_money = 0.0
    if state.effective_blind_active() and (state.blind.key == "bl_tooth" or state.blind.name == "The Tooth"):
        if boss_active:
            blind_triggered = True
        tooth_loss = float(len(played))
        expected_dollars -= tooth_loss
        live_money -= tooth_loss

    # Track Vampire stripping enhancements in-hand and DNA Stage-1 copies
    vampired_cards: Set[int] = set()
    gold_masked_cards: Set[int] = set()
    dna_copies: List[PlayingCard] = []
    dna_added = 0
    is_mark_active = state.effective_blind_active() and (
        state.blind.key == "bl_mark" or state.blind.name == "The Mark"
    )

    def _card_is_face(c_obj: PlayingCard) -> bool:
        return c_obj.is_face(pareidolia=pareidolia) or (is_mark_active and c_obj.hidden and not c_obj.debuff)

    for idx, j in enumerate(jokers):
        if not active_list[idx]:
            continue
        eff_j = eff_list[idx]
        if eff_j is None:
            continue
        is_bp = eff_j is not j
        name = eff_j.name
        ab = eff_j.ability

        if not is_bp:
            if eff_j.key == "j_trousers" and (poker_hands.get("Two Pair") or poker_hands.get("Full House")):
                delta = float(ab.get("extra", 2))
                joker_temp_mult[idx] = float(ab.get("mult", 0)) + delta
                before_mult_gain += delta
            elif eff_j.key == "j_square" and len(played) == 4:
                ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                delta = float(ex.get("chip_mod", 4))
                joker_temp_chips[idx] = float(ex.get("chips", 0)) + delta
                before_chips_gain += delta
            elif eff_j.key == "j_runner" and poker_hands.get("Straight"):
                ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                delta = float(ex.get("chip_mod", 15))
                joker_temp_chips[idx] = float(ex.get("chips", 0)) + delta
                before_chips_gain += delta
            elif eff_j.key == "j_ride_the_bus":
                has_face = any(_card_is_face(c) for c in scoring_hand)
                if has_face:
                    resets_rtb = True
                    joker_temp_mult[idx] = 0.0
                else:
                    delta = float(ab.get("extra", 1))
                    joker_temp_mult[idx] = float(ab.get("mult", 0)) + delta
                    before_mult_gain += delta
            elif eff_j.key == "j_obelisk":
                # Balatro increments played count by 1 before checking Obelisk; reset if another visible hand ties/exceeds
                other_ge = any(
                    k != hand_name and v.visible and v.played >= (played_total + 1)
                    for k, v in state.hands.items()
                )
                if not other_ge:
                    resets_obelisk = True
                    joker_temp_xmult[idx] = 1.0
                else:
                    delta = float(ab.get("extra", 0.2))
                    joker_temp_xmult[idx] = float(ab.get("x_mult", 1.0)) + delta
                    before_xmult_gain += delta
            elif eff_j.key == "j_green_joker":
                ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                delta = float(ex.get("hand_add", 1))
                base_green = max(0.0, float(ab.get("mult", 0)) - (1.0 if is_hook else 0.0))
                joker_temp_mult[idx] = base_green + delta
                before_mult_gain += delta
            elif eff_j.key == "j_vampire":
                cnt = 0
                for c in scoring_hand:
                    has_enh = (c.enhancement != "none" and id(c) not in vampired_cards) or (id(c) in gold_masked_cards)
                    if has_enh and not c.debuff:
                        vampired_cards.add(id(c))
                        gold_masked_cards.discard(id(c))
                        cnt += 1
                if cnt > 0:
                    delta = float(ab.get("extra", 0.1)) * cnt
                    joker_temp_xmult[idx] = float(ab.get("x_mult", 1.0)) + delta
                    before_xmult_gain += delta
            elif eff_j.key == "j_midas_mask":
                for c in scoring_hand:
                    if _card_is_face(c):
                        gold_masked_cards.add(id(c))
                        vampired_cards.discard(id(c))

        # Blueprint-compatible before triggers
        if eff_j.key == "j_space":
            odds = float(ab.get("extra", 4) or 4)
            p = min(1.0, prob_normal / odds)
            l_chips = float(hinfo.l_chips if hinfo else 10)
            l_mult = float(hinfo.l_mult if hinfo else 1)
            if rng_mode == "max" or p >= 1.0:
                base_chips += l_chips
                base_mult += l_mult
            elif rng_mode == "expected" and p > 0:
                base_chips += p * l_chips
                base_mult += p * l_mult
        elif eff_j.key == "j_dna" and state.hands_played == 0 and len(played) == 1:
            dna_c = copy.copy(played[0])
            cid_p0 = id(played[0])
            if cid_p0 in vampired_cards:
                dna_c.enhancement = "none"
            elif cid_p0 in gold_masked_cards:
                dna_c.enhancement = "m_gold"
            dna_copies.append(dna_c)
            dna_added += 1
        elif eff_j.key == "j_todo_list":
            if (ab.get("to_do_poker_hand") or state.get_todo_hand()) == hand_name:
                ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                td_dol = float(ex.get("dollars", 4))
                expected_dollars += td_dol
                live_money += td_dol

    hologram_extra: Dict[int, float] = {}
    if dna_added > 0:
        for h_idx, h_j in enumerate(jokers):
            if active_list[h_idx] and h_j.key == "j_hologram":
                h_delta = float(h_j.ability.get("extra", 0.25) or 0.25) * dna_added
                hologram_extra[h_idx] = h_delta
                before_xmult_gain += h_delta

    if vampired_cards or gold_masked_cards:
        new_scoring_hand: List[PlayingCard] = []
        new_vampired: Set[int] = set()
        new_gold_masked: Set[int] = set()
        for c in scoring_hand:
            cid = id(c)
            if cid in vampired_cards:
                cc = copy.copy(c)
                cc.enhancement = "none"
                new_scoring_hand.append(cc)
                new_vampired.add(id(cc))
            elif cid in gold_masked_cards:
                cc = copy.copy(c)
                cc.enhancement = "m_gold"
                new_scoring_hand.append(cc)
                new_gold_masked.add(id(cc))
            else:
                new_scoring_hand.append(c)
        scoring_hand = new_scoring_hand
        vampired_cards = new_vampired
        gold_masked_cards = new_gold_masked

    # Stage 2: Blind modify_hand (The Flint)
    chips = base_chips
    mult = base_mult
    if state.effective_blind_active() and (state.blind.key == "bl_flint" or state.blind.name == "The Flint"):
        mult = max(float(math.floor(mult * 0.5 + 0.5)), 1.0)
        chips = max(float(math.floor(chips * 0.5 + 0.5)), 0.0)

    # Track per-card / per-joker dynamic state (Hiker perma_bonus, Wee Joker, Lucky Cat)
    hiker_bonus: Dict[int, float] = {}
    wee_extra_chips: Dict[int, float] = {}
    lucky_cat_extra: Dict[int, float] = {}
    glass_count = 0

    # Find first face card for Photograph
    first_face_id: Optional[int] = None
    for c in scoring_hand:
        if _card_is_face(c):
            first_face_id = id(c)
            break

    # Stage 3: Played scoring cards left-to-right with retriggers
    for sc_idx, card in enumerate(scoring_hand):
        if card.debuff:
            continue
        if card.is_glass:
            glass_count += 1

        eff_enh = card.enhancement
        if id(card) in vampired_cards:
            eff_enh = "none"
        elif id(card) in gold_masked_cards:
            eff_enh = "m_gold"
        card_has_rank = (eff_enh != "m_stone") and (not card.hidden)

        reps = 1
        if card.seal == "Red":
            reps += 1
        for j_idx in range(n_jokers):
            if not active_list[j_idx]:
                continue
            eff_j = eff_list[j_idx]
            if eff_j is None:
                continue
            ab = eff_j.ability
            if eff_j.key == "j_sock_and_buskin" and _card_is_face(card):
                reps += int(ab.get("extra", 1) or 1)
            elif eff_j.key == "j_hanging_chad" and sc_idx == 0:
                reps += int(ab.get("extra", 2) or 2)
            elif eff_j.key == "j_dusk" and state.hands_left <= 1:
                reps += int(ab.get("extra", 1) or 1)
            elif eff_j.key in ("j_selzer", "j_seltzer"):
                ex_sz = ab.get("extra")
                if int(1 if ex_sz is None else (ex_sz.get("hands", 1) if isinstance(ex_sz, dict) else ex_sz)) > 0:
                    reps += 1
            elif eff_j.key == "j_hack" and card_has_rank and card.rank_id in (2, 3, 4, 5):
                reps += int(ab.get("extra", 1) or 1)

        for _ in range(reps):
            # Base card chips (on The Mark every face-down card is guaranteed J/Q/K -> 10 base chips)
            c_base = 0 if eff_enh == "m_stone" else (10 if (is_mark_active and card.hidden and not card.debuff) else card.base_chips)
            c_enh_bonus = ENHANCEMENT_BONUS_CHIPS.get(eff_enh, 0)
            chips += c_base + c_enh_bonus + card.bonus_chips + hiker_bonus.get(id(card), 0.0)

            # Card mult / lucky / glass
            if eff_enh == "m_lucky":
                p_mult = min(1.0, prob_normal / 5.0)
                p_dol = min(1.0, prob_normal / 15.0)
                if rng_mode == "max":
                    mult += 20.0
                    expected_dollars += 20.0
                    live_money += 20.0
                elif rng_mode == "expected":
                    mult += 20.0 * p_mult
                    dol_ev = 20.0 * p_dol
                    expected_dollars += dol_ev
                    live_money += dol_ev
                else:
                    if p_mult >= 1.0:
                        mult += 20.0
                    if p_dol >= 1.0:
                        expected_dollars += 20.0
                        live_money += 20.0
                # Lucky Cat check (triggers once per lucky evaluation if EITHER +20 Mult or +$20 procs)
                p_any = 1.0 - (1.0 - p_mult) * (1.0 - p_dol)
                lucky_trig = 1.0 if (rng_mode == "max" or p_any >= 1.0) else (p_any if rng_mode == "expected" else 0.0)
                if lucky_trig > 0:
                    for lc_idx, lc_j in enumerate(jokers):
                        if _joker_active(lc_j) and lc_j.key == "j_lucky_cat":
                            lucky_cat_extra[lc_idx] = (
                                lucky_cat_extra.get(lc_idx, 0.0)
                                + float(lc_j.ability.get("extra", 0.25)) * lucky_trig
                            )
            else:
                mult += ENHANCEMENT_MULT.get(eff_enh, 0)

            if eff_enh in ENHANCEMENT_X_MULT:
                mult *= ENHANCEMENT_X_MULT[eff_enh]

            # Card seal Gold
            if card.seal == "Gold":
                expected_dollars += 3.0
                live_money += 3.0

            # Card edition
            if card.edition == "foil":
                chips += 50.0
            elif card.edition == "holo":
                mult += 10.0
            elif card.edition == "polychrome":
                mult *= 1.5

            # Individual card jokers
            for j_idx in range(n_jokers):
                if not active_list[j_idx]:
                    continue
                eff_j = eff_list[j_idx]
                if eff_j is None:
                    continue
                is_bp = eff_j is not jokers[j_idx]
                ab = eff_j.ability
                jk = eff_j.key

                if jk == "j_hiker":
                    hiker_bonus[id(card)] = hiker_bonus.get(id(card), 0.0) + float(ab.get("extra", 5))
                elif jk == "j_wee" and not is_bp and card_has_rank and card.rank_id == 2:
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    wee_delta = float(ex.get("chip_mod", 8))
                    wee_extra_chips[j_idx] = wee_extra_chips.get(j_idx, 0.0) + wee_delta
                    before_chips_gain += wee_delta
                elif jk == "j_photograph" and id(card) == first_face_id:
                    mult *= float(ab.get("extra", 2))
                elif jk == "j_idol":
                    ir = state.targets.get("idol_rank")
                    isuit = state.targets.get("idol_suit")
                    if ir and isuit and card_has_rank and card.rank == ir and card.is_suit(isuit, smeared=smeared):
                        mult *= float(ab.get("extra", 2))
                elif jk == "j_scary_face" and _card_is_face(card):
                    chips += float(ab.get("extra", 30))
                elif jk == "j_smiley" and _card_is_face(card):
                    mult += float(ab.get("extra", 5))
                elif jk == "j_ticket" and eff_enh == "m_gold":
                    tk_dol = float(ab.get("extra", 4))
                    expected_dollars += tk_dol
                    live_money += tk_dol
                elif jk == "j_scholar" and card_has_rank and card.rank_id == 14:
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    chips += float(ex.get("chips", 20))
                    mult += float(ex.get("mult", 4))
                elif jk == "j_walkie_talkie" and card_has_rank and card.rank_id in (4, 10):
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    chips += float(ex.get("chips", 10))
                    mult += float(ex.get("mult", 4))
                elif jk == "j_business" and _card_is_face(card):
                    odds = float(ab.get("extra", 2) or 2)
                    p = min(1.0, prob_normal / odds)
                    if rng_mode == "max" or p >= 1.0:
                        expected_dollars += 2.0
                        live_money += 2.0
                    elif rng_mode == "expected":
                        dol_ev = 2.0 * p
                        expected_dollars += dol_ev
                        live_money += dol_ev
                elif jk == "j_fibonacci" and card_has_rank and card.rank_id in (2, 3, 5, 8, 14):
                    mult += float(ab.get("extra", 8))
                elif jk == "j_even_steven" and card_has_rank and 2 <= card.rank_id <= 10 and card.rank_id % 2 == 0:
                    mult += float(ab.get("extra", 4))
                elif jk == "j_odd_todd" and card_has_rank and ((2 <= card.rank_id <= 10 and card.rank_id % 2 == 1) or card.rank_id == 14):
                    chips += float(ab.get("extra", 31))
                elif jk in _SUIT_JOKER_MAP:
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    suit_target = ex.get("suit") or _SUIT_JOKER_MAP[jk]
                    if card.is_suit(suit_target, smeared=smeared):
                        mult += float(ex.get("s_mult", 3))
                elif jk == "j_rough_gem" and card.is_suit("Diamonds", smeared=smeared):
                    rg_dol = float(ab.get("extra", 1))
                    expected_dollars += rg_dol
                    live_money += rg_dol
                elif jk == "j_onyx_agate" and card.is_suit("Clubs", smeared=smeared):
                    mult += float(ab.get("extra", 7))
                elif jk == "j_arrowhead" and card.is_suit("Spades", smeared=smeared):
                    chips += float(ab.get("extra", 50))
                elif jk == "j_bloodstone" and card.is_suit("Hearts", smeared=smeared):
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    odds = float(ex.get("odds", 2) or 2)
                    xm = float(ex.get("Xmult", 1.5))
                    p = min(1.0, prob_normal / odds)
                    if rng_mode == "max" or p >= 1.0:
                        mult *= xm
                    elif rng_mode == "expected":
                        mult *= (1.0 - p) + p * xm
                elif jk == "j_ancient":
                    asuit = state.targets.get("ancient_suit")
                    if asuit and card.is_suit(asuit, smeared=smeared):
                        mult *= float(ab.get("extra", 1.5))
                elif jk == "j_triboulet":
                    xm_tr = float(ab.get("extra", 2))
                    if card_has_rank and card.rank_id in (12, 13):
                        mult *= xm_tr
                    elif is_mark_active and card.hidden and not card.debuff:
                        if rng_mode == "max":
                            mult *= xm_tr
                        elif rng_mode == "expected":
                            mult *= (1.0 / 3.0) + (2.0 / 3.0) * xm_tr

    # Stage 4: Held-in-hand cards left-to-right with retriggers
    has_stm_ctx = "j_shoot_the_moon" in active_keys
    has_baron_ctx = "j_baron" in active_keys
    has_rf_ctx = "j_raised_fist" in active_keys
    has_rp_ctx = "j_reserved_parking" in active_keys
    hook_keep_prob = 1.0
    dna_copy_ids: Set[int] = {id(dc) for dc in dna_copies}
    def _eff_held_rank(hc: PlayingCard) -> int:
        if hc.hidden:
            if is_mark_active:
                return 10
            if rng_mode == "min":
                return 2
            if rng_mode == "max":
                return 14
            return 5
        return hc.rank_id

    def _eff_held_chips(hc: PlayingCard) -> float:
        if hc.hidden:
            if is_mark_active:
                return 10.0
            if rng_mode == "min":
                return 2.0
            if rng_mode == "max":
                return 11.0
            return 5.0
        return float(hc.base_chips)

    if is_hook:
        if len(held) <= 2:
            eff_held: List[PlayingCard] = list(dna_copies)
        else:
            has_bb_ctx = "j_blackboard" in active_keys

            def _hook_threat(hc: PlayingCard) -> float:
                th = 0.0
                if not hc.debuff and hc.is_steel:
                    th += 10.0
                if not hc.debuff and not hc.hidden and not hc.is_stone and hc.rank_id == 12 and has_stm_ctx:
                    th += 8.0
                if not hc.debuff and not hc.hidden and not hc.is_stone and hc.rank_id == 13 and has_baron_ctx:
                    th += 8.0
                if not hc.debuff and hc.seal == "Red":
                    th += 4.0
                if has_rf_ctx and not hc.is_stone and not hc.debuff:
                    th += _eff_held_rank(hc) * 0.25
                if has_bb_ctx and (
                    hc.hidden
                    or not (
                        hc.is_suit("Clubs", smeared=smeared, ignore_debuff=True)
                        or hc.is_suit("Spades", smeared=smeared, ignore_debuff=True)
                    )
                ):
                    th -= 50.0
                return th

            if rng_mode == "min":
                if hook_rf_drop:
                    ranked_drop = sorted(
                        range(len(held)),
                        key=lambda i: (1 if held[i].is_stone else 0, _eff_held_rank(held[i]), _hook_threat(held[i])),
                        reverse=True,
                    )[:2]
                else:
                    ranked_drop = sorted(range(len(held)), key=lambda i: _hook_threat(held[i]), reverse=True)[:2]
                drop_set = set(ranked_drop)
                eff_held = [hc for i, hc in enumerate(held) if i not in drop_set] + dna_copies
            elif rng_mode == "max":
                if hook_rf_drop:
                    ranked_drop = sorted(
                        range(len(held)),
                        key=lambda i: (1 if held[i].is_stone else 0, _eff_held_rank(held[i]), -_hook_threat(held[i])),
                        reverse=False,
                    )[:2]
                else:
                    ranked_drop = sorted(range(len(held)), key=lambda i: _hook_threat(held[i]), reverse=False)[:2]
                drop_set = set(ranked_drop)
                eff_held = [hc for i, hc in enumerate(held) if i not in drop_set] + dna_copies
            else:
                eff_held = list(held) + dna_copies
                hook_keep_prob = float(len(held) - 2) / float(len(held))
    else:
        eff_held = list(held) + dna_copies

    # Precompute Raised Fist lowest-rank card (last lowest rank in G.hand.cards)
    has_hidden_held = any(hc.hidden for hc in eff_held)
    raised_fist_id: Optional[int] = None
    rf_winner_weight: Dict[int, Tuple[float, float]] = {}
    if is_hook and len(held) > 2 and has_rf_ctx and rng_mode == "expected":
        rf_cands = sorted([(_eff_held_rank(hc), -idx, hc) for idx, hc in enumerate(held) if not hc.is_stone])
        dna_rf_cands = sorted([(_eff_held_rank(dc), -idx, dc) for idx, dc in enumerate(dna_copies) if not dc.is_stone])
        if dna_rf_cands:
            dna_rk, _, dna_hc = dna_rf_cands[0]
            lower_held = [item for item in rf_cands if item[0] < dna_rk]
            n_lt = len(lower_held)
            if n_lt == 0:
                rf_winner_weight[id(dna_hc)] = (_eff_held_chips(dna_hc), 1.0)
            else:
                total_comb = float(math.comb(len(held), 2))
                for r, (_, _, r_hc) in enumerate(lower_held[:3]):
                    rf_winner_weight[id(r_hc)] = (
                        _eff_held_chips(r_hc),
                        float(math.comb(len(held) - 1 - r, 2 - r)) / total_comb,
                    )
                if n_lt <= 2:
                    rf_winner_weight[id(dna_hc)] = (
                        _eff_held_chips(dna_hc),
                        float(math.comb(len(held) - n_lt, 2 - n_lt)) / total_comb,
                    )
        elif rf_cands:
            total_comb = float(math.comb(len(held), 2))
            for r, (_, _, r_hc) in enumerate(rf_cands[:3]):
                rf_winner_weight[id(r_hc)] = (
                    _eff_held_chips(r_hc),
                    float(math.comb(len(held) - 1 - r, 2 - r)) / total_comb,
                )
    else:
        best_id_val = 15
        raised_nominal = 0
        for hc in eff_held:
            if hc.hidden:
                continue
            if not hc.is_stone and hc.rank_id <= best_id_val:
                best_id_val = hc.rank_id
                raised_nominal = hc.base_chips
                raised_fist_id = id(hc)
        if has_hidden_held:
            if raised_fist_id is None:
                for hc in eff_held:
                    if hc.hidden:
                        raised_fist_id = id(hc)
            hidden_cap = 10 if is_mark_active else (2 if rng_mode == "min" else (11 if rng_mode == "max" else 5))
            if best_id_val == 15 or hidden_cap < raised_nominal:
                raised_nominal = hidden_cap
                for hc in eff_held:
                    if hc.hidden:
                        raised_fist_id = id(hc)
        if raised_fist_id is not None:
            rf_w = (
                1.0
                if id(next((c for c in eff_held if id(c) == raised_fist_id), None)) in dna_copy_ids
                else (hook_keep_prob if (is_hook and len(held) > 2 and rng_mode == "expected" and has_hidden_held) else 1.0)
            )
            rf_winner_weight[raised_fist_id] = (float(raised_nominal), rf_w)

    for hc in eff_held:
        hc_keep_prob = 1.0 if id(hc) in dna_copy_ids else hook_keep_prob
        if hc.hidden and not is_mark_active and id(hc) not in rf_winner_weight:
            continue
        hc_steel = (not hc.debuff and hc.enhancement == "m_steel")
        has_effect = False
        if hc_steel:
            has_effect = True
        if not hc.is_stone and ((not hc.hidden and hc.rank_id == 13) or (is_mark_active and hc.hidden and not hc.debuff)) and has_baron_ctx:
            has_effect = True
        if not hc.is_stone and ((not hc.hidden and hc.rank_id == 12) or (is_mark_active and hc.hidden and not hc.debuff)) and has_stm_ctx:
            has_effect = True
        if id(hc) in rf_winner_weight and has_rf_ctx:
            has_effect = True
        if has_rp_ctx and _card_is_face(hc):
            has_effect = True

        reps = 1
        if not hc.debuff and hc.seal == "Red":
            reps += 1
        if has_effect and "j_mime" in eff_keys:
            for j_idx in range(n_jokers):
                if active_list[j_idx]:
                    eff_j = eff_list[j_idx]
                    if eff_j is not None and eff_j.key == "j_mime":
                        reps += int(eff_j.ability.get("extra", 1) or 1)

        if hc_keep_prob < 1.0:
            mult_surv = mult
            for _ in range(reps):
                if hc_steel:
                    mult_surv *= 1.5
                if not hc.debuff:
                    for j_idx in range(n_jokers):
                        if not active_list[j_idx]:
                            continue
                        eff_j = eff_list[j_idx]
                        if eff_j is None:
                            continue
                        ab = eff_j.ability
                        if eff_j.key == "j_shoot_the_moon" and not hc.is_stone:
                            if not hc.hidden and hc.rank_id == 12:
                                mult_surv += 13.0
                            elif is_mark_active and hc.hidden:
                                if rng_mode == "max":
                                    mult_surv += 13.0
                                elif rng_mode == "expected":
                                    mult_surv += 13.0 / 3.0
                        elif eff_j.key == "j_baron" and not hc.is_stone:
                            bar_x = float(ab.get("extra", 1.5))
                            if not hc.hidden and hc.rank_id == 13:
                                mult_surv *= bar_x
                            elif is_mark_active and hc.hidden:
                                if rng_mode == "max":
                                    mult_surv *= bar_x
                                elif rng_mode == "expected":
                                    mult_surv *= 1.0 + (bar_x - 1.0) / 3.0
                        elif eff_j.key == "j_raised_fist" and id(hc) in rf_winner_weight:
                            rf_nom, rf_w = rf_winner_weight[id(hc)]
                            mult_surv += 2.0 * rf_nom * (rf_w / hc_keep_prob)
                        elif eff_j.key == "j_reserved_parking" and _card_is_face(hc):
                            ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                            odds = float(ex.get("odds", 2) or 2)
                            dol = float(ex.get("dollars", 1))
                            p = min(1.0, prob_normal / odds)
                            if rng_mode == "max" or (rng_mode == "min" and p >= 1.0):
                                expected_dollars += dol
                                live_money += dol
                            elif rng_mode == "expected":
                                dol_ev = dol * p * hc_keep_prob
                                expected_dollars += dol_ev
                                live_money += dol_ev
            mult = (1.0 - hc_keep_prob) * mult + hc_keep_prob * mult_surv
        else:
            for _ in range(reps):
                if hc_steel:
                    mult *= 1.5
                if not hc.debuff:
                    for j_idx in range(n_jokers):
                        if not active_list[j_idx]:
                            continue
                        eff_j = eff_list[j_idx]
                        if eff_j is None:
                            continue
                        ab = eff_j.ability
                        if eff_j.key == "j_shoot_the_moon" and not hc.is_stone:
                            if not hc.hidden and hc.rank_id == 12:
                                mult += 13.0
                            elif is_mark_active and hc.hidden:
                                if rng_mode == "max":
                                    mult += 13.0
                                elif rng_mode == "expected":
                                    mult += 13.0 / 3.0
                        elif eff_j.key == "j_baron" and not hc.is_stone:
                            bar_x = float(ab.get("extra", 1.5))
                            if not hc.hidden and hc.rank_id == 13:
                                mult *= bar_x
                            elif is_mark_active and hc.hidden:
                                if rng_mode == "max":
                                    mult *= bar_x
                                elif rng_mode == "expected":
                                    mult *= 1.0 + (bar_x - 1.0) / 3.0
                        elif eff_j.key == "j_raised_fist" and id(hc) in rf_winner_weight:
                            rf_nom, rf_w = rf_winner_weight[id(hc)]
                            mult += 2.0 * rf_nom * rf_w
                        elif eff_j.key == "j_reserved_parking" and _card_is_face(hc):
                            ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                            odds = float(ex.get("odds", 2) or 2)
                            dol = float(ex.get("dollars", 1))
                            p = min(1.0, prob_normal / odds)
                            if rng_mode == "max" or (rng_mode == "min" and p >= 1.0):
                                expected_dollars += dol
                                live_money += dol
                            elif rng_mode == "expected":
                                dol_ev = dol * p
                                expected_dollars += dol_ev
                                live_money += dol_ev

    # Stage 5: Jokers + Observatory Consumables left-to-right
    # Count total sell value for Swashbuckler and Joker count for Abstract
    total_sell_cost = sum(j.sell_cost for j in jokers if not j.hidden)
    joker_count = len(jokers)
    stencil_slots = (state.joker_slots - len(jokers)) + sum(
        1 for j in jokers if not j.hidden and j.key == "j_stencil"
    )
    remaining_deck_count = len(state.remaining_deck)
    full_deck_count = len(state.full_deck) if state.full_deck else state.starting_deck_size
    stone_tally = (
        sum(1 for c in state.full_deck if c.enhancement == "m_stone")
        if "j_stone" in eff_keys
        else 0
    )
    steel_tally = (
        sum(1 for c in state.full_deck if c.enhancement == "m_steel")
        if "j_steel_joker" in eff_keys
        else 0
    )
    enhanced_tally = (
        sum(1 for c in state.full_deck if c.enhancement != "none")
        if "j_drivers_license" in eff_keys
        else 0
    )
    baseball_triggers: List[Tuple[JokerCard, JokerCard]] = []
    if "j_baseball" in eff_keys:
        for bj_idx, bj in enumerate(jokers):
            if active_list[bj_idx]:
                beff = eff_list[bj_idx]
                if beff is not None and beff.key == "j_baseball":
                    baseball_triggers.append((bj, beff))

    for j_idx, j in enumerate(jokers):
        # (a) Foil & Holographic edition on joker
        if not j.debuff:
            if j.edition == "foil":
                chips += 50.0
            elif j.edition == "holo":
                mult += 10.0

        # (b) Main joker_main effect
        if active_list[j_idx]:
            eff_j = eff_list[j_idx]
            eff_idx = eff_idx_list[j_idx]
            if eff_j is not None:
                ab = eff_j.ability
                jk = eff_j.key
                add_c = 0.0
                add_m = 0.0
                mul_x = 1.0

                # Early-returning special jokers in calculate_joker
                if jk == "j_loyalty_card":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    if ab.get("loyalty_remaining") is not None:
                        if int(ab.get("loyalty_remaining")) == 0:
                            mul_x = float(ex.get("Xmult", 4))
                    else:
                        every = int(ex.get("every", 5) or 5)
                        at_create = int(ab.get("hands_played_at_create", 0) or 0)
                        rem = (every - 1 - (state.total_hands_played - at_create)) % (every + 1)
                        if rem == every:
                            mul_x = float(ex.get("Xmult", 4))
                elif jk == "j_stencil":
                    if stencil_slots > 1:
                        mul_x = float(stencil_slots)
                elif jk == "j_seeing_double":
                    sd_suits = {"Hearts": 0, "Diamonds": 0, "Spades": 0, "Clubs": 0}
                    for c in scoring_hand:
                        if not c.is_wild:
                            if c.is_suit("Hearts", smeared=smeared) and sd_suits["Hearts"] == 0:
                                sd_suits["Hearts"] += 1
                            elif c.is_suit("Diamonds", smeared=smeared) and sd_suits["Diamonds"] == 0:
                                sd_suits["Diamonds"] += 1
                            elif c.is_suit("Spades", smeared=smeared) and sd_suits["Spades"] == 0:
                                sd_suits["Spades"] += 1
                            elif c.is_suit("Clubs", smeared=smeared) and sd_suits["Clubs"] == 0:
                                sd_suits["Clubs"] += 1
                    for c in scoring_hand:
                        if c.is_wild and not c.debuff:
                            if c.is_suit("Clubs", smeared=smeared) and sd_suits["Clubs"] == 0:
                                sd_suits["Clubs"] += 1
                            elif c.is_suit("Diamonds", smeared=smeared) and sd_suits["Diamonds"] == 0:
                                sd_suits["Diamonds"] += 1
                            elif c.is_suit("Spades", smeared=smeared) and sd_suits["Spades"] == 0:
                                sd_suits["Spades"] += 1
                            elif c.is_suit("Hearts", smeared=smeared) and sd_suits["Hearts"] == 0:
                                sd_suits["Hearts"] += 1
                    if sd_suits["Clubs"] > 0 and (sd_suits["Hearts"] > 0 or sd_suits["Diamonds"] > 0 or sd_suits["Spades"] > 0):
                        mul_x = float(ab.get("extra", 2))
                elif jk == "j_flower_pot":
                    suits_seen = {"Hearts": 0, "Diamonds": 0, "Spades": 0, "Clubs": 0}
                    for c in scoring_hand:
                        if not c.is_wild:
                            for s in _ALL_SUITS:
                                if c.is_suit(s, smeared=smeared, ignore_debuff=True) and suits_seen[s] == 0:
                                    suits_seen[s] += 1
                                    break
                    for c in scoring_hand:
                        if c.is_wild and not c.debuff:
                            for s in _ALL_SUITS:
                                if suits_seen[s] == 0:
                                    suits_seen[s] += 1
                                    break
                    if all(v > 0 for v in suits_seen.values()):
                        mul_x = float(ab.get("extra", 3))
                elif jk == "j_matador":
                    if blind_triggered:
                        mat_dol = float(ab.get("extra", 8))
                        expected_dollars += mat_dol
                        live_money += mat_dol
                elif jk == "j_wee":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    add_c = float(ex.get("chips", 0)) + wee_extra_chips.get(eff_idx, 0.0)
                elif jk == "j_castle":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    add_c = float(ex.get("chips", 0))
                elif jk == "j_blue_joker":
                    add_c = float(ab.get("extra", 2)) * remaining_deck_count
                elif jk == "j_erosion":
                    diff = state.starting_deck_size - full_deck_count
                    if diff > 0:
                        add_m = float(ab.get("extra", 4)) * diff
                elif jk == "j_square":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    add_c = joker_temp_chips.get(eff_idx, float(ex.get("chips", 0)))
                elif jk == "j_runner":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    add_c = joker_temp_chips.get(eff_idx, float(ex.get("chips", 0)))
                elif jk == "j_ice_cream":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    add_c = float(ex.get("chips", 0))
                elif jk == "j_stone":
                    st_cnt = float(stone_tally) if state.full_deck else float(ab.get("stone_tally") or 0)
                    add_c = float(ab.get("extra", 25)) * st_cnt
                elif jk == "j_steel_joker":
                    st_tally = float(steel_tally) if state.full_deck else float(ab.get("steel_tally") or 0)
                    if st_tally > 0:
                        mul_x = 1.0 + float(ab.get("extra", 0.2)) * st_tally
                elif jk == "j_bull":
                    if live_money > 0:
                        add_c = float(ab.get("extra", 2)) * max(0.0, live_money)
                elif jk == "j_drivers_license":
                    dt = enhanced_tally if state.full_deck else int(ab.get("driver_tally") or 0)
                    if dt >= 16:
                        mul_x = float(ab.get("extra", 3))
                elif jk == "j_blackboard":
                    bb_xm = float(ab.get("extra", 3))
                    dna_blocks_bb = any(
                        dc.hidden
                        or not (
                            dc.is_suit("Clubs", smeared=smeared, ignore_debuff=True)
                            or dc.is_suit("Spades", smeared=smeared, ignore_debuff=True)
                        )
                        for dc in dna_copies
                    )
                    if dna_blocks_bb:
                        pass
                    elif is_hook and len(held) > 2:
                        n_red = sum(
                            1
                            for hc in held
                            if hc.hidden
                            or not (
                                hc.is_suit("Clubs", smeared=smeared, ignore_debuff=True)
                                or hc.is_suit("Spades", smeared=smeared, ignore_debuff=True)
                            )
                        )
                        if n_red == 0:
                            mul_x = bb_xm
                        elif n_red <= 2:
                            if rng_mode == "max":
                                mul_x = bb_xm
                            elif rng_mode == "expected":
                                p_bb = float(math.comb(len(held) - n_red, 2 - n_red)) / float(math.comb(len(held), 2))
                                mul_x = (1.0 - p_bb) + p_bb * bb_xm
                    elif all(
                        (not hc.hidden) and (hc.is_suit("Clubs", smeared=smeared, ignore_debuff=True) or hc.is_suit("Spades", smeared=smeared, ignore_debuff=True))
                        for hc in eff_held
                    ):
                        mul_x = bb_xm
                elif jk == "j_swashbuckler":
                    sw_mult = float(ab.get("mult", 0))
                    if sw_mult == 0 and total_sell_cost > eff_j.sell_cost:
                        sw_mult = float(total_sell_cost - eff_j.sell_cost)
                    add_m = sw_mult
                elif jk in ("j_joker", "j_popcorn", "j_flash", "j_red_card", "j_ceremonial"):
                    add_m = float(ab.get("mult", 0))
                elif jk in ("j_trousers", "j_ride_the_bus", "j_green_joker"):
                    add_m = joker_temp_mult.get(eff_idx, float(ab.get("mult", 0)))
                elif jk == "j_fortune_teller":
                    if state.tarots_used > 0:
                        add_m = float(state.tarots_used)
                elif jk == "j_gros_michel":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    add_m = float(ex.get("mult", 15))
                elif jk == "j_cavendish":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    mul_x = float(ex.get("Xmult", 3))
                elif jk == "j_card_sharp":
                    if played_this_round >= 1:
                        # On live board BEFORE play, played_this_round is 0 on first play, >=1 on 2nd+ play of same hand!
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        mul_x = float(ex.get("Xmult", 3))
                elif jk == "j_bootstraps":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    dol = float(ex.get("dollars", 5) or 5)
                    steps = math.floor(live_money / dol)
                    if steps >= 1:
                        add_m = float(ex.get("mult", 2)) * steps
                elif jk == "j_caino":
                    cx = float(ab.get("caino_xmult", 1.0))
                    if cx > 1.0:
                        mul_x = cx
                elif jk == "j_abstract":
                    add_m = float(ab.get("extra", 3)) * joker_count
                elif jk == "j_acrobat":
                    if state.hands_left <= 1:
                        mul_x = float(ab.get("extra", 3))
                elif jk == "j_mystic_summit":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    if state.discards_left == int(ex.get("d_remaining", 0)):
                        add_m = float(ex.get("mult", 15))
                elif jk == "j_misprint":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    mn = float(ex.get("min", 0))
                    mx = float(ex.get("max", 23))
                    if rng_mode == "min":
                        add_m = mn
                    elif rng_mode == "max":
                        add_m = mx
                    else:
                        add_m = 0.5 * (mn + mx)
                elif jk == "j_banner" and state.discards_left > 0:
                    add_c = float(ab.get("extra", 30)) * state.discards_left
                elif jk == "j_stuntman":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    add_c = float(ex.get("chip_mod", 250))
                elif jk == "j_supernova":
                    add_m = float(played_total + 1)
                elif jk == "j_half" and len(played) <= int(
                    (ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}).get("size", 3)
                ):
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    add_m = float(ex.get("mult", 20))
                elif jk == "j_throwback":
                    ex_raw = ab.get("extra", 0.25)
                    ex_v = float(ex_raw or 0.25) if not isinstance(ex_raw, dict) else 0.25
                    xm = max(float(ab.get("x_mult", 1.0)), 1.0 + ex_v * float(state.skips))
                    if xm > 1.0:
                        mul_x = xm
                else:
                    # Generic Balatro fields: x_mult + type, t_mult + type, t_chips + type
                    ab_type = ab.get("type", "")
                    if jk in _HAND_XM_MAP and not ab_type:
                        ab_type = _HAND_XM_MAP[jk][0]
                    if jk in ("j_obelisk", "j_vampire"):
                        xm = joker_temp_xmult.get(eff_idx, float(ab.get("x_mult", 1.0)))
                    elif jk == "j_hologram":
                        xm = float(ab.get("x_mult") or 1.0) + hologram_extra.get(eff_idx, 0.0)
                    elif jk == "j_lucky_cat":
                        xm = float(ab.get("x_mult", 1.0)) + lucky_cat_extra.get(eff_idx, 0.0)
                    elif jk == "j_ramen":
                        raw_rm = ab.get("x_mult")
                        if raw_rm is None:
                            raw_rm = ab.get("Xmult", 2.0)
                        xm = max(1.0, float(raw_rm) - (0.01 * hook_drop if is_hook else 0.0))
                    else:
                        xm = float(ab.get("x_mult") or 1.0)
                        if xm <= 1.0 and jk in _HAND_XM_MAP:
                            ex_xm = ab.get("extra")
                            xm = float(ex_xm) if isinstance(ex_xm, (int, float)) and float(ex_xm) > 1.0 else _HAND_XM_MAP[jk][1]
                    if xm > 1.0 and (ab_type == "" or poker_hands.get(ab_type)):
                        mul_x = xm
                    tm = float(ab.get("t_mult", 0))
                    if tm > 0 and ab_type and poker_hands.get(ab_type):
                        add_m = tm
                    tc = float(ab.get("t_chips", 0))
                    if tc > 0 and ab_type and poker_hands.get(ab_type):
                        add_c = tc

                mult += add_m
                chips += add_c
                mult *= mul_x

        # (c) Joker-on-Joker: Baseball Card (rarity == 2 and not self; debuffed Uncommons still proc in 1.0.1o)
        if not j.hidden and j.rarity == 2:
            for bc_src, bc_eff in baseball_triggers:
                if bc_src is not j:
                    mult *= float(bc_eff.ability.get("extra", 1.5))

        # (d) Polychrome edition on joker
        if not j.debuff and j.edition == "polychrome":
            mult *= 1.5

    # Observatory voucher: Planet cards in consumables matching hand_name give x1.5
    if state.has_voucher("v_observatory"):
        for cons in state.consumables:
            if cons.set == "Planet" and _PLANET_TO_HAND.get(cons.key) == hand_name:
                mult *= 1.5

    # Stage 6: Plasma Deck averaging
    if state.deck == "b_plasma":
        avg = (chips + mult) / 2.0
        chips = avg
        mult = avg

    raw_score = math.floor(chips * mult)
    return ScoreResult(
        hand_name=hand_name,
        min_score=int(raw_score),
        expected_score=float(chips * mult),
        max_score=int(raw_score),
        debuffed_hand=False,
        scoring_cards=scoring_hand,
        expected_dollars=expected_dollars,
        glass_count=glass_count,
        resets_ride_the_bus=resets_rtb,
        resets_obelisk=resets_obelisk,
        before_mult_gain=before_mult_gain,
        before_chips_gain=before_chips_gain,
        before_xmult_gain=before_xmult_gain,
    )


def _score_hand_py(
    state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    active_jokers: List[JokerCard],
) -> ScoreResult:
    """Pure-Python canonical scoring implementation for oracle parity and large (>32 card) fallback."""
    exp = _simulate_once(state, played, held, active_jokers, rng_mode="expected")
    if exp.debuffed_hand:
        return exp
    has_rng_money = (
        any(_joker_active(j) and j.key in ("j_bull", "j_bootstraps") for j in active_jokers)
        and (
            any(_joker_active(j) and j.key in ("j_business", "j_reserved_parking") for j in active_jokers)
            or any(c.is_lucky and not c.debuff for c in exp.scoring_cards)
        )
    )
    is_mark_active = state.effective_blind_active() and (
        state.blind.key == "bl_mark" or state.blind.name == "The Mark"
    )
    has_dna_copy_hidden = (
        state.hands_played == 0
        and len(played) == 1
        and played[0].hidden
        and any(_joker_active(j) and j.key == "j_dna" for j in active_jokers)
    )
    has_hidden_held = any(c.hidden for c in held) or has_dna_copy_hidden
    has_hidden_held_non_debuff = any(c.hidden and not c.debuff for c in held) or (
        has_dna_copy_hidden and not played[0].debuff
    )
    has_mark_or_hidden_rng = (
        (
            is_mark_active
            and any(c.hidden and not c.debuff for c in exp.scoring_cards)
            and any(_joker_active(j) and j.key == "j_triboulet" for j in active_jokers)
        )
        or (
            is_mark_active
            and has_hidden_held_non_debuff
            and any(_joker_active(j) and j.key in ("j_baron", "j_shoot_the_moon") for j in active_jokers)
        )
        or (
            has_hidden_held
            and any(_joker_active(j) and j.key == "j_raised_fist" for j in active_jokers)
        )
    )
    has_rng = (
        any(c.is_lucky and not c.debuff for c in exp.scoring_cards)
        or any(
            _joker_active(j) and j.key in ("j_misprint", "j_bloodstone", "j_space")
            for j in active_jokers
        )
        or has_rng_money
        or has_mark_or_hidden_rng
        or (
            state.effective_blind_active()
            and (state.blind.key == "bl_hook" or state.blind.name == "The Hook")
            and len(held) > 2
            and (
                any((not c.debuff and c.is_steel) for c in held)
                or any(
                    _joker_active(j) and j.key in ("j_shoot_the_moon", "j_baron", "j_raised_fist", "j_blackboard")
                    for j in active_jokers
                )
            )
        )
    )
    if not has_rng:
        exp.expected_score = float(exp.min_score)
        return exp
    mn = _simulate_once(state, played, held, active_jokers, rng_mode="min")
    mx = _simulate_once(state, played, held, active_jokers, rng_mode="max")
    exp.min_score = mn.min_score
    exp.max_score = mx.max_score
    if (
        state.effective_blind_active()
        and (state.blind.key == "bl_hook" or state.blind.name == "The Hook")
        and len(held) > 2
        and any(_joker_active(j) and j.key == "j_raised_fist" for j in active_jokers)
    ):
        mn2 = _simulate_once(state, played, held, active_jokers, rng_mode="min", hook_rf_drop=True)
        mx2 = _simulate_once(state, played, held, active_jokers, rng_mode="max", hook_rf_drop=True)
        exp.min_score = min(exp.min_score, mn2.min_score)
        exp.max_score = max(exp.max_score, mx2.max_score)
    return exp


def score_hand(
    state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    jokers: Optional[List[JokerCard]] = None,
) -> ScoreResult:
    """Compute min, expected, and max score for a candidate play."""
    active_jokers = state.jokers if jokers is None else jokers
    if _fast_score_hand is not None and os.environ.get("BALATRO_AI_USE_FAST_CORE", "1") != "0":
        return _fast_score_hand(state, played, held, active_jokers)
    return _score_hand_py(state, played, held, active_jokers)
