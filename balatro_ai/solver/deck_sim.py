"""Fast Common-Random-Numbers (CRN) real-deck Monte Carlo evaluator for lineup power."""
from __future__ import annotations

import copy
import math
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

from balatro_ai.engine.cards import RANK_BASE_CHIPS, RANK_TO_ID, BlindInfo, GameState, JokerCard, PlayingCard
from balatro_ai.engine.joker_metadata import (
    BLUEPRINT_INCOMPATIBLE_KEYS,
    COPIER_PRIORITY,
    HAND_SIZE_DELTA,
    SCALING_XMULT_CHECK_KEYS,
)
from balatro_ai.engine.scorer import ScoreResult, score_hand


_COPIER_PRIORITY = COPIER_PRIORITY
_HAND_SIZE_DELTA = HAND_SIZE_DELTA
_SCALING_XMULT_CHECK = SCALING_XMULT_CHECK_KEYS


def prepare_sim_jokers(state: GameState, jokers: Sequence[JokerCard]) -> List[JokerCard]:
    """Deep-copy jokers with dynamically resolved Stencil, Swashbuckler, and Loyalty Card state."""
    copies = [copy.copy(j) for j in jokers]
    for j in copies:
        j.ability = dict(j.ability)
    num_stencil = sum(1 for j in copies if not j.hidden and j.key == "j_stencil")
    if num_stencil:
        owned_negs = sum(1 for j in state.jokers if not j.hidden and j.edition == "negative")
        cand_negs = sum(1 for j in copies if not j.hidden and j.edition == "negative")
        eff_slots = max(1, state.joker_slots - owned_negs + cand_negs)
        st_x = max(1, (eff_slots - len(copies)) + num_stencil)
        for j in copies:
            if j.key == "j_stencil":
                j.ability["x_mult"] = float(st_x)
    for j in copies:
        if j.key == "j_swashbuckler":
            j.ability["mult"] = float(sum(o.sell_cost for o in copies if o is not j))
        elif j.key == "j_loyalty_card":
            # Prevent 1-in-6 Loyalty Card from inflating simulated round power
            j.ability["loyalty_remaining"] = 5
            j.ability["hands_played_at_create"] = state.total_hands_played + 3
    return copies


def _effective_xmult(j: JokerCard, state: Optional[GameState] = None) -> float:
    """Return effective current xMult multiplier of a Joker (>= 1.0)."""
    ab = j.ability
    if "x_mult" in ab:
        xm = float(ab.get("x_mult") or 1.0)
    elif "Xmult" in ab:
        xm = float(ab.get("Xmult") or 1.0)
    else:
        xm = 1.0
    ex = ab.get("extra")
    if isinstance(ex, dict):
        xm = max(xm, float(ex.get("Xmult") or ex.get("x_mult") or 1.0))
    elif isinstance(ex, (int, float)) and float(ex) >= 1.5 and j.key in (
        "j_blackboard", "j_card_sharp", "j_acrobat", "j_seeing_double", "j_flower_pot", "j_baseball",
    ):
        xm = max(xm, float(ex))
    if state is not None and state.full_deck:
        if j.key == "j_steel_joker":
            return 1.0 + 0.2 * sum(1 for c in state.full_deck if c.is_steel)
        if j.key == "j_drivers_license":
            enh_cnt = sum(1 for c in state.full_deck if c.enhancement != "none")
            return 3.0 if enh_cnt >= 16 else 1.0
    if j.key in _SCALING_XMULT_CHECK:
        return xm if xm > 0.0 else 1.0
    return max(2.0, xm)


def _fast_joker_order(
    jokers: Sequence[JokerCard],
    xmult_keys: Sequence[str],
    mult_keys: Sequence[str],
    state: Optional[GameState] = None,
    probe_hands: Optional[Sequence[List[PlayingCard]]] = None,
    sim_state: Optional[GameState] = None,
    for_final_hand: Optional[bool] = None,
    allow_sharp_prime: bool = True,
) -> List[JokerCard]:
    """O(N) deterministic joker ordering with simulation-verified copier targeting."""
    if len(jokers) <= 1:
        return list(jokers)

    xmult_set = set(xmult_keys)
    mult_set = set(mult_keys)
    blueprints: List[JokerCard] = []
    brainstorms: List[JokerCard] = []
    chips_or_util: List[JokerCard] = []
    add_mult: List[JokerCard] = []
    mul_x: List[JokerCard] = []

    for j in jokers:
        if j.key == "j_blueprint" and not j.debuff and not j.hidden:
            blueprints.append(j)
        elif j.key == "j_brainstorm" and not j.debuff and not j.hidden:
            brainstorms.append(j)
        elif j.key in ("j_blueprint", "j_brainstorm"):
            chips_or_util.append(j)
        elif j.key in xmult_set or j.edition == "polychrome":
            mul_x.append(j)
        elif j.key in mult_set or j.edition == "holo":
            add_mult.append(j)
        else:
            chips_or_util.append(j)

    ordered = chips_or_util + add_mult + mul_x
    if not ordered:
        return blueprints + brainstorms

    compat = [j for j in ordered if not j.debuff and not j.hidden and j.key not in BLUEPRINT_INCOMPATIBLE_KEYS]
    if not blueprints and not brainstorms:
        return ordered
    if not compat:
        return ordered + blueprints + brainstorms

    has_face_retrig = any(c.key in ("j_hanging_chad", "j_sock_and_buskin") for c in compat)
    eff_sim_st = sim_state if sim_state is not None else state
    is_eye_sim = bool(
        eff_sim_st is not None
        and eff_sim_st.effective_blind_active()
        and (eff_sim_st.blind.key == "bl_eye" or eff_sim_st.blind.name == "The Eye")
    )
    is_needle_sim = bool(
        eff_sim_st is not None
        and eff_sim_st.effective_blind_active()
        and (eff_sim_st.blind.key == "bl_needle" or eff_sim_st.blind.name == "The Needle")
    )

    def _copier_rank(j: JokerCard) -> Tuple[int, float, float]:
        pri = _COPIER_PRIORITY.get(j.key, 40 if j in mul_x else (20 if j in add_mult else 10))
        if j.key == "j_card_sharp":
            sharp_live = (
                not is_eye_sim
                and not is_needle_sim
                and (
                    allow_sharp_prime
                    or (eff_sim_st is not None and any(h.played_this_round >= 1 for h in eff_sim_st.hands.values()))
                )
            )
            if not sharp_live:
                pri = 5
        elif j.key == "j_triboulet":
            pri = 98 if has_face_retrig else 95
        elif j.key in ("j_duo", "j_tribe"):
            pri = 90
        elif j.key == "j_photograph":
            pri = 92 if has_face_retrig else 80
        eff_xm = _effective_xmult(j, state)
        if j.key in _SCALING_XMULT_CHECK and eff_xm < 1.35:
            pri = 1
        return (pri, eff_xm, float(j.ability.get("mult", 0.0)))

    # If probe hands and sim_state are provided, evaluate top candidate copier targets empirically
    if sim_state is not None and probe_hands and len(compat) >= 2:
        ranked_compat = sorted(compat, key=_copier_rank, reverse=True)
        cand_targets: List[JokerCard] = []
        seen_ids: set[int] = set()

        def _push_t(cand_j: Optional[JokerCard]) -> None:
            if cand_j is not None and id(cand_j) not in seen_ids:
                seen_ids.add(id(cand_j))
                cand_targets.append(cand_j)

        def _mult_mag(j_m: JokerCard) -> float:
            ab_m = j_m.ability
            ex_m = ab_m.get("extra") if isinstance(ab_m.get("extra"), dict) else {}
            v_m = float(ab_m.get("mult") or ab_m.get("t_mult") or ex_m.get("mult") or 0.0)
            if j_m.key == "j_abstract":
                v_m += 3.0 * len(jokers)
            elif j_m.key == "j_supernova" and state is not None:
                v_m = max(v_m, float(max((h.played for h in state.hands.values()), default=0) + 1))
            elif j_m.key == "j_fortune_teller" and state is not None:
                v_m = max(v_m, float(state.tarots_used))
            if j_m.edition == "holo":
                v_m += 10.0
            return v_m

        for cj in ranked_compat[:2]:
            _push_t(cj)
        if for_final_hand is not False:
            for aj in compat:
                if aj.key in ("j_acrobat", "j_dusk"):
                    _push_t(aj)
        best_mult = max(
            [j for j in compat if j in add_mult],
            key=lambda j: (_mult_mag(j), 1 if j.key == "j_supernova" else 0),
            default=None,
        )
        _push_t(best_mult)
        best_chip_ret = max(
            [j for j in compat if j in chips_or_util],
            key=lambda j: _COPIER_PRIORITY.get(j.key, 10),
            default=None,
        )
        _push_t(best_chip_ret)

        cand_orders: List[List[JokerCard]] = []
        seen_ord_sigs: set[Tuple[int, ...]] = set()

        def _push_order(ord_list: List[JokerCard]) -> None:
            sig = tuple(id(x) for x in ord_list)
            if sig not in seen_ord_sigs:
                seen_ord_sigs.add(sig)
                cand_orders.append(ord_list)

        mul_x_ids = {id(x) for x in mul_x}
        bp_ids = {id(x) for x in blueprints}

        def _push_with_bs(seq: List[JokerCard]) -> None:
            _push_order(seq + brainstorms)
            if brainstorms and len(seq) >= 2:
                # Also test Brainstorm placed right before mul_x or Blueprint (crucial when copying +Mult without severing Blueprint->xMult!)
                split_pos = next((p for p in range(1, len(seq)) if id(seq[p]) in mul_x_ids or id(seq[p]) in bp_ids), None)
                if split_pos is not None:
                    _push_order(seq[:split_pos] + brainstorms + seq[split_pos:])

        for tgt in cand_targets[:4]:
            base = list(ordered)
            if blueprints and not brainstorms:
                idx = base.index(tgt)
                _push_order(base[:idx] + blueprints + base[idx:])
            elif brainstorms and not blueprints:
                rest = [j for j in base if j is not tgt]
                _push_with_bs([tgt] + rest)
            else:
                rest = [j for j in base if j is not tgt]
                _push_with_bs(blueprints + [tgt] + rest)
                # Chain Blueprint -> Brainstorm -> slot-0 target AFTER +Mult jokers!
                _push_order([tgt] + rest + blueprints + brainstorms)
                idx = base.index(tgt)
                if idx > 0:
                    _push_with_bs(base[:idx] + blueprints + base[idx:])

        if blueprints and brainstorms and len(cand_targets) >= 2:
            for t1 in cand_targets[:3]:
                for t2 in cand_targets[:3]:
                    if t1 is t2:
                        continue
                    rest = [j for j in ordered if j is not t1]
                    idx2 = rest.index(t2)
                    _push_with_bs([t1] + rest[:idx2] + blueprints + rest[idx2:])

        prev_hl = sim_state.hands_left
        prev_played_map = {k: h.played_this_round for k, h in sim_state.hands.items()}
        has_sharp_cand = any(j.key == "j_card_sharp" for j in ordered)
        best_ord = None
        best_probe_sc = -1.0
        for cand_ord in cand_orders:
            if has_sharp_cand and allow_sharp_prime and not is_eye_sim and not is_needle_sim:
                for hi in sim_state.hands.values():
                    hi.played_this_round = 1
            if for_final_hand is True:
                sim_state.hands_left = 1
                tot_last = 0.0
                for phand in probe_hands:
                    b_last, _ = _best_greedy_play(sim_state, phand, cand_ord)
                    tot_last += float(b_last[2].expected_score)
                avg_sc = tot_last / max(1, len(probe_hands))
            else:
                sim_state.hands_left = 2
                tot = 0.0
                for phand in probe_hands:
                    b_any, _ = _best_greedy_play(sim_state, phand, cand_ord)
                    tot += float(b_any[2].expected_score)
                avg_sc = tot / max(1, len(probe_hands))
                if for_final_hand is None and any(j.key in ("j_acrobat", "j_dusk") for j in cand_ord):
                    sim_state.hands_left = 1
                    tot_last = 0.0
                    for phand in probe_hands:
                        b_last, _ = _best_greedy_play(sim_state, phand, cand_ord)
                        tot_last += float(b_last[2].expected_score)
                    avg_sc = 0.65 * avg_sc + 0.35 * (tot_last / max(1, len(probe_hands)))
            if best_ord is None or avg_sc > best_probe_sc:
                best_probe_sc = avg_sc
                best_ord = cand_ord
        sim_state.hands_left = prev_hl
        for k, prev_v in prev_played_map.items():
            sim_state.hands[k].played_this_round = prev_v
        if best_ord is not None:
            return best_ord

    best_target = max(compat, key=_copier_rank, default=None)

    if blueprints and best_target is not None:
        idx = ordered.index(best_target)
        ordered = ordered[:idx] + blueprints + ordered[idx:]

    if brainstorms:
        if blueprints and best_target is not None and not ordered[0].key == "j_blueprint":
            rest = [j for j in ordered if j is not best_target and j not in blueprints]
            ordered = blueprints + [best_target] + rest
        elif best_target is not None:
            ordered.remove(best_target)
            ordered = [best_target] + ordered
        if best_target in add_mult and mul_x:
            mul_x_ids_fb = {id(x) for x in mul_x}
            sp_fb = next((p for p in range(1, len(ordered)) if id(ordered[p]) in mul_x_ids_fb), None)
            if sp_fb is not None:
                ordered = ordered[:sp_fb] + brainstorms + ordered[sp_fb:]
            else:
                ordered = ordered + brainstorms
        else:
            ordered = ordered + brainstorms

    return ordered


def _synth_standard_deck(deck_key: str) -> List[PlayingCard]:
    """Synthesize a canonical 52-card deck when state.full_deck is empty (e.g. minimal unit tests)."""
    cards: List[PlayingCard] = []
    suits = ("Spades", "Spades", "Hearts", "Hearts") if deck_key == "b_checkered" else ("Spades", "Hearts", "Clubs", "Diamonds")
    ranks = (
        ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Ace")
        if deck_key == "b_abandoned"
        else ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
    )
    idx = 0
    for suit in suits:
        for r in ranks:
            idx += 1
            rid = RANK_TO_ID[r]
            cards.append(
                PlayingCard(
                    index=idx,
                    sort_id=idx,
                    rank=r,
                    rank_id=rid,
                    suit=suit,
                    base_chips=RANK_BASE_CHIPS[rid],
                )
            )
    return cards


def _hand_size_for_jokers(state: GameState, jokers: Sequence[JokerCard]) -> int:
    def _hs_mod(jlist: Sequence[JokerCard]) -> int:
        tot = 0
        for j in jlist:
            if j.debuff or j.hidden:
                continue
            if j.key in _HAND_SIZE_DELTA:
                tot += _HAND_SIZE_DELTA[j.key]
            elif j.key == "j_turtle_bean":
                ex = j.ability.get("extra")
                if isinstance(ex, dict):
                    tot += int(ex.get("h_size", 5) or 5)
        return tot

    base_h = state.hand_size - _hs_mod(state.jokers)
    eff = base_h + _hs_mod(jokers)
    return max(4, min(12, eff))


def _card_play_rank(c: PlayingCard, sim_state: GameState, avoid_face: bool) -> float:
    s = float(c.base_chips) + float(c.bonus_chips) * 0.25
    if c.is_glass:
        s += 30.0
    if c.edition == "polychrome":
        s += 24.0
    elif c.edition == "holo":
        s += 12.0
    elif c.edition == "foil":
        s += 8.0
    if c.is_bonus:
        s += 6.0
    elif c.enhancement == "m_mult":
        s += 6.0
    if c.seal == "Red":
        s += 8.0
    if c.seal == "Blue":
        s -= 14.0
    if c.is_steel:
        s -= 20.0
    if c.is_gold:
        s -= 10.0
    if not c.debuff and not c.is_stone:
        if c.rank_id == 13 and any(not j.debuff and not j.hidden and j.key == "j_baron" for j in sim_state.jokers):
            s -= 28.0
        if c.rank_id == 12 and any(not j.debuff and not j.hidden and j.key == "j_shoot_the_moon" for j in sim_state.jokers):
            s -= 18.0
    if avoid_face and c.is_face():
        s -= 50.0
    has_pareid = any(not j.debuff and j.key == "j_pareidolia" for j in sim_state.jokers)
    if c.is_face(pareidolia=has_pareid) and any(
        not j.debuff and j.key in ("j_photograph", "j_triboulet", "j_sock_and_buskin", "j_scary_face", "j_smiley")
        for j in sim_state.jokers
    ):
        s += 16.0
    return s


def _card_filler_cost(c: PlayingCard, sim_state: GameState, ordered_jokers: Sequence[JokerCard]) -> float:
    """Retention cost for throwaway filler (higher = DO NOT dump as Psychic/Square/Eye fodder)."""
    if c.debuff:
        return -100.0
    cost = float(c.base_chips) + float(c.bonus_chips) * 0.25
    if c.is_steel:
        cost += 100.0
    if c.seal == "Blue":
        cost += 90.0
    if c.is_gold:
        cost += 60.0
    if c.is_glass:
        cost += 50.0
    if c.seal == "Red":
        cost += 25.0
    elif c.seal == "Gold":
        cost += 20.0
    if c.edition == "polychrome":
        cost += 40.0
    elif c.edition == "holo":
        cost += 20.0
    elif c.edition == "foil":
        cost += 12.0
    has_pareid = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in ordered_jokers)
    if not c.is_stone:
        if c.rank_id == 13 and any(not j.debuff and not j.hidden and j.key == "j_baron" for j in ordered_jokers):
            cost += 80.0
        if c.rank_id == 12 and any(not j.debuff and not j.hidden and j.key == "j_shoot_the_moon" for j in ordered_jokers):
            cost += 65.0
        if c.is_face(pareidolia=has_pareid) and any(
            not j.debuff and not j.hidden and j.key in ("j_ride_the_bus", "j_photograph", "j_triboulet", "j_sock_and_buskin", "j_reserved_parking")
            for j in ordered_jokers
        ):
            cost += 30.0
    return cost


def _best_greedy_play(
    sim_state: GameState,
    hand_cards: List[PlayingCard],
    ordered_jokers: List[JokerCard],
    repeatable_hands: Optional[set[str]] = None,
    forced_card: Optional[PlayingCard] = None,
) -> Tuple[Tuple[List[PlayingCard], List[PlayingCard], ScoreResult], Tuple[List[PlayingCard], List[PlayingCard], ScoreResult]]:
    """Generate ~8-14 high-value poker plays and return (best_play, best_repeatable_play)."""
    has_ff = any(not j.debuff and j.key == "j_four_fingers" for j in ordered_jokers)
    has_sm = any(not j.debuff and j.key == "j_smeared" for j in ordered_jokers)
    has_rtb = any(not j.debuff and j.key == "j_ride_the_bus" for j in ordered_jokers)
    has_obelisk = any(not j.debuff and not j.hidden and j.key == "j_obelisk" for j in ordered_jokers)
    has_bb = any(not j.debuff and j.key == "j_blackboard" for j in ordered_jokers)
    has_sq = any(not j.debuff and j.key == "j_square" for j in ordered_jokers)
    has_half = any(not j.debuff and j.key == "j_half" for j in ordered_jokers)
    has_splash = any(not j.debuff and j.key == "j_splash" for j in ordered_jokers)
    has_sd = any(not j.debuff and j.key == "j_seeing_double" for j in ordered_jokers)
    has_trib = any(not j.debuff and j.key == "j_triboulet" for j in ordered_jokers)
    is_tooth = sim_state.effective_blind_active() and (sim_state.blind.key == "bl_tooth" or sim_state.blind.name == "The Tooth")
    is_serpent = sim_state.effective_blind_active() and (sim_state.blind.key == "bl_serpent" or sim_state.blind.name == "The Serpent")
    high_var = any(not j.debuff and j.key in ("j_bloodstone", "j_misprint") for j in ordered_jokers)

    candidates: List[List[PlayingCard]] = []
    seen_sets: set[Tuple[int, ...]] = set()
    id_to_pos = {id(c): i for i, c in enumerate(hand_cards)}

    has_photo = any(not j.debuff and j.key == "j_photograph" for j in ordered_jokers)
    has_chad = any(not j.debuff and j.key == "j_hanging_chad" for j in ordered_jokers)
    has_pareidolia = any(not j.debuff and j.key == "j_pareidolia" for j in ordered_jokers)
    is_psychic = (
        sim_state.effective_blind_active()
        and (sim_state.blind.key == "bl_psychic" or sim_state.blind.name == "The Psychic")
        and len(hand_cards) >= 5
    )

    def _left_play_order(cards_in: List[PlayingCard]) -> List[PlayingCard]:
        if len(cards_in) <= 1 or not (has_photo or has_chad or any(c.is_glass or c.edition == "polychrome" for c in cards_in)):
            return cards_in
        if has_photo or has_chad:
            return sorted(
                cards_in,
                key=lambda c: (
                    1 if (has_photo and not c.debuff and c.is_face(pareidolia=has_pareidolia)) else 0,
                    1 if (has_chad and not c.debuff and (c.is_glass or c.edition == "polychrome")) else 0,
                    _card_play_rank(c, sim_state, has_rtb),
                ),
                reverse=True,
            )
        non_x = [c for c in cards_in if not (c.is_glass or c.edition == "polychrome")]
        only_x = [c for c in cards_in if (c.is_glass or c.edition == "polychrome")]
        return (non_x + only_x) if (non_x and only_x) else cards_in

    def add_cand(cards: Sequence[PlayingCard]) -> None:
        if not cards or len(cards) > 5:
            return
        cand_cards = list(cards)
        if forced_card is not None and all(c is not forced_card for c in cand_cards):
            if len(cand_cards) < 5:
                cand_cards.append(forced_card)
            else:
                cand_cards[-1] = forced_card
        if is_psychic and len(cand_cards) < 5:
            c_set = {id(c) for c in cand_cards}
            extras = [c for c in hand_cards if id(c) not in c_set]
            extras.sort(key=lambda c: _card_filler_cost(c, sim_state, ordered_jokers))
            cand_cards.extend(extras[: 5 - len(cand_cards)])
        key = tuple(sorted(id_to_pos[id(c)] for c in cand_cards))
        if key not in seen_sets:
            seen_sets.add(key)
            candidates.append(_left_play_order(cand_cards))

    # 1. Flush candidates
    req_flush = 4 if has_ff else 5
    for suit in ("Spades", "Hearts", "Clubs", "Diamonds"):
        suited = [c for c in hand_cards if c.is_suit(suit, smeared=has_sm, ignore_debuff=True)]
        if len(suited) >= req_flush:
            suited_best = sorted(suited, key=lambda c: _card_play_rank(c, sim_state, has_rtb), reverse=True)
            add_cand(suited_best[:5])
            if has_rtb:
                non_face_s = [c for c in suited_best if not c.is_face(pareidolia=has_pareidolia)]
                if len(non_face_s) >= req_flush:
                    add_cand(non_face_s[:5])

    # 2. Rank groupings (Pair, Two Pair, Trips, Full House, Quads)
    by_rank: Dict[int, List[PlayingCard]] = {}
    for c in hand_cards:
        if not c.is_stone:
            by_rank.setdefault(c.rank_id, []).append(c)

    pair_groups = [
        sorted(g, key=lambda c: _card_play_rank(c, sim_state, False), reverse=True)
        for g in by_rank.values()
        if len(g) >= 2
    ]
    pair_groups.sort(key=lambda g: (len(g), _card_play_rank(g[0], sim_state, has_rtb)), reverse=True)

    def _best_pair_slice(grp: List[PlayingCard]) -> List[PlayingCard]:
        if has_sd and len(grp) >= 2:
            clubs_g = [c for c in grp if not c.debuff and c.is_suit("Clubs", smeared=has_sm)]
            other_g = [
                c for c in grp
                if not c.debuff and (
                    c.is_suit("Hearts", smeared=has_sm)
                    or c.is_suit("Diamonds", smeared=has_sm)
                    or c.is_suit("Spades", smeared=has_sm)
                )
            ]
            for cc in clubs_g:
                for oc in other_g:
                    if oc is not cc:
                        return [cc, oc]
        if has_bb and len(grp) >= 3:
            reds_g = [
                c for c in grp
                if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
            ]
            if reds_g:
                blks_g = [c for c in grp if c not in reds_g]
                return (reds_g + blks_g)[:2]
        return grp[:2]

    def _bb_pair_slice(grp: List[PlayingCard]) -> List[PlayingCard]:
        reds_g = [
            c for c in grp
            if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
        ]
        if reds_g:
            blks_g = [c for c in grp if c not in reds_g]
            return (reds_g + blks_g)[:2]
        return grp[:2]

    for g in pair_groups[:2]:
        add_cand(_best_pair_slice(g))
        if has_bb and has_sd and len(g) >= 3:
            add_cand(_bb_pair_slice(g))
        if len(g) >= 3:
            add_cand(g[:3])
        if len(g) >= 4:
            add_cand(g[:4])

    if has_photo or has_trib:
        face_p = next(
            (
                g for g in pair_groups
                if (g[0].rank_id in (12, 13) if has_trib and not has_photo else g[0].is_face(pareidolia=has_pareidolia))
                and not g[0].debuff
            ),
            None,
        )
        if face_p is not None:
            add_cand(_best_pair_slice(face_p))
    if has_sd and len(pair_groups) >= 3:
        for g_extra in pair_groups[2:]:
            ps_extra = _best_pair_slice(g_extra)
            if any(not c.debuff and c.is_suit("Clubs", smeared=has_sm) for c in ps_extra) and any(
                not c.debuff and (c.is_suit("Hearts", smeared=has_sm) or c.is_suit("Diamonds", smeared=has_sm) or c.is_suit("Spades", smeared=has_sm))
                for c in ps_extra
            ):
                add_cand(ps_extra)
                break

    if has_rtb:
        nf_pair = next((g for g in pair_groups if not g[0].is_face(pareidolia=has_pareidolia)), None)
        if nf_pair is not None:
            add_cand(_best_pair_slice(nf_pair))

    # Blackboard red-kicker dump & Square 4-card pad for top pair / two pair
    red_trash = [
        c for c in sorted(hand_cards, key=lambda c: _card_play_rank(c, sim_state, False))
        if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
        and not c.is_steel and c.seal != "Blue"
    ]
    if len(pair_groups) >= 2:
        tp_4 = _best_pair_slice(pair_groups[0]) + _best_pair_slice(pair_groups[1])
        add_cand(tp_4)
        if has_bb:
            tp_kicker = [c for c in red_trash if c not in tp_4][:1]
            if tp_kicker:
                add_cand(tp_4 + tp_kicker)
            if has_sd and (len(pair_groups[0]) >= 3 or len(pair_groups[1]) >= 3):
                tp_bb4 = _bb_pair_slice(pair_groups[0]) + _bb_pair_slice(pair_groups[1])
                add_cand(tp_bb4)
                tp_bb_k = [c for c in red_trash if c not in tp_bb4][:1]
                if tp_bb_k:
                    add_cand(tp_bb4 + tp_bb_k)
            if len(pair_groups) >= 3:
                def _red_cnt_pg(g: List[PlayingCard]) -> int:
                    return sum(
                        1 for c in g[:2]
                        if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
                    )
                red_pgs = sorted(pair_groups, key=_red_cnt_pg, reverse=True)
                tp_red4 = red_pgs[0][:2] + red_pgs[1][:2]
                add_cand(tp_red4)
                tp_rk = [c for c in red_trash if c not in tp_red4][:1]
                if tp_rk:
                    add_cand(tp_red4 + tp_rk)
        if len(pair_groups[0]) >= 3:
            add_cand(pair_groups[0][:3] + pair_groups[1][:2])
        if has_rtb:
            nf_pairs = [g for g in pair_groups if not g[0].is_face(pareidolia=has_pareidolia)]
            if len(nf_pairs) >= 2:
                add_cand(nf_pairs[0][:2] + nf_pairs[1][:2])

    if pair_groups:
        top_p = _bb_pair_slice(pair_groups[0]) if has_bb else pair_groups[0][:2]
        if has_bb:
            kickers = [c for c in red_trash if c not in top_p][:3]
            if kickers:
                add_cand(top_p + kickers)
                if has_half and len(kickers) > 1:
                    add_cand(top_p + kickers[:1])
            if len(pair_groups) >= 2:
                reddest_pg = max(
                    pair_groups,
                    key=lambda g: (
                        min(
                            2,
                            sum(
                                1 for c in g
                                if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
                            ),
                        ),
                        _card_play_rank(g[0], sim_state, has_rtb),
                    ),
                )
                red_p = _bb_pair_slice(reddest_pg)
                if red_p != top_p:
                    add_cand(red_p)
                    rk_kick = [c for c in red_trash if c not in red_p][:3]
                    if rk_kick:
                        add_cand(red_p + rk_kick)
                        if has_half and len(rk_kick) > 1:
                            add_cand(red_p + rk_kick[:1])
        if has_splash:
            sp_pad = [
                c for c in sorted(hand_cards, key=lambda c: _card_play_rank(c, sim_state, has_rtb), reverse=True)
                if c not in top_p and not c.is_steel and not c.is_gold
            ]
            if sp_pad:
                add_cand(top_p + sp_pad[:3])
                if has_half:
                    add_cand(top_p + sp_pad[:1])
        if has_sq:
            others = [c for c in hand_cards if c not in top_p]
            others.sort(key=lambda c: _card_filler_cost(c, sim_state, ordered_jokers))
            if len(others) >= 2:
                add_cand(top_p + others[:2])
        if (
            (has_photo or has_trib)
            and not has_half
            and not has_bb
            and not has_sq
            and not has_splash
            and not is_tooth
            and not is_serpent
        ):
            # Cycle non-face junk kickers alongside a non-face Pair to dig 5 cards/hand for face pairs without burning Ramen/discards!
            cyc_junk = [
                c for c in sorted(hand_cards, key=lambda x: _card_filler_cost(x, sim_state, ordered_jokers))
                if c not in top_p
                and not c.is_steel
                and not c.is_gold
                and c.seal != "Blue"
                and not (not c.debuff and c.is_face(pareidolia=has_pareidolia))
            ]
            if cyc_junk:
                add_cand(top_p + cyc_junk[:3])

    # 3. Straight check (best single 5-card or 4-card straight)
    req_str = 4 if has_ff else 5
    non_stone = [c for c in hand_cards if not c.is_stone]
    best_by_rid: Dict[int, PlayingCard] = {}
    for c in non_stone:
        cur = best_by_rid.get(c.rank_id)
        if cur is None or _card_play_rank(c, sim_state, has_rtb) > _card_play_rank(cur, sim_state, has_rtb):
            best_by_rid[c.rank_id] = c
    if len(best_by_rid) >= req_str:
        has_sc = any(not j.debuff and j.key == "j_shortcut" for j in ordered_jokers)
        max_gap = 2 if has_sc else 1
        rids_desc = sorted(best_by_rid.keys(), reverse=True)
        # Include Ace as 1 for wheel straights
        rank_pool = list(rids_desc) + ([1] if 14 in best_by_rid else [])
        seq: List[PlayingCard] = []
        last_r = None
        for r in rank_pool:
            card_r = best_by_rid[14 if r == 1 else r]
            if last_r is None or 1 <= (last_r - r) <= max_gap:
                seq.append(card_r)
                last_r = r
                if len(seq) == req_str:
                    add_cand(seq)
                    break
            else:
                seq = [card_r]
                last_r = r

    # 4. High Card candidates
    top_hc = sorted(hand_cards, key=lambda c: _card_play_rank(c, sim_state, has_rtb), reverse=True)
    if top_hc:
        add_cand([top_hc[0]])
    if has_rtb:
        nf_hc = next((c for c in top_hc if not c.is_face(pareidolia=has_pareidolia)), None)
        if nf_hc is not None:
            add_cand([nf_hc])
    if has_bb and top_hc:
        kickers = [c for c in red_trash if c is not top_hc[0]][:4]
        if kickers:
            add_cand([top_hc[0]] + kickers)
            if has_half and len(kickers) > 2:
                add_cand([top_hc[0]] + kickers[:2])
    if has_splash and top_hc:
        sp_hc = [c for c in top_hc if not c.is_steel and not c.is_gold][:5]
        if len(sp_hc) >= 2:
            add_cand(sp_hc)
            if has_half and len(sp_hc) > 3:
                add_cand(sp_hc[:3])
    if has_sq and len(hand_cards) >= 4:
        lows = sorted(hand_cards, key=lambda c: _card_filler_cost(c, sim_state, ordered_jokers))[:4]
        add_cand(lows)

    if not candidates:
        add_cand(hand_cards[:min(5, len(hand_cards))])

    scored: List[Tuple[List[PlayingCard], List[PlayingCard], ScoreResult]] = []
    for played in candidates:
        p_set = {id(c) for c in played}
        held = [c for c in hand_cards if id(c) not in p_set]
        res = score_hand(sim_state, played, held, ordered_jokers)
        scored.append((played, held, res))

    def _val(item: Tuple[List[PlayingCard], List[PlayingCard], ScoreResult]) -> Tuple[int, float]:
        res = item[2]
        if high_var:
            v = 0.60 * float(res.expected_score) + 0.40 * float(res.min_score)
        elif res.min_score < res.expected_score:
            v = 0.70 * float(res.expected_score) + 0.30 * float(res.min_score)
        else:
            v = float(res.expected_score)
        return (0 if res.debuffed_hand else 1, v)

    if has_rtb:
        non_reset = [item for item in scored if not item[2].resets_ride_the_bus]
        if non_reset:
            rtb_mult = sum(
                float(j.ability.get("mult", 0.0) or 0.0)
                for j in ordered_jokers
                if not j.debuff and not j.hidden and j.key == "j_ride_the_bus"
            )
            if rtb_mult >= 5.0:
                scored = non_reset
            else:
                # At 0-4 mult, Ride the Bus has nothing to lose: prefer non-face hands when competitive
                # so it builds stacks, but never sacrifice a strong A1-A2 face Flush/Straight/Pair to die!
                best_nr_v = max(_val(x) for x in non_reset)
                best_all_v = max(_val(x) for x in scored)
                if best_nr_v[0] >= best_all_v[0] and best_nr_v[1] >= best_all_v[1] * 0.72:
                    scored = non_reset

    if has_obelisk:
        non_reset_ob = [item for item in scored if not item[2].resets_obelisk]
        if non_reset_ob:
            ob_x = max(
                (
                    float(j.ability.get("x_mult", 1.0) or 1.0)
                    for j in ordered_jokers
                    if not j.debuff and not j.hidden and j.key == "j_obelisk"
                ),
                default=1.0,
            )
            if ob_x >= 1.4:
                scored = non_reset_ob
            else:
                best_nr_ob = max(_val(x) for x in non_reset_ob)
                best_all_ob = max(_val(x) for x in scored)
                if best_nr_ob[0] >= best_all_ob[0] and best_nr_ob[1] >= best_all_ob[1] * 0.72:
                    scored = non_reset_ob

    best_any = max(scored, key=_val)
    if repeatable_hands:
        rep_pool = [item for item in scored if item[2].hand_name in repeatable_hands]
        best_rep = max(rep_pool, key=_val) if rep_pool else best_any
    else:
        best_rep = best_any
    return best_any, best_rep


_TRAJ_CACHE: Dict[Tuple[Any, ...], Tuple[Tuple[Tuple[float, ...], ...], int, bool]] = {}


def _freeze_ability_sig(ab: Any) -> Any:
    if isinstance(ab, dict):
        return tuple(
            (str(k), _freeze_ability_sig(v))
            for k, v in sorted(ab.items())
            if v is not None
        )
    if isinstance(ab, (list, tuple)):
        return tuple(_freeze_ability_sig(x) for x in ab)
    if isinstance(ab, float):
        return round(ab, 3)
    return ab


_ENH_HASH_ID: Dict[str, int] = {
    "none": 0,
    "m_bonus": 1,
    "m_mult": 2,
    "m_wild": 3,
    "m_glass": 4,
    "m_steel": 5,
    "m_stone": 6,
    "m_gold": 7,
    "m_lucky": 8,
}
_ED_HASH_ID: Dict[Optional[str], int] = {
    None: 0,
    "": 0,
    "foil": 1,
    "holo": 2,
    "polychrome": 3,
    "negative": 4,
}
_SEAL_HASH_ID: Dict[Optional[str], int] = {
    None: 0,
    "": 0,
    "Gold": 1,
    "Red": 2,
    "Blue": 3,
    "Purple": 4,
}


def _build_traj_cache_key(
    state: GameState,
    jokers: Sequence[JokerCard],
    deck: Sequence[PlayingCard],
    primary_hand: str,
    xmult_keys: Sequence[str],
    mult_keys: Sequence[str],
    n_samples: int,
    hand_level_boost: int,
    base_mult_boost: float,
    boss_blind: Optional[BlindInfo],
    money_override: Optional[int],
    hands_override: Optional[int],
    discards_override: Optional[int],
) -> Tuple[Any, ...]:
    if boss_blind is None:
        boss_k = ""
    elif boss_blind.disabled:
        boss_k = f"dis:{boss_blind.key}"
    else:
        boss_k = boss_blind.key
    money_sensitive = boss_k in ("bl_ox", "bl_tooth") or any(
        not j.debuff and not j.hidden and j.key in ("j_bull", "j_bootstraps")
        for j in jokers
    )
    eff_money = int(state.money if money_override is None else money_override) if money_sensitive else 0
    orig_oops_cnt = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_oops")
    owned_negs = sum(1 for j in state.jokers if not j.hidden and j.edition == "negative")
    j_sig = tuple(
        (
            j.key,
            j.edition,
            bool(j.debuff),
            bool(j.hidden),
            bool(j.eternal),
            bool(j.can_sell),
            int(j.rarity),
            int(j.sell_cost),
            _freeze_ability_sig(j.ability),
        )
        for j in jokers
    )
    h_sig = tuple(
        (k, int(h.level), round(float(h.chips), 2), round(float(h.mult), 2), int(h.played), bool(h.visible))
        for k, h in sorted(state.hands.items())
    )
    d_hash = 0
    n_deb = 0
    n_steel = 0
    n_glass = 0
    n_enh = 0
    n_blue = 0
    n_red = 0
    for idx_c, c in enumerate(deck):
        if c.debuff:
            n_deb += 1
        if c.is_steel:
            n_steel += 1
        elif c.is_glass:
            n_glass += 1
        if c.enhancement != "none":
            n_enh += 1
        if c.seal == "Blue":
            n_blue += 1
        elif c.seal == "Red":
            n_red += 1
        suit_ch = ord(c.suit[0]) if c.suit else 0
        enh_id = _ENH_HASH_ID.get(c.enhancement or "none", hash(c.enhancement) & 0xFF)
        ed_id = _ED_HASH_ID.get(c.edition, 0)
        seal_id = _SEAL_HASH_ID.get(c.seal, 0)
        d_hash = (
            d_hash * 1315423911
            + idx_c * 17
            + int(c.rank_id) * 97
            + suit_ch * 13
            + int(c.bonus_chips) * 257
            + enh_id * 389
            + ed_id * 61
            + seal_id * 127
            + (1009 if c.debuff else 0)
            + (2017 if c.played_this_ante else 0)
        ) & 0xFFFFFFFFFFFFFFFF
    t_sig = tuple(sorted((str(k), str(v)) for k, v in (state.targets or {}).items()))
    v_sig = tuple(sorted(state.vouchers))
    obs_sig = tuple(c.key for c in state.consumables) if "v_observatory" in state.vouchers else ()
    mid_round = state.state_name == "SELECTING_HAND" and hands_override is not None
    mid_ptr_sig = (
        tuple((k, int(h.played_this_round)) for k, h in sorted(state.hands.items()) if int(h.played_this_round) > 0)
        if mid_round
        else ()
    )
    mid_only_sig = state.blind.only_hand if (mid_round and state.blind is not None) else None
    return (
        state.deck,
        min(3, int(state.ante)),
        int(state.stake),
        int(state.starting_deck_size),
        int(state.tarots_used),
        int(state.skips),
        round(float(state.probabilities_normal or 1.0), 2),
        orig_oops_cnt,
        owned_negs,
        _hand_size_for_jokers(state, jokers),
        int(state.joker_slots),
        obs_sig,
        v_sig,
        t_sig,
        primary_hand,
        len(xmult_keys),
        len(mult_keys),
        int(n_samples),
        int(hand_level_boost),
        round(float(base_mult_boost), 2),
        boss_k,
        eff_money,
        hands_override,
        discards_override,
        mid_ptr_sig,
        mid_only_sig,
        int(state.base_hands) if state.state_name != "SELECTING_HAND" else 0,
        int(state.base_discards) if state.state_name != "SELECTING_HAND" else 0,
        j_sig,
        h_sig,
        (len(deck), n_deb, n_steel, n_glass, n_enh, n_blue, n_red, d_hash),
    )


def _run_blind_trajectories(
    state: GameState,
    jokers: Sequence[JokerCard],
    primary_hand: str,
    xmult_keys: Sequence[str],
    mult_keys: Sequence[str],
    n_samples: int = 8,
    hand_level_boost: int = 0,
    base_mult_boost: float = 0.0,
    boss_blind: Optional[BlindInfo] = None,
    money_override: Optional[int] = None,
    hands_override: Optional[int] = None,
    discards_override: Optional[int] = None,
) -> Tuple[List[List[float]], int, bool]:
    """Simulate full all-hands CRN blind trajectories, returning (per_sample_hand_scores, hands_avail, is_boss)."""
    if os.environ.get("BALATRO_AI_RL_FAST") == "1" and n_samples > 4:
        n_samples = 4
    elif os.environ.get("BALATRO_AI_FAST_SIM") == "1" and n_samples > 6:
        n_samples = 6
    deck = [c for c in state.full_deck if not c.hidden]
    if len(deck) < 8:
        deck = _synth_standard_deck(state.deck)

    cache_key = _build_traj_cache_key(
        state,
        jokers,
        deck,
        primary_hand,
        xmult_keys,
        mult_keys,
        n_samples,
        hand_level_boost,
        base_mult_boost,
        boss_blind,
        money_override,
        hands_override,
        discards_override,
    )
    cached = _TRAJ_CACHE.get(cache_key)
    if cached is not None:
        c_trajs, c_hands, c_boss = cached
        return [list(t) for t in c_trajs], c_hands, c_boss

    h_size = _hand_size_for_jokers(state, jokers)
    sim_jokers = prepare_sim_jokers(state, jokers)
    has_chicot = any(not j.debuff and not j.hidden and j.key == "j_chicot" for j in sim_jokers)
    has_smeared_sim = any(not j.debuff and not j.hidden and j.key == "j_smeared" for j in sim_jokers)
    has_pareidolia_sim = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in sim_jokers)
    active_boss = boss_blind if (boss_blind is not None and not boss_blind.disabled and not has_chicot) else None

    manacle_already_applied = (
        state.state_name == "SELECTING_HAND"
        and state.effective_blind_active()
        and (state.blind.key == "bl_manacle" or state.blind.name == "The Manacle")
    )
    if active_boss is not None:
        if active_boss.key == "bl_manacle" and not manacle_already_applied:
            h_size = max(3, h_size - 1)
        if active_boss.key == "bl_final_leaf":
            luch = next((j for j in sim_jokers if not j.hidden and not j.eternal and j.key == "j_luchador"), None)
            if luch is not None:
                sim_jokers = [j for j in sim_jokers if j is not luch]
                active_boss = None
            else:
                sellable = [j for j in sim_jokers if not j.hidden and not j.eternal and j.can_sell]
                xm_set_leaf = set(xmult_keys)
                non_xm_sellable = [j for j in sellable if j.key not in xm_set_leaf and j.edition != "polychrome"]
                if not sellable or len(sim_jokers) <= 1:
                    deck = [copy.copy(c) for c in deck]
                    for c in deck:
                        c.debuff = True
                elif non_xm_sellable:
                    weak_j = min(
                        non_xm_sellable,
                        key=lambda x: (1 if x.edition in ("polychrome", "holo", "foil") else 0, x.rarity, x.sell_cost),
                    )
                    sim_jokers = [j for j in sim_jokers if j is not weak_j]
                    active_boss = None
                else:
                    # Only sellable jokers are xMult/Polychrome: keep them if no card-dependent xMult needs un-debuffed cards
                    needs_clean_cards = any(
                        j.key in ("j_photograph", "j_triboulet", "j_bloodstone", "j_ancient", "j_idol", "j_baron")
                        for j in sim_jokers if not j.hidden and not j.debuff
                    )
                    if needs_clean_cards:
                        weak_j = min(sellable, key=lambda x: x.rarity + (2 if x.edition == "polychrome" else 0))
                        sim_jokers = [j for j in sim_jokers if j is not weak_j]
                        active_boss = None
                    else:
                        deck = [copy.copy(c) for c in deck]
                        for c in deck:
                            c.debuff = True
        if active_boss is not None:
            if active_boss.key == "bl_plant" and has_pareidolia_sim:
                par_sell = next(
                    (j for j in sim_jokers if not j.hidden and not j.eternal and j.can_sell and j.key == "j_pareidolia"),
                    None,
                )
                if par_sell is not None:
                    sim_jokers = [j for j in sim_jokers if j is not par_sell]
                    has_pareidolia_sim = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in sim_jokers)
            deb_suit_map = {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}
            deb_suit = deb_suit_map.get(active_boss.key)
            deb_face = (active_boss.key == "bl_plant")
            deb_pillar_exact = (active_boss.key == "bl_pillar") and any(c.played_this_ante for c in deck)
            deb_pillar_fb = (active_boss.key == "bl_pillar") and not deb_pillar_exact and not any(c.debuff for c in deck)
            if deb_suit or deb_face or deb_pillar_exact or deb_pillar_fb:
                deck = [copy.copy(c) for c in deck]
                for d_i, c in enumerate(deck):
                    if deb_suit and c.is_suit(deb_suit, smeared=has_smeared_sim, ignore_debuff=True, flush_calc=False):
                        c.debuff = True
                    elif deb_face and c.is_face(pareidolia=has_pareidolia_sim, ignore_debuff=True):
                        c.debuff = True
                    elif deb_pillar_exact and c.played_this_ante:
                        c.debuff = True
                    elif deb_pillar_fb and (d_i % 4 == 0):
                        c.debuff = True

    non_active_round = (
        state.state_name in ("SHOP", "BLIND_SELECT", "ROUND_EVAL")
        or "PACK" in state.state_name
        or "BOOSTER" in state.state_name
    )
    has_burglar = any(not j.debuff and not j.hidden and j.key == "j_burglar" for j in sim_jokers)
    if non_active_round and int(getattr(state, "base_discards", 0) or 0) > 0:
        if has_burglar:
            discards_sim = 0
        else:
            orig_drunk = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_drunkard")
            orig_andy = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_merry_andy")
            sim_drunk = sum(1 for j in sim_jokers if not j.debuff and not j.hidden and j.key == "j_drunkard")
            sim_andy = sum(1 for j in sim_jokers if not j.debuff and not j.hidden and j.key == "j_merry_andy")
            discards_sim = max(0, int(state.base_discards) + (sim_drunk - orig_drunk) + 3 * (sim_andy - orig_andy))
    else:
        discards_sim = 0 if has_burglar else (2 if state.stake >= 5 else 3)
        if not has_burglar:
            if state.deck == "b_red":
                discards_sim += 1
            if state.has_voucher("v_wasteful"):
                discards_sim += 1
            if state.has_voucher("v_recyclomancy"):
                discards_sim += 1
            if state.has_voucher("v_petroglyph"):
                discards_sim = max(0, discards_sim - 1)
            discards_sim += sum(1 for j in sim_jokers if not j.debuff and not j.hidden and j.key == "j_drunkard")
            discards_sim += 3 * sum(1 for j in sim_jokers if not j.debuff and not j.hidden and j.key == "j_merry_andy")
    if active_boss is not None and active_boss.key == "bl_water":
        discards_sim = 0
    if discards_override is not None:
        discards_sim = max(0, int(discards_override))

    start_money = int(state.money if money_override is None else money_override)
    orig_oops_mult = 2 ** sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_oops")
    cand_oops_mult = 2 ** sum(1 for j in sim_jokers if not j.debuff and not j.hidden and j.key == "j_oops")
    base_prob_norm = float(state.probabilities_normal or 1.0) / max(1, orig_oops_mult)
    sim_state = copy.copy(state)
    sim_state.money = start_money
    sim_state.probabilities_normal = base_prob_norm * cand_oops_mult
    sim_state.jokers = sim_jokers
    if active_boss is not None:
        sim_state.blind = copy.copy(active_boss)
        sim_state.blind.boss = True
        sim_state.blind.disabled = False
    else:
        sim_state.blind = copy.copy(state.blind)
        sim_state.blind.boss = False
        sim_state.blind.disabled = True
    sim_state.discards_left = discards_sim
    rem_count = max(0, len(deck) - h_size - (3 if discards_sim > 0 else 0))
    sim_state.remaining_deck = deck[:rem_count]
    sim_state.hands = {k: copy.copy(v) for k, v in state.hands.items()}
    if hand_level_boost > 0 and primary_hand in sim_state.hands:
        hi = sim_state.hands[primary_hand]
        hi.level += hand_level_boost
        hi.chips += hi.l_chips * hand_level_boost
        hi.mult += hi.l_mult * hand_level_boost
    if base_mult_boost > 0:
        if primary_hand in sim_state.hands:
            sim_state.hands[primary_hand].mult += base_mult_boost
        if primary_hand != "Pair" and "Pair" in sim_state.hands:
            sim_state.hands["Pair"].mult += base_mult_boost * 0.5

    raw_anc_target = str((state.targets or {}).get("ancient_suit") or "")
    ancient_rotating = raw_anc_target == "__ROTATING__"
    if ancient_rotating:
        sim_state.targets = {**(state.targets or {}), "ancient_suit": "Spades"}

    probe_hands: Optional[List[List[PlayingCard]]] = None
    if any(not j.debuff and not j.hidden and j.key in ("j_blueprint", "j_brainstorm") for j in sim_jokers):
        rng_probe = random.Random(100003 + (1 if state.deck == "b_checkered" else 0))
        p_sz = min(len(deck), h_size)
        probe_hands = [rng_probe.sample(deck, p_sz) for _ in range(3)]

    if non_active_round and int(getattr(state, "base_hands", 0) or 0) > 0:
        orig_troub = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_troubadour")
        sim_troub = sum(1 for j in sim_jokers if not j.debuff and not j.hidden and j.key == "j_troubadour")
        hands_avail = max(1, int(state.base_hands) - (sim_troub - orig_troub))
    else:
        hands_avail = 4
        if state.deck == "b_blue":
            hands_avail += 1
        elif state.deck == "b_black":
            hands_avail = max(1, hands_avail - 1)
        if state.has_voucher("v_grabber"):
            hands_avail += 1
        if state.has_voucher("v_nacho_tong"):
            hands_avail += 1
        if state.has_voucher("v_hieroglyph"):
            hands_avail = max(1, hands_avail - 1)
        n_troub = sum(1 for j in sim_jokers if not j.debuff and not j.hidden and j.key == "j_troubadour")
        if n_troub:
            hands_avail = max(1, hands_avail - n_troub)
    if active_boss is not None and active_boss.key == "bl_needle":
        hands_avail = 1
    if has_burglar:
        n_active_copiers = sum(
            1 for j in sim_jokers
            if not j.debuff and not j.hidden and j.key in ("j_blueprint", "j_brainstorm")
        )
        hands_avail += 3 * (1 + n_active_copiers)
    if hands_override is not None:
        hands_avail = max(1, int(hands_override))

    boss_k = active_boss.key if active_boss is not None else ""
    has_sharp_sim = any(not j.debuff and not j.hidden and j.key == "j_card_sharp" for j in sim_jokers)
    sharp_allowed_after_h1 = has_sharp_sim and boss_k not in ("bl_eye", "bl_needle") and hands_avail >= 2
    if hands_avail == 1:
        ordered_jokers = _fast_joker_order(
            sim_jokers, xmult_keys, mult_keys, state=sim_state, probe_hands=probe_hands, sim_state=sim_state,
            for_final_hand=True, allow_sharp_prime=False,
        )
        followup_jokers = ordered_jokers
        final_hand_jokers = ordered_jokers
    else:
        ordered_jokers = _fast_joker_order(
            sim_jokers, xmult_keys, mult_keys, state=sim_state, probe_hands=probe_hands, sim_state=sim_state,
            for_final_hand=False, allow_sharp_prime=False,
        )
        followup_jokers = (
            _fast_joker_order(
                sim_jokers, xmult_keys, mult_keys, state=sim_state, probe_hands=probe_hands, sim_state=sim_state,
                for_final_hand=False, allow_sharp_prime=True,
            )
            if (probe_hands and sharp_allowed_after_h1)
            else ordered_jokers
        )
        if probe_hands and (any(not j.debuff and not j.hidden and j.key in ("j_acrobat", "j_dusk") for j in sim_jokers) or sharp_allowed_after_h1):
            final_hand_jokers = _fast_joker_order(
                sim_jokers, xmult_keys, mult_keys, state=sim_state, probe_hands=probe_hands, sim_state=sim_state,
                for_final_hand=True, allow_sharp_prime=sharp_allowed_after_h1,
            )
        else:
            final_hand_jokers = followup_jokers
    sim_state.jokers = ordered_jokers

    has_card_sharp = any((not j.debuff and not j.hidden and j.key == "j_card_sharp") for j in ordered_jokers)
    has_rtb_sim = any((not j.debuff and not j.hidden and j.key == "j_ride_the_bus") for j in ordered_jokers)
    has_smeared = any((not j.debuff and not j.hidden and j.key == "j_smeared") for j in ordered_jokers)
    has_ff = any((not j.debuff and not j.hidden and j.key == "j_four_fingers") for j in ordered_jokers)
    has_bb = any((not j.debuff and not j.hidden and j.key == "j_blackboard") for j in ordered_jokers)
    has_order = any((not j.debuff and not j.hidden and j.key == "j_order") for j in ordered_jokers)
    has_tribe = any((not j.debuff and not j.hidden and j.key == "j_tribe") for j in ordered_jokers)
    has_half_sim = any((not j.debuff and not j.hidden and j.key == "j_half") for j in ordered_jokers)
    has_sq_sim = any((not j.debuff and not j.hidden and j.key == "j_square") for j in ordered_jokers)
    penalizes_disc = any(
        (
            not j.debuff
            and not j.hidden
            and (
                j.key == "j_green_joker"
                or (j.key == "j_ramen" and float(j.ability.get("x_mult", 2.0) or 2.0) <= 1.15)
            )
        )
        for j in ordered_jokers
    )
    face_dep_mark = any(
        (not j.debuff and not j.hidden and j.key in ("j_photograph", "j_sock_and_buskin", "j_scary_face", "j_smiley", "j_triboulet", "j_baron", "j_shoot_the_moon"))
        for j in ordered_jokers
    )
    high_var = any((not j.debuff and not j.hidden and j.key in ("j_bloodstone", "j_misprint")) for j in ordered_jokers)

    def _res_val(res_obj: ScoreResult) -> float:
        if res_obj.debuffed_hand:
            return 0.0
        if high_var:
            return 0.60 * float(res_obj.expected_score) + 0.40 * float(res_obj.min_score)
        if res_obj.min_score < res_obj.expected_score:
            return 0.70 * float(res_obj.expected_score) + 0.30 * float(res_obj.min_score)
        return float(res_obj.expected_score)

    repeatable_hands: set[str] = {"High Card", "Pair"}
    if state.deck == "b_checkered" or has_smeared or primary_hand == "Flush":
        repeatable_hands.add("Flush")
    has_per_card_multi_sim = (not has_half_sim) and any(
        not j.debuff and not j.hidden and j.key in (
            "j_smiley", "j_scary_face", "j_fibonacci", "j_walkie_talkie",
            "j_even_steven", "j_odd_todd", "j_hack", "j_sock_and_buskin", "j_triboulet",
        )
        for j in ordered_jokers
    )
    tp_played_sim = int(state.hands["Two Pair"].played) if "Two Pair" in state.hands else 0
    if (
        any(not j.debuff and not j.hidden and j.key == "j_trousers" for j in ordered_jokers)
        or primary_hand == "Two Pair"
        or has_per_card_multi_sim
        or (not has_half_sim and tp_played_sim >= 12)
    ):
        repeatable_hands.add("Two Pair")
    if any(not j.debuff and not j.hidden and j.key in ("j_shortcut", "j_four_fingers") for j in ordered_jokers) or primary_hand == "Straight":
        repeatable_hands.add("Straight")

    boss_k = active_boss.key if active_boss is not None else ""
    seq_hands = min(hands_avail, 10)
    ox_hand: Optional[str] = None
    if boss_k == "bl_ox" and state.hands:
        ox_hand = (state.targets or {}).get("most_played_poker_hand") or max(
            state.hands.items(), key=lambda kv: kv[1].played
        )[0]

    ante1_flush_opening = False
    pair_lv_a1 = sim_state.hands["Pair"].level if "Pair" in sim_state.hands else 1
    if (
        state.ante <= 2
        and pair_lv_a1 <= 2
        and primary_hand not in ("Straight", "Two Pair", "Three of a Kind", "Four of a Kind", "Full House")
        and base_mult_boost <= 0.0
    ):
        probe_pair = [
            PlayingCard(index=901, sort_id=901, rank="8", rank_id=8, suit="Spades", base_chips=8),
            PlayingCard(index=902, sort_id=902, rank="8", rank_id=8, suit="Diamonds", base_chips=8),
        ]
        probe_held = [
            PlayingCard(index=903, sort_id=903, rank="King", rank_id=13, suit="Clubs", base_chips=10),
            PlayingCard(index=904, sort_id=904, rank="5", rank_id=5, suit="Hearts", base_chips=5),
        ]
        prev_hl_a1 = sim_state.hands_left
        sim_state.hands_left = 2
        pair_probe_res = score_hand(sim_state, probe_pair, probe_held, ordered_jokers)
        sim_state.hands_left = prev_hl_a1
        ante1_flush_opening = float(pair_probe_res.expected_score) < (145.0 if state.ante == 1 else 165.0)

    has_ancient = any(not j.debuff and not j.hidden and j.key == "j_ancient" for j in ordered_jokers)
    if has_ancient and ancient_rotating:
        n_samples = max(n_samples, 4)
    ancient_suit = ("Spades" if ancient_rotating else str((state.targets or {}).get("ancient_suit") or "Spades")) if has_ancient else ""
    base_suit_joker_pref: Dict[str, float] = {
        "Hearts": 0.45 if any(not j.debuff and not j.hidden and j.key in ("j_lusty_joker", "j_bloodstone") for j in ordered_jokers) else 0.0,
        "Diamonds": 0.45 if any(not j.debuff and not j.hidden and j.key in ("j_greedy_joker", "j_rough_gem") for j in ordered_jokers) else 0.0,
        "Spades": 0.45 if any(not j.debuff and not j.hidden and j.key in ("j_wrathful_joker", "j_arrowhead") for j in ordered_jokers) else 0.0,
        "Clubs": 0.45 if any(not j.debuff and not j.hidden and j.key in ("j_gluttenous_joker", "j_gluttonous_joker", "j_onyx_agate") for j in ordered_jokers) else 0.0,
    }
    pair_lv_sim = sim_state.hands["Pair"].level if "Pair" in sim_state.hands else 1
    fl_lv_sim = sim_state.hands["Flush"].level if "Flush" in sim_state.hands else 1
    naked_ante1_deck = ante1_flush_opening
    base_flush_build = (
        primary_hand == "Flush"
        or state.deck == "b_checkered"
        or (has_tribe and primary_hand == "Flush")
        or naked_ante1_deck
    )
    wants_face_pair = (
        any(not j.debuff and not j.hidden and j.key in ("j_photograph", "j_triboulet") for j in ordered_jokers)
        and not has_rtb_sim
        and boss_k != "bl_plant"
    )
    has_trib_sim = any(not j.debuff and not j.hidden and j.key == "j_triboulet" for j in ordered_jokers)
    has_photo_sim = any(not j.debuff and not j.hidden and j.key == "j_photograph" for j in ordered_jokers)
    has_photo_retrig_sim = has_photo_sim and any(
        not j.debuff and not j.hidden and j.key in ("j_hanging_chad", "j_sock_and_buskin", "j_blueprint", "j_brainstorm")
        for j in ordered_jokers
    )
    has_fib_sim = any(not j.debuff and not j.hidden and j.key == "j_fibonacci" for j in ordered_jokers)
    has_wee_sim = any(not j.debuff and not j.hidden and j.key == "j_wee" for j in ordered_jokers)
    has_hack_sim = any(not j.debuff and not j.hidden and j.key == "j_hack" for j in ordered_jokers)
    has_sch_sim = any(not j.debuff and not j.hidden and j.key == "j_scholar" for j in ordered_jokers)
    wants_rank_syn_pair = has_fib_sim or has_wee_sim or has_hack_sim

    def _is_syn_rank_card(c_obj: PlayingCard) -> bool:
        if c_obj.is_stone or c_obj.debuff:
            return False
        rid = c_obj.rank_id
        return (
            (has_wee_sim and rid == 2)
            or (has_hack_sim and rid in (2, 3, 4, 5))
            or (has_fib_sim and rid in (2, 3, 5, 8, 14))
            or (has_sch_sim and rid == 14)
        )
    straight_build = (primary_hand == "Straight" or (has_order and primary_hand == "Straight"))
    has_burnt_sim = any(not j.debuff and not j.hidden and j.key == "j_burnt" for j in ordered_jokers)
    has_htr_sim = any(not j.debuff and not j.hidden and j.key == "j_hit_the_road" for j in ordered_jokers)
    needs_hand_restore = (
        boss_k == "bl_arm"
        or has_burnt_sim
        or any(not j.debuff and not j.hidden and j.key in ("j_supernova", "j_obelisk") for j in ordered_jokers)
    )
    saved_hand_levels = (
        {k: (h.level, h.chips, h.mult, h.played) for k, h in sim_state.hands.items()}
        if needs_hand_restore
        else None
    )
    saved_joker_ab = [
        (
            j.ability.get("mult"),
            j.ability.get("x_mult"),
            dict(j.ability["extra"]) if isinstance(j.ability.get("extra"), dict) else j.ability.get("extra"),
        )
        for j in ordered_jokers
    ]
    saved_joker_debuff = [bool(j.debuff) for j in ordered_jokers]

    deck_salt = 0xD1B54A32D192ED03 ^ (0x9E3779B97F4A7C15 if state.deck == "b_checkered" else 0)
    dup_seen: Dict[Tuple[int, int], int] = {}
    card_base_hashes: List[int] = []
    for c_d in deck:
        s_ch = ord(c_d.suit[0]) if c_d.suit else 0
        # Key CRN draw order strictly on physical (rank_id, suit, copy_index) so BOTH
        # in-place card enhancements (Chariot/Justice/Aura) AND deck additions/deletions preserve CRN!
        ck = (int(c_d.rank_id), s_ch)
        dup_i = dup_seen.get(ck, 0)
        dup_seen[ck] = dup_i + 1
        h_c = (ck[0] | (ck[1] << 6) | (dup_i << 16)) ^ deck_salt
        h_c = ((h_c ^ (h_c >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        card_base_hashes.append(h_c)

    trajectories: List[List[float]] = []
    mid_round_eval = state.state_name == "SELECTING_HAND" and hands_override is not None
    init_played_this_round = {k: int(h.played_this_round) for k, h in state.hands.items()} if mid_round_eval else {}
    init_only_hand = state.blind.only_hand if (mid_round_eval and state.blind is not None) else None

    heart_reorder_cache: Dict[Tuple[int, int], List[JokerCard]] = {}
    if boss_k == "bl_final_heart" and probe_hands:
        seen_base_ord: set[int] = set()
        for base_ord_i, base_ord in enumerate((ordered_jokers, followup_jokers, final_hand_jokers)):
            if id(base_ord) in seen_base_ord:
                continue
            seen_base_ord.add(id(base_ord))
            copied_ids: set[int] = set()
            for j_pos, j_c in enumerate(base_ord):
                if j_c.debuff or j_c.hidden:
                    continue
                if j_c.key == "j_brainstorm" and base_ord:
                    copied_ids.add(id(base_ord[0]))
                elif j_c.key == "j_blueprint" and j_pos + 1 < len(base_ord):
                    copied_ids.add(id(base_ord[j_pos + 1]))
            for v_j in base_ord:
                if id(v_j) not in copied_ids or v_j.debuff or v_j.hidden:
                    continue
                v_j.debuff = True
                heart_reorder_cache[(base_ord_i, id(v_j))] = _fast_joker_order(
                    base_ord,
                    xmult_keys,
                    mult_keys,
                    state=sim_state,
                    probe_hands=probe_hands,
                    sim_state=sim_state,
                    for_final_hand=(base_ord_i == 2),
                    allow_sharp_prime=(base_ord_i > 0 and sharp_allowed_after_h1),
                )
                v_j.debuff = False

    for sample_idx in range(n_samples):
        sim_state.money = start_money
        if has_ancient:
            sample_anc_suit = ("Spades", "Hearts", "Clubs", "Diamonds")[sample_idx % 4] if ancient_rotating else ancient_suit
            if ancient_rotating:
                sim_state.targets = {**(state.targets or {}), "ancient_suit": sample_anc_suit}
            suit_joker_pref = dict(base_suit_joker_pref)
            deb_suit_anc = {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}.get(boss_k, "")
            if sample_anc_suit in suit_joker_pref and sample_anc_suit != deb_suit_anc:
                suit_joker_pref[sample_anc_suit] += 3.5
            anc_viable_s = (
                pair_lv_sim <= fl_lv_sim + 2
                and not (has_card_sharp and state.deck != "b_checkered" and not has_smeared and not has_ff and fl_lv_sim <= pair_lv_sim + 2)
                and sum(1 for c in deck if c.is_suit(sample_anc_suit, smeared=has_smeared, ignore_debuff=False)) >= 7
            )
            flush_build = base_flush_build or anc_viable_s
        else:
            suit_joker_pref = base_suit_joker_pref
            flush_build = base_flush_build
        for j_i, j_obj in enumerate(ordered_jokers):
            j_obj.debuff = saved_joker_debuff[j_i]
            m_prev, xm_prev, ex_prev = saved_joker_ab[j_i]
            if m_prev is not None:
                j_obj.ability["mult"] = m_prev
            else:
                j_obj.ability.pop("mult", None)
            if xm_prev is not None:
                j_obj.ability["x_mult"] = xm_prev
            else:
                j_obj.ability.pop("x_mult", None)
            if ex_prev is not None:
                j_obj.ability["extra"] = dict(ex_prev) if isinstance(ex_prev, dict) else ex_prev
            else:
                j_obj.ability.pop("extra", None)
        sample_salt = ((sample_idx + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        keyed_cards: List[Tuple[int, int]] = []
        for idx_dk, bh in enumerate(card_base_hashes):
            z = (bh ^ sample_salt) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            keyed_cards.append((z ^ (z >> 31), idx_dk))
        keyed_cards.sort()
        draw_pile = [deck[idx_dk] for _, idx_dk in keyed_cards]
        hand_cards = list(draw_pile[:h_size])
        draw_idx = len(hand_cards)
        disc_left = discards_sim
        for hk_sim, hi in sim_state.hands.items():
            hi.played_this_round = init_played_this_round.get(hk_sim, 0) if mid_round_eval else 0
        if active_boss is not None:
            sim_state.blind.only_hand = init_only_hand if mid_round_eval else None

        house_spent_disc = False
        if boss_k == "bl_house" and disc_left > 0 and draw_idx < len(draw_pile):
            flip_n = min(len(hand_cards), 5, len(draw_pile) - draw_idx)
            if flip_n > 0:
                rem_facedown = max(0, len(hand_cards) - flip_n)
                hand_cards = hand_cards[flip_n:] + draw_pile[draw_idx : draw_idx + flip_n]
                draw_idx += flip_n
                disc_left -= 1
                house_spent_disc = True
                if (
                    rem_facedown > 0
                    and disc_left > 0
                    and draw_idx < len(draw_pile)
                    and (primary_hand not in ("High Card", "Pair") or sample_idx % 2 == 1)
                ):
                    flip_n2 = min(rem_facedown, 5, len(draw_pile) - draw_idx)
                    if flip_n2 > 0:
                        hand_cards = hand_cards[flip_n2:] + draw_pile[draw_idx : draw_idx + flip_n2]
                        draw_idx += flip_n2
                        disc_left -= 1

        acorn_jokers = ordered_jokers
        if boss_k == "bl_final_acorn" and len(ordered_jokers) >= 2:
            rng_ac = random.Random(200003 + sample_idx)
            by_sig_ac: Dict[Tuple[Any, ...], List[JokerCard]] = {}
            for aj in ordered_jokers:
                sig_a = (aj.edition, int(aj.sell_cost), bool(aj.eternal), bool(aj.perishable), bool(aj.rental))
                by_sig_ac.setdefault(sig_a, []).append(aj)
            for grp_a in by_sig_ac.values():
                if len(grp_a) > 1:
                    rng_ac.shuffle(grp_a)
            sig_cur_ac: Dict[Tuple[Any, ...], int] = {}
            acorn_jokers = []
            for aj in ordered_jokers:
                sig_a = (aj.edition, int(aj.sell_cost), bool(aj.eternal), bool(aj.perishable), bool(aj.rental))
                pos_a = sig_cur_ac.get(sig_a, 0)
                acorn_jokers.append(by_sig_ac[sig_a][pos_a])
                sig_cur_ac[sig_a] = pos_a + 1

        bell_rng = random.Random(300007 + sample_idx) if boss_k == "bl_final_bell" else None
        heart_rng = random.Random(400009 + sample_idx) if boss_k == "bl_final_heart" else None
        hook_rng = random.Random(500009 + sample_idx) if boss_k == "bl_hook" else None
        prev_heart_victim: Optional[JokerCard] = None
        bell_forced: Optional[PlayingCard] = (
            hand_cards[bell_rng.randrange(len(hand_cards))]
            if (bell_rng is not None and hand_cards)
            else None
        )

        hand_scores: List[float] = []
        disc_used_sim = int(state.discards_used) if mid_round_eval else 0

        for h_idx in range(seq_hands):
            eff_hl = max(1, hands_avail - h_idx)
            sim_state.hands_left = eff_hl

            has_hard_disc_scaler = any(
                not j.debuff
                and not j.hidden
                and (
                    j.key == "j_green_joker"
                    or (j.key == "j_ramen" and float(j.ability.get("x_mult", 2.0) or 2.0) <= 1.15)
                )
                for j in ordered_jokers
            )
            has_banner_sim = any(not j.debuff and not j.hidden and j.key == "j_banner" for j in ordered_jokers)
            multi_card_build = primary_hand in ("Two Pair", "Full House", "Three of a Kind", "Four of a Kind")
            max_disc_this_hand = (
                max(1, disc_left)
                if (
                    h_idx == 0
                    and (
                        hands_avail == 1
                        or naked_ante1_deck
                        or ((flush_build or straight_build or has_bb) and not has_hard_disc_scaler)
                        or (has_ancient and flush_build)
                    )
                )
                else (
                    min(2, disc_left)
                    if (
                        (has_bb and h_idx <= 1)
                        or (multi_card_build and not has_hard_disc_scaler and h_idx == 0)
                    )
                    else 1
                )
            )
            for _d_step in range(max_disc_this_hand):
                if disc_left <= 0 or draw_idx >= len(draw_pile) or not hand_cards:
                    break
                drop_cards: List[PlayingCard] = []
                if flush_build:
                    req_f = 4 if has_ff else 5
                    rem_pile_now = draw_pile[draw_idx:]

                    has_final_x3_f = hands_avail == 1 and any(
                        not j.debuff and not j.hidden and j.key in ("j_acrobat", "j_dusk") for j in ordered_jokers
                    )

                    def _flush_suit_key(s: str) -> Tuple[int, float, int]:
                        in_h = sum(1 for c in hand_cards if c.is_suit(s, smeared=has_smeared, ignore_debuff=False))
                        in_rem = sum(1 for c in rem_pile_now if c.is_suit(s, smeared=has_smeared, ignore_debuff=False))
                        reachable = 1 if (in_h + in_rem >= req_f) else 0
                        if in_h <= 0 or (in_h + in_rem < req_f + 3):
                            pref_b = 0.0
                        elif has_ancient and s == sample_anc_suit:
                            base_p = base_suit_joker_pref.get(s, 0.0)
                            if in_h == 1 and (fl_lv_sim >= 6 or hands_avail == 1):
                                anc_b = 1.45
                            elif in_h <= 2 and ((has_final_x3_f and fl_lv_sim >= 4) or fl_lv_sim >= 6):
                                anc_b = 1.70
                            elif in_h == 1:
                                anc_b = 2.15
                            else:
                                anc_b = 3.5
                            pref_b = base_p + anc_b
                        else:
                            pref_b = suit_joker_pref.get(s, 0.0)
                        return (
                            reachable,
                            float(in_h) + pref_b + 0.04 * float(in_rem),
                            sum(1 for c in hand_cards if c.is_suit(s, smeared=has_smeared, ignore_debuff=True)),
                        )

                    best_s = max(("Spades", "Hearts", "Clubs", "Diamonds"), key=_flush_suit_key)
                    suited_cnt = sum(1 for c in hand_cards if c.is_suit(best_s, smeared=has_smeared, ignore_debuff=False))
                    if suited_cnt < req_f or (
                        bell_forced is not None
                        and not has_ff
                        and not bell_forced.is_suit(best_s, smeared=has_smeared, ignore_debuff=False)
                        and not (penalizes_disc and eff_hl >= 2)
                    ):
                        drop_cards = [c for c in hand_cards if not c.is_suit(best_s, smeared=has_smeared, ignore_debuff=False)][:5]
                elif has_bb:
                    r_cnt_bb0: Dict[int, int] = {}
                    r_red_bb0: Dict[int, int] = {}
                    for cbb0 in hand_cards:
                        if not cbb0.is_stone and not cbb0.debuff:
                            r_cnt_bb0[cbb0.rank_id] = r_cnt_bb0.get(cbb0.rank_id, 0) + 1
                            if not (cbb0.is_suit("Clubs", smeared=has_smeared, ignore_debuff=True) or cbb0.is_suit("Spades", smeared=has_smeared, ignore_debuff=True)):
                                r_red_bb0[cbb0.rank_id] = r_red_bb0.get(cbb0.rank_id, 0) + 1
                    pair_rks_bb0 = sorted(
                        [rk for rk, cnt in r_cnt_bb0.items() if cnt >= 2],
                        key=lambda rk: (min(2, r_red_bb0.get(rk, 0)), rk),
                        reverse=True,
                    )
                    keep_pair_rks_bb0 = set(pair_rks_bb0[: (2 if primary_hand == "Two Pair" else 1)])
                    unpaired_red_c = [
                        c for c in hand_cards
                        if not (c.is_suit("Clubs", smeared=has_smeared, ignore_debuff=True) or c.is_suit("Spades", smeared=has_smeared, ignore_debuff=True))
                        and c.rank_id not in keep_pair_rks_bb0
                    ]
                    free_kicker_cap = (
                        1 if (primary_hand == "Two Pair" and len(keep_pair_rks_bb0) >= 2)
                        else (3 if (primary_hand in ("Pair", "Two Pair") and len(keep_pair_rks_bb0) >= 1) else 4)
                    )
                    if has_half_sim:
                        free_kicker_cap = min(free_kicker_cap, 1 if len(keep_pair_rks_bb0) >= 1 else 2)
                    # When building Two Pair / Full House and lacking 2 pairs, discard unpaired red cards PLUS low black trash (never black Aces/faces when Blackboard needs black cards!).
                    need_2p_dig_bb = primary_hand in ("Two Pair", "Full House") and len(keep_pair_rks_bb0) < 2
                    if need_2p_dig_bb and not (has_banner_sim and eff_hl >= 2) and not (penalizes_disc and eff_hl >= 2):
                        reds_sorted_bb = sorted(unpaired_red_c, key=lambda c: (1 if c.is_steel or c.seal == "Blue" else 0, c.base_chips))
                        red_ids_bb = {id(c) for c in reds_sorted_bb}
                        blk_junk_bb = sorted(
                            [
                                c for c in hand_cards
                                if id(c) not in red_ids_bb
                                and c.rank_id not in keep_pair_rks_bb0
                                and not c.is_steel and c.seal != "Blue" and not c.is_gold
                                and c.rank_id <= 10
                            ],
                            key=lambda c: c.base_chips,
                        )
                        drop_cards = (reds_sorted_bb + blk_junk_bb)[:5]
                    elif len(unpaired_red_c) > free_kicker_cap:
                        drop_cards = sorted(unpaired_red_c, key=lambda c: (1 if c.is_steel or c.seal == "Blue" else 0, c.base_chips))[:5]
                    elif not keep_pair_rks_bb0 and primary_hand in ("Pair", "Two Pair") and len(unpaired_red_c) >= 2:
                        drop_cards = sorted(unpaired_red_c, key=lambda c: (1 if c.is_steel or c.seal == "Blue" else 0, c.base_chips))[:5]
                if not drop_cards and not flush_build:
                    has_stm_d = any(not j.debuff and not j.hidden and j.key == "j_shoot_the_moon" for j in ordered_jokers)
                    has_bar_d = any(not j.debuff and not j.hidden and j.key == "j_baron" for j in ordered_jokers)

                    def _is_prot_d(cd: PlayingCard) -> bool:
                        return (
                            cd.is_steel
                            or cd.seal == "Blue"
                            or cd.is_gold
                            or (has_stm_d and not cd.debuff and not cd.is_stone and cd.rank_id == 12)
                            or (has_bar_d and not cd.debuff and not cd.is_stone and cd.rank_id == 13)
                        )

                    if straight_build:
                        r_set = sorted({c.rank_id for c in hand_cards if not c.is_stone})
                        req_st_w = 4 if has_ff else 5
                        max_gap_st = 2 if any(not j.debuff and not j.hidden and j.key == "j_shortcut" for j in ordered_jokers) else 1
                        has_str = len(r_set) >= req_st_w and any(
                            r_set[i + req_st_w - 1] - r_set[i] <= (req_st_w - 1) * max_gap_st
                            for i in range(len(r_set) - req_st_w + 1)
                        )
                        bell_blocks_str = (
                            has_str
                            and bell_forced is not None
                            and not has_ff
                            and (
                                bell_forced.is_stone
                                or not any(
                                    r_set[i + req_st_w - 1] - r_set[i] <= (req_st_w - 1) * max_gap_st
                                    and r_set[i] <= bell_forced.rank_id <= r_set[i + req_st_w - 1]
                                    for i in range(len(r_set) - req_st_w + 1)
                                )
                            )
                        )
                        if (not has_str or bell_blocks_str) and not (penalizes_disc and eff_hl >= 2):
                            best_win_keep: set[int] = set()
                            best_win_score: Tuple[int, int, int] = (-1, -1, -1)
                            for low_st in range(2, 11):
                                wins_st = [{low_st, low_st + 1, low_st + 2, low_st + 3, low_st + 4}]
                                if low_st == 2:
                                    wins_st.append({14, 2, 3, 4, 5})
                                for w_st in wins_st:
                                    used_rk_st: set[int] = set()
                                    keep_st: set[int] = set()
                                    live_st = 0
                                    chip_st = 0
                                    for c_st in sorted(hand_cards, key=lambda x: (1 if x.debuff else 0, -x.base_chips)):
                                        if not c_st.is_stone and c_st.rank_id in w_st and c_st.rank_id not in used_rk_st:
                                            used_rk_st.add(c_st.rank_id)
                                            keep_st.add(id(c_st))
                                            if not c_st.debuff:
                                                live_st += 1
                                            chip_st += c_st.base_chips
                                    sc_st = (len(keep_st), live_st, chip_st)
                                    if sc_st > best_win_score:
                                        best_win_score = sc_st
                                        best_win_keep = keep_st
                            if best_win_score[0] >= 3:
                                drop_cands_st = [
                                    c for c in sorted(hand_cards, key=lambda c: (1 if _is_prot_d(c) else 0, c.base_chips))
                                    if id(c) not in best_win_keep and not _is_prot_d(c)
                                ]
                                drop_cards = drop_cands_st[:5]
                            if not drop_cards:
                                weak = sorted(
                                    hand_cards,
                                    key=lambda c: (
                                        1 if _is_prot_d(c) else 0,
                                        0 if (has_bb and not (c.is_suit("Clubs", smeared=has_smeared, ignore_debuff=True) or c.is_suit("Spades", smeared=has_smeared, ignore_debuff=True))) else 1,
                                        c.base_chips,
                                    ),
                                )
                                drop_cards = weak[:5]
                    else:
                        ranks_seen = [c.rank_id for c in hand_cards if not c.is_stone]
                        has_pair_in_hand = (len(set(ranks_seen)) < len(ranks_seen))
                        rc_multi: Dict[int, int] = {}
                        for cm in hand_cards:
                            if not cm.is_stone and not cm.debuff:
                                rc_multi[cm.rank_id] = rc_multi.get(cm.rank_id, 0) + 1
                        face_r_cnt: Dict[int, int] = {}
                        if wants_face_pair:
                            for cf in hand_cards:
                                if not cf.is_stone and not cf.debuff:
                                    is_tgt_f = (cf.rank_id in (12, 13)) if (has_trib_sim and not has_photo_sim) else cf.is_face(pareidolia=has_pareidolia_sim)
                                    if is_tgt_f:
                                        face_r_cnt[cf.rank_id] = face_r_cnt.get(cf.rank_id, 0) + 1
                        has_face_pair = any(cnt >= 2 for cnt in face_r_cnt.values())
                        syn_r_cnt: Dict[int, int] = {}
                        if wants_rank_syn_pair:
                            for cs in hand_cards:
                                if _is_syn_rank_card(cs):
                                    syn_r_cnt[cs.rank_id] = syn_r_cnt.get(cs.rank_id, 0) + 1
                        has_syn_pair = any(cnt >= 2 for cnt in syn_r_cnt.values())
                        has_green_sim = any(not j.debuff and not j.hidden and j.key == "j_green_joker" for j in ordered_jokers)
                        photo_disc_ok = (
                            not (penalizes_disc and eff_hl >= 2)
                            or ((has_photo_retrig_sim or has_trib_sim) and not has_green_sim)
                        )
                        need_trips_plus = primary_hand in ("Three of a Kind", "Four of a Kind") and max(rc_multi.values(), default=0) < (3 if primary_hand == "Three of a Kind" else 4)
                        need_two_pair_fh = (
                            primary_hand in ("Two Pair", "Full House")
                            and (
                                sum(1 for cnt in rc_multi.values() if cnt >= 2) < 2
                                or (primary_hand == "Full House" and max(rc_multi.values(), default=0) < 3)
                                or (
                                    primary_hand == "Full House"
                                    and bell_forced is not None
                                    and (bell_forced.is_stone or rc_multi.get(bell_forced.rank_id, 0) < 2)
                                )
                            )
                        )
                        if wants_face_pair and not has_face_pair and disc_left >= (1 if has_trib_sim else 2) and photo_disc_ok:
                            non_face_drop = [
                                c for c in sorted(hand_cards, key=lambda x: (1 if _is_prot_d(x) else 0, x.base_chips))
                                if not (
                                    not c.debuff
                                    and ((c.rank_id in (12, 13)) if (has_trib_sim and not has_photo_sim) else c.is_face(pareidolia=has_pareidolia_sim))
                                )
                                and not _is_prot_d(c)
                            ]
                            if non_face_drop:
                                drop_cards = non_face_drop[:5]
                        elif wants_rank_syn_pair and not has_syn_pair and disc_left >= 2 and not (penalizes_disc and eff_hl >= 2):
                            non_syn_drop = [
                                c for c in sorted(hand_cards, key=lambda x: (1 if _is_prot_d(x) else 0, x.base_chips))
                                if not _is_syn_rank_card(c) and not _is_prot_d(c)
                            ]
                            if non_syn_drop:
                                drop_cards = non_syn_drop[:5]
                        elif (need_trips_plus or need_two_pair_fh) and not (penalizes_disc and eff_hl >= 2):
                            keep_rks_m = {rk for rk, cnt in rc_multi.items() if cnt >= 2}
                            if need_trips_plus and len(keep_rks_m) >= 2:
                                top_rk_m = max(keep_rks_m, key=lambda rk: (rc_multi[rk], rk))
                                keep_rks_m = {top_rk_m}
                            junk_m = [
                                c for c in sorted(
                                    hand_cards,
                                    key=lambda x: (
                                        0 if (has_bb and not (x.is_suit("Clubs", smeared=has_smeared, ignore_debuff=True) or x.is_suit("Spades", smeared=has_smeared, ignore_debuff=True))) else 1,
                                        1 if _is_syn_rank_card(x) else 0,
                                        x.base_chips,
                                    ),
                                )
                                if (c.is_stone or c.debuff or c.rank_id not in keep_rks_m)
                                and not _is_prot_d(c)
                            ]
                            if junk_m:
                                drop_cards = junk_m[:5]
                        elif has_htr_sim and not (penalizes_disc and eff_hl >= 2):
                            jacks_htr = [
                                c for c in hand_cards
                                if not c.debuff and not c.is_stone and c.rank_id == 11 and not _is_prot_d(c)
                            ]
                            if jacks_htr:
                                drop_cards = jacks_htr[:5]
                        if not drop_cards and not has_pair_in_hand and not (penalizes_disc and eff_hl >= 2):
                            weak = sorted(
                                hand_cards,
                                key=lambda c: (
                                    1 if _is_prot_d(c) else 0,
                                    1 if (wants_face_pair and not c.debuff and c.is_face(pareidolia=has_pareidolia_sim)) else 0,
                                    1 if _is_syn_rank_card(c) else 0,
                                    0 if (has_bb and not (c.is_suit("Clubs", smeared=has_smeared, ignore_debuff=True) or c.is_suit("Spades", smeared=has_smeared, ignore_debuff=True))) else 1,
                                    c.base_chips,
                                ),
                            )
                            drop_cards = weak[:5]
                        elif not drop_cards and has_bb:
                            # Flush Hearts/Diamonds to activate Blackboard 3x (even with Banner/Green Joker/Ramen: -30c/-1m << +200% Blackboard!).
                            r_cnt_bb: Dict[int, int] = {}
                            r_red_bb: Dict[int, int] = {}
                            for cbb in hand_cards:
                                if not cbb.is_stone and not cbb.debuff:
                                    r_cnt_bb[cbb.rank_id] = r_cnt_bb.get(cbb.rank_id, 0) + 1
                                    if not (cbb.is_suit("Clubs", smeared=has_smeared, ignore_debuff=True) or cbb.is_suit("Spades", smeared=has_smeared, ignore_debuff=True)):
                                        r_red_bb[cbb.rank_id] = r_red_bb.get(cbb.rank_id, 0) + 1
                            pair_ranks_bb = sorted(
                                [rk for rk, cnt in r_cnt_bb.items() if cnt >= 2],
                                key=lambda rk: (min(2, r_red_bb.get(rk, 0)), rk),
                                reverse=True,
                            )
                            keep_pair_rks_bb = set(pair_ranks_bb[: (2 if primary_hand == "Two Pair" else 1)])
                            red_bb = [
                                c for c in sorted(hand_cards, key=lambda x: (1 if x.rank_id in keep_pair_rks_bb else 0, x.base_chips))
                                if not (c.is_suit("Clubs", smeared=has_smeared, ignore_debuff=True) or c.is_suit("Spades", smeared=has_smeared, ignore_debuff=True))
                                and c.rank_id not in keep_pair_rks_bb
                                and not _is_prot_d(c)
                            ]
                            has_mystic_bb = any(not j.debuff and not j.hidden and j.key == "j_mystic_summit" for j in ordered_jokers)
                            if boss_k == "bl_tooth" or has_mystic_bb or not (has_banner_sim or penalizes_disc):
                                bb_kicker_cap = 1 if (primary_hand == "Two Pair" and len(keep_pair_rks_bb) >= 2) else 0
                            elif primary_hand == "Two Pair" and len(keep_pair_rks_bb) >= 2:
                                bb_kicker_cap = 1
                            elif primary_hand in ("Pair", "Two Pair") and len(keep_pair_rks_bb) >= 1:
                                bb_kicker_cap = 1 if has_half_sim else (2 if has_sq_sim else 3)
                            elif primary_hand == "High Card":
                                bb_kicker_cap = 2 if has_half_sim else (3 if has_sq_sim else 4)
                            else:
                                bb_kicker_cap = 0
                            if len(red_bb) > bb_kicker_cap:
                                drop_cards = red_bb[:5]
                        elif not drop_cards and hands_avail == 1 and (
                            not penalizes_disc
                            or (len(ranks_seen) - len(set(ranks_seen)) <= 1 and not has_face_pair and pair_lv_sim <= 5)
                        ):
                            r_cnt_1h: Dict[int, int] = {}
                            for c1 in hand_cards:
                                if not c1.is_stone and not c1.debuff:
                                    r_cnt_1h[c1.rank_id] = r_cnt_1h.get(c1.rank_id, 0) + 1
                            non_p_trash = [
                                c1 for c1 in sorted(hand_cards, key=lambda x: (1 if _is_syn_rank_card(x) else 0, x.base_chips))
                                if r_cnt_1h.get(c1.rank_id, 0) < 2
                                and not _is_prot_d(c1)
                            ]
                            if non_p_trash:
                                drop_cards = non_p_trash[:5]
                        elif not drop_cards and has_burnt_sim and disc_used_sim == 0 and not (penalizes_disc and eff_hl >= 2):
                            if primary_hand == "High Card":
                                non_p_b = [c for c in sorted(hand_cards, key=lambda x: x.base_chips) if not _is_prot_d(c)]
                                if non_p_b:
                                    drop_cards = [non_p_b[0]]
                            else:
                                for rk_b, cnt_b in rc_multi.items():
                                    if cnt_b >= 2:
                                        pair_b = [c for c in hand_cards if not c.is_stone and c.rank_id == rk_b and not _is_prot_d(c)][:2]
                                        if len(pair_b) == 2:
                                            drop_cards = pair_b
                                            break
                        if (
                            not drop_cards
                            and eff_hl == 1
                            and disc_left > 0
                            and not penalizes_disc
                            and not has_banner_sim
                            and any(not j.debuff and not j.hidden and j.key == "j_mystic_summit" for j in ordered_jokers)
                        ):
                            ms_any, _ = _best_greedy_play(
                                sim_state, hand_cards, ordered_jokers, repeatable_hands, forced_card=bell_forced
                            )
                            ms_keep_ids = {id(c) for c in ms_any[0]}
                            ms_burn = [
                                c for c in sorted(hand_cards, key=lambda x: x.base_chips)
                                if id(c) not in ms_keep_ids and not _is_prot_d(c)
                            ]
                            if ms_burn:
                                drop_cards = [ms_burn[0]]

                if not drop_cards:
                    break
                if boss_k == "bl_serpent" and len(drop_cards) > 1:
                    drop_cards = drop_cards[:1]
                if bell_forced is not None and all(c is not bell_forced for c in drop_cards):
                    if len(drop_cards) < 5:
                        drop_cards = list(drop_cards) + [bell_forced]
                    else:
                        drop_cards = list(drop_cards[:-1]) + [bell_forced]
                if has_burnt_sim and disc_used_sim == 0:
                    from balatro_ai.engine.poker import evaluate_poker_hand as _eval_ph_sim
                    b_name_sim, _, _ = _eval_ph_sim(drop_cards, has_ff, any(j.key == "j_shortcut" and not j.debuff for j in ordered_jokers), has_smeared, any(j.key == "j_splash" and not j.debuff for j in ordered_jokers))
                    if b_name_sim in sim_state.hands:
                        hi_b_sim = sim_state.hands[b_name_sim]
                        hi_b_sim.level += 1
                        hi_b_sim.chips += hi_b_sim.l_chips
                        hi_b_sim.mult += hi_b_sim.l_mult
                drop_ids = {id(c) for c in drop_cards}
                hand_cards = [c for c in hand_cards if id(c) not in drop_ids]
                draw_n = min(3 if boss_k == "bl_serpent" else len(drop_cards), len(draw_pile) - draw_idx)
                if draw_n > 0:
                    hand_cards.extend(draw_pile[draw_idx : draw_idx + draw_n])
                    draw_idx += draw_n
                if bell_rng is not None and hand_cards and (bell_forced is None or all(c is not bell_forced for c in hand_cards)):
                    bell_forced = hand_cards[bell_rng.randrange(len(hand_cards))]
                disc_left -= 1
                disc_used_sim += 1
                for j_d in ordered_jokers:
                    if j_d.debuff or j_d.hidden:
                        continue
                    if j_d.key == "j_green_joker":
                        j_d.ability["mult"] = max(0.0, float(j_d.ability.get("mult", 0.0)) - 1.0)
                    elif j_d.key == "j_ramen":
                        j_d.ability["x_mult"] = max(1.0, float(j_d.ability.get("x_mult", 2.0)) - 0.01 * len(drop_cards))
                    elif j_d.key == "j_hit_the_road":
                        n_jk_d = sum(1 for cd in drop_cards if not cd.debuff and not cd.is_stone and cd.rank_id == 11)
                        if n_jk_d > 0:
                            htr_step = float(j_d.ability.get("extra", 0.5) if not isinstance(j_d.ability.get("extra"), dict) else 0.5)
                            j_d.ability["x_mult"] = float(j_d.ability.get("x_mult", 1.0) or 1.0) + htr_step * n_jk_d

            sim_state.discards_left = disc_left
            sim_state.remaining_deck = draw_pile[draw_idx:]
            if not hand_cards:
                break

            if eff_hl == 1:
                cur_hand_order = final_hand_jokers
                cur_ord_idx_h = 2
            elif h_idx == 0:
                cur_hand_order = ordered_jokers
                cur_ord_idx_h = 0
            else:
                cur_hand_order = followup_jokers
                cur_ord_idx_h = 1
            acorn_blind_hands = 2 if (
                len(ordered_jokers) >= 4
                and (
                    any(j.key in ("j_blueprint", "j_brainstorm") for j in ordered_jokers)
                    or sum(1 for j in ordered_jokers if j.key in xmult_keys) >= 2
                )
            ) else 1
            active_jokers_this_hand = (
                (acorn_jokers if h_idx < acorn_blind_hands else cur_hand_order)
                if boss_k == "bl_final_acorn"
                else cur_hand_order
            )
            sim_state.jokers = active_jokers_this_hand

            heart_victim: Optional[JokerCard] = None
            eval_jokers_this_hand = active_jokers_this_hand
            if boss_k == "bl_final_heart" and heart_rng is not None:
                live_js = [j for j in active_jokers_this_hand if not j.debuff and not j.hidden]
                if live_js:
                    pool_h = [j for j in live_js if j is not prev_heart_victim] if len(live_js) > 1 else live_js
                    heart_victim = pool_h[heart_rng.randrange(len(pool_h))]
                    prev_heart_victim = heart_victim
                    heart_victim.debuff = True
                    if heart_reorder_cache:
                        reord_h = heart_reorder_cache.get((cur_ord_idx_h, id(heart_victim)))
                        if reord_h is None and cur_ord_idx_h == 1:
                            reord_h = heart_reorder_cache.get((0, id(heart_victim)))
                        if reord_h is not None:
                            eval_jokers_this_hand = reord_h
                            sim_state.jokers = eval_jokers_this_hand

            best_any, best_rep = _best_greedy_play(
                sim_state, hand_cards, eval_jokers_this_hand, repeatable_hands, forced_card=bell_forced
            )
            if heart_victim is not None:
                heart_victim.debuff = False
                sim_state.jokers = active_jokers_this_hand
            if boss_k == "bl_mouth" and h_idx == 0 and hands_avail > 1 and not best_rep[2].debuffed_hand:
                chosen_play = best_rep
            elif (
                has_card_sharp
                and h_idx == 0
                and hands_avail > 1
                and boss_k != "bl_eye"
                and not best_rep[2].debuffed_hand
                and best_rep[2].hand_name in ("Pair", "Flush", "Two Pair", "High Card")
                and not (naked_ante1_deck and not best_any[2].debuffed_hand and _res_val(best_any[2]) >= max(180.0, _res_val(best_rep[2]) * 2.2))
            ):
                chosen_play = best_rep
            else:
                chosen_play = best_any

            played_cards, _, chosen_res = chosen_play
            if chosen_res.debuffed_hand and boss_k == "bl_eye" and len(hand_cards) >= 3:
                played_cards = sorted(hand_cards, key=lambda c: _card_filler_cost(c, sim_state, eval_jokers_this_hand))[:min(5, len(hand_cards))]
            elif (
                primary_hand == "Flush"
                and not naked_ante1_deck
                and disc_left == 0
                and eff_hl >= 2
                and (
                    chosen_res.hand_name in ("High Card", "Pair")
                    or (
                        fl_lv_sim >= 5
                        and chosen_res.hand_name in ("Two Pair", "Three of a Kind")
                        and not any(not j.debuff and j.key == "j_trousers" for j in ordered_jokers)
                        and _res_val(chosen_res) < float(sim_state.hands["Flush"].chips * sim_state.hands["Flush"].mult) * 3.5
                    )
                )
                and not has_half_sim
                and boss_k not in ("bl_tooth", "bl_mouth", "bl_eye")
                and bell_forced is None
            ):
                req_f_cyc = 4 if has_ff else 5
                rem_pile_cyc = draw_pile[draw_idx:]
                def _cyc_suit_key(s: str) -> Tuple[int, float]:
                    ih_c = sum(1 for c in hand_cards if c.is_suit(s, smeared=has_smeared, ignore_debuff=False))
                    ir_c = sum(1 for c in rem_pile_cyc if c.is_suit(s, smeared=has_smeared, ignore_debuff=False))
                    reach_c = 1 if (ih_c + ir_c >= req_f_cyc) else 0
                    if ih_c <= 0 or (ih_c + ir_c < req_f_cyc + 3):
                        pb_c = 0.0
                    elif has_ancient and s == sample_anc_suit:
                        pb_c = base_suit_joker_pref.get(s, 0.0) + (
                            1.45 if (ih_c == 1 and fl_lv_sim >= 6) else (1.70 if (ih_c == 2 and fl_lv_sim >= 6) else (2.15 if ih_c == 1 else 3.5))
                        )
                    else:
                        pb_c = suit_joker_pref.get(s, 0.0)
                    return (reach_c, float(ih_c) + pb_c + 0.04 * float(ir_c))

                best_s_keep = max(("Spades", "Hearts", "Clubs", "Diamonds"), key=_cyc_suit_key)
                in_h_keep = sum(1 for c in hand_cards if c.is_suit(best_s_keep, smeared=has_smeared, ignore_debuff=False))
                in_rem_keep = sum(1 for c in rem_pile_cyc if c.is_suit(best_s_keep, smeared=has_smeared, ignore_debuff=False))
                min_cyc_keep = 4 if eff_hl <= 2 else 3
                if in_h_keep >= min_cyc_keep and (in_h_keep + in_rem_keep) >= req_f_cyc + 1:
                    off_suit_dump = [
                        c for c in hand_cards
                        if not c.is_suit(best_s_keep, smeared=has_smeared, ignore_debuff=False)
                        and not c.is_steel
                        and c.seal != "Blue"
                    ]
                    if len(off_suit_dump) >= 2:
                        max_dump_n = 4 if has_sq_sim else 5
                        dump_play = off_suit_dump[:min(max_dump_n, len(off_suit_dump))]
                        dump_ids = {id(c) for c in dump_play}
                        dump_held = [c for c in hand_cards if id(c) not in dump_ids]
                        dump_res = score_hand(sim_state, dump_play, dump_held, active_jokers_this_hand)
                        if not dump_res.debuffed_hand and not (has_rtb_sim and dump_res.resets_ride_the_bus):
                            played_cards = dump_play
                            chosen_res = dump_res
            elif naked_ante1_deck and disc_left == 0 and eff_hl >= 2 and _res_val(chosen_res) < 95.0 and len(played_cards) < 5:
                best_s_keep = max(
                    ("Spades", "Hearts", "Clubs", "Diamonds"),
                    key=lambda s: (
                        sum(1 for c in hand_cards if c.is_suit(s, smeared=has_smeared, ignore_debuff=False)) + suit_joker_pref.get(s, 0.0),
                        sum(1 for c in hand_cards if c.is_suit(s, smeared=has_smeared, ignore_debuff=True)),
                    ),
                )
                used_ids = {id(c) for c in played_cards}
                off_suit_trash = [
                    c for c in hand_cards
                    if id(c) not in used_ids and not c.is_suit(best_s_keep, smeared=has_smeared, ignore_debuff=False)
                ]
                played_cards = list(played_cards) + off_suit_trash[: (5 - len(played_cards))]
            hand_sc = _res_val(chosen_res)
            if boss_k == "bl_house" and h_idx == 0 and not house_spent_disc:
                hand_sc *= 0.80
            elif boss_k == "bl_fish" and h_idx >= 1:
                if disc_left > 0:
                    disc_left -= 1
                    hand_sc *= 0.85
                else:
                    has_burg_fish = any(not j.debuff and not j.hidden and j.key == "j_burglar" for j in ordered_jokers)
                    hand_sc *= (
                        0.72
                        if primary_hand == "High Card" and not wants_face_pair
                        else (
                            0.38
                            if wants_face_pair
                            else (0.68 if (primary_hand == "Pair" and has_burg_fish) else (0.42 if primary_hand == "Pair" else 0.24))
                        )
                    )
            elif boss_k == "bl_mark":
                if disc_left > 0 and h_idx == 0 and (face_dep_mark or primary_hand in ("Flush", "Straight") or ante1_flush_opening):
                    disc_left -= 1
                held_rank_mark = any(
                    not j.debuff and not j.hidden and j.key in ("j_baron", "j_shoot_the_moon") for j in ordered_jokers
                )
                if has_pareidolia_sim:
                    # Pareidolia + The Mark flips 100% of cards face-down, blinding Pairs/Card Sharp/Blackboard/Flush!
                    hand_sc *= 0.24 if (has_bb or has_card_sharp or primary_hand != "High Card") else 0.55
                elif face_dep_mark and flush_build:
                    hand_sc *= 0.66
                elif held_rank_mark:
                    hand_sc *= 0.74
                elif face_dep_mark:
                    # On The Mark, every face-down card IS a face card so Photograph/PhotoChad/Smiley/Scary Face still trigger!
                    hand_sc *= 0.86
                elif primary_hand in ("Flush", "Straight", "Full House", "Two Pair") or ante1_flush_opening:
                    hand_sc *= 0.82
                else:
                    hand_sc *= 0.92
            elif boss_k == "bl_wheel":
                if has_bb:
                    # 1-in-7 face-down cards break Blackboard's all-held-black condition (~55% failure with 5 held cards).
                    hand_sc *= 0.62
                elif flush_build or straight_build or face_dep_mark:
                    hand_sc *= 0.86
                else:
                    hand_sc *= 0.94

            hand_scores.append(hand_sc)

            if boss_k == "bl_ox" and ox_hand and chosen_res.hand_name == ox_hand:
                sim_state.money = 0
            elif boss_k == "bl_tooth":
                sim_state.money -= len(played_cards)

            if not chosen_res.debuffed_hand and chosen_res.hand_name in sim_state.hands:
                sim_state.hands[chosen_res.hand_name].played += 1
                sim_state.hands[chosen_res.hand_name].played_this_round += 1
            if not chosen_res.debuffed_hand:
                for j_p in ordered_jokers:
                    if j_p.debuff or j_p.hidden:
                        continue
                    if j_p.key == "j_green_joker":
                        j_p.ability["mult"] = float(j_p.ability.get("mult", 0.0)) + 1.0
                    elif j_p.key == "j_ride_the_bus":
                        j_p.ability["mult"] = 0.0 if chosen_res.resets_ride_the_bus else float(j_p.ability.get("mult", 0.0)) + 1.0
                    elif j_p.key == "j_obelisk":
                        if chosen_res.resets_obelisk:
                            j_p.ability["x_mult"] = 1.0
                        else:
                            delta_ob = float(j_p.ability.get("extra", 0.2) if not isinstance(j_p.ability.get("extra"), dict) else 0.2)
                            j_p.ability["x_mult"] = float(j_p.ability.get("x_mult", 1.0) or 1.0) + delta_ob
                    elif j_p.key == "j_trousers" and chosen_res.hand_name in ("Two Pair", "Full House"):
                        j_p.ability["mult"] = float(j_p.ability.get("mult", 0.0)) + 2.0
                    elif j_p.key == "j_square" and len(played_cards) == 4:
                        ex_s = dict(j_p.ability.get("extra", {})) if isinstance(j_p.ability.get("extra"), dict) else {}
                        ex_s["chips"] = float(ex_s.get("chips", 0.0)) + 4.0
                        j_p.ability["extra"] = ex_s
                    elif j_p.key == "j_ice_cream" and isinstance(j_p.ability.get("extra"), dict):
                        ex_ic = dict(j_p.ability["extra"])
                        rem_ic = max(0, int(ex_ic.get("chips", 100)) - int(ex_ic.get("chip_mod", 5)))
                        ex_ic["chips"] = rem_ic
                        j_p.ability["extra"] = ex_ic
                        if rem_ic <= 0:
                            j_p.debuff = True
                    elif j_p.key == "j_selzer":
                        rem_sz = max(0, int(10 if j_p.ability.get("extra") is None else j_p.ability.get("extra")) - 1)
                        j_p.ability["extra"] = rem_sz
                        if rem_sz <= 0:
                            j_p.debuff = True
            if boss_k == "bl_mouth" and sim_state.blind.only_hand is None and not chosen_res.debuffed_hand:
                sim_state.blind.only_hand = chosen_res.hand_name
            if boss_k == "bl_arm" and chosen_res.hand_name in sim_state.hands:
                hi_arm = sim_state.hands[chosen_res.hand_name]
                if hi_arm.level > 1:
                    hi_arm.level -= 1
                    hi_arm.chips = max(0, hi_arm.chips - hi_arm.l_chips)
                    hi_arm.mult = max(1, hi_arm.mult - hi_arm.l_mult)

            played_ids = {id(c) for c in played_cards}
            hand_cards = [c for c in hand_cards if id(c) not in played_ids]
            if boss_k == "bl_hook" and hand_cards and hook_rng is not None:
                hook_drop = min(2, len(hand_cards))
                hook_drop_idxs = set(hook_rng.sample(range(len(hand_cards)), hook_drop))
                hand_cards = [c for idx_hk, c in enumerate(hand_cards) if idx_hk not in hook_drop_idxs]
                for j_hk in ordered_jokers:
                    if j_hk.debuff or j_hk.hidden:
                        continue
                    if j_hk.key == "j_green_joker":
                        j_hk.ability["mult"] = max(0.0, float(j_hk.ability.get("mult", 0.0)) - 1.0)
                    elif j_hk.key == "j_ramen":
                        j_hk.ability["x_mult"] = max(1.0, float(j_hk.ability.get("x_mult", 2.0)) - 0.01 * hook_drop)

            refill_n = (
                min(3, len(draw_pile) - draw_idx)
                if boss_k == "bl_serpent"
                else min(max(0, h_size - len(hand_cards)), len(draw_pile) - draw_idx)
            )
            if refill_n > 0:
                hand_cards.extend(draw_pile[draw_idx : draw_idx + refill_n])
                draw_idx += refill_n
            if bell_rng is not None and hand_cards and (bell_forced is None or all(c is not bell_forced for c in hand_cards)):
                bell_forced = hand_cards[bell_rng.randrange(len(hand_cards))]

        if saved_hand_levels is not None:
            for hk, (lv, ch, mu, pl_cnt) in saved_hand_levels.items():
                hi_r = sim_state.hands[hk]
                hi_r.level = lv
                hi_r.chips = ch
                hi_r.mult = mu
                hi_r.played = pl_cnt

        trajectories.append(hand_scores)

    sim_state.jokers = ordered_jokers
    for j_i, j_obj in enumerate(ordered_jokers):
        j_obj.debuff = saved_joker_debuff[j_i]
        m_prev, xm_prev, ex_prev = saved_joker_ab[j_i]
        if m_prev is not None:
            j_obj.ability["mult"] = m_prev
        else:
            j_obj.ability.pop("mult", None)
        if xm_prev is not None:
            j_obj.ability["x_mult"] = xm_prev
        else:
            j_obj.ability.pop("x_mult", None)
        if ex_prev is not None:
            j_obj.ability["extra"] = dict(ex_prev) if isinstance(ex_prev, dict) else ex_prev
        else:
            j_obj.ability.pop("extra", None)

    if len(_TRAJ_CACHE) >= 1024:
        for _ in range(128):
            if not _TRAJ_CACHE:
                break
            _TRAJ_CACHE.pop(next(iter(_TRAJ_CACHE)), None)
    _TRAJ_CACHE[cache_key] = (tuple(tuple(t) for t in trajectories), hands_avail, (active_boss is not None))
    return trajectories, hands_avail, (active_boss is not None)


def simulate_lineup_stats(
    state: GameState,
    jokers: Sequence[JokerCard],
    primary_hand: str,
    xmult_keys: Sequence[str],
    mult_keys: Sequence[str],
    n_samples: int = 8,
    hand_level_boost: int = 0,
    base_mult_boost: float = 0.0,
    boss_blind: Optional[BlindInfo] = None,
    max_seq_hands: int = 3,
    money_override: Optional[int] = None,
) -> Tuple[float, float]:
    """Estimate (mean_score, p25_score) via full-blind sequential multi-hand CRN deck draws."""
    trajectories, hands_avail, is_boss = _run_blind_trajectories(
        state,
        jokers,
        primary_hand,
        xmult_keys,
        mult_keys,
        n_samples=n_samples,
        hand_level_boost=hand_level_boost,
        base_mult_boost=base_mult_boost,
        boss_blind=boss_blind,
        money_override=money_override,
    )
    totals: List[float] = []
    for hs in trajectories:
        if not hs:
            totals.append(0.0)
            continue
        full_sum = sum(hs)
        if hands_avail <= 2 or len(hs) <= 2:
            round_score = full_sum
        else:
            # Keep a consistent 1-hand reserve margin across both normal and Boss blinds
            # so Boss vs clean comparisons stay strictly monotonic on identical hand counts.
            core_n = min(len(hs) - 1, 3)
            round_score = sum(hs[:core_n]) + 0.45 * sum(hs[core_n:-1])
            # Preserve Acrobat / Dusk final-hand contribution fairly
            if len(hs) >= 2 and hs[-1] > hs[-2] * 1.4:
                round_score += 0.45 * (hs[-1] - hs[-2])
        totals.append(round_score)

    mean_score = sum(totals) / max(1, len(totals))
    sorted_totals = sorted(totals)
    q_pos = 0.25 * max(0, len(sorted_totals) - 1)
    q_lo = int(q_pos)
    q_frac = q_pos - q_lo
    q25_raw = (1.0 - q_frac) * sorted_totals[q_lo] + q_frac * sorted_totals[min(len(sorted_totals) - 1, q_lo + 1)]
    p25_score = min(mean_score, q25_raw)
    return mean_score, p25_score


def simulate_blind_survival_prob(
    state: GameState,
    jokers: Sequence[JokerCard],
    target_chips: float,
    primary_hand: str,
    xmult_keys: Sequence[str],
    mult_keys: Sequence[str],
    n_samples: int = 10,
    hand_level_boost: int = 0,
    base_mult_boost: float = 0.0,
    boss_blind: Optional[BlindInfo] = None,
    money_override: Optional[int] = None,
    hands_override: Optional[int] = None,
    discards_override: Optional[int] = None,
) -> Tuple[float, float, float, float]:
    """Return (p_clear, expected_hands_saved, mean_full_score, p25_full_score) via full-blind CRN trajectories."""
    tgt = max(1.0, float(target_chips))
    trajectories, hands_avail, _ = _run_blind_trajectories(
        state,
        jokers,
        primary_hand,
        xmult_keys,
        mult_keys,
        n_samples=n_samples,
        hand_level_boost=hand_level_boost,
        base_mult_boost=base_mult_boost,
        boss_blind=boss_blind,
        money_override=money_override,
        hands_override=hands_override,
        discards_override=discards_override,
    )
    if not trajectories:
        return 0.01, 0.0, 0.0, 0.0

    probs: List[float] = []
    saved_list: List[float] = []
    full_totals: List[float] = []

    for hs in trajectories:
        cum = 0.0
        cleared_at: Optional[int] = None
        for idx, sc in enumerate(hs):
            cum += sc
            if cleared_at is None and cum >= tgt:
                cleared_at = idx + 1
        full_totals.append(cum)
        if cleared_at is not None:
            saved_list.append(float(max(0, hands_avail - cleared_at)))
        else:
            saved_list.append(0.0)
        # Discount extra non-final filler hands slightly against draw variance while preserving final-hand Acrobat/Dusk!
        if len(hs) > 4:
            filler_sorted = sorted(hs[:-1])
            extra_n = len(hs) - 4
            eff_cum = cum - 0.25 * sum(filler_sorted[:extra_n])
        else:
            eff_cum = cum
        ratio = max(1e-4, eff_cum / tgt)
        z = max(-12.0, min(12.0, math.log(ratio) / 0.27))
        probs.append(1.0 / (1.0 + math.exp(-z)))

    p_clear = max(1e-4, min(0.998, sum(probs) / len(probs)))
    exp_saved = sum(saved_list) / len(saved_list)
    mean_full = sum(full_totals) / len(full_totals)
    s_full = sorted(full_totals)
    qf_pos = 0.25 * max(0, len(s_full) - 1)
    qf_lo = int(qf_pos)
    qf_frac = qf_pos - qf_lo
    p25_full = (1.0 - qf_frac) * s_full[qf_lo] + qf_frac * s_full[min(len(s_full) - 1, qf_lo + 1)]
    return p_clear, exp_saved, mean_full, p25_full


def simulate_blind_survival(
    state: GameState,
    jokers: Sequence[JokerCard],
    target_chips: float,
    primary_hand: str,
    xmult_keys: Sequence[str],
    mult_keys: Sequence[str],
    n_samples: int = 8,
    boss_blind: Optional[BlindInfo] = None,
    max_seq_hands: int = 4,
    money_override: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Return (risk_adjusted_power, clear_ratio, p25_score) against a concrete blind target."""
    mean_score, p25_score = simulate_lineup_stats(
        state,
        jokers,
        primary_hand,
        xmult_keys,
        mult_keys,
        n_samples=n_samples,
        boss_blind=boss_blind,
        max_seq_hands=max_seq_hands,
        money_override=money_override,
    )
    if boss_blind is not None:
        eff_pwr = 0.35 * mean_score + 0.65 * p25_score
    elif state.ante <= 2:
        eff_pwr = 0.50 * mean_score + 0.50 * p25_score
    else:
        eff_pwr = 0.65 * mean_score + 0.35 * p25_score
    return eff_pwr, eff_pwr / max(1.0, target_chips), p25_score


def simulate_lineup_power(
    state: GameState,
    jokers: Sequence[JokerCard],
    primary_hand: str,
    xmult_keys: Sequence[str],
    mult_keys: Sequence[str],
    n_samples: int = 8,
    hand_level_boost: int = 0,
    base_mult_boost: float = 0.0,
    boss_blind: Optional[BlindInfo] = None,
    max_seq_hands: int = 3,
    money_override: Optional[int] = None,
) -> float:
    """Estimate risk-adjusted single-round power via sequential multi-hand CRN simulation."""
    mean_score, p25_score = simulate_lineup_stats(
        state,
        jokers,
        primary_hand,
        xmult_keys,
        mult_keys,
        n_samples=n_samples,
        hand_level_boost=hand_level_boost,
        base_mult_boost=base_mult_boost,
        boss_blind=boss_blind,
        max_seq_hands=max_seq_hands,
        money_override=money_override,
    )
    if boss_blind is not None:
        return 0.35 * mean_score + 0.65 * p25_score
    if state.ante <= 2:
        return 0.55 * mean_score + 0.45 * p25_score
    return 0.70 * mean_score + 0.30 * p25_score
