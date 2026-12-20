"""Candidate play/discard screening and fast simulated-hand selection (Layer 3)."""
from __future__ import annotations

import copy
import itertools
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from balatro_ai.engine.cards import GameState, JokerCard, PlayingCard
from balatro_ai.engine.joker_metadata import (
    CRIMSON_ZERO_SCORING_KEYS,
    NON_SCORING_EARLY_JOKERS,
)
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import ScoreResult, score_hand
from balatro_ai.solver.archetype import infer_primary_hand_and_suit
from balatro_ai.solver.deck_sim import _synth_standard_deck
from balatro_ai.solver.joker_order import (
    _acorn_mult_register_rank,
    _count_joker_key_copies,
    fast_scoring_joker_order,
    optimize_play_and_joker_order,
)

_NON_SCORING_EARLY_JOKERS = NON_SCORING_EARLY_JOKERS


def _effective_eval_state(state: GameState) -> Tuple[GameState, bool]:
    """If jokers are flipped (Amber Acorn) and pre-blind multiset is known, substitute worst surviving assignment."""
    if not any(j.hidden for j in state.jokers):
        return state, False
    acorn_assns = getattr(state, "acorn_assignments", None) or []
    if acorn_assns and len(acorn_assns[0]) == len(state.jokers):
        has_bb = any(not j.debuff and j.key == "j_baseball" for j in acorn_assns[0])
        worst_assn = min(
            acorn_assns,
            key=lambda a: sum(pos * _acorn_mult_register_rank(a[pos], has_baseball=has_bb) for pos in range(len(a))),
        )
        st_copy = copy.copy(state)
        synced_j: List[JokerCard] = []
        for pos, kj in enumerate(worst_assn):
            jc = copy.copy(kj)
            jc.hidden = False
            jc.debuff = bool(state.jokers[pos].debuff)
            jc.ability = dict(kj.ability) if isinstance(kj.ability, dict) else {}
            synced_j.append(jc)
        st_copy.jokers = synced_j
        return st_copy, True
    known = getattr(state, "known_jokers", None) or []
    if not known or len(known) != len(state.jokers):
        return state, True
    st_copy = copy.copy(state)
    unhid: List[JokerCard] = []
    for j in known:
        jc = copy.copy(j)
        jc.hidden = False
        jc.ability = dict(j.ability)
        unhid.append(jc)
    tmp = copy.copy(state)
    tmp.jokers = unhid
    st_copy.jokers = list(reversed(fast_scoring_joker_order(tmp)))
    return st_copy, True


def _subset_obeys_forced(hand: List[PlayingCard], idxs: Tuple[int, ...]) -> bool:
    forced = [i for i, c in enumerate(hand) if c.forced_selection]
    if not forced:
        return True
    idx_set = set(idxs)
    return all(f in idx_set for f in forced)


def _unknown_mark_face_pool(state: GameState) -> List[PlayingCard]:
    """Fairly deduce the multiset of unseen face cards (full_deck minus remaining_deck & visible hand)."""
    pareidolia = state.has_joker("j_pareidolia")
    base_deck = state.full_deck if state.full_deck else _synth_standard_deck(state.deck)
    full_faces = [
        c for c in base_deck
        if not c.hidden and c.is_face(pareidolia=pareidolia, ignore_debuff=True)
    ]
    known_out: Counter[Tuple[int, str]] = Counter()
    for c in state.remaining_deck:
        if not c.hidden and c.is_face(pareidolia=pareidolia, ignore_debuff=True):
            known_out[(c.rank_id, c.suit)] += 1
    for c in state.hand:
        if not c.hidden and c.is_face(pareidolia=pareidolia, ignore_debuff=True):
            known_out[(c.rank_id, c.suit)] += 1

    pool: List[PlayingCard] = []
    for c in full_faces:
        key = (c.rank_id, c.suit)
        if known_out[key] > 0:
            known_out[key] -= 1
            continue
        pool.append(
            PlayingCard(
                index=c.index,
                sort_id=c.sort_id,
                rank=c.rank,
                rank_id=c.rank_id,
                suit=c.suit,
                base_chips=c.base_chips,
                enhancement=c.enhancement,
                edition=c.edition,
                seal=c.seal,
                debuff=c.debuff,
                hidden=False,
            )
        )
    return pool


def _has_live_mark_face_synergy(state: GameState, mark_pool: Optional[List[PlayingCard]] = None) -> bool:
    if any(
        state.has_joker(k)
        for k in ("j_photograph", "j_sock_and_buskin", "j_scary_face", "j_smiley", "j_triboulet", "j_business")
    ):
        return True
    has_baron = state.has_joker("j_baron")
    has_stm = state.has_joker("j_shoot_the_moon")
    if not (has_baron or has_stm):
        return False
    pool = mark_pool if mark_pool is not None else _unknown_mark_face_pool(state)
    if has_baron and any(c.rank_id == 13 for c in pool):
        return True
    if has_stm and any(c.rank_id == 12 for c in pool):
        return True
    return False


def _keep_value(
    c: PlayingCard,
    state: GameState,
    mark_face_synergy: Optional[bool] = None,
) -> float:
    """Intrinsic retention value of keeping a card in hand."""
    if c.hidden:
        if state.effective_blind_active() and (state.blind.key == "bl_mark" or state.blind.name == "The Mark"):
            if any(state.has_joker(k) for k in ("j_baron", "j_photograph", "j_triboulet", "j_shoot_the_moon")):
                return 12.0
            has_syn_mk = _has_live_mark_face_synergy(state) if mark_face_synergy is None else mark_face_synergy
            if has_syn_mk:
                fl_lv_mk = state.hands["Flush"].level if "Flush" in state.hands else 1
                return 1.5 if (fl_lv_mk >= 4 or state.has_joker("j_four_fingers")) else 4.0
            return 0.1
        return 1.0
    if c.debuff:
        return -15.0
    is_final_boss = state.ante >= 8 and bool(state.blind.boss)
    is_heart_temp_debuff = (
        state.effective_blind_active()
        and (state.blind.key == "bl_final_heart" or state.blind.name == "Crimson Heart")
    )

    def _owns_syn(jk: str) -> bool:
        if state.has_joker(jk):
            return True
        return is_heart_temp_debuff and any(
            not j.hidden and j.key == jk and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
            for j in state.jokers
        )

    def _cnt_syn(jk: str) -> int:
        return sum(
            1
            for j in state.jokers
            if not j.hidden
            and j.key == jk
            and (not j.debuff or (is_heart_temp_debuff and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)))
        )

    has_money_scaler = _owns_syn("j_bootstraps") or _owns_syn("j_bull")
    v = 0.0
    if c.is_steel:
        v += 12.0
    if not is_final_boss:
        if c.seal == "Blue":
            v += 24.0 if len(state.consumables) < state.consumable_slots else 16.0
        elif c.seal == "Gold":
            v += 4.0
        if c.is_gold:
            v += 8.0
    elif c.seal == "Gold" and has_money_scaler:
        v += 4.0
    if c.seal == "Red":
        v += 6.0

    pareid_kv = _owns_syn("j_pareidolia")
    sock_cnt_kv = _cnt_syn("j_sock_and_buskin")
    chad_flag_kv = 1 if _cnt_syn("j_hanging_chad") > 0 else 0
    face_retrig_kv = min(4, 1 + sock_cnt_kv + chad_flag_kv)
    if c.rank_id == 13 and _owns_syn("j_baron"):
        v += 14.0
    if c.rank_id == 12 and _owns_syn("j_shoot_the_moon"):
        v += 10.0
    if not c.is_stone and c.is_face(pareidolia=pareid_kv) and _owns_syn("j_photograph"):
        v += 14.0 if face_retrig_kv == 1 else (22.0 if face_retrig_kv == 2 else 28.0)
    if not c.is_stone and c.rank_id in (12, 13) and _owns_syn("j_triboulet"):
        v += 22.0 if face_retrig_kv == 1 else (28.0 if face_retrig_kv == 2 else 32.0)
    if not c.is_stone:
        smeared_kv = _owns_syn("j_smeared")
        if _owns_syn("j_ancient"):
            anc_kv = str((state.targets or {}).get("ancient_suit") or "")
            if anc_kv and c.is_suit(anc_kv, smeared=smeared_kv):
                has_anc_amp = _owns_syn("j_blueprint") or _owns_syn("j_brainstorm") or _owns_syn("j_hanging_chad") or _owns_syn("j_sock_and_buskin") or _owns_syn("j_dusk")
                v += 36.0 if has_anc_amp else 26.0
        if _owns_syn("j_onyx_agate") and c.is_suit("Clubs", smeared=smeared_kv):
            v += 8.0
        if _owns_syn("j_bloodstone") and c.is_suit("Hearts", smeared=smeared_kv):
            v += 10.0 if _owns_syn("j_oops") else 6.0
        if _owns_syn("j_arrowhead") and c.is_suit("Spades", smeared=smeared_kv):
            v += 5.0
        if state.ante <= 2:
            if (_owns_syn("j_greedy_joker") or _owns_syn("j_rough_gem")) and c.is_suit("Diamonds", smeared=smeared_kv):
                v += 2.5
            if _owns_syn("j_lusty_joker") and c.is_suit("Hearts", smeared=smeared_kv):
                v += 2.5
            if _owns_syn("j_wrathful_joker") and c.is_suit("Spades", smeared=smeared_kv):
                v += 2.5
            if _owns_syn("j_gluttenous_joker") and c.is_suit("Clubs", smeared=smeared_kv):
                v += 2.5
    if c.edition == "polychrome":
        v += 8.0
    elif c.edition in ("holo", "foil"):
        v += 4.0
    if c.is_glass:
        v += 14.0 if (state.blind.boss or state.hands_left <= 2) else 7.0
    has_card_retrig_kv = _owns_syn("j_hanging_chad") or _owns_syn("j_sock_and_buskin") or _owns_syn("j_hack")
    if c.enhancement == "m_mult":
        v += 8.5 if has_card_retrig_kv else 5.5
    elif c.enhancement == "m_bonus":
        v += 6.5 if has_card_retrig_kv else 4.0
    elif c.enhancement == "m_lucky":
        v += 8.5 if (_owns_syn("j_oops") or has_card_retrig_kv) else 5.0
    if not c.is_stone and state.full_deck:
        rk_tot_kv = 0
        rk_enh_kv = 0
        for dc_kv in state.full_deck:
            if not dc_kv.debuff and not dc_kv.is_stone and dc_kv.rank_id == c.rank_id:
                rk_tot_kv += 1
                if dc_kv.enhancement != "none" or dc_kv.edition is not None or dc_kv.seal is not None:
                    rk_enh_kv += 1
        if rk_tot_kv >= 5 or (rk_tot_kv >= 4 and rk_enh_kv >= 2):
            v += 6.0 if rk_tot_kv >= 6 else 4.0
    if not c.is_stone:
        if c.rank_id == 2 and _owns_syn("j_wee"):
            v += 16.0
        if c.rank_id in (2, 3, 4, 5) and _owns_syn("j_hack"):
            v += 8.0
        if c.rank_id in (2, 3, 5, 8, 14) and _owns_syn("j_fibonacci"):
            v += 7.5
        if c.rank_id == 14 and _owns_syn("j_scholar"):
            v += 13.0 if state.ante <= 3 else 8.0
        if c.rank_id in (4, 10) and _owns_syn("j_walkie_talkie"):
            v += 4.5
        if c.is_face(pareidolia=pareid_kv):
            face_base_kv = 5.0 * _cnt_syn("j_smiley") + 4.5 * _cnt_syn("j_scary_face")
            if face_base_kv > 0.0:
                v += min(32.0, face_base_kv * face_retrig_kv)
            elif sock_cnt_kv > 0:
                v += min(12.0, 5.5 * sock_cnt_kv + (2.5 if chad_flag_kv else 0.0))
        if c.is_face(pareidolia=pareid_kv) and _owns_syn("j_reserved_parking") and (not is_final_boss or has_money_scaler):
            v += 5.0
        if _owns_syn("j_seeing_double"):
            smeared_sd = _owns_syn("j_smeared")
            is_c_club = c.is_suit("Clubs", smeared=smeared_sd)
            is_c_other = (
                c.is_suit("Hearts", smeared=smeared_sd)
                or c.is_suit("Diamonds", smeared=smeared_sd)
                or c.is_suit("Spades", smeared=smeared_sd)
            )
            same_rk_live = [
                hc for hc in state.hand
                if hc is not c and not hc.hidden and not hc.debuff and not hc.is_stone and hc.rank_id == c.rank_id
            ]
            has_other_partner = any(
                hc.is_suit("Hearts", smeared=smeared_sd)
                or hc.is_suit("Diamonds", smeared=smeared_sd)
                or hc.is_suit("Spades", smeared=smeared_sd)
                for hc in same_rk_live
            )
            has_club_partner = any(hc.is_suit("Clubs", smeared=smeared_sd) for hc in same_rk_live)
            if is_c_club:
                v += 6.0
                if has_other_partner:
                    v += 8.0
            elif is_c_other and has_club_partner:
                v += 6.0
        if _owns_syn("j_duo") and state.hand:
            same_rk_duo = sum(
                1 for hc in state.hand
                if not hc.hidden and not hc.debuff and not hc.is_stone and hc.rank_id == c.rank_id
            )
            if same_rk_duo >= 2:
                v += 6.0 + (3.0 if c.rank_id >= 13 else (1.5 if c.rank_id >= 10 else 0.0))
    return v


def _ox_target_hand(state: GameState) -> Optional[str]:
    if not (state.effective_blind_active() and (state.blind.key == "bl_ox" or state.blind.name == "The Ox")):
        return None
    t_ox = (state.targets or {}).get("most_played_poker_hand")
    if t_ox:
        return str(t_ox)
    if state.hands:
        return max(state.hands.items(), key=lambda kv: kv[1].played)[0]
    return None


def _is_worthy_dna_clone(c: PlayingCard, state: GameState) -> bool:
    """Return True if cloning `c` with DNA creates meaningful deck value rather than plain card bloat."""
    if c.hidden or c.debuff:
        return False
    if c.enhancement != "none" or c.seal is not None or c.edition is not None:
        return True
    if state.has_joker("j_hologram"):
        return True
    if c.rank_id == 13 and state.has_joker("j_baron"):
        return True
    if c.rank_id in (12, 13) and state.has_joker("j_triboulet"):
        return True
    if c.rank_id == 12 and state.has_joker("j_shoot_the_moon"):
        return True
    if c.rank_id == 2 and (state.has_joker("j_wee") or state.has_joker("j_hack")):
        return True
    if not c.is_stone and c.is_face(pareidolia=state.has_joker("j_pareidolia")) and state.has_joker("j_photograph"):
        return True
    return False


def _unseen_face_stats(state: GameState) -> Tuple[int, int]:
    """Return `(N, F)` for the fair unseen card pool (total unseen, face cards accounting for Pareidolia)."""
    pareidolia = state.has_joker("j_pareidolia")
    n_hid_hand = sum(1 for c in state.hand if c.hidden)
    pool: List[PlayingCard] = []
    if state.full_deck:
        rem_counts = Counter((c.rank_id, c.suit, c.enhancement, c.edition, c.seal) for c in state.remaining_deck if not c.hidden)
        vis_counts = Counter((c.rank_id, c.suit, c.enhancement, c.edition, c.seal) for c in state.hand if not c.hidden)
        used = rem_counts + vis_counts
        for fc in state.full_deck:
            if fc.hidden:
                continue
            sig = (fc.rank_id, fc.suit, fc.enhancement, fc.edition, fc.seal)
            if used[sig] > 0:
                used[sig] -= 1
                continue
            pool.append(fc)
    if len(pool) < max(1, n_hid_hand):
        if state.remaining_deck:
            pool = [c for c in state.remaining_deck if not c.hidden]
        else:
            vis_rs = Counter((c.rank_id, c.suit) for c in state.hand if not c.hidden)
            pool = []
            for sc in _synth_standard_deck(state.deck):
                k_rs = (sc.rank_id, sc.suit)
                if vis_rs[k_rs] > 0:
                    vis_rs[k_rs] -= 1
                    continue
                pool.append(sc)
    n_tot = len(pool)
    n_face = sum(1 for c in pool if c.is_face(pareidolia=pareidolia, ignore_debuff=False))
    return n_tot, n_face


def _rtb_hidden_face_prob(
    state: GameState,
    played: Sequence[PlayingCard],
    res: ScoreResult,
    unseen_stats: Optional[Tuple[int, int]] = None,
) -> float:
    """Exact hypergeometric probability that playing `played` resets an active `j_ride_the_bus`."""
    if not state.has_joker("j_ride_the_bus"):
        return 0.0
    if res.resets_ride_the_bus:
        return 1.0
    has_splash = state.has_joker("j_splash")
    scored_pool = played if has_splash else res.scoring_cards
    k_sc = sum(1 for c in scored_pool if c.hidden and not c.debuff)
    m_hid = sum(1 for c in played if c.hidden and not c.debuff)
    is_mark = state.effective_blind_active() and (state.blind.key == "bl_mark" or state.blind.name == "The Mark")
    if k_sc == 0:
        if m_hid <= 0:
            return 0.0
        # Even without Splash, any hidden J/Q/K outranks a non-Ace visible High Card (2..10) and becomes the scoring card
        if res.hand_name == "High Card" and not any(
            not c.hidden and not c.is_stone and c.rank_id == 14 for c in played
        ):
            k_sc = m_hid
        elif state.has_joker("j_pareidolia") and m_hid >= 2:
            k_sc = m_hid
        elif is_mark and m_hid >= 2:
            return min(1.0, 0.25 * float(m_hid - 1))
        else:
            return 0.0
    if is_mark:
        return 1.0
    n_tot, n_face = unseen_stats if unseen_stats is not None else _unseen_face_stats(state)
    if n_tot <= 0 or n_face <= 0:
        return 0.0
    if k_sc > n_tot - n_face:
        return 1.0
    p_no_face = 1.0
    for j in range(k_sc):
        p_no_face *= float(n_tot - n_face - j) / float(n_tot - j)
    return max(0.0, min(1.0, 1.0 - p_no_face))


def _consumable_slots_rem(state: GameState) -> int:
    return max(0, int(state.consumable_slots) - len(state.consumables))


def _run_horizon_factor(state: GameState) -> float:
    """Remaining-run horizon factor H_rem in [0, 1] (Ante 1-3: 1.0, Ante 8 Boss: 0.0)."""
    if state.ante >= 8 and state.blind.boss:
        return 0.0
    slot_rem = 2 if state.blind.key == "bl_small" else (1 if state.blind.key == "bl_big" else 0)
    rem_blinds = max(1, 3 * max(0, 8 - int(state.ante)) + slot_rem)
    return max(0.15, min(1.0, rem_blinds / 15.0))


def _marginal_dollar_mult(state: GameState) -> float:
    """Smooth marginal dollar multiplier capturing interest compounding below interest cap."""
    cap = 0 if state.deck == "b_green" else max(
        int(state.interest_cap or 25),
        100 if state.has_voucher("v_money_tree") else (50 if state.has_voucher("v_seed_money") else 25),
    )
    if cap <= 0 or state.money >= cap:
        return 1.0
    ttm = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
    int_rate = max(1 + ttm, int(state.interest_amount or 1))
    ante_w = min(1.0, max(0.0, 8.0 - float(state.ante)) / 4.0)
    gap = min(3.0, max(0.0, float(cap - max(0, int(state.money)))) / 10.0)
    return 1.0 + 0.20 * float(int_rate) * gap * ante_w


def _marginal_hand_cost(state: GameState) -> float:
    """Smooth opportunity cost (in $-equivalents) of spending 1 extra hand in the current blind."""
    h_dol = 2.0 if state.deck == "b_green" else 1.0
    lam = _marginal_dollar_mult(state)
    cap = 0 if state.deck == "b_green" else max(
        int(state.interest_cap or 25),
        100 if state.has_voucher("v_money_tree") else (50 if state.has_voucher("v_seed_money") else 25),
    )
    rent_c = 3 * sum(1 for j in state.jokers if j.rental)
    b_rew = (
        0 if (state.blind.key == "bl_small" and int(state.stake or 1) >= 2)
        else (3 if state.blind.key == "bl_small" else (4 if state.blind.key == "bl_big" else 5))
    )
    m_win = max(0, int(state.money) + b_rew + max(0, int(state.hands_left) - 1) * int(h_dol) - rent_c)
    m_stall = max(0, m_win - int(h_dol))
    ttm = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
    int_rate = max(1 + ttm, int(state.interest_amount or 1))
    drops_bracket = cap > 0 and (min(cap, m_stall) // 5 < min(cap, m_win) // 5)
    bracket_pen = 0.25 * float(int_rate) if drops_bracket else 0.0
    return h_dol * lam + bracket_pen


def _expected_lucky_cat_xmult_gain(
    state: GameState,
    jokers: Sequence[JokerCard],
    res: ScoreResult,
) -> float:
    """Expected permanent xMult gain on active Lucky Cats (scorer tracks this outside before_xmult_gain)."""
    cats = [j for j in jokers if not j.debuff and not j.hidden and j.key == "j_lucky_cat"]
    if not cats or any(not j.debuff and not j.hidden and j.key == "j_vampire" for j in jokers):
        return 0.0
    pn = max(1.0, float(state.probabilities_normal or 1.0))
    p_any = 1.0 - (1.0 - min(1.0, pn / 5.0)) * (1.0 - min(1.0, pn / 15.0))
    pareid = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in jokers)
    chad_e = 2 * _count_joker_key_copies(jokers, "j_hanging_chad")
    sock_e = _count_joker_key_copies(jokers, "j_sock_and_buskin")
    hack_e = _count_joker_key_copies(jokers, "j_hack")
    dusk_e = _count_joker_key_copies(jokers, "j_dusk") if state.hands_left <= 1 else 0
    selz_e = _count_joker_key_copies(jokers, "j_selzer")
    trigs = 0
    for idx_s, c in enumerate(res.scoring_cards):
        if c.debuff or not c.is_lucky:
            continue
        reps = 1 + (1 if c.seal == "Red" else 0) + (chad_e if idx_s == 0 else 0) + dusk_e + selz_e
        if sock_e and c.is_face(pareidolia=pareid):
            reps += sock_e
        if hack_e and not c.is_stone and not c.hidden and 2 <= c.rank_id <= 5:
            reps += hack_e
        trigs += reps
    if trigs <= 0:
        return 0.0
    return sum(float(j.ability.get("extra", 0.25) or 0.25) for j in cats) * p_any * float(trigs)


def _lethal_side_value(
    state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    res: ScoreResult,
    primary_hand: str,
    jokers_override: Optional[List[JokerCard]] = None,
    shadow_weights: Optional[Dict[str, float]] = None,
) -> float:
    """Exact copier-aware post-lethal dollar/planet/scaling utility for choosing among guaranteed 1-shot kills."""
    jlist_l = jokers_override if jokers_override is not None else state.jokers
    c_slots_rem = _consumable_slots_rem(state)
    mime_reps = _count_joker_key_copies(jlist_l, "j_mime", exclude_expiring=True)
    pn_l = max(1.0, float(state.probabilities_normal or 1.0))

    def _has_l(jk: str) -> bool:
        return any(not j.hidden and not j.debuff and j.key == jk for j in jlist_l)

    pareid_l = _has_l("j_pareidolia")
    chad_l = 2 * _count_joker_key_copies(jlist_l, "j_hanging_chad")
    sock_l = _count_joker_key_copies(jlist_l, "j_sock_and_buskin")
    hack_l = _count_joker_key_copies(jlist_l, "j_hack")
    dusk_l = _count_joker_key_copies(jlist_l, "j_dusk") if state.hands_left <= 1 else 0
    selz_l = _count_joker_key_copies(jlist_l, "j_selzer")
    scoring_card_trigs = 0
    scoring_8_trigs = 0
    for idx_s, pc in enumerate(res.scoring_cards):
        if pc.debuff:
            continue
        reps = 1 + (1 if pc.seal == "Red" else 0) + (chad_l if idx_s == 0 else 0) + dusk_l + selz_l
        if sock_l and pc.is_face(pareidolia=pareid_l):
            reps += sock_l
        if hack_l and not pc.is_stone and not pc.hidden and 2 <= pc.rank_id <= 5:
            reps += hack_l
        scoring_card_trigs += reps
        if not pc.hidden and not pc.is_stone and pc.rank_id == 8:
            scoring_8_trigs += reps

    lc_xm_l = _expected_lucky_cat_xmult_gain(state, jlist_l, res)
    sw_l = shadow_weights
    w_mult_l = (3.0 * float(sw_l["mult_val"])) if (sw_l is not None and "mult_val" in sw_l) else 4.0
    w_chips_l = (3.0 * float(sw_l["chips_val"])) if (sw_l is not None and "chips_val" in sw_l) else 1.2
    w_xmult_l = (3.0 * float(sw_l["xmult_val"])) if (sw_l is not None and "xmult_val" in sw_l) else 35.0
    w_tarot_l = (3.0 * float(sw_l["purple_seal_val"])) if (sw_l is not None and "purple_seal_val" in sw_l) else None
    val = res.expected_dollars * 3.0
    val += res.before_mult_gain * w_mult_l + res.before_chips_gain * w_chips_l + (res.before_xmult_gain + lc_xm_l) * w_xmult_l

    dna_copies = _count_joker_key_copies(jlist_l, "j_dna")
    if state.hands_played == 0 and len(played) == 1 and dna_copies > 0 and _is_worthy_dna_clone(played[0], state):
        val += 18.0 * float(dna_copies)
    if (
        state.hands_played == 0
        and len(played) == 1
        and not played[0].hidden
        and not played[0].is_stone
        and played[0].rank_id == 6
        and _has_l("j_sixth_sense")
        and c_slots_rem > 0
    ):
        val += (28.0 + (3.0 * float(sw_l["deck_trim_val"]) if (sw_l is not None and "deck_trim_val" in sw_l) else 0.0))
        c_slots_rem -= 1
    vag_copies = _count_joker_key_copies(jlist_l, "j_vagabond")
    if vag_copies > 0 and state.money <= 4 and c_slots_rem > 0:
        vag_trigs = min(c_slots_rem, vag_copies)
        val += (w_tarot_l if w_tarot_l is not None else 14.0) * float(vag_trigs)
        c_slots_rem -= vag_trigs
    todo_l = state.get_todo_hand() if _has_l("j_todo_list") else None
    if todo_l and not res.debuffed_hand and res.hand_name == todo_l:
        val += 1.0
    hk_copies = _count_joker_key_copies(jlist_l, "j_hiker")
    if hk_copies > 0 and scoring_card_trigs > 0:
        hk_unit_l = (3.75 * float(sw_l["chips_val"])) if (sw_l is not None and "chips_val" in sw_l) else 1.5
        val += float(hk_copies * scoring_card_trigs) * hk_unit_l
    if _has_l("j_midas_mask"):
        midas_unit_l = (2.25 * float(sw_l["gold_card_val"])) if (sw_l is not None and "gold_card_val" in sw_l) else 5.0
        val += sum(midas_unit_l for pc in res.scoring_cards if not pc.hidden and pc.enhancement == "none" and pc.is_face(pareidolia=pareid_l))
    sp_copies = _count_joker_key_copies(jlist_l, "j_space")
    if sp_copies > 0:
        if sw_l is not None and "blue_seal_val" in sw_l:
            sp_w_l = 3.0 * float(sw_l["blue_seal_val"]) * (1.0 if res.hand_name == primary_hand else 0.30)
        else:
            sp_w_l = 14.0 if res.hand_name == primary_hand else 4.0
        val += float(sp_copies) * min(1.0, pn_l / 4.0) * sp_w_l
    eb_copies = _count_joker_key_copies(jlist_l, "j_8_ball")
    if eb_copies > 0 and scoring_8_trigs > 0 and c_slots_rem > 0:
        eb_ev = min(float(c_slots_rem), float(eb_copies * scoring_8_trigs) * min(1.0, pn_l / 4.0))
        val += (w_tarot_l if w_tarot_l is not None else 12.0) * eb_ev
        c_slots_rem = max(0, c_slots_rem - int(eb_ev))
    sup_copies = _count_joker_key_copies(jlist_l, "j_superposition")
    if (
        sup_copies > 0
        and c_slots_rem > 0
        and res.hand_name in ("Straight", "Straight Flush", "Royal Flush")
        and any(not pc.hidden and not pc.is_stone and pc.rank_id == 14 for pc in played)
    ):
        sup_trigs = min(c_slots_rem, sup_copies)
        val += (w_tarot_l if w_tarot_l is not None else 14.0) * float(sup_trigs)
        c_slots_rem -= sup_trigs
    sea_copies = _count_joker_key_copies(jlist_l, "j_seance")
    if sea_copies > 0 and c_slots_rem > 0 and res.hand_name in ("Straight Flush", "Royal Flush"):
        sea_trigs = min(c_slots_rem, sea_copies)
        val += 22.0 * float(sea_trigs)
        c_slots_rem -= sea_trigs

    is_final_boss_l = state.ante >= 8 and bool(state.blind.boss)
    is_hook_l = state.effective_blind_active() and (state.blind.key == "bl_hook" or state.blind.name == "The Hook")
    hook_surv_l = (max(0, len(held) - 2) / float(len(held))) if (is_hook_l and held) else 1.0
    blue_trig_total = 0
    if not is_final_boss_l:
        use_sw_blue = sw_l is not None and "blue_seal_val" in sw_l
        use_sw_gold = sw_l is not None and "gold_card_val" in sw_l
        for hc in held:
            if hc.hidden:
                continue
            if not hc.debuff and hc.seal == "Blue" and c_slots_rem > 0:
                b_trigs = min(c_slots_rem, 1 + mime_reps)
                if use_sw_blue:
                    bs_unit = 3.0 * float(sw_l["blue_seal_val"]) * (1.0 if res.hand_name == primary_hand else 0.45)
                    val += bs_unit * float(b_trigs) * hook_surv_l
                else:
                    val += 24.0 * float(b_trigs) * hook_surv_l
                c_slots_rem -= b_trigs
                blue_trig_total += b_trigs
            if hc.is_gold and not hc.debuff:
                g_trigs = 1 + (1 if hc.seal == "Red" else 0) + mime_reps
                g_unit = (3.0 * float(sw_l["gold_card_val"])) if use_sw_gold else 9.0
                val += g_unit * float(g_trigs) * hook_surv_l
        if not use_sw_blue and blue_trig_total > 0 and res.hand_name == primary_hand:
            val += 25.0 * float(blue_trig_total) * hook_surv_l

    if sw_l is not None and "glass_break_cost" in sw_l:
        p_brk_l = min(1.0, pn_l / 4.0)
        val -= 3.0 * p_brk_l * float(res.glass_count) * float(sw_l["glass_break_cost"])
    else:
        val -= res.glass_count * 12.0
    arm_delevel = (
        state.effective_blind_active()
        and (state.blind.key == "bl_arm" or state.blind.name == "The Arm")
        and not (state.ante == 8 and state.blind.boss)
        and res.hand_name in state.hands
        and state.hands[res.hand_name].level > 1
    )
    if arm_delevel:
        lv_arm = state.hands[res.hand_name].level
        val -= (22.0 + 4.0 * float(lv_arm - 1)) if res.hand_name == primary_hand else (8.0 + 2.0 * float(lv_arm - 1))
    ox_h = _ox_target_hand(state)
    ox_hit = bool(ox_h and res.hand_name == ox_h and state.money > 0)
    if ox_hit and not (_has_l("j_vagabond") and state.money <= 6):
        val -= float(state.money) * 3.0

    # Pure-physics primary-hand consolidation (Telescope / Supernova / most_played_hand option value)
    if (
        not (state.ante == 8 and state.blind.boss)
        and not _should_protect_obelisk(state, jokers_override=jlist_l)
        and not ox_hit
        and not arm_delevel
        and res.hand_name == primary_hand
    ):
        hr_l = _run_horizon_factor(state)
        if state.has_voucher("v_telescope"):
            val += 12.0 * hr_l
        elif _has_l("j_supernova"):
            val += 6.0 * hr_l
        else:
            val += 2.5 * hr_l

    # Upcoming The Pillar card-debuff physics (fewer newly played cards preserve Boss hand strength)
    boss_bc_l = (state.blind_choices or {}).get("Boss")
    if (
        not state.blind.boss
        and isinstance(boss_bc_l, dict)
        and (str(boss_bc_l.get("key") or "") == "bl_pillar" or str(boss_bc_l.get("name") or "") == "The Pillar")
    ):
        val -= 0.5 * sum(
            1.0 + 0.1 * max(0.0, _keep_value(c, state))
            for c in played
            if not c.hidden and not getattr(c, "played_this_ante", False)
        )

    if not res.resets_ride_the_bus and not (state.ante == 8 and state.blind.boss):
        p_rtb = _rtb_hidden_face_prob(state, played, res)
        if p_rtb > 0.0:
            rtb_m = sum(float(j.ability.get("mult", 0)) for j in jlist_l if not j.hidden and not j.debuff and j.key == "j_ride_the_bus")
            val -= p_rtb * (rtb_m * 18.0 + 45.0)
    if res.resets_ride_the_bus and not (state.ante == 8 and state.blind.boss) and _has_l("j_ride_the_bus"):
        rtb_m_vis = sum(
            float(j.ability.get("mult", 0) or 0)
            for j in jlist_l
            if not j.hidden and not j.debuff and j.key == "j_ride_the_bus"
        )
        val -= (rtb_m_vis * 18.0 + 45.0)
    if res.resets_obelisk:
        if _should_protect_obelisk(state, jokers_override=jlist_l):
            ob_x = sum(max(0.0, float(j.ability.get("x_mult", 1.0)) - 1.0) for j in jlist_l if not j.hidden and not j.debuff and j.key == "j_obelisk")
            val -= (ob_x * 60.0 + 30.0)
        elif _has_l("j_obelisk") and res.hand_name in ("Pair", "High Card", "Two Pair"):
            val += 8.0
    return val


def _should_protect_obelisk(state: GameState, jokers_override: Optional[List[JokerCard]] = None) -> bool:
    jlist = jokers_override if jokers_override is not None else state.jokers
    ob_x = max(
        (float(j.ability.get("x_mult", 1.0)) for j in jlist if not j.hidden and not j.debuff and j.key == "j_obelisk"),
        default=0.0,
    )
    if ob_x <= 0.0:
        return False
    if ob_x >= 1.4:
        return True
    vis_hands = [h for h in state.hands.values() if h.visible]
    if not vis_hands:
        vis_hands = list(state.hands.values())
    p_counts = sorted((h.played for h in vis_hands), reverse=True)
    max_p = p_counts[0] if p_counts else 0
    sec_p = p_counts[1] if len(p_counts) > 1 else 0
    if ob_x >= 1.2 and (max_p - sec_p) >= 2:
        return True
    if not (max_p >= 9 and (max_p - sec_p) >= 3):
        return False
    if ob_x > 1.05:
        return True
    peak_lv = max((h.level for h in vis_hands if h.played == max_p), default=1)
    max_other_lv = max((h.level for h in vis_hands if h.played < max_p), default=1)
    return peak_lv <= 1 or peak_lv <= max_other_lv


def _screen_candidate_plays(
    state: GameState,
    remaining: float,
    primary_hand: str,
    acorn_hidden: bool = False,
) -> List[Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]]:
    """Screen all legal 1..5 card plays and optimize play/joker order on top diverse candidates."""
    hand = state.hand
    n = len(hand)
    if n == 0:
        return []

    stage_a_jokers = list(state.jokers) if acorn_hidden else fast_scoring_joker_order(state)
    is_psychic = (
        state.effective_blind_active()
        and (state.blind.key == "bl_psychic" or state.blind.name == "The Psychic")
        and n >= 5
    )
    is_mark_scr = state.effective_blind_active() and (state.blind.key == "bl_mark" or state.blind.name == "The Mark")
    mark_syn_scr = _has_live_mark_face_synergy(state) if is_mark_scr else False
    has_photo_scr = any(not j.debuff and not j.hidden and j.key == "j_photograph" for j in stage_a_jokers)
    has_chad_scr = any(not j.debuff and not j.hidden and j.key == "j_hanging_chad" for j in stage_a_jokers)
    pareid_scr = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in stage_a_jokers)

    def _stage_a_order(p_cards: List[PlayingCard]) -> List[PlayingCard]:
        if len(p_cards) <= 1:
            return p_cards
        if has_photo_scr or has_chad_scr:
            return sorted(
                p_cards,
                key=lambda c: (
                    1 if (has_photo_scr and not c.debuff and ((is_mark_scr and c.hidden) or (not c.hidden and c.is_face(pareidolia=pareid_scr)))) else 0,
                    1 if (not c.hidden and not c.debuff and (c.is_glass or c.edition == "polychrome")) else 0,
                    1 if (not c.hidden and not c.debuff and c.seal == "Red") else 0,
                    10 if (is_mark_scr and c.hidden) else (0 if c.hidden else c.base_chips),
                ),
                reverse=True,
            )
        if any(not c.hidden and (c.is_glass or c.edition == "polychrome") for c in p_cards):
            non_x = [c for c in p_cards if c.hidden or not (c.is_glass or c.edition == "polychrome")]
            only_x = [c for c in p_cards if not c.hidden and (c.is_glass or c.edition == "polychrome")]
            if non_x and only_x:
                return non_x + only_x
        return p_cards

    raw: List[Tuple[Tuple[int, ...], ScoreResult]] = []

    for k in range(1, min(5, n) + 1):
        if is_psychic and k < 5:
            continue
        for idxs in itertools.combinations(range(n), k):
            if not _subset_obeys_forced(hand, idxs):
                continue
            played = _stage_a_order([hand[i] for i in idxs])
            held = [hand[i] for i in range(n) if i not in idxs]
            raw.append((idxs, score_hand(state, played, held, stage_a_jokers)))

    if not raw:
        for k in range(1, min(5, n) + 1):
            for idxs in itertools.combinations(range(n), k):
                played = _stage_a_order([hand[i] for i in idxs])
                held = [hand[i] for i in range(n) if i not in idxs]
                raw.append((idxs, score_hand(state, played, held, stage_a_jokers)))

    keep_vals = [_keep_value(c, state, mark_face_synergy=mark_syn_scr) for c in hand]
    rank_cnt: Counter[int] = Counter(c.rank_id for c in hand if not c.hidden and not c.debuff and not c.is_stone)
    smeared = state.has_joker("j_smeared")
    protect_flush_draw = (
        state.ante <= 2
        or primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
        or smeared
        or state.has_joker("j_four_fingers")
        or state.has_joker("j_tribe")
        or state.has_joker("j_ancient")
    )
    deb_suit_tc = state.blind.debuff.get("suit") if state.effective_blind_active() else None
    flush_draw_suits: set[str] = set()
    if protect_flush_draw:
        req_fd = 3 if state.has_joker("j_four_fingers") else 4
        for s_tc in ("Spades", "Hearts", "Clubs", "Diamonds"):
            if s_tc != deb_suit_tc and sum(
                1 for c in hand if not c.hidden and not c.debuff and c.is_suit(s_tc, smeared=smeared, ignore_debuff=True)
            ) >= req_fd:
                flush_draw_suits.add(s_tc)
    has_bb = state.has_joker("j_blackboard")
    has_sq = state.has_joker("j_square")
    is_tooth = state.effective_blind_active() and (state.blind.key == "bl_tooth" or state.blind.name == "The Tooth")
    is_serpent = state.effective_blind_active() and (state.blind.key == "bl_serpent" or state.blind.name == "The Serpent")
    is_fish_scr = state.effective_blind_active() and (state.blind.key == "bl_fish" or state.blind.name == "The Fish")
    is_hook_scr = state.effective_blind_active() and (state.blind.key == "bl_hook" or state.blind.name == "The Hook")
    is_house_scr = state.effective_blind_active() and (state.blind.key == "bl_house" or state.blind.name == "The House")
    is_wheel_scr = state.effective_blind_active() and (state.blind.key == "bl_wheel" or state.blind.name == "The Wheel")
    is_hidden_kicker_boss = is_house_scr or is_fish_scr or is_wheel_scr
    c_slots_scr = _consumable_slots_rem(state)
    is_ante8_boss_scr = (state.ante >= 8 and bool(state.blind.boss))
    is_heart_hv = state.effective_blind_active() and (
        state.blind.key == "bl_final_heart" or state.blind.name == "Crimson Heart"
    )
    has_baron_hv = state.has_joker("j_baron") or (is_heart_hv and any(not j.hidden and j.key == "j_baron" for j in state.jokers))
    has_stm_hv = state.has_joker("j_shoot_the_moon") or (is_heart_hv and any(not j.hidden and j.key == "j_shoot_the_moon" for j in state.jokers))
    hv_idxs_scr = {
        i for i, c in enumerate(hand)
        if not c.hidden and not c.debuff and (
            (not is_ante8_boss_scr and c.seal == "Blue" and c_slots_scr > 0)
            or c.is_steel
            or (not is_ante8_boss_scr and c.is_gold)
            or (not c.is_stone and not c.is_glass and ((has_baron_hv and c.rank_id == 13) or (has_stm_hv and c.rank_id == 12)))
        )
    }
    eoh_hv_idxs_scr = (
        {
            i for i, c in enumerate(hand)
            if not c.hidden and not c.debuff and ((c.seal == "Blue" and c_slots_scr > 0) or c.is_gold)
        }
        if not is_ante8_boss_scr
        else set()
    )

    def _is_blind_kicker_stuff(idxs_k: Tuple[int, ...], res_k: ScoreResult) -> bool:
        if (
            not is_hidden_kicker_boss
            or is_psychic
            or has_bb
            or (has_sq and len(idxs_k) == 4)
            or res_k.debuffed_hand
            or res_k.hand_name not in ("Pair", "Three of a Kind")
            or len(idxs_k) <= len(res_k.scoring_cards)
            or not res_k.scoring_cards
            or not all(not sc_c.hidden for sc_c in res_k.scoring_cards)
        ):
            return False
        sc_ids_k = {id(c) for c in res_k.scoring_cards}
        return any(hand[i].hidden and not hand[i].forced_selection and id(hand[i]) not in sc_ids_k for i in idxs_k)

    if is_hidden_kicker_boss:
        raw_no_bk = [item for item in raw if not _is_blind_kicker_stuff(item[0], item[1])]
        if raw_no_bk:
            raw = raw_no_bk

    fish_has_real_hand = (
        is_fish_scr
        and any(
            not c_fh[1].debuffed_hand
            and (c_fh[1].hand_name != "High Card" or primary_hand == "High Card")
            and c_fh[1].expected_score >= (remaining / max(1, state.hands_left)) * 0.85
            for c_fh in raw
        )
    )

    def _tie_cycle(idxs: Tuple[int, ...], res: ScoreResult) -> float:
        if res.min_score >= remaining:
            s_idx = set(idxs)
            hk_surv = (max(0, (n - len(idxs)) - 2) / float(n - len(idxs))) if (is_hook_scr and n > len(idxs)) else 1.0
            return sum(keep_vals[i] for i in range(n) if i not in s_idx) * hk_surv - (len(idxs) * 2.0 if is_tooth else 0.0)
        if is_tooth:
            if state.discards_left == 0 and state.hands_left >= 2 and int(state.money) >= 5 and res.expected_score < (remaining / max(1, state.hands_left)) * 0.40:
                pass
            else:
                return -len(idxs) * 3.0
        if is_serpent and state.hands_left >= 2:
            return -len(idxs) * 1.5
        if is_fish_scr and fish_has_real_hand and state.hands_left >= 2 and state.discards_left == 0 and any(not hand[i].hidden for i in idxs):
            return -len(idxs) * 2.5
        if is_hook_scr and not is_psychic and not has_bb and hv_idxs_scr:
            extra_hk = max(0, len(idxs) - len(res.scoring_cards))
            if not (has_sq and len(idxs) == 4):
                return -float(extra_hk) * 3.0 - (len(idxs) * 0.5)
        sc_ids = {id(c) for c in res.scoring_cards}
        is_flush_res = res.hand_name in ("Flush", "Straight Flush", "Flush House", "Flush Five")
        blind_kicker_pen = _is_blind_kicker_stuff(idxs, res)
        dump = 0.0
        for i in idxs:
            cu = hand[i]
            if id(cu) not in sc_ids:
                if cu.hidden and (
                    blind_kicker_pen
                    or (
                        res.hand_name in ("High Card", "Pair")
                        and (
                            state.has_joker("j_half")
                            or (state.discards_left > 0 and (state.has_joker("j_photograph") or len(idxs) > len(res.scoring_cards) + 1))
                            or (is_mark_scr and mark_syn_scr)
                        )
                    )
                ):
                    dump -= 12.0
                    continue
                in_fd_suit = (
                    not is_flush_res
                    and bool(flush_draw_suits)
                    and not cu.hidden
                    and not cu.debuff
                    and any(cu.is_suit(s_tc, smeared=smeared, ignore_debuff=True) for s_tc in flush_draw_suits)
                )
                kv = (
                    keep_vals[i]
                    + (12.0 if (not cu.hidden and not cu.debuff and not cu.is_stone and rank_cnt[cu.rank_id] >= 2) else 0.0)
                    + (4.5 if in_fd_suit else 0.0)
                    + (0.0 if (cu.hidden or cu.debuff or cu.is_stone) else cu.base_chips * 0.22)
                )
                dump += (4.5 - kv) if kv < 4.5 else -(kv - 4.5) * 2.5
                if has_bb and not cu.hidden and not (cu.is_suit("Spades", smeared=smeared, ignore_debuff=True) or cu.is_suit("Clubs", smeared=smeared, ignore_debuff=True)):
                    dump += 8.0
        if has_sq and len(idxs) == 4:
            dump += 8.0
        return dump

    protect_ob_scr = (not is_ante8_boss_scr) and _should_protect_obelisk(state)
    has_rtb_scr = state.has_joker("j_ride_the_bus")
    protect_rtb_scr = (
        not is_ante8_boss_scr
        and sum(float(j.ability.get("mult", 0) or 0) for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_ride_the_bus") >= 18.0
    )
    rtb_unseen_scr = _unseen_face_stats(state) if (has_rtb_scr and any(c.hidden for c in hand)) else None
    rtb_strict_scr = is_mark_scr or pareid_scr

    def _is_rtb_risk(idxs_r: Tuple[int, ...], res_r: ScoreResult) -> bool:
        if not has_rtb_scr:
            return False
        if res_r.resets_ride_the_bus:
            return True
        if rtb_unseen_scr is None or not any(hand[i].hidden and not hand[i].debuff for i in idxs_r):
            return False
        p_r = _rtb_hidden_face_prob(state, [hand[i] for i in idxs_r], res_r, unseen_stats=rtb_unseen_scr)
        return p_r > 0.0 if rtb_strict_scr else p_r >= 0.15

    raw.sort(
        key=lambda item: (
            0 if item[1].debuffed_hand else 1,
            0 if (_is_rtb_risk(item[0], item[1]) and state.hands_left > 1 and (protect_rtb_scr or item[1].min_score < remaining)) else 1,
            0 if (protect_ob_scr and item[1].resets_obelisk and state.hands_left > 1) else 1,
            item[1].expected_score,
            _tie_cycle(item[0], item[1]),
        ),
        reverse=True,
    )

    picked: List[Tuple[Tuple[int, ...], ScoreResult]] = []
    seen: set[Tuple[int, ...]] = set()
    seen_canon: set[Tuple[Tuple[int, ...], int]] = set()

    def _canon_key(idxs: Tuple[int, ...]) -> Tuple[Tuple[int, ...], int]:
        vis = tuple(i for i in idxs if not (hand[i].hidden and not hand[i].forced_selection and not hand[i].debuff))
        return (vis, len(idxs) - len(vis))

    def _push(cand: Optional[Tuple[Tuple[int, ...], ScoreResult]], *, bypass_canon: bool = False) -> None:
        if cand is not None and cand[0] not in seen:
            ck = _canon_key(cand[0])
            if (not bypass_canon) and ck in seen_canon:
                return
            seen.add(cand[0])
            seen_canon.add(ck)
            picked.append(cand)

    pushed_top = 0
    for c in raw:
        before_n = len(picked)
        _push(c)
        if len(picked) > before_n:
            pushed_top += 1
            if pushed_top >= 6:
                break

    live_tail = [c for c in raw if c[0] not in seen and not c[1].debuffed_hand]
    if hv_idxs_scr and picked and any(
        not pc[1].debuffed_hand
        and (
            ((hv_idxs_scr & set(pc[0])) and pc[1].min_score < remaining)
            or (bool(eoh_hv_idxs_scr) and bool(eoh_hv_idxs_scr & set(pc[0])))
        )
        for pc in picked[:3]
    ):
        top_hv_used = len(hv_idxs_scr & set(picked[0][0]))
        hold_all_hv = [c for c in live_tail if not (hv_idxs_scr & set(c[0])) and not _is_rtb_risk(c[0], c[1])]
        if hold_all_hv:
            _push(max(hold_all_hv, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
            hold_prim_hv = [c for c in hold_all_hv if c[1].hand_name == primary_hand]
            if hold_prim_hv:
                _push(max(hold_prim_hv, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
            if (
                picked[0][1].min_score < remaining
                and state.hands_left >= 2
                and not is_tooth
                and not is_serpent
                and not is_psychic
                and not state.has_joker("j_half")
            ):
                hold_cyc_hv = [c for c in hold_all_hv if len(c[0]) >= 3]
                if hold_cyc_hv:
                    _push(max(hold_cyc_hv, key=lambda c: (len(c[0]), _tie_cycle(c[0], c[1]), c[1].expected_score)))
        elif top_hv_used > 0:
            hold_fewer_hv = [c for c in live_tail if len(hv_idxs_scr & set(c[0])) < top_hv_used and not _is_rtb_risk(c[0], c[1])]
            if hold_fewer_hv:
                _push(max(hold_fewer_hv, key=lambda c: (-len(hv_idxs_scr & set(c[0])), c[1].expected_score, _tie_cycle(c[0], c[1]))))
    has_temp_heart_deb = (
        is_heart_hv
        and state.hands_left >= 2
        and any(
            j.debuff
            and not j.hidden
            and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
            for j in state.jokers
        )
    )
    heart_keep_idxs = {i for i in range(n) if keep_vals[i] >= 8.0}
    if (
        has_temp_heart_deb
        and heart_keep_idxs
        and picked
        and any(
            (heart_keep_idxs & set(pc[0]))
            and not pc[1].debuffed_hand
            and pc[1].min_score < remaining
            for pc in picked[:3]
        )
    ):
        heart_cands = [c for c in live_tail if not _is_rtb_risk(c[0], c[1])]
        if heart_cands:
            _push(
                max(
                    heart_cands,
                    key=lambda c: (
                        -sum(keep_vals[i] for i in c[0] if i in heart_keep_idxs),
                        c[1].expected_score,
                        _tie_cycle(c[0], c[1]),
                    ),
                )
            )
            heart_zero = [c for c in heart_cands if not (heart_keep_idxs & set(c[0]))]
            if heart_zero:
                if not state.has_joker("j_half"):
                    heart_cyc = [c for c in heart_zero if len(c[0]) >= 3]
                    if heart_cyc:
                        _push(
                            max(
                                heart_cyc,
                                key=lambda c: (
                                    len(c[0]),
                                    -sum(keep_vals[i] for i in c[0]),
                                    _tie_cycle(c[0], c[1]),
                                    c[1].expected_score,
                                ),
                            )
                        )
                heart_one = [c for c in heart_zero if len(c[0]) == 1]
                if heart_one:
                    _push(
                        max(
                            heart_one,
                            key=lambda c: (-keep_vals[c[0][0]], c[1].expected_score),
                        )
                    )
    div_htypes = (
        (primary_hand, "Pair", "High Card", "Flush", "Two Pair", "Three of a Kind")
        if protect_ob_scr
        else (primary_hand, "Pair", "High Card", "Flush", "Two Pair")
    )
    for htype in div_htypes:
        sub = [
            c for c in live_tail
            if c[1].hand_name == htype
            and not _is_rtb_risk(c[0], c[1])
            and not (protect_ob_scr and c[1].resets_obelisk)
        ]
        if sub:
            _push(max(sub, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
    if is_tooth or (is_hook_scr and not is_psychic):
        htypes_clean_t = (
            (primary_hand, "Pair", "Three of a Kind", "Two Pair", "High Card")
            if is_hook_scr
            else (primary_hand, "Pair", "Three of a Kind", "Two Pair")
        )
        for htype_t in htypes_clean_t:
            sub_clean_t = [
                c for c in live_tail
                if c[1].hand_name == htype_t
                and len(c[0]) == len(c[1].scoring_cards)
                and not _is_rtb_risk(c[0], c[1])
            ]
            if sub_clean_t:
                _push(max(sub_clean_t, key=lambda c: (c[1].expected_score, -len(c[0]))))
    is_eye_final_amp_scr = (
        state.effective_blind_active()
        and (state.blind.key == "bl_eye" or state.blind.name == "The Eye")
        and state.hands_left >= 2
        and (state.has_joker("j_acrobat") or state.has_joker("j_dusk"))
    )
    glass_idxs_scr = {i for i, c in enumerate(hand) if not c.hidden and not c.debuff and c.is_glass}
    if state.effective_blind_active() and (state.blind.key in ("bl_eye", "bl_arm") or state.blind.name in ("The Eye", "The Arm")):
        best_by_type: Dict[str, Tuple[Tuple[int, ...], ScoreResult]] = {}
        for cand_eye in live_tail:
            hn_e = cand_eye[1].hand_name
            prev_e = best_by_type.get(hn_e)
            if prev_e is None or (cand_eye[1].expected_score, _tie_cycle(cand_eye[0], cand_eye[1])) > (prev_e[1].expected_score, _tie_cycle(prev_e[0], prev_e[1])):
                best_by_type[hn_e] = cand_eye
        for cand_eye in best_by_type.values():
            _push(cand_eye)
        if is_eye_final_amp_scr and raw and not raw[0][1].debuffed_hand and raw[0][1].min_score < remaining:
            nuke_hn_e = raw[0][1].hand_name
            nuke_sc_ids_e = {id(c) for c in raw[0][1].scoring_cards}
            nuke_core_e = {i for i in raw[0][0] if id(hand[i]) in nuke_sc_ids_e}
            clean_eye_by_type: Dict[str, Tuple[int, float, float, Tuple[Tuple[int, ...], ScoreResult]]] = {}
            for cand_e in raw:
                if cand_e[1].debuffed_hand or cand_e[1].hand_name == nuke_hn_e:
                    continue
                if _is_rtb_risk(cand_e[0], cand_e[1]) or (protect_ob_scr and cand_e[1].resets_obelisk):
                    continue
                c_set_e = set(cand_e[0])
                if c_set_e & glass_idxs_scr:
                    continue
                no_nuke_ov = not (c_set_e & nuke_core_e)
                no_hv_ov = not (c_set_e & hv_idxs_scr)
                tier_e = 2 if (no_nuke_ov and no_hv_ov) else (1 if no_nuke_ov else 0)
                key_e = (tier_e, float(cand_e[1].expected_score), _tie_cycle(cand_e[0], cand_e[1]))
                prev_cl = clean_eye_by_type.get(cand_e[1].hand_name)
                if prev_cl is None or key_e > prev_cl[:3]:
                    clean_eye_by_type[cand_e[1].hand_name] = (key_e[0], key_e[1], key_e[2], cand_e)
            for _, _, _, cand_cl in clean_eye_by_type.values():
                _push(cand_cl)
    ox_screen = _ox_target_hand(state)
    if ox_screen and state.money >= 8:
        non_ox = [c for c in live_tail if c[1].hand_name != ox_screen]
        if non_ox:
            _push(max(non_ox, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
    if state.has_joker("j_photograph") or state.has_joker("j_triboulet"):
        pareid = state.has_joker("j_pareidolia")
        face_plays = [
            c for c in live_tail
            if c[1].hand_name in ("High Card", "Pair")
            and any(
                not hand[i].debuff
                and (
                    (is_mark_scr and hand[i].hidden)
                    or (not hand[i].hidden and hand[i].is_face(pareidolia=pareid))
                )
                for i in c[0]
            )
        ]
        if face_plays:
            _push(max(face_plays, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
            if state.has_joker("j_half"):
                face_short = [c for c in face_plays if len(c[0]) <= 3]
                if face_short:
                    _push(max(face_short, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
    if state.has_joker("j_hanging_chad"):
        chad_plays = [
            c for c in live_tail
            if any(
                not hand[i].hidden and not hand[i].debuff
                and (hand[i].is_glass or hand[i].edition == "polychrome" or hand[i].enhancement == "m_mult" or hand[i].is_face(pareidolia=pareid_scr))
                for i in c[0]
            )
        ]
        if chad_plays:
            _push(max(chad_plays, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
    if any(not c.hidden and not c.debuff and c.is_glass for c in hand):
        glass_plays = [c for c in live_tail if c[1].glass_count > 0]
        if glass_plays:
            _push(max(glass_plays, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
    if state.has_joker("j_half"):
        half_plays = [c for c in live_tail if len(c[0]) <= 3 and not _is_rtb_risk(c[0], c[1])]
        if half_plays:
            _push(max(half_plays, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
    if state.hands_left <= 1:
        reach_plays = [c for c in live_tail if c[1].max_score >= remaining]
        if reach_plays:
            _push(max(reach_plays, key=lambda c: (c[1].max_score, c[1].expected_score)))
            _push(max(reach_plays, key=lambda c: (c[1].expected_score, c[1].max_score)))
    if state.has_joker("j_card_sharp") and state.hands_left >= 2:
        cs_targets: List[str] = []
        for cs_hn in (primary_hand, "Pair", "High Card"):
            if cs_hn and cs_hn not in cs_targets:
                cs_targets.append(cs_hn)
        for cs_hn in cs_targets:
            hinfo_cs = state.hands.get(cs_hn)
            if hinfo_cs is None or hinfo_cs.played_this_round != 0:
                continue
            max_len_cs = 3 if cs_hn == "Pair" else (2 if cs_hn == "High Card" else 5)
            clean_cs = [
                c for c in live_tail
                if c[1].hand_name == cs_hn
                and len(c[0]) <= max_len_cs
                and c[1].glass_count == 0
                and not _is_rtb_risk(c[0], c[1])
            ]
            if clean_cs:
                pure_cs = [c for c in clean_cs if len(c[0]) == len(c[1].scoring_cards)]
                pool_cs = pure_cs if pure_cs else clean_cs
                _push(min(pool_cs, key=lambda c: (c[1].expected_score, len(c[0]))))
    if has_sq:
        sq_plays = [c for c in live_tail if len(c[0]) == 4 and not _is_rtb_risk(c[0], c[1])]
        if sq_plays:
            _push(max(sq_plays, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
    if has_bb:
        red_idxs_bb = {
            i for i, c in enumerate(hand)
            if not c.hidden and not (c.is_suit("Clubs", smeared=smeared, ignore_debuff=True) or c.is_suit("Spades", smeared=smeared, ignore_debuff=True))
        }
        if red_idxs_bb:
            bb_clear_plays = [c for c in live_tail if not (red_idxs_bb - set(c[0])) and not _is_rtb_risk(c[0], c[1])]
            if bb_clear_plays:
                _push(max(bb_clear_plays, key=lambda c: (c[1].expected_score, _tie_cycle(c[0], c[1]))))
            elif state.discards_left == 0 and state.hands_left >= 2:
                bb_dump_plays = [c for c in live_tail if len(red_idxs_bb & set(c[0])) >= 2 and not _is_rtb_risk(c[0], c[1])]
                if bb_dump_plays:
                    _push(max(bb_dump_plays, key=lambda c: (len(red_idxs_bb & set(c[0])), c[1].expected_score)))
    if is_fish_scr and state.discards_left == 0 and state.hands_left >= 2:
        short_fish_plays = [
            c for c in live_tail
            if len(c[0]) <= 2 and c[1].hand_name in (primary_hand, "Pair", "High Card") and not _is_rtb_risk(c[0], c[1])
        ]
        if short_fish_plays:
            _push(max(short_fish_plays, key=lambda c: (c[1].expected_score, -len(c[0]))))

    hid_idxs_scr = [i for i, c in enumerate(hand) if c.hidden and not c.debuff]
    if hid_idxs_scr:
        raw_h_lookup = {c[0]: c for c in raw}
        has_scaled_rtb_scr = any(
            not j.hidden and not j.debuff and j.key == "j_ride_the_bus" and float(j.ability.get("mult", 0.0) or 0.0) >= 4.0
            for j in state.jokers
        )
        kh_order = (1, 2, 3, 4, 5) if has_scaled_rtb_scr else (5, 4, 3, 2, 1)
        for kh in kh_order:
            if len(hid_idxs_scr) >= kh and (not is_psychic or kh == 5):
                cand_h_t = tuple(hid_idxs_scr[:kh])
                if cand_h_t in raw_h_lookup:
                    _push(raw_h_lookup[cand_h_t])

    if live_tail and not is_tooth and not is_serpent and not (is_fish_scr and fish_has_real_hand and state.discards_left == 0):
        _push(max(live_tail, key=lambda c: (_tie_cycle(c[0], c[1]), c[1].expected_score)))
        if (
            state.discards_left == 0
            and state.hands_left >= 2
            and not is_psychic
            and (
                (state.has_joker("j_photograph") and (state.has_joker("j_hanging_chad") or state.has_joker("j_sock_and_buskin")))
                or state.has_joker("j_triboulet")
            )
            and max(c[1].expected_score for c in live_tail) < remaining * 0.45
        ):
            face_dig_plays = [
                c for c in live_tail
                if len(c[0]) >= min(5, len(hand))
                and not any(hand[i].is_steel or (not is_ante8_boss_scr and hand[i].seal == "Blue") for i in c[0])
                and not _is_rtb_risk(c[0], c[1])
            ]
            if face_dig_plays:
                _push(max(face_dig_plays, key=lambda c: (len(c[0]), -sum(keep_vals[i] for i in c[0]), c[1].expected_score)))
    elif (
        live_tail
        and is_tooth
        and state.discards_left == 0
        and state.hands_left >= 2
        and max(c[1].expected_score for c in live_tail) < (remaining / max(1, state.hands_left)) * 0.65
    ):
        if (
            not is_psychic
            and (
                (state.has_joker("j_photograph") and (state.has_joker("j_hanging_chad") or state.has_joker("j_sock_and_buskin")))
                or state.has_joker("j_triboulet")
            )
        ):
            tooth_face_dig = [
                c for c in live_tail
                if len(c[0]) >= min(5, len(hand))
                and not any(hand[i].is_steel or (not is_ante8_boss_scr and hand[i].seal == "Blue") for i in c[0])
                and not _is_rtb_risk(c[0], c[1])
            ]
            if tooth_face_dig:
                _push(max(tooth_face_dig, key=lambda c: (len(c[0]), -sum(keep_vals[i] for i in c[0]), c[1].expected_score)))
        _push(
            max(
                live_tail,
                key=lambda c: (
                    min(5, len(c[0])),
                    -sum(keep_vals[i] + (0.0 if hand[i].hidden else hand[i].base_chips * 0.25) for i in c[0]),
                    c[1].expected_score,
                ),
            )
        )

    is_mouth = state.effective_blind_active() and (state.blind.key == "bl_mouth" or state.blind.name == "The Mouth")
    is_eye_scr = state.effective_blind_active() and (state.blind.key == "bl_eye" or state.blind.name == "The Eye")
    if (
        live_tail
        and state.discards_left == 0
        and state.hands_left >= 2
        and not is_psychic
        and not is_tooth
        and not is_serpent
        and not is_mouth
        and not is_eye_scr
        and not is_fish_scr
        and len(hand) >= 5
        and max((c[1].expected_score for c in raw if not c[1].debuffed_hand), default=0.0) < (remaining / max(1, state.hands_left)) * 0.35
    ):
        brick_5 = [
            c for c in raw
            if len(c[0]) == 5 and not c[1].debuffed_hand and not _is_rtb_risk(c[0], c[1])
        ]
        if brick_5:
            def _brick_dig_key(c: Tuple[Tuple[int, ...], ScoreResult]) -> Tuple[int, int, int, float, float]:
                idxs_b, res_b = c
                idxs_set_b = set(idxs_b)
                sc_ids_b = {id(card) for card in res_b.scoring_cards}
                sb_cnt = sum(1 for i in idxs_b if not hand[i].hidden and (hand[i].is_steel or (not is_ante8_boss_scr and hand[i].seal == "Blue")))
                broken_pair = sum(
                    1 for i in idxs_b
                    if not hand[i].hidden
                    and not hand[i].debuff
                    and not hand[i].is_stone
                    and rank_cnt[hand[i].rank_id] >= 2
                    and (
                        id(hand[i]) not in sc_ids_b
                        or any(
                            j not in idxs_set_b
                            and not hand[j].hidden
                            and not hand[j].debuff
                            and not hand[j].is_stone
                            and hand[j].rank_id == hand[i].rank_id
                            for j in range(n)
                        )
                    )
                )
                return (
                    0 if (protect_ob_scr and res_b.resets_obelisk) else 1,
                    -sb_cnt,
                    -broken_pair,
                    -sum(keep_vals[i] for i in idxs_b),
                    res_b.expected_score,
                )

            _push(max(brick_5, key=_brick_dig_key))

    mouth_flush_locked = is_mouth and state.blind.only_hand == "Flush"
    anc_suit_play = str((state.targets or {}).get("ancient_suit") or "") if state.has_joker("j_ancient") else ""
    tooth_desp_flush_ok = (
        is_tooth
        and state.discards_left == 0
        and state.hands_left >= 2
        and (
            int(state.money) >= 5
            or (bool(live_tail) and max(c[1].expected_score for c in live_tail) < (remaining / max(1, state.hands_left)) * 0.45)
        )
    )
    flush_cycle_ok = (
        state.hands_left >= 2
        and (not is_tooth or tooth_desp_flush_ok)
        and not is_serpent
        and not (is_fish_scr and state.discards_left == 0)
        and (
            mouth_flush_locked
            or (
                not is_mouth
                and not is_psychic
                and (
                    state.ante <= 2
                    or (
                        state.discards_left == 0
                        and (
                            primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                            or state.has_joker("j_ancient")
                            or state.has_joker("j_tribe")
                            or state.has_joker("j_onyx_agate")
                            or state.has_joker("j_bloodstone")
                        )
                    )
                )
            )
        )
    )
    if flush_cycle_ok:
        raw_map = (
            {idxs: (idxs, res) for idxs, res in raw}
            if mouth_flush_locked
            else {idxs: (idxs, res) for idxs, res in raw if not res.debuffed_hand}
        )
        deb_suit_early = state.blind.debuff.get("suit") if state.effective_blind_active() else None
        forced_play_idxs = {i for i, c in enumerate(hand) if c.forced_selection}
        for suit_e in ("Spades", "Hearts", "Clubs", "Diamonds"):
            if suit_e == deb_suit_early:
                continue
            s_idxs = [i for i, c in enumerate(hand) if not c.hidden and not c.debuff and c.is_suit(suit_e, smeared=smeared, ignore_debuff=True)]
            min_s_keep = (
                3
                if (
                    mouth_flush_locked
                    or (
                        state.discards_left == 0
                        and (
                            suit_e == anc_suit_play
                            or primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                            or state.has_joker("j_tribe")
                        )
                    )
                )
                else 4
            )
            if min_s_keep <= len(s_idxs) <= 4:
                s_keep = set(s_idxs)
                off_pool = sorted(
                    [i for i in range(n) if i not in s_keep and i not in forced_play_idxs],
                    key=lambda i: keep_vals[i] + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.2),
                )
                off_e = (list(forced_play_idxs) + off_pool)[:5]
                if off_e and (not is_psychic or len(off_e) == 5):
                    t_off = tuple(sorted(set(off_e)))
                    if t_off in raw_map:
                        _push(raw_map[t_off])
                if not is_psychic and len(off_pool) >= 4 and not forced_play_idxs:
                    t_off3 = tuple(sorted(off_pool[:3]))
                    if t_off3 in raw_map:
                        _push(raw_map[t_off3])

    mouth_straight_locked = is_mouth and state.blind.only_hand in ("Straight", "Straight Flush")
    is_straight_cyc_build = (
        primary_hand in ("Straight", "Straight Flush")
        or any(
            state.has_joker(jk)
            for jk in ("j_order", "j_runner", "j_shortcut", "j_four_fingers", "j_crazy", "j_devious", "j_superposition")
        )
    )
    straight_cycle_ok = (
        state.hands_left >= 2
        and (not is_tooth or tooth_desp_flush_ok)
        and not is_serpent
        and not (is_fish_scr and state.discards_left == 0)
        and (
            mouth_straight_locked
            or (
                not is_mouth
                and not is_psychic
                and (
                    (state.ante <= 2 and len(state.jokers) <= 1)
                    or (state.discards_left == 0 and is_straight_cyc_build)
                )
            )
        )
    )
    if straight_cycle_ok:
        raw_str_map = (
            {idxs: (idxs, res) for idxs, res in raw}
            if mouth_straight_locked
            else {idxs: (idxs, res) for idxs, res in raw if not res.debuffed_hand}
        )
        forced_play_idxs_s = {i for i, c in enumerate(hand) if c.forced_selection}
        req_w = 3 if state.has_joker("j_four_fingers") else 4
        win_len_w = req_w + 1
        str_cyc_best: Dict[Tuple[int, ...], Tuple[int, int, int]] = {}
        hand_str_order = sorted(
            enumerate(hand),
            key=lambda ic: (1 if ic[1].debuff else 0, -keep_vals[ic[0]], -ic[1].bonus_chips),
        )

        def _record_str_keep(keep_w: set[int], open_ended_bonus: int) -> None:
            off_pool_w = sorted(
                [i for i in range(n) if i not in keep_w and i not in forced_play_idxs_s],
                key=lambda i: keep_vals[i] + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.2),
            )
            off_w = (list(forced_play_idxs_s) + off_pool_w)[:5]
            if off_w and (not is_psychic or len(off_w) == 5):
                t_off_w = tuple(sorted(set(off_w)))
                if t_off_w in raw_str_map:
                    sc_w = (
                        sum(1 for i in keep_w if not hand[i].debuff),
                        open_ended_bonus,
                        sum(hand[i].base_chips for i in keep_w),
                    )
                    prev_sc = str_cyc_best.get(t_off_w)
                    if prev_sc is None or sc_w > prev_sc:
                        str_cyc_best[t_off_w] = sc_w

        wheel_win = {14} | set(range(2, win_len_w + 1))
        for low_r in range(2, 16 - win_len_w):
            for is_wheel_w, win_r in (
                (False, set(range(low_r, low_r + win_len_w))),
                (True, wheel_win if low_r == 2 else set()),
            ):
                if not win_r:
                    continue
                used_w: set[int] = set()
                keep_w: set[int] = set()
                for i, c in hand_str_order:
                    if i in forced_play_idxs_s or c.hidden or c.is_stone:
                        continue
                    if c.rank_id in win_r and c.rank_id not in used_w:
                        used_w.add(c.rank_id)
                        keep_w.add(i)
                if len(keep_w) == req_w:
                    oe_b = 1 if (not is_wheel_w and (max(used_w) - min(used_w) == req_w - 1) and max(used_w) <= 13) else 0
                    _record_str_keep(keep_w, oe_b)

        if state.has_joker("j_shortcut"):
            best_by_r_sc: Dict[int, int] = {}
            for i, c in hand_str_order:
                if i in forced_play_idxs_s or c.hidden or c.is_stone:
                    continue
                if 2 <= c.rank_id <= 14 and c.rank_id not in best_by_r_sc:
                    best_by_r_sc[c.rank_id] = i
            ranks_hi_sc = sorted(best_by_r_sc.keys())
            seq_lists_sc: List[List[int]] = [ranks_hi_sc]
            if 14 in best_by_r_sc:
                seq_lists_sc.append([1] + [r for r in ranks_hi_sc if r != 14])
            for seq_sc in seq_lists_sc:
                if len(seq_sc) < req_w:
                    continue
                run_start = 0
                for idx_sc in range(1, len(seq_sc) + 1):
                    if idx_sc == len(seq_sc) or (seq_sc[idx_sc] - seq_sc[idx_sc - 1]) > 2:
                        chain = seq_sc[run_start:idx_sc]
                        if len(chain) == req_w:
                            keep_sc = {best_by_r_sc[14 if r == 1 else r] for r in chain}
                            oe_sc = 1 if (chain[0] >= 2 and chain[-1] <= 13) else 0
                            _record_str_keep(keep_sc, oe_sc)
                        run_start = idx_sc

        max_str_push = 2 if state.discards_left == 0 else 1
        for t_off_w, _ in sorted(str_cyc_best.items(), key=lambda kv: kv[1], reverse=True)[:max_str_push]:
            _push(raw_str_map[t_off_w])

    mouth_rank_locked = is_mouth and state.blind.only_hand in ("Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind")
    if mouth_rank_locked and state.discards_left == 0 and state.hands_left >= 2 and not is_psychic:
        raw_mr_map = {idxs: (idxs, res) for idxs, res in raw}
        forced_mr = {i for i, c in enumerate(hand) if c.forced_selection}
        rk_grps_mr: Dict[int, List[int]] = {}
        for i, c in enumerate(hand):
            if not c.hidden and not c.is_stone and i not in forced_mr:
                rk_grps_mr.setdefault(c.rank_id, []).append(i)
        top_grps_mr = sorted((g for g in rk_grps_mr.values() if len(g) >= 2), key=lambda g: (len(g), sum(1 for x in g if not hand[x].debuff), hand[g[0]].rank_id), reverse=True)
        keep_mr: set[int] = set()
        if top_grps_mr:
            keep_mr.update(top_grps_mr[0])
            if state.blind.only_hand in ("Two Pair", "Full House") and len(top_grps_mr) >= 2:
                keep_mr.update(top_grps_mr[1])
        off_mr = sorted(
            [i for i in range(n) if i not in keep_mr and i not in forced_mr],
            key=lambda i: keep_vals[i] + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.2),
        )
        cyc_mr = (list(forced_mr) + off_mr)[:5]
        if cyc_mr:
            _push(raw_mr_map.get(tuple(sorted(set(cyc_mr)))))

    if (
        state.has_joker("j_blackboard")
        and state.discards_left == 0
        and state.hands_left >= 2
        and not is_mouth
        and not is_tooth
        and not is_serpent
        and not (is_fish_scr and state.discards_left == 0)
    ):
        red_idxs_bb = [
            i for i, c in enumerate(hand)
            if not c.hidden and not (c.is_suit("Clubs", smeared=smeared, ignore_debuff=True) or c.is_suit("Spades", smeared=smeared, ignore_debuff=True))
        ]
        if 1 <= len(red_idxs_bb) <= 5:
            forced_bb = {i for i, c in enumerate(hand) if c.forced_selection}
            bb_play = list(sorted(set(red_idxs_bb) | forced_bb))
            if is_psychic and len(bb_play) < 5:
                blk_pad = sorted(
                    [i for i in range(n) if i not in bb_play],
                    key=lambda i: keep_vals[i] + hand[i].base_chips * 0.2,
                )
                bb_play = sorted((bb_play + blk_pad)[:5])
            if 1 <= len(bb_play) <= 5:
                t_bb = tuple(bb_play)
                raw_bb_map = {idxs: (idxs, res) for idxs, res in raw if not res.debuffed_hand}
                if t_bb in raw_bb_map:
                    _push(raw_bb_map[t_bb])

    lethal_tail = [c for c in live_tail if c[1].min_score >= remaining]
    if lethal_tail:
        ox_h = _ox_target_hand(state)
        ox_penalize = bool(ox_h and state.money > 0 and not (state.has_joker("j_vagabond") and state.money <= 6))

        def _lt_eoh(x: Tuple[Tuple[int, ...], ScoreResult]) -> Tuple[int, int]:
            if is_ante8_boss_scr:
                return (0, 0)
            xs = set(x[0])
            hb = sum(
                1 for i in range(n)
                if i not in xs and not hand[i].hidden and not hand[i].debuff and hand[i].seal == "Blue" and c_slots_scr > 0
            )
            hg = sum(
                1 for i in range(n)
                if i not in xs and not hand[i].hidden and not hand[i].debuff and hand[i].is_gold
            )
            return (hb, hg)

        def _lt_key(x: Tuple[Tuple[int, ...], ScoreResult]) -> Tuple[int, int, int, int, int, int, float]:
            hb, hg = _lt_eoh(x)
            prim_blue = 1 if (not is_ante8_boss_scr and not protect_ob_scr and x[1].hand_name == primary_hand and hb > 0) else 0
            return (
                0 if (protect_ob_scr and x[1].resets_obelisk) else 1,
                0 if (protect_rtb_scr and _is_rtb_risk(x[0], x[1])) else 1,
                0 if (ox_penalize and x[1].hand_name == ox_h) else 1,
                hb + hg,
                prim_blue,
                -x[1].glass_count,
                x[1].expected_score,
            )

        lt_sorted = sorted(lethal_tail, key=_lt_key, reverse=True)
        for c in lt_sorted[:3]:
            _push(c)
        if not is_ante8_boss_scr and not protect_ob_scr and c_slots_scr > 0:
            prim_blue_lt = [
                c for c in lt_sorted[3:]
                if c[1].hand_name == primary_hand
                and not (ox_penalize and c[1].hand_name == ox_h)
                and not (protect_rtb_scr and _is_rtb_risk(c[0], c[1]))
                and _lt_eoh(c)[0] > 0
            ]
            if prim_blue_lt:
                _push(prim_blue_lt[0])

    todo_h = state.get_todo_hand() if state.has_joker("j_todo_list") else None
    low_live = [c for c in reversed(live_tail) if not _is_rtb_risk(c[0], c[1]) and not c[1].resets_obelisk and c[1].glass_count == 0]
    if low_live:
        low_1 = next((c for c in low_live if len(c[0]) == 1 and keep_vals[c[0][0]] < 8.0), None)
        _push(low_1 or low_live[0])
        if has_sq:
            _push(next((c for c in low_live if len(c[0]) == 4 and all(keep_vals[i] < 10.0 for i in c[0])), None))
        if state.has_joker("j_trousers"):
            _push(next((c for c in low_live if c[1].hand_name == "Two Pair"), None))
        if state.has_joker("j_wee"):
            wee_cands = [
                c for c in low_live
                if any(not hand[i].hidden and not hand[i].is_stone and hand[i].rank_id == 2 for i in c[0])
            ]
            if wee_cands:
                _push(
                    max(
                        wee_cands,
                        key=lambda c: (
                            sum(1 for i in c[0] if not hand[i].hidden and not hand[i].is_stone and hand[i].rank_id == 2),
                            -c[1].expected_score,
                        ),
                    )
                )
        if state.has_joker("j_runner"):
            _push(next((c for c in low_live if c[1].hand_name == "Straight"), None))
        if state.has_joker("j_midas_mask"):
            pareid_m = state.has_joker("j_pareidolia")
            _push(next((c for c in low_live if any(not hand[i].hidden and hand[i].enhancement == "none" and hand[i].is_face(pareidolia=pareid_m) for i in c[0])), None))
        if todo_h:
            _push(next((c for c in low_live if c[1].hand_name == todo_h), None))
    if state.hands_played == 0 and state.has_joker("j_dna"):
        dna_cands = [c for c in live_tail if len(c[0]) == 1 and not hand[c[0][0]].hidden]
        if dna_cands:
            _push(max(dna_cands, key=lambda c: (keep_vals[c[0][0]], hand[c[0][0]].base_chips)))
    if state.hands_played == 0 and state.has_joker("j_sixth_sense"):
        six_cands = [c for c in low_live if len(c[0]) == 1 and not hand[c[0][0]].hidden and not hand[c[0][0]].is_stone and hand[c[0][0]].rank_id == 6]
        if six_cands:
            _push(min(six_cands, key=lambda c: keep_vals[c[0][0]]))
    hidden_idxs = [i for i, c in enumerate(hand) if c.hidden]
    if len(hidden_idxs) >= 1 and not is_psychic:
        raw_map_hid = {idxs: (idxs, res) for idxs, res in raw}
        if len(hidden_idxs) >= 2:
            for k_sz in (5, 4, 3, 2):
                if len(hidden_idxs) >= k_sz:
                    _push(raw_map_hid.get(tuple(sorted(hidden_idxs[:k_sz]))))
            if is_mark_scr:
                for k_sz in (4, 3, 2):
                    if len(hidden_idxs) > k_sz:
                        _push(raw_map_hid.get(tuple(sorted(hidden_idxs[-k_sz:]))), bypass_canon=True)
        if (
            state.discards_left == 0
            and len(hidden_idxs) < 5
            and len(hand) >= 3
            and not is_tooth
            and not is_serpent
            and not (is_fish_scr and fish_has_real_hand)
        ):
            vis_fill = sorted(
                [i for i in range(n) if not hand[i].hidden and keep_vals[i] < 6.0],
                key=lambda i: (1 if rank_cnt[hand[i].rank_id] >= 2 else 0, keep_vals[i] + hand[i].base_chips * 0.2),
            )
            pref_sz = 3 if state.has_joker("j_half") else (4 if has_sq else min(5, len(hand)))
            combo_pref = tuple(sorted((hidden_idxs + vis_fill)[:pref_sz]))
            if len(combo_pref) >= 3:
                _push(raw_map_hid.get(combo_pref))
            if pref_sz < min(5, len(hand)):
                combo5 = tuple(sorted((hidden_idxs + vis_fill)[:min(5, len(hand))]))
                if len(combo5) >= 4:
                    _push(raw_map_hid.get(combo5))
    elif is_psychic and len(hidden_idxs) >= 2 and len(hand) >= 5:
        raw_map_hid = {idxs: (idxs, res) for idxs, res in raw}
        vis_fill = sorted([i for i in range(n) if not hand[i].hidden], key=lambda i: keep_vals[i] + hand[i].base_chips * 0.2)
        combo5 = tuple(sorted((hidden_idxs + vis_fill)[:5]))
        _push(raw_map_hid.get(combo5))
    for c in live_tail:
        if len(picked) >= 18:
            break
        idxs, res = c
        if (
            (todo_h and res.hand_name == todo_h)
            or (len(idxs) == 4 and has_sq)
            or (res.before_mult_gain > 0 or res.before_chips_gain > 0 or res.expected_dollars > 0)
        ):
            _push(c)

    target_rem_opt = remaining if remaining > 0.0 else None
    out: List[Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]] = []
    for idxs, _ in picked:
        played = [hand[i] for i in idxs]
        held = [hand[i] for i in range(n) if i not in idxs]
        if acorn_hidden:
            opt_cards, _, opt_res = optimize_play_and_joker_order(
                state, played, held, fixed_joker_order=True, target_remaining=target_rem_opt
            )
            opt_j_order = None
        else:
            opt_cards, opt_j_order, opt_res = optimize_play_and_joker_order(
                state, played, held, target_remaining=target_rem_opt
            )
        out.append((idxs, opt_cards, opt_j_order, opt_res))
    eye_order_active = (
        is_eye_final_amp_scr
        and bool(out)
        and not any(not item[3].debuffed_hand and item[3].min_score >= remaining for item in out)
    )
    top_eye_idxs: Optional[Tuple[int, ...]] = None
    top_eye_hn: Optional[str] = None
    top_eye_core: set[int] = set()
    if eye_order_active:
        live_out_eye = [
            item for item in out
            if not item[3].debuffed_hand
            and not (_is_rtb_risk(item[0], item[3]) and state.hands_left > 1 and (protect_rtb_scr or item[3].min_score < remaining))
            and not (protect_ob_scr and item[3].resets_obelisk and state.hands_left > 1)
        ]
        if live_out_eye:
            top_eye_item = max(live_out_eye, key=lambda item: (item[3].expected_score, _tie_cycle(item[0], item[3])))
            if primary_hand:
                prim_eye_cands = [item for item in live_out_eye if item[3].hand_name == primary_hand]
                if prim_eye_cands:
                    best_prim_eye = max(prim_eye_cands, key=lambda item: (item[3].expected_score, _tie_cycle(item[0], item[3])))
                    if best_prim_eye[3].expected_score >= top_eye_item[3].expected_score * 0.85:
                        top_eye_item = best_prim_eye
            top_eye_idxs = top_eye_item[0]
            top_eye_hn = top_eye_item[3].hand_name
            top_eye_sc_ids = {id(c) for c in top_eye_item[3].scoring_cards}
            top_eye_core = {i for i in top_eye_idxs if id(hand[i]) in top_eye_sc_ids}

    def _eye_out_prio(item: Tuple[Tuple[int, ...], List[PlayingCard], Optional[List[int]], ScoreResult]) -> int:
        if top_eye_idxs is None or item[3].debuffed_hand:
            return 0
        if item[0] == top_eye_idxs:
            return 3
        if item[3].hand_name != top_eye_hn:
            iset = set(item[0])
            if not (iset & glass_idxs_scr) and not (iset & top_eye_core):
                return 2
            if not (iset & glass_idxs_scr):
                return 1
        return 0

    out.sort(
        key=lambda item: (
            0 if item[3].debuffed_hand else 1,
            0 if (_is_rtb_risk(item[0], item[3]) and state.hands_left > 1 and (protect_rtb_scr or item[3].min_score < remaining)) else 1,
            0 if (protect_ob_scr and item[3].resets_obelisk and state.hands_left > 1) else 1,
            _eye_out_prio(item),
            item[3].expected_score,
            _tie_cycle(item[0], item[3]),
        ),
        reverse=True,
    )
    return out


def _candidate_discards(state: GameState, primary_hand: Optional[str] = None) -> List[Tuple[int, ...]]:
    """Generate archetype-aware discard subsets without breaking made Pairs for phantom 3-flushes."""
    hand = state.hand
    n = len(hand)
    if n == 0:
        return []
    if primary_hand is None:
        primary_hand, _ = infer_primary_hand_and_suit(state)
    c_slots_rem_d = _consumable_slots_rem(state)
    is_ante8_boss_d = state.ante >= 8 and bool(state.blind.boss)

    forced = [i for i, c in enumerate(hand) if c.forced_selection]
    forced_set = set(forced)
    has_trading = state.has_joker("j_trading") and state.discards_used == 0
    is_trophy_forced = False
    if len(forced) == 1:
        fc_f = hand[forced[0]]
        is_trophy_forced = (
            fc_f.seal is not None
            or fc_f.edition is not None
            or fc_f.is_steel
            or fc_f.is_gold
            or (fc_f.is_glass and not state.has_joker("j_glass"))
        )
    max_d = min(5, n)
    cands: List[Tuple[int, ...]] = []
    seen: set[Tuple[int, ...]] = set()

    def add_cand(idxs: Sequence[int]) -> None:
        non_forced: List[int] = []
        seen_nf: set[int] = set()
        for i in idxs:
            if i not in forced_set and i not in seen_nf:
                seen_nf.add(i)
                non_forced.append(i)
        avail_d = max(0, max_d - len(forced))
        s = sorted(non_forced[:avail_d] + forced)
        if has_trading and len(s) == 1 and len(forced) == 1 and s[0] == forced[0] and is_trophy_forced:
            return
        if 1 <= len(s) <= max_d:
            t = tuple(s)
            if t not in seen:
                seen.add(t)
                cands.append(t)

    # 1. Hidden / debuffed card clearing
    hidden_idxs = [i for i, c in enumerate(hand) if c.hidden]
    is_mark = state.effective_blind_active() and (state.blind.key == "bl_mark" or state.blind.name == "The Mark")
    is_fish = state.effective_blind_active() and (state.blind.key == "bl_fish" or state.blind.name == "The Fish")
    mark_syn_disc = _has_live_mark_face_synergy(state) if is_mark else False
    keep_vals_disc = [_keep_value(c, state, mark_face_synergy=mark_syn_disc) for c in hand]
    hold_hidden_faces = is_mark and (
        state.has_joker("j_baron")
        or state.has_joker("j_shoot_the_moon")
        or state.has_joker("j_photograph")
        or state.has_joker("j_triboulet")
    )
    if hidden_idxs and not hold_hidden_faces:
        add_cand(hidden_idxs[:max_d])
        if is_fish and len(hidden_idxs) > max_d:
            add_cand(hidden_idxs[-max_d:])
        if (is_fish or is_mark) and len(hidden_idxs) < max_d:
            rc_fish_d = Counter(c.rank_id for c in hand if not c.hidden and not c.debuff and not c.is_stone)
            vis_trash_fish = sorted(
                [i for i in range(n) if not hand[i].hidden and keep_vals_disc[i] < 6.0],
                key=lambda i: (
                    1 if (not hand[i].debuff and not hand[i].is_stone and rc_fish_d[hand[i].rank_id] >= 2) else 0,
                    keep_vals_disc[i] + hand[i].base_chips * 0.25,
                ),
            )
            add_cand((hidden_idxs + vis_trash_fish)[:max_d])
            if is_fish:
                pareid_fish_d = state.has_joker("j_pareidolia")
                smeared_fish_d = state.has_joker("j_smeared")
                anc_suit_fish_d = str((state.targets or {}).get("ancient_suit") or "") if state.has_joker("j_ancient") else ""
                has_face_syn_fish = (
                    state.has_joker("j_photograph")
                    or state.has_joker("j_triboulet")
                    or state.has_joker("j_sock_and_buskin")
                )
                has_baron_fish = state.has_joker("j_baron")
                has_stm_fish = state.has_joker("j_shoot_the_moon")
                def _is_fish_pad_prot(idx_fp: int) -> bool:
                    cfp = hand[idx_fp]
                    if cfp.debuff:
                        return False
                    if cfp.is_steel or cfp.is_glass or (not is_ante8_boss_d and cfp.seal == "Blue" and c_slots_rem_d > 0):
                        return True
                    if not cfp.is_stone and ((has_baron_fish and cfp.rank_id == 13) or (has_stm_fish and cfp.rank_id == 12)):
                        return True
                    if anc_suit_fish_d and cfp.is_suit(anc_suit_fish_d, smeared=smeared_fish_d):
                        return True
                    if has_face_syn_fish and not cfp.is_stone and cfp.is_face(pareidolia=pareid_fish_d):
                        return True
                    return False
                vis_broad_fish = sorted(
                    [i for i in range(n) if not hand[i].hidden and not _is_fish_pad_prot(i)],
                    key=lambda i: (
                        1 if (not hand[i].debuff and not hand[i].is_stone and rc_fish_d[hand[i].rank_id] >= 2) else 0,
                        keep_vals_disc[i] + (0.0 if hand[i].debuff else hand[i].base_chips * 0.25),
                    ),
                )
                if vis_broad_fish:
                    add_cand((hidden_idxs + vis_broad_fish)[:max_d])
                if has_face_syn_fish and not any(
                    not c.hidden and not c.debuff and not c.is_stone and c.is_face(pareidolia=pareid_fish_d)
                    for c in hand
                ):
                    vis_non_face_fish = sorted(
                        [
                            i for i in range(n)
                            if not hand[i].hidden
                            and not (
                                not hand[i].debuff
                                and (hand[i].is_steel or hand[i].is_glass or (not is_ante8_boss_d and hand[i].seal == "Blue" and c_slots_rem_d > 0))
                            )
                        ],
                        key=lambda i: keep_vals_disc[i] + (0.0 if hand[i].debuff else hand[i].base_chips * 0.25),
                    )
                    if vis_non_face_fish:
                        add_cand((hidden_idxs + vis_non_face_fish)[:max_d])
                is_fl_syn_fish = (
                    primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
                    or state.has_joker("j_tribe")
                    or state.has_joker("j_ancient")
                    or state.has_joker("j_bloodstone")
                    or state.has_joker("j_onyx_agate")
                    or state.has_joker("j_arrowhead")
                )
                if is_fl_syn_fish:
                    deb_s_fish = state.blind.debuff.get("suit") if state.effective_blind_active() else None
                    best_s_fish = max(
                        ("Spades", "Hearts", "Clubs", "Diamonds"),
                        key=lambda s: (
                            0 if s == deb_s_fish else 1,
                            1 if (anc_suit_fish_d and s == anc_suit_fish_d) else 0,
                            sum(1 for c in hand if not c.hidden and not c.debuff and c.is_suit(s, smeared=smeared_fish_d, ignore_debuff=True)),
                        ),
                    )
                    off_s_fish = sorted(
                        [
                            i for i in range(n)
                            if not hand[i].hidden
                            and not hand[i].is_suit(best_s_fish, smeared=smeared_fish_d, ignore_debuff=True)
                            and not _is_fish_pad_prot(i)
                        ],
                        key=lambda i: keep_vals_disc[i] + (0.0 if hand[i].debuff else hand[i].base_chips * 0.25),
                    )
                    if off_s_fish:
                        add_cand((hidden_idxs + off_s_fish)[:max_d])
    if is_mark and hidden_idxs:
        vis_weak = sorted(
            [i for i in range(n) if not hand[i].hidden],
            key=lambda i: keep_vals_disc[i] + hand[i].base_chips * 0.25,
        )
        if vis_weak:
            add_cand(vis_weak[:max_d])

    debuffed_idxs = [i for i, c in enumerate(hand) if not c.hidden and c.debuff]
    if debuffed_idxs:
        add_cand(debuffed_idxs[:max_d])

    # 2. Targeted value discards (Purple Seal, Mail-In Rebate, Hit the Road, Castle, Faceless, Trading Card, The Serpent)
    is_serpent_d = state.effective_blind_active() and (
        state.blind.key == "bl_serpent" or state.blind.name == "The Serpent"
    )
    mail_rank = state.targets.get("mail_rank") if state.has_joker("j_mail") else None
    castle_suit_d = str((state.targets or {}).get("castle_suit") or "") if state.has_joker("j_castle") else ""
    purple_idxs_d: List[int] = []
    mail_idxs_d: List[int] = []
    for i, c in enumerate(hand):
        is_live_purple_d = (c_slots_rem_d > 0 and not c.hidden and not c.debuff and c.seal == "Purple")
        is_live_mail_d = bool(mail_rank and not c.hidden and not c.debuff and not c.is_stone and c.rank == mail_rank)
        if is_live_purple_d or is_live_mail_d:
            add_cand([i])
        if is_live_purple_d:
            purple_idxs_d.append(i)
        if is_live_mail_d:
            mail_idxs_d.append(i)
    if len(purple_idxs_d) >= 2 and c_slots_rem_d >= 2:
        add_cand(purple_idxs_d[: min(max_d, c_slots_rem_d)])
    if len(mail_idxs_d) >= 2:
        add_cand(mail_idxs_d[:max_d])
    if purple_idxs_d and mail_idxs_d:
        add_cand((purple_idxs_d[:c_slots_rem_d] + mail_idxs_d)[:max_d])
    if state.has_joker("j_hit_the_road"):
        jack_idxs_d = [
            i for i, c in enumerate(hand)
            if not c.hidden and not c.debuff and not c.is_stone and c.rank_id == 11 and keep_vals_disc[i] < 12.0
        ]
        if jack_idxs_d:
            add_cand(jack_idxs_d[:max_d])
    smeared = state.has_joker("j_smeared")
    if castle_suit_d:
        castle_idxs_d = [
            i for i, c in enumerate(hand)
            if not c.hidden and not c.debuff and c.is_suit(castle_suit_d, smeared=smeared) and keep_vals_disc[i] < 8.0
        ]
        if castle_idxs_d:
            castle_idxs_d.sort(key=lambda i: keep_vals_disc[i] + hand[i].base_chips * 0.25)
            add_cand(castle_idxs_d[:max_d])
    if state.has_joker("j_faceless"):
        pareid_d = state.has_joker("j_pareidolia")
        face_idxs_d = sorted(
            [
                i for i, c in enumerate(hand)
                if not c.hidden and c.is_face(pareidolia=pareid_d, ignore_debuff=True) and keep_vals_disc[i] < 10.0
            ],
            key=lambda i: keep_vals_disc[i] + (0.0 if hand[i].debuff else hand[i].base_chips * 0.25),
        )
        if len(face_idxs_d) >= 3:
            add_cand(face_idxs_d[:3])
            if len(face_idxs_d) >= 4:
                add_cand(face_idxs_d[:max_d])
    weak_single_order = sorted(
        range(n),
        key=lambda i: keep_vals_disc[i] + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.25),
    )
    weakest_single = weak_single_order[0]
    if has_trading or n <= 5 or is_serpent_d:
        add_cand([weakest_single])
        if is_serpent_d and len(weak_single_order) >= 2:
            add_cand([weak_single_order[1]])
    if len(forced) == 1:
        add_cand([forced[0]])

    # 3. Blackboard red-suit purge
    anc_suit_bb = str((state.targets or {}).get("ancient_suit") or "") if state.has_joker("j_ancient") else ""
    if state.has_joker("j_blackboard"):
        reds = [
            i for i, c in enumerate(hand)
            if not c.hidden
            and not (c.is_suit("Clubs", smeared=smeared, ignore_debuff=True) or c.is_suit("Spades", smeared=smeared, ignore_debuff=True))
            and not (anc_suit_bb and c.is_suit(anc_suit_bb, smeared=smeared, ignore_debuff=True))
        ]
        if 1 <= len(reds) <= max_d:
            add_cand(reds)
        elif len(reds) > max_d:
            reds.sort(key=lambda i: _keep_value(hand[i], state) + hand[i].base_chips * 0.25)
            add_cand(reds[:max_d])

    # 4. Pair / Trips preservation
    rank_counts: Dict[int, List[int]] = {}
    semi_live_rank_counts: Dict[int, List[int]] = {}
    for i, c in enumerate(hand):
        if not c.hidden and not c.is_stone:
            rank_counts.setdefault(c.rank_id, []).append(i)
    for rid, r_list in rank_counts.items():
        if len(r_list) >= 2 and (any(not hand[idx].debuff for idx in r_list) or len(state.jokers) >= 1):
            semi_live_rank_counts[rid] = r_list
    pair_source = semi_live_rank_counts if semi_live_rank_counts else rank_counts
    all_paired_idxs: set[int] = set()
    for r_idxs in pair_source.values():
        if len(r_idxs) >= 2:
            all_paired_idxs.update(r_idxs)

    if state.has_joker("j_blackboard") and all_paired_idxs:
        reds_non_paired = [
            i for i, c in enumerate(hand)
            if i not in all_paired_idxs
            and not c.hidden
            and not (c.is_suit("Clubs", smeared=smeared, ignore_debuff=True) or c.is_suit("Spades", smeared=smeared, ignore_debuff=True))
            and not (anc_suit_bb and c.is_suit(anc_suit_bb, smeared=smeared, ignore_debuff=True))
        ]
        if 1 <= len(reds_non_paired) <= max_d:
            add_cand(reds_non_paired)
        elif len(reds_non_paired) > max_d:
            reds_non_paired.sort(key=lambda i: _keep_value(hand[i], state) + hand[i].base_chips * 0.25)
            add_cand(reds_non_paired[:max_d])
    if (
        state.hands_left == 1
        and state.discards_left == 1
        and state.has_joker("j_mystic_summit")
        and all_paired_idxs
    ):
        non_p_ms = sorted(
            [i for i in range(n) if i not in all_paired_idxs],
            key=lambda i: _keep_value(hand[i], state) + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.2),
        )
        if non_p_ms:
            add_cand([non_p_ms[0]])

    def _group_has_sd_d(grp_idxs: Sequence[int]) -> bool:
        live_g = [idx_g for idx_g in grp_idxs if not hand[idx_g].hidden and not hand[idx_g].debuff and not hand[idx_g].is_stone]
        for ia in live_g:
            if hand[ia].is_suit("Clubs", smeared=smeared):
                for ib in live_g:
                    if ib != ia and (
                        hand[ib].is_suit("Hearts", smeared=smeared)
                        or hand[ib].is_suit("Diamonds", smeared=smeared)
                        or hand[ib].is_suit("Spades", smeared=smeared)
                    ):
                        return True
        return False

    has_sd_d = state.has_joker("j_seeing_double")
    has_duo_d = state.has_joker("j_duo")
    sd_pair_idxs_d: set[int] = set()
    if has_sd_d:
        for r_idxs in pair_source.values():
            if len(r_idxs) >= 2 and _group_has_sd_d(r_idxs):
                sd_pair_idxs_d.update(r_idxs)
        clubs_vis = sorted(
            [i for i, c in enumerate(hand) if not c.hidden and not c.debuff and c.is_suit("Clubs", smeared=smeared)],
            key=lambda i: _keep_value(hand[i], state) + hand[i].base_chips,
            reverse=True,
        )[:2]
        if clubs_vis or sd_pair_idxs_d:
            keep_sd = set(clubs_vis) | all_paired_idxs | sd_pair_idxs_d
            non_club_drop = sorted(
                [i for i in range(n) if i not in keep_sd and _keep_value(hand[i], state) < 8.0],
                key=lambda i: _keep_value(hand[i], state) + (0.0 if hand[i].hidden else hand[i].base_chips * 0.2),
            )
            if non_club_drop:
                add_cand(non_club_drop[:max_d])
            non_core_sd = sorted(
                [i for i in range(n) if i not in keep_sd],
                key=lambda i: _keep_value(hand[i], state) + (0.0 if hand[i].hidden else hand[i].base_chips * 0.2),
            )
            if non_core_sd and len(non_core_sd) > len(non_club_drop):
                add_cand(non_core_sd[:max_d])

    if all_paired_idxs:
        drop_non_paired = [i for i in range(n) if i not in all_paired_idxs]
        drop_non_paired.sort(
            key=lambda i: _keep_value(hand[i], state) + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.2)
        )
        if drop_non_paired:
            add_cand(drop_non_paired[:max_d])
            low_keep = [i for i in drop_non_paired if not hand[i].hidden and _keep_value(hand[i], state) < 6.0]
            if 1 <= len(low_keep) < min(len(drop_non_paired), max_d):
                add_cand(low_keep)
    if (
        any(
            not j.hidden and j.key == "j_triboulet" and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0)
            for j in state.jokers
        )
        and not any(rid in (12, 13) and len(r_idxs) >= 2 for rid, r_idxs in pair_source.items())
    ):
        drop_non_kq = [
            i for i in range(n)
            if not (not hand[i].hidden and not hand[i].debuff and not hand[i].is_stone and hand[i].rank_id in (12, 13))
            and not hand[i].is_steel
            and not hand[i].is_glass
            and not (not is_ante8_boss_d and state.hands_left >= 2 and not hand[i].debuff and hand[i].seal == "Blue" and c_slots_rem_d > 0)
        ]
        drop_non_kq.sort(key=lambda i: _keep_value(hand[i], state) + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.2))
        if drop_non_kq:
            add_cand(drop_non_kq[:max_d])

    obelisk_peak_hands: set[str] = set()
    if not is_ante8_boss_d and _should_protect_obelisk(state):
        for hk_ob, hv_ob in state.hands.items():
            if not hv_ob.visible:
                continue
            other_max_ob = max((v.played for k, v in state.hands.items() if k != hk_ob and v.visible), default=0)
            if (hv_ob.played + 1) > other_max_ob:
                obelisk_peak_hands.add(hk_ob)
    obelisk_pair_unsafe = "Pair" in obelisk_peak_hands
    obelisk_flush_alt = bool(obelisk_peak_hands) and "Flush" not in obelisk_peak_hands
    obelisk_straight_alt = bool(obelisk_peak_hands) and "Straight" not in obelisk_peak_hands
    is_eye_d = state.effective_blind_active() and (state.blind.key == "bl_eye" or state.blind.name == "The Eye")
    eye_played = (
        {k for k, v in state.hands.items() if v.played_this_round > 0} | set(state.hands_played_this_round)
        if is_eye_d
        else set()
    )
    eye_amp_d = is_eye_d and state.hands_left >= 2 and (state.has_joker("j_acrobat") or state.has_joker("j_dusk"))
    eye_flush_alt = is_eye_d and (bool(eye_played) or eye_amp_d) and "Flush" not in eye_played
    eye_straight_alt = is_eye_d and (bool(eye_played) or eye_amp_d) and "Straight" not in eye_played
    is_mouth_d = state.effective_blind_active() and (state.blind.key == "bl_mouth" or state.blind.name == "The Mouth")
    mouth_oh_d = state.blind.only_hand if is_mouth_d else None
    mouth_flush_d = mouth_oh_d in ("Flush", "Straight Flush", "Flush House", "Flush Five")
    mouth_straight_d = mouth_oh_d in ("Straight", "Straight Flush")
    mouth_block_flush_d = (mouth_oh_d is not None) and not mouth_flush_d
    mouth_block_straight_d = (mouth_oh_d is not None) and not mouth_straight_d

    # 4b. Last-hand & multi-pair ceiling/multiplier dig
    early_low_two_pair = (
        state.ante <= 2
        and len(all_paired_idxs) >= 4
        and not state.has_joker("j_trousers")
        and not state.has_joker("j_mad")
    )
    multi_pair_dig_ok = (
        state.hands_left >= 2
        and len(all_paired_idxs) >= 4
        and primary_hand in ("High Card", "Pair")
        and not state.has_joker("j_trousers")
        and not (
            state.discards_left <= 1
            and (bool(sd_pair_idxs_d) or has_duo_d)
        )
    )
    if (
        state.hands_left == 1
        or bool(obelisk_peak_hands)
        or early_low_two_pair
        or multi_pair_dig_ok
        or bool(eye_played)
        or (mouth_oh_d in ("Three of a Kind", "Four of a Kind", "Five of a Kind"))
    ) and rank_counts:
        ranked_groups = sorted(
            [idxs_g for idxs_g in rank_counts.values() if len(idxs_g) >= 2],
            key=lambda g: (
                len(g),
                1 if (has_sd_d and _group_has_sd_d(g)) else 0,
                sum(1 for x in g if not hand[x].debuff),
                hand[g[0]].rank_id,
            ),
            reverse=True,
        )
        if ranked_groups:
            top_grp = set(ranked_groups[0])
            if has_sd_d and sd_pair_idxs_d and state.hands_left >= 2:
                top_grp = top_grp | sd_pair_idxs_d
            if has_duo_d and state.hands_left >= 2 and state.discards_left <= 1 and len(ranked_groups) >= 2:
                if hand[ranked_groups[1][0]].rank_id >= 13 or (has_sd_d and _group_has_sd_d(ranked_groups[1])):
                    top_grp = top_grp | set(ranked_groups[1])
            has_baron_d = state.has_joker("j_baron")
            has_stm_d = state.has_joker("j_shoot_the_moon")
            drop_except_top = [
                i for i in range(n)
                if i not in top_grp
                and not hand[i].is_steel
                and not hand[i].is_glass
                and not (not is_ante8_boss_d and state.hands_left >= 2 and not hand[i].debuff and hand[i].seal == "Blue" and c_slots_rem_d > 0)
                and not (has_baron_d and not hand[i].debuff and not hand[i].is_stone and hand[i].rank_id == 13)
                and not (has_stm_d and not hand[i].debuff and not hand[i].is_stone and hand[i].rank_id == 12)
            ]
            drop_except_top.sort(key=lambda i: _keep_value(hand[i], state) + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.2))
            if drop_except_top:
                add_cand(drop_except_top[:max_d])
                if state.hands_left == 1 and len(drop_except_top) >= 5 and max_d >= 5:
                    # Also test keeping top Pair + 2 best kickers for peak Two-Pair / Trips draw odds
                    add_cand(drop_except_top[:4])
            if state.hands_left == 1 and (
                state.has_joker("j_photograph")
                or state.has_joker("j_scary_face")
                or state.has_joker("j_smiley")
                or state.has_joker("j_triboulet")
            ):
                pareid_h1_f = state.has_joker("j_pareidolia")
                live_rem_ranks = {
                    rc.rank_id for rc in state.remaining_deck if not rc.hidden and not rc.debuff and not rc.is_stone
                }
                face_outs_h1 = sorted(
                    [
                        i for i in range(n)
                        if i not in top_grp
                        and not hand[i].hidden
                        and not hand[i].is_stone
                        and hand[i].is_face(pareidolia=pareid_h1_f, ignore_debuff=True)
                        and (not hand[i].debuff or hand[i].rank_id in live_rem_ranks)
                    ],
                    key=lambda i: (0 if hand[i].debuff else 1, hand[i].rank_id),
                    reverse=True,
                )[:2]
                if face_outs_h1:
                    keep_tf = top_grp | set(face_outs_h1)
                    drop_non_tf = [
                        i for i in range(n)
                        if i not in keep_tf and not hand[i].is_steel and not hand[i].is_glass
                    ]
                    drop_non_tf.sort(key=lambda i: _keep_value(hand[i], state) + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.2))
                    if drop_non_tf:
                        add_cand(drop_non_tf[:max_d])

    # 5. Archetype-gated Flush draw discards
    naked_a1 = state.ante == 1 and not any(
        not j.debuff and not j.hidden and j.key not in _NON_SCORING_EARLY_JOKERS for j in state.jokers
    )
    is_flush_archetype = (
        primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
        or state.deck == "b_checkered"
        or state.has_joker("j_tribe")
        or (
            state.has_joker("j_ancient")
            and not (
                primary_hand == "Two Pair"
                and (state.hands["Two Pair"].level if "Two Pair" in state.hands else 1) >= 5
                and state.has_joker("j_ramen")
            )
        )
        or state.has_joker("j_smeared")
        or state.has_joker("j_four_fingers")
        or (
            state.ante <= 2
            and any(
                state.has_joker(jk)
                for jk in (
                    "j_crafty", "j_droll", "j_greedy_joker", "j_lusty_joker",
                    "j_wrathful_joker", "j_gluttenous_joker", "j_arrowhead",
                    "j_onyx_agate", "j_bloodstone", "j_rough_gem",
                )
            )
            and (state.hands["Pair"].level if "Pair" in state.hands else 1) <= (state.hands["Flush"].level if "Flush" in state.hands else 1)
        )
    )
    anc_suit_h = str((state.targets or {}).get("ancient_suit") or "") if state.has_joker("j_ancient") else ""
    debuff_suit = state.blind.debuff.get("suit") if state.effective_blind_active() else None
    suits_order = sorted(
        ("Spades", "Hearts", "Clubs", "Diamonds"),
        key=lambda s: (
            0 if s == debuff_suit else 1,
            1 if (anc_suit_h and s == anc_suit_h) else 0,
            sum(1 for c in hand if not c.hidden and c.is_suit(s, smeared=smeared, ignore_debuff=True)),
            sum(c.base_chips for c in hand if not c.hidden and not c.debuff and c.is_suit(s, smeared=smeared, ignore_debuff=True)),
        ),
        reverse=True,
    )
    h1_doomed_now = False
    rem_h1_d = 1.0
    h1_best_now = 0.0
    if state.hands_left == 1 and state.discards_left >= 1:
        rem_h1_d = max(1.0, float(state.blind.chips_needed) - float(state.chips))
        h1_best_now = _quick_best_hand_score(state, hand)
        h1_doomed_now = h1_best_now < rem_h1_d
    pair_lv_h1 = state.hands["Pair"].level if "Pair" in state.hands else 1
    flush_lv_h1 = state.hands["Flush"].level if "Flush" in state.hands else 1
    straight_lv_h1 = state.hands["Straight"].level if "Straight" in state.hands else 1
    has_made_trips_h1 = any(len(g) >= 3 for g in rank_counts.values())
    h1_flush_viable = (
        h1_doomed_now
        and (
            not all_paired_idxs
            or is_flush_archetype
            or (not has_made_trips_h1 and (flush_lv_h1 >= pair_lv_h1 or h1_best_now < rem_h1_d * 0.75))
        )
    )
    def _is_held_asset_d(c: PlayingCard) -> bool:
        return (not c.hidden) and (not c.debuff) and (c.is_steel or (not is_ante8_boss_d and ((c.seal == "Blue" and c_slots_rem_d > 0) or c.is_gold)))

    skip_flush_d = ("Flush" in obelisk_peak_hands and state.hands_left >= 2) or ("Flush" in eye_played) or mouth_block_flush_d
    for suit in ([] if skip_flush_d else suits_order[:2]):
        suited_live = sum(
            1 for c in hand if not c.hidden and not c.debuff and c.is_suit(suit, smeared=smeared, ignore_debuff=True)
        )
        has_multi_pair_a1 = (
            naked_a1
            and not is_flush_archetype
            and len(all_paired_idxs) >= 4
            and state.discards_used == 0
            and max((hand[i].rank_id for i in all_paired_idxs), default=0) >= 9
        )
        req_keep = (
            0
            if (anc_suit_h and suit == anc_suit_h)
            else (
                (2 if state.has_joker("j_four_fingers") else (4 if has_multi_pair_a1 else 3))
                if (is_flush_archetype or mouth_flush_d or naked_a1 or (h1_flush_viable and state.discards_left >= 2))
                else (3 if (h1_flush_viable and state.has_joker("j_four_fingers")) else 4)
            )
        )
        if not is_flush_archetype and not obelisk_flush_alt and not eye_flush_alt and not mouth_flush_d and state.ante >= 3 and all_paired_idxs:
            live_4flush_rescue = (
                (state.hands_left == 1 and h1_flush_viable and suited_live >= req_keep)
                or (
                    state.hands_left > 1
                    and suited_live >= 4
                    and flush_lv_h1 >= pair_lv_h1
                    and _quick_best_hand_score(state, hand) * state.hands_left < max(1.0, float(state.blind.chips_needed) - float(state.chips)) * 0.95
                )
            )
            if not live_4flush_rescue:
                continue
        if suited_live < req_keep:
            continue
        off = [
            i for i, c in enumerate(hand)
            if c.hidden or not c.is_suit(suit, smeared=smeared, ignore_debuff=True)
        ]
        if 1 <= len(off) <= max_d:
            add_cand(off)
        elif len(off) > max_d:
            off.sort(key=lambda i: _keep_value(hand[i], state) + (0.0 if hand[i].hidden else hand[i].base_chips * 0.2))
            add_cand(off[:max_d])
        off_safe = [i for i in off if not _is_held_asset_d(hand[i])]
        if off_safe and len(off_safe) < min(len(off), max_d):
            add_cand(off_safe)

    # 6. Archetype-gated Straight draw discards
    h1_straight_viable = (
        h1_doomed_now
        and not has_made_trips_h1
        and (not all_paired_idxs or straight_lv_h1 >= pair_lv_h1 or h1_best_now < rem_h1_d * 0.75)
    )
    is_straight_archetype = (
        primary_hand in ("Straight", "Straight Flush")
        or state.has_joker("j_shortcut")
        or state.has_joker("j_four_fingers")
        or state.has_joker("j_runner")
        or state.has_joker("j_crazy")
        or state.has_joker("j_devious")
        or state.has_joker("j_order")
        or state.has_joker("j_superposition")
        or obelisk_straight_alt
        or eye_straight_alt
        or mouth_straight_d
        or h1_straight_viable
        or (state.ante <= 2 and len(state.jokers) <= 1)
        or (state.ante <= 2 and not has_made_trips_h1 and pair_lv_h1 <= 2)
    )
    if is_straight_archetype and not ("Straight" in obelisk_peak_hands and state.hands_left >= 2) and ("Straight" not in eye_played) and not mouth_block_straight_d:
        pareid_str = state.has_joker("j_pareidolia")
        straight_cands: List[Tuple[int, int, List[int]]] = []
        for low in range(2, 11):
            for is_wheel, w in ((False, {low, low + 1, low + 2, low + 3, low + 4}), (True, {14, 2, 3, 4, 5} if low == 2 else set())):
                if not w:
                    continue
                used_r: set[int] = set()
                keep_s: set[int] = set()
                for i, c in sorted(
                    enumerate(hand),
                    key=lambda ic: (
                        1 if ic[1].debuff else 0,
                        0 if (ic[1].is_glass or ic[1].is_steel or ic[1].is_face(pareidolia=pareid_str)) else 1,
                        -ic[1].bonus_chips,
                    ),
                ):
                    if not c.hidden and c.rank_id in w and c.rank_id not in used_r:
                        used_r.add(c.rank_id)
                        keep_s.add(i)
                tight_open_3 = (
                    naked_a1
                    and not all_paired_idxs
                    and not is_wheel
                    and len(used_r) >= 3
                    and (max(used_r) - min(used_r) <= 3)
                    and min(used_r) >= 5
                )
                req_s = 3 if (
                    primary_hand in ("Straight", "Straight Flush")
                    or mouth_straight_d
                    or state.has_joker("j_order")
                    or state.has_joker("j_runner")
                    or state.has_joker("j_shortcut")
                    or state.has_joker("j_four_fingers")
                    or tight_open_3
                ) else 4
                if len(keep_s) >= req_s:
                    drop = [i for i in range(n) if i not in keep_s]
                    if drop:
                        if len(drop) > max_d:
                            drop.sort(key=lambda i: _keep_value(hand[i], state) + (0.0 if hand[i].hidden else hand[i].base_chips * 0.2))
                            drop = drop[:max_d]
                        live_cnt = sum(1 for i in keep_s if not hand[i].debuff)
                        straight_cands.append((live_cnt, sum(hand[i].base_chips for i in keep_s), drop))
        straight_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for _, _, drop in straight_cands[:2]:
            add_cand(drop)
            drop_safe = [i for i in drop if not _is_held_asset_d(hand[i])]
            if 1 <= len(drop_safe) < len(drop):
                add_cand(drop_safe)

    # 7. Drop weakest K non-paired / low-value cards
    has_bb_wk = state.has_joker("j_blackboard")
    has_face_xm_wk = state.has_joker("j_photograph") or state.has_joker("j_triboulet")
    pareid_wk = state.has_joker("j_pareidolia")
    vis_face_cnt_wk = sum(1 for c in hand if not c.hidden and not c.debuff and c.is_face(pareidolia=pareid_wk)) if has_face_xm_wk else 0
    by_weakness = sorted(
        range(n),
        key=lambda i: (
            (25.0 if i in all_paired_idxs else 0.0)
            + _keep_value(hand[i], state)
            + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.25)
            - (
                12.0
                if (
                    has_bb_wk
                    and not hand[i].hidden
                    and not (hand[i].is_suit("Clubs", smeared=smeared, ignore_debuff=True) or hand[i].is_suit("Spades", smeared=smeared, ignore_debuff=True))
                    and not (has_face_xm_wk and vis_face_cnt_wk <= 2 and not hand[i].debuff and hand[i].is_face(pareidolia=pareid_wk))
                )
                else 0.0
            )
            - (8.0 if (c_slots_rem_d > 0 and not hand[i].hidden and not hand[i].debuff and hand[i].seal == "Purple") else 0.0)
            - (10.0 if (not hand[i].hidden and not hand[i].debuff and not hand[i].is_stone and mail_rank and hand[i].rank == mail_rank) else 0.0)
        ),
    )
    if is_serpent_d:
        for idx_sp in by_weakness[:3]:
            add_cand([idx_sp])
        if suits_order:
            top_s_sp = suits_order[0]
            off_top_sp = [
                i for i in by_weakness
                if hand[i].hidden or not hand[i].is_suit(top_s_sp, smeared=smeared, ignore_debuff=True)
            ]
            if off_top_sp:
                add_cand([off_top_sp[0]])
        if state.has_joker("j_raised_fist"):
            rf_order = sorted(
                [i for i in range(n) if not hand[i].hidden and not hand[i].is_stone],
                key=lambda i: (hand[i].rank_id, keep_vals_disc[i]),
            )
            for k_rf in (2, 3, 4, 5):
                if k_rf <= max_d and len(rf_order) > k_rf:
                    add_cand(rf_order[:k_rf])
    has_ramen_wk = state.has_joker("j_ramen")
    deck_enough_wk = (not state.remaining_deck) or (len(state.remaining_deck) >= max_d)
    for k in (2, 3, 4, 5):
        if k <= max_d:
            if (
                k in (2, 3)
                and k < max_d
                and not has_ramen_wk
                and not is_serpent_d
                and deck_enough_wk
                and by_weakness[k] not in all_paired_idxs
                and keep_vals_disc[by_weakness[k]] < 4.0
            ):
                continue
            cand_wk = by_weakness[:k]
            if (
                state.hands_left >= 2
                and state.discards_left <= 1
                and (has_sd_d or has_duo_d)
                and any(
                    i in sd_pair_idxs_d
                    or (has_duo_d and i in all_paired_idxs and not hand[i].hidden and not hand[i].is_stone and hand[i].rank_id >= 10)
                    for i in cand_wk
                )
                and any(i not in all_paired_idxs for i in range(n))
            ):
                continue
            if (
                k < max_d
                and len(hidden_idxs) >= max_d
                and not hold_hidden_faces
                and not has_trading
                and all(hand[i].hidden for i in cand_wk)
            ):
                continue
            add_cand(cand_wk)
    can_break_tiny_pair = (
        state.ante <= 2
        and state.hands_left > 1
        and 0 < len(all_paired_idxs) <= 2
        and not state.has_joker("j_trousers")
        and all(hand[idx_p].rank_id <= 7 for idx_p in all_paired_idxs if not hand[idx_p].hidden and not hand[idx_p].is_stone)
    )
    allow_h1_raw_break = (
        state.hands_left == 1
        and not has_made_trips_h1
        and (
            not all_paired_idxs
            or (h1_doomed_now and h1_best_now < rem_h1_d * 0.70)
            or (
                primary_hand not in ("Pair", "Two Pair", "High Card")
                and h1_best_now < rem_h1_d * 0.40
            )
        )
    )
    if allow_h1_raw_break or can_break_tiny_pair:
        raw_weak = sorted(
            range(n),
            key=lambda i: _keep_value(hand[i], state) + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.25),
        )
        add_cand(raw_weak[:max_d])
        if max_d >= 4:
            add_cand(raw_weak[: min(3, max_d)])
    if h1_doomed_now and state.remaining_deck:
        has_sgf_out = any(
            not rc.hidden and not rc.debuff and (
                rc.is_steel or rc.is_glass or (has_face_xm_wk and not rc.is_stone and rc.is_face(pareidolia=pareid_wk))
            )
            for rc in state.remaining_deck
        )
        if has_sgf_out:
            keep_sgf = {
                i for i, c in enumerate(hand)
                if not c.hidden and not c.debuff and (
                    c.is_steel or c.is_glass or (has_face_xm_wk and not c.is_stone and c.is_face(pareidolia=pareid_wk))
                )
            }
            drop_sgf = sorted(
                [i for i in range(n) if i not in keep_sgf],
                key=lambda i: _keep_value(hand[i], state) + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.25),
            )
            if drop_sgf:
                add_cand(drop_sgf[:max_d])

    # 8. Burnt Joker first-discard level-up candidates (prioritized BEFORE [:20] truncation!)
    if state.has_joker("j_burnt") and state.discards_used == 0:
        has_baron_b = state.has_joker("j_baron")
        has_stm_b = state.has_joker("j_shoot_the_moon")
        def _burnt_hv(idx_b: int) -> int:
            cb = hand[idx_b]
            if cb.hidden:
                return 0
            if not cb.debuff and ((not is_ante8_boss_d and cb.seal == "Blue") or cb.is_steel or (not cb.is_stone and not cb.is_glass and ((has_baron_b and cb.rank_id == 13) or (has_stm_b and cb.rank_id == 12)))):
                return 2
            if not is_ante8_boss_d and not cb.debuff and cb.is_gold:
                return 1
            return 0
        burnt_cands: List[Tuple[int, ...]] = []
        burnt_seen: set[Tuple[int, ...]] = set()
        def _add_burnt(idxs_b: Sequence[int]) -> None:
            nf_b = [i for i in idxs_b if i not in forced_set]
            s_b = sorted(nf_b[: max(0, max_d - len(forced))] + forced)
            if 1 <= len(s_b) <= max_d:
                tb = tuple(s_b)
                if tb not in burnt_seen:
                    burnt_seen.add(tb)
                    burnt_cands.append(tb)
        for r_idxs in rank_counts.values():
            if len(r_idxs) >= 2:
                r_ord = sorted(r_idxs, key=lambda i: (_burnt_hv(i), _keep_value(hand[i], state), hand[i].base_chips))
                _add_burnt(r_ord[:2])
        for suit in suits_order[:2]:
            suit_idxs = sorted(
                [i for i, c in enumerate(hand) if not c.hidden and c.is_suit(suit, smeared=smeared, ignore_debuff=True)],
                key=lambda i: (_burnt_hv(i), _keep_value(hand[i], state), hand[i].base_chips),
            )
            if len(suit_idxs) >= (4 if state.has_joker("j_four_fingers") else 5):
                _add_burnt(suit_idxs[:5])
        wk_burnt = sorted(range(n), key=lambda i: (_burnt_hv(i), keep_vals_disc[i] + (0.0 if (hand[i].hidden or hand[i].debuff) else hand[i].base_chips * 0.25)))
        if wk_burnt:
            _add_burnt([wk_burnt[0]])
        cands = burnt_cands + [c for c in cands if c not in burnt_seen]

    # 9. The Serpent (always draw 3): prune strictly dominated multi-card (>=2) discards
    #    unless a concrete physics trigger rewards discarding multiple cards in one action.
    if is_serpent_d and len(forced) <= 1:
        has_yorick_sp = state.has_joker("j_yorick")
        has_bb_sp = state.has_joker("j_blackboard")
        has_rf_sp = state.has_joker("j_raised_fist")
        has_burnt_sp = state.has_joker("j_burnt") and state.discards_used == 0
        has_faceless_sp = state.has_joker("j_faceless")
        has_htr_sp = state.has_joker("j_hit_the_road")
        pareid_sp = state.has_joker("j_pareidolia") if has_faceless_sp else False
        has_ff_sp = state.has_joker("j_four_fingers") if has_burnt_sp else False
        has_sc_sp = state.has_joker("j_shortcut") if has_burnt_sp else False

        def _serpent_keep_cand(cand: Tuple[int, ...]) -> bool:
            if len(cand) <= 1:
                return True
            if has_yorick_sp:
                return True
            if has_bb_sp and all(
                not hand[i].hidden
                and not (
                    hand[i].is_suit("Clubs", smeared=smeared, ignore_debuff=True)
                    or hand[i].is_suit("Spades", smeared=smeared, ignore_debuff=True)
                )
                for i in cand
            ):
                return True
            if has_rf_sp:
                cand_set = set(cand)
                kept_rks = [
                    hand[i].rank_id
                    for i in range(n)
                    if i not in cand_set and not hand[i].hidden and not hand[i].is_stone
                ]
                disc_rks = [
                    hand[i].rank_id
                    for i in cand
                    if not hand[i].hidden and not hand[i].is_stone
                ]
                if kept_rks and disc_rks and len(disc_rks) == len(cand) and max(disc_rks) < min(kept_rks):
                    return True
            if has_burnt_sp:
                h_b, _, _ = evaluate_poker_hand([hand[i] for i in cand], has_ff_sp, has_sc_sp, smeared, False)
                if h_b != "High Card":
                    return True
            if has_faceless_sp and len(cand) >= 3 and all(
                not hand[i].hidden and hand[i].is_face(pareidolia=pareid_sp, ignore_debuff=True)
                for i in cand
            ):
                return True
            purple_used = 0
            for i in cand:
                ci = hand[i]
                if ci.hidden or ci.debuff:
                    return False
                is_trig = False
                if c_slots_rem_d > 0 and ci.seal == "Purple" and purple_used < c_slots_rem_d:
                    purple_used += 1
                    is_trig = True
                if mail_rank and not ci.is_stone and ci.rank == mail_rank:
                    is_trig = True
                if has_htr_sp and not ci.is_stone and ci.rank_id == 11:
                    is_trig = True
                if castle_suit_d and ci.is_suit(castle_suit_d, smeared=smeared):
                    is_trig = True
                if not is_trig:
                    return False
            return True

        serp_filtered = [c for c in cands if _serpent_keep_cand(c)]
        if serp_filtered:
            cands = serp_filtered

    return cands[:20]


def _quick_best_hand_score(
    state: GameState,
    hand_cards: List[PlayingCard],
    has_ff: bool = False,
    has_sc: bool = False,
    has_sm: bool = False,
    has_sp: bool = False,
    sim_jokers: Optional[List[JokerCard]] = None,
) -> float:
    """Evaluate best immediate hand score on a candidate simulated hand."""
    primary_hand, _ = infer_primary_hand_and_suit(state)
    j_use = list(sim_jokers) if sim_jokers is not None else list(state.jokers)
    _, _, res = _fast_best_play_on_sim_hand(
        state, hand_cards, j_use, float(max(1, state.blind.chips_needed)), primary_hand
    )
    return 0.0 if res.debuffed_hand else float(res.expected_score)


def _fast_best_play_on_sim_hand(
    sim_state: GameState,
    hand_cards: List[PlayingCard],
    sim_jokers: List[JokerCard],
    remaining_needed: float,
    primary_hand: str,
    blind_hidden_ids: Optional[set[int]] = None,
    forced_card: Optional[PlayingCard] = None,
) -> Tuple[List[PlayingCard], List[PlayingCard], ScoreResult]:
    """Fast tactical play picker used inside remaining-blind rollout steps."""
    bh_ids = blind_hidden_ids or set()
    vis = [c for c in hand_cards if not c.hidden and id(c) not in bh_ids]
    n = len(hand_cards)
    is_psychic = (
        sim_state.effective_blind_active()
        and (sim_state.blind.key == "bl_psychic" or sim_state.blind.name == "The Psychic")
        and n >= 5
    )
    has_ff = any(not j.debuff and not j.hidden and j.key == "j_four_fingers" for j in sim_jokers)
    has_sc = any(not j.debuff and not j.hidden and j.key == "j_shortcut" for j in sim_jokers)
    has_sm = any(not j.debuff and not j.hidden and j.key == "j_smeared" for j in sim_jokers)
    has_photo = any(not j.debuff and not j.hidden and j.key == "j_photograph" for j in sim_jokers)
    has_chad = any(not j.debuff and not j.hidden and j.key == "j_hanging_chad" for j in sim_jokers)
    has_trib = any(not j.debuff and not j.hidden and j.key == "j_triboulet" for j in sim_jokers)
    pareidolia = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in sim_jokers)
    has_rtb = any(not j.debuff and not j.hidden and j.key == "j_ride_the_bus" for j in sim_jokers)
    has_bb = any(not j.debuff and not j.hidden and j.key == "j_blackboard" for j in sim_jokers)
    has_sq = any(not j.debuff and not j.hidden and j.key == "j_square" for j in sim_jokers)
    has_sharp = any(not j.debuff and not j.hidden and j.key == "j_card_sharp" for j in sim_jokers)
    has_sd_sim = any(not j.debuff and not j.hidden and j.key == "j_seeing_double" for j in sim_jokers)
    has_sp_sim = any(not j.debuff and not j.hidden and j.key == "j_splash" for j in sim_jokers)
    has_baron_sim = any(not j.debuff and not j.hidden and j.key == "j_baron" for j in sim_jokers)
    has_stm_sim = any(not j.debuff and not j.hidden and j.key == "j_shoot_the_moon" for j in sim_jokers)
    is_hook_sim = sim_state.effective_blind_active() and (
        sim_state.blind.key == "bl_hook" or sim_state.blind.name == "The Hook"
    )
    is_mark_sim = sim_state.effective_blind_active() and (
        sim_state.blind.key == "bl_mark" or sim_state.blind.name == "The Mark"
    )
    ox_h_sim = _ox_target_hand(sim_state)
    is_eye_sim = sim_state.effective_blind_active() and (
        sim_state.blind.key == "bl_eye" or sim_state.blind.name == "The Eye"
    )
    eye_fl_piv_sim = (
        is_eye_sim
        and sim_state.hands.get("Pair") is not None and sim_state.hands["Pair"].played_this_round > 0
        and sim_state.hands.get("Two Pair") is not None and sim_state.hands["Two Pair"].played_this_round > 0
        and sim_state.hands.get("Flush") is not None and sim_state.hands["Flush"].played_this_round == 0
    )
    acr_cnt_sim = _count_joker_key_copies(sim_jokers, "j_acrobat")
    dsk_cnt_sim = _count_joker_key_copies(sim_jokers, "j_dusk")
    eye_save_for_h1 = is_eye_sim and sim_state.hands_left >= 2 and (acr_cnt_sim > 0 or dsk_cnt_sim > 0)
    is_mouth_sim = sim_state.effective_blind_active() and (
        sim_state.blind.key == "bl_mouth" or sim_state.blind.name == "The Mouth"
    )
    mouth_oh_sim = sim_state.blind.only_hand if is_mouth_sim else None
    mouth_open = is_mouth_sim and mouth_oh_sim is None and sim_state.hands_left > 1
    mouth_flush_sim = mouth_oh_sim in ("Flush", "Straight Flush", "Flush House", "Flush Five")
    mouth_rank_sim = mouth_oh_sim in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind")
    mouth_straight_sim = mouth_oh_sim in ("Straight", "Straight Flush")

    def _hv_pen_sim(c: PlayingCard) -> int:
        if c.hidden or id(c) in bh_ids:
            return 0
        if c.seal == "Blue":
            return 2
        if not c.debuff:
            if c.is_steel:
                return 2
            if not c.is_stone and not c.is_glass and (
                (has_baron_sim and c.rank_id == 13) or (has_stm_sim and c.rank_id == 12)
            ):
                return 2
            if c.is_gold:
                return 1
        return 0

    def _filler_cost_sim(c: PlayingCard) -> float:
        if c.debuff:
            return -100.0
        if c.hidden or id(c) in bh_ids:
            return -50.0
        cost = float(c.base_chips) + float(c.bonus_chips) * 0.25
        if c.is_steel:
            cost += 100.0
        elif c.is_gold:
            cost += 60.0
        elif c.is_glass:
            cost += 50.0
        if c.seal == "Blue":
            cost += 90.0
        elif c.seal == "Red":
            cost += 25.0
        elif c.seal == "Gold":
            cost += 20.0
        if c.edition == "polychrome":
            cost += 40.0
        elif c.edition == "holo":
            cost += 20.0
        elif c.edition == "foil":
            cost += 12.0
        if not c.is_stone:
            if has_baron_sim and c.rank_id == 13:
                cost += 80.0
            if has_stm_sim and c.rank_id == 12:
                cost += 65.0
        return cost

    def _mult_xmult_slot_tier(c: PlayingCard) -> int:
        if c.hidden or id(c) in bh_ids or c.debuff:
            return 1
        if c.is_glass or c.edition == "polychrome":
            return 2
        if c.enhancement == "m_mult" or c.edition == "holo":
            return 0
        return 1

    raw_cands: List[List[PlayingCard]] = []
    cands: List[List[PlayingCard]] = []
    seen_ids: set[Tuple[int, ...]] = set()

    def _add(raw_p: Sequence[PlayingCard]) -> None:
        if not raw_p:
            return
        raw_cands.append(list(raw_p[:5]))

    def _finalize_raw(raw_p: Sequence[PlayingCard]) -> None:
        if not raw_p:
            return
        p = list(raw_p[:5])
        if forced_card is not None and all(x is not forced_card for x in p):
            if len(p) < 5:
                p.append(forced_card)
            else:
                return
        if is_psychic and len(p) < 5:
            pset = {id(x) for x in p}
            pad = sorted([c for c in hand_cards if id(c) not in pset], key=_filler_cost_sim)
            p.extend(pad[: 5 - len(p)])
        if len(p) > 1:
            if has_chad:
                def _chad_slot0_sim(idx_c: int) -> float:
                    cc = p[idx_c]
                    if cc.hidden or id(cc) in bh_ids:
                        if is_mark_sim:
                            return (10000.0 if (has_photo or has_trib) else 60.0) + 10.0
                        return 0.0
                    sc0 = float(cc.base_chips)
                    if not cc.debuff:
                        if (has_photo and cc.is_face(pareidolia=pareidolia)) or (has_trib and not cc.is_stone and cc.rank_id in (12, 13)):
                            sc0 += 10000.0
                        if cc.is_glass or cc.edition == "polychrome":
                            sc0 += 1000.0
                        if cc.seal == "Red":
                            sc0 += 200.0
                        if cc.enhancement == "m_mult" or cc.edition == "holo":
                            sc0 += 50.0
                    return sc0
                best_c0 = max(range(len(p)), key=_chad_slot0_sim)
                lead = p[best_c0]
                tail_p = sorted([p[i] for i in range(len(p)) if i != best_c0], key=_mult_xmult_slot_tier)
                p = [lead] + tail_p
            else:
                p.sort(key=_mult_xmult_slot_tier)
        sig = tuple(sorted(id(x) for x in p))
        if sig not in seen_ids:
            seen_ids.add(sig)
            cands.append(p)

    # Flushes
    has_odd_sim = any(not j.debuff and not j.hidden and j.key == "j_odd_todd" for j in sim_jokers)
    req_f = 4 if has_ff else 5
    for suit in ("Spades", "Hearts", "Clubs", "Diamonds"):
        sc = [c for c in vis if c.is_suit(suit, smeared=has_sm, ignore_debuff=True)]
        if len(sc) >= req_f:
            def _fl_raw_key(c: PlayingCard) -> Tuple[int, int, int, int]:
                return (
                    0 if c.debuff else 1,
                    1 if (c.is_glass or c.edition in ("polychrome", "holo")) else 0,
                    1 if (has_photo and c.is_face(pareidolia=pareidolia)) else 0,
                    c.base_chips + c.bonus_chips + (31 if (has_odd_sim and not c.is_stone and c.rank_id in (3, 5, 7, 9, 14)) else 0),
                )
            sc.sort(key=lambda c: (-_hv_pen_sim(c),) + _fl_raw_key(c), reverse=True)
            _add(sc[:5])
            if forced_card is not None and any(x is forced_card for x in sc) and all(x is not forced_card for x in sc[:5]):
                _add(sc[:4] + [forced_card])
            if len(sc) > 5 and any(_hv_pen_sim(c) > 0 for c in sc):
                sc_raw = sorted(sc, key=_fl_raw_key, reverse=True)
                _add(sc_raw[:5])
                if forced_card is not None and any(x is forced_card for x in sc_raw) and all(x is not forced_card for x in sc_raw[:5]):
                    _add(sc_raw[:4] + [forced_card])
            if has_rtb:
                nf = [c for c in sc if not c.is_face(pareidolia=pareidolia)]
                if len(nf) >= req_f:
                    _add(nf[:5])
                    if forced_card is not None and any(x is forced_card for x in nf) and all(x is not forced_card for x in nf[:5]):
                        _add(nf[:4] + [forced_card])
                    if len(nf) > 5 and any(_hv_pen_sim(c) > 0 for c in nf):
                        nf_raw = sorted(nf, key=_fl_raw_key, reverse=True)
                        _add(nf_raw[:5])
            # Flush Five / Flush House / Straight Flush detection on suited cards
            s_by_rk: Dict[int, List[PlayingCard]] = {}
            s_by_rid: Dict[int, PlayingCard] = {}
            for c_s in sc:
                if not c_s.is_stone and 2 <= c_s.rank_id <= 14:
                    s_by_rk.setdefault(c_s.rank_id, []).append(c_s)
                    if c_s.rank_id not in s_by_rid:
                        s_by_rid[c_s.rank_id] = c_s
            if s_by_rk:
                s_grps = sorted(s_by_rk.values(), key=lambda g: (len(g), g[0].rank_id), reverse=True)
                if len(s_grps[0]) >= 5:
                    _add(s_grps[0][:5])
                if len(s_grps) >= 2 and len(s_grps[0]) >= 3 and len(s_grps[1]) >= 2:
                    _add(s_grps[0][:3] + s_grps[1][:2])
                    if len(s_grps[1]) >= 3:
                        _add(s_grps[1][:3] + s_grps[0][:2])
            if len(s_by_rid) >= req_f:
                max_gap_sf = 2 if has_sc else 1
                sf_rpool = sorted(s_by_rid.keys(), reverse=True) + ([1] if 14 in s_by_rid else [])
                sf_seq: List[PlayingCard] = []
                sf_last: Optional[int] = None
                for r_sf in sf_rpool:
                    c_sf = s_by_rid[14 if r_sf == 1 else r_sf]
                    if sf_last is None or 1 <= (sf_last - r_sf) <= max_gap_sf:
                        sf_seq.append(c_sf)
                        sf_last = r_sf
                        if len(sf_seq) == req_f:
                            _add(sf_seq)
                            break
                    else:
                        sf_seq = [c_sf]
                        sf_last = r_sf

    # Rank groups (sort held-value Steel/Blue/Gold/Baron-K/STM-Q cards LAST, while also emitting raw max-score slice when hv cards exist)
    def _grp_raw_key(c: PlayingCard) -> Tuple[int, int, int]:
        return (
            0 if c.debuff else 1,
            1 if (not c.debuff and (c.is_glass or c.edition in ("polychrome", "holo") or c.seal == "Red")) else 0,
            c.bonus_chips,
        )
    by_rank: Dict[int, List[PlayingCard]] = {}
    for c in vis:
        if not c.is_stone:
            by_rank.setdefault(c.rank_id, []).append(c)
    for g_list in by_rank.values():
        if len(g_list) > 1:
            g_list.sort(key=lambda c: (-_hv_pen_sim(c),) + _grp_raw_key(c), reverse=True)
    groups = sorted(by_rank.values(), key=lambda g: (len(g), sum(1 for x in g if not x.debuff), g[0].rank_id), reverse=True)

    def _pair_slice_sim(grp: List[PlayingCard]) -> List[PlayingCard]:
        if has_sd_sim and len(grp) >= 2:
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
        if has_bb and len(grp) >= 2:
            bb_reds = [
                c for c in grp
                if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
            ]
            bb_blks = [c for c in grp if c not in bb_reds]
            if bb_reds:
                return (bb_reds + bb_blks)[:2]
        return grp[:2]

    if groups:
        top_g = list(groups[0][:5])
        if len(groups) > 1 and len(top_g) + len(groups[1]) <= 5:
            top_g.extend(groups[1])
        _add(top_g)
        if len(groups) > 1 and len(groups[0]) >= 3 and len(groups[1]) >= 2:
            _add(groups[0][:3] + groups[1][:2])
            if len(groups[1]) >= 3:
                _add(groups[1][:3] + groups[0][:2])
        if forced_card is not None and not forced_card.is_stone and forced_card in vis:
            fc_grp = by_rank.get(forced_card.rank_id)
            if fc_grp and len(fc_grp) >= 2:
                fc_rest = [c for c in fc_grp if c is not forced_card]
                fc_pair = [forced_card] + fc_rest[:1]
                _add(fc_pair)
                if len(fc_grp) >= 3:
                    fc_trips = [forced_card] + fc_rest[:2]
                    _add(fc_trips)
                    for g_o in groups:
                        if g_o[0].rank_id != forced_card.rank_id and len(g_o) >= 2:
                            _add(fc_trips + _pair_slice_sim(g_o))
                            break
                for g_o in groups:
                    if g_o[0].rank_id != forced_card.rank_id and len(g_o) >= 3:
                        _add(g_o[:3] + fc_pair)
                        break
                for g_o in groups:
                    if g_o[0].rank_id != forced_card.rank_id and len(g_o) >= 2:
                        _add(fc_pair + _pair_slice_sim(g_o))
                        break
        if len(groups[0]) >= 3:
            _add(groups[0][:3])
            if any(_hv_pen_sim(c) > 0 for c in groups[0]):
                g0_raw = sorted(groups[0], key=_grp_raw_key, reverse=True)
                _add(g0_raw[:2])
                _add(g0_raw[:3])
                if len(g0_raw) >= 4:
                    _add(g0_raw[:4])
        if len(groups[0]) >= 4:
            _add(groups[0][:4])
        if len(groups) > 1 and len(groups[1]) >= 3:
            _add(groups[1][:3])
            if any(_hv_pen_sim(c) > 0 for c in groups[1]):
                g1_raw = sorted(groups[1], key=_grp_raw_key, reverse=True)
                _add(g1_raw[:2])
                _add(g1_raw[:3])
        if len(groups[0]) >= 2:
            p0_slice = _pair_slice_sim(groups[0])
            _add(p0_slice)
            if has_bb and not has_sq and not any(j.key == "j_half" for j in sim_jokers):
                pair_r_bb = groups[0][0].rank_id
                other_p_bb = {g[0].rank_id for g in groups[1:] if len(g) >= 2}
                red_dump: List[PlayingCard] = []
                used_r_bb: set[int] = {pair_r_bb}
                for c in sorted(vis, key=lambda x: x.base_chips):
                    if (
                        c.is_stone
                        or c.rank_id in used_r_bb
                        or c.rank_id in other_p_bb
                        or c.is_steel
                        or c.seal == "Blue"
                        or c.is_gold
                        or c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True)
                        or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True)
                    ):
                        continue
                    used_r_bb.add(c.rank_id)
                    red_dump.append(c)
                    if len(red_dump) == 3:
                        break
                if red_dump:
                    _add(list(p0_slice) + red_dump)
            if sim_state.discards_left == 0 and not has_bb and len(vis) >= 4:
                pair_r = groups[0][0].rank_id
                other_paired_r = {g[0].rank_id for g in groups[1:] if len(g) >= 2}
                trash_k: List[PlayingCard] = []
                used_kr: set[int] = {pair_r}
                for c in sorted(vis, key=lambda x: x.base_chips):
                    if c.is_stone or c.rank_id in used_kr or c.rank_id in other_paired_r or c.is_steel or c.seal == "Blue" or c.is_gold:
                        continue
                    used_kr.add(c.rank_id)
                    trash_k.append(c)
                    if len(trash_k) == 3:
                        break
                if trash_k:
                    cand_5 = list(p0_slice) + trash_k
                    h_chk, _, _ = evaluate_poker_hand(cand_5, has_ff, has_sc, has_sm, False)
                    if h_chk == "Pair":
                        _add(cand_5)
                    if any(_hv_pen_sim(c) > 0 for c in groups[0]):
                        for g_cln in groups[1:]:
                            if len(g_cln) >= 2 and all(_hv_pen_sim(c) == 0 for c in g_cln):
                                pc_sl = _pair_slice_sim(g_cln)
                                cand_5_cln = list(pc_sl) + trash_k
                                h_chk_cln, _, _ = evaluate_poker_hand(cand_5_cln, has_ff, has_sc, has_sm, False)
                                if h_chk_cln == "Pair":
                                    _add(cand_5_cln)
                                break
            if has_sq and len(vis) >= 4:
                p_ids = {id(x) for x in p0_slice}
                lows = sorted([c for c in vis if id(c) not in p_ids], key=lambda c: (1 if (c.seal == "Blue" or c.is_steel or c.is_gold) else 0, c.base_chips))
                _add(list(p0_slice) + lows[:2])
            if has_bb:
                for g_bb in groups[:3]:
                    if len(g_bb) < 2:
                        continue
                    pb_variants = [_pair_slice_sim(g_bb)]
                    if len(g_bb) >= 3:
                        g_reds_bb = [
                            c for c in g_bb
                            if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
                        ]
                        if len(g_reds_bb) >= 2:
                            pb_variants.append(g_reds_bb[:2])
                    for pb_sl in pb_variants:
                        pb_ids = {id(x) for x in pb_sl}
                        reds_all_bb = [
                            c for c in vis
                            if id(c) not in pb_ids
                            and not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
                            and c.seal != "Blue"
                        ]
                        if reds_all_bb:
                            _add(list(pb_sl) + reds_all_bb[:3])
                        else:
                            _add(list(pb_sl))
        if len(groups) >= 2 and len(groups[1]) >= 2:
            p1_slice = _pair_slice_sim(groups[1])
            _add(_pair_slice_sim(groups[0]) + p1_slice)
            _add(p1_slice)
        if has_sd_sim and len(groups) >= 3:
            for g_ex in groups[2:]:
                if len(g_ex) >= 2:
                    px = _pair_slice_sim(g_ex)
                    if any(not c.debuff and c.is_suit("Clubs", smeared=has_sm) for c in px) and any(
                        not c.debuff and (c.is_suit("Hearts", smeared=has_sm) or c.is_suit("Diamonds", smeared=has_sm) or c.is_suit("Spades", smeared=has_sm))
                        for c in px
                    ):
                        _add(px)
                        break
        if has_rtb:
            nf_p = next((g[:2] for g in groups if len(g) >= 2 and not g[0].is_face(pareidolia=pareidolia)), None)
            if nf_p:
                _add(nf_p)

    # Straights (prefer non-held-value representative per rank, plus raw max-score fallback when hv cards exist)
    def _str_rep_key(c: PlayingCard) -> Tuple[int, int, int, int]:
        return (-_hv_pen_sim(c),) + _grp_raw_key(c)
    by_rid: Dict[int, PlayingCard] = {}
    by_rid_raw: Dict[int, PlayingCard] = {}
    for c in vis:
        if not c.is_stone:
            if c.rank_id not in by_rid or _str_rep_key(c) > _str_rep_key(by_rid[c.rank_id]):
                by_rid[c.rank_id] = c
            if c.rank_id not in by_rid_raw or _grp_raw_key(c) > _grp_raw_key(by_rid_raw[c.rank_id]):
                by_rid_raw[c.rank_id] = c
    req_s = 4 if has_ff else 5
    if len(by_rid) >= req_s:
        max_gap = 2 if has_sc else 1
        r_pool = sorted(by_rid.keys(), reverse=True) + ([1] if 14 in by_rid else [])
        for rmap_s in (by_rid, by_rid_raw):
            seq: List[PlayingCard] = []
            last_r: Optional[int] = None
            for r in r_pool:
                cr = rmap_s[14 if r == 1 else r]
                if last_r is None or 1 <= (last_r - r) <= max_gap:
                    seq.append(cr)
                    last_r = r
                    if len(seq) == req_s:
                        _add(seq)
                        break
                else:
                    seq = [cr]
                    last_r = r
        if forced_card is not None and not forced_card.is_stone and forced_card in vis:
            by_rid_fc = dict(by_rid)
            by_rid_fc[forced_card.rank_id] = forced_card
            fc_targets = [14, 1] if forced_card.rank_id == 14 else [forced_card.rank_id]
            for fc_r in fc_targets:
                if fc_r not in r_pool:
                    continue
                fc_pos = r_pool.index(fc_r)
                hi_chain: List[int] = []
                cur_r = fc_r
                for idx_up in range(fc_pos - 1, -1, -1):
                    cand_r = r_pool[idx_up]
                    if (fc_r == 1 and cand_r == 14) or (fc_r == 14 and cand_r == 1):
                        continue
                    if 1 <= (cand_r - cur_r) <= max_gap:
                        hi_chain.append(cand_r)
                        cur_r = cand_r
                        if len(hi_chain) == req_s - 1:
                            break
                    elif (cand_r - cur_r) > max_gap:
                        break
                lo_chain: List[int] = []
                cur_r = fc_r
                for idx_dn in range(fc_pos + 1, len(r_pool)):
                    cand_r = r_pool[idx_dn]
                    if (fc_r == 1 and cand_r == 14) or (fc_r == 14 and cand_r == 1):
                        continue
                    if 1 <= (cur_r - cand_r) <= max_gap:
                        lo_chain.append(cand_r)
                        cur_r = cand_r
                        if len(lo_chain) == req_s - 1:
                            break
                    elif (cur_r - cand_r) > max_gap:
                        break
                full_chain = list(reversed(hi_chain)) + [fc_r] + lo_chain
                if len(full_chain) >= req_s:
                    fc_idx_c = len(hi_chain)
                    st_i = max(0, fc_idx_c - req_s + 1)
                    sl_r = full_chain[st_i : st_i + req_s]
                    _add([by_rid_fc[14 if r == 1 else r] for r in sl_r])

    # High Card (held-value-preserving + raw max-score fallback for lethal)
    if vis:
        best_hc = max(
            vis,
            key=lambda c: (
                0 if c.debuff else 1,
                1 if (has_photo and not c.debuff and c.is_face(pareidolia=pareidolia)) else 0,
                -_hv_pen_sim(c),
                c.base_chips,
            ),
        )
        _add([best_hc])
        best_hc_raw = max(
            vis,
            key=lambda c: (
                0 if c.debuff else 1,
                1 if (has_photo and not c.debuff and c.is_face(pareidolia=pareidolia)) else 0,
                1 if (not c.debuff and (c.is_glass or c.edition in ("polychrome", "holo") or c.seal == "Red")) else 0,
                c.base_chips + c.bonus_chips,
            ),
        )
        if best_hc_raw is not best_hc:
            _add([best_hc_raw])
        if has_bb:
            reds_hc_bb = sorted(
                [
                    c for c in vis
                    if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True))
                ],
                key=lambda c: (_hv_pen_sim(c), 0 if c.debuff else 1, c.base_chips),
            )
            if 1 <= len(reds_hc_bb) <= 4:
                hc_red_u = [best_hc] + [c for c in reds_hc_bb if c is not best_hc]
                if len(hc_red_u) <= 5:
                    _add(hc_red_u)
                _add(reds_hc_bb)
            elif len(reds_hc_bb) == 5:
                _add(reds_hc_bb)
            if is_hook_sim and len(hand_cards) >= 4:
                hook_dump_n = max(1, min(5, len(hand_cards) - 2))
                hook_pool = sorted(
                    vis,
                    key=lambda c: (
                        0 if not (c.is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=has_sm, ignore_debuff=True)) else 1,
                        _hv_pen_sim(c),
                        c.base_chips,
                    ),
                )
                if groups and len(groups[0]) >= 2 and hook_dump_n >= 3:
                    p0_hk = _pair_slice_sim(groups[0])
                    p0_hk_ids = {id(x) for x in p0_hk}
                    _add(list(p0_hk) + [c for c in hook_pool if id(c) not in p0_hk_ids][: hook_dump_n - 2])
                if hook_dump_n >= 2:
                    _add([best_hc] + [c for c in hook_pool if c is not best_hc][: hook_dump_n - 1])
                if len(hook_pool) >= 4:
                    _add(hook_pool[:4])
        if has_rtb:
            nf_vis = [c for c in vis if not c.is_face(pareidolia=pareidolia)]
            if nf_vis:
                _add([max(nf_vis, key=lambda c: (0 if c.debuff else 1, c.base_chips))])
        has_anc_sim = any(not j.debuff and not j.hidden and j.key == "j_ancient" for j in sim_jokers)
        has_tribe_sim = any(not j.debuff and not j.hidden and j.key == "j_tribe" for j in sim_jokers)
        anc_suit_sim = str((sim_state.targets or {}).get("ancient_suit") or "") if has_anc_sim else ""
        is_fl_prim = primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
        if sim_state.discards_left == 0 and sim_state.hands_left >= 2 and not has_bb:
            if mouth_rank_sim:
                keep_mr_ids: set[int] = set()
                if groups and len(groups[0]) >= 2:
                    keep_mr_ids.update(id(x) for x in groups[0])
                    if mouth_oh_sim in ("Two Pair", "Full House") and len(groups) >= 2 and len(groups[1]) >= 2:
                        keep_mr_ids.update(id(x) for x in groups[1])
                off_mr = sorted([c for c in vis if id(c) not in keep_mr_ids], key=lambda x: x.base_chips)[:5]
                if off_mr:
                    _add(off_mr)
            if mouth_straight_sim:
                rc_ms = Counter(c.rank_id for c in vis if not c.is_stone and not c.debuff and 2 <= c.rank_id <= 14)
                w_span_ms = 7 if has_sc else 5
                best_cov_ms, best_hi_ms = -1, 14
                for hi_ms in range(14, 4, -1):
                    lo_ms = max(1, hi_ms - w_span_ms + 1)
                    cov_ms = sum(1 for r_it in range(lo_ms, hi_ms + 1) if rc_ms.get(14 if r_it == 1 else r_it, 0) > 0)
                    if cov_ms > best_cov_ms:
                        best_cov_ms, best_hi_ms = cov_ms, hi_ms
                if best_cov_ms >= 2:
                    lo_ms = max(1, best_hi_ms - w_span_ms + 1)
                    win_rks_ms = {14 if r_it == 1 else r_it for r_it in range(lo_ms, best_hi_ms + 1)}
                    keep_ms_ids: set[int] = set()
                    for rk_w in win_rks_ms:
                        cand_rk = [c for c in vis if not c.is_stone and not c.debuff and c.rank_id == rk_w]
                        if cand_rk:
                            best_crk = max(cand_rk, key=lambda c: c.base_chips)
                            keep_ms_ids.add(id(best_crk))
                    off_ms = sorted([c for c in vis if id(c) not in keep_ms_ids], key=lambda x: x.base_chips)[:5]
                    if off_ms:
                        _add(off_ms)
        if (
            sim_state.discards_left == 0
            and sim_state.hands_left >= 2
            and not has_bb
            and (
                mouth_flush_sim
                or not (
                    sim_state.effective_blind_active()
                    and (
                        sim_state.blind.key in ("bl_tooth", "bl_serpent", "bl_mouth")
                        or sim_state.blind.name in ("The Tooth", "The Serpent", "The Mouth")
                    )
                )
            )
        ):
            if mouth_flush_sim or sim_state.ante <= 2 or is_fl_prim or has_anc_sim or has_tribe_sim or eye_fl_piv_sim:
                deb_s_sim = sim_state.blind.debuff.get("suit") if sim_state.effective_blind_active() else None
                for s_sim in ("Spades", "Hearts", "Clubs", "Diamonds"):
                    if s_sim == deb_s_sim:
                        continue
                    suited_sim = [c for c in vis if not c.debuff and c.is_suit(s_sim, smeared=has_sm, ignore_debuff=True)]
                    min_sim_keep = (
                        3
                        if (mouth_flush_sim or (has_anc_sim and s_sim == anc_suit_sim) or is_fl_prim or has_tribe_sim or (eye_fl_piv_sim and has_ff))
                        else 4
                    )
                    if min_sim_keep <= len(suited_sim) <= 4:
                        s_ids = {id(x) for x in suited_sim}
                        off_sim = sorted([c for c in vis if id(c) not in s_ids], key=lambda x: x.base_chips)[:5]
                        if off_sim:
                            _add(off_sim)
            has_clean_pair = any(
                len(g) >= 2 and _hv_pen_sim(g[0]) == 0 and _hv_pen_sim(g[1]) == 0
                for g in groups
            )
            if (not has_clean_pair) and len(vis) >= 5:
                cyc_trash = [
                    c for c in sorted(vis, key=lambda x: x.base_chips)
                    if not c.is_steel and c.seal != "Blue" and not c.is_gold
                ][:4]
                if len(cyc_trash) >= 2:
                    _add(cyc_trash)

    if has_sp_sim and len(vis) >= 3:
        sp_ranked = sorted(
            vis,
            key=lambda c: (
                0 if c.debuff else 1,
                -1 if (has_rtb and not c.debuff and c.is_face(pareidolia=pareidolia)) else 0,
                1 if (c.is_glass or c.edition == "polychrome") else 0,
                1 if (c.edition in ("holo", "foil") or c.enhancement in ("m_mult", "m_bonus", "m_stone", "m_lucky") or c.seal == "Red") else 0,
                -1 if (c.is_steel or c.is_gold or c.seal == "Blue") else 0,
                c.base_chips + c.bonus_chips,
            ),
            reverse=True,
        )
        _add(sp_ranked[:5])
        if forced_card is not None and forced_card in vis and all(x is not forced_card for x in sp_ranked[:5]):
            _add(sp_ranked[:4] + [forced_card])
        if has_rtb:
            sp_nf = [c for c in sp_ranked if not c.is_face(pareidolia=pareidolia)]
            if len(sp_nf) >= 3:
                _add(sp_nf[:5])
                if forced_card is not None and forced_card in sp_nf and all(x is not forced_card for x in sp_nf[:5]):
                    _add(sp_nf[:4] + [forced_card])
        if groups and len(groups[0]) >= 2:
            p0_sp = _pair_slice_sim(groups[0])
            p0_sp_ids = {id(x) for x in p0_sp}
            sp_pad = [c for c in sp_ranked if id(c) not in p0_sp_ids]
            if sp_pad:
                p0_sp_5 = p0_sp + sp_pad[: 5 - len(p0_sp)]
                _add(p0_sp_5)
                if forced_card is not None and forced_card in vis and all(x is not forced_card for x in p0_sp_5):
                    sp_pad_nf = [c for c in sp_pad if c is not forced_card]
                    _add(p0_sp + sp_pad_nf[: max(0, 4 - len(p0_sp))] + [forced_card])

    if eye_save_for_h1 and vis:
        ng_vis = [c for c in vis if not c.is_glass and not c.debuff]
        if ng_vis:
            top_grp_ids_e = {id(x) for x in groups[0]} if (groups and len(groups[0]) >= 2) else set()
            ng_non_top = [c for c in ng_vis if id(c) not in top_grp_ids_e]
            if ng_non_top:
                _add([max(ng_non_top, key=lambda c: (-_hv_pen_sim(c), c.base_chips))])
            _add([max(ng_vis, key=lambda c: (-_hv_pen_sim(c), c.base_chips))])
            for s_fl_e in ("Spades", "Hearts", "Clubs", "Diamonds"):
                fl_all_e = [c for c in vis if c.is_suit(s_fl_e, smeared=has_sm, ignore_debuff=True)]
                if len(fl_all_e) >= req_f:
                    off_fl_ng = [c for c in ng_vis if not c.is_suit(s_fl_e, smeared=has_sm, ignore_debuff=True)]
                    if off_fl_ng:
                        _add([max(off_fl_ng, key=lambda c: (-_hv_pen_sim(c), c.base_chips))])
                    break
            ng_by_r: Dict[int, List[PlayingCard]] = {}
            for c in ng_vis:
                if not c.is_stone:
                    ng_by_r.setdefault(c.rank_id, []).append(c)
            for g_ng in ng_by_r.values():
                if len(g_ng) > 1:
                    g_ng.sort(key=lambda c: (-_hv_pen_sim(c),) + _grp_raw_key(c), reverse=True)
            ng_grps = sorted(ng_by_r.values(), key=lambda g: (len(g), g[0].rank_id), reverse=True)
            if ng_grps and len(ng_grps[0]) >= 2:
                _add(ng_grps[0][:2])
                if len(ng_grps[0]) >= 3:
                    _add(ng_grps[0][:3])
                if len(ng_grps) >= 2 and len(ng_grps[1]) >= 2:
                    _add(ng_grps[0][:2] + ng_grps[1][:2])
                    _add(ng_grps[1][:2])
            for s_ng in ("Spades", "Hearts", "Clubs", "Diamonds"):
                fl_ng = [c for c in ng_vis if c.is_suit(s_ng, smeared=has_sm, ignore_debuff=True)]
                if len(fl_ng) >= req_f:
                    fl_ng.sort(key=lambda c: (-_hv_pen_sim(c), c.base_chips), reverse=True)
                    _add(fl_ng[:5])
            ng_by_rid: Dict[int, PlayingCard] = {}
            for c in ng_vis:
                if not c.is_stone:
                    if c.rank_id not in ng_by_rid or _str_rep_key(c) > _str_rep_key(ng_by_rid[c.rank_id]):
                        ng_by_rid[c.rank_id] = c
            if len(ng_by_rid) >= req_s:
                max_gap_ng = 2 if has_sc else 1
                r_pool_ng = sorted(ng_by_rid.keys(), reverse=True) + ([1] if 14 in ng_by_rid else [])
                seq_ng: List[PlayingCard] = []
                last_r_ng: Optional[int] = None
                for r_ng in r_pool_ng:
                    cr_ng = ng_by_rid[14 if r_ng == 1 else r_ng]
                    if last_r_ng is None or 1 <= (last_r_ng - r_ng) <= max_gap_ng:
                        seq_ng.append(cr_ng)
                        last_r_ng = r_ng
                        if len(seq_ng) == req_s:
                            _add(seq_ng)
                            break
                    else:
                        seq_ng = [cr_ng]
                        last_r_ng = r_ng

    b_cards = [c for c in hand_cards if c.hidden or id(c) in bh_ids]
    if b_cards:
        for kb in (1, 2, 3, 4, 5):
            if len(b_cards) >= kb:
                _add(b_cards[:kb])

    if forced_card is not None:
        _add([forced_card])

    if not raw_cands:
        _add(hand_cards[: min(5, len(hand_cards))])

    # Pure-physics Stone card attachment for all <5-card base plays (exact score_hand decides Half/Square/Psychic/Vampire)
    stone_vis = sorted(
        [c for c in vis if not c.debuff and c.is_stone],
        key=lambda c: (
            1 if c.edition == "polychrome" else 0,
            1 if c.edition == "holo" else 0,
            1 if c.edition == "foil" else 0,
            1 if c.seal == "Red" else 0,
            c.bonus_chips,
        ),
        reverse=True,
    )
    if stone_vis:
        base_raw_n = len(raw_cands)
        seen_raw_st: set[Tuple[int, ...]] = set()
        for k_st in range(1, min(5, len(stone_vis)) + 1):
            raw_cands.append(stone_vis[:k_st])
        for ri_s in range(base_raw_n):
            rp_s = raw_cands[ri_s]
            if 0 < len(rp_s) < 5:
                rsig = tuple(sorted(id(x) for x in rp_s))
                if rsig in seen_raw_st:
                    continue
                seen_raw_st.add(rsig)
                rp_ids_s = set(rsig)
                av_s = [sc_c for sc_c in stone_vis if id(sc_c) not in rp_ids_s]
                if av_s:
                    for k_st in range(1, min(len(av_s), 5 - len(rp_s)) + 1):
                        raw_cands.append(list(rp_s) + av_s[:k_st])

    for rp_f in raw_cands:
        _finalize_raw(rp_f)
    if not cands:
        _finalize_raw(hand_cards[: min(5, len(hand_cards))])

    repeatable = {"High Card", "Pair"}
    if primary_hand:
        repeatable.add(primary_hand)
    if sim_state.deck == "b_checkered" or has_sm or primary_hand == "Flush":
        repeatable.add("Flush")
    if primary_hand == "Two Pair" or any(j.key == "j_trousers" for j in sim_jokers):
        repeatable.add("Two Pair")

    has_obelisk_sim = _should_protect_obelisk(sim_state, sim_jokers)
    is_ante8_boss_sim = (sim_state.ante == 8 and sim_state.blind.boss)
    rtb_mult_sim = sum(
        float(j.ability.get("mult", 0.0) or 0.0)
        for j in sim_jokers
        if not j.debuff and not j.hidden and j.key == "j_ride_the_bus"
    )
    has_rtb_prot_sim = (not is_ante8_boss_sim) and has_rtb and rtb_mult_sim >= 18.0
    n_mime_eff = 0
    for j_idx_m, j_m in enumerate(sim_jokers):
        if j_m.debuff or j_m.hidden:
            continue
        if j_m.key == "j_mime":
            n_mime_eff += 1
        elif j_m.key in ("j_blueprint", "j_brainstorm"):
            vis_bp_m: set[int] = set()
            ci_bp_m = j_idx_m
            while 0 <= ci_bp_m < len(sim_jokers) and ci_bp_m not in vis_bp_m:
                vis_bp_m.add(ci_bp_m)
                jc_bp_m = sim_jokers[ci_bp_m]
                if jc_bp_m.debuff or jc_bp_m.hidden:
                    break
                if jc_bp_m.key == "j_blueprint":
                    ci_bp_m += 1
                elif jc_bp_m.key == "j_brainstorm":
                    ci_bp_m = 0
                else:
                    if jc_bp_m.key == "j_mime":
                        n_mime_eff += 1
                    break
    steel_x_eff = min(3.375, 1.5 ** (1 + n_mime_eff))

    best_choice: Optional[Tuple[List[PlayingCard], List[PlayingCard], ScoreResult]] = None
    best_rank: Tuple[int, float] = (-1, -1e18)

    eval_cands: List[Tuple[List[PlayingCard], List[PlayingCard], ScoreResult]] = []
    max_rep_sc = 0.0
    max_imm_sc = 0.0
    max_non_ox_sc = 0.0
    max_non_ob_sc = 0.0
    max_non_ob_eff = 0.0
    has_non_ob_lethal = False
    max_non_rtb_sc = 0.0
    max_non_rtb_eff = 0.0
    has_non_rtb_lethal = False
    has_made_big_sim = False
    has_made_eye_real = False
    any_lethal_sim = False
    for p in cands:
        pset = {id(x) for x in p}
        h = [c for c in hand_cards if id(c) not in pset]
        score_p = p
        if is_mark_sim and (not pareidolia) and len(p) >= 4:
            n_hc_s = sum(1 for x in p if x.hidden or id(x) in bh_ids)
            if n_hc_s >= 4:
                prks_s = (
                    ((13, "King"), (13, "King"), (12, "Queen"), (11, "Jack"))
                    if n_hc_s == 4
                    else ((13, "King"), (13, "King"), (12, "Queen"), (12, "Queen"), (11, "Jack"))
                )
                hi_s = 0
                score_p = []
                for x in p:
                    if x.hidden or id(x) in bh_ids:
                        rk_id_s, rk_nm_s = prks_s[hi_s]
                        hi_s += 1
                        score_p.append(
                            PlayingCard(
                                index=x.index, sort_id=x.sort_id, rank=rk_nm_s, rank_id=rk_id_s,
                                suit="", base_chips=10, bonus_chips=0, enhancement="none",
                                edition=None, seal=None, debuff=x.debuff, hidden=False,
                            )
                        )
                    else:
                        score_p.append(x)
        res = score_hand(sim_state, score_p, h, sim_jokers)
        eval_cands.append((p, h, res))
        if not res.debuffed_hand:
            sc_i = (0.75 * res.expected_score + 0.25 * res.min_score) if res.min_score < res.expected_score else float(res.expected_score)
            lethal_i = res.min_score >= remaining_needed
            if lethal_i:
                any_lethal_sim = True
            if not lethal_i and sim_state.hands_left >= 2 and sc_i < remaining_needed * 0.65:
                k_st_i = sum(1 for pc in p if not pc.hidden and id(pc) not in bh_ids and not pc.debuff and pc.is_steel)
                if k_st_i >= 1:
                    sc_eff_i = sc_i / (1.0 + 0.18 * ((steel_x_eff ** k_st_i) - 1.0) * float(min(2, sim_state.hands_left - 1)))
                else:
                    sc_eff_i = sc_i
            else:
                sc_eff_i = sc_i
            if sc_i > max_imm_sc:
                max_imm_sc = sc_i
            if not (ox_h_sim and res.hand_name == ox_h_sim) and sc_i > max_non_ox_sc:
                max_non_ox_sc = sc_i
            if not res.resets_obelisk:
                if sc_i > max_non_ob_sc:
                    max_non_ob_sc = sc_i
                if sc_eff_i > max_non_ob_eff:
                    max_non_ob_eff = sc_eff_i
                if lethal_i:
                    has_non_ob_lethal = True
            if not res.resets_ride_the_bus:
                if sc_i > max_non_rtb_sc:
                    max_non_rtb_sc = sc_i
                if sc_eff_i > max_non_rtb_eff:
                    max_non_rtb_eff = sc_eff_i
                if lethal_i:
                    has_non_rtb_lethal = True
            if res.hand_name in ("Flush", "Straight Flush", "Full House", "Four of a Kind", "Flush House", "Flush Five"):
                has_made_big_sim = True
            if res.hand_name != "High Card":
                has_made_eye_real = True
            if mouth_open and res.hand_name in repeatable and sc_i > max_rep_sc:
                max_rep_sc = sc_i
    rep_can_clear_mouth = (
        not mouth_open
        or (max_rep_sc * float(max(1, sim_state.hands_left)) >= remaining_needed * (0.42 if has_sharp else 0.82))
    )
    has_anc_rk = any(not j.debuff and not j.hidden and j.key == "j_ancient" for j in sim_jokers)
    anc_suit_rk = str((sim_state.targets or {}).get("ancient_suit") or "") if has_anc_rk else ""
    has_tribe_rk = any(not j.debuff and not j.hidden and j.key == "j_tribe" for j in sim_jokers)
    has_half_rk = any(not j.debuff and not j.hidden and j.key == "j_half" for j in sim_jokers)
    deb_s_rk = sim_state.blind.debuff.get("suit") if sim_state.effective_blind_active() else None
    is_fl_prim_rk = primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five")
    want_eye_d0_fl = (
        eye_fl_piv_sim
        and sim_state.discards_left == 0
        and sim_state.hands_left >= 2
        and not has_made_eye_real
        and not has_half_rk
        and max_imm_sc < remaining_needed
    )
    want_d0_flush_preserve = (
        (
            sim_state.discards_left == 0
            and sim_state.hands_left >= 2
            and not has_made_big_sim
            and not has_half_rk
            and max_imm_sc < remaining_needed
            and max_imm_sc * float(sim_state.hands_left) < remaining_needed * 0.88
            and (is_fl_prim_rk or has_anc_rk or has_tribe_rk)
            and not (
                sim_state.effective_blind_active()
                and (
                    sim_state.blind.key in ("bl_tooth", "bl_serpent", "bl_eye", "bl_mouth")
                    or sim_state.blind.name in ("The Tooth", "The Serpent", "The Eye", "The Mouth")
                )
            )
        )
        or want_eye_d0_fl
    )
    req_f_rk = 4 if has_ff else 5
    eye_reserved_hname: Optional[str] = None
    eye_nuke_core_ids: set[int] = set()
    eye_reserve_active = False
    if eye_save_for_h1 and not any_lethal_sim:
        eye_best_by_hn: Dict[str, Tuple[float, ScoreResult]] = {}
        for _, _, r_eb in eval_cands:
            if r_eb.debuffed_hand:
                continue
            sc_eb = (0.75 * r_eb.expected_score + 0.25 * r_eb.min_score) if r_eb.min_score < r_eb.expected_score else float(r_eb.expected_score)
            prev_eb = eye_best_by_hn.get(r_eb.hand_name)
            if prev_eb is None or sc_eb > prev_eb[0]:
                eye_best_by_hn[r_eb.hand_name] = (sc_eb, r_eb)
        if len(eye_best_by_hn) >= 2:
            top_eye_hn_e = max(eye_best_by_hn.keys(), key=lambda hn: eye_best_by_hn[hn][0])
            top_eye_sc_e = eye_best_by_hn[top_eye_hn_e][0]
            if primary_hand in eye_best_by_hn and eye_best_by_hn[primary_hand][0] >= top_eye_sc_e * 0.85:
                eye_reserved_hname = primary_hand
            else:
                eye_reserved_hname = top_eye_hn_e
            eye_nuke_core_ids = {id(c) for c in eye_best_by_hn[eye_reserved_hname][1].scoring_cards}
            eye_reserve_active = True

    for p, h, res in eval_cands:
        if res.debuffed_hand:
            if mouth_flush_sim and h:
                best_h_suit = max(
                    sum(1 for hc in h if not hc.hidden and not hc.debuff and hc.is_suit(s_m, smeared=has_sm, ignore_debuff=True))
                    for s_m in ("Spades", "Hearts", "Clubs", "Diamonds")
                )
                rk = (0, best_h_suit * 20.0 + len(p) * 2.0)
            elif mouth_rank_sim and h:
                rc_mh = Counter(hc.rank_id for hc in h if not hc.hidden and not hc.debuff and not hc.is_stone and 2 <= hc.rank_id <= 14)
                top_mh = sorted(rc_mh.values(), reverse=True)
                top1_h = top_mh[0] if top_mh else 0
                top2_h = top_mh[1] if len(top_mh) >= 2 else 0
                rk = (0, (top1_h * 20.0 + (top2_h * 15.0 if mouth_oh_sim in ("Two Pair", "Full House") else 0.0)) + len(p) * 2.0)
            elif mouth_straight_sim and h:
                rc_ms_h = Counter(hc.rank_id for hc in h if not hc.hidden and not hc.debuff and not hc.is_stone and 2 <= hc.rank_id <= 14)
                w_span_mh = 7 if has_sc else 5
                best_h_str = 0
                for hi_mh in range(14, 4, -1):
                    lo_mh = max(1, hi_mh - w_span_mh + 1)
                    cov_mh = sum(1 for r_it in range(lo_mh, hi_mh + 1) if rc_ms_h.get(14 if r_it == 1 else r_it, 0) > 0)
                    if cov_mh > best_h_str:
                        best_h_str = cov_mh
                rk = (0, best_h_str * 20.0 + len(p) * 2.0)
            else:
                rk = (0, float(len(p)))
                if want_eye_d0_fl and len(p) >= 2 and max_imm_sc * 2.5 >= remaining_needed:
                    best_kept_deb = 0.0
                    for s_chk in ("Spades", "Hearts", "Clubs", "Diamonds"):
                        if s_chk == deb_s_rk:
                            continue
                        ih_s = sum(1 for hc in h if not hc.hidden and not hc.debuff and hc.is_suit(s_chk, smeared=has_sm, ignore_debuff=False))
                        if ih_s >= req_f_rk - 1 and not any(pc.is_suit(s_chk, smeared=has_sm, ignore_debuff=False) for pc in p):
                            ir_s = sum(1 for rc in sim_state.remaining_deck if not rc.debuff and rc.is_suit(s_chk, smeared=has_sm, ignore_debuff=False))
                            if ih_s + ir_s >= req_f_rk:
                                best_kept_deb = max(best_kept_deb, max_imm_sc + 200.0 + 400.0 * float(ih_s) + 120.0 * float(len(p)))
                    if best_kept_deb > 0.0:
                        rk = (2, best_kept_deb)
        else:
            sc = (0.75 * res.expected_score + 0.25 * res.min_score) if res.min_score < res.expected_score else float(res.expected_score)
            lethal_now = res.min_score >= remaining_needed
            if not lethal_now and sim_state.hands_left >= 2 and sc < remaining_needed * 0.65:
                k_steel = sum(1 for pc in p if not pc.hidden and id(pc) not in bh_ids and not pc.debuff and pc.is_steel)
                if k_steel >= 1:
                    sc_eff = sc / (1.0 + 0.18 * ((steel_x_eff ** k_steel) - 1.0) * float(min(2, sim_state.hands_left - 1)))
                else:
                    sc_eff = sc
            else:
                sc_eff = sc
            if (
                has_rtb
                and res.resets_ride_the_bus
                and (
                    (has_rtb_prot_sim and (has_non_rtb_lethal or lethal_now or sim_state.hands_left > 1))
                    or (not lethal_now and sim_state.hands_left > 1)
                )
            ):
                if has_rtb_prot_sim and has_non_rtb_lethal:
                    rk = (2, sc_eff * 0.1)
                elif has_rtb_prot_sim and lethal_now:
                    if sim_state.hands_left >= 2 and max_non_rtb_sc * float(sim_state.hands_left) >= remaining_needed * 1.10:
                        rk = (2, max_non_rtb_eff * 0.90)
                    else:
                        rk = (3, -1e9 + sc)
                else:
                    rk = (1, sc_eff * 0.1)
            elif (
                has_obelisk_sim
                and res.resets_obelisk
                and not is_ante8_boss_sim
                and (has_non_ob_lethal or lethal_now or sim_state.hands_left > 1)
            ):
                if has_non_ob_lethal:
                    rk = (2, sc_eff * 0.12)
                elif lethal_now:
                    if sim_state.hands_left >= 2 and max_non_ob_sc * float(sim_state.hands_left) >= remaining_needed * 1.10:
                        rk = (2, max_non_ob_eff * 0.90)
                    else:
                        rk = (3, -1e9 + sc)
                else:
                    rk = (1, sc_eff * 0.12)
            elif (
                mouth_open
                and not lethal_now
                and res.hand_name not in repeatable
                and (rep_can_clear_mouth or sc * min(2.0, float(max(1, sim_state.hands_left))) < remaining_needed * 0.85)
            ):
                rk = (1, sc_eff * 0.15)
            elif (
                has_sharp
                and sim_state.hands_left >= 2
                and not lethal_now
                and res.hand_name in repeatable
                and sim_state.hands.get(res.hand_name) is not None
                and sim_state.hands[res.hand_name].played_this_round == 0
                and not (sim_state.effective_blind_active() and (sim_state.blind.key == "bl_eye" or sim_state.blind.name == "The Eye"))
            ):
                rk = (2, sc_eff * 1.65)
            elif ox_h_sim and sim_state.money >= 8 and res.hand_name == ox_h_sim:
                non_ox_can_clear = (
                    sim_state.hands_left >= 2
                    and max_non_ox_sc * float(sim_state.hands_left) >= remaining_needed * 1.05
                )
                if lethal_now:
                    rk = (2, max_non_ox_sc * 0.95) if non_ox_can_clear else (3, -1e9 + sc)
                elif non_ox_can_clear:
                    rk = (1, sc_eff * 0.25)
                else:
                    rk = (2, sc_eff - min(sc_eff * 0.20, float(sim_state.money) * 40.0))
            elif eye_reserve_active and not lethal_now:
                p_glass_e = sum(
                    1 for pc in p
                    if not pc.hidden and id(pc) not in bh_ids and not pc.debuff and pc.is_glass
                )
                overlap_nuke_e = sum(1 for pc in p if id(pc) in eye_nuke_core_ids)
                if res.hand_name == eye_reserved_hname:
                    rk = (1, sc_eff * 0.05)
                elif overlap_nuke_e == 0 and p_glass_e == 0:
                    rk = (2, max_imm_sc + 1.0 + sc_eff)
                elif overlap_nuke_e == 0 and acr_cnt_sim > 0:
                    rk = (2, sc_eff / (1.0 + 3.0 * float(p_glass_e)))
                elif eye_reserved_hname in ("High Card", "Pair") and (acr_cnt_sim > 0 or p_glass_e == 0):
                    rk = (2, sc_eff / (1.0 + 3.0 * float(p_glass_e) + 2.0 * float(overlap_nuke_e)))
                else:
                    rk = (1, sc_eff * 0.02 / (1.0 + float(p_glass_e) + float(overlap_nuke_e)))
            elif want_d0_flush_preserve and not lethal_now and len(p) >= 2:
                best_kept_draw = 0.0
                for s_chk in ("Spades", "Hearts", "Clubs", "Diamonds"):
                    if s_chk == deb_s_rk:
                        continue
                    ih_s = sum(1 for hc in h if not hc.hidden and not hc.debuff and hc.is_suit(s_chk, smeared=has_sm, ignore_debuff=False))
                    is_anc_s = has_anc_rk and s_chk == anc_suit_rk
                    min_ih_s = 3 if (is_anc_s or is_fl_prim_rk or has_tribe_rk) else (req_f_rk - 1)
                    if ih_s >= min_ih_s and not any(pc.is_suit(s_chk, smeared=has_sm, ignore_debuff=False) for pc in p):
                        ir_s = sum(1 for rc in sim_state.remaining_deck if not rc.debuff and rc.is_suit(s_chk, smeared=has_sm, ignore_debuff=False))
                        if ih_s + ir_s >= req_f_rk:
                            f_cnt = sum(1 for hc in h if not hc.hidden and not hc.debuff and hc.is_suit(s_chk, smeared=has_sm, ignore_debuff=False) and hc.is_face(pareidolia=pareidolia))
                            anc_b = 600.0 if is_anc_s else 0.0
                            best_kept_draw = max(best_kept_draw, max_imm_sc + 500.0 + 400.0 * float(ih_s) + anc_b + 120.0 * float(len(p)) + 40.0 * float(f_cnt))
                rk = (2, best_kept_draw if best_kept_draw > 0.0 else sc_eff)
            else:
                rk = (3 if lethal_now else 2, sc_eff)
        if best_choice is None or rk > best_rank:
            best_rank = rk
            best_choice = (p, h, res)

    assert best_choice is not None
    return best_choice


def _best_eye_cycle_play(state: GameState) -> Optional[List[int]]:
    """On The Eye or locked The Mouth when all plays are debuffed (0 score), dump up to 5 non-out cards."""
    hand = state.hand
    n = len(hand)
    if n < 3:
        return None
    target_k = min(5, n)
    forced = [i for i, c in enumerate(hand) if c.forced_selection]
    if len(forced) > target_k:
        return None
    is_mouth_locked = (
        state.effective_blind_active()
        and (state.blind.key == "bl_mouth" or state.blind.name == "The Mouth")
        and bool(state.blind.only_hand)
    )
    only_h = state.blind.only_hand if is_mouth_locked else None
    smeared_ec = state.has_joker("j_smeared")
    has_sc_ec = state.has_joker("j_shortcut")
    if is_mouth_locked and only_h:
        unplayed_hands = {only_h}
    else:
        unplayed_hands = {hname for hname, hinfo in state.hands.items() if hinfo.played_this_round == 0}
    want_pairs = any(
        h in unplayed_hands for h in ("Pair", "Three of a Kind", "Full House", "Two Pair", "Four of a Kind", "Five of a Kind")
    )
    want_flush = any(
        h in unplayed_hands for h in ("Flush", "Straight Flush", "Flush House", "Flush Five")
    )
    rank_counts = Counter(c.rank_id for c in hand if not c.hidden and not c.is_stone)
    suit_counts = {
        s: sum(1 for c in hand if not c.hidden and c.is_suit(s, smeared=smeared_ec, ignore_debuff=True))
        for s in ("Spades", "Hearts", "Clubs", "Diamonds")
    }
    keep_suits = {s for s, cnt in suit_counts.items() if want_flush and cnt >= 3}
    draw_keep: set[int] = set()
    best_flush_suit = max(suit_counts.items(), key=lambda kv: kv[1])[0] if any(suit_counts.values()) else None
    pair_ranks_ec = sorted([rk for rk, cnt in rank_counts.items() if cnt >= 2], key=lambda rk: (rank_counts[rk], rk), reverse=True)

    if is_mouth_locked and only_h:
        if only_h in ("Flush", "Straight Flush", "Flush House", "Flush Five"):
            if best_flush_suit is not None and suit_counts[best_flush_suit] >= 2:
                suited_idxs = [
                    i for i, c in enumerate(hand)
                    if not c.hidden and c.is_suit(best_flush_suit, smeared=smeared_ec, ignore_debuff=True) and i not in forced
                ]
                if only_h == "Flush Five" and suited_idxs:
                    rc_sf = Counter(hand[i].rank_id for i in suited_idxs if not hand[i].is_stone)
                    if rc_sf:
                        top_sf_rk = max(rc_sf.keys(), key=lambda rk: (rc_sf[rk], rk))
                        draw_keep = {i for i in suited_idxs if not hand[i].is_stone and hand[i].rank_id == top_sf_rk}
                    else:
                        draw_keep = set(suited_idxs)
                elif only_h == "Flush House" and suited_idxs:
                    rc_fh = Counter(hand[i].rank_id for i in suited_idxs if not hand[i].is_stone)
                    fh_prs = sorted([rk for rk, cnt in rc_fh.items() if cnt >= 2], key=lambda rk: (rc_fh[rk], rk), reverse=True)
                    if fh_prs:
                        top_fh = set(fh_prs[:2])
                        draw_keep = {i for i in suited_idxs if not hand[i].is_stone and hand[i].rank_id in top_fh}
                    else:
                        draw_keep = set(suited_idxs)
                else:
                    draw_keep = set(suited_idxs)
        elif only_h == "Straight":
            w_span_ec = 7 if has_sc_ec else 5
            best_cov_ec, best_hi_ec = -1, 14
            for hi_ec in range(14, 4, -1):
                lo_ec = max(1, hi_ec - w_span_ec + 1)
                cov_ec = sum(1 for r_it in range(lo_ec, hi_ec + 1) if rank_counts.get(14 if r_it == 1 else r_it, 0) > 0)
                if cov_ec > best_cov_ec:
                    best_cov_ec, best_hi_ec = cov_ec, hi_ec
            if best_cov_ec >= 2:
                lo_ec = max(1, best_hi_ec - w_span_ec + 1)
                win_rks_ec = {14 if r_it == 1 else r_it for r_it in range(lo_ec, best_hi_ec + 1)}
                for rk_w in win_rks_ec:
                    cand_rk = [
                        i for i, c in enumerate(hand)
                        if not c.hidden and not c.is_stone and c.rank_id == rk_w and i not in forced
                    ]
                    if cand_rk:
                        best_ci = max(cand_rk, key=lambda i: (_keep_value(hand[i], state), hand[i].base_chips))
                        draw_keep.add(best_ci)
        elif only_h in ("Two Pair", "Full House"):
            if len(pair_ranks_ec) >= 2:
                top2_rk = set(pair_ranks_ec[:2])
                draw_keep = {i for i, c in enumerate(hand) if not c.hidden and not c.is_stone and c.rank_id in top2_rk and i not in forced}
            elif len(pair_ranks_ec) == 1:
                top_rk = pair_ranks_ec[0]
                draw_keep = {i for i, c in enumerate(hand) if not c.hidden and not c.is_stone and c.rank_id == top_rk and i not in forced}
            else:
                vis_ns = [i for i, c in enumerate(hand) if not c.hidden and not c.is_stone and i not in forced]
                if vis_ns:
                    best_s1 = max(vis_ns, key=lambda i: (_keep_value(hand[i], state), hand[i].base_chips))
                    draw_keep.add(best_s1)
        elif only_h in ("Three of a Kind", "Four of a Kind", "Five of a Kind"):
            if pair_ranks_ec:
                top_rk = pair_ranks_ec[0]
                draw_keep = {i for i, c in enumerate(hand) if not c.hidden and not c.is_stone and c.rank_id == top_rk and i not in forced}
            else:
                vis_ns = [i for i, c in enumerate(hand) if not c.hidden and not c.is_stone and i not in forced]
                if vis_ns:
                    best_s1 = max(vis_ns, key=lambda i: (_keep_value(hand[i], state), hand[i].base_chips))
                    draw_keep.add(best_s1)
        elif only_h == "Pair":
            vis_ns = sorted(
                [i for i, c in enumerate(hand) if not c.hidden and not c.is_stone and i not in forced],
                key=lambda i: (_keep_value(hand[i], state), hand[i].base_chips),
                reverse=True,
            )
            if vis_ns:
                draw_keep = set(vis_ns[: min(2, max(1, n - target_k))])
    elif want_flush and best_flush_suit is not None and suit_counts[best_flush_suit] >= 4:
        draw_keep = {
            i for i, c in enumerate(hand)
            if not c.hidden and c.is_suit(best_flush_suit, smeared=smeared_ec, ignore_debuff=True) and i not in forced
        }
    elif "Full House" in unplayed_hands and len(pair_ranks_ec) >= 2:
        top2_rk = set(pair_ranks_ec[:2])
        draw_keep = {i for i, c in enumerate(hand) if not c.hidden and not c.is_stone and c.rank_id in top2_rk and i not in forced}
    elif want_pairs and pair_ranks_ec:
        top_rk = pair_ranks_ec[0]
        draw_keep = {i for i, c in enumerate(hand) if not c.hidden and not c.is_stone and c.rank_id == top_rk and i not in forced}
    elif want_flush and best_flush_suit is not None and suit_counts[best_flush_suit] == 3:
        draw_keep = {
            i for i, c in enumerate(hand)
            if not c.hidden and c.is_suit(best_flush_suit, smeared=smeared_ec, ignore_debuff=True) and i not in forced
        }
    protect_face_idxs: set[int] = set()
    if state.has_joker("j_photograph") or state.has_joker("j_triboulet"):
        pareid_ec = state.has_joker("j_pareidolia")
        face_cands_ec = [
            i for i, c in enumerate(hand)
            if not c.hidden and not c.debuff and not c.is_stone and i not in forced and c.is_face(pareidolia=pareid_ec)
        ]
        face_cands_ec.sort(
            key=lambda i: (
                rank_counts[hand[i].rank_id],
                1 if (hand[i].is_glass or hand[i].is_steel or hand[i].seal == "Red") else 0,
                hand[i].rank_id,
            ),
            reverse=True,
        )
        protect_face_idxs = set(face_cands_ec[:2])

    ordered_idxs = sorted(
        range(n),
        key=lambda idx: (
            1 if idx in forced else 0,
            -_keep_value(hand[idx], state) * 10.0
            - (140.0 if idx in draw_keep else 0.0)
            - (95.0 if idx in protect_face_idxs else 0.0)
            - (80.0 if (not hand[idx].hidden and not hand[idx].is_stone and want_pairs and rank_counts[hand[idx].rank_id] >= 2) else 0.0)
            - (60.0 if (not hand[idx].hidden and any(hand[idx].is_suit(s_k, smeared=smeared_ec, ignore_debuff=True) for s_k in keep_suits)) else 0.0),
            -(float(hand[idx].base_chips) if not hand[idx].hidden else 0.0),
        ),
        reverse=True,
    )
    dumpable_ec = [i for i in ordered_idxs if i not in draw_keep or i in forced]
    if dumpable_ec:
        return [hand[i].index for i in dumpable_ec[: min(target_k, len(dumpable_ec))]]
    if is_mouth_locked:
        return [hand[ordered_idxs[0]].index]
    return [hand[i].index for i in ordered_idxs[:target_k]]
