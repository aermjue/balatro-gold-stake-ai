"""Optimal Joker and Played-Card ordering (including Blueprint & Brainstorm)."""
from __future__ import annotations

import copy
import itertools
import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from balatro_ai.engine.cards import GameState, JokerCard, PlayingCard
from balatro_ai.engine.joker_metadata import (
    BLUEPRINT_INCOMPATIBLE_KEYS,
    CARD_HELD_XMULT_KEYS as _CARD_HELD_XMULT_KEYS,
    CARD_MULT_KEYS as _CARD_MULT_KEYS,
    JOKER_FUTURE_ROLES,
    MULT_JOKER_KEYS as _MULT_KEYS,
    RETRIGGER_JOKER_KEYS as _RETRIGGER_JOKER_KEYS,
    XMULT_JOKER_KEYS as _XMULT_KEYS,
)
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import ScoreResult, score_hand
from balatro_ai.solver.archetype import infer_primary_hand_and_suit


def _is_mult_joker(j: JokerCard, copyable_only: bool = False) -> bool:
    ab = j.ability
    return (
        (not copyable_only and j.edition == "holo")
        or float(ab.get("mult", 0) or 0) > 0
        or float(ab.get("t_mult", 0) or 0) > 0
        or j.key in _MULT_KEYS
    )


def _is_xmult_joker(j: JokerCard, has_baseball: bool = False, copyable_only: bool = False) -> bool:
    ab = j.ability
    return (
        (not copyable_only and j.edition == "polychrome")
        or (not copyable_only and has_baseball and j.rarity == 2 and not j.hidden)
        or float(ab.get("x_mult", 1.0) or 1.0) > 1.0
        or float(ab.get("Xmult", 1.0) or 1.0) > 1.0
        or float(ab.get("caino_xmult", 1.0) or 1.0) > 1.0
        or j.key in _XMULT_KEYS
    )


def _affine_tier(j: JokerCard, has_baseball: bool = False, copyable_only: bool = False) -> int:
    """Exact two-stage affine-map tier across Stage-3/4 card triggers and Stage-5 joker triggers."""
    if j.hidden:
        return 2
    if j.key == "j_brainstorm":
        return 0
    if j.key == "j_blueprint":
        return 4
    c_m = j.key in _CARD_MULT_KEYS
    c_x = j.key in _CARD_HELD_XMULT_KEYS
    is_m = _is_mult_joker(j, copyable_only=copyable_only)
    is_x = _is_xmult_joker(j, has_baseball=has_baseball, copyable_only=copyable_only)
    if (c_m and is_x) or (is_m and is_x) or (c_x and is_m):
        return 4
    if c_x:
        return 6
    if is_x:
        return 5
    if c_m:
        return 1
    if is_m:
        return 3
    return 2


def _joker_tier(j: JokerCard) -> int:
    """Heuristic left-to-right ordering tier when exact permutation space is large."""
    return _affine_tier(j, has_baseball=False)


def _est_add_mult(j: JokerCard, state: GameState, n_jokers: int, copyable_only: bool = False) -> float:
    """Estimate additive +Mult contribution for sorting mixed (+Mult & xMult) jokers."""
    ab = j.ability
    ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
    m = float(ab.get("mult") or ab.get("t_mult") or ex.get("mult") or 0.0)
    if j.key == "j_abstract":
        m += float(ab.get("extra", 3) or 3) * n_jokers
    elif j.key == "j_fortune_teller":
        m = max(m, float(state.tarots_used))
    elif j.key == "j_supernova":
        m = max(m, float(max((h.played for h in state.hands.values()), default=0) + 1))
    elif j.key == "j_bootstraps":
        dol = float(ex.get("dollars", 5) or 5)
        m = float(ex.get("mult", 2) or 2) * max(0, int(state.money // dol))
    elif j.key == "j_erosion":
        deck_n = len(state.full_deck) if state.full_deck else state.starting_deck_size
        m = float(ab.get("extra", 4) or 4) * max(0, state.starting_deck_size - deck_n)
    elif j.key == "j_misprint":
        m = 0.5 * (float(ex.get("min", 0)) + float(ex.get("max", 23)))
    if not copyable_only and j.edition == "holo":
        m += 10.0
    return m


def _est_prob_reach_target(
    state: GameState,
    jokers: Sequence[JokerCard],
    res: ScoreResult,
    target_remaining: float,
) -> float:
    """Exact/analytical probability that a single scored hand reaches `target_remaining`."""
    if res.debuffed_hand:
        return 0.0
    min_s = float(res.min_score)
    max_s = float(res.max_score)
    if min_s >= target_remaining:
        return 1.0
    if max_s < target_remaining:
        return 0.0
    if max_s <= min_s + 0.5:
        return 1.0 if float(res.expected_score) >= target_remaining else 0.0

    prob_normal = float(state.probabilities_normal or 1.0)
    has_sm = any(not j.debuff and not j.hidden and j.key == "j_smeared" for j in jokers)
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
        jk = eff_j.key
        if jk == "j_bloodstone":
            bs_instances += 1
            ex = eff_j.ability.get("extra", {}) if isinstance(eff_j.ability.get("extra"), dict) else {}
            bs_odds = float(ex.get("odds", 2) or 2)
            bs_xm = float(ex.get("Xmult", 1.5) or 1.5)
        elif jk == "j_misprint":
            has_misprint = True
        elif jk == "j_space":
            has_space = True
        elif jk == "j_sock_and_buskin":
            sock_extra += int(eff_j.ability.get("extra", 1) or 1)
        elif jk == "j_hanging_chad":
            chad_extra += int(eff_j.ability.get("extra", 2) or 2)
        elif jk == "j_dusk" and state.hands_left <= 1:
            dusk_extra += int(eff_j.ability.get("extra", 1) or 1)
        elif jk in ("j_selzer", "j_seltzer"):
            ex_sz = eff_j.ability.get("extra")
            sz_rem = int(1 if ex_sz is None else (ex_sz.get("hands", 1) if isinstance(ex_sz, dict) else ex_sz))
            if sz_rem > 0:
                selzer_extra += 1
        elif jk == "j_hack":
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
        if dusk_extra and state.hands_left <= 1:
            reps += dusk_extra
        if selzer_extra:
            reps += selzer_extra
        if hack_extra and not card.is_stone and not card.hidden and card.rank_id in (2, 3, 4, 5):
            reps += hack_extra
        if bs_instances > 0 and card.is_suit("Hearts", smeared=has_sm):
            n_bs_trigs += reps * bs_instances
        if not has_vamp and card.is_lucky:
            n_lk_trigs += reps

    def _binom_pmf(n_tr: int, p_tr: float) -> List[float]:
        q_tr = 1.0 - p_tr
        return [math.comb(n_tr, k) * (p_tr ** k) * (q_tr ** (n_tr - k)) for k in range(n_tr + 1)]

    if n_bs_trigs > 0 and n_lk_trigs == 0 and not has_misprint and not has_space:
        p_bs = min(1.0, prob_normal / max(1.0, bs_odds))
        denom = (bs_xm ** n_bs_trigs) - 1.0
        if denom <= 1e-9:
            return 1.0 if min_s >= target_remaining else 0.0
        pmf = _binom_pmf(n_bs_trigs, p_bs)
        prob_hit = 0.0
        if state.deck == "b_plasma":
            s0 = math.sqrt(max(0.0, min_s))
            s1 = math.sqrt(max(0.0, max_s))
            for k, pk in enumerate(pmf):
                frac = ((bs_xm ** k) - 1.0) / denom
                val_sq = s0 + (s1 - s0) * frac
                if val_sq * val_sq >= target_remaining:
                    prob_hit += pk
        else:
            span = max_s - min_s
            for k, pk in enumerate(pmf):
                frac = ((bs_xm ** k) - 1.0) / denom
                if min_s + span * frac >= target_remaining:
                    prob_hit += pk
        return prob_hit

    if n_lk_trigs > 0 and n_bs_trigs == 0 and not has_misprint and not has_space:
        p_lk = min(1.0, prob_normal / 5.0)
        pmf = _binom_pmf(n_lk_trigs, p_lk)
        span = max_s - min_s
        prob_hit = 0.0
        for k, pk in enumerate(pmf):
            if min_s + span * (float(k) / float(n_lk_trigs)) >= target_remaining:
                prob_hit += pk
        return prob_hit

    if n_bs_trigs > 0 and n_lk_trigs > 0:
        p_bs = min(1.0, prob_normal / max(1.0, bs_odds))
        p_lk = min(1.0, prob_normal / 5.0)
        denom = (bs_xm ** n_bs_trigs) - 1.0
        span = max_s - min_s
        if (n_bs_trigs + 1) * (n_lk_trigs + 1) <= 400:
            pmf_bs = _binom_pmf(n_bs_trigs, p_bs)
            pmf_lk = _binom_pmf(n_lk_trigs, p_lk)
            prob_hit = 0.0
            for kb, pkb in enumerate(pmf_bs):
                frac_bs = ((bs_xm ** kb) - 1.0) / denom if denom > 1e-9 else 0.0
                for kl, pkl in enumerate(pmf_lk):
                    frac_lk = float(kl) / float(n_lk_trigs)
                    if min_s + span * (0.75 * frac_bs + 0.25 * frac_lk) >= target_remaining:
                        prob_hit += pkb * pkl
            return prob_hit
        rng_l = random.Random(20261218)
        hits = 0
        for _ in range(64):
            kb = sum(1 for _ in range(n_bs_trigs) if rng_l.random() < p_bs)
            kl = sum(1 for _ in range(n_lk_trigs) if rng_l.random() < p_lk)
            frac_bs = ((bs_xm ** kb) - 1.0) / denom if denom > 1e-9 else 0.0
            frac_lk = float(kl) / float(n_lk_trigs)
            if min_s + span * (0.75 * frac_bs + 0.25 * frac_lk) >= target_remaining:
                hits += 1
        return float(hits) / 64.0

    if has_misprint and n_bs_trigs == 0 and n_lk_trigs == 0 and not has_space:
        return max(0.0, min(1.0, (max_s - target_remaining) / (max_s - min_s)))

    return max(0.0, min(1.0, (float(res.expected_score) - min_s) / (max_s - min_s)))


def optimize_joker_order(
    state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    target_remaining: Optional[float] = None,
) -> Tuple[List[int], ScoreResult]:
    """Return 1-based joker permutation order and resulting ScoreResult."""
    jokers = state.jokers
    n = len(jokers)
    if n == 0:
        return [], score_hand(state, played, held, [])
    if any(j.hidden for j in jokers):
        return list(range(1, n + 1)), score_hand(state, played, held, jokers)
    if n == 1:
        return [1], score_hand(state, played, held, jokers)

    has_baseball = any((not j.hidden and not j.debuff and j.key == "j_baseball") for j in jokers)
    has_midas_vamp = any(j.key == "j_midas_mask" for j in jokers) and any(j.key == "j_vampire" for j in jokers)

    def _select_best_perm(
        perms: Sequence[List[int]],
        use_tie: bool = True,
    ) -> Tuple[List[int], ScoreResult]:
        evals: List[Tuple[List[int], List[JokerCard], ScoreResult, int]] = []
        any_reach = False
        any_guar_lethal = False
        for perm in perms:
            ordered = [jokers[i] for i in perm]
            res = score_hand(state, played, held, ordered)
            tie = sum(pos * _affine_tier(jokers[idx], has_baseball) for pos, idx in enumerate(perm)) if use_tie else 0
            evals.append((perm, ordered, res, tie))
            if not res.debuffed_hand and target_remaining is not None:
                if float(res.max_score) >= target_remaining:
                    any_reach = True
                if float(res.min_score) >= target_remaining:
                    any_guar_lethal = True

        if target_remaining is not None and state.hands_left <= 1 and any_reach:
            assert target_remaining is not None
            best_item = max(
                evals,
                key=lambda item: (
                    0 if item[2].debuffed_hand else 1,
                    round(_est_prob_reach_target(state, item[1], item[2], target_remaining), 6),
                    item[2].expected_score,
                    item[2].min_score,
                    item[3],
                ),
            )
            return [i + 1 for i in best_item[0]], best_item[2]

        if target_remaining is not None and any_guar_lethal:
            assert target_remaining is not None
            best_item = max(
                evals,
                key=lambda item: (
                    0 if item[2].debuffed_hand else 1,
                    1 if (not item[2].debuffed_hand and float(item[2].min_score) >= target_remaining) else 0,
                    item[2].expected_score,
                    item[2].min_score,
                    item[3],
                ),
            )
            return [i + 1 for i in best_item[0]], best_item[2]

        best_item = max(
            evals,
            key=lambda item: (item[2].expected_score, item[2].min_score, item[3]),
        )
        return [i + 1 for i in best_item[0]], best_item[2]

    if has_midas_vamp and n <= 5:
        all_perms = [list(range(n))]
        seen_mv = {tuple(all_perms[0])}
        for p in itertools.permutations(range(n)):
            if p not in seen_mv:
                seen_mv.add(p)
                all_perms.append(list(p))
        return _select_best_perm(all_perms, use_tie=True)

    fixed = [
        i for i in range(n)
        if jokers[i].debuff or jokers[i].hidden or jokers[i].key not in ("j_blueprint", "j_brainstorm")
    ]
    copiers = [
        i for i in range(n)
        if not jokers[i].debuff and not jokers[i].hidden and jokers[i].key in ("j_blueprint", "j_brainstorm")
    ]

    t0: List[int] = []
    t1: List[int] = []
    t3: List[int] = []
    t4: List[int] = []
    t5: List[int] = []
    t6: List[int] = []
    for i in fixed:
        tr = _affine_tier(jokers[i], has_baseball=has_baseball)
        if tr == 1:
            t0.append(i)
        elif tr == 2:
            t1.append(i)
        elif tr == 3:
            t3.append(i)
        elif tr == 4:
            t4.append(i)
        elif tr == 5:
            t5.append(i)
        else:
            t6.append(i)

    if has_midas_vamp and n > 5:
        t5.sort(key=lambda i: 0 if jokers[i].key == "j_midas_mask" else 1)

    if len(t4) <= 1:
        t4_orders: List[List[int]] = [t4]
    elif len(t4) <= (4 if not copiers else 3):
        t4_orders = [list(p) for p in itertools.permutations(t4)]
    else:
        t4_desc = sorted(t4, key=lambda i: _est_add_mult(jokers[i], state, n), reverse=True)
        t4_orders = [t4_desc, list(reversed(t4_desc))]

    def _with_midas_before_vamp(seq: List[int]) -> List[List[int]]:
        if not has_midas_vamp:
            return [seq]
        v_pos = next((pos for pos, idx in enumerate(seq) if jokers[idx].key == "j_vampire"), None)
        m_idxs = [idx for pos, idx in enumerate(seq) if jokers[idx].key == "j_midas_mask" and v_pos is not None and pos > v_pos]
        if not m_idxs or v_pos is None:
            return [seq]
        moved = [idx for idx in seq if idx not in set(m_idxs)]
        ins_pos = next((pos for pos, idx in enumerate(moved) if jokers[idx].key == "j_vampire"), len(moved))
        return [seq, moved[:ins_pos] + m_idxs + moved[ins_pos:]]

    if not copiers:
        if len(t4_orders) == 1 and not has_midas_vamp:
            order = t0 + t1 + t3 + t4_orders[0] + t5 + t6
            ordered = [jokers[i] for i in order]
            return [i + 1 for i in order], score_hand(state, played, held, ordered)
        cand_no_cop: List[List[int]] = []
        for p4 in t4_orders:
            cand_no_cop.extend(_with_midas_before_vamp(t0 + t1 + t3 + p4 + t5 + t6))
        return _select_best_perm(cand_no_cop, use_tie=False)

    compat_set = {
        i for i in fixed
        if not jokers[i].debuff and not jokers[i].hidden and jokers[i].key not in BLUEPRINT_INCOMPATIBLE_KEYS
    }
    if not compat_set:
        order = t0 + t1 + t3 + t4_orders[0] + t5 + t6 + copiers
        return [i + 1 for i in order], score_hand(state, played, held, [jokers[i] for i in order])

    def _copier_ed_key(idx_c: int) -> int:
        ed_c = jokers[idx_c].edition
        return 0 if ed_c == "holo" else (2 if ed_c == "polychrome" else 1)

    bps = sorted((i for i in copiers if jokers[i].key == "j_blueprint"), key=_copier_ed_key)
    bss = sorted((i for i in copiers if jokers[i].key == "j_brainstorm"), key=_copier_ed_key)
    has_poly_bp = any(jokers[i].edition == "polychrome" for i in bps)
    has_holo_bp = any(jokers[i].edition == "holo" for i in bps)
    x_tier_set = set(t4) | set(t5) | set(t6)

    candidate_bases: List[List[int]] = []
    seen_bases: set[Tuple[int, ...]] = set()

    def _add_base(b: List[int]) -> None:
        tb = tuple(b)
        if tb not in seen_bases:
            seen_bases.add(tb)
            candidate_bases.append(b)

    pre_x_fixed = t0 + t1 + t3
    post_x_fixed = t5 + t6
    for p4 in t4_orders:
        for f_ord in _with_midas_before_vamp(pre_x_fixed + p4 + post_x_fixed):
            _add_base(f_ord)
            if has_poly_bp and len(pre_x_fixed) >= 2:
                # Allow Polychrome Blueprint copying a pre-xMult target to sit right before xMult tier
                for t_m in pre_x_fixed:
                    if t_m in compat_set:
                        _add_base([x for x in pre_x_fixed if x != t_m] + [t_m] + p4 + post_x_fixed)
            if has_holo_bp and (len(post_x_fixed) >= 2 or (p4 and post_x_fixed)):
                # Allow Holo Blueprint copying an xMult target to sit before p4 / other xMult jokers
                for t_x in post_x_fixed:
                    if t_x in compat_set:
                        _add_base(pre_x_fixed + [t_x] + p4 + [x for x in post_x_fixed if x != t_x])
                        if p4:
                            _add_base(pre_x_fixed + p4 + [t_x] + [x for x in post_x_fixed if x != t_x])
            if bss:
                for t in f_ord:
                    if t in compat_set:
                        _add_base([t] + [x for x in f_ord if x != t])

    cand_perms: List[List[int]] = []
    seen_perms: set[Tuple[int, ...]] = set()

    def _add_perm(p: List[int]) -> None:
        tp = tuple(p)
        if tp not in seen_perms:
            seen_perms.add(tp)
            cand_perms.append(p)

    def _emit_with_bss(seq: List[int]) -> None:
        if not bss:
            _add_perm(seq)
            return
        # 1. End of lineup (optimal when Brainstorm copies xMult / retrigger)
        _add_perm(seq + bss)
        # 2. Immediately after slot 0 (optimal when Brainstorm is Holo or copies slot-0 +Mult before mixed/xMult)
        if len(seq) >= 2:
            _add_perm([seq[0]] + bss + seq[1:])
        # 3. Immediately before the first t4/t5 (or Polychrome Blueprint) slot after slot 0
        #    (optimal when Polychrome Brainstorm copies slot-0 +Mult after other t3 +Mult jokers!)
        split_x = next(
            (
                pos for pos in range(1, len(seq))
                if seq[pos] in x_tier_set or (seq[pos] in bps and jokers[seq[pos]].edition == "polychrome")
            ),
            None,
        )
        if split_x is not None and split_x > 1:
            _add_perm(seq[:split_x] + bss + seq[split_x:])

    for base in candidate_bases:
        if not bps:
            _emit_with_bss(base)
        else:
            if bss and base:
                # Chain Blueprint -> Brainstorm -> slot 0 (at end, after slot 0, or right before xMult tier)
                _add_perm(base + bps + bss)
                if len(base) >= 2:
                    _add_perm([base[0]] + bps + bss + base[1:])
                split_bs = next((pos for pos in range(1, len(base)) if base[pos] in x_tier_set), None)
                if split_bs is not None and split_bs > 1:
                    _add_perm(base[:split_bs] + bps + bss + base[split_bs:])
            compat_pos = [pos for pos, idx in enumerate(base) if idx in compat_set]
            for pos in compat_pos:
                _emit_with_bss(base[:pos] + bps + base[pos:])
            if len(bps) == 2 and len(compat_pos) >= 2:
                b0, b1 = [bps[0]], [bps[1]]
                diff_bp_ed = jokers[bps[0]].edition != jokers[bps[1]].edition
                for p1_idx in range(len(compat_pos)):
                    pos1 = compat_pos[p1_idx]
                    for p2_idx in range(p1_idx + 1, len(compat_pos)):
                        pos2 = compat_pos[p2_idx]
                        _emit_with_bss(base[:pos1] + b0 + base[pos1:pos2] + b1 + base[pos2:])
                        if diff_bp_ed:
                            _emit_with_bss(base[:pos1] + b1 + base[pos1:pos2] + b0 + base[pos2:])
            if not compat_pos:
                _emit_with_bss(base + bps)

    if not cand_perms:
        _add_perm(t0 + t1 + t3 + t4_orders[0] + t5 + t6 + copiers)

    return _select_best_perm(cand_perms, use_tie=True)


def _card_chad_priority(
    card: PlayingCard,
    has_photo: bool,
    pareidolia: bool,
    state: Optional[GameState] = None,
) -> float:
    """Priority score for being placed leftmost when Hanging Chad / first-card effects apply."""
    if card.debuff:
        return -100.0
    if card.hidden:
        if (
            state is not None
            and state.effective_blind_active()
            and (state.blind.key == "bl_mark" or state.blind.name == "The Mark")
        ):
            # On The Mark, drawn face-down cards are guaranteed face cards (J/Q/K)!
            return (
                10.0
                + (200.0 if has_photo else 0.0)
                + (120.0 if state.has_joker("j_triboulet") else 0.0)
                + (25.0 if state.has_joker("j_smiley") else 0.0)
                + (25.0 if state.has_joker("j_business") else 0.0)
                + (15.0 if state.has_joker("j_scary_face") else 0.0)
            )
        return -100.0
    score = float(card.base_chips)
    if has_photo and card.is_face(pareidolia=pareidolia):
        score += 200.0
    if card.is_glass:
        score += 120.0
    if card.edition == "polychrome":
        score += 90.0
    elif card.edition == "holo":
        score += 45.0
    elif card.edition == "foil":
        score += 25.0
    if state is not None:
        smeared = state.has_joker("j_smeared")
        if state.has_joker("j_triboulet") and not card.is_stone and card.rank_id in (12, 13):
            score += 180.0
        if state.has_joker("j_idol"):
            ir = state.targets.get("idol_rank")
            isuit = state.targets.get("idol_suit")
            if ir and isuit and not card.is_stone and card.rank == ir and card.is_suit(isuit, smeared=smeared):
                score += 180.0
        if state.has_joker("j_bloodstone") and card.is_suit("Hearts", smeared=smeared):
            score += 75.0
        if state.has_joker("j_ancient"):
            asuit = state.targets.get("ancient_suit")
            if asuit and card.is_suit(asuit, smeared=smeared):
                score += 75.0
        if state.has_joker("j_wee") and not card.is_stone and card.rank_id == 2:
            score += 60.0
        if state.has_joker("j_ticket") and card.is_gold:
            score += 40.0
        if state.has_joker("j_business") and card.is_face(pareidolia=pareidolia):
            score += 25.0
        if state.has_joker("j_rough_gem") and card.is_suit("Diamonds", smeared=smeared):
            score += 25.0
        if state.has_joker("j_scholar") and not card.is_stone and card.rank_id == 14:
            score += 30.0
        if state.has_joker("j_smiley") and card.is_face(pareidolia=pareidolia):
            score += 25.0
        if state.has_joker("j_fibonacci") and not card.is_stone and card.rank_id in (2, 3, 5, 8, 14):
            score += 25.0
    if card.is_lucky:
        score += 35.0
    if card.is_mult:
        score += 20.0
    if card.is_bonus:
        score += 15.0
    if card.seal == "Red":
        score += 30.0
    elif card.seal == "Gold":
        score += 15.0
    return score


def optimize_play_and_joker_order(
    state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    fixed_joker_order: bool = False,
    target_remaining: Optional[float] = None,
) -> Tuple[List[PlayingCard], List[int], ScoreResult]:
    """Optimize left-to-right order of played cards AND joker order."""
    default_order = list(range(1, len(state.jokers) + 1))
    if len(played) <= 1:
        if fixed_joker_order:
            return list(played), default_order, score_hand(state, played, held, state.jokers)
        j_order, res = optimize_joker_order(state, played, held, target_remaining=target_remaining)
        return list(played), j_order, res

    pareidolia = state.has_joker("j_pareidolia")
    has_photo = state.has_joker("j_photograph")
    has_chad = state.has_joker("j_hanging_chad")
    smeared = state.has_joker("j_smeared")
    has_trib = state.has_joker("j_triboulet")
    has_idol = state.has_joker("j_idol")
    idol_r = state.targets.get("idol_rank") if has_idol else None
    idol_s = state.targets.get("idol_suit") if has_idol else None
    has_blood = state.has_joker("j_bloodstone")
    has_anc = state.has_joker("j_ancient")
    anc_s = state.targets.get("ancient_suit") if has_anc else None
    has_vamp = state.has_joker("j_vampire")
    prob_norm_o = float(state.probabilities_normal or 1.0)
    is_mark_o = state.effective_blind_active() and (state.blind.key == "bl_mark" or state.blind.name == "The Mark")

    n_smiley_o = _count_joker_key_copies(state.jokers, "j_smiley")
    n_fib_o = _count_joker_key_copies(state.jokers, "j_fibonacci")
    n_even_o = _count_joker_key_copies(state.jokers, "j_even_steven")
    n_schol_o = _count_joker_key_copies(state.jokers, "j_scholar")
    n_wt_o = _count_joker_key_copies(state.jokers, "j_walkie_talkie")
    n_onyx_o = _count_joker_key_copies(state.jokers, "j_onyx_agate")
    n_greedy_o = _count_joker_key_copies(state.jokers, "j_greedy_joker")
    n_lusty_o = _count_joker_key_copies(state.jokers, "j_lusty_joker")
    n_wrath_o = _count_joker_key_copies(state.jokers, "j_wrathful_joker")
    n_glut_o = _count_joker_key_copies(state.jokers, "j_gluttenous_joker")
    n_trib_o = max(1, _count_joker_key_copies(state.jokers, "j_triboulet")) if has_trib else 0
    n_idol_o = max(1, _count_joker_key_copies(state.jokers, "j_idol")) if has_idol else 0
    n_blood_o = max(1, _count_joker_key_copies(state.jokers, "j_bloodstone")) if has_blood else 0
    n_anc_o = max(1, _count_joker_key_copies(state.jokers, "j_ancient")) if has_anc else 0
    p_bs_o = min(1.0, prob_norm_o / 2.0)

    def _card_stage3_add_mult(c: PlayingCard) -> float:
        if c.debuff:
            return 0.0
        if c.hidden:
            return 5.0 * float(n_smiley_o) if is_mark_o else 0.0
        add_m = 0.0
        if not has_vamp:
            if c.is_mult:
                add_m += 4.0
            elif c.is_lucky:
                add_m += 20.0 * min(1.0, prob_norm_o / 5.0)
        if c.edition == "holo":
            add_m += 10.0
        if n_smiley_o > 0 and c.is_face(pareidolia=pareidolia):
            add_m += 5.0 * float(n_smiley_o)
        if not c.is_stone:
            if n_fib_o > 0 and c.rank_id in (2, 3, 5, 8, 14):
                add_m += 8.0 * float(n_fib_o)
            if n_even_o > 0 and 2 <= c.rank_id <= 10 and c.rank_id % 2 == 0:
                add_m += 4.0 * float(n_even_o)
            if n_schol_o > 0 and c.rank_id == 14:
                add_m += 4.0 * float(n_schol_o)
            if n_wt_o > 0 and c.rank_id in (4, 10):
                add_m += 4.0 * float(n_wt_o)
        if n_onyx_o > 0 and c.is_suit("Clubs", smeared=smeared):
            add_m += 7.0 * float(n_onyx_o)
        if n_greedy_o > 0 and c.is_suit("Diamonds", smeared=smeared):
            add_m += 3.0 * float(n_greedy_o)
        if n_lusty_o > 0 and c.is_suit("Hearts", smeared=smeared):
            add_m += 3.0 * float(n_lusty_o)
        if n_wrath_o > 0 and c.is_suit("Spades", smeared=smeared):
            add_m += 3.0 * float(n_wrath_o)
        if n_glut_o > 0 and c.is_suit("Clubs", smeared=smeared):
            add_m += 3.0 * float(n_glut_o)
        if c.seal == "Red":
            add_m *= 2.0
        return add_m

    def _card_stage3_xmult(c: PlayingCard) -> float:
        if c.debuff:
            return 1.0
        if c.hidden:
            return (1.0 + (2.0 ** n_trib_o - 1.0) * (2.0 / 3.0)) if (is_mark_o and n_trib_o > 0) else 1.0
        xm = 1.0
        if c.is_glass and not has_vamp:
            xm *= 2.0
        if c.edition == "polychrome":
            xm *= 1.5
        if n_trib_o > 0 and not c.is_stone and c.rank_id in (12, 13):
            xm *= 2.0 ** n_trib_o
        if n_idol_o > 0 and idol_r and idol_s and not c.is_stone and c.rank == idol_r and c.is_suit(idol_s, smeared=smeared):
            xm *= 2.0 ** n_idol_o
        if n_blood_o > 0 and c.is_suit("Hearts", smeared=smeared):
            xm *= (1.0 + 0.5 * p_bs_o) ** n_blood_o
        if n_anc_o > 0 and anc_s and c.is_suit(anc_s, smeared=smeared):
            xm *= 1.5 ** n_anc_o
        if c.seal == "Red" and xm > 1.0:
            xm = xm * xm
        return xm

    def _is_card_xmult(c: PlayingCard) -> bool:
        if c.debuff:
            return False
        if c.is_glass or c.edition == "polychrome":
            return True
        if has_trib and not c.is_stone and c.rank_id in (12, 13):
            return True
        if has_idol and idol_r and idol_s and not c.is_stone and c.rank == idol_r and c.is_suit(idol_s, smeared=smeared):
            return True
        if has_blood and c.is_suit("Hearts", smeared=smeared):
            return True
        if has_anc and anc_s and c.is_suit(anc_s, smeared=smeared):
            return True
        return False

    has_xmult_card = any(_is_card_xmult(c) or (not c.debuff and has_photo and c.is_face(pareidolia=pareidolia)) for c in played)

    candidates: List[List[PlayingCard]] = [list(played)]
    if has_chad or has_photo or has_xmult_card:
        # 1. Highest Chad/Photo/card-trigger priority first
        by_chad = sorted(
            played,
            key=lambda c: _card_chad_priority(c, has_photo=has_photo, pareidolia=pareidolia, state=state),
            reverse=True,
        )
        candidates.append(by_chad)

        # 2. Exact Stage-3 (+Mult desc, xMult asc) ordering — works even when ALL cards trigger Bloodstone/Ancient/Triboulet!
        s3_add = {id(c): _card_stage3_add_mult(c) for c in played}
        s3_xm = {id(c): _card_stage3_xmult(c) for c in played}
        by_s3 = sorted(played, key=lambda c: (-s3_add[id(c)], s3_xm[id(c)]))
        candidates.append(by_s3)
        by_s3_affine = sorted(
            played,
            key=lambda c: (0 if s3_xm[id(c)] <= 1.0 + 1e-9 else 1, -s3_add[id(c)], s3_xm[id(c)]),
        )
        candidates.append(by_s3_affine)

        # 3. +Mult / non-xMult cards BEFORE card-level xMult triggers (Glass, Polychrome, Triboulet, Idol, Bloodstone, Ancient)
        non_x = [c for c in played if not _is_card_xmult(c)]
        only_x = [c for c in played if _is_card_xmult(c)]
        if non_x and only_x:
            candidates.append(non_x + only_x)

        if has_chad and len(played) <= 5:
            # Evaluate every single-card Hanging Chad lead candidate (n <= 5) with Stage-3 sorted tail
            for lead in played:
                rest = [c for c in played if c is not lead]
                candidates.append([lead] + rest)
                candidates.append([lead] + [c for c in by_s3 if c is not lead])
                candidates.append([lead] + [c for c in by_s3_affine if c is not lead])
                if non_x and only_x:
                    candidates.append(
                        [lead]
                        + [c for c in non_x if c is not lead]
                        + [c for c in only_x if c is not lead]
                    )

        if has_photo:
            face_cands = [c for c in played if not c.debuff and c.is_face(pareidolia=pareidolia)]
            face_cands.sort(
                key=lambda c: (1 if c.seal == "Red" else 0, 1 if c.is_glass else 0, 1 if c.edition == "polychrome" else 0, 1 if _is_card_xmult(c) else 0),
                reverse=True,
            )
            faces_first = face_cands + [c for c in played if c not in face_cands]
            candidates.append(faces_first)
            non_face_non_x = [c for c in non_x if not (c.is_face(pareidolia=pareidolia) and not c.debuff)]
            face_non_x = [c for c in face_cands if not _is_card_xmult(c)]
            non_face_s3 = [c for c in by_s3 if not (c.is_face(pareidolia=pareidolia) and not c.debuff)]
            candidates.append(non_face_non_x + face_non_x + only_x)
            for first_face in face_cands:
                rem_non_x_faces = [c for c in face_non_x if c is not first_face]
                rem_only_x = [c for c in only_x if c is not first_face]
                candidates.append(non_face_non_x + [first_face] + rem_non_x_faces + rem_only_x)
                candidates.append([first_face] + [c for c in non_x if c is not first_face] + rem_only_x)
                candidates.append(
                    non_face_s3
                    + [first_face]
                    + [c for c in by_s3 if c is not first_face and c not in non_face_s3]
                )
                candidates.append([first_face] + [c for c in by_s3 if c is not first_face])

    def _card_sig(c: PlayingCard) -> Tuple[object, ...]:
        return (c.rank_id, c.suit, c.enhancement, c.edition, c.seal, c.debuff, c.hidden, c.bonus_chips)

    # Deduplicate by structural card-profile sequence (and card object identity)
    eval_cands: List[Tuple[List[PlayingCard], List[int], ScoreResult, float]] = []
    seen_seqs: set[Tuple[Tuple[object, ...], ...]] = set()
    any_reach_c = False
    any_guar_lethal_c = False
    for cand in candidates:
        sig = tuple(_card_sig(c) for c in cand)
        if sig in seen_seqs:
            continue
        seen_seqs.add(sig)
        if fixed_joker_order:
            j_order, res = default_order, score_hand(state, cand, held, state.jokers)
        else:
            j_order, res = optimize_joker_order(state, cand, held, target_remaining=target_remaining)
        chad_tie = _card_chad_priority(cand[0], has_photo=has_photo, pareidolia=pareidolia, state=state) if has_chad else 0.0
        eval_cands.append((cand, j_order, res, chad_tie))
        if not res.debuffed_hand and target_remaining is not None:
            if float(res.max_score) >= target_remaining:
                any_reach_c = True
            if float(res.min_score) >= target_remaining:
                any_guar_lethal_c = True

    if target_remaining is not None and state.hands_left <= 1 and any_reach_c:
        def _surv_card_key(item: Tuple[List[PlayingCard], List[int], ScoreResult, float]) -> Tuple[int, float, float, int, float]:
            _, j_ord_i, res_i, c_tie = item
            ord_j_i = (
                [state.jokers[idx - 1] for idx in j_ord_i]
                if (not fixed_joker_order and len(j_ord_i) == len(state.jokers))
                else state.jokers
            )
            p_hit = _est_prob_reach_target(state, ord_j_i, res_i, target_remaining)
            return (0 if res_i.debuffed_hand else 1, round(p_hit, 6), res_i.expected_score, res_i.min_score, c_tie)

        best_cards, best_j_order, best_res, _ = max(eval_cands, key=_surv_card_key)
        return best_cards, best_j_order, best_res

    if target_remaining is not None and any_guar_lethal_c:
        best_cards, best_j_order, best_res, _ = max(
            eval_cands,
            key=lambda item: (
                0 if item[2].debuffed_hand else 1,
                1 if (not item[2].debuffed_hand and float(item[2].min_score) >= target_remaining) else 0,
                item[2].expected_score,
                item[2].min_score,
                item[3],
            ),
        )
        return best_cards, best_j_order, best_res

    best_cards, best_j_order, best_res, _ = max(
        eval_cands,
        key=lambda item: (item[2].expected_score, item[2].min_score, item[3]),
    )
    return best_cards, best_j_order, best_res


def _is_end_round_live_joker(j: JokerCard) -> bool:
    return (
        not j.hidden
        and not j.debuff
        and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 1)
    )


def _count_joker_key_copies(
    jokers: Sequence[JokerCard],
    target_key: str,
    *,
    exclude_expiring: bool = False,
) -> int:
    """Count active copies of `target_key` including Blueprint/Brainstorm chains (cycle-safe)."""
    n = len(jokers)
    target_keys = ("j_selzer", "j_seltzer") if target_key in ("j_selzer", "j_seltzer") else (target_key,)
    total = 0
    for idx, j in enumerate(jokers):
        if exclude_expiring:
            if not _is_end_round_live_joker(j):
                continue
        elif j.hidden or j.debuff:
            continue
        if j.key in target_keys:
            ex = j.ability.get("extra", 1) if target_key == "j_mime" else 1
            total += max(1, int(ex or 1)) if (target_key == "j_mime" and not isinstance(ex, dict)) else 1
        elif j.key in ("j_blueprint", "j_brainstorm"):
            visited: set[int] = set()
            cur = idx
            while 0 <= cur < n and cur not in visited:
                visited.add(cur)
                cj = jokers[cur]
                if exclude_expiring:
                    if not _is_end_round_live_joker(cj):
                        break
                elif cj.hidden or cj.debuff:
                    break
                if cj.key == "j_blueprint":
                    cur += 1
                elif cj.key == "j_brainstorm":
                    cur = 0
                else:
                    if cj.key in target_keys:
                        ex = cj.ability.get("extra", 1) if target_key == "j_mime" else 1
                        total += max(1, int(ex or 1)) if (target_key == "j_mime" and not isinstance(ex, dict)) else 1
                    break
    return total


def _place_daggers_safely(
    pool: List[int],
    daggers: List[int],
    jokers: Sequence[JokerCard],
) -> Tuple[List[int], List[int]]:
    """Return `(remaining_pool, dagger_tail)` interleaving Eternal separators between >=2 Daggers."""
    if len(daggers) <= 1:
        return pool, list(daggers)
    need_sep = len(daggers) - 1
    et_cands = [i for i in pool if jokers[i].eternal]
    # Prefer lowest sell-cost / non-carry Eternals as separators; all Eternals are immune to Dagger
    seps = et_cands[:need_sep]
    sep_set = set(seps)
    rem_pool = [i for i in pool if i not in sep_set]
    tail: List[int] = []
    for k_d, d_idx in enumerate(daggers):
        tail.append(d_idx)
        if k_d < len(seps):
            tail.append(seps[k_d])
    return rem_pool, tail


def utility_joker_order(
    state: GameState,
    target_key: str,
    *,
    exclude_expiring: bool = False,
) -> Optional[List[int]]:
    """Return 1-based joker order placing Blueprint/Brainstorm to copy target_key (keeping Ceremonial Daggers safe)."""
    jokers = state.jokers
    n = len(jokers)
    if n < 2 or any(j.hidden for j in jokers):
        return None
    if exclude_expiring:
        target_indices = [i for i, j in enumerate(jokers) if _is_end_round_live_joker(j) and j.key == target_key]
    else:
        target_indices = [i for i, j in enumerate(jokers) if not j.debuff and j.key == target_key]
        target_indices.sort(key=lambda i: 0 if _is_end_round_live_joker(jokers[i]) else 1)
    if not target_indices:
        return None
    t_idx = target_indices[0]
    if exclude_expiring:
        copiers = [i for i, j in enumerate(jokers) if _is_end_round_live_joker(j) and j.key in ("j_blueprint", "j_brainstorm")]
    else:
        copiers = [i for i, j in enumerate(jokers) if not j.debuff and j.key in ("j_blueprint", "j_brainstorm")]
    if not copiers:
        return None
    has_baseball = any(not j.debuff and not j.hidden and j.key == "j_baseball" for j in jokers)
    bps = [i for i in copiers if jokers[i].key == "j_blueprint"]
    bss = [i for i in copiers if jokers[i].key == "j_brainstorm"]
    daggers = [i for i in range(n) if jokers[i].key == "j_ceremonial" and i != t_idx and i not in bps and i not in bss]
    rest = [i for i in range(n) if i != t_idx and i not in bps and i not in bss and i not in daggers]
    rest.sort(key=lambda i: _affine_tier(jokers[i], has_baseball=has_baseball))
    rest_clean, dag_tail = _place_daggers_safely(rest, daggers, jokers)
    order = bps + [t_idx] + rest_clean + bss + dag_tail
    return [i + 1 for i in order]


def stalling_joker_order(
    state: GameState,
    prefer_copy_key: Optional[str] = None,
) -> Tuple[List[int], List[JokerCard]]:
    """Return (1-based order, ordered JokerCards) that intentionally suppresses hand score while copying farm utilities."""
    jokers = state.jokers
    n = len(jokers)
    if n <= 1 or any(j.hidden for j in jokers):
        return list(range(1, n + 1)), list(jokers)

    has_baseball = any(not j.debuff and not j.hidden and j.key == "j_baseball" for j in jokers)
    bps = [i for i in range(n) if not jokers[i].debuff and jokers[i].key == "j_blueprint"]
    bss = [i for i in range(n) if not jokers[i].debuff and jokers[i].key == "j_brainstorm"]
    fixed = [i for i in range(n) if jokers[i].debuff or jokers[i].key not in ("j_blueprint", "j_brainstorm")]

    # Sort fixed jokers in score-MINIMIZING order: xMult leftmost (before +Mult), then util/chips, +Mult rightmost!
    def _stall_sort_key(idx: int) -> Tuple[int, float]:
        j = jokers[idx]
        tr = _affine_tier(j, has_baseball=has_baseball)
        if tr in (5, 6):
            return (0, 0.0)
        if tr == 4:
            return (1, _est_add_mult(j, state, n))
        if tr == 2:
            return (2, 0.0)
        return (3, _est_add_mult(j, state, n))

    fixed_min = sorted(fixed, key=_stall_sort_key)
    if not bps and not bss:
        return [i + 1 for i in fixed_min], [jokers[i] for i in fixed_min]

    # Check if a copyable non-lethal utility Joker should be doubled by Blueprint/Brainstorm while stalling
    copy_priority: List[str] = []
    if prefer_copy_key:
        copy_priority.append(prefer_copy_key)
    if state.hands_played == 0:
        copy_priority.append("j_dna")
    has_cons_space = len(state.consumables) < state.consumable_slots
    if state.money <= 4 and has_cons_space:
        copy_priority.append("j_vagabond")
    if has_cons_space:
        copy_priority.extend(["j_seance", "j_superposition"])
    copy_priority.extend(["j_hiker", "j_ticket", "j_rough_gem", "j_business", "j_reserved_parking", "j_space", "j_8_ball"])
    if state.get_todo_hand():
        copy_priority.append("j_todo_list")

    copy_idx: Optional[int] = None
    for ck in copy_priority:
        hit = next((i for i in fixed_min if not jokers[i].debuff and jokers[i].key == ck and ck not in BLUEPRINT_INCOMPATIBLE_KEYS), None)
        if hit is not None:
            copy_idx = hit
            break

    if copy_idx is not None:
        rest = [i for i in fixed_min if i != copy_idx]
        x_part = [i for i in rest if _stall_sort_key(i)[0] <= 2]
        m_part = [i for i in rest if _stall_sort_key(i)[0] > 2]
        # Putting bps at index 0 before copy_idx makes BOTH Blueprint and Brainstorm copy copy_idx, before +Mult!
        order = bps + [copy_idx] + x_part + bss + m_part
        return [i + 1 for i in order], [jokers[i] for i in order]

    # Pure damage suppression: place Brainstorm at index 0 (self-silencing via circular/self rule) and Blueprint rightmost (copies nothing!)
    pre_m = [i for i in fixed_min if _stall_sort_key(i)[0] <= 2]
    post_m = [i for i in fixed_min if _stall_sort_key(i)[0] > 2]
    if bss:
        order = bss + pre_m + post_m + bps
    else:
        order = pre_m + post_m + bps
    return [i + 1 for i in order], [jokers[i] for i in order]


_LETHAL_UTILITY_KEYS = frozenset({
    "j_dna", "j_mime", "j_reserved_parking", "j_vagabond", "j_todo_list",
    "j_space", "j_business", "j_ticket", "j_rough_gem", "j_hiker", "j_8_ball",
    "j_superposition", "j_seance",
    "j_hanging_chad", "j_sock_and_buskin", "j_hack", "j_dusk", "j_selzer", "j_seltzer",
})


def _resolve_order_target_1b(order_1b: Sequence[int], jokers: Sequence[JokerCard], start_pos: int) -> Optional[int]:
    """Return the 1-based non-copier target joker id copied by `order_1b[start_pos]`, or None."""
    n = len(order_1b)
    visited: set[int] = set()
    pos = start_pos
    while 0 <= pos < n and pos not in visited:
        visited.add(pos)
        j = jokers[order_1b[pos] - 1]
        if j.hidden or j.debuff:
            return None
        if j.key == "j_blueprint":
            pos += 1
        elif j.key == "j_brainstorm":
            pos = 0
        else:
            return order_1b[pos]
    return None


def _consumable_slots_rem_jo(state: GameState) -> int:
    return max(0, int(state.consumable_slots) - len(state.consumables))


def _ox_target_hand_jo(state: GameState) -> Optional[str]:
    if not (state.effective_blind_active() and (state.blind.key == "bl_ox" or state.blind.name == "The Ox")):
        return None
    t_ox = (state.targets or {}).get("most_played_poker_hand")
    if t_ox:
        return str(t_ox)
    if state.hands:
        return max(state.hands.items(), key=lambda kv: kv[1].played)[0]
    return None


def _is_worthy_dna_clone_jo(c: PlayingCard, state: GameState) -> bool:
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


def _run_horizon_factor_jo(state: GameState) -> float:
    """Remaining-run horizon factor H_rem in [0, 1] (Ante 1-3: 1.0, Ante 8 Boss: 0.0)."""
    if state.ante >= 8 and state.blind.boss:
        return 0.0
    slot_rem = 2 if state.blind.key == "bl_small" else (1 if state.blind.key == "bl_big" else 0)
    rem_blinds = max(1, 3 * max(0, 8 - int(state.ante)) + slot_rem)
    return max(0.15, min(1.0, rem_blinds / 15.0))


def _marginal_dollar_mult_jo(state: GameState) -> float:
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


def _expected_lucky_cat_xmult_gain_jo(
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


def _should_protect_obelisk_jo(state: GameState, jokers_override: Optional[List[JokerCard]] = None) -> bool:
    jlist = jokers_override if jokers_override is not None else state.jokers
    ob_x = max(
        (float(j.ability.get("x_mult", 1.0)) for j in jlist if not j.hidden and not j.debuff and j.key == "j_obelisk"),
        default=0.0,
    )
    if ob_x <= 0.0:
        return False
    if ob_x >= 1.4:
        return True
    p_counts = sorted((h.played for h in state.hands.values()), reverse=True)
    max_p = p_counts[0] if p_counts else 0
    sec_p = p_counts[1] if len(p_counts) > 1 else 0
    if ob_x >= 1.2 and (max_p - sec_p) >= 2:
        return True
    return max_p >= 9 and (max_p - sec_p) >= 3


def _lethal_side_value_core(
    state: GameState,
    played: List[PlayingCard],
    held: List[PlayingCard],
    res: ScoreResult,
    primary_hand: str,
    jokers_override: Optional[List[JokerCard]] = None,
    shadow_weights: Optional[Dict[str, float]] = None,
) -> float:
    """Layer-2 copier-aware post-lethal side value (excluding fixed-play Pillar/hidden-RTB constants)."""
    jlist_l = jokers_override if jokers_override is not None else state.jokers
    c_slots_rem = _consumable_slots_rem_jo(state)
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

    lc_xm_l = _expected_lucky_cat_xmult_gain_jo(state, jlist_l, res)
    sw_l = shadow_weights
    w_mult_l = (3.0 * float(sw_l["mult_val"])) if (sw_l is not None and "mult_val" in sw_l) else 4.0
    w_chips_l = (3.0 * float(sw_l["chips_val"])) if (sw_l is not None and "chips_val" in sw_l) else 1.2
    w_xmult_l = (3.0 * float(sw_l["xmult_val"])) if (sw_l is not None and "xmult_val" in sw_l) else 35.0
    w_tarot_l = (3.0 * float(sw_l["purple_seal_val"])) if (sw_l is not None and "purple_seal_val" in sw_l) else None
    val = res.expected_dollars * 3.0
    val += res.before_mult_gain * w_mult_l + res.before_chips_gain * w_chips_l + (res.before_xmult_gain + lc_xm_l) * w_xmult_l

    dna_copies = _count_joker_key_copies(jlist_l, "j_dna")
    if state.hands_played == 0 and len(played) == 1 and dna_copies > 0 and _is_worthy_dna_clone_jo(played[0], state):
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
    ox_h = _ox_target_hand_jo(state)
    ox_hit = bool(ox_h and res.hand_name == ox_h and state.money > 0)
    if ox_hit and not (_has_l("j_vagabond") and state.money <= 6):
        val -= float(state.money) * 3.0

    if (
        not (state.ante == 8 and state.blind.boss)
        and not _should_protect_obelisk_jo(state, jokers_override=jlist_l)
        and not ox_hit
        and not arm_delevel
        and res.hand_name == primary_hand
    ):
        hr_l = _run_horizon_factor_jo(state)
        if state.has_voucher("v_telescope"):
            val += 12.0 * hr_l
        elif _has_l("j_supernova"):
            val += 6.0 * hr_l
        else:
            val += 2.5 * hr_l

    if res.resets_ride_the_bus and not (state.ante == 8 and state.blind.boss) and _has_l("j_ride_the_bus"):
        rtb_m_vis = sum(
            float(j.ability.get("mult", 0) or 0)
            for j in jlist_l
            if not j.hidden and not j.debuff and j.key == "j_ride_the_bus"
        )
        val -= (rtb_m_vis * 18.0 + 45.0)
    if res.resets_obelisk:
        if _should_protect_obelisk_jo(state, jokers_override=jlist_l):
            ob_x = sum(max(0.0, float(j.ability.get("x_mult", 1.0)) - 1.0) for j in jlist_l if not j.hidden and not j.debuff and j.key == "j_obelisk")
            val -= (ob_x * 60.0 + 30.0)
        elif _has_l("j_obelisk") and res.hand_name in ("Pair", "High Card", "Two Pair"):
            val += 8.0
    return val


def optimize_lethal_joker_order(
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
    """Constrained overkill copier optimizer: argmax_{min_score >= remaining} LethalSideValue(order)."""
    if acorn_hidden or is_ante8_final or cur_res.debuffed_hand or cur_res.min_score < remaining:
        return None
    jokers = eval_state.jokers
    n = len(jokers)
    if n < 2:
        return None
    live_copiers = [
        i for i, j in enumerate(jokers)
        if not j.hidden and not j.debuff and j.key in ("j_blueprint", "j_brainstorm")
    ]
    if not live_copiers:
        return None

    c_slots_rem = _consumable_slots_rem_jo(eval_state)
    pareid = eval_state.has_joker("j_pareidolia")
    smeared = eval_state.has_joker("j_smeared")
    todo_h = eval_state.get_todo_hand() if eval_state.has_joker("j_todo_list") else None
    has_rp = eval_state.has_joker("j_reserved_parking")
    has_held_blue_or_gold = any(
        not hc.hidden and not hc.debuff and ((hc.seal == "Blue" and c_slots_rem > 0) or hc.is_gold)
        for hc in held
    )
    has_held_face = any(not hc.hidden and not hc.debuff and hc.is_face(pareidolia=pareid) for hc in held)
    has_sc_face = any(not pc.hidden and not pc.debuff and pc.is_face(pareidolia=pareid) for pc in cur_res.scoring_cards)
    has_sc_gold = any(not pc.hidden and not pc.debuff and pc.is_gold for pc in cur_res.scoring_cards)
    has_sc_diam = any(not pc.hidden and not pc.debuff and pc.is_suit("Diamonds", smeared=smeared) for pc in cur_res.scoring_cards)
    has_sc_8 = any(not pc.hidden and not pc.debuff and not pc.is_stone and pc.rank_id == 8 for pc in cur_res.scoring_cards)
    has_sc_2 = any(not pc.hidden and not pc.debuff and not pc.is_stone and pc.rank_id == 2 for pc in cur_res.scoring_cards)
    has_sc_25 = any(not pc.hidden and not pc.debuff and not pc.is_stone and 2 <= pc.rank_id <= 5 for pc in cur_res.scoring_cards)
    has_sc_side_card = (
        any(not pc.hidden and not pc.debuff and (pc.seal == "Gold" or pc.is_lucky) for pc in cur_res.scoring_cards)
        or (has_sc_face and eval_state.has_joker("j_business"))
        or (has_sc_gold and eval_state.has_joker("j_ticket"))
        or (has_sc_diam and eval_state.has_joker("j_rough_gem"))
        or (bool(cur_res.scoring_cards) and eval_state.has_joker("j_hiker"))
        or (has_sc_8 and c_slots_rem > 0 and eval_state.has_joker("j_8_ball"))
        or (has_sc_2 and eval_state.has_joker("j_wee"))
    )

    def _is_target_active(j: JokerCard) -> bool:
        if j.hidden or j.debuff or j.key not in _LETHAL_UTILITY_KEYS:
            return False
        k = j.key
        if k == "j_dna":
            return eval_state.hands_played == 0 and len(played) == 1 and _is_worthy_dna_clone_jo(played[0], eval_state)
        if k == "j_mime":
            return (_is_end_round_live_joker(j) and has_held_blue_or_gold) or (has_rp and has_held_face)
        if k == "j_reserved_parking":
            return has_held_face
        if k == "j_vagabond":
            return eval_state.money <= 4 and c_slots_rem > 0
        if k == "j_todo_list":
            return bool(todo_h and cur_res.hand_name == todo_h)
        if k == "j_space":
            return True
        if k == "j_business":
            return has_sc_face
        if k == "j_ticket":
            return has_sc_gold
        if k == "j_rough_gem":
            return has_sc_diam
        if k == "j_hiker":
            return bool(cur_res.scoring_cards)
        if k == "j_8_ball":
            return has_sc_8 and c_slots_rem > 0
        if k == "j_superposition":
            return (
                c_slots_rem > 0
                and cur_res.hand_name in ("Straight", "Straight Flush", "Royal Flush")
                and any(not pc.hidden and not pc.is_stone and pc.rank_id == 14 for pc in played)
            )
        if k == "j_seance":
            return c_slots_rem > 0 and cur_res.hand_name in ("Straight Flush", "Royal Flush")
        if k == "j_hanging_chad":
            if not cur_res.scoring_cards or cur_res.scoring_cards[0].debuff:
                return False
            c0 = cur_res.scoring_cards[0]
            return (
                c0.seal == "Gold" or c0.is_lucky
                or (c0.is_face(pareidolia=pareid) and eval_state.has_joker("j_business"))
                or (c0.is_gold and eval_state.has_joker("j_ticket"))
                or (c0.is_suit("Diamonds", smeared=smeared) and eval_state.has_joker("j_rough_gem"))
                or eval_state.has_joker("j_hiker")
                or (not c0.is_stone and not c0.hidden and c0.rank_id == 8 and c_slots_rem > 0 and eval_state.has_joker("j_8_ball"))
                or (not c0.is_stone and not c0.hidden and c0.rank_id == 2 and eval_state.has_joker("j_wee"))
            )
        if k == "j_sock_and_buskin":
            return has_sc_face and has_sc_side_card
        if k == "j_hack":
            return has_sc_25 and has_sc_side_card
        if k == "j_dusk":
            return eval_state.hands_left <= 1 and has_sc_side_card
        if k in ("j_selzer", "j_seltzer"):
            return has_sc_side_card
        return False

    best_by_key: Dict[str, int] = {}
    for i, j in enumerate(jokers):
        if not _is_target_active(j):
            continue
        prev_i = best_by_key.get(j.key)
        if prev_i is None or (j.key == "j_mime" and _is_end_round_live_joker(j) and not _is_end_round_live_joker(jokers[prev_i])):
            best_by_key[j.key] = i
    side_targets = list(best_by_key.values())
    if not side_targets:
        return None

    cur_order_eff = list(cur_j_order) if (cur_j_order and len(cur_j_order) == n) else list(range(1, n + 1))
    cur_jokers = [jokers[idx - 1] for idx in cur_order_eff]
    base_lsv = _lethal_side_value_core(
        eval_state, played, held, cur_res, primary_hand, jokers_override=cur_jokers, shadow_weights=shadow_weights
    )

    live_bps = [i for i in live_copiers if jokers[i].key == "j_blueprint"]
    live_bss = [i for i in live_copiers if jokers[i].key == "j_brainstorm"]
    live_bp_1s = [i + 1 for i in live_bps]
    live_bs_1s = [i + 1 for i in live_bss]
    live_bp_1_set = set(live_bp_1s)
    live_bs_1_set = set(live_bs_1s)
    bp_orig_tgt: Dict[int, Optional[int]] = {}
    for pos_c, idx_1 in enumerate(cur_order_eff):
        if idx_1 in live_bp_1_set:
            bp_orig_tgt[idx_1] = _resolve_order_target_1b(cur_order_eff, jokers, pos_c)

    has_exp_copier = any(not _is_end_round_live_joker(jokers[i]) for i in live_copiers)
    cand_orders: List[List[int]] = []
    seen_ords: set[Tuple[int, ...]] = {tuple(cur_order_eff)}

    def _add_cand(ord_1b: Optional[List[int]]) -> None:
        if ord_1b is None or len(ord_1b) != n:
            return
        t = tuple(ord_1b)
        if t not in seen_ords:
            seen_ords.add(t)
            cand_orders.append(ord_1b)

    for t_idx in side_targets:
        t_1 = t_idx + 1
        t_key = jokers[t_idx].key
        # 1. All copiers on t_idx
        if t_key == "j_mime":
            _add_cand(utility_joker_order(eval_state, "j_mime", exclude_expiring=True))
            if has_rp and has_held_face and (has_exp_copier or not _is_end_round_live_joker(jokers[t_idx])):
                _add_cand(utility_joker_order(eval_state, "j_mime", exclude_expiring=False))
        else:
            _add_cand(utility_joker_order(eval_state, t_key, exclude_expiring=False))

        # 2. Single-BP split (keeps other copiers on carry)
        if len(live_copiers) >= 2:
            for bp_idx in live_bps:
                if t_key == "j_mime" and not (has_rp and has_held_face) and not _is_end_round_live_joker(jokers[bp_idx]):
                    continue
                bp_1 = bp_idx + 1
                sp_ord = [idx for idx in cur_order_eff if idx != bp_1]
                sp_ord.insert(sp_ord.index(t_1), bp_1)
                _add_cand(sp_ord)

            # 3. Single-BS split: t_1 at slot 0, keep each BP immediately left of its original non-copier target, BS at end
            if live_bss:
                non_cops_other = [
                    idx for idx in cur_order_eff
                    if idx != t_1 and idx not in live_bp_1_set and idx not in live_bs_1_set
                ]
                mid_seq = list(non_cops_other)
                for bp_1 in live_bp_1s:
                    orig_t = bp_orig_tgt.get(bp_1)
                    if orig_t is not None and orig_t in mid_seq:
                        mid_seq.insert(mid_seq.index(orig_t), bp_1)
                    else:
                        mid_seq.append(bp_1)
                _add_cand([t_1] + mid_seq + live_bs_1s)

    # 4. Cross-target 2-copier split (BS -> t1, BP -> t2)
    if len(side_targets) >= 2 and live_bps and live_bss:
        for t1_idx in side_targets:
            for t2_idx in side_targets:
                if t1_idx == t2_idx:
                    continue
                t1_1, t2_1 = t1_idx + 1, t2_idx + 1
                rest_ct = [
                    idx for idx in cur_order_eff
                    if idx not in (t1_1, t2_1) and idx not in live_bp_1_set and idx not in live_bs_1_set
                ]
                _add_cand([t1_1] + rest_ct + live_bp_1s + [t2_1] + live_bs_1s)

    base_resets_rtb = cur_res.resets_ride_the_bus
    base_resets_ob = cur_res.resets_obelisk
    best_swap: Optional[Tuple[Tuple[float, float], List[int], ScoreResult]] = None
    for cand_ord in cand_orders:
        cand_j = [jokers[idx - 1] for idx in cand_ord]
        cand_res = score_hand(eval_state, played, held, cand_j)
        if (
            cand_res.debuffed_hand
            or cand_res.min_score < remaining
            or (cand_res.resets_ride_the_bus and not base_resets_rtb)
            or (cand_res.resets_obelisk and not base_resets_ob)
        ):
            continue
        cand_lsv = _lethal_side_value_core(
            eval_state, played, held, cand_res, primary_hand, jokers_override=cand_j, shadow_weights=shadow_weights
        )
        if cand_lsv > base_lsv + 1e-6:
            cand_key = (round(cand_lsv, 6), cand_res.expected_score)
            if best_swap is None or cand_key > best_swap[0]:
                best_swap = (cand_key, cand_ord, cand_res)
    return (best_swap[1], best_swap[2]) if best_swap is not None else None


_HAND_SIZE_DELTAS_JO: Dict[str, int] = {
    "j_juggler": 1,
    "j_troubadour": 2,
    "j_merry_andy": -1,
    "j_stuntman": -2,
}


def _simulate_dagger_eat(state: GameState, dag_idx: int, vic_idx: int) -> GameState:
    """Build pure virtual post-eat GameState when Ceremonial Dagger (`dag_idx`) slices `vic_idx`."""
    nxt = copy.copy(state)
    v = state.jokers[vic_idx]
    gain = 2.0 * float(max(0, int(v.sell_cost or 0)))
    new_jokers: List[JokerCard] = []
    for i, j in enumerate(state.jokers):
        if i == vic_idx:
            continue
        jc = copy.copy(j)
        jc.index = len(new_jokers) + 1
        if i == dag_idx:
            jc.ability = dict(j.ability) if isinstance(j.ability, dict) else {}
            jc.ability["mult"] = float(jc.ability.get("mult", 0.0) or 0.0) + gain
        new_jokers.append(jc)

    if v.edition == "negative":
        nxt.joker_slots = max(0, int(nxt.joker_slots) - 1)
    if not v.debuff:
        if v.key == "j_credit_card":
            nxt.bankrupt_at = min(0, int(nxt.bankrupt_at) + 20)
        elif v.key == "j_chaos":
            nxt.free_rerolls = max(0, int(nxt.free_rerolls) - 1)
        elif v.key == "j_to_the_moon":
            nxt.interest_amount = max(1, int(nxt.interest_amount or 1) - 1)
        elif v.key == "j_oops":
            nxt.probabilities_normal = max(0.25, float(nxt.probabilities_normal or 1.0) * 0.5)
        elif v.key == "j_troubadour" and int(nxt.base_hands or 0) > 0:
            nxt.base_hands = max(1, int(nxt.base_hands) + 1)
        elif v.key == "j_drunkard" and int(nxt.base_discards or 0) > 0:
            nxt.base_discards = max(0, int(nxt.base_discards) - 1)
        elif v.key == "j_merry_andy" and int(nxt.base_discards or 0) > 0:
            nxt.base_discards = max(0, int(nxt.base_discards) - 3)
        if not v.hidden:
            ab = v.ability if isinstance(v.ability, dict) else {}
            ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
            hd = _HAND_SIZE_DELTAS_JO.get(
                v.key,
                int(ab.get("h_size") or ex.get("h_size", 5) or 5) if v.key == "j_turtle_bean" else 0,
            )
            if hd:
                nxt.hand_size = max(1, int(nxt.hand_size) - hd)

    tot_sell = sum(max(0, int(j.sell_cost or 0)) for j in new_jokers)
    n_st = sum(1 for j in new_jokers if j.key == "j_stencil")
    st_xm = float(max(1, int(nxt.joker_slots) - len(new_jokers) + n_st))
    for j in new_jokers:
        if j.key == "j_swashbuckler":
            j.ability = dict(j.ability) if isinstance(j.ability, dict) else {}
            j.ability["mult"] = float(max(0, tot_sell - max(0, int(j.sell_cost or 0))))
        elif j.key == "j_stencil":
            j.ability = dict(j.ability) if isinstance(j.ability, dict) else {}
            j.ability["x_mult"] = st_xm
    nxt.jokers = new_jokers
    return nxt


def choose_blind_select_joker_order(
    state: GameState,
    dagger_eval_fn: Optional[Callable[[Sequence[GameState]], Sequence[float]]] = None,
) -> Optional[List[int]]:
    """Unified Blind-Select joker optimizer: Pure-Bellman Dagger feeding + Multi-Dagger Eternal interleaving + Capacity-Aware Copier assignment."""
    jokers = state.jokers
    n = len(jokers)
    if n < 2 or any(j.hidden for j in jokers):
        return None

    all_daggers = [i for i, j in enumerate(jokers) if j.key == "j_ceremonial"]
    active_daggers = [i for i in all_daggers if not jokers[i].debuff and not jokers[i].hidden]

    # Step A: j_ceremonial victim selection
    dag_idx: Optional[int] = active_daggers[0] if active_daggers else None
    victim_idx: Optional[int] = None
    if dag_idx is not None:
        cand_victims = [
            i for i, j in enumerate(jokers)
            if i != dag_idx
            and not j.eternal
            and not j.hidden
            and int(j.sell_cost or 0) >= 1
            and j.key != "j_ceremonial"
        ]
        if cand_victims:
            if dagger_eval_fn is not None:
                eval_states = [state] + [_simulate_dagger_eat(state, dag_idx, vi) for vi in cand_victims]
                vals = list(dagger_eval_fn(eval_states))
                if len(vals) == len(eval_states):
                    base_v = float(vals[0])
                    best_k = max(range(len(cand_victims)), key=lambda k: float(vals[k + 1]))
                    if float(vals[best_k + 1]) > base_v + 1e-4:
                        victim_idx = cand_victims[best_k]
            else:
                boss_bc = (state.blind_choices or {}).get("Boss")
                is_verdant = (
                    state.blind_on_deck == "Boss"
                    and isinstance(boss_bc, dict)
                    and (str(boss_bc.get("key") or "") == "bl_final_leaf" or str(boss_bc.get("name") or "") == "Verdant Leaf")
                )
                if not (is_verdant and len(cand_victims) <= 1):
                    elig_v: List[int] = []
                    for vi in cand_victims:
                        vj = jokers[vi]
                        if (
                            vj.debuff
                            or (vj.key == "j_egg" and int(vj.sell_cost or 0) >= 9 and int(state.ante) >= 2)
                            or (
                                vj.rental
                                and len(jokers) >= int(state.joker_slots)
                                and JOKER_FUTURE_ROLES.get(vj.key, (5.0, "util"))[1] not in ("xmult", "copier", "retrigger")
                            )
                        ):
                            elig_v.append(vi)
                    if elig_v:
                        victim_idx = max(elig_v, key=lambda vi: (1 if jokers[vi].debuff else 0, int(jokers[vi].sell_cost or 0)))

    # Step B: Capacity-aware Blind-Select copier optimization
    live_copiers = [
        i for i, j in enumerate(jokers)
        if i != victim_idx and not j.debuff and not j.hidden and j.key in ("j_blueprint", "j_brainstorm")
    ]
    bps = [i for i in live_copiers if jokers[i].key == "j_blueprint"]
    bss = [i for i in live_copiers if jokers[i].key == "j_brainstorm"]

    free_j = max(0, int(state.joker_slots) - n)
    free_j_eff = free_j + (1 if (victim_idx is not None and jokers[victim_idx].edition != "negative") else 0)
    free_c = max(0, int(state.consumable_slots) - len(state.consumables))

    def _has_surv(jk: str) -> bool:
        return any(i != victim_idx and not j.debuff and not j.hidden and j.key == jk for i, j in enumerate(jokers))

    has_fortune = _has_surv("j_fortune_teller")
    has_campfire = _has_surv("j_campfire")
    has_blackboard = _has_surv("j_blackboard")
    has_erosion = _has_surv("j_erosion")
    has_hologram = _has_surv("j_hologram")
    has_vampire = _has_surv("j_vampire")
    has_stone = _has_surv("j_stone")

    n_base_cart = sum(1 for i, j in enumerate(jokers) if i != victim_idx and not j.debuff and not j.hidden and j.key == "j_cartomancer")
    n_base_riff = sum(1 for i, j in enumerate(jokers) if i != victim_idx and not j.debuff and not j.hidden and j.key == "j_riff_raff")
    extra_c = max(0, free_c - n_base_cart)
    extra_j = max(0, free_j_eff - 2 * n_base_riff)

    def _bs_target_ev(t_key: str, k_cop: int) -> float:
        if k_cop <= 0:
            return 0.0
        if t_key == "j_burglar":
            return 6.5 * float(k_cop)
        if t_key == "j_cartomancer":
            return float(min(k_cop, extra_c)) * (4.2 + (1.5 if has_fortune else 0.0))
        if t_key == "j_riff_raff":
            return float(min(extra_j, 2 * k_cop)) * (3.2 + (2.5 if has_campfire else 0.0) + (2.0 if active_daggers else 0.0))
        if t_key == "j_certificate":
            if (has_blackboard or has_erosion) and not has_hologram:
                return 0.0
            return float(k_cop) * (7.0 if has_hologram else 4.0)
        if t_key == "j_marble":
            return float(k_cop) * (7.0 if has_hologram else (3.5 if (has_vampire or has_stone) else 0.0))
        return 0.0

    bs_target_keys = ("j_burglar", "j_cartomancer", "j_riff_raff", "j_certificate", "j_marble")
    bs_targets: List[int] = []
    seen_tk: set[str] = set()
    for i, j in enumerate(jokers):
        if i != victim_idx and not j.debuff and not j.hidden and j.key in bs_target_keys and j.key not in seen_tk:
            seen_tk.add(j.key)
            bs_targets.append(i)

    best_assign: Optional[Tuple[int, Optional[int]]] = None  # (t1_for_all_or_bs, t2_for_bp_if_split)
    best_ev = 0.0
    if live_copiers and bs_targets:
        n_cop = len(live_copiers)
        for ti in bs_targets:
            ev = _bs_target_ev(jokers[ti].key, n_cop)
            if ev > best_ev + 1e-9:
                best_ev = ev
                best_assign = (ti, None)
        if bps and bss and len(bs_targets) >= 2:
            for t1 in bs_targets:
                for t2 in bs_targets:
                    if t1 == t2:
                        continue
                    ev = _bs_target_ev(jokers[t1].key, len(bss)) + _bs_target_ev(jokers[t2].key, len(bps))
                    if ev > best_ev + 1e-9:
                        best_ev = ev
                        best_assign = (t1, t2)

    if not all_daggers and best_assign is None:
        return None

    # Step C: Safe final permutation layout
    has_baseball = any(not j.debuff and not j.hidden and j.key == "j_baseball" for j in jokers)
    core_pre: List[int] = []
    core_mid: List[int] = []
    core_suf: List[int] = []
    if best_assign is not None:
        t1, t2 = best_assign
        if t2 is None:
            core_pre = list(bps) + [t1]
            core_suf = list(bss)
        else:
            core_pre = [t1]
            core_mid = list(bps) + [t2]
            core_suf = list(bss)

    dag_pair = [dag_idx, victim_idx] if (dag_idx is not None and victim_idx is not None) else []
    other_daggers = [i for i in all_daggers if i != dag_idx] if dag_pair else list(all_daggers)
    used_set = set(core_pre) | set(core_mid) | set(core_suf) | set(dag_pair) | set(other_daggers)
    rem = [i for i in range(n) if i not in used_set]
    rem.sort(key=lambda i: _affine_tier(jokers[i], has_baseball=has_baseball))

    rem_clean, safe_dag_tail = _place_daggers_safely(rem, other_daggers, jokers)

    riff_before = (
        bool(dag_pair)
        and victim_idx is not None
        and jokers[victim_idx].edition != "negative"
        and n_base_riff > 0
        and free_j < 2 * n_base_riff
    )
    if riff_before and not bss:
        body = core_pre + rem_clean + core_mid + core_suf
        riff_pos = next((pos for pos, idx in enumerate(body) if jokers[idx].key == "j_riff_raff"), None)
        if riff_pos is not None:
            ins_pos = riff_pos
            while ins_pos > 0 and body[ins_pos - 1] in bps:
                ins_pos -= 1
            order = body[:ins_pos] + dag_pair + body[ins_pos:] + safe_dag_tail
        else:
            order = body + dag_pair + safe_dag_tail
    elif riff_before and bss and core_pre and all(jokers[idx].key != "j_riff_raff" for idx in core_pre):
        # Keep slot 0 on non-Riff target for BS while placing [dag, v*] right after core_pre (before Riff-Raff in rem_clean / core_mid)!
        order = core_pre + dag_pair + rem_clean + core_mid + core_suf + safe_dag_tail
    elif riff_before and bss and not core_pre:
        # Keep bss[0] at slot 0 (never put Dagger at slot 0!) and insert [dag, v*] before Riff-Raff inside rem_clean[1:]!
        bs0 = next((idx for idx in bss if idx in rem_clean), None)
        if bs0 is not None:
            rest_nb = [idx for idx in rem_clean if idx != bs0]
            riff_pos = next((pos for pos, idx in enumerate(rest_nb) if jokers[idx].key == "j_riff_raff"), None)
            if riff_pos is not None:
                order = [bs0] + rest_nb[:riff_pos] + dag_pair + rest_nb[riff_pos:] + safe_dag_tail
            else:
                order = [bs0] + rest_nb + dag_pair + safe_dag_tail
        else:
            order = core_pre + rem_clean + core_mid + core_suf + dag_pair + safe_dag_tail
    else:
        order = core_pre + rem_clean + core_mid + core_suf + dag_pair + safe_dag_tail

    return [i + 1 for i in order]


def choose_discard_joker_order(
    state: GameState,
    disc_idxs: Sequence[int],
    primary_hand: str,
) -> Optional[List[int]]:
    """EV-ranked discard copier ordering across Balatro 1.0.1o copyable discard jokers (Burnt, Mail, Faceless)."""
    jokers = state.jokers
    if len(jokers) < 2 or any(j.hidden for j in jokers) or not disc_idxs:
        return None
    if not any(not j.debuff and not j.hidden and j.key in ("j_blueprint", "j_brainstorm") for j in jokers):
        return None

    dc = [state.hand[i] for i in disc_idxs]
    hr = _run_horizon_factor_jo(state)
    lam = _marginal_dollar_mult_jo(state)
    best_key: Optional[str] = None
    best_ev = 0.0

    if state.discards_used == 0 and state.has_joker("j_burnt") and not any(c.hidden for c in dc):
        hname, _, _ = evaluate_poker_hand(
            dc,
            four_fingers=state.has_joker("j_four_fingers"),
            shortcut=state.has_joker("j_shortcut"),
            smeared=state.has_joker("j_smeared"),
            splash=state.has_joker("j_splash"),
        )
        ev_burnt = (4.8 if hname == primary_hand else (2.0 if hname in ("Pair", "High Card") else 1.0)) * hr
        if ev_burnt > best_ev:
            best_ev = ev_burnt
            best_key = "j_burnt"

    if state.has_joker("j_mail"):
        mail_rank = (state.targets or {}).get("mail_rank")
        if mail_rank:
            n_mail = sum(1 for c in dc if not c.hidden and not c.debuff and not c.is_stone and c.rank == mail_rank)
            ev_mail = 5.0 * float(n_mail) * lam
            if ev_mail > best_ev:
                best_ev = ev_mail
                best_key = "j_mail"

    if state.has_joker("j_faceless"):
        pareid = state.has_joker("j_pareidolia")
        n_faces = sum(1 for c in dc if not c.hidden and c.is_face(pareidolia=pareid, ignore_debuff=True))
        if n_faces >= 3:
            ev_fl = 5.0 * lam
            if ev_fl > best_ev:
                best_ev = ev_fl
                best_key = "j_faceless"

    return utility_joker_order(state, best_key) if best_key is not None else None


def _est_joker_xmult(j: JokerCard, state: GameState, has_baseball: bool = False, copyable_only: bool = False) -> float:
    """Estimate multiplicative xMult factor of a Joker for fast copier ranking."""
    ab = j.ability
    xm = float(ab.get("x_mult") or ab.get("Xmult") or ab.get("caino_xmult") or 1.0)
    ex = ab.get("extra")
    if j.key == "j_loyalty_card":
        ex_l = ex if isinstance(ex, dict) else {}
        l_xm = float(ex_l.get("Xmult") or ex_l.get("x_mult") or 4.0)
        if ab.get("loyalty_remaining") is not None:
            xm = l_xm if int(ab.get("loyalty_remaining")) == 0 else 1.0
        else:
            every = int(ex_l.get("every", 5) or 5)
            at_create = int(ab.get("hands_played_at_create", 0) or 0)
            rem = (every - 1 - (state.total_hands_played - at_create)) % (every + 1)
            xm = l_xm if rem == every else 1.0
    elif j.key == "j_baseball":
        unc_partners = sum(
            1 for o in state.jokers
            if not o.hidden and o is not j and int(o.rarity or 1) == 2
        )
        if unc_partners > 0:
            xm = max(xm, float(ab.get("extra", 1.5) or 1.5) ** unc_partners)
    else:
        if isinstance(ex, dict):
            xm = max(xm, float(ex.get("Xmult") or ex.get("x_mult") or ex.get("caino_xmult") or 1.0))
        elif isinstance(ex, (int, float)) and j.key in _XMULT_KEYS and float(ex) > 1.0:
            xm = max(xm, float(ex))
        if xm <= 1.0:
            if j.key in ("j_duo", "j_tribe", "j_seeing_double"):
                xm = 2.0
            elif j.key in ("j_trio", "j_order", "j_cavendish", "j_card_sharp", "j_blackboard", "j_flower_pot"):
                xm = 3.0
            elif j.key == "j_family":
                xm = 4.0
        if j.key == "j_steel_joker" and state.full_deck:
            xm = max(xm, 1.0 + 0.2 * sum(1 for c in state.full_deck if c.is_steel))
        elif j.key == "j_drivers_license" and state.full_deck:
            enh = sum(1 for c in state.full_deck if c.enhancement != "none")
            xm = 3.0 if enh >= 16 else 1.0
        elif j.key == "j_stencil":
            stencil_slots = (state.joker_slots - len(state.jokers)) + sum(
                1 for x in state.jokers if not x.hidden and x.key == "j_stencil"
            )
            if stencil_slots > 1:
                xm = max(xm, float(stencil_slots))
        elif j.key == "j_throwback":
            xm = max(xm, 1.0 + 0.25 * float(state.skips))
    if not copyable_only:
        if j.edition == "polychrome":
            xm *= 1.5
        if has_baseball and j.rarity == 2 and not j.hidden:
            xm *= 1.5
    return xm


def fast_scoring_joker_order(state: GameState) -> List[JokerCard]:
    """Return a fast heuristic scoring order placing Blueprint/Brainstorm on best combat Joker."""
    jokers = state.jokers
    n = len(jokers)
    if n <= 1 or any(j.hidden for j in jokers):
        return list(jokers)
    has_baseball = any(not j.debuff and not j.hidden and j.key == "j_baseball" for j in jokers)
    pareidolia = state.has_joker("j_pareidolia")
    fixed = [j for j in jokers if j.debuff or j.hidden or j.key not in ("j_blueprint", "j_brainstorm")]
    copiers = [j for j in jokers if not j.debuff and not j.hidden and j.key in ("j_blueprint", "j_brainstorm")]
    fixed.sort(key=lambda j: _affine_tier(j, has_baseball=has_baseball, copyable_only=False))
    if not copiers:
        return fixed
    compat = [j for j in fixed if not j.debuff and not j.hidden and j.key not in BLUEPRINT_INCOMPATIBLE_KEYS]
    if not compat:
        return fixed + copiers

    is_mark_f = state.effective_blind_active() and (state.blind.key == "bl_mark" or state.blind.name == "The Mark")
    in_hand = bool(state.hand) and (any(not c.hidden for c in state.hand) or is_mark_f)
    cards_chk = state.hand if in_hand else state.full_deck
    n_chk = len(cards_chk)
    h_sz = max(1, min(12, int(state.hand_size or 8)))
    scale = 1.0 if in_hand else (float(h_sz) / max(1.0, float(n_chk)))
    smeared = state.has_joker("j_smeared")
    prob_norm = float(state.probabilities_normal or 1.0)
    targets = state.targets if isinstance(state.targets, dict) else {}
    anc_suit = str(targets.get("ancient_suit") or "")
    idol_rank = targets.get("idol_rank")
    idol_suit = targets.get("idol_suit")

    face_cnt = 0
    kq_cnt = 0
    king_cnt = 0
    queen_cnt = 0
    steel_cnt = 0
    glass_cnt = 0
    poly_cnt = 0
    mmult_cnt = 0
    holo_cnt = 0
    low25_cnt = 0
    low25_x_cnt = 0
    fib_cnt = 0
    even_cnt = 0
    ace_cnt = 0
    wt_cnt = 0
    hearts_cnt = 0
    clubs_cnt = 0
    diamonds_cnt = 0
    spades_cnt = 0
    anc_cnt = 0
    idol_cnt = 0
    gold_blue_cnt = 0
    rf_min_chips = 999.0
    for c in cards_chk:
        if c.debuff:
            continue
        if c.hidden:
            if is_mark_f:
                face_cnt += 1
            continue
        if c.is_face(pareidolia=pareidolia):
            face_cnt += 1
        if not c.is_stone:
            if c.rank_id in (12, 13):
                kq_cnt += 1
            if c.rank_id == 13:
                king_cnt += 1
            elif c.rank_id == 12:
                queen_cnt += 1
            if c.rank_id in (2, 3, 4, 5):
                low25_cnt += 1
                if c.is_glass or c.edition == "polychrome":
                    low25_x_cnt += 1
            if c.rank_id in (2, 3, 5, 8, 14):
                fib_cnt += 1
            if 2 <= c.rank_id <= 10 and c.rank_id % 2 == 0:
                even_cnt += 1
            if c.rank_id == 14:
                ace_cnt += 1
            if c.rank_id in (4, 10):
                wt_cnt += 1
            if float(c.base_chips) < rf_min_chips:
                rf_min_chips = float(c.base_chips)
            if idol_rank and idol_suit and c.rank == idol_rank and c.is_suit(str(idol_suit), smeared=smeared):
                idol_cnt += 1
        if c.is_steel:
            steel_cnt += 1
        if c.is_glass:
            glass_cnt += 1
        if c.is_mult:
            mmult_cnt += 1
        if c.edition == "polychrome":
            poly_cnt += 1
        elif c.edition == "holo":
            holo_cnt += 1
        if c.is_gold or c.seal == "Blue":
            gold_blue_cnt += 1
        if c.is_suit("Hearts", smeared=smeared):
            hearts_cnt += 1
        if c.is_suit("Clubs", smeared=smeared):
            clubs_cnt += 1
        if c.is_suit("Diamonds", smeared=smeared):
            diamonds_cnt += 1
        if c.is_suit("Spades", smeared=smeared):
            spades_cnt += 1
        if anc_suit and anc_suit != "__ROTATING__" and c.is_suit(anc_suit, smeared=smeared):
            anc_cnt += 1

    exp_faces = min(5.0, face_cnt * scale)
    exp_kq = min(5.0, kq_cnt * scale)
    exp_kings = min(6.0, king_cnt * scale)
    exp_queens = min(5.0, queen_cnt * scale)
    exp_steel = min(6.0, steel_cnt * scale)
    exp_glass = min(5.0, glass_cnt * scale)
    exp_poly = min(5.0, poly_cnt * scale)
    exp_hearts = min(5.0, hearts_cnt * scale)
    exp_clubs = min(5.0, clubs_cnt * scale)
    exp_diamonds = min(5.0, diamonds_cnt * scale)
    exp_spades = min(5.0, spades_cnt * scale)
    exp_anc = min(5.0, (anc_cnt * scale) if (anc_suit and anc_suit != "__ROTATING__") else (0.25 * float(n_chk) * scale))

    n_chad = 0
    n_sock = 0
    n_mime = 0
    n_dusk = 0
    n_selzer = 0
    n_hack = 0
    n_photo = 0
    n_trib = 0
    n_idol = 0
    n_baron = 0
    n_blood = 0
    n_anc = 0
    for jf in fixed:
        if jf.debuff or jf.hidden:
            continue
        jk = jf.key
        if jk == "j_hanging_chad":
            n_chad += 1
        elif jk == "j_sock_and_buskin":
            n_sock += 1
        elif jk == "j_mime":
            n_mime += 1
        elif jk == "j_dusk" and state.hands_left <= 1:
            n_dusk += 1
        elif jk in ("j_selzer", "j_seltzer") and (int(1 if (ex_sz := jf.ability.get("extra")) is None else (ex_sz.get("hands", 1) if isinstance(ex_sz, dict) else ex_sz)) > 0):
            n_selzer += 1
        elif jk == "j_hack":
            n_hack += 1
        elif jk == "j_photograph":
            n_photo += 1
        elif jk == "j_triboulet":
            n_trib += 1
        elif jk == "j_idol":
            n_idol += 1
        elif jk == "j_baron":
            n_baron += 1
        elif jk == "j_bloodstone":
            n_blood += 1
        elif jk == "j_ancient":
            n_anc += 1

    chad_extra = 2 * n_chad
    sock_extra = n_sock
    dusk_extra = n_dusk
    selzer_extra = n_selzer
    mime_extra = n_mime
    _sharp_dead = state.effective_blind_active() and (
        state.blind.key in ("bl_eye", "bl_needle") or state.blind.name in ("The Eye", "The Needle")
    )
    active_sharp = (not _sharp_dead) and any(h.played_this_round >= 1 for h in state.hands.values())
    p_bs = min(1.0, prob_norm / 2.0)

    def _played_retrig_xm() -> float:
        cx = (2.0 ** n_photo if face_cnt > 0 else 1.0) * (2.0 ** min(4.0, min(2.0, exp_kq) * n_trib))
        cx *= (2.0 ** min(2.0, exp_glass)) * (1.5 ** min(2.0, exp_poly))
        if n_blood > 0 and hearts_cnt > 0:
            cx *= (1.0 + 0.5 * p_bs) ** min(4.0, exp_hearts * n_blood)
        if n_anc > 0 and exp_anc > 0.05:
            cx *= 1.5 ** min(4.0, exp_anc * n_anc)
        return min(64.0, cx)

    def _combat_rank(j: JokerCard) -> Tuple[float, float, float]:
        tier = float(_affine_tier(j, has_baseball=has_baseball, copyable_only=True))
        xm = _est_joker_xmult(j, state, has_baseball=has_baseball, copyable_only=True)
        eff_xm = xm
        jk = j.key
        if jk == "j_card_sharp":
            eff_xm = max(xm, 3.0) if active_sharp else 1.0
            tier = 5.0 if active_sharp else 2.0
        elif jk == "j_acrobat":
            eff_xm = max(xm, 3.0) if state.hands_left <= 1 else 1.0
            tier = 5.0 if state.hands_left <= 1 else 2.0
        elif jk == "j_dusk":
            if state.hands_left <= 1:
                eff_xm = _played_retrig_xm()
                tier = 5.0 if eff_xm > 1.05 else 3.2
            else:
                eff_xm = 1.0
                tier = 2.0
        elif jk in ("j_selzer", "j_seltzer"):
            ex_sz = j.ability.get("extra")
            sz_rem = int(1 if ex_sz is None else (ex_sz.get("hands", 1) if isinstance(ex_sz, dict) else ex_sz))
            if sz_rem > 0:
                eff_xm = _played_retrig_xm()
                tier = 5.0 if eff_xm > 1.05 else 3.2
            else:
                eff_xm = 1.0
                tier = 2.0
        elif jk == "j_triboulet":
            if kq_cnt > 0:
                played_kq = min(3.0, float(kq_cnt)) if in_hand else min(2.5, exp_kq * 0.75)
                kq_trigs = played_kq * (1 + sock_extra + dusk_extra + selzer_extra) + (chad_extra if played_kq >= 0.75 else 0.0)
                eff_xm = 2.0 ** min(6.0, kq_trigs)
                tier = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier = 2.0
        elif jk == "j_photograph":
            if face_cnt > 0:
                p_face = 1.0 if in_hand else min(1.0, exp_faces / 1.5)
                f_retrig = min(5, 1 + chad_extra + sock_extra + dusk_extra + selzer_extra)
                eff_xm = 1.0 + p_face * ((2.0 ** f_retrig) - 1.0)
                tier = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier = 2.0
        elif jk == "j_baron":
            if king_cnt > 0:
                k_held = min(6.0, float(king_cnt)) if in_hand else exp_kings
                eff_xm = 1.5 ** (k_held * (1 + mime_extra))
                tier = 5.0 if eff_xm > 1.05 else 1.5
            else:
                eff_xm = 1.0
                tier = 1.5
        elif jk == "j_bloodstone":
            if hearts_cnt > 0:
                h_trigs = min(5.0, exp_hearts) * (1 + dusk_extra + selzer_extra) + (chad_extra if exp_hearts >= 0.75 else 0.0)
                eff_xm = (1.0 + 0.5 * p_bs) ** min(8.0, h_trigs)
                tier = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier = 2.0
        elif jk == "j_ancient":
            if exp_anc > 0.05:
                a_trigs = min(5.0, exp_anc) * (1 + dusk_extra + selzer_extra) + (chad_extra if exp_anc >= 0.75 else 0.0)
                eff_xm = 1.5 ** min(8.0, a_trigs)
                tier = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier = 2.0
        elif jk == "j_idol":
            if idol_cnt > 0:
                exp_id = min(3.0, idol_cnt * scale)
                id_trigs = exp_id * (1 + dusk_extra + selzer_extra) + (chad_extra if exp_id >= 0.5 else 0.0)
                eff_xm = 2.0 ** min(6.0, id_trigs)
                tier = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier = 2.0
        elif jk == "j_hanging_chad":
            c1_xm = 1.0
            if n_photo > 0 and face_cnt > 0:
                p_f = 1.0 if in_hand else min(1.0, exp_faces / 1.5)
                c1_xm *= 1.0 + p_f * ((2.0 ** n_photo) - 1.0)
            if n_trib > 0 and kq_cnt > 0:
                p_kq = 1.0 if in_hand else min(1.0, exp_kq / 1.2)
                c1_xm *= 1.0 + p_kq * ((2.0 ** n_trib) - 1.0)
            if glass_cnt > 0:
                c1_xm *= 1.0 + (1.0 if in_hand else min(1.0, exp_glass))
            elif poly_cnt > 0:
                c1_xm *= 1.0 + 0.5 * (1.0 if in_hand else min(1.0, exp_poly))
            if n_blood > 0 and hearts_cnt > 0:
                c1_xm *= (1.0 + 0.5 * p_bs) ** n_blood
            if n_anc > 0 and exp_anc >= 1.0:
                c1_xm *= 1.5 ** n_anc
            eff_xm = min(64.0, c1_xm * c1_xm)
            tier = 5.0 if eff_xm > 1.05 else 3.2
        elif jk == "j_sock_and_buskin":
            if face_cnt > 0:
                s_xm = 1.0
                if n_photo > 0:
                    p_f = 1.0 if in_hand else min(1.0, exp_faces / 1.5)
                    s_xm *= 1.0 + p_f * ((2.0 ** n_photo) - 1.0)
                if n_trib > 0 and kq_cnt > 0:
                    played_kq = min(3.0, float(kq_cnt)) if in_hand else min(2.5, exp_kq * 0.75)
                    s_xm *= 2.0 ** min(5.0, played_kq * n_trib)
                if glass_cnt > 0:
                    s_xm *= 1.0 + min(1.0, exp_glass * 0.5)
                eff_xm = min(64.0, s_xm)
                tier = 5.0 if eff_xm > 1.05 else 3.2
            else:
                eff_xm = 1.0
                tier = 2.0
        elif jk == "j_mime":
            m_pow = exp_steel + (exp_kings * n_baron if n_baron > 0 else 0.0)
            eff_xm = 1.5 ** min(8.0, m_pow)
            tier = 5.0 if eff_xm > 1.05 else 3.2
        elif jk == "j_hack":
            if low25_x_cnt > 0:
                eff_xm = 1.5 ** min(4.0, low25_x_cnt * scale)
                tier = 5.0 if eff_xm > 1.05 else 3.2
            else:
                eff_xm = 1.0
                tier = 3.2 if low25_cnt > 0 else 2.0
        elif jk == "j_baseball":
            tier = 5.0 if eff_xm > 1.05 else 2.0
        elif jk == "j_caino":
            tier = 5.0 if eff_xm > 1.05 else 1.5
        elif tier >= 4.0:
            tier = 5.0 if eff_xm > 1.05 else 1.5
        mult_v = _est_add_mult(j, state, n, copyable_only=True)
        return (tier, eff_xm, mult_v)

    best_tgt = max(compat, key=_combat_rank)
    best_tier, best_xm, _ = _combat_rank(best_tgt)
    bps = sorted(
        (j for j in copiers if j.key == "j_blueprint"),
        key=lambda j: 0 if j.edition == "holo" else (2 if j.edition == "polychrome" else 1),
    )
    bss = sorted(
        (j for j in copiers if j.key == "j_brainstorm"),
        key=lambda j: 0 if j.edition == "holo" else (2 if j.edition == "polychrome" else 1),
    )

    # Allow splitting Blueprint + Brainstorm across top-2 multiplicative/retrigger targets when splitting beats stacking
    if bps and bss and best_tier >= 5.0:
        n_bp, n_bs = len(bps), len(bss)
        n_tot = n_bp + n_bs
        split_pair: Optional[Tuple[JokerCard, JokerCard]] = None
        if best_tgt.key in ("j_photograph", "j_hanging_chad") and face_cnt > 0:
            pj = next((j for j in compat if j.key == "j_photograph"), None)
            cj = next((j for j in compat if j.key == "j_hanging_chad"), None)
            if pj is not None and cj is not None:
                t0 = 1 + 2 * n_chad + sock_extra + dusk_extra + selzer_extra
                stack_e = max((n_photo + n_tot) * t0, n_photo * (t0 + 2 * n_tot))
                sp_bs_x = (n_photo + n_bs) * (t0 + 2 * n_bp)
                sp_bs_r = (n_photo + n_bp) * (t0 + 2 * n_bs)
                if max(sp_bs_x, sp_bs_r) > stack_e:
                    split_pair = (pj, cj) if sp_bs_x >= sp_bs_r else (cj, pj)
        if split_pair is None and best_tgt.key in ("j_triboulet", "j_hanging_chad", "j_sock_and_buskin") and kq_cnt > 0:
            tj = next((j for j in compat if j.key == "j_triboulet"), None)
            cj = next((j for j in compat if j.key == "j_hanging_chad"), None)
            sj = next((j for j in compat if j.key == "j_sock_and_buskin"), None)
            if tj is not None and cj is not None:
                t0 = 1 + 2 * n_chad + sock_extra + dusk_extra + selzer_extra
                stack_e = max((n_trib + n_tot) * t0, n_trib * (t0 + 2 * n_tot))
                sp_bs_x = (n_trib + n_bs) * (t0 + 2 * n_bp)
                sp_bs_r = (n_trib + n_bp) * (t0 + 2 * n_bs)
                if max(sp_bs_x, sp_bs_r) > stack_e:
                    split_pair = (tj, cj) if sp_bs_x >= sp_bs_r else (cj, tj)
            if split_pair is None and tj is not None and sj is not None:
                t0 = 1 + sock_extra + dusk_extra + selzer_extra
                g_tie = 0.05 if (glass_cnt > 0 or poly_cnt > 0) else 0.0
                stack_e = max((n_trib + n_tot + g_tie) * t0, (n_trib + g_tie) * (t0 + n_tot))
                sp_bs_x = (n_trib + n_bs + g_tie) * (t0 + n_bp)
                sp_bs_r = (n_trib + n_bp + g_tie) * (t0 + n_bs)
                if max(sp_bs_x, sp_bs_r) > stack_e + 1e-9:
                    split_pair = (tj, sj) if sp_bs_x >= sp_bs_r else (sj, tj)
        if split_pair is None and best_tgt.key in ("j_baron", "j_mime") and king_cnt > 0:
            bj = next((j for j in compat if j.key == "j_baron"), None)
            mj = next((j for j in compat if j.key == "j_mime"), None)
            if bj is not None and mj is not None:
                s_eff = min(1.0, exp_steel / max(1.0, exp_kings)) if steel_cnt > 0 else 0.0
                t0 = 1 + mime_extra
                stack_e = max((n_baron + n_tot + s_eff) * t0, (n_baron + s_eff) * (t0 + n_tot))
                sp_bs_x = (n_baron + n_bs + s_eff) * (t0 + n_bp)
                sp_bs_r = (n_baron + n_bp + s_eff) * (t0 + n_bs)
                tie_ok = (steel_cnt > 0 or gold_blue_cnt > 0)
                if max(sp_bs_x, sp_bs_r) > (stack_e - 1e-9 if tie_ok else stack_e + 1e-9):
                    split_pair = (bj, mj) if sp_bs_x >= sp_bs_r else (mj, bj)
        if split_pair is not None:
            t1, t2 = split_pair
            rest_sp = [j for j in fixed if j is not t1 and j is not t2]
            return [t1] + rest_sp + bps + [t2] + bss

    tgt_is_x = (
        best_tier >= 5.0
        or _is_xmult_joker(best_tgt, has_baseball=has_baseball, copyable_only=True)
        or best_tgt.key in _CARD_HELD_XMULT_KEYS
        or (best_tgt.key == "j_baseball" and _est_joker_xmult(best_tgt, state, has_baseball=has_baseball, copyable_only=True) > 1.05)
    )
    if bss:
        if not bps and tgt_is_x and not _is_mult_joker(best_tgt, copyable_only=True):
            xm_est = max(1.5, best_xm)
            add_cands = [
                j for j in compat
                if _is_mult_joker(j, copyable_only=True) and not _is_xmult_joker(j, has_baseball=has_baseball, copyable_only=True)
            ]
            if add_cands:
                best_add = max(add_cands, key=lambda j: _est_add_mult(j, state, n, copyable_only=True))
                est_base_mult_bs = max(
                    4.0,
                    max((float(h.mult) for h in state.hands.values() if int(h.played or 0) >= 3), default=4.0),
                )
                # Compute exact Mult entering Stage 5 (B_enter5): base hand mult + expected Stage-3/4 card +Mult,
                # multiplied by active Stage-3/4 xMult/retrigger factors (automatically includes best_tgt if Stage-3/4!).
                s3_add_m = 4.0 * min(2.0, mmult_cnt * scale) + 10.0 * min(2.0, holo_cnt * scale)
                s4_add_m = 0.0
                played_face_est = min(3.0, float(face_cnt)) if in_hand else min(2.5, exp_faces * 0.75)
                played_fib_est = min(3.0, fib_cnt * scale * (0.65 if in_hand else 0.75))
                played_even_est = min(3.0, even_cnt * scale * (0.65 if in_hand else 0.75))
                played_ace_est = min(2.5, ace_cnt * scale * (0.65 if in_hand else 0.75))
                played_wt_est = min(2.5, wt_cnt * scale * (0.65 if in_hand else 0.75))
                retrig_all_s3 = float(1 + dusk_extra + selzer_extra)
                for jf in fixed:
                    if jf.debuff or jf.hidden:
                        continue
                    jfk = jf.key
                    jfab = jf.ability
                    if jfk == "j_smiley" and face_cnt > 0:
                        s3_add_m += float(jfab.get("extra", 5) or 5) * (
                            played_face_est * float(1 + sock_extra + dusk_extra + selzer_extra) + float(chad_extra)
                        )
                    elif jfk == "j_fibonacci" and fib_cnt > 0:
                        s3_add_m += float(jfab.get("extra", 8) or 8) * (played_fib_est * retrig_all_s3 + float(chad_extra) * 0.5)
                    elif jfk == "j_onyx_agate" and clubs_cnt > 0:
                        s3_add_m += float(jfab.get("extra", 7) or 7) * min(4.0, exp_clubs * 0.65) * retrig_all_s3
                    elif jfk == "j_even_steven" and even_cnt > 0:
                        s3_add_m += float(jfab.get("extra", 4) or 4) * played_even_est * retrig_all_s3
                    elif jfk == "j_scholar" and ace_cnt > 0:
                        ex_sc = jfab.get("extra") if isinstance(jfab.get("extra"), dict) else {}
                        s3_add_m += float(ex_sc.get("mult", 4) or 4) * played_ace_est * retrig_all_s3
                    elif jfk == "j_walkie_talkie" and wt_cnt > 0:
                        ex_wt = jfab.get("extra") if isinstance(jfab.get("extra"), dict) else {}
                        s3_add_m += float(ex_wt.get("mult", 4) or 4) * played_wt_est * retrig_all_s3
                    elif jfk == "j_greedy_joker" and diamonds_cnt > 0:
                        ex_su = jfab.get("extra") if isinstance(jfab.get("extra"), dict) else {}
                        s3_add_m += float(ex_su.get("s_mult", 3) or 3) * min(4.0, exp_diamonds * 0.65) * retrig_all_s3
                    elif jfk == "j_lusty_joker" and hearts_cnt > 0:
                        ex_su = jfab.get("extra") if isinstance(jfab.get("extra"), dict) else {}
                        s3_add_m += float(ex_su.get("s_mult", 3) or 3) * min(4.0, exp_hearts * 0.65) * retrig_all_s3
                    elif jfk == "j_wrathful_joker" and spades_cnt > 0:
                        ex_su = jfab.get("extra") if isinstance(jfab.get("extra"), dict) else {}
                        s3_add_m += float(ex_su.get("s_mult", 3) or 3) * min(4.0, exp_spades * 0.65) * retrig_all_s3
                    elif jfk == "j_gluttenous_joker" and clubs_cnt > 0:
                        ex_su = jfab.get("extra") if isinstance(jfab.get("extra"), dict) else {}
                        s3_add_m += float(ex_su.get("s_mult", 3) or 3) * min(4.0, exp_clubs * 0.65) * retrig_all_s3
                    elif jfk == "j_shoot_the_moon" and queen_cnt > 0:
                        s4_add_m += float(jfab.get("extra", 13) or 13) * exp_queens * float(1 + mime_extra)
                    elif jfk == "j_raised_fist":
                        rf_val = rf_min_chips if (in_hand and rf_min_chips < 100.0) else 6.0
                        s4_add_m += 2.0 * max(2.0, min(11.0, rf_val)) * float(1 + mime_extra)

                s3_xm = 1.0
                if n_photo > 0 and face_cnt > 0:
                    p_f3 = 1.0 if in_hand else min(1.0, exp_faces / 1.5)
                    f_ret3 = min(5, 1 + chad_extra + sock_extra + dusk_extra + selzer_extra)
                    s3_xm *= 1.0 + p_f3 * ((2.0 ** (n_photo * f_ret3)) - 1.0)
                if n_trib > 0 and kq_cnt > 0:
                    p_kq3 = min(3.0, float(kq_cnt)) if in_hand else min(2.5, exp_kq * 0.75)
                    kq_tr3 = p_kq3 * float(1 + sock_extra + dusk_extra + selzer_extra) + (float(chad_extra) if p_kq3 >= 0.75 else 0.0)
                    s3_xm *= 2.0 ** min(8.0, kq_tr3 * float(n_trib))
                if n_idol > 0 and idol_cnt > 0:
                    exp_id3 = min(3.0, idol_cnt * scale)
                    id_tr3 = exp_id3 * float(1 + dusk_extra + selzer_extra) + (float(chad_extra) if exp_id3 >= 0.5 else 0.0)
                    s3_xm *= 2.0 ** min(8.0, id_tr3 * float(n_idol))
                if n_blood > 0 and hearts_cnt > 0:
                    h_tr3 = min(5.0, exp_hearts) * float(1 + dusk_extra + selzer_extra) + (float(chad_extra) if exp_hearts >= 0.75 else 0.0)
                    s3_xm *= (1.0 + 0.5 * p_bs) ** min(8.0, h_tr3 * float(n_blood))
                if n_anc > 0 and exp_anc > 0.05:
                    a_tr3 = min(5.0, exp_anc) * float(1 + dusk_extra + selzer_extra) + (float(chad_extra) if exp_anc >= 0.75 else 0.0)
                    s3_xm *= 1.5 ** min(8.0, a_tr3 * float(n_anc))
                if glass_cnt > 0:
                    g_tr3 = min(2.5, exp_glass * (0.75 if in_hand else 0.5)) * float(1 + dusk_extra + selzer_extra + (n_hack if low25_x_cnt > 0 else 0)) + (float(chad_extra) if in_hand else 0.0)
                    s3_xm *= 2.0 ** min(6.0, g_tr3)
                if poly_cnt > 0:
                    po_tr3 = min(2.5, exp_poly * (0.75 if in_hand else 0.5)) * float(1 + dusk_extra + selzer_extra)
                    s3_xm *= 1.5 ** min(4.0, po_tr3)
                s4_xm = 1.0
                if n_baron > 0 and king_cnt > 0:
                    k_h4 = min(6.0, float(king_cnt)) if in_hand else exp_kings
                    s4_xm *= 1.5 ** min(10.0, k_h4 * float(1 + mime_extra) * float(n_baron))
                if steel_cnt > 0:
                    s4_xm *= 1.5 ** min(8.0, exp_steel * float(1 + mime_extra))
                b_enter5 = min(1e6, ((est_base_mult_bs + s3_add_m) * min(1e4, s3_xm) + s4_add_m) * min(1e4, s4_xm))
                best_add_mv = _est_add_mult(best_add, state, n, copyable_only=True)
                if best_add_mv > b_enter5 * max(0.5, xm_est - 1.0):
                    best_tgt = best_add
                    tgt_is_x = False
        rest = [j for j in fixed if j is not best_tgt]
        is_add_tgt = _is_mult_joker(best_tgt, copyable_only=True) and not tgt_is_x
        if bps:
            if is_add_tgt:
                non_x = [j for j in rest if not _is_xmult_joker(j, has_baseball=has_baseball)]
                only_x = [j for j in rest if _is_xmult_joker(j, has_baseball=has_baseball)]
                non_poly_bps = [j for j in bps if j.edition != "polychrome"]
                poly_bps = [j for j in bps if j.edition == "polychrome"]
                if poly_bps:
                    # Place Polychrome Blueprints immediately before the final Brainstorm (chaining -> slot 0 -> best_tgt)
                    # so their 1.5x edition fires AFTER best_tgt and all non_x +Mult jokers instead of at slot 0!
                    return non_poly_bps + [best_tgt] + non_x + bss[:-1] + poly_bps + [bss[-1]] + only_x
                return bps + [best_tgt] + non_x + bss + only_x
            return [best_tgt] + rest + bps + bss
        if is_add_tgt:
            non_x = [j for j in rest if not _is_xmult_joker(j, has_baseball=has_baseball)]
            only_x = [j for j in rest if _is_xmult_joker(j, has_baseball=has_baseball)]
            return [best_tgt] + non_x + bss + only_x
        return [best_tgt] + rest + bss
    is_add_no_bs = _is_mult_joker(best_tgt, copyable_only=True) and not tgt_is_x
    if is_add_no_bs and any(j.edition == "polychrome" for j in bps):
        rest_no_bs = [j for j in fixed if j is not best_tgt]
        non_x_nb = [j for j in rest_no_bs if not _is_xmult_joker(j, has_baseball=has_baseball)]
        only_x_nb = [j for j in rest_no_bs if _is_xmult_joker(j, has_baseball=has_baseball)]
        return non_x_nb + bps + [best_tgt] + only_x_nb
    idx = fixed.index(best_tgt)
    return fixed[:idx] + bps + fixed[idx:]


def acorn_public_sig(j: JokerCard) -> Tuple[Optional[str], int, bool, bool, bool]:
    """Return legal publicly visible UI attributes on face-down (Amber Acorn) jokers."""
    return (j.edition, int(j.sell_cost), bool(j.eternal), bool(j.perishable), bool(j.rental))


def _acorn_mult_register_rank(j: JokerCard, has_baseball: bool = False) -> float:
    """Order sensitivity on the Mult register (-1: Stage-5 +Mult left, 0: +Chips/util neutral, +1: xMult right)."""
    if j.key == "j_brainstorm":
        return 0.50
    if j.key == "j_blueprint":
        return 0.75
    is_m = _is_mult_joker(j)
    is_x = _is_xmult_joker(j, has_baseball=has_baseball) or j.key in _CARD_HELD_XMULT_KEYS
    if is_m and is_x:
        return 0.35
    if is_x:
        return 1.0
    if j.key in _CARD_MULT_KEYS:
        return -0.25
    if is_m:
        return -1.0
    return 0.0


def init_acorn_assignments(
    live_jokers: Sequence[JokerCard],
    known_jokers: Sequence[JokerCard],
    max_assignments: int = 720,
) -> List[Tuple[JokerCard, ...]]:
    """Build valid mappings of current face-down slots `0..n-1` to `known_jokers` via public signatures."""
    n = len(live_jokers)
    m = len(known_jokers)
    if n == 0 or m == 0 or n > 8:
        return []

    def _clone_kj(kj: JokerCard, lj: JokerCard) -> JokerCard:
        jc = copy.copy(kj)
        jc.hidden = False
        jc.debuff = bool(lj.debuff)
        jc.ability = dict(kj.ability) if isinstance(kj.ability, dict) else {}
        return jc

    def _clone_live(lj: JokerCard) -> JokerCard:
        jc = copy.copy(lj)
        jc.hidden = False
        jc.ability = dict(lj.ability) if isinstance(lj.ability, dict) else {}
        return jc

    used_k = [False] * m
    slots: List[Optional[JokerCard]] = [None] * n
    n_hid = sum(1 for lj in live_jokers if lj.hidden or not lj.key)
    free_to_claim = max(0, m - n_hid)
    for pos, lj in enumerate(live_jokers):
        if not lj.hidden and lj.key:
            slots[pos] = _clone_live(lj)
            match_ki = next(
                (ki for ki, kj in enumerate(known_jokers) if not used_k[ki] and lj.sort_id and kj.sort_id == lj.sort_id and kj.key == lj.key),
                None,
            )
            if match_ki is None and free_to_claim > 0:
                match_ki = next(
                    (ki for ki, kj in enumerate(known_jokers) if not used_k[ki] and kj.key == lj.key and acorn_public_sig(kj) == acorn_public_sig(lj)),
                    None,
                )
            if match_ki is None and free_to_claim > 0:
                match_ki = next(
                    (ki for ki, kj in enumerate(known_jokers) if not used_k[ki] and kj.key == lj.key),
                    None,
                )
            if match_ki is not None:
                used_k[match_ki] = True
                if free_to_claim > 0:
                    free_to_claim -= 1

    hid_pos = [pos for pos in range(n) if slots[pos] is None]
    if not hid_pos:
        return [tuple(slots)]  # type: ignore[arg-type]
    rem_known = [kj for ki, kj in enumerate(known_jokers) if not used_k[ki]]
    nh, mk = len(hid_pos), len(rem_known)

    if nh <= mk and mk <= 8:
        def _build(match_full_sig: bool) -> List[Tuple[JokerCard, ...]]:
            out: List[Tuple[JokerCard, ...]] = []
            used = [False] * mk
            cur = list(slots)

            def _dfs(h_i: int) -> None:
                if len(out) >= max_assignments:
                    return
                if h_i == nh:
                    out.append(tuple(cur))  # type: ignore[arg-type]
                    return
                pos = hid_pos[h_i]
                lj = live_jokers[pos]
                lsig = acorn_public_sig(lj)
                for ki, kj in enumerate(rem_known):
                    if used[ki]:
                        continue
                    if match_full_sig:
                        if acorn_public_sig(kj) != lsig:
                            continue
                    else:
                        if kj.edition != lj.edition:
                            continue
                    used[ki] = True
                    cur[pos] = _clone_kj(kj, lj)
                    _dfs(h_i + 1)
                    cur[pos] = None
                    used[ki] = False

            _dfs(0)
            return out

        exact = _build(match_full_sig=True)
        if exact:
            return exact
        ed_only = _build(match_full_sig=False) if nh <= 6 else []
        if ed_only:
            return ed_only

    # Best-effort greedy matching when jokers were spawned (Riff-Raff), destroyed (Dagger/Seltzer), or sell-value shifted
    used_r = [False] * mk
    for strict in (True, False):
        for pos in hid_pos:
            if slots[pos] is not None:
                continue
            lj = live_jokers[pos]
            lsig = acorn_public_sig(lj)
            best_ki: Optional[int] = None
            best_score: Tuple[int, int, int] = (-999, -999, -999)
            for ki, kj in enumerate(rem_known):
                if used_r[ki]:
                    continue
                if strict and acorn_public_sig(kj) != lsig:
                    continue
                ed_ok = 1 if kj.edition == lj.edition else 0
                st_ok = 1 if (bool(kj.eternal) == bool(lj.eternal) and bool(kj.rental) == bool(lj.rental)) else 0
                sc_diff = -abs(int(kj.sell_cost) - int(lj.sell_cost))
                cand_sc = (ed_ok, st_ok, sc_diff)
                if cand_sc > best_score:
                    best_score = cand_sc
                    best_ki = ki
            if best_ki is not None:
                used_r[best_ki] = True
                slots[pos] = _clone_kj(rem_known[best_ki], lj)

    final_assn: List[JokerCard] = []
    for pos, lj in enumerate(live_jokers):
        if slots[pos] is not None:
            final_assn.append(slots[pos])  # type: ignore[arg-type]
        else:
            final_assn.append(
                JokerCard(
                    index=lj.index,
                    sort_id=lj.sort_id,
                    key="j_joker",
                    name="Joker",
                    edition=lj.edition,
                    rarity=1,
                    cost=int(lj.cost or 2),
                    sell_cost=int(lj.sell_cost or 1),
                    eternal=bool(lj.eternal),
                    perishable=bool(lj.perishable),
                    rental=bool(lj.rental),
                    debuff=bool(lj.debuff),
                    hidden=False,
                    ability={"mult": 0},
                )
            )
    return [tuple(final_assn)]


def permute_acorn_assignments(
    assignments: Sequence[Tuple[JokerCard, ...]],
    joker_order: Optional[Sequence[int]],
) -> List[Tuple[JokerCard, ...]]:
    """Update surviving slot->Joker assignments after applying 1-based `joker_order` to `G.jokers`."""
    if not assignments or not joker_order:
        return list(assignments)
    n = len(assignments[0])
    if len(joker_order) != n or sorted(joker_order) != list(range(1, n + 1)):
        return list(assignments)
    return [tuple(assn[idx - 1] for idx in joker_order) for assn in assignments]


def choose_acorn_slot_order(
    state: GameState,
    assignments: Optional[Sequence[Tuple[JokerCard, ...]]] = None,
) -> Optional[List[int]]:
    """Return 1-based face-down joker permutation if public-signature / score-deduced ordering strictly improves."""
    n = len(state.jokers)
    if n <= 1 or not any(j.hidden for j in state.jokers):
        return None

    assignments = [a for a in assignments if len(a) == n] if assignments else []
    if not assignments:
        ed_ranks = [2 if j.edition == "polychrome" else (-1 if j.edition == "holo" else 0) for j in state.jokers]
        cur_ed_tie = sum(pos * ed_ranks[pos] for pos in range(n))
        cand_ed = sorted(range(n), key=lambda i: ed_ranks[i])
        if sum(pos * ed_ranks[cand_ed[pos]] for pos in range(n)) > cur_ed_tie:
            return [i + 1 for i in cand_ed]
        return None

    max_eval = 48
    if len(assignments) <= max_eval:
        eval_assns = list(assignments)
    else:
        eval_assns = [assignments[(k * len(assignments)) // max_eval] for k in range(max_eval)]
    has_bb = any(any(not j.debuff and j.key == "j_baseball" for j in a) for a in eval_assns)
    slot_mrank = [
        sum(_acorn_mult_register_rank(a[i], has_baseball=has_bb) for a in eval_assns) / float(len(eval_assns))
        for i in range(n)
    ]
    slot_bs_prob = [
        sum(1.0 for a in eval_assns if a[i].key == "j_brainstorm") / float(len(eval_assns))
        for i in range(n)
    ]

    probe_st = copy.copy(state)
    probe_st.hands_left = max(1, int(state.hands_left or 1))
    probe_st.discards_left = max(0, int(state.discards_left or 0))

    ref_assn = list(eval_assns[0])
    syn_st = copy.copy(state)
    syn_st.jokers = ref_assn
    ref_jokers = fast_scoring_joker_order(syn_st)
    has_ff_ac = any(not j.debuff and j.key == "j_four_fingers" for j in ref_assn)
    has_sc_ac = any(not j.debuff and j.key == "j_shortcut" for j in ref_assn)
    has_sm_ac = any(not j.debuff and j.key == "j_smeared" for j in ref_assn)

    played_probe: List[PlayingCard] = []
    held_probe: List[PlayingCard] = []
    probe_hand_name = "Pair"
    vis_hand_ac = [c for c in state.hand if not c.hidden]
    if vis_hand_ac:
        cand_plays_ac: List[List[PlayingCard]] = []
        seen_ac: set[Tuple[int, ...]] = set()

        def _add_ac_cand(cards_c: Sequence[PlayingCard]) -> None:
            if not cards_c:
                return
            p_c = list(cards_c[:5])
            sig_c = tuple(sorted(id(x) for x in p_c))
            if sig_c not in seen_ac:
                seen_ac.add(sig_c)
                cand_plays_ac.append(p_c)

        req_f_ac = 4 if has_ff_ac else 5
        for s_ac in ("Spades", "Hearts", "Clubs", "Diamonds"):
            sc_ac = [c for c in vis_hand_ac if c.is_suit(s_ac, smeared=has_sm_ac, ignore_debuff=True)]
            if len(sc_ac) >= req_f_ac:
                sc_ac.sort(key=lambda c: (0 if c.debuff else 1, c.base_chips + c.bonus_chips), reverse=True)
                _add_ac_cand(sc_ac[:5])

        by_rank_ac: Dict[int, List[PlayingCard]] = {}
        for c in vis_hand_ac:
            if not c.is_stone:
                by_rank_ac.setdefault(c.rank_id, []).append(c)
        groups_ac = sorted(
            by_rank_ac.values(),
            key=lambda g: (len(g), sum(1 for x in g if not x.debuff), g[0].rank_id),
            reverse=True,
        )
        if groups_ac:
            _add_ac_cand(groups_ac[0][:5])
            if len(groups_ac) >= 2:
                if len(groups_ac[0]) >= 3 and len(groups_ac[1]) >= 2:
                    _add_ac_cand(groups_ac[0][:3] + groups_ac[1][:2])
                if len(groups_ac[0]) >= 2 and len(groups_ac[1]) >= 2:
                    _add_ac_cand(groups_ac[0][:2] + groups_ac[1][:2])
            if len(groups_ac[0]) >= 2:
                _add_ac_cand(groups_ac[0][:2])

        by_rid_ac: Dict[int, PlayingCard] = {}
        for c in vis_hand_ac:
            if not c.is_stone and (c.rank_id not in by_rid_ac or (0 if c.debuff else 1, c.base_chips) > (0 if by_rid_ac[c.rank_id].debuff else 1, by_rid_ac[c.rank_id].base_chips)):
                by_rid_ac[c.rank_id] = c
        req_s_ac = 4 if has_ff_ac else 5
        if len(by_rid_ac) >= req_s_ac:
            max_gap_ac = 2 if has_sc_ac else 1
            r_pool_ac = sorted(by_rid_ac.keys(), reverse=True) + ([1] if 14 in by_rid_ac else [])
            seq_ac: List[PlayingCard] = []
            last_r_ac: Optional[int] = None
            for r_ac in r_pool_ac:
                cr_ac = by_rid_ac[14 if r_ac == 1 else r_ac]
                if last_r_ac is None or 1 <= (last_r_ac - r_ac) <= max_gap_ac:
                    seq_ac.append(cr_ac)
                    last_r_ac = r_ac
                    if len(seq_ac) == req_s_ac:
                        _add_ac_cand(seq_ac)
                        break
                else:
                    seq_ac = [cr_ac]
                    last_r_ac = r_ac

        _add_ac_cand([max(vis_hand_ac, key=lambda c: (0 if c.debuff else 1, c.base_chips + c.bonus_chips))])
        if len(vis_hand_ac) <= 5:
            _add_ac_cand(vis_hand_ac)

        best_ac_sc = -1.0
        for p_ac in cand_plays_ac:
            pset_ac = {id(x) for x in p_ac}
            h_ac = [c for c in state.hand if id(c) not in pset_ac]
            res_ac = score_hand(probe_st, p_ac, h_ac, ref_jokers)
            sc_ac_v = -1.0 if res_ac.debuffed_hand else float(res_ac.expected_score)
            if not played_probe or sc_ac_v > best_ac_sc:
                best_ac_sc = sc_ac_v
                played_probe = p_ac
                held_probe = h_ac
                probe_hand_name = res_ac.hand_name

    if not played_probe:
        prim_hand_ac, prim_suit_ac = infer_primary_hand_and_suit(syn_st)
        probe_hand_name = prim_hand_ac or "Pair"
        anc_s_ac = str((state.targets or {}).get("ancient_suit") or "")
        suit0 = prim_suit_ac or (
            "Hearts"
            if any(not j.debuff and j.key == "j_bloodstone" for j in ref_assn)
            else (anc_s_ac if anc_s_ac in ("Spades", "Hearts", "Clubs", "Diamonds") else "Spades")
        )
        other_suits = [s for s in ("Clubs", "Spades", "Hearts", "Diamonds") if s != suit0]

        def _syn_c(idx_s: int, rk_name: str, rk_id: int, su: str, b_ch: int) -> PlayingCard:
            return PlayingCard(index=idx_s, sort_id=idx_s, rank=rk_name, rank_id=rk_id, suit=su, base_chips=b_ch)

        if probe_hand_name == "Flush":
            played_probe = [
                _syn_c(901, "King", 13, suit0, 10),
                _syn_c(902, "Queen", 12, suit0, 10),
                _syn_c(903, "10", 10, suit0, 10),
                _syn_c(904, "8", 8, suit0, 8),
                _syn_c(905, "5", 5, suit0, 5),
            ]
        elif probe_hand_name == "Straight Flush":
            played_probe = [
                _syn_c(901, "Ace", 14, suit0, 11),
                _syn_c(902, "King", 13, suit0, 10),
                _syn_c(903, "Queen", 12, suit0, 10),
                _syn_c(904, "Jack", 11, suit0, 10),
                _syn_c(905, "10", 10, suit0, 10),
            ]
        elif probe_hand_name == "Flush Five":
            played_probe = [_syn_c(901 + k, "King", 13, suit0, 10) for k in range(5)]
        elif probe_hand_name == "Flush House":
            played_probe = [
                _syn_c(901, "King", 13, suit0, 10),
                _syn_c(902, "King", 13, suit0, 10),
                _syn_c(903, "King", 13, suit0, 10),
                _syn_c(904, "Queen", 12, suit0, 10),
                _syn_c(905, "Queen", 12, suit0, 10),
            ]
        elif probe_hand_name == "Straight":
            played_probe = [
                _syn_c(901, "King", 13, suit0, 10),
                _syn_c(902, "Queen", 12, other_suits[0], 10),
                _syn_c(903, "Jack", 11, other_suits[1], 10),
                _syn_c(904, "10", 10, other_suits[2], 10),
                _syn_c(905, "9", 9, suit0, 9),
            ]
        elif probe_hand_name in ("Four of a Kind", "Five of a Kind"):
            k_n = 5 if probe_hand_name == "Five of a Kind" else 4
            s_cycle = [suit0] + other_suits + [suit0]
            played_probe = [_syn_c(901 + k, "King", 13, s_cycle[k], 10) for k in range(k_n)]
        elif probe_hand_name == "Full House":
            played_probe = [
                _syn_c(901, "King", 13, suit0, 10),
                _syn_c(902, "King", 13, other_suits[0], 10),
                _syn_c(903, "King", 13, other_suits[1], 10),
                _syn_c(904, "Queen", 12, suit0, 10),
                _syn_c(905, "Queen", 12, other_suits[0], 10),
            ]
        elif probe_hand_name == "Three of a Kind":
            played_probe = [
                _syn_c(901, "King", 13, suit0, 10),
                _syn_c(902, "King", 13, other_suits[0], 10),
                _syn_c(903, "King", 13, other_suits[1], 10),
            ]
        elif probe_hand_name == "Two Pair":
            played_probe = [
                _syn_c(901, "King", 13, suit0, 10),
                _syn_c(902, "King", 13, other_suits[0], 10),
                _syn_c(903, "Queen", 12, suit0, 10),
                _syn_c(904, "Queen", 12, other_suits[0], 10),
            ]
        elif probe_hand_name == "High Card":
            played_probe = [_syn_c(901, "King", 13, suit0, 10)]
        else:
            played_probe = [
                _syn_c(901, "King", 13, suit0, 10),
                _syn_c(902, "King", 13, other_suits[0], 10),
            ]
        held_probe = [
            _syn_c(911, "Queen", 12, "Spades", 10),
            _syn_c(912, "King", 13, "Clubs", 10),
            _syn_c(913, "9", 9, "Spades", 9),
        ]

    if probe_hand_name in probe_st.hands:
        ph_p = copy.copy(probe_st.hands[probe_hand_name])
        ph_p.played_this_round = max(1, int(getattr(ph_p, "played_this_round", 0) or 0))
        probe_st.hands = {**probe_st.hands, probe_hand_name: ph_p}

    identity = list(range(n))
    cand_perms: List[List[int]] = [identity]
    seen_p = {tuple(identity)}
    mrank_sorted = sorted(range(n), key=lambda i: slot_mrank[i])
    if tuple(mrank_sorted) not in seen_p:
        seen_p.add(tuple(mrank_sorted))
        cand_perms.append(mrank_sorted)
    if n <= 5 or (n == 6 and len(eval_assns) <= 12):
        for p in itertools.permutations(range(n)):
            if p not in seen_p:
                seen_p.add(p)
                cand_perms.append(list(p))
    else:
        for s in range(n):
            rest_s = [x for x in mrank_sorted if x != s]
            p_front = [s] + rest_s
            if tuple(p_front) not in seen_p:
                seen_p.add(tuple(p_front))
                cand_perms.append(p_front)
            for b in rest_s:
                rest_sb = [x for x in rest_s if x != b]
                for cand_sb in ([s, b] + rest_sb, [s] + rest_sb + [b]):
                    if tuple(cand_sb) not in seen_p:
                        seen_p.add(tuple(cand_sb))
                        cand_perms.append(cand_sb)
            for pos_ins in range(len(rest_s) + 1):
                cand_ins = rest_s[:pos_ins] + [s] + rest_s[pos_ins:]
                if tuple(cand_ins) not in seen_p:
                    seen_p.add(tuple(cand_ins))
                    cand_perms.append(cand_ins)

    def _eval_perm(perm: List[int]) -> Tuple[float, float, float]:
        scores = [
            float(score_hand(probe_st, played_probe, held_probe, [assn[i] for i in perm]).expected_score)
            for assn in eval_assns
        ]
        min_s = min(scores)
        mean_s = sum(scores) / float(len(scores))
        tie_m = sum(pos * slot_mrank[perm[pos]] for pos in range(n)) - 2.0 * slot_bs_prob[perm[0]]
        return (round(min_s, 1), round(mean_s, 1), round(tie_m, 4))

    id_key = _eval_perm(identity)
    best_perm = identity
    best_key = id_key
    for cp in cand_perms[1:]:
        ck = _eval_perm(cp)
        if ck > best_key:
            best_key = ck
            best_perm = cp

    if best_perm != identity:
        return [i + 1 for i in best_perm]
    return None


def _sync_acorn_assignment_after_play(
    state_before: GameState,
    state_after: GameState,
    played: List[PlayingCard],
    assn: Tuple[JokerCard, ...],
    res: ScoreResult,
) -> Tuple[JokerCard, ...]:
    """Sync mutable joker `ability` fields for a surviving Amber Acorn assignment after a play."""
    synced: List[JokerCard] = []
    for pos, kj in enumerate(assn):
        jc = copy.copy(kj)
        jc.hidden = False
        jc.ability = dict(kj.ability) if isinstance(kj.ability, dict) else {}
        if pos < len(state_after.jokers):
            jc.debuff = bool(state_after.jokers[pos].debuff)
        synced.append(jc)

    if res.debuffed_hand:
        return tuple(synced)

    has_ff = any(not j.debuff and j.key == "j_four_fingers" for j in synced)
    has_sc = any(not j.debuff and j.key == "j_shortcut" for j in synced)
    has_sm = any(not j.debuff and j.key == "j_smeared" for j in synced)
    has_sp = any(not j.debuff and j.key == "j_splash" for j in synced)
    pareidolia = any(not j.debuff and j.key == "j_pareidolia" for j in synced)
    _, scoring_orig, poker_hands = evaluate_poker_hand(played, has_ff, has_sc, has_sm, has_sp)

    # Exact Wee retrigger count (with Blueprint/Brainstorm copies of retriggers)
    chad_e = 2 * _count_joker_key_copies(synced, "j_hanging_chad")
    sock_e = _count_joker_key_copies(synced, "j_sock_and_buskin")
    hack_e = _count_joker_key_copies(synced, "j_hack")
    dusk_e = _count_joker_key_copies(synced, "j_dusk") if state_before.hands_left <= 1 else 0
    selz_e = _count_joker_key_copies(synced, "j_selzer")
    twos_trigs = 0
    for idx_s, c in enumerate(res.scoring_cards):
        if c.debuff or c.hidden or c.is_stone or c.rank_id != 2:
            continue
        reps = 1 + (1 if c.seal == "Red" else 0) + (chad_e if idx_s == 0 else 0) + dusk_e + selz_e + hack_e
        if sock_e and pareidolia:
            reps += sock_e
        twos_trigs += reps

    # Exact DNA copies (Hand 1 single-card play) for Hologram scaling
    dna_added = 0
    if state_before.hands_played == 0 and len(played) == 1:
        dna_added = _count_joker_key_copies(synced, "j_dna")
    if dna_added == 0 and state_before.full_deck and state_after.full_deck and len(state_after.full_deck) > len(state_before.full_deck):
        dna_added = len(state_after.full_deck) - len(state_before.full_deck)

    vampired_ids: set[int] = set()
    gold_masked_ids: set[int] = set()
    for jp in synced:
        if jp.debuff:
            continue
        jk = jp.key
        ab = jp.ability
        if jk == "j_green_joker":
            ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
            ab["mult"] = float(ab.get("mult", 0.0) or 0.0) + float(ex.get("hand_add", 1.0) or 1.0)
        elif jk == "j_ride_the_bus":
            if res.resets_ride_the_bus:
                ab["mult"] = 0.0
            else:
                ab["mult"] = float(ab.get("mult", 0.0) or 0.0) + float(ab.get("extra", 1.0) if not isinstance(ab.get("extra"), dict) else 1.0)
        elif jk == "j_obelisk":
            if res.resets_obelisk:
                ab["x_mult"] = 1.0
            else:
                dob = float(ab.get("extra", 0.2) if not isinstance(ab.get("extra"), dict) else 0.2)
                ab["x_mult"] = float(ab.get("x_mult", 1.0) or 1.0) + dob
        elif jk == "j_trousers" and (poker_hands.get("Two Pair") or poker_hands.get("Full House")):
            dt = float(ab.get("extra", 2.0) if not isinstance(ab.get("extra"), dict) else 2.0)
            ab["mult"] = float(ab.get("mult", 0.0) or 0.0) + dt
        elif jk == "j_square" and len(played) == 4:
            exs = dict(ab.get("extra", {})) if isinstance(ab.get("extra"), dict) else {}
            exs["chips"] = float(exs.get("chips", 0.0) or 0.0) + float(exs.get("chip_mod", 4.0) or 4.0)
            ab["extra"] = exs
        elif jk == "j_runner" and poker_hands.get("Straight"):
            exr = dict(ab.get("extra", {})) if isinstance(ab.get("extra"), dict) else {}
            exr["chips"] = float(exr.get("chips", 0.0) or 0.0) + float(exr.get("chip_mod", 15.0) or 15.0)
            ab["extra"] = exr
        elif jk == "j_wee" and twos_trigs > 0:
            exw = dict(ab.get("extra", {})) if isinstance(ab.get("extra"), dict) else {}
            exw["chips"] = float(exw.get("chips", 0.0) or 0.0) + float(exw.get("chip_mod", 8.0) or 8.0) * float(twos_trigs)
            ab["extra"] = exw
        elif jk == "j_midas_mask":
            for c in scoring_orig:
                if not c.hidden and c.is_face(pareidolia=pareidolia):
                    gold_masked_ids.add(id(c))
                    vampired_ids.discard(id(c))
        elif jk == "j_vampire":
            cnt_v = 0
            for c in scoring_orig:
                has_enh = (c.enhancement != "none" and id(c) not in vampired_ids) or (id(c) in gold_masked_ids)
                if has_enh and not c.debuff:
                    vampired_ids.add(id(c))
                    gold_masked_ids.discard(id(c))
                    cnt_v += 1
            if cnt_v > 0:
                dv = float(ab.get("extra", 0.1) if not isinstance(ab.get("extra"), dict) else 0.1)
                ab["x_mult"] = float(ab.get("x_mult", 1.0) or 1.0) + dv * float(cnt_v)
        elif jk == "j_hologram" and dna_added > 0:
            dh = float(ab.get("extra", 0.25) if not isinstance(ab.get("extra"), dict) else 0.25)
            ab["x_mult"] = float(ab.get("x_mult", 1.0) or 1.0) + dh * float(dna_added)
        elif jk == "j_ice_cream" and isinstance(ab.get("extra"), dict):
            exi = dict(ab["extra"])
            rem_ic = max(0, int(exi.get("chips", 100)) - int(exi.get("chip_mod", 5)))
            exi["chips"] = rem_ic
            ab["extra"] = exi
            if rem_ic <= 0:
                jp.debuff = True
        elif jk in ("j_selzer", "j_seltzer"):
            ex_sz = ab.get("extra")
            if isinstance(ex_sz, dict):
                exs_z = dict(ex_sz)
                rem_sz = max(0, int(exs_z.get("hands", 10)) - 1)
                exs_z["hands"] = rem_sz
                ab["extra"] = exs_z
            else:
                rem_sz = max(0, int(10 if ex_sz is None else ex_sz) - 1)
                ab["extra"] = rem_sz
            if rem_sz <= 0:
                jp.debuff = True
        elif jk == "j_loyalty_card" and ab.get("loyalty_remaining") is not None:
            ex_l = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
            ev_l = int(ex_l.get("every", 5) or 5)
            rem_l = int(ab.get("loyalty_remaining") or 0) - 1
            ab["loyalty_remaining"] = ev_l if rem_l < 0 else rem_l

    return tuple(synced)


def update_acorn_assignments_after_discard(
    state: GameState,
    assignments: Sequence[Tuple[JokerCard, ...]],
    discarded_cards: Sequence[Union[PlayingCard, int]],
) -> List[Tuple[JokerCard, ...]]:
    """Sync discard-scaling joker abilities (Green, Ramen, Hit the Road, Castle, Yorick) across Acorn assignments."""
    if not assignments or not discarded_cards:
        return list(assignments)

    disc_objs: List[PlayingCard] = []
    for item in discarded_cards:
        if isinstance(item, PlayingCard):
            disc_objs.append(item)
        elif isinstance(item, int) and 1 <= item <= len(state.hand):
            disc_objs.append(state.hand[item - 1])
    n_disc = len(disc_objs)
    if n_disc == 0:
        return list(assignments)

    castle_suit = (state.targets or {}).get("castle_suit")
    updated: List[Tuple[JokerCard, ...]] = []
    for assn in assignments:
        synced: List[JokerCard] = []
        has_sm = any(not j.debuff and j.key == "j_smeared" for j in assn)
        for pos, kj in enumerate(assn):
            jc = copy.copy(kj)
            jc.hidden = False
            jc.ability = dict(kj.ability) if isinstance(kj.ability, dict) else {}
            if pos < len(state.jokers):
                jc.debuff = bool(state.jokers[pos].debuff)
            if not jc.debuff:
                jk = jc.key
                ab = jc.ability
                if jk == "j_green_joker":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    ab["mult"] = max(0.0, float(ab.get("mult", 0.0) or 0.0) - float(ex.get("disc_sub", 1.0) or 1.0))
                elif jk == "j_ramen":
                    raw_rm = ab.get("x_mult")
                    if raw_rm is None:
                        raw_rm = ab.get("Xmult", 2.0)
                    new_rm = max(1.0, round(float(raw_rm) - 0.01 * float(n_disc), 4))
                    ab["x_mult"] = new_rm
                    if "Xmult" in ab:
                        ab["Xmult"] = new_rm
                elif jk == "j_hit_the_road":
                    n_jacks = sum(1 for c in disc_objs if not c.hidden and not c.debuff and not c.is_stone and c.rank_id == 11)
                    if n_jacks > 0:
                        htr_s = float(ab.get("extra", 0.5) if not isinstance(ab.get("extra"), dict) else 0.5)
                        ab["x_mult"] = round(float(ab.get("x_mult", 1.0) or 1.0) + htr_s * float(n_jacks), 4)
                elif jk == "j_castle" and castle_suit:
                    n_cas = sum(1 for c in disc_objs if not c.hidden and not c.debuff and c.is_suit(str(castle_suit), smeared=has_sm))
                    if n_cas > 0:
                        exc = dict(ab.get("extra", {})) if isinstance(ab.get("extra"), dict) else {}
                        exc["chips"] = float(exc.get("chips", 0.0) or 0.0) + float(exc.get("chip_mod", 3.0) or 3.0) * float(n_cas)
                        ab["extra"] = exc
                elif jk == "j_yorick":
                    exy = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    y_per = max(1, int(exy.get("discards", 23) or 23))
                    y_step = float(exy.get("xmult", 1.0) or 1.0)
                    y_rem = int(ab.get("yorick_discards", y_per) or y_per) - n_disc
                    while y_rem <= 0:
                        ab["x_mult"] = round(float(ab.get("x_mult", 1.0) or 1.0) + y_step, 4)
                        y_rem += y_per
                    ab["yorick_discards"] = y_rem
            synced.append(jc)
        updated.append(tuple(synced))
    return updated


def filter_acorn_assignments_after_play(
    state_before: GameState,
    card_indices: Sequence[int],
    joker_order: Optional[Sequence[int]],
    state_after: GameState,
    assignments: Sequence[Tuple[JokerCard, ...]],
) -> List[Tuple[JokerCard, ...]]:
    """Narrow surviving face-down joker assignments using observed `chips` delta and sync mutable abilities."""
    cur_assns = permute_acorn_assignments(assignments, joker_order)
    if not cur_assns or not card_indices or not state_before.hand:
        return cur_assns
    if any(not (1 <= idx <= len(state_before.hand)) for idx in card_indices):
        return cur_assns
    idx_set = set(card_indices)
    played = [state_before.hand[idx - 1] for idx in card_indices]
    held = [c for pos, c in enumerate(state_before.hand, start=1) if pos not in idx_set]

    valid_joker_order = (
        bool(joker_order)
        and len(joker_order) == len(state_before.jokers)
        and sorted(joker_order) == list(range(1, len(state_before.jokers) + 1))
    )
    live_ordered = (
        [state_before.jokers[idx - 1] for idx in joker_order]
        if valid_joker_order
        else list(state_before.jokers)
    )
    results: List[ScoreResult] = []
    for assn in cur_assns:
        synced: List[JokerCard] = []
        for pos, kj in enumerate(assn):
            jc = copy.copy(kj)
            jc.hidden = False
            if pos < len(live_ordered):
                jc.debuff = bool(live_ordered[pos].debuff)
            synced.append(jc)
        res = score_hand(state_before, played, held, synced)
        results.append(res)

    pairs = list(zip(cur_assns, results))
    actual_delta = float(state_after.chips) - float(state_before.chips)
    if (
        len(cur_assns) > 1
        and actual_delta > 0.0
        and not any(c.hidden for c in played)
        and not any(c.hidden for c in held)
    ):
        # Exact interval containment works even when Glass/Lucky/Bloodstone/Misprint introduce variance!
        kept = [
            (assn, res) for assn, res in pairs
            if (float(res.min_score) - 2.0) <= actual_delta <= (float(res.max_score) + 2.0)
        ]
        if kept:
            pairs = kept
        else:
            # Fallback when dynamic joker state drifted slightly: keep closest predictions if cleanly separated.
            scored_err = [
                (abs(float(res.expected_score) - actual_delta) / max(1.0, actual_delta), assn, res)
                for assn, res in pairs
            ]
            min_err = min(e for e, _, _ in scored_err)
            if min_err <= 0.14:
                close = [(assn, res) for e, assn, res in scored_err if e <= max(min_err * 1.45, min_err + 0.04)]
                if 0 < len(close) < len(pairs):
                    pairs = close

    return [
        _sync_acorn_assignment_after_play(state_before, state_after, played, assn, res)
        for assn, res in pairs
    ]
