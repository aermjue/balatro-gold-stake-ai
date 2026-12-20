"""Exact-Chance Policy-Guided Multi-Step KL-Regularized Tree Search for Balatro V3."""
from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from balatro_ai.engine.cards import GameState, ShopItem
from balatro_ai.sim.catalog import BOOSTERS
from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat, next_blind_info, remaining_horizon
from balatro_ai.solver_v2.in_round import choose_luchador_sell, choose_verdant_leaf_sell, decide_in_round_consumable
from balatro_ai.solver_v2.search import (
    _V_PACK_SPEC,
    _V_POOL_MOD,
    _V_RR_MOD,
    _ShopCand,
    _add_br,
    _add_to,
    _br_val,
    _eff_p,
    _eps,
    _eval_deferred_tag,
    _eval_j_fight_batch,
    _eval_j_full_batch,
    _eval_mega_2nd,
    _eval_win_shop,
    _exit_brs,
    _expand_shop_items,
    _ha_val,
    _has_active_perkeo,
    _m_fast,
    _n_eff_for_base,
    _retcon_k_val,
    _rr_bellman,
    _rr_p,
    _sample_pack_rows,
    _sample_refresh_rows,
    _score_synth,
    _screen_swap_bases,
    _sf_batch,
    _shelf_actions,
    _shop_sid,
    _spawn_n,
    _terminal_j_fight,
    _val_xfer,
)
from balatro_ai.solver_v2.semantics import PLANET_HAND_MAP, infer_primary_hand
from balatro_ai.solver_v2.transitions import (
    BlindDecision,
    ConsumableAction,
    ShopDecision,
    _FOOL_STRONG_LAST,
    _HAND_ONLY_KEYS,
    _TAG_JOKERS,
    _TAG_PACKS,
    _alt_boss_pool,
    _blind_win_payout,
    _boss_rr_feasible,
    _can_reroll_boss,
    _count_rolls,
    _disc_pct,
    _idx1,
    _orbital_skip_states,
    _pop_consumable,
    _remove_shop_item,
    _sold_bases,
    _state_sig,
    _step_rr,
    _tag_boss_states,
    apply_blind_win_transition,
    apply_boss_reroll,
    apply_buy_joker,
    apply_buy_voucher,
    apply_hold_consumable,
    apply_pack_card,
    apply_pack_skip,
    apply_perkeo_shop_exit,
    apply_sell_joker,
    apply_skip_blind,
    blind_win_blue_seal_branch,
    expand_consumable_eval_branches,
    expand_hand_preview_branches,
    is_legal_payment,
    sample_shop_refreshes,
)
from balatro_ai.solver_v2.value_model import BalatroValueNet, BootstrapValueV0
from balatro_ai.solver_v3.action_space import (
    ACT_INTS,
    ACT_NUMS,
    ACT_TYPE_MAP,
    A_MAX,
    DEC_CTX_DIM,
    ActionSlot,
    encode_decision_and_actions,
    enumerate_macro_actions,
    find_exit_slot_idx,
)
from balatro_ai.solver_v3.policy_value_net import BalatroPolicyValueNet

_SHOP_CONS_MERGED = True
_MASK_NEG: float = -1e4
_AT_NEXT_ROUND = ACT_TYPE_MAP["next_round"]
_AT_REROLL = ACT_TYPE_MAP["reroll"]
_AT_BUY_JOKER = ACT_TYPE_MAP["buy_joker"]
_AT_SWAP_JOKER = ACT_TYPE_MAP["swap_joker"]
_AT_BUY_VOUCHER = ACT_TYPE_MAP["buy_voucher"]
_AT_BUY_BOOSTER = ACT_TYPE_MAP["buy_booster"]
_AT_BUY_USE_CONS = ACT_TYPE_MAP["buy_and_use_cons"]
_AT_HOLD_CONS = ACT_TYPE_MAP["hold_cons"]
_AT_BUY_PCARD = ACT_TYPE_MAP["buy_playing_card"]
_AT_USE_HELD_CONS = ACT_TYPE_MAP["use_held_cons"]
_AT_SELL_HELD_CONS = ACT_TYPE_MAP["sell_held_cons"]
_AT_SELL_JOKER = ACT_TYPE_MAP["sell_joker"]
_AT_PACK_SELECT = ACT_TYPE_MAP["pack_select"]
_AT_PACK_SKIP = ACT_TYPE_MAP["pack_skip"]
_AT_SELECT_BLIND = ACT_TYPE_MAP["select_blind"]
_AT_SKIP_BLIND = ACT_TYPE_MAP["skip_blind"]
_AT_REROLL_BOSS = ACT_TYPE_MAP["reroll_boss"]
_SHELF_NON_PERSISTENT = frozenset({
    _AT_BUY_JOKER, _AT_SWAP_JOKER, _AT_BUY_USE_CONS, _AT_HOLD_CONS, _AT_BUY_PCARD,
})
_RR_VOUCH_MOD = _V_RR_MOD | frozenset({
    "v_tarot_merchant", "v_tarot_tycoon", "v_planet_merchant", "v_planet_tycoon",
    "v_magic_trick", "v_illusion",
})


@dataclass
class MCTSSearchResult:
    decision: Any
    phase: str
    slots: List[ActionSlot]
    chosen_slot_idx: int
    pi_mcts: np.ndarray
    log_pi_old: np.ndarray
    v_mcts: float
    q_values: np.ndarray
    visits: np.ndarray
    dec_ctx: np.ndarray
    act_ints: np.ndarray
    act_nums: np.ndarray


@dataclass
class V3SolverContext:
    # V2SolverContext-compatible attributes (duck-typed by solver_v2.in_round & dagger eval)
    model: Union[BootstrapValueV0, BalatroValueNet, BalatroPolicyValueNet] = field(default_factory=BootstrapValueV0)
    n_sim_samples: int = 16
    booster_draws: int = 16
    reroll_draws: int = 20
    temperature: float = 0.0
    explore_margin: float = 0.08
    rng: Optional[Any] = None
    combat_cache: Dict[Any, CombatStats] = field(default_factory=dict)
    early_perturb_prob: float = 0.0
    _shop_id: Tuple[int, int] = (-1, -1)
    _shop_bought_cons: Dict[str, int] = field(default_factory=dict)
    _shop_rem_boosters: Tuple[ShopItem, ...] = ()
    _shop_rem_jokers: Tuple[ShopItem, ...] = ()
    _shop_rem_vouchers: Tuple[ShopItem, ...] = ()
    # V3 KL-regularized tree search & telemetry parameters
    pol_weight: float = 0.015
    q_temp: float = 0.015
    num_simulations: int = 48
    m_root: int = 8
    max_depth: int = 5
    chance_draws: int = 12
    eval_mode: bool = True
    c_visit: float = 30.0
    c_scale: float = 0.15
    shrink_lambda: float = 0.25
    use_fast_chance_leaves: bool = True
    on_root_result: Optional[Callable[[MCTSSearchResult, GameState], None]] = None
    last_result: Optional[MCTSSearchResult] = None
    # Shop-scoped caches (cleared whenever _shop_sid(state) changes)
    _eval_cache: Dict[Any, Tuple[float, float, CombatStats]] = field(default_factory=dict)
    _vfast_cache: Dict[Any, float] = field(default_factory=dict)
    _exp_cache: Dict[Any, Any] = field(default_factory=dict)
    _crn_cache: Dict[Any, Any] = field(default_factory=dict)
    _node_table: Dict[Any, Any] = field(default_factory=dict)
    _rr_counter: int = 0
    _dc_sig: Dict[Any, Any] = field(default_factory=dict)


def _ensure_ctx(ctx: Optional[V3SolverContext]) -> V3SolverContext:
    return ctx if ctx is not None else V3SolverContext()


def _reset_shop_ctx(ctx: V3SolverContext) -> None:
    ctx._shop_id = (-1, -1)
    ctx._shop_rem_boosters = ()
    ctx._shop_rem_jokers = ()
    ctx._shop_rem_vouchers = ()
    ctx._shop_bought_cons.clear()
    ctx._eval_cache.clear()
    ctx._vfast_cache.clear()
    ctx._exp_cache.clear()
    ctx._crn_cache.clear()
    ctx._node_table.clear()
    ctx._dc_sig.clear()
    ctx._rr_counter = 0


def _sync_shop_ctx(state: GameState, ctx: V3SolverContext) -> Dict[str, int]:
    sid = _shop_sid(state)
    if ctx._shop_id != sid:
        _reset_shop_ctx(ctx)
        ctx._shop_id = sid
    out = dict(ctx._shop_bought_cons)
    if isinstance(state.raw, dict) and isinstance(rc := state.raw.get("_shop_bought_cons"), dict):
        for k, v in rc.items():
            out[str(k)] = max(out.get(str(k), 0), int(v))
    return out


def _is_ha_slot(sl: ActionSlot) -> bool:
    meta = sl.meta
    if "item" in meta and getattr(meta["item"], "key", "") in ("c_ankh", "c_hex"):
        return True
    if "cons" in meta and getattr(meta["cons"], "key", "") in ("c_ankh", "c_hex"):
        return True
    if "pack_card" in meta and str(meta["pack_card"].get("key") or "") in ("c_ankh", "c_hex"):
        return True
    return False


def _masked_softmax(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    pi = np.zeros(A_MAX, dtype=np.float32)
    idx = np.flatnonzero(legal_mask)
    if idx.size == 0:
        return pi
    vals = logits[idx].astype(np.float64)
    vals = vals - np.max(vals)
    ex = np.exp(vals)
    s = float(np.sum(ex))
    if s <= 0.0 or not math.isfinite(s):
        pi[idx] = np.float32(1.0 / idx.size)
    else:
        pi[idx] = (ex / s).astype(np.float32)
    return pi


def _masked_log_softmax(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    out = np.full(A_MAX, _MASK_NEG, dtype=np.float32)
    idx = np.flatnonzero(legal_mask)
    if idx.size == 0:
        return out
    vals = logits[idx].astype(np.float64)
    m = float(np.max(vals))
    shifted = vals - m
    lse = math.log(float(np.sum(np.exp(shifted))))
    out[idx] = (shifted - lse).astype(np.float32)
    return out


def _sample_gumbel(n: int, ctx: V3SolverContext) -> np.ndarray:
    if ctx.eval_mode:
        return np.zeros(n, dtype=np.float32)
    rng = ctx.rng
    if rng is None:
        u = np.random.default_rng().uniform(1e-7, 1.0 - 1e-7, size=n)
    elif isinstance(rng, np.random.Generator):
        u = rng.uniform(1e-7, 1.0 - 1e-7, size=n)
    else:
        u = np.array([max(1e-7, min(1.0 - 1e-7, float(rng.random()))) for _ in range(n)], dtype=np.float64)
    return (-np.log(-np.log(u))).astype(np.float32)


def _get_root_policy_logits(
    state: GameState,
    slots: Sequence[ActionSlot],
    dec_ctx: np.ndarray,
    act_ints: np.ndarray,
    act_nums: np.ndarray,
    combat: Optional[CombatStats],
    ctx: V3SolverContext,
) -> np.ndarray:
    """Run ONE Mode-2 `score_policy_and_value` call at root (or uniform 0.0 prior on non-policy models)."""
    vec = np.full(A_MAX, _MASK_NEG, dtype=np.float32)
    if hasattr(ctx.model, "score_policy_and_value"):
        pass_c = [combat] if combat is not None else None
        out = ctx.model.score_policy_and_value(
            [state],
            dec_ctx[None, :],
            act_ints[None, :, :],
            act_nums[None, :, :],
            combats=pass_c,
        )
        row = np.asarray(out[0][0], dtype=np.float32)
        for i, sl in enumerate(slots[:A_MAX]):
            if sl.legal:
                v = float(row[i])
                vec[i] = v if math.isfinite(v) else 0.0
        return vec
    for i, sl in enumerate(slots[:A_MAX]):
        if sl.legal:
            vec[i] = 0.0
    return vec


def _emit_result(res: MCTSSearchResult, state: GameState, ctx: V3SolverContext) -> MCTSSearchResult:
    ctx.last_result = res
    if ctx.on_root_result is not None:
        ctx.on_root_result(res, state)
    return res


def _fuse_q_and_policy(
    state: GameState,
    phase: str,
    slots: List[ActionSlot],
    q_tree: np.ndarray,
    logits: np.ndarray,
    dec_ctx: np.ndarray,
    act_ints: np.ndarray,
    act_nums: np.ndarray,
    exit_idx: int,
    eps_exit: float,
    suppressed: Set[int],
    ctx: V3SolverContext,
    tie_break: Optional[Dict[int, Tuple[Any, ...]]] = None,
) -> MCTSSearchResult:
    """Combine exact `Q_tree` with `log_pi_old` via KL-regularized score & Boltzmann target `pi_mcts`."""
    legal_mask = np.array([i < len(slots) and slots[i].legal for i in range(A_MAX)], dtype=bool)
    log_pi_old = _masked_log_softmax(logits, legal_mask)
    legal_idxs = [int(i) for i in np.flatnonzero(legal_mask)]

    q_out = np.zeros(A_MAX, dtype=np.float32)
    q_pi = np.full(A_MAX, -1e4, dtype=np.float32)
    j_exit = float(q_tree[exit_idx]) if (0 <= exit_idx < A_MAX and legal_mask[exit_idx]) else 0.0
    for a in legal_idxs:
        qa = float(q_tree[a])
        if not math.isfinite(qa):
            qa = 0.0
        q_out[a] = np.float32(max(0.0, qa))
        q_pi[a] = np.float32(min(qa, j_exit - 0.05) if a in suppressed else qa)

    pw = max(0.0, float(ctx.pol_weight))
    qt = max(1e-4, float(ctx.q_temp))

    elig_all = [a for a in legal_idxs if a not in suppressed]
    pi_idxs = elig_all if elig_all else legal_idxs
    pi_mask = np.zeros(A_MAX, dtype=bool)
    for a in pi_idxs:
        pi_mask[a] = True

    comb_logits = np.full(A_MAX, _MASK_NEG, dtype=np.float32)
    for a in pi_idxs:
        comb_logits[a] = np.float32((float(q_pi[a]) + pw * float(log_pi_old[a])) / qt)
    pi_mcts = _masked_softmax(comb_logits, pi_mask)

    if ctx.eval_mode:
        elig_non_exit = [a for a in legal_idxs if a != exit_idx and a not in suppressed]
        s_exit = float(q_out[exit_idx]) + pw * float(log_pi_old[exit_idx]) if (0 <= exit_idx < A_MAX and legal_mask[exit_idx]) else -1e9
        if elig_non_exit:
            scores_ne = {a: float(q_out[a]) + pw * float(log_pi_old[a]) for a in elig_non_exit}
            s_max = max(scores_ne.values())
            tied = [a for a in elig_non_exit if abs(scores_ne[a] - s_max) <= 1e-7]
            best_a = max(
                tied,
                key=lambda a: (
                    tie_break.get(a, (float(q_out[a]), 0, -a))
                    if tie_break is not None
                    else (float(q_out[a]), 0, -a)
                ),
            )
            s_best = scores_ne[best_a]
            chosen_idx = best_a if s_best > s_exit + eps_exit else exit_idx
        else:
            chosen_idx = exit_idx if (0 <= exit_idx < len(slots) and slots[exit_idx].legal) else legal_idxs[0]
    else:
        log_pi_mcts = _masked_log_softmax(comb_logits, pi_mask)
        g_full = _sample_gumbel(A_MAX, ctx)
        chosen_idx = max(
            pi_idxs,
            key=lambda a: (float(g_full[a] + log_pi_mcts[a]), float(q_out[a]), -a),
        )

    visits = np.zeros(A_MAX, dtype=np.int32)
    for a in legal_idxs:
        visits[a] = 1
    if 0 <= chosen_idx < A_MAX:
        visits[chosen_idx] += 1

    v_mcts = float(max((float(q_out[a]) for a in legal_idxs if a not in suppressed), default=j_exit))
    res = MCTSSearchResult(
        decision=slots[chosen_idx].decision,
        phase=phase,
        slots=slots,
        chosen_slot_idx=int(chosen_idx),
        pi_mcts=pi_mcts,
        log_pi_old=log_pi_old,
        v_mcts=v_mcts,
        q_values=q_out,
        visits=visits,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
    )
    return _emit_result(res, state, ctx)


def _rr_bellman_shifted(
    vp: Sequence[float],
    avail_rr: Sequence[int],
    rr_gains: Sequence[Tuple[float, Sequence[Tuple[float, int]]]],
    cost_spend: int,
    cost_pen: float,
    k_use: int,
) -> float:
    """Zero-extra-NN post-booster reroll continuation Bellman value after paying `cost_spend`."""
    ku = min(max(1, int(k_use)), len(vp))
    v_bell = max(0.0, float(vp[ku - 1]) - float(cost_pen))
    for k in range(ku - 1, -1, -1):
        vk = max(0.0, float(vp[k]) - float(cost_pen))
        ak = int(avail_rr[k]) - int(cost_spend)
        v_bell = sum(
            w * max(min(1.0, vk + max((g for g, nc in rg if nc <= ak), default=0.0)), v_bell)
            for w, rg in rr_gains
        )
    return v_bell


def _eval_boosters_and_reroll_v3(
    state: GameState,
    ctx: V3SolverContext,
    dev_rounds: int,
    j_stay: float,
    j_fight_stay: float,
    dc_sig: Dict[Any, Any],
    allow_reroll: bool = True,
    p_next_stay: float = 1.0,
    p_boss_stay: float = 1.0,
    hs_stay: float = 0.0,
    shelf_roots: Sequence[Tuple[Any, ...]] = (),
) -> Tuple[Dict[int, float], Optional[float]]:
    """Exact all-draws batched boosters + multi-roll `_rr_bellman` + calibrated multi-roll BSYM."""
    slot, _, cur_boss, _, _ = next_blind_info(state)
    ante = int(state.ante)
    stay_can_rr = _boss_rr_feasible(state, slot, hs_stay)
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    st_sig = _state_sig(state, dc_sig)

    rr_boss_active = stay_can_rr and (j_stay > min(j_fight_stay + 0.02, max(j_fight_stay + 1e-4, j_fight_stay * 1.25)))
    p_alt_rr, worst_alt = dc_sig.get("_rr", {}).get(st_sig, (1.0, ""))
    next_emerg = (not rr_boss_active) and ((dev_rounds == 0 and p_next_stay < 0.98) or (dev_rounds > 0 and p_next_stay < 0.85))
    boss_emerg = (not rr_boss_active) and (ante >= 8 and p_boss_stay < 0.85)
    emerg = next_emerg or boss_emerg
    clean_a8_rr = dev_rounds <= 0 and rr_boss_active
    fast_caps = fast and dev_rounds > 0
    hi_ns = dev_rounds <= 0 and p_next_stay < 0.90

    b_draws = min(5 if emerg else 6, int(ctx.booster_draws)) if fast_caps else int(ctx.booster_draws)
    r_draws = (
        (24 if int(state.money) >= 20 else 20)
        if (emerg and slot == "Boss" and p_next_stay < 0.75 and int(ctx.reroll_draws) >= 16 and not fast_caps)
        else (min(10 if emerg else 16, int(ctx.reroll_draws)) if fast_caps else int(ctx.reroll_draws))
    )

    synth: List[GameState] = [state]
    sig_to_idx: Dict[Tuple[Any, ...], int] = {st_sig: 0}
    b_plans: List[Tuple[ShopItem, int, bool, int, List[Tuple[Any, ...]]]] = []
    crn_b: Dict[str, Any] = {}
    is_a8_boss = ante >= 8 and slot == "Boss"
    v0_set = set(state.vouchers)
    d0_pct = _disc_pct(state)

    def _plan_pack(
        st_x: GameState, b: ShopItem, nd: int, scr: bool, sc_sb: bool, dov: Any = None
    ) -> Tuple[bool, int, List[Tuple[Any, ...]], Any]:
        sp = copy.copy(st_x)
        sp.money = int(st_x.money) - int(b.cost)
        sp.shop_boosters = _remove_shop_item(st_x.shop_boosters, b)
        ch = sp.pack_choices_left = max(1, int(BOOSTERS.get(b.key, {}).get("choose") or b.choose or 1))
        rows_x, dr_x = _sample_pack_rows(sp, b, nd, synth, sig_to_idx, ctx, dc_sig, dev_rounds, sc_sb, emerg, draws_ovr=dov)
        return scr and (not _boss_rr_feasible(sp, slot, hs_stay)), ch, rows_x, dr_x

    def _plan_rr(
        st_x: GameState, jx: float, jfx: float, pnx: float, pbx: float, hsx: float, scr: bool, sc_sb: bool, dov: Any = None
    ) -> Tuple[Optional[Tuple[bool, List[int], List[Any], bool]], Any]:
        rc = 0 if int(st_x.free_rerolls) > 0 else int(st_x.reroll_cost)
        hf = st_x.has_joker("j_flash")
        if not is_legal_payment(st_x, rc):
            return None, None
        sr = _step_rr(st_x, hf)
        if not (rc == 0 or is_legal_payment(sr, 1) or st_x.has_joker("j_astronomer") or hf):
            return None, None
        ra = scr and (jx > min(jfx + 0.02, max(jfx + 1e-4, jfx * 1.25)))
        ne = (not ra) and ((dev_rounds == 0 and pnx < 0.98) or (dev_rounds > 0 and pnx < 0.85))
        be = (not ra) and (ante >= 8 and pbx < 0.85)
        rm, res_x, mk = _rr_p(st_x, dev_rounds, ne, be, ra, slot, hsx)
        pidx = [_add_to(synth, sig_to_idx, sr, dc_sig)]
        sc_r = sr
        k_rolls = _count_rolls(rm, int(st_x.free_rerolls), int(st_x.reroll_cost), res_x, mk) if (
            ne or be or is_a8_boss or (dev_rounds > 0 and jx < 0.85 and rc > 0)
        ) else 0
        for _ in range(max(0, k_rolls - 1)):
            sc_r = _step_rr(sc_r, hf)
            pidx.append(_add_to(synth, sig_to_idx, sc_r, dc_sig))
        r_rows, dr_r = _sample_refresh_rows(
            sr, r_draws, synth, sig_to_idx, ((1.0, pidx[0]),), ctx, dc_sig, dev_rounds, sc_sb, emerg, draws_ovr=dov
        )
        return (scr and (not _boss_rr_feasible(sr, slot, hsx)), pidx, r_rows, (not hf) and (not st_x.has_joker("j_vagabond"))), dr_r

    for pos, b in enumerate(state.shop_boosters, start=1):
        if not is_legal_payment(state, b.cost):
            continue
        lrr, ch, rows_b, draws_b = _plan_pack(state, b, b_draws, stay_can_rr, True)
        crn_b[b.key] = draws_b
        b_plans.append((b, _idx1(b, pos), lrr, ch, rows_b))

    rr_plan, rr_draws0 = (
        _plan_rr(state, j_stay, j_fight_stay, p_next_stay, p_boss_stay, hs_stay, stay_can_rr, True)
        if allow_reroll
        else (None, None)
    )

    r_plans: List[Tuple[Any, ...]] = []
    for cand, s1, j1_v, jf1, pn1, pb1, hs1, ar1, blist1, ov1, base_anc in shelf_roots:
        s1_idx = 0 if base_anc else _add_to(synth, sig_to_idx, s1, dc_sig)
        scr1 = _boss_rr_feasible(s1, slot, hs1)
        dv1 = set(s1.vouchers) - v0_set
        rb_plans: List[Tuple[bool, int, List[Tuple[Any, ...]]]] = []
        for b1 in blist1:
            if not is_legal_payment(s1, b1.cost):
                continue
            reuse_d = crn_b.get(b1.key) if (b1.key in crn_b and not (dv1 & _V_POOL_MOD)) else None
            if fast_caps and reuse_d and len(reuse_d) > 4:
                sub_d = reuse_d[:4]
                sw_d = sum(w for w, _ in sub_d)
                reuse_d = [(w / sw_d, cs) for w, cs in sub_d]
            lrr1, ch1, rows1, _ = _plan_pack(s1, b1, b_draws, scr1, True, reuse_d)
            rb_plans.append((lrr1, ch1, rows1))
        reuse_rr = (
            rr_draws0
            if (rr_draws0 is not None and not (dv1 & _RR_VOUCH_MOD) and _disc_pct(s1) == d0_pct)
            else None
        )
        rr1_plan = _plan_rr(s1, j1_v, jf1, pn1, pb1, hs1, scr1, True, reuse_rr)[0] if ar1 else None
        ov_rows = None
        if ov1 and is_legal_payment(s1, 1):
            ov_d = [(w, items[:1]) for w, items in sample_shop_refreshes(s1, n_draws=min(12, r_draws)) if items]
            if ov_d:
                ov_rows = _sample_refresh_rows(s1, len(ov_d), synth, sig_to_idx, ((1.0, s1_idx),), ctx, dc_sig, dev_rounds, True, emerg, draws_ovr=ov_d)[0]
        if rb_plans or rr1_plan is not None or ov_rows is not None:
            r_plans.append((cand, s1_idx, j1_v, jf1, rb_plans, rr1_plan, ov_rows, base_anc))

    if (not b_plans and rr_plan is None and not r_plans) or len(synth) <= 1:
        return {}, None

    ns_t = 12 if fast else (32 if hi_ns else 24)
    if clean_a8_rr and not worst_alt:
        worst_alt = min(
            _alt_boss_pool(state, cur_boss, cap=None),
            key=lambda b: (
                (
                    (c := evaluate_combat(sr, n_samples=ns_t, cache=ctx.combat_cache, need_clean=False, sig_cache=dc_sig)).p_next,
                    c.q25_next,
                )
                if (sr := apply_boss_reroll(state, b)) is not None
                else (2.0, 0.0)
            ),
        )
        dc_sig.setdefault("_rr", {})[st_sig] = (p_alt_rr, worst_alt)
    rr_ref = (
        (j_stay, _terminal_j_fight(evaluate_combat(sr0, n_samples=ns_t, cache=ctx.combat_cache, need_clean=False, sig_cache=dc_sig)), worst_alt)
        if (clean_a8_rr and worst_alt and (sr0 := apply_boss_reroll(state, worst_alt)) is not None)
        else None
    )

    scores = _score_synth(synth, ctx, dev_rounds, fast, dc_sig, emerg, rr_ref, hi_ns)
    base_s = scores[0]
    r_m_list = [(ri, rbi, ch1, rows1) for ri, rp in enumerate(r_plans) for rbi, (_, ch1, rows1) in enumerate(rp[4]) if ch1 >= 2]
    r_m_keys = {(ri, rbi): len(b_plans) + k for k, (ri, rbi, _, _) in enumerate(r_m_list)}
    mega_in = [(bi, ch, rows) for bi, (_, _, _, ch, rows) in enumerate(b_plans) if ch >= 2] + [
        (len(b_plans) + k, ch1, rows1) for k, (_, _, ch1, rows1) in enumerate(r_m_list)
    ]
    mega_best = _eval_mega_2nd(mega_in, synth, scores, ctx, dev_rounds, fast, fast_caps, True, dc_sig, emerg, rr_ref, hi_ns, len(b_plans)) if mega_in else {}

    def _xf(anc: float, b_s: float, v: float) -> float:
        return max(0.0, min(1.0, v)) if rr_ref is not None else _val_xfer(anc, b_s, v)

    j_rr_out: Optional[float] = None
    rr_sym_data: Optional[Tuple[List[float], List[int], List[Tuple[float, List[Tuple[float, int]]]], float, bool]] = None
    if rr_plan is not None:
        lrr_r, pidx_r, r_rows_r, mono_r = rr_plan
        v_rr_raw = float(_rr_bellman(synth, pidx_r, r_rows_r, scores, int(state.bankrupt_at), mono_r))
        j_rr_out = _xf(j_fight_stay if lrr_r else j_stay, base_s, v_rr_raw)
        # Calibrated BSYM activates ONLY in the true multi-roll regime (len(pidx_r) >= 2).
        if len(pidx_r) >= 2:
            vp_r = [float(scores[pi]) for pi in pidx_r]
            if mono_r:
                for k in range(1, len(vp_r)):
                    vp_r[k] = min(vp_r[k], vp_r[k - 1])
            avail_r = [int(synth[pi].money) - int(state.bankrupt_at) for pi in pidx_r]
            gains_r = [(w, [(max(0.0, _br_val(br, scores) - vp_r[0]), nc) for br, nc in brs]) for w, brs in r_rows_r]
            rr_sym_data = (vp_r, avail_r, gains_r, v_rr_raw, bool(lrr_r))

    booster_vals: Dict[int, float] = {}
    has_flash_b = state.has_joker("j_flash")
    for bi, (b, b_idx, lrr_b, _, rows_b) in enumerate(b_plans):
        draw_evs = [
            (w, max(mega_best.get((bi, oi), -1.0), max(_br_val(br, scores) for br, _ in picks)))
            for oi, (w, _, _, picks) in enumerate(rows_b)
        ]
        v_pack_1step = sum(w * ev_i for w, ev_i in draw_evs)
        v_exp_b = v_pack_1step

        if (
            rr_sym_data is not None
            and (not lrr_b)
            and (not (stay_can_rr and rr_sym_data[4] and int(b.cost) >= 0))
            and rows_b
        ):
            s_post_b = copy.copy(state)
            s_post_b.money = int(state.money) - int(b.cost)
            rm_b, res_b, mk_b = _rr_p(s_post_b, dev_rounds, next_emerg, boss_emerg, rr_boss_active, slot, hs_stay)
            k_b = _count_rolls(rm_b, int(state.free_rerolls), int(state.reroll_cost), res_b, mk_b)
            if k_b >= 1 and stay_can_rr:
                sc_chk = s_post_b
                k_safe = 0
                for _ in range(k_b):
                    sc_chk = _step_rr(sc_chk, has_flash_b)
                    if not _boss_rr_feasible(sc_chk, slot, hs_stay):
                        break
                    k_safe += 1
                k_b = k_safe
            if k_b >= 1:
                v_skip_b = _br_val(rows_b[0][2], scores)
                cost_pen = max(0.0, float(base_s) - float(v_skip_b))
                vp_r, avail_r, gains_r, v_rr_raw, _ = rr_sym_data
                avail0 = max(1, int(avail_r[0]))
                budget_pen = max(0.0, v_rr_raw - min(float(vp_r[0]), float(base_s))) * (max(0, int(b.cost)) / float(avail0))
                v_rr_b_shifted = _rr_bellman_shifted(vp_r, avail_r, gains_r, int(b.cost), cost_pen, k_b)
                v_rr_b = min(v_rr_b_shifted, v_rr_raw - max(cost_pen, budget_pen))
                v_exp_b_sym = sum(w * max(v_rr_b, ev_i) for w, ev_i in draw_evs)
                if v_pack_1step <= float(base_s):
                    v_exp_b_sym = min(v_exp_b_sym, v_rr_raw - max(1e-4, budget_pen))
                v_exp_b = max(v_pack_1step, v_exp_b_sym)

        booster_vals[b_idx] = _xf(j_fight_stay if lrr_b else j_stay, base_s, v_exp_b)

    for ri, (cand, s1_idx, j1_v, jf1, rb_plans, rr1_plan, ov_rows, base_anc) in enumerate(r_plans):
        b1_s, anc_ok, anc_bad = (base_s, j_stay, j_fight_stay) if base_anc else (scores[s1_idx], j1_v, jf1)
        for rbi, (lrr1, _, rows1) in enumerate(rb_plans):
            mbi = r_m_keys.get((ri, rbi), -1)
            v_rb = sum(
                w * (mega_best.get((mbi, oi), max(_br_val(br, scores) for br, _ in picks)) if mbi >= 0 else max(_br_val(br, scores) for br, _ in picks))
                for oi, (w, _, _, picks) in enumerate(rows1)
            )
            cand.j_val = max(cand.j_val, _xf(anc_bad if lrr1 else anc_ok, b1_s, v_rb))
        if rr1_plan is not None:
            cand.j_val = max(
                cand.j_val,
                _xf(anc_bad if rr1_plan[0] else anc_ok, b1_s, _rr_bellman(synth, rr1_plan[1], rr1_plan[2], scores, int(synth[rr1_plan[1][0]].bankrupt_at), rr1_plan[3])),
            )
        if ov_rows is not None:
            cand.j_val = max(cand.j_val, _xf(anc_ok, b1_s, sum(w * max(_br_val(br, scores) for br, _ in row) for w, row in ov_rows)))

    return booster_vals, j_rr_out


def _solve_shop_impl(
    state: GameState,
    ctx: V3SolverContext,
    shop_actions_taken: int,
    bought_keys: Set[str],
    prot: Dict[str, int],
) -> MCTSSearchResult:
    """Exact 1-step J_full + policy-guided multi-step det lookahead + all-draws batched chance + KL policy fusion."""
    slot0, _, _, _, _ = next_blind_info(state)
    dev_rounds = remaining_horizon(state)[0]
    n_eff = _n_eff_for_base(state, ctx)
    has_cf = state.has_joker("j_campfire")
    rr_c = 0 if int(state.free_rerolls) > 0 else int(state.reroll_cost)
    has_flash = state.has_joker("j_flash")
    has_pk = _has_active_perkeo(state)
    has_r_invis = any(
        not j.debuff and j.key == "j_invisible"
        and int((j.ability or {}).get("invis_rounds", 0) or 0) >= int((j.ability or {}).get("extra", 2) or 2)
        for j in state.jokers
    )
    check_pk = has_pk or any(it.key == "j_perkeo" for it in state.shop_jokers)
    rr_need = rr_c if (rr_c == 0 or state.has_joker("j_astronomer") or has_flash) else rr_c + 1
    can_rr_base = is_legal_payment(state, rr_c) and is_legal_payment(state, rr_need)
    unaff_costs = [it.cost for it in (*state.shop_jokers, *state.shop_vouchers, *state.shop_boosters) if not is_legal_payment(state, it.cost)]
    if not can_rr_base:
        unaff_costs.append(rr_need)
    min_u = min(unaff_costs) if unaff_costs else None

    slots = enumerate_macro_actions(state, phase="SHOP", bought_keys=bought_keys, prot_cons=prot, allow_sells=True)
    exit_idx = find_exit_slot_idx(slots)
    dc_sig: Dict[Any, Any] = {}
    s0_sig = _state_sig(state, dc_sig)
    flat1: List[GameState] = [state]
    s1_map: Dict[Tuple[Any, ...], int] = {s0_sig: 0}
    p0_br = _add_br(flat1, s1_map, apply_perkeo_shop_exit(state), dc_sig) if (has_pk and state.consumables) else ((1.0, 0),)

    n_c0 = len(state.consumables)
    lp = state.last_tarot_planet
    ph = infer_primary_hand(state)[0]
    weak_lp = (not lp) or (lp == "c_fool") or (lp not in _FOOL_STRONG_LAST and PLANET_HAND_MAP.get(lp) != ph)
    has_tp_src = (
        any(it.set in ("Tarot", "Planet") and it.key != "c_fool" and is_legal_payment(state, it.cost) for it in state.shop_jokers)
        or any(("arcana" in k or "celestial" in k) and is_legal_payment(state, b.cost) for b in state.shop_boosters for k in (f"{b.key} {b.name}".lower(),))
    )
    has_obs_shop = (not state.has_voucher("v_observatory")) and any(
        v.key == "v_observatory" and is_legal_payment(state, v.cost) for v in state.shop_vouchers
    )
    can_rr_b0 = _boss_rr_feasible(state, slot0, 1.5)
    item_by_idx = {_idx1(it, pos): it for pos, it in enumerate(state.shop_jokers, 1)}

    suppressed: Set[int] = set()
    # Record 1-step deterministic / consumable-branch specs keyed by slot_idx
    # Entry: (slot_idx, br_i, raw_st_or_None, is_ha, non_p, pv_br, hh_i, unl_only, is_use_cons)
    det_specs: List[Tuple[int, Tuple[Tuple[Any, ...], ...], Optional[GameState], bool, bool, Tuple[Tuple[Any, ...], ...], int, bool, bool]] = []
    booster_slots: Dict[int, int] = {}  # booster_index -> slot_idx
    reroll_slot_idx: int = -1

    for i, sl in enumerate(slots):
        if not sl.legal or i == exit_idx:
            continue
        at = sl.act_type
        if at == _AT_REROLL:
            reroll_slot_idx = i
            continue
        if at == _AT_BUY_BOOSTER:
            booster_slots[int(sl.decision.index)] = i
            continue

        raw_brs = list(sl.branches) if sl.branches else ([(1.0, sl.next_state)] if sl.next_state is not None else [])
        if not raw_brs:
            continue

        is_ha = _is_ha_slot(sl)
        non_p = at in _SHELF_NON_PERSISTENT
        pv_br: Tuple[Tuple[Any, ...], ...] = ()
        hh_i = -1
        unl_only = False
        is_use_cons = at == _AT_USE_HELD_CONS

        spawn_n = -1
        if at == _AT_BUY_USE_CONS and "item" in sl.meta:
            spawn_n = _spawn_n(state, sl.meta["item"].key)
        elif at == _AT_SWAP_JOKER and getattr(sl.decision, "buy_after_sell_use", False) and "item" in sl.meta:
            spawn_n = _spawn_n(state, sl.meta["item"].key, -1)
        elif at == _AT_USE_HELD_CONS and "cons" in sl.meta:
            c = sl.meta["cons"]
            spawn_n = _spawn_n(state, c.key)
            fool_hold = c.key == "c_fool" and int(state.ante) < 8 and (
                ((not lp or lp == "c_fool") and (n_c0 < int(state.consumable_slots) or has_tp_src)) or (weak_lp and has_tp_src)
            )
            if fool_hold or (c.set == "Planet" and PLANET_HAND_MAP.get(c.key) == ph and has_obs_shop):
                suppressed.add(i)
            if c.key == "c_hermit" and int(state.money) < 18 and dev_rounds > 0 and not state.has_joker("j_vagabond") and not has_pk and sl.next_state is not None:
                s_hh = copy.copy(sl.next_state)
                s_hh.money = int(state.money) + min(20, max(0, int(state.money) + max(4, _blind_win_payout(state, slot0, 1.5))))
                hh_i = _add_to(flat1, s1_map, s_hh, dc_sig)
        elif at == _AT_SELL_HELD_CONS and "cons" in sl.meta:
            c = sl.meta["cons"]
            ci = int(sl.meta.get("cons_idx", 0))
            unl_rr_b = (not can_rr_b0) and sl.next_state is not None and _boss_rr_feasible(sl.next_state, slot0, 1.5)
            fool_hold = c.key == "c_fool" and int(state.ante) < 8 and (
                ((not lp or lp == "c_fool") and (n_c0 < int(state.consumable_slots) or has_tp_src)) or (weak_lp and has_tp_src)
            )
            if c.key in _HAND_ONLY_KEYS and c.key not in ("c_justice", "c_chariot", "c_immolate") and not has_pk:
                pv_br = _add_br(flat1, s1_map, expand_hand_preview_branches(_pop_consumable(state, ci)[1], c.key, c.set, in_pack=False), dc_sig)
            unl_only = (fool_hold and not unl_rr_b) or (
                c.key == "c_hermit" and int(state.money) < 20 and dev_rounds > 0 and not has_cf and not unl_rr_b
            )

        br_i = _add_br(flat1, s1_map, _exit_brs(raw_brs, check_pk), dc_sig, spawn_n)
        is_prev_hold = (
            at == _AT_HOLD_CONS
            and "item" in sl.meta
            and sl.meta["item"].key in _HAND_ONLY_KEYS
            and sl.meta["item"].key not in ("c_justice", "c_chariot", "c_immolate")
            and not has_pk
        )
        if is_prev_hold:
            raw_st = apply_hold_consumable(state, item_by_idx[sl.decision.index]) if (has_cf and sl.decision.index in item_by_idx) else None
        else:
            raw_st = raw_brs[0][1] if len(raw_brs) == 1 else None
        det_specs.append((i, br_i, raw_st, is_ha, non_p, pv_br, hh_i, unl_only, is_use_cons))

    # Step 1: ONE batched _eval_j_full_batch(n_eff) for root + ALL legal 1-step deterministic actions!
    s1_full, s1_fights, s1_combats = _eval_j_full_batch(flat1, ctx, n_eff, sig_cache=dc_sig, shop_batch=True)
    s1_pe = _eff_p(flat1, s1_full, s1_combats, dc_sig)
    j_stay = float(_br_val(p0_br, s1_full))
    j_fight_stay = float(_br_val(p0_br, s1_fights))
    c0 = s1_combats[0]
    p_n0, p_b0, hs0 = float(c0.p_next), float(c0.p_boss), float(c0.hands_saved)

    # ONE Mode-2 score_policy_and_value call at root!
    dec_ctx, act_ints, act_nums = encode_decision_and_actions(
        state, slots, phase="SHOP", shop_steps=shop_actions_taken, combat=c0
    )
    logits = _get_root_policy_logits(state, slots, dec_ctx, act_ints, act_nums, c0, ctx)
    legal_mask = np.array([i < len(slots) and slots[i].legal for i in range(A_MAX)], dtype=bool)
    log_pi_old = _masked_log_softmax(logits, legal_mask)
    pw = max(0.0, float(ctx.pol_weight))

    tc_a8 = dev_rounds == 0 and p_n0 < 0.99 and not (state.has_joker("j_bull") or state.has_joker("j_bootstraps"))
    p_surv_herm = min(0.95, p_n0)
    cands1: List[Tuple[int, _ShopCand]] = []
    c1_meta: Dict[int, Tuple[float, float, float, float, float, float, float]] = {}

    for slot_idx, br_i, raw_st, is_ha, non_p, pv_br, hh_i, unl_only, is_use_cons in det_specs:
        sl = slots[slot_idx]
        j1_v = (
            _ha_val([(t[0], s1_full[t[1]], s1_pe[t[1]]) for t in br_i], s1_pe[0])
            if is_ha
            else float(_br_val(br_i, s1_full))
        )
        if tc_a8 and is_use_cons:
            j1_v += sum(
                t[0] * (1e-4 * math.log1p(max(0, int(flat1[t[1]].money) - int(state.money))) if int(flat1[t[1]].money) > int(state.money) else 0.0)
                for t in br_i
            )
        hold_pen = 0.0
        if pv_br:
            hold_pen = max(0.0, float(_br_val(pv_br, s1_full)) - j_stay)
        elif hh_i >= 0:
            hold_pen = max(0.0, p_surv_herm * float(s1_full[hh_i]) + (1.0 - p_surv_herm) * j_stay - j_stay)

        cand = _ShopCand(
            j_val=j1_v,
            decision=sl.decision,
            non_persistent=non_p,
            allow_explore=True,
            state=raw_st,
            hold_pen=hold_pen,
            unlock_floor=j1_v if unl_only else -1.0,
        )
        cands1.append((slot_idx, cand))
        if len(br_i) == 1:
            i1 = br_i[0][1]
            c1_meta[id(cand)] = (
                j1_v, float(s1_fights[i1]), float(s1_combats[i1].p_next), float(s1_combats[i1].p_boss),
                float(s1_pe[i1]), float(s1_combats[i1].q25_next), float(s1_combats[i1].hands_saved),
            )

    # Step 2: Policy-Guided Multi-Step Deterministic Lookahead (Depth 2-3) with WHOLE-PLAN screening!
    q_1step: Dict[int, float] = {si: float(c.j_val - c.hold_pen) for si, c in cands1}
    top_all = sorted(
        cands1,
        key=lambda sc_pair: (sc_pair[1].j_val - sc_pair[1].hold_pen + pw * float(log_pi_old[sc_pair[0]]), sc_pair[1].j_val),
        reverse=True,
    )
    fast_caps = os.environ.get("BALATRO_AI_FAST_SIM") == "1" and dev_rounds > 0
    if cands1 and (
        len(state.shop_jokers) + len(state.shop_vouchers) >= 2
        or has_cf
        or has_r_invis
        or bool(state.consumables)
        or any(not is_legal_payment(state, it.cost) for it in (*state.shop_jokers, *state.shop_vouchers))
    ):
        sb_all = [
            c for _, c in top_all
            if c.decision.action == "sell_joker" and not c.decision.buy_after_sell_key and c.state is not None
            and (has_cf or has_r_invis or (min_u is not None and is_legal_payment(c.state, min_u)))
        ]
        sell_boost = list(sb_all[:2] if has_r_invis else sb_all[:1])
        if len(sb_all) > 1:
            mx = max(sb_all[1:], key=lambda c: (int(c.state.money), c.j_val))
            if mx not in sell_boost:
                sell_boost.append(mx)
        for vc in sorted({v.cost for v in state.shop_vouchers if not is_legal_payment(state, v.cost)}):
            sv = max((c for c in sb_all if is_legal_payment(c.state, vc)), key=lambda c: c.j_val, default=None)
            if sv is not None and sv not in sell_boost:
                sell_boost.append(sv)
        cons_pin = [
            c for _, c in top_all
            if c.state is not None and (
                (c.decision.action == "sell_consumable" and (has_cf or n_c0 >= int(state.consumable_slots) or (min_u is not None and is_legal_payment(c.state, min_u))))
                or (c.decision.action == "use_consumable" and (int(c.state.money) > int(state.money) or len(state.consumables) >= 2))
            )
        ]
        spec_pin = [
            c for _, c in top_all
            if c.state is not None and (
                c.decision.reason in (
                    "voucher v_clearance_sale", "voucher v_liquidation", "voucher v_antimatter",
                    "voucher v_crystal_ball", "voucher v_observatory", "use c_hermit", "use c_temperance",
                    "buy j_credit_card",
                )
                or (has_cf and c.decision.action == "buy_joker" and (c.decision.reason.startswith("hold ") or (c.decision.index in item_by_idx and int(item_by_idx[c.decision.index].cost) <= 2)))
            )
        ]
        pin: List[_ShopCand] = []
        pin_seen: Set[int] = set()
        for cp in sell_boost + cons_pin + spec_pin:
            if id(cp) not in pin_seen:
                pin_seen.add(id(cp))
                pin.append(cp)

        k2 = max(5, int(ctx.m_root))
        rest = [
            c for _, c in top_all
            if c.state is not None and id(c) not in pin_seen
            and (c.decision.action != "sell_joker" or bool(c.decision.buy_after_sell_key))
            and not (fast_caps and c.decision.reason.startswith(("hold ", "buy card ")))
        ]
        expand_pool = pin + rest[: max(0, (5 if fast_caps else k2) - len(pin))]
        known_sig_jp = {sig: (float(s1_full[i]), float(s1_pe[i])) for sig, i in s1_map.items()}
        u2_states: List[GameState] = []
        u2_sig: Dict[Tuple[Any, ...], int] = {}
        u2_plans: List[Tuple[_ShopCand, float, bool, bool, Optional[GameState], List[Tuple[float, bool, Any]]]] = []

        for c1 in expand_pool:
            assert c1.state is not None
            jb_flip = (
                c1.decision.action == "buy_joker"
                and len(c1.state.jokers) > len(state.jokers)
                and (c1.state.jokers[-1].rental or c1.state.jokers[-1].key == "j_diet_cola" or (has_cf and int(c1.state.jokers[-1].cost) <= 2))
            )
            s2_bk = (
                bought_keys | {j.key for j in state.jokers if not j.rental and j.key != "j_diet_cola"}
                if (jb_flip and not has_cf and not has_r_invis)
                else bought_keys
            )
            for s2_brs, s2_dec, s2_np, _ in _shelf_actions(c1.state, has_cf or has_r_invis or jb_flip, s2_bk, has_cf, False):
                ex2 = _exit_brs(s2_brs, check_pk)
                if len(ex2) == 1 and (sig := _state_sig(ex2[0][1], dc_sig)) in known_sig_jp:
                    if c1.decision.action not in ("sell_joker", "sell_consumable") or c1.decision.buy_after_sell_key:
                        c1.j_val = max(c1.j_val, known_sig_jp[sig][0])
                    continue
                refs = [
                    (w, True, known_sig_jp[sig]) if (sig := _state_sig(sb, dc_sig)) in known_sig_jp else (w, False, _add_to(u2_states, u2_sig, sb, dc_sig))
                    for w, sb in ex2
                ]
                p_c1 = c1_meta.get(id(c1), (0.0, 0.0, 0.0, 0.0, s1_pe[0], 0.0, 0.0))[4]
                u2_plans.append((c1, p_c1, s2_dec is not None, s2_np, s2_brs[0][1] if len(s2_brs) == 1 else None, refs))

        if u2_states:
            u2_cap = 8 if fast_caps else 24
            if dev_rounds > 0 and len(u2_states) > u2_cap:
                # WHOLE-PLAN screening: score each whole plan by expected V_fast and never split multi-branch plans!
                f_u2 = np.asarray(_m_fast(ctx, u2_states, dc_sig), dtype=np.float32)
                plan_scores: List[Tuple[float, int, Set[int]]] = []
                for pi_idx, (_, _, _, _, _, refs) in enumerate(u2_plans):
                    need_idxs = {int(v) for _, is_k, v in refs if not is_k}
                    exp_s = sum(w * (float(v[0]) if is_k else float(f_u2[int(v)])) for w, is_k, v in refs)
                    plan_scores.append((exp_s, pi_idx, need_idxs))
                plan_scores.sort(key=lambda x: x[0], reverse=True)
                sel_set: Set[int] = set()
                for _, _, need_idxs in plan_scores:
                    new_cnt = len(need_idxs - sel_set)
                    if new_cnt == 0 or len(sel_set) + new_cnt <= u2_cap:
                        sel_set.update(need_idxs)
                top_u2 = sorted(sel_set)
            else:
                top_u2 = list(range(len(u2_states)))

            if top_u2:
                u2_sel = [u2_states[idx] for idx in top_u2]
                u2_f, _, u2_c = _eval_j_full_batch(u2_sel, ctx, n_eff, sig_cache=dc_sig, shop_batch=True)
                jp2_map = dict(zip(top_u2, zip(u2_f, _eff_p(u2_sel, u2_f, u2_c, dc_sig))))
                d3_best: Dict[int, Tuple[float, _ShopCand, GameState]] = {}
                for c1, p_c1, is_ha, s2_np, s2_raw, refs in u2_plans:
                    if not all(is_k or (v in jp2_map) for _, is_k, v in refs):
                        continue
                    wjp = [(w, *(v if is_k else jp2_map[v])) for w, is_k, v in refs]
                    v2 = _ha_val(wjp, p_c1) if is_ha else sum(w * j for w, j, _ in wjp)
                    if v2 > c1.j_val:
                        c1.j_val = v2
                        c1.non_persistent = c1.non_persistent or (s2_np and c1.decision.action == "sell_consumable")
                    if (
                        s2_raw is not None
                        and c1.decision.reason in ("voucher v_clearance_sale", "voucher v_liquidation", "use c_hermit", "use c_temperance")
                        and (len(state.shop_jokers) + len(state.shop_vouchers) >= 2 or bool(state.consumables))
                        and v2 > d3_best.get(id(c1), (-1.0, c1, s2_raw))[0]
                    ):
                        d3_best[id(c1)] = (v2, c1, s2_raw)
                if d3_best and int(ctx.max_depth) >= 3:
                    u3_st: List[GameState] = []
                    u3_m: Dict[Tuple[Any, ...], int] = {}
                    u3_p: List[Tuple[_ShopCand, Tuple[Tuple[Any, ...], ...]]] = []
                    for _, c1, s2_raw in d3_best.values():
                        for s3_brs, _, _, _ in _shelf_actions(s2_raw, False, bought_keys, has_cf, False):
                            u3_p.append((c1, _add_br(u3_st, u3_m, _exit_brs(s3_brs, check_pk), dc_sig)))
                    if u3_st:
                        u3_f = _eval_j_full_batch(u3_st, ctx, n_eff, sig_cache=dc_sig, shop_batch=True)[0]
                        for c1, br3 in u3_p:
                            c1.j_val = max(c1.j_val, float(_br_val(br3, u3_f)))

    # Step 3: Exact All-Draws Batched Boosters & Multi-Roll Rerolls + Booster-then-Reroll Symmetry!
    def _k_of(s: GameState, j1: float, jf: float, pn: float, pb: float, hs: float = 0.0) -> int:
        ra = _boss_rr_feasible(s, slot0, hs) and j1 > min(jf + 0.02, max(jf + 1e-4, jf * 1.25))
        rm, r0, mk = _rr_p(
            s, dev_rounds,
            (not ra) and ((dev_rounds == 0 and pn < 0.98) or (dev_rounds > 0 and pn < 0.85)),
            (not ra) and (int(s.ante) >= 8 and pb < 0.85),
            ra, slot0, hs,
        )
        return _count_rolls(rm, int(s.free_rerolls), int(s.reroll_cost), r0, mk)

    k0 = _k_of(state, j_stay, j_fight_stay, p_n0, p_b0, hs0)
    is_term = dev_rounds == 0 and p_n0 < 0.995 and j_stay < 0.995
    eps = _eps(j_stay, is_term)
    rr_sup = j_stay + max(eps, 2e-5)
    pre_step3_q: Dict[int, float] = {si: float(c.j_val - c.hold_pen) for si, c in cands1}
    allow_rr0 = not any(c.non_persistent and (c.j_val - c.hold_pen) > rr_sup for _, c in cands1)

    roots: List[Tuple[Any, ...]] = []
    root_seen: Set[int] = set()
    a8_rr_roots: List[Tuple[_ShopCand, GameState, bool]] = []

    def _add_root(c: _ShopCand, s1: GameState, ar: bool, bl: Sequence[ShopItem], ov: bool = False, ba: bool = False) -> None:
        if id(c) not in root_seen:
            root_seen.add(id(c))
            m = c1_meta.get(id(c), (c.j_val, c.j_val, p_n0, p_b0, s1_pe[0], 0.0, hs0))
            roots.append((c, s1, m[0], m[1], m[2], m[3], m[6], ar, list(bl), ov, ba))

    for _, c in top_all:
        if c.state is None:
            continue
        r_c, dec_c = c.decision.reason, c.decision
        if dec_c.action == "buy_joker" and len(c.state.jokers) > len(state.jokers):
            lj = c.state.jokers[-1]
            if lj.rental and not lj.eternal and int(lj.sell_cost) >= int(lj.cost):
                if lj.key == "j_chaos":
                    sc_ch = copy.copy(state)
                    sc_ch.free_rerolls = int(state.free_rerolls) + 1
                    if (rr0 := dc_sig.get("_rr", {}).get(s0_sig)) is not None:
                        dc_sig["_rr"][_state_sig(sc_ch, dc_sig)] = rr0
                    _add_root(c, sc_ch, True, (), False, True)
                elif lj.key == "j_astronomer":
                    free_b = [b1 for b0, b1 in zip(state.shop_boosters, c.state.shop_boosters) if b0.cost > 0 and b1.cost == 0]
                    if free_b:
                        sc_as = copy.copy(state)
                        sc_as.shop_boosters = free_b
                        _add_root(c, sc_as, False, free_b, False, True)
        elif r_c in ("use c_hermit", "use c_temperance") and int(c.state.money) > int(state.money):
            ar_c = allow_rr0 or not any(
                o is not c and (o.decision.area, o.decision.index) != (dec_c.area, dec_c.index)
                and o.non_persistent and (o.j_val - o.hold_pen) > rr_sup
                for _, o in cands1
            )
            if dev_rounds == 0 and not state.shop_boosters:
                a8_rr_roots.append((c, c.state, ar_c))
            elif (
                c.state.shop_boosters
                or _k_of(c.state, *c1_meta.get(id(c), (c.j_val, c.j_val, p_n0, p_b0, 0.0, 0.0, hs0))[:4], hs0) > k0
                or (not can_rr_base and is_legal_payment(c.state, rr_need))
                or dev_rounds == 0
            ):
                _add_root(c, c.state, ar_c, c.state.shop_boosters)
        elif r_c.startswith("voucher ") and (vk := r_c[8:]) in _V_PACK_SPEC and not (vk in ("v_hone", "v_glow_up") and dev_rounds == 0):
            ov_f = vk in ("v_overstock_norm", "v_overstock_plus")
            ar_v = False if vk in ("v_telescope", "v_omen_globe", "v_antimatter", "v_crystal_ball") else allow_rr0
            bl_v = [
                b for b in c.state.shop_boosters
                if (vk != "v_telescope" or "celestial" in f"{b.name} {b.key}".lower())
                and (vk != "v_omen_globe" or "arcana" in f"{b.name} {b.key}".lower())
                and (vk not in ("v_hone", "v_glow_up") or "buffoon" in f"{b.name} {b.key}".lower() or "standard" in f"{b.name} {b.key}".lower())
            ]
            if bl_v or ov_f or (ar_v and is_legal_payment(c.state, 0 if int(c.state.free_rerolls) > 0 else int(c.state.reroll_cost))):
                _add_root(c, c.state, ar_v, bl_v, ov_f)

    sb_cands = [c for _, c in cands1 if c.decision.action == "sell_joker" and not c.decision.buy_after_sell_key and c.state is not None]
    if min_u is not None and sb_cands:
        for bc in sorted({b.cost for b in state.shop_boosters if not is_legal_payment(state, b.cost)}):
            sc_b = max((c for c in sb_cands if is_legal_payment(c.state, bc)), key=lambda c: (c1_meta.get(id(c), (c.j_val,))[0], int(c.state.money)), default=None)
            if sc_b is not None:
                _add_root(sc_b, sc_b.state, allow_rr0 or not can_rr_base, [b for b in state.shop_boosters if is_legal_payment(sc_b.state, b.cost)])
        if not can_rr_base:
            sc_r = max((c for c in sb_cands if is_legal_payment(c.state, rr_need)), key=lambda c: (c1_meta.get(id(c), (c.j_val,))[0], int(c.state.money)), default=None)
            if sc_r is not None:
                _add_root(sc_r, sc_r.state, True, [b for b in state.shop_boosters if is_legal_payment(sc_r.state, b.cost)])

    for _, c in cands1:
        if c.decision.action == "sell_consumable" and c.state is not None and id(c) not in root_seen:
            unl_b = [b for b in state.shop_boosters if not is_legal_payment(state, b.cost) and is_legal_payment(c.state, b.cost)]
            unl_rr = rr_c > 0 and (not can_rr_base) and is_legal_payment(c.state, rr_need)
            if unl_b or unl_rr:
                _add_root(c, c.state, unl_rr, unl_b)

    if allow_rr0 and dev_rounds == 0 and p_n0 < 0.98 and sb_cands:
        sb_t = max(
            (
                c for c in sb_cands
                if id(c) not in root_seen
                and (m := c1_meta.get(id(c))) is not None
                and m[2] >= p_n0 - 0.01
                and m[0] >= j_stay - 0.01
                and (p_n0 >= 0.02 or m[5] >= 0.98 * float(s1_combats[0].q25_next))
                and _k_of(c.state, *m[:4], m[6]) > k0
            ),
            key=lambda c: (c1_meta[id(c)][0], int(c.state.money)),
            default=None,
        )
        if sb_t is not None:
            a8_rr_roots.append((sb_t, sb_t.state, True))

    for c_a8, s_a8, ar_a8 in a8_rr_roots:
        m = c1_meta.get(id(c_a8), (c_a8.j_val, c_a8.j_val, p_n0, p_b0, 0.0, 0.0, hs0))
        bv_a8, jr_a8 = _eval_boosters_and_reroll_v3(
            s_a8, ctx, dev_rounds, m[0], m[1], dc_sig,
            allow_reroll=ar_a8, p_next_stay=m[2], p_boss_stay=m[3], hs_stay=m[6],
        )
        best_a8 = max([*bv_a8.values(), *([jr_a8] if jr_a8 is not None else [])], default=0.0)
        c_a8.j_val = max(c_a8.j_val, best_a8)

    booster_vals, j_rr_val = _eval_boosters_and_reroll_v3(
        state, ctx, dev_rounds, j_stay, j_fight_stay, dc_sig,
        allow_reroll=allow_rr0, p_next_stay=p_n0, p_boss_stay=p_b0, hs_stay=hs0, shelf_roots=roots,
    )

    # Assemble Q_tree[32] across ALL legal actions!
    q_tree = np.zeros(A_MAX, dtype=np.float32)
    q_tree[exit_idx] = np.float32(j_stay)
    for slot_idx, c in cands1:
        if c.unlock_floor >= 0.0 and c.j_val <= c.unlock_floor + _eps(c.unlock_floor, is_term):
            suppressed.add(slot_idx)
            q_tree[slot_idx] = np.float32(max(0.0, c.unlock_floor - 0.05))
        else:
            q_tree[slot_idx] = np.float32(max(0.0, c.j_val - c.hold_pen))

    for b_idx, slot_idx in booster_slots.items():
        if b_idx in booster_vals:
            q_tree[slot_idx] = np.float32(booster_vals[b_idx])
        else:
            q_tree[slot_idx] = np.float32(max(0.0, j_stay - 0.05))

    if reroll_slot_idx >= 0:
        if j_rr_val is not None:
            q_tree[reroll_slot_idx] = np.float32(j_rr_val)
        else:
            q_tree[reroll_slot_idx] = np.float32(max(0.0, j_stay - 0.05))
            suppressed.add(reroll_slot_idx)

    # Exact V2 reroll suppression & j_chaos / j_astronomer free-use protection
    if reroll_slot_idx >= 0 and any(
        c.non_persistent
        and si not in suppressed
        and (
            pre_step3_q.get(si, -1.0) > rr_sup
            or (float(q_tree[si]) > rr_sup and (j_rr_val is None or float(q_tree[si]) >= float(j_rr_val)))
        )
        for si, c in cands1
    ):
        suppressed.add(reroll_slot_idx)

    pos_non_exit = [
        i for i, sl in enumerate(slots)
        if sl.legal and i != exit_idx and i not in suppressed and float(q_tree[i]) > j_stay + eps
    ]
    if int(state.free_rerolls) > 0 and any(
        slots[i].act_type in _SHELF_NON_PERSISTENT or slots[i].act_type == _AT_REROLL for i in pos_non_exit
    ):
        for i, sl in enumerate(slots):
            if sl.legal and sl.act_type == _AT_SELL_JOKER and sl.decision.reason.endswith(" j_chaos"):
                suppressed.add(i)

    has_free_astro_pos = any(
        (
            slots[i].act_type == _AT_BUY_BOOSTER
            and any(_idx1(b, bi) == slots[i].decision.index and b.cost == 0 and "celestial" in f"{b.name} {b.key}".lower() for bi, b in enumerate(state.shop_boosters, 1))
        )
        or (
            slots[i].act_type in (_AT_BUY_JOKER, _AT_BUY_USE_CONS, _AT_HOLD_CONS)
            and any(_idx1(it, ii) == slots[i].decision.index and it.set == "Planet" and it.cost == 0 for ii, it in enumerate(state.shop_jokers, 1))
        )
        for i in pos_non_exit
    )
    if has_free_astro_pos:
        for i, sl in enumerate(slots):
            if sl.legal and sl.act_type == _AT_SELL_JOKER and sl.decision.reason.endswith(" j_astronomer"):
                suppressed.add(i)

    tie_break_shop: Dict[int, Tuple[Any, ...]] = {
        si: (q_1step.get(si, float(q_tree[si])), 1 if c.non_persistent else 0, -si)
        for si, c in cands1
    }
    return _fuse_q_and_policy(
        state=state,
        phase="SHOP",
        slots=slots,
        q_tree=q_tree,
        logits=logits,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=eps,
        suppressed=suppressed,
        ctx=ctx,
        tie_break=tie_break_shop,
    )


def _solve_pack_impl(
    state: GameState,
    ctx: V3SolverContext,
    in_shop: bool,
) -> MCTSSearchResult:
    """Exact all-option PACK solver (skip, pick-1/pick-2 joint, swaps, cons unblocks, cash-unlock cont) + KL policy fusion."""
    st_work = state
    if (
        in_shop
        and not (state.shop_jokers or state.shop_vouchers or state.shop_boosters)
        and (ctx._shop_rem_jokers or ctx._shop_rem_vouchers or ctx._shop_rem_boosters)
    ):
        st_work = copy.copy(state)
        st_work.shop_jokers = list(ctx._shop_rem_jokers)
        st_work.shop_vouchers = list(ctx._shop_rem_vouchers)
        st_work.shop_boosters = list(ctx._shop_rem_boosters)

    slots = enumerate_macro_actions(st_work, phase="PACK", allow_sells=True)
    exit_idx = find_exit_slot_idx(slots)
    sc: Dict[Any, Any] = {}
    full_slots = len(state.jokers) >= int(state.joker_slots)
    dev_r0 = remaining_horizon(state)[0]
    non_et = [i for i, j in enumerate(state.jokers) if not j.eternal and j.can_sell]
    sold_b = _sold_bases(state) if (full_slots or (non_et and any(c.get("key") in ("c_ankh", "c_hex") for c in state.pack_cards))) else []
    is_mega = int(state.pack_choices_left) >= 2
    sb_top2 = _screen_swap_bases(state, ctx, sold_b, 2, sc, dev_r0 <= 0) if len(sold_b) > 2 else sold_b

    flat: List[GameState] = []
    sig_m: Dict[Tuple[Any, ...], int] = {}
    skip_br = _add_br(flat, sig_m, [(1.0, apply_pack_skip(state))], sc)

    # Map each legal slot_idx -> list of (br, is_ha, crn_ref)
    slot_brs: Dict[int, List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]]] = {
        exit_idx: [(skip_br, False, None)]
    }
    pack_suppressed: Set[int] = set()
    pack_hold_spec: Dict[int, Tuple[Tuple[Tuple[Any, ...], ...], int]] = {}
    slot0_pk = next_blind_info(state)[0]
    ph_pk = infer_primary_hand(state)[0]
    has_obs_pk = state.has_voucher("v_observatory")
    has_pk_pk = _has_active_perkeo(state)
    full_cons_pk = len(state.consumables) >= int(state.consumable_slots)
    has_cf_pk = state.has_joker("j_campfire")

    # Precompute sell_joker swap & multi-sell Ankh/Hex branches keyed by victim_idx
    sell_j_extra: Dict[int, List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]]] = {}
    for card in state.pack_cards:
        cset, ckey = str(card.get("set") or ""), str(card.get("key") or "")
        is_j_full = cset == "Joker" and full_slots and card.get("edition") != "negative"
        is_ha = ckey in ("c_ankh", "c_hex")
        if is_j_full or (ckey in ("c_soul", "c_wraith", "c_judgement", "c_ankh") and full_slots) or (is_ha and len(state.jokers) >= 2):
            c_sw = {**card, "can_select": True} if ckey in ("c_soul", "c_wraith", "c_judgement", "c_ankh") else card
            for vi, bs in sold_b:
                sp = apply_pack_card(bs, c_sw, None)[0]
                if sp is not None:
                    br_list = sell_j_extra.setdefault(vi, [])
                    raw_sw = [(1.0, sp)] if cset == "Joker" else expand_consumable_eval_branches(bs, ckey, sp, max(0, len(sp.consumables) - len(bs.consumables)))
                    br_list.append((_add_br(flat, sig_m, raw_sw, sc, _spawn_n(bs, ckey)), is_ha, None))
                    if is_mega and cset == "Joker" and any(vi == tv for tv, _ in sb_top2):
                        sb_r1 = _sold_bases(sp)
                        sb1 = _screen_swap_bases(sp, ctx, sb_r1, 2, sc, dev_r0 <= 0) if len(sb_r1) > 2 else sb_r1
                        for c2 in state.pack_cards:
                            if c2 is card or c2.get("set") != "Joker":
                                continue
                            b_iter = [(-1, sp)] if (len(sp.jokers) < int(sp.joker_slots) or c2.get("edition") == "negative") else sb1
                            for _, bs2 in b_iter:
                                sp2 = apply_pack_card(bs2, c2, None)[0]
                                if sp2 is not None:
                                    br_list.append((_add_br(flat, sig_m, [(1.0, sp2)], sc), False, None))
            if is_ha and len(non_et) >= 2:
                for ki, kj in enumerate(state.jokers):
                    others = [oi for oi in non_et if oi != ki]
                    if (ckey == "c_hex" and kj.edition is not None) or not others:
                        continue
                    s_solo: Optional[GameState] = state
                    for oi in sorted(others, reverse=True):
                        s_solo = apply_sell_joker(s_solo, oi) if s_solo is not None else None
                        if s_solo is None:
                            break
                    if (
                        s_solo is not None
                        and not (ckey == "c_ankh" and (int(s_solo.joker_slots) <= 1 or len(s_solo.jokers) >= int(s_solo.joker_slots)))
                        and (sp_s := apply_pack_card(s_solo, {**card, "can_select": True}, None)[0]) is not None
                    ):
                        wi = min(
                            others,
                            key=lambda oi: (
                                not (state.jokers[oi].debuff or state.jokers[oi].rental or state.jokers[oi].key == "j_diet_cola"),
                                int(state.jokers[oi].rarity or 1),
                                int(state.jokers[oi].sell_cost),
                            ),
                        )
                        sell_j_extra.setdefault(wi, []).append(
                            (_add_br(flat, sig_m, expand_consumable_eval_branches(s_solo, ckey, sp_s, 0), sc), True, None)
                        )

    for i, sl in enumerate(slots):
        if not sl.legal or i == exit_idx:
            continue
        at = sl.act_type
        if at == _AT_PACK_SELECT:
            card = sl.meta["pack_card"]
            cset, ckey = str(card.get("set") or ""), str(card.get("key") or "")
            is_ha = ckey in ("c_ankh", "c_hex")
            raw1 = list(sl.branches) if sl.branches else ([(1.0, sl.next_state)] if sl.next_state is not None else [])
            if not raw1:
                continue
            s1 = raw1[0][1]
            real_c1 = (
                min(
                    int(state.consumable_slots),
                    len(state.consumables) + (2 if ckey in ("c_emperor", "c_high_priestess") else 1),
                )
                if ckey in ("c_fool", "c_emperor", "c_high_priestess")
                else len(s1.consumables)
            )
            br1 = _add_br(flat, sig_m, raw1, sc, _spawn_n(state, ckey))
            brs: List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]] = [(br1, is_ha, None)]
            if is_mega:
                if s1.has_joker("j_red_card"):
                    brs.append((_add_br(flat, sig_m, [(w1, apply_pack_skip(st1)) for w1, st1 in raw1], sc), is_ha, None))
                if len(raw1) <= 6:
                    sub1, sub_ref = raw1, None
                else:
                    raw_sub = [raw1[(k * len(raw1)) // 6] for k in range(6)]
                    sw = sum(x[0] for x in raw_sub) or 1.0
                    sub1 = [(w / sw, st) for w, st in raw_sub]
                    sub_ref = _add_br(flat, sig_m, sub1, sc, -1)
                sb1_j = (
                    (_screen_swap_bases(s1, ctx, sb_r1, 2, sc, dev_r0 <= 0) if len(sb_r1 := _sold_bases(s1)) > 2 else sb_r1)
                    if (cset == "Joker" and len(s1.jokers) >= int(s1.joker_slots))
                    else ()
                )
                for c2 in state.pack_cards:
                    if c2 is card:
                        continue
                    ck2, cs2 = str(c2.get("key") or ""), str(c2.get("set") or "")
                    if ck2 in ("c_fool", "c_emperor", "c_high_priestess") and real_c1 >= int(s1.consumable_slots):
                        continue
                    if cs2 == "Joker" and len(s1.jokers) >= int(s1.joker_slots) and c2.get("edition") != "negative":
                        for _, bs2 in sb1_j:
                            sp2 = apply_pack_card(bs2, c2, None)[0]
                            if sp2 is not None:
                                brs.append((_add_br(flat, sig_m, [(1.0, sp2)], sc), False, None))
                        continue
                    c2e = (
                        {**c2, "can_select": True}
                        if (
                            (not c2.get("can_select", True))
                            and (
                                (ck2 == "c_fool" and s1.last_tarot_planet and s1.last_tarot_planet != "c_fool")
                                or (ck2 in ("c_soul", "c_wraith", "c_judgement", "c_ankh") and len(s1.jokers) < int(s1.joker_slots))
                                or (ck2 == "c_hex" and any(j.edition is None for j in s1.jokers))
                            )
                        )
                        else c2
                    )
                    if c2e.get("can_select", True) is False:
                        continue
                    b2: List[Tuple[float, GameState]] = []
                    for w1, st1 in sub1:
                        s2 = apply_pack_card(st1, c2e, None)[0]
                        if s2 is None:
                            b2.append((w1, st1))
                        elif len(sub1) == 1 or (ck2 == "c_immolate" and len(sub1) <= 3):
                            for w2, st2 in expand_consumable_eval_branches(st1, ck2, s2, max(0, len(s2.consumables) - len(st1.consumables))):
                                b2.append((w1 * w2, st2))
                        else:
                            b2.append((w1, s2))
                    if b2:
                        brs.append((
                            _add_br(flat, sig_m, b2, sc, _spawn_n(s1, ck2) if len(sub1) == 1 else -1),
                            is_ha or ck2 in ("c_ankh", "c_hex"),
                            (br1, sub_ref) if sub_ref is not None else None,
                        ))
            slot_brs[i] = brs
        elif at == _AT_SELL_JOKER:
            vi = int(sl.meta.get("victim_idx", -1))
            raw_s = list(sl.branches) if sl.branches else ([(1.0, sl.next_state)] if sl.next_state is not None else [])
            brs_s: List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]] = []
            if vi in sell_j_extra:
                brs_s.extend(sell_j_extra[vi])
            if raw_s:
                brs_s.append((_add_br(flat, sig_m, raw_s, sc), False, None))
            if brs_s:
                slot_brs[i] = brs_s
        elif at in (_AT_USE_HELD_CONS, _AT_SELL_HELD_CONS):
            # Protect v_observatory primary Planet, combat-hold c_justice/c_chariot, and apply shop hold_pen!
            raw_c = list(sl.branches) if sl.branches else ([(1.0, sl.next_state)] if sl.next_state is not None else [])
            if not raw_c:
                continue
            cons = sl.meta.get("cons")
            ci_pk = int(sl.meta.get("cons_idx", 0))
            if cons is not None:
                if cons.set == "Planet" and has_obs_pk and PLANET_HAND_MAP.get(cons.key) == ph_pk:
                    pack_suppressed.add(i)
                if cons.key in ("c_justice", "c_chariot"):
                    pack_suppressed.add(i)
                if at == _AT_SELL_HELD_CONS and cons.key == "c_hermit" and int(state.money) < 20 and dev_r0 > 0 and not has_cf_pk:
                    pack_suppressed.add(i)
            is_ha_c = _is_ha_slot(sl)
            brs_c: List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]] = []
            if len(raw_c) == 1:
                s1_c = raw_c[0][1]
                for card in state.pack_cards:
                    ck = str(card.get("key") or "")
                    was_blocked = card.get("can_select", True) is False
                    is_unblock = (
                        was_blocked
                        and ck in ("c_fool", "c_emperor", "c_high_priestess")
                        and len(s1_c.consumables) < int(s1_c.consumable_slots)
                        and (ck != "c_fool" or (s1_c.last_tarot_planet and s1_c.last_tarot_planet != "c_fool"))
                    )
                    is_fool_prime = (
                        at == _AT_USE_HELD_CONS
                        and ck == "c_fool"
                        and cons is not None
                        and cons.key != "c_fool"
                        and s1_c.last_tarot_planet == cons.key
                        and cons.key != state.last_tarot_planet
                        and len(s1_c.consumables) < int(s1_c.consumable_slots)
                    )
                    if not (is_unblock or is_fool_prime):
                        continue
                    c_unb = {**card, "can_select": True}
                    sp_c = apply_pack_card(s1_c, c_unb, None)[0]
                    if sp_c is not None:
                        ubr = expand_consumable_eval_branches(s1_c, ck, sp_c, max(0, len(sp_c.consumables) - len(s1_c.consumables)))
                        brs_c.append((_add_br(flat, sig_m, ubr, sc, _spawn_n(s1_c, ck)), is_ha_c or ck in ("c_ankh", "c_hex"), None))
            if not brs_c:
                # No pack card was unblocked or primed -> suppress so held consumables are handled in SHOP!
                pack_suppressed.add(i)
                brs_c.append((_add_br(flat, sig_m, raw_c, sc), is_ha_c, None))
            elif cons is not None and i not in pack_suppressed:
                pv_pk: Tuple[Tuple[Any, ...], ...] = ()
                hh_pk = -1
                if (
                    at == _AT_SELL_HELD_CONS
                    and cons.key in _HAND_ONLY_KEYS
                    and cons.key not in ("c_justice", "c_chariot", "c_immolate")
                    and not has_pk_pk
                ):
                    pv_pk = _add_br(flat, sig_m, expand_hand_preview_branches(_pop_consumable(state, ci_pk)[1], cons.key, cons.set, in_pack=False), sc)
                elif (
                    at == _AT_USE_HELD_CONS
                    and cons.key == "c_hermit"
                    and int(state.money) < 18
                    and dev_r0 > 0
                    and not state.has_joker("j_vagabond")
                    and not has_pk_pk
                    and len(raw_c) == 1
                ):
                    s_hh = copy.copy(raw_c[0][1])
                    s_hh.money = int(state.money) + min(20, max(0, int(state.money) + max(4, _blind_win_payout(state, slot0_pk, 1.5))))
                    hh_pk = _add_to(flat, sig_m, s_hh, sc)
                if pv_pk or hh_pk >= 0:
                    pack_hold_spec[i] = (pv_pk, hh_pk)
            slot_brs[i] = brs_c

    n_eff = _n_eff_for_base(state, ctx)
    jv, jf, p_combs = _eval_j_full_batch(flat, ctx, n_eff, sig_cache=sc)
    dev_r, m0 = remaining_horizon(state)[0], int(state.money)
    rem_b = list(st_work.shop_boosters)
    rem_j = list(st_work.shop_jokers)
    rem_v = list(st_work.shop_vouchers)

    # Post-pack in-shop continuation (remaining boosters/rerolls + newly affordable visible shelf items/vouchers!)
    if in_shop and any(int(s.money) != m0 for s in flat) and (
        dev_r == 0
        or float(p_combs[0].p_next) < 0.85
        or any(not is_legal_payment(state, b.cost) and is_legal_payment(s, b.cost) for b in rem_b for s in flat)
        or any(not is_legal_payment(state, it.cost) and is_legal_payment(s, it.cost) for it in (*rem_j, *rem_v) for s in flat)
    ):
        ck_of = [
            (int(s.money), tuple((j.key, j.edition, j.debuff, int(j.sell_cost)) for j in s.jokers), tuple(c.key for c in s.consumables), int(s.free_rerolls), int(s.joker_slots))
            for s in flat
        ]
        elig_ck: Dict[Any, int] = {}
        for i_s, s in enumerate(flat):
            if (
                i_s == 0
                or is_legal_payment(s, 0 if int(s.free_rerolls) > 0 else int(s.reroll_cost))
                or any(is_legal_payment(s, it.cost) for it in (*rem_b, *rem_j, *rem_v))
            ) and (ck_of[i_s] not in elig_ck or jv[i_s] > jv[elig_ck[ck_of[i_s]]]):
                elig_ck[ck_of[i_s]] = i_s

        oth = [ri for ck, ri in elig_ck.items() if ck != ck_of[0]]
        rep_idxs = [0] + list(
            dict.fromkeys(
                ([max(oth, key=lambda ri: (int(flat[ri].money), jv[ri]))] if oth else [])
                + sorted(oth, key=lambda ri: (jv[ri], int(flat[ri].money)), reverse=True)
            )
        )[:3]
        ck_gain: Dict[Any, Tuple[float, float]] = {}
        shelf_st: List[GameState] = []
        shelf_map: Dict[Tuple[Any, ...], int] = {}
        shelf_owners: List[Tuple[int, int]] = []

        for ri in rep_idxs:
            sp = copy.copy(flat[ri])
            sp.state_name = "SHOP"
            sp.shop_jokers, sp.shop_vouchers, sp.shop_boosters = [], [], list(rem_b)
            sp.pack_cards, sp.pack_choices_left = [], 0
            bv_p, jr_p = _eval_boosters_and_reroll_v3(
                sp, ctx, dev_r, jv[ri], jf[ri], sc,
                p_next_stay=float(p_combs[ri].p_next), p_boss_stay=float(p_combs[ri].p_boss),
            )
            best_cont = max([jv[ri], *bv_p.values(), *([jr_p] if jr_p is not None else [])])
            ck_gain[ck_of[ri]] = (jv[ri], max(0.0, best_cont - jv[ri]))
            # Check newly affordable visible shelf jokers/vouchers!
            for it in rem_j:
                if it.set == "Joker" and is_legal_payment(flat[ri], it.cost) and (len(flat[ri].jokers) < int(flat[ri].joker_slots) or it.edition == "negative"):
                    nj = apply_buy_joker(flat[ri], it, None)
                    if nj is not None:
                        shelf_owners.append((ri, _add_to(shelf_st, shelf_map, nj, sc)))
            for v in rem_v:
                if is_legal_payment(flat[ri], v.cost):
                    nv = apply_buy_voucher(flat[ri], v)
                    if nv is not None:
                        shelf_owners.append((ri, _add_to(shelf_st, shelf_map, nv, sc)))

        if shelf_st:
            sh_jv = _eval_j_full_batch(shelf_st, ctx, n_eff, sig_cache=sc, shop_batch=True)[0]
            for ri, si in shelf_owners:
                base_j, cur_dg = ck_gain[ck_of[ri]]
                ck_gain[ck_of[ri]] = (base_j, max(cur_dg, float(sh_jv[si]) - base_j))

        jv = [
            max(jv[i_s], min(1.0, jv[i_s] + dg * (1.0 - jv[i_s]) / max(1e-4, 1.0 - ck_gain[ck][0])))
            if (ck in ck_gain and (dg := ck_gain[ck][1]) > 0.0)
            else jv[i_s]
            for i_s, ck in enumerate(ck_of)
        ]

    p_eff = _eff_p(flat, jv, p_combs, sc)
    tc = dev_r == 0 and float(p_combs[0].p_next) < 0.99 and not (state.has_joker("j_bull") or state.has_joker("j_bootstraps"))

    def _epb(b: Sequence[Tuple[Any, ...]], ha: bool, cr: Optional[Tuple[Any, Any]], sel: bool) -> float:
        raw_v = _ha_val([(t[0], jv[t[1]], p_eff[t[1]]) for t in b], p_eff[0]) if ha else float(_br_val(b, jv))
        val = (float(_br_val(cr[0], jv)) + (raw_v - float(_br_val(cr[1], jv)))) if cr is not None else raw_v
        if tc and sel:
            val += sum(t[0] * (1e-4 * math.log1p(max(0, int(flat[t[1]].money) - m0)) if int(flat[t[1]].money) > m0 else 0.0) for t in b)
        return val

    q_tree = np.zeros(A_MAX, dtype=np.float32)
    j_skip_raw = float(_br_val(skip_br, jv))
    p_surv_pk = min(0.95, float(p_combs[0].p_next))
    for slot_idx, brs in slot_brs.items():
        is_sel = slots[slot_idx].act_type == _AT_PACK_SELECT
        val_s = max(_epb(b, ha_f, crn_r, is_sel) for b, ha_f, crn_r in brs)
        if slot_idx in pack_hold_spec:
            pv_pk, hh_pk = pack_hold_spec[slot_idx]
            hpen = 0.0
            if pv_pk:
                hpen = max(0.0, float(_br_val(pv_pk, jv)) - j_skip_raw)
            elif hh_pk >= 0:
                hpen = max(0.0, p_surv_pk * float(jv[hh_pk]) + (1.0 - p_surv_pk) * j_skip_raw - j_skip_raw)
            val_s = max(0.0, val_s - hpen)
        q_tree[slot_idx] = np.float32(val_s)

    root_combat = (
        evaluate_combat(state, n_samples=n_eff, cache=ctx.combat_cache, need_clean=(dev_r > 0), sig_cache=sc)
        if state.has_joker("j_red_card")
        else p_combs[0]
    )
    dec_ctx, act_ints, act_nums = encode_decision_and_actions(
        st_work, slots, phase="PACK", shop_steps=0, combat=root_combat
    )
    logits = _get_root_policy_logits(st_work, slots, dec_ctx, act_ints, act_nums, root_combat, ctx)
    j_skip = float(q_tree[exit_idx])
    eps_pk = _eps(j_skip, dev_r == 0 and float(p_combs[0].p_next) < 0.995, cap=1e-5)
    tie_break_pk: Dict[int, Tuple[Any, ...]] = {
        i: (float(q_tree[i]), 1 if sl.act_type == _AT_PACK_SELECT else 0, -i)
        for i, sl in enumerate(slots)
        if sl.legal
    }

    return _fuse_q_and_policy(
        state=state,
        phase="PACK",
        slots=slots,
        q_tree=q_tree,
        logits=logits,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=eps_pk,
        suppressed=pack_suppressed,
        ctx=ctx,
        tie_break=tie_break_pk,
    )


def _eval_deferred_tag_v3(
    s_sk: GameState,
    tag_key: str,
    reps: int,
    j_sk: float,
    ctx: V3SolverContext,
    sc: Dict[Any, Any],
    p_sk: float = 1.0,
    c_sk: Optional[CombatStats] = None,
) -> float:
    """Deferred skip-tag evaluator delegating to exact V2 survival-weighted Bellman calibration."""
    return _eval_deferred_tag(s_sk, tag_key, reps, j_sk, ctx, sc, p_sk=p_sk, c_sk=c_sk)


def search_shop_mcts(
    state: GameState,
    ctx: Optional[V3SolverContext] = None,
    phase: str = "SHOP",
    shop_actions_taken: int = 0,
    in_shop: bool = True,
    bought_keys: Optional[Set[str]] = None,
    prot_cons: Optional[Dict[str, int]] = None,
) -> MCTSSearchResult:
    """Unified public search entrypoint returning `MCTSSearchResult` for `SHOP` or `PACK`."""
    ctx = _ensure_ctx(ctx)
    if phase == "PACK":
        return _solve_pack_impl(state, ctx, in_shop=in_shop)
    bk = set(bought_keys) if bought_keys is not None else set()
    pc = dict(prot_cons) if prot_cons is not None else {}
    return _solve_shop_impl(state, ctx, shop_actions_taken=shop_actions_taken, bought_keys=bk, prot=pc)


def solve_shop(
    state: GameState,
    ctx: Optional[V3SolverContext] = None,
    shop_actions_taken: int = 0,
) -> ShopDecision:
    """Choose optimal SHOP action via Exact-Chance Policy-Guided KL-Regularized Tree Search."""
    ctx = _ensure_ctx(ctx)
    prot = _sync_shop_ctx(state, ctx)

    if shop_actions_taken >= (34 if int(state.ante) == 8 else 24):
        _reset_shop_ctx(ctx)
        ctx.last_result = None
        return ShopDecision(action="next_round", reason="action_cap")

    _, _, boss_key, _, _ = next_blind_info(state)
    for pos, j in enumerate(state.jokers, start=1):
        if (
            j.debuff
            and not j.eternal
            and j.can_sell
            and not j.hidden
            and not ((j.key == "j_chaos" and int(state.free_rerolls) > 0) or boss_key == "bl_final_leaf")
        ):
            ctx.last_result = None
            return ShopDecision(action="sell_joker", index=_idx1(j, pos), reason=f"sell debuffed {j.key}")

    bought_keys = (
        set(state.raw.get("_shop_bought_keys") or ()) if isinstance(state.raw, dict) else set()
    )
    res = _solve_shop_impl(state, ctx, shop_actions_taken=shop_actions_taken, bought_keys=bought_keys, prot=prot)
    chosen: ShopDecision = res.decision

    if chosen.action == "buy_joker" and chosen.reason.startswith("hold "):
        hk = chosen.reason[5:]
        if hk in _HAND_ONLY_KEYS:
            ctx._shop_bought_cons[hk] = ctx._shop_bought_cons.get(hk, 0) + 1
    elif chosen.action == "buy_booster":
        ctx._shop_id = _shop_sid(state)
        ctx._shop_rem_boosters = tuple(
            b for bi, b in enumerate(state.shop_boosters, 1) if _idx1(b, bi) != chosen.index
        )
        ctx._shop_rem_jokers = tuple(state.shop_jokers)
        ctx._shop_rem_vouchers = tuple(state.shop_vouchers)
    elif chosen.action == "reroll":
        ctx._rr_counter += 1
    elif chosen.action == "next_round":
        _reset_shop_ctx(ctx)
    return chosen


def solve_pack(
    state: GameState,
    ctx: Optional[V3SolverContext] = None,
) -> ConsumableAction:
    """Choose optimal Booster Pack action via exact batched J_full + KL-regularized policy fusion."""
    ctx = _ensure_ctx(ctx)
    sid = _shop_sid(state)
    in_shop = (
        ctx._shop_id == sid
        or ctx._shop_id == (int(state.ante), int(state.round))
        or bool(state.shop_jokers or state.shop_vouchers or state.shop_boosters)
    )
    return _solve_pack_impl(state, ctx, in_shop=in_shop).decision


def solve_blind_select(
    state: GameState,
    ctx: Optional[V3SolverContext] = None,
) -> BlindDecision:
    """Decide select_blind, skip_blind, or reroll_boss via exact 1-step Bellman + KL-regularized policy fusion."""
    ctx = _ensure_ctx(ctx)
    _reset_shop_ctx(ctx)
    sc: Dict[Any, Any] = {}
    n_eff = _n_eff_for_base(state, ctx)
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    slot, _, boss_key, _, _ = next_blind_info(state)

    slots = enumerate_macro_actions(state, phase="BLIND_SELECT")
    exit_idx = find_exit_slot_idx(slots)
    j_fs, c_sel = _eval_j_fight_batch([state], ctx, n_eff, sig_cache=sc)
    j_sel, p_sel, c0 = float(j_fs[0]), float(c_sel[0].p_next), c_sel[0]

    if slot in ("Small", "Big"):
        n_b = (12 if fast else max(n_eff, 24)) if (int(state.ante) >= 8 and slot == "Big") else n_eff
        if p_sel > 0.0 and not (
            state.has_joker("j_madness") and any(not j.eternal and j.key != "j_madness" for j in state.jokers)
        ):
            s_win = apply_blind_win_transition(state, slot, c0.hands_saved)
            bs_br = blind_win_blue_seal_branch(state, s_win)
            w_full, _, w_c = _eval_j_full_batch(
                [s_win, bs_br[1]] if bs_br is not None else [s_win], ctx, n_b, sig_cache=sc
            )
            j_win = ((1.0 - bs_br[0]) * w_full[0] + bs_br[0] * w_full[1]) if bs_br is not None else w_full[0]
            j_sel = max(j_sel, p_sel * _eval_win_shop(s_win, j_win, ctx, sc, float(w_c[0].p_next)))

    q_tree = np.zeros(A_MAX, dtype=np.float32)
    for i, sl in enumerate(slots):
        if not sl.legal:
            continue
        if sl.act_type == _AT_SELECT_BLIND:
            q_tree[i] = np.float32(j_sel)
        elif sl.act_type == _AT_SKIP_BLIND:
            entry = (state.blind_choices or {}).get(slot) or {}
            tag_key = str(sl.meta.get("tag_key") or entry.get("tag_key") or entry.get("tag") or "")
            n_b = (12 if fast else max(n_eff, 24)) if (int(state.ante) >= 8 and slot == "Big") else n_eff
            reps = (1 + state.tags.count("tag_double")) if tag_key != "tag_double" else 1
            has_next_shop = not (int(state.ante) >= 8 and slot == "Big")
            s_sk = apply_skip_blind(state, slot, tag_key)
            alt_st = _tag_boss_states(s_sk, boss_key) if tag_key == "tag_boss" else _orbital_skip_states(state, slot, tag_key, entry)
            if alt_st:
                sk_v, _, _ = _eval_j_full_batch(alt_st, ctx, n_b, sig_cache=sc)
                j_alt = sum(sk_v) / len(sk_v)
            elif tag_key == "tag_juggle":
                s_jug = copy.copy(s_sk)
                s_jug.tags = list(state.tags)
                s_jug.hand_size = int(s_sk.hand_size or 8) + 3 * reps
                if remaining_horizon(s_sk)[0] <= 0:
                    sk_v, _, _ = _eval_j_full_batch([s_jug], ctx, n_b, sig_cache=sc)
                    j_alt = float(sk_v[0])
                else:
                    s_sk0 = copy.copy(s_sk)
                    s_sk0.tags = list(state.tags)
                    c_sk0 = evaluate_combat(s_sk0, n_samples=n_eff, cache=ctx.combat_cache, sig_cache=sc)
                    c_jug = evaluate_combat(s_jug, n_samples=n_eff, cache=ctx.combat_cache, need_clean=False, sig_cache=sc)
                    c_mix = copy.copy(c_sk0)
                    c_mix.p_next, c_mix.q25_next, c_mix.mean_next, c_mix.hands_saved = (
                        c_jug.p_next, c_jug.q25_next, c_jug.mean_next, c_jug.hands_saved
                    )
                    if slot == "Big":
                        c_mix.p_boss, c_mix.q25_boss, c_mix.mean_boss = c_jug.p_next, c_jug.q25_next, c_jug.mean_next
                    j_alt = float(c_mix.p_next) * float(_sf_batch(ctx, [(s_sk, c_mix)], sc)[0])
            elif tag_key == "tag_investment" and int(state.ante) < 8:
                sk_v, _, sk_c = _eval_j_full_batch([s_sk], ctx, n_eff, sig_cache=sc)
                j_sk, c_sk = float(sk_v[0]), sk_c[0]
                p_alt = float(c_sk.p_next)
                s_ev = copy.copy(s_sk)
                s_ev.money = int(s_sk.money) + 25 * reps
                vcs = _sf_batch(ctx, [(s_sk, c_sk), (s_ev, c_sk)], sc)
                j_ev = _val_xfer(j_sk, float(vcs[0]), float(vcs[1]))
                p_reach = min(1.0, max(float(c_sk.p_boss), 0.85 * p_alt) if slot == "Small" else float(c_sk.p_boss))
                j_alt = j_sk + p_reach * max(0.0, (min(p_alt, j_ev) if j_sk <= p_alt else j_ev) - j_sk)
            else:
                sk_v, _, sk_c = _eval_j_full_batch([s_sk], ctx, n_b, sig_cache=sc)
                j_alt, p_alt = float(sk_v[0]), float(sk_c[0].p_next)
                if tag_key in _TAG_PACKS or tag_key == "tag_top_up" or (
                    has_next_shop and (tag_key in _TAG_JOKERS or tag_key in ("tag_d_six", "tag_voucher", "tag_double", "tag_coupon"))
                ):
                    j_alt = _eval_deferred_tag_v3(s_sk, tag_key, reps, j_alt, ctx, sc, p_sk=p_alt, c_sk=sk_c[0])
            q_tree[i] = np.float32(j_alt)
        elif sl.act_type == _AT_REROLL_BOSS:
            if _can_reroll_boss(state) and (
                rr_states := [sr for b in _alt_boss_pool(state, boss_key) if (sr := apply_boss_reroll(state, b)) is not None]
            ):
                rr_v, _ = _eval_j_fight_batch(rr_states, ctx, n_eff, sig_cache=sc)
                j_alt = float(_retcon_k_val(rr_v, state))
            else:
                j_alt = j_sel
            q_tree[i] = np.float32(j_alt)

    dec_ctx, act_ints, act_nums = encode_decision_and_actions(
        state, slots, phase="BLIND_SELECT", shop_steps=0, combat=c0
    )
    logits = _get_root_policy_logits(state, slots, dec_ctx, act_ints, act_nums, c0, ctx)
    return _fuse_q_and_policy(
        state=state,
        phase="BLIND_SELECT",
        slots=slots,
        q_tree=q_tree,
        logits=logits,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=_eps(j_sel, False, 1e-3),
        suppressed=set(),
        ctx=ctx,
    ).decision


__all__ = [
    "_SHOP_CONS_MERGED",
    "MCTSSearchResult",
    "V3SolverContext",
    "search_shop_mcts",
    "solve_shop",
    "solve_pack",
    "solve_blind_select",
    "choose_luchador_sell",
    "choose_verdant_leaf_sell",
    "decide_in_round_consumable",
]
