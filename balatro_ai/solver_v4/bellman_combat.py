"""Pure-Bellman V4 in-round shadow pricing, Verdant Leaf / Luchador sell, and consumable solvers."""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from balatro_ai.engine.cards import BlindInfo, GameState, JokerCard, PlayingCard
from balatro_ai.engine.scorer import score_hand
from balatro_ai.sim.catalog import BASE_HANDS
from balatro_ai.solver_v2.fast_sim import (
    CombatStats,
    best_hand_imm_score,
    evaluate_combat,
    fast_scoring_joker_order,
    remaining_horizon,
)
from balatro_ai.solver_v2.semantics import (
    HAND_TO_PLANET,
    PLANET_HAND_MAP,
    infer_primary_hand,
    joker_live_scalars,
)
from balatro_ai.solver_v2.transitions import (
    _HAND_ONLY_KEYS,
    _TAROT_HIGHLIGHT as _TARGET_KEYS,
    ConsumableAction,
    _can_hold_targetless,
    _card_copy_q,
    _destroy_val,
    _idx1,
    _level_hand_cow,
    _live_jk,
    _make_cons_card,
    _mut_j,
    _pop_consumable,
    _scale_joker,
    _sync_jokers,
    apply_hand_tarot_preview,
    apply_sell_consumable,
    apply_sell_joker,
    apply_use_held_consumable,
    expand_sell_joker_branches,
    pick_in_round_targets,
    should_hold_in_round_tarot,
)
from balatro_ai.solver_v2.value_model import BootstrapValueV0
from balatro_ai.solver_v4.physics import (
    apply_blind_win_transition_v4,
    apply_luchador_sell_v4,
    effective_base_discards,
    effective_base_hands,
    expand_consumable_eval_branches_v4,
    observatory_xmult,
)

# Scaling joker families for exact single-delta perturbation selection.
_DIRECT_MULT_SCALERS: Tuple[str, ...] = (
    "j_green_joker",
    "j_ride_the_bus",
    "j_trousers",
    "j_spare_trousers",
    "j_red_card",
    "j_flash",
    "j_ceremonial",
)
_ALL_MULT_SCALERS: Tuple[str, ...] = (
    *_DIRECT_MULT_SCALERS,
    "j_supernova",
    "j_fortune_teller",
    "j_swashbuckler",
)
_CHIP_DICT_SCALERS: Tuple[str, ...] = (
    "j_square",
    "j_wee",
    "j_runner",
    "j_castle",
)
_ALL_CHIP_SCALERS: Tuple[str, ...] = (
    *_CHIP_DICT_SCALERS,
    "j_hiker",
)
_DIRECT_XMULT_SCALERS: Tuple[str, ...] = (
    "j_obelisk",
    "j_vampire",
    "j_constellation",
    "j_hologram",
    "j_lucky_cat",
    "j_glass",
    "j_campfire",
    "j_yorick",
    "j_madness",
    "j_hit_the_road",
    "j_ramen",
    "j_throwback",
)
_ALL_XMULT_SCALERS: Tuple[str, ...] = (
    *_DIRECT_XMULT_SCALERS,
    "j_caino",
    "j_steel_joker",
)
_STOCHASTIC_HAND_CONS: frozenset[str] = frozenset({
    "c_immolate",
    "c_sigil",
    "c_ouija",
    "c_familiar",
    "c_grim",
    "c_incantation",
})
_SHADOW_CACHE_MAX: int = 512
_PRIM_SCORED_CARDS: Dict[str, float] = {
    "High Card": 1.0,
    "Pair": 2.0,
    "Three of a Kind": 3.0,
    "Two Pair": 4.0,
    "Four of a Kind": 4.0,
}


@dataclass
class _DefaultCombatContext:
    model: Any = field(default_factory=BootstrapValueV0)
    n_sim_samples: int = 16
    combat_cache: Dict[Any, CombatStats] = field(default_factory=dict)
    _shadow_price_cache: Dict[Any, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShadowPriceTable:
    """Per-blind exact Bellman `V_cond` shadow prices (win-probability deltas on `s_win`)."""

    cache_key: Tuple[int, int, str, int, int]
    is_terminal: bool
    primary_hand: str
    base_v: float
    dv_dollar_p1: float = 0.0
    dv_dollar_p3: float = 0.0
    dv_dollar_p5: float = 0.0
    dv_dollar_m1: float = 0.0
    dv_planet_p1: float = 0.0
    dv_obs_planet_p1: float = 0.0
    dv_mult_p1: float = 0.0
    dv_chips_p10: float = 0.0
    dv_xmult_p02: float = 0.0
    dv_tarot_p1: float = 0.0
    dv_spectral_p1: float = 0.0
    dv_dna_clone_p1: float = 0.0
    dv_glass_break: float = 0.0
    dv_deck_trim_m1: float = 0.0
    has_observatory: bool = False
    has_constellation: bool = False
    n_mime: int = 0
    is_green_deck: bool = False
    used_score_full: bool = True
    batch_size: int = 0
    dv_dollar_p10: float = 0.0


# ---------------------------------------------------------------------------
# Internal context, model evaluation & pure-physics helpers
# ---------------------------------------------------------------------------


def _ensure_ctx(ctx: Optional[Any]) -> Any:
    return ctx if ctx is not None else _DefaultCombatContext()


def _get_shadow_cache(ctx: Any) -> Optional[Dict[Any, ShadowPriceTable]]:
    for attr in ("shadow_price_cache", "_shadow_price_cache"):
        cache = getattr(ctx, attr, None)
        if isinstance(cache, dict):
            return cache
    cache = {}
    try:
        setattr(ctx, "_shadow_price_cache", cache)
        return cache
    except Exception:
        return None


def _get_combat_cache(ctx: Any) -> Optional[Dict[Any, CombatStats]]:
    cache = getattr(ctx, "combat_cache", None)
    return cache if isinstance(cache, dict) else None


def _is_terminal_blind(state: GameState) -> bool:
    return remaining_horizon(state)[0] == 0


def _bellman_eps(j_val: float, term: bool = False, cap: float = 1e-4) -> float:
    return 1e-7 if term else max(1e-7, min(cap, 0.05 * max(0.0, float(j_val))))


def _prog_tb(c: CombatStats, sc: float = 1.0) -> float:
    tgt = max(1.0, float(c.next_target))
    return (
        5e-6 * (1.0 + math.tanh(sc * math.log(max(1.0, float(c.q25_next)) / tgt)))
        + 5e-7 * (1.0 + math.tanh(sc * math.log(max(1.0, float(c.mean_next)) / tgt)))
    )


def _terminal_j(c: CombatStats) -> float:
    return float(c.p_next) + _prog_tb(c, 1.0)


def _n_eff_for_base(state: GameState, ctx: Any) -> int:
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    n_eff = max(1, int(getattr(ctx, "n_sim_samples", 16) or 16))
    if _is_terminal_blind(state):
        return max(n_eff, 20 if fast else 32)
    if not fast and n_eff < 24:
        c0 = evaluate_combat(state, n_samples=n_eff, cache=_get_combat_cache(ctx))
        if 0.05 < float(c0.p_next) < 0.95:
            return 24
    return n_eff


def _score_model_values(
    model: Any,
    pairs: Sequence[Tuple[GameState, CombatStats]],
    sig_cache: Optional[Dict[Any, Any]] = None,
) -> Tuple[List[float], bool]:
    """Run ONE batched `score_full` call (with `score_fast` fallback)."""
    if not pairs:
        return [], True
    if type(model) is BootstrapValueV0 and sig_cache is not None:
        raw = model._score_full_c(pairs, sig_cache.setdefault("_vm", tuple({} for _ in range(10))))
        return [float(x) for x in raw], True
    sf = getattr(model, "score_full", None)
    if callable(sf):
        try:
            raw = sf(pairs)
            return [float(x) for x in raw], True
        except NotImplementedError:
            pass
    sfast = getattr(model, "score_fast", None)
    if callable(sfast):
        raw = sfast([s for s, _ in pairs])
        return [float(x) for x in raw], False
    raise TypeError(f"Model {type(model).__name__} must implement score_full or score_fast")


def _probe_chariot(state: GameState) -> GameState:
    if not any(c.key == "c_chariot" and c.name != "__probe__" for c in state.consumables):
        return state
    sc = copy.copy(state)
    sc.consumables = [copy.copy(c) for c in state.consumables]
    for c in sc.consumables:
        if c.key == "c_chariot":
            c.name = "__probe__"
    return sc


def _live_hand_p_clear(state: GameState) -> Optional[Tuple[float, float]]:
    """Return `(imm_score, p_live)` for visible `SELECTING_HAND` states when exact live hand governs survival."""
    if (
        state.state_name != "SELECTING_HAND"
        or not state.hand
        or any(j.hidden for j in state.jokers)
        or any(c.hidden for c in state.hand)
    ):
        return None
    tgt = max(1.0, float(state.blind.chips_needed or 1.0))
    pre = float(state.chips or 0.0)
    imm_s = best_hand_imm_score(state)[0]
    cum = pre + imm_s
    has_draws = int(state.hands_left) > 1 or int(state.discards_left) > 0
    if has_draws and cum < tgt:
        return None
    r = max(1e-4, cum / tgt)
    z = max(-20.0, min(20.0, math.log(r) / 0.06))
    p_live = (0.80 if cum >= tgt else 0.0) + 0.20 / (1.0 + math.exp(-z))
    return imm_s, max(0.0, min(1.0, p_live))


def _apply_live_hand_override(state: GameState, combat: CombatStats) -> CombatStats:
    """Condition `combat.p_next` on exact visible `state.hand` when lethal or no draws remain."""
    lh = _live_hand_p_clear(state)
    if lh is None:
        return combat
    imm_s, p_live = lh
    pre = float(state.chips or 0.0)
    has_draws = int(state.hands_left) > 1 or int(state.discards_left) > 0
    if not has_draws:
        cum = pre + imm_s
        return CombatStats(
            p_next=p_live,
            q25_next=cum,
            mean_next=cum,
            hands_saved=0.0,
            p_boss=p_live if state.blind.boss else combat.p_boss,
            q25_boss=cum if state.blind.boss else combat.q25_boss,
            mean_boss=cum if state.blind.boss else combat.mean_boss,
            ante8_2x_ratio=combat.ante8_2x_ratio,
            ante8_6x_ratio=combat.ante8_6x_ratio,
            has_boss_counter=combat.has_boss_counter,
            next_target=combat.next_target,
            boss_target=combat.boss_target,
        )
    if p_live <= float(combat.p_next):
        return combat
    return CombatStats(
        p_next=p_live,
        q25_next=max(float(combat.q25_next), pre + imm_s),
        mean_next=max(float(combat.mean_next), pre + imm_s),
        hands_saved=max(float(combat.hands_saved), float(max(0, int(state.hands_left) - 1))),
        p_boss=max(float(combat.p_boss), p_live) if state.blind.boss else combat.p_boss,
        q25_boss=max(float(combat.q25_boss), pre + imm_s) if state.blind.boss else combat.q25_boss,
        mean_boss=max(float(combat.mean_boss), pre + imm_s) if state.blind.boss else combat.mean_boss,
        ante8_2x_ratio=combat.ante8_2x_ratio,
        ante8_6x_ratio=combat.ante8_6x_ratio,
        has_boss_counter=combat.has_boss_counter,
        next_target=combat.next_target,
        boss_target=combat.boss_target,
    )


def _store_shadow_cache(
    scache: Optional[Dict[Any, ShadowPriceTable]],
    key: Any,
    table: ShadowPriceTable,
) -> None:
    if scache is None:
        return
    if key in scache:
        scache[key] = table
        return
    while len(scache) >= _SHADOW_CACHE_MAX:
        scache.pop(next(iter(scache)))
    scache[key] = table


def _eval_j_states_v4(
    states: Sequence[GameState],
    ctx: Any,
    n_eff: int,
    *,
    probe_cons: bool = False,
    sig_cache: Optional[Dict[Any, Any]] = None,
    skip_live_override_idxs: Optional[set[int]] = None,
    combat_overrides: Optional[Dict[int, CombatStats]] = None,
) -> Tuple[List[float], List[float], List[CombatStats]]:
    """Evaluate `(j_vals, v_conds, combats)` for a batch of in-round states in 1 model call."""
    if not states:
        return [], [], []
    sc = {} if sig_cache is None else sig_cache
    cc = _get_combat_cache(ctx)
    non_term = [i for i, s in enumerate(states) if not _is_terminal_blind(s)]
    term_set = set(range(len(states))) - set(non_term)
    pkw = {"probe_next": True} if probe_cons else {}
    skip_set = skip_live_override_idxs or set()
    ovr_map = combat_overrides or {}

    combats: List[CombatStats] = []
    for i, s in enumerate(states):
        if i in ovr_map:
            combats.append(ovr_map[i])
            continue
        c_sim = evaluate_combat(
            _probe_chariot(s) if probe_cons else s,
            n_samples=n_eff,
            cache=cc,
            need_clean=(i not in term_set),
            sig_cache=sc,
            **pkw,
        )
        combats.append(c_sim if i in skip_set else _apply_live_hand_override(s, c_sim))
    v_conds = [1.0 if i in term_set else 0.0 for i in range(len(states))]
    j_vals = [_terminal_j(combats[i]) if i in term_set else 0.0 for i in range(len(states))]

    if non_term:
        model = getattr(ctx, "model", None) or BootstrapValueV0()
        vals, _ = _score_model_values(model, [(states[i], combats[i]) for i in non_term], sig_cache=sc)
        for idx, vc in zip(non_term, vals):
            vc_c = max(0.0, min(1.0, float(vc) if math.isfinite(vc) else 0.0))
            v_conds[idx] = vc_c
            j0 = float(combats[idx].p_next) * vc_c
            j_vals[idx] = j0 if j0 >= 1e-4 else j0 + _prog_tb(combats[idx], 0.5) * (1.0 - 1e4 * j0)

    return j_vals, v_conds, combats


def _br_val(br: Sequence[Tuple[float, int]], vals: Sequence[float]) -> float:
    if not br:
        return 0.0
    if len(br) == 1:
        return float(vals[br[0][1]])
    return float(sum(w * float(vals[idx]) for w, idx in br))


def _ha_val(wjp: Sequence[Tuple[float, float, float]], p_stay: float) -> float:
    """Risk-averse branch aggregation for destructive Spectrals (`c_ankh`, `c_hex`)."""
    m = sum(w * v for w, v, _ in wjp)
    if len(wjp) <= 1 or p_stay < 0.15:
        return float(m)
    min_v = min(v for _, v, _ in wjp)
    if any(p < 0.35 * p_stay for _, _, p in wjp):
        return float(0.25 * m + 0.75 * min_v)
    return float(0.5 * m + 0.5 * min_v)


def _clamp(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return lo if v < lo else (hi if v > hi else float(v))


# ---------------------------------------------------------------------------
# 1. Batched Bellman Shadow Pricing (`ShadowPriceTable`)
# ---------------------------------------------------------------------------


def _normalize_post_blind_win_state(s_win: GameState) -> GameState:
    """Normalize a blind-win transition branch into a clean post-blind `SHOP` state."""
    st = copy.copy(s_win)
    st.state_name = "SHOP"
    st.hand = []
    st.remaining_deck = []
    st.chips = 0.0
    st.hands_played = 0
    st.discards_used = 0
    st.hands_left = effective_base_hands(st)
    st.discards_left = effective_base_discards(st)
    st.blind = BlindInfo()
    st.hands_played_this_round = []
    st.acorn_assignments = []
    st.round = int(s_win.round or 0) + 1

    # Clear temporary boss debuffs/hidden flags on jokers (preserving truly perished jokers).
    if st.jokers and any(
        j.hidden or (j.debuff and not (j.perishable and j.perish_tally is not None and int(j.perish_tally) <= 0))
        for j in st.jokers
    ):
        jl = list(st.jokers)
        cp: set[int] = set()
        for ji, j in enumerate(jl):
            per_dead = bool(j.perishable and j.perish_tally is not None and int(j.perish_tally) <= 0)
            if j.hidden or (j.debuff and not per_dead):
                jc = _mut_j(jl, cp, ji)
                jc.hidden = False
                if not per_dead:
                    jc.debuff = False
        _sync_jokers(jl, cp, st.joker_slots)
        st.jokers = jl

    # Clear blind-induced card debuffs/hidden/forced flags on full_deck.
    if st.full_deck and any(c.debuff or c.hidden or c.forced_selection for c in st.full_deck):
        nd: List[PlayingCard] = []
        for c in st.full_deck:
            if c.debuff or c.hidden or c.forced_selection:
                cc = copy.copy(c)
                cc.debuff = False
                cc.hidden = False
                cc.forced_selection = False
                nd.append(cc)
            else:
                nd.append(c)
        st.full_deck = nd

    return st


def _approx_hand_power(state: GameState, prim_hand: str) -> float:
    """Fast pure-physics expected hand score proxy (Plasma, Observatory, Copiers, Glass/Steel aware)."""
    hi = state.hands.get(prim_hand)
    if hi is not None:
        hc, hm = float(hi.chips), float(hi.mult)
    else:
        bh = BASE_HANDS.get(prim_hand, {})
        hc, hm = float(bh.get("chips", 10) or 10), float(bh.get("mult", 2) or 2)

    k_sc = _PRIM_SCORED_CARDS.get(prim_hand, 5.0)
    h_sz = max(1.0, float(state.hand_size or 8))
    n_mime = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_mime")

    jc_tot = jm_tot = 0.0
    jxm_tot = 1.0
    for j in state.jokers:
        if j.hidden or j.debuff:
            continue
        c_j, m_j, xm_j = joker_live_scalars(j, state, prim_hand)
        jc_tot += c_j
        jm_tot += m_j
        jxm_tot = min(1e9, jxm_tot * max(1.0, xm_j))

    jxm_tot = min(1e9, jxm_tot * observatory_xmult(state, prim_hand))

    deck = state.full_deck
    card_chips = k_sc * 7.5
    mult_enh = 0.0
    deck_xm = 1.0
    if deck:
        n_vis = n_glass = n_steel = n_poly = n_mult_e = 0
        chips_sum = 0.0
        for c in deck:
            if c.hidden or c.debuff:
                continue
            n_vis += 1
            chips_sum += float(c.base_chips or 0) + float(c.bonus_chips or 0)
            if c.enhancement == "m_bonus":
                chips_sum += 30.0
            elif c.enhancement == "m_stone":
                chips_sum += 50.0
            elif c.enhancement == "m_mult":
                n_mult_e += 1
            elif c.enhancement == "m_glass":
                n_glass += 1
            elif c.enhancement == "m_steel":
                n_steel += 1
            if c.edition == "polychrome":
                n_poly += 1
        if n_vis > 0:
            inv = 1.0 / float(n_vis)
            card_chips = k_sc * (chips_sum * inv)
            mult_enh = 4.0 * k_sc * (n_mult_e * inv)
            g_exp = min(k_sc, (n_glass * inv) * h_sz) * 0.5
            s_exp = min(6.0, (n_steel * inv) * max(1.0, h_sz - k_sc)) * (1.0 + 0.75 * n_mime)
            p_exp = min(k_sc, (n_poly * inv) * h_sz) * 0.5
            deck_xm = min(1e4, (2.0 ** g_exp) * (1.5 ** (s_exp + p_exp)))

    tot_c = max(1.0, hc + card_chips + jc_tot)
    tot_m = max(1.0, (hm + mult_enh + jm_tot) * jxm_tot * deck_xm)
    if state.deck == "b_plasma":
        avg = 0.5 * (tot_c + tot_m)
        return avg * avg
    return tot_c * tot_m


def _shift_prob(p: float, log_r: float) -> float:
    p = max(0.0, min(1.0, float(p)))
    if (p >= 0.9999 and log_r >= 0.0) or (p <= 0.0001 and log_r <= 0.0):
        return p
    pc = max(1e-4, min(1.0 - 1e-4, p))
    logit = max(-20.0, min(20.0, math.log(pc / (1.0 - pc)) + 4.5 * log_r))
    return 1.0 / (1.0 + math.exp(-logit))


def _scale_combat_stats(base: CombatStats, ratio: float) -> CombatStats:
    """Analytically propagate a smooth score ratio onto `CombatStats` (zero MC jitter)."""
    if not math.isfinite(ratio) or abs(ratio - 1.0) <= 1e-9:
        return base
    r = max(0.05, min(20.0, float(ratio)))
    lr = math.log(r)
    return CombatStats(
        p_next=_shift_prob(base.p_next, lr),
        q25_next=base.q25_next * r,
        mean_next=base.mean_next * r,
        hands_saved=base.hands_saved,
        p_boss=_shift_prob(base.p_boss, lr),
        q25_boss=base.q25_boss * r,
        mean_boss=base.mean_boss * r,
        ante8_2x_ratio=base.ante8_2x_ratio * r,
        ante8_6x_ratio=base.ante8_6x_ratio * r,
        has_boss_counter=base.has_boss_counter,
        next_target=base.next_target,
        boss_target=base.boss_target,
    )


def _pick_live_scaler_idx(state: GameState, keys: Sequence[str]) -> Optional[int]:
    """Return index of highest-priority live (non-hidden, non-debuff) owned scaling joker."""
    rank_map = {k: i for i, k in enumerate(keys)}
    best: Optional[Tuple[int, int, int]] = None
    for idx, j in enumerate(state.jokers):
        if j.hidden or j.debuff:
            continue
        rk = rank_map.get(j.key)
        if rk is None:
            continue
        # Prefer non-perishable first, then priority order in keys.
        cand = (1 if j.perishable else 0, rk, idx)
        if best is None or cand < best:
            best = cand
    return best[2] if best is not None else None


def _perturb_money(s_win: GameState, delta: int) -> GameState:
    s = copy.copy(s_win)
    s.money = int(s_win.money) + int(delta)
    return s


def _perturb_planet(s_win: GameState, prim_hand: str) -> GameState:
    s = copy.copy(s_win)
    h_cp = dict(s_win.hands)
    _level_hand_cow(h_cp, prim_hand, 1)
    s.hands = h_cp
    return s


def _perturb_obs_planet(s_win: GameState, prim_hand: str) -> GameState:
    s = copy.copy(s_win)
    pl_key = HAND_TO_PLANET.get(prim_hand, "c_mercury")
    cc = _make_cons_card(pl_key)
    cl = list(s_win.consumables)
    cc.index = len(cl) + 1
    cl.append(cc)
    s.consumables = cl
    s.consumable_slots = max(int(s_win.consumable_slots), len(cl))
    return s


def _perturb_mult_scaler(s_win: GameState, prim_hand: str) -> Optional[GameState]:
    idx = _pick_live_scaler_idx(s_win, _ALL_MULT_SCALERS)
    if idx is None:
        return None
    j = s_win.jokers[idx]
    s = copy.copy(s_win)
    if j.key == "j_supernova":
        h_cp = dict(s_win.hands)
        if prim_hand in h_cp:
            hp = copy.copy(h_cp[prim_hand])
            hp.played = int(hp.played) + 1
            h_cp[prim_hand] = hp
            s.hands = h_cp
            return s
        return None
    jl, cp = list(s_win.jokers), set()
    if j.key == "j_fortune_teller":
        s.tarots_used = int(s_win.tarots_used) + 1
        jc = _mut_j(jl, cp, idx)
        jc.ability["mult"] = float(s.tarots_used)
    elif j.key == "j_swashbuckler":
        other = next((oi for oi, o in enumerate(jl) if oi != idx and not o.hidden), None)
        if other is not None:
            _mut_j(jl, cp, other).sell_cost += 1
            _sync_jokers(jl, cp, s.joker_slots)
        else:
            jc = _mut_j(jl, cp, idx)
            jc.ability["mult"] = float(jc.ability.get("mult", 0.0) or 0.0) + 1.0
    else:
        jc = _mut_j(jl, cp, idx)
        jc.ability["mult"] = float(jc.ability.get("mult", 0.0) or 0.0) + 1.0
    s.jokers = jl
    return s


def _perturb_chips_scaler(s_win: GameState) -> Optional[GameState]:
    idx = _pick_live_scaler_idx(s_win, _ALL_CHIP_SCALERS)
    if idx is None:
        return None
    j = s_win.jokers[idx]
    s = copy.copy(s_win)
    if j.key == "j_hiker":
        if not s_win.full_deck:
            return None
        nd = list(s_win.full_deck)
        vis = [i for i, c in enumerate(nd) if not c.hidden and not c.debuff]
        if not vis:
            return None
        # +10 permanent Chips distributed across up to 2 cards (representing Hiker procs).
        step_cards = vis[: min(2, len(vis))]
        add_each = 10 // len(step_cards)
        rem = 10 - add_each * len(step_cards)
        for k, ci in enumerate(step_cards):
            cc = copy.copy(nd[ci])
            cc.bonus_chips = int(cc.bonus_chips or 0) + add_each + (rem if k == 0 else 0)
            nd[ci] = cc
        s.full_deck = nd
        return s
    jl, cp = list(s_win.jokers), set()
    jc = _mut_j(jl, cp, idx)
    ex = dict(jc.ability.get("extra")) if isinstance(jc.ability.get("extra"), dict) else {}
    ex["chips"] = float(ex.get("chips", 0.0) or 0.0) + 10.0
    jc.ability["extra"] = ex
    s.jokers = jl
    return s


def _perturb_xmult_scaler(s_win: GameState) -> Optional[GameState]:
    idx = _pick_live_scaler_idx(s_win, _ALL_XMULT_SCALERS)
    if idx is None:
        return None
    j = s_win.jokers[idx]
    s = copy.copy(s_win)
    if j.key == "j_steel_joker":
        if not s_win.full_deck:
            return None
        nd = list(s_win.full_deck)
        ci = next((i for i, c in enumerate(nd) if not c.hidden and not c.is_steel and c.enhancement == "none"), None)
        if ci is None:
            ci = next((i for i, c in enumerate(nd) if not c.hidden and not c.is_steel), None)
        if ci is None:
            return None
        cc = copy.copy(nd[ci])
        cc.enhancement = "m_steel"
        nd[ci] = cc
        s.full_deck = nd
        return s
    jl, cp = list(s_win.jokers), set()
    jc = _mut_j(jl, cp, idx)
    if j.key == "j_caino":
        cur = max(1.0, float(jc.ability.get("caino_xmult") or jc.ability.get("x_mult") or 1.0))
        nxt_x = round(cur + 0.2, 4)
        jc.ability["caino_xmult"] = nxt_x
        jc.ability["x_mult"] = nxt_x
    elif j.key == "j_throwback":
        cur = max(1.0, float(jc.ability.get("x_mult") or 1.0), 1.0 + 0.25 * int(s_win.skips))
        jc.ability["x_mult"] = round(cur + 0.2, 4)
    elif j.key == "j_ramen":
        raw_r = jc.ability.get("x_mult") if jc.ability.get("x_mult") is not None else jc.ability.get("Xmult", 2.0)
        cur = max(1.0, float(2.0 if raw_r is None else raw_r))
        jc.ability["x_mult"] = round(cur + 0.2, 4)
        jc.ability.pop("Xmult", None)
    else:
        cur = max(1.0, float(jc.ability.get("x_mult") or jc.ability.get("Xmult") or 1.0))
        jc.ability["x_mult"] = round(cur + 0.2, 4)
        jc.ability.pop("Xmult", None)
    s.jokers = jl
    return s


def _perturb_tarot(s_win: GameState) -> GameState:
    pv = apply_hand_tarot_preview(s_win, "c_empress", "Tarot")
    if pv is not None:
        return pv
    s = copy.copy(s_win)
    cc = _make_cons_card("c_empress")
    cl = list(s_win.consumables)
    cc.index = len(cl) + 1
    cl.append(cc)
    s.consumables = cl
    s.consumable_slots = max(int(s_win.consumable_slots), len(cl))
    return s


def _perturb_spectral(s_win: GameState) -> GameState:
    pv = apply_hand_tarot_preview(s_win, "c_trance", "Spectral")
    if pv is not None:
        return pv
    pv_a = apply_hand_tarot_preview(s_win, "c_aura", "Spectral")
    if pv_a is not None:
        return pv_a
    s = copy.copy(s_win)
    cc = _make_cons_card("c_trance")
    cl = list(s_win.consumables)
    cc.index = len(cl) + 1
    cl.append(cc)
    s.consumables = cl
    s.consumable_slots = max(int(s_win.consumable_slots), len(cl))
    return s


def _perturb_dna_clone(s_win: GameState, prim_hand: str, dom_suit: str) -> Optional[GameState]:
    if not s_win.full_deck:
        return None
    jks = _live_jk(s_win)
    pool = [c for c in s_win.full_deck if not c.hidden and not c.debuff] or list(s_win.full_deck)
    best_c = max(pool, key=lambda c: _card_copy_q(c, s_win, prim_hand, dom_suit, jks))
    cp_card = copy.copy(best_c)
    cp_card.sort_id = 950000 + len(s_win.full_deck) + 1
    s = copy.copy(s_win)
    s.full_deck = [*s_win.full_deck, cp_card]
    jl, cp_set = list(s_win.jokers), set()
    _scale_joker(jl, cp_set, "j_hologram", "x_mult", 0.25, 1.0)
    s.jokers = jl
    return s


def _perturb_glass_break(s_win: GameState, prim_hand: str, dom_suit: str) -> Optional[GameState]:
    if not s_win.full_deck:
        return None
    glass_idxs = [i for i, c in enumerate(s_win.full_deck) if not c.hidden and c.is_glass]
    if not glass_idxs:
        return None
    jks = _live_jk(s_win)
    gi = max(glass_idxs, key=lambda i: _card_copy_q(s_win.full_deck[i], s_win, prim_hand, dom_suit, jks))
    broken = s_win.full_deck[gi]
    s = copy.copy(s_win)
    s.full_deck = [c for i, c in enumerate(s_win.full_deck) if i != gi]
    jl, cp_set = list(s_win.jokers), set()
    _scale_joker(jl, cp_set, "j_glass", "x_mult", 0.75, 1.0)
    par = "j_pareidolia" in jks
    if broken.is_face(pareidolia=par, ignore_debuff=True):
        for ji, j in enumerate(jl):
            if not j.hidden and not j.debuff and j.key == "j_caino":
                jc = _mut_j(jl, cp_set, ji)
                cur_c = max(1.0, float(jc.ability.get("caino_xmult") or jc.ability.get("x_mult") or 1.0))
                jc.ability["caino_xmult"] = round(cur_c + 1.0, 4)
                jc.ability["x_mult"] = round(cur_c + 1.0, 4)
    s.jokers = jl
    return s


def _perturb_deck_trim(s_win: GameState, prim_hand: str, dom_suit: str) -> Optional[GameState]:
    if len(s_win.full_deck) <= 1:
        return None
    jks = _live_jk(s_win)
    hc, par = ("j_caino" in jks), ("j_pareidolia" in jks)
    cand_idxs = [
        i
        for i, c in enumerate(s_win.full_deck)
        if not c.hidden and not c.seal and not c.edition and not c.is_steel and not c.is_glass and not c.is_gold
    ]
    if not cand_idxs:
        cand_idxs = [i for i, c in enumerate(s_win.full_deck) if not c.hidden]
    if not cand_idxs:
        return None
    di = max(cand_idxs, key=lambda i: _destroy_val(s_win.full_deck[i], s_win, prim_hand, dom_suit, hc, par, False, jks))
    trimmed = s_win.full_deck[di]
    s = copy.copy(s_win)
    s.full_deck = [c for i, c in enumerate(s_win.full_deck) if i != di]
    if hc and trimmed.is_face(pareidolia=par, ignore_debuff=True):
        jl, cp_set = list(s_win.jokers), set()
        for ji, j in enumerate(jl):
            if not j.hidden and not j.debuff and j.key == "j_caino":
                jc = _mut_j(jl, cp_set, ji)
                cur_c = max(1.0, float(jc.ability.get("caino_xmult") or jc.ability.get("x_mult") or 1.0))
                jc.ability["caino_xmult"] = round(cur_c + 1.0, 4)
                jc.ability["x_mult"] = round(cur_c + 1.0, 4)
        s.jokers = jl
    return s


def compute_blind_shadow_prices(state: GameState, ctx: Optional[Any] = None) -> ShadowPriceTable:
    """Compute exact per-blind `V_cond` shadow prices via 1 batched `score_full` (or `score_fast`) call.

    Caches per `(ante, round, blind.key, n_jokers, money)` inside `ctx` so it executes at most once per blind.
    Automatically returns zero future-round deltas with `base_v = 1.0` on Ante 8 Boss (`remaining_horizon == 0`).
    """
    ctx = _ensure_ctx(ctx)
    cache_key = (
        int(state.ante),
        int(state.round),
        str(state.blind.key or ""),
        len(state.jokers),
        int(state.money),
    )
    full_cache_key = (
        cache_key,
        state.deck,
        int(state.stake),
        state.state_name,
        state.blind_on_deck,
        bool(state.blind.disabled),
        tuple((j.key, j.edition, j.debuff, j.perishable, j.perish_tally, j.rental) for j in state.jokers),
        tuple(state.vouchers),
        tuple(c.key for c in state.consumables),
        len(state.full_deck),
        sum(int(h.level) for h in state.hands.values()),
    )
    scache = _get_shadow_cache(ctx)
    if scache is not None and full_cache_key in scache:
        return scache[full_cache_key]

    prim_hand, dom_suit = infer_primary_hand(state)
    has_obs = state.has_voucher("v_observatory")
    has_const = state.has_joker("j_constellation")
    n_mime = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_mime")
    is_green = state.deck == "b_green"

    if _is_terminal_blind(state):
        table = ShadowPriceTable(
            cache_key=cache_key,
            is_terminal=True,
            primary_hand=prim_hand,
            base_v=1.0,
            has_observatory=has_obs,
            has_constellation=has_const,
            n_mime=n_mime,
            is_green_deck=is_green,
            used_score_full=True,
            batch_size=0,
        )
        _store_shadow_cache(scache, full_cache_key, table)
        return table

    # Build canonical post-blind win state via pure V4 physics.
    # During SELECTING_HAND, blind-start triggers (j_madness / j_ceremonial) already fired at blind entry.
    st_for_win = state
    restored_keys: List[str] = []
    if state.state_name == "SELECTING_HAND" and any(
        not j.hidden and not j.debuff and j.key in ("j_madness", "j_ceremonial") for j in state.jokers
    ):
        st_for_win = copy.copy(state)
        jl_tmp = list(state.jokers)
        for ji, j in enumerate(jl_tmp):
            if not j.hidden and not j.debuff and j.key in ("j_madness", "j_ceremonial"):
                restored_keys.append(j.key)
                jc = copy.copy(j)
                jc.key = "__v4_start_already_fired__"
                jl_tmp[ji] = jc
        st_for_win.jokers = jl_tmp

    win_branches = apply_blind_win_transition_v4(st_for_win, include_blue_seal=False)
    rep_win = max(win_branches, key=lambda wb: wb[0])[1] if win_branches else st_for_win
    if restored_keys:
        rep_win = copy.copy(rep_win)
        jl_rest = list(rep_win.jokers)
        rk_pos = 0
        for ji, j in enumerate(jl_rest):
            if j.key == "__v4_start_already_fired__" and rk_pos < len(restored_keys):
                jc = copy.copy(j)
                jc.key = restored_keys[rk_pos]
                rk_pos += 1
                jl_rest[ji] = jc
        rep_win.jokers = jl_rest
    s_win = _normalize_post_blind_win_state(rep_win)
    ph_win, ds_win = infer_primary_hand(s_win)

    # Assemble up to 15 exact single-delta physical perturbations.
    pert_specs: List[Tuple[str, GameState]] = [
        ("dollar_p1", _perturb_money(s_win, +1)),
        ("dollar_p3", _perturb_money(s_win, +3)),
        ("dollar_p5", _perturb_money(s_win, +5)),
        ("dollar_p10", _perturb_money(s_win, +10)),
        ("dollar_m1", _perturb_money(s_win, -1)),
        ("planet_p1", _perturb_planet(s_win, ph_win)),
        ("tarot_p1", _perturb_tarot(s_win)),
        ("spectral_p1", _perturb_spectral(s_win)),
    ]
    if (s_m := _perturb_mult_scaler(s_win, ph_win)) is not None:
        pert_specs.append(("mult_p1", s_m))
    if (s_c := _perturb_chips_scaler(s_win)) is not None:
        pert_specs.append(("chips_p10", s_c))
    if (s_x := _perturb_xmult_scaler(s_win)) is not None:
        pert_specs.append(("xmult_p02", s_x))
    if (s_dna := _perturb_dna_clone(s_win, ph_win, ds_win)) is not None:
        pert_specs.append(("dna_clone_p1", s_dna))
    if (s_gb := _perturb_glass_break(s_win, ph_win, ds_win)) is not None:
        pert_specs.append(("glass_break", s_gb))
    if (s_trim := _perturb_deck_trim(s_win, ph_win, ds_win)) is not None:
        pert_specs.append(("deck_trim_m1", s_trim))
    if s_win.has_voucher("v_observatory"):
        pert_specs.append(("obs_planet_p1", _perturb_obs_planet(s_win, ph_win)))

    model = getattr(ctx, "model", None) or BootstrapValueV0()
    pert_states = [s_win, *(sp for _, sp in pert_specs)]
    has_full = (type(model) is BootstrapValueV0) or callable(getattr(model, "score_full", None))

    if has_full:
        # 1 fast combat eval on s_win + exact analytical ratio propagation (zero MC noise across deltas).
        sig_cache: Dict[Any, Any] = {}
        n_s = min(8, max(4, int(getattr(ctx, "n_sim_samples", 16) or 16)))
        combat_base = evaluate_combat(
            s_win,
            n_samples=n_s,
            cache=_get_combat_cache(ctx),
            need_clean=True,
            sig_cache=sig_cache,
        )
        base_pow = max(1.0, _approx_hand_power(s_win, ph_win))
        pairs: List[Tuple[GameState, CombatStats]] = [(s_win, combat_base)]
        for _, sp in pert_specs:
            r_pow = _approx_hand_power(sp, ph_win) / base_pow
            pairs.append((sp, _scale_combat_stats(combat_base, r_pow)))
        vals, used_full = _score_model_values(model, pairs, sig_cache=sig_cache)
    else:
        sfast = getattr(model, "score_fast", None)
        if not callable(sfast):
            raise TypeError(f"Model {type(model).__name__} must implement score_full or score_fast")
        vals = [float(x) for x in sfast(pert_states)]
        used_full = False

    v0 = max(0.0, min(1.0, float(vals[0]) if math.isfinite(vals[0]) else 0.0))

    dvs: Dict[str, float] = {}
    for (name, _), v_p in zip(pert_specs, vals[1:]):
        vp = max(0.0, min(1.0, float(v_p) if math.isfinite(v_p) else v0))
        dvs[name] = vp - v0

    table = ShadowPriceTable(
        cache_key=cache_key,
        is_terminal=False,
        primary_hand=ph_win,
        base_v=v0,
        dv_dollar_p1=dvs.get("dollar_p1", 0.0),
        dv_dollar_p3=dvs.get("dollar_p3", 0.0),
        dv_dollar_p5=dvs.get("dollar_p5", 0.0),
        # Cost of losing $1 = V(s_win) - V(s_win - $1)
        dv_dollar_m1=-dvs.get("dollar_m1", 0.0),
        dv_planet_p1=dvs.get("planet_p1", 0.0),
        dv_obs_planet_p1=dvs.get("obs_planet_p1", 0.0),
        dv_mult_p1=dvs.get("mult_p1", 0.0),
        dv_chips_p10=dvs.get("chips_p10", 0.0),
        dv_xmult_p02=dvs.get("xmult_p02", 0.0),
        dv_tarot_p1=dvs.get("tarot_p1", 0.0),
        dv_spectral_p1=dvs.get("spectral_p1", 0.0),
        dv_dna_clone_p1=dvs.get("dna_clone_p1", 0.0),
        # Break cost = V(s_win) - V(s_win - 1 Glass) (negative if Glass Joker/Canio makes breaking good!)
        dv_glass_break=-dvs.get("glass_break", 0.0),
        dv_deck_trim_m1=dvs.get("deck_trim_m1", 0.0),
        has_observatory=s_win.has_voucher("v_observatory"),
        has_constellation=s_win.has_joker("j_constellation"),
        n_mime=sum(1 for j in s_win.jokers if not j.hidden and not j.debuff and j.key == "j_mime"),
        is_green_deck=is_green,
        used_score_full=used_full,
        batch_size=len(pert_states),
        dv_dollar_p10=dvs.get("dollar_p10", 0.0),
    )
    _store_shadow_cache(scache, full_cache_key, table)
    return table


def _dollar_delta_dv(table: ShadowPriceTable, d_dollars: float) -> float:
    """Piecewise-linear win-prob delta for `d_dollars` using exact `+$1/+$3/+$5/+$10/-$1` samples."""
    if abs(d_dollars) <= 1e-12:
        return 0.0
    if d_dollars < 0.0:
        return d_dollars * table.dv_dollar_m1
    if d_dollars <= 1.0:
        return d_dollars * table.dv_dollar_p1
    if d_dollars <= 3.0:
        return table.dv_dollar_p1 + (d_dollars - 1.0) * 0.5 * (table.dv_dollar_p3 - table.dv_dollar_p1)
    if d_dollars <= 5.0:
        return table.dv_dollar_p3 + (d_dollars - 3.0) * 0.5 * (table.dv_dollar_p5 - table.dv_dollar_p3)
    if table.dv_dollar_p10 > table.dv_dollar_p5:
        if d_dollars <= 10.0:
            return table.dv_dollar_p5 + (d_dollars - 5.0) * 0.2 * (table.dv_dollar_p10 - table.dv_dollar_p5)
        tail_slope = max(0.0, 0.2 * (table.dv_dollar_p10 - table.dv_dollar_p5))
        return table.dv_dollar_p10 + (d_dollars - 10.0) * tail_slope
    tail_slope = max(0.0, 0.5 * (table.dv_dollar_p5 - table.dv_dollar_p3))
    return table.dv_dollar_p5 + (d_dollars - 5.0) * tail_slope


def expected_post_blind_value(
    table: ShadowPriceTable,
    clear_p: float,
    delta_dict: Optional[Mapping[str, float]] = None,
) -> float:
    """Compute exact Bellman continuation value `clear_p * clip(V_base + sum_k delta_k * dV_k, 0, 1)`."""
    p = max(0.0, min(1.0, float(clear_p) if math.isfinite(clear_p) else 0.0))
    if table.is_terminal:
        return p
    if not delta_dict:
        return p * table.base_v

    dv = 0.0
    tot_dollars = 0.0
    for raw_k, raw_v in delta_dict.items():
        val = float(raw_v)
        if not math.isfinite(val) or abs(val) <= 1e-12:
            continue
        k = str(raw_k)
        if k in ("dollars", "money"):
            tot_dollars += val
        elif k == "hands_saved":
            tot_dollars += val * (2.0 if table.is_green_deck else 1.0)
        elif k in ("gold_card", "gold_cards"):
            tot_dollars += 3.0 * val
        elif k in ("planet", "planet_levels", "primary_planet"):
            dv += val * table.dv_planet_p1
        elif k in ("blue_seal", "blue_seals"):
            if table.has_observatory and table.dv_obs_planet_p1 > 0.0:
                unit_bs = table.dv_obs_planet_p1
            else:
                unit_bs = table.dv_planet_p1 + (0.5 * table.dv_xmult_p02 if table.has_constellation else 0.0)
            dv += val * unit_bs
        elif k == "mult":
            dv += val * table.dv_mult_p1
        elif k == "chips":
            dv += (val / 10.0) * table.dv_chips_p10
        elif k == "xmult":
            dv += (val / 0.2) * table.dv_xmult_p02
        elif k in ("tarot", "tarots", "purple_seal", "purple_seals"):
            dv += val * table.dv_tarot_p1
        elif k in ("spectral", "spectrals"):
            dv += val * table.dv_spectral_p1
        elif k in ("dna_clone", "dna_clones"):
            dv += val * table.dv_dna_clone_p1
        elif k in ("glass_break", "glass_breaks"):
            dv -= val * table.dv_glass_break
        elif k in ("deck_trim", "deck_trims"):
            dv += val * table.dv_deck_trim_m1

    if abs(tot_dollars) > 1e-12:
        dv += _dollar_delta_dv(table, tot_dollars)

    v_post = max(0.0, min(1.0, table.base_v + dv))
    return p * v_post


def shadow_weights_for_hand_solver(table: ShadowPriceTable) -> Dict[str, float]:
    """Convert `ShadowPriceTable` into clamped Bellman dollar-equivalent weights for `hand_solver.py`."""
    if table.is_terminal:
        return {
            "end_w": 0.0,
            "blue_seal_val": 0.0,
            "gold_card_val": 0.0,
            "purple_seal_val": 0.0,
            "mult_val": 0.0,
            "chips_val": 0.0,
            "xmult_val": 0.0,
            "glass_break_cost": 0.0,
            "deck_trim_val": 0.0,
        }

    base_v_eff = max(1e-4, float(table.base_v))
    dv_dol_eff = max(
        max(0.0, table.dv_dollar_p5) / 5.0,
        max(0.0, table.dv_dollar_p10) / 10.0,
    )
    dv_dol_floor = max(1e-5, 0.005 * base_v_eff)
    dv_dol_denom = max(dv_dol_floor, dv_dol_eff)

    end_w = _clamp(dv_dol_denom / base_v_eff, 0.002, 0.025)

    if table.has_observatory and table.dv_obs_planet_p1 > 0.0:
        dv_bs = table.dv_obs_planet_p1
    else:
        dv_bs = max(0.0, table.dv_planet_p1) + (0.5 * max(0.0, table.dv_xmult_p02) if table.has_constellation else 0.0)

    dv_gold = max(table.dv_dollar_p3, 3.0 * dv_dol_denom)

    return {
        "end_w": end_w,
        "blue_seal_val": _clamp(dv_bs / dv_dol_denom, 0.0, 25.0),
        "gold_card_val": _clamp(dv_gold / dv_dol_denom, 0.0, 12.0),
        "purple_seal_val": _clamp(max(0.0, table.dv_tarot_p1) / dv_dol_denom, 0.0, 18.0),
        "mult_val": _clamp(max(0.0, table.dv_mult_p1) / dv_dol_denom, 0.0, 15.0),
        "chips_val": _clamp((max(0.0, table.dv_chips_p10) / 10.0) / dv_dol_denom, 0.0, 3.0),
        "xmult_val": _clamp((max(0.0, table.dv_xmult_p02) / 0.2) / dv_dol_denom, 0.0, 80.0),
        "glass_break_cost": _clamp(table.dv_glass_break / dv_dol_denom, -25.0, 25.0),
        "deck_trim_val": _clamp(table.dv_deck_trim_m1 / dv_dol_denom, -5.0, 15.0),
    }


# ---------------------------------------------------------------------------
# 2. Verdant Leaf Sell Solver (V4 Pure Bellman)
# ---------------------------------------------------------------------------


def _clear_verdant_leaf_debuffs(s_sold: GameState) -> GameState:
    """Ensure Verdant Leaf blind is disabled and all cards in hand/deck/remaining_deck are un-debuffed."""
    st = copy.copy(s_sold)
    if not st.blind.disabled:
        bcp = copy.copy(st.blind)
        bcp.disabled = True
        st.blind = bcp
    for attr in ("hand", "full_deck", "remaining_deck"):
        cards = getattr(st, attr)
        if cards and any(c.debuff or c.forced_selection for c in cards):
            nc: List[PlayingCard] = []
            for c in cards:
                if c.debuff or c.forced_selection:
                    cc = copy.copy(c)
                    cc.debuff = False
                    cc.forced_selection = False
                    nc.append(cc)
                else:
                    nc.append(c)
            setattr(st, attr, nc)
    return st


def choose_verdant_leaf_sell_v4(state: GameState, ctx: Optional[Any] = None) -> Optional[int]:
    """Return 1-based joker index to sell on Verdant Leaf via exact `p_next * V_cond(s_sold)`.

    On Ante 8 Boss (`remaining_horizon == 0`, `V_cond == 1.0`), maximizes pure `(p_next, q25_next, mean_next)`.
    Uses `apply_sell_joker` + un-debuffing `hand`/`full_deck`/`remaining_deck` + `j_campfire` `+0.25x` +
    `j_stencil`/`j_swashbuckler` sync (and exact uniform branches for ready `j_invisible`).
    """
    if state.state_name != "SELECTING_HAND":
        return None
    if not state.effective_blind_active() or state.has_joker("j_chicot"):
        return None
    if state.blind.key != "bl_final_leaf" and state.blind.name != "Verdant Leaf":
        return None
    victims = [i for i, j in enumerate(state.jokers) if not j.eternal and j.can_sell]
    if not victims:
        return None

    ctx = _ensure_ctx(ctx)
    n_eff = _n_eff_for_base(state, ctx)
    is_term = _is_terminal_blind(state)
    sc: Dict[Any, Any] = {}

    # Build keep baseline with can_sell=False so fast_sim does not double-count auto-selling.
    st_keep = copy.copy(state)
    st_keep.jokers = [copy.copy(j) for j in state.jokers]
    for j in st_keep.jokers:
        j.can_sell = False

    flat: List[GameState] = [st_keep]
    cand_specs: List[Tuple[int, Tuple[Tuple[float, int], ...]]] = []
    for vi in victims:
        s_sold = apply_sell_joker(state, vi)
        if s_sold is None:
            continue
        brs = expand_sell_joker_branches(state, vi, s_sold)
        idxs: List[Tuple[float, int]] = []
        for w, sb in brs:
            sb_clean = _clear_verdant_leaf_debuffs(sb)
            idxs.append((w, len(flat)))
            flat.append(sb_clean)
        if idxs:
            cand_specs.append((vi, tuple(idxs)))

    if not cand_specs:
        return None

    j_vals, _, combats = _eval_j_states_v4(flat, ctx, n_eff, probe_cons=False, sig_cache=sc)
    c_keep = combats[0]
    p_keep = float(c_keep.p_next)
    q25_keep = float(c_keep.q25_next)
    mean_keep = float(c_keep.mean_next)

    if is_term:
        if p_keep >= 0.999:
            return None
        best_idx: Optional[int] = None
        best_key = (p_keep, q25_keep, mean_keep)
        for vi, br in cand_specs:
            p_s = sum(w * float(combats[k].p_next) for w, k in br)
            q_s = sum(w * float(combats[k].q25_next) for w, k in br)
            m_s = sum(w * float(combats[k].mean_next) for w, k in br)
            if p_s < p_keep - 1e-7:
                continue
            improved = (p_s > p_keep + 1e-7) or (abs(p_s - p_keep) <= 1e-7 and (q_s, m_s) > (q25_keep, mean_keep))
            if improved and (p_s, q_s, m_s) > best_key:
                best_key = (p_s, q_s, m_s)
                best_idx = _idx1(state.jokers[vi], vi + 1)
        return best_idx

    j_keep = float(j_vals[0])
    eps = _bellman_eps(j_keep, term=False)
    best_idx = None
    best_score = (j_keep + eps, q25_keep, mean_keep)
    for vi, br in cand_specs:
        j_s = _br_val(br, j_vals)
        q_s = sum(w * float(combats[k].q25_next) for w, k in br)
        m_s = sum(w * float(combats[k].mean_next) for w, k in br)
        if (j_s, q_s, m_s) > best_score:
            best_score = (j_s, q_s, m_s)
            best_idx = _idx1(state.jokers[vi], vi + 1)
    return best_idx


# ---------------------------------------------------------------------------
# 3. Luchador Sell Solver (V4 Pure Bellman + Exact Restoration)
# ---------------------------------------------------------------------------


def choose_luchador_sell_v4(state: GameState, ctx: Optional[Any] = None) -> Optional[int]:
    """Return 1-based index of `j_luchador` to sell on an active Boss Blind via pure Bellman `J(sell) > J(keep) + eps`.

    Uses `apply_luchador_sell_v4` (exact Needle/Water/Manacle/Wall/Violet Vessel/Crimson Heart/Amber Acorn/
    Campfire/Credit Card restoration) and supports Amber Acorn known-slot `acorn_assignments`.
    """
    if not (state.blind.boss and not state.blind.disabled) or state.has_joker("j_chicot"):
        return None

    luch_i = next(
        (
            i
            for i, j in enumerate(state.jokers)
            if j.key == "j_luchador" and not j.hidden and not j.debuff and not j.eternal and j.can_sell
        ),
        None,
    )
    ac_a = getattr(state, "acorn_assignments", None) if luch_i is None else None
    if luch_i is None and ac_a:
        luch_i = next(
            (
                i
                for i, j in enumerate(state.jokers)
                if not j.debuff
                and not j.eternal
                and j.can_sell
                and all(
                    i < len(a)
                    and a[i].key == "j_luchador"
                    and not a[i].debuff
                    and not a[i].eternal
                    and a[i].can_sell
                    for a in ac_a
                )
            ),
            None,
        )
    if luch_i is None:
        return None

    s_base = state
    if ac_a:
        s_base = copy.copy(state)
        s_base.jokers = [copy.copy(x) for x in ac_a[0]]
        s_base.acorn_assignments = []
        for x in s_base.jokers:
            x.hidden = False

    s_sell = apply_luchador_sell_v4(s_base, luch_i)
    if s_sell is None:
        return None

    st_keep = copy.copy(state)
    st_keep.jokers = [copy.copy(j) for j in state.jokers]
    for j in st_keep.jokers:
        if j.key == "j_luchador":
            j.can_sell = False
    if getattr(st_keep, "known_jokers", None):
        st_keep.known_jokers = [copy.copy(j) for j in st_keep.known_jokers]
        for j in st_keep.known_jokers:
            if j.key == "j_luchador":
                j.can_sell = False
    if getattr(st_keep, "acorn_assignments", None):
        new_ac = []
        for a in st_keep.acorn_assignments:
            row = []
            for j in a:
                jc = copy.copy(j)
                if jc.key == "j_luchador":
                    jc.can_sell = False
                row.append(jc)
            new_ac.append(row)
        st_keep.acorn_assignments = new_ac

    ctx = _ensure_ctx(ctx)
    is_term = _is_terminal_blind(state)
    n_eff = _n_eff_for_base(state, ctx)
    skip_live: Optional[set[int]] = None
    combat_ovrs: Optional[Dict[int, CombatStats]] = None

    # On The Manacle, selling Luchador increases hand_size by +1 and draws 1 card from remaining_deck:
    # never lock s_sell to the stale pre-draw hand! On last hand with 0 discards, average exact +1 draw outcomes.
    if state.blind.key == "bl_manacle" and s_sell.remaining_deck:
        skip_live = {1}
        if (
            s_sell.state_name == "SELECTING_HAND"
            and s_sell.hand
            and int(s_sell.hands_left) <= 1
            and int(s_sell.discards_left) == 0
            and not any(j.hidden for j in s_sell.jokers)
            and not any(c.hidden for c in s_sell.hand)
        ):
            base_c = evaluate_combat(
                s_sell,
                n_samples=n_eff,
                cache=_get_combat_cache(ctx),
                need_clean=(not is_term),
            )
            groups: Dict[Tuple[Any, ...], Tuple[int, PlayingCard]] = {}
            for dc in s_sell.remaining_deck:
                sig_d = (
                    int(dc.rank_id or 0),
                    dc.suit or "",
                    dc.enhancement or "none",
                    dc.edition or "",
                    dc.seal or "",
                    int(dc.bonus_chips or 0),
                    bool(dc.debuff),
                    bool(dc.hidden),
                )
                if sig_d in groups:
                    groups[sig_d] = (groups[sig_d][0] + 1, groups[sig_d][1])
                else:
                    groups[sig_d] = (1, dc)
            tot_rem = float(len(s_sell.remaining_deck))
            pre = float(s_sell.chips or 0.0)
            p_acc = 0.0
            mean_acc = 0.0
            wcums: List[Tuple[float, float]] = []
            for cnt_d, dc in groups.values():
                w_d = float(cnt_d) / tot_rem
                s_draw = copy.copy(s_sell)
                c_add = copy.copy(dc)
                c_add.index = len(s_sell.hand) + 1
                s_draw.hand = [*s_sell.hand, c_add]
                lh = _live_hand_p_clear(s_draw)
                if lh is None:
                    imm_d = best_hand_imm_score(s_draw)[0]
                    tgt_d = max(1.0, float(s_draw.blind.chips_needed or 1.0))
                    cum_d = pre + imm_d
                    r_d = max(1e-4, cum_d / tgt_d)
                    z_d = max(-20.0, min(20.0, math.log(r_d) / 0.06))
                    p_d = (0.80 if cum_d >= tgt_d else 0.0) + 0.20 / (1.0 + math.exp(-z_d))
                else:
                    imm_d, p_d = lh
                    cum_d = pre + imm_d
                p_acc += w_d * p_d
                mean_acc += w_d * cum_d
                wcums.append((cum_d, w_d))
            wcums.sort(key=lambda x: x[0])
            cdf = 0.0
            q25_d = wcums[0][0] if wcums else pre
            for val_c, w_c in wcums:
                cdf += w_c
                if cdf >= 0.25:
                    q25_d = val_c
                    break
            combat_ovrs = {
                1: CombatStats(
                    p_next=max(0.0, min(1.0, p_acc)),
                    q25_next=q25_d,
                    mean_next=mean_acc,
                    hands_saved=0.0,
                    p_boss=max(0.0, min(1.0, p_acc)),
                    q25_boss=q25_d,
                    mean_boss=mean_acc,
                    ante8_2x_ratio=base_c.ante8_2x_ratio,
                    ante8_6x_ratio=base_c.ante8_6x_ratio,
                    has_boss_counter=base_c.has_boss_counter,
                    next_target=base_c.next_target,
                    boss_target=base_c.boss_target,
                )
            }

    j_vals, _, _ = _eval_j_states_v4(
        [st_keep, s_sell],
        ctx,
        n_eff,
        probe_cons=False,
        skip_live_override_idxs=skip_live,
        combat_overrides=combat_ovrs,
    )
    eps = _bellman_eps(j_vals[0], term=is_term)
    if j_vals[1] > j_vals[0] + eps:
        return _idx1(state.jokers[luch_i], luch_i + 1)
    return None


# ---------------------------------------------------------------------------
# 4. In-Round Consumable Solver (V4 Pure Bellman)
# ---------------------------------------------------------------------------


def _unblock_spawn_v4(s: GameState, gen: str, bp_hn: str, n_mime: int) -> Tuple[GameState, bool]:
    """Apply physical consumable-slot spawn for `gen`; return `(next_state, applied)`."""
    if len(s.consumables) >= int(s.consumable_slots):
        return s, False
    if gen == "blue":
        sp = copy.copy(s)
        free_c = max(0, int(sp.consumable_slots) - len(sp.consumables))
        cnt = min(1 + n_mime, free_c)
        if cnt <= 0:
            return s, False
        if sp.has_voucher("v_observatory"):
            pl_key = HAND_TO_PLANET.get(bp_hn, "c_mercury")
            cl = list(sp.consumables)
            for _ in range(cnt):
                cc = _make_cons_card(pl_key)
                cc.index = len(cl) + 1
                cl.append(cc)
            sp.consumables = cl
        else:
            h_cp = dict(sp.hands)
            _level_hand_cow(h_cp, bp_hn, cnt)
            sp.hands = h_cp
            if sp.has_joker("j_constellation"):
                jl, cp = list(sp.jokers), set()
                _scale_joker(jl, cp, "j_constellation", "x_mult", 0.1 * cnt, 1.0)
                sp.jokers = jl
        return sp, True
    if gen == "sixth":
        pool = s.hand if s.hand else s.full_deck
        if pool and all(c.hidden or c.seal == "Blue" for c in pool):
            return s, False
        pv = apply_hand_tarot_preview(s, "c_trance", "Spectral")
        return (pv, True) if pv is not None else (s, False)
    if gen == "purp" or (gen == "vag" and int(s.money) <= 4):
        pool = s.hand if s.hand else s.full_deck
        if pool and all(c.hidden or c.is_steel or c.is_glass or c.enhancement == "m_mult" for c in pool):
            return s, False
        pv = apply_hand_tarot_preview(s, "c_empress", "Tarot")
        return (pv, True) if pv is not None else (s, False)
    return s, False


def _shadow_unblock_dv(
    sp_table: Optional[ShadowPriceTable],
    sb: GameState,
    gen: str,
    bp_hn: str,
    n_mime: int,
) -> float:
    """Return exact `V_cond` shadow-price bonus for unblocking `gen` when physical preview could not apply."""
    if sp_table is None or sp_table.is_terminal:
        return 0.0
    free_c = max(0, int(sb.consumable_slots) - len(sb.consumables))
    if free_c <= 0:
        return 0.0
    if gen == "blue":
        cnt = min(1 + n_mime, free_c)
        if sp_table.has_observatory and bp_hn == sp_table.primary_hand and sp_table.dv_obs_planet_p1 > 0.0:
            return float(cnt) * sp_table.dv_obs_planet_p1
        unit = max(0.0, sp_table.dv_planet_p1) + (
            0.5 * max(0.0, sp_table.dv_xmult_p02) if sp_table.has_constellation else 0.0
        )
        return float(cnt) * unit
    if gen == "sixth":
        return max(0.0, sp_table.dv_spectral_p1)
    if gen == "purp" or (gen == "vag" and int(sb.money) <= 4):
        return max(0.0, sp_table.dv_tarot_p1)
    return 0.0


def _has_lethal_blue_hold(
    s: GameState,
    rem: float,
    *,
    imm_base: Optional[float] = None,
    best_pi: Optional[Sequence[int]] = None,
) -> Tuple[bool, List[int]]:
    """Return `(ok, play_idxs)` iff `s.hand` has a lethal play that holds at least one live Blue Seal."""
    if not s.hand:
        return False, []
    if imm_base is None or best_pi is None:
        imm_base, best_pi, _ = best_hand_imm_score(s)
    if imm_base < rem:
        return False, []
    play_s = set(best_pi)
    if any(cd.seal == "Blue" and not cd.debuff and not cd.hidden and hi not in play_s for hi, cd in enumerate(s.hand)):
        return True, list(best_pi)
    blue_nf = [
        hi for hi, cd in enumerate(s.hand)
        if cd.seal == "Blue" and not cd.debuff and not cd.hidden and not cd.forced_selection
    ]
    if not blue_nf:
        return False, []
    eff_j = s.jokers if (len(s.jokers) <= 1 or any(j.hidden for j in s.jokers)) else fast_scoring_joker_order(s)
    omit_sets = [set(blue_nf)] + ([{bi} for bi in blue_nf] if len(blue_nf) > 1 else [])
    for omit_s in omit_sets:
        keep_map = [hi for hi in range(len(s.hand)) if hi not in omit_s]
        if not keep_map:
            continue
        sn = copy.copy(s)
        sn.hand = [s.hand[hi] for hi in keep_map]
        _, sub_pi, _ = best_hand_imm_score(sn)
        if not sub_pi:
            continue
        alt_pi = [keep_map[p] for p in sub_pi]
        alt_ps = set(alt_pi)
        res_alt = score_hand(
            s,
            [s.hand[p] for p in alt_pi],
            [s.hand[p] for p in range(len(s.hand)) if p not in alt_ps],
            eff_j,
        )
        if (not res_alt.debuffed_hand) and float(res_alt.expected_score) >= rem:
            return True, alt_pi
    return False, []


def _branch_unblock_eligible(sb: GameState, gen: str, rem: float) -> bool:
    """Return True iff branch `sb` has an open consumable slot AND the unblock generator survived."""
    if not gen or len(sb.consumables) >= int(sb.consumable_slots):
        return False
    if gen == "vag":
        return int(sb.money) <= 4
    if not sb.hand:
        return False
    if gen == "blue":
        return _has_lethal_blue_hold(sb, rem)[0]
    if gen == "purp":
        return int(sb.discards_left) > 0 and any(cd.seal == "Purple" and not cd.debuff for cd in sb.hand)
    if gen == "sixth":
        return (
            int(sb.hands_played) == 0
            and sb.has_joker("j_sixth_sense")
            and any(not cd.is_stone and not cd.hidden and int(cd.rank_id or 0) == 6 for cd in sb.hand)
        )
    return False


def _held_passive_copy_q(
    c: PlayingCard,
    *,
    is_term: bool,
    has_baron: bool,
    has_stm: bool,
    has_mime: bool,
    has_bb: bool,
) -> float:
    """Pure-physics held-in-hand passive value score for `c_death` copy candidates."""
    if c.hidden:
        return -1e9
    sc = 0.0
    if c.is_steel:
        sc += 65.0 + (25.0 if has_mime else 0.0)
    if c.seal == "Red":
        sc += 42.0 + (20.0 if (c.is_steel or (not is_term and c.is_gold)) else 0.0)
    elif c.seal == "Blue" and not is_term:
        sc += 58.0 + (18.0 if has_mime else 0.0)
    if c.is_gold and not is_term:
        sc += 32.0 + (12.0 if has_mime else 0.0)
    if c.edition == "polychrome":
        sc += 45.0
    elif c.edition == "holo":
        sc += 18.0
    elif c.edition == "foil":
        sc += 12.0
    if not c.is_stone:
        rid = int(c.rank_id or 0)
        if has_baron and rid == 13:
            sc += 55.0 + (20.0 if has_mime else 0.0)
        elif has_stm and rid == 12:
            sc += 38.0 + (14.0 if has_mime else 0.0)
        if has_bb and not c.is_wild:
            sc += 12.0 if c.suit in ("Spades", "Clubs") else -25.0
    if c.debuff:
        sc -= 100.0
    return sc


def _extra_death_held_targets(
    state: GameState,
    best_pi: Sequence[int],
    best_sc_pi: Sequence[int],
    is_term: bool,
) -> List[List[int]]:
    """Generate legal `[sacrifice_idx, copy_idx]` pairs copying high-value held-in-hand passive cards."""
    hand = state.hand
    if len(hand) < 2:
        return []
    vis = [i for i, cd in enumerate(hand) if not cd.hidden and (cd.is_stone or 2 <= int(cd.rank_id or 0) <= 14)]
    if len(vis) < 2:
        return []
    vis_s = set(vis)
    forced_i = [i for i, cd in enumerate(hand) if cd.forced_selection]
    if len(forced_i) >= 2 or any(fi not in vis_s for fi in forced_i):
        return []

    idxs = [_idx1(cd, p + 1) for p, cd in enumerate(hand)]
    play_s = set(best_pi)
    sc_s = set(best_sc_pi)
    ph, ds = infer_primary_hand(state)
    jks = _live_jk(state)
    has_baron = "j_baron" in jks
    has_stm = "j_shoot_the_moon" in jks
    has_mime = "j_mime" in jks
    has_bb = "j_blackboard" in jks

    q_held = {
        i: _held_passive_copy_q(
            hand[i],
            is_term=is_term,
            has_baron=has_baron,
            has_stm=has_stm,
            has_mime=has_mime,
            has_bb=has_bb,
        )
        for i in vis
    }

    copy_cands: List[int] = []
    held_np = [i for i in vis if i not in play_s and q_held[i] > 0.0]
    if held_np:
        copy_cands.append(max(held_np, key=lambda i: (q_held[i], _card_copy_q(hand[i], state, ph, ds, jks))))
    steel_np = [i for i in held_np if hand[i].is_steel and not hand[i].debuff]
    if steel_np:
        best_st = max(steel_np, key=lambda i: (q_held[i], _card_copy_q(hand[i], state, ph, ds, jks)))
        if best_st not in copy_cands:
            copy_cands.append(best_st)
    held_any = [i for i in vis if q_held[i] > 0.0]
    if held_any and not copy_cands:
        copy_cands.append(max(held_any, key=lambda i: (q_held[i], _card_copy_q(hand[i], state, ph, ds, jks))))
    if not copy_cands:
        return []

    def _sac_keep_val(i: int) -> float:
        cd = hand[i]
        live_seal = (
            bool(cd.seal)
            and not (is_term and cd.seal in ("Blue", "Gold"))
            and not (is_term and int(state.discards_left) == 0 and cd.seal == "Purple")
        )
        return (
            _card_copy_q(cd, state, ph, ds, jks)
            + max(0.0, q_held[i])
            + (50.0 if live_seal else 0.0)
            + (45.0 if cd.edition else 0.0)
            + (
                35.0
                if (cd.is_steel or cd.is_glass or (not is_term and cd.is_gold))
                else (15.0 if cd.enhancement != "none" else 0.0)
            )
        )

    out: List[List[int]] = []
    for copy_i in copy_cands:
        if len(forced_i) == 1:
            fi = forced_i[0]
            if fi != copy_i:
                sac_i = fi
            else:
                pool = (
                    [i for i in vis if i != copy_i and i not in play_s]
                    or [i for i in vis if i != copy_i and i not in sc_s]
                    or [i for i in vis if i != copy_i]
                )
                if not pool:
                    continue
                sac_i = min(pool, key=_sac_keep_val)
        else:
            pool = (
                [i for i in vis if i != copy_i and i not in play_s]
                or [i for i in vis if i != copy_i and i not in sc_s]
                or [i for i in vis if i != copy_i]
            )
            if not pool:
                continue
            sac_i = min(pool, key=_sac_keep_val)
        if q_held[copy_i] <= q_held[sac_i]:
            continue
        pair = [idxs[sac_i], idxs[copy_i]]
        if pair not in out:
            out.append(pair)
    return out


def decide_in_round_consumable_v4(state: GameState, ctx: Optional[Any] = None) -> Optional[ConsumableAction]:
    """Use or unblock-sell a held consumable during `SELECTING_HAND` via pure V4 Bellman evaluation.

    Combines:
      - `v_observatory` primary-hand Planet protection (never consumed unless immediate lethal or slot unblock wins).
      - Exact V4 stochastic branch expansion (`c_immolate` 4-branch, `c_sigil` 4-branch, `c_ouija` 13-branch,
        `c_judgement` 20-sample rarity-stratified).
      - `j_acrobat`/`j_dusk` final-hand wait, `c_justice` keep-baseline vs permanent deck-upgrade `pop_i` baseline,
        and `bl_ox` cash-wipe protection.
      - `V_cond` shadow-price awareness for Blue/Purple Seal, Sixth Sense, and Vagabond slot unblocking.
    """
    if not state.consumables:
        return None

    ctx = _ensure_ctx(ctx)
    is_term = _is_terminal_blind(state)
    sc: Dict[Any, Any] = {}
    n_c0 = len(state.consumables)
    rem = max(1.0, float(state.blind.chips_needed) - float(state.chips))
    imm_base, best_pi, best_sc_pi = best_hand_imm_score(state) if state.hand else (0.0, [], [])
    play_s = set(best_pi)
    ph, _ = infer_primary_hand(state) if state.hand else ("Pair", "Spades")

    has_chicot = state.has_joker("j_chicot")
    is_ox = (
        state.effective_blind_active()
        and (not has_chicot)
        and (state.blind.key == "bl_ox" or state.blind.name == "The Ox")
    )
    has_cash_sc = state.has_joker("j_bull") or state.has_joker("j_bootstraps")
    has_bb = state.has_joker("j_blackboard")
    has_obs = state.has_voucher("v_observatory")
    full_c = n_c0 >= int(state.consumable_slots)

    has_blue = bool(state.hand) and any(
        cd.seal == "Blue" and not cd.debuff and hi not in play_s for hi, cd in enumerate(state.hand)
    )
    blue_pi = best_pi
    if (not is_term) and full_c and (imm_base >= rem) and (not has_blue) and state.hand:
        has_blue, blue_pi = _has_lethal_blue_hold(state, rem, imm_base=imm_base, best_pi=best_pi)
    blue_unb = (not is_term) and full_c and (imm_base >= rem) and has_blue
    purp_unb = full_c and int(state.discards_left) > 0 and any(
        cd.seal == "Purple" and not cd.debuff for cd in state.hand
    )
    sixth_unb = (
        full_c
        and int(state.hands_played) == 0
        and state.has_joker("j_sixth_sense")
        and any(not cd.is_stone and not cd.hidden and int(cd.rank_id or 0) == 6 for cd in state.hand)
    )
    vag_unb = full_c and state.has_joker("j_vagabond") and int(state.money) <= 4
    has_cf = state.has_joker("j_campfire")
    non_cf_gen = "blue" if blue_unb else ("sixth" if sixth_unb else ("purp" if purp_unb else ("vag" if vag_unb else "")))

    blue_ps = set(blue_pi)
    bp_hn = (
        score_hand(
            state,
            [state.hand[p] for p in blue_pi],
            [state.hand[p] for p in range(len(state.hand)) if p not in blue_ps],
            state.jokers,
        ).hand_name
        if (blue_unb and blue_pi)
        else ph
    ) or ph
    n_mime = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_mime") if blue_unb else 0

    # Compute/fetch cached blind shadow prices when slot-unblocking is active (1 batched call per blind).
    sp_table: Optional[ShadowPriceTable] = (
        compute_blind_shadow_prices(state, ctx) if (non_cf_gen and not is_term) else None
    )

    flat: List[GameState] = [state]
    # (i, c, br_entries, keep, pop_i, imm_nxt, all_br_lethal, is_stoch_hand, unb_u, is_obs_prim, act)
    cands: List[
        Tuple[int, Any, Tuple[Tuple[float, int, float], ...], bool, int, float, bool, bool, bool, bool, ConsumableAction]
    ] = []
    # (i, c, si, sp_dv_sell, hb_is, cf_only, is_obs_prim, act)
    sell_cands: List[Tuple[int, Any, int, float, Tuple[int, ...], bool, bool, ConsumableAction]] = []

    for i, c in enumerate(state.consumables):
        is_obs_prim = bool(has_obs and c.set == "Planet" and PLANET_HAND_MAP.get(c.key) == ph)

        if (c.can_use or state.state_name == "SELECTING_HAND") and not (c.key == "c_immolate" and len(state.hand) <= 5):
            need_t = int(c.max_highlighted or 0) > 0 or c.key in _TARGET_KEYS
            keep = bool(_can_hold_targetless(state, c.key, c.set) or c.key == "c_justice" or is_obs_prim)
            pop_i = 0
            target_opts = (
                pick_in_round_targets(state, c.key, best_pi, best_sc_pi, imm_base, rem) if need_t else [None]
            )
            if c.key == "c_death" and state.hand:
                for extra_t in _extra_death_held_targets(state, best_pi, best_sc_pi, is_term):
                    if extra_t not in target_opts:
                        target_opts.append(extra_t)
            for targets in target_opts:
                if need_t and not targets:
                    continue
                if c.key == "c_hanged_man" and targets and len(state.hand) <= len(targets):
                    continue
                nxt = apply_use_held_consumable(state, i, targets)
                if nxt is None:
                    continue

                # Exact V4 branch expansion (4-branch Immolate, 4/13 uniform Sigil/Ouija, 20-sample Judgement).
                spawned_k = max(0, len(nxt.consumables) - (n_c0 - 1))
                brs = expand_consumable_eval_branches_v4(
                    state,
                    c.key,
                    nxt,
                    spawned_k=spawned_k,
                    judgement_samples=20,
                )
                if not brs:
                    continue

                # Compute immediate post-use hand score accurately (across all branches for stochastic hand spectrals).
                is_stoch_hand = bool(c.key in _STOCHASTIC_HAND_CONS or (len(brs) > 1 and c.key in _HAND_ONLY_KEYS))
                if is_stoch_hand and state.hand:
                    br_imms = [best_hand_imm_score(sb)[0] if sb.hand else 0.0 for _, sb in brs]
                    imm_nxt = sum(w * im for (w, _), im in zip(brs, br_imms))
                    all_br_lethal = all(im >= rem for im in br_imms)
                elif (
                    c.key in _HAND_ONLY_KEYS
                    or is_obs_prim
                    or (c.key in ("c_hermit", "c_temperance") and has_cash_sc)
                ) and nxt.hand:
                    imm_nxt = best_hand_imm_score(nxt)[0]
                    all_br_lethal = imm_nxt >= rem
                else:
                    imm_nxt = 0.0
                    all_br_lethal = False

                # The Ox cash-wipe protection: never generate cash before The Ox wipes it unless flipping immediate lethal.
                if is_ox and c.key in ("c_hermit", "c_temperance", "c_immolate") and not (
                    imm_base < rem and all_br_lethal
                ):
                    continue

                # Blackboard protection: do not turn a red card Steel unless flipping immediate lethal or slots full.
                if (
                    c.key == "c_chariot"
                    and has_bb
                    and targets
                    and state.hand
                    and not (imm_base < rem and imm_nxt >= rem)
                    and not full_c
                ):
                    tc = next((x for pos, x in enumerate(state.hand, 1) if _idx1(x, pos) == targets[0]), None)
                    if tc is not None and not tc.is_stone and not tc.is_wild and tc.suit in ("Hearts", "Diamonds"):
                        continue

                # Per-branch slot-unblock survival check (free slot AND generator survived on branch `sb`).
                br_unb_ok = [
                    bool(non_cf_gen) and c.edition != "negative" and _branch_unblock_eligible(sb, non_cf_gen, rem)
                    for _, sb in brs
                ]
                unb_u = any(br_unb_ok) and (not (is_obs_prim and non_cf_gen == "blue") or all(br_unb_ok))

                # Observatory protection: never consume a primary-hand Planet held for 1.5x Observatory
                # unless immediate lethal flip (gated on danger after p_b eval) or slot unblock is active!
                obs_lethal_flip = is_obs_prim and (imm_base < rem and imm_nxt >= rem)
                if is_obs_prim and not obs_lethal_flip and not unb_u:
                    continue

                br_entries: List[Tuple[float, int, float]] = []
                for (w, sb), ok_b in zip(brs, br_unb_ok):
                    sp_dv_b = 0.0
                    if unb_u and ok_b:
                        sb_sp, applied = _unblock_spawn_v4(sb, non_cf_gen, bp_hn, n_mime)
                        if not applied:
                            sp_dv_b = _shadow_unblock_dv(sp_table, sb, non_cf_gen, bp_hn, n_mime)
                        sb = sb_sp
                    br_entries.append((w, len(flat), sp_dv_b))
                    flat.append(sb)

                if not pop_i and not unb_u and not keep:
                    pop_i = len(flat)
                    flat.append(_pop_consumable(state, i)[1])

                cands.append(
                    (
                        i,
                        c,
                        tuple(br_entries),
                        keep,
                        pop_i,
                        imm_nxt,
                        all_br_lethal,
                        is_stoch_hand,
                        unb_u,
                        is_obs_prim,
                        ConsumableAction("use", _idx1(c, i + 1), targets or None, f"use {c.key}"),
                    )
                )

        # Unblock-sell / Campfire-sell candidate
        if (non_cf_gen or has_cf) and c.edition != "negative":
            sc_c = int(c.sell_cost) if int(c.sell_cost) > 0 else max(1, int(c.cost) // 2)
            vag_ok = (non_cf_gen != "vag") or (int(state.money) + sc_c <= 4)
            cf_only = not (non_cf_gen and vag_ok)
            # Never sell an Observatory-protected primary Planet solely for Campfire +0.25x.
            if is_obs_prim and cf_only:
                continue
            if (non_cf_gen and vag_ok) or has_cf:
                s_sell = apply_sell_consumable(state, i)
                if s_sell is not None:
                    # If selling an Observatory primary Planet for Blue Seal unblock, ensure we still clear this hand!
                    if is_obs_prim and non_cf_gen == "blue" and s_sell.hand and best_hand_imm_score(s_sell)[0] < rem:
                        continue
                    si = len(flat)
                    sp_dv_sell = 0.0
                    if cf_only or not _branch_unblock_eligible(s_sell, non_cf_gen, rem):
                        flat.append(s_sell)
                    else:
                        s_sp, applied = _unblock_spawn_v4(s_sell, non_cf_gen, bp_hn, n_mime)
                        if not applied:
                            sp_dv_sell = _shadow_unblock_dv(sp_table, s_sell, non_cf_gen, bp_hn, n_mime)
                        flat.append(s_sp)

                    hb_is: List[int] = [0]
                    if c.key in _HAND_ONLY_KEYS and c.key not in _STOCHASTIC_HAND_CONS:
                        s_pop = _pop_consumable(state, i)[1]
                        pv = apply_hand_tarot_preview(s_pop, c.key, c.set)
                        if pv is not None:
                            hb_is.append(len(flat))
                            flat.append(pv)
                        if c.key in ("c_death", "c_cryptid"):
                            pv2 = apply_hand_tarot_preview(s_pop, "c_chariot", "Tarot")
                            if pv2 is not None:
                                hb_is.append(len(flat))
                                flat.append(pv2)
                    sell_cands.append(
                        (
                            i,
                            c,
                            si,
                            sp_dv_sell,
                            tuple(hb_is),
                            cf_only,
                            is_obs_prim,
                            ConsumableAction("sell", _idx1(c, i + 1), reason=f"sell {c.key} unblock"),
                        )
                    )

    if not cands and not sell_cands:
        return None

    n_eff = _n_eff_for_base(state, ctx)
    jv, vc, combs = _eval_j_states_v4(flat, ctx, n_eff, probe_cons=True, sig_cache=sc)
    p_eff = [max(float(c.p_next), float(j)) for j, c in zip(jv, combs)]

    p_b = float(combs[0].p_next)
    has_fin_amp = int(state.hands_left) > 1 and (state.has_joker("j_acrobat") or state.has_joker("j_dusk"))
    j_hold_fin = 0.0
    if has_fin_amp and any(
        keep and c.key in _HAND_ONLY_KEYS and c.key != "c_chariot" and not all_br_lethal and not unb_u
        for _, c, _, keep, _, _, all_br_lethal, _, unb_u, _, _ in cands
    ):
        c_hf = evaluate_combat(
            state,
            n_samples=n_eff,
            cache=_get_combat_cache(ctx),
            need_clean=(not is_term),
            sig_cache=sc,
            probe_next=False,
        )
        if is_term:
            j_hold_fin = _terminal_j(c_hf)
        else:
            j0_hf = float(c_hf.p_next) * float(vc[0])
            j_hold_fin = j0_hf if j0_hf >= 1e-4 else j0_hf + _prog_tb(c_hf, 0.5) * (1.0 - 1e4 * j0_hf)
    best_g = 0.0
    best_act: Optional[ConsumableAction] = None

    def _branch_j_with_sp(idx_b: int, sp_dv_b: float) -> float:
        base_j = float(jv[idx_b])
        if sp_dv_b <= 0.0:
            return base_j
        sp_j = float(combs[idx_b].p_next) * min(1.0, float(vc[idx_b]) + sp_dv_b)
        return max(base_j, sp_j)

    in_danger = (p_b < 0.96) or (int(state.hands_left) == 1 and int(state.discards_left) == 0) or (bool(state.blind.boss) and p_b < 0.995)
    wait_skipped: set[int] = set()

    for i, c, br, keep, pop_i, imm_nxt, all_br_lethal, is_stoch_hand, unb_u, is_obs_prim, act in cands:
        if (
            (not is_term)
            and c.key in _TARGET_KEYS
            and should_hold_in_round_tarot(
                state, c.key, act.targets or (), best_pi, best_sc_pi, imm_base, imm_nxt, rem, p_b
            )
        ):
            wait_skipped.add(i)
            continue
        # Never burn a 1.5x Observatory primary Planet on a safe multi-hand blind unless slot unblock is active!
        if is_obs_prim and not unb_u and not in_danger:
            continue

        if c.key in ("c_ankh", "c_hex"):
            jc_v = _ha_val([(w, _branch_j_with_sp(k, sp_dv), p_eff[k]) for w, k, sp_dv in br], p_eff[0])
        else:
            jc_v = float(sum(w * _branch_j_with_sp(k, sp_dv) for w, k, sp_dv in br))

        jb = float(jv[0]) if (unb_u or keep) else float(jv[pop_i])
        if (
            has_fin_amp
            and keep
            and c.key in _HAND_ONLY_KEYS
            and c.key != "c_chariot"
            and not all_br_lethal
            and not unb_u
        ):
            jb = max(jb, j_hold_fin)

        if (
            c.key in _HAND_ONLY_KEYS
            or is_obs_prim
            or (c.key in ("c_hermit", "c_temperance") and has_cash_sc)
        ) and state.hand:
            needs_danger_guard = (c.key in ("c_justice", "c_ouija", "c_immolate")) or is_obs_prim
            if imm_base < rem and all_br_lethal and ((not needs_danger_guard) or in_danger):
                jc_v = max(
                    jc_v,
                    min(1.0, max(jc_v, jb) * (1.0 / max(0.05, p_b))),
                    jb + max(1e-3, 0.02 * (1.0 - p_b) + 0.005),
                )
            elif (
                not is_stoch_hand
                and not is_obs_prim
                and imm_nxt > imm_base * 1.10
                and (
                    (int(state.hands_left) == 1 and int(state.discards_left) == 0)
                    or (p_b < 0.90 and not (has_fin_amp and c.key in _HAND_ONLY_KEYS and c.key != "c_chariot"))
                )
            ):
                jc_v = min(
                    1.0,
                    jc_v
                    * max(
                        1.0,
                        (1.0 if imm_nxt >= rem else min(0.95, p_b + 0.5 * (imm_nxt - imm_base) / rem))
                        / max(0.05, p_b),
                    ),
                )

        g = jc_v - jb
        if g > max(best_g, _bellman_eps(jb, term=is_term)):
            best_g = g
            best_act = act

    for i, c, si, sp_dv_sell, hb_is, cf_only, is_obs_prim, act in sell_cands:
        if (cf_only and p_b >= 0.90) or ((not cf_only) and i in wait_skipped):
            continue
        j_sell = _branch_j_with_sp(si, sp_dv_sell)
        jb = max(float(jv[bi]) for bi in hb_is)
        g = j_sell - jb
        if g > max(best_g, _bellman_eps(jb, term=is_term)):
            best_g = g
            best_act = act

    return best_act
