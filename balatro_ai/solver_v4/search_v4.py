"""V4 Exact-Chance + V_shop + Dueling Q_theta Multi-Step Policy-Guided Tree Search for Balatro."""
from __future__ import annotations

import copy
import inspect
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from balatro_ai.engine.cards import GameState, ShopItem
from balatro_ai.sim.catalog import BOOSTERS
from balatro_ai.solver_v2.fast_sim import CombatStats, _build_cache_key, evaluate_combat, next_blind_info, remaining_horizon
from balatro_ai.solver_v2.semantics import PLANET_HAND_MAP, effective_interest_cap, infer_primary_hand
from balatro_ai.solver_v2.transitions import (
    _FOOL_STRONG_LAST,
    _HAND_ONLY_KEYS,
    _TAG_JOKERS,
    _TAG_PACKS,
    _TAROT_HIGHLIGHT,
    BlindDecision,
    ConsumableAction,
    ShopDecision,
    _alt_boss_pool,
    _can_hold_targetless,
    _can_reroll_boss,
    _card_key,
    _count_rolls,
    _disc,
    _disc_pct,
    _idx1,
    _item_key,
    _make_cons_card,
    _orbital_skip_states,
    _pop_consumable,
    _preview_boss_reroll_future,
    _remove_shop_item,
    _rr_params,
    _sold_bases,
    _state_sig,
    _step_rr,
    _tag_boss_states,
    apply_boss_reroll,
    apply_buy_and_use_consumable,
    apply_buy_joker,
    apply_buy_playing_card,
    apply_buy_voucher,
    apply_hold_consumable,
    apply_pack_card,
    apply_pack_skip,
    apply_perkeo_shop_exit,
    apply_sell_consumable,
    apply_sell_joker,
    apply_skip_blind,
    apply_use_held_consumable,
    expand_consumable_eval_branches,
    expand_hand_preview_branches,
    expand_sell_joker_branches,
    is_legal_payment,
    sample_booster_outcomes,
    sample_shop_refreshes,
    sample_tag_jokers,
    sample_tag_voucher_states,
    sample_top_up_states,
)
from balatro_ai.solver_v2.value_model import BalatroValueNet, BootstrapValueV0
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    ACT_TYPE_MAP,
    A_MAX_V4,
    DEC_CTX_V4,
    ActionSlot,
    _has_unused_boss_reroll_voucher,
    _mk_swap_dec,
    detect_phase,
    encode_decision_and_actions_v4,
    enumerate_macro_actions_v4,
    find_exit_slot_idx,
)
from balatro_ai.solver_v4.bellman_combat import (
    choose_luchador_sell_v4,
    choose_verdant_leaf_sell_v4,
    compute_blind_shadow_prices,
    decide_in_round_consumable_v4,
)
from balatro_ai.solver_v4.physics import (
    _count_live_key_invariant,
    apply_blind_win_transition_v4,
    expand_consumable_eval_branches_v4,
    expand_immolate_branches,
    expand_judgement_stratified,
    expand_sigil_ouija_uniform,
    expected_liquid_cash_per_round,
    expected_sell_value_appreciation_per_round,
    observatory_xmult,
    ox_wipes_cash_v4,
    temperance_payout_v4,
)

ActionSlotV4 = ActionSlot
_HAS_FOR_ENC_ONLY: bool = "for_encoding_only" in inspect.signature(enumerate_macro_actions_v4).parameters
_HAS_BCK_NSAMPLES: bool = "n_samples" in inspect.signature(_build_cache_key).parameters
_BrList = List[Tuple[float, GameState]]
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
    _AT_BUY_JOKER,
    _AT_SWAP_JOKER,
    _AT_BUY_USE_CONS,
    _AT_HOLD_CONS,
    _AT_BUY_PCARD,
})
_COMBAT_HOLD_CONS = frozenset({"c_justice", "c_chariot"})
_SPAWN_J_KEYS = frozenset({"c_judgement", "c_wraith", "c_soul"})
_V_POOL_MOD = frozenset({"v_telescope", "v_omen_globe", "v_hone", "v_glow_up"})
_V_RR_MOD = frozenset({
    "v_overstock_norm",
    "v_overstock_plus",
    "v_reroll_surplus",
    "v_reroll_glut",
    "v_hone",
    "v_glow_up",
})
_V_PACK_SPEC = (
    frozenset({
        "v_clearance_sale",
        "v_liquidation",
        "v_antimatter",
        "v_crystal_ball",
        "v_telescope",
        "v_omen_globe",
    })
    | _V_RR_MOD
)
_RR_VOUCH_MOD = _V_RR_MOD | frozenset({
    "v_tarot_merchant",
    "v_tarot_tycoon",
    "v_planet_merchant",
    "v_planet_tycoon",
    "v_magic_trick",
    "v_illusion",
})
_EDITION_TARGET_PACK_CONS = frozenset({"c_ectoplasm", "c_wheel_of_fortune"})


# ---------------------------------------------------------------------------
# 1. Public Dataclasses & Context Lifecycle
# ---------------------------------------------------------------------------


@dataclass
class V4SearchResult:
    """Root search telemetry & action-value targets for V4 self-play RL and counterfactual forks."""

    phase: str
    chosen_slot_idx: int
    decision: Any
    slots: List[ActionSlotV4]
    dec_ctx: np.ndarray
    act_ints: np.ndarray
    act_nums: np.ndarray
    q_tree: np.ndarray
    q_neural: np.ndarray
    q_blend: np.ndarray
    log_pi_old: np.ndarray
    pi_search: np.ndarray
    v_fast: float
    v_shop: float
    v_search: float


@dataclass
class V4SolverContext:
    """V4 search context (duck-type compatible with V2/V3 contexts; never caches stale `dc_sig`)."""

    model: Any = field(default_factory=BootstrapValueV0)
    n_sim_samples: int = 16
    booster_draws: int = 16
    reroll_draws: int = 20
    q_weight: float = 0.25
    pol_weight: float = 0.015
    v_shop_leaf_weight: float = 0.50
    q_temp: float = 0.015
    depth2_k: int = 10
    depth3_k: int = 4
    eval_mode: bool = True
    rng: Optional[Any] = None
    on_root_result: Optional[Callable[[V4SearchResult, GameState], None]] = None
    last_result: Optional[V4SearchResult] = None
    combat_cache: Dict[Any, CombatStats] = field(default_factory=dict)
    # V2 duck-typing compatibility fields
    temperature: float = 0.0
    explore_margin: float = 0.08
    early_perturb_prob: float = 0.0
    # Shop & shadow-price tracking (fresh local `dc_sig={}` per search call!)
    _shop_id: Tuple[int, int] = (-1, -1)
    _shop_bought_cons: Dict[str, int] = field(default_factory=dict)
    _shop_rem_boosters: Tuple[ShopItem, ...] = ()
    _shop_rem_jokers: Tuple[ShopItem, ...] = ()
    _shop_rem_vouchers: Tuple[ShopItem, ...] = ()
    _rr_counter: int = 0
    _shadow_cache: Dict[Any, Any] = field(default_factory=dict)

    @property
    def shadow_price_cache(self) -> Dict[Any, Any]:
        return self._shadow_cache

    @property
    def _shadow_price_cache(self) -> Dict[Any, Any]:
        return self._shadow_cache


@dataclass
class _ShopCandV4:
    j_val: float
    decision: ShopDecision
    non_persistent: bool
    allow_explore: bool
    state: Optional[GameState] = None
    hold_pen: float = 0.0
    unlock_floor: float = -1.0
    grounded_j_val: float = -1.0

    def __post_init__(self) -> None:
        if self.grounded_j_val < 0.0:
            self.grounded_j_val = float(self.j_val)


def _ensure_ctx(ctx: Optional[V4SolverContext]) -> V4SolverContext:
    return ctx if ctx is not None else V4SolverContext()


def _shop_sid(s: GameState) -> Tuple[int, int]:
    return (0, int(s.round)) if int(s.round) > 0 else (int(s.ante), 0)


def _reset_shop_ctx(ctx: V4SolverContext) -> None:
    ctx._shop_id = (-1, -1)
    ctx._shop_rem_boosters = ()
    ctx._shop_rem_jokers = ()
    ctx._shop_rem_vouchers = ()
    ctx._shop_bought_cons.clear()
    ctx._rr_counter = 0


def _sync_shop_ctx(state: GameState, ctx: V4SolverContext) -> Dict[str, int]:
    sid = _shop_sid(state)
    if ctx._shop_id != sid:
        _reset_shop_ctx(ctx)
        ctx._shop_id = sid
    out = dict(ctx._shop_bought_cons)
    if isinstance(state.raw, dict) and isinstance(rc := state.raw.get("_shop_bought_cons"), dict):
        for k, v in rc.items():
            out[str(k)] = max(out.get(str(k), 0), int(v))
    return out


# ---------------------------------------------------------------------------
# 2. Pure Numeric, Physics & Model Scoring Helpers
# ---------------------------------------------------------------------------


def _eps(j: float, term: bool = False, cap: float = 1e-4) -> float:
    return 1e-7 if term else max(1e-7, min(cap, 0.05 * max(0.0, float(j))))


def _prog_tb(c: CombatStats, sc: float = 1.0) -> float:
    tgt = max(1.0, float(c.next_target))
    return (
        5e-6 * (1.0 + math.tanh(sc * math.log(max(1.0, float(c.q25_next)) / tgt)))
        + 5e-7 * (1.0 + math.tanh(sc * math.log(max(1.0, float(c.mean_next)) / tgt)))
    )


def _terminal_j_fight(c: CombatStats) -> float:
    return float(c.p_next) + _prog_tb(c, 1.0)


def _n_eff_for_base(s: GameState, ctx: Any, sig_cache: Optional[Dict[Any, Any]] = None) -> int:
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    n_eff = max(1, int(getattr(ctx, "n_sim_samples", 16) or 16))
    if remaining_horizon(s)[0] == 0:
        return max(n_eff, 20 if fast else 32)
    if not fast and n_eff < 24:
        c0 = evaluate_combat(s, n_samples=n_eff, cache=getattr(ctx, "combat_cache", None), sig_cache=sig_cache)
        if 0.05 < float(c0.p_next) < 0.95:
            return 24
    return n_eff


def _has_active_perkeo(s: GameState) -> bool:
    return any(not j.debuff and not j.hidden and j.key == "j_perkeo" for j in s.jokers)


def _spawn_n(st: GameState, key: str, delta: int = 0) -> int:
    if key in _SPAWN_J_KEYS or (key == "c_fool" and st.last_tarot_planet in _SPAWN_J_KEYS):
        return max(0, len(st.jokers) + delta)
    return -1


def _probe_chariot(s: GameState) -> GameState:
    if not any(c.key == "c_chariot" and c.name != "__probe__" for c in s.consumables):
        return s
    sc = copy.copy(s)
    sc.consumables = [copy.copy(c) for c in s.consumables]
    for c in sc.consumables:
        if c.key == "c_chariot":
            c.name = "__probe__"
    return sc


def _is_ha_slot(sl: ActionSlotV4) -> bool:
    meta = sl.meta
    if "item" in meta and getattr(meta["item"], "key", "") in ("c_ankh", "c_hex"):
        return True
    if "cons" in meta and getattr(meta["cons"], "key", "") in ("c_ankh", "c_hex"):
        return True
    if "pack_card" in meta and str(meta["pack_card"].get("key") or "") in ("c_ankh", "c_hex"):
        return True
    return False


def _masked_softmax(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    pi = np.zeros(A_MAX_V4, dtype=np.float32)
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
    out = np.full(A_MAX_V4, _MASK_NEG, dtype=np.float32)
    idx = np.flatnonzero(legal_mask)
    if idx.size == 0:
        return out
    vals = logits[idx].astype(np.float64)
    m = float(np.max(vals))
    shifted = vals - m
    lse = math.log(float(np.sum(np.exp(shifted))))
    out[idx] = (shifted - lse).astype(np.float32)
    return out


def _sample_gumbel(n: int, ctx: V4SolverContext) -> np.ndarray:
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


def _boss_rr_min_cash_v4(s: GameState, slot: str, hands_saved: float) -> int:
    """Minimum current cash needed so `s` reaches BLIND_SELECT(Boss) with >= `$10` using true liquid cash."""
    if slot == "Boss":
        return 10 + int(s.bankrupt_at)
    hs = max(0.0, float(hands_saved) - 0.5)
    lo = int(s.bankrupt_at)
    hi = 10 + 3 * sum(1 for j in s.jokers if j.rental) * (2 if slot == "Small" else 1)
    while lo < hi:
        mid = (lo + hi) // 2
        st = copy.copy(s)
        st.money = mid
        m = mid + int(round(expected_liquid_cash_per_round(st, slot=slot, hands_saved=hs)))
        if slot == "Small":
            st2 = copy.copy(s)
            st2.money = m
            m += int(round(expected_liquid_cash_per_round(st2, slot="Big", hands_saved=hs)))
        if m - 10 >= int(s.bankrupt_at):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _boss_rr_feasible_v4(s: GameState, slot: str, hands_saved: float) -> bool:
    return _has_unused_boss_reroll_voucher(s) and int(s.money) >= _boss_rr_min_cash_v4(s, slot, hands_saved)


def _rr_p_v4(
    s: GameState,
    dev_r: int,
    next_em: bool,
    boss_em: bool,
    rr_a: bool,
    slot: str,
    hs: float = 0.0,
    p_boss: float = 1.0,
) -> Tuple[int, int, int]:
    rm, res, mk = _rr_params(s, dev_r, next_em, boss_em, rr_a and slot == "Boss", slot)
    is_a8b = int(s.ante) >= 8 and slot == "Boss"
    if rr_a and slot != "Boss":
        res = max(res, _boss_rr_min_cash_v4(s, slot, hs) - (int(s.bankrupt_at) if (next_em or is_a8b) else 0) + 4)
    elif p_boss < 0.50 and _boss_rr_feasible_v4(s, slot, hs):
        min_c = _boss_rr_min_cash_v4(s, slot, hs) - (int(s.bankrupt_at) if (next_em or is_a8b) else 0)
        res = max(res, min_c)
    return rm, res, mk


def _retcon_k_val(
    vals: Sequence[float],
    s: GameState,
    ctx: Optional[Any] = None,
    sc: Optional[Dict[Any, Any]] = None,
    *,
    is_prob: bool = False,
) -> float:
    """Optimal-stopping expected value for Boss reroll (`v_directors_cut`/`v_retcon`), deducting `$10` per extra roll."""
    if not vals:
        return 0.0
    n = float(len(vals))
    if "v_retcon" not in s.vouchers or len(vals) < 2:
        return float(sum(vals) / n)
    k_extra = min(3, max(1, (int(s.money) - int(s.bankrupt_at)) // 10)) - 1
    if k_extra <= 0:
        return float(sum(vals) / n)
    if is_prob:
        v = sum(vals) / n
        for _ in range(k_extra):
            v = sum(max(x, v) for x in vals) / n
        return float(v)

    dev_r = remaining_horizon(s)[0]
    has_cash_scaler = s.has_joker("j_bull") or s.has_joker("j_bootstraps")
    if dev_r <= 0 and not has_cash_scaler:
        step_pens = [0.0] * k_extra
    else:
        st_chain: List[GameState] = []
        for step in range(1, k_extra + 2):
            sm = copy.copy(s)
            sm.money = int(s.money) - 10 * step
            st_chain.append(sm)
        vf_chain = _m_fast_v4(ctx if ctx is not None else V4SolverContext(model=BootstrapValueV0()), st_chain, sc)
        step_pens = [max(0.0, float(vf_chain[idx]) - float(vf_chain[idx + 1])) for idx in range(k_extra)]

    v = sum(vals) / n
    for idx in range(k_extra - 1, -1, -1):
        cont = max(0.0, v - step_pens[idx])
        v = sum(max(x, cont) for x in vals) / n
    return float(v)


def _m_fast_v4(ctx: Any, states: Sequence[GameState], dc: Optional[Dict[Any, Any]] = None) -> List[float]:
    if not states:
        return []
    model = getattr(ctx, "model", None) or BootstrapValueV0()
    if type(model) is BootstrapValueV0 and dc is not None:
        raw = model._score_fast_c(states, dc.setdefault("_vm", tuple({} for _ in range(10))))
        return [float(x) for x in raw]
    raw = model.score_fast(states)
    return [float(x) if math.isfinite(float(x)) else 0.0 for x in raw]


def _sf_batch_v4(
    ctx: Any,
    pairs: Sequence[Tuple[GameState, CombatStats]],
    sc: Optional[Dict[Any, Any]] = None,
) -> List[float]:
    if not pairs:
        return []
    model = getattr(ctx, "model", None) or BootstrapValueV0()
    if type(model) is BootstrapValueV0 and sc is not None:
        raw = model._score_full_c(pairs, sc.setdefault("_vm", tuple({} for _ in range(10))))
        return [float(x) for x in raw]
    sf = getattr(model, "score_full", None)
    if callable(sf):
        try:
            raw = sf(pairs)
            return [max(0.0, min(1.0, float(x))) if math.isfinite(float(x)) else 0.0 for x in raw]
        except NotImplementedError:
            pass
    raw = model.score_fast([s for s, _ in pairs])
    return [max(0.0, min(1.0, float(x))) if math.isfinite(float(x)) else 0.0 for x in raw]


def _boss_emerg_rr_thr(ante: int, slot: str) -> float:
    return 0.95 if ante >= 8 else (0.75 if (ante >= 4 and slot == "Big") else (0.60 if (ante >= 5 and slot == "Small") else 0.0))


def _boss_emerg_sim_thr(ante: int, slot: str) -> float:
    return 0.95 if ante >= 8 else (0.35 if (ante >= 4 and slot == "Big") else 0.0)


def _eff_p(
    states: Sequence[GameState],
    jv: Sequence[float],
    combs: Sequence[CombatStats],
    sc: Dict[Any, Any],
    include_boss: bool = False,
) -> List[float]:
    if include_boss:
        rr_b = sc.get("_rr_big") or {}
        return [
            max(
                min(float(c.p_next), float(c.p_boss)),
                float(j),
                rr_b.get(_state_sig(s, sc), 0.0) if rr_b else 0.0,
            )
            for s, j, c in zip(states, jv, combs)
        ]
    rr = sc.get("_rr") or {}
    return [
        max(float(c.p_next), float(j), rr.get(_state_sig(s, sc), (0.0, ""))[0] if rr else 0.0)
        for s, j, c in zip(states, jv, combs)
    ]


def _same_ante_p_eff_v4(
    c_state: GameState,
    ref_state: GameState,
    n_eff: int,
    ctx: V4SolverContext,
    sc: Dict[Any, Any],
    use_boss_pe: bool,
    base_pe: float,
) -> float:
    """Evaluate an ante-rewound child on `ref_state`'s Ante so `v_hieroglyph`/`v_petroglyph` never inflate `p_eff_shop`."""
    s_sa = copy.copy(c_state)
    s_sa.ante = int(ref_state.ante)
    s_sa.blind_choices = ref_state.blind_choices
    c_sa = evaluate_combat(s_sa, n_samples=n_eff, cache=ctx.combat_cache, need_clean=False, sig_cache=sc)
    pe_sa = min(float(c_sa.p_next), float(c_sa.p_boss)) if use_boss_pe else float(c_sa.p_next)
    return min(pe_sa, float(base_pe))


def _ha_val(wjp: Sequence[Tuple[float, float, float]], p_stay: float) -> float:
    m = sum(w * v for w, v, _ in wjp)
    if len(wjp) <= 1 or p_stay < 0.15:
        return float(m)
    min_v = min(v for _, v, _ in wjp)
    if any(p < 0.35 * p_stay for _, _, p in wjp):
        return float(0.25 * m + 0.75 * min_v)
    return float(0.5 * m + 0.5 * min_v)


def _val_xfer(anchor: float, base_s: float, v_exp: float) -> float:
    return max(0.0, min(1.0, float(anchor) + (float(v_exp) - float(base_s))))


def _br_val(br: Sequence[Tuple[Any, ...]], vals: Sequence[float]) -> float:
    if not br:
        return 0.0
    if len(br) == 1:
        t = br[0]
        return float(max(vals[t[1]], vals[t[2]]) if len(t) == 3 else vals[t[1]])
    return float(sum(t[0] * (max(vals[t[1]], vals[t[2]]) if len(t) == 3 else vals[t[1]]) for t in br))


def _add_to(
    lst: List[GameState],
    sig_map: Dict[Tuple[Any, ...], int],
    st_cand: GameState,
    dc_sig: Dict[Any, Any],
) -> int:
    sig = _state_sig(st_cand, dc_sig)
    ex = sig_map.get(sig)
    if ex is not None:
        return ex
    idx = len(lst)
    sig_map[sig] = idx
    lst.append(st_cand)
    return idx


def _add_br(
    lst: List[GameState],
    sig_map: Dict[Tuple[Any, ...], int],
    brs: Sequence[Tuple[float, GameState]],
    dc_sig: Dict[Any, Any],
    n_j_spawn: int = -1,
) -> Tuple[Tuple[Any, ...], ...]:
    if n_j_spawn < 0:
        return tuple((w, _add_to(lst, sig_map, sb, dc_sig)) for w, sb in brs)
    out: List[Tuple[Any, ...]] = []
    for w, sb in brs:
        ki = _add_to(lst, sig_map, sb, dc_sig)
        if len(sb.jokers) > n_j_spawn and (ss := apply_sell_joker(sb, len(sb.jokers) - 1)) is not None:
            out.append((w, ki, _add_to(lst, sig_map, ss, dc_sig)))
        else:
            out.append((w, ki))
    return tuple(out)


def _exit_brs(brs: Sequence[Tuple[float, GameState]], check_pk: bool) -> _BrList:
    if not check_pk:
        return list(brs)
    return [
        (w * wp, sp)
        for w, sb in brs
        for wp, sp in (apply_perkeo_shop_exit(sb) if (_has_active_perkeo(sb) and sb.consumables) else ((1.0, sb),))
    ]


def _has_mid_shop_continuation(s: GameState) -> bool:
    """Return True iff shop state `s` still has at least one legal non-exit continuation action."""
    if any(v.key not in s.vouchers and is_legal_payment(s, v.cost) for v in s.shop_vouchers):
        return True
    if any(is_legal_payment(s, b.cost) for b in s.shop_boosters):
        return True
    full_j = len(s.jokers) >= int(s.joker_slots)
    has_sellable_j = any(not j.eternal and j.can_sell for j in s.jokers)
    has_open_cons = len(s.consumables) < int(s.consumable_slots)
    sold_b_cache: Optional[List[Tuple[int, GameState]]] = None

    def _get_sold_b() -> List[Tuple[int, GameState]]:
        nonlocal sold_b_cache
        if sold_b_cache is None:
            sold_b_cache = _sold_bases(s) if has_sellable_j else []
        return sold_b_cache

    for it in s.shop_jokers:
        can_pay = is_legal_payment(s, it.cost)
        if it.set == "Joker":
            if can_pay and ((not full_j) or (it.edition == "negative")):
                return True
            if has_sellable_j and any(is_legal_payment(bs, it.cost) for _, bs in _get_sold_b()):
                return True
        elif it.set in ("Tarot", "Planet", "Spectral"):
            if can_pay:
                if (it.edition == "negative") or has_open_cons:
                    return True
                if it.key not in _HAND_ONLY_KEYS and apply_buy_and_use_consumable(s, it) is not None:
                    return True
            elif has_sellable_j and it.key not in _HAND_ONLY_KEYS:
                if any(
                    is_legal_payment(bs, it.cost) and apply_buy_and_use_consumable(bs, it) is not None
                    for _, bs in _get_sold_b()
                ):
                    return True
        elif (it.set in ("Default", "Enhanced") or it.card is not None) and can_pay:
            return True
    rc = 0 if int(s.free_rerolls) > 0 else max(0, int(s.reroll_cost))
    if is_legal_payment(s, rc):
        hf = s.has_joker("j_flash")
        if rc == 0 or hf or s.has_joker("j_astronomer"):
            return True
        sr = _step_rr(s, hf)
        if is_legal_payment(sr, 1):
            return True
    for ci, c in enumerate(s.consumables):
        if int(c.min_highlighted or 0) == 0 and int(c.max_highlighted or 0) == 0 and c.key not in _HAND_ONLY_KEYS:
            if apply_use_held_consumable(s, ci) is not None:
                return True
    return False


def _score_v_shop_batch(
    states: Sequence[GameState],
    ctx: V4SolverContext,
    shop_steps: int = 1,
    combats: Optional[Sequence[Optional[CombatStats]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run ONE batched `score_policy_q_value` returning `(v_fast[B], v_shop[B])` for mid-shop states."""
    n = len(states)
    if n == 0:
        z = np.zeros((0,), dtype=np.float32)
        return z, z.copy()
    fn = getattr(ctx.model, "score_policy_q_value", None)
    if not callable(fn):
        vf = np.asarray(_m_fast_v4(ctx, states), dtype=np.float32)
        return vf, vf.copy()

    pass_combats: Optional[List[Optional[CombatStats]]] = None
    if combats is not None:
        if len(combats) != n:
            raise ValueError(f"combats length {len(combats)} != states length {n}")
        pass_combats = list(combats)

    dec_ctxs = np.zeros((n, DEC_CTX_V4), dtype=np.float32)
    act_ints = np.zeros((n, A_MAX_V4, ACT_INTS_V4), dtype=np.int32)
    act_nums = np.zeros((n, A_MAX_V4, ACT_NUMS_V4), dtype=np.float32)
    for i, st in enumerate(states):
        sl_i = (
            enumerate_macro_actions_v4(st, phase="SHOP", allow_sells=True, for_encoding_only=True)
            if _HAS_FOR_ENC_ONLY
            else enumerate_macro_actions_v4(st, phase="SHOP", allow_sells=True)
        )
        c_i = pass_combats[i] if pass_combats is not None else None
        dc_i, ai_i, an_i = encode_decision_and_actions_v4(st, sl_i, phase="SHOP", shop_steps=shop_steps, combat=c_i)
        dec_ctxs[i] = dc_i
        act_ints[i] = ai_i
        act_nums[i] = an_i
    _, _, vf_raw, vs_raw, _ = fn(states, dec_ctxs, act_ints, act_nums, combats=pass_combats)
    vf = np.clip(np.nan_to_num(np.asarray(vf_raw, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    vs = np.clip(np.nan_to_num(np.asarray(vs_raw, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return vf, vs


# ---------------------------------------------------------------------------
# 3. Core V4 Batched Value & Boss-Reroll Coupling Evaluators
# ---------------------------------------------------------------------------


def _eval_j_fight_batch_v4(
    states: Sequence[GameState],
    ctx: Any,
    n_eff: int,
    probe_cons: bool = False,
    sig_cache: Optional[Dict[Any, Any]] = None,
) -> Tuple[List[float], List[CombatStats]]:
    """Evaluate pure combat-fight values `p_next * V_cond(s)` for a batch of states in 1 model call."""
    if not states:
        return [], []
    sc = {} if sig_cache is None else sig_cache
    cc = getattr(ctx, "combat_cache", None)
    non_term = [i for i, s in enumerate(states) if not (int(s.ante) >= 8 and remaining_horizon(s)[0] == 0)]
    term_set = set(range(len(states))) - set(non_term)
    pkw = {"probe_next": True} if probe_cons else {}

    combats = [
        evaluate_combat(
            _probe_chariot(s) if probe_cons else s,
            n_samples=n_eff,
            cache=cc,
            need_clean=(i not in term_set),
            sig_cache=sc,
            **pkw,
        )
        for i, s in enumerate(states)
    ]
    j_vals = [_terminal_j_fight(combats[i]) if i in term_set else 0.0 for i in range(len(states))]
    if non_term:
        sf_pairs: List[Tuple[GameState, CombatStats]] = []
        for idx in non_term:
            s_i = states[idx]
            if int(s_i.money) > 0 and ox_wipes_cash_v4(s_i, next_blind_info(s_i)[0]):
                s_ox = copy.copy(s_i)
                s_ox.money = 0
                sf_pairs.append((s_ox, combats[idx]))
            else:
                sf_pairs.append((s_i, combats[idx]))
        v_conds = _sf_batch_v4(ctx, sf_pairs, sc)
        for idx, vc in zip(non_term, v_conds):
            j0 = float(combats[idx].p_next) * float(vc)
            j_vals[idx] = j0 if j0 >= 1e-4 else j0 + _prog_tb(combats[idx], 0.5) * (1.0 - 1e4 * j0)
    return j_vals, combats


def _eval_j_full_batch_v4(
    states: Sequence[GameState],
    ctx: Any,
    n_eff: int,
    probe_cons: bool = False,
    sig_cache: Optional[Dict[Any, Any]] = None,
    shop_batch: bool = False,
) -> Tuple[List[float], List[float], List[CombatStats]]:
    """Evaluate `(j_full, j_fights, combats)` with Unified `SHOP -> BLIND_SELECT` Boss-Reroll Coupling.

    When `v_directors_cut`/`v_retcon` is owned and `$10` is feasible for the next/upcoming Boss,
    evaluates `max(select_blind, reroll_boss)` cleanly so `$10` is natively reserved before lethal
    Bosses (e.g., `The Eye`) and never wasted on harmless Bosses.
    """
    sc = {} if sig_cache is None else sig_cache
    j_fights, combats = _eval_j_fight_batch_v4(states, ctx, n_eff, probe_cons=probe_cons, sig_cache=sc)
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    term_b = bool(states) and all(int(s.ante) >= 8 and remaining_horizon(s)[0] == 0 for s in states)
    single = (not shop_batch) and len(states) == 1
    rr_sims = n_eff if (term_b or single) else (min(6, n_eff) if fast else min(10, n_eff))

    j_full = list(j_fights)
    rr_uniq: List[GameState] = []
    rr_map: Dict[Tuple[Any, ...], int] = {}
    spans: List[Tuple[int, str, List[Tuple[int, str]]]] = []

    for i, (s, c) in enumerate(zip(states, combats)):
        if s.state_name == "SELECTING_HAND":
            continue
        sl_i, _, b_key, _, _ = next_blind_info(s)
        if not _boss_rr_feasible_v4(s, sl_i, c.hands_saved):
            continue
        if sl_i == "Boss":
            need_rr = float(c.p_next) < 0.97
        else:
            need_rr = bool(b_key) and (
                float(c.p_boss) < 0.90
                or (c.has_boss_counter and float(c.p_boss) < 0.95)
                or ((int(s.ante) >= 7 or b_key.startswith("bl_final_")) and float(c.p_boss) < 0.95)
            )
        if not need_rr:
            continue
        cap_s = (
            None
            if ((int(s.ante) >= 8 and remaining_horizon(s)[0] == 0) or (single and sl_i == "Boss"))
            else (3 if fast else 4)
        )
        idxs_i: List[Tuple[int, str]] = []
        for alt_b in _alt_boss_pool(s, b_key, cap=cap_s):
            sr = apply_boss_reroll(s, alt_b) if sl_i == "Boss" else _preview_boss_reroll_future(s, alt_b)
            if sr is not None:
                if sl_i != "Boss":
                    sr.blind = s.blind
                rk = (
                    _state_sig(sr, sc),
                    sr.state_name,
                    sr.deck,
                    int(sr.stake),
                    int(sr.jokers_purchased or 0),
                    int(sr.total_hands_played or 0),
                    int(sr.ecto_minus or 1),
                    int(sr.interest_cap or 25),
                    int(sr.interest_amount or 1),
                    tuple(j.can_sell for j in sr.jokers),
                    sr.blind.chips_needed,
                    sr.blind.only_hand,
                    tuple(
                        (k, v.get("state"), v.get("chips_needed"), v.get("tag_key"), v.get("orbital_hand"))
                        for k, v in sorted((sr.blind_choices or {}).items())
                        if isinstance(v, dict)
                    ),
                    tuple(
                        (c_h.rank_id, c_h.suit, c_h.enhancement, c_h.edition, c_h.seal, c_h.debuff, c_h.hidden)
                        for c_h in sr.hand
                    )
                    if sr.hand
                    else (),
                )
                u_idx = rr_map.get(rk)
                if u_idx is None:
                    u_idx = len(rr_uniq)
                    rr_map[rk] = u_idx
                    rr_uniq.append(sr)
                idxs_i.append((u_idx, alt_b))
        if idxs_i:
            spans.append((i, sl_i, idxs_i))

    if rr_uniq:
        eff_rr_sims = min(rr_sims, 4 if fast else 6) if any(sl != "Boss" for _, sl, _ in spans) else rr_sims
        rr_vals, rr_c = _eval_j_fight_batch_v4(rr_uniq, ctx, eff_rr_sims, probe_cons=probe_cons, sig_cache=sc)
        for i, sl_i, idxs_i in spans:
            if sl_i == "Boss":
                vals_i = [rr_vals[u] for u, _ in idxs_i]
            else:
                p_cur = float(combats[i].p_next)
                vals_i = [
                    (
                        0.0
                        if p_cur <= 1e-6
                        else (min(1.0, rr_vals[u] * (p_cur / float(rr_c[u].p_next))) if float(rr_c[u].p_next) > 1e-4 else rr_vals[u])
                    )
                    for u, _ in idxs_i
                ]
            j_full[i] = max(j_full[i], _retcon_k_val(vals_i, states[i], ctx=ctx, sc=sc))
            if sig_cache is not None and idxs_i:
                if sl_i == "Boss":
                    _, worst_b = min(idxs_i, key=lambda ub: (float(rr_c[ub[0]].p_next), float(rr_c[ub[0]].q25_next)))
                    sig_cache.setdefault("_rr", {})[_state_sig(states[i], sig_cache)] = (
                        sum(float(rr_c[u].p_next) for u, _ in idxs_i) / float(len(idxs_i)),
                        worst_b,
                    )
                else:
                    sig_cache.setdefault("_rr_big", {})[_state_sig(states[i], sig_cache)] = (
                        sum(min(float(rr_c[u].p_next), float(rr_c[u].p_boss)) for u, _ in idxs_i) / float(len(idxs_i))
                    )
    return j_full, j_fights, combats


# Public compatibility alias for Dagger ordering (`_make_v2_dagger_eval_fn`).
_eval_j_full_batch = _eval_j_full_batch_v4


def _screen_swap_bases_v4(
    state: GameState,
    ctx: V4SolverContext,
    bases: Sequence[Tuple[int, GameState]],
    k: int = 3,
    dc: Optional[Dict[Any, Any]] = None,
    term: bool = False,
) -> List[Tuple[int, GameState]]:
    if len(bases) <= k:
        return list(bases)
    ck = (id(state.jokers), int(state.joker_slots), k, term, tuple(vi for vi, _ in bases)) if dc is not None else None
    if ck is not None and (ce := dc.setdefault("_ssb", {}).get(ck)) is not None and ce[0] is state.jokers:
        return [bases[i] for i in ce[1]]
    if term:
        sc_list: List[Any] = [
            ((c := evaluate_combat(bs, n_samples=6, cache=ctx.combat_cache, need_clean=False, sig_cache=dc)).p_next, c.q25_next, c.mean_next)
            for _, bs in bases
        ]
    else:
        sc_list = _m_fast_v4(ctx, [bs for _, bs in bases], dc)
    keep = sorted(
        set(sorted(range(len(bases)), key=lambda i: sc_list[i], reverse=True)[:k])
        | {
            i
            for i, (vi, _) in enumerate(bases)
            if state.jokers[vi].debuff or state.jokers[vi].rental or state.jokers[vi].key == "j_diet_cola"
        }
    )
    if ck is not None:
        dc["_ssb"][ck] = (state.jokers, keep)
    return [bases[i] for i in keep]


def _synth_combat_key_v4(state: GameState, sc: Dict[Any, Any]) -> Tuple[Any, ...]:
    """Build exact n_samples-independent combat key reusing `evaluate_combat`'s `sig_cache` entries."""
    nb_c = sc.setdefault("_fs_nb", {})
    nb_k = (
        state.state_name,
        int(state.ante),
        int(state.stake),
        state.deck,
        state.blind_on_deck,
        id(state.blind),
        id(state.blind_choices),
        any(not j.hidden and not j.debuff and j.key == "j_chicot" for j in state.jokers),
    )
    nbe = nb_c.get(nb_k)
    if nbe is not None and nbe[0] is state.blind and nbe[1] is state.blind_choices:
        nb_res, bl_pk = nbe[2], nbe[3]
    else:
        nb_res = next_blind_info(state)
        bl_pk = (
            (state.blind.key, state.blind.name, str(state.blind.debuff.get("suit") or ""))
            if state.effective_blind_active()
            else None
        )
        nb_c[nb_k] = (state.blind, state.blind_choices, nb_res, bl_pk)
    next_slot, next_tgt, boss_key, raw_boss_tgt, boss_blind = nb_res
    ph_c = sc.setdefault("_fs_ph", {})
    ph_k = (
        id(state.full_deck),
        id(state.hands),
        tuple(j.key for j in state.jokers if not j.hidden and not j.debuff),
        state.deck,
        int(state.ante) <= 3,
        int(state.hand_size or 8),
        bl_pk,
    )
    pe = ph_c.get(ph_k)
    if pe is not None and pe[0] is state.full_deck and pe[1] is state.hands:
        prim_hand = pe[2]
    else:
        prim_hand = infer_primary_hand(state)[0]
        ph_c[ph_k] = (state.full_deck, state.hands, prim_hand)
    if _HAS_BCK_NSAMPLES:
        return _build_cache_key(
            state,
            prim_hand,
            next_slot,
            next_tgt,
            boss_key,
            raw_boss_tgt,
            boss_blind,
            0,
            sig_cache=sc,
            probe_next=False,
        )
    return _build_cache_key(
        state,
        prim_hand,
        next_slot,
        next_tgt,
        boss_key,
        raw_boss_tgt,
        boss_blind,
        sig_cache=sc,
        probe_next=False,
    )


def _cached_combat_at_v4(
    cc_map: Dict[Any, Any],
    ck: Tuple[Any, ...],
    req_ns: int,
    need_cl: bool,
) -> Optional[CombatStats]:
    if _HAS_BCK_NSAMPLES:
        ck_f = ck[:6] + (req_ns, ck[7])
        v = cc_map.get(ck_f)
        if v is None and not need_cl:
            v = cc_map.get((ck_f, False))
        return v if isinstance(v, CombatStats) else None
    ce = cc_map.get(ck)
    if ce is not None:
        if isinstance(ce, tuple) and len(ce) == 2 and int(ce[0]) >= req_ns:
            return ce[1]
        if isinstance(ce, CombatStats):
            return ce
    if not need_cl:
        ce2 = cc_map.get((ck, False))
        if ce2 is not None:
            if isinstance(ce2, tuple) and len(ce2) == 2 and int(ce2[0]) >= req_ns:
                return ce2[1]
            if isinstance(ce2, CombatStats):
                return ce2
    return None


def _eval_combat_2stage_v4(
    eval_states: Sequence[GameState],
    ctx: V4SolverContext,
    ns: int,
    need_clean: bool,
    sc: Dict[Any, Any],
    p_base_ref: Optional[float] = None,
    rank_by_boss: bool = False,
    p_boss_ref: Optional[float] = None,
) -> List[CombatStats]:
    """2-stage CRN combat screening on unique combat keys (`n=6` -> full `ns` on top-20 & threshold; boss-ranked capped <= 24)."""
    if not eval_states:
        return []
    cc = getattr(ctx, "combat_cache", None)
    key_of: List[Tuple[Any, ...]] = []
    uniq_rep: Dict[Tuple[Any, ...], GameState] = {}
    for s in eval_states:
        ck = _synth_combat_key_v4(s, sc)
        key_of.append(ck)
        if ck not in uniq_rep:
            uniq_rep[ck] = s

    comb_by_key: Dict[Tuple[Any, ...], CombatStats] = {}
    uncached: List[Tuple[Any, ...]] = []
    if cc is not None:
        for ck in uniq_rep:
            hit = _cached_combat_at_v4(cc, ck, ns, need_clean)
            if hit is not None:
                comb_by_key[ck] = hit
            else:
                uncached.append(ck)
    else:
        uncached = list(uniq_rep.keys())

    if ns > 6 and len(uncached) > 20:
        # Stage 1: n=6 CRN screening over uncached unique combat keys
        for ck in uncached:
            comb_by_key[ck] = evaluate_combat(
                uniq_rep[ck], n_samples=6, cache=cc, need_clean=need_clean, sig_cache=sc
            )
        k0 = key_of[0]
        uncached_set = set(uncached)
        if rank_by_boss:
            p_base = float(p_boss_ref) if p_boss_ref is not None else float(comb_by_key[k0].p_boss)
            p_thresh = max(1e-6, p_base - 0.06)
            ranked_all = sorted(
                uniq_rep.keys(),
                key=lambda k: (float(comb_by_key[k].p_boss), float(comb_by_key[k].q25_boss)),
                reverse=True,
            )
            top20 = set(ranked_all[:20])
            cand_prom = [
                ck
                for ck in ranked_all
                if ck in uncached_set and (ck in top20 or float(comb_by_key[ck].p_boss) >= p_thresh)
            ]
            promote: List[Tuple[Any, ...]] = []
            if k0 in uncached_set:
                promote.append(k0)
            for ck in cand_prom:
                if ck != k0 and len(promote) < 24:
                    promote.append(ck)
        else:
            p_base = float(p_base_ref) if p_base_ref is not None else float(comb_by_key[k0].p_next)
            p_thresh = max(1e-6, p_base - 0.06)
            top20 = set(
                sorted(
                    uniq_rep.keys(),
                    key=lambda k: (float(comb_by_key[k].p_next), float(comb_by_key[k].q25_next)),
                    reverse=True,
                )[:20]
            )
            promote = [
                ck
                for ck in uncached
                if ck == k0 or ck in top20 or float(comb_by_key[ck].p_next) >= p_thresh
            ]
        # Stage 2: full `ns` evaluation strictly on promoted unique keys
        for ck in promote:
            if ck in uncached_set:
                comb_by_key[ck] = evaluate_combat(
                    uniq_rep[ck], n_samples=ns, cache=cc, need_clean=need_clean, sig_cache=sc
                )
    else:
        for ck in uncached:
            comb_by_key[ck] = evaluate_combat(
                uniq_rep[ck], n_samples=ns, cache=cc, need_clean=need_clean, sig_cache=sc
            )
    return [comb_by_key[ck] for ck in key_of]


def _score_synth_v4(
    synth: Sequence[GameState],
    ctx: V4SolverContext,
    dev_rounds: int,
    fast: bool,
    dc_sig: Optional[Dict[Any, Any]] = None,
    emerg: bool = False,
    rr_ref: Optional[Tuple[float, float, str]] = None,
    hi_ns: bool = False,
    p_base_ref: Optional[float] = None,
    rank_by_boss: bool = False,
    p_boss_ref: Optional[float] = None,
) -> List[float]:
    if not synth:
        return []
    sc = {} if dc_sig is None else dc_sig
    if dev_rounds <= 0:
        ns = 12 if fast else (32 if hi_ns else 24)
        sc_w = max(0.25, min(1.0, (1.0 - rr_ref[0]) / max(1e-4, 1.0 - rr_ref[1]))) if rr_ref is not None else 1.0
        eval_s: List[GameState] = []
        is_rr: List[bool] = []
        for s in synth:
            if rr_ref is not None and (sr := apply_boss_reroll(s, rr_ref[2])) is not None:
                eval_s.append(sr)
                is_rr.append(True)
            else:
                eval_s.append(s)
                is_rr.append(False)
        eff_p_ref = None if rr_ref is not None else p_base_ref
        combs = _eval_combat_2stage_v4(eval_s, ctx, ns, need_clean=False, sc=sc, p_base_ref=eff_p_ref)
        out: List[float] = []
        for c, rr_f in zip(combs, is_rr):
            v_c = _terminal_j_fight(c)
            if rr_f and rr_ref is not None:
                out.append(max(0.0, min(1.0, rr_ref[0] + sc_w * (v_c - rr_ref[1]))))
            else:
                out.append(v_c)
        return out
    if emerg:
        ns_e = 6 if fast else 12
        if ns_e <= 6 or len(synth) <= 20:
            return _eval_j_fight_batch_v4(synth, ctx, ns_e, sig_cache=sc)[0]
        combs_e = _eval_combat_2stage_v4(
            synth,
            ctx,
            ns_e,
            need_clean=True,
            sc=sc,
            p_base_ref=p_base_ref,
            rank_by_boss=rank_by_boss,
            p_boss_ref=p_boss_ref,
        )
        non_term = [i for i, s in enumerate(synth) if not (int(s.ante) >= 8 and remaining_horizon(s)[0] == 0)]
        term_set = set(range(len(synth))) - set(non_term)
        j_vals = [_terminal_j_fight(combs_e[i]) if i in term_set else 0.0 for i in range(len(synth))]
        if non_term:
            v_conds = _sf_batch_v4(ctx, [(synth[i], combs_e[i]) for i in non_term], sc)
            for idx, vc in zip(non_term, v_conds):
                j0 = float(combs_e[idx].p_next) * float(vc)
                j_vals[idx] = j0 if j0 >= 1e-4 else j0 + _prog_tb(combs_e[idx], 0.5) * (1.0 - 1e4 * j0)
        return j_vals
    return _m_fast_v4(ctx, synth, sc)


# ---------------------------------------------------------------------------
# 4. Unified Q_tree + Dueling Q_theta + pi_theta Root Fusion
# ---------------------------------------------------------------------------


def _score_root_v4_heads(
    state: GameState,
    slots: Sequence[ActionSlotV4],
    dec_ctx: np.ndarray,
    act_ints: np.ndarray,
    act_nums: np.ndarray,
    combat: Optional[CombatStats],
    ctx: V4SolverContext,
    dc_sig: Optional[Dict[Any, Any]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], float, float, bool]:
    """Run ONE `model.score_policy_q_value` call at root (clean fallback for plain V2/Bootstrap models)."""
    pol_vec = np.full(A_MAX_V4, _MASK_NEG, dtype=np.float32)
    if (
        ctx.eval_mode
        and float(ctx.q_weight) == 0.0
        and float(ctx.pol_weight) == 0.0
        and float(ctx.v_shop_leaf_weight) == 0.0
        and ctx.on_root_result is None
    ):
        for i, sl in enumerate(slots[:A_MAX_V4]):
            if sl.legal:
                pol_vec[i] = np.float32(0.0)
        return pol_vec, None, 0.0, 0.0, False
    fn = getattr(ctx.model, "score_policy_q_value", None)
    if callable(fn):
        pass_c = [combat] if combat is not None else None
        pol_b, q_b, vf_b, vs_b, _ = fn(
            [state],
            dec_ctx[None, :],
            act_ints[None, :, :],
            act_nums[None, :, :],
            combats=pass_c,
        )
        pol_row = np.asarray(pol_b[0], dtype=np.float32)
        q_row = np.asarray(q_b[0], dtype=np.float32)
        q_vec = np.zeros(A_MAX_V4, dtype=np.float32)
        for i, sl in enumerate(slots[:A_MAX_V4]):
            if sl.legal:
                pv = float(pol_row[i])
                qv = float(q_row[i])
                pol_vec[i] = np.float32(pv if math.isfinite(pv) else 0.0)
                q_vec[i] = np.float32(max(0.0, min(1.0, qv)) if math.isfinite(qv) else 0.0)
        vf = float(vf_b[0]) if len(vf_b) > 0 and math.isfinite(float(vf_b[0])) else 0.0
        vs = float(vs_b[0]) if len(vs_b) > 0 and math.isfinite(float(vs_b[0])) else vf
        return pol_vec, q_vec, max(0.0, min(1.0, vf)), max(0.0, min(1.0, vs)), True

    for i, sl in enumerate(slots[:A_MAX_V4]):
        if sl.legal:
            pol_vec[i] = np.float32(0.0)
    vf_fb = _m_fast_v4(ctx, [state], dc_sig)
    vf_val = max(0.0, min(1.0, float(vf_fb[0]))) if vf_fb else 0.0
    return pol_vec, None, vf_val, vf_val, False


def _emit_result_v4(res: V4SearchResult, state: GameState, ctx: V4SolverContext) -> V4SearchResult:
    ctx.last_result = res
    if ctx.on_root_result is not None:
        ctx.on_root_result(res, state)
    return res


def _fuse_v4_policy_q(
    state: GameState,
    phase: str,
    slots: List[ActionSlotV4],
    q_tree: np.ndarray,
    dec_ctx: np.ndarray,
    act_ints: np.ndarray,
    act_nums: np.ndarray,
    exit_idx: int,
    eps_exit: float,
    suppressed: Set[int],
    ctx: V4SolverContext,
    *,
    combat: Optional[CombatStats] = None,
    policy_logits: Optional[np.ndarray] = None,
    q_neural_raw: Optional[np.ndarray] = None,
    v_fast: Optional[float] = None,
    v_shop: Optional[float] = None,
    has_q_head: Optional[bool] = None,
    tie_break: Optional[Dict[int, Tuple[Any, ...]]] = None,
    dc_sig: Optional[Dict[Any, Any]] = None,
    p_eff: Optional[np.ndarray] = None,
) -> V4SearchResult:
    """Fuse exact `Q_tree`, Dueling `Q_theta` (with survival-safety guard), and `pi_theta` at root."""
    if policy_logits is None:
        policy_logits, q_neural_raw, vf_r, vs_r, hq_r = _score_root_v4_heads(
            state, slots, dec_ctx, act_ints, act_nums, combat, ctx, dc_sig=dc_sig
        )
        v_fast = vf_r if v_fast is None else float(v_fast)
        v_shop = vs_r if v_shop is None else float(v_shop)
        has_q_head = hq_r if has_q_head is None else bool(has_q_head)
    else:
        if has_q_head is None:
            has_q_head = q_neural_raw is not None
        if v_fast is None or v_shop is None:
            vf_fb = _m_fast_v4(ctx, [state], dc_sig)
            vf_def = max(0.0, min(1.0, float(vf_fb[0]))) if vf_fb else 0.0
            v_fast = vf_def if v_fast is None else float(v_fast)
            v_shop = v_fast if v_shop is None else float(v_shop)

    legal_mask = np.array([i < len(slots) and slots[i].legal for i in range(A_MAX_V4)], dtype=bool)
    # 100% pure log_pi_old strictly over ALL legal slots for exact PPO/GRPO/DPO importance ratios!
    log_pi_old = _masked_log_softmax(policy_logits, legal_mask)
    legal_idxs = [int(i) for i in np.flatnonzero(legal_mask)]

    q_tree_out = np.zeros(A_MAX_V4, dtype=np.float32)
    for a in legal_idxs:
        qa = float(q_tree[a])
        q_tree_out[a] = np.float32(max(0.0, qa) if math.isfinite(qa) else 0.0)

    elig_all = [a for a in legal_idxs if a not in suppressed]
    pi_idxs = elig_all if elig_all else legal_idxs
    q_best_tree = max((float(q_tree_out[a]) for a in pi_idxs), default=0.0)

    q_neural_out = np.zeros(A_MAX_V4, dtype=np.float32)
    q_blend_out = np.zeros(A_MAX_V4, dtype=np.float32)
    dev_r_f = remaining_horizon(state)[0]
    aw0 = (
        max(0.0, min(1.0, float(ctx.q_weight))) * min(1.0, max(0.0, float(dev_r_f)) / 2.0)
        if (has_q_head and q_neural_raw is not None)
        else 0.0
    )

    p_best_eff: Optional[float] = None
    if p_eff is not None:
        valid_ps = [
            float(p_eff[a])
            for a in pi_idxs
            if a < len(p_eff) and math.isfinite(float(p_eff[a])) and float(p_eff[a]) >= 0.0
        ]
        if valid_ps:
            p_best_eff = max(valid_ps)

    def _p_drop_thr(a: int) -> float:
        if 0 <= a < len(slots) and slots[a].act_type in (_AT_BUY_BOOSTER, _AT_REROLL):
            return 0.25
        return 0.15

    def _is_hard_blunder(a: int, gap: float) -> bool:
        if p_eff is not None and p_best_eff is not None and a < len(p_eff):
            pa = float(p_eff[a])
            if math.isfinite(pa) and pa >= 0.0:
                thr = _p_drop_thr(a)
                is_cliff = (
                    (pa < p_best_eff - thr)
                    or (pa < 0.25 and p_best_eff >= 0.50)
                    or (p_best_eff >= 0.02 and pa < 0.70 * p_best_eff)
                )
                if not is_cliff:
                    return False
                return gap > max(0.002, 0.10 * q_best_tree)
        return gap > 0.20 or (q_best_tree >= 0.02 and (q_best_tree - gap) < 0.70 * q_best_tree)

    def _blunder_excess(a: int, gap: float) -> float:
        ex = max(0.0, gap - 0.20)
        if p_eff is not None and p_best_eff is not None and a < len(p_eff):
            pa = float(p_eff[a])
            if math.isfinite(pa) and pa >= 0.0:
                thr = _p_drop_thr(a)
                ex = max(ex, max(0.0, p_best_eff - pa - thr))
                if pa < 0.25 and p_best_eff >= 0.50:
                    ex = max(ex, 0.25 - pa + 0.10)
                if p_best_eff >= 0.02 and pa < 0.70 * p_best_eff:
                    ex = max(ex, 0.70 - pa / p_best_eff)
                return ex
        if q_best_tree >= 0.02 and (q_best_tree - gap) < 0.70 * q_best_tree:
            ex = max(ex, 0.70 - (q_best_tree - gap) / q_best_tree)
        return ex

    exit_legal = 0 <= exit_idx < len(slots) and slots[exit_idx].legal
    qn_exit = 0.0
    if exit_legal:
        qa_e = float(q_tree_out[exit_idx])
        if has_q_head and q_neural_raw is not None:
            qnr_e = float(q_neural_raw[exit_idx])
            qn_exit = max(0.0, min(1.0, qnr_e)) if math.isfinite(qnr_e) else qa_e
        else:
            qn_exit = qa_e

    def _is_perished_corpse_clearance(a: int) -> bool:
        if not exit_legal or a == exit_idx or not (0 <= a < len(slots)):
            return False
        sl = slots[a]
        if sl.act_type not in (_AT_SELL_JOKER, _AT_SWAP_JOKER):
            return False
        vi = sl.meta.get("victim_idx")
        if vi is not None:
            vi_int = int(vi)
            if not (0 <= vi_int < len(state.jokers)):
                return False
            vj = state.jokers[vi_int]
        else:
            vj = sl.meta.get("joker")
            if vj is None:
                return False
        if not (bool(getattr(vj, "debuff", False)) and bool(getattr(vj, "perishable", False))):
            return False
        return float(q_tree_out[a]) > float(q_tree_out[exit_idx]) + 0.005

    corpse_clear_slots: Set[int] = {a for a in legal_idxs if _is_perished_corpse_clearance(a)}

    def _tr_damp(gap: float) -> float:
        if gap > 0.10 or (q_best_tree >= 0.02 and (q_best_tree - gap) < 0.70 * q_best_tree):
            return math.exp(
                -max(
                    max(0.0, (gap - 0.10) / 0.05),
                    ((gap / q_best_tree) - 0.30) / 0.10 if q_best_tree >= 0.02 else 0.0,
                )
            )
        return 1.0

    # Pass 1: exact (1 - aw0) * q_tree + aw0 * q_neural in strategic band (`gap <= 0.10`),
    # smooth trust-region damping (`exp(-(gap - 0.10) / 0.05)`) on non-cliff `gap > 0.10` upward overrides,
    # and hard-blunder damping on true survival cliffs (always preserving unmutated `q_neural_out`).
    safe_blends: List[float] = []
    for a in legal_idxs:
        qa = float(q_tree_out[a])
        if has_q_head and q_neural_raw is not None:
            qn_raw = float(q_neural_raw[a])
            qn = max(0.0, min(1.0, qn_raw)) if math.isfinite(qn_raw) else qa
        else:
            qn = qa
        q_neural_out[a] = np.float32(qn)
        qn_eff = max(qn, qn_exit) if a in corpse_clear_slots else qn

        gap = max(0.0, q_best_tree - qa)
        hard_blunder = _is_hard_blunder(a, gap)
        if aw0 <= 0.0:
            qb = qa
        elif not hard_blunder:
            aw_a = aw0 * _tr_damp(gap) if qn_eff > qa else aw0
            qb = (1.0 - aw_a) * qa + aw_a * qn_eff
        else:
            if qn_eff > qa:
                aw_a = aw0 * math.exp(-_blunder_excess(a, gap) / 0.05)
            else:
                aw_a = aw0
            qb = (1.0 - aw_a) * qa + aw_a * qn_eff
        q_blend_out[a] = np.float32(max(0.0, qb))
        if a in pi_idxs and not hard_blunder:
            safe_blends.append(float(q_blend_out[a]))

    # Pass 2: Survival-safety ceiling guarantees an immediate combat-survival blunder
    # can NEVER surpass safe actions even under adversarial Q_theta spikes (e.g. q_neural[best]=0, q_neural[suicide]=1).
    if aw0 > 0.0 and safe_blends:
        q_safe_ref = max(safe_blends)
        for a in legal_idxs:
            qa = float(q_tree_out[a])
            gap = max(0.0, q_best_tree - qa)
            if _is_hard_blunder(a, gap):
                margin = min(0.08, 0.25 * _blunder_excess(a, gap)) + 1e-4
                cap_a = max(0.0, q_safe_ref - margin)
                if float(q_blend_out[a]) > cap_a:
                    q_blend_out[a] = np.float32(cap_a)

    pw = max(0.0, float(ctx.pol_weight))
    v_scale = min(1.0, max(0.04, 4.0 * q_best_tree * (1.0 - q_best_tree)))
    pw_eff = pw * v_scale
    qt = max(1e-4, float(ctx.q_temp))

    pi_mask = np.zeros(A_MAX_V4, dtype=bool)
    for a in pi_idxs:
        pi_mask[a] = True

    # Final fused score S(s, a) = q_blend[a] + pw_eff * log_pi_old[a] with survival-safety ceiling on true combat-survival
    # blunders (keeps `log_pi_old` 100% pure for PPO/GRPO/DPO while allowing survival-safe long-horizon play to compete).
    lp_exit = float(log_pi_old[exit_idx]) if exit_legal else 0.0
    lp_best_tree = max(
        (float(log_pi_old[a]) for a in pi_idxs if float(q_tree_out[a]) >= q_best_tree - 1e-6),
        default=0.0,
    )
    raw_fused: Dict[int, float] = {}
    for a in pi_idxs:
        lp_a = max(float(log_pi_old[a]), lp_exit) if a in corpse_clear_slots else float(log_pi_old[a])
        gap_a = max(0.0, q_best_tree - float(q_tree_out[a]))
        td_a = _tr_damp(gap_a)
        if td_a < 1.0 and lp_a > lp_best_tree:
            lp_a = lp_best_tree + td_a * (lp_a - lp_best_tree)
        raw_fused[a] = float(q_blend_out[a]) + pw_eff * lp_a
    safe_pi_idxs = [a for a in pi_idxs if not _is_hard_blunder(a, max(0.0, q_best_tree - float(q_tree_out[a])))]
    s_safe_ref = max((raw_fused[a] for a in safe_pi_idxs), default=max(raw_fused.values(), default=0.0))
    fused_scores: Dict[int, float] = {}
    for a in pi_idxs:
        gap = max(0.0, q_best_tree - float(q_tree_out[a]))
        sc_a = raw_fused[a]
        if _is_hard_blunder(a, gap) and safe_pi_idxs:
            margin_f = min(0.35, 0.50 * _blunder_excess(a, gap)) + 1e-4
            cap_f = s_safe_ref - margin_f
            if sc_a > cap_f:
                sc_a = cap_f
        fused_scores[a] = sc_a

    comb_logits = np.full(A_MAX_V4, _MASK_NEG, dtype=np.float32)
    for a in pi_idxs:
        comb_logits[a] = np.float32(fused_scores[a] / qt)
    pi_search = _masked_softmax(comb_logits, pi_mask)

    exit_ok = 0 <= exit_idx < len(slots) and slots[exit_idx].legal and exit_idx not in suppressed
    if ctx.eval_mode:
        elig_non_exit = [a for a in pi_idxs if a != exit_idx]
        s_exit = fused_scores[exit_idx] if exit_ok else -1e9
        if elig_non_exit:
            scores_ne = {a: fused_scores[a] for a in elig_non_exit}
            s_max = max(scores_ne.values())
            tied = [a for a in elig_non_exit if abs(scores_ne[a] - s_max) <= 1e-7]
            best_a = max(
                tied,
                key=lambda a: (
                    tie_break.get(a, (float(q_blend_out[a]), 0, -a))
                    if tie_break is not None
                    else (float(q_blend_out[a]), 0, -a)
                ),
            )
            chosen_idx = best_a if (scores_ne[best_a] > s_exit + eps_exit or not exit_ok) else exit_idx
        else:
            chosen_idx = exit_idx if (0 <= exit_idx < len(slots) and slots[exit_idx].legal) else legal_idxs[0]
    else:
        log_pi_s = _masked_log_softmax(comb_logits, pi_mask)
        g_full = _sample_gumbel(A_MAX_V4, ctx)
        chosen_idx = max(
            pi_idxs,
            key=lambda a: (float(g_full[a] + log_pi_s[a]), float(q_blend_out[a]), -a),
        )

    v_search = max(
        0.0,
        min(
            1.0,
            float(
                max(
                    (float(q_blend_out[a]) for a in pi_idxs),
                    default=float(q_blend_out[exit_idx]) if 0 <= exit_idx < A_MAX_V4 else 0.0,
                )
            ),
        ),
    )
    res = V4SearchResult(
        phase=phase,
        chosen_slot_idx=int(chosen_idx),
        decision=slots[chosen_idx].decision,
        slots=slots,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        q_tree=q_tree_out,
        q_neural=q_neural_out,
        q_blend=q_blend_out,
        log_pi_old=log_pi_old,
        pi_search=pi_search,
        v_fast=max(0.0, min(1.0, float(v_fast))),
        v_shop=max(0.0, min(1.0, float(v_shop))),
        v_search=v_search,
    )
    return _emit_result_v4(res, state, ctx)


# ---------------------------------------------------------------------------
# 5. V4 Exact-Chance Shop, Pack & Reroll Expansion Helpers
# ---------------------------------------------------------------------------


def _expand_shop_items_v4(
    state: GameState,
    items: Sequence[ShopItem],
    sold_bases: Sequence[Tuple[int, GameState]],
    emit_dec: bool,
) -> List[Tuple[_BrList, Optional[ShopDecision]]]:
    """Expand shop items using V4 pure physics (Immolate 4-branch, Sigil/Ouija uniform, Judgement 20-sample)."""
    out: List[Tuple[_BrList, Optional[ShopDecision]]] = []
    full_slots = len(state.jokers) >= int(state.joker_slots)
    n_c0 = len(state.consumables)
    has_pk = _has_active_perkeo(state)

    for pos, it in enumerate(items, start=1):
        idx = _idx1(it, pos) if emit_dec else 0
        can_pay = is_legal_payment(state, it.cost)
        if it.set == "Joker":
            if (not full_slots or it.edition == "negative") and can_pay:
                if (nxt := apply_buy_joker(state, it, None)) is not None:
                    out.append(([(1.0, nxt)], ShopDecision("buy_joker", "jokers", idx, f"buy {it.key}") if emit_dec else None))
            elif sold_bases and (full_slots or not can_pay):
                tag = "swap" if (full_slots and it.edition != "negative") else "afford"
                for vi, bs in sold_bases:
                    if is_legal_payment(bs, it.cost) and (nxt := apply_buy_joker(bs, it, None)) is not None:
                        out.append(([(1.0, nxt)], _mk_swap_dec(state.jokers[vi], vi, it, tag) if emit_dec else None))
        elif it.set in ("Tarot", "Planet", "Spectral"):
            if can_pay:
                if it.key not in _HAND_ONLY_KEYS:
                    if (nu := apply_buy_and_use_consumable(state, it)) is not None:
                        brs = expand_consumable_eval_branches_v4(state, it.key, nu, max(0, len(nu.consumables) - n_c0))
                        dec_u = (
                            ShopDecision("buy_and_use", "jokers", idx, f"use {it.key}")
                            if emit_dec
                            else (ShopDecision("ha") if it.key in ("c_ankh", "c_hex") else None)
                        )
                        out.append((brs, dec_u))
                    if _can_hold_targetless(state, it.key, it.set) and (nh := apply_hold_consumable(state, it)) is not None:
                        out.append(([(1.0, nh)], ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
                elif it.key in _COMBAT_HOLD_CONS or has_pk:
                    if (nh := apply_hold_consumable(state, it)) is not None:
                        out.append(([(1.0, nh)], ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
                elif it.key == "c_immolate":
                    pbr = expand_immolate_branches(state, item=it, in_pack=False)
                    if pbr:
                        out.append((pbr, ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
                    elif (nh := apply_hold_consumable(state, it)) is not None:
                        out.append(([(1.0, nh)], ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
                elif it.key in ("c_sigil", "c_ouija"):
                    pbr = expand_sigil_ouija_uniform(state, it.key, item=it, in_pack=False)
                    if pbr:
                        out.append((pbr, ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
                    elif (nh := apply_hold_consumable(state, it)) is not None:
                        out.append(([(1.0, nh)], ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
                else:
                    pbr = expand_hand_preview_branches(state, it.key, it.set, item=it, in_pack=False)
                    if pbr:
                        out.append((pbr, ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
                    elif (nh := apply_hold_consumable(state, it)) is not None:
                        out.append(([(1.0, nh)], ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
            elif sold_bases and it.key not in _HAND_ONLY_KEYS:
                for vi, bs in sold_bases:
                    if is_legal_payment(bs, it.cost) and (nu := apply_buy_and_use_consumable(bs, it)) is not None:
                        brs = expand_consumable_eval_branches_v4(bs, it.key, nu, max(0, len(nu.consumables) - len(bs.consumables)))
                        dec_sw = (
                            _mk_swap_dec(state.jokers[vi], vi, it, "afford", use=True)
                            if emit_dec
                            else (ShopDecision("ha") if it.key in ("c_ankh", "c_hex") else None)
                        )
                        out.append((brs, dec_sw))
        elif (it.set in ("Default", "Enhanced") or it.card is not None) and can_pay:
            if (nc := apply_buy_playing_card(state, it)) is not None:
                out.append(([(1.0, nc)], ShopDecision("buy_joker", "jokers", idx, f"buy card {it.name}") if emit_dec else None))
    return out


def _shelf_actions_v4(
    state: GameState,
    allow_sells: bool,
    bought_keys: Set[str],
    has_campfire: bool,
    emit_dec: bool = True,
) -> List[Tuple[_BrList, Optional[ShopDecision], bool, bool]]:
    """Enumerate depth-2/depth-3 deterministic shop shelf continuations using V4 physics."""
    need_sb = allow_sells or any(
        (len(state.jokers) >= int(state.joker_slots) and it.set == "Joker" and it.edition != "negative")
        or (not is_legal_payment(state, it.cost))
        for it in state.shop_jokers
    )
    bases = (
        [
            (vi, ns)
            for vi, ns in _sold_bases(state)
            if has_campfire or (j := state.jokers[vi]).key not in bought_keys or j.rental or j.key == "j_diet_cola"
        ]
        if need_sb
        else ()
    )
    out: List[Tuple[_BrList, Optional[ShopDecision], bool, bool]] = [
        (brs, dec, True, True)
        for brs, dec in _expand_shop_items_v4(state, state.shop_jokers, bases, emit_dec)
        if (not emit_dec or dec is not None)
    ]
    for pos, v in enumerate(state.shop_vouchers, start=1):
        if is_legal_payment(state, v.cost) and (nv := apply_buy_voucher(state, v)) is not None:
            out.append(([(1.0, nv)], ShopDecision("buy_voucher", "vouchers", _idx1(v, pos), f"voucher {v.key}") if emit_dec else None, False, True))
    if allow_sells:
        for vi, ns in bases:
            j = state.jokers[vi]
            out.append(
                (
                    expand_sell_joker_branches(state, vi, ns),
                    ShopDecision("sell_joker", "", _idx1(j, vi + 1), f"{'Campfire ' if has_campfire else ''}sell {j.key}") if emit_dec else None,
                    False,
                    bool(j.debuff or j.rental or j.key == "j_diet_cola"),
                )
            )
    if (not emit_dec) and (n_c0 := len(state.consumables)):
        ph = infer_primary_hand(state)[0]
        has_obs = observatory_xmult(state, ph) > 1.0
        for ci, cc in enumerate(state.consumables):
            if (
                int(cc.min_highlighted or 0) == 0
                and int(cc.max_highlighted or 0) == 0
                and cc.key not in _HAND_ONLY_KEYS
                and not (has_obs and cc.set == "Planet" and PLANET_HAND_MAP.get(cc.key) == ph)
                and (nu_c := apply_use_held_consumable(state, ci)) is not None
            ):
                out.append(
                    (
                        expand_consumable_eval_branches_v4(state, cc.key, nu_c, max(0, len(nu_c.consumables) - (n_c0 - 1))),
                        ShopDecision("ha") if cc.key in ("c_ankh", "c_hex") else None,
                        False,
                        False,
                    )
                )
        if (
            has_campfire
            or n_c0 >= int(state.consumable_slots)
            or any(not is_legal_payment(state, it.cost) and is_legal_payment(state, it.cost - 2) for it in (*state.shop_jokers, *state.shop_vouchers))
        ):
            for ci, cc in enumerate(state.consumables):
                if has_obs and cc.set == "Planet" and PLANET_HAND_MAP.get(cc.key) == ph and not has_campfire:
                    continue
                if (ns_c := apply_sell_consumable(state, ci)) is not None:
                    out.append(([(1.0, ns_c)], None, False, False))
    return out


def _pack_picks_v4(
    st: GameState,
    card: Dict[str, Any],
    holder: List[Any],
    ctx: V4SolverContext,
    dc_sig: Dict[Any, Any],
    dev_r: int,
    screen_sb: bool,
    emerg: bool = False,
    k_ovr: int = 0,
) -> List[_BrList]:
    """Expand a booster pack card using V4 physics (Immolate, Sigil/Ouija, Judgement stratified)."""
    ck = str(card.get("key") or "")
    if card.get("set") == "Joker" and len(st.jokers) >= int(st.joker_slots) and card.get("edition") != "negative":
        k_lim = k_ovr or (3 if emerg else (1 if (dev_r > 0 and os.environ.get("BALATRO_AI_FAST_SIM") == "1") else 2))
        if holder[0] is None:
            sb = _sold_bases(st)
            holder[0] = _screen_swap_bases_v4(st, ctx, sb, k_lim, dc_sig, dev_r <= 0 or emerg) if (screen_sb and len(sb) > k_lim) else sb
        return [[(1.0, sp)] for _, bs in holder[0] if (sp := apply_pack_card(bs, card, None)[0]) is not None]
    if card.get("can_select", True) is False:
        return []
    if ck == "c_immolate":
        brs = expand_immolate_branches(st, in_pack=True)
        return [brs] if brs else []
    if ck in ("c_sigil", "c_ouija"):
        brs = expand_sigil_ouija_uniform(st, ck, in_pack=True)
        return [brs] if brs else []
    if ck in _TAROT_HIGHLIGHT and ck != "c_aura" and not st.hand:
        brs = expand_hand_preview_branches(st, ck, str(card.get("set") or "Tarot"), in_pack=True)
        return [brs] if brs else []
    sp = apply_pack_card(st, card, None)[0]
    if sp is None:
        return []
    return [expand_consumable_eval_branches_v4(st, ck, sp, max(0, len(sp.consumables) - len(st.consumables)))]


def _sample_pack_rows_v4(
    s_open: GameState,
    b: ShopItem,
    n_draws: int,
    synth: List[GameState],
    sig_map: Dict[Tuple[Any, ...], int],
    ctx: V4SolverContext,
    dc_sig: Dict[Any, Any],
    dev_r: int,
    screen_sb: bool,
    emerg: bool = False,
    draws_ovr: Optional[Sequence[Tuple[float, List[Dict[str, Any]]]]] = None,
) -> Tuple[List[Tuple[Any, ...]], Sequence[Tuple[float, List[Dict[str, Any]]]]]:
    draws = draws_ovr if draws_ovr is not None else sample_booster_outcomes(s_open, b, n_draws=n_draws)
    skip_br = ((1.0, _add_to(synth, sig_map, apply_pack_skip(s_open), dc_sig)),)
    sold_h: List[Any] = [None]
    pcache: Dict[Any, List[Tuple[Tuple[Any, ...], ...]]] = {}
    rows: List[Tuple[Any, ...]] = []
    for w, cards in draws:
        picks: List[Tuple[Tuple[Tuple[Any, ...], ...], Optional[Dict[str, Any]]]] = [(skip_br, None)]
        for c in cards:
            ck_t = _card_key(c)
            brs = pcache.get(ck_t)
            if brs is None:
                brs = pcache[ck_t] = [
                    _add_br(synth, sig_map, br, dc_sig, _spawn_n(s_open, str(c.get("key") or "")))
                    for br in _pack_picks_v4(s_open, c, sold_h, ctx, dc_sig, dev_r, screen_sb, emerg)
                ]
            picks.extend((br, c) for br in brs)
        rows.append((w, cards, skip_br, picks))
    return rows, draws


def _eval_mega_2nd_v4(
    plans: Sequence[Tuple[int, int, Sequence[Tuple[Any, ...]], int]],
    synth: Sequence[GameState],
    scores: Sequence[float],
    ctx: V4SolverContext,
    dev_r: int,
    fast: bool,
    fast_c: bool,
    screen_sb: bool,
    dc_sig: Dict[Any, Any],
    emerg: bool = False,
    rr_ref: Optional[Tuple[float, float, str]] = None,
    hi_ns: bool = False,
    base_lim: int = 999,
    p_base_ref: Optional[float] = None,
    rank_by_boss: bool = False,
    p_boss_ref: Optional[float] = None,
    out_states: Optional[Dict[Tuple[int, int], GameState]] = None,
) -> Dict[Tuple[int, int], float]:
    """Evaluate Mega Pack Pick-2 with exact pre-expansion `real_c1` and V4 physics."""
    m_st: List[GameState] = []
    m_sig: Dict[Tuple[Any, ...], int] = {}
    m_rows: List[Tuple[int, int, List[Tuple[Tuple[Any, ...], ...]], float]] = []
    m_best: Dict[Tuple[int, int], float] = {}
    sh_c: Dict[int, List[Any]] = {}
    mc: Dict[Any, List[Tuple[Tuple[Any, ...], ...]]] = {}

    prep_rows: List[Tuple[int, int, bool, int, List[Dict[str, Any]], Tuple[Tuple[Any, ...], ...], List[Any], List[Any]]] = []
    for bi, _choose, out_rows, pre_cons_n in plans:
        fc_i = fast_c or (bi >= base_lim)
        for oi, (_, cards, skip_br, picks) in enumerate(out_rows):
            ord_p = sorted(picks, key=lambda pc: _br_val(pc[0], scores), reverse=True)
            best_br, best_c1 = ord_p[0]
            if best_c1 is None or best_br == skip_br:
                continue
            top_c1s = [ord_p[0]]
            if (not fc_i) and best_c1.get("set") in ("Joker", "Spectral", "Tarot"):
                top_c1s.extend(
                    [pc for pc in ord_p[1:] if pc[1] is not None and pc[1] is not best_c1 and pc[0] != skip_br][:2]
                )
            prep_rows.append((bi, oi, fc_i, pre_cons_n, cards, best_br, picks, top_c1s))

    if screen_sb and not (dev_r <= 0 or emerg) and prep_rows:
        ssb_c = dc_sig.setdefault("_ssb", {})
        flat_sb: List[GameState] = []
        sb_jobs: List[Tuple[Tuple[Any, ...], GameState, List[Tuple[int, GameState]], int, int]] = []
        queued_ck: Set[Tuple[Any, ...]] = set()
        bi_to_sb: List[Tuple[int, Tuple[Any, ...], List[Tuple[int, GameState]]]] = []
        seen_bi: Set[int] = set()
        for _, _, _, _, cards, _, _, top_c1s in prep_rows:
            for br1, c1 in top_c1s:
                if not any(c2 is not c1 and c2.get("set") == "Joker" and c2.get("edition") != "negative" for c2 in cards):
                    continue
                b_i = max(br1, key=lambda wb: wb[0])[1]
                if b_i in seen_bi:
                    continue
                seen_bi.add(b_i)
                s1 = synth[b_i]
                if len(s1.jokers) < int(s1.joker_slots):
                    continue
                sb = _sold_bases(s1)
                if len(sb) <= 2:
                    sh_c[b_i] = [sb]
                    continue
                ck = (id(s1.jokers), int(s1.joker_slots), 2, False, tuple(vi for vi, _ in sb))
                ce = ssb_c.get(ck)
                if ce is not None and ce[0] is s1.jokers:
                    sh_c[b_i] = [[sb[i] for i in ce[1]]]
                    continue
                bi_to_sb.append((b_i, ck, sb))
                if ck not in queued_ck:
                    queued_ck.add(ck)
                    st_i = len(flat_sb)
                    flat_sb.extend(bs for _, bs in sb)
                    sb_jobs.append((ck, s1, sb, st_i, len(flat_sb)))
        if flat_sb:
            flat_sc = _m_fast_v4(ctx, flat_sb, dc_sig)
            for ck, s1, sb, st_i, en_i in sb_jobs:
                sc_list = flat_sc[st_i:en_i]
                keep = sorted(
                    set(sorted(range(len(sb)), key=lambda i: sc_list[i], reverse=True)[:2])
                    | {
                        i
                        for i, (vi, _) in enumerate(sb)
                        if s1.jokers[vi].debuff or s1.jokers[vi].rental or s1.jokers[vi].key == "j_diet_cola"
                    }
                )
                ssb_c[ck] = (s1.jokers, keep)
            for b_i, ck, sb in bi_to_sb:
                sh_c[b_i] = [[sb[i] for i in ssb_c[ck][1]]]

    for bi, oi, fc_i, pre_cons_n, cards, best_br, picks, top_c1s in prep_rows:
        brs2_all: List[Tuple[Tuple[Any, ...], ...]] = []
        for br1, c1 in top_c1s:
            b_i = max(br1, key=lambda wb: wb[0])[1]
            s1 = synth[b_i]
            sh1 = sh_c.setdefault(b_i, [None])
            c1_key = str(c1.get("key") or "")
            c1_add = 2 if c1_key in ("c_emperor", "c_high_priestess") else (1 if c1_key == "c_fool" else 0)
            real_c1 = min(int(s1.consumable_slots), pre_cons_n + c1_add) if c1_add > 0 else len(s1.consumables)
            full_c1 = real_c1 >= int(s1.consumable_slots)

            c2_all = sorted(
                [
                    (max((_br_val(br, scores) for br, pc in picks if pc is c2), default=-1.0), i2, c2)
                    for i2, c2 in enumerate(cards)
                    if c2 is not c1
                ],
                reverse=True,
            )
            c2_iter = (
                c2_all[:2] + [x for x in c2_all[2:] if str(x[2].get("key") or "") == "c_fool"]
                if fc_i
                else c2_all
            )
            for _, _, c2 in c2_iter:
                ck2 = str(c2.get("key") or "")
                if full_c1 and ck2 in ("c_fool", "c_emperor", "c_high_priestess"):
                    continue
                c2e = (
                    {**c2, "can_select": True}
                    if (
                        ck2 == "c_fool"
                        and not c2.get("can_select", True)
                        and s1.last_tarot_planet
                        and s1.last_tarot_planet != "c_fool"
                        and not full_c1
                    )
                    else c2
                )
                mk = (b_i, _card_key(c2e), bool(c2e.get("can_select", True)))
                mi = mc.get(mk)
                if mi is None:
                    mi = mc[mk] = [
                        _add_br(m_st, m_sig, b, dc_sig, _spawn_n(s1, ck2))
                        for b in _pack_picks_v4(s1, c2e, sh1, ctx, dc_sig, dev_r, screen_sb, emerg, 2)
                    ]
                brs2_all.extend(mi)
            if s1.has_joker("j_red_card"):
                brs2_all.append(((1.0, _add_to(m_st, m_sig, apply_pack_skip(s1), dc_sig)),))
        if brs2_all:
            m_rows.append((bi, oi, brs2_all, _br_val(best_br, scores)))

    if m_st:
        ms = _score_synth_v4(
            m_st,
            ctx,
            dev_r,
            fast,
            dc_sig,
            emerg,
            rr_ref,
            hi_ns,
            p_base_ref=p_base_ref,
            rank_by_boss=rank_by_boss,
            p_boss_ref=p_boss_ref,
        )
        for bi, oi, brs2, s1_sc in m_rows:
            best_br2 = max(brs2, key=lambda br: _br_val(br, ms))
            best_v2 = _br_val(best_br2, ms)
            m_best[(bi, oi)] = max(s1_sc, best_v2)
            if out_states is not None and best_v2 > s1_sc and best_br2:
                t_b2 = max(best_br2, key=lambda t: float(t[0]))
                idx_b2 = t_b2[2] if (len(t_b2) == 3 and ms[t_b2[2]] > ms[t_b2[1]]) else t_b2[1]
                out_states[(bi, oi)] = m_st[idx_b2]
    return m_best


def _sample_refresh_rows_v4(
    s_ref: GameState,
    n_draws: int,
    synth: List[GameState],
    sig_map: Dict[Tuple[Any, ...], int],
    base_br: Tuple[Tuple[float, int], ...],
    ctx: V4SolverContext,
    dc_sig: Dict[Any, Any],
    dev_r: int,
    screen_sb: bool,
    emerg: bool = False,
    free_all: bool = False,
    draws_ovr: Optional[Sequence[Tuple[float, List[ShopItem]]]] = None,
) -> Tuple[List[Tuple[float, List[Tuple[Tuple[Tuple[Any, ...], ...], int]]]], Sequence[Tuple[float, List[ShopItem]]]]:
    draws = draws_ovr if draws_ovr is not None else sample_shop_refreshes(s_ref, n_draws=n_draws)
    full_s = len(s_ref.jokers) >= int(s_ref.joker_slots)
    n_j0 = len(s_ref.jokers)
    can_liq = full_s or (
        int(s_ref.money) - int(s_ref.bankrupt_at) < 10
        and (n_j0 >= 2 or any(j.debuff or j.rental or j.key == "j_diet_cola" for j in s_ref.jokers))
    )
    need_sr = (full_s and any(it.set == "Joker" and it.edition != "negative" for _, items in draws for it in items)) or (
        (not free_all) and can_liq and any(not is_legal_payment(s_ref, it.cost) for _, items in draws for it in items)
    )
    k_lim = (3 if emerg else (1 if (dev_r > 0 and os.environ.get("BALATRO_AI_FAST_SIM") == "1") else 2)) if full_s else 1
    sb_r = _sold_bases(s_ref) if need_sr else []
    sold_r: Sequence[Tuple[int, GameState]] = (
        _screen_swap_bases_v4(s_ref, ctx, sb_r, k_lim, dc_sig, dev_r <= 0 or emerg)
        if ((screen_sb or not full_s) and len(sb_r) > k_lim)
        else sb_r
    ) if sb_r else ()

    rcache: Dict[Any, List[Tuple[Tuple[Tuple[Any, ...], ...], int]]] = {}
    rows: List[Tuple[float, List[Tuple[Tuple[Tuple[Any, ...], ...], int]]]] = []
    for w, items in draws:
        row: List[Tuple[Tuple[Tuple[Any, ...], ...], int]] = [(base_br, 0)]
        for it in items:
            if free_all and it.cost != 0:
                it_e = copy.copy(it)
                it_e.cost = 0
            else:
                it_e = it
            ik = _item_key(it_e)
            brs = rcache.get(ik)
            if brs is None:
                sn = _spawn_n(s_ref, it_e.key) if it_e.set in ("Tarot", "Spectral") else -1
                brs = rcache[ik] = [
                    (
                        _add_br(synth, sig_map, br, dc_sig, sn),
                        max(0, int(s_ref.money) - int(br[0][1].money))
                        if (sold_r and len(br[0][1].jokers) <= n_j0)
                        else int(it_e.cost),
                    )
                    for br, _ in _expand_shop_items_v4(s_ref, (it_e,), sold_r, False)
                ]
            row.extend(brs)
        rows.append((w, row))
    return rows, draws


def _rr_bellman_v4(
    synth: Sequence[GameState],
    paid_idxs: Sequence[int],
    rr_rows: Sequence[Tuple[float, Sequence[Tuple[Tuple[Tuple[Any, ...], ...], int]]]],
    scores: Sequence[float],
    b_at: int,
    mono: bool,
) -> float:
    """Exact multi-roll optimal-stopping Bellman value for shop rerolls."""
    vp = [float(scores[pi]) for pi in paid_idxs]
    if len(vp) < 2:
        return float(sum(w * max(_br_val(br, scores) for br, _ in brs) for w, brs in rr_rows))
    if mono:
        for k in range(1, len(vp)):
            vp[k] = min(vp[k], vp[k - 1])
    avail_rr = [int(synth[pi].money) - int(b_at) for pi in paid_idxs]
    rr_gains = [(w, [(max(0.0, _br_val(br, scores) - vp[0]), nc) for br, nc in brs]) for w, brs in rr_rows]
    v_bell = vp[-1]
    for k in range(len(vp) - 1, -1, -1):
        vk = vp[k]
        ak = avail_rr[k]
        v_bell = sum(
            w * max(min(1.0, vk + max((g for g, nc in rg if nc <= ak), default=0.0)), v_bell)
            for w, rg in rr_gains
        )
    return float(v_bell)


def _rr_bellman_shifted_v4(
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
    return float(v_bell)


def _eval_boosters_and_reroll_v4(
    state: GameState,
    ctx: V4SolverContext,
    dev_rounds: int,
    j_stay: float,
    j_fight_stay: float,
    dc_sig: Dict[Any, Any],
    allow_reroll: bool = True,
    p_next_stay: float = 1.0,
    p_boss_stay: float = 1.0,
    hs_stay: float = 0.0,
    shelf_roots: Sequence[Tuple[Any, ...]] = (),
    p_boss_sim: Optional[float] = None,
) -> Tuple[Dict[int, float], Optional[float]]:
    """Exact all-draws batched boosters + multi-roll `_rr_bellman_v4` + calibrated multi-roll BSYM."""
    slot, _, cur_boss, _, _ = next_blind_info(state)
    ante = int(state.ante)
    stay_can_rr = _boss_rr_feasible_v4(state, slot, hs_stay)
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    st_sig = _state_sig(state, dc_sig)

    rr_boss_active = stay_can_rr and (j_stay > min(j_fight_stay + 0.02, max(j_fight_stay + 1e-4, j_fight_stay * 1.25)))
    p_alt_rr, worst_alt = dc_sig.get("_rr", {}).get(st_sig, (1.0, ""))
    next_emerg = (not rr_boss_active) and ((dev_rounds == 0 and p_next_stay < 0.98) or (dev_rounds > 0 and p_next_stay < 0.85))
    p_boss_sim_eff = p_boss_stay if p_boss_sim is None else float(p_boss_sim)
    boss_emerg_rr = (not rr_boss_active) and (ante >= 2) and (p_boss_stay < _boss_emerg_rr_thr(ante, slot))
    boss_emerg_sim = (not rr_boss_active) and (ante >= 2) and (p_boss_sim_eff < _boss_emerg_sim_thr(ante, slot))
    emerg = next_emerg or boss_emerg_sim
    rank_by_boss_sim = boss_emerg_sim and (not next_emerg)
    clean_a8_rr = dev_rounds <= 0 and rr_boss_active
    fast_caps = fast and dev_rounds > 0
    hi_ns = dev_rounds <= 0 and p_next_stay < 0.90

    dc_sig.pop("_rr_sym", None)
    dc_sig.pop("_rr_explicit", None)
    b_draws = min(5 if emerg else 6, int(ctx.booster_draws)) if fast_caps else int(ctx.booster_draws)
    r_draws = (
        (24 if int(state.money) >= 20 else 20)
        if (emerg and slot == "Boss" and p_next_stay < 0.75 and int(ctx.reroll_draws) >= 16 and not fast_caps)
        else (min(10 if emerg else 16, int(ctx.reroll_draws)) if fast_caps else int(ctx.reroll_draws))
    )

    synth: List[GameState] = [state]
    sig_to_idx: Dict[Tuple[Any, ...], int] = {st_sig: 0}
    b_plans: List[Tuple[ShopItem, int, bool, int, List[Tuple[Any, ...]], int, Tuple[float, int, Tuple[Tuple[Any, ...], ...]]]] = []
    crn_b: Dict[str, Any] = {}
    is_a8_boss = ante >= 8 and slot == "Boss"
    v0_set = set(state.vouchers)
    d0_pct = _disc_pct(state)
    hall_cache: Dict[int, Tuple[float, int, Tuple[Tuple[Any, ...], ...]]] = {}

    def _hall_pack_plan(st_x: GameState, st_x_idx: int) -> Tuple[float, int, Tuple[Tuple[Any, ...], ...]]:
        cached = hall_cache.get(st_x_idx)
        if cached is not None:
            return cached
        n_hall = _count_live_key_invariant(st_x.jokers, "j_hallucination")
        free_c = max(0, int(st_x.consumable_slots) - len(st_x.consumables))
        if n_hall <= 0 or free_c <= 0:
            res_h: Tuple[float, int, Tuple[Tuple[Any, ...], ...]] = (0.0, st_x_idx, ())
            hall_cache[st_x_idx] = res_h
            return res_h
        p_h = min(
            1.0,
            max(
                float(st_x.probabilities_normal or 1.0),
                float(2 ** sum(1 for j in st_x.jokers if not j.hidden and not j.debuff and j.key == "j_oops")),
            )
            * 0.5,
        )
        e_tarots = sum(
            min(k, free_c) * math.comb(n_hall, k) * (p_h ** k) * ((1.0 - p_h) ** (n_hall - k))
            for k in range(1, n_hall + 1)
        )
        if e_tarots <= 1e-9:
            res_h = (0.0, st_x_idx, ())
            hall_cache[st_x_idx] = res_h
            return res_h
        s_emp1 = copy.copy(st_x)
        cc_d = _make_cons_card("c_empress")
        cc_d.index = len(st_x.consumables) + 1
        s_emp1.consumables = [*st_x.consumables, cc_d]
        h_brs = expand_consumable_eval_branches(st_x, "c_emperor", s_emp1, spawned_k=1)
        h_idx = _add_br(synth, sig_to_idx, h_brs, dc_sig)
        res_h = (float(e_tarots), st_x_idx, h_idx)
        hall_cache[st_x_idx] = res_h
        return res_h

    def _plan_pack(
        st_x: GameState,
        b: ShopItem,
        nd: int,
        scr: bool,
        sc_sb: bool,
        dov: Any = None,
        st_x_idx: int = 0,
    ) -> Tuple[bool, int, List[Tuple[Any, ...]], Any, int, Tuple[float, int, Tuple[Tuple[Any, ...], ...]]]:
        sp = copy.copy(st_x)
        sp.money = int(st_x.money) - int(b.cost)
        sp.shop_boosters = _remove_shop_item(st_x.shop_boosters, b)
        ch = sp.pack_choices_left = max(1, int(BOOSTERS.get(b.key, {}).get("choose") or b.choose or 1))
        rows_x, dr_x = _sample_pack_rows_v4(sp, b, nd, synth, sig_to_idx, ctx, dc_sig, dev_rounds, sc_sb, emerg, draws_ovr=dov)
        hall_x = _hall_pack_plan(st_x, st_x_idx)
        return scr and (not _boss_rr_feasible_v4(sp, slot, hs_stay)), ch, rows_x, dr_x, len(sp.consumables), hall_x

    def _plan_rr(
        st_x: GameState,
        jx: float,
        jfx: float,
        pnx: float,
        pbx: float,
        hsx: float,
        scr: bool,
        sc_sb: bool,
        dov: Any = None,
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
        be = (not ra) and (int(st_x.ante) >= 2) and (pbx < _boss_emerg_rr_thr(int(st_x.ante), slot))
        rm, res_x, mk = _rr_p_v4(st_x, dev_rounds, ne, be, ra, slot, hsx, p_boss=pbx)
        pidx = [_add_to(synth, sig_to_idx, sr, dc_sig)]
        sc_r = sr
        k_rolls = (
            _count_rolls(rm, int(st_x.free_rerolls), int(st_x.reroll_cost), res_x, mk)
            if (ne or be or is_a8_boss or (dev_rounds > 0 and (jx < 0.85 or rc == 0)))
            else 0
        )
        for _ in range(max(0, k_rolls - 1)):
            sc_r = _step_rr(sc_r, hf)
            pidx.append(_add_to(synth, sig_to_idx, sc_r, dc_sig))
        r_rows, dr_r = _sample_refresh_rows_v4(
            sr, r_draws, synth, sig_to_idx, ((1.0, pidx[0]),), ctx, dc_sig, dev_rounds, sc_sb, emerg, draws_ovr=dov
        )
        return (scr and (not _boss_rr_feasible_v4(sr, slot, hsx)), pidx, r_rows, (not hf) and (not st_x.has_joker("j_vagabond"))), dr_r

    for pos, b in enumerate(state.shop_boosters, start=1):
        if not is_legal_payment(state, b.cost):
            continue
        lrr, ch, rows_b, draws_b, pre_cn, hall_b = _plan_pack(state, b, b_draws, stay_can_rr, True, st_x_idx=0)
        crn_b[b.key] = draws_b
        b_plans.append((b, _idx1(b, pos), lrr, ch, rows_b, pre_cn, hall_b))

    rr_plan, rr_draws0 = (
        _plan_rr(state, j_stay, j_fight_stay, p_next_stay, p_boss_stay, hs_stay, stay_can_rr, True)
        if allow_reroll
        else (None, None)
    )

    r_plans: List[Tuple[Any, ...]] = []
    for sr_item in shelf_roots:
        if len(sr_item) >= 12:
            cand, s1, j1_v, jf1, pn1, pb1, hs1, ar1, blist1, ov1, base_anc, is_rule_b = sr_item
        else:
            cand, s1, j1_v, jf1, pn1, pb1, hs1, ar1, blist1, ov1, base_anc = sr_item
            is_rule_b = False
        s1_idx = 0 if base_anc else _add_to(synth, sig_to_idx, s1, dc_sig)
        scr1 = _boss_rr_feasible_v4(s1, slot, hs1)
        dv1 = set(s1.vouchers) - v0_set
        rb_plans: List[Tuple[bool, int, List[Tuple[Any, ...]], int, bool, int, Tuple[float, int, Tuple[Tuple[Any, ...], ...]]]] = []
        rb_draws = min(8, b_draws) if is_rule_b else b_draws
        for b1 in blist1:
            if not is_legal_payment(s1, b1.cost):
                continue
            reuse_d = crn_b.get(b1.key) if (b1.key in crn_b and not (dv1 & _V_POOL_MOD)) else None
            cap_d = 4 if fast_caps else (rb_draws if is_rule_b else 0)
            if cap_d > 0 and reuse_d and len(reuse_d) > cap_d:
                sub_d = reuse_d[:cap_d]
                sw_d = sum(w for w, _ in sub_d)
                if sw_d > 0.0:
                    reuse_d = [(w / sw_d, cs) for w, cs in sub_d]
            lrr1, ch1, rows1, _, pre_cn1, hall1 = _plan_pack(s1, b1, rb_draws, scr1, True, reuse_d, st_x_idx=s1_idx)
            b1_low = f"{b1.name} {b1.key}".lower()
            is_as1 = ("arcana" in b1_low) or ("spectral" in b1_low)
            rb_plans.append((lrr1, ch1, rows1, pre_cn1, is_as1, int(b1.cost), hall1))
        reuse_rr = (
            rr_draws0
            if (rr_draws0 is not None and not (dv1 & _RR_VOUCH_MOD) and _disc_pct(s1) == d0_pct)
            else None
        )
        if ar1:
            rr1_plan, dr_r1 = _plan_rr(s1, j1_v, jf1, pn1, pb1, hs1, scr1, True, reuse_rr)
            if rr_draws0 is None and dr_r1 is not None and not (dv1 & _RR_VOUCH_MOD) and _disc_pct(s1) == d0_pct:
                rr_draws0 = dr_r1
        else:
            rr1_plan = None
        ov_rows = None
        if ov1 and is_legal_payment(s1, 1):
            ov_d = [(w, items[:1]) for w, items in sample_shop_refreshes(s1, n_draws=min(12, r_draws)) if items]
            if ov_d:
                ov_rows = _sample_refresh_rows_v4(
                    s1, len(ov_d), synth, sig_to_idx, ((1.0, s1_idx),), ctx, dc_sig, dev_rounds, True, emerg, draws_ovr=ov_d
                )[0]
        if rb_plans or rr1_plan is not None or ov_rows is not None:
            r_plans.append((cand, s1_idx, j1_v, jf1, rb_plans, rr1_plan, ov_rows, base_anc, bool(is_rule_b)))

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
        (
            j_stay,
            _terminal_j_fight(evaluate_combat(sr0, n_samples=ns_t, cache=ctx.combat_cache, need_clean=False, sig_cache=dc_sig)),
            worst_alt,
        )
        if (clean_a8_rr and worst_alt and (sr0 := apply_boss_reroll(state, worst_alt)) is not None)
        else None
    )

    scores = _score_synth_v4(
        synth,
        ctx,
        dev_rounds,
        fast,
        dc_sig,
        emerg,
        rr_ref,
        hi_ns,
        p_base_ref=p_next_stay,
        rank_by_boss=rank_by_boss_sim,
        p_boss_ref=p_boss_sim_eff,
    )
    base_s = scores[0]
    r_m_list = [
        (ri, rbi, ch1, rows1, pre_cn1)
        for ri, rp in enumerate(r_plans)
        for rbi, (_, ch1, rows1, pre_cn1, is_as1, _, _) in enumerate(rp[4])
        if ch1 >= 2 and ((not rp[8]) or (dev_rounds == 0 and is_as1))
    ]
    r_m_keys = {(ri, rbi): len(b_plans) + k for k, (ri, rbi, _, _, _) in enumerate(r_m_list)}
    mega_in = [(bi, ch, rows, pre_cn) for bi, (_, _, _, ch, rows, pre_cn, _) in enumerate(b_plans) if ch >= 2] + [
        (len(b_plans) + k, ch1, rows1, pre_cn1) for k, (_, _, ch1, rows1, pre_cn1) in enumerate(r_m_list)
    ]
    mega_states: Dict[Tuple[int, int], GameState] = {}
    mega_best = (
        _eval_mega_2nd_v4(
            mega_in,
            synth,
            scores,
            ctx,
            dev_rounds,
            fast,
            fast_caps,
            True,
            dc_sig,
            emerg,
            rr_ref,
            hi_ns,
            len(b_plans),
            p_base_ref=p_next_stay,
            rank_by_boss=rank_by_boss_sim,
            p_boss_ref=p_boss_sim_eff,
            out_states=mega_states,
        )
        if mega_in
        else {}
    )

    def _xf(anc: float, b_s: float, v: float) -> float:
        return max(0.0, min(1.0, v)) if rr_ref is not None else _val_xfer(anc, b_s, v)

    j_rr_out: Optional[float] = None
    rr_sym_data: Optional[Tuple[List[float], List[int], List[Tuple[float, List[Tuple[float, int]]]], float, bool]] = None
    if rr_plan is not None:
        lrr_r, pidx_r, r_rows_r, mono_r = rr_plan
        v_rr_raw = float(_rr_bellman_v4(synth, pidx_r, r_rows_r, scores, int(synth[pidx_r[0]].bankrupt_at), mono_r))
        j_rr_out = _xf(j_fight_stay if lrr_r else j_stay, base_s, v_rr_raw)
        # Calibrated BSYM activates in the multi-roll regime (len(pidx_r) >= 2), or on Boss-reroll floor-capped 1-roll shops.
        if len(pidx_r) >= 2 or (stay_can_rr and (not lrr_r) and p_boss_stay < 0.50):
            vp_r = [float(scores[pi]) for pi in pidx_r]
            if mono_r:
                for k in range(1, len(vp_r)):
                    vp_r[k] = min(vp_r[k], vp_r[k - 1])
            b_at_r = int(synth[pidx_r[0]].bankrupt_at)
            avail_r = [int(synth[pi].money) - b_at_r for pi in pidx_r]
            gains_r = [(w, [(max(0.0, _br_val(br, scores) - vp_r[0]), nc) for br, nc in brs]) for w, brs in r_rows_r]
            rr_sym_data = (vp_r, avail_r, gains_r, v_rr_raw, bool(lrr_r))
            dc_sig["_rr_sym"] = (vp_r, avail_r, gains_r, v_rr_raw, bool(lrr_r), float(base_s), rr_ref is not None)

    def _hall_delta(hp: Tuple[float, int, Tuple[Tuple[Any, ...], ...]]) -> float:
        e_t, b_idx_h, h_br = hp
        if e_t <= 0.0 or not h_br:
            return 0.0
        return float(e_t) * max(0.0, _br_val(h_br, scores) - float(scores[b_idx_h]))

    def _best_br_state(br: Sequence[Tuple[Any, ...]]) -> GameState:
        t_b = max(br, key=lambda t: float(t[0]))
        idx_b = t_b[2] if (len(t_b) == 3 and scores[t_b[2]] > scores[t_b[1]]) else t_b[1]
        return synth[idx_b]

    booster_vals: Dict[int, float] = {}
    has_flash_b = state.has_joker("j_flash")
    root_full_j_b = len(state.jokers) >= int(state.joker_slots)
    root_all_et_full_b = root_full_j_b and all(j.eternal for j in state.jokers)
    for bi, (b, b_idx, lrr_b, _, rows_b, _, hall_b) in enumerate(b_plans):
        hall_bon = _hall_delta(hall_b)
        draw_evs: List[Tuple[float, float, GameState]] = []
        for oi, (w, _, _, picks) in enumerate(rows_b):
            best_br_i = max((br for br, _ in picks), key=lambda br: _br_val(br, scores))
            ev1_i = _br_val(best_br_i, scores)
            mb_v = mega_best.get((bi, oi), -1.0)
            if mb_v > ev1_i and (bi, oi) in mega_states:
                draw_evs.append((w, mb_v, mega_states[(bi, oi)]))
            else:
                draw_evs.append((w, ev1_i, _best_br_state(best_br_i)))
        v_pack_1step = min(1.0, sum(w * ev_i for w, ev_i, _ in draw_evs) + hall_bon)
        v_exp_b = v_pack_1step

        if (
            rr_sym_data is not None
            and (not lrr_b)
            and (not (stay_can_rr and rr_sym_data[4] and int(b.cost) >= 0))
            and rows_b
        ):
            s_post_b = copy.copy(state)
            s_post_b.money = int(state.money) - int(b.cost)
            rm_b, res_b, mk_b = _rr_p_v4(s_post_b, dev_rounds, next_emerg, boss_emerg_rr, rr_boss_active, slot, hs_stay, p_boss=p_boss_stay)
            k_b = _count_rolls(rm_b, int(state.free_rerolls), int(state.reroll_cost), res_b, mk_b)
            if k_b >= 1 and stay_can_rr:
                sc_chk = s_post_b
                k_safe = 0
                for _ in range(k_b):
                    sc_chk = _step_rr(sc_chk, has_flash_b)
                    if not _boss_rr_feasible_v4(sc_chk, slot, hs_stay):
                        break
                    k_safe += 1
                k_b = k_safe
            if k_b >= 1:
                v_skip_b = _br_val(rows_b[0][2], scores)
                cost_pen = max(0.0, float(base_s) - float(v_skip_b))
                vp_r, avail_r, gains_r, v_rr_raw, _ = rr_sym_data
                avail0 = max(1, int(avail_r[0]))
                budget_pen = max(0.0, v_rr_raw - min(float(vp_r[0]), float(base_s))) * (max(0, int(b.cost)) / float(avail0))
                v_rr_b_shifted = _rr_bellman_shifted_v4(vp_r, avail_r, gains_r, int(b.cost), cost_pen, k_b)
                v_rr_b = min(v_rr_b_shifted, v_rr_raw - max(cost_pen, budget_pen))
                lift_0 = max(0.0, float(v_rr_b) - (float(base_s) - cost_pen))
                post_pack_m = int(state.money) - int(b.cost)
                v_exp_b_sym = 0.0
                for w, ev_i, s_i in draw_evs:
                    s_i_full_j = len(s_i.jokers) >= int(s_i.joker_slots)
                    if (
                        ((not root_all_et_full_b) and s_i_full_j and all(j.eternal for j in s_i.jokers))
                        or (int(s_i.money) < post_pack_m)
                    ):
                        lift_i = 0.0
                    elif (not root_full_j_b) and s_i_full_j:
                        lift_i = 0.35 * lift_0
                    else:
                        lift_i = lift_0
                    v_exp_b_sym += w * min(1.0, ev_i + hall_bon + lift_i)
                if v_pack_1step <= float(base_s):
                    v_exp_b_sym = min(v_exp_b_sym, v_rr_raw - max(1e-4, budget_pen))
                v_exp_b = max(v_pack_1step, v_exp_b_sym)

        booster_vals[b_idx] = _xf(j_fight_stay if lrr_b else j_stay, base_s, v_exp_b)

    for ri, (cand, s1_idx, j1_v, jf1, rb_plans, rr1_plan, ov_rows, base_anc, _is_rule_b) in enumerate(r_plans):
        b1_s, anc_ok, anc_bad = (base_s, j_stay, j_fight_stay) if base_anc else (scores[s1_idx], j1_v, jf1)
        is_fool_c = cand.decision.reason == "use c_fool"
        for rbi, (lrr1, _, rows1, _, _, b1_cost, hall1) in enumerate(rb_plans):
            mbi = r_m_keys.get((ri, rbi), -1)
            v_rb = min(
                1.0,
                sum(
                    w
                    * (
                        mega_best.get((mbi, oi), max(_br_val(br, scores) for br, _ in picks))
                        if mbi >= 0
                        else max(_br_val(br, scores) for br, _ in picks)
                    )
                    for oi, (w, _, _, picks) in enumerate(rows1)
                )
                + _hall_delta(hall1),
            )
            if (
                is_fool_c
                and rr_sym_data is not None
                and (not lrr1)
                and (not (stay_can_rr and rr_sym_data[4]))
                and v_rb > b1_s
            ):
                s_rb = copy.copy(synth[s1_idx])
                s_rb.money = int(s_rb.money) - int(b1_cost)
                rm_rb, res_rb, mk_rb = _rr_p_v4(s_rb, dev_rounds, next_emerg, boss_emerg_rr, rr_boss_active, slot, hs_stay, p_boss=p_boss_stay)
                k_rb = _count_rolls(rm_rb, int(s_rb.free_rerolls), int(s_rb.reroll_cost), res_rb, mk_rb)
                if k_rb >= 1 and stay_can_rr:
                    sc_chk = s_rb
                    k_safe = 0
                    for _ in range(k_rb):
                        sc_chk = _step_rr(sc_chk, has_flash_b)
                        if not _boss_rr_feasible_v4(sc_chk, slot, hs_stay):
                            break
                        k_safe += 1
                    k_rb = k_safe
                if k_rb >= 1:
                    vp_r, avail_r, gains_r, v_rr_raw, _ = rr_sym_data
                    spend_rb = max(0, int(state.money) - int(s_rb.money))
                    bpen_rb = max(0.0, v_rr_raw - min(float(vp_r[0]), float(base_s))) * (
                        float(spend_rb) / float(max(1, int(avail_r[0])))
                    )
                    v_rr_rb = min(
                        _rr_bellman_shifted_v4(vp_r, avail_r, gains_r, spend_rb, 0.0, k_rb),
                        v_rr_raw - bpen_rb,
                    )
                    lift_rb = max(0.0, float(v_rr_rb) - float(base_s))
                    v_rb = min(1.0, v_rb + lift_rb)
            cand.j_val = max(cand.j_val, _xf(anc_bad if lrr1 else anc_ok, b1_s, v_rb))
            cand.grounded_j_val = max(cand.grounded_j_val, _xf(anc_bad if lrr1 else anc_ok, b1_s, v_rb))
        if rr1_plan is not None:
            # Post-action `bankrupt_at` fix (e.g., buy/sell `j_credit_card` shifts bankrupt_at -20 <-> 0).
            v_rr1 = _xf(
                anc_bad if rr1_plan[0] else anc_ok,
                b1_s,
                _rr_bellman_v4(synth, rr1_plan[1], rr1_plan[2], scores, int(synth[rr1_plan[1][0]].bankrupt_at), rr1_plan[3]),
            )
            cand.j_val = max(cand.j_val, v_rr1)
            cand.grounded_j_val = max(cand.grounded_j_val, v_rr1)
        if ov_rows is not None:
            v_ov = _xf(anc_ok, b1_s, sum(w * max(_br_val(br, scores) for br, _ in row) for w, row in ov_rows))
            cand.j_val = max(cand.j_val, v_ov)
            cand.grounded_j_val = max(cand.grounded_j_val, v_ov)

    dc_sig["_rr_explicit"] = {id(rp[0]) for rp in r_plans if rp[5] is not None}
    return booster_vals, j_rr_out


# ---------------------------------------------------------------------------
# 6. SHOP Solver (`solve_shop_v4`)
# ---------------------------------------------------------------------------


def _solve_shop_impl_v4(
    state: GameState,
    ctx: V4SolverContext,
    shop_actions_taken: int,
    bought_keys: Set[str],
    prot: Dict[str, int],
) -> V4SearchResult:
    """Exact 1-step J_full + Policy+Q_theta depth-2/3 whole-shop lookahead + V_shop leaves + exact chance."""
    # Fresh per-call signature cache: NEVER reused across shop calls (safe under in-place ability mutations!).
    dc_sig: Dict[Any, Any] = {}
    slot0, _, _, _, _ = next_blind_info(state)
    dev_rounds = remaining_horizon(state)[0]
    n_eff = _n_eff_for_base(state, ctx, sig_cache=dc_sig)
    has_cf = state.has_joker("j_campfire")
    rr_c = 0 if int(state.free_rerolls) > 0 else int(state.reroll_cost)
    has_flash = state.has_joker("j_flash")
    has_pk = _has_active_perkeo(state)
    has_r_invis = any(
        not j.debuff
        and j.key == "j_invisible"
        and int((j.ability or {}).get("invis_rounds", 0) or 0) >= int((j.ability or {}).get("extra", 2) or 2)
        for j in state.jokers
    )
    check_pk = has_pk or any(it.key == "j_perkeo" for it in state.shop_jokers)
    rr_need = rr_c if (rr_c == 0 or state.has_joker("j_astronomer") or has_flash) else rr_c + 1
    can_rr_base = is_legal_payment(state, rr_c) and is_legal_payment(state, rr_need)
    can_rr_b0 = _boss_rr_feasible_v4(state, slot0, 1.5)
    boss_rr_cost_eq: Optional[int] = None
    if (not can_rr_b0) and _has_unused_boss_reroll_voucher(state):
        brr_need_m = _boss_rr_min_cash_v4(state, slot0, 1.5)
        brr_ceq = max(1, brr_need_m - int(state.bankrupt_at))
        if not is_legal_payment(state, brr_ceq):
            boss_rr_cost_eq = brr_ceq
    unaff_costs = [it.cost for it in (*state.shop_jokers, *state.shop_vouchers, *state.shop_boosters) if not is_legal_payment(state, it.cost)]
    if not can_rr_base:
        unaff_costs.append(rr_need)
    if boss_rr_cost_eq is not None:
        unaff_costs.append(boss_rr_cost_eq)
    min_u = min(unaff_costs) if unaff_costs else None
    unaff_targets: Set[int] = set()
    if min_u is not None:
        unaff_targets.add(min_u)
    for it in (*state.shop_jokers, *state.shop_vouchers):
        if not is_legal_payment(state, it.cost):
            unaff_targets.add(int(it.cost))
    if boss_rr_cost_eq is not None:
        unaff_targets.add(boss_rr_cost_eq)

    slots = enumerate_macro_actions_v4(state, phase="SHOP", bought_keys=bought_keys, prot_cons=prot, allow_sells=True)
    exit_idx = find_exit_slot_idx(slots)
    s0_sig = _state_sig(state, dc_sig)
    flat1: List[GameState] = [state]
    s1_map: Dict[Tuple[Any, ...], int] = {s0_sig: 0}
    p0_br = _add_br(flat1, s1_map, apply_perkeo_shop_exit(state), dc_sig) if (has_pk and state.consumables) else ((1.0, 0),)

    n_c0 = len(state.consumables)
    lp = state.last_tarot_planet
    ph = infer_primary_hand(state)[0]
    has_obs_owned = observatory_xmult(state, ph) > 1.0
    weak_lp = (not lp) or (lp == "c_fool") or (lp not in _FOOL_STRONG_LAST and PLANET_HAND_MAP.get(lp) != ph)
    has_tp_src = (
        any(it.set in ("Tarot", "Planet") and it.key != "c_fool" and is_legal_payment(state, it.cost) for it in state.shop_jokers)
        or any(("arcana" in k or "celestial" in k) and is_legal_payment(state, b.cost) for b in state.shop_boosters for k in (f"{b.key} {b.name}".lower(),))
    )
    has_obs_shop = (not state.has_voucher("v_observatory")) and any(
        v.key == "v_observatory" and is_legal_payment(state, v.cost) for v in state.shop_vouchers
    )
    item_by_idx = {_idx1(it, pos): it for pos, it in enumerate(state.shop_jokers, 1)}

    suppressed: Set[int] = set()
    det_specs: List[Tuple[int, Tuple[Tuple[Any, ...], ...], Optional[GameState], bool, bool, Tuple[Tuple[Any, ...], ...], int, bool, bool]] = []
    booster_slots: Dict[int, int] = {}
    reroll_slot_idx = -1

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
        elif at == _AT_HOLD_CONS and "item" in sl.meta and dev_rounds > 0 and not has_pk and not state.has_joker("j_vagabond") and sl.next_state is not None:
            it_h = sl.meta["item"]
            can_hold_h = (it_h.edition == "negative") or (n_c0 < int(state.consumable_slots))
            m_after = int(state.money) - int(it_h.cost)
            if can_hold_h and it_h.key in ("c_hermit", "c_temperance"):
                cap_h = effective_interest_cap(state)
                ttm_h = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
                int_rate = max(1 + ttm_h, int(state.interest_amount or 1))
                int_hld = 0 if (state.deck == "b_green" or cap_h <= 0) else min(cap_h // 5, max(0, m_after) // 5) * int_rate
                if it_h.key == "c_hermit" and m_after < 18:
                    st_ma = copy.copy(state)
                    st_ma.money = m_after
                    exp_liq = int(round(expected_liquid_cash_per_round(st_ma, slot=slot0, hands_saved=1.5)))
                    m_imm = m_after + min(20, max(0, m_after))
                    int_imm = 0 if (state.deck == "b_green" or cap_h <= 0) else min(cap_h // 5, max(0, m_imm) // 5) * int_rate
                    lost_int = max(0, int_imm - int_hld)
                    s_hh = copy.copy(sl.next_state)
                    s_hh.consumables = list(state.consumables)
                    s_hh.consumable_slots = int(state.consumable_slots)
                    s_hh.money = m_after + max(0, min(20, max(0, m_after + max(4, exp_liq))) - lost_int)
                    hh_i = _add_to(flat1, s1_map, s_hh, dc_sig)
                elif it_h.key == "c_temperance":
                    sell_s = temperance_payout_v4(state)
                    exp_s_add = int(round(expected_sell_value_appreciation_per_round(state))) + (
                        3 if (sell_s < 12 and len(state.jokers) < int(state.joker_slots)) else 0
                    )
                    m_imm_t = m_after + sell_s
                    int_imm_t = 0 if (state.deck == "b_green" or cap_h <= 0) else min(cap_h // 5, max(0, m_imm_t) // 5) * int_rate
                    lost_int_t = max(0, int_imm_t - int_hld)
                    net_t = min(50, sell_s + exp_s_add) - lost_int_t
                    if exp_s_add > 0 and net_t > sell_s:
                        s_hh = copy.copy(sl.next_state)
                        s_hh.consumables = list(state.consumables)
                        s_hh.consumable_slots = int(state.consumable_slots)
                        s_hh.money = m_after + net_t
                        hh_i = _add_to(flat1, s1_map, s_hh, dc_sig)
        elif at == _AT_SWAP_JOKER and getattr(sl.decision, "buy_after_sell_use", False) and "item" in sl.meta:
            spawn_n = _spawn_n(state, sl.meta["item"].key, -1)
        elif at == _AT_USE_HELD_CONS and "cons" in sl.meta:
            c = sl.meta["cons"]
            spawn_n = _spawn_n(state, c.key)
            fool_hold = c.key == "c_fool" and int(state.ante) < 8 and (
                ((not lp or lp == "c_fool") and (n_c0 < int(state.consumable_slots) or has_tp_src)) or (weak_lp and has_tp_src)
            )
            if fool_hold or (c.set == "Planet" and PLANET_HAND_MAP.get(c.key) == ph and (has_obs_shop or has_obs_owned)):
                suppressed.add(i)
            if (
                c.key == "c_hermit"
                and int(state.money) < 18
                and dev_rounds > 0
                and not state.has_joker("j_vagabond")
                and not has_pk
                and sl.next_state is not None
            ):
                s_hh = copy.copy(sl.next_state)
                exp_liq = int(round(expected_liquid_cash_per_round(state, slot=slot0, hands_saved=1.5)))
                s_hh.money = int(state.money) + min(20, max(0, int(state.money) + max(4, exp_liq)))
                hh_i = _add_to(flat1, s1_map, s_hh, dc_sig)
        elif at == _AT_SELL_HELD_CONS and "cons" in sl.meta:
            c = sl.meta["cons"]
            ci = int(sl.meta.get("cons_idx", 0))
            unl_rr_b = (not can_rr_b0) and sl.next_state is not None and _boss_rr_feasible_v4(sl.next_state, slot0, 1.5)
            fool_hold = c.key == "c_fool" and int(state.ante) < 8 and (
                ((not lp or lp == "c_fool") and (n_c0 < int(state.consumable_slots) or has_tp_src)) or (weak_lp and has_tp_src)
            )
            if c.key in _HAND_ONLY_KEYS and c.key not in _COMBAT_HOLD_CONS and not has_pk:
                s_pop = _pop_consumable(state, ci)[1]
                if c.key == "c_immolate":
                    pv_raw = expand_immolate_branches(s_pop, in_pack=False)
                elif c.key in ("c_sigil", "c_ouija"):
                    pv_raw = expand_sigil_ouija_uniform(s_pop, c.key, in_pack=False)
                else:
                    pv_raw = expand_hand_preview_branches(s_pop, c.key, c.set, in_pack=False)
                if pv_raw:
                    pv_br = _add_br(flat1, s1_map, pv_raw, dc_sig)
            unl_only = (fool_hold and not unl_rr_b) or (
                c.key == "c_hermit" and int(state.money) < 20 and dev_rounds > 0 and not has_cf and not unl_rr_b
            )
            if (
                c.key == "c_hermit"
                and int(state.money) < 18
                and dev_rounds > 0
                and not state.has_joker("j_vagabond")
                and not has_pk
                and sl.next_state is not None
            ):
                s_hh = copy.copy(sl.next_state)
                exp_liq = int(round(expected_liquid_cash_per_round(state, slot=slot0, hands_saved=1.5)))
                s_hh.money = int(state.money) + min(20, max(0, int(state.money) + max(4, exp_liq)))
                hh_i = _add_to(flat1, s1_map, s_hh, dc_sig)

        br_i = _add_br(flat1, s1_map, _exit_brs(raw_brs, check_pk), dc_sig, spawn_n)
        is_prev_hold = (
            at == _AT_HOLD_CONS
            and "item" in sl.meta
            and sl.meta["item"].key in _HAND_ONLY_KEYS
            and sl.meta["item"].key not in _COMBAT_HOLD_CONS
            and not has_pk
        )
        if is_prev_hold:
            raw_st = apply_hold_consumable(state, item_by_idx[sl.decision.index]) if (has_cf and sl.decision.index in item_by_idx) else None
        else:
            raw_st = raw_brs[0][1] if len(raw_brs) == 1 else None
        det_specs.append((i, br_i, raw_st, is_ha, non_p, pv_br, hh_i, unl_only, is_use_cons))

    # Step 1: ONE batched `_eval_j_full_batch_v4(n_eff)` over `next_round` + ALL 1-step deterministic actions!
    s1_full, s1_fights, s1_combats = _eval_j_full_batch_v4(flat1, ctx, n_eff, sig_cache=dc_sig, shop_batch=True)
    j_stay = float(_br_val(p0_br, s1_full))
    j_fight_stay = float(_br_val(p0_br, s1_fights))
    c0 = s1_combats[0]
    p_n0, p_b0, hs0 = float(c0.p_next), float(c0.p_boss), float(c0.hands_saved)
    p_b0_urg = p_b0
    if dev_rounds > 0:
        per_lim = min(2, dev_rounds)
        exp_per_idxs = [
            ji
            for ji, j in enumerate(state.jokers)
            if not j.debuff
            and not j.hidden
            and j.perishable
            and j.perish_tally is not None
            and 1 <= int(j.perish_tally) <= per_lim
        ]
        if exp_per_idxs:
            s_per = copy.copy(state)
            jl_per = list(state.jokers)
            for ji in exp_per_idxs:
                jc = copy.copy(jl_per[ji])
                jc.perish_tally = 0
                jc.debuff = True
                jl_per[ji] = jc
            s_per.jokers = jl_per
            c_per = evaluate_combat(
                s_per,
                n_samples=min(8, n_eff),
                cache=ctx.combat_cache,
                need_clean=False,
                sig_cache=dc_sig,
            )
            p_b0_urg = min(p_b0, float(c_per.p_boss))
    stay_can_rr_s0 = _boss_rr_feasible_v4(state, slot0, hs0)
    rr_boss_act0 = stay_can_rr_s0 and (
        j_stay > min(j_fight_stay + 0.02, max(j_fight_stay + 1e-4, j_fight_stay * 1.25))
    )
    _rr_big_s0 = dc_sig.get("_rr_big") or {}
    _boss_resc_thr = max(0.25, p_b0 + 0.20)
    _s1_pn_vals = [float(_ci.p_next) for _ci in s1_combats]
    _s1_pb_resc_vals = [
        (
            max(
                float(_ci.p_boss),
                float(_rr_big_s0.get(_state_sig(_si, dc_sig), 0.0)),
            )
            if int(_si.ante) >= int(state.ante)
            else 0.0
        )
        for _si, _ci in zip(flat1, s1_combats)
    ]
    _s1_boss_resc = any(
        _br_val(br_i, _s1_pn_vals) >= 0.85 and _br_val(br_i, _s1_pb_resc_vals) >= _boss_resc_thr
        for si_d, br_i, *_ in det_specs
        if si_d not in suppressed and br_i
    )
    use_boss_pe = (slot0 == "Big") and (p_n0 >= 0.90) and (p_b0 < 0.50) and (not rr_boss_act0) and _s1_boss_resc
    s1_pe = _eff_p(flat1, s1_full, s1_combats, dc_sig, include_boss=use_boss_pe)
    for _i1, _s1 in enumerate(flat1):
        if int(_s1.ante) < int(state.ante):
            s1_pe[_i1] = _same_ante_p_eff_v4(_s1, state, n_eff, ctx, dc_sig, use_boss_pe, s1_pe[_i1])

    # ONE root `score_policy_q_value` call (gives policy_logits, q_neural, v_fast, v_shop)!
    dec_ctx, act_ints, act_nums = encode_decision_and_actions_v4(
        state, slots, phase="SHOP", shop_steps=shop_actions_taken, combat=c0
    )
    pol_logits, q_neural_raw, v_fast_root, v_shop_root, has_q_head = _score_root_v4_heads(
        state, slots, dec_ctx, act_ints, act_nums, c0, ctx, dc_sig=dc_sig
    )
    legal_mask = np.array([i < len(slots) and slots[i].legal for i in range(A_MAX_V4)], dtype=bool)
    log_pi_old = _masked_log_softmax(pol_logits, legal_mask)
    pw = max(0.0, float(ctx.pol_weight))
    qw = (
        max(0.0, float(ctx.q_weight)) * min(1.0, max(0.0, float(dev_rounds)) / 2.0)
        if (has_q_head and q_neural_raw is not None)
        else 0.0
    )
    v_shop_w = max(0.0, float(ctx.v_shop_leaf_weight))
    use_v_shop_leaves = v_shop_w > 0.0 and has_q_head and dev_rounds > 0

    tc_a8 = dev_rounds == 0 and p_n0 < 0.99 and not (state.has_joker("j_bull") or state.has_joker("j_bootstraps"))
    p_surv_herm = min(0.95, p_n0)
    cands1: List[Tuple[int, _ShopCandV4]] = []
    c1_meta: Dict[int, Tuple[float, float, float, float, float, float, float]] = {}
    cand_pe: Dict[int, float] = {}

    for slot_idx, br_i, raw_st, is_ha, non_p, pv_br, hh_i, unl_only, is_use_cons in det_specs:
        sl = slots[slot_idx]
        j1_v = (
            _ha_val([(t[0], s1_full[t[1]], s1_pe[t[1]]) for t in br_i], s1_pe[0])
            if is_ha
            else float(_br_val(br_i, s1_full))
        )
        if tc_a8 and is_use_cons:
            j1_v += sum(
                t[0]
                * (
                    1e-4 * math.log1p(max(0, int(flat1[t[1]].money) - int(state.money)))
                    if int(flat1[t[1]].money) > int(state.money)
                    else 0.0
                )
                for t in br_i
            )
        hold_pen = 0.0
        if pv_br:
            hold_pen = max(0.0, float(_br_val(pv_br, s1_full)) - j_stay)
        elif hh_i >= 0 and p_n0 >= 0.85:
            if sl.act_type == _AT_HOLD_CONS:
                j1_v = max(j1_v, p_surv_herm * float(s1_full[hh_i]) + (1.0 - p_surv_herm) * j1_v)
            else:
                hold_pen = max(0.0, p_surv_herm * float(s1_full[hh_i]) + (1.0 - p_surv_herm) * j_stay - j_stay)

        cand = _ShopCandV4(
            j_val=j1_v,
            decision=sl.decision,
            non_persistent=non_p,
            allow_explore=True,
            state=raw_st,
            hold_pen=hold_pen,
            unlock_floor=j1_v if unl_only else -1.0,
        )
        cands1.append((slot_idx, cand))
        cand_pe[id(cand)] = float(_br_val(br_i, s1_pe))
        if len(br_i) == 1:
            i1 = br_i[0][1]
            c1_meta[id(cand)] = (
                j1_v,
                float(s1_fights[i1]),
                float(s1_combats[i1].p_next),
                float(s1_combats[i1].p_boss),
                float(s1_pe[i1]),
                float(s1_combats[i1].q25_next),
                float(s1_combats[i1].hands_saved),
            )

    # Step 2: Policy + Q_theta-Guided Depth-2 & Depth-3 Whole-Shop Lookahead + V_shop Continuation Leaves!
    q_1step: Dict[int, float] = {si: float(c.j_val - c.hold_pen) for si, c in cands1}

    def _rank_c1(pair: Tuple[int, _ShopCandV4]) -> Tuple[float, float]:
        si, c = pair
        qn_s = float(q_neural_raw[si]) if (has_q_head and q_neural_raw is not None) else 0.0
        return (c.j_val - c.hold_pen + qw * qn_s + pw * float(log_pi_old[si]), c.j_val)

    top_all = sorted(cands1, key=_rank_c1, reverse=True)
    fast_caps = os.environ.get("BALATRO_AI_FAST_SIM") == "1" and dev_rounds > 0
    depth2_k = max(1, int(ctx.depth2_k))
    depth3_k = max(0, int(ctx.depth3_k))
    has_hermit_avail = int(state.money) < 20 and (
        any(c_h.key == "c_hermit" for c_h in state.consumables)
        or any(it.key == "c_hermit" for it in state.shop_jokers)
    )

    if cands1 and (
        len(state.shop_jokers) + len(state.shop_vouchers) >= 2
        or has_cf
        or has_r_invis
        or bool(state.consumables)
        or boss_rr_cost_eq is not None
        or has_hermit_avail
        or any(not is_legal_payment(state, it.cost) for it in (*state.shop_jokers, *state.shop_vouchers))
    ):
        plain_sells = [
            c
            for _, c in top_all
            if c.decision.action == "sell_joker"
            and not c.decision.buy_after_sell_key
            and c.state is not None
        ]
        sb_all = [
            c
            for c in plain_sells
            if has_cf or has_r_invis or (min_u is not None and is_legal_payment(c.state, min_u))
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
        # Depth-2 multi-sell admission: top-2 sells when (a) 2 sells combined reach an unaffordable target `tc`,
        # or (b) cash-doubling `c_hermit` (money < 20) is available in shop/hand!
        if unaff_targets and len(plain_sells) >= 2:
            s_gains = [(c, max(0, int(c.state.money) - int(state.money))) for c in plain_sells]
            sb_multi: List[_ShopCandV4] = []
            for idx_a, (ca, ga) in enumerate(s_gains):
                if ga <= 0:
                    continue
                max_other_g = max((gb for idx_b, (_, gb) in enumerate(s_gains) if idx_b != idx_a), default=0)
                if max_other_g <= 0:
                    continue
                if any(
                    (not is_legal_payment(ca.state, tc))
                    and (int(ca.state.money) + max_other_g - int(ca.state.bankrupt_at) >= tc)
                    for tc in unaff_targets
                ):
                    sb_multi.append(ca)
            for cm in sb_multi[:2]:
                if cm not in sell_boost:
                    sell_boost.append(cm)
        if has_hermit_avail and plain_sells:
            for ch in [c for c in plain_sells if int(c.state.money) > int(state.money)][:2]:
                if ch not in sell_boost:
                    sell_boost.append(ch)
        cons_pin = [
            c
            for _, c in top_all
            if c.state is not None
            and (
                (
                    c.decision.action == "sell_consumable"
                    and (has_cf or n_c0 >= int(state.consumable_slots) or (min_u is not None and is_legal_payment(c.state, min_u)))
                )
                or (c.decision.action == "use_consumable" and (int(c.state.money) > int(state.money) or len(state.consumables) >= 2))
            )
        ]
        spec_pin = [
            c
            for _, c in top_all
            if c.state is not None
            and (
                c.decision.reason
                in (
                    "voucher v_clearance_sale",
                    "voucher v_liquidation",
                    "voucher v_antimatter",
                    "voucher v_crystal_ball",
                    "voucher v_observatory",
                    "voucher v_overstock_norm",
                    "voucher v_overstock_plus",
                    "use c_hermit",
                    "use c_temperance",
                    "buy j_credit_card",
                    "buy j_astronomer",
                    "buy j_chaos",
                )
                or (
                    has_cf
                    and c.decision.action == "buy_joker"
                    and (
                        c.decision.reason.startswith("hold ")
                        or (c.decision.index in item_by_idx and int(item_by_idx[c.decision.index].cost) <= 2)
                    )
                )
            )
        ]
        pin: List[_ShopCandV4] = []
        pin_seen: Set[int] = set()
        for cp in sell_boost + cons_pin + spec_pin:
            if id(cp) not in pin_seen:
                pin_seen.add(id(cp))
                pin.append(cp)

        rest = [
            c
            for _, c in top_all
            if c.state is not None
            and id(c) not in pin_seen
            and (c.decision.action != "sell_joker" or bool(c.decision.buy_after_sell_key))
            and not (fast_caps and c.decision.reason.startswith(("hold ", "buy card ")))
        ]
        k2_lim = min(5, depth2_k) if fast_caps else depth2_k
        expand_pool = pin + rest[: max(0, k2_lim - len(pin))]
        known_sig_jp = {sig: (float(s1_full[idx]), float(s1_pe[idx])) for sig, idx in s1_map.items()}

        u2_states: List[GameState] = []
        u2_sig: Dict[Tuple[Any, ...], int] = {}
        u2_plans: List[Tuple[_ShopCandV4, float, bool, bool, Optional[GameState], List[Tuple[float, bool, Any]]]] = []

        for c1 in expand_pool:
            assert c1.state is not None
            jb_flip = (
                c1.decision.action == "buy_joker"
                and len(c1.state.jokers) > len(state.jokers)
                and (
                    c1.state.jokers[-1].rental
                    or c1.state.jokers[-1].key == "j_diet_cola"
                    or (has_cf and int(c1.state.jokers[-1].cost) <= 2)
                )
            )
            s2_bk = (
                bought_keys | {j.key for j in state.jokers if not j.rental and j.key != "j_diet_cola"}
                if (jb_flip and not has_cf and not has_r_invis)
                else bought_keys
            )
            allow_s2_all = has_cf or has_r_invis or jb_flip
            s2_actions = _shelf_actions_v4(c1.state, allow_s2_all, s2_bk, has_cf, False)
            # Allow 1 follow-up sell in Depth-2 when c1 was a sell moving toward an unaffordable target (or Hermit < $20)!
            if (
                not allow_s2_all
                and c1.decision.action == "sell_joker"
                and not c1.decision.buy_after_sell_key
                and int(c1.state.money) > int(state.money)
                and (
                    any(not is_legal_payment(c1.state, tc) for tc in unaff_targets)
                    or (has_hermit_avail and int(c1.state.money) < 20)
                )
            ):
                cand_s2_sells = [
                    (vi2, ns2)
                    for vi2, ns2 in _sold_bases(c1.state)
                    if c1.state.jokers[vi2].key not in s2_bk
                    and int(ns2.money) > int(c1.state.money)
                    and (
                        any(not is_legal_payment(c1.state, tc) and is_legal_payment(ns2, tc) for tc in unaff_targets)
                        or (has_hermit_avail and int(c1.state.money) < 20)
                    )
                ]
                if cand_s2_sells:
                    if len(cand_s2_sells) > 1:
                        f_s2 = _m_fast_v4(ctx, [ns2 for _, ns2 in cand_s2_sells], dc_sig)
                        best_k2 = max(
                            range(len(cand_s2_sells)),
                            key=lambda k: (f_s2[k], int(cand_s2_sells[k][1].money)),
                        )
                        best_vi2, best_ns2 = cand_s2_sells[best_k2]
                    else:
                        best_vi2, best_ns2 = cand_s2_sells[0]
                    s2_actions.append((expand_sell_joker_branches(c1.state, best_vi2, best_ns2), None, False, False))

            for s2_brs, s2_dec, s2_np, _ in s2_actions:
                ex2 = _exit_brs(s2_brs, check_pk)
                if len(ex2) == 1 and (sig := _state_sig(ex2[0][1], dc_sig)) in known_sig_jp:
                    if c1.decision.action not in ("sell_joker", "sell_consumable") or c1.decision.buy_after_sell_key:
                        jv_k, pe_k = known_sig_jp[sig]
                        if jv_k > c1.j_val:
                            c1.j_val = jv_k
                            cand_pe[id(c1)] = max(cand_pe.get(id(c1), 0.0), pe_k)
                        c1.grounded_j_val = max(c1.grounded_j_val, jv_k)
                    continue
                refs = [
                    (w, True, known_sig_jp[sig])
                    if (sig := _state_sig(sb, dc_sig)) in known_sig_jp
                    else (w, False, _add_to(u2_states, u2_sig, sb, dc_sig))
                    for w, sb in ex2
                ]
                p_c1 = c1_meta.get(id(c1), (0.0, 0.0, 0.0, 0.0, s1_pe[0], 0.0, 0.0))[4]
                u2_plans.append((c1, p_c1, s2_dec is not None, s2_np, s2_brs[0][1] if len(s2_brs) == 1 else None, refs))

        if u2_states:
            u2_cap = 8 if fast_caps else 24
            p_base_safe = float(s1_pe[0])

            def _v_shop_leaf_val(j_exit: float, p_leaf_eff: float, vf_val: float, vs_val: float) -> float:
                """Apply survival-safe paired Bellman continuation lift `j_exit + w * p_eff * max(0, vs - vf)`."""
                if p_leaf_eff < p_base_safe - 0.15:
                    return float(j_exit)
                if not ((vs_val > v_shop_root + 1e-4) or (j_exit >= j_stay - 1e-4)):
                    return float(j_exit)
                p_cl = max(0.0, min(1.0, float(p_leaf_eff)))
                return max(0.0, min(1.0, float(j_exit) + v_shop_w * p_cl * max(0.0, float(vs_val) - float(vf_val))))

            if dev_rounds > 0 and len(u2_states) > u2_cap:
                # Fast WHOLE-PLAN V_fast screening only (never calls `_score_v_shop_batch` on unscreened `u2_states`!).
                screen_u2 = np.asarray(_m_fast_v4(ctx, u2_states, dc_sig), dtype=np.float32)

                plan_scores: List[Tuple[float, int, Set[int]]] = []
                for pi_idx, (_, _, _, _, _, refs) in enumerate(u2_plans):
                    need_idxs = {int(v) for _, is_k, v in refs if not is_k}
                    exp_s = sum(w * (float(v[0]) if is_k else float(screen_u2[int(v)])) for w, is_k, v in refs)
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
                u2_f, _, u2_c = _eval_j_full_batch_v4(u2_sel, ctx, n_eff, sig_cache=dc_sig, shop_batch=True)
                u2_pe = _eff_p(u2_sel, u2_f, u2_c, dc_sig, include_boss=use_boss_pe)
                u2_pe_sa = [
                    _same_ante_p_eff_v4(_s2, state, n_eff, ctx, dc_sig, use_boss_pe, _pe2)
                    if int(_s2.ante) < int(state.ante)
                    else _pe2
                    for _s2, _pe2 in zip(u2_sel, u2_pe)
                ]

                # Score ONLY surviving survival-safe mid-shop continuation leaves with convex V_shop lift!
                u2_leaf_vals = list(u2_f)
                if use_v_shop_leaves:
                    need_vs_pos = [
                        pos_k
                        for pos_k in range(len(u2_sel))
                        if float(u2_pe[pos_k]) >= p_base_safe - 0.15 and _has_mid_shop_continuation(u2_sel[pos_k])
                    ]
                    if need_vs_pos:
                        vf_sub, vs_sub = _score_v_shop_batch(
                            [u2_sel[pos_k] for pos_k in need_vs_pos],
                            ctx,
                            shop_steps=shop_actions_taken + 2,
                            combats=[u2_c[pos_k] for pos_k in need_vs_pos],
                        )
                        for pos_k, vf_val, vs_val in zip(need_vs_pos, vf_sub, vs_sub):
                            u2_leaf_vals[pos_k] = _v_shop_leaf_val(
                                float(u2_f[pos_k]), float(u2_pe[pos_k]), float(vf_val), float(vs_val)
                            )

                jp2_map = dict(zip(top_u2, zip(u2_leaf_vals, u2_pe_sa)))
                jp2_ground_map = dict(zip(top_u2, zip(u2_f, u2_pe_sa)))
                d3_best: Dict[Tuple[int, int], Tuple[float, _ShopCandV4, GameState]] = {}

                for c1, p_c1, is_ha, s2_np, s2_raw, refs in u2_plans:
                    if not all(is_k or (v in jp2_map) for _, is_k, v in refs):
                        continue
                    wjp = [(w, *(v if is_k else jp2_map[v])) for w, is_k, v in refs]
                    v2 = _ha_val(wjp, p_c1) if is_ha else sum(w * j for w, j, _ in wjp)
                    p2_plan = sum(w * p for w, _, p in wjp)
                    wjp_g = [(w, *(v if is_k else jp2_ground_map[v])) for w, is_k, v in refs]
                    v2_g = _ha_val(wjp_g, p_c1) if is_ha else sum(w * j for w, j, _ in wjp_g)
                    if v2_g > c1.grounded_j_val:
                        c1.grounded_j_val = v2_g
                        c1.non_persistent = c1.non_persistent or (s2_np and c1.decision.action == "sell_consumable")
                    if v2 > c1.j_val:
                        c1.j_val = v2
                        cand_pe[id(c1)] = max(cand_pe.get(id(c1), 0.0), float(p2_plan))
                    if (
                        depth3_k > 0
                        and s2_raw is not None
                        and _has_mid_shop_continuation(s2_raw)
                        and (len(s2_raw.shop_jokers) + len(s2_raw.shop_vouchers) >= 1 or bool(s2_raw.consumables) or has_cf)
                    ):
                        s2_prio = (
                            1
                            if (
                                (c1.state is not None and len(s2_raw.vouchers) > len(c1.state.vouchers))
                                or any(
                                    (not is_legal_payment(state, it.cost)) and is_legal_payment(s2_raw, it.cost)
                                    for it in (*s2_raw.shop_jokers, *s2_raw.shop_vouchers)
                                )
                            )
                            else 0
                        )
                        d3_key = (id(c1), s2_prio)
                        if v2 > d3_best.get(d3_key, (-1.0, c1, s2_raw))[0]:
                            d3_best[d3_key] = (v2, c1, s2_raw)

                # Depth-3 expansion over top `depth3_k` whole-shop chains, deduplicated against Step 1 AND Depth 2!
                if d3_best and depth3_k > 0:
                    d3_ranked = sorted(
                        d3_best.items(),
                        key=lambda kv: (
                            kv[0][1],
                            1
                            if kv[1][1].decision.reason
                            in ("voucher v_clearance_sale", "voucher v_liquidation", "use c_hermit", "use c_temperance")
                            else 0,
                            kv[1][0],
                        ),
                        reverse=True,
                    )[:depth3_k]
                    known_d3_jp: Dict[Tuple[Any, ...], Tuple[float, float, float]] = {
                        sig: (jv1, jv1, pe1) for sig, (jv1, pe1) in known_sig_jp.items()
                    }
                    for sig2, u2_idx in u2_sig.items():
                        if u2_idx in jp2_map:
                            known_d3_jp[sig2] = (
                                float(jp2_map[u2_idx][0]),
                                float(jp2_ground_map[u2_idx][0]),
                                float(jp2_map[u2_idx][1]),
                            )
                    u3_st: List[GameState] = []
                    u3_m: Dict[Tuple[Any, ...], int] = {}
                    u3_p: List[Tuple[_ShopCandV4, List[Tuple[float, bool, Any]]]] = []
                    for _, (_, c1, s2_raw) in d3_ranked:
                        for s3_brs, _, _, _ in _shelf_actions_v4(s2_raw, has_cf, bought_keys, has_cf, False):
                            ex3 = _exit_brs(s3_brs, check_pk)
                            if len(ex3) == 1:
                                sig3 = _state_sig(ex3[0][1], dc_sig)
                                if sig3 in known_d3_jp:
                                    jl3, jg3, pe3 = known_d3_jp[sig3]
                                    if c1.decision.action not in ("sell_joker", "sell_consumable") or c1.decision.buy_after_sell_key:
                                        if jl3 > c1.j_val:
                                            c1.j_val = jl3
                                            cand_pe[id(c1)] = max(cand_pe.get(id(c1), 0.0), pe3)
                                        c1.grounded_j_val = max(c1.grounded_j_val, jg3)
                                    continue
                                if sig3 in u2_sig:
                                    continue
                            refs3: List[Tuple[float, bool, Any]] = []
                            skip_plan3 = False
                            for w3, sb3 in ex3:
                                sig3 = _state_sig(sb3, dc_sig)
                                if sig3 in known_d3_jp:
                                    refs3.append((w3, True, known_d3_jp[sig3]))
                                elif sig3 in u2_sig:
                                    skip_plan3 = True
                                    break
                                else:
                                    refs3.append((w3, False, _add_to(u3_st, u3_m, sb3, dc_sig)))
                            if (not skip_plan3) and refs3:
                                if all(is_k for _, is_k, _ in refs3):
                                    v3_g = sum(w * ref[1] for w, _, ref in refs3)
                                    v3 = sum(w * ref[0] for w, _, ref in refs3)
                                    p3 = sum(w * ref[2] for w, _, ref in refs3)
                                    c1.grounded_j_val = max(c1.grounded_j_val, float(v3_g))
                                    if float(v3) > c1.j_val:
                                        c1.j_val = float(v3)
                                        cand_pe[id(c1)] = max(cand_pe.get(id(c1), 0.0), float(p3))
                                else:
                                    u3_p.append((c1, refs3))
                    if u3_st:
                        u3_cap = 6 if fast_caps else 16
                        if dev_rounds > 0 and len(u3_st) > u3_cap:
                            f_u3 = np.asarray(_m_fast_v4(ctx, u3_st, dc_sig), dtype=np.float32)
                            u3_ps: List[Tuple[float, int, Set[int]]] = []
                            for p3_i, (_, refs3) in enumerate(u3_p):
                                need3 = {int(ref) for _, is_k, ref in refs3 if not is_k}
                                exp3 = sum(w * (float(ref[0]) if is_k else float(f_u3[int(ref)])) for w, is_k, ref in refs3)
                                u3_ps.append((exp3, p3_i, need3))
                            u3_ps.sort(key=lambda x: x[0], reverse=True)
                            sel3: Set[int] = set()
                            for _, _, need3 in u3_ps:
                                nc3 = len(need3 - sel3)
                                if nc3 == 0 or len(sel3) + nc3 <= u3_cap:
                                    sel3.update(need3)
                            top_u3 = sorted(sel3)
                        else:
                            top_u3 = list(range(len(u3_st)))

                        if top_u3:
                            u3_sel = [u3_st[idx] for idx in top_u3]
                            u3_f, _, u3_c = _eval_j_full_batch_v4(u3_sel, ctx, n_eff, sig_cache=dc_sig, shop_batch=True)
                            u3_pe = _eff_p(u3_sel, u3_f, u3_c, dc_sig, include_boss=use_boss_pe)
                            u3_pe_sa = [
                                _same_ante_p_eff_v4(_s3, state, n_eff, ctx, dc_sig, use_boss_pe, _pe3)
                                if int(_s3.ante) < int(state.ante)
                                else _pe3
                                for _s3, _pe3 in zip(u3_sel, u3_pe)
                            ]
                            u3_ground_map: Dict[int, float] = {u_idx: float(jv3) for u_idx, jv3 in zip(top_u3, u3_f)}
                            u3_pe_map: Dict[int, float] = {u_idx: float(pe3) for u_idx, pe3 in zip(top_u3, u3_pe_sa)}
                            u3_vals_map: Dict[int, float] = dict(u3_ground_map)
                            if use_v_shop_leaves:
                                cont3 = [
                                    pos_k
                                    for pos_k, s3 in enumerate(u3_sel)
                                    if float(u3_pe[pos_k]) >= p_base_safe - 0.15 and _has_mid_shop_continuation(s3)
                                ]
                                if cont3:
                                    vf3, vs3 = _score_v_shop_batch(
                                        [u3_sel[pos_k] for pos_k in cont3],
                                        ctx,
                                        shop_steps=shop_actions_taken + 3,
                                        combats=[u3_c[pos_k] for pos_k in cont3],
                                    )
                                    for pos_k, vf_val, vs_val in zip(cont3, vf3, vs3):
                                        u_idx = top_u3[pos_k]
                                        u3_vals_map[u_idx] = _v_shop_leaf_val(
                                            u3_ground_map[u_idx], float(u3_pe[pos_k]), float(vf_val), float(vs_val)
                                        )
                            for c1, refs3 in u3_p:
                                if all(is_k or (int(ref) in u3_vals_map) for _, is_k, ref in refs3):
                                    v3_g = sum(w * (float(ref[1]) if is_k else u3_ground_map[int(ref)]) for w, is_k, ref in refs3)
                                    v3 = sum(w * (float(ref[0]) if is_k else u3_vals_map[int(ref)]) for w, is_k, ref in refs3)
                                    p3 = sum(w * (float(ref[2]) if is_k else u3_pe_map[int(ref)]) for w, is_k, ref in refs3)
                                    c1.grounded_j_val = max(c1.grounded_j_val, float(v3_g))
                                    if float(v3) > c1.j_val:
                                        c1.j_val = float(v3)
                                        cand_pe[id(c1)] = max(cand_pe.get(id(c1), 0.0), float(p3))

    # Step 3: Exact All-Draws Batched Boosters & Multi-Roll Rerolls + Calibrated BSYM!
    def _k_of(s: GameState, j1: float, jf: float, pn: float, pb: float, hs: float = 0.0) -> int:
        ra = _boss_rr_feasible_v4(s, slot0, hs) and j1 > min(jf + 0.02, max(jf + 1e-4, jf * 1.25))
        rm, r0, mk = _rr_p_v4(
            s,
            dev_rounds,
            (not ra) and ((dev_rounds == 0 and pn < 0.98) or (dev_rounds > 0 and pn < 0.85)),
            (not ra) and (int(s.ante) >= 2) and (pb < _boss_emerg_rr_thr(int(s.ante), slot0)),
            ra,
            slot0,
            hs,
            p_boss=pb,
        )
        return _count_rolls(rm, int(s.free_rerolls), int(s.reroll_cost), r0, mk)

    k0 = _k_of(state, j_stay, j_fight_stay, p_n0, p_b0_urg, hs0)
    is_term = dev_rounds == 0 and p_n0 < 0.995 and j_stay < 0.995
    eps = _eps(j_stay, is_term)
    rr_sup = j_stay + max(eps, 2e-5)
    rr_sup_margin = max(rr_sup, j_stay + 0.02)

    # Use grounded exit values (excluding V_shop-only leaf speculation & un-unlocked unl_only) for reroll gating!
    def _cand_unlock_ok(c: _ShopCandV4) -> bool:
        return c.unlock_floor < 0.0 or c.grounded_j_val > c.unlock_floor + _eps(c.unlock_floor, is_term)

    def _can_suppress_rr(si: int, c: _ShopCandV4) -> bool:
        if not c.non_persistent:
            return False
        sl = slots[si]
        it = sl.meta.get("item")
        if it is not None and bool(getattr(it, "eternal", False)):
            return False
        if (
            sl.act_type == _AT_BUY_JOKER
            and it is not None
            and it.set == "Joker"
            and it.edition != "negative"
            and (len(state.jokers) + 1 >= int(state.joker_slots))
        ):
            return False
        if sl.act_type == _AT_SWAP_JOKER and len(state.jokers) >= int(state.joker_slots):
            return False
        return True

    pre_step3_q: Dict[int, float] = {si: float(c.grounded_j_val - c.hold_pen) for si, c in cands1}
    allow_rr0 = (qw > 0.0) or not any(
        _can_suppress_rr(si, c)
        and _cand_unlock_ok(c)
        and si not in suppressed
        and pre_step3_q[si] > rr_sup_margin
        for si, c in cands1
    )

    roots: List[Tuple[Any, ...]] = []
    root_seen: Set[int] = set()

    def _add_root(
        c: _ShopCandV4,
        s1: GameState,
        ar: bool,
        bl: Sequence[ShopItem],
        ov: bool = False,
        ba: bool = False,
        is_rule_b: bool = False,
    ) -> None:
        if id(c) not in root_seen:
            root_seen.add(id(c))
            m = c1_meta.get(id(c), (c.j_val, c.j_val, p_n0, p_b0, s1_pe[0], 0.0, hs0))
            roots.append((c, s1, m[0], m[1], m[2], m[3], m[6], ar, list(bl), ov, ba, is_rule_b))

    # General Step-3 roots:
    # (a) ANY non-plain-sell step-1 action that strictly increases money/free_rerolls/joker_slots/consumable_slots,
    #     or reduces bankrupt_at or shop/booster/reroll cost (plus voucher pool/overstock modifiers);
    # (b) top-K=1 affordable buy_joker/buy_voucher candidate that still leaves legal payment for a shelf booster
    #     (`ar_b=False`, `<=8` CRN draws, excluded from `mega_in`).
    s0_rr_c = 0 if int(state.free_rerolls) > 0 else int(state.reroll_cost)
    s0_b_cost = sum(int(b.cost) for b in state.shop_boosters)
    s0_j_by_sid = {int(it.sort_id or idx): int(it.cost) for idx, it in enumerate(state.shop_jokers, 1)}
    inc_swap_cands: List[Tuple[float, _ShopCandV4, GameState, bool, List[ShopItem]]] = []

    for si_t, c in top_all:
        sl_t = slots[si_t]
        r_c, dec_c = c.decision.reason, c.decision
        is_fool_root = (
            lp in _FOOL_STRONG_LAST
            and (
                (sl_t.act_type == _AT_USE_HELD_CONS and "cons" in sl_t.meta and sl_t.meta["cons"].key == "c_fool")
                or (sl_t.act_type == _AT_BUY_USE_CONS and "item" in sl_t.meta and sl_t.meta["item"].key == "c_fool")
            )
        )
        s1 = c.state
        if s1 is None:
            if is_fool_root and state.shop_boosters:
                s1 = (
                    apply_use_held_consumable(state, int(sl_t.meta.get("cons_idx", 0)))
                    if sl_t.act_type == _AT_USE_HELD_CONS
                    else apply_buy_and_use_consumable(state, sl_t.meta["item"])
                )
            if s1 is None:
                continue
        if (dec_c.action == "sell_joker" and not dec_c.buy_after_sell_key) or dec_c.action == "sell_consumable":
            continue
        # Zero-net-cost rental buy-use-sell flip (e.g. rental Chaos free reroll / rental Astronomer free Celestial pack)
        if (
            dec_c.action == "buy_joker"
            and len(s1.jokers) > len(state.jokers)
            and (lj := s1.jokers[-1]).rental
            and not lj.eternal
            and int(lj.sell_cost) >= int(lj.cost)
        ):
            if int(s1.free_rerolls) > int(state.free_rerolls):
                sc_ch = copy.copy(state)
                sc_ch.free_rerolls = int(s1.free_rerolls)
                if (rr0 := dc_sig.get("_rr", {}).get(s0_sig)) is not None:
                    dc_sig["_rr"][_state_sig(sc_ch, dc_sig)] = rr0
                _add_root(c, sc_ch, True, (), False, True)
                continue
            free_b = [b1 for b0, b1 in zip(state.shop_boosters, s1.shop_boosters) if b0.cost > 0 and b1.cost == 0]
            if free_b:
                sc_as = copy.copy(state)
                sc_as.shop_boosters = free_b
                _add_root(c, sc_as, False, free_b, False, True)
                continue

        inc_money = int(s1.money) > int(state.money)
        inc_free_rr = int(s1.free_rerolls) > int(state.free_rerolls)
        inc_jslots = int(s1.joker_slots) > int(state.joker_slots)
        inc_cslots = int(s1.consumable_slots) > int(state.consumable_slots)
        red_bankrupt = int(s1.bankrupt_at) < int(state.bankrupt_at)
        s1_rr_c = 0 if int(s1.free_rerolls) > 0 else int(s1.reroll_cost)
        red_rr_cost = s1_rr_c < s0_rr_c or int(s1.reroll_cost) < int(state.reroll_cost)
        red_booster_cost = (len(s1.shop_boosters) == len(state.shop_boosters) and sum(int(b.cost) for b in s1.shop_boosters) < s0_b_cost) or any(
            int(b1.cost) < int(b0.cost) for b0, b1 in zip(state.shop_boosters, s1.shop_boosters) if b0.key == b1.key
        )
        red_shop_cost = any(
            int(it.cost) < s0_j_by_sid[sid]
            for idx, it in enumerate(s1.shop_jokers, 1)
            if (sid := int(it.sort_id or idx)) in s0_j_by_sid
        )
        vk = r_c[8:] if r_c.startswith("voucher ") else ""
        is_v_pool = bool(vk) and (vk in _V_PACK_SPEC) and not (vk in ("v_hone", "v_glow_up") and dev_rounds == 0)
        is_fool_pack = is_fool_root and any(is_legal_payment(s1, b.cost) for b in s1.shop_boosters)

        if not (
            inc_money
            or inc_free_rr
            or inc_jslots
            or inc_cslots
            or red_bankrupt
            or red_rr_cost
            or red_booster_cost
            or red_shop_cost
            or is_v_pool
            or is_fool_pack
        ):
            continue

        # Pure bankrupt_at reduction only (e.g. Credit Card): only add when it unlocks a booster/reroll or low cash
        if red_bankrupt and not (
            inc_money or inc_free_rr or inc_jslots or inc_cslots or red_rr_cost or red_booster_cost or red_shop_cost or is_v_pool
        ):
            unl_b_cc = [b for b in s1.shop_boosters if not is_legal_payment(state, b.cost) and is_legal_payment(s1, b.cost)]
            unl_r_cc = (not can_rr_base or int(state.money) < 12) and is_legal_payment(s1, rr_need)
            if unl_b_cc or unl_r_cc:
                _add_root(c, s1, unl_r_cc, unl_b_cc, False, False)
            continue

        if inc_money:
            ar_c = allow_rr0 or not any(
                o is not c
                and (o.decision.area, o.decision.index) != (dec_c.area, dec_c.index)
                and _can_suppress_rr(osi, o)
                and _cand_unlock_ok(o)
                and (o.grounded_j_val - o.hold_pen) > rr_sup_margin
                for osi, o in cands1
            )
            if (
                s1.shop_boosters
                or _k_of(s1, *c1_meta.get(id(c), (c.j_val, c.j_val, p_n0, p_b0, 0.0, 0.0, hs0))[:4], hs0) > k0
                or (not can_rr_base and is_legal_payment(s1, rr_need))
                or dev_rounds == 0
            ):
                bl_m = [b for b in s1.shop_boosters if is_legal_payment(s1, b.cost)]
                if dec_c.action == "sell_joker" and dec_c.buy_after_sell_key:
                    inc_swap_cands.append((float(c.grounded_j_val), c, s1, ar_c, bl_m))
                else:
                    _add_root(c, s1, ar_c, bl_m)
            continue

        ov_f = vk in ("v_overstock_norm", "v_overstock_plus")
        s1_rr_need = s1_rr_c if (s1_rr_c == 0 or s1.has_joker("j_astronomer") or s1.has_joker("j_flash")) else s1_rr_c + 1
        can_rr_s1 = is_legal_payment(s1, s1_rr_c) and is_legal_payment(s1, s1_rr_need)
        if inc_free_rr or red_rr_cost:
            ar_a = can_rr_s1
        elif vk in ("v_telescope", "v_omen_globe", "v_antimatter", "v_crystal_ball") or is_fool_pack:
            ar_a = False
        else:
            ar_a = allow_rr0 and can_rr_s1
        bl_a = [
            b
            for b in s1.shop_boosters
            if is_legal_payment(s1, b.cost)
            and (vk != "v_telescope" or "celestial" in f"{b.name} {b.key}".lower())
            and (vk != "v_omen_globe" or "arcana" in f"{b.name} {b.key}".lower())
            and (vk not in ("v_hone", "v_glow_up") or "buffoon" in f"{b.name} {b.key}".lower() or "standard" in f"{b.name} {b.key}".lower())
        ]
        if bl_a or ov_f or ar_a:
            _add_root(c, s1, ar_a, bl_a, ov_f)

    if inc_swap_cands:
        _, c_sw, s1_sw, ar_sw, bl_sw = max(inc_swap_cands, key=lambda x: x[0])
        _add_root(c_sw, s1_sw, ar_sw, bl_sw, is_rule_b=True)

    # Rule (b): top-K affordable buy_joker/buy_voucher candidates leaving legal payment for a shelf booster
    # (K=2 on terminal Ante-8 Boss shops `dev_rounds == 0`, K=1 otherwise).
    rule_b_cap = 2 if dev_rounds == 0 else 1
    rule_b_added = 0
    for _, c in top_all:
        if rule_b_added >= rule_b_cap:
            break
        if c.state is None or id(c) in root_seen:
            continue
        dec_c = c.decision
        if dec_c.action not in ("buy_joker", "buy_voucher"):
            continue
        s1 = c.state
        if (
            dec_c.action == "buy_joker"
            and len(s1.jokers) > len(state.jokers)
            and len(s1.jokers) >= int(s1.joker_slots)
            and c.j_val < j_stay - 1e-4
        ):
            continue
        bl_b = [b for b in s1.shop_boosters if is_legal_payment(s1, b.cost)]
        ar_b = False
        if bl_b:
            _add_root(c, s1, ar_b, bl_b, is_rule_b=True)
            rule_b_added += 1

    sb_cands = [c for _, c in cands1 if c.decision.action == "sell_joker" and not c.decision.buy_after_sell_key and c.state is not None]
    if min_u is not None and sb_cands:
        for bc in sorted({b.cost for b in state.shop_boosters if not is_legal_payment(state, b.cost)}):
            sc_b = max(
                (c for c in sb_cands if is_legal_payment(c.state, bc)),
                key=lambda c: (c1_meta.get(id(c), (c.j_val,))[0], int(c.state.money)),
                default=None,
            )
            if sc_b is not None:
                _add_root(sc_b, sc_b.state, allow_rr0 or not can_rr_base, [b for b in state.shop_boosters if is_legal_payment(sc_b.state, b.cost)])
        if not can_rr_base:
            sc_r = max(
                (c for c in sb_cands if is_legal_payment(c.state, rr_need)),
                key=lambda c: (c1_meta.get(id(c), (c.j_val,))[0], int(c.state.money)),
                default=None,
            )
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
                c
                for c in sb_cands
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
        if sb_t is not None and sb_t.state is not None:
            _add_root(
                sb_t,
                sb_t.state,
                True,
                [b for b in sb_t.state.shop_boosters if is_legal_payment(sb_t.state, b.cost)],
            )

    booster_vals, j_rr_val = _eval_boosters_and_reroll_v4(
        state,
        ctx,
        dev_rounds,
        j_stay,
        j_fight_stay,
        dc_sig,
        allow_reroll=allow_rr0,
        p_next_stay=p_n0,
        p_boss_stay=p_b0_urg,
        hs_stay=hs0,
        shelf_roots=roots,
        p_boss_sim=p_b0,
    )

    # Assemble Q_tree[48] & per-slot immediate combat survival `p_eff_shop[48]` across ALL legal actions!
    q_tree = np.zeros(A_MAX_V4, dtype=np.float32)
    p_eff_shop = np.full(A_MAX_V4, np.nan, dtype=np.float32)
    q_tree[exit_idx] = np.float32(j_stay)
    p_eff_shop[exit_idx] = np.float32(_br_val(p0_br, s1_pe))
    for slot_idx, c in cands1:
        if c.unlock_floor >= 0.0 and c.grounded_j_val <= c.unlock_floor + _eps(c.unlock_floor, is_term):
            suppressed.add(slot_idx)
            q_tree[slot_idx] = np.float32(max(0.0, c.unlock_floor - 0.05))
        else:
            q_tree[slot_idx] = np.float32(max(0.0, c.j_val - c.hold_pen))
        if id(c) in cand_pe:
            p_eff_shop[slot_idx] = np.float32(cand_pe[id(c)])

    has_cash_scaler_s0 = state.has_joker("j_bull") or state.has_joker("j_bootstraps")
    b_by_idx = {_idx1(b, bi): b for bi, b in enumerate(state.shop_boosters, 1)}
    p_lrr_s0 = min(p_n0, p_b0) if (use_boss_pe or (slot0 == "Big" and rr_boss_act0 and p_b0 < 0.50)) else p_n0
    for b_idx, slot_idx in booster_slots.items():
        if b_idx in booster_vals:
            q_tree[slot_idx] = np.float32(booster_vals[b_idx])
        else:
            q_tree[slot_idx] = np.float32(max(0.0, j_stay - 0.05))
        b_it = b_by_idx.get(b_idx)
        if b_it is not None:
            sp_b = copy.copy(state)
            sp_b.money = int(state.money) - int(b_it.cost)
            lrr_b = stay_can_rr_s0 and (not _boss_rr_feasible_v4(sp_b, slot0, hs0))
            if lrr_b:
                p_eff_shop[slot_idx] = np.float32(p_lrr_s0)
            elif not has_cash_scaler_s0:
                p_eff_shop[slot_idx] = np.float32(max(float(s1_pe[0]), float(q_tree[slot_idx])))

    if reroll_slot_idx >= 0:
        if j_rr_val is not None:
            q_tree[reroll_slot_idx] = np.float32(j_rr_val)
            sr_chk = _step_rr(state, has_flash)
            lrr_rr = stay_can_rr_s0 and (not _boss_rr_feasible_v4(sr_chk, slot0, hs0))
            if lrr_rr:
                p_eff_shop[reroll_slot_idx] = np.float32(p_lrr_s0)
            elif not has_cash_scaler_s0:
                p_eff_shop[reroll_slot_idx] = np.float32(max(float(s1_pe[0]), float(j_rr_val)))
        else:
            # Unconditional suppression of zero-purchasing-power reroll!
            q_tree[reroll_slot_idx] = np.float32(max(0.0, j_stay - 0.05))
            suppressed.add(reroll_slot_idx)

    # Shop Multi-Roll Bellman Horizon Symmetry: give affordable non-reroll shelf purchases
    # the exact same zero-extra-NN `_rr_bellman_shifted_v4` post-purchase reroll continuation
    # used by boosters (respecting post-buy money, reroll_cost, free_rerolls, joker_slots & Boss-reroll reserve).
    rr_sym_info = dc_sig.get("_rr_sym")
    if rr_sym_info is not None and j_rr_val is not None:
        vp_r, avail_r, gains_r, v_rr_raw, lrr_r, base_s_rr, has_rr_ref = rr_sym_info
        rr_explicit_ids: Set[int] = set(dc_sig.get("_rr_explicit") or ())
        if float(v_rr_raw) > float(base_s_rr) + 1e-9 and not (stay_can_rr_s0 and lrr_r):
            root_full_j = len(state.jokers) >= int(state.joker_slots)
            root_all_et_full = root_full_j and all(j.eternal for j in state.jokers)
            avail0_rr = max(1, int(avail_r[0]))
            base_rr_upside = max(0.0, float(v_rr_raw) - min(float(vp_r[0]), float(base_s_rr)))
            for slot_idx, c in cands1:
                if slot_idx in suppressed or id(c) in rr_explicit_ids:
                    continue
                sl = slots[slot_idx]
                if sl.act_type not in (
                    _AT_BUY_JOKER,
                    _AT_BUY_USE_CONS,
                    _AT_BUY_VOUCHER,
                    _AT_SWAP_JOKER,
                    _AT_HOLD_CONS,
                    _AT_BUY_PCARD,
                ):
                    continue
                s_a = c.state
                eff_j_len: Optional[int] = None
                if s_a is None:
                    it_bs = sl.meta.get("item")
                    if it_bs is None or sl.act_type not in (_AT_HOLD_CONS, _AT_BUY_USE_CONS, _AT_SWAP_JOKER):
                        continue
                    if sl.act_type == _AT_HOLD_CONS:
                        if it_bs.set not in ("Tarot", "Planet", "Spectral"):
                            continue
                        s_a = apply_hold_consumable(state, it_bs)
                        if s_a is None:
                            continue
                    elif sl.act_type == _AT_BUY_USE_CONS:
                        if it_bs.set not in ("Tarot", "Planet", "Spectral") or it_bs.key in ("c_ankh", "c_hex"):
                            continue
                        s_a = copy.copy(state)
                        s_a.money = 0 if it_bs.key == "c_wraith" else (int(state.money) - int(it_bs.cost))
                        if it_bs.key == "c_ectoplasm":
                            s_a.joker_slots = int(state.joker_slots) + 1
                        elif it_bs.key in ("c_judgement", "c_soul", "c_wraith"):
                            eff_j_len = len(state.jokers) + 1
                    elif sl.act_type == _AT_SWAP_JOKER and getattr(sl.decision, "buy_after_sell_use", False):
                        vi_bs = int(sl.meta.get("victim_idx", -1))
                        if it_bs.set not in ("Tarot", "Planet", "Spectral") or it_bs.key in ("c_ankh", "c_hex") or vi_bs < 0:
                            continue
                        s_base = apply_sell_joker(state, vi_bs)
                        if s_base is None:
                            continue
                        s_a = copy.copy(s_base)
                        s_a.money = 0 if it_bs.key == "c_wraith" else (int(s_base.money) - int(it_bs.cost))
                        if it_bs.key == "c_ectoplasm":
                            s_a.joker_slots = int(s_base.joker_slots) + 1
                        elif it_bs.key in ("c_judgement", "c_soul", "c_wraith"):
                            eff_j_len = len(s_base.jokers) + 1
                    else:
                        continue
                n_j_a = eff_j_len if eff_j_len is not None else len(s_a.jokers)
                s_a_full_j = n_j_a >= int(s_a.joker_slots)
                if (not root_all_et_full) and s_a_full_j and eff_j_len is None and all(j.eternal for j in s_a.jokers):
                    continue
                rc_a = 0 if int(s_a.free_rerolls) > 0 else int(s_a.reroll_cost)
                has_fl_a = s_a.has_joker("j_flash")
                if not is_legal_payment(s_a, rc_a):
                    continue
                sr_a = _step_rr(s_a, has_fl_a)
                if not (rc_a == 0 or is_legal_payment(sr_a, 1) or s_a.has_joker("j_astronomer") or has_fl_a):
                    continue
                m_a = c1_meta.get(id(c), (c.j_val, c.j_val, p_n0, p_b0, s1_pe[0], 0.0, hs0))
                j1_a, jf_a, pn_a, pb_a, _, _, hs_a = m_a
                if stay_can_rr_s0 and (not _boss_rr_feasible_v4(s_a, slot0, hs_a)):
                    continue
                k_post = _k_of(s_a, j1_a, jf_a, pn_a, pb_a, hs_a)
                if k_post >= 1 and stay_can_rr_s0:
                    sc_chk = s_a
                    k_safe = 0
                    for _ in range(k_post):
                        sc_chk = _step_rr(sc_chk, has_fl_a)
                        if not _boss_rr_feasible_v4(sc_chk, slot0, hs_a):
                            break
                        k_safe += 1
                    k_post = k_safe
                if k_post < 1:
                    continue
                cost_spend = max(0, int(state.money) - int(s_a.money))
                budget_pen = base_rr_upside * (float(cost_spend) / float(avail0_rr))
                v_rr_sh = _rr_bellman_shifted_v4(vp_r, avail_r, gains_r, cost_spend, 0.0, k_post)
                v_rr_sh_cap = min(float(v_rr_sh), float(v_rr_raw) - budget_pen)
                post_roll_lift = max(0.0, v_rr_sh_cap - float(base_s_rr))
                if post_roll_lift <= 1e-9:
                    continue
                # If this buy newly filled the last open joker slot (non-eternal), attenuate open-slot joker roll lift
                # to residual Planet/Tarot/Voucher/swap continuation so mediocre fillers don't outrank rerolling first.
                if (not root_full_j) and s_a_full_j:
                    post_roll_lift *= 0.35
                j_a_base = max(0.0, float(q_1step.get(slot_idx, float(q_tree[slot_idx]))))
                if has_rr_ref:
                    shifted_rr_val = max(j_a_base, min(1.0, j_a_base + post_roll_lift))
                else:
                    shifted_rr_val = _val_xfer(j_a_base, float(base_s_rr), float(base_s_rr) + post_roll_lift)
                if j_a_base <= j_stay + 1e-9:
                    shifted_rr_val = min(shifted_rr_val, float(j_rr_val) - max(1e-4, budget_pen))
                if shifted_rr_val > float(q_tree[slot_idx]):
                    q_tree[slot_idx] = np.float32(shifted_rr_val)

    # Exact `pre_step3_q` reroll-suppression guard (never suppresses when `q_weight > 0`,
    # eternal, last-slot, or tiny-margin `< 0.02` shelves)!
    if (
        reroll_slot_idx >= 0
        and qw <= 0.0
        and any(
            _can_suppress_rr(si, c)
            and si not in suppressed
            and pre_step3_q.get(si, -1.0) > rr_sup_margin
            for si, c in cands1
        )
    ):
        suppressed.add(reroll_slot_idx)

    # Protect `j_chaos` and `j_astronomer` from being sold while free rerolls / free Planets remain profitable!
    pos_non_exit = [
        i
        for i, sl in enumerate(slots)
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
            and any(
                _idx1(b, bi) == slots[i].decision.index and b.cost == 0 and "celestial" in f"{b.name} {b.key}".lower()
                for bi, b in enumerate(state.shop_boosters, 1)
            )
        )
        or (
            slots[i].act_type in (_AT_BUY_JOKER, _AT_BUY_USE_CONS, _AT_HOLD_CONS)
            and any(
                _idx1(it, ii) == slots[i].decision.index and it.set == "Planet" and it.cost == 0
                for ii, it in enumerate(state.shop_jokers, 1)
            )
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
    return _fuse_v4_policy_q(
        state=state,
        phase="SHOP",
        slots=slots,
        q_tree=q_tree,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=eps,
        suppressed=suppressed,
        ctx=ctx,
        combat=c0,
        policy_logits=pol_logits,
        q_neural_raw=q_neural_raw,
        v_fast=v_fast_root,
        v_shop=v_shop_root,
        has_q_head=has_q_head,
        tie_break=tie_break_shop,
        dc_sig=dc_sig,
        p_eff=p_eff_shop,
    )


def solve_shop_v4(
    state: GameState,
    ctx: Optional[V4SolverContext] = None,
    shop_actions_taken: int = 0,
) -> ShopDecision:
    """Choose optimal SHOP action via V4 Exact-Chance + V_shop + Dueling Q_theta Tree Search."""
    ctx = _ensure_ctx(ctx)
    prot = _sync_shop_ctx(state, ctx)

    if shop_actions_taken >= (34 if int(state.ante) == 8 else 24):
        _reset_shop_ctx(ctx)
        ctx.last_result = None
        return ShopDecision(action="next_round", reason="action_cap")

    bought_keys = set(state.raw.get("_shop_bought_keys") or ()) if isinstance(state.raw, dict) else set()
    res = _solve_shop_impl_v4(state, ctx, shop_actions_taken=shop_actions_taken, bought_keys=bought_keys, prot=prot)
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


# ---------------------------------------------------------------------------
# 7. PACK Solver (`solve_pack_v4`)
# ---------------------------------------------------------------------------


def _apply_pack_card_v4_branches(st: GameState, card: Dict[str, Any]) -> _BrList:
    """Expand a single pack card on `st` using V4 pure physics."""
    ck = str(card.get("key") or "")
    cs = str(card.get("set") or "")
    if card.get("can_select", True) is False:
        return []
    if ck == "c_immolate":
        return expand_immolate_branches(st, in_pack=True)
    if ck in ("c_sigil", "c_ouija"):
        return expand_sigil_ouija_uniform(st, ck, in_pack=True)
    if ck in _TAROT_HIGHLIGHT and ck != "c_aura" and not st.hand:
        return expand_hand_preview_branches(st, ck, cs or "Tarot", in_pack=True)
    sp = apply_pack_card(st, card, None)[0]
    if sp is None:
        return []
    return expand_consumable_eval_branches_v4(st, ck, sp, max(0, len(sp.consumables) - len(st.consumables)))


def _solve_pack_impl_v4(
    state: GameState,
    ctx: V4SolverContext,
    in_shop: bool,
) -> V4SearchResult:
    """Exact V4 PACK solver: Pick-1/Mega Pick-2, edition-targeting sells, live-hand cons, full shop continuation."""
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

    slots = enumerate_macro_actions_v4(st_work, phase="PACK", allow_sells=True)
    exit_idx = find_exit_slot_idx(slots)
    sc: Dict[Any, Any] = {}
    full_slots = len(state.jokers) >= int(state.joker_slots)
    has_live_hand = bool(state.hand)
    dev_r0 = remaining_horizon(state)[0]
    non_et = [i for i, j in enumerate(state.jokers) if not j.eternal and j.can_sell]
    n_editionless = sum(1 for j in state.jokers if j.edition is None)

    need_sold_b = full_slots or (
        bool(non_et)
        and any(
            (str(c.get("key") or "") in ("c_ankh", "c_hex"))
            or (str(c.get("key") or "") in _EDITION_TARGET_PACK_CONS and n_editionless >= 2)
            for c in state.pack_cards
        )
    )
    sold_b = _sold_bases(state) if need_sold_b else []
    is_mega = int(state.pack_choices_left) >= 2
    sb_top2 = _screen_swap_bases_v4(state, ctx, sold_b, 2, sc, dev_r0 <= 0) if len(sold_b) > 2 else sold_b

    flat: List[GameState] = []
    sig_m: Dict[Tuple[Any, ...], int] = {}
    skip_br = _add_br(flat, sig_m, [(1.0, apply_pack_skip(state))], sc)

    slot_brs: Dict[int, List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]]] = {
        exit_idx: [(skip_br, False, None)]
    }
    pack_suppressed: Set[int] = set()
    pack_hold_spec: Dict[int, Tuple[Tuple[Tuple[Any, ...], ...], int]] = {}
    slot0_pk = next_blind_info(state)[0]
    ph_pk = infer_primary_hand(state)[0]
    has_obs_pk = observatory_xmult(state, ph_pk) > 1.0
    has_pk_pk = _has_active_perkeo(state)
    has_cf_pk = state.has_joker("j_campfire")

    # Precompute sell_joker swap, edition-targeting (c_ectoplasm/c_wheel_of_fortune), and Ankh/Hex branches!
    sell_j_extra: Dict[int, List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]]] = {}
    for card in state.pack_cards:
        cset, ckey = str(card.get("set") or ""), str(card.get("key") or "")
        is_j_full = cset == "Joker" and full_slots and card.get("edition") != "negative"
        is_ha = ckey in ("c_ankh", "c_hex")
        is_ed_tgt = ckey in _EDITION_TARGET_PACK_CONS and n_editionless >= 2
        if (
            is_j_full
            or (ckey in ("c_soul", "c_wraith", "c_judgement", "c_ankh") and full_slots)
            or (is_ha and len(state.jokers) >= 2)
            or is_ed_tgt
        ):
            c_sw = {**card, "can_select": True} if ckey in ("c_soul", "c_wraith", "c_judgement", "c_ankh", *_EDITION_TARGET_PACK_CONS) else card
            for vi, bs in sold_b:
                if is_ed_tgt and state.jokers[vi].edition is not None:
                    continue
                sp = apply_pack_card(bs, c_sw, None)[0]
                if sp is not None:
                    br_list = sell_j_extra.setdefault(vi, [])
                    raw_sw = (
                        [(1.0, sp)]
                        if cset == "Joker"
                        else expand_consumable_eval_branches_v4(bs, ckey, sp, max(0, len(sp.consumables) - len(bs.consumables)))
                    )
                    br_list.append((_add_br(flat, sig_m, raw_sw, sc, _spawn_n(bs, ckey)), is_ha, None))
                    if is_mega and cset == "Joker" and any(vi == tv for tv, _ in sb_top2):
                        sb_r1 = _sold_bases(sp)
                        sb1 = _screen_swap_bases_v4(sp, ctx, sb_r1, 2, sc, dev_r0 <= 0) if len(sb_r1) > 2 else sb_r1
                        for c2 in state.pack_cards:
                            if c2 is card or c2.get("set") != "Joker":
                                continue
                            b_iter = [(-1, sp)] if (len(sp.jokers) < int(sp.joker_slots) or c2.get("edition") == "negative") else sb1
                            for _, bs2 in b_iter:
                                sp2 = apply_pack_card(bs2, c2, None)[0]
                                if sp2 is not None:
                                    br_list.append((_add_br(flat, sig_m, [(1.0, sp2)], sc), False, None))

            # Multi-sell targeting to isolate a single target joker before Ankh / Hex / Ectoplasm / Wheel!
            if (is_ha or is_ed_tgt) and len(non_et) >= 2:
                for ki, kj in enumerate(state.jokers):
                    if is_ed_tgt:
                        if kj.edition is not None:
                            continue
                        others = [oi for oi in non_et if oi != ki and state.jokers[oi].edition is None]
                    else:
                        if ckey == "c_hex" and kj.edition is not None:
                            continue
                        others = [oi for oi in non_et if oi != ki]
                    if not others:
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
                            (_add_br(flat, sig_m, expand_consumable_eval_branches_v4(s_solo, ckey, sp_s, 0), sc), is_ha, None)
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
            # Exact pre-expansion consumable count `real_c1` for Mega Pick-2 generator gating!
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
                    (_screen_swap_bases_v4(s1, ctx, sb_r1, 2, sc, dev_r0 <= 0) if len(sb_r1 := _sold_bases(s1)) > 2 else sb_r1)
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
                    b2: _BrList = []
                    for w1, st1 in sub1:
                        if ck2 == "c_immolate":
                            b_im = expand_immolate_branches(st1, in_pack=True)
                            if b_im:
                                b2.extend((w1 * w2, st2) for w2, st2 in b_im)
                            else:
                                b2.append((w1, st1))
                            continue
                        if ck2 in ("c_sigil", "c_ouija"):
                            b_so = expand_sigil_ouija_uniform(st1, ck2, in_pack=True)
                            if b_so:
                                b2.extend((w1 * w2, st2) for w2, st2 in b_so)
                            else:
                                b2.append((w1, st1))
                            continue
                        if ck2 in _TAROT_HIGHLIGHT and ck2 != "c_aura" and not st1.hand:
                            b_hp = expand_hand_preview_branches(st1, ck2, cs2 or "Tarot", in_pack=True)
                            if b_hp:
                                b2.extend((w1 * w2, st2) for w2, st2 in b_hp)
                            else:
                                b2.append((w1, st1))
                            continue
                        s2 = apply_pack_card(st1, c2e, None)[0]
                        if s2 is None:
                            b2.append((w1, st1))
                        else:
                            j_samps = 20 if len(sub1) == 1 else 6
                            exp2 = expand_consumable_eval_branches_v4(
                                st1,
                                ck2,
                                s2,
                                max(0, len(s2.consumables) - len(st1.consumables)),
                                judgement_samples=j_samps,
                            )
                            if len(sub1) > 1 and len(exp2) > 6:
                                exp2_sub = [exp2[(k * len(exp2)) // 6] for k in range(6)]
                                sw2 = sum(x[0] for x in exp2_sub) or 1.0
                                exp2 = [(w2 / sw2, st2) for w2, st2 in exp2_sub]
                            for w2, st2 in exp2:
                                b2.append((w1 * w2, st2))
                    if b2:
                        same_j_cnt = len({len(st1.jokers) for _, st1 in sub1}) == 1 and (
                            ck2 != "c_fool" or len({st1.last_tarot_planet for _, st1 in sub1}) == 1
                        )
                        brs.append((
                            _add_br(flat, sig_m, b2, sc, _spawn_n(sub1[0][1], ck2) if same_j_cnt else -1),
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
            raw_c = list(sl.branches) if sl.branches else ([(1.0, sl.next_state)] if sl.next_state is not None else [])
            if not raw_c:
                continue
            cons = sl.meta.get("cons")
            ci_pk = int(sl.meta.get("cons_idx", 0))
            if cons is not None:
                if cons.set == "Planet" and has_obs_pk and PLANET_HAND_MAP.get(cons.key) == ph_pk:
                    pack_suppressed.add(i)
                if cons.key in _COMBAT_HOLD_CONS:
                    full_cons_pk = len(state.consumables) >= int(state.consumable_slots)
                    frees_slot_pk = len(raw_c[0][1].consumables) < int(raw_c[0][1].consumable_slots)
                    primes_fool_pk = (
                        at == _AT_USE_HELD_CONS
                        and has_live_hand
                        and frees_slot_pk
                        and cons.key != state.last_tarot_planet
                        and any(str(card.get("key") or "") == "c_fool" for card in state.pack_cards)
                    )
                    unblocks_gen_pk = (
                        full_cons_pk
                        and frees_slot_pk
                        and any(
                            (ck_p := str(card.get("key") or "")) in ("c_emperor", "c_high_priestess")
                            or (
                                ck_p == "c_fool"
                                and (
                                    (at == _AT_USE_HELD_CONS and has_live_hand)
                                    or (bool(state.last_tarot_planet) and state.last_tarot_planet != "c_fool")
                                )
                            )
                            for card in state.pack_cards
                        )
                    )
                    if not (primes_fool_pk or unblocks_gen_pk):
                        pack_suppressed.add(i)
                if at == _AT_SELL_HELD_CONS and cons.key == "c_hermit" and int(state.money) < 20 and dev_r0 > 0 and not has_cf_pk:
                    pack_suppressed.add(i)
            is_ha_c = _is_ha_slot(sl)
            brs_c: List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]] = []
            is_live_hand_use = (
                at == _AT_USE_HELD_CONS
                and has_live_hand
                and cons is not None
                and cons.key in _HAND_ONLY_KEYS
                and i not in pack_suppressed
            )
            if is_live_hand_use:
                # Live-hand held Tarot/Spectral can be used directly on the drawn pack hand BEFORE picking a pack card!
                # Even strided sampling + exact full-branch CRN transfer so 13-rank `c_ouija` never drops ranks 6..Ace!
                if len(raw_c) <= 6:
                    sub_c_norm = raw_c
                    br_c_full = _add_br(flat, sig_m, [(w, apply_pack_skip(st)) for w, st in raw_c], sc)
                    crn_c = None
                else:
                    k_sub = 6
                    n_rc = len(raw_c)
                    raw_c_sub = [raw_c[int((k + 0.5) * n_rc / k_sub)] for k in range(k_sub)]
                    sw_c = sum(w for w, _ in raw_c_sub) or 1.0
                    sub_c_norm = [(w / sw_c, st) for w, st in raw_c_sub]
                    br_c_full = _add_br(flat, sig_m, [(w, apply_pack_skip(st)) for w, st in raw_c], sc)
                    br_c_sub = _add_br(flat, sig_m, [(w, apply_pack_skip(st)) for w, st in sub_c_norm], sc)
                    crn_c = (br_c_full, br_c_sub)
                if cons.key not in _COMBAT_HOLD_CONS:
                    brs_c.append((br_c_full, is_ha_c, None))
                for card in state.pack_cards:
                    ck = str(card.get("key") or "")
                    if cons.key in _COMBAT_HOLD_CONS and ck not in ("c_fool", "c_emperor", "c_high_priestess"):
                        continue
                    b_after: _BrList = []
                    for w1, st1 in sub_c_norm:
                        c_eff = (
                            {**card, "can_select": True}
                            if (
                                (card.get("can_select", True) is False or len(state.consumables) >= int(state.consumable_slots))
                                and ck in ("c_fool", "c_emperor", "c_high_priestess")
                                and len(st1.consumables) < int(st1.consumable_slots)
                                and (ck != "c_fool" or (st1.last_tarot_planet and st1.last_tarot_planet != "c_fool"))
                            )
                            else card
                        )
                        pbr_a = _apply_pack_card_v4_branches(st1, c_eff)
                        if pbr_a:
                            b_after.extend((w1 * w2, st2) for w2, st2 in pbr_a)
                    if b_after:
                        brs_c.append((_add_br(flat, sig_m, b_after, sc), is_ha_c or ck in ("c_ankh", "c_hex"), crn_c))
            elif len(raw_c) == 1:
                s1_c = raw_c[0][1]
                for card in state.pack_cards:
                    ck = str(card.get("key") or "")
                    was_blocked = (card.get("can_select", True) is False) or (
                        len(state.consumables) >= int(state.consumable_slots)
                    )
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
                        ubr = expand_consumable_eval_branches_v4(s1_c, ck, sp_c, max(0, len(sp_c.consumables) - len(s1_c.consumables)))
                        brs_c.append((_add_br(flat, sig_m, ubr, sc, _spawn_n(s1_c, ck)), is_ha_c or ck in ("c_ankh", "c_hex"), None))

            if not brs_c:
                # Targetless held cons that neither unblocks nor primes a pack card -> defer cleanly to SHOP!
                pack_suppressed.add(i)
                brs_c.append((_add_br(flat, sig_m, raw_c, sc), is_ha_c, None))
            elif cons is not None and i not in pack_suppressed and not is_live_hand_use:
                pv_pk: Tuple[Tuple[Any, ...], ...] = ()
                hh_pk = -1
                if at == _AT_SELL_HELD_CONS and cons.key in _HAND_ONLY_KEYS and cons.key not in _COMBAT_HOLD_CONS and not has_pk_pk:
                    s_pop = _pop_consumable(state, ci_pk)[1]
                    if cons.key == "c_immolate":
                        pv_raw = expand_immolate_branches(s_pop, in_pack=False)
                    elif cons.key in ("c_sigil", "c_ouija"):
                        pv_raw = expand_sigil_ouija_uniform(s_pop, cons.key, in_pack=False)
                    else:
                        pv_raw = expand_hand_preview_branches(s_pop, cons.key, cons.set, in_pack=False)
                    if pv_raw:
                        pv_pk = _add_br(flat, sig_m, pv_raw, sc)
                elif (
                    cons.key == "c_hermit"
                    and int(state.money) < 18
                    and dev_r0 > 0
                    and not state.has_joker("j_vagabond")
                    and not has_pk_pk
                    and len(raw_c) == 1
                ):
                    s_hh = copy.copy(raw_c[0][1])
                    exp_liq = int(round(expected_liquid_cash_per_round(state, slot=slot0_pk, hands_saved=1.5)))
                    s_hh.money = int(state.money) + min(20, max(0, int(state.money) + max(4, exp_liq)))
                    hh_pk = _add_to(flat, sig_m, s_hh, sc)
                if pv_pk or hh_pk >= 0:
                    pack_hold_spec[i] = (pv_pk, hh_pk)
            slot_brs[i] = brs_c

    n_eff = _n_eff_for_base(state, ctx, sig_cache=sc)
    jv, jf, p_combs = _eval_j_full_batch_v4(flat, ctx, n_eff, sig_cache=sc)
    dev_r = remaining_horizon(state)[0]
    m0 = int(state.money)
    b_at0 = int(state.bankrupt_at)
    fr0 = int(state.free_rerolls)
    has_astro0 = state.has_joker("j_astronomer")
    free_js0 = int(state.joker_slots) - len(state.jokers)
    rem_b = list(st_work.shop_boosters)
    rem_j = list(st_work.shop_jokers)
    rem_v = list(st_work.shop_vouchers)

    def _eff_shop_cost(st_x: GameState, it: ShopItem, is_booster: bool = False) -> int:
        if st_x.has_joker("j_astronomer"):
            if is_booster and "celestial" in f"{it.name} {it.key}".lower():
                return 0
            if (not is_booster) and it.set == "Planet":
                return 0
        return int(it.cost)

    # Post-pack in-shop continuation for BOTH money AND non-money unlocks (j_credit_card, j_astronomer, j_chaos, c_ectoplasm)!
    has_money_chg = any(int(s.money) != m0 for s in flat)
    has_non_money_unlock = any(
        int(s.bankrupt_at) < b_at0
        or int(s.free_rerolls) > fr0
        or ((not has_astro0) and s.has_joker("j_astronomer"))
        or ((int(s.joker_slots) - len(s.jokers)) > free_js0 and bool(rem_j))
        for s in flat
    )
    if in_shop and (has_money_chg or has_non_money_unlock) and (
        dev_r == 0
        or has_non_money_unlock
        or float(p_combs[0].p_next) < 0.85
        or any(not is_legal_payment(state, b.cost) and is_legal_payment(s, _eff_shop_cost(s, b, True)) for b in rem_b for s in flat)
        or any(not is_legal_payment(state, it.cost) and is_legal_payment(s, _eff_shop_cost(s, it, False)) for it in (*rem_j, *rem_v) for s in flat)
    ):
        ck_of = [
            (
                int(s.money),
                int(s.bankrupt_at),
                tuple((j.key, j.edition, j.debuff, int(j.sell_cost)) for j in s.jokers),
                tuple(c.key for c in s.consumables),
                int(s.free_rerolls),
                int(s.joker_slots),
            )
            for s in flat
        ]
        elig_ck: Dict[Any, int] = {}
        for i_s, s in enumerate(flat):
            can_any_cont = (
                i_s == 0
                or is_legal_payment(s, 0 if int(s.free_rerolls) > 0 else int(s.reroll_cost))
                or any(is_legal_payment(s, _eff_shop_cost(s, b, True)) for b in rem_b)
                or any(is_legal_payment(s, _eff_shop_cost(s, it, False)) for it in (*rem_j, *rem_v))
            )
            if can_any_cont and (ck_of[i_s] not in elig_ck or jv[i_s] > jv[elig_ck[ck_of[i_s]]]):
                elig_ck[ck_of[i_s]] = i_s

        oth = [ri for ck, ri in elig_ck.items() if ck != ck_of[0]]
        unlock_reps = [
            ri
            for ri in oth
            if int(flat[ri].bankrupt_at) < b_at0
            or int(flat[ri].free_rerolls) > fr0
            or ((not has_astro0) and flat[ri].has_joker("j_astronomer"))
            or ((int(flat[ri].joker_slots) - len(flat[ri].jokers)) > free_js0)
        ]
        rep_idxs = [0] + list(
            dict.fromkeys(
                unlock_reps[:2]
                + ([max(oth, key=lambda ri: (int(flat[ri].money) - int(flat[ri].bankrupt_at), jv[ri]))] if oth else [])
                + sorted(oth, key=lambda ri: (jv[ri], int(flat[ri].money)), reverse=True)
            )
        )[:4]

        ck_gain: Dict[Any, Tuple[float, float]] = {}
        shelf_st: List[GameState] = []
        shelf_map: Dict[Tuple[Any, ...], int] = {}
        shelf_owners: List[Tuple[int, Tuple[Tuple[Any, ...], ...]]] = []

        for ri in rep_idxs:
            sp = copy.copy(flat[ri])
            sp.state_name = "SHOP"
            sp.hand = []
            rem_b_eff = []
            for b in rem_b:
                ec = _eff_shop_cost(sp, b, True)
                if ec != int(b.cost):
                    bc = copy.copy(b)
                    bc.cost = ec
                    rem_b_eff.append(bc)
                else:
                    rem_b_eff.append(b)
            sp.shop_jokers, sp.shop_vouchers, sp.shop_boosters = [], [], rem_b_eff
            sp.pack_cards, sp.pack_choices_left, sp.pack_type = [], 0, ""
            bv_p, jr_p = _eval_boosters_and_reroll_v4(
                sp,
                ctx,
                dev_r,
                jv[ri],
                jf[ri],
                sc,
                p_next_stay=float(p_combs[ri].p_next),
                p_boss_stay=float(p_combs[ri].p_boss),
                hs_stay=float(p_combs[ri].hands_saved),
            )
            best_cont = max([jv[ri], *bv_p.values(), *([jr_p] if jr_p is not None else [])])
            ck_gain[ck_of[ri]] = (jv[ri], max(0.0, best_cont - jv[ri]))

            rem_j_eff: List[ShopItem] = []
            for it in rem_j:
                ec = _eff_shop_cost(sp, it, False)
                if ec != int(it.cost):
                    it_e = copy.copy(it)
                    it_e.cost = ec
                    rem_j_eff.append(it_e)
                else:
                    rem_j_eff.append(it)
            if rem_j_eff:
                for brs_it, _ in _expand_shop_items_v4(sp, rem_j_eff, (), False):
                    if brs_it:
                        shelf_owners.append((ri, _add_br(shelf_st, shelf_map, brs_it, sc)))
            for v in rem_v:
                if is_legal_payment(sp, v.cost) and (nv := apply_buy_voucher(sp, v)) is not None:
                    shelf_owners.append((ri, _add_br(shelf_st, shelf_map, [(1.0, nv)], sc)))

        if shelf_st:
            sh_jv = _eval_j_full_batch_v4(shelf_st, ctx, n_eff, sig_cache=sc, shop_batch=True)[0]
            for ri, br_sh in shelf_owners:
                base_j, cur_dg = ck_gain[ck_of[ri]]
                ck_gain[ck_of[ri]] = (base_j, max(cur_dg, float(_br_val(br_sh, sh_jv)) - base_j))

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
            val += sum(
                t[0] * (1e-4 * math.log1p(max(0, int(flat[t[1]].money) - m0)) if int(flat[t[1]].money) > m0 else 0.0)
                for t in b
            )
        return val

    q_tree = np.zeros(A_MAX_V4, dtype=np.float32)
    p_eff_pk = np.full(A_MAX_V4, np.nan, dtype=np.float32)
    j_skip_raw = float(_br_val(skip_br, jv))
    p_surv_pk = min(0.95, float(p_combs[0].p_next))
    for slot_idx, brs in slot_brs.items():
        is_sel = slots[slot_idx].act_type == _AT_PACK_SELECT
        best_val_s = -1.0
        best_p_s = -1.0
        for b, ha_f, crn_r in brs:
            vs_b = _epb(b, ha_f, crn_r, is_sel)
            ps_b = float(_br_val(b, p_eff))
            if vs_b > best_val_s or (abs(vs_b - best_val_s) <= 1e-12 and ps_b > best_p_s):
                best_val_s = vs_b
                best_p_s = ps_b
        val_s = max(0.0, best_val_s)
        if slot_idx in pack_hold_spec:
            pv_pk, hh_pk = pack_hold_spec[slot_idx]
            hpen = 0.0
            if pv_pk:
                hpen = max(0.0, float(_br_val(pv_pk, jv)) - j_skip_raw)
            elif hh_pk >= 0 and float(p_combs[0].p_next) >= 0.85:
                hpen = max(0.0, p_surv_pk * float(jv[hh_pk]) + (1.0 - p_surv_pk) * j_skip_raw - j_skip_raw)
            val_s = max(0.0, val_s - hpen)
        q_tree[slot_idx] = np.float32(val_s)
        if best_p_s >= 0.0:
            p_eff_pk[slot_idx] = np.float32(best_p_s)

    # Pre-skip root combat when `j_red_card` is owned (never passes post-skip +3 Mult combat as root!).
    root_combat = (
        evaluate_combat(state, n_samples=n_eff, cache=ctx.combat_cache, need_clean=(dev_r > 0), sig_cache=sc)
        if state.has_joker("j_red_card")
        else p_combs[0]
    )
    dec_ctx, act_ints, act_nums = encode_decision_and_actions_v4(
        st_work, slots, phase="PACK", shop_steps=0, combat=root_combat
    )
    j_skip = float(q_tree[exit_idx])
    eps_pk = _eps(j_skip, dev_r == 0 and float(p_combs[0].p_next) < 0.995, cap=1e-5)
    tie_break_pk: Dict[int, Tuple[Any, ...]] = {
        i: (float(q_tree[i]), 1 if sl.act_type == _AT_PACK_SELECT else 0, -i)
        for i, sl in enumerate(slots)
        if sl.legal
    }

    return _fuse_v4_policy_q(
        state=st_work,
        phase="PACK",
        slots=slots,
        q_tree=q_tree,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=eps_pk,
        suppressed=pack_suppressed,
        ctx=ctx,
        combat=root_combat,
        tie_break=tie_break_pk,
        dc_sig=sc,
        p_eff=p_eff_pk,
    )


def solve_pack_v4(
    state: GameState,
    ctx: Optional[V4SolverContext] = None,
) -> ConsumableAction:
    """Choose optimal Booster Pack action via V4 exact chance + Dueling Q_theta + policy fusion."""
    ctx = _ensure_ctx(ctx)
    sid = _shop_sid(state)
    in_shop = (
        ctx._shop_id == sid
        or ctx._shop_id == (int(state.ante), int(state.round))
        or bool(state.shop_jokers or state.shop_vouchers or state.shop_boosters)
    )
    return _solve_pack_impl_v4(state, ctx, in_shop=in_shop).decision


# ---------------------------------------------------------------------------
# 8. BLIND_SELECT Solver (`solve_blind_select_v4`) with 2-Step Full-Ante Lookahead
# ---------------------------------------------------------------------------


_SHOP_CONSUMED_TAGS = frozenset({"tag_coupon", "tag_d_six", "tag_voucher", *_TAG_JOKERS.keys()})


def _base_reroll_cost_v4(s: GameState) -> int:
    return max(1, 5 - 2 * int(s.has_voucher("v_reroll_surplus")) - 2 * int(s.has_voucher("v_reroll_glut")))


def _strip_shop_tags_v4(s: GameState, tag_keys: Optional[Sequence[str]] = None) -> GameState:
    """Return a shallow copy of `s` with shop-consumed (or specified) tags stripped & `reroll_cost` restored."""
    drop = _SHOP_CONSUMED_TAGS if tag_keys is None else set(tag_keys)
    has_drop = any(t in drop for t in s.tags)
    need_rc = ("tag_d_six" in drop) and ("tag_d_six" in s.tags or int(s.reroll_cost) == 0)
    if not has_drop and not need_rc:
        return s
    ns = copy.copy(s)
    if has_drop:
        ns.tags = [t for t in s.tags if t not in drop]
    if need_rc:
        ns.reroll_cost = _base_reroll_cost_v4(ns)
    return ns


def _strip_n_tag_v4(s: GameState, tag_key: str, n_drop: int) -> GameState:
    """Strip up to `n_drop` copies of `tag_key` from `s.tags` and restore `reroll_cost` if no `tag_d_six` remains."""
    if n_drop <= 0 or (tag_key not in s.tags and not (tag_key == "tag_d_six" and int(s.reroll_cost) == 0)):
        return s
    ns = copy.copy(s)
    rem = int(n_drop)
    kept: List[str] = []
    for t in s.tags:
        if t == tag_key and rem > 0:
            rem -= 1
            continue
        kept.append(t)
    ns.tags = kept
    if tag_key == "tag_d_six" and "tag_d_six" not in kept:
        ns.reroll_cost = _base_reroll_cost_v4(ns)
    return ns


def _post_shop1_combat_est(c_raw: CombatStats, j_win: float, v_shop1: float) -> CombatStats:
    """Reflect post-Shop-1 survival lift in `c_at_big` rather than strictly pre-Shop-1 `w_c[rep_i]`."""
    p_raw = max(0.0, min(1.0, float(c_raw.p_next)))
    if v_shop1 <= j_win + 1e-6 or p_raw >= 0.999:
        return c_raw
    if p_raw <= 1e-4:
        p_est = min(1.0, max(float(v_shop1), math.sqrt(max(0.0, float(v_shop1)))))
    else:
        ratio = max(1.0, float(v_shop1) / max(1e-4, float(j_win)))
        p_est = min(1.0, max(p_raw, float(v_shop1), p_raw * math.sqrt(ratio)))
    if p_est <= p_raw + 1e-6:
        return c_raw
    c_est = copy.copy(c_raw)
    c_est.p_next = float(p_est)
    if p_est > p_raw + 0.10:
        c_est.hands_saved = max(float(c_raw.hands_saved), 0.5)
    return c_est


def _eval_deferred_tag_v4(
    s_sk: GameState,
    tag_key: str,
    reps: int,
    j_sk: float,
    ctx: V4SolverContext,
    sc: Dict[Any, Any],
    p_sk: float = 1.0,
    c_sk: Optional[CombatStats] = None,
    *,
    post_blind: bool = False,
) -> float:
    """V4 survival-weighted deferred skip-tag evaluator using pure post-blind shop physics."""
    dev_sk = remaining_horizon(s_sk)[0]
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    p_w = min(1.0, max(0.0, float(p_sk), sc.get("_rr", {}).get(_state_sig(s_sk, sc), (0.0, ""))[0]))
    n_pk = 8 if fast else min(16, max(4, int(ctx.booster_draws)))
    n_jk = 12 if fast else min(24, max(4, int(ctx.reroll_draws)))

    if tag_key in _TAG_PACKS or tag_key == "tag_top_up":
        s_eval = _strip_shop_tags_v4(s_sk, (tag_key,))
        synth: List[GameState] = [s_eval]
        sig_map: Dict[Tuple[Any, ...], int] = {_state_sig(s_eval, sc): 0}
        is_a1_sk = int(s_eval.ante) == 1 and int(s_eval.round) == 0
        em = dev_sk > 0 and (is_a1_sk or j_sk <= 1e-4 or p_w < 0.25)
        if tag_key in _TAG_PACKS:
            pk, pname, ch, ex_n = _TAG_PACKS[tag_key]
            s_open = copy.copy(s_eval)
            s_open.pack_choices_left = ch
            rows, _ = _sample_pack_rows_v4(
                s_open,
                ShopItem(index=0, sort_id=0, key=pk, set="Booster", name=pname, cost=0, choose=ch, extra=ex_n),
                n_pk,
                synth,
                sig_map,
                ctx,
                sc,
                dev_sk,
                True,
                em,
            )
            if len(synth) <= 1:
                return j_sk
            scores = _score_synth_v4(synth, ctx, dev_sk, fast, sc, em)
            base_s = scores[0]
            mega_best = (
                _eval_mega_2nd_v4([(0, ch, rows, len(s_open.consumables))], synth, scores, ctx, dev_sk, fast, True, True, sc, em)
                if ch >= 2
                else {}
            )
            v_exp = sum(
                w * mega_best.get((0, oi), max(_br_val(br, scores) for br, _ in picks))
                for oi, (w, _, _, picks) in enumerate(rows)
            )
        else:
            tu_i = [_add_to(synth, sig_map, st, sc) for st in sample_top_up_states(s_eval, reps, n_pk)]
            if not tu_i or len(synth) <= 1:
                return j_sk
            scores = _score_synth_v4(synth, ctx, dev_sk, fast, sc, em)
            base_s = scores[0]
            v_exp = sum(scores[i] for i in tu_i) / float(len(tu_i))
            reps = 1
        if dev_sk <= 0 or em:
            cl = 1.0 if v_exp > p_w + 1e-6 else max(p_w, j_sk)
            return max(
                j_sk,
                min(cl, j_sk + (cl - j_sk) * (1.0 - (1.0 - min(1.0, max(0.0, v_exp - base_s) / max(1e-6, cl - base_s))) ** reps)),
            )
        for _ in range(reps):
            j_sk = _val_xfer(j_sk, base_s, v_exp)
        return j_sk

    if dev_sk <= 0 or j_sk <= 1e-7 or p_w <= 1e-7:
        return j_sk

    # Evaluate shop-deferred tags strictly on a clean post-blind shop state (no temporal paradox of simulating
    # the current Big/Boss blind with future shop jokers, and strip `tag_key` from `.tags` so meta_feats never double-counts!).
    s_clean = _strip_shop_tags_v4(s_sk, (tag_key,))
    if post_blind:
        s_post = s_clean
    else:
        cur_slot = next_blind_info(s_clean)[0]
        hs_cur = float(c_sk.hands_saved) if c_sk is not None else 1.5
        win_b = apply_blind_win_transition_v4(s_clean, cur_slot, hs_cur, include_blue_seal=False)
        s_post = max(win_b, key=lambda x: x[0])[1] if win_b else s_clean
        s_post = _strip_shop_tags_v4(s_post, (tag_key,))
    dev_post = remaining_horizon(s_post)[0]

    synth = [s_post]
    sig_map = {_state_sig(s_post, sc): 0}
    eff_reps = float(reps)
    w_rows: List[Tuple[float, List[Tuple[Tuple[Any, ...], ...]]]] = []
    cp_pks: List[Tuple[float, List[Tuple[Any, ...]]]] = []
    d6_bundle: Optional[Tuple[List[int], List[int], List[Any]]] = None

    if tag_key in _TAG_JOKERS:
        rar_ovr, ed_ovr = _TAG_JOKERS[tag_key]
        items = sample_tag_jokers(s_post, tag_key, rar_ovr=rar_ovr, ed_ovr=ed_ovr, n_draws=n_jk)
        sb = _sold_bases(s_post) if (len(s_post.jokers) >= int(s_post.joker_slots) and ed_ovr != "negative") else ()
        sold_b = _screen_swap_bases_v4(s_post, ctx, sb, 2, sc, dev_post <= 0) if len(sb) > 2 else sb
        w_rows = [
            (1.0 / len(items), [((1.0, 0),)] + [_add_br(synth, sig_map, br, sc) for br, _ in _expand_shop_items_v4(s_post, (it,), sold_b, False)])
            for it in items
        ]
    elif tag_key == "tag_coupon":
        w_rows = [
            (w, [br for br, _ in row])
            for w, row in _sample_refresh_rows_v4(s_post, n_pk, synth, sig_map, ((1.0, 0),), ctx, sc, dev_post, True, False, free_all=True)[0]
        ]
        for wk, pk, pname, ex_n in ((0.55, "p_arcana_normal_1", "Arcana Pack", 3), (0.45, "p_buffoon_normal_1", "Buffoon Pack", 2)):
            s_op = copy.copy(s_post)
            s_op.pack_choices_left = 1
            cp_pks.append(
                (
                    wk,
                    _sample_pack_rows_v4(
                        s_op,
                        ShopItem(index=0, sort_id=0, key=pk, set="Booster", name=pname, cost=0, choose=1, extra=ex_n),
                        max(2, n_pk // 2),
                        synth,
                        sig_map,
                        ctx,
                        sc,
                        dev_post,
                        True,
                        False,
                    )[0],
                )
            )
    elif tag_key == "tag_d_six":
        # Pure marginal reroll-cost savings: `V_shop_rr(cost=0) - V_shop_rr(cost=base_rc)` on shared CRN refreshes!
        has_fl_p = s_post.has_joker("j_flash")
        has_as_p = s_post.has_joker("j_astronomer")
        r_rows_d6 = _sample_refresh_rows_v4(s_post, n_pk, synth, sig_map, ((1.0, 0),), ctx, sc, dev_post, True, False)[0]

        def _build_rr_chain(start_rc: int) -> List[int]:
            st_c = copy.copy(s_post)
            st_c.reroll_cost = int(start_rc)
            p_idxs: List[int] = []
            for _ in range(4):
                cur_rc = 0 if int(st_c.free_rerolls) > 0 else int(st_c.reroll_cost)
                if not is_legal_payment(st_c, cur_rc):
                    break
                st_n = _step_rr(st_c, has_fl_p)
                if not (is_legal_payment(st_n, 1) or has_as_p or has_fl_p):
                    break
                p_idxs.append(_add_to(synth, sig_map, st_n, sc))
                st_c = st_n
            return p_idxs

        d6_pidx = _build_rr_chain(0)
        norm_pidx = _build_rr_chain(_base_reroll_cost_v4(s_post))
        if d6_pidx:
            d6_bundle = (d6_pidx, norm_pidx, r_rows_d6)
        eff_reps = 1.0
    elif tag_key == "tag_voucher" and (vs := sample_tag_voucher_states(s_post, 6)):
        w_rows = [(1.0 / len(vs), [((1.0, 0),), ((1.0, _add_to(synth, sig_map, sv, sc)),)]) for sv in vs]
    elif tag_key == "tag_double" and int(s_sk.ante) < 8:
        s_ev = copy.copy(s_post)
        s_ev.money = int(s_post.money) + 8
        w_rows, eff_reps = [(1.0, [((1.0, 0),), ((1.0, _add_to(synth, sig_map, s_ev, sc)),)])], 0.40

    if len(synth) <= 1 or (not w_rows and d6_bundle is None):
        return j_sk

    scores = _score_synth_v4(synth, ctx, dev_post, fast, sc, emerg=False)
    base_s = float(scores[0])
    if d6_bundle is not None:
        d6_pidx, norm_pidx, r_rows_d6 = d6_bundle
        b_at_p = int(s_post.bankrupt_at)
        mono_d6 = (not s_post.has_joker("j_flash")) and (not s_post.has_joker("j_vagabond"))
        gains_d6 = [(w, [(max(0.0, _br_val(br, scores) - base_s), nc) for br, nc in brs]) for w, brs in r_rows_d6]

        def _dp_rr_opt(p_idxs: Sequence[int]) -> float:
            if not p_idxs:
                return base_s
            vp_k = [float(scores[pi]) for pi in p_idxs]
            if mono_d6:
                for k_i in range(1, len(vp_k)):
                    vp_k[k_i] = min(vp_k[k_i], vp_k[k_i - 1])
            av_k = [int(synth[pi].money) - b_at_p for pi in p_idxs]
            v_next = vp_k[-1]
            for k_i in range(len(vp_k) - 1, -1, -1):
                vk = vp_k[k_i]
                ak = av_k[k_i]
                v_next = sum(
                    w * max(min(1.0, vk + max((g for g, nc in rg if nc <= ak), default=0.0)), v_next)
                    for w, rg in gains_d6
                )
            return max(base_s, float(v_next))

        v_d6 = _dp_rr_opt(d6_pidx)
        v_norm = _dp_rr_opt(norm_pidx)
        delta_post = max(0.0, v_d6 - v_norm)
    else:
        v_exp = sum(w * max(_br_val(br, scores) for br in row) for w, row in w_rows)
        if cp_pks:
            v_pk = sum(
                wk * max(base_s, sum(w * max(_br_val(br, scores) for br, _ in picks) for w, _, _, picks in pr))
                for wk, pr in cp_pks
            )
            v_exp = max(v_exp, v_pk) + 0.5 * max(0.0, min(v_exp, v_pk) - base_s)
        delta_post = max(0.0, float(v_exp) - base_s)

    v_cond_cur = min(1.0, float(j_sk) / max(1e-4, p_w))
    scale = min(1.0, v_cond_cur / max(1e-4, base_s)) if dev_post > 0 else 1.0
    lift = p_w * min(max(0.0, 1.0 - v_cond_cur), scale * eff_reps * delta_post)
    return min(max(j_sk, p_w), j_sk + lift)


def _eval_win_shop_v4(
    s_win: GameState,
    j_win: float,
    ctx: V4SolverContext,
    sc: Dict[Any, Any],
    p_win: float = 1.0,
) -> float:
    """Estimate post-blind-win shop continuation value using V4 refresh & pack physics."""
    dev_win = remaining_horizon(s_win)[0]
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    is_a1 = int(s_win.ante) == 1 and int(s_win.round) <= 1
    if (dev_win <= 0 and j_win >= 1.0) or (dev_win > 0 and j_win <= 1e-7):
        return max(0.0, min(1.0, j_win))
    if s_win.shop_jokers or s_win.shop_vouchers or s_win.shop_boosters:
        s_win = copy.copy(s_win)
        s_win.shop_jokers, s_win.shop_vouchers, s_win.shop_boosters = [], [], []

    free_shop = "tag_coupon" in s_win.tags
    synth: List[GameState] = [s_win]
    sig_map: Dict[Tuple[Any, ...], int] = {_state_sig(s_win, sc): 0}
    b_rows: List[Tuple[Any, ...]] = []
    pk_rows: List[Tuple[float, List[Tuple[Any, ...]]]] = []
    nd = 24 if is_a1 else (16 if dev_win <= 0 else 8)

    rows, _ = _sample_refresh_rows_v4(s_win, nd, synth, sig_map, ((1.0, 0),), ctx, sc, dev_win, True, free_all=free_shop)
    paid_idxs = [0]
    has_flash = s_win.has_joker("j_flash")
    s_cur = s_win
    c_pk = 0 if free_shop else _disc(4, _disc_pct(s_win))
    k_rr = (
        _count_rolls(int(s_win.money) - int(s_win.bankrupt_at), int(s_win.free_rerolls), int(s_win.reroll_cost), 4, 4)
        if dev_win <= 0
        else (0 if is_a1 else _count_rolls(int(s_win.money), int(s_win.free_rerolls), int(s_win.reroll_cost), max(4, effective_interest_cap(s_win)), 2))
    )
    if (
        k_rr == 0
        and (int(s_win.reroll_cost) == 0 or int(s_win.free_rerolls) > 0)
        and (is_legal_payment(s_win, 1) or s_win.has_joker("j_astronomer") or has_flash)
    ):
        k_rr = 1
    for _ in range(k_rr):
        s_cur = _step_rr(s_cur, has_flash)
        paid_idxs.append(_add_to(synth, sig_map, s_cur, sc))

    if is_a1 and is_legal_payment(s_win, c_pk):
        s_bp = copy.copy(s_win)
        s_bp.money = int(s_win.money) - c_pk
        s_bp.pack_choices_left = 1
        b_rows, _ = _sample_pack_rows_v4(
            s_bp,
            ShopItem(index=0, sort_id=0, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=c_pk, choose=1, extra=2),
            nd,
            synth,
            sig_map,
            ctx,
            sc,
            dev_win,
            True,
        )
    elif dev_win > 0 and (not is_a1):
        pk_nd = 6 if int(s_win.ante) >= 2 else 2
        for wk, pk, pname, ex_n, ck in (
            (0.30, "p_arcana_normal_1", "Arcana Pack", 3, c_pk),
            (0.30, "p_celestial_normal_1", "Celestial Pack", 3, 0 if s_win.has_joker("j_astronomer") else c_pk),
            (0.25, "p_standard_normal_1", "Standard Pack", 3, c_pk),
            (0.15, "p_buffoon_normal_1", "Buffoon Pack", 2, c_pk),
        ):
            if is_legal_payment(s_win, ck):
                s_pk = copy.copy(s_win)
                s_pk.money = int(s_win.money) - ck
                s_pk.pack_choices_left = 1
                pk_rows.append(
                    (
                        wk,
                        _sample_pack_rows_v4(
                            s_pk,
                            ShopItem(index=0, sort_id=0, key=pk, set="Booster", name=pname, cost=ck, choose=1, extra=ex_n),
                            pk_nd,
                            synth,
                            sig_map,
                            ctx,
                            sc,
                            dev_win,
                            True,
                        )[0],
                    )
                )

    if len(synth) <= 1:
        j_out = max(0.0, min(1.0, j_win))
    else:
        scs = _score_synth_v4(synth, ctx, dev_win, fast, sc, dev_win > 0 and (is_a1 or (not fast and p_win < 0.85)))
        v_ref = _rr_bellman_v4(synth, paid_idxs, rows, scs, int(s_win.bankrupt_at), (not has_flash) and (not s_win.has_joker("j_vagabond")))
        if pk_rows:
            d_pk = max(
                0.0,
                sum(
                    wk * max(scs[0], sum(w * max(_br_val(br, scs) for br, _ in picks) for w, _, _, picks in pr))
                    for wk, pr in pk_rows
                )
                + (1.0 - sum(wk for wk, _ in pk_rows)) * scs[0]
                - scs[0],
            ) * (1.55 if is_legal_payment(s_win, 2 * c_pk + 4) else 1.0)
            d_ref = max(0.0, v_ref - scs[0])
            j_out = _val_xfer(
                j_win,
                scs[0],
                min(1.0, scs[0] + max(d_ref, d_pk) + (0.50 * min(d_ref, d_pk) if is_legal_payment(s_win, c_pk + 4) else 0.0)),
            )
        else:
            v_buf = sum(w * max(_br_val(br, scs) for br, _ in picks) for w, _, _, picks in b_rows) if b_rows else scs[0]
            j_out = _val_xfer(
                j_win,
                scs[0],
                max(scs[0], v_ref, v_buf) + (0.5 * max(0.0, min(v_ref, v_buf) - scs[0]) if (b_rows and int(s_win.money) >= 8) else 0.0),
            )

    if dev_win > 0 and s_win.tags:
        for tk in dict.fromkeys(t for t in s_win.tags if t in _TAG_JOKERS or t == "tag_voucher"):
            j_out = _eval_deferred_tag_v4(s_win, tk, s_win.tags.count(tk), j_out, ctx, sc, p_sk=1.0, post_blind=True)
    return float(j_out)


def _eval_big_to_boss_2step_v4(
    s_at_big: GameState,
    j_at_big: float,
    c_at_big: CombatStats,
    ctx: V4SolverContext,
    sc: Dict[Any, Any],
    n_boss: int,
    shop1_lift_from: Optional[Tuple[float, float]] = None,
) -> float:
    """Evaluate `Big -> Shop2 -> Boss` continuation from a state positioned at Big Blind."""
    p_big = float(c_at_big.p_next)
    if p_big <= 1e-6:
        return 0.0
    boss_brs = apply_blind_win_transition_v4(s_at_big, "Big", c_at_big.hands_saved, include_blue_seal=True)
    if not boss_brs:
        return float(j_at_big)
    b_states = [st for _, st in boss_brs]
    b_full, _, b_c = _eval_j_full_batch_v4(b_states, ctx, n_boss, sig_cache=sc)
    j_boss_raw = sum(w * float(jv) for (w, _), jv in zip(boss_brs, b_full))
    p_boss_avg = sum(w * float(cb.p_next) for (w, _), cb in zip(boss_brs, b_c))
    # Evaluate Shop 2 on the highest-weight post-Big state and transfer cleanly over branches.
    rep_i = max(range(len(boss_brs)), key=lambda idx: boss_brs[idx][0])
    v_shop2 = _eval_win_shop_v4(b_states[rep_i], j_boss_raw, ctx, sc, p_boss_avg)
    if shop1_lift_from is not None:
        j_big_base, v_shop1 = shop1_lift_from
        v_shop2 = _val_xfer(v_shop2, j_big_base, v_shop1)
    return max(0.0, min(1.0, p_big * v_shop2))


def _eval_select_blind_full_ante_v4(
    st: GameState,
    slot: str,
    j_fight: float,
    c0: CombatStats,
    ctx: V4SolverContext,
    sc: Dict[Any, Any],
    n_eff: int,
    fast: bool,
) -> Tuple[float, float, float]:
    """Evaluate `select_blind` via `apply_blind_win_transition_v4` + 2-Step Full-Ante Lookahead.

    Returns `(j_select, j_win_base, v_after)` where `v_after` is the exact post-win lookahead value.
    """
    p_sel = float(c0.p_next)
    if slot == "Boss" or p_sel <= 1e-6:
        return float(j_fight), float(j_fight), float(j_fight)

    n_b = (12 if fast else max(n_eff, 24)) if (int(st.ante) >= 8 and slot == "Big") else n_eff
    n_boss = (12 if fast else max(n_eff, 24)) if int(st.ante) >= 8 else n_eff
    win_brs = apply_blind_win_transition_v4(st, slot, c0.hands_saved, include_blue_seal=True)
    if not win_brs:
        return float(j_fight), float(j_fight), float(j_fight)

    w_states = [s for _, s in win_brs]
    w_full, _, w_c = _eval_j_full_batch_v4(w_states, ctx, n_b, sig_cache=sc)
    j_win = sum(w * float(jv) for (w, _), jv in zip(win_brs, w_full))
    p_win_avg = sum(w * float(cb.p_next) for (w, _), cb in zip(win_brs, w_c))
    rep_i = max(range(len(win_brs)), key=lambda idx: win_brs[idx][0])
    s_win_rep = w_states[rep_i]
    v_shop1 = _eval_win_shop_v4(s_win_rep, j_win, ctx, sc, p_win_avg)

    if slot == "Small":
        # 2-Step Full-Ante Lookahead: Small -> Shop1 -> Big -> Shop2 -> Boss!
        # Strip Shop-1 consumed tags before advancing to Shop 2, and reflect post-Shop-1 survival lift in `c_at_big`.
        s_big_post_shop1 = _strip_shop_tags_v4(s_win_rep)
        c_at_big_est = _post_shop1_combat_est(w_c[rep_i], j_win, v_shop1)
        v_2step = _eval_big_to_boss_2step_v4(
            s_big_post_shop1,
            j_win,
            c_at_big_est,
            ctx,
            sc,
            n_boss,
            shop1_lift_from=(j_win, v_shop1),
        )
        if int(st.ante) >= 8:
            # Ante 8 Small -> Big -> Ante 8 Boss reaches exact terminal Boss horizon!
            v_after = max(v_shop1, v_2step) if float(c_at_big_est.p_next) < 0.80 else (0.35 * v_shop1 + 0.65 * v_2step)
        elif float(c_at_big_est.p_next) >= 0.80:
            v_after = 0.50 * v_shop1 + 0.50 * v_2step
        else:
            v_after = max(v_shop1, 0.50 * v_shop1 + 0.50 * v_2step)
    else:
        # Big -> Shop2 -> Boss
        v_after = v_shop1

    j_trans = p_sel * v_after
    # When `j_madness` destroys a random non-Eternal joker on Small/Big, trust the exact branch transition!
    has_mad_risk = st.has_joker("j_madness") and any(not j.eternal and j.key != "j_madness" for j in st.jokers)
    j_sel = min(j_fight, j_trans) if (has_mad_risk and j_trans < j_fight) else max(j_fight, j_trans)
    return float(j_sel), float(j_win), float(v_after)


def _safe_p_boss(c: Any) -> float:
    """Return finite `c.p_boss`, falling back cleanly to `c.p_next` when `p_boss` is None/missing."""
    pb = getattr(c, "p_boss", None)
    if pb is None:
        return float(c.p_next)
    pb_f = float(pb)
    return pb_f if math.isfinite(pb_f) else float(c.p_next)


def _eval_skip_blind_full_ante_v4(
    st: GameState,
    slot: str,
    boss_key: str,
    entry: Dict[str, Any],
    tag_key: str,
    ctx: V4SolverContext,
    sc: Dict[Any, Any],
    n_eff: int,
    fast: bool,
    out_p: Optional[List[float]] = None,
    out_p_boss_eff: Optional[List[float]] = None,
) -> float:
    """Evaluate `skip_blind` with V4 deferred tags + symmetric 2-step Full-Ante Lookahead on Small."""
    n_b = (12 if fast else max(n_eff, 24)) if (int(st.ante) >= 8 and slot == "Big") else n_eff
    n_boss = (12 if fast else max(n_eff, 24)) if int(st.ante) >= 8 else n_eff
    reps = (1 + st.tags.count("tag_double")) if tag_key != "tag_double" else 1
    has_next_shop = not (int(st.ante) >= 8 and slot == "Big")
    s_sk = apply_skip_blind(st, slot, tag_key)
    alt_st = _tag_boss_states(s_sk, boss_key) if tag_key == "tag_boss" else _orbital_skip_states(st, slot, tag_key, entry)

    s_sk_2step = s_sk
    inv_lift_sk: Optional[float] = None
    sk_c0: Optional[CombatStats] = None
    if alt_st:
        sk_v, _, sk_cs = _eval_j_full_batch_v4(alt_st, ctx, n_b, sig_cache=sc)
        j_alt = sum(sk_v) / float(len(sk_v))
        sk_c0 = sk_cs[0]
    elif tag_key == "tag_juggle":
        s_jug = copy.copy(s_sk)
        s_jug.tags = list(st.tags)
        s_jug.hand_size = int(s_sk.hand_size or 8) + 3 * reps
        if remaining_horizon(s_sk)[0] <= 0:
            sk_v, _, sk_cs = _eval_j_full_batch_v4([s_jug], ctx, n_b, sig_cache=sc)
            j_alt = float(sk_v[0])
            sk_c0 = sk_cs[0]
        else:
            s_sk0 = copy.copy(s_sk)
            s_sk0.tags = list(st.tags)
            c_sk0 = evaluate_combat(s_sk0, n_samples=n_eff, cache=ctx.combat_cache, sig_cache=sc)
            c_jug = evaluate_combat(s_jug, n_samples=n_eff, cache=ctx.combat_cache, need_clean=False, sig_cache=sc)
            c_mix = copy.copy(c_sk0)
            c_mix.p_next, c_mix.q25_next, c_mix.mean_next, c_mix.hands_saved = (
                c_jug.p_next,
                c_jug.q25_next,
                c_jug.mean_next,
                c_jug.hands_saved,
            )
            if slot == "Big":
                c_mix.p_boss, c_mix.q25_boss, c_mix.mean_boss = c_jug.p_next, c_jug.q25_next, c_jug.mean_next
            j_alt = float(c_mix.p_next) * float(_sf_batch_v4(ctx, [(s_sk, c_mix)], sc)[0])
            sk_c0 = c_mix
    elif tag_key == "tag_investment" and int(st.ante) < 8:
        s_sk_clean = _strip_n_tag_v4(s_sk, "tag_investment", reps)
        s_sk_2step = s_sk_clean
        sk_v, _, sk_c = _eval_j_full_batch_v4([s_sk_clean], ctx, n_eff, sig_cache=sc)
        j_sk, c_sk = float(sk_v[0]), sk_c[0]
        sk_c0 = c_sk
        p_alt = float(c_sk.p_next)
        if slot == "Big":
            rr_p_inv = float((sc.get("_rr") or {}).get(_state_sig(s_sk_clean, sc), (0.0, ""))[0])
            p_reach = max(0.0, min(1.0, max(p_alt, rr_p_inv)))
        else:
            p_reach = max(0.0, min(1.0, p_alt * _safe_p_boss(c_sk)))
        # Advance to strict post-Boss timing (`ante + 1`, `Small`, perished ticks & Boss resets applied)
        # while anchoring post-Boss base cash to `s_sk_clean.money` (never crediting `$25*reps` pre-Boss
        # and avoiding unspent-payout baseline jumps against `j_sk`!).
        win_boss_brs = apply_blind_win_transition_v4(s_sk_clean, "Boss", float(c_sk.hands_saved), include_blue_seal=False)
        s_post_boss = copy.copy(max(win_boss_brs, key=lambda x: x[0])[1] if win_boss_brs else s_sk_clean)
        s_post_boss.money = int(s_sk_clean.money)
        s_post_boss_cash = copy.copy(s_post_boss)
        s_post_boss_cash.money = int(s_post_boss.money) + 25 * reps
        vcs_pb = _sf_batch_v4(ctx, [(s_post_boss, c_sk), (s_post_boss_cash, c_sk)], sc)
        dv_post_boss = max(0.0, float(vcs_pb[1]) - float(vcs_pb[0]))
        inv_lift_sk = p_reach * dv_post_boss
        j_alt = min(max(j_sk, p_alt), j_sk + inv_lift_sk)
    else:
        is_explicit_tag = (
            tag_key in _TAG_PACKS
            or tag_key == "tag_top_up"
            or (has_next_shop and (tag_key in _SHOP_CONSUMED_TAGS or tag_key == "tag_double"))
        )
        # Strip the newly added deferred/pack tag from `s_sk_clean` so neither `meta_feats` nor Shop-2 2-step double-counts it!
        s_sk_clean = _strip_n_tag_v4(s_sk, tag_key, reps) if (is_explicit_tag and tag_key != "tag_top_up") else s_sk
        s_sk_2step = s_sk_clean
        sk_v, _, sk_c = _eval_j_full_batch_v4([s_sk_clean], ctx, n_b, sig_cache=sc)
        j_alt, p_alt = float(sk_v[0]), float(sk_c[0].p_next)
        sk_c0 = sk_c[0]
        if is_explicit_tag:
            j_alt = _eval_deferred_tag_v4(s_sk_clean, tag_key, reps, j_alt, ctx, sc, p_sk=p_alt, c_sk=sk_c[0], post_blind=False)

    # Symmetric 2-Step Full-Ante Lookahead on Small skip: (Tag) -> Big -> Shop2 -> Boss!
    # Because `s_sk_2step` already stripped the explicitly evaluated tag, Shop 2 never double-counts it (exact 1.0x!).
    if slot == "Small" and sk_c0 is not None and float(sk_c0.p_next) > 1e-6 and not alt_st and tag_key != "tag_juggle":
        j_sk_base = float(sk_v[0])
        if inv_lift_sk is not None:
            v_2step_raw = _eval_big_to_boss_2step_v4(
                s_sk_2step,
                j_sk_base,
                sk_c0,
                ctx,
                sc,
                n_boss,
                shop1_lift_from=None,
            )
            v_2step_sk = min(max(v_2step_raw, float(sk_c0.p_next)), v_2step_raw + inv_lift_sk)
        else:
            v_2step_sk = _eval_big_to_boss_2step_v4(
                s_sk_2step,
                j_sk_base,
                sk_c0,
                ctx,
                sc,
                n_boss,
                shop1_lift_from=(j_sk_base, j_alt),
            )
        if int(st.ante) >= 8:
            j_alt = max(j_alt, v_2step_sk) if float(sk_c0.p_next) < 0.80 else (0.35 * j_alt + 0.65 * v_2step_sk)
        elif float(sk_c0.p_next) >= 0.80:
            j_alt = 0.50 * j_alt + 0.50 * v_2step_sk
        else:
            j_alt = max(j_alt, 0.50 * j_alt + 0.50 * v_2step_sk)
    elif slot == "Small" and alt_st and tag_key == "tag_boss" and int(st.ante) >= 8:
        b_vals: List[float] = []
        for s_b, j_b_raw, c_b in zip(alt_st, sk_v, sk_cs):
            j_b = float(j_b_raw)
            if float(c_b.p_next) > 1e-6:
                v2_b = _eval_big_to_boss_2step_v4(
                    s_b,
                    j_b,
                    c_b,
                    ctx,
                    sc,
                    n_boss,
                    shop1_lift_from=None,
                )
                j_b = max(j_b, v2_b) if float(c_b.p_next) < 0.80 else (0.35 * j_b + 0.65 * v2_b)
            b_vals.append(j_b)
        j_alt = sum(b_vals) / float(len(b_vals))

    if out_p is not None:
        if alt_st:
            p_sk_eff = sum(float(c.p_next) for c in sk_cs) / float(len(sk_cs))
        elif sk_c0 is not None:
            rr_p_sk = float((sc.get("_rr") or {}).get(_state_sig(s_sk_2step, sc), (0.0, ""))[0])
            p_sk_eff = max(float(sk_c0.p_next), rr_p_sk)
        else:
            p_sk_eff = float(j_alt)
        out_p.append(p_sk_eff)

    if out_p_boss_eff is not None:
        if alt_st:
            p_sk_boss_eff = sum(min(float(c.p_next), _safe_p_boss(c)) for c in sk_cs) / float(len(sk_cs))
        elif sk_c0 is not None:
            rr_p_sk = float((sc.get("_rr") or {}).get(_state_sig(s_sk_2step, sc), (0.0, ""))[0])
            p_sk_boss_eff = max(min(float(sk_c0.p_next), _safe_p_boss(sk_c0)), rr_p_sk)
        else:
            p_sk_boss_eff = float(j_alt)
        out_p_boss_eff.append(p_sk_boss_eff)

    return float(j_alt)


def _solve_blind_select_impl_v4(
    state: GameState,
    ctx: V4SolverContext,
) -> V4SearchResult:
    """Full V4 BLIND_SELECT solver covering select/skip/reroll_boss/sell_joker/use&sell_held_cons."""
    _reset_shop_ctx(ctx)
    sc: Dict[Any, Any] = {}
    n_eff = _n_eff_for_base(state, ctx, sig_cache=sc)
    fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
    dev_rounds = remaining_horizon(state)[0]
    slot, _, boss_key, _, _ = next_blind_info(state)
    entry = (state.blind_choices or {}).get(slot) or {}
    tag_key_root = str(entry.get("tag_key") or entry.get("tag") or "")
    ph = infer_primary_hand(state)[0]
    has_obs = observatory_xmult(state, ph) > 1.0
    has_cf = state.has_joker("j_campfire")
    has_pk = _has_active_perkeo(state)
    can_rr0 = _can_reroll_boss(state)
    lp = state.last_tarot_planet
    weak_lp = (not lp) or (lp == "c_fool") or (lp not in _FOOL_STRONG_LAST and PLANET_HAND_MAP.get(lp) != ph)

    slots = enumerate_macro_actions_v4(state, phase="BLIND_SELECT", allow_sells=True)
    exit_idx = find_exit_slot_idx(slots)

    # 1. Evaluate root `select_blind` with exact `apply_blind_win_transition_v4` + 2-Step Full-Ante Lookahead!
    # Use `_eval_j_full_batch_v4` (same Boss-reroll coupling yardstick as `aux_flat` on Small/Big; on Boss,
    # `select_blind` commits to fighting without rerolling so its fight value is `j_fight_0`).
    j_full_0s, j_fs, c_sel = _eval_j_full_batch_v4([state], ctx, n_eff, sig_cache=sc)
    j_root_base = float(j_fs[0]) if slot == "Boss" else float(j_full_0s[0])
    p_sel, c0 = float(c_sel[0].p_next), c_sel[0]
    p_boss_0 = _safe_p_boss(c0)
    boss_rr_ok_0 = _boss_rr_feasible_v4(state, slot, c0.hands_saved)
    j_sel, j_win_0, v_after_0 = _eval_select_blind_full_ante_v4(state, slot, j_root_base, c0, ctx, sc, n_eff, fast)
    sel_lift_after_win = max(0.0, v_after_0 - j_win_0) if (slot in ("Small", "Big") and p_sel > 1e-4) else 0.0

    q_tree = np.zeros(A_MAX_V4, dtype=np.float32)
    p_eff_bs = np.full(A_MAX_V4, np.nan, dtype=np.float32)
    suppressed: Set[int] = set()
    q_tree[exit_idx] = np.float32(j_sel)
    p_eff_bs[exit_idx] = np.float32(p_sel)
    tag_boss_skip_idx: int = -1
    tag_boss_skip_p: Optional[float] = None

    # Collect post-action states for `sell_joker`, `use_held_cons`, `sell_held_cons` to batch-evaluate cleanly!
    aux_flat: List[GameState] = []
    aux_map: Dict[Tuple[Any, ...], int] = {}
    aux_specs: List[Tuple[int, Tuple[Tuple[Any, ...], ...], bool, int, Optional[GameState]]] = []

    for i, sl in enumerate(slots):
        if not sl.legal or i == exit_idx:
            continue
        at = sl.act_type
        if at == _AT_SKIP_BLIND:
            tk = str(sl.meta.get("tag_key") or tag_key_root)
            p_sk_out: List[float] = []
            p_sk_boss_out: List[float] = []
            j_alt = _eval_skip_blind_full_ante_v4(
                state,
                slot,
                boss_key,
                entry,
                tk,
                ctx,
                sc,
                n_eff,
                fast,
                out_p=p_sk_out,
                out_p_boss_eff=p_sk_boss_out,
            )
            q_tree[i] = np.float32(j_alt)
            if p_sk_out:
                p_eff_bs[i] = np.float32(p_sk_out[0])
            if tk == "tag_boss" and p_sk_boss_out:
                tag_boss_skip_idx = i
                tag_boss_skip_p = p_sk_boss_out[0]
        elif at == _AT_REROLL_BOSS:
            if _can_reroll_boss(state):
                cap_rr = None if slot == "Boss" else (3 if fast else 4)
                rr_states: List[GameState] = []
                for b in _alt_boss_pool(state, boss_key, cap=cap_rr):
                    if (sr := apply_boss_reroll(state, b)) is not None:
                        if slot != "Boss":
                            sr.blind = state.blind
                        rr_states.append(sr)
                if rr_states:
                    if slot == "Boss":
                        rr_v, rr_cs_b = _eval_j_fight_batch_v4(rr_states, ctx, n_eff, sig_cache=sc)
                        j_rr_b = float(_retcon_k_val(rr_v, state, ctx=ctx, sc=sc))
                        p_eff_bs[i] = np.float32(_retcon_k_val([float(c.p_next) for c in rr_cs_b], state, is_prob=True))
                    else:
                        # Small/Big `reroll_boss`: evaluate fighting Small/Big after spending `$10` now vs keeping cash!
                        rr_vf, rr_cs = _eval_j_fight_batch_v4(rr_states, ctx, min(n_eff, 8 if fast else 12), sig_cache=sc)
                        # Batch win-transitions for all rerolled states on the EXACT same Blue-Seal yardstick as `select_blind`!
                        rr_win_flat: List[GameState] = []
                        rr_win_map: Dict[Tuple[Any, ...], int] = {}
                        rr_win_brs: List[Tuple[Tuple[Any, ...], ...]] = []
                        for sr_i, cr_i in zip(rr_states, rr_cs):
                            wbr = apply_blind_win_transition_v4(sr_i, slot, cr_i.hands_saved, include_blue_seal=True)
                            rr_win_brs.append(_add_br(rr_win_flat, rr_win_map, wbr, sc))
                        if rr_win_flat:
                            rr_w_full, _, rr_w_c = _eval_j_full_batch_v4(
                                rr_win_flat, ctx, min(n_eff, 8 if fast else 12), sig_cache=sc
                            )
                        else:
                            rr_w_full, rr_w_c = [], []

                        # Compute post-win lift strictly on the `$10`-lighter representative state (NO unspent-cash subsidy!).
                        rr_lift_after_win = 0.0
                        if rr_win_flat and rr_win_brs:
                            jw_list = [float(_br_val(wbr_k, rr_w_full)) for wbr_k in rr_win_brs]
                            med_k = sorted(range(len(jw_list)), key=lambda k_i: jw_list[k_i])[len(jw_list) // 2]
                            rep_wbr = rr_win_brs[med_k]
                            rep_idx_rr = max(rep_wbr, key=lambda t: t[0])[1]
                            jw_rep = jw_list[med_k]
                            p_win_rep = float(_br_val(rep_wbr, [float(cb.p_next) for cb in rr_w_c]))
                            v_shop1_rr = _eval_win_shop_v4(rr_win_flat[rep_idx_rr], jw_rep, ctx, sc, p_win_rep)
                            if slot == "Small":
                                s_rr_big_post1 = _strip_shop_tags_v4(rr_win_flat[rep_idx_rr])
                                c_rr_big_est = _post_shop1_combat_est(rr_w_c[rep_idx_rr], jw_rep, v_shop1_rr)
                                n_boss_rr = (12 if fast else max(n_eff, 24)) if int(state.ante) >= 8 else min(n_eff, 8 if fast else 12)
                                v_2step_rr = _eval_big_to_boss_2step_v4(
                                    s_rr_big_post1,
                                    jw_rep,
                                    c_rr_big_est,
                                    ctx,
                                    sc,
                                    n_boss_rr,
                                    shop1_lift_from=(jw_rep, v_shop1_rr),
                                )
                                if int(state.ante) >= 8:
                                    v_after_rr = max(v_shop1_rr, v_2step_rr) if float(c_rr_big_est.p_next) < 0.80 else (0.35 * v_shop1_rr + 0.65 * v_2step_rr)
                                elif float(c_rr_big_est.p_next) >= 0.80:
                                    v_after_rr = 0.50 * v_shop1_rr + 0.50 * v_2step_rr
                                else:
                                    v_after_rr = max(v_shop1_rr, 0.50 * v_shop1_rr + 0.50 * v_2step_rr)
                            else:
                                v_after_rr = v_shop1_rr
                            rr_lift_after_win = max(0.0, v_after_rr - jw_rep)

                        has_mad_rr = state.has_joker("j_madness") and any(
                            not j.eternal and j.key != "j_madness" for j in state.jokers
                        )
                        rr_vals_sb: List[float] = []
                        for vf_i, cr_i, wbr_i in zip(rr_vf, rr_cs, rr_win_brs):
                            jw_i = float(_br_val(wbr_i, rr_w_full)) if rr_w_full else float(vf_i)
                            v_shop_i = min(1.0, jw_i + rr_lift_after_win)
                            j_trans_i = float(cr_i.p_next) * v_shop_i
                            v_i = (
                                min(float(vf_i), j_trans_i)
                                if (has_mad_rr and j_trans_i < float(vf_i))
                                else max(float(vf_i), j_trans_i)
                            )
                            rr_vals_sb.append(v_i)
                        j_rr_b = float(_retcon_k_val(rr_vals_sb, state, ctx=ctx, sc=sc))
                        p_eff_bs[i] = np.float32(sum(float(c.p_next) for c in rr_cs) / float(len(rr_cs)))
                    q_tree[i] = np.float32(j_rr_b)
                else:
                    q_tree[i] = np.float32(j_sel)
                    p_eff_bs[i] = np.float32(p_sel)
            else:
                q_tree[i] = np.float32(max(0.0, j_sel - 0.05))
                suppressed.add(i)
        elif at in (_AT_SELL_JOKER, _AT_USE_HELD_CONS, _AT_SELL_HELD_CONS):
            raw_brs = list(sl.branches) if sl.branches else ([(1.0, sl.next_state)] if sl.next_state is not None else [])
            if not raw_brs:
                suppressed.add(i)
                continue
            hh_i = -1
            st_single = raw_brs[0][1] if len(raw_brs) == 1 else None
            unl_rr_b = (not can_rr0) and st_single is not None and _can_reroll_boss(st_single)

            if at == _AT_USE_HELD_CONS and "cons" in sl.meta:
                c = sl.meta["cons"]
                if c.set == "Planet" and has_obs and PLANET_HAND_MAP.get(c.key) == ph:
                    suppressed.add(i)
                elif c.key == "c_fool" and int(state.ante) < 8 and weak_lp:
                    suppressed.add(i)
                elif (
                    c.key == "c_hermit"
                    and not unl_rr_b
                    and int(state.money) < 18
                    and dev_rounds > 0
                    and not state.has_joker("j_vagabond")
                    and not has_pk
                    and st_single is not None
                ):
                    s_hh = copy.copy(st_single)
                    exp_liq = int(round(expected_liquid_cash_per_round(state, slot=slot, hands_saved=1.5)))
                    s_hh.money = int(state.money) + min(20, max(0, int(state.money) + max(4, exp_liq)))
                    hh_i = _add_to(aux_flat, aux_map, s_hh, sc)
            elif at == _AT_SELL_HELD_CONS and "cons" in sl.meta:
                c = sl.meta["cons"]
                if c.set == "Planet" and has_obs and PLANET_HAND_MAP.get(c.key) == ph and not unl_rr_b:
                    suppressed.add(i)
                elif c.key in _COMBAT_HOLD_CONS and not unl_rr_b and not has_cf:
                    suppressed.add(i)
                elif c.key == "c_hermit" and int(state.money) < 20 and dev_rounds > 0 and not has_cf and not unl_rr_b:
                    suppressed.add(i)
                elif (
                    c.key == "c_hermit"
                    and not unl_rr_b
                    and int(state.money) < 18
                    and dev_rounds > 0
                    and not state.has_joker("j_vagabond")
                    and not has_pk
                    and st_single is not None
                ):
                    s_hh = copy.copy(st_single)
                    exp_liq = int(round(expected_liquid_cash_per_round(state, slot=slot, hands_saved=1.5)))
                    s_hh.money = int(state.money) + min(20, max(0, int(state.money) + max(4, exp_liq)))
                    hh_i = _add_to(aux_flat, aux_map, s_hh, sc)
                elif c.key == "c_fool" and int(state.ante) < 8 and not has_cf and not unl_rr_b:
                    suppressed.add(i)

            br_a = _add_br(aux_flat, aux_map, raw_brs, sc)
            aux_specs.append((i, br_a, _is_ha_slot(sl), hh_i, st_single))

    # Only when facing a lethal Boss (`p_boss < 0.25`) without voucher Boss reroll AND `tag_boss` skip genuinely
    # rescues survival (`>= max(0.15, p_boss_0 + 0.15)`) AND beats `select_blind` in `q_tree`, switch ALL actions
    # (`select_blind`, `skip_blind`, `aux`, and `j_diet_cola` skip) atomically onto the Boss-aware `min(p_next, p_boss)`
    # yardstick so `q_neural` cannot veto a genuine Boss-rescue skip while every non-cliff state stays purely on `p_next`.
    boss_cliff_tag_boss = (
        slot in ("Small", "Big")
        and p_boss_0 < 0.25
        and (not boss_rr_ok_0)
        and tag_boss_skip_idx >= 0
        and (tag_boss_skip_p is not None)
        and (tag_boss_skip_p >= max(0.15, p_boss_0 + 0.15))
        and (float(q_tree[tag_boss_skip_idx]) > float(q_tree[exit_idx]))
    )
    if boss_cliff_tag_boss:
        p_eff_bs[exit_idx] = np.float32(min(p_sel, p_boss_0))
        p_eff_bs[tag_boss_skip_idx] = np.float32(tag_boss_skip_p)

    # Batch-evaluate ALL BLIND_SELECT `sell_joker` / `use_held_cons` / `sell_held_cons` actions on a symmetric yardstick!
    if aux_flat:
        # `_eval_j_full_batch_v4` automatically prices unlocking `$10` Boss reroll via Boss-reroll coupling!
        aux_full, aux_fights, aux_combs = _eval_j_full_batch_v4(aux_flat, ctx, n_eff, sig_cache=sc)
        aux_pe = _eff_p(aux_flat, aux_full, aux_combs, sc)
        aux_pe_eff = (
            [
                float(pe_a)
                if _boss_rr_feasible_v4(st_a, slot, c_a.hands_saved)
                else min(float(pe_a), _safe_p_boss(c_a))
                for st_a, pe_a, c_a in zip(aux_flat, aux_pe, aux_combs)
            ]
            if boss_cliff_tag_boss
            else aux_pe
        )
        aux_eff_vals = list(aux_full)

        # On Small/Big blinds, align post-action states with the SAME `apply_blind_win_transition_v4` + win-shop yardstick!
        if slot in ("Small", "Big"):
            win_flat: List[GameState] = []
            win_map: Dict[Tuple[Any, ...], int] = {}
            win_brs_by_aux: Dict[int, Tuple[Tuple[Any, ...], ...]] = {}
            for a_idx, (st_a, c_a) in enumerate(zip(aux_flat, aux_combs)):
                if float(c_a.p_next) <= 1e-6:
                    continue
                wbr = apply_blind_win_transition_v4(st_a, slot, c_a.hands_saved, include_blue_seal=True)
                if wbr:
                    win_brs_by_aux[a_idx] = _add_br(win_flat, win_map, wbr, sc)
            if win_flat:
                wf_vals = _eval_j_full_batch_v4(win_flat, ctx, n_eff, sig_cache=sc)[0]
                for a_idx, wbr_i in win_brs_by_aux.items():
                    jw_a = float(_br_val(wbr_i, wf_vals))
                    p_a = float(aux_combs[a_idx].p_next)
                    v_shop_a = _val_xfer(jw_a, j_win_0, min(1.0, j_win_0 + sel_lift_after_win))
                    j_trans_a = p_a * v_shop_a
                    st_a = aux_flat[a_idx]
                    has_mad_a = st_a.has_joker("j_madness") and any(not j.eternal and j.key != "j_madness" for j in st_a.jokers)
                    # Note: preserve Boss-reroll coupling (`aux_full[a_idx]`) if it already beat `aux_fights[a_idx]`!
                    base_a = aux_full[a_idx]
                    aux_eff_vals[a_idx] = (
                        min(base_a, j_trans_a) if (has_mad_a and j_trans_a < base_a) else max(base_a, j_trans_a)
                    )

        p_surv_bs = min(0.95, p_sel)
        for slot_idx, br_a, is_ha, hh_i, st_single in aux_specs:
            val_a = (
                _ha_val([(t[0], aux_eff_vals[t[1]], aux_pe[t[1]]) for t in br_a], max(p_sel, j_sel))
                if is_ha
                else float(_br_val(br_a, aux_eff_vals))
            )
            p_a_val = float(_br_val(br_a, aux_pe_eff))
            if hh_i >= 0 and p_sel >= 0.85:
                hpen = max(0.0, p_surv_bs * float(aux_eff_vals[hh_i]) + (1.0 - p_surv_bs) * j_sel - j_sel)
                val_a = max(0.0, val_a - hpen)

            # Special continuation: selling `j_diet_cola` grants `tag_double` -> immediately evaluate `skip_blind` with 2x tag!
            sl = slots[slot_idx]
            if (
                slot in ("Small", "Big")
                and sl.act_type == _AT_SELL_JOKER
                and st_single is not None
                and sl.meta.get("joker") is not None
                and sl.meta["joker"].key == "j_diet_cola"
            ):
                p_cola_out: List[float] = []
                p_cola_boss_out: List[float] = []
                j_cola_skip = _eval_skip_blind_full_ante_v4(
                    st_single,
                    slot,
                    boss_key,
                    entry,
                    tag_key_root,
                    ctx,
                    sc,
                    n_eff,
                    fast,
                    out_p=p_cola_out,
                    out_p_boss_eff=p_cola_boss_out,
                )
                if j_cola_skip > val_a:
                    val_a = j_cola_skip
                    if boss_cliff_tag_boss and p_cola_boss_out:
                        p_a_val = p_cola_boss_out[0]
                    elif p_cola_out:
                        p_a_val = p_cola_out[0]

            # Special continuation: `sell_joker` / `use_held_cons` / `sell_held_cons` that newly unlocks `$10` Boss reroll on Small/Big!
            if (
                slot == "Boss"
                and (not can_rr0)
                and st_single is not None
                and _can_reroll_boss(st_single)
                and slot_idx not in suppressed
            ):
                # Already priced inside `aux_full`, ensure full alt-boss pool check on terminal Boss!
                rr_alt_s = [
                    sr for b in _alt_boss_pool(st_single, boss_key, cap=None if dev_rounds <= 0 else 4)
                    if (sr := apply_boss_reroll(st_single, b)) is not None
                ]
                if rr_alt_s:
                    rr_v_s, rr_c_s = _eval_j_fight_batch_v4(rr_alt_s, ctx, n_eff, sig_cache=sc)
                    val_a = max(val_a, float(_retcon_k_val(rr_v_s, st_single, ctx=ctx, sc=sc)))
                    p_a_val = max(p_a_val, float(_retcon_k_val([float(c.p_next) for c in rr_c_s], st_single, is_prob=True)))

            q_tree[slot_idx] = np.float32(max(0.0, val_a))
            p_eff_bs[slot_idx] = np.float32(p_a_val)

    dec_ctx, act_ints, act_nums = encode_decision_and_actions_v4(
        state, slots, phase="BLIND_SELECT", shop_steps=0, combat=c0
    )
    return _fuse_v4_policy_q(
        state=state,
        phase="BLIND_SELECT",
        slots=slots,
        q_tree=q_tree,
        dec_ctx=dec_ctx,
        act_ints=act_ints,
        act_nums=act_nums,
        exit_idx=exit_idx,
        eps_exit=_eps(j_sel, False, 1e-3),
        suppressed=suppressed,
        ctx=ctx,
        combat=c0,
        dc_sig=sc,
        p_eff=p_eff_bs,
    )


def solve_blind_select_v4(
    state: GameState,
    ctx: Optional[V4SolverContext] = None,
) -> Union[BlindDecision, ConsumableAction]:
    """Decide optimal BLIND_SELECT action via V4 2-Step Full-Ante Lookahead + Dueling Q_theta + policy fusion."""
    ctx = _ensure_ctx(ctx)
    return _solve_blind_select_impl_v4(state, ctx).decision


# ---------------------------------------------------------------------------
# 9. Unified Public Search Entrypoint & Compatibility Aliases
# ---------------------------------------------------------------------------


def search_v4(
    state: GameState,
    ctx: Optional[V4SolverContext] = None,
    phase: Optional[str] = None,
    shop_actions_taken: int = 0,
    in_shop: bool = True,
    bought_keys: Optional[Set[str]] = None,
    prot_cons: Optional[Dict[str, int]] = None,
) -> V4SearchResult:
    """Unified public V4 search returning `V4SearchResult` for `SHOP`, `PACK`, or `BLIND_SELECT`."""
    ctx = _ensure_ctx(ctx)
    ph = detect_phase(state, phase)
    if ph == "PACK":
        return _solve_pack_impl_v4(state, ctx, in_shop=in_shop)
    if ph == "BLIND_SELECT":
        return _solve_blind_select_impl_v4(state, ctx)
    bk = set(bought_keys) if bought_keys is not None else set()
    pc = dict(prot_cons) if prot_cons is not None else {}
    return _solve_shop_impl_v4(state, ctx, shop_actions_taken=shop_actions_taken, bought_keys=bk, prot=pc)


# Public compatibility aliases
solve_shop = solve_shop_v4
solve_pack = solve_pack_v4
solve_blind_select = solve_blind_select_v4


def choose_luchador_sell(state: GameState, ctx: Optional[Any] = None) -> Optional[int]:
    """Delegate cleanly to `solver_v4.bellman_combat.choose_luchador_sell_v4`."""
    return choose_luchador_sell_v4(state, ctx)


def choose_verdant_leaf_sell(state: GameState, ctx: Optional[Any] = None) -> Optional[int]:
    """Delegate cleanly to `solver_v4.bellman_combat.choose_verdant_leaf_sell_v4`."""
    return choose_verdant_leaf_sell_v4(state, ctx)


def decide_in_round_consumable(state: GameState, ctx: Optional[Any] = None) -> Optional[ConsumableAction]:
    """Delegate cleanly to `solver_v4.bellman_combat.decide_in_round_consumable_v4`."""
    return decide_in_round_consumable_v4(state, ctx)


__all__ = [
    "_SHOP_CONS_MERGED",
    "ActionSlotV4",
    "V4SearchResult",
    "V4SolverContext",
    "_eval_j_full_batch",
    "_eval_j_full_batch_v4",
    "_fuse_v4_policy_q",
    "search_v4",
    "solve_shop_v4",
    "solve_pack_v4",
    "solve_blind_select_v4",
    "solve_shop",
    "solve_pack",
    "solve_blind_select",
    "choose_luchador_sell",
    "choose_verdant_leaf_sell",
    "decide_in_round_consumable",
    "compute_blind_shadow_prices",
]
