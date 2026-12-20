"""Canonical V4 macro action space (`A_MAX_V4 = 48`), complete Gold Stake action families, and feature encoder."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from balatro_ai.engine.cards import HAND_ORDER, RANK_TO_ID, SUITS, GameState, JokerCard, ShopItem
from balatro_ai.engine.joker_metadata import BLUEPRINT_INCOMPATIBLE_KEYS, RETRIGGER_JOKER_KEYS
from balatro_ai.sim.catalog import BOOSTERS, JOKERS, PLANETS, TAGS, VOUCHER_KEYS
from balatro_ai.solver_v2.fast_sim import next_blind_info
from balatro_ai.solver_v2.features import (
    CONS_VOCAB,
    CONS_VOCAB_SIZE,
    JOKER_VOCAB,
    JOKER_VOCAB_SIZE,
    MAX_CONSUMABLES,
    MAX_JOKERS,
    _clamp_log_ratio,
)
from balatro_ai.solver_v2.semantics import (
    PLANET_HAND_MAP,
    effective_interest_cap,
    expected_joker_econ_per_round,
    infer_primary_hand,
    joker_live_scalars,
)
from balatro_ai.solver_v2.transitions import (
    _HAND_ONLY_KEYS,
    _HAND_SPECTRALS,
    _TAROT_HIGHLIGHT,
    BlindDecision,
    ConsumableAction,
    ShopDecision,
    _alt_boss_pool,
    _can_hold_targetless,
    _can_reroll_boss,
    _can_use_consumable,
    _card_key,
    _idx1,
    _item_key,
    _remove_shop_item,
    _sold_bases,
    _state_sig,
    _step_rr,
    _vis_card,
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
    expand_hand_preview_branches,
    expand_sell_joker_branches,
    is_legal_payment,
    item_to_joker_card,
    pick_best_consumable_targets,
)
from balatro_ai.solver_v4.features_v4 import (
    _JOKER_SCALING_RATE,
    _SKIP_TAG_BASE_VAL,
    _rem_blinds_for_state,
)
from balatro_ai.solver_v4.physics import (
    expand_consumable_eval_branches_v4,
    expand_immolate_branches,
    expand_sigil_ouija_uniform,
    expected_joker_liquid_cash,
)

# Pinned V4.1 action-space dimensions
A_MAX_V4: int = 48
DEC_CTX_V4: int = 32
ACT_INTS_V4: int = 16
ACT_NUMS_V4: int = 42

# Convenient aliases matching V3 naming
A_MAX: int = A_MAX_V4
DEC_CTX_DIM: int = DEC_CTX_V4
ACT_INTS: int = ACT_INTS_V4
ACT_NUMS: int = ACT_NUMS_V4

N_ACT_TYPES, N_VOUCHERS, N_BOOSTER_KINDS, N_TAGS = 18, 33, 6, 25
N_EDITIONS, N_RARITIES, N_STICKERS, N_ENH, N_SEALS, N_SUITS, N_HAND_IDS = 5, 5, 16, 9, 5, 5, 13

ACT_TYPE_MAP: Dict[str, int] = {
    "PAD": 0,
    "next_round": 1,
    "reroll": 2,
    "buy_joker": 3,
    "swap_joker": 4,
    "buy_voucher": 5,
    "buy_booster": 6,
    "buy_and_use_cons": 7,
    "hold_cons": 8,
    "buy_playing_card": 9,
    "use_held_cons": 10,
    "sell_held_cons": 11,
    "sell_joker": 12,
    "pack_select": 13,
    "pack_skip": 14,
    "select_blind": 15,
    "skip_blind": 16,
    "reroll_boss": 17,
}
VOUCHER_ID_MAP: Dict[str, int] = {k: i + 1 for i, k in enumerate(sorted(VOUCHER_KEYS))}
BOOSTER_KIND_MAP: Dict[str, int] = {"Arcana": 1, "Celestial": 2, "Standard": 3, "Buffoon": 4, "Spectral": 5}
TAG_ID_MAP: Dict[str, int] = {k: i + 1 for i, k in enumerate(sorted(TAGS))}
ENH_ID_MAP: Dict[str, int] = {
    "m_bonus": 1, "m_mult": 2, "m_wild": 3, "m_glass": 4, "m_steel": 5, "m_stone": 6, "m_gold": 7, "m_lucky": 8,
}
SEAL_ID_MAP: Dict[str, int] = {"Blue": 1, "Red": 2, "Purple": 3, "Gold": 4}
SUIT_ID_MAP: Dict[str, int] = {s: i + 1 for i, s in enumerate(SUITS)}
ED_ID_MAP: Dict[str, int] = {"foil": 1, "holo": 2, "polychrome": 3, "negative": 4}
RAR_ID_MAP: Dict[int, int] = {1: 1, 2: 2, 3: 3, 4: 4}
STK_ID_MAP: Dict[str, int] = {"none": 0, "eternal": 1, "perishable": 2, "rental": 4, "debuff": 8}
HAND_ID_MAP: Dict[str, int] = {h: i + 1 for i, h in enumerate(HAND_ORDER)}

_EXIT_ACT_TYPES = frozenset({ACT_TYPE_MAP["next_round"], ACT_TYPE_MAP["pack_skip"], ACT_TYPE_MAP["select_blind"]})
# Combat Tarots held for in-round play (c_immolate is NOT here: it uses 4-branch destroy-5 + $20 preview!)
_COMBAT_HOLD_CONS = frozenset({"c_justice", "c_chariot"})
_PACK_CONS_GENS = frozenset({"c_fool", "c_emperor", "c_high_priestess"})
_PACK_JOKER_GENS = frozenset({"c_soul", "c_wraith", "c_judgement", "c_ankh"})
_SLOT_NEED_CONS = frozenset({"c_judgement", "c_wraith", "c_soul", "c_ankh"})
_EDITION_TARGET_CONS = frozenset({"c_ectoplasm", "c_wheel_of_fortune"})
_ED_BON = {"foil": (50.0, 0.0, 1.0), "holo": (0.0, 10.0, 1.0), "polychrome": (0.0, 0.0, 1.5)}
_BOOSTER_TOKS = (
    ("arcana", "Arcana"),
    ("tarot", "Arcana"),
    ("celestial", "Celestial"),
    ("planet", "Celestial"),
    ("standard", "Standard"),
    ("buffoon", "Buffoon"),
    ("spectral", "Spectral"),
)


@dataclass
class ActionSlot:
    slot_idx: int
    act_type: int
    decision: Any
    legal: bool
    visible: bool
    is_chance: bool
    key: str
    next_state: Optional[GameState] = None
    branches: Optional[List[Tuple[float, GameState]]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


def detect_phase(state: GameState, phase: Optional[str] = None) -> str:
    if phase is not None:
        return phase
    sn = str(state.state_name or "").upper()
    return "PACK" if ("PACK" in sn or "BOOSTER" in sn) else ("BLIND_SELECT" if "BLIND" in sn else "SHOP")


def find_exit_slot_idx(slots: Sequence[ActionSlot]) -> int:
    return next((i for i, sl in enumerate(slots) if sl.act_type in _EXIT_ACT_TYPES), 0 if slots else -1)


def shop_shelf_sig(state: GameState) -> Tuple[Any, ...]:
    if not (state.shop_jokers or state.shop_vouchers or state.shop_boosters):
        return ((), (), ())
    return (
        tuple(_item_key(it) for it in state.shop_jokers),
        tuple((v.key, int(v.cost)) for v in state.shop_vouchers),
        tuple((b.key, int(b.cost), int(b.choose or 1), int(b.extra or 0)) for b in state.shop_boosters),
    )


def pack_cards_sig(state: GameState) -> Tuple[Any, ...]:
    if not state.pack_cards and not state.pack_choices_left and not state.pack_type:
        return ("", 0, ())
    return (
        str(state.pack_type or ""),
        int(state.pack_choices_left or 0),
        tuple((*_card_key(c), bool(c.get("can_select", True))) for c in state.pack_cards),
    )


def tree_state_sig(state: GameState, dc: Optional[Dict[Any, Any]] = None) -> Tuple[Any, ...]:
    return (str(state.state_name or ""), _state_sig(state, dc), shop_shelf_sig(state), pack_cards_sig(state))


def _slot(
    at_name: str,
    decision: Any,
    key: str,
    legal: bool = True,
    visible: bool = True,
    is_chance: bool = False,
    next_state: Optional[GameState] = None,
    branches: Optional[List[Tuple[float, GameState]]] = None,
    **meta: Any,
) -> ActionSlot:
    m: Dict[str, Any] = {"cost": 0, "is_shop_shelf": False, "is_pack_card": False}
    m.update(meta)
    return ActionSlot(0, ACT_TYPE_MAP[at_name], decision, legal, visible, is_chance, key, next_state, branches, m)


def _br_slot(
    at_name: str,
    decision: Any,
    key: str,
    brs: Sequence[Tuple[float, GameState]],
    **meta: Any,
) -> ActionSlot:
    is_ch = len(brs) > 1
    return _slot(
        at_name,
        decision,
        key,
        True,
        True,
        is_ch,
        None if is_ch else (brs[0][1] if brs else None),
        list(brs) if is_ch else None,
        **meta,
    )


def _booster_kind_name(key: str, name: str = "") -> str:
    if (kind := str(BOOSTERS.get(key, {}).get("kind") or "")) in BOOSTER_KIND_MAP:
        return kind
    low = f"{key} {name}".lower()
    return next((k for tok, k in _BOOSTER_TOKS if tok in low), "")


def _stk_id(eternal: bool, perishable: bool, rental: bool, debuff: bool) -> int:
    return int(bool(eternal)) | (2 * int(bool(perishable))) | (4 * int(bool(rental))) | (8 * int(bool(debuff)))


def _mk_swap_dec(vj: Any, vi: int, it: ShopItem, tag: str, use: bool = False) -> ShopDecision:
    dec = ShopDecision(
        "sell_joker",
        "",
        _idx1(vj, vi + 1),
        f"{tag} {vj.key}->{it.key}",
        int(it.sort_id or 0),
        str(it.key),
    )
    if use:
        setattr(dec, "buy_after_sell_use", True)
    return dec


def _victim_sort_key(state: GameState, vi: int) -> Tuple[int, int, int, int]:
    j = state.jokers[vi]
    return (0 if (j.debuff or j.rental or j.key == "j_diet_cola") else 1, int(j.rarity or 1), int(j.sell_cost), vi)


def _cons_sell_val(c: Any) -> int:
    sc = int(getattr(c, "sell_cost", 0) or 0)
    return sc if sc > 0 else max(1, int(getattr(c, "cost", 0) or 0) // 2)


def _has_unused_boss_reroll_voucher(state: GameState) -> bool:
    return ("v_directors_cut" in state.vouchers and not state.boss_rerolled) or ("v_retcon" in state.vouchers)


def _refresh_pack_state(s: GameState, drop_idx: int = -1, had_live_hand: bool = False) -> GameState:
    ns = copy.copy(s)
    rem = [c for i, c in enumerate(s.pack_cards) if i != drop_idx] if drop_idx >= 0 else list(s.pack_cards)
    if int(ns.pack_choices_left) <= 0 or not rem:
        ns.pack_cards, ns.pack_choices_left, ns.pack_type = [], 0, ""
        if ns.state_name != "SELECTING_HAND":
            ns.hand = []
        return ns
    has_js = len(ns.jokers) < int(ns.joker_slots)
    if ns.hand:
        hl_ovr: Optional[int] = None
    elif had_live_hand:
        hl_ovr = 0
    elif ns.full_deck:
        hl_ovr = min(len(ns.full_deck), max(1, int(ns.hand_size or 8)))
    else:
        hl_ovr = None
    out_c = []
    for ni, pc in enumerate(rem, start=1):
        cp = dict(pc)
        cp["index"] = ni
        cset = str(cp.get("set") or "")
        if cset == "Joker":
            cp["can_select"], cp["can_use"] = (cp.get("edition") == "negative") or has_js, False
        elif cset in ("Tarot", "Planet", "Spectral"):
            cs = _can_use_consumable(ns, str(cp.get("key") or ""), cset, from_shop=True, hand_len=hl_ovr)
            cp["can_select"], cp["can_use"] = cs, cs
        else:
            cp["can_select"] = True
        out_c.append(cp)
    ns.pack_cards = out_c
    return ns


def _lite_enc_state(base: GameState, money: int, free_delta: int = 0) -> GameState:
    """Minimal shallow state carrying exact `money`, `joker_slots`, and interest params for action encoding."""
    s = copy.copy(base)
    s.money = int(money)
    if free_delta:
        s.joker_slots = int(base.joker_slots) + int(free_delta)
    return s


def _fast_cons_enc_state(
    state: GameState,
    base: GameState,
    key: str,
    cset: str,
    cost: int,
    from_shop: bool,
) -> Optional[Tuple[bool, Optional[GameState]]]:
    """O(1) branch-free `(legal, next_state)` for encoding targetless consumables; `None` requests full fallback."""
    free_delta_base = (int(base.joker_slots) - len(base.jokers)) - (int(state.joker_slots) - len(state.jokers))
    m_rem = int(base.money) - int(cost)
    if cset == "Planet" or key in PLANETS or key == "c_black_hole":
        return True, (None if base is state else _lite_enc_state(base, m_rem, 0))
    if key == "c_wheel_of_fortune":
        elig = [j for j in base.jokers if j.edition is None]
        if not elig:
            return False, None
        if base is state:
            return True, None
        is_multi = any(not j.debuff and not j.hidden for j in elig)
        return True, (_lite_enc_state(state, m_rem, free_delta_base) if is_multi else _lite_enc_state(base, m_rem, 0))
    if key == "c_hermit":
        return True, _lite_enc_state(base, m_rem + min(20, max(0, m_rem)), 0)
    if key == "c_temperance":
        payout = min(50, sum(max(0, int(j.sell_cost)) for j in base.jokers))
        return True, _lite_enc_state(base, m_rem + payout, 0)
    if key in ("c_judgement", "c_wraith", "c_soul"):
        if len(base.jokers) >= int(base.joker_slots):
            return False, None
        m_after = 0 if key == "c_wraith" else m_rem
        return True, _lite_enc_state(state, m_after, free_delta_base - 1)
    if key == "c_ectoplasm":
        elig = [j for j in base.jokers if j.edition is None]
        if not elig:
            return False, None
        if base is state:
            return True, _lite_enc_state(state, m_rem, 1)
        cls_cnt = len({(j.eternal, j.perishable, j.rental, j.debuff) for j in elig})
        return True, (
            _lite_enc_state(state, m_rem, free_delta_base + 1)
            if cls_cnt > 1
            else _lite_enc_state(base, m_rem, 1)
        )
    if key in ("c_fool", "c_emperor", "c_high_priestess", "c_hex", "c_ankh"):
        return None
    if not _can_use_consumable(base, key, cset, from_shop=from_shop):
        return False, None
    return True, (None if base is state else _lite_enc_state(base, m_rem, 0))


def _sell_joker_slot(
    state: GameState,
    vi: int,
    bs: Optional[GameState],
    context: str,
    for_encoding_only: bool = False,
) -> ActionSlot:
    j = state.jokers[vi]
    if context == "SHOP":
        dec: Any = ShopDecision("sell_joker", "", _idx1(j, vi + 1), f"sell {j.key}")
    elif context == "PACK":
        dec = ConsumableAction("sell_joker", _idx1(j, vi + 1), reason=f"pack sell {j.key}")
    else:
        dec = ConsumableAction("sell_joker", _idx1(j, vi + 1), reason=f"blind sell {j.key}")
    if for_encoding_only:
        ns_enc: Optional[GameState] = None
        if j.key in ("j_to_the_moon", "j_invisible"):
            ns_enc = bs
            if j.key == "j_invisible" and bs is not None:
                ab = j.ability if isinstance(j.ability, dict) else {}
                rem_len = len(state.jokers) - 1
                if (
                    not j.debuff
                    and rem_len > 1
                    and rem_len < max(0, int(state.joker_slots) - int(j.edition == "negative"))
                    and int(ab.get("invis_rounds", 0) or 0) >= int(ab.get("extra", 2) or 2)
                ):
                    ns_enc = _lite_enc_state(
                        state,
                        int(state.money) + int(j.sell_cost),
                        -1 if j.edition == "negative" else 0,
                    )
        return _slot("sell_joker", dec, f"sell_joker:{vi}:{j.key}", True, True, False, ns_enc, joker=j, victim_idx=vi, sell_val=int(j.sell_cost))
    assert bs is not None
    brs = expand_sell_joker_branches(state, vi, bs)
    if context == "PACK":
        had_h = bool(state.hand)
        brs = [(w, _refresh_pack_state(sb, had_live_hand=had_h)) for w, sb in brs]
    return _br_slot("sell_joker", dec, f"sell_joker:{vi}:{j.key}", brs, joker=j, victim_idx=vi, sell_val=int(j.sell_cost))


def copier_live_synergy(
    j_obj: JokerCard,
    state: GameState,
    prim_hand: str,
    *,
    exclude_idx: Optional[int] = None,
) -> Tuple[float, float, float, float, float]:
    """Compute live `(chips, mult, xmult, econ, retrigger)` for any Joker, fixing Blueprint/Brainstorm in shop/pack."""
    if j_obj.debuff or j_obj.hidden:
        return (0.0, 0.0, 1.0, 0.0, 0.0)

    if j_obj.key in ("j_blueprint", "j_brainstorm"):
        compat = [
            o
            for idx, o in enumerate(state.jokers)
            if idx != exclude_idx
            and not o.hidden
            and not o.debuff
            and o.key not in ("j_blueprint", "j_brainstorm")
            and o.key not in BLUEPRINT_INCOMPATIBLE_KEYS
        ]
        best_sc = (-1.0, -1)
        best_c, best_m, best_xm = 0.0, 0.0, 1.0
        best_econ = 0.0
        best_retrig = 0.0
        for cj in compat:
            tc, tm, txm = joker_live_scalars(cj, state, prim_hand)
            bc0, bm0, be0 = _ED_BON.get(cj.edition or "", (0.0, 0.0, 1.0))
            rc, rm, rxm = max(0.0, tc - bc0), max(0.0, tm - bm0), max(1.0, txm / be0)
            rtrig = 2.0 if cj.key == "j_hanging_chad" else (1.0 if cj.key in RETRIGGER_JOKER_KEYS else 0.0)
            sc_k = ((1.0 + 0.5 * rtrig) * rxm * (1.0 + 0.03 * rm + 0.005 * rc), int(cj.rarity or 1))
            if sc_k > best_sc:
                best_sc = sc_k
                best_c, best_m, best_xm = rc, rm, rxm
            econ_c = max(expected_joker_liquid_cash(cj, state), expected_joker_econ_per_round(cj, state))
            if econ_c > best_econ:
                best_econ = econ_c
            if rtrig > best_retrig:
                best_retrig = rtrig
        c_ed, m_ed, xm_ed = _ED_BON.get(j_obj.edition or "", (0.0, 0.0, 1.0))
        return (best_c + c_ed, best_m + m_ed, max(1.0, best_xm * xm_ed), best_econ, best_retrig)

    jc, jm, jxm = joker_live_scalars(j_obj, state, prim_hand)
    j_econ = max(expected_joker_liquid_cash(j_obj, state), expected_joker_econ_per_round(j_obj, state))
    j_retrig = 2.0 if j_obj.key == "j_hanging_chad" else (1.0 if j_obj.key in RETRIGGER_JOKER_KEYS else 0.0)
    return (jc, jm, max(1.0, jxm), j_econ, j_retrig)


def _enumerate_shop(
    state: GameState,
    bought_keys: set[str],
    prot_cons: Dict[str, int],
    allow_sells: bool,
    for_encoding_only: bool = False,
) -> List[ActionSlot]:
    core: List[ActionSlot] = []
    unaff: List[ActionSlot] = []
    swaps: List[Tuple[Tuple[int, ...], ActionSlot]] = []

    has_pk = any(not j.debuff and not j.hidden and j.key == "j_perkeo" for j in state.jokers)
    if for_encoding_only:
        core.append(_slot("next_round", ShopDecision("next_round", reason="next_round"), "next_round", True, True, False, state))
    else:
        pk_brs = apply_perkeo_shop_exit(state) if (has_pk and state.consumables) else [(1.0, state)]
        core.append(_br_slot("next_round", ShopDecision("next_round", reason="next_round"), "next_round", pk_brs))

    rc = 0 if int(state.free_rerolls) > 0 else max(0, int(state.reroll_cost))
    can_rr = is_legal_payment(state, rc)
    core.append(
        _slot(
            "reroll",
            ShopDecision("reroll", reason="reroll"),
            "reroll",
            can_rr,
            True,
            True,
            None if (for_encoding_only or not can_rr) else _step_rr(state, state.has_joker("j_flash")),
            cost=rc,
        )
    )

    for pos, b in enumerate(state.shop_boosters, start=1):
        can_pay, nxt_b = is_legal_payment(state, b.cost), None
        if can_pay and not for_encoding_only:
            nxt_b = copy.copy(state)
            nxt_b.money = int(state.money) - int(b.cost)
            nxt_b.shop_boosters = _remove_shop_item(state.shop_boosters, b)
            nxt_b.pack_choices_left = max(1, int(BOOSTERS.get(b.key, {}).get("choose") or b.choose or 1))
        core.append(
            _slot(
                "buy_booster",
                ShopDecision("buy_booster", "boosters", _idx1(b, pos), f"booster {b.key}"),
                f"buy_booster:{pos}:{b.key}",
                can_pay,
                True,
                True,
                nxt_b,
                booster=b,
                cost=int(b.cost),
                is_shop_shelf=True,
            )
        )

    for pos, v in enumerate(state.shop_vouchers, start=1):
        if for_encoding_only:
            can_v = bool(v.key) and v.key not in state.vouchers and is_legal_payment(state, v.cost)
            nv = apply_buy_voucher(state, v) if (can_v and v.key in ("v_seed_money", "v_money_tree")) else None
            v_legal = can_v
        else:
            nv = apply_buy_voucher(state, v) if is_legal_payment(state, v.cost) else None
            v_legal = nv is not None
        core.append(
            _slot(
                "buy_voucher",
                ShopDecision("buy_voucher", "vouchers", _idx1(v, pos), f"voucher {v.key}"),
                f"buy_voucher:{pos}:{v.key}",
                v_legal,
                True,
                False,
                nv,
                item=v,
                cost=int(v.cost),
                is_shop_shelf=True,
            )
        )

    has_cf = state.has_joker("j_campfire")
    full_slots = len(state.jokers) >= int(state.joker_slots)
    need_rr_cash = _has_unused_boss_reroll_voucher(state) and not is_legal_payment(state, 10)
    all_bases_cache: Optional[List[Tuple[int, GameState]]] = None

    def _get_all_bases() -> List[Tuple[int, GameState]]:
        nonlocal all_bases_cache
        if all_bases_cache is None:
            all_bases_cache = sorted(_sold_bases(state), key=lambda vb: _victim_sort_key(state, vb[0]))
        return all_bases_cache

    for pos, it in enumerate(state.shop_jokers, start=1):
        idx, can_pay = _idx1(it, pos), is_legal_payment(state, it.cost)
        if it.set == "Joker":
            fits = (not full_slots) or (it.edition == "negative")
            if fits and can_pay and bool(it.key):
                if for_encoding_only and it.key in JOKER_VOCAB and it.key != "j_to_the_moon":
                    nj: Optional[GameState] = None
                    buy_ok = True
                else:
                    nj = apply_buy_joker(state, it, None)
                    buy_ok = nj is not None
            else:
                nj, buy_ok = None, False
            if buy_ok:
                core.append(
                    _slot(
                        "buy_joker",
                        ShopDecision("buy_joker", "jokers", idx, f"buy {it.key}"),
                        f"buy_joker:{pos}:{it.key}",
                        True,
                        True,
                        False,
                        nj,
                        item=it,
                        cost=int(it.cost),
                        is_shop_shelf=True,
                    )
                )
            else:
                n_sw = 0
                tag = "swap" if (full_slots and it.edition != "negative") else "afford"
                for vi, bs in _get_all_bases():
                    vj = state.jokers[vi]
                    if vj.key == it.key and vj.key in bought_keys:
                        continue
                    if not is_legal_payment(bs, it.cost) or not it.key:
                        continue
                    if for_encoding_only and it.key in JOKER_VOCAB and it.key != "j_to_the_moon":
                        if len(bs.jokers) >= int(bs.joker_slots) and it.edition != "negative":
                            continue
                        nj_sw: Optional[GameState] = _lite_enc_state(
                            bs, int(bs.money) - int(it.cost), 0 if it.edition == "negative" else -1
                        )
                    else:
                        nj_sw = apply_buy_joker(bs, it, None)
                        if nj_sw is None:
                            continue
                    # Round-robin priority key ensures every shop item gets its best victim before 2nd victims.
                    pri = (n_sw, *_victim_sort_key(state, vi)[:3], pos, vi)
                    swaps.append(
                        (
                            pri,
                            _slot(
                                "swap_joker",
                                _mk_swap_dec(vj, vi, it, tag),
                                f"swap_joker:{vi}->{pos}:{it.key}",
                                True,
                                True,
                                False,
                                nj_sw,
                                item=it,
                                victim_idx=vi,
                                cost=int(it.cost),
                                sell_val=int(vj.sell_cost),
                                post_sell_state=bs,
                                is_shop_shelf=True,
                            ),
                        )
                    )
                    n_sw += 1
                if fits or n_sw == 0:
                    unaff.append(
                        _slot(
                            "buy_joker",
                            ShopDecision("buy_joker", "jokers", idx, f"buy {it.key}"),
                            f"buy_joker:{pos}:{it.key}",
                            False,
                            True,
                            False,
                            None,
                            item=it,
                            cost=int(it.cost),
                            is_shop_shelf=True,
                        )
                    )
        elif it.set in ("Tarot", "Planet", "Spectral"):
            cm = {
                "item": it,
                "cost": int(it.cost),
                "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(it.key, ""), 0),
                "is_shop_shelf": True,
            }
            emitted = False
            hdec = ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}")
            hkey = f"hold_cons:{pos}:{it.key}"
            can_hold_slot = (it.edition == "negative") or (len(state.consumables) < int(state.consumable_slots))
            if can_pay:
                if it.key not in _HAND_ONLY_KEYS:
                    fast_u = _fast_cons_enc_state(state, state, it.key, it.set, int(it.cost), from_shop=True) if for_encoding_only else None
                    if fast_u is not None:
                        if fast_u[0]:
                            core.append(
                                _slot(
                                    "buy_and_use_cons",
                                    ShopDecision("buy_and_use", "jokers", idx, f"use {it.key}"),
                                    f"buy_use_cons:{pos}:{it.key}",
                                    True,
                                    True,
                                    False,
                                    fast_u[1],
                                    **cm,
                                )
                            )
                            emitted = True
                    elif (nu := apply_buy_and_use_consumable(state, it)) is not None:
                        brs = expand_consumable_eval_branches_v4(
                            state, it.key, nu, max(0, len(nu.consumables) - len(state.consumables))
                        )
                        core.append(
                            _br_slot(
                                "buy_and_use_cons",
                                ShopDecision("buy_and_use", "jokers", idx, f"use {it.key}"),
                                f"buy_use_cons:{pos}:{it.key}",
                                brs,
                                **cm,
                            )
                        )
                        emitted = True
                    if _can_hold_targetless(state, it.key, it.set):
                        if for_encoding_only:
                            if can_hold_slot:
                                core.append(_slot("hold_cons", hdec, hkey, True, True, False, None, **cm))
                                emitted = True
                        elif (nh := apply_hold_consumable(state, it)) is not None:
                            core.append(_slot("hold_cons", hdec, hkey, True, True, False, nh, **cm))
                            emitted = True
                elif for_encoding_only:
                    if can_hold_slot:
                        ns_ho: Optional[GameState] = None
                        if (
                            it.key == "c_immolate"
                            and (not has_pk)
                            and bool(state.hand or state.full_deck)
                            and not (bool(state.hand) and state.state_name == "SELECTING_HAND" and len(state.hand) <= 5)
                        ):
                            ns_ho = _lite_enc_state(state, int(state.money) - int(it.cost) + 20, 0)
                        core.append(_slot("hold_cons", hdec, hkey, True, True, False, ns_ho, **cm))
                        emitted = True
                elif it.key in _COMBAT_HOLD_CONS or has_pk:
                    if (nh := apply_hold_consumable(state, it)) is not None:
                        core.append(_slot("hold_cons", hdec, hkey, True, True, False, nh, **cm))
                        emitted = True
                elif it.key == "c_immolate":
                    if (pbr := expand_immolate_branches(state, item=it, in_pack=False)):
                        core.append(_br_slot("hold_cons", hdec, hkey, pbr, **cm))
                        emitted = True
                    elif (nh := apply_hold_consumable(state, it)) is not None:
                        core.append(_slot("hold_cons", hdec, hkey, True, True, False, nh, **cm))
                        emitted = True
                elif it.key in ("c_sigil", "c_ouija"):
                    if (pbr := expand_sigil_ouija_uniform(state, it.key, item=it, in_pack=False)):
                        core.append(_br_slot("hold_cons", hdec, hkey, pbr, **cm))
                        emitted = True
                    elif (nh := apply_hold_consumable(state, it)) is not None:
                        core.append(_slot("hold_cons", hdec, hkey, True, True, False, nh, **cm))
                        emitted = True
                elif (pbr := expand_hand_preview_branches(state, it.key, it.set, item=it, in_pack=False)):
                    core.append(_br_slot("hold_cons", hdec, hkey, pbr, **cm))
                    emitted = True
                elif (nh := apply_hold_consumable(state, it)) is not None:
                    core.append(_slot("hold_cons", hdec, hkey, True, True, False, nh, **cm))
                    emitted = True

            # Family 1 (SHOP): Swap-buy-and-use for targetless consumables when unaffordable OR when full_slots blocks
            # slot-requiring spawners (c_judgement/c_wraith/c_soul/c_ankh) or multi-joker c_ankh/c_hex!
            need_slot_swap = (
                can_pay
                and (
                    (full_slots and it.key in _SLOT_NEED_CONS)
                    or (it.key in ("c_ankh", "c_hex") and len(state.jokers) >= 2)
                )
            )
            n_csw = 0
            if it.key not in _HAND_ONLY_KEYS and ((not can_pay) or need_slot_swap):
                tag_c = "swap" if need_slot_swap else "afford"
                for vi, bs in _get_all_bases():
                    if not is_legal_payment(bs, it.cost):
                        continue
                    vj = state.jokers[vi]
                    fast_sw = _fast_cons_enc_state(state, bs, it.key, it.set, int(it.cost), from_shop=True) if for_encoding_only else None
                    if fast_sw is not None:
                        if not fast_sw[0]:
                            continue
                        pri = (n_csw, *_victim_sort_key(state, vi)[:3], pos, vi)
                        swaps.append(
                            (
                                pri,
                                _slot(
                                    "swap_joker",
                                    _mk_swap_dec(vj, vi, it, tag_c, use=True),
                                    f"swap_use_cons:{vi}->{pos}:{it.key}",
                                    True,
                                    True,
                                    False,
                                    fast_sw[1],
                                    victim_idx=vi,
                                    sell_val=int(vj.sell_cost),
                                    post_sell_state=bs,
                                    **cm,
                                ),
                            )
                        )
                        n_csw += 1
                    elif (nu := apply_buy_and_use_consumable(bs, it)) is not None:
                        brs = expand_consumable_eval_branches_v4(
                            bs, it.key, nu, max(0, len(nu.consumables) - len(bs.consumables))
                        )
                        pri = (n_csw, *_victim_sort_key(state, vi)[:3], pos, vi)
                        swaps.append(
                            (
                                pri,
                                _br_slot(
                                    "swap_joker",
                                    _mk_swap_dec(vj, vi, it, tag_c, use=True),
                                    f"swap_use_cons:{vi}->{pos}:{it.key}",
                                    brs,
                                    victim_idx=vi,
                                    sell_val=int(vj.sell_cost),
                                    post_sell_state=bs,
                                    **cm,
                                ),
                            )
                        )
                        n_csw += 1

            if not emitted and n_csw == 0:
                is_ho = it.key in _HAND_ONLY_KEYS
                unaff.append(
                    _slot(
                        "hold_cons" if is_ho else "buy_and_use_cons",
                        ShopDecision("buy_joker" if is_ho else "buy_and_use", "jokers", idx, f"shelf {it.key}"),
                        f"{'hold_cons' if is_ho else 'buy_use_cons'}:{pos}:{it.key}",
                        False,
                        True,
                        False,
                        None,
                        **cm,
                    )
                )
        elif it.set in ("Default", "Enhanced") or it.card is not None:
            if for_encoding_only:
                c_legal = can_pay and (it.card is not None)
                nc: Optional[GameState] = None
            else:
                nc = apply_buy_playing_card(state, it) if can_pay else None
                c_legal = nc is not None
            sl = _slot(
                "buy_playing_card",
                ShopDecision("buy_joker", "jokers", idx, f"buy card {it.name}"),
                f"buy_card:{pos}:{it.key}",
                c_legal,
                True,
                False,
                nc,
                item=it,
                cost=int(it.cost),
                is_shop_shelf=True,
            )
            (core if sl.legal else unaff).append(sl)

    inv_core: List[ActionSlot] = []
    prot, n_c0 = dict(prot_cons), len(state.consumables)
    seen_use: set[Tuple[str, Optional[str]]] = set()
    seen_sell: set[Tuple[str, Optional[str]]] = set()
    for ci, c in enumerate(state.consumables):
        idx_c = _idx1(c, ci + 1)
        dedup_k = (c.key, c.edition)
        bm = {"cons": c, "cons_idx": ci, "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(c.key, ""), 0)}
        if (
            dedup_k not in seen_use
            and int(c.min_highlighted or 0) == 0
            and int(c.max_highlighted or 0) == 0
            and c.key not in _HAND_ONLY_KEYS
        ):
            fast_hc = _fast_cons_enc_state(state, state, c.key, c.set, 0, from_shop=False) if for_encoding_only else None
            if fast_hc is not None:
                if fast_hc[0]:
                    seen_use.add(dedup_k)
                    inv_core.append(
                        _slot(
                            "use_held_cons",
                            ShopDecision("use_consumable", "", idx_c, f"use {c.key}"),
                            f"use_cons:{ci}:{c.key}",
                            True,
                            True,
                            False,
                            fast_hc[1],
                            **bm,
                        )
                    )
            elif (nu := apply_use_held_consumable(state, ci)) is not None:
                seen_use.add(dedup_k)
                brs = expand_consumable_eval_branches_v4(state, c.key, nu, max(0, len(nu.consumables) - (n_c0 - 1)))
                inv_core.append(
                    _br_slot(
                        "use_held_cons",
                        ShopDecision("use_consumable", "", idx_c, f"use {c.key}"),
                        f"use_cons:{ci}:{c.key}",
                        brs,
                        **bm,
                    )
                )
        # Family 1b (SHOP): Boss-reroll unlock bypasses prot_cons so selling held consumables can reach $10!
        if (not has_cf) and (not need_rr_cash) and (c.key in _HAND_ONLY_KEYS) and prot.get(c.key, 0) > 0:
            prot[c.key] -= 1
        elif dedup_k not in seen_sell:
            if for_encoding_only:
                seen_sell.add(dedup_k)
                inv_core.append(
                    _slot(
                        "sell_held_cons",
                        ShopDecision("sell_consumable", "", idx_c, f"sell {c.key}"),
                        f"sell_cons:{ci}:{c.key}",
                        True,
                        True,
                        False,
                        None,
                        sell_val=_cons_sell_val(c),
                        **bm,
                    )
                )
            elif (ns := apply_sell_consumable(state, ci)) is not None:
                seen_sell.add(dedup_k)
                inv_core.append(
                    _slot(
                        "sell_held_cons",
                        ShopDecision("sell_consumable", "", idx_c, f"sell {c.key}"),
                        f"sell_cons:{ci}:{c.key}",
                        True,
                        True,
                        False,
                        ns,
                        sell_val=_cons_sell_val(c),
                        **bm,
                    )
                )

    if allow_sells:
        if for_encoding_only:
            sell_vis = sorted(
                [
                    vi
                    for vi, j in enumerate(state.jokers)
                    if (not j.eternal)
                    and j.can_sell
                    and (has_cf or need_rr_cash or j.key not in bought_keys or j.rental or j.key == "j_diet_cola")
                ],
                key=lambda vi: _victim_sort_key(state, vi),
            )
            bs_map = {vi: bs for vi, bs in all_bases_cache} if all_bases_cache is not None else {}
            for vi in sell_vis:
                vj = state.jokers[vi]
                bs_v = bs_map.get(vi)
                if bs_v is None and vj.key in ("j_to_the_moon", "j_invisible"):
                    bs_v = apply_sell_joker(state, vi)
                    if bs_v is None:
                        continue
                inv_core.append(_sell_joker_slot(state, vi, bs_v, "SHOP", for_encoding_only=True))
        else:
            sell_bases = [
                (vi, bs)
                for vi, bs in _get_all_bases()
                if has_cf or need_rr_cash or (j := state.jokers[vi]).key not in bought_keys or j.rental or j.key == "j_diet_cola"
            ]
            inv_core.extend(_sell_joker_slot(state, vi, bs, "SHOP") for vi, bs in sell_bases)

    swaps.sort(key=lambda x: x[0])
    # V4 Slot Budgeting: shelf_core + ALL visible unaffordable shelf items BEFORE inventory/Perkeo overflow & swaps!
    return (core + unaff + inv_core + [sl for _, sl in swaps])[:A_MAX_V4]


def _visible_shop_shelf_slots(state: GameState) -> List[ActionSlot]:
    """Emit remaining shop boosters/vouchers/items during PACK as `legal=False, visible=True, is_shop_shelf=True`."""
    shelf: List[ActionSlot] = []
    for pos, b in enumerate(state.shop_boosters, start=1):
        shelf.append(
            _slot(
                "buy_booster",
                None,
                f"shelf_booster:{pos}:{b.key}",
                False,
                True,
                False,
                None,
                booster=b,
                cost=int(b.cost),
                is_shop_shelf=True,
            )
        )
    for pos, v in enumerate(state.shop_vouchers, start=1):
        shelf.append(
            _slot(
                "buy_voucher",
                None,
                f"shelf_voucher:{pos}:{v.key}",
                False,
                True,
                False,
                None,
                item=v,
                cost=int(v.cost),
                is_shop_shelf=True,
            )
        )
    for pos, it in enumerate(state.shop_jokers, start=1):
        if it.set == "Joker":
            at_name = "buy_joker"
            extra_m: Dict[str, Any] = {}
        elif it.set in ("Tarot", "Planet", "Spectral"):
            at_name = "hold_cons" if it.key in _HAND_ONLY_KEYS else "buy_and_use_cons"
            extra_m = {"target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(it.key, ""), 0)}
        else:
            at_name = "buy_playing_card"
            extra_m = {}
        shelf.append(
            _slot(
                at_name,
                None,
                f"shelf_item:{pos}:{it.key or it.set}",
                False,
                True,
                False,
                None,
                item=it,
                cost=int(it.cost),
                is_shop_shelf=True,
                **extra_m,
            )
        )
    return shelf


def _enumerate_pack(
    state: GameState,
    allow_sells: bool,
    for_encoding_only: bool = False,
) -> List[ActionSlot]:
    out: List[ActionSlot] = [
        _slot(
            "pack_skip",
            ConsumableAction("pack_skip", reason="pack skip"),
            "pack_skip",
            True,
            True,
            False,
            None if for_encoding_only else apply_pack_skip(state),
        )
    ]
    full_slots = len(state.jokers) >= int(state.joker_slots)
    has_live_hand = bool(state.hand)
    has_shop_shelf = bool(state.shop_jokers or state.shop_vouchers or state.shop_boosters)
    has_cf = state.has_joker("j_campfire")
    need_rr_cash = _has_unused_boss_reroll_voucher(state) and not is_legal_payment(state, 10)
    n_editionless = sum(1 for j in state.jokers if j.edition is None)

    need_pack_sell = False
    pack_keys: set[str] = set()
    all_deck_vis = for_encoding_only and bool(state.full_deck) and all(_vis_card(c) for c in state.full_deck)
    all_hand_vis = for_encoding_only and has_live_hand and all(_vis_card(c) for c in state.hand)

    for pos, card in enumerate(state.pack_cards, start=1):
        cset = str(card.get("set") or "")
        ckey = str(card.get("key") or "")
        p_idx = int(card.get("index") or pos)
        pack_keys.add(ckey)

        is_j_full = cset == "Joker" and full_slots and card.get("edition") != "negative"
        if (
            is_j_full
            or (ckey in _PACK_JOKER_GENS and full_slots)
            or (ckey in ("c_ankh", "c_hex") and len(state.jokers) >= 2)
            or (ckey in _EDITION_TARGET_CONS and n_editionless >= 2)
        ):
            need_pack_sell = True

        pm = {
            "pack_card": card,
            "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(ckey, ""), 0),
            "is_pack_card": True,
        }
        legal, is_ch, ns, br_out, targets = False, False, None, None, None
        can_sel = card.get("can_select", True) is not False

        if can_sel and ckey == "c_immolate":
            if for_encoding_only:
                if bool(state.hand or state.full_deck) and not (
                    has_live_hand and state.state_name == "SELECTING_HAND" and len(state.hand) <= 5
                ):
                    legal = True
                    ns = _lite_enc_state(state, int(state.money) + 20, 0)
            else:
                pbr = expand_immolate_branches(state, in_pack=True)
                if pbr:
                    pbr = [(w, _refresh_pack_state(sb, pos - 1, had_live_hand=has_live_hand)) for w, sb in pbr]
                    legal, is_ch = True, len(pbr) > 1
                    ns, br_out = (None, pbr) if is_ch else (pbr[0][1], None)
        elif can_sel and ckey in ("c_sigil", "c_ouija"):
            if for_encoding_only:
                legal = bool(state.hand or state.full_deck)
            else:
                pbr = expand_sigil_ouija_uniform(state, ckey, in_pack=True)
                if pbr:
                    pbr = [(w, _refresh_pack_state(sb, pos - 1, had_live_hand=has_live_hand)) for w, sb in pbr]
                    legal, is_ch = True, len(pbr) > 1
                    ns, br_out = (None, pbr) if is_ch else (pbr[0][1], None)
        elif ckey in _TAROT_HIGHLIGHT and ckey != "c_aura" and not has_live_hand and can_sel:
            if (
                for_encoding_only
                and all_deck_vis
                and ckey not in ("c_hanged_man", "c_strength")
                and _can_use_consumable(
                    state,
                    ckey,
                    cset or "Tarot",
                    from_shop=True,
                    hand_len=min(len(state.full_deck), max(1, int(state.hand_size or 8))),
                )
            ):
                legal = True
            elif (pbr := expand_hand_preview_branches(state, ckey, cset or "Tarot", in_pack=True)):
                if for_encoding_only:
                    legal = True
                else:
                    pbr = [(w, _refresh_pack_state(sb, pos - 1, had_live_hand=False)) for w, sb in pbr]
                    legal, is_ch = True, len(pbr) > 1
                    ns, br_out = (None, pbr) if is_ch else (pbr[0][1], None)
        elif not is_j_full and not (ckey == "c_ankh" and full_slots) and can_sel:
            if for_encoding_only:
                if cset == "Joker":
                    if ckey in JOKER_VOCAB and ckey != "j_to_the_moon":
                        legal = True
                    else:
                        nxt, _ = apply_pack_card(state, card, None)
                        legal, ns = nxt is not None, nxt
                elif cset in ("Default", "Enhanced"):
                    legal = True
                elif cset == "Planet" or ckey in PLANETS or cset in ("Tarot", "Spectral"):
                    if ckey not in _HAND_ONLY_KEYS:
                        fast_p = _fast_cons_enc_state(state, state, ckey, cset, 0, from_shop=True)
                        if fast_p is not None:
                            legal, ns = fast_p
                        else:
                            nxt, tgts = apply_pack_card(state, card, None)
                            if nxt is not None:
                                brs = expand_consumable_eval_branches_v4(
                                    state, ckey, nxt, max(0, len(nxt.consumables) - len(state.consumables))
                                )
                                legal, targets, is_ch = True, tgts or None, len(brs) > 1
                                ns, br_out = (None, brs) if is_ch else (brs[0][1], None)
                    elif ckey in ("c_familiar", "c_grim", "c_incantation"):
                        eff_l = len(state.hand) if has_live_hand else min(len(state.full_deck), max(1, int(state.hand_size or 8)))
                        legal = eff_l >= 2
                    elif (
                        has_live_hand
                        and all_hand_vis
                        and ckey in _TAROT_HIGHLIGHT
                        and ckey not in ("c_hanged_man", "c_strength", "c_aura")
                        and len(state.hand) >= _TAROT_HIGHLIGHT[ckey][0]
                    ):
                        legal = True
                    else:
                        nxt, tgts = apply_pack_card(state, card, None)
                        legal, targets = nxt is not None, tgts or None
            else:
                nxt, tgts = apply_pack_card(state, card, None)
                if nxt is not None:
                    raw_brs = expand_consumable_eval_branches_v4(
                        state, ckey, nxt, max(0, len(nxt.consumables) - len(state.consumables))
                    )
                    brs = [(w, _refresh_pack_state(sb, pos - 1, had_live_hand=has_live_hand)) for w, sb in raw_brs]
                    legal, targets, is_ch = True, tgts or None, len(brs) > 1
                    ns, br_out = (None, brs) if is_ch else (brs[0][1], None)

        out.append(
            _slot(
                "pack_select",
                ConsumableAction("pack_select", p_idx, targets, f"pick {ckey or card.get('rank') or cset}"),
                f"pack_select:{pos}:{ckey or cset}",
                legal,
                True,
                is_ch,
                ns,
                br_out,
                **pm,
            )
        )

    # Family 2 (PACK): edition-targeting sell_joker before c_ectoplasm/c_wheel_of_fortune (+ Buffoon/Ankh/Hex/Campfire)
    if allow_sells and (need_pack_sell or has_cf):
        if for_encoding_only:
            for vi in sorted(
                (i for i, j in enumerate(state.jokers) if not j.eternal and j.can_sell),
                key=lambda i: _victim_sort_key(state, i),
            ):
                vj = state.jokers[vi]
                bs_v = apply_sell_joker(state, vi) if vj.key in ("j_to_the_moon", "j_invisible") else None
                if vj.key in ("j_to_the_moon", "j_invisible") and bs_v is None:
                    continue
                out.append(_sell_joker_slot(state, vi, bs_v, "PACK", for_encoding_only=True))
        else:
            out.extend(
                _sell_joker_slot(state, vi, bs, "PACK")
                for vi, bs in sorted(_sold_bases(state), key=lambda vb: _victim_sort_key(state, vb[0]))
            )

    # PACK Visible Shop Shelf emitted BEFORE Perkeo-overflow held consumables so shelf visibility is never truncated!
    if has_shop_shelf:
        out.extend(_visible_shop_shelf_slots(state))

    # Family 2b (PACK): use_held_cons & sell_held_cons whenever state.hand is drawn OR held cons can unblock/improve pack/shop!
    full_cons = len(state.consumables) >= int(state.consumable_slots)
    has_cons_gen = bool(pack_keys & _PACK_CONS_GENS)
    allow_pack_sell_cons = allow_sells and (has_live_hand or (full_cons and has_cons_gen) or has_shop_shelf or has_cf or need_rr_cash)
    if state.consumables:
        n_c0 = len(state.consumables)
        seen_use: set[Tuple[str, Optional[str]]] = set()
        seen_sell: set[Tuple[str, Optional[str]]] = set()
        for ci, c in enumerate(state.consumables):
            idx_c = _idx1(c, ci + 1)
            dedup_k = (c.key, c.edition)
            bm = {"cons": c, "cons_idx": ci, "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(c.key, ""), 0)}
            # Skip explicitly masked failed consumables (can_use=False, min_highlighted>=99);
            # gate targetless on min/max_highlighted==0 and hand-only on min_highlighted<=len(hand).
            min_hl = int(c.min_highlighted or 0)
            max_hl = int(c.max_highlighted or 0)
            is_masked_use = (c.can_use is False) and (min_hl >= 99)
            if dedup_k not in seen_use and not is_masked_use:
                can_try_use = False
                tgts_h: Optional[List[int]] = None
                if c.key not in _HAND_ONLY_KEYS:
                    can_try_use = (min_hl == 0 and max_hl == 0)
                elif has_live_hand and min_hl <= len(state.hand):
                    if c.key in _TAROT_HIGHLIGHT:
                        if (
                            for_encoding_only
                            and all_hand_vis
                            and c.key not in ("c_hanged_man", "c_strength", "c_aura")
                            and len(state.hand) >= _TAROT_HIGHLIGHT[c.key][0]
                        ):
                            can_try_use = True
                        else:
                            tgts_h = pick_best_consumable_targets(state, c.key, state.hand)
                            can_try_use = bool(tgts_h)
                    elif c.key in _HAND_SPECTRALS:
                        can_try_use = len(state.hand) >= 2
                if can_try_use:
                    if for_encoding_only:
                        if c.key not in _HAND_ONLY_KEYS:
                            fast_pu = _fast_cons_enc_state(state, state, c.key, c.set, 0, from_shop=False)
                            if fast_pu is not None:
                                if fast_pu[0]:
                                    seen_use.add(dedup_k)
                                    out.append(
                                        _slot(
                                            "use_held_cons",
                                            ConsumableAction("use_consumable", idx_c, None, f"pack use {c.key}"),
                                            f"use_cons:{ci}:{c.key}",
                                            True,
                                            True,
                                            False,
                                            fast_pu[1],
                                            **bm,
                                        )
                                    )
                            elif (nu := apply_use_held_consumable(state, ci, targets=None)) is not None:
                                seen_use.add(dedup_k)
                                ubrs = expand_consumable_eval_branches_v4(
                                    state, c.key, nu, max(0, len(nu.consumables) - (n_c0 - 1))
                                )
                                out.append(
                                    _br_slot(
                                        "use_held_cons",
                                        ConsumableAction("use_consumable", idx_c, None, f"pack use {c.key}"),
                                        f"use_cons:{ci}:{c.key}",
                                        ubrs,
                                        **bm,
                                    )
                                )
                        elif c.key == "c_immolate":
                            if not (state.state_name == "SELECTING_HAND" and len(state.hand) <= 5):
                                seen_use.add(dedup_k)
                                out.append(
                                    _slot(
                                        "use_held_cons",
                                        ConsumableAction("use_consumable", idx_c, None, f"pack use {c.key}"),
                                        f"use_cons:{ci}:{c.key}",
                                        True,
                                        True,
                                        False,
                                        _lite_enc_state(state, int(state.money) + 20, 0),
                                        **bm,
                                    )
                                )
                        elif c.key in _HAND_SPECTRALS or (
                            all_hand_vis and c.key not in ("c_hanged_man", "c_strength", "c_aura")
                        ):
                            seen_use.add(dedup_k)
                            out.append(
                                _slot(
                                    "use_held_cons",
                                    ConsumableAction("use_consumable", idx_c, tgts_h or None, f"pack use {c.key}"),
                                    f"use_cons:{ci}:{c.key}",
                                    True,
                                    True,
                                    False,
                                    None,
                                    **bm,
                                )
                            )
                        elif apply_use_held_consumable(state, ci, targets=tgts_h) is not None:
                            seen_use.add(dedup_k)
                            out.append(
                                _slot(
                                    "use_held_cons",
                                    ConsumableAction("use_consumable", idx_c, tgts_h or None, f"pack use {c.key}"),
                                    f"use_cons:{ci}:{c.key}",
                                    True,
                                    True,
                                    False,
                                    None,
                                    **bm,
                                )
                            )
                    elif (nu := apply_use_held_consumable(state, ci, targets=tgts_h)) is not None:
                        seen_use.add(dedup_k)
                        raw_u = expand_consumable_eval_branches_v4(state, c.key, nu, max(0, len(nu.consumables) - (n_c0 - 1)))
                        ubrs = [(w, _refresh_pack_state(sb, had_live_hand=has_live_hand)) for w, sb in raw_u]
                        out.append(
                            _br_slot(
                                "use_held_cons",
                                ConsumableAction("use_consumable", idx_c, tgts_h or None, f"pack use {c.key}"),
                                f"use_cons:{ci}:{c.key}",
                                ubrs,
                                **bm,
                            )
                        )
            if allow_pack_sell_cons and dedup_k not in seen_sell:
                if for_encoding_only:
                    seen_sell.add(dedup_k)
                    out.append(
                        _slot(
                            "sell_held_cons",
                            ConsumableAction("sell_consumable", idx_c, reason=f"pack sell {c.key}"),
                            f"sell_cons:{ci}:{c.key}",
                            True,
                            True,
                            False,
                            None,
                            sell_val=_cons_sell_val(c),
                            **bm,
                        )
                    )
                elif (ns := apply_sell_consumable(state, ci)) is not None:
                    seen_sell.add(dedup_k)
                    out.append(
                        _slot(
                            "sell_held_cons",
                            ConsumableAction("sell_consumable", idx_c, reason=f"pack sell {c.key}"),
                            f"sell_cons:{ci}:{c.key}",
                            True,
                            True,
                            False,
                            _refresh_pack_state(ns, had_live_hand=has_live_hand),
                            sell_val=_cons_sell_val(c),
                            **bm,
                        )
                    )

    return out[:A_MAX_V4]


def _enumerate_blind_select(
    state: GameState,
    allow_sells: bool,
    for_encoding_only: bool = False,
) -> List[ActionSlot]:
    slot, _, boss_key, _, _ = next_blind_info(state)
    out: List[ActionSlot] = [
        _slot("select_blind", BlindDecision("select_blind", f"select {slot}"), f"select_blind:{slot}", True, True, False, state, slot=slot)
    ]

    if slot in ("Small", "Big"):
        entry = (state.blind_choices or {}).get(slot) or {}
        tag_key = str(entry.get("tag_key") or entry.get("tag") or "")
        orb_h = (entry.get("orbital_hand") if isinstance(entry, dict) else None) or (state.targets or {}).get("orbital_hand")
        ns_sk = (
            None
            if (for_encoding_only and tag_key not in ("tag_economy", "tag_handy", "tag_garbage", "tag_skip"))
            else apply_skip_blind(state, slot, tag_key)
        )
        out.append(
            _slot(
                "skip_blind",
                BlindDecision("skip_blind", f"skip {tag_key}"),
                f"skip_blind:{slot}:{tag_key}",
                True,
                True,
                True,
                ns_sk,
                slot=slot,
                tag_key=tag_key,
                target_hand_idx=HAND_ID_MAP.get(str(orb_h or ""), 0) if tag_key == "tag_orbital" else 0,
            )
        )

    # Family 3 (BLIND_SELECT): Legal reroll_boss on Small, Big, AND Boss blinds whenever DC/Retcon allows!
    if _has_unused_boss_reroll_voucher(state):
        can_rr = _can_reroll_boss(state)
        if for_encoding_only:
            ns_rr, br_rr = None, None
        else:
            rr_st: List[GameState] = []
            if can_rr:
                for b in _alt_boss_pool(state, boss_key):
                    if (sr := apply_boss_reroll(state, b)) is not None:
                        # On Small/Big blinds, rerolling updates blind_choices["Boss"] only; never activate sr.blind!
                        if slot != "Boss":
                            sr.blind = state.blind
                        rr_st.append(sr)
            ns_rr, br_rr = (
                (None, [(1.0 / len(rr_st), s) for s in rr_st])
                if len(rr_st) > 1
                else (rr_st[0] if rr_st else None, None)
            )
        out.append(
            _slot(
                "reroll_boss",
                BlindDecision("reroll_boss", f"reroll {boss_key}"),
                f"reroll_boss:{boss_key}",
                can_rr,
                True,
                True,
                ns_rr,
                br_rr,
                slot=slot,
                boss_key=boss_key,
                cost=10,
            )
        )

    # Family 3b (BLIND_SELECT): Legal sell_joker (e.g. Diet Cola -> tag_double before skip, fodder before Madness/Dagger, Boss reroll cash)!
    if allow_sells:
        if for_encoding_only:
            for vi in sorted(
                (i for i, j in enumerate(state.jokers) if not j.eternal and j.can_sell),
                key=lambda i: _victim_sort_key(state, i),
            ):
                vj = state.jokers[vi]
                bs_v = apply_sell_joker(state, vi) if vj.key in ("j_to_the_moon", "j_invisible") else None
                if vj.key in ("j_to_the_moon", "j_invisible") and bs_v is None:
                    continue
                out.append(_sell_joker_slot(state, vi, bs_v, "BLIND_SELECT", for_encoding_only=True))
        else:
            out.extend(
                _sell_joker_slot(state, vi, bs, "BLIND_SELECT")
                for vi, bs in sorted(_sold_bases(state), key=lambda vb: _victim_sort_key(state, vb[0]))
            )

    # Family 3c (BLIND_SELECT): Legal targetless use_held_cons (Hermit/Temperance/Planets/Judgement/etc.) + sell_held_cons!
    if state.consumables:
        n_c0 = len(state.consumables)
        seen_use: set[Tuple[str, Optional[str]]] = set()
        seen_sell: set[Tuple[str, Optional[str]]] = set()
        for ci, c in enumerate(state.consumables):
            idx_c = _idx1(c, ci + 1)
            dedup_k = (c.key, c.edition)
            bm = {"cons": c, "cons_idx": ci, "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(c.key, ""), 0)}
            if (
                dedup_k not in seen_use
                and int(c.min_highlighted or 0) == 0
                and int(c.max_highlighted or 0) == 0
                and c.key not in _HAND_ONLY_KEYS
            ):
                fast_bu = _fast_cons_enc_state(state, state, c.key, c.set, 0, from_shop=False) if for_encoding_only else None
                if fast_bu is not None:
                    if fast_bu[0]:
                        seen_use.add(dedup_k)
                        out.append(
                            _slot(
                                "use_held_cons",
                                ConsumableAction("use_consumable", idx_c, None, f"blind use {c.key}"),
                                f"use_cons:{ci}:{c.key}",
                                True,
                                True,
                                False,
                                fast_bu[1],
                                **bm,
                            )
                        )
                elif (nu := apply_use_held_consumable(state, ci)) is not None:
                    seen_use.add(dedup_k)
                    brs = expand_consumable_eval_branches_v4(state, c.key, nu, max(0, len(nu.consumables) - (n_c0 - 1)))
                    out.append(
                        _br_slot(
                            "use_held_cons",
                            ConsumableAction("use_consumable", idx_c, None, f"blind use {c.key}"),
                            f"use_cons:{ci}:{c.key}",
                            brs,
                            **bm,
                        )
                    )
            if allow_sells and dedup_k not in seen_sell:
                if for_encoding_only:
                    seen_sell.add(dedup_k)
                    out.append(
                        _slot(
                            "sell_held_cons",
                            ConsumableAction("sell_consumable", idx_c, reason=f"blind sell {c.key}"),
                            f"sell_cons:{ci}:{c.key}",
                            True,
                            True,
                            False,
                            None,
                            sell_val=_cons_sell_val(c),
                            **bm,
                        )
                    )
                elif (ns := apply_sell_consumable(state, ci)) is not None:
                    seen_sell.add(dedup_k)
                    out.append(
                        _slot(
                            "sell_held_cons",
                            ConsumableAction("sell_consumable", idx_c, reason=f"blind sell {c.key}"),
                            f"sell_cons:{ci}:{c.key}",
                            True,
                            True,
                            False,
                            ns,
                            sell_val=_cons_sell_val(c),
                            **bm,
                        )
                    )

    return out[:A_MAX_V4]


def enumerate_macro_actions_v4(
    state: GameState,
    phase: Optional[str] = None,
    bought_keys: Optional[set[str]] = None,
    prot_cons: Optional[Dict[str, int]] = None,
    allow_sells: bool = True,
    for_encoding_only: bool = False,
) -> List[ActionSlot]:
    """Enumerate up to `A_MAX_V4 = 48` canonical macro actions for SHOP, PACK, or BLIND_SELECT."""
    ph = detect_phase(state, phase)
    if ph == "PACK":
        slots = _enumerate_pack(state, allow_sells, for_encoding_only=for_encoding_only)
    elif ph == "BLIND_SELECT":
        slots = _enumerate_blind_select(state, allow_sells, for_encoding_only=for_encoding_only)
    else:
        slots = _enumerate_shop(
            state, bought_keys or set(), prot_cons or {}, allow_sells, for_encoding_only=for_encoding_only
        )
    for i, sl in enumerate(slots):
        sl.slot_idx = i
    return slots


def _interest_dollars(state: GameState, money: int, *, rent_cnt_ovr: Optional[int] = None) -> int:
    if state.deck == "b_green" or (cap := effective_interest_cap(state)) <= 0:
        return 0
    rent_cnt = (
        int(rent_cnt_ovr)
        if rent_cnt_ovr is not None
        else sum(1 for j in state.jokers if not j.hidden and j.rental)
    )
    eff_m = int(money) - 3 * max(0, rent_cnt)
    if eff_m < 5:
        return 0
    ttm = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
    return min(cap // 5, eff_m // 5) * max(1 + ttm, int(state.interest_amount or 1))


def _infer_pack_kind_id(state: GameState, ph: str) -> int:
    if ph != "PACK":
        return 0
    if (k := BOOSTER_KIND_MAP.get(_booster_kind_name(str(state.pack_type or ""), str(state.state_name or "")), 0)):
        return k
    if state.pack_cards:
        return {"Tarot": 1, "Planet": 2, "Default": 3, "Enhanced": 3, "Joker": 4, "Spectral": 5}.get(
            str(state.pack_cards[0].get("set") or ""), 0
        )
    return 0


def _clamp(v: float, lo: float, hi: float) -> float:
    return 0.0 if not math.isfinite(v) else (lo if v < lo else (hi if v > hi else v))


def _extract_entity(
    meta: Dict[str, Any], at: int
) -> Tuple[int, int, int, int, int, int, int, int, int, int, float, float, float, float, float, float, float, float, Any]:
    j_id = ed_id = rar_id = stk_id = c_id = v_id = bk_id = enh_id = seal_id = suit_id = 0
    et_f = pe_f = rt_f = b_ch = b_ex = rk_f = face_f = ace_f = 0.0
    j_obj: Any = None
    if "item" in meta:
        it: ShopItem = meta["item"]
        if at == ACT_TYPE_MAP["buy_voucher"]:
            v_id = VOUCHER_ID_MAP.get(it.key, 0)
        elif it.set == "Joker":
            j_id = JOKER_VOCAB.get(it.key, 0)
            ed_id = ED_ID_MAP.get(it.edition or "", 0)
            rar_id = RAR_ID_MAP.get(int(JOKERS.get(it.key, {}).get("rarity") or it.rarity or 1), 1)
            stk_id = _stk_id(it.eternal, it.perishable, it.rental, False)
            et_f, pe_f, rt_f = float(it.eternal), float(it.perishable), float(it.rental)
            j_obj = item_to_joker_card(it)
        elif it.set in ("Tarot", "Planet", "Spectral"):
            c_id, ed_id = CONS_VOCAB.get(it.key, 0), ED_ID_MAP.get(it.edition or "", 0)
        elif it.card is not None:
            pc = it.card
            ed_id = ED_ID_MAP.get(pc.edition or it.edition or "", 0)
            enh_id = ENH_ID_MAP.get(pc.enhancement or "", 0)
            seal_id = SEAL_ID_MAP.get(pc.seal or "", 0)
            suit_id = SUIT_ID_MAP.get(pc.suit or "", 0)
            rid = 0 if pc.is_stone else max(0, min(14, int(pc.rank_id or 0)))
            rk_f, face_f, ace_f = rid / 14.0, float(11 <= rid <= 13), float(rid == 14)
    elif "booster" in meta:
        b: ShopItem = meta["booster"]
        kname, bdef = _booster_kind_name(b.key, b.name), BOOSTERS.get(b.key, {})
        bk_id = BOOSTER_KIND_MAP.get(kname, 0)
        b_ch = max(1, int(bdef.get("choose") or b.choose or 1)) / 2.0
        b_ex = max(1, int(bdef.get("extra") or b.extra or (2 if kname in ("Buffoon", "Spectral") else 3))) / 5.0
    elif "pack_card" in meta:
        pc_d: Dict[str, Any] = meta["pack_card"]
        cset, ckey = str(pc_d.get("set") or ""), str(pc_d.get("key") or "")
        ed_id = ED_ID_MAP.get(str(pc_d.get("edition") or ""), 0)
        if cset == "Joker":
            j_id = JOKER_VOCAB.get(ckey, 0)
            rar_id = RAR_ID_MAP.get(int(JOKERS.get(ckey, {}).get("rarity") or pc_d.get("rarity") or 1), 1)
            et, pe, rt, db = (
                bool(pc_d.get("eternal")),
                bool(pc_d.get("perishable")),
                bool(pc_d.get("rental")),
                bool(pc_d.get("debuff")),
            )
            stk_id, et_f, pe_f, rt_f = _stk_id(et, pe, rt, db), float(et), float(pe), float(rt)
            j_obj = item_to_joker_card(
                ShopItem(
                    0,
                    0,
                    ckey,
                    "Joker",
                    str(pc_d.get("name") or ""),
                    int(pc_d.get("cost") or 0),
                    pc_d.get("edition"),
                    rarity=rar_id,
                    eternal=et,
                    perishable=pe,
                    perish_tally=pc_d.get("perish_tally"),
                    rental=rt,
                    ability=dict(pc_d.get("ability") or {}) if isinstance(pc_d.get("ability"), dict) else {},
                )
            )
            if db:
                j_obj.debuff = True
        elif cset in ("Tarot", "Planet", "Spectral"):
            c_id = CONS_VOCAB.get(ckey, 0)
        elif cset in ("Default", "Enhanced"):
            enh = str(pc_d.get("enhancement") or "none")
            enh_id = ENH_ID_MAP.get(enh, 0)
            seal_id = SEAL_ID_MAP.get(str(pc_d.get("seal") or ""), 0)
            suit_id = SUIT_ID_MAP.get(str(pc_d.get("suit") or ""), 0)
            rid = 0 if enh == "m_stone" else max(0, min(14, int(pc_d.get("rank_id") or RANK_TO_ID.get(str(pc_d.get("rank") or ""), 0))))
            rk_f, face_f, ace_f = rid / 14.0, float(11 <= rid <= 13), float(rid == 14)
    elif "cons" in meta:
        c_id, ed_id = CONS_VOCAB.get(meta["cons"].key, 0), ED_ID_MAP.get(meta["cons"].edition or "", 0)
    elif "joker" in meta:
        jj = meta["joker"]
        j_id = JOKER_VOCAB.get(jj.key, 0)
        ed_id = ED_ID_MAP.get(jj.edition or "", 0)
        rar_id = RAR_ID_MAP.get(int(jj.rarity or 1), 1)
        stk_id = _stk_id(jj.eternal, jj.perishable, jj.rental, jj.debuff)
        et_f, pe_f, rt_f, j_obj = float(jj.eternal), float(jj.perishable), float(jj.rental), jj
    return j_id, ed_id, rar_id, stk_id, c_id, v_id, bk_id, enh_id, seal_id, suit_id, et_f, pe_f, rt_f, b_ch, b_ex, rk_f, face_f, ace_f, j_obj


def encode_decision_and_actions_v4(
    state: GameState,
    slots: Sequence[ActionSlot],
    phase: Optional[str] = None,
    shop_steps: int = 0,
    combat: Optional[Any] = None,
    delta_v_fast: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode `(dec_ctx[32], act_ints[48, 16], act_nums[48, 42])` with 100% finite bounded values."""
    ph = detect_phase(state, phase)
    dec_ctx = np.zeros(DEC_CTX_V4, dtype=np.float32)
    live_rc = 0 if int(state.free_rerolls) > 0 else max(0, int(state.reroll_cost))
    dec_ctx[0:6] = (
        float(ph == "SHOP"),
        float(ph == "PACK"),
        float(ph == "BLIND_SELECT"),
        _clamp(live_rc / 15.0, 0.0, 10.0),
        _clamp(max(0, int(state.free_rerolls)) / 3.0, 0.0, 10.0),
        _clamp(max(0, int(state.pack_choices_left)) / 2.0, 0.0, 5.0),
    )
    if (pk_id := _infer_pack_kind_id(state, ph)) > 0:
        dec_ctx[5 + pk_id] = 1.0
    dec_ctx[11] = _clamp(max(0, int(shop_steps)) / 10.0, 0.0, 10.0)
    ante = int(state.ante)
    if combat is not None:
        dec_ctx[12:16] = (
            1.0,
            _clamp(float(getattr(combat, "p_next", 0.0)), 0.0, 1.0),
            _clamp(float(getattr(combat, "p_boss", 0.0)), 0.0, 1.0),
            float(bool(getattr(combat, "has_boss_counter", False))),
        )
        sf2 = _clamp_log_ratio(getattr(combat, "q25_next", 0.0), getattr(combat, "next_target", 1.0))
        sf3 = _clamp_log_ratio(getattr(combat, "mean_next", 0.0), getattr(combat, "next_target", 1.0))
        sf4 = _clamp_log_ratio(getattr(combat, "q25_boss", 0.0), getattr(combat, "boss_target", 1.0))
        sf5 = _clamp_log_ratio(getattr(combat, "mean_boss", 0.0), getattr(combat, "boss_target", 1.0))
        sf6 = _clamp_log_ratio(getattr(combat, "ante8_2x_ratio", 0.0), 1.0)
        sf7 = _clamp_log_ratio(getattr(combat, "ante8_6x_ratio", 0.0), 1.0)
        hs_raw = float(getattr(combat, "hands_saved", 0.0))
        sf8 = max(0.0, min(10.0, hs_raw if math.isfinite(hs_raw) else 0.0)) * 0.2
        ante_frac = _clamp(float(ante) / 8.0, 0.0, 1.0)
        a8_gap = _clamp(max(0.0, 1.0 - sf6) * ante_frac, 0.0, 4.0)
        dec_ctx[24:32] = (sf2, sf3, sf4, sf5, sf6, sf7, sf8, a8_gap)
    # V4 extended decision context dims [16..23]
    dec_ctx[16] = float(bool(state.hand))
    dec_ctx[17] = float(bool(state.shop_jokers or state.shop_vouchers or state.shop_boosters))
    dec_ctx[18] = _clamp(len(state.shop_jokers) / 6.0, 0.0, 2.0)
    dec_ctx[19] = float(len(state.jokers) >= int(state.joker_slots))
    dec_ctx[20] = float(len(state.consumables) >= int(state.consumable_slots))
    dec_ctx[21] = float(_can_reroll_boss(state))
    dec_ctx[22] = float(_has_unused_boss_reroll_voucher(state))
    dec_ctx[23] = _clamp((int(state.money) - int(state.bankrupt_at)) / 30.0, -2.0, 10.0)

    act_ints = np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32)
    act_nums = np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32)
    m0 = int(state.money)
    rent0 = sum(1 for j in state.jokers if not j.hidden and j.rental)
    int0 = _interest_dollars(state, m0, rent_cnt_ovr=rent0)
    free0 = int(state.joker_slots) - len(state.jokers)
    rem_blinds = _rem_blinds_for_state(state)
    skip_mult_d = min(3.0, float(1 + state.tags.count("tag_double")))
    per_act0 = 0
    for j_p in state.jokers:
        if j_p.perishable and not j_p.debuff:
            pl_p = 0 if (j_p.perish_tally is not None and int(j_p.perish_tally) <= 0) else (5 if j_p.perish_tally is None else min(5, int(j_p.perish_tally)))
            if pl_p > 0 and not (1 <= ante <= 8 and pl_p >= rem_blinds):
                per_act0 += 1
    skip_perish_save = 0.25 * min(1.0, float(per_act0) * 0.2)

    prim_hand: Optional[str] = None
    at_buy_joker = ACT_TYPE_MAP["buy_joker"]
    at_swap = ACT_TYPE_MAP["swap_joker"]
    at_sell_joker = ACT_TYPE_MAP["sell_joker"]
    at_pack_sel = ACT_TYPE_MAP["pack_select"]
    at_skip_blind = ACT_TYPE_MAP["skip_blind"]
    vic_cache: Dict[int, Tuple[float, float, float, float, float, float, float, float]] = {}

    for i, sl in enumerate(slots[:A_MAX_V4]):
        meta = sl.meta
        at = max(0, min(N_ACT_TYPES - 1, int(sl.act_type)))
        flags = (
            int(bool(sl.legal))
            | (2 * int(bool(sl.visible)))
            | (4 * int(bool(meta.get("is_shop_shelf"))))
            | (8 * int(bool(meta.get("is_pack_card"))))
        )
        cost = max(0, int(meta.get("cost", 0) or 0))
        sell_val = max(0, int(meta.get("sell_val", 0) or 0))
        s_ref = sl.next_state
        m_after = (
            int(s_ref.money)
            if s_ref is not None
            else (int(round(sum(w * int(s.money) for w, s in sl.branches))) if sl.branches else (m0 + sell_val - cost))
        )
        (
            j_id, ed_id, rar_id, stk_id, c_id, v_id, bk_id, enh_id, seal_id, suit_id,
            et_f, pe_f, rt_f, b_ch, b_ex, rk_f, face_f, ace_f, j_obj,
        ) = _extract_entity(meta, at)

        tag_key_s = str(meta.get("tag_key") or "") if "tag_key" in meta else ""
        t_id = TAG_ID_MAP.get(tag_key_s, 0) if tag_key_s else 0
        vj_raw = int(meta["victim_idx"]) if "victim_idx" in meta else -1
        vj_idx = (vj_raw + 1) if (0 <= vj_raw < MAX_JOKERS) else 0
        vj_obj = state.jokers[vj_raw] if (0 <= vj_raw < len(state.jokers)) else None
        vic_rt_i = int((not vj_obj.hidden) and vj_obj.rental) if vj_obj is not None else 0
        hc_idx = int(meta["cons_idx"]) + 1 if ("cons_idx" in meta and 0 <= int(meta["cons_idx"]) < MAX_CONSUMABLES) else 0
        th_idx = max(0, min(N_HAND_IDS - 1, int(meta.get("target_hand_idx", 0) or 0)))

        c_key = ""
        if c_id > 0:
            if "item" in meta:
                c_key = str(meta["item"].key or "")
            elif "cons" in meta:
                c_key = str(meta["cons"].key or "")
            elif "pack_card" in meta:
                c_key = str(meta["pack_card"].get("key") or "")

        # Post-action rental count for exact interest calculation (100% bit-exact for_encoding_only=True/False).
        if at == at_buy_joker or (at == at_pack_sel and j_id > 0):
            rent1 = rent0 + int(rt_f > 0.5)
        elif at == at_sell_joker:
            rent1 = max(0, rent0 - vic_rt_i)
        elif at == at_swap:
            if j_id > 0:
                rent1 = max(0, rent0 + int(rt_f > 0.5) - vic_rt_i)
            elif c_key in ("c_ankh", "c_hex"):
                if s_ref is not None:
                    rent1 = sum(1 for j in s_ref.jokers if not j.hidden and j.rental)
                elif sl.branches:
                    rent1 = int(
                        round(sum(w * sum(1 for j in sb.jokers if not j.hidden and j.rental) for w, sb in sl.branches))
                    )
                else:
                    rent1 = max(0, rent0 - vic_rt_i)
            else:
                rent1 = max(0, rent0 - vic_rt_i)
        elif s_ref is not None:
            rent1 = sum(1 for j in s_ref.jokers if not j.hidden and j.rental)
        elif sl.branches:
            rent1 = int(
                round(sum(w * sum(1 for j in sb.jokers if not j.hidden and j.rental) for w, sb in sl.branches))
            )
        else:
            rent1 = rent0
        int1 = _interest_dollars(s_ref if s_ref is not None else state, m_after, rent_cnt_ovr=rent1)

        jc_log = jm_log = jxm_log = j_econ_f = j_retrig_f = 0.0
        if j_obj is not None:
            if prim_hand is None:
                prim_hand = infer_primary_hand(state)[0]
            excl = vj_raw if (at == at_swap and vj_raw >= 0) else None
            if at in (at_buy_joker, at_swap) and m_after != m0:
                syn_state = copy.copy(state)
                syn_state.money = m_after
            else:
                syn_state = state
            jc, jm, jxm, j_econ, j_retrig = copier_live_synergy(j_obj, syn_state, prim_hand, exclude_idx=excl)
            jc_log = _clamp(math.log1p(max(0.0, jc)) / 6.0, 0.0, 5.0)
            jm_log = _clamp(math.log1p(max(0.0, jm)) * 0.2, 0.0, 5.0)
            jxm_log = _clamp(math.log(max(1.0, jxm)) / 3.0, 0.0, 5.0)
            j_econ_f = _clamp(j_econ / 10.0, 0.0, 3.0)
            j_retrig_f = _clamp(j_retrig * 0.5, 0.0, 2.0)

        # V4.1 per-action Gold Stake, victim-delta, scaling-velocity & skip-tag features [28:42]
        act_debuff = 0.0
        act_perish_ratio = 0.0
        act_eff_perish = 0.0
        in_sr = 0.0
        if j_obj is not None:
            jd_a = bool(j_obj.debuff) or bool((stk_id & 8) != 0)
            act_debuff = float(jd_a)
            if j_obj.perishable:
                pl_a = 0 if (jd_a or (j_obj.perish_tally is not None and int(j_obj.perish_tally) <= 0)) else (
                    5 if j_obj.perish_tally is None else min(5, int(j_obj.perish_tally))
                )
                eff_a = bool(not (1 <= ante <= 8 and (not jd_a) and pl_a >= rem_blinds))
                act_perish_ratio = 0.0 if jd_a else ((float(pl_a) * 0.2) if eff_a else 1.0)
                act_eff_perish = float((not jd_a) and ((ante > 8) or (rem_blinds > pl_a)))
            else:
                act_perish_ratio = 0.0 if jd_a else 1.0
                act_eff_perish = 0.0
            in_sr = 0.0 if (j_obj.hidden or jd_a) else float(_JOKER_SCALING_RATE.get(j_obj.key, 0.0))

        vic_debuff = vic_rental = vic_perish_ratio = 0.0
        vic_jc_log = vic_jm_log = vic_jxm_log = vic_econ_f = vic_sr = 0.0
        if at == at_swap and vj_obj is not None:
            v_info = vic_cache.get(vj_raw)
            if v_info is None:
                if prim_hand is None:
                    prim_hand = infer_primary_hand(state)[0]
                v_deb = bool(vj_obj.debuff)
                v_rt_f = float(vj_obj.rental)
                if v_deb:
                    v_pr = 0.0
                elif vj_obj.perishable:
                    v_pl = 0 if (vj_obj.perish_tally is not None and int(vj_obj.perish_tally) <= 0) else (
                        5 if vj_obj.perish_tally is None else min(5, int(vj_obj.perish_tally))
                    )
                    v_eff = bool(not (1 <= ante <= 8 and v_pl >= rem_blinds))
                    v_pr = (float(v_pl) * 0.2) if v_eff else 1.0
                else:
                    v_pr = 1.0
                v_jc, v_jm, v_jxm, v_ec, _ = copier_live_synergy(vj_obj, state, prim_hand)
                v_sr_val = 0.0 if (vj_obj.hidden or v_deb) else float(_JOKER_SCALING_RATE.get(vj_obj.key, 0.0))
                v_info = (
                    float(v_deb),
                    v_rt_f,
                    v_pr,
                    _clamp(math.log1p(max(0.0, v_jc)) / 6.0, 0.0, 5.0),
                    _clamp(math.log1p(max(0.0, v_jm)) * 0.2, 0.0, 5.0),
                    _clamp(math.log(max(1.0, v_jxm)) / 3.0, 0.0, 5.0),
                    _clamp(v_ec / 10.0, 0.0, 3.0),
                    v_sr_val,
                )
                vic_cache[vj_raw] = v_info
            (
                vic_debuff,
                vic_rental,
                vic_perish_ratio,
                vic_jc_log,
                vic_jm_log,
                vic_jxm_log,
                vic_econ_f,
                vic_sr,
            ) = v_info

        if at == at_buy_joker or (at == at_pack_sel and j_obj is not None):
            net_rental_delta = rt_f
            net_chips_delta = jc_log
            net_mult_delta = jm_log
            net_xmult_delta = jxm_log
            net_econ_delta = j_econ_f
            act_scale_r = _clamp(in_sr, -2.0, 2.0)
        elif at == at_sell_joker:
            net_rental_delta = -rt_f
            net_chips_delta = -jc_log
            net_mult_delta = -jm_log
            net_xmult_delta = -jxm_log
            net_econ_delta = -j_econ_f
            act_scale_r = _clamp(-in_sr, -2.0, 2.0)
        elif at == at_swap:
            net_rental_delta = rt_f - vic_rental
            net_chips_delta = jc_log - vic_jc_log
            net_mult_delta = jm_log - vic_jm_log
            net_xmult_delta = jxm_log - vic_jxm_log
            net_econ_delta = j_econ_f - vic_econ_f
            act_scale_r = _clamp(in_sr - vic_sr, -2.0, 2.0)
        else:
            net_rental_delta = 0.0
            net_chips_delta = 0.0
            net_mult_delta = 0.0
            net_xmult_delta = 0.0
            net_econ_delta = 0.0
            act_scale_r = 0.0

        is_swap_cons = float(at == at_swap and c_id > 0)
        skip_tag_delayed_val = (
            _clamp(_SKIP_TAG_BASE_VAL.get(tag_key_s, 0.0) * skip_mult_d + skip_perish_save, 0.0, 4.0)
            if at == at_skip_blind
            else 0.0
        )

        if s_ref is not None:
            free1 = int(s_ref.joker_slots) - len(s_ref.jokers)
            fills_last, frees_slot = float(free0 > 0 and free1 <= 0), float(free1 > free0)
        elif sl.branches:
            fills_last = _clamp(
                sum(w for w, sb in sl.branches if free0 > 0 and (int(sb.joker_slots) - len(sb.jokers)) <= 0), 0.0, 1.0
            )
            frees_slot = _clamp(
                sum(w for w, sb in sl.branches if (int(sb.joker_slots) - len(sb.jokers)) > free0), 0.0, 1.0
            )
        else:
            fills_last = float(
                free0 == 1
                and j_id > 0
                and ed_id != ED_ID_MAP["negative"]
                and at in (ACT_TYPE_MAP["buy_joker"], ACT_TYPE_MAP["pack_select"])
            )
            frees_slot = float(
                (at == ACT_TYPE_MAP["sell_joker"] and ed_id != ED_ID_MAP["negative"])
                or (at == ACT_TYPE_MAP["buy_voucher"] and v_id == VOUCHER_ID_MAP.get("v_antimatter", -1))
            )

        # Post-sell affordability fix on swap_joker!
        pre_aff = is_legal_payment(state, cost)
        if at == at_swap:
            post_st = meta.get("post_sell_state")
            if post_st is not None:
                eff_aff = is_legal_payment(post_st, cost)
            else:
                eff_aff = (cost <= 0) or ((m0 + sell_val - cost) >= int(state.bankrupt_at))
            is_afford_swap = float((not pre_aff) and eff_aff)
        else:
            eff_aff = pre_aff
            is_afford_swap = 0.0

        net_cash_delta = _clamp((sell_val - cost) / 15.0, -20.0, 20.0)

        dv_val, has_dv = 0.0, 0.0
        if (
            delta_v_fast is not None
            and i < len(delta_v_fast)
            and delta_v_fast[i] is not None
            and math.isfinite(float(delta_v_fast[i]))
        ):
            dv_val, has_dv = _clamp(float(delta_v_fast[i]), -5.0, 5.0), 1.0

        act_ints[i] = (
            at,
            max(0, min(JOKER_VOCAB_SIZE - 1, j_id)),
            max(0, min(N_EDITIONS - 1, ed_id)),
            max(0, min(N_RARITIES - 1, rar_id)),
            max(0, min(N_STICKERS - 1, stk_id)),
            max(0, min(CONS_VOCAB_SIZE - 1, c_id)),
            max(0, min(N_VOUCHERS - 1, v_id)),
            max(0, min(N_BOOSTER_KINDS - 1, bk_id)),
            max(0, min(N_TAGS - 1, t_id)),
            max(0, min(N_ENH - 1, enh_id)),
            max(0, min(N_SEALS - 1, seal_id)),
            max(0, min(N_SUITS - 1, suit_id)),
            vj_idx,
            hc_idx,
            th_idx,
            flags,
        )
        act_nums[i] = (
            _clamp(cost / 15.0, 0.0, 20.0),
            _clamp((m_after - m0) / 15.0, -20.0, 20.0),
            _clamp(math.copysign(math.log1p(abs(m_after)), m_after) * 0.2, -5.0, 5.0),
            _clamp((int1 - int0) / 5.0, -10.0, 10.0),
            float(int1 != int0),
            float(m_after < 0),
            fills_last,
            frees_slot,
            float(eff_aff),
            float(cost <= 0),
            _clamp(sell_val / 15.0, 0.0, 20.0),
            et_f,
            pe_f,
            rt_f,
            jc_log,
            jm_log,
            jxm_log,
            _clamp(b_ch, 0.0, 5.0),
            _clamp(b_ex, 0.0, 5.0),
            rk_f,
            face_f,
            ace_f,
            dv_val,
            has_dv,
            is_afford_swap,
            net_cash_delta,
            j_econ_f,
            j_retrig_f,
            act_debuff,
            act_perish_ratio,
            act_eff_perish,
            vic_debuff,
            vic_rental,
            vic_perish_ratio,
            net_rental_delta,
            net_chips_delta,
            net_mult_delta,
            net_xmult_delta,
            net_econ_delta,
            is_swap_cons,
            act_scale_r,
            skip_tag_delayed_val,
        )
    return dec_ctx, act_ints, act_nums
