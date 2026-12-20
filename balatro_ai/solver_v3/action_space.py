"""Canonical V3 macro action space, feature encoder, and two-level transposition keys."""
from __future__ import annotations

import copy, math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from balatro_ai.engine.cards import HAND_ORDER, RANK_TO_ID, SUITS, GameState, ShopItem
from balatro_ai.sim.catalog import BOOSTERS, JOKERS, TAGS, VOUCHER_KEYS
from balatro_ai.solver_v2.fast_sim import next_blind_info
from balatro_ai.solver_v2.features import CONS_VOCAB, CONS_VOCAB_SIZE, JOKER_VOCAB, JOKER_VOCAB_SIZE, MAX_CONSUMABLES, MAX_JOKERS
from balatro_ai.solver_v2.semantics import PLANET_HAND_MAP, effective_interest_cap, infer_primary_hand, joker_live_scalars
from balatro_ai.solver_v2.transitions import (
    _FOOL_STRONG_LAST, _HAND_ONLY_KEYS, _TAROT_HIGHLIGHT, BlindDecision, ConsumableAction, ShopDecision,
    _alt_boss_pool, _can_hold_targetless, _can_reroll_boss, _can_use_consumable, _card_key, _idx1, _item_key,
    _remove_shop_item, _sold_bases, _state_sig, _step_rr, apply_boss_reroll, apply_buy_and_use_consumable,
    apply_buy_joker, apply_buy_playing_card, apply_buy_voucher, apply_hold_consumable, apply_pack_card,
    apply_pack_skip, apply_perkeo_shop_exit, apply_sell_consumable, apply_skip_blind,
    apply_use_held_consumable, expand_consumable_eval_branches, expand_hand_preview_branches,
    expand_sell_joker_branches, is_legal_payment, item_to_joker_card, pick_best_consumable_targets,
)

# Pinned V3 constants & vocab maps (must match policy_value_net.py 100%)
A_MAX, DEC_CTX_DIM, ACT_INTS, ACT_NUMS = 32, 16, 16, 24
N_ACT_TYPES, N_VOUCHERS, N_BOOSTER_KINDS, N_TAGS = 18, 33, 6, 25
N_EDITIONS, N_RARITIES, N_STICKERS, N_ENH, N_SEALS, N_SUITS, N_HAND_IDS = 5, 5, 16, 9, 5, 5, 13

ACT_TYPE_MAP: Dict[str, int] = {
    "PAD": 0, "next_round": 1, "reroll": 2, "buy_joker": 3, "swap_joker": 4, "buy_voucher": 5,
    "buy_booster": 6, "buy_and_use_cons": 7, "hold_cons": 8, "buy_playing_card": 9,
    "use_held_cons": 10, "sell_held_cons": 11, "sell_joker": 12, "pack_select": 13,
    "pack_skip": 14, "select_blind": 15, "skip_blind": 16, "reroll_boss": 17,
}
VOUCHER_ID_MAP: Dict[str, int] = {k: i + 1 for i, k in enumerate(sorted(VOUCHER_KEYS))}
BOOSTER_KIND_MAP: Dict[str, int] = {"Arcana": 1, "Celestial": 2, "Standard": 3, "Buffoon": 4, "Spectral": 5}
TAG_ID_MAP: Dict[str, int] = {k: i + 1 for i, k in enumerate(sorted(TAGS))}
ENH_ID_MAP: Dict[str, int] = {"m_bonus": 1, "m_mult": 2, "m_wild": 3, "m_glass": 4, "m_steel": 5, "m_stone": 6, "m_gold": 7, "m_lucky": 8}
SEAL_ID_MAP: Dict[str, int] = {"Blue": 1, "Red": 2, "Purple": 3, "Gold": 4}
SUIT_ID_MAP: Dict[str, int] = {s: i + 1 for i, s in enumerate(SUITS)}
ED_ID_MAP: Dict[str, int] = {"foil": 1, "holo": 2, "polychrome": 3, "negative": 4}
RAR_ID_MAP: Dict[int, int] = {1: 1, 2: 2, 3: 3, 4: 4}
STK_ID_MAP: Dict[str, int] = {"none": 0, "eternal": 1, "perishable": 2, "rental": 4, "debuff": 8}
HAND_ID_MAP: Dict[str, int] = {h: i + 1 for i, h in enumerate(HAND_ORDER)}

_EXIT_ACT_TYPES = frozenset({ACT_TYPE_MAP["next_round"], ACT_TYPE_MAP["pack_skip"], ACT_TYPE_MAP["select_blind"]})
_COMBAT_HOLD_CONS = frozenset({"c_justice", "c_chariot", "c_immolate"})
_PACK_CONS_GENS = frozenset({"c_fool", "c_emperor", "c_high_priestess"})
_PACK_JOKER_GENS = frozenset({"c_soul", "c_wraith", "c_judgement", "c_ankh"})


@dataclass
class ActionSlot:
    slot_idx: int; act_type: int; decision: Any; legal: bool; visible: bool; is_chance: bool; key: str
    next_state: Optional[GameState] = None
    branches: Optional[List[Tuple[float, GameState]]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

def detect_phase(state: GameState, phase: Optional[str] = None) -> str:
    if phase is not None: return phase
    sn = str(state.state_name or "").upper()
    return "PACK" if ("PACK" in sn or "BOOSTER" in sn) else ("BLIND_SELECT" if "BLIND" in sn else "SHOP")

def find_exit_slot_idx(slots: Sequence[ActionSlot]) -> int:
    return next((i for i, sl in enumerate(slots) if sl.act_type in _EXIT_ACT_TYPES), 0 if slots else -1)

def shop_shelf_sig(state: GameState) -> Tuple[Any, ...]:
    if not (state.shop_jokers or state.shop_vouchers or state.shop_boosters): return ((), (), ())
    return (tuple(_item_key(it) for it in state.shop_jokers), tuple((v.key, int(v.cost)) for v in state.shop_vouchers),
            tuple((b.key, int(b.cost), int(b.choose or 1), int(b.extra or 0)) for b in state.shop_boosters))

def pack_cards_sig(state: GameState) -> Tuple[Any, ...]:
    if not state.pack_cards and not state.pack_choices_left and not state.pack_type: return ("", 0, ())
    return (str(state.pack_type or ""), int(state.pack_choices_left or 0), tuple((*_card_key(c), bool(c.get("can_select", True))) for c in state.pack_cards))

def tree_state_sig(state: GameState, dc: Optional[Dict[Any, Any]] = None) -> Tuple[Any, ...]:
    return (str(state.state_name or ""), _state_sig(state, dc), shop_shelf_sig(state), pack_cards_sig(state))

def _slot(at_name: str, decision: Any, key: str, legal: bool = True, visible: bool = True, is_chance: bool = False,
          next_state: Optional[GameState] = None, branches: Optional[List[Tuple[float, GameState]]] = None, **meta: Any) -> ActionSlot:
    m: Dict[str, Any] = {"cost": 0, "is_shop_shelf": False, "is_pack_card": False}; m.update(meta)
    return ActionSlot(0, ACT_TYPE_MAP[at_name], decision, legal, visible, is_chance, key, next_state, branches, m)

def _br_slot(at_name: str, decision: Any, key: str, brs: Sequence[Tuple[float, GameState]], **meta: Any) -> ActionSlot:
    is_ch = len(brs) > 1
    return _slot(at_name, decision, key, True, True, is_ch, None if is_ch else (brs[0][1] if brs else None), list(brs) if is_ch else None, **meta)

_BOOSTER_TOKS = (("arcana", "Arcana"), ("tarot", "Arcana"), ("celestial", "Celestial"), ("planet", "Celestial"), ("standard", "Standard"), ("buffoon", "Buffoon"), ("spectral", "Spectral"))

def _booster_kind_name(key: str, name: str = "") -> str:
    if (kind := str(BOOSTERS.get(key, {}).get("kind") or "")) in BOOSTER_KIND_MAP: return kind
    low = f"{key} {name}".lower()
    return next((k for tok, k in _BOOSTER_TOKS if tok in low), "")

def _stk_id(eternal: bool, perishable: bool, rental: bool, debuff: bool) -> int:
    return int(bool(eternal)) | (2 * int(bool(perishable))) | (4 * int(bool(rental))) | (8 * int(bool(debuff)))

def _mk_swap_dec(vj: Any, vi: int, it: ShopItem, tag: str, use: bool = False) -> ShopDecision:
    dec = ShopDecision("sell_joker", "", _idx1(vj, vi + 1), f"{tag} {vj.key}->{it.key}", int(it.sort_id or 0), str(it.key))
    if use: setattr(dec, "buy_after_sell_use", True)
    return dec

def _victim_sort_key(state: GameState, vi: int) -> Tuple[int, int, int, int]:
    j = state.jokers[vi]
    return (0 if (j.debuff or j.rental or j.key == "j_diet_cola") else 1, int(j.rarity or 1), int(j.sell_cost), vi)

def _cons_sell_val(c: Any) -> int:
    sc = int(getattr(c, "sell_cost", 0) or 0)
    return sc if sc > 0 else max(1, int(getattr(c, "cost", 0) or 0) // 2)

def _refresh_pack_state(s: GameState, drop_idx: int = -1) -> GameState:
    ns = copy.copy(s)
    rem = [c for i, c in enumerate(s.pack_cards) if i != drop_idx] if drop_idx >= 0 else list(s.pack_cards)
    if int(ns.pack_choices_left) <= 0 or not rem:
        ns.pack_cards, ns.pack_choices_left, ns.pack_type = [], 0, ""; return ns
    has_js = len(ns.jokers) < int(ns.joker_slots)
    hl_ovr = min(len(ns.full_deck), max(1, int(ns.hand_size or 8))) if (not ns.hand and ns.full_deck) else None
    out_c = []
    for ni, pc in enumerate(rem, start=1):
        cp = dict(pc); cp["index"] = ni; cset = str(cp.get("set") or "")
        if cset == "Joker": cp["can_select"], cp["can_use"] = (cp.get("edition") == "negative") or has_js, False
        elif cset in ("Tarot", "Planet", "Spectral"): cs = _can_use_consumable(ns, str(cp.get("key") or ""), cset, from_shop=True, hand_len=hl_ovr); cp["can_select"], cp["can_use"] = cs, cs
        else: cp["can_select"] = True
        out_c.append(cp)
    ns.pack_cards = out_c; return ns

def _sell_joker_slot(state: GameState, vi: int, bs: GameState, in_pack: bool) -> ActionSlot:
    j = state.jokers[vi]
    dec = ConsumableAction("sell_joker", _idx1(j, vi + 1), reason=f"pack sell {j.key}") if in_pack else ShopDecision("sell_joker", "", _idx1(j, vi + 1), f"sell {j.key}")
    brs = expand_sell_joker_branches(state, vi, bs)
    if in_pack: brs = [(w, _refresh_pack_state(sb)) for w, sb in brs]
    return _br_slot("sell_joker", dec, f"sell_joker:{vi}:{j.key}", brs, joker=j, victim_idx=vi, sell_val=int(j.sell_cost))

def _enumerate_shop(state: GameState, bought_keys: set[str], prot_cons: Dict[str, int], allow_sells: bool) -> List[ActionSlot]:
    core, swaps, unaff = [], [], []
    has_pk = any(not j.debuff and not j.hidden and j.key == "j_perkeo" for j in state.jokers)
    pk_brs = apply_perkeo_shop_exit(state) if (has_pk and state.consumables) else [(1.0, state)]
    core.append(_br_slot("next_round", ShopDecision("next_round", reason="next_round"), "next_round", pk_brs))
    rc = 0 if int(state.free_rerolls) > 0 else max(0, int(state.reroll_cost))
    can_rr = is_legal_payment(state, rc)
    core.append(_slot("reroll", ShopDecision("reroll", reason="reroll"), "reroll", can_rr, True, True, _step_rr(state, state.has_joker("j_flash")) if can_rr else None, cost=rc))
    for pos, b in enumerate(state.shop_boosters, start=1):
        can_pay, nxt_b = is_legal_payment(state, b.cost), None
        if can_pay:
            nxt_b = copy.copy(state)
            nxt_b.money, nxt_b.shop_boosters = int(state.money) - int(b.cost), _remove_shop_item(state.shop_boosters, b)
            nxt_b.pack_choices_left = max(1, int(BOOSTERS.get(b.key, {}).get("choose") or b.choose or 1))
        core.append(_slot("buy_booster", ShopDecision("buy_booster", "boosters", _idx1(b, pos), f"booster {b.key}"), f"buy_booster:{pos}:{b.key}", can_pay, True, True, nxt_b, booster=b, cost=int(b.cost), is_shop_shelf=True))
    for pos, v in enumerate(state.shop_vouchers, start=1):
        nv = apply_buy_voucher(state, v) if is_legal_payment(state, v.cost) else None
        core.append(_slot("buy_voucher", ShopDecision("buy_voucher", "vouchers", _idx1(v, pos), f"voucher {v.key}"), f"buy_voucher:{pos}:{v.key}", nv is not None, True, False, nv, item=v, cost=int(v.cost), is_shop_shelf=True))
    has_cf, full_slots = state.has_joker("j_campfire"), len(state.jokers) >= int(state.joker_slots)
    bases = sorted([(vi, bs) for vi, bs in _sold_bases(state) if has_cf or (j := state.jokers[vi]).key not in bought_keys or j.rental or j.key == "j_diet_cola"], key=lambda vb: _victim_sort_key(state, vb[0]))

    for pos, it in enumerate(state.shop_jokers, start=1):
        idx, can_pay = _idx1(it, pos), is_legal_payment(state, it.cost)
        if it.set == "Joker":
            fits = (not full_slots) or (it.edition == "negative")
            if fits and can_pay and (nj := apply_buy_joker(state, it, None)) is not None:
                core.append(_slot("buy_joker", ShopDecision("buy_joker", "jokers", idx, f"buy {it.key}"), f"buy_joker:{pos}:{it.key}", True, True, False, nj, item=it, cost=int(it.cost), is_shop_shelf=True))
            else:
                n_sw, tag = 0, ("swap" if (full_slots and it.edition != "negative") else "afford")
                for vi, bs in bases:
                    if is_legal_payment(bs, it.cost) and (nj := apply_buy_joker(bs, it, None)) is not None:
                        vj = state.jokers[vi]
                        swaps.append(((*_victim_sort_key(state, vi)[:3], pos, vi), _slot("swap_joker", _mk_swap_dec(vj, vi, it, tag), f"swap_joker:{vi}->{pos}:{it.key}", True, True, False, nj, item=it, victim_idx=vi, cost=int(it.cost), sell_val=int(vj.sell_cost), is_shop_shelf=True)))
                        n_sw += 1
                if fits or n_sw == 0:
                    unaff.append(_slot("buy_joker", ShopDecision("buy_joker", "jokers", idx, f"buy {it.key}"), f"buy_joker:{pos}:{it.key}", False, True, False, None, item=it, cost=int(it.cost), is_shop_shelf=True))
        elif it.set in ("Tarot", "Planet", "Spectral"):
            cm = {"item": it, "cost": int(it.cost), "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(it.key, ""), 0), "is_shop_shelf": True}
            emitted, hdec, hkey = False, ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}"), f"hold_cons:{pos}:{it.key}"
            if can_pay:
                if it.key not in _HAND_ONLY_KEYS:
                    if (nu := apply_buy_and_use_consumable(state, it)) is not None:
                        core.append(_br_slot("buy_and_use_cons", ShopDecision("buy_and_use", "jokers", idx, f"use {it.key}"), f"buy_use_cons:{pos}:{it.key}", expand_consumable_eval_branches(state, it.key, nu, max(0, len(nu.consumables) - len(state.consumables))), **cm))
                        emitted = True
                    if _can_hold_targetless(state, it.key, it.set) and (nh := apply_hold_consumable(state, it)) is not None:
                        core.append(_slot("hold_cons", hdec, hkey, True, True, False, nh, **cm)); emitted = True
                elif it.key in _COMBAT_HOLD_CONS or state.has_joker("j_perkeo"):
                    if (nh := apply_hold_consumable(state, it)) is not None:
                        core.append(_slot("hold_cons", hdec, hkey, True, True, False, nh, **cm)); emitted = True
                elif (pbr := expand_hand_preview_branches(state, it.key, it.set, item=it, in_pack=False)):
                    core.append(_br_slot("hold_cons", hdec, hkey, pbr, **cm)); emitted = True
                elif (nh := apply_hold_consumable(state, it)) is not None:
                    core.append(_slot("hold_cons", hdec, hkey, True, True, False, nh, **cm)); emitted = True
            elif bases and it.key not in _HAND_ONLY_KEYS:
                for vi, bs in bases:
                    if is_legal_payment(bs, it.cost) and (nu := apply_buy_and_use_consumable(bs, it)) is not None:
                        vj = state.jokers[vi]
                        brs = expand_consumable_eval_branches(bs, it.key, nu, max(0, len(nu.consumables) - len(bs.consumables)))
                        swaps.append(((*_victim_sort_key(state, vi)[:3], pos, vi), _br_slot("swap_joker", _mk_swap_dec(vj, vi, it, "afford", use=True), f"swap_use_cons:{vi}->{pos}:{it.key}", brs, victim_idx=vi, sell_val=int(vj.sell_cost), **cm)))
            if not emitted:
                is_ho = it.key in _HAND_ONLY_KEYS
                unaff.append(_slot("hold_cons" if is_ho else "buy_and_use_cons", ShopDecision("buy_joker" if is_ho else "buy_and_use", "jokers", idx, f"shelf {it.key}"), f"{'hold_cons' if is_ho else 'buy_use_cons'}:{pos}:{it.key}", False, True, False, None, **cm))
        elif it.set in ("Default", "Enhanced") or it.card is not None:
            nc = apply_buy_playing_card(state, it) if can_pay else None
            sl = _slot("buy_playing_card", ShopDecision("buy_joker", "jokers", idx, f"buy card {it.name}"), f"buy_card:{pos}:{it.key}", nc is not None, True, False, nc, item=it, cost=int(it.cost), is_shop_shelf=True)
            (core if sl.legal else unaff).append(sl)

    prot, n_c0 = dict(prot_cons), len(state.consumables)
    for ci, c in enumerate(state.consumables):
        idx_c, bm = _idx1(c, ci + 1), {"cons": c, "cons_idx": ci, "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(c.key, ""), 0)}
        if int(c.min_highlighted or 0) == 0 and int(c.max_highlighted or 0) == 0 and c.key not in _HAND_ONLY_KEYS and (nu := apply_use_held_consumable(state, ci)) is not None:
            core.append(_br_slot("use_held_cons", ShopDecision("use_consumable", "", idx_c, f"use {c.key}"), f"use_cons:{ci}:{c.key}", expand_consumable_eval_branches(state, c.key, nu, max(0, len(nu.consumables) - (n_c0 - 1))), **bm))
        if (not has_cf) and (c.key in _HAND_ONLY_KEYS) and prot.get(c.key, 0) > 0:
            prot[c.key] -= 1
        elif (ns := apply_sell_consumable(state, ci)) is not None:
            core.append(_slot("sell_held_cons", ShopDecision("sell_consumable", "", idx_c, f"sell {c.key}"), f"sell_cons:{ci}:{c.key}", True, True, False, ns, sell_val=_cons_sell_val(c), **bm))

    if allow_sells:
        core.extend(_sell_joker_slot(state, vi, bs, False) for vi, bs in bases)
    swaps.sort(key=lambda x: x[0])
    return (core + [sl for _, sl in swaps] + unaff)[:A_MAX]


def _enumerate_pack(state: GameState, allow_sells: bool) -> List[ActionSlot]:
    out = [_slot("pack_skip", ConsumableAction("pack_skip", reason="pack skip"), "pack_skip", True, True, False, apply_pack_skip(state))]
    full_slots, need_pack_sell, pack_keys = len(state.jokers) >= int(state.joker_slots), False, set()

    for pos, card in enumerate(state.pack_cards, start=1):
        cset, ckey, p_idx = str(card.get("set") or ""), str(card.get("key") or ""), int(card.get("index") or pos)
        pack_keys.add(ckey)
        is_j_full = cset == "Joker" and full_slots and card.get("edition") != "negative"
        if is_j_full or (ckey in _PACK_JOKER_GENS and full_slots) or (ckey in ("c_ankh", "c_hex") and len(state.jokers) >= 2):
            need_pack_sell = True
        pm = {"pack_card": card, "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(ckey, ""), 0), "is_pack_card": True}
        legal, is_ch, ns, br_out, targets = False, False, None, None, None
        if ckey in _TAROT_HIGHLIGHT and ckey != "c_aura" and not state.hand and card.get("can_select", True) is not False:
            if (pbr := expand_hand_preview_branches(state, ckey, cset or "Tarot", in_pack=True)):
                pbr = [(w, _refresh_pack_state(sb, pos - 1)) for w, sb in pbr]
                legal, is_ch = True, len(pbr) > 1; ns, br_out = (None, pbr) if is_ch else (pbr[0][1], None)
        elif not is_j_full and not (ckey == "c_ankh" and full_slots) and card.get("can_select", True) is not False:
            nxt, tgts = apply_pack_card(state, card, None)
            if nxt is not None:
                brs = [(w, _refresh_pack_state(sb, pos - 1)) for w, sb in expand_consumable_eval_branches(state, ckey, nxt, max(0, len(nxt.consumables) - len(state.consumables)))]
                legal, targets, is_ch = True, tgts or None, len(brs) > 1; ns, br_out = (None, brs) if is_ch else (brs[0][1], None)
        out.append(_slot("pack_select", ConsumableAction("pack_select", p_idx, targets, f"pick {ckey or card.get('rank') or cset}"), f"pack_select:{pos}:{ckey or cset}", legal, True, is_ch, ns, br_out, **pm))

    if allow_sells and need_pack_sell:
        out.extend(_sell_joker_slot(state, vi, bs, True) for vi, bs in sorted(_sold_bases(state), key=lambda vb: _victim_sort_key(state, vb[0])))

    full_cons, has_cons_gen, has_fool = len(state.consumables) >= int(state.consumable_slots), bool(pack_keys & _PACK_CONS_GENS), "c_fool" in pack_keys
    if state.consumables and ((full_cons and has_cons_gen) or has_fool):
        n_c0 = len(state.consumables)
        for ci, c in enumerate(state.consumables):
            idx_c, bm = _idx1(c, ci + 1), {"cons": c, "cons_idx": ci, "target_hand_idx": HAND_ID_MAP.get(PLANET_HAND_MAP.get(c.key, ""), 0)}
            can_prep = has_fool and c.key != "c_fool" and (c.key in _FOOL_STRONG_LAST or c.key not in _HAND_ONLY_KEYS)
            if (full_cons and has_cons_gen) or can_prep:
                tgts = pick_best_consumable_targets(state, c.key, state.hand) if (c.key in _TAROT_HIGHLIGHT and state.hand) else None
                if ((c.key not in _HAND_ONLY_KEYS) or bool(tgts) or (c.key in _HAND_ONLY_KEYS and c.key not in _TAROT_HIGHLIGHT and bool(state.hand))) and (nu := apply_use_held_consumable(state, ci, targets=tgts)) is not None:
                    ubrs = [(w, _refresh_pack_state(sb)) for w, sb in expand_consumable_eval_branches(state, c.key, nu, max(0, len(nu.consumables) - (n_c0 - 1)))]
                    out.append(_br_slot("use_held_cons", ConsumableAction("use_consumable", idx_c, tgts or None, f"pack use {c.key}"), f"use_cons:{ci}:{c.key}", ubrs, **bm))
            if allow_sells and full_cons and has_cons_gen and (ns := apply_sell_consumable(state, ci)) is not None:
                out.append(_slot("sell_held_cons", ConsumableAction("sell_consumable", idx_c, reason=f"pack sell {c.key}"), f"sell_cons:{ci}:{c.key}", True, True, False, _refresh_pack_state(ns), sell_val=_cons_sell_val(c), **bm))
    return out[:A_MAX]

def _enumerate_blind_select(state: GameState) -> List[ActionSlot]:
    slot, _, boss_key, _, _ = next_blind_info(state)
    out = [_slot("select_blind", BlindDecision("select_blind", f"select {slot}"), f"select_blind:{slot}", True, True, False, state, slot=slot)]
    if slot in ("Small", "Big"):
        entry = (state.blind_choices or {}).get(slot) or {}
        tag_key = str(entry.get("tag_key") or entry.get("tag") or "")
        orb_h = (entry.get("orbital_hand") if isinstance(entry, dict) else None) or (state.targets or {}).get("orbital_hand")
        out.append(_slot("skip_blind", BlindDecision("skip_blind", f"skip {tag_key}"), f"skip_blind:{slot}:{tag_key}", True, True, True, apply_skip_blind(state, slot, tag_key), slot=slot, tag_key=tag_key, target_hand_idx=HAND_ID_MAP.get(str(orb_h or ""), 0) if tag_key == "tag_orbital" else 0))
    elif slot == "Boss" and (("v_directors_cut" in state.vouchers and not state.boss_rerolled) or "v_retcon" in state.vouchers):
        can_rr = _can_reroll_boss(state)
        rr_st = [sr for b in _alt_boss_pool(state, boss_key) if (sr := apply_boss_reroll(state, b)) is not None] if can_rr else []
        ns_rr, br_rr = (None, [(1.0 / len(rr_st), s) for s in rr_st]) if len(rr_st) > 1 else (rr_st[0] if rr_st else None, None)
        out.append(_slot("reroll_boss", BlindDecision("reroll_boss", f"reroll {boss_key}"), f"reroll_boss:{boss_key}", can_rr, True, True, ns_rr, br_rr, slot=slot, boss_key=boss_key, cost=10))
    return out[:A_MAX]

def enumerate_macro_actions(state: GameState, phase: Optional[str] = None, bought_keys: Optional[set[str]] = None,
                            prot_cons: Optional[Dict[str, int]] = None, allow_sells: bool = True) -> List[ActionSlot]:
    """Enumerate up to `A_MAX=32` canonical macro actions for SHOP, PACK, or BLIND_SELECT."""
    ph = detect_phase(state, phase)
    slots = _enumerate_pack(state, allow_sells) if ph == "PACK" else (_enumerate_blind_select(state) if ph == "BLIND_SELECT" else _enumerate_shop(state, bought_keys or set(), prot_cons or {}, allow_sells))
    for i, sl in enumerate(slots): sl.slot_idx = i
    return slots

def _interest_dollars(state: GameState, money: int) -> int:
    if state.deck == "b_green" or (cap := effective_interest_cap(state)) <= 0 or money < 5: return 0
    ttm = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
    return min(cap // 5, money // 5) * max(1 + ttm, int(state.interest_amount or 1))

def _infer_pack_kind_id(state: GameState, ph: str) -> int:
    if ph != "PACK": return 0
    if (k := BOOSTER_KIND_MAP.get(_booster_kind_name(str(state.pack_type or ""), str(state.state_name or "")), 0)): return k
    return {"Tarot": 1, "Planet": 2, "Default": 3, "Enhanced": 3, "Joker": 4, "Spectral": 5}.get(str(state.pack_cards[0].get("set") or ""), 0) if state.pack_cards else 0

def _clamp(v: float, lo: float, hi: float) -> float:
    return 0.0 if not math.isfinite(v) else (lo if v < lo else (hi if v > hi else v))

def _extract_entity(meta: Dict[str, Any], at: int) -> Tuple[int, int, int, int, int, int, int, int, int, int, float, float, float, float, float, float, float, float, Any]:
    j_id = ed_id = rar_id = stk_id = c_id = v_id = bk_id = enh_id = seal_id = suit_id = 0
    et_f = pe_f = rt_f = b_ch = b_ex = rk_f = face_f = ace_f = 0.0; j_obj: Any = None
    if "item" in meta:
        it: ShopItem = meta["item"]
        if at == ACT_TYPE_MAP["buy_voucher"]:
            v_id = VOUCHER_ID_MAP.get(it.key, 0)
        elif it.set == "Joker":
            j_id, ed_id, rar_id = JOKER_VOCAB.get(it.key, 0), ED_ID_MAP.get(it.edition or "", 0), RAR_ID_MAP.get(int(JOKERS.get(it.key, {}).get("rarity") or it.rarity or 1), 1)
            stk_id, et_f, pe_f, rt_f, j_obj = _stk_id(it.eternal, it.perishable, it.rental, False), float(it.eternal), float(it.perishable), float(it.rental), item_to_joker_card(it)
        elif it.set in ("Tarot", "Planet", "Spectral"):
            c_id, ed_id = CONS_VOCAB.get(it.key, 0), ED_ID_MAP.get(it.edition or "", 0)
        elif it.card is not None:
            pc = it.card
            ed_id, enh_id, seal_id, suit_id = ED_ID_MAP.get(pc.edition or it.edition or "", 0), ENH_ID_MAP.get(pc.enhancement or "", 0), SEAL_ID_MAP.get(pc.seal or "", 0), SUIT_ID_MAP.get(pc.suit or "", 0)
            rid = 0 if pc.is_stone else max(0, min(14, int(pc.rank_id or 0)))
            rk_f, face_f, ace_f = rid / 14.0, float(11 <= rid <= 13), float(rid == 14)
    elif "booster" in meta:
        b: ShopItem = meta["booster"]; kname, bdef = _booster_kind_name(b.key, b.name), BOOSTERS.get(b.key, {})
        bk_id = BOOSTER_KIND_MAP.get(kname, 0)
        b_ch, b_ex = max(1, int(bdef.get("choose") or b.choose or 1)) / 2.0, max(1, int(bdef.get("extra") or b.extra or (2 if kname in ("Buffoon", "Spectral") else 3))) / 5.0
    elif "pack_card" in meta:
        pc_d: Dict[str, Any] = meta["pack_card"]; cset, ckey, ed_id = str(pc_d.get("set") or ""), str(pc_d.get("key") or ""), ED_ID_MAP.get(str(pc_d.get("edition") or ""), 0)
        if cset == "Joker":
            j_id, rar_id = JOKER_VOCAB.get(ckey, 0), RAR_ID_MAP.get(int(JOKERS.get(ckey, {}).get("rarity") or pc_d.get("rarity") or 1), 1)
            et, pe, rt, db = bool(pc_d.get("eternal")), bool(pc_d.get("perishable")), bool(pc_d.get("rental")), bool(pc_d.get("debuff"))
            stk_id, et_f, pe_f, rt_f = _stk_id(et, pe, rt, db), float(et), float(pe), float(rt)
            j_obj = item_to_joker_card(ShopItem(0, 0, ckey, "Joker", str(pc_d.get("name") or ""), int(pc_d.get("cost") or 0), pc_d.get("edition"), rarity=rar_id, eternal=et, perishable=pe, perish_tally=pc_d.get("perish_tally"), rental=rt, ability=dict(pc_d.get("ability") or {}) if isinstance(pc_d.get("ability"), dict) else {}))
        elif cset in ("Tarot", "Planet", "Spectral"):
            c_id = CONS_VOCAB.get(ckey, 0)
        elif cset in ("Default", "Enhanced"):
            enh = str(pc_d.get("enhancement") or "none")
            enh_id, seal_id, suit_id = ENH_ID_MAP.get(enh, 0), SEAL_ID_MAP.get(str(pc_d.get("seal") or ""), 0), SUIT_ID_MAP.get(str(pc_d.get("suit") or ""), 0)
            rid = 0 if enh == "m_stone" else max(0, min(14, int(pc_d.get("rank_id") or RANK_TO_ID.get(str(pc_d.get("rank") or ""), 0))))
            rk_f, face_f, ace_f = rid / 14.0, float(11 <= rid <= 13), float(rid == 14)
    elif "cons" in meta:
        c_id, ed_id = CONS_VOCAB.get(meta["cons"].key, 0), ED_ID_MAP.get(meta["cons"].edition or "", 0)
    elif "joker" in meta:
        jj = meta["joker"]; j_id, ed_id, rar_id = JOKER_VOCAB.get(jj.key, 0), ED_ID_MAP.get(jj.edition or "", 0), RAR_ID_MAP.get(int(jj.rarity or 1), 1)
        stk_id, et_f, pe_f, rt_f, j_obj = _stk_id(jj.eternal, jj.perishable, jj.rental, jj.debuff), float(jj.eternal), float(jj.perishable), float(jj.rental), jj
    return j_id, ed_id, rar_id, stk_id, c_id, v_id, bk_id, enh_id, seal_id, suit_id, et_f, pe_f, rt_f, b_ch, b_ex, rk_f, face_f, ace_f, j_obj


def encode_decision_and_actions(state: GameState, slots: Sequence[ActionSlot], phase: Optional[str] = None, shop_steps: int = 0,
                                combat: Optional[Any] = None, delta_v_fast: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode `(dec_ctx[16], act_ints[32, 16], act_nums[32, 24])` with 100% finite bounded values."""
    ph, dec_ctx = detect_phase(state, phase), np.zeros(DEC_CTX_DIM, dtype=np.float32)
    live_rc = 0 if int(state.free_rerolls) > 0 else max(0, int(state.reroll_cost))
    dec_ctx[0:6] = (float(ph == "SHOP"), float(ph == "PACK"), float(ph == "BLIND_SELECT"), _clamp(live_rc / 15.0, 0.0, 10.0), _clamp(max(0, int(state.free_rerolls)) / 3.0, 0.0, 10.0), _clamp(max(0, int(state.pack_choices_left)) / 2.0, 0.0, 5.0))
    if (pk_id := _infer_pack_kind_id(state, ph)) > 0: dec_ctx[5 + pk_id] = 1.0
    dec_ctx[11] = _clamp(max(0, int(shop_steps)) / 10.0, 0.0, 10.0)
    if combat is not None:
        dec_ctx[12:16] = (1.0, _clamp(float(getattr(combat, "p_next", 0.0)), 0.0, 1.0), _clamp(float(getattr(combat, "p_boss", 0.0)), 0.0, 1.0), float(bool(getattr(combat, "has_boss_counter", False))))

    act_ints, act_nums = np.zeros((A_MAX, ACT_INTS), dtype=np.int32), np.zeros((A_MAX, ACT_NUMS), dtype=np.float32)
    m0, int0, free0, prim_hand = int(state.money), _interest_dollars(state, int(state.money)), int(state.joker_slots) - len(state.jokers), None

    for i, sl in enumerate(slots[:A_MAX]):
        meta, at = sl.meta, max(0, min(N_ACT_TYPES - 1, int(sl.act_type)))
        flags = int(bool(sl.legal)) | (2 * int(bool(sl.visible))) | (4 * int(bool(meta.get("is_shop_shelf")))) | (8 * int(bool(meta.get("is_pack_card"))))
        cost, sell_val, s_ref = max(0, int(meta.get("cost", 0) or 0)), max(0, int(meta.get("sell_val", 0) or 0)), sl.next_state
        m_after = int(s_ref.money) if s_ref is not None else (int(round(sum(w * int(s.money) for w, s in sl.branches))) if sl.branches else (m0 + sell_val - cost))
        int1 = _interest_dollars(s_ref if s_ref is not None else state, m_after)
        j_id, ed_id, rar_id, stk_id, c_id, v_id, bk_id, enh_id, seal_id, suit_id, et_f, pe_f, rt_f, b_ch, b_ex, rk_f, face_f, ace_f, j_obj = _extract_entity(meta, at)
        t_id = TAG_ID_MAP.get(str(meta.get("tag_key") or ""), 0) if "tag_key" in meta else 0
        vj_idx = int(meta["victim_idx"]) + 1 if ("victim_idx" in meta and 0 <= int(meta["victim_idx"]) < MAX_JOKERS) else 0
        hc_idx = int(meta["cons_idx"]) + 1 if ("cons_idx" in meta and 0 <= int(meta["cons_idx"]) < MAX_CONSUMABLES) else 0
        th_idx = max(0, min(N_HAND_IDS - 1, int(meta.get("target_hand_idx", 0) or 0)))

        jc_log = jm_log = jxm_log = 0.0
        if j_obj is not None:
            prim_hand = infer_primary_hand(state)[0] if prim_hand is None else prim_hand
            jc, jm, jxm = joker_live_scalars(j_obj, state, prim_hand)
            jc_log, jm_log, jxm_log = _clamp(math.log1p(max(0.0, jc)) / 6.0, 0.0, 5.0), _clamp(math.log1p(max(0.0, jm)) * 0.2, 0.0, 5.0), _clamp(math.log(max(1.0, jxm)) / 3.0, 0.0, 5.0)

        if s_ref is not None:
            free1 = int(s_ref.joker_slots) - len(s_ref.jokers)
            fills_last, frees_slot = float(free0 > 0 and free1 <= 0), float(free1 > free0)
        elif sl.branches:
            fills_last = _clamp(sum(w for w, sb in sl.branches if free0 > 0 and (int(sb.joker_slots) - len(sb.jokers)) <= 0), 0.0, 1.0)
            frees_slot = _clamp(sum(w for w, sb in sl.branches if (int(sb.joker_slots) - len(sb.jokers)) > free0), 0.0, 1.0)
        else:
            fills_last = float(free0 == 1 and j_id > 0 and ed_id != ED_ID_MAP["negative"] and at in (ACT_TYPE_MAP["buy_joker"], ACT_TYPE_MAP["pack_select"]))
            frees_slot = float((at == ACT_TYPE_MAP["sell_joker"] and ed_id != ED_ID_MAP["negative"]) or (at == ACT_TYPE_MAP["buy_voucher"] and v_id == VOUCHER_ID_MAP.get("v_antimatter", -1)))

        dv_val, has_dv = 0.0, 0.0
        if delta_v_fast is not None and i < len(delta_v_fast) and delta_v_fast[i] is not None and math.isfinite(float(delta_v_fast[i])):
            dv_val, has_dv = _clamp(float(delta_v_fast[i]), -5.0, 5.0), 1.0

        act_ints[i] = (
            at, max(0, min(JOKER_VOCAB_SIZE - 1, j_id)), max(0, min(N_EDITIONS - 1, ed_id)),
            max(0, min(N_RARITIES - 1, rar_id)), max(0, min(N_STICKERS - 1, stk_id)),
            max(0, min(CONS_VOCAB_SIZE - 1, c_id)), max(0, min(N_VOUCHERS - 1, v_id)),
            max(0, min(N_BOOSTER_KINDS - 1, bk_id)), max(0, min(N_TAGS - 1, t_id)),
            max(0, min(N_ENH - 1, enh_id)), max(0, min(N_SEALS - 1, seal_id)),
            max(0, min(N_SUITS - 1, suit_id)), vj_idx, hc_idx, th_idx, flags,
        )
        act_nums[i] = (
            _clamp(cost / 15.0, 0.0, 20.0), _clamp((m_after - m0) / 15.0, -20.0, 20.0),
            _clamp(math.copysign(math.log1p(abs(m_after)), m_after) * 0.2, -5.0, 5.0),
            _clamp((int1 - int0) / 5.0, -10.0, 10.0), float(int1 != int0), float(m_after < 0),
            fills_last, frees_slot, float(is_legal_payment(state, cost)), float(cost <= 0),
            _clamp(sell_val / 15.0, 0.0, 20.0), et_f, pe_f, rt_f, jc_log, jm_log, jxm_log,
            _clamp(b_ch, 0.0, 5.0), _clamp(b_ex, 0.0, 5.0), rk_f, face_f, ace_f, dv_val, has_dv,
        )
    return dec_ctx, act_ints, act_nums
