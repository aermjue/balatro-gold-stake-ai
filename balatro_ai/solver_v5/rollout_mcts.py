"""Standalone, General Imagined-Future Multi-Ante MCTS / Paired-CRN Rollout Engine (V5).

100% legal for live `Balatro.exe`: reconstructs `HeadlessBalatroClient(keyed_rng=True)` strictly
from the visible `GameState` plus a fresh imagined seed (never reading real RNG or hidden future).
Uses zero heuristic joker bans — purely uncertainty/leverage-triggered Paired-CRN multi-ante rollouts.
"""
from __future__ import annotations

import contextlib
import copy
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from balatro_ai.engine.cards import GameState, HandInfo, PlayingCard, ShopItem
from balatro_ai.sim.catalog import BASE_HANDS, PLANETS, SPECTRALS, TAROTS
from balatro_ai.sim.env import HeadlessBalatroClient, _find_plant_pareidolia_sell_index, _maybe_reorder_utility
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver_v2.fast_sim import best_hand_imm_score, evaluate_combat, remaining_horizon
from balatro_ai.solver_v2.semantics import PLANET_HAND_MAP
from balatro_ai.solver_v2.transitions import _HAND_ONLY_KEYS, _TAROT_HIGHLIGHT, pick_best_consumable_targets
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_TYPE_MAP as _AT,
    ActionSlot,
    detect_phase,
    encode_decision_and_actions_v4,
    enumerate_macro_actions_v4,
    find_exit_slot_idx,
    pack_cards_sig,
    shop_shelf_sig,
)
from balatro_ai.solver_v4.search_v4 import V4SearchResult, V4SolverContext

_PIVOT_ATS = frozenset({_AT["buy_joker"], _AT["swap_joker"], _AT["buy_booster"], _AT["buy_voucher"], _AT["reroll"], _AT["pack_select"], _AT["skip_blind"], _AT["reroll_boss"]})
_PROG_ATS = frozenset({_AT["next_round"], _AT["pack_skip"], _AT["select_blind"], _AT["skip_blind"], _AT["buy_booster"]})
_ED_COST = {"foil": 2, "holo": 3, "polychrome": 5, "negative": 5}
_HS_JOKER_DELTA = {"j_juggler": 1, "j_troubadour": 2, "j_stuntman": -2, "j_merry_andy": -1}
_DISC_JOKER_DELTA = {"j_merry_andy": 3, "j_drunkard": 1}


@dataclass
class MCTSConfig:
    """Hyperparameters for uncertainty-triggered Paired-CRN multi-ante rollouts."""

    m_rollouts: int = 8
    top_k: int = 3
    horizon_antes: int = 2
    combat_n: int = 4
    leaf_combat_n: int = 8
    max_calls_per_game: int = 14
    min_v: float = 0.08
    max_v: float = 0.93
    exit_gap_thr: float = 0.025
    conflict_gap_thr: float = 0.020
    pivot_gap_thr: float = 0.035
    se_mult: float = 0.50
    prior_m: float = 4.0
    exit_cand_margin: float = 0.06
    max_macro_steps: int = 160
    enabled: bool = True


@contextlib.contextmanager
def _rl_fast_ctx() -> Iterator[None]:
    """Enable fast rollout hand solving locally WITHOUT mutating `BALATRO_AI_FAST_SIM`."""
    prev = os.environ.get("BALATRO_AI_RL_FAST")
    os.environ["BALATRO_AI_RL_FAST"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("BALATRO_AI_RL_FAST", None)
        else:
            os.environ["BALATRO_AI_RL_FAST"] = prev


def _card_sig(c: PlayingCard) -> Tuple[Any, ...]:
    return (int(c.rank_id or 0), c.suit, str(c.enhancement or "none"), c.edition, c.seal, int(c.bonus_chips or 0), bool(c.played_this_ante))


def _unpack_shelf(state: GameState, override: Optional[Any]) -> Tuple[Sequence[ShopItem], Sequence[ShopItem], Sequence[ShopItem]]:
    if override is None:
        return state.shop_jokers, state.shop_vouchers, state.shop_boosters
    if isinstance(override, dict):
        return override.get("jokers") or (), override.get("vouchers") or (), override.get("boosters") or ()
    return override[0], override[1], override[2]


def reconstruct_client_from_gamestate(
    state: GameState,
    seed: Union[str, int],
    *,
    in_shop_pack: bool = True,
    shop_shelf_override: Optional[Any] = None,
    seen_bosses: Optional[Sequence[str]] = None,
) -> HeadlessBalatroClient:
    """Legally hydrate `HeadlessBalatroClient(keyed_rng=True)` strictly from visible `GameState` + imagined `seed`."""
    c = HeadlessBalatroClient(seed=str(seed), keyed_rng=True)
    c._deck, c._stake, c._won, c._game_over = (state.deck or "b_yellow"), int(state.stake or 8), bool(state.won), bool(state.game_over)
    c._state_name, c._blind_on_deck, c._boss_rerolled = str(state.state_name or "SHOP"), str(state.blind_on_deck or "Small"), bool(state.boss_rerolled)
    c._ante = c._blind_ante = int(state.ante if state.ante is not None else 1)
    c._round, c._money, c._bankrupt_at = int(state.round or 0), int(state.money or 0), int(state.bankrupt_at or 0)
    c._interest_cap, c._interest_amount, c._skips = int(state.interest_cap or 25), 1, int(state.skips or 0)
    c._tarots_used, c._ectoplasm_uses = int(state.tarots_used or 0), max(0, int(state.ecto_minus or 1) - 1)
    c._starting_deck_size, c._chips, c._round_eval_dollars = int(state.starting_deck_size or 52), float(state.chips or 0.0), int(state.round_eval_dollars or 0)
    c._hands_left, c._discards_left = int(state.hands_left or 0), int(state.discards_left or 0)
    c._hands_played, c._discards_used = int(state.hands_played or 0), int(state.discards_used or 0)
    c._total_hands_played, c._jokers_purchased, c._last_tarot_planet = int(state.total_hands_played or 0), int(state.jokers_purchased or 0), state.last_tarot_planet
    c._blind = copy.deepcopy(state.blind)
    c._blind_choices = copy.deepcopy(state.blind_choices) if state.blind_choices else {}
    c._hands_played_this_round = list(state.hands_played_this_round)
    c._jokers = [copy.deepcopy(j) for j in state.jokers]
    c._consumables = [copy.deepcopy(x) for x in state.consumables]
    # Keep list type for `env.py._apply_voucher` (`self._vouchers.append(key)`), deduplicated cleanly.
    raw_v = getattr(state, "owned_vouchers", None)
    c._vouchers = list(dict.fromkeys(raw_v if raw_v is not None else (state.vouchers or ())))
    vset = set(c._vouchers)
    c._tags, c._targets = list(state.tags), (copy.deepcopy(state.targets) if state.targets else {})
    c._hands = (
        {k: copy.copy(v) for k, v in state.hands.items()}
        if state.hands
        else {hn: HandInfo(hn, bool(hd.get("visible", True)), 1, int(hd.get("chips", 10)), int(hd.get("mult", 1)), int(hd.get("l_chips", 15)), int(hd.get("l_mult", 1))) for hn, hd in BASE_HANDS.items()}
    )

    # Reverse-subtract getter deltas so `_effective_*` matches visible `GameState` without double-counting.
    c._joker_slots = max(1, int(state.joker_slots or 5) - sum(1 for j in c._jokers if j.edition == "negative"))
    c._consumable_slots = max(1, int(state.consumable_slots or 2) - sum(1 for x in c._consumables if x.edition == "negative"))
    hs_d = -1 if (c._blind.key == "bl_manacle" and not c._blind.disabled) else 0
    for j in c._jokers:
        if not j.debuff:
            if j.key == "j_turtle_bean":
                ex = j.ability.get("extra") if isinstance(j.ability.get("extra"), dict) else {}
                hs_d += int(j.ability.get("h_size", ex.get("h_size", 5)) or 0)
            else:
                hs_d += _HS_JOKER_DELTA.get(j.key, 0)
    c._temp_hand_size_bonus, c._hand_size = 0, int(state.hand_size or 8) - hs_d

    v_h = int("v_grabber" in vset) + int("v_nacho_tong" in vset)
    v_d = int("v_wasteful" in vset) + int("v_recyclomancy" in vset)
    j_troub = sum(1 for j in c._jokers if not j.debuff and j.key == "j_troubadour")
    j_d = sum(_DISC_JOKER_DELTA.get(j.key, 0) for j in c._jokers if not j.debuff)
    if int(state.base_hands or 0) > 0:
        eff_h, eff_d = int(state.base_hands), int(state.base_discards)
    else:
        dh = 5 if c._deck == "b_blue" else (3 if c._deck == "b_black" else 4)
        dd = (2 if c._stake >= 5 else 3) + int(c._deck == "b_red")
        eff_h, eff_d = max(1, dh - int("v_hieroglyph" in vset) + v_h - j_troub), max(0, dd - int("v_petroglyph" in vset) + v_d + j_d)
    c._base_hands, c._base_discards = max(1, eff_h - v_h + j_troub), max(0, eff_d - v_d - j_d)

    c._discount_percent = 50 if "v_liquidation" in vset else (25 if "v_clearance_sale" in vset else int(c._targets.get("discount_percent") or 0))
    c._base_reroll_cost = max(1, 5 - 2 * int("v_reroll_surplus" in vset) - 2 * int("v_reroll_glut" in vset))
    c._reroll_cost = int(state.reroll_cost if state.reroll_cost is not None else c._base_reroll_cost)
    c._free_rerolls = int(state.free_rerolls or 0)
    raw_d = state.raw if isinstance(state.raw, dict) else {}
    c._unused_discards, c._gros_michel_extinct = int(raw_d.get("unused_discards") or 0), bool(raw_d.get("gros_michel_extinct", False))
    c._planets_used = {pk for pk, hn in PLANET_HAND_MAP.items() if (hi := c._hands.get(hn)) and hi.level > 1}
    if state.last_tarot_planet in PLANETS:
        c._planets_used.add(state.last_tarot_planet)
    c._used_bosses = set(seen_bosses or ()) | {
        k for k in (str(((c._blind_choices or {}).get("Boss") or {}).get("key") or ""), c._blind.key if c._blind.boss else "") if k
    }
    c._first_shop_buffoon = bool(
        c._ante > 1 or c._round >= 1 or c._state_name == "SHOP" or (in_shop_pack and c._state_name == "BUFFOON_PACK")
    )

    src_sj, src_sv, src_sb = _unpack_shelf(state, shop_shelf_override)
    c._shop_jokers, c._shop_vouchers, c._shop_boosters = [copy.deepcopy(x) for x in src_sj], [copy.deepcopy(x) for x in src_sv], [copy.deepcopy(x) for x in src_sb]
    c._pack_cards = copy.deepcopy(state.pack_cards)
    c._pack_choices_left, c._pack_type = int(state.pack_choices_left or 0), str(state.pack_type or "")
    c._return_state_after_pack = "SHOP" if in_shop_pack else "BLIND_SELECT"
    c._current_ante_voucher = c._shop_vouchers[0].key if c._shop_vouchers else None

    # Exact Python object identity aliasing between `_hand` and `_full_deck` (survives stripped `sort_id=0`).
    src_full = state.full_deck if state.full_deck else (list(state.hand) + list(state.remaining_deck))
    full_deck = [copy.copy(x) for x in src_full] if src_full else c._build_starting_deck(c._deck)
    all_objs = (*full_deck, *c._jokers, *c._consumables, *c._shop_jokers, *c._shop_vouchers, *c._shop_boosters)
    c._sort_counter = max([
        100,
        *(int(getattr(o, "sort_id", 0) or 0) for o in all_objs),
        *(int(h.sort_id or 0) for h in state.hand),
        *(int(p.get("sort_id") or 0) for p in c._pack_cards),
    ]) + 10
    for o in all_objs:
        if int(getattr(o, "sort_id", 0) or 0) <= 0:
            o.sort_id = c._next_id()
    for seq in (c._shop_jokers, c._shop_vouchers, c._shop_boosters):
        for i, it in enumerate(seq, 1):
            if it.index <= 0:
                it.index = i
    for i, pc in enumerate(c._pack_cards, 1):
        if int(pc.get("index") or 0) <= 0:
            pc["index"] = i

    by_sid = {x.sort_id: x for x in full_deck if x.sort_id > 0}
    by_sig: Dict[Tuple[Any, ...], List[PlayingCard]] = {}
    by_loose: Dict[Tuple[Any, ...], List[PlayingCard]] = {}
    for x in full_deck:
        s = _card_sig(x)
        by_sig.setdefault(s, []).append(x)
        by_loose.setdefault(s[:6], []).append(x)

    used_ids: Set[int] = set()
    c._hand = []
    for pos, hc in enumerate(state.hand, 1):
        s = _card_sig(hc)
        m = by_sid.get(hc.sort_id) if hc.sort_id > 0 else None
        if m is None or id(m) in used_ids or _card_sig(m)[:6] != s[:6]:
            m = next((x for x in by_sig.get(s, ()) if id(x) not in used_ids), None) or next((x for x in by_loose.get(s[:6], ()) if id(x) not in used_ids), None)
        if m is None:
            m = copy.copy(hc)
            m.sort_id = m.sort_id if m.sort_id > 0 else c._next_id()
            full_deck.append(m)
        m.index, m.debuff, m.highlighted = int(hc.index or pos), bool(hc.debuff), bool(hc.highlighted)
        m.forced_selection, m.hidden, m.played_this_ante = bool(hc.forced_selection), bool(hc.hidden), bool(hc.played_this_ante)
        used_ids.add(id(m))
        c._hand.append(m)

    c._full_deck = full_deck
    c._played_this_ante_ids = {x.sort_id for x in full_deck if x.played_this_ante and x.sort_id > 0}
    c._draw_pile = [x for x in full_deck if id(x) not in used_ids]
    with c._use_rng(f"reconstruct:{c._ante}:{c._round}:draw"):
        c._rng.shuffle(c._draw_pile)
    c._reindex_areas()

    astro = c._has_joker("j_astronomer")
    c._coupon_sort_ids = {it.sort_id for it in c._shop_jokers if int(it.cost) == 0 and not (astro and it.set == "Planet")} | {
        b.sort_id for b in c._shop_boosters if int(b.cost) == 0 and not (astro and "Celestial" in str(b.name))
    }
    c._cons_extra_value = {}
    for x in c._consumables:
        tbl = PLANETS if x.set == "Planet" else (SPECTRALS if x.set == "Spectral" else TAROTS)
        bc = int(tbl.get(x.key, {}).get("cost", 3) or 3) + _ED_COST.get(x.edition or "", 0)
        ec = 0 if (astro and x.set == "Planet") else c._discounted_cost(bc, ignore_coupon=True)
        if (ev := int(x.sell_cost) - max(1, ec // 2)) > 0:
            c._cons_extra_value[x.sort_id] = ev

    # Live Post-Boss `blind_choices` edge case: legally roll fresh blinds while preserving visible `shop_vouchers`.
    if not ((c._blind_choices or {}).get("Boss") or {}).get("key"):
        saved_sv = list(c._shop_vouchers)
        c._roll_ante_blinds(c._ante)
        c._shop_vouchers = saved_sv
        sn_u = c._state_name.upper()
        is_shop_ctx = sn_u == "SHOP" or (in_shop_pack and ("PACK" in sn_u or "BOOSTER" in sn_u))
        c._current_ante_voucher = saved_sv[0].key if saved_sv else (None if is_shop_ctx else c._current_ante_voucher)
    elif c._blind_on_deck not in c._blind_choices:
        c._blind_on_deck = "Small"
    if not c._targets:
        c._roll_round_targets()
    return c


def _force_phase_exit(client: HeadlessBalatroClient, state: GameState) -> GameState:
    sn = str(state.state_name or "").upper()
    if sn == "SHOP":
        return client.next_round()
    if "PACK" in sn or "BOOSTER" in sn:
        return client.pack_skip()
    return client.select_blind() if sn == "BLIND_SELECT" else client.get_state()


def _lazy_targets(state: GameState, key: str, targets: List[int]) -> Optional[List[int]]:
    if not targets and key in _TAROT_HIGHLIGHT and state.hand:
        targets = pick_best_consumable_targets(state, key, state.hand)
        if not targets and len(state.hand) >= _TAROT_HIGHLIGHT[key][0]:
            targets = list(range(1, _TAROT_HIGHLIGHT[key][0] + 1))
    return targets or None


def _reorder_hallucination(client: HeadlessBalatroClient, state: GameState) -> None:
    if state.has_joker("j_hallucination") and (state.has_joker("j_blueprint") or state.has_joker("j_brainstorm")):
        _maybe_reorder_utility(client, state, ["j_hallucination"])


def exec_macro_slot(
    client: HeadlessBalatroClient, state: GameState, slot: ActionSlot, shop_bought: Set[str], prot_cons: Dict[str, int]
) -> GameState:
    """Execute any of the 17 canonical `ACT_TYPE_MAP` macro actions on `HeadlessBalatroClient` safely."""
    at, dec = int(slot.act_type), slot.decision
    idx = int(getattr(dec, "index", 0) or 0)
    try:
        if at == _AT["next_round"]:
            _maybe_reorder_utility(client, state, ["j_perkeo"])
            shop_bought.clear()
            prot_cons.clear()
            return client.next_round()
        if at == _AT["reroll"]:
            return client.reroll_shop()
        if at == _AT["buy_joker"]:
            it = next((x for x in state.shop_jokers if x.index == idx), slot.meta.get("item"))
            if it is not None and it.set == "Joker" and not it.rental and it.key != "j_diet_cola":
                shop_bought.add(it.key)
            return client.buy_card("jokers", idx, buy_and_use=False)
        if at == _AT["swap_joker"]:
            st1 = client.sell_joker(idx)
            w_sid, w_key = int(getattr(dec, "buy_after_sell_sort_id", 0) or 0), str(getattr(dec, "buy_after_sell_key", "") or "")
            tgt = next((x for x in st1.shop_jokers if (w_sid and x.sort_id == w_sid) or (not w_sid and x.key == w_key)), None)
            if tgt is None and w_key:
                tgt = next((x for x in st1.shop_jokers if x.key == w_key), None)
            if tgt is not None and (tgt.cost <= 0 or tgt.cost <= st1.money - st1.bankrupt_at):
                if tgt.set == "Joker":
                    if len(st1.jokers) < st1.joker_slots or tgt.edition == "negative":
                        if not tgt.rental and tgt.key != "j_diet_cola":
                            shop_bought.add(tgt.key)
                        return client.buy_card("jokers", tgt.index, buy_and_use=False)
                else:
                    w_use = bool(getattr(dec, "buy_after_sell_use", False))
                    return client.buy_card("jokers", tgt.index, buy_and_use=bool(w_use or tgt.set in ("Tarot", "Planet", "Spectral")))
            return st1
        if at == _AT["buy_voucher"]:
            return client.buy_card("vouchers", idx)
        if at == _AT["buy_booster"]:
            _reorder_hallucination(client, state)
            return client.buy_card("boosters", idx)
        if at == _AT["buy_and_use_cons"]:
            return client.buy_card("jokers", idx, buy_and_use=True)
        if at == _AT["hold_cons"]:
            it = next((x for x in state.shop_jokers if x.index == idx), slot.meta.get("item"))
            if it is not None and it.key in _HAND_ONLY_KEYS:
                prot_cons[it.key] = prot_cons.get(it.key, 0) + 1
            return client.buy_card("jokers", idx, buy_and_use=False)
        if at == _AT["buy_playing_card"]:
            return client.buy_card("jokers", idx, buy_and_use=False)
        if at == _AT["sell_joker"]:
            return client.sell_joker(idx)
        if at == _AT["use_held_cons"]:
            cons = next((c for c in state.consumables if c.index == idx), slot.meta.get("cons"))
            return client.use_consumable(idx, _lazy_targets(state, str(getattr(cons, "key", "") or ""), list(getattr(dec, "targets", None) or [])))
        if at == _AT["sell_held_cons"]:
            return client.sell_consumable(idx)
        if at == _AT["pack_select"]:
            pc = slot.meta.get("pack_card") or (state.pack_cards[idx - 1] if 1 <= idx <= len(state.pack_cards) else {})
            return client.pack_select(idx, _lazy_targets(state, str((pc or {}).get("key") or ""), list(getattr(dec, "targets", None) or [])))
        if at == _AT["pack_skip"]:
            return client.pack_skip()
        if at == _AT["select_blind"]:
            _maybe_reorder_utility(client, state, ["j_burglar", "j_riff_raff", "j_cartomancer", "j_marble"])
            return client.select_blind()
        if at == _AT["skip_blind"]:
            _reorder_hallucination(client, state)
            return client.skip_blind()
        if at == _AT["reroll_boss"]:
            return client.reroll_boss()
        return _force_phase_exit(client, state)
    except Exception:
        return _force_phase_exit(client, state)


def _is_eternal_or_swap(sl: ActionSlot) -> bool:
    it, pc = sl.meta.get("item"), sl.meta.get("pack_card")
    return sl.act_type == _AT["swap_joker"] or bool(getattr(it, "eternal", False)) or (isinstance(pc, dict) and bool(pc.get("eternal", False)))


def should_trigger_rollout(
    res: V4SearchResult,
    state: GameState,
    cfg: MCTSConfig,
    *,
    shelf_key: Optional[Any] = None,
    rolled_shelves: Optional[Set[Any]] = None,
    calls_used: int = 0,
) -> Tuple[bool, List[int]]:
    """Pure uncertainty/leverage trigger (zero joker bans) returning `(trigger, cand_slot_idxs)`."""
    if (not cfg.enabled) or int(calls_used) >= int(cfg.max_calls_per_game):
        return False, []
    if shelf_key is not None and rolled_shelves is not None and shelf_key in rolled_shelves:
        return False, []
    has_pi = res.pi_search is not None and float(np.sum(res.pi_search)) > 0.5
    legal = [
        i for i, sl in enumerate(res.slots)
        if sl.legal and ((not has_pi) or float(res.pi_search[i]) > 0.0 or i == res.chosen_slot_idx)
    ]
    if len(legal) < 2:
        return False, []

    ranked = sorted(legal, key=lambda i: (float(res.q_blend[i]), -i), reverse=True)
    a1, a2 = ranked[0], ranked[1]
    v_best = float(res.q_blend[a1])
    if not (float(cfg.min_v) <= v_best <= float(cfg.max_v)) or not any(res.slots[a].act_type in _PIVOT_ATS for a in (a1, a2)):
        return False, []

    w_v, gap_12 = 4.0 * v_best * (1.0 - v_best), max(0.0, v_best - float(res.q_blend[a2]))
    exit_slot = find_exit_slot_idx(res.slots)
    best_tree = max(legal, key=lambda i: (float(res.q_tree[i]), -i))
    best_neural = max(legal, key=lambda i: (float(res.q_neural[i]), -i))
    if not (
        (exit_slot in (a1, a2) and gap_12 <= float(cfg.exit_gap_thr) * w_v)
        or (best_tree != best_neural and gap_12 <= float(cfg.conflict_gap_thr) * w_v)
        or (_is_eternal_or_swap(res.slots[a1]) and gap_12 <= float(cfg.pivot_gap_thr) * w_v)
    ):
        return False, []

    legal_set = set(legal)
    a0 = res.chosen_slot_idx if res.chosen_slot_idx in legal_set else a1
    prop = [a0, a1, best_tree, best_neural]
    if exit_slot in legal_set and (v_best - float(res.q_blend[exit_slot])) <= float(cfg.exit_cand_margin):
        prop.append(exit_slot)
    prop.append(a2)
    cands = list(dict.fromkeys(i for i in prop if i in legal_set))[: max(2, min(4, int(cfg.top_k)))]
    return (len(cands) >= 2), cands


@dataclass
class _RolloutTraj:
    k: int
    m: int
    slot_idx: int
    client: HeadlessBalatroClient
    state: GameState
    shop_bought: Set[str]
    prot_cons: Dict[str, int]
    steps: int = 1
    non_prog: int = 0
    last_phase_id: Tuple[int, int, str] = (0, 0, "")
    status: str = "active"
    terminal_val: float = 0.0


def _advance_combat_and_eval(traj: _RolloutTraj, target_ante: int, max_macro_steps: int) -> None:
    while traj.status == "active":
        st = traj.state
        if st.game_over or st.state_name == "GAME_OVER":
            traj.status, traj.terminal_val = "dead", 0.0
            return
        if st.won or int(st.ante) > 8:
            traj.status, traj.terminal_val = "won", 1.0
            return
        if st.state_name == "ROUND_EVAL":
            traj.state = traj.client.cash_out()
            traj.shop_bought.clear()
            traj.prot_cons.clear()
            traj.non_prog = 0
            continue
        if st.state_name == "SELECTING_HAND":
            with _rl_fast_ctx():
                for _ in range(48):
                    if st.state_name != "SELECTING_HAND" or st.game_over or st.won or (not st.hand):
                        break
                    if (par_idx := _find_plant_pareidolia_sell_index(st)) is not None:
                        st = traj.client.sell_joker(par_idx)
                        continue
                    if st.blind.key == "bl_final_leaf" and not st.blind.disabled:
                        non_et = [j for j in st.jokers if not j.eternal and j.can_sell]
                        if non_et and best_hand_imm_score(st)[0] < max(1.0, float(st.blind.chips_needed) - float(st.chips)):
                            st = traj.client.sell_joker(int(min(non_et, key=lambda j: (int(j.rarity or 1), int(j.sell_cost), int(j.index))).index))
                            continue
                    hd = solve_hand(st)
                    st = traj.client.discard(hd.card_indices, hd.joker_order) if hd.action == "discard" else traj.client.play(hd.card_indices, hd.joker_order)
            traj.state = st
            if st.state_name == "SELECTING_HAND" and not st.won:
                traj.status, traj.terminal_val = "dead", 0.0
                return
            continue
        if (int(st.ante) >= target_ante and st.state_name in ("BLIND_SELECT", "SHOP")) or traj.steps >= max_macro_steps or (
            st.state_name not in ("SHOP", "BLIND_SELECT") and "PACK" not in st.state_name and "BOOSTER" not in st.state_name
        ):
            traj.status = "leaf"
        return


def run_lockstep_paired_rollouts(
    state: GameState,
    slots: Sequence[ActionSlot],
    cand_idxs: Sequence[int],
    model: Any,
    *,
    M: int = 8,
    horizon_antes: int = 2,
    combat_n: int = 4,
    leaf_combat_n: int = 8,
    base_seed: int = 1000,
    in_shop_pack: bool = True,
    shop_shelf_override: Optional[Any] = None,
    seen_bosses: Optional[Sequence[str]] = None,
    rollout_model: Optional[Any] = None,
    max_macro_steps: int = 160,
    init_prot_cons: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[str, Any]]:
    """Run `K x M` lockstep Paired-CRN rollouts sharing imagined seeds `MCTS_{base_seed}_{m}` across all `K` actions."""
    t0 = time.perf_counter()
    k_cnt, m_cnt = len(cand_idxs), max(1, int(M))
    if k_cnt == 0:
        return {}, {}, {"K": 0, "M": m_cnt, "nn_batches": 0, "nn_evals": 0, "elapsed_ms": 0.0}

    target_ante = int(state.ante or 1) + max(1, int(horizon_antes))
    pol_model = rollout_model if rollout_model is not None else model
    init_bought = set(state.raw.get("_shop_bought_keys") or ()) if isinstance(state.raw, dict) else set()
    trajs: List[_RolloutTraj] = []
    for k, s_idx in enumerate(cand_idxs):
        for m in range(m_cnt):
            cli = reconstruct_client_from_gamestate(state, f"MCTS_{base_seed}_{m}", in_shop_pack=in_shop_pack, shop_shelf_override=shop_shelf_override, seen_bosses=seen_bosses)
            sb, pc = set(init_bought), dict(init_prot_cons or {})
            st1 = exec_macro_slot(cli, state, slots[s_idx], sb, pc)
            trajs.append(_RolloutTraj(k, m, int(s_idx), cli, st1, sb, pc, last_phase_id=(int(st1.ante), int(st1.round), str(st1.state_name))))

    nn_batches = nn_evals = 0
    while True:
        paused = []
        for tr in trajs:
            if tr.status == "active":
                _advance_combat_and_eval(tr, target_ante, max_macro_steps)
                if tr.status == "active":
                    paused.append(tr)
        if not paused:
            break

        batch_rows: List[Tuple[_RolloutTraj, GameState, Any, List[ActionSlot], np.ndarray, np.ndarray, np.ndarray]] = []
        for tr in paused:
            pid = (int(tr.state.ante), int(tr.state.round), str(tr.state.state_name))
            tr.non_prog = (tr.non_prog + 1) if pid == tr.last_phase_id else 0
            tr.last_phase_id = pid
            if tr.non_prog >= 12:
                tr.state, tr.non_prog, tr.steps = _force_phase_exit(tr.client, tr.state), 0, tr.steps + 1
                continue
            ph = detect_phase(tr.state)
            cb = evaluate_combat(tr.state, n_samples=int(combat_n))
            tsl = enumerate_macro_actions_v4(tr.state, phase=ph, bought_keys=tr.shop_bought, prot_cons=tr.prot_cons, allow_sells=True, for_encoding_only=True)
            dc, ai, an = encode_decision_and_actions_v4(tr.state, tsl, phase=ph, shop_steps=tr.non_prog, combat=cb)
            batch_rows.append((tr, tr.state, cb, tsl, dc, ai, an))

        if not batch_rows:
            continue
        nn_batches += 1
        nn_evals += len(batch_rows)
        _, q_probs, _, _, _ = pol_model.score_policy_q_value(
            [r[1] for r in batch_rows],
            np.stack([r[4] for r in batch_rows]),
            np.stack([r[5] for r in batch_rows]),
            np.stack([r[6] for r in batch_rows]),
            combats=[r[2] for r in batch_rows],
        )
        for (tr, _, _, tsl, _, _, _), q_row in zip(batch_rows, q_probs):
            legal_i = [i for i, sl in enumerate(tsl) if sl.legal]
            sl_ch = tsl[max(legal_i, key=lambda i: (float(q_row[i]), -i)) if legal_i else find_exit_slot_idx(tsl)]
            tr.state = exec_macro_slot(tr.client, tr.state, sl_ch, tr.shop_bought, tr.prot_cons)
            tr.steps += 1
            if sl_ch.act_type in _PROG_ATS:
                tr.non_prog = 0

    leaves = [tr for tr in trajs if tr.status == "leaf"]
    if leaves:
        leaf_cb = [evaluate_combat(tr.state, n_samples=int(leaf_combat_n)) for tr in leaves]
        non_term = [i for i, tr in enumerate(leaves) if not (int(tr.state.ante) >= 8 and remaining_horizon(tr.state)[0] == 0)]
        v_conds = np.ones(len(leaves), dtype=np.float32)
        if non_term:
            nt_vc = model.score_full([(leaves[i].state, leaf_cb[i]) for i in non_term])
            for idx, vc in zip(non_term, nt_vc):
                v_conds[idx] = vc
        for tr, cb, vc in zip(leaves, leaf_cb, v_conds):
            tr.terminal_val = float(max(0.0, min(1.0, float(cb.p_next) * float(vc))))

    vals = np.zeros((k_cnt, m_cnt), dtype=np.float64)
    for tr in trajs:
        vals[tr.k, tr.m] = tr.terminal_val
    q_mcts = {int(cand_idxs[k]): float(np.mean(vals[k])) for k in range(k_cnt)}
    paired_se = {int(cand_idxs[0]): 0.0}
    for k in range(1, k_cnt):
        se = float(np.std(vals[k] - vals[0], ddof=1) / math.sqrt(m_cnt)) if m_cnt > 1 else 0.0
        paired_se[int(cand_idxs[k])] = se if math.isfinite(se) else 0.0

    return q_mcts, paired_se, {
        "K": k_cnt, "M": m_cnt, "horizon_antes": int(horizon_antes), "nn_batches": nn_batches, "nn_evals": nn_evals,
        "n_dead": sum(1 for tr in trajs if tr.status == "dead"), "n_won": sum(1 for tr in trajs if tr.status == "won"),
        "n_leaf": len(leaves), "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def maybe_refine_v4_decision(
    state: GameState,
    ctx: V4SolverContext,
    res: V4SearchResult,
    cfg: MCTSConfig,
    *,
    in_shop_pack: bool = True,
    shop_shelf_override: Optional[Any] = None,
    seen_bosses: Optional[Sequence[str]] = None,
    base_seed: int = 1000,
    rollout_model: Optional[Any] = None,
    shelf_key: Optional[Any] = None,
    rolled_shelves: Optional[Set[Any]] = None,
    calls_used: Optional[int] = None,
) -> Tuple[V4SearchResult, bool, Dict[str, Any]]:
    """Optionally refine a V4 search decision via Empirical-Bayes + paired-confidence MCTS rollouts."""
    eff_shelf = (
        shelf_key
        if shelf_key is not None
        else (
            int(state.ante),
            int(state.round),
            res.phase,
            str(state.blind_on_deck or ""),
            str(((state.blind_choices or {}).get("Boss") or {}).get("key") or ""),
            shop_shelf_sig(state),
            pack_cards_sig(state),
        )
    )
    eff_rolled: Set[Any] = rolled_shelves if rolled_shelves is not None else (getattr(ctx, "_mcts_rolled_shelves", None) or set())
    if rolled_shelves is None:
        setattr(ctx, "_mcts_rolled_shelves", eff_rolled)
    eff_calls = int(getattr(ctx, "_mcts_calls_used", 0)) if calls_used is None else int(calls_used)

    triggered, cand_idxs = should_trigger_rollout(res, state, cfg, shelf_key=eff_shelf, rolled_shelves=eff_rolled, calls_used=eff_calls)
    if not triggered:
        return res, False, {"triggered": False, "overrode": False}

    eff_rolled.add(eff_shelf)
    if calls_used is None:
        setattr(ctx, "_mcts_calls_used", eff_calls + 1)

    eff_ovr = shop_shelf_override
    if eff_ovr is None and res.phase == "PACK" and in_shop_pack and not (state.shop_jokers or state.shop_vouchers or state.shop_boosters) and (ctx._shop_rem_jokers or ctx._shop_rem_vouchers or ctx._shop_rem_boosters):
        eff_ovr = (ctx._shop_rem_jokers, ctx._shop_rem_vouchers, ctx._shop_rem_boosters)

    init_pc = dict(getattr(ctx, "_shop_bought_cons", None) or {}) if (res.phase == "SHOP" or (res.phase == "PACK" and in_shop_pack)) else None
    q_mcts, se_map, r_diag = run_lockstep_paired_rollouts(
        state, res.slots, cand_idxs, ctx.model, M=int(cfg.m_rollouts), horizon_antes=int(cfg.horizon_antes),
        combat_n=int(cfg.combat_n), leaf_combat_n=int(cfg.leaf_combat_n), base_seed=int(base_seed),
        in_shop_pack=in_shop_pack, shop_shelf_override=eff_ovr, seen_bosses=seen_bosses,
        rollout_model=rollout_model, max_macro_steps=int(cfg.max_macro_steps), init_prot_cons=init_pc,
    )

    m_f = float(max(1, int(cfg.m_rollouts)))
    lam = m_f / (m_f + max(0.0, float(cfg.prior_m)))
    q_final = np.array(res.q_blend, dtype=np.float32, copy=True)
    for a in cand_idxs:
        q_final[a] = np.float32(lam * float(q_mcts[a]) + (1.0 - lam) * float(res.q_blend[a]))

    a0 = cand_idxs[0]
    passing = [
        a for a in cand_idxs[1:]
        if (float(q_mcts[a]) - float(q_mcts[a0])) > float(cfg.se_mult) * float(se_map[a])
        and float(q_final[a]) > float(q_final[a0])
    ]
    chosen = max(passing, key=lambda a: (float(q_final[a]), float(q_mcts[a]), -a)) if passing else a0

    new_res = V4SearchResult(
        phase=res.phase, chosen_slot_idx=int(chosen), decision=res.slots[chosen].decision, slots=res.slots,
        dec_ctx=res.dec_ctx, act_ints=res.act_ints, act_nums=res.act_nums, q_tree=res.q_tree, q_neural=res.q_neural,
        q_blend=q_final, log_pi_old=res.log_pi_old, pi_search=res.pi_search, v_fast=res.v_fast, v_shop=res.v_shop,
        v_search=max(0.0, min(1.0, float(q_final[chosen]))),
    )
    ctx.last_result = new_res
    return new_res, True, {
        "triggered": True, "overrode": chosen != a0, "old_slot": a0, "new_slot": chosen,
        "cand_idxs": list(cand_idxs), "q_mcts": q_mcts, "se": se_map,
        "q_final": {a: float(q_final[a]) for a in cand_idxs}, **r_diag,
    }
