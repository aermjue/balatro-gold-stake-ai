"""Unified zero-per-joker-ban value-guided macro search for Balatro V2."""
from __future__ import annotations
import copy, math, os, random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from balatro_ai.engine.cards import GameState, ShopItem
from balatro_ai.sim.catalog import BOOSTERS
from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat, next_blind_info, remaining_horizon
from balatro_ai.solver_v2.semantics import PLANET_HAND_MAP, effective_interest_cap, infer_primary_hand
from balatro_ai.solver_v2.transitions import BlindDecision, ConsumableAction, ShopDecision, _FOOL_STRONG_LAST, _HAND_ONLY_KEYS, _TAG_JOKERS, _TAG_PACKS, _TAROT_HIGHLIGHT, _ab_sig, _alt_boss_pool, _blind_win_payout, _boss_rr_feasible, _boss_rr_min_cash, _can_hold_targetless, _can_reroll_boss, _card_key, _count_rolls, _deck_sig, _disc, _disc_pct, _idx1, _item_key, _orbital_skip_states, _pop_consumable, _preview_boss_reroll_future, _remove_shop_item as _rm_shop_item, _rr_params, _sold_bases, _state_sig, _step_rr, _tag_boss_states, apply_blind_win_transition, apply_boss_reroll, apply_buy_and_use_consumable, apply_buy_joker, apply_buy_playing_card, apply_buy_voucher, apply_hand_tarot_preview, apply_hold_consumable, apply_pack_card, apply_pack_skip, apply_perkeo_shop_exit, apply_sell_consumable, apply_sell_joker, apply_skip_blind, apply_use_held_consumable, blind_win_blue_seal_branch, expand_consumable_eval_branches as _cons_eval_branches, expand_hand_preview_branches, expand_sell_joker_branches as _sell_joker_branches, is_legal_payment, preview_hand_consumable, sample_booster_outcomes, sample_shop_refreshes, sample_tag_jokers, sample_tag_voucher_states, sample_top_up_states
from balatro_ai.solver_v2.value_model import BalatroValueNet, BootstrapValueV0
_BrList, _SHOP_CONS_MERGED = List[Tuple[float, GameState]], True
_SPAWN_J_KEYS, _V_POOL_MOD = frozenset({"c_judgement", "c_wraith", "c_soul"}), frozenset({"v_telescope", "v_omen_globe", "v_hone", "v_glow_up"})
_V_RR_MOD = frozenset({"v_overstock_norm", "v_overstock_plus", "v_reroll_surplus", "v_reroll_glut", "v_hone", "v_glow_up"})
_V_PACK_SPEC = frozenset({"v_clearance_sale", "v_liquidation", "v_antimatter", "v_crystal_ball", "v_telescope", "v_omen_globe"}) | _V_RR_MOD
@dataclass
class V2SolverContext: model: Union[BootstrapValueV0, BalatroValueNet] = field(default_factory=BootstrapValueV0); n_sim_samples: int = 16; booster_draws: int = 16; reroll_draws: int = 20; temperature: float = 0.0; explore_margin: float = 0.08; rng: Optional[random.Random] = None; combat_cache: Dict[Any, CombatStats] = field(default_factory=dict); early_perturb_prob: float = 0.0; _shop_id: Tuple[int, int] = (-1, -1); _shop_bought_cons: Dict[str, int] = field(default_factory=dict); _shop_rem_boosters: Tuple[ShopItem, ...] = (); _shop_rem_jokers: Tuple[ShopItem, ...] = (); _shop_rem_vouchers: Tuple[ShopItem, ...] = ()
@dataclass
class _ShopCand: j_val: float; decision: ShopDecision; non_persistent: bool; allow_explore: bool; state: Optional[GameState] = None; hold_pen: float = 0.0; unlock_floor: float = -1.0
def _ensure_ctx(ctx: Optional[V2SolverContext]) -> V2SolverContext: return ctx if ctx is not None else V2SolverContext()
def _eps(j: float, term: bool = False, cap: float = 1e-4) -> float: return 1e-7 if term else max(1e-7, min(cap, 0.05 * j))
def _shop_sid(s: GameState) -> Tuple[int, int]: return (0, int(s.round)) if int(s.round) > 0 else (int(s.ante), 0)
def _reset_shop_ctx(ctx: V2SolverContext) -> None: ctx._shop_id, ctx._shop_rem_boosters, ctx._shop_rem_jokers, ctx._shop_rem_vouchers = (-1, -1), (), (), (); ctx._shop_bought_cons.clear()
def _sync_shop_cons(state: GameState, ctx: V2SolverContext) -> Dict[str, int]:
    if ctx._shop_id != (sid := _shop_sid(state)): _reset_shop_ctx(ctx); ctx._shop_id = sid
    out = dict(ctx._shop_bought_cons); return (out.update({str(k): max(out.get(str(k), 0), int(v)) for k, v in rc.items()}) or out) if (isinstance(state.raw, dict) and isinstance(rc := state.raw.get("_shop_bought_cons"), dict)) else out
def _n_eff_for_base(s: GameState, ctx: V2SolverContext) -> int: fast, n_eff = os.environ.get("BALATRO_AI_FAST_SIM") == "1", int(ctx.n_sim_samples); return max(n_eff, 20 if fast else 32) if remaining_horizon(s)[0] == 0 else (24 if (not fast and n_eff < 24 and 0.05 < evaluate_combat(s, n_samples=n_eff, cache=ctx.combat_cache).p_next < 0.95) else n_eff)
def _prog_tb(c: CombatStats, sc: float = 1.0) -> float: tgt = max(1.0, float(c.next_target)); return 5e-6 * (1.0 + math.tanh(sc * math.log(max(1.0, float(c.q25_next)) / tgt))) + 5e-7 * (1.0 + math.tanh(sc * math.log(max(1.0, float(c.mean_next)) / tgt)))
def _terminal_j_fight(c: CombatStats) -> float: return float(c.p_next) + _prog_tb(c, 1.0)
def _m_fast(ctx: V2SolverContext, states: Sequence[GameState], dc: Optional[Dict[Any, Any]] = None) -> Any: return ctx.model._score_fast_c(states, dc.setdefault("_vm", tuple({} for _ in range(10)))) if (type(ctx.model) is BootstrapValueV0 and dc is not None) else ctx.model.score_fast(states)
def _sf_batch(ctx: V2SolverContext, pairs: Sequence[Tuple[GameState, CombatStats]], sc: Dict[Any, Any]) -> Any: return ctx.model._score_full_c(pairs, sc.setdefault("_vm", tuple({} for _ in range(10)))) if type(ctx.model) is BootstrapValueV0 else ctx.model.score_full(pairs)
def _eff_p(states: Sequence[GameState], jv: Sequence[float], combs: Sequence[CombatStats], sc: Dict[Any, Any]) -> List[float]: rr = sc.get("_rr") or {}; return [max(float(c.p_next), float(j), rr.get(_state_sig(s, sc), (0.0, ""))[0] if rr else 0.0) for s, j, c in zip(states, jv, combs)]
def _ha_val(wjp: Sequence[Tuple[float, float, float]], p_stay: float) -> float: m = sum(w * v for w, v, _ in wjp); return m if (len(wjp) <= 1 or p_stay < 0.15) else ((0.25 * m + 0.75 * min(v for _, v, _ in wjp)) if any(p < 0.35 * p_stay for _, _, p in wjp) else (0.5 * m + 0.5 * min(v for _, v, _ in wjp)))
def _retcon_k_val(vals: Sequence[float], s: GameState) -> float:
    v = sum(vals) / len(vals)
    if "v_retcon" in s.vouchers and len(vals) >= 2:
        for _ in range(min(3, max(1, (int(s.money) - int(s.bankrupt_at)) // 10)) - 1): v = sum(max(x, v) for x in vals) / len(vals)
    return v
def _rr_p(s: GameState, dev_r: int, next_em: bool, boss_em: bool, rr_a: bool, slot: str, hs: float = 0.0) -> Tuple[int, int, int]: rm, res, mk = _rr_params(s, dev_r, next_em, boss_em, rr_a and slot == "Boss", slot); return rm, (max(res, _boss_rr_min_cash(s, slot, hs) - (int(s.bankrupt_at) if next_em else 0) + 4) if (rr_a and slot != "Boss") else res), mk
def _has_active_perkeo(s: GameState) -> bool: return any(not j.debuff and not j.hidden and j.key == "j_perkeo" for j in s.jokers)
def _spawn_n(st: GameState, key: str, delta: int = 0) -> int: return max(0, len(st.jokers) + delta) if (key in _SPAWN_J_KEYS or (key == "c_fool" and st.last_tarot_planet in _SPAWN_J_KEYS)) else -1
def _mk_swap_dec(vj: Any, vi: int, it: ShopItem, tag: str, use: bool = False) -> ShopDecision: d = ShopDecision("sell_joker", "", _idx1(vj, vi + 1), f"{tag} {vj.key}->{it.key}", int(it.sort_id or 0), str(it.key)); (setattr(d, "buy_after_sell_use", True) if use else None); return d
def _probe_chariot(s: GameState) -> GameState:
    if not any(c.key == "c_chariot" and c.name != "__probe__" for c in s.consumables): return s
    sc = copy.copy(s); sc.consumables = [copy.copy(c) for c in s.consumables]; [setattr(c, "name", "__probe__") for c in sc.consumables if c.key == "c_chariot"]; return sc
def _eval_j_fight_batch(states: Sequence[GameState], ctx: V2SolverContext, n_eff: int, probe_cons: bool = False, sig_cache: Optional[Dict[Any, Any]] = None) -> Tuple[List[float], List[CombatStats]]:
    if not states: return [], []
    sc, non_term = ({} if sig_cache is None else sig_cache), [i for i, s in enumerate(states) if not (int(s.ante) >= 8 and remaining_horizon(s)[0] == 0)]
    term_set, pkw = set(range(len(states))) - set(non_term), ({"probe_next": True} if probe_cons else {})
    combats = [evaluate_combat(_probe_chariot(s) if probe_cons else s, n_samples=n_eff, cache=ctx.combat_cache, need_clean=(i not in term_set), sig_cache=sc, **pkw) for i, s in enumerate(states)]
    j_vals = [_terminal_j_fight(combats[i]) if i in term_set else 0.0 for i in range(len(states))]
    if non_term:
        for idx, vc in zip(non_term, _sf_batch(ctx, [(states[i], combats[i]) for i in non_term], sc)): j0 = float(combats[idx].p_next) * float(vc); j_vals[idx] = j0 if j0 >= 1e-4 else j0 + _prog_tb(combats[idx], 0.5) * (1.0 - 1e4 * j0)
    return j_vals, combats
def _eval_j_full_batch(states: Sequence[GameState], ctx: V2SolverContext, n_eff: int, probe_cons: bool = False, sig_cache: Optional[Dict[Any, Any]] = None, shop_batch: bool = False) -> Tuple[List[float], List[float], List[CombatStats]]:
    sc = {} if sig_cache is None else sig_cache; j_fights, combats = _eval_j_fight_batch(states, ctx, n_eff, probe_cons=probe_cons, sig_cache=sc)
    fast, term_b, single = os.environ.get("BALATRO_AI_FAST_SIM") == "1", (bool(states) and all(int(s.ante) >= 8 and remaining_horizon(s)[0] == 0 for s in states)), (not shop_batch) and len(states) == 1
    rr_sims, j_full, rr_states, rr_keys, spans = (n_eff if (term_b or single) else (min(6, n_eff) if fast else min(10, n_eff))), list(j_fights), [], [], []
    for i, (s, c) in enumerate(zip(states, combats)):
        sl_i, _, b_key, _, _ = next_blind_info(s)
        if s.state_name == "SELECTING_HAND" or not ((c.p_next < 0.92) if sl_i == "Boss" else (bool(b_key) and ((b_key == "bl_final_vessel" and c.p_boss < 0.92) or (c.has_boss_counter and c.p_boss < 0.85)))) or not _boss_rr_feasible(s, sl_i, c.hands_saved): continue
        cap_s, start = (None if ((int(s.ante) >= 8 and remaining_horizon(s)[0] == 0) or (single and sl_i == "Boss")) else ((2 if fast else 3) if sl_i != "Boss" else (3 if fast else 4))), len(rr_states)
        for alt_b in _alt_boss_pool(s, b_key, cap=cap_s):
            if (sr := apply_boss_reroll(s, alt_b) if sl_i == "Boss" else _preview_boss_reroll_future(s, alt_b)) is not None: rr_states.append(sr); rr_keys.append(alt_b)
        if len(rr_states) > start: spans.append((i, sl_i, start, len(rr_states)))
    if rr_states:
        rr_vals, rr_c = _eval_j_fight_batch(rr_states, ctx, min(rr_sims, 4 if fast else 6) if any(sl != "Boss" for _, sl, _, _ in spans) else rr_sims, probe_cons=probe_cons, sig_cache=sc)
        for i, sl_i, start, end in spans:
            vals_i = rr_vals[start:end] if sl_i == "Boss" else [(0.0 if float(combats[i].p_next) <= 1e-6 else (min(1.0, v * (float(combats[i].p_next) / float(rc.p_next))) if float(rc.p_next) > 1e-4 else v)) for v, rc in zip(rr_vals[start:end], rr_c[start:end])]
            j_full[i] = max(j_full[i], _retcon_k_val(vals_i, states[i]))
            if sig_cache is not None and sl_i == "Boss": sig_cache.setdefault("_rr", {})[_state_sig(states[i], sig_cache)] = (sum(float(c.p_next) for c in rr_c[start:end]) / (end - start), rr_keys[min(range(start, end), key=lambda k: (float(rr_c[k].p_next), float(rr_c[k].q25_next)))])
    return j_full, j_fights, combats
def _boltzmann_pick(cands: Sequence[Tuple[float, Any, bool]], ctx: V2SolverContext) -> Any:
    ordered = sorted(cands, key=lambda x: x[0], reverse=True); best_j, best_dec, best_exp = ordered[0]
    return best_dec if (ctx.temperature <= 0.0 or ctx.rng is None or not best_exp or len(pool := [x for x in ordered if x[2] and x[0] >= best_j - ctx.explore_margin][:4]) < 2) else ctx.rng.choices([x[1] for x in pool], weights=[math.exp(max(-30.0, (x[0] - best_j) / max(1e-6, float(ctx.temperature)))) for x in pool], k=1)[0]
def _screen_swap_bases(state: GameState, ctx: V2SolverContext, bases: Sequence[Tuple[int, GameState]], k: int = 3, dc: Optional[Dict[Any, Any]] = None, term: bool = False) -> List[Tuple[int, GameState]]:
    if len(bases) <= k: return list(bases)
    ck = (id(state.jokers), int(state.joker_slots), k, term, tuple(vi for vi, _ in bases)) if dc is not None else None
    if ck is not None and (ce := dc.setdefault("_ssb", {}).get(ck)) is not None and ce[0] is state.jokers: return [bases[i] for i in ce[1]]
    sc = [((c := evaluate_combat(bs, n_samples=6, cache=ctx.combat_cache, need_clean=False, sig_cache=dc)).p_next, c.q25_next, c.mean_next) for _, bs in bases] if term else [float(x) for x in _m_fast(ctx, [bs for _, bs in bases], dc)]
    keep = sorted(set(sorted(range(len(bases)), key=lambda i: sc[i], reverse=True)[:k]) | {i for i, (vi, _) in enumerate(bases) if state.jokers[vi].debuff or state.jokers[vi].rental or state.jokers[vi].key == "j_diet_cola"})
    if ck is not None: dc["_ssb"][ck] = (state.jokers, keep)
    return [bases[i] for i in keep]
def _br_val(br: Sequence[Tuple[Any, ...]], vals: Sequence[float]) -> float: return (max(vals[br[0][1]], vals[br[0][2]]) if len(br[0]) == 3 else vals[br[0][1]]) if len(br) == 1 else sum(t[0] * (max(vals[t[1]], vals[t[2]]) if len(t) == 3 else vals[t[1]]) for t in br)
def _add_to(lst: List[GameState], sig_map: Dict[Tuple[Any, ...], int], st_cand: GameState, dc_sig: Dict[Any, Any]) -> int: return ex if (ex := sig_map.get(sig := _state_sig(st_cand, dc_sig))) is not None else (sig_map.__setitem__(sig, len(lst)) or lst.append(st_cand) or sig_map[sig])
def _add_br(lst: List[GameState], sig_map: Dict[Tuple[Any, ...], int], brs: Sequence[Tuple[float, GameState]], dc_sig: Dict[Any, Any], n_j_spawn: int = -1) -> Tuple[Tuple[Any, ...], ...]: return tuple((w, _add_to(lst, sig_map, sb, dc_sig)) for w, sb in brs) if n_j_spawn < 0 else tuple((w, ki, _add_to(lst, sig_map, ss, dc_sig)) if (len(sb.jokers) > n_j_spawn and (ss := apply_sell_joker(sb, len(sb.jokers) - 1)) is not None) else (w, ki) for w, sb in brs for ki in (_add_to(lst, sig_map, sb, dc_sig),))
def _exit_brs(brs: Sequence[Tuple[float, GameState]], check_pk: bool) -> List[Tuple[float, GameState]]: return [(w * wp, sp) for w, sb in brs for wp, sp in (apply_perkeo_shop_exit(sb) if (_has_active_perkeo(sb) and sb.consumables) else ((1.0, sb),))] if check_pk else list(brs)
def _expand_shop_items(state: GameState, items: Sequence[ShopItem], sold_bases: Sequence[Tuple[int, GameState]], emit_dec: bool) -> List[Tuple[_BrList, Optional[ShopDecision]]]:
    out: List[Tuple[_BrList, Optional[ShopDecision]]] = []; full_slots, n_c0, has_pk = len(state.jokers) >= int(state.joker_slots), len(state.consumables), state.has_joker("j_perkeo")
    for pos, it in enumerate(items, start=1):
        idx, can_pay = (_idx1(it, pos) if emit_dec else 0), is_legal_payment(state, it.cost)
        if it.set == "Joker":
            if (not full_slots or it.edition == "negative") and can_pay:
                if (nxt := apply_buy_joker(state, it, None)) is not None: out.append(([(1.0, nxt)], ShopDecision("buy_joker", "jokers", idx, f"buy {it.key}") if emit_dec else None))
            elif sold_bases and (full_slots or not can_pay): out.extend(([(1.0, nxt)], _mk_swap_dec(state.jokers[vi], vi, it, "swap" if (full_slots and it.edition != "negative") else "afford") if emit_dec else None) for vi, bs in sold_bases if is_legal_payment(bs, it.cost) and (nxt := apply_buy_joker(bs, it, None)) is not None)
        elif it.set in ("Tarot", "Planet", "Spectral"):
            if can_pay:
                if it.key not in _HAND_ONLY_KEYS:
                    if (nu := apply_buy_and_use_consumable(state, it)) is not None: out.append((_cons_eval_branches(state, it.key, nu, max(0, len(nu.consumables) - n_c0)), ShopDecision("buy_and_use", "jokers", idx, f"use {it.key}") if emit_dec else (ShopDecision("ha") if it.key in ("c_ankh", "c_hex") else None)))
                    if _can_hold_targetless(state, it.key, it.set) and (nh := apply_hold_consumable(state, it)) is not None: out.append(([(1.0, nh)], ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
                elif (pbr := ([(1.0, nh)] if (it.key in ("c_justice", "c_chariot", "c_immolate") or has_pk) and (nh := apply_hold_consumable(state, it)) is not None else ([] if (it.key in ("c_justice", "c_chariot", "c_immolate") or has_pk) else expand_hand_preview_branches(state, it.key, it.set, item=it, in_pack=False)))): out.append((pbr, ShopDecision("buy_joker", "jokers", idx, f"hold {it.key}") if emit_dec else None))
            elif sold_bases and it.key not in _HAND_ONLY_KEYS: out.extend((_cons_eval_branches(bs, it.key, nu, max(0, len(nu.consumables) - len(bs.consumables))), _mk_swap_dec(state.jokers[vi], vi, it, "afford", use=True) if emit_dec else (ShopDecision("ha") if it.key in ("c_ankh", "c_hex") else None)) for vi, bs in sold_bases if is_legal_payment(bs, it.cost) and (nu := apply_buy_and_use_consumable(bs, it)) is not None)
        elif (it.set in ("Default", "Enhanced") or it.card is not None) and can_pay and (nc := apply_buy_playing_card(state, it)) is not None: out.append(([(1.0, nc)], ShopDecision("buy_joker", "jokers", idx, f"buy card {it.name}") if emit_dec else None))
    return out
def _shelf_actions(state: GameState, allow_sells: bool, bought_keys: set[str], has_campfire: bool, emit_dec: bool = True) -> List[Tuple[_BrList, Optional[ShopDecision], bool, bool]]:
    need_sb = allow_sells or any((len(state.jokers) >= int(state.joker_slots) and it.set == "Joker" and it.edition != "negative") or (not is_legal_payment(state, it.cost)) for it in state.shop_jokers)
    bases = [(vi, ns) for vi, ns in _sold_bases(state) if has_campfire or (j := state.jokers[vi]).key not in bought_keys or j.rental or j.key == "j_diet_cola"] if need_sb else ()
    out: List[Tuple[_BrList, Optional[ShopDecision], bool, bool]] = [(brs, dec, True, True) for brs, dec in _expand_shop_items(state, state.shop_jokers, bases, emit_dec) if (not emit_dec or dec is not None)]
    out.extend(([(1.0, nv)], ShopDecision("buy_voucher", "vouchers", _idx1(v, pos), f"voucher {v.key}") if emit_dec else None, False, True) for pos, v in enumerate(state.shop_vouchers, start=1) if is_legal_payment(state, v.cost) and (nv := apply_buy_voucher(state, v)) is not None)
    if allow_sells: out.extend((_sell_joker_branches(state, vi, ns), ShopDecision("sell_joker", "", _idx1(j, vi + 1), f"{'Campfire ' if has_campfire else ''}sell {j.key}") if emit_dec else None, False, bool(j.debuff or j.rental or j.key == "j_diet_cola")) for vi, ns in bases for j in (state.jokers[vi],))
    if (not emit_dec) and (n_c0 := len(state.consumables)):
        out.extend((_cons_eval_branches(state, cc.key, nu_c, max(0, len(nu_c.consumables) - (n_c0 - 1))), ShopDecision("ha") if cc.key in ("c_ankh", "c_hex") else None, False, False) for ci, cc in enumerate(state.consumables) if int(cc.min_highlighted or 0) == 0 and int(cc.max_highlighted or 0) == 0 and cc.key not in _HAND_ONLY_KEYS and (nu_c := apply_use_held_consumable(state, ci)) is not None)
        if has_campfire or n_c0 >= int(state.consumable_slots) or any(not is_legal_payment(state, it.cost) and is_legal_payment(state, it.cost - 2) for it in (*state.shop_jokers, *state.shop_vouchers)): out.extend(([(1.0, ns_c)], None, False, False) for ci in range(n_c0) if (ns_c := apply_sell_consumable(state, ci)) is not None)
    return out
def _score_synth(synth: Sequence[GameState], ctx: V2SolverContext, dev_rounds: int, fast: bool, dc_sig: Optional[Dict[Any, Any]] = None, emerg: bool = False, rr_ref: Optional[Tuple[float, float, str]] = None, hi_ns: bool = False) -> List[float]:
    if dev_rounds <= 0:
        ns, sc_w = (12 if fast else (32 if hi_ns else 24)), (max(0.25, min(1.0, (1.0 - rr_ref[0]) / max(1e-4, 1.0 - rr_ref[1]))) if rr_ref is not None else 1.0)
        return [(max(0.0, min(1.0, rr_ref[0] + sc_w * (_terminal_j_fight(evaluate_combat(sr, n_samples=ns, cache=ctx.combat_cache, need_clean=False, sig_cache=dc_sig)) - rr_ref[1]))) if (rr_ref is not None and (sr := apply_boss_reroll(s, rr_ref[2])) is not None) else _terminal_j_fight(evaluate_combat(s, n_samples=ns, cache=ctx.combat_cache, need_clean=False, sig_cache=dc_sig))) for s in synth]
    return _eval_j_fight_batch(synth, ctx, 6 if fast else 12, sig_cache=dc_sig)[0] if emerg else [float(x) for x in _m_fast(ctx, synth, dc_sig)]
def _val_xfer(anchor: float, base_s: float, v_exp: float) -> float: return max(0.0, min(1.0, float(anchor) + (float(v_exp) - float(base_s))))
def _pack_picks(st: GameState, card: Dict[str, Any], holder: List[Any], ctx: V2SolverContext, dc_sig: Dict[Any, Any], dev_r: int, screen_sb: bool, emerg: bool = False, k_ovr: int = 0) -> List[_BrList]:
    ck = str(card.get("key") or "")
    if card.get("set") == "Joker" and len(st.jokers) >= int(st.joker_slots) and card.get("edition") != "negative":
        k_lim = k_ovr or (3 if emerg else (1 if (dev_r > 0 and os.environ.get("BALATRO_AI_FAST_SIM") == "1") else 2)); holder[0] = holder[0] if holder[0] is not None else (_screen_swap_bases(st, ctx, sb, k_lim, dc_sig, dev_r <= 0 or emerg) if (screen_sb and len(sb := _sold_bases(st)) > k_lim) else _sold_bases(st))
        return [[(1.0, sp)] for _, bs in holder[0] if (sp := apply_pack_card(bs, card, None)[0]) is not None]
    if ck in _TAROT_HIGHLIGHT and ck != "c_aura" and not st.hand and card.get("can_select", True) is not False: return [brs] if (brs := expand_hand_preview_branches(st, ck, str(card.get("set") or "Tarot"), in_pack=True)) else []
    return [] if (sp := apply_pack_card(st, card, None)[0]) is None else [_cons_eval_branches(st, ck, sp, max(0, len(sp.consumables) - len(st.consumables)))]
def _eval_mega_2nd(plans: Sequence[Tuple[int, int, Sequence[Tuple[Any, ...]]]], synth: Sequence[GameState], scores: Sequence[float], ctx: V2SolverContext, dev_r: int, fast: bool, fast_c: bool, screen_sb: bool, dc_sig: Dict[Any, Any], emerg: bool = False, rr_ref: Optional[Tuple[float, float, str]] = None, hi_ns: bool = False, base_lim: int = 999) -> Dict[Tuple[int, int], float]:
    m_st, m_sig, m_rows, m_best, sh_c, mc = [], {}, [], {}, {}, {}
    for bi, choose, out_rows in plans:
        fc_i = fast_c or (bi >= base_lim)
        for oi, (_, cards, skip_br, picks) in enumerate(out_rows):
            ord_p = sorted(picks, key=lambda pc: _br_val(pc[0], scores), reverse=True); best_br, best_c1 = ord_p[0]
            if best_c1 is None or best_br == skip_br: continue
            top_c1s, brs2_all = [ord_p[0]] + ([pc for pc in ord_p[1:] if pc[1] is not None and pc[1] is not best_c1 and pc[0] != skip_br][:1] if ((not fc_i) and best_c1.get("set") in ("Joker", "Spectral")) else []), []
            for br1, c1 in top_c1s:
                b_i = max(br1, key=lambda wb: wb[0])[1]; s1, sh1 = synth[b_i], sh_c.setdefault(b_i, [None])
                c1_fills = str(c1.get("key") or "") in ("c_emperor", "c_high_priestess"); full_c1 = c1_fills or len(s1.consumables) >= int(s1.consumable_slots)
                c2_all = sorted([(max((_br_val(br, scores) for br, pc in picks if pc is c2), default=-1.0), i2, c2) for i2, c2 in enumerate(cards) if c2 is not c1], reverse=True)
                for _, _, c2 in (c2_all[:2] if fc_i else c2_all):
                    ck2 = str(c2.get("key") or "")
                    if c1_fills and ck2 in ("c_fool", "c_emperor", "c_high_priestess"): continue
                    c2e = {**c2, "can_select": True} if (ck2 == "c_fool" and not c2.get("can_select", True) and s1.last_tarot_planet and s1.last_tarot_planet != "c_fool" and not full_c1) else c2
                    if (mi := mc.get(mk := (b_i, _card_key(c2e), bool(c2e.get("can_select", True))))) is None: mi = mc[mk] = [_add_br(m_st, m_sig, b, dc_sig, _spawn_n(s1, ck2)) for b in _pack_picks(s1, c2e, sh1, ctx, dc_sig, dev_r, screen_sb, emerg, 2)]
                    brs2_all.extend(mi)
                if s1.has_joker("j_red_card"): brs2_all.append(((1.0, _add_to(m_st, m_sig, apply_pack_skip(s1), dc_sig)),))
            if brs2_all: m_rows.append((bi, oi, brs2_all, _br_val(best_br, scores)))
    if m_st: ms = _score_synth(m_st, ctx, dev_r, fast, dc_sig, emerg, rr_ref, hi_ns); m_best.update({(bi, oi): max(s1_sc, max(_br_val(br, ms) for br in brs2)) for bi, oi, brs2, s1_sc in m_rows})
    return m_best
def _sample_pack_rows(s_open: GameState, b: ShopItem, n_draws: int, synth: List[GameState], sig_map: Dict[Tuple[Any, ...], int], ctx: V2SolverContext, dc_sig: Dict[Any, Any], dev_r: int, screen_sb: bool, emerg: bool = False, draws_ovr: Optional[Sequence[Tuple[float, List[Dict[str, Any]]]]] = None) -> Tuple[List[Tuple[Any, ...]], Sequence[Tuple[float, List[Dict[str, Any]]]]]:
    draws, skip_br, sold_h, pcache, rows = (draws_ovr if draws_ovr is not None else sample_booster_outcomes(s_open, b, n_draws=n_draws)), ((1.0, _add_to(synth, sig_map, apply_pack_skip(s_open), dc_sig)),), [None], {}, []
    for w, cards in draws:
        picks = [(skip_br, None)]
        for c in cards:
            if (brs := pcache.get(ck_t := _card_key(c))) is None: brs = pcache[ck_t] = [_add_br(synth, sig_map, br, dc_sig, _spawn_n(s_open, str(c.get("key") or ""))) for br in _pack_picks(s_open, c, sold_h, ctx, dc_sig, dev_r, screen_sb, emerg)]
            picks.extend((br, c) for br in brs)
        rows.append((w, cards, skip_br, picks))
    return rows, draws
def _sample_refresh_rows(s_ref: GameState, n_draws: int, synth: List[GameState], sig_map: Dict[Tuple[Any, ...], int], base_br: Tuple[Tuple[float, int], ...], ctx: V2SolverContext, dc_sig: Dict[Any, Any], dev_r: int, screen_sb: bool, emerg: bool = False, free_all: bool = False, draws_ovr: Optional[Sequence[Tuple[float, List[ShopItem]]]] = None) -> Tuple[List[Tuple[float, List[Tuple[Tuple[Tuple[Any, ...], ...], int]]]], Sequence[Tuple[float, List[ShopItem]]]]:
    draws, full_s, n_j0, rcache, rows = (draws_ovr if draws_ovr is not None else sample_shop_refreshes(s_ref, n_draws=n_draws)), (len(s_ref.jokers) >= int(s_ref.joker_slots)), len(s_ref.jokers), {}, []
    can_liq = full_s or (int(s_ref.money) - int(s_ref.bankrupt_at) < 10 and (n_j0 >= 2 or any(j.debuff or j.rental or j.key == "j_diet_cola" for j in s_ref.jokers)))
    need_sr, k_lim = ((full_s and any(it.set == "Joker" and it.edition != "negative" for _, items in draws for it in items)) or ((not free_all) and can_liq and any(not is_legal_payment(s_ref, it.cost) for _, items in draws for it in items))), ((3 if emerg else (1 if (dev_r > 0 and os.environ.get("BALATRO_AI_FAST_SIM") == "1") else 2)) if full_s else 1)
    sold_r = (_screen_swap_bases(s_ref, ctx, sb_r, k_lim, dc_sig, dev_r <= 0 or emerg) if ((screen_sb or not full_s) and len(sb_r) > k_lim) else sb_r) if (need_sr and (sb_r := _sold_bases(s_ref))) else ()
    for w, items in draws:
        row = [(base_br, 0)]
        for it in items:
            it_e = (setattr(c_i := copy.copy(it), "cost", 0) or c_i) if (free_all and it.cost != 0) else it
            if (brs := rcache.get(ik := _item_key(it_e))) is None: sn = _spawn_n(s_ref, it_e.key) if it_e.set in ("Tarot", "Spectral") else -1; brs = rcache[ik] = [(_add_br(synth, sig_map, br, dc_sig, sn), max(0, int(s_ref.money) - int(br[0][1].money)) if (sold_r and len(br[0][1].jokers) <= n_j0) else int(it_e.cost)) for br, _ in _expand_shop_items(s_ref, (it_e,), sold_r, False)]
            row.extend(brs)
        rows.append((w, row))
    return rows, draws
def _rr_bellman(synth: Sequence[GameState], paid_idxs: Sequence[int], rr_rows: Sequence[Tuple[float, Sequence[Tuple[Tuple[Tuple[Any, ...], ...], int]]]], scores: Sequence[float], b_at: int, mono: bool) -> float:
    vp = [scores[pi] for pi in paid_idxs]
    if len(vp) < 2: return sum(w * max(_br_val(br, scores) for br, _ in brs) for w, brs in rr_rows)
    if mono:
        for k in range(1, len(vp)): vp[k] = min(vp[k], vp[k - 1])
    avail_rr, rr_gains, v_bell = [int(synth[pi].money) - b_at for pi in paid_idxs], [(w, [(max(0.0, _br_val(br, scores) - vp[0]), nc) for br, nc in brs]) for w, brs in rr_rows], vp[-1]
    for k in range(len(vp) - 1, -1, -1): vk, ak = vp[k], avail_rr[k]; v_bell = sum(w * max(min(1.0, vk + max((g for g, nc in rg if nc <= ak), default=0.0)), v_bell) for w, rg in rr_gains)
    return v_bell
def _eval_boosters_and_reroll(state: GameState, ctx: V2SolverContext, dev_rounds: int, j_stay: float, j_fight_stay: float, dc_sig: Dict[Any, Any], allow_reroll: bool = True, p_next_stay: float = 1.0, p_boss_stay: float = 1.0, hs_stay: float = 0.0, shelf_roots: Sequence[Tuple[Any, ...]] = ()) -> List[_ShopCand]:
    slot, _, cur_boss, _, _ = next_blind_info(state); ante, stay_can_rr, fast, st_sig = int(state.ante), _boss_rr_feasible(state, slot, hs_stay), os.environ.get("BALATRO_AI_FAST_SIM") == "1", _state_sig(state, dc_sig)
    rr_boss_active, (p_alt_rr, worst_alt) = (stay_can_rr and (j_stay > min(j_fight_stay + 0.02, max(j_fight_stay + 1e-4, j_fight_stay * 1.25)))), dc_sig.get("_rr", {}).get(st_sig, (1.0, ""))
    next_emerg, boss_emerg = ((not rr_boss_active) and ((dev_rounds == 0 and p_next_stay < 0.98) or (dev_rounds > 0 and p_next_stay < 0.85))), ((not rr_boss_active) and (ante >= 8 and p_boss_stay < 0.85))
    emerg, clean_a8_rr, fast_caps, hi_ns = (next_emerg or boss_emerg), (dev_rounds <= 0 and rr_boss_active), (fast and dev_rounds > 0), (dev_rounds <= 0 and p_next_stay < 0.90)
    b_draws, r_draws = (min(5 if emerg else 6, ctx.booster_draws) if fast_caps else ctx.booster_draws), ((24 if int(state.money) >= 20 else 20) if (emerg and slot == "Boss" and p_next_stay < 0.75 and ctx.reroll_draws >= 16 and not fast_caps) else (min(10 if emerg else 16, ctx.reroll_draws) if fast_caps else ctx.reroll_draws))
    synth, sig_to_idx, b_plans, crn_b, is_a8_boss, v0_set, d0_pct = [state], {st_sig: 0}, [], {}, (ante >= 8 and slot == "Boss"), set(state.vouchers), _disc_pct(state)
    def _plan_pack(st_x: GameState, b: ShopItem, nd: int, scr: bool, sc_sb: bool, dov: Any = None) -> Tuple[bool, int, List[Tuple[Any, ...]], Any]:
        sp = copy.copy(st_x); sp.money, sp.shop_boosters = int(st_x.money) - int(b.cost), _rm_shop_item(st_x.shop_boosters, b); ch = sp.pack_choices_left = max(1, int(BOOSTERS.get(b.key, {}).get("choose") or b.choose or 1))
        rows_x, dr_x = _sample_pack_rows(sp, b, nd, synth, sig_to_idx, ctx, dc_sig, dev_rounds, sc_sb, emerg, draws_ovr=dov); return scr and not _boss_rr_feasible(sp, slot, hs_stay), ch, rows_x, dr_x
    def _plan_rr(st_x: GameState, jx: float, jfx: float, pnx: float, pbx: float, hsx: float, scr: bool, sc_sb: bool, dov: Any = None) -> Tuple[Optional[Tuple[bool, List[int], List[Any], bool]], Any]:
        rc, hf = (0 if int(st_x.free_rerolls) > 0 else int(st_x.reroll_cost)), st_x.has_joker("j_flash")
        if not is_legal_payment(st_x, rc) or not (rc == 0 or is_legal_payment(sr := _step_rr(st_x, hf), 1) or st_x.has_joker("j_astronomer") or hf): return None, None
        if rc == 0: sr = _step_rr(st_x, hf)
        ra = scr and (jx > min(jfx + 0.02, max(jfx + 1e-4, jfx * 1.25))); ne, be = ((not ra) and ((dev_rounds == 0 and pnx < 0.98) or (dev_rounds > 0 and pnx < 0.85))), ((not ra) and (ante >= 8 and pbx < 0.85))
        rm, res_x, mk = _rr_p(st_x, dev_rounds, ne, be, ra, slot, hsx); pidx, sc_r = [_add_to(synth, sig_to_idx, sr, dc_sig)], sr
        for _ in range(max(0, (_count_rolls(rm, int(st_x.free_rerolls), int(st_x.reroll_cost), res_x, mk) if (ne or be or is_a8_boss or (dev_rounds > 0 and jx < 0.85 and rc > 0)) else 0) - 1)): sc_r = _step_rr(sc_r, hf); pidx.append(_add_to(synth, sig_to_idx, sc_r, dc_sig))
        r_rows, dr_r = _sample_refresh_rows(sr, r_draws, synth, sig_to_idx, ((1.0, pidx[0]),), ctx, dc_sig, dev_rounds, sc_sb, emerg, draws_ovr=dov); return (scr and not _boss_rr_feasible(sr, slot, hsx), pidx, r_rows, not hf and not st_x.has_joker("j_vagabond")), dr_r
    for pos, b in enumerate(state.shop_boosters, start=1):
        if not is_legal_payment(state, b.cost): continue
        lrr, ch, rows_b, draws_b = _plan_pack(state, b, b_draws, stay_can_rr, True); crn_b[b.key] = draws_b; b_plans.append((b, _idx1(b, pos), lrr, ch, rows_b))
    rr_plan, rr_draws0 = _plan_rr(state, j_stay, j_fight_stay, p_next_stay, p_boss_stay, hs_stay, stay_can_rr, True) if allow_reroll else (None, None); r_plans = []
    for cand, s1, j1_v, jf1, pn1, pb1, hs1, ar1, blist1, ov1, base_anc in shelf_roots:
        s1_idx, scr1, dv1, rb_plans = (0 if base_anc else _add_to(synth, sig_to_idx, s1, dc_sig)), _boss_rr_feasible(s1, slot, hs1), set(s1.vouchers) - v0_set, []
        for b1 in blist1:
            if not is_legal_payment(s1, b1.cost): continue
            reuse_d = crn_b.get(b1.key) if (b1.key in crn_b and not (dv1 & _V_POOL_MOD)) else None
            if fast_caps and reuse_d and len(reuse_d) > 4: sub_d = reuse_d[:4]; sw_d = sum(w for w, _ in sub_d); reuse_d = [(w / sw_d, cs) for w, cs in sub_d]
            lrr1, ch1, rows1, _ = _plan_pack(s1, b1, b_draws, scr1, True, reuse_d); rb_plans.append((lrr1, ch1, rows1))
        reuse_rr = rr_draws0 if (rr_draws0 is not None and not (dv1 & _V_RR_MOD) and _disc_pct(s1) == d0_pct and not (dv1 & {"v_tarot_merchant", "v_tarot_tycoon", "v_planet_merchant", "v_planet_tycoon", "v_magic_trick", "v_illusion"})) else None
        rr1_plan = _plan_rr(s1, j1_v, jf1, pn1, pb1, hs1, scr1, True, reuse_rr)[0] if ar1 else None
        ov_rows = _sample_refresh_rows(s1, len(ov_d), synth, sig_to_idx, ((1.0, s1_idx),), ctx, dc_sig, dev_rounds, True, emerg, draws_ovr=ov_d)[0] if (ov1 and is_legal_payment(s1, 1) and (ov_d := [(w, items[:1]) for w, items in sample_shop_refreshes(s1, n_draws=min(12, r_draws)) if items])) else None
        if rb_plans or rr1_plan is not None or ov_rows is not None: r_plans.append((cand, s1_idx, j1_v, jf1, rb_plans, rr1_plan, ov_rows, base_anc))
    if (not b_plans and rr_plan is None and not r_plans) or len(synth) <= 1: return []
    ns_t = 12 if fast else (32 if hi_ns else 24)
    if clean_a8_rr and not worst_alt: worst_alt = min(_alt_boss_pool(state, cur_boss, cap=None), key=lambda b: ((c := evaluate_combat(sr, n_samples=ns_t, cache=ctx.combat_cache, need_clean=False, sig_cache=dc_sig)).p_next, c.q25_next) if (sr := apply_boss_reroll(state, b)) is not None else (2.0, 0.0)); dc_sig.setdefault("_rr", {})[st_sig] = (p_alt_rr, worst_alt)
    rr_ref = (j_stay, _terminal_j_fight(evaluate_combat(sr0, n_samples=ns_t, cache=ctx.combat_cache, need_clean=False, sig_cache=dc_sig)), worst_alt) if (clean_a8_rr and worst_alt and (sr0 := apply_boss_reroll(state, worst_alt)) is not None) else None
    scores = _score_synth(synth, ctx, dev_rounds, fast, dc_sig, emerg, rr_ref, hi_ns); base_s = scores[0]
    r_m_list = [(ri, rbi, ch1, rows1) for ri, rp in enumerate(r_plans) for rbi, (_, ch1, rows1) in enumerate(rp[4]) if ch1 >= 2]
    r_m_keys, mega_in = {(ri, rbi): len(b_plans) + k for k, (ri, rbi, _, _) in enumerate(r_m_list)}, [(bi, ch, rows) for bi, (_, _, _, ch, rows) in enumerate(b_plans) if ch >= 2] + [(len(b_plans) + k, ch1, rows1) for k, (_, _, ch1, rows1) in enumerate(r_m_list)]
    mega_best = _eval_mega_2nd(mega_in, synth, scores, ctx, dev_rounds, fast, fast_caps, True, dc_sig, emerg, rr_ref, hi_ns, len(b_plans)) if mega_in else {}
    _xf = lambda anc, b_s, v: max(0.0, min(1.0, v)) if rr_ref is not None else _val_xfer(anc, b_s, v)
    out_cands = [_ShopCand(_xf(j_fight_stay if lrr else j_stay, base_s, sum(w * max(mega_best.get((bi, oi), -1.0), max(_br_val(br, scores) for br, _ in picks)) for oi, (w, _, _, picks) in enumerate(rows))), ShopDecision("buy_booster", "boosters", b_idx, f"booster {b.key}"), False, True) for bi, (b, b_idx, lrr, _, rows) in enumerate(b_plans)]
    if rr_plan is not None: j_r = _xf(j_fight_stay if rr_plan[0] else j_stay, base_s, _rr_bellman(synth, rr_plan[1], rr_plan[2], scores, int(state.bankrupt_at), rr_plan[3])); out_cands.append(_ShopCand(j_r, ShopDecision("reroll", reason=f"reroll J={j_r:.4f}"), False, True))
    for ri, (cand, s1_idx, j1_v, jf1, rb_plans, rr1_plan, ov_rows, base_anc) in enumerate(r_plans):
        b1_s, anc_ok, anc_bad = (base_s, j_stay, j_fight_stay) if base_anc else (scores[s1_idx], j1_v, jf1)
        for rbi, (lrr1, _, rows1) in enumerate(rb_plans): mbi = r_m_keys.get((ri, rbi), -1); cand.j_val = max(cand.j_val, _xf(anc_bad if lrr1 else anc_ok, b1_s, sum(w * (mega_best.get((mbi, oi), max(_br_val(br, scores) for br, _ in picks)) if mbi >= 0 else max(_br_val(br, scores) for br, _ in picks)) for oi, (w, _, _, picks) in enumerate(rows1))))
        if rr1_plan is not None: cand.j_val = max(cand.j_val, _xf(anc_bad if rr1_plan[0] else anc_ok, b1_s, _rr_bellman(synth, rr1_plan[1], rr1_plan[2], scores, int(state.bankrupt_at), rr1_plan[3])))
        if ov_rows is not None: cand.j_val = max(cand.j_val, _xf(anc_ok, b1_s, sum(w * max(_br_val(br, scores) for br, _ in row) for w, row in ov_rows)))
    return out_cands
def solve_shop(state: GameState, ctx: Optional[V2SolverContext] = None, shop_actions_taken: int = 0, _cons_only: bool = False) -> ShopDecision:
    """Choose optimal SHOP action via unified Full-Mode 1/2-step search + CRN Pack<->Shelf VOI."""
    ctx = _ensure_ctx(ctx); prot = _sync_shop_cons(state, ctx)
    if shop_actions_taken >= (34 if int(state.ante) == 8 else 24): _reset_shop_ctx(ctx); return ShopDecision(action="next_round", reason="action_cap")
    slot0, _, boss_key, _, _ = next_blind_info(state)
    if not _cons_only:
        for pos, j in enumerate(state.jokers, start=1):
            if j.debuff and not j.eternal and j.can_sell and not j.hidden and not ((j.key == "j_chaos" and int(state.free_rerolls) > 0) or boss_key == "bl_final_leaf"): return ShopDecision(action="sell_joker", index=_idx1(j, pos), reason=f"sell debuffed {j.key}")
    dev_rounds, n_eff, bought_keys = remaining_horizon(state)[0], _n_eff_for_base(state, ctx), (set(state.raw.get("_shop_bought_keys") or ()) if isinstance(state.raw, dict) else set())
    has_campfire, rr_c, has_flash, has_pk = state.has_joker("j_campfire"), (0 if int(state.free_rerolls) > 0 else int(state.reroll_cost)), state.has_joker("j_flash"), _has_active_perkeo(state)
    has_r_invis, check_pk, rr_need = any(not j.debuff and j.key == "j_invisible" and int((j.ability or {}).get("invis_rounds", 0) or 0) >= int((j.ability or {}).get("extra", 2) or 2) for j in state.jokers), (has_pk or any(it.key == "j_perkeo" for it in state.shop_jokers)), (rr_c if (rr_c == 0 or state.has_joker("j_astronomer") or has_flash) else rr_c + 1)
    can_rr_base = is_legal_payment(state, rr_c) and is_legal_payment(state, rr_need)
    min_u = min(u) if (u := [it.cost for it in (*state.shop_jokers, *state.shop_vouchers, *state.shop_boosters) if not is_legal_payment(state, it.cost)] + ([rr_need] if not can_rr_base else [])) else None
    dc_sig, step1 = {}, _shelf_actions(state, True, bought_keys, has_campfire); s0_sig = _state_sig(state, dc_sig); flat1, s1_map = [state], {s0_sig: 0}
    p0_br = _add_br(flat1, s1_map, apply_perkeo_shop_exit(state), dc_sig) if (has_pk and state.consumables) else ((1.0, 0),)
    s1_brs = [_add_br(flat1, s1_map, _exit_brs(brs, check_pk), dc_sig, _spawn_n(state, dec.reason[4:]) if (dec and dec.reason.startswith("use ")) else (_spawn_n(state, dec.buy_after_sell_key, -1) if (dec and dec.buy_after_sell_key and getattr(dec, "buy_after_sell_use", False)) else -1)) for brs, dec, _, _ in step1]
    n_c0, lp, ph = len(state.consumables), state.last_tarot_planet, infer_primary_hand(state)[0]
    weak_lp, has_tp_src = ((not lp) or (lp == "c_fool") or (lp not in _FOOL_STRONG_LAST and PLANET_HAND_MAP.get(lp) != ph)), (any(it.set in ("Tarot", "Planet") and it.key != "c_fool" and is_legal_payment(state, it.cost) for it in state.shop_jokers) or any(("arcana" in k or "celestial" in k) and is_legal_payment(state, b.cost) for b in state.shop_boosters for k in (f"{b.key} {b.name}".lower(),)))
    has_obs_shop, can_rr_b0, cons_specs = ((not state.has_voucher("v_observatory")) and any(v.key == "v_observatory" and is_legal_payment(state, v.cost) for v in state.shop_vouchers)), _boss_rr_feasible(state, slot0, 1.5), []
    for ci, c in enumerate(state.consumables):
        idx_c, nxt_s = _idx1(c, ci + 1), apply_sell_consumable(state, ci); unl_rr_b = (not can_rr_b0) and nxt_s is not None and _boss_rr_feasible(nxt_s, slot0, 1.5)
        fool_hold = c.key == "c_fool" and int(state.ante) < 8 and (((not lp or lp == "c_fool") and (n_c0 < int(state.consumable_slots) or has_tp_src)) or (weak_lp and has_tp_src))
        pv_br = _add_br(flat1, s1_map, expand_hand_preview_branches(_pop_consumable(state, ci)[1], c.key, c.set, in_pack=False), dc_sig) if (c.key in _HAND_ONLY_KEYS and c.key not in ("c_justice", "c_chariot", "c_immolate") and not has_pk) else ()
        if (not fool_hold) and not (c.set == "Planet" and PLANET_HAND_MAP.get(c.key) == ph and has_obs_shop) and int(c.min_highlighted or 0) == 0 and int(c.max_highlighted or 0) == 0 and c.key not in _HAND_ONLY_KEYS and (nxt_u := apply_use_held_consumable(state, ci)) is not None:
            ubrs, hh_i = _cons_eval_branches(state, c.key, nxt_u, max(0, len(nxt_u.consumables) - (n_c0 - 1))), -1
            if c.key == "c_hermit" and int(state.money) < 18 and dev_rounds > 0 and not state.has_joker("j_vagabond") and not has_pk: s_hh = copy.copy(nxt_u); s_hh.money = int(state.money) + min(20, max(0, int(state.money) + max(4, _blind_win_payout(state, slot0, 1.5)))); hh_i = _add_to(flat1, s1_map, s_hh, dc_sig)
            cons_specs.append(("use", _add_br(flat1, s1_map, _exit_brs(ubrs, has_pk), dc_sig, _spawn_n(state, c.key)), ShopDecision("use_consumable", "", idx_c, f"use {c.key}"), nxt_u if len(ubrs) == 1 else None, (), hh_i, False, c.key in ("c_ankh", "c_hex")))
        if (not has_campfire) and (not unl_rr_b) and (c.key in _HAND_ONLY_KEYS) and prot.get(c.key, 0) > 0: prot[c.key] -= 1
        elif nxt_s is not None: cons_specs.append(("sell", _add_br(flat1, s1_map, _exit_brs([(1.0, nxt_s)], has_pk), dc_sig), ShopDecision("sell_consumable", "", idx_c, f"sell {c.key}{' unlock boss_reroll' if unl_rr_b else ''}"), nxt_s, pv_br, -1, (fool_hold and not unl_rr_b) or (c.key == "c_hermit" and int(state.money) < 20 and dev_rounds > 0 and not has_campfire and not unl_rr_b), False))
    s1_full, s1_fights, s1_combats = _eval_j_full_batch(flat1, ctx, n_eff, sig_cache=dc_sig, shop_batch=True); s1_pe = _eff_p(flat1, s1_full, s1_combats, dc_sig)
    j_stay, j_fight_stay, p_n0, p_b0, hs0 = _br_val(p0_br, s1_full), _br_val(p0_br, s1_fights), float(s1_combats[0].p_next), float(s1_combats[0].p_boss), float(s1_combats[0].hands_saved)
    tc_a8, cands1, c1_meta, item_by_idx = (dev_rounds == 0 and p_n0 < 0.99 and not (state.has_joker("j_bull") or state.has_joker("j_bootstraps"))), [], {}, {_idx1(it, pos): it for pos, it in enumerate(state.shop_jokers, 1)}
    def _rec_m(cand: _ShopCand, br_i: Sequence[Tuple[Any, ...]], j1_v: float) -> None:
        if len(br_i) == 1: i1 = br_i[0][1]; c1_meta[id(cand)] = (j1_v, s1_fights[i1], float(s1_combats[i1].p_next), float(s1_combats[i1].p_boss), s1_pe[i1], float(s1_combats[i1].q25_next), float(s1_combats[i1].hands_saved))
    for (brs, dec, non_p, exp), br_i in zip(step1, s1_brs):
        j1_v = _ha_val([(t[0], s1_full[t[1]], s1_pe[t[1]]) for t in br_i], s1_pe[0]) if (dec.reason in ("use c_ankh", "use c_hex") or dec.buy_after_sell_key in ("c_ankh", "c_hex")) else _br_val(br_i, s1_full)
        is_prev = dec.reason.startswith("hold ") and (hk := dec.reason[5:]) in _HAND_ONLY_KEYS and hk not in ("c_justice", "c_chariot", "c_immolate") and not state.has_joker("j_perkeo")
        cand = _ShopCand(j1_v, dec, non_p, exp, (apply_hold_consumable(state, item_by_idx[dec.index]) if (has_campfire and dec.index in item_by_idx) else None) if is_prev else (brs[0][1] if len(brs) == 1 else None)); cands1.append(cand); _rec_m(cand, br_i, j1_v)
    for kind_c, br_i, dec, st_c, pv_br, hh_i, unl_only, is_ha_c in cons_specs:
        j1_v = (_ha_val([(t[0], s1_full[t[1]], s1_pe[t[1]]) for t in br_i], s1_pe[0]) if is_ha_c else _br_val(br_i, s1_full)) + (sum(t[0] * (1e-4 * math.log1p(max(0, int(flat1[t[1]].money) - int(state.money))) if int(flat1[t[1]].money) > int(state.money) else 0.0) for t in br_i) if (tc_a8 and kind_c == "use") else 0.0)
        cand = _ShopCand(j1_v, dec, False, kind_c == "use", st_c, hold_pen=max(0.0, (_br_val(pv_br, s1_full) - j_stay) if pv_br else ((0.92 * s1_full[hh_i] + 0.08 * j_stay - j_stay) if hh_i >= 0 else 0.0)), unlock_floor=(j1_v if unl_only else -1.0)); cands1.append(cand); _rec_m(cand, br_i, j1_v)
    top_all, fast_caps = sorted(cands1, key=lambda c: c.j_val - c.hold_pen, reverse=True), (os.environ.get("BALATRO_AI_FAST_SIM") == "1" and dev_rounds > 0)
    if (len(state.shop_jokers) + len(state.shop_vouchers) >= 2 or has_campfire or has_r_invis or bool(state.consumables) or any(not is_legal_payment(state, it.cost) for it in (*state.shop_jokers, *state.shop_vouchers))) and cands1:
        sb_all = [c for c in top_all if c.decision.action == "sell_joker" and not c.decision.buy_after_sell_key and c.state is not None and (has_campfire or has_r_invis or (min_u is not None and is_legal_payment(c.state, min_u)))]
        sell_boost = list(sb_all[:2] if has_r_invis else sb_all[:1]) + ([mx] if len(sb_all) > 1 and (mx := max(sb_all[1:], key=lambda c: (int(c.state.money), c.j_val))) not in sb_all[:(2 if has_r_invis else 1)] else [])
        sell_boost.extend(sv for vc in sorted({v.cost for v in state.shop_vouchers if not is_legal_payment(state, v.cost)}) if (sv := max((c for c in sb_all if is_legal_payment(c.state, vc)), key=lambda c: c.j_val, default=None)) is not None and sv not in sell_boost)
        cons_pin = [c for c in top_all if c.state is not None and ((c.decision.action == "sell_consumable" and (has_campfire or n_c0 >= int(state.consumable_slots) or (min_u is not None and is_legal_payment(c.state, min_u)))) or (c.decision.action == "use_consumable" and (int(c.state.money) > int(state.money) or len(state.consumables) >= 2)))]
        spec_pin = [c for c in top_all if c.state is not None and (c.decision.reason in ("voucher v_clearance_sale", "voucher v_liquidation", "use c_hermit", "use c_temperance") or (has_campfire and c.decision.action == "buy_joker" and (c.decision.reason.startswith("hold ") or (c.decision.index in item_by_idx and int(item_by_idx[c.decision.index].cost) <= 2))))]
        pin, pin_seen = [], set(); [pin_seen.add(id(c_p)) or pin.append(c_p) for c_p in sell_boost + cons_pin + spec_pin if id(c_p) not in pin_seen]
        rest = [c for c in top_all if c.state is not None and id(c) not in pin_seen and (c.decision.action != "sell_joker" or bool(c.decision.buy_after_sell_key)) and not (fast_caps and c.decision.reason.startswith(("hold ", "buy card ")))] if (len(state.shop_jokers) + len(state.shop_vouchers) >= 2 or has_campfire or bool(state.consumables)) else []
        expand_pool, known_sig_jp, u2_states, u2_sig, u2_plans = pin + rest[:max(0, (5 if os.environ.get("BALATRO_AI_FAST_SIM") == "1" else 8) - len(pin))], {sig: (s1_full[i], s1_pe[i]) for sig, i in s1_map.items()}, [], {}, []
        for c1 in expand_pool:
            jb_flip = c1.decision.action == "buy_joker" and len(c1.state.jokers) > len(state.jokers) and (c1.state.jokers[-1].rental or c1.state.jokers[-1].key == "j_diet_cola" or (has_campfire and int(c1.state.jokers[-1].cost) <= 2))
            s2_bk = (bought_keys | {j.key for j in state.jokers if not j.rental and j.key != "j_diet_cola"}) if (jb_flip and not has_campfire and not has_r_invis) else bought_keys
            for s2_brs, s2_dec, s2_np, _ in _shelf_actions(c1.state, has_campfire or has_r_invis or jb_flip, s2_bk, has_campfire, False):
                ex2 = _exit_brs(s2_brs, check_pk)
                if len(ex2) == 1 and (sig := _state_sig(ex2[0][1], dc_sig)) in known_sig_jp:
                    if c1.decision.action not in ("sell_joker", "sell_consumable") or c1.decision.buy_after_sell_key: c1.j_val = max(c1.j_val, known_sig_jp[sig][0])
                    continue
                u2_plans.append((c1, c1_meta.get(id(c1), (0.0, 0.0, 0.0, 0.0, s1_pe[0], 0.0, 0.0))[4], s2_dec is not None, s2_np, s2_brs[0][1] if len(s2_brs) == 1 else None, [(w, True, known_sig_jp[sig]) if (sig := _state_sig(sb, dc_sig)) in known_sig_jp else (w, False, _add_to(u2_states, u2_sig, sb, dc_sig)) for w, sb in ex2]))
        if u2_states:
            top_u2 = sorted(range(len(u2_states)), key=lambda idx: float(f_u2[idx]), reverse=True)[:u2_cap] if (dev_rounds > 0 and len(u2_states) > (u2_cap := 4 if fast_caps else 20) and (f_u2 := _m_fast(ctx, u2_states, dc_sig)) is not None) else list(range(len(u2_states)))
            u2_sel = [u2_states[idx] for idx in top_u2]; u2_f, _, u2_c = _eval_j_full_batch(u2_sel, ctx, min(10, n_eff) if fast_caps else n_eff, sig_cache=dc_sig, shop_batch=True); jp2_map, cl_best = dict(zip(top_u2, zip(u2_f, _eff_p(u2_sel, u2_f, u2_c, dc_sig)))), {}
            for c1, p_c1, is_ha, s2_np, s2_raw, refs in u2_plans:
                if all(is_k or (v in jp2_map) for _, is_k, v in refs):
                    wjp = [(w, *(v if is_k else jp2_map[v])) for w, is_k, v in refs]; v2 = _ha_val(wjp, p_c1) if is_ha else sum(w * j for w, j, _ in wjp)
                    if v2 > c1.j_val: c1.j_val = v2; c1.non_persistent = c1.non_persistent or (s2_np and c1.decision.action == "sell_consumable")
                    if s2_raw is not None and c1.decision.reason in ("voucher v_clearance_sale", "voucher v_liquidation") and len(state.shop_jokers) >= 2 and v2 > cl_best.get(id(c1), (-1.0, c1, s2_raw))[0]: cl_best[id(c1)] = (v2, c1, s2_raw)
            if cl_best:
                u3_st, u3_m, u3_p = [], {}, []
                for _, c1, s2_raw in cl_best.values(): u3_p.extend((c1, _add_br(u3_st, u3_m, _exit_brs(s3_brs, check_pk), dc_sig)) for s3_brs, _, _, _ in _shelf_actions(s2_raw, False, bought_keys, has_campfire, False))
                if u3_st: u3_f = _eval_j_full_batch(u3_st, ctx, min(10, n_eff) if fast_caps else n_eff, sig_cache=dc_sig, shop_batch=True)[0]; [setattr(c1, "j_val", max(c1.j_val, _br_val(br3, u3_f))) for c1, br3 in u3_p]
    def _k_of(s: GameState, j1: float, jf: float, pn: float, pb: float, hs: float = 0.0) -> int: ra = _boss_rr_feasible(s, slot0, hs) and j1 > min(jf + 0.02, max(jf + 1e-4, jf * 1.25)); rm, r0, mk = _rr_p(s, dev_rounds, (not ra) and ((dev_rounds == 0 and pn < 0.98) or (dev_rounds > 0 and pn < 0.85)), (not ra) and (int(s.ante) >= 8 and pb < 0.85), ra, slot0, hs); return _count_rolls(rm, int(s.free_rerolls), int(s.reroll_cost), r0, mk)
    k0, eps = _k_of(state, j_stay, j_fight_stay, p_n0, p_b0, hs0), _eps(j_stay, dev_rounds == 0 and p_n0 < 0.995 and j_stay < 0.995); rr_sup = j_stay + max(eps, 2e-5); allow_rr0 = not any(c.non_persistent and (c.j_val - c.hold_pen) > rr_sup for c in cands1); roots, root_seen, a8_rr_roots = [], set(), []
    def _add_root(c: _ShopCand, s1: GameState, ar: bool, bl: Sequence[ShopItem], ov: bool = False, ba: bool = False) -> None:
        if id(c) not in root_seen: root_seen.add(id(c)); m = c1_meta.get(id(c), (c.j_val, c.j_val, p_n0, p_b0, s1_pe[0], 0.0, hs0)); roots.append((c, s1, m[0], m[1], m[2], m[3], m[6], ar, list(bl), ov, ba))
    for c in top_all:
        if c.state is None: continue
        r_c, dec_c = c.decision.reason, c.decision
        if dec_c.action == "buy_joker" and len(c.state.jokers) > len(state.jokers) and (lj := c.state.jokers[-1]).rental and not lj.eternal and int(lj.sell_cost) >= int(lj.cost):
            if lj.key == "j_chaos": sc_ch = copy.copy(state); sc_ch.free_rerolls = int(state.free_rerolls) + 1; ((rr0 := dc_sig.get("_rr", {}).get(s0_sig)) is not None and dc_sig["_rr"].__setitem__(_state_sig(sc_ch, dc_sig), rr0)); _add_root(c, sc_ch, True, (), False, True)
            elif lj.key == "j_astronomer" and (free_b := [b1 for b0, b1 in zip(state.shop_boosters, c.state.shop_boosters) if b0.cost > 0 and b1.cost == 0]): sc_as = copy.copy(state); sc_as.shop_boosters = free_b; _add_root(c, sc_as, False, free_b, False, True)
        elif r_c in ("use c_hermit", "use c_temperance") and int(c.state.money) > int(state.money):
            ar_c = allow_rr0 or not any(o is not c and (o.decision.area, o.decision.index) != (dec_c.area, dec_c.index) and o.non_persistent and (o.j_val - o.hold_pen) > rr_sup for o in cands1)
            if dev_rounds == 0 and not state.shop_boosters: a8_rr_roots.append((c, c.state, ar_c))
            elif c.state.shop_boosters or _k_of(c.state, *c1_meta.get(id(c), (c.j_val, c.j_val, p_n0, p_b0, 0.0, 0.0, hs0))[:4], hs0) > k0 or (not can_rr_base and is_legal_payment(c.state, rr_need)) or dev_rounds == 0: _add_root(c, c.state, ar_c, c.state.shop_boosters)
        elif r_c.startswith("voucher ") and (vk := r_c[8:]) in _V_PACK_SPEC and not (vk in ("v_hone", "v_glow_up") and dev_rounds == 0):
            ov_f, ar_v = (vk in ("v_overstock_norm", "v_overstock_plus")), (False if vk in ("v_telescope", "v_omen_globe", "v_antimatter", "v_crystal_ball") else allow_rr0)
            bl_v = [b for b in c.state.shop_boosters if (vk != "v_telescope" or "celestial" in f"{b.name} {b.key}".lower()) and (vk != "v_omen_globe" or "arcana" in f"{b.name} {b.key}".lower()) and (vk not in ("v_hone", "v_glow_up") or "buffoon" in f"{b.name} {b.key}".lower() or "standard" in f"{b.name} {b.key}".lower())]
            if bl_v or ov_f or (ar_v and is_legal_payment(c.state, 0 if int(c.state.free_rerolls) > 0 else int(c.state.reroll_cost))): _add_root(c, c.state, ar_v, bl_v, ov_f)
    sb_cands = [c for c in cands1 if c.decision.action == "sell_joker" and not c.decision.buy_after_sell_key and c.state is not None]
    if min_u is not None and sb_cands and not _cons_only:
        for bc in sorted({b.cost for b in state.shop_boosters if not is_legal_payment(state, b.cost)}):
            if (sc_b := max((c for c in sb_cands if is_legal_payment(c.state, bc)), key=lambda c: (c1_meta.get(id(c), (c.j_val,))[0], int(c.state.money)), default=None)) is not None: _add_root(sc_b, sc_b.state, allow_rr0 or not can_rr_base, [b for b in state.shop_boosters if is_legal_payment(sc_b.state, b.cost)])
        if (not can_rr_base) and (sc_r := max((c for c in sb_cands if is_legal_payment(c.state, rr_need)), key=lambda c: (c1_meta.get(id(c), (c.j_val,))[0], int(c.state.money)), default=None)) is not None: _add_root(sc_r, sc_r.state, True, [b for b in state.shop_boosters if is_legal_payment(sc_r.state, b.cost)])
    for c in cands1:
        if c.decision.action == "sell_consumable" and c.state is not None and id(c) not in root_seen and ((unl_b := [b for b in state.shop_boosters if not is_legal_payment(state, b.cost) and is_legal_payment(c.state, b.cost)]) or (unl_rr := rr_c > 0 and (not can_rr_base) and is_legal_payment(c.state, rr_need))): _add_root(c, c.state, rr_c > 0 and (not can_rr_base) and is_legal_payment(c.state, rr_need), unl_b)
    if (not _cons_only) and allow_rr0 and dev_rounds == 0 and p_n0 < 0.98 and sb_cands and (sb_t := max((c for c in sb_cands if id(c) not in root_seen and (m := c1_meta.get(id(c))) is not None and m[2] >= p_n0 - 0.01 and m[0] >= j_stay - 0.01 and (p_n0 >= 0.02 or m[5] >= 0.98 * float(s1_combats[0].q25_next)) and _k_of(c.state, *m[:4], m[6]) > k0), key=lambda c: (c1_meta[id(c)][0], int(c.state.money)), default=None)) is not None: a8_rr_roots.append((sb_t, sb_t.state, True))
    for c_a8, s_a8, ar_a8 in a8_rr_roots: m = c1_meta.get(id(c_a8), (c_a8.j_val, c_a8.j_val, p_n0, p_b0, 0.0, 0.0, hs0)); c_a8.j_val = max(c_a8.j_val, max((bc.j_val for bc in _eval_boosters_and_reroll(s_a8, ctx, dev_rounds, m[0], m[1], dc_sig, allow_reroll=ar_a8, p_next_stay=m[2], p_boss_stay=m[3], hs_stay=m[6])), default=0.0))
    br_cands = _eval_boosters_and_reroll(state, ctx, dev_rounds, j_stay, j_fight_stay, dc_sig, allow_reroll=(allow_rr0 and not _cons_only), p_next_stay=p_n0, p_boss_stay=p_b0, hs_stay=hs0, shelf_roots=roots) if (not _cons_only or roots) else []
    if (not _cons_only) and ctx.early_perturb_prob > 0.0 and ctx.temperature > 0.0 and ctx.rng is not None and int(state.ante) <= 4 and shop_actions_taken == 0 and p_n0 >= 0.90 and ctx.rng.random() < ctx.early_perturb_prob: return ctx.rng.choice([c.decision for c in br_cands if c.decision.action == "buy_booster" and c.j_val >= j_stay - max(0.12, ctx.explore_margin)] + [ShopDecision("next_round", reason=f"early_perturb hold J={j_stay:.4f}")])
    for c in cands1: c.j_val = -1.0 if (c.unlock_floor >= 0.0 and c.j_val <= c.unlock_floor + _eps(c.unlock_floor, dev_rounds == 0 and p_n0 < 0.995 and j_stay < 0.995)) else (c.j_val - c.hold_pen)
    pos_cands = [c for c in (cands1 if _cons_only else cands1 + br_cands) if c.j_val > j_stay + eps and ((not _cons_only) or c.decision.action in ("use_consumable", "sell_consumable"))]
    if not _cons_only:
        if any(c.non_persistent and c.j_val > rr_sup for c in pos_cands): pos_cands = [c for c in pos_cands if c.decision.action != "reroll"]
        if int(state.free_rerolls) > 0 and any(c.non_persistent or c.decision.action == "reroll" for c in pos_cands): pos_cands = [c for c in pos_cands if not (c.decision.action == "sell_joker" and not c.decision.buy_after_sell_key and c.decision.reason.endswith(" j_chaos"))]
        if any((c.decision.action == "buy_booster" and any(_idx1(b, bi) == c.decision.index and b.cost == 0 and "celestial" in f"{b.name} {b.key}".lower() for bi, b in enumerate(state.shop_boosters, 1))) or (c.decision.action in ("buy_joker", "buy_and_use") and any(_idx1(it, ii) == c.decision.index and it.set == "Planet" and it.cost == 0 for ii, it in enumerate(state.shop_jokers, 1))) for c in pos_cands): pos_cands = [c for c in pos_cands if not (c.decision.action == "sell_joker" and not c.decision.buy_after_sell_key and c.decision.reason.endswith(" j_astronomer"))]
    if not pos_cands: (None if _cons_only else _reset_shop_ctx(ctx)); return ShopDecision(action="next_round", reason=f"stay J={j_stay:.4f}")
    chosen = _boltzmann_pick([(c.j_val, c.decision, c.allow_explore) for c in pos_cands] + ([(j_stay, ShopDecision("next_round", reason=f"stay J={j_stay:.4f}"), True)] if (not _cons_only and ctx.temperature > 0.0 and ctx.rng is not None) else []), ctx)
    if not _cons_only:
        if chosen.action == "buy_joker" and chosen.reason.startswith("hold ") and (hk := chosen.reason[5:]) in _HAND_ONLY_KEYS: ctx._shop_bought_cons[hk] = ctx._shop_bought_cons.get(hk, 0) + 1
        elif chosen.action == "buy_booster": ctx._shop_id, ctx._shop_rem_boosters, ctx._shop_rem_jokers, ctx._shop_rem_vouchers = _shop_sid(state), tuple(b for bi, b in enumerate(state.shop_boosters, 1) if _idx1(b, bi) != chosen.index), tuple(state.shop_jokers), tuple(state.shop_vouchers)
        elif chosen.action == "next_round": _reset_shop_ctx(ctx)
    return chosen
def decide_shop_consumable(state: GameState, ctx: Optional[V2SolverContext] = None) -> Optional[ConsumableAction]:
    """Use (targetless only) or sell a held consumable in SHOP if strictly better than holding."""
    return None if (not state.consumables or (d := solve_shop(state, ctx=ctx, shop_actions_taken=0, _cons_only=True)).action not in ("use_consumable", "sell_consumable")) else ConsumableAction("use" if d.action == "use_consumable" else "sell", d.index, reason=d.reason)
def solve_pack(state: GameState, ctx: Optional[V2SolverContext] = None) -> ConsumableAction:
    """Choose optimal Booster Pack action (skip, pick-1/pick-2 joint, swap/multi-sell, cash-unlock cont)."""
    ctx, full_slots, sc, dev_r0 = _ensure_ctx(ctx), len(state.jokers) >= int(state.joker_slots), {}, remaining_horizon(state)[0]
    non_et = [i for i, j in enumerate(state.jokers) if not j.eternal and j.can_sell]; sold_b, flat, sig_m = (_sold_bases(state) if (full_slots or (non_et and any(c.get("key") in ("c_ankh", "c_hex") for c in state.pack_cards))) else []), [], {}
    entries: List[Tuple[List[Tuple[Tuple[Tuple[Any, ...], ...], bool, Optional[Tuple[Any, Any]]]], ConsumableAction, bool]] = [([(_add_br(flat, sig_m, [(1.0, apply_pack_skip(state))], sc), False, None)], ConsumableAction("pack_skip", reason="pack skip"), True)]
    is_mega, sb_top2 = int(state.pack_choices_left) >= 2, (_screen_swap_bases(state, ctx, sold_b, 2, sc, dev_r0 <= 0) if len(sold_b) > 2 else sold_b)
    for pos, card in enumerate(state.pack_cards, start=1):
        cset, ckey = str(card.get("set") or ""), str(card.get("key") or ""); is_j_full, is_ha = (cset == "Joker" and full_slots and card.get("edition") != "negative"), (ckey in ("c_ankh", "c_hex"))
        if is_j_full or (ckey in ("c_soul", "c_wraith", "c_judgement", "c_ankh") and full_slots) or (is_ha and len(state.jokers) >= 2):
            c_sw = {**card, "can_select": True} if ckey in ("c_soul", "c_wraith", "c_judgement", "c_ankh") else card
            for vi, bs in sold_b:
                if (sp := apply_pack_card(bs, c_sw, None)[0]) is not None:
                    vj = state.jokers[vi]; br_sw = [(_add_br(flat, sig_m, [(1.0, sp)] if cset == "Joker" else _cons_eval_branches(bs, ckey, sp, max(0, len(sp.consumables) - len(bs.consumables))), sc, _spawn_n(bs, ckey)), is_ha, None)]
                    if is_mega and cset == "Joker" and any(vi == tv for tv, _ in sb_top2):
                        sb1 = _screen_swap_bases(sp, ctx, sb_r1, 2, sc, dev_r0 <= 0) if (len(sb_r1 := _sold_bases(sp)) > 2) else sb_r1
                        br_sw.extend((_add_br(flat, sig_m, [(1.0, sp2)], sc), False, None) for c2 in state.pack_cards if c2 is not card and c2.get("set") == "Joker" for _, bs2 in ([(-1, sp)] if (len(sp.jokers) < int(sp.joker_slots) or c2.get("edition") == "negative") else sb1) if (sp2 := apply_pack_card(bs2, c2, None)[0]) is not None)
                    entries.append((br_sw, ConsumableAction("sell_joker", _idx1(vj, vi + 1), reason=f"pack swap {vj.key}->{ckey}"), bool(vj.debuff or vj.rental or vj.key == "j_diet_cola")))
            if is_ha and len(non_et) >= 2:
                for ki, kj in enumerate(state.jokers):
                    if (ckey == "c_hex" and kj.edition is not None) or not (others := [oi for oi in non_et if oi != ki]): continue
                    s_solo = state
                    for oi in sorted(others, reverse=True):
                        if (s_solo := apply_sell_joker(s_solo, oi)) is None: break
                    if s_solo is not None and not (ckey == "c_ankh" and (int(s_solo.joker_slots) <= 1 or len(s_solo.jokers) >= int(s_solo.joker_slots))) and (sp_s := apply_pack_card(s_solo, {**card, "can_select": True}, None)[0]) is not None: wi = min(others, key=lambda oi: (not (state.jokers[oi].debuff or state.jokers[oi].rental or state.jokers[oi].key == "j_diet_cola"), int(state.jokers[oi].rarity or 1), int(state.jokers[oi].sell_cost))); entries.append(([(_add_br(flat, sig_m, _cons_eval_branches(s_solo, ckey, sp_s, 0), sc), True, None)], ConsumableAction("sell_joker", _idx1(state.jokers[wi], wi + 1), reason=f"pack prep {state.jokers[wi].key}->{ckey}"), False))
        if not is_j_full and not (ckey == "c_ankh" and full_slots) and card.get("can_select", True) is not False and (res := apply_pack_card(state, card, None))[0] is not None:
            s1, real_c1 = res[0], len(res[0].consumables); raw1 = _cons_eval_branches(state, ckey, s1, max(0, real_c1 - len(state.consumables))); br1 = _add_br(flat, sig_m, raw1, sc, _spawn_n(state, ckey)); brs = [(br1, is_ha, None)]
            if is_mega:
                if s1.has_joker("j_red_card"): brs.append((_add_br(flat, sig_m, [(w1, apply_pack_skip(st1)) for w1, st1 in raw1], sc), is_ha, None))
                sub1 = raw1 if len(raw1) <= 6 else [(w / sw, st) for sub in ([raw1[(k * len(raw1)) // 6] for k in range(6)],) for sw in (sum(x[0] for x in sub),) for w, st in sub]; sub_ref = _add_br(flat, sig_m, sub1, sc, -1) if len(raw1) > 6 else None
                sb1_j = (_screen_swap_bases(s1, ctx, sb_r1, 2, sc, dev_r0 <= 0) if len(sb_r1 := _sold_bases(s1)) > 2 else sb_r1) if (cset == "Joker" and len(s1.jokers) >= int(s1.joker_slots)) else ()
                for c2 in state.pack_cards:
                    if c2 is card: continue
                    ck2, cs2 = str(c2.get("key") or ""), str(c2.get("set") or "")
                    if ck2 in ("c_fool", "c_emperor", "c_high_priestess") and real_c1 >= int(s1.consumable_slots): continue
                    if cs2 == "Joker" and len(s1.jokers) >= int(s1.joker_slots) and c2.get("edition") != "negative": brs.extend((_add_br(flat, sig_m, [(1.0, sp2)], sc), False, None) for _, bs2 in sb1_j if (sp2 := apply_pack_card(bs2, c2, None)[0]) is not None); continue
                    c2e = {**c2, "can_select": True} if ((not c2.get("can_select", True)) and ((ck2 == "c_fool" and s1.last_tarot_planet and s1.last_tarot_planet != "c_fool") or (ck2 in ("c_soul", "c_wraith", "c_judgement", "c_ankh") and len(s1.jokers) < int(s1.joker_slots)) or (ck2 == "c_hex" and any(j.edition is None for j in s1.jokers)))) else c2
                    if c2e.get("can_select", True) is False: continue
                    if (b2 := [(w1 * w2, st2) for w1, st1 in sub1 for s2 in (apply_pack_card(st1, c2e, None)[0],) for w2, st2 in ((_cons_eval_branches(st1, ck2, s2, max(0, len(s2.consumables) - len(st1.consumables))) if (len(sub1) == 1 or (ck2 == "c_immolate" and len(sub1) <= 3)) else [(1.0, s2)]) if s2 is not None else [(1.0, st1)])]): brs.append((_add_br(flat, sig_m, b2, sc, _spawn_n(s1, ck2) if len(sub1) == 1 else -1), is_ha or ck2 in ("c_ankh", "c_hex"), (br1, sub_ref) if sub_ref is not None else None))
            entries.append((brs, ConsumableAction("pack_select", int(card.get("index") or pos), res[1] or None, f"pick {ckey or card.get('rank')}"), True))
    jv, jf, p_combs = _eval_j_full_batch(flat, ctx, _n_eff_for_base(state, ctx), sig_cache=sc); dev_r, m0 = remaining_horizon(state)[0], int(state.money)
    in_shop_pk, rem_b = ctx._shop_id in (_shop_sid(state), (int(state.ante), int(state.round))), ctx._shop_rem_boosters
    if in_shop_pk and any(int(s.money) != m0 for s in flat) and (dev_r == 0 or float(p_combs[0].p_next) < 0.85 or any(not is_legal_payment(state, b.cost) and is_legal_payment(s, b.cost) for b in rem_b for s in flat)):
        ck_of, elig_ck, ck_gain = [(int(s.money), tuple((j.key, j.edition, j.debuff, int(j.sell_cost)) for j in s.jokers), tuple(c.key for c in s.consumables), int(s.free_rerolls), int(s.joker_slots)) for s in flat], {}, {}
        for i, s in enumerate(flat):
            if (i == 0 or is_legal_payment(s, 0 if int(s.free_rerolls) > 0 else int(s.reroll_cost)) or any(is_legal_payment(s, b.cost) for b in rem_b)) and (ck_of[i] not in elig_ck or jv[i] > jv[elig_ck[ck_of[i]]]): elig_ck[ck_of[i]] = i
        oth = [ri for ck, ri in elig_ck.items() if ck != ck_of[0]]
        for ri in [0] + list(dict.fromkeys(([max(oth, key=lambda ri: (int(flat[ri].money), jv[ri]))] if oth else []) + sorted(oth, key=lambda ri: (jv[ri], int(flat[ri].money)), reverse=True)))[:3]:
            sp = copy.copy(flat[ri]); sp.state_name, sp.shop_jokers, sp.shop_boosters, sp.pack_cards, sp.pack_choices_left = "SHOP", [], list(rem_b), [], 0; ck_gain[ck_of[ri]] = (jv[ri], max(0.0, max((bc.j_val for bc in _eval_boosters_and_reroll(sp, ctx, dev_r, jv[ri], jf[ri], sc, p_next_stay=float(p_combs[ri].p_next), p_boss_stay=float(p_combs[ri].p_boss))), default=0.0) - jv[ri]))
        jv = [max(jv[i], min(1.0, jv[i] + dg * (1.0 - jv[i]) / max(1e-4, 1.0 - ck_gain[ck][0]))) if (ck in ck_gain and (dg := ck_gain[ck][1]) > 0.0) else jv[i] for i, ck in enumerate(ck_of)]
    p_eff, tc = _eff_p(flat, jv, p_combs, sc), (dev_r == 0 and float(p_combs[0].p_next) < 0.99 and not (state.has_joker("j_bull") or state.has_joker("j_bootstraps")))
    _epb = lambda b, ha, cr, sel: ((_br_val(cr[0], jv) + ((_ha_val([(t[0], jv[t[1]], p_eff[t[1]]) for t in b], p_eff[0]) if ha else _br_val(b, jv)) - _br_val(cr[1], jv))) if cr is not None else (_ha_val([(t[0], jv[t[1]], p_eff[t[1]]) for t in b], p_eff[0]) if ha else _br_val(b, jv))) + (sum(t[0] * (1e-4 * math.log1p(max(0, int(flat[t[1]].money) - m0)) if int(flat[t[1]].money) > m0 else 0.0) for t in b) if (tc and sel) else 0.0)
    return _boltzmann_pick([(max(_epb(b, ha_f, crn_r, act.action == "pack_select") for b, ha_f, crn_r in brs), act, exp) for brs, act, exp in entries], ctx)
def _eval_deferred_tag(s_sk: GameState, tag_key: str, reps: int, j_sk: float, ctx: V2SolverContext, sc: Dict[Any, Any], p_sk: float = 1.0, c_sk: Optional[CombatStats] = None) -> float:
    dev_sk, fast, synth, sig_map = remaining_horizon(s_sk)[0], os.environ.get("BALATRO_AI_FAST_SIM") == "1", [s_sk], {_state_sig(s_sk, sc): 0}
    p_w, n_pk, n_jk = min(1.0, max(0.0, float(p_sk), sc.get("_rr", {}).get(_state_sig(s_sk, sc), (0.0, ""))[0])), (8 if fast else min(16, max(4, int(ctx.booster_draws)))), (12 if fast else min(24, max(4, int(ctx.reroll_draws))))
    if tag_key in _TAG_PACKS or tag_key == "tag_top_up":
        em = dev_sk > 0 and (j_sk <= 1e-4 or p_w < 0.25)
        if tag_key in _TAG_PACKS:
            pk, pname, ch, ex_n = _TAG_PACKS[tag_key]; s_open = copy.copy(s_sk); s_open.pack_choices_left = ch
            rows, _ = _sample_pack_rows(s_open, ShopItem(index=0, sort_id=0, key=pk, set="Booster", name=pname, cost=0, choose=ch, extra=ex_n), n_pk, synth, sig_map, ctx, sc, dev_sk, True, em)
            if len(synth) <= 1: return j_sk
            scores = _score_synth(synth, ctx, dev_sk, fast, sc, em); base_s = scores[0]; mega_best = _eval_mega_2nd([(0, ch, rows)], synth, scores, ctx, dev_sk, fast, True, True, sc, em) if ch >= 2 else {}; v_exp = sum(w * mega_best.get((0, oi), max(_br_val(br, scores) for br, _ in picks)) for oi, (w, _, _, picks) in enumerate(rows))
        else:
            if not (tu_i := [_add_to(synth, sig_map, st, sc) for st in sample_top_up_states(s_sk, reps, n_pk)]) or len(synth) <= 1: return j_sk
            scores = _score_synth(synth, ctx, dev_sk, fast, sc, em); base_s, v_exp, reps = scores[0], sum(scores[i] for i in tu_i) / len(tu_i), 1
        if dev_sk <= 0 or em: cl = 1.0 if v_exp > p_w + 1e-6 else max(p_w, j_sk); return max(j_sk, min(cl, j_sk + (cl - j_sk) * (1.0 - (1.0 - min(1.0, max(0.0, v_exp - base_s) / max(1e-6, cl - base_s))) ** reps)))
        for _ in range(reps): j_sk = _val_xfer(j_sk, base_s, v_exp)
        return j_sk
    if dev_sk <= 0 or j_sk <= 1e-7 or p_w <= 1e-7: return j_sk
    eff_reps, w_rows, em_t, cp_pks, b_idx = float(reps), [], (int(s_sk.ante) <= 3 or p_sk < 0.85), [], 0
    if tag_key in _TAG_JOKERS:
        s_tb = s_sk
        if c_sk is not None and s_sk.blind_on_deck == "Boss" and any(j.perishable and not j.debuff for j in s_sk.jokers):
            s_tb = copy.copy(s_sk); s_tb.jokers = [copy.copy(j) if (j.perishable and not j.debuff) else j for j in s_sk.jokers]
            for j in s_tb.jokers:
                if j.perishable and not j.debuff: nt = (5 if j.perish_tally is None else int(j.perish_tally)) - 1; j.perish_tally, j.debuff = max(0, nt), nt <= 0
        b_idx, (rar_ovr, ed_ovr) = _add_to(synth, sig_map, s_tb, sc), _TAG_JOKERS[tag_key]; items = sample_tag_jokers(s_tb, tag_key, rar_ovr=rar_ovr, ed_ovr=ed_ovr, n_draws=n_jk)
        sb = _sold_bases(s_tb) if (len(s_tb.jokers) >= int(s_tb.joker_slots) and ed_ovr != "negative") else (); sold_b = _screen_swap_bases(s_tb, ctx, sb, 2, sc, em_t) if len(sb) > 2 else sb
        w_rows = [(1.0 / len(items), [((1.0, b_idx),)] + [_add_br(synth, sig_map, br, sc) for br, _ in _expand_shop_items(s_tb, (it,), sold_b, False)]) for it in items]
    elif tag_key == "tag_coupon":
        w_rows = [(w, [br for br, _ in row]) for w, row in _sample_refresh_rows(s_sk, n_pk, synth, sig_map, ((1.0, 0),), ctx, sc, dev_sk, True, em_t, free_all=True)[0]]
        for wk, pk, pname, ex_n in ((0.55, "p_arcana_normal_1", "Arcana Pack", 3), (0.45, "p_buffoon_normal_1", "Buffoon Pack", 2)): s_op = copy.copy(s_sk); s_op.pack_choices_left = 1; cp_pks.append((wk, _sample_pack_rows(s_op, ShopItem(index=0, sort_id=0, key=pk, set="Booster", name=pname, cost=0, choose=1, extra=ex_n), max(2, n_pk // 2), synth, sig_map, ctx, sc, dev_sk, True, em_t)[0]))
    elif tag_key == "tag_d_six": w_rows, eff_reps = [(w, [br for br, _ in row]) for w, row in _sample_refresh_rows(s_sk, n_pk, synth, sig_map, ((1.0, 0),), ctx, sc, dev_sk, True, em_t)[0]], reps * (1.5 if int(s_sk.money) >= 8 else 1.0)
    elif tag_key == "tag_voucher" and (vs := sample_tag_voucher_states(s_sk, 6)): w_rows = [(1.0 / len(vs), [((1.0, 0),), ((1.0, _add_to(synth, sig_map, sv, sc)),)]) for sv in vs]
    elif tag_key == "tag_double" and int(s_sk.ante) < 8: s_ev = copy.copy(s_sk); s_ev.money = int(s_sk.money) + 8; w_rows, eff_reps = [(1.0, [((1.0, 0),), ((1.0, _add_to(synth, sig_map, s_ev, sc)),)])], 0.40
    if len(synth) <= 1 or not w_rows: return j_sk
    scores = _score_synth(synth, ctx, dev_sk, fast, sc, emerg=em_t); base_s = scores[b_idx]; v_exp = sum(w * max(_br_val(br, scores) for br in row) for w, row in w_rows)
    if cp_pks: v_pk = sum(wk * max(base_s, sum(w * max(_br_val(br, scores) for br, _ in picks) for w, _, _, picks in pr)) for wk, pr in cp_pks); v_exp = max(v_exp, v_pk) + 0.5 * max(0.0, min(v_exp, v_pk) - base_s)
    v0, scale = (min(1.0, base_s / max(1e-4, p_w)) if em_t else base_s), (1.0 if em_t else min(1.0, j_sk / max(1e-6, base_s)))
    return min(max(j_sk, p_w), j_sk + p_w * min(1.0 - v0, scale * eff_reps * max(0.0, v_exp - v0)))
def _eval_win_shop(s_win: GameState, j_win: float, ctx: V2SolverContext, sc: Dict[Any, Any], p_win: float = 1.0) -> float:
    dev_win, fast, is_a1 = remaining_horizon(s_win)[0], os.environ.get("BALATRO_AI_FAST_SIM") == "1", (int(s_win.ante) == 1 and int(s_win.round) == 0)
    if (dev_win <= 0 and j_win >= 1.0) or (dev_win > 0 and j_win <= 1e-7): return max(0.0, min(1.0, j_win))
    if s_win.shop_jokers or s_win.shop_vouchers or s_win.shop_boosters: s_win = copy.copy(s_win); s_win.shop_jokers, s_win.shop_vouchers, s_win.shop_boosters = [], [], []
    free_shop, synth, sig_map, b_rows, pk_rows, nd = ("tag_coupon" in s_win.tags), [s_win], {_state_sig(s_win, sc): 0}, (), [], (24 if is_a1 else (16 if dev_win <= 0 else 8))
    rows, _ = _sample_refresh_rows(s_win, nd, synth, sig_map, ((1.0, 0),), ctx, sc, dev_win, True, free_all=free_shop)
    paid_idxs, has_flash, s_cur, c_pk = [0], s_win.has_joker("j_flash"), s_win, (0 if free_shop else _disc(4, _disc_pct(s_win)))
    for _ in range(_count_rolls(int(s_win.money) - int(s_win.bankrupt_at), int(s_win.free_rerolls), int(s_win.reroll_cost), 4, 4) if dev_win <= 0 else (0 if is_a1 else _count_rolls(int(s_win.money), int(s_win.free_rerolls), int(s_win.reroll_cost), max(4, effective_interest_cap(s_win)), 2))): s_cur = _step_rr(s_cur, has_flash); paid_idxs.append(_add_to(synth, sig_map, s_cur, sc))
    if is_a1 and is_legal_payment(s_win, c_pk): s_bp = copy.copy(s_win); s_bp.money, s_bp.pack_choices_left = int(s_win.money) - c_pk, 1; b_rows, _ = _sample_pack_rows(s_bp, ShopItem(index=0, sort_id=0, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=c_pk, choose=1, extra=2), nd, synth, sig_map, ctx, sc, dev_win, True)
    elif dev_win > 0 and (not is_a1):
        for wk, pk, pname, ex_n, ck in ((0.30, "p_arcana_normal_1", "Arcana Pack", 3, c_pk), (0.30, "p_celestial_normal_1", "Celestial Pack", 3, 0 if s_win.has_joker("j_astronomer") else c_pk), (0.25, "p_standard_normal_1", "Standard Pack", 3, c_pk), (0.15, "p_buffoon_normal_1", "Buffoon Pack", 2, c_pk)):
            if is_legal_payment(s_win, ck): s_pk = copy.copy(s_win); s_pk.money, s_pk.pack_choices_left = int(s_win.money) - ck, 1; pk_rows.append((wk, _sample_pack_rows(s_pk, ShopItem(index=0, sort_id=0, key=pk, set="Booster", name=pname, cost=ck, choose=1, extra=ex_n), 2, synth, sig_map, ctx, sc, dev_win, True)[0]))
    if len(synth) <= 1: j_out = max(0.0, min(1.0, j_win))
    else:
        scs = _score_synth(synth, ctx, dev_win, fast, sc, dev_win > 0 and (is_a1 or (not fast and p_win < 0.85))); v_ref = _rr_bellman(synth, paid_idxs, rows, scs, int(s_win.bankrupt_at), not has_flash and not s_win.has_joker("j_vagabond"))
        if pk_rows: d_pk, d_ref = max(0.0, sum(wk * max(scs[0], sum(w * max(_br_val(br, scs) for br, _ in picks) for w, _, _, picks in pr)) for wk, pr in pk_rows) + (1.0 - sum(wk for wk, _ in pk_rows)) * scs[0] - scs[0]) * (1.55 if is_legal_payment(s_win, 2 * c_pk + 4) else 1.0), max(0.0, v_ref - scs[0]); j_out = _val_xfer(j_win, scs[0], min(1.0, scs[0] + max(d_ref, d_pk) + (0.50 * min(d_ref, d_pk) if is_legal_payment(s_win, c_pk + 4) else 0.0)))
        else: v_buf = sum(w * max(_br_val(br, scs) for br, _ in picks) for w, _, _, picks in b_rows) if b_rows else scs[0]; j_out = _val_xfer(j_win, scs[0], max(scs[0], v_ref, v_buf) + (0.5 * max(0.0, min(v_ref, v_buf) - scs[0]) if (b_rows and int(s_win.money) >= 8) else 0.0))
    if dev_win > 0 and s_win.tags:
        for tk in dict.fromkeys(t for t in s_win.tags if t in _TAG_JOKERS or t == "tag_voucher"): j_out = _eval_deferred_tag(s_win, tk, s_win.tags.count(tk), j_out, ctx, sc, p_sk=1.0)
    return j_out
def solve_blind_select(state: GameState, ctx: Optional[V2SolverContext] = None) -> BlindDecision:
    """Decide select_blind, skip_blind, or reroll_boss at BLIND_SELECT via Bellman value."""
    ctx, sc = _ensure_ctx(ctx), {}; _reset_shop_ctx(ctx); n_eff, fast, (slot, _, boss_key, _, _) = _n_eff_for_base(state, ctx), os.environ.get("BALATRO_AI_FAST_SIM") == "1", next_blind_info(state)
    j_fs, c_sel = _eval_j_fight_batch([state], ctx, n_eff, sig_cache=sc); j_sel, p_sel, alt_dec, j_alt, p_alt = j_fs[0], float(c_sel[0].p_next), None, j_fs[0], float(c_sel[0].p_next)
    if slot in ("Small", "Big"):
        entry = (state.blind_choices or {}).get(slot) or {}; tag_key, n_b = str(entry.get("tag_key") or entry.get("tag") or ""), ((12 if fast else max(n_eff, 24)) if (int(state.ante) >= 8 and slot == "Big") else n_eff)
        if p_sel > 0.0 and not (state.has_joker("j_madness") and any(not j.eternal and j.key != "j_madness" for j in state.jokers)):
            s_win = apply_blind_win_transition(state, slot, c_sel[0].hands_saved); bs_br = blind_win_blue_seal_branch(state, s_win); w_full, _, w_c = _eval_j_full_batch([s_win, bs_br[1]] if bs_br is not None else [s_win], ctx, n_b, sig_cache=sc)
            j_sel = max(j_sel, p_sel * _eval_win_shop(s_win, ((1.0 - bs_br[0]) * w_full[0] + bs_br[0] * w_full[1]) if bs_br is not None else w_full[0], ctx, sc, float(w_c[0].p_next)))
        reps, has_next_shop, s_sk = ((1 + state.tags.count("tag_double")) if tag_key != "tag_double" else 1), (not (int(state.ante) >= 8 and slot == "Big")), apply_skip_blind(state, slot, tag_key)
        if (alt_st := (_tag_boss_states(s_sk, boss_key) if tag_key == "tag_boss" else _orbital_skip_states(state, slot, tag_key, entry))): sk_v, _, sk_c = _eval_j_full_batch(alt_st, ctx, n_b, sig_cache=sc); j_alt, p_alt = sum(sk_v) / len(sk_v), sum(float(c.p_next) for c in sk_c) / len(sk_c)
        elif tag_key == "tag_juggle":
            s_jug = copy.copy(s_sk); s_jug.tags, s_jug.hand_size = list(state.tags), int(s_sk.hand_size or 8) + 3 * reps
            if remaining_horizon(s_sk)[0] <= 0: sk_v, _, sk_c = _eval_j_full_batch([s_jug], ctx, n_b, sig_cache=sc); j_alt, p_alt = sk_v[0], float(sk_c[0].p_next)
            else:
                s_sk0 = copy.copy(s_sk); s_sk0.tags = list(state.tags); c_sk0, c_jug = evaluate_combat(s_sk0, n_samples=n_eff, cache=ctx.combat_cache, sig_cache=sc), evaluate_combat(s_jug, n_samples=n_eff, cache=ctx.combat_cache, need_clean=False, sig_cache=sc); c_mix = copy.copy(c_sk0); c_mix.p_next, c_mix.q25_next, c_mix.mean_next, c_mix.hands_saved = c_jug.p_next, c_jug.q25_next, c_jug.mean_next, c_jug.hands_saved
                if slot == "Big": c_mix.p_boss, c_mix.q25_boss, c_mix.mean_boss = c_jug.p_next, c_jug.q25_next, c_jug.mean_next
                p_alt = float(c_mix.p_next); j_alt = p_alt * float(_sf_batch(ctx, [(s_sk, c_mix)], sc)[0])
        elif tag_key == "tag_investment" and int(state.ante) < 8:
            sk_v, _, sk_c = _eval_j_full_batch([s_sk], ctx, n_eff, sig_cache=sc); j_sk, c_sk = sk_v[0], sk_c[0]; p_alt = float(c_sk.p_next); s_ev = copy.copy(s_sk); s_ev.money = int(s_sk.money) + 25 * reps
            vcs = _sf_batch(ctx, [(s_sk, c_sk), (s_ev, c_sk)], sc); j_ev = _val_xfer(j_sk, float(vcs[0]), float(vcs[1])); j_alt = j_sk + min(1.0, max(float(c_sk.p_boss), 0.85 * p_alt) if slot == "Small" else float(c_sk.p_boss)) * max(0.0, (min(p_alt, j_ev) if j_sk <= p_alt else j_ev) - j_sk)
        else:
            sk_v, _, sk_c = _eval_j_full_batch([s_sk], ctx, n_b, sig_cache=sc); j_alt, p_alt = sk_v[0], float(sk_c[0].p_next)
            if tag_key in _TAG_PACKS or tag_key == "tag_top_up" or (has_next_shop and (tag_key in _TAG_JOKERS or tag_key in ("tag_d_six", "tag_voucher", "tag_double", "tag_coupon"))): j_alt = _eval_deferred_tag(s_sk, tag_key, reps, j_alt, ctx, sc, p_sk=p_alt, c_sk=sk_c[0])
        alt_dec = BlindDecision("skip_blind", f"skip {tag_key} J={j_alt:.4f}")
    elif slot == "Boss" and _can_reroll_boss(state) and (rr_states := [sr for b in _alt_boss_pool(state, boss_key) if (sr := apply_boss_reroll(state, b)) is not None]):
        rr_v, rr_c = _eval_j_fight_batch(rr_states, ctx, n_eff, sig_cache=sc); j_alt, p_alt = _retcon_k_val(rr_v, state), _retcon_k_val([float(c.p_next) for c in rr_c], state); alt_dec = BlindDecision("reroll_boss", f"reroll {boss_key} J={j_alt:.4f}")
    sel_dec = BlindDecision("select_blind", f"select {slot} J={j_sel:.4f}")
    if alt_dec is None: return sel_dec
    if ctx.temperature > 0.0 and ctx.rng is not None: return _boltzmann_pick([(j_sel, sel_dec, True)] + ([(j_alt, alt_dec, True)] if j_alt > j_sel - ctx.explore_margin and p_alt >= p_sel - 0.10 else []), ctx)
    return alt_dec if j_alt > j_sel + _eps(j_sel, False, 1e-3) else sel_dec
from balatro_ai.solver_v2.in_round import choose_luchador_sell, choose_verdant_leaf_sell, decide_in_round_consumable
