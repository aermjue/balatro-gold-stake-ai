"""In-round combat consumable optimal stopping, seal-unblock sell, Luchador & Verdant Leaf decisions for Balatro V2."""
from __future__ import annotations
import copy
from typing import TYPE_CHECKING, Optional
from balatro_ai.engine.cards import GameState
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver_v2.fast_sim import best_hand_imm_score as _best_hand_imm_score, fast_scoring_joker_order, remaining_horizon
from balatro_ai.solver_v2.semantics import HAND_TO_PLANET, infer_primary_hand
from balatro_ai.solver_v2.transitions import ConsumableAction, _HAND_ONLY_KEYS, _TAROT_HIGHLIGHT as _TARGET_KEYS, _ante_chips, _can_hold_targetless, _idx1, _level_hand_cow, _make_cons_card, _pop_consumable, _scale_joker, apply_hand_tarot_preview, apply_sell_consumable, apply_sell_joker, pick_in_round_targets
if TYPE_CHECKING: from balatro_ai.solver_v2.search import V2SolverContext
def _unblock_spawn(s: GameState, gen: str, bp_hn: str, n_mime: int) -> GameState:
    if len(s.consumables) >= int(s.consumable_slots): return s
    if gen == "blue":
        sp = copy.copy(s)
        if sp.has_voucher("v_observatory"): cc = _make_cons_card(HAND_TO_PLANET.get(bp_hn, "c_mercury")); cc.index = len(sp.consumables) + 1; sp.consumables = [*sp.consumables, cc]
        else:
            lv_add = min(1 + n_mime, max(1, int(sp.consumable_slots) - len(sp.consumables)))
            h_cp = dict(sp.hands); _level_hand_cow(h_cp, bp_hn, lv_add); sp.hands = h_cp
            if sp.has_joker("j_constellation"): jl, cp = list(sp.jokers), set(); _scale_joker(jl, cp, "j_constellation", "x_mult", 0.1 * lv_add, 1.0); sp.jokers = jl
        return sp
    if gen == "sixth": return apply_hand_tarot_preview(s, "c_trance", "Spectral") or s
    if gen == "purp" or (gen == "vag" and int(s.money) <= 4): return apply_hand_tarot_preview(s, "c_empress", "Tarot") or s
    return s
def decide_in_round_consumable(state: GameState, ctx: Optional[V2SolverContext] = None) -> Optional[ConsumableAction]:
    """Use or unblock-sell a held consumable during SELECTING_HAND if strictly better than holding."""
    if not state.consumables: return None
    from balatro_ai.solver_v2 import search as _s, transitions as _tr
    ctx, sc, n_c0, flat, cands, sell_cands = _s._ensure_ctx(ctx), {}, len(state.consumables), [state], [], []
    rem, (imm_base, best_pi, best_sc_pi) = max(1.0, float(state.blind.chips_needed) - float(state.chips)), (_best_hand_imm_score(state) if state.hand else (0.0, [], []))
    play_s, ph_ds, is_ox = set(best_pi), (infer_primary_hand(state) if state.hand else ("Pair", "Spades")), (state.effective_blind_active() and (state.blind.key == "bl_ox" or state.blind.name == "The Ox"))
    has_cash_sc, has_bb, full_c = (state.has_joker("j_bull") or state.has_joker("j_bootstraps")), state.has_joker("j_blackboard"), n_c0 >= int(state.consumable_slots)
    has_blue, blue_pi = (bool(state.hand) and any(cd.seal == "Blue" and not cd.debuff and hi not in play_s for hi, cd in enumerate(state.hand))), best_pi
    if full_c and imm_base >= rem and not has_blue and (bnf := [hi for hi, cd in enumerate(state.hand) if cd.seal == "Blue" and not cd.debuff and not cd.hidden and not cd.forced_selection]):
        ej = state.jokers if (len(state.jokers) <= 1 or any(j.hidden for j in state.jokers)) else fast_scoring_joker_order(state)
        for om in [set(bnf)] + ([{b} for b in bnf] if len(bnf) > 1 else []):
            if (km := [hi for hi in range(len(state.hand)) if hi not in om]) and (sub := _best_hand_imm_score(setattr(sn := copy.copy(state), "hand", [state.hand[hi] for hi in km]) or sn)[1]) and (aps := {km[p] for p in sub}) and not (r := score_hand(state, [state.hand[km[p]] for p in sub], [state.hand[p] for p in range(len(state.hand)) if p not in aps], ej)).debuffed_hand and float(r.expected_score) >= rem: has_blue, blue_pi = True, [km[p] for p in sub]; break
    blue_unb, purp_unb = (full_c and imm_base >= rem and has_blue), (full_c and int(state.discards_left) > 0 and any(cd.seal == "Purple" and not cd.debuff for cd in state.hand))
    sixth_unb = full_c and int(state.hands_played) == 0 and state.has_joker("j_sixth_sense") and any(not cd.is_stone and not cd.hidden and int(cd.rank_id or 0) == 6 for cd in state.hand)
    vag_unb, has_cf = (full_c and state.has_joker("j_vagabond") and int(state.money) <= 4), state.has_joker("j_campfire")
    non_cf_gen = "blue" if blue_unb else ("sixth" if sixth_unb else ("purp" if purp_unb else ("vag" if vag_unb else "")))
    bp_hn = (score_hand(state, [state.hand[p] for p in blue_pi], [state.hand[p] for p in range(len(state.hand)) if p not in set(blue_pi)], state.jokers).hand_name if (blue_unb and blue_pi) else ph_ds[0]) or ph_ds[0]
    n_mime = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_mime") if blue_unb else 0
    for i, c in enumerate(state.consumables):
        if (c.can_use or state.state_name == "SELECTING_HAND") and not (c.key == "c_immolate" and len(state.hand) <= 5):
            need_t = int(c.max_highlighted or 0) > 0 or c.key in _TARGET_KEYS; keep, pop_i = (_can_hold_targetless(state, c.key, c.set) or c.key == "c_justice"), 0
            for targets in (pick_in_round_targets(state, c.key, best_pi, best_sc_pi, imm_base, rem) if need_t else [None]):
                if (need_t and not targets) or (c.key == "c_hanged_man" and targets and len(state.hand) <= len(targets)) or (nxt := _s.apply_use_held_consumable(state, i, targets)) is None: continue
                imm_nxt = _best_hand_imm_score(nxt)[0] if ((c.key in _HAND_ONLY_KEYS or (c.key in ("c_hermit", "c_temperance") and has_cash_sc)) and nxt.hand) else 0.0
                if is_ox and c.key in ("c_hermit", "c_temperance", "c_immolate") and not (imm_base < rem and imm_nxt >= rem): continue
                if c.key == "c_chariot" and has_bb and targets and state.hand and not (imm_base < rem and imm_nxt >= rem) and not full_c and (tc := next((x for pos, x in enumerate(state.hand, 1) if _idx1(x, pos) == targets[0]), None)) is not None and not tc.is_stone and not tc.is_wild and tc.suit in ("Hearts", "Diamonds"): continue
                brs = _s._cons_eval_branches(state, c.key, nxt, max(0, len(nxt.consumables) - (n_c0 - 1)))
                unb_u = bool(non_cf_gen) and c.edition != "negative" and any(len(sb.consumables) < int(sb.consumable_slots) and (non_cf_gen != "vag" or int(sb.money) <= 4) for _, sb in brs)
                if unb_u: brs = [(w, _unblock_spawn(sb, non_cf_gen, bp_hn, n_mime)) for w, sb in brs]
                br = tuple((w, len(flat) + k) for k, (w, _) in enumerate(brs)); flat.extend(sb for _, sb in brs)
                if not pop_i and not unb_u and not keep: pop_i = len(flat); flat.append(_pop_consumable(state, i)[1])
                cands.append((i, c, br, keep, pop_i, imm_nxt, unb_u, ConsumableAction("use", _idx1(c, i + 1), targets or None, f"use {c.key}")))
        if (non_cf_gen or has_cf) and c.edition != "negative":
            sc_c = int(c.sell_cost) if int(c.sell_cost) > 0 else max(1, int(c.cost) // 2)
            vag_ok = (non_cf_gen != "vag") or (int(state.money) + sc_c <= 4)
            if ((non_cf_gen and vag_ok) or has_cf) and (s_sell := apply_sell_consumable(state, i)) is not None:
                cf_only = not (non_cf_gen and vag_ok); si, hb_is = len(flat), [0]
                flat.append(s_sell if cf_only else _unblock_spawn(s_sell, non_cf_gen, bp_hn, n_mime))
                if c.key in _HAND_ONLY_KEYS:
                    s_pop = _pop_consumable(state, i)[1]
                    if (pv := apply_hand_tarot_preview(s_pop, c.key, c.set)) is not None: hb_is.append(len(flat)); flat.append(pv)
                    if c.key in ("c_death", "c_cryptid") and (pv2 := apply_hand_tarot_preview(s_pop, "c_chariot", "Tarot")) is not None: hb_is.append(len(flat)); flat.append(pv2)
                sell_cands.append((i, c, si, tuple(hb_is), cf_only, ConsumableAction("sell", _idx1(c, i + 1), reason=f"sell {c.key} unblock")))
    if not cands and not sell_cands: return None
    _, jv, combs = _s._eval_j_full_batch(flat, ctx, _s._n_eff_for_base(state, ctx), probe_cons=True, sig_cache=sc); sc.pop("_rr", None); p_eff = _s._eff_p(flat, jv, combs, sc)
    p_b, has_fin_amp, wait_skipped, best_g, best_act = float(combs[0].p_next), (int(state.hands_left) > 1 and (state.has_joker("j_acrobat") or state.has_joker("j_dusk"))), set(), 0.0, None
    for i, c, br, keep, pop_i, imm_nxt, unb_u, act in cands:
        if c.key in _TARGET_KEYS and _tr.should_hold_in_round_tarot(state, c.key, act.targets or (), best_pi, best_sc_pi, imm_base, imm_nxt, rem, p_b): wait_skipped.add(i); continue
        jc_v = _s._ha_val([(w, jv[k], p_eff[k]) for w, k in br], p_eff[0]) if c.key in ("c_ankh", "c_hex") else _s._br_val(br, jv)
        jb = jv[0] if (unb_u or keep) else jv[pop_i]
        if (c.key in _HAND_ONLY_KEYS or (c.key in ("c_hermit", "c_temperance") and has_cash_sc)) and state.hand:
            if imm_base < rem and imm_nxt >= rem and (c.key != "c_justice" or p_b < 0.96 or (state.hands_left == 1 and int(state.discards_left) == 0) or (state.blind.boss and p_b < 0.995)): jc_v = max(jc_v, min(1.0, max(jc_v, jb) * (1.0 / max(0.05, p_b))), jb + max(1e-3, 0.02 * (1.0 - p_b) + 0.005))
            elif imm_nxt > imm_base * 1.10 and ((state.hands_left == 1 and int(state.discards_left) == 0) or (p_b < 0.90 and not (has_fin_amp and c.key in _HAND_ONLY_KEYS and c.key != "c_chariot"))): jc_v = min(1.0, jc_v * max(1.0, (1.0 if imm_nxt >= rem else min(0.95, p_b + 0.5 * (imm_nxt - imm_base) / rem)) / max(0.05, p_b)))
        if (g := jc_v - jb) > max(best_g, _s._eps(jb)): best_g, best_act = g, act
    for i, c, si, hb_is, cf_only, act in sell_cands:
        if (cf_only and p_b >= 0.90) or ((not cf_only) and i in wait_skipped): continue
        jb = max(jv[bi] for bi in hb_is)
        if (g := jv[si] - jb) > max(best_g, _s._eps(jb)): best_g, best_act = g, act
    return best_act
def choose_luchador_sell(state: GameState, ctx: Optional[V2SolverContext] = None) -> Optional[int]:
    """Return 1-based joker index of j_luchador to sell on an active Boss Blind via pure Bellman value."""
    if not (state.blind.boss and not state.blind.disabled): return None
    luch_i = next((i for i, j in enumerate(state.jokers) if j.key == "j_luchador" and not j.hidden and not j.debuff and not j.eternal and j.can_sell), None)
    ac_a = getattr(state, "acorn_assignments", None) if luch_i is None else None
    if ac_a:
        luch_i = next((i for i, j in enumerate(state.jokers) if not j.debuff and not j.eternal and j.can_sell and all(i < len(a) and a[i].key == "j_luchador" and not a[i].debuff and not a[i].eternal and a[i].can_sell for a in ac_a)), None)
    if luch_i is None: return None
    s_base = state
    if ac_a: s_base = copy.copy(state); s_base.jokers = [copy.copy(x) for x in ac_a[0]]; s_base.acorn_assignments = []; [setattr(x, "hidden", False) for x in s_base.jokers]
    if (s_sell := apply_sell_joker(s_base, luch_i)) is None: return None
    from balatro_ai.solver_v2 import search as _s
    if not s_sell.blind.disabled:
        s_sell.blind = copy.copy(s_sell.blind); s_sell.blind.disabled = True
        if s_sell.blind.key in ("bl_wall", "bl_final_vessel"): s_sell.blind.chips_needed = int(_ante_chips(state, int(state.ante)) * 2)
        if s_sell.full_deck: s_sell.full_deck = [copy.copy(cd) for cd in s_sell.full_deck]; [setattr(cd, "debuff", False) for cd in s_sell.full_deck]
    st_keep = copy.copy(state); st_keep.jokers = [copy.copy(j) for j in state.jokers]; [setattr(j, "can_sell", False) for j in st_keep.jokers if j.key == "j_luchador"]
    if getattr(st_keep, "known_jokers", None): st_keep.known_jokers = [copy.copy(j) for j in st_keep.known_jokers]; [setattr(j, "can_sell", False) for j in st_keep.known_jokers if j.key == "j_luchador"]
    if getattr(st_keep, "acorn_assignments", None): st_keep.acorn_assignments = [[(setattr(c, "can_sell", False) or c) if c.key == "j_luchador" else c for c in (copy.copy(j) for j in a)] for a in st_keep.acorn_assignments]
    ctx = _s._ensure_ctx(ctx); _, jv, _ = _s._eval_j_full_batch([st_keep, s_sell], ctx, _s._n_eff_for_base(state, ctx))
    return _idx1(state.jokers[luch_i], luch_i + 1) if jv[1] > jv[0] + _s._eps(jv[0], remaining_horizon(state)[0] == 0) else None
def choose_verdant_leaf_sell(state: GameState, ctx: Optional[V2SolverContext] = None) -> Optional[int]:
    """Return 1-based joker index to sell on Verdant Leaf if selling strictly improves clear chance."""
    if not state.effective_blind_active() or (state.blind.key != "bl_final_leaf" and state.blind.name != "Verdant Leaf") or not (victims := [i for i, j in enumerate(state.jokers) if not j.eternal and j.can_sell]): return None
    from balatro_ai.solver_v2 import search as _s
    ctx = _s._ensure_ctx(ctx); n_eff, sc, st_keep = _s._n_eff_for_base(state, ctx), {}, copy.copy(state)
    st_keep.jokers = [copy.copy(j) for j in state.jokers]; [setattr(j, "can_sell", False) for j in st_keep.jokers]
    if (c_keep := _s.evaluate_combat(st_keep, n_samples=n_eff, cache=ctx.combat_cache, need_clean=False, sig_cache=sc)).p_next >= 0.999: return None
    best_idx, best_key = None, (float(c_keep.p_next), float(c_keep.q25_next), float(c_keep.mean_next))
    for vi in victims:
        if (s_sold := apply_sell_joker(state, vi)) is None: continue
        s_sold.blind = copy.copy(s_sold.blind); s_sold.blind.disabled = True
        if s_sold.full_deck: s_sold.full_deck = [copy.copy(cd) for cd in s_sold.full_deck]; [setattr(cd, "debuff", False) for cd in s_sold.full_deck]
        cs = _s.evaluate_combat(s_sold, n_samples=n_eff, cache=ctx.combat_cache, need_clean=False, sig_cache=sc); ck = (float(cs.p_next), float(cs.q25_next), float(cs.mean_next))
        if (cs.p_next, cs.q25_next) > (c_keep.p_next, c_keep.q25_next) and ck > best_key: best_key, best_idx = ck, _idx1(state.jokers[vi], vi + 1)
    return best_idx
