"""Exact fast survival & Boss-counter evaluator powered by _fast_core Cython CRN."""
from __future__ import annotations
import copy, math, operator, os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
from balatro_ai.engine.cards import BlindInfo, GameState, JokerCard, PlayingCard, base_blind_amount
from balatro_ai.engine.joker_metadata import JOKER_FUTURE_ROLES
from balatro_ai.engine.py_fast_core import _clone_sim_state, _crn_card_hashes, _crn_order, _find_straight, _order_play_cards, _py_simulate_blind_trajectories, _rk_in_str, _sample_sim_score, _sm_rr, _sm_u64, _sz_rem, synth_standard_deck
from balatro_ai.engine.scorer import score_hand
from balatro_ai.sim.catalog import BLINDS
from balatro_ai.solver.hand_candidates import _effective_eval_state
from balatro_ai.solver.joker_order import fast_scoring_joker_order
from balatro_ai.solver_v2.semantics import infer_primary_hand, joker_live_scalars
try: from balatro_ai.engine._fast_core import fast_simulate_blind_trajectories as _fast_simulate_blind_trajectories
except ImportError: _fast_simulate_blind_trajectories = None
_CACHE_MAX, _IS_OP = 2048, operator.is_
_CARD_BOOST_CONS = frozenset({"c_justice", "c_chariot", "c_empress", "c_heirophant", "c_magician", "c_death", "c_cryptid", "c_sun", "c_world", "c_star", "c_moon"})
_EXTRA_CARD_CONS = _CARD_BOOST_CONS - {"c_justice", "c_chariot"}
_CASH_BOOST_CONS = frozenset({"c_hermit", "c_temperance"})
_SUIT_TAROT_MAP = {"c_sun": "Hearts", "c_world": "Spades", "c_star": "Diamonds", "c_moon": "Clubs"}
_SUIT_SYN_JOKERS = {"Hearts": frozenset({"j_bloodstone", "j_lusty_joker", "j_ancient"}), "Spades": frozenset({"j_arrowhead", "j_wrathful_joker", "j_ancient"}), "Clubs": frozenset({"j_onyx_agate", "j_gluttenous_joker", "j_ancient"}), "Diamonds": frozenset({"j_greedy_joker", "j_ancient"})}
_PRIM_J_KEYS = frozenset({"j_smeared", "j_four_fingers", "j_burnt", "j_trousers", "j_half", "j_runner", "j_order", "j_shortcut", "j_tribe", "j_ancient", "j_bloodstone", "j_arrowhead", "j_onyx_agate", "j_crafty", "j_droll", "j_duo", "j_card_sharp", "j_supernova", "j_green_joker", "j_ride_the_bus", "j_square", "j_jolly", "j_sly", "j_stuntman", "j_baron", "j_trio", "j_zany", "j_wily", "j_family", "j_blackboard", "j_rough_gem", "j_lusty_joker", "j_greedy_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_burglar", "j_pareidolia"})
@dataclass
class CombatStats:
    p_next: float; q25_next: float; mean_next: float; hands_saved: float; p_boss: float; q25_boss: float; mean_boss: float
    ante8_2x_ratio: float; ante8_6x_ratio: float; has_boss_counter: bool; next_target: float; boss_target: float
def _make_boss_info(boss_key: str, raw_tgt: float, boss_bc: Dict[str, Any], state: GameState) -> Optional[BlindInfo]:
    return None if not boss_key else BlindInfo(key=boss_key, name=str(boss_bc.get("name") or BLINDS.get(boss_key, {}).get("name") or boss_key), chips_needed=int(round(raw_tgt)), mult=float(BLINDS.get(boss_key, {}).get("mult", 2.0) or 2.0), disabled=bool(boss_bc.get("disabled", False) or (state.blind.key == boss_key and state.blind.disabled)), debuff=dict(BLINDS.get(boss_key, {}).get("debuff") or {}), boss=True, only_hand=state.blind.only_hand if state.blind.key == boss_key else None)
def next_blind_info(state: GameState) -> Tuple[str, float, str, float, Optional[BlindInfo]]:
    """Return `(next_slot, next_tgt, boss_key, raw_boss_tgt, boss_blind)`."""
    base, has_chicot, bc = float(base_blind_amount(int(state.ante), int(state.stake))) * (2.0 if state.deck == "b_plasma" else 1.0), any(not j.hidden and not j.debuff and j.key == "j_chicot" for j in state.jokers), (state.blind_choices or {})
    boss_bc = bc.get("Boss") if isinstance(bc.get("Boss"), dict) else {}
    if state.state_name == "SELECTING_HAND" and state.blind.key:
        if state.blind.boss or state.blind.key not in ("bl_small", "bl_big"): tgt = max(100.0, float(state.blind.chips_needed or (base * float(state.blind.mult or 2.0)))); return "Boss", tgt, state.blind.key, max(300.0, tgt), state.blind
        slot = "Big" if state.blind.key == "bl_big" else "Small"; next_tgt, bkey = max(100.0, float(state.blind.chips_needed or (base * (1.5 if slot == "Big" else 1.0)))), str(boss_bc.get("key") or "")
        btgt = float(boss_bc.get("chips_needed") or (base * float(BLINDS.get(bkey, {}).get("mult", 2.0) or 2.0))); btgt = max(300.0, min(btgt, base * 2.0) if (has_chicot and bkey in ("bl_wall", "bl_final_vessel")) else btgt)
        return slot, next_tgt, bkey, btgt, _make_boss_info(bkey, btgt, boss_bc, state)
    if boss_bc and str(boss_bc.get("state") or "") in ("Defeated", "Skipped"): return "Small", max(100.0, base), "", max(300.0, base * 2.0), None
    next_slot, next_tgt = "", 0.0
    for target_states in (("Select", "Current", ""), ("Upcoming",)):
        for slot, mult in (("Small", 1.0), ("Big", 1.5), ("Boss", 2.0)):
            if isinstance(entry := bc.get(slot), dict) and entry and str(entry.get("state") or "") in target_states:
                next_slot, b_mult = slot, (float(BLINDS.get(str(entry.get("key") or ""), {}).get("mult", mult) or mult) if slot == "Boss" else mult); next_tgt = max(100.0, float(entry.get("chips_needed") or (base * b_mult))); break
        if next_slot: break
    if not next_slot: next_slot = state.blind_on_deck if state.blind_on_deck in ("Small", "Big", "Boss") else "Small"; next_tgt = max(100.0, float(state.blind.chips_needed) if (next_slot == "Boss" and state.blind.boss and state.blind.chips_needed > 0) else (base * {"Small": 1.0, "Big": 1.5, "Boss": 2.0}[next_slot]))
    bkey = str(boss_bc.get("key") or "") or (state.blind.key if next_slot == "Boss" and state.blind.boss else "")
    btgt = float(boss_bc.get("chips_needed") or (state.blind.chips_needed if next_slot == "Boss" and state.blind.chips_needed > 0 else 0) or (base * float(BLINDS.get(bkey, {}).get("mult", 2.0) or 2.0)))
    if has_chicot and bkey in ("bl_wall", "bl_final_vessel"): btgt = min(btgt, base * 2.0); next_tgt = min(next_tgt, btgt) if next_slot == "Boss" else next_tgt
    btgt = max(300.0, btgt); return next_slot, next_tgt, bkey, btgt, (_make_boss_info(bkey, btgt, boss_bc, state) if bkey else None)
def remaining_horizon(state: GameState) -> Tuple[int, int]:
    """Return `(dev_rounds, shops_left)`; `(0, 0)` strictly on Ante 8 pre-Boss shop / Boss."""
    ante, boss_bc = int(state.ante), (state.blind_choices or {}).get("Boss")
    if ante > 8 or (ante == 8 and isinstance(boss_bc, dict) and str(boss_bc.get("state") or "") in ("Defeated", "Skipped")): return 0, 0
    d = max(0, {"Small": 3, "Big": 2, "Boss": 1}.get(next_blind_info(state)[0], 1) + 3 * max(0, 8 - ante) - 1); return d, d
def best_hand_imm_score(state: GameState) -> Tuple[float, List[int], List[int]]:
    """Fast (<0.2ms) best natural play score, 0-based played & scoring indices on `state.hand`."""
    if not (hand := state.hand): return 0.0, [], []
    n, eff_j = len(hand), (state.jokers if (len(state.jokers) <= 1 or any(j.hidden for j in state.jokers)) else fast_scoring_joker_order(state)); lk = {j.key for j in eff_j if not j.hidden and not j.debuff}
    forced, has_sm, req_fl, max_gap = [i for i, c in enumerate(hand) if c.forced_selection], ("j_smeared" in lk), (4 if "j_four_fingers" in lk else 5), (2 if "j_shortcut" in lk else 1)
    has_bb, has_sq, has_rf, has_half, has_baron, has_stm, has_photo, has_chad, has_trib, pareid, is_mark = ("j_blackboard" in lk, "j_square" in lk, "j_raised_fist" in lk, "j_half" in lk, "j_baron" in lk, "j_shoot_the_moon" in lk, "j_photograph" in lk, "j_hanging_chad" in lk, "j_triboulet" in lk, "j_pareidolia" in lk, state.effective_blind_active() and (state.blind.key == "bl_mark" or state.blind.name == "The Mark"))
    ck = lambda i: -100.0 if (hand[i].hidden or hand[i].debuff) else (hand[i].base_chips + hand[i].bonus_chips * 0.25 + (30.0 if hand[i].is_glass else (-20.0 if hand[i].is_steel else (-10.0 if hand[i].is_gold else (6.0 if hand[i].enhancement in ("m_bonus", "m_mult") else 0.0)))) + (24.0 if hand[i].edition == "polychrome" else (12.0 if hand[i].edition == "holo" else (8.0 if hand[i].edition == "foil" else 0.0))) + (8.0 if hand[i].seal == "Red" else (-14.0 if hand[i].seal == "Blue" else 0.0)) - (28.0 if (has_baron and not hand[i].is_stone and hand[i].rank_id == 13) else 0.0) - (18.0 if (has_stm and not hand[i].is_stone and hand[i].rank_id == 12) else 0.0))
    by_r, grps, id2i = sorted(range(n), key=ck, reverse=True), {}, {id(hand[i]): i for i in range(n)}
    for i in by_r:
        if not hand[i].hidden and not hand[i].is_stone and 2 <= hand[i].rank_id <= 14: grps.setdefault(hand[i].rank_id, []).append(i)
    pg, st_c = sorted((g for g in grps.values() if len(g) >= 2), key=lambda g: (len(g), ck(g[0])), reverse=True), [x - 1 for x in _find_straight({rk: g[0] + 1 for rk, g in grps.items()}, req_fl, max_gap)]
    raw_c = [sc[:5] for s in ("Spades", "Hearts", "Clubs", "Diamonds") if len(sc := [i for i in by_r if not hand[i].hidden and hand[i].is_suit(s, smeared=has_sm, ignore_debuff=True)]) >= req_fl] + ([st_c] if st_c else []) + [g[:k] for g in pg[:2] for k in (2, 3, 4, 5) if len(g) >= k] + ([pg[0][:2] + pg[1][:2]] if len(pg) >= 2 else []) + ([pg[0][:3] + pg[1][:2]] if len(pg) >= 2 and len(pg[0]) >= 3 else []) + ([by_r[:5]] if "j_splash" in lk and n >= 2 else []) + [by_r[:1]] + ([forced[:5]] if forced else [])
    pad_all = sorted(range(n), key=lambda i: (-100.0 if hand[i].debuff else (-50.0 if hand[i].hidden else (hand[i].base_chips + (100.0 if hand[i].is_steel else (60.0 if hand[i].is_gold else (50.0 if hand[i].is_glass else 0.0))) + (90.0 if hand[i].seal == "Blue" else 0.0) + (80.0 if (has_baron and not hand[i].is_stone and hand[i].rank_id == 13) else 0.0) + (65.0 if (has_stm and not hand[i].is_stone and hand[i].rank_id == 12) else 0.0)))))
    if has_sq and n >= 4: raw_c.append((pg[0][:2] + [i for i in pad_all if i not in pg[0][:2]][:2]) if pg else pad_all[:4])
    if has_bb and (reds := [i for i in by_r if not hand[i].hidden and not (hand[i].is_suit("Clubs", smeared=has_sm, ignore_debuff=True) or hand[i].is_suit("Spades", smeared=has_sm, ignore_debuff=True))]): raw_c += ([pg[0][:2] + [i for i in reds if i not in pg[0][:2]]] if (pg and len(set(pg[0][:2]) | set(reds)) <= 5) else []) + ([[by_r[0]] + [i for i in reds if i != by_r[0]]] if len({by_r[0]} | set(reds)) <= 5 else []) + [reds] if 1 <= len(reds) <= 4 else ([reds] if len(reds) == 5 else [])
    if has_rf and n > 1: rf_l, rf_lim = sorted([i for i in range(n) if not hand[i].hidden and not hand[i].is_stone and not hand[i].is_steel and hand[i].seal != "Blue"], key=lambda i: (hand[i].rank_id, 0 if hand[i].debuff else 1, ck(i))), min(3 if has_half else 5, n - 1); raw_c += ([pg[0][:2] + [i for i in rf_l if i not in pg[0][:2]][:rf_lim - 2]] if (pg and rf_lim > 2) else []) + ([[by_r[0]] + [i for i in rf_l if i != by_r[0]][:rf_lim - 1]] if rf_lim > 1 else []) + ([rf_l[:rf_lim]] if len(rf_l) >= 2 and rf_lim >= 2 else [])
    pad_ord, best_sc, best_p, best_sp, seen = (pad_all if (state.effective_blind_active() and (state.blind.key == "bl_psychic" or state.blind.name == "The Psychic") and n >= 5) else ()), -1.0, [], [], set()
    for p in raw_c:
        p = (forced + [i for i in p if i not in forced])[:5] if forced else p[:5]; p = (p + [i for i in pad_ord if i not in p][:5 - len(p)]) if (pad_ord and len(p) < 5) else p
        if not p or (tk := tuple(sorted(p))) in seen: continue
        seen.add(tk); ord_c = _order_play_cards([hand[i] for i in p], has_photo, has_chad, has_trib, pareid, is_mark); p_ord = [id2i[id(c)] for c in ord_c]; pset = set(p_ord); res = score_hand(state, ord_c, [hand[i] for i in range(n) if i not in pset], eff_j)
        if (sc := 0.0 if res.debuffed_hand else float(res.expected_score)) > best_sc: sc_ids = {id(c) for c in res.scoring_cards}; best_sc, best_p, best_sp = sc, p_ord, ([i for i in p_ord if id(hand[i]) in sc_ids] or p_ord)
    return max(0.0, best_sc), best_p, best_sp
def _run_sim(state: GameState, jokers: Sequence[JokerCard], prim_hand: str, target_chips: float, n_samples: int, boss_blind: Optional[BlindInfo] = None, money_override: Optional[int] = None, hands_override: Optional[int] = None, discards_override: Optional[int] = None, sig_cache: Optional[Dict[Any, Any]] = None, hand_size_bonus: int = 0) -> Tuple[List[List[float]], int]:
    if state.state_name == "SELECTING_HAND" and hands_override is None: state = copy.copy(state); state._fast_sim_ignore_live_hand = True; state.hand = []; state.hands_left = max(1, int(state.base_hands or 4))  # type: ignore[attr-defined]
    fn = _fast_simulate_blind_trajectories if os.environ.get("BALATRO_AI_USE_FAST_CORE", "1") != "0" else None
    if fn is None: return _py_simulate_blind_trajectories(state, jokers, prim_hand, float(target_chips), int(n_samples), boss_blind=boss_blind, money_override=money_override, hands_override=hands_override, discards_override=discards_override, hand_size_bonus=int(hand_size_bonus))
    eff_jokers = list(jokers)
    if len(eff_jokers) > 1 and not any(j.hidden for j in eff_jokers):
        live_ord = [j for j in eff_jokers if not j.hidden and not j.debuff]
        act_b = boss_blind if (boss_blind is not None and not boss_blind.disabled and not any(j.key == "j_chicot" for j in live_ord)) else None
        oc, has_cp, jt = (sig_cache.setdefault("_fs_ord", {}) if sig_cache is not None else None), any(j.key in ("j_blueprint", "j_brainstorm") for j in live_ord), tuple(eff_jokers)
        okey = ("c", tuple(id(j) for j in eff_jokers), id(state.hands), id(state.hand), id(state.full_deck), int(money_override) if money_override is not None else int(state.money), hands_override, int(state.hands_left or 0), int(state.base_hands or 4), int(state.hand_size or 8) + int(hand_size_bonus), int(state.tarots_used), int(state.joker_slots), bool(act_b and act_b.key in ("bl_eye", "bl_needle"))) if has_cp else ("n", tuple(id(j) for j in eff_jokers))
        oref = (*jt, state.hands, state.hand, state.full_deck) if has_cp else jt
        if oc is not None and (oe := oc.get(okey)) is not None and len(oe[0]) == len(oref) and all(map(_IS_OP, oe[0], oref)): eff_jokers = oe[1]
        else:
            sim_ord = copy.copy(state); sim_ord.jokers = eff_jokers; sim_ord.blind = copy.copy(act_b) if act_b is not None else BlindInfo(); sim_ord.money = int(money_override) if money_override is not None else state.money; sim_ord.hand_size = int(state.hand_size or 8) + int(hand_size_bonus); sim_ord.hands_left = int(hands_override) if hands_override is not None else (max(1, int(state.base_hands or 4)) if (state.state_name != "SELECTING_HAND" and int(sim_ord.hands_left or 0) <= 0) else sim_ord.hands_left); eff_jokers = fast_scoring_joker_order(sim_ord)
            if oc is not None: oc[okey] = (oref, eff_jokers)
    return fn(state, eff_jokers, prim_hand, float(target_chips), int(n_samples), boss_blind=boss_blind, money_override=money_override, hands_override=hands_override, discards_override=discards_override, hand_size_bonus=int(hand_size_bonus))
def _calibrate_trajs(trajs: Sequence[Sequence[float]], target_chips: float, hands_avail: int, pre_chips: float = 0.0) -> Tuple[float, float, float, float]:
    """Return `(p_clear, q25, mean, hands_saved)` from trajectory hand scores."""
    if not trajs: return 0.0, 0.0, 0.0, 0.0
    tgt, inv_tgt, inv_scale, f_log, f_exp, totals, prob_s, tot_s, sav_s = max(1.0, float(target_chips)), 1.0 / max(1.0, float(target_chips)), 1.0 / 0.06, math.log, math.exp, [], 0.0, 0.0, 0.0
    for hs in trajs:
        cum, cleared_at = pre_chips, None
        for idx, raw_s in enumerate(hs): cum += raw_s if (raw_s - raw_s == 0.0) else 0.0; cleared_at = (idx + 1) if (cleared_at is None and cum >= tgt) else cleared_at
        totals.append(cum); tot_s += cum; sav_s += (hands_avail - cleared_at) if (cleared_at is not None and hands_avail > cleared_at) else 0; r = cum * inv_tgt; z = max(-20.0, min(20.0, f_log(r if r > 1e-4 else 1e-4) * inv_scale)); prob_s += (0.80 if cum >= tgt else 0.0) + 0.20 / (1.0 + f_exp(-z))
    n, s_tot = len(totals), sorted(totals); pos = 0.25 * max(0, n - 1); lo = int(pos)
    return max(0.0, min(1.0, prob_s / n)), (1.0 - (pos - lo)) * s_tot[lo] + (pos - lo) * s_tot[min(n - 1, lo + 1)], tot_s / n, sav_s / n
def _consumable_boost_factors(state: GameState, jokers: Sequence[JokerCard], prim_hand: str, boss_key: str = "", include_dusk: bool = True) -> Tuple[int, float, int, float]:
    if not state.consumables: return 0, 1.0, 0, 1.0
    live = [j for j in jokers if not j.hidden and not j.debuff]; lk = {j.key for j in live}
    card_ok, has_cash_sc = (boss_key != "bl_final_leaf" and not (boss_key == "bl_plant" and "j_pareidolia" in lk)), bool(lk & {"j_bull", "j_bootstraps"})
    active_c = [c for c in state.consumables if c.name != "__probe__"]
    has_extra = any((card_ok and c.key in _EXTRA_CARD_CONS) or (has_cash_sc and c.key in _CASH_BOOST_CONS) for c in active_c)
    if (not card_ok) and (not has_extra): return 0, 1.0, 0, 1.0
    n_just = (0 if (not card_ok or "j_vampire" in lk) else sum(1 for c in active_c if c.key == "c_justice"))
    n_char = (0 if (not card_ok) else sum(1 for c in active_c if c.key == "c_chariot"))
    if n_just == 0 and n_char == 0 and not has_extra: return 0, 1.0, 0, 1.0
    plant_on, n_chad, n_r1, n_dusk, n_mime, n_cp = (boss_key == "bl_plant"), sum(1 for j in live if j.key == "j_hanging_chad"), sum(1 for j in live if (j.key == "j_sock_and_buskin" and boss_key != "bl_plant") or j.key == "j_hack" or (j.key in ("j_selzer", "j_seltzer") and _sz_rem(j) > 0)), (sum(1 for j in live if j.key == "j_dusk") if include_dusk else 0), sum(1 for j in live if j.key == "j_mime"), sum(1 for j in live if j.key in ("j_blueprint", "j_brainstorm"))
    retrig_b = min(4, 1 + 2 * n_chad + n_r1 + (2 * n_cp if n_chad else (n_cp if n_r1 else 0))); retrig, steel_x = min(4, retrig_b + n_dusk + (n_cp if (n_dusk and not n_chad and not n_r1) else 0)), min(5.0625, 1.5 ** (1 + n_mime + (n_cp if n_mime else 0)))
    base_m = float(state.hands[prim_hand].mult) if prim_hand in state.hands else 4.0; base_m = max(1.0, math.floor(base_m * 0.5 + 0.5)) if boss_key == "bl_flint" else base_m
    score_m = base_m * ((2.0 ** min(3, retrig)) if (not plant_on and (lk & {"j_photograph", "j_triboulet"})) else 1.0) + (8.0 if (lk & ({"j_fibonacci", "j_onyx_agate"} | (set() if plant_on else {"j_smiley"}))) else 0.0)
    held_add, flat_jm = ((13.0 if ("j_shoot_the_moon" in lk and not plant_on) else 0.0) + (12.0 if "j_raised_fist" in lk else 0.0)), sum(joker_live_scalars(j, state, prim_hand)[1] for j in live if j.key not in ("j_shoot_the_moon", "j_raised_fist", "j_smiley", "j_fibonacci", "j_onyx_agate"))
    just_f, held_m = (min(6.0, max(1.25, (score_m * min(16.0, 2.0 ** retrig) + held_add + flat_jm) / max(1.0, score_m + held_add + flat_jm))) if n_just else 1.0), (score_m + held_add)
    char_f = min(3.5, max(1.12, (held_m * steel_x + flat_jm) / max(1.0, held_m + flat_jm))) if n_char else 1.0
    if not has_extra: return (n_just, just_f ** 0.65, n_char, char_f ** 0.65) if state.deck == "b_plasma" else (n_just, just_f, n_char, char_f)
    base_c = float(state.hands[prim_hand].chips) if prim_hand in state.hands else 20.0; base_c = max(1.0, math.floor(base_c * 0.5 + 0.5)) if boss_key == "bl_flint" else base_c
    tot_c, tot_m = max(10.0, base_c + (10.0 if prim_hand == "High Card" else (20.0 if prim_hand == "Pair" else 36.0)) + sum(joker_live_scalars(j, state, prim_hand)[0] for j in live)), max(1.0, score_m + held_add + flat_jm)
    retrig_s, has_vamp = min(3.0, 1.0 + (1.0 if n_chad else 0.0) + n_r1 + n_dusk), ("j_vampire" in lk)
    vamp_xm = max((float(j.ability.get("x_mult") or j.ability.get("Xmult") or 1.0) for j in live if j.key == "j_vampire"), default=1.0)
    pn, deb_s, has_sm, has_par = max(1.0, float(state.probabilities_normal or 1.0), float(2 ** sum(1 for j in live if j.key == "j_oops"))), {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}.get(boss_key, ""), ("j_smeared" in lk), ("j_pareidolia" in lk)
    _s_deb = lambda s: bool(deb_s) and (s == deb_s or (has_sm and ((s in ("Hearts", "Diamonds")) == (deb_s in ("Hearts", "Diamonds")))))
    peak_fs, held_fs, all_f = ([just_f] * n_just), ([char_f] * n_char), 1.0
    if card_ok:
        raw_p = state.hand if (state.state_name == "SELECTING_HAND" and state.hand) else state.full_deck
        pool = [c for c in raw_p if not c.hidden and not c.debuff and not (deb_s and c.is_suit(deb_s, smeared=has_sm, ignore_debuff=True, flush_calc=False)) and not (plant_on and c.is_face(pareidolia=has_par, ignore_debuff=True))]
        in_h, pn_d = (state.state_name == "SELECTING_HAND" and bool(state.hand)), max(1.0, float(sum(1 for c in raw_p if not c.hidden)))
        _ph = lambda cnt: 1.0 if in_h else min(1.0, (max(8, int(state.hand_size or 8)) + 6.0) * cnt / pn_d)
        for c in active_c:
            ck = c.key
            if ck in ("c_empress", "c_heirophant", "c_magician"):
                if has_vamp: all_f *= min(1.5, (vamp_xm + 0.2) / max(1.0, vamp_xm)); vamp_xm += 0.2
                elif ck == "c_empress": peak_fs.append(min(2.8, max(1.05, (tot_m + 8.0 * retrig_s) / tot_m)))
                elif ck == "c_heirophant": peak_fs.append(min(2.6, max(1.05, (tot_c + 60.0 * retrig_s) / tot_c)))
                else: peak_fs.append(min(2.2, max(1.04, (tot_m + 24.0 * min(1.0, pn / 5.0) * retrig_s) / tot_m)))
            elif ck in ("c_death", "c_cryptid") and pool:
                nc_d = 2 if ck == "c_cryptid" else 1
                if (not has_vamp) and (ng := sum(1 for x in pool if x.is_glass)) > 0:
                    f_d = 1.0 + _ph(ng) * (min(6.0, max(1.25, (score_m * min(16.0, 2.0 ** retrig) + held_add + flat_jm) / tot_m)) - 1.0); peak_fs.extend([f_d] * nc_d)
                elif (np_c := sum(1 for x in pool if x.edition == "polychrome")) > 0:
                    f_d = 1.0 + _ph(np_c) * (min(3.5, max(1.15, (score_m * (1.5 ** min(3, retrig)) + held_add + flat_jm) / tot_m)) - 1.0); peak_fs.extend([f_d] * nc_d)
                elif (ns_c := sum(1 for x in pool if x.is_steel)) > 0:
                    f_d = 1.0 + _ph(ns_c) * (min(3.5, max(1.12, (held_m * steel_x + flat_jm) / tot_m)) - 1.0); held_fs.extend([f_d] * nc_d)
                elif ("j_baron" in lk and not plant_on) and (nk_c := sum(1 for x in pool if not x.is_stone and x.rank_id == 13)) > 0:
                    f_d = 1.0 + _ph(nk_c) * (min(2.5, max(1.10, (held_m * (1.5 ** (1 + n_mime)) + flat_jm) / tot_m)) - 1.0); held_fs.extend([f_d] * nc_d)
            elif (st_t := _SUIT_TAROT_MAP.get(ck)) and not _s_deb(st_t):
                if "j_blackboard" in lk and st_t in ("Spades", "Clubs"): peak_fs.append(1.35)
                elif prim_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five") or bool(lk & _SUIT_SYN_JOKERS[st_t]):
                    peak_fs.append(1.30 if bool(lk & {"j_bloodstone", "j_onyx_agate", "j_arrowhead", "j_ancient", "j_tribe"}) else 1.22)
    if has_cash_sc:
        cur_m, t_sell = int(state.money), min(50, sum(max(0, int(j.sell_cost)) for j in live))
        for c in active_c:
            if c.key == "c_hermit": cur_m += max(0, min(20, cur_m))
            elif c.key == "c_temperance": cur_m += t_sell
        if (dm_tot := max(0, cur_m) - max(0, int(state.money))) > 0:
            n_bull, n_boot = sum(1 for j in live if j.key == "j_bull"), sum(1 for j in live if j.key == "j_bootstraps")
            c_rat = (tot_c + 2.0 * dm_tot * n_bull) / tot_c if n_bull else 1.0
            m_rat = (tot_m + 2.0 * max(0, cur_m // 5 - max(0, int(state.money)) // 5) * n_boot) / tot_m if n_boot else 1.0
            all_f *= min(3.0, c_rat * m_rat)
    out_nj, out_jf = (len(peak_fs), min(6.0, math.prod(peak_fs) ** (1.0 / len(peak_fs)))) if peak_fs else (0, 1.0)
    if held_fs: out_nc, out_cf = len(held_fs), min(3.5, (math.prod(held_fs) ** (1.0 / len(held_fs))) * all_f)
    elif all_f > 1.001: out_nc, out_cf = 8, min(3.5, all_f)
    else: out_nc, out_cf = 0, 1.0
    return (out_nj, out_jf ** 0.65, out_nc, out_cf ** 0.65) if state.deck == "b_plasma" else (out_nj, out_jf, out_nc, out_cf)
def _apply_consumable_boost(trajs: List[List[float]], n_just: int, just_f: float, n_char: int, char_f: float, boss_key: str = "", just_f_rest: Optional[float] = None) -> List[List[float]]:
    if (n_just == 0 and n_char == 0) or (just_f <= 1.0 and char_f <= 1.0): return trajs
    boosted, jf2, np_w = [], (just_f if just_f_rest is None else just_f_rest), (0.2 if boss_key == "bl_hook" else 0.4)
    for hs in trajs:
        if not hs: boosted.append([]); continue
        out, order = list(hs), sorted(range(len(hs)), key=lambda i: hs[i], reverse=True)
        if n_just > 0 and just_f > 1.0:
            if len(hs) == 1: out[0] *= just_f ** min(2, n_just)
            else: out[order[0]] *= just_f; [out.__setitem__(i, out[i] * jf2) for i in order[1:n_just]]
        if n_char > 0 and char_f > 1.0: [out.__setitem__(i, out[i] * (char_f if rk < n_char else (1.0 + np_w * (char_f - 1.0)))) for rk, i in enumerate(order)]
        boosted.append(out)
    return boosted
def _madness_variants(state: GameState, jokers: Sequence[JokerCard], steps: int, prim_hand: str) -> List[List[JokerCard]]:
    if steps <= 0 or not any(not j.hidden and not j.debuff and j.key == "j_madness" for j in jokers): return [list(jokers)]
    base_cp = [copy.copy(j) for j in jokers]
    for j in base_cp: j.ability = dict(j.ability) if isinstance(j.ability, dict) else {}; j.ability.update({"x_mult": round(float(j.ability.get("x_mult") or j.ability.get("Xmult") or 1.0) + 0.5 * steps, 4)} if (not j.hidden and not j.debuff and j.key == "j_madness") else {})
    killable = sorted([j for j in base_cp if not j.hidden and not j.eternal and j.key != "j_madness"], key=lambda j: (JOKER_FUTURE_ROLES.get(j.key, (5.0, "util"))[0], sum(joker_live_scalars(j, state, prim_hand))))
    return [base_cp] if not killable else ([[j for j in base_cp if id(j) not in {id(x) for x in killable}]] if len(killable) <= steps else [[j for j in base_cp if id(j) not in {id(x) for x in killable[:steps]}], [j for j in base_cp if id(j) not in {id(x) for x in killable[-steps:]}]])
def _luchador_identifiable(jokers: Sequence[JokerCard], boss_key: str) -> Optional[JokerCard]:
    luch = next((j for j in jokers if not j.hidden and not j.debuff and not j.eternal and j.can_sell and j.key == "j_luchador"), None)
    if luch is None or boss_key != "bl_final_acorn" or len(jokers) <= 1: return luch
    sig = (luch.edition, int(luch.sell_cost), bool(luch.eternal), bool(luch.perishable), bool(luch.rental)); return luch if sum(1 for j in jokers if (j.edition, int(j.sell_cost), bool(j.eternal), bool(j.perishable), bool(j.rental)) == sig) == 1 else None
def _bones_save_prob(jokers: Sequence[JokerCard], is_heart: bool) -> float:
    live = [j for j in jokers if not j.hidden and not j.debuff] if is_heart else []; return 1.0 if (not is_heart or sum(1 for j in live if j.key == "j_mr_bones") >= 2) else (1.0 - 1.0 / max(1, len(live)))
def _eval_blind_with_mechanics(state: GameState, jokers: Sequence[JokerCard], prim_hand: str, target_chips: float, boss_blind: Optional[BlindInfo], n_samples: int, pre_chips: float, hands_ovr: Optional[int], disc_ovr: Optional[int], madness_steps: int, is_ante8_boss: bool, sig_cache: Optional[Dict[Any, Any]] = None, allow_cons_boost: bool = True, hand_size_bonus: int = 0) -> Tuple[float, float, float, float, List[List[float]], int, bool]:
    """Evaluate one blind with Madness, Luchador, Verdant Leaf, Glass/Steel, and Mr. Bones."""
    boss_active = boss_blind is not None and not boss_blind.disabled and not any(not j.hidden and not j.debuff and j.key == "j_chicot" for j in jokers); eff_boss = boss_blind if boss_active else None
    eff_bk, is_leaf, is_heart_base = (eff_boss.key if eff_boss is not None else ""), bool(eff_boss and eff_boss.key == "bl_final_leaf"), bool(eff_boss and eff_boss.key == "bl_final_heart")
    def _boost(tr: List[List[float]], jk: Sequence[JokerCard], bk: str) -> List[List[float]]:
        if not allow_cons_boost: return tr
        nj, jf, nc, cf = _consumable_boost_factors(state, jk, prim_hand, bk); return _apply_consumable_boost(tr, nj, jf, nc, cf, bk, _consumable_boost_factors(state, jk, prim_hand, bk, False)[1] if (nj >= 2 and any(not j.hidden and not j.debuff and j.key == "j_dusk" for j in jk)) else jf)
    def _with_bones(p: float, tr: Sequence[Sequence[float]], tgt: float, ha: int, jk: Sequence[JokerCard], heart_on: bool) -> float: return (p + _bones_save_prob(jk, heart_on) * (1.0 if is_ante8_boss else 0.50) * (p25 - p)) if (p < 0.999 and any(not j.hidden and not j.debuff and j.key == "j_mr_bones" for j in jk) and (p25 := _calibrate_trajs(tr, tgt * 0.25, ha, pre_chips)[0]) > p) else p
    variants, p_acc, q_acc, m_acc, s_acc, best_trajs, ha_base, j_overrode = _madness_variants(state, jokers, madness_steps, prim_hand), 0.0, 0.0, 0.0, 0.0, [], 4, False
    for idx_v, var_j in enumerate(variants):
        tr, ha_base = _run_sim(state, var_j, prim_hand, target_chips, n_samples, eff_boss, None, hands_ovr, disc_ovr, sig_cache, hand_size_bonus=hand_size_bonus); tr_eff = _boost(tr, var_j, eff_bk); best_trajs = tr_eff if idx_v == 0 else best_trajs
        p_v, q_v, m_v, s_v = _calibrate_trajs(tr_eff, target_chips, ha_base, pre_chips); p_acc += _with_bones(p_v, tr_eff, target_chips, ha_base, var_j, is_heart_base); q_acc += q_v; m_acc += m_v; s_acc += s_v
    nv = len(variants); best_p, best_q25, best_mean, best_saved = p_acc / nv, q_acc / nv, m_acc / nv, s_acc / nv
    if boss_active and boss_blind is not None:
        if (luch := _luchador_identifiable(jokers, boss_blind.key)) is not None:
            wo_luch, dis_tgt = [j for j in jokers if j is not luch], (target_chips / 3.0 if boss_blind.key == "bl_final_vessel" else (target_chips / 2.0 if boss_blind.key == "bl_wall" else target_chips))
            sc = target_chips / max(1.0, dis_tgt); tr_l, ha_l = _run_sim(state, wo_luch, prim_hand, dis_tgt, n_samples, None, max(0, int(state.money) + int(luch.sell_cost)), hands_ovr, disc_ovr, sig_cache, hand_size_bonus=hand_size_bonus); tr_l = _boost(tr_l, wo_luch, "")
            pl, q25l, ml, sl = _calibrate_trajs(tr_l, dis_tgt, ha_l, pre_chips); pl = _with_bones(pl, tr_l, dis_tgt, ha_l, wo_luch, False); live_j = [j for j in jokers if not j.hidden and not j.debuff]
            p_lu = (1.0 if sum(1 for j in live_j if not j.eternal and j.can_sell and j.key == "j_luchador") >= 2 else (1.0 - 1.0 / max(1, len(live_j)))) if (is_heart_base and hands_ovr is None) else 1.0
            pl_b, q25_b, m_b, s_b = p_lu * pl + (1.0 - p_lu) * best_p, p_lu * (q25l * sc) + (1.0 - p_lu) * best_q25, p_lu * (ml * sc) + (1.0 - p_lu) * best_mean, p_lu * sl + (1.0 - p_lu) * best_saved
            if (pl_b, q25_b, m_b) > (best_p, best_q25, best_mean): best_p, best_q25, best_mean, best_saved, best_trajs, ha_base, j_overrode = pl_b, q25_b, m_b, s_b, tr_l, ha_l, True
        if is_leaf and best_p < 0.99:
            for sj in sorted([j for j in jokers if not j.hidden and not j.eternal and j.can_sell], key=lambda x: (JOKER_FUTURE_ROLES.get(x.key, (4.0, "util"))[0], x.sell_cost)):
                wo_sj = [j for j in jokers if j is not sj]; tr_v, ha_v = _run_sim(state, wo_sj, prim_hand, target_chips, n_samples, None, max(0, int(state.money) + int(sj.sell_cost)), hands_ovr, disc_ovr, sig_cache, hand_size_bonus=hand_size_bonus); tr_v = _boost(tr_v, wo_sj, "")
                pv, q25v, mv, sv = _calibrate_trajs(tr_v, target_chips, ha_v, pre_chips); pv = _with_bones(pv, tr_v, target_chips, ha_v, wo_sj, False)
                if (pv, q25v, mv) > (best_p, best_q25, best_mean): best_p, best_q25, best_mean, best_saved, best_trajs, ha_base, j_overrode = pv, q25v, mv, sv, tr_v, ha_v, True
    return best_p, best_q25, best_mean, best_saved, best_trajs, ha_base, j_overrode
def _freeze_val(v: Any) -> Any: return tuple(sorted((str(k), _freeze_val(val) if isinstance(val, (dict, list, tuple)) else val) for k, val in v.items())) if isinstance(v, dict) else (tuple(_freeze_val(x) if isinstance(x, (dict, list, tuple)) else x for x in v) if isinstance(v, (list, tuple)) else v)
def _build_cache_key(state: GameState, prim_hand: str, next_slot: str, next_tgt: float, boss_key: str, raw_boss_tgt: float, boss_blind: Optional[BlindInfo], sig_cache: Optional[Dict[Any, Any]] = None, probe_next: bool = False) -> Tuple[Any, ...]:
    in_hand, vs, t = state.state_name == "SELECTING_HAND", state.vouchers, (state.targets if isinstance(state.targets, dict) else None)
    def _g(cn: str, k: Any, obj: Any, fn: Any) -> Any: c = sig_cache.setdefault(cn, {}) if sig_cache is not None else None; return fn() if c is None else (e[1] if (e := c.get(k)) is not None and e[0] is obj else c.setdefault(k, (obj, fn()))[1])
    j_tup = _g("_fs_j", id(state.jokers), state.jokers, lambda: tuple((j.key, j.hidden, j.debuff, j.edition, j.rarity, j.sell_cost, j.eternal, j.perishable, j.perish_tally, j.rental, j.can_sell, _g("_a", id(j.ability), j.ability, lambda a=j.ability: _freeze_val(a))) for j in state.jokers))
    has_obs = "v_observatory" in vs; v_sig: Any = has_obs if (not in_hand and int(state.base_hands or 0) > 0) else (has_obs, "v_grabber" in vs, "v_nacho_tong" in vs, "v_hieroglyph" in vs, "v_wasteful" in vs, "v_recyclomancy" in vs, "v_petroglyph" in vs)
    t_fr, b_deb = ((t.get("ancient_suit"), t.get("castle_suit"), t.get("idol_rank"), t.get("idol_suit"), t.get("mail_rank"), t.get("most_played_poker_hand"), t.get("to_do_hand")) if t else (None,) * 7), (() if boss_blind is None else _g("_a", id(boss_blind.debuff), boss_blind.debuff, lambda: _freeze_val(boss_blind.debuff)))
    h_sig = _g("_fs_h", (id(state.hands), in_hand, prim_hand), state.hands, lambda: (prim_hand, tuple((k, h.visible, h.level, h.chips, h.mult, h.l_chips, h.l_mult, h.played, h.played_this_round if in_hand else 0) for k, h in sorted(state.hands.items()))))
    d_sig = (_g("_fs_d", (id(state.full_deck), int(state.starting_deck_size)), state.full_deck, lambda: (int(state.starting_deck_size), len(state.full_deck), tuple((c.rank_id, c.suit, c.enhancement, c.edition, c.seal, c.bonus_chips, c.debuff, c.played_this_ante, c.hidden) for c in state.full_deck))), _g("_fs_hd", id(state.hand), state.hand, lambda: tuple((c.rank_id, c.suit, c.enhancement, c.edition, c.seal, c.debuff, c.hidden, c.forced_selection) for c in state.hand)) if in_hand else ())
    jug_cnt, has_cash_scaler = (state.tags.count("tag_juggle") if (not in_hand and state.tags) else 0), any(not j.hidden and not j.debuff and j.key in ("j_bull", "j_bootstraps") for j in state.jokers)
    j_sig = (j_tup, int(state.joker_slots), int(state.tarots_used), int(state.skips), int(state.total_hands_played), round(float(state.probabilities_normal or 1.0), 4), v_sig, state.deck, int(state.stake), int(state.ante), in_hand, round(float(state.chips or 0.0), 1) if in_hand else 0.0, (int(state.hands_played), int(state.discards_used)) if in_hand else (0, 0), int(state.hands_left if in_hand else state.base_hands), int(state.discards_left if in_hand else state.base_discards), int(state.hand_size), jug_cnt, t_fr)
    cons_sig = (bool(probe_next), tuple((c.key, c.set, c.name == "__probe__") for c in state.consumables if c.key in _CARD_BOOST_CONS or (has_cash_scaler and c.key in _CASH_BOOST_CONS) or (has_obs and c.set == "Planet"))) if state.consumables else (bool(probe_next),)
    return (j_sig, h_sig, d_sig, int(state.money) if has_cash_scaler else 0, (next_slot, boss_key, boss_blind.name if boss_blind else "", b_deb, bool(boss_blind and boss_blind.disabled), boss_blind.only_hand if boss_blind else None), (int(round(next_tgt)), int(round(raw_boss_tgt))), cons_sig)
def _boss_jokers_after_perish(jokers: Sequence[JokerCard], next_slot: str) -> Tuple[List[JokerCard], bool]:
    if next_slot == "Boss": return list(jokers), False
    b2b, out = (2 if next_slot == "Small" else 1), []
    for j in jokers:
        if j.perishable and (j.perish_tally if j.perish_tally is not None else 5) <= b2b and not j.debuff: jc = copy.copy(j); jc.debuff = True; out.append(jc)
        elif not j.debuff and j.key == "j_ice_cream" and isinstance(j.ability, dict) and isinstance(j.ability.get("extra"), dict) and float(j.ability["extra"].get("chips", 0) or 0) > 0: jc = copy.copy(j); jc.ability = {**j.ability, "extra": {**j.ability["extra"], "chips": max(0.0, float(j.ability["extra"].get("chips", 0) or 0) - 15.0 * b2b)}}; out.append(jc)
        elif not j.debuff and j.key == "j_popcorn" and isinstance(j.ability, dict) and float(j.ability.get("mult", 0) or 0) > 0: jc = copy.copy(j); jc.ability = {**j.ability, "mult": max(0.0, float(j.ability.get("mult", 0) or 0) - 4.0 * b2b)}; out.append(jc)
        elif not j.debuff and j.key == "j_turtle_bean": ab = j.ability if isinstance(j.ability, dict) else {}; ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else None; nh = (int(ex["h_size"]) if (ex and ex.get("h_size") is not None) else (int(ab["h_size"]) if ab.get("h_size") is not None else 5)) - b2b; jc = copy.copy(j); jc.debuff = nh <= 0; jc.ability = ({**ab, "extra": {**ex, "h_size": max(0, nh)}} if ex is not None else {**ab, "h_size": max(0, nh)}); out.append(jc)
        elif not j.debuff and j.key in ("j_selzer", "j_seltzer"): ab = j.ability if isinstance(j.ability, dict) else {}; ex = ab.get("extra"); nh = _sz_rem(j) - 3 * b2b; jc = copy.copy(j); jc.debuff = nh <= 0; jc.ability = {**ab, "extra": ({**ex, "hands": max(0, nh)} if isinstance(ex, dict) else max(0, nh))}; out.append(jc)
        elif not j.debuff and j.key == "j_hit_the_road" and isinstance(j.ability, dict) and float(j.ability.get("x_mult") or j.ability.get("Xmult") or 1.0) > 1.0: jc = copy.copy(j); jc.ability = {**j.ability, "x_mult": 1.0, **({"Xmult": 1.0} if "Xmult" in j.ability else {})}; out.append(jc)
        else: out.append(j)
    return out, any(a is not b for a, b in zip(out, jokers))
def evaluate_combat(state: GameState, n_samples: int = 16, cache: Optional[Dict[Any, Any]] = None, need_clean: bool = True, sig_cache: Optional[Dict[Any, Any]] = None, probe_next: bool = False) -> CombatStats:
    """Evaluate exact next-blind & current-Ante-Boss survival probabilities and Ante 8 ratios."""
    if state.state_name == "SELECTING_HAND" and any(j.hidden for j in state.jokers): state = _effective_eval_state(state)[0]
    if sig_cache is not None:
        nb_c, nb_k = sig_cache.setdefault("_fs_nb", {}), (state.state_name, int(state.ante), int(state.stake), state.deck, state.blind_on_deck, id(state.blind), id(state.blind_choices), any(not j.hidden and not j.debuff and j.key == "j_chicot" for j in state.jokers))
        if (nbe := nb_c.get(nb_k)) is not None and nbe[0] is state.blind and nbe[1] is state.blind_choices: nb_res, bl_pk = nbe[2], nbe[3]
        else: nb_res, bl_pk = next_blind_info(state), ((state.blind.key, state.blind.name, str(state.blind.debuff.get("suit") or "")) if state.effective_blind_active() else None); nb_c[nb_k] = (state.blind, state.blind_choices, nb_res, bl_pk)
        next_slot, next_tgt, boss_key, raw_boss_tgt, boss_blind = nb_res; ph_c, ph_k = sig_cache.setdefault("_fs_ph", {}), (id(state.full_deck), id(state.hands), tuple(j.key for j in state.jokers if not j.hidden and not j.debuff and j.key in _PRIM_J_KEYS), state.deck, int(state.ante) <= 3, int(state.hand_size or 8), bl_pk)
        prim_hand = pe[2] if (pe := ph_c.get(ph_k)) is not None and pe[0] is state.full_deck and pe[1] is state.hands else ph_c.setdefault(ph_k, (state.full_deck, state.hands, infer_primary_hand(state)[0]))[2]
    else: prim_hand, (next_slot, next_tgt, boss_key, raw_boss_tgt, boss_blind) = infer_primary_hand(state)[0], next_blind_info(state)
    n_s, ckey = max(1, int(n_samples)), (_build_cache_key(state, prim_hand, next_slot, next_tgt, boss_key, raw_boss_tgt, boss_blind, sig_cache=sig_cache, probe_next=probe_next) if cache is not None else None)
    if cache is not None and (((ce := cache.get(ckey)) is not None and ce[0] >= n_s) or ((not need_clean) and (ce := cache.get((ckey, False))) is not None and ce[0] >= n_s)): return ce[1]
    in_hand = state.state_name == "SELECTING_HAND"; pre_chips, hands_ovr, disc_ovr = (float(state.chips or 0.0) if in_hand else 0.0), (max(1, int(state.hands_left)) if in_hand else None), (max(0, int(state.discards_left)) if in_hand else None)
    juggle_bonus = (3 * state.tags.count("tag_juggle")) if (not in_hand and state.tags and "tag_juggle" in state.tags) else 0
    vanilla_2x, (boss_jokers, perish_changed) = max(300.0, float(base_blind_amount(int(state.ante), int(state.stake))) * (2.0 if state.deck == "b_plasma" else 1.0) * 2.0), _boss_jokers_after_perish(state.jokers, next_slot)
    mad_next, mad_boss, live_bk = (1 if (not in_hand and next_slot in ("Small", "Big")) else 0), ((2 if next_slot == "Small" else (1 if next_slot == "Big" else 0)) - (1 if (in_hand and next_slot in ("Small", "Big")) else 0)), {j.key for j in boss_jokers if not j.hidden and not j.debuff}
    has_cash_sc, has_chicot_b, has_mad_b, has_mr_bones, has_matador, has_burg_b = bool(live_bk & {"j_bull", "j_bootstraps"}), "j_chicot" in live_bk, "j_madness" in live_bk, "j_mr_bones" in live_bk, "j_matador" in live_bk, "j_burglar" in live_bk
    boss_active_b = boss_blind is not None and not boss_blind.disabled and not has_chicot_b
    pure_target_boss = (not boss_active_b) or (boss_key != "bl_final_leaf" and _luchador_identifiable(boss_jokers, boss_key) is None and (boss_key in ("bl_wall", "bl_final_vessel") or (boss_key == "bl_water" and has_burg_b) or (not has_matador and ((boss_key == "bl_tooth" and not has_cash_sc) or (boss_key == "bl_ox" and int(state.money) < 8 and not has_cash_sc)))))
    if next_slot == "Boss":
        p_boss, q25_boss, mean_boss, saved_next, boss_trajs, ha_b, j_ovr = _eval_blind_with_mechanics(state, boss_jokers, prim_hand, next_tgt, boss_blind, n_s, pre_chips, hands_ovr, disc_ovr, 0, int(state.ante) == 8, sig_cache, allow_cons_boost=(not probe_next), hand_size_bonus=juggle_bonus)
        p_next, q25_next, mean_next, p_clean_2x, mean_clean = p_boss, q25_boss, mean_boss, p_boss, mean_boss
        if need_clean and (in_hand or (boss_blind is not None and not boss_blind.disabled)):
            has_boost_c = (not probe_next) and any((c.key in _CARD_BOOST_CONS or (has_cash_sc and c.key in _CASH_BOOST_CONS)) and c.name != "__probe__" for c in state.consumables)
            if pure_target_boss and not j_ovr and not in_hand and not has_boost_c: p_clean_2x, _, mean_clean, _ = _calibrate_trajs(boss_trajs, vanilla_2x, ha_b, 0.0)
            else:
                clc = sig_cache.setdefault("_fs_cl", {}) if (sig_cache is not None and ckey is not None and not in_hand) else None; clk = (ckey[0], ckey[1], ckey[2], ckey[3], ckey[6], n_s) if clc is not None else None
                tr_clean, ha_clean = clc[clk] if (clk is not None and clk in clc) else _run_sim(state, state.jokers, prim_hand, vanilla_2x, n_s, None, sig_cache=sig_cache, hand_size_bonus=juggle_bonus)
                if clk is not None and clk not in clc: clc[clk] = (tr_clean, ha_clean)
                p_clean_2x, _, mean_clean, _ = _calibrate_trajs(tr_clean, vanilla_2x, ha_clean, 0.0); mean_clean = _calibrate_trajs(_apply_consumable_boost(tr_clean, *_consumable_boost_factors(state, state.jokers, prim_hand, "")), vanilla_2x, ha_clean, 0.0)[2] if (in_hand and state.consumables) else mean_clean
    else:
        p_next, q25_next, mean_next, saved_next, clean_trajs, ha_clean, _ = _eval_blind_with_mechanics(state, state.jokers, prim_hand, next_tgt, None, n_s, pre_chips, hands_ovr, disc_ovr, mad_next, False, sig_cache, allow_cons_boost=(not probe_next), hand_size_bonus=juggle_bonus); mean_clean = mean_next
        if not perish_changed and not in_hand and not probe_next and juggle_bonus == 0 and pure_target_boss and not has_mad_b and (raw_boss_tgt <= next_tgt * 1.05 or (q25_next >= raw_boss_tgt and "j_card_sharp" not in live_bk)):
            p_boss, q25_boss, mean_boss, _ = _calibrate_trajs(clean_trajs, raw_boss_tgt, ha_clean, 0.0)
            if p_boss < 0.99 and has_mr_bones and (p_25 := _calibrate_trajs(clean_trajs, raw_boss_tgt * 0.25, ha_clean, 0.0)[0]) > p_boss: sp = _bones_save_prob(boss_jokers, boss_active_b and boss_key == "bl_final_heart"); p_boss += (sp if int(state.ante) == 8 else 0.50 * sp) * (p_25 - p_boss)
        else: p_boss, q25_boss, mean_boss, _, _, _, _ = _eval_blind_with_mechanics(state, boss_jokers, prim_hand, raw_boss_tgt, boss_blind, n_s, 0.0, None, None, mad_boss, int(state.ante) == 8, sig_cache, allow_cons_boost=True, hand_size_bonus=0); mean_clean = mean_boss if (in_hand and pure_target_boss and not perish_changed and not has_mad_b) else mean_clean
        p_clean_2x, tr_cm = 1.0, (_run_sim(state, state.jokers, prim_hand, vanilla_2x, n_s, None, sig_cache=sig_cache, hand_size_bonus=0) if (in_hand and need_clean and not (pure_target_boss and not perish_changed and not has_mad_b)) else None); mean_clean = _calibrate_trajs(_apply_consumable_boost(tr_cm[0], *_consumable_boost_factors(state, state.jokers, prim_hand, "")) if state.consumables else tr_cm[0], vanilla_2x, tr_cm[1], 0.0)[2] if tr_cm is not None else mean_clean
        if boss_active_b and p_boss < 0.85: tr_c2, ha_c2 = tr_cm if (tr_cm is not None and not perish_changed) else (_run_sim(state, boss_jokers, prim_hand, vanilla_2x, n_s, None, sig_cache=sig_cache, hand_size_bonus=0) if (perish_changed or pre_chips > 0.0 or hands_ovr is not None or juggle_bonus > 0) else (clean_trajs, ha_clean)); p_clean_2x = _calibrate_trajs(tr_c2, vanilla_2x, ha_c2, 0.0)[0]
    a8_base, has_boss_counter = float(base_blind_amount(8, int(state.stake))), bool(boss_active_b and ((boss_key == "bl_final_vessel" and p_boss < 0.90) or (p_boss < 0.85 and p_clean_2x > p_boss + 0.12)))
    stats = CombatStats(p_next=float(p_next), q25_next=float(q25_next), mean_next=float(mean_next), hands_saved=float(saved_next), p_boss=float(p_boss), q25_boss=float(q25_boss), mean_boss=float(mean_boss), ante8_2x_ratio=float(mean_clean / max(1.0, a8_base * (4.0 if state.deck == "b_plasma" else 2.0))), ante8_6x_ratio=float(mean_clean / max(1.0, a8_base * (12.0 if state.deck == "b_plasma" else 6.0))), has_boss_counter=has_boss_counter, next_target=float(next_tgt), boss_target=float(raw_boss_tgt))
    if cache is not None and ckey is not None:
        if len(cache) >= _CACHE_MAX: [cache.pop(next(iter(cache)), None) for _ in range(256)]
        if (pe := cache.get(wk := (ckey if need_clean else (ckey, False)))) is None or n_s >= pe[0]: cache[wk] = (n_s, stats)
    return stats
