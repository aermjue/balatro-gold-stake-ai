"""Dual-mode value models: analytical BootstrapValueV0 and PyTorch BalatroValueNet."""
from __future__ import annotations
import math, operator; from pathlib import Path; from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from balatro_ai.engine.cards import GameState, base_blind_amount
from balatro_ai.engine.joker_metadata import BLUEPRINT_INCOMPATIBLE_KEYS, HAND_LOCKED_XMULT
from balatro_ai.sim.catalog import BASE_HANDS, JOKERS
from balatro_ai.solver_v2.fast_sim import CombatStats, next_blind_info
from balatro_ai.solver_v2.features import BLIND_VOCAB_SIZE, CONS_VOCAB_SIZE, FEATURE_VERSION, GLOBAL_DIM, JOKER_VOCAB, JOKER_VOCAB_SIZE, MAX_CONSUMABLES, MAX_JOKERS, NUM_HANDS, NUM_VOUCHERS, SIM_DIM, VOUCHER_INDEX, _ECON_EVAL_KEYS, _STATE_DEP_SCALAR, encode_owned_states_batch
from balatro_ai.solver_v2.semantics import PLANET_HAND_MAP, effective_interest_cap, expected_joker_econ_per_round, infer_primary_hand, joker_live_scalars, joker_semantic_vec

_SCALE_READY_KEYS = frozenset({"j_steel_joker", "j_drivers_license", "j_lucky_cat", "j_glass", "j_hit_the_road", "j_throwback", "j_obelisk", "j_madness", "j_baron"})
_SLOT_REM_FRAC, _SLOT_ROUNDS, _PRIM_SCORED_CNT = {"Small": 0.85, "Big": 0.55, "Boss": 0.25}, {"Small": 3, "Big": 2, "Boss": 1}, {"High Card": 1.0, "Pair": 2.0, "Two Pair": 4.0, "Three of a Kind": 3.0, "Four of a Kind": 4.0}
_PRIM_HANDS = ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House", "Four of a Kind")
_SUIT_SPECS = {"j_greedy_joker": ("Diamonds", "s_mult", 0.0, 3.0), "j_lusty_joker": ("Hearts", "s_mult", 0.0, 3.0), "j_wrathful_joker": ("Spades", "s_mult", 0.0, 3.0), "j_gluttenous_joker": ("Clubs", "s_mult", 0.0, 3.0), "j_arrowhead": ("Spades", "", 50.0, 0.0), "j_onyx_agate": ("Clubs", "", 0.0, 7.0), "j_bloodstone": ("Hearts", "", 0.0, 0.0)}
_SUIT_TRIG_KEYS, _SHORT_DECAY_FLAT = frozenset(_SUIT_SPECS) | {"j_ancient"}, frozenset({"j_popcorn", "j_ice_cream"})
_TRIG_CARD_KEYS = _SUIT_TRIG_KEYS | {"j_photograph", "j_triboulet", "j_scary_face", "j_smiley", "j_fibonacci", "j_even_steven", "j_odd_todd", "j_scholar", "j_walkie_talkie"}
_HIGH_CONS = frozenset({"c_death", "c_hanged_man", "c_justice", "c_chariot", "c_fool", "c_hermit", "c_temperance", "c_immolate", "c_cryptid", "c_trance", "c_deja_vu", "c_medium", "c_talisman", "c_aura", "c_high_priestess", "c_soul", "c_black_hole"})
_MID_CONS = frozenset({"c_emperor", "c_magician", "c_empress", "c_heirophant", "c_strength", "c_judgement", "c_wraith", "c_wheel_of_fortune"})
_HAND_ONLY_CONS = frozenset({"c_magician", "c_empress", "c_heirophant", "c_lovers", "c_chariot", "c_justice", "c_devil", "c_tower", "c_strength", "c_hanged_man", "c_death", "c_star", "c_moon", "c_sun", "c_world", "c_talisman", "c_aura", "c_deja_vu", "c_trance", "c_medium", "c_cryptid", "c_immolate", "c_sigil", "c_ouija", "c_familiar", "c_grim", "c_incantation"})
_HAND_CONTAINS = {"Pair": HAND_LOCKED_XMULT["j_duo"], "Two Pair": ("Two Pair", "Full House", "Flush House"), "Three of a Kind": HAND_LOCKED_XMULT["j_trio"], "Four of a Kind": HAND_LOCKED_XMULT["j_family"], "Straight": HAND_LOCKED_XMULT["j_order"], "Flush": HAND_LOCKED_XMULT["j_tribe"]}
_RANK_SET_SPECS = {"j_fibonacci": (2, 0.0, 8.0, 20), "j_even_steven": (3, 0.0, 4.0, 20), "j_odd_todd": (4, 31.0, 0.0, 20), "j_scholar": (5, 20.0, 4.0, 4), "j_walkie_talkie": (6, 10.0, 4.0, 8)}
_SCALE_XM_RATE = {"j_hologram": 0.36, "j_constellation": 0.22, "j_vampire": 0.24, "j_campfire": 0.30, "j_yorick": 0.34, "j_caino": 0.26, "j_madness": 0.35, "j_glass": 0.22, "j_lucky_cat": 0.18, "j_obelisk": 0.20, "j_steel_joker": 0.15, "j_drivers_license": 0.16, "j_throwback": 0.12, "j_hit_the_road": 0.12}
_VOUCHER_VAL = {"v_directors_cut": 0.42, "v_retcon": 0.38, "v_reroll_surplus": 0.36, "v_reroll_glut": 0.26, "v_overstock_norm": 0.34, "v_overstock_plus": 0.26, "v_telescope": 0.35, "v_observatory": 0.28, "v_clearance_sale": 0.34, "v_liquidation": 0.28, "v_hone": 0.20, "v_glow_up": 0.22, "v_crystal_ball": 0.22, "v_omen_globe": 0.18, "v_tarot_merchant": 0.10, "v_planet_merchant": 0.10}
_PRIM_JOKER_DEPS = frozenset({"j_smeared", "j_four_fingers", "j_burnt", "j_trousers", "j_half", "j_runner", "j_order", "j_shortcut", "j_tribe", "j_ancient", "j_bloodstone", "j_arrowhead", "j_onyx_agate", "j_crafty", "j_droll", "j_duo", "j_card_sharp", "j_supernova", "j_green_joker", "j_ride_the_bus", "j_square", "j_jolly", "j_sly", "j_stuntman", "j_baron", "j_trio", "j_zany", "j_wily", "j_family", "j_blackboard", "j_rough_gem", "j_lusty_joker", "j_greedy_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_burglar", "j_pareidolia"})
_DECK_ECON_KEYS = frozenset({"j_cloud_9", "j_faceless", "j_business", "j_reserved_parking", "j_rough_gem", "j_ticket", "j_sixth_sense"})
_DECK_DEP_KEYS = frozenset({"j_steel_joker", "j_drivers_license", "j_blue_joker", "j_stone", "j_erosion", "j_blackboard", "j_baron", "j_shoot_the_moon", "j_lucky_cat", "j_glass", "j_hit_the_road"})
_ECON_ACTIVE_KEYS, _RET_SPEC = _ECON_EVAL_KEYS | {"j_burglar"}, {"j_hanging_chad": (0, 2.0), "j_sock_and_buskin": (1, 1.0), "j_hack": (2, 1.0), "j_dusk": (3, 1.0), "j_selzer": (4, 1.0), "j_seltzer": (4, 1.0)}
_J_TYPE_MAP, _BOSS_DEB_SUIT = {k: str(((v.get("config") or {}).get("type")) or "") for k, v in JOKERS.items()}, {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}
_SEAL_I, _ED_I, _SUIT_I, _ENH_I = {"Blue": 0, "Red": 1, "Purple": 2, "Gold": 3}, {"foil": 11, "holo": 12, "polychrome": 13}, {"Spades": 14, "Hearts": 15, "Clubs": 16, "Diamonds": 17}, {"m_steel": 4, "m_glass": 5, "m_gold": 6, "m_mult": 9, "m_lucky": 10}
_ED_BONUS, _LOG1P, _IS_OP = {"polychrome": (1.5, 0.0, 0.0), "foil": (1.0, 50.0, 0.0), "holo": (1.0, 0.0, 10.0)}, tuple(math.log1p(i) for i in range(65)), operator.is_
def _mk_jm(jk: str) -> Tuple[Any, ...]:
    jt = _J_TYPE_MAP.get(jk, "")
    return (tuple(float(x) for x in joker_semantic_vec(jk)), jt, _RET_SPEC.get(jk), jk in _TRIG_CARD_KEYS, jk in _SUIT_TRIG_KEYS, jk in _SHORT_DECAY_FLAT, jk in _SCALE_READY_KEYS, _SCALE_XM_RATE.get(jk, 0.18), jk in ("j_photograph", "j_triboulet", "j_ancient", "j_bloodstone"), jk not in HAND_LOCKED_XMULT, jk in _STATE_DEP_SCALAR, (jt in _HAND_CONTAINS and jk not in HAND_LOCKED_XMULT) or jk in ("j_acrobat", "j_blackboard", "j_seeing_double", "j_baron"))
_JM: Dict[str, Tuple[Any, ...]] = {jk: _mk_jm(jk) for jk in JOKERS}
_DEF_ED = (1.0, 0.0, 0.0)
def _cfg_extra_num(j: Any, field: str = "", default: float = 0.0) -> float:
    ab = j.ability if isinstance(j.ability, dict) else {}
    for src in (ab.get("extra"), ((JOKERS.get(j.key) or {}).get("config") or {}).get("extra")):
        if isinstance(src, dict) and field and src.get(field) is not None: return float(src[field])
        if isinstance(src, (int, float)) and not isinstance(src, bool): return float(src)
    return default

def _deck_summary(full_deck: Sequence[Any], dc: Dict[Any, Any]) -> Tuple[int, ...]:
    if (entry := dc.get(fd_id := id(full_deck))) is not None and entry[0] is full_deck: return entry[1]
    n_fd = len(full_deck)
    if n_fd > 1 and (be := dc.get(("_b", n_fd - 1))) is not None and all(map(_IS_OP, be[0], full_deck)):
        v, n_vis, rk, cards = list(be[1]), be[2], list(be[3]), (full_deck[-1],)
    else: v, n_vis, rk, cards = [0] * 36, 0, [0] * 15, full_deck
    seal_g, enh_g, ed_g, suit_g = _SEAL_I.get, _ENH_I.get, _ED_I.get, _SUIT_I.get
    for c in cards:
        if c.hidden or c.debuff: continue
        n_vis += 1; enh = c.enhancement; v[8] += int(c.bonus_chips or 0)
        if (si := seal_g(c.seal)) is not None: v[si] += 1
        if (eni := enh_g(enh)) is not None: v[eni] += 1; v[7] += int(eni >= 9)
        elif enh in ("m_bonus", "m_stone", "m_wild"): v[8] += (30 if enh == "m_bonus" else (50 if enh == "m_stone" else 0)); v[7] += 1
        if (ei := ed_g(c.edition)) is not None: v[ei] += 1
        if enh == "m_stone":
            if (ui := suit_g(c.suit)) is not None: v[ui + 18] += 1
            continue
        rid = int(c.rank_id or 0); v[30] += int(c.base_chips or 0)
        if (ui := suit_g(c.suit)) is not None: v[ui + 2] += 1
        if 11 <= rid <= 13: v[20] += 1; v[21] += int(rid >= 12); v[22] += int(rid == 13); v[23] += int(rid == 11)
        if rid in (2, 3, 5, 8, 14): v[24] += 1
        if 2 <= rid <= 10: v[25] += 1 - (rid & 1); v[26] += rid & 1; v[28] += int(rid in (4, 10)); v[29] += int(rid <= 5)
        elif rid == 14: v[26] += 1; v[27] += 1
        if 0 < rid <= 14: rk[rid] += 1; v[31] = v[31] or int(rk[rid] >= 6)
    v[14], v[15] = max(1, n_vis), n_fd; out = tuple(v)
    dc[fd_id] = (full_deck, out); dc[("_b", n_fd)] = (full_deck, out, n_vis, tuple(rk)); return out

def _calc_card_trig(ds: Tuple[int, ...], eff_trigs: Sequence[Any], prim_hand: str, dom_suit: str, slot: str, bkey: str, b_hands: int, b_disc: int, prob_mult: float, has_sm: bool, has_par: bool, has_sp: bool, has_vamp: bool, rt: Sequence[float]) -> Tuple[float, float, float]:
    (_, red_s, _, _, _, glass, _, _, bchip_sum, mult_c, lucky_c, foil_c, holo_c, poly_c, n_vis, _, sp, he, cl, di, faces, kq, _, _, fib, even, odd, aces, c410, hack25, base_csum, _, _, _, _, _) = ds
    chad_x, sock_x, hack_x, dusk_x, selzer_x = rt; n_sc = min(5.0, _PRIM_SCORED_CNT.get(prim_hand, 5.0) + (1.5 if has_sp and _PRIM_SCORED_CNT.get(prim_hand, 5.0) < 5.0 else 0.0))
    all_ret, boss_deb_suit, boss_plant = selzer_x + (dusk_x / max(1.0, float(b_hands))) + (red_s / n_vis), _BOSS_DEB_SUIT.get(bkey if slot == "Boss" else "", ""), (slot == "Boss" and bkey == "bl_plant")
    face_frac = 0.0 if (boss_plant and not has_par) else (1.0 if (has_par and not boss_plant) else min(1.0, (faces / n_vis) * (1.45 if n_sc >= 2 else 1.2)))
    avg_trig = n_sc * (1.0 + all_ret) + chad_x + sock_x * n_sc * face_frac + hack_x * n_sc * (hack25 / n_vis)
    trig_c, trig_m = ((base_csum + bchip_sum) / n_vis + 50.0 * foil_c / n_vis) * avg_trig, ((4.0 * mult_c + 20.0 * min(1.0, prob_mult / 5.0) * lucky_c + 10.0 * holo_c) / n_vis) * avg_trig * (0.0 if has_vamp else 1.0)
    trig_xm = (2.0 ** min(5.0, (0.0 if (has_vamp or glass == 0) else min(0.92, 1.0 - (1.0 - glass / n_vis) ** (8.0 + 2.5 * b_disc))) * (1.0 + (chad_x if n_sc >= 1 else 0.0) * 0.55 + all_ret) + max(0.0, glass - 1) * (1.0 / n_vis) * n_sc * 0.7)) * (1.5 ** min(4.0, poly_c / n_vis * avg_trig))
    if not eff_trigs: return trig_c, trig_m, trig_xm
    suit_cnts = {"Spades": sp + cl if has_sm else sp, "Clubs": sp + cl if has_sm else cl, "Hearts": he + di if has_sm else he, "Diamonds": he + di if has_sm else di}
    rank_fracs, fh_mul = (faces / n_vis, kq / n_vis, fib / n_vis, even / n_vis, odd / n_vis, aces / n_vis, c410 / n_vis), n_sc * face_frac * (1.0 + all_ret + sock_x) + chad_x * min(1.0, face_frac * 1.3)
    for ej in eff_trigs:
        k = ej.key
        if k == "j_photograph" and not boss_plant: pf = 1.0 if has_par else min(0.95, 1.0 - (1.0 - max(0.05, faces / n_vis)) ** max(1.6, n_sc * 1.15)); trig_xm *= (1.0 - pf) + pf * min(16.0, max(1.0, _cfg_extra_num(ej, default=2.0)) ** (1.0 + chad_x + sock_x + all_ret))
        elif k == "j_triboulet" and not boss_plant: trig_xm *= min(64.0, max(1.0, _cfg_extra_num(ej, default=2.0)) ** min(n_sc, n_sc * (kq / n_vis) * 1.35 * (1.0 + all_ret + sock_x) + chad_x * min(1.0, kq / n_vis * 1.5)))
        elif k == "j_ancient": trig_xm *= min(64.0, max(1.0, _cfg_extra_num(ej, default=1.5)) ** ((n_sc * (0.72 if has_sm else 0.45) if prim_hand == "Flush" else n_sc * (0.50 if has_sm else 0.25)) * (1.0 + all_ret) + chad_x * (0.50 if has_sm else 0.25)))
        elif k == "j_bloodstone" and boss_deb_suit != "Hearts": p_bs, h_fr = min(1.0, prob_mult / max(1.0, _cfg_extra_num(ej, "odds", 2.0))), min(1.0, suit_cnts["Hearts"] / n_vis); trig_xm *= min(32.0, ((1.0 - p_bs) + p_bs * max(1.0, _cfg_extra_num(ej, "Xmult", 1.5))) ** (n_sc * (0.90 if prim_hand == "Flush" and (dom_suit == "Hearts" or has_sm) else h_fr * 1.25) * (1.0 + all_ret) + chad_x * h_fr))
        elif k == "j_scary_face" and not boss_plant: trig_c += _cfg_extra_num(ej, default=30.0) * fh_mul
        elif k == "j_smiley" and not boss_plant: trig_m += _cfg_extra_num(ej, default=5.0) * fh_mul
        elif k in _SUIT_SPECS and k != "j_bloodstone" and boss_deb_suit != _SUIT_SPECS[k][0]:
            su, fld, dc_v, dm_v = _SUIT_SPECS[k]; s_fr = min(1.0, suit_cnts[su] / n_vis); hits = n_sc * (0.90 if (prim_hand == "Flush" and (dom_suit == su or has_sm or s_fr >= 0.35)) else min(1.0, s_fr * (1.30 if su == dom_suit else 0.95))) * (1.0 + all_ret) + chad_x * s_fr
            if dc_v: trig_c += _cfg_extra_num(ej, fld, dc_v) * hits
            if dm_v: trig_m += _cfg_extra_num(ej, fld, dm_v) * hits
        elif k in _RANK_SET_SPECS:
            ri, cv, mv, bkc = _RANK_SET_SPECS[k]; rf = rank_fracs[ri]; hits = min(1.0, rf * 1.25) * n_sc * (1.0 + all_ret) + chad_x * min(1.0, rf * 1.35) + (hack_x * min(n_sc, n_sc * (min(hack25, bkc) / n_vis)) * 0.65 if k != "j_scholar" else 0.0)
            if cv: trig_c += _cfg_extra_num(ej, "chips", cv) * hits
            if mv: trig_m += (_cfg_extra_num(ej, "mult", mv) if k in ("j_scholar", "j_walkie_talkie") else _cfg_extra_num(ej, default=mv)) * hits
    return trig_c, trig_m, trig_xm

def _j_board_meta(state: GameState, jc_c: Dict[Any, Any], vc_c: Dict[int, Any]) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
    jid, vid = id(state.jokers), id(state.vouchers)
    if (je := jc_c.get(jid)) is not None and je[0] is state.jokers: j_info = je[1]
    elif (je2 := jc_c.get(jk_t := tuple(id(j) for j in state.jokers))) is not None and len(je2[0]) == len(state.jokers) and all(map(_IS_OP, je2[0], state.jokers)):
        j_info = je2[1]; jc_c[jid] = (state.jokers, j_info)
    else:
        live_j = [j for j in state.jokers if not j.hidden and not j.debuff]; lf = {j.key for j in live_j}
        j_info = (live_j, lf, [j for j in live_j if j.key not in ("j_blueprint", "j_brainstorm") and j.key not in BLUEPRINT_INCOMPATIBLE_KEYS], "j_chicot" in lf, bool(lf & _DECK_DEP_KEYS), bool(lf & {"j_bull", "j_bootstraps", "j_to_the_moon", "j_vagabond"}), bool(lf & _ECON_ACTIVE_KEYS), sum(1 for j in live_j if j.key == "j_burglar"), sum(1 for j in live_j if j.key == "j_oops"), sum(1 for j in live_j if j.key == "j_drunkard") + 3 * sum(1 for j in live_j if j.key == "j_merry_andy"), tuple(j.key for j in live_j if j.key in _PRIM_JOKER_DEPS), jk_t, ("j_smeared" in lf, "j_pareidolia" in lf, "j_splash" in lf, "j_vampire" in lf, "j_supernova" in lf or "j_card_sharp" in lf, "j_fortune_teller" in lf, "j_throwback" in lf, "j_blueprint" in lf or "j_brainstorm" in lf, "j_perkeo" in lf, "j_vagabond" in lf, "j_constellation" in lf or "j_campfire" in lf))
        jc_c[jid] = (state.jokers, j_info); jc_c[jk_t] = (tuple(state.jokers), j_info)
    if (ve := vc_c.get(vid)) is not None and ve[0] is state.vouchers: return j_info, ve[1]
    vs = set(state.vouchers); v_info = (vs, sum(_VOUCHER_VAL.get(vk, 0.0) for vk in vs), ("v_grabber" in vs) + ("v_nacho_tong" in vs) - ("v_hieroglyph" in vs), ("v_wasteful" in vs) + ("v_recyclomancy" in vs) - ("v_petroglyph" in vs), "v_observatory" in vs, 100 if "v_money_tree" in vs else (50 if "v_seed_money" in vs else 0))
    vc_c[vid] = (state.vouchers, v_info); return j_info, v_info

def _j_eff_vals(j: Any, state: GameState, prim_hand: str, jsc: Dict[Any, Any], jm_t: Tuple[Any, ...], edm: float, c_ed: float, m_ed: float, bb_frac: float, b_hands: int, slot: str, bkey: str, kings: int, has_sm: bool, has_sp: bool) -> Tuple[float, float, float]:
    jk = j.key
    if not jm_t[10]:
        if (je := jsc.get(jk_c := (jk, j.edition, id(j.ability), prim_hand))) is not None and je[0] is j.ability: jc, jm, jxm = je[1]
        else: jc, jm, jxm = joker_live_scalars(j, state, prim_hand); jsc[jk_c] = (j.ability, (jc, jm, jxm))
    else: jc, jm, jxm = joker_live_scalars(j, state, prim_hand)
    jt = str(j.ability.get("type") or "") if (isinstance(j.ability, dict) and j.ability.get("type")) else jm_t[1]
    if jt in _HAND_CONTAINS and prim_hand not in _HAND_CONTAINS[jt] and jm_t[9]:
        kw = 0.16 if (prim_hand in ("High Card", "Pair") and jt == "Two Pair") else 0.08; jc, jm = c_ed + kw * max(0.0, jc - c_ed), m_ed + kw * max(0.0, jm - m_ed)
    if jk == "j_acrobat" and not (state.state_name == "SELECTING_HAND" and int(state.hands_left) <= 1): jxm = (((1.0 if (slot == "Boss" and bkey == "bl_needle") else float(max(1, b_hands))) + 2.0) / (1.0 if (slot == "Boss" and bkey == "bl_needle") else float(max(1, b_hands)))) * edm
    if jk == "j_blackboard" and bb_frac < 0.75: jxm = (1.0 + (max(1.0, jxm / edm) - 1.0) * min(1.0, (bb_frac / 0.75) ** 2.2)) * edm
    if jk == "j_seeing_double" and prim_hand == "Flush" and not (has_sm or has_sp): jxm = 1.15 * edm
    if jk == "j_baron" and kings < 5 and float((j.ability or {}).get("x_mult", 1.0) or 1.0) <= 1.3: jxm = min(jxm, 1.10) * edm
    return jc, jm, jxm

_PRIM_CACHE: Dict[Any, Tuple[str, str]] = {}

class BootstrapValueV0:
    """Analytical Stake 1-8 continuation/win value model (zero per-joker bans)."""

    def _owned_components(self, state: GameState, caches: Tuple[Dict[Any, Any], ...]) -> Tuple[Any, ...]:
        dc, bc, jsc, jlc, hc_c, jec, jc_c, vc_c, tc_c = caches
        ante, stake, jid, vid, hid, lp_t, f_log1p, f_log, f_tanh = max(1, min(8, int(state.ante))), max(1, min(8, int(state.stake))), id(state.jokers), id(state.vouchers), id(state.hands), _LOG1P, math.log1p, math.log, math.tanh
        j_meta = je[1] if ((je := jc_c.get(jid)) is not None and je[0] is state.jokers) else _j_board_meta(state, jc_c, vc_c)[0]
        v_meta = ve[1] if ((ve := vc_c.get(vid)) is not None and ve[0] is state.vouchers) else _j_board_meta(state, jc_c, vc_c)[1]
        (live_j, lf, compat_live, has_chicot, has_deck_j, has_cash_dep, has_econ, burg_cnt, oops_cnt, drunk_andy, j_deps, jk_t, (has_sm, has_par, has_sp, has_vamp, has_sup_cs, has_ft, has_tb, has_bp_bs, has_perkeo, has_vag, has_cc_cf)), (vs, v_val, vh_d, vd_d, has_obs, v_cap) = j_meta, v_meta
        bk = (state.state_name, int(state.ante), stake, state.deck, state.blind_on_deck, id(state.blind), id(state.blind_choices), has_chicot)
        if (be := bc.get(bk)) is not None and be[0] is state.blind and be[1] is state.blind_choices: slot, next_tgt, bkey, raw_boss_tgt, bl_pk = be[2]
        else: nb = next_blind_info(state)[:4]; bl_pk = (state.blind.key, state.blind.name, str(state.blind.debuff.get("suit") or "")) if state.effective_blind_active() else None; slot, next_tgt, bkey, raw_boss_tgt = nb; bc[bk] = (state.blind, state.blind_choices, (slot, next_tgt, bkey, raw_boss_tgt, bl_pk))
        rem_rounds, ds = (0 if int(state.ante) > 8 else max(0, _SLOT_ROUNDS.get(slot, 1) + 3 * max(0, 8 - ante) - 1)), _deck_summary(state.full_deck, dc)
        rem_antes, (blue, red_s, purp_s, gold_s, steel, glass, gold_live, enh_other, _, _, lucky_c, _, _, _, n_vis, deck_len, sp, he, cl, di, _, _, kings, jacks, _, _, _, _, _, _, _, max_rk_ge6, st_sp, st_he, st_cl, st_di) = max(0.0, 8.0 - ante + _SLOT_REM_FRAC.get(slot, 0.5)), ds
        if (hs_e := hc_c.get(hid)) is not None and hs_e[0] is state.hands: h_sig, h_stats = hs_e[1], hs_e[2]
        else:
            hsl, h_stats = [], {}
            for hk in _PRIM_HANDS:
                if (h := state.hands.get(hk)) is not None: hsl.append((hk, int(h.level), min(40, int(h.played)))); h_stats[hk] = (float(h.chips), float(h.mult), float(h.l_chips), float(h.l_mult), int(h.level))
            h_sig = tuple(hsl); hc_c[hid] = (state.hands, h_sig, h_stats)
        if deck_len > 0:
            pk = (sp + st_sp, he + st_he, cl + st_cl, di + st_di, max_rk_ge6, kings >= 7, deck_len > 38, h_sig, j_deps, state.deck, ante <= 3, int(state.hand_size or 8), bl_pk)
            if (p_res := _PRIM_CACHE.get(pk)) is None:
                len(_PRIM_CACHE) > 4096 and _PRIM_CACHE.clear(); p_res = _PRIM_CACHE[pk] = infer_primary_hand(state)
        else: p_res = infer_primary_hand(state)
        prim_hand, dom_suit = p_res; cap = 0 if state.deck == "b_green" else max(int(state.interest_cap or 25), v_cap); money, eff_rem = int(state.money), min(22, rem_rounds)
        p_floor, shop_w, rem_frac = (min(25, cap) if cap > 0 else 0), (0.0 if rem_rounds == 0 else min(1.0, eff_rem / 7.0)), min(1.0, eff_rem / 13.0)
        interest_fill, floor_fill = (min(max(0, money), cap) / max(1, cap)) if cap > 0 else 0.0, (min(max(0, money), p_floor) / max(1, p_floor)) if p_floor > 0 else 0.0
        prob_mult = max(float(state.probabilities_normal or 1.0), float(2 ** oops_cnt))
        b_hands = max(1, (int(state.base_hands) if int(state.base_hands or 0) > 0 else (4 + (1 if state.deck == "b_blue" else (-1 if state.deck == "b_black" else 0)) + vh_d)) + 3 * burg_cnt)
        b_disc = 0 if burg_cnt > 0 else (max(0, int(state.base_discards or 0)) if (int(state.base_discards or 0) > 0 or ("v_petroglyph" in vs) or (int(state.base_hands or 0) > 0 and drunk_andy == 0 and vd_d <= 0)) else max(0, (2 if stake >= 5 else 3) + (1 if state.deck == "b_red" else 0) + vd_d + drunk_andy))
        jl_key = (jk_t, hid if has_sup_cs else 0, prim_hand, dom_suit, id(state.full_deck) if has_deck_j else 0, slot, bkey, ante >= 3, ante >= 4, stake >= 4, int(state.joker_slots), int(state.hand_size or 8), b_hands, b_disc, prob_mult, rem_rounds, money if has_cash_dep else 0, int(state.tarots_used) if has_ft else 0, int(state.skips) if has_tb else 0)
        if (j_cached := jlc.get(jl_key)) is not None:
            tot_c, tot_m, perm_c, perm_m, proj_sc_c, proj_sc_m, prod_xm, proj_xm_mult, scale_term, sticker_pen, ttm, mime, rent_cnt, eff_trig_tuple, eff_trig_ids, rt = j_cached
        else:
            bb_frac, jm_d, ed_b = (sp + cl) / n_vis, _JM, _ED_BONUS
            def _j_eff(cj: Any) -> Tuple[float, float, float]:
                jm_t = jm_d[cj.key] if cj.key in jm_d else jm_d.setdefault(cj.key, _mk_jm(cj.key))
                edm0, c0, m0 = ed_b.get(cj.edition or "", _DEF_ED)
                return _j_eff_vals(cj, state, prim_hand, jsc, jm_t, edm0, c0, m0, bb_frac, b_hands, slot, bkey, kings, has_sm, has_sp)
            best_cp = max(compat_live, key=lambda cj: ((lambda s: (1.5 if cj.key in ("j_sock_and_buskin", "j_hanging_chad", "j_dusk", "j_hack", "j_selzer", "j_mime") else 1.0) * s[2] * (1.0 + 0.03 * s[1] + 0.005 * s[0]))(_j_eff(cj)), cj.rarity)) if (has_bp_bs and compat_live) else None
            occ, has_et = len(state.jokers) / max(1, max(0, int(state.joker_slots))), any(o.eternal for o in state.jokers)
            tot_c = tot_m = perm_c = perm_m = board_val = decay_pen = proj_sc_c = proj_sc_m = sticker_pen = scale_xm_cnt = 0.0
            prod_xm, proj_xm_mult, scale_m_cnt, active_xm_cnt, copier_cnt, retrig_cnt, ttm, mime, rent_cnt = 1.0, 1.0, 0, 0, 0, 0, 0, 0, 0
            rt, eff_trig_list, proj_h_a = [0.0] * 5, [], max(0.0, rem_antes - 0.5) * (0.25 if (b_hands < 4 or b_disc < (2 if stake >= 5 else 3)) else 1.0)
            for j in state.jokers:
                if j.rental: rent_cnt += 1; sticker_pen += 0.14 * max(0.25, shop_w)
                if j.hidden: continue
                jk = j.key; jm_t = jm_d[jk] if jk in jm_d else jm_d.setdefault(jk, _mk_jm(jk))
                sem, (edm, c_ed, m_ed) = jm_t[0], ed_b.get(j.edition or "", _DEF_ED)
                if not j.debuff:
                    ttm += int(jk == "j_to_the_moon"); mime += int(jk == "j_mime")
                    if not j.rental: board_val += (0.25 if jk != "j_diet_cola" else 0.06) * (0.72 if (ante >= 4 and max(sem[2], sem[3], sem[5], sem[6]) < 0.5) else 1.0) + 0.015 * min(10, int(j.sell_cost))
                    copier_cnt += int(sem[6] > 0.5 and jk != "j_invisible"); retrig_cnt += int(sem[5] > 0.5 and jk != "j_selzer")
                    if sem[4] > 0.5 and (ante >= 3 or jk in ("j_ice_cream", "j_popcorn", "j_turtle_bean")): decay_pen += (0.28 if jm_t[5] else 0.16) * rem_frac
                    if jk in ("j_blueprint", "j_brainstorm"):
                        ej_ref = best_cp if best_cp is not None else j
                        if best_cp is not None: be0, bc0, bm0 = ed_b.get(best_cp.edition or "", (1.0, 0.0, 0.0)); jc, jm, jxm = _j_eff(best_cp); jc, jm, jxm = max(0.0, jc - bc0) + c_ed, max(0.0, jm - bm0) + m_ed, max(1.0, jxm / be0) * edm
                        else: jc, jm, jxm = c_ed, m_ed, edm
                        em_t = jm_d[ej_ref.key] if ej_ref.key in jm_d else jm_d.setdefault(ej_ref.key, _mk_jm(ej_ref.key))
                    else:
                        ej_ref, em_t = j, jm_t
                        jc, jm, jxm = _j_eff_vals(j, state, prim_hand, jsc, jm_t, edm, c_ed, m_ed, bb_frac, b_hands, slot, bkey, kings, has_sm, has_sp)
                    ek = ej_ref.key
                    if (rs := em_t[2]) is not None: val = _cfg_extra_num(ej_ref, default=rs[1]); rt[rs[0]] += (1.0 if (rs[0] == 4 and int(val or 1.0) > 0) else (0.0 if rs[0] == 4 else float(val or rs[1])))
                    if em_t[3]: eff_trig_list.append(ej_ref)
                    if jm_t[4]: jm = m_ed
                    if jm_t[8]: jxm = edm
                    tot_c += jc; tot_m += jm; prod_xm = min(1e9, prod_xm * max(1.0, jxm)); decay_s = (em_t[5] and ante >= 3)
                    perm_c += (c_ed + 0.15 * max(0.0, jc - c_ed)) if decay_s else jc; perm_m += (m_ed + 0.15 * max(0.0, jm - m_ed)) if decay_s else jm
                    is_scale = sem[3] > 0.5; scale_m_cnt += int(is_scale and (sem[1] > 0.5 or sem[0] > 0.5))
                    if is_scale and sem[2] > 0.5:
                        ready = {"j_steel_joker": 0.15 + 0.85 * min(1.0, steel / 3.0), "j_drivers_license": 0.20 + 0.80 * min(1.0, (steel + glass + gold_live + enh_other) / 14.0), "j_lucky_cat": 0.28 + 0.72 * min(1.0, lucky_c / 3.0), "j_glass": 0.35 + 0.65 * min(1.0, glass / 2.0), "j_hit_the_road": min(1.0, max(0.05, (jacks - 4) / 6.0)), "j_throwback": 0.22, "j_obelisk": 0.20, "j_madness": 0.40 if (stake >= 4 and has_et) else 0.18, "j_baron": min(1.0, max(0.10, (kings - 3) / 5.0))}[jk] if jm_t[6] else 1.0
                        scale_xm_cnt += (1.0 if jxm > 1.05 else ready); cur_raw = max(1.0, jxm / edm); proj_xm_mult *= min(3.0, (cur_raw + em_t[7] * proj_h_a * (1.0 if cur_raw > 1.05 else ready)) / cur_raw)
                    elif is_scale and proj_h_a > 0:
                        if sem[1] > 0.5 and ek not in ("j_bootstraps", "j_abstract", "j_swashbuckler", "j_erosion"): proj_sc_m += 2.0 * proj_h_a
                        elif sem[0] > 0.5 and ek not in ("j_bull", "j_blue_joker", "j_stone"): proj_sc_c += 12.0 * proj_h_a
                    active_xm_cnt += int(jxm > 1.18 or jm_t[8])
                else: jc = jm = 0.0; jxm = 1.0
                if j.eternal and not (max(sem[2], sem[3], sem[5], sem[6]) > 0.5 or jxm > 1.05 or jm >= 25.0 or jc >= 120.0): sticker_pen += (0.28 + 0.35 * occ) * (rem_antes / 7.5)
                elif j.eternal and j.debuff: sticker_pen += 0.50
                if j.perishable:
                    pleft = 0 if j.debuff else (5 if j.perish_tally is None else max(0, int(j.perish_tally)))
                    if j.debuff: sticker_pen += 0.55 if j.eternal else 0.25
                    elif rem_rounds > pleft and (jxm > 1.15 or jm >= 12.0 or jc >= 60.0 or sem[3] > 0.5): sticker_pen += (0.25 + 0.20 * min(2.0, f_log(max(1.0, jxm)))) * ((6 - min(5, pleft)) / 5.0) * min(1.0, rem_rounds / 10.0)
            scale_term = 0.46 * f_log(max(1.0, prod_xm)) + 0.36 * rem_frac * scale_xm_cnt + 0.14 * rem_frac * scale_m_cnt + 0.25 * active_xm_cnt + (0.42 * rem_frac + 0.26) * copier_cnt + (0.24 * rem_frac + 0.10) * min(2, retrig_cnt) + 0.85 * (board_val - 0.50) - decay_pen
            eff_trig_tuple, eff_trig_ids, rt = tuple(eff_trig_list), tuple((ej.key, id(ej.ability)) for ej in eff_trig_list), tuple(rt)
            jlc[jl_key] = (tot_c, tot_m, perm_c, perm_m, proj_sc_c, proj_sc_m, prod_xm, proj_xm_mult, scale_term, sticker_pen, ttm, mime, rent_cnt, eff_trig_tuple, eff_trig_ids, rt)
        j_cash = 0.0
        if has_econ:
            if (jck := ("jc", jk_t, burg_cnt > 0, prob_mult, has_par, b_disc, prim_hand, ante if "j_rocket" in lf else 0, money <= 4 if "j_vagabond" in lf else 0, vid if "j_chaos" in lf else 0, max(0, int(state.joker_slots) - len(state.jokers)) if "j_riff_raff" in lf else 0, id(state.consumables) if ("j_gift" in lf or "j_perkeo" in lf) else 0, id(state.full_deck) if (lf & _DECK_ECON_KEYS) else 0, hid if "j_satellite" in lf else 0, str(state.get_todo_hand() or "") if "j_todo_list" in lf else "")) in jec: j_cash = jec[jck]
            else:
                for j in live_j:
                    if j.key == "j_burglar": j_cash += 2.5
                    elif j.key in _ECON_EVAL_KEYS and j.key != "j_to_the_moon":
                        if j.key in ("j_blueprint", "j_brainstorm"): j_cash += expected_joker_econ_per_round(j, state)
                        else:
                            jek = (j.key, j.eternal, id(j.ability), burg_cnt > 0, prob_mult, has_par, b_disc, prim_hand, ante if j.key == "j_rocket" else 0, money <= 4 if j.key == "j_vagabond" else 0, vid if j.key == "j_chaos" else 0, max(0, int(state.joker_slots) - len(state.jokers)) if j.key == "j_riff_raff" else 0, len(state.jokers) if j.key == "j_gift" else 0, tuple(c.key for c in state.consumables) if j.key in ("j_gift", "j_perkeo") else (), id(state.full_deck) if j.key in _DECK_ECON_KEYS else 0, hid if j.key == "j_satellite" else 0, str(state.get_todo_hand() or "") if j.key == "j_todo_list" else "", ("j_green_joker" in lf or "j_banner" in lf) if j.key == "j_mail" else 0, ("j_ticket" in lf) if j.key == "j_midas_mask" else 0, ("j_midas_mask" in lf) if j.key == "j_ticket" else 0)
                            j_cash += jec[jek] if jek in jec else jec.setdefault(jek, expected_joker_econ_per_round(j, state))
                jec[jck] = j_cash
        tk = (id(state.full_deck), prim_hand, dom_suit, slot, bkey, b_hands, b_disc, prob_mult, has_sm, has_par, has_sp, has_vamp, eff_trig_ids, rt)
        trig_c, trig_m, trig_xm = tc_c[tk] if tk in tc_c else tc_c.setdefault(tk, _calc_card_trig(ds, eff_trig_tuple, prim_hand, dom_suit, slot, bkey, b_hands, b_disc, prob_mult, has_sm, has_par, has_sp, has_vamp, rt))
        interest = 0.0 if (state.deck == "b_green" or cap <= 0 or money < 5) else float(min(cap // 5, money // 5) * max(1 + ttm, int(state.interest_amount or 1)))
        gold_cash = 3.0 * gold_live * min(1.0, float(state.hand_size or 8) / max(1, deck_len)) * 0.75 * (1 + mime) if gold_live > 0 else 0.0
        base_c, rr_pen = (4.0 if int(state.stake) < 2 else 3.0), (0.065 * max(0, int(state.reroll_cost) - 5) + (0.055 if int(state.reroll_cost) >= 6 else 0.0)) * shop_w
        econ_term = shop_w * (1.05 * (floor_fill - 0.5) + 0.28 * interest_fill + 0.50 * ((lp_t[money - cap] if money - cap < 65 else f_log1p(money - cap)) / 3.0 if money > cap else 0.0) + (0.44 + 0.11 * min(12.0, float(eff_rem))) * f_tanh((base_c + interest + j_cash + gold_cash - 3.0 * rent_cnt - 6.0) / 14.0) + (-0.045 * min(10, -money) if money < 0 else 0.0)) - rr_pen
        d_par, in_round = (2 if stake >= 5 else 3), (state.state_name == "SELECTING_HAND")
        res_term = (0.28 * (b_hands - 4) if b_hands >= 4 else -2.25 * (4 - b_hands) - 0.65 * max(0, 3 - b_hands)) + (0.14 * (b_disc - d_par) if b_disc >= d_par else -1.15 * (d_par - b_disc)) + 0.20 * (int(state.hand_size or 8) - 8) + 0.16 * max(-2, int(state.joker_slots) - 5) + rem_frac * v_val
        skip_pen = (0.30 if has_tb else 0.75) * max(0.45, shop_w) * float(int(state.skips))
        if not state.consumables: cons_val = 0.0
        elif (cvk := ("cv", id(state.consumables), int(state.consumable_slots), prim_hand, shop_w, in_round, has_obs, has_perkeo, has_cc_cf, has_vag)) in hc_c: cons_val = hc_c[cvk]
        else: cons_val = hc_c[cvk] = sum((0.72 + 0.28 * shop_w) * ((0.35 if (has_obs and PLANET_HAND_MAP.get(cc.key) == prim_hand) else (0.14 if has_perkeo else (0.03 if (has_cc_cf and (PLANET_HAND_MAP.get(cc.key) == prim_hand or not in_round)) else 0.005))) if cc.set == "Planet" else (((0.18 if cc.key == "c_justice" else (0.12 if has_perkeo else 0.015)) if in_round else (0.24 if cc.key in _HIGH_CONS else (0.12 if cc.key in _MID_CONS else 0.06))) if (cc.key in _HAND_ONLY_CONS or int(cc.min_highlighted or 0) > 0) else ((0.10 if (has_vag and cc.key in ("c_hermit", "c_temperance")) else (0.12 if has_perkeo else 0.01)) if in_round else (0.14 if (has_vag and cc.key in ("c_hermit", "c_temperance")) else (0.22 if has_perkeo else 0.015))))) for cc in state.consumables[:max(4, max(0, int(state.consumable_slots)) + 2)])
        if (hs := h_stats.get(prim_hand)) is not None: hc, hm, lc, lm, hlvl = hs
        elif (hi := state.hands.get(prim_hand)) is not None: hc, hm, lc, lm, hlvl = float(hi.chips), float(hi.mult), float(hi.l_chips), float(hi.l_mult), int(hi.level)
        else: bh = BASE_HANDS.get(prim_hand, {}); hc, hm, lc, lm, hlvl = float(bh.get("chips", 10)), float(bh.get("mult", 2)), float(bh.get("l_chips", 15)), float(bh.get("l_mult", 1)), 1
        dtk = ("_dt", ds[:14], deck_len, int(state.starting_deck_size or 52), mime, shop_w, "j_hologram" in lf)
        if (dt_val := tc_c.get(dtk)) is None:
            ed_n, st_n = ds[11] + 1.5 * ds[12] + 2.2 * ds[13], steel * (1.0 + 0.4 * mime); thin_d = max(-10, min(18, dtk[3] - deck_len))
            dt_val = tc_c[dtk] = (0.64 * (0.55 + 0.45 * shop_w)) * (lp_t[blue] if blue < 65 else f_log1p(blue)) + 0.26 * (lp_t[steel] if (mime == 0 and steel < 65) else f_log1p(st_n)) + 0.19 * (lp_t[glass] if glass < 65 else f_log1p(glass)) + (0.18 * (0.4 + 0.6 * shop_w)) * (lp_t[red_s] if red_s < 65 else f_log1p(red_s)) + (0.15 * max(0.3, shop_w)) * (lp_t[purp_s] if purp_s < 65 else f_log1p(purp_s)) + (0.11 * max(0.25, shop_w)) * (lp_t[gold_s] if gold_s < 65 else f_log1p(gold_s)) + 0.08 * (lp_t[enh_other] if enh_other < 65 else f_log1p(enh_other)) + 0.15 * (lp_t[int(ed_n)] if (0 <= ed_n < 65 and ed_n == int(ed_n)) else f_log1p(ed_n)) + ((0.048 * thin_d) if (thin_d >= 0 or not dtk[6]) else 0.0)
        hlm = max(0, hlvl - 1); deck_term = dt_val + cons_val + 0.35 * (lp_t[hlm] if hlm < 65 else f_log1p(hlm))
        blue_fut = min(14.0, float(blue) * (1.0 + 0.35 * mime) * min(12.0, float(eff_rem)) * 0.36)
        fut_c, fut_m = perm_c + trig_c + proj_sc_c + hc + lc * blue_fut, perm_m + trig_m + proj_sc_m + hm + lm * blue_fut
        fut_scale = max(0.35, min(4.5, (fut_c * fut_m * proj_xm_mult) / max(1.0, (tot_c + trig_c + hc) * (tot_m + trig_m + hm))))
        base_l = -0.80 + 0.04 * (ante - 1) - 0.10 * max(0, stake - 3) + econ_term + res_term - skip_pen + scale_term + deck_term - sticker_pen
        return (slot, next_tgt, bkey, raw_boss_tgt, ante, stake, base_l, tot_c + trig_c, tot_m + trig_m, fut_c - hc, fut_m - hm, prod_xm * trig_xm, prod_xm * proj_xm_mult * trig_xm, fut_scale, steel, glass, mime, b_hands, 2 if slot == "Small" else (1 if slot == "Big" else 0), hc, hm)

    def _score_full_c(self, states: Sequence[Tuple[GameState, CombatStats]], caches: Tuple[Dict[Any, Any], ...]) -> np.ndarray:
        out, f_log, f_tanh, f_exp = np.empty(len(states), dtype=np.float32), math.log, math.tanh, math.exp
        for i, (state, combat) in enumerate(states):
            c_tup = self._owned_components(state, caches[:9]); slot, _, _, _, ante, stake, base_l = c_tup[:7]
            if slot == "Boss" and ante >= 8: out[i] = 0.995; continue
            p_boss, rem_shops, fut_scale = max(0.0, min(1.0, float(combat.p_boss))), c_tup[18], c_tup[13]
            eff_pb = max(p_boss, min(0.95, p_boss + 0.25 * rem_shops * (1.0 - p_boss)))
            boss_t, boss_gate = ((-0.20 if combat.has_boss_counter else 0.25), 1.0) if slot == "Boss" else (1.25 * (eff_pb - 0.5) + 0.28 * f_tanh(f_log(max(1e-3, float(combat.q25_boss) / max(1.0, float(combat.boss_target))))) - (0.35 if combat.has_boss_counter else 0.0), min(1.0, 0.50 + 0.50 * eff_pb))
            mid_tgt = float(base_blind_amount(min(8, ante + 2), stake)) * (4.0 if state.deck == "b_plasma" else 2.0)
            mid_p = 0.28 * f_tanh(0.50 * f_log(max(1e-4, float(combat.mean_next) * min(3.0, 0.55 + 0.45 * fut_scale) / max(1.0, mid_tgt))))
            a8_p = 1.05 * f_tanh(0.45 * f_log(max(1e-4, float(combat.ante8_2x_ratio) * fut_scale))) + 0.42 * f_tanh(0.45 * f_log(max(1e-4, float(combat.ante8_6x_ratio) * fut_scale)))
            out[i] = max(1e-4, min(1.0 - 1e-4, boss_gate / (1.0 + f_exp(-max(-20.0, min(20.0, base_l + boss_t + mid_p + a8_p))))))
        return out

    def score_full(self, states: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        """Return calibrated [0, 1] conditional continuation prob P(Win | s, clears next blind)."""
        return self._score_full_c(states, tuple({} for _ in range(10)))

    def _score_fast_c(self, states: Sequence[GameState], caches: Tuple[Dict[Any, Any], ...]) -> np.ndarray:
        out, b_tgts, f_log, f_tanh, f_exp = np.empty(len(states), dtype=np.float32), (caches[9] if len(caches) > 9 else {}), math.log, math.tanh, math.exp
        for i, state in enumerate(states):
            (slot, next_tgt, bkey, raw_boss_tgt, ante, stake, base_l, c_jt, m_jt, fc_jt, fm_jt, eff_xm0, fut_xm0, _, steel, glass, mime, b_hands, rem_shops, hc0, hm0) = self._owned_components(state, caches[:9])
            fl, sg = (0.5 if (slot == "Boss" and bkey == "bl_flint") else 1.0), min(5.0, 1.5 ** (0.20 * (1.0 + mime) * steel + 0.05 * glass))
            hc, hm, eff_h = hc0 * fl, hm0 * fl, (1.0 if (slot == "Boss" and bkey == "bl_needle") else (max(1, b_hands) * (0.72 if (slot == "Boss" and bkey in ("bl_eye", "bl_mouth", "bl_pillar", "bl_water")) else 1.0)))
            per_now = ((((hc + c_jt) + (hm + m_jt) * eff_xm0 * sg) * 0.5) ** 2 if state.deck == "b_plasma" else ((hc + c_jt) * (hm + m_jt) * eff_xm0 * sg)) * eff_h
            per_long = ((((hc + fc_jt) + (hm + fm_jt) * fut_xm0 * sg) * 0.5) ** 2 if state.deck == "b_plasma" else ((hc + fc_jt) * (hm + fm_jt) * fut_xm0 * sg)) * eff_h
            p_next_est, p_boss_est = 1.0 / (1.0 + f_exp(-max(-20.0, min(20.0, 2.2 * f_log(max(1e-4, per_now / max(1.0, next_tgt))) + 0.25)))), 1.0 / (1.0 + f_exp(-max(-20.0, min(20.0, 2.0 * f_log(max(1e-4, per_now / max(1.0, raw_boss_tgt))) + 0.25))))
            if (tgts := b_tgts.get(bk_t := (ante, stake, state.deck))) is None: d_m = 4.0 if state.deck == "b_plasma" else 2.0; tgts = b_tgts[bk_t] = (max(1.0, float(base_blind_amount(min(8, ante + 2), stake)) * d_m), max(1.0, float(base_blind_amount(8, stake)) * d_m))
            mid_p, a8_p = 0.28 * f_tanh(0.50 * f_log(max(1e-4, (0.55 * per_long + 0.45 * per_now) / tgts[0]))), 1.05 * f_tanh(0.45 * f_log(max(1e-4, per_long / tgts[1]))) + 0.42 * f_tanh(0.45 * f_log(max(1e-4, per_long / (3.0 * tgts[1]))))
            eff_pb = max(p_boss_est, min(0.95, p_boss_est + 0.25 * rem_shops * (1.0 - p_boss_est)))
            out[i] = max(1e-4, min(1.0 - 1e-4, p_next_est * (1.0 if slot == "Boss" else min(1.0, 0.50 + 0.50 * eff_pb)) / (1.0 + f_exp(-max(-20.0, min(20.0, base_l + 1.15 * (eff_pb - 0.5) + mid_p + a8_p))))))
        return out

    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        """Return unconditional [0, 1] win prob estimate using zero fast_sim calls."""
        return self._score_fast_c(states, tuple({} for _ in range(10)))
class GatedTransformerLayer(nn.Module):
    """Pre-LN Transformer block with fused QKV SDPA and learnable sigmoid residual gates."""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.05, swiglu: bool = False, drop_path: float = 0.0) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim, self.attn_drop_p, self.swiglu, self.drop_path_p = d_model, nhead, d_model // nhead, float(dropout), bool(swiglu), float(drop_path)
        self.norm1, self.norm2, self.qkv, self.out_proj = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
        self.gate_attn, self.gate_ffn = nn.Parameter(torch.full((d_model,), -0.5)), nn.Parameter(torch.full((d_model,), -0.5))
        self.ff1, self.act, self.ff2, self.drop = nn.Linear(d_model, 2 * dim_feedforward if self.swiglu else dim_feedforward), nn.GELU(), nn.Linear(dim_feedforward, d_model), nn.Dropout(dropout)
        self._eval_w: Dict[str, Any] = {}
    def _ff_act(self, h: torch.Tensor) -> torch.Tensor:
        if self.swiglu: g, u = h.chunk(2, dim=-1); return F.silu(g) * u
        return self.act(h)
    def _dp(self, t: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path_p <= 0.0: return t
        k = 1.0 - self.drop_path_p; return t * torch.empty((t.shape[0], 1, 1), dtype=t.dtype, device=t.device).bernoulli_(k).div_(k)
    def _eval_weights(self, dev: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        ver = (self.out_proj.weight._version, self.out_proj.bias._version if self.out_proj.bias is not None else -1, self.gate_attn._version, self.ff2.weight._version, self.ff2.bias._version if self.ff2.bias is not None else -1, self.gate_ffn._version, str(dev), str(dtype))
        if (cached := self._eval_w.get("v")) is not None and cached[0] == ver: return cached[1]
        with torch.inference_mode(False), torch.no_grad():
            g1, g2 = torch.sigmoid(self.gate_attn.to(dtype=dtype)), torch.sigmoid(self.gate_ffn.to(dtype=dtype))
            res = ((self.out_proj.weight.to(dtype=dtype) * g1.unsqueeze(1)).clone(), (self.out_proj.bias.to(dtype=dtype) * g1).clone() if self.out_proj.bias is not None else None, (self.ff2.weight.to(dtype=dtype) * g2.unsqueeze(1)).clone(), (self.ff2.bias.to(dtype=dtype) * g2).clone() if self.ff2.bias is not None else None)
        self._eval_w["v"] = (ver, res); return res
    def forward(self, src: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, cls_only: bool = False) -> torch.Tensor:
        B, L, D = src.shape; nx, dp = self.norm1(src), (self.attn_drop_p if self.training else 0.0)
        if cls_only:
            q = F.linear(nx[:, :1, :], self.qkv.weight[:D], self.qkv.bias[:D]).view(B, 1, self.nhead, self.head_dim).transpose(1, 2)
            kv = F.linear(nx, self.qkv.weight[D:], self.qkv.bias[D:]).view(B, L, 2, self.nhead, self.head_dim).transpose(1, 3)
            a, res = F.scaled_dot_product_attention(q, kv[:, :, 0], kv[:, :, 1], attn_mask=attn_mask, dropout_p=dp).transpose(1, 2).reshape(B, 1, D), src[:, :1, :]
        else:
            qkv = self.qkv(nx).view(B, L, 3, self.nhead, self.head_dim).transpose(1, 3)
            a, res = F.scaled_dot_product_attention(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], attn_mask=attn_mask, dropout_p=dp).transpose(1, 2).reshape(B, L, D), src
        if not self.training and not torch.is_grad_enabled():
            wp, bp, wf2, bf2 = self._eval_weights(src.device, src.dtype); x = res + F.linear(a, wp, bp)
            return x.add_(F.linear(self._ff_act(self.ff1(self.norm2(x))), wf2, bf2))
        ao = self.drop(self.out_proj(a)) if self.training else self.out_proj(a)
        x = res + self._dp(torch.sigmoid(self.gate_attn) * ao); fo = self.ff2(self._ff_act(self.ff1(self.norm2(x))))
        return x + self._dp(torch.sigmoid(self.gate_ffn) * (self.drop(fo) if self.training else fo))

class GatedTransformerEncoder(nn.Module):
    """Self-contained Pre-LN Gated Transformer encoder over owned-state tokens."""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, num_layers: int, dropout: float = 0.05, swiglu: bool = False, drop_path: float = 0.0) -> None:
        super().__init__(); self.layers, self.norm = nn.ModuleList([GatedTransformerLayer(d_model, nhead, dim_feedforward, dropout, swiglu=swiglu, drop_path=float(drop_path) * (i / max(1, num_layers - 1))) for i in range(num_layers)]), nn.LayerNorm(d_model)
    def forward(self, src: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None, return_cls_only: bool = True, all_cls_valid: Optional[bool] = None, pair_bias: Optional[torch.Tensor] = None, j_off: int = 16) -> torch.Tensor:
        if return_cls_only and not self.training and not torch.is_grad_enabled() and src.device.type == "cpu" and src.shape[0] > 160:
            return torch.cat([self.forward(src[s : s + 150], src_key_padding_mask[s : s + 150] if src_key_padding_mask is not None else None, True, all_cls_valid, pair_bias[s : s + 150] if pair_bias is not None else None, j_off) for s in range(0, src.shape[0], 150)], dim=0)
        n_layers, x, cls_mask, full_mask = len(self.layers), src, None, None
        if pair_bias is not None:
            B, L, nh, nj, m_dt = src.shape[0], src.shape[1], pair_bias.shape[1], pair_bias.shape[-1], pair_bias.dtype
            cls_mask = src_key_padding_mask.unsqueeze(1).unsqueeze(2).to(m_dt) * (-1e4) if src_key_padding_mask is not None else None
            full_mask = cls_mask.expand(B, nh, L, L).clone() if cls_mask is not None else torch.zeros((B, nh, L, L), dtype=m_dt, device=src.device)
            full_mask[:, :, j_off : j_off + nj, j_off : j_off + nj] = full_mask[:, :, j_off : j_off + nj, j_off : j_off + nj] + pair_bias
        elif src_key_padding_mask is not None and (all_cls_valid is not None or bool(src_key_padding_mask.any())):
            use_bool = all_cls_valid if all_cls_valid is not None else bool((~src_key_padding_mask[:, 0]).all())
            cls_mask = full_mask = (~src_key_padding_mask).unsqueeze(1).unsqueeze(2) if use_bool else src_key_padding_mask.unsqueeze(1).unsqueeze(2).to(src.dtype) * (-1e9)
        for i, layer in enumerate(self.layers): x = layer(x, attn_mask=(cls_mask if i == n_layers - 1 else full_mask), cls_only=(return_cls_only and i == n_layers - 1))
        return self.norm(x[:, 0, :]) if return_cls_only else self.norm(x)

_DC_V_IDX, _RET_V_IDX, _HIERO_V_IDX, _PETRO_V_IDX = VOUCHER_INDEX["v_directors_cut"], VOUCHER_INDEX["v_retcon"], VOUCHER_INDEX["v_hieroglyph"], VOUCHER_INDEX["v_petroglyph"]
_MIME_J_ID, _HOLO_J_ID = JOKER_VOCAB["j_mime"], JOKER_VOCAB["j_hologram"]
_LOG_A8_6X = torch.tensor([math.log(6.0 * float(base_blind_amount(8, st))) for st in range(1, 9)], dtype=torch.float32)
def _make_blind_log_off() -> torch.Tensor:
    return torch.tensor([[[math.log(float(base_blind_amount(8, st)) / float(base_blind_amount(min(8, an + d), st))) * 0.25 for d in (1, 2)] for an in range(1, 9)] for st in range(1, 9)], dtype=torch.float32)
_V5_JMASK = torch.zeros((JOKER_VOCAB_SIZE, 4), dtype=torch.float32)
for _c, _ks in enumerate((("j_chicot", "j_burglar", "j_burnt", "j_perkeo", "j_dna"), ("j_campfire", "j_caino", "j_yorick", "j_vampire", "j_hologram", "j_constellation", "j_lucky_cat", "j_glass", "j_drivers_license"), ("j_bull", "j_bootstraps"), ("j_perkeo", "j_chicot"))):
    for _k in _ks: _V5_JMASK[JOKER_VOCAB[_k], _c] = 1.0

class BalatroValueNet(nn.Module):
    """~260k-param dual-mode Gated Transformer value network (full conditional + fast unconditional)."""
    def __init__(self, d_model: int = 96, nhead: int = 4, dim_ff: int = 192, num_layers: int = 3, dropout: float = 0.05, sim_film: bool = False, film_version: int = 1, use_derived: Optional[bool] = None, equivariant: bool = False, pair_bias: bool = False, swiglu: bool = False, drop_path: float = 0.0) -> None:
        super().__init__()
        self.d_model, self.nhead, self.dim_ff, self.num_layers, self.dropout, self.sim_film = d_model, nhead, dim_ff, num_layers, dropout, bool(sim_film)
        self.use_derived = bool(sim_film) or bool(use_derived); self.film_version = int(film_version) if self.use_derived else 1
        self.equivariant, self.pair_bias, self.swiglu, self.drop_path = bool(equivariant), bool(pair_bias), bool(swiglu), float(drop_path)
        self.register_buffer("temp_full", torch.tensor(1.0, dtype=torch.float32)); self.register_buffer("temp_fast", torch.tensor(1.0, dtype=torch.float32))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.token_type_emb, self.hand_idx_emb = nn.Embedding(7, d_model), nn.Embedding(NUM_HANDS, d_model)
        self.joker_slot_emb, self.cons_slot_emb = (None, None) if self.equivariant else (nn.Embedding(MAX_JOKERS, d_model), nn.Embedding(MAX_CONSUMABLES, d_model))
        if self.equivariant: nn.init.normal_(self.token_type_emb.weight, std=0.25); nn.init.normal_(self.hand_idx_emb.weight, std=0.25)
        self.global_proj, self.boss_emb, self.voucher_proj, self.hand_proj = nn.Sequential(nn.Linear(GLOBAL_DIM, d_model), nn.LayerNorm(d_model)), nn.Embedding(BLIND_VOCAB_SIZE, d_model), nn.Sequential(nn.Linear(NUM_VOUCHERS, d_model), nn.LayerNorm(d_model)), nn.Sequential(nn.Linear(6, d_model), nn.LayerNorm(d_model))
        self.joker_id_emb, self.joker_ed_emb, self.joker_rar_emb, self.joker_stk_emb, self.joker_vis_emb = nn.Embedding(JOKER_VOCAB_SIZE, 32), nn.Embedding(5, 16), nn.Embedding(5, 16), nn.Embedding(16, 16), nn.Embedding(3, 8)
        self.joker_proj = nn.Sequential(nn.Linear(32 + 16 + 16 + 16 + 8 + 8 + 20, d_model), nn.LayerNorm(d_model))
        self.cons_id_emb, self.cons_proj = nn.Embedding(CONS_VOCAB_SIZE, 32), nn.Sequential(nn.Linear(32 + 4, d_model), nn.LayerNorm(d_model))
        if self.pair_bias: self.pair_w = nn.Parameter(torch.zeros(nhead, 23, 23))
        self.encoder = GatedTransformerEncoder(d_model, nhead, dim_ff, num_layers, dropout=dropout, swiglu=self.swiglu, drop_path=self.drop_path)
        self.sim_proj, self.full_win_cond_head = nn.Sequential(nn.Linear(SIM_DIM, 32), nn.GELU()), nn.Sequential(nn.Linear(d_model + 32, 64), nn.GELU(), nn.Linear(64, 1))
        self.fast_win_head, self.reach_ante_head, self.expected_ante_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1)), nn.Linear(d_model, 8), nn.Linear(d_model, 1)
        if self.use_derived:
            self.derived_proj = nn.Sequential(nn.Linear({1: 13, 2: 18, 3: 20, 4: 20, 5: 24}[self.film_version], d_model), nn.LayerNorm(d_model))
            if self.film_version >= 4: self.register_buffer("_log_a8_6x", _LOG_A8_6X.clone(), persistent=False)
            if self.film_version >= 5: self.register_buffer("_v5_jmask", _V5_JMASK.clone(), persistent=False)
        if self.sim_film or self.film_version >= 5: self.register_buffer("_blind_log_off", _make_blind_log_off(), persistent=False)
        if self.sim_film:
            self.sim_film_mlp = nn.Sequential(nn.Linear(14 if self.film_version == 5 else (SIM_DIM + (7 if self.film_version >= 4 else 6)), 64), nn.GELU(), nn.Linear(64, 2 * d_model))
            nn.init.normal_(self.sim_film_mlp[-1].weight, std=0.02); nn.init.zeros_(self.sim_film_mlp[-1].bias)
    def _derived_owned(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        gf, jc, jn, js, pm = batch["global_feats"], batch["joker_cats"], batch["joker_nums"], batch["joker_sem"], batch["pad_mask"]
        dt, fv = gf.dtype, self.film_version
        deck_n = gf[:, 44:45] * 52.0; deck_cnt = (gf[:, 45:54] * deck_n).clamp(min=0.0); deck_lc = torch.log1p(deck_cnt)
        j_val = (~pm[:, 16:24]) & (jc[..., 3] == 1); j_live = j_val & (jn[..., 7] < 0.5); is_per = ((jc[..., 2] & 2) != 0) & j_live
        lxm = (jn[..., 2] * 3.0).clamp(min=0.0) * j_live.to(dt); tot_lxm = lxm.sum(dim=-1, keepdim=True); per_lxm = (lxm * is_per.to(dt)).sum(dim=-1, keepdim=True); nonper_xm = (tot_lxm - per_lxm) * 0.25
        jm = self._v5_jmask[batch["joker_ids"]].to(dtype=dt) if fv >= 5 else None
        if fv == 2: is_core = (js[..., 2] > 0.5) | (js[..., 5] > 0.5) | (js[..., 6] > 0.5) | ((js[..., 3] > 0.5) & (js[..., 7] < 0.5) & (jn[..., 6] < 0.5)) | (jn[..., 2] >= 0.20)
        else:
            is_core = (js[..., 2] > 0.5) | (js[..., 3] > 0.5) | (js[..., 5] > 0.5) | (js[..., 6] > 0.5) | (js[..., 7] > 0.5) | (jn[..., 2] > 0.016) | (jn[..., 1] >= 0.65) | (jn[..., 0] >= 0.80)
            if jm is not None: is_core = is_core | (jm[..., 0] > 0.5)
        et_junk = (j_val & (jn[..., 5] > 0.5) & ((~is_core) | (jn[..., 7] > 0.5))).to(dt).sum(dim=-1, keepdim=True) * 0.2
        money = torch.sign(gf[:, 24]) * torch.expm1((gf[:, 24].abs() * 5.0).clamp(max=15.0)); post_m = money - 15.0 * gf[:, 29]
        eff_int = torch.minimum(torch.floor(gf[:, 25] * 20.0 + 1e-3), torch.floor((post_m.clamp(min=0.0) + 1e-3) / 5.0)).clamp(min=0.0).unsqueeze(-1) * 0.05
        base = [deck_lc, per_lxm / tot_lxm.clamp(min=1e-4), nonper_xm.clamp(max=4.0), et_junk, eff_int]
        if fv <= 1: return torch.cat(base, dim=-1)
        if fv == 2:
            hs_def = (6.0 - gf[:, 17:18] * 12.0).clamp(min=0.0) * 0.5; et_rent = (j_val & (jn[..., 5] > 0.5) & (jn[..., 6] > 0.5)).sum(dim=-1, keepdim=True).to(dt)
            return torch.cat(base + [et_rent * 0.2, (et_rent * gf[:, 23:24] * 3.0).clamp(max=4.0), (-money).clamp(min=0.0, max=40.0).unsqueeze(-1) * 0.05, (-post_m).clamp(min=0.0, max=40.0).unsqueeze(-1) * 0.05, hs_def], dim=-1)
        n_mime = ((batch["joker_ids"] == _MIME_J_ID) & j_live).to(dt).sum(dim=-1, keepdim=True)
        nonper_xm_def = ((gf[:, 18:19] - 0.375).clamp(min=0.0) * 2.5 - nonper_xm).clamp(min=0.0)
        if fv == 3:
            ov = batch["owned_vouchers"]; hs_def = (6.0 - gf[:, 17:18] * 12.0).clamp(min=0.0) * 0.5
            has_holo = ((batch["joker_ids"] == _HOLO_J_ID) & j_live).any(dim=-1, keepdim=True).to(dt)
            return torch.cat(base + [(gf[:, 15:16] * 6.0 + gf[:, 16:17] * 6.0 - 6.0) * 0.25, (ov[:, _HIERO_V_IDX : _HIERO_V_IDX + 1] + ov[:, _PETRO_V_IDX : _PETRO_V_IDX + 1]) * 0.5, hs_def, nonper_xm_def, torch.log1p(deck_cnt[:, 0:1] * (1.0 + n_mime)) * gf[:, 23:24], ((52.0 - deck_n) / 15.0).clamp(min=-1.0, max=1.5) * (1.0 - has_holo), torch.log1p(deck_cnt[:, 4:5] * (1.0 + n_mime)) - deck_lc[:, 4:5]], dim=-1)
        bh, bd, hsz = (gf[:, 15:16] * 6.0).clamp(1.0, 20.0), (gf[:, 16:17] * 6.0).clamp(0.0, 20.0), (gf[:, 17:18] * 12.0).clamp(1.0, 20.0)
        gs_xm = math.log(2.0) * (1.0 - (1.0 - gf[:, 50:51]).clamp(0.0, 1.0).pow(hsz + 2.0 * bd)) + math.log(1.5) * (gf[:, 49:50] * hsz * (1.0 + n_mime)).clamp(max=4.0)
        hf = batch["hand_feats"]; hc, hm = torch.expm1((hf[..., 2] * 6.0).clamp(0.0, 12.0)), torch.expm1((hf[..., 3] * 5.0).clamp(0.0, 12.0))
        wp = torch.maximum(hf[..., 4], hf[..., 5]); ws = wp.sum(dim=-1, keepdim=True)
        pc = torch.where(ws > 0.5, (hc * wp).sum(dim=-1, keepdim=True) / ws.clamp(min=1.0), hc[:, 10:11])
        pm_h = torch.where(ws > 0.5, (hm * wp).sum(dim=-1, keepdim=True) / ws.clamp(min=1.0), hm[:, 10:11])
        s_i = (gf[:, 0] * 8.0).round().long().clamp(1, 8) - 1
        lv_gs = ((torch.log((pc + torch.expm1((gf[:, 69:70] * 7.0).clamp(0.0, 14.0))).clamp(min=1.0)) + torch.log((pm_h + torch.expm1((gf[:, 70:71] * 6.0).clamp(0.0, 14.0))).clamp(min=1.0)) + gf[:, 71:72] * 4.0 + torch.log(bh) + gs_xm - self._log_a8_6x[s_i].to(dtype=dt).unsqueeze(-1)) * 0.25).clamp(-2.0, 2.0)
        v4 = base + [gf[:, 28:29], (0.24 - gf[:, 28:29]).clamp(min=0.0), gf[:, 29:30] * ((25.0 - money.unsqueeze(-1)) / 25.0).clamp(0.0, 1.5), lv_gs, gs_xm, (batch["cons_nums"][..., 1] * (~pm[:, 24:28]).to(dt)).sum(dim=-1, keepdim=True) * 0.5, nonper_xm_def]
        if jm is None: return torch.cat(v4, dim=-1)
        j_np = (j_live & (~is_per)).to(dt)
        return torch.cat(v4 + [(-money).clamp(0.0, 40.0).unsqueeze(-1) * 0.05, ((jm[..., 1] * j_np).sum(dim=-1, keepdim=True) * gf[:, 23:24]).clamp(max=3.0), ((jm[..., 2] * j_np).sum(dim=-1, keepdim=True).clamp(max=2.0) * (gf[:, 25:26] * 4.0).clamp(0.5, 4.0) * gf[:, 23:24]).clamp(max=4.0), (jm[..., 3] * j_live.to(dt)).sum(dim=-1, keepdim=True).clamp(max=2.0) * gf[:, 23:24]], dim=-1)
    def _rich_sim(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        gf, sf, ov = batch["global_feats"], batch["sim_feats"], batch["owned_vouchers"]; dt = sf.dtype
        s_i, a_i = (gf[:, 0] * 8.0).round().long().clamp(1, 8) - 1, (gf[:, 18] * 8.0).round().long().clamp(1, 8) - 1
        off = self._blind_log_off[s_i, a_i].to(dtype=dt)
        money = torch.sign(gf[:, 24]) * torch.expm1((gf[:, 24].abs() * 5.0).clamp(max=15.0))
        can_rr = ((((ov[:, _DC_V_IDX] > 0.5) & (gf[:, 35] < 0.5)) | (ov[:, _RET_V_IDX] > 0.5)) & ((money + 20.0 * (gf[:, 30] > 0.5).to(dt)) >= 9.5)).to(dt)
        if self.film_version >= 5:
            spr_n, spr_b = sf[:, 3] - sf[:, 2], sf[:, 5] - sf[:, 4]
            a1_gap, v_gap, rem_sh = (-(sf[:, 6] + off[:, 0])).clamp(min=0.0), (-sf[:, 7]).clamp(min=0.0) * ((gf[:, 18] - 0.5) * 2.0).clamp(0.0, 1.0), (2.0 * gf[:, 20] + gf[:, 21]) * 0.5
            return torch.stack([0.5 * (sf[:, 0] + sf[:, 1]), sf[:, 1] - sf[:, 0], 0.5 * (sf[:, 2] + sf[:, 4]), sf[:, 4] - sf[:, 2], 0.5 * (spr_n + spr_b), spr_b - spr_n, sf[:, 6], a1_gap, v_gap, sf[:, 8], can_rr, sf[:, 9] * (1.0 - can_rr), sf[:, 9] * can_rr, rem_sh], dim=-1)
        extra = [sf[:, 6] + off[:, 0], sf[:, 6] + off[:, 1], can_rr, sf[:, 9] * (1.0 - can_rr), (1.0 - sf[:, 1]) / (1.0 + 2.0 * gf[:, 20] + gf[:, 21]), sf[:, 1] - sf[:, 0]]
        if self.film_version >= 4: extra.append((-sf[:, 7]).clamp(min=0.0) * ((gf[:, 18] - 0.5) * 2.0).clamp(0.0, 1.0))
        return torch.cat([sf, torch.stack(extra, dim=-1)], dim=-1)
    def _win_cond_logit(self, cls_emb: torch.Tensor, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        rs = self._rich_sim(batch) if (self.sim_film or self.film_version >= 5) else None
        sim_h = self.sim_proj(rs[:, :SIM_DIM] if (self.film_version >= 5 and rs is not None) else batch["sim_feats"])
        if self.sim_film and rs is not None:
            gamma, beta = self.sim_film_mlp(rs).chunk(2, dim=-1); h = cls_emb * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        else: h = cls_emb
        return self.full_win_cond_head(torch.cat([h, sim_h], dim=-1)).squeeze(-1)
    def _encode_cls(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        B = batch["global_feats"].shape[0]
        if B == 0: return torch.zeros((0, self.d_model), dtype=batch["global_feats"].dtype, device=batch["global_feats"].device)
        tw, pm = self.token_type_emb.weight, batch["pad_mask"]; pm_cnt = pm.sum(dim=0).tolist()
        max_j, max_c = next((i + 1 for i in range(7, -1, -1) if pm_cnt[16 + i] < B), 0), next((i + 1 for i in range(3, -1, -1) if pm_cnt[24 + i] < B), 0)
        need_mask = any(pm_cnt[k] > 0 for k in range(16 + max_j)) or any(pm_cnt[24 + k] > 0 for k in range(max_c))
        parts: List[torch.Tensor] = [(self.cls_token + tw[0]).expand(B, 1, -1), (self.global_proj(batch["global_feats"]) + tw[1]).unsqueeze(1), (self.boss_emb(batch["boss_id"]) + tw[2]).unsqueeze(1), (self.voucher_proj(batch["owned_vouchers"]) + tw[3]).unsqueeze(1), self.hand_proj(batch["hand_feats"]) + (self.hand_idx_emb.weight + tw[4]).unsqueeze(0)]
        pair_b: Optional[torch.Tensor] = None
        if max_j > 0:
            jc, jn, js = batch["joker_cats"][:, :max_j], batch["joker_nums"][:, :max_j], batch["joker_sem"][:, :max_j]
            j_add = tw[5].view(1, 1, -1) if self.equivariant else (self.joker_slot_emb.weight[:max_j] + tw[5]).unsqueeze(0)
            parts.append(self.joker_proj(torch.cat([self.joker_id_emb(batch["joker_ids"][:, :max_j]), self.joker_ed_emb(jc[..., 0]), self.joker_rar_emb(jc[..., 1]), self.joker_stk_emb(jc[..., 2]), self.joker_vis_emb(jc[..., 3]), jn, js], dim=-1)) + j_add)
            if self.pair_bias:
                jf = torch.cat([js, jn[..., :3]], dim=-1) * ((~pm[:, 16 : 16 + max_j]) & (jc[..., 3] == 1) & (jn[..., 7] < 0.5)).to(jn.dtype).unsqueeze(-1)
                pj = torch.matmul(jf, self.pair_w.transpose(0, 1).reshape(23, self.nhead * 23)).view(B, max_j, self.nhead, 23).transpose(1, 2)
                pair_b = 2.0 * torch.tanh(torch.matmul(pj, jf.unsqueeze(1).transpose(-1, -2)))
        if max_c > 0:
            c_add = tw[6].view(1, 1, -1) if self.equivariant else (self.cons_slot_emb.weight[:max_c] + tw[6]).unsqueeze(0)
            parts.append(self.cons_proj(torch.cat([self.cons_id_emb(batch["cons_ids"][:, :max_c]), batch["cons_nums"][:, :max_c]], dim=-1)) + c_add)
        eff_mask = (pm[:, :16 + max_j] if max_c == 0 else (pm[:, :24 + max_c] if max_j == MAX_JOKERS else torch.cat([pm[:, :16 + max_j], pm[:, 24 : 24 + max_c]], dim=1))) if need_mask else None
        cls = self.encoder(torch.cat(parts, dim=1), src_key_padding_mask=eff_mask, return_cls_only=True, all_cls_valid=(pm_cnt[0] == 0), pair_bias=pair_b)
        return cls + self.derived_proj(self._derived_owned(batch)) if self.use_derived else cls
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cls_emb = self._encode_cls(batch)
        return {"win_cond_logit": self._win_cond_logit(cls_emb, batch), "win_fast_logit": self.fast_win_head(cls_emb).squeeze(-1), "reach_ante_logits": self.reach_ante_head(cls_emb), "expected_ante": self.expected_ante_head(cls_emb).squeeze(-1)}
    def score_fast_batch(self, batch: Dict[str, torch.Tensor]) -> np.ndarray:
        """Score pre-collated batch tensors with fast_win_head only (ignores sim_feats)."""
        with torch.inference_mode(): return torch.sigmoid(self.fast_win_head(self._encode_cls(batch)).squeeze(-1) / self.temp_fast.clamp(min=1e-3)).cpu().numpy().astype(np.float32, copy=False)
    def score_fast(self, states: Sequence[GameState]) -> np.ndarray:
        """Return calibrated [0, 1] unconditional win prob with zero fast_sim calls."""
        if not states: return np.zeros((0,), dtype=np.float32)
        batch, dev = encode_owned_states_batch(states), self.temp_fast.device
        return self.score_fast_batch({k: v.to(dev) for k, v in batch.items()} if dev.type != "cpu" else batch)
    def score_full(self, states: Sequence[Tuple[GameState, CombatStats]]) -> np.ndarray:
        """Return calibrated [0, 1] conditional continuation prob P(Win | s, clears next blind)."""
        if not states: return np.zeros((0,), dtype=np.float32)
        batch, dev = encode_owned_states_batch([s for s, _ in states], [c for _, c in states]), self.temp_full.device
        if dev.type != "cpu": batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.inference_mode(): return torch.sigmoid(self._win_cond_logit(self._encode_cls(batch), batch) / self.temp_full.clamp(min=1e-3)).cpu().numpy().astype(np.float32, copy=False)

def _sanitize_meta(val: Any) -> Any:
    if isinstance(val, dict): return {str(k): _sanitize_meta(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)): return [_sanitize_meta(v) for v in val]
    return val.item() if isinstance(val, np.generic) else (val.tolist() if isinstance(val, np.ndarray) else val)

def save_value_model(model: BalatroValueNet, path: str, meta: Optional[Dict[str, Any]] = None) -> None:
    """Save BalatroValueNet weights, architecture config, temperatures, and metadata."""
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    cfg: Dict[str, Any] = {"d_model": model.d_model, "nhead": model.nhead, "dim_ff": model.dim_ff, "num_layers": model.num_layers, "dropout": model.dropout}
    use_der = bool(getattr(model, "use_derived", model.sim_film))
    if model.sim_film: cfg["sim_film"] = True
    elif use_der: cfg["use_derived"] = True
    if use_der and int(getattr(model, "film_version", 1)) > 1: cfg["film_version"] = int(model.film_version)
    cfg.update({f: True for f in ("equivariant", "pair_bias", "swiglu") if getattr(model, f, False)})
    if float(getattr(model, "drop_path", 0.0)) > 0.0: cfg["drop_path"] = float(model.drop_path)
    torch.save({"feature_version": FEATURE_VERSION, "config": cfg, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": _sanitize_meta(meta or {})}, str(out))

def load_value_model(path: str, device: str = "cpu") -> Tuple[BalatroValueNet, Dict[str, Any]]:
    """Load BalatroValueNet safely with weights_only=True and return (model.eval(), meta)."""
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    model = BalatroValueNet(**dict(ckpt.get("config") or {})).to(device); model.load_state_dict(ckpt["state_dict"], strict=True); model.eval()
    return model, dict(ckpt.get("meta") or {})
