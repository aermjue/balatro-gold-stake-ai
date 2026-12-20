"""Canonical Stake 1-8 pure owned-state featurizer (28 tokens, zero shop leakage)."""
from __future__ import annotations
import math
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np, torch
from balatro_ai.engine.cards import HAND_ORDER, GameState, HandInfo, PlayingCard
from balatro_ai.engine.joker_metadata import BLUEPRINT_INCOMPATIBLE_KEYS
from balatro_ai.sim.catalog import BASE_HANDS, BLINDS, JOKERS, PLANETS, SPECTRALS, TAROTS, VOUCHER_KEYS
from balatro_ai.solver_v2.fast_sim import CombatStats, next_blind_info
from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM, effective_interest_cap, expected_joker_econ_per_round, infer_primary_hand, joker_live_scalars, joker_semantic_vec
FEATURE_VERSION, GLOBAL_DIM, SIM_DIM, NUM_STATE_TOKENS, MAX_JOKERS, MAX_CONSUMABLES, NUM_HANDS = 1, 72, 10, 28, 8, 4, 12
JOKER_VOCAB: Dict[str, int] = {k: i + 1 for i, k in enumerate(sorted(JOKERS))}
JOKER_VOCAB_SIZE: int = len(JOKER_VOCAB) + 1
CONS_VOCAB: Dict[str, int] = {k: i + 1 for i, k in enumerate(sorted(set(TAROTS) | set(PLANETS) | set(SPECTRALS)))}
CONS_VOCAB_SIZE: int = len(CONS_VOCAB) + 1
BLIND_VOCAB: Dict[str, int] = {k: i + 1 for i, k in enumerate(sorted(BLINDS))}
BLIND_VOCAB_SIZE: int = len(BLIND_VOCAB) + 1
VOUCHER_INDEX: Dict[str, int] = {k: i for i, k in enumerate(sorted(VOUCHER_KEYS))}
NUM_VOUCHERS: int = len(VOUCHER_INDEX)
_JOKER_SEM_BY_ID = np.zeros((JOKER_VOCAB_SIZE, JOKER_SEM_DIM), dtype=np.float32)
for _jk, _jid in JOKER_VOCAB.items(): _JOKER_SEM_BY_ID[_jid] = joker_semantic_vec(_jk)
_DECK_IDX, _SLOT_IDX, _EDITION_IDX = {"b_yellow": 0, "b_blue": 1, "b_red": 2, "b_checkered": 3, "b_plasma": 4, "b_abandoned": 5}, {"Small": 0, "Big": 1, "Boss": 2}, {"foil": 1, "holo": 2, "polychrome": 3, "negative": 4}
_SET_CODE, _COMBAT_TAROTS, _ECON_TAROTS = {"Tarot": 1.0, "Planet": 2.0, "Spectral": 3.0}, frozenset({"c_justice", "c_chariot"}), frozenset({"c_hermit", "c_temperance"})
_BASE_HAND_STATS = {hn: (int(BASE_HANDS.get(hn, {}).get("chips", 0) or 0), int(BASE_HANDS.get(hn, {}).get("mult", 0) or 0)) for hn in HAND_ORDER}
_CAND_HANDS = ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House", "Four of a Kind")
_ECON_EVAL_KEYS = frozenset({"j_golden", "j_egg", "j_astronomer", "j_cartomancer", "j_matador", "j_gift", "j_rocket", "j_cloud_9", "j_satellite", "j_mail", "j_trading", "j_delayed_grat", "j_faceless", "j_todo_list", "j_business", "j_reserved_parking", "j_rough_gem", "j_ticket", "j_midas_mask", "j_chaos", "j_hallucination", "j_riff_raff", "j_perkeo", "j_sixth_sense", "j_vagabond", "j_diet_cola", "j_blueprint", "j_brainstorm"})
_STATELESS_ECON, _DECK_ECON = frozenset({"j_golden", "j_egg", "j_astronomer", "j_cartomancer", "j_matador"}), frozenset({"j_cloud_9", "j_rough_gem", "j_sixth_sense"})
_CTX_ECON = frozenset({"j_mail", "j_trading", "j_faceless", "j_business", "j_reserved_parking", "j_ticket", "j_midas_mask", "j_hallucination"})
_STATE_DEP_SCALAR = frozenset({"j_blueprint", "j_brainstorm", "j_stencil", "j_swashbuckler", "j_supernova", "j_fortune_teller", "j_steel_joker", "j_drivers_license", "j_bull", "j_bootstraps", "j_blue_joker", "j_stone", "j_erosion", "j_abstract", "j_baseball", "j_blackboard", "j_card_sharp", "j_baron", "j_shoot_the_moon", "j_banner", "j_mystic_summit", "j_half", "j_throwback", "j_acrobat", "j_seeing_double", "j_flower_pot", "j_duo", "j_trio", "j_family", "j_order", "j_tribe"})
_DECK_SCALAR, _PRIM_SCALAR = frozenset({"j_steel_joker", "j_drivers_license", "j_stone", "j_blackboard", "j_baron", "j_shoot_the_moon"}), frozenset({"j_half", "j_seeing_double", "j_flower_pot", "j_duo", "j_trio", "j_family", "j_order", "j_tribe"})
_PRIM_DEP_KEYS = _PRIM_SCALAR | frozenset({"j_blueprint", "j_brainstorm", "j_supernova", "j_card_sharp", "j_delayed_grat", "j_todo_list"})
_PRIM_BIT = {k: (1 << i) for i, k in enumerate(("j_blackboard", "j_bloodstone", "j_arrowhead", "j_onyx_agate", "j_rough_gem", "j_lusty_joker", "j_greedy_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_smeared", "j_four_fingers", "j_burglar", "j_burnt", "j_trousers", "j_half", "j_runner", "j_order", "j_shortcut", "j_tribe", "j_ancient", "j_crafty", "j_droll", "j_duo", "j_card_sharp", "j_supernova", "j_green_joker", "j_ride_the_bus", "j_square", "j_jolly", "j_sly", "j_stuntman", "j_baron", "j_trio", "j_zany", "j_wily", "j_family"))}
_DECK_FALLBACK = np.array([0.0] * 11 + [0.25, 1.0 / 13.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
_JOKER_KEY_INFO: Dict[str, Tuple[Any, ...]] = {k: (JOKER_VOCAB[k], k in _ECON_EVAL_KEYS, k in _STATE_DEP_SCALAR, _PRIM_BIT.get(k, 0), k in _PRIM_DEP_KEYS, int(s[0] > 0.5), int(s[1] > 0.5), (int(s[1] > 0.5 and s[3] > 0.5) << 12) | (int(s[2] > 0.5 and s[3] > 0.5) << 24) | (int(s[6] > 0.5) << 30) | (int(s[5] > 0.5) << 36) | (int(s[7] > 0.5) << 42), k in ("j_blueprint", "j_brainstorm")) for k in JOKERS for s in (joker_semantic_vec(k),)}
_UNK_JINFO = (0, False, False, 0, False, 0, 0, 0, False)
_RETRIG_CP_KEYS = frozenset({"j_sock_and_buskin", "j_hanging_chad", "j_dusk", "j_hack", "j_selzer", "j_mime"})
_ED_BON = {"foil": (50.0, 0.0, 1.0), "holo": (0.0, 10.0, 1.0), "polychrome": (0.0, 0.0, 1.5)}
def _ab_sig(ab: Any) -> Any:
    ex = ab.get("extra"); ex_s: Any = (ex.get("chips"), ex.get("chip_mod"), ex.get("mult"), ex.get("s_mult"), ex.get("Xmult"), ex.get("dollars"), ex.get("min"), ex.get("max")) if isinstance(ex, dict) else (ex if isinstance(ex, (int, float, str, bool, type(None))) else repr(ex))
    return (ab.get("mult"), ab.get("t_mult"), ab.get("t_chips"), ab.get("x_mult"), ab.get("Xmult"), ab.get("caino_xmult"), ab.get("loyalty_remaining"), ex_s)
def _clamp_log_ratio(num: float, denom: float) -> float:
    n, d = (float(num) if math.isfinite(num) and num > 0.0 else 0.0), (float(denom) if math.isfinite(denom) and denom > 1.0 else 1.0)
    v = math.log(max(1e-4, n / d)); return -2.0 if v < -8.0 else (2.0 if v > 8.0 else v * 0.25)
def _deck_summary(full_deck: Sequence[PlayingCard]) -> Tuple[np.ndarray, int, int]:
    if not full_deck: return _DECK_FALLBACK, 0, 0
    n_vis = blue = purple = red = gold_s = steel = glass = gold_e = lucky = other_e = ed_cnt = faces = kings = queens = lows = gold_live = 0
    suit_cnt, rank_cnt = {"Spades": 0, "Hearts": 0, "Clubs": 0, "Diamonds": 0}, {}
    for c in full_deck:
        if c.hidden: continue
        n_vis += 1; s, enh = c.seal, c.enhancement; ed_cnt += int(bool(c.edition))
        if s == "Blue": blue += 1
        elif s == "Purple": purple += 1
        elif s == "Red": red += 1
        elif s == "Gold": gold_s += 1
        if enh == "m_steel": steel += 1
        elif enh == "m_glass": glass += 1
        elif enh == "m_gold": gold_e += 1; gold_live += int(not c.debuff)
        elif enh == "m_lucky": lucky += 1
        elif enh != "none": other_e += 1
        if enh != "m_stone":
            if c.suit in suit_cnt: suit_cnt[c.suit] += 1
            if (rid := c.rank_id) > 0:
                rank_cnt[rid] = rank_cnt.get(rid, 0) + 1
                if 11 <= rid <= 13: faces += 1; kings += int(rid == 13); queens += int(rid == 12)
                elif 2 <= rid <= 5: lows += 1
    if n_vis == 0: return _DECK_FALLBACK, 0, 0
    inv = 1.0 / n_vis
    return np.array([n_vis / 52.0, blue * inv, purple * inv, red * inv, gold_s * inv, steel * inv, glass * inv, gold_e * inv, lucky * inv, other_e * inv, ed_cnt * inv, max(suit_cnt.values()) * inv, max(rank_cnt.values(), default=0) * inv, faces * inv, kings * inv, queens * inv, lows * inv], dtype=np.float32), gold_live, len(full_deck)
def _build_hands_res(hands: Dict[str, HandInfo]) -> Tuple[np.ndarray, Tuple[Any, ...]]:
    out, lvs, playeds = np.zeros((NUM_HANDS, 6), dtype=np.float32), [1] * NUM_HANDS, [0] * NUM_HANDS
    for i, hn in enumerate(HAND_ORDER):
        h = hands.get(hn); lv, pl, ch, mu = (max(1, int(h.level)), max(0, int(h.played)), max(0, int(h.chips)), max(0, int(h.mult))) if h is not None else (1, 0, *_BASE_HAND_STATS[hn])
        lvs[i], playeds[i] = lv, pl; out[i, :4] = (math.log1p(lv - 1) / 3.0, math.log1p(pl) * 0.25, math.log1p(ch) / 6.0, math.log1p(mu) * 0.2)
    max_lv, max_pl = max(lvs), max(playeds)
    for i in range(NUM_HANDS): out[i, 4], out[i, 5] = float(max_lv > 1 and lvs[i] == max_lv), float(max_pl > 0 and playeds[i] == max_pl)
    return out, tuple([(int(h.level), int(h.played)) if (h := hands.get(hn)) is not None else None for hn in _CAND_HANDS])
def _alloc_batch_np(n: int) -> Dict[str, np.ndarray]:
    return {"global_feats": np.zeros((n, GLOBAL_DIM), dtype=np.float32), "sim_feats": np.zeros((n, SIM_DIM), dtype=np.float32), "boss_id": np.zeros((n,), dtype=np.int64), "owned_vouchers": np.zeros((n, NUM_VOUCHERS), dtype=np.float32), "hand_feats": np.zeros((n, NUM_HANDS, 6), dtype=np.float32), "joker_ids": np.zeros((n, MAX_JOKERS), dtype=np.int64), "joker_cats": np.zeros((n, MAX_JOKERS, 4), dtype=np.int64), "joker_nums": np.zeros((n, MAX_JOKERS, 8), dtype=np.float32), "joker_sem": np.empty((0,), dtype=np.float32), "cons_ids": np.zeros((n, MAX_CONSUMABLES), dtype=np.int64), "cons_nums": np.zeros((n, MAX_CONSUMABLES, 4), dtype=np.float32), "pad_mask": np.zeros((n, NUM_STATE_TOKENS), dtype=np.bool_)}
def _econ_key(j: Any, state: GameState, fd_id: int, n_j: int, ectx: Any, ph: str) -> Any:
    k = j.key
    if k in _STATELESS_ECON: return k
    if k in _DECK_ECON: return (k, fd_id)
    if k in _CTX_ECON: return (k, fd_id, ectx)
    if k == "j_gift": return (k, n_j + len(state.consumables))
    if k == "j_vagabond": return (k, int(state.money) <= 4)
    if k == "j_diet_cola": return (k, j.eternal)
    if k == "j_chaos": return (k, "v_reroll_surplus" in state.vouchers, "v_reroll_glut" in state.vouchers)
    if k == "j_riff_raff": return (k, max(0, int(state.joker_slots) - n_j))
    if k == "j_satellite": return (k, id(state.hands))
    if k == "j_perkeo": return (k, bool(state.consumables), any(c.key in _ECON_TAROTS for c in state.consumables))
    if k == "j_delayed_grat": return (k, ph, ectx[0], int(state.base_discards or 0), int(state.stake), state.deck)
    if k == "j_todo_list": return (k, ph, ectx[0], state.get_todo_hand())
    if k == "j_rocket":
        ab = j.ability if isinstance(j.ability, dict) else {}; ex = ab.get("extra")
        return (k, int(state.ante), ex.get("dollars", 1) if isinstance(ex, dict) else (ab.get("dollars", 1) or 1))
    return None
def _encode_all(states: Sequence[GameState], combats: Optional[Sequence[Optional[CombatStats]]], bufs: Dict[str, np.ndarray]) -> None:
    gf_all, sf_all, bid_all, ov_all, hf_all = bufs["global_feats"], bufs["sim_feats"], bufs["boss_id"], bufs["owned_vouchers"], bufs["hand_feats"]
    ji_all, jc_all, jn_all, ci_all, cn_all, pm_all = bufs["joker_ids"], bufs["joker_cats"], bufs["joker_nums"], bufs["cons_ids"], bufs["cons_nums"], bufs["pad_mask"]
    c_deck: Dict[int, Any] = {}; c_vouch: Dict[Any, Any] = {}; c_hands: Dict[int, Any] = {}; c_hands_v: Dict[Any, Any] = {}; c_blind: Dict[Any, Any] = {}
    c_prim: Dict[Any, str] = {}; c_jscal: Dict[Any, Any] = {}; c_jecon: Dict[Any, float] = {}; c_cons: Dict[Any, Any] = {}
    c_gfb: Dict[Any, np.ndarray] = {}; c_jpref: Dict[Any, Any] = {}; seen_pk: set = set()
    prev_vk = prev_hid = prev_gfbk = prev_gfbv = prev_vval = prev_hp = prev_bk = prev_bv = None
    log1p, log, copysign = math.log1p, math.log, math.copysign
    for row, state in enumerate(states):
        combat = combats[row] if combats is not None else None
        gf, pm, j_ids, j_cats, j_nums = gf_all[row], pm_all[row], ji_all[row], jc_all[row], jn_all[row]
        fd_id, h_id = id(state.full_deck), id(state.hands)
        deck_vec, gold_live, deck_len = c_deck.get(fd_id) or c_deck.setdefault(fd_id, _deck_summary(state.full_deck))
        if (v_key := (id(state.vouchers), state.deck, int(state.interest_cap or 25))) != prev_vk:
            if (v_res := c_vouch.get(v_key)) is None:
                v_arr = np.zeros(NUM_VOUCHERS, dtype=np.float32)
                for vk in state.vouchers:
                    if vk in VOUCHER_INDEX: v_arr[VOUCHER_INDEX[vk]] = 1.0
                base_rc = max(0, 5 - 2 * ("v_reroll_surplus" in state.vouchers) - 2 * ("v_reroll_glut" in state.vouchers))
                v_res = c_vouch.setdefault(v_key, (v_arr, effective_interest_cap(state), base_rc, "v_petroglyph" in state.vouchers))
            prev_vk, prev_vval = v_key, v_res
        ov_all[row], cap, base_rc, has_petro = prev_vval
        if h_id != prev_hid:
            if (h_pair := c_hands.get(h_id)) is None:
                hg = state.hands.get; h_sig = tuple([(int(h.level), int(h.played), int(h.chips), int(h.mult)) if (h := hg(hn)) is not None else None for hn in HAND_ORDER])
                h_pair = c_hands_v.get(h_sig) or c_hands_v.setdefault(h_sig, _build_hands_res(state.hands)); c_hands[h_id] = h_pair
            prev_hid, prev_hp = h_id, h_pair
        hf_all[row], cand_h_sig = prev_hp
        if combat is not None:
            sf_all[row] = (max(0.0, min(1.0, float(combat.p_next) if math.isfinite(combat.p_next) else 0.0)), max(0.0, min(1.0, float(combat.p_boss) if math.isfinite(combat.p_boss) else 0.0)), _clamp_log_ratio(combat.q25_next, combat.next_target), _clamp_log_ratio(combat.mean_next, combat.next_target), _clamp_log_ratio(combat.q25_boss, combat.boss_target), _clamp_log_ratio(combat.mean_boss, combat.boss_target), _clamp_log_ratio(combat.ante8_2x_ratio, 1.0), _clamp_log_ratio(combat.ante8_6x_ratio, 1.0), max(0.0, min(10.0, float(combat.hands_saved) if math.isfinite(combat.hands_saved) else 0.0)) * 0.2, float(bool(combat.has_boss_counter)))
        jokers, b_obj, ante = state.jokers, state.blind, int(state.ante); n_jokers, pref_len = len(jokers), len(jokers) - 1
        has_chicot_pre = any(j.key == "j_chicot" and not j.hidden and not j.debuff for j in jokers)
        if (b_key := (state.state_name, ante, int(state.stake), state.deck, state.blind_on_deck, id(b_obj), id(state.blind_choices), has_chicot_pre)) != prev_bk:
            if (b_res := c_blind.get(b_key)) is None:
                slot, _, boss_key, _, _ = next_blind_info(state)
                base_cash = (0.0 if int(state.stake) >= 2 else 3.0) if slot == "Small" else (4.0 if slot == "Big" else float(BLINDS.get(boss_key, {}).get("dollars", 5) or (8 if boss_key.startswith("bl_final_") else 5)))
                b_res = c_blind.setdefault(b_key, (slot, BLIND_VOCAB.get(boss_key, 0), base_cash))
            prev_bk, prev_bv = b_key, b_res
        slot, bid_all[row], base_cash = prev_bv
        rem_blinds = 0 if ante > 8 else ({"Small": 3, "Big": 2, "Boss": 1}.get(slot, 1) + 3 * max(0, 8 - ante))
        rem_key = min(6, rem_blinds) if 1 <= ante <= 8 else 6
        pk = (rem_key, *map(id, jokers[:-1])) if pref_len >= 1 else None
        pref = c_jpref.get(pk) if pk is not None else None
        et_cnt = rent_cnt = deb_cnt = per_act = ttm = mime = r_acc = prim_bits = 0
        has_perish = False; min_perish, j_cash, tot_c, tot_m, prod_xm = 5.0, 0.0, 0.0, 0.0, 1.0
        start_idx, can_cache_pk = 0, False
        if pref is not None:
            np_k, p_ids, p_cats, p_nums, p_acc = pref; j_ids[:np_k], j_cats[:np_k], j_nums[:np_k] = p_ids, p_cats, p_nums
            et_cnt, rent_cnt, deb_cnt, per_act, has_perish, min_perish, ttm, mime, j_cash, tot_c, tot_m, prod_xm, r_acc, prim_bits = p_acc; start_idx = pref_len
        elif pk is not None:
            if pk in seen_pk: can_cache_pk = not any(j.hidden or j.key in _STATE_DEP_SCALAR or (j.key in _ECON_EVAL_KEYS and j.key not in _STATELESS_ECON) for j in jokers[:-1])
            else: seen_pk.add(pk)
        ectx: Any = None; prim_hand: Optional[str] = None; cp_best: Any = None; has_hid_j: Optional[bool] = None
        for idx in range(start_idx, n_jokers):
            if can_cache_pk and idx == pref_len:
                np_k = min(pref_len, MAX_JOKERS)
                c_jpref[pk] = (np_k, j_ids[:np_k].copy(), j_cats[:np_k].copy(), j_nums[:np_k].copy(), (et_cnt, rent_cnt, deb_cnt, per_act, has_perish, min_perish, ttm, mime, j_cash, tot_c, tot_m, prod_xm, r_acc, prim_bits))
            j = jokers[idx]; ed_id, sc_f, r_raw = _EDITION_IDX.get(j.edition, 0), (int(j.sell_cost) if j.sell_cost > 0 else 0) / 15.0, int(j.rarity or 1)
            r_clamp = 0 if r_raw < 0 else (4 if r_raw > 4 else r_raw)
            if j.hidden or j.eternal or j.rental or j.debuff or j.perishable:
                je, jr, jd, jp = int(j.eternal), int(j.rental), int(j.debuff), j.perishable
                pl = 5.0 if not jp else (0.0 if jd else (0.0 if (j.perish_tally is not None and j.perish_tally <= 0) else (5.0 if j.perish_tally is None else float(min(5, j.perish_tally)))))
                eff_jp = bool(jp and not (1 <= ante <= 8 and not jd and pl >= rem_blinds))
                et_cnt += je; rent_cnt += jr; deb_cnt += jd
                if eff_jp and not jd: has_perish = True; per_act += int(pl > 0.0); min_perish = min(min_perish, pl)
                stk, pl_f, fje, fjr, fjd = je | (2 * int(eff_jp)) | (4 * jr) | (8 * jd), (pl * 0.2 if eff_jp else 1.0), float(je), float(jr), float(jd)
                if j.hidden:
                    if idx < MAX_JOKERS: j_cats[idx] = (ed_id, 0, stk, 2); j_nums[idx, 3:] = (sc_f, pl_f, fje, fjr, fjd)
                    continue
            else: jd = stk = 0; pl_f, fje, fjr, fjd = 1.0, 0.0, 0.0, 0.0
            jid, is_ec, is_sd, ph_b, p_dep, b_c, b_m, base_rm, is_cp = _JOKER_KEY_INFO.get(j.key, _UNK_JINFO)
            if not jd:
                prim_bits |= ph_b
                if p_dep and prim_hand is None:
                    pb_all = prim_bits
                    for o in jokers[idx:]:
                        if not o.hidden and not o.debuff: pb_all |= _JOKER_KEY_INFO.get(o.key, _UNK_JINFO)[3]
                    prim_hand = c_prim.get(pk_p := (fd_id, cand_h_sig, pb_all, state.deck, ante <= 3, int(state.hand_size or 8), id(b_obj))) or c_prim.setdefault(pk_p, infer_primary_hand(state)[0])
                ttm += int(j.key == "j_to_the_moon"); mime += int(j.key == "j_mime")
                if is_cp and has_hid_j is None: has_hid_j = any(o.hidden for o in jokers)
                if is_cp and not has_hid_j:
                    if cp_best is None:
                        compat = [o for o in jokers if not o.debuff and o.key not in ("j_blueprint", "j_brainstorm") and o.key not in BLUEPRINT_INCOMPATIBLE_KEYS]
                        b_sc, b_raw = (-1.0, -1), (0.0, 0.0, 1.0)
                        for cj in compat:
                            tc, tm, txm = joker_live_scalars(cj, state, prim_hand or "Pair"); bc0, bm0, be0 = _ED_BON.get(cj.edition or "", (0.0, 0.0, 1.0))
                            rc, rm, rxm = max(0.0, tc - bc0), max(0.0, tm - bm0), max(1.0, txm / be0)
                            if (sc_k := ((1.5 if cj.key in _RETRIG_CP_KEYS else 1.0) * rxm * (1.0 + 0.03 * rm + 0.005 * rc), int(cj.rarity or 1))) > b_sc: b_sc, b_raw = sc_k, (rc, rm, rxm)
                        cp_best = (*b_raw, max((expected_joker_econ_per_round(cj, state) for cj in compat if cj.key in _ECON_EVAL_KEYS and cj.key != "j_to_the_moon"), default=0.0))
                    j_cash += cp_best[3]; c_ed, m_ed, xm_ed = _ED_BON.get(j.edition or "", (0.0, 0.0, 1.0))
                    jc, jm, jxm = cp_best[0] + c_ed, cp_best[1] + m_ed, max(1.0, cp_best[2] * xm_ed)
                    rs = (jc, jm, jxm, log1p(jc) / 6.0, log1p(jm) * 0.2, log(jxm) / 3.0, base_rm | int(b_c or jc > 0.0) | (int(b_m or jm > 0.0) << 6) | (int(jxm > 1.05) << 18))
                else:
                    if is_ec and j.key != "j_to_the_moon":
                        if ectx is None and (j.key in _CTX_ECON or j.key in ("j_delayed_grat", "j_todo_list")):
                            live_k = [o.key for o in jokers if not o.hidden and not o.debuff]
                            ectx = ("j_burglar" in live_k, "j_pareidolia" in live_k, "j_green_joker" in live_k or "j_banner" in live_k, "j_midas_mask" in live_k, "j_ticket" in live_k, sum(1 for k2 in live_k if k2 == "j_oops"), float(state.probabilities_normal or 1.0))
                        ek = _econ_key(j, state, fd_id, n_jokers, ectx, prim_hand or "")
                        j_cash += (c_jecon.get(ek) if ek in c_jecon else c_jecon.setdefault(ek, expected_joker_econ_per_round(j, state))) if ek is not None else expected_joker_econ_per_round(j, state)
                    ab_sk = _ab_sig(j.ability) if j.ability else ()
                    if not is_sd: sk: Any = (j.key, j.edition, ab_sk)
                    elif j.key in _PRIM_SCALAR: sk = (j.key, j.edition, ab_sk, prim_hand)
                    elif j.key in _DECK_SCALAR and deck_len > 0: sk = (j.key, j.edition, ab_sk, fd_id, int(state.hand_size or 8) if j.key in ("j_baron", "j_shoot_the_moon") else 0)
                    elif j.key == "j_abstract": sk = (j.key, j.edition, ab_sk, n_jokers)
                    else: sk = (j.key, j.edition, ab_sk, max(0, int(state.money))) if j.key in ("j_bull", "j_bootstraps") else None
                    if (rs := (c_jscal.get(sk) if sk is not None else None)) is None:
                        jc, jm, jxm = joker_live_scalars(j, state, prim_hand or "Pair"); jxm = max(1.0, jxm)
                        rs = (jc, jm, jxm, log1p(jc) / 6.0, log1p(jm) * 0.2, log(jxm) / 3.0, base_rm | int(b_c or jc > 0.0) | (int(b_m or jm > 0.0) << 6) | (int(jxm > 1.05) << 18))
                        if sk is not None: c_jscal[sk] = rs
                jc, jm, jxm, ljc, ljm, ljxm, r_pk = rs; tot_c += jc; tot_m += jm; prod_xm = min(1e9, prod_xm * jxm); r_acc += r_pk
            else: ljc = ljm = ljxm = 0.0
            if idx < MAX_JOKERS: j_ids[idx], j_cats[idx], j_nums[idx] = jid, (ed_id, r_clamp, stk, 1), (ljc, ljm, ljxm, sc_f, pl_f, fje, fjr, fjd)
        stake, money = max(1, min(8, int(state.stake))), int(state.money)
        raw_js, raw_cs = max(0, int(state.joker_slots)), max(0, int(state.consumable_slots)); denom_js = max(1, raw_js)
        eff_rc = 0 if (state.reroll_cost == 0 and state.state_name != "SHOP" and "tag_d_six" in state.tags) else base_rc
        gfb_k = (stake, ante, state.deck, slot, cap, fd_id, state.round, state.skips, state.tarots_used, eff_rc, state.boss_rerolled, state.bankrupt_at, raw_js, n_jokers, raw_cs, len(state.consumables), state.base_hands, state.base_discards, state.hand_size, has_petro)
        if gfb_k != prev_gfbk:
            if (gf_base := c_gfb.get(gfb_k)) is None:
                gb = np.zeros(61, dtype=np.float32); gb[0], gb[stake] = stake * 0.125, 1.0
                if state.deck in _DECK_IDX: gb[9 + _DECK_IDX[state.deck]] = 1.0
                gb[15] = (int(state.base_hands) if int(state.base_hands or 0) > 0 else (4 + (1 if state.deck == "b_blue" else (-1 if state.deck == "b_black" else 0)))) / 6.0
                gb[16] = (max(0, int(state.base_discards or 0)) if (int(state.base_discards or 0) > 0 or int(state.base_hands or 0) > 0 or has_petro) else ((2 if stake >= 5 else 3) + int(state.deck == "b_red"))) / 6.0
                gb[17:20] = ((int(state.hand_size) if state.hand_size > 0 else 8) / 12.0, ante * 0.125, int(state.round) / 24.0)
                gb[20 + _SLOT_IDX.get(slot, 0)] = 1.0; gb[25], gb[30] = cap * 0.01, float(state.bankrupt_at < 0)
                if ante <= 8: gb[23] = max(0, {"Small": 3, "Big": 2, "Boss": 1}.get(slot, 1) + 3 * (8 - ante) - 1) / 24.0
                gb[31:39] = (max(0, state.skips) * 0.1, max(0, state.tarots_used) * 0.04, eff_rc / 15.0, 0.0, float(bool(state.boss_rerolled)), n_jokers / denom_js, max(0, raw_js - n_jokers) * 0.2, raw_js * 0.125)
                if raw_cs > len(state.consumables): gb[43] = (raw_cs - len(state.consumables)) * 0.25
                gb[44:61] = deck_vec; gf_base = c_gfb.setdefault(gfb_k, gb)
            prev_gfbk, prev_gfbv = gfb_k, gf_base
        gf[:61] = prev_gfbv; gf[24] = copysign(log1p(abs(money)), money) * 0.2
        eff_m = money - 3 * rent_cnt
        if cap > 0:
            if eff_m > 0: gf[26] = min(eff_m, cap) / cap
            if eff_m > cap: gf[27] = log1p(eff_m - cap) * 0.2
        interest = 0.0 if (state.deck == "b_green" or cap <= 0 or eff_m < 5) else float(min(cap // 5, eff_m // 5) * max(1 + ttm, int(state.interest_amount or 1)))
        gold_cash = 3.0 * gold_live * min(1.0, float(state.hand_size or 8) / max(1, deck_len)) * 0.75 * (1 + mime) if gold_live > 0 else 0.0
        gf[28] = max(-4.0, min(4.0, (base_cash + interest + j_cash + gold_cash - 3.0 * rent_cnt) * 0.04))
        if rent_cnt: gf[29] = rent_cnt * 0.2
        if et_cnt: gf[39] = et_cnt / denom_js
        if per_act: gf[40] = per_act * 0.2
        gf[41] = (min_perish * 0.2) if has_perish else 1.0
        if deb_cnt: gf[42] = deb_cnt * 0.2
        gf[61:72] = ((r_acc & 63) * 0.2, ((r_acc >> 6) & 63) * 0.2, ((r_acc >> 12) & 63) * 0.2, ((r_acc >> 18) & 63) * 0.2, ((r_acc >> 24) & 63) * 0.2, ((r_acc >> 30) & 63) * 0.2, ((r_acc >> 36) & 63) * 0.2, ((r_acc >> 42) & 63) * 0.2, log1p(tot_c) / 7.0, log1p(tot_m) / 6.0, log(prod_xm) * 0.25)
        if (nc := min(len(state.consumables), MAX_CONSUMABLES)) > 0:
            if (c_res := c_cons.get(c_key := tuple((c.key, c.set, c.edition) for c in state.consumables[:MAX_CONSUMABLES]))) is None:
                ci, cn = np.zeros(MAX_CONSUMABLES, dtype=np.int64), np.zeros((MAX_CONSUMABLES, 4), dtype=np.float32)
                for idx, (ck, cs, ce) in enumerate(c_key): ci[idx], cn[idx] = CONS_VOCAB.get(ck, 0), (_SET_CODE.get(cs, 0.0) * 0.25, float(ck in _COMBAT_TAROTS), float(ck in _ECON_TAROTS), float(ce == "negative"))
                c_res = c_cons.setdefault(c_key, (ci, cn))
            ci_all[row], cn_all[row] = c_res
        if (nj := min(n_jokers, MAX_JOKERS)) < MAX_JOKERS: pm[16 + nj : 24] = True
        if nc < MAX_CONSUMABLES: pm[24 + nc : 28] = True
    bufs["joker_sem"] = _JOKER_SEM_BY_ID[ji_all]
def encode_owned_state(state: GameState, combat: Optional[CombatStats] = None) -> Dict[str, np.ndarray]:
    """Encode strictly the owned run state `s'` into 12 numpy arrays (zero shop leakage)."""
    bufs = _alloc_batch_np(1); _encode_all((state,), (combat,), bufs)
    return {k: (np.array(v[0], dtype=v.dtype) if k == "boss_id" else v[0]) for k, v in bufs.items()}
def collate_encoded_states(items: Sequence[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    """Collate encoded owned-state dicts into batched PyTorch tensors."""
    if not items: bufs = _alloc_batch_np(0); bufs["joker_sem"] = np.zeros((0, MAX_JOKERS, JOKER_SEM_DIM), dtype=np.float32); return {k: torch.from_numpy(v) for k, v in bufs.items()}
    return {k: torch.from_numpy(np.stack([it[k] for it in items], axis=0)) for k in items[0]}
def encode_owned_states_batch(states: Sequence[GameState], combats: Optional[Sequence[Optional[CombatStats]]] = None) -> Dict[str, torch.Tensor]:
    """Fast batched encoder reusing deck/hand/voucher/blind/joker summaries within one call."""
    bufs = _alloc_batch_np(len(states))
    if states: _encode_all(states, combats, bufs)
    else: bufs["joker_sem"] = np.zeros((0, MAX_JOKERS, JOKER_SEM_DIM), dtype=np.float32)
    return {k: torch.from_numpy(v) for k, v in bufs.items()}
