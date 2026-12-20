"""Pure-Python reference mirror of _fast_core.pyx blind trajectory simulator."""
from __future__ import annotations
import copy, math
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from balatro_ai.engine.cards import RANK_BASE_CHIPS, RANK_TO_ID, BlindInfo, GameState, JokerCard, PlayingCard
from balatro_ai.engine.joker_metadata import BLUEPRINT_INCOMPATIBLE_KEYS
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver.joker_order import fast_scoring_joker_order
_M64, _S_ID = 0xFFFFFFFFFFFFFFFF, {"Spades": 1, "Hearts": 2, "Clubs": 3, "Diamonds": 4}
_DYN_CP_KEYS = frozenset({"j_card_sharp", "j_acrobat", "j_dusk", "j_triboulet", "j_photograph", "j_baron", "j_sock_and_buskin", "j_hanging_chad", "j_loyalty_card", "j_bloodstone", "j_onyx_agate", "j_arrowhead", "j_ancient", "j_idol", "j_mime", "j_selzer", "j_seltzer", "j_obelisk", "j_vampire", "j_hologram", "j_blackboard", "j_duo", "j_trio", "j_family", "j_order", "j_tribe"})
def _resolve_copier_target(j: JokerCard, jokers: Iterable[JokerCard]) -> Optional[JokerCard]:
    """Safely resolve Blueprint/Brainstorm target with cycle detection."""
    jlist = list(jokers); cur = next((i for i, o in enumerate(jlist) if o is j), -1); visited: Set[int] = set()
    while cur not in visited and 0 <= cur < len(jlist):
        visited.add(cur); cand = jlist[cur]
        if cand.hidden or cand.debuff: return None
        if cand.key == "j_blueprint": cur += 1
        elif cand.key == "j_brainstorm": cur = 0
        else: return None if cand.key in BLUEPRINT_INCOMPATIBLE_KEYS else cand
    return None
def synth_standard_deck(state: GameState) -> List[PlayingCard]:
    """Synthesize a canonical deck when `state.full_deck` is empty or partial."""
    suits, ranks = (("Spades", "Spades", "Hearts", "Hearts") if state.deck == "b_checkered" else ("Spades", "Hearts", "Clubs", "Diamonds")), (("2", "3", "4", "5", "6", "7", "8", "9", "10", "Ace") if state.deck == "b_abandoned" else ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"))
    return [PlayingCard(index=i, sort_id=i, rank=r, rank_id=(rid := RANK_TO_ID[r]), suit=s, base_chips=RANK_BASE_CHIPS[rid]) for i, (s, r) in enumerate(((s, r) for s in suits for r in ranks), 1)]
def _clone_sim_state(state: GameState, jokers: Sequence[JokerCard], money_ovr: Optional[int], boss: Optional[BlindInfo]) -> GameState:
    sim = copy.copy(state); sim.jokers = [copy.copy(j) for j in jokers]
    for j in sim.jokers: j.ability = copy.deepcopy(j.ability) if isinstance(j.ability, dict) else {}
    sim.hands, sim.targets, sim.blind, sim.money = {k: copy.copy(v) for k, v in state.hands.items()}, (dict(state.targets) if isinstance(state.targets, dict) else {}), (copy.copy(boss) if boss is not None else BlindInfo()), (int(money_ovr) if money_ovr is not None else state.money); return sim
def _find_straight(rmap: Dict[int, Any], req_fl: int, max_gap: int, must_v: Any = None) -> List[Any]:
    if must_v is not None:
        for r_hi in range(14, req_fl - 1, -1):
            if (v0 := rmap.get(r_hi)) is None: continue
            seq, last_r = [v0], r_hi
            for r_try in range(r_hi - 1, 0, -1):
                if (r_try == 1 and r_hi == 14) or (v := rmap.get(14 if r_try == 1 else r_try)) is None: continue
                if not (1 <= last_r - r_try <= max_gap): break
                seq.append(v); last_r = r_try
                if len(seq) == req_fl: break
            if len(seq) == req_fl and any(x is must_v for x in seq): return seq
        return []
    seq, last_r = [], -1
    for r_try in range(14, 0, -1):
        if not (v := rmap.get(14 if r_try == 1 else r_try)): continue
        seq, last_r = (seq + [v], r_try) if (last_r < 0 or 1 <= last_r - r_try <= max_gap) else ([v], r_try)
        if len(seq) == req_fl: return seq
    return []
def _rk_in_str(rk_cnt: Counter, f_rk: int, req_str: int, max_gap: int) -> bool:
    if not (2 <= f_rk <= 14) or rk_cnt.get(f_rk, 0) <= 0: return False
    for r0 in ((f_rk, 1) if f_rk == 14 else (f_rk,)):
        cnt = 1
        for rng in (range(r0 + 1, 14 if r0 == 1 else 15), range(r0 - 1, 0, -1)):
            last = r0
            for r in rng:
                if rk_cnt.get(14 if r == 1 else r, 0) <= 0: continue
                if abs(r - last) > max_gap: break
                cnt += 1; last = r
        if cnt >= req_str: return True
    return False
def _sz_rem(j: JokerCard) -> int: ex = j.ability.get("extra") if isinstance(j.ability, dict) else None; return 10 if ex is None else (int(ex.get("hands", 10)) if isinstance(ex, dict) else int(ex))
def _crn_card_hashes(deck: Sequence[PlayingCard], is_chk: bool) -> List[int]:
    salt, seen, out = (0xD1B54A32D192ED03 ^ (0x9E3779B97F4A7C15 if is_chk else 0)), {}, []
    for c in deck:
        rk, st = (c.rank_id if (0 <= c.rank_id < 16) else 0), _S_ID.get(c.suit, 0); ak = (rk, st); d = seen.get(ak, 0); seen[ak] = d + 1; raw = (rk | (st << 6) | (d << 16)) ^ salt; out.append(((raw ^ (raw >> 30)) * 0xBF58476D1CE4E5B9) & _M64)
    return out
def _crn_order(hashes: Sequence[int], s_idx: int) -> List[int]:
    ss = ((s_idx + 1) * 0x9E3779B97F4A7C15) & _M64
    def _k(i: int) -> int: z = (hashes[i] ^ ss) & _M64; z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64; return (z ^ (z >> 31)) & _M64
    return sorted(range(len(hashes)), key=_k)
def _sm_u64(rng_b: List[int]) -> int:
    rng_b[0] = (rng_b[0] + 0x9E3779B97F4A7C15) & _M64; z = rng_b[0]; z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64; return (z ^ (z >> 31)) & _M64
def _sm_rr(rng_b: List[int], n: int) -> int: return 0 if n <= 1 else ((_sm_u64(rng_b) >> 16) % n)
def _sample_sim_score(sim_s: GameState, jokers: Sequence[JokerCard], res: Any, rng_b: List[int], has_sm: bool, pn: float) -> float:
    if res.debuffed_hand: return 0.0
    if (mn := float(res.min_score)) >= (ex := float(res.expected_score)) or (mx := float(res.max_score)) <= mn + 0.5: return ex
    rd = lambda: (_sm_u64(rng_b) >> 11) * (1.0 / 9007199254740992.0); effs = [e for j in jokers if not j.debuff and not j.hidden and (e := (_resolve_copier_target(j, jokers) if j.key in ("j_blueprint", "j_brainstorm") else j)) is not None]
    pareid, has_vamp, has_mis, has_spc = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in jokers), any(e.key == "j_vampire" for e in effs), any(e.key == "j_misprint" for e in effs), any(e.key == "j_space" for e in effs)
    bs_j = [e for e in effs if e.key == "j_bloodstone"]; bs_n, bs_ex = len(bs_j), (bs_j[-1].ability.get("extra") if bs_j and isinstance(bs_j[-1].ability, dict) and isinstance(bs_j[-1].ability.get("extra"), dict) else {}); bs_odds, bs_xm = float(bs_ex.get("odds", 2) or 2), float(bs_ex.get("Xmult", 1.5) or 1.5); _exi = lambda e, d: int((e.ability.get("extra", d) if isinstance(e.ability, dict) else d) or d)
    sock_e, chad_e, dusk_e, selz_e, hack_e, n_bs, n_lk = sum(_exi(e, 1) for e in effs if e.key == "j_sock_and_buskin"), sum(_exi(e, 2) for e in effs if e.key == "j_hanging_chad"), (sum(_exi(e, 1) for e in effs if e.key == "j_dusk") if sim_s.hands_left <= 1 else 0), sum(1 for e in effs if e.key in ("j_selzer", "j_seltzer") and _sz_rem(e) > 0), sum(_exi(e, 1) for e in effs if e.key == "j_hack"), 0, 0
    for sc_i, c in enumerate(res.scoring_cards):
        if c.debuff: continue
        reps = 1 + (c.seal == "Red") + (sock_e if sock_e and c.is_face(pareidolia=pareid) else 0) + (chad_e if chad_e and sc_i == 0 else 0) + dusk_e + selz_e + (hack_e if hack_e and not c.is_stone and not c.hidden and 2 <= c.rank_id <= 5 else 0)
        if bs_n and c.is_suit("Hearts", smeared=has_sm): n_bs += reps * bs_n
        if not has_vamp and c.is_lucky: n_lk += reps
    if n_bs and not n_lk and not has_mis and not has_spc:
        p_bs = min(1.0, pn / max(1.0, bs_odds)); k_bs = sum(1 for _ in range(n_bs) if rd() < p_bs); den = (bs_xm ** n_bs) - 1.0; fr = ((bs_xm ** k_bs) - 1.0) / den if den > 1e-9 else 0.0
        return (math.sqrt(max(0.0, mn)) + (math.sqrt(max(0.0, mx)) - math.sqrt(max(0.0, mn))) * fr) ** 2 if sim_s.deck == "b_plasma" else mn + (mx - mn) * fr
    if n_lk and not n_bs and not has_mis and not has_spc: return mn + (mx - mn) * (sum(1 for _ in range(n_lk) if rd() < min(1.0, pn / 5.0)) / n_lk)
    if n_bs and n_lk: p_bs, p_lk = min(1.0, pn / max(1.0, bs_odds)), min(1.0, pn / 5.0); k_bs, k_lk, den = sum(1 for _ in range(n_bs) if rd() < p_bs), sum(1 for _ in range(n_lk) if rd() < p_lk), (bs_xm ** n_bs) - 1.0; return mn + (mx - mn) * (0.75 * (((bs_xm ** k_bs) - 1.0) / den if den > 1e-9 else 0.0) + 0.25 * (k_lk / n_lk))
    if has_mis and not n_bs and not n_lk and not has_spc: return mn + rd() * (mx - mn)
    return mx if rd() < max(0.0, min(1.0, (ex - mn) / (mx - mn))) else mn
def _order_play_cards(p: List[PlayingCard], has_photo: bool, has_chad: bool, has_trib: bool, pareid: bool, is_mark: bool) -> List[PlayingCard]:
    if len(p) <= 1: return p
    mt = lambda c: 1 if (c.hidden or c.debuff) else (2 if (c.is_glass or c.edition == "polychrome") else (0 if (c.enhancement == "m_mult" or c.edition == "holo") else 1))
    if not has_chad: return sorted(p, key=mt)
    i0 = max(range(len(p)), key=lambda i: (((10000.0 if (has_photo or has_trib) else 60.0) + 10.0) if (is_mark and p[i].hidden) else (0.0 if p[i].hidden else (float(p[i].base_chips) + (0.0 if p[i].debuff else ((10000.0 if ((has_photo and p[i].is_face(pareidolia=pareid)) or (has_trib and not p[i].is_stone and p[i].rank_id in (12, 13))) else 0.0) + (1000.0 if (p[i].is_glass or p[i].edition == "polychrome") else 0.0) + (200.0 if p[i].seal == "Red" else 0.0) + (50.0 if (p[i].enhancement == "m_mult" or p[i].edition == "holo") else 0.0)))))))
    return [p[i0]] + sorted([p[i] for i in range(len(p)) if i != i0], key=mt)
def _is_next_slot_big(state: GameState) -> bool:
    if state.state_name == "SELECTING_HAND" and state.blind.key: return state.blind.key == "bl_big"
    bc = state.blind_choices if isinstance(state.blind_choices, dict) else {}
    boss_bc = bc.get("Boss") if isinstance(bc.get("Boss"), dict) else {}
    if boss_bc and str(boss_bc.get("state") or "") in ("Defeated", "Skipped"): return False
    for target_states in (("Select", "Current", ""), ("Upcoming",)):
        for slot in ("Small", "Big", "Boss"):
            if isinstance(entry := bc.get(slot), dict) and entry and str(entry.get("state") or "") in target_states: return slot == "Big"
    return state.blind_on_deck == "Big"
def _py_simulate_blind_trajectories(state: GameState, jokers: Sequence[JokerCard], primary_hand: str, target_chips: float, n_samples: int, boss_blind: Optional[BlindInfo] = None, money_override: Optional[int] = None, hands_override: Optional[int] = None, discards_override: Optional[int] = None, hand_size_bonus: int = 0) -> Tuple[List[List[float]], int]:
    """Clean pure-Python fallback simulator using `scorer.score_hand`."""
    n_samples, live_in = max(1, int(n_samples)), [j for j in jokers if not j.hidden and not j.debuff]
    active_boss = boss_blind if (boss_blind is not None and not boss_blind.disabled and not any(j.key == "j_chicot" for j in live_in)) else None
    sim, boss_k = _clone_sim_state(state, jokers, money_override, active_boss), (active_boss.key if active_boss is not None else "")
    diff_boss = bool(boss_blind is not None and state.blind.key and boss_blind.key and boss_blind.key != state.blind.key)
    use_live_hand = bool(state.state_name == "SELECTING_HAND" and state.hand and not diff_boss and not getattr(state, "_fast_sim_ignore_live_hand", False))
    state_deb_boss = bool((state.effective_blind_active() or state.blind.disabled) and state.blind.key in ("bl_head", "bl_goad", "bl_window", "bl_club", "bl_plant", "bl_pillar", "bl_final_leaf"))
    has_sm, has_par, deb_suit = any(j.key == "j_smeared" for j in live_in), any(j.key == "j_pareidolia" for j in live_in), {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}.get(boss_k, "")
    init_hand: List[PlayingCard] = []
    draw_pool: List[PlayingCard] = []
    if use_live_hand:
        py_fd = [copy.copy(c) for c in state.full_deck if not c.hidden]
        if py_fd: live_deck = py_fd
        else:
            fb_deck = [copy.copy(c) for c in state.hand if not c.hidden] + [copy.copy(c) for c in (state.remaining_deck or ()) if not c.hidden]
            live_deck = fb_deck if fb_deck else synth_standard_deck(state)
        init_hand = [copy.copy(c) for c in state.hand[:32]]
        draw_pool = [copy.copy(c) for c in (state.remaining_deck or ()) if not c.hidden][:256]
        for pool_c in (live_deck, init_hand, draw_pool):
            for c in pool_c:
                if boss_k:
                    if c.hidden:
                        if boss_k == "bl_final_leaf": c.debuff = True
                    elif boss_k == "bl_pillar":
                        c.debuff = bool(c.played_this_ante or c.debuff)
                    else:
                        c.debuff = bool(boss_k == "bl_final_leaf" or (deb_suit and c.is_suit(deb_suit, smeared=has_sm, ignore_debuff=True, flush_calc=False)) or (boss_k == "bl_plant" and c.is_face(pareidolia=has_par, ignore_debuff=True)))
                elif state_deb_boss:
                    c.debuff = False
    else:
        live_deck = [copy.copy(c) for c in state.full_deck if not c.hidden]; live_deck = live_deck if len(live_deck) >= 8 else synth_standard_deck(state)
        any_pa = (boss_k == "bl_pillar" and any(c.played_this_ante for c in live_deck))
        pillar_big, unp_i = (boss_k == "bl_pillar" and _is_next_slot_big(state)), 0
        for idx_c, c in enumerate(live_deck):
            c.debuff = False
            if boss_k == "bl_pillar":
                if any_pa:
                    if c.played_this_ante: c.debuff = True
                    elif pillar_big:
                        if unp_i % 5 == 0: c.debuff = True
                        unp_i += 1
                elif idx_c % 5 < (1 if pillar_big else 2): c.debuff = True
            else: c.debuff = bool(boss_k == "bl_final_leaf" or (deb_suit and c.is_suit(deb_suit, smeared=has_sm, ignore_debuff=True, flush_calc=False)) or (boss_k == "bl_plant" and c.is_face(pareidolia=has_par, ignore_debuff=True)))
    sim.full_deck = live_deck
    orig_oops, cand_oops = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_oops"), sum(1 for j in live_in if j.key == "j_oops")
    base_pn = float(state.probabilities_normal or 1.0) / (2.0 ** orig_oops if (state.raw or state.profile_name == "HEADLESS") else 1.0); sim.probabilities_normal = base_pn * (2.0 ** cand_oops) if (state.raw or state.profile_name == "HEADLESS") else base_pn
    burg, lk, non_act, o_live = sum(1 for j in live_in if j.key == "j_burglar"), {j.key for j in live_in}, (state.state_name in ("SHOP", "BLIND_SELECT", "ROUND_EVAL") or "PACK" in state.state_name or "BOOSTER" in state.state_name), [j for j in state.jokers if not j.debuff and not j.hidden]; burg += (sum(1 for j in live_in if j.key in ("j_blueprint", "j_brainstorm")) if (burg > 0 and hands_override is None) else 0); _jc = lambda js, k: sum(1 for j in js if j.key == k)
    hands_avail = max(1, int(hands_override)) if hands_override is not None else (max(1, int(state.hands_left or 1)) if use_live_hand else ((1 if boss_k == "bl_needle" else max(1, (int(state.base_hands) - (_jc(live_in, "j_troubadour") - _jc(o_live, "j_troubadour"))) if (non_act and int(state.base_hands or 0) > 0) else (4 + (1 if state.deck == "b_blue" else (-1 if state.deck == "b_black" else 0)) + state.has_voucher("v_grabber") + state.has_voucher("v_nacho_tong") - state.has_voucher("v_hieroglyph") - _jc(live_in, "j_troubadour")))) + 3 * burg))
    disc_avail = max(0, int(discards_override)) if discards_override is not None else (max(0, int(state.discards_left or 0)) if use_live_hand else (0 if (burg or boss_k == "bl_water") else max(0, (int(state.base_discards) + (_jc(live_in, "j_drunkard") - _jc(o_live, "j_drunkard")) + 3 * (_jc(live_in, "j_merry_andy") - _jc(o_live, "j_merry_andy"))) if (non_act and (int(state.base_discards or 0) > 0 or int(state.base_hands or 0) > 0 or (state.raw is not None and "base_discards" in state.raw))) else ((2 if int(state.stake) >= 5 else 3) + (state.deck == "b_red") + state.has_voucher("v_wasteful") + state.has_voucher("v_recyclomancy") - state.has_voucher("v_petroglyph") + _jc(live_in, "j_drunkard") + 3 * _jc(live_in, "j_merry_andy")))))
    _hsm = lambda js: sum((-2 if j.key == "j_stuntman" else (1 if j.key == "j_juggler" else (2 if j.key == "j_troubadour" else (-1 if j.key == "j_merry_andy" else (int(j.ability["extra"]["h_size"]) if (isinstance(j.ability.get("extra"), dict) and j.ability["extra"].get("h_size") is not None) else (int(j.ability["h_size"]) if j.ability.get("h_size") is not None else 5)) if j.key == "j_turtle_bean" else 0)))) for j in js if not j.debuff and not j.hidden)
    sim.hands_left = int(hands_override) if hands_override is not None else (max(1, int(state.hands_left or 1)) if use_live_hand else (max(1, int(state.base_hands or 4)) if (state.state_name != "SELECTING_HAND" and int(sim.hands_left or 0) <= 0) else sim.hands_left)); sim.hand_size = int(state.hand_size or 8) + int(hand_size_bonus); man_on = state.state_name == "SELECTING_HAND" and state.effective_blind_active() and (state.blind.key == "bl_manacle" or state.blind.name == "The Manacle"); hs_cap = min(24, 12 + (int(hand_size_bonus) if hand_size_bonus > 0 else 0)); h_size = max(1, min(hs_cap, int(state.hand_size or 8) - _hsm(state.jokers) + _hsm(live_in) + int(hand_size_bonus))); h_size = (h_size - 1) if (boss_k == "bl_manacle" and (not man_on) and h_size > 1) else ((h_size + 1) if (man_on and boss_k != "bl_manacle" and h_size < hs_cap) else h_size); ordered_j = (sim.jokers if any(j.hidden for j in sim.jokers) else fast_scoring_joker_order(sim))
    has_half, has_sq, has_photo, has_stunt, has_baron, has_order, has_stm, has_trousers, has_rf, has_sock, has_trib, has_dna, has_rtb, has_anc, has_blood, has_arrow, has_onyx, has_cs, has_matador = ("j_half" in lk, "j_square" in lk, "j_photograph" in lk, "j_stuntman" in lk, "j_baron" in lk, "j_order" in lk, "j_shoot_the_moon" in lk, "j_trousers" in lk, "j_raised_fist" in lk, "j_sock_and_buskin" in lk, "j_triboulet" in lk, "j_dna" in lk, "j_ride_the_bus" in lk, "j_ancient" in lk, "j_bloodstone" in lk, "j_arrowhead" in lk, "j_onyx_agate" in lk, "j_card_sharp" in lk, "j_matador" in lk)
    mid_round, _fdead = (use_live_hand or (state.state_name == "SELECTING_HAND" and hands_override is not None)), (lambda jj: bool(jj.debuff and ((jj.key == "j_ice_cream" and isinstance(jj.ability, dict) and isinstance(jj.ability.get("extra"), dict) and float(jj.ability["extra"].get("chips", 0) or 0) <= 0) or (jj.key in ("j_selzer", "j_seltzer") and _sz_rem(jj) <= 0))))
    perm_d = [bool(j.debuff and ((j.perishable and (j.perish_tally if j.perish_tally is not None else 5) <= 0) or _fdead(j))) if (boss_k == "bl_final_heart" and mid_round) else bool(j.debuff) for j in ordered_j]
    has_dyn_cp, deck_has_sp, mail_rk, cast_s = (not any(j.hidden for j in ordered_j) and any(j.key in ("j_blueprint", "j_brainstorm") and not perm_d[i] for i, j in enumerate(ordered_j)) and (boss_k == "bl_final_heart" or bool(lk & _DYN_CP_KEYS))), any((not c.debuff) and (c.is_steel or c.is_glass or c.seal == "Red" or c.edition in ("foil", "holo", "polychrome")) for c in live_deck), RANK_TO_ID.get(str(sim.targets.get("mail_rank") or ""), 0), str(sim.targets.get("castle_suit") or "")
    n_deck_kings, sq_chips, straight_build = sum(1 for c in live_deck if not c.debuff and not c.is_stone and c.rank_id == 13), sum(float(j.ability["extra"].get("chips", 0.0) or 0.0) for j in live_in if j.key == "j_square" and isinstance(j.ability, dict) and isinstance(j.ability.get("extra"), dict)), (primary_hand == "Straight")
    dk = lambda c: -1 if (c.hidden or c.debuff or c.is_stone) else (c.rank_id + (20 if (c.enhancement != "none" or c.edition or c.seal) else 0) - (25 if (c.is_steel or c.seal == "Blue") else (12 if c.is_gold else 0)) - (22 if (has_baron and c.rank_id == 13) else 0) - (16 if (has_stm and c.rank_id == 12) else 0))
    is_prot = lambda c: (not c.hidden) and (c.seal == "Blue" or ((not c.debuff) and (c.is_steel or c.is_gold or c.is_glass or ((not c.is_stone) and ((has_baron and c.rank_id == 13) or (has_stm and c.rank_id == 12))))))
    rep_set = {"High Card", "Pair"} | ({"Flush"} if (state.deck == "b_checkered" or has_sm or primary_hand == "Flush") else set()) | ({"Two Pair"} if primary_hand == "Two Pair" else set()) | ({"Straight"} if (primary_hand == "Straight" or "j_shortcut" in lk or "j_four_fingers" in lk) else set())
    ancient_rot, rot_suits, trajectories, card_hashes, wheel_p = (sim.targets.get("ancient_suit") == "__ROTATING__"), ("Spades", "Hearts", "Clubs", "Diamonds"), [], _crn_card_hashes(draw_pool if use_live_hand else live_deck, state.deck == "b_checkered"), (min(1.0, (base_pn * (2.0 ** cand_oops)) / 7.0) if boss_k == "bl_wheel" else 0.0)
    ac_grps = [[i for i, j in enumerate(ordered_j) if (j.edition or "", int(j.sell_cost), bool(j.eternal), bool(j.perishable), bool(j.rental)) == k] for k in dict.fromkeys((j.edition or "", int(j.sell_cost), bool(j.eternal), bool(j.perishable), bool(j.rental)) for j in ordered_j)] if (boss_k == "bl_final_acorn" and len(ordered_j) >= 2 and not any(j.hidden for j in ordered_j)) else []
    for s_idx in range(n_samples):
        sim_s = _clone_sim_state(sim, ordered_j, None, active_boss)
        if not mid_round: sim_s.hands_played = 0; [setattr(h, "played_this_round", 0) for h in sim_s.hands.values()]
        if ancient_rot: sim_s.targets["ancient_suit"] = rot_suits[s_idx % 4]
        anc_s_cur, ac_perm = (str(sim_s.targets.get("ancient_suit") or "") if has_anc else ""), list(range(len(ordered_j)))
        disc_left, disc_used, scores_h, cur_chips, rng_b, score_rng, prev_hv = disc_avail, (int(state.discards_used) if mid_round else 0), [], (float(state.chips or 0.0) if mid_round else 0.0), [(202604 + s_idx * 1000003) & _M64], [((202604 + s_idx * 1000003) ^ 0x517CC1B727220A95) & _M64], -1
        _hid = lambda c, md: setattr(c, "hidden", True) if ((md == 0 and boss_k == "bl_house") or (md == 2 and boss_k == "bl_fish") or (boss_k == "bl_mark" and c.is_face(pareidolia=has_par, ignore_debuff=True)) or (boss_k == "bl_wheel" and ((_sm_u64(rng_b) >> 11) * (1.0 / 9007199254740992.0)) < wheel_p)) else None
        if use_live_hand:
            pile = [copy.copy(draw_pool[i]) for i in _crn_order(card_hashes, s_idx)] if draw_pool else []
            hand = [copy.copy(c) for c in init_hand]
            extra_take = min(len(pile), max(0, h_size - len(hand)), max(0, 32 - len(hand)))
            for dc in pile[:extra_take]: _hid(dc, 1); hand.append(dc)
            draw_i = extra_take
            forced_i = next((i for i, c in enumerate(hand) if c.forced_selection), -1) if (boss_k == "bl_final_bell" and hand) else -1
            if boss_k == "bl_final_bell" and hand and forced_i < 0: forced_i = _sm_rr(rng_b, len(hand))
        else:
            pile = [copy.copy(live_deck[i]) for i in _crn_order(card_hashes, s_idx)]
            hand, draw_i = pile[:h_size], min(h_size, len(pile))
            for hc in hand: _hid(hc, 0)
            forced_i = _sm_rr(rng_b, len(hand)) if (boss_k == "bl_final_bell" and hand) else -1
        for sl in ac_grps:
            v_a = list(sl)
            for k_a in range(len(v_a) - 1, 0, -1): r_a = _sm_rr(rng_b, k_a + 1); v_a[k_a], v_a[r_a] = v_a[r_a], v_a[k_a]
            for p_a, q_a in zip(sl, v_a): ac_perm[p_a] = q_a
        for h_i in range(hands_avail):
            eff_hl = max(1, hands_avail - h_i); sim_s.hands_left, eval_j = eff_hl, [copy.copy(jj) for jj in sim_s.jokers]
            if boss_k == "bl_final_heart" and eval_j:
                if mid_round and h_i == 0 and (cur_hv := next((idx for idx, jj in enumerate(eval_j) if jj.debuff and not perm_d[idx] and not jj.hidden), -1)) >= 0: prev_hv = cur_hv
                else:
                    if h_i >= 1: [setattr(jj, "debuff", bool(perm_d[idx] or _fdead(sim_s.jokers[idx]))) for idx, jj in enumerate(eval_j)]
                    if (hp_pool := [idx for idx, jj in enumerate(eval_j) if not jj.debuff and not jj.hidden and idx != prev_hv] or [idx for idx, jj in enumerate(eval_j) if not jj.debuff and not jj.hidden]): prev_hv = hp_pool[_sm_rr(rng_b, len(hp_pool))]; eval_j[prev_hv].debuff = True
            elk = {jj.key for jj in eval_j if not jj.debuff and not jj.hidden} if boss_k == "bl_final_heart" else lk
            h_burnt, h_mail, h_trading, h_ff, h_sm, h_sc, h_sp, h_bb, h_green, h_ramen, h_banner, h_htr, h_yorick, h_castle = ("j_burnt" in elk, "j_mail" in elk, "j_trading" in elk, "j_four_fingers" in elk, "j_smeared" in elk, "j_shortcut" in elk, "j_splash" in elk, "j_blackboard" in elk, "j_green_joker" in elk, "j_ramen" in elk, "j_banner" in elk, "j_hit_the_road" in elk, "j_yorick" in elk, "j_castle" in elk)
            h_mystic, h_family, h_trio, h_zany, h_wily = ("j_mystic_summit" in elk, "j_family" in elk, "j_trio" in elk, "j_zany" in elk, "j_wily" in elk)
            p_par, p_rtb, p_ob, p_sq, p_half, p_photo, p_chad, p_trib, p_baron, p_stm, p_rf = ("j_pareidolia" in elk, "j_ride_the_bus" in elk, "j_obelisk" in elk, "j_square" in elk, "j_half" in elk, "j_photograph" in elk, "j_hanging_chad" in elk, "j_triboulet" in elk, "j_baron" in elk, "j_shoot_the_moon" in elk, "j_raised_fist" in elk)
            p_sch, p_wlk, p_fib, p_odd, p_evn, p_wee, p_bld, p_anc, p_onx, p_arr, p_lus, p_grd, p_wrt, p_glu, p_sd, p_fp = ("j_scholar" in elk, "j_walkie_talkie" in elk, "j_fibonacci" in elk, "j_odd_todd" in elk, "j_even_steven" in elk, "j_wee" in elk, "j_bloodstone" in elk, "j_ancient" in elk, "j_onyx_agate" in elk, "j_arrowhead" in elk, "j_lusty_joker" in elk, "j_greedy_joker" in elk, "j_wrathful_joker" in elk, "j_gluttenous_joker" in elk, "j_seeing_double" in elk, "j_flower_pot" in elk)
            h_oops = sum(1 for jj in eval_j if not jj.debuff and not jj.hidden and jj.key == "j_oops"); sim_s.probabilities_normal = base_pn * (2.0 ** h_oops) if (state.raw or state.profile_name == "HEADLESS") else base_pn
            h_pair_syn, req_fl, max_gap, eye_lk = (h_banner or has_photo or has_trib or has_sock or h_htr or has_trousers or h_mail or h_castle or has_rf or has_stm or h_yorick or (has_baron and n_deck_kings >= 7)), (4 if h_ff else 5), (2 if h_sc else 1), (lambda hn: boss_k == "bl_eye" and bool(sim_s.hands.get(hn) and sim_s.hands[hn].played_this_round > 0))
            fl_lk, st_lk, hc_lk, pr_lk, tp_lk, tk_lk, fh_lk, fk_lk, m_oh = eye_lk("Flush"), eye_lk("Straight"), eye_lk("High Card"), eye_lk("Pair"), eye_lk("Two Pair"), eye_lk("Three of a Kind"), eye_lk("Full House"), eye_lk("Four of a Kind"), (sim_s.blind.only_hand if boss_k == "bl_mouth" else None)
            def _trig_disc(ds: Sequence[PlayingCard]) -> None:
                if h_mail and mail_rk: sim_s.money += 5 * sum(1 for c in ds if not c.hidden and not c.debuff and not c.is_stone and c.rank_id == mail_rk)
                for jj in eval_j:
                    if jj.debuff or jj.hidden: continue
                    ab = jj.ability
                    if jj.key == "j_green_joker": ab["mult"] = max(0.0, float(ab.get("mult", 0.0) or 0.0) - 1.0)
                    elif jj.key == "j_ramen": ab["x_mult"] = ab["Xmult"] = max(1.0, float(ab["x_mult"] if ab.get("x_mult") is not None else ab.get("Xmult", 2.0)) - 0.01 * len(ds))
                    elif jj.key == "j_hit_the_road": ab["x_mult"] = float(ab.get("x_mult", 1.0) or 1.0) + float(ab.get("extra", 0.5) if isinstance(ab.get("extra"), (int, float)) else 0.5) * sum(1 for c in ds if not c.hidden and not c.debuff and not c.is_stone and c.rank_id == 11)
                    elif jj.key == "j_castle" and cast_s and isinstance(ab.get("extra"), dict): ab["extra"]["chips"] = float(ab["extra"].get("chips", 0.0) or 0.0) + float(ab["extra"].get("chip_mod", 3.0) or 3.0) * sum(1 for c in ds if not c.hidden and c.is_suit(cast_s, smeared=h_sm, ignore_debuff=False))
                    elif jj.key == "j_yorick":
                        yd = int(ab.get("yorick_discards", 23) if ab.get("yorick_discards") is not None else 23) - len(ds)
                        if yd <= 0: ab["x_mult"] = float(ab.get("x_mult", 1.0) or 1.0) + float((ab.get("extra") or {}).get("xmult", 1.0) if isinstance(ab.get("extra"), dict) else 1.0); yd += 23
                        ab["yorick_discards"] = yd
            def _eval_play_py(cur_hand: List[PlayingCard], cur_forced_i: int, cur_need_now: float) -> Tuple[List[PlayingCard], List[JokerCard], Any, List[PlayingCard], Any, List[PlayingCard], Dict[int, List[PlayingCard]], Dict[int, int]]:
                mh = [PlayingCard(index=c.index, sort_id=c.sort_id, rank="", rank_id=0, suit="", base_chips=0, debuff=c.debuff, hidden=True) if c.hidden else c for c in cur_hand]
                mh_c = mh[:32]; m2i_l = {id(c): i for i, c in enumerate(mh_c)}
                if boss_k == "bl_final_acorn" and h_i == 0: pj = [eval_j[i] for i in ac_perm]
                elif has_dyn_cp: orig_sj, orig_hs = sim_s.jokers, sim_s.hand_size; sim_s.jokers, sim_s.hand_size, sim_s.hand = eval_j, h_size, (mh_c if (any(not c.hidden for c in mh_c) or boss_k == "bl_mark") else []); pj = fast_scoring_joker_order(sim_s); sim_s.jokers, sim_s.hand_size = orig_sj, orig_hs
                else: pj = eval_j
                def _prk(c: PlayingCard) -> float:
                    if c.debuff: return -100.0 + 0.01 * float(c.rank_id)
                    if c.hidden: return -50.0
                    s = float(c.base_chips) + 0.25 * float(c.bonus_chips) + (30.0 if c.is_glass else (-20.0 if c.is_steel else (-10.0 if c.is_gold else (6.0 if c.enhancement in ("m_bonus", "m_mult") else 0.0)))) + (24.0 if c.edition == "polychrome" else (12.0 if c.edition == "holo" else (8.0 if c.edition == "foil" else 0.0))) + (8.0 if c.seal == "Red" else (-14.0 if c.seal == "Blue" else 0.0))
                    if not c.is_stone:
                        rk = c.rank_id
                        if p_baron and rk == 13: s -= 28.0
                        if p_stm and rk == 12: s -= 18.0
                        if p_sch and rk == 14: s += 24.0
                        if p_wlk and rk in (10, 4): s += 18.0
                        if p_fib and rk in (14, 2, 3, 5, 8): s += 20.0
                        if p_odd and rk in (14, 3, 5, 7, 9): s += 14.0
                        if p_evn and rk in (2, 4, 6, 8, 10): s += 12.0
                        if p_wee and rk == 2: s += 16.0
                    if p_bld and c.is_suit("Hearts", smeared=h_sm, ignore_debuff=False): s += 22.0
                    if p_anc and anc_s_cur and c.is_suit(anc_s_cur, smeared=h_sm, ignore_debuff=False): s += 22.0
                    if p_onx and c.is_suit("Clubs", smeared=h_sm, ignore_debuff=False): s += 18.0
                    if p_arr and c.is_suit("Spades", smeared=h_sm, ignore_debuff=False): s += 16.0
                    if p_lus and c.is_suit("Hearts", smeared=h_sm, ignore_debuff=False): s += 9.0
                    if p_grd and c.is_suit("Diamonds", smeared=h_sm, ignore_debuff=False): s += 9.0
                    if p_wrt and c.is_suit("Spades", smeared=h_sm, ignore_debuff=False): s += 9.0
                    if p_glu and c.is_suit("Clubs", smeared=h_sm, ignore_debuff=False): s += 9.0
                    if p_rtb and c.is_face(pareidolia=p_par, ignore_debuff=False): s -= 50.0
                    return s
                by_r, grps_l, fc_m = sorted(mh_c, key=_prk, reverse=True), {}, (mh_c[cur_forced_i] if 0 <= cur_forced_i < len(mh_c) else None)
                for c in by_r:
                    if not c.hidden and not c.is_stone and 2 <= c.rank_id <= 14: grps_l.setdefault(c.rank_id, []).append(c)
                pg, rmap_s = sorted((g for g in grps_l.values() if len(g) >= 2), key=lambda g: (len(g), _prk(g[0]), g[0].rank_id), reverse=True), {rk: g[0] for rk, g in grps_l.items()}
                if fc_m is not None and not fc_m.hidden and not fc_m.is_stone and 2 <= fc_m.rank_id <= 14: rmap_s[fc_m.rank_id] = fc_m
                st_c, st_cf = _find_straight(rmap_s, req_fl, max_gap), (_find_straight(rmap_s, req_fl, max_gap, must_v=fc_m) if (fc_m is not None and not fc_m.hidden and not fc_m.is_stone and 2 <= fc_m.rank_id <= 14) else [])
                fl_c = [(([fc_m] + [c for c in sc if c is not fc_m])[:5] if (fc_m is not None and not fc_m.hidden and fc_m.is_suit(s, smeared=h_sm, ignore_debuff=True)) else sc[:5]) for s in rot_suits if len(sc := [c for c in by_r if not c.hidden and c.is_suit(s, smeared=h_sm, ignore_debuff=True)]) >= req_fl]
                cands = fl_c + [g[:k] for g in pg[:2] for k in (2, 3, 4, 5) if len(g) >= k] + ([g[:2] for g in pg if not g[0].debuff and ((g[0].rank_id in (12, 13)) if (p_trib and not p_photo) else g[0].is_face(pareidolia=p_par))][:1] if (p_photo or p_trib) else []) + ([g[:2] for g in pg if not g[0].is_face(pareidolia=p_par, ignore_debuff=False)][:1] if p_rtb else [])
                if p_sd and pg:
                    sd_ok = False
                    for g in pg:
                        c_cl = next((c for c in g if not c.debuff and c.is_suit("Clubs", smeared=h_sm, ignore_debuff=False)), None)
                        c_ot = next((c for c in g if c is not c_cl and not c.debuff and (c.is_suit("Hearts", smeared=h_sm, ignore_debuff=False) or c.is_suit("Diamonds", smeared=h_sm, ignore_debuff=False) or c.is_suit("Spades", smeared=h_sm, ignore_debuff=False))), None) if c_cl is not None else None
                        if c_cl is not None and c_ot is not None: cands.append([c_cl, c_ot]); sd_ok = True; break
                    if (not sd_ok) and len(pg) >= 2:
                        g1, c_cl = next(((g, c) for g in pg for c in g if not c.debuff and c.is_suit("Clubs", smeared=h_sm, ignore_debuff=False)), (None, None))
                        if g1 is not None:
                            g2, c_ot = next(((g, c) for g in pg if g is not g1 for c in g if not c.debuff and (c.is_suit("Hearts", smeared=h_sm, ignore_debuff=False) or c.is_suit("Diamonds", smeared=h_sm, ignore_debuff=False) or c.is_suit("Spades", smeared=h_sm, ignore_debuff=False))), (None, None))
                            if g2 is not None: cands.append([c_cl, g1[1] if g1[0] is c_cl else g1[0], c_ot, g2[1] if g2[0] is c_ot else g2[0]])
                if p_fp and len(pg) >= 2:
                    fp_hit = None
                    fp_lim = min(4, len(pg))
                    for a_i in range(fp_lim):
                        if fp_hit is not None: break
                        for b_i in range(a_i + 1, fp_lim):
                            if fp_hit is not None: break
                            ga, gb = pg[a_i], pg[b_i]
                            for i1 in range(len(ga)):
                                if fp_hit is not None: break
                                for i2 in range(i1 + 1, len(ga)):
                                    if fp_hit is not None: break
                                    for j1 in range(len(gb)):
                                        if fp_hit is not None: break
                                        for j2 in range(j1 + 1, len(gb)):
                                            quad = [ga[i1], ga[i2], gb[j1], gb[j2]]; fm, fw = 0, 0
                                            for qc in quad:
                                                if qc.debuff: continue
                                                if qc.is_wild: fw += 1
                                                elif qc.is_suit("Hearts", smeared=h_sm, ignore_debuff=True) and not (fm & 1): fm |= 1
                                                elif qc.is_suit("Diamonds", smeared=h_sm, ignore_debuff=True) and not (fm & 2): fm |= 2
                                                elif qc.is_suit("Spades", smeared=h_sm, ignore_debuff=True) and not (fm & 4): fm |= 4
                                                elif qc.is_suit("Clubs", smeared=h_sm, ignore_debuff=True) and not (fm & 8): fm |= 8
                                            if (fm & 1) + ((fm >> 1) & 1) + ((fm >> 2) & 1) + ((fm >> 3) & 1) + fw >= 4: fp_hit = quad; break
                    if fp_hit is not None: cands.append(fp_hit)
                cands += ([pg[0][:2] + pg[1][:2]] if len(pg) >= 2 else []) + ([pg[0][:3] + pg[1][:2]] if len(pg) >= 2 and len(pg[0]) >= 3 else []) + ([pg[0][:2] + [c for c in reversed(by_r) if c is not pg[0][0] and c is not pg[0][1]][:2]] if (p_sq and pg and len(mh_c) >= 4) else []) + ([st_c] if st_c else []) + ([st_cf] if st_cf else [])
                if p_fp:
                    if st_c:
                        fp_sm, fp_st = 0, []
                        for sc in st_c:
                            pk = sc
                            for gc in grps_l.get(sc.rank_id, ()):
                                if gc.debuff: continue
                                if gc.is_wild: pk = gc; break
                                elif gc.is_suit("Hearts", smeared=h_sm, ignore_debuff=True) and not (fp_sm & 1): pk = gc; fp_sm |= 1; break
                                elif gc.is_suit("Diamonds", smeared=h_sm, ignore_debuff=True) and not (fp_sm & 2): pk = gc; fp_sm |= 2; break
                                elif gc.is_suit("Spades", smeared=h_sm, ignore_debuff=True) and not (fp_sm & 4): pk = gc; fp_sm |= 4; break
                                elif gc.is_suit("Clubs", smeared=h_sm, ignore_debuff=True) and not (fp_sm & 8): pk = gc; fp_sm |= 8; break
                            fp_st.append(pk)
                        cands.append(fp_st)
                    if len(mh_c) >= 4:
                        fp_4 = []
                        for s in rot_suits:
                            for c in by_r:
                                if (not c.hidden) and (not c.debuff) and all(c is not x for x in fp_4) and c.is_suit(s, smeared=h_sm, ignore_debuff=False): fp_4.append(c); break
                        if len(fp_4) == 4:
                            if h_sp and len(mh_c) >= 5:
                                if (ex5 := next((c for c in by_r if all(c is not x for x in fp_4)), None)) is not None: fp_4.append(ex5)
                            cands.append(fp_4)
                cands += [by_r[:1]] + ([[c] for c in by_r if not c.is_face(pareidolia=p_par, ignore_debuff=False)][:1] if p_rtb else []) + ([by_r[:5]] if h_sp and len(by_r) >= 2 else []) + ([by_r[:-5:-1]] if p_sq and len(mh_c) >= 4 else []) + ([[c] for c in mh_c if c.hidden][:1] if boss_k == "bl_mark" else [])
                if h_bb and (reds := [c for c in by_r if not c.hidden and not (c.is_suit("Clubs", smeared=h_sm, ignore_debuff=True) or c.is_suit("Spades", smeared=h_sm, ignore_debuff=True))]): cands += ([u] if (1 <= len(reds) <= 4 and pg and len(u := list(pg[0][:2]) + [c for c in reds if id(c) not in {id(x) for x in pg[0][:2]}]) <= 5) else []) + ([u] if (1 <= len(reds) <= 4 and by_r and len(u := [by_r[0]] + [c for c in reds if c is not by_r[0]]) <= 5) else []) + ([reds] if len(reds) == 5 else [])
                if p_rf and len(mh_c) > 1: rf_l, rf_lim = sorted([c for c in mh_c if not c.hidden and not c.is_stone and not c.is_steel and c.seal != "Blue"], key=lambda c: (c.rank_id, 0 if c.debuff else 1, _prk(c))), min(3 if p_half else 5, len(mh_c) - 1); cands += ([list(pg[0][:2]) + [c for c in rf_l if id(c) not in {id(x) for x in pg[0][:2]}][:rf_lim - 2]] if (pg and rf_lim > 2) else []) + ([[by_r[0]] + [c for c in rf_l if c is not by_r[0]][:rf_lim - 1]] if (by_r and rf_lim > 1) else []) + ([rf_l[:rf_lim]] if len(rf_l) >= 2 and rf_lim >= 2 else [])
                hid_cs, allow_hp = [c for c in mh_c if c.hidden], (boss_k not in ("bl_tooth", "bl_serpent"))
                if len(hid_cs) >= 2 and allow_hp:
                    hid_lim_py = 3 if p_half else (4 if p_sq else 5)
                    cands.append(hid_cs[:hid_lim_py])
                    if boss_k == "bl_mark" and (not p_par) and len(hid_cs) >= 4:
                        if hid_lim_py != 4: cands.append(hid_cs[:4])
                        if len(hid_cs) >= 5 and hid_lim_py != 5: cands.append(hid_cs[:5])
                stone_cs = [c for c in by_r if (not c.hidden) and (not c.debuff) and c.is_stone]
                if stone_cs:
                    base_cn = len(cands)
                    for k_st in range(1, min(5, len(stone_cs)) + 1): cands.append(stone_cs[:k_st])
                    for ci_s in range(base_cn):
                        bp_s = cands[ci_s]
                        if 0 < len(bp_s) < 5:
                            bp_ids_s = {id(x) for x in bp_s}; av_s = [sc_c for sc_c in stone_cs if id(sc_c) not in bp_ids_s]
                            if av_s:
                                for k_st in range(1, min(len(av_s), 5 - len(bp_s)) + 1): cands.append(list(bp_s) + av_s[:k_st])
                pbs, pms = max(((s, sum(1 for c in mh_c if not c.hidden and c.is_suit(s, smeared=h_sm, ignore_debuff=True))) for s in rot_suits), key=lambda kv: kv[1])
                pfk = lambda c: (-100.0 if c.debuff else (-50.0 if c.hidden else (float(c.base_chips) + 0.25 * float(c.bonus_chips) + (100.0 if c.is_steel else (60.0 if c.is_gold else (50.0 if c.is_glass else 0.0))) + (90.0 if c.seal == "Blue" else (25.0 if c.seal == "Red" else (20.0 if c.seal == "Gold" else 0.0))) + (40.0 if c.edition == "polychrome" else (20.0 if c.edition == "holo" else (12.0 if c.edition == "foil" else 0.0))) + (80.0 if (p_baron and not c.is_stone and c.rank_id == 13) else 0.0) + (65.0 if (p_stm and not c.is_stone and c.rank_id == 12) else 0.0)))) + (40.0 if (not c.hidden and not c.is_stone and len(grps_l.get(c.rank_id, ())) >= 2) else 0.0) + (25.0 if pms >= 3 and not c.hidden and c.is_suit(pbs, smeared=h_sm, ignore_debuff=True) else 0.0)
                high_var, sc_l, seen_p = any(not jj.hidden and not jj.debuff and jj.key in ("j_bloodstone", "j_misprint") for jj in pj), [], set()
                for raw_p in cands:
                    p = list(raw_p); p = ((p + [fc_m]) if len(p) < 5 else (p[:-1] + [fc_m])) if (fc_m is not None and all(x is not fc_m for x in p)) else p
                    if boss_k == "bl_psychic" and len(mh_c) >= 5 and len(p) < 5: p = p + sorted([x for x in mh_c if all(x is not y for y in p)], key=pfk)[:5 - len(p)]
                    if not p or (tk := tuple(sorted(m2i_l[id(x)] for x in p))) in seen_p: continue
                    seen_p.add(tk); play = _order_play_cards(p, p_photo, p_chad, p_trib, p_par, boss_k == "bl_mark"); p_ids = {id(x) for x in play}; score_play = play
                    if boss_k == "bl_mark" and (not p_par) and len(play) >= 4 and (n_hc_m := sum(1 for x in play if x.hidden)) >= 4:
                        prks = ((13, "King"), (13, "King"), (12, "Queen"), (11, "Jack")) if n_hc_m == 4 else ((13, "King"), (13, "King"), (12, "Queen"), (12, "Queen"), (11, "Jack"))
                        hi_m, score_play = 0, []
                        for x in play:
                            if x.hidden: rk_id_m, rk_nm_m = prks[hi_m]; hi_m += 1; score_play.append(PlayingCard(index=x.index, sort_id=x.sort_id, rank=rk_nm_m, rank_id=rk_id_m, suit="", base_chips=10, bonus_chips=0, enhancement="none", edition=None, seal=None, debuff=x.debuff, hidden=False))
                            else: score_play.append(x)
                    res = score_hand(sim_s, score_play, [x for x in mh_c if id(x) not in p_ids], pj)
                    sc_l.append((res, play, 0.0 if res.debuffed_hand else ((0.60 * res.expected_score + 0.40 * res.min_score) if high_var else ((0.70 * res.expected_score + 0.30 * res.min_score) if res.min_score < res.expected_score else float(res.expected_score)))))
                for flg, attr, thr in ((p_rtb, "resets_ride_the_bus", 14.0), (p_ob, "resets_obelisk", 1.4)):
                    if flg and (nr := [x for x in sc_l if not x[0].debuffed_hand and not getattr(x[0], attr)]):
                        val_j = sum(float(jj.ability.get("mult", 0.0) or 0.0) for jj in pj if not jj.hidden and not jj.debuff and jj.key == "j_ride_the_bus") if attr == "resets_ride_the_bus" else max((float(jj.ability.get("x_mult", 1.0) or 1.0) for jj in pj if not jj.hidden and not jj.debuff and jj.key == "j_obelisk"), default=1.0)
                        ba, bn = max(((0 if r.debuffed_hand else 1, v) for r, _, v in sc_l)), max(((0 if r.debuffed_hand else 1, v) for r, _, v in nr))
                        if not (cur_need_now > 0.0 and bn[1] * float(eff_hl) < cur_need_now * 0.85):
                            if (val_j >= thr and eff_hl >= 2) or (bn[0] >= ba[0] and bn[1] >= ba[1] * 0.72):
                                sc_l = [x for x in sc_l if (not getattr(x[0], attr)) or ((not x[0].debuffed_hand) and cur_need_now > 0.0 and bn[1] < cur_need_now and x[2] >= cur_need_now)]
                htie = (len(hid_cs) == len(mh_c) and allow_hp); ck_b = lambda x: (0 if x[0].debuffed_hand else 1, x[2], len(x[1]) if htie else 0); br, bp, _ = max(sc_l, key=ck_b)
                rep_c = [x for x in sc_l if x[0].hand_name in rep_set]; rr, rp = (max(rep_c, key=ck_b)[:2] if rep_c else (br, bp))
                return mh_c, pj, br, bp, rr, rp, grps_l, m2i_l
            def _mode_flags(any_p: bool) -> Tuple[bool, bool, bool, bool, bool, bool, bool]:
                hp_s, hf_s, hh_s, hs_s = sim_s.hands.get("Pair"), sim_s.hands.get("Flush"), sim_s.hands.get("High Card"), sim_s.hands.get("Straight")
                fb = (not fl_lk) and (primary_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five") or state.deck == "b_checkered" or h_sm)
                if fb and (not h_sm) and state.deck != "b_checkered" and (hf_s.level if hf_s else 1) <= 1 and ("j_tribe" not in lk) and (not has_anc) and ((deb_suit == "Clubs" and has_onyx) or (deb_suit == "Hearts" and has_blood) or (deb_suit == "Spades" and has_arrow)) and not ((has_onyx and deb_suit != "Clubs") or (has_blood and deb_suit != "Hearts") or (has_arrow and deb_suit != "Spades")): fb = False
                eh, esq, ehc, est, ebb = (has_half and (h_size <= 8) and (not has_photo) and bool(hp_s and hf_s) and ((hp_s.chips + 20.0) * (hp_s.mult + 20.0) >= 1.25 * (hf_s.chips + 40.0) * hf_s.mult)), (has_sq and (sq_chips >= 48.0 or (hp_s.level if hp_s else 1) >= 3)), ((not hc_lk) and (primary_hand == "High Card") and ((hh_s.level if hh_s else 1) >= 3 or has_stunt or (has_baron and n_deck_kings >= 7))), ((not st_lk) and straight_build and ((hs_s.level if hs_s else 1) >= 2 or has_order or h_sc or h_ff)), (h_bb and not (deb_suit in ("Clubs", "Spades") and (not h_sm) and (hp_s.level if hp_s else 1) <= 1))
                wb = (not fb) and (not ebb) and (not eh) and (not esq) and (not est) and (not ehc) and (not h_pair_syn) and not (h_burnt and disc_used == 0) and not ((hp_s.level if hp_s else 1) >= 2 and (hf_s.level if hf_s else 1) <= 1) and (not any_p) and bool(hf_s and hp_s) and ((hf_s.chips + 35.0) * hf_s.mult > 2.0 * (hp_s.chips + 15.0) * hp_s.mult)
                if m_oh: wb, fb, est, ehc, ebb = False, (m_oh in ("Flush", "Straight Flush", "Flush House", "Flush Five")), (m_oh == "Straight"), (m_oh == "High Card"), (False if m_oh in ("Flush", "Straight Flush", "Flush House", "Flush Five", "Straight") else ebb)
                return fb, eh, esq, ehc, est, ebb, wb
            flush_build, eff_half, eff_sq, eff_hc, eff_str, eff_bb, wb_now = _mode_flags(False)
            base_fb_h, pre_eval = flush_build, None
            while disc_left > 0 and draw_i < len(pile) and len(hand) > 1:
                sim_s.discards_left, sim_s.remaining_deck = disc_left, pile[draw_i:]
                need_now = max(0.0, target_chips - cur_chips)
                pre_eval = _eval_play_py(hand, forced_i, need_now)
                cur_res, cur_play, cur_rep_res, cur_m2i = pre_eval[2], pre_eval[3], pre_eval[4], pre_eval[7]
                cur_sc = 0.0 if cur_res.debuffed_hand else float(cur_res.expected_score)
                if cur_chips < target_chips and (not cur_res.debuffed_hand) and cur_chips + cur_sc >= target_chips and not (h_burnt and disc_used == 0) and (not h_htr) and (not h_yorick) and (not h_castle) and (not h_mail): break
                pace_mult = (1.0 + 3.0 * float(eff_hl - 1)) if (has_cs and sim_s.hands_played == 0 and eff_hl >= 2 and boss_k != "bl_eye" and (not cur_rep_res.debuffed_hand) and float(cur_rep_res.expected_score) * 2.5 >= cur_sc) else float(eff_hl)
                if boss_k == "bl_arm" and eff_hl >= 2 and (not cur_res.debuffed_hand) and (arm_h := sim_s.hands.get(cur_res.hand_name)) is not None and arm_h.level > 1:
                    arm_lv, arm_ch, arm_mu, arm_lc, arm_lm = arm_h.level, float(arm_h.chips), float(arm_h.mult), float(arm_h.l_chips), float(arm_h.l_mult)
                    arm_den = max(1.0, max(0.0, arm_ch - arm_lc) * max(1.0, arm_mu - arm_lm))
                    arm_sum = 0.0
                    for arm_t in range(eff_hl):
                        arm_st = (arm_t + 1) if (arm_t + 1) < (arm_lv - 1) else (arm_lv - 1)
                        arm_sum += max(0.0, arm_ch - float(arm_st) * arm_lc) * max(1.0, arm_mu - float(arm_st) * arm_lm)
                    pace_mult = min(pace_mult, max(1.0, 0.35 * float(eff_hl) + 0.65 * (arm_sum / arm_den)))
                behind_pace = (cur_chips < target_chips) and ((eff_hl == 1 and cur_chips + cur_sc < target_chips) or (cur_chips + cur_sc * pace_mult < target_chips * 1.05))
                mystic_burn = h_mystic and (not h_banner) and (not h_green) and (not h_ramen)
                max_d, best_s = (1 if boss_k == "bl_serpent" else min(5, len(pile) - draw_i)), max(rot_suits, key=lambda s: sum(1 for hc in hand if not hc.hidden and hc.is_suit(s, smeared=h_sm, ignore_debuff=(not deb_suit))) * 10 - (100 if s == deb_suit else 0) + (25 if (anc_s_cur and s == anc_s_cur and s != deb_suit) else 0) + (12 if (has_blood and s == "Hearts" and s != deb_suit) else 0) + (10 if (has_onyx and s == "Clubs" and s != deb_suit) else 0) + (8 if (has_arrow and s == "Spades" and s != deb_suit) else 0))
                max_s, n_hid_h, rk_cnt = sum(1 for hc in hand if not hc.hidden and hc.is_suit(best_s, smeared=h_sm, ignore_debuff=(not deb_suit))), sum(1 for hc in hand if hc.hidden), Counter(hc.rank_id for hc in hand if not hc.hidden and not hc.is_stone and 2 <= hc.rank_id <= 14)
                max_p, n_pairs, has_str = max(rk_cnt.values(), default=0), sum(1 for v in rk_cnt.values() if v >= 2), bool(_find_straight(rk_cnt, req_fl, max_gap))
                w_span = 7 if h_sc else 5; best_str_cov, best_str_hi = max(((sum(1 for r in range(max(1, hi - w_span + 1), hi + 1) if rk_cnt.get(14 if r == 1 else r, 0) > 0), hi) for hi in range(14, 4, -1)), key=lambda kv: kv)
                _, eff_half, eff_sq, eff_hc, eff_str_base, eff_bb, _ = _mode_flags(any(not c.hidden and not c.debuff and c.seal == "Purple" for c in hand))
                has_rpr = ({"Pair": max_p >= 2, "Two Pair": n_pairs >= 2, "Three of a Kind": max_p >= 3, "Full House": max_p >= 3 and n_pairs >= 2, "Four of a Kind": max_p >= 4, "Five of a Kind": max_p >= 5}.get(m_oh, max_p >= 2) if m_oh else (((max_p >= 2 and not pr_lk) or (n_pairs >= 2 and not tp_lk) or (max_p >= 3 and not tk_lk) or (max_p >= 3 and n_pairs >= 2 and not fh_lk) or (max_p >= 4 and not fk_lk)) if boss_k == "bl_eye" else max_p >= 2))
                eye_fl_sw = (boss_k == "bl_eye" and pr_lk and tp_lk and (not has_rpr) and (not base_fb_h) and (not eff_str_base) and (not eff_bb) and (not fl_lk) and max_s >= 3)
                eye_st_sw = (boss_k == "bl_eye" and pr_lk and tp_lk and (not has_rpr) and (not base_fb_h) and (not eff_str_base) and (not eff_bb) and (not eye_fl_sw) and (not st_lk))
                flush_build, eff_str = (base_fb_h or eye_fl_sw), (eff_str_base or eye_st_sw)
                hp_s, hf_s, hst_s = sim_s.hands.get("Pair"), sim_s.hands.get("Flush"), sim_s.hands.get("Straight")
                any_p_h = any(not c.hidden and not c.debuff and c.seal == "Purple" for c in hand)
                wb_now = (not flush_build) and (not eff_bb) and (not eff_half) and (not eff_sq) and (not eff_str) and (not eff_hc) and (not h_pair_syn) and not (h_burnt and disc_used == 0) and not ((hp_s.level if hp_s else 1) >= 2 and (hf_s.level if hf_s else 1) <= 1) and (not any_p_h) and bool(hf_s and hp_s) and ((hf_s.chips + 35.0) * hf_s.mult > 2.0 * (hp_s.chips + 15.0) * hp_s.mult)
                if m_oh: wb_now, flush_build, eff_str, eff_hc, eff_bb = False, (m_oh in ("Flush", "Straight Flush", "Flush House", "Flush Five")), (m_oh == "Straight"), (m_oh == "High Card"), (False if m_oh in ("Flush", "Straight Flush", "Flush House", "Flush Five", "Straight") else eff_bb)
                has_big, n_red_c = (((not fl_lk) and max_s >= req_fl) or ((not fk_lk) and max_p >= 4) or ((not fh_lk) and max_p >= 3 and n_pairs >= 2) or ((not st_lk) and has_str)), sum(1 for hc in hand if not hc.hidden and not (hc.is_suit("Clubs", smeared=h_sm, ignore_debuff=True) or hc.is_suit("Spades", smeared=h_sm, ignore_debuff=True)))
                fl_est, st_est, pr_est = ((float(hf_s.chips) + 35.0) * float(hf_s.mult) if hf_s else 0.0), ((float(hst_s.chips) + 35.0) * float(hst_s.mult) if hst_s else 0.0), ((float(hp_s.chips) + 15.0) * float(hp_s.mult) if hp_s else 0.0)
                htp_s, htk_s, hfh_s, hfk_s = sim_s.hands.get("Two Pair"), sim_s.hands.get("Three of a Kind"), sim_s.hands.get("Full House"), sim_s.hands.get("Four of a Kind")
                best_up_est = max(0.0, ((float(htp_s.chips) + 30.0) * float(htp_s.mult) if (htp_s and not tp_lk) else 0.0), ((float(htk_s.chips) + 24.0) * float(htk_s.mult) if (htk_s and not tk_lk) else 0.0), ((float(hfh_s.chips) + 40.0) * float(hfh_s.mult) if (hfh_s and not fh_lk) else 0.0), ((float(hfk_s.chips) + 36.0) * float(hfk_s.mult) if (hfk_s and not fk_lk) else 0.0))
                has_hi_up = best_up_est > pr_est * 1.15
                oak_dig = (h_family and max_p == 3) or ((h_trio or h_zany or h_wily) and max_p == 2)
                pace_fl = behind_pace and (not fl_lk) and (not m_oh) and (not has_big) and (not eff_half) and (not eff_sq) and (not eff_hc) and (not h_family) and max_s == req_fl - 1 and max_p < 3 and fl_est > 1.35 * pr_est
                pace_st = behind_pace and (not st_lk) and (not m_oh) and (not has_big) and (not eff_half) and (not eff_sq) and (not eff_hc) and (not h_family) and (not pace_fl) and best_str_cov == req_fl - 1 and max_p < 3 and st_est > 1.35 * pr_est
                can_dig_up = pace_fl or pace_st or (h_family and max_p == 3) or ((not has_big) and ((not has_rpr) or (max_p == 3 and has_hi_up) or ((not eff_hc) and has_hi_up) or deck_has_sp or has_baron or has_stm or has_photo or has_trib or has_sock)) or (has_big and deck_has_sp and (not h_green))
                hid_disc_boss = (boss_k == "bl_house" and n_hid_h > 0) or (boss_k == "bl_fish" and n_hid_h > 0) or (boss_k == "bl_wheel" and n_hid_h > 0 and (n_hid_h >= 2 or behind_pace))
                bell_brk = (0 <= forced_i < len(hand)) and (((not h_ff) and max_s >= 5 and (flush_build or wb_now or not has_rpr) and (hand[forced_i].hidden or not hand[forced_i].is_suit(best_s, smeared=h_sm, ignore_debuff=(not deb_suit)))) or ((not h_ff) and has_str and (eff_str or wb_now or not has_rpr) and (hand[forced_i].hidden or hand[forced_i].is_stone or not _rk_in_str(rk_cnt, hand[forced_i].rank_id, 5, max_gap))) or (h_bb and n_red_c == 5 and (not hand[forced_i].hidden) and (hand[forced_i].is_suit("Clubs", smeared=h_sm, ignore_debuff=True) or hand[forced_i].is_suit("Spades", smeared=h_sm, ignore_debuff=True))))
                dk3 = lambda c: (-10 if (c.hidden or c.debuff or c.is_stone) else c.rank_id) - (60 if h_mail and mail_rk and not c.hidden and not c.debuff and not c.is_stone and c.rank_id == mail_rk else 0) - (40 if h_castle and cast_s and not c.hidden and c.is_suit(cast_s, smeared=h_sm, ignore_debuff=False) else 0) - (30 if not c.hidden and not c.debuff and c.seal == "Purple" else 0)
                if (h_green or h_ramen) and eff_hl >= 2 and (not hid_disc_boss) and not (h_burnt and disc_used == 0):
                    if not ((behind_pace and can_dig_up) or (h_family and max_p == 3) or (flush_build and max_s < req_fl) or (eff_bb and n_red_c > 0) or (eff_str and not has_str) or (m_oh and m_oh != "High Card" and not flush_build and not eff_str and not has_rpr) or bell_brk or (h_ramen and not h_green and ((wb_now and not has_big) or (not eff_hc and not has_rpr)))): break
                if hid_disc_boss:
                    drops = [hc for hc in hand if hc.hidden][:max_d]
                    if boss_k == "bl_fish" and 0 < len(drops) < max_d:
                        f_el = [hc for hc in hand if (not hc.hidden) and (not is_prot(hc)) and not ((not hc.debuff) and ((hc.enhancement not in ("none", "m_stone")) or bool(hc.edition) or hc.seal in ("Blue", "Red"))) and not ((not eff_hc) and (not hc.is_stone) and 2 <= hc.rank_id <= 14 and rk_cnt.get(hc.rank_id, 0) >= 2) and not ((flush_build or wb_now) and max_s >= 3 and hc.is_suit(best_s, smeared=h_sm, ignore_debuff=(not deb_suit))) and not ((not hc.debuff) and (has_photo or has_trib or has_sock) and (not hc.is_stone) and ((hc.rank_id in (12, 13)) if (has_trib and not (has_photo or has_sock)) else hc.is_face(pareidolia=has_par)))]
                        drops += sorted(f_el, key=dk3)[:max_d - len(drops)]
                elif flush_build: off_f = [hc for hc in hand if hc.hidden or not hc.is_suit(best_s, smeared=h_sm, ignore_debuff=(not deb_suit))] if max_s < req_fl else []; drops = ([hc for hc in off_f if not is_prot(hc)] or off_f)[:(1 if boss_k == "bl_serpent" else 5)]
                elif eff_bb: raw_r = [] if max(sum(1 for hc in hand if not hc.hidden and hc.is_suit(rs, smeared=h_sm, ignore_debuff=(not deb_suit))) for rs in ("Hearts", "Diamonds")) >= req_fl else [hc for hc in hand if not hc.hidden and not (hc.is_suit("Clubs", smeared=h_sm, ignore_debuff=True) or hc.is_suit("Spades", smeared=h_sm, ignore_debuff=True))]; drops = ([hc for hc in raw_r if not is_prot(hc)] or raw_r)[:(1 if boss_k == "bl_serpent" else 5)]
                elif wb_now: w_fl, md_wb = ((not fl_lk) and (max_s >= req_fl - 1 or (max_s == req_fl - 2 and max_p < 3 and n_pairs < 2 and (disc_left >= 2 or max_p < 2)))), (1 if boss_k == "bl_serpent" else (5 if (len(pile) - draw_i >= 5 or h_yorick or h_htr or h_castle or h_mail) else (len(pile) - draw_i))); drops = [] if has_big else sorted([hc for hc in hand if not is_prot(hc) and ((hc.hidden or not hc.is_suit(best_s, smeared=h_sm, ignore_debuff=(not deb_suit))) if w_fl else (hc.hidden or hc.is_stone or not (2 <= hc.rank_id <= 14) or rk_cnt.get(hc.rank_id, 0) < 2))], key=dk)[:md_wb]
                elif eff_str:
                    if has_str or ((not m_oh) and has_big): drops = []
                    else: keep_ids = {id(max((hc for hc in hand if not hc.hidden and not hc.is_stone and hc.rank_id == rk), key=lambda hc: (0 if hc.debuff else 100) + (20 if (hc.enhancement != "none" or hc.edition or hc.seal) else 0) - (50 if is_prot(hc) else 0))) for rk in {14 if r == 1 else r for r in range(max(1, best_str_hi - w_span + 1), best_str_hi + 1)} if rk_cnt.get(rk, 0) > 0}; drops = sorted([hc for hc in hand if not is_prot(hc) and id(hc) not in keep_ids], key=dk)[:max_d]
                else:
                    drops = []
                    if not (h_banner and (has_rpr or eff_hc) and not (h_htr or h_yorick or (h_burnt and disc_used == 0) or (behind_pace and can_dig_up) or (h_family and max_p == 3))):
                        if h_burnt and disc_used == 0:
                            if primary_hand == "High Card" or max_p < 2: drops = sorted([hc for hc in hand if not is_prot(hc)], key=dk)[:1]
                            elif primary_hand == "Pair" and n_pairs >= 2 and max_d >= 2 and (w_rks := sorted((r for r, cnt in rk_cnt.items() if cnt >= 2 and sum(1 for hc in hand if not hc.hidden and not hc.is_stone and hc.rank_id == r and not is_prot(hc)) >= 2), key=lambda r: (rk_cnt[r], r))): drops = [hc for hc in hand if not hc.hidden and not hc.is_stone and hc.rank_id == w_rks[0] and not is_prot(hc)][:2]
                        if not drops and (h_htr or (behind_pace and can_dig_up) or (h_family and max_p == 3) or not (h_banner and (has_rpr or eff_hc) and not h_yorick)):
                            p_rks = sorted((r for r, cnt in rk_cnt.items() if cnt >= 2 and not (h_htr and r == 11)), key=lambda r: (rk_cnt[r] * 20 + r + (50 if (nd := any(not hc.hidden and not hc.debuff and not hc.is_stone and hc.rank_id == r for hc in hand)) else 0) - (100 if has_rtb and not has_par and r in (11, 12, 13) else 0) + (80 if nd and ((has_trib and r in (12, 13)) or ((has_photo or has_sock) and r in (11, 12, 13))) else 0)), reverse=True) if (max_p >= 2 and not eff_hc) else []
                            prot_r = set(p_rks[:2 if (has_trousers or primary_hand == "Two Pair" or m_oh in ("Two Pair", "Full House") or (boss_k == "bl_eye" and pr_lk and not tp_lk) or (behind_pace and has_hi_up and n_pairs >= 2 and max_p < 3 and not h_family and not eff_half and not eff_sq)) else 1])
                            prot = {id(hc) for hc in hand if ((not hc.hidden and not hc.debuff and ((hc.enhancement not in ("none", "m_stone")) or bool(hc.edition) or hc.seal in ("Blue", "Red") or (not hc.is_stone and ((has_baron and hc.rank_id == 13) or (has_stm and hc.rank_id == 12))))) or (not hc.hidden and not hc.is_stone and hc.rank_id in prot_r))}
                            if has_photo or has_trib or has_sock:
                                f_ok = [hc for hc in hand if not hc.hidden and not hc.debuff and not hc.is_stone and ((hc.rank_id in (12, 13)) if (has_trib and not (has_photo or has_sock)) else hc.is_face(pareidolia=has_par))]
                                if (f_need := max(0, 2 - sum(1 for hc in f_ok if id(hc) in prot))) > 0: prot.update(id(hc) for hc in sorted((hc for hc in f_ok if id(hc) not in prot), key=lambda c: c.rank_id, reverse=True)[:f_need])
                            if h_htr and (jacks := sorted([hc for hc in hand if not hc.hidden and not hc.debuff and not hc.is_stone and hc.rank_id == 11], key=lambda c: int(is_prot(c)))):
                                drops = jacks[:max_d]; j_ids = {id(x) for x in drops}; drops += sorted([hc for hc in hand if id(hc) not in j_ids and id(hc) not in prot], key=dk3)[:max(0, max_d - len(drops))]
                            if not drops and pace_fl:
                                drops = sorted([hc for hc in hand if (not is_prot(hc)) and (hc.hidden or not hc.is_suit(best_s, smeared=h_sm, ignore_debuff=(not deb_suit)))], key=dk)[:max_d]
                            elif not drops and pace_st:
                                keep_ids = {id(max((hc for hc in hand if not hc.hidden and not hc.is_stone and hc.rank_id == rk), key=lambda hc: (0 if hc.debuff else 100) + (20 if (hc.enhancement != "none" or hc.edition or hc.seal) else 0) - (50 if is_prot(hc) else 0))) for rk in {14 if r == 1 else r for r in range(max(1, best_str_hi - w_span + 1), best_str_hi + 1)} if rk_cnt.get(rk, 0) > 0}; drops = sorted([hc for hc in hand if not is_prot(hc) and id(hc) not in keep_ids], key=dk)[:max_d]
                            if not drops and not (h_banner and (has_rpr or eff_hc) and not (h_htr or h_yorick or (behind_pace and can_dig_up) or (h_family and max_p == 3))) and not ((h_green or h_ramen) and eff_hl >= 2 and (has_rpr or eff_hc) and not (behind_pace and can_dig_up) and not (h_family and max_p == 3)):
                                other_t = (not has_rpr and not eff_hc) or (behind_pace and can_dig_up) or oak_dig or mystic_burn or boss_k == "bl_serpent" or h_yorick or h_castle or h_mail or has_baron or has_stm or has_photo or has_trib or has_sock or has_trousers or h_htr or (deck_has_sp and not (boss_k == "bl_eye" and eff_hl >= 2 and disc_left <= 1 and (has_rpr or eff_hc))) or (primary_hand == "Two Pair" and n_pairs < 2)
                                if other_t or has_rf:
                                    elig = [hc for hc in hand if id(hc) not in prot and (other_t or hc.hidden or hc.debuff or hc.is_stone or hc.rank_id <= 9)]
                                    if len(elig) >= 2 or (len(elig) >= 1 and ((not has_rpr) or behind_pace or mystic_burn or oak_dig or h_mail or h_castle or h_yorick or boss_k == "bl_serpent" or (has_rf and min((hc.rank_id for hc in elig if not hc.hidden and not hc.debuff and not hc.is_stone), default=99) <= 6))): drops = sorted(elig, key=dk3)[:max_d]
                if not drops and mystic_burn and len(hand) > len(cur_play):
                    cur_p_idx = {cur_m2i[id(x)] for x in cur_play}
                    drops = sorted([hc for hi_c, hc in enumerate(hand) if hi_c not in cur_p_idx and not is_prot(hc)], key=dk3)[:max_d]
                if not drops and 0 <= forced_i < len(hand) and bell_brk: drops = [hand[forced_i]]
                if not drops: break
                if 0 <= forced_i < len(hand) and all(x is not hand[forced_i] for x in drops): drops = (drops + [hand[forced_i]]) if len(drops) < 5 else (drops[:-1] + [hand[forced_i]])
                if h_burnt and disc_used == 0 and (bh := evaluate_poker_hand(drops, four_fingers=h_ff, shortcut=h_sc, smeared=h_sm, splash=h_sp)[0]) in sim_s.hands:
                    if boss_k == "bl_final_acorn" and h_i == 0: ac_j = [eval_j[i] for i in ac_perm]; bc = max(1, sum(1 for jj in ac_j if not jj.debuff and not jj.hidden and (e := (_resolve_copier_target(jj, ac_j) if jj.key in ("j_blueprint", "j_brainstorm") else jj)) is not None and e.key == "j_burnt"))
                    else: bc = max(1, sum(1 for jj in eval_j if not jj.debuff and not jj.hidden and jj.key in ("j_burnt", "j_blueprint", "j_brainstorm")))
                    hi = sim_s.hands[bh]; hi.level += bc; hi.chips += hi.l_chips * bc; hi.mult += hi.l_mult * bc
                _trig_disc(drops); sim_s.money += 3 if (h_trading and disc_used == 0 and len(drops) == 1) else 0
                drop_ids, fc_obj = {id(x) for x in drops}, (hand[forced_i] if 0 <= forced_i < len(hand) else None); hand = [c for c in hand if id(c) not in drop_ids]; take = min(3 if boss_k == "bl_serpent" else len(drops), len(pile) - draw_i)
                for dc in pile[draw_i : draw_i + take]: _hid(dc, 1); hand.append(dc)
                draw_i += take; forced_i = next((i for i, c in enumerate(hand) if c is fc_obj), -1) if fc_obj is not None else -1; forced_i = _sm_rr(rng_b, len(hand)) if (boss_k == "bl_final_bell" and hand and forced_i < 0) else forced_i; disc_left -= 1; disc_used += 1; pre_eval = None
            sim_s.discards_left, sim_s.remaining_deck = disc_left, pile[draw_i:]
            if not hand: scores_h.append(0.0); continue
            if pre_eval is not None: m_hand, play_j, best_res, best_play, rep_res, rep_play, grps_d, m2i = pre_eval
            else: m_hand, play_j, best_res, best_play, rep_res, rep_play, grps_d, m2i = _eval_play_py(hand, forced_i, max(0.0, target_chips - cur_chips))
            if boss_k == "bl_mouth" and h_i == 0 and hands_avail > 1 and not rep_res.debuffed_hand and (cur_chips + best_res.min_score < target_chips): best_res, best_play = rep_res, rep_play
            elif has_cs and h_i == 0 and hands_avail > 1 and boss_k != "bl_eye" and not rep_res.debuffed_hand and (cur_chips + best_res.expected_score < target_chips) and (rep_res.expected_score * 2.5 >= best_res.expected_score): best_res, best_play = rep_res, rep_play
            if boss_k in ("bl_eye", "bl_mouth") and best_res.debuffed_hand and eff_hl >= 2 and len(m_hand) >= 3:
                wp_ec, wf_ec = (any(sim_s.hands.get(hn) and sim_s.hands[hn].played_this_round == 0 for hn in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind")) if boss_k == "bl_eye" else (m_oh in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind"))), (bool(sim_s.hands.get("Flush") and sim_s.hands["Flush"].played_this_round == 0) if boss_k == "bl_eye" else (m_oh in ("Flush", "Straight Flush", "Flush House", "Flush Five")))
                ec_rc, (ec_bs, ec_bc) = Counter(c.rank_id for c in m_hand if not c.hidden and not c.debuff and not c.is_stone and 2 <= c.rank_id <= 14), (max(((s, sum(1 for c in m_hand if not c.hidden and not c.debuff and c.is_suit(s, smeared=h_sm, ignore_debuff=True))) for s in rot_suits), key=lambda kv: kv[1]) if wf_ec else ("", 0))
                ec_info = [(0 if c.hidden else int(is_prot(c)), 0 if (c.hidden or c.debuff) else int((wp_ec and not c.is_stone and ec_rc.get(c.rank_id, 0) >= 2) or (wf_ec and ec_bc >= 3 and c.is_suit(ec_bs, smeared=h_sm, ignore_debuff=True))), 0 if c.hidden else 1, 0 if c.debuff else 1, c.base_chips, i) for i, c in enumerate(m_hand)]
                ec_n_f, ec_n_u = sum(1 for x in ec_info if x[0] == 0 and x[1] == 0), sum(1 for x in ec_info if x[0] == 0)
                if (ec_tk := min(5, ec_n_f) if ec_n_f > 0 else min(5, ec_n_u)) > 0: best_play = [m_hand[x[5]] for x in sorted(ec_info)[:ec_tk]]
            elif (not best_res.debuffed_hand) and (not has_half) and (not has_sq) and (not h_bb) and not (has_dna and sim_s.hands_played == 0 and len(best_play) == 1) and eff_hl >= 2 and len(best_play) <= 3 and len(m_hand) > len(best_play) and draw_i < len(pile) and boss_k not in ("bl_tooth", "bl_hook", "bl_mouth", "bl_psychic", "bl_serpent") and best_res.hand_name in ("Three of a Kind", "Pair", "High Card") and (cur_chips + best_res.expected_score < target_chips):
                allow_hid_pad = (boss_k in ("bl_fish", "bl_wheel", "bl_house")) and (not p_rtb)
                bs, ms = max(((s, sum(1 for c in m_hand if not c.hidden and c.is_suit(s, smeared=h_sm, ignore_debuff=(not deb_suit)))) for s in rot_suits), key=lambda kv: kv[1])
                fk = lambda c: (-100.0 if c.debuff else (-50.0 if c.hidden else float(c.base_chips))) + (25.0 if (not c.hidden) and (wb_now or flush_build) and ms >= 3 and c.is_suit(bs, smeared=h_sm, ignore_debuff=(not deb_suit)) else 0.0)
                p_ids = {id(x) for x in best_play}
                if (junk := sorted([c for c in m_hand if id(c) not in p_ids and (not c.hidden or c.debuff or allow_hid_pad) and fk(c) < 20.0 and (c.debuff or c.hidden or (c.enhancement == "none" and not c.edition and not c.seal and len(grps_d.get(c.rank_id, ())) < 2 and not (has_baron and c.rank_id == 13) and not (has_stm and c.rank_id == 12) and not ((has_photo or has_trib or has_sock) and (c.rank_id in ((12, 13) if (has_trib and not (has_photo or has_sock)) else (11, 12, 13)))) and not (h_htr and disc_left > 0 and c.rank_id == 11)))], key=fk)[:min(5 - len(best_play), len(pile) - draw_i)]):
                    pad_play = list(best_play) + junk; pad_ids = {id(x) for x in pad_play}; pad_res = score_hand(sim_s, pad_play, [x for x in m_hand if id(x) not in pad_ids], play_j)
                    if not pad_res.debuffed_hand and pad_res.hand_name == best_res.hand_name and pad_res.expected_score >= best_res.expected_score and ((not pad_res.resets_ride_the_bus) or best_res.resets_ride_the_bus) and ((not pad_res.resets_obelisk) or best_res.resets_obelisk): best_play, best_res = pad_play, pad_res
            p_is = [m2i[id(x)] for x in best_play]; p_iset, fc_obj = set(p_is), (hand[forced_i] if 0 <= forced_i < len(hand) else None); play_r, held_r, hook_pre = [copy.copy(hand[i]) for i in p_is], [copy.copy(hand[i]) for i in range(len(hand)) if i not in p_iset], False
            for c in play_r + held_r: c.hidden = False
            if boss_k == "bl_hook" and held_r:
                _trig_disc([held_r.pop(_sm_rr(rng_b, len(held_r))) for _ in range(min(2, len(held_r)))]); hook_pre = True
                if has_matador:
                    md = sum(float(e.ability["extra"]) if (isinstance(e.ability, dict) and isinstance(e.ability.get("extra"), (int, float))) else 8.0 for jj in play_j if not jj.debuff and not jj.hidden and (e := (_resolve_copier_target(jj, play_j) if jj.key in ("j_blueprint", "j_brainstorm") else jj)) is not None and e.key == "j_matador")
                    sim_s.money += int(math.floor(md + 0.5)) if md >= 0 else -int(math.floor(-md + 0.5))
            if hook_pre: sim_s.blind.disabled = True; best_res = score_hand(sim_s, play_r, held_r, play_j); sim_s.blind.disabled = False
            else: best_res = score_hand(sim_s, play_r, held_r, play_j)
            sc_h = (_sample_sim_score(sim_s, play_j, best_res, score_rng, h_sm, base_pn * (2.0 ** h_oops)) if best_res.min_score < best_res.max_score - 1e-6 else float(best_res.expected_score)) if best_res else 0.0; scores_h.append(sc_h); cur_chips += sc_h; sim_s.money += int(math.floor(best_res.expected_dollars + 0.5)) if best_res.expected_dollars >= 0 else -int(math.floor(-best_res.expected_dollars + 0.5)); sim_s.hands_played += 1; sim_s.total_hands_played += 1
            if best_res and not best_res.debuffed_hand and best_res.hand_name in sim_s.hands:
                sim_s.hands[best_res.hand_name].played += 1; sim_s.hands[best_res.hand_name].played_this_round += 1; sim_s.blind.only_hand = best_res.hand_name if (boss_k == "bl_mouth" and sim_s.blind.only_hand is None) else sim_s.blind.only_hand
                if boss_k == "bl_arm" and (ha := sim_s.hands[best_res.hand_name]).level > 1: ha.level -= 1; ha.chips = max(0.0, ha.chips - ha.l_chips); ha.mult = max(1.0, ha.mult - ha.l_mult)
                midas_lv = False
                for jj_p in play_j:
                    if jj_p.debuff or jj_p.hidden: continue
                    if jj_p.key == "j_midas_mask": midas_lv = True
                    elif jj_p.key == "j_vampire": break
                vamp_cnt = sum(1 for c in evaluate_poker_hand(play_r, four_fingers=h_ff, shortcut=h_sc, smeared=h_sm, splash=h_sp)[1] if (not c.debuff) and (c.enhancement != "none" or (midas_lv and c.is_face(pareidolia=p_par)))) if any(not eval_j[ji].debuff and not eval_j[ji].hidden and jj.key == "j_vampire" for ji, jj in enumerate(sim_s.jokers)) else 0
                wee_trigs = 0
                if p_wee:
                    _exw = lambda e, d: int((e.ability.get("extra", d) if isinstance(e.ability, dict) else d) or d)
                    w_effs = [e for jj_p in play_j if not jj_p.debuff and not jj_p.hidden and (e := (_resolve_copier_target(jj_p, play_j) if jj_p.key in ("j_blueprint", "j_brainstorm") else jj_p)) is not None]
                    w_chad, w_sock, w_hack, w_dusk, w_selz = sum(_exw(e, 2) for e in w_effs if e.key == "j_hanging_chad"), sum(_exw(e, 1) for e in w_effs if e.key == "j_sock_and_buskin"), sum(_exw(e, 1) for e in w_effs if e.key == "j_hack"), (sum(_exw(e, 1) for e in w_effs if e.key == "j_dusk") if eff_hl <= 1 else 0), sum(1 for e in w_effs if e.key in ("j_selzer", "j_seltzer") and _sz_rem(e) > 0)
                    for sc_i, c in enumerate(best_res.scoring_cards):
                        if (not c.debuff) and (not c.is_stone) and c.rank_id == 2:
                            wee_trigs += 1 + (1 if c.seal == "Red" else 0) + (w_chad if sc_i == 0 else 0) + w_dusk + w_selz + w_hack + (w_sock if (w_sock and c.is_face(pareidolia=p_par)) else 0)
                dna_copies = sum(1 for jj in play_j if not jj.debuff and not jj.hidden and ((e := (_resolve_copier_target(jj, play_j) if jj.key in ("j_blueprint", "j_brainstorm") else jj)) is not None) and e.key == "j_dna") if (sim_s.hands_played == 1 and len(play_r) == 1) else 0
                vamp_done = False
                for ji, jj in enumerate(sim_s.jokers):
                    if eval_j[ji].debuff or eval_j[ji].hidden: continue
                    ab = jj.ability
                    if jj.key == "j_green_joker": ab["mult"] = float(ab.get("mult", 0.0) or 0.0) + float((ab.get("extra") or {}).get("hand_add", 1.0) if isinstance(ab.get("extra"), dict) else 1.0)
                    elif jj.key == "j_trousers" and best_res.hand_name in ("Two Pair", "Full House"): ab["mult"] = float(ab.get("mult", 0.0) or 0.0) + float(ab.get("extra", 2.0) if isinstance(ab.get("extra"), (int, float)) else 2.0)
                    elif len(play_r) == 4 and jj.key == "j_square" and isinstance(ab.get("extra"), dict): ab["extra"]["chips"] = float(ab["extra"].get("chips", 0.0) or 0.0) + float(ab["extra"].get("chip_mod", 4.0) or 4.0)
                    elif jj.key == "j_runner" and best_res.hand_name in ("Straight", "Straight Flush") and isinstance(ab.get("extra"), dict): ab["extra"]["chips"] = float(ab["extra"].get("chips", 0.0) or 0.0) + float(ab["extra"].get("chip_mod", 15.0) or 15.0)
                    elif jj.key == "j_wee" and isinstance(ab.get("extra"), dict): ab["extra"]["chips"] = float(ab["extra"].get("chips", 0.0) or 0.0) + float(ab["extra"].get("chip_mod", 8.0) or 8.0) * float(wee_trigs)
                    elif jj.key == "j_vampire":
                        if (not vamp_done) and vamp_cnt > 0: ab["x_mult"] = float(ab.get("x_mult", 1.0) or 1.0) + float(ab.get("extra", 0.1) if isinstance(ab.get("extra"), (int, float)) else 0.1) * float(vamp_cnt); vamp_done = True
                    elif jj.key == "j_hologram" and dna_copies > 0:
                        ex_h = float(ab.get("extra", 0.25) or 0.25) if isinstance(ab.get("extra"), (int, float)) else 0.25
                        ab["x_mult"] = float(ab.get("x_mult", 1.0) or 1.0) + (ex_h if ex_h > 0.0 else 0.25) * float(dna_copies)
                    elif jj.key == "j_loyalty_card" and ab.get("loyalty_remaining") is not None: ev_l, rem_l = (int((ab.get("extra") or {}).get("every", 5) or 5) if isinstance(ab.get("extra"), dict) else 5), int(ab.get("loyalty_remaining") or 0) - 1; ab["loyalty_remaining"] = ev_l if rem_l < 0 else rem_l
                    elif jj.key == "j_ride_the_bus": ab["mult"] = 0.0 if best_res.resets_ride_the_bus else (float(ab.get("mult", 0.0) or 0.0) + float(ab.get("extra", 1.0) if isinstance(ab.get("extra"), (int, float)) else 1.0))
                    elif jj.key == "j_obelisk": ab["x_mult"] = 1.0 if best_res.resets_obelisk else (float(ab.get("x_mult", 1.0) or 1.0) + float(ab.get("extra", 0.2) if isinstance(ab.get("extra"), (int, float)) else 0.2))
                    elif jj.key == "j_ice_cream" and isinstance(ab.get("extra"), dict): nc = float(ab["extra"].get("chips", 0.0) or 0.0) - float(ab["extra"].get("chip_mod", 5.0) or 5.0); ab["extra"]["chips"] = max(0.0, nc); jj.debuff = True if nc <= 0 else jj.debuff
                    elif jj.key in ("j_selzer", "j_seltzer"):
                        if isinstance(ex_s := ab.get("extra"), dict) and ex_s.get("hands") is not None: nv = float(ex_s["hands"]) - 1.0; ex_s["hands"] = max(0.0, nv); jj.debuff = True if nv <= 0 else jj.debuff
                        elif isinstance(ex_s, (int, float)) or ex_s is None: nv = (10.0 if ex_s is None else float(ex_s)) - 1.0; ab["extra"] = max(0.0, nv); jj.debuff = True if nv <= 0 else jj.debuff
            hand = held_r if hook_pre else [hand[i] for i in range(len(hand)) if i not in p_iset]
            if sim_s.hands_played == 1 and len(play_r) == 1:
                for jj in play_j:
                    if not jj.debuff and not jj.hidden and ((e := (_resolve_copier_target(jj, play_j) if jj.key in ("j_blueprint", "j_brainstorm") else jj)) is not None) and e.key == "j_dna" and len(hand) < 32: hand.append(copy.copy(play_r[0]))
            take = min(3 if boss_k == "bl_serpent" else max(0, h_size - len(hand)), len(pile) - draw_i)
            for dc in pile[draw_i : draw_i + take]: _hid(dc, 2); hand.append(dc)
            draw_i += take; forced_i = next((i for i, c in enumerate(hand) if c is fc_obj), -1) if (not hook_pre and fc_obj is not None) else -1; forced_i = _sm_rr(rng_b, len(hand)) if (boss_k == "bl_final_bell" and hand and forced_i < 0) else forced_i
        trajectories.append(scores_h)
    return trajectories, hands_avail
