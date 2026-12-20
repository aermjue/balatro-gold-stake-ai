"""Declarative Stake 1-8 Balatro semantics: 20-dim joker vectors, econ, live scalars, and archetype."""
from __future__ import annotations
import math
from typing import Dict, Iterable, List, Optional, Set, Tuple
import numpy as np
from balatro_ai.engine.cards import GameState, JokerCard, SUITS
from balatro_ai.engine.joker_metadata import BLUEPRINT_INCOMPATIBLE_KEYS, HAND_LOCKED_XMULT
from balatro_ai.sim.catalog import BLINDS, JOKERS
PLANET_HAND_MAP: Dict[str, str] = {"c_pluto": "High Card", "c_mercury": "Pair", "c_uranus": "Two Pair", "c_venus": "Three of a Kind", "c_saturn": "Straight", "c_jupiter": "Flush", "c_earth": "Full House", "c_mars": "Four of a Kind", "c_neptune": "Straight Flush", "c_planet_x": "Five of a Kind", "c_ceres": "Flush House", "c_eris": "Flush Five"}
HAND_TO_PLANET: Dict[str, str] = {h: p for p, h in PLANET_HAND_MAP.items()}
SUIT_TAROTS: Dict[str, str] = {"c_star": "Diamonds", "c_moon": "Clubs", "c_sun": "Hearts", "c_world": "Spades"}
JOKER_SEM_NAMES: Tuple[str, ...] = ("is_chips", "is_mult", "is_xmult", "is_scaling", "is_decaying", "is_retrigger", "is_copier", "is_econ", "is_consumable_gen", "is_utility", "syn_face", "syn_suit", "syn_enhancement_deck", "syn_planet_tarot", "aff_pair_high", "aff_oak", "aff_straight", "aff_flush", "needs_discard_or_hand", "is_scored_card_trigger")
JOKER_SEM_DIM: int = len(JOKER_SEM_NAMES)
_SEM_SETS: Tuple[frozenset[str], ...] = (
    frozenset({"j_arrowhead", "j_banner", "j_blue_joker", "j_bull", "j_castle", "j_clever", "j_crafty", "j_devious", "j_hiker", "j_ice_cream", "j_odd_todd", "j_runner", "j_scary_face", "j_scholar", "j_sly", "j_square", "j_stone", "j_stuntman", "j_walkie_talkie", "j_wee", "j_wily"}),
    frozenset({"j_abstract", "j_bootstraps", "j_ceremonial", "j_crazy", "j_droll", "j_erosion", "j_even_steven", "j_fibonacci", "j_flash", "j_fortune_teller", "j_gluttenous_joker", "j_greedy_joker", "j_green_joker", "j_gros_michel", "j_half", "j_joker", "j_jolly", "j_lusty_joker", "j_mad", "j_misprint", "j_mystic_summit", "j_onyx_agate", "j_popcorn", "j_raised_fist", "j_red_card", "j_ride_the_bus", "j_scholar", "j_shoot_the_moon", "j_smiley", "j_supernova", "j_swashbuckler", "j_trousers", "j_walkie_talkie", "j_wrathful_joker", "j_zany"}),
    frozenset({"j_acrobat", "j_ancient", "j_baron", "j_baseball", "j_blackboard", "j_bloodstone", "j_caino", "j_campfire", "j_card_sharp", "j_cavendish", "j_constellation", "j_drivers_license", "j_duo", "j_family", "j_flower_pot", "j_glass", "j_hit_the_road", "j_hologram", "j_idol", "j_loyalty_card", "j_lucky_cat", "j_madness", "j_obelisk", "j_order", "j_photograph", "j_ramen", "j_seeing_double", "j_steel_joker", "j_stencil", "j_throwback", "j_tribe", "j_triboulet", "j_trio", "j_vampire", "j_yorick"}),
    frozenset({"j_abstract", "j_blue_joker", "j_bootstraps", "j_bull", "j_burnt", "j_caino", "j_campfire", "j_castle", "j_ceremonial", "j_cloud_9", "j_constellation", "j_drivers_license", "j_egg", "j_erosion", "j_flash", "j_fortune_teller", "j_gift", "j_glass", "j_green_joker", "j_hiker", "j_hit_the_road", "j_hologram", "j_lucky_cat", "j_madness", "j_marble", "j_obelisk", "j_perkeo", "j_red_card", "j_ride_the_bus", "j_rocket", "j_runner", "j_satellite", "j_space", "j_square", "j_steel_joker", "j_stone", "j_supernova", "j_swashbuckler", "j_throwback", "j_trousers", "j_vampire", "j_wee", "j_yorick"}),
    frozenset({"j_gros_michel", "j_ice_cream", "j_invisible", "j_mr_bones", "j_popcorn", "j_ramen", "j_selzer", "j_turtle_bean"}),
    frozenset({"j_dusk", "j_hack", "j_hanging_chad", "j_mime", "j_selzer", "j_sock_and_buskin"}),
    frozenset({"j_blueprint", "j_brainstorm", "j_dna", "j_invisible"}),
    frozenset({"j_astronomer", "j_business", "j_chaos", "j_cloud_9", "j_credit_card", "j_delayed_grat", "j_diet_cola", "j_egg", "j_faceless", "j_gift", "j_golden", "j_mail", "j_matador", "j_midas_mask", "j_reserved_parking", "j_riff_raff", "j_rocket", "j_rough_gem", "j_satellite", "j_ticket", "j_to_the_moon", "j_todo_list", "j_trading"}),
    frozenset({"j_8_ball", "j_cartomancer", "j_hallucination", "j_perkeo", "j_seance", "j_sixth_sense", "j_superposition", "j_vagabond"}),
    frozenset({"j_astronomer", "j_burglar", "j_certificate", "j_chaos", "j_chicot", "j_credit_card", "j_diet_cola", "j_drunkard", "j_four_fingers", "j_juggler", "j_luchador", "j_marble", "j_merry_andy", "j_midas_mask", "j_mr_bones", "j_oops", "j_pareidolia", "j_riff_raff", "j_ring_master", "j_shortcut", "j_sixth_sense", "j_smeared", "j_splash", "j_trading", "j_troubadour", "j_turtle_bean"}),
    frozenset({"j_baron", "j_business", "j_caino", "j_faceless", "j_midas_mask", "j_pareidolia", "j_photograph", "j_reserved_parking", "j_scary_face", "j_shoot_the_moon", "j_smiley", "j_sock_and_buskin", "j_triboulet"}),
    frozenset({"j_ancient", "j_arrowhead", "j_blackboard", "j_bloodstone", "j_castle", "j_flower_pot", "j_gluttenous_joker", "j_greedy_joker", "j_idol", "j_lusty_joker", "j_onyx_agate", "j_rough_gem", "j_seeing_double", "j_smeared", "j_wrathful_joker"}),
    frozenset({"j_blue_joker", "j_certificate", "j_dna", "j_drivers_license", "j_erosion", "j_glass", "j_hiker", "j_hologram", "j_lucky_cat", "j_marble", "j_midas_mask", "j_mime", "j_steel_joker", "j_stone", "j_ticket", "j_trading", "j_vampire"}),
    frozenset({"j_8_ball", "j_astronomer", "j_burnt", "j_cartomancer", "j_constellation", "j_fortune_teller", "j_hallucination", "j_perkeo", "j_satellite", "j_space", "j_superposition", "j_vagabond"}),
    frozenset({"j_burglar", "j_burnt", "j_card_sharp", "j_clever", "j_duo", "j_green_joker", "j_half", "j_jolly", "j_mad", "j_mime", "j_obelisk", "j_ride_the_bus", "j_sly", "j_square", "j_supernova", "j_trousers"}),
    frozenset({"j_baron", "j_dna", "j_family", "j_idol", "j_raised_fist", "j_shoot_the_moon", "j_triboulet", "j_trio", "j_wee", "j_wily", "j_zany"}),
    frozenset({"j_crazy", "j_devious", "j_four_fingers", "j_order", "j_runner", "j_shortcut", "j_superposition"}),
    frozenset({"j_ancient", "j_bloodstone", "j_crafty", "j_droll", "j_four_fingers", "j_rough_gem", "j_seance", "j_smeared", "j_tribe"}),
    frozenset({"j_acrobat", "j_banner", "j_blackboard", "j_burnt", "j_castle", "j_delayed_grat", "j_drunkard", "j_dusk", "j_faceless", "j_green_joker", "j_hit_the_road", "j_loyalty_card", "j_mail", "j_merry_andy", "j_mystic_summit", "j_ramen", "j_trading", "j_yorick"}),
    frozenset({"j_8_ball", "j_ancient", "j_arrowhead", "j_bloodstone", "j_business", "j_dusk", "j_even_steven", "j_fibonacci", "j_gluttenous_joker", "j_greedy_joker", "j_hack", "j_hanging_chad", "j_hiker", "j_idol", "j_lusty_joker", "j_midas_mask", "j_odd_todd", "j_onyx_agate", "j_photograph", "j_rough_gem", "j_scary_face", "j_scholar", "j_selzer", "j_smiley", "j_sock_and_buskin", "j_ticket", "j_triboulet", "j_walkie_talkie", "j_wee", "j_wrathful_joker"}),
)
assert len(_SEM_SETS) == JOKER_SEM_DIM
JOKER_SEM_TABLE: Dict[str, np.ndarray] = {k: np.array([1.0 if k in ks else 0.0 for ks in _SEM_SETS], dtype=np.float32) for k in JOKERS}
_ZERO_SEM: np.ndarray = np.zeros(JOKER_SEM_DIM, dtype=np.float32)
_FIXED_ECON = {"j_golden": 4.0, "j_egg": 3.0, "j_astronomer": 2.5, "j_cartomancer": 2.6, "j_matador": 1.5}
_DIRECT_MULT = frozenset({"j_joker", "j_popcorn", "j_flash", "j_red_card", "j_ceremonial", "j_trousers", "j_ride_the_bus", "j_green_joker"})
_SCALING_XMULT = frozenset({"j_hologram", "j_constellation", "j_campfire", "j_obelisk", "j_vampire", "j_lucky_cat", "j_glass", "j_yorick", "j_madness", "j_hit_the_road"})
_HAND_LOCK_DEFAULTS = {"j_duo": 2.0, "j_trio": 3.0, "j_family": 4.0, "j_order": 3.0, "j_tribe": 2.0}
_CHIP_DICT_JOKERS = frozenset({"j_square", "j_runner", "j_wee", "j_castle", "j_ice_cream"})
_FIXED_CARD_XMULT = {"j_photograph": 2.0, "j_triboulet": 4.0, "j_ancient": 2.25, "j_bloodstone": 1.75}
def joker_semantic_vec(key: str) -> np.ndarray:
    """Return 20-dim binary semantic vector for a Joker key (zeros for non-Jokers)."""
    return JOKER_SEM_TABLE.get(key, _ZERO_SEM)
def _live_jokers(state: GameState) -> List[JokerCard]: return [j for j in state.jokers if not j.hidden and not j.debuff]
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
def effective_interest_cap(state: GameState) -> int:
    """Return Balatro interest cap ($0 Green Deck, $100 Money Tree, $50 Seed Money, else base)."""
    if state.deck == "b_green": return 0
    vset, base = set(state.vouchers), int(state.interest_cap or 25)
    return max(base, 100) if "v_money_tree" in vset else (max(base, 50) if "v_seed_money" in vset else base)
def _dominant_suit(state: GameState) -> str:
    deb = (str(state.blind.debuff.get("suit") or "") or {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}.get(state.blind.key, "")) if state.effective_blind_active() else ""
    if state.has_joker("j_blackboard"):
        sp = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.suit == "Spades")
        cl = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.suit == "Clubs")
        return "Clubs" if deb == "Spades" else ("Spades" if deb == "Clubs" or sp >= cl else "Clubs")
    for jk, s_name in (("j_bloodstone", "Hearts"), ("j_arrowhead", "Spades"), ("j_onyx_agate", "Clubs"), ("j_rough_gem", "Diamonds")):
        if state.has_joker(jk) and deb != s_name: return s_name
    counts: Dict[str, float] = {s: 0.0 for s in SUITS}
    for c in state.full_deck:
        if not c.hidden and not c.debuff and c.suit in counts: counts[c.suit] += 1.0
    for jk, s_name in (("j_lusty_joker", "Hearts"), ("j_greedy_joker", "Diamonds"), ("j_wrathful_joker", "Spades"), ("j_gluttenous_joker", "Clubs")):
        if state.has_joker(jk): counts[s_name] += 6.0
    if deb in counts: counts[deb] -= 100.0
    return max(SUITS, key=lambda s: counts[s])
def infer_primary_hand(state: GameState) -> Tuple[str, str]:
    """Infer `(primary_hand, dominant_suit)` via concise data-driven scoring."""
    dom_suit, live_keys, deck_n = _dominant_suit(state), {j.key for j in _live_jokers(state)}, len(state.full_deck)
    dom_cnt = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.suit == dom_suit) if deck_n else 13
    rk_counts: Dict[int, int] = {}
    for c in state.full_deck:
        if not c.hidden and not c.debuff and not c.is_stone and c.rank_id > 0: rk_counts[c.rank_id] = rk_counts.get(c.rank_id, 0) + 1
    max_rk, kings = max(rk_counts.values(), default=4), (rk_counts.get(13, 0) if deck_n else 4)
    fl_lv, pr_lv, tk_lv = (int(state.hands[h].level) if h in state.hands else 1 for h in ("Flush", "Pair", "Three of a Kind"))
    has_flush = state.deck == "b_checkered" or bool(live_keys & {"j_smeared", "j_four_fingers"}) or dom_cnt >= 18
    cramped, has_burg = (int(state.hand_size or 8) <= 6 and not has_flush), ("j_burglar" in live_keys)
    plant = state.effective_blind_active() and (state.blind.key == "bl_plant" or state.blind.name == "The Plant")
    cand_hands = ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House", "Four of a Kind")
    scores = {hk: ((int(state.hands[hk].level) - 1) * 3.0 + 0.15 * min(40, int(state.hands[hk].played)) if hk in state.hands else 0.0) + (4.0 if hk == "Pair" else (1.5 if hk == "High Card" else (-5.0 if hk == "Four of a Kind" else (-2.5 if has_burg and hk in ("Straight", "Flush", "Full House") else 0.0)))) - (5.0 if cramped and hk in ("Straight", "Flush", "Full House") else 0.0) - (4.5 if hk in ("Three of a Kind", "Four of a Kind") and max_rk < 6 and deck_n > 38 else 0.0) for hk in cand_hands}
    if state.deck == "b_checkered": scores["Flush"] += 8.0
    if has_flush: scores["Flush"] += 5.0 if dom_cnt >= 18 else 3.0
    if "j_burnt" in live_keys: scores[max(("Pair", "High Card", "Flush"), key=lambda x: state.hands[x].level if x in state.hands else 1)] += 5.0
    if "j_trousers" in live_keys and "j_half" not in live_keys: scores["Two Pair"] += (4.5 if (pr_lv >= 2 or "j_duo" in live_keys) else 7.5); scores["Full House"] += 3.0
    for jk, boost in (("j_runner", 7.0), ("j_order", 5.5), ("j_shortcut", 3.5)):
        if jk in live_keys: scores["Straight"] += boost
    deb = (str(state.blind.debuff.get("suit") or "") or {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}.get(state.blind.key, "")) if state.effective_blind_active() else ""
    for jk, boost in (("j_tribe", 6.0), ("j_ancient", 6.0)):
        if jk in live_keys: scores["Flush"] += boost
    if dom_cnt >= 16 or fl_lv >= 2 or has_flush:
        for jk, sn in (("j_bloodstone", "Hearts"), ("j_arrowhead", "Spades"), ("j_onyx_agate", "Clubs")):
            if jk in live_keys and deb != sn: scores["Flush"] += 4.5
    if state.ante <= 3 and (dom_cnt >= 16 or fl_lv >= 2) and (live_keys & {"j_crafty", "j_droll"}): scores["Flush"] += 1.5
    scores["Pair"] += 3.5 * len(live_keys & {"j_duo", "j_card_sharp", "j_supernova", "j_green_joker", "j_ride_the_bus", "j_square", "j_jolly", "j_sly"})
    if "j_half" in live_keys and int(state.hand_size or 8) <= 8: scores["Pair"] += 3.5; scores["High Card"] += 3.0
    if "j_stuntman" in live_keys or (not plant and "j_baron" in live_keys and kings >= 7): scores["High Card"] += 4.0
    if "j_trio" in live_keys: scores["Three of a Kind"] += 4.0
    if max_rk >= 6 or tk_lv >= 2: scores["Three of a Kind"] += 4.0 * len(live_keys & {"j_zany", "j_wily"})
    if "j_family" in live_keys: scores["Four of a Kind"] += 6.0
    return max(cand_hands, key=lambda hk: (scores[hk], 1 if hk == "Pair" else 0)), dom_suit
def _next_slot_and_boss_key(state: GameState) -> Tuple[str, str]:
    if state.state_name == "SELECTING_HAND" and state.blind.key:
        return ("Boss", state.blind.key) if (state.blind.boss or state.blind.key not in ("bl_small", "bl_big")) else (("Big" if state.blind.key == "bl_big" else "Small"), "")
    bc = state.blind_choices or {}; boss_bc = bc.get("Boss") if isinstance(bc.get("Boss"), dict) else {}; boss_key = str(boss_bc.get("key") or "")
    if boss_bc and str(boss_bc.get("state") or "") in ("Defeated", "Skipped"): return "Small", ""
    for target_states in (("Select", "Current", ""), ("Upcoming",)):
        for slot in ("Small", "Big", "Boss"):
            if isinstance(entry := bc.get(slot), dict) and entry and str(entry.get("state") or "") in target_states: return slot, boss_key
    return (state.blind_on_deck if state.blind_on_deck in ("Small", "Big", "Boss") else "Small"), boss_key
def expected_joker_econ_per_round(j: JokerCard, state: GameState) -> float:
    """Declarative Stake 1-8 per-round dollar estimate (does NOT subtract Rental)."""
    if j.debuff or j.hidden: return 0.0
    eff = _resolve_copier_target(j, state.jokers) if j.key in ("j_blueprint", "j_brainstorm") else j
    if eff is None or eff.debuff or eff.hidden: return 0.0
    k, ab = eff.key, (eff.ability if isinstance(eff.ability, dict) else {})
    if k in _FIXED_ECON: return _FIXED_ECON[k]
    live = _live_jokers(state); has_burg, deck_n = any(o.key == "j_burglar" for o in live), max(1, len(state.full_deck))
    prob_mult = max(float(state.probabilities_normal or 1.0), float(2 ** sum(1 for o in live if o.key == "j_oops")))
    if k == "j_gift": return min(4.0, 0.5 * max(1, len(state.jokers) + len(state.consumables)))
    if k == "j_rocket": ex = ab.get("extra"); return float(ex.get("dollars", 1) if isinstance(ex, dict) else (ab.get("dollars", 1) or 1)) + 0.6 * max(0, 8 - int(state.ante))
    if k == "j_cloud_9": return float(sum(1 for c in state.full_deck if not c.hidden and not c.debuff and not c.is_stone and c.rank_id == 9)) if state.full_deck else 4.0
    if k == "j_satellite": lv_cnt = sum(1 for h in state.hands.values() if int(h.level) > 1); return float(lv_cnt) if lv_cnt > 0 else 0.5
    if k == "j_to_the_moon": cap = effective_interest_cap(state); return 0.0 if cap <= 0 else float(min(cap // 5, max(0, int(state.money)) // 5))
    if k in ("j_mail", "j_trading", "j_delayed_grat", "j_faceless"):
        if has_burg: return 0.0
        if k == "j_mail": return 2.8 if any(o.key in ("j_green_joker", "j_banner") for o in live) else 5.5
        if k == "j_trading": return 3.0
        if k == "j_delayed_grat": disc = max(0, int(state.base_discards or ((2 if int(state.stake) >= 5 else 3) + (1 if state.deck == "b_red" else 0)))); return 2.0 * disc * (0.35 if infer_primary_hand(state)[0] in ("Flush", "Straight", "Full House") else 0.65)
        faces = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.is_face()) if state.full_deck else 12
        return 3.5 if any(o.key == "j_pareidolia" for o in live) else min(4.0, 4.5 * (faces / deck_n))
    if k == "j_todo_list": return 3.5 if str(state.get_todo_hand() or "") in ("High Card", "Pair", "Two Pair", infer_primary_hand(state)[0], "") else 0.8
    if k in ("j_business", "j_reserved_parking"):
        faces = deck_n if any(o.key == "j_pareidolia" for o in live) else (sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.is_face()) if state.full_deck else 12)
        return min(6.0, (2.0 if k == "j_business" else 1.0) * min(1.0, 0.5 * prob_mult) * (faces / deck_n) * 5.0)
    if k == "j_rough_gem": dias = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.suit == "Diamonds") if state.full_deck else 13; return min(5.0, (dias / deck_n) * 5.0)
    if k == "j_ticket": gold = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.is_gold); return min(8.0, 1.2 * gold) if gold > 0 else (1.5 if any(o.key == "j_midas_mask" for o in live) else 0.0)
    if k == "j_midas_mask": return 2.5 if any(o.key == "j_ticket" for o in live) else 1.2
    if k == "j_chaos": return float(max(1, 4 - 2 * ("v_reroll_surplus" in state.vouchers) - 2 * ("v_reroll_glut" in state.vouchers)))
    if k == "j_hallucination": return min(1.0, 0.5 * prob_mult) * 2.4
    if k == "j_riff_raff": free = max(0, int(state.joker_slots) - len(state.jokers)); return 0.0 if free <= 0 else min(4.0, 1.5 * min(2, free))
    if k == "j_perkeo": return 7.5 if any(c.key in ("c_hermit", "c_temperance") for c in state.consumables) else (3.0 if state.consumables else 1.5)
    if k == "j_sixth_sense": return 2.0 if (not state.full_deck or any(not c.hidden and not c.debuff and c.rank_id == 6 for c in state.full_deck)) else 0.0
    if k == "j_vagabond": return 2.5 if int(state.money) <= 4 else 0.0
    return (0.0 if eff.eternal else 1.5) if k == "j_diet_cola" else 0.0
def net_expected_econ_per_round(state: GameState) -> float:
    """Net per-round econ: base blind cash (Red Stake $0 Small) + interest + jokers + Gold - $3*Rental."""
    slot, boss_key = _next_slot_and_boss_key(state); cap = effective_interest_cap(state)
    base_cash = (0.0 if int(state.stake) >= 2 else 3.0) if slot == "Small" else (4.0 if slot == "Big" else float(BLINDS.get(boss_key, {}).get("dollars", 5) or (8 if boss_key.startswith("bl_final_") else 5)))
    interest = 0.0 if (state.deck == "b_green" or cap <= 0 or int(state.money) < 5) else float(min(cap // 5, max(0, int(state.money)) // 5) * max(1 + sum(1 for j in _live_jokers(state) if j.key == "j_to_the_moon"), int(state.interest_amount or 1)))
    joker_cash = sum(expected_joker_econ_per_round(j, state) for j in state.jokers if j.key != "j_to_the_moon")
    gold_cnt = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.is_gold)
    gold_cash = 3.0 * gold_cnt * min(1.0, float(state.hand_size or 8) / max(1, len(state.full_deck))) * 0.75 * (1 + sum(1 for j in _live_jokers(state) if j.key == "j_mime")) if gold_cnt > 0 else 0.0
    return float(base_cash + interest + joker_cash + gold_cash - 3.0 * sum(1 for j in state.jokers if j.rental))
def _joker_base_scalars(j: JokerCard, state: Optional[GameState], prim_hand: str) -> Tuple[float, float, float]:
    k, ab = j.key, (j.ability if isinstance(j.ability, dict) else {}); ex = ab.get("extra"); ex_d = ex if isinstance(ex, dict) else {}
    jokers, deck, hands = (state.jokers, state.full_deck, state.hands) if state is not None else ((), (), {}); c, m, xm = 0.0, 0.0, 1.0
    if k == "j_stencil": xm = float(max(1, (int(state.joker_slots) - len(jokers)) + sum(1 for x in jokers if not x.hidden and x.key == "j_stencil"))) if state is not None else max(1.0, float(ab.get("x_mult") or ab.get("Xmult") or 1.0))
    elif k == "j_swashbuckler": m = float(sum(max(0, o.sell_cost) for o in jokers if not o.hidden and o is not j)) if state is not None else float(ab.get("mult") or 0.0)
    elif k == "j_supernova": m = float(int(hands[prim_hand].played) + 1) if (state is not None and prim_hand in hands) else float(max((int(h.played) for h in hands.values()), default=0) + 1)
    elif k == "j_fortune_teller": m = float(max(0, int(state.tarots_used))) if state is not None else float(ab.get("mult") or 0.0)
    elif k == "j_steel_joker": xm = max(1.0, 1.0 + 0.2 * (sum(1 for d in deck if not d.hidden and d.is_steel) if deck else float(ab.get("steel_tally") or 0.0)))
    elif k == "j_drivers_license": xm = 3.0 if ((sum(1 for d in deck if not d.hidden and d.enhancement != "none") if deck else int(ab.get("driver_tally") or 0)) >= 16) else 1.0
    elif k == "j_bull": c = float(ex if isinstance(ex, (int, float)) else 2.0) * max(0, int(state.money)) if state is not None else 0.0
    elif k == "j_bootstraps": m = float(ex_d.get("mult", 2) or 2) * (max(0, int(state.money)) // max(1, int(ex_d.get("dollars", 5) or 5))) if state is not None else 0.0
    elif k == "j_blue_joker": c = float(ex if isinstance(ex, (int, float)) else 2.0) * (len(state.remaining_deck) if (state is not None and state.remaining_deck) else (max(0, len(deck) - int(state.hand_size or 8)) if deck else 44))
    elif k == "j_stone": c = float(ex if isinstance(ex, (int, float)) else 25.0) * (sum(1 for d in deck if not d.hidden and d.is_stone) if deck else float(ab.get("stone_tally") or 0.0))
    elif k == "j_erosion" and state is not None and deck: m = float(ex if isinstance(ex, (int, float)) else 4.0) * max(0, int(state.starting_deck_size or 52) - len(deck))
    elif k == "j_abstract": m = float(ex if isinstance(ex, (int, float)) else 3.0) * (len(jokers) if state is not None else 1)
    elif k == "j_baseball": xm = float(ex if isinstance(ex, (int, float)) else 1.5) ** (sum(1 for o in jokers if o is not j and not o.hidden and int(o.rarity or 1) == 2) if state is not None else 0)
    elif k == "j_blackboard": base_xm, frac = float(ex if isinstance(ex, (int, float)) else 3.0), ((sum(1 for d in deck if not d.hidden and not d.is_stone and d.suit in ("Spades", "Clubs")) / max(1, len(deck))) if deck else 0.5); xm = base_xm if frac >= 0.48 else (1.0 + (base_xm - 1.0) * (frac ** 3))
    elif k == "j_card_sharp": blocked = state is not None and state.effective_blind_active() and state.blind.key in ("bl_needle", "bl_eye"); xm = float(ex_d.get("Xmult", 3.0) or 3.0) if ((prim_hand in ("High Card", "Pair", "Two Pair", "Flush") or (state is not None and prim_hand in hands and hands[prim_hand].played_this_round >= 1)) and not blocked) else 1.0
    elif k == "j_baron": kings = sum(1 for d in deck if not d.hidden and not d.debuff and not d.is_stone and d.rank_id == 13) if deck else 4; xm = float(ex if isinstance(ex, (int, float)) else 1.5) ** min(4.0, (kings / max(1, len(deck) or 52)) * max(1, (int(state.hand_size or 8) if state else 8) - 2))
    elif k == "j_shoot_the_moon": queens = sum(1 for d in deck if not d.hidden and not d.debuff and not d.is_stone and d.rank_id == 12) if deck else 4; m = 13.0 * min(4.0, (queens / max(1, len(deck) or 52)) * max(1, (int(state.hand_size or 8) if state else 8) - 2))
    elif k in _CHIP_DICT_JOKERS: c = float(ex_d.get("chips", 0.0) or 0.0)
    elif k == "j_stuntman": c = float(ex_d.get("chip_mod", 250.0) or 250.0)
    elif k == "j_banner": c = 0.0 if (state is not None and state.has_joker("j_burglar")) else float(ex if isinstance(ex, (int, float)) else 30.0) * (max(0, int(state.discards_left)) if (state is not None and state.state_name == "SELECTING_HAND") else (max(0, int(state.base_discards)) if (state is not None and int(state.base_discards or 0) > 0) else (2 if (state is not None and int(state.stake) >= 5) else 3)))
    elif k in _DIRECT_MULT: m = float(ab.get("mult") if ab.get("mult") is not None else (4.0 if k == "j_joker" else 0.0))
    elif k == "j_gros_michel": m = float(ex_d.get("mult", 15.0) or 15.0)
    elif k == "j_mystic_summit": m = float(ex_d.get("mult", 15.0) or 15.0) if (state is None or state.discards_left == 0 or state.has_joker("j_burglar")) else 5.0
    elif k == "j_half": m = float(ex_d.get("mult", 20.0) or 20.0) if prim_hand in ("High Card", "Pair", "Three of a Kind") else 0.0
    elif k == "j_misprint": m = 0.5 * (float(ex_d.get("min", 0.0) or 0.0) + float(ex_d.get("max", 23.0) or 23.0))
    elif k == "j_cavendish": xm = float(ex_d.get("Xmult", 3.0) or 3.0)
    elif k in HAND_LOCKED_XMULT: xm = float(ab.get("x_mult") or ab.get("Xmult") or (ex if isinstance(ex, (int, float)) else 0.0) or _HAND_LOCK_DEFAULTS[k]) if prim_hand in HAND_LOCKED_XMULT[k] else 1.0
    elif k in _SCALING_XMULT: xm = max(1.0, float(ab.get("x_mult") or ab.get("Xmult") or 1.0))
    elif k == "j_caino": xm = max(1.0, float(ab.get("caino_xmult") or ab.get("x_mult") or 1.0))
    elif k == "j_throwback": xm = max(1.0, float(ab.get("x_mult") or 1.0), 1.0 + 0.25 * (int(state.skips) if state else 0))
    elif k == "j_ramen": raw_r = ab.get("x_mult") if ab.get("x_mult") is not None else ab.get("Xmult", 2.0); xm = max(1.0, float(raw_r if raw_r is not None else 2.0))
    elif k == "j_acrobat": xm = float(ex if isinstance(ex, (int, float)) else 3.0) if (state is None or state.hands_left <= 1) else 1.5
    elif k == "j_loyalty_card": xm = float(ex_d.get("Xmult", 4.0) or 4.0) if ab.get("loyalty_remaining") == 0 else 1.0
    elif k == "j_seeing_double": xm = float(ex if isinstance(ex, (int, float)) else 2.0) if prim_hand != "High Card" else 1.0
    elif k == "j_flower_pot": xm = float(ex if isinstance(ex, (int, float)) else 3.0) if prim_hand in ("Two Pair", "Straight", "Full House") else 1.0
    elif k in _FIXED_CARD_XMULT: xm = _FIXED_CARD_XMULT[k]
    else:
        c, m, raw_x = float(ab.get("t_chips") or (ex_d.get("chips", 0.0) if k in ("j_scholar", "j_walkie_talkie") else 0.0)), float(ab.get("t_mult") or ab.get("mult") or ex_d.get("s_mult") or ex_d.get("mult") or 0.0), float(ab.get("x_mult") or ab.get("Xmult") or 1.0)
        xm = raw_x if raw_x >= 1.0 else 1.0
    return (c if math.isfinite(c) and c >= 0.0 else 0.0, m if math.isfinite(m) and m >= 0.0 else 0.0, xm if math.isfinite(xm) and xm >= 1.0 else 1.0)
def joker_live_scalars(j: JokerCard, state: Optional[GameState], prim_hand: str = "Pair") -> Tuple[float, float, float]:
    """Return `(chips, mult, xmult)` for `j`, safely breaking Blueprint/Brainstorm cycles."""
    if j.debuff or j.hidden: return (0.0, 0.0, 1.0)
    if j.key in ("j_blueprint", "j_brainstorm"):
        eff = _resolve_copier_target(j, state.jokers) if state is not None else None
        c, m, xm = _joker_base_scalars(eff, state, prim_hand) if eff is not None else (0.0, 0.0, 1.0)
    else: c, m, xm = _joker_base_scalars(j, state, prim_hand)
    if j.edition == "foil": c += 50.0
    elif j.edition == "holo": m += 10.0
    elif j.edition == "polychrome": xm *= 1.5
    return (c, m, xm)
