"""Deterministic 20-dimensional objective semantic flags for all 150 Balatro Jokers.

Gives `BalatroShopTransformer` zero-shot generalization across Rare/Uncommon carries,
scaling archetypes, retrigger engines, and deck/hand synergies on first sighting.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from balatro_ai.sim.catalog import JOKERS

JOKER_SEM_NAMES: Tuple[str, ...] = (
    "is_chips",
    "is_mult",
    "is_xmult",
    "is_scaling",
    "is_decaying",
    "is_retrigger",
    "is_copier",
    "is_econ",
    "is_consumable_gen",
    "is_utility",
    "syn_face",
    "syn_suit",
    "syn_enhancement_deck",
    "syn_planet_tarot",
    "aff_pair_high",
    "aff_oak",
    "aff_straight",
    "aff_flush",
    "needs_discard_or_hand",
    "is_scored_card_trigger",
)
JOKER_SEM_DIM: int = len(JOKER_SEM_NAMES)

_SEM_SETS: Tuple[frozenset[str], ...] = (
    # 0: is_chips
    frozenset({
        "j_arrowhead", "j_banner", "j_blue_joker", "j_bull", "j_castle",
        "j_clever", "j_crafty", "j_devious", "j_hiker", "j_ice_cream",
        "j_odd_todd", "j_runner", "j_scary_face", "j_scholar", "j_sly",
        "j_square", "j_stone", "j_stuntman", "j_walkie_talkie", "j_wee",
        "j_wily",
    }),
    # 1: is_mult
    frozenset({
        "j_abstract", "j_bootstraps", "j_ceremonial", "j_crazy", "j_droll",
        "j_erosion", "j_even_steven", "j_fibonacci", "j_flash", "j_fortune_teller",
        "j_gluttenous_joker", "j_greedy_joker", "j_green_joker", "j_gros_michel",
        "j_half", "j_joker", "j_jolly", "j_lusty_joker", "j_mad", "j_misprint",
        "j_mystic_summit", "j_onyx_agate", "j_popcorn", "j_raised_fist",
        "j_red_card", "j_ride_the_bus", "j_scholar", "j_shoot_the_moon",
        "j_smiley", "j_supernova", "j_swashbuckler", "j_trousers",
        "j_walkie_talkie", "j_wrathful_joker", "j_zany",
    }),
    # 2: is_xmult
    frozenset({
        "j_acrobat", "j_ancient", "j_baron", "j_baseball", "j_blackboard",
        "j_bloodstone", "j_caino", "j_campfire", "j_card_sharp", "j_cavendish",
        "j_constellation", "j_drivers_license", "j_duo", "j_family",
        "j_flower_pot", "j_glass", "j_hit_the_road", "j_hologram", "j_idol",
        "j_loyalty_card", "j_lucky_cat", "j_madness", "j_obelisk", "j_order",
        "j_photograph", "j_ramen", "j_seeing_double", "j_steel_joker",
        "j_stencil", "j_throwback", "j_tribe", "j_triboulet", "j_trio",
        "j_vampire", "j_yorick",
    }),
    # 3: is_scaling
    frozenset({
        "j_abstract", "j_blue_joker", "j_bootstraps", "j_bull", "j_burnt",
        "j_caino", "j_campfire", "j_castle", "j_ceremonial", "j_cloud_9",
        "j_constellation", "j_drivers_license", "j_egg", "j_erosion",
        "j_flash", "j_fortune_teller", "j_gift", "j_glass", "j_green_joker",
        "j_hiker", "j_hit_the_road", "j_hologram", "j_lucky_cat", "j_madness",
        "j_marble", "j_obelisk", "j_perkeo", "j_red_card", "j_ride_the_bus",
        "j_rocket", "j_runner", "j_satellite", "j_space", "j_square",
        "j_steel_joker", "j_stone", "j_supernova", "j_swashbuckler",
        "j_throwback", "j_trousers", "j_vampire", "j_wee", "j_yorick",
    }),
    # 4: is_decaying
    frozenset({
        "j_gros_michel", "j_ice_cream", "j_invisible", "j_mr_bones",
        "j_popcorn", "j_ramen", "j_selzer", "j_turtle_bean",
    }),
    # 5: is_retrigger
    frozenset({
        "j_dusk", "j_hack", "j_hanging_chad", "j_mime", "j_selzer",
        "j_sock_and_buskin",
    }),
    # 6: is_copier
    frozenset({
        "j_blueprint", "j_brainstorm", "j_dna", "j_invisible",
    }),
    # 7: is_econ
    frozenset({
        "j_astronomer", "j_business", "j_chaos", "j_cloud_9", "j_credit_card",
        "j_delayed_grat", "j_diet_cola", "j_egg", "j_faceless", "j_gift",
        "j_golden", "j_mail", "j_matador", "j_midas_mask", "j_reserved_parking",
        "j_riff_raff", "j_rocket", "j_rough_gem", "j_satellite", "j_ticket",
        "j_to_the_moon", "j_todo_list", "j_trading",
    }),
    # 8: is_consumable_gen
    frozenset({
        "j_8_ball", "j_cartomancer", "j_hallucination", "j_perkeo",
        "j_seance", "j_sixth_sense", "j_superposition", "j_vagabond",
    }),
    # 9: is_utility
    frozenset({
        "j_astronomer", "j_burglar", "j_certificate", "j_chaos", "j_chicot",
        "j_credit_card", "j_diet_cola", "j_drunkard", "j_four_fingers",
        "j_juggler", "j_luchador", "j_marble", "j_merry_andy", "j_midas_mask",
        "j_mr_bones", "j_oops", "j_pareidolia", "j_riff_raff", "j_ring_master",
        "j_shortcut", "j_sixth_sense", "j_smeared", "j_splash", "j_trading",
        "j_troubadour", "j_turtle_bean",
    }),
    # 10: syn_face
    frozenset({
        "j_baron", "j_business", "j_caino", "j_faceless", "j_midas_mask",
        "j_pareidolia", "j_photograph", "j_reserved_parking", "j_scary_face",
        "j_shoot_the_moon", "j_smiley", "j_sock_and_buskin", "j_triboulet",
    }),
    # 11: syn_suit
    frozenset({
        "j_ancient", "j_arrowhead", "j_blackboard", "j_bloodstone", "j_castle",
        "j_flower_pot", "j_gluttenous_joker", "j_greedy_joker", "j_idol",
        "j_lusty_joker", "j_onyx_agate", "j_rough_gem", "j_seeing_double",
        "j_smeared", "j_wrathful_joker",
    }),
    # 12: syn_enhancement_deck
    frozenset({
        "j_blue_joker", "j_certificate", "j_dna", "j_drivers_license",
        "j_erosion", "j_glass", "j_hiker", "j_hologram", "j_lucky_cat",
        "j_marble", "j_midas_mask", "j_mime", "j_steel_joker", "j_stone",
        "j_ticket", "j_trading", "j_vampire",
    }),
    # 13: syn_planet_tarot
    frozenset({
        "j_8_ball", "j_astronomer", "j_burnt", "j_cartomancer", "j_constellation",
        "j_fortune_teller", "j_hallucination", "j_perkeo", "j_satellite",
        "j_space", "j_superposition", "j_vagabond",
    }),
    # 14: aff_pair_high
    frozenset({
        "j_burglar", "j_burnt", "j_card_sharp", "j_clever", "j_duo",
        "j_green_joker", "j_half", "j_jolly", "j_mad", "j_mime", "j_obelisk",
        "j_ride_the_bus", "j_sly", "j_square", "j_supernova", "j_trousers",
    }),
    # 15: aff_oak
    frozenset({
        "j_baron", "j_dna", "j_family", "j_idol", "j_raised_fist",
        "j_shoot_the_moon", "j_triboulet", "j_trio", "j_wee", "j_wily",
        "j_zany",
    }),
    # 16: aff_straight
    frozenset({
        "j_crazy", "j_devious", "j_four_fingers", "j_order", "j_runner",
        "j_shortcut", "j_superposition",
    }),
    # 17: aff_flush
    frozenset({
        "j_ancient", "j_bloodstone", "j_crafty", "j_droll", "j_four_fingers",
        "j_rough_gem", "j_seance", "j_smeared", "j_tribe",
    }),
    # 18: needs_discard_or_hand
    frozenset({
        "j_acrobat", "j_banner", "j_blackboard", "j_burnt", "j_castle",
        "j_delayed_grat", "j_drunkard", "j_dusk", "j_faceless", "j_green_joker",
        "j_hit_the_road", "j_loyalty_card", "j_mail", "j_merry_andy",
        "j_mystic_summit", "j_ramen", "j_trading", "j_yorick",
    }),
    # 19: is_scored_card_trigger
    frozenset({
        "j_8_ball", "j_ancient", "j_arrowhead", "j_bloodstone", "j_business",
        "j_dusk", "j_even_steven", "j_fibonacci", "j_gluttenous_joker",
        "j_greedy_joker", "j_hack", "j_hanging_chad", "j_hiker", "j_idol",
        "j_lusty_joker", "j_midas_mask", "j_odd_todd", "j_onyx_agate",
        "j_photograph", "j_rough_gem", "j_scary_face", "j_scholar", "j_selzer",
        "j_smiley", "j_sock_and_buskin", "j_ticket", "j_triboulet",
        "j_walkie_talkie", "j_wee", "j_wrathful_joker",
    }),
)

assert len(_SEM_SETS) == JOKER_SEM_DIM

JOKER_SEM_TABLE: Dict[str, np.ndarray] = {}
for _k in JOKERS:
    _vec = np.zeros(JOKER_SEM_DIM, dtype=np.float32)
    for _col, _keys in enumerate(_SEM_SETS):
        if _k in _keys:
            _vec[_col] = 1.0
    JOKER_SEM_TABLE[_k] = _vec

_ZERO_SEM: np.ndarray = np.zeros(JOKER_SEM_DIM, dtype=np.float32)


def joker_semantic_vec(key: str) -> np.ndarray:
    """Return 20-dim binary semantic vector for a Joker key (zeros for non-Jokers)."""
    return JOKER_SEM_TABLE.get(key, _ZERO_SEM)
