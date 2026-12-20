"""Canonical Balatro 1.0.1o Joker metadata, compatibility sets, and role tables.

Single source of truth shared across engine (`scorer.py`) and solvers
(`joker_order.py`, `deck_sim.py`, `hand_solver.py`, `shop_solver.py`,
`consumable_solver.py`). All keys strictly match `balatro_ai/sim/catalog_data.json`
(e.g. ``"j_selzer"`` and ``"j_ring_master"``).
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Tuple


# All 29 blueprint_compat = false jokers from Balatro 1.0.1o game.lua
# PLUS sell-self jokers (j_luchador, j_diet_cola) that Blueprint/Brainstorm cannot trigger.
BLUEPRINT_INCOMPATIBLE_KEYS: FrozenSet[str] = frozenset({
    "j_astronomer",
    "j_chaos",
    "j_chicot",
    "j_cloud_9",
    "j_credit_card",
    "j_delayed_grat",
    "j_diet_cola",
    "j_drunkard",
    "j_egg",
    "j_four_fingers",
    "j_gift",
    "j_golden",
    "j_invisible",
    "j_juggler",
    "j_luchador",
    "j_merry_andy",
    "j_midas_mask",
    "j_mr_bones",
    "j_oops",
    "j_pareidolia",
    "j_ring_master",
    "j_rocket",
    "j_satellite",
    "j_shortcut",
    "j_sixth_sense",
    "j_smeared",
    "j_splash",
    "j_to_the_moon",
    "j_trading",
    "j_troubadour",
    "j_turtle_bean",
})

RETRIGGER_JOKER_KEYS: FrozenSet[str] = frozenset({
    "j_hanging_chad",
    "j_sock_and_buskin",
    "j_mime",
    "j_hack",
    "j_selzer",
    "j_dusk",
})

# Stage-5 main-effect +Mult jokers (used for affine ordering in joker_order)
MULT_JOKER_KEYS: FrozenSet[str] = frozenset({
    "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
    "j_abstract", "j_swashbuckler", "j_fortune_teller",
    "j_gros_michel", "j_bootstraps", "j_erosion", "j_half",
    "j_mystic_summit", "j_misprint", "j_supernova", "j_ceremonial",
    "j_trousers", "j_ride_the_bus", "j_flash", "j_popcorn",
    "j_green_joker", "j_red_card",
})

# Stage-5 main-effect xMult jokers (used for affine ordering in joker_order)
XMULT_JOKER_KEYS: FrozenSet[str] = frozenset({
    "j_cavendish", "j_card_sharp", "j_acrobat",
    "j_blackboard", "j_steel_joker", "j_drivers_license",
    "j_seeing_double", "j_flower_pot", "j_stencil", "j_caino",
    "j_obelisk", "j_vampire", "j_hologram", "j_constellation",
    "j_throwback", "j_campfire", "j_ramen", "j_yorick",
    "j_glass", "j_lucky_cat", "j_hit_the_road", "j_madness",
    "j_loyalty_card", "j_duo", "j_trio", "j_family", "j_order", "j_tribe",
})

# Stage-3/4 card-triggered +Mult jokers
CARD_MULT_KEYS: FrozenSet[str] = frozenset({
    "j_smiley", "j_fibonacci", "j_even_steven", "j_scholar",
    "j_walkie_talkie", "j_onyx_agate", "j_greedy_joker",
    "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
    "j_shoot_the_moon", "j_raised_fist",
})

# Stage-3/4 card-triggered xMult jokers
CARD_HELD_XMULT_KEYS: FrozenSet[str] = frozenset({
    "j_triboulet", "j_photograph", "j_idol", "j_baron", "j_bloodstone", "j_ancient",
})

# Structural role classification for all 150 jokers in catalog_data.json
# ("chips" | "mult" | "xmult" | "retrigger" | "copier" | "econ" | "util")
JOKER_FUTURE_ROLES: Dict[str, Tuple[float, str]] = {
    "j_blueprint": (45.0, "copier"),
    "j_brainstorm": (42.0, "copier"),
    "j_hologram": (38.0, "xmult"),
    "j_constellation": (38.0, "xmult"),
    "j_card_sharp": (26.0, "xmult"),
    "j_blackboard": (24.0, "xmult"),
    "j_cavendish": (26.0, "xmult"),
    "j_duo": (18.0, "xmult"),
    "j_trio": (20.0, "xmult"),
    "j_family": (20.0, "xmult"),
    "j_order": (18.0, "xmult"),
    "j_tribe": (6.0, "xmult"),
    "j_photograph": (20.0, "xmult"),
    "j_hanging_chad": (26.0, "retrigger"),
    "j_sock_and_buskin": (18.0, "retrigger"),
    "j_mime": (22.0, "retrigger"),
    "j_hack": (20.0, "retrigger"),
    "j_dusk": (14.0, "retrigger"),
    "j_selzer": (16.0, "retrigger"),
    "j_baseball": (20.0, "xmult"),
    "j_acrobat": (22.0, "xmult"),
    "j_vampire": (22.0, "xmult"),
    "j_steel_joker": (20.0, "xmult"),
    "j_drivers_license": (22.0, "xmult"),
    "j_yorick": (45.0, "xmult"),
    "j_caino": (36.0, "xmult"),
    "j_triboulet": (40.0, "xmult"),
    "j_lucky_cat": (28.0, "xmult"),
    "j_campfire": (24.0, "xmult"),
    "j_glass": (24.0, "xmult"),
    "j_ancient": (20.0, "xmult"),
    "j_seeing_double": (18.0, "xmult"),
    "j_baron": (18.0, "xmult"),
    "j_obelisk": (16.0, "xmult"),
    "j_throwback": (14.0, "xmult"),
    "j_bloodstone": (16.0, "xmult"),
    "j_madness": (10.0, "xmult"),
    "j_flower_pot": (18.0, "xmult"),
    "j_ramen": (8.0, "xmult"),
    "j_stencil": (14.0, "xmult"),
    "j_green_joker": (32.0, "mult"),
    "j_ride_the_bus": (30.0, "mult"),
    "j_trousers": (26.0, "mult"),
    "j_supernova": (24.0, "mult"),
    "j_red_card": (26.0, "mult"),
    "j_fortune_teller": (22.0, "mult"),
    "j_flash": (20.0, "mult"),
    "j_bootstraps": (28.0, "mult"),
    "j_shoot_the_moon": (24.0, "mult"),
    "j_swashbuckler": (18.0, "mult"),
    "j_smiley": (16.0, "mult"),
    "j_mystic_summit": (16.0, "mult"),
    "j_erosion": (16.0, "mult"),
    "j_even_steven": (14.0, "mult"),
    "j_onyx_agate": (16.0, "mult"),
    "j_ceremonial": (16.0, "mult"),
    "j_joker": (8.0, "mult"),
    "j_greedy_joker": (10.0, "mult"),
    "j_lusty_joker": (10.0, "mult"),
    "j_wrathful_joker": (10.0, "mult"),
    "j_gluttenous_joker": (10.0, "mult"),
    "j_crazy": (10.0, "mult"),
    "j_droll": (10.0, "mult"),
    "j_walkie_talkie": (12.0, "mult"),
    "j_jolly": (12.0, "mult"),
    "j_zany": (10.0, "mult"),
    "j_mad": (10.0, "mult"),
    "j_misprint": (8.0, "mult"),
    "j_bull": (30.0, "chips"),
    "j_square": (24.0, "chips"),
    "j_wee": (28.0, "chips"),
    "j_hiker": (26.0, "chips"),
    "j_runner": (20.0, "chips"),
    "j_stuntman": (22.0, "chips"),
    "j_arrowhead": (20.0, "chips"),
    "j_scary_face": (18.0, "chips"),
    "j_castle": (18.0, "chips"),
    "j_blue_joker": (16.0, "chips"),
    "j_stone": (16.0, "chips"),
    "j_odd_todd": (14.0, "chips"),
    "j_sly": (10.0, "chips"),
    "j_wily": (10.0, "chips"),
    "j_clever": (10.0, "chips"),
    "j_crafty": (10.0, "chips"),
    "j_devious": (10.0, "chips"),
    "j_burnt": (36.0, "util"),
    "j_burglar": (32.0, "util"),
    "j_certificate": (14.0, "util"),
    "j_dna": (30.0, "util"),
    "j_vagabond": (26.0, "util"),
    "j_marble": (20.0, "util"),
    "j_invisible": (24.0, "util"),
    "j_chicot": (34.0, "util"),
    "j_shortcut": (16.0, "util"),
    "j_smeared": (14.0, "util"),
    "j_diet_cola": (14.0, "util"),
    "j_luchador": (12.0, "util"),
    "j_loyalty_card": (4.0, "util"),
    "j_mr_bones": (12.0, "util"),
    "j_splash": (12.0, "util"),
    "j_oops": (12.0, "util"),
    "j_four_fingers": (12.0, "util"),
    "j_pareidolia": (10.0, "util"),
    "j_space": (16.0, "util"),
    "j_sixth_sense": (10.0, "util"),
    "j_superposition": (-8.0, "util"),
    "j_turtle_bean": (12.0, "util"),
    "j_juggler": (10.0, "util"),
    "j_drunkard": (10.0, "util"),
    "j_ring_master": (8.0, "util"),
    "j_merry_andy": (6.0, "util"),
    "j_mail": (36.0, "econ"),
    "j_rocket": (34.0, "econ"),
    "j_golden": (26.0, "econ"),
    "j_cloud_9": (26.0, "econ"),
    "j_trading": (28.0, "econ"),
    "j_satellite": (24.0, "econ"),
    "j_ticket": (22.0, "econ"),
    "j_midas_mask": (18.0, "econ"),
    "j_egg": (16.0, "econ"),
    "j_gift": (10.0, "econ"),
    "j_to_the_moon": (20.0, "econ"),
    "j_reserved_parking": (16.0, "econ"),
    "j_todo_list": (20.0, "econ"),
    "j_business": (18.0, "econ"),
    "j_cartomancer": (24.0, "econ"),
    "j_riff_raff": (22.0, "econ"),
    "j_perkeo": (38.0, "econ"),
    "j_chaos": (12.0, "econ"),
    "j_astronomer": (16.0, "econ"),
    "j_hallucination": (14.0, "econ"),
    "j_delayed_grat": (6.0, "econ"),
    "j_faceless": (8.0, "econ"),
    "j_rough_gem": (10.0, "econ"),
    "j_matador": (6.0, "econ"),
    "j_abstract": (14.0, "mult"),
    "j_half": (14.0, "mult"),
    "j_gros_michel": (16.0, "mult"),
    "j_popcorn": (12.0, "mult"),
    "j_ice_cream": (10.0, "chips"),
    "j_banner": (10.0, "chips"),
    "j_scholar": (12.0, "chips"),
    "j_raised_fist": (12.0, "mult"),
    "j_fibonacci": (16.0, "mult"),
    "j_credit_card": (-30.0, "econ"),
    "j_idol": (-15.0, "xmult"),
    "j_troubadour": (-18.0, "util"),
    "j_hit_the_road": (-12.0, "xmult"),
    "j_seance": (-15.0, "util"),
    "j_8_ball": (-12.0, "util"),
}

ROLE_XMULT_KEYS: Tuple[str, ...] = tuple(
    k for k, (_, r) in JOKER_FUTURE_ROLES.items() if r in ("xmult", "copier")
)
ROLE_MULT_KEYS: Tuple[str, ...] = tuple(
    k for k, (_, r) in JOKER_FUTURE_ROLES.items() if r == "mult"
)

SCALING_JOKER_KEYS: FrozenSet[str] = frozenset({
    "j_green_joker", "j_ride_the_bus", "j_trousers", "j_red_card", "j_flash",
    "j_square", "j_runner", "j_wee", "j_castle", "j_constellation", "j_hologram",
    "j_vampire", "j_obelisk", "j_lucky_cat", "j_glass", "j_rocket", "j_hiker",
    "j_caino", "j_yorick", "j_supernova", "j_fortune_teller", "j_steel_joker",
    "j_drivers_license",
})

SCALING_XMULT_CHECK_KEYS: FrozenSet[str] = frozenset({
    "j_hologram", "j_constellation", "j_vampire", "j_lucky_cat",
    "j_glass", "j_obelisk", "j_yorick", "j_caino", "j_campfire",
    "j_ramen", "j_throwback", "j_hit_the_road", "j_steel_joker",
    "j_drivers_license", "j_stencil",
})

HAND_LOCKED_XMULT: Dict[str, Tuple[str, ...]] = {
    "j_duo": ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five"),
    "j_trio": ("Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five"),
    "j_family": ("Four of a Kind", "Five of a Kind", "Flush Five"),
    "j_order": ("Straight", "Straight Flush"),
    "j_tribe": ("Flush", "Straight Flush", "Flush House", "Flush Five"),
}

HAND_SIZE_DELTA: Dict[str, int] = {
    "j_stuntman": -2,
    "j_juggler": 1,
    "j_troubadour": 2,
    "j_merry_andy": -1,
}

SLOW_SCALING_ROLES: FrozenSet[str] = frozenset({
    "j_green_joker", "j_ride_the_bus", "j_trousers", "j_square", "j_runner",
    "j_wee", "j_red_card", "j_flash", "j_castle", "j_hiker", "j_rocket", "j_egg",
})

MID_SCALING_ROLES: FrozenSet[str] = frozenset({
    "j_constellation", "j_hologram", "j_vampire", "j_lucky_cat",
})

SCALING_COND_XMULT: FrozenSet[str] = frozenset({
    "j_steel_joker", "j_drivers_license", "j_campfire", "j_constellation",
    "j_hologram", "j_glass", "j_baron", "j_obelisk", "j_throwback",
    "j_lucky_cat", "j_caino", "j_yorick", "j_hit_the_road",
})

WEAK_SOLO_XMULT_KEYS: FrozenSet[str] = frozenset({
    "j_acrobat", "j_dusk", "j_seeing_double", "j_flower_pot",
})

SCALING_XMULT_THRESHOLD_KEYS: FrozenSet[str] = frozenset({
    "j_constellation", "j_hologram", "j_vampire", "j_lucky_cat", "j_glass",
    "j_obelisk", "j_campfire", "j_yorick", "j_caino", "j_madness",
    "j_hit_the_road", "j_throwback",
})

COPIER_PRIORITY: Dict[str, int] = {
    "j_card_sharp": 100,
    "j_blackboard": 96,
    "j_cavendish": 95,
    "j_triboulet": 95,
    "j_yorick": 93,
    "j_caino": 92,
    "j_constellation": 90,
    "j_hologram": 90,
    "j_vampire": 89,
    "j_obelisk": 89,
    "j_lucky_cat": 89,
    "j_glass": 89,
    "j_madness": 89,
    "j_campfire": 88,
    "j_photograph": 88,
    "j_baron": 88,
    "j_idol": 87,
    "j_ancient": 86,
    "j_drivers_license": 86,
    "j_family": 86,
    "j_trio": 85,
    "j_order": 85,
    "j_bloodstone": 85,
    "j_tribe": 84,
    "j_duo": 84,
    "j_seeing_double": 83,
    "j_flower_pot": 83,
    "j_stencil": 83,
    "j_steel_joker": 82,
    "j_throwback": 82,
    "j_ramen": 81,
    "j_baseball": 80,
    "j_acrobat": 78,
    "j_dusk": 77,
    "j_hanging_chad": 76,
    "j_sock_and_buskin": 75,
    "j_hack": 74,
    "j_mime": 74,
    "j_selzer": 73,
    "j_stuntman": 72,
    "j_arrowhead": 70,
}

# Pure econ jokers with no direct combat score
PASSIVE_ECON_KEYS: FrozenSet[str] = frozenset({
    "j_egg", "j_rocket", "j_golden", "j_cloud_9", "j_satellite", "j_to_the_moon",
    "j_delayed_grat", "j_mail", "j_faceless", "j_todo_list", "j_gift", "j_trading",
    "j_sixth_sense", "j_reserved_parking", "j_business", "j_ticket", "j_rough_gem",
    "j_midas_mask",
})

ROUND_END_ECON_KEYS: FrozenSet[str] = frozenset({
    "j_to_the_moon", "j_rocket", "j_golden", "j_cloud_9",
    "j_satellite", "j_delayed_grat", "j_egg",
})

TIER1_ECON_KEEP_KEYS: FrozenSet[str] = frozenset({
    "j_mail", "j_rocket", "j_to_the_moon", "j_golden", "j_cloud_9",
    "j_trading", "j_business", "j_reserved_parking", "j_egg", "j_chaos",
    "j_cartomancer",
})

LATE_ECON_FODDER_KEYS: FrozenSet[str] = frozenset({
    "j_egg", "j_gift", "j_golden", "j_cloud_9", "j_rocket", "j_satellite",
    "j_to_the_moon", "j_mail", "j_business", "j_reserved_parking", "j_chaos",
    "j_trading",
})

# Excludes j_rocket because Rocket only scales on Boss Blind defeat
ROUND_SCALER_JOKER_KEYS: FrozenSet[str] = frozenset({
    "j_green_joker", "j_ride_the_bus", "j_square", "j_trousers", "j_runner",
    "j_wee", "j_burnt", "j_dna", "j_vagabond", "j_perkeo", "j_trading",
    "j_egg", "j_gift", "j_certificate", "j_marble", "j_cartomancer", "j_riff_raff",
})

EXPIRING_FOOD_KEYS: FrozenSet[str] = frozenset({
    "j_ice_cream", "j_popcorn", "j_gros_michel", "j_selzer", "j_turtle_bean",
})

CRIMSON_ZERO_SCORING_KEYS: FrozenSet[str] = frozenset({
    "j_egg", "j_rocket", "j_golden", "j_cloud_9", "j_satellite", "j_to_the_moon",
    "j_delayed_grat", "j_mail", "j_faceless", "j_todo_list", "j_gift", "j_trading",
    "j_sixth_sense", "j_reserved_parking", "j_business", "j_ticket", "j_rough_gem",
    "j_midas_mask", "j_chaos", "j_riff_raff", "j_credit_card", "j_juggler", "j_drunkard",
    "j_troubadour", "j_burglar", "j_ring_master", "j_certificate", "j_dna", "j_burnt",
    "j_space", "j_cartomancer", "j_hallucination", "j_vagabond", "j_perkeo", "j_chicot",
    "j_luchador", "j_mr_bones", "j_diet_cola", "j_invisible", "j_pareidolia", "j_shortcut",
    "j_four_fingers", "j_smeared", "j_splash", "j_oops", "j_8_ball", "j_seance",
    "j_matador",
})

NON_SCORING_EARLY_JOKERS: FrozenSet[str] = frozenset({
    "j_golden", "j_mail", "j_reserved_parking", "j_todo_list", "j_egg", "j_rocket",
    "j_credit_card", "j_chaos", "j_delayed_grat", "j_trading", "j_sixth_sense",
    "j_faceless", "j_business", "j_cloud_9", "j_satellite", "j_to_the_moon", "j_gift",
})

EPHEMERAL_OR_JUNK_JOKERS: FrozenSet[str] = frozenset({
    "j_ice_cream", "j_popcorn", "j_gros_michel", "j_selzer", "j_turtle_bean",
    "j_egg", "j_diet_cola", "j_riff_raff", "j_8_ball", "j_seance",
    "j_splash", "j_superposition", "j_credit_card", "j_joker", "j_chaos",
    "j_drunkard", "j_juggler",
})

HIGH_VALUE_COPY_JOKERS: FrozenSet[str] = frozenset({
    "j_blueprint", "j_brainstorm", "j_hologram", "j_constellation",
    "j_card_sharp", "j_blackboard", "j_cavendish", "j_duo", "j_tribe",
    "j_yorick", "j_caino", "j_triboulet", "j_perkeo",
})
