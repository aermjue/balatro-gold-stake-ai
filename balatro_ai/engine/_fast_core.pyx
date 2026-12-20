# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: nonecheck=False
"""Cython-compiled fast Balatro 1.0.1o poker evaluator, 150-joker scorer, and CRN blind trajectory kernel."""

from cpython.dict cimport PyDict_Check, PyDict_GetItem
from cpython.float cimport PyFloat_AS_DOUBLE, PyFloat_Check
from cpython.long cimport PyLong_AsDouble, PyLong_AsLong, PyLong_Check
from cpython.object cimport Py_TYPE
from cpython.ref cimport PyObject
from libc.math cimport floor, ldexp, log, log1p, pow, sqrt
from libc.stdlib cimport free, malloc
from libc.string cimport memset

cdef extern from "Python.h":
    PyObject** _PyObject_GetDictPtr(PyObject* obj)
    PyObject* PyDict_GetItem_Raw "PyDict_GetItem"(PyObject* mp, PyObject* key)
    Py_ssize_t PyDict_Size_Raw "PyDict_Size"(PyObject* mp)
    int PyDict_CheckExact_Raw "PyDict_CheckExact"(PyObject* p)
    int PyDict_Check_Raw "PyDict_Check"(PyObject* p)
    int PyFloat_Check_Raw "PyFloat_Check"(PyObject* p)
    double PyFloat_AS_DOUBLE_Raw "PyFloat_AS_DOUBLE"(PyObject* p)
    int PyLong_Check_Raw "PyLong_Check"(PyObject* p)
    long PyLong_AsLong_Raw "PyLong_AsLong"(PyObject* p)
    double PyLong_AsDouble_Raw "PyLong_AsDouble"(PyObject* p)
    int PyObject_IsTrue(PyObject* p)
    int PyList_CheckExact_Raw "PyList_CheckExact"(PyObject* p)
    PyObject* PyList_GET_ITEM_Raw "PyList_GET_ITEM"(PyObject* p, Py_ssize_t pos)

import copy as _py_copy

from balatro_ai.engine.cards import (
    BlindInfo,
    GameState,
    HAND_ORDER,
    HandInfo,
    JokerCard,
    PlayingCard,
    RANK_BASE_CHIPS,
    RANK_TO_ID,
    SUITS,
)
from balatro_ai.engine.joker_metadata import (
    BLUEPRINT_INCOMPATIBLE_KEYS,
    CARD_HELD_XMULT_KEYS,
    CARD_MULT_KEYS,
    MULT_JOKER_KEYS,
    NON_SCORING_EARLY_JOKERS,
    RETRIGGER_JOKER_KEYS,
    XMULT_JOKER_KEYS,
)


DEF FAST_CORE_VERSION_VAL = 2
FAST_CORE_VERSION: int = FAST_CORE_VERSION_VAL

DEF MAX_STACK_CARDS = 32
DEF MAX_STACK_HELD = 64
DEF MAX_STACK_JOKERS = 64
DEF MAX_DECK_CARDS = 256

# Poker Hand IDs (exact HAND_ORDER indices 0..11)
DEF HAND_FLUSH_FIVE = 0
DEF HAND_FLUSH_HOUSE = 1
DEF HAND_FIVE_KIND = 2
DEF HAND_STRAIGHT_FLUSH = 3
DEF HAND_FOUR_KIND = 4
DEF HAND_FULL_HOUSE = 5
DEF HAND_FLUSH = 6
DEF HAND_STRAIGHT = 7
DEF HAND_THREE_KIND = 8
DEF HAND_TWO_PAIR = 9
DEF HAND_PAIR = 10
DEF HAND_HIGH_CARD = 11

# Suits
DEF SUIT_NONE = 0
DEF SUIT_SPADES = 1
DEF SUIT_HEARTS = 2
DEF SUIT_CLUBS = 3
DEF SUIT_DIAMONDS = 4

# Enhancements
DEF ENH_NONE = 0
DEF ENH_BONUS = 1
DEF ENH_MULT = 2
DEF ENH_WILD = 3
DEF ENH_GLASS = 4
DEF ENH_STEEL = 5
DEF ENH_STONE = 6
DEF ENH_GOLD = 7
DEF ENH_LUCKY = 8

# Editions
DEF ED_NONE = 0
DEF ED_FOIL = 1
DEF ED_HOLO = 2
DEF ED_POLY = 3
DEF ED_NEG = 4

# Seals
DEF SEAL_NONE = 0
DEF SEAL_GOLD = 1
DEF SEAL_RED = 2
DEF SEAL_BLUE = 3
DEF SEAL_PURPLE = 4

# Decks
DEF DECK_OTHER = 0
DEF DECK_PLASMA = 1
DEF DECK_CHECKERED = 2
DEF DECK_YELLOW = 3
DEF DECK_RED = 4
DEF DECK_BLUE = 5
DEF DECK_ABANDONED = 6
DEF DECK_GREEN = 7
DEF DECK_BLACK = 8

# RNG Modes
DEF RNG_EXP = 0
DEF RNG_MIN = 1
DEF RNG_MAX = 2

# Blinds
DEF BL_NONE = 0
DEF BL_SMALL = 1
DEF BL_BIG = 2
DEF BL_OX = 3
DEF BL_HOOK = 4
DEF BL_MOUTH = 5
DEF BL_FISH = 6
DEF BL_CLUB = 7
DEF BL_MANACLE = 8
DEF BL_TOOTH = 9
DEF BL_WALL = 10
DEF BL_HOUSE = 11
DEF BL_MARK = 12
DEF BL_FINAL_BELL = 13
DEF BL_WHEEL = 14
DEF BL_ARM = 15
DEF BL_PSYCHIC = 16
DEF BL_GOAD = 17
DEF BL_WATER = 18
DEF BL_EYE = 19
DEF BL_PLANT = 20
DEF BL_NEEDLE = 21
DEF BL_HEAD = 22
DEF BL_FINAL_LEAF = 23
DEF BL_FINAL_VESSEL = 24
DEF BL_WINDOW = 25
DEF BL_SERPENT = 26
DEF BL_PILLAR = 27
DEF BL_FLINT = 28
DEF BL_FINAL_ACORN = 29
DEF BL_FINAL_HEART = 30

# All 150 Jokers
DEF JK_UNKNOWN = 0
DEF JK_8_BALL = 1
DEF JK_ABSTRACT = 2
DEF JK_ACROBAT = 3
DEF JK_ANCIENT = 4
DEF JK_ARROWHEAD = 5
DEF JK_ASTRONOMER = 6
DEF JK_BANNER = 7
DEF JK_BARON = 8
DEF JK_BASEBALL = 9
DEF JK_BLACKBOARD = 10
DEF JK_BLOODSTONE = 11
DEF JK_BLUE_JOKER = 12
DEF JK_BLUEPRINT = 13
DEF JK_BOOTSTRAPS = 14
DEF JK_BRAINSTORM = 15
DEF JK_BULL = 16
DEF JK_BURGLAR = 17
DEF JK_BURNT = 18
DEF JK_BUSINESS = 19
DEF JK_CAINO = 20
DEF JK_CAMPFIRE = 21
DEF JK_CARD_SHARP = 22
DEF JK_CARTOMANCER = 23
DEF JK_CASTLE = 24
DEF JK_CAVENDISH = 25
DEF JK_CEREMONIAL = 26
DEF JK_CERTIFICATE = 27
DEF JK_CHAOS = 28
DEF JK_CHICOT = 29
DEF JK_CLEVER = 30
DEF JK_CLOUD_9 = 31
DEF JK_CONSTELLATION = 32
DEF JK_CRAFTY = 33
DEF JK_CRAZY = 34
DEF JK_CREDIT_CARD = 35
DEF JK_DELAYED_GRAT = 36
DEF JK_DEVIOUS = 37
DEF JK_DIET_COLA = 38
DEF JK_DNA = 39
DEF JK_DRIVERS_LICENSE = 40
DEF JK_DROLL = 41
DEF JK_DRUNKARD = 42
DEF JK_DUO = 43
DEF JK_DUSK = 44
DEF JK_EGG = 45
DEF JK_EROSION = 46
DEF JK_EVEN_STEVEN = 47
DEF JK_FACELESS = 48
DEF JK_FAMILY = 49
DEF JK_FIBONACCI = 50
DEF JK_FLASH = 51
DEF JK_FLOWER_POT = 52
DEF JK_FORTUNE_TELLER = 53
DEF JK_FOUR_FINGERS = 54
DEF JK_GIFT = 55
DEF JK_GLASS = 56
DEF JK_GLUTTENOUS_JOKER = 57
DEF JK_GOLDEN = 58
DEF JK_GREEDY_JOKER = 59
DEF JK_GREEN_JOKER = 60
DEF JK_GROS_MICHEL = 61
DEF JK_HACK = 62
DEF JK_HALF = 63
DEF JK_HALLUCINATION = 64
DEF JK_HANGING_CHAD = 65
DEF JK_HIKER = 66
DEF JK_HIT_THE_ROAD = 67
DEF JK_HOLOGRAM = 68
DEF JK_ICE_CREAM = 69
DEF JK_IDOL = 70
DEF JK_INVISIBLE = 71
DEF JK_JOKER = 72
DEF JK_JOLLY = 73
DEF JK_JUGGLER = 74
DEF JK_LOYALTY_CARD = 75
DEF JK_LUCHADOR = 76
DEF JK_LUCKY_CAT = 77
DEF JK_LUSTY_JOKER = 78
DEF JK_MAD = 79
DEF JK_MADNESS = 80
DEF JK_MAIL = 81
DEF JK_MARBLE = 82
DEF JK_MATADOR = 83
DEF JK_MERRY_ANDY = 84
DEF JK_MIDAS_MASK = 85
DEF JK_MIME = 86
DEF JK_MISPRINT = 87
DEF JK_MR_BONES = 88
DEF JK_MYSTIC_SUMMIT = 89
DEF JK_OBELISK = 90
DEF JK_ODD_TODD = 91
DEF JK_ONYX_AGATE = 92
DEF JK_OOPS = 93
DEF JK_ORDER = 94
DEF JK_PAREIDOLIA = 95
DEF JK_PERKEO = 96
DEF JK_PHOTOGRAPH = 97
DEF JK_POPCORN = 98
DEF JK_RAISED_FIST = 99
DEF JK_RAMEN = 100
DEF JK_RED_CARD = 101
DEF JK_RESERVED_PARKING = 102
DEF JK_RIDE_THE_BUS = 103
DEF JK_RIFF_RAFF = 104
DEF JK_RING_MASTER = 105
DEF JK_ROCKET = 106
DEF JK_ROUGH_GEM = 107
DEF JK_RUNNER = 108
DEF JK_SATELLITE = 109
DEF JK_SCARY_FACE = 110
DEF JK_SCHOLAR = 111
DEF JK_SEANCE = 112
DEF JK_SEEING_DOUBLE = 113
DEF JK_SELZER = 114
DEF JK_SHOOT_THE_MOON = 115
DEF JK_SHORTCUT = 116
DEF JK_SIXTH_SENSE = 117
DEF JK_SLY = 118
DEF JK_SMEARED = 119
DEF JK_SMILEY = 120
DEF JK_SOCK_AND_BUSKIN = 121
DEF JK_SPACE = 122
DEF JK_SPLASH = 123
DEF JK_SQUARE = 124
DEF JK_STEEL_JOKER = 125
DEF JK_STENCIL = 126
DEF JK_STONE = 127
DEF JK_STUNTMAN = 128
DEF JK_SUPERNOVA = 129
DEF JK_SUPERPOSITION = 130
DEF JK_SWASHBUCKLER = 131
DEF JK_THROWBACK = 132
DEF JK_TICKET = 133
DEF JK_TO_THE_MOON = 134
DEF JK_TODO_LIST = 135
DEF JK_TRADING = 136
DEF JK_TRIBE = 137
DEF JK_TRIBOULET = 138
DEF JK_TRIO = 139
DEF JK_TROUBADOUR = 140
DEF JK_TROUSERS = 141
DEF JK_TURTLE_BEAN = 142
DEF JK_VAGABOND = 143
DEF JK_VAMPIRE = 144
DEF JK_WALKIE_TALKIE = 145
DEF JK_WEE = 146
DEF JK_WILY = 147
DEF JK_WRATHFUL_JOKER = 148
DEF JK_YORICK = 149
DEF JK_ZANY = 150

# Python lookup tables
cdef tuple _HAND_NAMES = tuple(HAND_ORDER)
cdef dict _HAND_NAME_TO_ID = {name: i for i, name in enumerate(HAND_ORDER)}
cdef dict _SUIT_TO_ID = {
    "Spades": SUIT_SPADES,
    "Hearts": SUIT_HEARTS,
    "Clubs": SUIT_CLUBS,
    "Diamonds": SUIT_DIAMONDS,
}

cdef dict _ENH_TO_ID = {
    "none": ENH_NONE,
    "m_bonus": ENH_BONUS,
    "m_mult": ENH_MULT,
    "m_wild": ENH_WILD,
    "m_glass": ENH_GLASS,
    "m_steel": ENH_STEEL,
    "m_stone": ENH_STONE,
    "m_gold": ENH_GOLD,
    "m_lucky": ENH_LUCKY,
}
cdef dict _ED_TO_ID = {
    None: ED_NONE,
    "": ED_NONE,
    "foil": ED_FOIL,
    "holo": ED_HOLO,
    "polychrome": ED_POLY,
    "negative": ED_NEG,
}
cdef dict _SEAL_TO_ID = {
    None: SEAL_NONE,
    "": SEAL_NONE,
    "Gold": SEAL_GOLD,
    "Red": SEAL_RED,
    "Blue": SEAL_BLUE,
    "Purple": SEAL_PURPLE,
}
cdef dict _DECK_TO_ID = {
    "b_plasma": DECK_PLASMA,
    "b_checkered": DECK_CHECKERED,
    "b_yellow": DECK_YELLOW,
    "b_red": DECK_RED,
    "b_blue": DECK_BLUE,
    "b_abandoned": DECK_ABANDONED,
    "b_green": DECK_GREEN,
    "b_black": DECK_BLACK,
}
cdef dict _BLIND_KEY_TO_ID = {
    "bl_small": BL_SMALL, "Small Blind": BL_SMALL,
    "bl_big": BL_BIG, "Big Blind": BL_BIG,
    "bl_ox": BL_OX, "The Ox": BL_OX,
    "bl_hook": BL_HOOK, "The Hook": BL_HOOK,
    "bl_mouth": BL_MOUTH, "The Mouth": BL_MOUTH,
    "bl_fish": BL_FISH, "The Fish": BL_FISH,
    "bl_club": BL_CLUB, "The Club": BL_CLUB,
    "bl_manacle": BL_MANACLE, "The Manacle": BL_MANACLE,
    "bl_tooth": BL_TOOTH, "The Tooth": BL_TOOTH,
    "bl_wall": BL_WALL, "The Wall": BL_WALL,
    "bl_house": BL_HOUSE, "The House": BL_HOUSE,
    "bl_mark": BL_MARK, "The Mark": BL_MARK,
    "bl_final_bell": BL_FINAL_BELL, "Cerulean Bell": BL_FINAL_BELL,
    "bl_wheel": BL_WHEEL, "The Wheel": BL_WHEEL,
    "bl_arm": BL_ARM, "The Arm": BL_ARM,
    "bl_psychic": BL_PSYCHIC, "The Psychic": BL_PSYCHIC,
    "bl_goad": BL_GOAD, "The Goad": BL_GOAD,
    "bl_water": BL_WATER, "The Water": BL_WATER,
    "bl_eye": BL_EYE, "The Eye": BL_EYE,
    "bl_plant": BL_PLANT, "The Plant": BL_PLANT,
    "bl_needle": BL_NEEDLE, "The Needle": BL_NEEDLE,
    "bl_head": BL_HEAD, "The Head": BL_HEAD,
    "bl_final_leaf": BL_FINAL_LEAF, "Verdant Leaf": BL_FINAL_LEAF,
    "bl_final_vessel": BL_FINAL_VESSEL, "Violet Vessel": BL_FINAL_VESSEL,
    "bl_window": BL_WINDOW, "The Window": BL_WINDOW,
    "bl_serpent": BL_SERPENT, "The Serpent": BL_SERPENT,
    "bl_pillar": BL_PILLAR, "The Pillar": BL_PILLAR,
    "bl_flint": BL_FLINT, "The Flint": BL_FLINT,
    "bl_final_acorn": BL_FINAL_ACORN, "Amber Acorn": BL_FINAL_ACORN,
    "bl_final_heart": BL_FINAL_HEART, "Crimson Heart": BL_FINAL_HEART,
}
cdef dict _PLANET_TO_HAND_ID = {
    "c_pluto": HAND_HIGH_CARD,
    "c_mercury": HAND_PAIR,
    "c_uranus": HAND_TWO_PAIR,
    "c_venus": HAND_THREE_KIND,
    "c_saturn": HAND_STRAIGHT,
    "c_jupiter": HAND_FLUSH,
    "c_earth": HAND_FULL_HOUSE,
    "c_mars": HAND_FOUR_KIND,
    "c_neptune": HAND_STRAIGHT_FLUSH,
    "c_planet_x": HAND_FIVE_KIND,
    "c_ceres": HAND_FLUSH_HOUSE,
    "c_eris": HAND_FLUSH_FIVE,
}
cdef dict _JOKER_KEY_TO_ID = {
    "j_8_ball": JK_8_BALL,
    "j_abstract": JK_ABSTRACT,
    "j_acrobat": JK_ACROBAT,
    "j_ancient": JK_ANCIENT,
    "j_arrowhead": JK_ARROWHEAD,
    "j_astronomer": JK_ASTRONOMER,
    "j_banner": JK_BANNER,
    "j_baron": JK_BARON,
    "j_baseball": JK_BASEBALL,
    "j_blackboard": JK_BLACKBOARD,
    "j_bloodstone": JK_BLOODSTONE,
    "j_blue_joker": JK_BLUE_JOKER,
    "j_blueprint": JK_BLUEPRINT,
    "j_bootstraps": JK_BOOTSTRAPS,
    "j_brainstorm": JK_BRAINSTORM,
    "j_bull": JK_BULL,
    "j_burglar": JK_BURGLAR,
    "j_burnt": JK_BURNT,
    "j_business": JK_BUSINESS,
    "j_caino": JK_CAINO,
    "j_campfire": JK_CAMPFIRE,
    "j_card_sharp": JK_CARD_SHARP,
    "j_cartomancer": JK_CARTOMANCER,
    "j_castle": JK_CASTLE,
    "j_cavendish": JK_CAVENDISH,
    "j_ceremonial": JK_CEREMONIAL,
    "j_certificate": JK_CERTIFICATE,
    "j_chaos": JK_CHAOS,
    "j_chicot": JK_CHICOT,
    "j_clever": JK_CLEVER,
    "j_cloud_9": JK_CLOUD_9,
    "j_constellation": JK_CONSTELLATION,
    "j_crafty": JK_CRAFTY,
    "j_crazy": JK_CRAZY,
    "j_credit_card": JK_CREDIT_CARD,
    "j_delayed_grat": JK_DELAYED_GRAT,
    "j_devious": JK_DEVIOUS,
    "j_diet_cola": JK_DIET_COLA,
    "j_dna": JK_DNA,
    "j_drivers_license": JK_DRIVERS_LICENSE,
    "j_droll": JK_DROLL,
    "j_drunkard": JK_DRUNKARD,
    "j_duo": JK_DUO,
    "j_dusk": JK_DUSK,
    "j_egg": JK_EGG,
    "j_erosion": JK_EROSION,
    "j_even_steven": JK_EVEN_STEVEN,
    "j_faceless": JK_FACELESS,
    "j_family": JK_FAMILY,
    "j_fibonacci": JK_FIBONACCI,
    "j_flash": JK_FLASH,
    "j_flower_pot": JK_FLOWER_POT,
    "j_fortune_teller": JK_FORTUNE_TELLER,
    "j_four_fingers": JK_FOUR_FINGERS,
    "j_gift": JK_GIFT,
    "j_glass": JK_GLASS,
    "j_gluttenous_joker": JK_GLUTTENOUS_JOKER,
    "j_golden": JK_GOLDEN,
    "j_greedy_joker": JK_GREEDY_JOKER,
    "j_green_joker": JK_GREEN_JOKER,
    "j_gros_michel": JK_GROS_MICHEL,
    "j_hack": JK_HACK,
    "j_half": JK_HALF,
    "j_hallucination": JK_HALLUCINATION,
    "j_hanging_chad": JK_HANGING_CHAD,
    "j_hiker": JK_HIKER,
    "j_hit_the_road": JK_HIT_THE_ROAD,
    "j_hologram": JK_HOLOGRAM,
    "j_ice_cream": JK_ICE_CREAM,
    "j_idol": JK_IDOL,
    "j_invisible": JK_INVISIBLE,
    "j_joker": JK_JOKER,
    "j_jolly": JK_JOLLY,
    "j_juggler": JK_JUGGLER,
    "j_loyalty_card": JK_LOYALTY_CARD,
    "j_luchador": JK_LUCHADOR,
    "j_lucky_cat": JK_LUCKY_CAT,
    "j_lusty_joker": JK_LUSTY_JOKER,
    "j_mad": JK_MAD,
    "j_madness": JK_MADNESS,
    "j_mail": JK_MAIL,
    "j_marble": JK_MARBLE,
    "j_matador": JK_MATADOR,
    "j_merry_andy": JK_MERRY_ANDY,
    "j_midas_mask": JK_MIDAS_MASK,
    "j_mime": JK_MIME,
    "j_misprint": JK_MISPRINT,
    "j_mr_bones": JK_MR_BONES,
    "j_mystic_summit": JK_MYSTIC_SUMMIT,
    "j_obelisk": JK_OBELISK,
    "j_odd_todd": JK_ODD_TODD,
    "j_onyx_agate": JK_ONYX_AGATE,
    "j_oops": JK_OOPS,
    "j_order": JK_ORDER,
    "j_pareidolia": JK_PAREIDOLIA,
    "j_perkeo": JK_PERKEO,
    "j_photograph": JK_PHOTOGRAPH,
    "j_popcorn": JK_POPCORN,
    "j_raised_fist": JK_RAISED_FIST,
    "j_ramen": JK_RAMEN,
    "j_red_card": JK_RED_CARD,
    "j_reserved_parking": JK_RESERVED_PARKING,
    "j_ride_the_bus": JK_RIDE_THE_BUS,
    "j_riff_raff": JK_RIFF_RAFF,
    "j_ring_master": JK_RING_MASTER,
    "j_rocket": JK_ROCKET,
    "j_rough_gem": JK_ROUGH_GEM,
    "j_runner": JK_RUNNER,
    "j_satellite": JK_SATELLITE,
    "j_scary_face": JK_SCARY_FACE,
    "j_scholar": JK_SCHOLAR,
    "j_seance": JK_SEANCE,
    "j_seeing_double": JK_SEEING_DOUBLE,
    "j_selzer": JK_SELZER,
    "j_seltzer": JK_SELZER,
    "j_shoot_the_moon": JK_SHOOT_THE_MOON,
    "j_shortcut": JK_SHORTCUT,
    "j_sixth_sense": JK_SIXTH_SENSE,
    "j_sly": JK_SLY,
    "j_smeared": JK_SMEARED,
    "j_smiley": JK_SMILEY,
    "j_sock_and_buskin": JK_SOCK_AND_BUSKIN,
    "j_space": JK_SPACE,
    "j_splash": JK_SPLASH,
    "j_square": JK_SQUARE,
    "j_steel_joker": JK_STEEL_JOKER,
    "j_stencil": JK_STENCIL,
    "j_stone": JK_STONE,
    "j_stuntman": JK_STUNTMAN,
    "j_supernova": JK_SUPERNOVA,
    "j_superposition": JK_SUPERPOSITION,
    "j_swashbuckler": JK_SWASHBUCKLER,
    "j_throwback": JK_THROWBACK,
    "j_ticket": JK_TICKET,
    "j_to_the_moon": JK_TO_THE_MOON,
    "j_todo_list": JK_TODO_LIST,
    "j_trading": JK_TRADING,
    "j_tribe": JK_TRIBE,
    "j_triboulet": JK_TRIBOULET,
    "j_trio": JK_TRIO,
    "j_troubadour": JK_TROUBADOUR,
    "j_trousers": JK_TROUSERS,
    "j_turtle_bean": JK_TURTLE_BEAN,
    "j_vagabond": JK_VAGABOND,
    "j_vampire": JK_VAMPIRE,
    "j_walkie_talkie": JK_WALKIE_TALKIE,
    "j_wee": JK_WEE,
    "j_wily": JK_WILY,
    "j_wrathful_joker": JK_WRATHFUL_JOKER,
    "j_yorick": JK_YORICK,
    "j_zany": JK_ZANY,
}

cdef bint _BP_INCOMPAT_TBL[152]
cdef bint _MULT_JOKER_TBL[152]
cdef bint _XMULT_JOKER_TBL[152]
cdef bint _CARD_MULT_TBL[152]
cdef bint _CARD_HELD_XMULT_TBL[152]
cdef bint _RETRIGGER_JOKER_TBL[152]
cdef bint _NON_SCORING_EARLY_TBL[152]
cdef int _i_init
for _i_init in range(152):
    _BP_INCOMPAT_TBL[_i_init] = 0
    _MULT_JOKER_TBL[_i_init] = 0
    _XMULT_JOKER_TBL[_i_init] = 0
    _CARD_MULT_TBL[_i_init] = 0
    _CARD_HELD_XMULT_TBL[_i_init] = 0
    _RETRIGGER_JOKER_TBL[_i_init] = 0
    _NON_SCORING_EARLY_TBL[_i_init] = 0
for _bpk in BLUEPRINT_INCOMPATIBLE_KEYS:
    if _bpk in _JOKER_KEY_TO_ID:
        _BP_INCOMPAT_TBL[<int>_JOKER_KEY_TO_ID[_bpk]] = 1
for _jk_m in MULT_JOKER_KEYS:
    if _jk_m in _JOKER_KEY_TO_ID:
        _MULT_JOKER_TBL[<int>_JOKER_KEY_TO_ID[_jk_m]] = 1
for _jk_x in XMULT_JOKER_KEYS:
    if _jk_x in _JOKER_KEY_TO_ID:
        _XMULT_JOKER_TBL[<int>_JOKER_KEY_TO_ID[_jk_x]] = 1
for _jk_cm in CARD_MULT_KEYS:
    if _jk_cm in _JOKER_KEY_TO_ID:
        _CARD_MULT_TBL[<int>_JOKER_KEY_TO_ID[_jk_cm]] = 1
for _jk_cx in CARD_HELD_XMULT_KEYS:
    if _jk_cx in _JOKER_KEY_TO_ID:
        _CARD_HELD_XMULT_TBL[<int>_JOKER_KEY_TO_ID[_jk_cx]] = 1
for _jk_rt in RETRIGGER_JOKER_KEYS:
    if _jk_rt in _JOKER_KEY_TO_ID:
        _RETRIGGER_JOKER_TBL[<int>_JOKER_KEY_TO_ID[_jk_rt]] = 1
for _jk_ns in NON_SCORING_EARLY_JOKERS:
    if _jk_ns in _JOKER_KEY_TO_ID:
        _NON_SCORING_EARLY_TBL[<int>_JOKER_KEY_TO_ID[_jk_ns]] = 1

cdef object _ScoreResultCls = None


cdef inline object _get_score_result_cls():
    global _ScoreResultCls
    if _ScoreResultCls is None:
        from balatro_ai.engine.scorer import ScoreResult
        _ScoreResultCls = ScoreResult
    return _ScoreResultCls


# Cached type/dict/key pointers for zero-refcount C-level dataclass packing
cdef PyObject* _T_CARD = <PyObject*>PlayingCard
cdef PyObject* _T_JOKER = <PyObject*>JokerCard
cdef PyObject* _T_STATE = <PyObject*>GameState
cdef PyObject* _T_BLIND = <PyObject*>BlindInfo
cdef PyObject* _T_HANDINFO = <PyObject*>HandInfo

cdef PyObject* _D_SUIT_TO_ID = <PyObject*>_SUIT_TO_ID
cdef PyObject* _D_ENH_TO_ID = <PyObject*>_ENH_TO_ID
cdef PyObject* _D_ED_TO_ID = <PyObject*>_ED_TO_ID
cdef PyObject* _D_SEAL_TO_ID = <PyObject*>_SEAL_TO_ID
cdef PyObject* _D_JOKER_KEY_TO_ID = <PyObject*>_JOKER_KEY_TO_ID
cdef PyObject* _D_DECK_TO_ID = <PyObject*>_DECK_TO_ID
cdef PyObject* _D_BLIND_KEY_TO_ID = <PyObject*>_BLIND_KEY_TO_ID
cdef PyObject* _D_HAND_NAME_TO_ID = <PyObject*>_HAND_NAME_TO_ID
cdef PyObject* _D_PLANET_TO_HAND_ID = <PyObject*>_PLANET_TO_HAND_ID

cdef list _INTERNED_KEYS = [
    "rank_id", "suit", "base_chips", "bonus_chips", "enhancement",
    "edition", "seal", "debuff", "hidden", "forced_selection", "played_this_ante",
    "key", "rarity", "sell_cost", "perishable", "perish_tally", "ability",
    "extra", "mult", "hand_add", "chips", "chip_mod", "s_mult", "odds", "Xmult",
    "dollars", "loyalty_remaining", "hands_played_at_create", "every",
    "d_remaining", "min", "max", "size", "caino_xmult", "to_do_poker_hand",
    "stone_tally", "steel_tally", "driver_tally", "x_mult", "h_size",
    "yorick_discards", "xmult", "type", "t_mult", "t_chips",
    "deck", "money", "joker_slots", "tarots_used", "skips", "starting_deck_size",
    "hands_left", "discards_left", "hands_played", "total_hands_played",
    "probabilities_normal", "raw", "profile_name", "jokers", "blind",
    "name", "boss", "disabled", "only_hand", "targets", "hands",
    "remaining_deck", "full_deck", "vouchers", "consumables",
    "visible", "level", "l_chips", "l_mult", "played", "played_this_round",
    "none", "HEADLESS", "j_oops", "m_stone", "m_steel",
    "Spades", "Hearts", "Clubs", "Diamonds",
    "m_bonus", "m_mult", "m_wild", "m_glass", "m_gold", "m_lucky",
    "foil", "holo", "polychrome", "negative",
    "Gold", "Red", "Blue", "Purple",
    "eternal", "rental",
]
cdef PyObject* _K_rank_id = <PyObject*><object>_INTERNED_KEYS[0]
cdef PyObject* _K_suit = <PyObject*><object>_INTERNED_KEYS[1]
cdef PyObject* _K_base_chips = <PyObject*><object>_INTERNED_KEYS[2]
cdef PyObject* _K_bonus_chips = <PyObject*><object>_INTERNED_KEYS[3]
cdef PyObject* _K_enhancement = <PyObject*><object>_INTERNED_KEYS[4]
cdef PyObject* _K_edition = <PyObject*><object>_INTERNED_KEYS[5]
cdef PyObject* _K_seal = <PyObject*><object>_INTERNED_KEYS[6]
cdef PyObject* _K_debuff = <PyObject*><object>_INTERNED_KEYS[7]
cdef PyObject* _K_hidden = <PyObject*><object>_INTERNED_KEYS[8]
cdef PyObject* _K_forced_selection = <PyObject*><object>_INTERNED_KEYS[9]
cdef PyObject* _K_played_this_ante = <PyObject*><object>_INTERNED_KEYS[10]
cdef PyObject* _K_key = <PyObject*><object>_INTERNED_KEYS[11]
cdef PyObject* _K_rarity = <PyObject*><object>_INTERNED_KEYS[12]
cdef PyObject* _K_sell_cost = <PyObject*><object>_INTERNED_KEYS[13]
cdef PyObject* _K_perishable = <PyObject*><object>_INTERNED_KEYS[14]
cdef PyObject* _K_perish_tally = <PyObject*><object>_INTERNED_KEYS[15]
cdef PyObject* _K_ability = <PyObject*><object>_INTERNED_KEYS[16]
cdef PyObject* _K_extra = <PyObject*><object>_INTERNED_KEYS[17]
cdef PyObject* _K_mult = <PyObject*><object>_INTERNED_KEYS[18]
cdef PyObject* _K_hand_add = <PyObject*><object>_INTERNED_KEYS[19]
cdef PyObject* _K_chips = <PyObject*><object>_INTERNED_KEYS[20]
cdef PyObject* _K_chip_mod = <PyObject*><object>_INTERNED_KEYS[21]
cdef PyObject* _K_s_mult = <PyObject*><object>_INTERNED_KEYS[22]
cdef PyObject* _K_odds = <PyObject*><object>_INTERNED_KEYS[23]
cdef PyObject* _K_Xmult = <PyObject*><object>_INTERNED_KEYS[24]
cdef PyObject* _K_dollars = <PyObject*><object>_INTERNED_KEYS[25]
cdef PyObject* _K_loyalty_remaining = <PyObject*><object>_INTERNED_KEYS[26]
cdef PyObject* _K_hands_played_at_create = <PyObject*><object>_INTERNED_KEYS[27]
cdef PyObject* _K_every = <PyObject*><object>_INTERNED_KEYS[28]
cdef PyObject* _K_d_remaining = <PyObject*><object>_INTERNED_KEYS[29]
cdef PyObject* _K_min = <PyObject*><object>_INTERNED_KEYS[30]
cdef PyObject* _K_max = <PyObject*><object>_INTERNED_KEYS[31]
cdef PyObject* _K_size = <PyObject*><object>_INTERNED_KEYS[32]
cdef PyObject* _K_caino_xmult = <PyObject*><object>_INTERNED_KEYS[33]
cdef PyObject* _K_to_do_poker_hand = <PyObject*><object>_INTERNED_KEYS[34]
cdef PyObject* _K_stone_tally = <PyObject*><object>_INTERNED_KEYS[35]
cdef PyObject* _K_steel_tally = <PyObject*><object>_INTERNED_KEYS[36]
cdef PyObject* _K_driver_tally = <PyObject*><object>_INTERNED_KEYS[37]
cdef PyObject* _K_x_mult = <PyObject*><object>_INTERNED_KEYS[38]
cdef PyObject* _K_h_size = <PyObject*><object>_INTERNED_KEYS[39]
cdef PyObject* _K_yorick_discards = <PyObject*><object>_INTERNED_KEYS[40]
cdef PyObject* _K_xmult_lc = <PyObject*><object>_INTERNED_KEYS[41]
cdef PyObject* _K_type = <PyObject*><object>_INTERNED_KEYS[42]
cdef PyObject* _K_t_mult = <PyObject*><object>_INTERNED_KEYS[43]
cdef PyObject* _K_t_chips = <PyObject*><object>_INTERNED_KEYS[44]
cdef PyObject* _K_deck = <PyObject*><object>_INTERNED_KEYS[45]
cdef PyObject* _K_money = <PyObject*><object>_INTERNED_KEYS[46]
cdef PyObject* _K_joker_slots = <PyObject*><object>_INTERNED_KEYS[47]
cdef PyObject* _K_tarots_used = <PyObject*><object>_INTERNED_KEYS[48]
cdef PyObject* _K_skips = <PyObject*><object>_INTERNED_KEYS[49]
cdef PyObject* _K_starting_deck_size = <PyObject*><object>_INTERNED_KEYS[50]
cdef PyObject* _K_hands_left = <PyObject*><object>_INTERNED_KEYS[51]
cdef PyObject* _K_discards_left = <PyObject*><object>_INTERNED_KEYS[52]
cdef PyObject* _K_hands_played = <PyObject*><object>_INTERNED_KEYS[53]
cdef PyObject* _K_total_hands_played = <PyObject*><object>_INTERNED_KEYS[54]
cdef PyObject* _K_probabilities_normal = <PyObject*><object>_INTERNED_KEYS[55]
cdef PyObject* _K_raw = <PyObject*><object>_INTERNED_KEYS[56]
cdef PyObject* _K_profile_name = <PyObject*><object>_INTERNED_KEYS[57]
cdef PyObject* _K_jokers = <PyObject*><object>_INTERNED_KEYS[58]
cdef PyObject* _K_blind = <PyObject*><object>_INTERNED_KEYS[59]
cdef PyObject* _K_name = <PyObject*><object>_INTERNED_KEYS[60]
cdef PyObject* _K_boss = <PyObject*><object>_INTERNED_KEYS[61]
cdef PyObject* _K_disabled = <PyObject*><object>_INTERNED_KEYS[62]
cdef PyObject* _K_only_hand = <PyObject*><object>_INTERNED_KEYS[63]
cdef PyObject* _K_targets = <PyObject*><object>_INTERNED_KEYS[64]
cdef PyObject* _K_hands = <PyObject*><object>_INTERNED_KEYS[65]
cdef PyObject* _K_remaining_deck = <PyObject*><object>_INTERNED_KEYS[66]
cdef PyObject* _K_full_deck = <PyObject*><object>_INTERNED_KEYS[67]
cdef PyObject* _K_vouchers = <PyObject*><object>_INTERNED_KEYS[68]
cdef PyObject* _K_consumables = <PyObject*><object>_INTERNED_KEYS[69]
cdef PyObject* _K_visible = <PyObject*><object>_INTERNED_KEYS[70]
cdef PyObject* _K_level = <PyObject*><object>_INTERNED_KEYS[71]
cdef PyObject* _K_l_chips = <PyObject*><object>_INTERNED_KEYS[72]
cdef PyObject* _K_l_mult = <PyObject*><object>_INTERNED_KEYS[73]
cdef PyObject* _K_played = <PyObject*><object>_INTERNED_KEYS[74]
cdef PyObject* _K_played_this_round = <PyObject*><object>_INTERNED_KEYS[75]
cdef PyObject* _V_none = <PyObject*><object>_INTERNED_KEYS[76]
cdef PyObject* _V_HEADLESS = <PyObject*><object>_INTERNED_KEYS[77]
cdef PyObject* _V_j_oops = <PyObject*><object>_INTERNED_KEYS[78]
cdef PyObject* _V_m_stone = <PyObject*><object>_INTERNED_KEYS[79]
cdef PyObject* _V_m_steel = <PyObject*><object>_INTERNED_KEYS[80]
cdef PyObject* _V_Spades = <PyObject*><object>_INTERNED_KEYS[81]
cdef PyObject* _V_Hearts = <PyObject*><object>_INTERNED_KEYS[82]
cdef PyObject* _V_Clubs = <PyObject*><object>_INTERNED_KEYS[83]
cdef PyObject* _V_Diamonds = <PyObject*><object>_INTERNED_KEYS[84]
cdef PyObject* _V_m_bonus = <PyObject*><object>_INTERNED_KEYS[85]
cdef PyObject* _V_m_mult = <PyObject*><object>_INTERNED_KEYS[86]
cdef PyObject* _V_m_wild = <PyObject*><object>_INTERNED_KEYS[87]
cdef PyObject* _V_m_glass = <PyObject*><object>_INTERNED_KEYS[88]
cdef PyObject* _V_m_gold = <PyObject*><object>_INTERNED_KEYS[89]
cdef PyObject* _V_m_lucky = <PyObject*><object>_INTERNED_KEYS[90]
cdef PyObject* _V_foil = <PyObject*><object>_INTERNED_KEYS[91]
cdef PyObject* _V_holo = <PyObject*><object>_INTERNED_KEYS[92]
cdef PyObject* _V_polychrome = <PyObject*><object>_INTERNED_KEYS[93]
cdef PyObject* _V_negative = <PyObject*><object>_INTERNED_KEYS[94]
cdef PyObject* _V_Gold = <PyObject*><object>_INTERNED_KEYS[95]
cdef PyObject* _V_Red = <PyObject*><object>_INTERNED_KEYS[96]
cdef PyObject* _V_Blue = <PyObject*><object>_INTERNED_KEYS[97]
cdef PyObject* _V_Purple = <PyObject*><object>_INTERNED_KEYS[98]
cdef PyObject* _K_eternal = <PyObject*><object>_INTERNED_KEYS[99]
cdef PyObject* _K_rental = <PyObject*><object>_INTERNED_KEYS[100]


# ==============================================================================
# C Struct Definitions
# ==============================================================================
cdef struct CardC:
    int rank_id
    int suit_id
    int base_chips
    int bonus_chips
    int enh
    int edition
    int seal
    bint debuff
    bint hidden
    bint forced_selection
    bint played_this_ante
    int orig_idx


cdef struct JokerC:
    int key_id
    int rarity
    int edition
    int sell_cost
    bint hidden
    bint debuff
    bint eternal
    bint can_sell
    bint perishable
    bint rental
    int perish_tally
    bint bp_compat
    int obj_idx          # index in jokers (for duplicate-ref edge parity)

    double mult
    double t_mult
    double t_chips
    double x_mult
    double Xmult_cap
    bint has_Xmult_cap
    double caino_xmult
    double extra_num
    bint has_extra_num
    bint extra_is_dict
    double ex_chips
    double ex_chip_mod
    double ex_mult
    double ex_s_mult
    double ex_xmult
    double ex_odds
    double ex_dollars
    double ex_hand_add
    double ex_min
    double ex_max
    int ex_size
    int ex_d_remaining
    int ex_every
    int ex_suit_id
    int ex_h_size
    int ab_type_id
    bint ab_type_empty
    bint ab_type_valid
    int loyalty_remaining
    int hands_at_create
    int todo_hand_id
    int stone_tally
    bint has_stone_tally
    double steel_tally
    bint has_steel_tally
    int driver_tally
    bint has_driver_tally
    int yorick_discards


cdef struct StateC:
    int deck_id
    int stake
    int ante
    int money
    int joker_slots
    int tarots_used
    int skips
    int starting_deck_size
    int hands_left
    int discards_left
    int hands_played
    int total_hands_played
    double probabilities_normal
    bint has_raw_or_headless
    bint state_jokers_any_hidden
    int state_live_oops_cnt
    bint effective_blind_active
    int blind_key_id
    bint blind_boss
    bint blind_disabled
    int blind_only_hand_id
    int deb_hand_id
    int deb_h_size_ge
    int deb_h_size_le
    int ox_hand_id
    int idol_rank_id
    int idol_suit_id
    int ancient_suit_id
    int todo_hand_id
    int remaining_deck_count
    bint has_full_deck
    int full_deck_count
    int stone_tally
    int steel_tally
    int enhanced_tally
    int observatory_cnt[12]
    double hand_chips[12]
    double hand_mult[12]
    double hand_l_chips[12]
    double hand_l_mult[12]
    int hand_level[12]
    int hand_played[12]
    int hand_played_this_round[12]
    bint hand_visible[12]
    bint hand_present[12]


cdef struct EvalOutC:
    int top_id
    unsigned int hand_mask       # bitmask of non-empty hands 0..11
    unsigned long long scoring_mask    # bitmask of cards in played (0..n-1)
    unsigned long long top_mask        # bitmask of cards in top_cards
    unsigned long long flush_mask
    unsigned int straight_rank_mask
    unsigned int straight_j_mask
    int highest_idx
    int p5_rank
    int p4_rank
    int p3_rank
    int p2_ranks[8]
    int n_p2


cdef struct ScoreOutC:
    int hand_id
    double min_score_dbl
    double expected_score
    double max_score_dbl
    bint debuffed_hand
    double expected_dollars
    int glass_count
    bint resets_rtb
    bint resets_obelisk
    double before_mult_gain
    double before_chips_gain
    double before_xmult_gain
    unsigned long long scoring_mask
    unsigned long long vampired_mask
    unsigned long long gold_masked_mask


# ==============================================================================
# Pure C Utility Helpers
# ==============================================================================
cdef inline object _dget(dict d, object k, object default_v):
    cdef PyObject* ptr = PyDict_GetItem(d, k)
    if ptr == NULL:
        return default_v
    return <object>ptr


cdef inline int _py_mod(int num, int den) noexcept nogil:
    cdef int r = num % den
    if r < 0:
        r += den
    return r


cdef inline int _comb2(int n, int k) noexcept nogil:
    if k < 0 or k > n:
        return 0
    if k == 0:
        return 1
    if k == 1:
        return n
    if k == 2:
        return (n * (n - 1)) // 2
    return 0


cdef inline bint _card_is_stone(const CardC* c) noexcept nogil:
    return (not c.hidden) and (c.enh == ENH_STONE)


cdef inline bint _card_is_wild(const CardC* c) noexcept nogil:
    return (not c.hidden) and (c.enh == ENH_WILD)


cdef inline bint _card_is_face(const CardC* c, bint pareidolia, bint ignore_debuff) noexcept nogil:
    if c.hidden or _card_is_stone(c):
        return 0
    if (not ignore_debuff) and c.debuff:
        return 0
    if pareidolia:
        return 1
    return c.rank_id == 11 or c.rank_id == 12 or c.rank_id == 13


cdef inline bint _card_is_suit(const CardC* c, int suit_id, bint smeared, bint ignore_debuff) noexcept nogil:
    if c.hidden or _card_is_stone(c):
        return 0
    if (not ignore_debuff) and c.debuff:
        return 0
    if _card_is_wild(c) and (not c.debuff):
        return 1
    if smeared:
        if suit_id == SUIT_HEARTS or suit_id == SUIT_DIAMONDS:
            return c.suit_id == SUIT_HEARTS or c.suit_id == SUIT_DIAMONDS
        if suit_id == SUIT_SPADES or suit_id == SUIT_CLUBS:
            return c.suit_id == SUIT_SPADES or c.suit_id == SUIT_CLUBS
    return c.suit_id == suit_id


cdef inline int _resolve_bp_c(const JokerC* jokers, int n_jokers, int idx) noexcept nogil:
    cdef int cur = idx
    cdef unsigned long long vis_mask = 0ULL
    cdef int visited_arr[MAX_STACK_JOKERS]
    cdef int n_vis = 0
    cdef int k, i
    cdef bint seen
    while True:
        if cur < 0 or cur >= n_jokers:
            return -1
        if cur < 64:
            if (vis_mask >> cur) & 1ULL:
                return -1
            vis_mask |= (1ULL << cur)
        else:
            seen = 0
            for i in range(n_vis):
                if visited_arr[i] == cur:
                    seen = 1
                    break
            if seen or n_vis >= MAX_STACK_JOKERS:
                return -1
            visited_arr[n_vis] = cur
            n_vis += 1
        if jokers[cur].hidden or jokers[cur].debuff:
            return -1
        k = jokers[cur].key_id
        if k == JK_BLUEPRINT:
            cur = cur + 1
        elif k == JK_BRAINSTORM:
            cur = 0
        else:
            if k > 0 and k < 152 and _BP_INCOMPAT_TBL[k]:
                return -1
            return cur


# ==============================================================================
# Pure C Poker Hand Evaluator (exact mirror of balatro_ai/engine/poker.py)
# ==============================================================================
cdef void _evaluate_hand_c(
    const CardC* hand,
    int n_hand,
    bint four_fingers,
    bint shortcut,
    bint smeared,
    bint splash,
    bint mark_hidden_faces,
    EvalOutC* out,
) noexcept nogil:
    cdef int i, j, rid, lookup, cnt, min_len
    cdef int suit_order[4]
    cdef int rank_counts[15]
    cdef double best_nom, nom
    cdef bint is_st, straight, skipped_rank
    cdef int straight_length
    cdef unsigned int s_rank_mask
    cdef unsigned int s_j_mask
    cdef unsigned long long f_mask
    cdef unsigned long long top_m
    cdef int top_id

    out.top_id = HAND_HIGH_CARD
    out.hand_mask = 0U
    out.scoring_mask = 0ULL
    out.top_mask = 0ULL
    out.flush_mask = 0ULL
    out.straight_rank_mask = 0U
    out.straight_j_mask = 0U
    out.highest_idx = -1
    out.p5_rank = 0
    out.p4_rank = 0
    out.p3_rank = 0
    out.n_p2 = 0

    if n_hand <= 0:
        return

    for i in range(15):
        rank_counts[i] = 0

    if hand[0].enh == ENH_STONE:
        best_nom = -1000.0
    elif hand[0].hidden:
        best_nom = 10.11 if mark_hidden_faces else -500.0
    else:
        best_nom = <double>hand[0].base_chips + <double>hand[0].rank_id * 0.01
    out.highest_idx = 0

    for i in range(n_hand):
        is_st = (hand[i].enh == ENH_STONE)
        if (not hand[i].hidden) and (not is_st):
            rid = hand[i].rank_id
            if 2 <= rid <= 14:
                rank_counts[rid] += 1
            nom = <double>hand[i].base_chips + <double>rid * 0.01
        elif is_st:
            nom = -1000.0
        else:
            nom = 10.11 if mark_hidden_faces else -500.0
        if nom > best_nom:
            best_nom = nom
            out.highest_idx = i

    for rid in range(14, 1, -1):
        cnt = rank_counts[rid]
        if cnt == 5 and out.p5_rank == 0:
            out.p5_rank = rid
        elif cnt == 4 and out.p4_rank == 0:
            out.p4_rank = rid
        elif cnt == 3 and out.p3_rank == 0:
            out.p3_rank = rid
        elif cnt == 2 and out.n_p2 < 8:
            out.p2_ranks[out.n_p2] = rid
            out.n_p2 += 1

    min_len = 4 if four_fingers else 5
    f_mask = 0ULL
    s_rank_mask = 0U
    s_j_mask = 0U
    if min_len <= n_hand <= 5:
        suit_order[0] = SUIT_SPADES
        suit_order[1] = SUIT_HEARTS
        suit_order[2] = SUIT_CLUBS
        suit_order[3] = SUIT_DIAMONDS
        for j in range(4):
            f_mask = 0ULL
            cnt = 0
            for i in range(n_hand):
                if _card_is_suit(&hand[i], suit_order[j], smeared, 1):
                    f_mask |= (1ULL << i)
                    cnt += 1
            if cnt >= min_len:
                out.flush_mask = f_mask
                break

        straight_length = 0
        straight = 0
        skipped_rank = 0
        for j in range(1, 15):
            lookup = 14 if j == 1 else j
            if rank_counts[lookup] > 0:
                straight_length += 1
                skipped_rank = 0
                s_rank_mask |= (1U << lookup)
                s_j_mask |= (1U << j)
            elif shortcut and (not skipped_rank) and j != 14:
                skipped_rank = 1
            else:
                straight_length = 0
                skipped_rank = 0
                if not straight:
                    s_rank_mask = 0U
                    s_j_mask = 0U
                if straight:
                    break
            if straight_length >= min_len:
                straight = 1
        if straight:
            out.straight_rank_mask = s_rank_mask
            out.straight_j_mask = s_j_mask

    top_id = -1
    top_m = 0ULL

    # Flush Five
    if out.p5_rank > 0 and out.flush_mask != 0ULL:
        out.hand_mask |= (1U << HAND_FLUSH_FIVE)
        if top_id < 0:
            top_id = HAND_FLUSH_FIVE
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE) and hand[i].rank_id == out.p5_rank:
                    top_m |= (1ULL << i)

    # Flush House
    if out.p3_rank > 0 and out.n_p2 > 0 and out.flush_mask != 0ULL:
        out.hand_mask |= (1U << HAND_FLUSH_HOUSE)
        if top_id < 0:
            top_id = HAND_FLUSH_HOUSE
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE):
                    if hand[i].rank_id == out.p3_rank or hand[i].rank_id == out.p2_ranks[0]:
                        top_m |= (1ULL << i)

    # Five of a Kind
    if out.p5_rank > 0:
        out.hand_mask |= (1U << HAND_FIVE_KIND)
        if top_id < 0:
            top_id = HAND_FIVE_KIND
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE) and hand[i].rank_id == out.p5_rank:
                    top_m |= (1ULL << i)

    # Straight Flush
    if out.flush_mask != 0ULL and out.straight_rank_mask != 0U:
        out.hand_mask |= (1U << HAND_STRAIGHT_FLUSH)
        if top_id < 0:
            top_id = HAND_STRAIGHT_FLUSH
            top_m = out.flush_mask
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE) and hand[i].rank_id >= 2 and hand[i].rank_id <= 14:
                    if (out.straight_rank_mask >> hand[i].rank_id) & 1U:
                        top_m |= (1ULL << i)

    # Four of a Kind
    if out.p4_rank > 0:
        out.hand_mask |= (1U << HAND_FOUR_KIND)
        if top_id < 0:
            top_id = HAND_FOUR_KIND
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE) and hand[i].rank_id == out.p4_rank:
                    top_m |= (1ULL << i)

    # Full House
    if out.p3_rank > 0 and out.n_p2 > 0:
        out.hand_mask |= (1U << HAND_FULL_HOUSE)
        if top_id < 0:
            top_id = HAND_FULL_HOUSE
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE):
                    if hand[i].rank_id == out.p3_rank or hand[i].rank_id == out.p2_ranks[0]:
                        top_m |= (1ULL << i)

    # Flush
    if out.flush_mask != 0ULL:
        out.hand_mask |= (1U << HAND_FLUSH)
        if top_id < 0:
            top_id = HAND_FLUSH
            top_m = out.flush_mask

    # Straight
    if out.straight_rank_mask != 0U:
        out.hand_mask |= (1U << HAND_STRAIGHT)
        if top_id < 0:
            top_id = HAND_STRAIGHT
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE) and hand[i].rank_id >= 2 and hand[i].rank_id <= 14:
                    if (out.straight_rank_mask >> hand[i].rank_id) & 1U:
                        top_m |= (1ULL << i)

    # Three of a Kind
    if out.p3_rank > 0:
        out.hand_mask |= (1U << HAND_THREE_KIND)
        if top_id < 0:
            top_id = HAND_THREE_KIND
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE) and hand[i].rank_id == out.p3_rank:
                    top_m |= (1ULL << i)

    # Two Pair
    if out.n_p2 == 2 or (out.p3_rank > 0 and out.n_p2 == 1):
        out.hand_mask |= (1U << HAND_TWO_PAIR)
        if top_id < 0:
            top_id = HAND_TWO_PAIR
            lookup = out.p2_ranks[1] if out.n_p2 > 1 else out.p3_rank
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE):
                    if hand[i].rank_id == out.p2_ranks[0] or hand[i].rank_id == lookup:
                        top_m |= (1ULL << i)

    # Pair
    if out.n_p2 > 0:
        out.hand_mask |= (1U << HAND_PAIR)
        if top_id < 0:
            top_id = HAND_PAIR
            for i in range(n_hand):
                if i < 64 and (not hand[i].hidden) and (hand[i].enh != ENH_STONE) and hand[i].rank_id == out.p2_ranks[0]:
                    top_m |= (1ULL << i)

    # High Card
    if out.highest_idx >= 0:
        out.hand_mask |= (1U << HAND_HIGH_CARD)
        if top_id < 0:
            top_id = HAND_HIGH_CARD
            if out.highest_idx < 64:
                top_m = (1ULL << out.highest_idx)

    # Containment logic
    if (out.hand_mask >> HAND_FIVE_KIND) & 1U:
        out.hand_mask |= (1U << HAND_FOUR_KIND)
    if (out.hand_mask >> HAND_FOUR_KIND) & 1U:
        out.hand_mask |= (1U << HAND_THREE_KIND)
    if (out.hand_mask >> HAND_THREE_KIND) & 1U:
        out.hand_mask |= (1U << HAND_PAIR)

    if top_id < 0:
        out.top_id = HAND_HIGH_CARD
        out.top_mask = 0ULL
        out.scoring_mask = 0ULL
        return

    out.top_id = top_id
    out.top_mask = top_m
    if splash:
        out.scoring_mask = 0xFFFFFFFFFFFFFFFFULL if n_hand >= 64 else ((1ULL << n_hand) - 1ULL)
    else:
        for i in range(n_hand):
            if i < 64 and (((top_m >> i) & 1ULL) or (hand[i].enh == ENH_STONE)):
                out.scoring_mask |= (1ULL << i)


# ==============================================================================
# Pure C Scoring Kernel (exact mirror of balatro_ai/engine/scorer.py)
# ==============================================================================
cdef inline int _eff_held_rank(const CardC* hc, bint is_mark_active, int rng_mode) noexcept nogil:
    if hc.hidden:
        if is_mark_active:
            return 10
        if rng_mode == RNG_MIN:
            return 2
        if rng_mode == RNG_MAX:
            return 14
        return 5
    return hc.rank_id


cdef inline double _eff_held_chips(const CardC* hc, bint is_mark_active, int rng_mode) noexcept nogil:
    if hc.hidden:
        if is_mark_active:
            return 10.0
        if rng_mode == RNG_MIN:
            return 2.0
        if rng_mode == RNG_MAX:
            return 11.0
        return 5.0
    return <double>hc.base_chips


cdef inline double _hook_threat(
    const CardC* hc,
    bint has_stm_ctx,
    bint has_baron_ctx,
    bint has_rf_ctx,
    bint has_bb_ctx,
    bint is_mark_active,
    bint smeared,
    int rng_mode,
) noexcept nogil:
    cdef double th = 0.0
    if (not hc.debuff) and (not hc.hidden) and (hc.enh == ENH_STEEL):
        th += 10.0
    if (not hc.debuff) and (not hc.hidden) and (hc.enh != ENH_STONE) and hc.rank_id == 12 and has_stm_ctx:
        th += 8.0
    if (not hc.debuff) and (not hc.hidden) and (hc.enh != ENH_STONE) and hc.rank_id == 13 and has_baron_ctx:
        th += 8.0
    if (not hc.debuff) and hc.seal == SEAL_RED:
        th += 4.0
    if has_rf_ctx and (not _card_is_stone(hc)) and (not hc.debuff):
        th += <double>_eff_held_rank(hc, is_mark_active, rng_mode) * 0.25
    if has_bb_ctx and (
        hc.hidden
        or not (
            _card_is_suit(hc, SUIT_CLUBS, smeared, 1)
            or _card_is_suit(hc, SUIT_SPADES, smeared, 1)
        )
    ):
        th -= 50.0
    return th


cdef inline bint _scorer_card_is_face(const CardC* c, bint pareidolia, bint is_mark_active) noexcept nogil:
    return _card_is_face(c, pareidolia, 0) or (is_mark_active and c.hidden and (not c.debuff))


cdef void _simulate_once_c(
    const StateC* st,
    const CardC* played,
    int n_played,
    const CardC* held,
    int n_held,
    const JokerC* jokers,
    int n_jokers,
    int rng_mode,
    bint hook_rf_drop,
    const EvalOutC* pre_eval,
    ScoreOutC* out,
) noexcept nogil:
    # Stack buffers for normal cases, heap fallback for oversized tests
    cdef bint s_active[MAX_STACK_JOKERS]
    cdef int s_eff_idx[MAX_STACK_JOKERS]
    cdef double s_temp_mult[MAX_STACK_JOKERS]
    cdef double s_temp_chips[MAX_STACK_JOKERS]
    cdef double s_temp_xmult[MAX_STACK_JOKERS]
    cdef bint s_has_tm[MAX_STACK_JOKERS]
    cdef bint s_has_tc[MAX_STACK_JOKERS]
    cdef bint s_has_txm[MAX_STACK_JOKERS]
    cdef double s_holo_extra[MAX_STACK_JOKERS]
    cdef double s_wee_extra[MAX_STACK_JOKERS]
    cdef double s_lc_extra[MAX_STACK_JOKERS]
    cdef int s_baseball_src[MAX_STACK_JOKERS]
    cdef int s_baseball_eff[MAX_STACK_JOKERS]

    cdef bint* active_list = s_active
    cdef int* eff_idx_list = s_eff_idx
    cdef double* temp_mult = s_temp_mult
    cdef double* temp_chips = s_temp_chips
    cdef double* temp_xmult = s_temp_xmult
    cdef bint* has_tm = s_has_tm
    cdef bint* has_tc = s_has_tc
    cdef bint* has_txm = s_has_txm
    cdef double* holo_extra = s_holo_extra
    cdef double* wee_extra = s_wee_extra
    cdef double* lc_extra = s_lc_extra
    cdef int* bb_src = s_baseball_src
    cdef int* bb_eff = s_baseball_eff
    cdef bint heap_jokers = 0

    if n_jokers > MAX_STACK_JOKERS:
        heap_jokers = 1
        active_list = <bint*>malloc(n_jokers * sizeof(bint))
        eff_idx_list = <int*>malloc(n_jokers * sizeof(int))
        temp_mult = <double*>malloc(n_jokers * sizeof(double))
        temp_chips = <double*>malloc(n_jokers * sizeof(double))
        temp_xmult = <double*>malloc(n_jokers * sizeof(double))
        has_tm = <bint*>malloc(n_jokers * sizeof(bint))
        has_tc = <bint*>malloc(n_jokers * sizeof(bint))
        has_txm = <bint*>malloc(n_jokers * sizeof(bint))
        holo_extra = <double*>malloc(n_jokers * sizeof(double))
        wee_extra = <double*>malloc(n_jokers * sizeof(double))
        lc_extra = <double*>malloc(n_jokers * sizeof(double))
        bb_src = <int*>malloc(n_jokers * sizeof(int))
        bb_eff = <int*>malloc(n_jokers * sizeof(int))

    cdef int i, j_idx, e_idx, sc_idx, rep, r_i
    cdef int active_oops_cnt = 0
    cdef bint any_hidden_jokers = 0
    cdef bint four_fingers = 0
    cdef bint shortcut = 0
    cdef bint smeared = 0
    cdef bint splash = 0
    cdef bint pareidolia = 0
    cdef bint has_eff_stone = 0
    cdef bint has_eff_steel = 0
    cdef bint has_eff_drivers = 0
    cdef bint has_eff_baseball = 0
    cdef bint has_eff_mime = 0
    cdef bint has_stm_ctx = 0
    cdef bint has_baron_ctx = 0
    cdef bint has_rf_ctx = 0
    cdef bint has_rp_ctx = 0
    cdef bint has_bb_ctx = 0
    cdef int jk_raw, jk_eff, total_sell_cost = 0, stencil_slots = 0, n_bb_trigs = 0

    for i in range(n_jokers):
        active_list[i] = 0
        eff_idx_list[i] = -1
        has_tm[i] = 0
        has_tc[i] = 0
        has_txm[i] = 0
        temp_mult[i] = 0.0
        temp_chips[i] = 0.0
        temp_xmult[i] = 1.0
        holo_extra[i] = 0.0
        wee_extra[i] = 0.0
        lc_extra[i] = 0.0

        if jokers[i].hidden:
            any_hidden_jokers = 1
        else:
            total_sell_cost += jokers[i].sell_cost
            if jokers[i].key_id == JK_STENCIL:
                stencil_slots += 1

        if (not jokers[i].hidden) and (not jokers[i].debuff):
            active_list[i] = 1
            jk_raw = jokers[i].key_id
            if jk_raw == JK_OOPS:
                active_oops_cnt += 1
            elif jk_raw == JK_FOUR_FINGERS:
                four_fingers = 1
            elif jk_raw == JK_SHORTCUT:
                shortcut = 1
            elif jk_raw == JK_SMEARED:
                smeared = 1
            elif jk_raw == JK_SPLASH:
                splash = 1
            elif jk_raw == JK_PAREIDOLIA:
                pareidolia = 1
            elif jk_raw == JK_SHOOT_THE_MOON:
                has_stm_ctx = 1
            elif jk_raw == JK_BARON:
                has_baron_ctx = 1
            elif jk_raw == JK_RAISED_FIST:
                has_rf_ctx = 1
            elif jk_raw == JK_RESERVED_PARKING:
                has_rp_ctx = 1
            elif jk_raw == JK_BLACKBOARD:
                has_bb_ctx = 1

            if jk_raw == JK_BLUEPRINT or jk_raw == JK_BRAINSTORM:
                e_idx = _resolve_bp_c(jokers, n_jokers, i)
                if e_idx >= 0:
                    eff_idx_list[i] = jokers[e_idx].obj_idx
            else:
                e_idx = i
                eff_idx_list[i] = i

            if e_idx >= 0:
                jk_eff = jokers[e_idx].key_id
                if jk_eff == JK_STONE:
                    has_eff_stone = 1
                elif jk_eff == JK_STEEL_JOKER:
                    has_eff_steel = 1
                elif jk_eff == JK_DRIVERS_LICENSE:
                    has_eff_drivers = 1
                elif jk_eff == JK_BASEBALL:
                    has_eff_baseball = 1
                    bb_src[n_bb_trigs] = i
                    bb_eff[n_bb_trigs] = e_idx
                    n_bb_trigs += 1
                elif jk_eff == JK_MIME:
                    has_eff_mime = 1

    stencil_slots += (st.joker_slots - n_jokers)

    cdef double oops_mult = ldexp(1.0, active_oops_cnt)
    cdef double live_oops
    cdef double prob_normal
    if st.has_raw_or_headless:
        if st.state_jokers_any_hidden and (not any_hidden_jokers):
            prob_normal = st.probabilities_normal
        else:
            live_oops = ldexp(1.0, st.state_live_oops_cnt)
            if live_oops < 1.0:
                live_oops = 1.0
            prob_normal = st.probabilities_normal * (oops_mult / live_oops)
    else:
        prob_normal = st.probabilities_normal * oops_mult

    cdef bint is_mark_active = st.effective_blind_active and (st.blind_key_id == BL_MARK)
    cdef EvalOutC ev
    if pre_eval != NULL:
        ev = pre_eval[0]
    else:
        _evaluate_hand_c(
            played, n_played, four_fingers, shortcut, smeared, splash,
            (is_mark_active and (not pareidolia)), &ev
        )

    cdef int hand_id = ev.top_id
    out.hand_id = hand_id
    out.scoring_mask = ev.scoring_mask
    out.vampired_mask = 0ULL
    out.gold_masked_mask = 0ULL

    # Check blind_debuffs_hand
    cdef bint debuffed = 0
    if st.effective_blind_active:
        if st.deb_hand_id >= 0 and ((ev.hand_mask >> st.deb_hand_id) & 1U):
            debuffed = 1
        elif st.deb_h_size_ge > 0 and n_played < st.deb_h_size_ge:
            debuffed = 1
        elif st.deb_h_size_le > 0 and n_played > st.deb_h_size_le:
            debuffed = 1
        elif st.blind_key_id == BL_PSYCHIC and n_played < 5:
            debuffed = 1
        elif st.blind_key_id == BL_EYE and st.hand_present[hand_id] and st.hand_played_this_round[hand_id] > 0:
            debuffed = 1
        elif st.blind_key_id == BL_MOUTH and st.blind_only_hand_id >= 0 and st.blind_only_hand_id != hand_id:
            debuffed = 1

    cdef double deb_dollars = 0.0
    if debuffed:
        if st.effective_blind_active and st.blind_boss:
            for j_idx in range(n_jokers):
                if active_list[j_idx] and eff_idx_list[j_idx] >= 0:
                    e_idx = eff_idx_list[j_idx]
                    if jokers[e_idx].key_id == JK_MATADOR:
                        deb_dollars += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 8.0
        out.min_score_dbl = 0.0
        out.expected_score = 0.0
        out.max_score_dbl = 0.0
        out.debuffed_hand = 1
        out.expected_dollars = deb_dollars
        out.glass_count = 0
        out.resets_rtb = 0
        out.resets_obelisk = 0
        out.before_mult_gain = 0.0
        out.before_chips_gain = 0.0
        out.before_xmult_gain = 0.0
        if heap_jokers:
            free(active_list); free(eff_idx_list); free(temp_mult); free(temp_chips); free(temp_xmult)
            free(has_tm); free(has_tc); free(has_txm); free(holo_extra); free(wee_extra); free(lc_extra)
            free(bb_src); free(bb_eff)
        return

    cdef double base_chips = st.hand_chips[hand_id] if st.hand_present[hand_id] else 10.0
    cdef double base_mult = st.hand_mult[hand_id] if st.hand_present[hand_id] else 1.0
    cdef double l_chips_h = st.hand_l_chips[hand_id] if st.hand_present[hand_id] else 10.0
    cdef double l_mult_h = st.hand_l_mult[hand_id] if st.hand_present[hand_id] else 1.0
    cdef int level = st.hand_level[hand_id] if st.hand_present[hand_id] else 1
    cdef int played_total = st.hand_played[hand_id] if st.hand_present[hand_id] else 0
    cdef int played_this_round = st.hand_played_this_round[hand_id] if st.hand_present[hand_id] else 0

    cdef bint blind_triggered = 0
    cdef bint boss_active = st.effective_blind_active and st.blind_boss
    cdef int bkey = st.blind_key_id if boss_active else BL_NONE

    if st.effective_blind_active and st.blind_key_id == BL_ARM and level > 1:
        base_chips = base_chips - l_chips_h
        if base_chips < 0.0:
            base_chips = 0.0
        base_mult = base_mult - l_mult_h
        if base_mult < 1.0:
            base_mult = 1.0
        level -= 1
        blind_triggered = 1

    if boss_active:
        if bkey == BL_FLINT:
            blind_triggered = 1
        elif bkey == BL_PSYCHIC and n_played < 5:
            blind_triggered = 1
        elif bkey in (BL_HEAD, BL_GOAD, BL_WINDOW, BL_CLUB, BL_PLANT, BL_PILLAR, BL_FINAL_LEAF):
            for i in range(n_played):
                if played[i].debuff:
                    blind_triggered = 1
                    break

    cdef bint resets_rtb = 0
    cdef bint resets_obelisk = 0
    cdef double before_mult_gain = 0.0
    cdef double before_chips_gain = 0.0
    cdef double before_xmult_gain = 0.0
    cdef double expected_dollars = 0.0
    cdef double live_money = <double>st.money

    cdef bint is_hook = st.effective_blind_active and (st.blind_key_id == BL_HOOK) and (n_held > 0)
    if is_hook and boss_active:
        blind_triggered = 1
    cdef int hook_drop = (2 if n_held >= 2 else n_held) if is_hook else 0

    if st.effective_blind_active and st.blind_key_id == BL_OX:
        if st.ox_hand_id >= 0 and hand_id == st.ox_hand_id:
            if boss_active:
                blind_triggered = 1
            if live_money != 0.0:
                expected_dollars -= live_money
                live_money = 0.0

    if st.effective_blind_active and st.blind_key_id == BL_TOOTH:
        if boss_active:
            blind_triggered = 1
        expected_dollars -= <double>n_played
        live_money -= <double>n_played

    # Track scoring cards (local copy of played cards <= 32, or heap)
    cdef CardC s_sc_cards[MAX_STACK_CARDS]
    cdef int s_sc_orig_idx[MAX_STACK_CARDS]
    cdef CardC* sc_cards = s_sc_cards
    cdef int* sc_orig_idx = s_sc_orig_idx
    cdef bint heap_sc = 0
    if n_played > MAX_STACK_CARDS:
        heap_sc = 1
        sc_cards = <CardC*>malloc(n_played * sizeof(CardC))
        sc_orig_idx = <int*>malloc(n_played * sizeof(int))

    cdef int n_sc = 0
    for i in range(n_played):
        if i < 64 and ((ev.scoring_mask >> i) & 1ULL):
            sc_cards[n_sc] = played[i]
            sc_orig_idx[n_sc] = i
            n_sc += 1

    # Stage 1: context.before Jokers
    cdef CardC s_dna_copies[MAX_STACK_JOKERS]
    cdef CardC* dna_copies = s_dna_copies
    cdef bint heap_dna = 0
    if n_jokers > MAX_STACK_JOKERS:
        heap_dna = 1
        dna_copies = <CardC*>malloc(n_jokers * sizeof(CardC))
    cdef int n_dna = 0
    cdef int dna_added = 0
    cdef unsigned long long vamp_mask = 0ULL
    cdef unsigned long long gold_mask = 0ULL

    cdef bint is_bp, has_face, other_ge, has_enh
    cdef double delta, base_green, odds, p, xm, dol_ev
    cdef int cnt, td_id

    for j_idx in range(n_jokers):
        if not active_list[j_idx]:
            continue
        e_idx = eff_idx_list[j_idx]
        if e_idx < 0:
            continue
        is_bp = (jokers[j_idx].key_id == JK_BLUEPRINT or jokers[j_idx].key_id == JK_BRAINSTORM)
        jk_eff = jokers[e_idx].key_id

        if not is_bp:
            if jk_eff == JK_TROUSERS and (((ev.hand_mask >> HAND_TWO_PAIR) & 1U) or ((ev.hand_mask >> HAND_FULL_HOUSE) & 1U)):
                delta = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 2.0
                temp_mult[j_idx] = jokers[e_idx].mult + delta
                has_tm[j_idx] = 1
                before_mult_gain += delta
            elif jk_eff == JK_SQUARE and n_played == 4:
                delta = jokers[e_idx].ex_chip_mod
                temp_chips[j_idx] = jokers[e_idx].ex_chips + delta
                has_tc[j_idx] = 1
                before_chips_gain += delta
            elif jk_eff == JK_RUNNER and ((ev.hand_mask >> HAND_STRAIGHT) & 1U):
                delta = jokers[e_idx].ex_chip_mod
                temp_chips[j_idx] = jokers[e_idx].ex_chips + delta
                has_tc[j_idx] = 1
                before_chips_gain += delta
            elif jk_eff == JK_RIDE_THE_BUS:
                has_face = 0
                for sc_idx in range(n_sc):
                    if _scorer_card_is_face(&sc_cards[sc_idx], pareidolia, is_mark_active):
                        has_face = 1
                        break
                if has_face:
                    resets_rtb = 1
                    temp_mult[j_idx] = 0.0
                    has_tm[j_idx] = 1
                else:
                    delta = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 1.0
                    temp_mult[j_idx] = jokers[e_idx].mult + delta
                    has_tm[j_idx] = 1
                    before_mult_gain += delta
            elif jk_eff == JK_OBELISK:
                other_ge = 0
                for i in range(12):
                    if i != hand_id and st.hand_present[i] and st.hand_visible[i] and st.hand_played[i] >= (played_total + 1):
                        other_ge = 1
                        break
                if not other_ge:
                    resets_obelisk = 1
                    temp_xmult[j_idx] = 1.0
                    has_txm[j_idx] = 1
                else:
                    delta = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 0.2
                    temp_xmult[j_idx] = jokers[e_idx].x_mult + delta
                    has_txm[j_idx] = 1
                    before_xmult_gain += delta
            elif jk_eff == JK_GREEN_JOKER:
                delta = jokers[e_idx].ex_hand_add
                base_green = jokers[e_idx].mult - (1.0 if is_hook else 0.0)
                if base_green < 0.0:
                    base_green = 0.0
                temp_mult[j_idx] = base_green + delta
                has_tm[j_idx] = 1
                before_mult_gain += delta
            elif jk_eff == JK_VAMPIRE:
                cnt = 0
                for sc_idx in range(n_sc):
                    if sc_idx >= 64:
                        break
                    has_enh = (sc_cards[sc_idx].enh != ENH_NONE and not ((vamp_mask >> sc_idx) & 1ULL)) or ((gold_mask >> sc_idx) & 1ULL)
                    if has_enh and (not sc_cards[sc_idx].debuff):
                        vamp_mask |= (1ULL << sc_idx)
                        gold_mask &= ~(1ULL << sc_idx)
                        cnt += 1
                if cnt > 0:
                    delta = (jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 0.1) * <double>cnt
                    temp_xmult[j_idx] = jokers[e_idx].x_mult + delta
                    has_txm[j_idx] = 1
                    before_xmult_gain += delta
            elif jk_eff == JK_MIDAS_MASK:
                for sc_idx in range(n_sc):
                    if sc_idx >= 64:
                        break
                    if _scorer_card_is_face(&sc_cards[sc_idx], pareidolia, is_mark_active):
                        gold_mask |= (1ULL << sc_idx)
                        vamp_mask &= ~(1ULL << sc_idx)

        # Blueprint-compatible before triggers
        if jk_eff == JK_SPACE:
            odds = jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num != 0.0) else 4.0
            p = prob_normal / odds
            if p > 1.0:
                p = 1.0
            if rng_mode == RNG_MAX or p >= 1.0:
                base_chips += l_chips_h
                base_mult += l_mult_h
            elif rng_mode == RNG_EXP and p > 0.0:
                base_chips += p * l_chips_h
                base_mult += p * l_mult_h
        elif jk_eff == JK_DNA and st.hands_played == 0 and n_played == 1:
            dna_copies[n_dna] = played[0]
            # Check if played[0] (which is sc_cards[0] if n_sc > 0) was vampired or gold_masked
            if n_sc > 0 and sc_orig_idx[0] == 0:
                if (vamp_mask >> 0) & 1ULL:
                    dna_copies[n_dna].enh = ENH_NONE
                elif (gold_mask >> 0) & 1ULL:
                    dna_copies[n_dna].enh = ENH_GOLD
            n_dna += 1
            dna_added += 1
        elif jk_eff == JK_TODO_LIST:
            td_id = jokers[e_idx].todo_hand_id if jokers[e_idx].todo_hand_id >= 0 else st.todo_hand_id
            if td_id == hand_id:
                expected_dollars += jokers[e_idx].ex_dollars
                live_money += jokers[e_idx].ex_dollars

    if dna_added > 0:
        for j_idx in range(n_jokers):
            if active_list[j_idx] and jokers[j_idx].key_id == JK_HOLOGRAM:
                delta = (jokers[j_idx].extra_num if (jokers[j_idx].has_extra_num and jokers[j_idx].extra_num != 0.0) else 0.25) * <double>dna_added
                holo_extra[j_idx] = delta
                before_xmult_gain += delta

    # Apply Vampire / Midas enhancements to sc_cards
    out.vampired_mask = 0ULL
    out.gold_masked_mask = 0ULL
    if vamp_mask != 0ULL or gold_mask != 0ULL:
        for sc_idx in range(n_sc):
            if sc_idx >= 64 or sc_orig_idx[sc_idx] >= 64:
                continue
            if (vamp_mask >> sc_idx) & 1ULL:
                sc_cards[sc_idx].enh = ENH_NONE
                out.vampired_mask |= (1ULL << sc_orig_idx[sc_idx])
            elif (gold_mask >> sc_idx) & 1ULL:
                sc_cards[sc_idx].enh = ENH_GOLD
                out.gold_masked_mask |= (1ULL << sc_orig_idx[sc_idx])

    # Stage 2: The Flint
    cdef double chips = base_chips
    cdef double mult = base_mult
    if st.effective_blind_active and st.blind_key_id == BL_FLINT:
        mult = floor(mult * 0.5 + 0.5)
        if mult < 1.0:
            mult = 1.0
        chips = floor(chips * 0.5 + 0.5)
        if chips < 0.0:
            chips = 0.0

    # Stage 3: Played scoring cards left-to-right with retriggers
    cdef double s_hiker_bonus[MAX_STACK_CARDS]
    cdef double* hiker_bonus = s_hiker_bonus
    if heap_sc:
        hiker_bonus = <double*>malloc(n_played * sizeof(double))
    for i in range(n_sc):
        hiker_bonus[i] = 0.0

    cdef int first_face_sc_idx = -1
    for sc_idx in range(n_sc):
        if _scorer_card_is_face(&sc_cards[sc_idx], pareidolia, is_mark_active):
            first_face_sc_idx = sc_idx
            break

    cdef int glass_count = 0
    cdef int eff_enh, reps, c_base, c_enh_bonus
    cdef bint card_has_rank
    cdef double p_mult, p_dol, p_any, lucky_trig, xm_tr

    for sc_idx in range(n_sc):
        if sc_cards[sc_idx].debuff:
            continue
        if (not sc_cards[sc_idx].hidden) and sc_cards[sc_idx].enh == ENH_GLASS:
            glass_count += 1

        eff_enh = sc_cards[sc_idx].enh
        card_has_rank = (eff_enh != ENH_STONE) and (not sc_cards[sc_idx].hidden)

        reps = 1
        if sc_cards[sc_idx].seal == SEAL_RED:
            reps += 1
        for j_idx in range(n_jokers):
            if not active_list[j_idx]:
                continue
            e_idx = eff_idx_list[j_idx]
            if e_idx < 0:
                continue
            jk_eff = jokers[e_idx].key_id
            if jk_eff == JK_SOCK_AND_BUSKIN and _scorer_card_is_face(&sc_cards[sc_idx], pareidolia, is_mark_active):
                reps += <int>jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num != 0.0) else 1
            elif jk_eff == JK_HANGING_CHAD and sc_idx == 0:
                reps += <int>jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num != 0.0) else 2
            elif jk_eff == JK_DUSK and st.hands_left <= 1:
                reps += <int>jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num != 0.0) else 1
            elif jk_eff == JK_SELZER and (<int>(jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 1.0)) > 0:
                reps += 1
            elif jk_eff == JK_HACK and card_has_rank and (2 <= sc_cards[sc_idx].rank_id <= 5):
                reps += <int>jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num != 0.0) else 1

        for rep in range(reps):
            c_base = 0 if eff_enh == ENH_STONE else (10 if (is_mark_active and sc_cards[sc_idx].hidden and (not sc_cards[sc_idx].debuff)) else sc_cards[sc_idx].base_chips)
            c_enh_bonus = 30 if eff_enh == ENH_BONUS else (50 if eff_enh == ENH_STONE else 0)
            chips += <double>(c_base + c_enh_bonus + sc_cards[sc_idx].bonus_chips) + hiker_bonus[sc_idx]

            if eff_enh == ENH_LUCKY:
                p_mult = prob_normal / 5.0
                if p_mult > 1.0:
                    p_mult = 1.0
                p_dol = prob_normal / 15.0
                if p_dol > 1.0:
                    p_dol = 1.0
                if rng_mode == RNG_MAX:
                    mult += 20.0
                    expected_dollars += 20.0
                    live_money += 20.0
                elif rng_mode == RNG_EXP:
                    mult += 20.0 * p_mult
                    dol_ev = 20.0 * p_dol
                    expected_dollars += dol_ev
                    live_money += dol_ev
                else:
                    if p_mult >= 1.0:
                        mult += 20.0
                    if p_dol >= 1.0:
                        expected_dollars += 20.0
                        live_money += 20.0
                p_any = 1.0 - (1.0 - p_mult) * (1.0 - p_dol)
                if rng_mode == RNG_MAX or p_any >= 1.0:
                    lucky_trig = 1.0
                elif rng_mode == RNG_EXP:
                    lucky_trig = p_any
                else:
                    lucky_trig = 0.0
                if lucky_trig > 0.0:
                    for i in range(n_jokers):
                        if (not jokers[i].hidden) and (not jokers[i].debuff) and jokers[i].key_id == JK_LUCKY_CAT:
                            lc_extra[i] += (jokers[i].extra_num if jokers[i].has_extra_num else 0.25) * lucky_trig
            elif eff_enh == ENH_MULT:
                mult += 4.0

            if eff_enh == ENH_GLASS:
                mult *= 2.0

            if sc_cards[sc_idx].seal == SEAL_GOLD:
                expected_dollars += 3.0
                live_money += 3.0

            if sc_cards[sc_idx].edition == ED_FOIL:
                chips += 50.0
            elif sc_cards[sc_idx].edition == ED_HOLO:
                mult += 10.0
            elif sc_cards[sc_idx].edition == ED_POLY:
                mult *= 1.5

            for j_idx in range(n_jokers):
                if not active_list[j_idx]:
                    continue
                e_idx = eff_idx_list[j_idx]
                if e_idx < 0:
                    continue
                is_bp = (jokers[j_idx].key_id == JK_BLUEPRINT or jokers[j_idx].key_id == JK_BRAINSTORM)
                jk_eff = jokers[e_idx].key_id

                if jk_eff == JK_HIKER:
                    hiker_bonus[sc_idx] += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 5.0
                elif jk_eff == JK_WEE and (not is_bp) and card_has_rank and sc_cards[sc_idx].rank_id == 2:
                    delta = jokers[e_idx].ex_chip_mod
                    wee_extra[j_idx] += delta
                    before_chips_gain += delta
                elif jk_eff == JK_PHOTOGRAPH and sc_idx == first_face_sc_idx:
                    mult *= jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 2.0
                elif jk_eff == JK_IDOL:
                    if st.idol_rank_id > 0 and st.idol_suit_id > 0 and card_has_rank and sc_cards[sc_idx].rank_id == st.idol_rank_id and _card_is_suit(&sc_cards[sc_idx], st.idol_suit_id, smeared, 0):
                        mult *= jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 2.0
                elif jk_eff == JK_SCARY_FACE and _scorer_card_is_face(&sc_cards[sc_idx], pareidolia, is_mark_active):
                    chips += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 30.0
                elif jk_eff == JK_SMILEY and _scorer_card_is_face(&sc_cards[sc_idx], pareidolia, is_mark_active):
                    mult += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 5.0
                elif jk_eff == JK_TICKET and eff_enh == ENH_GOLD:
                    dol_ev = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 4.0
                    expected_dollars += dol_ev
                    live_money += dol_ev
                elif jk_eff == JK_SCHOLAR and card_has_rank and sc_cards[sc_idx].rank_id == 14:
                    chips += jokers[e_idx].ex_chips
                    mult += jokers[e_idx].ex_mult
                elif jk_eff == JK_WALKIE_TALKIE and card_has_rank and (sc_cards[sc_idx].rank_id == 4 or sc_cards[sc_idx].rank_id == 10):
                    chips += jokers[e_idx].ex_chips
                    mult += jokers[e_idx].ex_mult
                elif jk_eff == JK_BUSINESS and _scorer_card_is_face(&sc_cards[sc_idx], pareidolia, is_mark_active):
                    odds = jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num != 0.0) else 2.0
                    p = prob_normal / odds
                    if p > 1.0:
                        p = 1.0
                    if rng_mode == RNG_MAX or p >= 1.0:
                        expected_dollars += 2.0
                        live_money += 2.0
                    elif rng_mode == RNG_EXP:
                        dol_ev = 2.0 * p
                        expected_dollars += dol_ev
                        live_money += dol_ev
                elif jk_eff == JK_FIBONACCI and card_has_rank and sc_cards[sc_idx].rank_id in (2, 3, 5, 8, 14):
                    mult += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 8.0
                elif jk_eff == JK_EVEN_STEVEN and card_has_rank and 2 <= sc_cards[sc_idx].rank_id <= 10 and (sc_cards[sc_idx].rank_id % 2 == 0):
                    mult += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 4.0
                elif jk_eff == JK_ODD_TODD and card_has_rank and ((2 <= sc_cards[sc_idx].rank_id <= 10 and (sc_cards[sc_idx].rank_id % 2 == 1)) or sc_cards[sc_idx].rank_id == 14):
                    chips += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 31.0
                elif jk_eff == JK_GREEDY_JOKER or jk_eff == JK_LUSTY_JOKER or jk_eff == JK_WRATHFUL_JOKER or jk_eff == JK_GLUTTENOUS_JOKER:
                    if _card_is_suit(&sc_cards[sc_idx], jokers[e_idx].ex_suit_id, smeared, 0):
                        mult += jokers[e_idx].ex_s_mult
                elif jk_eff == JK_ROUGH_GEM and _card_is_suit(&sc_cards[sc_idx], SUIT_DIAMONDS, smeared, 0):
                    dol_ev = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 1.0
                    expected_dollars += dol_ev
                    live_money += dol_ev
                elif jk_eff == JK_ONYX_AGATE and _card_is_suit(&sc_cards[sc_idx], SUIT_CLUBS, smeared, 0):
                    mult += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 7.0
                elif jk_eff == JK_ARROWHEAD and _card_is_suit(&sc_cards[sc_idx], SUIT_SPADES, smeared, 0):
                    chips += jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 50.0
                elif jk_eff == JK_BLOODSTONE and _card_is_suit(&sc_cards[sc_idx], SUIT_HEARTS, smeared, 0):
                    odds = jokers[e_idx].ex_odds if jokers[e_idx].ex_odds != 0.0 else 2.0
                    xm = jokers[e_idx].ex_xmult
                    p = prob_normal / odds
                    if p > 1.0:
                        p = 1.0
                    if rng_mode == RNG_MAX or p >= 1.0:
                        mult *= xm
                    elif rng_mode == RNG_EXP:
                        mult *= (1.0 - p) + p * xm
                elif jk_eff == JK_ANCIENT:
                    if st.ancient_suit_id > 0 and _card_is_suit(&sc_cards[sc_idx], st.ancient_suit_id, smeared, 0):
                        mult *= jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 1.5
                elif jk_eff == JK_TRIBOULET:
                    xm_tr = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 2.0
                    if card_has_rank and (sc_cards[sc_idx].rank_id == 12 or sc_cards[sc_idx].rank_id == 13):
                        mult *= xm_tr
                    elif is_mark_active and sc_cards[sc_idx].hidden and (not sc_cards[sc_idx].debuff):
                        if rng_mode == RNG_MAX:
                            mult *= xm_tr
                        elif rng_mode == RNG_EXP:
                            mult *= (1.0 / 3.0) + (2.0 / 3.0) * xm_tr

    # Stage 4: Held-in-hand cards left-to-right with retriggers
    cdef int max_eh = n_held + n_dna
    cdef CardC s_eh[MAX_STACK_HELD]
    cdef bint s_is_dna[MAX_STACK_HELD]
    cdef bint s_rf_act[MAX_STACK_HELD]
    cdef double s_rf_nom[MAX_STACK_HELD]
    cdef double s_rf_w[MAX_STACK_HELD]

    cdef CardC* eff_held = s_eh
    cdef bint* eh_is_dna = s_is_dna
    cdef bint* rf_act = s_rf_act
    cdef double* rf_nom = s_rf_nom
    cdef double* rf_w = s_rf_w
    cdef bint heap_eh = 0
    if max_eh > MAX_STACK_HELD:
        heap_eh = 1
        eff_held = <CardC*>malloc(max_eh * sizeof(CardC))
        eh_is_dna = <bint*>malloc(max_eh * sizeof(bint))
        rf_act = <bint*>malloc(max_eh * sizeof(bint))
        rf_nom = <double*>malloc(max_eh * sizeof(double))
        rf_w = <double*>malloc(max_eh * sizeof(double))

    cdef int n_eh = 0
    cdef double hook_keep_prob = 1.0
    cdef int drop_idx1 = -1, drop_idx2 = -1
    cdef int cur_best_st, cur_best_rk, cand_st, cand_rk
    cdef double cur_best_th, cand_th
    cdef bint better

    if is_hook:
        if n_held <= 2:
            for i in range(n_dna):
                eff_held[n_eh] = dna_copies[i]
                eh_is_dna[n_eh] = 1
                n_eh += 1
        elif rng_mode == RNG_MIN:
            # Find top 2 to drop (reverse=True)
            for pass_k in range(2):
                cur_best_st = -1
                cur_best_rk = -9999
                cur_best_th = -1e18
                for i in range(n_held):
                    if i == drop_idx1:
                        continue
                    cand_th = _hook_threat(&held[i], has_stm_ctx, has_baron_ctx, has_rf_ctx, has_bb_ctx, is_mark_active, smeared, rng_mode)
                    if hook_rf_drop:
                        cand_st = 1 if _card_is_stone(&held[i]) else 0
                        cand_rk = _eff_held_rank(&held[i], is_mark_active, rng_mode)
                        better = (
                            (cand_st > cur_best_st)
                            or (cand_st == cur_best_st and cand_rk > cur_best_rk)
                            or (cand_st == cur_best_st and cand_rk == cur_best_rk and cand_th > cur_best_th)
                        )
                    else:
                        cand_st = 0
                        cand_rk = 0
                        better = (cand_th > cur_best_th)
                    if (pass_k == 0 and drop_idx1 < 0) or (pass_k == 1 and drop_idx2 < 0) or better:
                        cur_best_st = cand_st
                        cur_best_rk = cand_rk
                        cur_best_th = cand_th
                        if pass_k == 0:
                            drop_idx1 = i
                        else:
                            drop_idx2 = i
            for i in range(n_held):
                if i != drop_idx1 and i != drop_idx2:
                    eff_held[n_eh] = held[i]
                    eh_is_dna[n_eh] = 0
                    n_eh += 1
            for i in range(n_dna):
                eff_held[n_eh] = dna_copies[i]
                eh_is_dna[n_eh] = 1
                n_eh += 1
        elif rng_mode == RNG_MAX:
            # Find bottom 2 to drop (reverse=False)
            for pass_k in range(2):
                cur_best_st = 99
                cur_best_rk = 9999
                cur_best_th = 1e18
                for i in range(n_held):
                    if i == drop_idx1:
                        continue
                    cand_th = _hook_threat(&held[i], has_stm_ctx, has_baron_ctx, has_rf_ctx, has_bb_ctx, is_mark_active, smeared, rng_mode)
                    if hook_rf_drop:
                        cand_st = 1 if _card_is_stone(&held[i]) else 0
                        cand_rk = _eff_held_rank(&held[i], is_mark_active, rng_mode)
                        cand_th = -cand_th
                        better = (
                            (cand_st < cur_best_st)
                            or (cand_st == cur_best_st and cand_rk < cur_best_rk)
                            or (cand_st == cur_best_st and cand_rk == cur_best_rk and cand_th < cur_best_th)
                        )
                    else:
                        cand_st = 0
                        cand_rk = 0
                        better = (cand_th < cur_best_th)
                    if (pass_k == 0 and drop_idx1 < 0) or (pass_k == 1 and drop_idx2 < 0) or better:
                        cur_best_st = cand_st
                        cur_best_rk = cand_rk
                        cur_best_th = cand_th
                        if pass_k == 0:
                            drop_idx1 = i
                        else:
                            drop_idx2 = i
            for i in range(n_held):
                if i != drop_idx1 and i != drop_idx2:
                    eff_held[n_eh] = held[i]
                    eh_is_dna[n_eh] = 0
                    n_eh += 1
            for i in range(n_dna):
                eff_held[n_eh] = dna_copies[i]
                eh_is_dna[n_eh] = 1
                n_eh += 1
        else:
            for i in range(n_held):
                eff_held[n_eh] = held[i]
                eh_is_dna[n_eh] = 0
                n_eh += 1
            for i in range(n_dna):
                eff_held[n_eh] = dna_copies[i]
                eh_is_dna[n_eh] = 1
                n_eh += 1
            hook_keep_prob = <double>(n_held - 2) / <double>n_held
    else:
        for i in range(n_held):
            eff_held[n_eh] = held[i]
            eh_is_dna[n_eh] = 0
            n_eh += 1
        for i in range(n_dna):
            eff_held[n_eh] = dna_copies[i]
            eh_is_dna[n_eh] = 1
            n_eh += 1

    for i in range(n_eh):
        rf_act[i] = 0
        rf_nom[i] = 0.0
        rf_w[i] = 0.0

    cdef bint has_hidden_held = 0
    for i in range(n_eh):
        if eff_held[i].hidden:
            has_hidden_held = 1
            break

    # Precompute Raised Fist
    cdef int s_rf_idx[MAX_STACK_HELD]
    cdef int s_rf_rk[MAX_STACK_HELD]
    cdef int* rf_c_idx = s_rf_idx
    cdef int* rf_c_rk = s_rf_rk
    cdef int n_rf_c = 0
    cdef int dna_best_rk = 9999, dna_best_pos = -1, dna_eh_idx = -1
    cdef int n_lt, total_comb, r_lim, key_rk, key_pos, tmp_rk, tmp_i, j_sort
    cdef int best_id_val, raised_nominal, raised_fist_idx, last_hid_idx, hidden_cap
    cdef double rf_weight

    if is_hook and n_held > 2 and has_rf_ctx and rng_mode == RNG_EXP:
        if heap_eh:
            rf_c_idx = <int*>malloc(n_held * sizeof(int))
            rf_c_rk = <int*>malloc(n_held * sizeof(int))
        for i in range(n_held):
            if not _card_is_stone(&held[i]):
                rf_c_idx[n_rf_c] = i
                rf_c_rk[n_rf_c] = _eff_held_rank(&held[i], is_mark_active, rng_mode)
                n_rf_c += 1
        # Sort rf_c by (rk asc, i desc)
        for i in range(1, n_rf_c):
            key_rk = rf_c_rk[i]
            key_pos = rf_c_idx[i]
            j_sort = i - 1
            while j_sort >= 0 and (
                rf_c_rk[j_sort] > key_rk
                or (rf_c_rk[j_sort] == key_rk and rf_c_idx[j_sort] < key_pos)
            ):
                rf_c_rk[j_sort + 1] = rf_c_rk[j_sort]
                rf_c_idx[j_sort + 1] = rf_c_idx[j_sort]
                j_sort -= 1
            rf_c_rk[j_sort + 1] = key_rk
            rf_c_idx[j_sort + 1] = key_pos

        for i in range(n_dna):
            if not _card_is_stone(&dna_copies[i]):
                tmp_rk = _eff_held_rank(&dna_copies[i], is_mark_active, rng_mode)
                if (dna_best_pos < 0) or (tmp_rk < dna_best_rk) or (tmp_rk == dna_best_rk and i > dna_best_pos):
                    dna_best_rk = tmp_rk
                    dna_best_pos = i
                    dna_eh_idx = n_held + i

        if dna_best_pos >= 0:
            n_lt = 0
            for i in range(n_rf_c):
                if rf_c_rk[i] < dna_best_rk:
                    n_lt += 1
                else:
                    break
            if n_lt == 0:
                rf_act[dna_eh_idx] = 1
                rf_nom[dna_eh_idx] = _eff_held_chips(&eff_held[dna_eh_idx], is_mark_active, rng_mode)
                rf_w[dna_eh_idx] = 1.0
            else:
                total_comb = _comb2(n_held, 2)
                r_lim = 3 if n_lt >= 3 else n_lt
                for r_i in range(r_lim):
                    tmp_i = rf_c_idx[r_i]
                    rf_act[tmp_i] = 1
                    rf_nom[tmp_i] = _eff_held_chips(&eff_held[tmp_i], is_mark_active, rng_mode)
                    rf_w[tmp_i] = <double>_comb2(n_held - 1 - r_i, 2 - r_i) / <double>total_comb
                if n_lt <= 2:
                    rf_act[dna_eh_idx] = 1
                    rf_nom[dna_eh_idx] = _eff_held_chips(&eff_held[dna_eh_idx], is_mark_active, rng_mode)
                    rf_w[dna_eh_idx] = <double>_comb2(n_held - n_lt, 2 - n_lt) / <double>total_comb
        elif n_rf_c > 0:
            total_comb = _comb2(n_held, 2)
            r_lim = 3 if n_rf_c >= 3 else n_rf_c
            for r_i in range(r_lim):
                tmp_i = rf_c_idx[r_i]
                rf_act[tmp_i] = 1
                rf_nom[tmp_i] = _eff_held_chips(&eff_held[tmp_i], is_mark_active, rng_mode)
                rf_w[tmp_i] = <double>_comb2(n_held - 1 - r_i, 2 - r_i) / <double>total_comb

        if heap_eh:
            free(rf_c_idx); free(rf_c_rk)
    else:
        best_id_val = 15
        raised_nominal = 0
        raised_fist_idx = -1
        for i in range(n_eh):
            if eff_held[i].hidden:
                continue
            if (not _card_is_stone(&eff_held[i])) and eff_held[i].rank_id <= best_id_val:
                best_id_val = eff_held[i].rank_id
                raised_nominal = eff_held[i].base_chips
                raised_fist_idx = i
        if has_hidden_held:
            last_hid_idx = -1
            for i in range(n_eh):
                if eff_held[i].hidden:
                    last_hid_idx = i
            if raised_fist_idx < 0:
                raised_fist_idx = last_hid_idx
            hidden_cap = 10 if is_mark_active else (2 if rng_mode == RNG_MIN else (11 if rng_mode == RNG_MAX else 5))
            if best_id_val == 15 or hidden_cap < raised_nominal:
                raised_nominal = hidden_cap
                raised_fist_idx = last_hid_idx
        if raised_fist_idx >= 0:
            if eh_is_dna[raised_fist_idx]:
                rf_weight = 1.0
            elif is_hook and n_held > 2 and rng_mode == RNG_EXP and has_hidden_held:
                rf_weight = hook_keep_prob
            else:
                rf_weight = 1.0
            rf_act[raised_fist_idx] = 1
            rf_nom[raised_fist_idx] = <double>raised_nominal
            rf_w[raised_fist_idx] = rf_weight

    # Evaluate held-in-hand cards
    cdef double hc_keep_prob, bar_x, mult_surv
    cdef bint hc_steel, has_effect
    for i in range(n_eh):
        hc_keep_prob = 1.0 if eh_is_dna[i] else hook_keep_prob
        if eff_held[i].hidden and (not is_mark_active) and (not rf_act[i]):
            continue
        hc_steel = (not eff_held[i].debuff) and (eff_held[i].enh == ENH_STEEL)
        has_effect = 0
        if hc_steel:
            has_effect = 1
        if (not _card_is_stone(&eff_held[i])) and (((not eff_held[i].hidden) and eff_held[i].rank_id == 13) or (is_mark_active and eff_held[i].hidden and (not eff_held[i].debuff))) and has_baron_ctx:
            has_effect = 1
        if (not _card_is_stone(&eff_held[i])) and (((not eff_held[i].hidden) and eff_held[i].rank_id == 12) or (is_mark_active and eff_held[i].hidden and (not eff_held[i].debuff))) and has_stm_ctx:
            has_effect = 1
        if rf_act[i] and has_rf_ctx:
            has_effect = 1
        if has_rp_ctx and _scorer_card_is_face(&eff_held[i], pareidolia, is_mark_active):
            has_effect = 1

        reps = 1
        if (not eff_held[i].debuff) and eff_held[i].seal == SEAL_RED:
            reps += 1
        if has_effect and has_eff_mime:
            for j_idx in range(n_jokers):
                if active_list[j_idx]:
                    e_idx = eff_idx_list[j_idx]
                    if e_idx >= 0 and jokers[e_idx].key_id == JK_MIME:
                        reps += <int>jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num != 0.0) else 1

        if hc_keep_prob < 1.0:
            mult_surv = mult
            for rep in range(reps):
                if hc_steel:
                    mult_surv *= 1.5
                if not eff_held[i].debuff:
                    for j_idx in range(n_jokers):
                        if not active_list[j_idx]:
                            continue
                        e_idx = eff_idx_list[j_idx]
                        if e_idx < 0:
                            continue
                        jk_eff = jokers[e_idx].key_id
                        if jk_eff == JK_SHOOT_THE_MOON and (not _card_is_stone(&eff_held[i])):
                            if (not eff_held[i].hidden) and eff_held[i].rank_id == 12:
                                mult_surv += 13.0
                            elif is_mark_active and eff_held[i].hidden:
                                if rng_mode == RNG_MAX:
                                    mult_surv += 13.0
                                elif rng_mode == RNG_EXP:
                                    mult_surv += 13.0 / 3.0
                        elif jk_eff == JK_BARON and (not _card_is_stone(&eff_held[i])):
                            bar_x = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 1.5
                            if (not eff_held[i].hidden) and eff_held[i].rank_id == 13:
                                mult_surv *= bar_x
                            elif is_mark_active and eff_held[i].hidden:
                                if rng_mode == RNG_MAX:
                                    mult_surv *= bar_x
                                elif rng_mode == RNG_EXP:
                                    mult_surv *= 1.0 + (bar_x - 1.0) / 3.0
                        elif jk_eff == JK_RAISED_FIST and rf_act[i]:
                            mult_surv += 2.0 * rf_nom[i] * (rf_w[i] / hc_keep_prob)
                        elif jk_eff == JK_RESERVED_PARKING and _scorer_card_is_face(&eff_held[i], pareidolia, is_mark_active):
                            odds = jokers[e_idx].ex_odds if jokers[e_idx].ex_odds != 0.0 else 2.0
                            dol_ev = jokers[e_idx].ex_dollars
                            p = prob_normal / odds
                            if p > 1.0:
                                p = 1.0
                            if rng_mode == RNG_MAX or (rng_mode == RNG_MIN and p >= 1.0):
                                expected_dollars += dol_ev
                                live_money += dol_ev
                            elif rng_mode == RNG_EXP:
                                expected_dollars += dol_ev * p * hc_keep_prob
                                live_money += dol_ev * p * hc_keep_prob
            mult = (1.0 - hc_keep_prob) * mult + hc_keep_prob * mult_surv
        else:
            for rep in range(reps):
                if hc_steel:
                    mult *= 1.5
                if not eff_held[i].debuff:
                    for j_idx in range(n_jokers):
                        if not active_list[j_idx]:
                            continue
                        e_idx = eff_idx_list[j_idx]
                        if e_idx < 0:
                            continue
                        jk_eff = jokers[e_idx].key_id
                        if jk_eff == JK_SHOOT_THE_MOON and (not _card_is_stone(&eff_held[i])):
                            if (not eff_held[i].hidden) and eff_held[i].rank_id == 12:
                                mult += 13.0
                            elif is_mark_active and eff_held[i].hidden:
                                if rng_mode == RNG_MAX:
                                    mult += 13.0
                                elif rng_mode == RNG_EXP:
                                    mult += 13.0 / 3.0
                        elif jk_eff == JK_BARON and (not _card_is_stone(&eff_held[i])):
                            bar_x = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 1.5
                            if (not eff_held[i].hidden) and eff_held[i].rank_id == 13:
                                mult *= bar_x
                            elif is_mark_active and eff_held[i].hidden:
                                if rng_mode == RNG_MAX:
                                    mult *= bar_x
                                elif rng_mode == RNG_EXP:
                                    mult *= 1.0 + (bar_x - 1.0) / 3.0
                        elif jk_eff == JK_RAISED_FIST and rf_act[i]:
                            mult += 2.0 * rf_nom[i] * rf_w[i]
                        elif jk_eff == JK_RESERVED_PARKING and _scorer_card_is_face(&eff_held[i], pareidolia, is_mark_active):
                            odds = jokers[e_idx].ex_odds if jokers[e_idx].ex_odds != 0.0 else 2.0
                            dol_ev = jokers[e_idx].ex_dollars
                            p = prob_normal / odds
                            if p > 1.0:
                                p = 1.0
                            if rng_mode == RNG_MAX or (rng_mode == RNG_MIN and p >= 1.0):
                                expected_dollars += dol_ev
                                live_money += dol_ev
                            elif rng_mode == RNG_EXP:
                                expected_dollars += dol_ev * p
                                live_money += dol_ev * p

    # Stage 5: Jokers + Observatory left-to-right
    cdef int joker_count = n_jokers
    cdef int remaining_deck_count = st.remaining_deck_count
    cdef int full_deck_count = st.full_deck_count if st.full_deck_count > 0 else st.starting_deck_size
    cdef double add_c, add_m, mul_x, sw_mult, cx, ex_v, dol, steps, raw_rm, p_bb, bb_xm
    cdef int diff, dt, every, at_create, rem, n_red, sd_h, sd_d, sd_s, sd_c
    cdef int fp_seen[4]
    cdef double st_tally
    cdef bint dna_blocks_bb, all_black, suit_ok

    for j_idx in range(n_jokers):
        if not jokers[j_idx].debuff:
            if jokers[j_idx].edition == ED_FOIL:
                chips += 50.0
            elif jokers[j_idx].edition == ED_HOLO:
                mult += 10.0

        if active_list[j_idx]:
            e_idx = eff_idx_list[j_idx]
            if e_idx >= 0:
                jk_eff = jokers[e_idx].key_id
                add_c = 0.0
                add_m = 0.0
                mul_x = 1.0

                if jk_eff == JK_LOYALTY_CARD:
                    if jokers[e_idx].loyalty_remaining >= 0:
                        if jokers[e_idx].loyalty_remaining == 0:
                            mul_x = jokers[e_idx].ex_xmult
                    else:
                        every = jokers[e_idx].ex_every if jokers[e_idx].ex_every > 0 else 5
                        at_create = jokers[e_idx].hands_at_create
                        rem = _py_mod(every - 1 - (st.total_hands_played - at_create), every + 1)
                        if rem == every:
                            mul_x = jokers[e_idx].ex_xmult
                elif jk_eff == JK_STENCIL:
                    if stencil_slots > 1:
                        mul_x = <double>stencil_slots
                elif jk_eff == JK_SEEING_DOUBLE:
                    sd_h = 0; sd_d = 0; sd_s = 0; sd_c = 0
                    for sc_idx in range(n_sc):
                        if not _card_is_wild(&sc_cards[sc_idx]):
                            if _card_is_suit(&sc_cards[sc_idx], SUIT_HEARTS, smeared, 0) and sd_h == 0:
                                sd_h += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_DIAMONDS, smeared, 0) and sd_d == 0:
                                sd_d += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_SPADES, smeared, 0) and sd_s == 0:
                                sd_s += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_CLUBS, smeared, 0) and sd_c == 0:
                                sd_c += 1
                    for sc_idx in range(n_sc):
                        if _card_is_wild(&sc_cards[sc_idx]) and (not sc_cards[sc_idx].debuff):
                            if _card_is_suit(&sc_cards[sc_idx], SUIT_CLUBS, smeared, 0) and sd_c == 0:
                                sd_c += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_DIAMONDS, smeared, 0) and sd_d == 0:
                                sd_d += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_SPADES, smeared, 0) and sd_s == 0:
                                sd_s += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_HEARTS, smeared, 0) and sd_h == 0:
                                sd_h += 1
                    if sd_c > 0 and (sd_h > 0 or sd_d > 0 or sd_s > 0):
                        mul_x = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 2.0
                elif jk_eff == JK_FLOWER_POT:
                    fp_seen[0] = 0; fp_seen[1] = 0; fp_seen[2] = 0; fp_seen[3] = 0
                    # _ALL_SUITS = Hearts, Diamonds, Spades, Clubs
                    for sc_idx in range(n_sc):
                        if not _card_is_wild(&sc_cards[sc_idx]):
                            if _card_is_suit(&sc_cards[sc_idx], SUIT_HEARTS, smeared, 1) and fp_seen[0] == 0:
                                fp_seen[0] += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_DIAMONDS, smeared, 1) and fp_seen[1] == 0:
                                fp_seen[1] += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_SPADES, smeared, 1) and fp_seen[2] == 0:
                                fp_seen[2] += 1
                            elif _card_is_suit(&sc_cards[sc_idx], SUIT_CLUBS, smeared, 1) and fp_seen[3] == 0:
                                fp_seen[3] += 1
                    for sc_idx in range(n_sc):
                        if _card_is_wild(&sc_cards[sc_idx]) and (not sc_cards[sc_idx].debuff):
                            for i in range(4):
                                if fp_seen[i] == 0:
                                    fp_seen[i] += 1
                                    break
                    if fp_seen[0] > 0 and fp_seen[1] > 0 and fp_seen[2] > 0 and fp_seen[3] > 0:
                        mul_x = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 3.0
                elif jk_eff == JK_MATADOR:
                    if blind_triggered:
                        dol_ev = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 8.0
                        expected_dollars += dol_ev
                        live_money += dol_ev
                elif jk_eff == JK_WEE:
                    add_c = jokers[e_idx].ex_chips + wee_extra[e_idx]
                elif jk_eff == JK_CASTLE:
                    add_c = jokers[e_idx].ex_chips
                elif jk_eff == JK_BLUE_JOKER:
                    add_c = (jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 2.0) * <double>remaining_deck_count
                elif jk_eff == JK_EROSION:
                    diff = st.starting_deck_size - full_deck_count
                    if diff > 0:
                        add_m = (jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 4.0) * <double>diff
                elif jk_eff == JK_SQUARE or jk_eff == JK_RUNNER:
                    add_c = temp_chips[e_idx] if has_tc[e_idx] else jokers[e_idx].ex_chips
                elif jk_eff == JK_ICE_CREAM:
                    add_c = jokers[e_idx].ex_chips
                elif jk_eff == JK_STONE:
                    add_c = (jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 25.0) * <double>(
                        st.stone_tally if st.has_full_deck else (jokers[e_idx].stone_tally if jokers[e_idx].has_stone_tally else 0)
                    )
                elif jk_eff == JK_STEEL_JOKER:
                    st_tally = <double>st.steel_tally if st.has_full_deck else (jokers[e_idx].steel_tally if jokers[e_idx].has_steel_tally else 0.0)
                    if st_tally > 0.0:
                        mul_x = 1.0 + (jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 0.2) * st_tally
                elif jk_eff == JK_BULL:
                    if live_money > 0.0:
                        add_c = (jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 2.0) * live_money
                elif jk_eff == JK_DRIVERS_LICENSE:
                    dt = st.enhanced_tally if st.has_full_deck else (jokers[e_idx].driver_tally if jokers[e_idx].has_driver_tally else 0)
                    if dt >= 16:
                        mul_x = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 3.0
                elif jk_eff == JK_BLACKBOARD:
                    bb_xm = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 3.0
                    dna_blocks_bb = 0
                    for i in range(n_dna):
                        if dna_copies[i].hidden or not (
                            _card_is_suit(&dna_copies[i], SUIT_CLUBS, smeared, 1)
                            or _card_is_suit(&dna_copies[i], SUIT_SPADES, smeared, 1)
                        ):
                            dna_blocks_bb = 1
                            break
                    if dna_blocks_bb:
                        pass
                    elif is_hook and n_held > 2:
                        n_red = 0
                        for i in range(n_held):
                            if held[i].hidden or not (
                                _card_is_suit(&held[i], SUIT_CLUBS, smeared, 1)
                                or _card_is_suit(&held[i], SUIT_SPADES, smeared, 1)
                            ):
                                n_red += 1
                        if n_red == 0:
                            mul_x = bb_xm
                        elif n_red <= 2:
                            if rng_mode == RNG_MAX:
                                mul_x = bb_xm
                            elif rng_mode == RNG_EXP:
                                p_bb = <double>_comb2(n_held - n_red, 2 - n_red) / <double>_comb2(n_held, 2)
                                mul_x = (1.0 - p_bb) + p_bb * bb_xm
                    else:
                        all_black = 1
                        for i in range(n_eh):
                            if eff_held[i].hidden or not (
                                _card_is_suit(&eff_held[i], SUIT_CLUBS, smeared, 1)
                                or _card_is_suit(&eff_held[i], SUIT_SPADES, smeared, 1)
                            ):
                                all_black = 0
                                break
                        if all_black:
                            mul_x = bb_xm
                elif jk_eff == JK_SWASHBUCKLER:
                    sw_mult = jokers[e_idx].mult
                    if sw_mult == 0.0 and total_sell_cost > jokers[e_idx].sell_cost:
                        sw_mult = <double>(total_sell_cost - jokers[e_idx].sell_cost)
                    add_m = sw_mult
                elif jk_eff in (JK_JOKER, JK_POPCORN, JK_FLASH, JK_RED_CARD, JK_CEREMONIAL):
                    add_m = jokers[e_idx].mult
                elif jk_eff in (JK_TROUSERS, JK_RIDE_THE_BUS, JK_GREEN_JOKER):
                    add_m = temp_mult[e_idx] if has_tm[e_idx] else jokers[e_idx].mult
                elif jk_eff == JK_FORTUNE_TELLER:
                    if st.tarots_used > 0:
                        add_m = <double>st.tarots_used
                elif jk_eff == JK_GROS_MICHEL:
                    add_m = jokers[e_idx].ex_mult
                elif jk_eff == JK_CAVENDISH:
                    mul_x = jokers[e_idx].ex_xmult
                elif jk_eff == JK_CARD_SHARP:
                    if played_this_round >= 1:
                        mul_x = jokers[e_idx].ex_xmult
                elif jk_eff == JK_BOOTSTRAPS:
                    dol = jokers[e_idx].ex_dollars if jokers[e_idx].ex_dollars != 0.0 else 5.0
                    steps = floor(live_money / dol)
                    if steps >= 1.0:
                        add_m = jokers[e_idx].ex_mult * steps
                elif jk_eff == JK_CAINO:
                    cx = jokers[e_idx].caino_xmult
                    if cx > 1.0:
                        mul_x = cx
                elif jk_eff == JK_ABSTRACT:
                    add_m = (jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 3.0) * <double>joker_count
                elif jk_eff == JK_ACROBAT:
                    if st.hands_left <= 1:
                        mul_x = jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 3.0
                elif jk_eff == JK_MYSTIC_SUMMIT:
                    if st.discards_left == jokers[e_idx].ex_d_remaining:
                        add_m = jokers[e_idx].ex_mult
                elif jk_eff == JK_MISPRINT:
                    if rng_mode == RNG_MIN:
                        add_m = jokers[e_idx].ex_min
                    elif rng_mode == RNG_MAX:
                        add_m = jokers[e_idx].ex_max
                    else:
                        add_m = 0.5 * (jokers[e_idx].ex_min + jokers[e_idx].ex_max)
                elif jk_eff == JK_BANNER and st.discards_left > 0:
                    add_c = (jokers[e_idx].extra_num if jokers[e_idx].has_extra_num else 30.0) * <double>st.discards_left
                elif jk_eff == JK_STUNTMAN:
                    add_c = jokers[e_idx].ex_chip_mod
                elif jk_eff == JK_SUPERNOVA:
                    add_m = <double>(played_total + 1)
                elif jk_eff == JK_HALF and n_played <= jokers[e_idx].ex_size:
                    add_m = jokers[e_idx].ex_mult
                elif jk_eff == JK_THROWBACK:
                    ex_v = jokers[e_idx].extra_num if ((not jokers[e_idx].extra_is_dict) and jokers[e_idx].has_extra_num and jokers[e_idx].extra_num != 0.0) else 0.25
                    xm = 1.0 + ex_v * <double>st.skips
                    if jokers[e_idx].x_mult > xm:
                        xm = jokers[e_idx].x_mult
                    if xm > 1.0:
                        mul_x = xm
                else:
                    # Generic Balatro fields: x_mult + type, t_mult + type, t_chips + type
                    if jk_eff in (JK_OBELISK, JK_VAMPIRE):
                        xm = temp_xmult[e_idx] if has_txm[e_idx] else jokers[e_idx].x_mult
                    elif jk_eff == JK_HOLOGRAM:
                        xm = jokers[e_idx].x_mult + holo_extra[e_idx]
                    elif jk_eff == JK_LUCKY_CAT:
                        xm = jokers[e_idx].x_mult + lc_extra[e_idx]
                    elif jk_eff == JK_RAMEN:
                        raw_rm = jokers[e_idx].Xmult_cap if jokers[e_idx].has_Xmult_cap else 2.0
                        xm = raw_rm - (0.01 * <double>hook_drop if is_hook else 0.0)
                        if xm < 1.0:
                            xm = 1.0
                    else:
                        xm = jokers[e_idx].x_mult
                        if xm <= 1.0:
                            if jk_eff == JK_DUO:
                                xm = jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num > 1.0) else 2.0
                            elif jk_eff == JK_TRIO:
                                xm = jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num > 1.0) else 3.0
                            elif jk_eff == JK_FAMILY:
                                xm = jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num > 1.0) else 4.0
                            elif jk_eff == JK_ORDER:
                                xm = jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num > 1.0) else 3.0
                            elif jk_eff == JK_TRIBE:
                                xm = jokers[e_idx].extra_num if (jokers[e_idx].has_extra_num and jokers[e_idx].extra_num > 1.0) else 2.0

                    suit_ok = (jokers[e_idx].ab_type_empty) or (jokers[e_idx].ab_type_valid and ((ev.hand_mask >> jokers[e_idx].ab_type_id) & 1U))
                    if xm > 1.0 and suit_ok:
                        mul_x = xm
                    if jokers[e_idx].t_mult > 0.0 and (not jokers[e_idx].ab_type_empty) and jokers[e_idx].ab_type_valid and ((ev.hand_mask >> jokers[e_idx].ab_type_id) & 1U):
                        add_m = jokers[e_idx].t_mult
                    if jokers[e_idx].t_chips > 0.0 and (not jokers[e_idx].ab_type_empty) and jokers[e_idx].ab_type_valid and ((ev.hand_mask >> jokers[e_idx].ab_type_id) & 1U):
                        add_c = jokers[e_idx].t_chips

                mult += add_m
                chips += add_c
                mult *= mul_x

        if (not jokers[j_idx].hidden) and jokers[j_idx].rarity == 2:
            for i in range(n_bb_trigs):
                if bb_src[i] != j_idx:
                    mult *= jokers[bb_eff[i]].extra_num if jokers[bb_eff[i]].has_extra_num else 1.5

        if (not jokers[j_idx].debuff) and jokers[j_idx].edition == ED_POLY:
            mult *= 1.5

    # Observatory voucher
    cdef int obs_cnt = st.observatory_cnt[hand_id]
    for i in range(obs_cnt):
        mult *= 1.5

    # Stage 6: Plasma Deck averaging
    cdef double avg
    if st.deck_id == DECK_PLASMA:
        avg = (chips + mult) / 2.0
        chips = avg
        mult = avg

    cdef double prod = chips * mult
    cdef double raw_score = floor(prod)
    out.min_score_dbl = raw_score
    out.expected_score = prod
    out.max_score_dbl = raw_score
    out.debuffed_hand = 0
    out.expected_dollars = expected_dollars
    out.glass_count = glass_count
    out.resets_rtb = resets_rtb
    out.resets_obelisk = resets_obelisk
    out.before_mult_gain = before_mult_gain
    out.before_chips_gain = before_chips_gain
    out.before_xmult_gain = before_xmult_gain

    if heap_eh:
        free(eff_held); free(eh_is_dna); free(rf_act); free(rf_nom); free(rf_w)
    if heap_dna:
        free(dna_copies)
    if heap_sc:
        free(sc_cards); free(sc_orig_idx); free(hiker_bonus)
    if heap_jokers:
        free(active_list); free(eff_idx_list); free(temp_mult); free(temp_chips); free(temp_xmult)
        free(has_tm); free(has_tc); free(has_txm); free(holo_extra); free(wee_extra); free(lc_extra)
        free(bb_src); free(bb_eff)


cdef void _score_hand_c(
    const StateC* st,
    const CardC* played,
    int n_played,
    const CardC* held,
    int n_held,
    const JokerC* jokers,
    int n_jokers,
    const EvalOutC* pre_eval,
    ScoreOutC* out,
) noexcept nogil:
    _simulate_once_c(st, played, n_played, held, n_held, jokers, n_jokers, RNG_EXP, 0, pre_eval, out)
    if out.debuffed_hand:
        return

    cdef int i, jk
    cdef bint any_bull_boot = 0, any_biz_rp = 0, any_lucky = 0
    cdef bint any_mis_blood_space = 0, any_trib = 0, any_baron_stm = 0
    cdef bint any_rf = 0, any_hook_joker = 0, any_dna = 0
    for i in range(n_jokers):
        if (not jokers[i].hidden) and (not jokers[i].debuff):
            jk = jokers[i].key_id
            if jk == JK_BULL or jk == JK_BOOTSTRAPS:
                any_bull_boot = 1
            elif jk == JK_BUSINESS or jk == JK_RESERVED_PARKING:
                any_biz_rp = 1
            elif jk == JK_MISPRINT or jk == JK_BLOODSTONE or jk == JK_SPACE:
                any_mis_blood_space = 1
            elif jk == JK_TRIBOULET:
                any_trib = 1
            elif jk == JK_BARON or jk == JK_SHOOT_THE_MOON:
                any_baron_stm = 1
                any_hook_joker = 1
            elif jk == JK_RAISED_FIST:
                any_rf = 1
                any_hook_joker = 1
            elif jk == JK_BLACKBOARD:
                any_hook_joker = 1
            elif jk == JK_DNA:
                any_dna = 1

    cdef bint is_sc_lucky = 0
    cdef bint is_sc_hidden_non_deb = 0
    cdef int eff_enh
    for i in range(n_played):
        if i < 64 and ((out.scoring_mask >> i) & 1ULL):
            if not played[i].debuff:
                if played[i].hidden:
                    is_sc_hidden_non_deb = 1
                eff_enh = ENH_NONE if ((out.vampired_mask >> i) & 1ULL) else (ENH_GOLD if ((out.gold_masked_mask >> i) & 1ULL) else played[i].enh)
                if (not played[i].hidden) and eff_enh == ENH_LUCKY:
                    is_sc_lucky = 1

    cdef bint is_mark_active = st.effective_blind_active and (st.blind_key_id == BL_MARK)
    cdef bint has_dna_copy_hidden = (st.hands_played == 0 and n_played == 1 and played[0].hidden and any_dna)
    cdef bint has_hidden_held = has_dna_copy_hidden
    cdef bint has_hidden_held_non_deb = has_dna_copy_hidden and (not played[0].debuff)
    cdef bint held_has_steel = 0
    for i in range(n_held):
        if held[i].hidden:
            has_hidden_held = 1
            if not held[i].debuff:
                has_hidden_held_non_deb = 1
        if (not held[i].debuff) and (not held[i].hidden) and held[i].enh == ENH_STEEL:
            held_has_steel = 1

    cdef bint has_rng = (
        is_sc_lucky
        or any_mis_blood_space
        or (any_bull_boot and (any_biz_rp or is_sc_lucky))
        or (is_mark_active and is_sc_hidden_non_deb and any_trib)
        or (is_mark_active and has_hidden_held_non_deb and any_baron_stm)
        or (has_hidden_held and any_rf)
        or (st.effective_blind_active and st.blind_key_id == BL_HOOK and n_held > 2 and (held_has_steel or any_hook_joker))
    )

    if not has_rng:
        out.expected_score = out.min_score_dbl
        return

    cdef ScoreOutC mn, mx, mn2, mx2
    _simulate_once_c(st, played, n_played, held, n_held, jokers, n_jokers, RNG_MIN, 0, pre_eval, &mn)
    _simulate_once_c(st, played, n_played, held, n_held, jokers, n_jokers, RNG_MAX, 0, pre_eval, &mx)
    out.min_score_dbl = mn.min_score_dbl
    out.max_score_dbl = mx.max_score_dbl

    if st.effective_blind_active and st.blind_key_id == BL_HOOK and n_held > 2 and any_rf:
        _simulate_once_c(st, played, n_played, held, n_held, jokers, n_jokers, RNG_MIN, 1, pre_eval, &mn2)
        _simulate_once_c(st, played, n_played, held, n_held, jokers, n_jokers, RNG_MAX, 1, pre_eval, &mx2)
        if mn2.min_score_dbl < out.min_score_dbl:
            out.min_score_dbl = mn2.min_score_dbl
        if mx2.max_score_dbl > out.max_score_dbl:
            out.max_score_dbl = mx2.max_score_dbl


# ==============================================================================
# Python -> C Struct Packers
# ==============================================================================
cdef inline PyObject* _fast_dict_ptr(object obj, PyObject* expected_cls):
    if <PyObject*>Py_TYPE(obj) != expected_cls:
        return NULL
    cdef PyObject** dp = _PyObject_GetDictPtr(<PyObject*>obj)
    if dp == NULL or dp[0] == NULL or not PyDict_CheckExact_Raw(dp[0]):
        return NULL
    return dp[0]


cdef inline bint _pget_bool(PyObject* d, PyObject* k):
    cdef PyObject* ptr = PyDict_GetItem_Raw(d, k)
    if ptr == NULL or ptr == <PyObject*>False or ptr == <PyObject*>None:
        return 0
    if ptr == <PyObject*>True:
        return 1
    return 1 if PyObject_IsTrue(ptr) else 0


cdef inline int _ptr_to_int(PyObject* ptr, int default_val) except? -2147483647:
    if ptr == NULL or ptr == <PyObject*>None:
        return default_val
    if PyLong_Check_Raw(ptr):
        return <int>PyLong_AsLong_Raw(ptr)
    return <int>int(<object>ptr)


cdef inline double _ptr_to_dbl(PyObject* ptr, double default_val) except? -1e308:
    if ptr == NULL or ptr == <PyObject*>None:
        return default_val
    if PyFloat_Check_Raw(ptr):
        return PyFloat_AS_DOUBLE_Raw(ptr)
    if PyLong_Check_Raw(ptr):
        return PyLong_AsDouble_Raw(ptr)
    return <double>float(<object>ptr)


cdef inline int _pget_int(PyObject* d, PyObject* k, int default_val) except? -2147483647:
    cdef PyObject* ptr = PyDict_GetItem_Raw(d, k)
    if ptr == NULL or ptr == <PyObject*>None:
        return default_val
    if PyLong_Check_Raw(ptr):
        return <int>PyLong_AsLong_Raw(ptr)
    return <int>int(<object>ptr)


cdef inline double _pget_dbl(PyObject* d, PyObject* k, double default_val) except? -1e308:
    cdef PyObject* ptr = PyDict_GetItem_Raw(d, k)
    if ptr == NULL or ptr == <PyObject*>None:
        return default_val
    if PyFloat_Check_Raw(ptr):
        return PyFloat_AS_DOUBLE_Raw(ptr)
    if PyLong_Check_Raw(ptr):
        return PyLong_AsDouble_Raw(ptr)
    return <double>float(<object>ptr)


cdef inline int _pget_map(PyObject* d, PyObject* k, PyObject* tbl, int default_val):
    cdef PyObject* ptr = PyDict_GetItem_Raw(d, k)
    if ptr == NULL or ptr == <PyObject*>None:
        return default_val
    cdef PyObject* mv = PyDict_GetItem_Raw(tbl, ptr)
    if mv == NULL:
        return default_val
    return <int>PyLong_AsLong_Raw(mv)


cdef inline double _obj_to_double(object val, double default_val) except? -1e308:
    if val is None:
        return default_val
    if PyFloat_Check(val):
        return PyFloat_AS_DOUBLE(val)
    if PyLong_Check(val):
        return PyLong_AsDouble(val)
    return <double>float(val)


cdef inline int _obj_to_int(object val, int default_val) except? -2147483647:
    if val is None:
        return default_val
    if PyLong_Check(val):
        return <int>PyLong_AsLong(val)
    return <int>int(val)


cdef inline double _dget_dbl(dict d, object k, double default_val) except? -1e308:
    cdef PyObject* ptr = PyDict_GetItem(d, k)
    if ptr == NULL:
        return default_val
    return _ptr_to_dbl(ptr, default_val)


cdef inline int _dget_int(dict d, object k, int default_val) except? -2147483647:
    cdef PyObject* ptr = PyDict_GetItem(d, k)
    if ptr == NULL:
        return default_val
    return _ptr_to_int(ptr, default_val)


cdef inline void _pack_card(object py_c, CardC* c, int orig_idx, bint read_pillar=1, bint read_forced=1) except *:
    cdef PyObject* d = _fast_dict_ptr(py_c, _T_CARD)
    cdef PyObject* p_tmp
    cdef PyObject* p_mv
    if d != NULL:
        c.rank_id = _pget_int(d, _K_rank_id, 0)
        p_tmp = PyDict_GetItem_Raw(d, _K_suit)
        if p_tmp == NULL or p_tmp == <PyObject*>None:
            c.suit_id = SUIT_NONE
        elif p_tmp == _V_Spades:
            c.suit_id = SUIT_SPADES
        elif p_tmp == _V_Hearts:
            c.suit_id = SUIT_HEARTS
        elif p_tmp == _V_Clubs:
            c.suit_id = SUIT_CLUBS
        elif p_tmp == _V_Diamonds:
            c.suit_id = SUIT_DIAMONDS
        else:
            p_mv = PyDict_GetItem_Raw(_D_SUIT_TO_ID, p_tmp)
            c.suit_id = <int>PyLong_AsLong_Raw(p_mv) if p_mv != NULL else SUIT_NONE
        c.base_chips = _pget_int(d, _K_base_chips, 0)
        c.bonus_chips = _pget_int(d, _K_bonus_chips, 0)
        p_tmp = PyDict_GetItem_Raw(d, _K_enhancement)
        if p_tmp == NULL or p_tmp == <PyObject*>None or p_tmp == _V_none:
            c.enh = ENH_NONE
        elif p_tmp == _V_m_bonus:
            c.enh = ENH_BONUS
        elif p_tmp == _V_m_mult:
            c.enh = ENH_MULT
        elif p_tmp == _V_m_wild:
            c.enh = ENH_WILD
        elif p_tmp == _V_m_glass:
            c.enh = ENH_GLASS
        elif p_tmp == _V_m_steel:
            c.enh = ENH_STEEL
        elif p_tmp == _V_m_stone:
            c.enh = ENH_STONE
        elif p_tmp == _V_m_gold:
            c.enh = ENH_GOLD
        elif p_tmp == _V_m_lucky:
            c.enh = ENH_LUCKY
        elif <object>p_tmp == "none":
            c.enh = ENH_NONE
        else:
            p_mv = PyDict_GetItem_Raw(_D_ENH_TO_ID, p_tmp)
            c.enh = <int>PyLong_AsLong_Raw(p_mv) if p_mv != NULL else ENH_NONE
        p_tmp = PyDict_GetItem_Raw(d, _K_edition)
        if p_tmp == NULL or p_tmp == <PyObject*>None:
            c.edition = ED_NONE
        elif p_tmp == _V_foil:
            c.edition = ED_FOIL
        elif p_tmp == _V_holo:
            c.edition = ED_HOLO
        elif p_tmp == _V_polychrome:
            c.edition = ED_POLY
        elif p_tmp == _V_negative:
            c.edition = ED_NEG
        else:
            p_mv = PyDict_GetItem_Raw(_D_ED_TO_ID, p_tmp)
            c.edition = <int>PyLong_AsLong_Raw(p_mv) if p_mv != NULL else ED_NONE
        p_tmp = PyDict_GetItem_Raw(d, _K_seal)
        if p_tmp == NULL or p_tmp == <PyObject*>None:
            c.seal = SEAL_NONE
        elif p_tmp == _V_Gold:
            c.seal = SEAL_GOLD
        elif p_tmp == _V_Red:
            c.seal = SEAL_RED
        elif p_tmp == _V_Blue:
            c.seal = SEAL_BLUE
        elif p_tmp == _V_Purple:
            c.seal = SEAL_PURPLE
        else:
            p_mv = PyDict_GetItem_Raw(_D_SEAL_TO_ID, p_tmp)
            c.seal = <int>PyLong_AsLong_Raw(p_mv) if p_mv != NULL else SEAL_NONE
        c.debuff = _pget_bool(d, _K_debuff)
        c.hidden = _pget_bool(d, _K_hidden)
        c.forced_selection = _pget_bool(d, _K_forced_selection) if read_forced else 0
        c.played_this_ante = _pget_bool(d, _K_played_this_ante) if read_pillar else 0
        c.orig_idx = orig_idx
        return

    c.rank_id = <int>py_c.rank_id
    cdef object s = py_c.suit
    c.suit_id = SUIT_NONE if s is None else <int>_dget(_SUIT_TO_ID, s, SUIT_NONE)
    c.base_chips = <int>py_c.base_chips
    c.bonus_chips = <int>py_c.bonus_chips
    cdef object enh = py_c.enhancement
    if enh is None or enh == "none":
        c.enh = ENH_NONE
    else:
        c.enh = <int>_dget(_ENH_TO_ID, enh, ENH_NONE)
    cdef object ed = py_c.edition
    c.edition = ED_NONE if ed is None else <int>_dget(_ED_TO_ID, ed, ED_NONE)
    cdef object sl = py_c.seal
    c.seal = SEAL_NONE if sl is None else <int>_dget(_SEAL_TO_ID, sl, SEAL_NONE)
    c.debuff = 1 if py_c.debuff else 0
    c.hidden = 1 if py_c.hidden else 0
    c.forced_selection = (1 if py_c.forced_selection else 0) if read_forced else 0
    c.played_this_ante = (1 if py_c.played_this_ante else 0) if read_pillar else 0
    c.orig_idx = orig_idx


cdef void _pack_joker(object py_j, JokerC* jc, int idx, int state_todo_hand_id, bint read_perishable=1) except *:
    memset(jc, 0, sizeof(JokerC))
    cdef PyObject* jd = _fast_dict_ptr(py_j, _T_JOKER)
    cdef PyObject* p_tmp
    cdef PyObject* p_mv
    cdef PyObject* ab_p = NULL
    cdef int kid
    if jd != NULL:
        kid = _pget_map(jd, _K_key, _D_JOKER_KEY_TO_ID, JK_UNKNOWN)
        jc.key_id = kid
        jc.rarity = _pget_int(jd, _K_rarity, 1)
        jc.edition = _pget_map(jd, _K_edition, _D_ED_TO_ID, ED_NONE)
        jc.sell_cost = _pget_int(jd, _K_sell_cost, 0)
        jc.hidden = _pget_bool(jd, _K_hidden)
        jc.debuff = _pget_bool(jd, _K_debuff)
        if read_perishable:
            jc.eternal = _pget_bool(jd, _K_eternal)
            jc.perishable = _pget_bool(jd, _K_perishable)
            jc.perish_tally = _pget_int(jd, _K_perish_tally, -1)
            jc.rental = _pget_bool(jd, _K_rental)
        else:
            jc.perish_tally = -1
        ab_p = PyDict_GetItem_Raw(jd, _K_ability)
    else:
        key_obj = py_j.key
        kid = <int>_dget(_JOKER_KEY_TO_ID, key_obj, JK_UNKNOWN) if key_obj else JK_UNKNOWN
        jc.key_id = kid
        jc.rarity = <int>py_j.rarity
        ed = py_j.edition
        jc.edition = ED_NONE if ed is None else <int>_dget(_ED_TO_ID, ed, ED_NONE)
        jc.sell_cost = <int>py_j.sell_cost
        jc.hidden = 1 if py_j.hidden else 0
        jc.debuff = 1 if py_j.debuff else 0
        if read_perishable:
            jc.eternal = 1 if py_j.eternal else 0
            jc.perishable = 1 if py_j.perishable else 0
            jc.perish_tally = -1 if py_j.perish_tally is None else <int>py_j.perish_tally
            jc.rental = 1 if py_j.rental else 0
        else:
            jc.perish_tally = -1
        ab_obj = py_j.ability
        ab_p = <PyObject*>ab_obj if ab_obj is not None else NULL
    jc.bp_compat = 0 if (kid > 0 and kid < 152 and _BP_INCOMPAT_TBL[kid]) else 1
    jc.obj_idx = idx

    # Non-zero defaults
    jc.x_mult = 1.0
    jc.Xmult_cap = 2.0
    jc.caino_xmult = 1.0
    jc.ex_s_mult = 3.0
    jc.ex_xmult = 1.0
    jc.ex_odds = 2.0
    jc.ex_hand_add = 1.0
    jc.ex_max = 23.0
    jc.ex_size = 3
    jc.ex_every = 5
    jc.ab_type_id = -1
    jc.ab_type_empty = 1
    jc.loyalty_remaining = -1
    jc.todo_hand_id = -1
    jc.yorick_discards = 23

    if ab_p == NULL or (not PyDict_Check_Raw(ab_p)) or PyDict_Size_Raw(ab_p) == 0:
        # Fill key-specific defaults even when ability is empty
        if kid == JK_SQUARE:
            jc.ex_chip_mod = 4.0
        elif kid == JK_RUNNER:
            jc.ex_chip_mod = 15.0
        elif kid == JK_WEE:
            jc.ex_chip_mod = 8.0
        elif kid == JK_STUNTMAN:
            jc.ex_chip_mod = 250.0
        elif kid == JK_CASTLE:
            jc.ex_chip_mod = 3.0
        elif kid == JK_ICE_CREAM:
            jc.ex_chip_mod = 5.0
        elif kid == JK_SCHOLAR:
            jc.ex_chips = 20.0; jc.ex_mult = 4.0
        elif kid == JK_WALKIE_TALKIE:
            jc.ex_chips = 10.0; jc.ex_mult = 4.0
        elif kid == JK_GREEDY_JOKER:
            jc.ex_suit_id = SUIT_DIAMONDS
        elif kid == JK_LUSTY_JOKER:
            jc.ex_suit_id = SUIT_HEARTS
        elif kid == JK_WRATHFUL_JOKER:
            jc.ex_suit_id = SUIT_SPADES
        elif kid == JK_GLUTTENOUS_JOKER:
            jc.ex_suit_id = SUIT_CLUBS
        elif kid == JK_LOYALTY_CARD:
            jc.ex_xmult = 4.0
        elif kid == JK_GROS_MICHEL:
            jc.ex_mult = 15.0
        elif kid == JK_CAVENDISH:
            jc.ex_xmult = 3.0
        elif kid == JK_CARD_SHARP:
            jc.ex_xmult = 3.0
        elif kid == JK_BOOTSTRAPS:
            jc.ex_dollars = 5.0; jc.ex_mult = 2.0
        elif kid == JK_MYSTIC_SUMMIT:
            jc.ex_mult = 15.0
        elif kid == JK_HALF:
            jc.ex_mult = 20.0
        elif kid == JK_BLOODSTONE:
            jc.ex_xmult = 1.5
        elif kid == JK_RESERVED_PARKING:
            jc.ex_dollars = 1.0
        elif kid == JK_TODO_LIST:
            jc.ex_dollars = 4.0
            jc.todo_hand_id = state_todo_hand_id
        elif kid == JK_SELZER:
            jc.extra_num = 10.0; jc.has_extra_num = 1
        elif kid == JK_TURTLE_BEAN:
            jc.ex_h_size = 5
        elif kid == JK_DUO:
            jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_PAIR
        elif kid == JK_TRIO:
            jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_THREE_KIND
        elif kid == JK_FAMILY:
            jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_FOUR_KIND
        elif kid == JK_ORDER:
            jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_STRAIGHT
        elif kid == JK_TRIBE:
            jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_FLUSH
        return

    cdef PyObject* ex_ptr = PyDict_GetItem_Raw(ab_p, _K_extra)
    cdef PyObject* ex_d = NULL
    if ex_ptr != NULL and ex_ptr != <PyObject*>None:
        if PyDict_Check_Raw(ex_ptr):
            ex_d = ex_ptr
            jc.extra_is_dict = 1
        elif PyFloat_Check_Raw(ex_ptr):
            jc.has_extra_num = 1
            jc.extra_num = PyFloat_AS_DOUBLE_Raw(ex_ptr)
        elif PyLong_Check_Raw(ex_ptr):
            jc.has_extra_num = 1
            jc.extra_num = PyLong_AsDouble_Raw(ex_ptr)

    cdef double xm_v
    # Parse only relevant fields per joker family
    if kid in (JK_JOKER, JK_POPCORN, JK_FLASH, JK_RED_CARD, JK_CEREMONIAL):
        jc.mult = _pget_dbl(ab_p, _K_mult, 0.0)
    elif kid == JK_SWASHBUCKLER:
        jc.mult = _pget_dbl(ab_p, _K_mult, 0.0)
    elif kid == JK_TROUSERS:
        jc.mult = _pget_dbl(ab_p, _K_mult, 0.0)
        if not jc.has_extra_num:
            jc.extra_num = 2.0; jc.has_extra_num = 1
    elif kid == JK_RIDE_THE_BUS:
        jc.mult = _pget_dbl(ab_p, _K_mult, 0.0)
        if not jc.has_extra_num:
            jc.extra_num = 1.0; jc.has_extra_num = 1
    elif kid == JK_GREEN_JOKER:
        jc.mult = _pget_dbl(ab_p, _K_mult, 0.0)
        jc.ex_hand_add = _pget_dbl(ex_d, _K_hand_add, 1.0) if ex_d != NULL else 1.0
    elif kid == JK_SQUARE:
        jc.ex_chips = _pget_dbl(ex_d, _K_chips, 0.0) if ex_d != NULL else 0.0
        jc.ex_chip_mod = _pget_dbl(ex_d, _K_chip_mod, 4.0) if ex_d != NULL else 4.0
    elif kid == JK_RUNNER:
        jc.ex_chips = _pget_dbl(ex_d, _K_chips, 0.0) if ex_d != NULL else 0.0
        jc.ex_chip_mod = _pget_dbl(ex_d, _K_chip_mod, 15.0) if ex_d != NULL else 15.0
    elif kid == JK_WEE:
        jc.ex_chips = _pget_dbl(ex_d, _K_chips, 0.0) if ex_d != NULL else 0.0
        jc.ex_chip_mod = _pget_dbl(ex_d, _K_chip_mod, 8.0) if ex_d != NULL else 8.0
    elif kid == JK_CASTLE:
        jc.ex_chips = _pget_dbl(ex_d, _K_chips, 0.0) if ex_d != NULL else 0.0
        jc.ex_chip_mod = _pget_dbl(ex_d, _K_chip_mod, 3.0) if ex_d != NULL else 3.0
    elif kid == JK_ICE_CREAM:
        jc.ex_chips = _pget_dbl(ex_d, _K_chips, 0.0) if ex_d != NULL else 0.0
        jc.ex_chip_mod = _pget_dbl(ex_d, _K_chip_mod, 5.0) if ex_d != NULL else 5.0
    elif kid == JK_STUNTMAN:
        jc.ex_chip_mod = _pget_dbl(ex_d, _K_chip_mod, 250.0) if ex_d != NULL else 250.0
    elif kid == JK_SCHOLAR:
        jc.ex_chips = _pget_dbl(ex_d, _K_chips, 20.0) if ex_d != NULL else 20.0
        jc.ex_mult = _pget_dbl(ex_d, _K_mult, 4.0) if ex_d != NULL else 4.0
    elif kid == JK_WALKIE_TALKIE:
        jc.ex_chips = _pget_dbl(ex_d, _K_chips, 10.0) if ex_d != NULL else 10.0
        jc.ex_mult = _pget_dbl(ex_d, _K_mult, 4.0) if ex_d != NULL else 4.0
    elif kid == JK_GREEDY_JOKER:
        jc.ex_suit_id = _pget_map(ex_d, _K_suit, _D_SUIT_TO_ID, SUIT_DIAMONDS) if ex_d != NULL else SUIT_DIAMONDS
        jc.ex_s_mult = _pget_dbl(ex_d, _K_s_mult, 3.0) if ex_d != NULL else 3.0
    elif kid == JK_LUSTY_JOKER:
        jc.ex_suit_id = _pget_map(ex_d, _K_suit, _D_SUIT_TO_ID, SUIT_HEARTS) if ex_d != NULL else SUIT_HEARTS
        jc.ex_s_mult = _pget_dbl(ex_d, _K_s_mult, 3.0) if ex_d != NULL else 3.0
    elif kid == JK_WRATHFUL_JOKER:
        jc.ex_suit_id = _pget_map(ex_d, _K_suit, _D_SUIT_TO_ID, SUIT_SPADES) if ex_d != NULL else SUIT_SPADES
        jc.ex_s_mult = _pget_dbl(ex_d, _K_s_mult, 3.0) if ex_d != NULL else 3.0
    elif kid == JK_GLUTTENOUS_JOKER:
        jc.ex_suit_id = _pget_map(ex_d, _K_suit, _D_SUIT_TO_ID, SUIT_CLUBS) if ex_d != NULL else SUIT_CLUBS
        jc.ex_s_mult = _pget_dbl(ex_d, _K_s_mult, 3.0) if ex_d != NULL else 3.0
    elif kid == JK_BLOODSTONE:
        jc.ex_odds = _pget_dbl(ex_d, _K_odds, 2.0) if ex_d != NULL else 2.0
        jc.ex_xmult = _pget_dbl(ex_d, _K_Xmult, 1.5) if ex_d != NULL else 1.5
    elif kid == JK_RESERVED_PARKING:
        jc.ex_odds = _pget_dbl(ex_d, _K_odds, 2.0) if ex_d != NULL else 2.0
        jc.ex_dollars = _pget_dbl(ex_d, _K_dollars, 1.0) if ex_d != NULL else 1.0
    elif kid == JK_LOYALTY_CARD:
        jc.loyalty_remaining = _pget_int(ab_p, _K_loyalty_remaining, -1)
        jc.hands_at_create = _pget_int(ab_p, _K_hands_played_at_create, 0)
        jc.ex_every = _pget_int(ex_d, _K_every, 5) if ex_d != NULL else 5
        jc.ex_xmult = _pget_dbl(ex_d, _K_Xmult, 4.0) if ex_d != NULL else 4.0
    elif kid == JK_GROS_MICHEL:
        jc.ex_mult = _pget_dbl(ex_d, _K_mult, 15.0) if ex_d != NULL else 15.0
    elif kid == JK_CAVENDISH:
        jc.ex_xmult = _pget_dbl(ex_d, _K_Xmult, 3.0) if ex_d != NULL else 3.0
    elif kid == JK_CARD_SHARP:
        jc.ex_xmult = _pget_dbl(ex_d, _K_Xmult, 3.0) if ex_d != NULL else 3.0
    elif kid == JK_BOOTSTRAPS:
        jc.ex_dollars = _pget_dbl(ex_d, _K_dollars, 5.0) if ex_d != NULL else 5.0
        jc.ex_mult = _pget_dbl(ex_d, _K_mult, 2.0) if ex_d != NULL else 2.0
    elif kid == JK_MYSTIC_SUMMIT:
        jc.ex_d_remaining = _pget_int(ex_d, _K_d_remaining, 0) if ex_d != NULL else 0
        jc.ex_mult = _pget_dbl(ex_d, _K_mult, 15.0) if ex_d != NULL else 15.0
    elif kid == JK_MISPRINT:
        jc.ex_min = _pget_dbl(ex_d, _K_min, 0.0) if ex_d != NULL else 0.0
        jc.ex_max = _pget_dbl(ex_d, _K_max, 23.0) if ex_d != NULL else 23.0
    elif kid == JK_HALF:
        jc.ex_size = _pget_int(ex_d, _K_size, 3) if ex_d != NULL else 3
        jc.ex_mult = _pget_dbl(ex_d, _K_mult, 20.0) if ex_d != NULL else 20.0
    elif kid == JK_CAINO:
        jc.caino_xmult = _pget_dbl(ab_p, _K_caino_xmult, 1.0)
    elif kid == JK_TODO_LIST:
        jc.todo_hand_id = _pget_map(ab_p, _K_to_do_poker_hand, _D_HAND_NAME_TO_ID, -1)
        if jc.todo_hand_id < 0:
            jc.todo_hand_id = state_todo_hand_id
        jc.ex_dollars = _pget_dbl(ex_d, _K_dollars, 4.0) if ex_d != NULL else 4.0
    elif kid == JK_SELZER:
        if ex_ptr == NULL or ex_ptr == <PyObject*>None:
            jc.extra_num = 10.0; jc.has_extra_num = 1
        elif ex_d != NULL:
            p_tmp = PyDict_GetItem_Raw(ex_d, _K_hands)
            if p_tmp != NULL and p_tmp != <PyObject*>None:
                jc.extra_num = _ptr_to_dbl(p_tmp, 10.0); jc.has_extra_num = 1
    elif kid == JK_STONE:
        p_tmp = PyDict_GetItem_Raw(ab_p, _K_stone_tally)
        if p_tmp != NULL and p_tmp != <PyObject*>None:
            jc.has_stone_tally = 1
            jc.stone_tally = _ptr_to_int(p_tmp, 0)
    elif kid == JK_STEEL_JOKER:
        p_tmp = PyDict_GetItem_Raw(ab_p, _K_steel_tally)
        if p_tmp != NULL and p_tmp != <PyObject*>None:
            jc.has_steel_tally = 1
            jc.steel_tally = _ptr_to_dbl(p_tmp, 0.0)
    elif kid == JK_DRIVERS_LICENSE:
        p_tmp = PyDict_GetItem_Raw(ab_p, _K_driver_tally)
        if p_tmp != NULL and p_tmp != <PyObject*>None:
            jc.has_driver_tally = 1
            jc.driver_tally = _ptr_to_int(p_tmp, 0)
    elif kid == JK_THROWBACK:
        jc.x_mult = _pget_dbl(ab_p, _K_x_mult, 1.0)
    elif kid == JK_OBELISK:
        jc.x_mult = _pget_dbl(ab_p, _K_x_mult, 1.0)
        if not jc.has_extra_num:
            jc.extra_num = 0.2; jc.has_extra_num = 1
    elif kid == JK_VAMPIRE:
        jc.x_mult = _pget_dbl(ab_p, _K_x_mult, 1.0)
        if not jc.has_extra_num:
            jc.extra_num = 0.1; jc.has_extra_num = 1
    elif kid == JK_HOLOGRAM:
        xm_v = _pget_dbl(ab_p, _K_x_mult, 1.0)
        jc.x_mult = 1.0 if xm_v == 0.0 else xm_v
        if not jc.has_extra_num:
            jc.extra_num = 0.25; jc.has_extra_num = 1
    elif kid == JK_LUCKY_CAT:
        jc.x_mult = _pget_dbl(ab_p, _K_x_mult, 1.0)
        if not jc.has_extra_num:
            jc.extra_num = 0.25; jc.has_extra_num = 1
    elif kid == JK_RAMEN:
        p_tmp = PyDict_GetItem_Raw(ab_p, _K_x_mult)
        if p_tmp != NULL and p_tmp != <PyObject*>None:
            jc.Xmult_cap = _ptr_to_dbl(p_tmp, 2.0)
        else:
            jc.Xmult_cap = _pget_dbl(ab_p, _K_Xmult, 2.0)
        jc.has_Xmult_cap = 1
    elif kid == JK_TURTLE_BEAN:
        p_tmp = PyDict_GetItem_Raw(ex_d, _K_h_size) if ex_d != NULL else NULL
        if p_tmp != NULL and p_tmp != <PyObject*>None:
            jc.ex_h_size = _ptr_to_int(p_tmp, 5)
        else:
            p_tmp = PyDict_GetItem_Raw(ab_p, _K_h_size)
            if p_tmp != NULL and p_tmp != <PyObject*>None:
                jc.ex_h_size = _ptr_to_int(p_tmp, 5)
            else:
                jc.ex_h_size = 5
    elif kid == JK_YORICK:
        jc.x_mult = _pget_dbl(ab_p, _K_x_mult, 1.0)
        jc.yorick_discards = _pget_int(ab_p, _K_yorick_discards, 23)
        jc.ex_xmult = _pget_dbl(ex_d, _K_xmult_lc, 1.0) if ex_d != NULL else 1.0
    else:
        if PyDict_Size_Raw(ab_p) == 1 and ex_ptr != NULL:
            if kid == JK_DUO:
                jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_PAIR
            elif kid == JK_TRIO:
                jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_THREE_KIND
            elif kid == JK_FAMILY:
                jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_FOUR_KIND
            elif kid == JK_ORDER:
                jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_STRAIGHT
            elif kid == JK_TRIBE:
                jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_FLUSH
            return
        # Generic else branch (x_mult, t_mult, t_chips, type)
        p_tmp = PyDict_GetItem_Raw(ab_p, _K_type)
        if p_tmp != NULL and p_tmp != <PyObject*>None and PyObject_IsTrue(p_tmp):
            jc.ab_type_empty = 0
            p_mv = PyDict_GetItem_Raw(_D_HAND_NAME_TO_ID, p_tmp)
            if p_mv != NULL:
                jc.ab_type_valid = 1
                jc.ab_type_id = <int>PyLong_AsLong_Raw(p_mv)
        else:
            if kid == JK_DUO: jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_PAIR
            elif kid == JK_TRIO: jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_THREE_KIND
            elif kid == JK_FAMILY: jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_FOUR_KIND
            elif kid == JK_ORDER: jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_STRAIGHT
            elif kid == JK_TRIBE: jc.ab_type_empty = 0; jc.ab_type_valid = 1; jc.ab_type_id = HAND_FLUSH
        xm_v = _pget_dbl(ab_p, _K_x_mult, 1.0)
        jc.x_mult = 1.0 if xm_v == 0.0 else xm_v
        jc.t_mult = _pget_dbl(ab_p, _K_t_mult, 0.0)
        jc.t_chips = _pget_dbl(ab_p, _K_t_chips, 0.0)


cdef void _pack_state_hands_all(object state, StateC* st) except *:
    cdef int i
    for i in range(12):
        st.hand_present[i] = 0
        st.hand_visible[i] = 0
        st.hand_level[i] = 1
        st.hand_chips[i] = 10.0
        st.hand_mult[i] = 1.0
        st.hand_l_chips[i] = 10.0
        st.hand_l_mult[i] = 1.0
        st.hand_played[i] = 0
        st.hand_played_this_round[i] = 0
    cdef dict hands = state.hands
    cdef int hid
    for hname, hinfo in hands.items():
        if hname in _HAND_NAME_TO_ID:
            hid = <int>_HAND_NAME_TO_ID[hname]
            st.hand_present[hid] = 1
            st.hand_visible[hid] = 1 if hinfo.visible else 0
            st.hand_level[hid] = <int>hinfo.level
            st.hand_chips[hid] = <double>hinfo.chips
            st.hand_mult[hid] = <double>hinfo.mult
            st.hand_l_chips[hid] = <double>hinfo.l_chips
            st.hand_l_mult[hid] = <double>hinfo.l_mult
            st.hand_played[hid] = <int>hinfo.played
            st.hand_played_this_round[hid] = <int>hinfo.played_this_round


cdef void _pack_state_common(
    object state,
    StateC* st,
    bint need_all_hands,
    bint need_stone_tally,
    bint need_steel_tally,
    bint need_enhanced_tally,
    bint need_idol,
    bint need_ancient,
    bint need_todo,
    bint need_blue_joker=1,
    bint need_erosion=1,
    bint need_fortune=1,
    bint need_throwback=1,
    bint need_stencil=1,
    bint prepacked_state_jokers=0,
    bint prepacked_any_hidden=0,
    int prepacked_oops_cnt=0,
    bint need_hands_left=1,
    bint need_discards_left=1,
    bint need_hands_played=1,
    bint need_total_hands_played=1,
    PyObject* sd_pre=NULL,
) except *:
    cdef PyObject* sd = sd_pre if sd_pre != NULL else _fast_dict_ptr(state, _T_STATE)
    cdef PyObject* bld = NULL
    cdef PyObject* p_tmp
    cdef PyObject* p_raw
    cdef PyObject* p_prof
    cdef PyObject* p_bkey
    cdef PyObject* p_mv
    cdef PyObject* p_deb = NULL
    cdef object bl, sj_list
    cdef bint bl_boss, bl_disabled, eff_bl, has_raw_hl

    if sd != NULL:
        st.deck_id = _pget_map(sd, _K_deck, _D_DECK_TO_ID, DECK_OTHER)
        st.stake = 0
        st.ante = 0
        st.money = _pget_int(sd, _K_money, 0)
        st.joker_slots = _pget_int(sd, _K_joker_slots, 5) if need_stencil else 0
        st.tarots_used = _pget_int(sd, _K_tarots_used, 0) if need_fortune else 0
        st.skips = _pget_int(sd, _K_skips, 0) if need_throwback else 0
        st.starting_deck_size = _pget_int(sd, _K_starting_deck_size, 52) if need_erosion else 52
        st.hands_left = _pget_int(sd, _K_hands_left, 0) if need_hands_left else 4
        st.discards_left = _pget_int(sd, _K_discards_left, 0) if need_discards_left else 3
        st.hands_played = _pget_int(sd, _K_hands_played, 0) if need_hands_played else 1
        st.total_hands_played = _pget_int(sd, _K_total_hands_played, 0) if need_total_hands_played else 0
        st.probabilities_normal = _pget_dbl(sd, _K_probabilities_normal, 1.0)
        p_raw = PyDict_GetItem_Raw(sd, _K_raw)
        if p_raw != NULL and PyObject_IsTrue(p_raw):
            has_raw_hl = 1
        else:
            p_prof = PyDict_GetItem_Raw(sd, _K_profile_name)
            has_raw_hl = (p_prof != NULL and (p_prof == _V_HEADLESS or <object>p_prof == "HEADLESS"))
    else:
        deck_obj = state.deck
        st.deck_id = <int>_dget(_DECK_TO_ID, deck_obj, DECK_OTHER)
        st.stake = 0
        st.ante = 0
        st.money = <int>state.money
        st.joker_slots = <int>state.joker_slots if need_stencil else 0
        st.tarots_used = <int>state.tarots_used if need_fortune else 0
        st.skips = <int>state.skips if need_throwback else 0
        st.starting_deck_size = <int>state.starting_deck_size if need_erosion else 52
        st.hands_left = <int>state.hands_left
        st.discards_left = <int>state.discards_left
        st.hands_played = <int>state.hands_played
        st.total_hands_played = <int>state.total_hands_played
        st.probabilities_normal = <double>state.probabilities_normal
        has_raw_hl = bool(state.raw) or (state.profile_name == "HEADLESS")

    st.has_raw_or_headless = 1 if has_raw_hl else 0
    st.state_jokers_any_hidden = 0
    st.state_live_oops_cnt = 0
    cdef PyObject* sjd
    cdef PyObject* p_sjk
    if has_raw_hl:
        if prepacked_state_jokers:
            st.state_jokers_any_hidden = prepacked_any_hidden
            st.state_live_oops_cnt = prepacked_oops_cnt
        else:
            p_tmp = PyDict_GetItem_Raw(sd, _K_jokers) if sd != NULL else NULL
            sj_list = <object>p_tmp if p_tmp != NULL else state.jokers
            for sj in sj_list:
                sjd = _fast_dict_ptr(sj, _T_JOKER)
                if sjd != NULL:
                    if _pget_bool(sjd, _K_hidden):
                        st.state_jokers_any_hidden = 1
                    elif not _pget_bool(sjd, _K_debuff):
                        p_sjk = PyDict_GetItem_Raw(sjd, _K_key)
                        if p_sjk != NULL and (p_sjk == _V_j_oops or <object>p_sjk == "j_oops"):
                            st.state_live_oops_cnt += 1
                else:
                    if sj.hidden:
                        st.state_jokers_any_hidden = 1
                    elif (not sj.debuff) and sj.key == "j_oops":
                        st.state_live_oops_cnt += 1

    p_tmp = PyDict_GetItem_Raw(sd, _K_blind) if sd != NULL else NULL
    bl = <object>p_tmp if p_tmp != NULL else state.blind
    bld = _fast_dict_ptr(bl, _T_BLIND)
    if bld != NULL:
        p_bkey = PyDict_GetItem_Raw(bld, _K_key)
        bl_boss = _pget_bool(bld, _K_boss)
        bl_disabled = _pget_bool(bld, _K_disabled)
        eff_bl = (p_bkey != NULL and p_bkey != <PyObject*>None and PyObject_IsTrue(p_bkey)) and bl_boss and (not bl_disabled)
        st.effective_blind_active = 1 if eff_bl else 0
        st.blind_boss = bl_boss
        st.blind_disabled = bl_disabled
        if eff_bl:
            p_mv = PyDict_GetItem_Raw(_D_BLIND_KEY_TO_ID, p_bkey)
            if p_mv == NULL:
                p_tmp = PyDict_GetItem_Raw(bld, _K_name)
                if p_tmp != NULL and p_tmp != <PyObject*>None:
                    p_mv = PyDict_GetItem_Raw(_D_BLIND_KEY_TO_ID, p_tmp)
            st.blind_key_id = BL_NONE if p_mv == NULL else <int>PyLong_AsLong_Raw(p_mv)
            st.blind_only_hand_id = _pget_map(bld, _K_only_hand, _D_HAND_NAME_TO_ID, -1)
            p_deb = PyDict_GetItem_Raw(bld, _K_debuff)
        else:
            st.blind_key_id = BL_NONE
            st.blind_only_hand_id = -1
            p_deb = NULL
    else:
        eff_bl = bool(bl.key and bl.boss and not bl.disabled)
        st.effective_blind_active = 1 if eff_bl else 0
        if eff_bl:
            st.blind_boss = 1
            st.blind_disabled = 0
            bk_v = _dget(_BLIND_KEY_TO_ID, bl.key, None)
            if bk_v is None and bl.name:
                bk_v = _dget(_BLIND_KEY_TO_ID, bl.name, None)
            st.blind_key_id = BL_NONE if bk_v is None else <int>bk_v
            st.blind_only_hand_id = <int>_dget(_HAND_NAME_TO_ID, bl.only_hand, -1) if bl.only_hand else -1
            deb_o = bl.debuff
            p_deb = <PyObject*>deb_o if deb_o is not None else NULL
        else:
            st.blind_boss = 1 if bl.boss else 0
            st.blind_disabled = 1 if bl.disabled else 0
            st.blind_key_id = BL_NONE
            st.blind_only_hand_id = -1
            p_deb = NULL
    cdef dict deb = <dict>(<object>p_deb) if (eff_bl and p_deb != NULL and PyDict_Check_Raw(p_deb) and PyDict_Size_Raw(p_deb) > 0) else None
    if deb is not None:
        dh = _dget(deb, "hand", None)
        st.deb_hand_id = <int>_dget(_HAND_NAME_TO_ID, dh, -1) if dh else -1
        hge = _dget(deb, "h_size_ge", None)
        st.deb_h_size_ge = _obj_to_int(hge, 0) if hge else 0
        hle = _dget(deb, "h_size_le", None)
        st.deb_h_size_le = _obj_to_int(hle, 0) if hle else 0
    else:
        st.deb_hand_id = -1
        st.deb_h_size_ge = 0
        st.deb_h_size_le = 0

    cdef bint need_ox = eff_bl and (st.blind_key_id == BL_OX)
    cdef dict tgts = None
    if need_ox or need_idol or need_ancient:
        p_tmp = PyDict_GetItem_Raw(sd, _K_targets) if sd != NULL else NULL
        tgts_obj = <object>p_tmp if p_tmp != NULL else state.targets
        if PyDict_Check(tgts_obj):
            tgts = <dict>tgts_obj

    st.ox_hand_id = -1
    if need_ox:
        mp = _dget(tgts, "most_played_poker_hand", None) if tgts is not None else None
        if mp:
            st.ox_hand_id = <int>_dget(_HAND_NAME_TO_ID, mp, -1)
        else:
            p_tmp = PyDict_GetItem_Raw(sd, _K_hands) if sd != NULL else NULL
            st_hands = <object>p_tmp if p_tmp != NULL else state.hands
            if st_hands:
                mp_k = max(st_hands.items(), key=lambda kv: kv[1].played)[0]
                st.ox_hand_id = <int>_dget(_HAND_NAME_TO_ID, mp_k, -1)

    st.idol_rank_id = 0
    st.idol_suit_id = 0
    if need_idol and tgts is not None:
        ir = _dget(tgts, "idol_rank", None)
        isuit = _dget(tgts, "idol_suit", None)
        if ir and isuit:
            st.idol_rank_id = <int>_dget(RANK_TO_ID, ir, 0)
            st.idol_suit_id = <int>_dget(_SUIT_TO_ID, isuit, SUIT_NONE)

    st.ancient_suit_id = 0
    if need_ancient and tgts is not None:
        asuit = _dget(tgts, "ancient_suit", None)
        if asuit:
            st.ancient_suit_id = <int>_dget(_SUIT_TO_ID, asuit, SUIT_NONE)

    st.todo_hand_id = -1
    if need_todo:
        th = state.get_todo_hand()
        if th:
            st.todo_hand_id = <int>_dget(_HAND_NAME_TO_ID, th, -1)

    if need_blue_joker:
        p_tmp = PyDict_GetItem_Raw(sd, _K_remaining_deck) if sd != NULL else NULL
        st.remaining_deck_count = <int>len(<object>p_tmp if p_tmp != NULL else state.remaining_deck)
    else:
        st.remaining_deck_count = 0

    cdef object fd = None
    cdef bint need_fd = need_erosion or need_stone_tally or need_steel_tally or need_enhanced_tally
    st.has_full_deck = 0
    if need_fd:
        p_tmp = PyDict_GetItem_Raw(sd, _K_full_deck) if sd != NULL else NULL
        fd = <object>p_tmp if (p_tmp != NULL and p_tmp != <PyObject*>None) else state.full_deck
        if fd:
            st.has_full_deck = 1
            st.full_deck_count = <int>len(fd)
        else:
            st.full_deck_count = st.starting_deck_size
    else:
        st.full_deck_count = st.starting_deck_size
    st.stone_tally = 0
    st.steel_tally = 0
    st.enhanced_tally = 0
    cdef PyObject* fcd
    cdef PyObject* p_enh
    if fd and (need_stone_tally or need_steel_tally or need_enhanced_tally):
        for fc in fd:
            fcd = _fast_dict_ptr(fc, _T_CARD)
            if fcd != NULL:
                p_enh = PyDict_GetItem_Raw(fcd, _K_enhancement)
                if p_enh != NULL and p_enh != <PyObject*>None and p_enh != _V_none:
                    if <object>p_enh != "none":
                        if need_enhanced_tally:
                            st.enhanced_tally += 1
                        if need_stone_tally and (p_enh == _V_m_stone or <object>p_enh == "m_stone"):
                            st.stone_tally += 1
                        elif need_steel_tally and (p_enh == _V_m_steel or <object>p_enh == "m_steel"):
                            st.steel_tally += 1
            else:
                enh = fc.enhancement
                if need_enhanced_tally and enh != "none":
                    st.enhanced_tally += 1
                if need_stone_tally and enh == "m_stone":
                    st.stone_tally += 1
                if need_steel_tally and enh == "m_steel":
                    st.steel_tally += 1

    memset(st.observatory_cnt, 0, sizeof(st.observatory_cnt))
    p_tmp = PyDict_GetItem_Raw(sd, _K_vouchers) if sd != NULL else NULL
    vouchers_obj = <object>p_tmp if p_tmp != NULL else state.vouchers
    if vouchers_obj:
        p_tmp = PyDict_GetItem_Raw(sd, _K_consumables) if sd != NULL else NULL
        cons_obj = <object>p_tmp if p_tmp != NULL else state.consumables
        if cons_obj and ("v_observatory" in vouchers_obj):
            for cons in cons_obj:
                if cons.set == "Planet":
                    ph_id = _dget(_PLANET_TO_HAND_ID, cons.key, None)
                    if ph_id is not None:
                        st.observatory_cnt[<int>ph_id] += 1

    if need_all_hands:
        _pack_state_hands_all(state, st)
    else:
        memset(st.hand_present, 0, sizeof(st.hand_present))


# ==============================================================================
# Public API 1: fast_evaluate_poker_hand
# ==============================================================================
def fast_evaluate_poker_hand(
    object played,
    bint four_fingers=False,
    bint smeared=False,
    bint shortcut=False,
    bint splash=False,
    bint mark_hidden_faces=False,
):
    """Exact Cython replacement for `balatro_ai.engine.poker.evaluate_poker_hand`."""
    cdef list played_l = <list>played if PyList_CheckExact_Raw(<PyObject*>played) else (played if isinstance(played, list) else list(played))
    cdef dict results = {name: [] for name in _HAND_NAMES}
    cdef int n_hand = <int>len(played_l)
    if n_hand == 0:
        return "High Card", [], results
    if n_hand > MAX_STACK_CARDS:
        from balatro_ai.engine.poker import evaluate_poker_hand as _py_eval_poker_hand
        return _py_eval_poker_hand(
            played_l,
            four_fingers=bool(four_fingers),
            shortcut=bool(shortcut),
            smeared=bool(smeared),
            splash=bool(splash),
            mark_hidden_faces=bool(mark_hidden_faces),
        )

    cdef CardC cards[MAX_STACK_CARDS]

    cdef int i, j, lookup
    for i in range(n_hand):
        _pack_card(played_l[i], &cards[i], i)

    cdef EvalOutC ev
    _evaluate_hand_c(cards, n_hand, four_fingers, shortcut, smeared, splash, mark_hidden_faces, &ev)

    # Reconstruct exact poker_hands dict matching poker.py
    cdef dict buckets = {}
    for i in range(n_hand):
        if (not cards[i].hidden) and (cards[i].enh != ENH_STONE) and (2 <= cards[i].rank_id <= 14):
            buckets.setdefault(cards[i].rank_id, []).append(played_l[i])

    cdef list p5 = [buckets[ev.p5_rank]] if ev.p5_rank > 0 else []
    cdef list p4 = [buckets[ev.p4_rank]] if ev.p4_rank > 0 else []
    cdef list p3 = [buckets[ev.p3_rank]] if ev.p3_rank > 0 else []
    cdef list p2 = [buckets[ev.p2_ranks[i]] for i in range(ev.n_p2)]

    cdef list pflush = []
    if ev.flush_mask != 0ULL:
        pflush = [[played_l[i] for i in range(n_hand) if (ev.flush_mask >> i) & 1ULL]]

    cdef list pstraight = []
    cdef list st_cards
    if ev.straight_j_mask != 0U:
        st_cards = []
        for j in range(1, 15):
            if (ev.straight_j_mask >> j) & 1U:
                lookup = 14 if j == 1 else j
                st_cards.extend(buckets[lookup])
        pstraight = [st_cards]

    cdef list phighest = [[played_l[ev.highest_idx]]] if ev.highest_idx >= 0 else []

    if p5 and pflush:
        results["Flush Five"] = p5
    if p3 and p2 and pflush:
        results["Flush House"] = [list(p3[0]) + list(p2[0])]
    if p5:
        results["Five of a Kind"] = p5
    if pflush and pstraight:
        ret = list(pflush[0])
        seen = {id(c) for c in ret}
        for c in pstraight[0]:
            if id(c) not in seen:
                ret.append(c)
                seen.add(id(c))
        results["Straight Flush"] = [ret]
    if p4:
        results["Four of a Kind"] = p4
    if p3 and p2:
        results["Full House"] = [list(p3[0]) + list(p2[0])]
    if pflush:
        results["Flush"] = pflush
    if pstraight:
        results["Straight"] = pstraight
    if p3:
        results["Three of a Kind"] = p3
    if len(p2) == 2 or (len(p3) == 1 and len(p2) == 1):
        results["Two Pair"] = [list(p2[0]) + list(p2[1] if len(p2) > 1 else p3[0])]
    if p2:
        results["Pair"] = p2
    if phighest:
        results["High Card"] = phighest

    if results["Five of a Kind"]:
        results["Four of a Kind"] = [results["Five of a Kind"][0][:4]]
    if results["Four of a Kind"]:
        results["Three of a Kind"] = [results["Four of a Kind"][0][:3]]
    if results["Three of a Kind"]:
        results["Pair"] = [results["Three of a Kind"][0][:2]]

    cdef list scoring_hand = [played_l[i] for i in range(n_hand) if (ev.scoring_mask >> i) & 1ULL]
    return _HAND_NAMES[ev.top_id], scoring_hand, results


# ==============================================================================
# Public API 2: fast_score_hand
# ==============================================================================
def fast_score_hand(
    object state,
    object played,
    object held,
    object jokers=None,
):
    """Exact Cython replacement for `balatro_ai.engine.scorer.score_hand`."""
    cdef list played_l = <list>played if PyList_CheckExact_Raw(<PyObject*>played) else (played if isinstance(played, list) else list(played))
    cdef list held_l = <list>held if PyList_CheckExact_Raw(<PyObject*>held) else (held if isinstance(held, list) else list(held))
    cdef PyObject* sd_fs = _fast_dict_ptr(state, _T_STATE)
    cdef PyObject* p_sj = PyDict_GetItem_Raw(sd_fs, _K_jokers) if sd_fs != NULL else NULL
    cdef object sj_obj = <object>p_sj if (p_sj != NULL and p_sj != <PyObject*>None) else state.jokers
    cdef list state_jokers = <list>sj_obj if PyList_CheckExact_Raw(<PyObject*>sj_obj) else (sj_obj if isinstance(sj_obj, list) else list(sj_obj))
    cdef object aj_obj = state_jokers if jokers is None else jokers
    cdef list active_jokers = <list>aj_obj if PyList_CheckExact_Raw(<PyObject*>aj_obj) else (aj_obj if isinstance(aj_obj, list) else list(aj_obj))
    cdef int n_played = <int>len(played_l)
    if n_played > MAX_STACK_CARDS:
        from balatro_ai.engine.scorer import _score_hand_py
        return _score_hand_py(state, played_l, held_l, active_jokers)

    cdef int n_held = <int>len(held_l)
    cdef int n_jokers = <int>len(active_jokers)

    cdef CardC pl_c[MAX_STACK_CARDS]
    cdef CardC s_hd[MAX_STACK_HELD]
    cdef JokerC s_jk[MAX_STACK_JOKERS]

    cdef CardC* hd_c = s_hd
    cdef JokerC* jk_c = s_jk
    cdef bint heap_hd = 0, heap_jk = 0

    if n_held > MAX_STACK_HELD:
        heap_hd = 1
        hd_c = <CardC*>malloc(n_held * sizeof(CardC))
    if n_jokers > MAX_STACK_JOKERS:
        heap_jk = 1
        jk_c = <JokerC*>malloc(n_jokers * sizeof(JokerC))

    cdef int i
    cdef bint need_obelisk = 0, need_stone = 0, need_steel = 0, need_drivers = 0
    cdef bint need_idol = 0, need_ancient = 0, need_todo = 0
    cdef bint need_blue_joker = 0, need_erosion = 0, need_fortune = 0, need_throwback = 0, need_stencil = 0
    cdef bint need_hl = 0, need_dl = 0, need_hp = 0, need_thp = 0
    cdef bint four_fingers = 0, shortcut = 0, smeared = 0, splash = 0, pareidolia = 0
    cdef bint jk_any_hidden = 0
    cdef int jk_oops_cnt = 0
    cdef int jk_id_i

    for i in range(n_jokers):
        _pack_joker(active_jokers[i], &jk_c[i], i, -1, 0)
        if jk_c[i].hidden:
            jk_any_hidden = 1
        elif not jk_c[i].debuff:
            jk_id_i = jk_c[i].key_id
            if jk_id_i == JK_OOPS: jk_oops_cnt += 1
            elif jk_id_i == JK_FOUR_FINGERS: four_fingers = 1
            elif jk_id_i == JK_SHORTCUT: shortcut = 1
            elif jk_id_i == JK_SMEARED: smeared = 1
            elif jk_id_i == JK_SPLASH: splash = 1
            elif jk_id_i == JK_PAREIDOLIA: pareidolia = 1
            elif jk_id_i == JK_OBELISK: need_obelisk = 1
            elif jk_id_i == JK_STONE: need_stone = 1
            elif jk_id_i == JK_STEEL_JOKER: need_steel = 1
            elif jk_id_i == JK_DRIVERS_LICENSE: need_drivers = 1
            elif jk_id_i == JK_IDOL: need_idol = 1
            elif jk_id_i == JK_ANCIENT: need_ancient = 1
            elif jk_id_i == JK_TODO_LIST and jk_c[i].todo_hand_id < 0: need_todo = 1
            elif jk_id_i == JK_BLUE_JOKER: need_blue_joker = 1
            elif jk_id_i == JK_EROSION: need_erosion = 1
            elif jk_id_i == JK_FORTUNE_TELLER: need_fortune = 1
            elif jk_id_i == JK_THROWBACK: need_throwback = 1
            elif jk_id_i == JK_STENCIL: need_stencil = 1
            elif jk_id_i == JK_ACROBAT or jk_id_i == JK_DUSK: need_hl = 1
            elif jk_id_i == JK_MYSTIC_SUMMIT or jk_id_i == JK_BANNER: need_dl = 1
            elif jk_id_i == JK_DNA: need_hp = 1
            elif jk_id_i == JK_LOYALTY_CARD and jk_c[i].loyalty_remaining < 0: need_thp = 1
        elif jk_c[i].key_id == JK_STENCIL:
            need_stencil = 1

    cdef bint same_jokers = (active_jokers is state_jokers)
    if (not same_jokers) and PyList_CheckExact_Raw(<PyObject*>state_jokers) and PyList_CheckExact_Raw(<PyObject*>active_jokers):
        if len(state_jokers) == n_jokers:
            same_jokers = 1
            for i in range(n_jokers):
                if PyList_GET_ITEM_Raw(<PyObject*>state_jokers, i) != PyList_GET_ITEM_Raw(<PyObject*>active_jokers, i):
                    same_jokers = 0
                    break

    cdef StateC st_c
    _pack_state_common(
        state, &st_c, need_obelisk,
        need_stone, need_steel, need_drivers, need_idol, need_ancient, need_todo,
        need_blue_joker, need_erosion, need_fortune, need_throwback, need_stencil,
        same_jokers, jk_any_hidden, jk_oops_cnt,
        need_hl, need_dl, need_hp, need_thp, sd_fs,
    )
    if need_todo and st_c.todo_hand_id >= 0:
        for i in range(n_jokers):
            if jk_c[i].key_id == JK_TODO_LIST and jk_c[i].todo_hand_id < 0:
                jk_c[i].todo_hand_id = st_c.todo_hand_id

    cdef bint is_pillar = st_c.effective_blind_active and st_c.blind_key_id == BL_PILLAR
    for i in range(n_played):
        _pack_card(played_l[i], &pl_c[i], i, is_pillar, 0)
    for i in range(n_held):
        _pack_card(held_l[i], &hd_c[i], i, 0, 0)

    cdef bint is_mark = st_c.effective_blind_active and st_c.blind_key_id == BL_MARK
    cdef EvalOutC ev
    _evaluate_hand_c(
        pl_c, n_played, four_fingers, shortcut, smeared, splash,
        (is_mark and (not pareidolia)), &ev
    )

    cdef PyObject* p_hands
    cdef PyObject* p_hi = NULL
    cdef PyObject* hd_p = NULL
    cdef object hinfo
    if not need_obelisk:
        p_hands = PyDict_GetItem_Raw(sd_fs, _K_hands) if sd_fs != NULL else NULL
        if p_hands != NULL and PyDict_Check_Raw(p_hands):
            p_hi = PyDict_GetItem_Raw(p_hands, <PyObject*>_HAND_NAMES[ev.top_id])
        else:
            hinfo = _dget(state.hands, _HAND_NAMES[ev.top_id], None)
            p_hi = <PyObject*>hinfo if hinfo is not None else NULL
        if p_hi != NULL and p_hi != <PyObject*>None:
            st_c.hand_present[ev.top_id] = 1
            hinfo = <object>p_hi
            hd_p = _fast_dict_ptr(hinfo, _T_HANDINFO)
            if hd_p != NULL:
                st_c.hand_visible[ev.top_id] = _pget_bool(hd_p, _K_visible)
                st_c.hand_level[ev.top_id] = _pget_int(hd_p, _K_level, 1)
                st_c.hand_chips[ev.top_id] = _pget_dbl(hd_p, _K_chips, 0.0)
                st_c.hand_mult[ev.top_id] = _pget_dbl(hd_p, _K_mult, 0.0)
                st_c.hand_l_chips[ev.top_id] = _pget_dbl(hd_p, _K_l_chips, 0.0)
                st_c.hand_l_mult[ev.top_id] = _pget_dbl(hd_p, _K_l_mult, 0.0)
                st_c.hand_played[ev.top_id] = _pget_int(hd_p, _K_played, 0)
                st_c.hand_played_this_round[ev.top_id] = _pget_int(hd_p, _K_played_this_round, 0)
            else:
                st_c.hand_visible[ev.top_id] = 1 if hinfo.visible else 0
                st_c.hand_level[ev.top_id] = <int>hinfo.level
                st_c.hand_chips[ev.top_id] = <double>hinfo.chips
                st_c.hand_mult[ev.top_id] = <double>hinfo.mult
                st_c.hand_l_chips[ev.top_id] = <double>hinfo.l_chips
                st_c.hand_l_mult[ev.top_id] = <double>hinfo.l_mult
                st_c.hand_played[ev.top_id] = <int>hinfo.played
                st_c.hand_played_this_round[ev.top_id] = <int>hinfo.played_this_round

    cdef ScoreOutC res_c
    _score_hand_c(&st_c, pl_c, n_played, hd_c, n_held, jk_c, n_jokers, &ev, &res_c)

    cdef list scoring_cards = []
    if (not res_c.debuffed_hand) and (res_c.vampired_mask != 0ULL or res_c.gold_masked_mask != 0ULL):
        for i in range(n_played):
            if (res_c.scoring_mask >> i) & 1ULL:
                if (res_c.vampired_mask >> i) & 1ULL:
                    cc = _py_copy.copy(played_l[i])
                    cc.enhancement = "none"
                    scoring_cards.append(cc)
                elif (res_c.gold_masked_mask >> i) & 1ULL:
                    cc = _py_copy.copy(played_l[i])
                    cc.enhancement = "m_gold"
                    scoring_cards.append(cc)
                else:
                    scoring_cards.append(played_l[i])
    else:
        for i in range(n_played):
            if (res_c.scoring_mask >> i) & 1ULL:
                scoring_cards.append(played_l[i])

    if heap_hd: free(hd_c)
    if heap_jk: free(jk_c)

    SR = _get_score_result_cls()
    cdef object min_py = <long long>res_c.min_score_dbl if (-4503599627370496.0 < res_c.min_score_dbl < 4503599627370496.0) else int(res_c.min_score_dbl)
    cdef object max_py = <long long>res_c.max_score_dbl if (-4503599627370496.0 < res_c.max_score_dbl < 4503599627370496.0) else int(res_c.max_score_dbl)
    return SR(
        _HAND_NAMES[res_c.hand_id],
        min_py,
        res_c.expected_score,
        max_py,
        res_c.debuffed_hand != 0,
        scoring_cards,
        res_c.expected_dollars,
        res_c.glass_count,
        res_c.resets_rtb != 0,
        res_c.resets_obelisk != 0,
        res_c.before_mult_gain,
        res_c.before_chips_gain,
        res_c.before_xmult_gain,
    )


# ==============================================================================
# Pure C CRN Blind Trajectory Simulator
# ==============================================================================
cdef inline unsigned long long _splitmix64(unsigned long long* state_rng) noexcept nogil:
    state_rng[0] += 0x9E3779B97F4A7C15ULL
    cdef unsigned long long z = state_rng[0]
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL
    return z ^ (z >> 31)


cdef inline double _rng_double(unsigned long long* state_rng) noexcept nogil:
    return (<double>(_splitmix64(state_rng) >> 11)) * (1.0 / 9007199254740992.0)


cdef inline int _rng_randrange(unsigned long long* state_rng, int n) noexcept nogil:
    if n <= 1:
        return 0
    return <int>((_splitmix64(state_rng) >> 16) % <unsigned long long>n)


cdef inline double _card_play_rank_c(
    const CardC* c, bint has_baron, bint has_stm, bint avoid_face, bint pareidolia,
    bint has_scholar, bint has_walkie, bint has_fib, bint has_odd, bint has_even, bint has_wee,
    bint has_bloodstone, bint has_ancient, int anc_suit_id, bint has_onyx, bint has_arrowhead,
    bint has_lusty, bint has_greedy, bint has_wrathful, bint has_gluttenous, bint has_sm,
) noexcept nogil:
    if c.debuff:
        return -100.0 + 0.01 * <double>c.rank_id
    if c.hidden:
        return -50.0
    cdef double s = <double>c.base_chips + <double>c.bonus_chips * 0.25
    if c.enh == ENH_GLASS: s += 30.0
    elif c.enh == ENH_STEEL: s -= 20.0
    elif c.enh == ENH_GOLD: s -= 10.0
    elif c.enh == ENH_BONUS or c.enh == ENH_MULT: s += 6.0
    if c.edition == ED_POLY: s += 24.0
    elif c.edition == ED_HOLO: s += 12.0
    elif c.edition == ED_FOIL: s += 8.0
    if c.seal == SEAL_RED: s += 8.0
    elif c.seal == SEAL_BLUE: s -= 14.0
    if c.enh != ENH_STONE:
        if c.rank_id == 13 and has_baron: s -= 28.0
        if c.rank_id == 12 and has_stm: s -= 18.0
        if has_scholar and c.rank_id == 14: s += 24.0
        if has_walkie and (c.rank_id == 10 or c.rank_id == 4): s += 18.0
        if has_fib and (c.rank_id == 14 or c.rank_id == 2 or c.rank_id == 3 or c.rank_id == 5 or c.rank_id == 8): s += 20.0
        if has_odd and (c.rank_id == 14 or c.rank_id == 3 or c.rank_id == 5 or c.rank_id == 7 or c.rank_id == 9): s += 14.0
        if has_even and (c.rank_id == 2 or c.rank_id == 4 or c.rank_id == 6 or c.rank_id == 8 or c.rank_id == 10): s += 12.0
        if has_wee and c.rank_id == 2: s += 16.0
    if has_bloodstone and _card_is_suit(c, SUIT_HEARTS, has_sm, 0): s += 22.0
    if has_ancient and anc_suit_id > 0 and _card_is_suit(c, anc_suit_id, has_sm, 0): s += 22.0
    if has_onyx and _card_is_suit(c, SUIT_CLUBS, has_sm, 0): s += 18.0
    if has_arrowhead and _card_is_suit(c, SUIT_SPADES, has_sm, 0): s += 16.0
    if has_lusty and _card_is_suit(c, SUIT_HEARTS, has_sm, 0): s += 9.0
    if has_greedy and _card_is_suit(c, SUIT_DIAMONDS, has_sm, 0): s += 9.0
    if has_wrathful and _card_is_suit(c, SUIT_SPADES, has_sm, 0): s += 9.0
    if has_gluttenous and _card_is_suit(c, SUIT_CLUBS, has_sm, 0): s += 9.0
    if avoid_face and _card_is_face(c, pareidolia, 0):
        s -= 50.0
    return s


cdef inline bint _rk_in_straight_c(const int* rk_cnts, int f_rk, int req_str, int max_gap) noexcept nogil:
    if f_rk < 2 or f_rk > 14 or rk_cnts[f_rk] <= 0:
        return 0
    cdef int t_i, r0, last, r, up, dn
    for t_i in range(2):
        if t_i == 0:
            r0 = f_rk
        elif f_rk == 14:
            r0 = 1
        else:
            break
        up = 0
        last = r0
        for r in range(r0 + 1, 14 if r0 == 1 else 15):
            if rk_cnts[r] > 0:
                if r - last <= max_gap:
                    up += 1
                    last = r
                else:
                    break
        dn = 0
        last = r0
        for r in range(r0 - 1, 0, -1):
            if rk_cnts[14 if r == 1 else r] > 0:
                if last - r <= max_gap:
                    dn += 1
                    last = r
                else:
                    break
        if 1 + up + dn >= req_str:
            return 1
    return 0


cdef inline double _card_filler_cost_c(const CardC* c, bint has_baron, bint has_stm, bint pareidolia) noexcept nogil:
    if c.debuff:
        return -100.0
    if c.hidden:
        return -50.0
    cdef double cost = <double>c.base_chips + <double>c.bonus_chips * 0.25
    if c.enh == ENH_STEEL: cost += 100.0
    elif c.enh == ENH_GOLD: cost += 60.0
    elif c.enh == ENH_GLASS: cost += 50.0
    if c.seal == SEAL_BLUE: cost += 90.0
    elif c.seal == SEAL_RED: cost += 25.0
    elif c.seal == SEAL_GOLD: cost += 20.0
    if c.edition == ED_POLY: cost += 40.0
    elif c.edition == ED_HOLO: cost += 20.0
    elif c.edition == ED_FOIL: cost += 12.0
    if c.enh != ENH_STONE:
        if c.rank_id == 13 and has_baron: cost += 80.0
        if c.rank_id == 12 and has_stm: cost += 65.0
    return cost


cdef inline int _mult_xmult_tier_c(const CardC* c) noexcept nogil:
    if c.hidden or c.debuff:
        return 1
    if c.enh == ENH_GLASS or c.edition == ED_POLY:
        return 2
    if c.enh == ENH_MULT or c.edition == ED_HOLO:
        return 0
    return 1


cdef inline int _mult_xmult_tier_roll_c(
    const CardC* c,
    unsigned int cm_mask,
    bint has_sm,
    bint pareidolia,
    int anc_suit_id,
    int idol_rank_id,
    int idol_suit_id,
) noexcept nogil:
    if c.hidden or c.debuff:
        return 1
    cdef bint is_add = (c.enh == ENH_MULT or c.edition == ED_HOLO or c.enh == ENH_LUCKY)
    cdef bint is_xm = (c.enh == ENH_GLASS or c.edition == ED_POLY)
    cdef bint has_rk = (c.enh != ENH_STONE)
    cdef int rk = c.rank_id
    if cm_mask != 0U:
        if (cm_mask & 1U) and _card_is_face(c, pareidolia, 0): is_add = 1
        if (cm_mask & 2U) and has_rk and (rk == 14 or rk == 2 or rk == 3 or rk == 5 or rk == 8): is_add = 1
        if (cm_mask & 4U) and has_rk and (rk == 2 or rk == 4 or rk == 6 or rk == 8 or rk == 10): is_add = 1
        if (cm_mask & 8U) and has_rk and rk == 14: is_add = 1
        if (cm_mask & 16U) and has_rk and (rk == 4 or rk == 10): is_add = 1
        if (cm_mask & 32U) and _card_is_suit(c, SUIT_CLUBS, has_sm, 0): is_add = 1
        if (cm_mask & 64U) and _card_is_suit(c, SUIT_HEARTS, has_sm, 0): is_add = 1
        if (cm_mask & 128U) and _card_is_suit(c, SUIT_DIAMONDS, has_sm, 0): is_add = 1
        if (cm_mask & 256U) and _card_is_suit(c, SUIT_SPADES, has_sm, 0): is_add = 1
        if (cm_mask & 512U) and has_rk and (rk == 12 or rk == 13): is_xm = 1
        if (cm_mask & 1024U) and _card_is_suit(c, SUIT_HEARTS, has_sm, 0): is_xm = 1
        if (cm_mask & 2048U) and anc_suit_id > 0 and _card_is_suit(c, anc_suit_id, has_sm, 0): is_xm = 1
        if (cm_mask & 4096U) and idol_rank_id > 0 and idol_suit_id > 0 and has_rk and rk == idol_rank_id and _card_is_suit(c, idol_suit_id, has_sm, 0): is_xm = 1
    if is_add and (not is_xm):
        return 0
    if (not is_add) and (not is_xm):
        return 1
    if is_add and is_xm:
        return 2
    return 3


cdef inline bint _is_prot_sim_c(const CardC* c, bint has_baron, bint has_stm) noexcept nogil:
    if c.hidden:
        return 0
    if c.seal == SEAL_BLUE:
        return 1
    if c.debuff:
        return 0
    if c.enh == ENH_STEEL or c.enh == ENH_GOLD or c.enh == ENH_GLASS:
        return 1
    if c.enh != ENH_STONE:
        if has_baron and c.rank_id == 13:
            return 1
        if has_stm and c.rank_id == 12:
            return 1
    return 0


cdef inline int _hv_pen_c(const CardC* c, bint has_baron, bint has_stm) noexcept nogil:
    if c.hidden:
        return 0
    if c.seal == SEAL_BLUE:
        return 2
    if not c.debuff:
        if c.enh == ENH_STEEL:
            return 2
        if c.enh != ENH_STONE and c.enh != ENH_GLASS and ((has_baron and c.rank_id == 13) or (has_stm and c.rank_id == 12)):
            return 2
        if c.enh == ENH_GOLD:
            return 1
    return 0


cdef void _eval_best_play_c(
    const StateC* st,
    const CardC* hand,
    int n_hand,
    const JokerC* jokers,
    int n_jokers,
    int primary_hand_id,
    unsigned int repeatable_mask,
    int forced_idx,
    double need_now,
    int* best_idxs_out,
    int* best_n_out,
    ScoreOutC* best_res_out,
    int* rep_idxs_out,
    int* rep_n_out,
    ScoreOutC* rep_res_out,
) noexcept nogil:
    best_n_out[0] = 0
    rep_n_out[0] = 0
    if n_hand <= 0:
        memset(best_res_out, 0, sizeof(ScoreOutC))
        best_res_out.hand_id = HAND_HIGH_CARD
        memset(rep_res_out, 0, sizeof(ScoreOutC))
        rep_res_out.hand_id = HAND_HIGH_CARD
        return

    cdef bint has_ff = 0, has_sm = 0, has_sc = 0, has_sp = 0, pareidolia = 0
    cdef bint has_rtb = 0, has_obelisk = 0, has_bb = 0, has_sq = 0, has_half = 0
    cdef bint has_photo = 0, has_chad = 0, has_trib = 0, has_baron = 0, has_stm = 0, has_rf = 0
    cdef bint high_var = 0
    cdef bint has_scholar = 0, has_walkie = 0, has_fib = 0, has_odd = 0, has_even = 0, has_wee = 0
    cdef bint has_bloodstone = 0, has_ancient = 0, has_onyx = 0, has_arrowhead = 0
    cdef bint has_lusty = 0, has_greedy = 0, has_wrathful = 0, has_gluttenous = 0
    cdef bint has_seeing_double = 0, has_flower_pot = 0
    cdef int i, j, k, s_id, rk, req_flush, req_str, max_gap
    cdef int n_cands = 0
    cdef unsigned long long seen_masks[160]
    cdef int cand_idxs[160][5]
    cdef int cand_lens[160]
    cdef int n_hid = 0, n_vis = 0, hid_lim, hid_n, psy_bs = SUIT_SPADES, psy_ms = 0, psy_sc, r_hi
    cdef int n_hid_cand, hid_slot, proxy_rk
    cdef double f_cost
    cdef bint allow_hid_probe, has_f_in_s, hid_tie, sd_found, fp_found
    cdef int sd_c_i, sd_o_i, sd_rk1, sd_rk2
    cdef int fp_a, fp_b, fp_i1, fp_i2, fp_j1, fp_j2, fp_lim, fp_m, fp_wild, fp_cnt, fp_cov
    cdef int fp_idxs[5]
    cdef int fp_n, fp_seen_m, fp_pick, fp_sc_idx
    cdef int str_seq_save[5]
    cdef int str_seq_n = 0

    for i in range(n_jokers):
        if jokers[i].hidden or jokers[i].debuff:
            continue
        k = jokers[i].key_id
        if k == JK_FOUR_FINGERS: has_ff = 1
        elif k == JK_SMEARED: has_sm = 1
        elif k == JK_SHORTCUT: has_sc = 1
        elif k == JK_SPLASH: has_sp = 1
        elif k == JK_PAREIDOLIA: pareidolia = 1
        elif k == JK_RIDE_THE_BUS: has_rtb = 1
        elif k == JK_OBELISK: has_obelisk = 1
        elif k == JK_BLACKBOARD: has_bb = 1
        elif k == JK_SQUARE: has_sq = 1
        elif k == JK_HALF: has_half = 1
        elif k == JK_PHOTOGRAPH: has_photo = 1
        elif k == JK_HANGING_CHAD: has_chad = 1
        elif k == JK_TRIBOULET: has_trib = 1
        elif k == JK_BARON: has_baron = 1
        elif k == JK_SHOOT_THE_MOON: has_stm = 1
        elif k == JK_RAISED_FIST: has_rf = 1
        elif k == JK_BLOODSTONE: high_var = 1; has_bloodstone = 1
        elif k == JK_MISPRINT: high_var = 1
        elif k == JK_SCHOLAR: has_scholar = 1
        elif k == JK_WALKIE_TALKIE: has_walkie = 1
        elif k == JK_FIBONACCI: has_fib = 1
        elif k == JK_ODD_TODD: has_odd = 1
        elif k == JK_EVEN_STEVEN: has_even = 1
        elif k == JK_WEE: has_wee = 1
        elif k == JK_ANCIENT: has_ancient = 1
        elif k == JK_ONYX_AGATE: has_onyx = 1
        elif k == JK_ARROWHEAD: has_arrowhead = 1
        elif k == JK_LUSTY_JOKER: has_lusty = 1
        elif k == JK_GREEDY_JOKER: has_greedy = 1
        elif k == JK_WRATHFUL_JOKER: has_wrathful = 1
        elif k == JK_GLUTTENOUS_JOKER: has_gluttenous = 1
        elif k == JK_SEEING_DOUBLE: has_seeing_double = 1
        elif k == JK_FLOWER_POT: has_flower_pot = 1

    cdef bint is_psychic = st.effective_blind_active and st.blind_key_id == BL_PSYCHIC and n_hand >= 5
    cdef bint is_mark = st.effective_blind_active and st.blind_key_id == BL_MARK

    if n_hand > 32:
        n_hand = 32
    for i in range(n_hand):
        if hand[i].hidden:
            n_hid += 1
    n_vis = n_hand - n_hid
    # Helper macro-like local insertion: validate, apply forced & psychic pad, order left-to-right, dedup by bitmask
    cdef int tmp_arr[5]
    cdef int tmp_n
    cdef unsigned long long m_mask
    cdef bint has_forced_in, dup_m
    cdef double scores_rk[32]
    cdef int order_buf[32]
    cdef int c_i, c_j, tmp_swap

    for i in range(n_hand):
        scores_rk[i] = _card_play_rank_c(
            &hand[i], has_baron, has_stm, has_rtb, pareidolia,
            has_scholar, has_walkie, has_fib, has_odd, has_even, has_wee,
            has_bloodstone, has_ancient, st.ancient_suit_id, has_onyx, has_arrowhead,
            has_lusty, has_greedy, has_wrathful, has_gluttenous, has_sm,
        )

    # Sort all hand indices descending by play rank into order_buf
    for i in range(n_hand):
        order_buf[i] = i
    for i in range(1, n_hand):
        c_i = order_buf[i]
        c_j = i - 1
        while c_j >= 0 and scores_rk[order_buf[c_j]] < scores_rk[c_i]:
            order_buf[c_j + 1] = order_buf[c_j]
            c_j -= 1
        order_buf[c_j + 1] = c_i

    cdef int suit_list[4]
    suit_list[0] = SUIT_SPADES; suit_list[1] = SUIT_HEARTS; suit_list[2] = SUIT_CLUBS; suit_list[3] = SUIT_DIAMONDS

    # Inline candidate collector using fixed candidate slots
    # 1. Flushes (seed forced_idx if matching suit)
    req_flush = 4 if has_ff else 5
    cdef int suited_cnt
    cdef int f_buf[5]
    for s_id in range(4):
        suited_cnt = 0
        if forced_idx >= 0 and forced_idx < n_hand and (not hand[forced_idx].hidden) and _card_is_suit(&hand[forced_idx], suit_list[s_id], has_sm, 1):
            f_buf[0] = forced_idx
            suited_cnt = 1
        for i in range(n_hand):
            k = order_buf[i]
            if k == forced_idx and suited_cnt > 0 and f_buf[0] == forced_idx:
                continue
            if (not hand[k].hidden) and _card_is_suit(&hand[k], suit_list[s_id], has_sm, 1):
                if suited_cnt < 5:
                    f_buf[suited_cnt] = k
                suited_cnt += 1
        if is_psychic and suited_cnt > psy_ms:
            psy_ms = suited_cnt
            psy_bs = suit_list[s_id]
        if suited_cnt >= req_flush and n_cands < 32:
            tmp_n = 5 if suited_cnt >= 5 else suited_cnt
            for i in range(tmp_n):
                cand_idxs[n_cands][i] = f_buf[i]
            cand_lens[n_cands] = tmp_n
            n_cands += 1

    # 2. Rank groups (descending by group size, then rank)
    cdef int grp_idx[15][8]
    cdef int grp_len[15]
    for i in range(15):
        grp_len[i] = 0
    for i in range(n_hand):
        k = order_buf[i]
        if (not hand[k].hidden) and (hand[k].enh != ENH_STONE) and (2 <= hand[k].rank_id <= 14):
            rk = hand[k].rank_id
            if grp_len[rk] < 8:
                grp_idx[rk][grp_len[rk]] = k
                grp_len[rk] += 1

    cdef int pg_ranks[8]
    cdef int n_pg = 0
    for rk in range(14, 1, -1):
        if grp_len[rk] >= 2 and n_pg < 8:
            pg_ranks[n_pg] = rk
            n_pg += 1
    # Sort pg_ranks by (grp_len desc, scores_rk[grp_idx[rk][0]] desc)
    for i in range(1, n_pg):
        c_i = pg_ranks[i]
        c_j = i - 1
        while c_j >= 0 and (
            grp_len[pg_ranks[c_j]] < grp_len[c_i]
            or (grp_len[pg_ranks[c_j]] == grp_len[c_i] and scores_rk[grp_idx[pg_ranks[c_j]][0]] < scores_rk[grp_idx[c_i][0]])
        ):
            pg_ranks[c_j + 1] = pg_ranks[c_j]
            c_j -= 1
        pg_ranks[c_j + 1] = c_i

    for i in range(2 if n_pg >= 2 else n_pg):
        rk = pg_ranks[i]
        if n_cands < 32:
            cand_idxs[n_cands][0] = grp_idx[rk][0]
            cand_idxs[n_cands][1] = grp_idx[rk][1]
            cand_lens[n_cands] = 2
            n_cands += 1
        if grp_len[rk] >= 3 and n_cands < 32:
            cand_idxs[n_cands][0] = grp_idx[rk][0]
            cand_idxs[n_cands][1] = grp_idx[rk][1]
            cand_idxs[n_cands][2] = grp_idx[rk][2]
            cand_lens[n_cands] = 3
            n_cands += 1
        if grp_len[rk] >= 4 and n_cands < 32:
            for j in range(4):
                cand_idxs[n_cands][j] = grp_idx[rk][j]
            cand_lens[n_cands] = 4
            n_cands += 1
        if grp_len[rk] >= 5 and n_cands < 32:
            for j in range(5):
                cand_idxs[n_cands][j] = grp_idx[rk][j]
            cand_lens[n_cands] = 5
            n_cands += 1

    # Face pair if Photo/Trib
    if (has_photo or has_trib) and n_pg >= 1:
        for i in range(n_pg):
            rk = pg_ranks[i]
            k = grp_idx[rk][0]
            if (not hand[k].debuff) and ((rk in (12, 13)) if (has_trib and not has_photo) else _card_is_face(&hand[k], pareidolia, 0)):
                if n_cands < 28:
                    cand_idxs[n_cands][0] = grp_idx[rk][0]
                    cand_idxs[n_cands][1] = grp_idx[rk][1]
                    cand_lens[n_cands] = 2
                    n_cands += 1
                break

    # Non-face pair if RTB
    if has_rtb and n_pg >= 1:
        for i in range(n_pg):
            rk = pg_ranks[i]
            if not _card_is_face(&hand[grp_idx[rk][0]], pareidolia, 0):
                if n_cands < 40:
                    cand_idxs[n_cands][0] = grp_idx[rk][0]
                    cand_idxs[n_cands][1] = grp_idx[rk][1]
                    cand_lens[n_cands] = 2
                    n_cands += 1
                break

    # Seeing Double: Club + non-Club Pair (or Two Pair fallback)
    if has_seeing_double and n_pg >= 1:
        sd_found = 0
        for i in range(n_pg):
            rk = pg_ranks[i]
            sd_c_i = -1; sd_o_i = -1
            for j in range(grp_len[rk]):
                k = grp_idx[rk][j]
                if (not hand[k].debuff) and _card_is_suit(&hand[k], SUIT_CLUBS, has_sm, 0):
                    sd_c_i = k
                    break
            if sd_c_i >= 0:
                for j in range(grp_len[rk]):
                    k = grp_idx[rk][j]
                    if k != sd_c_i and (not hand[k].debuff) and (
                        _card_is_suit(&hand[k], SUIT_HEARTS, has_sm, 0)
                        or _card_is_suit(&hand[k], SUIT_DIAMONDS, has_sm, 0)
                        or _card_is_suit(&hand[k], SUIT_SPADES, has_sm, 0)
                    ):
                        sd_o_i = k
                        break
            if sd_c_i >= 0 and sd_o_i >= 0 and n_cands < 42:
                cand_idxs[n_cands][0] = sd_c_i
                cand_idxs[n_cands][1] = sd_o_i
                cand_lens[n_cands] = 2
                n_cands += 1
                sd_found = 1
                break
        if (not sd_found) and n_pg >= 2 and n_cands < 42:
            sd_rk1 = -1; sd_rk2 = -1; sd_c_i = -1; sd_o_i = -1
            for i in range(n_pg):
                rk = pg_ranks[i]
                for j in range(grp_len[rk]):
                    k = grp_idx[rk][j]
                    if (not hand[k].debuff) and _card_is_suit(&hand[k], SUIT_CLUBS, has_sm, 0):
                        sd_rk1 = rk; sd_c_i = k
                        break
                if sd_rk1 >= 0:
                    break
            if sd_rk1 >= 0:
                for i in range(n_pg):
                    rk = pg_ranks[i]
                    if rk == sd_rk1:
                        continue
                    for j in range(grp_len[rk]):
                        k = grp_idx[rk][j]
                        if (not hand[k].debuff) and (
                            _card_is_suit(&hand[k], SUIT_HEARTS, has_sm, 0)
                            or _card_is_suit(&hand[k], SUIT_DIAMONDS, has_sm, 0)
                            or _card_is_suit(&hand[k], SUIT_SPADES, has_sm, 0)
                        ):
                            sd_rk2 = rk; sd_o_i = k
                            break
                    if sd_rk2 >= 0:
                        break
                if sd_rk2 >= 0:
                    cand_idxs[n_cands][0] = sd_c_i
                    cand_idxs[n_cands][1] = grp_idx[sd_rk1][1] if grp_idx[sd_rk1][0] == sd_c_i else grp_idx[sd_rk1][0]
                    cand_idxs[n_cands][2] = sd_o_i
                    cand_idxs[n_cands][3] = grp_idx[sd_rk2][1] if grp_idx[sd_rk2][0] == sd_o_i else grp_idx[sd_rk2][0]
                    cand_lens[n_cands] = 4
                    n_cands += 1

    # Flower Pot: 4-suit Two Pair candidate
    if has_flower_pot and n_pg >= 2 and n_cands < 42:
        fp_found = 0
        fp_lim = 4 if n_pg >= 4 else n_pg
        for fp_a in range(fp_lim):
            if fp_found: break
            for fp_b in range(fp_a + 1, fp_lim):
                if fp_found: break
                for fp_i1 in range(grp_len[pg_ranks[fp_a]]):
                    if fp_found: break
                    for fp_i2 in range(fp_i1 + 1, grp_len[pg_ranks[fp_a]]):
                        if fp_found: break
                        for fp_j1 in range(grp_len[pg_ranks[fp_b]]):
                            if fp_found: break
                            for fp_j2 in range(fp_j1 + 1, grp_len[pg_ranks[fp_b]]):
                                fp_idxs[0] = grp_idx[pg_ranks[fp_a]][fp_i1]
                                fp_idxs[1] = grp_idx[pg_ranks[fp_a]][fp_i2]
                                fp_idxs[2] = grp_idx[pg_ranks[fp_b]][fp_j1]
                                fp_idxs[3] = grp_idx[pg_ranks[fp_b]][fp_j2]
                                fp_m = 0; fp_wild = 0
                                for fp_sc_idx in range(4):
                                    k = fp_idxs[fp_sc_idx]
                                    if hand[k].debuff:
                                        continue
                                    if _card_is_wild(&hand[k]):
                                        fp_wild += 1
                                    elif _card_is_suit(&hand[k], SUIT_HEARTS, has_sm, 1) and not (fp_m & 1):
                                        fp_m |= 1
                                    elif _card_is_suit(&hand[k], SUIT_DIAMONDS, has_sm, 1) and not (fp_m & 2):
                                        fp_m |= 2
                                    elif _card_is_suit(&hand[k], SUIT_SPADES, has_sm, 1) and not (fp_m & 4):
                                        fp_m |= 4
                                    elif _card_is_suit(&hand[k], SUIT_CLUBS, has_sm, 1) and not (fp_m & 8):
                                        fp_m |= 8
                                fp_cov = (fp_m & 1) + ((fp_m >> 1) & 1) + ((fp_m >> 2) & 1) + ((fp_m >> 3) & 1) + fp_wild
                                if fp_cov >= 4:
                                    for fp_sc_idx in range(4):
                                        cand_idxs[n_cands][fp_sc_idx] = fp_idxs[fp_sc_idx]
                                    cand_lens[n_cands] = 4
                                    n_cands += 1
                                    fp_found = 1
                                    break

    # Two Pair & Full House
    if n_pg >= 2 and n_cands < 42:
        cand_idxs[n_cands][0] = grp_idx[pg_ranks[0]][0]
        cand_idxs[n_cands][1] = grp_idx[pg_ranks[0]][1]
        cand_idxs[n_cands][2] = grp_idx[pg_ranks[1]][0]
        cand_idxs[n_cands][3] = grp_idx[pg_ranks[1]][1]
        cand_lens[n_cands] = 4
        n_cands += 1
        if grp_len[pg_ranks[0]] >= 3 and n_cands < 42:
            cand_idxs[n_cands][0] = grp_idx[pg_ranks[0]][0]
            cand_idxs[n_cands][1] = grp_idx[pg_ranks[0]][1]
            cand_idxs[n_cands][2] = grp_idx[pg_ranks[0]][2]
            cand_idxs[n_cands][3] = grp_idx[pg_ranks[1]][0]
            cand_idxs[n_cands][4] = grp_idx[pg_ranks[1]][1]
            cand_lens[n_cands] = 5
            n_cands += 1

    # Square 4-card pair pad
    if has_sq and n_pg >= 1 and n_hand >= 4 and n_cands < 42:
        cand_idxs[n_cands][0] = grp_idx[pg_ranks[0]][0]
        cand_idxs[n_cands][1] = grp_idx[pg_ranks[0]][1]
        tmp_n = 2
        for i in range(n_hand - 1, -1, -1):
            k = order_buf[i]
            if k != cand_idxs[n_cands][0] and k != cand_idxs[n_cands][1]:
                cand_idxs[n_cands][tmp_n] = k
                tmp_n += 1
                if tmp_n == 4:
                    break
        cand_lens[n_cands] = tmp_n
        n_cands += 1

    # 3. Straight (seed forced_idx rank & window containing forced_idx)
    req_str = 4 if has_ff else 5
    max_gap = 2 if has_sc else 1
    cdef int best_by_r[15]
    for i in range(15):
        best_by_r[i] = -1
    if forced_idx >= 0 and forced_idx < n_hand and (not hand[forced_idx].hidden) and (hand[forced_idx].enh != ENH_STONE) and (2 <= hand[forced_idx].rank_id <= 14):
        best_by_r[hand[forced_idx].rank_id] = forced_idx
    for i in range(n_hand):
        k = order_buf[i]
        if (not hand[k].hidden) and (hand[k].enh != ENH_STONE) and (2 <= hand[k].rank_id <= 14):
            if best_by_r[hand[k].rank_id] < 0:
                best_by_r[hand[k].rank_id] = k
    cdef int seq_c[5]
    cdef int seq_n = 0, last_r = -1, r_try
    for r_try in range(14, 0, -1):
        k = best_by_r[14 if r_try == 1 else r_try]
        if k < 0:
            continue
        if last_r < 0 or (1 <= (last_r - r_try) <= max_gap):
            seq_c[seq_n] = k
            seq_n += 1
            last_r = r_try
            if seq_n == req_str:
                str_seq_n = req_str
                for j in range(req_str):
                    str_seq_save[j] = seq_c[j]
                if n_cands < 42:
                    for j in range(req_str):
                        cand_idxs[n_cands][j] = seq_c[j]
                    cand_lens[n_cands] = req_str
                    n_cands += 1
                break
        else:
            seq_c[0] = k
            seq_n = 1
            last_r = r_try
    if forced_idx >= 0 and forced_idx < n_hand and (not hand[forced_idx].hidden) and (hand[forced_idx].enh != ENH_STONE) and (2 <= hand[forced_idx].rank_id <= 14) and n_cands < 32:
        for r_hi in range(14, req_str - 1, -1):
            if best_by_r[r_hi] < 0:
                continue
            seq_c[0] = best_by_r[r_hi]
            seq_n = 1
            last_r = r_hi
            has_f_in_s = (seq_c[0] == forced_idx)
            for r_try in range(r_hi - 1, 0, -1):
                if r_try == 1 and r_hi == 14:
                    continue
                k = best_by_r[14 if r_try == 1 else r_try]
                if k < 0:
                    continue
                if 1 <= (last_r - r_try) <= max_gap:
                    seq_c[seq_n] = k
                    seq_n += 1
                    last_r = r_try
                    if k == forced_idx:
                        has_f_in_s = 1
                    if seq_n == req_str:
                        break
                else:
                    break
            if seq_n == req_str and has_f_in_s:
                for j in range(req_str):
                    cand_idxs[n_cands][j] = seq_c[j]
                cand_lens[n_cands] = req_str
                n_cands += 1
                break

    # Flower Pot: max-suit-diversity Straight + max-suit-diversity 4/5-card candidate
    if has_flower_pot:
        if str_seq_n >= 4 and n_cands < 44:
            fp_seen_m = 0
            for i in range(str_seq_n):
                rk = hand[str_seq_save[i]].rank_id
                fp_pick = str_seq_save[i]
                for j in range(grp_len[rk]):
                    k = grp_idx[rk][j]
                    if hand[k].debuff:
                        continue
                    if _card_is_wild(&hand[k]):
                        fp_pick = k
                        break
                    elif _card_is_suit(&hand[k], SUIT_HEARTS, has_sm, 1) and not (fp_seen_m & 1):
                        fp_pick = k; fp_seen_m |= 1; break
                    elif _card_is_suit(&hand[k], SUIT_DIAMONDS, has_sm, 1) and not (fp_seen_m & 2):
                        fp_pick = k; fp_seen_m |= 2; break
                    elif _card_is_suit(&hand[k], SUIT_SPADES, has_sm, 1) and not (fp_seen_m & 4):
                        fp_pick = k; fp_seen_m |= 4; break
                    elif _card_is_suit(&hand[k], SUIT_CLUBS, has_sm, 1) and not (fp_seen_m & 8):
                        fp_pick = k; fp_seen_m |= 8; break
                cand_idxs[n_cands][i] = fp_pick
            cand_lens[n_cands] = str_seq_n
            n_cands += 1
        if n_hand >= 4 and n_cands < 44:
            fp_n = 0
            for s_id in range(4):
                for i in range(n_hand):
                    k = order_buf[i]
                    if hand[k].hidden or hand[k].debuff:
                        continue
                    dup_m = 0
                    for j in range(fp_n):
                        if fp_idxs[j] == k:
                            dup_m = 1; break
                    if dup_m:
                        continue
                    if _card_is_suit(&hand[k], suit_list[s_id], has_sm, 0):
                        fp_idxs[fp_n] = k
                        fp_n += 1
                        break
            if fp_n == 4:
                if has_sp and n_hand >= 5:
                    for i in range(n_hand):
                        k = order_buf[i]
                        if k != fp_idxs[0] and k != fp_idxs[1] and k != fp_idxs[2] and k != fp_idxs[3]:
                            fp_idxs[4] = k; fp_n = 5; break
                for j in range(fp_n):
                    cand_idxs[n_cands][j] = fp_idxs[j]
                cand_lens[n_cands] = fp_n
                n_cands += 1

    # 4. High Card candidates
    if n_hand > 0 and n_cands < 44:
        cand_idxs[n_cands][0] = order_buf[0]
        cand_lens[n_cands] = 1
        n_cands += 1
    if has_rtb and n_cands < 44:
        for i in range(n_hand):
            k = order_buf[i]
            if not _card_is_face(&hand[k], pareidolia, 0):
                cand_idxs[n_cands][0] = k
                cand_lens[n_cands] = 1
                n_cands += 1
                break
    if has_sp and n_hand >= 2 and n_cands < 44:
        tmp_n = 5 if n_hand >= 5 else n_hand
        for i in range(tmp_n):
            cand_idxs[n_cands][i] = order_buf[i]
        cand_lens[n_cands] = tmp_n
        n_cands += 1
    if has_sq and n_hand >= 4 and n_cands < 44:
        for i in range(4):
            cand_idxs[n_cands][i] = order_buf[n_hand - 1 - i]
        cand_lens[n_cands] = 4
        n_cands += 1
    if is_mark and n_cands < 44:
        for i in range(n_hand):
            if hand[i].hidden:
                cand_idxs[n_cands][0] = i
                cand_lens[n_cands] = 1
                n_cands += 1
                break

    # 5. Blackboard red-dump play candidates (leave all-black held hand for 3x)
    cdef int red_idxs[32]
    cdef int n_red = 0
    cdef int bb_tmp[5]
    cdef int bb_n
    if has_bb:
        for i in range(n_hand):
            k = order_buf[i]
            if (not hand[k].hidden) and not (
                _card_is_suit(&hand[k], SUIT_CLUBS, has_sm, 1)
                or _card_is_suit(&hand[k], SUIT_SPADES, has_sm, 1)
            ):
                red_idxs[n_red] = k
                n_red += 1
        if 1 <= n_red <= 4:
            if n_pg >= 1 and n_cands < 46:
                bb_tmp[0] = grp_idx[pg_ranks[0]][0]
                bb_tmp[1] = grp_idx[pg_ranks[0]][1]
                bb_n = 2
                for i in range(n_red):
                    k = red_idxs[i]
                    if k != bb_tmp[0] and k != bb_tmp[1]:
                        if bb_n < 5:
                            bb_tmp[bb_n] = k
                        bb_n += 1
                if bb_n <= 5:
                    for j in range(bb_n):
                        cand_idxs[n_cands][j] = bb_tmp[j]
                    cand_lens[n_cands] = bb_n
                    n_cands += 1
            if n_hand > 0 and n_cands < 46:
                bb_tmp[0] = order_buf[0]
                bb_n = 1
                for i in range(n_red):
                    k = red_idxs[i]
                    if k != bb_tmp[0]:
                        if bb_n < 5:
                            bb_tmp[bb_n] = k
                        bb_n += 1
                if bb_n <= 5:
                    for j in range(bb_n):
                        cand_idxs[n_cands][j] = bb_tmp[j]
                    cand_lens[n_cands] = bb_n
                    n_cands += 1
        elif n_red == 5 and n_cands < 46:
            for j in range(5):
                cand_idxs[n_cands][j] = red_idxs[j]
            cand_lens[n_cands] = 5
            n_cands += 1

    # 6. Raised Fist low-card dump play candidates (raise lowest held rank)
    cdef int rf_low[32]
    cdef double rf_keys[32]
    cdef int n_rf = 0, rf_lim
    cdef double rf_k_tmp
    if has_rf and n_hand > 1:
        rf_lim = 3 if has_half else 5
        if rf_lim >= n_hand:
            rf_lim = n_hand - 1
        for i in range(n_hand):
            if (
                (not hand[i].hidden)
                and hand[i].enh != ENH_STONE
                and hand[i].enh != ENH_STEEL
                and hand[i].seal != SEAL_BLUE
            ):
                rf_low[n_rf] = i
                rf_keys[n_rf] = <double>hand[i].rank_id * 10000.0 + (0.0 if hand[i].debuff else 1000.0) + scores_rk[i]
                n_rf += 1
        for i in range(1, n_rf):
            c_i = rf_low[i]
            rf_k_tmp = rf_keys[i]
            c_j = i - 1
            while c_j >= 0 and rf_keys[c_j] > rf_k_tmp:
                rf_low[c_j + 1] = rf_low[c_j]
                rf_keys[c_j + 1] = rf_keys[c_j]
                c_j -= 1
            rf_low[c_j + 1] = c_i
            rf_keys[c_j + 1] = rf_k_tmp
        if n_rf >= 1 and rf_lim >= 2:
            if n_pg >= 1 and rf_lim > 2 and n_cands < 47:
                cand_idxs[n_cands][0] = grp_idx[pg_ranks[0]][0]
                cand_idxs[n_cands][1] = grp_idx[pg_ranks[0]][1]
                tmp_n = 2
                for i in range(n_rf):
                    k = rf_low[i]
                    if k != cand_idxs[n_cands][0] and k != cand_idxs[n_cands][1]:
                        cand_idxs[n_cands][tmp_n] = k
                        tmp_n += 1
                        if tmp_n >= rf_lim:
                            break
                if tmp_n > 2:
                    cand_lens[n_cands] = tmp_n
                    n_cands += 1
            if n_cands < 47:
                cand_idxs[n_cands][0] = order_buf[0]
                tmp_n = 1
                for i in range(n_rf):
                    k = rf_low[i]
                    if k != cand_idxs[n_cands][0]:
                        cand_idxs[n_cands][tmp_n] = k
                        tmp_n += 1
                        if tmp_n >= rf_lim:
                            break
                if tmp_n > 1:
                    cand_lens[n_cands] = tmp_n
                    n_cands += 1
            if n_rf >= 2 and n_cands < 47:
                tmp_n = n_rf if n_rf <= rf_lim else rf_lim
                for i in range(tmp_n):
                    cand_idxs[n_cands][i] = rf_low[i]
                cand_lens[n_cands] = tmp_n
                n_cands += 1

    allow_hid_probe = not (st.effective_blind_active and (st.blind_key_id == BL_TOOTH or st.blind_key_id == BL_SERPENT))
    if n_hid >= 2 and allow_hid_probe and n_cands < 48:
        hid_lim = 3 if has_half else (4 if has_sq else 5)
        hid_n = 0
        for i in range(n_hand):
            if hand[i].hidden and hid_n < hid_lim:
                cand_idxs[n_cands][hid_n] = i
                hid_n += 1
        if hid_n >= 2:
            cand_lens[n_cands] = hid_n
            n_cands += 1
        if is_mark and (not pareidolia) and n_hid >= 4:
            if hid_lim != 4 and n_cands < 48:
                hid_n = 0
                for i in range(n_hand):
                    if hand[i].hidden and hid_n < 4:
                        cand_idxs[n_cands][hid_n] = i
                        hid_n += 1
                if hid_n == 4:
                    cand_lens[n_cands] = 4
                    n_cands += 1
            if n_hid >= 5 and hid_lim != 5 and n_cands < 48:
                hid_n = 0
                for i in range(n_hand):
                    if hand[i].hidden and hid_n < 5:
                        cand_idxs[n_cands][hid_n] = i
                        hid_n += 1
                if hid_n == 5:
                    cand_lens[n_cands] = 5
                    n_cands += 1

    # Pure-physics Stone card attachment for all <5-card base plays (exact _score_hand_c handles Half/Square/Psychic/Vampire)
    cdef int stone_idxs[32]
    cdef int av_s[32]
    cdef int n_stones = 0, base_cn, k_st, ci_s, av_n, s_j, bp_len, max_add_s
    cdef unsigned long long bp_mask_s
    for i in range(n_hand):
        k = order_buf[i]
        if (not hand[k].hidden) and (not hand[k].debuff) and hand[k].enh == ENH_STONE:
            stone_idxs[n_stones] = k
            n_stones += 1
    if n_stones > 0:
        base_cn = n_cands
        max_add_s = 5 if n_stones >= 5 else n_stones
        for k_st in range(1, max_add_s + 1):
            if n_cands < 160:
                for s_j in range(k_st):
                    cand_idxs[n_cands][s_j] = stone_idxs[s_j]
                cand_lens[n_cands] = k_st
                n_cands += 1
        for ci_s in range(base_cn):
            bp_len = cand_lens[ci_s]
            if 0 < bp_len < 5:
                bp_mask_s = 0ULL
                for s_j in range(bp_len):
                    bp_mask_s |= (1ULL << cand_idxs[ci_s][s_j])
                av_n = 0
                for s_j in range(n_stones):
                    if not ((bp_mask_s >> stone_idxs[s_j]) & 1ULL):
                        av_s[av_n] = stone_idxs[s_j]
                        av_n += 1
                if av_n > 0:
                    max_add_s = (5 - bp_len) if av_n > (5 - bp_len) else av_n
                    for k_st in range(1, max_add_s + 1):
                        if n_cands < 160:
                            for s_j in range(bp_len):
                                cand_idxs[n_cands][s_j] = cand_idxs[ci_s][s_j]
                            for s_j in range(k_st):
                                cand_idxs[n_cands][bp_len + s_j] = av_s[s_j]
                            cand_lens[n_cands] = bp_len + k_st
                            n_cands += 1

    if n_cands == 0 and n_hand > 0:
        tmp_n = 5 if n_hand >= 5 else n_hand
        for i in range(tmp_n):
            cand_idxs[0][i] = i
        cand_lens[0] = tmp_n
        n_cands = 1

    # Post-process candidates: forced_idx, psychic 5-card pad, left-to-right Photo/Chad/Glass ordering, dedup, score
    cdef int n_seen = 0
    cdef CardC pl_buf[5]
    cdef CardC hd_buf[MAX_STACK_HELD]
    cdef ScoreOutC sc_res
    cdef double cur_val, best_val = -1e18, rep_val = -1e18
    cdef int best_deb = -1, rep_deb = -1
    cdef bint has_best = 0, has_rep = 0
    cdef double p_key[5]
    cdef double rtb_mult = 0.0, ob_x = 1.0

    for i in range(n_jokers):
        if not jokers[i].hidden and not jokers[i].debuff:
            if jokers[i].key_id == JK_RIDE_THE_BUS:
                rtb_mult += jokers[i].mult
            elif jokers[i].key_id == JK_OBELISK and jokers[i].x_mult > ob_x:
                ob_x = jokers[i].x_mult

    # Store scored candidates for RTB/Obelisk non-reset filtering
    cdef int sc_cand_idxs[160][5]
    cdef int sc_cand_lens[160]
    cdef ScoreOutC sc_cand_res[160]
    cdef double sc_cand_val[160]
    cdef int n_scored = 0

    for c_i in range(n_cands):
        tmp_n = cand_lens[c_i]
        m_mask = 0ULL
        has_forced_in = 0
        for j in range(tmp_n):
            k = cand_idxs[c_i][j]
            tmp_arr[j] = k
            m_mask |= (1ULL << k)
            if k == forced_idx:
                has_forced_in = 1
        if forced_idx >= 0 and (not has_forced_in):
            if tmp_n < 5:
                tmp_arr[tmp_n] = forced_idx
                tmp_n += 1
            else:
                m_mask &= ~(1ULL << tmp_arr[tmp_n - 1])
                tmp_arr[tmp_n - 1] = forced_idx
            m_mask |= (1ULL << forced_idx)
        if is_psychic and tmp_n < 5:
            # Pad with lowest filler cost (avoid breaking pairs / flush suit)
            while tmp_n < 5:
                c_j = -1
                cur_val = 1e18
                for i in range(n_hand):
                    if not ((m_mask >> i) & 1ULL):
                        f_cost = _card_filler_cost_c(&hand[i], has_baron, has_stm, pareidolia)
                        if (not hand[i].hidden) and hand[i].enh != ENH_STONE and (2 <= hand[i].rank_id <= 14) and grp_len[hand[i].rank_id] >= 2:
                            f_cost += 40.0
                        if psy_ms >= 3 and (not hand[i].hidden) and _card_is_suit(&hand[i], psy_bs, has_sm, 1):
                            f_cost += 25.0
                        if f_cost < cur_val:
                            cur_val = f_cost
                            c_j = i
                if c_j < 0:
                    break
                tmp_arr[tmp_n] = c_j
                m_mask |= (1ULL << c_j)
                tmp_n += 1

        dup_m = 0
        for j in range(n_seen):
            if seen_masks[j] == m_mask:
                dup_m = 1
                break
        if dup_m:
            continue
        seen_masks[n_seen] = m_mask
        n_seen += 1

        # Left-to-right ordering: +Mult/Holo BEFORE plain BEFORE Glass/Polychrome;
        # if Hanging Chad is active, put best Chad trigger in slot 0 first.
        if tmp_n > 1:
            if has_chad:
                c_j = 0
                cur_val = -1e18
                for j in range(tmp_n):
                    k = tmp_arr[j]
                    p_key[j] = (
                        ((10000.0 if (has_photo or has_trib) else 60.0) + 10.0)
                        if (hand[k].hidden and is_mark)
                        else (
                            0.0 if hand[k].hidden else (
                                <double>hand[k].base_chips
                                + (0.0 if hand[k].debuff else (
                                    (10000.0 if ((has_photo and _scorer_card_is_face(&hand[k], pareidolia, is_mark)) or (has_trib and hand[k].enh != ENH_STONE and (hand[k].rank_id == 12 or hand[k].rank_id == 13))) else 0.0)
                                    + (1000.0 if (hand[k].enh == ENH_GLASS or hand[k].edition == ED_POLY) else 0.0)
                                    + (200.0 if hand[k].seal == SEAL_RED else 0.0)
                                    + (50.0 if (hand[k].enh == ENH_MULT or hand[k].edition == ED_HOLO) else 0.0)
                                ))
                            )
                        )
                    )
                    if p_key[j] > cur_val:
                        cur_val = p_key[j]
                        c_j = j
                if c_j > 0:
                    tmp_swap = tmp_arr[c_j]
                    for j in range(c_j, 0, -1):
                        tmp_arr[j] = tmp_arr[j - 1]
                    tmp_arr[0] = tmp_swap
                for j in range(2, tmp_n):
                    tmp_swap = tmp_arr[j]
                    cur_val = <double>_mult_xmult_tier_c(&hand[tmp_swap])
                    c_j = j - 1
                    while c_j >= 1 and <double>_mult_xmult_tier_c(&hand[tmp_arr[c_j]]) > cur_val:
                        tmp_arr[c_j + 1] = tmp_arr[c_j]
                        c_j -= 1
                    tmp_arr[c_j + 1] = tmp_swap
            else:
                for j in range(1, tmp_n):
                    tmp_swap = tmp_arr[j]
                    cur_val = <double>_mult_xmult_tier_c(&hand[tmp_swap])
                    c_j = j - 1
                    while c_j >= 0 and <double>_mult_xmult_tier_c(&hand[tmp_arr[c_j]]) > cur_val:
                        tmp_arr[c_j + 1] = tmp_arr[c_j]
                        c_j -= 1
                    tmp_arr[c_j + 1] = tmp_swap

        for j in range(tmp_n):
            pl_buf[j] = hand[tmp_arr[j]]
        if is_mark and (not pareidolia) and tmp_n >= 4:
            n_hid_cand = 0
            for j in range(tmp_n):
                if pl_buf[j].hidden:
                    n_hid_cand += 1
            if n_hid_cand >= 4:
                hid_slot = 0
                for j in range(tmp_n):
                    if pl_buf[j].hidden:
                        if n_hid_cand == 4:
                            proxy_rk = 13 if hid_slot < 2 else (12 if hid_slot == 2 else 11)
                        else:
                            proxy_rk = 13 if hid_slot < 2 else (12 if hid_slot < 4 else 11)
                        pl_buf[j].hidden = 0
                        pl_buf[j].rank_id = proxy_rk
                        pl_buf[j].suit_id = SUIT_NONE
                        pl_buf[j].base_chips = 10
                        pl_buf[j].bonus_chips = 0
                        pl_buf[j].enh = ENH_NONE
                        pl_buf[j].edition = ED_NONE
                        pl_buf[j].seal = SEAL_NONE
                        hid_slot += 1
        c_j = 0
        for i in range(n_hand):
            if not ((m_mask >> i) & 1ULL):
                if c_j < MAX_STACK_HELD:
                    hd_buf[c_j] = hand[i]
                    c_j += 1

        _score_hand_c(st, pl_buf, tmp_n, hd_buf, c_j, jokers, n_jokers, NULL, &sc_res)

        if sc_res.debuffed_hand:
            cur_val = 0.0
        elif high_var:
            cur_val = 0.60 * sc_res.expected_score + 0.40 * sc_res.min_score_dbl
        elif sc_res.min_score_dbl < sc_res.expected_score:
            cur_val = 0.70 * sc_res.expected_score + 0.30 * sc_res.min_score_dbl
        else:
            cur_val = sc_res.expected_score

        for j in range(tmp_n):
            sc_cand_idxs[n_scored][j] = tmp_arr[j]
        sc_cand_lens[n_scored] = tmp_n
        sc_cand_res[n_scored] = sc_res
        sc_cand_val[n_scored] = cur_val
        n_scored += 1

    # RTB / Obelisk protection filters (with lethal & pace overrides)
    cdef bint active_cand[160]
    for i in range(n_scored):
        active_cand[i] = 1

    cdef int n_nr = 0
    cdef double best_nr_v, best_all_v
    cdef int best_nr_d, best_all_d
    if has_rtb:
        best_nr_d = -1; best_nr_v = -1e18
        best_all_d = -1; best_all_v = -1e18
        for i in range(n_scored):
            if not active_cand[i]:
                continue
            k = 0 if sc_cand_res[i].debuffed_hand else 1
            if k > best_all_d or (k == best_all_d and sc_cand_val[i] > best_all_v):
                best_all_d = k; best_all_v = sc_cand_val[i]
            if (not sc_cand_res[i].debuffed_hand) and (not sc_cand_res[i].resets_rtb):
                n_nr += 1
                if k > best_nr_d or (k == best_nr_d and sc_cand_val[i] > best_nr_v):
                    best_nr_d = k; best_nr_v = sc_cand_val[i]
        if n_nr > 0 and not (need_now > 0.0 and best_nr_v * <double>st.hands_left < need_now * 0.85):
            if (rtb_mult >= 14.0 and st.hands_left >= 2) or (best_nr_d >= best_all_d and best_nr_v >= best_all_v * 0.72):
                for i in range(n_scored):
                    if sc_cand_res[i].resets_rtb and not ((not sc_cand_res[i].debuffed_hand) and need_now > 0.0 and best_nr_v < need_now and sc_cand_val[i] >= need_now):
                        active_cand[i] = 0

    if has_obelisk:
        n_nr = 0
        best_nr_d = -1; best_nr_v = -1e18
        best_all_d = -1; best_all_v = -1e18
        for i in range(n_scored):
            if not active_cand[i]:
                continue
            k = 0 if sc_cand_res[i].debuffed_hand else 1
            if k > best_all_d or (k == best_all_d and sc_cand_val[i] > best_all_v):
                best_all_d = k; best_all_v = sc_cand_val[i]
            if (not sc_cand_res[i].debuffed_hand) and (not sc_cand_res[i].resets_obelisk):
                n_nr += 1
                if k > best_nr_d or (k == best_nr_d and sc_cand_val[i] > best_nr_v):
                    best_nr_d = k; best_nr_v = sc_cand_val[i]
        if n_nr > 0 and not (need_now > 0.0 and best_nr_v * <double>st.hands_left < need_now * 0.85):
            if (ob_x >= 1.4 and st.hands_left >= 2) or (best_nr_d >= best_all_d and best_nr_v >= best_all_v * 0.72):
                for i in range(n_scored):
                    if sc_cand_res[i].resets_obelisk and not ((not sc_cand_res[i].debuffed_hand) and need_now > 0.0 and best_nr_v < need_now and sc_cand_val[i] >= need_now):
                        active_cand[i] = 0

    cdef int best_i = 0, rep_i = -1
    hid_tie = (n_vis == 0 and allow_hid_probe)
    for i in range(n_scored):
        if not active_cand[i]:
            continue
        k = 0 if sc_cand_res[i].debuffed_hand else 1
        if (
            (not has_best)
            or (k > best_deb)
            or (k == best_deb and sc_cand_val[i] > best_val)
            or (hid_tie and k == best_deb and sc_cand_val[i] == best_val and sc_cand_lens[i] > sc_cand_lens[best_i])
        ):
            has_best = 1
            best_deb = k
            best_val = sc_cand_val[i]
            best_i = i
        if repeatable_mask != 0U and ((repeatable_mask >> sc_cand_res[i].hand_id) & 1U):
            if (
                (not has_rep)
                or (k > rep_deb)
                or (k == rep_deb and sc_cand_val[i] > rep_val)
                or (hid_tie and k == rep_deb and sc_cand_val[i] == rep_val and sc_cand_lens[i] > sc_cand_lens[rep_i])
            ):
                has_rep = 1
                rep_deb = k
                rep_val = sc_cand_val[i]
                rep_i = i

    if rep_i < 0:
        rep_i = best_i

    best_n_out[0] = sc_cand_lens[best_i]
    for j in range(sc_cand_lens[best_i]):
        best_idxs_out[j] = sc_cand_idxs[best_i][j]
    best_res_out[0] = sc_cand_res[best_i]

    rep_n_out[0] = sc_cand_lens[rep_i]
    for j in range(sc_cand_lens[rep_i]):
        rep_idxs_out[j] = sc_cand_idxs[rep_i][j]
    rep_res_out[0] = sc_cand_res[rep_i]


cdef void _synth_standard_deck_c(int deck_id, CardC* out_deck, int* out_len) noexcept nogil:
    cdef int suits[4]
    if deck_id == DECK_CHECKERED:
        suits[0] = SUIT_SPADES; suits[1] = SUIT_SPADES; suits[2] = SUIT_HEARTS; suits[3] = SUIT_HEARTS
    else:
        suits[0] = SUIT_SPADES; suits[1] = SUIT_HEARTS; suits[2] = SUIT_CLUBS; suits[3] = SUIT_DIAMONDS

    cdef int s_i, r_id, idx = 0
    for s_i in range(4):
        for r_id in range(2, 15):
            if deck_id == DECK_ABANDONED and (r_id == 11 or r_id == 12 or r_id == 13):
                continue
            out_deck[idx].rank_id = r_id
            out_deck[idx].suit_id = suits[s_i]
            out_deck[idx].base_chips = 11 if r_id == 14 else (10 if r_id >= 10 else r_id)
            out_deck[idx].bonus_chips = 0
            out_deck[idx].enh = ENH_NONE
            out_deck[idx].edition = ED_NONE
            out_deck[idx].seal = SEAL_NONE
            out_deck[idx].debuff = 0
            out_deck[idx].hidden = 0
            out_deck[idx].forced_selection = 0
            out_deck[idx].played_this_ante = 0
            out_deck[idx].orig_idx = idx
            idx += 1
    out_len[0] = idx


# ==============================================================================
# Public API 3: fast_simulate_blind_trajectories
# ==============================================================================
def fast_simulate_blind_trajectories(
    object state,
    object jokers,
    str primary_hand,
    double target_chips,
    int n_samples,
    object boss_blind=None,
    object money_override=None,
    object hands_override=None,
    object discards_override=None,
    int hand_size_bonus=0,
):
    """Cython CRN full-blind trajectory simulator covering all 28 Boss Blinds and sequential Joker scaling."""
    if n_samples <= 0:
        n_samples = 1

    cdef list jokers_l = <list>jokers if PyList_CheckExact_Raw(<PyObject*>jokers) else (jokers if isinstance(jokers, list) else list(jokers))
    cdef int i, j, k, sample_idx, h_idx, d_step, n_deck = 0, n_init_hand = 0, n_draw = 0, extra_draw = 0
    cdef CardC deck[MAX_DECK_CARDS]
    cdef CardC init_hand[32]
    cdef CardC draw_pool[MAX_DECK_CARDS]
    cdef bint diff_boss = bool(boss_blind is not None and state.blind.key and boss_blind.key and boss_blind.key != state.blind.key)
    cdef list py_live_hand = list(state.hand) if (state.state_name == "SELECTING_HAND" and state.hand and (not diff_boss) and not getattr(state, "_fast_sim_ignore_live_hand", False)) else []
    cdef bint use_live_hand = len(py_live_hand) > 0
    cdef bint state_deb_boss = (
        (state.effective_blind_active() or state.blind.disabled)
        and state.blind.key in ("bl_head", "bl_goad", "bl_window", "bl_club", "bl_plant", "bl_pillar", "bl_final_leaf")
    )
    cdef list py_deck = [c for c in state.full_deck if not c.hidden]
    cdef list py_fb, py_rem
    cdef StateC base_st
    cdef JokerC base_jokers[MAX_STACK_JOKERS]
    cdef int n_jokers = <int>len(jokers_l) if len(jokers_l) <= MAX_STACK_JOKERS else MAX_STACK_JOKERS

    _pack_state_common(state, &base_st, 1, 1, 1, 1, 1, 1, 1)
    if use_live_hand:
        if len(py_deck) > 0:
            n_deck = <int>len(py_deck) if len(py_deck) <= MAX_DECK_CARDS else MAX_DECK_CARDS
            for i in range(n_deck):
                _pack_card(py_deck[i], &deck[i], i, 1, 1)
        else:
            py_fb = [c for c in py_live_hand if not c.hidden] + [c for c in (state.remaining_deck or ()) if not c.hidden]
            if len(py_fb) > 0:
                n_deck = <int>len(py_fb) if len(py_fb) <= MAX_DECK_CARDS else MAX_DECK_CARDS
                base_st.full_deck_count = n_deck
                base_st.stone_tally = 0
                base_st.steel_tally = 0
                base_st.enhanced_tally = 0
                for i in range(n_deck):
                    _pack_card(py_fb[i], &deck[i], i, 1, 1)
                    if deck[i].enh == ENH_STONE: base_st.stone_tally += 1
                    elif deck[i].enh == ENH_STEEL: base_st.steel_tally += 1
                    if deck[i].enh != ENH_NONE: base_st.enhanced_tally += 1
            else:
                _synth_standard_deck_c(base_st.deck_id, deck, &n_deck)
                base_st.full_deck_count = n_deck
                base_st.stone_tally = 0
                base_st.steel_tally = 0
                base_st.enhanced_tally = 0
                for i in range(n_deck):
                    if deck[i].enh == ENH_STONE: base_st.stone_tally += 1
                    elif deck[i].enh == ENH_STEEL: base_st.steel_tally += 1
                    if deck[i].enh != ENH_NONE: base_st.enhanced_tally += 1
        n_init_hand = <int>len(py_live_hand) if len(py_live_hand) <= 32 else 32
        for i in range(n_init_hand):
            _pack_card(py_live_hand[i], &init_hand[i], i, 1, 1)
        py_rem = [c for c in (state.remaining_deck or ()) if not c.hidden]
        n_draw = <int>len(py_rem) if len(py_rem) <= MAX_DECK_CARDS else MAX_DECK_CARDS
        for i in range(n_draw):
            _pack_card(py_rem[i], &draw_pool[i], i, 1, 1)
    else:
        if len(py_deck) < 8:
            _synth_standard_deck_c(base_st.deck_id, deck, &n_deck)
            base_st.full_deck_count = n_deck
            for i in range(n_deck):
                if deck[i].enh == ENH_STONE: base_st.stone_tally += 1
                elif deck[i].enh == ENH_STEEL: base_st.steel_tally += 1
                if deck[i].enh != ENH_NONE: base_st.enhanced_tally += 1
        else:
            n_deck = <int>len(py_deck) if len(py_deck) <= MAX_DECK_CARDS else MAX_DECK_CARDS
            for i in range(n_deck):
                _pack_card(py_deck[i], &deck[i], i, 1, 1)
        n_draw = n_deck

    for i in range(n_jokers):
        _pack_joker(jokers_l[i], &base_jokers[i], i, base_st.todo_hand_id, 1)

    # Check passive flags from candidate jokers
    cdef bint has_chicot = 0, has_smeared = 0, has_pareidolia = 0, has_ff = 0, has_sc = 0, has_sp = 0
    cdef bint has_burglar = 0, has_bb = 0, has_burnt = 0, has_green = 0, has_ramen = 0
    cdef bint has_half = 0, has_sq = 0, has_stuntman = 0, has_baron = 0, has_order = 0, has_photo = 0
    cdef bint has_tribe = 0, has_ancient = 0, has_onyx = 0, has_bloodstone = 0, has_arrowhead = 0
    cdef bint has_rtb = 0, has_htr = 0, has_yorick = 0, has_castle = 0, has_mail = 0
    cdef bint has_trading = 0, has_card_sharp = 0, has_acrobat = 0, has_dusk = 0
    cdef bint has_banner = 0, has_stm = 0, has_trousers = 0, has_rf = 0, has_sock = 0, has_trib = 0, has_dna = 0
    cdef bint has_chad = 0, has_loyalty = 0, has_idol = 0, has_mime = 0, has_matador = 0, any_base_j_hidden = 0
    cdef bint has_mystic = 0, has_family = 0, has_trio = 0, has_zany = 0, has_wily = 0
    cdef bint has_selzer = 0, has_obelisk = 0, has_vampire = 0, has_hologram = 0, has_duo = 0
    cdef int cand_oops_cnt = 0, n_live_burglar = 0, n_live_copiers = 0, n_any_copiers = 0, burglar_copies = 0
    cdef double sq_chips = 0.0

    for i in range(n_jokers):
        if base_jokers[i].hidden:
            any_base_j_hidden = 1
            continue
        k = base_jokers[i].key_id
        if (k == JK_BLUEPRINT or k == JK_BRAINSTORM) and not (base_jokers[i].debuff and base_jokers[i].perishable and base_jokers[i].perish_tally <= 0):
            n_any_copiers += 1
        if base_jokers[i].debuff:
            continue
        if k == JK_CHICOT: has_chicot = 1
        elif k == JK_SMEARED: has_smeared = 1
        elif k == JK_PAREIDOLIA: has_pareidolia = 1
        elif k == JK_FOUR_FINGERS: has_ff = 1
        elif k == JK_SHORTCUT: has_sc = 1
        elif k == JK_SPLASH: has_sp = 1
        elif k == JK_BURGLAR: has_burglar = 1; n_live_burglar += 1
        elif k == JK_BLACKBOARD: has_bb = 1
        elif k == JK_BURNT: has_burnt = 1
        elif k == JK_GREEN_JOKER: has_green = 1
        elif k == JK_RAMEN: has_ramen = 1
        elif k == JK_HALF: has_half = 1
        elif k == JK_SQUARE: has_sq = 1; sq_chips += base_jokers[i].ex_chips
        elif k == JK_STUNTMAN: has_stuntman = 1
        elif k == JK_BARON: has_baron = 1
        elif k == JK_ORDER: has_order = 1
        elif k == JK_PHOTOGRAPH: has_photo = 1
        elif k == JK_TRIBE: has_tribe = 1
        elif k == JK_ANCIENT: has_ancient = 1
        elif k == JK_ONYX_AGATE: has_onyx = 1
        elif k == JK_BLOODSTONE: has_bloodstone = 1
        elif k == JK_ARROWHEAD: has_arrowhead = 1
        elif k == JK_RIDE_THE_BUS: has_rtb = 1
        elif k == JK_HIT_THE_ROAD: has_htr = 1
        elif k == JK_YORICK: has_yorick = 1
        elif k == JK_CASTLE: has_castle = 1
        elif k == JK_MAIL: has_mail = 1
        elif k == JK_TRADING: has_trading = 1
        elif k == JK_CARD_SHARP: has_card_sharp = 1
        elif k == JK_ACROBAT: has_acrobat = 1
        elif k == JK_DUSK: has_dusk = 1
        elif k == JK_BANNER: has_banner = 1
        elif k == JK_SHOOT_THE_MOON: has_stm = 1
        elif k == JK_TROUSERS: has_trousers = 1
        elif k == JK_RAISED_FIST: has_rf = 1
        elif k == JK_SOCK_AND_BUSKIN: has_sock = 1
        elif k == JK_TRIBOULET: has_trib = 1
        elif k == JK_DNA: has_dna = 1
        elif k == JK_HANGING_CHAD: has_chad = 1
        elif k == JK_LOYALTY_CARD: has_loyalty = 1
        elif k == JK_IDOL: has_idol = 1
        elif k == JK_MIME: has_mime = 1
        elif k == JK_MATADOR: has_matador = 1
        elif k == JK_MYSTIC_SUMMIT: has_mystic = 1
        elif k == JK_FAMILY: has_family = 1
        elif k == JK_TRIO: has_trio = 1
        elif k == JK_ZANY: has_zany = 1
        elif k == JK_WILY: has_wily = 1
        elif k == JK_SELZER: has_selzer = 1
        elif k == JK_OBELISK: has_obelisk = 1
        elif k == JK_VAMPIRE: has_vampire = 1
        elif k == JK_HOLOGRAM: has_hologram = 1
        elif k == JK_DUO: has_duo = 1
        elif k == JK_OOPS: cand_oops_cnt += 1
        elif k == JK_BLUEPRINT or k == JK_BRAINSTORM:
            n_live_copiers += 1

    if has_burglar:
        burglar_copies = (n_live_burglar + n_live_copiers) if (hands_override is None) else n_live_burglar

    # Effective Boss Blind
    cdef int boss_k = BL_NONE
    cdef int init_only_hand_id = -1
    if boss_blind is not None and (not boss_blind.disabled) and (not has_chicot):
        boss_k = <int>(_BLIND_KEY_TO_ID.get(boss_blind.key) or _BLIND_KEY_TO_ID.get(boss_blind.name) or BL_NONE)
        if boss_blind.only_hand:
            init_only_hand_id = <int>_HAND_NAME_TO_ID.get(boss_blind.only_hand, -1)

    cdef bint is_boss_active = (boss_k != BL_NONE and boss_k != BL_SMALL and boss_k != BL_BIG)
    base_st.effective_blind_active = 1 if is_boss_active else 0
    base_st.blind_key_id = boss_k
    base_st.blind_boss = 1 if is_boss_active else 0
    base_st.blind_disabled = 0 if is_boss_active else 1
    base_st.blind_only_hand_id = -1
    base_st.deb_hand_id = -1
    base_st.deb_h_size_ge = 5 if boss_k == BL_PSYCHIC else 0
    base_st.deb_h_size_le = 0
    if is_boss_active and boss_blind is not None and isinstance(boss_blind.debuff, dict):
        dh_s = boss_blind.debuff.get("hand")
        if dh_s: base_st.deb_hand_id = <int>_HAND_NAME_TO_ID.get(dh_s, -1)
        hge_v = boss_blind.debuff.get("h_size_ge")
        if hge_v: base_st.deb_h_size_ge = <int>int(hge_v)
        hle_v = boss_blind.debuff.get("h_size_le")
        if hle_v: base_st.deb_h_size_le = <int>int(hle_v)

    if base_st.ox_hand_id < 0 and boss_k == BL_OX:
        mp_k = max(state.hands.items(), key=lambda kv: kv[1].played)[0] if state.hands else "High Card"
        base_st.ox_hand_id = <int>_HAND_NAME_TO_ID.get(mp_k, HAND_HIGH_CARD)

    # Apply deck card debuffs for active boss
    cdef int deb_suit_id = SUIT_NONE
    if boss_k == BL_HEAD: deb_suit_id = SUIT_HEARTS
    elif boss_k == BL_GOAD: deb_suit_id = SUIT_SPADES
    elif boss_k == BL_WINDOW: deb_suit_id = SUIT_DIAMONDS
    elif boss_k == BL_CLUB: deb_suit_id = SUIT_CLUBS

    cdef bint any_played_ante = 0, pillar_big_extra = 0
    cdef int unplayed_idx = 0
    if boss_k == BL_PILLAR:
        for i in range(n_deck):
            if deck[i].played_this_ante:
                any_played_ante = 1
                break
        if state.state_name == "SELECTING_HAND" and state.blind.key:
            pillar_big_extra = 1 if state.blind.key == "bl_big" else 0
        else:
            bc_p = state.blind_choices if isinstance(state.blind_choices, dict) else {}
            boss_bc_p = bc_p.get("Boss") if isinstance(bc_p.get("Boss"), dict) else {}
            if boss_bc_p and str(boss_bc_p.get("state") or "") in ("Defeated", "Skipped"):
                pillar_big_extra = 0
            else:
                ns_p = ""
                for ts_p in (("Select", "Current", ""), ("Upcoming",)):
                    for sl_p in ("Small", "Big", "Boss"):
                        ent_p = bc_p.get(sl_p)
                        if isinstance(ent_p, dict) and ent_p and str(ent_p.get("state") or "") in ts_p:
                            ns_p = sl_p
                            break
                    if ns_p:
                        break
                pillar_big_extra = 1 if (ns_p == "Big" if ns_p else state.blind_on_deck == "Big") else 0

    if use_live_hand:
        for i in range(n_deck):
            if boss_k != BL_NONE:
                if deck[i].hidden:
                    if boss_k == BL_FINAL_LEAF: deck[i].debuff = 1
                elif boss_k == BL_PILLAR:
                    deck[i].debuff = 1 if (deck[i].played_this_ante or deck[i].debuff) else 0
                else:
                    deck[i].debuff = 1 if (
                        boss_k == BL_FINAL_LEAF
                        or (deb_suit_id != SUIT_NONE and _card_is_suit(&deck[i], deb_suit_id, has_smeared, 1))
                        or (boss_k == BL_PLANT and _card_is_face(&deck[i], has_pareidolia, 1))
                    ) else 0
            elif state_deb_boss:
                deck[i].debuff = 0
        for i in range(n_init_hand):
            if boss_k != BL_NONE:
                if init_hand[i].hidden:
                    if boss_k == BL_FINAL_LEAF: init_hand[i].debuff = 1
                elif boss_k == BL_PILLAR:
                    init_hand[i].debuff = 1 if (init_hand[i].played_this_ante or init_hand[i].debuff) else 0
                else:
                    init_hand[i].debuff = 1 if (
                        boss_k == BL_FINAL_LEAF
                        or (deb_suit_id != SUIT_NONE and _card_is_suit(&init_hand[i], deb_suit_id, has_smeared, 1))
                        or (boss_k == BL_PLANT and _card_is_face(&init_hand[i], has_pareidolia, 1))
                    ) else 0
            elif state_deb_boss:
                init_hand[i].debuff = 0
        for i in range(n_draw):
            if boss_k != BL_NONE:
                if draw_pool[i].hidden:
                    if boss_k == BL_FINAL_LEAF: draw_pool[i].debuff = 1
                elif boss_k == BL_PILLAR:
                    draw_pool[i].debuff = 1 if (draw_pool[i].played_this_ante or draw_pool[i].debuff) else 0
                else:
                    draw_pool[i].debuff = 1 if (
                        boss_k == BL_FINAL_LEAF
                        or (deb_suit_id != SUIT_NONE and _card_is_suit(&draw_pool[i], deb_suit_id, has_smeared, 1))
                        or (boss_k == BL_PLANT and _card_is_face(&draw_pool[i], has_pareidolia, 1))
                    ) else 0
            elif state_deb_boss:
                draw_pool[i].debuff = 0
    else:
        for i in range(n_deck):
            deck[i].debuff = 0
            if boss_k == BL_FINAL_LEAF:
                deck[i].debuff = 1
            elif deb_suit_id != SUIT_NONE and _card_is_suit(&deck[i], deb_suit_id, has_smeared, 1):
                deck[i].debuff = 1
            elif boss_k == BL_PLANT and _card_is_face(&deck[i], has_pareidolia, 1):
                deck[i].debuff = 1
            elif boss_k == BL_PILLAR:
                if any_played_ante:
                    if deck[i].played_this_ante:
                        deck[i].debuff = 1
                    elif pillar_big_extra:
                        if (unplayed_idx % 5) == 0:
                            deck[i].debuff = 1
                        unplayed_idx += 1
                elif (i % 5) < (1 if pillar_big_extra else 2):
                    deck[i].debuff = 1

    cdef int n_deck_kings = 0
    cdef bint deck_has_special = 0
    for i in range(n_deck):
        if (not deck[i].debuff) and deck[i].enh != ENH_STONE and deck[i].rank_id == 13:
            n_deck_kings += 1
        if (not deck[i].debuff) and (
            deck[i].enh == ENH_STEEL
            or deck[i].enh == ENH_GLASS
            or deck[i].seal == SEAL_RED
            or deck[i].edition == ED_FOIL
            or deck[i].edition == ED_HOLO
            or deck[i].edition == ED_POLY
        ):
            deck_has_special = 1

    # Hand size calculation
    cdef int orig_hs_mod = 0, cand_hs_mod = 0
    for sj in state.jokers:
        if sj.debuff or sj.hidden: continue
        sk = sj.key
        if sk == "j_stuntman": orig_hs_mod -= 2
        elif sk == "j_juggler": orig_hs_mod += 1
        elif sk == "j_troubadour": orig_hs_mod += 2
        elif sk == "j_merry_andy": orig_hs_mod -= 1
        elif sk == "j_turtle_bean":
            ex_tb = sj.ability.get("extra") if isinstance(sj.ability.get("extra"), dict) else {}
            tb_hs = ex_tb.get("h_size")
            if tb_hs is None:
                tb_hs = sj.ability.get("h_size")
            orig_hs_mod += _obj_to_int(tb_hs, 5)
    for i in range(n_jokers):
        if base_jokers[i].debuff or base_jokers[i].hidden: continue
        k = base_jokers[i].key_id
        if k == JK_STUNTMAN: cand_hs_mod -= 2
        elif k == JK_JUGGLER: cand_hs_mod += 1
        elif k == JK_TROUBADOUR: cand_hs_mod += 2
        elif k == JK_MERRY_ANDY: cand_hs_mod -= 1
        elif k == JK_TURTLE_BEAN: cand_hs_mod += base_jokers[i].ex_h_size

    cdef int hs_cap = 12 + (hand_size_bonus if hand_size_bonus > 0 else 0)
    if hs_cap > 24: hs_cap = 24
    cdef int h_size = <int>state.hand_size - orig_hs_mod + cand_hs_mod + hand_size_bonus
    if h_size < 1: h_size = 1
    if h_size > hs_cap: h_size = hs_cap
    cdef bint manacle_already = (
        state.state_name == "SELECTING_HAND"
        and state.effective_blind_active()
        and (state.blind.key == "bl_manacle" or state.blind.name == "The Manacle")
    )
    if boss_k == BL_MANACLE and (not manacle_already) and h_size > 1:
        h_size -= 1
    elif manacle_already and boss_k != BL_MANACLE and h_size < hs_cap:
        h_size += 1

    # Hands & Discards calculation
    cdef bint non_active_round = (
        state.state_name in ("SHOP", "BLIND_SELECT", "ROUND_EVAL")
        or ("PACK" in state.state_name)
        or ("BOOSTER" in state.state_name)
    )
    cdef int orig_drunk = 0, orig_andy = 0, orig_troub = 0
    cdef int sim_drunk = 0, sim_andy = 0, sim_troub = 0
    for sj in state.jokers:
        if sj.debuff or sj.hidden: continue
        if sj.key == "j_drunkard": orig_drunk += 1
        elif sj.key == "j_merry_andy": orig_andy += 1
        elif sj.key == "j_troubadour": orig_troub += 1
    for i in range(n_jokers):
        if base_jokers[i].debuff or base_jokers[i].hidden: continue
        k = base_jokers[i].key_id
        if k == JK_DRUNKARD: sim_drunk += 1
        elif k == JK_MERRY_ANDY: sim_andy += 1
        elif k == JK_TROUBADOUR: sim_troub += 1

    cdef int discards_sim
    if non_active_round and (state.base_discards > 0 or state.base_hands > 0 or (state.raw is not None and "base_discards" in state.raw)):
        discards_sim = 0 if has_burglar else (state.base_discards + (sim_drunk - orig_drunk) + 3 * (sim_andy - orig_andy))
    else:
        discards_sim = 0 if has_burglar else (2 if state.stake >= 5 else 3)
        if not has_burglar:
            if base_st.deck_id == DECK_RED: discards_sim += 1
            if "v_wasteful" in state.vouchers: discards_sim += 1
            if "v_recyclomancy" in state.vouchers: discards_sim += 1
            if "v_petroglyph" in state.vouchers: discards_sim -= 1
            discards_sim += sim_drunk + 3 * sim_andy
    if discards_sim < 0: discards_sim = 0
    if boss_k == BL_WATER: discards_sim = 0
    if discards_override is not None:
        discards_sim = <int>int(discards_override)
        if discards_sim < 0: discards_sim = 0
    elif use_live_hand:
        discards_sim = <int>(state.discards_left or 0)
        if discards_sim < 0: discards_sim = 0

    cdef int hands_avail
    if non_active_round and state.base_hands > 0:
        hands_avail = state.base_hands - (sim_troub - orig_troub)
    else:
        hands_avail = 4
        if base_st.deck_id == DECK_BLUE: hands_avail += 1
        elif base_st.deck_id == DECK_BLACK: hands_avail -= 1
        if "v_grabber" in state.vouchers: hands_avail += 1
        if "v_nacho_tong" in state.vouchers: hands_avail += 1
        if "v_hieroglyph" in state.vouchers: hands_avail -= 1
        hands_avail -= sim_troub
    if hands_avail < 1: hands_avail = 1
    if boss_k == BL_NEEDLE:
        hands_avail = 1
    if has_burglar:
        hands_avail += 3 * burglar_copies
    if hands_override is not None:
        hands_avail = <int>int(hands_override)
        if hands_avail < 1: hands_avail = 1
    elif use_live_hand:
        hands_avail = <int>(state.hands_left or 1)
        if hands_avail < 1: hands_avail = 1

    # Effective probabilities_normal adjusted for candidate j_oops
    cdef int orig_oops_cnt = 0
    for sj in state.jokers:
        if not sj.debuff and not sj.hidden and sj.key == "j_oops":
            orig_oops_cnt += 1
    cdef double base_prob_norm = (<double>state.probabilities_normal / ldexp(1.0, orig_oops_cnt)) if (state.raw or state.profile_name == "HEADLESS") else <double>state.probabilities_normal
    base_st.probabilities_normal = base_prob_norm * ldexp(1.0, cand_oops_cnt)
    base_st.has_raw_or_headless = 1
    base_st.state_jokers_any_hidden = 0
    base_st.state_live_oops_cnt = cand_oops_cnt

    cdef int start_money = <int>state.money if money_override is None else <int>int(money_override)
    cdef int primary_hand_id = <int>_HAND_NAME_TO_ID.get(primary_hand, HAND_PAIR)
    cdef int mail_rank_id = 0
    cdef int castle_suit_id = SUIT_NONE
    if isinstance(state.targets, dict):
        if state.targets.get("mail_rank"):
            mail_rank_id = <int>RANK_TO_ID.get(state.targets.get("mail_rank"), 0)
        if state.targets.get("castle_suit"):
            castle_suit_id = <int>_SUIT_TO_ID.get(state.targets.get("castle_suit"), SUIT_NONE)

    cdef unsigned int repeatable_mask = (1U << HAND_HIGH_CARD) | (1U << HAND_PAIR)
    if base_st.deck_id == DECK_CHECKERED or has_smeared or primary_hand_id == HAND_FLUSH:
        repeatable_mask |= (1U << HAND_FLUSH)
    if primary_hand_id == HAND_TWO_PAIR:
        repeatable_mask |= (1U << HAND_TWO_PAIR)
    if primary_hand_id == HAND_STRAIGHT or has_sc or has_ff:
        repeatable_mask |= (1U << HAND_STRAIGHT)

    cdef bint base_flush_build = (
        primary_hand_id in (HAND_FLUSH, HAND_STRAIGHT_FLUSH, HAND_FLUSH_HOUSE, HAND_FLUSH_FIVE)
        or base_st.deck_id == DECK_CHECKERED
        or has_smeared
    )
    cdef bint flush_build = base_flush_build
    cdef bint straight_build = (primary_hand_id == HAND_STRAIGHT)

    # Order-preserving CRN card hashes keyed by (rank_id, suit_id, dup_idx) — matches fast_sim.py:_crn_card_hashes bit-for-bit
    cdef unsigned long long deck_salt = 0xD1B54A32D192ED03ULL ^ (0x9E3779B97F4A7C15ULL if base_st.deck_id == DECK_CHECKERED else 0ULL)
    cdef unsigned long long card_hashes[MAX_DECK_CARDS]
    cdef int dup_tbl[16][5]
    memset(dup_tbl, 0, sizeof(dup_tbl))
    cdef int rk_d, st_d, dup_i
    cdef unsigned long long hc_u
    for i in range(n_draw):
        if use_live_hand:
            rk_d = draw_pool[i].rank_id if (0 <= draw_pool[i].rank_id < 16) else 0
            st_d = draw_pool[i].suit_id if (0 <= draw_pool[i].suit_id < 5) else 0
        else:
            rk_d = deck[i].rank_id if (0 <= deck[i].rank_id < 16) else 0
            st_d = deck[i].suit_id if (0 <= deck[i].suit_id < 5) else 0
        dup_i = dup_tbl[rk_d][st_d]
        dup_tbl[rk_d][st_d] = dup_i + 1
        hc_u = (<unsigned long long>rk_d | (<unsigned long long>st_d << 6) | (<unsigned long long>dup_i << 16)) ^ deck_salt
        hc_u = (hc_u ^ (hc_u >> 30)) * 0xBF58476D1CE4E5B9ULL
        card_hashes[i] = hc_u

    cdef bint mid_round_eval = use_live_hand or (state.state_name == "SELECTING_HAND" and hands_override is not None)
    cdef bint has_dyn_copier = (
        (not any_base_j_hidden)
        and ((n_any_copiers > 0) if (boss_k == BL_FINAL_HEART and mid_round_eval) else (n_live_copiers > 0))
        and (
            boss_k == BL_FINAL_HEART
            or has_card_sharp or has_acrobat or has_dusk
            or has_trib or has_photo or has_baron
            or has_sock or has_chad or has_loyalty
            or has_bloodstone or has_onyx or has_arrowhead
            or has_ancient or has_idol or has_mime
            or has_selzer or has_obelisk or has_vampire
            or has_hologram or has_bb or has_duo
            or has_trio or has_family or has_order or has_tribe
        )
    )
    cdef bint has_pair_syn = (
        has_banner or has_photo or has_trib or has_sock or has_htr or has_trousers
        or has_mail or has_castle or has_rf or has_stm or has_yorick
        or (has_baron and n_deck_kings >= 7)
    )

    cdef bint ancient_rotating = (
        isinstance(state.targets, dict) and state.targets.get("ancient_suit") == "__ROTATING__"
    )
    cdef int anc_suit_rot[4]
    anc_suit_rot[0] = SUIT_SPADES
    anc_suit_rot[1] = SUIT_HEARTS
    anc_suit_rot[2] = SUIT_CLUBS
    anc_suit_rot[3] = SUIT_DIAMONDS

    cdef int seq_hands = hands_avail if hands_avail <= 24 else 24

    # Per-sample working variables
    cdef StateC sim_st
    cdef JokerC sim_jokers[MAX_STACK_JOKERS]
    cdef JokerC eval_jokers[MAX_STACK_JOKERS]
    cdef JokerC play_jokers[MAX_STACK_JOKERS]
    cdef bint any_purple_h, has_red_h
    cdef int s_sc, best_s_sc_d, n_unprot
    cdef unsigned long long keys_u[MAX_DECK_CARDS]
    cdef int order_d[MAX_DECK_CARDS]
    cdef CardC draw_pile[MAX_DECK_CARDS]
    cdef CardC hand_cards[32]
    cdef CardC masked_hand[32]
    cdef CardC played_c[5]
    cdef CardC held_c[32]
    cdef int n_hand_c, draw_idx, disc_left, disc_used, eff_hl
    cdef int forced_idx, prev_heart_victim, heart_victim
    cdef unsigned long long sample_salt, z_u, rng_state, score_rng
    cdef int best_idxs[5]
    cdef int rep_idxs[5]
    cdef int chosen_idxs[5]
    cdef int best_n, rep_n, chosen_n
    cdef ScoreOutC best_res, rep_res, chosen_res, pad_res, orig_res
    cdef double cur_chips, hand_sc, wheel_prob, pad_best_v, pad_cand_v
    cdef bint perm_debuff[MAX_STACK_JOKERS]
    cdef int live_pool[MAX_STACK_JOKERS]
    cdef int n_live, hook_drop, ref_n, draw_n
    cdef int drop_idxs[5]
    cdef int pad_idxs[5]
    cdef int n_drop, pad_n, pad_hd_n, pad_best_i
    cdef int best_s_id, max_suit_c, max_pair_c, n_pairs, req_fl, max_drop
    cdef int suit_cnts[5]
    cdef int rk_cnts[15]
    cdef bint drop_flag[32]
    cdef bint elig_flag[32]
    cdef int keep_val[32]
    cdef EvalOutC disc_ev
    cdef list trajectories = []
    cdef list hand_scores
    cdef double d_tmp
    cdef bint want_big, has_big, has_str, suit_ign_deb, want_fl_draw, is_el
    cdef bint eff_half, eff_sq, eff_hc, eff_str, eff_bb
    cdef int s_len, s_skip, n_elig, best_k_idx, best_k_val
    cdef int win_span, hi_r, lo_r, r_it, rk_m, cov, best_cov, best_hi, best_lo
    cdef bint in_win[15]
    cdef int best_rk_i[15]
    cdef int best_rk_v[15]
    cdef bint prot_flag[32]
    cdef bint banner_hold, other_trig, has_nondeb_rk
    cdef int prot_r1, prot_r2, r_sc, best_r1_sc, best_r2_sc
    cdef int face_prot_cnt, best_f_i, best_f_rk, min_elig_rk
    cdef int weak_pr_r, weak_pr_cnt, r_cand
    cdef int ac_grp_len[MAX_STACK_JOKERS]
    cdef int ac_grp_slots[MAX_STACK_JOKERS][MAX_STACK_JOKERS]
    cdef int acorn_perm[MAX_STACK_JOKERS]
    cdef int ac_vals[MAX_STACK_JOKERS]
    cdef int ac_n_grps = 0, ac_g, ac_m, ac_k, ac_r
    cdef bint h_burnt, h_mail, h_trading, h_ff, h_sm, h_sc, h_sp, h_bb, h_green, h_ramen, h_banner, h_htr, h_yorick, h_castle, h_pair_syn
    cdef bint h_mystic, h_family, h_trio, h_zany, h_wily, h_rtb, h_par, midas_before_vamp
    cdef bint fl_lk, st_lk, hc_lk, pr_lk, tp_lk, tk_lk, fh_lk, fk_lk, has_ready_pr, mouth_lock, want_two_pr, any_hid_h
    cdef bint bell_brk_fl, bell_brk_st, bell_brk_bb, is_food_dead, hook_pre_applied, want_p_ec, want_f_ec
    cdef bint pre_scored_valid, behind_pace, mystic_burn, oak_dig, pace_fl, pace_st, can_dig_upgrade, hid_disc_boss
    cdef bint base_fb_h, eff_str_base, eye_fl_sw, eye_st_sw, allow_hid_pad, vamp_done
    cdef int n_hid_h, best_str_cov, best_str_hi, best_str_lo, vamp_cnt, dna_copies, bp_t, burnt_copies
    cdef int wee_trigs, w_chad, w_sock, w_hack, w_dusk, w_selz, sc_pos, w_reps, w_eff_i
    cdef double cur_sc, need_now, fl_score_est, st_score_est, pr_score_est, pace_mult, best_up_est, tmp_up_est
    cdef int arm_lv, arm_t, arm_st
    cdef double arm_c0, arm_m0, arm_den, arm_sum, arm_ct, arm_mt, arm_eff
    cdef bint has_higher_hand_up
    cdef int m_hid, cur_hv, h_oops_cnt, n_red_c, max_d_h, n_held, prev_dis, prev_eff, ec_best_s, ec_best_s_cnt, ec_s_cnt, ec_prot, ec_out, ec_n_free, ec_n_up, ec_take, ec_cur_k, ec_tmp_i, p_i, kf_post
    cdef int ec_rc[15]
    cdef int ec_idxs[32]
    cdef int ec_keys[32]
    cdef int ec_suit_list[4]
    cdef CardC hook_disc[2]
    ec_suit_list[0] = SUIT_SPADES; ec_suit_list[1] = SUIT_HEARTS; ec_suit_list[2] = SUIT_CLUBS; ec_suit_list[3] = SUIT_DIAMONDS

    if boss_k == BL_FINAL_ACORN and n_jokers >= 2 and (not any_base_j_hidden):
        for i in range(n_jokers):
            ac_g = -1
            for j in range(ac_n_grps):
                k = ac_grp_slots[j][0]
                if (
                    base_jokers[i].edition == base_jokers[k].edition
                    and base_jokers[i].sell_cost == base_jokers[k].sell_cost
                    and base_jokers[i].eternal == base_jokers[k].eternal
                    and base_jokers[i].perishable == base_jokers[k].perishable
                    and base_jokers[i].rental == base_jokers[k].rental
                ):
                    ac_g = j
                    break
            if ac_g < 0:
                ac_g = ac_n_grps
                ac_grp_len[ac_g] = 0
                ac_n_grps += 1
            ac_grp_slots[ac_g][ac_grp_len[ac_g]] = i
            ac_grp_len[ac_g] += 1

    wheel_prob = base_st.probabilities_normal / 7.0 if boss_k == BL_WHEEL else 0.0
    if wheel_prob > 1.0: wheel_prob = 1.0

    for i in range(n_jokers):
        if boss_k == BL_FINAL_HEART and mid_round_eval:
            perm_debuff[i] = (
                base_jokers[i].debuff and (
                    (base_jokers[i].perishable and base_jokers[i].perish_tally <= 0)
                    or (base_jokers[i].key_id == JK_ICE_CREAM and base_jokers[i].ex_chips <= 0.0)
                    or (base_jokers[i].key_id == JK_SELZER and base_jokers[i].has_extra_num and base_jokers[i].extra_num <= 0.0)
                )
            )
        else:
            perm_debuff[i] = base_jokers[i].debuff

    for sample_idx in range(n_samples):
        sim_st = base_st
        sim_st.money = start_money
        for i in range(n_jokers):
            sim_jokers[i] = base_jokers[i]
        if ancient_rotating:
            sim_st.ancient_suit_id = anc_suit_rot[sample_idx % 4]
        if not mid_round_eval:
            sim_st.hands_played = 0
            for i in range(12):
                sim_st.hand_played_this_round[i] = 0
        sim_st.blind_only_hand_id = init_only_hand_id if init_only_hand_id >= 0 else -1

        # Deterministic CRN shuffle via insertion sort on splitmix64 keys
        sample_salt = <unsigned long long>(sample_idx + 1) * 0x9E3779B97F4A7C15ULL
        for i in range(n_draw):
            z_u = card_hashes[i] ^ sample_salt
            z_u = (z_u ^ (z_u >> 30)) * 0xBF58476D1CE4E5B9ULL
            z_u = (z_u ^ (z_u >> 27)) * 0x94D049BB133111EBULL
            keys_u[i] = z_u ^ (z_u >> 31)
            order_d[i] = i
        for i in range(1, n_draw):
            z_u = keys_u[i]
            k = order_d[i]
            j = i - 1
            while j >= 0 and keys_u[j] > z_u:
                keys_u[j + 1] = keys_u[j]
                order_d[j + 1] = order_d[j]
                j -= 1
            keys_u[j + 1] = z_u
            order_d[j + 1] = k
        if use_live_hand:
            for i in range(n_draw):
                draw_pile[i] = draw_pool[order_d[i]]
        else:
            for i in range(n_draw):
                draw_pile[i] = deck[order_d[i]]

        rng_state = 202604ULL + <unsigned long long>sample_idx * 1000003ULL
        score_rng = (202604ULL + <unsigned long long>sample_idx * 1000003ULL) ^ 0x517CC1B727220A95ULL
        # Deal initial hand (or initialize from live state.hand mid-round)
        if use_live_hand:
            n_hand_c = n_init_hand
            for i in range(n_hand_c):
                hand_cards[i] = init_hand[i]
            draw_idx = 0
            if n_hand_c < h_size and draw_idx < n_draw:
                extra_draw = h_size - n_hand_c
                if extra_draw > n_draw - draw_idx:
                    extra_draw = n_draw - draw_idx
                if n_hand_c + extra_draw > 32:
                    extra_draw = 32 - n_hand_c
                for i in range(extra_draw):
                    hand_cards[n_hand_c] = draw_pile[draw_idx]
                    if boss_k == BL_MARK and _card_is_face(&hand_cards[n_hand_c], has_pareidolia, 1):
                        hand_cards[n_hand_c].hidden = 1
                    elif boss_k == BL_WHEEL and _rng_double(&rng_state) < wheel_prob:
                        hand_cards[n_hand_c].hidden = 1
                    n_hand_c += 1
                    draw_idx += 1
            forced_idx = -1
            if boss_k == BL_FINAL_BELL and n_hand_c > 0:
                for i in range(n_hand_c):
                    if hand_cards[i].forced_selection:
                        forced_idx = i
                        break
                if forced_idx < 0:
                    forced_idx = _rng_randrange(&rng_state, n_hand_c)
        else:
            n_hand_c = h_size if h_size <= n_draw else n_draw
            for i in range(n_hand_c):
                hand_cards[i] = draw_pile[i]
                if boss_k == BL_HOUSE:
                    hand_cards[i].hidden = 1
                elif boss_k == BL_MARK and _card_is_face(&hand_cards[i], has_pareidolia, 1):
                    hand_cards[i].hidden = 1
                elif boss_k == BL_WHEEL and _rng_double(&rng_state) < wheel_prob:
                    hand_cards[i].hidden = 1
            draw_idx = n_hand_c
            forced_idx = _rng_randrange(&rng_state, n_hand_c) if (boss_k == BL_FINAL_BELL and n_hand_c > 0) else -1
        disc_left = discards_sim
        disc_used = <int>state.discards_used if mid_round_eval else 0
        cur_chips = <double>(state.chips or 0.0) if mid_round_eval else 0.0
        prev_heart_victim = -1

        # Amber Acorn: shuffle ONLY within public-metadata equivalence classes for Hand 1 (restore optimal order on Hands 2+)
        for i in range(n_jokers):
            acorn_perm[i] = i
        if ac_n_grps > 0:
            for ac_g in range(ac_n_grps):
                ac_m = ac_grp_len[ac_g]
                if ac_m > 1:
                    for ac_k in range(ac_m):
                        ac_vals[ac_k] = ac_grp_slots[ac_g][ac_k]
                    for ac_k in range(ac_m - 1, 0, -1):
                        ac_r = _rng_randrange(&rng_state, ac_k + 1)
                        if ac_k != ac_r:
                            ac_vals[ac_k], ac_vals[ac_r] = ac_vals[ac_r], ac_vals[ac_k]
                    for ac_k in range(ac_m):
                        acorn_perm[ac_grp_slots[ac_g][ac_k]] = ac_vals[ac_k]

        hand_scores = []

        for h_idx in range(seq_hands):
            eff_hl = hands_avail - h_idx
            if eff_hl < 1: eff_hl = 1
            sim_st.hands_left = eff_hl
            sim_st.discards_left = disc_left
            sim_st.remaining_deck_count = n_draw - draw_idx

            # Crimson Heart random joker debuff + per-hand passive flag refresh
            heart_victim = -1
            for i in range(n_jokers):
                eval_jokers[i] = sim_jokers[i]
            if boss_k == BL_FINAL_HEART and n_jokers > 0:
                cur_hv = -1
                if mid_round_eval and h_idx == 0:
                    for i in range(n_jokers):
                        if eval_jokers[i].debuff and (not perm_debuff[i]) and (not eval_jokers[i].hidden):
                            cur_hv = i
                            break
                if cur_hv >= 0:
                    heart_victim = cur_hv
                    prev_heart_victim = cur_hv
                else:
                    if h_idx >= 1:
                        for i in range(n_jokers):
                            is_food_dead = sim_jokers[i].debuff and (
                                (sim_jokers[i].key_id == JK_ICE_CREAM and sim_jokers[i].ex_chips <= 0.0)
                                or (sim_jokers[i].key_id == JK_SELZER and sim_jokers[i].has_extra_num and sim_jokers[i].extra_num <= 0.0)
                            )
                            eval_jokers[i].debuff = 1 if (perm_debuff[i] or is_food_dead) else 0
                    n_live = 0
                    for i in range(n_jokers):
                        if (not eval_jokers[i].debuff) and (not eval_jokers[i].hidden) and i != prev_heart_victim:
                            live_pool[n_live] = i
                            n_live += 1
                    if n_live == 0:
                        for i in range(n_jokers):
                            if (not eval_jokers[i].debuff) and (not eval_jokers[i].hidden):
                                live_pool[n_live] = i
                                n_live += 1
                    if n_live > 0:
                        heart_victim = live_pool[_rng_randrange(&rng_state, n_live)]
                        prev_heart_victim = heart_victim
                        eval_jokers[heart_victim].debuff = 1

            if boss_k == BL_FINAL_HEART:
                h_burnt = 0; h_mail = 0; h_trading = 0; h_ff = 0; h_sm = 0; h_sc = 0; h_sp = 0
                h_bb = 0; h_green = 0; h_ramen = 0; h_banner = 0; h_htr = 0; h_yorick = 0; h_castle = 0; h_oops_cnt = 0
                h_mystic = 0; h_family = 0; h_trio = 0; h_zany = 0; h_wily = 0; h_rtb = 0; h_par = 0
                for i in range(n_jokers):
                    if eval_jokers[i].debuff or eval_jokers[i].hidden:
                        continue
                    k = eval_jokers[i].key_id
                    if k == JK_BURNT: h_burnt = 1
                    elif k == JK_MAIL: h_mail = 1
                    elif k == JK_TRADING: h_trading = 1
                    elif k == JK_FOUR_FINGERS: h_ff = 1
                    elif k == JK_SMEARED: h_sm = 1
                    elif k == JK_SHORTCUT: h_sc = 1
                    elif k == JK_SPLASH: h_sp = 1
                    elif k == JK_BLACKBOARD: h_bb = 1
                    elif k == JK_GREEN_JOKER: h_green = 1
                    elif k == JK_RAMEN: h_ramen = 1
                    elif k == JK_BANNER: h_banner = 1
                    elif k == JK_HIT_THE_ROAD: h_htr = 1
                    elif k == JK_YORICK: h_yorick = 1
                    elif k == JK_CASTLE: h_castle = 1
                    elif k == JK_MYSTIC_SUMMIT: h_mystic = 1
                    elif k == JK_FAMILY: h_family = 1
                    elif k == JK_TRIO: h_trio = 1
                    elif k == JK_ZANY: h_zany = 1
                    elif k == JK_WILY: h_wily = 1
                    elif k == JK_RIDE_THE_BUS: h_rtb = 1
                    elif k == JK_PAREIDOLIA: h_par = 1
                    elif k == JK_OOPS: h_oops_cnt += 1
                h_pair_syn = (
                    h_banner or has_photo or has_trib or has_sock or h_htr or has_trousers
                    or h_mail or h_castle or has_rf or has_stm or h_yorick
                    or (has_baron and n_deck_kings >= 7)
                )
            else:
                h_burnt = has_burnt; h_mail = has_mail; h_trading = has_trading; h_ff = has_ff
                h_sm = has_smeared; h_sc = has_sc; h_sp = has_sp; h_bb = has_bb
                h_green = has_green; h_ramen = has_ramen; h_banner = has_banner; h_htr = has_htr
                h_yorick = has_yorick; h_castle = has_castle; h_pair_syn = has_pair_syn
                h_mystic = has_mystic; h_family = has_family; h_trio = has_trio; h_zany = has_zany; h_wily = has_wily; h_rtb = has_rtb; h_par = has_pareidolia
                h_oops_cnt = cand_oops_cnt
            sim_st.state_live_oops_cnt = h_oops_cnt
            sim_st.probabilities_normal = base_prob_norm * ldexp(1.0, h_oops_cnt)

            fl_lk = (boss_k == BL_EYE and sim_st.hand_played_this_round[HAND_FLUSH] > 0)
            st_lk = (boss_k == BL_EYE and sim_st.hand_played_this_round[HAND_STRAIGHT] > 0)
            hc_lk = (boss_k == BL_EYE and sim_st.hand_played_this_round[HAND_HIGH_CARD] > 0)
            pr_lk = (boss_k == BL_EYE and sim_st.hand_played_this_round[HAND_PAIR] > 0)
            tp_lk = (boss_k == BL_EYE and sim_st.hand_played_this_round[HAND_TWO_PAIR] > 0)
            tk_lk = (boss_k == BL_EYE and sim_st.hand_played_this_round[HAND_THREE_KIND] > 0)
            fh_lk = (boss_k == BL_EYE and sim_st.hand_played_this_round[HAND_FULL_HOUSE] > 0)
            fk_lk = (boss_k == BL_EYE and sim_st.hand_played_this_round[HAND_FOUR_KIND] > 0)
            mouth_lock = (boss_k == BL_MOUTH and sim_st.blind_only_hand_id >= 0)
            m_hid = sim_st.blind_only_hand_id

            flush_build = (
                primary_hand_id in (HAND_FLUSH, HAND_STRAIGHT_FLUSH, HAND_FLUSH_HOUSE, HAND_FLUSH_FIVE)
                or base_st.deck_id == DECK_CHECKERED
                or h_sm
            )
            if (
                flush_build
                and (not h_sm)
                and base_st.deck_id != DECK_CHECKERED
                and sim_st.hand_level[HAND_FLUSH] <= 1
                and (not has_tribe)
                and (not has_ancient)
                and (
                    (deb_suit_id == SUIT_CLUBS and has_onyx)
                    or (deb_suit_id == SUIT_HEARTS and has_bloodstone)
                    or (deb_suit_id == SUIT_SPADES and has_arrowhead)
                )
                and not (
                    (has_onyx and deb_suit_id != SUIT_CLUBS)
                    or (has_bloodstone and deb_suit_id != SUIT_HEARTS)
                    or (has_arrowhead and deb_suit_id != SUIT_SPADES)
                )
            ):
                flush_build = 0
            if fl_lk:
                flush_build = 0

            eff_half = (
                has_half
                and (h_size <= 8)
                and ((<double>sim_st.hand_chips[HAND_PAIR] + 20.0) * (<double>sim_st.hand_mult[HAND_PAIR] + 20.0)
                     >= 1.25 * (<double>sim_st.hand_chips[HAND_FLUSH] + 40.0) * <double>sim_st.hand_mult[HAND_FLUSH])
                and (not has_photo)
            )
            eff_sq = has_sq and (sq_chips >= 48.0 or sim_st.hand_level[HAND_PAIR] >= 3)
            eff_hc = (not hc_lk) and (primary_hand_id == HAND_HIGH_CARD) and (sim_st.hand_level[HAND_HIGH_CARD] >= 3 or has_stuntman or (has_baron and n_deck_kings >= 7))
            eff_str = (not st_lk) and straight_build and (sim_st.hand_level[HAND_STRAIGHT] >= 2 or has_order or h_sc or h_ff)
            eff_bb = h_bb and not ((deb_suit_id == SUIT_CLUBS or deb_suit_id == SUIT_SPADES) and (not h_sm) and sim_st.hand_level[HAND_PAIR] <= 1)
            want_big = (
                (not flush_build)
                and (not eff_bb)
                and (not eff_half)
                and (not eff_sq)
                and (not eff_str)
                and (not eff_hc)
                and (not h_pair_syn)
                and not (h_burnt and disc_used == 0)
                and not (sim_st.hand_level[HAND_PAIR] >= 2 and sim_st.hand_level[HAND_FLUSH] <= 1)
                and ((<double>sim_st.hand_chips[HAND_FLUSH] + 35.0) * <double>sim_st.hand_mult[HAND_FLUSH]
                     > 2.0 * (<double>sim_st.hand_chips[HAND_PAIR] + 15.0) * <double>sim_st.hand_mult[HAND_PAIR])
            )
            if mouth_lock:
                want_big = 0
                if m_hid in (HAND_FLUSH, HAND_STRAIGHT_FLUSH, HAND_FLUSH_HOUSE, HAND_FLUSH_FIVE):
                    flush_build = 1; eff_str = 0; eff_hc = 0; eff_bb = 0
                elif m_hid == HAND_STRAIGHT:
                    flush_build = 0; eff_str = 1; eff_hc = 0; eff_bb = 0
                elif m_hid == HAND_HIGH_CARD:
                    flush_build = 0; eff_str = 0; eff_hc = 1
                else:
                    flush_build = 0; eff_str = 0; eff_hc = 0

            # Smart C-level discard steps before playing this hand
            base_fb_h = flush_build
            pre_scored_valid = 0
            for d_step in range(discards_sim):
                if disc_left <= 0 or draw_idx >= n_draw or n_hand_c <= 1:
                    break

                # Score current masked hand BEFORE discarding to compute exact pace & lethal stop
                sim_st.discards_left = disc_left
                sim_st.remaining_deck_count = n_draw - draw_idx
                for i in range(n_hand_c):
                    masked_hand[i] = hand_cards[i]
                    if masked_hand[i].hidden:
                        masked_hand[i].rank_id = 0
                        masked_hand[i].suit_id = SUIT_NONE
                        masked_hand[i].base_chips = 0
                        masked_hand[i].bonus_chips = 0
                        masked_hand[i].enh = ENH_NONE
                        masked_hand[i].edition = ED_NONE
                        masked_hand[i].seal = SEAL_NONE
                if boss_k == BL_FINAL_ACORN and h_idx == 0:
                    for i in range(n_jokers):
                        play_jokers[i] = eval_jokers[acorn_perm[i]]
                        play_jokers[i].obj_idx = i
                else:
                    for i in range(n_jokers):
                        play_jokers[i] = eval_jokers[i]
                        play_jokers[i].obj_idx = i
                    if has_dyn_copier:
                        _fast_scoring_joker_order_c(&sim_st, masked_hand, n_hand_c, deck, n_deck, h_size, play_jokers, n_jokers)
                need_now = target_chips - cur_chips if target_chips > cur_chips else 0.0
                _eval_best_play_c(
                    &sim_st, masked_hand, n_hand_c, play_jokers, n_jokers,
                    primary_hand_id, repeatable_mask, forced_idx, need_now,
                    best_idxs, &best_n, &best_res, rep_idxs, &rep_n, &rep_res,
                )
                pre_scored_valid = 1
                cur_sc = 0.0 if best_res.debuffed_hand else best_res.expected_score
                if (
                    cur_chips < target_chips
                    and (not best_res.debuffed_hand)
                    and cur_chips + cur_sc >= target_chips
                    and not (h_burnt and disc_used == 0)
                    and (not h_htr) and (not h_yorick) and (not h_castle) and (not h_mail)
                ):
                    break
                pace_mult = (
                    (1.0 + 3.0 * <double>(eff_hl - 1))
                    if (has_card_sharp and sim_st.hands_played == 0 and eff_hl >= 2 and boss_k != BL_EYE and (not rep_res.debuffed_hand) and rep_res.expected_score * 2.5 >= cur_sc)
                    else <double>eff_hl
                )
                if (
                    boss_k == BL_ARM
                    and eff_hl >= 2
                    and (not best_res.debuffed_hand)
                    and 0 <= best_res.hand_id < 12
                    and sim_st.hand_present[best_res.hand_id]
                    and sim_st.hand_level[best_res.hand_id] > 1
                ):
                    arm_lv = sim_st.hand_level[best_res.hand_id]
                    arm_c0 = sim_st.hand_chips[best_res.hand_id] - sim_st.hand_l_chips[best_res.hand_id]
                    if arm_c0 < 0.0: arm_c0 = 0.0
                    arm_m0 = sim_st.hand_mult[best_res.hand_id] - sim_st.hand_l_mult[best_res.hand_id]
                    if arm_m0 < 1.0: arm_m0 = 1.0
                    arm_den = arm_c0 * arm_m0
                    if arm_den < 1.0: arm_den = 1.0
                    arm_sum = 0.0
                    for arm_t in range(eff_hl):
                        arm_st = (arm_t + 1) if (arm_t + 1) < (arm_lv - 1) else (arm_lv - 1)
                        arm_ct = sim_st.hand_chips[best_res.hand_id] - <double>arm_st * sim_st.hand_l_chips[best_res.hand_id]
                        if arm_ct < 0.0: arm_ct = 0.0
                        arm_mt = sim_st.hand_mult[best_res.hand_id] - <double>arm_st * sim_st.hand_l_mult[best_res.hand_id]
                        if arm_mt < 1.0: arm_mt = 1.0
                        arm_sum += arm_ct * arm_mt
                    arm_eff = 0.35 * <double>eff_hl + 0.65 * (arm_sum / arm_den)
                    if arm_eff < 1.0: arm_eff = 1.0
                    if arm_eff < pace_mult:
                        pace_mult = arm_eff
                behind_pace = (
                    (cur_chips < target_chips)
                    and (
                        (eff_hl == 1 and cur_chips + cur_sc < target_chips)
                        or (cur_chips + cur_sc * pace_mult < target_chips * 1.05)
                    )
                )
                mystic_burn = h_mystic and (not h_banner) and (not h_green) and (not h_ramen)

                # Precompute hand suit/rank/straight/purple/red features before Green/Ramen gate
                for i in range(5): suit_cnts[i] = 0
                for i in range(15): rk_cnts[i] = 0
                max_pair_c = 0
                n_pairs = 0
                any_purple_h = 0
                has_red_h = 0
                n_red_c = 0
                n_hid_h = 0
                any_hid_h = 0
                suit_ign_deb = (deb_suit_id == SUIT_NONE)
                for i in range(n_hand_c):
                    if hand_cards[i].hidden:
                        n_hid_h += 1
                        any_hid_h = 1
                    else:
                        if _card_is_suit(&hand_cards[i], SUIT_SPADES, h_sm, suit_ign_deb): suit_cnts[1] += 1
                        if _card_is_suit(&hand_cards[i], SUIT_HEARTS, h_sm, suit_ign_deb): suit_cnts[2] += 1
                        if _card_is_suit(&hand_cards[i], SUIT_CLUBS, h_sm, suit_ign_deb): suit_cnts[3] += 1
                        if _card_is_suit(&hand_cards[i], SUIT_DIAMONDS, h_sm, suit_ign_deb): suit_cnts[4] += 1
                        if (not hand_cards[i].debuff) and hand_cards[i].seal == SEAL_PURPLE:
                            any_purple_h = 1
                        if not (_card_is_suit(&hand_cards[i], SUIT_CLUBS, h_sm, 1) or _card_is_suit(&hand_cards[i], SUIT_SPADES, h_sm, 1)):
                            has_red_h = 1
                            n_red_c += 1
                        if (hand_cards[i].enh != ENH_STONE) and (2 <= hand_cards[i].rank_id <= 14):
                            rk_cnts[hand_cards[i].rank_id] += 1
                            if rk_cnts[hand_cards[i].rank_id] == 2:
                                n_pairs += 1
                            if rk_cnts[hand_cards[i].rank_id] > max_pair_c:
                                max_pair_c = rk_cnts[hand_cards[i].rank_id]
                best_s_id = 1
                best_s_sc_d = -1000000
                for i in range(1, 5):
                    s_sc = suit_cnts[i] * 10
                    if i == deb_suit_id:
                        s_sc -= 100
                    else:
                        if has_ancient and sim_st.ancient_suit_id > 0 and i == sim_st.ancient_suit_id: s_sc += 25
                        if has_bloodstone and i == SUIT_HEARTS: s_sc += 12
                        if has_onyx and i == SUIT_CLUBS: s_sc += 10
                        if has_arrowhead and i == SUIT_SPADES: s_sc += 8
                    if s_sc > best_s_sc_d:
                        best_s_sc_d = s_sc
                        best_s_id = i
                max_suit_c = suit_cnts[best_s_id]
                req_fl = 4 if h_ff else 5
                has_str = 0
                s_len = 0
                s_skip = 0
                for i in range(1, 15):
                    if rk_cnts[14 if i == 1 else i] > 0:
                        s_len += 1
                        s_skip = 0
                        if s_len >= req_fl:
                            has_str = 1
                            break
                    elif h_sc and (not s_skip) and i != 14:
                        s_skip = 1
                    else:
                        s_len = 0
                        s_skip = 0
                win_span = 7 if h_sc else 5
                best_str_cov = -1
                best_str_hi = 14
                best_str_lo = 14 - win_span + 1
                for hi_r in range(14, 4, -1):
                    lo_r = hi_r - win_span + 1
                    if lo_r < 1: lo_r = 1
                    cov = 0
                    for r_it in range(lo_r, hi_r + 1):
                        rk_m = 14 if r_it == 1 else r_it
                        if rk_cnts[rk_m] > 0:
                            cov += 1
                    if cov > best_str_cov:
                        best_str_cov = cov
                        best_str_hi = hi_r
                        best_str_lo = lo_r
                eff_half = (
                    has_half
                    and (h_size <= 8)
                    and ((<double>sim_st.hand_chips[HAND_PAIR] + 20.0) * (<double>sim_st.hand_mult[HAND_PAIR] + 20.0)
                         >= 1.25 * (<double>sim_st.hand_chips[HAND_FLUSH] + 40.0) * <double>sim_st.hand_mult[HAND_FLUSH])
                    and (not has_photo)
                )
                eff_sq = has_sq and (sq_chips >= 48.0 or sim_st.hand_level[HAND_PAIR] >= 3)
                eff_hc = (not hc_lk) and (primary_hand_id == HAND_HIGH_CARD) and (sim_st.hand_level[HAND_HIGH_CARD] >= 3 or has_stuntman or (has_baron and n_deck_kings >= 7))
                eff_str_base = (not st_lk) and straight_build and (sim_st.hand_level[HAND_STRAIGHT] >= 2 or has_order or h_sc or h_ff)
                if mouth_lock:
                    if m_hid == HAND_PAIR: has_ready_pr = (max_pair_c >= 2)
                    elif m_hid == HAND_TWO_PAIR: has_ready_pr = (n_pairs >= 2)
                    elif m_hid == HAND_THREE_KIND: has_ready_pr = (max_pair_c >= 3)
                    elif m_hid == HAND_FULL_HOUSE: has_ready_pr = (max_pair_c >= 3 and n_pairs >= 2)
                    elif m_hid == HAND_FOUR_KIND: has_ready_pr = (max_pair_c >= 4)
                    elif m_hid == HAND_FIVE_KIND: has_ready_pr = (max_pair_c >= 5)
                    else: has_ready_pr = (max_pair_c >= 2)
                elif boss_k == BL_EYE:
                    has_ready_pr = (
                        (max_pair_c >= 2 and (not pr_lk))
                        or (n_pairs >= 2 and (not tp_lk))
                        or (max_pair_c >= 3 and (not tk_lk))
                        or (max_pair_c >= 3 and n_pairs >= 2 and (not fh_lk))
                        or (max_pair_c >= 4 and (not fk_lk))
                    )
                else:
                    has_ready_pr = (max_pair_c >= 2)
                eye_fl_sw = (
                    boss_k == BL_EYE and pr_lk and tp_lk and (not has_ready_pr)
                    and (not base_fb_h) and (not eff_str_base) and (not eff_bb)
                    and (not fl_lk) and max_suit_c >= 3
                )
                eye_st_sw = (
                    boss_k == BL_EYE and pr_lk and tp_lk and (not has_ready_pr)
                    and (not base_fb_h) and (not eff_str_base) and (not eff_bb)
                    and (not eye_fl_sw) and (not st_lk)
                )
                flush_build = base_fb_h or eye_fl_sw
                eff_str = eff_str_base or eye_st_sw
                want_big = (
                    (not flush_build)
                    and (not eff_bb)
                    and (not eff_half)
                    and (not eff_sq)
                    and (not eff_str)
                    and (not eff_hc)
                    and (not h_pair_syn)
                    and not (h_burnt and disc_used == 0)
                    and not (sim_st.hand_level[HAND_PAIR] >= 2 and sim_st.hand_level[HAND_FLUSH] <= 1)
                    and (not any_purple_h)
                    and ((<double>sim_st.hand_chips[HAND_FLUSH] + 35.0) * <double>sim_st.hand_mult[HAND_FLUSH]
                         > 2.0 * (<double>sim_st.hand_chips[HAND_PAIR] + 15.0) * <double>sim_st.hand_mult[HAND_PAIR])
                )
                if mouth_lock:
                    want_big = 0
                    if m_hid in (HAND_FLUSH, HAND_STRAIGHT_FLUSH, HAND_FLUSH_HOUSE, HAND_FLUSH_FIVE):
                        flush_build = 1; eff_str = 0; eff_hc = 0; eff_bb = 0
                    elif m_hid == HAND_STRAIGHT:
                        flush_build = 0; eff_str = 1; eff_hc = 0; eff_bb = 0
                    elif m_hid == HAND_HIGH_CARD:
                        flush_build = 0; eff_str = 0; eff_hc = 1
                    else:
                        flush_build = 0; eff_str = 0; eff_hc = 0
                has_big = (
                    ((not fl_lk) and max_suit_c >= req_fl)
                    or ((not fk_lk) and max_pair_c >= 4)
                    or ((not fh_lk) and max_pair_c >= 3 and n_pairs >= 2)
                    or ((not st_lk) and has_str)
                )
                fl_score_est = (<double>sim_st.hand_chips[HAND_FLUSH] + 35.0) * <double>sim_st.hand_mult[HAND_FLUSH]
                st_score_est = (<double>sim_st.hand_chips[HAND_STRAIGHT] + 35.0) * <double>sim_st.hand_mult[HAND_STRAIGHT]
                pr_score_est = (<double>sim_st.hand_chips[HAND_PAIR] + 15.0) * <double>sim_st.hand_mult[HAND_PAIR]
                best_up_est = 0.0
                if not tp_lk:
                    tmp_up_est = (<double>sim_st.hand_chips[HAND_TWO_PAIR] + 30.0) * <double>sim_st.hand_mult[HAND_TWO_PAIR]
                    if tmp_up_est > best_up_est: best_up_est = tmp_up_est
                if not tk_lk:
                    tmp_up_est = (<double>sim_st.hand_chips[HAND_THREE_KIND] + 24.0) * <double>sim_st.hand_mult[HAND_THREE_KIND]
                    if tmp_up_est > best_up_est: best_up_est = tmp_up_est
                if not fh_lk:
                    tmp_up_est = (<double>sim_st.hand_chips[HAND_FULL_HOUSE] + 40.0) * <double>sim_st.hand_mult[HAND_FULL_HOUSE]
                    if tmp_up_est > best_up_est: best_up_est = tmp_up_est
                if not fk_lk:
                    tmp_up_est = (<double>sim_st.hand_chips[HAND_FOUR_KIND] + 36.0) * <double>sim_st.hand_mult[HAND_FOUR_KIND]
                    if tmp_up_est > best_up_est: best_up_est = tmp_up_est
                has_higher_hand_up = (best_up_est > pr_score_est * 1.15)
                oak_dig = (h_family and max_pair_c == 3) or ((h_trio or h_zany or h_wily) and max_pair_c == 2)
                pace_fl = (
                    behind_pace and (not fl_lk) and (not mouth_lock) and (not has_big)
                    and (not eff_half) and (not eff_sq) and (not eff_hc) and (not h_family)
                    and max_suit_c == req_fl - 1 and max_pair_c < 3
                    and fl_score_est > 1.35 * pr_score_est
                )
                pace_st = (
                    behind_pace and (not st_lk) and (not mouth_lock) and (not has_big)
                    and (not eff_half) and (not eff_sq) and (not eff_hc) and (not h_family)
                    and (not pace_fl) and best_str_cov == req_fl - 1 and max_pair_c < 3
                    and st_score_est > 1.35 * pr_score_est
                )
                can_dig_upgrade = (
                    pace_fl or pace_st
                    or (h_family and max_pair_c == 3)
                    or ((not has_big) and (
                        (not has_ready_pr)
                        or (max_pair_c == 3 and has_higher_hand_up)
                        or ((not eff_hc) and has_higher_hand_up)
                        or deck_has_special
                        or has_baron or has_stm or has_photo or has_trib or has_sock
                    ))
                    or (has_big and deck_has_special and (not h_green))
                )
                hid_disc_boss = (
                    (boss_k == BL_HOUSE and n_hid_h > 0)
                    or (boss_k == BL_FISH and n_hid_h > 0)
                    or (boss_k == BL_WHEEL and n_hid_h > 0 and (n_hid_h >= 2 or behind_pace))
                )

                bell_brk_fl = 0; bell_brk_st = 0; bell_brk_bb = 0
                if forced_idx >= 0 and forced_idx < n_hand_c:
                    bell_brk_fl = (
                        (not h_ff) and max_suit_c >= 5
                        and (flush_build or want_big or (not has_ready_pr))
                        and (hand_cards[forced_idx].hidden or not _card_is_suit(&hand_cards[forced_idx], best_s_id, h_sm, suit_ign_deb))
                    )
                    bell_brk_st = (
                        (not h_ff) and has_str
                        and (eff_str or want_big or (not has_ready_pr))
                        and (
                            hand_cards[forced_idx].hidden
                            or hand_cards[forced_idx].enh == ENH_STONE
                            or not _rk_in_straight_c(rk_cnts, hand_cards[forced_idx].rank_id, 5, 2 if h_sc else 1)
                        )
                    )
                    bell_brk_bb = (
                        h_bb and n_red_c == 5 and (not hand_cards[forced_idx].hidden)
                        and (_card_is_suit(&hand_cards[forced_idx], SUIT_CLUBS, h_sm, 1) or _card_is_suit(&hand_cards[forced_idx], SUIT_SPADES, h_sm, 1))
                    )

                # Relaxed Green Joker / Ramen guard: override on behind_pace upgrade dig, Trips+Family, or hidden-card boss
                if (h_green or h_ramen) and eff_hl >= 2 and (not hid_disc_boss) and not (h_burnt and disc_used == 0):
                    if not (
                        (behind_pace and can_dig_upgrade)
                        or (h_family and max_pair_c == 3)
                        or (flush_build and max_suit_c < req_fl)
                        or (eff_bb and has_red_h)
                        or (eff_str and (not has_str))
                        or (mouth_lock and m_hid != HAND_HIGH_CARD and (not flush_build) and (not eff_str) and (not has_ready_pr))
                        or (forced_idx >= 0 and (bell_brk_fl or bell_brk_st or bell_brk_bb))
                        or (h_ramen and (not h_green) and ((want_big and (not has_big)) or ((not eff_hc) and (not has_ready_pr))))
                    ):
                        break

                n_drop = 0
                if hid_disc_boss:
                    max_d_h = 5 if (n_draw - draw_idx) >= 5 else (n_draw - draw_idx)
                    for i in range(n_hand_c): drop_flag[i] = 0
                    for i in range(n_hand_c):
                        if hand_cards[i].hidden and n_drop < max_d_h:
                            drop_idxs[n_drop] = i
                            drop_flag[i] = 1
                            n_drop += 1
                    if boss_k == BL_FISH and n_drop > 0 and n_drop < max_d_h:
                        for i in range(n_hand_c): elig_flag[i] = 0
                        for i in range(n_hand_c):
                            if drop_flag[i] or hand_cards[i].hidden:
                                continue
                            if _is_prot_sim_c(&hand_cards[i], has_baron, has_stm):
                                continue
                            if (not hand_cards[i].debuff) and (
                                (hand_cards[i].enh != ENH_NONE and hand_cards[i].enh != ENH_STONE)
                                or hand_cards[i].edition != ED_NONE
                                or hand_cards[i].seal == SEAL_BLUE
                                or hand_cards[i].seal == SEAL_RED
                            ):
                                continue
                            if (not eff_hc) and hand_cards[i].enh != ENH_STONE and (2 <= hand_cards[i].rank_id <= 14) and rk_cnts[hand_cards[i].rank_id] >= 2:
                                continue
                            if (flush_build or want_big) and max_suit_c >= 3 and _card_is_suit(&hand_cards[i], best_s_id, h_sm, suit_ign_deb):
                                continue
                            if (not hand_cards[i].debuff) and (has_photo or has_trib or has_sock) and hand_cards[i].enh != ENH_STONE and (
                                (hand_cards[i].rank_id == 12 or hand_cards[i].rank_id == 13)
                                if (has_trib and not (has_photo or has_sock))
                                else _card_is_face(&hand_cards[i], has_pareidolia, 0)
                            ):
                                continue
                            elig_flag[i] = 1
                            keep_val[i] = -10 if (hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE) else hand_cards[i].rank_id
                            if h_mail and mail_rank_id > 0 and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == mail_rank_id:
                                keep_val[i] -= 60
                            if h_castle and castle_suit_id != SUIT_NONE and _card_is_suit(&hand_cards[i], castle_suit_id, h_sm, 0):
                                keep_val[i] -= 40
                            if (not hand_cards[i].debuff) and hand_cards[i].seal == SEAL_PURPLE:
                                keep_val[i] -= 30
                        while n_drop < max_d_h:
                            best_k_idx = -1
                            best_k_val = 1000000
                            for i in range(n_hand_c):
                                if elig_flag[i] and keep_val[i] < best_k_val:
                                    best_k_val = keep_val[i]
                                    best_k_idx = i
                            if best_k_idx < 0:
                                break
                            elig_flag[best_k_idx] = 0
                            drop_idxs[n_drop] = best_k_idx
                            n_drop += 1
                elif flush_build:
                    if max_suit_c < req_fl:
                        n_unprot = 0
                        for i in range(n_hand_c):
                            if (hand_cards[i].hidden or not _card_is_suit(&hand_cards[i], best_s_id, h_sm, suit_ign_deb)) and (not _is_prot_sim_c(&hand_cards[i], has_baron, has_stm)):
                                if n_drop < 5:
                                    drop_idxs[n_drop] = i
                                    n_drop += 1
                                n_unprot += 1
                        if n_unprot == 0:
                            for i in range(n_hand_c):
                                if (hand_cards[i].hidden or not _card_is_suit(&hand_cards[i], best_s_id, h_sm, suit_ign_deb)) and n_drop < 5:
                                    drop_idxs[n_drop] = i
                                    n_drop += 1
                elif eff_bb:
                    if suit_cnts[2] < req_fl and suit_cnts[4] < req_fl:
                        n_unprot = 0
                        for i in range(n_hand_c):
                            if (not hand_cards[i].hidden) and not (
                                _card_is_suit(&hand_cards[i], SUIT_CLUBS, h_sm, 1)
                                or _card_is_suit(&hand_cards[i], SUIT_SPADES, h_sm, 1)
                            ):
                                if not _is_prot_sim_c(&hand_cards[i], has_baron, has_stm):
                                    if n_drop < 5:
                                        drop_idxs[n_drop] = i
                                        n_drop += 1
                                    n_unprot += 1
                        if n_unprot == 0:
                            for i in range(n_hand_c):
                                if (not hand_cards[i].hidden) and not (
                                    _card_is_suit(&hand_cards[i], SUIT_CLUBS, h_sm, 1)
                                    or _card_is_suit(&hand_cards[i], SUIT_SPADES, h_sm, 1)
                                ):
                                    if n_drop < 5:
                                        drop_idxs[n_drop] = i
                                        n_drop += 1
                else:
                    if want_big:
                        if not has_big:
                            max_drop = 1 if boss_k == BL_SERPENT else (5 if ((n_draw - draw_idx) >= 5 or h_yorick or h_htr or h_castle or h_mail) else (n_draw - draw_idx))
                            if max_drop > 5: max_drop = 5
                            for i in range(n_hand_c): elig_flag[i] = 0
                            n_elig = 0
                            want_fl_draw = (not fl_lk) and ((max_suit_c >= req_fl - 1) or (max_suit_c == req_fl - 2 and max_pair_c < 3 and n_pairs < 2 and (disc_left >= 2 or max_pair_c < 2)))
                            for i in range(n_hand_c):
                                if not _is_prot_sim_c(&hand_cards[i], has_baron, has_stm):
                                    if want_fl_draw:
                                        is_el = hand_cards[i].hidden or not _card_is_suit(&hand_cards[i], best_s_id, h_sm, suit_ign_deb)
                                    else:
                                        is_el = hand_cards[i].hidden or hand_cards[i].enh == ENH_STONE or not (2 <= hand_cards[i].rank_id <= 14) or rk_cnts[hand_cards[i].rank_id] < 2
                                    if is_el:
                                        elig_flag[i] = 1
                                        n_elig += 1
                            if n_elig <= max_drop:
                                for i in range(n_hand_c):
                                    if elig_flag[i]:
                                        drop_idxs[n_drop] = i
                                        n_drop += 1
                            else:
                                for i in range(n_hand_c):
                                    if elig_flag[i]:
                                        if hand_cards[i].hidden or hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE:
                                            keep_val[i] = -1
                                        else:
                                            keep_val[i] = hand_cards[i].rank_id + (20 if (hand_cards[i].enh != ENH_NONE or hand_cards[i].edition != ED_NONE or hand_cards[i].seal != SEAL_NONE) else 0)
                                while n_drop < max_drop:
                                    best_k_idx = -1
                                    best_k_val = 1000000
                                    for i in range(n_hand_c):
                                        if elig_flag[i] and keep_val[i] < best_k_val:
                                            best_k_val = keep_val[i]
                                            best_k_idx = i
                                    if best_k_idx < 0:
                                        break
                                    elig_flag[best_k_idx] = 0
                                    drop_idxs[n_drop] = best_k_idx
                                    n_drop += 1
                    elif eff_str:
                        if not (has_str or ((not mouth_lock) and has_big)):
                            max_drop = 1 if boss_k == BL_SERPENT else (5 if (n_draw - draw_idx) >= 5 else (n_draw - draw_idx))
                            win_span = 7 if h_sc else 5
                            best_cov = -1
                            best_hi = 14
                            best_lo = 14 - win_span + 1
                            for hi_r in range(14, 4, -1):
                                lo_r = hi_r - win_span + 1
                                if lo_r < 1: lo_r = 1
                                cov = 0
                                for r_it in range(lo_r, hi_r + 1):
                                    rk_m = 14 if r_it == 1 else r_it
                                    if rk_cnts[rk_m] > 0:
                                        cov += 1
                                if cov > best_cov:
                                    best_cov = cov
                                    best_hi = hi_r
                                    best_lo = lo_r
                            for i in range(15):
                                in_win[i] = 0
                                best_rk_i[i] = -1
                                best_rk_v[i] = -1000
                            for r_it in range(best_lo, best_hi + 1):
                                in_win[14 if r_it == 1 else r_it] = 1
                            for i in range(n_hand_c):
                                if (not hand_cards[i].hidden) and hand_cards[i].enh != ENH_STONE and (2 <= hand_cards[i].rank_id <= 14):
                                    rk_m = hand_cards[i].rank_id
                                    if in_win[rk_m]:
                                        k = (0 if hand_cards[i].debuff else 100) + (20 if (hand_cards[i].enh != ENH_NONE or hand_cards[i].edition != ED_NONE or hand_cards[i].seal != SEAL_NONE) else 0) - (50 if _is_prot_sim_c(&hand_cards[i], has_baron, has_stm) else 0)
                                        if k > best_rk_v[rk_m]:
                                            best_rk_v[rk_m] = k
                                            best_rk_i[rk_m] = i
                            for i in range(n_hand_c): elig_flag[i] = 0
                            n_elig = 0
                            for i in range(n_hand_c):
                                if _is_prot_sim_c(&hand_cards[i], has_baron, has_stm):
                                    continue
                                if (not hand_cards[i].hidden) and hand_cards[i].enh != ENH_STONE and (2 <= hand_cards[i].rank_id <= 14) and best_rk_i[hand_cards[i].rank_id] == i:
                                    continue
                                elig_flag[i] = 1
                                n_elig += 1
                            if n_elig <= max_drop:
                                for i in range(n_hand_c):
                                    if elig_flag[i]:
                                        drop_idxs[n_drop] = i
                                        n_drop += 1
                            else:
                                for i in range(n_hand_c):
                                    if elig_flag[i]:
                                        if hand_cards[i].hidden or hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE:
                                            keep_val[i] = -1
                                        else:
                                            keep_val[i] = hand_cards[i].rank_id + (20 if (hand_cards[i].enh != ENH_NONE or hand_cards[i].edition != ED_NONE or hand_cards[i].seal != SEAL_NONE) else 0)
                                while n_drop < max_drop:
                                    best_k_idx = -1
                                    best_k_val = 1000000
                                    for i in range(n_hand_c):
                                        if elig_flag[i] and keep_val[i] < best_k_val:
                                            best_k_val = keep_val[i]
                                            best_k_idx = i
                                    if best_k_idx < 0:
                                        break
                                    elig_flag[best_k_idx] = 0
                                    drop_idxs[n_drop] = best_k_idx
                                    n_drop += 1
                    else:
                        max_drop = 1 if boss_k == BL_SERPENT else (5 if (n_draw - draw_idx) >= 5 else (n_draw - draw_idx))
                        if max_drop > 5: max_drop = 5
                        banner_hold = (
                            h_banner
                            and (has_ready_pr or eff_hc)
                            and not (h_htr or h_yorick or (h_burnt and disc_used == 0) or (behind_pace and can_dig_upgrade) or (h_family and max_pair_c == 3))
                        )
                        if not banner_hold:
                            # Case 3a: Burnt Joker first discard upgrade
                            if h_burnt and disc_used == 0:
                                if primary_hand_id == HAND_HIGH_CARD or max_pair_c < 2:
                                    best_k_idx = -1
                                    best_k_val = 1000000
                                    for i in range(n_hand_c):
                                        if _is_prot_sim_c(&hand_cards[i], has_baron, has_stm):
                                            continue
                                        if hand_cards[i].hidden or hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE:
                                            k = -10
                                        else:
                                            k = hand_cards[i].rank_id + (20 if (hand_cards[i].enh != ENH_NONE or hand_cards[i].edition != ED_NONE or hand_cards[i].seal != SEAL_NONE) else 0)
                                        if k < best_k_val:
                                            best_k_val = k
                                            best_k_idx = i
                                    if best_k_idx >= 0:
                                        drop_idxs[0] = best_k_idx
                                        n_drop = 1
                                elif primary_hand_id == HAND_PAIR and n_pairs >= 2 and max_drop >= 2:
                                    weak_pr_r = -1
                                    best_r1_sc = 1000000
                                    for r_cand in range(2, 15):
                                        if rk_cnts[r_cand] >= 2:
                                            weak_pr_cnt = 0
                                            for i in range(n_hand_c):
                                                if (not hand_cards[i].hidden) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == r_cand and (not _is_prot_sim_c(&hand_cards[i], has_baron, has_stm)):
                                                    weak_pr_cnt += 1
                                            if weak_pr_cnt >= 2:
                                                r_sc = rk_cnts[r_cand] * 20 + r_cand
                                                if r_sc < best_r1_sc:
                                                    best_r1_sc = r_sc
                                                    weak_pr_r = r_cand
                                    if weak_pr_r >= 2:
                                        for i in range(n_hand_c):
                                            if n_drop < 2 and (not hand_cards[i].hidden) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == weak_pr_r and (not _is_prot_sim_c(&hand_cards[i], has_baron, has_stm)):
                                                drop_idxs[n_drop] = i
                                                n_drop += 1

                            if n_drop == 0 and (
                                h_htr
                                or (behind_pace and can_dig_upgrade)
                                or (h_family and max_pair_c == 3)
                                or not (h_banner and (has_ready_pr or eff_hc) and not h_yorick)
                            ):
                                prot_r1 = -1
                                prot_r2 = -1
                                best_r1_sc = -1000000
                                best_r2_sc = -1000000
                                if max_pair_c >= 2 and (not eff_hc):
                                    for r_cand in range(2, 15):
                                        if rk_cnts[r_cand] >= 2:
                                            if h_htr and r_cand == 11:
                                                continue
                                            has_nondeb_rk = 0
                                            for i in range(n_hand_c):
                                                if (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == r_cand:
                                                    has_nondeb_rk = 1
                                                    break
                                            r_sc = rk_cnts[r_cand] * 20 + r_cand + (50 if has_nondeb_rk else 0)
                                            if has_rtb and (not has_pareidolia) and (r_cand == 11 or r_cand == 12 or r_cand == 13):
                                                r_sc -= 100
                                            if has_nondeb_rk and (
                                                (has_trib and (r_cand == 12 or r_cand == 13))
                                                or ((has_photo or has_sock) and (r_cand == 11 or r_cand == 12 or r_cand == 13))
                                            ):
                                                r_sc += 80
                                            if r_sc > best_r1_sc:
                                                best_r2_sc = best_r1_sc
                                                prot_r2 = prot_r1
                                                best_r1_sc = r_sc
                                                prot_r1 = r_cand
                                            elif r_sc > best_r2_sc:
                                                best_r2_sc = r_sc
                                                prot_r2 = r_cand
                                    want_two_pr = (
                                        has_trousers
                                        or primary_hand_id == HAND_TWO_PAIR
                                        or (mouth_lock and (m_hid == HAND_TWO_PAIR or m_hid == HAND_FULL_HOUSE))
                                        or (boss_k == BL_EYE and pr_lk and (not tp_lk))
                                        or (behind_pace and has_higher_hand_up and n_pairs >= 2 and max_pair_c < 3 and (not h_family) and (not eff_half) and (not eff_sq))
                                    )
                                    if not want_two_pr:
                                        prot_r2 = -1

                                for i in range(n_hand_c):
                                    prot_flag[i] = 0
                                    if (not hand_cards[i].hidden) and (not hand_cards[i].debuff):
                                        if (
                                            (hand_cards[i].enh != ENH_NONE and hand_cards[i].enh != ENH_STONE)
                                            or hand_cards[i].edition != ED_NONE
                                            or hand_cards[i].seal == SEAL_BLUE
                                            or hand_cards[i].seal == SEAL_RED
                                        ):
                                            prot_flag[i] = 1
                                        if hand_cards[i].enh != ENH_STONE:
                                            if has_baron and hand_cards[i].rank_id == 13:
                                                prot_flag[i] = 1
                                            if has_stm and hand_cards[i].rank_id == 12:
                                                prot_flag[i] = 1
                                    if (not hand_cards[i].hidden) and hand_cards[i].enh != ENH_STONE:
                                        if prot_r1 >= 2 and hand_cards[i].rank_id == prot_r1:
                                            prot_flag[i] = 1
                                        if prot_r2 >= 2 and hand_cards[i].rank_id == prot_r2:
                                            prot_flag[i] = 1

                                if has_photo or has_trib or has_sock:
                                    face_prot_cnt = 0
                                    for i in range(n_hand_c):
                                        if prot_flag[i] and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE:
                                            if (
                                                (hand_cards[i].rank_id == 12 or hand_cards[i].rank_id == 13)
                                                if (has_trib and not (has_photo or has_sock))
                                                else _card_is_face(&hand_cards[i], has_pareidolia, 0)
                                            ):
                                                face_prot_cnt += 1
                                    while face_prot_cnt < 2:
                                        best_f_i = -1
                                        best_f_rk = -1
                                        for i in range(n_hand_c):
                                            if prot_flag[i]:
                                                continue
                                            if (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE:
                                                if (
                                                    (hand_cards[i].rank_id == 12 or hand_cards[i].rank_id == 13)
                                                    if (has_trib and not (has_photo or has_sock))
                                                    else _card_is_face(&hand_cards[i], has_pareidolia, 0)
                                                ):
                                                    if hand_cards[i].rank_id > best_f_rk:
                                                        best_f_rk = hand_cards[i].rank_id
                                                        best_f_i = i
                                        if best_f_i >= 0:
                                            prot_flag[best_f_i] = 1
                                            face_prot_cnt += 1
                                        else:
                                            break

                                # Case 3b: Hit the Road — discard live Jacks + pad with unprotected junk
                                if h_htr:
                                    for i in range(n_hand_c):
                                        drop_flag[i] = 0
                                        elig_flag[i] = 0
                                    for i in range(n_hand_c):
                                        if n_drop < max_drop and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == 11 and (not _is_prot_sim_c(&hand_cards[i], has_baron, has_stm)):
                                            drop_idxs[n_drop] = i
                                            drop_flag[i] = 1
                                            n_drop += 1
                                    for i in range(n_hand_c):
                                        if n_drop < max_drop and (not drop_flag[i]) and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == 11:
                                            drop_idxs[n_drop] = i
                                            drop_flag[i] = 1
                                            n_drop += 1
                                    if n_drop > 0 and n_drop < max_drop:
                                        for i in range(n_hand_c):
                                            if (not drop_flag[i]) and (not prot_flag[i]):
                                                elig_flag[i] = 1
                                                if hand_cards[i].hidden or hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE:
                                                    keep_val[i] = -10
                                                else:
                                                    keep_val[i] = hand_cards[i].rank_id
                                                if h_mail and mail_rank_id > 0 and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == mail_rank_id:
                                                    keep_val[i] -= 60
                                                if h_castle and castle_suit_id != SUIT_NONE and (not hand_cards[i].hidden) and _card_is_suit(&hand_cards[i], castle_suit_id, h_sm, 0):
                                                    keep_val[i] -= 40
                                                if (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].seal == SEAL_PURPLE:
                                                    keep_val[i] -= 30
                                        while n_drop < max_drop:
                                            best_k_idx = -1
                                            best_k_val = 1000000
                                            for i in range(n_hand_c):
                                                if elig_flag[i] and keep_val[i] < best_k_val:
                                                    best_k_val = keep_val[i]
                                                    best_k_idx = i
                                            if best_k_idx < 0:
                                                break
                                            elig_flag[best_k_idx] = 0
                                            drop_idxs[n_drop] = best_k_idx
                                            n_drop += 1

                                # Case 3b2: Behind-pace 4-Flush / 4-Straight upgrade dig
                                if n_drop == 0 and pace_fl:
                                    for i in range(n_hand_c): elig_flag[i] = 0
                                    n_elig = 0
                                    for i in range(n_hand_c):
                                        if (not _is_prot_sim_c(&hand_cards[i], has_baron, has_stm)) and (hand_cards[i].hidden or not _card_is_suit(&hand_cards[i], best_s_id, h_sm, suit_ign_deb)):
                                            elig_flag[i] = 1
                                            n_elig += 1
                                            if hand_cards[i].hidden or hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE:
                                                keep_val[i] = -1
                                            else:
                                                keep_val[i] = hand_cards[i].rank_id + (20 if (hand_cards[i].enh != ENH_NONE or hand_cards[i].edition != ED_NONE or hand_cards[i].seal != SEAL_NONE) else 0)
                                    while n_drop < max_drop:
                                        best_k_idx = -1; best_k_val = 1000000
                                        for i in range(n_hand_c):
                                            if elig_flag[i] and keep_val[i] < best_k_val:
                                                best_k_val = keep_val[i]; best_k_idx = i
                                        if best_k_idx < 0: break
                                        elig_flag[best_k_idx] = 0; drop_idxs[n_drop] = best_k_idx; n_drop += 1
                                elif n_drop == 0 and pace_st:
                                    for i in range(15):
                                        in_win[i] = 0; best_rk_i[i] = -1; best_rk_v[i] = -1000
                                    for r_it in range(best_str_lo, best_str_hi + 1):
                                        in_win[14 if r_it == 1 else r_it] = 1
                                    for i in range(n_hand_c):
                                        if (not hand_cards[i].hidden) and hand_cards[i].enh != ENH_STONE and (2 <= hand_cards[i].rank_id <= 14):
                                            rk_m = hand_cards[i].rank_id
                                            if in_win[rk_m]:
                                                k = (0 if hand_cards[i].debuff else 100) + (20 if (hand_cards[i].enh != ENH_NONE or hand_cards[i].edition != ED_NONE or hand_cards[i].seal != SEAL_NONE) else 0) - (50 if _is_prot_sim_c(&hand_cards[i], has_baron, has_stm) else 0)
                                                if k > best_rk_v[rk_m]:
                                                    best_rk_v[rk_m] = k; best_rk_i[rk_m] = i
                                    for i in range(n_hand_c): elig_flag[i] = 0
                                    for i in range(n_hand_c):
                                        if _is_prot_sim_c(&hand_cards[i], has_baron, has_stm): continue
                                        if (not hand_cards[i].hidden) and hand_cards[i].enh != ENH_STONE and (2 <= hand_cards[i].rank_id <= 14) and best_rk_i[hand_cards[i].rank_id] == i: continue
                                        elig_flag[i] = 1
                                        if hand_cards[i].hidden or hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE:
                                            keep_val[i] = -1
                                        else:
                                            keep_val[i] = hand_cards[i].rank_id + (20 if (hand_cards[i].enh != ENH_NONE or hand_cards[i].edition != ED_NONE or hand_cards[i].seal != SEAL_NONE) else 0)
                                    while n_drop < max_drop:
                                        best_k_idx = -1; best_k_val = 1000000
                                        for i in range(n_hand_c):
                                            if elig_flag[i] and keep_val[i] < best_k_val:
                                                best_k_val = keep_val[i]; best_k_idx = i
                                        if best_k_idx < 0: break
                                        elig_flag[best_k_idx] = 0; drop_idxs[n_drop] = best_k_idx; n_drop += 1

                                # Case 3c: General Pair / High-Card / Two-Pair / 3oK-4oK / Behind-Pace digging
                                if (
                                    n_drop == 0
                                    and not (h_banner and (has_ready_pr or eff_hc) and not (h_htr or h_yorick or (behind_pace and can_dig_upgrade) or (h_family and max_pair_c == 3)))
                                    and not ((h_green or h_ramen) and eff_hl >= 2 and (has_ready_pr or eff_hc) and not (behind_pace and can_dig_upgrade) and not (h_family and max_pair_c == 3))
                                ):
                                    other_trig = (
                                        ((not has_ready_pr) and (not eff_hc))
                                        or (behind_pace and can_dig_upgrade)
                                        or oak_dig
                                        or mystic_burn
                                        or boss_k == BL_SERPENT
                                        or h_yorick
                                        or h_castle
                                        or h_mail
                                        or has_baron
                                        or has_stm
                                        or has_photo
                                        or has_trib
                                        or has_sock
                                        or has_trousers
                                        or h_htr
                                        or (deck_has_special and not (boss_k == BL_EYE and eff_hl >= 2 and disc_left <= 1 and (has_ready_pr or eff_hc)))
                                        or (primary_hand_id == HAND_TWO_PAIR and n_pairs < 2)
                                    )
                                    if other_trig or has_rf:
                                        n_elig = 0
                                        min_elig_rk = 99
                                        for i in range(n_hand_c):
                                            if (not prot_flag[i]) and (
                                                other_trig
                                                or hand_cards[i].hidden
                                                or hand_cards[i].debuff
                                                or hand_cards[i].enh == ENH_STONE
                                                or hand_cards[i].rank_id <= 9
                                            ):
                                                elig_flag[i] = 1
                                                n_elig += 1
                                                if hand_cards[i].hidden or hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE:
                                                    keep_val[i] = -10
                                                else:
                                                    keep_val[i] = hand_cards[i].rank_id
                                                    if hand_cards[i].rank_id < min_elig_rk:
                                                        min_elig_rk = hand_cards[i].rank_id
                                                if h_mail and mail_rank_id > 0 and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == mail_rank_id:
                                                    keep_val[i] -= 60
                                                if h_castle and castle_suit_id != SUIT_NONE and (not hand_cards[i].hidden) and _card_is_suit(&hand_cards[i], castle_suit_id, h_sm, 0):
                                                    keep_val[i] -= 40
                                                if (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].seal == SEAL_PURPLE:
                                                    keep_val[i] -= 30
                                            else:
                                                elig_flag[i] = 0
                                        if n_elig >= 2 or (n_elig >= 1 and ((not has_ready_pr) or behind_pace or mystic_burn or oak_dig or h_mail or h_castle or h_yorick or boss_k == BL_SERPENT or (has_rf and min_elig_rk <= 6))):
                                            while n_drop < max_drop:
                                                best_k_idx = -1
                                                best_k_val = 1000000
                                                for i in range(n_hand_c):
                                                    if elig_flag[i] and keep_val[i] < best_k_val:
                                                        best_k_val = keep_val[i]
                                                        best_k_idx = i
                                                if best_k_idx < 0:
                                                    break
                                                elig_flag[best_k_idx] = 0
                                                drop_idxs[n_drop] = best_k_idx
                                                n_drop += 1

                if n_drop == 0 and mystic_burn and n_hand_c > best_n:
                    max_d_h = 1 if boss_k == BL_SERPENT else (5 if (n_draw - draw_idx) >= 5 else (n_draw - draw_idx))
                    for i in range(n_hand_c):
                        elig_flag[i] = 1
                        keep_val[i] = -10 if (hand_cards[i].hidden or hand_cards[i].debuff or hand_cards[i].enh == ENH_STONE) else hand_cards[i].rank_id
                        if h_mail and mail_rank_id > 0 and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and hand_cards[i].rank_id == mail_rank_id:
                            keep_val[i] -= 60
                        if h_castle and castle_suit_id != SUIT_NONE and (not hand_cards[i].hidden) and _card_is_suit(&hand_cards[i], castle_suit_id, h_sm, 0):
                            keep_val[i] -= 40
                        if (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].seal == SEAL_PURPLE:
                            keep_val[i] -= 30
                    for i in range(best_n):
                        elig_flag[best_idxs[i]] = 0
                    for i in range(n_hand_c):
                        if elig_flag[i] and _is_prot_sim_c(&hand_cards[i], has_baron, has_stm):
                            elig_flag[i] = 0
                    while n_drop < max_d_h:
                        best_k_idx = -1; best_k_val = 1000000
                        for i in range(n_hand_c):
                            if elig_flag[i] and keep_val[i] < best_k_val:
                                best_k_val = keep_val[i]; best_k_idx = i
                        if best_k_idx < 0: break
                        elig_flag[best_k_idx] = 0; drop_idxs[n_drop] = best_k_idx; n_drop += 1

                if n_drop == 0 and forced_idx >= 0 and forced_idx < n_hand_c and (bell_brk_fl or bell_brk_st or bell_brk_bb):
                    drop_idxs[0] = forced_idx
                    n_drop = 1
                if n_drop == 0:
                    break
                if boss_k == BL_SERPENT and n_drop > 1:
                    n_drop = 1
                if forced_idx >= 0:
                    has_forced_in = 0
                    for i in range(n_drop):
                        if drop_idxs[i] == forced_idx:
                            has_forced_in = 1
                            break
                    if not has_forced_in:
                        if n_drop < 5:
                            drop_idxs[n_drop] = forced_idx
                            n_drop += 1
                        else:
                            drop_idxs[n_drop - 1] = forced_idx

                if h_burnt and disc_used == 0:
                    for i in range(n_drop):
                        played_c[i] = hand_cards[drop_idxs[i]]
                    _evaluate_hand_c(played_c, n_drop, h_ff, h_sc, h_sm, h_sp, 0, &disc_ev)
                    if sim_st.hand_present[disc_ev.top_id]:
                        burnt_copies = 0
                        if boss_k == BL_FINAL_ACORN and h_idx == 0:
                            for i in range(n_jokers):
                                play_jokers[i] = eval_jokers[acorn_perm[i]]
                                play_jokers[i].obj_idx = i
                            for i in range(n_jokers):
                                if (not play_jokers[i].debuff) and (not play_jokers[i].hidden):
                                    k = play_jokers[i].key_id
                                    if k == JK_BURNT:
                                        burnt_copies += 1
                                    elif k == JK_BLUEPRINT or k == JK_BRAINSTORM:
                                        bp_t = _resolve_bp_c(play_jokers, n_jokers, i)
                                        if bp_t >= 0 and play_jokers[bp_t].key_id == JK_BURNT:
                                            burnt_copies += 1
                        else:
                            for i in range(n_jokers):
                                if (not eval_jokers[i].debuff) and (not eval_jokers[i].hidden):
                                    k = eval_jokers[i].key_id
                                    if k == JK_BURNT or k == JK_BLUEPRINT or k == JK_BRAINSTORM:
                                        burnt_copies += 1
                        if burnt_copies < 1:
                            burnt_copies = 1
                        sim_st.hand_level[disc_ev.top_id] += burnt_copies
                        sim_st.hand_chips[disc_ev.top_id] += sim_st.hand_l_chips[disc_ev.top_id] * <double>burnt_copies
                        sim_st.hand_mult[disc_ev.top_id] += sim_st.hand_l_mult[disc_ev.top_id] * <double>burnt_copies

                for i in range(n_hand_c): drop_flag[i] = 0
                for i in range(n_drop):
                    k = drop_idxs[i]
                    drop_flag[k] = 1
                    if h_mail and mail_rank_id > 0 and (not hand_cards[k].hidden) and (not hand_cards[k].debuff) and hand_cards[k].enh != ENH_STONE and hand_cards[k].rank_id == mail_rank_id:
                        sim_st.money += 5

                if h_trading and disc_used == 0 and n_drop == 1:
                    sim_st.money += 3

                for i in range(n_jokers):
                    if eval_jokers[i].debuff or eval_jokers[i].hidden: continue
                    k = eval_jokers[i].key_id
                    if k == JK_GREEN_JOKER:
                        sim_jokers[i].mult = sim_jokers[i].mult - 1.0 if sim_jokers[i].mult >= 1.0 else 0.0
                        eval_jokers[i].mult = sim_jokers[i].mult
                    elif k == JK_RAMEN:
                        d_tmp = sim_jokers[i].Xmult_cap - 0.01 * <double>n_drop
                        sim_jokers[i].Xmult_cap = d_tmp if d_tmp >= 1.0 else 1.0
                        eval_jokers[i].Xmult_cap = sim_jokers[i].Xmult_cap
                    elif k == JK_HIT_THE_ROAD:
                        for j in range(n_drop):
                            if (not hand_cards[drop_idxs[j]].hidden) and (not hand_cards[drop_idxs[j]].debuff) and hand_cards[drop_idxs[j]].enh != ENH_STONE and hand_cards[drop_idxs[j]].rank_id == 11:
                                d_tmp = eval_jokers[i].extra_num if eval_jokers[i].has_extra_num else 0.5
                                sim_jokers[i].x_mult += d_tmp
                                eval_jokers[i].x_mult = sim_jokers[i].x_mult
                    elif k == JK_CASTLE and castle_suit_id != SUIT_NONE:
                        for j in range(n_drop):
                            if (not hand_cards[drop_idxs[j]].hidden) and _card_is_suit(&hand_cards[drop_idxs[j]], castle_suit_id, h_sm, 0):
                                sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                                eval_jokers[i].ex_chips = sim_jokers[i].ex_chips
                    elif k == JK_YORICK:
                        sim_jokers[i].yorick_discards -= n_drop
                        if sim_jokers[i].yorick_discards <= 0:
                            sim_jokers[i].x_mult += sim_jokers[i].ex_xmult
                            sim_jokers[i].yorick_discards += 23
                            eval_jokers[i].x_mult = sim_jokers[i].x_mult
                        eval_jokers[i].yorick_discards = sim_jokers[i].yorick_discards

                # Compact remaining hand & draw replacements
                j = 0
                for i in range(n_hand_c):
                    if not drop_flag[i]:
                        hand_cards[j] = hand_cards[i]
                        if forced_idx == i:
                            forced_idx = j
                        j += 1
                    elif forced_idx == i:
                        forced_idx = -1
                n_hand_c = j
                draw_n = 3 if boss_k == BL_SERPENT else n_drop
                if draw_n > n_draw - draw_idx:
                    draw_n = n_draw - draw_idx
                for i in range(draw_n):
                    if n_hand_c < 32:
                        hand_cards[n_hand_c] = draw_pile[draw_idx]
                        if boss_k == BL_MARK and _card_is_face(&hand_cards[n_hand_c], has_pareidolia, 1):
                            hand_cards[n_hand_c].hidden = 1
                        elif boss_k == BL_WHEEL and _rng_double(&rng_state) < wheel_prob:
                            hand_cards[n_hand_c].hidden = 1
                        n_hand_c += 1
                        draw_idx += 1
                if boss_k == BL_FINAL_BELL and n_hand_c > 0 and forced_idx < 0:
                    forced_idx = _rng_randrange(&rng_state, n_hand_c)
                disc_left -= 1
                disc_used += 1
                pre_scored_valid = 0

            sim_st.discards_left = disc_left
            sim_st.remaining_deck_count = n_draw - draw_idx
            if n_hand_c <= 0:
                hand_scores.append(0.0)
                continue

            if not pre_scored_valid:
                # Build masked hand for fog-of-war selection
                for i in range(n_hand_c):
                    masked_hand[i] = hand_cards[i]
                    if masked_hand[i].hidden:
                        masked_hand[i].rank_id = 0
                        masked_hand[i].suit_id = SUIT_NONE
                        masked_hand[i].base_chips = 0
                        masked_hand[i].bonus_chips = 0
                        masked_hand[i].enh = ENH_NONE
                        masked_hand[i].edition = ED_NONE
                        masked_hand[i].seal = SEAL_NONE

                # Dynamic Blueprint/Brainstorm re-order into play_jokers (keeping eval_jokers index-aligned with sim_jokers)
                if boss_k == BL_FINAL_ACORN and h_idx == 0:
                    for i in range(n_jokers):
                        play_jokers[i] = eval_jokers[acorn_perm[i]]
                        play_jokers[i].obj_idx = i
                else:
                    for i in range(n_jokers):
                        play_jokers[i] = eval_jokers[i]
                        play_jokers[i].obj_idx = i
                    if has_dyn_copier:
                        _fast_scoring_joker_order_c(&sim_st, masked_hand, n_hand_c, deck, n_deck, h_size, play_jokers, n_jokers)

                need_now = target_chips - cur_chips if target_chips > cur_chips else 0.0
                _eval_best_play_c(
                    &sim_st, masked_hand, n_hand_c, play_jokers, n_jokers,
                    primary_hand_id, repeatable_mask, forced_idx, need_now,
                    best_idxs, &best_n, &best_res, rep_idxs, &rep_n, &rep_res,
                )

            if boss_k == BL_MOUTH and h_idx == 0 and hands_avail > 1 and (not rep_res.debuffed_hand) and (cur_chips + best_res.min_score_dbl < target_chips):
                chosen_n = rep_n
                orig_res = rep_res
                for i in range(chosen_n): chosen_idxs[i] = rep_idxs[i]
            elif (
                has_card_sharp
                and h_idx == 0
                and hands_avail > 1
                and boss_k != BL_EYE
                and (not rep_res.debuffed_hand)
                and (cur_chips + best_res.expected_score < target_chips)
                and (rep_res.expected_score * 2.5 >= best_res.expected_score)
            ):
                chosen_n = rep_n
                orig_res = rep_res
                for i in range(chosen_n): chosen_idxs[i] = rep_idxs[i]
            else:
                chosen_n = best_n
                orig_res = best_res
                for i in range(chosen_n): chosen_idxs[i] = best_idxs[i]

            # The Eye & The Mouth 5-card debuffed cycle-play (dump lowest non-protected junk while preserving outs)
            if (boss_k == BL_EYE or boss_k == BL_MOUTH) and orig_res.debuffed_hand and eff_hl >= 2 and n_hand_c >= 3:
                if boss_k == BL_EYE:
                    want_p_ec = (
                        (sim_st.hand_present[HAND_PAIR] and sim_st.hand_played_this_round[HAND_PAIR] == 0)
                        or (sim_st.hand_present[HAND_TWO_PAIR] and sim_st.hand_played_this_round[HAND_TWO_PAIR] == 0)
                        or (sim_st.hand_present[HAND_THREE_KIND] and sim_st.hand_played_this_round[HAND_THREE_KIND] == 0)
                        or (sim_st.hand_present[HAND_FULL_HOUSE] and sim_st.hand_played_this_round[HAND_FULL_HOUSE] == 0)
                        or (sim_st.hand_present[HAND_FOUR_KIND] and sim_st.hand_played_this_round[HAND_FOUR_KIND] == 0)
                    )
                    want_f_ec = sim_st.hand_present[HAND_FLUSH] and sim_st.hand_played_this_round[HAND_FLUSH] == 0
                else:
                    want_p_ec = sim_st.blind_only_hand_id in (HAND_PAIR, HAND_TWO_PAIR, HAND_THREE_KIND, HAND_FULL_HOUSE, HAND_FOUR_KIND, HAND_FIVE_KIND)
                    want_f_ec = sim_st.blind_only_hand_id in (HAND_FLUSH, HAND_STRAIGHT_FLUSH, HAND_FLUSH_HOUSE, HAND_FLUSH_FIVE)
                for i in range(15): ec_rc[i] = 0
                for i in range(n_hand_c):
                    if (not masked_hand[i].hidden) and (not masked_hand[i].debuff) and masked_hand[i].enh != ENH_STONE and (2 <= masked_hand[i].rank_id <= 14):
                        ec_rc[masked_hand[i].rank_id] += 1
                ec_best_s = SUIT_NONE; ec_best_s_cnt = 0
                if want_f_ec:
                    for i in range(4):
                        ec_s_cnt = 0
                        for j in range(n_hand_c):
                            if (not masked_hand[j].hidden) and (not masked_hand[j].debuff) and _card_is_suit(&masked_hand[j], ec_suit_list[i], h_sm, 1):
                                ec_s_cnt += 1
                        if ec_s_cnt > ec_best_s_cnt:
                            ec_best_s_cnt = ec_s_cnt; ec_best_s = ec_suit_list[i]
                ec_n_free = 0; ec_n_up = 0
                for i in range(n_hand_c):
                    ec_idxs[i] = i
                    if masked_hand[i].hidden:
                        ec_prot = 0; ec_out = 0
                        ec_keys[i] = (0 if masked_hand[i].debuff else 1) << 13
                    else:
                        ec_prot = 1 if _is_prot_sim_c(&masked_hand[i], has_baron, has_stm) else 0
                        ec_out = 1 if (
                            (not masked_hand[i].debuff) and (
                                (want_p_ec and masked_hand[i].enh != ENH_STONE and (2 <= masked_hand[i].rank_id <= 14) and ec_rc[masked_hand[i].rank_id] >= 2)
                                or (want_f_ec and ec_best_s_cnt >= 3 and _card_is_suit(&masked_hand[i], ec_best_s, h_sm, 1))
                            )
                        ) else 0
                        ec_keys[i] = (ec_prot << 16) | (ec_out << 15) | (1 << 14) | ((0 if masked_hand[i].debuff else 1) << 13) | (masked_hand[i].base_chips & 8191)
                    if not ec_prot:
                        ec_n_up += 1
                        if not ec_out:
                            ec_n_free += 1
                for i in range(1, n_hand_c):
                    ec_tmp_i = ec_idxs[i]; ec_cur_k = ec_keys[i]; j = i - 1
                    while j >= 0 and ec_keys[j] > ec_cur_k:
                        ec_idxs[j + 1] = ec_idxs[j]; ec_keys[j + 1] = ec_keys[j]; j -= 1
                    ec_idxs[j + 1] = ec_tmp_i; ec_keys[j + 1] = ec_cur_k
                ec_take = (5 if ec_n_free >= 5 else ec_n_free) if ec_n_free > 0 else (5 if ec_n_up >= 5 else ec_n_up)
                if ec_take > 0:
                    chosen_n = ec_take
                    for i in range(chosen_n): chosen_idxs[i] = ec_idxs[i]

            # Safe 5-card cycle-padding on non-final hands across all eligible builds (incl. Eye, Fish, Wheel, House)
            elif (
                (not orig_res.debuffed_hand)
                and eff_hl >= 2
                and (not has_half)
                and (not has_sq)
                and (not h_bb)
                and not (has_dna and sim_st.hands_played == 0 and chosen_n == 1)
                and chosen_n <= 3
                and n_hand_c > chosen_n
                and (n_draw - draw_idx) > 0
                and boss_k != BL_TOOTH
                and boss_k != BL_HOOK
                and boss_k != BL_MOUTH
                and boss_k != BL_PSYCHIC
                and boss_k != BL_SERPENT
                and orig_res.hand_id >= HAND_THREE_KIND
                and (cur_chips + orig_res.expected_score < target_chips)
            ):
                allow_hid_pad = (boss_k == BL_FISH or boss_k == BL_WHEEL or boss_k == BL_HOUSE) and (not h_rtb)
                for i in range(5): suit_cnts[i] = 0
                for i in range(15): rk_cnts[i] = 0
                suit_ign_deb = (deb_suit_id == SUIT_NONE)
                for i in range(n_hand_c):
                    if not masked_hand[i].hidden:
                        if _card_is_suit(&masked_hand[i], SUIT_SPADES, h_sm, suit_ign_deb): suit_cnts[1] += 1
                        if _card_is_suit(&masked_hand[i], SUIT_HEARTS, h_sm, suit_ign_deb): suit_cnts[2] += 1
                        if _card_is_suit(&masked_hand[i], SUIT_CLUBS, h_sm, suit_ign_deb): suit_cnts[3] += 1
                        if _card_is_suit(&masked_hand[i], SUIT_DIAMONDS, h_sm, suit_ign_deb): suit_cnts[4] += 1
                        if masked_hand[i].enh != ENH_STONE and (2 <= masked_hand[i].rank_id <= 14):
                            rk_cnts[masked_hand[i].rank_id] += 1
                best_s_id = 1
                max_suit_c = suit_cnts[1]
                for i in range(2, 5):
                    if suit_cnts[i] > max_suit_c:
                        max_suit_c = suit_cnts[i]
                        best_s_id = i
                for i in range(n_hand_c): drop_flag[i] = 0
                for i in range(chosen_n):
                    drop_flag[chosen_idxs[i]] = 1
                    pad_idxs[i] = chosen_idxs[i]
                pad_n = chosen_n
                while pad_n < 5 and pad_n < n_hand_c and (pad_n - chosen_n) < (n_draw - draw_idx):
                    pad_best_i = -1
                    pad_best_v = 100.0
                    for i in range(n_hand_c):
                        if drop_flag[i]:
                            continue
                        if masked_hand[i].hidden and (not masked_hand[i].debuff) and (not allow_hid_pad):
                            continue
                        if (not masked_hand[i].debuff) and (
                            masked_hand[i].enh != ENH_NONE
                            or masked_hand[i].edition != ED_NONE
                            or masked_hand[i].seal != SEAL_NONE
                        ):
                            continue
                        if (not masked_hand[i].debuff) and (2 <= masked_hand[i].rank_id <= 14) and rk_cnts[masked_hand[i].rank_id] >= 2:
                            continue
                        if (not masked_hand[i].debuff) and masked_hand[i].enh != ENH_STONE:
                            if has_baron and masked_hand[i].rank_id == 13:
                                continue
                            if has_stm and masked_hand[i].rank_id == 12:
                                continue
                            if (has_photo or has_trib or has_sock) and (
                                (masked_hand[i].rank_id == 12 or masked_hand[i].rank_id == 13)
                                if (has_trib and not (has_photo or has_sock))
                                else (masked_hand[i].rank_id == 11 or masked_hand[i].rank_id == 12 or masked_hand[i].rank_id == 13)
                            ):
                                continue
                            if h_htr and disc_left > 0 and masked_hand[i].rank_id == 11:
                                continue
                        pad_cand_v = -100.0 if masked_hand[i].debuff else (-50.0 if masked_hand[i].hidden else <double>masked_hand[i].base_chips)
                        if (not masked_hand[i].hidden) and (want_big or flush_build) and max_suit_c >= 3 and _card_is_suit(&masked_hand[i], best_s_id, h_sm, suit_ign_deb):
                            pad_cand_v += 25.0
                        if pad_cand_v < pad_best_v:
                            pad_best_v = pad_cand_v
                            pad_best_i = i
                    if pad_best_i < 0 or pad_best_v >= 20.0:
                        break
                    drop_flag[pad_best_i] = 1
                    pad_idxs[pad_n] = pad_best_i
                    pad_n += 1
                if pad_n > chosen_n:
                    for i in range(pad_n):
                        played_c[i] = masked_hand[pad_idxs[i]]
                    pad_hd_n = 0
                    for i in range(n_hand_c):
                        if not drop_flag[i]:
                            held_c[pad_hd_n] = masked_hand[i]
                            pad_hd_n += 1
                    _score_hand_c(&sim_st, played_c, pad_n, held_c, pad_hd_n, play_jokers, n_jokers, NULL, &pad_res)
                    if (
                        (not pad_res.debuffed_hand)
                        and pad_res.hand_id == orig_res.hand_id
                        and pad_res.expected_score >= orig_res.expected_score
                        and ((not pad_res.resets_rtb) or orig_res.resets_rtb)
                        and ((not pad_res.resets_obelisk) or orig_res.resets_obelisk)
                    ):
                        chosen_n = pad_n
                        for i in range(chosen_n): chosen_idxs[i] = pad_idxs[i]

            # Reveal selected played cards & held cards (as in real Balatro & env.py) and compute actual score
            for i in range(n_hand_c): drop_flag[i] = 0
            for i in range(chosen_n):
                k = chosen_idxs[i]
                drop_flag[k] = 1
                played_c[i] = hand_cards[k]
                played_c[i].hidden = 0
            n_held = 0
            kf_post = -1
            for i in range(n_hand_c):
                if not drop_flag[i]:
                    if forced_idx == i:
                        kf_post = n_held
                    held_c[n_held] = hand_cards[i]
                    held_c[n_held].hidden = 0
                    n_held += 1

            # The Hook pre-score discard execution & exact discard triggers BEFORE _score_hand_c
            hook_pre_applied = 0
            if boss_k == BL_HOOK and n_held > 0:
                hook_drop = 2 if n_held >= 2 else n_held
                for d_step in range(hook_drop):
                    k = _rng_randrange(&rng_state, n_held)
                    hook_disc[d_step] = held_c[k]
                    for i in range(k, n_held - 1):
                        held_c[i] = held_c[i + 1]
                    if kf_post == k: kf_post = -1
                    elif kf_post > k: kf_post -= 1
                    n_held -= 1
                if h_mail and mail_rank_id > 0:
                    for d_step in range(hook_drop):
                        if (not hook_disc[d_step].hidden) and (not hook_disc[d_step].debuff) and hook_disc[d_step].enh != ENH_STONE and hook_disc[d_step].rank_id == mail_rank_id:
                            sim_st.money += 5
                for i in range(n_jokers):
                    if eval_jokers[i].debuff or eval_jokers[i].hidden:
                        continue
                    k = eval_jokers[i].key_id
                    if k == JK_GREEN_JOKER:
                        sim_jokers[i].mult = sim_jokers[i].mult - 1.0 if sim_jokers[i].mult >= 1.0 else 0.0
                        eval_jokers[i].mult = sim_jokers[i].mult
                    elif k == JK_RAMEN:
                        d_tmp = sim_jokers[i].Xmult_cap - 0.01 * <double>hook_drop
                        sim_jokers[i].Xmult_cap = d_tmp if d_tmp >= 1.0 else 1.0
                        eval_jokers[i].Xmult_cap = sim_jokers[i].Xmult_cap
                    elif k == JK_HIT_THE_ROAD:
                        for d_step in range(hook_drop):
                            if (not hook_disc[d_step].hidden) and (not hook_disc[d_step].debuff) and hook_disc[d_step].enh != ENH_STONE and hook_disc[d_step].rank_id == 11:
                                d_tmp = eval_jokers[i].extra_num if eval_jokers[i].has_extra_num else 0.5
                                sim_jokers[i].x_mult += d_tmp
                                eval_jokers[i].x_mult = sim_jokers[i].x_mult
                    elif k == JK_CASTLE and castle_suit_id != SUIT_NONE:
                        for d_step in range(hook_drop):
                            if (not hook_disc[d_step].hidden) and _card_is_suit(&hook_disc[d_step], castle_suit_id, h_sm, 0):
                                sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                                eval_jokers[i].ex_chips = sim_jokers[i].ex_chips
                    elif k == JK_YORICK:
                        sim_jokers[i].yorick_discards -= hook_drop
                        if sim_jokers[i].yorick_discards <= 0:
                            sim_jokers[i].x_mult += sim_jokers[i].ex_xmult
                            sim_jokers[i].yorick_discards += 23
                            eval_jokers[i].x_mult = sim_jokers[i].x_mult
                        eval_jokers[i].yorick_discards = sim_jokers[i].yorick_discards
                for p_i in range(n_jokers):
                    if play_jokers[p_i].debuff or play_jokers[p_i].hidden:
                        continue
                    k = play_jokers[p_i].key_id
                    if k == JK_GREEN_JOKER:
                        play_jokers[p_i].mult = play_jokers[p_i].mult - 1.0 if play_jokers[p_i].mult >= 1.0 else 0.0
                    elif k == JK_RAMEN:
                        d_tmp = play_jokers[p_i].Xmult_cap - 0.01 * <double>hook_drop
                        play_jokers[p_i].Xmult_cap = d_tmp if d_tmp >= 1.0 else 1.0
                    elif k == JK_HIT_THE_ROAD:
                        for d_step in range(hook_drop):
                            if (not hook_disc[d_step].hidden) and (not hook_disc[d_step].debuff) and hook_disc[d_step].enh != ENH_STONE and hook_disc[d_step].rank_id == 11:
                                d_tmp = play_jokers[p_i].extra_num if play_jokers[p_i].has_extra_num else 0.5
                                play_jokers[p_i].x_mult += d_tmp
                    elif k == JK_CASTLE and castle_suit_id != SUIT_NONE:
                        for d_step in range(hook_drop):
                            if (not hook_disc[d_step].hidden) and _card_is_suit(&hook_disc[d_step], castle_suit_id, h_sm, 0):
                                play_jokers[p_i].ex_chips += play_jokers[p_i].ex_chip_mod
                    elif k == JK_YORICK:
                        play_jokers[p_i].yorick_discards -= hook_drop
                        if play_jokers[p_i].yorick_discards <= 0:
                            play_jokers[p_i].x_mult += play_jokers[p_i].ex_xmult
                            play_jokers[p_i].yorick_discards += 23
                hook_pre_applied = 1
                if has_matador:
                    d_tmp = 0.0
                    for p_i in range(n_jokers):
                        if play_jokers[p_i].debuff or play_jokers[p_i].hidden:
                            continue
                        k = play_jokers[p_i].key_id
                        if k == JK_BLUEPRINT or k == JK_BRAINSTORM:
                            k = _resolve_bp_c(play_jokers, n_jokers, p_i)
                            if k >= 0 and play_jokers[k].key_id == JK_MATADOR:
                                d_tmp += play_jokers[k].extra_num if play_jokers[k].has_extra_num else 8.0
                        elif k == JK_MATADOR:
                            d_tmp += play_jokers[p_i].extra_num if play_jokers[p_i].has_extra_num else 8.0
                    sim_st.money += <int>floor(d_tmp + 0.5) if d_tmp >= 0 else -<int>floor(-d_tmp + 0.5)

            if hook_pre_applied:
                prev_dis = sim_st.blind_disabled; prev_eff = sim_st.effective_blind_active
                sim_st.blind_disabled = 1; sim_st.effective_blind_active = 0
                _score_hand_c(&sim_st, played_c, chosen_n, held_c, n_held, play_jokers, n_jokers, NULL, &chosen_res)
                sim_st.blind_disabled = prev_dis; sim_st.effective_blind_active = prev_eff
            else:
                _score_hand_c(&sim_st, played_c, chosen_n, held_c, n_held, play_jokers, n_jokers, NULL, &chosen_res)
            if chosen_res.min_score_dbl < chosen_res.max_score_dbl - 1e-6:
                hand_sc = _sample_rollout_score_c(&sim_st, play_jokers, n_jokers, played_c, chosen_n, &chosen_res, &score_rng, h_sm)
            else:
                hand_sc = chosen_res.expected_score
            hand_scores.append(hand_sc)
            cur_chips += hand_sc

            # Sequential Joker, Hand, Money & Blind state updates
            sim_st.money += <int>floor(chosen_res.expected_dollars + 0.5) if chosen_res.expected_dollars >= 0 else -<int>floor(-chosen_res.expected_dollars + 0.5)
            sim_st.hands_played += 1
            sim_st.total_hands_played += 1

            if not chosen_res.debuffed_hand:
                if sim_st.hand_present[chosen_res.hand_id]:
                    sim_st.hand_played[chosen_res.hand_id] += 1
                    sim_st.hand_played_this_round[chosen_res.hand_id] += 1
                if boss_k == BL_MOUTH and sim_st.blind_only_hand_id < 0:
                    sim_st.blind_only_hand_id = chosen_res.hand_id
                if boss_k == BL_ARM and sim_st.hand_present[chosen_res.hand_id] and sim_st.hand_level[chosen_res.hand_id] > 1:
                    sim_st.hand_level[chosen_res.hand_id] -= 1
                    sim_st.hand_chips[chosen_res.hand_id] -= sim_st.hand_l_chips[chosen_res.hand_id]
                    if sim_st.hand_chips[chosen_res.hand_id] < 0.0: sim_st.hand_chips[chosen_res.hand_id] = 0.0
                    sim_st.hand_mult[chosen_res.hand_id] -= sim_st.hand_l_mult[chosen_res.hand_id]
                    if sim_st.hand_mult[chosen_res.hand_id] < 1.0: sim_st.hand_mult[chosen_res.hand_id] = 1.0

                midas_before_vamp = 0
                for d_step in range(n_jokers):
                    if play_jokers[d_step].debuff or play_jokers[d_step].hidden:
                        continue
                    if play_jokers[d_step].key_id == JK_MIDAS_MASK:
                        midas_before_vamp = 1
                    elif play_jokers[d_step].key_id == JK_VAMPIRE:
                        break
                vamp_cnt = 0
                for d_step in range(chosen_n):
                    if ((chosen_res.scoring_mask >> d_step) & 1ULL) and (not played_c[d_step].debuff) and (
                        played_c[d_step].enh != ENH_NONE
                        or (midas_before_vamp and _card_is_face(&played_c[d_step], h_par, 0))
                    ):
                        vamp_cnt += 1
                wee_trigs = 0
                w_chad = 0; w_sock = 0; w_hack = 0; w_dusk = 0; w_selz = 0
                for d_step in range(n_jokers):
                    if play_jokers[d_step].debuff or play_jokers[d_step].hidden:
                        continue
                    w_eff_i = d_step
                    k = play_jokers[d_step].key_id
                    if k == JK_BLUEPRINT or k == JK_BRAINSTORM:
                        w_eff_i = _resolve_bp_c(play_jokers, n_jokers, d_step)
                        if w_eff_i < 0:
                            continue
                        k = play_jokers[w_eff_i].key_id
                    if k == JK_HANGING_CHAD:
                        w_chad += <int>play_jokers[w_eff_i].extra_num if (play_jokers[w_eff_i].has_extra_num and play_jokers[w_eff_i].extra_num != 0.0) else 2
                    elif k == JK_SOCK_AND_BUSKIN:
                        w_sock += <int>play_jokers[w_eff_i].extra_num if (play_jokers[w_eff_i].has_extra_num and play_jokers[w_eff_i].extra_num != 0.0) else 1
                    elif k == JK_HACK:
                        w_hack += <int>play_jokers[w_eff_i].extra_num if (play_jokers[w_eff_i].has_extra_num and play_jokers[w_eff_i].extra_num != 0.0) else 1
                    elif k == JK_DUSK and eff_hl <= 1:
                        w_dusk += <int>play_jokers[w_eff_i].extra_num if (play_jokers[w_eff_i].has_extra_num and play_jokers[w_eff_i].extra_num != 0.0) else 1
                    elif k == JK_SELZER and ((not play_jokers[w_eff_i].has_extra_num) or (<int>play_jokers[w_eff_i].extra_num) > 0):
                        w_selz += 1
                sc_pos = 0
                for d_step in range(chosen_n):
                    if (chosen_res.scoring_mask >> d_step) & 1ULL:
                        if (not played_c[d_step].debuff) and played_c[d_step].enh != ENH_STONE and played_c[d_step].rank_id == 2:
                            w_reps = 1 + (1 if played_c[d_step].seal == SEAL_RED else 0) + (w_chad if sc_pos == 0 else 0) + w_dusk + w_selz + w_hack
                            if w_sock > 0 and _card_is_face(&played_c[d_step], h_par, 0):
                                w_reps += w_sock
                            wee_trigs += w_reps
                        sc_pos += 1
                dna_copies = 0
                if sim_st.hands_played == 1 and chosen_n == 1:
                    for d_step in range(n_jokers):
                        if (not play_jokers[d_step].debuff) and (not play_jokers[d_step].hidden):
                            if play_jokers[d_step].key_id == JK_DNA:
                                dna_copies += 1
                            elif play_jokers[d_step].key_id == JK_BLUEPRINT or play_jokers[d_step].key_id == JK_BRAINSTORM:
                                bp_t = _resolve_bp_c(play_jokers, n_jokers, d_step)
                                if bp_t >= 0 and play_jokers[bp_t].key_id == JK_DNA:
                                    dna_copies += 1
                vamp_done = 0
                for i in range(n_jokers):
                    if eval_jokers[i].debuff or eval_jokers[i].hidden:
                        continue
                    k = eval_jokers[i].key_id
                    if k == JK_GREEN_JOKER:
                        sim_jokers[i].mult += sim_jokers[i].ex_hand_add
                    elif k == JK_RIDE_THE_BUS:
                        sim_jokers[i].mult = 0.0 if chosen_res.resets_rtb else (sim_jokers[i].mult + (sim_jokers[i].extra_num if sim_jokers[i].has_extra_num else 1.0))
                    elif k == JK_OBELISK:
                        if chosen_res.resets_obelisk:
                            sim_jokers[i].x_mult = 1.0
                        else:
                            sim_jokers[i].x_mult += (sim_jokers[i].extra_num if sim_jokers[i].has_extra_num else 0.2)
                    elif k == JK_TROUSERS and chosen_res.hand_id in (HAND_TWO_PAIR, HAND_FULL_HOUSE):
                        sim_jokers[i].mult += (sim_jokers[i].extra_num if sim_jokers[i].has_extra_num else 2.0)
                    elif k == JK_SQUARE and chosen_n == 4:
                        sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                    elif k == JK_RUNNER and chosen_res.hand_id in (HAND_STRAIGHT, HAND_STRAIGHT_FLUSH):
                        sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                    elif k == JK_WEE:
                        if wee_trigs > 0:
                            sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod * <double>wee_trigs
                    elif k == JK_VAMPIRE:
                        if (not vamp_done) and vamp_cnt > 0:
                            sim_jokers[i].x_mult += (sim_jokers[i].extra_num if sim_jokers[i].has_extra_num else 0.1) * <double>vamp_cnt
                            vamp_done = 1
                    elif k == JK_HOLOGRAM and dna_copies > 0:
                        sim_jokers[i].x_mult += (sim_jokers[i].extra_num if (sim_jokers[i].has_extra_num and sim_jokers[i].extra_num > 0.0) else 0.25) * <double>dna_copies
                    elif k == JK_ICE_CREAM:
                        sim_jokers[i].ex_chips -= sim_jokers[i].ex_chip_mod
                        if sim_jokers[i].ex_chips <= 0.0:
                            sim_jokers[i].ex_chips = 0.0
                            sim_jokers[i].debuff = 1
                    elif k == JK_SELZER:
                        if sim_jokers[i].has_extra_num:
                            sim_jokers[i].extra_num -= 1.0
                            if sim_jokers[i].extra_num <= 0.0:
                                sim_jokers[i].extra_num = 0.0
                                sim_jokers[i].debuff = 1
                    elif k == JK_LOYALTY_CARD and sim_jokers[i].loyalty_remaining >= 0:
                        sim_jokers[i].loyalty_remaining -= 1
                        if sim_jokers[i].loyalty_remaining < 0:
                            sim_jokers[i].loyalty_remaining = sim_jokers[i].ex_every if sim_jokers[i].ex_every > 0 else 5

            # Compact remaining hand after play (syncing directly from post-Hook held_c if Hook fired)
            if hook_pre_applied:
                for i in range(n_held):
                    hand_cards[i] = held_c[i]
                n_hand_c = n_held
                forced_idx = kf_post
            else:
                j = 0
                for i in range(n_hand_c):
                    if not drop_flag[i]:
                        hand_cards[j] = hand_cards[i]
                        if forced_idx == i:
                            forced_idx = j
                        j += 1
                    elif forced_idx == i:
                        forced_idx = -1
                n_hand_c = j

            # DNA adds copy to hand on first hand (AFTER Hook so Hook never discards DNA's copy)
            if sim_st.hands_played == 1 and chosen_n == 1:
                for i in range(n_jokers):
                    if (not play_jokers[i].debuff) and (not play_jokers[i].hidden):
                        k = play_jokers[i].key_id
                        if k == JK_DNA or ((k == JK_BLUEPRINT or k == JK_BRAINSTORM) and _resolve_bp_c(play_jokers, n_jokers, i) >= 0 and play_jokers[_resolve_bp_c(play_jokers, n_jokers, i)].key_id == JK_DNA):
                            if n_hand_c < 32:
                                hand_cards[n_hand_c] = played_c[0]
                                n_hand_c += 1

            # Refill hand
            ref_n = 3 if boss_k == BL_SERPENT else (h_size - n_hand_c if h_size > n_hand_c else 0)
            if ref_n > n_draw - draw_idx:
                ref_n = n_draw - draw_idx
            for i in range(ref_n):
                if n_hand_c < 32:
                    hand_cards[n_hand_c] = draw_pile[draw_idx]
                    if boss_k == BL_FISH:
                        hand_cards[n_hand_c].hidden = 1
                    elif boss_k == BL_MARK and _card_is_face(&hand_cards[n_hand_c], has_pareidolia, 1):
                        hand_cards[n_hand_c].hidden = 1
                    elif boss_k == BL_WHEEL and _rng_double(&rng_state) < wheel_prob:
                        hand_cards[n_hand_c].hidden = 1
                    n_hand_c += 1
                    draw_idx += 1

            if boss_k == BL_FINAL_BELL and n_hand_c > 0 and forced_idx < 0:
                forced_idx = _rng_randrange(&rng_state, n_hand_c)

        trajectories.append(hand_scores)

    return trajectories, hands_avail


# ==============================================================================
# C Rollout Acceleration Engine (Layer 3 Whole-Blind CRN Follow-Up)
# ==============================================================================
DEF MAX_ROLL_CARDS = 32
DEF MAX_ROLL_CANDS = 192


cdef inline double _c_joker_xmult_val(const JokerC* j) noexcept nogil:
    if j.key_id == JK_RAMEN and j.has_Xmult_cap:
        return j.Xmult_cap
    return j.x_mult


cdef inline bint _c_is_mult_joker(const JokerC* j, bint copyable_only) noexcept nogil:
    if (not copyable_only) and j.edition == ED_HOLO:
        return 1
    if j.mult > 0.0 or j.t_mult > 0.0:
        return 1
    if 0 < j.key_id < 152 and _MULT_JOKER_TBL[j.key_id]:
        return 1
    return 0


cdef inline bint _c_is_xmult_joker(const JokerC* j, bint has_baseball, bint copyable_only) noexcept nogil:
    if (not copyable_only) and j.edition == ED_POLY:
        return 1
    if (not copyable_only) and has_baseball and j.rarity == 2 and (not j.hidden):
        return 1
    if _c_joker_xmult_val(j) > 1.0 or j.caino_xmult > 1.0:
        return 1
    if 0 < j.key_id < 152 and _XMULT_JOKER_TBL[j.key_id]:
        return 1
    return 0


cdef inline int _c_affine_tier(const JokerC* j, bint has_baseball, bint copyable_only) noexcept nogil:
    if j.hidden:
        return 2
    if j.key_id == JK_BRAINSTORM:
        return 0
    if j.key_id == JK_BLUEPRINT:
        return 4
    cdef bint c_m = (0 < j.key_id < 152 and _CARD_MULT_TBL[j.key_id])
    cdef bint c_x = (0 < j.key_id < 152 and _CARD_HELD_XMULT_TBL[j.key_id])
    cdef bint is_m = _c_is_mult_joker(j, copyable_only)
    cdef bint is_x = _c_is_xmult_joker(j, has_baseball, copyable_only)
    if (c_m and is_x) or (is_m and is_x) or (c_x and is_m):
        return 4
    if c_x:
        return 6
    if is_x:
        return 5
    if c_m:
        return 1
    if is_m:
        return 3
    return 2


cdef inline double _c_est_add_mult(const JokerC* j, const StateC* st, int n_jokers, bint copyable_only) noexcept nogil:
    cdef double m = j.mult if j.mult != 0.0 else (j.t_mult if j.t_mult != 0.0 else j.ex_mult)
    cdef double dol, ex_v
    cdef int i, max_p = 0, deck_n
    if j.key_id == JK_ABSTRACT:
        ex_v = j.extra_num if (not j.extra_is_dict and j.has_extra_num and j.extra_num != 0.0) else 3.0
        m += ex_v * <double>n_jokers
    elif j.key_id == JK_FORTUNE_TELLER:
        if <double>st.tarots_used > m:
            m = <double>st.tarots_used
    elif j.key_id == JK_SUPERNOVA:
        for i in range(12):
            if st.hand_present[i] and st.hand_played[i] > max_p:
                max_p = st.hand_played[i]
        if <double>(max_p + 1) > m:
            m = <double>(max_p + 1)
    elif j.key_id == JK_BOOTSTRAPS:
        dol = j.ex_dollars if j.ex_dollars != 0.0 else 5.0
        if st.money >= 0:
            m = j.ex_mult * <double>(st.money // <int>dol)
        else:
            m = 0.0
    elif j.key_id == JK_EROSION:
        deck_n = st.full_deck_count if st.full_deck_count > 0 else st.starting_deck_size
        ex_v = j.extra_num if (not j.extra_is_dict and j.has_extra_num and j.extra_num != 0.0) else 4.0
        m = ex_v * <double>(st.starting_deck_size - deck_n if st.starting_deck_size > deck_n else 0)
    elif j.key_id == JK_MISPRINT:
        m = 0.5 * (j.ex_min + j.ex_max)
    if (not copyable_only) and j.edition == ED_HOLO:
        m += 10.0
    return m


cdef double _c_est_joker_xmult(
    const JokerC* j,
    const StateC* st,
    const JokerC* jokers,
    int n_jokers,
    bint has_baseball,
    bint copyable_only,
) noexcept nogil:
    cdef double xm = _c_joker_xmult_val(j)
    if j.caino_xmult > xm:
        xm = j.caino_xmult
    if xm < 1.0:
        xm = 1.0
    cdef int every, at_create, rem, unc_partners = 0, i, stencil_slots = 0, enh_cnt
    cdef double l_xm, bb_v, st_tally, xm_tb
    if j.key_id == JK_LOYALTY_CARD:
        l_xm = j.ex_xmult if j.ex_xmult != 0.0 else 4.0
        if j.loyalty_remaining >= 0:
            xm = l_xm if j.loyalty_remaining == 0 else 1.0
        else:
            every = j.ex_every if j.ex_every > 0 else 5
            at_create = j.hands_at_create
            rem = _py_mod(every - 1 - (st.total_hands_played - at_create), every + 1)
            xm = l_xm if rem == every else 1.0
    elif j.key_id == JK_BASEBALL:
        for i in range(n_jokers):
            if (not jokers[i].hidden) and (&jokers[i] != j) and jokers[i].rarity == 2:
                unc_partners += 1
        if unc_partners > 0:
            bb_v = j.extra_num if (not j.extra_is_dict and j.has_extra_num and j.extra_num != 0.0) else 1.5
            xm = pow(bb_v, <double>unc_partners) if pow(bb_v, <double>unc_partners) > xm else xm
    else:
        if j.ex_xmult > xm:
            xm = j.ex_xmult
        if (not j.extra_is_dict) and j.has_extra_num and (0 < j.key_id < 152 and _XMULT_JOKER_TBL[j.key_id]) and j.extra_num > 1.0:
            if j.extra_num > xm:
                xm = j.extra_num
        if j.key_id == JK_DUO and xm <= 1.0: xm = 2.0
        elif j.key_id == JK_TRIO and xm <= 1.0: xm = 3.0
        elif j.key_id == JK_FAMILY and xm <= 1.0: xm = 4.0
        elif j.key_id == JK_ORDER and xm <= 1.0: xm = 3.0
        elif j.key_id == JK_TRIBE and xm <= 1.0: xm = 2.0
        elif j.key_id == JK_SEEING_DOUBLE and xm <= 1.0: xm = 2.0
        elif j.key_id == JK_CAVENDISH and xm <= 1.0: xm = 3.0
        elif j.key_id == JK_CARD_SHARP and xm <= 1.0: xm = 3.0
        elif j.key_id == JK_BLACKBOARD and xm <= 1.0: xm = 3.0
        elif j.key_id == JK_FLOWER_POT and xm <= 1.0: xm = 3.0
        if j.key_id == JK_STEEL_JOKER:
            st_tally = <double>st.steel_tally if st.has_full_deck else (j.steel_tally if j.has_steel_tally else 0.0)
            if 1.0 + 0.2 * st_tally > xm:
                xm = 1.0 + 0.2 * st_tally
        elif j.key_id == JK_DRIVERS_LICENSE:
            enh_cnt = st.enhanced_tally if st.has_full_deck else (j.driver_tally if j.has_driver_tally else 0)
            xm = 3.0 if enh_cnt >= 16 else 1.0
        elif j.key_id == JK_STENCIL:
            stencil_slots = st.joker_slots - n_jokers
            for i in range(n_jokers):
                if (not jokers[i].hidden) and jokers[i].key_id == JK_STENCIL:
                    stencil_slots += 1
            if stencil_slots > 1 and <double>stencil_slots > xm:
                xm = <double>stencil_slots
        elif j.key_id == JK_THROWBACK:
            xm_tb = 1.0 + 0.25 * <double>st.skips
            if xm_tb > xm:
                xm = xm_tb
    if not copyable_only:
        if j.edition == ED_POLY:
            xm *= 1.5
        if has_baseball and j.rarity == 2 and (not j.hidden):
            xm *= 1.5
    return xm


cdef void _fast_scoring_joker_order_c(
    const StateC* st,
    const CardC* hand,
    int n_hand,
    const CardC* deck_cards,
    int n_deck_cards,
    int hand_size,
    JokerC* jokers,
    int n_jokers,
) noexcept nogil:
    if n_jokers <= 1:
        if n_jokers == 1:
            jokers[0].obj_idx = 0
        return
    cdef int i, k, n_fixed = 0, n_copiers = 0, n_compat = 0
    cdef bint any_hid = 0, has_baseball = 0, pareidolia = 0
    for i in range(n_jokers):
        if jokers[i].hidden:
            any_hid = 1
            break
        if (not jokers[i].debuff):
            if jokers[i].key_id == JK_BASEBALL:
                has_baseball = 1
            elif jokers[i].key_id == JK_PAREIDOLIA:
                pareidolia = 1
    if any_hid:
        for i in range(n_jokers):
            jokers[i].obj_idx = i
        return

    cdef int fixed_idxs[MAX_STACK_JOKERS]
    cdef int fixed_tiers[MAX_STACK_JOKERS]
    cdef int copiers_idxs[MAX_STACK_JOKERS]
    cdef int compat_idxs[MAX_STACK_JOKERS]
    cdef int j_i, tmp_idx, tmp_tr

    for i in range(n_jokers):
        k = jokers[i].key_id
        if jokers[i].debuff or jokers[i].hidden or (k != JK_BLUEPRINT and k != JK_BRAINSTORM):
            fixed_idxs[n_fixed] = i
            fixed_tiers[n_fixed] = _c_affine_tier(&jokers[i], has_baseball, 0)
            n_fixed += 1
        else:
            copiers_idxs[n_copiers] = i
            n_copiers += 1

    # Stable insertion sort of fixed_idxs by tier
    for i in range(1, n_fixed):
        tmp_idx = fixed_idxs[i]
        tmp_tr = fixed_tiers[i]
        j_i = i - 1
        while j_i >= 0 and fixed_tiers[j_i] > tmp_tr:
            fixed_idxs[j_i + 1] = fixed_idxs[j_i]
            fixed_tiers[j_i + 1] = fixed_tiers[j_i]
            j_i -= 1
        fixed_idxs[j_i + 1] = tmp_idx
        fixed_tiers[j_i + 1] = tmp_tr

    cdef JokerC out_j[MAX_STACK_JOKERS]
    cdef int out_n = 0

    if n_copiers == 0:
        for i in range(n_fixed):
            out_j[i] = jokers[fixed_idxs[i]]
            out_j[i].obj_idx = i
        for i in range(n_fixed):
            jokers[i] = out_j[i]
        return

    for i in range(n_fixed):
        k = fixed_idxs[i]
        if (not jokers[k].debuff) and (not jokers[k].hidden) and jokers[k].bp_compat:
            compat_idxs[n_compat] = k
            n_compat += 1

    if n_compat == 0:
        for i in range(n_fixed):
            out_j[out_n] = jokers[fixed_idxs[i]]; out_n += 1
        for i in range(n_copiers):
            out_j[out_n] = jokers[copiers_idxs[i]]; out_n += 1
        for i in range(out_n):
            out_j[i].obj_idx = i
            jokers[i] = out_j[i]
        return

    cdef bint smeared = 0
    for i in range(n_jokers):
        if (not jokers[i].debuff) and (not jokers[i].hidden) and jokers[i].key_id == JK_SMEARED:
            smeared = 1
            break

    cdef bint is_mark = st.effective_blind_active and st.blind_key_id == BL_MARK
    cdef int n_vis_hand = 0
    for i in range(n_hand):
        if not hand[i].hidden:
            n_vis_hand += 1

    cdef const CardC* chk_cards = hand
    cdef int n_chk = n_hand
    cdef bint in_hand_mode = 1
    cdef int h_sz = hand_size
    if h_sz < 1: h_sz = 8
    elif h_sz > 12: h_sz = 12
    cdef double scale = 1.0
    if n_vis_hand == 0 and not (n_hand > 0 and is_mark):
        in_hand_mode = 0
        if deck_cards != NULL and n_deck_cards > 0:
            chk_cards = deck_cards
            n_chk = n_deck_cards
            scale = <double>h_sz / <double>n_chk
        else:
            n_chk = 0
            scale = 1.0

    cdef int face_cnt = 0, kq_cnt = 0, king_cnt = 0, queen_cnt = 0, steel_cnt = 0, glass_cnt = 0, poly_cnt = 0
    cdef int low25_cnt = 0, low25_x_cnt = 0, hearts_cnt = 0, clubs_cnt = 0, spades_cnt = 0, diamonds_cnt = 0
    cdef int anc_cnt = 0, idol_cnt = 0, gold_blue_cnt = 0, mult_c_cnt = 0, holo_c_cnt = 0
    cdef int aces_cnt = 0, fib_cnt = 0, even_cnt = 0, rk4_10_cnt = 0
    cdef double rf_min_chips = 999.0
    for i in range(n_chk):
        if chk_cards[i].debuff:
            continue
        if chk_cards[i].hidden:
            if is_mark:
                face_cnt += 1
            continue
        if _card_is_face(&chk_cards[i], pareidolia, 0):
            face_cnt += 1
        if chk_cards[i].enh != ENH_STONE:
            if chk_cards[i].rank_id == 12 or chk_cards[i].rank_id == 13:
                kq_cnt += 1
            if chk_cards[i].rank_id == 13:
                king_cnt += 1
            elif chk_cards[i].rank_id == 12:
                queen_cnt += 1
            if chk_cards[i].rank_id == 14:
                aces_cnt += 1
            if chk_cards[i].rank_id == 14 or chk_cards[i].rank_id == 2 or chk_cards[i].rank_id == 3 or chk_cards[i].rank_id == 5 or chk_cards[i].rank_id == 8:
                fib_cnt += 1
            if 2 <= chk_cards[i].rank_id <= 10 and (chk_cards[i].rank_id & 1) == 0:
                even_cnt += 1
            if chk_cards[i].rank_id == 4 or chk_cards[i].rank_id == 10:
                rk4_10_cnt += 1
            if <double>chk_cards[i].base_chips < rf_min_chips:
                rf_min_chips = <double>chk_cards[i].base_chips
            if 2 <= chk_cards[i].rank_id <= 5:
                low25_cnt += 1
                if chk_cards[i].enh == ENH_GLASS or chk_cards[i].edition == ED_POLY:
                    low25_x_cnt += 1
            if st.idol_rank_id > 0 and st.idol_suit_id > 0 and chk_cards[i].rank_id == st.idol_rank_id and _card_is_suit(&chk_cards[i], st.idol_suit_id, smeared, 1):
                idol_cnt += 1
        if chk_cards[i].enh == ENH_STEEL:
            steel_cnt += 1
        if chk_cards[i].enh == ENH_GLASS:
            glass_cnt += 1
        if chk_cards[i].enh == ENH_MULT:
            mult_c_cnt += 1
        if chk_cards[i].edition == ED_POLY:
            poly_cnt += 1
        elif chk_cards[i].edition == ED_HOLO:
            holo_c_cnt += 1
        if chk_cards[i].enh == ENH_GOLD or chk_cards[i].seal == SEAL_BLUE:
            gold_blue_cnt += 1
        if _card_is_suit(&chk_cards[i], SUIT_HEARTS, smeared, 1):
            hearts_cnt += 1
        if _card_is_suit(&chk_cards[i], SUIT_CLUBS, smeared, 1):
            clubs_cnt += 1
        if _card_is_suit(&chk_cards[i], SUIT_SPADES, smeared, 1):
            spades_cnt += 1
        if _card_is_suit(&chk_cards[i], SUIT_DIAMONDS, smeared, 1):
            diamonds_cnt += 1
        if st.ancient_suit_id > 0 and _card_is_suit(&chk_cards[i], st.ancient_suit_id, smeared, 1):
            anc_cnt += 1

    cdef double exp_faces = <double>face_cnt * scale
    if exp_faces > 5.0: exp_faces = 5.0
    cdef double exp_kq = <double>kq_cnt * scale
    if exp_kq > 5.0: exp_kq = 5.0
    cdef double exp_kings = <double>king_cnt * scale
    if exp_kings > 6.0: exp_kings = 6.0
    cdef double exp_queens = <double>queen_cnt * scale
    if exp_queens > 6.0: exp_queens = 6.0
    cdef double exp_steel = <double>steel_cnt * scale
    if exp_steel > 6.0: exp_steel = 6.0
    cdef double exp_glass = <double>glass_cnt * scale
    if exp_glass > 5.0: exp_glass = 5.0
    cdef double exp_poly = <double>poly_cnt * scale
    if exp_poly > 5.0: exp_poly = 5.0
    cdef double exp_hearts = <double>hearts_cnt * scale
    if exp_hearts > 5.0: exp_hearts = 5.0
    cdef double exp_clubs = <double>clubs_cnt * scale
    if exp_clubs > 5.0: exp_clubs = 5.0
    cdef double exp_diamonds = <double>diamonds_cnt * scale
    if exp_diamonds > 5.0: exp_diamonds = 5.0
    cdef double exp_spades = <double>spades_cnt * scale
    if exp_spades > 5.0: exp_spades = 5.0
    cdef double exp_anc = (<double>anc_cnt * scale) if st.ancient_suit_id > 0 else (0.25 * <double>n_chk * scale)
    if exp_anc > 5.0: exp_anc = 5.0
    cdef double exp_id = <double>idol_cnt * scale
    if exp_id > 3.0: exp_id = 3.0
    cdef double exp_low25_x = <double>low25_x_cnt * scale
    if exp_low25_x > 4.0: exp_low25_x = 4.0

    cdef int n_chad = 0, n_sock = 0, n_mime = 0, n_dusk = 0, n_selzer = 0
    cdef int n_photo = 0, n_trib = 0, n_baron = 0, n_blood = 0, n_anc = 0, n_idol = 0, n_hack = 0
    for i in range(n_fixed):
        tmp_idx = fixed_idxs[i]
        if jokers[tmp_idx].debuff or jokers[tmp_idx].hidden:
            continue
        k = jokers[tmp_idx].key_id
        if k == JK_HANGING_CHAD: n_chad += 1
        elif k == JK_SOCK_AND_BUSKIN: n_sock += 1
        elif k == JK_MIME: n_mime += 1
        elif k == JK_DUSK and st.hands_left <= 1: n_dusk += 1
        elif k == JK_SELZER and ((not jokers[tmp_idx].has_extra_num) or jokers[tmp_idx].extra_num > 0.0): n_selzer += 1
        elif k == JK_PHOTOGRAPH: n_photo += 1
        elif k == JK_TRIBOULET: n_trib += 1
        elif k == JK_BARON: n_baron += 1
        elif k == JK_BLOODSTONE: n_blood += 1
        elif k == JK_ANCIENT: n_anc += 1
        elif k == JK_IDOL: n_idol += 1
        elif k == JK_HACK: n_hack += 1

    cdef int chad_extra = 2 * n_chad
    cdef int sock_extra = n_sock
    cdef int dusk_extra = n_dusk
    cdef int selzer_extra = n_selzer
    cdef int mime_extra = n_mime

    cdef bint sharp_dead = st.effective_blind_active and (st.blind_key_id == BL_EYE or st.blind_key_id == BL_NEEDLE)
    cdef bint active_sharp = 0
    cdef double est_base_mult_bs = 4.0
    for i in range(12):
        if st.hand_present[i]:
            if (not sharp_dead) and st.hand_played_this_round[i] >= 1:
                active_sharp = 1
            if st.hand_played[i] >= 3 and st.hand_mult[i] > est_base_mult_bs:
                est_base_mult_bs = st.hand_mult[i]

    cdef double p_bs = (st.probabilities_normal if st.probabilities_normal != 0.0 else 1.0) / 2.0
    if p_bs > 1.0: p_bs = 1.0

    # Precompute _played_retrig_xm
    cdef double pr_xm = (pow(2.0, <double>n_photo) if face_cnt > 0 else 1.0)
    cdef double tmp_exp = (2.0 if exp_kq > 2.0 else exp_kq) * <double>n_trib
    if tmp_exp > 4.0: tmp_exp = 4.0
    pr_xm *= pow(2.0, tmp_exp)
    pr_xm *= pow(2.0, 2.0 if exp_glass > 2.0 else exp_glass) * pow(1.5, 2.0 if exp_poly > 2.0 else exp_poly)
    if n_blood > 0 and hearts_cnt > 0:
        tmp_exp = exp_hearts * <double>n_blood
        if tmp_exp > 4.0: tmp_exp = 4.0
        pr_xm *= pow(1.0 + 0.5 * p_bs, tmp_exp)
    if n_anc > 0 and exp_anc > 0.05:
        tmp_exp = exp_anc * <double>n_anc
        if tmp_exp > 4.0: tmp_exp = 4.0
        pr_xm *= pow(1.5, tmp_exp)
    if pr_xm > 64.0: pr_xm = 64.0

    cdef double tier_c, xm_c, eff_xm, mult_c, played_kq, kq_trigs, c1_xm, s_xm, m_pow
    cdef double p_f_tmp, p_kq_tmp, k_held_b, s3_add_m, s4_add_m, s3_xm, s4_xm, b_enter5, retrig_all_s3, tmp_f_v
    cdef double played_face_est, played_fib_est, played_even_est, played_ace_est, played_wt_est, rf_val_c, g_tr3, po_tr3
    cdef int f_retrig, ed_a, ed_b, cp_swap
    cdef bint any_poly_bp, is_add_no_bs
    cdef double best_tier = -1e18, best_xm = -1e18, best_mv = -1e18
    cdef int best_tgt = compat_idxs[0], jk_c

    for i in range(n_compat):
        tmp_idx = compat_idxs[i]
        jk_c = jokers[tmp_idx].key_id
        tier_c = <double>_c_affine_tier(&jokers[tmp_idx], has_baseball, 1)
        xm_c = _c_est_joker_xmult(&jokers[tmp_idx], st, jokers, n_jokers, has_baseball, 1)
        eff_xm = xm_c
        if jk_c == JK_CARD_SHARP:
            eff_xm = (xm_c if xm_c > 3.0 else 3.0) if active_sharp else 1.0
            tier_c = 5.0 if active_sharp else 2.0
        elif jk_c == JK_ACROBAT:
            eff_xm = (xm_c if xm_c > 3.0 else 3.0) if st.hands_left <= 1 else 1.0
            tier_c = 5.0 if st.hands_left <= 1 else 2.0
        elif jk_c == JK_DUSK:
            if st.hands_left <= 1:
                eff_xm = pr_xm
                tier_c = 5.0 if eff_xm > 1.05 else 3.2
            else:
                eff_xm = 1.0
                tier_c = 2.0
        elif jk_c == JK_SELZER:
            if (not jokers[tmp_idx].has_extra_num) or jokers[tmp_idx].extra_num > 0.0:
                eff_xm = pr_xm
                tier_c = 5.0 if eff_xm > 1.05 else 3.2
            else:
                eff_xm = 1.0
                tier_c = 2.0
        elif jk_c == JK_TRIBOULET:
            if kq_cnt > 0:
                played_kq = (3.0 if kq_cnt > 3 else <double>kq_cnt) if in_hand_mode else (2.5 if exp_kq * 0.75 > 2.5 else exp_kq * 0.75)
                kq_trigs = played_kq * <double>(1 + sock_extra + dusk_extra + selzer_extra) + (<double>chad_extra if played_kq >= 0.75 else 0.0)
                if kq_trigs > 6.0: kq_trigs = 6.0
                eff_xm = pow(2.0, kq_trigs)
                tier_c = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier_c = 2.0
        elif jk_c == JK_PHOTOGRAPH:
            if face_cnt > 0:
                p_f_tmp = 1.0 if in_hand_mode else (1.0 if exp_faces / 1.5 > 1.0 else exp_faces / 1.5)
                f_retrig = 1 + chad_extra + sock_extra + dusk_extra + selzer_extra
                if f_retrig > 5: f_retrig = 5
                eff_xm = 1.0 + p_f_tmp * (pow(2.0, <double>f_retrig) - 1.0)
                tier_c = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier_c = 2.0
        elif jk_c == JK_BARON:
            if king_cnt > 0:
                k_held_b = (6.0 if king_cnt > 6 else <double>king_cnt) if in_hand_mode else exp_kings
                eff_xm = pow(1.5, k_held_b * <double>(1 + mime_extra))
                tier_c = 5.0 if eff_xm > 1.05 else 1.5
            else:
                eff_xm = 1.0
                tier_c = 1.5
        elif jk_c == JK_BLOODSTONE:
            if hearts_cnt > 0:
                tmp_exp = exp_hearts * <double>(1 + dusk_extra + selzer_extra) + (<double>chad_extra if exp_hearts >= 0.75 else 0.0)
                if tmp_exp > 8.0: tmp_exp = 8.0
                eff_xm = pow(1.0 + 0.5 * p_bs, tmp_exp)
                tier_c = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier_c = 2.0
        elif jk_c == JK_ANCIENT:
            if exp_anc > 0.05:
                tmp_exp = exp_anc * <double>(1 + dusk_extra + selzer_extra) + (<double>chad_extra if exp_anc >= 0.75 else 0.0)
                if tmp_exp > 8.0: tmp_exp = 8.0
                eff_xm = pow(1.5, tmp_exp)
                tier_c = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier_c = 2.0
        elif jk_c == JK_IDOL:
            if idol_cnt > 0:
                tmp_exp = exp_id * <double>(1 + dusk_extra + selzer_extra) + (<double>chad_extra if exp_id >= 0.5 else 0.0)
                if tmp_exp > 6.0: tmp_exp = 6.0
                eff_xm = pow(2.0, tmp_exp)
                tier_c = 5.0 if eff_xm > 1.05 else 2.0
            else:
                eff_xm = 1.0
                tier_c = 2.0
        elif jk_c == JK_HANGING_CHAD:
            c1_xm = 1.0
            if n_photo > 0 and face_cnt > 0:
                p_f_tmp = 1.0 if in_hand_mode else (1.0 if exp_faces / 1.5 > 1.0 else exp_faces / 1.5)
                c1_xm *= 1.0 + p_f_tmp * (pow(2.0, <double>n_photo) - 1.0)
            if n_trib > 0 and kq_cnt > 0:
                p_kq_tmp = 1.0 if in_hand_mode else (1.0 if exp_kq / 1.2 > 1.0 else exp_kq / 1.2)
                c1_xm *= 1.0 + p_kq_tmp * (pow(2.0, <double>n_trib) - 1.0)
            if glass_cnt > 0:
                c1_xm *= 1.0 + (1.0 if in_hand_mode else (1.0 if exp_glass > 1.0 else exp_glass))
            elif poly_cnt > 0:
                c1_xm *= 1.0 + 0.5 * (1.0 if in_hand_mode else (1.0 if exp_poly > 1.0 else exp_poly))
            if n_blood > 0 and hearts_cnt > 0:
                c1_xm *= pow(1.0 + 0.5 * p_bs, <double>n_blood)
            if n_anc > 0 and exp_anc >= 1.0:
                c1_xm *= pow(1.5, <double>n_anc)
            eff_xm = c1_xm * c1_xm
            if eff_xm > 64.0: eff_xm = 64.0
            tier_c = 5.0 if eff_xm > 1.05 else 3.2
        elif jk_c == JK_SOCK_AND_BUSKIN:
            if face_cnt > 0:
                s_xm = 1.0
                if n_photo > 0:
                    p_f_tmp = 1.0 if in_hand_mode else (1.0 if exp_faces / 1.5 > 1.0 else exp_faces / 1.5)
                    s_xm *= 1.0 + p_f_tmp * (pow(2.0, <double>n_photo) - 1.0)
                if n_trib > 0 and kq_cnt > 0:
                    played_kq = (3.0 if kq_cnt > 3 else <double>kq_cnt) if in_hand_mode else (2.5 if exp_kq * 0.75 > 2.5 else exp_kq * 0.75)
                    tmp_exp = played_kq * <double>n_trib
                    if tmp_exp > 5.0: tmp_exp = 5.0
                    s_xm *= pow(2.0, tmp_exp)
                if glass_cnt > 0:
                    tmp_exp = exp_glass * 0.5
                    if tmp_exp > 1.0: tmp_exp = 1.0
                    s_xm *= (1.0 + tmp_exp)
                if s_xm > 64.0: s_xm = 64.0
                eff_xm = s_xm
                tier_c = 5.0 if eff_xm > 1.05 else 3.2
            else:
                eff_xm = 1.0
                tier_c = 2.0
        elif jk_c == JK_MIME:
            m_pow = exp_steel + (exp_kings * <double>n_baron if n_baron > 0 else 0.0)
            if m_pow > 8.0: m_pow = 8.0
            eff_xm = pow(1.5, m_pow)
            tier_c = 5.0 if eff_xm > 1.05 else 3.2
        elif jk_c == JK_HACK:
            if low25_x_cnt > 0:
                eff_xm = pow(1.5, exp_low25_x)
                tier_c = 5.0 if eff_xm > 1.05 else 3.2
            else:
                eff_xm = 1.0
                tier_c = 3.2 if low25_cnt > 0 else 2.0
        elif jk_c == JK_BASEBALL:
            tier_c = 5.0 if eff_xm > 1.05 else 2.0
        elif jk_c == JK_CAINO:
            tier_c = 5.0 if eff_xm > 1.05 else 1.5
        elif tier_c >= 4.0:
            tier_c = 5.0 if eff_xm > 1.05 else 1.5
        mult_c = _c_est_add_mult(&jokers[tmp_idx], st, n_jokers, 1)
        if (tier_c > best_tier) or (tier_c == best_tier and eff_xm > best_xm) or (tier_c == best_tier and eff_xm == best_xm and mult_c > best_mv):
            best_tier = tier_c
            best_xm = eff_xm
            best_mv = mult_c
            best_tgt = tmp_idx

    cdef int bps[MAX_STACK_JOKERS]
    cdef int bss[MAX_STACK_JOKERS]
    cdef int n_bps = 0, n_bss = 0
    for i in range(n_copiers):
        tmp_idx = copiers_idxs[i]
        if jokers[tmp_idx].key_id == JK_BLUEPRINT:
            bps[n_bps] = tmp_idx; n_bps += 1
        else:
            bss[n_bss] = tmp_idx; n_bss += 1
    # Stable sort copiers: Holo (0) -> normal (1) -> Polychrome (2) (parity with joker_order.py:1600-1607)
    for i in range(1, n_bps):
        cp_swap = bps[i]
        ed_a = 0 if jokers[cp_swap].edition == ED_HOLO else (2 if jokers[cp_swap].edition == ED_POLY else 1)
        j_i = i - 1
        while j_i >= 0:
            ed_b = 0 if jokers[bps[j_i]].edition == ED_HOLO else (2 if jokers[bps[j_i]].edition == ED_POLY else 1)
            if ed_b > ed_a:
                bps[j_i + 1] = bps[j_i]; j_i -= 1
            else:
                break
        bps[j_i + 1] = cp_swap
    for i in range(1, n_bss):
        cp_swap = bss[i]
        ed_a = 0 if jokers[cp_swap].edition == ED_HOLO else (2 if jokers[cp_swap].edition == ED_POLY else 1)
        j_i = i - 1
        while j_i >= 0:
            ed_b = 0 if jokers[bss[j_i]].edition == ED_HOLO else (2 if jokers[bss[j_i]].edition == ED_POLY else 1)
            if ed_b > ed_a:
                bss[j_i + 1] = bss[j_i]; j_i -= 1
            else:
                break
        bss[j_i + 1] = cp_swap

    # Allow splitting Blueprint + Brainstorm across top-2 multiplicative/retrigger targets
    cdef int sp_t1 = -1, sp_t2 = -1, p_idx_c = -1, c_idx_c = -1, t_idx_c = -1, s_idx_c = -1, b_idx_c = -1, m_idx_c = -1
    cdef int n_tot_cp = n_bps + n_bss
    cdef double t0_sp, stack_e, sp_bs_x, sp_bs_r, g_tie, s_eff_sp
    cdef bint tie_ok_sp
    if n_bps > 0 and n_bss > 0 and best_tier >= 5.0:
        for i in range(n_compat):
            tmp_idx = compat_idxs[i]
            k = jokers[tmp_idx].key_id
            if k == JK_PHOTOGRAPH and p_idx_c < 0: p_idx_c = tmp_idx
            elif k == JK_HANGING_CHAD and c_idx_c < 0: c_idx_c = tmp_idx
            elif k == JK_TRIBOULET and t_idx_c < 0: t_idx_c = tmp_idx
            elif k == JK_SOCK_AND_BUSKIN and s_idx_c < 0: s_idx_c = tmp_idx
            elif k == JK_BARON and b_idx_c < 0: b_idx_c = tmp_idx
            elif k == JK_MIME and m_idx_c < 0: m_idx_c = tmp_idx
        jk_c = jokers[best_tgt].key_id
        if (jk_c == JK_PHOTOGRAPH or jk_c == JK_HANGING_CHAD) and face_cnt > 0 and p_idx_c >= 0 and c_idx_c >= 0:
            t0_sp = <double>(1 + 2 * n_chad + sock_extra + dusk_extra + selzer_extra)
            stack_e = <double>(n_photo + n_tot_cp) * t0_sp
            if <double>n_photo * (t0_sp + 2.0 * <double>n_tot_cp) > stack_e:
                stack_e = <double>n_photo * (t0_sp + 2.0 * <double>n_tot_cp)
            sp_bs_x = <double>(n_photo + n_bss) * (t0_sp + 2.0 * <double>n_bps)
            sp_bs_r = <double>(n_photo + n_bps) * (t0_sp + 2.0 * <double>n_bss)
            if (sp_bs_x if sp_bs_x >= sp_bs_r else sp_bs_r) > stack_e:
                if sp_bs_x >= sp_bs_r: sp_t1 = p_idx_c; sp_t2 = c_idx_c
                else: sp_t1 = c_idx_c; sp_t2 = p_idx_c
        if sp_t1 < 0 and (jk_c == JK_TRIBOULET or jk_c == JK_HANGING_CHAD or jk_c == JK_SOCK_AND_BUSKIN) and kq_cnt > 0:
            if t_idx_c >= 0 and c_idx_c >= 0:
                t0_sp = <double>(1 + 2 * n_chad + sock_extra + dusk_extra + selzer_extra)
                stack_e = <double>(n_trib + n_tot_cp) * t0_sp
                if <double>n_trib * (t0_sp + 2.0 * <double>n_tot_cp) > stack_e:
                    stack_e = <double>n_trib * (t0_sp + 2.0 * <double>n_tot_cp)
                sp_bs_x = <double>(n_trib + n_bss) * (t0_sp + 2.0 * <double>n_bps)
                sp_bs_r = <double>(n_trib + n_bps) * (t0_sp + 2.0 * <double>n_bss)
                if (sp_bs_x if sp_bs_x >= sp_bs_r else sp_bs_r) > stack_e:
                    if sp_bs_x >= sp_bs_r: sp_t1 = t_idx_c; sp_t2 = c_idx_c
                    else: sp_t1 = c_idx_c; sp_t2 = t_idx_c
            if sp_t1 < 0 and t_idx_c >= 0 and s_idx_c >= 0:
                t0_sp = <double>(1 + sock_extra + dusk_extra + selzer_extra)
                g_tie = 0.05 if (glass_cnt > 0 or poly_cnt > 0) else 0.0
                stack_e = (<double>(n_trib + n_tot_cp) + g_tie) * t0_sp
                if (<double>n_trib + g_tie) * (t0_sp + <double>n_tot_cp) > stack_e:
                    stack_e = (<double>n_trib + g_tie) * (t0_sp + <double>n_tot_cp)
                sp_bs_x = (<double>(n_trib + n_bss) + g_tie) * (t0_sp + <double>n_bps)
                sp_bs_r = (<double>(n_trib + n_bps) + g_tie) * (t0_sp + <double>n_bss)
                if (sp_bs_x if sp_bs_x >= sp_bs_r else sp_bs_r) > stack_e + 1e-9:
                    if sp_bs_x >= sp_bs_r: sp_t1 = t_idx_c; sp_t2 = s_idx_c
                    else: sp_t1 = s_idx_c; sp_t2 = t_idx_c
        if sp_t1 < 0 and (jk_c == JK_BARON or jk_c == JK_MIME) and king_cnt > 0 and b_idx_c >= 0 and m_idx_c >= 0:
            s_eff_sp = (exp_steel / (exp_kings if exp_kings > 1.0 else 1.0)) if steel_cnt > 0 else 0.0
            if s_eff_sp > 1.0: s_eff_sp = 1.0
            t0_sp = <double>(1 + mime_extra)
            stack_e = (<double>(n_baron + n_tot_cp) + s_eff_sp) * t0_sp
            if (<double>n_baron + s_eff_sp) * (t0_sp + <double>n_tot_cp) > stack_e:
                stack_e = (<double>n_baron + s_eff_sp) * (t0_sp + <double>n_tot_cp)
            sp_bs_x = (<double>(n_baron + n_bss) + s_eff_sp) * (t0_sp + <double>n_bps)
            sp_bs_r = (<double>(n_baron + n_bps) + s_eff_sp) * (t0_sp + <double>n_bss)
            tie_ok_sp = (steel_cnt > 0 or gold_blue_cnt > 0)
            if (sp_bs_x if sp_bs_x >= sp_bs_r else sp_bs_r) > (stack_e - 1e-9 if tie_ok_sp else stack_e + 1e-9):
                if sp_bs_x >= sp_bs_r: sp_t1 = b_idx_c; sp_t2 = m_idx_c
                else: sp_t1 = m_idx_c; sp_t2 = b_idx_c
        if sp_t1 >= 0 and sp_t2 >= 0:
            out_j[out_n] = jokers[sp_t1]; out_n += 1
            for i in range(n_fixed):
                if fixed_idxs[i] != sp_t1 and fixed_idxs[i] != sp_t2:
                    out_j[out_n] = jokers[fixed_idxs[i]]; out_n += 1
            for i in range(n_bps): out_j[out_n] = jokers[bps[i]]; out_n += 1
            out_j[out_n] = jokers[sp_t2]; out_n += 1
            for i in range(n_bss): out_j[out_n] = jokers[bss[i]]; out_n += 1
            for i in range(out_n):
                out_j[i].obj_idx = i
                jokers[i] = out_j[i]
            return

    cdef bint tgt_is_x = (
        best_tier >= 5.0
        or _c_is_xmult_joker(&jokers[best_tgt], has_baseball, 1)
        or (0 < jokers[best_tgt].key_id < 152 and _CARD_HELD_XMULT_TBL[jokers[best_tgt].key_id])
        or (jokers[best_tgt].key_id == JK_BASEBALL and _c_est_joker_xmult(&jokers[best_tgt], st, jokers, n_jokers, has_baseball, 1) > 1.05)
    )
    cdef double xm_est, best_add_mv = -1e18, mv_tmp
    cdef int best_add_idx = -1
    cdef int rest_idxs[MAX_STACK_JOKERS]
    cdef int n_rest = 0
    cdef bint is_add_tgt

    if n_bss > 0:
        if n_bps == 0 and tgt_is_x and (not _c_is_mult_joker(&jokers[best_tgt], 1)):
            xm_est = best_xm if best_xm >= 1.5 else 1.5
            for i in range(n_compat):
                tmp_idx = compat_idxs[i]
                if _c_is_mult_joker(&jokers[tmp_idx], 1) and (not _c_is_xmult_joker(&jokers[tmp_idx], has_baseball, 1)):
                    mv_tmp = _c_est_add_mult(&jokers[tmp_idx], st, n_jokers, 1)
                    if best_add_idx < 0 or mv_tmp > best_add_mv:
                        best_add_mv = mv_tmp
                        best_add_idx = tmp_idx
            if best_add_idx >= 0:
                # Exact B_enter5 parity with joker_order.py:2023-2104
                tmp_f_v = <double>mult_c_cnt * scale
                if tmp_f_v > 2.0: tmp_f_v = 2.0
                s3_add_m = 4.0 * tmp_f_v
                tmp_f_v = <double>holo_c_cnt * scale
                if tmp_f_v > 2.0: tmp_f_v = 2.0
                s3_add_m += 10.0 * tmp_f_v
                s4_add_m = 0.0
                played_face_est = (3.0 if face_cnt > 3 else <double>face_cnt) if in_hand_mode else (2.5 if exp_faces * 0.75 > 2.5 else exp_faces * 0.75)
                tmp_f_v = 0.65 if in_hand_mode else 0.75
                played_fib_est = <double>fib_cnt * scale * tmp_f_v
                if played_fib_est > 3.0: played_fib_est = 3.0
                played_even_est = <double>even_cnt * scale * tmp_f_v
                if played_even_est > 3.0: played_even_est = 3.0
                played_ace_est = <double>aces_cnt * scale * tmp_f_v
                if played_ace_est > 2.5: played_ace_est = 2.5
                played_wt_est = <double>rk4_10_cnt * scale * tmp_f_v
                if played_wt_est > 2.5: played_wt_est = 2.5
                retrig_all_s3 = <double>(1 + dusk_extra + selzer_extra)
                for i in range(n_fixed):
                    tmp_idx = fixed_idxs[i]
                    if jokers[tmp_idx].debuff or jokers[tmp_idx].hidden:
                        continue
                    k = jokers[tmp_idx].key_id
                    if k == JK_SMILEY and face_cnt > 0:
                        s3_add_m += (jokers[tmp_idx].extra_num if (jokers[tmp_idx].has_extra_num and jokers[tmp_idx].extra_num > 0.0) else 5.0) * (
                            played_face_est * <double>(1 + sock_extra + dusk_extra + selzer_extra) + <double>chad_extra
                        )
                    elif k == JK_FIBONACCI and fib_cnt > 0:
                        s3_add_m += (jokers[tmp_idx].extra_num if (jokers[tmp_idx].has_extra_num and jokers[tmp_idx].extra_num > 0.0) else 8.0) * (
                            played_fib_est * retrig_all_s3 + <double>chad_extra * 0.5
                        )
                    elif k == JK_ONYX_AGATE and clubs_cnt > 0:
                        tmp_f_v = exp_clubs * 0.65
                        if tmp_f_v > 4.0: tmp_f_v = 4.0
                        s3_add_m += (jokers[tmp_idx].extra_num if (jokers[tmp_idx].has_extra_num and jokers[tmp_idx].extra_num > 0.0) else 7.0) * tmp_f_v * retrig_all_s3
                    elif k == JK_EVEN_STEVEN and even_cnt > 0:
                        s3_add_m += (jokers[tmp_idx].extra_num if (jokers[tmp_idx].has_extra_num and jokers[tmp_idx].extra_num > 0.0) else 4.0) * played_even_est * retrig_all_s3
                    elif k == JK_SCHOLAR and aces_cnt > 0:
                        s3_add_m += (jokers[tmp_idx].ex_mult if jokers[tmp_idx].ex_mult > 0.0 else 4.0) * played_ace_est * retrig_all_s3
                    elif k == JK_WALKIE_TALKIE and rk4_10_cnt > 0:
                        s3_add_m += (jokers[tmp_idx].ex_mult if jokers[tmp_idx].ex_mult > 0.0 else 4.0) * played_wt_est * retrig_all_s3
                    elif k == JK_GREEDY_JOKER and diamonds_cnt > 0:
                        tmp_f_v = exp_diamonds * 0.65
                        if tmp_f_v > 4.0: tmp_f_v = 4.0
                        s3_add_m += (jokers[tmp_idx].ex_s_mult if jokers[tmp_idx].ex_s_mult > 0.0 else 3.0) * tmp_f_v * retrig_all_s3
                    elif k == JK_LUSTY_JOKER and hearts_cnt > 0:
                        tmp_f_v = exp_hearts * 0.65
                        if tmp_f_v > 4.0: tmp_f_v = 4.0
                        s3_add_m += (jokers[tmp_idx].ex_s_mult if jokers[tmp_idx].ex_s_mult > 0.0 else 3.0) * tmp_f_v * retrig_all_s3
                    elif k == JK_WRATHFUL_JOKER and spades_cnt > 0:
                        tmp_f_v = exp_spades * 0.65
                        if tmp_f_v > 4.0: tmp_f_v = 4.0
                        s3_add_m += (jokers[tmp_idx].ex_s_mult if jokers[tmp_idx].ex_s_mult > 0.0 else 3.0) * tmp_f_v * retrig_all_s3
                    elif k == JK_GLUTTENOUS_JOKER and clubs_cnt > 0:
                        tmp_f_v = exp_clubs * 0.65
                        if tmp_f_v > 4.0: tmp_f_v = 4.0
                        s3_add_m += (jokers[tmp_idx].ex_s_mult if jokers[tmp_idx].ex_s_mult > 0.0 else 3.0) * tmp_f_v * retrig_all_s3
                    elif k == JK_SHOOT_THE_MOON and queen_cnt > 0:
                        s4_add_m += (jokers[tmp_idx].extra_num if (jokers[tmp_idx].has_extra_num and jokers[tmp_idx].extra_num > 0.0) else 13.0) * exp_queens * <double>(1 + mime_extra)
                    elif k == JK_RAISED_FIST:
                        rf_val_c = rf_min_chips if (in_hand_mode and rf_min_chips < 100.0) else 6.0
                        if rf_val_c < 2.0: rf_val_c = 2.0
                        elif rf_val_c > 11.0: rf_val_c = 11.0
                        s4_add_m += 2.0 * rf_val_c * <double>(1 + mime_extra)

                s3_xm = 1.0
                if n_photo > 0 and face_cnt > 0:
                    p_f_tmp = 1.0 if in_hand_mode else (1.0 if exp_faces / 1.5 > 1.0 else exp_faces / 1.5)
                    f_retrig = 1 + chad_extra + sock_extra + dusk_extra + selzer_extra
                    if f_retrig > 5: f_retrig = 5
                    s3_xm *= 1.0 + p_f_tmp * (pow(2.0, <double>(n_photo * f_retrig)) - 1.0)
                if n_trib > 0 and kq_cnt > 0:
                    played_kq = (3.0 if kq_cnt > 3 else <double>kq_cnt) if in_hand_mode else (2.5 if exp_kq * 0.75 > 2.5 else exp_kq * 0.75)
                    kq_trigs = played_kq * <double>(1 + sock_extra + dusk_extra + selzer_extra) + (<double>chad_extra if played_kq >= 0.75 else 0.0)
                    tmp_exp = kq_trigs * <double>n_trib
                    if tmp_exp > 8.0: tmp_exp = 8.0
                    s3_xm *= pow(2.0, tmp_exp)
                if n_idol > 0 and idol_cnt > 0:
                    tmp_exp = (exp_id * <double>(1 + dusk_extra + selzer_extra) + (<double>chad_extra if exp_id >= 0.5 else 0.0)) * <double>n_idol
                    if tmp_exp > 8.0: tmp_exp = 8.0
                    s3_xm *= pow(2.0, tmp_exp)
                if n_blood > 0 and hearts_cnt > 0:
                    tmp_exp = (exp_hearts * <double>(1 + dusk_extra + selzer_extra) + (<double>chad_extra if exp_hearts >= 0.75 else 0.0)) * <double>n_blood
                    if tmp_exp > 8.0: tmp_exp = 8.0
                    s3_xm *= pow(1.0 + 0.5 * p_bs, tmp_exp)
                if n_anc > 0 and exp_anc > 0.05:
                    tmp_exp = (exp_anc * <double>(1 + dusk_extra + selzer_extra) + (<double>chad_extra if exp_anc >= 0.75 else 0.0)) * <double>n_anc
                    if tmp_exp > 8.0: tmp_exp = 8.0
                    s3_xm *= pow(1.5, tmp_exp)
                if glass_cnt > 0:
                    tmp_f_v = exp_glass * (0.75 if in_hand_mode else 0.5)
                    if tmp_f_v > 2.5: tmp_f_v = 2.5
                    g_tr3 = tmp_f_v * <double>(1 + dusk_extra + selzer_extra + (n_hack if low25_x_cnt > 0 else 0)) + (<double>chad_extra if in_hand_mode else 0.0)
                    if g_tr3 > 6.0: g_tr3 = 6.0
                    s3_xm *= pow(2.0, g_tr3)
                if poly_cnt > 0:
                    tmp_f_v = exp_poly * (0.75 if in_hand_mode else 0.5)
                    if tmp_f_v > 2.5: tmp_f_v = 2.5
                    po_tr3 = tmp_f_v * <double>(1 + dusk_extra + selzer_extra)
                    if po_tr3 > 4.0: po_tr3 = 4.0
                    s3_xm *= pow(1.5, po_tr3)
                if s3_xm > 1e4: s3_xm = 1e4

                s4_xm = 1.0
                if n_baron > 0 and king_cnt > 0:
                    k_held_b = (6.0 if king_cnt > 6 else <double>king_cnt) if in_hand_mode else exp_kings
                    m_pow = k_held_b * <double>(1 + mime_extra) * <double>n_baron
                    if m_pow > 10.0: m_pow = 10.0
                    s4_xm *= pow(1.5, m_pow)
                if steel_cnt > 0:
                    m_pow = exp_steel * <double>(1 + mime_extra)
                    if m_pow > 8.0: m_pow = 8.0
                    s4_xm *= pow(1.5, m_pow)
                if s4_xm > 1e4: s4_xm = 1e4

                b_enter5 = ((est_base_mult_bs + s3_add_m) * s3_xm + s4_add_m) * s4_xm
                if b_enter5 > 1e6: b_enter5 = 1e6
                if best_add_mv > b_enter5 * (xm_est - 1.0 if xm_est - 1.0 > 0.5 else 0.5):
                    best_tgt = best_add_idx
                    tgt_is_x = 0

        for i in range(n_fixed):
            if fixed_idxs[i] != best_tgt:
                rest_idxs[n_rest] = fixed_idxs[i]
                n_rest += 1
        is_add_tgt = _c_is_mult_joker(&jokers[best_tgt], 1) and (not tgt_is_x)
        if n_bps > 0:
            if is_add_tgt:
                any_poly_bp = 0
                for i in range(n_bps):
                    if jokers[bps[i]].edition == ED_POLY:
                        any_poly_bp = 1
                        break
                if any_poly_bp:
                    for i in range(n_bps):
                        if jokers[bps[i]].edition != ED_POLY:
                            out_j[out_n] = jokers[bps[i]]; out_n += 1
                    out_j[out_n] = jokers[best_tgt]; out_n += 1
                    for i in range(n_rest):
                        if not _c_is_xmult_joker(&jokers[rest_idxs[i]], has_baseball, 0):
                            out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
                    for i in range(n_bss - 1):
                        out_j[out_n] = jokers[bss[i]]; out_n += 1
                    for i in range(n_bps):
                        if jokers[bps[i]].edition == ED_POLY:
                            out_j[out_n] = jokers[bps[i]]; out_n += 1
                    out_j[out_n] = jokers[bss[n_bss - 1]]; out_n += 1
                    for i in range(n_rest):
                        if _c_is_xmult_joker(&jokers[rest_idxs[i]], has_baseball, 0):
                            out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
                else:
                    for i in range(n_bps): out_j[out_n] = jokers[bps[i]]; out_n += 1
                    out_j[out_n] = jokers[best_tgt]; out_n += 1
                    for i in range(n_rest):
                        if not _c_is_xmult_joker(&jokers[rest_idxs[i]], has_baseball, 0):
                            out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
                    for i in range(n_bss): out_j[out_n] = jokers[bss[i]]; out_n += 1
                    for i in range(n_rest):
                        if _c_is_xmult_joker(&jokers[rest_idxs[i]], has_baseball, 0):
                            out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
            else:
                out_j[out_n] = jokers[best_tgt]; out_n += 1
                for i in range(n_rest): out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
                for i in range(n_bps): out_j[out_n] = jokers[bps[i]]; out_n += 1
                for i in range(n_bss): out_j[out_n] = jokers[bss[i]]; out_n += 1
        else:
            if is_add_tgt:
                out_j[out_n] = jokers[best_tgt]; out_n += 1
                for i in range(n_rest):
                    if not _c_is_xmult_joker(&jokers[rest_idxs[i]], has_baseball, 0):
                        out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
                for i in range(n_bss): out_j[out_n] = jokers[bss[i]]; out_n += 1
                for i in range(n_rest):
                    if _c_is_xmult_joker(&jokers[rest_idxs[i]], has_baseball, 0):
                        out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
            else:
                out_j[out_n] = jokers[best_tgt]; out_n += 1
                for i in range(n_rest): out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
                for i in range(n_bss): out_j[out_n] = jokers[bss[i]]; out_n += 1
    else:
        is_add_no_bs = _c_is_mult_joker(&jokers[best_tgt], 1) and (not tgt_is_x)
        any_poly_bp = 0
        if is_add_no_bs:
            for i in range(n_bps):
                if jokers[bps[i]].edition == ED_POLY:
                    any_poly_bp = 1
                    break
        if is_add_no_bs and any_poly_bp:
            for i in range(n_fixed):
                if fixed_idxs[i] != best_tgt:
                    rest_idxs[n_rest] = fixed_idxs[i]
                    n_rest += 1
            for i in range(n_rest):
                if not _c_is_xmult_joker(&jokers[rest_idxs[i]], has_baseball, 0):
                    out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
            for i in range(n_bps): out_j[out_n] = jokers[bps[i]]; out_n += 1
            out_j[out_n] = jokers[best_tgt]; out_n += 1
            for i in range(n_rest):
                if _c_is_xmult_joker(&jokers[rest_idxs[i]], has_baseball, 0):
                    out_j[out_n] = jokers[rest_idxs[i]]; out_n += 1
        else:
            for i in range(n_fixed):
                if fixed_idxs[i] == best_tgt:
                    for j_i in range(n_bps):
                        out_j[out_n] = jokers[bps[j_i]]; out_n += 1
                out_j[out_n] = jokers[fixed_idxs[i]]; out_n += 1

    for i in range(out_n):
        out_j[i].obj_idx = i
        jokers[i] = out_j[i]


cdef double _sample_rollout_score_c(
    const StateC* sim_st,
    const JokerC* jokers,
    int n_jokers,
    const CardC* played,
    int n_played,
    const ScoreOutC* res,
    unsigned long long* rng_state,
    bint has_sm,
) noexcept nogil:
    if res.debuffed_hand:
        return 0.0
    if res.min_score_dbl >= res.expected_score or res.max_score_dbl <= res.min_score_dbl + 0.5:
        return res.expected_score

    cdef double prob_normal = sim_st.probabilities_normal if sim_st.probabilities_normal != 0.0 else 1.0
    cdef bint has_vamp = 0, has_misprint = 0, has_space = 0, pareid = 0
    cdef int bs_instances = 0
    cdef double bs_odds = 2.0, bs_xm = 1.5
    cdef int sock_extra = 0, chad_extra = 0, dusk_extra = 0, selzer_extra = 0, hack_extra = 0
    cdef int idx_j, eff_idx, jk_e, i, sc_i = 0, reps, k_bs, k_lk_m
    cdef int n_bs_trigs = 0, n_lk_trigs = 0

    for idx_j in range(n_jokers):
        if jokers[idx_j].debuff or jokers[idx_j].hidden:
            continue
        if jokers[idx_j].key_id == JK_PAREIDOLIA:
            pareid = 1
        eff_idx = _resolve_bp_c(jokers, n_jokers, idx_j) if (jokers[idx_j].key_id == JK_BLUEPRINT or jokers[idx_j].key_id == JK_BRAINSTORM) else idx_j
        if eff_idx < 0:
            continue
        jk_e = jokers[eff_idx].key_id
        if jk_e == JK_VAMPIRE:
            has_vamp = 1
        if jk_e == JK_BLOODSTONE:
            bs_instances += 1
            bs_odds = jokers[eff_idx].ex_odds if jokers[eff_idx].ex_odds != 0.0 else 2.0
            bs_xm = jokers[eff_idx].ex_xmult if jokers[eff_idx].ex_xmult != 0.0 else 1.5
        elif jk_e == JK_MISPRINT:
            has_misprint = 1
        elif jk_e == JK_SPACE:
            has_space = 1
        elif jk_e == JK_SOCK_AND_BUSKIN:
            sock_extra += <int>(jokers[eff_idx].extra_num if (jokers[eff_idx].has_extra_num and jokers[eff_idx].extra_num != 0.0) else 1.0)
        elif jk_e == JK_HANGING_CHAD:
            chad_extra += <int>(jokers[eff_idx].extra_num if (jokers[eff_idx].has_extra_num and jokers[eff_idx].extra_num != 0.0) else 2.0)
        elif jk_e == JK_DUSK and sim_st.hands_left <= 1:
            dusk_extra += <int>(jokers[eff_idx].extra_num if (jokers[eff_idx].has_extra_num and jokers[eff_idx].extra_num != 0.0) else 1.0)
        elif jk_e == JK_SELZER and (<int>(jokers[eff_idx].extra_num if jokers[eff_idx].has_extra_num else 1.0)) > 0:
            selzer_extra += 1
        elif jk_e == JK_HACK:
            hack_extra += <int>(jokers[eff_idx].extra_num if (jokers[eff_idx].has_extra_num and jokers[eff_idx].extra_num != 0.0) else 1.0)

    for i in range(n_played):
        if i < 64 and ((res.scoring_mask >> i) & 1ULL):
            if not played[i].debuff:
                reps = 1 + (1 if played[i].seal == SEAL_RED else 0)
                if sock_extra and _card_is_face(&played[i], pareid, 0):
                    reps += sock_extra
                if chad_extra and sc_i == 0:
                    reps += chad_extra
                if dusk_extra and sim_st.hands_left <= 1:
                    reps += dusk_extra
                if selzer_extra:
                    reps += selzer_extra
                if hack_extra and played[i].enh != ENH_STONE and (not played[i].hidden) and (2 <= played[i].rank_id <= 5):
                    reps += hack_extra
                if bs_instances > 0 and _card_is_suit(&played[i], SUIT_HEARTS, has_sm, 0):
                    n_bs_trigs += reps * bs_instances
                if (not has_vamp) and played[i].enh == ENH_LUCKY:
                    n_lk_trigs += reps
            sc_i += 1

    cdef double p_bs, p_lk_m, denom, frac, frac_bs, frac_lk, s0, s1, val_sq, p_hi
    if n_bs_trigs > 0 and n_lk_trigs == 0 and (not has_misprint) and (not has_space):
        p_bs = prob_normal / (bs_odds if bs_odds > 1.0 else 1.0)
        if p_bs > 1.0: p_bs = 1.0
        k_bs = 0
        for i in range(n_bs_trigs):
            if _rng_double(rng_state) < p_bs:
                k_bs += 1
        denom = pow(bs_xm, <double>n_bs_trigs) - 1.0
        frac = (pow(bs_xm, <double>k_bs) - 1.0) / denom if denom > 1e-9 else 0.0
        if sim_st.deck_id == DECK_PLASMA:
            s0 = sqrt(res.min_score_dbl if res.min_score_dbl > 0.0 else 0.0)
            s1 = sqrt(res.max_score_dbl if res.max_score_dbl > 0.0 else 0.0)
            val_sq = s0 + (s1 - s0) * frac
            return val_sq * val_sq
        return res.min_score_dbl + (res.max_score_dbl - res.min_score_dbl) * frac

    if n_lk_trigs > 0 and n_bs_trigs == 0 and (not has_misprint) and (not has_space):
        p_lk_m = prob_normal / 5.0
        if p_lk_m > 1.0: p_lk_m = 1.0
        k_lk_m = 0
        for i in range(n_lk_trigs):
            if _rng_double(rng_state) < p_lk_m:
                k_lk_m += 1
        frac = <double>k_lk_m / <double>n_lk_trigs
        return res.min_score_dbl + (res.max_score_dbl - res.min_score_dbl) * frac

    if n_bs_trigs > 0 and n_lk_trigs > 0:
        p_bs = prob_normal / (bs_odds if bs_odds > 1.0 else 1.0)
        if p_bs > 1.0: p_bs = 1.0
        p_lk_m = prob_normal / 5.0
        if p_lk_m > 1.0: p_lk_m = 1.0
        k_bs = 0
        for i in range(n_bs_trigs):
            if _rng_double(rng_state) < p_bs: k_bs += 1
        k_lk_m = 0
        for i in range(n_lk_trigs):
            if _rng_double(rng_state) < p_lk_m: k_lk_m += 1
        denom = pow(bs_xm, <double>n_bs_trigs) - 1.0
        frac_bs = (pow(bs_xm, <double>k_bs) - 1.0) / denom if denom > 1e-9 else 0.0
        frac_lk = <double>k_lk_m / <double>n_lk_trigs
        frac = 0.75 * frac_bs + 0.25 * frac_lk
        return res.min_score_dbl + (res.max_score_dbl - res.min_score_dbl) * frac

    if has_misprint and n_bs_trigs == 0 and n_lk_trigs == 0 and (not has_space):
        return res.min_score_dbl + _rng_double(rng_state) * (res.max_score_dbl - res.min_score_dbl)

    p_hi = (res.expected_score - res.min_score_dbl) / (res.max_score_dbl - res.min_score_dbl)
    if p_hi < 0.0: p_hi = 0.0
    elif p_hi > 1.0: p_hi = 1.0
    return res.max_score_dbl if _rng_double(rng_state) < p_hi else res.min_score_dbl


cdef void _eval_rollout_best_play_c(
    const StateC* st,
    const CardC* hand_cards,
    int n_hand,
    const JokerC* jokers,
    int n_jokers,
    double remaining_needed,
    int primary_hand_id,
    int forced_idx,
    const CardC* rem_deck,
    int n_rem_deck,
    int* best_idxs_out,
    int* best_n_out,
    ScoreOutC* best_res_out,
) noexcept nogil:
    best_n_out[0] = 0
    if n_hand <= 0:
        memset(best_res_out, 0, sizeof(ScoreOutC))
        best_res_out.hand_id = HAND_HIGH_CARD
        return
    if n_hand > MAX_ROLL_CARDS:
        n_hand = MAX_ROLL_CARDS

    cdef bint has_ff = 0, has_sm = 0, has_sc = 0, has_sp = 0, has_photo = 0, has_chad = 0
    cdef bint pareidolia = 0, has_rtb = 0, has_bb = 0, has_sq = 0, has_sharp = 0, has_sd = 0
    cdef bint has_half = 0, has_odd = 0, has_face_first_j = 0, has_anc = 0, has_tribe = 0
    cdef bint has_baron = 0, has_stm = 0, has_trib = 0
    cdef int i, j, k, c_i, c_j, s_id, rk, req_f, req_s, max_gap
    cdef int n_mime_eff = 0, mime_tgt_i, acr_cnt_sim = 0, dsk_cnt_sim = 0
    cdef unsigned int cm_mask = 0U
    cdef double rtb_mult_sim = 0.0
    for i in range(n_jokers):
        if jokers[i].debuff or jokers[i].hidden:
            continue
        k = jokers[i].key_id
        if k == JK_FOUR_FINGERS: has_ff = 1
        elif k == JK_SMEARED: has_sm = 1
        elif k == JK_SHORTCUT: has_sc = 1
        elif k == JK_SPLASH: has_sp = 1
        elif k == JK_PHOTOGRAPH: has_photo = 1; has_face_first_j = 1
        elif k == JK_HANGING_CHAD: has_chad = 1; has_face_first_j = 1
        elif k == JK_TRIBOULET: has_trib = 1; has_face_first_j = 1; cm_mask |= 512U
        elif k == JK_SMILEY: has_face_first_j = 1; cm_mask |= 1U
        elif k == JK_BUSINESS: has_face_first_j = 1
        elif k == JK_FIBONACCI: cm_mask |= 2U
        elif k == JK_EVEN_STEVEN: cm_mask |= 4U
        elif k == JK_SCHOLAR: cm_mask |= 8U
        elif k == JK_WALKIE_TALKIE: cm_mask |= 16U
        elif k == JK_ONYX_AGATE or k == JK_GLUTTENOUS_JOKER: cm_mask |= 32U
        elif k == JK_LUSTY_JOKER: cm_mask |= 64U
        elif k == JK_GREEDY_JOKER: cm_mask |= 128U
        elif k == JK_WRATHFUL_JOKER: cm_mask |= 256U
        elif k == JK_BLOODSTONE: cm_mask |= 1024U
        elif k == JK_IDOL: cm_mask |= 4096U
        elif k == JK_PAREIDOLIA: pareidolia = 1
        elif k == JK_RIDE_THE_BUS: has_rtb = 1; rtb_mult_sim += jokers[i].mult
        elif k == JK_BLACKBOARD: has_bb = 1
        elif k == JK_SQUARE: has_sq = 1
        elif k == JK_CARD_SHARP: has_sharp = 1
        elif k == JK_SEEING_DOUBLE: has_sd = 1
        elif k == JK_HALF: has_half = 1
        elif k == JK_ODD_TODD: has_odd = 1
        elif k == JK_ANCIENT: has_anc = 1; cm_mask |= 2048U
        elif k == JK_TRIBE: has_tribe = 1
        elif k == JK_BARON: has_baron = 1
        elif k == JK_SHOOT_THE_MOON: has_stm = 1
        elif k == JK_ACROBAT: acr_cnt_sim += 1
        elif k == JK_DUSK: dsk_cnt_sim += 1
        elif k == JK_MIME: n_mime_eff += 1
        elif k == JK_BLUEPRINT or k == JK_BRAINSTORM:
            mime_tgt_i = _resolve_bp_c(jokers, n_jokers, i)
            if mime_tgt_i >= 0:
                if jokers[mime_tgt_i].key_id == JK_MIME:
                    n_mime_eff += 1
                elif jokers[mime_tgt_i].key_id == JK_ACROBAT:
                    acr_cnt_sim += 1
                elif jokers[mime_tgt_i].key_id == JK_DUSK:
                    dsk_cnt_sim += 1
    cdef double steel_x_eff = pow(1.5, <double>(1 + n_mime_eff))
    if steel_x_eff > 3.375: steel_x_eff = 3.375

    cdef bint is_psychic = st.effective_blind_active and st.blind_key_id == BL_PSYCHIC and n_hand >= 5
    cdef bint is_mark = st.effective_blind_active and st.blind_key_id == BL_MARK
    cdef bint is_hook = st.effective_blind_active and st.blind_key_id == BL_HOOK
    cdef int ox_h_id = st.ox_hand_id if (st.effective_blind_active and st.blind_key_id == BL_OX) else -1
    cdef bint is_mouth_sim = st.effective_blind_active and st.blind_key_id == BL_MOUTH
    cdef int mouth_oh_id = st.blind_only_hand_id if is_mouth_sim else -1
    cdef bint mouth_open = is_mouth_sim and mouth_oh_id < 0 and st.hands_left > 1
    cdef bint is_eye = st.effective_blind_active and st.blind_key_id == BL_EYE
    cdef bint eye_fl_piv_sim = (
        is_eye
        and st.hand_present[HAND_PAIR] and st.hand_played_this_round[HAND_PAIR] > 0
        and st.hand_present[HAND_TWO_PAIR] and st.hand_played_this_round[HAND_TWO_PAIR] > 0
        and st.hand_present[HAND_FLUSH] and st.hand_played_this_round[HAND_FLUSH] == 0
    )
    cdef bint eye_save_for_h1 = is_eye and st.hands_left >= 2 and (acr_cnt_sim > 0 or dsk_cnt_sim > 0)
    cdef bint mouth_flush_sim = (
        mouth_oh_id == HAND_FLUSH
        or mouth_oh_id == HAND_STRAIGHT_FLUSH
        or mouth_oh_id == HAND_FLUSH_HOUSE
        or mouth_oh_id == HAND_FLUSH_FIVE
    )
    cdef bint mouth_rank_sim = (
        mouth_oh_id == HAND_PAIR
        or mouth_oh_id == HAND_TWO_PAIR
        or mouth_oh_id == HAND_THREE_KIND
        or mouth_oh_id == HAND_FULL_HOUSE
        or mouth_oh_id == HAND_FOUR_KIND
        or mouth_oh_id == HAND_FIVE_KIND
    )
    cdef bint mouth_straight_sim = (
        mouth_oh_id == HAND_STRAIGHT
        or mouth_oh_id == HAND_STRAIGHT_FLUSH
    )
    cdef unsigned long long keep_mr_mask
    cdef int rc_mh[15]
    cdef int w_span_mh, best_cov_ms, best_hi_ms, hi_mh, lo_mh, cov_mh, r_it_mh, rk_w_ms, best_crk_i, best_crk_bc
    cdef int top1_h, top2_h, best_h_str
    cdef bint is_fl_prim = (
        primary_hand_id == HAND_FLUSH
        or primary_hand_id == HAND_STRAIGHT_FLUSH
        or primary_hand_id == HAND_FLUSH_HOUSE
        or primary_hand_id == HAND_FLUSH_FIVE
    )

    cdef int vis_idxs[MAX_ROLL_CARDS]
    cdef int n_vis = 0
    for i in range(n_hand):
        if not hand_cards[i].hidden:
            vis_idxs[n_vis] = i
            n_vis += 1

    cdef int cand_idxs[MAX_ROLL_CANDS][5]
    cdef int cand_lens[MAX_ROLL_CANDS]
    cdef unsigned long long seen_masks[MAX_ROLL_CANDS]
    cdef int n_cands = 0

    cdef int tmp_p[5]
    cdef int tmp_n, pad_rem, best_pad, tmp_swap
    cdef unsigned long long m_mask, p_mask
    cdef bint has_forced_in, dup_m
    cdef double f_key[5]
    cdef int fk_a[5]
    cdef int fk_b[5]
    cdef int fk_c[5]
    cdef int pad_k_best, cur_k_pad

    # Inline helper block emulated via candidate raw lists then post-processed cleanly
    cdef int raw_idxs[MAX_ROLL_CANDS][5]
    cdef int raw_lens[MAX_ROLL_CANDS]
    cdef int n_raw = 0

    # 1. Flushes
    req_f = 4 if has_ff else 5
    cdef int suit_list[4]
    suit_list[0] = SUIT_SPADES; suit_list[1] = SUIT_HEARTS; suit_list[2] = SUIT_CLUBS; suit_list[3] = SUIT_DIAMONDS
    cdef int sc_buf[MAX_ROLL_CARDS]
    cdef int sc_hv[MAX_ROLL_CARDS]
    cdef int sc_a[MAX_ROLL_CARDS]
    cdef int sc_b[MAX_ROLL_CARDS]
    cdef int sc_c[MAX_ROLL_CARDS]
    cdef int sc_d[MAX_ROLL_CARDS]
    cdef int nf_buf[MAX_ROLL_CARDS]
    cdef int sc_n, nf_n, fk_hv_t
    cdef bint has_fc_in_s, has_fc_in_top5, has_hv_fl
    cdef int sf_rk_idx[15][8]
    cdef int sf_rk_len[15]
    cdef int sf_by_rid[15]
    cdef int sf_grps_rk[14]
    cdef int sf_seq[5]
    cdef int n_sf_grps, sf_r0, sf_r1, n_sf_dist, sf_mg, sf_seq_n, sf_last_r, sf_rt, sf_ci, s_rk_len_sf_0
    for s_id in range(4):
        sc_n = 0
        has_hv_fl = 0
        for i in range(n_vis):
            k = vis_idxs[i]
            if _card_is_suit(&hand_cards[k], suit_list[s_id], has_sm, 1):
                sc_buf[sc_n] = k
                sc_hv[sc_n] = -_hv_pen_c(&hand_cards[k], has_baron, has_stm)
                if sc_hv[sc_n] < 0: has_hv_fl = 1
                sc_a[sc_n] = 0 if hand_cards[k].debuff else 1
                sc_b[sc_n] = 1 if (hand_cards[k].enh == ENH_GLASS or hand_cards[k].edition == ED_POLY or hand_cards[k].edition == ED_HOLO) else 0
                sc_c[sc_n] = 1 if (has_photo and _card_is_face(&hand_cards[k], pareidolia, 0)) else 0
                sc_d[sc_n] = hand_cards[k].base_chips + hand_cards[k].bonus_chips + (31 if (has_odd and hand_cards[k].enh != ENH_STONE and (hand_cards[k].rank_id in (3, 5, 7, 9, 14))) else 0)
                sc_n += 1
        if sc_n >= req_f:
            # Sort sc_buf descending by (-hv_pen, a, b, c, d) so held-value cards go LAST
            for i in range(1, sc_n):
                tmp_swap = sc_buf[i]; fk_hv_t = sc_hv[i]; fk_a[0] = sc_a[i]; fk_b[0] = sc_b[i]; fk_c[0] = sc_c[i]; c_i = sc_d[i]
                j = i - 1
                while j >= 0 and (
                    sc_hv[j] < fk_hv_t or (sc_hv[j] == fk_hv_t and (
                        sc_a[j] < fk_a[0] or (sc_a[j] == fk_a[0] and (
                            sc_b[j] < fk_b[0] or (sc_b[j] == fk_b[0] and (
                                sc_c[j] < fk_c[0] or (sc_c[j] == fk_c[0] and sc_d[j] < c_i)
                            ))
                        ))
                    ))
                ):
                    sc_buf[j + 1] = sc_buf[j]; sc_hv[j + 1] = sc_hv[j]; sc_a[j + 1] = sc_a[j]; sc_b[j + 1] = sc_b[j]; sc_c[j + 1] = sc_c[j]; sc_d[j + 1] = sc_d[j]
                    j -= 1
                sc_buf[j + 1] = tmp_swap; sc_hv[j + 1] = fk_hv_t; sc_a[j + 1] = fk_a[0]; sc_b[j + 1] = fk_b[0]; sc_c[j + 1] = fk_c[0]; sc_d[j + 1] = c_i
            tmp_n = 5 if sc_n >= 5 else sc_n
            if n_raw < MAX_ROLL_CANDS:
                for i in range(tmp_n): raw_idxs[n_raw][i] = sc_buf[i]
                raw_lens[n_raw] = tmp_n; n_raw += 1
            if forced_idx >= 0:
                has_fc_in_s = 0; has_fc_in_top5 = 0
                for i in range(sc_n):
                    if sc_buf[i] == forced_idx: has_fc_in_s = 1
                for i in range(tmp_n):
                    if sc_buf[i] == forced_idx: has_fc_in_top5 = 1
                if has_fc_in_s and (not has_fc_in_top5) and n_raw < MAX_ROLL_CANDS:
                    for i in range(4 if sc_n >= 4 else sc_n): raw_idxs[n_raw][i] = sc_buf[i]
                    tmp_n = 4 if sc_n >= 4 else sc_n
                    raw_idxs[n_raw][tmp_n] = forced_idx
                    raw_lens[n_raw] = tmp_n + 1; n_raw += 1
            if has_rtb:
                nf_n = 0
                for i in range(sc_n):
                    if not _card_is_face(&hand_cards[sc_buf[i]], pareidolia, 0):
                        nf_buf[nf_n] = sc_buf[i]; nf_n += 1
                if nf_n >= req_f and n_raw < MAX_ROLL_CANDS:
                    tmp_n = 5 if nf_n >= 5 else nf_n
                    for i in range(tmp_n): raw_idxs[n_raw][i] = nf_buf[i]
                    raw_lens[n_raw] = tmp_n; n_raw += 1
                    if forced_idx >= 0:
                        has_fc_in_s = 0; has_fc_in_top5 = 0
                        for i in range(nf_n):
                            if nf_buf[i] == forced_idx: has_fc_in_s = 1
                        for i in range(tmp_n):
                            if nf_buf[i] == forced_idx: has_fc_in_top5 = 1
                        if has_fc_in_s and (not has_fc_in_top5) and n_raw < MAX_ROLL_CANDS:
                            tmp_n = 4 if nf_n >= 4 else nf_n
                            for i in range(tmp_n): raw_idxs[n_raw][i] = nf_buf[i]
                            raw_idxs[n_raw][tmp_n] = forced_idx
                            raw_lens[n_raw] = tmp_n + 1; n_raw += 1
            # Flush Five / Flush House / Straight Flush detection on suited cards
            s_rk_len_sf_0 = 0
            for i in range(15):
                sf_rk_len[i] = 0
                sf_by_rid[i] = -1
            for i in range(sc_n):
                k = sc_buf[i]
                if hand_cards[k].enh != ENH_STONE and (2 <= hand_cards[k].rank_id <= 14):
                    rk = hand_cards[k].rank_id
                    if sf_rk_len[rk] < 8:
                        sf_rk_idx[rk][sf_rk_len[rk]] = k
                        sf_rk_len[rk] += 1
                    if sf_by_rid[rk] < 0:
                        sf_by_rid[rk] = k
            n_sf_grps = 0
            for rk in range(14, 1, -1):
                if sf_rk_len[rk] > 0:
                    sf_grps_rk[n_sf_grps] = rk
                    n_sf_grps += 1
            for i in range(1, n_sf_grps):
                c_i = sf_grps_rk[i]
                j = i - 1
                while j >= 0 and (
                    sf_rk_len[sf_grps_rk[j]] < sf_rk_len[c_i]
                    or (sf_rk_len[sf_grps_rk[j]] == sf_rk_len[c_i] and sf_grps_rk[j] < c_i)
                ):
                    sf_grps_rk[j + 1] = sf_grps_rk[j]; j -= 1
                sf_grps_rk[j + 1] = c_i
            if n_sf_grps > 0:
                sf_r0 = sf_grps_rk[0]
                if sf_rk_len[sf_r0] >= 5 and n_raw < MAX_ROLL_CANDS:
                    for j in range(5): raw_idxs[n_raw][j] = sf_rk_idx[sf_r0][j]
                    raw_lens[n_raw] = 5; n_raw += 1
                if n_sf_grps >= 2 and sf_rk_len[sf_r0] >= 3 and sf_rk_len[sf_grps_rk[1]] >= 2:
                    sf_r1 = sf_grps_rk[1]
                    if n_raw < MAX_ROLL_CANDS:
                        raw_idxs[n_raw][0] = sf_rk_idx[sf_r0][0]; raw_idxs[n_raw][1] = sf_rk_idx[sf_r0][1]; raw_idxs[n_raw][2] = sf_rk_idx[sf_r0][2]
                        raw_idxs[n_raw][3] = sf_rk_idx[sf_r1][0]; raw_idxs[n_raw][4] = sf_rk_idx[sf_r1][1]
                        raw_lens[n_raw] = 5; n_raw += 1
                    if sf_rk_len[sf_r1] >= 3 and n_raw < MAX_ROLL_CANDS:
                        raw_idxs[n_raw][0] = sf_rk_idx[sf_r1][0]; raw_idxs[n_raw][1] = sf_rk_idx[sf_r1][1]; raw_idxs[n_raw][2] = sf_rk_idx[sf_r1][2]
                        raw_idxs[n_raw][3] = sf_rk_idx[sf_r0][0]; raw_idxs[n_raw][4] = sf_rk_idx[sf_r0][1]
                        raw_lens[n_raw] = 5; n_raw += 1
            n_sf_dist = 0
            for rk in range(2, 15):
                if sf_by_rid[rk] >= 0: n_sf_dist += 1
            if n_sf_dist >= req_f:
                sf_mg = 2 if has_sc else 1
                sf_seq_n = 0; sf_last_r = -1
                for sf_rt in range(14, 0, -1):
                    sf_ci = sf_by_rid[14 if sf_rt == 1 else sf_rt]
                    if sf_ci < 0: continue
                    if sf_last_r < 0 or (1 <= (sf_last_r - sf_rt) <= sf_mg):
                        sf_seq[sf_seq_n] = sf_ci; sf_seq_n += 1; sf_last_r = sf_rt
                        if sf_seq_n == req_f:
                            if n_raw < MAX_ROLL_CANDS:
                                for j in range(req_f): raw_idxs[n_raw][j] = sf_seq[j]
                                raw_lens[n_raw] = req_f; n_raw += 1
                            break
                    else:
                        sf_seq[0] = sf_ci; sf_seq_n = 1; sf_last_r = sf_rt
            # Also emit raw max-score flush (ignoring hv_pen) when >5 suited cards include a held-value card so lethal is never pruned
            if sc_n > 5 and has_hv_fl:
                for i in range(1, sc_n):
                    tmp_swap = sc_buf[i]; fk_a[0] = sc_a[i]; fk_b[0] = sc_b[i]; fk_c[0] = sc_c[i]; c_i = sc_d[i]
                    j = i - 1
                    while j >= 0 and (
                        sc_a[j] < fk_a[0] or (sc_a[j] == fk_a[0] and (
                            sc_b[j] < fk_b[0] or (sc_b[j] == fk_b[0] and (
                                sc_c[j] < fk_c[0] or (sc_c[j] == fk_c[0] and sc_d[j] < c_i)
                            ))
                        ))
                    ):
                        sc_buf[j + 1] = sc_buf[j]; sc_a[j + 1] = sc_a[j]; sc_b[j + 1] = sc_b[j]; sc_c[j + 1] = sc_c[j]; sc_d[j + 1] = sc_d[j]
                        j -= 1
                    sc_buf[j + 1] = tmp_swap; sc_a[j + 1] = fk_a[0]; sc_b[j + 1] = fk_b[0]; sc_c[j + 1] = fk_c[0]; sc_d[j + 1] = c_i
                if n_raw < MAX_ROLL_CANDS:
                    for i in range(5): raw_idxs[n_raw][i] = sc_buf[i]
                    raw_lens[n_raw] = 5; n_raw += 1
                if forced_idx >= 0:
                    has_fc_in_s = 0; has_fc_in_top5 = 0
                    for i in range(sc_n):
                        if sc_buf[i] == forced_idx: has_fc_in_s = 1
                    for i in range(5):
                        if sc_buf[i] == forced_idx: has_fc_in_top5 = 1
                    if has_fc_in_s and (not has_fc_in_top5) and n_raw < MAX_ROLL_CANDS:
                        for i in range(4): raw_idxs[n_raw][i] = sc_buf[i]
                        raw_idxs[n_raw][4] = forced_idx
                        raw_lens[n_raw] = 5; n_raw += 1
                if has_rtb:
                    nf_n = 0
                    for i in range(sc_n):
                        if not _card_is_face(&hand_cards[sc_buf[i]], pareidolia, 0):
                            nf_buf[nf_n] = sc_buf[i]; nf_n += 1
                    if nf_n > 5 and n_raw < MAX_ROLL_CANDS:
                        for i in range(5): raw_idxs[n_raw][i] = nf_buf[i]
                        raw_lens[n_raw] = 5; n_raw += 1

    # 2. Rank groups
    cdef int grp_idx[15][8]
    cdef int grp_len[15]
    cdef int grp_live[15]
    for i in range(15):
        grp_len[i] = 0; grp_live[i] = 0
    for i in range(n_vis):
        k = vis_idxs[i]
        if hand_cards[k].enh != ENH_STONE and (2 <= hand_cards[k].rank_id <= 14):
            rk = hand_cards[k].rank_id
            if grp_len[rk] < 8:
                grp_idx[rk][grp_len[rk]] = k
                grp_len[rk] += 1
                if not hand_cards[k].debuff:
                    grp_live[rk] += 1

    # Sort held-value (Steel/Blue/Gold/Baron-K/STM-Q) cards LAST inside each rank group
    cdef int g_k1, g_k2, g_s1, g_s2
    for rk in range(2, 15):
        if grp_len[rk] > 1:
            for i in range(1, grp_len[rk]):
                g_k1 = grp_idx[rk][i]
                g_s1 = (
                    (-_hv_pen_c(&hand_cards[g_k1], has_baron, has_stm)) * 100000
                    + (0 if hand_cards[g_k1].debuff else 10000)
                    + (1000 if ((not hand_cards[g_k1].debuff) and (hand_cards[g_k1].enh == ENH_GLASS or hand_cards[g_k1].edition == ED_POLY or hand_cards[g_k1].edition == ED_HOLO or hand_cards[g_k1].seal == SEAL_RED)) else 0)
                    + hand_cards[g_k1].bonus_chips
                )
                j = i - 1
                while j >= 0:
                    g_k2 = grp_idx[rk][j]
                    g_s2 = (
                        (-_hv_pen_c(&hand_cards[g_k2], has_baron, has_stm)) * 100000
                        + (0 if hand_cards[g_k2].debuff else 10000)
                        + (1000 if ((not hand_cards[g_k2].debuff) and (hand_cards[g_k2].enh == ENH_GLASS or hand_cards[g_k2].edition == ED_POLY or hand_cards[g_k2].edition == ED_HOLO or hand_cards[g_k2].seal == SEAL_RED)) else 0)
                        + hand_cards[g_k2].bonus_chips
                    )
                    if g_s2 < g_s1:
                        grp_idx[rk][j + 1] = g_k2
                        j -= 1
                    else:
                        break
                grp_idx[rk][j + 1] = g_k1

    cdef int groups_rk[14]
    cdef int n_groups = 0
    for rk in range(14, 1, -1):
        if grp_len[rk] > 0:
            groups_rk[n_groups] = rk
            n_groups += 1
    for i in range(1, n_groups):
        c_i = groups_rk[i]
        j = i - 1
        while j >= 0 and (
            grp_len[groups_rk[j]] < grp_len[c_i]
            or (grp_len[groups_rk[j]] == grp_len[c_i] and (
                grp_live[groups_rk[j]] < grp_live[c_i]
                or (grp_live[groups_rk[j]] == grp_live[c_i] and groups_rk[j] < c_i)
            ))
        ):
            groups_rk[j + 1] = groups_rk[j]
            j -= 1
        groups_rk[j + 1] = c_i

    cdef int p0_sl[2]
    cdef int p1_sl[2]
    cdef int pb_sl[2]
    cdef int pb_vars[2][2]
    cdef int n_pb_vars, _pv
    cdef int tmp_pair[2]
    cdef int g_rk, g_len, cl_c, oth_c, n_reds_p, n_blks_p
    cdef int red_buf[8]
    cdef int blk_buf[8]
    cdef int vis_sorted_bc[MAX_ROLL_CARDS]
    cdef int trash_k[3]
    cdef int red_dump[3]
    cdef int n_tk, n_rd
    cdef unsigned int used_r_mask, other_pr_mask
    cdef EvalOutC ev_chk
    cdef CardC chk_cards[5]
    cdef bint found_sd_p, is_blk, has_clean_pair

    for i in range(n_vis):
        vis_sorted_bc[i] = vis_idxs[i]
    for i in range(1, n_vis):
        tmp_swap = vis_sorted_bc[i]
        j = i - 1
        while j >= 0 and hand_cards[vis_sorted_bc[j]].base_chips > hand_cards[tmp_swap].base_chips:
            vis_sorted_bc[j + 1] = vis_sorted_bc[j]; j -= 1
        vis_sorted_bc[j + 1] = tmp_swap

    cdef int _pi, _pj, r0, r1, f_rk, o_rk, fh_n
    cdef int g_raw[8]
    cdef bint has_hv_g
    if n_groups > 0:
        r0 = groups_rk[0]
        if n_raw < MAX_ROLL_CANDS:
            tmp_n = 5 if grp_len[r0] >= 5 else grp_len[r0]
            for j in range(tmp_n): raw_idxs[n_raw][j] = grp_idx[r0][j]
            if n_groups > 1 and tmp_n + grp_len[groups_rk[1]] <= 5:
                r1 = groups_rk[1]
                for j in range(grp_len[r1]):
                    raw_idxs[n_raw][tmp_n] = grp_idx[r1][j]; tmp_n += 1
            elif n_groups > 1 and tmp_n == 3 and grp_len[groups_rk[1]] >= 2:
                r1 = groups_rk[1]
                raw_idxs[n_raw][3] = grp_idx[r1][0]; raw_idxs[n_raw][4] = grp_idx[r1][1]; tmp_n = 5
            raw_lens[n_raw] = tmp_n; n_raw += 1
        if forced_idx >= 0 and (not hand_cards[forced_idx].hidden) and hand_cards[forced_idx].enh != ENH_STONE and (2 <= hand_cards[forced_idx].rank_id <= 14):
            f_rk = hand_cards[forced_idx].rank_id
            if grp_len[f_rk] >= 5 and n_raw < MAX_ROLL_CANDS:
                raw_idxs[n_raw][0] = forced_idx; fh_n = 1
                for j in range(grp_len[f_rk]):
                    if grp_idx[f_rk][j] != forced_idx and fh_n < 5:
                        raw_idxs[n_raw][fh_n] = grp_idx[f_rk][j]; fh_n += 1
                raw_lens[n_raw] = fh_n; n_raw += 1
            if grp_len[f_rk] >= 3 and n_raw < MAX_ROLL_CANDS:
                for i in range(n_groups):
                    o_rk = groups_rk[i]
                    if o_rk != f_rk and grp_len[o_rk] >= 2:
                        raw_idxs[n_raw][0] = forced_idx; fh_n = 1
                        for j in range(grp_len[f_rk]):
                            if grp_idx[f_rk][j] != forced_idx and fh_n < 3:
                                raw_idxs[n_raw][fh_n] = grp_idx[f_rk][j]; fh_n += 1
                        raw_idxs[n_raw][3] = grp_idx[o_rk][0]; raw_idxs[n_raw][4] = grp_idx[o_rk][1]
                        raw_lens[n_raw] = 5; n_raw += 1
                        break
            if grp_len[f_rk] >= 2 and n_raw < MAX_ROLL_CANDS:
                for i in range(n_groups):
                    o_rk = groups_rk[i]
                    if o_rk != f_rk and grp_len[o_rk] >= 3:
                        raw_idxs[n_raw][0] = grp_idx[o_rk][0]; raw_idxs[n_raw][1] = grp_idx[o_rk][1]; raw_idxs[n_raw][2] = grp_idx[o_rk][2]
                        raw_idxs[n_raw][3] = forced_idx; fh_n = 4
                        for j in range(grp_len[f_rk]):
                            if grp_idx[f_rk][j] != forced_idx:
                                raw_idxs[n_raw][4] = grp_idx[f_rk][j]; fh_n = 5; break
                        raw_lens[n_raw] = fh_n; n_raw += 1
                        break
        if grp_len[r0] >= 3 and n_raw < MAX_ROLL_CANDS:
            for j in range(3): raw_idxs[n_raw][j] = grp_idx[r0][j]
            raw_lens[n_raw] = 3; n_raw += 1
            has_hv_g = 0
            for j in range(grp_len[r0]):
                g_raw[j] = grp_idx[r0][j]
                if _hv_pen_c(&hand_cards[g_raw[j]], has_baron, has_stm) > 0: has_hv_g = 1
            if has_hv_g:
                for i in range(1, grp_len[r0]):
                    g_k1 = g_raw[i]
                    g_s1 = (0 if hand_cards[g_k1].debuff else 10000) + (1000 if ((not hand_cards[g_k1].debuff) and (hand_cards[g_k1].enh == ENH_GLASS or hand_cards[g_k1].edition == ED_POLY or hand_cards[g_k1].edition == ED_HOLO or hand_cards[g_k1].seal == SEAL_RED)) else 0) + hand_cards[g_k1].bonus_chips
                    j = i - 1
                    while j >= 0:
                        g_k2 = g_raw[j]
                        g_s2 = (0 if hand_cards[g_k2].debuff else 10000) + (1000 if ((not hand_cards[g_k2].debuff) and (hand_cards[g_k2].enh == ENH_GLASS or hand_cards[g_k2].edition == ED_POLY or hand_cards[g_k2].edition == ED_HOLO or hand_cards[g_k2].seal == SEAL_RED)) else 0) + hand_cards[g_k2].bonus_chips
                        if g_s2 < g_s1: g_raw[j + 1] = g_k2; j -= 1
                        else: break
                    g_raw[j + 1] = g_k1
                if n_raw < MAX_ROLL_CANDS:
                    raw_idxs[n_raw][0] = g_raw[0]; raw_idxs[n_raw][1] = g_raw[1]; raw_lens[n_raw] = 2; n_raw += 1
                if n_raw < MAX_ROLL_CANDS:
                    for j in range(3): raw_idxs[n_raw][j] = g_raw[j]
                    raw_lens[n_raw] = 3; n_raw += 1
                if grp_len[r0] >= 4 and n_raw < MAX_ROLL_CANDS:
                    for j in range(4): raw_idxs[n_raw][j] = g_raw[j]
                    raw_lens[n_raw] = 4; n_raw += 1
        if grp_len[r0] >= 4 and n_raw < MAX_ROLL_CANDS:
            for j in range(4): raw_idxs[n_raw][j] = grp_idx[r0][j]
            raw_lens[n_raw] = 4; n_raw += 1
        if n_groups > 1 and grp_len[groups_rk[1]] >= 3 and n_raw < MAX_ROLL_CANDS:
            r1 = groups_rk[1]
            for j in range(3): raw_idxs[n_raw][j] = grp_idx[r1][j]
            raw_lens[n_raw] = 3; n_raw += 1
            has_hv_g = 0
            for j in range(grp_len[r1]):
                g_raw[j] = grp_idx[r1][j]
                if _hv_pen_c(&hand_cards[g_raw[j]], has_baron, has_stm) > 0: has_hv_g = 1
            if has_hv_g:
                for i in range(1, grp_len[r1]):
                    g_k1 = g_raw[i]
                    g_s1 = (0 if hand_cards[g_k1].debuff else 10000) + (1000 if ((not hand_cards[g_k1].debuff) and (hand_cards[g_k1].enh == ENH_GLASS or hand_cards[g_k1].edition == ED_POLY or hand_cards[g_k1].edition == ED_HOLO or hand_cards[g_k1].seal == SEAL_RED)) else 0) + hand_cards[g_k1].bonus_chips
                    j = i - 1
                    while j >= 0:
                        g_k2 = g_raw[j]
                        g_s2 = (0 if hand_cards[g_k2].debuff else 10000) + (1000 if ((not hand_cards[g_k2].debuff) and (hand_cards[g_k2].enh == ENH_GLASS or hand_cards[g_k2].edition == ED_POLY or hand_cards[g_k2].edition == ED_HOLO or hand_cards[g_k2].seal == SEAL_RED)) else 0) + hand_cards[g_k2].bonus_chips
                        if g_s2 < g_s1: g_raw[j + 1] = g_k2; j -= 1
                        else: break
                    g_raw[j + 1] = g_k1
                if n_raw < MAX_ROLL_CANDS:
                    raw_idxs[n_raw][0] = g_raw[0]; raw_idxs[n_raw][1] = g_raw[1]; raw_lens[n_raw] = 2; n_raw += 1
                if n_raw < MAX_ROLL_CANDS:
                    for j in range(3): raw_idxs[n_raw][j] = g_raw[j]
                    raw_lens[n_raw] = 3; n_raw += 1

        if grp_len[r0] >= 2:
            # _pair_slice_sim on groups[0]
            found_sd_p = 0
            if has_sd:
                for _pi in range(grp_len[r0]):
                    cl_c = grp_idx[r0][_pi]
                    if (not hand_cards[cl_c].debuff) and _card_is_suit(&hand_cards[cl_c], SUIT_CLUBS, has_sm, 0):
                        for _pj in range(grp_len[r0]):
                            oth_c = grp_idx[r0][_pj]
                            if oth_c != cl_c and (not hand_cards[oth_c].debuff) and (
                                _card_is_suit(&hand_cards[oth_c], SUIT_HEARTS, has_sm, 0)
                                or _card_is_suit(&hand_cards[oth_c], SUIT_DIAMONDS, has_sm, 0)
                                or _card_is_suit(&hand_cards[oth_c], SUIT_SPADES, has_sm, 0)
                            ):
                                p0_sl[0] = cl_c; p0_sl[1] = oth_c
                                found_sd_p = 1
                                break
                        if found_sd_p: break
            if not found_sd_p and has_bb:
                n_reds_p = 0; n_blks_p = 0
                for _pi in range(grp_len[r0]):
                    k = grp_idx[r0][_pi]
                    if not (_card_is_suit(&hand_cards[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&hand_cards[k], SUIT_SPADES, has_sm, 1)):
                        red_buf[n_reds_p] = k; n_reds_p += 1
                    else:
                        blk_buf[n_blks_p] = k; n_blks_p += 1
                if n_reds_p > 0:
                    tmp_pair[0] = red_buf[0]
                    tmp_pair[1] = red_buf[1] if n_reds_p >= 2 else blk_buf[0]
                    p0_sl[0] = tmp_pair[0]; p0_sl[1] = tmp_pair[1]
                    found_sd_p = 1
            if not found_sd_p:
                p0_sl[0] = grp_idx[r0][0]; p0_sl[1] = grp_idx[r0][1]

            if n_raw < MAX_ROLL_CANDS:
                raw_idxs[n_raw][0] = p0_sl[0]; raw_idxs[n_raw][1] = p0_sl[1]
                raw_lens[n_raw] = 2; n_raw += 1

            other_pr_mask = 0U
            for i in range(1, n_groups):
                if grp_len[groups_rk[i]] >= 2:
                    other_pr_mask |= (1U << groups_rk[i])

            if has_bb and (not has_sq) and (not has_half) and n_raw < MAX_ROLL_CANDS:
                used_r_mask = (1U << r0)
                n_rd = 0
                for i in range(n_vis):
                    k = vis_sorted_bc[i]
                    if hand_cards[k].enh == ENH_STONE or (hand_cards[k].rank_id < 0 or hand_cards[k].rank_id >= 32) or ((used_r_mask >> hand_cards[k].rank_id) & 1U) or ((other_pr_mask >> hand_cards[k].rank_id) & 1U):
                        continue
                    if hand_cards[k].enh == ENH_STEEL or hand_cards[k].seal == SEAL_BLUE or hand_cards[k].enh == ENH_GOLD:
                        continue
                    if _card_is_suit(&hand_cards[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&hand_cards[k], SUIT_SPADES, has_sm, 1):
                        continue
                    used_r_mask |= (1U << hand_cards[k].rank_id)
                    red_dump[n_rd] = k; n_rd += 1
                    if n_rd == 3: break
                if n_rd > 0:
                    raw_idxs[n_raw][0] = p0_sl[0]; raw_idxs[n_raw][1] = p0_sl[1]
                    for j in range(n_rd): raw_idxs[n_raw][2 + j] = red_dump[j]
                    raw_lens[n_raw] = 2 + n_rd; n_raw += 1

            if st.discards_left == 0 and (not has_bb) and n_vis >= 4 and n_raw < MAX_ROLL_CANDS:
                used_r_mask = (1U << r0)
                n_tk = 0
                for i in range(n_vis):
                    k = vis_sorted_bc[i]
                    if hand_cards[k].enh == ENH_STONE or (hand_cards[k].rank_id < 0 or hand_cards[k].rank_id >= 32) or ((used_r_mask >> hand_cards[k].rank_id) & 1U) or ((other_pr_mask >> hand_cards[k].rank_id) & 1U):
                        continue
                    if hand_cards[k].enh == ENH_STEEL or hand_cards[k].seal == SEAL_BLUE or hand_cards[k].enh == ENH_GOLD:
                        continue
                    used_r_mask |= (1U << hand_cards[k].rank_id)
                    trash_k[n_tk] = k; n_tk += 1
                    if n_tk == 3: break
                if n_tk > 0:
                    chk_cards[0] = hand_cards[p0_sl[0]]; chk_cards[1] = hand_cards[p0_sl[1]]
                    for j in range(n_tk): chk_cards[2 + j] = hand_cards[trash_k[j]]
                    _evaluate_hand_c(chk_cards, 2 + n_tk, has_ff, has_sc, has_sm, 0, 0, &ev_chk)
                    if ev_chk.top_id == HAND_PAIR:
                        raw_idxs[n_raw][0] = p0_sl[0]; raw_idxs[n_raw][1] = p0_sl[1]
                        for j in range(n_tk): raw_idxs[n_raw][2 + j] = trash_k[j]
                        raw_lens[n_raw] = 2 + n_tk; n_raw += 1
                    has_hv_g = 0
                    for j in range(grp_len[r0]):
                        if _hv_pen_c(&hand_cards[grp_idx[r0][j]], has_baron, has_stm) > 0:
                            has_hv_g = 1
                            break
                    if has_hv_g and n_raw < MAX_ROLL_CANDS:
                        for i in range(1, n_groups):
                            g_rk = groups_rk[i]; g_len = grp_len[g_rk]
                            if g_len < 2:
                                continue
                            is_blk = 1
                            for j in range(g_len):
                                if _hv_pen_c(&hand_cards[grp_idx[g_rk][j]], has_baron, has_stm) > 0:
                                    is_blk = 0
                                    break
                            if is_blk:
                                found_sd_p = 0
                                if has_sd:
                                    for _pi in range(g_len):
                                        cl_c = grp_idx[g_rk][_pi]
                                        if (not hand_cards[cl_c].debuff) and _card_is_suit(&hand_cards[cl_c], SUIT_CLUBS, has_sm, 0):
                                            for _pj in range(g_len):
                                                oth_c = grp_idx[g_rk][_pj]
                                                if oth_c != cl_c and (not hand_cards[oth_c].debuff) and (
                                                    _card_is_suit(&hand_cards[oth_c], SUIT_HEARTS, has_sm, 0)
                                                    or _card_is_suit(&hand_cards[oth_c], SUIT_DIAMONDS, has_sm, 0)
                                                    or _card_is_suit(&hand_cards[oth_c], SUIT_SPADES, has_sm, 0)
                                                ):
                                                    pb_sl[0] = cl_c; pb_sl[1] = oth_c; found_sd_p = 1; break
                                            if found_sd_p: break
                                if not found_sd_p:
                                    pb_sl[0] = grp_idx[g_rk][0]; pb_sl[1] = grp_idx[g_rk][1]
                                chk_cards[0] = hand_cards[pb_sl[0]]; chk_cards[1] = hand_cards[pb_sl[1]]
                                for j in range(n_tk): chk_cards[2 + j] = hand_cards[trash_k[j]]
                                _evaluate_hand_c(chk_cards, 2 + n_tk, has_ff, has_sc, has_sm, 0, 0, &ev_chk)
                                if ev_chk.top_id == HAND_PAIR:
                                    raw_idxs[n_raw][0] = pb_sl[0]; raw_idxs[n_raw][1] = pb_sl[1]
                                    for j in range(n_tk): raw_idxs[n_raw][2 + j] = trash_k[j]
                                    raw_lens[n_raw] = 2 + n_tk; n_raw += 1
                                break

            if has_sq and n_vis >= 4 and n_raw < MAX_ROLL_CANDS:
                raw_idxs[n_raw][0] = p0_sl[0]; raw_idxs[n_raw][1] = p0_sl[1]
                tmp_n = 2
                # sort vis by (blue/steel/gold, base_chips) asc
                for i in range(n_vis):
                    sc_buf[i] = vis_idxs[i]
                    k = sc_buf[i]
                    sc_a[i] = 1 if (hand_cards[k].seal == SEAL_BLUE or hand_cards[k].enh == ENH_STEEL or hand_cards[k].enh == ENH_GOLD) else 0
                    sc_b[i] = hand_cards[k].base_chips
                for i in range(1, n_vis):
                    tmp_swap = sc_buf[i]; fk_a[0] = sc_a[i]; fk_b[0] = sc_b[i]
                    j = i - 1
                    while j >= 0 and (sc_a[j] > fk_a[0] or (sc_a[j] == fk_a[0] and sc_b[j] > fk_b[0])):
                        sc_buf[j + 1] = sc_buf[j]; sc_a[j + 1] = sc_a[j]; sc_b[j + 1] = sc_b[j]; j -= 1
                    sc_buf[j + 1] = tmp_swap; sc_a[j + 1] = fk_a[0]; sc_b[j + 1] = fk_b[0]
                for i in range(n_vis):
                    k = sc_buf[i]
                    if k != p0_sl[0] and k != p0_sl[1]:
                        raw_idxs[n_raw][tmp_n] = k; tmp_n += 1
                        if tmp_n == 4: break
                raw_lens[n_raw] = tmp_n; n_raw += 1

            if has_bb:
                for i in range(3 if n_groups >= 3 else n_groups):
                    g_rk = groups_rk[i]; g_len = grp_len[g_rk]
                    if g_len < 2: continue
                    # Build pb_variants: [0] = _pair_slice_sim(g_bb), optional [1] = g_reds_bb[:2] when g_len >= 3 and len(g_reds_bb) >= 2
                    n_reds_p = 0; n_blks_p = 0
                    for _pi in range(g_len):
                        k = grp_idx[g_rk][_pi]
                        if not (_card_is_suit(&hand_cards[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&hand_cards[k], SUIT_SPADES, has_sm, 1)):
                            red_buf[n_reds_p] = k; n_reds_p += 1
                        else:
                            blk_buf[n_blks_p] = k; n_blks_p += 1
                    found_sd_p = 0
                    if has_sd:
                        for _pi in range(g_len):
                            cl_c = grp_idx[g_rk][_pi]
                            if (not hand_cards[cl_c].debuff) and _card_is_suit(&hand_cards[cl_c], SUIT_CLUBS, has_sm, 0):
                                for _pj in range(g_len):
                                    oth_c = grp_idx[g_rk][_pj]
                                    if oth_c != cl_c and (not hand_cards[oth_c].debuff) and (
                                        _card_is_suit(&hand_cards[oth_c], SUIT_HEARTS, has_sm, 0)
                                        or _card_is_suit(&hand_cards[oth_c], SUIT_DIAMONDS, has_sm, 0)
                                        or _card_is_suit(&hand_cards[oth_c], SUIT_SPADES, has_sm, 0)
                                    ):
                                        pb_vars[0][0] = cl_c; pb_vars[0][1] = oth_c; found_sd_p = 1; break
                                if found_sd_p: break
                    if not found_sd_p:
                        if n_reds_p > 0:
                            pb_vars[0][0] = red_buf[0]
                            pb_vars[0][1] = red_buf[1] if n_reds_p >= 2 else blk_buf[0]
                        else:
                            pb_vars[0][0] = grp_idx[g_rk][0]; pb_vars[0][1] = grp_idx[g_rk][1]
                    n_pb_vars = 1
                    if g_len >= 3 and n_reds_p >= 2:
                        pb_vars[1][0] = red_buf[0]; pb_vars[1][1] = red_buf[1]
                        n_pb_vars = 2
                    for _pv in range(n_pb_vars):
                        if n_raw < MAX_ROLL_CANDS:
                            pb_sl[0] = pb_vars[_pv][0]; pb_sl[1] = pb_vars[_pv][1]
                            raw_idxs[n_raw][0] = pb_sl[0]; raw_idxs[n_raw][1] = pb_sl[1]
                            tmp_n = 2
                            for _pj in range(n_vis):
                                k = vis_idxs[_pj]
                                if k != pb_sl[0] and k != pb_sl[1] and hand_cards[k].seal != SEAL_BLUE:
                                    if not (_card_is_suit(&hand_cards[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&hand_cards[k], SUIT_SPADES, has_sm, 1)):
                                        raw_idxs[n_raw][tmp_n] = k; tmp_n += 1
                                        if tmp_n == 5: break
                            raw_lens[n_raw] = tmp_n; n_raw += 1

        if n_groups >= 2 and grp_len[groups_rk[1]] >= 2:
            r1 = groups_rk[1]
            found_sd_p = 0
            if has_sd:
                for _pi in range(grp_len[r1]):
                    cl_c = grp_idx[r1][_pi]
                    if (not hand_cards[cl_c].debuff) and _card_is_suit(&hand_cards[cl_c], SUIT_CLUBS, has_sm, 0):
                        for _pj in range(grp_len[r1]):
                            oth_c = grp_idx[r1][_pj]
                            if oth_c != cl_c and (not hand_cards[oth_c].debuff) and (
                                _card_is_suit(&hand_cards[oth_c], SUIT_HEARTS, has_sm, 0)
                                or _card_is_suit(&hand_cards[oth_c], SUIT_DIAMONDS, has_sm, 0)
                                or _card_is_suit(&hand_cards[oth_c], SUIT_SPADES, has_sm, 0)
                            ):
                                p1_sl[0] = cl_c; p1_sl[1] = oth_c; found_sd_p = 1; break
                        if found_sd_p: break
            if not found_sd_p and has_bb:
                n_reds_p = 0; n_blks_p = 0
                for _pi in range(grp_len[r1]):
                    k = grp_idx[r1][_pi]
                    if not (_card_is_suit(&hand_cards[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&hand_cards[k], SUIT_SPADES, has_sm, 1)):
                        red_buf[n_reds_p] = k; n_reds_p += 1
                    else:
                        blk_buf[n_blks_p] = k; n_blks_p += 1
                if n_reds_p > 0:
                    p1_sl[0] = red_buf[0]
                    p1_sl[1] = red_buf[1] if n_reds_p >= 2 else blk_buf[0]
                    found_sd_p = 1
            if not found_sd_p:
                p1_sl[0] = grp_idx[r1][0]; p1_sl[1] = grp_idx[r1][1]
            if n_raw < MAX_ROLL_CANDS:
                raw_idxs[n_raw][0] = p0_sl[0]; raw_idxs[n_raw][1] = p0_sl[1]
                raw_idxs[n_raw][2] = p1_sl[0]; raw_idxs[n_raw][3] = p1_sl[1]
                raw_lens[n_raw] = 4; n_raw += 1
            if n_raw < MAX_ROLL_CANDS:
                raw_idxs[n_raw][0] = p1_sl[0]; raw_idxs[n_raw][1] = p1_sl[1]
                raw_lens[n_raw] = 2; n_raw += 1

        if has_sd and n_groups >= 3 and n_raw < MAX_ROLL_CANDS:
            for i in range(2, n_groups):
                g_rk = groups_rk[i]
                if grp_len[g_rk] >= 2:
                    found_sd_p = 0
                    for _pi in range(grp_len[g_rk]):
                        cl_c = grp_idx[g_rk][_pi]
                        if (not hand_cards[cl_c].debuff) and _card_is_suit(&hand_cards[cl_c], SUIT_CLUBS, has_sm, 0):
                            for _pj in range(grp_len[g_rk]):
                                oth_c = grp_idx[g_rk][_pj]
                                if oth_c != cl_c and (not hand_cards[oth_c].debuff) and (
                                    _card_is_suit(&hand_cards[oth_c], SUIT_HEARTS, has_sm, 0)
                                    or _card_is_suit(&hand_cards[oth_c], SUIT_DIAMONDS, has_sm, 0)
                                    or _card_is_suit(&hand_cards[oth_c], SUIT_SPADES, has_sm, 0)
                                ):
                                    raw_idxs[n_raw][0] = cl_c; raw_idxs[n_raw][1] = oth_c
                                    raw_lens[n_raw] = 2; n_raw += 1; found_sd_p = 1; break
                            if found_sd_p: break
                    if found_sd_p: break

        if has_rtb and n_raw < MAX_ROLL_CANDS:
            for i in range(n_groups):
                g_rk = groups_rk[i]
                if grp_len[g_rk] >= 2 and (not _card_is_face(&hand_cards[grp_idx[g_rk][0]], pareidolia, 0)):
                    raw_idxs[n_raw][0] = grp_idx[g_rk][0]; raw_idxs[n_raw][1] = grp_idx[g_rk][1]
                    raw_lens[n_raw] = 2; n_raw += 1; break

    # 3. Straights (prefer non-held-value representative per rank + raw max-score fallback for lethal)
    cdef int best_by_rid[15]
    cdef int best_rid_sc[15]
    cdef int best_by_rid_raw[15]
    cdef int best_rid_raw_sc[15]
    cdef int seq_c[5]
    cdef int seq_n = 0, last_r = -1, r_try, cr_i, cur_rid_sc, cur_rid_raw_sc, str_pass
    for i in range(15):
        best_by_rid[i] = -1
        best_rid_sc[i] = -2000000000
        best_by_rid_raw[i] = -1
        best_rid_raw_sc[i] = -2000000000
    for i in range(n_vis):
        k = vis_idxs[i]
        if hand_cards[k].enh != ENH_STONE and (2 <= hand_cards[k].rank_id <= 14):
            rk = hand_cards[k].rank_id
            cur_rid_raw_sc = (
                (0 if hand_cards[k].debuff else 10000)
                + (1000 if ((not hand_cards[k].debuff) and (hand_cards[k].enh == ENH_GLASS or hand_cards[k].edition == ED_POLY or hand_cards[k].edition == ED_HOLO or hand_cards[k].seal == SEAL_RED)) else 0)
                + hand_cards[k].bonus_chips
            )
            cur_rid_sc = (-_hv_pen_c(&hand_cards[k], has_baron, has_stm)) * 100000 + cur_rid_raw_sc
            if best_by_rid[rk] < 0 or cur_rid_sc > best_rid_sc[rk]:
                best_by_rid[rk] = k
                best_rid_sc[rk] = cur_rid_sc
            if best_by_rid_raw[rk] < 0 or cur_rid_raw_sc > best_rid_raw_sc[rk]:
                best_by_rid_raw[rk] = k
                best_rid_raw_sc[rk] = cur_rid_raw_sc
    req_s = 4 if has_ff else 5
    max_gap = 2 if has_sc else 1
    cdef int r_hi_f, rk_l_f
    cdef bint has_fc_seq
    for str_pass in range(2):
        seq_n = 0; last_r = -1
        for r_try in range(14, 0, -1):
            cr_i = (best_by_rid[14 if r_try == 1 else r_try] if str_pass == 0 else best_by_rid_raw[14 if r_try == 1 else r_try])
            if cr_i < 0: continue
            if last_r < 0 or (1 <= (last_r - r_try) <= max_gap):
                seq_c[seq_n] = cr_i; seq_n += 1; last_r = r_try
                if seq_n == req_s:
                    if n_raw < MAX_ROLL_CANDS:
                        for j in range(req_s): raw_idxs[n_raw][j] = seq_c[j]
                        raw_lens[n_raw] = req_s; n_raw += 1
                    break
            else:
                seq_c[0] = cr_i; seq_n = 1; last_r = r_try
    if forced_idx >= 0 and (not hand_cards[forced_idx].hidden) and hand_cards[forced_idx].enh != ENH_STONE and (2 <= hand_cards[forced_idx].rank_id <= 14) and n_raw < MAX_ROLL_CANDS:
        f_rk = hand_cards[forced_idx].rank_id
        for r_hi_f in range(14, req_s - 1, -1):
            cr_i = forced_idx if r_hi_f == f_rk else best_by_rid[r_hi_f]
            if cr_i < 0: continue
            seq_c[0] = cr_i; seq_n = 1; last_r = r_hi_f
            has_fc_seq = (cr_i == forced_idx)
            for r_try in range(r_hi_f - 1, 0, -1):
                if r_try == 1 and r_hi_f == 14: continue
                rk_l_f = 14 if r_try == 1 else r_try
                cr_i = forced_idx if rk_l_f == f_rk else best_by_rid[rk_l_f]
                if cr_i < 0: continue
                if not (1 <= (last_r - r_try) <= max_gap): break
                seq_c[seq_n] = cr_i; seq_n += 1; last_r = r_try
                if cr_i == forced_idx: has_fc_seq = 1
                if seq_n == req_s: break
            if seq_n == req_s and has_fc_seq:
                for j in range(req_s): raw_idxs[n_raw][j] = seq_c[j]
                raw_lens[n_raw] = req_s; n_raw += 1
                break

    # 4. High Card & Splash & Hidden & Forced
    cdef int best_hc_i = -1, best_hc_nf = -1
    cdef int deb_s_id = SUIT_NONE
    if st.effective_blind_active:
        if st.blind_key_id == BL_HEAD: deb_s_id = SUIT_HEARTS
        elif st.blind_key_id == BL_GOAD: deb_s_id = SUIT_SPADES
        elif st.blind_key_id == BL_WINDOW: deb_s_id = SUIT_DIAMONDS
        elif st.blind_key_id == BL_CLUB: deb_s_id = SUIT_CLUBS
    cdef int s_cnt_sim, min_sk, off_n, cyc_n
    cdef bint in_s_id[MAX_ROLL_CARDS]
    cdef int sp_buf[MAX_ROLL_CARDS]
    cdef int sp_p[MAX_ROLL_CARDS]
    cdef int sp_c[MAX_ROLL_CARDS]
    cdef int sp_cur_p, sp_cur_c
    cdef int bb_hc_buf[MAX_ROLL_CARDS]
    cdef int bb_hc_sc[MAX_ROLL_CARDS]
    cdef int n_bb_hc, hook_dump_n, hk_p_n, cur_hk_sc
    cdef int hv_k1, hv_k2

    cdef int best_hc_raw_i, hc_r_sc, best_hc_r_sc
    if n_vis > 0:
        best_hc_i = vis_idxs[0]
        best_hc_raw_i = vis_idxs[0]
        best_hc_r_sc = -2000000000
        for i in range(n_vis):
            k = vis_idxs[i]
            hc_r_sc = (
                (0 if hand_cards[k].debuff else 1000000)
                + (100000 if (has_photo and (not hand_cards[k].debuff) and _card_is_face(&hand_cards[k], pareidolia, 0)) else 0)
                + (10000 if ((not hand_cards[k].debuff) and (hand_cards[k].enh == ENH_GLASS or hand_cards[k].edition == ED_POLY or hand_cards[k].edition == ED_HOLO or hand_cards[k].seal == SEAL_RED)) else 0)
                + hand_cards[k].base_chips + hand_cards[k].bonus_chips
            )
            if hc_r_sc > best_hc_r_sc:
                best_hc_r_sc = hc_r_sc
                best_hc_raw_i = k
            if i == 0:
                continue
            hv_k1 = -_hv_pen_c(&hand_cards[k], has_baron, has_stm)
            hv_k2 = -_hv_pen_c(&hand_cards[best_hc_i], has_baron, has_stm)
            if (
                ((0 if hand_cards[k].debuff else 1) > (0 if hand_cards[best_hc_i].debuff else 1))
                or ((0 if hand_cards[k].debuff else 1) == (0 if hand_cards[best_hc_i].debuff else 1) and (
                    (1 if (has_photo and (not hand_cards[k].debuff) and _card_is_face(&hand_cards[k], pareidolia, 0)) else 0)
                    > (1 if (has_photo and (not hand_cards[best_hc_i].debuff) and _card_is_face(&hand_cards[best_hc_i], pareidolia, 0)) else 0)
                    or (
                        (1 if (has_photo and (not hand_cards[k].debuff) and _card_is_face(&hand_cards[k], pareidolia, 0)) else 0)
                        == (1 if (has_photo and (not hand_cards[best_hc_i].debuff) and _card_is_face(&hand_cards[best_hc_i], pareidolia, 0)) else 0)
                        and (
                            hv_k1 > hv_k2
                            or (hv_k1 == hv_k2 and hand_cards[k].base_chips > hand_cards[best_hc_i].base_chips)
                        )
                    )
                ))
            ):
                best_hc_i = k
        if n_raw < MAX_ROLL_CANDS:
            raw_idxs[n_raw][0] = best_hc_i; raw_lens[n_raw] = 1; n_raw += 1
        if best_hc_raw_i != best_hc_i and n_raw < MAX_ROLL_CANDS:
            raw_idxs[n_raw][0] = best_hc_raw_i; raw_lens[n_raw] = 1; n_raw += 1

        if has_bb:
            n_bb_hc = 0
            for i in range(n_vis):
                k = vis_idxs[i]
                if not (_card_is_suit(&hand_cards[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&hand_cards[k], SUIT_SPADES, has_sm, 1)):
                    bb_hc_buf[n_bb_hc] = k
                    bb_hc_sc[n_bb_hc] = _hv_pen_c(&hand_cards[k], has_baron, has_stm) * 1000 + (0 if hand_cards[k].debuff else 100) + hand_cards[k].base_chips
                    n_bb_hc += 1
            for i in range(1, n_bb_hc):
                tmp_swap = bb_hc_buf[i]; c_i = bb_hc_sc[i]; j = i - 1
                while j >= 0 and bb_hc_sc[j] > c_i:
                    bb_hc_buf[j + 1] = bb_hc_buf[j]; bb_hc_sc[j + 1] = bb_hc_sc[j]; j -= 1
                bb_hc_buf[j + 1] = tmp_swap; bb_hc_sc[j + 1] = c_i
            if 1 <= n_bb_hc <= 4:
                tmp_n = 1
                tmp_p[0] = best_hc_i
                for i in range(n_bb_hc):
                    if bb_hc_buf[i] != best_hc_i and tmp_n < 5:
                        tmp_p[tmp_n] = bb_hc_buf[i]; tmp_n += 1
                if tmp_n <= 5 and n_raw < MAX_ROLL_CANDS:
                    for i in range(tmp_n): raw_idxs[n_raw][i] = tmp_p[i]
                    raw_lens[n_raw] = tmp_n; n_raw += 1
                if n_raw < MAX_ROLL_CANDS:
                    for i in range(n_bb_hc): raw_idxs[n_raw][i] = bb_hc_buf[i]
                    raw_lens[n_raw] = n_bb_hc; n_raw += 1
            elif n_bb_hc == 5 and n_raw < MAX_ROLL_CANDS:
                for i in range(5): raw_idxs[n_raw][i] = bb_hc_buf[i]
                raw_lens[n_raw] = 5; n_raw += 1

            # The Hook 4/5-card dump leaving <= 2 held cards for guaranteed Blackboard 3x
            if is_hook and n_hand >= 4:
                hook_dump_n = n_hand - 2
                if hook_dump_n < 1: hook_dump_n = 1
                elif hook_dump_n > 5: hook_dump_n = 5
                hk_p_n = 0
                for i in range(n_vis):
                    k = vis_idxs[i]
                    cur_hk_sc = (
                        (0 if (not (_card_is_suit(&hand_cards[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&hand_cards[k], SUIT_SPADES, has_sm, 1))) else 10000)
                        + _hv_pen_c(&hand_cards[k], has_baron, has_stm) * 1000
                        + hand_cards[k].base_chips
                    )
                    bb_hc_buf[hk_p_n] = k; bb_hc_sc[hk_p_n] = cur_hk_sc; hk_p_n += 1
                for i in range(1, hk_p_n):
                    tmp_swap = bb_hc_buf[i]; c_i = bb_hc_sc[i]; j = i - 1
                    while j >= 0 and bb_hc_sc[j] > c_i:
                        bb_hc_buf[j + 1] = bb_hc_buf[j]; bb_hc_sc[j + 1] = bb_hc_sc[j]; j -= 1
                    bb_hc_buf[j + 1] = tmp_swap; bb_hc_sc[j + 1] = c_i
                if n_groups > 0 and grp_len[groups_rk[0]] >= 2 and hook_dump_n >= 3 and n_raw < MAX_ROLL_CANDS:
                    raw_idxs[n_raw][0] = p0_sl[0]; raw_idxs[n_raw][1] = p0_sl[1]
                    tmp_n = 2
                    for i in range(hk_p_n):
                        k = bb_hc_buf[i]
                        if k != p0_sl[0] and k != p0_sl[1]:
                            raw_idxs[n_raw][tmp_n] = k; tmp_n += 1
                            if tmp_n == hook_dump_n: break
                    raw_lens[n_raw] = tmp_n; n_raw += 1
                if hook_dump_n >= 2 and n_raw < MAX_ROLL_CANDS:
                    raw_idxs[n_raw][0] = best_hc_i
                    tmp_n = 1
                    for i in range(hk_p_n):
                        k = bb_hc_buf[i]
                        if k != best_hc_i:
                            raw_idxs[n_raw][tmp_n] = k; tmp_n += 1
                            if tmp_n == hook_dump_n: break
                    raw_lens[n_raw] = tmp_n; n_raw += 1
                if hk_p_n >= 4 and n_raw < MAX_ROLL_CANDS:
                    for i in range(4): raw_idxs[n_raw][i] = bb_hc_buf[i]
                    raw_lens[n_raw] = 4; n_raw += 1

        if has_rtb and n_raw < MAX_ROLL_CANDS:
            for i in range(n_vis):
                k = vis_idxs[i]
                if not _card_is_face(&hand_cards[k], pareidolia, 0):
                    if best_hc_nf < 0 or (
                        (0 if hand_cards[k].debuff else 1) > (0 if hand_cards[best_hc_nf].debuff else 1)
                        or ((0 if hand_cards[k].debuff else 1) == (0 if hand_cards[best_hc_nf].debuff else 1) and hand_cards[k].base_chips > hand_cards[best_hc_nf].base_chips)
                    ):
                        best_hc_nf = k
            if best_hc_nf >= 0:
                raw_idxs[n_raw][0] = best_hc_nf; raw_lens[n_raw] = 1; n_raw += 1

        if st.discards_left == 0 and st.hands_left >= 2 and (not has_bb):
            if mouth_rank_sim and n_raw < MAX_ROLL_CANDS:
                keep_mr_mask = 0ULL
                if n_groups > 0 and grp_len[groups_rk[0]] >= 2:
                    rk = groups_rk[0]
                    for i in range(grp_len[rk]):
                        keep_mr_mask |= (1ULL << grp_idx[rk][i])
                    if (mouth_oh_id == HAND_TWO_PAIR or mouth_oh_id == HAND_FULL_HOUSE) and n_groups >= 2 and grp_len[groups_rk[1]] >= 2:
                        rk = groups_rk[1]
                        for i in range(grp_len[rk]):
                            keep_mr_mask |= (1ULL << grp_idx[rk][i])
                off_n = 0
                for i in range(n_vis):
                    k = vis_sorted_bc[i]
                    if not ((keep_mr_mask >> k) & 1ULL):
                        raw_idxs[n_raw][off_n] = k; off_n += 1
                        if off_n == 5: break
                if off_n > 0:
                    raw_lens[n_raw] = off_n; n_raw += 1
            if mouth_straight_sim and n_raw < MAX_ROLL_CANDS:
                for i in range(15): rc_mh[i] = 0
                for i in range(n_vis):
                    k = vis_idxs[i]
                    if hand_cards[k].enh != ENH_STONE and (not hand_cards[k].debuff) and (2 <= hand_cards[k].rank_id <= 14):
                        rc_mh[hand_cards[k].rank_id] += 1
                w_span_mh = 7 if has_sc else 5
                best_cov_ms = -1; best_hi_ms = 14
                for hi_mh in range(14, 4, -1):
                    lo_mh = hi_mh - w_span_mh + 1
                    if lo_mh < 1: lo_mh = 1
                    cov_mh = 0
                    for r_it_mh in range(lo_mh, hi_mh + 1):
                        if rc_mh[14 if r_it_mh == 1 else r_it_mh] > 0:
                            cov_mh += 1
                    if cov_mh > best_cov_ms:
                        best_cov_ms = cov_mh; best_hi_ms = hi_mh
                if best_cov_ms >= 2:
                    lo_mh = best_hi_ms - w_span_mh + 1
                    if lo_mh < 1: lo_mh = 1
                    keep_mr_mask = 0ULL
                    for r_it_mh in range(lo_mh, best_hi_ms + 1):
                        rk_w_ms = 14 if r_it_mh == 1 else r_it_mh
                        best_crk_i = -1; best_crk_bc = -100000
                        for i in range(n_vis):
                            k = vis_idxs[i]
                            if hand_cards[k].enh != ENH_STONE and (not hand_cards[k].debuff) and hand_cards[k].rank_id == rk_w_ms:
                                if hand_cards[k].base_chips > best_crk_bc:
                                    best_crk_bc = hand_cards[k].base_chips; best_crk_i = k
                        if best_crk_i >= 0:
                            keep_mr_mask |= (1ULL << best_crk_i)
                    off_n = 0
                    for i in range(n_vis):
                        k = vis_sorted_bc[i]
                        if not ((keep_mr_mask >> k) & 1ULL):
                            raw_idxs[n_raw][off_n] = k; off_n += 1
                            if off_n == 5: break
                    if off_n > 0:
                        raw_lens[n_raw] = off_n; n_raw += 1

        if (
            st.discards_left == 0 and st.hands_left >= 2 and (not has_bb)
            and (mouth_flush_sim or not (st.effective_blind_active and (st.blind_key_id == BL_TOOTH or st.blind_key_id == BL_SERPENT or st.blind_key_id == BL_MOUTH)))
        ):
            if mouth_flush_sim or st.ante <= 2 or is_fl_prim or has_anc or has_tribe or eye_fl_piv_sim:
                for s_id in range(4):
                    if suit_list[s_id] == deb_s_id:
                        continue
                    s_cnt_sim = 0
                    for i in range(n_vis):
                        k = vis_idxs[i]
                        if (not hand_cards[k].debuff) and _card_is_suit(&hand_cards[k], suit_list[s_id], has_sm, 1):
                            in_s_id[i] = 1; s_cnt_sim += 1
                        else:
                            in_s_id[i] = 0
                    min_sk = 3 if (mouth_flush_sim or (has_anc and suit_list[s_id] == st.ancient_suit_id) or is_fl_prim or has_tribe or (eye_fl_piv_sim and has_ff)) else 4
                    if min_sk <= s_cnt_sim <= 4 and n_raw < MAX_ROLL_CANDS:
                        off_n = 0
                        for i in range(n_vis):
                            k = vis_sorted_bc[i]
                            if (hand_cards[k].debuff) or (not _card_is_suit(&hand_cards[k], suit_list[s_id], has_sm, 1)):
                                raw_idxs[n_raw][off_n] = k; off_n += 1
                                if off_n == 5: break
                        if off_n > 0:
                            raw_lens[n_raw] = off_n; n_raw += 1
            has_clean_pair = 0
            for i in range(n_groups):
                rk = groups_rk[i]
                if (
                    grp_len[rk] >= 2
                    and _hv_pen_c(&hand_cards[grp_idx[rk][0]], has_baron, has_stm) == 0
                    and _hv_pen_c(&hand_cards[grp_idx[rk][1]], has_baron, has_stm) == 0
                ):
                    has_clean_pair = 1
                    break
            if (not has_clean_pair) and n_vis >= 5 and n_raw < MAX_ROLL_CANDS:
                cyc_n = 0
                for i in range(n_vis):
                    k = vis_sorted_bc[i]
                    if hand_cards[k].enh != ENH_STEEL and hand_cards[k].seal != SEAL_BLUE and hand_cards[k].enh != ENH_GOLD:
                        raw_idxs[n_raw][cyc_n] = k; cyc_n += 1
                        if cyc_n == 4: break
                if cyc_n >= 2:
                    raw_lens[n_raw] = cyc_n; n_raw += 1

    if has_sp and n_vis >= 3:
        for i in range(n_vis):
            k = vis_idxs[i]
            sp_buf[i] = k
            sp_p[i] = (
                ((0 if hand_cards[k].debuff else 1) << 4)
                | ((0 if (has_rtb and (not hand_cards[k].debuff) and _card_is_face(&hand_cards[k], pareidolia, 0)) else 1) << 3)
                | ((1 if (hand_cards[k].enh == ENH_GLASS or hand_cards[k].edition == ED_POLY) else 0) << 2)
                | ((1 if (
                    hand_cards[k].edition == ED_HOLO
                    or hand_cards[k].edition == ED_FOIL
                    or hand_cards[k].enh == ENH_MULT
                    or hand_cards[k].enh == ENH_BONUS
                    or hand_cards[k].enh == ENH_STONE
                    or hand_cards[k].enh == ENH_LUCKY
                    or hand_cards[k].seal == SEAL_RED
                ) else 0) << 1)
                | (0 if (hand_cards[k].enh == ENH_STEEL or hand_cards[k].enh == ENH_GOLD or hand_cards[k].seal == SEAL_BLUE) else 1)
            )
            sp_c[i] = hand_cards[k].base_chips + hand_cards[k].bonus_chips
        for i in range(1, n_vis):
            tmp_swap = sp_buf[i]; sp_cur_p = sp_p[i]; sp_cur_c = sp_c[i]
            j = i - 1
            while j >= 0 and (sp_p[j] < sp_cur_p or (sp_p[j] == sp_cur_p and sp_c[j] < sp_cur_c)):
                sp_buf[j + 1] = sp_buf[j]; sp_p[j + 1] = sp_p[j]; sp_c[j + 1] = sp_c[j]
                j -= 1
            sp_buf[j + 1] = tmp_swap; sp_p[j + 1] = sp_cur_p; sp_c[j + 1] = sp_cur_c
        if n_raw < MAX_ROLL_CANDS:
            tmp_n = 5 if n_vis >= 5 else n_vis
            for i in range(tmp_n): raw_idxs[n_raw][i] = sp_buf[i]
            raw_lens[n_raw] = tmp_n; n_raw += 1
            if forced_idx >= 0 and n_raw < MAX_ROLL_CANDS:
                has_fc_in_top5 = 0
                for i in range(tmp_n):
                    if sp_buf[i] == forced_idx: has_fc_in_top5 = 1
                if not has_fc_in_top5:
                    raw_idxs[n_raw][0] = forced_idx; fh_n = 1
                    for i in range(n_vis):
                        if sp_buf[i] != forced_idx and fh_n < 5:
                            raw_idxs[n_raw][fh_n] = sp_buf[i]; fh_n += 1
                    raw_lens[n_raw] = fh_n; n_raw += 1
        if has_rtb and n_raw < MAX_ROLL_CANDS:
            nf_n = 0
            for i in range(n_vis):
                if not _card_is_face(&hand_cards[sp_buf[i]], pareidolia, 0):
                    nf_buf[nf_n] = sp_buf[i]; nf_n += 1
            if nf_n >= 3:
                tmp_n = 5 if nf_n >= 5 else nf_n
                for i in range(tmp_n): raw_idxs[n_raw][i] = nf_buf[i]
                raw_lens[n_raw] = tmp_n; n_raw += 1
                if forced_idx >= 0 and (not hand_cards[forced_idx].hidden) and (not _card_is_face(&hand_cards[forced_idx], pareidolia, 0)) and n_raw < MAX_ROLL_CANDS:
                    has_fc_in_top5 = 0
                    for i in range(tmp_n):
                        if nf_buf[i] == forced_idx: has_fc_in_top5 = 1
                    if not has_fc_in_top5:
                        raw_idxs[n_raw][0] = forced_idx; fh_n = 1
                        for i in range(nf_n):
                            if nf_buf[i] != forced_idx and fh_n < 5:
                                raw_idxs[n_raw][fh_n] = nf_buf[i]; fh_n += 1
                        raw_lens[n_raw] = fh_n; n_raw += 1
        if n_groups > 0 and grp_len[groups_rk[0]] >= 2 and n_raw < MAX_ROLL_CANDS:
            raw_idxs[n_raw][0] = p0_sl[0]; raw_idxs[n_raw][1] = p0_sl[1]
            tmp_n = 2
            for i in range(n_vis):
                k = sp_buf[i]
                if k != p0_sl[0] and k != p0_sl[1]:
                    raw_idxs[n_raw][tmp_n] = k; tmp_n += 1
                    if tmp_n == 5: break
            if tmp_n > 2:
                raw_lens[n_raw] = tmp_n; n_raw += 1

    # Clean Glass-free / nuke-preserving filler candidates on The Eye + Acrobat/Dusk (H >= 2)
    cdef int ng_vis[MAX_ROLL_CARDS]
    cdef int n_ng = 0, ng_best_i, ng_best_hv, ng_best_bc, cur_hv_e, cur_bc_e, ng_fl_n, ng_fl_all
    cdef unsigned long long top_grp_mask_e = 0ULL
    cdef int ng_grp_idx[15][8]
    cdef int ng_grp_len[15]
    cdef int ng_groups_rk[14]
    cdef int n_ng_groups = 0, ng_r0, ng_r1
    cdef int ng_fl_buf[MAX_ROLL_CARDS]
    cdef int ng_fl_hv[MAX_ROLL_CARDS]
    cdef int ng_fl_bc[MAX_ROLL_CARDS]
    cdef int ng_by_rid[15]
    cdef int ng_rid_sc[15]
    cdef int ng_r_pool[15]
    cdef int ng_seq[5]
    cdef int n_ng_r = 0, n_ng_distinct_r = 0, n_ng_seq = 0, ng_last_r = -1, ng_r_cur, ng_rep_sc
    if eye_save_for_h1 and n_vis > 0:
        n_ng = 0
        for i in range(n_vis):
            k = vis_idxs[i]
            if hand_cards[k].enh != ENH_GLASS and (not hand_cards[k].debuff):
                ng_vis[n_ng] = k
                n_ng += 1
        if n_ng > 0:
            top_grp_mask_e = 0ULL
            if n_groups > 0 and grp_len[groups_rk[0]] >= 2:
                g_rk = groups_rk[0]
                for i in range(grp_len[g_rk]):
                    top_grp_mask_e |= (1ULL << grp_idx[g_rk][i])
            ng_best_i = -1; ng_best_hv = -1000000; ng_best_bc = -1000000
            for i in range(n_ng):
                k = ng_vis[i]
                if not ((top_grp_mask_e >> k) & 1ULL):
                    cur_hv_e = -_hv_pen_c(&hand_cards[k], has_baron, has_stm)
                    cur_bc_e = hand_cards[k].base_chips
                    if ng_best_i < 0 or cur_hv_e > ng_best_hv or (cur_hv_e == ng_best_hv and cur_bc_e > ng_best_bc):
                        ng_best_i = k; ng_best_hv = cur_hv_e; ng_best_bc = cur_bc_e
            if ng_best_i >= 0 and n_raw < MAX_ROLL_CANDS:
                raw_idxs[n_raw][0] = ng_best_i; raw_lens[n_raw] = 1; n_raw += 1

            ng_best_i = -1; ng_best_hv = -1000000; ng_best_bc = -1000000
            for i in range(n_ng):
                k = ng_vis[i]
                cur_hv_e = -_hv_pen_c(&hand_cards[k], has_baron, has_stm)
                cur_bc_e = hand_cards[k].base_chips
                if ng_best_i < 0 or cur_hv_e > ng_best_hv or (cur_hv_e == ng_best_hv and cur_bc_e > ng_best_bc):
                    ng_best_i = k; ng_best_hv = cur_hv_e; ng_best_bc = cur_bc_e
            if ng_best_i >= 0 and n_raw < MAX_ROLL_CANDS:
                raw_idxs[n_raw][0] = ng_best_i; raw_lens[n_raw] = 1; n_raw += 1

            for s_id in range(4):
                ng_fl_all = 0
                for i in range(n_vis):
                    if _card_is_suit(&hand_cards[vis_idxs[i]], suit_list[s_id], has_sm, 1):
                        ng_fl_all += 1
                if ng_fl_all >= req_f:
                    ng_best_i = -1; ng_best_hv = -1000000; ng_best_bc = -1000000
                    for i in range(n_ng):
                        k = ng_vis[i]
                        if not _card_is_suit(&hand_cards[k], suit_list[s_id], has_sm, 1):
                            cur_hv_e = -_hv_pen_c(&hand_cards[k], has_baron, has_stm)
                            cur_bc_e = hand_cards[k].base_chips
                            if ng_best_i < 0 or cur_hv_e > ng_best_hv or (cur_hv_e == ng_best_hv and cur_bc_e > ng_best_bc):
                                ng_best_i = k; ng_best_hv = cur_hv_e; ng_best_bc = cur_bc_e
                    if ng_best_i >= 0 and n_raw < MAX_ROLL_CANDS:
                        raw_idxs[n_raw][0] = ng_best_i; raw_lens[n_raw] = 1; n_raw += 1
                    break

            for i in range(15):
                ng_grp_len[i] = 0
            for i in range(n_ng):
                k = ng_vis[i]
                if hand_cards[k].enh != ENH_STONE and (2 <= hand_cards[k].rank_id <= 14):
                    rk = hand_cards[k].rank_id
                    if ng_grp_len[rk] < 8:
                        ng_grp_idx[rk][ng_grp_len[rk]] = k
                        ng_grp_len[rk] += 1
            for rk in range(2, 15):
                if ng_grp_len[rk] > 1:
                    for i in range(1, ng_grp_len[rk]):
                        g_k1 = ng_grp_idx[rk][i]
                        g_s1 = (
                            (-_hv_pen_c(&hand_cards[g_k1], has_baron, has_stm)) * 100000
                            + (0 if hand_cards[g_k1].debuff else 10000)
                            + (1000 if ((not hand_cards[g_k1].debuff) and (hand_cards[g_k1].enh == ENH_GLASS or hand_cards[g_k1].edition == ED_POLY or hand_cards[g_k1].edition == ED_HOLO or hand_cards[g_k1].seal == SEAL_RED)) else 0)
                            + hand_cards[g_k1].bonus_chips
                        )
                        j = i - 1
                        while j >= 0:
                            g_k2 = ng_grp_idx[rk][j]
                            g_s2 = (
                                (-_hv_pen_c(&hand_cards[g_k2], has_baron, has_stm)) * 100000
                                + (0 if hand_cards[g_k2].debuff else 10000)
                                + (1000 if ((not hand_cards[g_k2].debuff) and (hand_cards[g_k2].enh == ENH_GLASS or hand_cards[g_k2].edition == ED_POLY or hand_cards[g_k2].edition == ED_HOLO or hand_cards[g_k2].seal == SEAL_RED)) else 0)
                                + hand_cards[g_k2].bonus_chips
                            )
                            if g_s2 < g_s1:
                                ng_grp_idx[rk][j + 1] = g_k2
                                j -= 1
                            else:
                                break
                        ng_grp_idx[rk][j + 1] = g_k1
            n_ng_groups = 0
            for rk in range(14, 1, -1):
                if ng_grp_len[rk] > 0:
                    ng_groups_rk[n_ng_groups] = rk
                    n_ng_groups += 1
            for i in range(1, n_ng_groups):
                c_i = ng_groups_rk[i]
                j = i - 1
                while j >= 0 and (
                    ng_grp_len[ng_groups_rk[j]] < ng_grp_len[c_i]
                    or (ng_grp_len[ng_groups_rk[j]] == ng_grp_len[c_i] and ng_groups_rk[j] < c_i)
                ):
                    ng_groups_rk[j + 1] = ng_groups_rk[j]
                    j -= 1
                ng_groups_rk[j + 1] = c_i
            if n_ng_groups > 0 and ng_grp_len[ng_groups_rk[0]] >= 2:
                ng_r0 = ng_groups_rk[0]
                if n_raw < MAX_ROLL_CANDS:
                    raw_idxs[n_raw][0] = ng_grp_idx[ng_r0][0]
                    raw_idxs[n_raw][1] = ng_grp_idx[ng_r0][1]
                    raw_lens[n_raw] = 2; n_raw += 1
                if ng_grp_len[ng_r0] >= 3 and n_raw < MAX_ROLL_CANDS:
                    raw_idxs[n_raw][0] = ng_grp_idx[ng_r0][0]
                    raw_idxs[n_raw][1] = ng_grp_idx[ng_r0][1]
                    raw_idxs[n_raw][2] = ng_grp_idx[ng_r0][2]
                    raw_lens[n_raw] = 3; n_raw += 1
                if n_ng_groups >= 2 and ng_grp_len[ng_groups_rk[1]] >= 2:
                    ng_r1 = ng_groups_rk[1]
                    if n_raw < MAX_ROLL_CANDS:
                        raw_idxs[n_raw][0] = ng_grp_idx[ng_r0][0]
                        raw_idxs[n_raw][1] = ng_grp_idx[ng_r0][1]
                        raw_idxs[n_raw][2] = ng_grp_idx[ng_r1][0]
                        raw_idxs[n_raw][3] = ng_grp_idx[ng_r1][1]
                        raw_lens[n_raw] = 4; n_raw += 1
                    if n_raw < MAX_ROLL_CANDS:
                        raw_idxs[n_raw][0] = ng_grp_idx[ng_r1][0]
                        raw_idxs[n_raw][1] = ng_grp_idx[ng_r1][1]
                        raw_lens[n_raw] = 2; n_raw += 1

            for s_id in range(4):
                ng_fl_n = 0
                for i in range(n_ng):
                    k = ng_vis[i]
                    if _card_is_suit(&hand_cards[k], suit_list[s_id], has_sm, 1):
                        ng_fl_buf[ng_fl_n] = k
                        ng_fl_hv[ng_fl_n] = -_hv_pen_c(&hand_cards[k], has_baron, has_stm)
                        ng_fl_bc[ng_fl_n] = hand_cards[k].base_chips
                        ng_fl_n += 1
                if ng_fl_n >= req_f and n_raw < MAX_ROLL_CANDS:
                    for i in range(1, ng_fl_n):
                        tmp_swap = ng_fl_buf[i]; cur_hv_e = ng_fl_hv[i]; cur_bc_e = ng_fl_bc[i]
                        j = i - 1
                        while j >= 0 and (ng_fl_hv[j] < cur_hv_e or (ng_fl_hv[j] == cur_hv_e and ng_fl_bc[j] < cur_bc_e)):
                            ng_fl_buf[j + 1] = ng_fl_buf[j]; ng_fl_hv[j + 1] = ng_fl_hv[j]; ng_fl_bc[j + 1] = ng_fl_bc[j]
                            j -= 1
                        ng_fl_buf[j + 1] = tmp_swap; ng_fl_hv[j + 1] = cur_hv_e; ng_fl_bc[j + 1] = cur_bc_e
                    tmp_n = 5 if ng_fl_n >= 5 else ng_fl_n
                    for i in range(tmp_n):
                        raw_idxs[n_raw][i] = ng_fl_buf[i]
                    raw_lens[n_raw] = tmp_n; n_raw += 1

            req_s = 4 if has_ff else 5
            max_gap = 2 if has_sc else 1
            for i in range(15):
                ng_by_rid[i] = -1
                ng_rid_sc[i] = -1000000000
            for i in range(n_ng):
                k = ng_vis[i]
                if hand_cards[k].enh != ENH_STONE and (2 <= hand_cards[k].rank_id <= 14):
                    rk = hand_cards[k].rank_id
                    ng_rep_sc = (
                        (-_hv_pen_c(&hand_cards[k], has_baron, has_stm)) * 100000
                        + (0 if hand_cards[k].debuff else 10000)
                        + (1000 if ((not hand_cards[k].debuff) and (hand_cards[k].enh == ENH_GLASS or hand_cards[k].edition == ED_POLY or hand_cards[k].edition == ED_HOLO or hand_cards[k].seal == SEAL_RED)) else 0)
                        + hand_cards[k].bonus_chips
                    )
                    if ng_by_rid[rk] < 0 or ng_rep_sc > ng_rid_sc[rk]:
                        ng_by_rid[rk] = k
                        ng_rid_sc[rk] = ng_rep_sc
            n_ng_distinct_r = 0
            n_ng_r = 0
            for rk in range(14, 1, -1):
                if ng_by_rid[rk] >= 0:
                    ng_r_pool[n_ng_r] = rk
                    n_ng_r += 1
                    n_ng_distinct_r += 1
            if n_ng_distinct_r >= req_s and n_raw < MAX_ROLL_CANDS:
                if ng_by_rid[14] >= 0:
                    ng_r_pool[n_ng_r] = 1
                    n_ng_r += 1
                n_ng_seq = 0
                ng_last_r = -1
                for i in range(n_ng_r):
                    ng_r_cur = ng_r_pool[i]
                    k = ng_by_rid[14 if ng_r_cur == 1 else ng_r_cur]
                    if ng_last_r < 0 or (1 <= (ng_last_r - ng_r_cur) <= max_gap):
                        ng_seq[n_ng_seq] = k
                        n_ng_seq += 1
                        ng_last_r = ng_r_cur
                        if n_ng_seq == req_s:
                            for j in range(req_s):
                                raw_idxs[n_raw][j] = ng_seq[j]
                            raw_lens[n_raw] = req_s; n_raw += 1
                            break
                    else:
                        ng_seq[0] = k
                        n_ng_seq = 1
                        ng_last_r = ng_r_cur

    # Hidden cards probes
    cdef int hid_buf[MAX_ROLL_CARDS]
    cdef int n_hid = 0
    for i in range(n_hand):
        if hand_cards[i].hidden:
            hid_buf[n_hid] = i; n_hid += 1
    if n_hid > 0:
        for k in range(1, 6):
            if n_hid >= k and n_raw < MAX_ROLL_CANDS:
                for j in range(k): raw_idxs[n_raw][j] = hid_buf[j]
                raw_lens[n_raw] = k; n_raw += 1

    if forced_idx >= 0 and n_raw < MAX_ROLL_CANDS:
        raw_idxs[n_raw][0] = forced_idx; raw_lens[n_raw] = 1; n_raw += 1

    if n_raw == 0:
        tmp_n = 5 if n_hand >= 5 else n_hand
        for i in range(tmp_n): raw_idxs[0][i] = i
        raw_lens[0] = tmp_n; n_raw = 1

    # Pure-physics Stone card attachment for all <5-card base plays (mirrors hand_candidates._fast_best_play_on_sim_hand)
    cdef int st_buf[MAX_ROLL_CARDS]
    cdef int st_key[MAX_ROLL_CARDS]
    cdef int av_st[MAX_ROLL_CARDS]
    cdef unsigned long long seen_raw_st[MAX_ROLL_CANDS]
    cdef int n_st = 0, n_seen_rst = 0, base_nr, k_st, ci_s, av_st_n, st_j, st_len, max_st_add, cur_st_k
    cdef unsigned long long rm_st
    cdef bint dup_rst
    for i in range(n_vis):
        k = vis_idxs[i]
        if (not hand_cards[k].debuff) and hand_cards[k].enh == ENH_STONE:
            st_buf[n_st] = k
            st_key[n_st] = (
                ((1 if hand_cards[k].edition == ED_POLY else 0) << 20)
                | ((1 if hand_cards[k].edition == ED_HOLO else 0) << 19)
                | ((1 if hand_cards[k].edition == ED_FOIL else 0) << 18)
                | ((1 if hand_cards[k].seal == SEAL_RED else 0) << 17)
                | (hand_cards[k].bonus_chips & 0x1FFFF)
            )
            n_st += 1
    if n_st > 0:
        for i in range(1, n_st):
            tmp_swap = st_buf[i]; cur_st_k = st_key[i]; j = i - 1
            while j >= 0 and st_key[j] < cur_st_k:
                st_buf[j + 1] = st_buf[j]; st_key[j + 1] = st_key[j]; j -= 1
            st_buf[j + 1] = tmp_swap; st_key[j + 1] = cur_st_k
        base_nr = n_raw
        max_st_add = 5 if n_st >= 5 else n_st
        for k_st in range(1, max_st_add + 1):
            if n_raw < MAX_ROLL_CANDS:
                for st_j in range(k_st): raw_idxs[n_raw][st_j] = st_buf[st_j]
                raw_lens[n_raw] = k_st; n_raw += 1
        for ci_s in range(base_nr):
            st_len = raw_lens[ci_s]
            if 0 < st_len < 5:
                rm_st = 0ULL
                for st_j in range(st_len): rm_st |= (1ULL << raw_idxs[ci_s][st_j])
                dup_rst = 0
                for st_j in range(n_seen_rst):
                    if seen_raw_st[st_j] == rm_st:
                        dup_rst = 1; break
                if dup_rst: continue
                if n_seen_rst < MAX_ROLL_CANDS:
                    seen_raw_st[n_seen_rst] = rm_st; n_seen_rst += 1
                av_st_n = 0
                for st_j in range(n_st):
                    if not ((rm_st >> st_buf[st_j]) & 1ULL):
                        av_st[av_st_n] = st_buf[st_j]; av_st_n += 1
                if av_st_n > 0:
                    max_st_add = (5 - st_len) if av_st_n > (5 - st_len) else av_st_n
                    for k_st in range(1, max_st_add + 1):
                        if n_raw < MAX_ROLL_CANDS:
                            for st_j in range(st_len): raw_idxs[n_raw][st_j] = raw_idxs[ci_s][st_j]
                            for st_j in range(k_st): raw_idxs[n_raw][st_len + st_j] = av_st[st_j]
                            raw_lens[n_raw] = st_len + k_st; n_raw += 1

    # Post-process _add + Score all deduplicated candidates
    cdef int n_seen = 0
    cdef CardC pl_buf[5]
    cdef CardC hd_buf[MAX_ROLL_CARDS]
    cdef ScoreOutC sc_cand_res[MAX_ROLL_CANDS]
    cdef int sc_cand_idxs[MAX_ROLL_CANDS][5]
    cdef int sc_cand_lens[MAX_ROLL_CANDS]
    cdef int n_scored = 0
    cdef double p_ka[5]
    cdef double p_kb[5]
    cdef double p_kc[5]
    cdef int h_n_tmp
    cdef double max_rep_sc = 0.0, max_imm_sc = 0.0, max_non_ox_sc = 0.0, max_non_ob_sc = 0.0, max_non_ob_eff = 0.0
    cdef double max_non_rtb_sc = 0.0, max_non_rtb_eff = 0.0, sc_i_v, sc_eff_i_v
    cdef bint has_made_big_sim = 0, has_made_eye_real = 0, has_non_ob_lethal = 0, has_non_rtb_lethal = 0, lethal_i_v, any_lethal_sim = 0
    cdef int k_steel, st_hl_m

    cdef unsigned int rep_mask = (1U << HAND_HIGH_CARD) | (1U << HAND_PAIR)
    if 0 <= primary_hand_id < 12:
        rep_mask |= (1U << primary_hand_id)
    if st.deck_id == DECK_CHECKERED or has_sm or primary_hand_id == HAND_FLUSH:
        rep_mask |= (1U << HAND_FLUSH)
    if primary_hand_id == HAND_TWO_PAIR:
        rep_mask |= (1U << HAND_TWO_PAIR)
    else:
        for i in range(n_jokers):
            if jokers[i].key_id == JK_TROUSERS:
                rep_mask |= (1U << HAND_TWO_PAIR); break

    cdef double pad_cost_best, pad_cost_cur, chad_best_v, chad_cur_v
    cdef int mt_cur, n_hid_cand_r, hid_slot_r, proxy_rk_r
    for c_i in range(n_raw):
        tmp_n = raw_lens[c_i]
        m_mask = 0ULL
        has_forced_in = 0
        for j in range(tmp_n):
            k = raw_idxs[c_i][j]
            tmp_p[j] = k
            m_mask |= (1ULL << k)
            if k == forced_idx: has_forced_in = 1
        if forced_idx >= 0 and (not has_forced_in):
            if tmp_n < 5:
                tmp_p[tmp_n] = forced_idx
                m_mask |= (1ULL << forced_idx)
                tmp_n += 1
            else:
                continue
        if is_psychic and tmp_n < 5:
            while tmp_n < 5:
                c_j = -1; pad_cost_best = 1e18
                for i in range(n_hand):
                    if not ((m_mask >> i) & 1ULL):
                        pad_cost_cur = _card_filler_cost_c(&hand_cards[i], has_baron, has_stm, pareidolia)
                        if pad_cost_cur < pad_cost_best:
                            pad_cost_best = pad_cost_cur; c_j = i
                if c_j < 0: break
                tmp_p[tmp_n] = c_j; m_mask |= (1ULL << c_j); tmp_n += 1

        dup_m = 0
        for j in range(n_seen):
            if seen_masks[j] == m_mask:
                dup_m = 1; break
        if dup_m: continue
        seen_masks[n_seen] = m_mask; n_seen += 1

        if tmp_n > 1:
            if has_chad:
                c_j = 0
                chad_best_v = -1e18
                for j in range(tmp_n):
                    k = tmp_p[j]
                    chad_cur_v = (
                        ((10000.0 if (has_photo or has_trib) else 60.0) + 10.0)
                        if (hand_cards[k].hidden and is_mark)
                        else (
                            0.0 if hand_cards[k].hidden else (
                                <double>hand_cards[k].base_chips
                                + (0.0 if hand_cards[k].debuff else (
                                    (10000.0 if ((has_photo and _card_is_face(&hand_cards[k], pareidolia, 0)) or (has_trib and hand_cards[k].enh != ENH_STONE and (hand_cards[k].rank_id == 12 or hand_cards[k].rank_id == 13))) else 0.0)
                                    + (1000.0 if (hand_cards[k].enh == ENH_GLASS or hand_cards[k].edition == ED_POLY) else 0.0)
                                    + (200.0 if hand_cards[k].seal == SEAL_RED else 0.0)
                                    + (50.0 if (hand_cards[k].enh == ENH_MULT or hand_cards[k].edition == ED_HOLO) else 0.0)
                                ))
                            )
                        )
                    )
                    if chad_cur_v > chad_best_v:
                        chad_best_v = chad_cur_v; c_j = j
                if c_j > 0:
                    tmp_swap = tmp_p[c_j]
                    for j in range(c_j, 0, -1):
                        tmp_p[j] = tmp_p[j - 1]
                    tmp_p[0] = tmp_swap
                for j in range(2, tmp_n):
                    tmp_swap = tmp_p[j]
                    mt_cur = _mult_xmult_tier_roll_c(&hand_cards[tmp_swap], cm_mask, has_sm, pareidolia, st.ancient_suit_id, st.idol_rank_id, st.idol_suit_id)
                    c_j = j - 1
                    while c_j >= 1 and _mult_xmult_tier_roll_c(&hand_cards[tmp_p[c_j]], cm_mask, has_sm, pareidolia, st.ancient_suit_id, st.idol_rank_id, st.idol_suit_id) > mt_cur:
                        tmp_p[c_j + 1] = tmp_p[c_j]; c_j -= 1
                    tmp_p[c_j + 1] = tmp_swap
            else:
                for j in range(1, tmp_n):
                    tmp_swap = tmp_p[j]
                    mt_cur = _mult_xmult_tier_roll_c(&hand_cards[tmp_swap], cm_mask, has_sm, pareidolia, st.ancient_suit_id, st.idol_rank_id, st.idol_suit_id)
                    c_j = j - 1
                    while c_j >= 0 and _mult_xmult_tier_roll_c(&hand_cards[tmp_p[c_j]], cm_mask, has_sm, pareidolia, st.ancient_suit_id, st.idol_rank_id, st.idol_suit_id) > mt_cur:
                        tmp_p[c_j + 1] = tmp_p[c_j]; c_j -= 1
                    tmp_p[c_j + 1] = tmp_swap

        for j in range(tmp_n): pl_buf[j] = hand_cards[tmp_p[j]]
        if is_mark and (not pareidolia) and tmp_n >= 4:
            n_hid_cand_r = 0
            for j in range(tmp_n):
                if pl_buf[j].hidden:
                    n_hid_cand_r += 1
            if n_hid_cand_r >= 4:
                hid_slot_r = 0
                for j in range(tmp_n):
                    if pl_buf[j].hidden:
                        if n_hid_cand_r == 4:
                            proxy_rk_r = 13 if hid_slot_r < 2 else (12 if hid_slot_r == 2 else 11)
                        else:
                            proxy_rk_r = 13 if hid_slot_r < 2 else (12 if hid_slot_r < 4 else 11)
                        pl_buf[j].hidden = 0
                        pl_buf[j].rank_id = proxy_rk_r
                        pl_buf[j].suit_id = SUIT_NONE
                        pl_buf[j].base_chips = 10
                        pl_buf[j].bonus_chips = 0
                        pl_buf[j].enh = ENH_NONE
                        pl_buf[j].edition = ED_NONE
                        pl_buf[j].seal = SEAL_NONE
                        hid_slot_r += 1
        h_n_tmp = 0
        for i in range(n_hand):
            if not ((m_mask >> i) & 1ULL):
                hd_buf[h_n_tmp] = hand_cards[i]; h_n_tmp += 1

        _score_hand_c(st, pl_buf, tmp_n, hd_buf, h_n_tmp, jokers, n_jokers, NULL, &sc_cand_res[n_scored])
        for j in range(tmp_n): sc_cand_idxs[n_scored][j] = tmp_p[j]
        sc_cand_lens[n_scored] = tmp_n
        if not sc_cand_res[n_scored].debuffed_hand:
            sc_i_v = (0.75 * sc_cand_res[n_scored].expected_score + 0.25 * sc_cand_res[n_scored].min_score_dbl) if sc_cand_res[n_scored].min_score_dbl < sc_cand_res[n_scored].expected_score else sc_cand_res[n_scored].expected_score
            lethal_i_v = (sc_cand_res[n_scored].min_score_dbl >= remaining_needed)
            if lethal_i_v: any_lethal_sim = 1
            if (not lethal_i_v) and st.hands_left >= 2 and sc_i_v < remaining_needed * 0.65:
                k_steel = 0
                for j in range(tmp_n):
                    k = tmp_p[j]
                    if (not hand_cards[k].hidden) and (not hand_cards[k].debuff) and hand_cards[k].enh == ENH_STEEL:
                        k_steel += 1
                if k_steel >= 1:
                    st_hl_m = 2 if (st.hands_left - 1) >= 2 else (st.hands_left - 1)
                    sc_eff_i_v = sc_i_v / (1.0 + 0.18 * (pow(steel_x_eff, <double>k_steel) - 1.0) * <double>st_hl_m)
                else:
                    sc_eff_i_v = sc_i_v
            else:
                sc_eff_i_v = sc_i_v
            if sc_i_v > max_imm_sc: max_imm_sc = sc_i_v
            if not (ox_h_id >= 0 and sc_cand_res[n_scored].hand_id == ox_h_id) and sc_i_v > max_non_ox_sc:
                max_non_ox_sc = sc_i_v
            if not sc_cand_res[n_scored].resets_obelisk:
                if sc_i_v > max_non_ob_sc: max_non_ob_sc = sc_i_v
                if sc_eff_i_v > max_non_ob_eff: max_non_ob_eff = sc_eff_i_v
                if lethal_i_v: has_non_ob_lethal = 1
            if not sc_cand_res[n_scored].resets_rtb:
                if sc_i_v > max_non_rtb_sc: max_non_rtb_sc = sc_i_v
                if sc_eff_i_v > max_non_rtb_eff: max_non_rtb_eff = sc_eff_i_v
                if lethal_i_v: has_non_rtb_lethal = 1
            if sc_cand_res[n_scored].hand_id in (HAND_FLUSH, HAND_STRAIGHT_FLUSH, HAND_FULL_HOUSE, HAND_FOUR_KIND, HAND_FLUSH_HOUSE, HAND_FLUSH_FIVE):
                has_made_big_sim = 1
            if sc_cand_res[n_scored].hand_id != HAND_HIGH_CARD:
                has_made_eye_real = 1
            if mouth_open and ((rep_mask >> sc_cand_res[n_scored].hand_id) & 1U) and sc_i_v > max_rep_sc:
                max_rep_sc = sc_i_v
        n_scored += 1

    # Obelisk protection check (mirrors hand_candidates._should_protect_obelisk)
    cdef double ob_x = 0.0
    cdef int max_p_ob = 0, sec_p_ob = 0, peak_lv_ob = 1, max_other_lv_ob = 1
    cdef bint has_obelisk_sim = 0, any_vis_ob = 0, use_h_ob
    for i in range(n_jokers):
        if (not jokers[i].hidden) and (not jokers[i].debuff) and jokers[i].key_id == JK_OBELISK:
            if jokers[i].x_mult > ob_x: ob_x = jokers[i].x_mult
    if ob_x > 0.0:
        if ob_x >= 1.4:
            has_obelisk_sim = 1
        else:
            for i in range(12):
                if st.hand_present[i] and st.hand_visible[i]:
                    any_vis_ob = 1
                    break
            for i in range(12):
                use_h_ob = st.hand_present[i] and ((not any_vis_ob) or st.hand_visible[i])
                if use_h_ob:
                    k = st.hand_played[i]
                    if k > max_p_ob:
                        sec_p_ob = max_p_ob; max_p_ob = k
                    elif k > sec_p_ob:
                        sec_p_ob = k
            if ob_x >= 1.2 and (max_p_ob - sec_p_ob) >= 2:
                has_obelisk_sim = 1
            elif max_p_ob >= 9 and (max_p_ob - sec_p_ob) >= 3:
                if ob_x > 1.05:
                    has_obelisk_sim = 1
                else:
                    peak_lv_ob = 1
                    max_other_lv_ob = 1
                    for i in range(12):
                        use_h_ob = st.hand_present[i] and ((not any_vis_ob) or st.hand_visible[i])
                        if use_h_ob:
                            if st.hand_played[i] == max_p_ob:
                                if st.hand_level[i] > peak_lv_ob:
                                    peak_lv_ob = st.hand_level[i]
                            elif st.hand_played[i] < max_p_ob:
                                if st.hand_level[i] > max_other_lv_ob:
                                    max_other_lv_ob = st.hand_level[i]
                    if peak_lv_ob <= 1 or peak_lv_ob <= max_other_lv_ob:
                        has_obelisk_sim = 1

    cdef bint rep_can_clear_mouth = (
        (not mouth_open)
        or (max_rep_sc * <double>(st.hands_left if st.hands_left >= 1 else 1) >= remaining_needed * (0.42 if has_sharp else 0.82))
    )
    cdef bint want_eye_d0_fl = (
        eye_fl_piv_sim
        and st.discards_left == 0 and st.hands_left >= 2 and (not has_made_eye_real) and (not has_half)
        and max_imm_sc < remaining_needed
    )
    cdef bint want_d0_flush_preserve = (
        (
            st.discards_left == 0 and st.hands_left >= 2 and (not has_made_big_sim) and (not has_half)
            and max_imm_sc < remaining_needed
            and max_imm_sc * <double>st.hands_left < remaining_needed * 0.88
            and (is_fl_prim or has_anc or has_tribe)
            and not (st.effective_blind_active and (st.blind_key_id == BL_TOOTH or st.blind_key_id == BL_SERPENT or st.blind_key_id == BL_EYE or st.blind_key_id == BL_MOUTH))
        )
        or want_eye_d0_fl
    )

    cdef int best_tier = -1, cur_tier, best_i = 0, best_h_suit, cnt_s, ih_s, ir_s, f_cnt, min_ih_s
    cdef double best_rk_v = -1e18, cur_rk_v, sc_val, sc_eff, best_kept_draw, anc_b
    cdef bint lethal_now, non_ox_can_clear, p_has_s, is_anc_s
    cdef bint is_ante8_boss_sim = (st.ante == 8 and st.blind_boss)
    cdef bint has_rtb_prot_sim = (not is_ante8_boss_sim) and has_rtb and (rtb_mult_sim >= 18.0)
    cdef double mult_h_lim
    cdef int eye_reserved_hid = -1, n_eye_hnames = 0, hid_eb, best_eye_ci = -1, p_glass_e, overlap_nuke_e
    cdef unsigned long long eye_nuke_core_mask = 0ULL
    cdef bint eye_reserve_active = 0
    cdef double eye_best_sc[12]
    cdef int eye_best_ci[12]
    cdef double best_eye_sc = -1e18, sc_eb
    if eye_save_for_h1 and (not any_lethal_sim):
        for i in range(12):
            eye_best_ci[i] = -1
            eye_best_sc[i] = -1e18
        for c_i in range(n_scored):
            if sc_cand_res[c_i].debuffed_hand:
                continue
            hid_eb = sc_cand_res[c_i].hand_id
            if 0 <= hid_eb < 12:
                sc_eb = (0.75 * sc_cand_res[c_i].expected_score + 0.25 * sc_cand_res[c_i].min_score_dbl) if sc_cand_res[c_i].min_score_dbl < sc_cand_res[c_i].expected_score else sc_cand_res[c_i].expected_score
                if eye_best_ci[hid_eb] < 0:
                    n_eye_hnames += 1
                    eye_best_ci[hid_eb] = c_i
                    eye_best_sc[hid_eb] = sc_eb
                elif sc_eb > eye_best_sc[hid_eb]:
                    eye_best_ci[hid_eb] = c_i
                    eye_best_sc[hid_eb] = sc_eb
        if n_eye_hnames >= 2:
            for hid_eb in range(12):
                if eye_best_ci[hid_eb] >= 0 and eye_best_sc[hid_eb] > best_eye_sc:
                    best_eye_sc = eye_best_sc[hid_eb]
                    eye_reserved_hid = hid_eb
                    best_eye_ci = eye_best_ci[hid_eb]
            if (
                0 <= primary_hand_id < 12
                and eye_best_ci[primary_hand_id] >= 0
                and eye_best_sc[primary_hand_id] >= best_eye_sc * 0.85
            ):
                eye_reserved_hid = primary_hand_id
                best_eye_ci = eye_best_ci[primary_hand_id]
            if best_eye_ci >= 0:
                for j in range(sc_cand_lens[best_eye_ci]):
                    if (sc_cand_res[best_eye_ci].scoring_mask >> j) & 1ULL:
                        eye_nuke_core_mask |= (1ULL << sc_cand_idxs[best_eye_ci][j])
                eye_reserve_active = 1

    for c_i in range(n_scored):
        tmp_n = sc_cand_lens[c_i]
        m_mask = 0ULL
        for j in range(tmp_n): m_mask |= (1ULL << sc_cand_idxs[c_i][j])
        if sc_cand_res[c_i].debuffed_hand:
            cur_tier = 0
            if mouth_flush_sim and (n_hand - tmp_n) > 0:
                best_h_suit = 0
                for s_id in range(4):
                    cnt_s = 0
                    for i in range(n_hand):
                        if (not ((m_mask >> i) & 1ULL)) and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and _card_is_suit(&hand_cards[i], suit_list[s_id], has_sm, 1):
                            cnt_s += 1
                    if cnt_s > best_h_suit: best_h_suit = cnt_s
                cur_rk_v = <double>best_h_suit * 20.0 + <double>tmp_n * 2.0
            elif mouth_rank_sim and (n_hand - tmp_n) > 0:
                for i in range(15): rc_mh[i] = 0
                for i in range(n_hand):
                    if (not ((m_mask >> i) & 1ULL)) and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and (2 <= hand_cards[i].rank_id <= 14):
                        rc_mh[hand_cards[i].rank_id] += 1
                top1_h = 0; top2_h = 0
                for i in range(2, 15):
                    if rc_mh[i] > top1_h:
                        top2_h = top1_h; top1_h = rc_mh[i]
                    elif rc_mh[i] > top2_h:
                        top2_h = rc_mh[i]
                cur_rk_v = (<double>top1_h * 20.0 + (<double>top2_h * 15.0 if (mouth_oh_id == HAND_TWO_PAIR or mouth_oh_id == HAND_FULL_HOUSE) else 0.0)) + <double>tmp_n * 2.0
            elif mouth_straight_sim and (n_hand - tmp_n) > 0:
                for i in range(15): rc_mh[i] = 0
                for i in range(n_hand):
                    if (not ((m_mask >> i) & 1ULL)) and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and hand_cards[i].enh != ENH_STONE and (2 <= hand_cards[i].rank_id <= 14):
                        rc_mh[hand_cards[i].rank_id] += 1
                w_span_mh = 7 if has_sc else 5
                best_h_str = 0
                for hi_mh in range(14, 4, -1):
                    lo_mh = hi_mh - w_span_mh + 1
                    if lo_mh < 1: lo_mh = 1
                    cov_mh = 0
                    for r_it_mh in range(lo_mh, hi_mh + 1):
                        if rc_mh[14 if r_it_mh == 1 else r_it_mh] > 0:
                            cov_mh += 1
                    if cov_mh > best_h_str:
                        best_h_str = cov_mh
                cur_rk_v = <double>best_h_str * 20.0 + <double>tmp_n * 2.0
            else:
                cur_rk_v = <double>tmp_n
                if want_eye_d0_fl and tmp_n >= 2 and max_imm_sc * 2.5 >= remaining_needed:
                    best_kept_draw = 0.0
                    for s_id in range(4):
                        if suit_list[s_id] == deb_s_id: continue
                        ih_s = 0; p_has_s = 0
                        for i in range(n_hand):
                            if (m_mask >> i) & 1ULL:
                                if _card_is_suit(&hand_cards[i], suit_list[s_id], has_sm, 0): p_has_s = 1
                            else:
                                if (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and _card_is_suit(&hand_cards[i], suit_list[s_id], has_sm, 0):
                                    ih_s += 1
                        if ih_s >= req_f - 1 and (not p_has_s):
                            ir_s = 0
                            for i in range(n_rem_deck):
                                if (not rem_deck[i].debuff) and _card_is_suit(&rem_deck[i], suit_list[s_id], has_sm, 0):
                                    ir_s += 1
                            if ih_s + ir_s >= req_f:
                                cur_rk_v = max_imm_sc + 200.0 + 400.0 * <double>ih_s + 120.0 * <double>tmp_n
                                if cur_rk_v > best_kept_draw: best_kept_draw = cur_rk_v
                    if best_kept_draw > 0.0:
                        cur_tier = 2; cur_rk_v = best_kept_draw
        else:
            sc_val = (0.75 * sc_cand_res[c_i].expected_score + 0.25 * sc_cand_res[c_i].min_score_dbl) if sc_cand_res[c_i].min_score_dbl < sc_cand_res[c_i].expected_score else sc_cand_res[c_i].expected_score
            lethal_now = (sc_cand_res[c_i].min_score_dbl >= remaining_needed)
            if (not lethal_now) and st.hands_left >= 2 and sc_val < remaining_needed * 0.65:
                k_steel = 0
                for j in range(tmp_n):
                    k = sc_cand_idxs[c_i][j]
                    if (not hand_cards[k].hidden) and (not hand_cards[k].debuff) and hand_cards[k].enh == ENH_STEEL:
                        k_steel += 1
                if k_steel >= 1:
                    st_hl_m = 2 if (st.hands_left - 1) >= 2 else (st.hands_left - 1)
                    sc_eff = sc_val / (1.0 + 0.18 * (pow(steel_x_eff, <double>k_steel) - 1.0) * <double>st_hl_m)
                else:
                    sc_eff = sc_val
            else:
                sc_eff = sc_val
            mult_h_lim = <double>(st.hands_left if st.hands_left >= 1 else 1)
            if mult_h_lim > 2.0: mult_h_lim = 2.0
            if (
                has_rtb
                and sc_cand_res[c_i].resets_rtb
                and (
                    (has_rtb_prot_sim and (has_non_rtb_lethal or lethal_now or st.hands_left > 1))
                    or ((not lethal_now) and st.hands_left > 1)
                )
            ):
                if has_rtb_prot_sim and has_non_rtb_lethal:
                    cur_tier = 2; cur_rk_v = sc_eff * 0.1
                elif has_rtb_prot_sim and lethal_now:
                    if st.hands_left >= 2 and max_non_rtb_sc * <double>st.hands_left >= remaining_needed * 1.10:
                        cur_tier = 2; cur_rk_v = max_non_rtb_eff * 0.90
                    else:
                        cur_tier = 3; cur_rk_v = -1e9 + sc_val
                else:
                    cur_tier = 1; cur_rk_v = sc_eff * 0.1
            elif (
                has_obelisk_sim
                and sc_cand_res[c_i].resets_obelisk
                and (not is_ante8_boss_sim)
                and (has_non_ob_lethal or lethal_now or st.hands_left > 1)
            ):
                if has_non_ob_lethal:
                    cur_tier = 2; cur_rk_v = sc_eff * 0.12
                elif lethal_now:
                    if st.hands_left >= 2 and max_non_ob_sc * <double>st.hands_left >= remaining_needed * 1.10:
                        cur_tier = 2; cur_rk_v = max_non_ob_eff * 0.90
                    else:
                        cur_tier = 3; cur_rk_v = -1e9 + sc_val
                else:
                    cur_tier = 1; cur_rk_v = sc_eff * 0.12
            elif mouth_open and (not lethal_now) and (not ((rep_mask >> sc_cand_res[c_i].hand_id) & 1U)) and (rep_can_clear_mouth or sc_val * mult_h_lim < remaining_needed * 0.85):
                cur_tier = 1; cur_rk_v = sc_eff * 0.15
            elif (
                has_sharp and st.hands_left >= 2 and (not lethal_now)
                and ((rep_mask >> sc_cand_res[c_i].hand_id) & 1U)
                and st.hand_present[sc_cand_res[c_i].hand_id]
                and st.hand_played_this_round[sc_cand_res[c_i].hand_id] == 0
                and (not is_eye)
            ):
                cur_tier = 2; cur_rk_v = sc_eff * 1.65
            elif ox_h_id >= 0 and st.money >= 8 and sc_cand_res[c_i].hand_id == ox_h_id:
                non_ox_can_clear = (st.hands_left >= 2 and max_non_ox_sc * <double>st.hands_left >= remaining_needed * 1.05)
                if lethal_now:
                    if non_ox_can_clear:
                        cur_tier = 2; cur_rk_v = max_non_ox_sc * 0.95
                    else:
                        cur_tier = 3; cur_rk_v = -1e9 + sc_val
                elif non_ox_can_clear:
                    cur_tier = 1; cur_rk_v = sc_eff * 0.25
                else:
                    cur_rk_v = sc_eff - (sc_eff * 0.20 if sc_eff * 0.20 < <double>st.money * 40.0 else <double>st.money * 40.0)
                    cur_tier = 2
            elif eye_reserve_active and (not lethal_now):
                p_glass_e = 0
                overlap_nuke_e = 0
                for j in range(tmp_n):
                    k = sc_cand_idxs[c_i][j]
                    if (not hand_cards[k].hidden) and (not hand_cards[k].debuff) and hand_cards[k].enh == ENH_GLASS:
                        p_glass_e += 1
                    if (eye_nuke_core_mask >> k) & 1ULL:
                        overlap_nuke_e += 1
                if sc_cand_res[c_i].hand_id == eye_reserved_hid:
                    cur_tier = 1
                    cur_rk_v = sc_eff * 0.05
                elif overlap_nuke_e == 0 and p_glass_e == 0:
                    cur_tier = 2
                    cur_rk_v = max_imm_sc + 1.0 + sc_eff
                elif overlap_nuke_e == 0 and acr_cnt_sim > 0:
                    cur_tier = 2
                    cur_rk_v = sc_eff / (1.0 + 3.0 * <double>p_glass_e)
                elif (eye_reserved_hid == HAND_HIGH_CARD or eye_reserved_hid == HAND_PAIR) and (acr_cnt_sim > 0 or p_glass_e == 0):
                    cur_tier = 2
                    cur_rk_v = sc_eff / (1.0 + 3.0 * <double>p_glass_e + 2.0 * <double>overlap_nuke_e)
                else:
                    cur_tier = 1
                    cur_rk_v = sc_eff * 0.02 / (1.0 + <double>p_glass_e + <double>overlap_nuke_e)
            elif want_d0_flush_preserve and (not lethal_now) and tmp_n >= 2:
                best_kept_draw = 0.0
                for s_id in range(4):
                    if suit_list[s_id] == deb_s_id: continue
                    ih_s = 0; p_has_s = 0
                    for i in range(n_hand):
                        if (m_mask >> i) & 1ULL:
                            if _card_is_suit(&hand_cards[i], suit_list[s_id], has_sm, 0): p_has_s = 1
                        else:
                            if (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and _card_is_suit(&hand_cards[i], suit_list[s_id], has_sm, 0):
                                ih_s += 1
                    is_anc_s = (has_anc and suit_list[s_id] == st.ancient_suit_id)
                    min_ih_s = 3 if (is_anc_s or is_fl_prim or has_tribe) else (req_f - 1)
                    if ih_s >= min_ih_s and (not p_has_s):
                        ir_s = 0
                        for i in range(n_rem_deck):
                            if (not rem_deck[i].debuff) and _card_is_suit(&rem_deck[i], suit_list[s_id], has_sm, 0):
                                ir_s += 1
                        if ih_s + ir_s >= req_f:
                            f_cnt = 0
                            for i in range(n_hand):
                                if (not ((m_mask >> i) & 1ULL)) and (not hand_cards[i].hidden) and (not hand_cards[i].debuff) and _card_is_suit(&hand_cards[i], suit_list[s_id], has_sm, 0) and _card_is_face(&hand_cards[i], pareidolia, 0):
                                    f_cnt += 1
                            anc_b = 600.0 if is_anc_s else 0.0
                            cur_rk_v = max_imm_sc + 500.0 + 400.0 * <double>ih_s + anc_b + 120.0 * <double>tmp_n + 40.0 * <double>f_cnt
                            if cur_rk_v > best_kept_draw: best_kept_draw = cur_rk_v
                cur_tier = 2; cur_rk_v = best_kept_draw if best_kept_draw > 0.0 else sc_eff
            else:
                cur_tier = 3 if lethal_now else 2
                cur_rk_v = sc_eff

        if best_tier < 0 or cur_tier > best_tier or (cur_tier == best_tier and cur_rk_v > best_rk_v):
            best_tier = cur_tier
            best_rk_v = cur_rk_v
            best_i = c_i

    best_n_out[0] = sc_cand_lens[best_i]
    for j in range(sc_cand_lens[best_i]):
        best_idxs_out[j] = sc_cand_idxs[best_i][j]
    best_res_out[0] = sc_cand_res[best_i]


cdef int _choose_followup_discard_c(
    const CardC* cur_hand,
    const bint* cur_hid,
    int n_hand,
    const JokerC* sim_jokers,
    int n_jokers,
    const StateC* st,
    int hl,
    double p_sc,
    double need_now,
    bint flush_arch,
    bint has_bb,
    bint has_sm,
    bint pareidolia,
    int anc_suit_id,
    int debuff_suit_id,
    bint is_fish,
    bint is_house,
    bint is_wheel,
    bint is_serpent,
    bint is_mark,
    int forced_idx,
    int primary_hand_id,
    int mail_rank_id,
    int castle_suit_id,
    int disc_used,
    bint has_c_space_fd,
    int* drop_out,
) noexcept nogil:
    cdef int vis_pos[MAX_ROLL_CARDS]
    cdef int hid_pos[MAX_ROLL_CARDS]
    cdef int n_vis = 0, n_hid = 0, i, j, k, n_drop = 0
    for i in range(n_hand):
        if cur_hand[i].hidden or cur_hid[i]:
            hid_pos[n_hid] = i; n_hid += 1
        else:
            vis_pos[n_vis] = i; n_vis += 1

    cdef bint has_baron_fd = 0, has_stm_fd = 0, has_photo_fd = 0, has_trib_fd = 0
    cdef bint has_runner_fd = 0, has_order_fd = 0, has_sc_fd = 0, has_ff_fd = 0
    cdef bint has_htr_fd = 0, has_mail_fd = 0, has_castle_fd = 0, has_burnt_fd = 0
    cdef bint has_blood_fd = 0, has_arrow_fd = 0, has_onyx_fd = 0, has_sd_fd = 0
    for i in range(n_jokers):
        if sim_jokers[i].debuff or sim_jokers[i].hidden:
            continue
        k = sim_jokers[i].key_id
        if k == JK_BARON: has_baron_fd = 1
        elif k == JK_SHOOT_THE_MOON: has_stm_fd = 1
        elif k == JK_PHOTOGRAPH: has_photo_fd = 1
        elif k == JK_TRIBOULET: has_trib_fd = 1
        elif k == JK_RUNNER: has_runner_fd = 1
        elif k == JK_ORDER: has_order_fd = 1
        elif k == JK_SHORTCUT: has_sc_fd = 1
        elif k == JK_FOUR_FINGERS: has_ff_fd = 1
        elif k == JK_HIT_THE_ROAD: has_htr_fd = 1
        elif k == JK_MAIL: has_mail_fd = 1
        elif k == JK_CASTLE: has_castle_fd = 1
        elif k == JK_BURNT: has_burnt_fd = 1
        elif k == JK_BLOODSTONE: has_blood_fd = 1
        elif k == JK_ARROWHEAD: has_arrow_fd = 1
        elif k == JK_ONYX_AGATE: has_onyx_fd = 1
        elif k == JK_SEEING_DOUBLE: has_sd_fd = 1

    # Protect top-2 live Photograph/Triboulet face cards
    cdef bint prot_fd[MAX_ROLL_CARDS]
    cdef int disc_pri_fd[MAX_ROLL_CARDS]
    cdef int f_pool[MAX_ROLL_CARDS]
    cdef int f_sc[MAX_ROLL_CARDS]
    cdef int n_fp = 0, sc_f_tmp, sc_p_tmp
    for i in range(n_hand):
        prot_fd[i] = 0
        if cur_hand[i].hidden or cur_hid[i]:
            disc_pri_fd[i] = 0
        elif cur_hand[i].debuff:
            disc_pri_fd[i] = -20
        else:
            sc_p_tmp = cur_hand[i].base_chips
            if has_mail_fd and mail_rank_id > 0 and cur_hand[i].enh != ENH_STONE and cur_hand[i].rank_id == mail_rank_id:
                sc_p_tmp -= 60
            if has_htr_fd and cur_hand[i].enh != ENH_STONE and cur_hand[i].rank_id == 11:
                sc_p_tmp -= 50
            if has_castle_fd and castle_suit_id != SUIT_NONE and _card_is_suit(&cur_hand[i], castle_suit_id, has_sm, 0):
                sc_p_tmp -= 40
            if cur_hand[i].seal == SEAL_PURPLE and has_c_space_fd:
                sc_p_tmp -= 30
            disc_pri_fd[i] = sc_p_tmp
            if cur_hand[i].seal == SEAL_BLUE or cur_hand[i].enh == ENH_STEEL or cur_hand[i].enh == ENH_GOLD or cur_hand[i].enh == ENH_GLASS:
                prot_fd[i] = 1
            elif cur_hand[i].enh != ENH_STONE and ((has_baron_fd and cur_hand[i].rank_id == 13) or (has_stm_fd and cur_hand[i].rank_id == 12)):
                prot_fd[i] = 1

    if (has_photo_fd or has_trib_fd) and (not flush_arch):
        for i in range(n_vis):
            k = vis_pos[i]
            if (not cur_hand[k].debuff) and cur_hand[k].enh != ENH_STONE:
                if has_bb and (not (_card_is_suit(&cur_hand[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&cur_hand[k], SUIT_SPADES, has_sm, 1))):
                    continue
                if (
                    (cur_hand[k].rank_id == 12 or cur_hand[k].rank_id == 13)
                    if (has_trib_fd and not has_photo_fd)
                    else _card_is_face(&cur_hand[k], pareidolia, 0)
                ):
                    sc_f_tmp = (
                        (10000 if (has_bb and (_card_is_suit(&cur_hand[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&cur_hand[k], SUIT_SPADES, has_sm, 1))) else 0)
                        + (1000 if cur_hand[k].enh == ENH_GLASS else 0)
                        + cur_hand[k].rank_id * 20
                        + cur_hand[k].base_chips
                    )
                    f_pool[n_fp] = k; f_sc[n_fp] = sc_f_tmp; n_fp += 1
        for i in range(1, n_fp):
            k = f_pool[i]; sc_f_tmp = f_sc[i]; j = i - 1
            while j >= 0 and f_sc[j] < sc_f_tmp:
                f_pool[j + 1] = f_pool[j]; f_sc[j + 1] = f_sc[j]; j -= 1
            f_pool[j + 1] = k; f_sc[j + 1] = sc_f_tmp
        for i in range(2 if n_fp >= 2 else n_fp):
            prot_fd[f_pool[i]] = 1

    cdef int suit_list[4]
    suit_list[0] = SUIT_SPADES; suit_list[1] = SUIT_HEARTS; suit_list[2] = SUIT_CLUBS; suit_list[3] = SUIT_DIAMONDS
    cdef double anc_w_roll, sc_s, best_s_sc = -1e18
    cdef int best_s_id = SUIT_SPADES, s_id, s_cnt, s_chips, best_chips = -1, best_cnt = -1, min_sk
    cdef bint has_face_xm_r = has_photo_fd or has_trib_fd, has_black_face = 0, has_red_face = 0, has_early_scoring = 0
    cdef int reds_pos[MAX_ROLL_CARDS]
    cdef int cand_buf[MAX_ROLL_CARDS]
    cdef int n_reds = 0, n_cand_b = 0, keep_rf = -1, best_rf_a = -1, best_rf_b = -1, best_rf_c = -1, c_a, c_b, c_c
    cdef int rc[15]
    cdef int extra_bb[MAX_ROLL_CARDS]
    cdef int n_extra_bb = 0, max_extra_bb, max_pair_c = 0
    cdef bint in_drop[MAX_ROLL_CARDS]
    cdef int bu_rk_cnt[15]
    cdef int bu_n_pairs, bu_best_r, bu_best_sc, req_bu, req_st, s_len_fd, w_span_fd, best_cov_fd, best_hi_fd, lo_fd, hi_fd, cov_fd, r_it_fd, rk_w_fd
    cdef bint s_skip_fd, has_str_now
    cdef bint keep_st_flag[MAX_ROLL_CARDS]
    cdef int best_crk_i, best_crk_v, cur_crk_v
    cdef bint is_eye_fd = st.effective_blind_active and st.blind_key_id == BL_EYE
    cdef bint eye_flush_spent = is_eye_fd and st.hand_present[HAND_FLUSH] and st.hand_played_this_round[HAND_FLUSH] > 0
    cdef bint eye_straight_spent = is_eye_fd and st.hand_present[HAND_STRAIGHT] and st.hand_played_this_round[HAND_STRAIGHT] > 0
    cdef bint pr_lk = is_eye_fd and st.hand_present[HAND_PAIR] and st.hand_played_this_round[HAND_PAIR] > 0
    cdef bint tp_lk = is_eye_fd and st.hand_present[HAND_TWO_PAIR] and st.hand_played_this_round[HAND_TWO_PAIR] > 0
    cdef bint tk_lk = is_eye_fd and st.hand_present[HAND_THREE_KIND] and st.hand_played_this_round[HAND_THREE_KIND] > 0
    cdef bint fh_lk = is_eye_fd and st.hand_present[HAND_FULL_HOUSE] and st.hand_played_this_round[HAND_FULL_HOUSE] > 0
    cdef bint fk_lk = is_eye_fd and st.hand_present[HAND_FOUR_KIND] and st.hand_played_this_round[HAND_FOUR_KIND] > 0
    cdef bint is_mouth_fd = st.effective_blind_active and st.blind_key_id == BL_MOUTH
    cdef int mouth_oh_id_fd = st.blind_only_hand_id if is_mouth_fd else -1
    cdef bint mouth_force_flush = (
        mouth_oh_id_fd == HAND_FLUSH
        or mouth_oh_id_fd == HAND_STRAIGHT_FLUSH
        or mouth_oh_id_fd == HAND_FLUSH_HOUSE
        or mouth_oh_id_fd == HAND_FLUSH_FIVE
    )
    cdef bint mouth_force_straight = (
        mouth_oh_id_fd == HAND_STRAIGHT
        or mouth_oh_id_fd == HAND_STRAIGHT_FLUSH
    )
    cdef bint mouth_block_flush = (mouth_oh_id_fd >= 0) and (not mouth_force_flush)
    cdef bint mouth_block_straight = (mouth_oh_id_fd >= 0) and (not mouth_force_straight)
    cdef int max_pair_eye = 0, n_pairs_eye = 0, max_suit_eye = 0
    cdef bint has_ready_pr_eye = 1, eye_fl_sw = 0, eye_st_sw = 0
    cdef bint eff_str_base_fd = (not eye_straight_spent) and (not mouth_block_straight) and (primary_hand_id == HAND_STRAIGHT or has_runner_fd or has_order_fd or has_sc_fd)
    if is_eye_fd and pr_lk and tp_lk:
        for i in range(15): rc[i] = 0
        for i in range(n_vis):
            k = vis_pos[i]
            if cur_hand[k].enh != ENH_STONE and (not cur_hand[k].debuff) and (2 <= cur_hand[k].rank_id <= 14):
                rc[cur_hand[k].rank_id] += 1
                if rc[cur_hand[k].rank_id] == 2:
                    n_pairs_eye += 1
                if rc[cur_hand[k].rank_id] > max_pair_eye:
                    max_pair_eye = rc[cur_hand[k].rank_id]
        for s_id in range(4):
            if debuff_suit_id > 0 and suit_list[s_id] == debuff_suit_id:
                continue
            s_cnt = 0
            for i in range(n_vis):
                k = vis_pos[i]
                if (not cur_hand[k].debuff) and _card_is_suit(&cur_hand[k], suit_list[s_id], has_sm, 1):
                    s_cnt += 1
            if s_cnt > max_suit_eye:
                max_suit_eye = s_cnt
        has_ready_pr_eye = (
            (max_pair_eye >= 2 and (not pr_lk))
            or (n_pairs_eye >= 2 and (not tp_lk))
            or (max_pair_eye >= 3 and (not tk_lk))
            or (max_pair_eye >= 3 and n_pairs_eye >= 2 and (not fh_lk))
            or (max_pair_eye >= 4 and (not fk_lk))
        )
        eye_fl_sw = (
            (not has_ready_pr_eye)
            and (not flush_arch) and (not eff_str_base_fd) and (not has_bb)
            and (not eye_flush_spent) and max_suit_eye >= 3
        )
        eye_st_sw = (
            (not has_ready_pr_eye)
            and (not flush_arch) and (not eff_str_base_fd) and (not has_bb)
            and (not eye_fl_sw) and (not eye_straight_spent)
        )
    cdef bint eff_flush_fd = mouth_force_flush or ((flush_arch or eye_fl_sw) and (not eye_flush_spent) and (not mouth_block_flush))
    cdef int best_sf_id = SUIT_NONE, best_sf_cnt = 0, cnt_sf_c

    if (is_fish or is_house or is_wheel) and n_hid >= (3 if is_wheel else 1):
        n_drop = 5 if n_hid >= 5 else n_hid
        for i in range(n_drop): drop_out[i] = hid_pos[i]
        if is_fish and n_drop < 5 and n_vis > 0:
            for i in range(15): rc[i] = 0
            for i in range(n_vis):
                k = vis_pos[i]
                if cur_hand[k].enh != ENH_STONE and (not cur_hand[k].debuff) and (2 <= cur_hand[k].rank_id <= 14):
                    rc[cur_hand[k].rank_id] += 1
            best_sf_id = SUIT_NONE; best_sf_cnt = 0
            if eff_flush_fd:
                for s_id in range(4):
                    if debuff_suit_id > 0 and suit_list[s_id] == debuff_suit_id:
                        continue
                    cnt_sf_c = 0
                    for i in range(n_vis):
                        k = vis_pos[i]
                        if (not cur_hand[k].debuff) and _card_is_suit(&cur_hand[k], suit_list[s_id], has_sm, 1):
                            cnt_sf_c += 1
                    if cnt_sf_c > best_sf_cnt:
                        best_sf_cnt = cnt_sf_c; best_sf_id = suit_list[s_id]
            n_cand_b = 0
            for i in range(n_vis):
                k = vis_pos[i]
                if (not prot_fd[k]) and (
                    cur_hand[k].debuff
                    or (
                        (cur_hand[k].enh == ENH_STONE or cur_hand[k].rank_id < 2 or cur_hand[k].rank_id > 14 or rc[cur_hand[k].rank_id] < 2)
                        and (not (eff_flush_fd and best_sf_cnt >= 3 and _card_is_suit(&cur_hand[k], best_sf_id, has_sm, 1)))
                    )
                ):
                    cand_buf[n_cand_b] = k; n_cand_b += 1
            for i in range(1, n_cand_b):
                k = cand_buf[i]; j = i - 1
                while j >= 0 and disc_pri_fd[cand_buf[j]] > disc_pri_fd[k]:
                    cand_buf[j + 1] = cand_buf[j]; j -= 1
                cand_buf[j + 1] = k
            for i in range(n_cand_b):
                if n_drop < 5:
                    drop_out[n_drop] = cand_buf[i]; n_drop += 1
    elif has_burnt_fd and disc_used == 0 and n_vis > 0:
        if primary_hand_id == HAND_HIGH_CARD:
            k = -1; sc_p_tmp = 1000000
            for i in range(n_vis):
                j = vis_pos[i]
                if (not prot_fd[j]) and disc_pri_fd[j] < sc_p_tmp:
                    sc_p_tmp = disc_pri_fd[j]; k = j
            if k >= 0:
                drop_out[0] = k; n_drop = 1
        elif primary_hand_id == HAND_PAIR:
            for i in range(15): bu_rk_cnt[i] = 0
            bu_n_pairs = 0
            for i in range(n_vis):
                j = vis_pos[i]
                if (not prot_fd[j]) and cur_hand[j].enh != ENH_STONE and (2 <= cur_hand[j].rank_id <= 14):
                    bu_rk_cnt[cur_hand[j].rank_id] += 1
                    if bu_rk_cnt[cur_hand[j].rank_id] == 2: bu_n_pairs += 1
            if bu_n_pairs >= 2 or (bu_n_pairs >= 1 and hl >= 2):
                bu_best_r = -1; bu_best_sc = 1000000
                for i in range(2, 15):
                    if bu_rk_cnt[i] >= 2 and (bu_rk_cnt[i] * 20 + i) < bu_best_sc:
                        bu_best_sc = bu_rk_cnt[i] * 20 + i; bu_best_r = i
                if bu_best_r >= 2:
                    for i in range(n_vis):
                        j = vis_pos[i]
                        if (not prot_fd[j]) and cur_hand[j].enh != ENH_STONE and cur_hand[j].rank_id == bu_best_r and n_drop < 2:
                            drop_out[n_drop] = j; n_drop += 1
        elif flush_arch and hl >= 2:
            req_bu = 4 if has_ff_fd else 5
            for s_id in range(4):
                n_cand_b = 0
                for i in range(n_vis):
                    j = vis_pos[i]
                    if (not prot_fd[j]) and _card_is_suit(&cur_hand[j], suit_list[s_id], has_sm, 1):
                        cand_buf[n_cand_b] = j; n_cand_b += 1
                if n_cand_b >= req_bu:
                    n_drop = 5 if n_cand_b >= 5 else n_cand_b
                    for i in range(n_drop): drop_out[i] = cand_buf[i]
                    break

    if n_drop == 0 and eff_flush_fd:
        anc_w_roll = 1.5 if (st.hand_present[HAND_FLUSH] and st.hand_level[HAND_FLUSH] >= 6) else 2.5
        best_s_sc = -1e18
        for s_id in range(4):
            sc_s = 0.0
            for i in range(n_vis):
                if _card_is_suit(&cur_hand[vis_pos[i]], suit_list[s_id], has_sm, 1):
                    sc_s += 1.0
            if debuff_suit_id > 0 and suit_list[s_id] == debuff_suit_id:
                sc_s -= 10.0
            else:
                if anc_suit_id > 0 and suit_list[s_id] == anc_suit_id: sc_s += anc_w_roll
                if has_blood_fd and suit_list[s_id] == SUIT_HEARTS: sc_s += 1.2
                if has_onyx_fd and suit_list[s_id] == SUIT_CLUBS: sc_s += 1.0
                if has_arrow_fd and suit_list[s_id] == SUIT_SPADES: sc_s += 0.8
            if sc_s > best_s_sc:
                best_s_sc = sc_s; best_s_id = suit_list[s_id]
        n_cand_b = 0
        for i in range(n_hand):
            if (cur_hand[i].hidden or cur_hid[i] or (not _card_is_suit(&cur_hand[i], best_s_id, has_sm, 1))) and (not prot_fd[i]):
                cand_buf[n_cand_b] = i; n_cand_b += 1
        if n_cand_b == 0:
            for i in range(n_hand):
                if cur_hand[i].hidden or cur_hid[i] or (not _card_is_suit(&cur_hand[i], best_s_id, has_sm, 1)):
                    cand_buf[n_cand_b] = i; n_cand_b += 1
        for i in range(1, n_cand_b):
            k = cand_buf[i]; j = i - 1
            while j >= 0 and disc_pri_fd[cand_buf[j]] > disc_pri_fd[k]:
                cand_buf[j + 1] = cand_buf[j]; j -= 1
            cand_buf[j + 1] = k
        n_drop = 5 if n_cand_b >= 5 else n_cand_b
        for i in range(n_drop): drop_out[i] = cand_buf[i]
    elif n_drop == 0 and has_bb and (not mouth_force_straight):
        for i in range(n_vis):
            k = vis_pos[i]
            if not (_card_is_suit(&cur_hand[k], SUIT_CLUBS, has_sm, 1) or _card_is_suit(&cur_hand[k], SUIT_SPADES, has_sm, 1)):
                reds_pos[n_reds] = k; n_reds += 1
                if (not cur_hand[k].debuff) and _card_is_face(&cur_hand[k], pareidolia, 0):
                    has_red_face = 1
                    c_a = 1 if cur_hand[k].enh == ENH_GLASS else 0
                    c_b = cur_hand[k].base_chips; c_c = cur_hand[k].rank_id
                    if keep_rf < 0 or c_a > best_rf_a or (c_a == best_rf_a and (c_b > best_rf_b or (c_b == best_rf_b and c_c > best_rf_c))):
                        keep_rf = k; best_rf_a = c_a; best_rf_b = c_b; best_rf_c = c_c
            else:
                if (not cur_hand[k].debuff) and _card_is_face(&cur_hand[k], pareidolia, 0):
                    has_black_face = 1
        if n_reds > 0 and has_face_xm_r and (not has_black_face) and has_red_face and keep_rf >= 0:
            j = 0
            for i in range(n_reds):
                if reds_pos[i] != keep_rf:
                    reds_pos[j] = reds_pos[i]; j += 1
            n_reds = j
        if n_reds > 0:
            n_cand_b = 0
            for i in range(n_reds):
                if not prot_fd[reds_pos[i]]:
                    cand_buf[n_cand_b] = reds_pos[i]; n_cand_b += 1
            if n_cand_b == 0:
                for i in range(n_reds):
                    cand_buf[n_cand_b] = reds_pos[i]; n_cand_b += 1
            for i in range(1, n_cand_b):
                k = cand_buf[i]; j = i - 1
                while j >= 0 and disc_pri_fd[cand_buf[j]] > disc_pri_fd[k]:
                    cand_buf[j + 1] = cand_buf[j]; j -= 1
                cand_buf[j + 1] = k
            n_drop = 5 if n_cand_b >= 5 else n_cand_b
            for i in range(n_drop): drop_out[i] = cand_buf[i]
            if hl == 1 and n_drop < 4:
                for i in range(15): rc[i] = 0
                for i in range(n_vis):
                    k = vis_pos[i]
                    if cur_hand[k].enh != ENH_STONE and (not cur_hand[k].debuff) and (2 <= cur_hand[k].rank_id <= 14):
                        rc[cur_hand[k].rank_id] += 1
                        if rc[cur_hand[k].rank_id] > max_pair_c: max_pair_c = rc[cur_hand[k].rank_id]
                if max_pair_c < 2:
                    for i in range(n_hand): in_drop[i] = 0
                    for i in range(n_drop): in_drop[drop_out[i]] = 1
                    for i in range(n_vis):
                        k = vis_pos[i]
                        if (not in_drop[k]) and (not prot_fd[k]):
                            extra_bb[n_extra_bb] = k; n_extra_bb += 1
                    for i in range(1, n_extra_bb):
                        k = extra_bb[i]; j = i - 1
                        while j >= 0 and disc_pri_fd[extra_bb[j]] > disc_pri_fd[k]:
                            extra_bb[j + 1] = extra_bb[j]; j -= 1
                        extra_bb[j + 1] = k
                    max_extra_bb = 5 - n_drop
                    if n_vis - n_drop - 3 < max_extra_bb:
                        max_extra_bb = n_vis - n_drop - 3
                    if max_extra_bb > n_extra_bb: max_extra_bb = n_extra_bb
                    for i in range(max_extra_bb):
                        drop_out[n_drop] = extra_bb[i]; n_drop += 1

    # Straight draw digging (Runner / Order / Shortcut / primary_hand == Straight / Mouth Straight / Eye pivot)
    if n_drop == 0 and (mouth_force_straight or ((not eff_flush_fd) and (not has_bb) and (not eye_straight_spent) and (not mouth_block_straight) and (primary_hand_id == HAND_STRAIGHT or has_runner_fd or has_order_fd or has_sc_fd or eye_st_sw))):
        for i in range(15): rc[i] = 0
        for i in range(n_vis):
            k = vis_pos[i]
            if cur_hand[k].enh != ENH_STONE and (not cur_hand[k].debuff) and (2 <= cur_hand[k].rank_id <= 14):
                rc[cur_hand[k].rank_id] += 1
        req_st = 4 if has_ff_fd else 5
        has_str_now = 0; s_len_fd = 0; s_skip_fd = 0
        for i in range(1, 15):
            if rc[14 if i == 1 else i] > 0:
                s_len_fd += 1; s_skip_fd = 0
                if s_len_fd >= req_st: has_str_now = 1; break
            elif has_sc_fd and (not s_skip_fd) and i != 14:
                s_skip_fd = 1
            else:
                s_len_fd = 0; s_skip_fd = 0
        if not has_str_now:
            w_span_fd = 7 if has_sc_fd else 5
            best_cov_fd = -1; best_hi_fd = 14
            for hi_fd in range(14, 4, -1):
                lo_fd = hi_fd - w_span_fd + 1
                if lo_fd < 1: lo_fd = 1
                cov_fd = 0
                for r_it_fd in range(lo_fd, hi_fd + 1):
                    if rc[14 if r_it_fd == 1 else r_it_fd] > 0: cov_fd += 1
                if cov_fd > best_cov_fd:
                    best_cov_fd = cov_fd; best_hi_fd = hi_fd
            if best_cov_fd >= (2 if mouth_force_straight else 3):
                lo_fd = best_hi_fd - w_span_fd + 1
                if lo_fd < 1: lo_fd = 1
                for i in range(n_hand): keep_st_flag[i] = 0
                for r_it_fd in range(lo_fd, best_hi_fd + 1):
                    rk_w_fd = 14 if r_it_fd == 1 else r_it_fd
                    best_crk_i = -1; best_crk_v = -10000
                    for i in range(n_vis):
                        k = vis_pos[i]
                        if cur_hand[k].enh != ENH_STONE and cur_hand[k].rank_id == rk_w_fd:
                            cur_crk_v = (0 if cur_hand[k].debuff else 100) - (50 if prot_fd[k] else 0) + cur_hand[k].base_chips
                            if cur_crk_v > best_crk_v:
                                best_crk_v = cur_crk_v; best_crk_i = k
                    if best_crk_i >= 0: keep_st_flag[best_crk_i] = 1
                n_cand_b = 0
                for i in range(n_hand):
                    if (not keep_st_flag[i]) and (not prot_fd[i]):
                        cand_buf[n_cand_b] = i; n_cand_b += 1
                if n_cand_b > 0:
                    for i in range(1, n_cand_b):
                        k = cand_buf[i]; j = i - 1
                        while j >= 0 and disc_pri_fd[cand_buf[j]] > disc_pri_fd[k]:
                            cand_buf[j + 1] = cand_buf[j]; j -= 1
                        cand_buf[j + 1] = k
                    n_drop = 5 if n_cand_b >= 5 else n_cand_b
                    for i in range(n_drop): drop_out[i] = cand_buf[i]

    if n_drop == 0 and (not eye_flush_spent) and (not mouth_block_flush) and st.ante <= 2:
        has_early_scoring = 0
        for i in range(n_jokers):
            if (not sim_jokers[i].debuff) and (not sim_jokers[i].hidden):
                if not (0 < sim_jokers[i].key_id < 152 and _NON_SCORING_EARLY_TBL[sim_jokers[i].key_id]):
                    has_early_scoring = 1; break
        if not has_early_scoring:
            min_sk = 3 if (st.ante == 1 and p_sc < 95.0) else 4
            for s_id in range(4):
                s_cnt = 0; s_chips = 0
                for i in range(n_vis):
                    k = vis_pos[i]
                    if (not cur_hand[k].debuff) and _card_is_suit(&cur_hand[k], suit_list[s_id], has_sm, 1):
                        s_cnt += 1; s_chips += cur_hand[k].base_chips
                if s_cnt > best_cnt or (s_cnt == best_cnt and s_chips > best_chips):
                    best_cnt = s_cnt; best_chips = s_chips; best_s_id = suit_list[s_id]
            if best_cnt >= min_sk:
                n_cand_b = 0
                for i in range(n_hand):
                    if (cur_hid[i] or cur_hand[i].debuff or (not _card_is_suit(&cur_hand[i], best_s_id, has_sm, 1))) and (not prot_fd[i]):
                        cand_buf[n_cand_b] = i; n_cand_b += 1
                if n_cand_b == 0:
                    for i in range(n_hand):
                        if cur_hid[i] or cur_hand[i].debuff or (not _card_is_suit(&cur_hand[i], best_s_id, has_sm, 1)):
                            cand_buf[n_cand_b] = i; n_cand_b += 1
                for i in range(1, n_cand_b):
                    k = cand_buf[i]; j = i - 1
                    while j >= 0 and disc_pri_fd[cand_buf[j]] > disc_pri_fd[k]:
                        cand_buf[j + 1] = cand_buf[j]; j -= 1
                    cand_buf[j + 1] = k
                n_drop = 5 if n_cand_b >= 5 else n_cand_b
                for i in range(n_drop): drop_out[i] = cand_buf[i]

    cdef bint is_mark_keep_hid = 0, owns_trib_fd = 0, is_h, has_pair_club = 0
    cdef int sort_a[MAX_ROLL_CARDS]
    cdef int sort_b[MAX_ROLL_CARDS]
    cdef int sort_c[MAX_ROLL_CARDS]
    cdef int np_pos[MAX_ROLL_CARDS]
    cdef int np_all[MAX_ROLL_CARDS]
    cdef int n_np = 0, n_np_all = 0, protect_sd_pos = -1, best_sd_chips = -1, best_sd_rk = -1, best_r = -1, best_r_cnt = -1, best_r_sd = -1, cur_r_sd = 0, limit_d, allow_5_c
    cdef int sd_ia, sd_ib, sd_ka, sd_kb

    if n_drop == 0:
        for i in range(n_jokers):
            k = sim_jokers[i].key_id
            if is_mark and (not sim_jokers[i].debuff) and (not sim_jokers[i].hidden) and k in (JK_PHOTOGRAPH, JK_TRIBOULET, JK_BARON, JK_SHOOT_THE_MOON, JK_SOCK_AND_BUSKIN):
                is_mark_keep_hid = 1
            if (not sim_jokers[i].hidden) and k == JK_TRIBOULET and (not (sim_jokers[i].perishable and sim_jokers[i].perish_tally == 0)):
                owns_trib_fd = 1

        for i in range(15): rc[i] = 0
        max_pair_c = 0
        for i in range(n_vis):
            k = vis_pos[i]
            if cur_hand[k].enh != ENH_STONE and (not cur_hand[k].debuff) and (2 <= cur_hand[k].rank_id <= 14):
                rc[cur_hand[k].rank_id] += 1
                if rc[cur_hand[k].rank_id] > max_pair_c: max_pair_c = rc[cur_hand[k].rank_id]

        # Hit the Road Jack discard priority
        if has_htr_fd:
            for i in range(n_hand): in_drop[i] = 0
            for i in range(n_vis):
                k = vis_pos[i]
                if (not cur_hand[k].debuff) and cur_hand[k].enh != ENH_STONE and cur_hand[k].rank_id == 11 and (not prot_fd[k]):
                    if n_drop < 5:
                        drop_out[n_drop] = k; in_drop[k] = 1; n_drop += 1
            if n_drop > 0 and n_drop < 5:
                n_cand_b = 0
                for i in range(n_hand):
                    is_h = cur_hand[i].hidden or cur_hid[i]
                    if (not in_drop[i]) and (not prot_fd[i]) and (
                        cur_hand[i].debuff or (is_h and not is_mark_keep_hid)
                        or ((not is_h) and (cur_hand[i].rank_id < 2 or cur_hand[i].rank_id > 14 or rc[cur_hand[i].rank_id] < 2))
                    ):
                        cand_buf[n_cand_b] = i; n_cand_b += 1
                for i in range(1, n_cand_b):
                    k = cand_buf[i]; j = i - 1
                    while j >= 0 and disc_pri_fd[cand_buf[j]] > disc_pri_fd[k]:
                        cand_buf[j + 1] = cand_buf[j]; j -= 1
                    cand_buf[j + 1] = k
                for i in range(n_cand_b):
                    if n_drop < 5:
                        drop_out[n_drop] = cand_buf[i]; n_drop += 1

        if n_drop == 0 and owns_trib_fd and rc[12] < 2 and rc[13] < 2:
            for i in range(n_hand):
                is_h = cur_hand[i].hidden or cur_hid[i]
                if cur_hand[i].debuff or (is_h and not is_mark_keep_hid) or (
                    (not is_h) and (cur_hand[i].enh == ENH_STONE or (cur_hand[i].rank_id != 12 and cur_hand[i].rank_id != 13))
                    and (not prot_fd[i])
                ):
                    np_pos[n_np] = i
                    sort_a[n_np] = 0 if cur_hand[i].debuff else 1
                    sort_b[n_np] = 0 if ((2 <= cur_hand[i].rank_id <= 14) and rc[cur_hand[i].rank_id] < 2) else 1
                    sort_c[n_np] = disc_pri_fd[i]
                    n_np += 1
            if n_np > 0:
                for i in range(1, n_np):
                    k = np_pos[i]; c_a = sort_a[i]; c_b = sort_b[i]; c_c = sort_c[i]; j = i - 1
                    while j >= 0 and (sort_a[j] > c_a or (sort_a[j] == c_a and (sort_b[j] > c_b or (sort_b[j] == c_b and sort_c[j] > c_c)))):
                        np_pos[j + 1] = np_pos[j]; sort_a[j + 1] = sort_a[j]; sort_b[j + 1] = sort_b[j]; sort_c[j + 1] = sort_c[j]; j -= 1
                    np_pos[j + 1] = k; sort_a[j + 1] = c_a; sort_b[j + 1] = c_b; sort_c[j + 1] = c_c
                n_drop = 5 if n_np >= 5 else n_np
                for i in range(n_drop): drop_out[i] = np_pos[i]

        if n_drop == 0:
            # Seeing Double protection: keep best live Club if no paired rank has a live Club
            if has_sd_fd and (not flush_arch) and (not has_bb):
                for i in range(n_vis):
                    k = vis_pos[i]
                    if (not cur_hand[k].debuff) and cur_hand[k].enh != ENH_STONE and _card_is_suit(&cur_hand[k], SUIT_CLUBS, has_sm, 0):
                        if 2 <= cur_hand[k].rank_id <= 14 and rc[cur_hand[k].rank_id] >= 2:
                            has_pair_club = 1; break
                        if cur_hand[k].base_chips > best_sd_chips or (cur_hand[k].base_chips == best_sd_chips and cur_hand[k].rank_id > best_sd_rk):
                            best_sd_chips = cur_hand[k].base_chips; best_sd_rk = cur_hand[k].rank_id; protect_sd_pos = k
                if has_pair_club:
                    protect_sd_pos = -1

            n_np = 0; n_np_all = 0
            for i in range(n_hand):
                is_h = cur_hand[i].hidden or cur_hid[i]
                if cur_hand[i].debuff or (is_h and not is_mark_keep_hid) or ((not is_h) and (cur_hand[i].rank_id < 2 or cur_hand[i].rank_id > 14 or rc[cur_hand[i].rank_id] < 2)):
                    if i == protect_sd_pos:
                        continue
                    np_all[n_np_all] = i; n_np_all += 1
                    if not prot_fd[i]:
                        np_pos[n_np] = i
                        sort_a[n_np] = 0 if cur_hand[i].debuff else (1 if (is_h and is_mark_keep_hid) else 0)
                        sort_b[n_np] = 10 if (is_h and is_mark_keep_hid) else disc_pri_fd[i]
                        n_np += 1
            if n_np_all == 0 and protect_sd_pos >= 0:
                np_all[0] = protect_sd_pos; n_np_all = 1
                if not prot_fd[protect_sd_pos]:
                    np_pos[0] = protect_sd_pos; sort_a[0] = 0; sort_b[0] = disc_pri_fd[protect_sd_pos]; n_np = 1

            if n_np > 0:
                for i in range(1, n_np):
                    k = np_pos[i]; c_a = sort_a[i]; c_b = sort_b[i]; j = i - 1
                    while j >= 0 and (sort_a[j] > c_a or (sort_a[j] == c_a and sort_b[j] > c_b)):
                        np_pos[j + 1] = np_pos[j]; sort_a[j + 1] = sort_a[j]; sort_b[j + 1] = sort_b[j]; j -= 1
                    np_pos[j + 1] = k; sort_a[j + 1] = c_a; sort_b[j + 1] = c_b
                allow_5_c = 1 if (hl == 1 or (need_now > 0.0 and ((p_sc * <double>hl < need_now) or (max_pair_c < 2 and p_sc < need_now * 0.35))) or (is_eye_fd and pr_lk and tp_lk and (not has_ready_pr_eye))) else 0
                limit_d = 5 if allow_5_c else 4
                n_drop = limit_d if n_np >= limit_d else n_np
                for i in range(n_drop): drop_out[i] = np_pos[i]
            elif (hl == 1 or mouth_oh_id_fd == HAND_THREE_KIND or mouth_oh_id_fd == HAND_FOUR_KIND or mouth_oh_id_fd == HAND_FIVE_KIND or (is_eye_fd and pr_lk and tp_lk)) and n_np_all == 0:
                best_r = -1; best_r_cnt = -1; best_r_sd = -1
                for i in range(14, 1, -1):
                    if rc[i] <= 0:
                        continue
                    cur_r_sd = 0
                    if has_sd_fd and rc[i] >= 2:
                        for sd_ia in range(n_vis):
                            sd_ka = vis_pos[sd_ia]
                            if (not cur_hand[sd_ka].debuff) and cur_hand[sd_ka].enh != ENH_STONE and cur_hand[sd_ka].rank_id == i and _card_is_suit(&cur_hand[sd_ka], SUIT_CLUBS, has_sm, 0):
                                for sd_ib in range(n_vis):
                                    sd_kb = vis_pos[sd_ib]
                                    if sd_kb != sd_ka and (not cur_hand[sd_kb].debuff) and cur_hand[sd_kb].enh != ENH_STONE and cur_hand[sd_kb].rank_id == i and (
                                        _card_is_suit(&cur_hand[sd_kb], SUIT_HEARTS, has_sm, 0)
                                        or _card_is_suit(&cur_hand[sd_kb], SUIT_DIAMONDS, has_sm, 0)
                                        or _card_is_suit(&cur_hand[sd_kb], SUIT_SPADES, has_sm, 0)
                                    ):
                                        cur_r_sd = 1; break
                                if cur_r_sd: break
                    if rc[i] > best_r_cnt or (rc[i] == best_r_cnt and (cur_r_sd > best_r_sd or (cur_r_sd == best_r_sd and i > best_r))):
                        best_r_cnt = rc[i]; best_r_sd = cur_r_sd; best_r = i
                for i in range(n_hand):
                    is_h = cur_hand[i].hidden or cur_hid[i]
                    if (is_h and not is_mark_keep_hid) or ((not is_h) and cur_hand[i].rank_id != best_r and (not prot_fd[i])):
                        drop_out[n_drop] = i; n_drop += 1
                        if n_drop == 5: break
            elif n_np_all > 0:
                # Only protected cards exist as non-pairs; last-resort discard sorted by disc_pri_fd
                for i in range(n_np_all):
                    k = np_all[i]
                    is_h = cur_hand[k].hidden or cur_hid[k]
                    np_pos[i] = k
                    sort_a[i] = 0 if cur_hand[k].debuff else 1
                    sort_b[i] = 10 if (is_h and is_mark_keep_hid) else disc_pri_fd[k]
                for i in range(1, n_np_all):
                    k = np_pos[i]; c_a = sort_a[i]; c_b = sort_b[i]; j = i - 1
                    while j >= 0 and (sort_a[j] > c_a or (sort_a[j] == c_a and sort_b[j] > c_b)):
                        np_pos[j + 1] = np_pos[j]; sort_a[j + 1] = sort_a[j]; sort_b[j + 1] = sort_b[j]; j -= 1
                    np_pos[j + 1] = k; sort_a[j + 1] = c_a; sort_b[j + 1] = c_b
                limit_d = 5 if hl == 1 else 4
                n_drop = limit_d if n_np_all >= limit_d else n_np_all
                for i in range(n_drop): drop_out[i] = np_pos[i]

    if is_serpent:
        if has_bb and n_drop > 3: n_drop = 3
        elif (not has_bb) and n_drop > 1: n_drop = 1

    cdef bint has_f = 0
    if forced_idx >= 0 and n_drop > 0:
        for i in range(n_drop):
            if drop_out[i] == forced_idx:
                has_f = 1; break
        if not has_f:
            if n_drop < 5:
                drop_out[n_drop] = forced_idx; n_drop += 1
            else:
                drop_out[n_drop - 1] = forced_idx
    return n_drop


cdef class FastShufflePack:
    cdef int n_samples
    cdef int* pile_offsets
    cdef CardC* piles
    cdef int* hid_offsets
    cdef int* hid_idxs
    cdef CardC* hid_cards

    def __cinit__(self):
        self.n_samples = 0
        self.pile_offsets = NULL
        self.piles = NULL
        self.hid_offsets = NULL
        self.hid_idxs = NULL
        self.hid_cards = NULL

    def __dealloc__(self):
        if self.pile_offsets != NULL: free(self.pile_offsets); self.pile_offsets = NULL
        if self.piles != NULL: free(self.piles); self.piles = NULL
        if self.hid_offsets != NULL: free(self.hid_offsets); self.hid_offsets = NULL
        if self.hid_idxs != NULL: free(self.hid_idxs); self.hid_idxs = NULL
        if self.hid_cards != NULL: free(self.hid_cards); self.hid_cards = NULL

    def __init__(self, list shuffles):
        cdef int n, total_p = 0, total_h = 0, s_i, p_off = 0, h_off = 0, idx_k
        if shuffles is None:
            raise ValueError("shuffles cannot be None")
        if self.pile_offsets != NULL: free(self.pile_offsets); self.pile_offsets = NULL
        if self.piles != NULL: free(self.piles); self.piles = NULL
        if self.hid_offsets != NULL: free(self.hid_offsets); self.hid_offsets = NULL
        if self.hid_idxs != NULL: free(self.hid_idxs); self.hid_idxs = NULL
        if self.hid_cards != NULL: free(self.hid_cards); self.hid_cards = NULL
        self.n_samples = 0

        n = <int>len(shuffles)
        self.pile_offsets = <int*>malloc(<size_t>(n + 1) * sizeof(int))
        if self.pile_offsets == NULL:
            raise MemoryError("Failed to allocate FastShufflePack.pile_offsets")
        self.hid_offsets = <int*>malloc(<size_t>(n + 1) * sizeof(int))
        if self.hid_offsets == NULL:
            raise MemoryError("Failed to allocate FastShufflePack.hid_offsets")
        for s_i in range(n):
            self.pile_offsets[s_i] = total_p
            self.hid_offsets[s_i] = total_h
            pile, hid_map = shuffles[s_i]
            if pile is None or hid_map is None:
                raise ValueError("shuffle entry (pile, hid_map) cannot be None")
            total_p += <int>len(pile)
            total_h += <int>len(hid_map)
        self.pile_offsets[n] = total_p
        self.hid_offsets[n] = total_h

        self.piles = <CardC*>malloc(<size_t>(total_p if total_p > 0 else 1) * sizeof(CardC))
        if self.piles == NULL:
            raise MemoryError("Failed to allocate FastShufflePack.piles")
        self.hid_idxs = <int*>malloc(<size_t>(total_h if total_h > 0 else 1) * sizeof(int))
        if self.hid_idxs == NULL:
            raise MemoryError("Failed to allocate FastShufflePack.hid_idxs")
        self.hid_cards = <CardC*>malloc(<size_t>(total_h if total_h > 0 else 1) * sizeof(CardC))
        if self.hid_cards == NULL:
            raise MemoryError("Failed to allocate FastShufflePack.hid_cards")

        for s_i in range(n):
            pile, hid_map = shuffles[s_i]
            for c_obj in pile:
                _pack_card(c_obj, &self.piles[p_off], p_off, 1, 1)
                p_off += 1
            for h_idx, h_card in hid_map.items():
                idx_k = <int>h_idx
                self.hid_idxs[h_off] = idx_k
                _pack_card(h_card, &self.hid_cards[h_off], idx_k, 1, 1)
                h_off += 1
        self.n_samples = n


cdef inline bint _is_er_live_joker_c(const JokerC* j) noexcept nogil:
    return (not j.hidden) and (not j.debuff) and (not (j.perishable and j.perish_tally >= 0 and j.perish_tally <= 1))


cdef inline int _count_end_round_mime_reps_c(const JokerC* jokers, int n_jokers) noexcept nogil:
    cdef int i, cur, k, reps = 0, add_v
    cdef unsigned long long vis_mask
    for i in range(n_jokers):
        if not _is_er_live_joker_c(&jokers[i]):
            continue
        k = jokers[i].key_id
        if k == JK_MIME:
            add_v = <int>jokers[i].extra_num if (jokers[i].has_extra_num and jokers[i].extra_num >= 1.0) else 1
            reps += add_v
        elif k == JK_BLUEPRINT or k == JK_BRAINSTORM:
            cur = i; vis_mask = 0ULL
            while 0 <= cur < n_jokers and cur < 64 and not ((vis_mask >> cur) & 1ULL):
                vis_mask |= (1ULL << cur)
                if not _is_er_live_joker_c(&jokers[cur]):
                    break
                k = jokers[cur].key_id
                if k == JK_BLUEPRINT: cur += 1
                elif k == JK_BRAINSTORM: cur = 0
                else:
                    if k == JK_MIME:
                        add_v = <int>jokers[cur].extra_num if (jokers[cur].has_extra_num and jokers[cur].extra_num >= 1.0) else 1
                        reps += add_v
                    break
    return reps


cdef inline int _count_live_joker_copies_c(const JokerC* jokers, int n_jokers, int target_kid) noexcept nogil:
    cdef int i, tgt, cnt = 0, k
    for i in range(n_jokers):
        if jokers[i].hidden or jokers[i].debuff:
            continue
        k = jokers[i].key_id
        if k == target_kid:
            cnt += 1
        elif k == JK_BLUEPRINT or k == JK_BRAINSTORM:
            tgt = _resolve_bp_c(jokers, n_jokers, i)
            if tgt >= 0 and jokers[tgt].key_id == target_kid:
                cnt += 1
    return cnt


cdef inline void _score_terminal_trajectory_c(
    int base_ante,
    int base_hands_left,
    bint raw_blind_boss,
    bint is_green_deck,
    int c_slots_rem,
    int mime_reps,
    int last_hand_id,
    int primary_hand_id,
    double cur_chips,
    double start_chips,
    double target_chips,
    double remaining_total,
    int hl,
    int dl,
    double dollar_per_hand,
    double side_val,
    double win_only_dol_val,
    double trash_hand_pen,
    double cont_mult,
    const CardC* cur_hand,
    const bint* cur_hid,
    int n_hand,
    bint mr_bones_roll,
    double bones_target_roll,
    bint is_crimson,
    double* added_out,
    double* clear_out,
    double* util_out,
    int use_sw,
    double sw_end_w,
    double sw_blue,
    double sw_gold,
) noexcept nogil:
    cdef double added_score = cur_chips - start_chips
    if added_score < 0.0: added_score = 0.0
    added_out[0] = added_score
    cdef double hand_dol, end_bonus, util_inc, prog_b, prog, prog_w, dead_side, b_val
    cdef int c_slots_end = c_slots_rem if c_slots_rem > 0 else 0
    cdef int i, b_trigs, g_trigs

    if cur_chips >= target_chips:
        if base_ante == 8 and raw_blind_boss:
            clear_out[0] = 1.0
            util_out[0] = 1.0 - trash_hand_pen
            return
        if use_sw:
            hand_dol = <double>hl * dollar_per_hand
            end_bonus = hand_dol + side_val + win_only_dol_val
            if is_green_deck:
                end_bonus += <double>dl
            for i in range(n_hand):
                if cur_hid[i] or cur_hand[i].hidden:
                    continue
                if (not cur_hand[i].debuff) and cur_hand[i].seal == SEAL_BLUE and c_slots_end > 0:
                    b_trigs = 1 + mime_reps
                    if b_trigs > c_slots_end: b_trigs = c_slots_end
                    if sw_blue >= 0.0:
                        b_val = sw_blue if (last_hand_id >= 0 and last_hand_id == primary_hand_id) else (0.45 * sw_blue if last_hand_id >= 0 else 0.70 * sw_blue)
                    else:
                        b_val = 6.5 if (last_hand_id >= 0 and last_hand_id == primary_hand_id) else (3.0 if last_hand_id >= 0 else 4.5)
                    end_bonus += b_val * <double>b_trigs
                    c_slots_end -= b_trigs
                if cur_hand[i].enh == ENH_GOLD and (not cur_hand[i].debuff):
                    g_trigs = 1 + (1 if cur_hand[i].seal == SEAL_RED else 0) + mime_reps
                    end_bonus += sw_gold * <double>g_trigs
            if end_bonus < -40.0: end_bonus = -40.0
            elif end_bonus > 80.0: end_bonus = 80.0
            util_inc = cont_mult + sw_end_w * end_bonus - trash_hand_pen
            clear_out[0] = cont_mult
            util_out[0] = util_inc
            return
        hand_dol = <double>hl * dollar_per_hand * (0.55 if base_ante <= 2 else 1.0)
        end_bonus = hand_dol + side_val + win_only_dol_val
        if is_green_deck:
            end_bonus += <double>dl * (0.55 if base_ante <= 2 else 1.0)
        for i in range(n_hand):
            if cur_hid[i] or cur_hand[i].hidden:
                continue
            if (not cur_hand[i].debuff) and cur_hand[i].seal == SEAL_BLUE and c_slots_end > 0:
                b_trigs = 1 + mime_reps
                if b_trigs > c_slots_end: b_trigs = c_slots_end
                b_val = 6.5 if (last_hand_id >= 0 and last_hand_id == primary_hand_id) else (3.0 if last_hand_id >= 0 else 4.5)
                end_bonus += b_val * <double>b_trigs
                c_slots_end -= b_trigs
            if cur_hand[i].enh == ENH_GOLD and (not cur_hand[i].debuff):
                g_trigs = 1 + (1 if cur_hand[i].seal == SEAL_RED else 0) + mime_reps
                end_bonus += 3.0 * <double>g_trigs
        if end_bonus < -30.0: end_bonus = -30.0
        elif end_bonus > 45.0: end_bonus = 45.0
        util_inc = cont_mult + (0.005 if base_ante >= 5 else 0.018) * end_bonus - trash_hand_pen
        clear_out[0] = cont_mult
        util_out[0] = util_inc
        return

    if mr_bones_roll and cur_chips >= bones_target_roll:
        prog_b = added_score / remaining_total
        if prog_b > 0.99: prog_b = 0.99
        if base_ante == 8 and raw_blind_boss and (not is_crimson):
            clear_out[0] = 1.0
            util_out[0] = 0.995 + 0.010 * prog_b - trash_hand_pen
            return
        clear_out[0] = 0.65
        util_out[0] = 0.65 + 0.08 * prog_b - trash_hand_pen
        return

    prog = added_score / remaining_total
    if prog > 0.99: prog = 0.99
    prog_w = 0.02 if base_hands_left == 1 else 0.24
    dead_side = 0.0 if (base_ante == 8 and raw_blind_boss) else (side_val if side_val < 0.0 else 0.0)
    if dead_side < -14.0: dead_side = -14.0
    clear_out[0] = 0.0
    util_out[0] = prog_w * (prog * prog) + 0.005 * dead_side - trash_hand_pen


cdef inline void _crimson_next_victim_c(
    JokerC* jokers,
    const bint* perm_debuff,
    int n_j,
    int rng_sample_idx,
    int hl,
    int base_hands_left,
) noexcept nogil:
    cdef bint is_dead[MAX_STACK_JOKERS]
    cdef int pool[MAX_STACK_JOKERS]
    cdef int i, prev_v = -1, pool_n = 0, pick_idx, chosen
    cdef unsigned long long z
    if n_j <= 0:
        return
    for i in range(n_j):
        if perm_debuff[i]:
            is_dead[i] = 1
        elif jokers[i].debuff and jokers[i].key_id == JK_ICE_CREAM and jokers[i].extra_is_dict and jokers[i].ex_chips <= 0.0:
            is_dead[i] = 1
        elif jokers[i].debuff and jokers[i].key_id == JK_SELZER and jokers[i].has_extra_num and jokers[i].extra_num <= 0.0:
            is_dead[i] = 1
        else:
            is_dead[i] = 0
        if prev_v < 0 and jokers[i].debuff and (not is_dead[i]) and (not jokers[i].hidden):
            prev_v = i
    for i in range(n_j):
        if (not is_dead[i]) and (not jokers[i].hidden) and i != prev_v:
            pool[pool_n] = i
            pool_n += 1
    if pool_n == 0:
        for i in range(n_j):
            if (not is_dead[i]) and (not jokers[i].hidden):
                pool[pool_n] = i
                pool_n += 1
    if pool_n == 0:
        return
    if hl == base_hands_left - 1:
        pick_idx = rng_sample_idx % pool_n
        if pick_idx < 0:
            pick_idx += pool_n
    else:
        z = (
            (<unsigned long long>(rng_sample_idx + 1)) * 0x9E3779B97F4A7C15ULL
            + (<unsigned long long>(hl + 1)) * 0x517CC1B727220A95ULL
        )
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL
        z = z ^ (z >> 31)
        pick_idx = <int>((z >> 16) % (<unsigned long long>pool_n))
    chosen = pool[pick_idx]
    for i in range(n_j):
        jokers[i].debuff = 1 if (is_dead[i] or i == chosen) else 0


cdef class FastRolloutCtx:
    cdef StateC base_st
    cdef CardC base_hand_c[MAX_ROLL_CARDS]
    cdef int base_hand_len
    cdef CardC base_deck[MAX_DECK_CARDS]
    cdef int base_deck_len
    cdef JokerC base_jokers[MAX_STACK_JOKERS]
    cdef int n_jokers
    cdef bint perm_debuff[MAX_STACK_JOKERS]

    cdef int base_ante, base_hands_left, h_size, eff_base_disc, base_c_slots_rem
    cdef bint raw_blind_boss, is_ante8_boss, is_green_deck
    cdef double target_chips, start_chips, remaining_total, bones_target_roll, dollar_per_hand, wheel_prob, ob_horizon
    cdef bint mr_bones_roll, boss_active, has_dyn_copier_tgt, flush_arch, has_bull_or_boot
    cdef int boss_k, primary_hand_id, anc_suit_id, debuff_suit_id, ox_hand_id
    cdef bint is_serpent, is_hook, is_fish, is_house, is_mouth, is_eye, is_arm, is_tooth, is_mark, is_wheel, is_crimson, is_bell
    cdef bint has_ff, has_sc, has_sm, has_sp, pareidolia, has_bb, has_burnt, has_green, has_ramen, has_banner, has_rtb
    cdef bint has_delayed, has_trading, has_glass_joker, has_matador, has_photo_r_static
    cdef int mail_rank_id, castle_suit_id
    cdef int use_sw
    cdef double sw_end_w, sw_blue, sw_gold, sw_purp, sw_mult, sw_chips, sw_xmult, sw_glass, sw_hr
    cdef bint has_telescope_sw

    def __init__(
        self,
        object base_state,
        list opt_sim_jokers,
        str primary_hand,
        bint flush_arch,
        int anc_suit_id,
        int debuff_suit_id,
        int mail_rank_id,
        int castle_suit_id,
        int ox_hand_id,
        bint has_dyn_copier_tgt,
        int use_sw=0,
        double sw_end_w=0.0,
        double sw_blue=-1.0,
        double sw_gold=3.0,
        double sw_purp=3.5,
        double sw_mult=0.0,
        double sw_chips=0.0,
        double sw_xmult=0.0,
        double sw_glass=4.0,
        bint has_telescope_sw=0,
        double sw_hr=0.0,
    ):
        _pack_state_common(base_state, &self.base_st, 1, 1, 1, 1, 1, 1, 1)
        self.base_ante = <int>base_state.ante
        self.base_st.ante = self.base_ante
        self.base_hands_left = <int>base_state.hands_left
        self.raw_blind_boss = 1 if base_state.blind.boss else 0
        self.is_ante8_boss = 1 if (self.base_ante == 8 and self.raw_blind_boss) else 0
        cdef int ob_rem_a = 8 - self.base_ante
        if ob_rem_a < 0: ob_rem_a = 0
        self.ob_horizon = 0.0 if self.is_ante8_boss else (<double>(ob_rem_a + (0 if self.raw_blind_boss else 1)) / 3.0)
        if self.ob_horizon > 1.0: self.ob_horizon = 1.0
        cdef int obs_disc_c = <int>(base_state.base_discards or 0)
        if obs_disc_c <= 0:
            obs_disc_c = <int>(base_state.discards_left or 0) + <int>(base_state.discards_used or 0)
        if obs_disc_c > 0:
            self.eff_base_disc = obs_disc_c
        elif (
            <int>(base_state.base_hands or 0) > 0
            or base_state.has_voucher("v_petroglyph")
            or base_state.has_joker("j_burglar")
            or (self.base_st.effective_blind_active and self.base_st.blind_key_id == BL_WATER)
        ):
            self.eff_base_disc = 0
        else:
            self.eff_base_disc = 2 if (<int>base_state.stake >= 5) else 3
        cdef int cs_rem = <int>base_state.consumable_slots - <int>len(base_state.consumables)
        self.base_c_slots_rem = cs_rem if cs_rem > 0 else 0
        self.is_green_deck = (self.base_st.deck_id == DECK_GREEN)
        self.dollar_per_hand = 2.0 if self.is_green_deck else 1.0

        self.target_chips = <double>base_state.blind.chips_needed
        self.start_chips = <double>base_state.chips
        self.remaining_total = self.target_chips - self.start_chips
        if self.remaining_total < 1.0: self.remaining_total = 1.0
        self.mr_bones_roll = 1 if base_state.has_joker("j_mr_bones") else 0
        # Exact ceil(target_chips * 0.25) matching Python math.ceil
        cdef double qtr = self.target_chips * 0.25
        cdef double qtr_fl = floor(qtr)
        self.bones_target_roll = qtr_fl if qtr == qtr_fl else (qtr_fl + 1.0)

        self.h_size = <int>base_state.hand_size
        if self.h_size < 1: self.h_size = 1

        cdef list hand_l = base_state.hand
        cdef int n_h = <int>len(hand_l)
        if n_h > MAX_ROLL_CARDS: n_h = MAX_ROLL_CARDS
        self.base_hand_len = n_h
        cdef int i, k
        for i in range(n_h):
            _pack_card(hand_l[i], &self.base_hand_c[i], i, 1, 1)

        cdef list deck_l = base_state.full_deck if base_state.full_deck else base_state.remaining_deck
        cdef int n_dk = <int>len(deck_l) if deck_l is not None else 0
        if n_dk > MAX_DECK_CARDS: n_dk = MAX_DECK_CARDS
        self.base_deck_len = n_dk
        for i in range(n_dk):
            _pack_card(deck_l[i], &self.base_deck[i], i, 0, 0)

        cdef int n_j = <int>len(opt_sim_jokers)
        if n_j > MAX_STACK_JOKERS: n_j = MAX_STACK_JOKERS
        self.n_jokers = n_j
        self.has_ff = 0; self.has_sc = 0; self.has_sm = 0; self.has_sp = 0; self.pareidolia = 0
        self.has_bb = 0; self.has_burnt = 0; self.has_green = 0; self.has_ramen = 0; self.has_banner = 0; self.has_rtb = 0
        self.has_delayed = 0; self.has_trading = 0; self.has_glass_joker = 0; self.has_matador = 0
        self.has_bull_or_boot = 0
        for i in range(n_j):
            _pack_joker(opt_sim_jokers[i], &self.base_jokers[i], i, self.base_st.todo_hand_id, 1)
            self.perm_debuff[i] = (
                self.base_jokers[i].debuff
                and self.base_jokers[i].perishable
                and self.base_jokers[i].perish_tally == 0
            )
            if (not self.base_jokers[i].debuff) and (not self.base_jokers[i].hidden):
                k = self.base_jokers[i].key_id
                if k == JK_FOUR_FINGERS: self.has_ff = 1
                elif k == JK_SHORTCUT: self.has_sc = 1
                elif k == JK_SMEARED: self.has_sm = 1
                elif k == JK_SPLASH: self.has_sp = 1
                elif k == JK_PAREIDOLIA: self.pareidolia = 1
                elif k == JK_BLACKBOARD: self.has_bb = 1
                elif k == JK_BURNT: self.has_burnt = 1
                elif k == JK_GREEN_JOKER: self.has_green = 1
                elif k == JK_RAMEN: self.has_ramen = 1
                elif k == JK_BANNER: self.has_banner = 1
                elif k == JK_RIDE_THE_BUS: self.has_rtb = 1
                elif k == JK_DELAYED_GRAT: self.has_delayed = 1
                elif k == JK_TRADING: self.has_trading = 1
                elif k == JK_GLASS: self.has_glass_joker = 1
                elif k == JK_MATADOR: self.has_matador = 1
                elif k == JK_BULL or k == JK_BOOTSTRAPS: self.has_bull_or_boot = 1

        self.boss_active = self.base_st.effective_blind_active
        self.boss_k = self.base_st.blind_key_id if self.boss_active else BL_NONE
        self.is_serpent = self.boss_active and (self.boss_k == BL_SERPENT)
        self.is_hook = self.boss_active and (self.boss_k == BL_HOOK)
        self.is_fish = self.boss_active and (self.boss_k == BL_FISH)
        self.is_house = self.boss_active and (self.boss_k == BL_HOUSE)
        self.is_mouth = self.boss_active and (self.boss_k == BL_MOUTH)
        self.is_eye = self.boss_active and (self.boss_k == BL_EYE)
        self.is_arm = self.boss_active and (self.boss_k == BL_ARM)
        self.is_tooth = self.boss_active and (self.boss_k == BL_TOOTH)
        self.is_mark = self.boss_active and (self.boss_k == BL_MARK)
        self.is_wheel = self.boss_active and (self.boss_k == BL_WHEEL)
        self.is_crimson = self.boss_active and (self.boss_k == BL_FINAL_HEART)
        self.is_bell = self.boss_active and (self.boss_k == BL_FINAL_BELL)

        self.wheel_prob = 0.0
        if self.is_wheel:
            self.wheel_prob = (self.base_st.probabilities_normal if self.base_st.probabilities_normal != 0.0 else 1.0) / 7.0
            if self.wheel_prob > 1.0: self.wheel_prob = 1.0

        self.primary_hand_id = <int>_HAND_NAME_TO_ID.get(primary_hand, HAND_HIGH_CARD)
        self.flush_arch = flush_arch
        self.anc_suit_id = anc_suit_id
        self.debuff_suit_id = debuff_suit_id
        self.mail_rank_id = mail_rank_id
        self.castle_suit_id = castle_suit_id
        self.ox_hand_id = ox_hand_id
        self.has_dyn_copier_tgt = has_dyn_copier_tgt
        self.use_sw = 0 if self.is_ante8_boss else (1 if use_sw else 0)
        self.sw_end_w = sw_end_w
        self.sw_blue = sw_blue
        self.sw_gold = sw_gold
        self.sw_purp = sw_purp
        self.sw_mult = sw_mult
        self.sw_chips = sw_chips
        self.sw_xmult = sw_xmult
        self.sw_glass = sw_glass
        self.has_telescope_sw = 1 if (self.use_sw and has_telescope_sw) else 0
        self.sw_hr = sw_hr

    cdef void _run_sample_followup_c(
        self,
        int sample_idx,
        int action_is_discard,
        const CardC* draw_pile,
        int n_pile,
        int draw_idx,
        CardC* cur_hand,
        bint* cur_hid,
        int n_hand,
        StateC* sim_st,
        JokerC* sim_jokers,
        double cur_chips,
        int hl,
        int dl,
        int disc_used,
        double side_val,
        double win_only_dol_val,
        double trash_hand_pen,
        double cont_mult,
        int last_hand_id,
        double* added_out,
        double* clear_out,
        double* util_out,
        double* first_hit_out,
    ) noexcept nogil:
        cdef int n_j = self.n_jokers
        cdef unsigned long long roll_rng = 800009ULL + <unsigned long long>sample_idx * 1000003ULL
        cdef unsigned long long wheel_rng = 700003ULL + <unsigned long long>sample_idx * 1000003ULL
        cdef unsigned long long hook_rng = 500009ULL + <unsigned long long>sample_idx * 1000003ULL
        cdef bint first_followup = 1
        cdef double first_hit = 0.0

        cdef CardC masked_hand[MAX_ROLL_CARDS]
        cdef CardC p_cards[5]
        cdef CardC h_cards[MAX_ROLL_CARDS]
        cdef CardC hk_disc[2]
        cdef CardC dna_card
        cdef bint h_hid[MAX_ROLL_CARDS]
        cdef bint hk_disc_hid[2]
        cdef CardC sorted_m[MAX_ROLL_CARDS]
        cdef JokerC active_jokers[MAX_STACK_JOKERS]
        cdef JokerC term_jokers[MAX_STACK_JOKERS]
        cdef EvalOutC bu_ev_c, ev_eye
        cdef CardC dump_c[5]
        cdef int orig_p_idxs[5]
        cdef int orig_p_n, dump_n, dump_p, dump_r, dump_a, dump_b, dump_k
        cdef bint dump_ok
        cdef int arm_t_r, arm_st_r
        cdef double arm_c0_r, arm_m0_r, arm_den_r, arm_sum_r, arm_ct_r, arm_mt_r, arm_eff_r
        cdef bint dl_plenty, any_hid_bu, has_live_rtb2
        cdef int arm_lv_c
        cdef int p_idxs[5]
        cdef int drop_idxs[5]
        cdef int p_n, h_n, i, j, k, forced_idx, n_drop, dn, hk_n, hk_pick, ref_n
        cdef int k_q, k_k, k_cnt, c_slots_fd, mail_copies_fd, c_slots_hk, mail_copies_hk, mime_reps_end
        cdef int eye_keys[MAX_ROLL_CARDS]
        cdef int eye_rc[15]
        cdef int eye_suit_list[4]
        cdef int eye_best_s, eye_best_s_cnt, eye_s_i, eye_s_cnt, eye_prot, eye_out, eye_cur_k
        cdef bint want_p_ec, want_f_ec
        cdef ScoreOutC m_p_res, p_res
        cdef double need_now, p_sc, obs_p_sc, final_x_r, eff_hl_pace, pace_now, banner_disc_thr, non_banner_disc_thr, p_brk_f, ox_pen_cap2
        cdef double rtb_cur2, ob_prod, d_tmp, d_thr_min
        cdef int acr_cnt_r, prev_dis, prev_eff, obs_p_hid
        cdef bint has_dsk_r, any_hid_now, has_photo_r, banner_pair_ready, save_disc_for_final_x, obs_p_deb
        cdef bint eye_amp_r, eye_playing_filler_r, eye_forced_primary_r
        cdef bint live_trib_r, live_photo_r, has_vis_face_r, has_trib_photo_deb_r
        cdef bint crimson_unready_r, crimson_carry_deb_r, sharp_flush_primed_r, rem_has_mult_out_r, want_disc
        cdef bint hook_pre_applied_f, has_live_ob
        cdef bint d_mask[MAX_ROLL_CARDS]
        cdef bint p_mask[MAX_ROLL_CARDS]
        cdef bint any_j_hid, has_hl_r
        cdef int max_p_ob, sec_p_ob
        cdef double ox_tmp, pn_lc, p_m_lc, p_d_lc, p_any_lc, lc_step
        cdef double ox_loss_f, tooth_loss_f, pos_dol_f, lc_extra_sum_fu, tel_pen_f
        cdef int prim_pf, oth_pf, tel_gap_f
        cdef bint has_vamp_fu
        cdef int jk_r, dna_copies, vamp_cnt, wee_trigs, lucky_trigs, w_chad, w_sock, w_hack, w_dusk, w_selz, sc_pos, w_reps, w_eff_i
        cdef bint vamp_done, midas_before_vamp

        eye_suit_list[0] = SUIT_SPADES; eye_suit_list[1] = SUIT_HEARTS; eye_suit_list[2] = SUIT_CLUBS; eye_suit_list[3] = SUIT_DIAMONDS
        for i in range(n_j):
            term_jokers[i] = sim_jokers[i]

        while cur_chips < self.target_chips and hl > 0 and n_hand > 0:
            sim_st.hands_left = hl
            sim_st.discards_left = dl
            sim_st.remaining_deck_count = n_pile - draw_idx
            need_now = self.target_chips - cur_chips
            forced_idx = (sample_idx + hl * 7 + dl * 3) % n_hand if self.is_bell else -1

            any_hid_now = 0
            for i in range(n_hand):
                masked_hand[i] = cur_hand[i]
                if cur_hid[i] or cur_hand[i].hidden:
                    any_hid_now = 1
                    masked_hand[i].hidden = 1
                    masked_hand[i].rank_id = 0
                    masked_hand[i].suit_id = SUIT_NONE
                    masked_hand[i].base_chips = 0
                    masked_hand[i].bonus_chips = 0
                    masked_hand[i].enh = ENH_NONE
                    masked_hand[i].edition = ED_NONE
                    masked_hand[i].seal = SEAL_NONE

            any_j_hid = 0
            for i in range(n_j):
                active_jokers[i] = sim_jokers[i]
                active_jokers[i].obj_idx = i
                if sim_jokers[i].hidden: any_j_hid = 1
            if self.has_dyn_copier_tgt and (not any_j_hid):
                _fast_scoring_joker_order_c(sim_st, masked_hand, n_hand, self.base_deck, self.base_deck_len, self.h_size, active_jokers, n_j)

            _eval_rollout_best_play_c(
                sim_st, masked_hand, n_hand, active_jokers, n_j,
                need_now, self.primary_hand_id, forced_idx,
                &draw_pile[draw_idx], n_pile - draw_idx,
                p_idxs, &p_n, &m_p_res,
            )
            if m_p_res.debuffed_hand and self.is_eye and n_hand >= 3:
                orig_p_n = p_n
                for i in range(orig_p_n): orig_p_idxs[i] = p_idxs[i]
                want_p_ec = (
                    (sim_st.hand_present[HAND_PAIR] and sim_st.hand_played_this_round[HAND_PAIR] == 0)
                    or (sim_st.hand_present[HAND_TWO_PAIR] and sim_st.hand_played_this_round[HAND_TWO_PAIR] == 0)
                    or (sim_st.hand_present[HAND_THREE_KIND] and sim_st.hand_played_this_round[HAND_THREE_KIND] == 0)
                    or (sim_st.hand_present[HAND_FULL_HOUSE] and sim_st.hand_played_this_round[HAND_FULL_HOUSE] == 0)
                    or (sim_st.hand_present[HAND_FOUR_KIND] and sim_st.hand_played_this_round[HAND_FOUR_KIND] == 0)
                )
                want_f_ec = sim_st.hand_present[HAND_FLUSH] and sim_st.hand_played_this_round[HAND_FLUSH] == 0
                for i in range(15): eye_rc[i] = 0
                for i in range(n_hand):
                    if (not masked_hand[i].hidden) and (not masked_hand[i].debuff) and masked_hand[i].enh != ENH_STONE and (2 <= masked_hand[i].rank_id <= 14):
                        eye_rc[masked_hand[i].rank_id] += 1
                eye_best_s = SUIT_NONE; eye_best_s_cnt = 0
                if want_f_ec:
                    for eye_s_i in range(4):
                        eye_s_cnt = 0
                        for i in range(n_hand):
                            if (not masked_hand[i].hidden) and (not masked_hand[i].debuff) and _card_is_suit(&masked_hand[i], eye_suit_list[eye_s_i], self.has_sm, 1):
                                eye_s_cnt += 1
                        if eye_s_cnt > eye_best_s_cnt:
                            eye_best_s_cnt = eye_s_cnt; eye_best_s = eye_suit_list[eye_s_i]
                for i in range(n_hand):
                    sorted_m[i] = masked_hand[i]; sorted_m[i].orig_idx = i
                    if masked_hand[i].hidden:
                        eye_keys[i] = (0 if masked_hand[i].debuff else 1) << 13
                    else:
                        eye_prot = 1 if ((not masked_hand[i].debuff) and (masked_hand[i].seal == SEAL_BLUE or masked_hand[i].enh == ENH_STEEL or masked_hand[i].enh == ENH_GOLD)) else 0
                        eye_out = 0
                        if not masked_hand[i].debuff:
                            if want_f_ec and eye_best_s_cnt >= (3 if self.has_ff else 4) and _card_is_suit(&masked_hand[i], eye_best_s, self.has_sm, 1):
                                eye_out = 2
                            elif (want_p_ec and masked_hand[i].enh != ENH_STONE and (2 <= masked_hand[i].rank_id <= 14) and eye_rc[masked_hand[i].rank_id] >= 2) or (want_f_ec and eye_best_s_cnt >= 3 and _card_is_suit(&masked_hand[i], eye_best_s, self.has_sm, 1)):
                                eye_out = 1
                        eye_keys[i] = (eye_prot << 17) | (eye_out << 15) | (1 << 14) | ((0 if masked_hand[i].debuff else 1) << 13) | (masked_hand[i].base_chips & 8191)
                for i in range(1, n_hand):
                    p_cards[0] = sorted_m[i]; eye_cur_k = eye_keys[i]; j = i - 1
                    while j >= 0 and eye_keys[j] > eye_cur_k:
                        sorted_m[j + 1] = sorted_m[j]; eye_keys[j + 1] = eye_keys[j]; j -= 1
                    sorted_m[j + 1] = p_cards[0]; eye_keys[j + 1] = eye_cur_k
                dump_n = 5 if n_hand >= 5 else n_hand
                if want_f_ec and eye_best_s_cnt >= (3 if self.has_ff else 4) and (n_hand - eye_best_s_cnt) >= 2 and (n_hand - eye_best_s_cnt) < dump_n:
                    dump_n = n_hand - eye_best_s_cnt
                for i in range(dump_n): dump_c[i] = sorted_m[i]
                _evaluate_hand_c(dump_c, dump_n, self.has_ff, self.has_sc, self.has_sm, self.has_sp, 0, &ev_eye)
                dump_ok = (0 <= ev_eye.top_id < 12 and sim_st.hand_present[ev_eye.top_id] and sim_st.hand_played_this_round[ev_eye.top_id] > 0)
                if dump_ok:
                    p_n = dump_n
                    for i in range(p_n): p_idxs[i] = sorted_m[i].orig_idx
                else:
                    # Guard: never let a debuffed 5-card cycle dump accidentally form & lock an unplayed hand type
                    for dump_p in range(dump_n - 1, -1, -1):
                        if dump_ok: break
                        for dump_r in range(dump_n, n_hand):
                            if (eye_keys[dump_r] >> 17) != 0:
                                continue
                            for i in range(dump_n):
                                dump_c[i] = sorted_m[dump_r] if i == dump_p else sorted_m[i]
                            _evaluate_hand_c(dump_c, dump_n, self.has_ff, self.has_sc, self.has_sm, self.has_sp, 0, &ev_eye)
                            if 0 <= ev_eye.top_id < 12 and sim_st.hand_present[ev_eye.top_id] and sim_st.hand_played_this_round[ev_eye.top_id] > 0:
                                p_n = dump_n
                                for i in range(p_n):
                                    p_idxs[i] = sorted_m[dump_r].orig_idx if i == dump_p else sorted_m[i].orig_idx
                                dump_ok = 1
                                break
                    if (not dump_ok) and dump_n >= 2:
                        for dump_p in range(dump_n - 1, -1, -1):
                            dump_k = 0
                            for i in range(dump_n):
                                if i != dump_p:
                                    dump_c[dump_k] = sorted_m[i]; dump_k += 1
                            _evaluate_hand_c(dump_c, dump_k, self.has_ff, self.has_sc, self.has_sm, self.has_sp, 0, &ev_eye)
                            if 0 <= ev_eye.top_id < 12 and sim_st.hand_present[ev_eye.top_id] and sim_st.hand_played_this_round[ev_eye.top_id] > 0:
                                p_n = dump_k
                                dump_k = 0
                                for i in range(dump_n):
                                    if i != dump_p:
                                        p_idxs[dump_k] = sorted_m[i].orig_idx; dump_k += 1
                                dump_ok = 1
                                break
                    if (not dump_ok) and dump_n >= 4:
                        for dump_a in range(dump_n - 1, 0, -1):
                            if dump_ok: break
                            for dump_b in range(dump_a - 1, -1, -1):
                                dump_k = 0
                                for i in range(dump_n):
                                    if i != dump_a and i != dump_b:
                                        dump_c[dump_k] = sorted_m[i]; dump_k += 1
                                _evaluate_hand_c(dump_c, dump_k, self.has_ff, self.has_sc, self.has_sm, self.has_sp, 0, &ev_eye)
                                if 0 <= ev_eye.top_id < 12 and sim_st.hand_present[ev_eye.top_id] and sim_st.hand_played_this_round[ev_eye.top_id] > 0:
                                    p_n = dump_k
                                    dump_k = 0
                                    for i in range(dump_n):
                                        if i != dump_a and i != dump_b:
                                            p_idxs[dump_k] = sorted_m[i].orig_idx; dump_k += 1
                                    dump_ok = 1
                                    break
                    if not dump_ok:
                        p_n = orig_p_n
                        for i in range(p_n): p_idxs[i] = orig_p_idxs[i]

            for i in range(n_hand): p_mask[i] = 0
            for i in range(p_n):
                k = p_idxs[i]
                p_mask[k] = 1
                p_cards[i] = cur_hand[k]
            h_n = 0
            for i in range(n_hand):
                if not p_mask[i]:
                    h_cards[h_n] = cur_hand[i]
                    h_hid[h_n] = cur_hid[i]
                    h_n += 1

            _score_hand_c(sim_st, p_cards, p_n, h_cards, h_n, active_jokers, n_j, NULL, &p_res)
            p_sc = _sample_rollout_score_c(sim_st, active_jokers, n_j, p_cards, p_n, &p_res, &roll_rng, self.has_sm)
            if first_followup and action_is_discard:
                first_hit = p_sc
            first_followup = 0

            obs_p_sc = (0.0 if m_p_res.debuffed_hand else m_p_res.expected_score) if any_hid_now else p_sc
            obs_p_deb = m_p_res.debuffed_hand if any_hid_now else p_res.debuffed_hand
            obs_p_hid = m_p_res.hand_id if any_hid_now else p_res.hand_id

            # Compute want_disc
            acr_cnt_r = 0; has_dsk_r = 0; has_photo_r = 0; live_trib_r = 0; live_photo_r = 0
            has_trib_photo_deb_r = 0; crimson_carry_deb_r = 0; sharp_flush_primed_r = 0
            for i in range(n_j):
                if sim_jokers[i].debuff or sim_jokers[i].hidden:
                    if sim_jokers[i].debuff and (not self.perm_debuff[i]):
                        jk_r = sim_jokers[i].key_id
                        if jk_r == JK_TRIBOULET or jk_r == JK_PHOTOGRAPH:
                            has_trib_photo_deb_r = 1
                        if sim_jokers[i].edition == ED_POLY or jk_r in (
                            JK_BLUEPRINT, JK_BRAINSTORM, JK_PHOTOGRAPH, JK_TRIBOULET,
                            JK_HANGING_CHAD, JK_SOCK_AND_BUSKIN, JK_BARON, JK_BLOODSTONE, JK_ANCIENT,
                            JK_CAVENDISH, JK_CARD_SHARP, JK_DUO, JK_TRIO, JK_FAMILY,
                            JK_ORDER, JK_TRIBE, JK_BLACKBOARD, JK_HOLOGRAM, JK_CONSTELLATION,
                            JK_VAMPIRE, JK_CAMPFIRE, JK_OBELISK, JK_DRIVERS_LICENSE,
                        ):
                            crimson_carry_deb_r = 1
                    continue
                jk_r = sim_jokers[i].key_id
                if jk_r == JK_ACROBAT: acr_cnt_r += 1
                elif jk_r == JK_DUSK: has_dsk_r = 1
                elif jk_r == JK_BLUEPRINT and i + 1 < n_j and sim_jokers[i + 1].key_id == JK_ACROBAT and (not sim_jokers[i + 1].debuff):
                    acr_cnt_r += 1
                elif jk_r == JK_BRAINSTORM and i > 0 and sim_jokers[0].key_id == JK_ACROBAT and (not sim_jokers[0].debuff):
                    acr_cnt_r += 1
                if jk_r == JK_PHOTOGRAPH or jk_r == JK_TRIBOULET:
                    has_photo_r = 1
                if jk_r == JK_TRIBOULET: live_trib_r = 1
                if jk_r == JK_PHOTOGRAPH: live_photo_r = 1
                if jk_r == JK_CARD_SHARP and self.flush_arch and obs_p_hid != HAND_FLUSH and sim_st.hand_present[HAND_FLUSH] and sim_st.hand_played_this_round[HAND_FLUSH] >= 1:
                    sharp_flush_primed_r = 1

            final_x_r = pow(3.0, <double>(2 if acr_cnt_r >= 2 else acr_cnt_r)) * (1.8 if has_dsk_r else 1.0)
            eff_hl_pace = (<double>(hl - 1 if hl >= 2 else 1) + final_x_r) if (hl >= 2 and final_x_r > 1.01) else <double>(hl if hl >= 1 else 1)
            if (
                self.is_arm
                and hl >= 2
                and (not obs_p_deb)
                and 0 <= obs_p_hid < 12
                and sim_st.hand_present[obs_p_hid]
                and sim_st.hand_level[obs_p_hid] > 1
            ):
                arm_lv_c = sim_st.hand_level[obs_p_hid]
                arm_c0_r = sim_st.hand_chips[obs_p_hid] - sim_st.hand_l_chips[obs_p_hid]
                if arm_c0_r < 0.0: arm_c0_r = 0.0
                arm_m0_r = sim_st.hand_mult[obs_p_hid] - sim_st.hand_l_mult[obs_p_hid]
                if arm_m0_r < 1.0: arm_m0_r = 1.0
                arm_den_r = arm_c0_r * arm_m0_r
                if arm_den_r < 1.0: arm_den_r = 1.0
                arm_sum_r = 0.0
                for arm_t_r in range(hl):
                    arm_st_r = (arm_t_r + 1) if (arm_t_r + 1) < (arm_lv_c - 1) else (arm_lv_c - 1)
                    arm_ct_r = sim_st.hand_chips[obs_p_hid] - <double>arm_st_r * sim_st.hand_l_chips[obs_p_hid]
                    if arm_ct_r < 0.0: arm_ct_r = 0.0
                    arm_mt_r = sim_st.hand_mult[obs_p_hid] - <double>arm_st_r * sim_st.hand_l_mult[obs_p_hid]
                    if arm_mt_r < 1.0: arm_mt_r = 1.0
                    arm_sum_r += arm_ct_r * arm_mt_r
                arm_eff_r = 0.35 * <double>hl + 0.65 * (arm_sum_r / arm_den_r)
                if arm_eff_r < 1.0: arm_eff_r = 1.0
                if arm_eff_r < eff_hl_pace:
                    eff_hl_pace = arm_eff_r
            pace_now = need_now / eff_hl_pace

            banner_pair_ready = (
                self.has_banner and (not any_hid_now)
                and (self.primary_hand_id == HAND_HIGH_CARD or self.primary_hand_id == HAND_PAIR)
                and (not obs_p_deb)
                and (self.primary_hand_id == HAND_HIGH_CARD or obs_p_hid in (HAND_PAIR, HAND_TWO_PAIR, HAND_THREE_KIND))
                and obs_p_sc >= (12000.0 if 12000.0 > pace_now * (0.95 if has_photo_r else 0.90) else pace_now * (0.95 if has_photo_r else 0.90))
            )
            eye_amp_r = self.is_eye and hl >= 2 and final_x_r >= 1.75
            eye_playing_filler_r = eye_amp_r and (not obs_p_deb) and obs_p_hid != self.primary_hand_id
            eye_forced_primary_r = eye_amp_r and (not obs_p_deb) and obs_p_hid == self.primary_hand_id
            save_disc_for_final_x = (
                (eye_playing_filler_r and dl <= (hl - 1 if hl - 1 >= 1 else 1))
                or (
                    final_x_r >= 2.5 and hl >= 2 and dl <= 1
                    and (
                        (self.is_mouth and sim_st.blind_only_hand_id in (HAND_TWO_PAIR, HAND_FLUSH, HAND_FULL_HOUSE, HAND_STRAIGHT, HAND_THREE_KIND))
                        or (self.primary_hand_id in (HAND_FLUSH, HAND_STRAIGHT, HAND_TWO_PAIR, HAND_FULL_HOUSE) and (not obs_p_deb))
                    )
                )
            )
            crimson_unready_r = 0
            if self.is_crimson:
                if live_trib_r:
                    k_q = 0; k_k = 0
                    for i in range(n_hand):
                        if (not cur_hid[i]) and (not cur_hand[i].hidden) and (not cur_hand[i].debuff) and cur_hand[i].enh != ENH_STONE:
                            if cur_hand[i].rank_id == 12: k_q += 1
                            elif cur_hand[i].rank_id == 13: k_k += 1
                    if k_q < 2 and k_k < 2: crimson_unready_r = 1
                if (not crimson_unready_r) and live_photo_r:
                    has_vis_face_r = 0
                    for i in range(n_hand):
                        if (not cur_hid[i]) and (not cur_hand[i].hidden) and (not cur_hand[i].debuff) and cur_hand[i].enh != ENH_STONE and _card_is_face(&cur_hand[i], self.pareidolia, 0):
                            has_vis_face_r = 1; break
                    if not has_vis_face_r: crimson_unready_r = 1
                if (not crimson_unready_r) and (not (self.has_ramen or self.has_green or self.has_banner)) and self.primary_hand_id != HAND_HIGH_CARD and obs_p_hid == HAND_HIGH_CARD and (not has_trib_photo_deb_r):
                    crimson_unready_r = 1

            if crimson_unready_r or hl < 2 or dl > (hl - 1 if hl - 1 >= 1 else 1) or (not self.is_crimson):
                crimson_carry_deb_r = 0

            banner_disc_thr = 0.78 if (has_photo_r or (self.primary_hand_id == HAND_PAIR and obs_p_hid == HAND_HIGH_CARD)) else 0.55
            rem_has_mult_out_r = 0
            if self.base_ante == 8 and self.boss_active and self.raw_blind_boss and obs_p_sc * <double>hl < need_now * 0.82:
                k_cnt = 0
                for i in range(draw_idx, n_pile):
                    if (not draw_pile[i].hidden) and (not draw_pile[i].debuff) and (draw_pile[i].enh == ENH_STEEL or draw_pile[i].enh == ENH_GLASS):
                        k_cnt += 1
                        if k_cnt >= 2: rem_has_mult_out_r = 1; break

            non_banner_disc_thr = 0.92 if (sharp_flush_primed_r or (not (self.has_green or self.has_ramen))) else (0.88 if rem_has_mult_out_r else 0.75)
            dl_plenty = (dl >= hl) or (self.eff_base_disc <= 2 and dl >= (hl - 1 if hl - 1 >= 1 else 1))
            if (not self.has_banner) and (not any_hid_now):
                if (not self.has_green) and (not self.has_ramen) and (obs_p_sc * eff_hl_pace < need_now * 0.98):
                    if non_banner_disc_thr < 0.99:
                        non_banner_disc_thr = 0.99
                elif obs_p_sc * eff_hl_pace < need_now * (0.95 if dl_plenty else 0.90):
                    d_thr_min = 0.94 if dl_plenty else 0.92
                    if non_banner_disc_thr < d_thr_min:
                        non_banner_disc_thr = d_thr_min
            elif (not self.has_banner) and (obs_p_sc * eff_hl_pace < need_now * 0.90) and non_banner_disc_thr < 0.92:
                non_banner_disc_thr = 0.92

            want_disc = (
                dl > 0 and draw_idx < n_pile and obs_p_sc < need_now
                and (not banner_pair_ready) and (not save_disc_for_final_x) and (not crimson_carry_deb_r)
                and (
                    (hl == 1 and obs_p_sc < need_now)
                    or eye_forced_primary_r
                    or (self.is_eye and (not obs_p_deb) and obs_p_hid == HAND_HIGH_CARD and sim_st.hand_present[HAND_PAIR] and sim_st.hand_played_this_round[HAND_PAIR] > 0)
                    or (obs_p_sc < pace_now * (banner_disc_thr if self.has_banner else non_banner_disc_thr))
                    or ((self.is_fish or self.is_house or self.is_mark or self.is_wheel) and any_hid_now and obs_p_sc < pace_now * 1.15)
                )
            )
            if want_disc:
                n_drop = _choose_followup_discard_c(
                    cur_hand, cur_hid, n_hand, sim_jokers, n_j, sim_st, hl, obs_p_sc, need_now,
                    self.flush_arch, self.has_bb, self.has_sm, self.pareidolia,
                    self.anc_suit_id, self.debuff_suit_id,
                    self.is_fish, self.is_house, self.is_wheel, self.is_serpent, self.is_mark,
                    forced_idx, self.primary_hand_id, self.mail_rank_id, self.castle_suit_id, disc_used,
                    self.base_c_slots_rem > 0,
                    drop_idxs,
                )
                if n_drop > 0:
                    if self.has_burnt and disc_used == 0:
                        any_hid_bu = 0
                        for i in range(n_drop):
                            k = drop_idxs[i]
                            if cur_hid[k] or cur_hand[k].hidden:
                                any_hid_bu = 1
                                break
                        if not any_hid_bu:
                            for i in range(n_drop):
                                p_cards[i] = cur_hand[drop_idxs[i]]
                            _evaluate_hand_c(p_cards, n_drop, self.has_ff, self.has_sc, self.has_sm, self.has_sp, 0, &bu_ev_c)
                            if 0 <= bu_ev_c.top_id < 12 and sim_st.hand_present[bu_ev_c.top_id]:
                                sim_st.hand_level[bu_ev_c.top_id] += 1
                                sim_st.hand_chips[bu_ev_c.top_id] += sim_st.hand_l_chips[bu_ev_c.top_id]
                                sim_st.hand_mult[bu_ev_c.top_id] += sim_st.hand_l_mult[bu_ev_c.top_id]
                    c_slots_fd = self.base_c_slots_rem
                    mail_copies_fd = _count_live_joker_copies_c(sim_jokers, n_j, JK_MAIL) if self.mail_rank_id > 0 else 0
                    for j in range(n_drop):
                        k = drop_idxs[j]
                        if cur_hid[k] or cur_hand[k].hidden or cur_hand[k].debuff:
                            continue
                        if cur_hand[k].seal == SEAL_PURPLE and c_slots_fd > 0:
                            if not self.is_ante8_boss:
                                side_val += (self.sw_purp if self.use_sw else 3.5)
                            c_slots_fd -= 1
                        if mail_copies_fd > 0 and cur_hand[k].enh != ENH_STONE and cur_hand[k].rank_id == self.mail_rank_id:
                            sim_st.money += 5 * mail_copies_fd
                            if not self.is_ante8_boss:
                                side_val += 5.0 * <double>mail_copies_fd
                    for i in range(n_hand): d_mask[i] = 0
                    for i in range(n_drop): d_mask[drop_idxs[i]] = 1
                    for i in range(n_j):
                        if sim_jokers[i].debuff or sim_jokers[i].hidden: continue
                        jk_r = sim_jokers[i].key_id
                        if jk_r == JK_GREEN_JOKER:
                            sim_jokers[i].mult = sim_jokers[i].mult - 1.0 if sim_jokers[i].mult >= 1.0 else 0.0
                        elif jk_r == JK_RAMEN:
                            d_tmp = sim_jokers[i].Xmult_cap - 0.01 * <double>n_drop
                            sim_jokers[i].Xmult_cap = d_tmp if d_tmp >= 1.0 else 1.0
                        elif jk_r == JK_HIT_THE_ROAD:
                            for j in range(n_drop):
                                k = drop_idxs[j]
                                if (not cur_hid[k]) and (not cur_hand[k].hidden) and (not cur_hand[k].debuff) and cur_hand[k].enh != ENH_STONE and cur_hand[k].rank_id == 11:
                                    sim_jokers[i].x_mult += (sim_jokers[i].extra_num if (not sim_jokers[i].extra_is_dict and sim_jokers[i].has_extra_num) else 0.5)
                        elif jk_r == JK_CASTLE and self.castle_suit_id != SUIT_NONE:
                            for j in range(n_drop):
                                k = drop_idxs[j]
                                if (not cur_hid[k]) and (not cur_hand[k].hidden) and (not cur_hand[k].debuff) and _card_is_suit(&cur_hand[k], self.castle_suit_id, self.has_sm, 0):
                                    sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                        elif jk_r == JK_YORICK:
                            sim_jokers[i].yorick_discards -= n_drop
                            while sim_jokers[i].yorick_discards <= 0:
                                sim_jokers[i].x_mult += (sim_jokers[i].ex_xmult if sim_jokers[i].ex_xmult > 0.0 else 1.0)
                                sim_jokers[i].yorick_discards += 23

                    j = 0
                    for i in range(n_hand):
                        if not d_mask[i]:
                            cur_hand[j] = cur_hand[i]; cur_hid[j] = cur_hid[i]; j += 1
                    n_hand = j
                    dn = 3 if self.is_serpent else n_drop
                    if dn > n_pile - draw_idx: dn = n_pile - draw_idx
                    for i in range(dn):
                        if n_hand < MAX_ROLL_CARDS:
                            cur_hand[n_hand] = draw_pile[draw_idx]
                            cur_hand[n_hand].hidden = 0
                            cur_hid[n_hand] = 0
                            if self.is_mark and _card_is_face(&cur_hand[n_hand], self.pareidolia, 1):
                                cur_hid[n_hand] = 1
                            elif self.is_wheel and _rng_double(&wheel_rng) < self.wheel_prob:
                                cur_hid[n_hand] = 1
                            n_hand += 1
                            draw_idx += 1
                    if self.has_delayed and disc_used == 0 and (not self.is_ante8_boss):
                        side_val -= 2.0 * <double>dl
                    dl -= 1
                    disc_used += 1
                    continue

            # Play chosen hand
            hook_pre_applied_f = 0
            if self.is_hook and h_n > 0:
                hk_n = 2 if h_n >= 2 else h_n
                c_slots_hk = self.base_c_slots_rem
                mail_copies_hk = _count_live_joker_copies_c(sim_jokers, n_j, JK_MAIL) if self.mail_rank_id > 0 else 0
                for j in range(hk_n):
                    hk_pick = _rng_randrange(&hook_rng, h_n)
                    hk_disc[j] = h_cards[hk_pick]
                    hk_disc_hid[j] = h_hid[hk_pick]
                    if (not h_hid[hk_pick]) and (not h_cards[hk_pick].hidden) and (not h_cards[hk_pick].debuff):
                        if h_cards[hk_pick].seal == SEAL_PURPLE and c_slots_hk > 0:
                            if not self.is_ante8_boss:
                                side_val += (self.sw_purp if self.use_sw else 3.5)
                            c_slots_hk -= 1
                        if mail_copies_hk > 0 and h_cards[hk_pick].enh != ENH_STONE and h_cards[hk_pick].rank_id == self.mail_rank_id:
                            sim_st.money += 5 * mail_copies_hk
                            if not self.is_ante8_boss:
                                side_val += 5.0 * <double>mail_copies_hk
                    for i in range(hk_pick, h_n - 1):
                        h_cards[i] = h_cards[i + 1]
                        h_hid[i] = h_hid[i + 1]
                    h_n -= 1
                for i in range(n_j):
                    if not sim_jokers[i].debuff and not sim_jokers[i].hidden:
                        jk_r = sim_jokers[i].key_id
                        if jk_r == JK_GREEN_JOKER:
                            sim_jokers[i].mult = sim_jokers[i].mult - 1.0 if sim_jokers[i].mult >= 1.0 else 0.0
                        elif jk_r == JK_RAMEN:
                            d_tmp = sim_jokers[i].Xmult_cap - 0.01 * <double>hk_n
                            sim_jokers[i].Xmult_cap = d_tmp if d_tmp >= 1.0 else 1.0
                        elif jk_r == JK_HIT_THE_ROAD:
                            for j in range(hk_n):
                                if (not hk_disc_hid[j]) and (not hk_disc[j].hidden) and (not hk_disc[j].debuff) and hk_disc[j].enh != ENH_STONE and hk_disc[j].rank_id == 11:
                                    sim_jokers[i].x_mult += (sim_jokers[i].extra_num if (not sim_jokers[i].extra_is_dict and sim_jokers[i].has_extra_num) else 0.5)
                        elif jk_r == JK_CASTLE and self.castle_suit_id != SUIT_NONE:
                            for j in range(hk_n):
                                if (not hk_disc_hid[j]) and (not hk_disc[j].hidden) and (not hk_disc[j].debuff) and _card_is_suit(&hk_disc[j], self.castle_suit_id, self.has_sm, 0):
                                    sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                        elif jk_r == JK_YORICK:
                            sim_jokers[i].yorick_discards -= hk_n
                            while sim_jokers[i].yorick_discards <= 0:
                                sim_jokers[i].x_mult += (sim_jokers[i].ex_xmult if sim_jokers[i].ex_xmult > 0.0 else 1.0)
                                sim_jokers[i].yorick_discards += 23
                    if not active_jokers[i].debuff and not active_jokers[i].hidden:
                        jk_r = active_jokers[i].key_id
                        if jk_r == JK_GREEN_JOKER:
                            active_jokers[i].mult = active_jokers[i].mult - 1.0 if active_jokers[i].mult >= 1.0 else 0.0
                        elif jk_r == JK_RAMEN:
                            d_tmp = active_jokers[i].Xmult_cap - 0.01 * <double>hk_n
                            active_jokers[i].Xmult_cap = d_tmp if d_tmp >= 1.0 else 1.0
                        elif jk_r == JK_HIT_THE_ROAD:
                            for j in range(hk_n):
                                if (not hk_disc_hid[j]) and (not hk_disc[j].hidden) and (not hk_disc[j].debuff) and hk_disc[j].enh != ENH_STONE and hk_disc[j].rank_id == 11:
                                    active_jokers[i].x_mult += (active_jokers[i].extra_num if (not active_jokers[i].extra_is_dict and active_jokers[i].has_extra_num) else 0.5)
                        elif jk_r == JK_CASTLE and self.castle_suit_id != SUIT_NONE:
                            for j in range(hk_n):
                                if (not hk_disc_hid[j]) and (not hk_disc[j].hidden) and (not hk_disc[j].debuff) and _card_is_suit(&hk_disc[j], self.castle_suit_id, self.has_sm, 0):
                                    active_jokers[i].ex_chips += active_jokers[i].ex_chip_mod
                        elif jk_r == JK_YORICK:
                            active_jokers[i].yorick_discards -= hk_n
                            while active_jokers[i].yorick_discards <= 0:
                                active_jokers[i].x_mult += (active_jokers[i].ex_xmult if active_jokers[i].ex_xmult > 0.0 else 1.0)
                                active_jokers[i].yorick_discards += 23
                hook_pre_applied_f = 1
                if self.has_matador:
                    d_tmp = 0.0
                    for i in range(n_j):
                        if active_jokers[i].debuff or active_jokers[i].hidden:
                            continue
                        k = active_jokers[i].key_id
                        if k == JK_BLUEPRINT or k == JK_BRAINSTORM:
                            k = _resolve_bp_c(active_jokers, n_j, i)
                            if k >= 0 and active_jokers[k].key_id == JK_MATADOR:
                                d_tmp += active_jokers[k].extra_num if active_jokers[k].has_extra_num else 8.0
                        elif k == JK_MATADOR:
                            d_tmp += active_jokers[i].extra_num if active_jokers[i].has_extra_num else 8.0
                    if d_tmp != 0.0:
                        sim_st.money += <int>floor(d_tmp + 0.5) if d_tmp >= 0 else -<int>floor(-d_tmp + 0.5)
                        if not self.is_ante8_boss:
                            side_val += d_tmp
                prev_dis = sim_st.blind_disabled; prev_eff = sim_st.effective_blind_active
                sim_st.blind_disabled = 1; sim_st.effective_blind_active = 0
                _score_hand_c(sim_st, p_cards, p_n, h_cards, h_n, active_jokers, n_j, NULL, &p_res)
                sim_st.blind_disabled = prev_dis; sim_st.effective_blind_active = prev_eff
                p_sc = _sample_rollout_score_c(sim_st, active_jokers, n_j, p_cards, p_n, &p_res, &roll_rng, self.has_sm)

            last_hand_id = p_res.hand_id
            for i in range(n_j):
                term_jokers[i] = active_jokers[i]
            cur_chips += p_sc
            hl -= 1
            if self.use_sw and (not self.is_ante8_boss):
                ox_loss_f = <double>sim_st.money if (self.ox_hand_id >= 0 and p_res.hand_id == self.ox_hand_id and sim_st.money > 0) else 0.0
                tooth_loss_f = <double>p_n if self.is_tooth else 0.0
                pos_dol_f = p_res.expected_dollars + ox_loss_f + tooth_loss_f
                if pos_dol_f < 0.0: pos_dol_f = 0.0
                side_val += (
                    pos_dol_f
                    + p_res.before_mult_gain * self.sw_mult
                    + p_res.before_chips_gain * self.sw_chips
                    + p_res.before_xmult_gain * self.sw_xmult
                )
                if self.has_telescope_sw and (not p_res.debuffed_hand) and p_res.hand_id != self.primary_hand_id:
                    prim_pf = sim_st.hand_played[self.primary_hand_id] if (0 <= self.primary_hand_id < 12 and sim_st.hand_present[self.primary_hand_id]) else 0
                    oth_pf = sim_st.hand_played[p_res.hand_id] if (0 <= p_res.hand_id < 12 and sim_st.hand_present[p_res.hand_id]) else 0
                    tel_gap_f = prim_pf - (oth_pf + 1)
                    if tel_gap_f <= 0:
                        tel_pen_f = 2.0 * (self.sw_blue if self.sw_blue >= 0.0 else (6.0 * self.sw_hr))
                        if tel_pen_f < 12.0: tel_pen_f = 12.0
                    elif tel_gap_f <= 1:
                        tel_pen_f = 2.5 * self.sw_hr
                    elif tel_gap_f <= 3:
                        tel_pen_f = 1.5 * self.sw_hr
                    else:
                        tel_pen_f = 0.75 * self.sw_hr
                    side_val -= tel_pen_f
            if p_res.glass_count > 0 and (not self.is_ante8_boss):
                p_brk_f = (sim_st.probabilities_normal if sim_st.probabilities_normal != 0.0 else 1.0) / 4.0
                if p_brk_f > 1.0: p_brk_f = 1.0
                if self.use_sw:
                    win_only_dol_val -= self.sw_glass * p_brk_f * <double>p_res.glass_count
                elif not self.has_glass_joker:
                    win_only_dol_val -= 4.0 * p_brk_f * <double>p_res.glass_count
            if self.is_tooth:
                if not self.is_ante8_boss:
                    win_only_dol_val -= <double>p_n
                sim_st.money -= p_n
            if self.ox_hand_id >= 0 and p_res.hand_id == self.ox_hand_id and sim_st.money > 0:
                if not self.is_ante8_boss:
                    ox_pen_cap2 = 8.0 if (self.base_ante >= 5 and (not self.has_bull_or_boot)) else 14.0
                    ox_tmp = <double>sim_st.money if <double>sim_st.money < ox_pen_cap2 else ox_pen_cap2
                    win_only_dol_val -= ox_tmp
                sim_st.money = 0
            if p_res.resets_rtb:
                has_live_rtb2 = 0
                rtb_cur2 = 0.0
                for i in range(n_j):
                    if sim_jokers[i].key_id == JK_RIDE_THE_BUS and (not sim_jokers[i].debuff) and (not sim_jokers[i].hidden):
                        has_live_rtb2 = 1
                        rtb_cur2 += sim_jokers[i].mult
                        sim_jokers[i].mult = 0.0
                if (not self.is_ante8_boss) and has_live_rtb2:
                    if rtb_cur2 >= 18.0 and self.ob_horizon > 0.0:
                        cont_mult *= 1.0 / (1.0 + 0.08 * log1p(rtb_cur2 / 8.0) * self.ob_horizon)
                    else:
                        side_val -= (rtb_cur2 * 1.2 + 3.0)
            if p_res.resets_obelisk:
                has_live_ob = 0
                ob_prod = 1.0
                for i in range(n_j):
                    if sim_jokers[i].key_id == JK_OBELISK:
                        if (not sim_jokers[i].debuff) and (not sim_jokers[i].hidden):
                            has_live_ob = 1
                            if sim_jokers[i].x_mult > 1.0:
                                ob_prod *= sim_jokers[i].x_mult
                        sim_jokers[i].x_mult = 1.0
                if (not self.is_ante8_boss) and has_live_ob:
                    if ob_prod > 1.0 and self.ob_horizon > 0.0:
                        cont_mult *= 1.0 / (1.0 + 0.35 * log(ob_prod) * self.ob_horizon)
                    elif ob_prod <= 1.0:
                        max_p_ob = 0; sec_p_ob = 0
                        for i in range(12):
                            if sim_st.hand_present[i]:
                                k = sim_st.hand_played[i]
                                if k > max_p_ob:
                                    sec_p_ob = max_p_ob; max_p_ob = k
                                elif k > sec_p_ob:
                                    sec_p_ob = k
                        if max_p_ob >= 9 and (max_p_ob - sec_p_ob) >= 3:
                            side_val -= 2.0

            # _apply_play_joker_and_hand_updates_c
            sim_st.hands_played += 1
            sim_st.total_hands_played += 1
            dna_copies = 0
            if not p_res.debuffed_hand:
                k = p_res.hand_id
                if 0 <= k < 12 and sim_st.hand_present[k]:
                    sim_st.hand_played[k] += 1
                    sim_st.hand_played_this_round[k] += 1
                if self.is_mouth and sim_st.blind_only_hand_id < 0:
                    sim_st.blind_only_hand_id = k
                if self.is_arm and 0 <= k < 12 and sim_st.hand_present[k] and sim_st.hand_level[k] > 1:
                    sim_st.hand_level[k] -= 1
                    sim_st.hand_chips[k] -= sim_st.hand_l_chips[k]
                    if sim_st.hand_chips[k] < 0.0: sim_st.hand_chips[k] = 0.0
                    sim_st.hand_mult[k] -= sim_st.hand_l_mult[k]
                    if sim_st.hand_mult[k] < 1.0: sim_st.hand_mult[k] = 1.0
                    if not self.is_ante8_boss:
                        arm_lv_c = 4 if sim_st.hand_level[k] > 4 else sim_st.hand_level[k]
                        side_val -= (3.5 + 0.5 * <double>arm_lv_c) if k == self.primary_hand_id else (1.2 + 0.25 * <double>arm_lv_c)
                if sim_st.hands_played == 1 and p_n == 1:
                    dna_copies = _count_live_joker_copies_c(active_jokers, n_j, JK_DNA)
                midas_before_vamp = 0
                for i in range(n_j):
                    if active_jokers[i].debuff or active_jokers[i].hidden:
                        continue
                    if active_jokers[i].key_id == JK_MIDAS_MASK:
                        midas_before_vamp = 1
                    elif active_jokers[i].key_id == JK_VAMPIRE:
                        break
                vamp_cnt = 0
                for i in range(p_n):
                    if ((p_res.scoring_mask >> i) & 1ULL) and (not p_cards[i].debuff) and (
                        p_cards[i].enh != ENH_NONE
                        or (midas_before_vamp and _card_is_face(&p_cards[i], self.pareidolia, 0))
                    ):
                        vamp_cnt += 1
                wee_trigs = 0; lucky_trigs = 0
                w_chad = 0; w_sock = 0; w_hack = 0; w_dusk = 0; w_selz = 0
                for i in range(n_j):
                    if active_jokers[i].debuff or active_jokers[i].hidden:
                        continue
                    w_eff_i = i
                    jk_r = active_jokers[i].key_id
                    if jk_r == JK_BLUEPRINT or jk_r == JK_BRAINSTORM:
                        w_eff_i = _resolve_bp_c(active_jokers, n_j, i)
                        if w_eff_i < 0:
                            continue
                        jk_r = active_jokers[w_eff_i].key_id
                    if jk_r == JK_HANGING_CHAD:
                        w_chad += <int>active_jokers[w_eff_i].extra_num if (active_jokers[w_eff_i].has_extra_num and active_jokers[w_eff_i].extra_num != 0.0) else 2
                    elif jk_r == JK_SOCK_AND_BUSKIN:
                        w_sock += <int>active_jokers[w_eff_i].extra_num if (active_jokers[w_eff_i].has_extra_num and active_jokers[w_eff_i].extra_num != 0.0) else 1
                    elif jk_r == JK_HACK:
                        w_hack += <int>active_jokers[w_eff_i].extra_num if (active_jokers[w_eff_i].has_extra_num and active_jokers[w_eff_i].extra_num != 0.0) else 1
                    elif jk_r == JK_DUSK and sim_st.hands_left <= 1:
                        w_dusk += <int>active_jokers[w_eff_i].extra_num if (active_jokers[w_eff_i].has_extra_num and active_jokers[w_eff_i].extra_num != 0.0) else 1
                    elif jk_r == JK_SELZER and ((not active_jokers[w_eff_i].has_extra_num) or (<int>active_jokers[w_eff_i].extra_num) > 0):
                        w_selz += 1
                sc_pos = 0
                for i in range(p_n):
                    if (p_res.scoring_mask >> i) & 1ULL:
                        if not p_cards[i].debuff:
                            w_reps = 1 + (1 if p_cards[i].seal == SEAL_RED else 0) + (w_chad if sc_pos == 0 else 0) + w_dusk + w_selz
                            if w_sock > 0 and _card_is_face(&p_cards[i], self.pareidolia, 0):
                                w_reps += w_sock
                            if w_hack > 0 and p_cards[i].enh != ENH_STONE and (not p_cards[i].hidden) and (2 <= p_cards[i].rank_id <= 5):
                                w_reps += w_hack
                            if p_cards[i].enh != ENH_STONE and (not p_cards[i].hidden) and p_cards[i].rank_id == 2:
                                wee_trigs += w_reps
                            if p_cards[i].enh == ENH_LUCKY and (not ((p_res.vampired_mask >> i) & 1ULL)) and (not ((p_res.gold_masked_mask >> i) & 1ULL)):
                                lucky_trigs += w_reps
                        sc_pos += 1
                pn_lc = sim_st.probabilities_normal if sim_st.probabilities_normal > 1.0 else 1.0
                p_m_lc = pn_lc / 5.0
                if p_m_lc > 1.0: p_m_lc = 1.0
                p_d_lc = pn_lc / 15.0
                if p_d_lc > 1.0: p_d_lc = 1.0
                p_any_lc = 1.0 - (1.0 - p_m_lc) * (1.0 - p_d_lc)
                if self.use_sw and (not self.is_ante8_boss) and lucky_trigs > 0:
                    has_vamp_fu = 0
                    lc_extra_sum_fu = 0.0
                    for i in range(n_j):
                        if active_jokers[i].debuff or active_jokers[i].hidden:
                            continue
                        jk_r = active_jokers[i].key_id
                        if jk_r == JK_VAMPIRE:
                            has_vamp_fu = 1
                            break
                        elif jk_r == JK_LUCKY_CAT:
                            lc_extra_sum_fu += active_jokers[i].extra_num if (active_jokers[i].has_extra_num and active_jokers[i].extra_num > 0.0) else 0.25
                    if (not has_vamp_fu) and lc_extra_sum_fu > 0.0:
                        side_val += (lc_extra_sum_fu * p_any_lc * <double>lucky_trigs) * self.sw_xmult
                vamp_done = 0
                for i in range(n_j):
                    if sim_jokers[i].debuff or sim_jokers[i].hidden: continue
                    jk_r = sim_jokers[i].key_id
                    if jk_r == JK_GREEN_JOKER:
                        sim_jokers[i].mult += sim_jokers[i].ex_hand_add
                    elif jk_r == JK_RIDE_THE_BUS and (not p_res.resets_rtb):
                        sim_jokers[i].mult += (sim_jokers[i].extra_num if sim_jokers[i].has_extra_num else 1.0)
                    elif jk_r == JK_OBELISK and (not p_res.resets_obelisk):
                        sim_jokers[i].x_mult += (sim_jokers[i].extra_num if (not sim_jokers[i].extra_is_dict and sim_jokers[i].has_extra_num) else 0.2)
                    elif jk_r == JK_TROUSERS and (k == HAND_TWO_PAIR or k == HAND_FULL_HOUSE):
                        sim_jokers[i].mult += (sim_jokers[i].extra_num if sim_jokers[i].has_extra_num else 2.0)
                    elif jk_r == JK_SQUARE and p_n == 4:
                        sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                        has_hl_r = 0
                        for j in range(n_j):
                            if (not sim_jokers[j].debuff) and (not sim_jokers[j].hidden) and sim_jokers[j].key_id == JK_HALF:
                                has_hl_r = 1; break
                        if ((not has_hl_r) or p_sc >= self.remaining_total * 0.65) and (not self.is_ante8_boss):
                            side_val += 0.65
                    elif jk_r == JK_RUNNER and (k == HAND_STRAIGHT or k == HAND_STRAIGHT_FLUSH):
                        sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                    elif jk_r == JK_WEE and wee_trigs > 0:
                        sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod * <double>wee_trigs
                    elif jk_r == JK_VAMPIRE:
                        if (not vamp_done) and vamp_cnt > 0:
                            sim_jokers[i].x_mult += (sim_jokers[i].extra_num if sim_jokers[i].has_extra_num else 0.1) * <double>vamp_cnt
                            vamp_done = 1
                    elif jk_r == JK_HOLOGRAM and dna_copies > 0:
                        sim_jokers[i].x_mult += (sim_jokers[i].extra_num if (sim_jokers[i].has_extra_num and sim_jokers[i].extra_num > 0.0) else 0.25) * <double>dna_copies
                    elif jk_r == JK_LUCKY_CAT and lucky_trigs > 0:
                        lc_step = sim_jokers[i].extra_num if (sim_jokers[i].has_extra_num and sim_jokers[i].extra_num > 0.0) else 0.25
                        sim_jokers[i].x_mult += lc_step * p_any_lc * <double>lucky_trigs
                    elif jk_r == JK_ICE_CREAM:
                        sim_jokers[i].ex_chips -= sim_jokers[i].ex_chip_mod
                        if sim_jokers[i].ex_chips <= 0.0:
                            sim_jokers[i].ex_chips = 0.0; sim_jokers[i].debuff = 1
                    elif jk_r == JK_SELZER and sim_jokers[i].has_extra_num:
                        sim_jokers[i].extra_num -= 1.0
                        if sim_jokers[i].extra_num <= 0.0:
                            sim_jokers[i].extra_num = 0.0; sim_jokers[i].debuff = 1
                    elif jk_r == JK_LOYALTY_CARD and sim_jokers[i].loyalty_remaining >= 0:
                        sim_jokers[i].loyalty_remaining -= 1
                        if sim_jokers[i].loyalty_remaining < 0:
                            sim_jokers[i].loyalty_remaining = sim_jokers[i].ex_every if sim_jokers[i].ex_every > 0 else 5

            if self.is_crimson and cur_chips < self.target_chips and hl > 0 and n_j >= 1:
                _crimson_next_victim_c(sim_jokers, self.perm_debuff, n_j, sample_idx, hl, self.base_hands_left)

            # Remaining hand = h_cards with synchronized h_hid (Hook-safe compaction)
            for i in range(h_n):
                cur_hand[i] = h_cards[i]
                cur_hid[i] = h_hid[i]
            n_hand = h_n

            if cur_chips < self.target_chips and hl > 0:
                if self.is_hook and (not hook_pre_applied_f) and n_hand > 0:
                    hk_n = 2 if n_hand >= 2 else n_hand
                    c_slots_hk = self.base_c_slots_rem
                    mail_copies_hk = _count_live_joker_copies_c(sim_jokers, n_j, JK_MAIL) if self.mail_rank_id > 0 else 0
                    for j in range(hk_n):
                        hk_pick = _rng_randrange(&hook_rng, n_hand)
                        hk_disc[j] = cur_hand[hk_pick]
                        hk_disc_hid[j] = cur_hid[hk_pick]
                        if (not cur_hid[hk_pick]) and (not cur_hand[hk_pick].hidden) and (not cur_hand[hk_pick].debuff):
                            if cur_hand[hk_pick].seal == SEAL_PURPLE and c_slots_hk > 0:
                                if not self.is_ante8_boss:
                                    side_val += (self.sw_purp if self.use_sw else 3.5)
                                c_slots_hk -= 1
                            if mail_copies_hk > 0 and cur_hand[hk_pick].enh != ENH_STONE and cur_hand[hk_pick].rank_id == self.mail_rank_id:
                                sim_st.money += 5 * mail_copies_hk
                                if not self.is_ante8_boss:
                                    side_val += 5.0 * <double>mail_copies_hk
                        for i in range(hk_pick, n_hand - 1):
                            cur_hand[i] = cur_hand[i + 1]; cur_hid[i] = cur_hid[i + 1]
                        n_hand -= 1
                    for i in range(n_j):
                        if not sim_jokers[i].debuff and not sim_jokers[i].hidden:
                            jk_r = sim_jokers[i].key_id
                            if jk_r == JK_GREEN_JOKER:
                                sim_jokers[i].mult = sim_jokers[i].mult - 1.0 if sim_jokers[i].mult >= 1.0 else 0.0
                            elif jk_r == JK_RAMEN:
                                d_tmp = sim_jokers[i].Xmult_cap - 0.01 * <double>hk_n
                                sim_jokers[i].Xmult_cap = d_tmp if d_tmp >= 1.0 else 1.0
                            elif jk_r == JK_HIT_THE_ROAD:
                                for j in range(hk_n):
                                    if (not hk_disc_hid[j]) and (not hk_disc[j].hidden) and (not hk_disc[j].debuff) and hk_disc[j].enh != ENH_STONE and hk_disc[j].rank_id == 11:
                                        sim_jokers[i].x_mult += (sim_jokers[i].extra_num if (not sim_jokers[i].extra_is_dict and sim_jokers[i].has_extra_num) else 0.5)
                            elif jk_r == JK_CASTLE and self.castle_suit_id != SUIT_NONE:
                                for j in range(hk_n):
                                    if (not hk_disc_hid[j]) and (not hk_disc[j].hidden) and (not hk_disc[j].debuff) and _card_is_suit(&hk_disc[j], self.castle_suit_id, self.has_sm, 0):
                                        sim_jokers[i].ex_chips += sim_jokers[i].ex_chip_mod
                            elif jk_r == JK_YORICK:
                                sim_jokers[i].yorick_discards -= hk_n
                                while sim_jokers[i].yorick_discards <= 0:
                                    sim_jokers[i].x_mult += (sim_jokers[i].ex_xmult if sim_jokers[i].ex_xmult > 0.0 else 1.0)
                                    sim_jokers[i].yorick_discards += 23
            if dna_copies > 0:
                dna_card = p_cards[0]
                dna_card.hidden = 0
                if p_res.vampired_mask & 1ULL:
                    dna_card.enh = ENH_NONE
                elif p_res.gold_masked_mask & 1ULL:
                    dna_card.enh = ENH_GOLD
                for i in range(dna_copies):
                    if n_hand < MAX_ROLL_CARDS:
                        cur_hand[n_hand] = dna_card
                        cur_hid[n_hand] = 0
                        n_hand += 1
            if cur_chips < self.target_chips and hl > 0:
                ref_n = 3 if self.is_serpent else (self.h_size - n_hand if self.h_size > n_hand else 0)
                if ref_n > n_pile - draw_idx: ref_n = n_pile - draw_idx
                for i in range(ref_n):
                    if n_hand < MAX_ROLL_CARDS:
                        cur_hand[n_hand] = draw_pile[draw_idx]
                        cur_hid[n_hand] = 0
                        if self.is_fish: cur_hid[n_hand] = 1
                        elif self.is_mark and _card_is_face(&cur_hand[n_hand], self.pareidolia, 1): cur_hid[n_hand] = 1
                        elif self.is_wheel and _rng_double(&wheel_rng) < self.wheel_prob: cur_hid[n_hand] = 1
                        n_hand += 1
                        draw_idx += 1

        mime_reps_end = _count_end_round_mime_reps_c(term_jokers, n_j)
        _score_terminal_trajectory_c(
            self.base_ante, self.base_hands_left, self.raw_blind_boss, self.is_green_deck,
            self.base_c_slots_rem, mime_reps_end, last_hand_id, self.primary_hand_id,
            cur_chips, self.start_chips, self.target_chips, self.remaining_total,
            hl, dl, self.dollar_per_hand, side_val, win_only_dol_val, trash_hand_pen, cont_mult,
            cur_hand, cur_hid, n_hand, self.mr_bones_roll, self.bones_target_roll, self.is_crimson,
            added_out, clear_out, util_out,
            self.use_sw, self.sw_end_w, self.sw_blue, self.sw_gold,
        )
        first_hit_out[0] = first_hit

    def run_followup_sample(
        self,
        int sample_idx,
        bint action_is_discard,
        FastShufflePack pack,
        int draw_idx,
        list cur_hand_py,
        set blind_hid_ids,
        int st_money,
        int st_hands_played,
        int st_total_hands_played,
        int st_only_hand_id,
        str mod_hand_name,
        object mod_hand_info,
        list sim_jokers_py,
        double cur_chips,
        int hl,
        int dl,
        int disc_used,
        double side_val,
        double win_only_dol_val,
        double trash_hand_pen,
        int sample_idx_offset=0,
        double cont_mult=1.0,
        int last_hand_id=-1,
    ):
        if pack is None or pack.pile_offsets == NULL or pack.piles == NULL:
            raise ValueError("pack is uninitialized")
        if sample_idx < 0 or sample_idx >= pack.n_samples:
            raise IndexError(f"sample_idx {sample_idx} out of range [0, {pack.n_samples})")
        if cur_hand_py is None:
            raise ValueError("cur_hand_py cannot be None")
        if blind_hid_ids is None:
            raise ValueError("blind_hid_ids cannot be None")
        if sim_jokers_py is None or <int>len(sim_jokers_py) < self.n_jokers:
            raise ValueError(
                f"sim_jokers_py length {len(sim_jokers_py) if sim_jokers_py is not None else 0} < expected {self.n_jokers}"
            )

        cdef int p_start = pack.pile_offsets[sample_idx]
        cdef int n_pile = pack.pile_offsets[sample_idx + 1] - p_start
        if draw_idx < 0 or draw_idx > n_pile:
            raise IndexError(f"draw_idx {draw_idx} out of range [0, {n_pile}]")

        cdef StateC sim_st = self.base_st
        sim_st.money = st_money
        sim_st.hands_played = st_hands_played
        sim_st.total_hands_played = st_total_hands_played
        sim_st.blind_only_hand_id = st_only_hand_id
        cdef int mod_hid
        if mod_hand_name is not None and mod_hand_info is not None and mod_hand_name in _HAND_NAME_TO_ID:
            mod_hid = <int>_HAND_NAME_TO_ID[mod_hand_name]
            sim_st.hand_present[mod_hid] = 1
            sim_st.hand_level[mod_hid] = <int>mod_hand_info.level
            sim_st.hand_chips[mod_hid] = <double>mod_hand_info.chips
            sim_st.hand_mult[mod_hid] = <double>mod_hand_info.mult
            sim_st.hand_played[mod_hid] = <int>mod_hand_info.played
            sim_st.hand_played_this_round[mod_hid] = <int>mod_hand_info.played_this_round

        cdef JokerC work_jokers[MAX_STACK_JOKERS]
        cdef int i, n_j = self.n_jokers
        for i in range(n_j):
            _pack_joker(sim_jokers_py[i], &work_jokers[i], i, sim_st.todo_hand_id, 1)

        cdef CardC cur_hand[MAX_ROLL_CARDS]
        cdef bint cur_hid[MAX_ROLL_CARDS]
        cdef int n_hand = <int>len(cur_hand_py)
        if n_hand > MAX_ROLL_CARDS: n_hand = MAX_ROLL_CARDS
        cdef object c_o
        for i in range(n_hand):
            c_o = cur_hand_py[i]
            _pack_card(c_o, &cur_hand[i], i, 1, 1)
            cur_hid[i] = 1 if (cur_hand[i].hidden or (id(c_o) in blind_hid_ids)) else 0

        cdef const CardC* draw_pile = &pack.piles[p_start]
        cdef int rng_sample_idx = sample_idx + sample_idx_offset
        cdef double added_v = 0.0, clear_v = 0.0, util_v = 0.0, first_v = 0.0

        with nogil:
            self._run_sample_followup_c(
                rng_sample_idx, action_is_discard, draw_pile, n_pile, draw_idx,
                cur_hand, cur_hid, n_hand, &sim_st, work_jokers,
                cur_chips, hl, dl, disc_used, side_val, win_only_dol_val, trash_hand_pen, cont_mult, last_hand_id,
                &added_v, &clear_v, &util_v, &first_v,
            )
        return added_v, clear_v, util_v, first_v

    def run_batch_step0_invariant(
        self,
        bint action_is_discard,
        FastShufflePack pack,
        unsigned long long kept_mask,
        int step0_draw_target,
        int st_money,
        int st_hands_played,
        int st_total_hands_played,
        int st_only_hand_id,
        str mod_hand_name,
        object mod_hand_info,
        list sim_jokers_py,
        double cur_chips,
        int hl,
        int dl,
        int disc_used,
        double side_val,
        double win_only_dol_val,
        double trash_hand_pen,
        double step0_first_hit,
        int sample_idx_offset=0,
        double cont_mult=1.0,
        int last_hand_id=-1,
    ):
        if (
            pack is None
            or pack.pile_offsets == NULL
            or pack.piles == NULL
            or pack.hid_offsets == NULL
            or pack.hid_idxs == NULL
            or pack.hid_cards == NULL
        ):
            raise ValueError("pack is uninitialized")
        if step0_draw_target < 0:
            raise ValueError(f"step0_draw_target {step0_draw_target} cannot be negative")
        if sim_jokers_py is None or <int>len(sim_jokers_py) < self.n_jokers:
            raise ValueError(
                f"sim_jokers_py length {len(sim_jokers_py) if sim_jokers_py is not None else 0} < expected {self.n_jokers}"
            )

        cdef StateC post0_st = self.base_st
        post0_st.money = st_money
        post0_st.hands_played = st_hands_played
        post0_st.total_hands_played = st_total_hands_played
        post0_st.blind_only_hand_id = st_only_hand_id
        cdef int mod_hid
        if mod_hand_name is not None and mod_hand_info is not None and mod_hand_name in _HAND_NAME_TO_ID:
            mod_hid = <int>_HAND_NAME_TO_ID[mod_hand_name]
            post0_st.hand_present[mod_hid] = 1
            post0_st.hand_level[mod_hid] = <int>mod_hand_info.level
            post0_st.hand_chips[mod_hid] = <double>mod_hand_info.chips
            post0_st.hand_mult[mod_hid] = <double>mod_hand_info.mult
            post0_st.hand_played[mod_hid] = <int>mod_hand_info.played
            post0_st.hand_played_this_round[mod_hid] = <int>mod_hand_info.played_this_round

        cdef JokerC post0_jokers[MAX_STACK_JOKERS]
        cdef int i, j, k, n_j = self.n_jokers
        for i in range(n_j):
            _pack_joker(sim_jokers_py[i], &post0_jokers[i], i, post0_st.todo_hand_id, 1)

        cdef int n_samples = pack.n_samples
        cdef StateC sim_st
        cdef JokerC work_jokers[MAX_STACK_JOKERS]
        cdef CardC cur_hand[MAX_ROLL_CARDS]
        cdef bint cur_hid[MAX_ROLL_CARDS]
        cdef int orig_pos_map[MAX_ROLL_CARDS]
        cdef int s_idx, rng_s_idx, n_hand, p_start, n_pile, h_start, h_end, draw_idx, dn
        cdef const CardC* draw_pile
        cdef unsigned long long wheel_rng
        cdef double total_util = 0.0, clears = 0.0, total_added = 0.0
        cdef double total_first_hits = 0.0, max_first_hit = step0_first_hit
        cdef double a_inc, c_inc, u_inc, f_inc

        with nogil:
            for s_idx in range(n_samples):
                rng_s_idx = s_idx + sample_idx_offset
                sim_st = post0_st
                for i in range(n_j):
                    work_jokers[i] = post0_jokers[i]
                if (not action_is_discard) and self.is_crimson and cur_chips < self.target_chips and hl > 0 and n_j >= 1:
                    _crimson_next_victim_c(work_jokers, self.perm_debuff, n_j, rng_s_idx, hl, self.base_hands_left)

                n_hand = 0
                for i in range(self.base_hand_len):
                    if (kept_mask >> i) & 1ULL:
                        cur_hand[n_hand] = self.base_hand_c[i]
                        cur_hid[n_hand] = self.base_hand_c[i].hidden
                        orig_pos_map[n_hand] = i
                        n_hand += 1

                h_start = pack.hid_offsets[s_idx]
                h_end = pack.hid_offsets[s_idx + 1]
                for k in range(h_start, h_end):
                    j = pack.hid_idxs[k]
                    for i in range(n_hand):
                        if orig_pos_map[i] == j:
                            cur_hand[i] = pack.hid_cards[k]
                            cur_hid[i] = 1
                            break

                p_start = pack.pile_offsets[s_idx]
                n_pile = pack.pile_offsets[s_idx + 1] - p_start
                draw_pile = &pack.piles[p_start]
                draw_idx = 0

                if action_is_discard or (cur_chips < self.target_chips and hl > 0):
                    if action_is_discard:
                        dn = 3 if self.is_serpent else step0_draw_target
                    else:
                        dn = 3 if self.is_serpent else (self.h_size - n_hand if self.h_size > n_hand else 0)
                    if dn > n_pile: dn = n_pile
                    wheel_rng = 700003ULL + <unsigned long long>rng_s_idx * 1000003ULL
                    for i in range(dn):
                        if n_hand < MAX_ROLL_CARDS:
                            cur_hand[n_hand] = draw_pile[draw_idx]
                            cur_hand[n_hand].hidden = 0
                            cur_hid[n_hand] = 0
                            if (not action_is_discard) and self.is_fish:
                                cur_hid[n_hand] = 1
                            elif self.is_mark and _card_is_face(&cur_hand[n_hand], self.pareidolia, 1):
                                cur_hid[n_hand] = 1
                            elif self.is_wheel and _rng_double(&wheel_rng) < self.wheel_prob:
                                cur_hid[n_hand] = 1
                            n_hand += 1
                            draw_idx += 1

                a_inc = 0.0; c_inc = 0.0; u_inc = 0.0; f_inc = 0.0
                self._run_sample_followup_c(
                    rng_s_idx, action_is_discard, draw_pile, n_pile, draw_idx,
                    cur_hand, cur_hid, n_hand, &sim_st, work_jokers,
                    cur_chips, hl, dl, disc_used, side_val, win_only_dol_val, trash_hand_pen, cont_mult, last_hand_id,
                    &a_inc, &c_inc, &u_inc, &f_inc,
                )
                total_added += a_inc
                clears += c_inc
                total_util += u_inc
                if action_is_discard:
                    total_first_hits += f_inc
                    if f_inc > max_first_hit:
                        max_first_hit = f_inc
                else:
                    total_first_hits += step0_first_hit

        cdef double n_d = <double>(n_samples if n_samples > 0 else 1)
        return total_util / n_d, clears / n_d, total_added / n_d, max_first_hit, total_first_hits / n_d

