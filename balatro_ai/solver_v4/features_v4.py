"""Rich relational L = 30 token V4 state encoder (pure NumPy + PyTorch batching, zero NaNs)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from balatro_ai.engine.cards import HAND_ORDER, GameState, JokerCard, PlayingCard
from balatro_ai.sim.catalog import BLINDS, TAGS
from balatro_ai.solver_v2.fast_sim import CombatStats, next_blind_info
from balatro_ai.solver_v2.features import (
    BLIND_VOCAB,
    BLIND_VOCAB_SIZE,
    CONS_VOCAB,
    CONS_VOCAB_SIZE,
    GLOBAL_DIM,
    JOKER_VOCAB,
    JOKER_VOCAB_SIZE,
    MAX_CONSUMABLES,
    MAX_JOKERS,
    NUM_HANDS,
    NUM_VOUCHERS,
    SIM_DIM,
    VOUCHER_INDEX,
    encode_owned_state,
    encode_owned_states_batch,
)
from balatro_ai.solver_v2.semantics import (
    JOKER_SEM_DIM,
    PLANET_HAND_MAP,
    effective_interest_cap,
    infer_primary_hand,
    joker_live_scalars,
    joker_semantic_vec,
)
from balatro_ai.solver_v4.physics import (
    effective_base_discards,
    effective_base_hands,
    expected_joker_liquid_cash,
    expected_liquid_cash_per_round,
    expected_sell_value_appreciation_per_round,
    observatory_xmult,
    temperance_payout_v4,
)

V4_FEATURE_VERSION: int = 4
V4_GLOBAL_DIM: int = GLOBAL_DIM  # 72 (V2 compatible + V4 exact physics overrides)
V4_DECK_DIM: int = 28
V4_META_DIM: int = 64
V4_PACK_HAND_DIM: int = 24
V4_JOKER_NUM_DIM: int = 14
NUM_V4_STATE_TOKENS: int = 30  # 28 V2 tokens + Token #29 (meta_feats) + Token #30 (pack_hand_feats)

TAG_INDEX: Dict[str, int] = {k: i for i, k in enumerate(sorted(TAGS))}
NUM_TAGS: int = len(TAG_INDEX)  # 24
TAG_ID_MAP_V4: Dict[str, int] = {k: i + 1 for i, k in enumerate(sorted(TAGS))}
HAND_ID_MAP_V4: Dict[str, int] = {h: i + 1 for i, h in enumerate(HAND_ORDER)}

# Pure Balatro 1.0.1o per-round scaling velocity metadata (0 for non-scalers, >0 scalers, <0 decaying food).
_JOKER_SCALING_RATE: Dict[str, float] = {
    "j_madness": 0.50,
    "j_yorick": 0.45,
    "j_caino": 0.40,
    "j_hologram": 0.35,
    "j_campfire": 0.30,
    "j_vampire": 0.25,
    "j_constellation": 0.22,
    "j_glass": 0.22,
    "j_obelisk": 0.20,
    "j_lucky_cat": 0.18,
    "j_throwback": 0.15,
    "j_steel_joker": 0.15,
    "j_drivers_license": 0.15,
    "j_hit_the_road": 0.15,
    "j_green_joker": 0.25,
    "j_ride_the_bus": 0.25,
    "j_trousers": 0.25,
    "j_red_card": 0.25,
    "j_flash": 0.20,
    "j_ceremonial": 0.25,
    "j_fortune_teller": 0.20,
    "j_supernova": 0.20,
    "j_square": 0.22,
    "j_runner": 0.22,
    "j_wee": 0.28,
    "j_castle": 0.18,
    "j_hiker": 0.22,
    "j_burnt": 0.30,
    "j_space": 0.15,
    "j_rocket": 0.25,
    "j_egg": 0.20,
    "j_gift": 0.18,
    "j_popcorn": -0.35,
    "j_ice_cream": -0.30,
    "j_turtle_bean": -0.30,
    "j_selzer": -0.25,
    "j_ramen": -0.20,
    "j_gros_michel": -0.25,
}


_PRIM_BIT_V4: Dict[str, int] = {
    k: (1 << i)
    for i, k in enumerate((
        "j_blackboard", "j_bloodstone", "j_arrowhead", "j_onyx_agate", "j_rough_gem",
        "j_lusty_joker", "j_greedy_joker", "j_wrathful_joker", "j_gluttenous_joker",
        "j_smeared", "j_four_fingers", "j_burglar", "j_burnt", "j_trousers", "j_half",
        "j_runner", "j_order", "j_shortcut", "j_tribe", "j_ancient", "j_crafty",
        "j_droll", "j_duo", "j_card_sharp", "j_supernova", "j_green_joker",
        "j_ride_the_bus", "j_square", "j_jolly", "j_sly", "j_stuntman", "j_baron",
        "j_trio", "j_zany", "j_wily", "j_family",
    ))
}
_LIQUID_ECON_KEYS_V4: frozenset[str] = frozenset({
    "j_golden", "j_rocket", "j_matador", "j_cloud_9", "j_satellite",
    "j_mail", "j_trading", "j_delayed_grat", "j_faceless", "j_todo_list",
    "j_business", "j_reserved_parking", "j_rough_gem", "j_ticket",
    "j_blueprint", "j_brainstorm",
})
_TARGET_MATCH_DECK_KEYS: frozenset[str] = frozenset({"j_idol", "j_mail", "j_ancient", "j_castle"})
_INV_CONS_VOCAB_V4: float = 1.0 / float(max(1, CONS_VOCAB_SIZE))
_INV_NUM_TAGS_V4: float = 1.0 / float(max(1, NUM_TAGS))
_INV_NUM_HANDS_V4: float = 1.0 / float(NUM_HANDS)

_XMULT_SCALING_KEYS: frozenset[str] = frozenset(
    k for k, v in _JOKER_SCALING_RATE.items() if v > 0.0 and float(joker_semantic_vec(k)[2]) > 0.5
)
_JOKER_SCALE_BY_ID: np.ndarray = np.zeros(JOKER_VOCAB_SIZE, dtype=np.float32)
for _jk_s, _sr_s in _JOKER_SCALING_RATE.items():
    if _jk_s in JOKER_VOCAB:
        _JOKER_SCALE_BY_ID[JOKER_VOCAB[_jk_s]] = float(_sr_s)

# Delayed-value skip-tag base multipliers (shared between live action encoding and offline `.npz` backfill).
_SKIP_TAG_BASE_VAL: Dict[str, float] = {
    "tag_investment": 1.00,
    "tag_coupon": 0.60,
    "tag_negative": 0.50,
    "tag_charm": 0.45,
    "tag_ethereal": 0.45,
    "tag_voucher": 0.40,
    "tag_rare": 0.40,
    "tag_polychrome": 0.40,
    "tag_orbital": 0.35,
    "tag_double": 1.0 / 3.0,
    "tag_holo": 0.30,
    "tag_buffoon": 0.30,
    "tag_meteor": 0.25,
    "tag_uncommon": 0.25,
    "tag_d_six": 0.25,
    "tag_foil": 0.20,
    "tag_top_up": 0.20,
    "tag_juggle": 0.20,
    "tag_standard": 0.15,
    "tag_boss": 0.15,
}
_SKIP_TAG_VAL_BY_ID: np.ndarray = np.zeros(NUM_TAGS + 1, dtype=np.float32)
for _tk_s, _tv_s in _SKIP_TAG_BASE_VAL.items():
    if _tk_s in TAG_ID_MAP_V4:
        _SKIP_TAG_VAL_BY_ID[TAG_ID_MAP_V4[_tk_s]] = float(_tv_s)

# Structured Boss mechanic table indexed by `boss_id`:
# [0] is_finisher, [1] mult/6, [2] debuffs_cards, [3] restricts_hands, [4] restricts_discards_or_hsize, [5] punishes_econ_or_jokers
_BOSS_DEBUFF_CARD_KEYS = frozenset({"bl_head", "bl_goad", "bl_window", "bl_club", "bl_plant", "bl_pillar", "bl_final_leaf"})
_BOSS_HAND_RESTRICT_KEYS = frozenset({"bl_needle", "bl_eye", "bl_mouth", "bl_psychic", "bl_arm"})
_BOSS_DISC_HSIZE_KEYS = frozenset({"bl_water", "bl_manacle", "bl_hook", "bl_fish", "bl_wheel", "bl_house", "bl_mark", "bl_serpent"})
_BOSS_ECON_JOKER_KEYS = frozenset({"bl_tooth", "bl_ox", "bl_flint", "bl_final_heart", "bl_final_acorn", "bl_final_bell"})
_BOSS_MECH_BY_ID: np.ndarray = np.zeros((BLIND_VOCAB_SIZE, 6), dtype=np.float32)
for _bk_s, _bid_s in BLIND_VOCAB.items():
    _bdef = BLINDS.get(_bk_s) or {}
    _bmeta = _bdef.get("boss") if isinstance(_bdef.get("boss"), dict) else {}
    if _bmeta:
        _BOSS_MECH_BY_ID[_bid_s] = (
            float(bool(_bmeta.get("showdown"))),
            min(1.5, max(0.0, float(_bdef.get("mult", 2.0) or 2.0) / 6.0)),
            float(_bk_s in _BOSS_DEBUFF_CARD_KEYS),
            float(_bk_s in _BOSS_HAND_RESTRICT_KEYS),
            float(_bk_s in _BOSS_DISC_HSIZE_KEYS),
            float(_bk_s in _BOSS_ECON_JOKER_KEYS),
        )

_BID_PLANT: int = BLIND_VOCAB.get("bl_plant", -1)
_BID_GOAD: int = BLIND_VOCAB.get("bl_goad", -1)
_BID_HEAD: int = BLIND_VOCAB.get("bl_head", -1)
_BID_CLUB: int = BLIND_VOCAB.get("bl_club", -1)
_BID_WINDOW: int = BLIND_VOCAB.get("bl_window", -1)
_BID_PILLAR: int = BLIND_VOCAB.get("bl_pillar", -1)
_BID_LEAF: int = BLIND_VOCAB.get("bl_final_leaf", -1)

_JID_CHICOT: int = JOKER_VOCAB.get("j_chicot", -1)
_JID_LUCHADOR: int = JOKER_VOCAB.get("j_luchador", -1)
_JID_MR_BONES: int = JOKER_VOCAB.get("j_mr_bones", -1)
_JID_PAREIDOLIA: int = JOKER_VOCAB.get("j_pareidolia", -1)
_JID_SMEARED: int = JOKER_VOCAB.get("j_smeared", -1)
_VID_DIRECTORS_CUT: int = VOUCHER_INDEX.get("v_directors_cut", -1)
_VID_RETCON: int = VOUCHER_INDEX.get("v_retcon", -1)

_BOSS_DISABLER_KEYS: frozenset[str] = frozenset({"j_chicot", "j_luchador", "j_mr_bones"})

# Static fallback per-joker normalized econ (`j_econ / 10.0`) used only in `.npz` backfill when no sell_joker slot exists.
_JOKER_STATIC_ECON_BY_ID: np.ndarray = np.zeros(JOKER_VOCAB_SIZE, dtype=np.float32)
for _ek_s, _ev_s in (
    ("j_golden", 0.40),
    ("j_egg", 0.30),
    ("j_astronomer", 0.25),
    ("j_cartomancer", 0.26),
    ("j_matador", 0.05),
    ("j_cloud_9", 0.40),
    ("j_rocket", 0.25),
    ("j_satellite", 0.10),
    ("j_mail", 0.50),
    ("j_trading", 0.30),
    ("j_delayed_grat", 0.30),
    ("j_faceless", 0.15),
    ("j_todo_list", 0.25),
    ("j_business", 0.15),
    ("j_reserved_parking", 0.10),
    ("j_rough_gem", 0.125),
    ("j_ticket", 0.15),
    ("j_midas_mask", 0.12),
    ("j_chaos", 0.40),
    ("j_hallucination", 0.12),
    ("j_riff_raff", 0.15),
    ("j_perkeo", 0.30),
    ("j_sixth_sense", 0.20),
    ("j_vagabond", 0.10),
    ("j_diet_cola", 0.15),
    ("j_gift", 0.25),
    ("j_to_the_moon", 0.30),
):
    if _ek_s in JOKER_VOCAB:
        _JOKER_STATIC_ECON_BY_ID[JOKER_VOCAB[_ek_s]] = float(_ev_s)


def _clamp(v: float, lo: float, hi: float) -> float:
    return 0.0 if not math.isfinite(v) else (lo if v < lo else (hi if v > hi else v))


def _v4_deck_summary_ex(
    full_deck: Sequence[PlayingCard], start_sz: int
) -> Tuple[np.ndarray, int, int, float, Tuple[float, float, float, float, float]]:
    """Encode 28-dim full deck summary and return `(deck_vec, gold_live, deck_len, played_ante_frac, wild_fracs)`."""
    out = np.zeros(V4_DECK_DIM, dtype=np.float32)
    deck_len = len(full_deck)
    out[1] = _clamp((start_sz - deck_len) / 20.0, -3.0, 3.0)
    z_wild = (0.0, 0.0, 0.0, 0.0, 0.0)
    if deck_len == 0:
        return out, 0, 0, 0.0, z_wild

    n_vis = deb_cnt = ed_cnt = gold_live = played_ante = 0
    sp = he = cl = di = 0
    w_sp = w_he = w_cl = w_di = 0
    steel = glass = gold_e = lucky = stone = wild = bonus = mult_e = 0
    blue_s = purp_s = red_s = gold_s = 0
    faces = kings = queens = aces = nines = sixes = lows = 0
    rank_cnt: Dict[int, int] = {}

    for c in full_deck:
        if c.debuff:
            deb_cnt += 1
        if c.hidden:
            continue
        n_vis += 1
        if c.played_this_ante:
            played_ante += 1
        if c.edition:
            ed_cnt += 1
        s, enh = c.seal, c.enhancement
        if s == "Blue":
            blue_s += 1
        elif s == "Purple":
            purp_s += 1
        elif s == "Red":
            red_s += 1
        elif s == "Gold":
            gold_s += 1

        if enh == "m_steel":
            steel += 1
        elif enh == "m_glass":
            glass += 1
        elif enh == "m_gold":
            gold_e += 1
            if not c.debuff:
                gold_live += 1
        elif enh == "m_lucky":
            lucky += 1
        elif enh == "m_stone":
            stone += 1
        elif enh == "m_wild":
            wild += 1
        elif enh == "m_bonus":
            bonus += 1
        elif enh == "m_mult":
            mult_e += 1

        if enh != "m_stone":
            su = c.suit
            is_w = enh == "m_wild"
            if su == "Spades":
                sp += 1
                if is_w:
                    w_sp += 1
            elif su == "Hearts":
                he += 1
                if is_w:
                    w_he += 1
            elif su == "Clubs":
                cl += 1
                if is_w:
                    w_cl += 1
            elif su == "Diamonds":
                di += 1
                if is_w:
                    w_di += 1
            rid = int(c.rank_id or 0)
            if rid > 0:
                rank_cnt[rid] = rank_cnt.get(rid, 0) + 1
                if 11 <= rid <= 13:
                    faces += 1
                    if rid == 13:
                        kings += 1
                    elif rid == 12:
                        queens += 1
                elif rid == 14:
                    aces += 1
                elif 2 <= rid <= 5:
                    lows += 1
                if rid == 9:
                    nines += 1
                elif rid == 6:
                    sixes += 1

    out[0] = _clamp(n_vis / 52.0, 0.0, 4.0)
    if n_vis == 0:
        out[27] = _clamp(deb_cnt / float(max(1, deck_len)), 0.0, 1.0)
        return out, gold_live, deck_len, 0.0, z_wild

    inv = 1.0 / float(n_vis)
    max_rk = max(rank_cnt.values(), default=0)
    out[2:6] = (sp * inv, he * inv, cl * inv, di * inv)
    out[6:14] = (
        steel * inv,
        glass * inv,
        gold_e * inv,
        lucky * inv,
        stone * inv,
        wild * inv,
        bonus * inv,
        mult_e * inv,
    )
    out[14:18] = (blue_s * inv, purp_s * inv, red_s * inv, gold_s * inv)
    out[18] = ed_cnt * inv
    out[19] = max_rk * inv
    out[20:27] = (faces * inv, kings * inv, queens * inv, aces * inv, nines * inv, sixes * inv, lows * inv)
    out[27] = _clamp(deb_cnt / float(deck_len), 0.0, 1.0)
    return out, gold_live, deck_len, played_ante * inv, (w_sp * inv, w_he * inv, w_cl * inv, w_di * inv, wild * inv)


def _boss_pred_deck_debuff_frac(
    boss_id: int,
    deck_vec: np.ndarray,
    played_ante_frac: float,
    wild_fracs: Tuple[float, float, float, float, float],
    has_sm: bool,
    has_par: bool,
    has_sellable_fodder: bool,
) -> float:
    """Predict fraction of `full_deck` debuffed by upcoming Boss Blind without touching `deck_feats[27]`."""
    if boss_id == _BID_LEAF:
        return 0.0 if has_sellable_fodder else 1.0
    if float(deck_vec[0]) <= 0.0:
        return 0.0
    if boss_id == _BID_PLANT:
        return _clamp(1.0 - float(deck_vec[10]), 0.0, 1.0) if has_par else _clamp(float(deck_vec[20]), 0.0, 1.0)
    w_sp, w_he, w_cl, w_di, w_tot = wild_fracs
    if boss_id == _BID_GOAD:
        if has_sm:
            return _clamp(float(deck_vec[2]) + float(deck_vec[4]) + max(0.0, w_tot - w_sp - w_cl), 0.0, 1.0)
        return _clamp(float(deck_vec[2]) + max(0.0, w_tot - w_sp), 0.0, 1.0)
    if boss_id == _BID_HEAD:
        if has_sm:
            return _clamp(float(deck_vec[3]) + float(deck_vec[5]) + max(0.0, w_tot - w_he - w_di), 0.0, 1.0)
        return _clamp(float(deck_vec[3]) + max(0.0, w_tot - w_he), 0.0, 1.0)
    if boss_id == _BID_CLUB:
        if has_sm:
            return _clamp(float(deck_vec[2]) + float(deck_vec[4]) + max(0.0, w_tot - w_sp - w_cl), 0.0, 1.0)
        return _clamp(float(deck_vec[4]) + max(0.0, w_tot - w_cl), 0.0, 1.0)
    if boss_id == _BID_WINDOW:
        if has_sm:
            return _clamp(float(deck_vec[3]) + float(deck_vec[5]) + max(0.0, w_tot - w_he - w_di), 0.0, 1.0)
        return _clamp(float(deck_vec[5]) + max(0.0, w_tot - w_di), 0.0, 1.0)
    if boss_id == _BID_PILLAR:
        return _clamp(played_ante_frac, 0.0, 1.0)
    return 0.0


def _v4_deck_summary(state: GameState) -> np.ndarray:
    """Encode 28-dim full deck summary: 4 suits, all 8 enhancements, 4 seals, Aces/9s/6s, debuffs, deck delta."""
    return _v4_deck_summary_ex(state.full_deck, int(state.starting_deck_size or 52))[0]


def _encode_pack_hand_feats(state: GameState) -> np.ndarray:
    """Encode Token #30 (`V4_PACK_HAND_DIM = 24`): live `state.hand` summary during PACK/in-round."""
    out = np.zeros(V4_PACK_HAND_DIM, dtype=np.float32)
    hand = state.hand
    if not hand:
        return out

    out[0] = 1.0
    out[1] = _clamp(len(hand) / 12.0, 0.0, 3.0)

    n_vis = deb_cnt = ed_cnt = no_ed_cnt = unenh_cnt = 0
    steel = glass = gold_e = lucky = stone = wild = 0
    red_s = blue_s = purp_s = gold_s = 0
    faces = kings = queens = aces = 0
    suit_cnt = {"Spades": 0, "Hearts": 0, "Clubs": 0, "Diamonds": 0}
    rank_cnt: Dict[int, int] = {}

    for c in hand:
        if c.debuff:
            deb_cnt += 1
        if c.hidden:
            continue
        n_vis += 1
        if c.edition:
            ed_cnt += 1
        else:
            no_ed_cnt += 1
        enh, s = c.enhancement, c.seal
        if enh == "none":
            unenh_cnt += 1
        elif enh == "m_steel":
            steel += 1
        elif enh == "m_glass":
            glass += 1
        elif enh == "m_gold":
            gold_e += 1
        elif enh == "m_lucky":
            lucky += 1
        elif enh == "m_stone":
            stone += 1
        elif enh == "m_wild":
            wild += 1

        if s == "Red":
            red_s += 1
        elif s == "Blue":
            blue_s += 1
        elif s == "Purple":
            purp_s += 1
        elif s == "Gold":
            gold_s += 1

        if enh != "m_stone":
            if enh != "m_wild" and c.suit in suit_cnt:
                suit_cnt[c.suit] += 1
            rid = int(c.rank_id or 0)
            if rid > 0:
                rank_cnt[rid] = rank_cnt.get(rid, 0) + 1
                if 11 <= rid <= 13:
                    faces += 1
                    if rid == 13:
                        kings += 1
                    elif rid == 12:
                        queens += 1
                elif rid == 14:
                    aces += 1

    has_sm = state.has_joker("j_smeared")
    req_fl = 4 if state.has_joker("j_four_fingers") else 5
    if has_sm:
        s_eff = max(suit_cnt["Spades"] + suit_cnt["Clubs"], suit_cnt["Hearts"] + suit_cnt["Diamonds"]) + wild
    else:
        s_eff = max(suit_cnt.values()) + wild
    max_rk = max(rank_cnt.values(), default=0)

    out[2:8] = (
        _clamp(steel / 8.0, 0.0, 3.0),
        _clamp(glass / 8.0, 0.0, 3.0),
        _clamp(gold_e / 8.0, 0.0, 3.0),
        _clamp(lucky / 8.0, 0.0, 3.0),
        _clamp(stone / 8.0, 0.0, 3.0),
        _clamp(wild / 8.0, 0.0, 3.0),
    )
    out[8:12] = (
        _clamp(red_s / 8.0, 0.0, 3.0),
        _clamp(blue_s / 8.0, 0.0, 3.0),
        _clamp(purp_s / 8.0, 0.0, 3.0),
        _clamp(gold_s / 8.0, 0.0, 3.0),
    )
    out[12:16] = (
        _clamp(faces / 8.0, 0.0, 3.0),
        _clamp(kings / 8.0, 0.0, 3.0),
        _clamp(queens / 8.0, 0.0, 3.0),
        _clamp(aces / 8.0, 0.0, 3.0),
    )
    out[16] = _clamp(min(n_vis, s_eff) / float(max(1, n_vis)), 0.0, 1.0)
    out[17] = _clamp(deb_cnt / 8.0, 0.0, 3.0)
    out[18] = float(max_rk >= 2)
    out[19] = float(max_rk >= 3)
    out[20] = float(s_eff >= req_fl)
    out[21] = _clamp(ed_cnt / 8.0, 0.0, 3.0)
    out[22] = _clamp(no_ed_cnt / 8.0, 0.0, 3.0)
    out[23] = _clamp(unenh_cnt / 8.0, 0.0, 3.0)
    return out


def _obelisk_headroom(state: GameState, prim_hand: str) -> float:
    """Normalized headroom before playing `prim_hand` (or 2nd-most-played hand) resets Obelisk."""
    vis_played = [int(h.played) for h in state.hands.values() if h.visible]
    if not vis_played:
        return 0.0
    max_p = max(vis_played)
    if max_p <= 0:
        return 0.0
    prim_p = int(state.hands[prim_hand].played) if prim_hand in state.hands else 0
    if prim_p < max_p:
        headroom = max_p - prim_p
    else:
        others = [p for p in vis_played if p < max_p]
        headroom = (max_p - max(others)) if others else 0
    return _clamp(headroom / 10.0, 0.0, 3.0)


def _encode_meta_feats(
    state: GameState,
    prim_hand: str,
    rem_blinds: int,
    boss_id: int,
    v2_joker_nums: np.ndarray,
    deck_vec: np.ndarray,
    played_ante_frac: float,
    wild_fracs: Tuple[float, float, float, float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode Token #29 (`meta_feats[64]`, `last_cons_id()`, `skip_tag_ids[2]`)."""
    meta = np.zeros(V4_META_DIM, dtype=np.float32)
    for tk in state.tags:
        ti = TAG_INDEX.get(tk)
        if ti is not None and ti < 24:
            meta[ti] = 1.0
    meta[24] = _clamp(state.tags.count("tag_double") / 4.0, 0.0, 4.0)

    ltp = str(state.last_tarot_planet or "")
    last_cid = CONS_VOCAB.get(ltp, 0) if ltp and ltp != "c_fool" else 0
    meta[25] = float(last_cid) / float(max(1, CONS_VOCAB_SIZE))
    meta[26] = _clamp(max(1, int(state.ecto_minus or 1)) / 5.0, 0.0, 3.0)

    bc = state.blind_choices or {}
    sm_e = bc.get("Small") if isinstance(bc.get("Small"), dict) else {}
    bg_e = bc.get("Big") if isinstance(bc.get("Big"), dict) else {}
    sm_active = bool(sm_e) and str(sm_e.get("state") or "") not in ("Defeated", "Skipped")
    bg_active = bool(bg_e) and str(bg_e.get("state") or "") not in ("Defeated", "Skipped")
    sm_tk = str(sm_e.get("tag_key") or sm_e.get("tag") or "") if sm_active else ""
    bg_tk = str(bg_e.get("tag_key") or bg_e.get("tag") or "") if bg_active else ""
    sm_tid = TAG_ID_MAP_V4.get(sm_tk, 0)
    bg_tid = TAG_ID_MAP_V4.get(bg_tk, 0)
    skip_tag_ids = np.array([sm_tid, bg_tid], dtype=np.int32)

    orb_h = ""
    if sm_active and sm_tk == "tag_orbital":
        orb_h = str(sm_e.get("orbital_hand") or (state.targets or {}).get("orbital_hand") or "")
    elif bg_active and bg_tk == "tag_orbital":
        orb_h = str(bg_e.get("orbital_hand") or (state.targets or {}).get("orbital_hand") or "")
    elif (sm_active and sm_e.get("orbital_hand")) or (bg_active and bg_e.get("orbital_hand")):
        orb_h = str(
            (sm_e.get("orbital_hand") if sm_active else "")
            or (bg_e.get("orbital_hand") if bg_active else "")
            or ""
        )
    orb_hid = HAND_ID_MAP_V4.get(orb_h, 0)

    meta[27] = float(sm_tid) / float(max(1, NUM_TAGS))
    meta[28] = float(bg_tid) / float(max(1, NUM_TAGS))
    meta[29] = float(orb_hid) / float(NUM_HANDS)

    pn = max(0.25, float(state.probabilities_normal or 1.0))
    meta[30] = _clamp(math.log2(pn) / 4.0, -2.0, 4.0)
    meta[31] = _clamp(-float(int(state.bankrupt_at or 0)) / 20.0, 0.0, 4.0)
    meta[32] = _clamp(math.log1p(max(0, int(state.jokers_purchased or 0))) * 0.25, 0.0, 4.0)
    meta[33] = _clamp(math.log1p(max(0, int(state.total_hands_played or 0))) * 0.25, 0.0, 4.0)
    meta[34] = _obelisk_headroom(state, prim_hand)
    meta[35] = _clamp(max(0, len(state.jokers) - MAX_JOKERS) * 0.25, 0.0, 4.0)
    meta[36] = _clamp(max(0, len(state.consumables) - MAX_CONSUMABLES) * 0.25, 0.0, 4.0)

    raw_js = max(0, int(state.joker_slots))
    jokers = state.jokers
    all_et_lock = float(raw_js > 0 and len(jokers) >= raw_js and all(j.eternal for j in jokers))
    vset = set(state.vouchers)
    hp_cnt = float(("v_hieroglyph" in vset) + ("v_petroglyph" in vset))
    has_obs = "v_observatory" in vset
    obs_cnt = (
        sum(1 for c in state.consumables if c.set == "Planet" and PLANET_HAND_MAP.get(c.key) == prim_hand)
        if has_obs
        else 0
    )
    ante = int(state.ante)
    money = int(state.money)
    rent_cnt = deb_cnt = exp1_cnt = exp2_cnt = 0
    tot_lxm = exp2_lxm = net_scale = xm_scale = 0.0
    has_sellable = has_boss_dis = has_sm = has_par = False
    for idx, j in enumerate(jokers):
        if j.rental:
            rent_cnt += 1
        if j.debuff:
            deb_cnt += 1
        if (not j.eternal) and j.can_sell:
            has_sellable = True
        if j.hidden or j.debuff:
            continue
        jk = j.key
        if jk in _BOSS_DISABLER_KEYS:
            has_boss_dis = True
        elif jk == "j_smeared":
            has_sm = True
        elif jk == "j_pareidolia":
            has_par = True
        if j.perishable:
            pl_i = 0 if (j.perish_tally is not None and int(j.perish_tally) <= 0) else (5 if j.perish_tally is None else min(5, int(j.perish_tally)))
            is_eff = (ante > 8) or (rem_blinds > pl_i)
            is_exp1 = is_eff and pl_i <= 1
            is_exp2 = is_eff and pl_i <= 2
            if is_exp1:
                exp1_cnt += 1
            if is_exp2:
                exp2_cnt += 1
            per_r = _clamp(float(pl_i) / float(max(1, rem_blinds)), 0.0, 1.0) if rem_blinds > 0 else float(pl_i > 0)
        else:
            is_exp2 = False
            per_r = 1.0
        lx = float(v2_joker_nums[idx, 2]) if idx < MAX_JOKERS else (math.log(max(1.0, joker_live_scalars(j, state, prim_hand)[2])) / 3.0)
        if lx > 0.0:
            tot_lxm += lx
            if is_exp2:
                exp2_lxm += lx
        sr = float(_JOKER_SCALING_RATE.get(jk, 0.0))
        if sr != 0.0:
            sr_w = sr * per_r
            net_scale += sr_w
            if jk in _XMULT_SCALING_KEYS:
                xm_scale += sr_w

    if ("v_directors_cut" in vset) or ("v_retcon" in vset):
        has_boss_dis = True

    cap = effective_interest_cap(state)
    eff_m = money - 3 * rent_cnt
    headroom = _clamp(max(0, cap - eff_m) / float(cap), 0.0, 2.0) if cap > 0 else 0.0

    meta[37] = all_et_lock
    meta[38] = hp_cnt * 0.5
    meta[39] = _clamp(obs_cnt * 0.25, 0.0, 4.0)
    meta[40] = headroom
    meta[41] = float(last_cid > 0)
    meta[42] = float(sm_tid > 0)
    meta[43] = float(bg_tid > 0)
    meta[44] = float(orb_hid > 0)
    meta[45] = _clamp(expected_sell_value_appreciation_per_round(state) * 0.1, 0.0, 4.0)
    meta[46] = _clamp(temperance_payout_v4(state) / 50.0, 0.0, 1.0)
    meta[47] = _clamp(math.log(max(1.0, observatory_xmult(state, prim_hand))) / 3.0, 0.0, 4.0)

    # V4.1 Gold Stake hazard, scaling velocity & structured Boss channels [48:64]
    meta[48] = _clamp(float(exp1_cnt) * 0.2, 0.0, 2.0)
    meta[49] = _clamp(float(exp2_cnt) * 0.2, 0.0, 2.0)
    meta[50] = _clamp(exp2_lxm / tot_lxm, 0.0, 1.0) if tot_lxm > 1e-6 else 0.0
    meta[51] = _clamp(float(deb_cnt) / float(max(1, raw_js)), 0.0, 2.0)
    meta[52] = _clamp(3.0 * float(rent_cnt) / max(5.0, float(money)), 0.0, 2.0) * 0.5
    meta[53] = _clamp(net_scale / 1.5, -2.0, 2.0)
    meta[54] = _clamp(xm_scale, 0.0, 3.0)
    meta[55] = float(has_sellable)
    meta[56] = float(has_boss_dis)
    bid_c = boss_id if (0 <= boss_id < BLIND_VOCAB_SIZE) else 0
    meta[57:63] = _BOSS_MECH_BY_ID[bid_c]
    meta[63] = _boss_pred_deck_debuff_frac(bid_c, deck_vec, played_ante_frac, wild_fracs, has_sm, has_par, has_sellable)

    return meta, np.array(last_cid, dtype=np.int32), skip_tag_ids


def _joker_target_match(j: JokerCard, state: GameState, prim_hand: str) -> float:
    """Compute live target alignment in [0, 1] for Todo List, Idol, Mail-In Rebate, Ancient, and Castle."""
    if j.hidden or j.debuff:
        return 0.0
    k = j.key
    targets = state.targets if isinstance(state.targets, dict) else {}
    if k == "j_todo_list":
        td = str(state.get_todo_hand() or "")
        if not td:
            return 0.0
        if td == prim_hand:
            return 1.0
        return 0.5 if td in ("High Card", "Pair", "Two Pair") else 0.1

    if k not in ("j_idol", "j_mail", "j_ancient", "j_castle"):
        return 0.0
    deck = [c for c in state.full_deck if not c.hidden and not c.debuff and not c.is_stone]
    if not deck:
        return 0.0
    inv = 1.0 / float(len(deck))
    has_sm = state.has_joker("j_smeared")

    if k == "j_idol":
        ir = targets.get("idol_rank")
        isu = targets.get("idol_suit")
        if not ir or not isu:
            return 0.0
        hits = sum(1 for c in deck if c.rank == ir and c.is_suit(str(isu), smeared=has_sm, ignore_debuff=True))
        return _clamp(hits * inv * 4.0, 0.0, 1.0)
    if k == "j_mail":
        mr_id = targets.get("mail_rank_id")
        mr = targets.get("mail_rank")
        if not mr_id and not mr:
            return 0.0
        hits = sum(1 for c in deck if (mr_id and int(c.rank_id) == int(mr_id)) or (mr and c.rank == mr))
        return _clamp(hits * inv * 4.0, 0.0, 1.0)
    if k == "j_ancient":
        asu = targets.get("ancient_suit")
        if not asu:
            return 0.0
        hits = sum(1 for c in deck if c.is_suit(str(asu), smeared=has_sm, ignore_debuff=True))
        return _clamp(hits * inv, 0.0, 1.0)
    csu = targets.get("castle_suit")
    if not csu:
        return 0.0
    hits = sum(1 for c in deck if c.is_suit(str(csu), smeared=has_sm, ignore_debuff=True))
    return _clamp(hits * inv, 0.0, 1.0)


def _extend_joker_nums(
    state: GameState,
    v2_joker_nums: np.ndarray,
    prim_hand: str,
    rem_blinds: int,
) -> np.ndarray:
    """Extend V2 `(8, 8)` joker_nums into V4 `(8, 14)` with invis/loyalty/perish_ratio/scale/target/sell_growth."""
    out = np.zeros((MAX_JOKERS, V4_JOKER_NUM_DIM), dtype=np.float32)
    out[:, :8] = v2_joker_nums
    n_gift = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_gift")
    n_items = len(state.jokers) + len(state.consumables)

    for idx, j in enumerate(state.jokers[:MAX_JOKERS]):
        ab = j.ability if isinstance(j.ability, dict) else {}
        # [8] invis_rounds ratio (1.0 when ready!)
        invis_f = 0.0
        if not j.hidden and j.key == "j_invisible":
            req = max(1.0, float(ab.get("extra", 2) or 2))
            invis_f = _clamp(float(ab.get("invis_rounds", 0) or 0) / req, 0.0, 2.0)

        # [9] loyalty_rem readiness (1.0 when loyalty_remaining == 0, 0.0 for non-Loyalty jokers)
        loyalty_f = 0.0
        if not j.hidden and j.key == "j_loyalty_card":
            raw_rem = ab.get("loyalty_remaining")
            ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
            every = max(1.0, float(ex.get("every", 5) or 5))
            rem_l = max(0.0, float(every if raw_rem is None else raw_rem))
            loyalty_f = _clamp(1.0 / (1.0 + rem_l), 0.0, 1.0)

        # [10] perish_rem_ratio: remaining perishable rounds / remaining blinds in run
        if j.perishable:
            if j.debuff or (j.perish_tally is not None and int(j.perish_tally) <= 0):
                pl = 0.0
            else:
                pl = float(5 if j.perish_tally is None else min(5, int(j.perish_tally)))
            perish_ratio = _clamp(pl / float(max(1, rem_blinds)), 0.0, 1.0) if rem_blinds > 0 else float(pl > 0.0)
        else:
            perish_ratio = 1.0

        # [11] scaling_rate
        scale_r = 0.0 if (j.hidden or j.debuff) else float(_JOKER_SCALING_RATE.get(j.key, 0.0))

        # [12] target_match
        t_match = _joker_target_match(j, state, prim_hand)

        # [13] sell_growth
        s_growth = 0.0
        if not j.hidden and not j.debuff and j.key == "j_egg":
            ex_e = ab.get("extra", 3)
            s_growth += (float(ex_e) if isinstance(ex_e, (int, float)) and not isinstance(ex_e, bool) else 3.0) / 5.0
        if not j.hidden and not j.debuff and j.key == "j_gift":
            s_growth += min(2.0, float(n_items) / 5.0)
        if n_gift > 0 and j.key != "j_gift":
            s_growth += min(1.0, 0.2 * float(n_gift))
        s_growth = _clamp(s_growth, 0.0, 3.0)

        out[idx, 8:14] = (invis_f, loyalty_f, perish_ratio, scale_r, t_match, s_growth)
    return out


def _patch_v4_global_feats(state: GameState, gf: np.ndarray) -> np.ndarray:
    """Apply V4 exact-physics fixes onto a copy of V2's 72-dim `global_feats`."""
    out = gf.copy()
    bh = effective_base_hands(state)
    bd = effective_base_discards(state)
    out[15] = _clamp(float(bh) / 6.0, 0.0, 4.0)
    out[16] = _clamp(float(bd) / 6.0, 0.0, 4.0)
    # Replace V2 econ with true V4 liquid cash per round (no Egg/Gift/non-cash distortion).
    out[28] = _clamp(expected_liquid_cash_per_round(state) * 0.04, -4.0, 4.0)
    # V2 slot [34] is permanently unused (0.0); populate with exact all_eternal_lockout flag.
    raw_js = max(0, int(state.joker_slots))
    out[34] = float(raw_js > 0 and len(state.jokers) >= raw_js and all(j.eternal for j in state.jokers))
    np.nan_to_num(out, copy=False, nan=0.0, posinf=4.0, neginf=-4.0)
    return out


def _rem_blinds_for_state(state: GameState) -> int:
    ante = int(state.ante)
    if ante > 8:
        return 0
    slot = next_blind_info(state)[0]
    return {"Small": 3, "Big": 2, "Boss": 1}.get(slot, 1) + 3 * max(0, 8 - ante)


def _build_v4_from_v2(state: GameState, v2: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    prim_hand = infer_primary_hand(state)[0]
    rem_blinds = _rem_blinds_for_state(state)

    gf = _patch_v4_global_feats(state, v2["global_feats"])
    deck_feats, _, _, played_ante_frac, wild_fracs = _v4_deck_summary_ex(
        state.full_deck, int(state.starting_deck_size or 52)
    )
    meta_feats, last_cons_id, skip_tag_ids = _encode_meta_feats(
        state,
        prim_hand,
        rem_blinds,
        int(v2["boss_id"]),
        v2["joker_nums"],
        deck_feats,
        played_ante_frac,
        wild_fracs,
    )
    pack_hand_feats = _encode_pack_hand_feats(state)
    joker_nums = _extend_joker_nums(state, v2["joker_nums"], prim_hand, rem_blinds)

    pad_mask = np.zeros(NUM_V4_STATE_TOKENS, dtype=np.bool_)
    pad_mask[:28] = v2["pad_mask"]
    pad_mask[28] = False  # Token #29 (meta_feats) is always valid.
    pad_mask[29] = not bool(state.hand)  # Token #30 (pack_hand_feats) active when live hand is drawn.

    return {
        "global_feats": gf,
        "deck_feats": deck_feats,
        "meta_feats": meta_feats,
        "pack_hand_feats": pack_hand_feats,
        "sim_feats": np.nan_to_num(v2["sim_feats"].copy(), nan=0.0, posinf=4.0, neginf=-4.0),
        "boss_id": v2["boss_id"],
        "owned_vouchers": v2["owned_vouchers"],
        "hand_feats": np.nan_to_num(v2["hand_feats"].copy(), nan=0.0, posinf=4.0, neginf=-4.0),
        "joker_ids": v2["joker_ids"],
        "joker_cats": v2["joker_cats"],
        "joker_nums": np.nan_to_num(joker_nums, nan=0.0, posinf=4.0, neginf=-4.0),
        "joker_sem": v2["joker_sem"],
        "cons_ids": v2["cons_ids"],
        "cons_nums": v2["cons_nums"],
        "pad_mask": pad_mask,
        "last_cons_id": last_cons_id,
        "skip_tag_ids": skip_tag_ids,
    }


def encode_v4_state(state: GameState, combat: Optional[CombatStats] = None) -> Dict[str, np.ndarray]:
    """Encode one `GameState` into V4's `L = 30` relational NumPy feature dictionary."""
    v2 = encode_owned_state(state, combat=combat)
    return _build_v4_from_v2(state, v2)


def _empty_v4_batch_np() -> Dict[str, np.ndarray]:
    return {
        "global_feats": np.zeros((0, V4_GLOBAL_DIM), dtype=np.float32),
        "deck_feats": np.zeros((0, V4_DECK_DIM), dtype=np.float32),
        "meta_feats": np.zeros((0, V4_META_DIM), dtype=np.float32),
        "pack_hand_feats": np.zeros((0, V4_PACK_HAND_DIM), dtype=np.float32),
        "sim_feats": np.zeros((0, SIM_DIM), dtype=np.float32),
        "boss_id": np.zeros((0,), dtype=np.int64),
        "owned_vouchers": np.zeros((0, NUM_VOUCHERS), dtype=np.float32),
        "hand_feats": np.zeros((0, NUM_HANDS, 6), dtype=np.float32),
        "joker_ids": np.zeros((0, MAX_JOKERS), dtype=np.int64),
        "joker_cats": np.zeros((0, MAX_JOKERS, 4), dtype=np.int64),
        "joker_nums": np.zeros((0, MAX_JOKERS, V4_JOKER_NUM_DIM), dtype=np.float32),
        "joker_sem": np.zeros((0, MAX_JOKERS, JOKER_SEM_DIM), dtype=np.float32),
        "cons_ids": np.zeros((0, MAX_CONSUMABLES), dtype=np.int64),
        "cons_nums": np.zeros((0, MAX_CONSUMABLES, 4), dtype=np.float32),
        "pad_mask": np.zeros((0, NUM_V4_STATE_TOKENS), dtype=np.bool_),
        "last_cons_id": np.zeros((0,), dtype=np.int32),
        "skip_tag_ids": np.zeros((0, 2), dtype=np.int32),
    }


def collate_v4_states(items: Sequence[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    """Collate encoded V4 state dicts into batched PyTorch tensors."""
    if not items:
        return {k: torch.from_numpy(v) for k, v in _empty_v4_batch_np().items()}
    return {k: torch.from_numpy(np.stack([it[k] for it in items], axis=0)) for k in items[0]}


def encode_v4_states_batch(
    states: Sequence[GameState],
    combats: Optional[Sequence[Optional[CombatStats]]] = None,
) -> Dict[str, torch.Tensor]:
    """Bit-exact pre-allocated batched V4 `L = 30` encoder with within-batch memoization."""
    n = len(states)
    if n == 0:
        return {k: torch.from_numpy(v) for k, v in _empty_v4_batch_np().items()}

    v2_t = encode_owned_states_batch(states, combats=combats)
    gf_all = v2_t["global_feats"].numpy()
    sim_all = v2_t["sim_feats"].numpy()
    bid_all = v2_t["boss_id"].numpy()
    hf_all = v2_t["hand_feats"].numpy()
    v2_jn = v2_t["joker_nums"].numpy()
    v2_pm = v2_t["pad_mask"].numpy()

    deck_all = np.zeros((n, V4_DECK_DIM), dtype=np.float32)
    meta_all = np.zeros((n, V4_META_DIM), dtype=np.float32)
    ph_all = np.zeros((n, V4_PACK_HAND_DIM), dtype=np.float32)
    jn_all = np.zeros((n, MAX_JOKERS, V4_JOKER_NUM_DIM), dtype=np.float32)
    jn_all[:, :, :8] = v2_jn
    pm_all = np.zeros((n, NUM_V4_STATE_TOKENS), dtype=np.bool_)
    pm_all[:, :28] = v2_pm
    lcid_all = np.zeros((n,), dtype=np.int32)
    stag_all = np.zeros((n, 2), dtype=np.int32)

    c_deck: Dict[Any, Tuple[np.ndarray, int, int, float, Tuple[float, float, float, float, float]]] = {}
    c_tags: Dict[int, np.ndarray] = {}
    c_bc: Dict[Any, Tuple[int, int, float, float, float, float, float, float]] = {}
    c_vouch: Dict[Any, Tuple[float, bool, int, bool, bool, bool, bool, bool, bool, bool]] = {}
    c_blind: Dict[Any, Tuple[str, int, float]] = {}
    c_prim: Dict[Any, str] = {}
    c_ob: Dict[Any, float] = {}
    c_hand: Dict[Any, np.ndarray] = {}
    c_tmatch: Dict[Any, float] = {}
    c_jliq: Dict[Any, float] = {}

    prev_dk_k: Any = None
    prev_dk_v: Any = None
    prev_vk: Any = None
    prev_vv: Any = None
    prev_bk: Any = None
    prev_bv: Any = None
    prev_bck: Any = None
    prev_bcv: Any = None
    prev_phk: Any = None
    prev_phv: str = "Pair"
    prev_obk: Any = None
    prev_obv: float = 0.0

    log1p, log2, log = math.log1p, math.log2, math.log
    clamp = _clamp
    prim_bit_get = _PRIM_BIT_V4.get
    scale_get = _JOKER_SCALING_RATE.get
    liq_keys = _LIQUID_ECON_KEYS_V4
    tm_deck_keys = _TARGET_MATCH_DECK_KEYS
    cons_vocab_get = CONS_VOCAB.get
    tag_idx_get = TAG_INDEX.get
    tag_id_get = TAG_ID_MAP_V4.get
    hand_id_get = HAND_ID_MAP_V4.get
    planet_hand_get = PLANET_HAND_MAP.get
    inv_cv = _INV_CONS_VOCAB_V4
    inv_nt = _INV_NUM_TAGS_V4
    inv_nh = _INV_NUM_HANDS_V4

    for row, state in enumerate(states):
        fd = state.full_deck
        fd_id = id(fd)
        start_sz = int(state.starting_deck_size or 52)
        dk_k = (fd_id, start_sz)
        if dk_k != prev_dk_k:
            dk_v = c_deck.get(dk_k)
            if dk_v is None:
                dk_v = _v4_deck_summary_ex(fd, start_sz)
                c_deck[dk_k] = dk_v
            prev_dk_k, prev_dk_v = dk_k, dk_v
        deck_vec, gold_live, deck_len, played_ante_frac, wild_fracs = prev_dk_v
        deck_all[row] = deck_vec

        v_key = (id(state.vouchers), state.deck, int(state.interest_cap or 25))
        if v_key != prev_vk:
            v_res = c_vouch.get(v_key)
            if v_res is None:
                vset = set(state.vouchers)
                hp_f = float(("v_hieroglyph" in vset) + ("v_petroglyph" in vset)) * 0.5
                has_obs = "v_observatory" in vset
                if state.deck == "b_green":
                    cap = 0
                else:
                    bcap = int(state.interest_cap or 25)
                    cap = max(bcap, 100) if "v_money_tree" in vset else (max(bcap, 50) if "v_seed_money" in vset else bcap)
                v_res = (
                    hp_f,
                    has_obs,
                    cap,
                    "v_grabber" in vset,
                    "v_nacho_tong" in vset,
                    "v_hieroglyph" in vset,
                    "v_wasteful" in vset,
                    "v_recyclomancy" in vset,
                    "v_petroglyph" in vset,
                    ("v_directors_cut" in vset) or ("v_retcon" in vset),
                )
                c_vouch[v_key] = v_res
            prev_vk, prev_vv = v_key, v_res
        hp_f, has_obs, cap, v_grab, v_nacho, v_hiero, v_waste, v_recyc, v_petro, has_v_dis = prev_vv

        jokers = state.jokers
        cons = state.consumables
        n_jokers = len(jokers)
        n_cons = len(cons)
        n_items = n_jokers + n_cons

        # Single scan over jokers to gather bitmasks, counts, sell value, appreciation, and flags.
        prim_bits = 0
        rent_cnt = deb_cnt = ttm = n_mime = n_gift = n_oops = sum_sell = 0
        live_troub = live_drunk = live_andy = 0
        has_chicot = has_j_dis = has_sellable = has_sm = has_ff = has_burg = has_par = has_midas = has_gj_ban = has_liq = False
        all_et = True
        sell_apprec = 0.0
        for j in jokers:
            if not j.eternal:
                all_et = False
                if j.can_sell:
                    has_sellable = True
            if j.rental:
                rent_cnt += 1
            if j.debuff:
                deb_cnt += 1
            sc_j = int(j.sell_cost)
            if sc_j > 0:
                sum_sell += sc_j
            if j.hidden or j.debuff:
                continue
            jk = j.key
            pb = prim_bit_get(jk)
            if pb:
                prim_bits |= pb
            if jk in liq_keys:
                has_liq = True
            if jk == "j_chicot":
                has_chicot = True
                has_j_dis = True
            elif jk == "j_luchador" or jk == "j_mr_bones":
                has_j_dis = True
            elif jk == "j_smeared":
                has_sm = True
            elif jk == "j_four_fingers":
                has_ff = True
            elif jk == "j_to_the_moon":
                ttm += 1
            elif jk == "j_mime":
                n_mime += 1
            elif jk == "j_burglar":
                has_burg = True
            elif jk == "j_pareidolia":
                has_par = True
            elif jk == "j_midas_mask":
                has_midas = True
            elif jk == "j_green_joker" or jk == "j_banner":
                has_gj_ban = True
            elif jk == "j_oops":
                n_oops += 1
            elif jk == "j_troubadour":
                live_troub += 1
            elif jk == "j_drunkard":
                live_drunk += 1
            elif jk == "j_merry_andy":
                live_andy += 1
            elif jk == "j_egg":
                ab_e = j.ability if isinstance(j.ability, dict) else {}
                ex_e = ab_e.get("extra", 3)
                val_e = float(ex_e) if isinstance(ex_e, (int, float)) and not isinstance(ex_e, bool) else 3.0
                if val_e > 0.0:
                    sell_apprec += val_e
            elif jk == "j_gift":
                n_gift += 1
                sell_apprec += float(n_items)

        ante = int(state.ante)
        stake = int(state.stake)
        b_obj = state.blind
        bc_raw = state.blind_choices
        bc_id = id(bc_raw) if bc_raw else 0
        b_key = (state.state_name, ante, stake, state.deck, state.blind_on_deck, id(b_obj), bc_id, has_chicot)
        if b_key != prev_bk:
            b_res = c_blind.get(b_key)
            if b_res is None:
                slot_b, _, boss_key, _, _ = next_blind_info(state)
                rem_b = 0 if ante > 8 else ({"Small": 3, "Big": 2, "Boss": 1}.get(slot_b, 1) + 3 * max(0, 8 - ante))
                if slot_b == "Small":
                    bcash = 0.0 if stake >= 2 else 3.0
                elif slot_b == "Big":
                    bcash = 4.0
                else:
                    bcash = float(
                        BLINDS.get(boss_key, {}).get("dollars", 5) or (8 if boss_key.startswith("bl_final_") else 5)
                    )
                b_res = (slot_b, rem_b, bcash)
                c_blind[b_key] = b_res
            prev_bk, prev_bv = b_key, b_res
        slot, rem_blinds, base_cash = prev_bv

        h_id = id(state.hands)
        hand_sz = int(state.hand_size or 8)
        bl_pk = (
            (b_obj.key, b_obj.name, str((b_obj.debuff or {}).get("suit") or ""))
            if (b_obj.key and b_obj.boss and not b_obj.disabled)
            else None
        )
        ph_k = (fd_id, h_id, prim_bits, state.deck, ante <= 3, hand_sz, bl_pk)
        if ph_k != prev_phk:
            ph_v = c_prim.get(ph_k)
            if ph_v is None:
                ph_v = infer_primary_hand(state)[0]
                c_prim[ph_k] = ph_v
            prev_phk, prev_phv = ph_k, ph_v
        prim_hand = prev_phv

        ob_k = (h_id, prim_hand)
        if ob_k != prev_obk:
            ob_v = c_ob.get(ob_k)
            if ob_v is None:
                ob_v = _obelisk_headroom(state, prim_hand)
                c_ob[ob_k] = ob_v
            prev_obk, prev_obv = ob_k, ob_v
        ob_hr = prev_obv

        # Exact effective_base_hands & effective_base_discards matching physics.py
        raw_bh = int(state.base_hands or 0)
        if raw_bh > 0:
            bh = raw_bh
        else:
            bh = max(
                1,
                4
                + int(state.deck == "b_blue")
                - int(state.deck == "b_black")
                + int(v_grab)
                + int(v_nacho)
                - int(v_hiero)
                - live_troub,
            )
        raw_bd = int(state.base_discards or 0)
        if raw_bd > 0:
            bd = raw_bd
        elif v_petro or raw_bh > 0:
            bd = 0
        else:
            bd = max(
                0,
                (2 if stake >= 5 else 3)
                + int(state.deck == "b_red")
                + int(v_waste)
                + int(v_recyc)
                + live_drunk
                + 3 * live_andy,
            )

        # Exact expected_liquid_cash_per_round (hands_saved=0.0) reusing gold_live/deck_len/cap/base_cash!
        money = int(state.money)
        rent_cost = 3.0 * float(rent_cnt)
        eff_m = money - int(rent_cost)
        if state.deck == "b_green" or cap <= 0 or eff_m < 5:
            interest = 0.0
        else:
            interest = float(min(cap // 5, eff_m // 5) * max(1 + ttm, int(state.interest_amount or 1)))
        joker_liq_sum = 0.0
        if has_liq:
            prob_m = max(float(state.probabilities_normal or 1.0), float(2 ** n_oops))
            for j in jokers:
                if j.hidden or j.debuff:
                    continue
                jk = j.key
                if jk not in liq_keys:
                    continue
                if jk == "j_golden":
                    joker_liq_sum += 4.0
                elif jk == "j_matador":
                    if slot == "Boss":
                        joker_liq_sum += 1.5
                elif jk == "j_trading":
                    if not has_burg and bd > 0:
                        joker_liq_sum += 3.0
                elif jk == "j_mail":
                    if not has_burg and bd > 0:
                        joker_liq_sum += 2.8 if has_gj_ban else 5.5
                elif jk == "j_delayed_grat":
                    if not has_burg and bd > 0:
                        joker_liq_sum += 2.0 * float(bd) * (
                            0.35 if prim_hand in ("Flush", "Straight", "Full House") else 0.65
                        )
                elif jk == "j_cloud_9":
                    lk = ("c9", fd_id)
                    lv = c_jliq.get(lk)
                    if lv is None:
                        lv = expected_joker_liquid_cash(j, state, slot=slot)
                        c_jliq[lk] = lv
                    joker_liq_sum += lv
                elif jk == "j_rough_gem":
                    lk = ("rg", fd_id)
                    lv = c_jliq.get(lk)
                    if lv is None:
                        lv = expected_joker_liquid_cash(j, state, slot=slot)
                        c_jliq[lk] = lv
                    joker_liq_sum += lv
                elif jk == "j_satellite":
                    lk = ("sat", h_id)
                    lv = c_jliq.get(lk)
                    if lv is None:
                        lv = expected_joker_liquid_cash(j, state, slot=slot)
                        c_jliq[lk] = lv
                    joker_liq_sum += lv
                elif jk == "j_ticket":
                    lk = ("tk", fd_id, has_midas)
                    lv = c_jliq.get(lk)
                    if lv is None:
                        lv = expected_joker_liquid_cash(j, state, slot=slot)
                        c_jliq[lk] = lv
                    joker_liq_sum += lv
                elif jk == "j_faceless":
                    lk = ("fl", fd_id, has_burg, bd <= 0, has_par)
                    lv = c_jliq.get(lk)
                    if lv is None:
                        lv = expected_joker_liquid_cash(j, state, slot=slot)
                        c_jliq[lk] = lv
                    joker_liq_sum += lv
                elif jk == "j_business" or jk == "j_reserved_parking":
                    lk = (jk, fd_id, has_par, prob_m)
                    lv = c_jliq.get(lk)
                    if lv is None:
                        lv = expected_joker_liquid_cash(j, state, slot=slot)
                        c_jliq[lk] = lv
                    joker_liq_sum += lv
                elif jk == "j_todo_list":
                    lk = ("td", prim_hand, state.get_todo_hand())
                    lv = c_jliq.get(lk)
                    if lv is None:
                        lv = expected_joker_liquid_cash(j, state, slot=slot)
                        c_jliq[lk] = lv
                    joker_liq_sum += lv
                else:
                    joker_liq_sum += expected_joker_liquid_cash(j, state, slot=slot)
        joker_liquid = min(25.0, joker_liq_sum)
        gold_cash = (
            3.0 * gold_live * min(1.0, float(hand_sz) / max(1, deck_len)) * 0.75 * (1 + n_mime)
            if gold_live > 0
            else 0.0
        )
        liquid_cash = float(base_cash + interest + joker_liquid + gold_cash + 0.0 - rent_cost)

        raw_js = max(0, int(state.joker_slots))
        all_et_lock = float(raw_js > 0 and n_jokers >= raw_js and all_et)

        # Patch global_feats row in-place.
        gf_row = gf_all[row]
        gf_row[15] = clamp(float(bh) / 6.0, 0.0, 4.0)
        gf_row[16] = clamp(float(bd) / 6.0, 0.0, 4.0)
        gf_row[28] = clamp(liquid_cash * 0.04, -4.0, 4.0)
        gf_row[34] = all_et_lock

        # Encode Token #29 (meta_feats, last_cons_id, skip_tag_ids) directly into pre-allocated rows.
        meta_row = meta_all[row]
        if state.tags:
            t_id = id(state.tags)
            t_arr = c_tags.get(t_id)
            if t_arr is None:
                t_arr = np.zeros(25, dtype=np.float32)
                for tk in state.tags:
                    ti = tag_idx_get(tk)
                    if ti is not None and ti < 24:
                        t_arr[ti] = 1.0
                t_arr[24] = clamp(state.tags.count("tag_double") / 4.0, 0.0, 4.0)
                c_tags[t_id] = t_arr
            meta_row[:25] = t_arr

        ltp = str(state.last_tarot_planet or "")
        last_cid = cons_vocab_get(ltp, 0) if ltp and ltp != "c_fool" else 0
        lcid_all[row] = last_cid
        meta_row[25] = float(last_cid) * inv_cv
        meta_row[26] = clamp(max(1, int(state.ecto_minus or 1)) / 5.0, 0.0, 3.0)

        targets = state.targets if isinstance(state.targets, dict) else None
        orb_tgt = targets.get("orbital_hand") if targets is not None else None
        bc_k = (bc_id, orb_tgt)
        if bc_k != prev_bck:
            bc_v = c_bc.get(bc_k)
            if bc_v is None:
                bc = bc_raw or {}
                sm_e = bc.get("Small") if isinstance(bc.get("Small"), dict) else {}
                bg_e = bc.get("Big") if isinstance(bc.get("Big"), dict) else {}
                sm_active = bool(sm_e) and str(sm_e.get("state") or "") not in ("Defeated", "Skipped")
                bg_active = bool(bg_e) and str(bg_e.get("state") or "") not in ("Defeated", "Skipped")
                sm_tk = str(sm_e.get("tag_key") or sm_e.get("tag") or "") if sm_active else ""
                bg_tk = str(bg_e.get("tag_key") or bg_e.get("tag") or "") if bg_active else ""
                sm_tid = tag_id_get(sm_tk, 0)
                bg_tid = tag_id_get(bg_tk, 0)
                orb_h = ""
                if sm_active and sm_tk == "tag_orbital":
                    orb_h = str(sm_e.get("orbital_hand") or orb_tgt or "")
                elif bg_active and bg_tk == "tag_orbital":
                    orb_h = str(bg_e.get("orbital_hand") or orb_tgt or "")
                elif (sm_active and sm_e.get("orbital_hand")) or (bg_active and bg_e.get("orbital_hand")):
                    orb_h = str(
                        (sm_e.get("orbital_hand") if sm_active else "")
                        or (bg_e.get("orbital_hand") if bg_active else "")
                        or ""
                    )
                orb_hid = hand_id_get(orb_h, 0)
                bc_v = (
                    sm_tid,
                    bg_tid,
                    float(sm_tid) * inv_nt,
                    float(bg_tid) * inv_nt,
                    float(orb_hid) * inv_nh,
                    float(sm_tid > 0),
                    float(bg_tid > 0),
                    float(orb_hid > 0),
                )
                c_bc[bc_k] = bc_v
            prev_bck, prev_bcv = bc_k, bc_v
        sm_tid, bg_tid, m27, m28, m29, m42, m43, m44 = prev_bcv
        stag_all[row, 0] = sm_tid
        stag_all[row, 1] = bg_tid

        pn = max(0.25, float(state.probabilities_normal or 1.0))
        obs_f = obs_xm_f = 0.0
        if has_obs and cons:
            obs_cnt = sum(1 for c in cons if c.set == "Planet" and planet_hand_get(c.key) == prim_hand)
            if obs_cnt > 0:
                obs_f = clamp(obs_cnt * 0.25, 0.0, 4.0)
                obs_xm_f = clamp(log(max(1.0, float(1.5 ** obs_cnt))) / 3.0, 0.0, 4.0)

        headroom = clamp(max(0, cap - eff_m) / float(cap), 0.0, 2.0) if cap > 0 else 0.0
        exp1_cnt = exp2_cnt = 0
        tot_lxm = exp2_lxm = net_scale = xm_scale = 0.0
        v2_jn_row = v2_jn[row]
        for idx_m, jm in enumerate(jokers):
            if jm.hidden or jm.debuff:
                continue
            jmk = jm.key
            if jm.perishable:
                pl_i = 0 if (jm.perish_tally is not None and int(jm.perish_tally) <= 0) else (5 if jm.perish_tally is None else min(5, int(jm.perish_tally)))
                is_eff = (ante > 8) or (rem_blinds > pl_i)
                is_exp1 = is_eff and pl_i <= 1
                is_exp2 = is_eff and pl_i <= 2
                if is_exp1:
                    exp1_cnt += 1
                if is_exp2:
                    exp2_cnt += 1
                per_r_m = clamp(float(pl_i) / float(max(1, rem_blinds)), 0.0, 1.0) if rem_blinds > 0 else float(pl_i > 0)
            else:
                is_exp2 = False
                per_r_m = 1.0
            lx_m = float(v2_jn_row[idx_m, 2]) if idx_m < MAX_JOKERS else (log(max(1.0, joker_live_scalars(jm, state, prim_hand)[2])) / 3.0)
            if lx_m > 0.0:
                tot_lxm += lx_m
                if is_exp2:
                    exp2_lxm += lx_m
            sr_m = float(scale_get(jmk, 0.0))
            if sr_m != 0.0:
                sr_mw = sr_m * per_r_m
                net_scale += sr_mw
                if jmk in _XMULT_SCALING_KEYS:
                    xm_scale += sr_mw

        bid_r = int(bid_all[row])
        bid_c = bid_r if (0 <= bid_r < BLIND_VOCAB_SIZE) else 0
        bm_r = _BOSS_MECH_BY_ID[bid_c]
        meta_row[27:64] = (
            m27,
            m28,
            m29,
            clamp(log2(pn) / 4.0, -2.0, 4.0),
            clamp(-float(int(state.bankrupt_at or 0)) / 20.0, 0.0, 4.0),
            clamp(log1p(max(0, int(state.jokers_purchased or 0))) * 0.25, 0.0, 4.0),
            clamp(log1p(max(0, int(state.total_hands_played or 0))) * 0.25, 0.0, 4.0),
            ob_hr,
            clamp(max(0, n_jokers - MAX_JOKERS) * 0.25, 0.0, 4.0),
            clamp(max(0, n_cons - MAX_CONSUMABLES) * 0.25, 0.0, 4.0),
            all_et_lock,
            hp_f,
            obs_f,
            headroom,
            float(last_cid > 0),
            m42,
            m43,
            m44,
            clamp(sell_apprec * 0.1, 0.0, 4.0),
            clamp(min(50, sum_sell) / 50.0, 0.0, 1.0),
            obs_xm_f,
            clamp(float(exp1_cnt) * 0.2, 0.0, 2.0),
            clamp(float(exp2_cnt) * 0.2, 0.0, 2.0),
            clamp(exp2_lxm / tot_lxm, 0.0, 1.0) if tot_lxm > 1e-6 else 0.0,
            clamp(float(deb_cnt) / float(max(1, raw_js)), 0.0, 2.0),
            clamp(3.0 * float(rent_cnt) / max(5.0, float(money)), 0.0, 2.0) * 0.5,
            clamp(net_scale / 1.5, -2.0, 2.0),
            clamp(xm_scale, 0.0, 3.0),
            float(has_sellable),
            float(has_j_dis or has_v_dis),
            float(bm_r[0]),
            float(bm_r[1]),
            float(bm_r[2]),
            float(bm_r[3]),
            float(bm_r[4]),
            float(bm_r[5]),
            _boss_pred_deck_debuff_frac(bid_c, deck_vec, played_ante_frac, wild_fracs, has_sm, has_par, has_sellable),
        )

        # Token #30 (pack_hand_feats) cached by `(id(state.hand), has_sm, has_ff)`.
        if state.hand:
            hc_k = (id(state.hand), has_sm, has_ff)
            hc_v = c_hand.get(hc_k)
            if hc_v is None:
                hc_v = _encode_pack_hand_feats(state)
                c_hand[hc_k] = hc_v
            ph_all[row] = hc_v
        else:
            pm_all[row, 29] = True

        # Extend joker_nums[:, 8:14] directly into pre-allocated buffer.
        if n_jokers:
            jn_row = jn_all[row]
            gift_other = min(1.0, 0.2 * float(n_gift)) if n_gift > 0 else 0.0
            gift_self = min(2.0, float(n_items) / 5.0)
            for idx in range(min(n_jokers, MAX_JOKERS)):
                j = jokers[idx]
                jk = j.key
                hid_or_deb = j.hidden or j.debuff
                ab = j.ability if isinstance(j.ability, dict) else {}

                invis_f = 0.0
                if not j.hidden and jk == "j_invisible":
                    req = max(1.0, float(ab.get("extra", 2) or 2))
                    invis_f = clamp(float(ab.get("invis_rounds", 0) or 0) / req, 0.0, 2.0)

                loyalty_f = 0.0
                if not j.hidden and jk == "j_loyalty_card":
                    raw_rem = ab.get("loyalty_remaining")
                    ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
                    every = max(1.0, float(ex.get("every", 5) or 5))
                    rem_l = max(0.0, float(every if raw_rem is None else raw_rem))
                    loyalty_f = clamp(1.0 / (1.0 + rem_l), 0.0, 1.0)

                if j.perishable:
                    if j.debuff or (j.perish_tally is not None and int(j.perish_tally) <= 0):
                        pl = 0.0
                    else:
                        pl = float(5 if j.perish_tally is None else min(5, int(j.perish_tally)))
                    perish_ratio = (
                        clamp(pl / float(max(1, rem_blinds)), 0.0, 1.0) if rem_blinds > 0 else float(pl > 0.0)
                    )
                else:
                    perish_ratio = 1.0

                scale_r = 0.0 if hid_or_deb else float(scale_get(jk, 0.0))

                t_match = 0.0
                if not hid_or_deb:
                    if jk == "j_todo_list":
                        td = str(state.get_todo_hand() or "")
                        if td:
                            t_match = 1.0 if td == prim_hand else (0.5 if td in ("High Card", "Pair", "Two Pair") else 0.1)
                    elif jk in tm_deck_keys and targets is not None:
                        if jk == "j_idol":
                            tval: Any = (targets.get("idol_rank"), targets.get("idol_suit"))
                        elif jk == "j_mail":
                            tval = (targets.get("mail_rank_id"), targets.get("mail_rank"))
                        elif jk == "j_ancient":
                            tval = targets.get("ancient_suit")
                        else:
                            tval = targets.get("castle_suit")
                        tmk = (jk, fd_id, has_sm, tval)
                        tmv = c_tmatch.get(tmk)
                        if tmv is None:
                            tmv = _joker_target_match(j, state, prim_hand)
                            c_tmatch[tmk] = tmv
                        t_match = tmv

                s_growth = 0.0
                if not hid_or_deb:
                    if jk == "j_egg":
                        ex_e = ab.get("extra", 3)
                        s_growth += (
                            float(ex_e) if isinstance(ex_e, (int, float)) and not isinstance(ex_e, bool) else 3.0
                        ) / 5.0
                    elif jk == "j_gift":
                        s_growth += gift_self
                if gift_other > 0.0 and jk != "j_gift":
                    s_growth += gift_other
                s_growth = clamp(s_growth, 0.0, 3.0)

                jn_row[idx, 8:14] = (invis_f, loyalty_f, perish_ratio, scale_r, t_match, s_growth)

    np.nan_to_num(gf_all, copy=False, nan=0.0, posinf=4.0, neginf=-4.0)
    np.nan_to_num(sim_all, copy=False, nan=0.0, posinf=4.0, neginf=-4.0)
    np.nan_to_num(hf_all, copy=False, nan=0.0, posinf=4.0, neginf=-4.0)
    np.nan_to_num(jn_all, copy=False, nan=0.0, posinf=4.0, neginf=-4.0)

    return {
        "global_feats": v2_t["global_feats"],
        "deck_feats": torch.from_numpy(deck_all),
        "meta_feats": torch.from_numpy(meta_all),
        "pack_hand_feats": torch.from_numpy(ph_all),
        "sim_feats": v2_t["sim_feats"],
        "boss_id": v2_t["boss_id"],
        "owned_vouchers": v2_t["owned_vouchers"],
        "hand_feats": v2_t["hand_feats"],
        "joker_ids": v2_t["joker_ids"],
        "joker_cats": v2_t["joker_cats"],
        "joker_nums": torch.from_numpy(jn_all),
        "joker_sem": v2_t["joker_sem"],
        "cons_ids": v2_t["cons_ids"],
        "cons_nums": v2_t["cons_nums"],
        "pad_mask": torch.from_numpy(pm_all),
        "last_cons_id": torch.from_numpy(lcid_all),
        "skip_tag_ids": torch.from_numpy(stag_all),
    }


def upgrade_v4_npz_to_v41(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Deterministically upgrade a V4.0 `.npz` dict (`meta=48, dec_ctx=24, act_nums=28`) to V4.1 (`64, 32, 42`).

    No-op (shallow dict copy) when all present arrays already match V4.1 dimensions.
    Vectorized & chunked so 250k rows complete in ~1-2s with low peak memory and zero NaN/Inf.
    """
    out: Dict[str, np.ndarray] = dict(data)
    mf_in = data.get("meta_feats")
    dc_in = data.get("dec_ctx")
    an_in = data.get("act_nums")

    need_mf = mf_in is not None and mf_in.ndim == 2 and mf_in.shape[1] == 48
    need_dc = dc_in is not None and dc_in.ndim == 2 and dc_in.shape[1] == 24
    need_an = an_in is not None and an_in.ndim == 3 and an_in.shape[2] == 28
    if not (need_mf or need_dc or need_an):
        return out

    if mf_in is not None:
        n = int(mf_in.shape[0])
    elif dc_in is not None:
        n = int(dc_in.shape[0])
    else:
        assert an_in is not None
        n = int(an_in.shape[0])

    if n == 0:
        if need_mf and mf_in is not None:
            out["meta_feats"] = np.zeros((0, V4_META_DIM), dtype=mf_in.dtype)
        if need_dc and dc_in is not None:
            out["dec_ctx"] = np.zeros((0, 32), dtype=dc_in.dtype)
        if need_an and an_in is not None:
            out["act_nums"] = np.zeros((0, an_in.shape[1], 42), dtype=an_in.dtype)
        return out

    gf = np.asarray(data["global_feats"], dtype=np.float32)

    # 1. Upgrade `meta_feats`: (N, 48) -> (N, 64)
    if need_mf and mf_in is not None:
        df = np.asarray(data["deck_feats"], dtype=np.float32)
        bid = np.clip(np.asarray(data["boss_id"], dtype=np.int64), 0, BLIND_VOCAB_SIZE - 1)
        ov = np.asarray(data["owned_vouchers"], dtype=np.float32)
        ji = np.clip(np.asarray(data["joker_ids"], dtype=np.int64), 0, JOKER_VOCAB_SIZE - 1)
        jc = np.asarray(data["joker_cats"], dtype=np.int64)
        jn = np.asarray(data["joker_nums"], dtype=np.float32)
        js = np.asarray(data["joker_sem"], dtype=np.float32)
        pm = np.asarray(data["pad_mask"], dtype=np.bool_)

        mf_new = np.zeros((n, V4_META_DIM), dtype=np.float32)
        mf_new[:, :48] = np.asarray(mf_in, dtype=np.float32)

        j_valid = ~pm[:, 16:24]
        j_live = j_valid & (jc[:, :, 3] == 1) & (jn[:, :, 7] < 0.5)
        eff_perish = j_live & ((jc[:, :, 2] & 2) != 0)
        pl_int = np.rint(jn[:, :, 4] * 5.0)
        exp_1 = eff_perish & (pl_int <= 1.0)
        exp_2 = eff_perish & (pl_int <= 2.0)

        mf_new[:, 48] = np.clip(exp_1.sum(axis=1, dtype=np.float32) * 0.2, 0.0, 2.0)
        mf_new[:, 49] = np.clip(exp_2.sum(axis=1, dtype=np.float32) * 0.2, 0.0, 2.0)

        lxm = np.where(j_live, np.maximum(0.0, jn[:, :, 2]), 0.0)
        tot_lxm = lxm.sum(axis=1)
        exp2_lxm = np.where(exp_2, lxm, 0.0).sum(axis=1)
        mf_new[:, 50] = np.where(tot_lxm > 1e-6, np.clip(exp2_lxm / np.maximum(tot_lxm, 1e-6), 0.0, 1.0), 0.0)

        deb_cnt = gf[:, 42] * 5.0
        raw_js = np.maximum(1.0, np.rint(gf[:, 38] * 8.0))
        mf_new[:, 51] = np.clip(deb_cnt / raw_js, 0.0, 2.0)

        rent_cnt = gf[:, 29] * 5.0
        money = np.sign(gf[:, 24]) * np.expm1(np.abs(gf[:, 24]) * 5.0)
        mf_new[:, 52] = np.clip(3.0 * rent_cnt / np.maximum(5.0, money), 0.0, 2.0) * 0.5

        sr_w = np.where(j_live, jn[:, :, 11] * jn[:, :, 10], 0.0)
        mf_new[:, 53] = np.clip(sr_w.sum(axis=1) / 1.5, -2.0, 2.0)
        is_xm_sc = j_live & (js[:, :, 2] > 0.5) & (jn[:, :, 11] > 0.0)
        mf_new[:, 54] = np.clip(np.where(is_xm_sc, sr_w, 0.0).sum(axis=1), 0.0, 3.0)

        has_sellable = (j_valid & (jn[:, :, 5] < 0.5)).any(axis=1) | ((gf[:, 36] - gf[:, 39]) > 1e-4)
        mf_new[:, 55] = has_sellable.astype(np.float32)

        has_j_dis = (j_live & ((ji == _JID_CHICOT) | (ji == _JID_LUCHADOR) | (ji == _JID_MR_BONES))).any(axis=1)
        has_v_dis = np.zeros(n, dtype=np.bool_)
        if _VID_DIRECTORS_CUT >= 0:
            has_v_dis |= ov[:, _VID_DIRECTORS_CUT] > 0.5
        if _VID_RETCON >= 0:
            has_v_dis |= ov[:, _VID_RETCON] > 0.5
        mf_new[:, 56] = (has_j_dis | has_v_dis).astype(np.float32)

        mf_new[:, 57:63] = _BOSS_MECH_BY_ID[bid]

        has_par = (j_live & (ji == _JID_PAREIDOLIA)).any(axis=1)
        has_sm = (j_live & (ji == _JID_SMEARED)).any(axis=1)
        has_deck = df[:, 0] > 0.0
        pred = np.zeros(n, dtype=np.float32)
        pred = np.where(
            (bid == _BID_PLANT) & has_deck,
            np.where(has_par, np.clip(1.0 - df[:, 10], 0.0, 1.0), df[:, 20]),
            pred,
        )
        pred = np.where(
            (bid == _BID_GOAD) & has_deck,
            np.where(has_sm, np.minimum(1.0, df[:, 2] + df[:, 4] + 0.5 * df[:, 11]), np.minimum(1.0, df[:, 2] + 0.75 * df[:, 11])),
            pred,
        )
        pred = np.where(
            (bid == _BID_HEAD) & has_deck,
            np.where(has_sm, np.minimum(1.0, df[:, 3] + df[:, 5] + 0.5 * df[:, 11]), np.minimum(1.0, df[:, 3] + 0.75 * df[:, 11])),
            pred,
        )
        pred = np.where(
            (bid == _BID_CLUB) & has_deck,
            np.where(has_sm, np.minimum(1.0, df[:, 2] + df[:, 4] + 0.5 * df[:, 11]), np.minimum(1.0, df[:, 4] + 0.75 * df[:, 11])),
            pred,
        )
        pred = np.where(
            (bid == _BID_WINDOW) & has_deck,
            np.where(has_sm, np.minimum(1.0, df[:, 3] + df[:, 5] + 0.5 * df[:, 11]), np.minimum(1.0, df[:, 5] + 0.75 * df[:, 11])),
            pred,
        )
        pred = np.where((bid == _BID_PILLAR) & has_deck, df[:, 27], pred)
        pred = np.where(bid == _BID_LEAF, 1.0 - mf_new[:, 55], pred)
        mf_new[:, 63] = np.clip(pred, 0.0, 1.0)
        np.nan_to_num(mf_new, copy=False, nan=0.0, posinf=4.0, neginf=-4.0)
        out["meta_feats"] = mf_new.astype(mf_in.dtype, copy=False)

    # 2. Upgrade `dec_ctx`: (N, 24) -> (N, 32)
    if need_dc and dc_in is not None:
        sf = np.asarray(data["sim_feats"], dtype=np.float32)
        dc_new = np.zeros((n, 32), dtype=np.float32)
        dc_new[:, :24] = np.asarray(dc_in, dtype=np.float32)
        has_sim = (
            np.asarray(data["has_sim_feats"], dtype=np.bool_)
            if "has_sim_feats" in data
            else (dc_new[:, 12] > 0.5)
        )
        ante_frac = np.clip(gf[:, 18], 0.0, 1.0)
        dc_new[:, 24:31] = np.where(has_sim[:, None], sf[:, 2:9], 0.0)
        dc_new[:, 31] = np.where(has_sim, np.clip(np.maximum(0.0, 1.0 - sf[:, 6]) * ante_frac, 0.0, 4.0), 0.0)
        np.nan_to_num(dc_new, copy=False, nan=0.0, posinf=4.0, neginf=-4.0)
        out["dec_ctx"] = dc_new.astype(dc_in.dtype, copy=False)

    # 3. Upgrade `act_nums`: (N, A, 28) -> (N, A, 42) in cache-friendly chunks
    if need_an and an_in is not None:
        ai_all = data["act_ints"]
        jn_all_in = data["joker_nums"]
        jc_all_in = data["joker_cats"]
        ji_all_in = data["joker_ids"]
        mf_src = out.get("meta_feats", mf_in)
        A = int(an_in.shape[1])
        an_out = np.empty((n, A, 42), dtype=an_in.dtype)

        chunk = 32768
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            m = e - s
            an_c = np.asarray(an_in[s:e], dtype=np.float32)
            ai_c = np.asarray(ai_all[s:e], dtype=np.int32)
            jn_c = np.asarray(jn_all_in[s:e], dtype=np.float32)
            jc_c = np.asarray(jc_all_in[s:e], dtype=np.int32)
            ji_c = np.clip(np.asarray(ji_all_in[s:e], dtype=np.int32), 0, JOKER_VOCAB_SIZE - 1)
            gf_c = gf[s:e]

            at = ai_c[:, :, 0]
            jid = np.clip(ai_c[:, :, 1], 0, JOKER_VOCAB_SIZE - 1)
            stk = ai_c[:, :, 4]
            cid = ai_c[:, :, 5]
            tid = np.clip(ai_c[:, :, 8], 0, NUM_TAGS)
            vj_idx = ai_c[:, :, 12]

            is_buy = (at == 3) | ((at == 13) & (jid > 0))
            is_sell = at == 12
            is_swap = at == 4
            has_vic = is_swap & (vj_idx >= 1) & (vj_idx <= MAX_JOKERS)
            has_sell_v = is_sell & (vj_idx >= 1) & (vj_idx <= MAX_JOKERS)
            is_j_act = (jid > 0) | has_sell_v

            row_idx = np.arange(m, dtype=np.int32)[:, None]
            v_slot = np.clip(vj_idx - 1, 0, MAX_JOKERS - 1)
            v_jc_log = jn_c[row_idx, v_slot, 0]
            v_jm_log = jn_c[row_idx, v_slot, 1]
            v_jxm_log = jn_c[row_idx, v_slot, 2]
            v_pl_f = jn_c[row_idx, v_slot, 4]
            v_rt = jn_c[row_idx, v_slot, 6]
            v_deb = jn_c[row_idx, v_slot, 7]
            v_sr = jn_c[row_idx, v_slot, 11]
            v_stk = jc_c[row_idx, v_slot, 2]

            # Exact victim econ per slot from sell_joker slot when present, else static lookup zeroed when debuffed.
            sell_econ_by_slot = _JOKER_STATIC_ECON_BY_ID[ji_c] * (jn_c[:, :, 7] < 0.5).astype(np.float32)
            sr_rows, sr_acts = np.nonzero(has_sell_v)
            if sr_rows.size > 0:
                sell_econ_by_slot[sr_rows, vj_idx[sr_rows, sr_acts] - 1] = an_c[sr_rows, sr_acts, 26]
            v_econ = sell_econ_by_slot[row_idx, v_slot]

            ante_c = np.rint(gf_c[:, 18] * 8.0).astype(np.int32)
            slot_rem = np.where(gf_c[:, 20] > 0.5, 3, np.where(gf_c[:, 21] > 0.5, 2, 1))
            rem_b = np.where(ante_c > 8, 0, slot_rem + 3 * np.maximum(0, 8 - ante_c))

            ext = np.zeros((m, A, 14), dtype=np.float32)
            stk_deb = (stk & 8) != 0
            # [28] act_debuff
            ext[:, :, 0] = np.where(is_j_act, stk_deb.astype(np.float32), 0.0)
            # [29] act_perish_ratio
            ext[:, :, 1] = np.where(
                has_sell_v,
                np.where(v_deb > 0.5, 0.0, v_pl_f),
                np.where(is_j_act, np.where(stk_deb, 0.0, 1.0), 0.0),
            )
            # [30] act_eff_perish
            ext[:, :, 2] = np.where(
                has_sell_v,
                (((v_stk & 2) != 0) & ((v_stk & 8) == 0)).astype(np.float32),
                np.where(
                    is_j_act,
                    ((an_c[:, :, 12] > 0.5) & (~stk_deb) & ((ante_c[:, None] > 8) | (rem_b[:, None] > 5))).astype(
                        np.float32
                    ),
                    0.0,
                ),
            )
            # [31..33] swap_joker victim status
            ext[:, :, 3] = np.where(has_vic, v_deb, 0.0)
            ext[:, :, 4] = np.where(has_vic, v_rt, 0.0)
            ext[:, :, 5] = np.where(has_vic, np.where(v_deb > 0.5, 0.0, v_pl_f), 0.0)
            # [34..38] signed net deltas
            rt_in = an_c[:, :, 13]
            jc_in = an_c[:, :, 14]
            jm_in = an_c[:, :, 15]
            jxm_in = an_c[:, :, 16]
            ec_in = an_c[:, :, 26]
            ext[:, :, 6] = np.where(is_buy, rt_in, np.where(is_sell, -rt_in, np.where(is_swap, rt_in - np.where(has_vic, v_rt, 0.0), 0.0)))
            ext[:, :, 7] = np.where(is_buy, jc_in, np.where(is_sell, -jc_in, np.where(is_swap, jc_in - np.where(has_vic, v_jc_log, 0.0), 0.0)))
            ext[:, :, 8] = np.where(is_buy, jm_in, np.where(is_sell, -jm_in, np.where(is_swap, jm_in - np.where(has_vic, v_jm_log, 0.0), 0.0)))
            ext[:, :, 9] = np.where(is_buy, jxm_in, np.where(is_sell, -jxm_in, np.where(is_swap, jxm_in - np.where(has_vic, v_jxm_log, 0.0), 0.0)))
            ext[:, :, 10] = np.where(is_buy, ec_in, np.where(is_sell, -ec_in, np.where(is_swap, ec_in - np.where(has_vic, v_econ, 0.0), 0.0)))
            # [39] is_swap_cons
            ext[:, :, 11] = (is_swap & (cid > 0)).astype(np.float32)
            # [40] act_scale_r
            in_sr = np.where(~stk_deb, _JOKER_SCALE_BY_ID[jid], 0.0)
            ext[:, :, 12] = np.clip(
                np.where(is_buy, in_sr, np.where(is_sell, -in_sr, np.where(is_swap, in_sr - np.where(has_vic, v_sr, 0.0), 0.0))),
                -2.0,
                2.0,
            )
            # [41] skip_tag_delayed_val
            n_double = (
                np.rint(np.asarray(mf_src[s:e, 24], dtype=np.float32) * 4.0)
                if mf_src is not None
                else np.zeros(m, dtype=np.float32)
            )
            mult_d = np.minimum(3.0, 1.0 + np.maximum(0.0, n_double))
            perish_save = 0.25 * np.minimum(1.0, np.maximum(0.0, gf_c[:, 40]))
            tag_base = _SKIP_TAG_VAL_BY_ID[tid]
            ext[:, :, 13] = np.where(
                at == 16,
                np.clip(tag_base * mult_d[:, None] + perish_save[:, None], 0.0, 4.0),
                0.0,
            )

            np.nan_to_num(ext, copy=False, nan=0.0, posinf=5.0, neginf=-5.0)
            an_out[s:e, :, :28] = an_in[s:e]
            an_out[s:e, :, 28:42] = ext.astype(an_in.dtype, copy=False)

        out["act_nums"] = an_out

    return out
