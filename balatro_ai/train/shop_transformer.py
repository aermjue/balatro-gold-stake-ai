"""Gated-Transformer Attention Synergy Network & Free-Action Tokenizer for Shop RL.

Adapted from `shijc25/balatrobot/modeling/generic_shop_model.py` (`GatedTransformerLayer` +
`GatedTransformerEncoder` + per-entity action heads + CLS value head) and upgraded for full
Gold Stake `GameState` with strictly game-rule-only legal masking (zero heuristic bans).
"""
from __future__ import annotations

import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from balatro_ai.engine.cards import GameState, JokerCard, ShopItem
from balatro_ai.sim.catalog import BLINDS, JOKERS, PLANETS, SPECTRALS, TAROTS, VOUCHERS
from balatro_ai.solver.consumable_solver import PLANET_HAND_MAP, infer_primary_hand_and_suit
from balatro_ai.solver.shop_solver import (
    ShopDecision,
    _active_boss_key,
    _count_pillars,
    _effective_boss_target,
    _item_to_joker_card,
    _next_blind_target,
)
from balatro_ai.train.joker_semantics import JOKER_SEM_DIM, joker_semantic_vec

NUM_TOKENS = 41
NUM_HANDS = 12
MAX_OWNED_JOKERS = 8
MAX_SHOP_ITEMS = 6
MAX_BOOSTERS = 3
MAX_VOUCHERS = 2
MAX_CONSUMABLES = 4

# Discrete shop action layout (27 actions total):
#   0       : next_round
#   1       : reroll
#   2..7    : buy_joker (shop slot 0..5: Joker, playing card, or hold consumable)
#   8..13   : buy_and_use (shop slot 0..5)
#   14..16  : buy_booster (booster slot 0..2)
#   17..18  : buy_voucher (voucher slot 0..1)
#   19..26  : sell_joker (owned joker slot 0..7)
ACT_NEXT_ROUND = 0
ACT_REROLL = 1
ACT_BUY_BASE = 2
ACT_BUY_USE_BASE = ACT_BUY_BASE + MAX_SHOP_ITEMS          # 8
ACT_BOOSTER_BASE = ACT_BUY_USE_BASE + MAX_SHOP_ITEMS      # 14
ACT_VOUCHER_BASE = ACT_BOOSTER_BASE + MAX_BOOSTERS        # 17
ACT_SELL_BASE = ACT_VOUCHER_BASE + MAX_VOUCHERS           # 19
NUM_SHOP_ACTIONS = ACT_SELL_BASE + MAX_OWNED_JOKERS       # 27

HAND_NAMES: List[str] = [
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
    "Five of a Kind",
    "Flush House",
    "Flush Five",
]

_DECK_MAP: Dict[str, int] = {
    "b_yellow": 0,
    "b_blue": 1,
    "b_checkered": 2,
    "b_plasma": 3,
    "b_red": 4,
    "b_abandoned": 5,
}
_EDITION_MAP: Dict[Optional[str], int] = {None: 0, "foil": 1, "holo": 2, "polychrome": 3, "negative": 4}
_SET_MAP: Dict[str, int] = {
    "Joker": 1,
    "Tarot": 2,
    "Planet": 3,
    "Spectral": 4,
    "Booster": 5,
    "Voucher": 6,
    "Default": 7,
    "Enhanced": 7,
}

# Deterministic vocabularies built from catalog_data.json
_ITEM_KEYS: List[str] = (
    ["<UNK>", "__playing_card__"]
    + sorted(JOKERS.keys())
    + sorted(TAROTS.keys())
    + sorted(PLANETS.keys())
    + sorted(SPECTRALS.keys())
    + sorted(VOUCHERS.keys())
)
ITEM_VOCAB: Dict[str, int] = {k: i for i, k in enumerate(_ITEM_KEYS)}

_BLIND_KEYS: List[str] = ["<UNK>"] + sorted(BLINDS.keys())
BLIND_VOCAB: Dict[str, int] = {k: i for i, k in enumerate(_BLIND_KEYS)}

# Also index Booster keys into ITEM_VOCAB deterministically
for _bk in sorted(
    set(
        [
            "p_arcana_normal_1", "p_arcana_normal_2", "p_arcana_normal_3", "p_arcana_normal_4",
            "p_arcana_jumbo_1", "p_arcana_jumbo_2", "p_arcana_mega_1", "p_arcana_mega_2",
            "p_celestial_normal_1", "p_celestial_normal_2", "p_celestial_normal_3", "p_celestial_normal_4",
            "p_celestial_jumbo_1", "p_celestial_jumbo_2", "p_celestial_mega_1", "p_celestial_mega_2",
            "p_spectral_normal_1", "p_spectral_normal_2", "p_spectral_jumbo_1", "p_spectral_mega_1",
            "p_standard_normal_1", "p_standard_normal_2", "p_standard_normal_3", "p_standard_normal_4",
            "p_standard_jumbo_1", "p_standard_jumbo_2", "p_standard_mega_1", "p_standard_mega_2",
            "p_buffoon_normal_1", "p_buffoon_normal_2", "p_buffoon_jumbo_1", "p_buffoon_mega_1",
        ]
    )
):
    if _bk not in ITEM_VOCAB:
        ITEM_VOCAB[_bk] = len(ITEM_VOCAB)

VOUCHER_VOCAB_KEYS: List[str] = sorted(VOUCHERS.keys())
VOUCHER_INDEX: Dict[str, int] = {k: i for i, k in enumerate(VOUCHER_VOCAB_KEYS)}
NUM_VOUCHERS = max(1, len(VOUCHER_VOCAB_KEYS))

VOCAB_SIZE = len(ITEM_VOCAB) + 8
BLIND_VOCAB_SIZE = len(BLIND_VOCAB) + 4

TOKENIZER_VERSION = 7
GLOBAL_CONT_DIM = 58
HAND_FEAT_DIM = 6
ENTITY_NUM_DIM = 14
ENTITY_CAT_DIM = 6  # [role_type, item_set, edition, rarity, stickers_mask, slot_flag]
NUM_ENTITIES = MAX_OWNED_JOKERS + MAX_SHOP_ITEMS + MAX_BOOSTERS + MAX_VOUCHERS + MAX_CONSUMABLES  # 23
_SUIT_MAP: Dict[str, float] = {"Spades": 1.0, "Hearts": 2.0, "Clubs": 3.0, "Diamonds": 4.0}
_SCALAR_CHIP_JOKERS = {
    "j_stuntman", "j_ice_cream", "j_banner", "j_blue_joker", "j_bull",
    "j_odd_todd", "j_scary_face", "j_scholar", "j_arrowhead",
}
_SCALAR_MULT_JOKERS = {
    "j_mystic_summit", "j_abstract", "j_raised_fist", "j_fibonacci", "j_even_steven",
    "j_smiley", "j_onyx_agate", "j_walkie_talkie", "j_popcorn", "j_gros_michel",
    "j_half", "j_joker",
}
_SCALAR_XMULT_JOKERS = {"j_cavendish"}
_VOUCHER_SEM_SETS: Tuple[Tuple[int, frozenset[str]], ...] = (
    (2, frozenset({"v_grabber", "v_nacho_tong"})),
    (3, frozenset({"v_wasteful", "v_recyclomancy"})),
    (4, frozenset({"v_antimatter", "v_blank", "v_paint_brush", "v_palette", "v_crystal_ball"})),
    (5, frozenset({"v_seed_money", "v_money_tree", "v_clearance_sale", "v_liquidation"})),
    (6, frozenset({"v_reroll_surplus", "v_reroll_glut"})),
    (7, frozenset({"v_overstock_norm", "v_overstock_plus"})),
    (8, frozenset({"v_directors_cut", "v_retcon"})),
    (9, frozenset({"v_telescope", "v_observatory", "v_tarot_merchant", "v_tarot_tycoon", "v_planet_merchant", "v_planet_tycoon", "v_omen_globe"})),
    (10, frozenset({"v_nacho_tong", "v_recyclomancy", "v_antimatter", "v_palette", "v_money_tree", "v_liquidation", "v_reroll_glut", "v_overstock_plus", "v_retcon", "v_observatory", "v_tarot_tycoon", "v_planet_tycoon", "v_omen_globe", "v_glow_up", "v_illusion", "v_petroglyph"})),
)


def _item_vocab_id(key: str, item_set: str = "") -> int:
    if key in ITEM_VOCAB:
        return ITEM_VOCAB[key]
    if item_set in ("Default", "Enhanced"):
        return ITEM_VOCAB["__playing_card__"]
    return 0


def _as_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return default


def _best_shop_blueprint_target(
    state: GameState,
    prim_hand: str,
    seen: frozenset[int],
) -> Optional[JokerCard]:
    from balatro_ai.engine.scorer import BLUEPRINT_INCOMPATIBLE_KEYS

    target_j: Optional[JokerCard] = None
    best_score = -1.0
    for o in state.jokers:
        if (
            id(o) in seen
            or o.hidden
            or o.debuff
            or o.key in ("j_blueprint", "j_brainstorm")
            or o.key in BLUEPRINT_INCOMPATIBLE_KEYS
        ):
            continue
        oc, om, ox = _joker_live_scalars(o, state=state, prim_hand=prim_hand, _visited=seen)
        if oc <= 0.0 and om <= 0.0 and ox <= 1.0:
            continue
        eff_ox = 1.5 if o.key == "j_acrobat" else ox
        sc = eff_ox * (100.0 + om * 5.0 + oc)
        if sc > best_score:
            best_score = sc
            target_j = o
    return target_j


def _joker_live_scalars(
    j: JokerCard,
    state: Optional[GameState] = None,
    prim_hand: str = "Pair",
    _visited: Optional[frozenset[int]] = None,
) -> Tuple[float, float, float]:
    seen = _visited or frozenset()
    if id(j) in seen:
        return 0.0, 0.0, 1.0
    if j.hidden or j.debuff:
        return 0.0, 0.0, 1.0
    next_seen = seen | {id(j)}

    if j.key in ("j_blueprint", "j_brainstorm") and state is not None and state.jokers:
        from balatro_ai.engine.scorer import BLUEPRINT_INCOMPATIBLE_KEYS, _resolve_blueprint_target

        target_j: Optional[JokerCard] = None
        if state.state_name in ("SHOP", "BLIND_SELECT") and not any(o.hidden for o in state.jokers):
            target_j = _best_shop_blueprint_target(state, prim_hand, next_seen)
        else:
            owned_idx = next((idx for idx, o in enumerate(state.jokers) if o is j), None)
            if owned_idx is not None:
                cand_t = _resolve_blueprint_target(list(state.jokers), owned_idx)
                if (
                    cand_t is not None
                    and not cand_t.hidden
                    and not cand_t.debuff
                    and cand_t.key not in BLUEPRINT_INCOMPATIBLE_KEYS
                ):
                    target_j = cand_t
            if target_j is None:
                target_j = _best_shop_blueprint_target(state, prim_hand, next_seen)
        if target_j is not None and id(target_j) not in next_seen:
            return _joker_live_scalars(target_j, state=state, prim_hand=prim_hand, _visited=next_seen)
        return 0.0, 0.0, 1.0

    ab = j.ability if isinstance(j.ability, dict) else {}
    raw_extra = ab.get("extra")
    ex = raw_extra if isinstance(raw_extra, dict) else {}
    scalar_ex = _as_float(raw_extra, 0.0) if not isinstance(raw_extra, dict) else 0.0

    chips = max(
        _as_float(ab.get("chips")),
        _as_float(ab.get("t_chips")),
        _as_float(ab.get("chip_mod")),
        _as_float(ex.get("chips")),
        _as_float(ex.get("chip_mod")),
        scalar_ex if j.key in _SCALAR_CHIP_JOKERS else 0.0,
    )
    mult = max(
        _as_float(ab.get("mult")),
        _as_float(ab.get("t_mult")),
        _as_float(ab.get("mult_mod")),
        _as_float(ex.get("mult")),
        _as_float(ex.get("mult_mod")),
        _as_float(ex.get("s_mult")),
        scalar_ex if j.key in _SCALAR_MULT_JOKERS else 0.0,
    )
    raw_xm = ab["x_mult"] if ("x_mult" in ab and ab["x_mult"] is not None) else ab.get("Xmult")
    xm = max(
        1.0,
        _as_float(raw_xm, 1.0),
        _as_float(ab.get("caino_xmult"), 1.0),
        _as_float(ex.get("x_mult"), 1.0),
        _as_float(ex.get("Xmult"), 1.0),
        scalar_ex if j.key in _SCALAR_XMULT_JOKERS else 1.0,
    )
    if j.key == "j_acrobat":
        xm = max(xm, 3.0)
    elif j.key == "j_duo" and prim_hand in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five"):
        xm = max(xm, 2.0)
    elif j.key == "j_trio" and prim_hand in ("Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five"):
        xm = max(xm, 3.0)
    elif j.key == "j_family" and prim_hand in ("Four of a Kind", "Five of a Kind", "Flush Five"):
        xm = max(xm, 4.0)
    elif j.key == "j_order" and prim_hand in ("Straight", "Straight Flush"):
        xm = max(xm, 3.0)
    elif j.key == "j_tribe" and prim_hand in ("Flush", "Straight Flush", "Flush House", "Flush Five"):
        xm = max(xm, 2.0)

    if state is not None:
        if j.key == "j_bull":
            chips = max(chips, max(0.0, float(state.money)) * 2.0)
        elif j.key == "j_blue_joker":
            chips = max(chips, float(len(state.full_deck)) * 2.0)
        elif j.key == "j_abstract":
            mult = max(mult, float(len(state.jokers)) * 3.0)
        elif j.key == "j_bootstraps":
            mult = max(mult, float(max(0, int(state.money)) // 5) * 2.0)
        elif j.key == "j_swashbuckler":
            mult = max(mult, float(sum(o.sell_cost for o in state.jokers if o is not j)))
        elif j.key == "j_erosion":
            mult = max(mult, float(max(0, state.starting_deck_size - len(state.full_deck))) * 4.0)
        elif j.key == "j_supernova":
            mult = max(mult, float(state.hands[prim_hand].played if prim_hand in state.hands else 0))
        elif j.key == "j_fortune_teller":
            mult = max(mult, float(state.tarots_used))
        elif j.key == "j_throwback":
            xm = max(xm, 1.0 + 0.25 * float(state.skips))
        elif j.key == "j_stone":
            chips = max(chips, 25.0 * float(sum(1 for c in state.full_deck if c.is_stone)))
        elif j.key == "j_stencil":
            empty = max(1, state.joker_slots - sum(1 for o in state.jokers if o.key != "j_stencil"))
            xm = max(xm, float(empty))
        elif j.key == "j_steel_joker":
            xm = max(xm, 1.0 + 0.2 * sum(1 for c in state.full_deck if c.is_steel))
        elif j.key == "j_drivers_license":
            enh = sum(1 for c in state.full_deck if c.enhancement != "none")
            xm = 3.0 if enh >= 16 else 1.0
        elif j.key == "j_baseball":
            unc = sum(1 for o in state.jokers if o is not j and not o.hidden and not o.debuff and o.rarity == 2)
            xm = max(xm, 1.5 ** unc)
        elif j.key == "j_blackboard":
            deck_n = max(1, len(state.full_deck))
            black_frac = sum(1 for c in state.full_deck if c.suit in ("Spades", "Clubs")) / float(deck_n)
            xm = max(xm, float(np.clip(1.0 + 4.0 * max(0.0, black_frac - 0.25), 1.0, 3.0)))
        elif j.key == "j_photograph":
            if state.has_joker("j_pareidolia") or any(c.is_face() for c in state.full_deck):
                xm = max(xm, 2.0)
        elif j.key == "j_seeing_double":
            has_club = any(c.suit == "Clubs" for c in state.full_deck)
            has_non = any(c.suit != "Clubs" for c in state.full_deck)
            if has_club and has_non:
                if prim_hand == "High Card" and not state.has_joker("j_splash"):
                    xm = max(xm, 1.0)
                elif prim_hand == "Pair" and not state.has_joker("j_splash"):
                    xm = max(xm, 1.35 if state.hand_size >= 7 else 1.2)
                else:
                    xm = max(xm, 1.85)
        elif j.key == "j_baron":
            kings = sum(1 for c in state.full_deck if c.rank_id == 13)
            exp_k = kings * (float(state.hand_size) / max(1.0, float(len(state.full_deck))))
            xm = max(xm, 1.5 ** min(4.0, exp_k))
        elif j.key == "j_card_sharp":
            if _expected_round_hands_discards(state)[0] >= 2:
                xm = max(xm, 3.0)
        elif j.key == "j_shoot_the_moon":
            q_cnt = sum(1 for c in state.full_deck if not c.debuff and not c.is_stone and c.rank_id == 12)
            exp_q = q_cnt * (max(1, state.hand_size - 2) / max(1.0, float(len(state.full_deck))))
            mult = max(mult, 13.0 * exp_q)
        elif j.key == "j_hanging_chad":
            xm = max(xm, 1.75 if state.has_joker("j_photograph") else 1.25)
        elif j.key == "j_sock_and_buskin":
            if state.has_joker("j_pareidolia") or any(c.is_face() for c in state.full_deck):
                xm = max(
                    xm,
                    1.50
                    if any(state.has_joker(k) for k in ("j_photograph", "j_triboulet", "j_smiley", "j_scary_face"))
                    else 1.25,
                )
        elif j.key == "j_mime":
            xm = max(xm, 1.45 if (any(c.is_steel for c in state.full_deck) or state.has_joker("j_baron")) else 1.15)
        elif j.key == "j_hack":
            if sum(1 for c in state.full_deck if 2 <= c.rank_id <= 5) >= 8:
                xm = max(xm, 1.35 if state.has_joker("j_wee") else 1.20)
        elif j.key == "j_dusk":
            xm = max(xm, 1.25)
    elif j.key == "j_shoot_the_moon":
        mult = max(mult, 13.0)
    return chips, mult, xm


def _quick_power_proxy(state: GameState) -> float:
    """Fast deterministic full-round scoring proxy (includes cards, Steel/Glass, Blueprint/Brainstorm, and hands)."""
    from balatro_ai.engine.scorer import _resolve_blueprint_target

    prim_hand, _ = infer_primary_hand_and_suit(state)
    hi = state.hands.get(prim_hand)
    chips = float(hi.chips if hi else 15.0) + 30.0
    mult = float(hi.mult if hi else 2.0)
    x_mult = 1.0
    final_hand_mult = 1.0
    for idx_j, j in enumerate(state.jokers):
        if j.hidden or j.debuff:
            continue
        eff_key = j.key
        if j.key in ("j_blueprint", "j_brainstorm"):
            if state.state_name in ("SHOP", "BLIND_SELECT") and not any(o.hidden for o in state.jokers):
                tgt_j = _best_shop_blueprint_target(state, prim_hand, frozenset({id(j)}))
            else:
                tgt_j = _resolve_blueprint_target(list(state.jokers), idx_j)
            if tgt_j is not None and not tgt_j.hidden and not tgt_j.debuff:
                eff_key = tgt_j.key
        if eff_key == "j_acrobat":
            final_hand_mult *= 3.0
        else:
            jc, jm, jx = _joker_live_scalars(j, state=state, prim_hand=prim_hand)
            chips += jc
            mult += jm
            if jx > 1.0:
                x_mult *= jx
        if j.edition == "foil":
            chips += 50.0
        elif j.edition == "holo":
            mult += 10.0
        elif j.edition == "polychrome":
            x_mult *= 1.5
    deck_n = max(1.0, float(len(state.full_deck)))
    steel_cnt = sum(1 for c in state.full_deck if c.is_steel)
    glass_cnt = sum(1 for c in state.full_deck if c.is_glass)
    hs_ratio = float(state.hand_size) / deck_n
    if steel_cnt > 0:
        x_mult *= 1.5 ** min(4.0, steel_cnt * hs_ratio)
    if glass_cnt > 0:
        x_mult *= 1.0 + 0.5 * min(2.0, glass_cnt * hs_ratio)
    exp_h, _ = _expected_round_hands_discards(state)
    boss_scale = 1.0
    next_slot, _ = _next_blind_target(state)
    boss_key = _active_boss_key(state) or str(state.blind.key or "")
    if next_slot == "Boss" and not state.has_joker("j_chicot"):
        if boss_key == "bl_flint":
            chips = max(1.0, chips * 0.5)
            mult = max(1.0, mult * 0.5)
        elif boss_key == "bl_needle":
            exp_h = 1
        elif boss_key == "bl_eye":
            boss_scale *= 0.45 if prim_hand in ("Pair", "High Card") else 0.65
        elif boss_key == "bl_final_heart":
            if any(not j.hidden and not j.debuff for j in state.jokers):
                boss_scale *= 0.75
        elif boss_key == "bl_plant":
            if any(
                state.has_joker(fk)
                for fk in ("j_photograph", "j_triboulet", "j_baron", "j_sock_and_buskin", "j_shoot_the_moon", "j_scary_face", "j_smiley")
            ):
                boss_scale *= 0.55
    if state.deck == "b_plasma":
        avg = 0.5 * (chips + mult * x_mult)
        hand_pts = avg * avg
    else:
        hand_pts = chips * mult * x_mult
    hand_mult_sum = float(max(0, exp_h - 1)) + final_hand_mult
    return max(1.0, hand_pts * hand_mult_sum * boss_scale)


def _expected_round_hands_discards(state: GameState) -> Tuple[int, int]:
    """Compute next-round full hands & discards deterministically from deck, stake, vouchers, and jokers."""
    h = 4
    d = 2 if int(state.stake) >= 5 else 3
    if state.deck == "b_blue":
        h += 1
    elif state.deck == "b_red":
        d += 1
    elif state.deck == "b_black":
        h = max(1, h - 1)

    vouchers = set(state.vouchers)
    if "v_hieroglyph" in vouchers:
        h = max(1, h - 1)
    if "v_petroglyph" in vouchers:
        d = max(0, d - 1)
    if "v_grabber" in vouchers:
        h += 1
    if "v_nacho_tong" in vouchers:
        h += 1
    if "v_wasteful" in vouchers:
        d += 1
    if "v_recyclomancy" in vouchers:
        d += 1

    from balatro_ai.engine.scorer import _resolve_blueprint_target

    burglar_cnt = 0
    for idx, j in enumerate(state.jokers):
        if j.hidden or j.debuff:
            continue
        if j.key == "j_troubadour":
            h = max(1, h - 1)
        elif j.key == "j_merry_andy":
            d += 3
        elif j.key == "j_drunkard":
            d += 1
        elif j.key == "j_burglar":
            burglar_cnt += 1
        elif j.key in ("j_blueprint", "j_brainstorm"):
            tgt = _resolve_blueprint_target(list(state.jokers), idx)
            if tgt is not None and not tgt.hidden and not tgt.debuff and tgt.key == "j_burglar":
                burglar_cnt += 1
    h = max(1, h)
    d = max(0, d)
    if burglar_cnt > 0:
        h += 3 * burglar_cnt
        d = 0
    return h, d


class ShopStateTokenizer:
    """Encodes a SHOP `GameState` into Transformer entity tensors + rule-only legal mask."""

    @staticmethod
    def swap_sell_mask(state: GameState, shop_slot: int) -> np.ndarray:
        """Mask of sellable non-negative owned joker slots when buying a shop Joker at full slots."""
        mask = np.zeros(MAX_OWNED_JOKERS, dtype=bool)
        if len(state.jokers) != state.joker_slots or not (0 <= shop_slot < min(MAX_SHOP_ITEMS, len(state.shop_jokers))):
            return mask
        it = state.shop_jokers[shop_slot]
        if it.set != "Joker" or it.edition == "negative":
            return mask
        avail_cash = int(state.money) - int(state.bankrupt_at)
        for k, j in enumerate(state.jokers[:MAX_OWNED_JOKERS]):
            if j.eternal or not j.can_sell or j.hidden or j.edition == "negative":
                continue
            if (
                j.key == "j_invisible"
                and not j.debuff
                and int(j.ability.get("invis_rounds", 0) or 0) >= int(j.ability.get("extra", 2) or 2)
            ):
                continue
            credit_lost = 20 if (j.key == "j_credit_card" and not j.debuff) else 0
            post_avail = avail_cash + int(j.sell_cost) - credit_lost
            if it.cost <= 0 or post_avail >= it.cost:
                mask[k] = True
        return mask

    @staticmethod
    def legal_mask(state: GameState, shop_actions_taken: int = 0, max_shop_actions: int = 24) -> np.ndarray:
        mask = np.zeros(NUM_SHOP_ACTIONS, dtype=bool)
        mask[ACT_NEXT_ROUND] = True
        if shop_actions_taken >= max_shop_actions:
            return mask

        avail_cash = int(state.money) - int(state.bankrupt_at)
        rcost = 0 if state.free_rerolls > 0 else int(state.reroll_cost)
        if rcost <= avail_cash:
            mask[ACT_REROLL] = True

        for i, it in enumerate(state.shop_jokers[:MAX_SHOP_ITEMS]):
            if it.set == "Joker":
                if len(state.jokers) < state.joker_slots or it.edition == "negative":
                    if it.cost <= 0 or it.cost <= avail_cash:
                        mask[ACT_BUY_BASE + i] = True
                elif ShopStateTokenizer.swap_sell_mask(state, i).any():
                    mask[ACT_BUY_BASE + i] = True
                continue
            if it.cost > 0 and it.cost > avail_cash:
                continue
            if it.set in ("Default", "Enhanced"):
                mask[ACT_BUY_BASE + i] = True
            else:
                if len(state.consumables) < state.consumable_slots:
                    mask[ACT_BUY_BASE + i] = True
                if it.can_buy_and_use:
                    mask[ACT_BUY_USE_BASE + i] = True

        for i, b in enumerate(state.shop_boosters[:MAX_BOOSTERS]):
            if b.cost <= 0 or b.cost <= avail_cash:
                mask[ACT_BOOSTER_BASE + i] = True

        for i, v in enumerate(state.shop_vouchers[:MAX_VOUCHERS]):
            if v.cost <= 0 or v.cost <= avail_cash:
                mask[ACT_VOUCHER_BASE + i] = True

        for i, j in enumerate(state.jokers[:MAX_OWNED_JOKERS]):
            if not j.eternal and j.can_sell and not j.hidden:
                mask[ACT_SELL_BASE + i] = True

        return mask

    @staticmethod
    def encode(state: GameState, shop_actions_taken: int = 0, max_shop_actions: int = 24) -> Dict[str, np.ndarray]:
        next_slot, next_target = _next_blind_target(state)
        boss_target = _effective_boss_target(state)
        boss_key = _active_boss_key(state) or str(state.blind.key or "")
        boss_id = BLIND_VOCAB.get(boss_key, 0)

        prim_hand, _ = infer_primary_hand_and_suit(state)
        pwr = _quick_power_proxy(state)
        pillars = _count_pillars(state.jokers, prim_hand, ante=state.ante, state=state)
        avail_cash = int(state.money) - int(state.bankrupt_at)
        rcost = 0 if state.free_rerolls > 0 else int(state.reroll_cost)

        deck_size = max(1, len(state.full_deck))
        blue_seals = sum(1 for c in state.full_deck if c.seal == "Blue")
        purple_seals = sum(1 for c in state.full_deck if c.seal == "Purple")
        red_seals = sum(1 for c in state.full_deck if c.seal == "Red")
        steel_cnt = sum(1 for c in state.full_deck if c.is_steel)
        glass_cnt = sum(1 for c in state.full_deck if c.is_glass)
        gold_cnt = sum(1 for c in state.full_deck if c.is_gold)
        lucky_cnt = sum(1 for c in state.full_deck if c.is_lucky)
        face_cnt = sum(1 for c in state.full_deck if c.is_face())
        aces_cnt = sum(1 for c in state.full_deck if c.rank_id == 14)
        low_2_5_cnt = sum(1 for c in state.full_deck if 2 <= c.rank_id <= 5)
        spades_cnt = sum(1 for c in state.full_deck if c.suit == "Spades")
        hearts_cnt = sum(1 for c in state.full_deck if c.suit == "Hearts")
        clubs_cnt = sum(1 for c in state.full_deck if c.suit == "Clubs")
        diamonds_cnt = sum(1 for c in state.full_deck if c.suit == "Diamonds")
        enhanced_cnt = sum(1 for c in state.full_deck if c.enhancement != "none")
        uncommon_jokers = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.rarity == 2)

        g = np.zeros(GLOBAL_CONT_DIM, dtype=np.float32)
        d_idx = _DECK_MAP.get(state.deck, 6)
        g[min(6, d_idx)] = 1.0  # 0..6: deck one-hot
        g[7] = float(state.ante) / 8.0
        g[8] = float(state.round) / 24.0
        g[9] = float(np.clip(state.money / 50.0, -1.0, 3.0))
        g[10] = float(np.clip((state.money - 25) / 25.0, -1.0, 2.0))
        g[11] = float(state.interest_cap) / 50.0
        g[12] = float(rcost) / 15.0
        g[13] = float(rcost <= avail_cash)
        g[14] = float(len(state.jokers)) / max(1.0, float(state.joker_slots))
        g[15] = float(len(state.consumables)) / max(1.0, float(state.consumable_slots))
        g[16] = float(next_slot == "Boss")
        g[17] = float(np.clip(math.log10(max(1.0, next_target)) / 6.0, 0.0, 2.0))
        g[18] = float(np.clip(math.log10(max(1.0, boss_target)) / 6.0, 0.0, 2.0))
        g[19] = float(np.clip(math.log2(max(1e-3, pwr / max(1.0, next_target))) / 4.0, -2.0, 2.0))
        g[20] = float(blue_seals + steel_cnt) / 10.0
        g[21] = float(glass_cnt + purple_seals) / 10.0
        g[22] = float(face_cnt) / float(deck_size)
        g[23] = float(min(4, pillars.get("xmult", 0))) / 4.0
        g[24] = float(deck_size) / 52.0
        g[25] = float(spades_cnt) / float(deck_size)
        g[26] = float(hearts_cnt) / float(deck_size)
        g[27] = float(clubs_cnt) / float(deck_size)
        g[28] = float(diamonds_cnt) / float(deck_size)
        g[29] = float(red_seals) / 10.0
        g[30] = float(gold_cnt) / 10.0
        g[31] = float(lucky_cnt) / 10.0
        g[32] = float(aces_cnt) / float(deck_size)
        g[33] = float(low_2_5_cnt) / float(deck_size)
        g[34] = float(enhanced_cnt) / float(deck_size)
        g[35] = float(min(1.0, float(enhanced_cnt) / 16.0))
        g[36] = float(min(5, uncommon_jokers)) / 5.0
        g[37] = float(boss_key == "bl_plant")
        exp_h, exp_d = _expected_round_hands_discards(state)
        g[38] = float(exp_h) / 6.0
        g[39] = float(exp_d) / 5.0
        g[40] = float(state.hand_size) / 10.0
        g[41] = float(next_slot == "Small")
        g[42] = float(next_slot == "Big")
        g[43] = float(state.joker_slots) / 8.0
        g[44] = float(state.consumable_slots) / 4.0
        g[45] = float(min(5, state.free_rerolls)) / 5.0
        g[46] = float(np.clip(-float(state.bankrupt_at) / 20.0, 0.0, 1.0))
        g[47] = float(shop_actions_taken) / max(1.0, float(max_shop_actions))
        g[48] = float(state.stake) / 8.0
        rental_burn = float(sum(3.0 for j in state.jokers if j.rental))
        g[49] = rental_burn / 15.0
        blind_base_rew = 0.0 if (next_slot == "Small" and state.stake >= 2) else (
            3.0 if next_slot == "Small" else (4.0 if next_slot == "Big" else 5.0)
        )
        est_interest = 0.0 if state.deck == "b_green" else float(
            min(max(0, state.interest_cap // 5), max(0, state.money // 5))
        )
        g[50] = float(np.clip((est_interest + blind_base_rew - rental_burn) / 15.0, -1.0, 2.0))
        g[51] = float(
            sum(
                1
                for j in state.jokers
                if j.perishable and (j.debuff or (j.perish_tally is not None and j.perish_tally <= 2))
            )
        ) / 5.0
        rank_counts = Counter(c.rank_id for c in state.full_deck)
        g[52] = float(max(rank_counts.values()) if rank_counts else 4) / float(deck_size)
        g[53] = float(
            min(
                4,
                sum(
                    1
                    for j in state.jokers
                    if not j.hidden
                    and not j.debuff
                    and joker_semantic_vec(j.key)[2] > 0.5
                    and joker_semantic_vec(j.key)[3] > 0.5
                ),
            )
        ) / 4.0
        g[54] = float(np.clip(math.log2(max(1e-3, pwr / max(1.0, boss_target))) / 4.0, -2.0, 2.0))
        g[55] = float(min(4, pillars.get("chips", 0))) / 4.0
        g[56] = float(min(4, pillars.get("mult", 0))) / 4.0
        g[57] = float(min(4, pillars.get("econ", 0))) / 4.0

        owned_vouchers = np.zeros(NUM_VOUCHERS, dtype=np.float32)
        for vkey in state.vouchers:
            vidx = VOUCHER_INDEX.get(vkey)
            if vidx is not None:
                owned_vouchers[vidx] = 1.0

        hand_feats = np.zeros((NUM_HANDS, HAND_FEAT_DIM), dtype=np.float32)
        for i, hname in enumerate(HAND_NAMES):
            hi = state.hands.get(hname)
            if hi is not None:
                hand_feats[i, 0] = float(hi.level) / 10.0
                hand_feats[i, 1] = float(hi.played) / 30.0
                hand_feats[i, 2] = math.log10(max(1.0, float(hi.chips))) / 3.0
                hand_feats[i, 3] = math.log10(max(1.0, float(hi.mult))) / 2.0
                hand_feats[i, 4] = float(hname == prim_hand)
                hand_feats[i, 5] = float(hi.visible)

        entity_ids = np.zeros(NUM_ENTITIES, dtype=np.int64)
        entity_cats = np.zeros((NUM_ENTITIES, ENTITY_CAT_DIM), dtype=np.int64)
        entity_nums = np.zeros((NUM_ENTITIES, ENTITY_NUM_DIM), dtype=np.float32)
        entity_sem = np.zeros((NUM_ENTITIES, JOKER_SEM_DIM), dtype=np.float32)
        entity_valid = np.zeros(NUM_ENTITIES, dtype=bool)

        # Owned jokers: 0..7
        for i, j in enumerate(state.jokers[:MAX_OWNED_JOKERS]):
            entity_valid[i] = True
            entity_ids[i] = _item_vocab_id(j.key, "Joker")
            stickers = (1 if j.eternal else 0) | (2 if j.perishable else 0) | (4 if j.rental else 0)
            entity_cats[i] = [1, 1, _EDITION_MAP.get(j.edition, 0), min(4, int(j.rarity)), stickers, 1]
            entity_sem[i] = joker_semantic_vec(j.key)
            jc, jm, jx = _joker_live_scalars(j, state=state, prim_hand=prim_hand)
            ab = j.ability if isinstance(j.ability, dict) else {}
            ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
            j_prog = (
                float(_as_float(ab.get("invis_rounds"), 0.0)) / 2.0
                if j.key == "j_invisible"
                else (
                    float(_as_float(ex.get("dollars"), _as_float(ab.get("dollars"), 1.0))) / 15.0
                    if j.key == "j_rocket"
                    else 0.0
                )
            )
            entity_nums[i] = [
                float(j.sell_cost) / 20.0,
                math.log10(abs(jc) + 1.0) / 3.0,
                math.log10(abs(jm) + 1.0) / 2.0,
                float(np.clip(jx / 5.0, 0.0, 3.0)),
                float(j.eternal),
                float(j.perishable),
                float(j.rental),
                float(j.perish_tally if j.perish_tally is not None else (0 if j.debuff else 5)) / 5.0,
                float(j.can_sell and not j.eternal),
                float(j.debuff),
                j_prog,
                float(j.cost) / 20.0,
                float(j.edition == "negative"),
                float(j.perishable and not j.debuff and j.perish_tally is not None and j.perish_tally <= 2),
            ]

        # Shop shelf items: 8..13
        off = MAX_OWNED_JOKERS
        for i, it in enumerate(state.shop_jokers[:MAX_SHOP_ITEMS]):
            idx = off + i
            entity_valid[idx] = True
            entity_ids[idx] = _item_vocab_id(it.key, it.set)
            stickers = (1 if it.eternal else 0) | (2 if it.perishable else 0) | (4 if it.rental else 0)
            entity_cats[idx] = [2, _SET_MAP.get(it.set, 0), _EDITION_MAP.get(it.edition, 0), min(4, int(it.rarity)), stickers, 2]
            entity_nums[idx, :10] = [
                float(it.cost) / 20.0,
                float(it.cost <= 0 or it.cost <= avail_cash),
                float(it.can_buy_and_use),
                float(it.eternal),
                float(it.perishable),
                float(it.rental),
                float(len(state.jokers) < state.joker_slots or it.edition == "negative"),
                float(len(state.consumables) < state.consumable_slots),
                float(it.set == "Joker"),
                float(it.set in ("Tarot", "Planet", "Spectral")),
            ]
            if it.set == "Joker":
                entity_sem[idx] = joker_semantic_vec(it.key)
                tmp_j = _item_to_joker_card(it)
                if tmp_j is not None:
                    sc, sm, sx = _joker_live_scalars(tmp_j, state=state, prim_hand=prim_hand)
                    entity_nums[idx, 10:13] = [
                        math.log10(abs(sc) + 1.0) / 3.0,
                        math.log10(abs(sm) + 1.0) / 2.0,
                        float(np.clip(sx / 5.0, 0.0, 3.0)),
                    ]
            elif it.set in ("Default", "Enhanced") and it.card is not None:
                pc = it.card
                entity_nums[idx, 10:14] = [
                    float(pc.rank_id) / 14.0,
                    float(pc.enhancement != "none"),
                    float(pc.is_steel or pc.is_glass),
                    float(pc.seal in ("Blue", "Red")),
                ]
            elif it.set in ("Tarot", "Planet", "Spectral"):
                net_profit = 0.0
                if it.key == "c_hermit":
                    net_profit = float(min(20, max(0, int(state.money) - int(it.cost))) - int(it.cost))
                elif it.key == "c_temperance":
                    sell_sum = sum(j.sell_cost for j in state.jokers)
                    net_profit = float(min(50, sell_sum) - int(it.cost))
                is_good_cons = it.key in (
                    "c_death", "c_hanged_man", "c_chariot", "c_justice",
                    "c_empress", "c_heirophant", "c_strength", "c_hermit",
                    "c_temperance", "c_fool", "c_immolate", "c_deja_vu",
                    "c_trance", "c_cryptid",
                )
                entity_nums[idx, 10:14] = [
                    float(it.set == "Planet" and PLANET_HAND_MAP.get(it.key) == prim_hand),
                    float(np.clip(net_profit / 20.0, -1.0, 2.5)),
                    float(is_good_cons),
                    float(it.can_buy_and_use or len(state.consumables) < state.consumable_slots),
                ]

        # Shop boosters: 14..16
        off = MAX_OWNED_JOKERS + MAX_SHOP_ITEMS
        for i, b in enumerate(state.shop_boosters[:MAX_BOOSTERS]):
            idx = off + i
            entity_valid[idx] = True
            entity_ids[idx] = _item_vocab_id(b.key, "Booster")
            entity_cats[idx] = [3, 5, 0, 1, 0, 3]
            entity_nums[idx, :9] = [
                float(b.cost) / 20.0,
                float(b.cost <= 0 or b.cost <= avail_cash),
                float(b.choose) / 2.0,
                float(b.extra) / 5.0,
                float("Buffoon" in b.name),
                float("Celestial" in b.name),
                float("Arcana" in b.name),
                float("Spectral" in b.name),
                float("Standard" in b.name),
            ]

        # Shop vouchers: 17..18
        off = MAX_OWNED_JOKERS + MAX_SHOP_ITEMS + MAX_BOOSTERS
        for i, v in enumerate(state.shop_vouchers[:MAX_VOUCHERS]):
            idx = off + i
            entity_valid[idx] = True
            entity_ids[idx] = _item_vocab_id(v.key, "Voucher")
            entity_cats[idx] = [4, 6, 0, 1, 0, 4]
            entity_nums[idx, :2] = [float(v.cost) / 20.0, float(v.cost <= 0 or v.cost <= avail_cash)]
            for col_idx, vset in _VOUCHER_SEM_SETS:
                if v.key in vset:
                    entity_nums[idx, col_idx] = 1.0

        # Held consumables: 19..22
        off = MAX_OWNED_JOKERS + MAX_SHOP_ITEMS + MAX_BOOSTERS + MAX_VOUCHERS
        for i, cons in enumerate(state.consumables[:MAX_CONSUMABLES]):
            idx = off + i
            entity_valid[idx] = True
            entity_ids[idx] = _item_vocab_id(cons.key, cons.set)
            entity_cats[idx] = [5, _SET_MAP.get(cons.set, 0), _EDITION_MAP.get(cons.edition, 0), 1, 0, 5]
            entity_nums[idx, :5] = [
                float(cons.sell_cost) / 10.0,
                float(cons.can_use),
                float(cons.set == "Planet"),
                float(cons.set == "Tarot"),
                float(cons.set == "Spectral"),
            ]

        pad_mask = np.zeros(NUM_TOKENS, dtype=bool)
        pad_mask[18:] = ~entity_valid
        swap_sell_masks = np.zeros((MAX_SHOP_ITEMS, MAX_OWNED_JOKERS), dtype=bool)
        for i in range(min(MAX_SHOP_ITEMS, len(state.shop_jokers))):
            swap_sell_masks[i] = ShopStateTokenizer.swap_sell_mask(state, i)
            if state.shop_jokers[i].set == "Joker":
                entity_nums[MAX_OWNED_JOKERS + i, 13] = float(swap_sell_masks[i].any())

        return {
            "global_feats": g,
            "owned_vouchers": owned_vouchers,
            "hand_feats": hand_feats,
            "entity_ids": entity_ids,
            "entity_cats": entity_cats,
            "entity_nums": entity_nums,
            "entity_sem": entity_sem,
            "boss_id": np.int64(boss_id),
            "pad_mask": pad_mask,
            "swap_sell_masks": swap_sell_masks,
            "legal_mask": ShopStateTokenizer.legal_mask(state, shop_actions_taken, max_shop_actions),
        }

    @staticmethod
    def action_to_decision(state: GameState, action_idx: int, swap_sell_slot: int = -1) -> ShopDecision:
        if action_idx == ACT_NEXT_ROUND:
            return ShopDecision(action="next_round", reason="transformer next_round")
        if action_idx == ACT_REROLL:
            return ShopDecision(action="reroll", reason="transformer reroll")
        if ACT_BUY_BASE <= action_idx < ACT_BUY_USE_BASE:
            slot = action_idx - ACT_BUY_BASE
            it = state.shop_jokers[slot]
            if 0 <= swap_sell_slot < len(state.jokers):
                vict = state.jokers[swap_sell_slot]
                return ShopDecision(
                    action="sell_joker",
                    index=vict.index,
                    buy_after_sell_sort_id=it.sort_id,
                    buy_after_sell_key=it.key,
                    reason=f"transformer swap sell {vict.key} -> buy {it.key or it.name}",
                )
            return ShopDecision(action="buy_joker", area="jokers", index=it.index, reason=f"transformer buy {it.key or it.name}")
        if ACT_BUY_USE_BASE <= action_idx < ACT_BOOSTER_BASE:
            slot = action_idx - ACT_BUY_USE_BASE
            it = state.shop_jokers[slot]
            return ShopDecision(action="buy_and_use", area="jokers", index=it.index, reason=f"transformer buy_and_use {it.key or it.name}")
        if ACT_BOOSTER_BASE <= action_idx < ACT_VOUCHER_BASE:
            slot = action_idx - ACT_BOOSTER_BASE
            b = state.shop_boosters[slot]
            return ShopDecision(action="buy_booster", area="boosters", index=b.index, reason=f"transformer booster {b.name}")
        if ACT_VOUCHER_BASE <= action_idx < ACT_SELL_BASE:
            slot = action_idx - ACT_VOUCHER_BASE
            v = state.shop_vouchers[slot]
            return ShopDecision(action="buy_voucher", area="vouchers", index=v.index, reason=f"transformer voucher {v.key or v.name}")
        if ACT_SELL_BASE <= action_idx < NUM_SHOP_ACTIONS:
            slot = action_idx - ACT_SELL_BASE
            j = state.jokers[slot]
            return ShopDecision(action="sell_joker", index=j.index, reason=f"transformer sell {j.key}")
        return ShopDecision(action="next_round", reason="transformer fallback next_round")

    @staticmethod
    def decision_to_action(state: GameState, dec: ShopDecision) -> int:
        if dec.action == "next_round":
            return ACT_NEXT_ROUND
        if dec.action == "reroll":
            return ACT_REROLL
        if dec.action == "buy_joker":
            for i, it in enumerate(state.shop_jokers[:MAX_SHOP_ITEMS]):
                if it.index == dec.index:
                    return ACT_BUY_BASE + i
        elif dec.action == "buy_and_use":
            for i, it in enumerate(state.shop_jokers[:MAX_SHOP_ITEMS]):
                if it.index == dec.index:
                    return ACT_BUY_USE_BASE + i
        elif dec.action == "buy_booster":
            for i, b in enumerate(state.shop_boosters[:MAX_BOOSTERS]):
                if b.index == dec.index:
                    return ACT_BOOSTER_BASE + i
        elif dec.action == "buy_voucher":
            for i, v in enumerate(state.shop_vouchers[:MAX_VOUCHERS]):
                if v.index == dec.index:
                    return ACT_VOUCHER_BASE + i
        elif dec.action == "sell_joker":
            for i, j in enumerate(state.jokers[:MAX_OWNED_JOKERS]):
                if j.index == dec.index:
                    return ACT_SELL_BASE + i
        return ACT_NEXT_ROUND

    @staticmethod
    def decision_to_action_and_swap(state: GameState, dec: ShopDecision) -> Tuple[int, int]:
        if dec.action == "sell_joker" and (dec.buy_after_sell_sort_id or dec.buy_after_sell_key):
            victim_slot = -1
            for i, j in enumerate(state.jokers[:MAX_OWNED_JOKERS]):
                if j.index == dec.index:
                    victim_slot = i
                    break
            want_sid = int(dec.buy_after_sell_sort_id or 0)
            want_key = str(dec.buy_after_sell_key or "")
            shop_slot = -1
            for i, it in enumerate(state.shop_jokers[:MAX_SHOP_ITEMS]):
                if it.set == "Joker" and (
                    (want_sid and it.sort_id == want_sid) or (not want_sid and want_key and it.key == want_key)
                ):
                    shop_slot = i
                    break
            if shop_slot < 0 and want_key:
                for i, it in enumerate(state.shop_jokers[:MAX_SHOP_ITEMS]):
                    if it.set == "Joker" and it.key == want_key:
                        shop_slot = i
                        break
            if shop_slot >= 0 and victim_slot >= 0 and ShopStateTokenizer.swap_sell_mask(state, shop_slot)[victim_slot]:
                return ACT_BUY_BASE + shop_slot, victim_slot
        return ShopStateTokenizer.decision_to_action(state, dec), -1


def _init_hidden(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=1.0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


def _init_head(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=0.01)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


def _make_head(in_dim: int, h_dim: int, out_dim: int = 1) -> nn.Sequential:
    m = nn.Sequential(
        nn.Linear(in_dim, h_dim),
        nn.LayerNorm(h_dim),
        nn.GELU(),
        nn.Linear(h_dim, out_dim),
    )
    m[0].apply(_init_hidden)
    m[-1].apply(_init_head)
    return m


class GatedTransformerLayer(nn.Module):
    """Pre-LN Transformer block with small-initialized (0.1) residual gates."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.gate1 = nn.Parameter(torch.full((d_model,), 0.1))
        self.gate2 = nn.Parameter(torch.full((d_model,), 0.1))

        nn.init.orthogonal_(self.linear1.weight, gain=1.0)
        nn.init.constant_(self.linear1.bias, 0.0)
        nn.init.orthogonal_(self.linear2.weight, gain=0.01)
        nn.init.constant_(self.linear2.bias, 0.0)

    def forward(self, src: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        nx = self.norm1(src)
        attn_out, _ = self.self_attn(nx, nx, nx, key_padding_mask=src_key_padding_mask, need_weights=False)
        src = src + self.gate1 * attn_out
        nx = self.norm2(src)
        ffn_out = self.linear2(self.act(self.linear1(nx)))
        return src + self.gate2 * ffn_out


class GatedTransformerEncoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [GatedTransformerLayer(d_model, nhead, dim_feedforward) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            src = layer(src, src_key_padding_mask=src_key_padding_mask)
        return self.norm(src)


class BalatroShopTransformer(nn.Module):
    """Attention-based synergy shop policy + value network over all 41 contextual tokens."""

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 256,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.dim_feedforward = int(dim_feedforward)
        self.num_layers = int(num_layers)

        self.pos_emb = nn.Parameter(torch.randn(1, NUM_TOKENS, d_model) * 0.02)
        self.next_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.reroll_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.global_proj = nn.Linear(GLOBAL_CONT_DIM, d_model)
        self.voucher_owned_proj = nn.Linear(NUM_VOUCHERS, d_model)
        self.hand_proj = nn.Linear(HAND_FEAT_DIM, d_model)
        self.boss_emb = nn.Embedding(BLIND_VOCAB_SIZE, d_model, padding_idx=0)

        self.item_emb = nn.Embedding(VOCAB_SIZE, d_model // 2, padding_idx=0)
        self.cat_embs = nn.ModuleList(
            [
                nn.Embedding(8, 8),   # role_type
                nn.Embedding(10, 8),  # item_set
                nn.Embedding(8, 8),   # edition
                nn.Embedding(8, 8),   # rarity
                nn.Embedding(16, 8),  # stickers bitmask
                nn.Embedding(8, 8),   # slot_flag
            ]
        )
        self.owned_num_proj = nn.Linear(ENTITY_NUM_DIM, 32)
        self.shop_num_proj = nn.Linear(ENTITY_NUM_DIM, 32)
        self.boost_num_proj = nn.Linear(ENTITY_NUM_DIM, 32)
        self.vouch_num_proj = nn.Linear(ENTITY_NUM_DIM, 32)
        self.cons_num_proj = nn.Linear(ENTITY_NUM_DIM, 32)
        self.entity_sem_proj = nn.Linear(JOKER_SEM_DIM, 32)
        ent_in = (d_model // 2) + 48 + 32 + 32
        self.entity_fuse = nn.Linear(ent_in, d_model)

        self.transformer = GatedTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_layers=num_layers,
        )

        head_h = max(128, d_model * 2)
        self.next_head = _make_head(d_model, head_h, 1)
        self.reroll_head = _make_head(d_model, head_h, 1)
        self.buy_head = _make_head(d_model, head_h, 1)
        self.buy_use_head = _make_head(d_model, head_h, 1)
        self.booster_head = _make_head(d_model, head_h, 1)
        self.voucher_head = _make_head(d_model, head_h, 1)
        self.sell_head = _make_head(d_model, head_h, 1)
        self.swap_dim = max(32, d_model // 2)
        self.swap_q_proj = nn.Linear(d_model, self.swap_dim)
        self.swap_k_proj = nn.Linear(d_model, self.swap_dim)
        self.swap_owned_bias = nn.Linear(d_model, 1)
        self.value_head = _make_head(d_model, head_h, 1)

    def forward_policy(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = obs["global_feats"]
        B = g.shape[0]

        g_tok = self.global_proj(g).unsqueeze(1)
        t_next = self.next_tok.expand(B, -1, -1) + g_tok
        t_reroll = self.reroll_tok.expand(B, -1, -1) + g_tok
        t_boss = self.boss_emb(obs["boss_id"].long().clamp(0, BLIND_VOCAB_SIZE - 1)).unsqueeze(1)
        t_cls = self.cls_tok.expand(B, -1, -1) + g_tok
        t_vouch_owned = self.voucher_owned_proj(obs["owned_vouchers"]).unsqueeze(1)
        t_hands = self.hand_proj(obs["hand_feats"])

        e_id = self.item_emb(obs["entity_ids"].long().clamp(0, VOCAB_SIZE - 1))
        cats = obs["entity_cats"].long()
        cat_vecs = [emb(cats[..., k].clamp(0, emb.num_embeddings - 1)) for k, emb in enumerate(self.cat_embs)]
        nums = obs["entity_nums"]
        o_end = MAX_OWNED_JOKERS
        s_end = o_end + MAX_SHOP_ITEMS
        b_end = s_end + MAX_BOOSTERS
        v_end = b_end + MAX_VOUCHERS
        e_num = torch.cat(
            [
                self.owned_num_proj(nums[:, :o_end, :]),
                self.shop_num_proj(nums[:, o_end:s_end, :]),
                self.boost_num_proj(nums[:, s_end:b_end, :]),
                self.vouch_num_proj(nums[:, b_end:v_end, :]),
                self.cons_num_proj(nums[:, v_end:, :]),
            ],
            dim=1,
        )
        e_sem = self.entity_sem_proj(obs["entity_sem"])
        t_ent = self.entity_fuse(torch.cat([e_id, *cat_vecs, e_num, e_sem], dim=-1))

        seq = torch.cat([t_next, t_reroll, g_tok, t_boss, t_cls, t_vouch_owned, t_hands, t_ent], dim=1) + self.pos_emb
        pad_mask = obs["pad_mask"].bool()
        h = self.transformer(seq, src_key_padding_mask=pad_mask)

        # Tokens:
        # 0: next_round, 1: reroll, 2: global, 3: boss, 4: cls, 5: owned_vouchers, 6..17: hands, 18..40: entities
        l_next = self.next_head(h[:, 0, :])                                  # (B, 1)
        l_reroll = self.reroll_head(h[:, 1, :])                              # (B, 1)
        ent_h = h[:, 18:, :]                                                 # (B, 23, D)
        owned_h = ent_h[:, :MAX_OWNED_JOKERS, :]                             # (B, 8, D)
        shop_h = ent_h[:, MAX_OWNED_JOKERS : MAX_OWNED_JOKERS + MAX_SHOP_ITEMS, :]
        boost_h = ent_h[:, MAX_OWNED_JOKERS + MAX_SHOP_ITEMS : MAX_OWNED_JOKERS + MAX_SHOP_ITEMS + MAX_BOOSTERS, :]
        vouch_h = ent_h[:, MAX_OWNED_JOKERS + MAX_SHOP_ITEMS + MAX_BOOSTERS : MAX_OWNED_JOKERS + MAX_SHOP_ITEMS + MAX_BOOSTERS + MAX_VOUCHERS, :]

        l_buy = self.buy_head(shop_h).squeeze(-1)                            # (B, 6)
        l_buy_use = self.buy_use_head(shop_h).squeeze(-1)                    # (B, 6)
        l_boost = self.booster_head(boost_h).squeeze(-1)                     # (B, 3)
        l_vouch = self.voucher_head(vouch_h).squeeze(-1)                     # (B, 2)
        l_sell = self.sell_head(owned_h).squeeze(-1)                         # (B, 8)

        sq = self.swap_q_proj(shop_h)                                        # (B, 6, Ds)
        sk = self.swap_k_proj(owned_h)                                       # (B, 8, Ds)
        swap_logits = torch.einsum("bsd,bod->bso", sq, sk) / math.sqrt(float(self.swap_dim)) + self.swap_owned_bias(
            owned_h
        ).squeeze(-1).unsqueeze(1)                                           # (B, 6, 8)

        raw_logits = torch.cat([l_next, l_reroll, l_buy, l_buy_use, l_boost, l_vouch, l_sell], dim=-1)
        legal = obs["legal_mask"].bool()
        masked_logits = raw_logits.masked_fill(~legal, -1e9)
        values = self.value_head(h[:, 4, :]).squeeze(-1)
        return masked_logits, swap_logits, values

    def forward(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        masked_logits, _, values = self.forward_policy(obs)
        return masked_logits, values


def collate_obs(obs_list: Sequence[Dict[str, np.ndarray]], device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    keys = obs_list[0].keys()
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        arr = np.stack([o[k] for o in obs_list], axis=0)
        out[k] = torch.from_numpy(arr).to(device)
    return out


def choose_shop_action(
    state: GameState,
    model: BalatroShopTransformer,
    deterministic: bool = True,
    shop_actions_taken: int = 0,
    max_shop_actions: int = 24,
    device: str = "cpu",
) -> Tuple[ShopDecision, int, float, float, Dict[str, np.ndarray]]:
    obs = ShopStateTokenizer.encode(state, shop_actions_taken=shop_actions_taken, max_shop_actions=max_shop_actions)
    batch = collate_obs([obs], device=device)
    model.eval()
    with torch.no_grad():
        logits, swap_logits, val = model.forward_policy(batch)
        if deterministic:
            act_idx = int(torch.argmax(logits[0]).item())
            dist = Categorical(logits=logits[0])
            logp = float(dist.log_prob(torch.tensor(act_idx, device=logits.device)).item())
        else:
            dist = Categorical(logits=logits[0])
            act_t = dist.sample()
            act_idx = int(act_t.item())
            logp = float(dist.log_prob(act_t).item())
        swap_sell_slot = -1
        if ACT_BUY_BASE <= act_idx < ACT_BUY_USE_BASE:
            shop_slot = act_idx - ACT_BUY_BASE
            sw_mask = obs["swap_sell_masks"][shop_slot]
            if sw_mask.any():
                sw_t = torch.from_numpy(sw_mask).to(logits.device)
                v_logits = swap_logits[0, shop_slot].masked_fill(~sw_t, -1e9)
                v_dist = Categorical(logits=v_logits)
                v_t = torch.argmax(v_logits) if deterministic else v_dist.sample()
                swap_sell_slot = int(v_t.item())
                logp += float(v_dist.log_prob(v_t).item())
        v = float(val[0].item())
    dec = ShopStateTokenizer.action_to_decision(state, act_idx, swap_sell_slot=swap_sell_slot)
    return dec, act_idx, logp, v, obs


def save_shop_policy(
    path: str | Path,
    model: BalatroShopTransformer,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "d_model": model.d_model,
            "nhead": model.nhead,
            "dim_feedforward": model.dim_feedforward,
            "num_layers": model.num_layers,
            "tokenizer_version": TOKENIZER_VERSION,
            "num_tokens": NUM_TOKENS,
            "meta": meta or {},
        },
        tmp,
    )
    os.replace(tmp, p)
    return p


def load_shop_policy(path: str | Path, device: str = "cpu") -> Tuple[BalatroShopTransformer, Dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    ver = ckpt.get("tokenizer_version")
    if ver != TOKENIZER_VERSION:
        raise ValueError(
            f"Incompatible shop policy tokenizer_version={ver!r}; expected {TOKENIZER_VERSION}"
        )
    model = BalatroShopTransformer(
        d_model=int(ckpt.get("d_model", 128)),
        nhead=int(ckpt.get("nhead", 4)),
        dim_feedforward=int(ckpt.get("dim_feedforward", 256)),
        num_layers=int(ckpt.get("num_layers", 4)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, dict(ckpt.get("meta", {}))
