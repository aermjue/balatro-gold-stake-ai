"""Pure virtual Balatro 1.0.1o state transitions & deterministic stratified real-pool samplers."""
from __future__ import annotations
import copy, math, random, zlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from balatro_ai.engine.cards import HAND_ORDER, ID_TO_RANK, RANK_BASE_CHIPS, SUITS, BlindInfo, ConsumableCard, GameState, HandInfo, JokerCard, PlayingCard, ShopItem, base_blind_amount
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.sim.catalog import BASE_HANDS, BLINDS, BOOSTERS, JOKERS, JOKERS_BY_RARITY, LEGENDARY_JOKERS, NORMAL_BOSSES, PLANET_KEYS, PLANETS, SHOP_EXCLUDED_JOKERS, SHOWDOWN_BOSSES, SPECTRAL_KEYS, SPECTRALS, TAROT_KEYS, TAROTS, VOUCHERS
from balatro_ai.solver_v2.fast_sim import _freeze_val, remaining_horizon
from balatro_ai.solver_v2.semantics import HAND_TO_PLANET, PLANET_HAND_MAP, SUIT_TAROTS, effective_interest_cap, expected_joker_econ_per_round, infer_primary_hand, joker_live_scalars, joker_semantic_vec
_XMULT_JOKERS = frozenset(k for k in JOKERS if joker_semantic_vec(k)[2] > 0.5)
_JOKER_ROLE: Dict[str, int] = {k: (0 if (v[2] > 0.5 or v[6] > 0.5) else (1 if v[7] > 0.5 else (2 if (v[3] > 0.5 or v[5] > 0.5) else (3 if (v[0] > 0.5 or v[1] > 0.5) else 4)))) for k in JOKERS for v in (joker_semantic_vec(k),)}
_PLAYED_ENH = frozenset({"c_justice", "c_magician", "c_empress", "c_heirophant", "c_lovers", "c_aura", "c_talisman"})
_TOP_TAIL_KEYS = frozenset({"c_death", "c_cryptid", "c_trance", "c_deja_vu", "c_chariot", "c_devil", "c_aura", "c_talisman"})
_BOT_TAIL_KEYS = frozenset({"c_hanged_man", "c_tower"})
_INC_ENH = ("m_bonus", "m_mult", "m_lucky", "m_wild")
_SUIT_Q_JOKERS = (("j_bloodstone", "Hearts", 14.0), ("j_arrowhead", "Spades", 10.0), ("j_onyx_agate", "Clubs", 10.0), ("j_rough_gem", "Diamonds", 8.0))
_STICKER_CELLS = ((0.28, 0.20, 0.35), (0.49, 0.85, 0.35), (0.70, 0.55, 0.35), (0.82, 0.20, 0.85), (0.91, 0.85, 0.85), (1.01, 0.55, 0.85))
_PLAY_FACE_J = ("j_photograph", "j_sock_and_buskin", "j_scary_face", "j_smiley", "j_business", "j_triboulet")
_RANK_BUILD_H = frozenset({"Pair", "Two Pair", "Three of a Kind", "Four of a Kind", "Full House", "Five of a Kind", "Flush House", "Flush Five"})
_ED_EXTRA = {"foil": 2, "holo": 3, "polychrome": 5, "negative": 5}
_ENH_POOL = ("m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky")
_SEALS = ("Gold", "Red", "Blue", "Purple")
_HAND_SIZE_DELTAS = {"j_juggler": 1, "j_troubadour": 2, "j_merry_andy": -1, "j_stuntman": -2}
_ENH_TAROTS = {"c_magician": "m_lucky", "c_empress": "m_mult", "c_heirophant": "m_bonus", "c_lovers": "m_wild", "c_chariot": "m_steel", "c_justice": "m_glass", "c_devil": "m_gold", "c_tower": "m_stone"}
_SEAL_SPECTRALS = {"c_trance": "Blue", "c_deja_vu": "Red", "c_medium": "Purple", "c_talisman": "Gold"}
_TAROT_ATTR = {**{k: ("enhancement", v) for k, v in _ENH_TAROTS.items()}, **{k: ("seal", v) for k, v in _SEAL_SPECTRALS.items()}, **{k: ("suit", v) for k, v in SUIT_TAROTS.items()}, "c_aura": ("edition", "foil")}
_TAROT_HIGHLIGHT = {"c_magician": (1, 2), "c_empress": (1, 2), "c_heirophant": (1, 2), "c_lovers": (1, 1), "c_chariot": (1, 1), "c_justice": (1, 1), "c_devil": (1, 1), "c_tower": (1, 1), "c_strength": (1, 2), "c_hanged_man": (1, 2), "c_death": (2, 2), "c_star": (1, 3), "c_moon": (1, 3), "c_sun": (1, 3), "c_world": (1, 3), "c_talisman": (1, 1), "c_aura": (1, 1), "c_deja_vu": (1, 1), "c_trance": (1, 1), "c_medium": (1, 1), "c_cryptid": (1, 1)}
_HAND_SPECTRALS = frozenset({"c_immolate", "c_sigil", "c_ouija", "c_familiar", "c_grim", "c_incantation"})
_HAND_ONLY_KEYS = frozenset(_TAROT_HIGHLIGHT) | _HAND_SPECTRALS
_SPAWN_SPECS = {"c_familiar": (3, (11, 12, 13)), "c_grim": (2, (14,)), "c_incantation": (4, (3, 6, 8, 10))}
_HAND_LEVEL_UP = {k: (int(v.get("l_chips", 15)), int(v.get("l_mult", 1))) for k, v in BASE_HANDS.items()}
_JOKER_GATES = {"j_stone": "m_stone", "j_steel_joker": "m_steel", "j_glass": "m_glass", "j_ticket": "m_gold", "j_lucky_cat": "m_lucky"}
_ZERO_MULT = frozenset({"j_green_joker", "j_ride_the_bus", "j_red_card", "j_flash", "j_spare_trousers", "j_ceremonial", "j_fortune_teller", "j_trousers", "j_supernova", "j_swashbuckler"})
_ZERO_XMULT = frozenset({"j_hologram", "j_constellation", "j_vampire", "j_lucky_cat", "j_madness", "j_glass", "j_obelisk", "j_campfire", "j_yorick", "j_hit_the_road"})
_FACE_Q_JOKERS = ("j_photograph", "j_sock_and_buskin", "j_scary_face", "j_smiley", "j_business", "j_reserved_parking")
_RANK_SYN_TABLE = (("j_baron", (13,), 25.0), ("j_shoot_the_moon", (12,), 20.0), ("j_triboulet", (12, 13), 25.0), ("j_wee", (2,), 25.0), ("j_hack", (2, 3, 4, 5), 12.0), ("j_fibonacci", (2, 3, 5, 8, 14), 10.0), ("j_scholar", (14,), 10.0))
_CAT_COST_TBLS = {"Joker": (JOKERS, 4), "Planet": (PLANETS, 3), "Spectral": (SPECTRALS, 4), "Tarot": (TAROTS, 3), "Booster": (BOOSTERS, 4), "Voucher": (VOUCHERS, 10)}
_V_DELTA = {"v_crystal_ball": ("consumable_slots", 1, 0), "v_paint_brush": ("hand_size", 1, 1), "v_palette": ("hand_size", 1, 1), "v_reroll_surplus": ("reroll_cost", -2, 0), "v_reroll_glut": ("reroll_cost", -2, 0)}
_V_RES = {"v_grabber": ("base_hands", "hands_left", 4), "v_nacho_tong": ("base_hands", "hands_left", 4), "v_wasteful": ("base_discards", "discards_left", 0), "v_recyclomancy": ("base_discards", "discards_left", 0)}
def is_legal_payment(state: GameState, cost: int) -> bool:
    """Return True if `state` can pay `cost` (`$0` free items and Credit Card debt allowed)."""
    return int(cost) <= 0 or (int(state.money) - int(cost) >= int(state.bankrupt_at))
def _disc(base_cost: int, pct: int) -> int: return max(1, int(math.floor((base_cost + 0.5) * (100 - pct) / 100.0))) if base_cost > 0 else 0
def _disc_pct(state: GameState) -> int: return 50 if state.has_voucher("v_liquidation") else (25 if state.has_voucher("v_clearance_sale") else max(0, min(90, int((state.targets or {}).get("discount_percent") or 0))))
def _has_showman(state: GameState) -> bool: return state.has_joker("j_ring_master") or state.has_joker("j_showman")
def _ante_chips(state: GameState, ante: int) -> int: return base_blind_amount(ante, int(state.stake)) * (2 if state.deck == "b_plasma" else 1)
def _init_joker_ability(key: str, raw_ab: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cdef = JOKERS.get(key, {}); cfg = cdef.get("config") or {}
    ab = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()} if isinstance(cfg, dict) else {}
    for rk, rv in (raw_ab or {}).items(): ab[rk] = {**ab["extra"], **rv} if (rk == "extra" and isinstance(rv, dict) and isinstance(ab.get("extra"), dict)) else (dict(rv) if isinstance(rv, dict) else rv)
    xm = ab.get("x_mult") if ab.get("x_mult") is not None else ab.get("Xmult", 1.0)
    ab.update(name=ab.get("name") or cdef.get("name", key), set="Joker", type=str(ab.get("type", "") or ""), effect=ab.get("effect") if ab.get("effect") is not None else cdef.get("effect", ""), mult=float(ab.get("mult", 0) or 0), t_mult=float(ab.get("t_mult", 0) or 0), t_chips=float(ab.get("t_chips", 0) or 0), x_mult=float(1.0 if xm is None else xm), h_size=int(ab.get("h_size", 0) or 0), d_size=int(ab.get("d_size", 0) or 0)); ab.pop("Xmult", None)
    if key == "j_swashbuckler" or (key in _ZERO_MULT and not raw_ab): ab["mult"] = 0.0
    if raw_ab:
        if key == "j_caino" and "caino_xmult" not in ab: ab["caino_xmult"] = ab["x_mult"]
        return ab
    ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
    if key in ("j_square", "j_runner", "j_wee", "j_castle"): ab["extra"] = {**ex, "chips": 0}
    elif key in _ZERO_XMULT:
        ab["x_mult"] = 1.0
        if key == "j_yorick": ab["yorick_discards"] = int(ex.get("discards", 23) or 23)
    elif key in ("j_caino", "j_invisible"): ab["caino_xmult" if key == "j_caino" else "invis_rounds"], ab["extra"] = (1.0 if key == "j_caino" else 0), (float if key == "j_caino" else int)(ab.get("extra", 1.0 if key == "j_caino" else 2) or (1.0 if key == "j_caino" else 2))
    elif key == "j_loyalty_card": ab["loyalty_remaining"] = int(ex.get("every", 5) or 5)
    elif key == "j_turtle_bean": hs = int(ex.get("h_size", 5) or 5); ab["h_size"], ab["extra"] = hs, {"h_size": hs, "h_mod": int(ex.get("h_mod", 1) or 1)}
    elif key == "j_todo_list": ab.setdefault("to_do_poker_hand", str(ex.get("poker_hand", "High Card") or "High Card"))
    return ab
def item_to_joker_card(item: ShopItem) -> Optional[JokerCard]:
    """Construct a normalized `JokerCard` from a Joker `ShopItem`."""
    if item is None or item.set != "Joker" or not item.key: return None
    jdef = JOKERS.get(item.key, {}); base_cat, cost, eternal = int(jdef.get("cost", 4) or 4) + _ED_EXTRA.get(item.edition or "", 0), int(item.cost), bool(item.eternal)
    ptally = (5 if item.perish_tally is None else int(item.perish_tally)) if item.perishable else item.perish_tally
    return JokerCard(index=0, sort_id=int(item.sort_id or 0), key=item.key, name=item.name or str(jdef.get("name", item.key)), rarity=int(jdef.get("rarity") or item.rarity or 1), cost=cost if (cost > 0 or item.rental) else base_cat, sell_cost=1 if item.rental else max(1, (cost if cost > 0 else base_cat) // 2), edition=item.edition, eternal=eternal, perishable=bool(item.perishable), perish_tally=ptally, rental=bool(item.rental), can_sell=not eternal, debuff=bool(item.perishable and ptally is not None and ptally <= 0), ability=_init_joker_ability(item.key, item.ability))
def _mut_j(jlist: List[JokerCard], copied: set[int], idx: int) -> JokerCard:
    if idx not in copied: jc = copy.copy(jlist[idx]); jc.ability = dict(jc.ability) if isinstance(jc.ability, dict) else {}; jlist[idx] = jc; copied.add(idx)
    return jlist[idx]
def _clone_joker_non_neg(j: JokerCard) -> JokerCard:
    cp = copy.copy(j); cp.ability = copy.deepcopy(j.ability) if isinstance(j.ability, dict) else {}; (cp.ability.__setitem__("invis_rounds", 0) if cp.key == "j_invisible" else None); (setattr(cp, "edition", None) if cp.edition == "negative" else None); return cp
def _sync_jokers(jlist: List[JokerCard], copied: set[int], joker_slots: int) -> None:
    tot_sell, sten_xm = sum(max(0, j.sell_cost) for j in jlist if not j.hidden), float(max(1, (int(joker_slots) - len(jlist)) + sum(1 for x in jlist if not x.hidden and x.key == "j_stencil")))
    for pos, j in enumerate(jlist, start=1):
        if j.index != pos: _mut_j(jlist, copied, pos - 1).index = pos
        if j.key in ("j_swashbuckler", "j_stencil"): _mut_j(jlist, copied, pos - 1).ability["mult" if j.key == "j_swashbuckler" else "x_mult"] = float(max(0, tot_sell - max(0, j.sell_cost))) if j.key == "j_swashbuckler" else sten_xm
def _scale_joker(jlist: List[JokerCard], copied: set[int], key: str, field: str, delta: float, default: float = 1.0, use_extra: bool = False) -> None:
    for i, j in enumerate(jlist):
        if not j.debuff and j.key == key:
            jc = _mut_j(jlist, copied, i); raw, ex_r = jc.ability.get(field, default), (jc.ability.get("extra", delta) if use_extra else delta)
            jc.ability[field] = round((float(raw) if (raw is not None and math.isfinite(float(raw))) else default) + (float(ex_r) if (isinstance(ex_r, (int, float)) and math.isfinite(float(ex_r))) else delta), 4)
def _remove_shop_item(items: Sequence[ShopItem], target: ShopItem) -> List[ShopItem]:
    if (rm := next((i for i, it in enumerate(items) if it is target or (target.sort_id and it.sort_id == target.sort_id) or (it.key == target.key and it.set == target.set and it.index == target.index)), -1)) < 0: return list(items)
    out = [copy.copy(it) if idx > rm else it for idx, it in enumerate(items) if idx != rm]
    for pos, it in enumerate(out, start=1):
        if pos > rm: it.index = pos
    return out
def _reprice_shop(nxt: GameState, astro_only: bool = False) -> None:
    pct, astro = _disc_pct(nxt), nxt.has_joker("j_astronomer")
    areas = [("shop_jokers", False, False), ("shop_boosters", True, False)] + ([] if astro_only else [("shop_vouchers", False, True)])
    for attr, is_b, is_v in areas:
        if not (area := getattr(nxt, attr)): continue
        out, changed = list(area), False
        for i, it in enumerate(out):
            is_pl = (it.set == "Planet") or (is_b and "celestial" in f"{it.name} {it.key}".lower())
            if it.rental or (astro_only and not is_pl) or (not astro_only and it.cost <= 0 and not (astro and is_pl)): continue
            edx = 0 if (is_b or is_v) else _ED_EXTRA.get(it.edition or "", 0)
            bc = (int(_CAT_COST_TBLS[it.set][0][it.key].get("cost", _CAT_COST_TBLS[it.set][1]) or _CAT_COST_TBLS[it.set][1]) + edx) if (it.set in _CAT_COST_TBLS and it.key in _CAT_COST_TBLS[it.set][0]) else ((4 + edx) if it.set in ("Default", "Enhanced") else int(it.cost))
            nc = 0 if (astro and is_pl and not is_v) else _disc(bc, pct)
            if nc != it.cost: out[i], changed = copy.copy(it), True; out[i].cost = nc
        if changed: setattr(nxt, attr, out)
def _apply_joker_passives(nxt: GameState, j: JokerCard, sign: int) -> None:
    if j.edition == "negative": nxt.joker_slots = max(0, int(nxt.joker_slots) + sign)
    if j.debuff: return
    if j.key == "j_credit_card": nxt.bankrupt_at = min(0, int(nxt.bankrupt_at) - 20 * sign)
    elif j.key == "j_chaos": nxt.free_rerolls = max(0, int(nxt.free_rerolls) + sign)
    elif j.key == "j_to_the_moon": nxt.interest_amount = max(1, int(nxt.interest_amount or 1) + sign)
    elif j.key == "j_oops": nxt.probabilities_normal = max(0.25, float(nxt.probabilities_normal or 1.0) * (2.0 if sign > 0 else 0.5))
    elif j.key == "j_troubadour" and int(nxt.base_hands or 0) > 0: nxt.base_hands = max(1, int(nxt.base_hands) - sign)
    elif j.key == "j_drunkard" and int(nxt.base_discards or 0) > 0: nxt.base_discards = max(0, int(nxt.base_discards) + sign)
    elif j.key == "j_merry_andy" and int(nxt.base_discards or 0) > 0: nxt.base_discards = max(0, int(nxt.base_discards) + 3 * sign)
    if not j.hidden:
        ab = j.ability if isinstance(j.ability, dict) else {}; ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
        if (hd := _HAND_SIZE_DELTAS.get(j.key, int(ab.get("h_size") or ex.get("h_size", 5) or 5) if j.key == "j_turtle_bean" else 0)):
            nxt.hand_size = max(1, int(nxt.hand_size) + sign * hd)
def _add_joker_cow(nxt: GameState, jlist: List[JokerCard], copied: set[int], new_j: JokerCard, count_buy: bool = True) -> bool:
    if len(jlist) >= int(nxt.joker_slots) and new_j.edition != "negative": return False
    jc = copy.copy(new_j); jc.ability, jc.index = (dict(jc.ability) if isinstance(jc.ability, dict) else {}), len(jlist) + 1
    jlist.append(jc); copied.add(len(jlist) - 1)
    if count_buy: nxt.jokers_purchased = int(nxt.jokers_purchased) + 1
    _apply_joker_passives(nxt, jc, 1); _sync_jokers(jlist, copied, nxt.joker_slots); return True
def _commit_joker_acquire(base_s: GameState, new_j: Optional[JokerCard], cost: int, shop_item: Optional[ShopItem] = None, dec_pack: bool = False) -> Optional[GameState]:
    if new_j is None or not is_legal_payment(base_s, cost) or (len(base_s.jokers) >= int(base_s.joker_slots) and new_j.edition != "negative"): return None
    nxt, jlist, copied = copy.copy(base_s), list(base_s.jokers), set(); nxt.money = int(base_s.money) - int(cost)
    _add_joker_cow(nxt, jlist, copied, new_j, count_buy=True); nxt.jokers = jlist
    if shop_item is not None:
        nxt.shop_jokers = _remove_shop_item(base_s.shop_jokers, shop_item)
        if new_j.key == "j_astronomer" and not new_j.debuff: _reprice_shop(nxt, astro_only=True)
    if dec_pack: nxt.pack_choices_left = max(0, int(base_s.pack_choices_left) - 1); (setattr(nxt, "hand", []) if nxt.pack_choices_left <= 0 and nxt.state_name != "SELECTING_HAND" else None)
    return nxt
def _add_playing_card_cow(state: GameState, nc: PlayingCard, cost: int = 0, shop_item: Optional[ShopItem] = None, dec_pack: bool = False, sort_base: int = 920000) -> Optional[GameState]:
    if not is_legal_payment(state, cost): return None
    nxt, card_cp, jlist, copied = copy.copy(state), copy.copy(nc), list(state.jokers), set()
    card_cp.sort_id = card_cp.sort_id or (sort_base + len(state.full_deck))
    _scale_joker(jlist, copied, "j_hologram", "x_mult", 0.25, 1.0)
    nxt.money, nxt.full_deck, nxt.jokers = int(state.money) - int(cost), [*state.full_deck, card_cp], jlist
    if shop_item is not None: nxt.shop_jokers = _remove_shop_item(state.shop_jokers, shop_item)
    if dec_pack: nxt.pack_choices_left = max(0, int(state.pack_choices_left) - 1); (setattr(nxt, "hand", []) if nxt.pack_choices_left <= 0 and nxt.state_name != "SELECTING_HAND" else None)
    return nxt
def apply_sell_joker(state: GameState, joker_idx: int, _clone_ovr: Optional[JokerCard] = None) -> Optional[GameState]:
    """Sell `state.jokers[joker_idx]`, rejecting Eternal or unsellable jokers."""
    if not (0 <= joker_idx < len(state.jokers)) or state.jokers[joker_idx].eternal or not state.jokers[joker_idx].can_sell: return None
    tgt, nxt = state.jokers[joker_idx], copy.copy(state)
    nxt.money, jlist, copied = int(state.money) + int(tgt.sell_cost), [j for i, j in enumerate(state.jokers) if i != joker_idx], set()
    _apply_joker_passives(nxt, tgt, -1); in_h = state.state_name == "SELECTING_HAND"; dis_luch = in_h and (not tgt.debuff) and tgt.key == "j_luchador" and state.blind.boss and not state.blind.disabled
    if dis_luch or (in_h and state.blind.key == "bl_final_leaf" and not state.blind.disabled):
        bcp = copy.copy(state.blind); bcp.disabled = True
        if dis_luch:
            bcp.only_hand = None
            if bcp.key in ("bl_wall", "bl_final_vessel"): bcp.chips_needed = int(_ante_chips(state, int(state.ante)) * 2)
            elif bcp.key == "bl_water" and not any(not j.debuff and not j.hidden and j.key == "j_burglar" for j in jlist):
                bd = int(nxt.base_discards) if nxt.base_discards > 0 else ((2 if int(nxt.stake) >= 5 else 3) + int(nxt.deck == "b_red") + sum(1 if j.key == "j_drunkard" else 3 for j in jlist if not j.debuff and not j.hidden and j.key in ("j_drunkard", "j_merry_andy")))
                nxt.discards_left = max(int(nxt.discards_left), max(0, bd - int(nxt.discards_used or 0)))
            elif bcp.key == "bl_needle":
                bh = (int(nxt.base_hands) if nxt.base_hands > 0 else (4 + int(nxt.deck == "b_blue") - int(nxt.deck == "b_black") - sum(1 for j in jlist if not j.debuff and not j.hidden and j.key == "j_troubadour"))) + 3 * sum(1 for j in jlist if not j.debuff and not j.hidden and j.key == "j_burglar")
                nxt.hands_left = max(int(nxt.hands_left), max(1, bh - int(nxt.hands_played or 0)))
            elif bcp.key == "bl_manacle": nxt.hand_size = int(nxt.hand_size or 8) + 1
            for ji, j in enumerate(jlist):
                per_dead = j.perishable and j.perish_tally is not None and j.perish_tally <= 0
                if j.hidden or (bcp.key == "bl_final_heart" and j.debuff and not per_dead): jc = _mut_j(jlist, copied, ji); jc.hidden = False; jc.debuff = jc.debuff if (bcp.key != "bl_final_heart" or per_dead) else False
        if nxt.hand and any(c.debuff or c.hidden or c.forced_selection for c in nxt.hand): nxt.hand = [copy.copy(c) if (c.debuff or c.hidden or c.forced_selection) else c for c in nxt.hand]; [setattr(c, "debuff", False) or setattr(c, "hidden", False) or setattr(c, "forced_selection", False) for c in nxt.hand]
        for attr in ("full_deck", "remaining_deck"):
            if (dk := getattr(nxt, attr)) and any(c.debuff for c in dk): nd = [copy.copy(c) if c.debuff else c for c in dk]; [setattr(c, "debuff", False) for c in nd]; setattr(nxt, attr, nd)
        nxt.blind = bcp
    if not tgt.debuff and tgt.key == "j_diet_cola": nxt.tags = [*state.tags, "tag_double"]
    elif not tgt.debuff and tgt.key == "j_invisible" and jlist and len(jlist) < int(nxt.joker_slots):
        ab = tgt.ability if isinstance(tgt.ability, dict) else {}
        if int(ab.get("invis_rounds", 0) or 0) >= int(ab.get("extra", 2) or 2):
            best = _clone_ovr if _clone_ovr is not None else max([o for o in jlist if o.key != "j_invisible"] or jlist, key=lambda o: (joker_live_scalars(o, nxt, infer_primary_hand(nxt)[0])[2], joker_live_scalars(o, nxt, infer_primary_hand(nxt)[0])[1], o.rarity, o.sell_cost))
            _add_joker_cow(nxt, jlist, copied, _clone_joker_non_neg(best), count_buy=False)
    _scale_joker(jlist, copied, "j_campfire", "x_mult", 0.25, 1.0); _sync_jokers(jlist, copied, nxt.joker_slots); nxt.jokers = jlist
    if tgt.key == "j_astronomer": _reprice_shop(nxt, astro_only=True)
    return nxt
def expand_sell_joker_branches(state: GameState, joker_idx: int, nxt_raw: Optional[GameState] = None) -> List[Tuple[float, GameState]]:
    """Expand uniform copy branches when selling a ready `j_invisible`."""
    if (nr := apply_sell_joker(state, joker_idx) if nxt_raw is None else nxt_raw) is None: return []
    tgt = state.jokers[joker_idx]; ab = tgt.ability if isinstance(tgt.ability, dict) else {}; rem = [j for i, j in enumerate(state.jokers) if i != joker_idx]
    if not tgt.debuff and tgt.key == "j_invisible" and len(rem) > 1 and len(rem) < max(0, int(state.joker_slots) - int(tgt.edition == "negative")) and int(ab.get("invis_rounds", 0) or 0) >= int(ab.get("extra", 2) or 2):
        return [(1.0 / len(rem), s) for o in rem if (s := apply_sell_joker(state, joker_idx, o)) is not None] or [(1.0, nr)]
    return [(1.0, nr)]
def apply_buy_joker(state: GameState, item: ShopItem, sell_victim_idx: Optional[int] = None) -> Optional[GameState]:
    """Buy a Joker `ShopItem`, optionally selling non-Eternal `sell_victim_idx` first."""
    return None if (base_s := apply_sell_joker(state, sell_victim_idx) if sell_victim_idx is not None else state) is None else _commit_joker_acquire(base_s, item_to_joker_card(item), item.cost, shop_item=item)
def _can_use_consumable(state: GameState, key: str, cset: str = "", from_shop: bool = False, hand_len: Optional[int] = None) -> bool:
    if cset == "Planet" or key in PLANETS or key == "c_black_hole": return True
    hl, emp_h = (len(state.hand) if hand_len is None else hand_len), (hand_len is None and state.state_name == "SELECTING_HAND")
    if key == "c_aura": return hl >= 1 and any(c.edition is None and not c.hidden for c in (state.hand if (hand_len is None or state.hand) else state.full_deck))
    if emp_h and key in ("c_immolate", "c_hanged_man"): return hl > (5 if key == "c_immolate" else 1)
    if key in _TAROT_HIGHLIGHT or key in _HAND_SPECTRALS: return hl >= (_TAROT_HIGHLIGHT[key][0] if key in _TAROT_HIGHLIGHT else 2)
    if key == "c_fool": return bool(state.last_tarot_planet and state.last_tarot_planet != "c_fool") and (len(state.consumables) + from_shop <= int(state.consumable_slots))
    if key in ("c_emperor", "c_high_priestess"): return len(state.consumables) < int(state.consumable_slots) if from_shop else True
    if key in ("c_judgement", "c_wraith", "c_soul"): return len(state.jokers) < int(state.joker_slots)
    if key in ("c_wheel_of_fortune", "c_ectoplasm", "c_hex"): return any(j.edition is None for j in state.jokers)
    return (bool(state.jokers) and int(state.joker_slots) > 1 and len(state.jokers) < int(state.joker_slots)) if key == "c_ankh" else True
def _make_cons_card(key: str, edition: Optional[str] = None, cost_ovr: Optional[int] = None) -> ConsumableCard:
    cset, tbl = ("Planet", PLANETS) if key in PLANETS else (("Spectral", SPECTRALS) if key in SPECTRALS else ("Tarot", TAROTS))
    cdef = tbl.get(key, {"name": key, "cost": 3}); mh, xh = _TAROT_HIGHLIGHT.get(key, (0, 0))
    eff_c = int(cost_ovr) if (cost_ovr is not None and cost_ovr > 0) else (int(cdef.get("cost", 3) or 3) + _ED_EXTRA.get(edition or "", 0))
    return ConsumableCard(index=0, sort_id=0, key=key, set=cset, name=str(cdef.get("name", key)), cost=eff_c, sell_cost=max(1, eff_c // 2), edition=edition, min_highlighted=mh, max_highlighted=xh, can_use=True)
def _level_hand_cow(hands: Dict[str, HandInfo], hname: str, delta: int) -> None:
    bh = BASE_HANDS.get(hname, {})
    h = copy.copy(hands[hname]) if hname in hands else HandInfo(name=hname, visible=True, level=1, chips=int(bh.get("chips", 10)), mult=int(bh.get("mult", 1)), l_chips=int(bh.get("l_chips", 15)), l_mult=int(bh.get("l_mult", 1)))
    lc, lm = _HAND_LEVEL_UP.get(hname, (h.l_chips or 15, h.l_mult or 1)); nlv = max(1, int(h.level) + delta); diff = nlv - int(h.level)
    h.visible, h.level, h.chips, h.mult = True, nlv, max(5, int(h.chips) + lc * diff), max(1, int(h.mult) + lm * diff); hands[hname] = h
def _visible_planets(state: GameState) -> List[str]: return [pk for pk in PLANET_KEYS if (hi := state.hands.get(PLANET_HAND_MAP.get(pk, ""))) is not None and hi.visible] or PLANET_KEYS[:9]
def _eligible_jokers(state: GameState, rarity: int, extra_owned: Iterable[str] = ()) -> List[str]:
    owned = set() if _has_showman(state) else ({j.key for j in state.jokers} | {it.key for it in state.shop_jokers if it.key} | set(extra_owned))
    extinct = bool(state.raw.get("gros_michel_extinct")) if isinstance(state.raw, dict) else False
    for r in (rarity, 1):
        pool = [k for k in JOKERS_BY_RARITY.get(r, ()) if k not in owned and not (k == "j_gros_michel" and extinct) and ((req := _JOKER_GATES.get(k)) is None or any(c.enhancement == req for c in state.full_deck)) and (k not in SHOP_EXCLUDED_JOKERS or (k == "j_cavendish" and extinct))]
        if pool: return pool
    return ["j_joker"]
_BOSS_DEBUFF_SUIT = {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}
_FIN_HAND_BUFF_TAROTS = frozenset({"c_justice", "c_chariot", "c_heirophant", "c_empress", "c_magician"})
def _no_future_rounds(state: GameState) -> bool: return remaining_horizon(state)[0] == 0 or (state.state_name == "SELECTING_HAND" and int(state.ante) >= 8 and bool(state.blind.boss))
def _has_cash_scaler(state: GameState) -> bool:
    is_h = state.effective_blind_active() and (state.blind.key == "bl_final_heart" or state.blind.name == "Crimson Heart")
    return any(not j.hidden and j.key in ("j_bull", "j_bootstraps") and (not j.debuff or (is_h and not (j.perishable and j.perish_tally is not None and j.perish_tally <= 0))) for j in state.jokers)
def _suit_boss_debuffs(state: GameState, suit: str) -> bool:
    if not state.effective_blind_active() or state.has_joker("j_chicot") or not (ds := _BOSS_DEBUFF_SUIT.get(state.blind.key, "")): return False
    return suit == ds or (state.has_joker("j_smeared") and (suit in ("Hearts", "Diamonds")) == (ds in ("Hearts", "Diamonds")))
def _can_undeb_suit_tarot(state: GameState, key: str) -> bool: return key in SUIT_TAROTS and state.effective_blind_active() and not state.has_joker("j_chicot") and state.blind.key in _BOSS_DEBUFF_SUIT and not _suit_boss_debuffs(state, SUIT_TAROTS[key])
def _refresh_card_debuff(state: GameState, c: PlayingCard) -> None:
    if not state.effective_blind_active() or state.has_joker("j_chicot"): return
    bk = state.blind.key
    if (ds := _BOSS_DEBUFF_SUIT.get(bk)): c.debuff = c.is_suit(ds, smeared=state.has_joker("j_smeared"), ignore_debuff=True, flush_calc=False)
    elif bk == "bl_plant": c.debuff = c.is_face(pareidolia=state.has_joker("j_pareidolia"), ignore_debuff=True)
def _live_jk(state: GameState) -> set[str]: return {j.key for j in state.jokers if not j.hidden and not j.debuff} if state.jokers else set()
def _card_copy_q(c: PlayingCard, state: GameState, ph: str, ds: str, jks: Optional[set[str]] = None, rk_cnt: Optional[Dict[int, int]] = None, dev_r: Optional[int] = None) -> float:
    if c.hidden: return -50.0
    jk, dr = (_live_jk(state) if jks is None else jks), (remaining_horizon(state)[0] if dev_r is None else dev_r)
    z_hor = (dr == 0) or (state.state_name == "SELECTING_HAND" and int(state.ante) >= 8 and bool(state.blind.boss)); gs_ok = (not z_hor) or _has_cash_scaler(state)
    blue_s = 0.0 if z_hor else {1: 0.58, 2: 0.82, 3: 0.90}.get(dr, 1.0)
    hv, stone_v = ("j_vampire" in jk), (18.0 if state.deck == "b_plasma" else 0.0) + (12.0 if "j_stone" in jk else 0.0)
    purp_v = 0.0 if (z_hor and state.state_name == "SELECTING_HAND" and int(state.discards_left) == 0) else 34.0
    sc = {"Blue": 78.0 * blue_s, "Purple": purp_v, "Red": 30.0, "Gold": 26.0 if gs_ok else 0.0}.get(c.seal or "", 0.0) + {"polychrome": 42.0, "holo": 26.0, "foil": 20.0}.get(c.edition or "", 0.0) + {"m_steel": 14.0 if hv else 30.0, "m_glass": 14.0 if hv else 28.0, "m_gold": 0.0 if z_hor else (16.0 + (14.0 if "j_ticket" in jk else 0.0)), "m_lucky": 22.0 if "j_lucky_cat" in jk else 14.0, "m_mult": 10.0, "m_bonus": 9.0, "m_wild": 8.0, "m_stone": stone_v if stone_v > 0.0 else -4.0}.get(c.enhancement, 0.0) + (22.0 if (c.seal == "Red" and (c.is_steel or c.is_glass) and not hv) else 0.0)
    if "j_mime" in jk: sc += (15.0 if c.is_steel else 0.0) + (12.0 * blue_s if c.seal == "Blue" else 0.0) + (0.0 if z_hor else (8.0 if c.is_gold else 0.0))
    if c.is_stone: return sc
    rid = int(c.rank_id or 0)
    if 2 <= rid <= 14 and (cnt_r := (rk_cnt.get(rid, 0) if rk_cnt is not None else (sum(1 for x in state.full_deck if not x.hidden and not x.is_stone and x.rank_id == rid) if state.full_deck else 0))) > 4: sc += (3.0 if ph in _RANK_BUILD_H else 1.5) * min(10, cnt_r - 4)
    if jk:
        sc += sum(v for k, rs, v in _RANK_SYN_TABLE if rid in rs and k in jk) + (10.0 if rid == 9 and "j_cloud_9" in jk else (12.0 if rid == 11 and "j_hit_the_road" in jk else 0.0)) + sum(v for k, sn, v in _SUIT_Q_JOKERS if k in jk and (c.suit == sn or c.is_wild))
        if "j_idol" in jk and (ir := (state.targets or {}).get("idol_rank")) and (isu := (state.targets or {}).get("idol_suit")) and c.rank == ir and c.is_suit(isu, smeared="j_smeared" in jk, ignore_debuff=True): sc += 30.0
        if rid in (11, 12, 13): sc += -15.0 if "j_ride_the_bus" in jk else (12.0 if any(k in jk for k in _FACE_Q_JOKERS) else 0.0)
    if "j_blackboard" in jk and not c.is_wild: sc += 10.0 if c.suit in ("Spades", "Clubs") else -10.0
    elif (ph in ("Flush", "Straight Flush", "Flush House", "Flush Five") or state.deck == "b_checkered") and (c.suit == ds or c.is_wild): sc += 12.0
    return sc + 0.3 * rid + float(rid in (13, 14))
def _enh_target_q(c: PlayingCard, key: str, state: GameState, ph: str, ds: str, rk_cnt: Dict[int, int], h_rks: Dict[int, int], jks: Optional[set[str]] = None) -> float:
    if c.hidden: return -80.0
    jk, z_hor = (_live_jk(state) if jks is None else jks), _no_future_rounds(state); gs_ok = (not z_hor) or _has_cash_scaler(state)
    rid, is_pl = (0 if c.is_stone else int(c.rank_id or 0)), ((key in _PLAYED_ENH) or (key == "c_devil" and "j_ticket" in jk))
    enh_pen = ((0.0 if z_hor else -25.0) if c.is_gold else (-12.0 if c.enhancement in ("m_bonus", "m_mult", "m_wild", "m_lucky") else 0.0)) if key in ("c_chariot", "c_justice", "c_devil") else 0.0
    if is_pl:
        pn = max(float(state.probabilities_normal or 1.0), float(2 ** sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_oops"))) if ("j_oops" in jk or float(state.probabilities_normal or 1.0) >= 2.0) else 1.0
        sc = {"Blue": 0.0 if z_hor else -60.0, "Purple": 0.0 if (z_hor and state.state_name == "SELECTING_HAND" and int(state.discards_left) == 0) else -60.0, "Red": 35.0, "Gold": ((-35.0 if pn >= 2.0 else -12.0) if key == "c_justice" else 18.0) if gs_ok else 0.0}.get(c.seal or "", 0.0) + {"polychrome": 35.0, "holo": 22.0, "foil": 16.0}.get(c.edition or "", 0.0) + enh_pen - (35.0 if key == "c_talisman" and c.is_glass else 0.0)
        if not c.is_stone:
            sc += sum(v for k, rs, v in _RANK_SYN_TABLE[2:] if rid in rs and k in jk) + ((-18.0 if "j_ride_the_bus" in jk else (18.0 if any(k in jk for k in _PLAY_FACE_J) else 0.0)) if rid in (11, 12, 13) else 0.0) - (12.0 if rid == 13 and "j_baron" in jk and "j_triboulet" not in jk else (10.0 if rid == 12 and "j_shoot_the_moon" in jk and "j_triboulet" not in jk else 0.0))
            if (ph in ("Flush", "Straight Flush", "Flush House", "Flush Five") or state.deck == "b_checkered") and ((c.suit != ds and not c.is_wild) if key == "c_lovers" else (c.suit == ds or c.is_wild)): sc += 14.0
            if ph in _RANK_BUILD_H: sc += 3.5 * rk_cnt.get(rid, 0) + (6.0 if h_rks.get(rid, 0) >= 2 else 0.0)
        return sc + 0.3 * rid + float(rid in (13, 14))
    sc = ({"m_steel": 100.0, "m_gold": 0.0 if z_hor else 65.0, "m_glass": -65.0, "m_lucky": -25.0, "m_mult": -20.0, "m_bonus": -15.0}.get(c.enhancement, 0.0) - (20.0 if c.edition else 0.0)) if key == "c_trance" else ({"Blue": 0.0 if z_hor else 55.0, "Red": 40.0, "Purple": -60.0, "Gold": -15.0 if gs_ok else 0.0}.get(c.seal or "", 0.0) - (10.0 if c.edition else 0.0) + enh_pen)
    if not c.is_stone:
        sc += (35.0 if rid == 13 and "j_baron" in jk else 0.0) + (30.0 if rid == 12 and "j_shoot_the_moon" in jk else 0.0) + (15.0 if rid in (11, 12, 13) and "j_reserved_parking" in jk else 0.0) + ((25.0 if c.suit in ("Spades", "Clubs") else -35.0) if ("j_blackboard" in jk and not c.is_wild) else 0.0) - (22.0 if (rid in (11, 12, 13) and any(k in jk for k in ("j_photograph", "j_sock_and_buskin", "j_scary_face", "j_smiley", "j_triboulet")) and not (rid == 13 and "j_baron" in jk) and not (rid == 12 and "j_shoot_the_moon" in jk)) else 0.0) - (15.0 if rid == 2 and "j_wee" in jk else (10.0 if 2 <= rid <= 5 and "j_hack" in jk else 0.0)) + (12.0 if rid in (11, 12, 13) and "j_ride_the_bus" in jk else 0.0) - (10.0 if (ph in ("Flush", "Straight Flush", "Flush House", "Flush Five") or state.deck == "b_checkered") and c.suit == ds else 0.0) - (2.0 * rk_cnt.get(rid, 0) if ph in _RANK_BUILD_H and not (rid == 13 and "j_baron" in jk) and not (rid == 12 and "j_shoot_the_moon" in jk) else 0.0)
    return sc + (0.2 * rid if (key in ("c_chariot", "c_devil") and "j_raised_fist" in jk) else -0.3 * rid)
def _vis_card(c: PlayingCard) -> bool: return (not c.hidden) and (c.is_stone or 2 <= int(c.rank_id or 0) <= 14)
def _strength_delta(state: GameState, r: int, deck_rk: Dict[int, int], jks: Optional[set[str]] = None) -> float:
    jk = _live_jk(state) if jks is None else jks; nr, anti_f, has_f = (2 if r >= 14 else r + 1), ("j_ride_the_bus" in jk or (state.effective_blind_active() and state.blind.key == "bl_plant")), any(k in jk for k in _FACE_Q_JOKERS)
    _rv = lambda x: sum(v for k, rs, v in _RANK_SYN_TABLE if x in rs and k in jk) + (10.0 if x == 9 and "j_cloud_9" in jk else (12.0 if x == 11 and "j_hit_the_road" in jk else 0.0)) + ((-25.0 if anti_f else (14.0 if has_f else 0.0)) if x in (11, 12, 13) else 0.0) + 3.0 * deck_rk.get(x, 0) + 0.4 * x
    return _rv(nr) - _rv(r) - (25.0 if r == 14 and "j_wee" not in jk else 0.0)
def _destroy_val(c: PlayingCard, state: GameState, ph: str, ds: str, hc: bool, par: bool, hg: bool, jks: Optional[set[str]] = None, rk_cnt: Optional[Dict[int, int]] = None, dev_r: Optional[int] = None) -> float:
    return 8.0 - _card_copy_q(c, state, ph, ds, jks, rk_cnt, dev_r) - 50.0 * bool(c.seal) - 45.0 * bool(c.edition) - (35.0 if (c.is_steel or c.is_gold or (c.is_glass and not hg)) else (15.0 if (c.enhancement != "none" and not (c.is_glass and hg)) else 0.0)) + (80.0 if (hc and c.is_face(pareidolia=par, ignore_debuff=True)) else 0.0) + (90.0 if (hg and c.is_glass) else 0.0)
def _deck_rank_counts(cards: Sequence[PlayingCard]) -> Dict[int, int]:
    d: Dict[int, int] = {}
    for c in cards:
        if not c.hidden and not c.is_stone and 2 <= int(c.rank_id or 0) <= 14: d[c.rank_id] = d.get(c.rank_id, 0) + 1
    return d
def pick_best_consumable_targets(state: GameState, key: str, card_pool: Sequence[PlayingCard]) -> List[int]:
    """Return optimal 1-based target indices into `card_pool` for targeted Tarots/Spectrals."""
    if key not in _TAROT_HIGHLIGHT or len(card_pool) < _TAROT_HIGHLIGHT[key][0]: return []
    min_h, max_h = _TAROT_HIGHLIGHT[key]; ph, ds = infer_primary_hand(state); jks, idxs = _live_jk(state), [int(c.index) for c in card_pool]
    items = [(t, c) for t, c in zip(idxs if (all(i >= 1 for i in idxs) and len(set(idxs)) == len(idxs)) else range(1, len(card_pool) + 1), card_pool) if _vis_card(c)]
    if len(items) < min_h: return []
    dev_r = remaining_horizon(state)[0]; rk_f = _deck_rank_counts(state.full_deck) if state.full_deck else {}
    z_hor = (dev_r == 0) or (state.state_name == "SELECTING_HAND" and int(state.ante) >= 8 and bool(state.blind.boss)); dead_s = ("Blue",) if ((not z_hor) or _has_cash_scaler(state)) else ("Blue", "Gold")
    _live_s = lambda c: bool(c.seal) and not (z_hor and c.seal in dead_s) and not (z_hor and state.state_name == "SELECTING_HAND" and int(state.discards_left) == 0 and c.seal == "Purple")
    _trash = lambda c: -_card_copy_q(c, state, ph, ds, jks, rk_f, dev_r) - 50.0 * _live_s(c) - 45.0 * bool(c.edition) - (35.0 if (c.is_steel or c.is_glass or (not z_hor and c.is_gold)) else (15.0 if (c.enhancement != "none" and not (z_hor and c.is_gold)) else 0.0))
    if key == "c_death":
        rk_d = rk_f or _deck_rank_counts(card_pool)
        bi = max([i for i in range(len(items)) if not items[i][1].debuff] or list(range(len(items))), key=lambda i: _card_copy_q(items[i][1], state, ph, ds, jks, rk_d, dev_r))
        return [items[max((i for i in range(len(items)) if i != bi), key=lambda i: _trash(items[i][1]))][0], items[bi][0]]
    if key == "c_hanged_man":
        eff_m = min(max_h, max(0, len(card_pool) - 1)) if state.state_name == "SELECTING_HAND" else max_h
        if eff_m < min_h: return []
        hc, par, hg = "j_caino" in jks, "j_pareidolia" in jks, "j_glass" in jks
        non_tr = [(t, c) for t, c in items if not c.seal and not c.edition and not c.is_steel and not c.is_gold and (hg or not c.is_glass)]
        ok = [(t, dv) for t, c in non_tr if (dv := _destroy_val(c, state, ph, ds, hc, par, hg, jks, rk_f, dev_r)) > 0.0]
        res = [t for t, _ in sorted(ok, key=lambda x: x[1], reverse=True)[:eff_m]]
        if state.state_name != "SELECTING_HAND":
            if len(res) < eff_m and (rem_nt := [(t, c) for t, c in non_tr if t not in res]): res.extend(t for t, _ in sorted(rem_nt, key=lambda tc: _card_copy_q(tc[1], state, ph, ds, jks, rk_f, dev_r))[: eff_m - len(res)])
            return res or [min(items, key=lambda tc: -_destroy_val(tc[1], state, ph, ds, hc, par, hg, jks, rk_f, dev_r))[0]]
        return res
    if key == "c_strength":
        if not (pool := [(t, c) for t, c in items if not c.is_stone and 2 <= int(c.rank_id or 0) <= 14]): return []
        dk = rk_f or _deck_rank_counts(card_pool); sc_s = sorted(((t, _strength_delta(state, int(c.rank_id), dk, jks)) for t, c in pool), key=lambda x: x[1], reverse=True)
        return [t for t, _ in ([x for x in sc_s if x[1] > 0.0][:max_h] or sc_s[:1])]
    if key in SUIT_TAROTS:
        ts, hbb = SUIT_TAROTS[key], "j_blackboard" in jks; cands = [(t, c) for t, c in items if not c.is_stone and not c.is_wild and c.suit != ts] or items
        if hbb and ts in ("Spades", "Clubs"): return [t for t, _ in sorted(cands, key=lambda tc: (80.0 if tc[1].suit in ("Hearts", "Diamonds") else -40.0) + _card_copy_q(tc[1], state, ph, ds, jks, rk_f, dev_r), reverse=True)[:max_h]]
        if ts == ds: return [t for t, _ in sorted(cands, key=lambda tc: _card_copy_q(tc[1], state, ph, ds, jks, rk_f, dev_r), reverse=True)[:max_h]]
        return [t for t, _ in sorted(cands, key=lambda tc: -100.0 * (tc[1].suit == ds or (hbb and tc[1].suit in ("Spades", "Clubs"))) + _trash(tc[1]), reverse=True)[:1]]
    live_it = [(t, c) for t, c in items if not c.debuff] or items
    rk_cnt, h_rks = (rk_f or _deck_rank_counts(card_pool), _deck_rank_counts([c for _, c in items])) if ph in _RANK_BUILD_H else ({}, {})
    if key in _ENH_TAROTS:
        tgt_e = _ENH_TAROTS[key]
        if key in ("c_chariot", "c_justice", "c_devil"):
            pool = [(t, c) for t, c in live_it if c.enhancement != tgt_e and not c.is_steel and not c.is_glass and not (not z_hor and key != "c_chariot" and c.is_gold)] or live_it
            return [t for t, _ in sorted(pool, key=lambda tc: _enh_target_q(tc[1], key, state, ph, ds, rk_cnt, h_rks, jks), reverse=True)[:max_h]]
        pool = [(t, c) for t, c in live_it if not c.is_steel and not c.is_glass and c.enhancement != tgt_e and not (not z_hor and c.is_gold)] or live_it
        return [t for t, _ in sorted(pool, key=lambda tc: (tc[1].enhancement == "none" or (z_hor and tc[1].is_gold), _trash(tc[1]) if key == "c_tower" else _enh_target_q(tc[1], key, state, ph, ds, rk_cnt, h_rks, jks)), reverse=True)[:max_h]]
    if key in _SEAL_SPECTRALS: return [max([(t, c) for t, c in live_it if not c.seal] or live_it, key=lambda tc: _trash(tc[1]) if key == "c_medium" else (_enh_target_q(tc[1], key, state, ph, ds, rk_cnt, h_rks, jks) if key in ("c_trance", "c_talisman") else _card_copy_q(tc[1], state, ph, ds, jks, rk_f, dev_r)))[0]]
    pool = ([(t, c) for t, c in live_it if c.edition is None] or [(t, c) for t, c in items if c.edition is None]) if key == "c_aura" else live_it
    return [max(pool, key=lambda tc: _enh_target_q(tc[1], "c_aura", state, ph, ds, rk_cnt, h_rks, jks) if key == "c_aura" else _card_copy_q(tc[1], state, ph, ds, jks, rk_f, dev_r))[0]] if pool else []
def _has_straight_rks(rks: set[int], req_fl: int, max_gap: int) -> bool:
    seq = 0; last = -1
    for r in range(14, 0, -1):
        if (14 if r == 1 else r) in rks:
            seq, last = (seq + 1, r) if (last < 0 or 1 <= last - r <= max_gap) else (1, r)
            if seq >= req_fl: return True
    return False
def pick_in_round_targets(state: GameState, key: str, best_pi: Sequence[int], best_sc_pi: Sequence[int], imm_base: float, rem: float) -> List[List[int]]:
    """Return legal 1-based target option(s) for SELECTING_HAND with Cerulean Bell & hand-aware lethal targeting."""
    hand = state.hand
    if key not in _TAROT_HIGHLIGHT or len(hand) < _TAROT_HIGHLIGHT[key][0]: return []
    min_h, max_h = _TAROT_HIGHLIGHT[key]; idxs = [int(c.index) if int(c.index or 0) >= 1 else i + 1 for i, c in enumerate(hand)]
    forced_i = [i for i, c in enumerate(hand) if c.forced_selection]; forced = [idxs[i] for i in forced_i]
    if len(forced) > max_h or any(not _vis_card(hand[i]) or (key == "c_strength" and hand[i].is_stone) or (key == "c_aura" and hand[i].edition is not None) for i in forced_i): return []
    ph, ds = infer_primary_hand(state); play_s, sc_s, par, z_hor, has_rf = set(best_pi), set(best_sc_pi), state.has_joker("j_pareidolia"), _no_future_rounds(state), state.has_joker("j_raised_fist")
    dead_s = ("Blue",) if ((not z_hor) or _has_cash_scaler(state)) else ("Blue", "Gold")
    _live_s = lambda c: bool(c.seal) and not (z_hor and c.seal in dead_s) and not (z_hor and int(state.discards_left) == 0 and c.seal == "Purple")
    def _fix(ts: List[int]) -> List[int]:
        cap_h = min(max_h, max(0, len(hand) - 1)) if (key == "c_hanged_man" and state.state_name == "SELECTING_HAND") else max_h
        if not ts or cap_h < min_h or len(forced) > cap_h: return []
        if not forced or (set(forced).issubset(set(ts)) and min_h <= len(ts) <= cap_h): return ts[:cap_h]
        if cap_h == 1: return list(forced)
        if key == "c_death":
            f, fi = forced[0], forced_i[0]
            if not (oth := [i for i in range(len(hand)) if i != fi and _vis_card(hand[i])]): return []
            bo = max([i for i in oth if not hand[i].debuff] or oth, key=lambda i: _card_copy_q(hand[i], state, ph, ds))
            wo = min(oth, key=lambda i: _card_copy_q(hand[i], state, ph, ds) + 50.0 * _live_s(hand[i]) + 45.0 * bool(hand[i].edition))
            return [f, idxs[bo]] if _card_copy_q(hand[bo], state, ph, ds) >= _card_copy_q(hand[fi], state, ph, ds) else [idxs[wo], f]
        res = list(forced) + [x for x in ts if x not in forced]; return res[:cap_h] if len(res) >= min_h else []
    _psc = lambda pi: (40.0 if (c := hand[pi]).seal == "Red" else (-50.0 if ((not z_hor and c.seal == "Blue") or (c.seal == "Purple" and (not z_hor or int(state.discards_left) > 0))) else 0.0)) + (35.0 if (best_sc_pi and pi == best_sc_pi[0] and state.has_joker("j_hanging_chad")) else 0.0) + (30.0 if (state.has_joker("j_sock_and_buskin") and c.is_face(pareidolia=par)) else 0.0) + (30.0 if (state.has_joker("j_hack") and not c.is_stone and 2 <= c.rank_id <= 5) else 0.0) + (25.0 if (state.has_joker("j_triboulet") and not c.is_stone and c.rank_id in (12, 13)) else 0.0) + 0.1 * (c.base_chips + c.bonus_chips) + 0.01 * c.rank_id
    t0, t1, replace0 = pick_best_consumable_targets(state, key, hand), [], False
    if key == "c_justice" and imm_base < rem and best_sc_pi and (jc := [pi for pi in best_sc_pi if not hand[pi].debuff and not hand[pi].is_glass and _vis_card(hand[pi])]):
        has_ch, has_ph, has_tr = state.has_joker("j_hanging_chad"), state.has_joker("j_photograph"), state.has_joker("j_triboulet")
        _jkey = lambda pi: (40.0 if (c := hand[pi]).seal == "Red" else (-50.0 if ((not z_hor and c.seal == "Blue") or (c.seal == "Purple" and (not z_hor or int(state.discards_left) > 0))) else 0.0)) + (35.0 if (has_ch and ((has_ph and c.is_face(pareidolia=par)) or (has_tr and not c.is_stone and c.rank_id in (12, 13)))) else 0.0) + (30.0 if (state.has_joker("j_sock_and_buskin") and c.is_face(pareidolia=par)) else 0.0) + (30.0 if (state.has_joker("j_hack") and not c.is_stone and 2 <= c.rank_id <= 5) else 0.0) + (15.0 if (c.enhancement == "none" or (z_hor and c.is_gold)) else (-25.0 if (not z_hor and c.is_gold) else 0.0)) + 0.1 * (c.base_chips + c.bonus_chips) + 0.01 * c.rank_id
        t1 = [idxs[max([pi for pi in jc if not hand[pi].is_steel] or jc, key=_jkey)]]
    elif key == "c_chariot" and best_pi and (cc := [hi for hi, hc in enumerate(hand) if hi not in play_s and not hc.debuff and not hc.is_steel and _vis_card(hc)]):
        has_bb = state.has_joker("j_blackboard")
        t1, replace0 = [idxs[max(cc, key=lambda hi: ((0.0 if z_hor else 55.0) if hand[hi].seal == "Blue" else (40.0 if hand[hi].seal == "Red" else (-60.0 if hand[hi].seal == "Purple" else 0.0))) + (35.0 if (not hand[hi].is_stone and hand[hi].rank_id == 13 and state.has_joker("j_baron")) else 0.0) + (25.0 if (not hand[hi].is_stone and hand[hi].rank_id == 12 and state.has_joker("j_shoot_the_moon")) else 0.0) + ((30.0 if hand[hi].suit in ("Spades", "Clubs") else -45.0) if (has_bb and not hand[hi].is_wild) else 0.0) + (15.0 if (hand[hi].enhancement == "none" or (z_hor and hand[hi].is_gold)) else (-30.0 if hand[hi].is_glass else 0.0)) + ((0.2 if has_rf else -0.2) * (0 if hand[hi].is_stone else hand[hi].rank_id)))]], True
    elif key == "c_devil" and best_pi:
        if state.has_joker("j_ticket") and best_sc_pi and (dc := [pi for pi in best_sc_pi if not hand[pi].debuff and not hand[pi].is_gold and _vis_card(hand[pi])]):
            t1, replace0 = [idxs[max([pi for pi in dc if not hand[pi].is_steel and not hand[pi].is_glass] or dc, key=_psc)]], True
        elif (dc := [hi for hi, hc in enumerate(hand) if hi not in play_s and not hc.debuff and not hc.is_gold and _vis_card(hc)]):
            has_bb = state.has_joker("j_blackboard")
            t1, replace0 = [idxs[max([hi for hi in dc if not hand[hi].is_steel and not hand[hi].is_glass] or dc, key=lambda hi: ((0.0 if z_hor else 55.0) if hand[hi].seal == "Blue" else (45.0 if hand[hi].seal == "Red" else (-60.0 if hand[hi].seal == "Purple" else 0.0))) + (35.0 if (not hand[hi].is_stone and hand[hi].rank_id == 13 and state.has_joker("j_baron")) else 0.0) + (25.0 if (not hand[hi].is_stone and hand[hi].rank_id == 12 and state.has_joker("j_shoot_the_moon")) else 0.0) + ((30.0 if hand[hi].suit in ("Spades", "Clubs") else -45.0) if (has_bb and not hand[hi].is_wild) else 0.0) + (15.0 if hand[hi].enhancement == "none" else -20.0) + ((0.2 if has_rf else -0.1) * (0 if hand[hi].is_stone else hand[hi].rank_id)))]], True
    elif key in ("c_empress", "c_heirophant", "c_magician") and imm_base < rem and best_sc_pi and (ok := [pi for pi in best_sc_pi if not hand[pi].debuff and _vis_card(hand[pi])]):
        tgt_e = _ENH_TAROTS[key]; safe_ok = [pi for pi in ok if not hand[pi].is_steel and not hand[pi].is_glass and hand[pi].enhancement != tgt_e and not (not z_hor and hand[pi].is_gold)]
        t1 = [idxs[pi] for pi in sorted(safe_ok or ok, key=lambda pi: (hand[pi].enhancement == "none" or (z_hor and hand[pi].is_gold), _psc(pi)), reverse=True)[:max_h]]
    elif key == "c_strength" and imm_base < rem:
        rk_h, deck_rk = _deck_rank_counts(hand), _deck_rank_counts(state.full_deck or hand); rset = set(rk_h)
        req_f, mg = (4 if state.has_joker("j_four_fingers") else 5), (2 if state.has_joker("j_shortcut") else 1); had_st = _has_straight_rks(rset, req_f, mg)
        if (ns := [i for i, c in enumerate(hand) if not c.is_stone and not c.hidden and 2 <= int(c.rank_id or 0) <= 14]):
            if not had_st and (st1 := [i for i in ns if _has_straight_rks({hand[j].rank_id for j in ns if j != i} | {2 if hand[i].rank_id >= 14 else hand[i].rank_id + 1}, req_f, mg)]): t1 = [idxs[max(st1, key=lambda i: (2 if hand[i].rank_id >= 14 else hand[i].rank_id + 1, rk_h.get(hand[i].rank_id, 0)))]]
            else:
                sc_s2 = sorted(((i, 25.0 * rk_h.get(2 if hand[i].rank_id >= 14 else hand[i].rank_id + 1, 0) - (20.0 if rk_h.get(hand[i].rank_id, 0) >= 2 and rk_h.get(2 if hand[i].rank_id >= 14 else hand[i].rank_id + 1, 0) == 0 else 0.0) + _strength_delta(state, hand[i].rank_id, deck_rk)) for i in ns), key=lambda x: x[1], reverse=True)
                pos_s = [x for x in sc_s2 if x[1] > 0.0]; t1 = [idxs[i] for i, _ in (pos_s[:max_h] if pos_s else sc_s2[:1])]
    elif key == "c_death" and imm_base < rem and best_sc_pi:
        np_i = [i for i in range(len(hand)) if i not in play_s and _vis_card(hand[i])] or [i for i in range(len(hand)) if i not in sc_s and _vis_card(hand[i])]
        sc_ok = [i for i in best_sc_pi if not hand[i].debuff and _vis_card(hand[i])] or [i for i in best_sc_pi if _vis_card(hand[i])]
        if np_i and sc_ok and (wi := min((i for i in np_i if i != (bi := max(sc_ok, key=_psc))), key=lambda i: _card_copy_q(hand[i], state, ph, ds) + 50.0 * _live_s(hand[i]) + 45.0 * bool(hand[i].edition), default=-1)) >= 0: t1 = [idxs[wi], idxs[bi]]
    elif key == "c_hanged_man":
        eff_m = min(max_h, max(0, len(hand) - 1)) if state.state_name == "SELECTING_HAND" else max_h
        if eff_m < min_h: return []
        jks = _live_jk(state); hc, hg = "j_caino" in jks, "j_glass" in jks
        red_h = [hi for hi, hc_c in enumerate(hand) if hi not in play_s and _vis_card(hc_c) and not hc_c.is_stone and not hc_c.is_wild and hc_c.suit in ("Hearts", "Diamonds")] if "j_blackboard" in jks else []
        if 1 <= len(red_h) <= eff_m and (imm_base < rem or all(not hand[hi].seal and not hand[hi].is_steel and not hand[hi].is_glass and not hand[hi].is_gold for hi in red_h)): t1 = [idxs[hi] for hi in red_h]
        elif imm_base < rem:
            if (np_ok := [(i, dv) for i in range(len(hand)) if i not in play_s and _vis_card(hand[i]) and not hand[i].seal and not hand[i].edition and not hand[i].is_steel and not hand[i].is_gold and (hg or not hand[i].is_glass) and (dv := _destroy_val(hand[i], state, ph, ds, hc, par, hg, jks)) > 0.0]): t1, replace0 = [idxs[i] for i, _ in sorted(np_ok, key=lambda x: x[1], reverse=True)[:eff_m]], True
            else: t0 = []
    elif key in SUIT_TAROTS:
        red_h = [hi for hi, hc in enumerate(hand) if hi not in play_s and _vis_card(hc) and not hc.is_stone and not hc.is_wild and hc.suit in ("Hearts", "Diamonds")] if (state.has_joker("j_blackboard") and key in ("c_moon", "c_world")) else []
        if 1 <= len(red_h) <= 3: t1 = [idxs[hi] for hi in red_h]
        elif imm_base < rem:
            ts_s, req_f = SUIT_TAROTS[key], (4 if state.has_joker("j_four_fingers") else 5)
            can_undeb = state.effective_blind_active() and not state.has_joker("j_chicot") and state.blind.key in _BOSS_DEBUFF_SUIT and not _suit_boss_debuffs(state, ts_s)
            have = sum(1 for c in hand if not c.is_stone and not c.debuff and (c.suit == ts_s or c.is_wild))
            if have < req_f and have + min(3, len(need := [i for i in range(len(hand)) if not hand[i].is_stone and (can_undeb or not hand[i].debuff) and not hand[i].is_wild and _vis_card(hand[i]) and hand[i].suit != ts_s])) >= req_f:
                t1 = [idxs[i] for i in sorted(need, key=lambda i: (bool(can_undeb and hand[i].debuff), _card_copy_q(hand[i], state, ph, ds)), reverse=True)[: min(3, req_f - have)]]
            elif can_undeb and (deb_u := [i for i in range(len(hand)) if hand[i].debuff and not hand[i].is_stone and not hand[i].is_wild and _vis_card(hand[i]) and hand[i].suit != ts_s]):
                t1 = [idxs[i] for i in sorted(deb_u, key=lambda i: (i in sc_s, i in play_s, _card_copy_q(hand[i], state, ph, ds)), reverse=True)[:max_h]]
    out: List[List[int]] = []
    for cand in ([t1] if (replace0 and t1) else ([t0, t1] if t1 else [t0])):
        if (fc := _fix(cand)) and fc not in out: out.append(fc)
    return out
def _sync_deck_edits(nxt: GameState, orig_h: Sequence[PlayingCard], new_h: Sequence[PlayingCard], edited_pos: Iterable[int], removed: Sequence[PlayingCard] = (), added: Sequence[PlayingCard] = (), is_temp: bool = False) -> None:
    ed_id, ed_sid = {id(orig_h[p]): (orig_h[p], new_h[p]) for p in edited_pos}, {int(orig_h[p].sort_id): (orig_h[p], new_h[p]) for p in edited_pos if orig_h[p].sort_id}
    ed_sig = [(orig_h[p], new_h[p]) for p in edited_pos if not orig_h[p].hidden]
    rm_id, rm_sid, rm_sig = {id(c) for c in removed}, {int(c.sort_id) for c in removed if c.sort_id}, [c for c in removed if not c.hidden]
    sig = lambda c: (c.rank_id, c.suit, c.enhancement, c.edition, c.seal, int(c.bonus_chips))
    def _merge(c: PlayingCard, oc: PlayingCard, rep: PlayingCard) -> PlayingCard:
        if not rep.hidden and (not oc.hidden or rep.is_stone or 2 <= int(rep.rank_id or 0) <= 14): return copy.copy(rep)
        if not oc.hidden: return c
        cc = copy.copy(c)
        if rep.rank_id != oc.rank_id and 2 <= int(rep.rank_id or 0) <= 14: cc.rank_id, cc.rank, cc.base_chips = rep.rank_id, rep.rank, rep.base_chips
        for a in ("suit", "enhancement", "edition", "seal"):
            if (v := getattr(rep, a)) != getattr(oc, a) and (a != "suit" or v is not None): setattr(cc, a, v)
        return cc
    def _xform(area: Sequence[PlayingCard], allow_sig: bool, add_new: bool = True) -> List[PlayingCard]:
        a_ids, a_sids = ({id(c) for c in area}, {int(c.sort_id) for c in area if c.sort_id}) if allow_sig else (set(), set())
        rm_f = [rc for rc in rm_sig if id(rc) not in a_ids and not (rc.sort_id and int(rc.sort_id) in a_sids)] if allow_sig else ()
        ed_f = [(oc, rp) for oc, rp in ed_sig if id(oc) not in a_ids and not (oc.sort_id and int(oc.sort_id) in a_sids)] if allow_sig else ()
        used_e, used_r, out = set(), set(), []
        for c in area:
            if id(c) in rm_id or (c.sort_id and int(c.sort_id) in rm_sid) or (allow_sig and not c.sort_id and (m := next((i for i, rc in enumerate(rm_f) if i not in used_r and sig(rc) == sig(c)), -1)) >= 0 and (used_r.add(m) or True)): continue
            pair = ed_id.get(id(c)) or (ed_sid.get(int(c.sort_id)) if c.sort_id else None)
            if pair is None and allow_sig and not c.sort_id and (m := next((i for i, (oc, _) in enumerate(ed_f) if i not in used_e and sig(oc) == sig(c)), -1)) >= 0: used_e.add(m); pair = ed_f[m]
            out.append(_merge(c, pair[0], pair[1]) if pair is not None else c)
        return out + ([copy.copy(c) for c in added] if add_new else [])
    nxt.full_deck = _xform(nxt.full_deck, True, True)
    if nxt.remaining_deck: nxt.remaining_deck = _xform(nxt.remaining_deck, is_temp, is_temp)
def _destroy_and_sync(nxt: GameState, jlist: List[JokerCard], copied: set[int], wh: Sequence[PlayingCard], drop: Iterable[int], added: Sequence[PlayingCard] = (), is_temp: bool = False) -> List[PlayingCard]:
    drop_s = set(drop); victs = [wh[i] for i in sorted(drop_s)]
    if victs:
        if (ng := sum(1 for c in victs if c.is_glass)) > 0: _scale_joker(jlist, copied, "j_glass", "x_mult", 0.75 * ng, 1.0)
        par = any(not j.debuff and not j.hidden and j.key == "j_pareidolia" for j in jlist)
        if (nf := sum(1 for c in victs if c.is_face(pareidolia=par, ignore_debuff=True))) > 0: _scale_joker(jlist, copied, "j_caino", "caino_xmult", 1.0 * nf, 1.0)
    _sync_deck_edits(nxt, wh, wh, (), removed=victs, added=added, is_temp=is_temp)
    return [c for i, c in enumerate(wh) if i not in drop_s] + list(added)
def _hex_ankh_cands(s: GameState, key: str) -> List[int]: return [i for i, j in enumerate(s.jokers) if j.edition is None] if key == "c_hex" else ([i for i in range(len(s.jokers))] if (int(s.joker_slots) > 1 and len(s.jokers) < int(s.joker_slots)) else [])
def _apply_hex_ankh_idx(nxt: GameState, key: str, keep_i: int) -> None:
    had_a, jl, cp = nxt.has_joker("j_astronomer"), list(nxt.jokers), set(); kj = _mut_j(jl, cp, keep_i) if key == "c_hex" else jl[keep_i]
    if key == "c_hex": kj.edition = "polychrome"
    [_apply_joker_passives(nxt, j, -1) for i, j in enumerate(jl) if i != keep_i and not j.eternal]
    kept = [i for i, j in enumerate(jl) if i == keep_i or j.eternal]; jl, cp = [jl[i] for i in kept], {ni for ni, oi in enumerate(kept) if oi in cp}
    if key == "c_ankh" and len(jl) < int(nxt.joker_slots): _add_joker_cow(nxt, jl, cp, _clone_joker_non_neg(kj), count_buy=False)
    _sync_jokers(jl, cp, nxt.joker_slots); nxt.jokers = jl
    if had_a or nxt.has_joker("j_astronomer"): _reprice_shop(nxt, astro_only=True)
def _apply_consumable_effect(nxt: GameState, key: str, targets: Optional[List[int]] = None, temp_hand: Optional[List[PlayingCard]] = None) -> bool:
    jlist, copied = list(nxt.jokers), set()
    if key in PLANETS:
        if (hn := PLANET_HAND_MAP.get(key)):
            _level_hand_cow((h_cp := dict(nxt.hands)), hn, 1); nxt.hands = h_cp; _scale_joker(jlist, copied, "j_constellation", "x_mult", 0.1, 1.0)
        nxt.jokers, nxt.last_tarot_planet = jlist, key; return True
    prev_last, wh = nxt.last_tarot_planet, list(temp_hand if temp_hand is not None else nxt.hand)
    if key in TAROTS:
        nxt.tarots_used, nxt.last_tarot_planet = int(nxt.tarots_used) + 1, key; _scale_joker(jlist, copied, "j_fortune_teller", "mult", 1.0, 0.0)
    if key in ("c_hermit", "c_temperance"):
        nxt.money = int(nxt.money) + (min(20, max(0, int(nxt.money))) if key == "c_hermit" else min(50, sum(max(0, int(j.sell_cost)) for j in jlist)))
    elif key in ("c_fool", "c_emperor", "c_high_priestess"):
        cons, pool = list(nxt.consumables), (TAROT_KEYS if key == "c_emperor" else _visible_planets(nxt))
        avail = [k for k in pool if k not in {c.key for c in cons}] or pool
        keys = ([prev_last] if (prev_last and prev_last != "c_fool") else []) if key == "c_fool" else [avail[(int(nxt.ante) * 7 + int(nxt.tarots_used) + s) % len(avail)] for s in range(2)]
        for ck in keys[: max(0, int(nxt.consumable_slots) - len(cons))]: cons.append(_make_cons_card(ck)); cons[-1].index = len(cons)
        nxt.consumables = cons
    elif key in ("c_judgement", "c_wraith", "c_soul"):
        nxt.money = 0 if key == "c_wraith" else nxt.money
        if len(jlist) < int(nxt.joker_slots):
            jk = (LEGENDARY_JOKERS[int(nxt.ante) % len(LEGENDARY_JOKERS)] if LEGENDARY_JOKERS else "j_caino") if key == "c_soul" else (p := _eligible_jokers(nxt, 3 if key == "c_wraith" else 1))[(int(nxt.ante) * 11 + int(nxt.tarots_used)) % len(p)]
            if (nj := item_to_joker_card(ShopItem(index=0, sort_id=0, key=jk, set="Joker", name="", cost=0))) is not None: _add_joker_cow(nxt, jlist, copied, nj, count_buy=False)
    elif key == "c_wheel_of_fortune":
        if float(nxt.probabilities_normal or 1.0) >= 4.0 and (ei := next((i for i, j in enumerate(jlist) if j.edition is None), -1)) >= 0: _mut_j(jlist, copied, ei).edition = "foil"
    elif key == "c_black_hole":
        h_all = dict(nxt.hands)
        for hn in list(h_all): _level_hand_cow(h_all, hn, 1)
        nxt.hands = h_all
    elif key == "c_ectoplasm":
        if (pick_i := next((i for i, j in enumerate(jlist) if j.edition is None), -1)) < 0: return False
        _mut_j(jlist, copied, pick_i).edition = "negative"; step_e = max(1, int(nxt.ecto_minus or 1))
        nxt.joker_slots, nxt.hand_size, nxt.ecto_minus = nxt.joker_slots + 1, max(1, int(nxt.hand_size) - step_e), step_e + 1
        _sync_jokers(jlist, copied, nxt.joker_slots)
    elif key in ("c_hex", "c_ankh"):
        if not (cands := _hex_ankh_cands(nxt, key)): return False
        ph = infer_primary_hand(nxt)[0]; _apply_hex_ankh_idx(nxt, key, max(cands, key=lambda i: (joker_live_scalars(jlist[i], nxt, ph)[2], jlist[i].rarity))); jlist = nxt.jokers
    elif key in _HAND_SPECTRALS:
        if len(wh) < 2 or (temp_hand is None and nxt.state_name == "SELECTING_HAND" and key == "c_immolate" and len(wh) <= 5): return False
        (ph, ds), is_tmp, jks = infer_primary_hand(nxt), temp_hand is not None, _live_jk(nxt)
        if key in ("c_sigil", "c_ouija"):
            nh = [copy.copy(c) for c in wh]
            for c in nh:
                if key == "c_sigil": c.suit = ds
                else: c.rank_id, c.rank, c.base_chips = 12, "Queen", 10
                _refresh_card_debuff(nxt, c)
            nxt.hand_size = max(1, int(nxt.hand_size) - int(key == "c_ouija")); _sync_deck_edits(nxt, wh, nh, range(len(nh)), is_temp=is_tmp); wh = nh
        else:
            drop = sorted(range(len(wh)), key=lambda i: _card_copy_q(wh[i], nxt, ph, ds, jks))[: min(5 if key == "c_immolate" else 1, len(wh))]
            added: List[PlayingCard] = []
            if key == "c_immolate": nxt.money = int(nxt.money) + 20
            else: added = _spawn_cards(key, len(nxt.full_deck)); _scale_joker(jlist, copied, "j_hologram", "x_mult", 0.25 * len(added), 1.0)
            wh = _destroy_and_sync(nxt, jlist, copied, wh, drop, added=added, is_temp=is_tmp)
    elif key in _TAROT_HIGHLIGHT:
        eff_t, (min_h, max_h), is_tmp = (targets if targets is not None else pick_best_consumable_targets(nxt, key, wh)), _TAROT_HIGHLIGHT[key], temp_hand is not None
        idx_map = {int(c.index): i for i, c in enumerate(wh) if int(c.index) >= 1}; pos_map = idx_map if len(idx_map) == len(wh) else None
        tpos = list(dict.fromkeys(p for t in eff_t if 0 <= (p := (pos_map.get(int(t), -1) if pos_map else int(t) - 1)) < len(wh)))[:max_h]
        if len(tpos) < min_h: return False
        if key == "c_hanged_man":
            if (not is_tmp) and nxt.state_name == "SELECTING_HAND" and len(tpos) >= len(wh): return False
            wh = _destroy_and_sync(nxt, jlist, copied, wh, tpos, is_temp=is_tmp)
        elif key == "c_cryptid":
            if not _vis_card(wh[tpos[0]]): return False
            added = [copy.copy(wh[tpos[0]]) for _ in range(2)]
            for k, cp in enumerate(added): cp.sort_id = 910000 + len(nxt.full_deck) + k
            _scale_joker(jlist, copied, "j_hologram", "x_mult", 0.50, 1.0); wh = _destroy_and_sync(nxt, jlist, copied, wh, (), added=added, is_temp=is_tmp)
        else:
            nh = [copy.copy(wh[i]) if i in set(tpos) else wh[i] for i in range(len(wh))]
            if key == "c_death":
                l, r = nh[tpos[0]], nh[tpos[1]]
                if not _vis_card(r): return False
                l.hidden, l.rank, l.rank_id, l.suit, l.base_chips, l.bonus_chips, l.enhancement, l.edition, l.seal = False, r.rank, r.rank_id, r.suit, r.base_chips, r.bonus_chips, r.enhancement, r.edition, r.seal
                _refresh_card_debuff(nxt, l)
            elif key in _TAROT_ATTR:
                if key == "c_aura" and any(nh[p].edition is not None for p in tpos): return False
                for p in tpos: setattr(nh[p], *_TAROT_ATTR[key]); _refresh_card_debuff(nxt, nh[p])
            elif key == "c_strength":
                for p in tpos:
                    if not nh[p].hidden and not nh[p].is_stone and 2 <= int(nh[p].rank_id or 0) <= 14: nr = 2 if nh[p].rank_id >= 14 else nh[p].rank_id + 1; nh[p].rank_id, nh[p].rank, nh[p].base_chips = nr, ID_TO_RANK[nr], RANK_BASE_CHIPS[nr]; _refresh_card_debuff(nxt, nh[p])
            _sync_deck_edits(nxt, wh, nh, (tpos[0],) if key == "c_death" else tpos, is_temp=is_tmp); wh = nh
    if temp_hand is None:
        orig_ids = {id(x) for x in nxt.hand}
        for i, c in enumerate(wh, start=1):
            if c.index != i: wh[i - 1] = copy.copy(c) if id(c) in orig_ids else c; wh[i - 1].index = i
        nxt.hand = wh
    nxt.jokers = jlist; return True
def apply_buy_and_use_consumable(state: GameState, item: ShopItem) -> Optional[GameState]:
    """Buy and immediately use a Planet/Tarot/Spectral `ShopItem`."""
    if item.set not in ("Planet", "Tarot", "Spectral") or not is_legal_payment(state, item.cost) or not _can_use_consumable(state, item.key, item.set, from_shop=True): return None
    nxt = copy.copy(state); nxt.money, nxt.shop_jokers = int(state.money) - int(item.cost), _remove_shop_item(state.shop_jokers, item)
    return nxt if _apply_consumable_effect(nxt, item.key) else None
def apply_hold_consumable(state: GameState, item: ShopItem) -> Optional[GameState]:
    """Buy and store a consumable `ShopItem` in `state.consumables`."""
    is_neg = item.edition == "negative"
    if item.set not in ("Planet", "Tarot", "Spectral") or not is_legal_payment(state, item.cost) or (not is_neg and len(state.consumables) >= int(state.consumable_slots)): return None
    nxt, cc = copy.copy(state), _make_cons_card(item.key, edition=item.edition, cost_ovr=item.cost)
    nxt.money, nxt.consumable_slots = int(state.money) - int(item.cost), int(state.consumable_slots) + int(is_neg)
    cc.sort_id, cc.index, cc.can_use = int(item.sort_id or 0), len(state.consumables) + 1, _can_use_consumable(nxt, cc.key, cc.set, from_shop=False)
    nxt.consumables, nxt.shop_jokers = [*state.consumables, cc], _remove_shop_item(state.shop_jokers, item); return nxt
def _pop_consumable(state: GameState, cons_idx: int) -> Tuple[ConsumableCard, GameState]:
    cons, nxt = state.consumables[cons_idx], copy.copy(state)
    nxt.consumable_slots, nxt.consumables = max(0, int(state.consumable_slots) - int(cons.edition == "negative")), [c for i, c in enumerate(state.consumables) if i != cons_idx]
    for pos, c in enumerate(nxt.consumables, start=1):
        if c.index != pos: nxt.consumables[pos - 1] = copy.copy(c); nxt.consumables[pos - 1].index = pos
    return cons, nxt
def apply_use_held_consumable(state: GameState, cons_idx: int, targets: Optional[List[int]] = None) -> Optional[GameState]:
    """Use held `state.consumables[cons_idx]` with optional 1-based `targets`."""
    if not (0 <= cons_idx < len(state.consumables)) or not _can_use_consumable(state, state.consumables[cons_idx].key, state.consumables[cons_idx].set, from_shop=False): return None
    cons, nxt = _pop_consumable(state, cons_idx); return nxt if _apply_consumable_effect(nxt, cons.key, targets=targets) else None
def apply_sell_consumable(state: GameState, cons_idx: int) -> Optional[GameState]:
    """Sell held `state.consumables[cons_idx]`, adding `sell_cost` and scaling `Campfire` +0.25x."""
    if not (0 <= cons_idx < len(state.consumables)): return None
    cons, nxt = _pop_consumable(state, cons_idx)
    nxt.money, jlist, copied = int(state.money) + (int(cons.sell_cost) if int(cons.sell_cost) > 0 else max(1, int(cons.cost) // 2)), list(state.jokers), set()
    _scale_joker(jlist, copied, "j_campfire", "x_mult", 0.25, 1.0); nxt.jokers = jlist; return nxt
def apply_buy_voucher(state: GameState, item: ShopItem) -> Optional[GameState]:
    """Buy a Voucher `ShopItem` and apply all Balatro 1.0.1o voucher effects."""
    vk = item.key
    if not vk or vk in state.vouchers or not is_legal_payment(state, item.cost): return None
    nxt = copy.copy(state); nxt.money, nxt.vouchers, nxt.shop_vouchers = int(state.money) - int(item.cost), [*state.vouchers, vk], _remove_shop_item(state.shop_vouchers, item)
    if vk in _V_DELTA: attr, dv, lo = _V_DELTA[vk]; setattr(nxt, attr, max(lo, int(getattr(nxt, attr)) + dv))
    elif vk in ("v_clearance_sale", "v_liquidation"): nxt.targets = {**(nxt.targets if isinstance(nxt.targets, dict) else {}), "discount_percent": 50 if vk == "v_liquidation" else 25}; _reprice_shop(nxt, astro_only=False)
    elif vk == "v_antimatter": nxt.joker_slots, jlist = nxt.joker_slots + 1, list(nxt.jokers); _sync_jokers(jlist, set(), nxt.joker_slots); nxt.jokers = jlist
    elif vk in ("v_seed_money", "v_money_tree"): nxt.interest_cap = max(int(nxt.interest_cap or 25), 100 if vk == "v_money_tree" else 50)
    elif vk in _V_RES: ba, la, df = _V_RES[vk]; rb = getattr(nxt, ba); cb = (df or (2 if int(nxt.stake) >= 5 else 3)) if (rb is None or (df > 0 and int(rb) <= 0)) else int(rb); setattr(nxt, ba, cb + 1); setattr(nxt, la, int(getattr(nxt, la)) + 1)
    elif vk in ("v_hieroglyph", "v_petroglyph"):
        nxt.ante = max(0, int(nxt.ante) - 1)
        if vk == "v_hieroglyph": nxt.base_hands, nxt.hands_left = max(1, (int(nxt.base_hands) or 4) - 1), (max(1, int(nxt.hands_left) - 1) if nxt.hands_left > 0 else 0)
        else: bd = max(0, int(nxt.base_discards or 0)) if (int(nxt.base_discards or 0) > 0 or int(nxt.base_hands or 0) > 0) else (2 if int(nxt.stake) >= 5 else 3); nxt.base_discards, nxt.discards_left = max(0, bd - 1), (max(0, int(nxt.discards_left) - 1) if nxt.discards_left > 0 else 0)
        b_amt = _ante_chips(nxt, nxt.ante)
        nxt.blind_choices = {k: ({**v, "chips_needed": int(b_amt * (float(BLINDS.get(str(v.get("key", "")), {}).get("mult", 2.0) or 2.0) if k == "Boss" else {"Small": 1.0, "Big": 1.5}[k]))} if (k in ("Small", "Big", "Boss") and isinstance(v, dict) and v.get("state") in ("Select", "Upcoming")) else v) for k, v in (nxt.blind_choices or {}).items()}
    return nxt
def apply_buy_playing_card(state: GameState, item: ShopItem) -> Optional[GameState]:
    """Buy a playing card `ShopItem`, adding to `full_deck` and scaling `Hologram` +0.25x."""
    return None if item.card is None else _add_playing_card_cow(state, item.card, cost=item.cost, shop_item=item, sort_base=920000)
def _hypergeom_hit(n: int, k: int, m: int) -> float:
    if k <= 0 or m <= 0 or n <= 0: return 0.0
    if k + m > n: return 1.0
    p0 = 1.0
    for i in range(k): p0 *= (n - m - i) / (n - i)
    return max(0.0, min(1.0, 1.0 - p0))
def _e_max_hg(vals: Sequence[float], m: int) -> float:
    n = len(vals); m = min(n, max(1, m)); sv = sorted(vals); p = m / n; acc = p * sv[n - 1]
    for i in range(n - 1, m - 1, -1): p *= (i - m + 1) / i; acc += p * sv[i - 1]
    return acc
def _round_cards_seen(s: GameState) -> int:
    n = len(s.full_deck); nn = min(n, max(1, int(s.hand_size or 8))); bh = int(s.base_hands or 0) or (4 + int(s.deck == "b_blue") - int(s.deck == "b_black"))
    bd = 0 if s.has_joker("j_burglar") else (int(s.base_discards or 0) or ((2 if int(s.stake) >= 5 else 3) + int(s.deck == "b_red")))
    return min(n, max(nn, nn + 3 * bd + 2 * bh))
def _synth_temp_hand(state: GameState) -> Optional[List[PlayingCard]]:
    if not state.full_deck: return None
    (ph, ds), jks, rk_f, dev_r = infer_primary_hand(state), _live_jk(state), _deck_rank_counts(state.full_deck), remaining_horizon(state)[0]
    sd = sorted(state.full_deck, key=lambda c: _card_copy_q(c, state, ph, ds, jks, rk_f, dev_r))
    n, nn = len(sd), min(len(sd), max(1, int(state.hand_size or 8))); th = [copy.copy(sd[int((i + 0.5) * n / nn)]) for i in range(nn)]
    for pos, c in enumerate(th, start=1): c.index = pos
    return th
def expand_hand_preview_branches(state: GameState, key: str, cset: str, item: Optional[ShopItem] = None, in_pack: bool = False) -> List[Tuple[float, GameState]]:
    """Exact 2-branch hypergeometric top/bottom-tail preview for empty-hand Tarot/Spectral valuation."""
    if item is not None:
        if item.set not in ("Tarot", "Spectral") or not is_legal_payment(state, item.cost) or (item.edition != "negative" and len(state.consumables) >= int(state.consumable_slots)): return []
        s0 = copy.copy(state); s0.money, s0.shop_jokers = int(state.money) - int(item.cost), _remove_shop_item(state.shop_jokers, item)
    else: s0 = state
    if not s0.full_deck: return []
    (ph, ds), jks, rk_f, dev_r = infer_primary_hand(s0), _live_jk(s0), _deck_rank_counts(s0.full_deck), remaining_horizon(s0)[0]
    scored = sorted(((c, _card_copy_q(c, s0, ph, ds, jks, rk_f, dev_r)) for c in s0.full_deck), key=lambda x: x[1])
    sd, qs = [x[0] for x in scored], [x[1] for x in scored]; n, nn = len(sd), min(len(sd), max(1, int(s0.hand_size or 8)))
    if not _can_use_consumable(s0, key, cset, from_shop=True, hand_len=nn): return []
    th_mid = [copy.copy(sd[int((i + 0.5) * n / nn)]) for i in range(nn)]
    for pos, c in enumerate(th_mid, start=1): c.index = pos
    def _run_th(th: List[PlayingCard]) -> Optional[GameState]:
        nxt = copy.copy(s0)
        if not _apply_consumable_effect(nxt, key, targets=pick_best_consumable_targets(nxt, key, th) if key in _TAROT_HIGHLIGHT else None, temp_hand=th): return None
        if in_pack: nxt.pack_choices_left = max(0, int(s0.pack_choices_left) - 1); (setattr(nxt, "hand", []) if nxt.pack_choices_left <= 0 and nxt.state_name != "SELECTING_HAND" else None)
        return nxt
    s_mid, m = _run_th(th_mid), (nn if in_pack else _round_cards_seen(s0))
    if key in _TOP_TAIL_KEYS and qs[-1] - qs[(ti := int((nn - 0.5) * n / nn))] > 2.0:
        th_t = [*th_mid[:-1], copy.copy(sd[-1])]; th_t[-1].index = nn
        if (s_top := _run_th(th_t)) is not None: pt = _hypergeom_hit(n, max(1, sum(1 for q in qs[ti + 1:] if q >= qs[-1] - 2.0)), m); return [(1.0, s_top)] if (s_mid is None or pt >= 1.0 - 1e-9) else [(pt, s_top), (1.0 - pt, s_mid)]
    elif key in _BOT_TAIL_KEYS and qs[(bi := int(0.5 * n / nn))] - qs[0] > 2.0:
        th_b = [copy.copy(sd[0]), *th_mid[1:]]; th_b[0].index = 1
        if (s_bot := _run_th(th_b)) is not None: pb = _hypergeom_hit(n, max(1, sum(1 for q in qs[:bi] if q <= qs[0] + 2.0)), m); return [(pb, s_bot), (1.0 - pb, s_mid if s_mid is not None else s0)] if pb < 1.0 - 1e-9 else [(1.0, s_bot)]
    return [(1.0, s_mid)] if s_mid is not None else []
def should_wait_for_better_target(state: GameState, key: str, targets: Sequence[int], best_pi: Sequence[int]) -> bool:
    """Hypergeometric expected-max order-statistic stopping rule for holding targeted consumables."""
    if key == "c_justice" or key not in _TAROT_HIGHLIGHT or not state.hand or not targets: return False
    imap = {_idx1(c, i + 1): c for i, c in enumerate(state.hand)}; tcards = [imap[t] for t in targets if t in imap]
    if not tcards or (key == "c_death" and len(tcards) < 2): return False
    can_undeb = _can_undeb_suit_tarot(state, key)
    rem_d = [c for c in state.remaining_deck if _vis_card(c)]; k_bl = min(len(rem_d), 4 * max(0, int(state.discards_left)) + 3 * max(0, int(state.hands_left) - 1))
    in_bl = k_bl > 0 and any(can_undeb or not c.debuff for c in rem_d)
    if in_bl: fut, m, gam = rem_d, k_bl, 0.94
    elif len(state.consumables) < int(state.consumable_slots) and int(state.ante) < 8: fut = [c for c in state.full_deck if _vis_card(c)]; bd = 0 if state.has_joker("j_burglar") else (int(state.base_discards or 0) or ((2 if int(state.stake) >= 5 else 3) + int(state.deck == "b_red"))); m, gam = min(len(fut), int(state.hand_size or 8) + 2 * bd), 0.80
    else: return False
    if len(fut) < (2 if key == "c_death" else 1) or m < (2 if key == "c_death" else 1): return False
    (ph, ds), jks, dev_r = infer_primary_hand(state), _live_jk(state), remaining_horizon(state)[0]
    rk_f = _deck_rank_counts(state.full_deck) if state.full_deck else {}; rk_cnt, h_rks = rk_f or _deck_rank_counts(state.hand), _deck_rank_counts(state.hand)
    if key == "c_death":
        hi_v = [(-80.0 if (in_bl and c.debuff) else _card_copy_q(c, state, ph, ds, jks, rk_f, dev_r)) for c in fut]
        lo_v = [(-80.0 if (in_bl and c.debuff) else -_card_copy_q(c, state, ph, ds, jks, rk_f, dev_r)) for c in fut]
        return (_card_copy_q(tcards[1], state, ph, ds, jks, rk_f, dev_r) - _card_copy_q(tcards[0], state, ph, ds, jks, rk_f, dev_r)) < gam * (_e_max_hg(hi_v, m) + _e_max_hg(lo_v, m)) - 2.0
    hc, par, hg = "j_caino" in jks, "j_pareidolia" in jks, "j_glass" in jks
    _tr = lambda c: -_card_copy_q(c, state, ph, ds, jks, rk_f, dev_r) - 50.0 * bool(c.seal) - 45.0 * bool(c.edition) - (35.0 if (c.is_steel or c.is_glass or c.is_gold) else (15.0 if c.enhancement != "none" else 0.0))
    _qf = lambda c: (-80.0 if (in_bl and not can_undeb and c.debuff) else ((-80.0 if c.edition is not None else _enh_target_q(c, key, state, ph, ds, rk_cnt, h_rks, jks)) if key == "c_aura" else ((-80.0 if c.seal else (_tr(c) if key == "c_medium" else (_enh_target_q(c, key, state, ph, ds, rk_cnt, h_rks, jks) if key in ("c_trance", "c_talisman") else _card_copy_q(c, state, ph, ds, jks, rk_f, dev_r)))) if key in _SEAL_SPECTRALS else ((-80.0 if (c.seal or c.edition or c.is_steel or c.is_gold or (not hg and c.is_glass)) else _destroy_val(c, state, ph, ds, hc, par, hg, jks, rk_f, dev_r)) if key == "c_hanged_man" else ((-80.0 if c.is_stone else _strength_delta(state, int(c.rank_id), rk_cnt, jks)) if key == "c_strength" else (_tr(c) if key == "c_tower" else ((-80.0 if (c.enhancement == _ENH_TAROTS[key] or c.is_steel or c.is_glass) else _enh_target_q(c, key, state, ph, ds, rk_cnt, h_rks, jks)) if key in _ENH_TAROTS else ((-80.0 if (c.is_stone or c.is_wild or c.suit == SUIT_TAROTS[key]) else ((60.0 if (can_undeb and c.debuff) else 0.0) + (80.0 if ("j_blackboard" in jks and SUIT_TAROTS[key] in ("Spades", "Clubs") and c.suit in ("Hearts", "Diamonds")) else 0.0) + _card_copy_q(c, state, ph, ds, jks, rk_f, dev_r))) if key in SUIT_TAROTS else _card_copy_q(c, state, ph, ds, jks, rk_f, dev_r)))))))))
    return max(_qf(c) for c in tcards) < gam * _e_max_hg([_qf(c) for c in fut], m) - 2.0
def should_hold_in_round_tarot(state: GameState, key: str, targets: Sequence[int], best_pi: Sequence[int], best_sc_pi: Sequence[int], imm_base: float, imm_nxt: float, rem: float, p_b: float) -> bool:
    """Pure-physics optimal stopping for in-round targeted tarots (within-blind draws + Acrobat/Dusk H==1)."""
    if key not in _TAROT_HIGHLIGHT or not state.hand or not targets or (imm_base < rem and imm_nxt >= rem): return False
    if imm_base < rem and int(state.hands_left) > 1 and (state.has_joker("j_acrobat") or state.has_joker("j_dusk")):
        if key in _FIN_HAND_BUFF_TAROTS and key != "c_chariot" and not (key != "c_justice" and state.has_joker("j_vampire")): return True
        if key == "c_death" and len(targets) >= 2 and (rc_p := next(((p, c) for p, c in enumerate(state.hand) if _idx1(c, p + 1) == targets[1]), None)) is not None and (not rc_p[1].is_steel) and (rc_p[1].is_glass or rc_p[1].edition == "polychrome" or (rc_p[0] in set(best_sc_pi) and not (not _no_future_rounds(state) and rc_p[1].seal == "Blue"))): return True
    can_undeb = _can_undeb_suit_tarot(state, key)
    imap = {_idx1(c, i + 1): c for i, c in enumerate(state.hand)}; tcards = [imap[t] for t in targets if t in imap]
    if can_undeb and p_b < 0.90 and any(c.debuff for c in tcards): return False
    has_draws = int(state.discards_left) > 0 or int(state.hands_left) > 1
    if not has_draws: return p_b >= 0.90 and should_wait_for_better_target(state, key, targets, best_pi)
    rem_d = [c for c in state.remaining_deck if _vis_card(c)]; rem_live = [c for c in rem_d if not c.debuff]
    if p_b < 0.90 and not (rem_d if can_undeb else rem_live): return False
    if int(state.hands_left) == 1 and int(state.discards_left) > 0 and p_b < 0.70 and key in ("c_justice", "c_chariot"): return False
    if imm_base < rem and key in _FIN_HAND_BUFF_TAROTS and int(state.discards_left) > 0 and rem_live and best_pi and not (key != "c_justice" and state.has_joker("j_vampire")):
        ph, act_b = infer_primary_hand(state)[0], (state.effective_blind_active() and not state.has_joker("j_chicot"))
        ph_locked = act_b and (((state.blind.key == "bl_eye" or state.blind.name == "The Eye") and (ph in (state.hands_played_this_round or ()) or ((hi := state.hands.get(ph)) is not None and int(hi.played_this_round or 0) > 0))) or ((state.blind.key == "bl_mouth" or state.blind.name == "The Mouth") and bool(state.blind.only_hand) and state.blind.only_hand != ph))
        if ph in HAND_ORDER and ph != "High Card" and not ph_locked:
            cur_hn = evaluate_poker_hand([state.hand[p] for p in best_pi], four_fingers=state.has_joker("j_four_fingers"), shortcut=state.has_joker("j_shortcut"), smeared=state.has_joker("j_smeared"))[0]
            if cur_hn in HAND_ORDER and HAND_ORDER.index(cur_hn) > HAND_ORDER.index(ph): return True
    if key == "c_justice":
        k_bl = min(len(rem_d), 4 * max(0, int(state.discards_left)) + 3 * max(0, int(state.hands_left) - 1))
        if k_bl <= 0 or not rem_live or not tcards: return False
        (ph, ds), jks = infer_primary_hand(state), _live_jk(state); rk_cnt, h_rks = _deck_rank_counts(state.full_deck or state.hand), _deck_rank_counts(state.hand)
        _jq = lambda c: -80.0 if (c.debuff or c.is_steel or c.is_glass) else _enh_target_q(c, "c_justice", state, ph, ds, rk_cnt, h_rks, jks)
        return max(_jq(c) for c in tcards) < 0.94 * _e_max_hg([_jq(c) for c in rem_d], k_bl) - 2.0
    return should_wait_for_better_target(state, key, targets, best_pi)
def preview_hand_consumable(state: GameState, item: ShopItem) -> Optional[GameState]:
    """Preview deck-edit state of buying a hand-only Tarot/Spectral to hold."""
    if item.set not in ("Tarot", "Spectral") or not is_legal_payment(state, item.cost) or (item.edition != "negative" and len(state.consumables) >= int(state.consumable_slots)) or not (th := _synth_temp_hand(state)) or not _can_use_consumable(state, item.key, item.set, from_shop=True, hand_len=len(th)): return None
    nxt = copy.copy(state); nxt.money, nxt.shop_jokers = int(state.money) - int(item.cost), _remove_shop_item(state.shop_jokers, item)
    return nxt if _apply_consumable_effect(nxt, item.key, targets=pick_best_consumable_targets(nxt, item.key, th) if item.key in _TAROT_HIGHLIGHT else None, temp_hand=th) else None
def apply_hand_tarot_preview(state: GameState, key: str, cset: str = "Tarot") -> Optional[GameState]:
    """Preview a hand-only Tarot/Spectral on `state.hand` (or synthetic sample hand if empty)."""
    th = None if state.hand else _synth_temp_hand(state); pool = state.hand if state.hand else (th or ())
    if not pool or not _can_use_consumable(state, key, cset, from_shop=True, hand_len=len(pool)): return None
    nxt = copy.copy(state); return nxt if _apply_consumable_effect(nxt, key, targets=pick_best_consumable_targets(nxt, key, pool) if key in _TAROT_HIGHLIGHT else None, temp_hand=th) else None
def apply_perkeo_shop_exit(state: GameState) -> List[Tuple[float, GameState]]:
    """Expand uniform Perkeo shop-exit branches adding `n_perkeo + n_copiers` Negative copies."""
    if not (np_k := sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_perkeo")) or not state.consumables: return [(1.0, state)]
    k_add, cnts, tot, out = np_k + sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key in ("j_blueprint", "j_brainstorm")), {}, len(state.consumables), []
    for c in state.consumables: cnts[c.key] = cnts.get(c.key, 0) + 1
    for ck, cnt in cnts.items(): s = copy.copy(state); s.consumable_slots = int(state.consumable_slots) + k_add; cl = list(state.consumables); [cl.append(setattr(cc := _make_cons_card(ck, edition="negative"), "index", len(cl) + 1) or cc) for _ in range(k_add)]; s.consumables = cl; out.append((cnt / tot, s))
    return out
def _strat_rar_picks(elig: Sequence[str], w_tot: float, n_xm: int, n_nx: int, rng: random.Random) -> List[Tuple[float, str]]:
    xm, nx = [k for k in elig if k in _XMULT_JOKERS], [k for k in elig if k not in _XMULT_JOKERS]; rng.shuffle(xm); rng.shuffle(nx)
    if not xm or not nx: pool = xm or nx; k = min(n_xm + n_nx, len(pool)); return [(w_tot / k, pool[i]) for i in range(k)]
    p_xm, kx, kn = len(xm) / len(elig), min(n_xm, len(xm)), min(n_nx, len(nx))
    return [(w_tot * p_xm / kx, xm[i]) for i in range(kx)] + [(w_tot * (1.0 - p_xm) / kn, nx[i]) for i in range(kn)]
def _joker_spawn_branches(base_state: GameState, nxt_raw: GameState, w_keys: Sequence[Tuple[float, str]]) -> List[Tuple[float, GameState]]:
    j_pre, out = list(nxt_raw.jokers[: len(base_state.jokers)]), []
    for w, jk in w_keys:
        if w <= 1e-9: continue
        s, jl, cp = copy.copy(nxt_raw), list(j_pre), set(); s.joker_slots, s.bankrupt_at, s.free_rerolls, s.hand_size, s.interest_amount, s.base_hands, s.base_discards, s.probabilities_normal = base_state.joker_slots, base_state.bankrupt_at, base_state.free_rerolls, base_state.hand_size, base_state.interest_amount, base_state.base_hands, base_state.base_discards, base_state.probabilities_normal
        if (nj := item_to_joker_card(ShopItem(index=0, sort_id=0, key=jk, set="Joker", name="", cost=0))) is not None: _add_joker_cow(s, jl, cp, nj, count_buy=False); s.jokers = jl; out.append((w, s))
    return out or [(1.0, nxt_raw)]
def _reindex_wh(wh: List[PlayingCard], orig_h: Sequence[PlayingCard]) -> List[PlayingCard]:
    oids = {id(x) for x in orig_h}
    for i, c in enumerate(wh, start=1):
        if c.index != i: wh[i - 1] = copy.copy(c) if id(c) in oids else c; wh[i - 1].index = i
    return wh
def _reset_dk(base: GameState, raw: GameState) -> GameState: s = copy.copy(raw); s.full_deck, s.remaining_deck, s.hand = base.full_deck, base.remaining_deck, base.hand; return s
def _spawn_cards(key: str, deck_len: int) -> List[PlayingCard]: cnt, rp = _SPAWN_SPECS[key]; return [PlayingCard(index=0, sort_id=900000 + deck_len + k, rank=ID_TO_RANK[rp[k % len(rp)]], rank_id=rp[k % len(rp)], suit=SUITS[k % 4], base_chips=RANK_BASE_CHIPS[rp[k % len(rp)]], enhancement=_INC_ENH[k % 4] if key == "c_incantation" else "m_bonus") for k in range(cnt)]
def expand_consumable_eval_branches(base_state: GameState, key: str, nxt_raw: GameState, spawned_k: int = 0, depth: int = 0, n_common: int = 4) -> List[Tuple[float, GameState]]:
    """Expand stochastic/chained consumables with exact stratified probability branches."""
    if key not in ("c_fool", "c_high_priestess", "c_emperor", "c_wheel_of_fortune", "c_ankh", "c_hex", "c_judgement", "c_wraith", "c_soul", "c_ectoplasm", "c_aura") and key not in _HAND_SPECTRALS: return [(1.0, nxt_raw)]
    if key in ("c_judgement", "c_wraith", "c_soul"):
        if len(base_state.jokers) >= int(base_state.joker_slots): return [(1.0, nxt_raw)]
        rng = random.Random(zlib.crc32(f"{base_state.ante}|{base_state.round}|{base_state.tarots_used}|{len(base_state.jokers)}|{key}".encode()))
        if key == "c_soul": leg = [k for k in LEGENDARY_JOKERS if k not in (set() if _has_showman(base_state) else {j.key for j in base_state.jokers})] or list(LEGENDARY_JOKERS); return _joker_spawn_branches(base_state, nxt_raw, [(1.0 / len(leg), k) for k in leg])
        if key == "c_wraith": el = _eligible_jokers(base_state, 3); return _joker_spawn_branches(base_state, nxt_raw, [(1.0 / len(el), k) for k in el])
        return _joker_spawn_branches(base_state, nxt_raw, _strat_rar_picks(_eligible_jokers(base_state, 1), 0.70, 1, n_common, rng) + _strat_rar_picks(_eligible_jokers(base_state, 2), 0.25, 2, 2, rng) + _strat_rar_picks(_eligible_jokers(base_state, 3), 0.05, 1, 1, rng))
    if key == "c_ectoplasm":
        elig, cls_m = [i for i, j in enumerate(base_state.jokers) if j.edition is None], {}
        for i in elig: j = base_state.jokers[i]; cls_m.setdefault((j.eternal, j.perishable, j.rental, j.debuff), []).append(i)
        if len(cls_m) <= 1: return [(1.0, nxt_raw)]
        return [(len(ix) / len(elig), s) for ix in cls_m.values() for s, jl, cp in ((copy.copy(nxt_raw), list(base_state.jokers), set()),) if (setattr(_mut_j(jl, cp, ix[0]), "edition", "negative") or _sync_jokers(jl, cp, s.joker_slots) or setattr(s, "jokers", jl) or True)]
    if key == "c_aura" or key in _HAND_SPECTRALS:
        is_tmp = not bool(base_state.hand); wh = _synth_temp_hand(base_state) if is_tmp else list(base_state.hand)
        keep_h = (not is_tmp) and (bool(nxt_raw.hand) or nxt_raw.state_name == "SELECTING_HAND")
        if not wh or (key != "c_aura" and len(wh) < 2): return [(1.0, nxt_raw)]
        if key == "c_aura":
            tp = next((i for i, (c0, c1) in enumerate(zip(base_state.hand, nxt_raw.hand)) if c0.edition is None and c1.edition == "foil"), -1) if (not is_tmp and nxt_raw.hand) else ((tg[0] - 1) if (tg := pick_best_consumable_targets(base_state, "c_aura", wh)) else -1)
            if not (0 <= tp < len(wh)): return [(1.0, nxt_raw)]
            out_a: List[Tuple[float, GameState]] = [(0.50, nxt_raw)]
            for w_e, ed in ((0.35, "holo"), (0.15, "polychrome")): s, nh = _reset_dk(base_state, nxt_raw), list(wh); nh[tp] = copy.copy(wh[tp]); nh[tp].edition = ed; _sync_deck_edits(s, wh, nh, (tp,), is_temp=is_tmp); s.hand = nh if keep_h else []; out_a.append((w_e, s))
            return out_a
        if key in ("c_sigil", "c_ouija"):
            specs = [(0.25, su) for su in SUITS] if key == "c_sigil" else ((1 / 13, 13), (1 / 13, 12), (1 / 13, 11), (1 / 13, 14), (1 / 13, 2), (3 / 13, 4), (5 / 13, 7)); out_so = []
            for w_v, val in specs:
                s, nh = _reset_dk(base_state, nxt_raw), [copy.copy(c) for c in wh]
                if key == "c_sigil": [setattr(c, "suit", val) or _refresh_card_debuff(s, c) for c in nh]
                else: rk = int(val); [setattr(c, "rank_id", rk) or setattr(c, "rank", ID_TO_RANK[rk]) or setattr(c, "base_chips", RANK_BASE_CHIPS[rk]) or _refresh_card_debuff(s, c) for c in nh]
                _sync_deck_edits(s, wh, nh, range(len(nh)), is_temp=is_tmp); s.hand = _reindex_wh(nh, base_state.hand) if keep_h else []; out_so.append((w_v, s))
            return out_so
        k_drop, H = (5 if key == "c_immolate" else 1), len(wh)
        if H <= k_drop: return [(1.0, nxt_raw)]
        (ph, ds), jks = infer_primary_hand(base_state), _live_jk(base_state); ord_h = sorted(range(H), key=lambda i: _card_copy_q(wh[i], base_state, ph, ds, jks))
        den = float(H * (H - 1)); p_b, p_1, p_0 = (k_drop * (k_drop - 1)) / den, (k_drop * (H - k_drop)) / den, ((H - k_drop) * (H - k_drop - 1)) / den; out_d: List[Tuple[float, GameState]] = []
        for w_d, d_idx in ((p_b, [ord_h[-1], ord_h[-2], *ord_h[: k_drop - 2]]), (p_1, [ord_h[-1], *ord_h[: k_drop - 1]]), (p_1, [ord_h[-2], *ord_h[: k_drop - 1]]), (p_0, ord_h[:k_drop])):
            if w_d <= 1e-12: continue
            s, jl, cp = _reset_dk(base_state, nxt_raw), list(base_state.jokers), set(); added = [] if key == "c_immolate" else _spawn_cards(key, len(s.full_deck))
            if added: _scale_joker(jl, cp, "j_hologram", "x_mult", 0.25 * len(added), 1.0)
            nwh = _destroy_and_sync(s, jl, cp, wh, d_idx, added=added, is_temp=is_tmp); s.hand = _reindex_wh(nwh, base_state.hand) if keep_h else []; s.jokers = jl; out_d.append((w_d, s))
        return out_d or [(1.0, nxt_raw)]
    if key in ("c_ankh", "c_hex"):
        if len(cands := _hex_ankh_cands(base_state, key)) <= 1: return [(1.0, nxt_raw)]
        def _ha(ki: int) -> GameState:
            s = copy.copy(nxt_raw); s.jokers, s.joker_slots, s.bankrupt_at, s.free_rerolls, s.hand_size, s.interest_amount, s.base_hands, s.base_discards, s.probabilities_normal = list(base_state.jokers), base_state.joker_slots, base_state.bankrupt_at, base_state.free_rerolls, base_state.hand_size, base_state.interest_amount, base_state.base_hands, base_state.base_discards, base_state.probabilities_normal
            _apply_hex_ankh_idx(s, key, ki); return s
        return [(1.0 / len(cands), _ha(ki)) for ki in cands]
    if key == "c_wheel_of_fortune":
        if not (elig := [i for i, j in enumerate(base_state.jokers) if j.edition is None]): return [(1.0, nxt_raw)]
        live_e = [i for i in elig if not base_state.jokers[i].debuff and not base_state.jokers[i].hidden]
        p_live, s_miss = min(1.0, max(float(base_state.probabilities_normal or 1.0), float(2 ** sum(1 for j in base_state.jokers if not j.hidden and not j.debuff and j.key == "j_oops"))) / 4.0) * (len(live_e) / len(elig)), copy.copy(nxt_raw)
        if any(nxt_raw.jokers[i].edition != base_state.jokers[i].edition for i in elig): s_miss.jokers = [copy.copy(j) if i in elig else j for i, j in enumerate(nxt_raw.jokers)]; [setattr(s_miss.jokers[i], "edition", None) for i in elig]
        if not live_e: return [(1.0, s_miss)]
        ei = live_e[len(live_e) // 2]
        def _w_ed(ed: str) -> GameState: sh = copy.copy(s_miss); sj = list(s_miss.jokers); jc = copy.copy(sj[ei]); jc.edition = ed; sj[ei] = jc; sh.jokers = sj; return sh
        hits = [(p_live * ew, _w_ed(ed)) for ed, ew in (("foil", 0.50), ("holo", 0.35), ("polychrome", 0.15))]
        return hits if p_live >= 1.0 - 1e-9 else [(1.0 - p_live, s_miss), *hits]
    if key == "c_fool":
        prev_last = base_state.last_tarot_planet
        if depth >= 1 or spawned_k <= 0 or not prev_last or prev_last == "c_fool" or base_state.has_joker("j_perkeo") or (prev_last in PLANETS and base_state.has_voucher("v_observatory")) or (prev_last == "c_hermit" and (int(nxt_raw.money) < 2 or base_state.has_joker("j_vagabond") or (not _no_future_rounds(nxt_raw) and int(nxt_raw.money) < 7 and len(nxt_raw.consumables) <= int(nxt_raw.consumable_slots)))) or (prev_last == "c_temperance" and not _no_future_rounds(nxt_raw) and sum(max(0, int(j.sell_cost)) for j in nxt_raw.jokers) < 10 and len(nxt_raw.consumables) <= int(nxt_raw.consumable_slots)): return [(1.0, nxt_raw)]
        li = len(nxt_raw.consumables) - 1
        if prev_last not in _HAND_ONLY_KEYS: return expand_consumable_eval_branches(nxt_raw, prev_last, used, max(0, len(used.consumables) - li), depth + 1, n_common=n_common) if (used := apply_use_held_consumable(nxt_raw, li)) is not None else [(1.0, apply_sell_consumable(nxt_raw, li) or nxt_raw)]
        if prev_last in ("c_justice", "c_chariot"): return [(1.0, nxt_raw)]
        s_pop, p_set = _pop_consumable(nxt_raw, li)[1], ("Spectral" if prev_last in SPECTRALS else "Tarot")
        if not s_pop.hand: return expand_hand_preview_branches(s_pop, prev_last, p_set, in_pack=False) or [(1.0, nxt_raw)]
        return [(1.0, u)] if (u := apply_hand_tarot_preview(s_pop, prev_last, p_set)) is not None else [(1.0, nxt_raw)]
    if spawned_k <= 0 or base_state.has_joker("j_perkeo") or (key == "c_high_priestess" and base_state.has_voucher("v_observatory")): return [(1.0, nxt_raw)]
    s_clean = copy.copy(nxt_raw); s_clean.consumables = list(nxt_raw.consumables[:-spawned_k]); held_c = set() if _has_showman(base_state) else {c.key for c in s_clean.consumables}
    if key == "c_high_priestess":
        vp = [p for p in _visible_planets(base_state) if p not in held_c] or _visible_planets(base_state); ph, has_c = infer_primary_hand(base_state)[0], base_state.has_joker("j_constellation"); ph_pl = HAND_TO_PLANET.get(ph, "c_mercury")
        off_pls, p_hit = ([p for p in vp if p != ph_pl] or ["c_pluto"]), (min(1.0, spawned_k / max(1, len(vp))) if ph_pl in vp else 0.0); s1, s2 = copy.copy(s_clean), copy.copy(s_clean)
        if p_hit > 0.0: _apply_consumable_effect(s1, ph_pl)
        for st_b, n_o in ((s1, spawned_k - 1), (s2, spawned_k)):
            if n_o <= 0: continue
            if has_c: [_apply_consumable_effect(st_b, off_pls[k % len(off_pls)]) for k in range(n_o)]
            else: st_b.money = int(st_b.money) + n_o; jl, cp = list(st_b.jokers), set(); _scale_joker(jl, cp, "j_campfire", "x_mult", 0.25 * n_o, 1.0); st_b.jokers = jl
        return [(w, s) for w, s in ((p_hit, s1), (1.0 - p_hit, s2)) if w > 1e-9]
    tpool = [k for k in TAROT_KEYS if k != "c_emperor" and k not in held_c] or [k for k in TAROT_KEYS if k != "c_emperor"]
    econ_t, oth_t = [k for k in tpool if k in ("c_hermit", "c_temperance")], [k for k in tpool if k not in ("c_hermit", "c_temperance")]; random.Random(zlib.crc32(f"{base_state.ante}|{base_state.round}|{base_state.tarots_used}|emp".encode())).shuffle(oth_t)
    N, e_n, m_n, dom_s, den_e = len(tpool), len(econ_t), len(oth_t), infer_primary_hand(base_state)[1], max(1, len(tpool) * (len(tpool) - 1))
    draws_e: List[Tuple[float, Tuple[str, ...]]] = ([(1.0 / N, (ek,)) for ek in econ_t] + [((m_n / N) / max(1, 6 - e_n), (oth_t[i % m_n],)) for i in range(max(1, 6 - e_n))]) if spawned_k == 1 else (([(2.0 * m_n / den_e, (econ_t[0], oth_t[0])), (2.0 * m_n / den_e, (econ_t[1], oth_t[1])), (2.0 / den_e, (econ_t[0], econ_t[1]))] + [(((m_n * (m_n - 1)) / den_e) / 3.0, (oth_t[(2 + 2 * i) % m_n], oth_t[(3 + 2 * i) % m_n])) for i in range(3)]) if (e_n >= 2 and m_n >= 2) else (([(2.0 * m_n / den_e, (econ_t[0], oth_t[0]))] + [(((m_n * (m_n - 1)) / den_e) / 5.0, (oth_t[(1 + 2 * i) % m_n], oth_t[(2 + 2 * i) % m_n])) for i in range(5)]) if (e_n == 1 and m_n >= 2) else [(1.0 / 6.0, tuple(tpool[(2 * i + j_i) % N] for j_i in range(spawned_k))) for i in range(6)]))
    out_emp: List[Tuple[float, GameState]] = []
    for w_e, tks in draws_e:
        cur, sold_j = copy.copy(s_clean), 0
        for tk in tks:
            if (tk in ("c_justice", "c_chariot") or (not _no_future_rounds(cur) and ((tk == "c_hermit" and (int(cur.money) < 7 or cur.has_joker("j_vagabond"))) or (tk == "c_temperance" and sum(max(0, j.sell_cost) for j in cur.jokers) < 10)))) and len(cur.consumables) < int(cur.consumable_slots): cc = _make_cons_card(tk); cc.index = len(cur.consumables) + 1; cur.consumables = [*cur.consumables, cc]
            elif (tk == "c_hermit" and int(cur.money) >= 2 and not cur.has_joker("j_vagabond")) or (tk == "c_temperance" and sum(max(0, j.sell_cost) for j in cur.jokers) >= 2) or (tk == "c_judgement" and len(cur.jokers) < int(cur.joker_slots)): _apply_consumable_effect(cur, tk)
            elif tk in _TAROT_HIGHLIGHT and not (tk == "c_tower" and not cur.has_joker("j_stone")) and not (tk in SUIT_TAROTS and SUIT_TAROTS[tk] != dom_s) and (nh := apply_hand_tarot_preview(cur, tk, "Tarot")) is not None: cur = nh
            else: cur.money = int(cur.money) + 1; sold_j += 1
        if sold_j > 0: jl, cp = list(cur.jokers), set(); _scale_joker(jl, cp, "j_campfire", "x_mult", 0.25 * sold_j, 1.0); cur.jokers = jl
        out_emp.append((w_e, cur))
    return out_emp
def apply_pack_card(state: GameState, card_dict: Dict[str, Any], sell_victim_idx: Optional[int] = None) -> Tuple[Optional[GameState], Optional[List[int]]]:
    """Select one booster pack card; returns `(new_state, chosen_1based_target_indices)`."""
    if not card_dict: return None, None
    cset, key = str(card_dict.get("set") or ""), str(card_dict.get("key") or "")
    if cset == "Joker":
        if (base_s := apply_sell_joker(state, sell_victim_idx) if sell_victim_idx is not None else state) is None: return None, None
        it = ShopItem(index=0, sort_id=int(card_dict.get("sort_id") or 0), key=key, set="Joker", name=str(card_dict.get("name") or ""), cost=int(card_dict.get("cost") or 0), edition=card_dict.get("edition"), rarity=int(card_dict.get("rarity") or 1), eternal=bool(card_dict.get("eternal", False)), perishable=bool(card_dict.get("perishable", False)), perish_tally=card_dict.get("perish_tally"), rental=bool(card_dict.get("rental", False)), ability=dict(card_dict.get("ability") or {}) if isinstance(card_dict.get("ability"), dict) else {})
        if (nj := item_to_joker_card(it)) is not None and card_dict.get("sell_cost") and int(card_dict["sell_cost"]) > 0 and not nj.rental: nj.sell_cost = int(card_dict["sell_cost"])
        return _commit_joker_acquire(base_s, nj, 0, dec_pack=True), None
    if not bool(card_dict.get("can_select", True)): return None, None
    if cset in ("Default", "Enhanced"): return _add_playing_card_cow(state, PlayingCard.from_dict(card_dict), dec_pack=True, sort_base=930000), None
    if cset == "Planet" or key in PLANETS or cset in ("Tarot", "Spectral"):
        temp_h = _synth_temp_hand(state) if (cset in ("Tarot", "Spectral") and not state.hand) else None; eff_pool = temp_h if temp_h is not None else state.hand
        if not _can_use_consumable(state, key, cset, from_shop=True, hand_len=len(eff_pool)): return None, None
        targets, nxt = (pick_best_consumable_targets(state, key, eff_pool) if key in _TAROT_HIGHLIGHT else None), copy.copy(state)
        if not _apply_consumable_effect(nxt, key, targets=targets, temp_hand=temp_h): return None, None
        nxt.pack_choices_left = max(0, int(state.pack_choices_left) - 1); (setattr(nxt, "hand", []) if nxt.pack_choices_left <= 0 and nxt.state_name != "SELECTING_HAND" else None); return nxt, targets
    return None, None
def apply_pack_skip(state: GameState) -> GameState:
    """Skip remaining pack choices, scaling active `Red Card` jokers by `+3 Mult`."""
    nxt, jlist, copied = copy.copy(state), list(state.jokers), set(); _scale_joker(jlist, copied, "j_red_card", "mult", 3.0, 0.0, use_extra=True)
    nxt.jokers, nxt.pack_cards, nxt.pack_choices_left, nxt.pack_type = jlist, [], 0, ""; (setattr(nxt, "hand", []) if nxt.state_name != "SELECTING_HAND" else None); return nxt
def _apply_one_tag(nxt: GameState, slot: str, tag_key: str) -> None:
    if tag_key in ("tag_economy", "tag_handy", "tag_garbage", "tag_skip"):
        ru = nxt.raw.get("unused_discards") if isinstance(nxt.raw, dict) else None
        db = max(1, int(nxt.base_discards or (2 if int(nxt.stake) >= 5 else 3)))
        nxt.money = int(nxt.money) + (min(40, max(0, int(nxt.money))) if tag_key == "tag_economy" else (max(0, int(nxt.total_hands_played or nxt.hands_played)) if tag_key == "tag_handy" else (5 * int(nxt.skips) if tag_key == "tag_skip" else (max(0, int(ru)) if isinstance(ru, (int, float)) else max(0, int(nxt.round or 0) * (0 if nxt.has_joker("j_burglar") else max(0, db - 1)))))))
    elif tag_key == "tag_orbital":
        sc = (nxt.blind_choices or {}).get(slot)
        oh = (sc.get("orbital_hand") if isinstance(sc, dict) else None) or (nxt.targets or {}).get("orbital_hand")
        if oh and oh in nxt.hands: _level_hand_cow((h_cp := dict(nxt.hands)), str(oh), 3); nxt.hands = h_cp
    elif tag_key == "tag_boss":
        nxt.boss_rerolled, bc = True, dict(nxt.blind_choices or {})
        bc["Boss"] = {**(bc.get("Boss") if isinstance(bc.get("Boss"), dict) else {}), "key": "", "name": "Rerolled Boss", "chips_needed": int(_ante_chips(nxt, int(nxt.ante)) * 2)}
        nxt.blind_choices = bc
    elif tag_key != "tag_top_up": nxt.reroll_cost = 0 if tag_key == "tag_d_six" else nxt.reroll_cost; nxt.tags = [*nxt.tags, tag_key]
def apply_skip_blind(state: GameState, slot: str, tag_key: str) -> GameState:
    """Skip Small or Big Blind for `tag_key`, advancing `blind_on_deck` and `Throwback`."""
    nxt, eff = copy.copy(state), (slot if slot in ("Small", "Big") else (state.blind_on_deck if state.blind_on_deck in ("Small", "Big") else ""))
    if not eff: return nxt
    bc, ns = dict(state.blind_choices or {}), ("Big" if eff == "Small" else "Boss")
    for k, sn in ((eff, "Skipped"), (ns, "Select")):
        if isinstance(bc.get(k), dict): bc[k] = {**bc[k], "state": sn}
    nxt.blind_choices, nxt.blind_on_deck, nxt.skips = bc, ns, int(state.skips) + 1
    jlist, copied, tags = list(state.jokers), set(), list(state.tags)
    for i, j in enumerate(jlist):
        if not j.debuff and j.key == "j_throwback":
            jc = _mut_j(jlist, copied, i); raw = jc.ability.get("x_mult", 1.0)
            jc.ability["x_mult"] = round(max(float(raw) if (raw is not None and math.isfinite(float(raw))) else 1.0, 1.0 + 0.25 * nxt.skips), 4)
    n_dbl = tags.count("tag_double") if tag_key != "tag_double" else 0
    if n_dbl: tags = [t for t in tags if t != "tag_double"]
    nxt.jokers, nxt.tags = jlist, tags
    for _ in range(1 + n_dbl): _apply_one_tag(nxt, eff, tag_key)
    return nxt
def _preview_boss_reroll_future(s: GameState, alt_boss: str) -> Optional[GameState]:
    """Preview replacing Boss Blind with `alt_boss` (`money -= 10`, `boss_rerolled=True`, no cash floor)."""
    has_dc, has_ret = s.has_voucher("v_directors_cut"), s.has_voucher("v_retcon")
    if not alt_boss or not (has_dc or has_ret) or (s.boss_rerolled and not has_ret): return None
    bdef = BLINDS.get(alt_boss, {}); mult, bname = float(bdef.get("mult", 2.0) or 2.0), str(bdef.get("name") or alt_boss)
    chips, nxt = int(_ante_chips(s, int(s.ante)) * mult), copy.copy(s); nxt.money, nxt.boss_rerolled = int(s.money) - 10, True
    nxt.blind_choices = {**(s.blind_choices or {}), "Boss": {"state": "Upcoming", **((s.blind_choices or {}).get("Boss") if isinstance((s.blind_choices or {}).get("Boss"), dict) else {}), "key": alt_boss, "name": bname, "chips_needed": chips, "tag_key": None}}
    if s.blind.boss or s.blind_on_deck == "Boss": nxt.blind = BlindInfo(key=alt_boss, name=bname, chips_needed=chips, mult=mult, disabled=s.has_joker("j_chicot"), debuff=dict(bdef.get("debuff") or {}), boss=True)
    return nxt
def apply_boss_reroll(state: GameState, replacement_boss_key: str) -> Optional[GameState]:
    """Pay `$10` to reroll Boss Blind if `v_directors_cut` or `v_retcon` allows it."""
    return _preview_boss_reroll_future(state, replacement_boss_key) if is_legal_payment(state, 10) else None
def _strat(n: int, rng: random.Random, shift: bool = False) -> List[float]:
    off = rng.random() if shift else 0.5; vals = [(i + off) / n for i in range(max(0, n))]; rng.shuffle(vals); return vals
def _roll_ed(u: float, is_joker: bool, vouchers: Sequence[str], r_mult: float = 1.0) -> Optional[str]:
    m = r_mult * (4.0 if "v_glow_up" in vouchers else (2.0 if "v_hone" in vouchers else 1.0))
    return "negative" if (is_joker and u < 0.003 * r_mult) else ("polychrome" if u < 0.006 * m else ("holo" if u < 0.020 * m else ("foil" if u < 0.040 * m else None)))
def _run_salt(state: GameState) -> str:
    bc = state.blind_choices if isinstance(state.blind_choices, dict) else {}
    return "|".join(str(e.get(k) or "") if isinstance((e := bc.get(s)), dict) else "" for s, k in (("Boss", "key"), ("Small", "tag_key"), ("Big", "tag_key")))
def _build_strat_jqueue(elig: List[str], rng: random.Random) -> List[str]:
    bs: List[List[str]] = [[], [], [], [], []]
    for k in elig: bs[_JOKER_ROLE.get(k, 4)].append(k)
    act = [(len(b), rng.random(), b) for b in bs if b]; [rng.shuffle(b) for _, _, b in act]
    if len(act) <= 1: return act[0][2] if act else []
    n, used, q = len(elig), [0] * len(act), []
    for t in range(1, n + 1): bi = max((i for i in range(len(act)) if used[i] < act[i][0]), key=lambda i: (t * act[i][0] / n - used[i], act[i][1])); q.append(act[bi][2][used[bi]]); used[bi] += 1
    rot = rng.randrange(n); return q[rot:] + q[:rot]
def _strat_stickers_by_rar(u_rars: Sequence[float], seed: int, rar_ovr: Optional[int] = None) -> List[Tuple[float, float]]:
    by_r: Dict[int, List[int]] = {1: [], 2: [], 3: []}; out: List[Tuple[float, float]] = [(0.20, 0.35)] * len(u_rars)
    for i, ur in enumerate(u_rars): by_r[rar_ovr if rar_ovr is not None else (1 if ur < 0.70 else (2 if ur < 0.95 else 3))].append(i)
    for r, idxs in by_r.items():
        if idxs:
            for idx, us in zip(idxs, _strat(len(idxs), random.Random(seed ^ (0x60 + r)), shift=True)): out[idx] = next((uep, urt) for thr, uep, urt in _STICKER_CELLS if us < thr)
    return out
def _static_joker_pool(state: GameState, rarity: int) -> List[str]:
    extinct, enhs = (bool(state.raw.get("gros_michel_extinct")) if isinstance(state.raw, dict) else False), {c.enhancement for c in state.full_deck if c.enhancement and c.enhancement != "none"}
    for r in (rarity, 1):
        if (pool := [k for k in JOKERS_BY_RARITY.get(r, ()) if not (k == "j_gros_michel" and extinct) and ((req := _JOKER_GATES.get(k)) is None or req in enhs) and (k not in SHOP_EXCLUDED_JOKERS or (k == "j_cavendish" and extinct))]): return pool
    return ["j_joker"]
def _pop_joker_key(state: GameState, rar: int, rng: random.Random, seen: Iterable[str], used_pool: Optional[Dict[int, List[Any]]], seed: int = 0) -> str:
    if used_pool is None: return rng.choice(_eligible_jokers(state, rar, extra_owned=seen))
    skip, st = (set() if _has_showman(state) else ({j.key for j in state.jokers} | {it.key for it in state.shop_jokers if it.key} | (seen if isinstance(seen, set) else set(seen)))), used_pool.get(rar)
    for _ in range(2):
        if st is None or st[1] >= st[2]: gen = 0 if st is None else st[3] + 1; q = _build_strat_jqueue(_static_joker_pool(state, rar), random.Random(seed ^ (0xC1 + rar * 0x100 + gen * 0x10000))); st = [q, 0, len(q), gen]; used_pool[rar] = st
        q, head, tail, _ = st; st[1] = head + 1
        if q[head] not in skip: return q[head]
        while tail > st[1]:
            tail -= 1
            if q[tail] not in skip: st[2] = tail; return q[tail]
        st[2] = tail
    return rng.choice(_eligible_jokers(state, rar, extra_owned=seen))
def _sample_joker(state: GameState, u_rar: float, u_ed: float, u_ep: float, u_rent: float, pct: int, rng: random.Random, seen: Iterable[str], used_pool: Optional[Dict[int, List[Any]]] = None, rar_ovr: Optional[int] = None, ed_ovr: Optional[str] = None, free: bool = False, apply_stickers: bool = True, seed: int = 0) -> ShopItem:
    rar = rar_ovr if rar_ovr is not None else (1 if u_rar < 0.70 else (2 if u_rar < 0.95 else 3))
    key = _pop_joker_key(state, rar, rng, seen, used_pool, seed)
    jdef, ed = JOKERS[key], (ed_ovr if ed_ovr is not None else _roll_ed(u_ed, True, state.vouchers))
    et = apply_stickers and int(state.stake) >= 4 and u_ep > 0.70 and bool(jdef.get("eternal_compat", True))
    pe = apply_stickers and (not et) and int(state.stake) >= 7 and (0.40 < u_ep <= 0.70) and bool(jdef.get("perishable_compat", True))
    rt = apply_stickers and int(state.stake) >= 8 and u_rent > 0.70
    cost = 0 if free else (1 if rt else _disc(int(jdef.get("cost", 4) or 4) + _ED_EXTRA.get(ed or "", 0), pct))
    return ShopItem(index=0, sort_id=0, key=key, set="Joker", name=str(jdef.get("name", key)), cost=cost, edition=ed, rarity=int(jdef.get("rarity", rar) or rar), eternal=et, perishable=pe, perish_tally=5 if pe else None, rental=rt, ability=_init_joker_ability(key))
def sample_tag_jokers(state: GameState, tag_key: str, rar_ovr: Optional[int] = None, ed_ovr: Optional[str] = None, n_draws: int = 12, apply_stickers: bool = True) -> List[ShopItem]:
    """Sample deterministic free Jokers matching a shop Joker tag (without replacement)."""
    nd, bc_b = max(1, int(n_draws)), ((state.blind_choices or {}).get("Boss") if isinstance(state.blind_choices, dict) else None)
    bkey = str(bc_b.get("key") or "") if isinstance(bc_b, dict) else (state.blind.key or "")
    seed = zlib.crc32(f"{state.ante}|{state.round}|{state.stake}|{state.deck}|{state.money}|{bkey}|{len(state.jokers)}|{len(state.vouchers)}|tj:{tag_key}:{nd}".encode())
    u_r, u_e, rk, pct, pq = _strat(nd, random.Random(seed ^ 0xD1)), _strat(nd, random.Random(seed ^ 0xD2), shift=True), random.Random(seed ^ 0xD5), _disc_pct(state), {}
    st_p = _strat_stickers_by_rar(u_r, seed, rar_ovr=rar_ovr)
    return [_sample_joker(state, u_r[i], u_e[i], st_p[i][0], st_p[i][1], pct, rk, (), pq, rar_ovr=rar_ovr, ed_ovr=ed_ovr, free=True, apply_stickers=apply_stickers, seed=seed) for i in range(nd)]
def sample_top_up_states(state: GameState, reps: int = 1, n_draws: int = 8) -> List[GameState]:
    """Sample `n_draws` states adding up to `2*reps` clean Common jokers (`apply_stickers=False`)."""
    k_add = min(2 * max(1, int(reps)), max(0, int(state.joker_slots) - len(state.jokers)))
    if k_add <= 0: return []
    items, out = sample_tag_jokers(state, "tag_top_up", rar_ovr=1, n_draws=n_draws * k_add, apply_stickers=False), []
    for d in range(n_draws):
        cur = state
        for it in items[d * k_add : (d + 1) * k_add]: cur = apply_buy_joker(cur, it, None) or cur
        out.append(cur)
    return out
def sample_tag_voucher_states(state: GameState, n_draws: int = 6) -> List[GameState]:
    """Sample affordable eligible unowned voucher purchase states for `tag_voucher`."""
    vset, vc = set(state.vouchers), _disc(10, _disc_pct(state))
    if not is_legal_payment(state, vc): return []
    elig = [vk for vk, vd in VOUCHERS.items() if vk not in vset and all(r in vset for r in (vd.get("requires") or ()))]
    picks = [elig[(i * len(elig)) // n_draws] for i in range(n_draws)] if len(elig) > n_draws else elig
    return [sv for vk in picks if (sv := apply_buy_voucher(state, ShopItem(index=0, sort_id=0, key=vk, set="Voucher", name=vk, cost=vc))) is not None]
def _sample_pcard(state: GameState, u_rk: float, u_su: float, u_ep: float, u_ed: float, u_sl: float, in_pack: bool) -> PlayingCard:
    rid, suit, ill = 2 + min(12, int(u_rk * 13.0)), SUITS[min(3, int(u_su * 4.0))], state.has_voucher("v_illusion")
    ed = _roll_ed(u_ed, False, state.vouchers, 2.0) if in_pack else (("polychrome" if u_ed < 0.03 else ("holo" if u_ed < 0.10 else ("foil" if u_ed < 0.20 else None))) if ill else None)
    return PlayingCard(index=0, sort_id=0, rank=ID_TO_RANK[rid], rank_id=rid, suit=suit, base_chips=RANK_BASE_CHIPS[rid], enhancement=_ENH_POOL[min(7, int(u_ep * 20.0))] if ((in_pack or ill) and u_ep < 0.40) else "none", edition=ed, seal=_SEALS[min(3, int(u_sl * 20.0))] if (in_pack and u_sl < 0.20) else None)
def _pop_cons_q(bp: Sequence[str], banned: set[str], seen: set[str], rng: random.Random, q_map: Dict[str, List[Any]], q_key: str) -> str:
    skip, st = (banned | seen), q_map.get(q_key)
    for _ in range(2):
        if st is None or st[1] >= st[2]: q = [k for k in bp if k not in banned] or list(bp); rng.shuffle(q); st = [q, 0, len(q)]; q_map[q_key] = st
        q, h, t = st
        if q[h] not in skip: st[1] = h + 1; seen.add(q[h]); return q[h]
        for j in range(t - 1, h, -1):
            if q[j] not in skip: ck = q[j]; q[j] = q[t - 1]; st[2] = t - 1; seen.add(ck); return ck
        st[1] = t
    ck = rng.choice([k for k in bp if k not in skip] or bp); seen.add(ck); return ck
def _pack_cons(state: GameState, idx: int, key: str, cset: str, hl_ovr: Optional[int] = None) -> Dict[str, Any]:
    tbl, (mh, xh) = (PLANETS if cset == "Planet" else (SPECTRALS if cset == "Spectral" else TAROTS)), _TAROT_HIGHLIGHT.get(key, (0, 0))
    cs = _can_use_consumable(state, key, cset, from_shop=True, hand_len=hl_ovr)
    return {"index": idx, "sort_id": 0, "key": key, "set": cset, "name": str(tbl.get(key, {}).get("name", key)), "min_highlighted": mh, "max_highlighted": xh, "can_select": cs, "can_use": cs}
def sample_booster_outcomes(state: GameState, booster: ShopItem, n_draws: int = 16) -> List[Tuple[float, List[Dict[str, Any]]]]:
    """Deterministic stratified booster pack outcomes `[(weight, pack_card_dicts)]` summing to `1.0`."""
    bdef = BOOSTERS.get(booster.key, {})
    kind = str(bdef.get("kind") or "") or next((k for k in ("Buffoon", "Celestial", "Arcana", "Spectral", "Standard") if k.lower() in (booster.name or booster.key or "").lower()), "Arcana")
    extra = max(1, int(bdef.get("extra") or booster.extra or (2 if kind in ("Buffoon", "Spectral") else 3)))
    used_h = set() if _has_showman(state) else ({c.key for c in state.consumables} | {it.key for it in state.shop_jokers if it.key})
    hl_ovr = min(len(state.full_deck), max(1, int(state.hand_size or 8))) if (not state.hand and state.full_deck) else None
    if kind == "Celestial":
        vp = _visible_planets(state)
        best_h = max((hn for hn in HAND_ORDER if (hi := state.hands.get(hn)) is not None and hi.visible and int(hi.played) > 0), key=lambda hn: (int(state.hands[hn].played), -HAND_ORDER.index(hn)), default=None)
        if best_h is None and isinstance(state.targets, dict) and (mph := state.targets.get("most_played_poker_hand")) and (hi := state.hands.get(str(mph))) is not None and hi.visible: best_h = str(mph)
        tele_p = next((p for p, h in PLANET_HAND_MAP.items() if h == best_h), None) if (best_h and state.has_voucher("v_telescope")) else None
        pool_p, need = [p for p in vp if p not in used_h and p != tele_p], max(0, extra - int(tele_p is not None))
        if len(pool_p) < need: pool_p.extend(p for p in vp if p != tele_p and p not in pool_p)
        n_o, offs, pref = max(1, len(pool_p)), tuple(range(min(len(pool_p), need))), ([tele_p] if tele_p else [])
        return [(1.0 / n_o, [_pack_cons(state, i + 1, pk, "Planet") for i, pk in enumerate((pref + [pool_p[(k + o) % n_o] for o in offs])[:extra])]) for k in range(n_o)]
    nd = max(1, int(n_draws))
    mt, we, seed = nd * extra, 1.0 / nd, zlib.crc32(f"{state.ante}|{state.round}|{state.stake}|{state.deck}|{_run_salt(state)}|b:{booster.key}:{kind}:{extra}:{nd}".encode())
    is_arc, has_og = kind == "Arcana", (kind == "Arcana" and state.has_voucher("v_omen_globe"))
    u = ([_strat(mt, random.Random(seed ^ 0x11)), _strat(mt, random.Random(seed ^ 0x22), shift=True)] if kind == "Buffoon" else ([_strat(mt, random.Random(seed ^ s), shift=True) for s in (0x12, 0x23, 0x34, 0x45, 0x56)] if kind == "Standard" else ([_strat(mt, random.Random(seed ^ 0x81))] if has_og else [])))
    st_p = _strat_stickers_by_rar(u[0], seed) if kind == "Buffoon" else ()
    rk, pct, has_slot, out, ci, used_j, cq = random.Random(seed ^ 0x55), _disc_pct(state), len(state.jokers) < int(state.joker_slots), [], 0, {}, {}
    tp, sp = ([k for k in TAROT_KEYS if k not in used_h] or TAROT_KEYS), ([k for k in SPECTRAL_KEYS if k not in ("c_soul", "c_black_hole") and k not in used_h] or [k for k in SPECTRAL_KEYS if k not in ("c_soul", "c_black_hole")])
    for _ in range(nd):
        cards, seen = [], set()
        for idx in range(1, extra + 1):
            if kind == "Buffoon":
                sj = _sample_joker(state, u[0][ci], u[1][ci], st_p[ci][0], st_p[ci][1], pct, rk, seen, used_j, seed=seed); seen.add(sj.key)
                cards.append({"index": idx, "sort_id": 0, "key": sj.key, "name": sj.name, "set": "Joker", "rarity": sj.rarity, "cost": sj.cost, "sell_cost": 1 if sj.rental else max(1, sj.cost // 2), "edition": sj.edition, "eternal": sj.eternal, "perishable": sj.perishable, "perish_tally": sj.perish_tally, "rental": sj.rental, "ability": sj.ability, "can_select": (sj.edition == "negative") or has_slot, "can_use": False})
            elif kind == "Standard":
                pc = _sample_pcard(state, u[0][ci], u[1][ci], u[2][ci], u[3][ci], u[4][ci], True)
                cards.append({"index": idx, "sort_id": 0, "set": "Default" if pc.enhancement == "none" else "Enhanced", "rank": pc.rank, "rank_id": pc.rank_id, "suit": pc.suit, "base_chips": pc.base_chips, "bonus_chips": 0, "enhancement": pc.enhancement, "edition": pc.edition, "seal": pc.seal, "can_select": True})
            else:
                use_s = (not is_arc) or (has_og and u[0][ci] < 0.20)
                cards.append(_pack_cons(state, idx, _pop_cons_q(sp if use_s else tp, set(), seen, rk, cq, "S" if use_s else "T"), "Spectral" if use_s else "Tarot", hl_ovr=hl_ovr))
            ci += 1
        out.append((we, cards))
    return out
def sample_shop_refreshes(state: GameState, n_draws: int = 20) -> List[Tuple[float, List[ShopItem]]]:
    """Deterministic stratified shop refresh outcomes `[(weight, shop_items)]` summing to `1.0`."""
    nd, slots = max(1, int(n_draws)), 2 + state.has_voucher("v_overstock_norm") + state.has_voucher("v_overstock_plus")
    tw = 4.0 * (8.0 if state.has_voucher("v_tarot_tycoon") else (2.4 if state.has_voucher("v_tarot_merchant") else 1.0))
    pw = 4.0 * (8.0 if state.has_voucher("v_planet_tycoon") else (2.4 if state.has_voucher("v_planet_merchant") else 1.0))
    tot = 20.0 + tw + pw + (cw := 4.0 if state.has_voucher("v_magic_trick") else 0.0) + (2.0 if state.deck == "b_ghost" else 0.0)
    tj, tt, tp, tc = 20.0 / tot, (20.0 + tw) / tot, (20.0 + tw + pw) / tot, (20.0 + tw + pw + cw) / tot
    seed = zlib.crc32(f"{state.ante}|{state.round}|{state.stake}|{state.deck}|{_run_salt(state)}|s:{slots}:{nd}:{tot:.2f}".encode())
    cats = ["Joker" if u < tj else ("Tarot" if u < tt else ("Planet" if u < tp else ("Playing" if u < tc else "Spectral"))) for u in _strat(nd * slots, random.Random(seed ^ 0xA1))]
    n_j = sum(c == "Joker" for c in cats); uj_r, uj_e = _strat(n_j, random.Random(seed ^ 0xA2)), _strat(n_j, random.Random(seed ^ 0xA3), shift=True); st_j = _strat_stickers_by_rar(uj_r, seed)
    up = [_strat(sum(c == "Playing" for c in cats), random.Random(seed ^ s), shift=True) for s in (0xB1, 0xB2, 0xB3, 0xB4)]
    rk, pct, astro = random.Random(seed ^ 0xC1), _disc_pct(state), state.has_joker("j_astronomer")
    used_c, vp, sp = (set() if _has_showman(state) else {c.key for c in state.consumables}), _visible_planets(state), [k for k in SPECTRAL_KEYS if k not in ("c_soul", "c_black_hole")]
    out, ci, ji, pi, we, used_j, cq = [], 0, 0, 0, 1.0 / nd, {}, {}
    for _ in range(nd):
        items, seen = [], set()
        for sidx in range(1, slots + 1):
            cat, ci = cats[ci], ci + 1
            if cat == "Joker":
                it, ji = _sample_joker(state, uj_r[ji], uj_e[ji], st_j[ji][0], st_j[ji][1], pct, rk, seen, used_j, seed=seed), ji + 1
                it.index = sidx; seen.add(it.key)
            elif cat in ("Tarot", "Planet", "Spectral"):
                ck = _pop_cons_q(vp if cat == "Planet" else (sp if cat == "Spectral" else TAROT_KEYS), used_c, seen, rk, cq, cat[0])
                cdef = (PLANETS if cat == "Planet" else (SPECTRALS if cat == "Spectral" else TAROTS))[ck]
                it = ShopItem(index=sidx, sort_id=0, key=ck, set=cat, name=str(cdef.get("name", ck)), cost=0 if (cat == "Planet" and astro) else _disc(int(cdef.get("cost", 3) or 3), pct), can_buy_and_use=_can_use_consumable(state, ck, cat, from_shop=True))
            else:
                pc, pi = _sample_pcard(state, up[0][pi], up[1][pi], up[2][pi], up[3][pi], 1.0, False), pi + 1
                it = ShopItem(index=sidx, sort_id=0, key=pc.enhancement if pc.enhancement != "none" else "c_base", set="Enhanced" if pc.enhancement != "none" else "Default", name=f"{pc.rank} of {pc.suit}", cost=_disc(4 + _ED_EXTRA.get(pc.edition or "", 0), pct), edition=pc.edition, card=pc)
            items.append(it)
        out.append((we, items))
    return out
_TAG_PACKS = {"tag_charm": ("p_arcana_mega_1", "Mega Arcana Pack", 2, 5), "tag_meteor": ("p_celestial_mega_1", "Mega Celestial Pack", 2, 5), "tag_buffoon": ("p_buffoon_mega_1", "Mega Buffoon Pack", 2, 4), "tag_ethereal": ("p_spectral_normal_1", "Spectral Pack", 1, 2), "tag_standard": ("p_standard_mega_1", "Mega Standard Pack", 2, 5)}
_TAG_JOKERS = {"tag_negative": (None, "negative"), "tag_polychrome": (None, "polychrome"), "tag_holo": (None, "holo"), "tag_foil": (None, "foil"), "tag_rare": (3, None), "tag_uncommon": (2, None)}
_FOOL_STRONG_LAST = frozenset({"c_hermit", "c_temperance", "c_death", "c_hanged_man", "c_justice", "c_chariot"})
@dataclass
class ShopDecision: action: str; area: str = ""; index: int = 0; reason: str = ""; buy_after_sell_sort_id: int = 0; buy_after_sell_key: str = ""
@dataclass
class ConsumableAction: action: str; index: int = 0; targets: Optional[List[int]] = None; reason: str = ""
@dataclass
class BlindDecision: action: str; reason: str = ""
def _idx1(obj: Any, fb: int) -> int: v = int(getattr(obj, "index", 0) or 0); return v if v >= 1 else fb
def _can_reroll_boss(s: GameState) -> bool: return (("v_directors_cut" in s.vouchers and not s.boss_rerolled) or "v_retcon" in s.vouchers) and is_legal_payment(s, 10)
def _alt_boss_pool(s: GameState, boss_key: str, cap: Optional[int] = None) -> List[str]:
    ante = int(s.ante); elig = ([b for b in SHOWDOWN_BOSSES if b != boss_key] or list(SHOWDOWN_BOSSES)) if (ante >= 8 and ante % 8 == 0) else ([b for b in NORMAL_BOSSES if b != boss_key and int((BLINDS.get(b, {}).get("boss") or {}).get("min", 1) or 1) <= ante <= int((BLINDS.get(b, {}).get("boss") or {}).get("max", 10) or 10)] or [b for b in NORMAL_BOSSES if b != boss_key])
    return elig if (cap is None or len(elig) <= cap) else [elig[(i * len(elig)) // cap] for i in range(cap)]
def _tag_boss_states(s_sk: GameState, boss_key: str) -> List[GameState]:
    base_c, bc0, chicot, on_b, out = _ante_chips(s_sk, int(s_sk.ante)), (s_sk.blind_choices if isinstance(s_sk.blind_choices, dict) else {}), s_sk.has_joker("j_chicot"), s_sk.blind_on_deck == "Boss", []; bp = bc0.get("Boss") if isinstance(bc0.get("Boss"), dict) else {}
    for ab in _alt_boss_pool(s_sk, boss_key):
        bd = BLINDS.get(ab, {}); mult = max(0.5, float(bd.get("mult", 2.0) or 2.0)); bn, ch = str(bd.get("name") or ab), int(base_c * mult); nxt = copy.copy(s_sk); nxt.boss_rerolled = True
        nxt.blind_choices = {**bc0, "Boss": {**bp, "state": "Select" if on_b else str(bp.get("state") or "Upcoming"), "key": ab, "name": bn, "chips_needed": ch, "tag_key": None}}
        if on_b: nxt.blind = BlindInfo(key=ab, name=bn, chips_needed=ch, mult=mult, disabled=chicot, debuff=dict(bd.get("debuff") or {}), boss=True)
        out.append(nxt)
    return out
def _probe_cons_copy(s: GameState) -> GameState:
    if not any(c.key in ("c_justice", "c_chariot") and c.name != "__probe__" for c in s.consumables): return s
    sc = copy.copy(s); sc.consumables = [copy.copy(c) for c in s.consumables]; [setattr(c, "name", "__probe__") for c in sc.consumables if c.key in ("c_justice", "c_chariot")]; return sc
def _deck_sig(full_deck: Sequence[Any], dc: Optional[Dict[Any, Any]] = None) -> frozenset[Any]:
    if dc is not None and (entry := dc.get(id(full_deck))) is not None and entry[0] is full_deck: return entry[1]
    d: Dict[Any, int] = {}
    for c in full_deck: k = (int(c.rank_id), c.suit or "", c.enhancement or "none", c.edition or "", c.seal or "", int(c.bonus_chips), bool(c.debuff), bool(c.hidden)); d[k] = d.get(k, 0) + 1
    sig = frozenset(d.items()); return (dc.__setitem__(id(full_deck), (full_deck, sig)) or sig) if dc is not None else sig
def _ab_sig(a: Any, ac: Dict[Any, Any]) -> Any:
    return ae[1] if ((ae := ac.get(id(a))) is not None and ae[0] is a) else (ac.__setitem__(id(a), (a, fv := _freeze_val(a))) or fv)
def _state_sig(s: GameState, dc: Optional[Dict[Any, Any]] = None) -> Tuple[Any, ...]:
    dc = {} if dc is None else dc; jc, ac, hc = dc.setdefault("_j", {}), dc.setdefault("_a", {}), dc.setdefault("_h", {})
    jsig = je[1] if ((je := jc.get(id(s.jokers))) is not None and je[0] is s.jokers) else jc.setdefault(id(s.jokers), (s.jokers, tuple((j.key, j.edition, j.eternal, j.perishable, j.perish_tally, j.rental, j.debuff, j.hidden, int(j.sell_cost), ae[1] if ((ae := ac.get(id(j.ability))) is not None and ae[0] is j.ability) else _ab_sig(j.ability, ac)) for j in s.jokers)))[1]
    hsig = he[1] if ((he := hc.get(id(s.hands))) is not None and he[0] is s.hands) else hc.setdefault(id(s.hands), (s.hands, tuple((k, int(h.level), int(h.played)) for k, h in sorted(s.hands.items()) if int(h.level) > 1 or int(h.played) > 0)))[1]
    bc_b, t_disc, csig = (s.blind_choices.get("Boss") if isinstance(s.blind_choices, dict) else None), (int((s.targets or {}).get("discount_percent") or 0) if isinstance(s.targets, dict) else 0), (tuple((c.key, c.edition, int(c.sell_cost)) for c in s.consumables) if s.consumables else ())
    return (int(s.money), int(s.bankrupt_at), int(s.ante), int(s.round), int(s.joker_slots), int(s.consumable_slots), int(s.hand_size), int(s.base_hands), int(s.base_discards), int(s.tarots_used), int(s.skips), int(s.reroll_cost), int(s.free_rerolls), bool(s.boss_rerolled), round(float(s.probabilities_normal or 1.0), 4), int(s.starting_deck_size), t_disc, str(s.last_tarot_planet or ""), s.blind.key, bool(s.blind.disabled), s.blind_on_deck, (bc_b.get("key"), bc_b.get("chips_needed")) if isinstance(bc_b, dict) else None, jsig, csig, tuple(s.vouchers) if s.vouchers else (), tuple(s.tags) if s.tags else (), hsig, _deck_sig(s.full_deck, dc))
def _sold_bases(state: GameState) -> List[Tuple[int, GameState]]: return [(i, sb) for i, j in enumerate(state.jokers) if not j.eternal and j.can_sell and (sb := apply_sell_joker(state, i)) is not None]
def _can_hold_targetless(state: GameState, key: str, cset: str) -> bool:
    has_obs = state.has_voucher("v_observatory") or any(v.key == "v_observatory" and is_legal_payment(state, v.cost) for v in state.shop_vouchers)
    if state.has_joker("j_perkeo") or (cset == "Planet" and has_obs and PLANET_HAND_MAP.get(key) == infer_primary_hand(state)[0]): return True
    if key == "c_fool": lp = state.last_tarot_planet; return (not lp or lp == "c_fool" or (lp not in _FOOL_STRONG_LAST and PLANET_HAND_MAP.get(lp) != infer_primary_hand(state)[0])) and (any(it.set in ("Tarot", "Planet") and it.key != "c_fool" for it in state.shop_jokers) or any("arcana" in f"{b.key} {b.name}".lower() or "celestial" in f"{b.key} {b.name}".lower() for b in state.shop_boosters))
    if state.has_joker("j_campfire"): return True
    return (key == "c_hermit" and int(state.money) < 20) or (key == "c_temperance" and (len(state.jokers) < int(state.joker_slots) or sum(max(0, int(j.sell_cost)) for j in state.jokers) < 12 or state.has_joker("j_egg") or state.has_joker("j_gift") or (state.has_joker("j_vagabond") and int(state.money) <= 4)))
def _card_key(c: Dict[str, Any]) -> Tuple[Any, ...]: return (c.get("set"), c.get("key"), c.get("edition"), c.get("enhancement"), c.get("seal"), c.get("rank_id"), c.get("suit"), int(c.get("bonus_chips") or 0), bool(c.get("eternal")), bool(c.get("perishable")), c.get("perish_tally"), bool(c.get("rental")), bool(c.get("debuff")))
def _item_key(it: ShopItem) -> Tuple[Any, ...]: cd = it.card; return (it.set, it.key, it.edition, int(it.cost), bool(it.eternal), bool(it.perishable), it.perish_tally, bool(it.rental), cd.enhancement if cd else "", cd.seal if cd else "", int(cd.rank_id) if cd else 0, cd.suit if cd else "", int(cd.bonus_chips) if cd else 0, bool(cd.debuff) if cd else False)
def _step_rr(st: GameState, has_flash: bool) -> GameState:
    rc, s = (0 if int(st.free_rerolls) > 0 else int(st.reroll_cost)), copy.copy(st); s.money, s.shop_jokers = int(st.money) - rc, []; s.free_rerolls, s.reroll_cost = (int(st.free_rerolls) - 1, int(st.reroll_cost)) if int(st.free_rerolls) > 0 else (0, int(st.reroll_cost) + 1)
    if has_flash: s.jokers = [copy.copy(j) for j in st.jokers]; [setattr(jf, "ability", {**(jf.ability if isinstance(jf.ability, dict) else {}), "mult": float((jf.ability or {}).get("mult", 0.0) or 0.0) + 2.0}) for jf in s.jokers if not jf.debuff and not jf.hidden and jf.key == "j_flash"]
    return s
def _count_rolls(rem_m: int, fr: int, rc: int, res: int, max_k: int) -> int:
    k = 0
    while k < max_k and rem_m - (c := 0 if fr > 0 else rc) >= res: rem_m -= c; k += 1; fr, rc = (fr - 1, rc) if fr > 0 else (0, rc + 1)
    return k
def _rr_params(s: GameState, dev_r: int, next_em: bool, boss_em: bool, rr_a: bool, slot: str) -> Tuple[int, int, int]:
    cap, is_a8b = effective_interest_cap(s), (int(s.ante) >= 8 and slot == "Boss"); res, max_k = ((4 if dev_r == 0 else 6), 5) if (next_em or is_a8b) else ((min(max(4, cap), 25 if slot == "Small" else (10 if (int(s.ante) >= 8 and slot == "Big") else 15)), 5) if boss_em else (max(4, cap), 4))
    return ((int(s.money) - int(s.bankrupt_at)) if (next_em or is_a8b) else int(s.money)), (max(res, 14) if rr_a else res), max_k
def _blind_win_payout(state: GameState, slot: str, hands_saved: float) -> int:
    cap, rent_c, ttm = effective_interest_cap(state), 3 * sum(1 for j in state.jokers if j.rental), sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
    intr = 0 if (state.deck == "b_green" or cap <= 0) else min(cap // 5, max(0, int(state.money) - rent_c) // 5) * max(1 + ttm, int(state.interest_amount or 1))
    g_cnt, n_mime = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.is_gold), sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_mime")
    gold_p = int(round(3.0 * g_cnt * min(1.0, float(state.hand_size or 8) / max(1, len(state.full_deck))) * 0.75 * (1 + n_mime))) if g_cnt > 0 else 0
    return ((0 if int(state.stake) >= 2 else 3) if slot == "Small" else 4) + intr + gold_p + int(round(max(0.0, float(hands_saved)))) * (2 if state.deck == "b_green" else 1) + min(25, int(round(sum(expected_joker_econ_per_round(j, state) for j in state.jokers if not j.debuff and not j.hidden and j.key != "j_to_the_moon")))) - rent_c
def _boss_rr_min_cash(s: GameState, slot: str, hands_saved: float) -> int:
    """Minimum current cash needed so `s` reaches BLIND_SELECT(Boss) with >= `$10`."""
    if slot == "Boss": return 10 + int(s.bankrupt_at)
    hs, lo, hi = max(0.0, float(hands_saved) - 0.5), int(s.bankrupt_at), 10 + 3 * sum(1 for j in s.jokers if j.rental) * (2 if slot == "Small" else 1)
    while lo < hi:
        mid = (lo + hi) // 2; st = copy.copy(s); st.money = mid; m = mid + _blind_win_payout(st, slot, hs)
        if slot == "Small": st2 = copy.copy(s); st2.money = m; m += _blind_win_payout(st2, "Big", hs)
        lo, hi = (lo, mid) if m - 10 >= int(s.bankrupt_at) else (mid + 1, hi)
    return lo
def _boss_rr_feasible(s: GameState, slot: str, hands_saved: float) -> bool:
    return (("v_directors_cut" in s.vouchers and not s.boss_rerolled) or "v_retcon" in s.vouchers) and int(s.money) >= _boss_rr_min_cash(s, slot, hands_saved)
def apply_blind_win_transition(state: GameState, slot: str, hands_saved: float) -> GameState:
    ns, bc_n, s_win = ("Big" if slot == "Small" else "Boss"), dict(state.blind_choices or {}), copy.copy(state)
    bc_n[slot], bc_n[ns] = {**(bc_n.get(slot) if isinstance(bc_n.get(slot), dict) else {}), "state": "Defeated"}, {**(bc_n.get(ns) if isinstance(bc_n.get(ns), dict) else {}), "state": "Select"}
    s_win.blind_choices, s_win.blind_on_deck, s_win.shop_jokers, s_win.shop_vouchers, s_win.shop_boosters = bc_n, ns, [], [], []
    bh, bd = (int(state.base_hands or 0) or (4 + int(state.deck == "b_blue") - int(state.deck == "b_black"))), (max(0, int(state.base_discards or 0)) if (int(state.base_discards or 0) > 0 or int(state.base_hands or 0) > 0 or "v_petroglyph" in state.vouchers) else ((2 if int(state.stake) >= 5 else 3) + int(state.deck == "b_red")))
    h_used, ph, n_deck = max(1, bh - int(round(max(0.0, float(hands_saved))))), infer_primary_hand(state)[0], max(1, len(state.full_deck))
    jlist, copied, rem_j, h_cp, n_gift, n_holo, snova = list(state.jokers), set(), set(), None, 0, 0, False
    for i, j in enumerate(jlist):
        was_live = not j.debuff and not j.hidden
        if j.perishable and not j.debuff: nt = (5 if j.perish_tally is None else int(j.perish_tally)) - 1; jc = _mut_j(jlist, copied, i); jc.perish_tally, jc.debuff = max(0, nt), nt <= 0
        if not was_live: continue
        k = j.key
        if k in ("j_green_joker", "j_ride_the_bus") or (k == "j_trousers" and ph == "Two Pair"): jc = _mut_j(jlist, copied, i); jc.ability["mult"] = float(jc.ability.get("mult", 0) or 0) + (max(1, h_used - 1) if k == "j_green_joker" else (h_used if k == "j_ride_the_bus" else 2 * h_used))
        elif k == "j_square" or (k == "j_runner" and ph == "Straight") or k == "j_wee":
            if (dc := 4 * h_used if k == "j_square" else (15 if k == "j_runner" else 8 * round(2 * sum(1 for c in state.full_deck if not c.hidden and not c.is_stone and c.rank_id == 2) / n_deck * h_used))) > 0: jc = _mut_j(jlist, copied, i); ex = dict(jc.ability.get("extra")) if isinstance(jc.ability.get("extra"), dict) else {}; ex["chips"] = float(ex.get("chips", 0) or 0) + dc; jc.ability["extra"] = ex
        elif k == "j_burnt" and bd > 0 and not state.has_joker("j_burglar"): h_cp = dict(s_win.hands) if h_cp is None else h_cp; _level_hand_cow(h_cp, ph, 1)
        elif k == "j_egg": _mut_j(jlist, copied, i).sell_cost += int((j.ability or {}).get("extra", 3) or 3)
        elif k == "j_gift": n_gift += 1
        elif k == "j_invisible": jc = _mut_j(jlist, copied, i); jc.ability["invis_rounds"] = int(jc.ability.get("invis_rounds", 0) or 0) + 1
        elif k == "j_supernova": snova = True
        elif k in ("j_certificate", "j_marble", "j_dna"): n_holo += 1
        elif k == "j_popcorn": jc = _mut_j(jlist, copied, i); ((rem_j.add(i)) if (nm := float(jc.ability.get("mult", 20) or 20) - 4.0) <= 0 else jc.ability.__setitem__("mult", nm))
        elif k == "j_ice_cream": jc = _mut_j(jlist, copied, i); ex = dict(jc.ability.get("extra")) if isinstance(jc.ability.get("extra"), dict) else {}; (rem_j.add(i) if (nc := float(ex.get("chips", 100) or 100) - 5.0 * h_used) <= 0 else (ex.__setitem__("chips", nc) or jc.ability.__setitem__("extra", ex)))
        elif k == "j_turtle_bean": jc = _mut_j(jlist, copied, i); ex = dict(jc.ability.get("extra")) if isinstance(jc.ability.get("extra"), dict) else {}; chs, hmod = int(jc.ability.get("h_size", ex.get("h_size", 5)) or 5), int(ex.get("h_mod", 1) or 1); nh = chs - hmod; s_win.hand_size = max(1, int(s_win.hand_size) - min(chs, hmod)); (rem_j.add(i) if nh <= 0 else jc.ability.update(h_size=nh, extra={"h_size": nh, "h_mod": hmod}))
        elif k in ("j_selzer", "j_seltzer"): jc = _mut_j(jlist, copied, i); (rem_j.add(i) if (nx := int(jc.ability.get("extra", 10) or 10) - h_used) <= 0 else jc.ability.__setitem__("extra", nx))
    if n_gift > 0:
        for i in range(len(jlist)): _mut_j(jlist, copied, i).sell_cost += n_gift
        if s_win.consumables: s_win.consumables = [copy.copy(c) for c in s_win.consumables]; [setattr(c, "sell_cost", int(c.sell_cost) + n_gift) for c in s_win.consumables]
    if n_holo > 0: _scale_joker(jlist, copied, "j_hologram", "x_mult", 0.25 * n_holo, 1.0)
    if snova and ph in (h_cp if h_cp is not None else s_win.hands): h_cp = dict(s_win.hands) if h_cp is None else h_cp; hp = copy.copy(h_cp[ph]); hp.played = int(hp.played) + h_used; h_cp[ph] = hp
    if h_cp is not None: s_win.hands = h_cp
    if rem_j: s_win.joker_slots = max(0, int(s_win.joker_slots) - sum(1 for i in rem_j if jlist[i].edition == "negative")); kept = [i for i in range(len(jlist)) if i not in rem_j]; jlist, copied = [jlist[i] for i in kept], {ni for ni, oi in enumerate(kept) if oi in copied}
    _sync_jokers(jlist, copied, s_win.joker_slots); s_win.jokers = jlist
    s_win.money, s_win.reroll_cost, s_win.free_rerolls = int(state.money) + _blind_win_payout(state, slot, hands_saved), (0 if "tag_d_six" in state.tags else max(1, 5 - 2 * state.has_voucher("v_reroll_surplus") - 2 * state.has_voucher("v_reroll_glut"))), sum(1 for j in s_win.jokers if not j.debuff and j.key == "j_chaos")
    return s_win
def blind_win_blue_seal_branch(state: GameState, s_win: GameState) -> Optional[Tuple[float, GameState]]:
    """Return `(p_bs, s_win_bs)` leveling primary hand + scaling Constellation when Blue Seal can fire."""
    n_blue = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.seal == "Blue")
    if n_blue <= 0 or not state.full_deck or len(state.consumables) >= int(state.consumable_slots) or (p_bs := _hypergeom_hit(len(state.full_deck), n_blue, _round_cards_seen(state))) <= 1e-9: return None
    s_bs, ph = copy.copy(s_win), infer_primary_hand(s_win)[0]; lv_add = min(1 + sum(1 for j in s_win.jokers if not j.debuff and not j.hidden and j.key == "j_mime"), max(1, int(s_win.consumable_slots) - len(s_win.consumables)))
    h_cp, jl, cp = dict(s_bs.hands), list(s_bs.jokers), set(); _level_hand_cow(h_cp, ph, lv_add); _scale_joker(jl, cp, "j_constellation", "x_mult", 0.1 * lv_add, 1.0); s_bs.hands, s_bs.jokers = h_cp, jl
    return (p_bs, s_bs)
def expand_visible_followup(state: GameState, shop_jokers: Sequence[ShopItem], shop_vouchers: Sequence[ShopItem] = (), allow_swap: bool = True, max_swaps: int = 2) -> List[Tuple[str, GameState]]:
    """Generate affordable 1-step visible shelf/voucher follow-up states from a post-pack state."""
    out = [(f"voucher {v.key}", nv) for v in shop_vouchers if is_legal_payment(state, v.cost) and (nv := apply_buy_voucher(state, v)) is not None]
    full_s = len(state.jokers) >= int(state.joker_slots)
    sb = sorted(_sold_bases(state), key=lambda vb: (not (state.jokers[vb[0]].debuff or state.jokers[vb[0]].rental or state.jokers[vb[0]].key == "j_diet_cola"), int(state.jokers[vb[0]].rarity or 1), int(state.jokers[vb[0]].sell_cost)))[:max_swaps] if (allow_swap and full_s and any(it.set == "Joker" and it.edition != "negative" for it in shop_jokers)) else ()
    for it in shop_jokers:
        if it.set == "Joker":
            if (not full_s or it.edition == "negative") and is_legal_payment(state, it.cost) and (nj := apply_buy_joker(state, it, None)) is not None: out.append((f"buy {it.key}", nj))
            elif full_s and it.edition != "negative": out.extend((f"swap {state.jokers[vi].key}->{it.key}", nj) for vi, bs in sb if is_legal_payment(bs, it.cost) and (nj := apply_buy_joker(bs, it, None)) is not None)
        elif it.set in ("Tarot", "Planet", "Spectral") and is_legal_payment(state, it.cost):
            if it.key not in _HAND_ONLY_KEYS:
                if (nu := apply_buy_and_use_consumable(state, it)) is not None: out.append((f"use {it.key}", nu))
                elif _can_hold_targetless(state, it.key, it.set) and (nh := apply_hold_consumable(state, it)) is not None: out.append((f"hold {it.key}", nh))
            elif (nh := (apply_hold_consumable(state, it) if (it.key in ("c_justice", "c_chariot", "c_immolate") or state.has_joker("j_perkeo")) else preview_hand_consumable(state, it))) is not None: out.append((f"hold {it.key}", nh))
        elif (it.set in ("Default", "Enhanced") or it.card is not None) and is_legal_payment(state, it.cost) and (nc := apply_buy_playing_card(state, it)) is not None: out.append((f"buy card {it.name}", nc))
    return out
def _orbital_skip_states(state: GameState, slot: str, tag_key: str, entry: Any) -> List[GameState]:
    orb_h = (entry.get("orbital_hand") if isinstance(entry, dict) else None) or (state.targets or {}).get("orbital_hand")
    if tag_key != "tag_orbital" or (orb_h and orb_h in state.hands): return []
    vis = [h for h in HAND_ORDER if (hi := state.hands.get(h)) is not None and hi.visible] + [h for h, hi in state.hands.items() if hi.visible and h not in HAND_ORDER]
    return [apply_skip_blind(sh, slot, tag_key) for h in vis for sh in (copy.copy(state),) if (setattr(sh, "blind_choices", {**(state.blind_choices or {}), slot: {**(entry if isinstance(entry, dict) else {}), "orbital_hand": h}}) or True)]
