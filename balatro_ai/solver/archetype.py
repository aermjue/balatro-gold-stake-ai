"""Archetype inference (primary poker hand & dominant suit) and shared consumable maps."""
from __future__ import annotations

from typing import Dict, Tuple

from balatro_ai.engine.cards import GameState

PLANET_HAND_MAP: Dict[str, str] = {
    "c_pluto": "High Card",
    "c_mercury": "Pair",
    "c_uranus": "Two Pair",
    "c_venus": "Three of a Kind",
    "c_saturn": "Straight",
    "c_jupiter": "Flush",
    "c_earth": "Full House",
    "c_mars": "Four of a Kind",
    "c_neptune": "Straight Flush",
    "c_planet_x": "Five of a Kind",
    "c_ceres": "Flush House",
    "c_eris": "Flush Five",
}

_PLANET_BY_HAND: Dict[str, str] = {h: p for p, h in PLANET_HAND_MAP.items()}

SUIT_TAROTS: Dict[str, str] = {
    "c_star": "Diamonds",
    "c_moon": "Clubs",
    "c_sun": "Hearts",
    "c_world": "Spades",
}

_HOLDABLE_TAROTS = {
    "c_death",
    "c_hanged_man",
    "c_chariot",
    "c_justice",
    "c_hermit",
    "c_temperance",
    "c_empress",
    "c_heirophant",
    "c_devil",
    "c_strength",
    "c_fool",
}


def _dominant_suit(state: GameState) -> str:
    deb_suit = ""
    if state.effective_blind_active():
        deb_suit = str(state.blind.debuff.get("suit") or "") or {
            "bl_head": "Hearts",
            "bl_goad": "Spades",
            "bl_window": "Diamonds",
            "bl_club": "Clubs",
        }.get(state.blind.key, "")
    if state.has_joker("j_blackboard"):
        counts = {"Spades": 0, "Clubs": 0}
        for c in state.full_deck:
            if c.suit in counts and not c.debuff:
                counts[c.suit] += 1
        if deb_suit == "Spades":
            return "Clubs"
        if deb_suit == "Clubs":
            return "Spades"
        return "Spades" if counts["Spades"] >= counts["Clubs"] else "Clubs"
    if state.has_joker("j_bloodstone") and deb_suit != "Hearts":
        return "Hearts"
    if state.has_joker("j_arrowhead") and deb_suit != "Spades":
        return "Spades"
    if state.has_joker("j_onyx_agate") and deb_suit != "Clubs":
        return "Clubs"
    if state.has_joker("j_rough_gem") and deb_suit != "Diamonds":
        return "Diamonds"
    counts_f = {"Spades": 0.0, "Hearts": 0.0, "Clubs": 0.0, "Diamonds": 0.0}
    for c in state.full_deck:
        if c.suit in counts_f and not c.debuff:
            counts_f[c.suit] += 1.0
    if state.has_joker("j_lusty_joker"):
        counts_f["Hearts"] += 6.0
    if state.has_joker("j_greedy_joker"):
        counts_f["Diamonds"] += 6.0
    if state.has_joker("j_wrathful_joker"):
        counts_f["Spades"] += 6.0
    if state.has_joker("j_gluttenous_joker"):
        counts_f["Clubs"] += 6.0
    if deb_suit in counts_f:
        counts_f[deb_suit] -= 100.0
    return max(counts_f, key=lambda s: counts_f[s])


def infer_primary_hand_and_suit(state: GameState) -> Tuple[str, str]:
    """Infer our primary build poker hand and dominant suit from deck/jokers/levels."""
    if state.has_joker("j_burnt"):
        best_h = max(("Pair", "High Card", "Flush"), key=lambda h: state.hands[h].level if h in state.hands else 1)
        if state.hands.get(best_h) and state.hands[best_h].level >= 2:
            return best_h, _dominant_suit(state)

    trousers_mult = max(
        (float(j.ability.get("mult", 0)) for j in state.jokers if not j.hidden and j.key == "j_trousers"),
        default=0.0,
    )
    pair_lv_t = state.hands["Pair"].level if "Pair" in state.hands else 1
    tp_lv_t = state.hands["Two Pair"].level if "Two Pair" in state.hands else 1
    if (
        state.has_joker("j_trousers")
        and not state.has_joker("j_half")
        and pair_lv_t < tp_lv_t + 2
        and (state.deck != "b_checkered" or trousers_mult >= 4.0 or tp_lv_t >= 2)
    ):
        return "Two Pair", _dominant_suit(state)

    runner_chips = max(
        (
            float(j.ability.get("extra", {}).get("chips", 0))
            if isinstance(j.ability.get("extra"), dict)
            else 0.0
            for j in state.jokers
            if not j.hidden and j.key == "j_runner"
        ),
        default=0.0,
    )
    straight_lv = state.hands["Straight"].level if "Straight" in state.hands else 1
    pair_lv = state.hands["Pair"].level if "Pair" in state.hands else 1
    order_straight_ok = (
        state.has_joker("j_order")
        and state.deck != "b_checkered"
        and (straight_lv >= 3 or state.has_joker("j_shortcut") or state.has_joker("j_four_fingers"))
        and not (
            pair_lv >= straight_lv + 1
            or state.has_joker("j_green_joker")
            or state.has_joker("j_supernova")
            or state.has_joker("j_square")
        )
    )
    runner_straight_ok = (
        state.has_joker("j_runner")
        and (runner_chips >= 45.0 or straight_lv >= 3)
        and (straight_lv >= pair_lv or state.has_joker("j_shortcut") or state.has_joker("j_four_fingers"))
        and not (
            pair_lv >= straight_lv + 2
            or (
                pair_lv >= straight_lv + 1
                and (
                    state.has_joker("j_square")
                    or state.has_joker("j_supernova")
                    or state.has_joker("j_green_joker")
                    or state.has_joker("j_duo")
                    or state.has_joker("j_card_sharp")
                )
            )
        )
    )
    if runner_straight_ok or order_straight_ok:
        return "Straight", _dominant_suit(state)

    if state.ante <= 3 and (state.has_joker("j_crafty") or state.has_joker("j_droll")):
        fl_lv_early = state.hands["Flush"].level if "Flush" in state.hands else 1
        has_true_pair_lock = (
            state.has_joker("j_duo")
            or state.has_joker("j_card_sharp")
            or state.has_joker("j_half")
            or state.has_joker("j_square")
            or state.has_joker("j_trousers")
            or state.has_joker("j_green_joker")
            or state.has_joker("j_ride_the_bus")
            or state.has_joker("j_supernova")
            or state.has_joker("j_photograph")
            or state.has_joker("j_hanging_chad")
        )
        if fl_lv_early >= pair_lv and not has_true_pair_lock:
            return "Flush", _dominant_suit(state)

    if state.has_joker("j_ancient"):
        anc_suit_raw = str((state.targets or {}).get("ancient_suit") or "")
        anc_suit = _dominant_suit(state) if anc_suit_raw in ("", "__ROTATING__") else anc_suit_raw
        fl_lv_a = state.hands["Flush"].level if "Flush" in state.hands else 1
        pr_lv_a = state.hands["Pair"].level if "Pair" in state.hands else 1
        has_pair_eng_a = (
            state.has_joker("j_supernova")
            or state.has_joker("j_green_joker")
            or state.has_joker("j_card_sharp")
            or state.has_joker("j_duo")
        )
        if anc_suit_raw == "__ROTATING__":
            anc_cnt = (sum(1 for c in state.full_deck if not c.debuff and not c.is_stone) // 4) if state.full_deck else 13
        else:
            anc_cnt = sum(1 for c in state.full_deck if c.suit == anc_suit and not c.debuff) if state.full_deck else 13
        if anc_cnt >= 7 and (pr_lv_a <= fl_lv_a + 4 and not has_pair_eng_a):
            return "Flush", anc_suit

    plant_active = state.effective_blind_active() and (
        state.blind.key == "bl_plant" or state.blind.name == "The Plant"
    )

    manacle_7card_hs = (
        state.effective_blind_active()
        and (state.blind.key == "bl_manacle" or state.blind.name == "The Manacle")
        and int(state.hand_size or 8) <= 7
    )
    cramped_5card_hs = (
        (int(state.hand_size or 8) <= 6 or manacle_7card_hs or (state.has_joker("j_stuntman") and int(state.hand_size or 8) <= 7))
        and state.deck != "b_checkered"
        and not state.has_joker("j_smeared")
        and not state.has_joker("j_four_fingers")
    )

    if state.has_joker("j_tribe"):
        dom_s = _dominant_suit(state)
        dom_cnt = sum(1 for c in state.full_deck if c.suit == dom_s and not c.debuff)
        fl_lv = state.hands["Flush"].level if "Flush" in state.hands else 1
        pair_lv_chk = state.hands["Pair"].level if "Pair" in state.hands else 1
        has_pair_engine = (
            state.has_joker("j_supernova")
            or state.has_joker("j_green_joker")
            or state.has_joker("j_card_sharp")
            or state.has_joker("j_duo")
        )
        if (
            state.deck == "b_checkered"
            or state.has_joker("j_smeared")
            or dom_cnt >= (20 if cramped_5card_hs else 18)
            or (plant_active and dom_cnt >= 10 and not has_pair_engine and not cramped_5card_hs)
            or (not cramped_5card_hs and fl_lv >= pair_lv_chk + 2 and not has_pair_engine)
            or (cramped_5card_hs and fl_lv >= pair_lv_chk + 8 and not has_pair_engine)
        ):
            return "Flush", dom_s
    if state.has_joker("j_bloodstone") or state.has_joker("j_arrowhead") or state.has_joker("j_onyx_agate"):
        dom_s = _dominant_suit(state)
        dom_cnt = sum(1 for c in state.full_deck if c.suit == dom_s and not c.debuff)
        fl_lv = state.hands["Flush"].level if "Flush" in state.hands else 1
        if (
            state.deck == "b_checkered"
            or dom_cnt >= (20 if cramped_5card_hs else 18)
            or (fl_lv >= 4 and not cramped_5card_hs)
            or state.has_joker("j_smeared")
            or (state.has_joker("j_bloodstone") and state.has_joker("j_oops") and dom_s == "Hearts" and dom_cnt >= 10 and not cramped_5card_hs)
            or (plant_active and dom_cnt >= 12 and not cramped_5card_hs and (state.has_joker("j_photograph") or state.has_joker("j_baron")))
        ):
            return "Flush", dom_s

    if state.deck == "b_checkered":
        fl_lv = state.hands["Flush"].level if "Flush" in state.hands else 1
        pr_lv = state.hands["Pair"].level if "Pair" in state.hands else 1
        has_flush_carry = any(
            state.has_joker(k)
            for k in ("j_tribe", "j_bloodstone", "j_arrowhead", "j_wrathful_joker", "j_lusty_joker")
        )
        has_pair_carry = any(
            state.has_joker(k)
            for k in ("j_duo", "j_card_sharp", "j_green_joker", "j_ride_the_bus")
        )
        if (pr_lv >= fl_lv + 1 and has_pair_carry and not has_flush_carry) or (
            pr_lv >= fl_lv + 2 and (has_pair_carry or state.has_joker("j_supernova"))
        ):
            return "Pair", "Spades"
        return "Flush", "Spades"

    pair_lv = state.hands["Pair"].level if "Pair" in state.hands else 1
    hc_lv = state.hands["High Card"].level if "High Card" in state.hands else 1
    hc_played = state.hands["High Card"].played if "High Card" in state.hands else 0
    has_pair_only_j = state.has_joker("j_duo") or state.has_joker("j_sly") or state.has_joker("j_jolly")
    has_hc_friendly_j = (
        state.has_joker("j_half")
        or state.has_joker("j_square")
        or state.has_joker("j_green_joker")
        or state.has_joker("j_supernova")
        or state.has_joker("j_ride_the_bus")
    )
    max_multi_lv = max(
        (state.hands[h].level for h in ("Flush", "Two Pair", "Straight", "Three of a Kind", "Full House") if h in state.hands),
        default=1,
    )
    if (
        hc_lv >= pair_lv + 1
        and (max_multi_lv < hc_lv + 3 or int(state.hand_size or 8) <= 4)
        and (
            state.has_joker("j_burnt")
            or state.has_joker("j_stuntman")
            or (not plant_active and state.has_joker("j_baron"))
            or (not plant_active and state.has_joker("j_photograph") and state.has_joker("j_hanging_chad"))
            or (not has_pair_only_j and has_hc_friendly_j and (hc_lv >= 5 or hc_played >= 14))
        )
    ):
        return "High Card", _dominant_suit(state)

    lead_gap = (
        4
        if (
            (not plant_active and (state.has_joker("j_photograph") or state.has_joker("j_baron")))
            or state.has_joker("j_half")
        )
        else 3
    )
    max_rank_cnt = 4
    if state.full_deck:
        rc_map: Dict[int, int] = {}
        for c in state.full_deck:
            if not c.debuff and not c.is_stone:
                rc_map[c.rank_id] = rc_map.get(c.rank_id, 0) + 1
        max_rank_cnt = max(rc_map.values(), default=4)
    has_zero_disc = state.has_joker("j_burglar")
    dom_s_gap = _dominant_suit(state)
    dom_cnt_gap = sum(1 for c in state.full_deck if c.suit == dom_s_gap and not c.debuff) if state.full_deck else 13
    for cand_h in ("Flush", "Two Pair", "Straight", "High Card", "Three of a Kind", "Full House"):
        eff_gap = lead_gap
        if (
            cand_h == "Flush"
            and (state.has_joker("j_duo") or state.has_joker("j_card_sharp") or state.has_joker("j_half") or state.has_joker("j_hanging_chad"))
            and dom_cnt_gap < 18
            and not state.has_joker("j_smeared")
            and not state.has_joker("j_four_fingers")
        ):
            eff_gap = max(eff_gap, 6)
        elif cand_h == "Flush" and state.has_joker("j_duo") and dom_cnt_gap < 20:
            eff_gap = max(eff_gap, 6)
        if cand_h not in state.hands or state.hands[cand_h].level < pair_lv + eff_gap:
            continue
        if cand_h in ("Three of a Kind", "Full House"):
            req_rk = 7 if has_zero_disc else 6
            if max_rank_cnt < req_rk and len(state.full_deck) > 38 and state.hands[cand_h].level < pair_lv + lead_gap + 3:
                continue
        if cand_h in ("Straight", "Flush") and has_zero_disc and state.hands[cand_h].level < pair_lv + lead_gap + 3:
            continue
        if cand_h in ("Straight", "Flush", "Full House") and cramped_5card_hs:
            dom_s_c = _dominant_suit(state)
            dom_cnt_c = sum(1 for c in state.full_deck if c.suit == dom_s_c and not c.debuff) if state.full_deck else 13
            if dom_cnt_c < 20 and state.hands[cand_h].level < pair_lv + lead_gap + 6:
                continue
        return cand_h, _dominant_suit(state)
    return "Pair", _dominant_suit(state)
