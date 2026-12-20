"""Shared catalog-backed test fixtures and factories for Balatro AI offline tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from balatro_ai.engine.cards import (
    RANK_BASE_CHIPS,
    RANK_TO_ID,
    BlindInfo,
    GameState,
    HandInfo,
    JokerCard,
    PlayingCard,
)
from balatro_ai.solver.deck_sim import _synth_standard_deck


_CATALOG_PATH = Path(__file__).resolve().parents[1] / "sim" / "catalog_data.json"
CATALOG_DATA: Dict[str, Any] = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
CATALOG_JOKERS: Dict[str, Dict[str, Any]] = CATALOG_DATA["jokers"]


def make_joker(
    key: str,
    *,
    index: int = 1,
    sort_id: int = 0,
    edition: Optional[str] = None,
    eternal: bool = False,
    perishable: bool = False,
    perish_tally: Optional[int] = None,
    rental: bool = False,
    debuff: bool = False,
    can_sell: Optional[bool] = None,
    sell_cost: Optional[int] = None,
    ability: Optional[Dict[str, Any]] = None,
) -> JokerCard:
    """Create a JokerCard backed by `sim/catalog_data.json` to prevent key/ability schema drift."""
    if key not in CATALOG_JOKERS:
        raise KeyError(f"Unknown joker key {key!r} (not in catalog_data.json)")
    entry = CATALOG_JOKERS[key]
    base_ab: Dict[str, Any] = copy.deepcopy(entry.get("config") or {})
    if key == "j_todo_list" and "to_do_poker_hand" not in base_ab:
        ex = base_ab.get("extra") if isinstance(base_ab.get("extra"), dict) else {}
        base_ab["to_do_poker_hand"] = str(ex.get("poker_hand") or "High Card")
    if ability is not None:
        if key == "j_supernova" and "mult" in ability:
            raise ValueError("j_supernova scales via state.hands[hand].played, not ability['mult']")
        for ak, av in ability.items():
            if ak == "extra" and isinstance(av, dict) and isinstance(base_ab.get("extra"), dict):
                merged_ex = dict(base_ab["extra"])
                merged_ex.update(av)
                base_ab["extra"] = merged_ex
            else:
                base_ab[ak] = copy.deepcopy(av)
    cost = int(entry.get("cost") or 4)
    eff_sell = max(1, cost // 2) if sell_cost is None else int(sell_cost)
    eff_can_sell = (not eternal) if can_sell is None else bool(can_sell)
    return JokerCard(
        index=index,
        sort_id=sort_id,
        key=key,
        name=str(entry.get("name") or key),
        rarity=int(entry.get("rarity") or 1),
        cost=cost,
        sell_cost=eff_sell,
        edition=edition,
        eternal=eternal,
        perishable=perishable,
        perish_tally=perish_tally,
        rental=rental,
        debuff=debuff,
        can_sell=eff_can_sell,
        ability=base_ab,
    )


def make_card(
    rank: str,
    suit: str,
    *,
    index: int = 1,
    sort_id: Optional[int] = None,
    enhancement: str = "none",
    edition: Optional[str] = None,
    seal: Optional[str] = None,
    debuff: bool = False,
    bonus_chips: int = 0,
    forced_selection: bool = False,
    played_this_ante: bool = False,
    hidden: bool = False,
) -> PlayingCard:
    rid = RANK_TO_ID[rank]
    bchips = RANK_BASE_CHIPS[rid]
    return PlayingCard(
        index=index,
        sort_id=index if sort_id is None else sort_id,
        hidden=hidden,
        rank=rank,
        rank_id=rid,
        suit=suit,
        base_chips=bchips,
        bonus_chips=bonus_chips,
        enhancement=enhancement,
        edition=edition,
        seal=seal,
        debuff=debuff,
        forced_selection=forced_selection,
        played_this_ante=played_this_ante,
    )


def _card(
    idx: int,
    rank: str,
    suit: str,
    enhancement: str = "none",
    edition: Optional[str] = None,
    seal: Optional[str] = None,
) -> PlayingCard:
    return make_card(
        rank,
        suit,
        index=idx,
        sort_id=idx,
        enhancement=enhancement,
        edition=edition,
        seal=seal,
    )


def base_state(
    deck: str = "b_yellow",
    ante: int = 1,
    money: int = 14,
    *,
    stake: int = 3,
    state_name: str = "SELECTING_HAND",
) -> GameState:
    """Create a canonical GameState backed by standard deck and catalog base hands."""
    hands = {
        "High Card": HandInfo(name="High Card", level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=0, visible=True),
        "Pair": HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=0, visible=True),
        "Two Pair": HandInfo(name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=0, visible=True),
        "Three of a Kind": HandInfo(name="Three of a Kind", level=1, chips=30, mult=3, l_chips=20, l_mult=2, played=0, visible=True),
        "Straight": HandInfo(name="Straight", level=1, chips=30, mult=4, l_chips=30, l_mult=3, played=0, visible=True),
        "Flush": HandInfo(name="Flush", level=1, chips=35, mult=4, l_chips=15, l_mult=2, played=0, visible=True),
        "Full House": HandInfo(name="Full House", level=1, chips=40, mult=4, l_chips=25, l_mult=2, played=0, visible=True),
        "Four of a Kind": HandInfo(name="Four of a Kind", level=1, chips=60, mult=7, l_chips=30, l_mult=3, played=0, visible=True),
        "Straight Flush": HandInfo(name="Straight Flush", level=1, chips=100, mult=8, l_chips=40, l_mult=4, played=0, visible=True),
    }
    full_deck = _synth_standard_deck(deck)
    return GameState(
        raw={},
        state=1,
        state_name=state_name,
        stage=0,
        ready=True,
        profile=3,
        profile_name="AI_BOT",
        profile_streak=0,
        profile_best_streak=0,
        won=False,
        game_over=False,
        seeded=False,
        deck=deck,
        stake=stake,
        ante=ante,
        round=1,
        money=money,
        bankrupt_at=0,
        interest_cap=25,
        interest_amount=1,
        skips=0,
        probabilities_normal=1.0,
        tarots_used=0,
        starting_deck_size=52,
        chips=0.0,
        round_eval_dollars=0,
        hands_left=4,
        discards_left=2,
        hands_played=0,
        discards_used=0,
        jokers_purchased=0,
        hand_size=8,
        joker_slots=5,
        consumable_slots=2,
        blind_on_deck="Small",
        boss_rerolled=False,
        blind=BlindInfo(key="bl_small", name="Small Blind", chips_needed=300),
        blind_choices={"Small": {"state": "Select", "chips_needed": 300}, "Boss": {"key": "bl_hook", "chips_needed": 600}},
        hand=[],
        jokers=[],
        consumables=[],
        hands=hands,
        hands_played_this_round=[],
        vouchers=[],
        tags=[],
        targets={},
        shop_jokers=[],
        shop_vouchers=[],
        shop_boosters=[],
        reroll_cost=5,
        free_rerolls=0,
        pack_cards=[],
        pack_choices_left=0,
        pack_type="",
        remaining_deck=list(full_deck),
        full_deck=full_deck,
        base_hands=4,
        base_discards=2,
    )


def _base_state(deck: str = "b_yellow", ante: int = 1, money: int = 14) -> GameState:
    """Legacy tactical test default state (preserves stake=8, base_hands=0 defaults for historical fixtures)."""
    st = base_state(deck=deck, ante=ante, money=money, stake=8, state_name="SELECTING_HAND")
    st.base_hands = 0
    st.base_discards = 0
    return st
